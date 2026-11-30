#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and Onset
Estimation". Reads .in files (UTF-8 JSON with keys "timestamps" and
"values") from MAKEFUN_INPUT_DIR (default /input) and writes .out files
(JSON with keys "label" and "onset_time") to MAKEFUN_OUTPUT_DIR
(default /output). Pure Python 3.13 standard library, deterministic,
no network access.

Method, in outline:
- Work in y = log10(value) space.
- Separate low inactive (floor) readings from active readings by
  two-means clustering on the log values, keeping the split only when
  the readings below it behave like a floor (interleaved with the
  active readings in time, or sampled far more sparsely).
- Apply the insufficient_data rules (too few active readings, too short
  an active span, or an upward departure only at the very end).
- Compare a robust baseline with the level at the end of the series and
  with the highest smoothed level, to tell no change from a step, a
  sustained rise, or a spike that recovers.
- Locate the onset: a change-point scan for a step, a midpoint
  crossing for a spike, and a slope-change scan with a post-onset
  level gate for a sustained rise.
"""

import json
import math
import os
from bisect import bisect_left, bisect_right

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def _median(vals):
    s = sorted(vals)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _quantile(sorted_vals, q):
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return sorted_vals[0]
    pos = q * (n - 1)
    lo = int(pos)
    hi = lo + 1
    if hi >= n:
        hi = n - 1
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _running_median(ys, half=3):
    """Centered running median, window of 2*half+1 readings."""
    n = len(ys)
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(_median(ys[lo:hi]))
    return out


def _median_gap(ts):
    """Median time gap between consecutive readings (0 if fewer than 2)."""
    if len(ts) < 2:
        return 0.0
    gaps = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    return _median(gaps)


# --------------------------------------------------------------------------
# floor / active separation
# --------------------------------------------------------------------------

def _two_cluster_cut(ys):
    """Split point between a low cluster and the rest, if the values are
    clearly bimodal. Two-means clustering on the sorted log values,
    seeded at the 10th and 90th percentiles. Returns the midpoint
    between the two centres, or None when the centres are too close
    to call the values bimodal."""
    s = sorted(ys)
    n = len(s)
    if n < 4:
        return None
    c0 = s[n // 10]
    c1 = s[(9 * n) // 10]
    if c1 - c0 < 0.35:
        return None
    for _ in range(50):
        mid = 0.5 * (c0 + c1)
        low = [v for v in s if v < mid]
        high = [v for v in s if v >= mid]
        if not low or not high:
            return None
        n0 = sum(low) / len(low)
        n1 = sum(high) / len(high)
        if abs(n0 - c0) < 1e-9 and abs(n1 - c1) < 1e-9:
            break
        c0, c1 = n0, n1
    if c1 - c0 < 0.35:
        return None
    return 0.5 * (c0 + c1)


def _split_floor(ts, ys):
    """Return (active_times, active_log_values).

    The inactive floor is a cluster of very low readings, well below
    the operating level. It is found by two-means clustering on the log
    values. A candidate split is only treated as a floor when the
    readings below it behave like one: either they are interleaved in
    time with the readings above the split, or they are sampled far
    more sparsely. A plain step between two operating levels fails
    both tests (its lower level is one contiguous early block sampled
    at the usual rate), so it is kept whole.
    """
    cut = _two_cluster_cut(ys)
    if cut is None:
        return list(ts), list(ys)
    below_t = [t for t, y in zip(ts, ys) if y < cut]
    above_t = [t for t, y in zip(ts, ys) if y >= cut]
    if len(below_t) < 2 or len(above_t) < 4:
        return list(ts), list(ys)
    if len(below_t) >= len(above_t):
        return list(ts), list(ys)
    # interleaved in time?
    b_lo, b_hi = below_t[0], below_t[-1]
    a_lo, a_hi = above_t[0], above_t[-1]
    overlap = min(b_hi, a_hi) - max(b_lo, a_lo)
    span_b = b_hi - b_lo
    interleaved = span_b > 0 and overlap > 0.25 * span_b
    # sampled far more sparsely?
    gap_b = _median_gap(below_t)
    gap_a = _median_gap(above_t)
    sparse = gap_a > 0 and gap_b > 4.0 * gap_a
    if not (interleaved or sparse):
        return list(ts), list(ys)
    at = [t for t, y in zip(ts, ys) if y >= cut]
    ay = [y for y in ys if y >= cut]
    if len(at) < 4:
        return list(ts), list(ys)
    return at, ay


# --------------------------------------------------------------------------
# onset helpers
# --------------------------------------------------------------------------

def _crossing_time(at, smooth, level, upto):
    """First time the smoothed series reaches `level`, scanning indices
    up to `upto` (inclusive). Linear interpolation between the two
    bracketing readings. Returns None if it never reaches the level."""
    for i in range(upto + 1):
        if smooth[i] >= level:
            if i == 0:
                return at[0]
            y0, y1 = smooth[i - 1], smooth[i]
            t0, t1 = at[i - 1], at[i]
            if y1 > y0:
                f = (level - y0) / (y1 - y0)
                if f < 0.0:
                    f = 0.0
                elif f > 1.0:
                    f = 1.0
                return t0 + f * (t1 - t0)
            return t0
    return None


def _robust_slope(tseg, yseg):
    """Slope from the medians of the two halves of a window."""
    m = len(tseg) // 2
    if m == 0 or len(tseg) < 2:
        return 0.0
    y1 = _median(yseg[:m])
    y2 = _median(yseg[m:])
    t1 = _median(tseg[:m])
    t2 = _median(tseg[m:])
    if t2 <= t1:
        return 0.0
    return (y2 - y1) / (t2 - t1)


def _rise_onset(at, ay, base, late_slope):
    """Earliest reading where the rise genuinely begins.

    For each candidate reading, compare the slope in a window ending
    two days before it with the slope in a window starting two days
    after it, so the readings right around the candidate do not
    contaminate either side. A candidate passes when the later slope
    is a clear fraction of the rise's late slope and the level just
    after it clears baseline + 0.18 dex. The level gate is what keeps
    an early wobble from being called the onset: the true onset of a
    slow rise is only visible retrospectively, from the acceleration
    that follows it.
    """
    n = len(at)
    gate = base + 0.18
    need = 0.65 * late_slope
    if need < 0.004:
        need = 0.004
    for i in range(n):
        t = at[i]
        b_lo = bisect_left(at, t - 9.0)
        b_hi = bisect_right(at, t - 2.0)
        a_lo = bisect_left(at, t + 2.0)
        a_hi = bisect_right(at, t + 9.0)
        if b_hi - b_lo < 3 or a_hi - a_lo < 3:
            continue
        level_after = _median(ay[i:i + 5])
        if level_after <= gate:
            continue
        slope_after = _robust_slope(at[a_lo:a_hi], ay[a_lo:a_hi])
        if slope_after > need:
            return t
    return None


def _change_point(at, ay):
    """Split index with the largest jump between the medians of the
    ten readings before it and the ten readings after it. Returns
    (index, median_before, median_after)."""
    n = len(at)
    best_k, best_d = None, 0.0
    best_b, best_a = 0.0, 0.0
    for k in range(6, n - 5):
        lo = k - 10
        if lo < 0:
            lo = 0
        hi = k + 10
        if hi > n:
            hi = n
        before = _median(ay[lo:k])
        after = _median(ay[k:hi])
        d = after - before
        if d > best_d:
            best_d, best_k = d, k
            best_b, best_a = before, after
    return best_k, best_b, best_a


# --------------------------------------------------------------------------
# main classification
# --------------------------------------------------------------------------

def solve(ts, vs):
    """Return (label, onset_time) for one case."""
    ys = [math.log10(v) if v > 0 else -6.0 for v in vs]
    at, ay = _split_floor(ts, ys)
    n = len(at)

    # Rule A: too few active readings. Rule B: active span too short.
    if n < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None

    srt = sorted(ay)
    base = _quantile(srt, 0.20)
    smooth = _running_median(ay, 3)
    smooth3 = _running_median(ay, 1)
    tail_n = n // 4
    if tail_n < 6:
        tail_n = 6
    end_level = _median(ay[-tail_n:])
    peak = max(smooth)
    peak_i = smooth.index(peak)

    # Rule C: an upward departure only at the very end, with 2 to 5
    # elevated readings in a short tail window, is not enough data.
    # Find the last reading still at the baseline; everything after it
    # is the tail.
    last_base_i = -1
    for i in range(n):
        if smooth[i] <= base + 0.10:
            last_base_i = i
    if 0 <= last_base_i < n - 1:
        tail = ay[last_base_i + 1:]
        tail_t = at[last_base_i + 1:]
        if 2 <= len(tail) <= 5 and _median(tail) > base + 0.12:
            # A decaying tail is a transient, not a departure; a tail
            # that matches an earlier high level is a return, not new.
            decaying = ay[-1] < max(tail) - 0.10
            earlier_high = max(smooth[:last_base_i + 1]) > base + 0.12
            returns = False
            if earlier_high:
                hi_before = max(smooth[:last_base_i + 1])
                returns = abs(_median(tail) - hi_before) < 0.10
            if not decaying and not returns:
                mid = 0.5 * (at[last_base_i] + tail_t[0])
                if at[-1] - mid < 7.0:
                    return "insufficient_data", None

    end_elev = end_level - base
    peak_elev = peak - base
    recovered = peak - end_level

    # --- spike: a clear elevation that comes back down ---
    if peak_elev >= 0.15 and recovered >= 0.15:
        # it must be a multi-reading, multi-day elevation, not a glitch:
        # the contiguous stretch of smoothed values at or above the
        # midpoint that holds the peak
        mid = 0.5 * (base + peak)
        lo = peak_i
        while lo > 0 and smooth[lo - 1] >= mid:
            lo -= 1
        hi = peak_i
        while hi < n - 1 and smooth[hi + 1] >= mid:
            hi += 1
        span_days = at[hi] - at[lo]
        if hi - lo + 1 >= 3 and span_days >= 2.0:
            # mostly recovered by the end (or fully)
            if end_elev <= 0.6 * peak_elev:
                onset = _crossing_time(at, smooth3, mid, peak_i)
                if onset is not None:
                    return "spike_recovery", round(onset, 4)

    # --- end is elevated: step or sustained rise ---
    if end_elev >= 0.06:
        k, med_before, med_after = _change_point(at, ay)
        if k is None:
            return "no_change", None
        total = end_level - med_before
        drift = end_level - med_after
        # The change-point sits at the steepest part of a rise, so a
        # large share of the climb still lies after it; for a step the
        # level just after the change is already the plateau.
        rises_on = total > 0.0 and drift > 0.20 * total
        if rises_on:
            # late slope: robust slope over the last 30% of the span
            cut_t = at[0] + 0.7 * (at[-1] - at[0])
            li = bisect_left(at, cut_t)
            late_slope = _robust_slope(at[li:], ay[li:])
            onset = _rise_onset(at, ay, base, late_slope)
            if onset is None:
                onset = at[k]
            label = "sustained_rise"
        else:
            onset = at[k]
            label = "step_stable"
        # confirmation: enough readings on both sides of the onset
        n_pre = sum(1 for t in at if t < onset)
        n_post = sum(1 for t in at if t >= onset)
        pre_span = 0.0
        post_span = 0.0
        if n_pre:
            pre_times = [t for t in at if t < onset]
            pre_span = pre_times[-1] - pre_times[0]
        if n_post:
            post_times = [t for t in at if t >= onset]
            post_span = post_times[-1] - post_times[0]
        if n_pre < 6 or pre_span < 10.0 or n_post < 7 or post_span < 14.0:
            return "no_change", None
        return label, round(onset, 4)

    return "no_change", None


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        label, onset = "no_change", None
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
                data = json.load(f)
            label, onset = solve(data["timestamps"], data["values"])
            if label not in LABELS:
                label, onset = "no_change", None
            if label in ("sustained_rise", "step_stable", "spike_recovery"):
                if onset is None or not math.isfinite(onset):
                    label, onset = "no_change", None
                else:
                    lo = data["timestamps"][0]
                    hi = data["timestamps"][-1]
                    if onset < lo:
                        onset = lo
                    elif onset > hi:
                        onset = hi
            else:
                onset = None
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
            f.write(json.dumps(out))
            f.write("\n")


if __name__ == "__main__":
    main()
