"""Vibration Trend Classification and Onset Estimation.

Entry for make.fun bounty u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08.
Pure Python 3.13 standard library, deterministic, no network, no randomness.

Input:  MAKEFUN_INPUT_DIR (default /input) holds one .in file, UTF-8 JSON
         {"timestamps": [...elapsed days, strictly increasing...],
          "values": [...positive amplitudes...]} (equal length).
Output: MAKEFUN_OUTPUT_DIR (default /output) holds <id>.out, one-line JSON
         {"label": one of sustained_rise|step_stable|spike_recovery|
                    no_change|insufficient_data,
          "onset_time": <number> for the three change labels, else null}
"""
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def rolling_median(xs, w=5):
    n = len(xs)
    half = w // 2
    out = []
    for i in range(n):
        lo = i - half
        if lo < 0:
            lo = 0
        hi = i + half + 1
        if hi > n:
            hi = n
        out.append(median(xs[lo:hi]))
    return out


def deglitch(ts, ys):
    """Drop isolated single points that deviate far from both neighbours.
    Returns (ts, ys) with glitch points removed."""
    n = len(ys)
    if n < 5:
        return ts, ys
    keep_t, keep_y = [], []
    for i in range(n):
        neigh = []
        for j in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= j < n and j != i:
                neigh.append(ys[j])
        med = median(neigh)
        spread = max(neigh) - min(neigh) if neigh else 0.0
        if abs(ys[i] - med) > 0.35 and spread < 0.25:
            continue
        keep_t.append(ts[i])
        keep_y.append(ys[i])
    if len(keep_y) < 5:
        return ts, ys
    return keep_t, keep_y


def split_floor(ys):
    """Separate low inactive-floor readings from active readings in log10.
    The floor forms a tight cluster far below the active level; the split is
    the largest gap in the sorted log values, required to be >= 0.5 dex
    (about 3x) and the lower group at most 60% of all points."""
    s = sorted(ys)
    best_gap, best_i = 0.0, -1
    for i in range(len(s) - 1):
        gap = s[i + 1] - s[i]
        if gap > best_gap:
            best_gap, best_i = gap, i
    if best_gap < 0.5 or best_i < 0 or best_i + 1 > 0.6 * len(s):
        return None
    return 0.5 * (s[best_i] + s[best_i + 1])


def refine_rise_onset(ta, ya):
    """For a gradual rise, re-estimate onset by a piecewise fit in log space:
    constant level before onset, then a line starting at that level."""
    n = len(ta)
    if n < 20:
        return None
    step = 1
    if n > 400:
        step = max(1, n // 200)
    best_i, best_sse = None, None
    cand = list(range(6, n - 6, step))
    for _ in range(2):
        for i in cand:
            pre = ya[:i]
            c0 = sum(pre) / len(pre)
            sse = sum((y - c0) ** 2 for y in pre)
            xs = [ta[k] - ta[i] for k in range(i, n)]
            den = sum(x * x for x in xs)
            if den <= 0:
                continue
            b = sum(x * (y - c0) for x, y in zip(xs, ya[i:])) / den
            if b <= 0:
                continue
            sse += sum((y - (c0 + b * x)) ** 2 for x, y in zip(xs, ya[i:]))
            if best_sse is None or sse < best_sse:
                best_sse, best_i = sse, i
        if best_i is None:
            return None
        cand = [k for k in range(max(6, best_i - step), min(n - 6, best_i + step + 1))]
        step = 1
    return ta[best_i] if best_i is not None else None


def rise_onset_by_level_crossing(ta, ya, sm, base):
    """Onset of a gradual rise from a level crossing and the late slope.
    Find the first time the smoothed level crosses base + 0.15 dex, then
    step back by 0.15 / (late slope)."""
    level = base + 0.15
    tc = None
    for k in range(len(sm)):
        if sm[k] > level:
            if k > 0 and sm[k - 1] <= level and sm[k] != sm[k - 1]:
                frac = (level - sm[k - 1]) / (sm[k] - sm[k - 1])
                frac = max(0.0, min(1.0, frac))
                tc = ta[k - 1] + frac * (ta[k] - ta[k - 1])
            else:
                tc = ta[k]
            break
    if tc is None:
        return None
    pts = [(t, y) for t, y in zip(ta, ya) if y > base + 0.3]
    if len(pts) < 5:
        return None
    mt = sum(t for t, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    if den <= 0:
        return None
    b = sum((t - mt) * (y - my) for t, y in pts) / den
    if b <= 0.002:
        return None
    t_on = tc - 0.15 / b
    if t_on < ta[0] or t_on > tc:
        return None
    return t_on


def rise_onset_by_late_line(ta, ya, base):
    """Onset of a gradual rise from the late segment only.  Fit a line to
    the last 20 days in log space and intersect it with the early baseline
    (median of the first 30 days)."""
    early = [y for t, y in zip(ta, ya) if t < ta[0] + 30.0]
    b0 = median(early) if len(early) >= 6 else base
    pts = [(t, y) for t, y in zip(ta, ya) if t >= ta[-1] - 20.0]
    if len(pts) < 5:
        pts = list(zip(ta[-8:], ya[-8:]))
    if len(pts) < 5:
        return None
    mt = sum(t for t, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    if den <= 0:
        return None
    b = sum((t - mt) * (y - my) for t, y in pts) / den
    if b <= 0.003:
        return None
    a = my - b * mt
    t_on = (b0 - a) / b
    if t_on < ta[0] + 5.0 or t_on > ta[-1] - 5.0:
        return None
    return t_on


def rise_onset_by_slope_change(ta, ya, base):
    """Onset of a gradual rise from a local slope change.  Compare the
    median log level in the 7 days before a candidate time (excluding
    2 days either side) with the 7 days after it; the slope is that
    difference divided by the 11 days between the window centres.
    Onset is the first time this centred slope exceeds 0.65 times the
    late slope (fitted to the last 20 days) while the after level is
    clearly above baseline (at least 0.18 dex).  The 0.18 dex gate
    matters: a slow pre-onset drift can already lift the after level
    by ~0.15 dex, so a 0.15 gate fires on the drift, not on the rise.
    Early drift has a much smaller centred slope, and no straight-line
    extrapolation is used."""
    pts = [(t, y) for t, y in zip(ta, ya) if t >= ta[-1] - 20.0]
    if len(pts) < 5:
        pts = list(zip(ta[-8:], ya[-8:]))
    if len(pts) < 5:
        return None
    mt = sum(t for t, _ in pts) / len(pts)
    my = sum(y for _, y in pts) / len(pts)
    den = sum((t - mt) ** 2 for t, _ in pts)
    if den <= 0:
        return None
    b_late = sum((t - mt) * (y - my) for t, y in pts) / den
    if b_late <= 0.004:
        return None
    thresh = 0.65 * b_late
    taus = ta
    if len(taus) > 500:
        step = max(1, len(taus) // 200)
        taus = taus[::step]
    for tau in taus:
        pre = [y for t, y in zip(ta, ya) if tau - 9.0 <= t < tau - 2.0]
        post = [y for t, y in zip(ta, ya) if tau + 2.0 <= t < tau + 9.0]
        if len(pre) < 3 or len(post) < 3:
            continue
        if median(post) - base <= 0.18:
            continue
        if (median(post) - median(pre)) / 11.0 > thresh:
            return tau
    return None


def classify(ts, vs):
    n = len(ts)
    if n < 4:
        return "insufficient_data", None
    ys = [math.log10(v) if v > 0 else -6.0 for v in vs]
    cut = split_floor(ys)
    if cut is None:
        a_idx = list(range(n))
    else:
        a_idx = [i for i in range(n) if ys[i] > cut]
    if len(a_idx) < 4:
        a_idx = list(range(n))
    ta = [ts[i] for i in a_idx]
    ya = [ys[i] for i in a_idx]
    # Rule A: fewer than 15 active readings.  Rule B: active span < 14 days.
    # Glitches count as active here, so use the pre-deglitch active series.
    if len(ta) < 15 or ta[-1] - ta[0] < 14.0:
        return "insufficient_data", None
    ta, ya = deglitch(ta, ya)
    if len(ta) < 15:
        return "insufficient_data", None
    # Robust noise scale of the active log series (from successive diffs).
    diffs = [ya[i + 1] - ya[i] for i in range(len(ya) - 1)]
    dmed = median(diffs)
    mad = median([abs(d - dmed) for d in diffs])
    sigma = 1.4826 * mad / 1.41421356
    if sigma < 0.004:
        sigma = 0.004
    if sigma > 0.12:
        sigma = 0.12
    # Elevation threshold scales with noise: a small step on a quiet series
    # is only ~0.08 dex, while a noisy series needs a much wider threshold
    # or a mere recovery level would look like a persistent step.
    thresh = min(0.15, max(0.055, 2.5 * sigma))
    cross = max(0.025, 0.8 * sigma)
    if cross > 0.5 * thresh:
        cross = 0.5 * thresh
    sm = rolling_median(ya, 5)
    t0 = ta[0]
    # Baseline: active points in the first 10 days (at least 6 points),
    # otherwise the first 8 active points.  Median is robust to a short
    # restart transient at the very start.
    pre = [y for t, y in zip(ta, ya) if t < t0 + 10.0]
    if len(pre) >= 6:
        base = median(pre)
    else:
        base = median(ya[:8])
    late = median(ya[-8:])
    # Elevated runs of the smoothed series.  A long gap with no readings
    # (>20 days) breaks a run: a spike followed by a long gap and then a
    # recovery must not be merged into one run reaching the end.
    runs = []
    i = 0
    m = len(sm)
    while i < m:
        if sm[i] > base + thresh:
            j = i
            while (j + 1 < m and sm[j + 1] > base + thresh
                   and ta[j + 1] - ta[j] <= 20.0):
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    # Merge runs separated by a single non-elevated point, not across gaps.
    merged = []
    for r in runs:
        if (merged and r[0] - merged[-1][1] <= 2
                and ta[r[0]] - ta[merged[-1][1]] <= 20.0):
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)
    cands = []
    for (a, b) in merged:
        seg = sm[a:b + 1]
        if b - a + 1 < 3:
            continue
        if median(seg) - base <= thresh:
            continue
        # Ignore a short elevated run confined to the first 10 days that
        # is followed by a long return to baseline (restart transient).
        if ta[a] < t0 + 10.0 and ta[b] < t0 + 10.0 and b + 10 < m:
            after = median(ya[b + 1:b + 11])
            if abs(after - base) <= thresh:
                continue
        cands.append((a, b))
    if not cands:
        return "no_change", None
    # Strongest candidate: largest (level excess) * sqrt(length).
    def score(ab):
        a, b = ab
        return (median(sm[a:b + 1]) - base) * math.sqrt(b - a + 1)
    a, b = max(cands, key=score)
    peak = median(sm[a:b + 1])
    # Onset: first smoothed crossing of base + cross, interpolated in time.
    onset = ta[a]
    for k in range(a, b + 1):
        if sm[k] > base + cross:
            if k > 0 and sm[k - 1] <= base + cross and sm[k] != sm[k - 1]:
                frac = (base + cross - sm[k - 1]) / (sm[k] - sm[k - 1])
                if frac < 0.0:
                    frac = 0.0
                if frac > 1.0:
                    frac = 1.0
                onset = ta[k - 1] + frac * (ta[k] - ta[k - 1])
            else:
                onset = ta[k]
            break
    if onset < ts[0]:
        onset = ts[0]
    if onset > ts[-1]:
        onset = ts[-1]
    # Rule C: a clear upward departure only in the tail, with 2-5 elevated
    # tail readings, and the tail window shorter than 7 days.
    if a >= len(ta) - 5:
        k_tail = len([k for k in range(a, len(ta)) if ya[k] > base + thresh])
        if 2 <= k_tail <= 5:
            pre_t = ta[a - 1] if a > 0 else ta[0]
            mid = 0.5 * (pre_t + ta[a])
            if ta[-1] - mid < 7.0:
                return "insufficient_data", None
    # Confirmed-change requirements: >=6 active readings spanning >=10 days
    # before onset, and >=7 active readings spanning >=14 days from onset.
    pre_idx = [k for k in range(len(ta)) if ta[k] < onset]
    post_idx = [k for k in range(len(ta)) if ta[k] >= onset]
    if len(pre_idx) >= 1 and len(post_idx) >= 1:
        pre_span = ta[pre_idx[-1]] - ta[pre_idx[0]] if len(pre_idx) > 1 else 0.0
        post_span = ta[post_idx[-1]] - ta[post_idx[0]] if len(post_idx) > 1 else 0.0
        if len(pre_idx) < 6 or pre_span < 10.0 or len(post_idx) < 7 or post_span < 14.0:
            return "insufficient_data", None
    # Baseline just before this segment: the level may drift slowly, so a
    # recovery is judged against the pre-segment level, not the level in
    # the first 10 days.
    pre_vals = [ya[k] for k in range(len(ta)) if ta[a] - 25.0 <= ta[k] < ta[a]]
    if len(pre_vals) >= 5:
        base_pre = median(pre_vals)
    elif a >= 3:
        base_pre = median(ya[max(0, a - 8):a])
    else:
        base_pre = base
    # Persistent to the end only if the elevated run reaches near the end.
    persistent = b >= len(ta) - 4
    if persistent:
        post = [(ta[k], ya[k]) for k in post_idx]
        if len(post) >= 6:
            third = max(2, len(post) // 3)
            first_med = median([y for _, y in post[:third]])
            last_med = median([y for _, y in post[-third:]])
            pt = [t for t, _ in post]
            py = [y for _, y in post]
            mt, my = median(pt), median(py)
            num = sum((t - mt) * (y - my) for t, y in post)
            den = sum((t - mt) ** 2 for t in pt)
            slope = num / den if den > 0 else 0.0
            rise_total = slope * (pt[-1] - onset)
            if last_med - first_med > 0.15 and rise_total > 0.15:
                slope_change = rise_onset_by_slope_change(ta, ya, base)
                if slope_change is not None:
                    onset = slope_change
                else:
                    late_line = rise_onset_by_late_line(ta, ya, base)
                    if late_line is not None:
                        onset = late_line
                    else:
                        crossing = rise_onset_by_level_crossing(ta, ya, sm, base)
                        if crossing is not None:
                            onset = crossing
                        else:
                            refined = refine_rise_onset(ta, ya)
                            if refined is not None:
                                onset = refined
                return "sustained_rise", float(onset)
            return "step_stable", float(onset)
        return "step_stable", float(onset)
    # Not persistent: did the level recover to near the pre-segment level?
    after_idx = [k for k in range(b + 1, len(ta))]
    if len(after_idx) >= 3:
        after_med = median([ya[k] for k in after_idx])
        if after_med < base_pre + 0.5 * (peak - base_pre) and after_med < peak - 0.12:
            # Spike onset: first crossing of the midpoint between the
            # pre-segment baseline and the spike level.
            mid = base_pre + 0.5 * (peak - base_pre)
            onset2 = onset
            for k in range(a, b + 1):
                if sm[k] > mid:
                    if k > 0 and sm[k - 1] <= mid and sm[k] != sm[k - 1]:
                        frac = (mid - sm[k - 1]) / (sm[k] - sm[k - 1])
                        frac = max(0.0, min(1.0, frac))
                        onset2 = ta[k - 1] + frac * (ta[k] - ta[k - 1])
                    else:
                        onset2 = ta[k]
                    break
            return "spike_recovery", float(onset2)
    # Elevated mid-series without a clear recovery and without persistence
    # is not a confirmed step; treat a long elevated plateau as a step.
    if b - a + 1 >= 7 and ta[b] - ta[a] >= 14.0:
        return "step_stable", float(onset)
    return "no_change", None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    if os.path.isfile(in_dir):
        files = [in_dir]
        case_id = os.path.splitext(os.path.basename(in_dir))[0]
    else:
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        if not names:
            return
        files = [os.path.join(in_dir, names[0])]
        case_id = names[0][:-3]
    with open(files[0], "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if label not in LABELS:
        label, onset = "no_change", None
    if label in ("no_change", "insufficient_data"):
        onset = None
    elif onset is None:
        onset = float(ts[0])
    os.makedirs(out_dir, exist_ok=True)
    out = {"label": label, "onset_time": (None if onset is None else float(onset))}
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps(out, separators=(",", ":")))


if __name__ == "__main__":
    main()
