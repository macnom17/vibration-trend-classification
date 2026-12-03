"""Vibration trend classification and onset estimation.

Reads every *.in file (one UTF-8 JSON line with "timestamps" and "values")
from MAKEFUN_INPUT_DIR (default /input) and writes the matching *.out file
(one JSON line with "label" and "onset_time") to MAKEFUN_OUTPUT_DIR
(default /output). Python standard library only.
"""

import json
import math
import os
import sys

LABELS = ("sustained_rise", "step_stable", "spike_recovery", "no_change",
          "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def split_floor(values):
    """Return a threshold separating low inactive (floor) readings from
    active ones, or None when there is no clear low cluster.

    Looks for the largest multiplicative gap in the sorted distinct values
    below the overall median, requiring the low side to be a tight minority
    cluster far under the upper side's median."""
    distinct = sorted(set(values))
    if len(distinct) < 3:
        return None
    med_all = median(values)
    best = None  # (gap, threshold)
    for a, b in zip(distinct, distinct[1:]):
        if a <= 0 or b >= med_all:
            continue
        gap = math.log(b / a)
        if gap < math.log(1.5):
            continue
        low = [x for x in values if x <= a]
        high = [x for x in values if x >= b]
        if len(low) < 2 or len(low) > 0.6 * len(values):
            continue
        if max(low) / min(low) > 3.0:
            continue
        if median(high) < 1.8 * a:
            continue
        if best is None or gap > best[0]:
            best = (gap, a)
    return best[1] if best else None


def active_series(t, v):
    """Split readings into active ones. Returns (times, values, count_times)
    where count_times are the active timestamps used by rules A and B:
    floor readings in inactive stretches are dropped, but an isolated floor
    reading flanked by active readings is a glitch during an active period
    and its timestamp still counts."""
    thr = split_floor(v)
    if thr is None:
        return list(t), list(v), list(t)
    is_act = [x > thr for x in v]
    times, vals, count_times = [], [], []
    n = len(v)
    for i in range(n):
        if is_act[i]:
            times.append(t[i])
            vals.append(v[i])
            count_times.append(t[i])
        else:
            # isolated low reading between active neighbours -> glitch
            prev_act = any(is_act[max(0, i - 2):i])
            next_act = any(is_act[i + 1:i + 3])
            if prev_act and next_act:
                count_times.append(t[i])
    return times, vals, count_times


def noise_sigma(y):
    """Robust noise scale of a log series from successive differences."""
    if len(y) < 3:
        return 0.1
    diffs = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    mad = median(diffs)
    sigma = 1.4826 * mad / math.sqrt(2.0)
    return max(sigma, 0.01)


def deglitch(t, y):
    """Remove isolated single-point excursions (sensor glitches): a point
    far from both neighbours while the neighbours agree with each other."""
    if len(y) < 5:
        return t, y
    keep_t, keep_y = [t[0]], [y[0]]
    for i in range(1, len(y) - 1):
        loc = median([y[i - 1], y[i + 1]])
        if abs(y[i] - loc) > 0.9 and abs(y[i - 1] - y[i + 1]) < 0.45:
            continue
        keep_t.append(t[i])
        keep_y.append(y[i])
    keep_t.append(t[-1])
    keep_y.append(y[-1])
    return keep_t, keep_y


def segment(t, y, sigma):
    """Binary segmentation of the log series into constant-level segments.
    Returns a list of (start_idx, end_idx_exclusive)."""
    n = len(y)
    # winsorise for robustness against heavy tails
    med = median(y)
    dev = median([abs(v - med) for v in y]) or 0.1
    lo, hi = med - 6 * dev, med + 6 * dev
    w = [min(max(v, lo), hi) for v in y]
    ps = [0.0] * (n + 1)
    ps2 = [0.0] * (n + 1)
    for i, val in enumerate(w):
        ps[i + 1] = ps[i] + val
        ps2[i + 1] = ps2[i] + val * val

    def sse(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = ps[b] - ps[a]
        return (ps2[b] - ps2[a]) - s * s / m

    penalty = 8.0 * sigma * sigma * math.log(max(n, 3))
    min_len = 3
    cuts = []

    def split(a, b):
        if b - a < 2 * min_len:
            return
        base = sse(a, b)
        best_gain, best_k = 0.0, None
        for k in range(a + min_len, b - min_len + 1):
            gain = base - sse(a, k) - sse(k, b)
            if gain > best_gain:
                best_gain, best_k = gain, k
        if best_k is not None and best_gain > penalty:
            cuts.append(best_k)
            split(a, best_k)
            split(best_k, b)

    split(0, n)
    bounds = [0] + sorted(cuts) + [n]
    return [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]


def seg_stats(t, y, a, b):
    ys = y[a:b]
    level = median(ys)
    # slope: least squares on the segment (per day)
    ts = t[a:b]
    n = len(ts)
    if n >= 3 and ts[-1] > ts[0]:
        mt = sum(ts) / n
        my = sum(ys) / n
        num = sum((ts[i] - mt) * (ys[i] - my) for i in range(n))
        den = sum((x - mt) ** 2 for x in ts)
        slope = num / den if den > 0 else 0.0
        resid = [ys[i] - (my + slope * (ts[i] - mt)) for i in range(n)]
        rsd = math.sqrt(sum(r * r for r in resid) / max(n - 2, 1))
        se = rsd / math.sqrt(den) if den > 0 else 1e9
    else:
        slope, se = 0.0, 1e9
    return {"a": a, "b": b, "level": level, "slope": slope, "slope_se": se,
            "n": b - a, "t0": t[a], "t1": t[b - 1]}


def classify(t_raw, v_raw):
    t_act, v_act, t_count = active_series(t_raw, v_raw)
    # Rule A: fewer than 15 active readings.
    if len(t_count) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if t_count[-1] - t_count[0] < 14.0:
        return "insufficient_data", None

    t, y = deglitch(t_act, [math.log(x) for x in v_act])
    n = len(y)
    if n < 8:
        return "no_change", None
    sigma = noise_sigma(y)
    se_unit = sigma  # per-reading noise in log space

    def sig_up(delta, cnt):
        return delta > max(0.09, 3.0 * se_unit / math.sqrt(max(cnt, 1)))

    segs = [seg_stats(t, y, a, b) for a, b in segment(t, y, sigma)]
    # merge adjacent segments whose levels are not significantly different
    merged = []
    for s in segs:
        if merged and not sig_up(abs(s["level"] - merged[-1]["level"]),
                                  min(s["n"], merged[-1]["n"])):
            p = merged[-1]
            a, b = p["a"], s["b"]
            merged[-1] = seg_stats(t, y, a, b)
        else:
            merged.append(s)
    segs = merged
    # Baseline: the median of the first half of the active series. The
    # opening segment alone can sit on a low or high patch of a wandering
    # baseline and poison every later comparison.
    base = median(y[:max(12, n // 2)])

    def onset_time(idx):
        # midpoint between the previous active reading and reading idx
        if idx <= 0:
            return t[0]
        return 0.5 * (t[idx - 1] + t[idx])

    def refine_onset(cut, lo_bound, base_level, delta):
        """Scan a short window before the cut for where the series first
        leaves the baseline band (a gradual rise or a ramp begins before
        the level contrast peaks). Returns (index, accepted): accepted is
        False when nothing in the window qualifies, meaning the cut
        itself is the onset."""
        thr = max(0.12, 0.35 * delta, 1.25 * sigma)
        start = max(lo_bound, cut - 10)
        for k in range(start, cut):
            if t[cut] - t[k] > 10.0:
                continue
            w1 = median(y[k:k + 4])
            w2 = median(y[k + 2:k + 6]) if k + 2 < n else w1
            if w1 <= base_level + thr or w2 <= base_level + thr:
                continue
            # and every window from here to the cut stays departed
            if all(median(y[k2:k2 + 4]) > base_level + 0.8 * thr
                   for k2 in range(k, cut)):
                return k, True
        return cut, False

    def tail_rule_c(first_up_idx, elevated_idx):
        """Rule C: a clear upward departure only at the very end with 2..5
        elevated active readings (glitches excluded) and little time since
        the departure midpoint -> insufficient_data."""
        e = len(elevated_idx)
        if not (2 <= e <= 5):
            return False
        if elevated_idx[-1] != n - 1:
            return False
        # full active timestamps before glitch removal for the time maths
        pre = [x for x in t_act if x < t[first_up_idx]]
        if not pre:
            return False
        mid = 0.5 * (pre[-1] + t_act[len(pre)])
        return (t_act[-1] - mid) < 7.0

    # A high middle segment that recovers toward the baseline: spike.
    # (Checked before a lasting departure: a recovery segment can sit
    # modestly above the opening baseline without being a step.)
    m = len(segs)
    for i in range(1, m):
        if segs[i]["level"] - base <= max(
                0.3, 5.0 * se_unit / math.sqrt(max(segs[i]["n"], 1))):
            continue
        peak = segs[i]["level"]
        for j in range(i + 1, m):
            rec = segs[j]
            if rec["level"] < base + 0.6 * (peak - base) and rec["n"] >= 2:
                first_idx = segs[i]["a"]
                span = segs[i]["t1"] - segs[i]["t0"]
                if segs[i]["n"] >= 3 and span >= 1.0:
                    k, _ = refine_onset(first_idx,
                                        segs[i - 1]["a"] if i > 0 else 0,
                                        base, peak - base)
                    return "spike_recovery", onset_time(k)
                break  # too brief to be a genuine spike: a transient

    # Find the first segment that departs upward and stays up to the end.
    def departs(delta, cnt):
        return delta > max(0.15, 4.5 * se_unit / math.sqrt(max(cnt, 1)))

    stay_up_from = None
    for i in range(m):
        if departs(segs[i]["level"] - base, segs[i]["n"]) and all(
                segs[j]["level"] > base + 0.5 * (segs[i]["level"] - base)
                for j in range(i, m)):
            stay_up_from = i
            break

    if stay_up_from is not None:
        i = stay_up_from
        first_idx = segs[i]["a"]
        elevated = list(range(first_idx, n))
        # A decaying tail (restart transient) is not a change at all.
        tail = y[first_idx:]
        if len(tail) >= 3 and tail[-1] < tail[0] - 0.5 * (max(tail) - base) \
                and median(tail[-2:]) < base + 0.4 * (max(tail) - base):
            return "no_change", None
        if tail_rule_c(first_idx, elevated):
            return "insufficient_data", None
        # Count upward stages after onset: a stage is a sustained segment
        # (not a brief ramp) whose level jumps clearly over the last one.
        jumps = 0
        prev = base
        for s in segs[i:]:
            stage = s["n"] >= 5 or (s["t1"] - s["t0"]) >= 4.0
            if stage and s["level"] - prev > max(
                    0.28, 6.0 * se_unit / math.sqrt(max(s["n"], 1))):
                jumps += 1
            prev = max(prev, s["level"])
        last = segs[-1]
        tail_rise = last["slope"] * max(last["t1"] - last["t0"], 0.0)
        strong_slope = last["slope"] > 3.0 * last["slope_se"] and \
            tail_rise > max(0.12, 3.0 * se_unit)
        pre_level = median(y[:first_idx]) if first_idx else base
        lo = segs[i - 1]["a"] if i > 0 else 0
        delta = segs[i]["level"] - base
        k, scanned = refine_onset(first_idx, lo, pre_level, delta)
        if jumps >= 2 or strong_slope:
            # a gradual rise is detected late: report the cut a little
            # earlier (onset scans and kink fits chase baseline wander)
            return "sustained_rise", max(t[0], onset_time(first_idx) - 2.5)
        return "step_stable", onset_time(k)
    # One segment with a strong overall slope: a rise with no flat start.
    if m == 1:
        s = segs[0]
        rise = s["slope"] * max(s["t1"] - s["t0"], 0.0)
        if s["slope"] > 3.0 * s["slope_se"] and rise > 0.3:
            # onset where the fitted line leaves the starting level
            target = y[0] + 0.35 * rise
            for k in range(n):
                if y[k] > target:
                    return "sustained_rise", onset_time(k)
            return "sustained_rise", onset_time(n // 2)
    return "no_change", None


def solve(ts, vs):
    label, onset = classify(ts, vs)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        onset = min(max(onset, ts[0]), ts[-1])
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        ans = solve(data["timestamps"], data["values"])
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
