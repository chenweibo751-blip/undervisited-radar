#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games most likely to pass 100k visits
in the 30 days after a snapshot.

Pure standard library. For every *.in snapshot in the input directory it
writes a {"ranked": [...]} answer to the matching *.out file in the output
directory (input/output dirs from MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
falling back to /input and /output). Two explicit file arguments
(input, output) are also accepted.

Model: ensemble of a logistic regression and a ridge regression on
log 30-day outcome, both over the same 16 game features, blended
0.85 / 0.15. Fitted weights live in weights.json next to this file.
Pick rule: a platform-drift gate outputs an empty list when the week
looks like a no-breakout week; otherwise k in 1..10 is chosen to
maximize the expected checker score.
"""
import json
import math
import os
import sys

os.umask(0o022)

_HERE = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS = os.path.join(_HERE, "weights.json")

FEATS = ["slope", "log_level", "log_visits", "favr", "sess", "log_days",
         "spike", "elevated", "accel", "new", "log_reach", "n_hist",
         "drift7", "lf", "day1", "launch_vol"]

MAX_VISITS = 25000
MAX_DAYS = 90
BREAKOUT = 100000


def _load_weights():
    with open(_WEIGHTS, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _ols(xs, ys):
    """Least-squares slope and intercept of ys on xs."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return slope, my - slope * mx


def _robust_log_fit(hist):
    """Log-linear fit of daily counts, dropping one-day spikes once.
    Returns (slope, fitted level on the last day, spike ratio)."""
    n = len(hist)
    if n == 0:
        return 0.0, 0.0, 1.0
    xs = list(range(n))
    ys = [math.log(x + 1.0) for x in hist]
    slope, inter = _ols(xs, ys)
    fitted = [inter + slope * x for x in xs]
    resid = [y - f for y, f in zip(ys, fitted)]
    keep = [i for i, r in enumerate(resid) if r <= math.log(3.0)]
    if 3 <= len(keep) < n:
        slope, inter = _ols([xs[i] for i in keep], [ys[i] for i in keep])
    level = math.exp(inter + slope * (n - 1)) - 1.0
    level = max(level, 0.0)
    spike_ratio = max(hist) / max(level, 1.0)
    return slope, level, spike_ratio


def _slope_of(hist):
    if len(hist) < 2:
        return 0.0
    xs = list(range(len(hist)))
    ys = [math.log(x + 1.0) for x in hist]
    slope, _ = _ols(xs, ys)
    return slope


def game_features(g, drift):
    """The 16 features the fitted models expect. Missing fields fall
    back to neutral defaults so a short/ragged record cannot crash a run."""
    d = g.get("daily_visits") or []
    nd = len(d)
    days = g.get("days_since_release") or 1
    n = min(days, nd)
    hist = d[nd - n:] if n > 0 else list(d)
    slope, level, spike_ratio = _robust_log_fit(hist)
    base_n = max(1, len(hist) // 2)
    base = sum(hist[:base_n]) / base_n if hist else 0.0
    last7 = hist[-7:]
    thr = 1.5 * base if base > 0 else 0.0
    elevated = (sum(1 for x in last7 if x > thr) / len(last7)) if last7 else 0.0
    visits = g.get("visits") or 0
    favr = g.get("favorites", 0) / visits if visits else 0.0
    sess = g.get("avg_session_min") or 0.0
    half = max(2, len(hist) // 2)
    accel = _slope_of(hist[-half:]) - _slope_of(hist[:half])
    gcap = min(max(slope, -0.05), 0.25)
    if gcap > 0:
        grow = sum((1.0 + gcap) ** t for t in range(1, 15))
        flat = 16.0 * (1.0 + gcap) ** 14
        proj = level * (grow + flat)
    else:
        proj = level * 30.0
    log_reach = math.log((proj + visits) / float(BREAKOUT))
    log_reach = max(-3.0, min(2.0, log_reach))
    shrunk = slope * (len(hist) / (len(hist) + 3.0))
    d7, lf = drift
    last_day = hist[-1] if hist else 0
    launch_vol = math.log1p(last_day) if days <= 2 else 0.0
    return {
        "slope": shrunk,
        "log_level": math.log1p(level),
        "log_visits": math.log1p(visits),
        "favr": favr,
        "sess": sess / 10.0,
        "log_days": math.log(days) if days > 0 else 0.0,
        "spike": math.log1p(spike_ratio),
        "elevated": elevated,
        "accel": accel,
        "new": 1.0 if days <= 3 else 0.0,
        "log_reach": log_reach,
        "n_hist": math.log(len(hist)) if hist else 0.0,
        "drift7": d7,
        "lf": lf,
        "day1": 1.0 if days == 1 else 0.0,
        "launch_vol": launch_vol,
    }


def platform_drift(games):
    """Drift of established games' total daily visits: (7-day ratio,
    last/first ratio). A viral week drifts up, a quiet week down, a
    no-breakout week slower and weaker still."""
    est = [g for g in games if (g.get("visits") or 0) >= MAX_VISITS
           and (g.get("daily_visits") or [])]
    if not est:
        return 1.0, 1.0
    nd = min(len(g["daily_visits"]) for g in est)
    if nd == 0:
        return 1.0, 1.0
    drift = [sum(g["daily_visits"][day] for g in est) for day in range(nd)]
    half = max(1, nd // 2)
    first = sum(drift[:half]) / half if sum(drift[:half]) > 0 else 0.0
    last = sum(drift[-half:]) / half
    d7 = last / first if first > 0 else 1.0
    lf = drift[-1] / drift[0] if drift[0] > 0 else 1.0
    return d7, lf


def _sigmoid(z):
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def _norm_cdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def breakout_prob(feat, w):
    """Ensemble probability that this game breaks out."""
    lr = w["logreg"]
    z = sum((feat[k] - m) / s * c
            for k, m, s, c in zip(FEATS, lr["mu"], lr["sd"], lr["w"][:-1]))
    z += lr["w"][-1]
    p_lr = _sigmoid(z)
    rg = w["ridge"]
    pred = sum((feat[k] - m) / s * c
               for k, m, s, c in zip(FEATS, rg["mu"], rg["sd"], rg["w"][:-1]))
    pred += rg["w"][-1]
    p_r = _norm_cdf((pred - rg["log100k"]) / rg["sigma"])
    return w["alpha"] * p_lr + (1.0 - w["alpha"]) * p_r


def _w(rank):
    return 1.0 / math.log2(rank + 1)


def rank_snapshot(snapshot, w):
    """Return the ranked list of game ids (at most 10, maybe empty)."""
    games = snapshot.get("games", [])
    drift = platform_drift(games)
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= MAX_VISITS:
            continue
        if (g.get("days_since_release") or 1) >= MAX_DAYS:
            continue
        feat = game_features(g, drift)
        scored.append((breakout_prob(feat, w), g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    max_p = scored[0][0]
    # No-breakout gate: a weak platform (last/first drift under 0.88)
    # with no strong candidate means an empty week.
    if drift[1] < 0.88 and max_p < 0.5:
        return []
    bhat = sum(p for p, _ in scored)
    bhat = min(max(bhat, 0.0), 20.0)
    best_k, best_e = 1, -1.0
    for k in range(1, 11):
        num = sum(scored[i][0] * _w(i + 1) for i in range(min(k, len(scored))))
        m = max(k, int(round(bhat)))
        den = sum(_w(i + 1) for i in range(m))
        e = num / den if den else 0.0
        if e > best_e:
            best_e, best_k = e, k
    return [gid for _, gid in scored[:best_k]]


def _input_dir():
    return os.environ.get("MAKEFUN_INPUT_DIR") or "/input"


def _output_dir():
    return os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"


def main(argv):
    w = _load_weights()
    if len(argv) >= 3:
        jobs = [(argv[1], argv[2])]
    else:
        in_dir = _input_dir()
        out_dir = _output_dir()
        os.makedirs(out_dir, exist_ok=True)
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
        if not names and os.path.isfile(in_dir):
            names = [os.path.basename(in_dir)]
            in_dir = os.path.dirname(in_dir) or "."
        jobs = [(os.path.join(in_dir, n),
                 os.path.join(out_dir, n[:-3] + ".out")) for n in names]
    for in_path, out_path in jobs:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank_snapshot(snapshot, w)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
