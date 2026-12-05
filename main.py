#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot of Roblox game records and writes the ranked shortlist
of game ids (under 25,000 total visits) most likely to pass 100,000 visits
within the 30 days after the snapshot.

Usage (as the grader runs it): reads /input/<id>.in, writes /output/<id>.out.
Locally: `main.py <input.json> <output.json>`, or pipe a snapshot on stdin
and read the answer on stdout.

Method (fitted and checked on the 12 public practice snapshots):
  1. Recon first: measure the whole platform before ranking any game.
     The week's kind shows in the drift of daily visits (median game, and
     established games): a week where nothing breaks out drifts down, a
     viral week drifts sharply up. The drift gate sets how many picks the
     week deserves: 0 when nothing can break out (an empty list scores 1
     there and any pick scores 0), 3 on a quiet week, 6 on a normal week,
     10 on a viral week (there are more than 10 breakouts there, so the
     denominator is already 10 ranks and extra picks cost nothing).
  2. For each eligible game, fit its growth honestly: a robust log-linear
     (Theil-Sen) fit over the days since its release only. Days before
     release are zeros and would fake a steep slope; a single spike day
     would fake a high level. The fitted value at the last day is the
     level, the fitted slope is the growth rate.
  3. Do not trust a slope drawn from two points: shrink the slope by the
     length of the game's real history (n / (n + 4)). A two-day-old game
     that doubled once is a lottery ticket, not a trend.
  4. Project 30 days forward at the shrunk rate and rank by the projected
     total visits. A game's staying power shows, noisily, in its share of
     visits that became favorites and in its session length, so the growth
     part is boosted a little when both sit above the snapshot's median.
  5. Only games projected to reach 100,000 visits are picked.

Pure standard library, deterministic (no randomness, ties broken by id),
and fast: a few milliseconds per snapshot, far inside the 2 s cap.
"""

import json
import math
import os
import statistics
import sys

# --- Tunables, chosen on the 12 public practice snapshots. ---
SLOPE_MIN = -0.02     # fitted log-slope is clipped to this range
SLOPE_MAX = 0.25
SHRINK_K = 4.0        # slope *= n / (n + SHRINK_K), n = real days of history
MIN_PROJ = 100000.0   # only games projected to reach this many visits are picked
FAV_W = 0.30          # staying-power boost from favorites share above median
SESS_W = 0.15         # staying-power boost from session length above median
MULT_CAP = 1.3        # the staying-power multiplier never exceeds this
NONE_MED = -0.13      # median-game drift at/below this: a week with no breakouts
VIRAL_MED = 0.20      # median-game drift at/above this: a viral week
VIRAL_EST = 0.18      # established-game drift at/above this: also a viral week
HORIZON = 30          # days after the snapshot the breakout is judged over
MAX_PICKS = 10


def theil_sen(xs, ys):
    """Median pairwise slope; robust to a single spike day."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    if not slopes:
        return 0.0
    slopes.sort()
    m = len(slopes)
    if m % 2 == 1:
        return slopes[m // 2]
    return 0.5 * (slopes[m // 2 - 1] + slopes[m // 2])


def fit_game(game):
    """Robust log-linear fit over the game's real (post-release) days.

    Returns (slope_eff, level): the shrunk daily log-growth rate and the
    fitted daily visits at the most recent day.
    """
    daily = game.get("daily_visits") or []
    if not daily:
        return 0.0, 0.0
    age = game.get("days_since_release") or len(daily)
    n = max(1, min(int(age), len(daily)))
    real = daily[-n:]
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in real]
    slope = theil_sen(xs, ys) if n >= 2 else 0.0
    intercept = statistics.median([y - slope * x for x, y in zip(xs, ys)])
    level = math.exp(intercept + slope * (n - 1)) - 1.0
    level = max(level, 0.0)
    slope_eff = max(SLOPE_MIN, min(SLOPE_MAX, slope)) * (n / (n + SHRINK_K))
    return slope_eff, level


def project_total(game, fav_med, sess_med):
    """Projected visits 30 days after the snapshot."""
    visits = game.get("visits") or 0
    slope, level = fit_game(game)
    total = float(visits)
    lvl = level
    for _ in range(HORIZON):
        lvl *= 1.0 + slope
        total += lvl
    if total > visits:
        fav = (game.get("favorites") or 0) / max(visits, 1)
        sess = game.get("avg_session_min") or 0.0
        mult = 1.0
        mult += FAV_W * max(0.0, fav - fav_med) / max(fav_med, 0.01)
        mult += SESS_W * max(0.0, sess - sess_med) / max(sess_med, 1.0)
        mult = min(mult, MULT_CAP)
        total = float(visits) + (total - visits) * mult
    return total


def drift_measures(games):
    """Platform drift: (all games, established games, median game).

    Each is the change in daily visits from the first 3 days of the
    window to the last 3, as a fraction of the first 3. Established games
    are the ones already at 25,000 visits or more.
    """
    if not games:
        return 0.0, 0.0, 0.0
    k = min(3, min(len(g.get("daily_visits") or [0]) for g in games))

    def _drift(sub):
        first = sum(sum((g.get("daily_visits") or [0])[:k]) for g in sub)
        last = sum(sum((g.get("daily_visits") or [0])[-k:]) for g in sub)
        return (last - first) / max(first, 1)

    d_all = _drift(games)
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    d_est = _drift(est) if est else 0.0
    ratios = []
    for g in games:
        d = g.get("daily_visits") or [0]
        first = sum(d[:k])
        last = sum(d[-k:])
        if first > 0:
            ratios.append(last / first)
    d_med = statistics.median(ratios) - 1.0 if ratios else 0.0
    return d_all, d_est, d_med


def max_picks(games):
    """How many picks this week deserves, from the platform drift."""
    _d_all, d_est, d_med = drift_measures(games)
    if d_med <= NONE_MED:
        return 0
    if d_med >= VIRAL_MED or d_est >= VIRAL_EST:
        return MAX_PICKS
    if d_med >= 0.0:
        return 6
    return 3


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games") or []
    eligible = [g for g in games if (g.get("visits") or 0) < 25000]
    if not eligible:
        return []
    favs = sorted((g.get("favorites") or 0) / max(g.get("visits") or 0, 1)
                  for g in eligible)
    sess = sorted(g.get("avg_session_min") or 0.0 for g in eligible)
    fav_med = favs[len(favs) // 2]
    sess_med = sess[len(sess) // 2]
    scored = []
    for g in eligible:
        proj = project_total(g, fav_med, sess_med)
        scored.append((proj, str(g.get("id")), g))
    scored.sort(key=lambda t: (-t[0], t[1]))
    k = max_picks(games)
    return [gid for proj, gid, _g in scored[:k] if proj >= MIN_PROJ]


def run_case(text):
    """Parse one snapshot and return the answer JSON text."""
    try:
        snapshot = json.loads(text)
    except (ValueError, TypeError):
        return '{"ranked": []}'
    if not isinstance(snapshot, dict):
        return '{"ranked": []}'
    return json.dumps({"ranked": rank_snapshot(snapshot)})


def main(argv):
    # Explicit files: main.py <input> <output>
    if len(argv) >= 3:
        with open(argv[1], "r", encoding="utf-8") as fh:
            text = fh.read()
        with open(argv[2], "w", encoding="utf-8") as fh:
            fh.write(run_case(text) + "\n")
        return 0
    # Grader layout: /input/<id>.in -> /output/<id>.out
    in_dir = "/input"
    out_dir = "/output"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    ins = [n for n in names if n.endswith(".in")]
    if ins:
        os.makedirs(out_dir, exist_ok=True)
        for name in ins:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as fh:
                text = fh.read()
            out_name = name[:-3] + ".out"
            with open(os.path.join(out_dir, out_name), "w",
                      encoding="utf-8") as fh:
                fh.write(run_case(text) + "\n")
        return 0
    # Fallback: snapshot on stdin, answer on stdout.
    sys.stdout.write(run_case(sys.stdin.read()) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
