#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Approach, in short:
  1. Read the week's drift from the established games (>= 25k visits). A
     platform drifting down means a week where nothing breaks out, so the
     answer is empty; drifting up means a viral week, so up to 10 picks.
  2. For each eligible game (< 25k visits), fit a Theil-Sen log-linear trend
     to its daily visits after release. The slope is shrunk by n / (n + 4)
     (a slope from two days of data is mostly luck), and the 30-day total is
     projected from that fit. A single spike day is capped first, so one
     viral day cannot fake a trend.
  3. Staying power (favorites share and session length above the snapshot
     median) lifts the projection: games people keep and play long are the
     ones whose growth lasts. A short history is discounted a second time
     (weight n / (n + 6)): a four-day rise is weak evidence next to a
     fourteen-day one, and new launches are where the one-day spikes live.

Standard library only, deterministic: ties break by game id ascending.
Reads /input/<id>.in and writes /output/<id>.out (the contest's file mode);
with explicit arguments it reads argv[1] and writes argv[2]; with no
arguments it falls back to stdin/stdout for local testing.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25_000
BREAKOUT = 100_000
HORIZON_DAYS = 30
MAX_PICKS = 10
SPIKE_CAP = 2.5          # cap one day at 2.5x the median daily count
STAY_BOOST = 0.25        # per staying-power signal above the median

# Drift of the established games (median week-2 / week-1 ratio) -> (kind, cap).
# Calibrated on the 12 public practice snapshots: no-breakout weeks sit at
# 0.84-0.87, quiet at 0.92-0.97, normal at 1.00-1.03, viral at 1.20-1.25.
DRIFT_NONE = 0.892
DRIFT_QUIET = 0.985
DRIFT_VIRAL = 1.115

# Minimum projected total a pick must clear, by week kind. A quiet week has
# only 2-4 breakouts, so a pick must really clear the bar; a viral week has
# 11-18, so filling the list is nearly free and a lower bar finds more.
THRESHOLD = {"quiet": 100_000, "normal": 80_000, "viral": 60_000}
CAP = {"none": 0, "quiet": 3, "normal": 6, "viral": 10}


def median(xs):
    return statistics.median(xs) if xs else 0.0


def theil_sen_log(points):
    """Robust log-linear fit. points: [(day, visits), ...] with visits > 0.

    Returns (slope, intercept) of log(visits) ~ intercept + slope * day,
    slope as the median of all pairwise slopes, intercept as the median
    residual. With fewer than two points the slope is 0.
    """
    pts = [(d, math.log(v)) for d, v in points if v > 0]
    n = len(pts)
    if n == 0:
        return 0.0, 0.0, 0
    if n == 1:
        return 0.0, pts[0][1], 1
    slopes = []
    for a in range(n):
        for b in range(a + 1, n):
            dx = pts[b][0] - pts[a][0]
            if dx:
                slopes.append((pts[b][1] - pts[a][1]) / dx)
    slope = median(slopes)
    intercept = median([y - slope * x for x, y in pts])
    return slope, intercept, n


def despike(daily):
    """Cap each day at SPIKE_CAP x the median daily count of the snapshot.

    One day's spike fades within days, so it must not set the level. A
    median of zero (a game mostly unreleased) leaves the series alone.
    """
    m = median(daily)
    if m <= 0:
        return list(daily)
    cap = SPIKE_CAP * m
    return [v if v < cap else cap for v in daily]


def project_total(game):
    """Projected total visits 30 days after the snapshot for one game."""
    daily = despike(game["daily_visits"])
    first_day = max(0, len(daily) - game["days_since_release"])
    points = [(i, daily[i]) for i in range(first_day, len(daily))]
    slope, intercept, n = theil_sen_log(points)
    if n == 0:
        return game["visits"], 0
    # Shrink the slope: a trend from few days of history is mostly noise.
    # The fit stays anchored at the window's start, so shrinking the slope
    # also discounts the level of a steep recent rise -- a rise that fast
    # rarely lasts the whole month. Clamp against runaway exponentials.
    slope = slope * n / (n + 4)
    slope = max(-1.0, min(1.0, slope))
    last = len(daily) - 1
    level = math.exp(intercept + slope * last)
    total = float(game["visits"])
    for k in range(1, HORIZON_DAYS + 1):
        total += level * math.exp(slope * k)
    return total, n


def week_kind(games):
    """Classify the week from the drift of the established games.

    Returns one of 'none', 'quiet', 'normal', 'viral'. The drift is the
    median, over established games, of (week-2 daily sum / week-1 daily
    sum). Falls back to all games if a snapshot somehow has no established
    ones, and to 'normal' if no ratio can be formed at all.
    """
    ndays = len(games[0]["daily_visits"]) if games else 0
    half = max(1, ndays // 2)
    for pool in ([g for g in games if g["visits"] >= ELIGIBLE_MAX], games):
        ratios = []
        for g in pool:
            w1 = sum(g["daily_visits"][:half])
            w2 = sum(g["daily_visits"][half:])
            if w1 > 0:
                ratios.append(w2 / w1)
        if ratios:
            drift = median(ratios)
            if drift < DRIFT_NONE:
                return "none"
            if drift < DRIFT_QUIET:
                return "quiet"
            if drift < DRIFT_VIRAL:
                return "normal"
            return "viral"
    return "normal"


def rank_games(games):
    eligible = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    if not eligible:
        return []
    kind = week_kind(games)
    cap = CAP[kind]
    if cap == 0:
        return []
    fav_median = median([g["favorites"] / max(1, g["visits"]) for g in eligible])
    sess_median = median([g.get("avg_session_min", 0) for g in eligible])
    threshold = THRESHOLD[kind]
    scored = []
    for g in eligible:
        total, n = project_total(g)
        boost = 1.0
        if g["favorites"] / max(1, g["visits"]) > fav_median:
            boost += STAY_BOOST
        if g.get("avg_session_min", 0) > sess_median:
            boost += STAY_BOOST
        # A short history is weak evidence: a 2-day rise must not outrank
        # a 14-day one on level alone. Weight by n / (n + 6).
        scored.append((total * boost * n / (n + 6), g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [gid for score, gid in scored if score >= threshold][:cap]


def resolve_paths(argv):
    """Return (input_path, output_path); None means stdin/stdout."""
    if len(argv) > 1:
        in_path = argv[1]
        out_path = argv[2] if len(argv) > 2 else None
        if out_path is None and "/input/" in in_path:
            stem = os.path.basename(in_path).rsplit(".", 1)[0]
            out_path = "/output/" + stem + ".out"
        return in_path, out_path
    if os.path.isdir("/input"):
        ins = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
        if len(ins) == 1:
            stem = ins[0].rsplit(".", 1)[0]
            return "/input/" + ins[0], "/output/" + stem + ".out"
    return None, None


def main(argv):
    in_path, out_path = resolve_paths(argv)
    if in_path is None:
        data = json.load(sys.stdin)
    else:
        with open(in_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    games = data.get("games", [])
    ranked = rank_games(games) if games else []
    text = json.dumps({"ranked": ranked}, separators=(",", ":"))
    if out_path is None:
        sys.stdout.write(text + "\n")
    else:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main(sys.argv)
