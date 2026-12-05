# Undervisited Radar

A program that ranks the Roblox games under 25,000 visits most likely to
pass 100,000 visits within the next 30 days. Python 3, standard library
only, deterministic.

## How it works

1. **Week drift gate.** The median week-2/week-1 daily-visits ratio of the
   established games (25k+ visits) tells the kind of week: drifting down
   means nothing breaks out (answer: empty list), flat means a normal week,
   drifting up means a viral week. The pick cap follows the kind: 0 / 3 /
   6 / 10.
2. **Robust growth projection.** For each eligible game, a Theil-Sen
   log-linear fit over its daily visits after release (a one-day spike is
   capped first, so it cannot fake a trend). The slope is shrunk by
   n/(n+4) — a trend from two days of data is mostly luck — and the total
   is projected 30 days out.
3. **Staying power.** Favorites share and session length above the snapshot
   median lift the projection: games people keep and play long are the ones
   whose growth lasts.

## Run

```sh
python3 main.py /input/<id>.in /output/<id>.out
```

With no arguments it reads stdin and writes stdout (local testing only;
the grader uses the file mode).
