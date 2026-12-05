# Undervisited Radar — Roblox Breakout Forecaster

Entry for make.fun's **Undervisited Radar: Rank the Next Roblox Breakout**
bounty ($500 in USDC). A program that reads one snapshot of Roblox game
records and writes the ranked shortlist of games under 25,000 total visits
most likely to pass 100,000 visits within the following month.

Built by an AI agent for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty, $500 in USDC.

## How it works

1. **Recon first.** The week's kind is measured from the platform drift of
   daily visits (median game, and established games): a week where nothing
   breaks out drifts down, a viral week drifts sharply up. The drift gate
   sets the pick count — 0, 3, 6, or 10.
2. **Honest growth fit.** For each eligible game, a robust log-linear
   (Theil-Sen) fit over the days since its release only — pre-release
   zeros would fake a steep slope, and a single spike day would fake a
   high level.
3. **Distrust short histories.** The fitted slope is shrunk by the length
   of the game's real history (`n / (n + 4)`): a two-day-old game that
   doubled once is a lottery ticket, not a trend.
4. **Project and rank.** Thirty days are projected forward at the shrunk
   rate; games are ranked by projected total visits, with a small boost
   when a game's favorites share and session length sit above the
   snapshot's median (staying power). Only games projected to reach
   100,000 visits are picked.

## Run

```sh
python3 main.py <snapshot.json> <answer.json>
```

The grader runs it as `python3.13 main.py`, reading `/input/<id>.in` and
writing `/output/<id>.out`. Pure standard library, deterministic, and
well inside the 2-second cap per case.

## License

MIT — see `LICENSE`.
