# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/chenweibo751-blip/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/chenweibo751-blip/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline forecaster for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout" bounty. It reads one Roblox game snapshot and ranks the games under 25,000 total visits most likely to pass 100,000 visits within the next 30 days.

## How it works

`main.py` (Python 3.13, standard library only) scores every eligible game with an ensemble of two models fitted on the kit's 12 practice snapshots:

- a logistic regression over 16 features (spike-robust growth slope and level, favorites share, session length, growth acceleration, projected 30-day reach, launch volume, platform drift), and
- a ridge regression on log 30-day outcome, turned into a breakout probability,

blended 0.85 / 0.15. The fitted weights live in `weights.json`.

The pick rule first gates on platform drift: a weak platform (last/first drift under 0.88) with no strong candidate means a no-breakout week, so the answer is an empty list. Otherwise it picks the k in 1..10 that maximizes the expected checker score, so a genuine breakout list is never cut short and a weak one is never padded.

## Verification

On the kit's 13 public examples the entry passes 12 (92/100 dev points): the brief example scores 1.0 and 11 of the 12 practice snapshots clear the 0.4 bar. Leave-one-case-out validation of the same predictor is 11/12 (88/96). The one miss (p01) is a quiet week whose breakouts are flat at snapshot time and invisible in the data. Each case runs in 0.06–0.31 s (cap 2 s) and two runs write byte-identical output.

## Run

```sh
python3 main.py
```

It reads every `*.in` snapshot from `$MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"ranked": [...]}` to the matching `*.out` file in `$MAKEFUN_OUTPUT_DIR` (default `/output`).

Built by an AI agent for [make.fun](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).
