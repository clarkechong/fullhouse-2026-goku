Working on a poker bot hackathon.

See https://github.com/uzlez/fullhouse-engine for engine and documentation.

## Game rules

- A match is 400 hands between a fixed table of bots.
- Each bot starts a match with 10,000 chips.
- A table seats 6 bots (6-max format).
- Blinds are fixed at 50/100 (small blind / big blind) for the entire match.

- preflop   = before 3 house cards
- flop      = 3 house cards revealed
- turn      = 4th house card revealed
- river     = 5th house card revealed

## Backtesting

### EV estimation (tools/backtest.py)

Runs Monte Carlo simulations — many matches with different random seeds — to estimate your bot's expected value.

```
python tools/backtest.py                                              # defaults: bots/bot_template.py, 100 trials, 400 hands, 6 players
python tools/backtest.py --bot bots/my_bot.py --trials 500            # more trials = tighter confidence interval
python tools/backtest.py --bot bots/my_bot.py --opponents gen_upper_01 gen_upper_02   # pick specific opponents
python tools/backtest.py --bot bots/my_bot.py --players 3 --hands 200 --workers 8
```

Parameters:
- `--bot` — path to your bot file/dir/zip (default: bots/bot_template.py)
- `--trials` — number of independent matches to run (default: 100)
- `--hands` — hands per match (default: 400, same as tournament)
- `--players` — table size 2-9 (default: 6)
- `--opponents` — subset of the 20 generated-pool bots: gen_lower_01–04, gen_median_01–08, gen_upper_01–08 (default: all)
- `--workers` — parallel processes (default: 4)

Output: mean chip delta, EV/hand with 95% CI, win rate, percentile distribution, per-opponent breakdown.

100 trials x 400 hands takes ~30s. Use 500+ trials for publishable numbers.

### Hand replay (tools/replay.py)

Runs a match and prints every action in readable text. Shows all players' hole cards, who's leading at each street, and who would have won if hands played out to river.

```
python tools/replay.py                                                # defaults: bot_template vs the generated pool, 10 hands
python tools/replay.py --bot bots/my_bot.py --hands 30 --seed 42
python tools/replay.py --bot bots/my_bot.py --opponents gen_upper_01 gen_lower_02
python tools/replay.py --save replays/custom_name.txt                 # override auto-naming
```

Parameters:
- `--bot`, `--opponents`, `--hands`, `--players` — same as backtest
- `--seed` — deterministic seed; same seed = same card runout, useful for A/B testing bot changes
- `--save` — override output path (default: auto-saves to replays/DDMM_HH-MM-SS_botname.txt)

Output auto-saves to `replays/`. Use `--seed` to reproduce exact scenarios.

