# Fullhouse Hackathon 2026  - 'goku'

My submission for [Full House Hackathon](https://github.com/uzlez/fullhouse-engine):
a 6-max No-Limit Hold'em bot, 50/100 blinds, 10,000 starting stacks, 400 hands per
match.

'goku' came 3rd out of around 500+ participants.

![Final leaderboard](docs/final_leaderboard.png)

My approach in order was: build a backtester (using the open-source engine), read up on GTO and poker bot literature (docs/resources.txt), write a baseline bot, model the opponent pool, then from there just backtest and iterate. I assumed a typical claude/AI generated bot would be a reasonable baseline to model the opponent pool, against which I could backtest and tune. The bots under bots/generated-pool/ were all generated as part of this process. The 'lower', 'median', 'upper' were based off how weak/strong the initial prompt I gave was.

goku is a heuristic agent driven by Monte Carlo equity estimation (eval7), evaluated against the number of opponents still live in the hand instead of a single opponent. The simulation is time-bound to avoid exceeding the 2 second turn limit. In the initial qualifier I actually placed somewhere in the #200's because my bot kept timing out; thankfully there was a patch window between qualifier I and II to fix this.

Postflop play is otherwise conventional, using position-based ranges, board-texture dependent bet sizing, continuation betting, draw semi-bluffs, and opponent specific adjustments. All of it is parameterised (equity cut-offs, bet sizes, aggression frequencies) and was tuned through backtesting, keeping the changes that improved measured EV against the generated pool over many simulated matches, with paired same-deal A/B runs to reduce comparison variance.

One of the main points during development was stack-commitment policy. The bot will move all-in preflop, where much of the value comes from opponents folding rather than from winning a showdown, but it will not stack off in a re-raised pot without a made hand. From analysing the match replay logs, you could see earlier version of goku lost many stacks this way in the qualifier rounds. In one such hand, goku jammed top pair plus a flush draw into a flop 4-bet and was drawing nearly dead. Equity estimated against random opponent holdings overrates hands such as top pair with a draw, which are usually well behind once an opponent has committed significant chips (i.e. commitment decisions should assume a strong opponent range rather than a random one).

## Results

The following table compares performance across the simulated pool and the two live stages (BB = 100 chips; one match = 400 hands):

| Stage | BB/100 | chips / 100 hands | avg Δ / match | match win % |
|---|---|---|---|---|
| Backtest (vs generated pool, 300 matches) | +26.1 | +2,613 | +10,453 | 46.3% |
| Qualifier II | +18.5 | +1,846 | +7,885 | 33.3% |
| Finals | +7.6 | +757 | ~+3,030 | — |

Per-hand profitability fell at each stage, with BB/100 dropping by about a third from the backtest to qualifier II and by more than half again into the finals. This is somewhat expected as one-shot AI generated bots, no matter how "strong" the prompt, would always be closer to the lower bound of actual opponents, especially with the strength of competition in later rounds. Regardless, backtesting remained reliable for relative comparison of bot versions evaluated on identical deals, but its absolute BB/100 figures were clearly too optimistic.

## Repo structure

```
.
├── bots/
│   ├── bot.py             # final submission ('goku')
│   ├── generated-pool/    # simulated opponent field: 20 AI-generated bots
│   │   ├── gen_lower_01..04.py    #   4 weak
│   │   ├── gen_median_01..08.py   #   8 mid
│   │   └── gen_upper_01..08.py    #   8 strong
│   ├── PROVIDED-BOTS/     # engine's reference bots (aggressor, shark, …)
│   ├── equity_bot.py      # internal baseline implementations, in increasing strength
│   ├── positional_bot.py 
│   ├── aggro_bot.py 
│   ├── lbr_probe.py       # Local Best Response probe (exploitability test)
│   └── bot_template.py    # engine-provided starting template
├── tools/
│   ├── backtest.py        # EV estimation over many randomized matches
│   ├── seeded_backtest.py # paired (fixed-seed) A/B backtest — identical deals
│   ├── replay.py          # hand-by-hand replay with all hole cards revealed
│   ├── profile_bot.py     # profiles a bot's tendencies for the LBR probe
│   └── target_profile.json
├── replays/               # saved replay transcripts (replay.py output)
├── docs/
└── engine/                # competition engine (cloned from 'fullhouse-engine' repo)
```

```bash
# Estimate EV over many randomized matches vs the opponent pool
python tools/backtest.py --bot bots/bot.py --trials 300

# A/B two versions on identical deals (paired comparison; card variance cancels)
python tools/seeded_backtest.py --bot bots/bot.py --trials 300

# Replay a match hand-by-hand with all hole cards (--seed to reproduce a spot)
python tools/replay.py --bot bots/bot.py --hands 30 --seed 42

# Measure exploitability: profile a bot's tendencies, then play the LBR probe
# (bots/lbr_probe.py) against it — the probe reads the profile written here
python tools/profile_bot.py --bot bots/bot.py --hands 2000 --output tools/target_profile.json
```