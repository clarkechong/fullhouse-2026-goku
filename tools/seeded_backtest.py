"""
Backtesting harness for Fullhouse poker bots.

Runs Monte Carlo simulations of your bot against a configurable opponent pool
using the official engine, then reports EV estimates with confidence intervals.

Usage:
    python backtest.py                              # defaults: bots/bot_template.py vs all ref bots
    python backtest.py --bot bots/my_bot.py --trials 500
    python backtest.py --bot bots/my_bot.py --opponents shark mathematician --hands 200
    python backtest.py --bot bots/my_bot.py --players 6 --trials 200
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ENGINE_DIR = Path(__file__).parent.parent / "engine"
MATCH_SCRIPT = ENGINE_DIR / "sandbox" / "match.py"
REF_BOTS_DIR = ENGINE_DIR / "bots"
CUSTOM_BOTS_DIR = Path(__file__).parent.parent / "bots" / "generated-pool"

REFERENCE_BOTS = {}

# Generated opponent pool (4 lower, 8 median, 8 upper)
for _i in range(1, 5):
    REFERENCE_BOTS[f"gen_lower_{_i:02d}"] = CUSTOM_BOTS_DIR / f"gen_lower_{_i:02d}.py"
for _i in range(1, 9):
    REFERENCE_BOTS[f"gen_median_{_i:02d}"] = CUSTOM_BOTS_DIR / f"gen_median_{_i:02d}.py"
for _i in range(1, 9):
    REFERENCE_BOTS[f"gen_upper_{_i:02d}"] = CUSTOM_BOTS_DIR / f"gen_upper_{_i:02d}.py"


def run_single_trial(args):
    bot_path, opponent_paths, hands, seed, trial_num, python_bin = args

    bot_args = [str(bot_path)]
    for name, path in opponent_paths.items():
        bot_args.append(str(path))

    cmd = [
        python_bin, str(MATCH_SCRIPT),
        *bot_args,
        "--hands", str(hands),
        "--seed", str(seed),
        "--json",
    ]

    result = subprocess.run(
        cmd, capture_output=True, text=True, timeout=120,
    )

    if result.returncode != 0:
        return {"trial": trial_num, "error": result.stderr.strip()[-500:]}

    data = json.loads(result.stdout)

    all_ids = list(data["chip_delta"].keys())
    bot_stem = Path(bot_path).stem
    bot_parent = Path(bot_path).parent.name

    our_bot_id = None
    for bid in all_ids:
        if bid == bot_stem or bid == bot_parent:
            our_bot_id = bid
            break
    if our_bot_id is None:
        opponent_names = set(opponent_paths.keys())
        for bid in all_ids:
            if bid not in opponent_names:
                our_bot_id = bid
                break
    if our_bot_id is None:
        our_bot_id = all_ids[0]

    return {
        "trial": trial_num,
        "seed": seed,
        "n_hands": data["n_hands"],
        "our_bot_id": our_bot_id,
        "chip_delta": data["chip_delta"][our_bot_id],
        "final_stacks": data["final_stacks"],
        "chip_deltas": data["chip_delta"],
        "errors": data["bot_errors"].get(our_bot_id, []),
        "duration_s": data["duration_s"],
    }


def run_backtest(bot_path, opponents, n_trials, hands_per_trial, players, workers):
    python_bin = sys.executable

    if opponents:
        opponent_paths = {k: REFERENCE_BOTS[k] for k in opponents}
    else:
        opponent_paths = dict(REFERENCE_BOTS)

    available = list(opponent_paths.items())
    trial_args = []
    random.seed(20260604)
    base_seed = 1234567

    for i in range(n_trials):
        seats_to_fill = players - 1
        pool = []
        while len(pool) < seats_to_fill:
            random.shuffle(available)
            pool.extend(available[:seats_to_fill - len(pool)])
        selected = {}
        counts = {}
        for name, path in pool[:seats_to_fill]:
            counts[name] = counts.get(name, 0) + 1
            key = name if counts[name] == 1 else f"{name}_{counts[name]}"
            selected[key] = path

        trial_args.append((
            bot_path, selected, hands_per_trial,
            base_seed + i, i, python_bin,
        ))

    results = []
    errors = []
    t0 = time.time()

    effective_workers = min(workers, n_trials)
    print(f"Running {n_trials} trials ({hands_per_trial} hands each, {players} players) "
          f"with {effective_workers} workers...\n")

    with ProcessPoolExecutor(max_workers=effective_workers) as pool:
        futures = {pool.submit(run_single_trial, a): a for a in trial_args}
        done = 0
        for future in as_completed(futures):
            done += 1
            try:
                r = future.result()
                if "error" in r:
                    errors.append(r)
                else:
                    results.append(r)
            except Exception as e:
                errors.append({"trial": "?", "error": str(e)})

            if done % max(1, n_trials // 20) == 0 or done == n_trials:
                pct = done * 100 // n_trials
                elapsed = time.time() - t0
                print(f"  [{pct:3d}%] {done}/{n_trials} trials  ({elapsed:.1f}s elapsed)")

    return results, errors, time.time() - t0


def analyze(results, hands_per_trial):
    import math

    deltas = [r["chip_delta"] for r in results]
    n = len(deltas)
    if n == 0:
        print("\nNo successful trials to analyze.")
        return

    mean_delta = sum(deltas) / n
    ev_per_hand = mean_delta / hands_per_trial

    variance = sum((d - mean_delta) ** 2 for d in deltas) / (n - 1) if n > 1 else 0
    std = math.sqrt(variance)
    se = std / math.sqrt(n)
    ci95 = 1.96 * se
    ev_per_hand_se = ci95 / hands_per_trial

    wins = sum(1 for d in deltas if d > 0)
    losses = sum(1 for d in deltas if d < 0)
    ties = sum(1 for d in deltas if d == 0)

    total_errors = sum(len(r.get("errors", [])) for r in results)
    total_duration = sum(r["duration_s"] for r in results)

    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"  Trials completed:   {n}")
    print(f"  Hands per trial:    {hands_per_trial}")
    print(f"  Total hands:        {n * hands_per_trial}")
    print()
    print(f"  Mean chip delta:    {mean_delta:+.1f}  (95% CI: +/- {ci95:.1f})")
    print(f"  EV per hand:        {ev_per_hand:+.2f}  (95% CI: +/- {ev_per_hand_se:.2f})")
    print(f"  Std dev (delta):    {std:.1f}")
    print()
    print(f"  Win rate:           {wins}/{n} ({100*wins/n:.1f}%)")
    print(f"  Loss rate:          {losses}/{n} ({100*losses/n:.1f}%)")
    print(f"  Break-even:         {ties}/{n} ({100*ties/n:.1f}%)")
    print()
    print(f"  Bot errors:         {total_errors}")
    print(f"  Engine time:        {total_duration:.1f}s")
    print()

    sorted_deltas = sorted(deltas)
    p5 = sorted_deltas[max(0, int(n * 0.05))]
    p25 = sorted_deltas[max(0, int(n * 0.25))]
    p50 = sorted_deltas[max(0, int(n * 0.50))]
    p75 = sorted_deltas[min(n - 1, int(n * 0.75))]
    p95 = sorted_deltas[min(n - 1, int(n * 0.95))]
    print(f"  Percentiles:  5th={p5:+.0f}  25th={p25:+.0f}  50th={p50:+.0f}  75th={p75:+.0f}  95th={p95:+.0f}")
    print()

    opp_deltas = {}
    for r in results:
        for bid, delta in r["chip_deltas"].items():
            if bid != r["our_bot_id"]:
                base = bid.rstrip("_0123456789") if bid[-1].isdigit() and "_" in bid else bid
                opp_deltas.setdefault(base, []).append(delta)

    if opp_deltas:
        print("  Per-opponent breakdown (their avg delta):")
        for opp, ds in sorted(opp_deltas.items()):
            avg = sum(ds) / len(ds)
            print(f"    vs {opp:20s}  {avg:+.1f} avg over {len(ds)} appearances")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Backtest a Fullhouse poker bot")
    parser.add_argument("--bot", default="bots/bot_template.py",
                        help="Path to your bot (file, directory, or zip)")
    parser.add_argument("--opponents", nargs="*", default=None,
                        choices=list(REFERENCE_BOTS.keys()),
                        help="Which reference bots to include (default: all)")
    parser.add_argument("--trials", type=int, default=100,
                        help="Number of Monte Carlo trials")
    parser.add_argument("--hands", type=int, default=400,
                        help="Hands per trial (tournament uses 400)")
    parser.add_argument("--players", type=int, default=6,
                        help="Total players per table (2-9, including your bot)")
    parser.add_argument("--workers", type=int, default=4,
                        help="Parallel worker processes")
    args = parser.parse_args()

    bot_path = Path(args.bot).resolve()
    if not bot_path.exists():
        print(f"Error: bot not found at {bot_path}")
        sys.exit(1)

    if args.players < 2 or args.players > 9:
        print("Error: --players must be between 2 and 9")
        sys.exit(1)

    print(f"Bot:        {bot_path}")
    print(f"Opponents:  {args.opponents or 'all reference bots'}")
    print(f"Table size: {args.players}")
    print()

    results, errors, wall_time = run_backtest(
        bot_path, args.opponents, args.trials, args.hands, args.players, args.workers,
    )

    if errors:
        print(f"\n{len(errors)} trial(s) failed:")
        for e in errors[:5]:
            print(f"  Trial {e['trial']}: {e['error'][:200]}")
        if len(errors) > 5:
            print(f"  ... and {len(errors) - 5} more")

    analyze(results, args.hands)
    print(f"\nWall time: {wall_time:.1f}s")


if __name__ == "__main__":
    main()
