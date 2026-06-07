"""
Profile a target bot's behavioral tendencies over many hands.
Outputs a JSON profile that the LBR probe uses to exploit it.

Usage:
    python tools/profile_bot.py --bot bots/bot.py --hands 2000 --output tools/target_profile.json
"""
import argparse
import importlib.util
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "engine"))
from engine.game import PokerEngine, STARTING_STACK, BIG_BLIND

BOTS_DIR = Path(__file__).parent.parent / "bots"


def load_bot(path):
    spec = importlib.util.spec_from_file_location("bot", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decide


def simple_opponent(game_state):
    """Neutral opponent: plays basic pot-odds poker. Not exploitative."""
    if game_state.get("type") == "warmup":
        return {"ok": True}
    can_check = game_state.get("can_check", False)
    owed = game_state.get("amount_owed", 0)
    pot = game_state.get("pot", 0)

    if can_check:
        if random.random() < 0.3:
            min_r = game_state.get("min_raise_to", 200)
            return {"action": "raise", "amount": min_r}
        return {"action": "check"}
    if owed > 0:
        pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
        if pot_odds < 0.35 or random.random() < 0.15:
            return {"action": "call"}
    return {"action": "fold"}


def profile_bot(bot_path, n_hands, n_opponents=3):
    target_decide = load_bot(bot_path)
    target_id = "target"

    opp_ids = [f"opp_{i}" for i in range(n_opponents)]
    all_ids = [target_id] + opp_ids
    decide_fns = {target_id: target_decide}
    for oid in opp_ids:
        decide_fns[oid] = simple_opponent

    stats = {
        "preflop": defaultdict(int),
        "flop": defaultdict(int),
        "turn": defaultdict(int),
        "river": defaultdict(int),
        "facing_bet": defaultdict(int),
        "facing_check": defaultdict(int),
        "cbet": {"opportunities": 0, "made": 0},
        "overall": defaultdict(int),
    }

    stacks = {bid: STARTING_STACK for bid in all_ids}
    was_pfr = False

    for hand_num in range(n_hands):
        alive = [bid for bid in all_ids if stacks[bid] > 0]
        if target_id not in alive or len(alive) < 2:
            stacks = {bid: STARTING_STACK for bid in all_ids}
            alive = list(all_ids)

        seed = hand_num * 7919 + 42
        engine = PokerEngine(
            hand_id=f"prof_{hand_num:05d}",
            bot_ids=alive,
            dealer_seat=hand_num % len(alive),
            starting_stacks={bid: stacks[bid] for bid in alive},
            seed=seed,
        )
        state = engine.start_hand()
        was_pfr = False
        street = "preflop"
        first_postflop_action_by_target = False

        steps = 0
        while state.get("type") == "action_request":
            seat = state["seat_to_act"]
            bid = alive[seat]
            action = decide_fns[bid](state)
            if not isinstance(action, dict) or "action" not in action:
                action = {"action": "fold"}

            if bid == target_id:
                act = action.get("action", "fold")
                can_check = state.get("can_check", False)
                owed = state.get("amount_owed", 0)

                stats[street][act] += 1
                stats["overall"][act] += 1
                stats["overall"]["decisions"] += 1

                if can_check:
                    stats["facing_check"][act] += 1
                    stats["facing_check"]["total"] += 1
                elif owed > 0:
                    stats["facing_bet"][act] += 1
                    stats["facing_bet"]["total"] += 1

                if street == "preflop" and act in ("raise", "all_in"):
                    was_pfr = True

                if street == "flop" and was_pfr and not first_postflop_action_by_target:
                    first_postflop_action_by_target = True
                    stats["cbet"]["opportunities"] += 1
                    if act in ("raise", "all_in"):
                        stats["cbet"]["made"] += 1

            prev_street = engine.street
            state = engine.apply_action(seat, action)
            if engine.street != street:
                street = engine.street
                first_postflop_action_by_target = False

            steps += 1
            if steps > 500:
                break

        if state.get("type") == "hand_complete":
            for bid, s in state.get("final_stacks", {}).items():
                stacks[bid] = s

    # Compute derived stats
    total = max(stats["overall"].get("decisions", 1), 1)
    profile = {
        "hands_profiled": n_hands,
        "fold_rate": stats["overall"].get("fold", 0) / total,
        "check_rate": stats["overall"].get("check", 0) / total,
        "call_rate": stats["overall"].get("call", 0) / total,
        "raise_rate": (stats["overall"].get("raise", 0) + stats["overall"].get("all_in", 0)) / total,

        "fold_to_bet": stats["facing_bet"].get("fold", 0) / max(stats["facing_bet"].get("total", 1), 1),
        "call_vs_bet": stats["facing_bet"].get("call", 0) / max(stats["facing_bet"].get("total", 1), 1),
        "raise_vs_bet": (stats["facing_bet"].get("raise", 0) + stats["facing_bet"].get("all_in", 0)) / max(stats["facing_bet"].get("total", 1), 1),

        "bet_when_checked_to": (stats["facing_check"].get("raise", 0) + stats["facing_check"].get("all_in", 0)) / max(stats["facing_check"].get("total", 1), 1),
        "check_when_checked_to": stats["facing_check"].get("check", 0) / max(stats["facing_check"].get("total", 1), 1),

        "cbet_rate": stats["cbet"]["made"] / max(stats["cbet"]["opportunities"], 1),
        "cbet_opportunities": stats["cbet"]["opportunities"],

        "preflop_fold": stats["preflop"].get("fold", 0) / max(sum(stats["preflop"].values()), 1),
        "preflop_raise": (stats["preflop"].get("raise", 0) + stats["preflop"].get("all_in", 0)) / max(sum(stats["preflop"].values()), 1),

        "river_fold_to_bet": 0,
        "river_call_to_bet": 0,

        "per_street": {},
    }

    for st in ("preflop", "flop", "turn", "river"):
        st_total = max(sum(stats[st].values()), 1)
        profile["per_street"][st] = {
            "fold": stats[st].get("fold", 0) / st_total,
            "check": stats[st].get("check", 0) / st_total,
            "call": stats[st].get("call", 0) / st_total,
            "raise": (stats[st].get("raise", 0) + stats[st].get("all_in", 0)) / st_total,
            "total_decisions": sum(stats[st].values()),
        }

    return profile


def main():
    parser = argparse.ArgumentParser(description="Profile a bot's behavioral tendencies")
    parser.add_argument("--bot", required=True, help="Path to bot to profile")
    parser.add_argument("--hands", type=int, default=3000, help="Number of hands")
    parser.add_argument("--output", default="tools/target_profile.json")
    args = parser.parse_args()

    print(f"Profiling {args.bot} over {args.hands} hands...")
    profile = profile_bot(args.bot, args.hands)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(profile, f, indent=2)

    print(f"\nProfile saved to {args.output}")
    print(f"\nKey tendencies:")
    print(f"  Fold rate:        {profile['fold_rate']:.1%}")
    print(f"  Fold to bet:      {profile['fold_to_bet']:.1%}")
    print(f"  Raise rate:       {profile['raise_rate']:.1%}")
    print(f"  C-bet rate:       {profile['cbet_rate']:.1%} ({profile['cbet_opportunities']} opportunities)")
    print(f"  Bet when checked: {profile['bet_when_checked_to']:.1%}")
    print(f"  Preflop fold:     {profile['preflop_fold']:.1%}")
    print(f"  Preflop raise:    {profile['preflop_raise']:.1%}")
    print(f"\n  Per-street breakdown:")
    for st in ("preflop", "flop", "turn", "river"):
        ps = profile["per_street"][st]
        print(f"    {st:8s}  fold={ps['fold']:.1%}  check={ps['check']:.1%}  call={ps['call']:.1%}  raise={ps['raise']:.1%}  (n={ps['total_decisions']})")


if __name__ == "__main__":
    main()
