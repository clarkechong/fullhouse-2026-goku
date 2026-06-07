"""
Text-based hand replay for Fullhouse poker bots.

Drives the engine directly (no subprocesses) so we can see every player's
hole cards, all board runouts, and every action in readable text.

Usage (from project root):
    python replay.py
    python replay.py --bot bots/my_bot.py --hands 10 --seed 42
    python replay.py --bot bots/my_bot.py --opponents shark aggressor
    python replay.py --save replay/custom_name.txt
"""

import argparse
import importlib.util
import random
import sys
from datetime import datetime
from pathlib import Path

import eval7

PROJECT_ROOT = Path(__file__).parent.parent
ENGINE_DIR = PROJECT_ROOT / "engine"
OUTPUT_DIR = PROJECT_ROOT / "replays"

sys.path.insert(0, str(ENGINE_DIR))
from engine.game import PokerEngine, STARTING_STACK, SMALL_BLIND, BIG_BLIND

REF_BOT_DIR = ENGINE_DIR / "bots"
CUSTOM_BOT_DIR = PROJECT_ROOT / "bots" / "generated-pool"
REFERENCE_BOTS = {}

# Generated opponent pool (4 lower, 8 median, 8 upper)
for _i in range(1, 5):
    REFERENCE_BOTS[f"gen_lower_{_i:02d}"] = CUSTOM_BOT_DIR / f"gen_lower_{_i:02d}.py"
for _i in range(1, 9):
    REFERENCE_BOTS[f"gen_median_{_i:02d}"] = CUSTOM_BOT_DIR / f"gen_median_{_i:02d}.py"
for _i in range(1, 9):
    REFERENCE_BOTS[f"gen_upper_{_i:02d}"] = CUSTOM_BOT_DIR / f"gen_upper_{_i:02d}.py"


def load_bot_module(path):
    spec = importlib.util.spec_from_file_location("bot", str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decide


def card_str(cards):
    return " ".join(str(c) for c in cards)


def position_label(seat, n, dealer):
    if n == 2:
        return "D/SB" if seat == dealer else "BB"
    labels = {}
    labels[(dealer + 1) % n] = "SB"
    labels[(dealer + 2) % n] = "BB"
    labels[dealer] = "D"
    if n >= 4:
        labels[(dealer - 1) % n] = "CO"
    for i in range(n):
        if i not in labels:
            labels[i] = f"MP"
    return labels.get(seat, "?")


def peek_full_board(engine):
    """Read the full 5-card runout from the deck, regardless of how far the hand got."""
    n_players = len(engine.players)
    board_start = n_players * 2
    return engine._deck_cards[board_start:board_start + 5]


def evaluate_at_street(players, board_cards):
    """Evaluate all players' hands given a board. Returns (leader_id, hand_type) for best hand."""
    best_score = -1
    best_bid = None
    best_type = ""
    results = []
    for p in players:
        score = eval7.evaluate(p.hole_cards + board_cards)
        hand_type = str(eval7.handtype(score))
        results.append((p.bot_id, score, hand_type))
        if score > best_score:
            best_score = score
            best_bid = p.bot_id
            best_type = hand_type
    tied = [bid for bid, s, _ in results if s == best_score]
    return tied, best_type, results


def format_leader(players, board_cards, hero_id):
    """One-line summary of who's ahead given a board."""
    tied, hand_type, results = evaluate_at_street(players, board_cards)
    if len(tied) == 1:
        marker = " <<<" if tied[0] == hero_id else ""
        return f"  >> leading: {tied[0]} ({hand_type}){marker}"
    else:
        names = ", ".join(tied)
        return f"  >> tied: {names} ({hand_type})"


def run_replay(bot_path, opponent_names, n_hands, n_players, seed):
    decide_fns = {}
    bot_stem = Path(bot_path).stem
    hero_id = bot_stem if bot_stem != "bot" else Path(bot_path).parent.name
    decide_fns[hero_id] = load_bot_module(bot_path)

    available = list(opponent_names)
    seats_to_fill = n_players - 1
    pool = []
    while len(pool) < seats_to_fill:
        random.shuffle(available)
        pool.extend(available[:seats_to_fill - len(pool)])
    pool = pool[:seats_to_fill]

    counts = {}
    opp_ids = []
    for name in pool:
        counts[name] = counts.get(name, 0) + 1
        bid = name if counts[name] == 1 else f"{name}_{counts[name]}"
        opp_ids.append(bid)
        decide_fns[bid] = load_bot_module(REFERENCE_BOTS[name])

    bot_ids = [hero_id] + opp_ids
    stacks = {bid: STARTING_STACK for bid in bot_ids}
    dealer = 0
    lines = []

    def out(s=""):
        lines.append(s)

    out(f"Match: {hero_id} vs {', '.join(opp_ids)}")
    out(f"Hands: {n_hands} | Seed: {seed if seed is not None else 'random'}")
    out(f"Starting stacks: {STARTING_STACK}")
    out()

    for hand_num in range(n_hands):
        alive = [bid for bid in bot_ids if stacks[bid] > 0]
        if len(alive) < 2:
            break

        hand_seed = (seed * 1000003 + hand_num) if seed is not None else None
        engine = PokerEngine(
            hand_id=f"h{hand_num:04d}",
            bot_ids=alive,
            dealer_seat=dealer % len(alive),
            starting_stacks={bid: stacks[bid] for bid in alive},
            seed=hand_seed,
        )

        state = engine.start_hand()

        # Capture hole cards right after deal
        hole_cards = {}
        for p in engine.players:
            hole_cards[p.bot_id] = card_str(p.hole_cards)

        # Peek at the full board runout from the deck
        full_board = peek_full_board(engine)
        non_folded_players = list(engine.players)

        # Header
        out("=" * 60)
        out(f"HAND #{hand_num + 1}")
        out("-" * 60)

        # Positions and cards
        d_seat = engine.dealer_seat
        for p in engine.players:
            pos = position_label(p.seat, len(alive), d_seat)
            hero_marker = " <<<" if p.bot_id == hero_id else ""
            out(f"  [{pos:>4}]  {p.bot_id:<20}  cards: {hole_cards[p.bot_id]:<8}  stack: {stacks[p.bot_id]}{hero_marker}")
        out()

        # Play the hand
        current_street = "preflop"
        out(f"  --- preflop ---")
        out(format_leader(non_folded_players, [], hero_id))

        # Show blinds from action log (posted during start_hand)
        for entry in engine.action_log:
            if entry["action"] in ("small_blind", "big_blind"):
                bid = alive[entry["seat"]]
                out(f"  {bid:<20}  {entry['action'].replace('_', ' '):<14}  {entry['amount']}")

        steps = 0
        while state.get("type") == "action_request":
            seat = state["seat_to_act"]
            bid = alive[seat]

            action = decide_fns[bid](state)
            if not isinstance(action, dict) or "action" not in action:
                action = {"action": "fold"}

            # Format the action before applying (so street hasn't changed yet)
            act = action.get("action", "fold")
            amt = action.get("amount", "")
            if act == "raise":
                out(f"  {bid:<20}  {'raise':<14}  to {amt}")
            elif act == "all_in":
                out(f"  {bid:<20}  {'ALL IN':<14}")
            elif act in ("call", "fold", "check"):
                owed = state.get("amount_owed", 0)
                suffix = f"  {owed}" if act == "call" and owed else ""
                out(f"  {bid:<20}  {act:<14}{suffix}")
            else:
                out(f"  {bid:<20}  {act:<14}")

            if act == "fold":
                non_folded_players = [p for p in non_folded_players if p.bot_id != bid]

            result = engine.apply_action(seat, action)

            # Show street transition after action
            if engine.street != current_street:
                current_street = engine.street
                board = card_str(engine.community_cards)
                out()
                out(f"  --- {current_street} ---  [ {board} ]")
                if len(non_folded_players) >= 2:
                    out(format_leader(non_folded_players, list(engine.community_cards), hero_id))

            state = result
            steps += 1
            if steps > 1000:
                out("  [ERROR: hand exceeded 1000 steps]")
                break

        # Result
        out()
        if state.get("type") == "hand_complete":
            if state.get("showdown"):
                board = card_str(engine.community_cards)
                if engine.street != current_street:
                    out(f"  --- {engine.street} ---  [ {board} ]")
                out(f"  >> SHOWDOWN")
                for bid, cards in state.get("revealed_cards", {}).items():
                    strength = state.get("hand_strengths", {}).get(bid, "")
                    out(f"     {bid:<20}  {' '.join(cards):<8}  {strength}")
            else:
                out(f"  >> UNCONTESTED")

            for w in state.get("winners", []):
                out(f"     {w['bot_id']} wins {w['amount']} ({w['pot_type']} pot)")

            # For non-showdown hands, show who would have won at the river
            if not state.get("showdown") and len(engine.players) >= 2:
                all_players = [p for p in engine.players if not p.is_folded or True]
                tied, best_type, results = evaluate_at_street(engine.players, full_board)
                out()
                out(f"  (if played to river: [ {card_str(full_board)} ])")
                for bid, score, hand_type in sorted(results, key=lambda x: -x[1]):
                    marker = " <<<" if bid == hero_id else ""
                    winner_tag = " ** would win" if bid in tied and len(tied) == 1 else ""
                    winner_tag = " ** would tie" if bid in tied and len(tied) > 1 else winner_tag
                    out(f"     {bid:<20}  {hole_cards[bid]:<8}  {hand_type}{winner_tag}{marker}")

            # Update stacks
            for bid, s in state.get("final_stacks", {}).items():
                stacks[bid] = s

            # Show stack changes
            out()
            out(f"  Stacks after hand:")
            for bid in alive:
                prev = stacks.get(bid, STARTING_STACK)
                delta = prev - (engine._starting_stacks.get(bid, STARTING_STACK))
                sign = "+" if delta >= 0 else ""
                hero_marker = " <<<" if bid == hero_id else ""
                out(f"    {bid:<20}  {stacks[bid]:>7}  ({sign}{delta}){hero_marker}")

        out()
        dealer += 1

    # Final summary
    out("=" * 60)
    out("FINAL RESULTS")
    out("=" * 60)
    for bid in bot_ids:
        delta = stacks[bid] - STARTING_STACK
        sign = "+" if delta >= 0 else ""
        hero_marker = " <<<" if bid == hero_id else ""
        out(f"  {bid:<20}  {stacks[bid]:>7}  ({sign}{delta}){hero_marker}")
    out()

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Text-based poker hand replay")
    parser.add_argument("--bot", default=str(PROJECT_ROOT / "bots" / "bot_template.py"),
                        help="Path to your bot")
    parser.add_argument("--opponents", nargs="*", default=None,
                        choices=list(REFERENCE_BOTS.keys()),
                        help="Which reference bots (default: all)")
    parser.add_argument("--hands", type=int, default=10,
                        help="Number of hands")
    parser.add_argument("--players", type=int, default=6,
                        help="Table size (2-9)")
    parser.add_argument("--seed", type=int, default=None,
                        help="Deterministic seed for reproducibility")
    parser.add_argument("--save", default=None,
                        help="Save output to file")
    args = parser.parse_args()

    bot_path = Path(args.bot).resolve()
    if not bot_path.exists():
        print(f"Error: bot not found at {bot_path}")
        sys.exit(1)

    opponents = args.opponents or list(REFERENCE_BOTS.keys())

    text = run_replay(bot_path, opponents, args.hands, args.players, args.seed)
    print(text)

    save_path = args.save
    if save_path is None:
        timestamp = datetime.now().strftime("%d%m_%H-%M-%S")
        bot_name = bot_path.stem
        save_path = str(OUTPUT_DIR / f"{timestamp}_{bot_name}.txt")

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w") as f:
        f.write(text)
    print(f"\nSaved to {save_path}")


if __name__ == "__main__":
    main()
