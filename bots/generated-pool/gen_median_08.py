"""
gen_median_08 — Competitive poker bot.
Monte Carlo equity, position-aware preflop ranges, continuation betting,
opponent modeling via aggression tracking, draw detection, bet sizing.
"""
import random
import eval7

BOT_NAME = "Median08"

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA", "KK", "QQ", "AKs"]),
        (0.82, ["JJ", "TT", "AQs", "AKo", "AJs", "KQs"]),
        (0.64, ["99", "88", "ATs", "AQo", "KJs", "KTs", "QJs", "QTs", "JTs"]),
        (0.46, ["77", "66", "55", "AJo", "ATo", "KQo", "KJo", "A9s", "A8s",
                 "A7s", "A5s", "K9s", "T9s", "98s", "87s", "76s"]),
        (0.28, ["44", "33", "22", "A6s", "A4s", "A3s", "A2s", "KTo", "QJo",
                 "QTo", "JTo", "J9s", "T8s", "97s", "86s", "75s", "65s", "54s"]),
        (0.15, ["K8s", "K7s", "K6s", "K5s", "Q9s", "J8s", "T7s", "96s", "85s",
                 "74s", "64s", "53s", "43s", "A9o", "A8o", "K9o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            HAND_TIERS[h] = score

_init_tiers()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position(seat, players):
    active = [p["seat"] for p in players if not p["is_folded"] and p["stack"] > 0]
    n = len(active)
    if n <= 2:
        return "late"
    idx = active.index(seat) if seat in active else 0
    frac = idx / max(n - 1, 1)
    if frac <= 0.33:
        return "early"
    if frac <= 0.66:
        return "middle"
    return "late"


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=1500):
    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed_board = 5 - len(bd)

    if len(live) < cards_needed_board + n_opponents * 2:
        return 0.5

    wins = 0.0
    for _ in range(n_samples):
        random.shuffle(live)
        full_board = bd + live[:cards_needed_board]
        my_score = eval7.evaluate(my + full_board)
        best_opp = -1
        idx = cards_needed_board
        for _ in range(n_opponents):
            opp_score = eval7.evaluate(list(live[idx:idx + 2]) + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            wins += 0.5
    return wins / n_samples


def has_flush_draw(my_cards, board):
    for s in [c[1] for c in my_cards]:
        count = sum(1 for c in my_cards + board if c[1] == s)
        if count >= 4 and len(board) < 5:
            return True
    return False


def has_straight_draw(my_cards, board):
    all_ranks = set()
    for c in my_cards + board:
        all_ranks.add(RANK_VAL[c[0]])
    if 0 in all_ranks:
        all_ranks.add(13)
    for start in range(14):
        window = set(range(start, start + 5))
        if len(all_ranks & window) >= 4 and len(board) < 5:
            my_rank_vals = {RANK_VAL[c[0]] for c in my_cards}
            if 0 in my_rank_vals:
                my_rank_vals.add(13)
            if my_rank_vals & window:
                return True
    return False


def board_is_paired(board):
    ranks = [c[0] for c in board]
    return len(ranks) != len(set(ranks))


def board_is_monotone(board):
    if len(board) < 3:
        return False
    return len(set(c[1] for c in board)) == 1


def count_overcards(my_cards, board):
    if not board:
        return 0
    board_max = min(RANK_VAL[c[0]] for c in board)
    return sum(1 for c in my_cards if RANK_VAL[c[0]] < board_max)


_opponent_stats = {}


def _update_opponent_stats(game_state):
    for entry in game_state.get("action_log", []):
        seat = entry.get("seat")
        action = entry.get("action", "")
        bot_id = None
        for p in game_state["players"]:
            if p["seat"] == seat:
                bot_id = p.get("bot_id")
                break
        if bot_id and bot_id != game_state["players"][game_state["seat_to_act"]].get("bot_id"):
            if bot_id not in _opponent_stats:
                _opponent_stats[bot_id] = {"hands": 0, "raises": 0, "folds": 0, "calls": 0}
            stats = _opponent_stats[bot_id]
            if action in ("raise", "all_in"):
                stats["raises"] += 1
            elif action == "fold":
                stats["folds"] += 1
            elif action == "call":
                stats["calls"] += 1


def get_table_aggression(game_state):
    """Return average aggression factor of opponents. Higher = more aggressive."""
    total_r, total_a, count = 0, 0, 0
    for p in game_state["players"]:
        bid = p.get("bot_id")
        if bid and bid in _opponent_stats:
            s = _opponent_stats[bid]
            total_a += s["raises"] + s["calls"] + s["folds"]
            total_r += s["raises"]
            count += 1
    if total_a == 0:
        return 0.3
    return total_r / total_a


def _raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    if target - bet_this_street >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


_pfr_this_hand = False
_last_hand_id = None


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}
    try:
        return _decide(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide(game_state):
    global _pfr_this_hand, _last_hand_id

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.0)
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    position = get_position(game_state["seat_to_act"], game_state["players"])
    n_active = sum(1 for p in game_state["players"]
                   if not p["is_folded"] and p["stack"] > 0)
    street = game_state["street"]

    hand_id = game_state.get("hand_id", "")
    if hand_id != _last_hand_id:
        _pfr_this_hand = False
        _last_hand_id = hand_id
        _update_opponent_stats(game_state)

    spr = stack / pot if pot > 0 else 100.0


    if street == "preflop":
        facing_raise = game_state["current_bet"] > 100
        facing_3bet = game_state["current_bet"] > 300
        facing_4bet = game_state["current_bet"] > 800

        pos_adj = {"early": -0.08, "middle": 0.0, "late": 0.12}.get(position, 0)
        adj = tier + pos_adj

        if stack < 1500:
            if tier >= 0.46:
                return {"action": "all_in"}
            if game_state["can_check"]:
                return {"action": "check"}
            return {"action": "fold"}

        if n_active <= 2:
            if tier >= 0.82:
                _pfr_this_hand = True
                if facing_raise:
                    return _raise(game_state["current_bet"] * 3, stack, bet_this_street, min_raise)
                return _raise(max(min_raise, pot + 100), stack, bet_this_street, min_raise)
            if tier >= 0.28 or hand in HAND_TIERS:
                if facing_3bet:
                    if tier >= 0.64:
                        return {"action": "call"}
                    return {"action": "fold"}
                if facing_raise:
                    if owed < pot * 0.35:
                        return {"action": "call"}
                    if tier >= 0.46:
                        return {"action": "call"}
                    return {"action": "fold"}
                _pfr_this_hand = True
                return _raise(min_raise, stack, bet_this_street, min_raise)
            if game_state["can_check"]:
                return {"action": "check"}
            if owed <= 50:
                return {"action": "call"}
            return {"action": "fold"}

        if facing_4bet:
            if tier >= 1.0:
                return {"action": "all_in"}
            if tier >= 0.82:
                return {"action": "call"}
            return {"action": "fold"}

        if adj >= 0.82:
            _pfr_this_hand = True
            if facing_3bet:
                if tier >= 0.82:
                    return _raise(game_state["current_bet"] * 2.5, stack, bet_this_street, min_raise)
                return {"action": "call"}
            if facing_raise:
                return _raise(game_state["current_bet"] * 3, stack, bet_this_street, min_raise)
            return _raise(max(min_raise, pot + 100), stack, bet_this_street, min_raise)

        if adj >= 0.64:
            if facing_3bet:
                if tier >= 0.64:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.22:
                    return {"action": "call"}
                if tier >= 0.64:
                    return {"action": "call"}
                return {"action": "fold"}
            _pfr_this_hand = True
            return _raise(max(min_raise, pot + 80), stack, bet_this_street, min_raise)

        if adj >= 0.46:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.18:
                    return {"action": "call"}
                return {"action": "fold"}
            _pfr_this_hand = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if adj >= 0.28 and position == "late" and not facing_raise:
            _pfr_this_hand = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if adj >= 0.15 and position == "late" and not facing_raise:
            if random.random() < 0.4:
                _pfr_this_hand = True
                return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}


    board = game_state["community_cards"]
    n_opp = max(1, sum(1 for p in game_state["players"]
                       if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]))

    if street == "flop":
        samples = 1500
    elif street == "turn":
        samples = 2000
    else:
        samples = 2500

    equity = monte_carlo_equity(cards, board, n_opp, samples)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    flush_draw = has_flush_draw(cards, board)
    straight_draw = has_straight_draw(cards, board)
    has_draw = flush_draw or straight_draw
    paired_board = board_is_paired(board)
    monotone = board_is_monotone(board)
    overcards = count_overcards(cards, board)

    eff_equity = equity
    if has_draw and street != "river":
        eff_equity += 0.08
        if flush_draw and straight_draw:
            eff_equity += 0.06

    if game_state["can_check"] and _pfr_this_hand and street == "flop":
        cbet_freq = 0.65
        cbet_size = 0.50

        if monotone:
            cbet_freq = 0.35
            cbet_size = 0.33
        elif paired_board:
            cbet_freq = 0.55
            cbet_size = 0.40
        elif n_opp >= 3:
            cbet_freq = 0.40

        if equity > 0.40 or (overcards >= 1 and random.random() < cbet_freq):
            bet_amt = int(pot * cbet_size)
            return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)

    if game_state["can_check"] and _pfr_this_hand and street in ("turn", "river"):
        if equity > 0.55:
            bet_amt = int(pot * 0.60)
            return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)
        if street == "turn" and has_draw and random.random() < 0.45:
            bet_amt = int(pot * 0.50)
            return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)

    if equity > 0.85:
        if game_state["can_check"] and position == "late" and street != "river" and random.random() < 0.2:
            return {"action": "check"}
        if owed > 0:
            raise_to = int(owed + pot * 0.85) + bet_this_street
            return _raise(raise_to, stack, bet_this_street, min_raise)
        bet_amt = int(pot * 0.75)
        return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)

    if equity > 0.65:
        if game_state["can_check"]:
            bet_amt = int(pot * 0.60)
            return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)
        if owed > 0:
            if spr < 2.5 and equity > 0.72:
                return {"action": "all_in"}
            if equity > pot_odds + 0.05:
                if equity > 0.75 and random.random() < 0.4:
                    raise_to = int(owed * 2.5) + bet_this_street
                    return _raise(raise_to, stack, bet_this_street, min_raise)
                return {"action": "call"}
            return {"action": "fold"}

    if equity > 0.45:
        if game_state["can_check"]:
            if position == "late" and equity > 0.55 and random.random() < 0.5:
                bet_amt = int(pot * 0.40)
                return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if has_draw and street != "river":
        if game_state["can_check"]:
            if random.random() < 0.40:
                bet_amt = int(pot * 0.55)
                return _raise(max(min_raise, bet_amt + bet_this_street), stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if flush_draw and straight_draw and owed < pot * 0.4:
            return {"action": "call"}

    if equity > pot_odds and owed > 0:
        return {"action": "call"}

    if game_state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}
