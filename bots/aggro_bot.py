"""
Aggro bot, a tight-aggressive bot

strong preflop ranges, 3-betting, position-aware aggression, value betting,
some bluffing with draws, continuation betting. uses higher sample MC equity.

a typical lower-end claude/ai generated submission (alongside generated-pool/)
"""

import random
import eval7

BOT_NAME = "AggroBot"

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


HAND_TIERS = {}

def _init_tiers():
    t1 = ["AA", "KK", "QQ", "AKs"]
    t2 = ["JJ", "TT", "AQs", "AKo", "AJs", "KQs"]
    t3 = ["99", "88", "ATs", "AQo", "KJs", "KTs", "QJs", "QTs", "JTs"]
    t4 = ["77", "66", "55", "AJo", "ATo", "KQo", "KJo", "A9s", "A8s", "A7s", "A5s",
          "K9s", "T9s", "98s", "87s", "76s"]
    t5 = ["44", "33", "22", "A6s", "A4s", "A3s", "A2s", "KTo", "QJo", "QTo", "JTo",
          "J9s", "T8s", "97s", "86s", "75s", "65s", "54s"]
    for i, tier in enumerate([t1, t2, t3, t4, t5]):
        for h in tier:
            HAND_TIERS[h] = 1.0 - i * 0.18

_init_tiers()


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


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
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
    suits = [c[1] for c in my_cards + board]
    counts = {}
    for s in suits:
        counts[s] = counts.get(s, 0) + 1
    for s in [c[1] for c in my_cards]:
        if counts.get(s, 0) >= 4 and len(board) < 5:
            return True
    return False


pfr_this_hand = False


def decide(game_state):
    global pfr_this_hand

    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        return _decide(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide(game_state):
    global pfr_this_hand

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.0)
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    position = get_position(game_state["seat_to_act"], game_state["players"])
    n_active = sum(1 for p in game_state["players"] if not p["is_folded"] and p["stack"] > 0)

    if game_state["street"] == "preflop":
        pfr_this_hand = False
        facing_raise = game_state["current_bet"] > 100
        facing_3bet = game_state["current_bet"] > 300

        # Heads-up: widen significantly
        if n_active <= 2:
            if tier >= 0.46:
                if facing_raise and tier >= 0.82:
                    return _raise(game_state["current_bet"] * 3, stack, bet_this_street, min_raise)
                if facing_raise:
                    return {"action": "call"}
                pfr_this_hand = True
                return _raise(min_raise, stack, bet_this_street, min_raise)
            if tier > 0 or hand in HAND_TIERS:
                if facing_raise:
                    if owed < pot * 0.3:
                        return {"action": "call"}
                    return {"action": "fold"}
                pfr_this_hand = True
                return _raise(min_raise, stack, bet_this_street, min_raise)
            if game_state["can_check"]:
                return {"action": "check"}
            if owed <= 50:
                return {"action": "call"}
            return {"action": "fold"}

        pos_adj = {"early": -0.08, "middle": 0.0, "late": 0.1}.get(position, 0)
        adj = tier + pos_adj

        # 3-bet with premiums
        if adj >= 0.82:
            if facing_3bet and tier >= 0.82:
                return _raise(game_state["current_bet"] * 2.5, stack, bet_this_street, min_raise)
            if facing_raise:
                pfr_this_hand = True
                return _raise(game_state["current_bet"] * 3, stack, bet_this_street, min_raise)
            pfr_this_hand = True
            return _raise(max(min_raise, pot + 100), stack, bet_this_street, min_raise)

        if adj >= 0.46:
            if facing_3bet:
                if tier >= 0.64:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.22:
                    return {"action": "call"}
                return {"action": "fold"}
            pfr_this_hand = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if adj >= 0.28 and position == "late" and not facing_raise:
            pfr_this_hand = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    # ── Postflop ──
    board = game_state["community_cards"]
    n_opp = max(1, sum(1 for p in game_state["players"]
                       if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]))
    equity = monte_carlo_equity(cards, board, n_opp, 2000)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0
    spr = stack / pot if pot > 0 else 100

    # C-bet
    if game_state["can_check"] and pfr_this_hand and game_state["street"] == "flop":
        if equity > 0.35 or random.random() < 0.45:
            bet_size = int(pot * 0.5)
            return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)

    # Monsters
    if equity > 0.85:
        if game_state["can_check"] and position == "early" and game_state["street"] != "river" and random.random() < 0.3:
            return {"action": "check"}
        bet_size = int(pot * 0.75)
        if owed > 0:
            return _raise(int(owed + pot * 0.8) + bet_this_street, stack, bet_this_street, min_raise)
        return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)

    # Strong
    if equity > 0.6:
        if game_state["can_check"]:
            bet_size = int(pot * 0.55)
            return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)
        if equity > pot_odds + 0.05:
            if spr < 3 and equity > 0.7:
                return {"action": "all_in"}
            return {"action": "call"}
        return {"action": "fold"}

    # Draws — semi-bluff
    if has_flush_draw(cards, board) and game_state["street"] != "river":
        if game_state["can_check"] and random.random() < 0.5:
            bet_size = int(pot * 0.55)
            return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)
        if equity + 0.1 > pot_odds:
            return {"action": "call"} if owed > 0 else {"action": "check"}

    # Medium strength
    if equity > 0.45 and game_state["can_check"]:
        if equity > 0.55:
            bet_size = int(pot * 0.4)
            return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)
        return {"action": "check"}

    if equity > pot_odds and owed > 0:
        return {"action": "call"}

    if game_state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}


def _raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    if target - bet_this_street >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}
