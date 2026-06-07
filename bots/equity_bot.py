"""
Equity bot

Monte Carlo equity + pot odds. 

basic preflop hand selection, no position awareness, no opponent modeling, no continuation betting.

baseline reference model of opponent.
"""

import random
import eval7

BOT_NAME = "EquityBot"

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}

PLAYABLE_PAIRS = {"AA", "KK", "QQ", "JJ", "TT", "99", "88", "77", "66", "55"}
PLAYABLE_BROADWAYS = {("A", "K"), ("A", "Q"), ("A", "J"), ("A", "T"),
                      ("K", "Q"), ("K", "J"), ("Q", "J"), ("J", "T")}


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=1000):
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


def is_playable(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if r1 == r2 and r1 + r2 in PLAYABLE_PAIRS:
        return True
    ranks = tuple(sorted([r1, r2], key=lambda r: RANK_VAL[r]))
    if ranks in PLAYABLE_BROADWAYS:
        return True
    if cards[0][1] == cards[1][1] and RANK_VAL[r1] < 8 and RANK_VAL[r2] < 8:
        return True
    return False


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}

    cards = game_state["your_cards"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]

    if game_state["street"] == "preflop":
        if not is_playable(cards):
            if game_state["can_check"]:
                return {"action": "check"}
            return {"action": "fold"}
        r1, r2 = cards[0][0], cards[1][0]
        if r1 == r2 and r1 in "AK":
            raise_to = max(min_raise, pot + 100)
            chips_needed = raise_to - bet_this_street
            if chips_needed >= stack:
                return {"action": "all_in"}
            return {"action": "raise", "amount": raise_to}
        if game_state["current_bet"] > 200:
            if r1 == r2 or (r1 in "AK" and r2 in "AKQJ"):
                return {"action": "call"}
            return {"action": "fold"}
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "call"}

    n_opp = max(1, sum(1 for p in game_state["players"]
                       if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]))
    equity = monte_carlo_equity(cards, game_state["community_cards"], n_opp, 500)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    if equity > 0.8:
        raise_to = max(min_raise, int(pot * 0.75) + bet_this_street)
        chips_needed = raise_to - bet_this_street
        if chips_needed >= stack:
            return {"action": "all_in"}
        return {"action": "raise", "amount": raise_to}

    if equity > 0.6 and game_state["can_check"]:
        raise_to = max(min_raise, int(pot * 0.5) + bet_this_street)
        chips_needed = raise_to - bet_this_street
        if chips_needed >= stack:
            return {"action": "all_in"}
        return {"action": "raise", "amount": raise_to}

    if equity > pot_odds:
        return {"action": "call"} if owed > 0 else {"action": "check"}

    if game_state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}
