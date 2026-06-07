"""
Positional bot

Monte Carlo equity + pot odds + position awareness + continuation betting.

tighter preflop ranges, opens wider in late position.
to be used as an improved baseline reference.
"""

import random
import eval7

BOT_NAME = "PositionalBot"

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}

PREMIUM = {"AA", "KK", "QQ", "JJ", "AKs", "AKo", "AQs"}
STRONG = {"TT", "99", "AJs", "ATs", "AQo", "KQs", "KJs", "QJs"}
MEDIUM = {"88", "77", "66", "55", "AJo", "ATo", "KQo", "KTs", "QTs", "JTs",
          "A9s", "A8s", "K9s", "T9s", "98s", "87s"}
SPECULATIVE = {"44", "33", "22", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
               "76s", "65s", "54s", "J9s", "T8s", "97s", "86s", "75s"}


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
    if n <= 1:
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


raised_preflop = False


def decide(game_state):
    global raised_preflop

    if game_state.get("type") == "warmup":
        return {"ok": True}

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    position = get_position(game_state["seat_to_act"], game_state["players"])

    if game_state["street"] == "preflop":
        raised_preflop = False
        facing_raise = game_state["current_bet"] > 100

        if hand in PREMIUM:
            raised_preflop = True
            raise_to = max(min_raise, game_state["current_bet"] * 3 if facing_raise else pot + 100)
            return _raise(raise_to, stack, bet_this_street, min_raise)

        if hand in STRONG:
            if facing_raise:
                if game_state["current_bet"] > 300:
                    return {"action": "fold"}
                return {"action": "call"}
            raised_preflop = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if hand in MEDIUM:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.2:
                    return {"action": "call"}
                return {"action": "fold"}
            if position in ("middle", "late"):
                raised_preflop = True
                return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)
            if game_state["can_check"]:
                return {"action": "check"}
            return {"action": "call"} if owed < 100 else {"action": "fold"}

        if hand in SPECULATIVE and position == "late" and not facing_raise:
            raised_preflop = True
            return _raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    # Postflop
    n_opp = max(1, sum(1 for p in game_state["players"]
                       if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]))
    equity = monte_carlo_equity(cards, game_state["community_cards"], n_opp, 1500)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    # Continuation bet
    if game_state["can_check"] and raised_preflop and game_state["street"] == "flop":
        if random.random() < 0.6:
            bet_size = int(pot * 0.5)
            return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)

    if equity > 0.8:
        bet_size = int(pot * 0.7)
        if owed > 0:
            raise_to = int(owed + pot * 0.75) + bet_this_street
            return _raise(raise_to, stack, bet_this_street, min_raise)
        return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)

    if equity > 0.6:
        if game_state["can_check"]:
            if position == "late":
                bet_size = int(pot * 0.5)
                return _raise(max(min_raise, bet_size + bet_this_street), stack, bet_this_street, min_raise)
            return {"action": "check"}
        if equity > pot_odds + 0.05:
            return {"action": "call"}
        return {"action": "fold"}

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
