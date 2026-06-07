"""
gen_lower_01 — A solid, simple poker bot.
Monte-Carlo equity + pot odds with preflop hand tiers, position awareness,
semi-bluffs, and continuation betting. Wrapped in a top-level try/except
so it never crashes.
"""
import random
import eval7

BOT_NAME = "GenLower01"

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}

TIER1_PAIRS = {"AA", "KK", "QQ"}
TIER1_UNPAIRED = {("A", "K")}

TIER2_PAIRS = {"JJ", "TT", "99"}
TIER2_UNPAIRED = {("A", "Q"), ("A", "J"), ("K", "Q")}

TIER3_PAIRS = {"88", "77", "66", "55", "44", "33", "22"}
TIER3_UNPAIRED = {("A", "T"), ("K", "J"), ("K", "T"), ("Q", "J"),
                  ("Q", "T"), ("J", "T"), ("J", "9"), ("T", "9")}

TIER4_SUITED = {("A", "9"), ("A", "8"), ("A", "7"), ("A", "6"), ("A", "5"),
                ("A", "4"), ("A", "3"), ("A", "2"),
                ("9", "8"), ("8", "7"), ("7", "6"), ("6", "5"), ("5", "4")}


def _hand_tier(cards):
    """Return tier 1-5 (5 = trash) for a preflop hand."""
    r1, r2 = cards[0][0], cards[1][0]
    s1, s2 = cards[0][1], cards[1][1]
    suited = s1 == s2
    pair_key = r1 + r2 if r1 == r2 else None
    ranks = tuple(sorted([r1, r2], key=lambda r: RANK_VAL[r]))

    if pair_key:
        if pair_key in TIER1_PAIRS:
            return 1
        if pair_key in TIER2_PAIRS:
            return 2
        if pair_key in TIER3_PAIRS:
            return 3
        return 4
    if ranks in TIER1_UNPAIRED:
        return 1
    if ranks in TIER2_UNPAIRED:
        return 2 if suited else 2
    if ranks in TIER3_UNPAIRED:
        return 3
    if suited and ranks in TIER4_SUITED:
        return 4
    return 5


def _position_category(game_state):
    """Return 'early', 'middle', or 'late' based on seat relative to dealer."""
    players = game_state["players"]
    active_seats = [p["seat"] for p in players
                    if not p["is_folded"] and p["state"] != "busted"]
    n = len(active_seats)
    my_seat = game_state["seat_to_act"]
    if my_seat not in active_seats:
        return "middle"
    idx = active_seats.index(my_seat)
    frac = idx / max(n - 1, 1)
    if frac < 0.34:
        return "early"
    if frac < 0.67:
        return "middle"
    return "late"


def _equity(my_cards_str, board_str, n_opponents, n_samples=600):
    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed = 5 - len(bd)

    if len(live) < cards_needed + n_opponents * 2:
        return 0.5

    wins = 0.0
    for _ in range(n_samples):
        random.shuffle(live)
        full_board = bd + live[:cards_needed]
        my_score = eval7.evaluate(my + full_board)
        best_opp = -1
        idx = cards_needed
        for _ in range(n_opponents):
            opp = eval7.evaluate(list(live[idx:idx + 2]) + full_board)
            if opp > best_opp:
                best_opp = opp
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            wins += 0.5
    return wins / n_samples


def _n_opponents(game_state):
    return max(1, sum(1 for p in game_state["players"]
                      if not p["is_folded"]
                      and p["seat"] != game_state["seat_to_act"]))


def _make_raise(amount, game_state):
    """Build a raise dict, handling edge cases (all-in, min-raise snap)."""
    mn = game_state["min_raise_to"]
    bet = game_state["your_bet_this_street"]
    stack = game_state["your_stack"]
    target = max(amount, mn)
    chips_needed = target - bet
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def decide(game_state: dict) -> dict:
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        return _decide_inner(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide_inner(game_state):
    cards = game_state["your_cards"]
    street = game_state["street"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    can_check = game_state["can_check"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    current_bet = game_state["current_bet"]
    n_opp = _n_opponents(game_state)
    pos = _position_category(game_state)

    if street == "preflop":
        tier = _hand_tier(cards)

        if tier == 1:
            if current_bet >= 600:
                return {"action": "all_in"}
            size = max(min_raise, current_bet * 3 if current_bet > 100 else pot + 200)
            return _make_raise(size, game_state)

        if tier == 2:
            if current_bet <= 100:
                return _make_raise(max(min_raise, 300), game_state)
            if current_bet <= 400:
                if owed > 0:
                    return {"action": "call"}
                return _make_raise(max(min_raise, current_bet * 2 + 100), game_state)
            r1 = cards[0][0]
            if r1 == cards[1][0] and RANK_VAL.get(r1, 13) <= RANK_VAL["T"]:
                return {"action": "call"}
            if owed > 0 and owed < pot * 0.35:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}

        if tier == 3:
            if current_bet <= 100 and pos in ("middle", "late"):
                return _make_raise(max(min_raise, 275), game_state)
            if current_bet <= 100 and pos == "early":
                if can_check:
                    return {"action": "check"}
                return {"action": "call"}
            if owed > 0 and owed <= 200:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}

        if tier == 4:
            if can_check:
                return {"action": "check"}
            if owed <= 100 and pos == "late":
                return {"action": "call"}
            return {"action": "fold"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    eq = _equity(cards, game_state["community_cards"], n_opp,
                 n_samples=500 if street == "flop" else 700)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    if eq > 0.75:
        bet_size = int(pot * 0.75) + bet_this_street
        if eq > 0.90:
            bet_size = int(pot * 1.0) + bet_this_street
        return _make_raise(max(min_raise, bet_size), game_state)

    if eq > 0.55:
        if can_check:
            bet_size = int(pot * 0.55) + bet_this_street
            return _make_raise(max(min_raise, bet_size), game_state)
        if owed > 0:
            return {"action": "call"}
        return {"action": "check"}

    if eq > pot_odds + 0.05:
        if owed > 0:
            return {"action": "call"}
        return {"action": "check"}

    if street == "flop" and can_check and eq > 0.30:
        if random.random() < 0.40:
            bet_size = int(pot * 0.45) + bet_this_street
            return _make_raise(max(min_raise, bet_size), game_state)
        return {"action": "check"}

    if street == "river" and can_check and eq > 0.15:
        if random.random() < 0.15:
            bet_size = int(pot * 0.6) + bet_this_street
            return _make_raise(max(min_raise, bet_size), game_state)

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}
