"""
gen_lower_02 — A disciplined, tight-aggressive bot.
Uses Monte Carlo equity via eval7, preflop hand tiers, position awareness,
pot-odds logic, and simple opponent aggression tracking.
"""
import random
import eval7

BOT_NAME = "gen_lower_02"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}


PAIR_TIER = {
    "AA": 1, "KK": 1, "QQ": 1,
    "JJ": 2, "TT": 2,
    "99": 3, "88": 3, "77": 3,
    "66": 4, "55": 4, "44": 4, "33": 4, "22": 4,
}

SUITED_TIER = {
    ("A", "K"): 1, ("A", "Q"): 2, ("A", "J"): 2, ("A", "T"): 3,
    ("K", "Q"): 2, ("K", "J"): 3, ("K", "T"): 3,
    ("Q", "J"): 3, ("Q", "T"): 3,
    ("J", "T"): 3, ("J", "9"): 4,
    ("T", "9"): 4, ("9", "8"): 4, ("8", "7"): 4, ("7", "6"): 4,
    ("A", "9"): 4, ("A", "8"): 4, ("A", "7"): 4, ("A", "6"): 4,
    ("A", "5"): 4, ("A", "4"): 4, ("A", "3"): 4, ("A", "2"): 4,
}

OFFSUIT_TIER = {
    ("A", "K"): 1, ("A", "Q"): 2, ("A", "J"): 3, ("A", "T"): 3,
    ("K", "Q"): 3, ("K", "J"): 4,
    ("Q", "J"): 4, ("J", "T"): 4,
}


def hand_tier(cards):
    """Return tier 1-4 for the hand, or 5 (unplayable)."""
    r1, r2 = cards[0][0], cards[1][0]
    suited = cards[0][1] == cards[1][1]
    if r1 == r2:
        return PAIR_TIER.get(r1 + r2, 5)
    ranks = tuple(sorted([r1, r2], key=lambda r: RANK_VAL[r]))
    if suited:
        return SUITED_TIER.get(ranks, 5)
    return OFFSUIT_TIER.get(ranks, 5)


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=600):
    """Estimate win probability via Monte Carlo simulation."""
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


def get_position(seat, players):
    """
    Return a rough position category: 'early', 'middle', 'late', 'blind'.
    In 6-max: seats 0,1 are blinds, 2 is UTG (early), 3 is MP, 4 is CO (late), 5 is BTN (late).
    We approximate based on how many active players are left to act.
    """
    active_seats = sorted([p["seat"] for p in players if not p["is_folded"] and p["state"] != "busted"])
    if len(active_seats) <= 2:
        return "late"
    try:
        idx = active_seats.index(seat)
    except ValueError:
        return "middle"
    frac = idx / max(len(active_seats) - 1, 1)
    if frac <= 0.25:
        return "early"
    if frac <= 0.5:
        return "middle"
    return "late"


def count_raises_this_hand(action_log, my_seat):
    """Count how many raises/all-ins opponents made this hand."""
    count = 0
    for entry in action_log:
        if entry.get("seat") == my_seat:
            continue
        act = entry.get("action", "")
        if act in ("raise", "all_in"):
            count += 1
    return count


def active_opponents(players, my_seat):
    return max(1, sum(1 for p in players
                      if not p["is_folded"] and p["seat"] != my_seat and p["state"] != "busted"))


def make_raise(amount, min_raise, bet_this_street, stack):
    """Return a raise action, clamped to legal bounds, or all-in."""
    raise_to = max(amount, min_raise)
    chips_needed = raise_to - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": raise_to}


def decide(game_state):
    try:
        return _decide(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}

    cards = game_state["your_cards"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_street = game_state["your_bet_this_street"]
    can_check = game_state["can_check"]
    street = game_state["street"]
    my_seat = game_state["seat_to_act"]
    players = game_state["players"]
    action_log = game_state.get("action_log", [])

    n_opp = active_opponents(players, my_seat)
    position = get_position(my_seat, players)
    opp_raises = count_raises_this_hand(action_log, my_seat)

    if street == "preflop":
        tier = hand_tier(cards)
        facing_raise = game_state["current_bet"] > 100
        facing_3bet = opp_raises >= 2

        if tier == 1:
            size = max(min_raise, int(pot * 1.0) + bet_street)
            if facing_3bet:
                return {"action": "all_in"}
            return make_raise(size, min_raise, bet_street, stack)

        if tier == 2:
            if facing_3bet:
                if owed <= stack * 0.15:
                    return {"action": "call"}
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}
            if not facing_raise:
                size = max(min_raise, 300 + bet_street)
                return make_raise(size, min_raise, bet_street, stack)
            return {"action": "call"}

        if tier == 3:
            if facing_3bet:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}
            if not facing_raise:
                if position in ("middle", "late"):
                    size = max(min_raise, 250 + bet_street)
                    return make_raise(size, min_raise, bet_street, stack)
                size = max(min_raise, 250 + bet_street)
                return make_raise(size, min_raise, bet_street, stack)
            if position == "late" and owed <= 300:
                return {"action": "call"}
            if owed <= 200:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}

        if tier == 4:
            if facing_raise and owed > 200:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}
            if position == "late" and not facing_raise:
                size = max(min_raise, 250 + bet_street)
                return make_raise(size, min_raise, bet_street, stack)
            if can_check:
                return {"action": "check"}
            if owed <= 100:
                return {"action": "call"}
            return {"action": "fold"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    community = game_state["community_cards"]
    equity = monte_carlo_equity(cards, community, n_opp,
                                n_samples=800 if street == "river" else 600)

    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    if equity > 0.75:
        if equity > 0.9:
            bet_frac = 0.85
        else:
            bet_frac = 0.65
        size = max(min_raise, int(pot * bet_frac) + bet_street)
        return make_raise(size, min_raise, bet_street, stack)

    if equity > 0.55:
        if can_check and owed == 0:
            size = max(min_raise, int(pot * 0.5) + bet_street)
            return make_raise(size, min_raise, bet_street, stack)
        if owed > 0 and equity > pot_odds + 0.05:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        if equity > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if equity > pot_odds + 0.05:
        if owed > 0:
            return {"action": "call"}
        return {"action": "check"}

    if can_check and owed == 0 and street in ("flop", "turn") and equity > 0.3:
        if random.random() < 0.3:
            size = max(min_raise, int(pot * 0.45) + bet_street)
            return make_raise(size, min_raise, bet_street, stack)
        return {"action": "check"}

    if can_check:
        return {"action": "check"}

    if pot_odds < 0.15 and equity > 0.2:
        return {"action": "call"}

    return {"action": "fold"}
