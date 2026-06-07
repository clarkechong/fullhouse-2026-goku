"""
Poker bot using eval7 for hand evaluation with strategic play.
"""

import eval7
import random

PREMIUM_HANDS = {
    frozenset(["AA", "KK", "QQ", "JJ", "AKs"]): 5,
    frozenset(["TT", "AKo", "AQs", "AJs", "KQs"]): 4,
    frozenset(["99", "88", "ATs", "AQo", "KJs", "QJs", "JTs"]): 3,
    frozenset(["77", "66", "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
               "KTs", "QTs", "T9s", "98s", "87s", "76s", "65s", "AJo", "KQo"]): 2,
    frozenset(["55", "44", "33", "22", "K9s", "K8s", "K7s", "K6s", "K5s",
               "Q9s", "J9s", "T8s", "97s", "86s", "75s", "64s", "54s",
               "ATo", "KJo", "QJo", "JTo"]): 1,
}

CARD_MAP = {
    "A": "A", "K": "K", "Q": "Q", "J": "J", "T": "T",
    "9": "9", "8": "8", "7": "7", "6": "6", "5": "5",
    "4": "4", "3": "3", "2": "2"
}

SUIT_MAP = {
    "s": "s", "h": "h", "d": "d", "c": "c"
}

RANK_ORDER = "23456789TJQKA"


def card_to_eval7(card_str):
    """Convert card string like 'As' or '10h' to eval7.Card."""
    if len(card_str) == 3 and card_str[:2] == "10":
        rank = "T"
        suit = card_str[2].lower()
    elif len(card_str) == 2:
        rank = card_str[0].upper()
        suit = card_str[1].lower()
    else:
        rank = card_str[0].upper()
        suit = card_str[-1].lower()
    return eval7.Card(rank + suit)


def classify_preflop(card1_str, card2_str):
    """Classify a preflop hand and return its tier (0=trash, 5=premium)."""
    r1 = card1_str[0].upper()
    r2 = card2_str[0].upper()
    s1 = card1_str[-1].lower()
    s2 = card2_str[-1].lower()

    if r1 == "1":
        r1 = "T"
    if r2 == "1":
        r2 = "T"

    suited = s1 == s2
    pair = r1 == r2

    i1 = RANK_ORDER.index(r1)
    i2 = RANK_ORDER.index(r2)
    if i1 < i2:
        r1, r2 = r2, r1

    if pair:
        hand_str = r1 + r2
    elif suited:
        hand_str = r1 + r2 + "s"
    else:
        hand_str = r1 + r2 + "o"

    for hands, tier in PREMIUM_HANDS.items():
        if hand_str in hands:
            return tier
    return 0


def hand_strength_monte_carlo(your_cards, community_cards, n_simulations=500):
    """Estimate hand strength via Monte Carlo simulation."""
    try:
        my_cards = [card_to_eval7(c) for c in your_cards]
        board = [card_to_eval7(c) for c in community_cards]
    except Exception:
        return 0.5

    deck = eval7.Deck()
    known = set(str(c) for c in my_cards + board)
    remaining = [c for c in deck.cards if str(c) not in known]

    wins = 0
    ties = 0
    total = 0

    cards_needed = 5 - len(board)

    for _ in range(n_simulations):
        random.shuffle(remaining)
        idx = 0

        sim_board = board + remaining[idx:idx + cards_needed]
        idx += cards_needed

        if idx + 2 > len(remaining):
            continue
        opp_cards = remaining[idx:idx + 2]
        idx += 2

        my_hand = my_cards + sim_board
        opp_hand = list(opp_cards) + sim_board

        try:
            my_score = eval7.evaluate(my_hand)
            opp_score = eval7.evaluate(opp_hand)
        except Exception:
            continue

        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
        total += 1

    if total == 0:
        return 0.5
    return (wins + ties * 0.5) / total


def effective_hand_strength(raw_strength, n_opponents):
    """Adjust hand strength for multiple opponents."""
    return raw_strength ** n_opponents


def decide(game_state):
    """Main decision function."""
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        return _decide_impl(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide_impl(game_state):
    street = game_state.get("street", "preflop")
    your_cards = game_state.get("your_cards", [])
    community_cards = game_state.get("community_cards", [])
    pot = game_state.get("pot", 0)
    your_stack = game_state.get("your_stack", 0)
    amount_owed = game_state.get("amount_owed", 0)
    can_check = game_state.get("can_check", False)
    current_bet = game_state.get("current_bet", 0)
    min_raise_to = game_state.get("min_raise_to", 0)
    your_bet_this_street = game_state.get("your_bet_this_street", 0)
    players = game_state.get("players", [])

    active_opponents = sum(
        1 for p in players
        if not p.get("is_folded") and not p.get("is_all_in")
        and p.get("seat") != game_state.get("seat_to_act")
    )
    active_opponents = max(active_opponents, 1)

    in_hand = sum(1 for p in players if not p.get("is_folded")) - 1
    in_hand = max(in_hand, 1)

    big_blind = 100
    pot_odds = amount_owed / (pot + amount_owed) if (pot + amount_owed) > 0 else 0

    if street == "preflop":
        tier = classify_preflop(your_cards[0], your_cards[1])

        raises_before = current_bet / big_blind if big_blind > 0 else 1

        if tier >= 5:
            if amount_owed == 0:
                raise_amt = max(min_raise_to, int(pot * 3))
                raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                if raise_amt >= your_stack + your_bet_this_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": raise_amt}
            elif raises_before <= 6:
                raise_amt = max(min_raise_to, int(current_bet * 3))
                raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                if raise_amt >= your_stack + your_bet_this_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": raise_amt}
            else:
                return {"action": "all_in"}

        elif tier >= 4:
            if amount_owed == 0:
                raise_amt = max(min_raise_to, int(pot * 2.5))
                raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                if raise_amt >= your_stack + your_bet_this_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": raise_amt}
            elif raises_before <= 4:
                raise_amt = max(min_raise_to, int(current_bet * 2.8))
                raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                if raise_amt >= your_stack + your_bet_this_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": raise_amt}
            elif amount_owed <= your_stack * 0.25:
                return {"action": "call"}
            else:
                return {"action": "call"}

        elif tier >= 3:
            if amount_owed == 0:
                raise_amt = max(min_raise_to, int(pot * 2.2))
                raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                return {"action": "raise", "amount": raise_amt}
            elif amount_owed <= big_blind * 3:
                return {"action": "call"}
            elif amount_owed <= your_stack * 0.12:
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

        elif tier >= 2:
            if amount_owed == 0:
                if random.random() < 0.6:
                    raise_amt = max(min_raise_to, int(pot * 2))
                    raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                    return {"action": "raise", "amount": raise_amt}
                if can_check:
                    return {"action": "check"}
                return {"action": "call"}
            elif amount_owed <= big_blind * 2:
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

        elif tier >= 1:
            if amount_owed == 0:
                if can_check:
                    return {"action": "check"}
                if random.random() < 0.3:
                    raise_amt = max(min_raise_to, int(pot * 2))
                    raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                    return {"action": "raise", "amount": raise_amt}
                return {"action": "call"}
            elif amount_owed <= big_blind:
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

        else:
            if can_check:
                return {"action": "check"}
            if amount_owed == 0:
                return {"action": "check"}
            if amount_owed <= big_blind and random.random() < 0.15:
                return {"action": "call"}
            return {"action": "fold"}

    n_sims = 400 if street == "river" else 350
    raw_strength = hand_strength_monte_carlo(your_cards, community_cards, n_simulations=n_sims)
    ehs = effective_hand_strength(raw_strength, in_hand)

    spr = your_stack / pot if pot > 0 else 10


    if ehs >= 0.85:
        if amount_owed == 0:
            if ehs >= 0.95 and random.random() < 0.25:
                if can_check:
                    return {"action": "check"}
            bet_size = max(min_raise_to, int(pot * random.uniform(0.65, 0.9)))
            bet_size = min(bet_size, your_stack + your_bet_this_street)
            if bet_size >= your_stack + your_bet_this_street:
                return {"action": "all_in"}
            return {"action": "raise", "amount": bet_size}
        else:
            if spr < 2:
                return {"action": "all_in"}
            raise_amt = max(min_raise_to, int(current_bet * random.uniform(2.2, 3.0)))
            raise_amt = min(raise_amt, your_stack + your_bet_this_street)
            if raise_amt >= your_stack + your_bet_this_street:
                return {"action": "all_in"}
            return {"action": "raise", "amount": raise_amt}

    elif ehs >= 0.70:
        if amount_owed == 0:
            bet_size = max(min_raise_to, int(pot * random.uniform(0.5, 0.75)))
            bet_size = min(bet_size, your_stack + your_bet_this_street)
            if bet_size >= your_stack + your_bet_this_street:
                return {"action": "all_in"}
            return {"action": "raise", "amount": bet_size}
        else:
            if pot_odds < ehs:
                if random.random() < 0.3 and spr > 2:
                    raise_amt = max(min_raise_to, int(current_bet * 2.5))
                    raise_amt = min(raise_amt, your_stack + your_bet_this_street)
                    if raise_amt >= your_stack + your_bet_this_street:
                        return {"action": "all_in"}
                    return {"action": "raise", "amount": raise_amt}
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

    elif ehs >= 0.50:
        if amount_owed == 0:
            if random.random() < 0.5:
                bet_size = max(min_raise_to, int(pot * random.uniform(0.35, 0.55)))
                bet_size = min(bet_size, your_stack + your_bet_this_street)
                return {"action": "raise", "amount": bet_size}
            if can_check:
                return {"action": "check"}
            return {"action": "call"}
        else:
            if pot_odds < ehs * 0.9:
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

    elif ehs >= 0.35:
        if amount_owed == 0:
            if street in ("flop", "turn") and random.random() < 0.25:
                bet_size = max(min_raise_to, int(pot * random.uniform(0.4, 0.6)))
                bet_size = min(bet_size, your_stack + your_bet_this_street)
                return {"action": "raise", "amount": bet_size}
            if can_check:
                return {"action": "check"}
            return {"action": "call"}
        else:
            if pot_odds < ehs * 0.8 and amount_owed <= pot * 0.4:
                return {"action": "call"}
            else:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

    else:
        if can_check:
            return {"action": "check"}
        if amount_owed == 0:
            return {"action": "check"}
        if street == "river" and random.random() < 0.08 and amount_owed <= pot * 0.3:
            return {"action": "call"}
        return {"action": "fold"}
