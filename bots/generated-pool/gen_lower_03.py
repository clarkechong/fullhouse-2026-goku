"""
Simple, solid poker bot for 6-max No-Limit Texas Hold'em.
Conservative preflop, straightforward postflop using eval7 hand strength.
"""

import eval7
import random


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        return _decide(game_state)
    except Exception:
        return {"action": "fold"}


def _decide(game_state):
    street = game_state["street"]
    your_cards = game_state["your_cards"]
    community_cards = game_state.get("community_cards", [])
    pot = game_state["pot"]
    amount_owed = game_state["amount_owed"]
    can_check = game_state["can_check"]
    your_stack = game_state["your_stack"]
    min_raise_to = game_state.get("min_raise_to", 0)
    current_bet = game_state.get("current_bet", 0)

    if street == "preflop":
        return _preflop(game_state)

    strength = _hand_strength(your_cards, community_cards, num_simulations=500)

    return _postflop_action(strength, pot, amount_owed, can_check, your_stack,
                            min_raise_to, current_bet, street)


def _preflop(game_state):
    your_cards = game_state["your_cards"]
    amount_owed = game_state["amount_owed"]
    can_check = game_state["can_check"]
    your_stack = game_state["your_stack"]
    pot = game_state["pot"]
    min_raise_to = game_state.get("min_raise_to", 0)
    current_bet = game_state.get("current_bet", 0)

    r1 = _rank(your_cards[0])
    r2 = _rank(your_cards[1])
    suited = your_cards[0][-1] == your_cards[1][-1]
    pair = r1 == r2

    high = max(r1, r2)
    low = min(r1, r2)

    tier = _preflop_tier(high, low, pair, suited)

    if can_check and amount_owed == 0:
        if tier <= 2:
            return _make_raise(min_raise_to, pot, your_stack, multiplier=3.0)
        elif tier <= 4:
            return _make_raise(min_raise_to, pot, your_stack, multiplier=2.5)
        else:
            return {"action": "check"}

    if amount_owed > 0:
        pot_odds = amount_owed / (pot + amount_owed) if (pot + amount_owed) > 0 else 1

        if tier == 1:
            if amount_owed > your_stack * 0.3:
                return {"action": "all_in"}
            return _make_raise(min_raise_to, pot, your_stack, multiplier=3.0)
        elif tier == 2:
            if amount_owed > your_stack * 0.25:
                return {"action": "call"}
            if random.random() < 0.4:
                return _make_raise(min_raise_to, pot, your_stack, multiplier=2.5)
            return {"action": "call"}
        elif tier == 3:
            if pot_odds < 0.25:
                return {"action": "call"}
            if amount_owed <= your_stack * 0.08:
                return {"action": "call"}
            return {"action": "fold"}
        elif tier == 4:
            if amount_owed <= your_stack * 0.05:
                return {"action": "call"}
            return {"action": "fold"}
        else:
            return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_tier(high, low, pair, suited):
    """
    Tier 1: Premium (AA, KK, QQ, AKs, AKo)
    Tier 2: Strong (JJ, TT, AQs, AQo, AJs, KQs)
    Tier 3: Decent (99, 88, ATs, AJo, KJs, KQo, QJs, ATo)
    Tier 4: Marginal (77, 66, 55, A9s-A2s, KTs, QTs, JTs, KJo, QJo)
    Tier 5: Junk
    """
    if pair:
        if high >= 12:
            return 1
        if high >= 10:
            return 2
        if high >= 8:
            return 3
        if high >= 5:
            return 4
        return 5

    if high == 14:
        if low == 13:
            return 1
        if low == 12:
            return 2
        if low == 11:
            return 2 if suited else 3
        if low == 10:
            return 3
        if low >= 2 and suited:
            return 4
        if low >= 9:
            return 4
        return 5

    if high == 13:
        if low == 12:
            return 2 if suited else 3
        if low == 11:
            return 3 if suited else 4
        if low == 10 and suited:
            return 4
        return 5

    if high == 12:
        if low == 11:
            return 3 if suited else 4
        if low == 10 and suited:
            return 4
        return 5

    if high == 11 and low == 10:
        return 3 if suited else 4

    if suited and high - low <= 2 and high >= 8:
        return 4

    return 5


def _postflop_action(strength, pot, amount_owed, can_check, your_stack,
                     min_raise_to, current_bet, street):
    if strength > 0.8:
        if amount_owed == 0:
            if random.random() < 0.8:
                return _make_raise(min_raise_to, pot, your_stack, multiplier=1.0)
            return {"action": "check"}
        else:
            if strength > 0.9 and random.random() < 0.5:
                return _make_raise(min_raise_to, pot, your_stack, multiplier=1.0)
            return {"action": "call"}

    if strength > 0.6:
        if amount_owed == 0:
            if random.random() < 0.6:
                return _make_raise(min_raise_to, pot, your_stack, multiplier=0.6)
            return {"action": "check"}
        else:
            pot_odds = amount_owed / (pot + amount_owed) if (pot + amount_owed) > 0 else 1
            if strength > pot_odds + 0.05:
                return {"action": "call"}
            return {"action": "fold"}

    if strength > 0.4:
        if amount_owed == 0:
            if random.random() < 0.25:
                return _make_raise(min_raise_to, pot, your_stack, multiplier=0.5)
            return {"action": "check"}
        else:
            pot_odds = amount_owed / (pot + amount_owed) if (pot + amount_owed) > 0 else 1
            if strength > pot_odds + 0.1:
                return {"action": "call"}
            if amount_owed <= pot * 0.3 and strength > 0.35:
                return {"action": "call"}
            return {"action": "fold"}

    if amount_owed == 0:
        if random.random() < 0.1:
            return _make_raise(min_raise_to, pot, your_stack, multiplier=0.4)
        return {"action": "check"}

    return {"action": "fold"}


def _make_raise(min_raise_to, pot, your_stack, multiplier=1.0):
    """Make a raise. multiplier is fraction of pot to bet/raise."""
    if min_raise_to <= 0:
        return {"action": "check"}

    target = int(pot * multiplier)
    amount = max(min_raise_to, target)

    if amount >= your_stack:
        return {"action": "all_in"}

    return {"action": "raise", "amount": amount}


def _hand_strength(your_cards, community_cards, num_simulations=500):
    """Monte Carlo hand strength estimation using eval7."""
    try:
        my_cards = [eval7.Card(c) for c in your_cards]
        board = [eval7.Card(c) for c in community_cards]
    except Exception:
        return 0.5

    deck = eval7.Deck()
    known = set(your_cards + community_cards)
    remaining = [c for c in deck.cards if str(c) not in known]

    wins = 0
    ties = 0
    total = 0
    cards_needed_board = 5 - len(board)

    for _ in range(num_simulations):
        random.shuffle(remaining)
        idx = 0

        sim_board = board[:]
        for _ in range(cards_needed_board):
            sim_board.append(remaining[idx])
            idx += 1

        opp = [remaining[idx], remaining[idx + 1]]
        idx += 2

        my_hand = my_cards + sim_board
        opp_hand = opp + sim_board

        my_score = eval7.evaluate(my_hand)
        opp_score = eval7.evaluate(opp_hand)

        if my_score > opp_score:
            wins += 1
        elif my_score == opp_score:
            ties += 1
        total += 1

    if total == 0:
        return 0.5

    return (wins + ties * 0.5) / total


def _rank(card_str):
    """Get numeric rank from card string like 'As', 'Td', '7h'."""
    rank_char = card_str[0]
    rank_map = {
        '2': 2, '3': 3, '4': 4, '5': 5, '6': 6, '7': 7, '8': 8,
        '9': 9, 'T': 10, 'J': 11, 'Q': 12, 'K': 13, 'A': 14
    }
    return rank_map.get(rank_char, 0)
