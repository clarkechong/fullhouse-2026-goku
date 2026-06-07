import random
import eval7

opponent_stats = {}

hand_history = {}


def _get_or_create_stats(bot_id):
    if bot_id not in opponent_stats:
        opponent_stats[bot_id] = {
            "vpip": 0, "pfr": 0, "hands": 0,
            "cbet": 0, "cbet_opp": 0,
            "fold_to_raise": 0, "raise_faced": 0,
            "agg_actions": 0, "passive_actions": 0,
        }
    return opponent_stats[bot_id]


def _update_opponent_stats(game_state):
    """Parse action_log to update opponent statistics."""
    try:
        action_log = game_state.get("action_log", [])
        hand_id = game_state.get("hand_id", "")
        my_seat = game_state.get("seat_to_act", -1)

        if hand_id not in hand_history:
            hand_history[hand_id] = {"counted_actions": 0, "preflop_raiser_seat": None}

        hh = hand_history[hand_id]
        start_idx = hh["counted_actions"]

        for entry in action_log[start_idx:]:
            seat = entry.get("seat")
            action = entry.get("action", "")
            street = entry.get("street", "")

            if seat == my_seat:
                continue

            bot_id = None
            for p in game_state.get("players", []):
                if p.get("seat") == seat:
                    bot_id = p.get("bot_id", f"seat_{seat}")
                    break
            if bot_id is None:
                continue

            stats = _get_or_create_stats(bot_id)

            if street == "preflop":
                if action in ("call", "raise", "all_in"):
                    stats["vpip"] += 1
                if action in ("raise", "all_in"):
                    stats["pfr"] += 1
                    hh["preflop_raiser_seat"] = seat

            if action in ("raise", "bet", "all_in"):
                stats["agg_actions"] += 1
            elif action in ("call", "check"):
                stats["passive_actions"] += 1

            if action == "fold":
                stats["fold_to_raise"] += 1

        hh["counted_actions"] = len(action_log)

        for p in game_state.get("players", []):
            bid = p.get("bot_id")
            if bid:
                s = _get_or_create_stats(bid)
                key = f"_counted_{hand_id}"
                if key not in s:
                    s[key] = True
                    s["hands"] += 1
    except Exception:
        pass


def _opponent_aggression(bot_id):
    """Return aggression factor for an opponent. Higher = more aggressive."""
    if bot_id not in opponent_stats:
        return 1.0
    s = opponent_stats[bot_id]
    agg = s.get("agg_actions", 0)
    pas = s.get("passive_actions", 0)
    if pas == 0:
        return 2.0 if agg > 0 else 1.0
    return agg / pas


def _opponent_vpip_rate(bot_id):
    if bot_id not in opponent_stats:
        return 0.5
    s = opponent_stats[bot_id]
    hands = s.get("hands", 0)
    if hands < 5:
        return 0.5
    return s["vpip"] / hands


CARD_MAP = {
    "T": "T", "J": "J", "Q": "Q", "K": "K", "A": "A",
    "2": "2", "3": "3", "4": "4", "5": "5", "6": "6",
    "7": "7", "8": "8", "9": "9"
}
SUIT_MAP = {"s": "s", "h": "h", "d": "d", "c": "c"}


def _to_eval7(card_str):
    """Convert e.g. 'As' to eval7.Card('As')."""
    rank = card_str[0]
    suit = card_str[1].lower()
    return eval7.Card(rank + suit)


def _monte_carlo_equity(my_cards, community, num_opponents, iterations=800):
    """Estimate equity using eval7 Monte Carlo simulation."""
    my_hand = [_to_eval7(c) for c in my_cards]
    board = [_to_eval7(c) for c in community]
    used = set(my_hand + board)

    deck = [c for c in eval7.Deck().cards if c not in used]

    wins = 0
    ties = 0
    total = 0

    cards_to_deal_board = 5 - len(board)

    for _ in range(iterations):
        random.shuffle(deck)
        idx = 0

        sim_board = board[:]
        for _ in range(cards_to_deal_board):
            sim_board.append(deck[idx])
            idx += 1

        opp_hands = []
        for _ in range(num_opponents):
            opp_hands.append([deck[idx], deck[idx + 1]])
            idx += 2

        my_score = eval7.evaluate(my_hand + sim_board)
        best_opp = max(eval7.evaluate(oh + sim_board) for oh in opp_hands)

        if my_score > best_opp:
            wins += 1
        elif my_score == best_opp:
            ties += 1
        total += 1

    if total == 0:
        return 0.5
    return (wins + ties * 0.5) / total


PREMIUM_HANDS = {"AA", "KK", "QQ", "JJ", "AKs", "AKo"}
STRONG_HANDS = {"TT", "99", "AQs", "AQo", "AJs", "KQs", "ATs"}
GOOD_HANDS = {
    "88", "77", "AJo", "ATo", "KQo", "KJs", "KTs", "QJs", "QTs", "JTs",
    "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
}
PLAYABLE_HANDS = {
    "66", "55", "44", "33", "22", "K9s", "K8s", "Q9s", "J9s", "T9s",
    "98s", "87s", "76s", "65s", "54s", "KTo", "QJo", "JTo",
}


def _hand_category(cards):
    """Classify a 2-card hand into a category string like 'AKs'."""
    r1, s1 = cards[0][0], cards[0][1]
    r2, s2 = cards[1][0], cards[1][1]

    rank_order = "23456789TJQKA"
    ri1 = rank_order.index(r1)
    ri2 = rank_order.index(r2)

    if ri1 < ri2:
        r1, r2 = r2, r1
        s1, s2 = s2, s1

    suited = "s" if s1 == s2 else "o"
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + suited


def _preflop_tier(cards):
    """Return tier 0-4 (0=premium, 4=trash)."""
    cat = _hand_category(cards)
    if cat in PREMIUM_HANDS:
        return 0
    if cat in STRONG_HANDS:
        return 1
    if cat in GOOD_HANDS:
        return 2
    if cat in PLAYABLE_HANDS:
        return 3
    return 4


def _get_position(game_state):
    """Return position category: 'early', 'middle', 'late', 'blind'."""
    players = game_state.get("players", [])
    active = [p for p in players if not p.get("is_folded") and p.get("state") != "out"]
    n = len(active)
    my_seat = game_state.get("seat_to_act")

    active_seats = sorted([p["seat"] for p in active])
    if my_seat not in active_seats:
        return "middle"

    idx = active_seats.index(my_seat)

    if n <= 2:
        return "late"
    if idx <= 1:
        return "early"
    if idx >= n - 2:
        return "late"
    return "middle"


def decide(game_state):
    try:
        if game_state.get("type") == "warmup":
            return {"ok": True}

        _update_opponent_stats(game_state)

        my_cards = game_state.get("your_cards", [])
        community = game_state.get("community_cards", [])
        street = game_state.get("street", "preflop")
        pot = game_state.get("pot", 0)
        amount_owed = game_state.get("amount_owed", 0)
        current_bet = game_state.get("current_bet", 0)
        min_raise_to = game_state.get("min_raise_to", 0)
        can_check = game_state.get("can_check", False)
        my_stack = game_state.get("your_stack", 0)
        my_bet_street = game_state.get("your_bet_this_street", 0)
        players = game_state.get("players", [])

        active_opponents = [
            p for p in players
            if not p.get("is_folded") and p.get("state") != "out"
            and p.get("seat") != game_state.get("seat_to_act")
        ]
        num_opponents = max(len(active_opponents), 1)

        position = _get_position(game_state)

        if street == "preflop":
            tier = _preflop_tier(my_cards)

            if position == "early":
                playable_tier = 1
            elif position == "middle":
                playable_tier = 2
            else:
                playable_tier = 3

            if tier == 0:
                raise_amt = max(min_raise_to, current_bet * 3, 300)
                raise_amt = min(raise_amt, my_stack + my_bet_street)
                if raise_amt >= my_stack + my_bet_street:
                    return {"action": "all_in"}
                if amount_owed > 0 and current_bet > 400:
                    reraise = max(min_raise_to, current_bet * 3)
                    reraise = min(reraise, my_stack + my_bet_street)
                    if reraise >= my_stack + my_bet_street:
                        return {"action": "all_in"}
                    return {"action": "raise", "amount": reraise}
                return {"action": "raise", "amount": raise_amt}

            if tier == 1:
                if amount_owed > 500:
                    if amount_owed <= my_stack:
                        return {"action": "call"}
                    return {"action": "fold"}
                raise_amt = max(min_raise_to, 250)
                raise_amt = min(raise_amt, my_stack + my_bet_street)
                if amount_owed == 0 or can_check:
                    return {"action": "raise", "amount": raise_amt}
                if amount_owed <= 300:
                    return {"action": "raise", "amount": raise_amt}
                return {"action": "call"}

            if tier <= playable_tier:
                if amount_owed > 300:
                    return {"action": "fold"}
                if amount_owed == 0 or can_check:
                    if position in ("late", "middle"):
                        raise_amt = max(min_raise_to, 250)
                        raise_amt = min(raise_amt, my_stack + my_bet_street)
                        return {"action": "raise", "amount": raise_amt}
                    if can_check:
                        return {"action": "check"}
                    return {"action": "call"}
                if amount_owed <= 200:
                    return {"action": "call"}
                return {"action": "fold"}

            if tier == 4:
                if can_check:
                    return {"action": "check"}
                if amount_owed <= 100 and position == "late":
                    return {"action": "call"}
                return {"action": "fold"}

            if can_check:
                return {"action": "check"}
            if amount_owed <= 100:
                return {"action": "call"}
            return {"action": "fold"}


        iters = 600
        if street == "river":
            iters = 1000
        elif street == "turn":
            iters = 700

        equity = _monte_carlo_equity(my_cards, community, num_opponents, iters)

        if amount_owed > 0:
            pot_odds = amount_owed / (pot + amount_owed) if (pot + amount_owed) > 0 else 1.0
        else:
            pot_odds = 0.0

        avg_agg = 1.0
        if active_opponents:
            aggs = []
            for opp in active_opponents:
                bid = opp.get("bot_id", "")
                if bid:
                    aggs.append(_opponent_aggression(bid))
            if aggs:
                avg_agg = sum(aggs) / len(aggs)

        call_adjustment = 0.0
        if avg_agg > 1.5:
            call_adjustment = 0.05

        action_log = game_state.get("action_log", [])
        i_was_preflop_raiser = False
        for entry in reversed(action_log):
            if entry.get("street") == "preflop":
                if entry.get("seat") == game_state.get("seat_to_act") and entry.get("action") == "raise":
                    i_was_preflop_raiser = True
                break

        def bet_size(fraction):
            amt = int(pot * fraction)
            amt = max(amt, min_raise_to)
            amt = min(amt, my_stack + my_bet_street)
            return amt


        if can_check and amount_owed == 0:
            if i_was_preflop_raiser and street == "flop" and equity > 0.35:
                size = bet_size(0.55)
                if size >= my_stack + my_bet_street:
                    if equity > 0.6:
                        return {"action": "all_in"}
                    return {"action": "check"}
                return {"action": "raise", "amount": size}

            if equity > 0.75:
                size = bet_size(0.7)
                if size >= my_stack + my_bet_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": size}

            if equity > 0.6:
                size = bet_size(0.5)
                if size >= my_stack + my_bet_street:
                    return {"action": "all_in"}
                return {"action": "raise", "amount": size}

            if equity > 0.45:
                if random.random() < 0.5:
                    size = bet_size(0.4)
                    if size >= my_stack + my_bet_street:
                        return {"action": "check"}
                    return {"action": "raise", "amount": size}
                return {"action": "check"}

            if position == "late" and equity > 0.25 and random.random() < 0.25:
                size = bet_size(0.4)
                if size >= my_stack + my_bet_street:
                    return {"action": "check"}
                return {"action": "raise", "amount": size}

            return {"action": "check"}

        effective_equity = equity + call_adjustment

        stack_to_pot = my_stack / pot if pot > 0 else float("inf")

        if effective_equity > 0.75:
            if amount_owed < my_stack:
                raise_amt = bet_size(0.8)
                raise_amt = max(raise_amt, min_raise_to)
                raise_amt = min(raise_amt, my_stack + my_bet_street)
                if raise_amt >= my_stack + my_bet_street or stack_to_pot < 1.5:
                    return {"action": "all_in"}
                if random.random() < 0.3 and street != "river":
                    return {"action": "call"}
                return {"action": "raise", "amount": raise_amt}
            return {"action": "all_in"}

        if effective_equity > 0.6:
            if amount_owed <= pot * 0.5 and random.random() < 0.4:
                raise_amt = bet_size(0.65)
                raise_amt = max(raise_amt, min_raise_to)
                raise_amt = min(raise_amt, my_stack + my_bet_street)
                if raise_amt >= my_stack + my_bet_street:
                    return {"action": "call"}
                return {"action": "raise", "amount": raise_amt}
            if amount_owed <= my_stack:
                return {"action": "call"}
            if amount_owed > my_stack * 0.5 and effective_equity > 0.55:
                return {"action": "all_in"}
            return {"action": "call"}

        if effective_equity > pot_odds + 0.05:
            if amount_owed <= my_stack:
                return {"action": "call"}
            if effective_equity > 0.5:
                return {"action": "all_in"}
            return {"action": "fold"}

        if street in ("flop", "turn") and effective_equity > pot_odds - 0.05:
            if amount_owed <= pot * 0.5 and amount_owed <= my_stack * 0.15:
                return {"action": "call"}

        if amount_owed <= pot * 0.25 and effective_equity > 0.25:
            return {"action": "call"}

        return {"action": "fold"}

    except Exception:
        try:
            if game_state.get("type") == "warmup":
                return {"ok": True}
            if game_state.get("can_check", False):
                return {"action": "check"}
            if game_state.get("amount_owed", 0) == 0:
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}
