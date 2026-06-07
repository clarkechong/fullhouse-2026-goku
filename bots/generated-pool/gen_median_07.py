"""
gen_median_07 — Competitive 6-max NLHE bot.
Monte Carlo equity (eval7), position-aware preflop ranges, continuation betting,
semi-bluffs, value betting, opponent modeling via per-player stats.
"""

import random
import eval7

BOT_NAME = "Median07"

OPPONENT_STATS = {}
HAND_TRACKER = {}

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}

def _hand_key(cards):
    r1, r2 = cards[0][0], cards[1][0]
    suited = cards[0][1] == cards[1][1]
    if r1 == r2:
        return r1 + r2 + "p"
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    return r1 + r2 + ("s" if suited else "o")

TIER1 = {"AAp", "KKp", "QQp", "AKs", "AKo"}
TIER2 = {"JJp", "TTp", "AQs", "AQo", "AJs", "KQs"}
TIER3 = {"99p", "88p", "ATs", "AJo", "KJs", "KQo", "QJs", "JTs", "ATo"}
TIER4 = {"77p", "66p", "55p", "44p", "33p", "22p",
         "A9s", "A8s", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
         "KTs", "K9s", "QTs", "Q9s", "J9s", "T9s", "98s", "87s", "76s", "65s",
         "KJo", "QJo", "JTo", "T9o"}
TIER5 = {"A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
         "K9o", "K8s", "K7s", "K6s", "K5s",
         "Q8s", "J8s", "T8s", "97s", "86s", "75s", "64s", "54s",
         "KTo", "QTo", "98o", "87o"}

def _hand_tier(cards):
    key = _hand_key(cards)
    if key in TIER1: return 1
    if key in TIER2: return 2
    if key in TIER3: return 3
    if key in TIER4: return 4
    if key in TIER5: return 5
    return 6

def _get_position(seat, players):
    """Return position category: 'early', 'middle', 'late', 'blinds'."""
    active_seats = [p["seat"] for p in players if p["state"] != "busted"]
    n = len(active_seats)
    if n <= 2:
        return "late"
    idx = active_seats.index(seat) if seat in active_seats else 0
    frac = idx / n
    if frac < 0.17:
        return "blinds"
    elif frac < 0.5:
        return "early"
    elif frac < 0.75:
        return "middle"
    return "late"

def _active_opponents(game_state):
    return sum(1 for p in game_state["players"]
               if not p["is_folded"] and p["seat"] != game_state["seat_to_act"])

def _monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=800):
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
        dead = set(my + bd)
        live = [c for c in eval7.Deck().cards if c not in dead]
        cards_needed_board = 5 - len(bd)

        if len(live) < cards_needed_board + n_opponents * 2:
            return 0.5

        wins = 0.0
        ties = 0.0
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
                ties += 1.0
        return (wins + ties * 0.5) / n_samples
    except Exception:
        return 0.5

def _board_texture(community_cards):
    """Returns dict with texture info."""
    if not community_cards:
        return {"wet": False, "flush_draw": False, "straight_draw": False, "paired": False}

    suits = [c[1] for c in community_cards]
    ranks = [RANK_VAL[c[0]] for c in community_cards]

    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1
    flush_draw = max(suit_counts.values()) >= 3 if suit_counts else False
    flush_complete = max(suit_counts.values()) >= 4 if suit_counts else False

    rank_counts = {}
    for r in ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1
    paired = max(rank_counts.values()) >= 2 if rank_counts else False

    unique_ranks = sorted(set(ranks))
    straight_draw = False
    for i in range(len(unique_ranks) - 1):
        if unique_ranks[i+1] - unique_ranks[i] <= 2:
            straight_draw = True
            break

    wet = flush_draw or straight_draw or (len(community_cards) >= 3 and not paired)

    return {
        "wet": wet,
        "flush_draw": flush_draw,
        "flush_complete": flush_complete,
        "straight_draw": straight_draw,
        "paired": paired,
        "high_card_rank": min(ranks) if ranks else 13,
    }

def _get_opponent_profile(bot_id):
    if bot_id not in OPPONENT_STATS:
        OPPONENT_STATS[bot_id] = {
            "hands": 0,
            "vpip": 0,
            "pfr": 0,
            "cbet": 0,
            "cbet_made": 0,
            "fold_to_cbet": 0,
            "cbet_faced": 0,
            "postflop_agg": 0,
            "postflop_passive": 0,
            "showdown_wins": 0,
            "showdowns": 0,
        }
    return OPPONENT_STATS[bot_id]

def _update_opponents(game_state):
    """Update opponent stats from action log."""
    hand_id = game_state["hand_id"]
    if hand_id in HAND_TRACKER:
        return
    HAND_TRACKER.clear()
    HAND_TRACKER[hand_id] = True

    action_log = game_state.get("action_log", [])
    my_seat = game_state["seat_to_act"]

    for action in action_log:
        seat = action.get("seat")
        if seat == my_seat:
            continue
        bot_id = None
        for p in game_state["players"]:
            if p["seat"] == seat:
                bot_id = p.get("bot_id", f"seat_{seat}")
                break
        if not bot_id:
            continue

        profile = _get_opponent_profile(bot_id)
        act = action.get("action", "")
        street = action.get("street", "")

        if street == "preflop":
            if act in ("call", "raise", "all_in"):
                profile["vpip"] += 1
            if act in ("raise", "all_in"):
                profile["pfr"] += 1
        else:
            if act in ("raise", "bet", "all_in"):
                profile["postflop_agg"] += 1
            elif act in ("call", "check"):
                profile["postflop_passive"] += 1

    for p in game_state["players"]:
        if p["seat"] != my_seat and p["state"] != "busted":
            bid = p.get("bot_id", f"seat_{p['seat']}")
            prof = _get_opponent_profile(bid)
            prof["hands"] += 1

def _avg_opponent_vpip(game_state):
    """Get average VPIP of active opponents."""
    my_seat = game_state["seat_to_act"]
    vpips = []
    for p in game_state["players"]:
        if p["seat"] != my_seat and not p["is_folded"] and p["state"] != "busted":
            bid = p.get("bot_id", f"seat_{p['seat']}")
            prof = _get_opponent_profile(bid)
            if prof["hands"] > 5:
                vpips.append(prof["vpip"] / prof["hands"])
    return sum(vpips) / len(vpips) if vpips else 0.4

def _opponent_is_tight(bot_id):
    prof = _get_opponent_profile(bot_id)
    if prof["hands"] < 10:
        return False
    return (prof["vpip"] / prof["hands"]) < 0.25

def _opponent_is_aggressive(bot_id):
    prof = _get_opponent_profile(bot_id)
    total = prof["postflop_agg"] + prof["postflop_passive"]
    if total < 5:
        return False
    return (prof["postflop_agg"] / total) > 0.5

def _raise_amount(game_state, multiplier):
    """Calculate raise to amount as multiplier of pot."""
    pot = game_state["pot"]
    bet_street = game_state["your_bet_this_street"]
    owed = game_state["amount_owed"]
    stack = game_state["your_stack"]
    min_raise = game_state["min_raise_to"]

    target = int(bet_street + owed + pot * multiplier)
    target = max(target, min_raise)

    chips_needed = target - bet_street
    if chips_needed >= stack:
        return None, "all_in"
    return target, "raise"

def _make_raise(game_state, multiplier):
    amt, act = _raise_amount(game_state, multiplier)
    if act == "all_in":
        return {"action": "all_in"}
    return {"action": "raise", "amount": amt}

def _has_draw(my_cards, community_cards):
    """Check if we have a flush or straight draw."""
    if len(community_cards) < 3:
        return {"flush_draw": False, "straight_draw": False, "oesd": False, "gutshot": False}

    all_cards = my_cards + community_cards
    suits = [c[1] for c in all_cards]
    ranks = sorted([RANK_VAL[c[0]] for c in all_cards])

    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1
    flush_draw = any(v == 4 for v in suit_counts.values())

    unique_ranks = sorted(set(ranks))
    if 0 in unique_ranks:
        unique_ranks.append(13)

    oesd = False
    gutshot = False
    for start in range(len(unique_ranks)):
        for end in range(start + 1, min(start + 6, len(unique_ranks))):
            window = unique_ranks[start:end + 1]
            span = window[-1] - window[0]
            count = len(window)
            if span == 4 and count == 4:
                oesd = True
            elif span == 4 and count == 3:
                gutshot = True
            elif span == 3 and count == 4:
                oesd = True

    return {
        "flush_draw": flush_draw,
        "straight_draw": oesd or gutshot,
        "oesd": oesd,
        "gutshot": gutshot,
    }

def _was_preflop_aggressor(game_state):
    my_seat = game_state["seat_to_act"]
    last_raiser = None
    for action in game_state.get("action_log", []):
        if action.get("street") == "preflop" and action.get("action") in ("raise", "all_in"):
            last_raiser = action.get("seat")
    return last_raiser == my_seat

def decide(game_state: dict) -> dict:
    try:
        if game_state.get("type") == "warmup":
            return {"ok": True}

        _update_opponents(game_state)

        cards = game_state["your_cards"]
        street = game_state["street"]
        pot = game_state["pot"]
        stack = game_state["your_stack"]
        owed = game_state["amount_owed"]
        can_check = game_state["can_check"]
        min_raise = game_state["min_raise_to"]
        bet_street = game_state["your_bet_this_street"]
        current_bet = game_state["current_bet"]
        players = game_state["players"]
        my_seat = game_state["seat_to_act"]

        n_opponents = _active_opponents(game_state)
        position = _get_position(my_seat, players)
        tier = _hand_tier(cards)

        eff_stack_bb = stack / 100.0

        if street == "preflop":
            return _preflop_action(game_state, tier, position, n_opponents, eff_stack_bb)

        community = game_state["community_cards"]

        if street == "river":
            samples = 1000
        elif street == "turn":
            samples = 800
        else:
            samples = 600

        equity = _monte_carlo_equity(cards, community, max(1, n_opponents), samples)
        pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0
        texture = _board_texture(community)
        draws = _has_draw(cards, community)
        is_aggressor = _was_preflop_aggressor(game_state)

        draw_equity_boost = 0
        if draws["flush_draw"]:
            draw_equity_boost += 0.08
        if draws["oesd"]:
            draw_equity_boost += 0.06
        elif draws["gutshot"]:
            draw_equity_boost += 0.03

        effective_equity = equity + draw_equity_boost

        if is_aggressor and can_check and street == "flop":
            if equity > 0.45 or (not texture["wet"] and equity > 0.3):
                if texture["wet"]:
                    return _make_raise(game_state, 0.7)
                else:
                    return _make_raise(game_state, 0.5)
            if draws["flush_draw"] or draws["oesd"]:
                return _make_raise(game_state, 0.55)
            if equity < 0.25:
                return {"action": "check"}
            if not texture["wet"] and random.random() < 0.3:
                return _make_raise(game_state, 0.33)
            return {"action": "check"}

        if equity > 0.75:
            if can_check:
                if equity > 0.9:
                    if random.random() < 0.2 and street != "river":
                        return {"action": "check"}
                    return _make_raise(game_state, 0.8)
                return _make_raise(game_state, 0.65)
            else:
                if equity > 0.85:
                    if owed > stack * 0.5:
                        return {"action": "all_in"}
                    return _make_raise(game_state, 0.8)
                return {"action": "call"}

        if equity > 0.5:
            if can_check:
                if texture["wet"] and equity > 0.55:
                    return _make_raise(game_state, 0.5)
                if random.random() < 0.4:
                    return {"action": "check"}
                return _make_raise(game_state, 0.45)
            else:
                if effective_equity > pot_odds:
                    return {"action": "call"}
                if draws["flush_draw"] and random.random() < 0.25:
                    return _make_raise(game_state, 0.75)
                if effective_equity > pot_odds * 0.85:
                    return {"action": "call"}
                return {"action": "fold"}

        if draws["flush_draw"] or draws["oesd"]:
            if can_check:
                if random.random() < 0.45:
                    return _make_raise(game_state, 0.55)
                return {"action": "check"}
            else:
                if effective_equity > pot_odds:
                    return {"action": "call"}
                if random.random() < 0.2 and street != "river":
                    return _make_raise(game_state, 0.7)
                if effective_equity > pot_odds * 0.8:
                    return {"action": "call"}
                return {"action": "fold"}

        if draws["gutshot"]:
            if can_check:
                return {"action": "check"}
            if effective_equity > pot_odds:
                return {"action": "call"}
            return {"action": "fold"}

        if equity > 0.35:
            if can_check:
                if random.random() < 0.15 and not texture["wet"]:
                    return _make_raise(game_state, 0.4)
                return {"action": "check"}
            if effective_equity > pot_odds:
                return {"action": "call"}
            if position == "late" and street == "flop" and random.random() < 0.15:
                return {"action": "call"}
            return {"action": "fold"}

        if can_check:
            if street == "river" and random.random() < 0.1 and n_opponents == 1:
                return _make_raise(game_state, 0.6)
            return {"action": "check"}
        return {"action": "fold"}

    except Exception:
        try:
            if game_state.get("can_check"):
                return {"action": "check"}
            if game_state.get("amount_owed", 0) == 0:
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}


def _preflop_action(game_state, tier, position, n_opponents, eff_stack_bb):
    """Preflop decision making."""
    owed = game_state["amount_owed"]
    can_check = game_state["can_check"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    min_raise = game_state["min_raise_to"]
    bet_street = game_state["your_bet_this_street"]
    current_bet = game_state["current_bet"]
    cards = game_state["your_cards"]

    facing_raise = current_bet > 100
    facing_3bet = current_bet > 300
    facing_4bet = current_bet > 800

    if eff_stack_bb < 15:
        if tier <= 2:
            return {"action": "all_in"}
        if tier == 3 and (position in ("late", "middle") or facing_raise):
            return {"action": "all_in"}
        if tier == 4 and position == "late" and not facing_raise:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if tier == 1:
        if facing_4bet:
            return {"action": "all_in"}
        if facing_3bet:
            return _make_raise(game_state, 1.0)
        if facing_raise:
            return _make_raise(game_state, 1.0)
        return _make_raise(game_state, 0.75)

    if tier == 2:
        if facing_4bet:
            r1 = cards[0][0]
            if r1 == r1 and _hand_key(cards) in ("JJp", "QQp"):
                return {"action": "call"}
            return {"action": "call"}
        if facing_3bet:
            return {"action": "call"}
        if facing_raise:
            if position in ("late", "blinds"):
                return _make_raise(game_state, 0.85)
            return {"action": "call"}
        return _make_raise(game_state, 0.65)

    if tier == 3:
        if facing_3bet:
            if position in ("late",) and owed < stack * 0.12:
                return {"action": "call"}
            return {"action": "fold"}
        if facing_raise:
            if position in ("late", "middle"):
                return {"action": "call"}
            if owed <= 200:
                return {"action": "call"}
            return {"action": "fold"}
        return _make_raise(game_state, 0.55)

    if tier == 4:
        if facing_3bet:
            return {"action": "fold"}
        if facing_raise:
            if position == "late" and owed <= 250 and eff_stack_bb > 30:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if position in ("late", "middle"):
            return _make_raise(game_state, 0.5)
        if position == "blinds" and can_check:
            return {"action": "check"}
        if position == "blinds" and owed <= 100:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if tier == 5:
        if facing_raise:
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if position == "late" and n_opponents <= 3:
            return _make_raise(game_state, 0.45)
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    if position == "late" and n_opponents <= 2 and random.random() < 0.25:
        return _make_raise(game_state, 0.45)
    return {"action": "fold"}
