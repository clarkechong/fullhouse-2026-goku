"""
gen_median_04 — Elite 6-max NLHE bot for Fullhouse Hackathon.
Advanced Monte Carlo equity, deep opponent modeling, position-aware play,
GTO-inspired bet sizing, draw semi-bluffs, c-betting, probe betting,
check-raise bluffs, and dynamic exploitation.
"""
import random
import eval7

BOT_NAME = "GenMedian04"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
BIG_BLIND = 100
SMALL_BLIND = 50
STARTING_STACK = 10000


OPPONENT_STATS = {}
HANDS_PLAYED = 0
LAST_HAND_ID = None
WAS_PREFLOP_AGGRESSOR = False
PREV_HAND_LOG = []
MY_SEAT = None
HAND_HISTORY_ACTIONS = {}


PREFLOP_TIERS = {}

def _build_tiers():
    tiers = [
        (1.00, ["AA", "KK"]),
        (0.96, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo", "AQs"]),
        (0.84, ["TT", "AJs", "ATs", "KQs"]),
        (0.76, ["99", "AQo", "KJs", "KTs", "QJs", "QTs", "JTs"]),
        (0.66, ["88", "77", "AJo", "ATo", "KQo", "KJo", "A9s", "A8s", "A7s",
                 "A5s", "K9s", "T9s", "98s", "87s", "76s"]),
        (0.54, ["66", "55", "A6s", "A4s", "A3s", "A2s", "KTo", "QJo", "QTo",
                 "JTo", "J9s", "T8s", "97s", "86s", "75s", "65s", "54s"]),
        (0.42, ["44", "33", "22", "A9o", "A8o", "A7o", "K8s", "K7s", "K6s",
                 "Q9s", "J8s", "T7s", "96s", "85s", "74s", "64s", "53s", "43s"]),
        (0.30, ["A6o", "A5o", "A4o", "A3o", "A2o", "K9o", "K5s", "K4s", "K3s",
                 "K2s", "Q8s", "Q7s", "J7s", "T6s", "95s", "84s", "73s", "63s",
                 "52s", "42s"]),
        (0.18, ["K8o", "K7o", "K6o", "Q9o", "Q8o", "J9o", "J8o", "T9o", "T8o",
                 "98o", "87o", "76o", "65o", "54o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            PREFLOP_TIERS[h] = score

_build_tiers()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + suited


def get_position(seat, players):
    active = sorted([p["seat"] for p in players if not p["is_folded"] and p["stack"] >= 0])
    n = len(active)
    if n <= 2:
        return "late"
    try:
        idx = active.index(seat)
    except ValueError:
        return "middle"
    frac = idx / max(n - 1, 1)
    if frac <= 0.33:
        return "early"
    if frac <= 0.66:
        return "middle"
    return "late"


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2500):
    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed_board = 5 - len(bd)
    cards_needed_total = cards_needed_board + n_opponents * 2

    if len(live) < cards_needed_total:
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


def categorize_hand(my_cards_str, board_str):
    if not board_str:
        return "preflop"

    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    full = my + bd

    my_score = eval7.evaluate(full)
    hand_type = eval7.handtype(my_score)

    if hand_type in ("Straight Flush", "Four of a Kind", "Full House"):
        return "monster"
    if hand_type == "Flush":
        return "monster"
    if hand_type == "Straight":
        return "strong"
    if hand_type == "Three of a Kind":
        return "strong"
    if hand_type == "Two Pair":
        return "strong"
    if hand_type == "Pair":
        board_ranks = [c[0] for c in board_str]
        my_ranks = [c[0] for c in my_cards_str]
        if board_ranks:
            board_rank_vals = sorted([RANK_VAL.get(r, 13) for r in board_ranks])
            top_board_val = board_rank_vals[0]
            if my_ranks[0] == my_ranks[1]:
                my_rank_val = RANK_VAL.get(my_ranks[0], 13)
                if my_rank_val < top_board_val:
                    return "overpair"
            for mr in my_ranks:
                if RANK_VAL.get(mr, 13) == top_board_val:
                    return "top_pair"
            if len(board_rank_vals) >= 2:
                second_board_val = board_rank_vals[1]
                for mr in my_ranks:
                    if RANK_VAL.get(mr, 13) == second_board_val:
                        return "second_pair"
        return "weak_pair"

    suits = [c[1] for c in my_cards_str + board_str]
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    my_suits = [c[1] for c in my_cards_str]
    has_flush_draw = False
    for s in my_suits:
        if suit_counts.get(s, 0) >= 4 and len(bd) < 5:
            has_flush_draw = True
            break

    all_ranks = sorted(set(RANK_VAL.get(c[0], 13) for c in my_cards_str + board_str))
    has_oesd = False
    has_gutshot = False

    for i in range(len(all_ranks) - 3):
        window = all_ranks[i:i + 4]
        if window[-1] - window[0] == 3:
            has_oesd = True
            break

    rank_set = set(all_ranks)
    if len(rank_set & {0, 9, 10, 11, 12}) >= 4:
        has_oesd = True

    if not has_oesd:
        for i in range(len(all_ranks) - 3):
            window = all_ranks[i:i + 4]
            if window[-1] - window[0] <= 4:
                has_gutshot = True
                break

    if has_flush_draw and has_oesd:
        return "combo_draw"
    if has_flush_draw:
        return "flush_draw"
    if has_oesd:
        return "oesd"
    if has_gutshot:
        return "gutshot"

    if board_str:
        board_best_val = min(RANK_VAL.get(c[0], 13) for c in board_str)
        my_rank_vals = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        n_overcards = sum(1 for v in my_rank_vals if v < board_best_val)
        if n_overcards >= 2:
            return "two_overcards"
        if n_overcards == 1:
            return "one_overcard"

    return "nothing"


def board_texture(board_str):
    if not board_str or len(board_str) < 3:
        return {"wet": False, "paired": False, "monotone": False, "connected": False,
                "flush_possible": False, "high": False}

    ranks = sorted([RANK_VAL.get(c[0], 13) for c in board_str])
    suits = [c[1] for c in board_str]

    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    monotone = max(suit_counts.values()) >= 3
    flush_possible = max(suit_counts.values()) >= 3
    paired = len(set(ranks)) < len(ranks)

    connected = False
    if len(ranks) >= 3:
        for i in range(len(ranks) - 2):
            if ranks[i + 2] - ranks[i] <= 4:
                connected = True
                break

    wet = (flush_possible or connected) and not paired
    high = ranks[0] <= 3

    return {
        "wet": wet, "paired": paired, "monotone": monotone,
        "connected": connected, "flush_possible": flush_possible,
        "high": high,
    }


def _init_stats():
    return {
        "hands": 0,
        "vpip": 0,
        "pfr": 0,
        "folds": 0,
        "calls": 0,
        "raises": 0,
        "checks": 0,
        "postflop_bets": 0,
        "postflop_folds": 0,
        "postflop_calls": 0,
        "postflop_checks": 0,
        "three_bet": 0,
        "fold_to_raise": 0,
        "raise_faced": 0,
        "cbet_made": 0,
        "cbet_opportunities": 0,
        "fold_to_cbet": 0,
        "cbet_faced": 0,
        "river_bets": 0,
        "river_actions": 0,
        "went_to_showdown": 0,
    }


def update_tracking(game_state):
    global HANDS_PLAYED, LAST_HAND_ID, PREV_HAND_LOG, MY_SEAT

    hand_id = game_state.get("hand_id", "")
    MY_SEAT = game_state["seat_to_act"]

    if hand_id != LAST_HAND_ID:
        if PREV_HAND_LOG and LAST_HAND_ID is not None:
            _process_hand(PREV_HAND_LOG, game_state["players"])
        LAST_HAND_ID = hand_id
        HANDS_PLAYED += 1
        PREV_HAND_LOG = []

    for p in game_state["players"]:
        if p["bot_id"] not in OPPONENT_STATS:
            OPPONENT_STATS[p["bot_id"]] = _init_stats()

    PREV_HAND_LOG = list(game_state.get("action_log", []))


def _process_hand(action_log, players):
    seat_to_bot = {p["seat"]: p["bot_id"] for p in players}

    for bid in set(seat_to_bot.values()):
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["hands"] += 1

    street = "preflop"
    preflop_vpip = set()
    preflop_pfr = set()
    first_raise_seen = False
    preflop_raiser_seat = None

    for entry in action_log:
        seat = entry.get("seat")
        act = entry.get("action", "")
        bid = seat_to_bot.get(seat, "")

        if not bid or bid not in OPPONENT_STATS:
            continue
        stats = OPPONENT_STATS[bid]

        if act in ("small_blind", "big_blind", "post_blind", "deal"):
            continue

        if act == "fold":
            stats["folds"] += 1
            if street != "preflop":
                stats["postflop_folds"] += 1
            else:
                if first_raise_seen:
                    stats["fold_to_raise"] += 1
                    stats["raise_faced"] += 1
        elif act == "check":
            stats["checks"] += 1
            if street != "preflop":
                stats["postflop_checks"] += 1
        elif act == "call":
            stats["calls"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
                if first_raise_seen:
                    stats["raise_faced"] += 1
            else:
                stats["postflop_calls"] += 1
        elif act in ("raise", "all_in"):
            stats["raises"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
                preflop_pfr.add(bid)
                if first_raise_seen:
                    stats["three_bet"] += 1
                    stats["raise_faced"] += 1
                if not first_raise_seen:
                    first_raise_seen = True
                    preflop_raiser_seat = seat
            else:
                stats["postflop_bets"] += 1
                if street == "river":
                    stats["river_bets"] += 1

        if street != "preflop" and street == "river":
            stats["river_actions"] += 1

    for bid in preflop_vpip:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["vpip"] += 1
    for bid in preflop_pfr:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["pfr"] += 1


def get_villain_profiles(game_state):
    my_seat = game_state["seat_to_act"]
    profiles = {}

    for p in game_state["players"]:
        bid = p["bot_id"]
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        stats = OPPONENT_STATS.get(bid)
        if not stats or stats["hands"] < 8:
            profiles[bid] = {
                "type": "unknown", "vpip": 0.33, "pfr": 0.20,
                "aggression": 0.30, "fold_rate": 0.40,
                "postflop_agg": 0.30, "fold_to_raise": 0.40,
                "confidence": 0.0, "stack": p["stack"],
            }
            continue

        h = stats["hands"]
        vpip = stats["vpip"] / h
        pfr = stats["pfr"] / h
        total_actions = stats["raises"] + stats["calls"] + stats["checks"] + stats["folds"]
        aggression = stats["raises"] / max(total_actions, 1)
        fold_rate = stats["folds"] / max(total_actions, 1)

        pf_total = stats["postflop_bets"] + stats["postflop_calls"] + stats["postflop_checks"] + stats["postflop_folds"]
        postflop_agg = stats["postflop_bets"] / max(pf_total, 1)

        ftr = stats["fold_to_raise"] / max(stats["raise_faced"], 1) if stats["raise_faced"] > 3 else 0.40
        confidence = min(h / 35.0, 1.0)

        if vpip > 0.55 and aggression > 0.35:
            ptype = "lag"
        elif vpip > 0.50:
            ptype = "station"
        elif vpip < 0.22 and aggression > 0.40:
            ptype = "tag"
        elif fold_rate > 0.55:
            ptype = "nit"
        elif vpip < 0.25:
            ptype = "tight"
        else:
            ptype = "reg"

        profiles[bid] = {
            "type": ptype, "vpip": vpip, "pfr": pfr,
            "aggression": aggression, "fold_rate": fold_rate,
            "postflop_agg": postflop_agg, "fold_to_raise": ftr,
            "confidence": confidence, "stack": p["stack"],
        }

    return profiles


def avg_stat(profiles, key, default=0.35):
    vals = [p[key] for p in profiles.values() if p["confidence"] > 0.25]
    return sum(vals) / len(vals) if vals else default


def dominant_type(profiles):
    counts = {}
    for p in profiles.values():
        t = p["type"]
        if t != "unknown":
            counts[t] = counts.get(t, 0) + 1
    return max(counts, key=counts.get) if counts else "unknown"


def make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def pot_bet(pot, fraction, bet_this_street):
    return max(1, int(pot * fraction)) + bet_this_street


def count_opponents(game_state):
    return max(1, sum(
        1 for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
    ))


def effective_stack_size(game_state):
    stacks = [game_state["your_stack"]]
    for p in game_state["players"]:
        if not p["is_folded"] and not p["is_all_in"] and p["seat"] != game_state["seat_to_act"]:
            stacks.append(p["stack"])
    return min(stacks) if stacks else game_state["your_stack"]


def has_position(game_state):
    """True if we act last among remaining players this street."""
    seat = game_state["seat_to_act"]
    active = sorted([p["seat"] for p in game_state["players"]
                     if not p["is_folded"] and p["stack"] >= 0])
    if not active:
        return True
    return seat == active[-1]


def preflop_decide(game_state):
    global WAS_PREFLOP_AGGRESSOR

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = PREFLOP_TIERS.get(hand, 0.10)

    position = get_position(game_state["seat_to_act"], game_state["players"])
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    current_bet = game_state["current_bet"]
    bet_this_street = game_state["your_bet_this_street"]

    n_active = sum(1 for p in game_state["players"] if not p["is_folded"] and p["stack"] >= 0)
    is_hu = n_active <= 2
    bb_count = stack / BIG_BLIND

    facing_raise = current_bet > BIG_BLIND
    facing_3bet = current_bet > 3 * BIG_BLIND
    facing_4bet = current_bet > 8 * BIG_BLIND

    profiles = get_villain_profiles(game_state)
    opp_fold = avg_stat(profiles, "fold_rate", 0.40)
    opp_vpip = avg_stat(profiles, "vpip", 0.33)

    WAS_PREFLOP_AGGRESSOR = False

    if bb_count < 15:
        if tier >= 0.66:
            WAS_PREFLOP_AGGRESSOR = True
            return {"action": "all_in"}
        if tier >= 0.42 and position == "late" and not facing_raise:
            WAS_PREFLOP_AGGRESSOR = True
            return {"action": "all_in"}
        if tier >= 0.54 and is_hu:
            WAS_PREFLOP_AGGRESSOR = True
            return {"action": "all_in"}
        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND and tier >= 0.18:
            return {"action": "call"}
        return {"action": "fold"}

    if is_hu:
        if tier >= 0.84:
            WAS_PREFLOP_AGGRESSOR = True
            if facing_raise:
                return make_raise(int(current_bet * 3), stack, bet_this_street, min_raise)
            return make_raise(max(min_raise, int(2.8 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if tier >= 0.42:
            if facing_4bet:
                if tier >= 0.84:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_3bet:
                if tier >= 0.66:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                if tier >= 0.66:
                    WAS_PREFLOP_AGGRESSOR = True
                    return make_raise(int(current_bet * 2.8), stack, bet_this_street, min_raise)
                return {"action": "call"}
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if tier >= 0.18:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.22:
                    return {"action": "call"}
                return {"action": "fold"}
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(max(min_raise, int(2.3 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if not facing_raise and random.random() < 0.30:
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(max(min_raise, int(2.2 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND:
            return {"action": "call"}
        return {"action": "fold"}

    pos_bonus = {"early": -0.10, "middle": 0.0, "late": 0.12}
    adj = tier + pos_bonus.get(position, 0.0)

    if position == "late" and not facing_raise and opp_fold > 0.50:
        adj += 0.08
    if opp_vpip > 0.50 and facing_raise:
        adj -= 0.05

    if facing_4bet:
        if tier >= 0.96:
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(int(current_bet * 2.2), stack, bet_this_street, min_raise)
        if tier >= 0.84:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(int(current_bet * 2.5), stack, bet_this_street, min_raise)
        if tier >= 0.66:
            return {"action": "call"}
        if tier >= 0.54 and position == "late" and random.random() < 0.12:
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(int(current_bet * 2.5), stack, bet_this_street, min_raise)
        return {"action": "fold"}

    if adj >= 0.88:
        WAS_PREFLOP_AGGRESSOR = True
        if facing_raise:
            return make_raise(int(current_bet * 3), stack, bet_this_street, min_raise)
        return make_raise(max(min_raise, int(pot + BIG_BLIND)), stack, bet_this_street, min_raise)

    if adj >= 0.58:
        if facing_raise:
            if adj >= 0.76 and random.random() < 0.28:
                WAS_PREFLOP_AGGRESSOR = True
                return make_raise(int(current_bet * 3), stack, bet_this_street, min_raise)
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.22:
                return {"action": "call"}
            if tier >= 0.54:
                return {"action": "call"}
            return {"action": "fold"}
        WAS_PREFLOP_AGGRESSOR = True
        return make_raise(max(min_raise, int(pot + SMALL_BLIND)), stack, bet_this_street, min_raise)

    if adj >= 0.38:
        if facing_raise:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.15 and position in ("middle", "late"):
                return {"action": "call"}
            if pot_odds < 0.10:
                return {"action": "call"}
            return {"action": "fold"}
        if position in ("middle", "late"):
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(max(min_raise, int(pot + SMALL_BLIND)), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if adj >= 0.25 and position == "late" and not facing_raise:
        if random.random() < 0.55:
            WAS_PREFLOP_AGGRESSOR = True
            return make_raise(max(min_raise, int(pot + SMALL_BLIND)), stack, bet_this_street, min_raise)

    if game_state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}


def postflop_decide(game_state):
    cards = game_state["your_cards"]
    board = game_state["community_cards"]
    street = game_state["street"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    can_check = game_state["can_check"]
    position = get_position(game_state["seat_to_act"], game_state["players"])
    in_position = has_position(game_state)

    n_opp = count_opponents(game_state)
    is_multiway = n_opp >= 3
    spr = stack / pot if pot > 0 else 100
    eff_stack = effective_stack_size(game_state)

    if street == "river":
        samples = 3500
    elif street == "turn":
        samples = 3000
    else:
        samples = 2500
    if n_opp >= 4:
        samples = max(1200, samples - 600)
    elif n_opp >= 3:
        samples = max(1500, samples - 400)

    equity = monte_carlo_equity(cards, board, n_opp, samples)
    hand_cat = categorize_hand(cards, board)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0
    tex = board_texture(board)

    profiles = get_villain_profiles(game_state)
    dom_type = dominant_type(profiles)
    conf = max(p["confidence"] for p in profiles.values()) if profiles else 0.0
    opp_fold = avg_stat(profiles, "fold_rate", 0.40)
    opp_agg = avg_stat(profiles, "postflop_agg", 0.30)

    bluff_mult = 1.0
    value_mult = 1.0
    call_bonus = 0.0

    if conf > 0.35:
        scale = conf
        if dom_type == "station":
            bluff_mult = max(0.25, 1.0 - 0.65 * scale)
            value_mult = 1.0 + 0.30 * scale
        elif dom_type == "nit":
            bluff_mult = 1.0 + 0.55 * scale
        elif dom_type == "lag":
            call_bonus = 0.07 * scale
            bluff_mult = max(0.5, 1.0 - 0.35 * scale)
        elif dom_type == "tag":
            bluff_mult = max(0.55, 1.0 - 0.25 * scale)
            call_bonus = 0.04 * scale
        elif dom_type == "tight":
            bluff_mult = 1.0 + 0.40 * scale

    eff_equity = equity
    if street != "river":
        implied_mult = min(eff_stack / max(pot, 1), 4) / 4
        if hand_cat == "combo_draw":
            eff_equity += 0.10 + 0.04 * implied_mult
        elif hand_cat == "flush_draw":
            eff_equity += 0.06 + 0.03 * implied_mult
        elif hand_cat == "oesd":
            eff_equity += 0.05 + 0.02 * implied_mult
        elif hand_cat == "gutshot":
            eff_equity += 0.02 + 0.01 * implied_mult

    def value_sizing(base_pct):
        """Adjust value bet sizing based on SPR and street."""
        pct = base_pct * value_mult
        if spr < 3:
            pct = min(pct * 1.3, 1.0)
        if street == "river":
            pct *= 1.10
        return pct

    def bluff_sizing():
        """Bluff sizing: smaller = more efficient."""
        if street == "river":
            return 0.60 if n_opp == 1 else 0.55
        if tex.get("wet"):
            return 0.55
        return 0.33

    if hand_cat == "monster" or equity > 0.85:
        if (can_check and in_position and not tex.get("wet") and
                street != "river" and n_opp <= 2 and random.random() < 0.18):
            return {"action": "check"}

        if owed > 0:
            if spr < 2.5:
                return {"action": "all_in"}
            raise_to = int(owed * 2.2 + pot * 0.75 * value_mult) + bet_this_street
            return make_raise(raise_to, stack, bet_this_street, min_raise)

        sizing = value_sizing(0.70)
        bet_target = pot_bet(pot, sizing, bet_this_street)
        return make_raise(bet_target, stack, bet_this_street, min_raise)

    if hand_cat in ("strong", "top_pair", "overpair") or equity > 0.65:
        if can_check:
            if equity > 0.55 or (in_position and equity > 0.50):
                sizing = value_sizing(0.55)
                if tex.get("wet") and street != "river":
                    sizing = value_sizing(0.65)
                bet_target = pot_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds + 0.03:
            if equity > 0.75 and spr > 2 and n_opp <= 2:
                raise_to = int(owed * 2.5 + pot * 0.60 * value_mult) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            if spr < 2.5 and equity > 0.72:
                return {"action": "all_in"}
            return {"action": "call"}
        if equity + call_bonus > pot_odds - 0.03:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "second_pair":
        if can_check:
            if not tex.get("wet") and equity > 0.52 and n_opp <= 2:
                sizing = value_sizing(0.40)
                bet_target = pot_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if can_check and WAS_PREFLOP_AGGRESSOR and street == "flop":
        cbet_freq = 0.62 * bluff_mult
        if not tex.get("wet"):
            cbet_freq = min(0.82, cbet_freq + 0.18)
        if is_multiway:
            cbet_freq *= 0.40
        elif n_opp >= 2:
            cbet_freq *= 0.65

        if random.random() < cbet_freq:
            sizing = bluff_sizing()
            if hand_cat in ("combo_draw", "flush_draw", "oesd"):
                sizing = 0.55
            bet_target = pot_bet(pot, sizing, bet_this_street)
            return make_raise(bet_target, stack, bet_this_street, min_raise)

    if hand_cat in ("combo_draw", "flush_draw", "oesd"):
        if street == "river":
            if can_check and random.random() < 0.22 * bluff_mult and n_opp <= 2:
                bet_target = pot_bet(pot, 0.60, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            if can_check:
                return {"action": "check"}
            if equity + call_bonus > pot_odds:
                return {"action": "call"}
            return {"action": "fold"}

        if can_check:
            semi_freq = 0.48 * bluff_mult
            if hand_cat == "combo_draw":
                semi_freq = 0.62 * bluff_mult
            if in_position:
                semi_freq += 0.10
            if n_opp == 1:
                semi_freq += 0.08
            if is_multiway:
                semi_freq *= 0.35

            if random.random() < semi_freq:
                sizing = 0.55 if hand_cat == "combo_draw" else 0.48
                bet_target = pot_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds:
            if hand_cat == "combo_draw" and n_opp <= 2 and random.random() < 0.25 * bluff_mult:
                raise_to = int(owed * 2.5 + pot * 0.55) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        implied_factor = min(eff_stack / max(pot + owed, 1), 5) / 5 * 0.07
        if eff_equity + implied_factor + call_bonus > pot_odds:
            return {"action": "call"}

        return {"action": "fold"}

    if hand_cat == "gutshot":
        if can_check:
            if (in_position and n_opp == 1 and street != "river"
                    and random.random() < 0.20 * bluff_mult):
                bet_target = pot_bet(pot, 0.40, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "weak_pair":
        if can_check:
            if not tex.get("wet") and equity > 0.52 and n_opp <= 2:
                sizing = value_sizing(0.35)
                bet_target = pot_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat in ("two_overcards", "one_overcard"):
        if can_check:
            if WAS_PREFLOP_AGGRESSOR and street == "flop" and random.random() < 0.40 * bluff_mult:
                bet_target = pot_bet(pot, 0.38, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}
        bonus = 0.03 if hand_cat == "two_overcards" else 0.0
        if equity + call_bonus + bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if can_check:
        if WAS_PREFLOP_AGGRESSOR and street == "turn" and n_opp <= 2:
            probe_freq = 0.32 * bluff_mult
            if not tex.get("wet"):
                probe_freq += 0.10
            if random.random() < probe_freq:
                bet_target = pot_bet(pot, 0.40, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)

        if in_position and n_opp == 1 and street != "river":
            probe_freq = 0.22 * bluff_mult
            if random.random() < probe_freq:
                bet_target = pot_bet(pot, 0.38, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)

        if street == "river" and n_opp == 1 and opp_fold > 0.42:
            bluff_freq = 0.18 * bluff_mult
            if random.random() < bluff_freq:
                bet_target = pot_bet(pot, 0.58, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if (in_position and n_opp == 1 and street == "flop"
            and owed <= pot * 0.4 and random.random() < 0.15):
        return {"action": "call"}

    if equity + call_bonus > pot_odds and owed <= pot * 0.20:
        return {"action": "call"}

    return {"action": "fold"}


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        update_tracking(game_state)

        global WAS_PREFLOP_AGGRESSOR
        if game_state["street"] == "preflop":
            WAS_PREFLOP_AGGRESSOR = False
            return preflop_decide(game_state)
        else:
            return postflop_decide(game_state)
    except Exception:
        try:
            if game_state.get("can_check"):
                return {"action": "check"}
            if game_state.get("amount_owed", 0) == 0:
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}
