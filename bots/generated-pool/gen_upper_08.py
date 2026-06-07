"""
gen_upper_08 — Elite 6-max NLHE poker bot.
High-sample eval7 Monte Carlo equity, position-aware preflop ranges with
3-bet/4-bet/5-bet logic, per-opponent Bayesian stat tracking with confidence-
scaled exploits, board texture analysis, draw detection with implied odds,
adaptive bet sizing, SPR commitment, c-betting/barreling/check-raising,
river polarization, short-stack push/fold, heads-up adjustments.
"""

import random
import eval7
from collections import defaultdict

BOT_NAME = "Upper08"


BB = 100
SB = 50
STARTING_STACK = 10000
RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
RANK_NUM = {r: 14 - i for i, r in enumerate(RANK_ORDER)}
SUITS = "shdc"


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA"]),
        (0.97, ["KK"]),
        (0.94, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo"]),
        (0.85, ["TT", "AQs", "KQs"]),
        (0.80, ["99", "AJs", "AQo", "KJs", "KTs", "QJs"]),
        (0.72, ["88", "ATs", "A5s", "KQo", "QTs", "JTs", "T9s"]),
        (0.64, ["77", "66", "A9s", "A8s", "A7s", "A6s", "A4s", "A3s", "A2s",
                 "KJo", "K9s", "Q9s", "J9s", "98s", "87s", "76s", "65s"]),
        (0.54, ["55", "44", "33", "22", "AJo", "ATo", "KTo", "K8s", "K7s",
                 "K6s", "K5s", "QJo", "QTo", "JTo", "T8s", "97s", "86s",
                 "75s", "64s", "54s"]),
        (0.42, ["A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
                 "K9o", "K4s", "K3s", "K2s", "Q8s", "J8s", "T7s", "96s",
                 "85s", "74s", "53s", "43s"]),
        (0.30, ["K8o", "K7o", "K6o", "K5o", "Q9o", "Q7s", "Q6s", "Q5s",
                 "J7s", "T6s", "95s", "84s", "73s", "63s", "52s", "42s",
                 "32s"]),
        (0.18, ["K4o", "K3o", "K2o", "Q8o", "Q7o", "Q6o", "J9o", "J8o",
                 "T8o", "T9o", "98o", "87o", "76o", "65o", "54o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            HAND_TIERS[h] = score

_init_tiers()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position_label(seat, players):
    active_seats = sorted([p["seat"] for p in players
                           if p["state"] != "busted"])
    n = len(active_seats)
    if n <= 1:
        return "BTN"
    if seat not in active_seats:
        return "MP"
    idx = active_seats.index(seat)
    labels_map = {
        2: ["BTN", "BB"],
        3: ["BTN", "SB", "BB"],
        4: ["CO", "BTN", "SB", "BB"],
        5: ["EP", "CO", "BTN", "SB", "BB"],
        6: ["EP", "MP", "CO", "BTN", "SB", "BB"],
    }
    labels = labels_map.get(n, ["EP", "MP", "CO", "BTN", "SB", "BB"])
    return labels[idx % len(labels)]


def position_open_threshold(pos):
    return {
        "EP": 0.64, "MP": 0.54, "CO": 0.42, "BTN": 0.30,
        "SB": 0.42, "BB": 999.0,
    }.get(pos, 0.54)


def position_multiplier(pos):
    return {
        "EP": -0.10, "MP": -0.03, "CO": 0.06, "BTN": 0.14,
        "SB": 0.04, "BB": 0.10,
    }.get(pos, 0.0)


_eval7_deck = eval7.Deck().cards

def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2500):
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
    except Exception:
        return 0.5
    dead = set(my + bd)
    live = [c for c in _eval7_deck if c not in dead]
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
            opp_score = eval7.evaluate([live[idx], live[idx + 1]] + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 1.0
    return (wins + ties * 0.5) / n_samples


def _rank_counts(board):
    counts = defaultdict(int)
    for c in board:
        counts[c[0]] += 1
    return counts


def _suit_counts(board):
    counts = defaultdict(int)
    for c in board:
        counts[c[1]] += 1
    return counts


def board_high_card(board):
    if not board:
        return 0
    return max(RANK_NUM[c[0]] for c in board)


def board_is_paired(board):
    return any(v >= 2 for v in _rank_counts(board).values())


def board_has_trips(board):
    return any(v >= 3 for v in _rank_counts(board).values())


def board_is_monotone(board):
    if len(board) < 3:
        return False
    return max(_suit_counts(board).values()) >= 3


def board_flush_possible(board):
    if len(board) < 3:
        return False
    return max(_suit_counts(board).values()) >= 3


def board_flush_complete(board):
    if len(board) < 5:
        return False
    return max(_suit_counts(board).values()) >= 3


def board_connectedness(board):
    if len(board) < 2:
        return 0.0
    nums = sorted(set(RANK_NUM[c[0]] for c in board))
    if not nums:
        return 0.0
    gaps = sum(1 for i in range(len(nums) - 1) if nums[i + 1] - nums[i] <= 2)
    return gaps / max(len(nums) - 1, 1)


def board_straight_possible(board):
    if len(board) < 3:
        return False
    nums = set(RANK_NUM[c[0]] for c in board)
    if 14 in nums:
        nums.add(1)
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if len(nums & window) >= 3:
            return True
    return False


def board_texture_class(board):
    if len(board) < 3:
        return "dry"
    conn = board_connectedness(board)
    mono = board_is_monotone(board)
    wetness = 0
    if mono:
        wetness += 3
    elif max(_suit_counts(board).values()) == 2:
        wetness += 1
    if conn > 0.6:
        wetness += 2
    elif conn > 0.3:
        wetness += 1
    if board_is_paired(board):
        wetness -= 1
    high = board_high_card(board)
    if high >= 12:
        wetness += 0
    if wetness >= 3:
        return "wet"
    elif wetness >= 1:
        return "semi_wet"
    return "dry"


def board_scariness(board):
    """0-1 score of how scary/coordinated the board is."""
    if len(board) < 3:
        return 0.0
    score = 0.0
    sc = _suit_counts(board)
    max_suit = max(sc.values())
    if max_suit >= 4:
        score += 0.4
    elif max_suit == 3:
        score += 0.25
    elif max_suit == 2:
        score += 0.1
    conn = board_connectedness(board)
    score += conn * 0.3
    if board_is_paired(board):
        score += 0.1
    if board_has_trips(board):
        score += 0.15
    if board_high_card(board) >= 12:
        score += 0.05
    return min(score, 1.0)


def has_flush_draw(my_cards, board):
    if len(board) >= 5:
        return False
    for suit in SUITS:
        my_c = sum(1 for c in my_cards if c[1] == suit)
        bd_c = sum(1 for c in board if c[1] == suit)
        if my_c + bd_c == 4 and my_c >= 1:
            return True
    return False


def has_made_flush(my_cards, board):
    for suit in SUITS:
        my_c = sum(1 for c in my_cards if c[1] == suit)
        bd_c = sum(1 for c in board if c[1] == suit)
        if my_c + bd_c >= 5 and my_c >= 1:
            return True
    return False


def has_nut_flush_draw(my_cards, board):
    if not has_flush_draw(my_cards, board):
        return False
    for suit in SUITS:
        my_suit = [c for c in my_cards if c[1] == suit]
        bd_suit = [c for c in board if c[1] == suit]
        if len(my_suit) + len(bd_suit) == 4 and my_suit:
            if any(c[0] == "A" for c in my_suit):
                return True
    return False


def _get_rank_set(cards):
    nums = set(RANK_NUM[c[0]] for c in cards)
    if 14 in nums:
        nums.add(1)
    return nums


def has_straight_draw(my_cards, board):
    """Returns (oesd, gutshot)."""
    if len(board) >= 5:
        return False, False
    all_nums = _get_rank_set(my_cards + board)
    my_nums = _get_rank_set(my_cards)
    oesd = False
    gutshot = False
    for start in range(1, 11):
        window = set(range(start, start + 5))
        overlap = all_nums & window
        if len(overlap) == 4 and (my_nums & window):
            missing = (window - overlap).pop()
            if missing == start or missing == start + 4:
                oesd = True
            else:
                gutshot = True
    return oesd, gutshot


def has_made_straight(my_cards, board):
    all_nums = _get_rank_set(my_cards + board)
    my_nums = _get_rank_set(my_cards)
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if window <= all_nums and (my_nums & window):
            return True
    return False


def count_overcards(my_cards, board):
    if not board:
        return 2
    bmax = board_high_card(board)
    return sum(1 for c in my_cards if RANK_NUM[c[0]] > bmax)


def has_top_pair(my_cards, board):
    if not board:
        return False
    top = max(RANK_NUM[c[0]] for c in board)
    return any(RANK_NUM[c[0]] == top for c in my_cards)


def has_second_pair(my_cards, board):
    if len(board) < 2:
        return False
    board_ranks = sorted([RANK_NUM[c[0]] for c in board], reverse=True)
    second = board_ranks[1] if len(board_ranks) > 1 else 0
    return any(RANK_NUM[c[0]] == second for c in my_cards) and not has_top_pair(my_cards, board)


def has_overpair(my_cards, board):
    if not board:
        return False
    r1, r2 = my_cards[0][0], my_cards[1][0]
    if r1 != r2:
        return False
    return RANK_NUM[r1] > board_high_card(board)


def has_two_pair_plus(my_cards, board):
    if not board:
        return False
    my_ranks = [c[0] for c in my_cards]
    board_ranks = [c[0] for c in board]
    matched = sum(1 for r in my_ranks if r in board_ranks)
    if matched >= 2:
        return True
    if my_ranks[0] == my_ranks[1]:
        if any(board_ranks.count(r) >= 2 for r in set(board_ranks)):
            return True
    return False


def has_set(my_cards, board):
    if not board:
        return False
    r1, r2 = my_cards[0][0], my_cards[1][0]
    if r1 != r2:
        return False
    return any(c[0] == r1 for c in board)


def has_trips_using_one(my_cards, board):
    if not board:
        return False
    rc = _rank_counts(board)
    for r, cnt in rc.items():
        if cnt >= 2 and any(c[0] == r for c in my_cards):
            return True
    return False


def has_full_house_plus(my_cards, board):
    if len(board) < 3:
        return False
    try:
        my = [eval7.Card(c) for c in my_cards]
        bd = [eval7.Card(c) for c in board]
        while len(bd) < 5:
            bd = bd
            break
        if len(bd) == 5:
            score = eval7.evaluate(my + bd)
            hand_type = eval7.handtype(score)
            return hand_type in ("Full House", "Four of a Kind", "Straight Flush")
    except Exception:
        pass
    return False


def classify_hand_strength(my_cards, board, equity):
    """Classify into categories for strategy selection."""
    if not board:
        return "preflop"

    made_flush = has_made_flush(my_cards, board)
    made_straight = has_made_straight(my_cards, board)
    set_h = has_set(my_cards, board)
    two_pair = has_two_pair_plus(my_cards, board)
    overpair_h = has_overpair(my_cards, board)
    top_pair_h = has_top_pair(my_cards, board)
    second_pair_h = has_second_pair(my_cards, board)

    if equity >= 0.88 or made_flush or (made_straight and equity > 0.75):
        return "monster"
    if set_h or (two_pair and equity > 0.65):
        return "very_strong"
    if overpair_h or (top_pair_h and equity > 0.60):
        return "strong"
    if top_pair_h or (second_pair_h and equity > 0.50):
        return "medium"
    if has_flush_draw(my_cards, board) or has_straight_draw(my_cards, board)[0]:
        return "drawing"
    if has_straight_draw(my_cards, board)[1]:
        return "weak_draw"
    if equity > 0.40:
        return "marginal"
    return "air"


_opponent_stats = {}
_hand_actions_seen = {}
_last_hand_id = None
_pfr_this_hand = False
_was_aggressor_preflop = False
_hands_played = 0
_my_last_street_action = {}
_hand_preflop_raiser_seat = {}
_hand_preflop_raise_count = {}


def _get_stats(bot_id):
    if bot_id not in _opponent_stats:
        _opponent_stats[bot_id] = {
            "hands_seen": 0,
            "vpip": 0, "vpip_opp": 0,
            "pfr": 0, "pfr_opp": 0,
            "three_bet": 0, "three_bet_opp": 0,
            "fold_to_3bet": 0, "fold_to_3bet_opp": 0,
            "cbet": 0, "cbet_opp": 0,
            "fold_to_cbet": 0, "fold_to_cbet_opp": 0,
            "double_barrel": 0, "double_barrel_opp": 0,
            "fold_to_barrel": 0, "fold_to_barrel_opp": 0,
            "check_raise": 0, "check_raise_opp": 0,
            "agg_actions": 0, "passive_actions": 0,
            "fold_to_bet": 0, "fold_to_bet_opp": 0,
            "river_bet": 0, "river_check": 0,
            "showdown_count": 0,
            "total_actions": 0,
            "limp": 0, "limp_opp": 0,
            "went_to_sd": 0, "went_to_sd_opp": 0,
            "overbet": 0, "overbet_opp": 0,
        }
    return _opponent_stats[bot_id]


def _process_action_log(game_state):
    """Incrementally process action log to update opponent stats."""
    hand_id = game_state.get("hand_id", "")
    my_seat = game_state["seat_to_act"]
    seat_to_bot = {}
    my_bot_id = None
    for p in game_state["players"]:
        seat_to_bot[p["seat"]] = p.get("bot_id", "")
        if p["seat"] == my_seat:
            my_bot_id = p.get("bot_id", "")

    if hand_id not in _hand_actions_seen:
        _hand_actions_seen[hand_id] = set()
    seen = _hand_actions_seen[hand_id]

    action_log = game_state.get("action_log", [])
    preflop_raise_count = _hand_preflop_raise_count.get(hand_id, 0)
    preflop_raiser_seat = _hand_preflop_raiser_seat.get(hand_id, None)

    for i, entry in enumerate(action_log):
        if i in seen:
            continue
        seen.add(i)

        seat = entry.get("seat")
        action = entry.get("action", "")
        street = entry.get("street", "preflop")
        bot_id = seat_to_bot.get(seat, "")

        if street == "preflop" and action in ("raise", "all_in"):
            preflop_raise_count += 1
            preflop_raiser_seat = seat

        if not bot_id or bot_id == my_bot_id:
            continue

        stats = _get_stats(bot_id)
        stats["total_actions"] += 1

        if street == "preflop":
            stats["vpip_opp"] += 1
            stats["pfr_opp"] += 1
            if action in ("raise", "all_in"):
                stats["vpip"] += 1
                stats["pfr"] += 1
                stats["agg_actions"] += 1
                if preflop_raise_count >= 2:
                    stats["three_bet"] += 1
                    stats["three_bet_opp"] += 1
            elif action == "call":
                stats["vpip"] += 1
                stats["passive_actions"] += 1
                if preflop_raise_count == 0:
                    stats["limp"] += 1
                    stats["limp_opp"] += 1
            elif action == "fold":
                stats["passive_actions"] += 1
                if preflop_raise_count >= 2:
                    stats["fold_to_3bet"] += 1
                    stats["fold_to_3bet_opp"] += 1
        else:
            if action in ("raise", "all_in"):
                stats["agg_actions"] += 1
                stats["check_raise_opp"] += 1
            elif action == "call":
                stats["passive_actions"] += 1
            elif action == "fold":
                stats["passive_actions"] += 1
                stats["fold_to_bet"] += 1

            if action in ("call", "fold", "raise", "all_in"):
                stats["fold_to_bet_opp"] += 1

            if street == "river":
                if action in ("raise", "all_in"):
                    stats["river_bet"] += 1
                elif action == "call":
                    pass
                elif action == "fold":
                    pass

    _hand_preflop_raise_count[hand_id] = preflop_raise_count
    _hand_preflop_raiser_seat[hand_id] = preflop_raiser_seat


def _stat_with_default(stats, key, opp_key, default, min_sample=8):
    """Get a stat ratio with Bayesian default, scaling by sample size."""
    n = stats.get(opp_key, 0)
    if n < min_sample:
        if n == 0:
            return default
        raw = stats[key] / max(n, 1)
        weight = n / min_sample
        return raw * weight + default * (1 - weight)
    return stats[key] / max(n, 1)


def get_vpip(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.35
    return _stat_with_default(s, "vpip", "vpip_opp", 0.35)


def get_pfr(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.20
    return _stat_with_default(s, "pfr", "pfr_opp", 0.20)


def get_aggression(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.35
    total = s["agg_actions"] + s["passive_actions"]
    if total < 8:
        if total == 0:
            return 0.35
        raw = s["agg_actions"] / total
        w = total / 8
        return raw * w + 0.35 * (1 - w)
    return s["agg_actions"] / total


def get_fold_to_bet(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.40
    return _stat_with_default(s, "fold_to_bet", "fold_to_bet_opp", 0.40, 6)


def get_fold_to_3bet(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.55
    return _stat_with_default(s, "fold_to_3bet", "fold_to_3bet_opp", 0.55, 5)


def get_confidence(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.0
    n = s["total_actions"]
    if n >= 120:
        return 1.0
    if n >= 60:
        return 0.85
    if n >= 30:
        return 0.65
    if n >= 15:
        return 0.40
    if n >= 5:
        return 0.20
    return 0.05


def classify_opponent(bot_id):
    """Classify opponent type: 'unknown', 'nit', 'tag', 'lag', 'fish', 'maniac'."""
    conf = get_confidence(bot_id)
    if conf < 0.25:
        return "unknown"
    vpip = get_vpip(bot_id)
    pfr = get_pfr(bot_id)
    agg = get_aggression(bot_id)

    if vpip < 0.18 and pfr < 0.12:
        return "nit"
    if vpip < 0.28 and agg > 0.40:
        return "tag"
    if vpip > 0.45 and agg > 0.50:
        return "maniac"
    if vpip > 0.40 and agg > 0.35:
        return "lag"
    if vpip > 0.40 and agg < 0.30:
        return "fish"
    if vpip < 0.30:
        return "tag"
    return "unknown"


def get_table_avg_aggression(game_state):
    my_seat = game_state["seat_to_act"]
    total = 0.0
    count = 0
    for p in game_state["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        bid = p.get("bot_id", "")
        if bid:
            total += get_aggression(bid)
            count += 1
    return total / count if count else 0.35


def _make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    if target < min_raise:
        target = min_raise
    return {"action": "raise", "amount": target}


def _pot_bet(pot, frac, bet_this_street, stack, min_raise):
    target = int(pot * frac) + bet_this_street
    return _make_raise(target, stack, bet_this_street, min_raise)


def _size_for_value(pot, equity, texture, street, spr, villain_type):
    """Dynamic bet sizing based on hand strength, board, and opponent."""
    base = 0.0
    if street == "flop":
        if texture == "dry":
            base = 0.33
        elif texture == "wet":
            base = 0.65
        else:
            base = 0.50
    elif street == "turn":
        base = 0.60
    else:
        base = 0.70

    if equity > 0.85:
        base += 0.10
    elif equity > 0.75:
        base += 0.05
    elif equity < 0.55:
        base -= 0.10

    if villain_type == "fish":
        base += 0.12
    elif villain_type == "maniac":
        base += 0.05
    elif villain_type == "nit":
        base -= 0.10

    if spr < 3 and equity > 0.65:
        base = max(base, 0.75)

    return max(0.25, min(base, 1.2))


def _size_for_bluff(pot, texture, street, villain_fold_rate, spr):
    """Bluff sizing: smaller when we expect folds, bigger for credibility."""
    if street == "flop":
        if texture == "dry":
            base = 0.33
        else:
            base = 0.50
    elif street == "turn":
        base = 0.55
    else:
        base = 0.70
        if villain_fold_rate > 0.55:
            base = 0.65
        else:
            base = 0.80

    return max(0.25, min(base, 1.0))


def implied_odds_mult(my_cards, board, street, stack, pot):
    if street == "river":
        return 1.0
    mult = 1.0
    spr = stack / max(pot, 1)
    fd = has_flush_draw(my_cards, board)
    nfd = has_nut_flush_draw(my_cards, board)
    oesd, gutshot = has_straight_draw(my_cards, board)

    if fd:
        if nfd:
            mult += 0.18 * min(spr / 3, 1.0)
        else:
            mult += 0.10 * min(spr / 3, 1.0)
            if board_is_monotone(board):
                mult -= 0.12
    if oesd:
        mult += 0.12 * min(spr / 3, 1.0)
    elif gutshot:
        mult += 0.05 * min(spr / 3, 1.0)
    if has_set(my_cards, board):
        mult += 0.15 * min(spr / 4, 1.0)
    if has_top_pair(my_cards, board) and not has_two_pair_plus(my_cards, board):
        kicker = min(RANK_NUM[c[0]] for c in my_cards)
        if kicker <= 8:
            mult -= 0.07
    if has_overpair(my_cards, board) and board_texture_class(board) == "wet":
        mult -= 0.05
    return max(mult, 0.5)


def mixed(actions_probs):
    r = random.random()
    cum = 0.0
    for action, prob in actions_probs:
        cum += prob
        if r < cum:
            return action
    return actions_probs[-1][0]


def _find_raiser_bot_id(gs, players, my_seat):
    seat_to_bot = {p["seat"]: p.get("bot_id", "") for p in players}
    for entry in reversed(gs.get("action_log", [])):
        if entry.get("street") != "preflop":
            continue
        if entry.get("action") in ("raise", "all_in"):
            seat = entry.get("seat")
            if seat != my_seat:
                return seat_to_bot.get(seat, "")
    return None


def _find_villain_bot_id(players, my_seat):
    for p in players:
        if p["seat"] != my_seat and not p["is_folded"] and p["state"] not in ("busted", "folded"):
            return p.get("bot_id", "")
    return None


def _count_preflop_raises(action_log):
    count = 0
    for entry in action_log:
        if entry.get("street") != "preflop":
            break
        if entry.get("action") in ("raise", "all_in"):
            count += 1
    return count


def _i_was_last_raiser_preflop(action_log, my_seat):
    for entry in reversed(action_log):
        if entry.get("street") != "preflop":
            return False
        if entry.get("action") in ("raise", "all_in"):
            return entry.get("seat") == my_seat
    return False


def _has_blockers(my_cards, board):
    if not board:
        return False
    board_ranks = [c[0] for c in board]
    my_ranks = [c[0] for c in my_cards]
    if "A" in board_ranks and "A" in my_ranks:
        return True
    sc = _suit_counts(board)
    for suit, cnt in sc.items():
        if cnt >= 3:
            for c in my_cards:
                if c[1] == suit and c[0] in "AKQ":
                    return True
    if board_connectedness(board) > 0.5:
        for c in my_cards:
            if RANK_NUM[c[0]] >= 10:
                return True
    return False


def _should_check_raise(equity, hand_class, pos_label, street, spr,
                         n_opponents, villain_agg, villain_conf):
    """Decide if we should check-raise instead of betting."""
    if n_opponents != 1:
        return False
    if pos_label in ("BTN", "CO"):
        return False

    if hand_class == "monster" and street == "flop":
        return random.random() < 0.35

    if hand_class == "very_strong" and villain_conf > 0.3 and villain_agg > 0.45:
        if street == "flop":
            return random.random() < 0.30
        if street == "turn":
            return random.random() < 0.20

    if hand_class == "drawing" and villain_conf > 0.3 and villain_agg > 0.50:
        if street == "flop":
            return random.random() < 0.15
    return False


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}
    try:
        return _decide_impl(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide_impl(game_state):
    global _last_hand_id, _pfr_this_hand, _was_aggressor_preflop, _hands_played

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.0)
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    street = game_state["street"]
    board = game_state["community_cards"]
    can_check = game_state["can_check"]
    current_bet = game_state["current_bet"]
    hand_id = game_state.get("hand_id", "")
    action_log = game_state.get("action_log", [])

    players = game_state["players"]
    my_seat = game_state["seat_to_act"]
    n_active = sum(1 for p in players if not p["is_folded"] and p["state"] != "busted")
    n_opponents = max(1, n_active - 1)
    pos_label = get_position_label(my_seat, players)

    spr = stack / max(pot, 1)
    effective_stack = min(stack, max((p["stack"] for p in players
                                      if not p["is_folded"] and p["seat"] != my_seat
                                      and p["state"] != "busted"), default=stack))
    eff_spr = effective_stack / max(pot, 1)
    bb_count = stack / BB

    if hand_id != _last_hand_id:
        _last_hand_id = hand_id
        _pfr_this_hand = False
        _was_aggressor_preflop = False
        _hands_played += 1

    _process_action_log(game_state)

    if _hands_played % 40 == 0 and len(_hand_actions_seen) > 80:
        keys = sorted(_hand_actions_seen.keys())
        for k in keys[:-40]:
            _hand_actions_seen.pop(k, None)
            _hand_preflop_raise_count.pop(k, None)
            _hand_preflop_raiser_seat.pop(k, None)

    if street != "preflop" and not _was_aggressor_preflop:
        _was_aggressor_preflop = _i_was_last_raiser_preflop(action_log, my_seat)

    if street == "preflop":
        return _preflop(game_state, hand, tier, pot, stack, owed, min_raise,
                        bet_this_street, can_check, current_bet, pos_label,
                        n_active, n_opponents, bb_count, cards, effective_stack,
                        players, my_seat, action_log)

    return _postflop(game_state, cards, board, hand, tier, pot, stack, owed,
                     min_raise, bet_this_street, can_check, current_bet,
                     street, pos_label, n_active, n_opponents, spr, eff_spr,
                     bb_count, effective_stack, players, my_seat, action_log)


def _preflop(gs, hand, tier, pot, stack, owed, min_raise, bet_this_street,
             can_check, current_bet, pos_label, n_active, n_opponents,
             bb_count, cards, effective_stack, players, my_seat, action_log):
    global _pfr_this_hand, _was_aggressor_preflop

    pos_adj = position_multiplier(pos_label)
    adj_tier = tier + pos_adj

    pf_raises = _count_preflop_raises(action_log)
    facing_raise = current_bet > BB
    facing_3bet = pf_raises >= 2 and current_bet > BB * 2.5
    facing_4bet = pf_raises >= 3 and current_bet > BB * 7
    facing_5bet = pf_raises >= 4

    if n_active <= 2:
        return _preflop_hu(gs, hand, tier, pot, stack, owed, min_raise,
                           bet_this_street, can_check, current_bet, pos_label,
                           bb_count, cards, effective_stack, players, my_seat,
                           pf_raises, action_log)

    if bb_count < 12:
        return _short_stack_pf(hand, tier, adj_tier, stack, can_check,
                                n_active, facing_raise, owed, pot, bb_count,
                                current_bet, min_raise, bet_this_street)

    if facing_5bet:
        if tier >= 0.97:
            return {"action": "all_in"}
        if tier >= 0.94 and owed < stack * 0.5:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_4bet:
        if tier >= 0.94:
            return {"action": "all_in"}
        if tier >= 0.90:
            return {"action": "call"}
        if tier >= 0.80 and owed < stack * 0.20:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_3bet:
        raiser_id = _find_raiser_bot_id(gs, players, my_seat)
        raiser_type = classify_opponent(raiser_id) if raiser_id else "unknown"
        raiser_ftb = get_fold_to_3bet(raiser_id) if raiser_id else 0.55

        if tier >= 0.94:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 2.5
            return _make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.85:
            if raiser_type in ("lag", "maniac"):
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 2.3
                return _make_raise(target, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if tier >= 0.72:
            return {"action": "call"}
        if tier >= 0.64 and pos_label in ("BTN", "CO"):
            if owed < pot * 0.30:
                return {"action": "call"}
        if hand in ("99", "88", "77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 10:
                return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        raiser_id = _find_raiser_bot_id(gs, players, my_seat)
        raiser_type = classify_opponent(raiser_id) if raiser_id else "unknown"
        raiser_conf = get_confidence(raiser_id) if raiser_id else 0.0
        raiser_ftb = get_fold_to_3bet(raiser_id) if raiser_id else 0.55
        raiser_vpip = get_vpip(raiser_id) if raiser_id else 0.35

        if tier >= 0.85:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3.0
            if n_active > 3:
                target = current_bet * 3.5
            return _make_raise(int(target), stack, bet_this_street, min_raise)

        if tier >= 0.54 and pos_label in ("BTN", "CO"):
            blocker_hands = {"A5s", "A4s", "A3s", "A2s", "KQo", "AJo"}
            bluff_freq = 0.25
            if raiser_conf > 0.3 and raiser_ftb > 0.55:
                bluff_freq = 0.40 * min(raiser_conf, 1.0)
            if hand in blocker_hands and random.random() < bluff_freq:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 3.0
                return _make_raise(int(target), stack, bet_this_street, min_raise)

        if tier >= 0.72 and pos_label in ("SB", "BB") and n_active > 3:
            if random.random() < 0.25:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 3.5
                return _make_raise(int(target), stack, bet_this_street, min_raise)

        if tier >= 0.54 and raiser_conf > 0.35 and raiser_vpip > 0.45:
            if pos_label in ("BTN", "CO", "SB") and random.random() < 0.30 * raiser_conf:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 3.0
                return _make_raise(int(target), stack, bet_this_street, min_raise)

        if tier >= 0.64:
            return {"action": "call"}
        if tier >= 0.54 and pos_label in ("BTN", "CO", "BB"):
            return {"action": "call"}

        if hand in ("77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 12:
                return {"action": "call"}

        if tier >= 0.42 and pos_label in ("BTN", "CO"):
            if cards[0][1] == cards[1][1] and owed < pot * 0.30:
                return {"action": "call"}

        if pos_label == "BB":
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if tier >= 0.42 and pot_odds < 0.30:
                return {"action": "call"}
            if tier >= 0.30 and pot_odds < 0.20:
                return {"action": "call"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if pos_label == "BB" and can_check:
        if tier >= 0.80:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = pot + BB * 2.5
            return _make_raise(int(target), stack, bet_this_street, min_raise)
        limper_count = sum(1 for e in action_log
                          if e.get("street") == "preflop" and e.get("action") == "call")
        if limper_count > 0 and tier >= 0.64:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = BB * (3 + limper_count)
            return _make_raise(int(target), stack, bet_this_street, min_raise)
        return {"action": "check"}

    threshold = position_open_threshold(pos_label)
    if adj_tier >= threshold:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        if pos_label == "SB":
            target = BB * 3
        elif pos_label in ("EP", "MP"):
            target = BB * 2.5
        else:
            target = BB * 2.2
        return _make_raise(int(target), stack, bet_this_street, min_raise)

    if pos_label == "SB" and tier >= 0.30 and can_check:
        if random.random() < 0.25:
            return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_hu(gs, hand, tier, pot, stack, owed, min_raise, bet_this_street,
                can_check, current_bet, pos_label, bb_count, cards,
                effective_stack, players, my_seat, pf_raises, action_log):
    global _pfr_this_hand, _was_aggressor_preflop

    villain_id = _find_villain_bot_id(players, my_seat)
    v_type = classify_opponent(villain_id) if villain_id else "unknown"
    v_ftb = get_fold_to_bet(villain_id) if villain_id else 0.40
    v_conf = get_confidence(villain_id) if villain_id else 0.0

    facing_raise = current_bet > BB

    if bb_count < 10:
        if tier >= 0.30:
            return {"action": "all_in"}
        if tier >= 0.18 and pos_label != "BB":
            return {"action": "all_in"}
        if pos_label == "BB" and tier >= 0.18 and owed <= stack * 0.5:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        if owed <= BB and tier >= 0.18:
            return {"action": "call"}
        return {"action": "fold"}

    if pf_raises >= 3:
        if tier >= 0.94:
            return {"action": "all_in"}
        if tier >= 0.85:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if pf_raises >= 2:
        if tier >= 0.90:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 2.5
            return _make_raise(int(target), stack, bet_this_street, min_raise)
        if tier >= 0.64:
            return {"action": "call"}
        if tier >= 0.42 and owed < pot * 0.30:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.80:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3
            return _make_raise(int(target), stack, bet_this_street, min_raise)
        bluff_freq = 0.18
        if v_conf > 0.3 and v_ftb > 0.50:
            bluff_freq = 0.30 * v_conf
        if tier >= 0.42 and random.random() < bluff_freq:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3
            return _make_raise(int(target), stack, bet_this_street, min_raise)
        if tier >= 0.30:
            return {"action": "call"}
        if tier >= 0.18 and owed < pot * 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if tier >= 0.18:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        target = BB * 2.5
        return _make_raise(int(target), stack, bet_this_street, min_raise)

    if pos_label in ("BTN", "SB"):
        open_freq = 0.50
        if v_conf > 0.3 and v_type == "nit":
            open_freq = 0.70
        if random.random() < open_freq:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            return _make_raise(int(BB * 2.2), stack, bet_this_street, min_raise)

    if can_check:
        return {"action": "check"}
    return {"action": "call"} if owed <= BB else {"action": "fold"}


def _short_stack_pf(hand, tier, adj_tier, stack, can_check, n_active,
                     facing_raise, owed, pot, bb_count, current_bet,
                     min_raise, bet_this_street):
    if bb_count < 5:
        if tier >= 0.42:
            return {"action": "all_in"}
        if tier >= 0.30 and n_active <= 3:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if bb_count < 8:
        if facing_raise:
            if tier >= 0.64:
                return {"action": "all_in"}
            if tier >= 0.54 and owed < stack * 0.4:
                return {"action": "all_in"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if adj_tier >= 0.42:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.64:
            return {"action": "all_in"}
        if tier >= 0.54 and owed < stack * 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    shove_thresh = 0.54 if n_active > 3 else 0.42
    if adj_tier >= shove_thresh:
        return {"action": "all_in"}
    if tier >= 0.80:
        target = BB * 2.5
        return _make_raise(int(target), stack, bet_this_street, min_raise)
    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _postflop(gs, cards, board, hand, tier, pot, stack, owed, min_raise,
              bet_this_street, can_check, current_bet, street, pos_label,
              n_active, n_opponents, spr, eff_spr, bb_count, effective_stack,
              players, my_seat, action_log):

    if n_opponents <= 2:
        if street == "river":
            samples = 4000
        elif street == "turn":
            samples = 3000
        else:
            samples = 2500
    else:
        if street == "river":
            samples = 3000
        elif street == "turn":
            samples = 2200
        else:
            samples = 1800

    equity = monte_carlo_equity(cards, board, n_opponents, samples)

    hand_class = classify_hand_strength(cards, board, equity)
    texture = board_texture_class(board)
    scary = board_scariness(board)

    fd = has_flush_draw(cards, board)
    nfd = has_nut_flush_draw(cards, board)
    oesd, gutshot = has_straight_draw(cards, board)
    combo_draw = fd and (oesd or gutshot)
    has_draw = fd or oesd or gutshot

    made_flush = has_made_flush(cards, board)
    made_straight = has_made_straight(cards, board)
    set_h = has_set(cards, board)
    two_pair = has_two_pair_plus(cards, board)
    overpair_h = has_overpair(cards, board)
    top_pair_h = has_top_pair(cards, board)
    second_pair_h = has_second_pair(cards, board)

    io_mult = implied_odds_mult(cards, board, street, stack, pot)
    eff_equity = min(equity * io_mult, 0.99)

    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0

    villain_id = _find_villain_bot_id(players, my_seat)
    v_type = classify_opponent(villain_id) if villain_id else "unknown"
    v_fold = get_fold_to_bet(villain_id) if villain_id else 0.40
    v_agg = get_aggression(villain_id) if villain_id else 0.35
    v_conf = get_confidence(villain_id) if villain_id else 0.0

    if can_check and _should_check_raise(equity, hand_class, pos_label, street,
                                          spr, n_opponents, v_agg, v_conf):
        return {"action": "check"}

    if spr < 1.5 and equity > 0.45:
        if owed > 0:
            return {"action": "all_in"}
        if equity > 0.55:
            return {"action": "all_in"}

    if hand_class == "monster":
        return _play_monster(equity, pot, stack, owed, min_raise, bet_this_street,
                             can_check, street, pos_label, spr, n_opponents,
                             v_fold, v_conf, v_type, texture)

    if hand_class == "very_strong":
        return _play_very_strong(equity, pot, stack, owed, min_raise, bet_this_street,
                                  can_check, street, pos_label, spr, n_opponents,
                                  v_fold, v_conf, v_type, texture, pot_odds)

    if hand_class == "strong":
        return _play_strong(equity, eff_equity, pot, stack, owed, min_raise,
                            bet_this_street, can_check, street, pos_label, spr,
                            n_opponents, pot_odds, has_draw, texture,
                            v_fold, v_conf, v_agg, v_type)

    if hand_class == "medium":
        return _play_medium(gs, equity, eff_equity, pot, stack, owed, min_raise,
                            bet_this_street, can_check, street, pos_label, spr,
                            n_opponents, pot_odds, has_draw, combo_draw, texture,
                            top_pair_h, count_overcards(cards, board),
                            v_fold, v_conf, v_agg, v_type, cards, board)

    if hand_class in ("drawing", "weak_draw") and street != "river":
        return _play_draw(equity, eff_equity, pot, stack, owed, min_raise,
                          bet_this_street, can_check, street, pos_label, spr,
                          n_opponents, pot_odds, fd, nfd, oesd, gutshot,
                          combo_draw, texture, v_fold, v_conf, v_agg, v_type,
                          io_mult)

    if hand_class == "marginal":
        return _play_marginal(equity, eff_equity, pot, stack, owed, min_raise,
                              bet_this_street, can_check, street, pos_label,
                              spr, n_opponents, pot_odds, v_fold, v_conf,
                              v_agg, v_type, cards, board, texture,
                              count_overcards(cards, board))

    return _play_air(equity, pot, stack, owed, min_raise, bet_this_street,
                     can_check, street, pos_label, spr, n_opponents, pot_odds,
                     count_overcards(cards, board), texture, v_fold, v_conf,
                     v_agg, v_type, cards, board, scary)


def _play_monster(equity, pot, stack, owed, min_raise, bet_this_street,
                  can_check, street, pos_label, spr, n_opponents,
                  v_fold, v_conf, v_type, texture):
    if spr < 2.5:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_bet(pot, 0.80, bet_this_street, stack, min_raise)

    if can_check and street == "flop" and pos_label in ("BTN", "CO"):
        if n_opponents == 1 and random.random() < 0.25:
            return {"action": "check"}

    if owed > 0:
        if spr < 5:
            return {"action": "all_in"}
        raise_to = int(owed * 3.0) + bet_this_street
        return _make_raise(raise_to, stack, bet_this_street, min_raise)

    size = _size_for_value(pot, equity, texture, street, spr, v_type)
    return _pot_bet(pot, size, bet_this_street, stack, min_raise)


def _play_very_strong(equity, pot, stack, owed, min_raise, bet_this_street,
                       can_check, street, pos_label, spr, n_opponents,
                       v_fold, v_conf, v_type, texture, pot_odds):
    if spr < 2.0:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_bet(pot, 0.75, bet_this_street, stack, min_raise)

    if owed > 0:
        if equity > pot_odds + 0.10:
            if random.random() < 0.50:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        return {"action": "call"}

    size = _size_for_value(pot, equity, texture, street, spr, v_type)
    return _pot_bet(pot, size, bet_this_street, stack, min_raise)


def _play_strong(equity, eff_equity, pot, stack, owed, min_raise,
                 bet_this_street, can_check, street, pos_label, spr,
                 n_opponents, pot_odds, has_draw, texture,
                 v_fold, v_conf, v_agg, v_type):
    if spr < 2.5 and equity > 0.65:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_bet(pot, 0.75, bet_this_street, stack, min_raise)

    if owed > 0:
        if eff_equity > pot_odds + 0.05:
            if equity > 0.70 and random.random() < 0.35:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if v_conf > 0.3 and v_agg > 0.50 and equity > pot_odds - 0.05:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if _was_aggressor_preflop and street == "flop":
        size = _size_for_value(pot, equity, texture, street, spr, v_type)
        return _pot_bet(pot, size, bet_this_street, stack, min_raise)

    size = _size_for_value(pot, equity, texture, street, spr, v_type)
    return _pot_bet(pot, size, bet_this_street, stack, min_raise)


def _play_medium(gs, equity, eff_equity, pot, stack, owed, min_raise,
                 bet_this_street, can_check, street, pos_label, spr,
                 n_opponents, pot_odds, has_draw, combo_draw, texture,
                 top_pair, overcards, v_fold, v_conf, v_agg, v_type,
                 cards, board):
    if owed > 0:
        if eff_equity > pot_odds + 0.02:
            if has_draw and street != "river":
                return {"action": "call"}
            return {"action": "call"}
        if v_conf > 0.35 and v_agg > 0.55 and equity > pot_odds - 0.06:
            return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if _was_aggressor_preflop and street == "flop":
        cbet_freq = 0.55
        if texture == "dry":
            cbet_freq = 0.70
        elif texture == "wet":
            cbet_freq = 0.35
        if n_opponents >= 3:
            cbet_freq *= 0.4
        if v_conf > 0.3 and v_fold > 0.50:
            cbet_freq += 0.15 * v_conf

        if equity > 0.48 or (overcards >= 1 and random.random() < cbet_freq):
            size = 0.33 if texture == "dry" else 0.50
            return _pot_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "turn":
        if _was_aggressor_preflop and equity > 0.53:
            barrel_freq = 0.50
            if v_conf > 0.3 and v_fold > 0.50:
                barrel_freq = 0.65 * v_conf + 0.35
            if random.random() < barrel_freq:
                return _pot_bet(pot, 0.55, bet_this_street, stack, min_raise)
        if pos_label in ("BTN", "CO") and equity > 0.50 and n_opponents == 1:
            if random.random() < 0.30:
                return _pot_bet(pot, 0.45, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "river":
        if equity > 0.58 and n_opponents == 1:
            if v_type == "fish" and v_conf > 0.3:
                return _pot_bet(pot, 0.55, bet_this_street, stack, min_raise)
            if random.random() < 0.30:
                return _pot_bet(pot, 0.45, bet_this_street, stack, min_raise)
        return {"action": "check"}

    return {"action": "check"}


def _play_draw(equity, eff_equity, pot, stack, owed, min_raise, bet_this_street,
               can_check, street, pos_label, spr, n_opponents, pot_odds,
               fd, nfd, oesd, gutshot, combo_draw, texture,
               v_fold, v_conf, v_agg, v_type, io_mult):

    if combo_draw:
        if can_check:
            sb_freq = 0.55
            if v_conf > 0.3 and v_fold > 0.45:
                sb_freq = 0.65
            if random.random() < sb_freq:
                return _pot_bet(pot, 0.60, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            if random.random() < 0.35 and spr > 3:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if owed < pot * 0.50:
            return {"action": "call"}
        return {"action": "fold"}

    if nfd:
        if can_check:
            sb_freq = 0.40
            if pos_label in ("BTN", "CO"):
                sb_freq = 0.50
            if v_conf > 0.3 and v_fold > 0.50:
                sb_freq += 0.15 * v_conf
            if random.random() < sb_freq:
                return _pot_bet(pot, 0.55, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.42:
            return {"action": "call"}
        return {"action": "fold"}

    if fd:
        if can_check:
            sb_freq = 0.30
            if pos_label in ("BTN", "CO"):
                sb_freq = 0.40
            if v_conf > 0.3 and v_fold > 0.50:
                sb_freq += 0.12 * v_conf
            if random.random() < sb_freq:
                return _pot_bet(pot, 0.50, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.38:
            return {"action": "call"}
        return {"action": "fold"}

    if oesd:
        if can_check:
            sb_freq = 0.30
            if v_conf > 0.3 and v_fold > 0.50:
                sb_freq += 0.12 * v_conf
            if random.random() < sb_freq:
                return _pot_bet(pot, 0.50, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.33:
            return {"action": "call"}
        return {"action": "fold"}

    if gutshot:
        if can_check:
            if n_opponents == 1 and random.random() < 0.18:
                return _pot_bet(pot, 0.45, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.18:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_marginal(equity, eff_equity, pot, stack, owed, min_raise,
                   bet_this_street, can_check, street, pos_label, spr,
                   n_opponents, pot_odds, v_fold, v_conf, v_agg, v_type,
                   cards, board, texture, overcards):
    if owed > 0:
        if eff_equity > pot_odds + 0.02:
            return {"action": "call"}
        if v_conf > 0.35 and v_agg > 0.55 and equity > pot_odds - 0.08:
            if random.random() < 0.40 * v_conf:
                return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if _was_aggressor_preflop and street == "flop" and n_opponents <= 2:
        cbet_freq = 0.40
        if texture == "dry":
            cbet_freq = 0.55
        if v_conf > 0.3 and v_fold > 0.50:
            cbet_freq += 0.15 * v_conf
        if overcards >= 1 and random.random() < cbet_freq:
            size = 0.33 if texture == "dry" else 0.45
            return _pot_bet(pot, size, bet_this_street, stack, min_raise)

    if can_check and pos_label in ("BTN", "CO") and n_opponents == 1:
        if street == "turn" and random.random() < 0.20:
            return _pot_bet(pot, 0.40, bet_this_street, stack, min_raise)

    return {"action": "check"} if can_check else {"action": "fold"}


def _play_air(equity, pot, stack, owed, min_raise, bet_this_street,
              can_check, street, pos_label, spr, n_opponents, pot_odds,
              overcards, texture, v_fold, v_conf, v_agg, v_type,
              cards, board, scary):

    if owed > 0:
        if equity > pot_odds and owed < pot * 0.12:
            return {"action": "call"}
        if (n_opponents == 1 and spr > 4 and street != "river"
                and v_conf > 0.35 and v_fold > 0.55):
            if random.random() < 0.06 * v_conf:
                raise_to = int(owed * 2.8) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if _was_aggressor_preflop and street == "flop":
        bluff_freq = 0.28
        if texture == "dry":
            bluff_freq = 0.42
        elif texture == "wet":
            bluff_freq = 0.12
        if n_opponents >= 3:
            bluff_freq *= 0.25
        if overcards >= 1:
            bluff_freq += 0.08
        if v_conf > 0.3 and v_fold > 0.50:
            bluff_freq += 0.15 * v_conf
        elif v_conf > 0.3 and v_fold < 0.30:
            bluff_freq *= 0.3

        if random.random() < bluff_freq:
            size = _size_for_bluff(pot, texture, street, v_fold, spr)
            return _pot_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if _was_aggressor_preflop and street == "turn" and n_opponents == 1:
        barrel_freq = 0.15
        if v_conf > 0.3 and v_fold > 0.50:
            barrel_freq = 0.28 * v_conf
        elif v_conf > 0.3 and v_fold < 0.30:
            barrel_freq = 0.05
        if len(board) >= 4:
            turn_card_rank = RANK_NUM.get(board[3][0], 0)
            if turn_card_rank >= 12:
                barrel_freq += 0.10
        if random.random() < barrel_freq:
            size = _size_for_bluff(pot, texture, street, v_fold, spr)
            return _pot_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "river" and n_opponents == 1:
        bluff_freq = 0.08
        if v_conf > 0.35 and v_fold > 0.55:
            bluff_freq = 0.20 * v_conf
        elif v_conf > 0.3 and v_fold < 0.30:
            bluff_freq = 0.02
        if _has_blockers(cards, board):
            bluff_freq += 0.06
        if scary > 0.6:
            bluff_freq *= 0.5
        if random.random() < bluff_freq:
            size = _size_for_bluff(pot, texture, street, v_fold, spr)
            return _pot_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if pos_label in ("BTN", "CO") and n_opponents == 1 and street in ("turn", "river"):
        probe_freq = 0.10
        if v_conf > 0.3 and v_fold > 0.50:
            probe_freq = 0.18 * v_conf
        if random.random() < probe_freq:
            return _pot_bet(pot, 0.40, bet_this_street, stack, min_raise)

    return {"action": "check"}
