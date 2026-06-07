"""
gen_upper_06 — Elite 6-max NLHE poker bot.
Monte Carlo equity (eval7), position-aware ranges, opponent modeling,
board texture analysis, draw detection, implied odds, mixed strategies,
stack-depth awareness, and exploitative adjustments.
"""
import random
import eval7
from collections import defaultdict

BOT_NAME = "Upper06"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
RANK_NUM = {r: 14 - i for i, r in enumerate(RANK_ORDER)}
BB = 100
SB = 50
STARTING_STACK = 10000


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA", "KK", "QQ", "AKs"]),
        (0.90, ["JJ", "AKo", "AQs", "KQs"]),
        (0.78, ["TT", "AJs", "AQo", "KJs", "KTs", "QJs"]),
        (0.66, ["99", "88", "ATs", "A5s", "A4s", "QTs", "JTs", "T9s", "98s"]),
        (0.54, ["77", "66", "A9s", "A8s", "A7s", "A6s", "A3s", "A2s",
                 "KQo", "KJo", "K9s", "Q9s", "J9s", "87s", "76s", "65s"]),
        (0.42, ["55", "44", "33", "22", "AJo", "ATo", "KTo", "K8s", "K7s",
                 "K6s", "K5s", "QJo", "QTo", "JTo", "T8s", "97s", "86s",
                 "75s", "64s", "54s"]),
        (0.30, ["A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
                 "K9o", "K4s", "K3s", "K2s", "Q8s", "J8s", "T7s", "96s",
                 "85s", "74s", "53s", "43s"]),
        (0.15, ["K8o", "K7o", "K6o", "K5o", "Q9o", "Q7s", "Q6s", "J7s",
                 "T6s", "95s", "84s", "73s", "63s", "52s", "42s", "32s"]),
    ]
    for score, hands in tiers:
        for h in hands:
            HAND_TIERS[h] = score

_init_tiers()


def canonical_hand(cards):
    """Convert two hole cards to canonical form like 'AKs' or 'TT'."""
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position_label(seat, players):
    """Return position label: 'EP', 'MP', 'CO', 'BTN', 'SB', 'BB'."""
    active_seats = sorted([p["seat"] for p in players
                           if p["state"] != "busted" and p["stack"] > 0])
    n = len(active_seats)
    if n <= 1:
        return "BTN"
    if seat not in active_seats:
        return "MP"
    idx = active_seats.index(seat)
    if n == 2:
        return "BTN" if idx == 0 else "BB"
    if n == 3:
        return ["BTN", "SB", "BB"][idx]
    if n == 4:
        return ["CO", "BTN", "SB", "BB"][idx]
    if n == 5:
        return ["EP", "CO", "BTN", "SB", "BB"][idx]
    return ["EP", "MP", "CO", "BTN", "SB", "BB"][idx % 6]


def position_multiplier(pos_label):
    """Return multiplier for opening range width based on position."""
    return {
        "EP": -0.12, "MP": -0.04, "CO": 0.06, "BTN": 0.14,
        "SB": 0.04, "BB": 0.08
    }.get(pos_label, 0.0)


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
    """Estimate equity via Monte Carlo simulation with eval7."""
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
    except Exception:
        return 0.5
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
            opp_hand = [live[idx], live[idx + 1]]
            opp_score = eval7.evaluate(opp_hand + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 1.0
    return (wins + ties * 0.5) / n_samples


def _rank_counts(board):
    ranks = [c[0] for c in board]
    counts = defaultdict(int)
    for r in ranks:
        counts[r] += 1
    return counts


def _suit_counts(board):
    suits = [c[1] for c in board]
    counts = defaultdict(int)
    for s in suits:
        counts[s] += 1
    return counts


def board_is_paired(board):
    rc = _rank_counts(board)
    return any(v >= 2 for v in rc.values())


def board_has_trips(board):
    rc = _rank_counts(board)
    return any(v >= 3 for v in rc.values())


def board_is_monotone(board):
    if len(board) < 3:
        return False
    sc = _suit_counts(board)
    return max(sc.values()) >= 3


def board_is_two_tone(board):
    if len(board) < 3:
        return False
    sc = _suit_counts(board)
    return max(sc.values()) == 2


def board_is_rainbow(board):
    if len(board) < 3:
        return False
    sc = _suit_counts(board)
    return max(sc.values()) == 1


def board_high_card_rank(board):
    """Return the rank value (A=14) of the highest board card."""
    if not board:
        return 0
    return max(RANK_NUM[c[0]] for c in board)


def board_connectedness(board):
    """Return 0-1 score of how connected the board is."""
    if len(board) < 2:
        return 0.0
    nums = sorted([RANK_NUM[c[0]] for c in board])
    gaps = 0
    for i in range(len(nums) - 1):
        gap = nums[i + 1] - nums[i]
        if gap <= 2:
            gaps += 1
    return gaps / (len(nums) - 1)


def board_texture_class(board):
    """Classify board texture: 'dry', 'semi_wet', 'wet'."""
    if len(board) < 3:
        return "dry"
    conn = board_connectedness(board)
    mono = board_is_monotone(board)
    two_tone = board_is_two_tone(board)
    paired = board_is_paired(board)

    wetness = 0
    if mono:
        wetness += 3
    elif two_tone:
        wetness += 1
    if conn > 0.6:
        wetness += 2
    elif conn > 0.3:
        wetness += 1
    if paired:
        wetness -= 1

    if wetness >= 3:
        return "wet"
    elif wetness >= 1:
        return "semi_wet"
    return "dry"


def has_flush_draw(my_cards, board):
    """Check if we have a flush draw (4 to a flush, not already made)."""
    if len(board) >= 5:
        return False
    for suit in "shdc":
        my_count = sum(1 for c in my_cards if c[1] == suit)
        board_count = sum(1 for c in board if c[1] == suit)
        total = my_count + board_count
        if total == 4 and my_count >= 1:
            return True
    return False


def has_made_flush(my_cards, board):
    for suit in "shdc":
        my_count = sum(1 for c in my_cards if c[1] == suit)
        board_count = sum(1 for c in board if c[1] == suit)
        if my_count + board_count >= 5 and my_count >= 1:
            return True
    return False


def has_nut_flush_draw(my_cards, board):
    """Check if we have the nut flush draw (Ace of the flush suit)."""
    if not has_flush_draw(my_cards, board):
        return False
    for suit in "shdc":
        my_suit_cards = [c for c in my_cards if c[1] == suit]
        board_suit_cards = [c for c in board if c[1] == suit]
        if len(my_suit_cards) + len(board_suit_cards) == 4 and len(my_suit_cards) >= 1:
            if any(c[0] == "A" for c in my_suit_cards):
                return True
    return False


def _get_rank_set(my_cards, board):
    nums = set()
    for c in my_cards + board:
        nums.add(RANK_NUM[c[0]])
    if 14 in nums:
        nums.add(1)
    return nums


def has_straight_draw(my_cards, board):
    """Check for open-ended straight draw or gutshot."""
    if len(board) >= 5:
        return False, False
    all_nums = _get_rank_set(my_cards, board)
    my_nums = set(RANK_NUM[c[0]] for c in my_cards)
    if 14 in my_nums:
        my_nums.add(1)

    oesd = False
    gutshot = False
    for start in range(1, 11):
        window = set(range(start, start + 5))
        overlap = all_nums & window
        if len(overlap) == 4 and (my_nums & window):
            missing = window - overlap
            missing_val = missing.pop()
            if missing_val == start or missing_val == start + 4:
                oesd = True
            else:
                gutshot = True
    return oesd, gutshot


def has_made_straight(my_cards, board):
    all_nums = _get_rank_set(my_cards, board)
    my_nums = set(RANK_NUM[c[0]] for c in my_cards)
    if 14 in my_nums:
        my_nums.add(1)
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if window <= all_nums and (my_nums & window):
            return True
    return False


def count_overcards(my_cards, board):
    """Count how many of our hole cards are higher than all board cards."""
    if not board:
        return 2
    board_max = board_high_card_rank(board)
    return sum(1 for c in my_cards if RANK_NUM[c[0]] > board_max)


def has_top_pair(my_cards, board):
    if not board:
        return False
    top_rank = max(RANK_NUM[c[0]] for c in board)
    return any(RANK_NUM[c[0]] == top_rank for c in my_cards)


def has_overpair(my_cards, board):
    if not board:
        return False
    r1, r2 = my_cards[0][0], my_cards[1][0]
    if r1 != r2:
        return False
    pair_val = RANK_NUM[r1]
    return pair_val > board_high_card_rank(board)


def has_two_pair_plus(my_cards, board):
    """Check if we have two pair or better using board."""
    if not board:
        return False
    my_ranks = [c[0] for c in my_cards]
    board_ranks = [c[0] for c in board]
    paired_with_board = sum(1 for r in my_ranks if r in board_ranks)
    if paired_with_board >= 2:
        return True
    if my_ranks[0] == my_ranks[1] and any(board_ranks.count(r) >= 2 for r in board_ranks):
        return True
    return False


def has_set(my_cards, board):
    if not board:
        return False
    r1, r2 = my_cards[0][0], my_cards[1][0]
    if r1 != r2:
        return False
    return any(c[0] == r1 for c in board)


_opponent_stats = {}
_hand_actions_seen = {}
_last_hand_id = None
_pfr_this_hand = False
_was_aggressor_preflop = False
_hands_played = 0


def _get_or_create_stats(bot_id):
    if bot_id not in _opponent_stats:
        _opponent_stats[bot_id] = {
            "hands_seen": 0,
            "vpip": 0,
            "pfr": 0,
            "three_bet": 0, "three_bet_opp": 0,
            "fold_to_3bet": 0, "fold_to_3bet_opp": 0,
            "cbet": 0, "cbet_opp": 0,
            "fold_to_cbet": 0, "fold_to_cbet_opp": 0,
            "postflop_raises": 0, "postflop_bets": 0,
            "postflop_calls": 0, "postflop_folds": 0,
            "total_actions": 0,
            "fold_to_bet": 0, "fold_to_bet_opp": 0,
            "went_to_showdown": 0,
            "aggression_actions": 0, "passive_actions": 0,
        }
    return _opponent_stats[bot_id]


def _process_action_log(game_state):
    """Incrementally process action log to update opponent stats."""
    hand_id = game_state.get("hand_id", "")
    my_seat = game_state["seat_to_act"]
    my_bot_id = None
    seat_to_bot = {}
    for p in game_state["players"]:
        seat_to_bot[p["seat"]] = p.get("bot_id", "")
        if p["seat"] == my_seat:
            my_bot_id = p.get("bot_id", "")

    if hand_id not in _hand_actions_seen:
        _hand_actions_seen[hand_id] = set()
    seen = _hand_actions_seen[hand_id]

    action_log = game_state.get("action_log", [])
    for i, entry in enumerate(action_log):
        if i in seen:
            continue
        seen.add(i)

        seat = entry.get("seat")
        action = entry.get("action", "")
        street = entry.get("street", "preflop")
        bot_id = seat_to_bot.get(seat, "")

        if not bot_id or bot_id == my_bot_id:
            continue

        stats = _get_or_create_stats(bot_id)
        stats["total_actions"] += 1

        if street == "preflop":
            if action in ("raise", "all_in"):
                stats["pfr"] += 1
                stats["vpip"] += 1
                stats["aggression_actions"] += 1
            elif action == "call":
                stats["vpip"] += 1
                stats["passive_actions"] += 1
            elif action == "fold":
                stats["passive_actions"] += 1
        else:
            if action in ("raise", "all_in"):
                stats["postflop_raises"] += 1
                stats["aggression_actions"] += 1
            elif action == "bet" or (action == "raise"):
                stats["postflop_bets"] += 1
                stats["aggression_actions"] += 1
            elif action == "call":
                stats["postflop_calls"] += 1
                stats["passive_actions"] += 1
            elif action == "fold":
                stats["postflop_folds"] += 1
                stats["passive_actions"] += 1
                stats["fold_to_bet"] += 1

            if action in ("call", "fold", "raise", "all_in"):
                stats["fold_to_bet_opp"] += 1


def get_opponent_vpip(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["total_actions"] < 5:
        return 0.35
    return s["vpip"] / max(s["total_actions"] * 0.3, 1)


def get_opponent_aggression(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["total_actions"] < 8:
        return 0.35
    total = s["aggression_actions"] + s["passive_actions"]
    if total == 0:
        return 0.35
    return s["aggression_actions"] / total


def get_opponent_fold_to_bet(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["fold_to_bet_opp"] < 5:
        return 0.40
    return s["fold_to_bet"] / max(s["fold_to_bet_opp"], 1)


def get_table_avg_aggression(game_state):
    """Average aggression across active opponents."""
    my_seat = game_state["seat_to_act"]
    total_agg = 0.0
    count = 0
    for p in game_state["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        bid = p.get("bot_id", "")
        if bid:
            total_agg += get_opponent_aggression(bid)
            count += 1
    if count == 0:
        return 0.35
    return total_agg / count


def get_confidence(bot_id):
    """Return 0-1 confidence in our reads based on sample size."""
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.0
    n = s["total_actions"]
    if n >= 100:
        return 1.0
    if n >= 50:
        return 0.8
    if n >= 25:
        return 0.6
    if n >= 10:
        return 0.35
    return 0.15


def _make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def _pot_sized_bet(pot, fraction, bet_this_street, stack, min_raise):
    """Return a raise action for fraction of pot."""
    target = int(pot * fraction) + bet_this_street
    return _make_raise(target, stack, bet_this_street, min_raise)


def mixed_action(actions_with_probs):
    """Select action based on probability weights.
    actions_with_probs: list of (action_dict, probability)
    """
    r = random.random()
    cumulative = 0.0
    for action, prob in actions_with_probs:
        cumulative += prob
        if r < cumulative:
            return action
    return actions_with_probs[-1][0]


def implied_odds_multiplier(my_cards, board, street, stack, pot):
    """Return multiplier > 1 for good implied odds, < 1 for reverse implied odds."""
    mult = 1.0

    if street == "river":
        return 1.0

    has_fd = has_flush_draw(my_cards, board)
    oesd, gutshot = has_straight_draw(my_cards, board)

    spr = stack / max(pot, 1)

    if has_fd:
        if has_nut_flush_draw(my_cards, board):
            mult += 0.15 * min(spr / 3, 1.0)
        else:
            mult += 0.08 * min(spr / 3, 1.0)
            if board_is_monotone(board):
                mult -= 0.10

    if oesd:
        mult += 0.10 * min(spr / 3, 1.0)
    elif gutshot:
        mult += 0.04 * min(spr / 3, 1.0)

    if has_set(my_cards, board):
        mult += 0.12 * min(spr / 4, 1.0)

    if has_top_pair(my_cards, board) and not has_two_pair_plus(my_cards, board):
        kicker_val = min(RANK_NUM[c[0]] for c in my_cards)
        if kicker_val <= 8:
            mult -= 0.06

    if has_overpair(my_cards, board) and board_texture_class(board) == "wet":
        mult -= 0.04

    return max(mult, 0.5)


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

    players = game_state["players"]
    my_seat = game_state["seat_to_act"]
    n_active = sum(1 for p in players if not p["is_folded"] and p["state"] != "busted")
    n_opponents = max(1, n_active - 1)
    pos_label = get_position_label(my_seat, players)
    pos_adj = position_multiplier(pos_label)

    spr = stack / max(pot, 1)
    effective_stack = min(stack, max((p["stack"] for p in players
                                      if not p["is_folded"] and p["seat"] != my_seat), default=stack))
    eff_spr = effective_stack / max(pot, 1)

    bb_count = stack / BB

    if hand_id != _last_hand_id:
        _last_hand_id = hand_id
        _pfr_this_hand = False
        _was_aggressor_preflop = False
        _hands_played += 1

    _process_action_log(game_state)

    if _hands_played % 50 == 0 and len(_hand_actions_seen) > 100:
        keys = sorted(_hand_actions_seen.keys())
        for k in keys[:-50]:
            del _hand_actions_seen[k]


    if street == "preflop":
        return _preflop_decision(game_state, hand, tier, pot, stack, owed,
                                 min_raise, bet_this_street, can_check,
                                 current_bet, pos_label, pos_adj,
                                 n_active, n_opponents, bb_count, cards,
                                 effective_stack, players, my_seat)


    return _postflop_decision(game_state, cards, board, hand, tier, pot, stack,
                              owed, min_raise, bet_this_street, can_check,
                              current_bet, street, pos_label, n_active,
                              n_opponents, spr, eff_spr, bb_count,
                              effective_stack, players, my_seat)


def _preflop_decision(gs, hand, tier, pot, stack, owed, min_raise,
                      bet_this_street, can_check, current_bet, pos_label,
                      pos_adj, n_active, n_opponents, bb_count, cards,
                      effective_stack, players, my_seat):
    global _pfr_this_hand, _was_aggressor_preflop

    adj_tier = tier + pos_adj
    facing_raise = current_bet > BB
    facing_3bet = current_bet > BB * 3
    facing_4bet = current_bet > BB * 8
    facing_5bet = current_bet > BB * 20

    if n_active <= 2:
        return _preflop_heads_up(gs, hand, tier, pot, stack, owed, min_raise,
                                  bet_this_street, can_check, current_bet,
                                  pos_label, bb_count, cards, effective_stack,
                                  players, my_seat)

    if bb_count < 12:
        return _short_stack_preflop(tier, adj_tier, stack, can_check,
                                     n_active, facing_raise, owed, pot)

    if facing_5bet:
        if tier >= 1.0:
            return {"action": "all_in"}
        return {"action": "fold"}

    if facing_4bet:
        if tier >= 1.0:
            return {"action": "all_in"}
        if tier >= 0.90:
            return {"action": "call"}
        if tier >= 0.78 and owed < stack * 0.25:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 1.0:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 2.5
            return _make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.78:
            return {"action": "call"}
        if tier >= 0.66 and pos_label in ("BTN", "CO"):
            if owed < pot * 0.35:
                return {"action": "call"}
        if hand in ("99", "88", "77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 10:
                return {"action": "call"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.90:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3.0
            if n_active > 3:
                target = current_bet * 3.5
            return _make_raise(target, stack, bet_this_street, min_raise)

        if tier >= 0.54 and pos_label in ("BTN", "CO"):
            if hand in ("A5s", "A4s", "A3s", "A2s") and random.random() < 0.35:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 3.0
                return _make_raise(target, stack, bet_this_street, min_raise)

        if tier >= 0.42 and pos_label in ("BTN", "CO", "SB"):
            raiser_bot_id = _find_raiser_bot_id(gs, players, my_seat)
            if raiser_bot_id:
                conf = get_confidence(raiser_bot_id)
                ftb = get_opponent_fold_to_bet(raiser_bot_id)
                if conf > 0.4 and ftb > 0.55:
                    if random.random() < 0.25 * conf:
                        _pfr_this_hand = True
                        _was_aggressor_preflop = True
                        target = current_bet * 3.0
                        return _make_raise(target, stack, bet_this_street, min_raise)

        if tier >= 0.66:
            return {"action": "call"}
        if tier >= 0.54 and pos_label in ("BTN", "CO", "BB"):
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.25:
                return {"action": "call"}
            return {"action": "call"}

        if hand in ("77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 12:
                return {"action": "call"}

        if tier >= 0.42 and pos_label in ("BTN", "CO"):
            if cards[0][1] == cards[1][1]:
                if owed < pot * 0.3:
                    return {"action": "call"}

        if pos_label == "BB" and tier >= 0.42:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.30:
                return {"action": "call"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    open_threshold = {
        "EP": 0.66, "MP": 0.54, "CO": 0.42, "BTN": 0.30,
        "SB": 0.42, "BB": 0.0
    }.get(pos_label, 0.54)

    if pos_label == "BB" and can_check:
        if tier >= 0.78:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = pot + BB * 2.5
            return _make_raise(target, stack, bet_this_street, min_raise)
        return {"action": "check"}

    if adj_tier >= open_threshold:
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
        if random.random() < 0.3:
            return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_heads_up(gs, hand, tier, pot, stack, owed, min_raise,
                       bet_this_street, can_check, current_bet, pos_label,
                       bb_count, cards, effective_stack, players, my_seat):
    """Heads-up preflop strategy with much wider ranges."""
    global _pfr_this_hand, _was_aggressor_preflop

    facing_raise = current_bet > BB
    facing_3bet = current_bet > BB * 3

    if bb_count < 10:
        if tier >= 0.30:
            return {"action": "all_in"}
        if tier >= 0.15 and pos_label != "BB":
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        if owed <= BB and tier >= 0.15:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            return {"action": "all_in"}
        if tier >= 0.66:
            return {"action": "call"}
        if tier >= 0.42 and owed < pot * 0.3:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.78:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3
            return _make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.42 and random.random() < 0.20:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3
            return _make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.30:
            return {"action": "call"}
        if tier >= 0.15 and owed < pot * 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if tier >= 0.15:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        target = BB * 2.5
        return _make_raise(int(target), stack, bet_this_street, min_raise)

    if pos_label in ("BTN", "SB") and random.random() < 0.4:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        target = BB * 2.2
        return _make_raise(int(target), stack, bet_this_street, min_raise)

    if can_check:
        return {"action": "check"}
    return {"action": "call"} if owed <= BB else {"action": "fold"}


def _short_stack_preflop(tier, adj_tier, stack, can_check, n_active,
                          facing_raise, owed, pot):
    """Push/fold strategy for short stacks."""
    bb_count = stack / BB

    if bb_count < 5:
        if tier >= 0.42:
            return {"action": "all_in"}
        if tier >= 0.30 and n_active <= 3:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.66:
            return {"action": "all_in"}
        if tier >= 0.54 and owed < stack * 0.5:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    shove_threshold = 0.54 if n_active > 3 else 0.42
    if adj_tier >= shove_threshold:
        return {"action": "all_in"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _postflop_decision(gs, cards, board, hand, tier, pot, stack, owed,
                        min_raise, bet_this_street, can_check, current_bet,
                        street, pos_label, n_active, n_opponents, spr,
                        eff_spr, bb_count, effective_stack, players, my_seat):

    if street == "flop":
        samples = 2000 if n_opponents <= 2 else 1500
    elif street == "turn":
        samples = 2500 if n_opponents <= 2 else 1800
    else:
        samples = 3000 if n_opponents <= 2 else 2200

    equity = monte_carlo_equity(cards, board, n_opponents, samples)

    flush_draw = has_flush_draw(cards, board)
    nut_fd = has_nut_flush_draw(cards, board)
    oesd, gutshot = has_straight_draw(cards, board)
    made_flush = has_made_flush(cards, board)
    made_straight = has_made_straight(cards, board)
    has_draw = flush_draw or oesd or gutshot
    combo_draw = flush_draw and (oesd or gutshot)
    top_pair = has_top_pair(cards, board)
    overpair = has_overpair(cards, board)
    two_pair_plus = has_two_pair_plus(cards, board)
    set_hand = has_set(cards, board)
    overcards_count = count_overcards(cards, board)

    texture = board_texture_class(board)
    paired = board_is_paired(board)
    monotone = board_is_monotone(board)
    high_card = board_high_card_rank(board)

    io_mult = implied_odds_multiplier(cards, board, street, stack, pot)
    effective_equity = min(equity * io_mult, 0.99)

    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0

    table_agg = get_table_avg_aggression(gs)

    villain_bot_id = None
    villain_fold_rate = 0.40
    villain_agg = 0.35
    villain_conf = 0.0
    if n_opponents == 1:
        for p in players:
            if p["seat"] != my_seat and not p["is_folded"]:
                villain_bot_id = p.get("bot_id", "")
                break
        if villain_bot_id:
            villain_fold_rate = get_opponent_fold_to_bet(villain_bot_id)
            villain_agg = get_opponent_aggression(villain_bot_id)
            villain_conf = get_confidence(villain_bot_id)


    if equity >= 0.85:
        return _play_monster(gs, equity, pot, stack, owed, min_raise,
                             bet_this_street, can_check, street, pos_label,
                             spr, n_opponents, villain_fold_rate, villain_conf)

    if equity >= 0.65:
        return _play_strong(gs, equity, effective_equity, pot, stack, owed,
                            min_raise, bet_this_street, can_check, street,
                            pos_label, spr, n_opponents, pot_odds,
                            has_draw, texture, villain_fold_rate, villain_conf,
                            villain_agg, set_hand, two_pair_plus, overpair)

    if equity >= 0.45:
        return _play_medium(gs, equity, effective_equity, pot, stack, owed,
                            min_raise, bet_this_street, can_check, street,
                            pos_label, spr, n_opponents, pot_odds,
                            has_draw, combo_draw, texture, top_pair,
                            overcards_count, villain_fold_rate, villain_conf,
                            villain_agg, cards, board)

    if has_draw and street != "river":
        return _play_draw(gs, equity, effective_equity, pot, stack, owed,
                          min_raise, bet_this_street, can_check, street,
                          pos_label, spr, n_opponents, pot_odds,
                          flush_draw, nut_fd, oesd, gutshot, combo_draw,
                          texture, villain_fold_rate, villain_conf, io_mult)

    return _play_weak(gs, equity, effective_equity, pot, stack, owed,
                      min_raise, bet_this_street, can_check, street,
                      pos_label, spr, n_opponents, pot_odds,
                      overcards_count, texture, villain_fold_rate,
                      villain_conf, table_agg, cards, board)


def _play_monster(gs, equity, pot, stack, owed, min_raise, bet_this_street,
                  can_check, street, pos_label, spr, n_opponents,
                  villain_fold_rate, villain_conf):
    """Play with very strong hands (equity >= 0.85)."""

    if spr < 2.0:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_sized_bet(pot, 0.75, bet_this_street, stack, min_raise)

    if can_check and street != "river" and pos_label in ("BTN", "CO"):
        if n_opponents == 1 and random.random() < 0.20:
            return {"action": "check"}

    if owed > 0:
        if equity >= 0.92 and spr < 5:
            return {"action": "all_in"}
        raise_to = int(owed * 2.8) + bet_this_street
        return _make_raise(raise_to, stack, bet_this_street, min_raise)

    if street == "river":
        size = 0.80
    elif street == "turn":
        size = 0.70
    else:
        size = 0.65

    return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)


def _play_strong(gs, equity, eff_equity, pot, stack, owed, min_raise,
                 bet_this_street, can_check, street, pos_label, spr,
                 n_opponents, pot_odds, has_draw, texture,
                 villain_fold_rate, villain_conf, villain_agg,
                 set_hand, two_pair_plus, overpair):
    """Play strong hands (equity 0.65-0.85)."""

    if spr < 2.5 and equity > 0.72:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_sized_bet(pot, 0.75, bet_this_street, stack, min_raise)

    if owed > 0:
        if equity > pot_odds + 0.08:
            if equity > 0.75 and (set_hand or two_pair_plus or overpair):
                if random.random() < 0.45:
                    raise_to = int(owed * 2.5) + bet_this_street
                    return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if equity > pot_odds:
            return {"action": "call"}
        if has_draw and eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if _pfr_this_hand and street == "flop":
        if texture == "dry":
            size = 0.33
        elif texture == "wet":
            size = 0.65
        else:
            size = 0.50
        return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)

    if street == "river":
        if villain_conf > 0.4 and villain_fold_rate < 0.35:
            size = 0.80
        else:
            size = 0.65
    elif street == "turn":
        size = 0.60
    else:
        size = 0.55

    return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)


def _play_medium(gs, equity, eff_equity, pot, stack, owed, min_raise,
                 bet_this_street, can_check, street, pos_label, spr,
                 n_opponents, pot_odds, has_draw, combo_draw, texture,
                 top_pair, overcards_count, villain_fold_rate, villain_conf,
                 villain_agg, cards, board):
    """Play medium-strength hands (equity 0.45-0.65)."""

    if owed > 0:
        if eff_equity > pot_odds + 0.02:
            if has_draw and street != "river":
                return {"action": "call"}
            return {"action": "call"}
        if villain_conf > 0.4 and villain_agg > 0.55:
            if equity > pot_odds - 0.05:
                return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if _pfr_this_hand and street == "flop":
        cbet_freq = 0.55
        if texture == "dry":
            cbet_freq = 0.70
        elif texture == "wet":
            cbet_freq = 0.35
        if n_opponents >= 3:
            cbet_freq *= 0.5

        if equity > 0.50 or (overcards_count >= 1 and random.random() < cbet_freq):
            size = 0.33 if texture == "dry" else 0.50
            return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "turn":
        if _was_aggressor_preflop and equity > 0.55:
            if random.random() < 0.55:
                return _pot_sized_bet(pot, 0.55, bet_this_street, stack, min_raise)
        if pos_label in ("BTN", "CO") and equity > 0.52 and n_opponents == 1:
            if random.random() < 0.35:
                return _pot_sized_bet(pot, 0.45, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "river":
        if equity > 0.60 and n_opponents == 1:
            if villain_conf > 0.4 and villain_fold_rate < 0.35:
                return _pot_sized_bet(pot, 0.55, bet_this_street, stack, min_raise)
            if random.random() < 0.30:
                return _pot_sized_bet(pot, 0.45, bet_this_street, stack, min_raise)
        return {"action": "check"}

    return {"action": "check"}


def _play_draw(gs, equity, eff_equity, pot, stack, owed, min_raise,
               bet_this_street, can_check, street, pos_label, spr,
               n_opponents, pot_odds, flush_draw, nut_fd, oesd, gutshot,
               combo_draw, texture, villain_fold_rate, villain_conf, io_mult):
    """Play drawing hands."""

    if combo_draw:
        if can_check:
            if random.random() < 0.55:
                return _pot_sized_bet(pot, 0.60, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            if random.random() < 0.30 and spr > 3:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if owed < pot * 0.5:
            return {"action": "call"}
        return {"action": "fold"}

    if nut_fd:
        if can_check:
            if random.random() < 0.45:
                return _pot_sized_bet(pot, 0.55, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.45:
            return {"action": "call"}
        return {"action": "fold"}

    if flush_draw:
        if can_check:
            sb_freq = 0.35
            if pos_label in ("BTN", "CO"):
                sb_freq = 0.45
            if villain_conf > 0.4 and villain_fold_rate > 0.50:
                sb_freq += 0.15
            if random.random() < sb_freq:
                return _pot_sized_bet(pot, 0.50, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.40:
            return {"action": "call"}
        return {"action": "fold"}

    if oesd:
        if can_check:
            if random.random() < 0.35:
                return _pot_sized_bet(pot, 0.50, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.35:
            return {"action": "call"}
        return {"action": "fold"}

    if gutshot:
        if can_check:
            if random.random() < 0.20 and n_opponents == 1:
                return _pot_sized_bet(pot, 0.45, bet_this_street, stack, min_raise)
            return {"action": "check"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if owed < pot * 0.20:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_weak(gs, equity, eff_equity, pot, stack, owed, min_raise,
               bet_this_street, can_check, street, pos_label, spr,
               n_opponents, pot_odds, overcards_count, texture,
               villain_fold_rate, villain_conf, table_agg, cards, board):
    """Play weak / air hands."""

    if owed > 0:
        if equity > pot_odds and owed < pot * 0.15:
            return {"action": "call"}
        if (n_opponents == 1 and spr > 4 and street != "river"
                and villain_conf > 0.4 and villain_fold_rate > 0.55):
            if random.random() < 0.08:
                raise_to = int(owed * 2.8) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if _pfr_this_hand and street == "flop":
        bluff_freq = 0.30
        if texture == "dry":
            bluff_freq = 0.45
        elif texture == "wet":
            bluff_freq = 0.15
        if n_opponents >= 3:
            bluff_freq *= 0.3
        if overcards_count >= 1:
            bluff_freq += 0.10

        if villain_conf > 0.4 and villain_fold_rate > 0.50:
            bluff_freq += 0.15

        if random.random() < bluff_freq:
            size = 0.33 if texture == "dry" else 0.50
            return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if _was_aggressor_preflop and street == "turn" and n_opponents == 1:
        barrel_freq = 0.18
        if villain_conf > 0.4 and villain_fold_rate > 0.50:
            barrel_freq = 0.30
        if random.random() < barrel_freq:
            return _pot_sized_bet(pot, 0.55, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if street == "river" and n_opponents == 1:
        bluff_freq = 0.10
        if villain_conf > 0.5 and villain_fold_rate > 0.55:
            bluff_freq = 0.22
        if _has_blockers(cards, board):
            bluff_freq += 0.08
        if random.random() < bluff_freq:
            size = 0.75
            return _pot_sized_bet(pot, size, bet_this_street, stack, min_raise)
        return {"action": "check"}

    if pos_label in ("BTN", "CO") and n_opponents == 1 and street in ("turn", "river"):
        if villain_conf > 0.3 and villain_fold_rate > 0.45:
            if random.random() < 0.15:
                return _pot_sized_bet(pot, 0.40, bet_this_street, stack, min_raise)

    return {"action": "check"}


def _has_blockers(my_cards, board):
    """Check if we hold cards that block opponent strong hands."""
    if not board:
        return False
    board_ranks = [c[0] for c in board]
    my_ranks = [c[0] for c in my_cards]
    if "A" in board_ranks and "A" in my_ranks:
        return True
    sc = _suit_counts(board)
    for suit, count in sc.items():
        if count >= 3:
            for c in my_cards:
                if c[1] == suit and c[0] in "AK":
                    return True
    return False


def _find_raiser_bot_id(gs, players, my_seat):
    """Find the bot_id of the last preflop raiser."""
    seat_to_bot = {p["seat"]: p.get("bot_id", "") for p in players}
    for entry in reversed(gs.get("action_log", [])):
        if entry.get("street", "preflop") != "preflop":
            continue
        if entry.get("action") in ("raise", "all_in"):
            seat = entry.get("seat")
            if seat != my_seat:
                return seat_to_bot.get(seat, "")
    return None
