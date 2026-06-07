"""
gen_upper_07 — Championship-level 6-max NLHE poker bot.
Monte Carlo equity (eval7, 3000+ samples), GTO-style preflop ranges with
position-dependent opens/3bets/4bets, deep opponent modeling (VPIP/PFR/
aggression/fold rates/player classification), confidence-scaled exploitation,
board texture (wet/dry/monotone/paired), draw semi-bluffs with implied odds,
SPR commitment thresholds, continuation betting calibrated to texture,
check-raises for value and bluff, river polarization, short-stack push/fold,
heads-up widening, blocker-aware bluffs.
"""

import random
import eval7
from collections import defaultdict

BOT_NAME = "Upper07"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
RANK_NUM = {r: 14 - i for i, r in enumerate(RANK_ORDER)}
BB = 100
SB = 50
STARTING_STACK = 10000


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA", "KK"]),
        (0.96, ["QQ", "AKs"]),
        (0.92, ["JJ", "AKo"]),
        (0.87, ["AQs", "KQs", "TT"]),
        (0.82, ["AJs", "AQo", "KJs", "QJs"]),
        (0.77, ["99", "KTs", "ATs", "JTs", "QTs"]),
        (0.72, ["88", "A5s", "A4s", "A3s", "A2s", "KQo", "T9s", "98s"]),
        (0.65, ["77", "A9s", "A8s", "A7s", "A6s", "KJo", "K9s", "Q9s",
                 "J9s", "87s", "76s", "65s"]),
        (0.57, ["66", "55", "ATo", "KTo", "QJo", "QTo", "JTo", "T8s",
                 "97s", "86s", "75s", "64s", "54s"]),
        (0.48, ["44", "33", "22", "AJo", "K8s", "K7s", "K6s", "K5s",
                 "K4s", "K3s", "K2s", "Q8s", "J8s", "96s", "85s", "74s",
                 "53s", "43s"]),
        (0.38, ["A9o", "A8o", "A7o", "A6o", "A5o", "A4o", "A3o", "A2o",
                 "K9o", "Q7s", "Q6s", "J7s", "T7s", "T6s", "95s", "84s",
                 "73s", "63s", "52s", "42s"]),
        (0.25, ["K8o", "K7o", "K6o", "K5o", "Q9o", "Q5s", "Q4s", "Q3s",
                 "J6s", "T5s", "94s", "83s", "72s", "62s", "32s"]),
        (0.15, ["K4o", "K3o", "K2o", "Q8o", "Q7o", "Q6o", "J9o", "J8o",
                 "T9o", "T8o", "98o", "87o", "76o", "65o", "54o"]),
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
    labels = {
        2: ["BTN", "BB"],
        3: ["BTN", "SB", "BB"],
        4: ["CO", "BTN", "SB", "BB"],
        5: ["EP", "CO", "BTN", "SB", "BB"],
        6: ["EP", "MP", "CO", "BTN", "SB", "BB"],
    }
    return labels.get(n, ["MP"] * n)[idx % n]


def position_multiplier(pos):
    return {"EP": -0.14, "MP": -0.06, "CO": 0.06, "BTN": 0.16,
            "SB": 0.02, "BB": 0.08}.get(pos, 0.0)


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=3000):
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
            opp_score = eval7.evaluate([live[idx], live[idx + 1]] + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 1.0
    return (wins + ties * 0.5) / n_samples


def _suit_counts(board):
    c = defaultdict(int)
    for card in board:
        c[card[1]] += 1
    return c

def _rank_counts(board):
    c = defaultdict(int)
    for card in board:
        c[card[0]] += 1
    return c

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

def board_is_two_tone(board):
    if len(board) < 3:
        return False
    return max(_suit_counts(board).values()) == 2

def board_is_rainbow(board):
    if len(board) < 3:
        return False
    return max(_suit_counts(board).values()) == 1

def board_high_card_rank(board):
    if not board:
        return 0
    return max(RANK_NUM[c[0]] for c in board)

def board_low_card_rank(board):
    if not board:
        return 0
    return min(RANK_NUM[c[0]] for c in board)

def board_connectedness(board):
    if len(board) < 2:
        return 0.0
    nums = sorted([RANK_NUM[c[0]] for c in board])
    gaps = sum(1 for i in range(len(nums) - 1) if nums[i + 1] - nums[i] <= 2)
    return gaps / (len(nums) - 1)

def board_straight_possible(board):
    if len(board) < 3:
        return False
    nums = set(RANK_NUM[c[0]] for c in board)
    if 14 in nums:
        nums.add(1)
    for start in range(1, 11):
        w = set(range(start, start + 5))
        if len(nums & w) >= 3:
            return True
    return False

def board_texture_score(board):
    """Return 0-10 wetness score."""
    if len(board) < 3:
        return 0
    score = 0
    sc = _suit_counts(board)
    max_suit = max(sc.values())
    if max_suit >= 4:
        score += 5
    elif max_suit >= 3:
        score += 3
    elif max_suit == 2:
        score += 1
    conn = board_connectedness(board)
    score += int(conn * 4)
    if board_is_paired(board):
        score -= 1
    if board_high_card_rank(board) >= 12:
        score += 1
    return max(0, min(10, score))

def board_texture_class(board):
    s = board_texture_score(board)
    if s >= 6:
        return "wet"
    if s >= 3:
        return "semi_wet"
    return "dry"


def has_flush_draw(my_cards, board):
    if len(board) >= 5:
        return False
    for suit in "shdc":
        mc = sum(1 for c in my_cards if c[1] == suit)
        bc = sum(1 for c in board if c[1] == suit)
        if mc + bc == 4 and mc >= 1:
            return True
    return False

def has_made_flush(my_cards, board):
    for suit in "shdc":
        mc = sum(1 for c in my_cards if c[1] == suit)
        bc = sum(1 for c in board if c[1] == suit)
        if mc + bc >= 5 and mc >= 1:
            return True
    return False

def has_nut_flush_draw(my_cards, board):
    if not has_flush_draw(my_cards, board):
        return False
    for suit in "shdc":
        ms = [c for c in my_cards if c[1] == suit]
        bs = [c for c in board if c[1] == suit]
        if len(ms) + len(bs) == 4 and len(ms) >= 1:
            if any(c[0] == "A" for c in ms):
                return True
    return False

def _get_rank_set(my_cards, board):
    nums = set(RANK_NUM[c[0]] for c in my_cards + board)
    if 14 in nums:
        nums.add(1)
    return nums

def has_straight_draw(my_cards, board):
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
            mv = missing.pop()
            if mv == start or mv == start + 4:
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
    if not board:
        return 2
    bmax = board_high_card_rank(board)
    return sum(1 for c in my_cards if RANK_NUM[c[0]] > bmax)

def has_top_pair(my_cards, board):
    if not board:
        return False
    top = max(RANK_NUM[c[0]] for c in board)
    return any(RANK_NUM[c[0]] == top for c in my_cards)

def has_second_pair(my_cards, board):
    if len(board) < 2:
        return False
    sorted_board = sorted([RANK_NUM[c[0]] for c in board], reverse=True)
    second = sorted_board[1] if len(sorted_board) > 1 else 0
    return any(RANK_NUM[c[0]] == second for c in my_cards) and not has_top_pair(my_cards, board)

def has_overpair(my_cards, board):
    if not board:
        return False
    r1, r2 = my_cards[0][0], my_cards[1][0]
    if r1 != r2:
        return False
    return RANK_NUM[r1] > board_high_card_rank(board)

def has_two_pair_plus(my_cards, board):
    if not board:
        return False
    my_ranks = [c[0] for c in my_cards]
    board_ranks = [c[0] for c in board]
    paired = sum(1 for r in my_ranks if r in board_ranks)
    if paired >= 2:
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

def _hand_strength_category(my_cards, board, equity):
    """Return hand strength category string."""
    if not board:
        return "preflop"
    made_flush = has_made_flush(my_cards, board)
    made_straight = has_made_straight(my_cards, board)
    set_h = has_set(my_cards, board)
    two_pair = has_two_pair_plus(my_cards, board)
    overpair = has_overpair(my_cards, board)
    top_pair = has_top_pair(my_cards, board)

    if equity >= 0.90 or made_flush or (made_straight and not board_flush_possible(board)):
        return "monster"
    if set_h or (two_pair and equity >= 0.65):
        return "very_strong"
    if overpair or (top_pair and equity >= 0.60):
        return "strong"
    if top_pair or has_second_pair(my_cards, board):
        return "medium"
    return "weak"


_opponent_stats = {}
_hand_actions_seen = {}
_last_hand_id = None
_pfr_this_hand = False
_was_aggressor_preflop = False
_hands_played = 0
_hand_player_vpip = {}
_hand_player_pfr = {}
_hand_raises_preflop = {}


def _get_stats(bot_id):
    if bot_id not in _opponent_stats:
        _opponent_stats[bot_id] = {
            "hands_seen": 0,
            "vpip": 0, "pfr": 0,
            "three_bet": 0, "three_bet_opp": 0,
            "fold_to_3bet": 0, "fold_to_3bet_opp": 0,
            "cbet": 0, "cbet_opp": 0,
            "fold_to_cbet": 0, "fold_to_cbet_opp": 0,
            "postflop_raises": 0, "postflop_bets": 0,
            "postflop_calls": 0, "postflop_folds": 0,
            "total_actions": 0,
            "fold_to_bet": 0, "fold_to_bet_opp": 0,
            "check_raise": 0, "check_raise_opp": 0,
            "went_to_showdown": 0, "showdown_opp": 0,
            "aggression_actions": 0, "passive_actions": 0,
            "river_bets": 0, "river_checks": 0,
            "turn_bets": 0, "turn_checks": 0,
            "donk_bets": 0, "donk_opp": 0,
        }
    return _opponent_stats[bot_id]


def _process_action_log(game_state):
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
        _hand_player_vpip[hand_id] = set()
        _hand_player_pfr[hand_id] = set()
        _hand_raises_preflop[hand_id] = 0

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

        stats = _get_stats(bot_id)
        stats["total_actions"] += 1

        if street == "preflop":
            if action in ("raise", "all_in"):
                _hand_raises_preflop[hand_id] += 1
                if bot_id not in _hand_player_pfr[hand_id]:
                    stats["pfr"] += 1
                    _hand_player_pfr[hand_id].add(bot_id)
                if bot_id not in _hand_player_vpip[hand_id]:
                    stats["vpip"] += 1
                    _hand_player_vpip[hand_id].add(bot_id)
                stats["aggression_actions"] += 1
                if _hand_raises_preflop[hand_id] >= 2:
                    stats["three_bet"] += 1
            elif action == "call":
                if bot_id not in _hand_player_vpip[hand_id]:
                    stats["vpip"] += 1
                    _hand_player_vpip[hand_id].add(bot_id)
                stats["passive_actions"] += 1
            elif action == "fold":
                stats["passive_actions"] += 1
                if _hand_raises_preflop[hand_id] >= 2:
                    stats["fold_to_3bet"] += 1
                    stats["fold_to_3bet_opp"] += 1
        else:
            if action in ("raise", "all_in"):
                stats["postflop_raises"] += 1
                stats["aggression_actions"] += 1
                if street == "river":
                    stats["river_bets"] += 1
                elif street == "turn":
                    stats["turn_bets"] += 1
            elif action == "call":
                stats["postflop_calls"] += 1
                stats["passive_actions"] += 1
            elif action == "fold":
                stats["postflop_folds"] += 1
                stats["passive_actions"] += 1
                stats["fold_to_bet"] += 1
            elif action == "check":
                if street == "river":
                    stats["river_checks"] += 1
                elif street == "turn":
                    stats["turn_checks"] += 1

            if action in ("call", "fold", "raise", "all_in"):
                stats["fold_to_bet_opp"] += 1


def get_vpip(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["hands_seen"] < 3:
        n = s["total_actions"] if s else 0
        if n < 5:
            return 0.35
        return s["vpip"] / max(n * 0.25, 1)
    return s["vpip"] / max(s["hands_seen"], 1)

def get_pfr(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["hands_seen"] < 3:
        n = s["total_actions"] if s else 0
        if n < 5:
            return 0.20
        return s["pfr"] / max(n * 0.25, 1)
    return s["pfr"] / max(s["hands_seen"], 1)

def get_aggression(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.35
    total = s["aggression_actions"] + s["passive_actions"]
    if total < 8:
        return 0.35
    return s["aggression_actions"] / total

def get_fold_to_bet(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["fold_to_bet_opp"] < 5:
        return 0.40
    return s["fold_to_bet"] / max(s["fold_to_bet_opp"], 1)

def get_fold_to_3bet(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s or s["fold_to_3bet_opp"] < 3:
        return 0.55
    return s["fold_to_3bet"] / max(s["fold_to_3bet_opp"], 1)

def get_postflop_agg_freq(bot_id):
    s = _opponent_stats.get(bot_id)
    if not s:
        return 0.35
    total = s["postflop_raises"] + s["postflop_bets"] + s["postflop_calls"] + s["postflop_folds"]
    if total < 5:
        return 0.35
    return (s["postflop_raises"] + s["postflop_bets"]) / total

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
    if n >= 8:
        return 0.20
    return 0.10


def classify_opponent(bot_id):
    """Classify: 'LAG', 'TAG', 'station', 'nit', 'unknown'."""
    s = _opponent_stats.get(bot_id)
    if not s or s["total_actions"] < 12:
        return "unknown"
    vpip = get_vpip(bot_id)
    pfr = get_pfr(bot_id)
    agg = get_aggression(bot_id)

    if vpip > 0.40 and agg > 0.45:
        return "LAG"
    if vpip > 0.40 and agg <= 0.45:
        return "station"
    if vpip <= 0.22 and agg > 0.35:
        return "TAG"
    if vpip <= 0.22 and agg <= 0.35:
        return "nit"
    if vpip <= 0.30 and agg > 0.40:
        return "TAG"
    if vpip > 0.30 and agg <= 0.35:
        return "station"
    return "TAG"


def get_table_avg_aggression(game_state):
    my_seat = game_state["seat_to_act"]
    total_agg = 0.0
    count = 0
    for p in game_state["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        bid = p.get("bot_id", "")
        if bid:
            total_agg += get_aggression(bid)
            count += 1
    return total_agg / count if count > 0 else 0.35


def _make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}

def _pot_bet(pot, fraction, bet_this_street, stack, min_raise):
    target = int(pot * fraction) + bet_this_street
    return _make_raise(target, stack, bet_this_street, min_raise)

def mixed(actions_probs):
    r = random.random()
    cum = 0.0
    for action, prob in actions_probs:
        cum += prob
        if r < cum:
            return action
    return actions_probs[-1][0]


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


def _has_blockers(my_cards, board):
    if not board:
        return False
    board_ranks = [c[0] for c in board]
    my_ranks = [c[0] for c in my_cards]
    if "A" in board_ranks and "A" in my_ranks:
        return True
    bhr = board_high_card_rank(board)
    if bhr == 13 and "K" in my_ranks:
        return True
    sc = _suit_counts(board)
    for suit, count in sc.items():
        if count >= 3:
            for c in my_cards:
                if c[1] == suit and RANK_NUM[c[0]] >= 12:
                    return True
    if board_straight_possible(board):
        for c in my_cards:
            if RANK_NUM[c[0]] >= 10:
                return True
    return False

def _has_nut_blockers(my_cards, board):
    """Do we block the absolute nuts?"""
    if not board:
        return False
    sc = _suit_counts(board)
    for suit, count in sc.items():
        if count >= 3:
            for c in my_cards:
                if c[1] == suit and c[0] == "A":
                    return True
    return False


def _find_raiser_bot_id(gs, players, my_seat):
    seat_to_bot = {p["seat"]: p.get("bot_id", "") for p in players}
    for entry in reversed(gs.get("action_log", [])):
        if entry.get("street", "preflop") != "preflop":
            continue
        if entry.get("action") in ("raise", "all_in"):
            seat = entry.get("seat")
            if seat != my_seat:
                return seat_to_bot.get(seat, "")
    return None

def _count_preflop_raises(gs):
    count = 0
    for entry in gs.get("action_log", []):
        if entry.get("street", "preflop") != "preflop":
            break
        if entry.get("action") in ("raise", "all_in"):
            count += 1
    return count

def _was_pfr_aggressor(gs, my_seat):
    """Were we the last preflop raiser?"""
    for entry in reversed(gs.get("action_log", [])):
        if entry.get("street", "preflop") != "preflop":
            continue
        if entry.get("action") in ("raise", "all_in"):
            return entry.get("seat") == my_seat
    return False

def _has_previous_street_action(gs, street, my_seat, action_type="check"):
    """Did we take a specific action earlier this street?"""
    for entry in gs.get("action_log", []):
        if entry.get("street") == street and entry.get("seat") == my_seat:
            if entry.get("action") == action_type:
                return True
    return False


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}
    try:
        return _decide_impl(game_state)
    except Exception:
        try:
            if game_state.get("can_check"):
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}


def _decide_impl(game_state):
    global _last_hand_id, _pfr_this_hand, _was_aggressor_preflop, _hands_played

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.10)
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_street = game_state["your_bet_this_street"]
    street = game_state["street"]
    board = game_state["community_cards"]
    can_check = game_state["can_check"]
    current_bet = game_state["current_bet"]
    hand_id = game_state.get("hand_id", "")
    players = game_state["players"]
    my_seat = game_state["seat_to_act"]

    n_active = sum(1 for p in players if not p["is_folded"] and p["state"] != "busted")
    n_opponents = max(1, n_active - 1)
    pos = get_position_label(my_seat, players)
    pos_adj = position_multiplier(pos)

    spr = stack / max(pot, 1)
    opp_stacks = [p["stack"] for p in players if not p["is_folded"] and p["seat"] != my_seat and p["state"] != "busted"]
    effective_stack = min(stack, min(opp_stacks)) if opp_stacks else stack
    bb_count = stack / BB

    if hand_id != _last_hand_id:
        _last_hand_id = hand_id
        _pfr_this_hand = False
        _was_aggressor_preflop = False
        _hands_played += 1
        for p in players:
            bid = p.get("bot_id", "")
            if bid and p["seat"] != my_seat and p["state"] != "busted":
                _get_stats(bid)["hands_seen"] += 1

    _process_action_log(game_state)

    if _hands_played % 40 == 0:
        old_keys = sorted(_hand_actions_seen.keys())[:-60]
        for k in old_keys:
            _hand_actions_seen.pop(k, None)
            _hand_player_vpip.pop(k, None)
            _hand_player_pfr.pop(k, None)
            _hand_raises_preflop.pop(k, None)

    if street == "preflop":
        return _preflop(game_state, hand, tier, pot, stack, owed, min_raise,
                        bet_street, can_check, current_bet, pos, pos_adj,
                        n_active, n_opponents, bb_count, cards, effective_stack,
                        players, my_seat)

    return _postflop(game_state, cards, board, hand, tier, pot, stack, owed,
                     min_raise, bet_street, can_check, current_bet, street,
                     pos, n_active, n_opponents, spr, bb_count,
                     effective_stack, players, my_seat)


def _preflop(gs, hand, tier, pot, stack, owed, min_raise, bet_street,
             can_check, current_bet, pos, pos_adj, n_active, n_opponents,
             bb_count, cards, effective_stack, players, my_seat):
    global _pfr_this_hand, _was_aggressor_preflop

    adj_tier = tier + pos_adj

    if n_active <= 2:
        return _preflop_hu(gs, hand, tier, pot, stack, owed, min_raise,
                           bet_street, can_check, current_bet, pos,
                           bb_count, cards, effective_stack, players, my_seat)

    if bb_count < 12:
        return _short_stack_pf(tier, adj_tier, stack, can_check, n_active,
                               current_bet > BB, owed, pot, bb_count, pos)

    n_raises = _count_preflop_raises(gs)
    facing_raise = current_bet > BB
    facing_3bet = n_raises >= 2 or current_bet > BB * 3.5
    facing_4bet = n_raises >= 3 or current_bet > BB * 9
    facing_5bet = n_raises >= 4 or current_bet > BB * 22

    if facing_5bet:
        if tier >= 0.96:
            return {"action": "all_in"}
        if tier >= 0.92 and owed < stack * 0.4:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_4bet:
        if tier >= 0.96:
            return {"action": "all_in"}
        if tier >= 0.92:
            return {"action": "call"}
        if tier >= 0.82 and owed < stack * 0.20:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.96:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 2.5
            return _make_raise(target, stack, bet_street, min_raise)
        if tier >= 0.87:
            if random.random() < 0.40:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 2.5
                return _make_raise(target, stack, bet_street, min_raise)
            return {"action": "call"}
        if tier >= 0.72:
            return {"action": "call"}
        if tier >= 0.65 and pos in ("BTN", "CO"):
            if owed < pot * 0.30:
                return {"action": "call"}
        if hand in ("99", "88", "77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 12:
                return {"action": "call"}
        if hand in ("A5s", "A4s") and random.random() < 0.15:
            raiser = _find_raiser_bot_id(gs, players, my_seat)
            if raiser:
                conf = get_confidence(raiser)
                ft3b = get_fold_to_3bet(raiser)
                if conf > 0.3 and ft3b > 0.55:
                    _pfr_this_hand = True
                    _was_aggressor_preflop = True
                    target = current_bet * 2.5
                    return _make_raise(target, stack, bet_street, min_raise)
        return {"action": "fold"}

    if facing_raise:
        raiser_id = _find_raiser_bot_id(gs, players, my_seat)
        raiser_type = classify_opponent(raiser_id) if raiser_id else "unknown"
        raiser_conf = get_confidence(raiser_id) if raiser_id else 0.0
        raiser_ftb = get_fold_to_bet(raiser_id) if raiser_id else 0.40

        if tier >= 0.87:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3.0
            if pos in ("SB", "BB"):
                target = current_bet * 3.5
            return _make_raise(target, stack, bet_street, min_raise)

        if tier >= 0.77 and pos in ("BTN", "CO"):
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            target = current_bet * 3.0
            return _make_raise(target, stack, bet_street, min_raise)

        if pos in ("BTN", "CO", "SB"):
            bluff_3bet = False
            if hand in ("A5s", "A4s", "A3s", "A2s"):
                bluff_3bet = random.random() < 0.30
            elif hand in ("K5s", "K4s", "76s", "65s", "54s") and pos == "BTN":
                bluff_3bet = random.random() < 0.15
            if raiser_conf > 0.35 and raiser_type == "nit":
                if tier >= 0.57:
                    bluff_3bet = bluff_3bet or random.random() < 0.25
            if raiser_conf > 0.40 and raiser_ftb > 0.55:
                if tier >= 0.48:
                    bluff_3bet = bluff_3bet or random.random() < 0.20 * raiser_conf
            if bluff_3bet:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                target = current_bet * 3.0
                return _make_raise(target, stack, bet_street, min_raise)

        if tier >= 0.65:
            return {"action": "call"}
        if tier >= 0.57 and pos in ("BTN", "CO", "BB"):
            return {"action": "call"}

        if hand in ("77", "66", "55", "44", "33", "22"):
            if effective_stack > owed * 15:
                return {"action": "call"}

        if tier >= 0.48 and pos in ("BTN", "CO"):
            if cards[0][1] == cards[1][1]:
                if owed < pot * 0.28:
                    return {"action": "call"}

        if pos == "BB":
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if tier >= 0.48:
                return {"action": "call"}
            if tier >= 0.38 and pot_odds < 0.25:
                return {"action": "call"}
            if raiser_conf > 0.3 and raiser_type in ("LAG", "unknown"):
                if tier >= 0.38:
                    return {"action": "call"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    open_thresh = {"EP": 0.65, "MP": 0.57, "CO": 0.48, "BTN": 0.38,
                   "SB": 0.48, "BB": 999}.get(pos, 0.57)

    if pos == "BB" and can_check:
        if tier >= 0.82:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            return _make_raise(pot + BB * 2.5, stack, bet_street, min_raise)
        return {"action": "check"}

    if adj_tier >= open_thresh:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        if pos == "SB":
            target = BB * 3
        elif pos in ("EP", "MP"):
            target = BB * 2.5
        else:
            target = BB * 2.2
        return _make_raise(int(target), stack, bet_street, min_raise)

    if pos == "SB" and can_check and tier >= 0.30:
        if random.random() < 0.25:
            return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_hu(gs, hand, tier, pot, stack, owed, min_raise, bet_street,
                can_check, current_bet, pos, bb_count, cards, effective_stack,
                players, my_seat):
    global _pfr_this_hand, _was_aggressor_preflop

    villain_id = None
    for p in players:
        if p["seat"] != my_seat and not p["is_folded"] and p["state"] != "busted":
            villain_id = p.get("bot_id", "")
            break

    v_type = classify_opponent(villain_id) if villain_id else "unknown"
    v_conf = get_confidence(villain_id) if villain_id else 0.0
    v_ftb = get_fold_to_bet(villain_id) if villain_id else 0.40

    facing_raise = current_bet > BB
    facing_3bet = current_bet > BB * 3.5

    if bb_count < 10:
        if tier >= 0.38:
            return {"action": "all_in"}
        if tier >= 0.25 and pos != "BB":
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        if owed <= BB and tier >= 0.25:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.92:
            return {"action": "all_in"}
        if tier >= 0.72:
            return {"action": "call"}
        if tier >= 0.48 and owed < pot * 0.30:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.82:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            return _make_raise(current_bet * 3, stack, bet_street, min_raise)
        if tier >= 0.48 and random.random() < 0.22:
            _pfr_this_hand = True
            _was_aggressor_preflop = True
            return _make_raise(current_bet * 3, stack, bet_street, min_raise)
        if v_conf > 0.3 and (v_type == "nit" or v_ftb > 0.50):
            if tier >= 0.38 and random.random() < 0.25:
                _pfr_this_hand = True
                _was_aggressor_preflop = True
                return _make_raise(current_bet * 3, stack, bet_street, min_raise)
        if tier >= 0.38:
            return {"action": "call"}
        if tier >= 0.25 and owed < pot * 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if tier >= 0.25:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        return _make_raise(int(BB * 2.5), stack, bet_street, min_raise)

    if pos in ("BTN", "SB") and random.random() < 0.50:
        _pfr_this_hand = True
        _was_aggressor_preflop = True
        return _make_raise(int(BB * 2.2), stack, bet_street, min_raise)

    if can_check:
        return {"action": "check"}
    return {"action": "call"} if owed <= BB else {"action": "fold"}


def _short_stack_pf(tier, adj_tier, stack, can_check, n_active, facing_raise,
                    owed, pot, bb_count, pos):
    if bb_count < 5:
        if tier >= 0.48:
            return {"action": "all_in"}
        if tier >= 0.38 and n_active <= 3:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.72:
            return {"action": "all_in"}
        if tier >= 0.57 and owed < stack * 0.5:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    shove_thresh = 0.57 if n_active > 3 else 0.48
    if pos in ("BTN", "CO", "SB"):
        shove_thresh -= 0.08
    if adj_tier >= shove_thresh:
        return {"action": "all_in"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _postflop(gs, cards, board, hand, tier, pot, stack, owed, min_raise,
              bet_street, can_check, current_bet, street, pos, n_active,
              n_opponents, spr, bb_count, effective_stack, players, my_seat):

    if street == "flop":
        samples = 3000 if n_opponents <= 2 else 2000
    elif street == "turn":
        samples = 3500 if n_opponents <= 2 else 2500
    else:
        samples = 4000 if n_opponents <= 2 else 3000

    equity = monte_carlo_equity(cards, board, n_opponents, samples)

    fd = has_flush_draw(cards, board)
    nfd = has_nut_flush_draw(cards, board)
    oesd, gutshot = has_straight_draw(cards, board)
    made_flush = has_made_flush(cards, board)
    made_straight = has_made_straight(cards, board)
    has_draw = fd or oesd or gutshot
    combo_draw = fd and (oesd or gutshot)
    top_pair_h = has_top_pair(cards, board)
    second_pair_h = has_second_pair(cards, board)
    overpair_h = has_overpair(cards, board)
    two_pair_h = has_two_pair_plus(cards, board)
    set_h = has_set(cards, board)
    oc = count_overcards(cards, board)

    texture = board_texture_class(board)
    tex_score = board_texture_score(board)
    paired = board_is_paired(board)
    monotone = board_is_monotone(board)

    io = implied_odds_mult(cards, board, street, stack, pot)
    eff_equity = min(equity * io, 0.99)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0

    strength = _hand_strength_category(cards, board, equity)

    villain_id = None
    villain_fold = 0.40
    villain_agg = 0.35
    villain_conf = 0.0
    villain_type = "unknown"
    if n_opponents == 1:
        for p in players:
            if p["seat"] != my_seat and not p["is_folded"]:
                villain_id = p.get("bot_id", "")
                break
        if villain_id:
            villain_fold = get_fold_to_bet(villain_id)
            villain_agg = get_aggression(villain_id)
            villain_conf = get_confidence(villain_id)
            villain_type = classify_opponent(villain_id)

    table_agg = get_table_avg_aggression(gs)
    we_were_pfr = _was_pfr_aggressor(gs, my_seat)
    checked_before = _has_previous_street_action(gs, street, my_seat, "check")

    if spr < 1.5 and equity >= 0.45:
        if owed > 0:
            return {"action": "all_in"}
        if equity >= 0.50:
            return {"action": "all_in"}

    if spr < 3.0 and equity >= 0.60:
        if owed > 0:
            if equity >= 0.65:
                return {"action": "all_in"}
            return {"action": "call"}
        return _pot_bet(pot, 0.75, bet_street, stack, min_raise)

    if can_check and checked_before is False and owed == 0:
        cr = _consider_check_raise(gs, cards, board, equity, eff_equity, pot,
                                   stack, min_raise, bet_street, street, pos,
                                   n_opponents, spr, strength, has_draw,
                                   combo_draw, nfd, set_h, two_pair_h,
                                   overpair_h, villain_fold, villain_conf,
                                   villain_type, villain_agg, we_were_pfr,
                                   texture)
        if cr is not None:
            return cr

    if strength == "monster" or equity >= 0.85:
        return _play_monster(equity, pot, stack, owed, min_raise, bet_street,
                             can_check, street, pos, spr, n_opponents,
                             villain_fold, villain_conf, villain_type)

    if strength == "very_strong" or equity >= 0.70:
        return _play_very_strong(equity, eff_equity, pot, stack, owed,
                                 min_raise, bet_street, can_check, street,
                                 pos, spr, n_opponents, pot_odds, has_draw,
                                 texture, villain_fold, villain_conf,
                                 villain_type, villain_agg, set_h,
                                 two_pair_h, overpair_h, we_were_pfr)

    if strength == "strong" or equity >= 0.55:
        return _play_strong(equity, eff_equity, pot, stack, owed, min_raise,
                            bet_street, can_check, street, pos, spr,
                            n_opponents, pot_odds, has_draw, texture,
                            villain_fold, villain_conf, villain_type,
                            villain_agg, top_pair_h, overpair_h,
                            we_were_pfr, oc)

    if has_draw and street != "river":
        return _play_draw(equity, eff_equity, pot, stack, owed, min_raise,
                          bet_street, can_check, street, pos, spr,
                          n_opponents, pot_odds, fd, nfd, oesd, gutshot,
                          combo_draw, texture, villain_fold, villain_conf,
                          villain_type, io, we_were_pfr)

    if equity >= 0.40:
        return _play_medium(equity, eff_equity, pot, stack, owed, min_raise,
                            bet_street, can_check, street, pos, spr,
                            n_opponents, pot_odds, has_draw, texture,
                            villain_fold, villain_conf, villain_type,
                            villain_agg, we_were_pfr, oc, cards, board)

    return _play_weak(gs, equity, eff_equity, pot, stack, owed, min_raise,
                      bet_street, can_check, street, pos, spr, n_opponents,
                      pot_odds, oc, texture, villain_fold, villain_conf,
                      villain_type, table_agg, cards, board, we_were_pfr)


def _consider_check_raise(gs, cards, board, equity, eff_equity, pot, stack,
                          min_raise, bet_street, street, pos, n_opponents,
                          spr, strength, has_draw, combo_draw, nfd, set_h,
                          two_pair_h, overpair_h, villain_fold, villain_conf,
                          villain_type, villain_agg, we_were_pfr, texture):
    """Return a check-raise plan or None to proceed normally."""


    if n_opponents > 2:
        return None

    if set_h or (two_pair_h and equity >= 0.70):
        if pos in ("BB", "SB", "EP", "MP") and not we_were_pfr:
            if street == "flop" and random.random() < 0.45:
                return {"action": "check"}
            if street == "turn" and random.random() < 0.35:
                return {"action": "check"}

    if villain_conf > 0.3 and villain_agg > 0.45 and villain_type != "station":
        if combo_draw and random.random() < 0.30:
            return {"action": "check"}
        if nfd and random.random() < 0.20:
            return {"action": "check"}
        if texture == "dry" and equity < 0.25 and _has_blockers(cards, board):
            if random.random() < 0.10:
                return {"action": "check"}

    return None


def _play_monster(equity, pot, stack, owed, min_raise, bet_street, can_check,
                  street, pos, spr, n_opponents, villain_fold, villain_conf,
                  villain_type):

    if spr < 2.0:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_bet(pot, 0.80, bet_street, stack, min_raise)

    if can_check and street != "river" and n_opponents == 1:
        trap_freq = 0.15
        if pos in ("BTN", "CO"):
            trap_freq = 0.25
        if villain_conf > 0.3 and villain_type == "LAG":
            trap_freq = 0.35
        if random.random() < trap_freq:
            return {"action": "check"}

    if owed > 0:
        if equity >= 0.92 and spr < 5:
            return {"action": "all_in"}
        raise_to = int(owed * 2.8) + bet_street
        return _make_raise(raise_to, stack, bet_street, min_raise)

    if street == "river":
        if villain_conf > 0.3 and villain_type == "station":
            size = 0.90
        else:
            size = 0.75
    elif street == "turn":
        size = 0.70
    else:
        size = 0.65

    return _pot_bet(pot, size, bet_street, stack, min_raise)


def _play_very_strong(equity, eff_equity, pot, stack, owed, min_raise,
                      bet_street, can_check, street, pos, spr, n_opponents,
                      pot_odds, has_draw, texture, villain_fold, villain_conf,
                      villain_type, villain_agg, set_h, two_pair_h,
                      overpair_h, we_were_pfr):

    if spr < 2.5 and equity > 0.68:
        if owed > 0:
            return {"action": "all_in"}
        return _pot_bet(pot, 0.80, bet_street, stack, min_raise)

    if owed > 0:
        if equity > pot_odds + 0.10:
            if equity > 0.75 and (set_h or two_pair_h):
                if random.random() < 0.50:
                    raise_to = int(owed * 2.5) + bet_street
                    return _make_raise(raise_to, stack, bet_street, min_raise)
            return {"action": "call"}
        if equity > pot_odds:
            return {"action": "call"}
        if has_draw and eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if we_were_pfr and street == "flop":
        size = 0.33 if texture == "dry" else 0.60
        return _pot_bet(pot, size, bet_street, stack, min_raise)

    if street == "river":
        if villain_conf > 0.3 and villain_type == "station":
            size = 0.85
        else:
            size = 0.70
    elif street == "turn":
        size = 0.65
    else:
        size = 0.55
    return _pot_bet(pot, size, bet_street, stack, min_raise)


def _play_strong(equity, eff_equity, pot, stack, owed, min_raise, bet_street,
                 can_check, street, pos, spr, n_opponents, pot_odds,
                 has_draw, texture, villain_fold, villain_conf, villain_type,
                 villain_agg, top_pair_h, overpair_h, we_were_pfr, oc):

    if owed > 0:
        if eff_equity > pot_odds + 0.05:
            if equity > 0.65 and overpair_h and random.random() < 0.30:
                raise_to = int(owed * 2.5) + bet_street
                return _make_raise(raise_to, stack, bet_street, min_raise)
            return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if villain_conf > 0.35 and villain_agg > 0.50:
            if equity > pot_odds - 0.05:
                return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if we_were_pfr and street == "flop":
        cbet_freq = 0.75
        if texture == "dry":
            size = 0.33
            cbet_freq = 0.85
        elif texture == "wet":
            size = 0.65
            cbet_freq = 0.60
        else:
            size = 0.50
        if n_opponents >= 3:
            cbet_freq *= 0.55
        if random.random() < cbet_freq:
            return _pot_bet(pot, size, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "turn":
        if equity > 0.58 and n_opponents <= 2:
            if we_were_pfr or random.random() < 0.55:
                return _pot_bet(pot, 0.55, bet_street, stack, min_raise)
        if pos in ("BTN", "CO") and equity > 0.55 and n_opponents == 1:
            if random.random() < 0.45:
                return _pot_bet(pot, 0.50, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "river":
        if equity > 0.60 and n_opponents == 1:
            if villain_conf > 0.3 and villain_type == "station":
                return _pot_bet(pot, 0.65, bet_street, stack, min_raise)
            if random.random() < 0.45:
                return _pot_bet(pot, 0.55, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "flop" and equity > 0.55:
        if pos in ("BTN", "CO") and random.random() < 0.50:
            return _pot_bet(pot, 0.50, bet_street, stack, min_raise)
    return {"action": "check"}


def _play_draw(equity, eff_equity, pot, stack, owed, min_raise, bet_street,
               can_check, street, pos, spr, n_opponents, pot_odds,
               fd, nfd, oesd, gutshot, combo_draw, texture,
               villain_fold, villain_conf, villain_type, io, we_were_pfr):

    if combo_draw:
        if owed > 0:
            if eff_equity > pot_odds:
                if random.random() < 0.35 and spr > 3:
                    raise_to = int(owed * 2.5) + bet_street
                    return _make_raise(raise_to, stack, bet_street, min_raise)
                return {"action": "call"}
            if owed < pot * 0.50:
                return {"action": "call"}
            return {"action": "fold"}
        if random.random() < 0.60:
            return _pot_bet(pot, 0.60, bet_street, stack, min_raise)
        return {"action": "check"}

    if nfd:
        if owed > 0:
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.45:
                return {"action": "call"}
            return {"action": "fold"}
        sb_freq = 0.50
        if pos in ("BTN", "CO"):
            sb_freq = 0.55
        if villain_conf > 0.3 and villain_fold > 0.48:
            sb_freq += 0.12
        if we_were_pfr:
            sb_freq += 0.10
        if random.random() < sb_freq:
            return _pot_bet(pot, 0.55, bet_street, stack, min_raise)
        return {"action": "check"}

    if fd:
        if owed > 0:
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.38:
                return {"action": "call"}
            return {"action": "fold"}
        sb_freq = 0.35
        if pos in ("BTN", "CO"):
            sb_freq = 0.45
        if villain_conf > 0.3 and villain_fold > 0.50:
            sb_freq += 0.12
        if we_were_pfr:
            sb_freq += 0.10
        if random.random() < min(sb_freq, 0.65):
            return _pot_bet(pot, 0.50, bet_street, stack, min_raise)
        return {"action": "check"}

    if oesd:
        if owed > 0:
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.35:
                return {"action": "call"}
            return {"action": "fold"}
        sb_freq = 0.35
        if pos in ("BTN", "CO"):
            sb_freq = 0.40
        if we_were_pfr:
            sb_freq += 0.10
        if villain_conf > 0.3 and villain_fold > 0.50:
            sb_freq += 0.10
        if random.random() < sb_freq:
            return _pot_bet(pot, 0.50, bet_street, stack, min_raise)
        return {"action": "check"}

    if gutshot:
        if owed > 0:
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.20:
                return {"action": "call"}
            return {"action": "fold"}
        if n_opponents == 1 and random.random() < 0.22:
            if we_were_pfr or (villain_conf > 0.3 and villain_fold > 0.50):
                return _pot_bet(pot, 0.45, bet_street, stack, min_raise)
        return {"action": "check"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_medium(equity, eff_equity, pot, stack, owed, min_raise, bet_street,
                 can_check, street, pos, spr, n_opponents, pot_odds,
                 has_draw, texture, villain_fold, villain_conf, villain_type,
                 villain_agg, we_were_pfr, oc, cards, board):

    if owed > 0:
        if eff_equity > pot_odds + 0.03:
            return {"action": "call"}
        if villain_conf > 0.35 and villain_agg > 0.50:
            if equity > pot_odds - 0.05:
                return {"action": "call"}
        if eff_equity > pot_odds:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if we_were_pfr and street == "flop":
        cbet_freq = 0.55
        if texture == "dry":
            cbet_freq = 0.70
        elif texture == "wet":
            cbet_freq = 0.30
        if n_opponents >= 3:
            cbet_freq *= 0.45
        if equity > 0.48 or random.random() < cbet_freq:
            size = 0.33 if texture == "dry" else 0.50
            return _pot_bet(pot, size, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "turn":
        if we_were_pfr and equity > 0.52 and n_opponents <= 2:
            if random.random() < 0.45:
                return _pot_bet(pot, 0.50, bet_street, stack, min_raise)
        if pos in ("BTN", "CO") and equity > 0.50 and n_opponents == 1:
            if random.random() < 0.30:
                return _pot_bet(pot, 0.45, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "river":
        if equity > 0.55 and n_opponents == 1:
            if villain_conf > 0.3 and villain_type == "station":
                return _pot_bet(pot, 0.55, bet_street, stack, min_raise)
            if random.random() < 0.25:
                return _pot_bet(pot, 0.45, bet_street, stack, min_raise)
        return {"action": "check"}

    return {"action": "check"}


def _play_weak(gs, equity, eff_equity, pot, stack, owed, min_raise,
               bet_street, can_check, street, pos, spr, n_opponents,
               pot_odds, oc, texture, villain_fold, villain_conf,
               villain_type, table_agg, cards, board, we_were_pfr):

    if owed > 0:
        if equity > pot_odds and owed < pot * 0.12:
            return {"action": "call"}
        if (n_opponents == 1 and spr > 4 and street != "river"
                and villain_conf > 0.35 and villain_fold > 0.55
                and villain_type != "station"):
            if random.random() < 0.10:
                raise_to = int(owed * 2.8) + bet_street
                return _make_raise(raise_to, stack, bet_street, min_raise)
        if (n_opponents == 1 and villain_conf > 0.35 and villain_agg_high(villain_type)
                and _has_blockers(cards, board)):
            if random.random() < 0.08:
                raise_to = int(owed * 3.0) + bet_street
                return _make_raise(raise_to, stack, bet_street, min_raise)
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if we_were_pfr and street == "flop":
        bluff_freq = 0.30
        if texture == "dry":
            bluff_freq = 0.50
        elif texture == "wet":
            bluff_freq = 0.12
        if n_opponents >= 3:
            bluff_freq *= 0.25
        if oc >= 1:
            bluff_freq += 0.10
        if oc >= 2:
            bluff_freq += 0.05
        if villain_conf > 0.35 and villain_fold > 0.50:
            bluff_freq += 0.15
        if villain_type == "nit":
            bluff_freq += 0.10
        if random.random() < min(bluff_freq, 0.70):
            size = 0.33 if texture == "dry" else 0.50
            return _pot_bet(pot, size, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "turn" and n_opponents == 1:
        barrel_freq = 0.15
        if we_were_pfr:
            barrel_freq = 0.22
        if villain_conf > 0.35 and villain_fold > 0.50:
            barrel_freq += 0.15
        if villain_type == "nit":
            barrel_freq += 0.10
        if _has_blockers(cards, board):
            barrel_freq += 0.06
        if random.random() < min(barrel_freq, 0.45):
            return _pot_bet(pot, 0.55, bet_street, stack, min_raise)
        return {"action": "check"}

    if street == "river" and n_opponents == 1:
        bluff_freq = 0.08
        if villain_conf > 0.4 and villain_fold > 0.55:
            bluff_freq = 0.22
        if villain_type == "nit":
            bluff_freq += 0.12
        if villain_type == "station":
            bluff_freq = 0.02
        if _has_blockers(cards, board):
            bluff_freq += 0.08
        if _has_nut_blockers(cards, board):
            bluff_freq += 0.10
        if random.random() < min(bluff_freq, 0.40):
            size = 0.75
            if villain_conf > 0.4 and villain_fold > 0.60:
                size = 1.0
            return _pot_bet(pot, size, bet_street, stack, min_raise)
        return {"action": "check"}

    if pos in ("BTN", "CO") and n_opponents == 1 and street in ("turn", "river"):
        probe_freq = 0.12
        if villain_conf > 0.3 and villain_fold > 0.45:
            probe_freq = 0.22
        if villain_type == "nit":
            probe_freq += 0.08
        if random.random() < probe_freq:
            return _pot_bet(pot, 0.40, bet_street, stack, min_raise)

    return {"action": "check"}


def villain_agg_high(v_type):
    return v_type in ("LAG", "TAG")
