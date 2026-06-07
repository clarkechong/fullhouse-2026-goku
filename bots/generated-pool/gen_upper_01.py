"""
gen_upper_01 — GTO-inspired competitive 6-max NLHE bot.
Monte Carlo equity, position-aware ranges, GTO mixed strategies,
opponent modeling (VPIP/PFR/aggression/fold-to-cbet), board texture,
draw detection, semi-bluffing, implied odds, SPR commitment, bet sizing.
"""
import random
import eval7

BOT_NAME = "Upper01"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
BIG_BLIND = 100
SMALL_BLIND = 50


PREFLOP_TIERS = {}


def _build_tiers():
    tiers = [
        (1.00, ["AA"]),
        (0.98, ["KK"]),
        (0.95, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo"]),
        (0.86, ["TT", "AQs"]),
        (0.82, ["AQo", "AJs", "KQs"]),
        (0.76, ["99", "ATs", "KJs", "KTs", "QJs"]),
        (0.70, ["88", "AJo", "QTs", "JTs", "A9s"]),
        (0.64, ["77", "ATo", "KQo", "KJo", "A8s", "A7s", "A5s", "K9s",
                 "T9s", "98s"]),
        (0.56, ["66", "55", "A6s", "A4s", "A3s", "A2s", "KTo", "QJo",
                 "J9s", "87s", "76s"]),
        (0.48, ["44", "33", "QTo", "JTo", "T8s", "97s", "86s", "75s",
                 "65s", "54s"]),
        (0.38, ["22", "A9o", "A8o", "K8s", "K7s", "K6s", "K5s", "Q9s",
                 "J8s", "T7s", "96s", "85s", "74s", "64s", "53s", "43s"]),
        (0.28, ["A7o", "A6o", "A5o", "A4o", "A3o", "A2o", "K9o", "K4s",
                 "K3s", "K2s", "Q8s", "Q7s", "J7s", "T6s", "95s", "84s",
                 "73s", "63s", "52s", "42s"]),
        (0.18, ["K8o", "K7o", "K6o", "K5o", "Q9o", "Q6s", "Q5s", "J6s",
                 "T5s", "94s", "83s", "72s", "62s", "32s"]),
        (0.10, ["K4o", "K3o", "K2o", "Q8o", "Q7o", "Q6o", "Q5o", "Q4o",
                 "Q3o", "Q2o", "J9o", "J8o", "J7o", "J6o", "J5o", "J4o",
                 "J3o", "J2o", "T9o", "T8o", "T7o", "T6o", "T5o", "T4o",
                 "T3o", "T2o", "98o", "97o", "96o", "95o", "94o", "93o",
                 "92o", "87o", "86o", "85o", "84o", "83o", "82o", "76o",
                 "75o", "74o", "73o", "72o", "65o", "64o", "63o", "62o",
                 "54o", "53o", "52o", "43o", "42o", "32o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            PREFLOP_TIERS[h] = score


_build_tiers()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position(seat, players):
    """Return position category: 'early', 'middle', 'late', 'blinds'."""
    active = sorted([p["seat"] for p in players
                     if not p["is_folded"] and p["stack"] >= 0])
    n = len(active)
    if n <= 2:
        return "late"
    try:
        idx = active.index(seat)
    except ValueError:
        return "middle"
    frac = idx / max(n - 1, 1)
    if frac <= 0.25:
        return "early"
    if frac <= 0.55:
        return "middle"
    return "late"


def get_num_players_behind(seat, players):
    """Approximate number of players yet to act."""
    active = sorted([p["seat"] for p in players
                     if not p["is_folded"] and p["stack"] >= 0])
    try:
        idx = active.index(seat)
    except ValueError:
        return 0
    return max(0, len(active) - idx - 1)


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
    """Estimate win probability via Monte Carlo simulation."""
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
    """Categorize made hand strength and draw type."""
    if not board_str:
        return "preflop"

    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    full = my + bd

    my_score = eval7.evaluate(full)
    hand_type = eval7.handtype(my_score)

    if len(bd) >= 3:
        board_score = eval7.evaluate(bd + [eval7.Card("2s"), eval7.Card("3h")]
                                     if len(bd) < 5
                                     else bd)

    if hand_type in ("Straight Flush", "Four of a Kind"):
        return "nuts"
    if hand_type == "Full House":
        return "monster"
    if hand_type == "Flush":
        return "monster"
    if hand_type == "Straight":
        return "strong"
    if hand_type == "Three of a Kind":
        my_ranks = [c[0] for c in my_cards_str]
        if my_ranks[0] == my_ranks[1]:
            return "monster"
        return "strong"
    if hand_type == "Two Pair":
        board_ranks = [c[0] for c in board_str]
        my_ranks = [c[0] for c in my_cards_str]
        pairs_from_hand = sum(1 for r in my_ranks if r in board_ranks)
        if pairs_from_hand >= 2:
            return "strong"
        if pairs_from_hand == 1:
            return "strong"
        return "medium"
    if hand_type == "Pair":
        board_ranks = [c[0] for c in board_str]
        my_ranks = [c[0] for c in my_cards_str]

        paired_with_board = any(r in board_ranks for r in my_ranks)
        if not paired_with_board:
            if my_ranks[0] == my_ranks[1]:
                my_rank_val = RANK_VAL.get(my_ranks[0], 13)
                board_best = min(RANK_VAL.get(r, 13) for r in board_ranks) if board_ranks else 13
                if my_rank_val < board_best:
                    return "overpair"
                return "underpair"
            return "nothing"

        if board_ranks:
            board_sorted = sorted(board_ranks, key=lambda r: RANK_VAL.get(r, 13))
            if any(r == board_sorted[0] for r in my_ranks):
                other_rank = [r for r in my_ranks if r != board_sorted[0]]
                if other_rank and RANK_VAL.get(other_rank[0], 13) <= 3:
                    return "top_pair_good_kicker"
                return "top_pair"
            if len(board_sorted) >= 2 and any(r == board_sorted[1] for r in my_ranks):
                return "second_pair"
            return "weak_pair"

    result = _detect_draws(my_cards_str, board_str)
    if result:
        return result

    if board_str:
        board_best_val = min(RANK_VAL.get(c[0], 13) for c in board_str)
        my_rank_vals = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        if sum(1 for v in my_rank_vals if v < board_best_val) >= 2:
            return "two_overcards"
        if any(v < board_best_val for v in my_rank_vals):
            return "one_overcard"

    return "nothing"


def _detect_draws(my_cards_str, board_str):
    """Detect flush and straight draws."""
    all_cards = my_cards_str + board_str
    my_suits = [c[1] for c in my_cards_str]

    suit_counts = {}
    for c in all_cards:
        suit_counts[c[1]] = suit_counts.get(c[1], 0) + 1

    has_flush_draw = False
    for s in my_suits:
        cnt = suit_counts.get(s, 0)
        if cnt == 4 and len(board_str) < 5:
            has_flush_draw = True
            break

    all_rank_vals = set()
    for c in all_cards:
        all_rank_vals.add(RANK_VAL[c[0]])
    if 0 in all_rank_vals:
        all_rank_vals.add(13)

    my_rank_vals = set()
    for c in my_cards_str:
        my_rank_vals.add(RANK_VAL[c[0]])
    if 0 in my_rank_vals:
        my_rank_vals.add(13)

    has_oesd = False
    has_gutshot = False

    for start in range(14):
        window = set(range(start, start + 5))
        overlap = all_rank_vals & window
        my_overlap = my_rank_vals & window
        if len(overlap) == 4 and len(my_overlap) >= 1 and len(board_str) < 5:
            missing = window - overlap
            missing_val = missing.pop()
            if missing_val == start or missing_val == start + 4:
                has_oesd = True
            else:
                has_gutshot = True

    if has_flush_draw and has_oesd:
        return "combo_draw"
    if has_flush_draw and has_gutshot:
        return "flush_draw_gutshot"
    if has_flush_draw:
        return "flush_draw"
    if has_oesd:
        return "oesd"
    if has_gutshot:
        return "gutshot"
    return None


def analyze_board(board_str):
    """Detailed board texture analysis."""
    if not board_str:
        return {
            "wet": False, "paired": False, "monotone": False,
            "two_tone": False, "connected": False, "high": False,
            "low": False, "broadway_heavy": False, "flush_possible": False,
            "straight_possible": False, "texture_score": 0.0,
        }

    suits = [c[1] for c in board_str]
    ranks = sorted([RANK_VAL.get(c[0], 13) for c in board_str])
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    max_suit = max(suit_counts.values())
    monotone = max_suit >= 3 and len(set(suits)) == 1
    two_tone = max_suit >= 2 and not monotone
    flush_possible = max_suit >= 3

    paired = len(set(ranks)) < len(ranks)
    trip_on_board = any(ranks.count(r) >= 3 for r in set(ranks))

    connected = False
    straight_possible = False
    rank_set = set(ranks)
    if 0 in rank_set:
        rank_set.add(13)
    for start in range(14):
        window = set(range(start, start + 5))
        overlap = rank_set & window
        if len(overlap) >= 3:
            connected = True
        if len(overlap) >= 3 and len(board_str) >= 3:
            straight_possible = True

    avg_rank_val = sum(ranks) / len(ranks) if ranks else 6
    high = avg_rank_val <= 4
    low = avg_rank_val >= 8
    broadway_heavy = sum(1 for r in ranks if r <= 4) >= 2

    texture_score = 0.0
    if flush_possible:
        texture_score += 0.35
    if two_tone:
        texture_score += 0.15
    if connected:
        texture_score += 0.25
    if not paired:
        texture_score += 0.10
    if straight_possible:
        texture_score += 0.15
    texture_score = min(1.0, texture_score)

    return {
        "wet": texture_score > 0.4,
        "paired": paired,
        "trip_on_board": trip_on_board,
        "monotone": monotone,
        "two_tone": two_tone,
        "connected": connected,
        "high": high,
        "low": low,
        "broadway_heavy": broadway_heavy,
        "flush_possible": flush_possible,
        "straight_possible": straight_possible,
        "texture_score": texture_score,
    }


_opponent_data = {}
_last_hand_id = None
_hands_played = 0
_prev_hand_log = []
_prev_players = []

_pfr_this_hand = False
_was_aggressor = False
_my_bot_id = None
_cbet_made_this_hand = False
_hand_action_count = 0


def _init_opp_stats():
    return {
        "hands_seen": 0,
        "vpip": 0,
        "pfr": 0,
        "three_bet": 0,
        "three_bet_opp": 0,
        "fold_to_3bet": 0,
        "face_3bet": 0,
        "cbet_made": 0,
        "cbet_opp": 0,
        "fold_to_cbet": 0,
        "face_cbet": 0,
        "postflop_raise": 0,
        "postflop_call": 0,
        "postflop_fold": 0,
        "postflop_bet": 0,
        "postflop_check": 0,
        "total_raises": 0,
        "total_calls": 0,
        "total_folds": 0,
        "total_checks": 0,
        "total_bets": 0,
        "went_to_showdown": 0,
        "won_at_showdown": 0,
    }


def _get_opp_stats(bot_id):
    if bot_id not in _opponent_data:
        _opponent_data[bot_id] = _init_opp_stats()
    return _opponent_data[bot_id]


def _process_prev_hand(action_log, players):
    """Process a completed hand's action log to update opponent stats."""
    if not action_log or not players:
        return

    seat_to_bot = {p["seat"]: p.get("bot_id", "") for p in players}

    for bid in set(seat_to_bot.values()):
        if bid and bid != _my_bot_id:
            _get_opp_stats(bid)["hands_seen"] += 1

    street = "preflop"
    preflop_vpip = set()
    preflop_pfr = set()
    first_raise_preflop = False
    preflop_raiser_seat = None
    first_postflop_bet_seat = None
    first_postflop_bet_done = False

    for entry in action_log:
        seat = entry.get("seat")
        act = entry.get("action", "")
        bid = seat_to_bot.get(seat, "")

        if not bid or bid == _my_bot_id:
            continue

        stats = _get_opp_stats(bid)

        if act in ("small_blind", "big_blind", "post_blind"):
            continue

        if act == "deal":
            if street == "preflop":
                street = "flop"
            elif street == "flop":
                street = "turn"
            elif street == "turn":
                street = "river"
            first_postflop_bet_done = False
            first_postflop_bet_seat = None
            continue

        if street == "preflop":
            if act in ("raise", "all_in"):
                preflop_vpip.add(bid)
                preflop_pfr.add(bid)
                if first_raise_preflop:
                    stats["three_bet"] += 1
                else:
                    first_raise_preflop = True
                    preflop_raiser_seat = seat
                stats["total_raises"] += 1
            elif act == "call":
                preflop_vpip.add(bid)
                stats["total_calls"] += 1
            elif act == "fold":
                stats["total_folds"] += 1
                if first_raise_preflop and seat != preflop_raiser_seat:
                    pass
            elif act == "check":
                stats["total_checks"] += 1
        else:
            if act in ("raise", "all_in"):
                stats["postflop_raise"] += 1
                stats["total_raises"] += 1
                if not first_postflop_bet_done:
                    stats["postflop_bet"] += 1
                    first_postflop_bet_done = True
                    first_postflop_bet_seat = seat
                    if street == "flop" and seat == preflop_raiser_seat:
                        stats["cbet_made"] += 1
                        stats["cbet_opp"] += 1
            elif act == "call":
                stats["postflop_call"] += 1
                stats["total_calls"] += 1
            elif act == "fold":
                stats["postflop_fold"] += 1
                stats["total_folds"] += 1
                if (street == "flop" and first_postflop_bet_done
                        and first_postflop_bet_seat == preflop_raiser_seat):
                    stats["fold_to_cbet"] += 1
                    stats["face_cbet"] += 1
            elif act == "check":
                stats["postflop_check"] += 1
                stats["total_checks"] += 1
                if street == "flop" and seat == preflop_raiser_seat and not first_postflop_bet_done:
                    stats["cbet_opp"] += 1

    for bid in preflop_vpip:
        _get_opp_stats(bid)["vpip"] += 1
    for bid in preflop_pfr:
        _get_opp_stats(bid)["pfr"] += 1


def update_tracking(game_state):
    """Update opponent tracking on each new hand."""
    global _last_hand_id, _hands_played, _prev_hand_log, _prev_players
    global _pfr_this_hand, _was_aggressor, _my_bot_id, _cbet_made_this_hand
    global _hand_action_count

    hand_id = game_state.get("hand_id", "")

    my_seat = game_state["seat_to_act"]
    for p in game_state["players"]:
        if p["seat"] == my_seat:
            _my_bot_id = p.get("bot_id")
            break

    for p in game_state["players"]:
        bid = p.get("bot_id")
        if bid and bid != _my_bot_id:
            _get_opp_stats(bid)

    if hand_id != _last_hand_id:
        if _prev_hand_log and _last_hand_id is not None:
            _process_prev_hand(_prev_hand_log, _prev_players)
        _last_hand_id = hand_id
        _hands_played += 1
        _pfr_this_hand = False
        _was_aggressor = False
        _cbet_made_this_hand = False
        _hand_action_count = 0

    _prev_hand_log = list(game_state.get("action_log", []))
    _prev_players = list(game_state.get("players", []))
    _hand_action_count = len(_prev_hand_log)


def get_opponent_profile(bot_id):
    """Get computed stats for a specific opponent."""
    stats = _opponent_data.get(bot_id)
    if not stats or stats["hands_seen"] < 5:
        return None

    h = max(stats["hands_seen"], 1)
    total_actions = (stats["total_raises"] + stats["total_calls"]
                     + stats["total_folds"] + stats["total_checks"])
    total_actions = max(total_actions, 1)
    postflop_actions = (stats["postflop_raise"] + stats["postflop_call"]
                        + stats["postflop_fold"] + stats["postflop_check"])
    postflop_actions = max(postflop_actions, 1)

    vpip = stats["vpip"] / h
    pfr = stats["pfr"] / h
    agg_factor = stats["total_raises"] / max(stats["total_calls"], 1)
    agg_freq = stats["total_raises"] / total_actions
    fold_freq = stats["total_folds"] / total_actions
    postflop_fold_freq = stats["postflop_fold"] / postflop_actions
    cbet_freq = (stats["cbet_made"] / max(stats["cbet_opp"], 1)
                 if stats["cbet_opp"] > 0 else 0.5)
    fold_to_cbet = (stats["fold_to_cbet"] / max(stats["face_cbet"], 1)
                    if stats["face_cbet"] > 0 else 0.4)
    three_bet_freq = (stats["three_bet"] / max(stats["three_bet_opp"], 1)
                      if stats["three_bet_opp"] > 0 else 0.08)

    if vpip > 0.50 and agg_freq > 0.30:
        style = "lag"
    elif vpip < 0.25 and agg_freq > 0.30:
        style = "tag"
    elif vpip > 0.45 and agg_freq < 0.20:
        style = "calling_station"
    elif vpip < 0.20:
        style = "nit"
    else:
        style = "unknown"

    confidence = min(1.0, (h - 5) / 40.0)

    return {
        "vpip": vpip,
        "pfr": pfr,
        "agg_factor": agg_factor,
        "agg_freq": agg_freq,
        "fold_freq": fold_freq,
        "postflop_fold_freq": postflop_fold_freq,
        "cbet_freq": cbet_freq,
        "fold_to_cbet": fold_to_cbet,
        "three_bet_freq": three_bet_freq,
        "style": style,
        "confidence": confidence,
        "hands": h,
    }


def get_table_profile(game_state):
    """Aggregated profile of active opponents at the table."""
    my_seat = game_state["seat_to_act"]
    profiles = []

    for p in game_state["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        prof = get_opponent_profile(p.get("bot_id"))
        if prof:
            profiles.append(prof)

    if not profiles:
        return {
            "avg_vpip": 0.35, "avg_agg": 0.30, "avg_fold": 0.35,
            "avg_fold_to_cbet": 0.40, "confident": False,
            "dominant_style": "unknown", "n_profiled": 0,
        }

    avg_vpip = sum(p["vpip"] for p in profiles) / len(profiles)
    avg_agg = sum(p["agg_freq"] for p in profiles) / len(profiles)
    avg_fold = sum(p["fold_freq"] for p in profiles) / len(profiles)
    avg_ftcb = sum(p["fold_to_cbet"] for p in profiles) / len(profiles)
    avg_conf = sum(p["confidence"] for p in profiles) / len(profiles)

    styles = [p["style"] for p in profiles]
    dominant = max(set(styles), key=styles.count) if styles else "unknown"

    return {
        "avg_vpip": avg_vpip,
        "avg_agg": avg_agg,
        "avg_fold": avg_fold,
        "avg_fold_to_cbet": avg_ftcb,
        "confident": avg_conf > 0.2,
        "dominant_style": dominant,
        "n_profiled": len(profiles),
    }


def analyze_action_this_hand(game_state):
    """Analyze the action log for the current hand."""
    action_log = game_state.get("action_log", [])
    my_seat = game_state["seat_to_act"]
    street = game_state["street"]

    n_raises_this_street = 0
    n_callers_this_street = 0
    n_raises_preflop = 0
    last_aggressor_seat = None
    has_been_raised = False
    pot_limped = False

    current_street_actions = []
    s = "preflop"
    for entry in action_log:
        act = entry.get("action", "")
        seat = entry.get("seat")
        if act == "deal":
            if s == "preflop":
                s = "flop"
            elif s == "flop":
                s = "turn"
            elif s == "turn":
                s = "river"
            continue

        if s == street:
            current_street_actions.append(entry)
            if act in ("raise", "all_in"):
                n_raises_this_street += 1
                last_aggressor_seat = seat
                if seat != my_seat:
                    has_been_raised = True
            elif act == "call":
                n_callers_this_street += 1

        if s == "preflop" and act in ("raise", "all_in"):
            n_raises_preflop += 1

    if street != "preflop" and n_raises_preflop == 0:
        pot_limped = True

    return {
        "n_raises_this_street": n_raises_this_street,
        "n_callers_this_street": n_callers_this_street,
        "n_raises_preflop": n_raises_preflop,
        "last_aggressor_seat": last_aggressor_seat,
        "has_been_raised": has_been_raised,
        "pot_limped": pot_limped,
    }


def make_raise(target, stack, bet_this_street, min_raise):
    """Create a raise action, snapping to min_raise and handling all-in."""
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def size_bet(pot, fraction, bet_this_street):
    """Calculate bet target as fraction of pot."""
    return int(pot * fraction) + bet_this_street


def effective_stack(game_state):
    """Smallest non-zero stack among active players including us."""
    stacks = [game_state["your_stack"]]
    for p in game_state["players"]:
        if not p["is_folded"] and not p["is_all_in"] and p["seat"] != game_state["seat_to_act"]:
            if p["stack"] > 0:
                stacks.append(p["stack"])
    return min(stacks) if stacks else game_state["your_stack"]


def count_opponents(game_state):
    return max(1, sum(
        1 for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
    ))


def mixed_action(actions_with_freq):
    """
    Choose an action based on frequency weights.
    actions_with_freq: list of (action_dict, frequency)
    Frequencies don't need to sum to 1, they'll be normalized.
    """
    total = sum(f for _, f in actions_with_freq)
    if total <= 0:
        return actions_with_freq[0][0]
    r = random.random() * total
    cumulative = 0
    for action, freq in actions_with_freq:
        cumulative += freq
        if r <= cumulative:
            return action
    return actions_with_freq[-1][0]


def implied_odds_bonus(game_state, hand_cat, street):
    """Estimate implied odds bonus for draws."""
    if street == "river":
        return 0.0

    eff = effective_stack(game_state)
    pot = game_state["pot"]

    implied_ratio = min(eff / max(pot, 1), 6.0)

    bonuses = {
        "combo_draw": 0.12,
        "flush_draw_gutshot": 0.10,
        "flush_draw": 0.07,
        "oesd": 0.06,
        "gutshot": 0.03,
    }

    base = bonuses.get(hand_cat, 0.0)
    return base * min(implied_ratio / 3.0, 1.5)


def spr_commitment(spr, equity, hand_cat):
    """
    Determine commitment level based on stack-to-pot ratio.
    Returns: 'commit' (willing to go all-in), 'cautious', or 'fold_pressure'
    """
    if spr < 2:
        if equity > 0.45 or hand_cat in ("nuts", "monster", "strong"):
            return "commit"
        if equity > 0.35 or hand_cat in ("top_pair_good_kicker",):
            return "cautious"
        return "fold_pressure"

    if spr < 4:
        if equity > 0.58 or hand_cat in ("nuts", "monster"):
            return "commit"
        if equity > 0.45 or hand_cat in ("strong", "top_pair_good_kicker"):
            return "cautious"
        return "fold_pressure"

    if spr < 8:
        if equity > 0.68 or hand_cat in ("nuts", "monster"):
            return "commit"
        if equity > 0.52:
            return "cautious"
        return "fold_pressure"

    if equity > 0.78 or hand_cat == "nuts":
        return "commit"
    if equity > 0.60 or hand_cat == "monster":
        return "cautious"
    return "fold_pressure"


def preflop_decide(game_state):
    global _pfr_this_hand, _was_aggressor

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = PREFLOP_TIERS.get(hand, 0.08)

    position = get_position(game_state["seat_to_act"], game_state["players"])
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    current_bet = game_state["current_bet"]
    bet_this_street = game_state["your_bet_this_street"]
    bb = BIG_BLIND

    n_active = sum(1 for p in game_state["players"]
                   if not p["is_folded"] and p["stack"] >= 0)
    is_hu = n_active <= 2

    facing_raise = current_bet > bb
    facing_3bet = current_bet > 3 * bb
    facing_4bet = current_bet > 8 * bb
    facing_5bet = current_bet > 20 * bb

    table = get_table_profile(game_state)
    action_info = analyze_action_this_hand(game_state)
    n_behind = get_num_players_behind(game_state["seat_to_act"], game_state["players"])

    bb_depth = stack / bb

    _pfr_this_hand = False
    _was_aggressor = False

    if bb_depth < 12:
        push_threshold = 0.48
        if is_hu:
            push_threshold = 0.28
        elif position == "late":
            push_threshold = 0.38
        elif position == "middle":
            push_threshold = 0.46

        if table["confident"] and table["avg_agg"] > 0.35:
            push_threshold += 0.05

        if tier >= push_threshold:
            _pfr_this_hand = True
            _was_aggressor = True
            return {"action": "all_in"}

        if facing_raise and tier >= 0.82:
            return {"action": "all_in"}

        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if is_hu:
        return _preflop_hu(game_state, hand, tier, position, table)


    pos_bonus = {"early": -0.12, "middle": 0.0, "late": 0.14}
    adj_tier = tier + pos_bonus.get(position, 0.0)

    if table["confident"]:
        if table["avg_fold"] > 0.50 and position == "late":
            adj_tier += 0.08 * table["confident"]
        if table["dominant_style"] == "nit" and position in ("middle", "late"):
            adj_tier += 0.06 * table["confident"]

    if facing_5bet:
        if tier >= 0.98:
            return {"action": "all_in"}
        return {"action": "fold"}

    if facing_4bet:
        if tier >= 0.95:
            _pfr_this_hand = True
            _was_aggressor = True
            return {"action": "all_in"}
        if tier >= 0.86:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            _pfr_this_hand = True
            _was_aggressor = True
            return make_raise(int(current_bet * 2.3), stack, bet_this_street, min_raise)
        if tier >= 0.76:
            four_bet = make_raise(int(current_bet * 2.3), stack, bet_this_street, min_raise)
            return mixed_action([
                (four_bet, 0.25),
                ({"action": "call"}, 0.75),
            ])
        if tier >= 0.64:
            if position in ("late", "middle"):
                return {"action": "call"}
            return mixed_action([
                ({"action": "call"}, 0.40),
                ({"action": "fold"}, 0.60),
            ])
        if tier >= 0.48 and position == "late":
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.20:
                return {"action": "call"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.86:
            _pfr_this_hand = True
            _was_aggressor = True
            return make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)
        if tier >= 0.76:
            three_bet = make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)
            return mixed_action([
                (three_bet, 0.35),
                ({"action": "call"}, 0.65),
            ])
        if tier >= 0.56:
            if position == "late":
                return {"action": "call"}
            return mixed_action([
                (make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise), 0.15),
                ({"action": "call"}, 0.45),
                ({"action": "fold"}, 0.40),
            ])
        if tier >= 0.38:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.16 and position == "late":
                return {"action": "call"}
            if pot_odds < 0.12 and position == "middle":
                return {"action": "call"}
            return {"action": "fold"}
        if (tier >= 0.28 and position == "late"
                and hand.endswith("s") and random.random() < 0.10):
            _pfr_this_hand = True
            _was_aggressor = True
            return make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}


    if adj_tier >= 0.82:
        _pfr_this_hand = True
        _was_aggressor = True
        open_size = max(min_raise, int(2.5 * bb + bb * (0.5 * max(0, action_info["n_callers_this_street"]))))
        return make_raise(open_size, stack, bet_this_street, min_raise)

    if adj_tier >= 0.56:
        _pfr_this_hand = True
        _was_aggressor = True
        open_size = max(min_raise, int(2.3 * bb))
        return make_raise(open_size, stack, bet_this_street, min_raise)

    if adj_tier >= 0.38:
        if position in ("middle", "late"):
            _pfr_this_hand = True
            _was_aggressor = True
            open_size = max(min_raise, int(2.2 * bb))
            return make_raise(open_size, stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if adj_tier >= 0.28 and position == "late":
        steal = make_raise(max(min_raise, int(2.2 * bb)), stack, bet_this_street, min_raise)
        return mixed_action([
            (steal, 0.55),
            ({"action": "fold"} if not game_state["can_check"] else {"action": "check"}, 0.45),
        ])

    if game_state["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_hu(game_state, hand, tier, position, table):
    """Heads-up preflop strategy."""
    global _pfr_this_hand, _was_aggressor

    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    current_bet = game_state["current_bet"]
    bet_this_street = game_state["your_bet_this_street"]
    bb = BIG_BLIND

    facing_raise = current_bet > bb
    facing_3bet = current_bet > 3 * bb
    facing_4bet = current_bet > 8 * bb


    if facing_4bet:
        if tier >= 0.90:
            return {"action": "all_in"}
        if tier >= 0.76:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.86:
            _pfr_this_hand = True
            _was_aggressor = True
            return make_raise(int(current_bet * 2.3), stack, bet_this_street, min_raise)
        if tier >= 0.56:
            return {"action": "call"}
        if tier >= 0.38:
            return mixed_action([
                ({"action": "call"}, 0.35),
                ({"action": "fold"}, 0.65),
            ])
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.82:
            _pfr_this_hand = True
            _was_aggressor = True
            return make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)
        if tier >= 0.56:
            three_bet = make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)
            return mixed_action([
                (three_bet, 0.30),
                ({"action": "call"}, 0.70),
            ])
        if tier >= 0.28:
            return {"action": "call"}
        if tier >= 0.15:
            return mixed_action([
                ({"action": "call"}, 0.40),
                ({"action": "fold"}, 0.60),
            ])
        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= bb // 2:
            return {"action": "call"}
        return {"action": "fold"}

    if tier >= 0.18:
        _pfr_this_hand = True
        _was_aggressor = True
        return make_raise(max(min_raise, int(2.5 * bb)), stack, bet_this_street, min_raise)

    return mixed_action([
        (make_raise(max(min_raise, int(2.5 * bb)), stack, bet_this_street, min_raise), 0.40),
        ({"action": "call"} if owed > 0 else {"action": "check"}, 0.60),
    ])


def postflop_decide(game_state):
    global _cbet_made_this_hand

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

    n_opp = count_opponents(game_state)
    is_multiway = n_opp >= 3
    eff = effective_stack(game_state)
    spr = eff / pot if pot > 0 else 100
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0

    if street == "river":
        samples = 3000
    elif street == "turn":
        samples = 2500
    else:
        samples = 2000
    if n_opp >= 3:
        samples = max(1200, samples - 600)
    if n_opp >= 4:
        samples = max(800, samples - 400)

    equity = monte_carlo_equity(cards, board, n_opp, samples)
    hand_cat = categorize_hand(cards, board)
    tex = analyze_board(board)
    table = get_table_profile(game_state)
    action_info = analyze_action_this_hand(game_state)
    commitment = spr_commitment(spr, equity, hand_cat)

    impl_bonus = implied_odds_bonus(game_state, hand_cat, street)
    adj_equity = equity + impl_bonus

    bluff_mult = 1.0
    value_mult = 1.0
    call_bonus = 0.0

    if table["confident"]:
        conf = min(1.0, table["n_profiled"] / 3.0)

        if table["dominant_style"] == "calling_station":
            bluff_mult = max(0.2, 1.0 - 0.6 * conf)
            value_mult = 1.0 + 0.3 * conf
        elif table["dominant_style"] == "nit":
            bluff_mult = 1.0 + 0.5 * conf
            value_mult = max(0.8, 1.0 - 0.15 * conf)
        elif table["dominant_style"] == "lag":
            bluff_mult = max(0.5, 1.0 - 0.3 * conf)
            call_bonus = 0.06 * conf
            value_mult = 1.0 + 0.15 * conf
        elif table["dominant_style"] == "tag":
            bluff_mult = max(0.6, 1.0 - 0.2 * conf)

        if table["avg_fold_to_cbet"] > 0.55:
            bluff_mult += 0.3 * conf

    opp_profile = None
    if n_opp == 1:
        for p in game_state["players"]:
            if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]:
                opp_profile = get_opponent_profile(p.get("bot_id"))
                break

        if opp_profile and opp_profile["confidence"] > 0.3:
            c = opp_profile["confidence"]
            if opp_profile["style"] == "calling_station":
                bluff_mult *= max(0.2, 1.0 - 0.5 * c)
                value_mult *= 1.0 + 0.25 * c
            elif opp_profile["fold_freq"] > 0.50:
                bluff_mult *= 1.0 + 0.4 * c
            elif opp_profile["agg_freq"] > 0.40:
                call_bonus += 0.05 * c

    if hand_cat == "nuts":
        return _play_nuts(game_state, equity, pot, stack, owed, min_raise,
                          bet_this_street, can_check, position, street, spr,
                          n_opp, tex, value_mult)

    if hand_cat == "monster" or equity > 0.85:
        return _play_monster(game_state, equity, pot, stack, owed, min_raise,
                             bet_this_street, can_check, position, street, spr,
                             n_opp, tex, value_mult, commitment)

    if hand_cat in ("strong", "top_pair_good_kicker") or equity > 0.68:
        return _play_strong(game_state, equity, pot, stack, owed, min_raise,
                            bet_this_street, can_check, position, street, spr,
                            n_opp, tex, pot_odds, call_bonus, value_mult,
                            commitment)

    if hand_cat in ("top_pair", "overpair") or (equity > 0.55 and not hand_cat.endswith("draw")):
        return _play_top_pair(game_state, equity, pot, stack, owed, min_raise,
                              bet_this_street, can_check, position, street, spr,
                              n_opp, tex, pot_odds, call_bonus, value_mult,
                              bluff_mult, hand_cat)

    if hand_cat in ("combo_draw", "flush_draw_gutshot", "flush_draw", "oesd", "gutshot"):
        return _play_draw(game_state, equity, adj_equity, hand_cat, pot, stack,
                          owed, min_raise, bet_this_street, can_check, position,
                          street, spr, n_opp, tex, pot_odds, call_bonus,
                          bluff_mult, commitment)

    if hand_cat in ("second_pair", "weak_pair", "underpair"):
        return _play_weak_made(game_state, equity, hand_cat, pot, stack, owed,
                               min_raise, bet_this_street, can_check, position,
                               street, n_opp, tex, pot_odds, call_bonus,
                               value_mult)

    if hand_cat in ("two_overcards", "one_overcard"):
        return _play_overcards(game_state, equity, hand_cat, pot, stack, owed,
                               min_raise, bet_this_street, can_check, position,
                               street, n_opp, tex, pot_odds, bluff_mult)

    return _play_nothing(game_state, equity, pot, stack, owed, min_raise,
                         bet_this_street, can_check, position, street, n_opp,
                         tex, pot_odds, bluff_mult, call_bonus)


def _play_nuts(gs, equity, pot, stack, owed, min_raise, bts, can_check,
               position, street, spr, n_opp, tex, value_mult):
    """Play the nuts: maximize value, trap sometimes."""
    if spr < 3:
        if owed > 0:
            return {"action": "all_in"}
        return make_raise(size_bet(pot, 0.75, bts), stack, bts, min_raise)

    if can_check and street != "river" and not tex["wet"] and random.random() < 0.25:
        return {"action": "check"}

    if owed > 0:
        raise_target = int(owed + pot * 0.85 * value_mult) + bts
        return make_raise(raise_target, stack, bts, min_raise)

    sizing = 0.70 * value_mult
    if street == "river":
        sizing = 0.80 * value_mult
    if n_opp >= 3:
        sizing *= 1.1
    return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)


def _play_monster(gs, equity, pot, stack, owed, min_raise, bts, can_check,
                  position, street, spr, n_opp, tex, value_mult, commitment):
    """Play monster hands: strong value betting, occasional traps."""
    if commitment == "commit" and owed > 0:
        return {"action": "all_in"}

    if (can_check and position == "late" and not tex["wet"]
            and street != "river" and n_opp <= 2 and random.random() < 0.15):
        return {"action": "check"}

    if owed > 0:
        if spr < 3.5:
            return {"action": "all_in"}
        raise_target = int(owed + pot * 0.80 * value_mult) + bts
        return make_raise(raise_target, stack, bts, min_raise)

    if street == "river":
        sizing = 0.75 * value_mult
    elif tex["wet"]:
        sizing = 0.70 * value_mult
    else:
        sizing = 0.60 * value_mult
    return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)


def _play_strong(gs, equity, pot, stack, owed, min_raise, bts, can_check,
                 position, street, spr, n_opp, tex, pot_odds, call_bonus,
                 value_mult, commitment):
    """Play strong hands: value bet, protect, raise for value."""
    if commitment == "commit" and owed > 0 and equity > 0.60:
        return {"action": "all_in"}

    if can_check:
        if tex["wet"] and n_opp <= 2:
            sizing = 0.60 * value_mult
        elif n_opp >= 3:
            sizing = 0.55 * value_mult
        else:
            sizing = 0.50 * value_mult
        return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)

    if equity + call_bonus > pot_odds + 0.05:
        if equity > 0.75 and spr < 4 and n_opp <= 2:
            return make_raise(int(owed + pot * 0.70) + bts, stack, bts, min_raise)
        if equity > 0.78 and random.random() < 0.25:
            return make_raise(int(owed + pot * 0.65) + bts, stack, bts, min_raise)
        return {"action": "call"}

    if equity + call_bonus > pot_odds - 0.02:
        if position == "late" or n_opp == 1:
            return {"action": "call"}
        return mixed_action([
            ({"action": "call"}, 0.50),
            ({"action": "fold"}, 0.50),
        ])

    return {"action": "fold"}


def _play_top_pair(gs, equity, pot, stack, owed, min_raise, bts, can_check,
                   position, street, spr, n_opp, tex, pot_odds, call_bonus,
                   value_mult, bluff_mult, hand_cat):
    """Play top pair / overpair: value bet thinly, control pot size."""
    if can_check:
        if _was_aggressor and street == "flop":
            if tex["monotone"]:
                cbet_freq = 0.40
                sizing = 0.33
            elif tex["wet"]:
                cbet_freq = 0.55
                sizing = 0.50
            else:
                cbet_freq = 0.70
                sizing = 0.45

            if n_opp >= 3:
                cbet_freq *= 0.65

            if equity > 0.50 or random.random() < cbet_freq:
                return make_raise(size_bet(pot, sizing * value_mult, bts), stack, bts, min_raise)
            return {"action": "check"}

        if equity > 0.52 and (position == "late" or n_opp == 1):
            sizing = 0.45 if street == "turn" else 0.50
            return mixed_action([
                (make_raise(size_bet(pot, sizing * value_mult, bts), stack, bts, min_raise), 0.65),
                ({"action": "check"}, 0.35),
            ])

        if position in ("early", "middle"):
            return mixed_action([
                (make_raise(size_bet(pot, 0.40 * value_mult, bts), stack, bts, min_raise), 0.35),
                ({"action": "check"}, 0.65),
            ])

        return {"action": "check"}

    if equity + call_bonus > pot_odds + 0.04:
        if hand_cat == "overpair" and not tex["wet"] and random.random() < 0.15:
            return make_raise(int(owed + pot * 0.55) + bts, stack, bts, min_raise)
        return {"action": "call"}

    if equity + call_bonus > pot_odds - 0.03:
        if street == "river":
            return mixed_action([
                ({"action": "call"}, 0.35),
                ({"action": "fold"}, 0.65),
            ])
        if position == "late":
            return {"action": "call"}
        return mixed_action([
            ({"action": "call"}, 0.40),
            ({"action": "fold"}, 0.60),
        ])

    return {"action": "fold"}


def _play_draw(gs, equity, adj_equity, hand_cat, pot, stack, owed, min_raise,
               bts, can_check, position, street, spr, n_opp, tex, pot_odds,
               call_bonus, bluff_mult, commitment):
    """Play draws: semi-bluff, use implied odds, mix strategies."""

    if street == "river":
        if can_check:
            if n_opp <= 2 and random.random() < 0.18 * bluff_mult:
                return make_raise(size_bet(pot, 0.65, bts), stack, bts, min_raise)
            return {"action": "check"}
        if equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    semi_bluff_base = {
        "combo_draw": 0.65,
        "flush_draw_gutshot": 0.55,
        "flush_draw": 0.50,
        "oesd": 0.45,
        "gutshot": 0.25,
    }

    base_freq = semi_bluff_base.get(hand_cat, 0.30) * bluff_mult

    if position == "late":
        base_freq += 0.10
    if n_opp >= 3:
        base_freq *= 0.50
    if street == "turn":
        base_freq *= 0.80

    if can_check:
        if random.random() < base_freq:
            sizing = 0.55 if hand_cat in ("combo_draw", "flush_draw_gutshot") else 0.45
            return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)
        return {"action": "check"}

    if adj_equity + call_bonus > pot_odds:
        if (hand_cat in ("combo_draw", "flush_draw_gutshot")
                and n_opp <= 2 and random.random() < 0.30 * bluff_mult):
            raise_target = int(owed + pot * 0.70) + bts
            return make_raise(raise_target, stack, bts, min_raise)
        return {"action": "call"}

    if adj_equity + call_bonus > pot_odds - 0.05:
        if commitment != "fold_pressure" and spr > 3:
            return {"action": "call"}

    if hand_cat in ("combo_draw", "flush_draw_gutshot") and owed < pot * 0.5:
        return {"action": "call"}

    return {"action": "fold"}


def _play_weak_made(gs, equity, hand_cat, pot, stack, owed, min_raise, bts,
                    can_check, position, street, n_opp, tex, pot_odds,
                    call_bonus, value_mult):
    """Play weak made hands: showdown value, pot control."""
    if can_check:
        if not tex["wet"] and n_opp == 1 and equity > 0.50 and position == "late":
            if hand_cat == "second_pair":
                return mixed_action([
                    (make_raise(size_bet(pot, 0.33 * value_mult, bts), stack, bts, min_raise), 0.40),
                    ({"action": "check"}, 0.60),
                ])
            return {"action": "check"}
        return {"action": "check"}

    if equity + call_bonus > pot_odds:
        return {"action": "call"}

    if hand_cat == "second_pair" and equity + call_bonus > pot_odds - 0.06:
        if street != "river" or n_opp == 1:
            return mixed_action([
                ({"action": "call"}, 0.40),
                ({"action": "fold"}, 0.60),
            ])

    return {"action": "fold"}


def _play_overcards(gs, equity, hand_cat, pot, stack, owed, min_raise, bts,
                    can_check, position, street, n_opp, tex, pot_odds,
                    bluff_mult):
    """Play overcards: c-bet bluff, give up when check-raised."""
    if can_check:
        if _was_aggressor and street == "flop" and n_opp <= 2:
            cbet_freq = 0.50 * bluff_mult
            if hand_cat == "two_overcards":
                cbet_freq += 0.10
            if tex["wet"]:
                cbet_freq *= 0.70
            if random.random() < cbet_freq:
                sizing = 0.38 if tex["wet"] else 0.33
                return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)

        if (street == "turn" and position == "late" and n_opp == 1
                and random.random() < 0.15 * bluff_mult):
            return make_raise(size_bet(pot, 0.40, bts), stack, bts, min_raise)

        return {"action": "check"}

    if equity > pot_odds:
        return {"action": "call"}

    if street == "flop" and hand_cat == "two_overcards" and owed < pot * 0.4:
        return mixed_action([
            ({"action": "call"}, 0.35),
            ({"action": "fold"}, 0.65),
        ])

    return {"action": "fold"}


def _play_nothing(gs, equity, pot, stack, owed, min_raise, bts, can_check,
                  position, street, n_opp, tex, pot_odds, bluff_mult,
                  call_bonus):
    """Play air: c-bet bluff, float, give up."""
    if can_check:
        if _was_aggressor and street == "flop" and n_opp <= 2:
            cbet_freq = 0.45 * bluff_mult
            if tex["wet"]:
                cbet_freq *= 0.60
            if n_opp >= 2:
                cbet_freq *= 0.55
            if tex["high"] and not tex["wet"]:
                cbet_freq += 0.15

            if random.random() < cbet_freq:
                sizing = 0.33 if not tex["wet"] else 0.40
                return make_raise(size_bet(pot, sizing, bts), stack, bts, min_raise)

        if (_was_aggressor and street == "turn" and n_opp == 1
                and position == "late" and random.random() < 0.20 * bluff_mult):
            return make_raise(size_bet(pot, 0.45, bts), stack, bts, min_raise)

        if (street == "river" and position == "late" and n_opp == 1
                and random.random() < 0.10 * bluff_mult):
            return make_raise(size_bet(pot, 0.60, bts), stack, bts, min_raise)

        return {"action": "check"}

    if equity + call_bonus > pot_odds:
        return {"action": "call"}

    if (street == "flop" and position == "late" and n_opp == 1
            and owed < pot * 0.30 and random.random() < 0.10):
        return {"action": "call"}

    return {"action": "fold"}


def decide(game_state):
    """Main entry point. Must return within 2 seconds."""
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        update_tracking(game_state)

        if game_state["street"] == "preflop":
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
