# goku

import random
import time as _time
import eval7
from collections import defaultdict

# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}  # A=0, K=1, ..., 2=12
RANK_NUM = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
            "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}

BB = 100
SB = 50
STARTING_STACK = 10000

# ═══════════════════════════════════════════════════════════════════════════════
# PREFLOP HAND RANKINGS — GTO-approximated 6-max ranges
# ═══════════════════════════════════════════════════════════════════════════════

# Score 0.0 to 1.0 — higher is stronger
HAND_TIERS = {}

def _init_tiers():
    tiers = [
        # Tier 1: Premium (always 3bet/4bet)
        (1.00, ["AA"]),
        (0.97, ["KK"]),
        (0.94, ["QQ"]),
        (0.91, ["AKs"]),
        (0.88, ["JJ"]),
        (0.85, ["AKo"]),
        # Tier 2: Strong (open raise, 3bet good spots)
        (0.82, ["TT", "AQs"]),
        (0.79, ["AJs", "KQs"]),
        (0.76, ["99", "AQo"]),
        (0.73, ["ATs", "KJs", "QJs"]),
        # Tier 3: Good (open, call 3bets sometimes)
        (0.70, ["88", "KTs", "QTs", "JTs"]),
        (0.67, ["AJo", "A9s", "KQo"]),
        (0.64, ["77", "A8s", "K9s", "T9s"]),
        (0.61, ["A7s", "A5s", "KJo", "QJo"]),
        # Tier 4: Playable (position-dependent opens)
        (0.58, ["66", "A6s", "A4s", "98s", "87s"]),
        (0.55, ["55", "A3s", "A2s", "76s", "KTo"]),
        (0.52, ["44", "K8s", "Q9s", "J9s", "T8s", "65s"]),
        (0.49, ["33", "22", "K7s", "K6s", "97s", "86s", "75s", "54s"]),
        # Tier 5: Marginal (steal/defend only)
        (0.43, ["ATo", "QTo", "JTo", "K5s", "K4s", "K3s", "K2s"]),
        (0.37, ["Q8s", "J8s", "T7s", "96s", "85s", "74s", "64s", "53s"]),
        (0.31, ["A9o", "A8o", "Q7s", "Q6s", "43s"]),
        (0.25, ["A7o", "A6o", "A5o", "K9o", "J7s", "T6s", "95s", "84s", "63s", "52s"]),
        (0.19, ["A4o", "A3o", "A2o", "K8o", "Q9o", "J9o", "T9o"]),
        (0.13, ["K7o", "K6o", "Q8o", "J8o", "T8o", "98o", "87o", "76o", "65o"]),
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


# ═══════════════════════════════════════════════════════════════════════════════
# POSITION
# ═══════════════════════════════════════════════════════════════════════════════

def get_position_label(seat, players):
    """Return position category: 'early', 'middle', 'late', 'blinds'."""
    active = [p["seat"] for p in players if not p["is_folded"] and p["stack"] >= 0 and p["state"] != "busted"]
    n = len(active)
    if n <= 2:
        return "late"
    if seat not in active:
        return "middle"
    idx = active.index(seat)
    frac = idx / max(n - 1, 1)
    if frac <= 0.20:
        return "blinds"
    if frac <= 0.45:
        return "early"
    if frac <= 0.70:
        return "middle"
    return "late"


def is_in_position(seat, players):
    """True if we act last among non-folded players."""
    active = [p["seat"] for p in players if not p["is_folded"] and p["state"] != "busted"]
    if not active or seat not in active:
        return False
    return active[-1] == seat


# ═══════════════════════════════════════════════════════════════════════════════
# MONTE CARLO EQUITY ENGINE
# ═══════════════════════════════════════════════════════════════════════════════

def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000,
                       time_budget=0.10):
    """Estimate hand equity via Monte Carlo simulation.

    Self-limiting: stops early if `time_budget` seconds elapse, returning the
    estimate from whatever samples completed. This makes the call incapable of
    causing a 2s action timeout no matter how slow eval7 is on the grader.
    """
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

    evaluate = eval7.evaluate
    sample = random.sample
    deadline = _time.monotonic() + time_budget

    wins = 0.0
    ties = 0.0
    done = 0
    for s in range(n_samples):
        # Draw only the cards we need (board runout + opponent hands), distinct.
        drawn = sample(live, cards_needed_total)
        full_board = bd + drawn[:cards_needed_board]
        my_score = evaluate(my + full_board)
        idx = cards_needed_board
        beaten = True
        tied = False
        for _ in range(n_opponents):
            opp_score = evaluate(drawn[idx:idx + 2] + full_board)
            if opp_score > my_score:
                beaten = False
                tied = False
                break
            elif opp_score == my_score:
                tied = True
            idx += 2
        if beaten and not tied:
            wins += 1.0
        elif beaten and tied:
            ties += 1.0
        done = s + 1
        # Check the clock often. monotonic() is ~60ns so this is <1% overhead
        # when eval7 is fast, and it bounds the overshoot tightly if eval7 is
        # pathologically slow on the grader (the case the budget protects).
        if (done & 15) == 0 and _time.monotonic() > deadline:
            break
    if done == 0:
        return 0.5
    return (wins + ties * 0.5) / done


def quick_preflop_equity(tier, n_opponents):
    """Fast preflop equity estimate without simulation."""
    # Approximate equity based on hand tier and opponents
    base = 0.30 + tier * 0.55  # tier 1.0 -> ~85%, tier 0 -> ~30%
    # Discount for more opponents
    discount = 1.0 - (n_opponents - 1) * 0.06
    return max(0.05, min(0.95, base * discount))


# ═══════════════════════════════════════════════════════════════════════════════
# BOARD TEXTURE ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

def board_texture(board):
    """Categorize board texture. Returns dict of features."""
    if not board:
        return {"wet": False, "dry": True, "monotone": False, "paired": False,
                "trips_board": False, "connected": False, "high": False, "low": False,
                "flush_possible": False, "straight_possible": False}

    ranks = [RANK_NUM[c[0]] for c in board]
    suits = [c[1] for c in board]
    suit_counts = defaultdict(int)
    for s in suits:
        suit_counts[s] += 1
    rank_counts = defaultdict(int)
    for r in ranks:
        rank_counts[r] += 1

    monotone = max(suit_counts.values()) >= 3
    flush_possible = max(suit_counts.values()) >= 3
    flush_draw_heavy = max(suit_counts.values()) >= 2 and len(board) <= 4
    paired = max(rank_counts.values()) >= 2
    trips_board = max(rank_counts.values()) >= 3

    sorted_ranks = sorted(set(ranks))
    connected = False
    for i in range(len(sorted_ranks) - 1):
        if sorted_ranks[i + 1] - sorted_ranks[i] <= 2:
            connected = True
            break

    # Check straight possibility
    straight_possible = False
    all_r = sorted(set(ranks))
    if 14 in all_r:
        all_r.append(1)  # ace low
    for start in range(1, 11):
        window = set(range(start, start + 5))
        if len(set(all_r) & window) >= 3:
            straight_possible = True
            break

    avg_rank = sum(ranks) / len(ranks)
    high = avg_rank >= 10
    low = avg_rank <= 7

    wet = (connected and flush_draw_heavy) or monotone or (connected and not paired)
    dry = not wet

    return {
        "wet": wet, "dry": dry, "monotone": monotone, "paired": paired,
        "trips_board": trips_board, "connected": connected, "high": high,
        "low": low, "flush_possible": flush_possible,
        "straight_possible": straight_possible,
        "flush_draw_heavy": flush_draw_heavy,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# DRAW DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def detect_draws(my_cards, board):
    """Detect flush draws, straight draws, combo draws."""
    result = {"flush_draw": False, "oesd": False, "gutshot": False,
              "combo_draw": False, "made_flush": False, "made_straight": False,
              "overcards": 0, "top_pair": False, "overpair": False,
              "two_pair_plus": False, "set": False}

    if not board:
        return result

    my_ranks = [RANK_NUM[c[0]] for c in my_cards]
    my_suits = [c[1] for c in my_cards]
    board_ranks = [RANK_NUM[c[0]] for c in board]
    board_suits = [c[1] for c in board]
    all_ranks = my_ranks + board_ranks
    all_suits = my_suits + board_suits

    # Flush detection
    suit_counts = defaultdict(int)
    for s in all_suits:
        suit_counts[s] += 1
    for s in my_suits:
        if suit_counts[s] >= 5:
            result["made_flush"] = True
        elif suit_counts[s] == 4 and len(board) < 5:
            result["flush_draw"] = True

    # Straight detection
    unique_ranks = sorted(set(all_ranks))
    if 14 in unique_ranks:
        unique_ranks.append(1)
    unique_ranks = sorted(set(unique_ranks))

    my_rank_set = set(my_ranks)
    if 14 in my_rank_set:
        my_rank_set.add(1)

    for start in range(1, 11):
        window = set(range(start, start + 5))
        hits = set(unique_ranks) & window
        if len(hits) == 5:
            result["made_straight"] = True
        elif len(hits) == 4 and len(board) < 5:
            # Check if we contribute to the draw
            if my_rank_set & window:
                missing = window - set(unique_ranks)
                if not missing:
                    continue
                gap = missing.pop()
                # OESD: missing card is at the ends
                ends = {start, start + 4}
                if gap in ends:
                    result["oesd"] = True
                else:
                    result["gutshot"] = True

    result["combo_draw"] = result["flush_draw"] and (result["oesd"] or result["gutshot"])

    # Pair/set detection
    board_max = max(board_ranks)
    for r in my_ranks:
        if r > board_max:
            result["overcards"] += 1
        if r == board_max:
            result["top_pair"] = True

    # Overpair
    if my_ranks[0] == my_ranks[1] and my_ranks[0] > board_max:
        result["overpair"] = True

    # Set
    for r in my_ranks:
        if board_ranks.count(r) >= 1 and my_ranks.count(r) >= 2:
            result["set"] = True
        if board_ranks.count(r) >= 2:
            result["set"] = True  # trips using one card

    # Two pair+ using eval7
    try:
        all_cards = [eval7.Card(c) for c in my_cards + board]
        if len(all_cards) >= 5:
            score = eval7.evaluate(all_cards)
            hand_type = score >> 24  # rough hand category
            # eval7: higher score = better hand
            # Two pair or better typically has high scores
            # We'll use a simpler check
            rank_c = defaultdict(int)
            for c in my_cards + board:
                rank_c[c[0]] += 1
            pairs = sum(1 for v in rank_c.values() if v >= 2)
            trips = sum(1 for v in rank_c.values() if v >= 3)
            if pairs >= 2 or trips >= 1:
                # Check that our cards contribute
                for r in my_ranks:
                    rchar = [c[0] for c in my_cards + board]
                    if rchar.count(my_cards[0][0]) >= 2 or rchar.count(my_cards[1][0]) >= 2:
                        result["two_pair_plus"] = True
                        break
    except Exception:
        pass

    return result


# ═══════════════════════════════════════════════════════════════════════════════
# OPPONENT MODELING
# ═══════════════════════════════════════════════════════════════════════════════

_opp_stats = {}  # bot_id -> stats dict
_hand_tracker = {}  # hand_id -> set of processed action indices
_seen_showdowns = {}  # bot_id -> list of (hand_tier, street_reached)
_last_hand_id = None
_hands_played = 0


def _default_stats():
    return {
        "hands_seen": 0,
        "vpip_count": 0,  # voluntarily put money in pot
        "pfr_count": 0,   # preflop raise
        "total_raises": 0,
        "total_calls": 0,
        "total_folds": 0,
        "total_bets": 0,
        "cbet_opportunities": 0,
        "cbet_made": 0,
        "fold_to_cbet": 0,
        "cbet_faced": 0,
        "three_bet_count": 0,
        "fold_to_3bet": 0,
        "three_bet_faced": 0,
        "went_to_showdown": 0,
        "postflop_raises": 0,
        "postflop_calls": 0,
        "postflop_folds": 0,
        "check_raise_count": 0,
        "river_bets": 0,
        "river_calls": 0,
    }


def _get_stats(bot_id):
    if bot_id not in _opp_stats:
        _opp_stats[bot_id] = _default_stats()
    return _opp_stats[bot_id]


def update_opponent_model(game_state):
    """Track opponent statistics from action log."""
    global _last_hand_id, _hands_played

    hand_id = game_state.get("hand_id", "")
    my_seat = game_state["seat_to_act"]
    my_bot_id = None
    for p in game_state["players"]:
        if p["seat"] == my_seat:
            my_bot_id = p.get("bot_id")
            break

    if hand_id != _last_hand_id:
        _last_hand_id = hand_id
        _hands_played += 1
        # Increment hands_seen for all active opponents
        for p in game_state["players"]:
            bid = p.get("bot_id")
            if bid and bid != my_bot_id and p["state"] != "busted":
                stats = _get_stats(bid)
                stats["hands_seen"] += 1

    if hand_id not in _hand_tracker:
        _hand_tracker[hand_id] = set()

    action_log = game_state.get("action_log", [])
    processed = _hand_tracker[hand_id]

    # Track preflop raiser for cbet detection
    pfr_seat = None
    has_preflop_raise = False
    flop_first_action_by_pfr = None

    for i, entry in enumerate(action_log):
        seat = entry.get("seat")
        action = entry.get("action", "")
        street = entry.get("street", "")

        if street == "preflop" and action in ("raise", "all_in"):
            pfr_seat = seat
            has_preflop_raise = True

        if i in processed:
            continue
        processed.add(i)

        bot_id = None
        for p in game_state["players"]:
            if p["seat"] == seat:
                bot_id = p.get("bot_id")
                break

        if not bot_id or bot_id == my_bot_id:
            continue

        stats = _get_stats(bot_id)

        if street == "preflop":
            if action in ("raise", "all_in"):
                stats["pfr_count"] += 1
                stats["vpip_count"] += 1
                stats["total_raises"] += 1
                # Check if this is a 3bet
                prior_raises = sum(1 for j in range(i) if action_log[j].get("street") == "preflop"
                                   and action_log[j].get("action") in ("raise", "all_in"))
                if prior_raises >= 1:
                    stats["three_bet_count"] += 1
            elif action == "call":
                stats["vpip_count"] += 1
                stats["total_calls"] += 1
            elif action == "fold":
                stats["total_folds"] += 1
                # Check if facing 3bet
                prior_raises = sum(1 for j in range(i) if action_log[j].get("street") == "preflop"
                                   and action_log[j].get("action") in ("raise", "all_in"))
                if prior_raises >= 2:
                    stats["fold_to_3bet"] += 1
                    stats["three_bet_faced"] += 1
        else:
            # Postflop
            if action in ("raise", "all_in"):
                stats["postflop_raises"] += 1
                stats["total_raises"] += 1
                # Check-raise detection
                prior_checks = [j for j in range(i)
                                if action_log[j].get("street") == street
                                and action_log[j].get("seat") == seat
                                and action_log[j].get("action") == "check"]
                if prior_checks:
                    stats["check_raise_count"] += 1
            elif action == "call":
                stats["postflop_calls"] += 1
                stats["total_calls"] += 1
                if street == "river":
                    stats["river_calls"] += 1
            elif action == "fold":
                stats["postflop_folds"] += 1
                stats["total_folds"] += 1
            elif action == "bet" or (action == "raise" and street != "preflop"):
                stats["total_bets"] += 1
                if street == "river":
                    stats["river_bets"] += 1

            # Cbet tracking
            if street == "flop" and seat == pfr_seat:
                if action in ("raise", "all_in", "bet"):
                    stats["cbet_made"] += 1
                    stats["cbet_opportunities"] += 1

    # Clean old hands from tracker to prevent memory leak
    if len(_hand_tracker) > 50:
        old_keys = sorted(_hand_tracker.keys())[:-20]
        for k in old_keys:
            del _hand_tracker[k]


def get_opponent_profile(bot_id):
    """Get computed stats for an opponent."""
    stats = _get_stats(bot_id)
    h = max(stats["hands_seen"], 1)
    total_actions = stats["total_raises"] + stats["total_calls"] + stats["total_folds"]
    total_actions = max(total_actions, 1)
    postflop_actions = stats["postflop_raises"] + stats["postflop_calls"] + stats["postflop_folds"]
    postflop_actions = max(postflop_actions, 1)

    vpip = stats["vpip_count"] / h
    pfr = stats["pfr_count"] / h
    agg_factor = stats["total_raises"] / max(stats["total_calls"], 1)
    postflop_agg = stats["postflop_raises"] / max(stats["postflop_calls"], 1)
    fold_freq = stats["total_folds"] / total_actions
    cbet_freq = stats["cbet_made"] / max(stats["cbet_opportunities"], 1)
    fold_to_cbet = stats["fold_to_cbet"] / max(stats["cbet_faced"], 1)
    three_bet_freq = stats["three_bet_count"] / h
    fold_to_3bet = stats["fold_to_3bet"] / max(stats["three_bet_faced"], 1)
    wtsd = stats["went_to_showdown"] / h
    check_raise_freq = stats["check_raise_count"] / max(postflop_actions, 1)

    # Confidence based on sample size
    confidence = min(1.0, h / 40.0)

    return {
        "vpip": vpip, "pfr": pfr, "agg_factor": agg_factor,
        "postflop_agg": postflop_agg, "fold_freq": fold_freq,
        "cbet_freq": cbet_freq, "fold_to_cbet": fold_to_cbet,
        "three_bet_freq": three_bet_freq, "fold_to_3bet": fold_to_3bet,
        "wtsd": wtsd, "check_raise_freq": check_raise_freq,
        "confidence": confidence, "hands_seen": h,
    }


def get_table_profile(game_state):
    """Get aggregate table stats."""
    my_seat = game_state["seat_to_act"]
    profiles = []
    for p in game_state["players"]:
        if p["seat"] != my_seat and not p["is_folded"] and p["state"] != "busted":
            bid = p.get("bot_id")
            if bid:
                profiles.append(get_opponent_profile(bid))

    if not profiles:
        return {"avg_vpip": 0.35, "avg_agg": 1.5, "avg_fold": 0.40, "confidence": 0.0}

    return {
        "avg_vpip": sum(p["vpip"] for p in profiles) / len(profiles),
        "avg_agg": sum(p["agg_factor"] for p in profiles) / len(profiles),
        "avg_fold": sum(p["fold_freq"] for p in profiles) / len(profiles),
        "confidence": sum(p["confidence"] for p in profiles) / len(profiles),
    }


def get_villain_profile(game_state):
    """Get the primary villain's profile (most relevant opponent)."""
    my_seat = game_state["seat_to_act"]
    # Find the last aggressor or the opponent with most chips at risk
    best_bid = None
    best_bet = -1
    for p in game_state["players"]:
        if p["seat"] != my_seat and not p["is_folded"] and p["state"] != "busted":
            if p["bet_this_street"] > best_bet:
                best_bet = p["bet_this_street"]
                best_bid = p.get("bot_id")

    if best_bid:
        return get_opponent_profile(best_bid)
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# HAND STATE TRACKING
# ═══════════════════════════════════════════════════════════════════════════════

_hand_state = {
    "hand_id": None,
    "pfr_this_hand": False,
    "was_aggressor_preflop": False,
    "cbet_made_this_hand": False,
    "street_action_count": 0,
    "checked_this_street": False,
    "facing_donk_bet": False,
}


def _reset_hand_state(hand_id):
    _hand_state["hand_id"] = hand_id
    _hand_state["pfr_this_hand"] = False
    _hand_state["was_aggressor_preflop"] = False
    _hand_state["cbet_made_this_hand"] = False
    _hand_state["street_action_count"] = 0
    _hand_state["checked_this_street"] = False
    _hand_state["facing_donk_bet"] = False


def _analyze_action_log(game_state):
    """Analyze action log to determine hand context."""
    my_seat = game_state["seat_to_act"]
    action_log = game_state.get("action_log", [])
    street = game_state["street"]

    # Reconstruct street boundaries from action_log.
    # The log has no "street" field — we infer it: actions before the first
    # non-blind, non-raise sequence that resets are preflop.
    # Simpler: preflop actions are everything before community cards appear,
    # which means all actions up to the point where the game advances.
    # Since we can't tell from the log alone, use the count of community cards
    # at this point: if street is still "preflop", ALL actions are preflop.
    # If we're on flop+, preflop actions are those before the community cards.

    # Approximate: preflop = first N actions (blinds + up to n_players actions)
    # More robust: track based on action patterns
    last_pf_raiser = None
    pf_raise_count = 0
    n_players = len(game_state["players"])

    if street == "preflop":
        # All actions so far are preflop
        for entry in action_log:
            if entry.get("action") in ("raise", "all_in"):
                last_pf_raiser = entry.get("seat")
                pf_raise_count += 1
    else:
        # We're postflop — preflop actions are the ones before the flop.
        # Heuristic: preflop ends after the first complete betting round.
        # Count: blinds (2) + up to n_players voluntary actions.
        # More robust: preflop ends when we see a check after the BB or
        # when all raises are resolved. Use action count heuristic.
        preflop_max = 2 + n_players * 2  # generous upper bound
        for i, entry in enumerate(action_log[:preflop_max]):
            if entry.get("action") in ("raise", "all_in"):
                last_pf_raiser = entry.get("seat")
                pf_raise_count += 1

    _hand_state["was_aggressor_preflop"] = (last_pf_raiser == my_seat)
    _hand_state["pfr_this_hand"] = (last_pf_raiser == my_seat)

    # Count recent actions for this street (approximate: last few actions)
    _hand_state["street_action_count"] = len(action_log)

    # Did I check this street?
    for e in action_log[-n_players:]:
        if e.get("seat") == my_seat and e.get("action") == "check":
            _hand_state["checked_this_street"] = True

    # Facing donk bet?
    if street == "flop" and _hand_state["was_aggressor_preflop"]:
        for e in action_log[-n_players:]:
            if e.get("seat") != my_seat and e.get("action") in ("raise", "all_in"):
                _hand_state["facing_donk_bet"] = True

    return pf_raise_count


# ═══════════════════════════════════════════════════════════════════════════════
# RAISE / ACTION HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _make_raise(target, stack, bet_this_street, min_raise):
    """Create a raise action, snapping to min_raise and checking for all-in."""
    target = int(max(target, min_raise))
    remaining = stack + bet_this_street
    if target >= remaining:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def _bet_size(pot, fraction, bet_this_street, stack, min_raise):
    """Calculate bet size as fraction of pot."""
    target = int(pot * fraction) + bet_this_street
    return _make_raise(target, stack, bet_this_street, min_raise)


# ═══════════════════════════════════════════════════════════════════════════════
# SPR AND COMMITMENT
# ═══════════════════════════════════════════════════════════════════════════════

def calc_spr(stack, pot):
    """Stack-to-pot ratio."""
    if pot <= 0:
        return 100.0
    return stack / pot


def effective_stack(game_state):
    """Effective stack vs active opponents."""
    my_stack = game_state["your_stack"]
    opp_stacks = [p["stack"] for p in game_state["players"]
                  if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
                  and p["state"] != "busted"]
    if not opp_stacks:
        return my_stack
    return min(my_stack, max(opp_stacks))


def is_committed(stack, pot, bet_this_street):
    """Check if we're pot-committed."""
    total_invested = bet_this_street
    spr = stack / max(pot, 1)
    return spr < 1.5 or (total_invested > stack * 0.35)


# ═══════════════════════════════════════════════════════════════════════════════
# EXPLOITATION ADJUSTMENTS
# ═══════════════════════════════════════════════════════════════════════════════

def exploit_adjustment(game_state, base_action, equity, draws):
    """
    Confidence-weighted deviations from baseline based on opponent tendencies.
    Calibrated against known field: avg fold 46%, VPIP 30%, agg 1.7, c-bet 58%.
    """
    villain = get_villain_profile(game_state)
    if not villain or villain["confidence"] < 0.15:
        # No read yet — but we know the field average. Default exploits:
        # Field folds 46%, so bluffing is +EV at any reasonable sizing.
        return {"bluff_more": 0.08, "cbet_light": 0.05}

    table = get_table_profile(game_state)
    conf = villain["confidence"]
    street = game_state["street"]

    adjustments = {}

    # Exploit high fold frequency (field avg is 46%, lower bots go to 76%)
    if villain["fold_freq"] > 0.40 and conf > 0.2:
        bluff_bonus = (villain["fold_freq"] - 0.35) * conf * 0.6
        adjustments["bluff_more"] = bluff_bonus
        # Size down bluffs vs folders — they fold the same to small and big
        adjustments["bluff_size_down"] = min(0.3, (villain["fold_freq"] - 0.40) * conf)

    # Exploit low fold frequency (calling station)
    if villain["fold_freq"] < 0.25 and conf > 0.25:
        adjustments["value_thin"] = (0.30 - villain["fold_freq"]) * conf
        adjustments["bluff_less"] = (0.30 - villain["fold_freq"]) * conf * 1.5
        # Size UP value bets vs stations — they call regardless
        adjustments["value_size_up"] = min(0.4, (0.30 - villain["fold_freq"]) * conf)

    # Exploit high fold to cbet (field avg 58%)
    if villain["fold_to_cbet"] > 0.50 and conf > 0.2 and street == "flop":
        adjustments["cbet_light"] = (villain["fold_to_cbet"] - 0.40) * conf

    # Exploit passive opponents — steal relentlessly
    if villain["agg_factor"] < 1.0 and conf > 0.25:
        adjustments["steal_more"] = (1.2 - villain["agg_factor"]) * conf * 0.4
        # Their raises are real — fold more to their aggression
        adjustments["respect_raises"] = min(0.2, (1.0 - villain["agg_factor"]) * conf * 0.3)

    # Exploit very aggressive opponents — trap and call down
    if villain["agg_factor"] > 2.5 and conf > 0.25:
        adjustments["trap_more"] = min(0.35, (villain["agg_factor"] - 2.0) * conf * 0.12)
        adjustments["call_down"] = min(0.12, (villain["agg_factor"] - 2.0) * conf * 0.04)

    # Exploit high VPIP (loose player) — value bet wider
    if villain["vpip"] > 0.45 and conf > 0.25:
        adjustments["value_wider"] = (villain["vpip"] - 0.35) * conf * 0.4

    # Exploit low VPIP (nit) — steal more, don't pay them off
    if villain["vpip"] < 0.20 and conf > 0.25:
        adjustments["steal_more"] = max(adjustments.get("steal_more", 0), 0.25 * conf)
        adjustments["respect_raises"] = max(adjustments.get("respect_raises", 0), 0.15 * conf)

    return adjustments


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN DECIDE FUNCTION
# ═══════════════════════════════════════════════════════════════════════════════

def decide(game_state):
    """Entry point. Called once per action."""
    if game_state.get("type") == "warmup":
        # Exercise eval7's compiled path so the first live decision doesn't pay
        # the cold C-extension cost (warmup gets a 30s budget, decisions get 2s).
        try:
            monte_carlo_equity(["As", "Kd"], ["2h", "7c", "Td"], 3, 200)
        except Exception:
            pass
        return {"ok": True}
    try:
        return _decide_inner(game_state)
    except Exception:
        try:
            if game_state.get("can_check"):
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}


def _decide_inner(game_state):
    global _hands_played

    # ── Parse game state ────────────────────────────────────────────────────
    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.0)
    street = game_state["street"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    can_check = game_state["can_check"]
    board = game_state.get("community_cards", [])
    players = game_state["players"]
    my_seat = game_state["seat_to_act"]

    hand_id = game_state.get("hand_id", "")
    if hand_id != _hand_state["hand_id"]:
        _reset_hand_state(hand_id)

    # Update tracking
    update_opponent_model(game_state)
    pf_raise_count = _analyze_action_log(game_state)

    # Position and opponent count
    position = get_position_label(my_seat, players)
    in_pos = is_in_position(my_seat, players)
    n_active = sum(1 for p in players if not p["is_folded"] and p["state"] != "busted")
    n_opponents = max(1, n_active - 1)
    heads_up = n_opponents == 1

    # Stack metrics
    bb_count = stack / BB
    spr = calc_spr(stack, pot)
    eff_stack = effective_stack(game_state)
    committed = is_committed(stack, pot, bet_this_street)

    # Pot odds
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0

    # Exploitation data
    villain = get_villain_profile(game_state)
    table = get_table_profile(game_state)

    # ═══════════════════════════════════════════════════════════════════════════
    # SHORT STACK MODE (< 15 BB)
    # ═══════════════════════════════════════════════════════════════════════════

    if bb_count < 15 and street == "preflop":
        return _short_stack_preflop(game_state, tier, hand, position, heads_up,
                                     bb_count, pf_raise_count, n_opponents)

    # ═══════════════════════════════════════════════════════════════════════════
    # PREFLOP
    # ═══════════════════════════════════════════════════════════════════════════

    if street == "preflop":
        return _preflop(game_state, tier, hand, position, in_pos, heads_up,
                        bb_count, pf_raise_count, n_opponents, n_active,
                        villain, table)

    # ═══════════════════════════════════════════════════════════════════════════
    # POSTFLOP
    # ═══════════════════════════════════════════════════════════════════════════

    return _postflop(game_state, tier, hand, position, in_pos, heads_up,
                     bb_count, spr, committed, pot_odds, n_opponents,
                     villain, table)


# ═══════════════════════════════════════════════════════════════════════════════
# SHORT STACK PREFLOP
# ═══════════════════════════════════════════════════════════════════════════════

def _short_stack_preflop(gs, tier, hand, position, heads_up, bb_count, pf_raise_count, n_opp):
    can_check = gs["can_check"]
    owed = gs["amount_owed"]

    # Push/fold charts approximation
    if bb_count < 6:
        # Very short: push with decent hands
        if heads_up:
            if tier >= 0.25:
                return {"action": "all_in"}
        else:
            if tier >= 0.43:
                return {"action": "all_in"}
            if position == "late" and tier >= 0.31:
                return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if bb_count < 10:
        if heads_up:
            if tier >= 0.19:
                return {"action": "all_in"}
        else:
            if tier >= 0.49:
                return {"action": "all_in"}
            if position == "late" and tier >= 0.37:
                return {"action": "all_in"}
            if position == "middle" and tier >= 0.43:
                return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        if owed <= BB and tier >= 0.25:
            return {"action": "call"}
        return {"action": "fold"}

    # 10-15 BB: raise/fold, occasional limp
    if tier >= 0.76:
        return {"action": "all_in"}
    if tier >= 0.55:
        if pf_raise_count >= 1:
            if tier >= 0.70:
                return {"action": "all_in"}
            return {"action": "fold"}
        return _make_raise(int(2.2 * BB + gs["your_bet_this_street"]),
                           gs["your_stack"], gs["your_bet_this_street"], gs["min_raise_to"])
    if position == "late" and tier >= 0.43 and pf_raise_count == 0:
        return _make_raise(int(2.2 * BB + gs["your_bet_this_street"]),
                           gs["your_stack"], gs["your_bet_this_street"], gs["min_raise_to"])
    if can_check:
        return {"action": "check"}
    if owed <= BB and tier >= 0.31:
        return {"action": "call"}
    return {"action": "fold"}


# ═══════════════════════════════════════════════════════════════════════════════
# PREFLOP STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════

def _preflop(gs, tier, hand, position, in_pos, heads_up, bb_count,
             pf_raise_count, n_opponents, n_active, villain, table):

    pot = gs["pot"]
    stack = gs["your_stack"]
    owed = gs["amount_owed"]
    min_raise = gs["min_raise_to"]
    bet_this_street = gs["your_bet_this_street"]
    can_check = gs["can_check"]
    current_bet = gs["current_bet"]

    facing_raise = current_bet > BB
    facing_3bet = pf_raise_count >= 2
    facing_4bet = pf_raise_count >= 3

    # Position adjustment
    pos_adj = {"blinds": -0.06, "early": -0.04, "middle": 0.02, "late": 0.10}.get(position, 0)
    # Heads-up widen ranges significantly
    if heads_up:
        pos_adj += 0.18
    adj_tier = tier + pos_adj

    # Exploit: widen opens vs passive table
    exploit = exploit_adjustment(gs, None, tier, None)
    if exploit and "steal_more" in exploit and position in ("late", "middle"):
        adj_tier += exploit["steal_more"]

    # ── 4-bet+ facing ───────────────────────────────────────────────────────
    if facing_4bet:
        if tier >= 0.94:  # QQ+, AKs
            return {"action": "all_in"}
        if tier >= 0.85:  # JJ, AKo
            return {"action": "call"}
        return {"action": "fold"} if not can_check else {"action": "check"}

    # ── 3-bet facing ────────────────────────────────────────────────────────
    if facing_3bet:
        if tier >= 0.91:  # AKs+
            # 4-bet
            _hand_state["pfr_this_hand"] = True
            return _make_raise(int(current_bet * 2.5), stack, bet_this_street, min_raise)
        if tier >= 0.82:  # TT+, AQs
            # Call in position, fold/call OOP
            if in_pos or tier >= 0.88:
                return {"action": "call"}
            if owed < pot * 0.30:
                return {"action": "call"}
            return {"action": "fold"}
        if tier >= 0.70 and in_pos:
            # Call in position with implied odds hands
            if owed < pot * 0.25:
                return {"action": "call"}
        # Exploitative: if villain 3bets too much, widen calling range
        if villain and villain["three_bet_freq"] > 0.10 and villain["confidence"] > 0.3:
            if tier >= 0.64:
                return {"action": "call"}
        return {"action": "fold"} if not can_check else {"action": "check"}

    # ── Facing open raise ───────────────────────────────────────────────────
    if facing_raise:
        # 3-bet with premiums
        if tier >= 0.88:
            _hand_state["pfr_this_hand"] = True
            raise_size = int(current_bet * 3.0) if in_pos else int(current_bet * 3.5)
            return _make_raise(raise_size, stack, bet_this_street, min_raise)

        # 3-bet sometimes with strong hands for balance
        if tier >= 0.76 and random.random() < 0.35:
            _hand_state["pfr_this_hand"] = True
            return _make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)

        # 3-bet bluff with blockers (Ax suited) sometimes
        if hand in ("A5s", "A4s", "A3s", "A2s") and in_pos and random.random() < 0.25:
            _hand_state["pfr_this_hand"] = True
            return _make_raise(int(current_bet * 3.0), stack, bet_this_street, min_raise)

        # Call with good hands
        if tier >= 0.64:
            return {"action": "call"}

        # Call in position with speculative hands
        if in_pos and tier >= 0.49:
            if owed <= pot * 0.30:
                return {"action": "call"}
            return {"action": "call"} if tier >= 0.58 else {"action": "fold"}

        # Defend blinds wider
        if position == "blinds" and tier >= 0.43:
            if owed <= pot * 0.30:
                return {"action": "call"}

        return {"action": "fold"} if not can_check else {"action": "check"}

    # ── No raise: open or limp ──────────────────────────────────────────────

    # Open raise with playable hands
    if adj_tier >= 0.43:
        _hand_state["pfr_this_hand"] = True
        # Size: 2.5x from early, 2.2x elsewhere
        if position == "early":
            raise_to = int(2.5 * BB + bet_this_street)
        elif heads_up:
            raise_to = int(2.2 * BB + bet_this_street)
        else:
            raise_to = int(2.3 * BB + bet_this_street)
        # Add per limper
        limpers = sum(1 for e in gs.get("action_log", [])
                      if e.get("street") == "preflop" and e.get("action") == "call")
        raise_to += limpers * BB
        return _make_raise(raise_to, stack, bet_this_street, min_raise)

    # Steal from late position with wider range
    if position == "late" and adj_tier >= 0.31:
        if random.random() < 0.55:
            _hand_state["pfr_this_hand"] = True
            return _make_raise(int(2.2 * BB + bet_this_street), stack, bet_this_street, min_raise)

    # Button steal very wide
    if position == "late" and adj_tier >= 0.19 and heads_up:
        _hand_state["pfr_this_hand"] = True
        return _make_raise(int(2.2 * BB + bet_this_street), stack, bet_this_street, min_raise)

    # Limp sometimes with speculative hands from blinds
    if position == "blinds" and tier >= 0.31 and can_check:
        return {"action": "check"}

    if can_check:
        return {"action": "check"}
    if owed <= SB and tier >= 0.25:
        return {"action": "call"}
    return {"action": "fold"}


# ═══════════════════════════════════════════════════════════════════════════════
# POSTFLOP STRATEGY
# ═══════════════════════════════════════════════════════════════════════════════

def _postflop(gs, tier, hand, position, in_pos, heads_up, bb_count,
              spr, committed, pot_odds, n_opponents, villain, table):

    street = gs["street"]
    pot = gs["pot"]
    stack = gs["your_stack"]
    owed = gs["amount_owed"]
    min_raise = gs["min_raise_to"]
    bet_this_street = gs["your_bet_this_street"]
    can_check = gs["can_check"]
    board = gs["community_cards"]
    cards = gs["your_cards"]

    # ── Compute equity ──────────────────────────────────────────────────────
    # Aim high for accuracy; the wall-clock budget inside monte_carlo_equity
    # caps actual work, so these counts only ever complete in full when the
    # grader is fast. On a slow grader the budget stops us early and we never
    # risk the 2s action timeout.
    if street == "flop":
        samples = 3000
    elif street == "turn":
        samples = 3000
    else:
        samples = 2500

    # Multiway pots cost more eval7 calls per sample; trim the target a little.
    if n_opponents >= 3:
        samples = int(samples * 0.8)

    equity = monte_carlo_equity(cards, board, n_opponents, samples)

    # ── Board texture and draws ─────────────────────────────────────────────
    tex = board_texture(board)
    draws = detect_draws(cards, board)

    # Effective equity with implied odds
    eff_equity = equity
    if street != "river":
        if draws["combo_draw"]:
            eff_equity += 0.12
        elif draws["flush_draw"]:
            eff_equity += 0.08
        elif draws["oesd"]:
            eff_equity += 0.07
        elif draws["gutshot"]:
            eff_equity += 0.03

    # Extra for overcards with draws
    if draws["overcards"] >= 1 and (draws["flush_draw"] or draws["oesd"]):
        eff_equity += 0.04

    has_draw = draws["flush_draw"] or draws["oesd"] or draws["combo_draw"]
    strong_draw = draws["combo_draw"] or (draws["flush_draw"] and draws["oesd"])

    # ── Exploitation adjustments ────────────────────────────────────────────
    exploit = exploit_adjustment(gs, None, equity, draws)
    bluff_bonus = 0.0
    value_bonus = 0.0
    trap_bonus = 0.0
    call_bonus = 0.0

    if exploit:
        bluff_bonus = exploit.get("bluff_more", 0.0) - exploit.get("bluff_less", 0.0)
        bluff_bonus += exploit.get("cbet_light", 0.0)
        bluff_bonus += exploit.get("steal_more", 0.0)
        value_bonus = exploit.get("value_thin", 0.0) + exploit.get("value_wider", 0.0)
        trap_bonus = exploit.get("trap_more", 0.0)
        call_bonus = exploit.get("call_down", 0.0)
        call_bonus -= exploit.get("respect_raises", 0.0)

    # ── Pot commitment check ────────────────────────────────────────────────
    # Range-aware "commitment equity": when chips go in, opponents' ranges are
    # stronger than the random hands our Monte Carlo assumes, so our true
    # equity is below the MC estimate. Discount before deciding to stack off —
    # more when facing a big bet, multiway, and on early streets (where the
    # random-vs-commit-range gap is widest). Audit showed flop commits were
    # going in at ~23% true equity off of MC-vs-random readings.
    commit_equity = equity
    if owed > 0:
        commit_equity -= 0.10
        if owed > pot * 0.66:
            commit_equity -= 0.06
    if n_opponents >= 2:
        commit_equity -= 0.05 * (n_opponents - 1)
    if street in ("flop", "turn"):
        commit_equity -= 0.04

    # ── Aggression firewall ───────────────────────────────────────────────────
    # In a heavily re-raised pot (a 3-bet+ war), opponents' ranges are nutted.
    # Total raises across the hand is a robust signal: a normal single-raise pot
    # is 1, a 3-bet pot ~2-3, a flop raising war 4+. The trap is that top pair +
    # a draw reads as a "monster" vs random hands (MC equity ~0.83) but is
    # crushed by a war range — no fixed equity discount fixes a number that's
    # simply wrong for the spot, so gate on HAND CLASS instead. Only genuine
    # sets / two-pair+ / overpairs stack off here; dominated-prone top-pair and
    # bare draws fold (or take a cheap continue). This is the exact spot that
    # busted us: K9 top pair + flush draw jammed ~11k into a flop 4-bet at ~11%.
    total_raises = sum(1 for e in gs.get("action_log", [])
                       if e.get("action") in ("raise", "all_in"))
    war_strong = draws["set"] or draws["two_pair_plus"] or draws["overpair"] \
        or draws["made_flush"] or draws["made_straight"]
    if total_raises >= 3 and owed > 0 and not war_strong and equity < 0.90:
        # Allow only a cheap continue (small price relative to stack); otherwise
        # fold rather than stacking off a dominated hand.
        if owed <= 0.12 * stack and commit_equity > pot_odds + 0.05:
            return {"action": "call"}
        return {"action": "fold"}

    if committed:
        # Only volunteer chips (jam / re-jam) with genuine equity vs a committed
        # range. Below that, fall through to category logic, which calls or
        # folds on pot odds rather than auto-jamming a marginal hand.
        if commit_equity >= 0.55:
            if owed > 0:
                return {"action": "all_in"}
            return _bet_size(pot, 0.75, bet_this_street, stack, min_raise)

    # ═══════════════════════════════════════════════════════════════════════════
    # MONSTER HANDS (equity > 0.82)
    # ═══════════════════════════════════════════════════════════════════════════

    if equity > 0.82:
        return _play_monster(gs, equity, draws, tex, in_pos, heads_up, spr,
                             pot, stack, owed, min_raise, bet_this_street,
                             can_check, street, trap_bonus, villain)

    # ═══════════════════════════════════════════════════════════════════════════
    # STRONG HANDS (equity 0.62-0.82)
    # ═══════════════════════════════════════════════════════════════════════════

    if equity > 0.62:
        return _play_strong(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                            spr, pot, stack, owed, min_raise, bet_this_street,
                            can_check, street, pot_odds, n_opponents,
                            value_bonus, villain)

    # ═══════════════════════════════════════════════════════════════════════════
    # MEDIUM HANDS (equity 0.42-0.62)
    # ═══════════════════════════════════════════════════════════════════════════

    if equity > 0.42:
        return _play_medium(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                            spr, pot, stack, owed, min_raise, bet_this_street,
                            can_check, street, pot_odds, n_opponents,
                            bluff_bonus, value_bonus, villain)

    # ═══════════════════════════════════════════════════════════════════════════
    # DRAWING HANDS
    # ═══════════════════════════════════════════════════════════════════════════

    if has_draw and street != "river":
        return _play_draw(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                          spr, pot, stack, owed, min_raise, bet_this_street,
                          can_check, street, pot_odds, n_opponents,
                          bluff_bonus, villain)

    # ═══════════════════════════════════════════════════════════════════════════
    # WEAK HANDS / AIR
    # ═══════════════════════════════════════════════════════════════════════════

    return _play_weak(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                      spr, pot, stack, owed, min_raise, bet_this_street,
                      can_check, street, pot_odds, n_opponents,
                      bluff_bonus, villain)


# ═══════════════════════════════════════════════════════════════════════════════
# POSTFLOP SUB-STRATEGIES
# ═══════════════════════════════════════════════════════════════════════════════

def _play_monster(gs, equity, draws, tex, in_pos, heads_up, spr,
                  pot, stack, owed, min_raise, bet_this_street,
                  can_check, street, trap_bonus, villain):
    """Play very strong hands — maximize value."""

    # Check-raise trap: sometimes check strong hands OOP to trap aggressor
    if can_check and not in_pos and _hand_state["was_aggressor_preflop"] is False:
        trap_freq = 0.25 + trap_bonus
        if villain and villain["agg_factor"] > 2.0:
            trap_freq += 0.15
        if random.random() < trap_freq and street != "river":
            return {"action": "check"}

    # Slow-play in position on safe boards (not river)
    if can_check and in_pos and street != "river" and tex["dry"] and not tex["flush_possible"]:
        if random.random() < 0.20 + trap_bonus:
            return {"action": "check"}

    # River: polarized bet sizing — bet big for value
    if street == "river":
        if can_check:
            # Always bet river with monsters
            size = 0.75 if heads_up else 0.80
            if spr < 2:
                return {"action": "all_in"} if stack > 0 else _bet_size(pot, size, bet_this_street, stack, min_raise)
            return _bet_size(pot, size, bet_this_street, stack, min_raise)
        if owed > 0:
            # Raise for value
            if spr < 2.5:
                return {"action": "all_in"}
            raise_to = int(owed * 2.8) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)

    # Low SPR: get it in
    if spr < 2.0:
        if can_check:
            return _bet_size(pot, 0.90, bet_this_street, stack, min_raise)
        return {"action": "all_in"}

    # Standard value bet/raise
    if can_check:
        # Bet sizing: larger on wet boards
        if tex["wet"]:
            return _bet_size(pot, 0.75, bet_this_street, stack, min_raise)
        return _bet_size(pot, 0.60, bet_this_street, stack, min_raise)

    if owed > 0:
        # Raise
        if equity > 0.90 and spr < 4:
            return {"action": "all_in"}
        raise_to = int(owed * 2.5 + pot * 0.3) + bet_this_street
        return _make_raise(raise_to, stack, bet_this_street, min_raise)

    return _bet_size(pot, 0.65, bet_this_street, stack, min_raise)


def _play_strong(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                 spr, pot, stack, owed, min_raise, bet_this_street,
                 can_check, street, pot_odds, n_opponents, value_bonus, villain):
    """Play strong hands — value bet, protect."""

    # ── Continuation bet (flop, we were PFR) ────────────────────────────────
    if can_check and _hand_state["was_aggressor_preflop"] and street == "flop":
        if not _hand_state["cbet_made_this_hand"]:
            cbet_size = 0.50
            if tex["dry"]:
                cbet_size = 0.33  # Small on dry boards (GTO)
            elif tex["wet"]:
                cbet_size = 0.66  # Larger on wet boards to charge draws
            if n_opponents >= 3:
                cbet_size = 0.55  # Bigger multi-way
            _hand_state["cbet_made_this_hand"] = True
            return _bet_size(pot, cbet_size, bet_this_street, stack, min_raise)

    # ── Check-raise with strong hands OOP ────────────────────────────────
    if can_check and not in_pos and street == "flop" and not _hand_state["was_aggressor_preflop"]:
        # Check-raise trap with strong made hands
        if draws["set"] or draws["two_pair_plus"] or draws["overpair"]:
            if random.random() < 0.35:
                return {"action": "check"}  # Check to induce bet, then raise

    # Already checked and now facing bet — this is the raise part of check-raise
    if owed > 0 and _hand_state["checked_this_street"] and not in_pos:
        if draws["set"] or draws["two_pair_plus"]:
            raise_to = int(owed * 3.0) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)

    # ── SPR commitment ──────────────────────────────────────────────────────
    if spr < 2.5 and equity > 0.68:
        if can_check:
            return _bet_size(pot, 0.75, bet_this_street, stack, min_raise)
        return {"action": "all_in"}

    # ── Value bet ────────────────────────────────────────────────────────────
    if can_check:
        # Turn/river barrels
        if street in ("turn", "river"):
            if equity > 0.68:
                size = 0.60 if street == "turn" else 0.70
                return _bet_size(pot, size, bet_this_street, stack, min_raise)
            # Delayed cbet on turn (didn't cbet flop)
            if street == "turn" and not _hand_state["cbet_made_this_hand"] and _hand_state["was_aggressor_preflop"]:
                if equity > 0.55 and random.random() < 0.50:
                    return _bet_size(pot, 0.50, bet_this_street, stack, min_raise)
            # Thin value in position
            if in_pos and equity > 0.60 + (0.05 - value_bonus):
                return _bet_size(pot, 0.50, bet_this_street, stack, min_raise)
        else:
            # Flop: bet for value/protection
            if equity > 0.55:
                return _bet_size(pot, 0.55, bet_this_street, stack, min_raise)

        return {"action": "check"}

    # ── Facing bet ──────────────────────────────────────────────────────────
    if owed > 0:
        if eff_equity > pot_odds + 0.03:
            # Consider raising for value
            if equity > 0.72 and random.random() < 0.30:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if equity > pot_odds:
            return {"action": "call"}

    return {"action": "fold"} if not can_check else {"action": "check"}


def _play_medium(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
                 spr, pot, stack, owed, min_raise, bet_this_street,
                 can_check, street, pot_odds, n_opponents, bluff_bonus, value_bonus, villain):
    """Play medium-strength hands — pot control, thin value."""

    # ── Continuation bet with medium equity ─────────────────────────────────
    if can_check and _hand_state["was_aggressor_preflop"] and street == "flop":
        if not _hand_state["cbet_made_this_hand"]:
            cbet_freq = 0.55
            if tex["monotone"]:
                cbet_freq = 0.30
            elif tex["wet"] and n_opponents >= 2:
                cbet_freq = 0.35
            elif tex["dry"]:
                cbet_freq = 0.65

            if villain and villain["fold_to_cbet"] > 0.55 and villain["confidence"] > 0.25:
                cbet_freq += 0.20

            if random.random() < cbet_freq:
                _hand_state["cbet_made_this_hand"] = True
                size = 0.33 if tex["dry"] else 0.50
                return _bet_size(pot, size, bet_this_street, stack, min_raise)

    # ── Pot control in position ─────────────────────────────────────────────
    if can_check:
        if in_pos:
            # Bet thin for value sometimes
            if equity > 0.52 and street == "river" and random.random() < 0.30 + value_bonus:
                return _bet_size(pot, 0.40, bet_this_street, stack, min_raise)
            # Block bet on turn/river
            if equity > 0.48 and street in ("turn", "river") and random.random() < 0.25 + bluff_bonus:
                return _bet_size(pot, 0.33, bet_this_street, stack, min_raise)
            return {"action": "check"}
        else:
            # OOP: check most medium hands
            if street == "river" and equity > 0.55 and random.random() < 0.30:
                return _bet_size(pot, 0.45, bet_this_street, stack, min_raise)
            return {"action": "check"}

    # ── Facing bet ──────────────────────────────────────────────────────────
    if owed > 0:
        call_threshold = pot_odds - 0.03 - call_bonus if villain else pot_odds - 0.03

        if eff_equity > call_threshold:
            return {"action": "call"}

        if villain and villain["agg_factor"] > 2.5 and villain["confidence"] > 0.3:
            if equity > pot_odds - 0.10:
                return {"action": "call"}

        if owed < pot * 0.35 and equity > 0.32:
            return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_draw(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
               spr, pot, stack, owed, min_raise, bet_this_street,
               can_check, street, pot_odds, n_opponents, bluff_bonus, villain):
    """Play drawing hands — semi-bluff, implied odds."""

    strong_draw = draws["combo_draw"] or (draws["flush_draw"] and draws["oesd"])

    # ── Semi-bluff with strong draws ────────────────────────────────────────
    if can_check:
        # Semi-bluff raise frequency
        if strong_draw:
            if random.random() < 0.55 + bluff_bonus:
                return _bet_size(pot, 0.65, bet_this_street, stack, min_raise)
        elif draws["flush_draw"]:
            freq = 0.40 + bluff_bonus
            if in_pos:
                freq += 0.10
            if random.random() < freq:
                return _bet_size(pot, 0.55, bet_this_street, stack, min_raise)
        elif draws["oesd"]:
            freq = 0.35 + bluff_bonus
            if in_pos:
                freq += 0.10
            if random.random() < freq:
                return _bet_size(pot, 0.50, bet_this_street, stack, min_raise)
        elif draws["gutshot"] and draws["overcards"] >= 1:
            if in_pos and random.random() < 0.25 + bluff_bonus:
                return _bet_size(pot, 0.45, bet_this_street, stack, min_raise)

        return {"action": "check"}

    # ── Facing bet with draws ───────────────────────────────────────────────
    if owed > 0:
        # Check-raise semi-bluff with strong draws
        if strong_draw and _hand_state["checked_this_street"] and random.random() < 0.40:
            raise_to = int(owed * 3.0) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)

        # Call with implied odds
        # Implied odds: if we hit, we win more than what's currently in the pot
        implied_pot = pot + min(stack, pot * 1.5)  # rough implied pot
        implied_odds = owed / (implied_pot + owed) if (implied_pot + owed) > 0 else 1.0

        if strong_draw:
            if eff_equity > implied_odds * 0.7:
                return {"action": "call"}
        elif draws["flush_draw"] or draws["oesd"]:
            if eff_equity > implied_odds * 0.85:
                return {"action": "call"}
        elif draws["gutshot"]:
            if owed < pot * 0.20 and draws["overcards"] >= 1:
                return {"action": "call"}

        # Combo draw: always call or raise
        if draws["combo_draw"]:
            if random.random() < 0.35:
                raise_to = int(owed * 2.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_weak(gs, equity, eff_equity, draws, tex, in_pos, heads_up,
               spr, pot, stack, owed, min_raise, bet_this_street,
               can_check, street, pot_odds, n_opponents, bluff_bonus, villain):
    """Play weak hands / air — fold or bluff."""

    # ── River bluff with polarized sizing ───────────────────────────────────
    if can_check and street == "river":
        bluff_freq = 0.12 + bluff_bonus
        if in_pos and heads_up:
            bluff_freq += 0.08
        # More bluffs on scary boards
        if tex["flush_possible"] or tex["straight_possible"]:
            bluff_freq += 0.06

        # Exploit: bluff more vs tight/foldy opponents
        if villain and villain["fold_freq"] > 0.50 and villain["confidence"] > 0.3:
            bluff_freq += 0.15

        if random.random() < bluff_freq:
            # Polarized: overbet bluff
            return _bet_size(pot, 0.80, bet_this_street, stack, min_raise)

    # ── Continuation bet bluff ──────────────────────────────────────────────
    if can_check and _hand_state["was_aggressor_preflop"] and street == "flop":
        if not _hand_state["cbet_made_this_hand"]:
            bluff_cbet_freq = 0.50 + bluff_bonus
            if tex["dry"] and heads_up:
                bluff_cbet_freq += 0.15
            if n_opponents >= 3:
                bluff_cbet_freq = 0.20

            # Exploit high fold-to-cbet
            if villain and villain["fold_to_cbet"] > 0.60 and villain["confidence"] > 0.25:
                bluff_cbet_freq += 0.20

            if random.random() < bluff_cbet_freq:
                _hand_state["cbet_made_this_hand"] = True
                return _bet_size(pot, 0.33, bet_this_street, stack, min_raise)

    # ── Delayed cbet bluff on turn ──────────────────────────────────────────
    if can_check and street == "turn" and _hand_state["was_aggressor_preflop"]:
        if not _hand_state["cbet_made_this_hand"]:
            if random.random() < 0.25 + bluff_bonus and heads_up:
                return _bet_size(pot, 0.50, bet_this_street, stack, min_raise)

    # ── Steal / probe bet ───────────────────────────────────────────────────
    if can_check and in_pos and heads_up and street != "river":
        probe_freq = 0.15 + bluff_bonus
        if tex["dry"]:
            probe_freq += 0.10
        if random.random() < probe_freq:
            return _bet_size(pot, 0.35, bet_this_street, stack, min_raise)

    # ── Facing bet: fold most air, but don't overfold ────────────────────────
    if owed > 0:
        # Bluff catch vs overbluffers
        if villain and villain["agg_factor"] > 2.5 and villain["confidence"] > 0.3:
            if equity > pot_odds - 0.08 and random.random() < 0.30:
                return {"action": "call"}

        # Call if pot odds justify it
        if equity > pot_odds:
            return {"action": "call"}

        # Cheap call — don't fold for tiny amounts
        if owed < pot * 0.25 and equity > 0.20:
            return {"action": "call"}

        # Float in position on flop/turn with some frequency
        if in_pos and street in ("flop", "turn") and heads_up and random.random() < 0.12:
            return {"action": "call"}

        return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}
