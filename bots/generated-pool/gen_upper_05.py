"""
gen_upper_05 — Near-optimal NLHE 6-max poker bot.
Monte Carlo equity, Bayesian opponent modeling, Kelly-criterion sizing,
hash-based mixed strategies, position-aware ranges, board texture analysis,
draw equity, SPR commitment, c-bet/barrel calibration, check-raise lines,
river polarization.
"""

import eval7
import hashlib
import math

BOT_NAME = "Upper05"


BB = 100
SB = 50
STARTING_STACK = 10000
RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
RANK_NUMVAL = {r: 14 - i for i, r in enumerate(RANK_ORDER)}


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA"]),
        (0.97, ["KK"]),
        (0.94, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo"]),
        (0.85, ["TT", "AQs", "AJs", "KQs"]),
        (0.78, ["99", "AQo", "ATs", "KJs", "KTs", "QJs"]),
        (0.70, ["88", "AJo", "A9s", "A8s", "KQo", "QTs", "JTs", "T9s"]),
        (0.60, ["77", "66", "ATo", "A7s", "A6s", "A5s", "A4s", "A3s", "A2s",
                 "KJo", "K9s", "Q9s", "J9s", "98s", "87s", "76s"]),
        (0.48, ["55", "44", "33", "22", "A9o", "A8o", "KTo", "QJo", "QTo",
                 "JTo", "K8s", "K7s", "K6s", "K5s", "T8s", "97s", "86s",
                 "75s", "65s", "54s"]),
        (0.35, ["A7o", "A6o", "A5o", "A4o", "A3o", "A2o", "K9o", "K4s",
                 "K3s", "K2s", "Q8s", "J8s", "T7s", "96s", "85s", "74s",
                 "64s", "53s", "43s"]),
        (0.22, ["K8o", "K7o", "K6o", "Q9o", "Q7s", "Q6s", "J7s", "T6s",
                 "95s", "84s", "73s", "63s", "52s", "42s"]),
    ]
    for score, hands in tiers:
        for h in hands:
            HAND_TIERS[h] = score

_init_tiers()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL.get(r1, 99) > RANK_VAL.get(r2, 99):
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def hash_rand(hand_id, seat, street, context=""):
    """Deterministic pseudo-random in [0,1) based on hand state."""
    h = hashlib.md5(f"{hand_id}:{seat}:{street}:{context}".encode()).hexdigest()
    return int(h[:8], 16) / 0xFFFFFFFF


def get_position_info(seat, players):
    """Return position name and numeric advantage (0=worst, 1=best)."""
    active = [p["seat"] for p in players if not p["is_folded"] and p.get("state") != "busted"]
    n = len(active)
    if n <= 2:
        return "heads_up", 0.8
    try:
        idx = active.index(seat)
    except ValueError:
        idx = 0
    frac = idx / max(n - 1, 1)
    if frac <= 0.25:
        return "early", 0.0
    if frac <= 0.50:
        return "middle", 0.35
    if frac <= 0.75:
        return "cutoff", 0.65
    return "button", 1.0


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=1200):
    """Equity vs n random opponents via Monte Carlo."""
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
    except Exception:
        return 0.5

    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed_board = 5 - len(bd)

    if len(live) < cards_needed_board + n_opponents * 2:
        return 0.5

    wins = 0.0
    ties = 0.0
    for _ in range(n_samples):
        deck = list(live)
        needed = cards_needed_board + n_opponents * 2
        for i in range(min(needed, len(deck))):
            j = i + int(hash_rand(str(_), i, "mc", str(len(deck))) * (len(deck) - i))
            if j >= len(deck):
                j = len(deck) - 1
            deck[i], deck[j] = deck[j], deck[i]

        full_board = bd + deck[:cards_needed_board]
        my_score = eval7.evaluate(my + full_board)
        best_opp = -1
        idx = cards_needed_board
        for _ in range(n_opponents):
            opp_hand = deck[idx:idx + 2]
            opp_score = eval7.evaluate(list(opp_hand) + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 0.5
    return (wins + ties) / n_samples


import random as _rng

def mc_equity_fast(my_cards_str, board_str, n_opponents, n_samples=1200):
    """Optimized equity calculation with proper random shuffling."""
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
    except Exception:
        return 0.5

    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed_board = 5 - len(bd)
    total_needed = cards_needed_board + n_opponents * 2

    if len(live) < total_needed:
        return 0.5

    wins = 0.0
    ties = 0.0
    for _ in range(n_samples):
        _rng.shuffle(live)
        full_board = bd + live[:cards_needed_board]
        my_score = eval7.evaluate(my + full_board)
        best_opp = -1
        idx = cards_needed_board
        for oi in range(n_opponents):
            opp_score = eval7.evaluate(list(live[idx:idx + 2]) + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 0.5
    return (wins + ties) / n_samples


def analyze_board(board):
    """Return a dict with board texture features."""
    if not board:
        return {"paired": False, "monotone": False, "two_tone": False,
                "connected": False, "high": False, "dry": True,
                "flush_possible": False, "straight_possible": False,
                "texture_score": 0.0}

    ranks = [RANK_VAL[c[0]] for c in board]
    suits = [c[1] for c in board]
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1
    rank_counts = {}
    for r in ranks:
        rank_counts[r] = rank_counts.get(r, 0) + 1

    paired = max(rank_counts.values()) >= 2
    monotone = max(suit_counts.values()) >= 3 if len(board) >= 3 else False
    two_tone = max(suit_counts.values()) >= 2
    flush_possible = max(suit_counts.values()) >= 3
    trips_on_board = max(rank_counts.values()) >= 3

    sorted_ranks = sorted(set(ranks))
    max_gap = 0
    connected = False
    if len(sorted_ranks) >= 2:
        gaps = [sorted_ranks[i+1] - sorted_ranks[i] for i in range(len(sorted_ranks)-1)]
        max_gap = max(gaps) if gaps else 5
        connected = any(g <= 2 for g in gaps)
        if 0 in ranks:
            connected = connected or (sorted_ranks[-1] <= 4)

    straight_possible = False
    all_r = sorted(set(ranks))
    if 0 in all_r:
        all_r.append(13)
    for i in range(len(all_r)):
        window = [r for r in all_r if all_r[i] <= r <= all_r[i] + 4]
        if len(window) >= 3:
            straight_possible = True
            break

    high = min(ranks) <= 2

    wet_score = 0.0
    if flush_possible:
        wet_score += 0.35
    elif two_tone:
        wet_score += 0.15
    if straight_possible:
        wet_score += 0.25
    if connected:
        wet_score += 0.15
    if paired:
        wet_score -= 0.10
    if trips_on_board:
        wet_score -= 0.20

    return {
        "paired": paired, "monotone": monotone, "two_tone": two_tone,
        "connected": connected, "high": high,
        "dry": wet_score < 0.2,
        "flush_possible": flush_possible,
        "straight_possible": straight_possible,
        "trips_on_board": trips_on_board,
        "texture_score": max(0, min(1, wet_score)),
    }


def count_draw_outs(my_cards, board):
    """Count approximate outs for flush and straight draws."""
    if len(board) >= 5:
        return 0, False, False

    all_cards = my_cards + board
    suits = [c[1] for c in all_cards]
    suit_count = {}
    for s in suits:
        suit_count[s] = suit_count.get(s, 0) + 1

    flush_draw = False
    flush_outs = 0
    for s, cnt in suit_count.items():
        if cnt == 4:
            flush_draw = True
            flush_outs = 9
            flush_outs = min(9, 13 - cnt)
            break

    rank_vals = set()
    for c in all_cards:
        rank_vals.add(RANK_NUMVAL.get(c[0], 0))
    if 14 in rank_vals:
        rank_vals.add(1)

    straight_draw = False
    straight_outs = 0
    oesd = False
    gutshot = False

    for base in range(1, 11):
        window = set(range(base, base + 5))
        overlap = rank_vals & window
        missing = window - rank_vals
        if len(overlap) == 4 and len(missing) == 1:
            gap_rank = missing.pop()
            if gap_rank == base or gap_rank == base + 4:
                oesd = True
                straight_outs = max(straight_outs, 8)
            else:
                gutshot = True
                straight_outs = max(straight_outs, 4)
            straight_draw = True

    total_outs = 0
    if flush_draw and straight_draw:
        total_outs = flush_outs + straight_outs - 2
    elif flush_draw:
        total_outs = flush_outs
    elif straight_draw:
        total_outs = straight_outs

    return total_outs, flush_draw, straight_draw


def draw_equity(outs, cards_to_come):
    """Approximate draw equity using rule of 2 and 4."""
    if cards_to_come == 2:
        return min(0.60, outs * 0.04 - (outs * outs * 0.001))
    return min(0.45, outs * 0.022)


_opp_models = {}
_processed_actions = {}
_last_hand_id_model = None


def _get_or_create_model(bot_id):
    if bot_id not in _opp_models:
        _opp_models[bot_id] = {
            "vpip": 0, "pfr": 0, "agg_acts": 0, "passive_acts": 0,
            "hands": 0, "folds": 0, "cbets": 0, "cbet_opps": 0,
            "postflop_raises": 0, "postflop_calls": 0, "postflop_folds": 0,
            "type_priors": [0.25, 0.25, 0.25, 0.25],
        }
    return _opp_models[bot_id]


def _update_models(game_state):
    """Update opponent models from action log."""
    hand_id = game_state.get("hand_id", "")
    my_seat = game_state["seat_to_act"]
    action_log = game_state.get("action_log", [])

    if hand_id not in _processed_actions:
        _processed_actions[hand_id] = set()
        if len(_processed_actions) > 500:
            oldest = sorted(_processed_actions.keys())[:200]
            for k in oldest:
                del _processed_actions[k]

    processed = _processed_actions[hand_id]

    seat_to_bot = {}
    for p in game_state["players"]:
        seat_to_bot[p["seat"]] = p.get("bot_id", "")

    for i, entry in enumerate(action_log):
        seat = entry.get("seat")
        if seat == my_seat:
            continue
        key = (seat, i)
        if key in processed:
            continue
        processed.add(key)

        bot_id = seat_to_bot.get(seat, "")
        if not bot_id:
            continue

        m = _get_or_create_model(bot_id)
        action = entry.get("action", "")
        street = entry.get("street", "preflop")

        if street == "preflop":
            if action in ("call", "raise", "all_in"):
                m["vpip"] += 1
            if action in ("raise", "all_in"):
                m["pfr"] += 1
        else:
            if action in ("raise", "all_in"):
                m["postflop_raises"] += 1
                m["agg_acts"] += 1
            elif action == "call":
                m["postflop_calls"] += 1
                m["passive_acts"] += 1
            elif action == "fold":
                m["postflop_folds"] += 1

        if action == "fold":
            m["folds"] += 1
        if action in ("raise", "all_in"):
            m["agg_acts"] += 1
        elif action in ("call", "check"):
            m["passive_acts"] += 1

    global _last_hand_id_model
    if hand_id != _last_hand_id_model:
        _last_hand_id_model = hand_id
        for p in game_state["players"]:
            if p["seat"] != my_seat and p.get("bot_id"):
                m = _get_or_create_model(p["bot_id"])
                m["hands"] += 1


def get_opponent_profile(bot_id):
    """Get opponent's estimated VPIP, PFR, aggression factor."""
    m = _opp_models.get(bot_id)
    if not m or m["hands"] < 3:
        return {"vpip": 0.35, "pfr": 0.20, "agg": 0.40, "fold_to_bet": 0.45,
                "type": "unknown", "confidence": 0.0}

    h = max(m["hands"], 1)
    vpip = m["vpip"] / h
    pfr = m["pfr"] / h
    total_acts = m["agg_acts"] + m["passive_acts"]
    agg = m["agg_acts"] / max(total_acts, 1)
    total_postflop = m["postflop_raises"] + m["postflop_calls"] + m["postflop_folds"]
    fold_to_bet = m["postflop_folds"] / max(total_postflop, 1)

    if vpip < 0.25 and agg < 0.35:
        ptype = "tight_passive"
    elif vpip < 0.30 and agg >= 0.35:
        ptype = "tight_aggressive"
    elif vpip >= 0.35 and agg < 0.35:
        ptype = "loose_passive"
    elif vpip >= 0.35 and agg >= 0.35:
        ptype = "loose_aggressive"
    else:
        ptype = "balanced"

    confidence = min(1.0, h / 60.0)

    return {"vpip": vpip, "pfr": pfr, "agg": agg, "fold_to_bet": fold_to_bet,
            "type": ptype, "confidence": confidence}


def avg_opponent_profile(game_state):
    """Average profile of active opponents."""
    my_seat = game_state["seat_to_act"]
    profiles = []
    for p in game_state["players"]:
        if p["seat"] != my_seat and not p["is_folded"] and p.get("bot_id"):
            profiles.append(get_opponent_profile(p["bot_id"]))

    if not profiles:
        return {"vpip": 0.35, "pfr": 0.20, "agg": 0.40, "fold_to_bet": 0.45,
                "type": "unknown", "confidence": 0.0}

    return {
        "vpip": sum(p["vpip"] for p in profiles) / len(profiles),
        "pfr": sum(p["pfr"] for p in profiles) / len(profiles),
        "agg": sum(p["agg"] for p in profiles) / len(profiles),
        "fold_to_bet": sum(p["fold_to_bet"] for p in profiles) / len(profiles),
        "type": max(set(p["type"] for p in profiles),
                    key=lambda t: sum(1 for p in profiles if p["type"] == t)),
        "confidence": max(p["confidence"] for p in profiles),
    }


def kelly_fraction(equity, pot_odds):
    """Simplified Kelly fraction for bet sizing."""
    if pot_odds >= 1.0 or pot_odds <= 0.0:
        return 0.0
    b = (1.0 - pot_odds) / pot_odds
    f = (b * equity - (1 - equity)) / b
    return max(0.0, min(1.0, f))


def optimal_bet_size(equity, pot, stack, min_raise, street, opp_profile):
    """Calculate optimal bet size based on equity and opponent tendencies."""
    if equity > 0.85:
        if opp_profile.get("type") == "loose_passive":
            base = 0.80
        elif opp_profile.get("fold_to_bet", 0.45) > 0.55:
            base = 0.50
        else:
            base = 0.67
    elif equity > 0.65:
        base = 0.55
        if opp_profile.get("fold_to_bet", 0.45) > 0.55:
            base = 0.45
    elif equity > 0.50:
        base = 0.40
    else:
        if opp_profile.get("fold_to_bet", 0.45) > 0.50:
            base = 0.67
        else:
            base = 0.40

    if street == "river":
        if equity > 0.80:
            base = max(base, 0.75)
        elif equity < 0.35:
            base = max(base, 0.70)
        else:
            base = min(base, 0.40)

    bet = int(pot * base)
    bet = max(bet, min_raise)
    return min(bet, stack)


def make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    if target - bet_this_street >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def bet_action(amount, stack, bet_this_street, min_raise):
    """Bet or raise to total amount."""
    total = int(amount) + bet_this_street
    return make_raise(total, stack, bet_this_street, min_raise)


_hand_state = {
    "hand_id": None,
    "pfr": False,
    "cbet_made": False,
    "barrel_turn": False,
    "streets_bet": 0,
    "preflop_raiser_seat": None,
    "facing_donk": False,
    "check_raised": False,
}


def _reset_hand_state(hand_id):
    _hand_state["hand_id"] = hand_id
    _hand_state["pfr"] = False
    _hand_state["cbet_made"] = False
    _hand_state["barrel_turn"] = False
    _hand_state["streets_bet"] = 0
    _hand_state["preflop_raiser_seat"] = None
    _hand_state["facing_donk"] = False
    _hand_state["check_raised"] = False


def _analyze_action_log(game_state):
    """Analyze the action log to determine context."""
    my_seat = game_state["seat_to_act"]
    action_log = game_state.get("action_log", [])
    street = game_state["street"]

    last_raiser = None
    for entry in action_log:
        if entry.get("street", "preflop") == "preflop" and entry.get("action") in ("raise", "all_in"):
            last_raiser = entry.get("seat")
    _hand_state["preflop_raiser_seat"] = last_raiser

    if last_raiser == my_seat:
        _hand_state["pfr"] = True

    if _hand_state["pfr"] and street != "preflop":
        for entry in action_log:
            if entry.get("street") == street and entry.get("action") in ("raise",) and entry.get("seat") != my_seat:
                street_actions = [e for e in action_log if e.get("street") == street]
                if street_actions and street_actions[0].get("seat") != my_seat and street_actions[0].get("action") in ("raise",):
                    _hand_state["facing_donk"] = True

    my_street_actions = [e for e in action_log if e.get("seat") == my_seat and e.get("street") == street]
    for a in my_street_actions:
        if a.get("action") in ("raise", "all_in"):
            if street == "flop":
                _hand_state["cbet_made"] = True
            elif street == "turn":
                _hand_state["barrel_turn"] = True

    streets_with_aggression = set()
    for e in action_log:
        if e.get("seat") == my_seat and e.get("action") in ("raise", "all_in"):
            streets_with_aggression.add(e.get("street"))
    _hand_state["streets_bet"] = len(streets_with_aggression)


def preflop_open_size(position, n_active, tier):
    """Standard open-raise sizing."""
    base = 2.5 * BB
    if position in ("early", "middle"):
        base = 2.5 * BB
    elif position in ("cutoff",):
        base = 2.3 * BB
    else:
        base = 2.2 * BB
    return int(base)


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}
    try:
        return _decide(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide(game_state):
    hand_id = game_state.get("hand_id", "")
    street = game_state["street"]
    seat = game_state["seat_to_act"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    current_bet = game_state["current_bet"]
    can_check = game_state["can_check"]
    cards = game_state["your_cards"]
    board = game_state.get("community_cards", [])
    players = game_state["players"]

    if hand_id != _hand_state["hand_id"]:
        _reset_hand_state(hand_id)

    _update_models(game_state)
    _analyze_action_log(game_state)

    n_active = sum(1 for p in players if not p["is_folded"] and p.get("state") != "busted")
    n_opponents = max(1, n_active - 1)
    n_not_folded = sum(1 for p in players if not p["is_folded"] and p["seat"] != seat)

    pos_name, pos_val = get_position_info(seat, players)

    opp_prof = avg_opponent_profile(game_state)

    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.10)

    spr = stack / max(pot, 1)

    bb_stack = stack / BB

    rng = hash_rand(hand_id, seat, street, hand)

    if bb_stack < 12:
        return _short_stack_decide(game_state, tier, pos_name, rng, n_opponents)

    if street == "preflop":
        return _preflop_decide(game_state, tier, pos_name, pos_val, rng,
                               n_opponents, opp_prof, bb_stack)

    return _postflop_decide(game_state, tier, pos_name, pos_val, rng,
                            n_opponents, opp_prof, spr, bb_stack)


def _short_stack_decide(gs, tier, position, rng, n_opp):
    owed = gs["amount_owed"]
    can_check = gs["can_check"]
    stack = gs["your_stack"]
    current_bet = gs["current_bet"]
    street = gs["street"]

    if street != "preflop":
        board = gs.get("community_cards", [])
        equity = mc_equity_fast(gs["your_cards"], board, max(1, n_opp), 800)
        pot_odds = owed / max(gs["pot"] + owed, 1)
        if equity > 0.55:
            return {"action": "all_in"}
        if equity > pot_odds + 0.05 and owed > 0:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    bb_stack = stack / BB
    facing_raise = current_bet > BB

    if bb_stack < 5:
        push_threshold = 0.28
    elif bb_stack < 8:
        push_threshold = 0.45
    else:
        push_threshold = 0.55

    if position in ("button", "cutoff", "heads_up"):
        push_threshold -= 0.12
    elif position == "middle":
        push_threshold -= 0.05

    if facing_raise:
        push_threshold += 0.15

    if tier >= push_threshold:
        return {"action": "all_in"}

    if can_check:
        return {"action": "check"}
    if owed <= BB * 0.5:
        return {"action": "call"}
    return {"action": "fold"}


def _preflop_decide(gs, tier, pos_name, pos_val, rng, n_opp, opp_prof, bb_stack):
    owed = gs["amount_owed"]
    can_check = gs["can_check"]
    pot = gs["pot"]
    stack = gs["your_stack"]
    min_raise = gs["min_raise_to"]
    bet_this_street = gs["your_bet_this_street"]
    current_bet = gs["current_bet"]
    players = gs["players"]
    seat = gs["seat_to_act"]

    facing_raise = current_bet > BB
    facing_3bet = current_bet > BB * 3.5
    facing_4bet = current_bet > BB * 9

    n_limpers = sum(1 for e in gs.get("action_log", [])
                    if e.get("action") == "call" and e.get("street") == "preflop")

    pos_adj = {
        "early": -0.10, "middle": -0.03, "cutoff": 0.08,
        "button": 0.15, "heads_up": 0.18
    }.get(pos_name, 0.0)

    if opp_prof["confidence"] > 0.3 and opp_prof.get("fold_to_bet", 0.45) > 0.55:
        pos_adj += 0.05

    adj_tier = tier + pos_adj

    if facing_4bet:
        if tier >= 0.94:
            return {"action": "all_in"}
        if tier >= 0.85 and rng < 0.35:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            target = int(current_bet * 2.5)
            return make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.70:
            return {"action": "call"}
        if tier >= 0.60 and pos_name in ("button", "cutoff") and rng < 0.25:
            target = int(current_bet * 2.5)
            return make_raise(target, stack, bet_this_street, min_raise)
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.85:
            target = int(current_bet * 3.0)
            _hand_state["pfr"] = True
            return make_raise(target, stack, bet_this_street, min_raise)
        if tier >= 0.70:
            if rng < 0.40 and pos_name in ("button", "cutoff"):
                target = int(current_bet * 3.0)
                _hand_state["pfr"] = True
                return make_raise(target, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if tier >= 0.55:
            if pos_name in ("button", "cutoff", "heads_up"):
                return {"action": "call"}
            pot_odds = owed / max(pot + owed, 1)
            if pot_odds < 0.20:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if tier >= 0.48:
            if pos_name in ("button",) and owed <= BB * 2.5:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if tier >= 0.35:
            if pos_name in ("button",) and owed <= BB * 2 and spr_ok(stack, pot, owed):
                return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if adj_tier >= 0.35:
        _hand_state["pfr"] = True
        open_size = preflop_open_size(pos_name, n_opp, tier)
        open_size += n_limpers * BB
        target = open_size + bet_this_street
        target = max(target, min_raise)
        return make_raise(target, stack, bet_this_street, min_raise)

    if adj_tier >= 0.22 and pos_name in ("button", "cutoff"):
        if rng < 0.65:
            _hand_state["pfr"] = True
            target = int(2.2 * BB) + bet_this_street
            target = max(target, min_raise)
            return make_raise(target, stack, bet_this_street, min_raise)

    if pos_name == "heads_up" and can_check:
        return {"action": "check"}

    if can_check:
        return {"action": "check"}
    if owed <= SB:
        return {"action": "call"}
    return {"action": "fold"}


def spr_ok(stack, pot, owed):
    """Check if implied odds are reasonable for speculative hands."""
    effective = stack
    future_pot = pot + owed
    return effective / max(future_pot, 1) > 5


def _postflop_decide(gs, tier, pos_name, pos_val, rng, n_opp, opp_prof, spr, bb_stack):
    street = gs["street"]
    pot = gs["pot"]
    stack = gs["your_stack"]
    owed = gs["amount_owed"]
    min_raise = gs["min_raise_to"]
    bet_this_street = gs["your_bet_this_street"]
    can_check = gs["can_check"]
    cards = gs["your_cards"]
    board = gs.get("community_cards", [])
    seat = gs["seat_to_act"]
    hand_id = gs.get("hand_id", "")

    if street == "flop":
        samples = 1000
    elif street == "turn":
        samples = 1200
    else:
        samples = 1500

    equity = mc_equity_fast(cards, board, max(1, n_opp), samples)

    tex = analyze_board(board)

    outs, flush_draw, straight_draw = count_draw_outs(cards, board)
    has_draw = flush_draw or straight_draw
    d_equity = draw_equity(outs, 2 if street == "flop" else 1) if has_draw and street != "river" else 0.0

    eff_equity = equity
    if has_draw and street != "river":
        eff_equity = equity + d_equity * 0.5
        if flush_draw and straight_draw:
            eff_equity += 0.04

    pot_odds = owed / max(pot + owed, 1) if owed > 0 else 0.0

    k_frac = kelly_fraction(eff_equity, pot_odds) if owed > 0 else 0.0

    rng2 = hash_rand(hand_id, seat, street, "action2")
    rng3 = hash_rand(hand_id, seat, street, "sizing")

    we_are_pfr = _hand_state["pfr"]
    in_position = pos_name in ("button", "cutoff", "heads_up")

    committed = False
    if spr < 1.5:
        committed = True
    elif spr < 3.0 and equity > 0.55:
        committed = True
    elif spr < 5.0 and equity > 0.70:
        committed = True

    if committed and owed > 0 and equity > 0.40:
        return {"action": "all_in"}
    if committed and can_check and equity > 0.60:
        return {"action": "all_in"}

    if can_check and not we_are_pfr:
        if equity > 0.80 and rng < 0.50:
            return {"action": "check"}

        if has_draw and outs >= 8 and rng < 0.30 and street != "river":
            return {"action": "check"}

    if owed > 0 and not we_are_pfr:
        if equity > 0.78 and rng2 < 0.45:
            target = int(owed * 3.0) + bet_this_street
            return make_raise(target, stack, bet_this_street, min_raise)

        if has_draw and outs >= 9 and rng2 < 0.25 and street != "river":
            target = int(owed * 3.0) + bet_this_street
            return make_raise(target, stack, bet_this_street, min_raise)

    if can_check and we_are_pfr and street == "flop":
        if tex["dry"]:
            cbet_freq = 0.75
            cbet_size_frac = 0.33
        elif tex["monotone"]:
            cbet_freq = 0.35
            cbet_size_frac = 0.25
        elif tex["texture_score"] > 0.5:
            cbet_freq = 0.50
            cbet_size_frac = 0.55
        else:
            cbet_freq = 0.60
            cbet_size_frac = 0.45

        if n_opp >= 3:
            cbet_freq -= 0.25
            if equity < 0.40:
                cbet_freq = 0.0

        if equity > 0.65:
            cbet_freq = max(cbet_freq, 0.85)
        elif equity > 0.50:
            cbet_freq = max(cbet_freq, cbet_freq + 0.10)
        elif equity < 0.30 and not has_draw:
            cbet_freq *= 0.4

        if opp_prof.get("fold_to_bet", 0.45) > 0.55:
            cbet_freq = min(1.0, cbet_freq + 0.15)

        if rng < cbet_freq:
            bet_amt = int(pot * cbet_size_frac)
            target = max(min_raise, bet_amt + bet_this_street)
            _hand_state["cbet_made"] = True
            return make_raise(target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if can_check and we_are_pfr and street == "turn" and _hand_state["cbet_made"]:
        barrel_freq = 0.0

        if equity > 0.60:
            barrel_freq = 0.80
        elif equity > 0.45:
            barrel_freq = 0.55
        elif has_draw and outs >= 8:
            barrel_freq = 0.50
        elif equity > 0.35:
            barrel_freq = 0.25

        if tex["texture_score"] > 0.5:
            barrel_freq *= 0.8

        if opp_prof.get("type") == "loose_passive" and equity < 0.50:
            barrel_freq *= 0.4

        if rng < barrel_freq:
            size_frac = 0.55 + rng3 * 0.15
            bet_amt = int(pot * size_frac)
            target = max(min_raise, bet_amt + bet_this_street)
            _hand_state["barrel_turn"] = True
            return make_raise(target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if can_check and street == "river":
        if equity > 0.75:
            size_frac = 0.70 + rng3 * 0.15
            if opp_prof.get("type") == "loose_passive":
                size_frac = min(0.90, size_frac + 0.10)
            bet_amt = int(pot * size_frac)
            target = max(min_raise, bet_amt + bet_this_street)
            return make_raise(target, stack, bet_this_street, min_raise)

        if equity > 0.55:
            if rng < 0.65:
                size_frac = 0.40 + rng3 * 0.10
                bet_amt = int(pot * size_frac)
                target = max(min_raise, bet_amt + bet_this_street)
                return make_raise(target, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if equity < 0.25:
            bluff_size_frac = 0.70
            bluff_freq = 0.22
            if we_are_pfr and _hand_state["barrel_turn"]:
                bluff_freq = 0.28
            if opp_prof.get("fold_to_bet", 0.45) > 0.55:
                bluff_freq += 0.10

            has_blocker = any(c[0] in ('A', 'K') for c in cards)
            busted_draw = has_draw

            if (has_blocker or busted_draw) and rng2 < bluff_freq:
                bet_amt = int(pot * bluff_size_frac)
                target = max(min_raise, bet_amt + bet_this_street)
                return make_raise(target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if can_check:
        if equity > 0.70:
            size_frac = optimal_bet_size(equity, pot, stack, min_raise, street, opp_prof) / max(pot, 1)
            bet_amt = int(pot * min(0.80, max(0.40, size_frac)))
            target = max(min_raise, bet_amt + bet_this_street)
            return make_raise(target, stack, bet_this_street, min_raise)

        if equity > 0.55 and in_position:
            if rng < 0.55:
                bet_amt = int(pot * 0.45)
                target = max(min_raise, bet_amt + bet_this_street)
                return make_raise(target, stack, bet_this_street, min_raise)

        if has_draw and outs >= 8 and street != "river":
            if rng < 0.50:
                bet_amt = int(pot * 0.55)
                target = max(min_raise, bet_amt + bet_this_street)
                return make_raise(target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if owed > 0:
        if equity > 0.80:
            if rng < 0.60:
                target = int(owed * 2.8) + bet_this_street
                return make_raise(target, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if equity > 0.65:
            if equity > 0.72 and rng2 < 0.30:
                target = int(owed * 2.5) + bet_this_street
                return make_raise(target, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if eff_equity > pot_odds + 0.05:
            if k_frac > 0.05 or owed <= pot * 0.3:
                return {"action": "call"}

        if has_draw and street != "river":
            implied_pot = pot + min(stack, pot * 1.5)
            implied_odds = owed / max(implied_pot, 1)
            if d_equity > implied_odds:
                return {"action": "call"}
            if outs >= 12 and owed <= pot * 0.5:
                return {"action": "call"}

        if equity > pot_odds and owed <= pot * 0.25:
            return {"action": "call"}

        return {"action": "fold"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}
