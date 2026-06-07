"""
gen_upper_03 — Elite poker bot for 6-max NLHE.
Monte Carlo equity, position-aware preflop trees, opponent modeling,
adaptive exploitation, board texture, draw detection, SPR awareness,
mixed strategies, short-stack push/fold, heads-up adjustments.
"""

import random
import eval7
from collections import defaultdict

BOT_NAME = "Upper03"


BB = 100
SB = 50
RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
SUITS = "shdc"


HAND_TIERS = {}

def _init_tiers():
    tiers = [
        (1.00, ["AA", "KK", "QQ", "AKs"]),
        (0.90, ["JJ", "AKo", "AQs"]),
        (0.80, ["TT", "AJs", "KQs", "AQo"]),
        (0.70, ["99", "ATs", "KJs", "KTs", "QJs", "JTs", "AJo"]),
        (0.60, ["88", "77", "A9s", "A8s", "A7s", "A5s", "A4s", "KQo", "QTs",
                 "T9s", "98s", "87s", "76s"]),
        (0.48, ["66", "55", "A6s", "A3s", "A2s", "KJo", "KTo", "K9s", "Q9s",
                 "J9s", "T8s", "97s", "86s", "75s", "65s", "54s"]),
        (0.35, ["44", "33", "22", "ATo", "A9o", "A8o", "QJo", "QTo", "JTo",
                 "K8s", "K7s", "K6s", "K5s", "K4s", "Q8s", "J8s", "T7s",
                 "96s", "85s", "74s", "64s", "53s", "43s"]),
        (0.20, ["K3s", "K2s", "Q7s", "Q6s", "Q5s", "Q4s", "Q3s", "Q2s",
                 "J7s", "J6s", "T6s", "95s", "84s", "73s", "63s", "52s",
                 "42s", "32s", "K9o", "K8o", "Q9o", "J9o", "T9o", "98o",
                 "87o", "76o", "65o", "54o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            HAND_TIERS[h] = score

_init_tiers()

PUSH_THRESHOLDS = {
    "early":  0.60,
    "middle": 0.48,
    "late":   0.35,
    "blind":  0.35,
}

CALL_PUSH_THRESHOLD = 0.60


class OpponentProfile:
    __slots__ = [
        "hands_seen", "vpip", "pfr", "three_bet", "fold_to_3bet",
        "cbet", "fold_to_cbet", "agg_actions", "passive_actions",
        "fold_count", "showdown_count", "went_to_sd",
        "check_raise", "donk_bet", "total_preflop_opportunities",
        "total_3bet_opportunities", "total_cbet_opportunities",
        "total_fold_to_cbet_opportunities", "total_fold_to_3bet_opportunities",
        "total_check_raise_opportunities",
    ]
    def __init__(self):
        self.hands_seen = 0
        self.vpip = 0
        self.pfr = 0
        self.three_bet = 0
        self.fold_to_3bet = 0
        self.cbet = 0
        self.fold_to_cbet = 0
        self.agg_actions = 0
        self.passive_actions = 0
        self.fold_count = 0
        self.showdown_count = 0
        self.went_to_sd = 0
        self.check_raise = 0
        self.donk_bet = 0
        self.total_preflop_opportunities = 0
        self.total_3bet_opportunities = 0
        self.total_cbet_opportunities = 0
        self.total_fold_to_cbet_opportunities = 0
        self.total_fold_to_3bet_opportunities = 0
        self.total_check_raise_opportunities = 0

    def vpip_pct(self):
        return self.vpip / max(self.total_preflop_opportunities, 1)

    def pfr_pct(self):
        return self.pfr / max(self.total_preflop_opportunities, 1)

    def three_bet_pct(self):
        return self.three_bet / max(self.total_3bet_opportunities, 1)

    def fold_to_3bet_pct(self):
        return self.fold_to_3bet / max(self.total_fold_to_3bet_opportunities, 1)

    def cbet_pct(self):
        return self.cbet / max(self.total_cbet_opportunities, 1)

    def fold_to_cbet_pct(self):
        return self.fold_to_cbet / max(self.total_fold_to_cbet_opportunities, 1)

    def aggression_factor(self):
        return self.agg_actions / max(self.passive_actions, 1)

    def fold_pct(self):
        total = self.agg_actions + self.passive_actions + self.fold_count
        return self.fold_count / max(total, 1)

    def wtsd_pct(self):
        return self.went_to_sd / max(self.showdown_count, 1)

    def classify(self):
        """Returns (type, confidence) where confidence is 0-1."""
        n = self.hands_seen
        if n < 8:
            return "unknown", 0.0
        confidence = min(1.0, n / 60.0)
        v = self.vpip_pct()
        a = self.aggression_factor()
        if v > 0.45 and a > 1.5:
            return "maniac", confidence
        if v > 0.45 and a <= 1.5:
            return "station", confidence
        if v < 0.22 and a > 1.2:
            return "tag", confidence
        if v < 0.22:
            return "nit", confidence
        if a > 1.3:
            return "lag", confidence
        return "passive_fish", confidence

_opponent_db = defaultdict(OpponentProfile)
_hand_tracker = {}
_last_hand_id = None
_pfr_seat = {}
_my_bot_id = None
_hand_count = 0


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    v1, v2 = RANK_VAL[r1], RANK_VAL[r2]
    if v1 > v2:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position(seat, players):
    active_seats = sorted(
        [p["seat"] for p in players if p["state"] not in ("busted",) and p["stack"] > 0 or p["seat"] == seat]
    )
    n = len(active_seats)
    if n <= 1:
        return "late"
    if seat not in active_seats:
        return "late"
    idx = active_seats.index(seat)
    if n == 2:
        return "late"
    frac = idx / max(n - 1, 1)
    if frac <= 0.25:
        return "early"
    if frac <= 0.50:
        return "middle"
    if frac <= 0.80:
        return "late"
    return "blind"


def get_num_active(players, my_seat):
    """Count non-folded opponents."""
    return sum(1 for p in players if not p["is_folded"] and p["seat"] != my_seat
               and p["state"] != "busted")


def get_effective_stack(players, my_stack, my_seat):
    """Effective stack = min of my stack and largest opponent stack."""
    opp_stacks = [p["stack"] for p in players if not p["is_folded"]
                  and p["seat"] != my_seat and p["state"] != "busted"]
    if not opp_stacks:
        return my_stack
    return min(my_stack, max(opp_stacks))


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=1200):
    """Fast MC equity estimation using eval7."""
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
        ptr = 0
        full_board = bd + live[ptr:ptr + cards_needed_board]
        ptr += cards_needed_board
        my_score = eval7.evaluate(my + full_board)
        best_opp = -1
        opp_tie = False
        for _ in range(n_opponents):
            opp_hand = live[ptr:ptr + 2]
            ptr += 2
            opp_score = eval7.evaluate(list(opp_hand) + full_board)
            if opp_score > best_opp:
                best_opp = opp_score
                opp_tie = False
            elif opp_score == best_opp:
                opp_tie = True
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            ties += 1.0
    return (wins + ties * 0.5) / n_samples


def quick_preflop_equity(my_cards_str, n_opponents, n_samples=800):
    """Preflop equity with no board cards."""
    return monte_carlo_equity(my_cards_str, [], n_opponents, n_samples)


def analyze_board(board, my_cards):
    """Returns a dict of board texture features."""
    if not board:
        return {}

    all_cards = my_cards + board
    board_ranks = [RANK_VAL[c[0]] for c in board]
    board_suits = [c[1] for c in board]
    my_ranks = [RANK_VAL[c[0]] for c in my_cards]
    my_suits = [c[1] for c in my_cards]

    tex = {}

    rank_counts = defaultdict(int)
    for r in board_ranks:
        rank_counts[r] += 1
    tex["paired"] = any(v >= 2 for v in rank_counts.values())
    tex["trips_on_board"] = any(v >= 3 for v in rank_counts.values())

    suit_counts = defaultdict(int)
    for s in board_suits:
        suit_counts[s] += 1
    max_suit_count = max(suit_counts.values()) if suit_counts else 0
    tex["monotone"] = max_suit_count >= 3 and len(board) == 3
    tex["two_tone"] = max_suit_count == 2 and len(board) >= 3
    tex["rainbow"] = max_suit_count == 1 and len(board) >= 3
    tex["flush_possible"] = max_suit_count >= 3

    tex["flush_draw"] = False
    tex["flush_made"] = False
    for s in my_suits:
        total = sum(1 for c in all_cards if c[1] == s)
        if total >= 5:
            tex["flush_made"] = True
        elif total == 4 and len(board) < 5:
            tex["flush_draw"] = True

    all_rank_set = set()
    for c in all_cards:
        all_rank_set.add(RANK_VAL[c[0]])
    if 0 in all_rank_set:
        all_rank_set.add(13)

    tex["straight_draw"] = False
    tex["oesd"] = False
    tex["gutshot"] = False
    my_rank_set = set(my_ranks)
    if 0 in my_rank_set:
        my_rank_set.add(13)

    for start in range(14):
        window = set(range(start, start + 5))
        overlap = all_rank_set & window
        my_overlap = my_rank_set & window
        if len(overlap) == 5:
            pass
        elif len(overlap) == 4 and len(board) < 5 and my_overlap:
            tex["straight_draw"] = True
            missing = window - all_rank_set
            if len(missing) == 1:
                m = missing.pop()
                if m == start or m == start + 4:
                    tex["oesd"] = True
                else:
                    tex["gutshot"] = True

    sorted_ranks = sorted(set(board_ranks))
    gaps = sum(1 for i in range(len(sorted_ranks) - 1) if sorted_ranks[i+1] - sorted_ranks[i] <= 2)
    tex["connected"] = gaps >= 2 if len(board) >= 3 else False

    tex["high_board"] = sum(1 for r in board_ranks if r <= 4) >= 2
    tex["low_board"] = all(r >= 7 for r in board_ranks)

    if board_ranks:
        best_board = min(board_ranks)
        tex["overcards"] = sum(1 for r in my_ranks if r < best_board)
    else:
        tex["overcards"] = 0

    wetness = 0.0
    if tex["connected"]:
        wetness += 0.3
    if not tex["rainbow"]:
        wetness += 0.3
    if tex["flush_possible"]:
        wetness += 0.2
    if not tex["paired"]:
        wetness += 0.1
    if tex["high_board"]:
        wetness += 0.1
    tex["wetness"] = min(1.0, wetness)

    return tex


def update_opponent_stats(game_state):
    """Track opponent actions from action_log. Called once per new hand_id."""
    global _hand_tracker, _pfr_seat, _my_bot_id, _hand_count

    hand_id = game_state.get("hand_id", "")
    my_seat = game_state["seat_to_act"]
    players = game_state["players"]

    for p in players:
        if p["seat"] == my_seat:
            _my_bot_id = p.get("bot_id")
            break

    if hand_id not in _hand_tracker:
        _hand_tracker[hand_id] = set()
        _hand_count += 1
        for p in players:
            bid = p.get("bot_id")
            if bid and bid != _my_bot_id and p["state"] != "busted":
                _opponent_db[bid].hands_seen += 1
                _opponent_db[bid].total_preflop_opportunities += 1

    action_log = game_state.get("action_log", [])
    processed = _hand_tracker[hand_id]

    has_pf_raise = False
    pf_raiser_seat = None
    for i, entry in enumerate(action_log):
        street = entry.get("street", "preflop")
        if street == "preflop" and entry.get("action") in ("raise", "all_in"):
            if not has_pf_raise:
                has_pf_raise = True
            pf_raiser_seat = entry.get("seat")

    if hand_id not in _pfr_seat and pf_raiser_seat is not None:
        _pfr_seat[hand_id] = pf_raiser_seat

    for i, entry in enumerate(action_log):
        if i in processed:
            continue
        processed.add(i)

        seat = entry.get("seat")
        action = entry.get("action", "")
        street = entry.get("street", "preflop")
        amount = entry.get("amount", 0)

        bot_id = None
        for p in players:
            if p["seat"] == seat:
                bot_id = p.get("bot_id")
                break

        if not bot_id or bot_id == _my_bot_id:
            continue

        prof = _opponent_db[bot_id]

        if street == "preflop":
            if action in ("raise", "all_in"):
                prof.vpip += 1
                prof.pfr += 1
                prof.agg_actions += 1
                prior_raises = sum(1 for j in range(i) if action_log[j].get("street") == "preflop"
                                   and action_log[j].get("action") in ("raise", "all_in"))
                if prior_raises >= 1:
                    prof.three_bet += 1
                if prior_raises == 0:
                    for p2 in players:
                        b2 = p2.get("bot_id")
                        if b2 and b2 != _my_bot_id and b2 != bot_id and p2["state"] != "busted":
                            _opponent_db[b2].total_3bet_opportunities += 1
            elif action == "call":
                prof.vpip += 1
                prof.passive_actions += 1
            elif action == "fold":
                prof.fold_count += 1
                prior_raises = sum(1 for j in range(i) if action_log[j].get("street") == "preflop"
                                   and action_log[j].get("action") in ("raise", "all_in"))
                if prior_raises >= 2 and any(action_log[j].get("seat") == seat and
                    action_log[j].get("action") in ("raise", "all_in") for j in range(i)):
                    prof.fold_to_3bet += 1
                    prof.total_fold_to_3bet_opportunities += 1
        else:
            if action in ("raise", "all_in"):
                prof.agg_actions += 1
            elif action == "call":
                prof.passive_actions += 1
            elif action == "fold":
                prof.fold_count += 1
                if street == "flop" and _pfr_seat.get(hand_id) is not None:
                    pfr = _pfr_seat[hand_id]
                    if pfr != seat:
                        pfr_bet_flop = any(
                            action_log[j].get("seat") == pfr and
                            action_log[j].get("street") == "flop" and
                            action_log[j].get("action") in ("raise", "all_in")
                            for j in range(i)
                        )
                        if pfr_bet_flop:
                            prof.fold_to_cbet += 1
                            prof.total_fold_to_cbet_opportunities += 1

            if street == "flop" and action in ("raise", "all_in"):
                if _pfr_seat.get(hand_id) == seat:
                    prof.cbet += 1
                    prof.total_cbet_opportunities += 1


def get_villain_profile(game_state):
    """Get the primary villain's profile (the one who bet/raised last, or strongest opponent)."""
    players = game_state["players"]
    my_seat = game_state["seat_to_act"]
    action_log = game_state.get("action_log", [])

    last_agg_bid = None
    for entry in reversed(action_log):
        if entry.get("action") in ("raise", "all_in") and entry.get("seat") != my_seat:
            for p in players:
                if p["seat"] == entry["seat"]:
                    last_agg_bid = p.get("bot_id")
                    break
            if last_agg_bid:
                break

    if last_agg_bid and last_agg_bid in _opponent_db:
        return _opponent_db[last_agg_bid]

    active_bids = [p.get("bot_id") for p in players if not p["is_folded"]
                   and p["seat"] != my_seat and p.get("bot_id")]
    if active_bids:
        best = max(active_bids, key=lambda b: _opponent_db[b].hands_seen)
        if _opponent_db[best].hands_seen > 0:
            return _opponent_db[best]

    return None


def make_raise(target, stack, bet_this_street, min_raise):
    """Create a raise action, snapping to min_raise and checking for all-in."""
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def bet_size(pot, fraction, stack, bet_this_street, min_raise):
    """Bet a fraction of pot."""
    target = int(pot * fraction) + bet_this_street
    return make_raise(target, stack, bet_this_street, min_raise)


def mix(actions_with_weights):
    """Choose action from weighted list: [(action_dict, weight), ...]"""
    total = sum(w for _, w in actions_with_weights)
    r = random.random() * total
    cumulative = 0
    for action, weight in actions_with_weights:
        cumulative += weight
        if r <= cumulative:
            return action
    return actions_with_weights[-1][0]


def exploit_adjustments(villain_profile, equity, game_state):
    """Return adjustment multipliers based on opponent tendencies."""
    if villain_profile is None:
        return {
            "bluff_freq": 1.0,
            "value_threshold": 0.0,
            "call_adjust": 0.0,
            "raise_size_mult": 1.0,
            "cbet_freq_mult": 1.0,
        }

    vtype, confidence = villain_profile.classify()

    adj = {
        "bluff_freq": 1.0,
        "value_threshold": 0.0,
        "call_adjust": 0.0,
        "raise_size_mult": 1.0,
        "cbet_freq_mult": 1.0,
    }

    if confidence < 0.15:
        return adj

    scale = confidence

    if vtype == "nit":
        adj["bluff_freq"] = 1.0 + 0.6 * scale
        adj["value_threshold"] = 0.05 * scale
        adj["call_adjust"] = -0.05 * scale
        adj["cbet_freq_mult"] = 1.0 + 0.3 * scale
    elif vtype == "station":
        adj["bluff_freq"] = 1.0 - 0.7 * scale
        adj["value_threshold"] = -0.08 * scale
        adj["call_adjust"] = 0.0
        adj["raise_size_mult"] = 1.0 + 0.25 * scale
        adj["cbet_freq_mult"] = 1.0 - 0.2 * scale
    elif vtype == "maniac":
        adj["bluff_freq"] = 1.0 - 0.5 * scale
        adj["value_threshold"] = -0.1 * scale
        adj["call_adjust"] = 0.08 * scale
        adj["raise_size_mult"] = 1.0 + 0.15 * scale
    elif vtype == "lag":
        adj["bluff_freq"] = 1.0 - 0.3 * scale
        adj["call_adjust"] = 0.05 * scale
        adj["value_threshold"] = -0.05 * scale
    elif vtype == "tag":
        adj["bluff_freq"] = 1.0 + 0.2 * scale
        adj["call_adjust"] = -0.03 * scale
        adj["cbet_freq_mult"] = 1.0 + 0.15 * scale
    elif vtype == "passive_fish":
        adj["bluff_freq"] = 1.0 + 0.3 * scale
        adj["value_threshold"] = -0.05 * scale
        adj["cbet_freq_mult"] = 1.0 + 0.2 * scale

    if villain_profile.hands_seen >= 15:
        fold_pct = villain_profile.fold_pct()
        if fold_pct > 0.55:
            adj["bluff_freq"] = max(adj["bluff_freq"], 1.0 + (fold_pct - 0.4) * scale)
        if villain_profile.total_fold_to_cbet_opportunities >= 5:
            ftcb = villain_profile.fold_to_cbet_pct()
            if ftcb > 0.6:
                adj["cbet_freq_mult"] = max(adj["cbet_freq_mult"], 1.0 + (ftcb - 0.4) * scale)

    return adj


_my_pfr_this_hand = False
_my_last_hand_id = None
_my_was_aggressor = {}


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}
    try:
        return _decide_inner(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        return {"action": "fold"}


def _decide_inner(game_state):
    global _my_pfr_this_hand, _my_last_hand_id

    hand_id = game_state.get("hand_id", "")
    street = game_state["street"]
    my_seat = game_state["seat_to_act"]
    cards = game_state["your_cards"]
    board = game_state.get("community_cards", [])
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    can_check = game_state["can_check"]
    current_bet = game_state["current_bet"]
    players = game_state["players"]
    action_log = game_state.get("action_log", [])

    if hand_id != _my_last_hand_id:
        _my_pfr_this_hand = False
        _my_last_hand_id = hand_id
        update_opponent_stats(game_state)
    else:
        update_opponent_stats(game_state)

    hand = canonical_hand(cards)
    tier = HAND_TIERS.get(hand, 0.10)
    position = get_position(my_seat, players)
    n_opponents = get_num_active(players, my_seat)
    eff_stack = get_effective_stack(players, stack, my_seat)
    spr = eff_stack / max(pot, 1)
    bb_remaining = stack / BB
    pot_odds = owed / max(pot + owed, 1)

    villain = get_villain_profile(game_state)
    exploit = exploit_adjustments(villain, 0.5, game_state)

    was_pfr = _my_pfr_this_hand


    if bb_remaining < 12 and street == "preflop":
        push_thresh = PUSH_THRESHOLDS.get(position, 0.48)

        if n_opponents <= 1:
            push_thresh -= 0.10
        elif n_opponents >= 4:
            push_thresh += 0.08

        if current_bet > BB:
            if tier >= CALL_PUSH_THRESHOLD:
                return {"action": "all_in"}
            if tier >= 0.48 and owed < stack * 0.3:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}

        if tier >= push_thresh:
            _my_pfr_this_hand = True
            return {"action": "all_in"}

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if street == "preflop":
        return _preflop(game_state, hand, tier, position, n_opponents,
                        stack, owed, min_raise, bet_this_street, pot,
                        current_bet, can_check, exploit, villain, bb_remaining, players)


    return _postflop(game_state, cards, board, street, position, n_opponents,
                     stack, owed, min_raise, bet_this_street, pot, current_bet,
                     can_check, exploit, villain, spr, was_pfr, pot_odds, tier)


def _preflop(game_state, hand, tier, position, n_opponents, stack, owed,
             min_raise, bet_this_street, pot, current_bet, can_check,
             exploit, villain, bb_remaining, players):
    global _my_pfr_this_hand

    facing_raise = current_bet > BB
    action_log = game_state.get("action_log", [])
    pf_raise_count = sum(1 for e in action_log if e.get("street") == "preflop"
                         and e.get("action") in ("raise", "all_in"))
    facing_3bet = pf_raise_count >= 2
    facing_4bet = pf_raise_count >= 3

    pos_adj = {
        "early": -0.08,
        "middle": -0.02,
        "late": 0.10,
        "blind": 0.04,
    }.get(position, 0)

    adj_tier = tier + pos_adj

    if n_opponents <= 1:
        return _preflop_hu(hand, tier, adj_tier, stack, owed, min_raise,
                           bet_this_street, pot, current_bet, can_check,
                           facing_raise, facing_3bet, exploit, villain, bb_remaining)

    if facing_4bet:
        if tier >= 1.0:
            return {"action": "all_in"}
        if tier >= 0.90:
            if bb_remaining < 40:
                return {"action": "all_in"}
            return {"action": "call"}
        if tier >= 0.80 and owed < stack * 0.25:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 1.0:
            _my_pfr_this_hand = True
            four_bet_size = current_bet * 2.3
            return make_raise(four_bet_size, stack, bet_this_street, min_raise)
        if tier >= 0.90:
            if random.random() < 0.35:
                _my_pfr_this_hand = True
                return make_raise(current_bet * 2.3, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if tier >= 0.70:
            if position in ("late", "blind"):
                return {"action": "call"}
            if tier >= 0.80:
                return {"action": "call"}
            if random.random() < 0.5:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if tier >= 0.60 and owed < pot * 0.25:
            return {"action": "call"}
        if villain and villain.hands_seen >= 15:
            if villain.three_bet_pct() > 0.12:
                if tier >= 0.48:
                    return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.90:
            _my_pfr_this_hand = True
            three_bet_size = current_bet * 3.0
            if position in ("early", "middle"):
                three_bet_size = current_bet * 3.2
            return make_raise(three_bet_size, stack, bet_this_street, min_raise)
        if tier >= 0.80:
            if position == "late" and random.random() < 0.45:
                _my_pfr_this_hand = True
                return make_raise(current_bet * 3.0, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if tier >= 0.60 and position == "late" and exploit["bluff_freq"] > 1.3:
            if random.random() < 0.25 * (exploit["bluff_freq"] - 1.0):
                _my_pfr_this_hand = True
                return make_raise(current_bet * 3.0, stack, bet_this_street, min_raise)

        if tier >= 0.60:
            return {"action": "call"}
        if tier >= 0.48:
            if position == "late":
                return {"action": "call"}
            if owed <= pot * 0.2:
                return {"action": "call"}
            if can_check:
                return {"action": "check"}
            return {"action": "fold"}
        if tier >= 0.35 and position == "late" and owed <= pot * 0.18:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if adj_tier >= 0.48:
        _my_pfr_this_hand = True
        if position == "early":
            open_size = 2.5 * BB + bet_this_street
        elif position == "middle":
            open_size = 2.3 * BB + bet_this_street
        else:
            open_size = 2.2 * BB + bet_this_street
        return make_raise(open_size, stack, bet_this_street, min_raise)

    if position == "late" and adj_tier >= 0.30:
        _my_pfr_this_hand = True
        steal_freq = 0.75
        if exploit["bluff_freq"] > 1.2:
            steal_freq = min(0.95, steal_freq * exploit["bluff_freq"])
        if random.random() < steal_freq:
            return make_raise(2.2 * BB + bet_this_street, stack, bet_this_street, min_raise)

    if position == "blind" and adj_tier >= 0.35:
        if random.random() < 0.55:
            _my_pfr_this_hand = True
            return make_raise(2.5 * BB + bet_this_street, stack, bet_this_street, min_raise)

    if position in ("late", "blind") and tier >= 0.20 and can_check:
        return {"action": "check"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _preflop_hu(hand, tier, adj_tier, stack, owed, min_raise, bet_this_street,
                pot, current_bet, can_check, facing_raise, facing_3bet,
                exploit, villain, bb_remaining):
    """Heads-up preflop strategy - play much wider."""
    global _my_pfr_this_hand

    hu_adj = tier + 0.18

    if facing_3bet:
        if tier >= 0.90:
            return {"action": "all_in"}
        if tier >= 0.70:
            return {"action": "call"}
        if tier >= 0.48 and owed < pot * 0.3:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if facing_raise:
        if tier >= 0.80:
            _my_pfr_this_hand = True
            return make_raise(current_bet * 3.0, stack, bet_this_street, min_raise)
        if tier >= 0.60:
            if random.random() < 0.3:
                _my_pfr_this_hand = True
                return make_raise(current_bet * 3.0, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if hu_adj >= 0.48:
            return {"action": "call"}
        if owed <= pot * 0.25:
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    if hu_adj >= 0.35:
        _my_pfr_this_hand = True
        return make_raise(2.2 * BB + bet_this_street, stack, bet_this_street, min_raise)

    if random.random() < 0.4:
        _my_pfr_this_hand = True
        return make_raise(2.0 * BB + bet_this_street, stack, bet_this_street, min_raise)

    if can_check:
        return {"action": "check"}
    return {"action": "call"} if owed <= BB else {"action": "fold"}


def _postflop(game_state, cards, board, street, position, n_opponents,
              stack, owed, min_raise, bet_this_street, pot, current_bet,
              can_check, exploit, villain, spr, was_pfr, pot_odds, preflop_tier):

    tex = analyze_board(board, cards)

    if street == "flop":
        samples = 1000
    elif street == "turn":
        samples = 1400
    else:
        samples = 1800

    if n_opponents >= 3:
        samples = int(samples * 0.7)

    equity = monte_carlo_equity(cards, board, max(1, n_opponents), samples)

    eff_equity = equity
    draw_bonus = 0.0
    if street != "river":
        if tex.get("flush_draw") and tex.get("oesd"):
            draw_bonus = 0.12
        elif tex.get("flush_draw"):
            draw_bonus = 0.07
        elif tex.get("oesd"):
            draw_bonus = 0.06
        elif tex.get("gutshot"):
            draw_bonus = 0.03
        elif tex.get("straight_draw"):
            draw_bonus = 0.05

        implied_odds_mult = min(1.5, spr / 4.0) if spr > 1 else 0.5
        draw_bonus *= implied_odds_mult
        eff_equity = min(0.95, equity + draw_bonus)

    has_draw = tex.get("flush_draw") or tex.get("straight_draw") or tex.get("oesd") or tex.get("gutshot")

    call_adj = exploit["call_adjust"]
    bluff_mult = exploit["bluff_freq"]
    value_adj = exploit["value_threshold"]
    size_mult = exploit["raise_size_mult"]
    cbet_mult = exploit["cbet_freq_mult"]

    committed = spr < 2.0
    semi_committed = spr < 4.0

    if committed and equity > 0.45:
        if owed > 0:
            if equity > 0.38:
                return {"action": "all_in"}
        else:
            if equity > 0.55:
                return {"action": "all_in"}

    if can_check and was_pfr and street == "flop":
        return _cbet_decision(equity, pot, stack, bet_this_street, min_raise,
                              n_opponents, tex, position, cbet_mult, size_mult,
                              has_draw, preflop_tier)

    if can_check and was_pfr and street == "turn":
        my_seat = game_state["seat_to_act"]
        action_log = game_state.get("action_log", [])
        bet_flop = any(e.get("seat") == my_seat and e.get("street") == "flop"
                       and e.get("action") in ("raise", "all_in") for e in action_log)
        if not bet_flop and equity > 0.50:
            return bet_size(pot, 0.55 * size_mult, stack, bet_this_street, min_raise)

    if equity > 0.82:
        return _play_monster(equity, pot, stack, bet_this_street, min_raise, owed,
                             can_check, position, street, spr, size_mult, n_opponents)

    if equity > 0.65:
        return _play_strong(equity, pot, stack, bet_this_street, min_raise, owed,
                            can_check, position, street, spr, pot_odds, size_mult,
                            call_adj, value_adj, n_opponents)

    if equity > 0.45:
        return _play_medium(equity, eff_equity, pot, stack, bet_this_street, min_raise,
                            owed, can_check, position, street, spr, pot_odds,
                            has_draw, tex, call_adj, bluff_mult, size_mult, n_opponents)

    if has_draw and street != "river":
        return _play_draw(equity, eff_equity, draw_bonus, pot, stack, bet_this_street,
                          min_raise, owed, can_check, position, pot_odds,
                          tex, bluff_mult, size_mult, n_opponents)

    return _play_weak(equity, eff_equity, pot, stack, bet_this_street, min_raise,
                      owed, can_check, position, street, pot_odds, call_adj,
                      bluff_mult, n_opponents, tex)


def _cbet_decision(equity, pot, stack, bet_this_street, min_raise,
                   n_opponents, tex, position, cbet_mult, size_mult,
                   has_draw, preflop_tier):
    """Decide whether and how much to c-bet on flop."""

    base_freq = 0.65
    base_size = 0.50

    if tex.get("monotone"):
        base_freq = 0.35
        base_size = 0.33
    elif tex.get("trips_on_board"):
        base_freq = 0.70
        base_size = 0.25
    elif tex.get("paired"):
        base_freq = 0.60
        base_size = 0.40
    elif tex.get("wetness", 0) > 0.6:
        base_freq = 0.45
        base_size = 0.55
    elif tex.get("low_board"):
        base_freq = 0.75
        base_size = 0.33

    if n_opponents >= 3:
        base_freq *= 0.55
    elif n_opponents >= 2:
        base_freq *= 0.75

    base_freq = min(0.95, base_freq * cbet_mult)

    if equity > 0.60:
        base_freq = max(base_freq, 0.85)
    elif equity > 0.45:
        base_freq = max(base_freq, 0.65)

    if has_draw and equity < 0.45:
        base_freq = max(base_freq, 0.55)

    if equity < 0.30 and not has_draw:
        base_freq *= 0.5

    if random.random() < base_freq:
        return bet_size(pot, base_size * size_mult, stack, bet_this_street, min_raise)

    return {"action": "check"}


def _play_monster(equity, pot, stack, bet_this_street, min_raise, owed,
                  can_check, position, street, spr, size_mult, n_opponents):
    """Play very strong hands (equity > 0.82)."""

    if can_check and street != "river" and n_opponents <= 2:
        trap_freq = 0.20 if position in ("late",) else 0.08
        if random.random() < trap_freq:
            return {"action": "check"}

    if owed > 0:
        if spr < 3.0:
            return {"action": "all_in"}
        if random.random() < 0.15 and street != "river":
            return {"action": "call"}
        raise_to = int(owed * 2.8 + bet_this_street)
        return make_raise(raise_to, stack, bet_this_street, min_raise)

    if street == "river":
        sizing = 0.75 * size_mult
    else:
        sizing = 0.65 * size_mult

    return bet_size(pot, sizing, stack, bet_this_street, min_raise)


def _play_strong(equity, pot, stack, bet_this_street, min_raise, owed,
                 can_check, position, street, spr, pot_odds, size_mult,
                 call_adj, value_adj, n_opponents):
    """Play strong hands (equity 0.65-0.82)."""

    if can_check:
        if equity > 0.72:
            sizing = 0.55 + (equity - 0.65) * 1.5
            sizing = min(0.80, sizing) * size_mult
            return bet_size(pot, sizing, stack, bet_this_street, min_raise)
        if position in ("late",) and random.random() < 0.65:
            return bet_size(pot, 0.50 * size_mult, stack, bet_this_street, min_raise)
        if random.random() < 0.45:
            return bet_size(pot, 0.45 * size_mult, stack, bet_this_street, min_raise)
        return {"action": "check"}

    adj_equity = equity + call_adj + value_adj
    if adj_equity > pot_odds + 0.05:
        if spr < 3.0 and equity > 0.72:
            return {"action": "all_in"}
        if equity > 0.75 and random.random() < 0.35:
            raise_to = int(owed * 2.5 + bet_this_street)
            return make_raise(raise_to, stack, bet_this_street, min_raise)
        return {"action": "call"}
    if adj_equity > pot_odds - 0.03:
        if random.random() < 0.6:
            return {"action": "call"}
    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_medium(equity, eff_equity, pot, stack, bet_this_street, min_raise,
                 owed, can_check, position, street, spr, pot_odds,
                 has_draw, tex, call_adj, bluff_mult, size_mult, n_opponents):
    """Play medium hands (equity 0.45-0.65)."""

    if can_check:
        if position in ("late",) and equity > 0.55 and n_opponents <= 2:
            if random.random() < 0.50:
                return bet_size(pot, 0.40 * size_mult, stack, bet_this_street, min_raise)
        if street == "river" and equity > 0.50 and n_opponents <= 2:
            if random.random() < 0.35:
                return bet_size(pot, 0.30, stack, bet_this_street, min_raise)
        return {"action": "check"}

    adj_equity = eff_equity + call_adj
    if adj_equity > pot_odds + 0.02:
        return {"action": "call"}
    if adj_equity > pot_odds - 0.05:
        call_pct = 0.40
        if position in ("late",):
            call_pct += 0.15
        if has_draw and street != "river":
            call_pct += 0.20
        if random.random() < call_pct:
            return {"action": "call"}
    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_draw(equity, eff_equity, draw_bonus, pot, stack, bet_this_street,
               min_raise, owed, can_check, position, pot_odds,
               tex, bluff_mult, size_mult, n_opponents):
    """Play drawing hands with semi-bluff logic."""

    combo_draw = tex.get("flush_draw") and (tex.get("oesd") or tex.get("straight_draw"))

    if can_check:
        bluff_freq = 0.40
        if combo_draw:
            bluff_freq = 0.65
        elif tex.get("flush_draw"):
            bluff_freq = 0.45
        elif tex.get("oesd"):
            bluff_freq = 0.45
        elif tex.get("gutshot"):
            bluff_freq = 0.25

        if position in ("late",):
            bluff_freq += 0.10
        if n_opponents >= 3:
            bluff_freq *= 0.5

        bluff_freq = min(0.85, bluff_freq * bluff_mult)

        if random.random() < bluff_freq:
            sizing = 0.55 if combo_draw else 0.50
            return bet_size(pot, sizing * size_mult, stack, bet_this_street, min_raise)
        return {"action": "check"}

    if combo_draw and eff_equity > pot_odds:
        if random.random() < 0.35 * bluff_mult and n_opponents <= 2:
            raise_to = int(owed * 2.5 + bet_this_street)
            return make_raise(raise_to, stack, bet_this_street, min_raise)
        return {"action": "call"}

    if eff_equity > pot_odds:
        return {"action": "call"}

    if draw_bonus > 0.04 and owed < pot * 0.35:
        return {"action": "call"}

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _play_weak(equity, eff_equity, pot, stack, bet_this_street, min_raise,
               owed, can_check, position, street, pot_odds, call_adj,
               bluff_mult, n_opponents, tex):
    """Play weak hands - mostly fold, occasionally bluff."""

    if can_check:
        if position in ("late",) and n_opponents <= 2 and street != "river":
            bluff_freq = 0.15 * bluff_mult
            if tex.get("wetness", 0.5) < 0.3:
                bluff_freq *= 1.5
            if random.random() < bluff_freq:
                return bet_size(pot, 0.50, stack, bet_this_street, min_raise)

        if street == "river" and position in ("late",) and n_opponents <= 1:
            bluff_freq = 0.12 * bluff_mult
            if tex.get("flush_possible") or tex.get("connected"):
                bluff_freq *= 1.8
            if random.random() < bluff_freq:
                return bet_size(pot, 0.65, stack, bet_this_street, min_raise)

        return {"action": "check"}

    adj_equity = eff_equity + call_adj
    if adj_equity > pot_odds + 0.02:
        return {"action": "call"}

    if n_opponents <= 1 and random.random() < 0.04 * bluff_mult:
        if owed < pot * 0.6:
            raise_to = int(owed * 2.5 + bet_this_street)
            return make_raise(raise_to, stack, bet_this_street, min_raise)

    return {"action": "fold"}
