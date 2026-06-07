"""
gen_upper_02 — Advanced GTO-inspired NLHE 6-max bot.
Monte Carlo equity with high sample counts, GTO preflop charts with mixed strategies,
Bayesian opponent profiling (VPIP/PFR/AF/fold-to-cbet/WTSD), exploitation scaling,
board texture analysis, draw equity with implied odds, range-based bet sizing,
check-raise lines, delayed c-bets, river polarization.
"""
import random
import math
import eval7

BOT_NAME = "GenUpper02"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
RANK_NUM = {"2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8,
            "9": 9, "T": 10, "J": 11, "Q": 12, "K": 13, "A": 14}
BB = 100
SB = 50


PREFLOP_STRENGTH = {}

def _build_preflop():
    tiers = [
        (1.00, ["AA"]),
        (0.97, ["KK"]),
        (0.94, ["QQ", "AKs"]),
        (0.91, ["JJ", "AKo"]),
        (0.88, ["TT", "AQs"]),
        (0.85, ["AQo", "AJs", "KQs"]),
        (0.82, ["99", "ATs", "KJs", "KQo"]),
        (0.78, ["AJo", "A9s", "KTs", "QJs", "JTs"]),
        (0.74, ["88", "ATo", "A8s", "KJo", "QTs", "T9s"]),
        (0.70, ["77", "A7s", "A5s", "A6s", "K9s", "KTo", "QJo", "J9s", "98s"]),
        (0.64, ["66", "A4s", "A3s", "A2s", "Q9s", "QTo", "JTo", "T8s", "87s", "76s"]),
        (0.56, ["55", "A9o", "A8o", "K8s", "K7s", "J8s", "97s", "86s", "75s", "65s", "54s"]),
        (0.48, ["44", "A7o", "A5o", "A6o", "K6s", "K5s", "Q8s", "T7s", "96s", "85s", "64s", "53s"]),
        (0.40, ["33", "22", "A4o", "A3o", "A2o", "K4s", "K3s", "K2s", "K9o", "Q7s", "Q6s",
                 "J7s", "T6s", "95s", "84s", "74s", "43s"]),
        (0.30, ["K8o", "K7o", "K6o", "Q9o", "Q5s", "Q4s", "J9o", "J6s", "T9o", "98o",
                 "87o", "76o", "65o", "54o", "63s", "52s", "42s"]),
        (0.20, ["K5o", "K4o", "K3o", "K2o", "Q8o", "Q7o", "Q3s", "Q2s", "J8o", "J5s",
                 "T8o", "T5s", "97o", "86o", "75o", "64o", "53o", "43o"]),
    ]
    for score, hands in tiers:
        for h in hands:
            PREFLOP_STRENGTH[h] = score

_build_preflop()


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def get_position_category(seat, players):
    active_seats = sorted([p["seat"] for p in players if p["state"] == "active" or p["state"] == "all_in"])
    n = len(active_seats)
    if n <= 2:
        return "btn"
    try:
        idx = active_seats.index(seat)
    except ValueError:
        return "middle"
    frac = idx / max(n - 1, 1)
    if frac <= 0.2:
        return "ep"
    if frac <= 0.5:
        return "mp"
    if frac <= 0.75:
        return "co"
    return "btn"


def position_multiplier(pos):
    return {"ep": -0.10, "mp": -0.03, "co": 0.06, "btn": 0.12}.get(pos, 0.0)


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
        dead = set(my + bd)
        live = [c for c in eval7.Deck().cards if c not in dead]
        cards_needed_board = 5 - len(bd)
        total_needed = cards_needed_board + n_opponents * 2

        if len(live) < total_needed:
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


def analyze_board(board):
    if not board:
        return {"wet": 0.0, "paired": False, "monotone": False, "two_tone": False,
                "connected": 0.0, "high_card_heavy": False, "flush_possible": False,
                "straight_possible": False}

    ranks = [RANK_NUM.get(c[0], 0) for c in board]
    suits = [c[1] for c in board]
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    max_suit = max(suit_counts.values()) if suit_counts else 0
    monotone = max_suit >= 3 and len(board) >= 3
    two_tone = max_suit >= 2 and not monotone
    flush_possible = max_suit >= 3
    paired = len(ranks) != len(set(ranks))

    sorted_ranks = sorted(set(ranks))
    if 14 in sorted_ranks:
        sorted_ranks_ext = [1] + sorted_ranks
    else:
        sorted_ranks_ext = sorted_ranks
    gaps = 0
    if len(sorted_ranks_ext) >= 2:
        for i in range(len(sorted_ranks_ext) - 1):
            diff = sorted_ranks_ext[i + 1] - sorted_ranks_ext[i]
            if diff <= 2:
                gaps += 1
    connected = gaps / max(len(sorted_ranks) - 1, 1) if len(sorted_ranks) > 1 else 0.0

    straight_possible = False
    all_r = sorted(set(sorted_ranks_ext))
    for i in range(len(all_r)):
        window = [r for r in all_r if all_r[i] <= r <= all_r[i] + 4]
        if len(window) >= 3:
            straight_possible = True
            break

    high_card_heavy = sum(1 for r in ranks if r >= 10) >= 2

    wetness = 0.0
    if two_tone:
        wetness += 0.2
    if monotone:
        wetness += 0.4
    if connected > 0.3:
        wetness += 0.25
    if straight_possible:
        wetness += 0.15
    if not paired:
        wetness += 0.1
    wetness = min(wetness, 1.0)

    return {
        "wet": wetness,
        "paired": paired,
        "monotone": monotone,
        "two_tone": two_tone,
        "connected": connected,
        "high_card_heavy": high_card_heavy,
        "flush_possible": flush_possible,
        "straight_possible": straight_possible,
    }


def detect_draws(my_cards, board):
    if not board or len(board) >= 5:
        return {"flush_draw": False, "oesd": False, "gutshot": False, "combo_draw": False,
                "backdoor_flush": False, "draw_outs": 0}

    all_cards = my_cards + board
    suits_all = [c[1] for c in all_cards]
    my_suits = [c[1] for c in my_cards]
    suit_counts = {}
    for s in suits_all:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    flush_draw = False
    backdoor_flush = False
    for s in my_suits:
        if suit_counts.get(s, 0) == 4 and len(board) <= 4:
            flush_draw = True
        if suit_counts.get(s, 0) == 3 and len(board) == 3:
            backdoor_flush = True

    all_ranks = set()
    for c in all_cards:
        all_ranks.add(RANK_NUM.get(c[0], 0))
    if 14 in all_ranks:
        all_ranks.add(1)

    my_rank_nums = set()
    for c in my_cards:
        my_rank_nums.add(RANK_NUM.get(c[0], 0))
    if 14 in my_rank_nums:
        my_rank_nums.add(1)

    oesd = False
    gutshot = False
    for start in range(1, 11):
        window = set(range(start, start + 5))
        overlap = all_ranks & window
        my_contrib = my_rank_nums & window
        if len(overlap) >= 4 and len(my_contrib) >= 1:
            missing = window - all_ranks
            if len(missing) == 1:
                oesd = True
            elif len(missing) == 1:
                gutshot = True
        if len(overlap) == 4 and len(my_contrib) >= 1 and not oesd:
            gutshot = True

    sorted_all = sorted(all_ranks)
    for i in range(len(sorted_all)):
        consec = [sorted_all[i]]
        for j in range(i + 1, len(sorted_all)):
            if sorted_all[j] - consec[-1] <= 1:
                consec.append(sorted_all[j])
            else:
                break
        if len(consec) >= 4:
            if any(r in my_rank_nums for r in consec):
                low_open = consec[0] - 1 >= 1
                high_open = consec[-1] + 1 <= 14
                if low_open and high_open:
                    oesd = True
                elif low_open or high_open:
                    if not oesd:
                        gutshot = True

    combo_draw = flush_draw and (oesd or gutshot)

    draw_outs = 0
    if flush_draw:
        draw_outs += 9
    if oesd:
        draw_outs += 8
    elif gutshot:
        draw_outs += 4
    if flush_draw and oesd:
        draw_outs = 15

    return {
        "flush_draw": flush_draw,
        "oesd": oesd,
        "gutshot": gutshot,
        "combo_draw": combo_draw,
        "backdoor_flush": backdoor_flush,
        "draw_outs": draw_outs,
    }


def draw_equity_with_implied(draws, street, pot, stack_behind):
    """Approximate equity from draws including implied odds."""
    if street == "river":
        return 0.0
    outs = draws["draw_outs"]
    if outs == 0:
        return 0.0

    cards_to_come = 2 if street == "flop" else 1
    raw_equity = min(outs * (4 if cards_to_come == 2 else 2) / 100.0, 0.60)

    implied_mult = 1.0
    if stack_behind > 0:
        implied_mult = 1.0 + min(stack_behind / max(pot, 1), 3.0) * 0.08

    return raw_equity * implied_mult


class OpponentProfile:
    __slots__ = ['hands_seen', 'vpip', 'pfr', 'total_bets', 'total_calls',
                 'total_folds', 'cbet_opportunities', 'cbet_folds',
                 'went_to_showdown', 'postflop_hands', 'three_bet_opportunities',
                 'three_bets', 'fold_to_raise', 'raise_faced',
                 'check_raise_count', 'check_opportunities',
                 'river_bets', 'river_opportunities']

    def __init__(self):
        self.hands_seen = 0
        self.vpip = 0
        self.pfr = 0
        self.total_bets = 0
        self.total_calls = 0
        self.total_folds = 0
        self.cbet_opportunities = 0
        self.cbet_folds = 0
        self.went_to_showdown = 0
        self.postflop_hands = 0
        self.three_bet_opportunities = 0
        self.three_bets = 0
        self.fold_to_raise = 0
        self.raise_faced = 0
        self.check_raise_count = 0
        self.check_opportunities = 0
        self.river_bets = 0
        self.river_opportunities = 0

    def get_vpip_rate(self):
        prior_n, prior_p = 8, 0.30
        return (self.vpip + prior_n * prior_p) / (self.hands_seen + prior_n)

    def get_pfr_rate(self):
        prior_n, prior_p = 8, 0.20
        return (self.pfr + prior_n * prior_p) / (self.hands_seen + prior_n)

    def get_af(self):
        passive = self.total_calls + self.total_folds
        if passive == 0:
            return 2.0
        raw = self.total_bets / passive
        weight = min(self.total_bets + passive, 30) / 30
        return raw * weight + 2.0 * (1 - weight)

    def get_fold_to_cbet(self):
        prior_n, prior_p = 5, 0.45
        return (self.cbet_folds + prior_n * prior_p) / (self.cbet_opportunities + prior_n)

    def get_wtsd(self):
        prior_n, prior_p = 5, 0.28
        return (self.went_to_showdown + prior_n * prior_p) / (self.postflop_hands + prior_n)

    def get_three_bet_rate(self):
        prior_n, prior_p = 6, 0.07
        return (self.three_bets + prior_n * prior_p) / (self.three_bet_opportunities + prior_n)

    def get_fold_to_raise(self):
        prior_n, prior_p = 5, 0.50
        return (self.fold_to_raise + prior_n * prior_p) / (self.raise_faced + prior_n)

    def confidence(self):
        """0-1 confidence in our reads scaling with sample size."""
        return min(self.hands_seen / 60.0, 1.0)

    def is_fish(self):
        if self.hands_seen < 15:
            return False
        return self.get_vpip_rate() > 0.45 and self.get_pfr_rate() < 0.12

    def is_nit(self):
        if self.hands_seen < 15:
            return False
        return self.get_vpip_rate() < 0.18 and self.get_pfr_rate() < 0.14

    def is_lag(self):
        if self.hands_seen < 15:
            return False
        return self.get_vpip_rate() > 0.30 and self.get_af() > 3.0

    def is_tag(self):
        if self.hands_seen < 15:
            return False
        return 0.20 <= self.get_vpip_rate() <= 0.30 and self.get_af() >= 2.0


_profiles = {}
_hand_state = {}
_last_hand_id = None
_hands_played = 0
_my_bot_id = None


def _get_profile(bot_id):
    if bot_id not in _profiles:
        _profiles[bot_id] = OpponentProfile()
    return _profiles[bot_id]


def _get_my_seat_bot_id(game_state):
    seat = game_state["seat_to_act"]
    for p in game_state["players"]:
        if p["seat"] == seat:
            return p.get("bot_id")
    return None


def _update_profiles(game_state):
    """Update opponent profiles from action log."""
    global _hands_played, _my_bot_id

    my_seat = game_state["seat_to_act"]
    if _my_bot_id is None:
        _my_bot_id = _get_my_seat_bot_id(game_state)

    seat_to_bot = {}
    for p in game_state["players"]:
        seat_to_bot[p["seat"]] = p.get("bot_id")

    action_log = game_state.get("action_log", [])

    preflop_raiser_seat = None
    preflop_raise_count = 0
    street_actions = {"preflop": [], "flop": [], "turn": [], "river": []}
    current_street = "preflop"

    for entry in action_log:
        action = entry.get("action", "")
        seat = entry.get("seat")
        street_actions.setdefault(current_street, []).append(entry)

        bot_id = seat_to_bot.get(seat)
        if not bot_id or bot_id == _my_bot_id:
            continue

        prof = _get_profile(bot_id)

        if current_street == "preflop":
            if action in ("raise", "all_in"):
                preflop_raise_count += 1
                preflop_raiser_seat = seat
                prof.total_bets += 1
            elif action == "call":
                prof.total_calls += 1
            elif action == "fold":
                prof.total_folds += 1
        else:
            if action in ("raise", "all_in"):
                prof.total_bets += 1
            elif action == "call":
                prof.total_calls += 1
            elif action == "fold":
                prof.total_folds += 1

    for entry in action_log:
        seat = entry.get("seat")
        bot_id = seat_to_bot.get(seat)
        action = entry.get("action", "")
        if not bot_id or bot_id == _my_bot_id:
            continue
        hand_key = f"{game_state.get('hand_id')}_{bot_id}"
        if hand_key not in _hand_state:
            _hand_state[hand_key] = True
            prof = _get_profile(bot_id)
            prof.hands_seen += 1
            if action in ("call", "raise", "all_in"):
                prof.vpip += 1
            if action in ("raise", "all_in"):
                prof.pfr += 1
            break

    _hands_played += 1


def mixed_action(actions_probs, rng_val=None):
    """Given list of (action_dict, probability), pick one stochastically."""
    if rng_val is None:
        rng_val = random.random()
    cumulative = 0.0
    for action, prob in actions_probs:
        cumulative += prob
        if rng_val < cumulative:
            return action
    return actions_probs[-1][0]


def make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def bet_size_for_ratio(ratio, pot, bet_this_street, min_raise, stack):
    """Create a bet of ratio * pot."""
    target = int(pot * ratio) + bet_this_street
    return make_raise(max(target, min_raise), stack, bet_this_street, min_raise)


def exploit_adjust(game_state, base_equity, draws, board_tex):
    """Return adjustments to strategy based on opponent profiles."""
    adjustments = {
        "bluff_freq_mult": 1.0,
        "value_threshold_adj": 0.0,
        "cbet_freq_adj": 0.0,
        "fold_to_raise_adj": 0.0,
        "size_mult": 1.0,
    }

    active_opponents = [p for p in game_state["players"]
                        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
                        and p.get("bot_id")]

    if not active_opponents:
        return adjustments

    avg_confidence = 0.0
    avg_fold_to_cbet = 0.0
    avg_vpip = 0.0
    avg_af = 0.0
    n = 0

    for p in active_opponents:
        prof = _get_profile(p["bot_id"])
        conf = prof.confidence()
        avg_confidence += conf
        avg_fold_to_cbet += prof.get_fold_to_cbet() * conf
        avg_vpip += prof.get_vpip_rate() * conf
        avg_af += prof.get_af() * conf
        n += 1

    if n == 0:
        return adjustments

    avg_confidence /= n
    if avg_confidence > 0:
        avg_fold_to_cbet /= (avg_confidence * n)
        avg_vpip /= (avg_confidence * n)
        avg_af /= (avg_confidence * n)
    else:
        avg_fold_to_cbet = 0.45
        avg_vpip = 0.30
        avg_af = 2.0

    exploit_weight = min(avg_confidence, 1.0)

    if avg_fold_to_cbet > 0.55:
        adjustments["bluff_freq_mult"] = 1.0 + (avg_fold_to_cbet - 0.55) * 2.0 * exploit_weight
        adjustments["cbet_freq_adj"] = 0.15 * exploit_weight

    if avg_fold_to_cbet < 0.35:
        adjustments["bluff_freq_mult"] = max(0.4, 1.0 - (0.35 - avg_fold_to_cbet) * 2.0 * exploit_weight)
        adjustments["value_threshold_adj"] = -0.05 * exploit_weight

    if avg_vpip > 0.40 and avg_af < 2.0:
        adjustments["value_threshold_adj"] -= 0.08 * exploit_weight
        adjustments["size_mult"] = 1.0 + 0.2 * exploit_weight

    if avg_af > 3.5:
        adjustments["bluff_freq_mult"] *= max(0.5, 1.0 - 0.3 * exploit_weight)
        adjustments["value_threshold_adj"] -= 0.05 * exploit_weight

    if avg_vpip < 0.20:
        adjustments["bluff_freq_mult"] = 1.0 + 0.4 * exploit_weight
        adjustments["fold_to_raise_adj"] = 0.10 * exploit_weight

    return adjustments


def effective_stack(game_state):
    my_stack = game_state["your_stack"]
    opp_stacks = [p["stack"] for p in game_state["players"]
                  if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]]
    if not opp_stacks:
        return my_stack
    return min(my_stack, max(opp_stacks))


def get_spr(game_state):
    pot = game_state["pot"]
    if pot <= 0:
        return 100.0
    return effective_stack(game_state) / pot


def n_opponents(game_state):
    return max(1, sum(1 for p in game_state["players"]
                      if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]))


def parse_preflop_action(game_state):
    """Parse preflop action to determine facing situation."""
    action_log = game_state.get("action_log", [])
    current_bet = game_state["current_bet"]

    raise_count = 0
    limpers = 0
    for entry in action_log:
        action = entry.get("action", "")
        if action in ("raise", "all_in"):
            raise_count += 1
        elif action == "call":
            if raise_count == 0:
                limpers += 1

    return {
        "raise_count": raise_count,
        "limpers": limpers,
        "facing_raise": current_bet > BB,
        "facing_3bet": raise_count >= 2,
        "facing_4bet": raise_count >= 3,
        "current_bet": current_bet,
    }


def we_were_pfr(game_state):
    my_seat = game_state["seat_to_act"]
    for entry in game_state.get("action_log", []):
        if entry.get("seat") == my_seat and entry.get("action") in ("raise", "all_in"):
            return True
        if entry.get("street", "") == "flop":
            break
    return True


def _we_were_last_raiser(game_state):
    """Check if we were the last raiser preflop."""
    my_seat = game_state["seat_to_act"]
    last_raiser = None
    for entry in game_state.get("action_log", []):
        if entry.get("action") in ("raise", "all_in"):
            last_raiser = entry.get("seat")
    return last_raiser == my_seat


def opponent_just_bet(game_state):
    """Check if the last action was an opponent bet/raise on this street."""
    action_log = game_state.get("action_log", [])
    if not action_log:
        return False
    last = action_log[-1]
    return (last.get("seat") != game_state["seat_to_act"] and
            last.get("action") in ("raise", "all_in", "bet"))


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
    global _last_hand_id

    hand_id = game_state.get("hand_id", "")
    street = game_state["street"]
    cards = game_state["your_cards"]
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    bet_this_street = game_state["your_bet_this_street"]
    can_check = game_state["can_check"]
    board = game_state.get("community_cards", [])
    n_opp = n_opponents(game_state)
    position = get_position_category(game_state["seat_to_act"], game_state["players"])
    spr = get_spr(game_state)
    eff_stk = effective_stack(game_state)

    if hand_id != _last_hand_id:
        _last_hand_id = hand_id
        _update_profiles(game_state)

    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1.0
    bb_stack = stack / BB


    if street == "preflop":
        return _preflop(game_state, cards, pot, stack, owed, min_raise,
                        bet_this_street, can_check, position, n_opp, spr, bb_stack, pot_odds)


    return _postflop(game_state, cards, board, pot, stack, owed, min_raise,
                     bet_this_street, can_check, position, n_opp, spr, street, pot_odds, eff_stk)


def _preflop(game_state, cards, pot, stack, owed, min_raise, bet_this_street,
             can_check, position, n_opp, spr, bb_stack, pot_odds):

    hand = canonical_hand(cards)
    strength = PREFLOP_STRENGTH.get(hand, 0.10)
    pos_adj = position_multiplier(position)
    adj_strength = strength + pos_adj
    pf_action = parse_preflop_action(game_state)
    exploit = exploit_adjust(game_state, strength, {}, {})

    if bb_stack < 15:
        push_threshold = 0.48 + max(0, (15 - bb_stack)) * 0.015
        if position in ("co", "btn"):
            push_threshold -= 0.12
        if n_opp <= 2:
            push_threshold -= 0.10
        if pf_action["facing_raise"]:
            push_threshold += 0.18
        if pf_action["facing_3bet"]:
            push_threshold += 0.12
        if strength >= push_threshold:
            return {"action": "all_in"}
        if can_check:
            return {"action": "check"}
        if strength >= push_threshold - 0.08 and pot_odds < 0.22:
            return {"action": "call"}
        return {"action": "fold"}

    if pf_action["facing_4bet"]:
        if strength >= 0.94:
            return {"action": "all_in"}
        if strength >= 0.88:
            return {"action": "call"}
        if strength >= 0.82 and random.random() < 0.25:
            return {"action": "call"}
        return {"action": "fold"}

    if pf_action["facing_3bet"]:
        if strength >= 0.91:
            four_bet_to = int(pf_action["current_bet"] * 2.5)
            return make_raise(four_bet_to, stack, bet_this_street, min_raise)
        if strength >= 0.82:
            if random.random() < 0.30:
                four_bet_to = int(pf_action["current_bet"] * 2.5)
                return make_raise(four_bet_to, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if strength >= 0.64:
            if position in ("co", "btn") or pot_odds < 0.20:
                return {"action": "call"}
            if random.random() < 0.35:
                return {"action": "call"}
            return {"action": "fold"}
        if strength >= 0.48 and position in ("co", "btn") and pot_odds < 0.18:
            if random.random() < 0.20:
                return {"action": "call"}
        return {"action": "fold"} if not can_check else {"action": "check"}

    if pf_action["facing_raise"]:
        raise_size = pf_action["current_bet"]

        if strength >= 0.91:
            if strength >= 0.97 and random.random() < 0.20:
                return {"action": "call"}
            three_bet_to = int(raise_size * 3.2)
            return make_raise(three_bet_to, stack, bet_this_street, min_raise)

        if strength >= 0.78:
            three_bet_freq = 0.35
            if position in ("co", "btn"):
                three_bet_freq = 0.45
            three_bet_freq += exploit.get("fold_to_raise_adj", 0)
            if random.random() < three_bet_freq:
                three_bet_to = int(raise_size * 3.0)
                return make_raise(three_bet_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if strength >= 0.56:
            if position in ("co", "btn"):
                return {"action": "call"}
            if pot_odds < 0.22:
                return {"action": "call"}
            if strength >= 0.64:
                return {"action": "call"}
            if random.random() < 0.40:
                return {"action": "call"}
            return {"action": "fold"}

        if strength >= 0.40:
            if pot_odds < 0.18 or (position in ("co", "btn") and pot_odds < 0.22):
                return {"action": "call"}
            return {"action": "fold"}

        if position == "btn" and strength >= 0.30:
            bluff_freq = 0.12 * exploit.get("bluff_freq_mult", 1.0)
            if random.random() < bluff_freq:
                three_bet_to = int(raise_size * 3.0)
                return make_raise(three_bet_to, stack, bet_this_street, min_raise)

        if can_check:
            return {"action": "check"}
        return {"action": "fold"}


    if pf_action["limpers"] > 0:
        if adj_strength >= 0.64:
            iso_size = BB * (3 + pf_action["limpers"])
            return make_raise(iso_size, stack, bet_this_street, min_raise)
        if adj_strength >= 0.48 and position in ("co", "btn"):
            iso_size = BB * (3 + pf_action["limpers"])
            return make_raise(iso_size, stack, bet_this_street, min_raise)
        if strength >= 0.40:
            if can_check:
                return {"action": "check"}
            return {"action": "call"}
        if can_check:
            return {"action": "check"}
        return {"action": "fold"}

    open_thresholds = {
        "ep": 0.70,
        "mp": 0.60,
        "co": 0.48,
        "btn": 0.35,
    }
    open_threshold = open_thresholds.get(position, 0.56)

    open_threshold -= exploit.get("fold_to_raise_adj", 0)

    if adj_strength >= open_threshold:
        open_size_mult = {"ep": 2.5, "mp": 2.3, "co": 2.2, "btn": 2.2}.get(position, 2.3)
        open_size = int(BB * open_size_mult)

        if adj_strength < open_threshold + 0.08:
            fold_freq = (open_threshold + 0.08 - adj_strength) / 0.16
            if random.random() < fold_freq:
                if can_check:
                    return {"action": "check"}
                return {"action": "fold"}

        return make_raise(open_size, stack, bet_this_street, min_raise)

    if can_check:
        return {"action": "check"}
    return {"action": "fold"}


def _postflop(game_state, cards, board, pot, stack, owed, min_raise, bet_this_street,
              can_check, position, n_opp, spr, street, pot_odds, eff_stk):

    sample_sizes = {"flop": 1500, "turn": 2000, "river": 2500}
    samples = sample_sizes.get(street, 1500)
    if n_opp >= 3:
        samples = int(samples * 0.65)
    elif n_opp == 1:
        samples = int(samples * 1.2)

    equity = monte_carlo_equity(cards, board, n_opp, samples)

    board_tex = analyze_board(board)

    draws = detect_draws(cards, board)
    draw_eq = draw_equity_with_implied(draws, street, pot, stack)

    eff_equity = equity
    if street != "river":
        eff_equity = min(equity + draw_eq * 0.5, 0.95)

    exploit = exploit_adjust(game_state, equity, draws, board_tex)

    was_pfr = _we_were_last_raiser(game_state)

    if street == "river":
        return _river_strategy(game_state, equity, pot, stack, owed, min_raise,
                               bet_this_street, can_check, position, n_opp, spr,
                               pot_odds, board_tex, exploit, was_pfr, eff_stk)

    if street == "flop":
        return _flop_strategy(game_state, equity, eff_equity, draws, draw_eq,
                              board_tex, pot, stack, owed, min_raise, bet_this_street,
                              can_check, position, n_opp, spr, pot_odds, exploit,
                              was_pfr, eff_stk)

    return _turn_strategy(game_state, equity, eff_equity, draws, draw_eq,
                          board_tex, pot, stack, owed, min_raise, bet_this_street,
                          can_check, position, n_opp, spr, pot_odds, exploit,
                          was_pfr, eff_stk)


def _flop_strategy(game_state, equity, eff_equity, draws, draw_eq, board_tex,
                   pot, stack, owed, min_raise, bet_this_street, can_check,
                   position, n_opp, spr, pot_odds, exploit, was_pfr, eff_stk):

    if not can_check and owed > 0:
        bet_fraction = owed / max(pot - owed, 1)

        if equity > 0.82:
            if spr < 2.5 and equity > 0.88:
                return {"action": "all_in"}
            raise_to = int(game_state["current_bet"] * 2.5) + bet_this_street
            return make_raise(raise_to, stack, bet_this_street, min_raise)

        if equity > 0.68:
            if random.random() < 0.20 and spr > 3.0:
                raise_to = int(game_state["current_bet"] * 2.3) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if draws["combo_draw"]:
            cr_freq = 0.35 * exploit.get("bluff_freq_mult", 1.0)
            if random.random() < cr_freq and spr > 3.0:
                raise_to = int(game_state["current_bet"] * 2.5) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if draws["flush_draw"] or draws["oesd"]:
            if spr > 4.0 and random.random() < 0.12 * exploit.get("bluff_freq_mult", 1.0):
                raise_to = int(game_state["current_bet"] * 2.5) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.30:
                return {"action": "call"}
            return {"action": "call"} if bet_fraction < 0.6 else {"action": "fold"}

        if eff_equity > pot_odds:
            return {"action": "call"}

        if draws["gutshot"] and owed < pot * 0.20:
            return {"action": "call"}

        if draws["backdoor_flush"] and owed < pot * 0.15:
            return {"action": "call"}

        return {"action": "fold"}


    if was_pfr and can_check:
        cbet_freq = 0.60
        cbet_size_ratio = 0.55

        if board_tex["monotone"]:
            cbet_freq = 0.35
            cbet_size_ratio = 0.33
        elif board_tex["wet"] > 0.5:
            cbet_freq = 0.45
            cbet_size_ratio = 0.45
        elif board_tex["paired"]:
            cbet_freq = 0.55
            cbet_size_ratio = 0.40
        elif board_tex["wet"] < 0.3:
            cbet_freq = 0.75
            cbet_size_ratio = 0.33

        if n_opp >= 3:
            cbet_freq *= 0.55
        elif n_opp == 2:
            cbet_freq *= 0.75

        cbet_freq += exploit.get("cbet_freq_adj", 0)
        cbet_freq = min(cbet_freq, 0.90)

        if equity > 0.60:
            cbet_freq = max(cbet_freq, 0.85)
        if draws["flush_draw"] or draws["oesd"]:
            cbet_freq = max(cbet_freq, 0.65)

        if random.random() < cbet_freq:
            return bet_size_for_ratio(cbet_size_ratio, pot, bet_this_street, min_raise, stack)

        if equity > 0.75 and random.random() < 0.25:
            return {"action": "check"}

    if can_check:
        if equity > 0.80:
            if random.random() < 0.35:
                return bet_size_for_ratio(0.60, pot, bet_this_street, min_raise, stack)
            return {"action": "check"}

        if draws["combo_draw"] and random.random() < 0.30:
            return bet_size_for_ratio(0.55, pot, bet_this_street, min_raise, stack)

        return {"action": "check"}

    return {"action": "check"} if can_check else {"action": "fold"}


def _turn_strategy(game_state, equity, eff_equity, draws, draw_eq, board_tex,
                   pot, stack, owed, min_raise, bet_this_street, can_check,
                   position, n_opp, spr, pot_odds, exploit, was_pfr, eff_stk):

    if not can_check and owed > 0:
        bet_fraction = owed / max(pot - owed, 1)

        if equity > 0.85:
            if spr < 2.0:
                return {"action": "all_in"}
            raise_to = int(game_state["current_bet"] * 2.3) + bet_this_street
            return make_raise(raise_to, stack, bet_this_street, min_raise)

        if equity > 0.72:
            if random.random() < 0.20 and spr < 3.5:
                raise_to = int(game_state["current_bet"] * 2.3) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if equity > 0.58:
            if eff_equity > pot_odds:
                return {"action": "call"}
            return {"action": "fold"}

        if draws["combo_draw"]:
            if eff_equity > pot_odds or owed < pot * 0.35:
                return {"action": "call"}
            return {"action": "fold"}

        if draws["flush_draw"] or draws["oesd"]:
            if eff_equity > pot_odds:
                return {"action": "call"}
            if owed < pot * 0.25:
                return {"action": "call"}
            return {"action": "fold"}

        if eff_equity > pot_odds:
            return {"action": "call"}

        return {"action": "fold"}

    if can_check:
        if was_pfr and equity > 0.50:
            delayed_cbet_freq = 0.50
            if board_tex["wet"] < 0.4:
                delayed_cbet_freq = 0.60
            if n_opp >= 3:
                delayed_cbet_freq *= 0.50
            delayed_cbet_freq += exploit.get("cbet_freq_adj", 0) * 0.5
            if random.random() < delayed_cbet_freq:
                size = 0.60 if equity > 0.65 else 0.45
                return bet_size_for_ratio(size, pot, bet_this_street, min_raise, stack)

        if equity > 0.75:
            if random.random() < 0.85:
                size = 0.65 + (equity - 0.75) * 0.5
                size *= exploit.get("size_mult", 1.0)
                size = min(size, 1.0)
                return bet_size_for_ratio(size, pot, bet_this_street, min_raise, stack)
            return {"action": "check"}

        if equity > 0.55:
            if position in ("co", "btn") and random.random() < 0.55:
                return bet_size_for_ratio(0.50, pot, bet_this_street, min_raise, stack)
            return {"action": "check"}

        if draws["flush_draw"] or draws["oesd"]:
            bluff_freq = 0.40 * exploit.get("bluff_freq_mult", 1.0)
            if random.random() < bluff_freq:
                return bet_size_for_ratio(0.55, pot, bet_this_street, min_raise, stack)

        if draws["combo_draw"] and random.random() < 0.55:
            return bet_size_for_ratio(0.60, pot, bet_this_street, min_raise, stack)

        return {"action": "check"}

    return {"action": "check"} if can_check else {"action": "fold"}


def _river_strategy(game_state, equity, pot, stack, owed, min_raise, bet_this_street,
                    can_check, position, n_opp, spr, pot_odds, board_tex, exploit,
                    was_pfr, eff_stk):

    if not can_check and owed > 0:
        bet_ratio = owed / max(pot - owed, 1)

        if equity > 0.88:
            if spr < 1.5:
                return {"action": "all_in"}
            raise_to = int(game_state["current_bet"] * 2.3) + bet_this_street
            return make_raise(raise_to, stack, bet_this_street, min_raise)

        if equity > 0.73:
            if random.random() < 0.15 and equity > 0.82:
                raise_to = int(game_state["current_bet"] * 2.0) + bet_this_street
                return make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        bluff_catch_threshold = pot_odds
        bluff_catch_threshold -= exploit.get("value_threshold_adj", 0) * 0.3

        if equity > bluff_catch_threshold:
            return {"action": "call"}

        if equity > pot_odds + 0.03 and bet_ratio < 0.5:
            return {"action": "call"}

        return {"action": "fold"}

    if can_check:

        if equity > 0.85:
            size = 0.75 + random.random() * 0.25
            size *= exploit.get("size_mult", 1.0)
            size = min(size, 1.2)

            for p in game_state["players"]:
                if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]:
                    prof = _get_profile(p.get("bot_id", ""))
                    if prof.is_fish():
                        size = min(size * 1.3, 1.5)
                    break

            return bet_size_for_ratio(size, pot, bet_this_street, min_raise, stack)

        if equity > 0.70:
            value_threshold = 0.70 + exploit.get("value_threshold_adj", 0)
            if equity > value_threshold:
                size = 0.55 + (equity - 0.70) * 1.0
                return bet_size_for_ratio(min(size, 0.80), pot, bet_this_street, min_raise, stack)
            return {"action": "check"}

        if equity > 0.45:
            if position in ("co", "btn") and equity > 0.58:
                thin_vbet_freq = 0.25 + exploit.get("value_threshold_adj", 0) * -2.0
                thin_vbet_freq = max(0.0, min(thin_vbet_freq, 0.50))
                if random.random() < thin_vbet_freq:
                    return bet_size_for_ratio(0.40, pot, bet_this_street, min_raise, stack)
            return {"action": "check"}

        if equity < 0.20:
            bluff_freq = 0.22 * exploit.get("bluff_freq_mult", 1.0)

            hand = canonical_hand(game_state["your_cards"])
            has_blocker = game_state["your_cards"][0][0] in "AK" or game_state["your_cards"][1][0] in "AK"
            if has_blocker:
                bluff_freq *= 1.4

            if n_opp >= 3:
                bluff_freq *= 0.3
            elif n_opp == 2:
                bluff_freq *= 0.6

            if random.random() < bluff_freq:
                return bet_size_for_ratio(0.75, pot, bet_this_street, min_raise, stack)

        return {"action": "check"}

    return {"action": "check"}
