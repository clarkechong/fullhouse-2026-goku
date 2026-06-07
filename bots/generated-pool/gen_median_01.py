"""
gen_median_01 — Competitive 6-max NLHE bot.
Tight-aggressive with opponent modeling, position-aware sizing,
draw semi-bluffs, and exploitative adjustments.
"""
import random
import eval7

BOT_NAME = "GenMedian01"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}


PREFLOP_TIERS = {}

def _build_tiers():
    tiers = [
        (1.00, ["AA", "KK"]),
        (0.95, ["QQ", "AKs"]),
        (0.88, ["JJ", "AKo", "AQs"]),
        (0.82, ["TT", "AJs", "ATs", "KQs"]),
        (0.74, ["99", "AQo", "KJs", "KTs", "QJs", "QTs", "JTs"]),
        (0.64, ["88", "77", "AJo", "ATo", "KQo", "KJo", "A9s", "A8s", "A7s",
                 "A5s", "K9s", "T9s", "98s", "87s", "76s"]),
        (0.52, ["66", "55", "A6s", "A4s", "A3s", "A2s", "KTo", "QJo", "QTo",
                 "JTo", "J9s", "T8s", "97s", "86s", "75s", "65s", "54s"]),
        (0.40, ["44", "33", "22", "A9o", "A8o", "A7o", "K8s", "K7s", "K6s",
                 "Q9s", "J8s", "T7s", "96s", "85s", "74s", "64s", "53s", "43s"]),
        (0.28, ["A6o", "A5o", "A4o", "A3o", "A2o", "K9o", "K5s", "K4s", "K3s",
                 "K2s", "Q8s", "Q7s", "J7s", "T6s", "95s", "84s", "73s", "63s",
                 "52s", "42s"]),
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
        if board_ranks and (my_ranks[0] == board_ranks[0] or my_ranks[1] == board_ranks[0]):
            return "top_pair"
        if my_ranks[0] == my_ranks[1]:
            my_rank_val = RANK_VAL.get(my_ranks[0], 13)
            board_best = min(RANK_VAL.get(r, 13) for r in board_ranks) if board_ranks else 13
            if my_rank_val < board_best:
                return "overpair"
        return "weak_pair"

    suits = [c[1] for c in my_cards_str + board_str]
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1
    has_flush_draw = False
    for s in [c[1] for c in my_cards_str]:
        if suit_counts.get(s, 0) >= 4 and len(bd) < 5:
            has_flush_draw = True
            break

    all_ranks = sorted(set(RANK_VAL.get(c[0], 13) for c in my_cards_str + board_str))
    has_straight_draw = False
    for i in range(len(all_ranks) - 3):
        window = all_ranks[i:i + 4]
        if window[-1] - window[0] <= 4:
            has_straight_draw = True
            break
    rank_set = set(all_ranks)
    if len(rank_set & {0, 9, 10, 11, 12}) >= 4:
        has_straight_draw = True

    if has_flush_draw and has_straight_draw:
        return "combo_draw"
    if has_flush_draw:
        return "flush_draw"
    if has_straight_draw:
        return "straight_draw"

    if board_str:
        board_best_val = min(RANK_VAL.get(c[0], 13) for c in board_str)
        my_rank_vals = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        if any(v < board_best_val for v in my_rank_vals):
            return "overcards"

    return "nothing"


OPPONENT_STATS = {}
LAST_HAND_ID = None
HANDS_PLAYED = 0
PREV_HAND_LOG = []
PFR_THIS_HAND = False
WAS_AGGRESSOR_PREFLOP = False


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
        "cbet_opportunities": 0,
        "cbet_made": 0,
        "fold_to_cbet": 0,
        "cbet_faced": 0,
        "three_bet": 0,
        "three_bet_opportunities": 0,
    }


def update_tracking(game_state):
    global LAST_HAND_ID, HANDS_PLAYED, PREV_HAND_LOG

    hand_id = game_state.get("hand_id", "")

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
    first_raiser = None
    first_raise_seen = False

    for entry in action_log:
        seat = entry.get("seat")
        act = entry.get("action", "")
        bid = seat_to_bot.get(seat, "")
        if not bid or bid not in OPPONENT_STATS:
            continue
        stats = OPPONENT_STATS[bid]

        if act in ("small_blind", "big_blind", "post_blind"):
            continue

        if act == "fold":
            stats["folds"] += 1
            if street != "preflop":
                stats["postflop_folds"] += 1
        elif act == "check":
            stats["checks"] += 1
        elif act == "call":
            stats["calls"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
        elif act in ("raise", "all_in"):
            stats["raises"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
                preflop_pfr.add(bid)
                if first_raise_seen:
                    stats["three_bet"] += 1
                if not first_raise_seen:
                    first_raise_seen = True
                    first_raiser = bid
            else:
                stats["postflop_bets"] += 1

    for bid in preflop_vpip:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["vpip"] += 1
    for bid in preflop_pfr:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["pfr"] += 1


def get_villain_profile(game_state):
    """Return aggregated profile of active opponents."""
    my_seat = game_state["seat_to_act"]
    total_vpip = 0.0
    total_agg = 0.0
    total_fold = 0.0
    count = 0
    min_hands = 6

    for p in game_state["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        stats = OPPONENT_STATS.get(p["bot_id"])
        if not stats or stats["hands"] < min_hands:
            continue
        h = stats["hands"]
        vpip = stats["vpip"] / h
        total_actions = stats["raises"] + stats["calls"] + stats["checks"] + stats["folds"]
        agg = stats["raises"] / max(total_actions, 1)
        fold_rate = stats["folds"] / max(total_actions, 1)

        total_vpip += vpip
        total_agg += agg
        total_fold += fold_rate
        count += 1

    if count == 0:
        return {"vpip": 0.35, "agg": 0.3, "fold": 0.35, "confident": False}

    return {
        "vpip": total_vpip / count,
        "agg": total_agg / count,
        "fold": total_fold / count,
        "confident": True,
    }


def make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def pot_sized_bet(pot, fraction, bet_this_street):
    return int(pot * fraction) + bet_this_street


def effective_stack(game_state):
    """Smallest stack among active non-folded players including us."""
    stacks = [game_state["your_stack"]]
    for p in game_state["players"]:
        if not p["is_folded"] and not p["is_all_in"] and p["seat"] != game_state["seat_to_act"]:
            stacks.append(p["stack"])
    return min(stacks) if stacks else game_state["your_stack"]


def board_texture(board_str):
    """Return a dict describing how wet/dry the board is."""
    if not board_str:
        return {"wet": False, "paired": False, "monotone": False, "connected": False}

    suits = [c[1] for c in board_str]
    ranks = sorted([RANK_VAL.get(c[0], 13) for c in board_str])
    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    monotone = max(suit_counts.values()) >= 3
    flush_possible = max(suit_counts.values()) >= 3 and len(board_str) >= 3
    paired = len(set(ranks)) < len(ranks)

    connected = False
    if len(ranks) >= 3:
        for i in range(len(ranks) - 2):
            if ranks[i + 2] - ranks[i] <= 4:
                connected = True
                break

    wet = (flush_possible or connected) and not paired

    return {
        "wet": wet,
        "paired": paired,
        "monotone": monotone,
        "connected": connected,
        "flush_possible": flush_possible,
    }


def count_opponents(game_state):
    return max(1, sum(
        1 for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
    ))


def preflop_decide(game_state):
    global PFR_THIS_HAND, WAS_AGGRESSOR_PREFLOP

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = PREFLOP_TIERS.get(hand, 0.15)

    position = get_position(game_state["seat_to_act"], game_state["players"])
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    current_bet = game_state["current_bet"]
    bet_this_street = game_state["your_bet_this_street"]

    n_active = sum(1 for p in game_state["players"] if not p["is_folded"] and p["stack"] >= 0)
    is_hu = n_active <= 2

    facing_raise = current_bet > 100
    facing_3bet = current_bet > 300
    facing_4bet = current_bet > 800

    villain = get_villain_profile(game_state)

    PFR_THIS_HAND = False
    WAS_AGGRESSOR_PREFLOP = False

    if is_hu:
        if tier >= 0.82:
            if facing_raise:
                PFR_THIS_HAND = True
                WAS_AGGRESSOR_PREFLOP = True
                return make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(max(min_raise, 250), stack, bet_this_street, min_raise)
        if tier >= 0.40:
            if facing_3bet:
                if tier >= 0.64:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                if tier >= 0.64:
                    PFR_THIS_HAND = True
                    WAS_AGGRESSOR_PREFLOP = True
                    return make_raise(current_bet * 2.8, stack, bet_this_street, min_raise)
                return {"action": "call"}
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(max(min_raise, 250), stack, bet_this_street, min_raise)
        if tier >= 0.15:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.25:
                    return {"action": "call"}
                return {"action": "fold"}
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(max(min_raise, 225), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= 50:
            return {"action": "call"}
        return {"action": "fold"}

    pos_bonus = {"early": -0.10, "middle": 0.0, "late": 0.12}
    adj_tier = tier + pos_bonus.get(position, 0.0)

    if villain["confident"] and villain["fold"] > 0.5 and position == "late":
        adj_tier += 0.08

    if adj_tier >= 0.88:
        if facing_4bet:
            if tier >= 0.95:
                return {"action": "all_in"}
            if tier >= 0.82:
                return {"action": "call"}
            return {"action": "fold"}
        if facing_3bet:
            if tier >= 0.82:
                PFR_THIS_HAND = True
                WAS_AGGRESSOR_PREFLOP = True
                return make_raise(current_bet * 2.5, stack, bet_this_street, min_raise)
            return {"action": "call"}
        if facing_raise:
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(current_bet * 3, stack, bet_this_street, min_raise)
        PFR_THIS_HAND = True
        WAS_AGGRESSOR_PREFLOP = True
        return make_raise(max(min_raise, pot + 100), stack, bet_this_street, min_raise)

    if adj_tier >= 0.64:
        if facing_3bet:
            if tier >= 0.74:
                return {"action": "call"}
            return {"action": "fold"}
        if facing_raise:
            if adj_tier >= 0.78:
                PFR_THIS_HAND = True
                WAS_AGGRESSOR_PREFLOP = True
                return make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.22:
                return {"action": "call"}
            return {"action": "fold"}
        PFR_THIS_HAND = True
        WAS_AGGRESSOR_PREFLOP = True
        return make_raise(max(min_raise, pot + 75), stack, bet_this_street, min_raise)

    if adj_tier >= 0.40:
        if facing_3bet:
            return {"action": "fold"}
        if facing_raise:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.18 and position in ("middle", "late"):
                return {"action": "call"}
            if pot_odds < 0.12:
                return {"action": "call"}
            return {"action": "fold"}
        if position in ("middle", "late"):
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
        if pot_odds < 0.10:
            return {"action": "call"}
        return {"action": "fold"}

    if adj_tier >= 0.28 and position == "late" and not facing_raise:
        if random.random() < 0.6:
            PFR_THIS_HAND = True
            WAS_AGGRESSOR_PREFLOP = True
            return make_raise(max(min_raise, pot + 50), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}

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

    n_opp = count_opponents(game_state)
    is_multiway = n_opp >= 3
    spr = stack / pot if pot > 0 else 100
    eff_stack = effective_stack(game_state)

    if street == "river":
        samples = 3500
    elif street == "turn":
        samples = 3000
    else:
        samples = 2500
    if n_opp >= 3:
        samples = max(1500, samples - 500)

    equity = monte_carlo_equity(cards, board, n_opp, samples)
    hand_cat = categorize_hand(cards, board)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0
    tex = board_texture(board)
    villain = get_villain_profile(game_state)

    bluff_freq = 1.0
    value_mult = 1.0
    call_bonus = 0.0

    if villain["confident"]:
        if villain["vpip"] > 0.55 and villain["agg"] > 0.35:
            bluff_freq = 0.5
            value_mult = 1.15
            call_bonus = 0.06
        elif villain["vpip"] > 0.50:
            bluff_freq = 0.3
            value_mult = 1.25
        elif villain["fold"] > 0.55:
            bluff_freq = 1.5
        elif villain["vpip"] < 0.22 and villain["agg"] > 0.4:
            bluff_freq = 0.7

    if hand_cat == "monster" or equity > 0.85:
        if (can_check and position == "late" and not tex["wet"]
                and street != "river" and random.random() < 0.20):
            return {"action": "check"}

        if owed > 0:
            raise_target = int(owed + pot * 0.80 * value_mult) + bet_this_street
            if spr < 2.5:
                return {"action": "all_in"}
            return make_raise(raise_target, stack, bet_this_street, min_raise)

        sizing = 0.70 * value_mult
        if street == "river":
            sizing = 0.80 * value_mult
        bet_target = pot_sized_bet(pot, sizing, bet_this_street)
        return make_raise(bet_target, stack, bet_this_street, min_raise)

    if hand_cat in ("strong", "top_pair", "overpair") or equity > 0.65:
        if can_check:
            if tex["wet"] or n_opp == 1:
                sizing = 0.55 * value_mult
            else:
                sizing = 0.45 * value_mult
            bet_target = pot_sized_bet(pot, sizing, bet_this_street)
            return make_raise(bet_target, stack, bet_this_street, min_raise)

        if equity > pot_odds + 0.05 - call_bonus:
            if equity > 0.75 and spr < 3:
                return {"action": "all_in"}
            if equity > 0.72 and random.random() < 0.3:
                raise_target = int(owed + pot * 0.65) + bet_this_street
                return make_raise(raise_target, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if equity > pot_odds - 0.03:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat in ("combo_draw", "flush_draw", "straight_draw"):
        draw_equity_bonus = {"combo_draw": 0.08, "flush_draw": 0.04, "straight_draw": 0.02}
        adj_equity = equity + draw_equity_bonus.get(hand_cat, 0)

        if street == "river":
            if can_check and random.random() < 0.20 * bluff_freq and n_opp <= 2:
                bet_target = pot_sized_bet(pot, 0.65, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            if can_check:
                return {"action": "check"}
            if equity + call_bonus > pot_odds:
                return {"action": "call"}
            return {"action": "fold"}

        if can_check:
            semi_bluff_chance = 0.50 * bluff_freq
            if hand_cat == "combo_draw":
                semi_bluff_chance = 0.60 * bluff_freq
            if position == "late":
                semi_bluff_chance += 0.10
            if is_multiway:
                semi_bluff_chance *= 0.5

            if random.random() < semi_bluff_chance:
                sizing = 0.55 if hand_cat == "combo_draw" else 0.45
                bet_target = pot_sized_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if adj_equity + call_bonus > pot_odds:
            if hand_cat == "combo_draw" and random.random() < 0.25 * bluff_freq and n_opp <= 2:
                raise_target = int(owed + pot * 0.65) + bet_this_street
                return make_raise(raise_target, stack, bet_this_street, min_raise)
            return {"action": "call"}

        implied_odds_factor = min(eff_stack / (pot + owed), 5) / 5 * 0.08
        if adj_equity + implied_odds_factor + call_bonus > pot_odds:
            return {"action": "call"}

        return {"action": "fold"}

    if hand_cat == "weak_pair":
        if can_check:
            if not tex["wet"] and equity > 0.52 and n_opp <= 2:
                sizing = 0.35 * value_mult
                bet_target = pot_sized_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "overcards":
        if can_check:
            if WAS_AGGRESSOR_PREFLOP and street == "flop" and random.random() < 0.45 * bluff_freq:
                sizing = 0.40
                bet_target = pot_sized_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if can_check:
        if WAS_AGGRESSOR_PREFLOP and street == "flop" and n_opp <= 2:
            cbet_chance = 0.55 * bluff_freq
            if tex["wet"]:
                cbet_chance *= 0.7
            if is_multiway:
                cbet_chance *= 0.4
            if random.random() < cbet_chance:
                sizing = 0.40 if tex["wet"] else 0.33
                bet_target = pot_sized_bet(pot, sizing, bet_this_street)
                return make_raise(bet_target, stack, bet_this_street, min_raise)

        if street == "turn" and position == "late" and n_opp == 1 and random.random() < 0.18 * bluff_freq:
            bet_target = pot_sized_bet(pot, 0.40, bet_this_street)
            return make_raise(bet_target, stack, bet_this_street, min_raise)

        if street == "river" and position == "late" and n_opp == 1 and random.random() < 0.12 * bluff_freq:
            bet_target = pot_sized_bet(pot, 0.60, bet_this_street)
            return make_raise(bet_target, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if equity + call_bonus > pot_odds:
        return {"action": "call"}

    return {"action": "fold"}


def decide(game_state):
    """Main entry point. Must return within 2 seconds."""
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        update_tracking(game_state)

        global PFR_THIS_HAND, WAS_AGGRESSOR_PREFLOP
        if game_state["street"] == "preflop":
            PFR_THIS_HAND = False
            WAS_AGGRESSOR_PREFLOP = False
            result = preflop_decide(game_state)
            return result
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
