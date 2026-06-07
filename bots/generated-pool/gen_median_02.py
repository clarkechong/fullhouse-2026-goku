"""
gen_median_02 — Advanced poker bot for Fullhouse Hackathon.
Monte Carlo equity, opponent modeling, position-aware play,
dynamic bet sizing, draw handling, and exploitation.
"""
import random
import eval7

BOT_NAME = "GenMedian02"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
BIG_BLIND = 100
SMALL_BLIND = 50
STARTING_STACK = 10000


OPPONENT_STATS = {}
HANDS_PLAYED = 0
LAST_HAND_ID = None
MY_PREFLOP_ACTION = None
PREV_HAND_LOG = []


def canonical_hand(cards):
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + suited


PREFLOP_TIERS = {}

def _build_tiers():
    tiers = [
        (1.00, ["AA", "KK"]),
        (0.95, ["QQ", "AKs"]),
        (0.88, ["JJ", "AKo", "AQs"]),
        (0.82, ["TT", "AJs", "AQo", "KQs"]),
        (0.74, ["99", "ATs", "KJs", "KQo", "KTs", "QJs"]),
        (0.66, ["88", "A9s", "AJo", "ATo", "QTs", "JTs", "T9s"]),
        (0.56, ["77", "66", "A8s", "A7s", "A5s", "A6s", "KJo", "KTo", "QJo",
                 "K9s", "Q9s", "J9s", "98s", "87s", "76s"]),
        (0.44, ["55", "44", "A4s", "A3s", "A2s", "QTo", "JTo", "T8s", "97s",
                 "86s", "75s", "65s", "54s"]),
        (0.32, ["33", "22", "A9o", "A8o", "K8s", "K7s", "J8s", "T7s", "96s",
                 "85s", "74s", "64s", "53s"]),
        (0.20, ["A7o", "A6o", "A5o", "K9o", "K6s", "K5s", "Q8s", "J7s",
                 "T6s", "95s", "84s", "73s", "63s", "43s"]),
    ]
    for score, hands in tiers:
        for h in hands:
            PREFLOP_TIERS[h] = score

_build_tiers()


def get_position(seat, players):
    active = [p["seat"] for p in players if not p["is_folded"] and p["stack"] > 0]
    n = len(active)
    if n <= 2:
        return "late"
    idx = active.index(seat) if seat in active else 0
    frac = idx / max(n - 1, 1)
    if frac <= 0.33:
        return "early"
    if frac <= 0.66:
        return "middle"
    return "late"


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    cards_needed_board = 5 - len(bd)
    cards_needed_total = cards_needed_board + n_opponents * 2

    if len(live) < cards_needed_total:
        return 0.5

    wins = 0.0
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
            wins += 0.5

    return wins / n_samples


def categorize_hand(my_cards_str, board_str):
    if not board_str:
        return "preflop"

    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    full = my + bd

    my_score = eval7.evaluate(full)
    hand_type = eval7.handtype(my_score)

    if hand_type in ("Straight Flush", "Four of a Kind", "Full House", "Flush"):
        return "monster"
    if hand_type in ("Straight", "Three of a Kind"):
        return "strong"
    if hand_type == "Two Pair":
        return "strong"
    if hand_type == "Pair":
        board_ranks = [c[0] for c in board_str]
        my_ranks = [c[0] for c in my_cards_str]
        if board_ranks:
            top_board = min(RANK_VAL.get(r, 13) for r in board_ranks)
            for mr in my_ranks:
                if RANK_VAL.get(mr, 13) == top_board:
                    return "top_pair"
            if my_ranks[0] == my_ranks[1] and RANK_VAL.get(my_ranks[0], 13) < top_board:
                return "overpair"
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
    for i in range(len(all_ranks) - 3):
        window = all_ranks[i:i + 4]
        if window[-1] - window[0] == 3:
            has_oesd = True
            break
    has_gutshot = False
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

    return "nothing"


def board_texture(board_str):
    if len(board_str) < 3:
        return {"wet": False, "paired": False, "monotone": False, "connected": False}

    ranks = [RANK_VAL.get(c[0], 13) for c in board_str]
    suits = [c[1] for c in board_str]

    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    monotone = max(suit_counts.values()) >= 3
    flush_possible = max(suit_counts.values()) >= 3

    rank_set = sorted(set(ranks))
    paired = len(rank_set) < len(ranks)

    connected = False
    for i in range(len(rank_set) - 1):
        if rank_set[i + 1] - rank_set[i] <= 2:
            connected = True
            break

    wet = flush_possible or connected
    return {"wet": wet, "paired": paired, "monotone": monotone, "connected": connected}


def _init_stats():
    return {
        "hands_dealt": 0,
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
        "showdown_wins": 0,
        "showdowns": 0,
    }


def update_opponent_stats(game_state):
    global HANDS_PLAYED, LAST_HAND_ID, MY_PREFLOP_ACTION, PREV_HAND_LOG

    hand_id = game_state.get("hand_id", "")

    if hand_id != LAST_HAND_ID:
        if PREV_HAND_LOG and LAST_HAND_ID is not None:
            _process_hand(PREV_HAND_LOG, game_state["players"])
        LAST_HAND_ID = hand_id
        HANDS_PLAYED += 1
        MY_PREFLOP_ACTION = None
        PREV_HAND_LOG = []

    for p in game_state["players"]:
        if p["bot_id"] not in OPPONENT_STATS:
            OPPONENT_STATS[p["bot_id"]] = _init_stats()

    PREV_HAND_LOG = list(game_state.get("action_log", []))


def _process_hand(action_log, players):
    seat_to_bot = {p["seat"]: p["bot_id"] for p in players}
    bots_in_hand = set(seat_to_bot.values())

    for bid in bots_in_hand:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["hands_dealt"] += 1

    preflop_raisers = set()
    preflop_vpip = set()
    street = "preflop"

    for entry in action_log:
        seat = entry.get("seat")
        act = entry.get("action", "")
        bid = seat_to_bot.get(seat, "")
        if not bid or bid not in OPPONENT_STATS:
            continue
        stats = OPPONENT_STATS[bid]

        if act in ("small_blind", "big_blind"):
            continue

        if act == "deal":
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
                preflop_raisers.add(bid)
            else:
                stats["postflop_bets"] += 1

    for bid in preflop_vpip:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["vpip"] += 1
    for bid in preflop_raisers:
        if bid in OPPONENT_STATS:
            OPPONENT_STATS[bid]["pfr"] += 1


def get_opponent_profile(game_state):
    my_seat = game_state["seat_to_act"]
    profiles = {}
    for p in game_state["players"]:
        bid = p["bot_id"]
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        stats = OPPONENT_STATS.get(bid)
        if not stats or stats["hands_dealt"] < 10:
            profiles[bid] = {"type": "unknown", "vpip": 0.35, "pfr": 0.2,
                             "aggression": 0.3, "fold_rate": 0.5, "confidence": 0.0}
            continue

        h = stats["hands_dealt"]
        vpip = stats["vpip"] / h
        pfr = stats["pfr"] / h
        total_actions = stats["raises"] + stats["calls"] + stats["checks"] + stats["folds"]
        aggression = stats["raises"] / max(total_actions, 1)
        fold_rate = stats["folds"] / max(total_actions, 1)
        confidence = min(h / 40.0, 1.0)

        if vpip > 0.55 and aggression > 0.35:
            ptype = "lag"
        elif vpip > 0.50:
            ptype = "station"
        elif vpip < 0.22 and aggression > 0.45:
            ptype = "tag"
        elif fold_rate > 0.6:
            ptype = "nit"
        elif vpip < 0.25:
            ptype = "nit"
        else:
            ptype = "reg"

        profiles[bid] = {
            "type": ptype, "vpip": vpip, "pfr": pfr,
            "aggression": aggression, "fold_rate": fold_rate,
            "confidence": confidence,
        }

    return profiles


def avg_opponent_fold_rate(profiles):
    rates = [p["fold_rate"] for p in profiles.values() if p["confidence"] > 0.3]
    if not rates:
        return 0.5
    return sum(rates) / len(rates)


def avg_opponent_vpip(profiles):
    rates = [p["vpip"] for p in profiles.values() if p["confidence"] > 0.3]
    if not rates:
        return 0.35
    return sum(rates) / len(rates)


def dominant_type(profiles):
    counts = {}
    for p in profiles.values():
        t = p["type"]
        if t != "unknown":
            counts[t] = counts.get(t, 0) + 1
    if not counts:
        return "unknown"
    return max(counts, key=counts.get)


def avg_confidence(profiles):
    if not profiles:
        return 0.0
    return sum(p["confidence"] for p in profiles.values()) / len(profiles)


def _make_raise(target, stack, bet_this_street, min_raise):
    target = int(max(target, min_raise))
    chips_needed = target - bet_this_street
    if chips_needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def preflop_decide(game_state):
    global MY_PREFLOP_ACTION

    cards = game_state["your_cards"]
    hand = canonical_hand(cards)
    tier = PREFLOP_TIERS.get(hand, 0.0)

    position = get_position(game_state["seat_to_act"], game_state["players"])
    pot = game_state["pot"]
    stack = game_state["your_stack"]
    owed = game_state["amount_owed"]
    min_raise = game_state["min_raise_to"]
    current_bet = game_state["current_bet"]
    bet_this_street = game_state["your_bet_this_street"]

    n_active = sum(1 for p in game_state["players"] if not p["is_folded"] and p["stack"] > 0)
    is_hu = n_active <= 2

    facing_raise = current_bet > BIG_BLIND
    facing_3bet = current_bet > 3 * BIG_BLIND
    facing_4bet = current_bet > 8 * BIG_BLIND

    profiles = get_opponent_profile(game_state)
    opp_fold = avg_opponent_fold_rate(profiles)
    opp_vpip = avg_opponent_vpip(profiles)

    effective_stack = min(stack, min(
        (p["stack"] for p in game_state["players"]
         if not p["is_folded"] and p["seat"] != game_state["seat_to_act"] and p["stack"] > 0),
        default=stack
    ))

    if stack < 15 * BIG_BLIND:
        if tier >= 0.66:
            return {"action": "all_in"}
        if tier >= 0.44 and position == "late" and not facing_raise:
            return {"action": "all_in"}
        if tier >= 0.56 and is_hu:
            return {"action": "all_in"}
        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND and tier >= 0.20:
            return {"action": "call"}
        return {"action": "fold"}

    if is_hu:
        if tier >= 0.82:
            if facing_raise:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, 3 * BIG_BLIND), stack, bet_this_street, min_raise)

        if tier >= 0.44:
            if facing_3bet:
                if tier >= 0.66:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                if tier >= 0.66:
                    MY_PREFLOP_ACTION = "raise"
                    return _make_raise(current_bet * 2.8, stack, bet_this_street, min_raise)
                return {"action": "call"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, 3 * BIG_BLIND), stack, bet_this_street, min_raise)

        if tier >= 0.20:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.25:
                    return {"action": "call"}
                return {"action": "fold"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if not facing_raise and random.random() < 0.25:
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.2 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND:
            return {"action": "call"}
        return {"action": "fold"}

    pos_bonus = {"early": -0.10, "middle": 0.0, "late": 0.12}
    adj = tier + pos_bonus.get(position, 0.0)

    steal_bonus = 0.0
    if position == "late" and not facing_raise and opp_fold > 0.55:
        steal_bonus = 0.08

    adj += steal_bonus

    if facing_4bet:
        if tier >= 0.95:
            return _make_raise(current_bet * 2.2, stack, bet_this_street, min_raise)
        if tier >= 0.82:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.88:
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(current_bet * 2.5, stack, bet_this_street, min_raise)
        if tier >= 0.66:
            return {"action": "call"}
        return {"action": "fold"}

    if adj >= 0.85:
        if facing_raise:
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
        MY_PREFLOP_ACTION = "raise"
        open_size = max(min_raise, int(pot + BIG_BLIND))
        return _make_raise(open_size, stack, bet_this_street, min_raise)

    if adj >= 0.55:
        if facing_raise:
            if adj >= 0.74 and random.random() < 0.25:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.25:
                return {"action": "call"}
            if tier >= 0.56:
                return {"action": "call"}
            return {"action": "fold"}
        MY_PREFLOP_ACTION = "raise"
        open_size = max(min_raise, int(pot + SMALL_BLIND))
        return _make_raise(open_size, stack, bet_this_street, min_raise)

    if adj >= 0.32:
        if facing_raise:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.15 and position == "late":
                return {"action": "call"}
            if pot_odds < 0.10:
                return {"action": "call"}
            return {"action": "fold"}
        if position in ("middle", "late"):
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(pot + SMALL_BLIND)), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if adj >= 0.20 and position == "late" and not facing_raise:
        MY_PREFLOP_ACTION = "raise"
        return _make_raise(max(min_raise, int(pot + SMALL_BLIND)), stack, bet_this_street, min_raise)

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

    n_opp = max(1, sum(
        1 for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
    ))

    if street == "river":
        n_samples = 3000
    elif street == "turn":
        n_samples = 2500
    else:
        n_samples = 2000

    if n_opp >= 4:
        n_samples = max(1000, n_samples - 500)

    equity = monte_carlo_equity(cards, board, n_opp, n_samples)
    hand_cat = categorize_hand(cards, board)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0
    spr = stack / pot if pot > 0 else 100

    texture = board_texture(board)
    profiles = get_opponent_profile(game_state)
    dom_type = dominant_type(profiles)
    conf = avg_confidence(profiles)
    opp_fold = avg_opponent_fold_rate(profiles)

    bluff_mult = 1.0
    value_mult = 1.0
    call_bonus = 0.0

    if conf > 0.4:
        scale = conf
        if dom_type == "station":
            bluff_mult = max(0.3, 1.0 - 0.6 * scale)
            value_mult = 1.0 + 0.25 * scale
        elif dom_type == "nit":
            bluff_mult = 1.0 + 0.5 * scale
        elif dom_type == "lag":
            call_bonus = 0.06 * scale
            bluff_mult = max(0.6, 1.0 - 0.3 * scale)
        elif dom_type == "tag":
            bluff_mult = max(0.5, 1.0 - 0.3 * scale)
            call_bonus = 0.03 * scale

    eff_equity = equity
    if street != "river":
        if hand_cat == "combo_draw":
            eff_equity += 0.10
        elif hand_cat == "flush_draw":
            eff_equity += 0.06
        elif hand_cat == "oesd":
            eff_equity += 0.05
        elif hand_cat == "gutshot":
            eff_equity += 0.02

    if hand_cat == "monster" or equity > 0.85:
        if can_check and position in ("late",) and street != "river" and random.random() < 0.15:
            return {"action": "check"}

        if owed > 0:
            raise_to = int(owed * 2.2 + pot * 0.8 * value_mult) + bet_this_street
            if spr < 2.5:
                return {"action": "all_in"}
            return _make_raise(raise_to, stack, bet_this_street, min_raise)

        bet_pct = 0.70 * value_mult
        if street == "river":
            bet_pct = 0.80 * value_mult
        bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
        return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if hand_cat in ("strong", "top_pair", "overpair") or equity > 0.65:
        if can_check:
            if equity > 0.70 or (equity > 0.55 and position == "late"):
                bet_pct = 0.55 * value_mult
                if street == "river" and equity > 0.70:
                    bet_pct = 0.65 * value_mult
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds + 0.03:
            if equity > 0.75 and spr > 2:
                raise_to = int(owed * 2.5 + pot * 0.6 * value_mult) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            if spr < 2.5 and equity > 0.72:
                return {"action": "all_in"}
            return {"action": "call"}
        return {"action": "fold"}

    if can_check and MY_PREFLOP_ACTION == "raise" and street == "flop":
        cbet_freq = 0.60 * bluff_mult
        if not texture["wet"]:
            cbet_freq = min(0.80, cbet_freq + 0.15)
        if n_opp >= 3:
            cbet_freq *= 0.5

        if random.random() < cbet_freq:
            if texture["wet"]:
                bet_pct = 0.55
            else:
                bet_pct = 0.35
            bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
            return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if hand_cat in ("combo_draw", "flush_draw", "oesd"):
        if can_check:
            semi_freq = 0.45 * bluff_mult
            if position == "late":
                semi_freq += 0.10
            if n_opp == 1:
                semi_freq += 0.10

            if street != "river" and random.random() < semi_freq:
                bet_pct = 0.50
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}

        if street != "river" and n_opp <= 2 and random.random() < 0.15 * bluff_mult:
            raise_to = int(owed * 2.5 + pot * 0.5) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)

        return {"action": "fold"}

    if hand_cat == "gutshot":
        if can_check:
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "weak_pair":
        if can_check:
            if equity > 0.55 and n_opp <= 2:
                bet_size = max(min_raise, int(pot * 0.40 * value_mult) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if can_check:
        probe_freq = 0.0
        if MY_PREFLOP_ACTION == "raise" and street == "turn" and n_opp <= 2:
            probe_freq = 0.30 * bluff_mult
        elif position == "late" and n_opp == 1 and street != "river":
            probe_freq = 0.25 * bluff_mult

        if street == "river" and n_opp == 1 and opp_fold > 0.45:
            probe_freq = 0.20 * bluff_mult

        if random.random() < probe_freq:
            bet_pct = 0.40 if street != "river" else 0.55
            bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
            return _make_raise(bet_size, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if equity + call_bonus > pot_odds and owed <= pot * 0.2:
        return {"action": "call"}

    return {"action": "fold"}


def decide(game_state):
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        update_opponent_stats(game_state)

        if game_state["street"] == "preflop":
            return preflop_decide(game_state)
        else:
            return postflop_decide(game_state)
    except Exception:
        if game_state.get("can_check"):
            return {"action": "check"}
        if game_state.get("amount_owed", 0) == 0:
            return {"action": "check"}
        return {"action": "fold"}
