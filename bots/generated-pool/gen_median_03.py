"""
gen_median_03 — Competitive poker bot for Fullhouse Hackathon.
Monte Carlo equity via eval7, opponent modeling with adaptive exploitation,
position-aware play, continuation betting, draw handling, ICM-lite stack
pressure, and polarised bet sizing.
"""
import random
import eval7

BOT_NAME = "GenMedian03"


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
PREV_STREET_ACTIONS = {}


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
        (0.96, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo", "AQs"]),
        (0.83, ["TT", "AJs", "AQo", "KQs"]),
        (0.76, ["99", "ATs", "KJs", "KQo", "KTs", "QJs"]),
        (0.68, ["88", "A9s", "AJo", "ATo", "QTs", "JTs", "T9s"]),
        (0.58, ["77", "66", "A8s", "A7s", "A5s", "A6s", "KJo", "KTo", "QJo",
                 "K9s", "Q9s", "J9s", "98s", "87s", "76s"]),
        (0.46, ["55", "44", "A4s", "A3s", "A2s", "QTo", "JTo", "T8s", "97s",
                 "86s", "75s", "65s", "54s"]),
        (0.34, ["33", "22", "A9o", "A8o", "K8s", "K7s", "J8s", "T7s", "96s",
                 "85s", "74s", "64s", "53s"]),
        (0.22, ["A7o", "A6o", "A5o", "K9o", "K6s", "K5s", "Q8s", "J7s",
                 "T6s", "95s", "84s", "73s", "63s", "43s"]),
        (0.12, ["A4o", "A3o", "A2o", "K4s", "K3s", "K2s", "Q7s", "Q6s",
                 "J6s", "T5s", "94s", "83s", "72s", "62s", "52s", "42s", "32s"]),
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


def is_in_position(seat, players):
    """True if we act last among remaining active players."""
    active = [p["seat"] for p in players if not p["is_folded"] and p["stack"] > 0]
    if not active:
        return True
    return seat == active[-1]


def monte_carlo_equity(my_cards_str, board_str, n_opponents, n_samples=2000):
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

    try:
        my = [eval7.Card(c) for c in my_cards_str]
        bd = [eval7.Card(c) for c in board_str]
    except Exception:
        return "nothing"

    full = my + bd
    my_score = eval7.evaluate(full)
    hand_type = eval7.handtype(my_score)

    if hand_type in ("Straight Flush", "Four of a Kind", "Full House"):
        return "nuts"
    if hand_type == "Flush":
        return "monster"
    if hand_type == "Straight":
        return "strong"
    if hand_type == "Three of a Kind":
        return "strong"
    if hand_type == "Two Pair":
        board_ranks = sorted([RANK_VAL.get(c[0], 13) for c in board_str])
        my_ranks = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        if any(r <= 2 for r in my_ranks):
            return "strong"
        return "two_pair"
    if hand_type == "Pair":
        board_ranks = [c[0] for c in board_str]
        my_ranks = [c[0] for c in my_cards_str]
        if board_ranks:
            top_board = min(RANK_VAL.get(r, 13) for r in board_ranks)
            for mr in my_ranks:
                if RANK_VAL.get(mr, 13) == top_board:
                    other = [RANK_VAL.get(r, 13) for r in my_ranks if r != mr]
                    if other and other[0] <= 4:
                        return "top_pair_good_kicker"
                    return "top_pair"
            if my_ranks[0] == my_ranks[1] and RANK_VAL.get(my_ranks[0], 13) < top_board:
                return "overpair"
            sorted_board = sorted([RANK_VAL.get(r, 13) for r in board_ranks])
            for mr in my_ranks:
                rv = RANK_VAL.get(mr, 13)
                if len(sorted_board) >= 2 and sorted_board[0] < rv < sorted_board[-1]:
                    return "middle_pair"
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
    if 0 in all_ranks:
        all_ranks.append(13)

    has_oesd = False
    for i in range(len(all_ranks) - 3):
        window = all_ranks[i:i + 4]
        if window[-1] - window[0] == 3:
            my_rv = set(RANK_VAL.get(c[0], 13) for c in my_cards_str)
            if my_rv & set(window):
                has_oesd = True
                break

    has_gutshot = False
    if not has_oesd:
        for i in range(len(all_ranks) - 3):
            window = all_ranks[i:i + 4]
            if window[-1] - window[0] <= 4:
                my_rv = set(RANK_VAL.get(c[0], 13) for c in my_cards_str)
                if my_rv & set(window):
                    has_gutshot = True
                    break

    has_overcards = False
    if board_str:
        top_board = min(RANK_VAL.get(c[0], 13) for c in board_str)
        if all(RANK_VAL.get(c[0], 13) < top_board for c in my_cards_str):
            has_overcards = True

    if has_flush_draw and has_oesd:
        return "combo_draw"
    if has_flush_draw:
        return "flush_draw"
    if has_oesd:
        return "oesd"
    if has_gutshot and has_overcards:
        return "gutshot_overcards"
    if has_gutshot:
        return "gutshot"
    if has_overcards:
        return "overcards"

    return "nothing"


def board_texture(board_str):
    if len(board_str) < 3:
        return {"wet": False, "paired": False, "monotone": False, "connected": False,
                "high": False, "flush_possible": False, "straight_possible": False}

    ranks = [RANK_VAL.get(c[0], 13) for c in board_str]
    suits = [c[1] for c in board_str]

    suit_counts = {}
    for s in suits:
        suit_counts[s] = suit_counts.get(s, 0) + 1

    monotone = max(suit_counts.values()) >= 3
    flush_possible = max(suit_counts.values()) >= 3

    rank_set = sorted(set(ranks))
    paired = len(rank_set) < len(ranks)
    high = min(ranks) <= 3

    connected = False
    for i in range(len(rank_set) - 1):
        if rank_set[i + 1] - rank_set[i] <= 1:
            connected = True
            break

    straight_possible = False
    for i in range(len(rank_set)):
        for j in range(i + 2, len(rank_set)):
            if rank_set[j] - rank_set[i] <= 4:
                straight_possible = True

    wet = flush_possible or (connected and not paired)
    return {"wet": wet, "paired": paired, "monotone": monotone, "connected": connected,
            "high": high, "flush_possible": flush_possible, "straight_possible": straight_possible}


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
        "postflop_calls": 0,
        "postflop_checks": 0,
        "cbet_opportunities": 0,
        "cbet_made": 0,
        "fold_to_raise": 0,
        "raise_faced": 0,
        "threebets": 0,
        "fold_to_3bet": 0,
        "threebets_faced": 0,
        "river_bets": 0,
        "showdown_wins": 0,
        "showdowns": 0,
        "big_bets": 0,
        "total_bets_made": 0,
    }


def update_opponent_stats(game_state):
    global HANDS_PLAYED, LAST_HAND_ID, MY_PREFLOP_ACTION, PREV_HAND_LOG, PREV_STREET_ACTIONS

    hand_id = game_state.get("hand_id", "")

    if hand_id != LAST_HAND_ID:
        if PREV_HAND_LOG and LAST_HAND_ID is not None:
            _process_hand(PREV_HAND_LOG, game_state["players"])
        LAST_HAND_ID = hand_id
        HANDS_PLAYED += 1
        MY_PREFLOP_ACTION = None
        PREV_HAND_LOG = []
        PREV_STREET_ACTIONS = {}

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
    preflop_raise_count = 0
    street = "preflop"

    for entry in action_log:
        seat = entry.get("seat")
        act = entry.get("action", "")
        bid = seat_to_bot.get(seat, "")
        if not bid or bid not in OPPONENT_STATS:
            continue
        stats = OPPONENT_STATS[bid]

        if act in ("small_blind", "big_blind", "deal"):
            continue

        if act == "fold":
            stats["folds"] += 1
            if street != "preflop":
                stats["postflop_folds"] += 1
        elif act == "check":
            stats["checks"] += 1
            if street != "preflop":
                stats["postflop_checks"] += 1
        elif act == "call":
            stats["calls"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
            else:
                stats["postflop_calls"] += 1
        elif act in ("raise", "all_in"):
            stats["raises"] += 1
            if street == "preflop":
                preflop_vpip.add(bid)
                preflop_raisers.add(bid)
                preflop_raise_count += 1
                if preflop_raise_count >= 2:
                    stats["threebets"] += 1
            else:
                stats["postflop_bets"] += 1
                stats["total_bets_made"] += 1
                if street == "river":
                    stats["river_bets"] += 1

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
        if not stats or stats["hands_dealt"] < 8:
            profiles[bid] = {"type": "unknown", "vpip": 0.33, "pfr": 0.20,
                             "aggression": 0.30, "fold_rate": 0.45,
                             "postflop_agg": 0.30, "confidence": 0.0}
            continue

        h = stats["hands_dealt"]
        vpip = stats["vpip"] / h
        pfr = stats["pfr"] / h
        total_actions = stats["raises"] + stats["calls"] + stats["checks"] + stats["folds"]
        aggression = stats["raises"] / max(total_actions, 1)
        fold_rate = stats["folds"] / max(total_actions, 1)

        postflop_total = (stats["postflop_bets"] + stats["postflop_calls"] +
                          stats["postflop_checks"] + stats["postflop_folds"])
        postflop_agg = stats["postflop_bets"] / max(postflop_total, 1)

        confidence = min(h / 30.0, 1.0)

        if vpip > 0.55 and aggression > 0.35:
            ptype = "lag"
        elif vpip > 0.50:
            ptype = "station"
        elif vpip < 0.20 and aggression > 0.45:
            ptype = "tag"
        elif fold_rate > 0.60:
            ptype = "nit"
        elif vpip < 0.23:
            ptype = "nit"
        elif aggression > 0.40:
            ptype = "aggro_reg"
        else:
            ptype = "reg"

        profiles[bid] = {
            "type": ptype, "vpip": vpip, "pfr": pfr,
            "aggression": aggression, "fold_rate": fold_rate,
            "postflop_agg": postflop_agg, "confidence": confidence,
        }

    return profiles


def avg_opponent_fold_rate(profiles):
    rates = [p["fold_rate"] for p in profiles.values() if p["confidence"] > 0.25]
    if not rates:
        return 0.45
    return sum(rates) / len(rates)


def avg_opponent_vpip(profiles):
    rates = [p["vpip"] for p in profiles.values() if p["confidence"] > 0.25]
    if not rates:
        return 0.33
    return sum(rates) / len(rates)


def avg_opponent_postflop_agg(profiles):
    rates = [p["postflop_agg"] for p in profiles.values() if p["confidence"] > 0.25]
    if not rates:
        return 0.30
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


def effective_stack(game_state):
    my_stack = game_state["your_stack"]
    opp_stacks = [
        p["stack"] for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"] and p["stack"] > 0
    ]
    if not opp_stacks:
        return my_stack
    return min(my_stack, max(opp_stacks))


def count_actions_this_street(action_log, street):
    """Count raise/call/check actions on the current street."""
    raises = 0
    calls = 0
    on_street = False
    for entry in action_log:
        act = entry.get("action", "")
        if act == "deal":
            dealt_street = entry.get("street", "")
            if dealt_street == street:
                on_street = True
                raises = 0
                calls = 0
            elif on_street:
                break
            continue
        if on_street or street == "preflop":
            if act in ("raise", "all_in"):
                raises += 1
            elif act == "call":
                calls += 1
    return raises, calls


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
    eff = effective_stack(game_state)
    bb_eff = eff / BIG_BLIND

    if stack < 12 * BIG_BLIND:
        if tier >= 0.58:
            return {"action": "all_in"}
        if tier >= 0.46 and position == "late" and not facing_raise:
            return {"action": "all_in"}
        if tier >= 0.46 and is_hu:
            return {"action": "all_in"}
        if tier >= 0.22 and is_hu and not facing_raise:
            return {"action": "all_in"}
        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND and tier >= 0.22:
            return {"action": "call"}
        return {"action": "fold"}

    if stack < 20 * BIG_BLIND:
        if tier >= 0.83:
            if facing_raise:
                return {"action": "all_in"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)
        if tier >= 0.58:
            if facing_3bet:
                if tier >= 0.76:
                    return {"action": "all_in"}
                return {"action": "fold"}
            if facing_raise:
                return {"action": "call"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)
        if tier >= 0.34:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.18 and position == "late":
                    return {"action": "call"}
                return {"action": "fold"}
            if position in ("middle", "late") or is_hu:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if is_hu:
        if tier >= 0.83:
            if facing_3bet:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(current_bet * 2.5, stack, bet_this_street, min_raise)
            if facing_raise:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(3 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if tier >= 0.46:
            if facing_3bet:
                if tier >= 0.68:
                    return {"action": "call"}
                return {"action": "fold"}
            if facing_raise:
                if tier >= 0.68:
                    MY_PREFLOP_ACTION = "raise"
                    return _make_raise(current_bet * 2.8, stack, bet_this_street, min_raise)
                return {"action": "call"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if tier >= 0.22:
            if facing_raise:
                pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
                if pot_odds < 0.22:
                    return {"action": "call"}
                return {"action": "fold"}
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if tier >= 0.12:
            if not facing_raise and random.random() < 0.30:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(max(min_raise, int(2.2 * BIG_BLIND)), stack, bet_this_street, min_raise)

        if game_state["can_check"]:
            return {"action": "check"}
        if owed <= SMALL_BLIND:
            return {"action": "call"}
        return {"action": "fold"}

    pos_bonus = {"early": -0.10, "middle": 0.0, "late": 0.10}
    adj = tier + pos_bonus.get(position, 0.0)

    steal_bonus = 0.0
    if position == "late" and not facing_raise and opp_fold > 0.50:
        steal_bonus = min(0.12, (opp_fold - 0.50) * 0.4)
    adj += steal_bonus

    if opp_vpip > 0.50 and position == "early":
        adj -= 0.05

    if facing_4bet:
        if tier >= 0.96:
            return _make_raise(current_bet * 2.2, stack, bet_this_street, min_raise)
        if tier >= 0.83:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(current_bet * 2.5, stack, bet_this_street, min_raise)
        if tier >= 0.68:
            return {"action": "call"}
        if tier >= 0.58 and position == "late":
            return {"action": "call"}
        return {"action": "fold"}

    if adj >= 0.85:
        if facing_raise:
            MY_PREFLOP_ACTION = "raise"
            return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
        MY_PREFLOP_ACTION = "raise"
        open_size = max(min_raise, int(2.5 * BIG_BLIND + BIG_BLIND * (n_active - 2) * 0.5))
        return _make_raise(open_size, stack, bet_this_street, min_raise)

    if adj >= 0.55:
        if facing_raise:
            if adj >= 0.75 and random.random() < 0.28:
                MY_PREFLOP_ACTION = "raise"
                return _make_raise(current_bet * 3, stack, bet_this_street, min_raise)
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.22 or tier >= 0.58:
                return {"action": "call"}
            return {"action": "fold"}
        MY_PREFLOP_ACTION = "raise"
        open_size = max(min_raise, int(2.5 * BIG_BLIND + BIG_BLIND * (n_active - 2) * 0.5))
        return _make_raise(open_size, stack, bet_this_street, min_raise)

    if adj >= 0.34:
        if facing_raise:
            pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 1
            if pot_odds < 0.15 and position == "late":
                return {"action": "call"}
            if pot_odds < 0.10:
                return {"action": "call"}
            return {"action": "fold"}
        if position in ("middle", "late"):
            MY_PREFLOP_ACTION = "raise"
            open_size = max(min_raise, int(2.5 * BIG_BLIND))
            return _make_raise(open_size, stack, bet_this_street, min_raise)
        if game_state["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if adj >= 0.20 and position == "late" and not facing_raise:
        MY_PREFLOP_ACTION = "raise"
        return _make_raise(max(min_raise, int(2.5 * BIG_BLIND)), stack, bet_this_street, min_raise)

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
    ip = is_in_position(game_state["seat_to_act"], game_state["players"])

    n_opp = max(1, sum(
        1 for p in game_state["players"]
        if not p["is_folded"] and p["seat"] != game_state["seat_to_act"]
    ))

    if street == "river":
        n_samples = 3500
    elif street == "turn":
        n_samples = 2500
    else:
        n_samples = 2000
    if n_opp >= 4:
        n_samples = max(1200, n_samples - 600)

    equity = monte_carlo_equity(cards, board, n_opp, n_samples)
    hand_cat = categorize_hand(cards, board)
    pot_odds = owed / (pot + owed) if (pot + owed) > 0 else 0.0
    spr = stack / pot if pot > 0 else 100

    texture = board_texture(board)
    profiles = get_opponent_profile(game_state)
    dom_type = dominant_type(profiles)
    conf = avg_confidence(profiles)
    opp_fold = avg_opponent_fold_rate(profiles)
    opp_postflop_agg = avg_opponent_postflop_agg(profiles)

    bluff_mult = 1.0
    value_mult = 1.0
    call_bonus = 0.0

    if conf > 0.3:
        scale = conf
        if dom_type == "station":
            bluff_mult = max(0.2, 1.0 - 0.7 * scale)
            value_mult = 1.0 + 0.30 * scale
        elif dom_type == "nit":
            bluff_mult = 1.0 + 0.6 * scale
            value_mult = max(0.7, 1.0 - 0.2 * scale)
        elif dom_type == "lag":
            call_bonus = 0.08 * scale
            bluff_mult = max(0.5, 1.0 - 0.4 * scale)
        elif dom_type == "aggro_reg":
            call_bonus = 0.05 * scale
            bluff_mult = max(0.6, 1.0 - 0.3 * scale)
        elif dom_type == "tag":
            bluff_mult = max(0.5, 1.0 - 0.3 * scale)
            call_bonus = 0.04 * scale

    eff_equity = equity
    if street != "river":
        if hand_cat == "combo_draw":
            eff_equity += 0.12
        elif hand_cat == "flush_draw":
            eff_equity += 0.07
        elif hand_cat == "oesd":
            eff_equity += 0.06
        elif hand_cat == "gutshot_overcards":
            eff_equity += 0.04
        elif hand_cat == "gutshot":
            eff_equity += 0.02
        elif hand_cat == "overcards":
            eff_equity += 0.02

    if hand_cat == "nuts" or equity > 0.90:
        if can_check and ip and street != "river" and random.random() < 0.20:
            return {"action": "check"}
        if owed > 0:
            if spr < 2.0:
                return {"action": "all_in"}
            raise_to = int(owed * 2.5 + pot * 0.85 * value_mult) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)
        if spr < 2.0:
            return {"action": "all_in"}
        bet_pct = 0.75 * value_mult
        if street == "river":
            bet_pct = 0.85 * value_mult
        bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
        return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if hand_cat == "monster" or equity > 0.82:
        if owed > 0:
            if spr < 2.5:
                return {"action": "all_in"}
            raise_to = int(owed * 2.2 + pot * 0.7 * value_mult) + bet_this_street
            return _make_raise(raise_to, stack, bet_this_street, min_raise)
        bet_pct = 0.65 * value_mult
        if street == "river":
            bet_pct = 0.75 * value_mult
        bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
        return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if hand_cat in ("strong", "top_pair_good_kicker", "overpair", "two_pair") or equity > 0.65:
        if can_check:
            if equity > 0.72:
                bet_pct = 0.60 * value_mult
                if street == "river":
                    bet_pct = 0.70 * value_mult
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            if equity > 0.55 and (ip or n_opp == 1):
                bet_pct = 0.45 * value_mult
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds + 0.02:
            if equity > 0.75 and spr > 2:
                raise_to = int(owed * 2.5 + pot * 0.55 * value_mult) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            if spr < 2.0 and equity > 0.68:
                return {"action": "all_in"}
            return {"action": "call"}
        if equity > 0.45 and owed <= pot * 0.35:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat in ("top_pair", "middle_pair") or (equity > 0.50 and equity <= 0.65):
        if can_check:
            if ip and equity > 0.55 and n_opp <= 2:
                bet_pct = 0.40
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        if equity > 0.40 and owed <= pot * 0.50 and street != "river":
            return {"action": "call"}
        return {"action": "fold"}

    if can_check and MY_PREFLOP_ACTION == "raise" and street == "flop":
        cbet_freq = 0.62 * bluff_mult
        if not texture["wet"]:
            cbet_freq = min(0.82, cbet_freq + 0.18)
        if texture["high"]:
            cbet_freq += 0.05
        if n_opp >= 3:
            cbet_freq *= 0.45

        if random.random() < cbet_freq:
            if texture["wet"]:
                bet_pct = 0.55
            else:
                bet_pct = 0.33
            bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
            return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if can_check and MY_PREFLOP_ACTION == "raise" and street == "turn" and n_opp <= 2:
        barrel_freq = 0.32 * bluff_mult
        if equity > 0.40:
            barrel_freq += 0.15
        if random.random() < barrel_freq:
            bet_pct = 0.50
            bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
            return _make_raise(bet_size, stack, bet_this_street, min_raise)

    if hand_cat in ("combo_draw", "flush_draw", "oesd"):
        if can_check:
            semi_freq = 0.48 * bluff_mult
            if ip:
                semi_freq += 0.10
            if n_opp == 1:
                semi_freq += 0.08

            if street != "river" and random.random() < semi_freq:
                bet_pct = 0.55
                bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}

        if eff_equity + call_bonus > pot_odds:
            if hand_cat == "combo_draw" and street != "river" and n_opp <= 2 and random.random() < 0.25 * bluff_mult:
                raise_to = int(owed * 2.5 + pot * 0.5) + bet_this_street
                return _make_raise(raise_to, stack, bet_this_street, min_raise)
            return {"action": "call"}

        if hand_cat == "combo_draw" and street != "river" and owed <= pot * 0.5:
            return {"action": "call"}

        return {"action": "fold"}

    if hand_cat == "gutshot_overcards":
        if can_check:
            if ip and n_opp == 1 and street != "river" and random.random() < 0.30 * bluff_mult:
                bet_size = max(min_raise, int(pot * 0.45) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        if owed <= pot * 0.25 and street != "river":
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "gutshot":
        if can_check:
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "weak_pair":
        if can_check:
            if equity > 0.52 and n_opp <= 2 and ip:
                bet_size = max(min_raise, int(pot * 0.35 * value_mult) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds:
            return {"action": "call"}
        if equity > 0.35 and owed <= pot * 0.30:
            return {"action": "call"}
        return {"action": "fold"}

    if hand_cat == "overcards":
        if can_check:
            if ip and n_opp == 1 and random.random() < 0.22 * bluff_mult:
                bet_size = max(min_raise, int(pot * 0.40) + bet_this_street)
                return _make_raise(bet_size, stack, bet_this_street, min_raise)
            return {"action": "check"}
        if eff_equity + call_bonus > pot_odds and owed <= pot * 0.35:
            return {"action": "call"}
        return {"action": "fold"}

    if can_check:
        probe_freq = 0.0

        if ip and n_opp == 1 and street != "river":
            probe_freq = 0.25 * bluff_mult
        elif MY_PREFLOP_ACTION == "raise" and street == "turn" and n_opp <= 2:
            probe_freq = 0.22 * bluff_mult

        if street == "river" and n_opp == 1 and opp_fold > 0.45:
            probe_freq = 0.22 * bluff_mult

        if random.random() < probe_freq:
            if street == "river":
                bet_pct = 0.65
            else:
                bet_pct = 0.40
            bet_size = max(min_raise, int(pot * bet_pct) + bet_this_street)
            return _make_raise(bet_size, stack, bet_this_street, min_raise)

        return {"action": "check"}

    if equity + call_bonus > pot_odds and owed <= pot * 0.18:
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
