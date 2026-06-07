"""
gen_median_06 — Competitive 6-max NLHE bot.
Monte Carlo equity via eval7, position-aware preflop ranges,
pot-odds-driven postflop calls, value betting when ahead,
semi-bluffs with draws, opponent modeling, and stack-aware sizing.
Focuses on not hemorrhaging chips in marginal spots.
"""
import random
import eval7

BOT_NAME = "GenMedian06"


RANK_ORDER = "AKQJT98765432"
RANK_VAL = {r: i for i, r in enumerate(RANK_ORDER)}
BB = 100
SB = 50


PREFLOP_TIERS = {}


def _canonical(cards):
    """Return canonical hand string like 'AKs', 'TT', '87o'."""
    r1, r2 = cards[0][0], cards[1][0]
    if RANK_VAL[r1] > RANK_VAL[r2]:
        r1, r2 = r2, r1
    if r1 == r2:
        return r1 + r2
    suited = "s" if cards[0][1] == cards[1][1] else "o"
    return r1 + r2 + suited


def _build_tiers():
    tiers = [
        (1.00, ["AA", "KK"]),
        (0.96, ["QQ", "AKs"]),
        (0.90, ["JJ", "AKo", "AQs"]),
        (0.84, ["TT", "AJs", "AQo", "KQs"]),
        (0.76, ["99", "ATs", "KJs", "KQo", "KTs", "QJs"]),
        (0.68, ["88", "A9s", "AJo", "ATo", "QTs", "JTs", "T9s"]),
        (0.58, ["77", "66", "A8s", "A7s", "A5s", "A6s", "KJo", "KTo", "QJo",
                 "K9s", "Q9s", "J9s", "98s", "87s", "76s"]),
        (0.46, ["55", "44", "A4s", "A3s", "A2s", "QTo", "JTo", "T8s", "97s",
                 "86s", "75s", "65s", "54s"]),
        (0.34, ["33", "22", "A9o", "A8o", "K8s", "K7s", "K6s", "J8s", "T7s",
                 "96s", "85s", "74s", "64s", "53s", "43s"]),
        (0.22, ["A7o", "A6o", "A5o", "A4o", "K9o", "K5s", "K4s", "K3s", "K2s",
                 "Q8s", "Q7s", "J7s", "T6s", "95s", "84s", "73s", "63s", "52s"]),
        (0.12, ["A3o", "A2o", "K8o", "K7o", "Q9o", "Q6s", "J6s", "T5s", "94s",
                 "83s", "72s", "62s", "42s", "32s"]),
    ]
    for score, hands in tiers:
        for h in hands:
            PREFLOP_TIERS[h] = score


_build_tiers()


_opp_stats = {}
_last_hand_id = None
_hands_played = 0
_prev_action_log = []
_was_pfr = False
_my_seat_id = None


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
        "went_to_showdown": 0,
    }


def _update_tracking(gs):
    global _last_hand_id, _hands_played, _prev_action_log, _my_seat_id

    hid = gs.get("hand_id", "")
    _my_seat_id = gs["seat_to_act"]

    if hid != _last_hand_id:
        if _prev_action_log and _last_hand_id is not None:
            _process_prev_hand(_prev_action_log, gs["players"])
        _last_hand_id = hid
        _hands_played += 1
        _prev_action_log = []

    for p in gs["players"]:
        bid = p["bot_id"]
        if bid not in _opp_stats:
            _opp_stats[bid] = _init_stats()

    _prev_action_log = list(gs.get("action_log", []))


def _process_prev_hand(log, players):
    seat_bot = {p["seat"]: p["bot_id"] for p in players}
    for bid in set(seat_bot.values()):
        if bid in _opp_stats:
            _opp_stats[bid]["hands"] += 1

    vpip_set = set()
    pfr_set = set()
    first_raise = False

    for e in log:
        seat = e.get("seat")
        act = e.get("action", "")
        bid = seat_bot.get(seat, "")
        if not bid or bid not in _opp_stats:
            continue
        st = _opp_stats[bid]
        if act in ("small_blind", "big_blind", "post_blind", "deal"):
            continue
        if act == "fold":
            st["folds"] += 1
        elif act == "check":
            st["checks"] += 1
        elif act == "call":
            st["calls"] += 1
            vpip_set.add(bid)
        elif act in ("raise", "all_in"):
            st["raises"] += 1
            vpip_set.add(bid)
            if not first_raise:
                first_raise = True
            pfr_set.add(bid)

    for bid in vpip_set:
        if bid in _opp_stats:
            _opp_stats[bid]["vpip"] += 1
    for bid in pfr_set:
        if bid in _opp_stats:
            _opp_stats[bid]["pfr"] += 1


def _villain_profile(gs):
    """Aggregate opponent tendencies for active villains."""
    my_seat = gs["seat_to_act"]
    vpips, aggs, folds = [], [], []
    min_h = 8
    for p in gs["players"]:
        if p["seat"] == my_seat or p["is_folded"]:
            continue
        st = _opp_stats.get(p["bot_id"])
        if not st or st["hands"] < min_h:
            continue
        h = st["hands"]
        vpips.append(st["vpip"] / h)
        total = st["raises"] + st["calls"] + st["checks"] + st["folds"]
        if total > 0:
            aggs.append(st["raises"] / total)
            folds.append(st["folds"] / total)

    if not vpips:
        return {"vpip": 0.35, "agg": 0.30, "fold": 0.40, "confident": False}
    return {
        "vpip": sum(vpips) / len(vpips),
        "agg": sum(aggs) / len(aggs) if aggs else 0.30,
        "fold": sum(folds) / len(folds) if folds else 0.40,
        "confident": True,
    }


def _position(seat, players):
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


def _mc_equity(my_cards_str, board_str, n_opp, n_samples=2000):
    """Estimate equity via Monte Carlo simulation."""
    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    dead = set(my + bd)
    live = [c for c in eval7.Deck().cards if c not in dead]
    need_board = 5 - len(bd)
    need_total = need_board + n_opp * 2

    if len(live) < need_total:
        return 0.5

    wins = 0.0
    for _ in range(n_samples):
        random.shuffle(live)
        full_bd = bd + live[:need_board]
        my_score = eval7.evaluate(my + full_bd)
        best_opp = -1
        idx = need_board
        for _ in range(n_opp):
            opp_score = eval7.evaluate(list(live[idx:idx + 2]) + full_bd)
            if opp_score > best_opp:
                best_opp = opp_score
            idx += 2
        if my_score > best_opp:
            wins += 1.0
        elif my_score == best_opp:
            wins += 0.5
    return wins / n_samples


def _categorize(my_cards_str, board_str):
    if not board_str:
        return "preflop"

    my = [eval7.Card(c) for c in my_cards_str]
    bd = [eval7.Card(c) for c in board_str]
    score = eval7.evaluate(my + bd)
    ht = eval7.handtype(score)

    if ht in ("Straight Flush", "Four of a Kind", "Full House"):
        return "nuts"
    if ht == "Flush":
        return "monster"
    if ht in ("Straight", "Three of a Kind"):
        return "strong"
    if ht == "Two Pair":
        return "strong"
    if ht == "Pair":
        board_ranks = [RANK_VAL.get(c[0], 13) for c in board_str]
        my_ranks = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        top_board = min(board_ranks) if board_ranks else 13
        if my_ranks[0] == my_ranks[1] and my_ranks[0] < top_board:
            return "overpair"
        if top_board in my_ranks:
            return "top_pair"
        if len(board_ranks) >= 2:
            second = sorted(set(board_ranks))[1] if len(set(board_ranks)) >= 2 else 99
            if second in my_ranks:
                return "middle_pair"
        return "weak_pair"

    my_suits = [c[1] for c in my_cards_str]
    all_suits = [c[1] for c in my_cards_str + board_str]
    suit_cnt = {}
    for s in all_suits:
        suit_cnt[s] = suit_cnt.get(s, 0) + 1

    flush_draw = False
    if len(bd) < 5:
        for s in my_suits:
            if suit_cnt.get(s, 0) >= 4:
                flush_draw = True
                break

    all_rank_vals = sorted(set(
        RANK_VAL.get(c[0], 13) for c in my_cards_str + board_str
    ))
    oesd = False
    gutshot = False
    for i in range(len(all_rank_vals) - 3):
        w = all_rank_vals[i:i + 4]
        gap = w[-1] - w[0]
        if gap == 3:
            oesd = True
        elif gap == 4:
            gutshot = True
    rank_set = set(all_rank_vals)
    if len(rank_set & {0, 9, 10, 11, 12}) >= 4:
        oesd = True

    if flush_draw and oesd:
        return "combo_draw"
    if flush_draw:
        return "flush_draw"
    if oesd:
        return "oesd"
    if gutshot:
        return "gutshot"

    if board_str:
        top_board = min(RANK_VAL.get(c[0], 13) for c in board_str)
        my_rv = [RANK_VAL.get(c[0], 13) for c in my_cards_str]
        if any(v < top_board for v in my_rv):
            return "overcards"

    return "nothing"


def _texture(board_str):
    if len(board_str) < 3:
        return {"wet": False, "paired": False, "monotone": False, "high": False}
    ranks = [RANK_VAL.get(c[0], 13) for c in board_str]
    suits = [c[1] for c in board_str]
    sc = {}
    for s in suits:
        sc[s] = sc.get(s, 0) + 1
    monotone = max(sc.values()) >= 3
    flush_poss = max(sc.values()) >= 3
    rank_set = sorted(set(ranks))
    paired = len(rank_set) < len(ranks)
    connected = False
    for i in range(len(rank_set) - 1):
        if rank_set[i + 1] - rank_set[i] <= 2:
            connected = True
            break
    wet = flush_poss or connected
    high = min(ranks) <= 3
    return {"wet": wet, "paired": paired, "monotone": monotone, "high": high}


def _n_opp(gs):
    return max(1, sum(
        1 for p in gs["players"]
        if not p["is_folded"] and p["seat"] != gs["seat_to_act"]
    ))


def _eff_stack(gs):
    stacks = [gs["your_stack"]]
    for p in gs["players"]:
        if not p["is_folded"] and not p["is_all_in"] and p["seat"] != gs["seat_to_act"]:
            stacks.append(p["stack"])
    return min(stacks) if stacks else gs["your_stack"]


def _raise(target, stack, bet_this, min_raise):
    target = int(max(target, min_raise))
    needed = target - bet_this
    if needed >= stack:
        return {"action": "all_in"}
    return {"action": "raise", "amount": target}


def _pot_bet(pot, frac, bet_this):
    return int(pot * frac) + bet_this


def _preflop(gs):
    global _was_pfr

    cards = gs["your_cards"]
    hand = _canonical(cards)
    tier = PREFLOP_TIERS.get(hand, 0.0)

    pos = _position(gs["seat_to_act"], gs["players"])
    pot = gs["pot"]
    stack = gs["your_stack"]
    owed = gs["amount_owed"]
    mr = gs["min_raise_to"]
    cb = gs["current_bet"]
    bts = gs["your_bet_this_street"]

    n_act = sum(1 for p in gs["players"] if not p["is_folded"] and p["stack"] >= 0)
    is_hu = n_act <= 2

    facing_raise = cb > BB
    facing_3bet = cb > 3 * BB
    facing_4bet = cb > 8 * BB

    vp = _villain_profile(gs)
    _was_pfr = False

    if stack < 12 * BB:
        if tier >= 0.68:
            return {"action": "all_in"}
        if tier >= 0.46 and pos == "late" and not facing_raise:
            return {"action": "all_in"}
        if tier >= 0.58 and is_hu:
            return {"action": "all_in"}
        if gs["can_check"]:
            return {"action": "check"}
        if owed <= SB and tier >= 0.22:
            return {"action": "call"}
        return {"action": "fold"}

    if is_hu:
        if tier >= 0.84:
            _was_pfr = True
            if facing_raise:
                return _raise(cb * 3, stack, bts, mr)
            return _raise(max(mr, 3 * BB), stack, bts, mr)
        if tier >= 0.46:
            if facing_3bet:
                return {"action": "call"} if tier >= 0.68 else {"action": "fold"}
            if facing_raise:
                if tier >= 0.68:
                    _was_pfr = True
                    return _raise(int(cb * 2.8), stack, bts, mr)
                return {"action": "call"}
            _was_pfr = True
            return _raise(max(mr, 3 * BB), stack, bts, mr)
        if tier >= 0.22:
            if facing_raise:
                po = owed / (pot + owed) if (pot + owed) > 0 else 1
                return {"action": "call"} if po < 0.25 else {"action": "fold"}
            _was_pfr = True
            return _raise(max(mr, int(2.5 * BB)), stack, bts, mr)
        if not facing_raise and random.random() < 0.30:
            _was_pfr = True
            return _raise(max(mr, int(2.3 * BB)), stack, bts, mr)
        if gs["can_check"]:
            return {"action": "check"}
        if owed <= SB:
            return {"action": "call"}
        return {"action": "fold"}

    pos_adj = {"early": -0.10, "middle": 0.0, "late": 0.12}
    adj = tier + pos_adj.get(pos, 0.0)

    if pos == "late" and not facing_raise and vp["confident"] and vp["fold"] > 0.50:
        adj += 0.08

    if facing_4bet:
        if tier >= 0.96:
            return {"action": "all_in"}
        if tier >= 0.84:
            return {"action": "call"}
        return {"action": "fold"}

    if facing_3bet:
        if tier >= 0.90:
            _was_pfr = True
            return _raise(int(cb * 2.5), stack, bts, mr)
        if tier >= 0.68:
            return {"action": "call"}
        return {"action": "fold"}

    if adj >= 0.88:
        _was_pfr = True
        if facing_raise:
            return _raise(cb * 3, stack, bts, mr)
        return _raise(max(mr, pot + BB), stack, bts, mr)

    if adj >= 0.60:
        if facing_raise:
            if adj >= 0.76 and random.random() < 0.30:
                _was_pfr = True
                return _raise(cb * 3, stack, bts, mr)
            po = owed / (pot + owed) if (pot + owed) > 0 else 1
            if po < 0.22 or tier >= 0.58:
                return {"action": "call"}
            return {"action": "fold"}
        _was_pfr = True
        return _raise(max(mr, pot + int(0.75 * BB)), stack, bts, mr)

    if adj >= 0.34:
        if facing_raise:
            po = owed / (pot + owed) if (pot + owed) > 0 else 1
            if po < 0.15 and pos == "late":
                return {"action": "call"}
            if po < 0.10:
                return {"action": "call"}
            return {"action": "fold"}
        if pos in ("middle", "late"):
            _was_pfr = True
            return _raise(max(mr, pot + SB), stack, bts, mr)
        if gs["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if adj >= 0.22 and pos == "late" and not facing_raise:
        if random.random() < 0.55:
            _was_pfr = True
            return _raise(max(mr, pot + SB), stack, bts, mr)
        if gs["can_check"]:
            return {"action": "check"}
        return {"action": "fold"}

    if gs["can_check"]:
        return {"action": "check"}
    return {"action": "fold"}


def _postflop(gs):
    cards = gs["your_cards"]
    board = gs["community_cards"]
    street = gs["street"]
    pot = gs["pot"]
    stack = gs["your_stack"]
    owed = gs["amount_owed"]
    mr = gs["min_raise_to"]
    bts = gs["your_bet_this_street"]
    can_chk = gs["can_check"]
    pos = _position(gs["seat_to_act"], gs["players"])

    nopp = _n_opp(gs)
    multiway = nopp >= 3
    spr = stack / pot if pot > 0 else 100
    eff = _eff_stack(gs)

    if street == "river":
        samps = 3500
    elif street == "turn":
        samps = 2800
    else:
        samps = 2200
    if nopp >= 4:
        samps = max(1200, samps - 600)

    equity = _mc_equity(cards, board, nopp, samps)
    cat = _categorize(cards, board)
    po = owed / (pot + owed) if (pot + owed) > 0 else 0.0
    tex = _texture(board)
    vp = _villain_profile(gs)

    bluff_m = 1.0
    val_m = 1.0
    call_b = 0.0

    if vp["confident"]:
        if vp["vpip"] > 0.55 and vp["agg"] > 0.35:
            bluff_m = 0.50
            val_m = 1.15
            call_b = 0.06
        elif vp["vpip"] > 0.50:
            bluff_m = 0.25
            val_m = 1.30
        elif vp["fold"] > 0.55:
            bluff_m = 1.50
        elif vp["vpip"] < 0.22 and vp["agg"] > 0.40:
            bluff_m = 0.65
            call_b = 0.03

    impl = 0.0
    if street != "river":
        impl_map = {"combo_draw": 0.10, "flush_draw": 0.06,
                     "oesd": 0.05, "gutshot": 0.02}
        impl = impl_map.get(cat, 0.0)

    eff_eq = equity + impl

    if cat in ("nuts", "monster") or equity > 0.88:
        if cat == "nuts" and can_chk and pos == "late" and not tex["wet"] and street != "river":
            if random.random() < 0.25:
                return {"action": "check"}

        if owed > 0:
            if spr < 2.0:
                return {"action": "all_in"}
            raise_to = int(owed * 2.2 + pot * 0.85 * val_m) + bts
            return _raise(raise_to, stack, bts, mr)

        sizing = 0.72 * val_m
        if street == "river":
            sizing = 0.85 * val_m
        return _raise(_pot_bet(pot, sizing, bts), stack, bts, mr)

    if cat in ("strong", "overpair", "top_pair") or equity > 0.67:
        if can_chk:
            if equity > 0.72 or (equity > 0.58 and pos == "late" and nopp <= 2):
                sz = 0.55 * val_m
                if street == "river" and equity > 0.72:
                    sz = 0.68 * val_m
                elif tex["wet"]:
                    sz = 0.60 * val_m
                return _raise(_pot_bet(pot, sz, bts), stack, bts, mr)
            return {"action": "check"}

        if eff_eq + call_b > po + 0.04:
            if equity > 0.78 and spr > 2:
                rt = int(owed * 2.5 + pot * 0.65 * val_m) + bts
                return _raise(rt, stack, bts, mr)
            if equity > 0.74 and spr < 2.5:
                return {"action": "all_in"}
            return {"action": "call"}
        if eff_eq + call_b > po - 0.02:
            return {"action": "call"}
        return {"action": "fold"}

    if cat == "middle_pair":
        if can_chk:
            if not tex["wet"] and equity > 0.54 and nopp == 1:
                return _raise(_pot_bet(pot, 0.35 * val_m, bts), stack, bts, mr)
            return {"action": "check"}
        if eff_eq + call_b > po:
            return {"action": "call"}
        return {"action": "fold"}

    if can_chk and _was_pfr and street == "flop":
        cbet_freq = 0.60 * bluff_m
        if not tex["wet"]:
            cbet_freq = min(0.80, cbet_freq + 0.15)
        if multiway:
            cbet_freq *= 0.45
        if tex["paired"] and not tex["wet"]:
            cbet_freq = min(0.85, cbet_freq + 0.10)

        if random.random() < cbet_freq:
            sz = 0.33 if not tex["wet"] else 0.50
            return _raise(_pot_bet(pot, sz, bts), stack, bts, mr)

    if cat in ("combo_draw", "flush_draw", "oesd"):
        if can_chk:
            sf = 0.48 * bluff_m
            if cat == "combo_draw":
                sf = 0.58 * bluff_m
            if pos == "late":
                sf += 0.10
            if nopp == 1:
                sf += 0.08
            if multiway:
                sf *= 0.45

            if street != "river" and random.random() < sf:
                sz = 0.50 if cat == "combo_draw" else 0.42
                return _raise(_pot_bet(pot, sz, bts), stack, bts, mr)

            if street == "river" and nopp <= 2 and random.random() < 0.18 * bluff_m:
                return _raise(_pot_bet(pot, 0.60, bts), stack, bts, mr)

            return {"action": "check"}

        if eff_eq + call_b > po:
            if cat == "combo_draw" and nopp <= 2 and street != "river" and random.random() < 0.22 * bluff_m:
                rt = int(owed * 2.5 + pot * 0.55) + bts
                return _raise(rt, stack, bts, mr)
            return {"action": "call"}

        implied = min(eff / max(pot + owed, 1), 5) / 5 * 0.07
        if eff_eq + implied + call_b > po:
            return {"action": "call"}

        return {"action": "fold"}

    if cat == "gutshot":
        if can_chk:
            if street != "river" and pos == "late" and nopp == 1 and random.random() < 0.22 * bluff_m:
                return _raise(_pot_bet(pot, 0.40, bts), stack, bts, mr)
            return {"action": "check"}
        if eff_eq + call_b > po:
            return {"action": "call"}
        implied = min(eff / max(pot + owed, 1), 4) / 4 * 0.04
        if eff_eq + implied + call_b > po:
            return {"action": "call"}
        return {"action": "fold"}

    if cat == "weak_pair":
        if can_chk:
            if equity > 0.53 and nopp <= 2 and not tex["wet"]:
                return _raise(_pot_bet(pot, 0.35 * val_m, bts), stack, bts, mr)
            return {"action": "check"}
        if eff_eq + call_b > po:
            return {"action": "call"}
        return {"action": "fold"}

    if cat == "overcards":
        if can_chk:
            if _was_pfr and street in ("flop", "turn") and nopp <= 2:
                freq = 0.40 * bluff_m if street == "flop" else 0.28 * bluff_m
                if random.random() < freq:
                    return _raise(_pot_bet(pot, 0.38, bts), stack, bts, mr)
            return {"action": "check"}
        if eff_eq + call_b > po:
            return {"action": "call"}
        return {"action": "fold"}

    if can_chk:
        probe = 0.0
        if _was_pfr and street == "turn" and nopp <= 2:
            probe = 0.32 * bluff_m
        elif pos == "late" and nopp == 1 and street != "river":
            probe = 0.22 * bluff_m
        if street == "river" and nopp == 1 and pos == "late":
            if vp["confident"] and vp["fold"] > 0.45:
                probe = max(probe, 0.22 * bluff_m)
            else:
                probe = max(probe, 0.12 * bluff_m)

        if random.random() < probe:
            sz = 0.40 if street != "river" else 0.58
            return _raise(_pot_bet(pot, sz, bts), stack, bts, mr)

        return {"action": "check"}

    if equity + call_b > po and owed <= pot * 0.18:
        return {"action": "call"}
    return {"action": "fold"}


def decide(game_state):
    """Called once per action. Must return within 2 seconds."""
    if game_state.get("type") == "warmup":
        return {"ok": True}

    try:
        _update_tracking(game_state)

        global _was_pfr
        if game_state["street"] == "preflop":
            _was_pfr = False
            result = _preflop(game_state)
            return result
        else:
            return _postflop(game_state)

    except Exception:
        try:
            if game_state.get("can_check"):
                return {"action": "check"}
            if game_state.get("amount_owed", 0) == 0:
                return {"action": "check"}
        except Exception:
            pass
        return {"action": "fold"}
