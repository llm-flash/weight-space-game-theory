"""Kuhn poker utilities on top of OpenSpiel: info states, policy tables, exact payoffs.

A *policy table* is a dict mapping each of the 12 information-state keys to
P(action 1), i.e. the probability of bet (when nobody has bet yet) or call
(when facing a bet). Action 0 is pass (check) or fold.

Keys are human readable: "P0:J:" (player 0 holds J, nothing happened yet),
"P0:Q:pb" (player 0 holds Q, passed, player 1 bet), "P1:K:p", "P1:J:b".
"""
from __future__ import annotations

import functools

import numpy as np
import pyspiel
from open_spiel.python import policy as os_policy
from open_spiel.python.algorithms import best_response as os_br
from open_spiel.python.algorithms import expected_game_score

CARDS = "JQK"
GAME_NAME = "kuhn_poker"

INPUT_NAMES = [
    "is_player0", "is_player1",
    "card_J", "card_Q", "card_K",
    "action1_pass", "action1_bet",
    "action2_pass", "action2_bet",
    "action3_pass", "action3_bet",
]
ACTION_NAMES = ["pass/check/fold", "bet/call"]


@functools.lru_cache(maxsize=None)
def game() -> pyspiel.Game:
    return pyspiel.load_game(GAME_NAME)


def os_to_key(s: str, player: int) -> str:
    return f"P{player}:{CARDS[int(s[0])]}:{s[1:]}"


def key_to_os(key: str) -> tuple[int, str]:
    p, card, hist = key.split(":")
    return int(p[1]), f"{CARDS.index(card)}{hist}"


@functools.lru_cache(maxsize=None)
def _info_states() -> tuple[tuple[str, tuple[float, ...]], ...]:
    found: dict[str, tuple[float, ...]] = {}

    def walk(state):
        if state.is_terminal():
            return
        if state.is_chance_node():
            for a, _ in state.chance_outcomes():
                walk(state.child(a))
            return
        p = state.current_player()
        found[os_to_key(state.information_state_string(), p)] = tuple(state.information_state_tensor())
        for a in state.legal_actions():
            walk(state.child(a))

    walk(game().new_initial_state())
    order = []
    for p in (0, 1):
        hists = ["", "pb"] if p == 0 else ["p", "b"]
        for h in hists:
            for c in CARDS:
                order.append(f"P{p}:{c}:{h}")
    assert set(order) == set(found), (order, found.keys())
    return tuple((k, found[k]) for k in order)


INFO_KEYS: list[str] = [k for k, _ in _info_states()]


def info_tensors() -> np.ndarray:
    """(12, 11) array of OpenSpiel information_state_tensors in INFO_KEYS order."""
    return np.array([t for _, t in _info_states()], dtype=np.float64)


def describe_key(key: str) -> str:
    p, card, hist = key.split(":")
    ctx = {
        "": "first to act, nothing has happened yet",
        "pb": "you passed, opponent then bet",
        "p": "opponent passed",
        "b": "opponent bet",
    }[hist]
    act = "call" if hist in ("pb", "b") else "bet"
    return f"{p} holds {card}, {ctx}; value = P({act})"


# ---------------------------------------------------------------- policies
def clip_table(t: dict[str, float]) -> dict[str, float]:
    return {k: float(min(1.0, max(0.0, t[k]))) for k in INFO_KEYS}


def to_tabular(table: dict[str, float]) -> os_policy.TabularPolicy:
    pol = os_policy.TabularPolicy(game())
    for key, p1 in clip_table(table).items():
        _, s = key_to_os(key)
        pol.policy_for_key(s)[:] = [1.0 - p1, p1]
    return pol


def from_tabular(pol) -> dict[str, float]:
    out = {}
    for key in INFO_KEYS:
        player, s = key_to_os(key)
        probs = pol.policy_for_key(s) if hasattr(pol, "policy_for_key") else None
        if probs is None:
            raise TypeError("expected TabularPolicy")
        out[key] = float(probs[1] / max(1e-12, probs.sum()))
    return out


def nash_table(alpha: float = 1.0 / 3.0) -> dict[str, float]:
    """Analytic Kuhn equilibrium family (alpha in [0, 1/3])."""
    return {
        "P0:J:": alpha, "P0:Q:": 0.0, "P0:K:": 3 * alpha,
        "P0:J:pb": 0.0, "P0:Q:pb": alpha + 1.0 / 3.0, "P0:K:pb": 1.0,
        "P1:J:p": 1.0 / 3.0, "P1:Q:p": 0.0, "P1:K:p": 1.0,
        "P1:J:b": 0.0, "P1:Q:b": 1.0 / 3.0, "P1:K:b": 1.0,
    }


def uniform_table() -> dict[str, float]:
    return {k: 0.5 for k in INFO_KEYS}


# ---------------------------------------------------------------- payoffs
def seat_value(me: dict[str, float], opp: dict[str, float], my_seat: int) -> float:
    """Exact expected payoff to `me` when sitting in `my_seat` against `opp`."""
    pols = [None, None]
    pols[my_seat] = to_tabular(me)
    pols[1 - my_seat] = to_tabular(opp)
    merged = os_policy.TabularPolicy(game())
    for p in (0, 1):
        src = pols[p]
        for s in merged.state_lookup:
            if (len(s) == 1 or s.endswith("pb")) == (p == 0):
                merged.policy_for_key(s)[:] = src.policy_for_key(s)
    vals = expected_game_score.policy_value(game().new_initial_state(), [merged, merged])
    return float(vals[my_seat])


def payoff(me: dict[str, float], opp: dict[str, float]) -> float:
    """Seat-averaged exact expected payoff of `me` against `opp` (zero-sum, Nash value 0)."""
    return 0.5 * (seat_value(me, opp, 0) + seat_value(me, opp, 1))


def best_response(opp: dict[str, float]) -> tuple[dict[str, float], float]:
    """Exact best response to `opp` in both seats; returns (table, seat-averaged value)."""
    tab = to_tabular(opp)
    out: dict[str, float] = {}
    total = 0.0
    for seat in (0, 1):
        br = os_br.BestResponsePolicy(game(), seat, tab)
        total += br.value(game().new_initial_state())
        for key in INFO_KEYS:
            p, s = key_to_os(key)
            if p != seat:
                continue
            try:
                a = br.best_response_action(s)
            except Exception:  # unreachable info state
                a = 0
            out[key] = float(a == 1)
    return out, 0.5 * total


def exploitability(table: dict[str, float]) -> float:
    """How much a best responder wins against `table` per game (seat-averaged)."""
    return best_response(table)[1]


def tv_distance(a: dict[str, float], b: dict[str, float], weights: dict[str, float] | None = None) -> float:
    """Mean total-variation distance over info states (binary actions: |pa - pb|)."""
    ks = INFO_KEYS
    w = np.array([1.0 if weights is None else weights[k] for k in ks])
    d = np.array([abs(a[k] - b[k]) for k in ks])
    return float((w * d).sum() / max(1e-12, w.sum()))


def reach_weights(table: dict[str, float]) -> dict[str, float]:
    """Probability that the owner of `table` reaches each of its own info states,
    with the other seat playing uniformly (chance included). Used to weight TV."""
    u = 0.5
    w = {}
    for c in CARDS:
        w[f"P0:{c}:"] = 1.0
        w[f"P0:{c}:pb"] = (1 - table[f"P0:{c}:"]) * u
        w[f"P1:{c}:p"] = u
        w[f"P1:{c}:b"] = u
    return w


def capture(u_resp: float, u_nash: float, u_br: float, min_gap: float = 1e-3) -> float | None:
    """Normalized exploitation captured G; None when the opponent is not exploitable."""
    gap = u_br - u_nash
    if gap < min_gap:
        return None
    return (u_resp - u_nash) / gap
