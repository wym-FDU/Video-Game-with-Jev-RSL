"""Backgammon System One (Jev): TD-Gammon-style outcome network in numpy.

Perspective convention (used everywhere in this module)
-------------------------------------------------------
The network evaluates *afterstates*: a position in the perspective of the
player who just moved (``backgammon.py`` layout), with the opponent to roll,
Tesauro-encoded with ``x_to_move=False``. Output = softmax over the 6
``OUTCOME_LEVELS`` ("lose_bg" .. "win_bg") *from the view of the player who
just moved*. Equity = expected points = p @ (-3, -2, -1, 1, 2, 3). Reversing
the 6-vector gives the same distribution from the opponent's view, so

    value of P for the side on roll = -equity(flip(P))      (``position_value``)

Terminal afterstates (mover has borne off 15) are never fed to the net: their
distribution is the exact one-hot of ``win_points`` (1/2/3).

Network: 198 -> hidden (SiLU default, or sigmoid) -> 6 logits. Training is TD(lambda)
in its forward (lambda-return) view, applied once per game:

    G_T = z (terminal one-hot),  G_t = rev((1 - lam) y_{t+1} + lam G_{t+1})

where y_t are the outputs of the chosen afterstates s_t (alternating players,
hence ``rev``), followed by one cross-entropy gradient step summed over the
game's states. With weights fixed during a game this is exactly the offline
TD(lambda) update with per-weight accumulating eligibility traces (for the CE
loss on logits); doing it batched at game end costs ~2 small matmuls instead
of a 6 x |W| trace update per ply.

Engine ``JevBackgammon``: one batched forward over all afterstates,
Choice = softmax(equity / T); Noul ``win`` = P(win) of the *chosen afterstate*
from the mover's view (i.e. given the current dice and the move made); Score
``outcome`` = the 6-way distribution of the chosen afterstate.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ..games.backgammon import OUTCOME_LEVELS, win_points
from ..jev import (ChoiceAnswer, DecisionResult, NoulAnswer, Timer, normalised_confidence,
                   score_answer)
from .heuristic_backgammon import flip_batch, options_from_state

N_IN, N_OUT = 198, 6
EQUITY = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float32)
ACTIVATIONS = ("sigmoid", "silu")

# Truncated-unary units per signed point count c in [-15, 15] (index c + 15).
_C = np.arange(-15, 16)
_UNITS_M = np.stack([_C >= 1, _C >= 2, _C >= 3, np.maximum(_C - 3, 0) / 2.0], 1).astype(np.float32)
_UNITS_O = _UNITS_M[::-1].copy()          # opponent checkers: count -c


def encode_afterstates(after: np.ndarray) -> np.ndarray:
    """[n, 28] int afterstates -> float32 [n, 198]; == ``encode_batch(after, x_to_move=False)``."""
    a = np.asarray(after).reshape(-1, 28)
    n = a.shape[0]
    board = a[:, 1:25].astype(np.intp) + 15
    out = np.empty((n, N_IN), dtype=np.float32)
    out[:, 0:96] = _UNITS_M[board].reshape(n, 96)
    out[:, 96:192] = _UNITS_O[board[:, ::-1]].reshape(n, 96)
    out[:, 192] = a[:, 0] * 0.5
    out[:, 193] = a[:, 25] * 0.5
    out[:, 194] = a[:, 26] * (1.0 / 15.0)
    out[:, 195] = a[:, 27] * (1.0 / 15.0)
    out[:, 196] = 0.0
    out[:, 197] = 1.0
    return out


def terminal_onehots(after: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mask [n] of winning afterstates, outcome index [n] = 2 + points, -1 if not terminal)."""
    a = np.asarray(after).reshape(-1, 28)
    mask = a[:, 26] >= 15
    idx = np.full(a.shape[0], -1, dtype=np.int64)
    for i in np.flatnonzero(mask):
        idx[i] = 2 + win_points(a[i])
    return mask, idx


@dataclass
class JevBackgammonModel:
    """198 -> hidden -> 6 outcome softmax (afterstate, mover's view); numpy float32."""
    hidden: int = 128
    activation: str = "silu"
    seed: int = 0
    init_scale: float = 0.1
    W1: np.ndarray = field(default=None, repr=False)   # type: ignore[assignment]
    b1: np.ndarray = field(default=None, repr=False)   # type: ignore[assignment]
    W2: np.ndarray = field(default=None, repr=False)   # type: ignore[assignment]
    b2: np.ndarray = field(default=None, repr=False)   # type: ignore[assignment]
    games_trained: int = 0

    def __post_init__(self) -> None:
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {ACTIVATIONS}")
        if self.W1 is None:
            r = np.random.default_rng(self.seed)
            s = self.init_scale
            self.W1 = r.uniform(-s, s, (N_IN, self.hidden)).astype(np.float32)
            self.b1 = np.zeros(self.hidden, np.float32)
            self.W2 = r.uniform(-s, s, (self.hidden, N_OUT)).astype(np.float32)
            self.b2 = np.zeros(N_OUT, np.float32)

    # ------------------------------------------------------------ forward
    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """X [n, 198] -> (pre-activation [n, H], hidden [n, H], probs [n, 6])."""
        a = X @ self.W1 + self.b1
        with np.errstate(over="ignore"):
            s = 1.0 / (1.0 + np.exp(-a))
        h = s if self.activation == "sigmoid" else a * s
        z = h @ self.W2 + self.b2
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return a, h, e / e.sum(1, keepdims=True)

    def outcome_probs(self, afters: Any) -> np.ndarray:
        """[n, 28] afterstates -> [n, 6] outcome distribution (mover's view), exact for wins."""
        arr = np.asarray(afters, dtype=np.int16).reshape(-1, 28)
        p = self.forward(encode_afterstates(arr))[2]
        mask, idx = terminal_onehots(arr)
        if mask.any():
            p[mask] = 0.0
            p[mask, idx[mask]] = 1.0
        return p

    def equity(self, afters: Any) -> np.ndarray:
        """[n] expected points of afterstates for the player who just moved."""
        return self.outcome_probs(afters) @ EQUITY

    def position_value(self, positions: Any) -> np.ndarray:
        """[n, 28] positions with the perspective player ON ROLL -> [n] equity for that player."""
        p = np.asarray(positions, dtype=np.int16).reshape(-1, 28)
        return -self.equity(flip_batch(p))

    # ----------------------------------------------------------- training
    def td_update(self, X: np.ndarray, A: np.ndarray, H: np.ndarray, Y: np.ndarray,
                  z: np.ndarray | None, alpha: float, lam: float) -> float:
        """Offline TD(lambda) step for one game.

        X/A/H/Y: inputs, pre-activations, hidden, outputs of the chosen non-terminal
        afterstates s_0..s_{T-1} (consecutive states belong to alternating players),
        computed with the current weights. ``z``: one-hot outcome of the terminal
        afterstate that follows s_{T-1} (in its mover's frame), or None (game cut
        off: bootstraps on y_{T-1}). Returns mean |delta| (L1 of lambda-return error).
        """
        T = X.shape[0]
        if T == 0:
            return 0.0
        G = td_lambda_targets(Y, z, lam)
        d = (Y - G).astype(np.float32)                      # dCE/dlogits
        gW2 = H.T @ d
        gb2 = d.sum(0)
        dh = d @ self.W2.T
        with np.errstate(over="ignore"):
            s = 1.0 / (1.0 + np.exp(-A))
        dh *= s * (1.0 - s) if self.activation == "sigmoid" else s * (1.0 + A * (1.0 - s))
        gW1 = X.T @ dh
        gb1 = dh.sum(0)
        al = np.float32(alpha)
        self.W2 -= al * gW2
        self.b2 -= al * gb2
        self.W1 -= al * gW1
        self.b1 -= al * gb1
        self.games_trained += 1
        return float(np.abs(d).sum(1).mean())

    # ------------------------------------------------------- persistence
    def to_payload(self) -> dict:
        return {"kind": "jev_bg_numpy", "hidden": self.hidden, "activation": self.activation,
                "seed": self.seed, "init_scale": self.init_scale, "games_trained": self.games_trained,
                "W1": self.W1.copy(), "b1": self.b1.copy(), "W2": self.W2.copy(), "b2": self.b2.copy()}

    @classmethod
    def from_payload(cls, d: Mapping[str, Any]) -> "JevBackgammonModel":
        return cls(hidden=int(d["hidden"]), activation=str(d["activation"]), seed=int(d["seed"]),
                   init_scale=float(d["init_scale"]), games_trained=int(d["games_trained"]),
                   **{k: np.asarray(d[k], dtype=np.float32).copy() for k in ("W1", "b1", "W2", "b2")})

    def copy(self) -> "JevBackgammonModel":
        return JevBackgammonModel.from_payload(self.to_payload())


def td_lambda_targets(Y: np.ndarray, z: np.ndarray | None, lam: float) -> np.ndarray:
    """Lambda-returns G [T, 6] for alternating-perspective outputs Y [T, 6] (see module doc)."""
    T = Y.shape[0]
    G = np.empty((T, N_OUT), dtype=np.float64)
    nxt = z
    if nxt is None:                                      # truncated: last state targets itself
        G[T - 1] = Y[T - 1]
        nxt, start = G[T - 1], T - 2
        nxt_y = Y[T - 1]
    else:
        nxt_y, start = z, T - 1
    for t in range(start, -1, -1):
        g = ((1.0 - lam) * nxt_y + lam * nxt)[::-1]
        G[t] = g
        nxt, nxt_y = g, Y[t]
    return G


def value_fn(model: JevBackgammonModel):
    """``BackgammonSearch`` evaluator: positions [n, 28] (side on roll) -> equity [n]."""
    return model.position_value


def jev_search(model: JevBackgammonModel, name: str = "jev-2ply", **kw: Any):
    """System Two 'Jev-2ply': 2-ply expectimax with the Jev net as leaf evaluator."""
    from .search_backgammon import BackgammonSearch
    return BackgammonSearch(value_fn=value_fn(model), name=name, **kw)


class JevBackgammon:
    """System-One engine: all afterstates scored in one batch (see module docstring)."""

    def __init__(self, model: JevBackgammonModel, temperature: float = 0.05, sample: bool = False,
                 seed: int = 0, name: str = "jev-bg"):
        self.model = model
        self.temperature = temperature
        self.sample = sample
        self.rng = random.Random(seed)
        self.name = name

    def decide(self, state: dict, questions: Mapping[str, Any]) -> DecisionResult:
        with Timer() as t:
            ids, afters = options_from_state(state)
            answers: dict = {}
            eq_c = None
            if ids:
                p = self.model.outcome_probs(afters)
                eq = p @ EQUITY
                x = (eq - eq.max()) / max(self.temperature, 1e-9)
                w = np.exp(x)
                pr = w / w.sum()
                best = int(np.argmax(pr))
                if self.sample and len(ids) > 1:
                    best = self.rng.choices(range(len(ids)), weights=pr.tolist())[0]
                prl = pr.tolist()
                answers["action"] = ChoiceAnswer(ids[best], dict(zip(ids, prl)),
                                                 normalised_confidence(prl))
                pc = p[best].tolist()
                eq_c = float(eq[best])
            else:
                answers["action"] = ChoiceAnswer(None, {}, 0.0)
                pc = [1.0 / N_OUT] * N_OUT
            if "action" not in questions:
                del answers["action"]
            if "win" in questions:
                answers["win"] = NoulAnswer(float(sum(pc[3:])))
            if "outcome" in questions:
                by = dict(zip(OUTCOME_LEVELS, pc))
                lv = list(questions["outcome"].levels)
                answers["outcome"] = score_answer(lv, [by.get(k, 0.0) for k in lv])
        return DecisionResult(answers, self.name, t.ms,
                              {"native": {"action": True, "win": bool(ids), "outcome": bool(ids)},
                               "candidates": len(ids), "equity": eq_c})
