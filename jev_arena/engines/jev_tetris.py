"""Tetris System One (Jev): small MLP over afterstates + board-level heads.

Model (``JevTetrisModel``, torch; raw features are normalised inside by fixed
``FEAT_SCALE`` divisors stored in the config):

* utility    u(a) = MLP([features(afterstate a) / scale, onehot(preview)])  (31 + 7 -> 64 -> 64 -> 1)
* Choice     p(a) = softmax(u / T) over the legal options, T = exp(log_t) learned
* board      MLP([state_features(current board) / scale, onehot(current), onehot(preview)])
             (45 -> 64 -> 64) -> ``danger`` logit (Noul: P(top-out within the next 30 pieces))
             and 5 ``health`` logits (Score over ``HEALTH_LEVELS``)
* value      V(afterstate) in lines (MLP over afterstate features only, no preview), an
             auxiliary TD target used by the expert-iteration teacher (``value_fn``).

Payload = plain dict ``{"config": ..., "state_dict": ...}`` (``to_dict`` / ``from_dict``).

``JevTetris`` is the inference engine: weights are exported to numpy at
construction and all options are scored in one batched numpy forward pass
(no torch on the decision path).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..games.tetris import HEALTH_LEVELS, PIECES, options_from_state
from ..games.tetris_features import N_FEATURES, placement_features, state_features
from ..jev import (Choice, ChoiceAnswer, DecisionResult, Noul, NoulAnswer, Question, Score,
                   Timer, normalised_confidence, score_answer)
from .random_engine import neutral_answer

N_PIECES = len(PIECES)
PIECE_IDX = {p: i for i, p in enumerate(PIECES)}
# landing, eroded, row_tr, col_tr, holes, wells | 10 heights | 9 |dh| | max_h, holes, depth, rows_w_holes, bump | lines
FEAT_SCALE: tuple[float, ...] = ((20.0, 16.0, 80.0, 40.0, 40.0, 40.0) + (20.0,) * 10 + (10.0,) * 9
                                 + (20.0, 40.0, 200.0, 20.0, 60.0, 4.0))
VALUE_SCALE = 20.0                        # value head output * VALUE_SCALE = lines
T_MIN, T_MAX = 0.02, 50.0
_ACTS = {"relu": nn.ReLU, "silu": nn.SiLU}


def _mlp(n_in: int, hidden: Sequence[int], act: str, n_out: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for h in hidden:
        layers += [nn.Linear(n_in, h), _ACTS[act]()]
        n_in = h
    layers.append(nn.Linear(n_in, n_out))
    return nn.Sequential(*layers)


class JevTetrisModel(nn.Module):
    def __init__(self, hidden: Sequence[int] = (64, 64), board_hidden: Sequence[int] = (64, 64),
                 value_hidden: Sequence[int] = (64,), act: str = "relu",
                 feat_scale: Sequence[float] = FEAT_SCALE, init_temperature: float = 1.0,
                 seed: int | None = None):
        super().__init__()
        if seed is not None:
            torch.manual_seed(seed)
        self.config = {"hidden": list(hidden), "board_hidden": list(board_hidden),
                       "value_hidden": list(value_hidden), "act": act,
                       "feat_scale": [float(x) for x in feat_scale],
                       "init_temperature": float(init_temperature)}
        self.register_buffer("feat_scale", torch.tensor(self.config["feat_scale"], dtype=torch.float32))
        self.util = _mlp(N_FEATURES + N_PIECES, hidden, act, 1)
        self.board = _mlp(N_FEATURES + 2 * N_PIECES, board_hidden, act, 1 + len(HEALTH_LEVELS))
        self.value_net = _mlp(N_FEATURES, value_hidden, act, 1)
        self.log_t = nn.Parameter(torch.tensor(float(np.log(init_temperature))))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_t.exp().clamp(T_MIN, T_MAX)

    def utilities(self, feats: torch.Tensor, preview: torch.Tensor) -> torch.Tensor:
        """feats [B, K, F] raw, preview [B] long -> utilities [B, K]."""
        x = feats / self.feat_scale
        pv = nn.functional.one_hot(preview, N_PIECES).to(x.dtype)[:, None, :].expand(-1, x.shape[1], -1)
        return self.util(torch.cat([x, pv], -1)).squeeze(-1)

    def policy_logits(self, feats: torch.Tensor, preview: torch.Tensor,
                      mask: torch.Tensor | None = None) -> torch.Tensor:
        z = self.utilities(feats, preview) / self.temperature
        return z if mask is None else z.masked_fill(~mask, float("-inf"))

    def board_heads(self, sfeats: torch.Tensor, current: torch.Tensor,
                    preview: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """-> (danger logit [B], health logits [B, 5])."""
        oh = lambda t: nn.functional.one_hot(t, N_PIECES).to(sfeats.dtype)
        out = self.board(torch.cat([sfeats / self.feat_scale, oh(current), oh(preview)], -1))
        return out[:, 0], out[:, 1:]

    def value(self, feats: torch.Tensor) -> torch.Tensor:
        """Afterstate value in lines, feats [..., F] raw."""
        return self.value_net(feats / self.feat_scale).squeeze(-1) * VALUE_SCALE

    def to_dict(self) -> dict:
        return {"kind": "jev-tetris", "config": dict(self.config),
                "state_dict": {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "JevTetrisModel":
        m = cls(**d["config"])
        m.load_state_dict(d["state_dict"])
        return m


# ---------------------------------------------------------------- numpy inference

def _np_layers(seq: nn.Sequential) -> list[tuple[np.ndarray, np.ndarray]]:
    return [(l.weight.detach().cpu().double().numpy().T.copy(), l.bias.detach().cpu().double().numpy().copy())
            for l in seq if isinstance(l, nn.Linear)]


class NumpyJev:
    """Numpy copy of a ``JevTetrisModel`` (float64), batched over options."""

    def __init__(self, model: JevTetrisModel | Mapping[str, Any]):
        if not isinstance(model, JevTetrisModel):
            model = JevTetrisModel.from_dict(model)
        self.act = model.config["act"]
        inv = 1.0 / np.asarray(model.config["feat_scale"], float)
        self.temperature = float(model.temperature.detach())

        def fold(layers, n_feat_in):
            # fold 1/scale into the first layer's feature rows
            (w, b), rest = layers[0], layers[1:]
            w = w.copy()
            w[:n_feat_in] *= inv[:, None]
            return [(w, b)] + rest

        self.util = fold(_np_layers(model.util), N_FEATURES)
        self.board = fold(_np_layers(model.board), N_FEATURES)
        self.vnet = fold(_np_layers(model.value_net), N_FEATURES)
        w1, b1 = self.util[0]
        self.util_w1f = w1[:N_FEATURES]
        self.util_b1 = b1[None, :] + w1[N_FEATURES:]       # [7, h]: bias + preview row

    def _act(self, x: np.ndarray) -> np.ndarray:
        if self.act == "relu":
            return np.maximum(x, 0.0, out=x)
        return x * 0.5 * (1.0 + np.tanh(0.5 * x))          # overflow-free silu

    def _tail(self, x: np.ndarray, layers) -> np.ndarray:
        for w, b in layers:
            x = self._act(x)
            x = x @ w + b
        return x

    def utilities(self, feats: np.ndarray, preview: int) -> np.ndarray:
        return self._tail(feats @ self.util_w1f + self.util_b1[preview], self.util[1:])[:, 0]

    def board_heads(self, rows: Sequence[int], current: int, preview: int) -> tuple[float, np.ndarray]:
        w1, b1 = self.board[0]
        x = state_features(rows) @ w1[:N_FEATURES] + b1 + w1[N_FEATURES + current] \
            + w1[N_FEATURES + N_PIECES + preview]
        out = self._tail(x[None, :], self.board[1:])[0]
        z = out[1:] - out[1:].max()
        e = np.exp(z)
        return float(0.5 * (1.0 + np.tanh(0.5 * out[0]))), e / e.sum()   # overflow-free sigmoid

    def value(self, feats: np.ndarray) -> np.ndarray:
        w1, b1 = self.vnet[0]
        return self._tail(feats @ w1 + b1, self.vnet[1:])[:, 0] * VALUE_SCALE

    def q_value(self, feats: np.ndarray) -> np.ndarray:
        """lines of the placement + V(afterstate): a ``value_fn`` for TetrisSearch."""
        return feats[:, -1] + self.value(feats)


def softmax_np(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - z.max())
    return e / e.sum()


@dataclass
class JevTetris:
    """System-One engine. ``temperature=None`` uses the model's learned T;
    ``sample=True`` samples the choice from the probabilities (seeded)."""
    model: Any
    temperature: float | None = None
    sample: bool = False
    seed: int = 0
    name: str = "jev-tetris"
    net: NumpyJev = field(init=False, repr=False)
    rng: np.random.Generator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.net = self.model if isinstance(self.model, NumpyJev) else NumpyJev(self.model)
        self.rng = np.random.default_rng(self.seed)

    @property
    def T(self) -> float:
        return self.net.temperature if self.temperature is None else max(self.temperature, 1e-6)

    def action_probs(self, feats: np.ndarray, preview: str) -> np.ndarray:
        return softmax_np(self.net.utilities(feats, PIECE_IDX[preview]) / self.T)

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        with Timer() as t:
            answers, native = {}, {}
            heads = None
            for key, q in questions.items():
                if key == "action" and isinstance(q, Choice):
                    opts = options_from_state(state)
                    if not opts:
                        answers[key] = ChoiceAnswer(None, {}, 0.0)
                    else:
                        p = self.action_probs(placement_features([o.payload for o in opts]),
                                              state["preview"])
                        i = int(self.rng.choice(len(p), p=p)) if self.sample else int(p.argmax())
                        answers[key] = ChoiceAnswer(opts[i].id, dict(zip((o.id for o in opts), p.tolist())),
                                                    float(normalised_confidence(p)))
                    native[key] = True
                elif key in ("danger", "health") and isinstance(q, (Noul, Score)):
                    if heads is None:
                        heads = self.net.board_heads(state["rows"], PIECE_IDX[state["current"]],
                                                     PIECE_IDX[state["preview"]])
                    if isinstance(q, Noul):
                        answers[key] = NoulAnswer(heads[0])
                        native[key] = True
                    elif len(q.levels) == len(HEALTH_LEVELS):
                        answers[key] = score_answer(q.levels, heads[1].tolist())
                        native[key] = True
                    else:
                        answers[key], native[key] = neutral_answer(q, state), False
                else:
                    answers[key], native[key] = neutral_answer(q, state), False
        return DecisionResult(answers, self.name, t.ms, {"native": native})
