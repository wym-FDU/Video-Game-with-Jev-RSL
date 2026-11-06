"""Tesauro (TD-Gammon) 198-unit encoding of backgammon positions, vectorised.

Layout for a position in the perspective of player X (see backgammon.py):

    [0:96)    X's checkers on X's points 1..24, 4 units each
    [96:192)  O's checkers on O's points 1..24 (O's own numbering), 4 units each
    192, 193  bar X / 2, bar O / 2
    194, 195  off X / 15, off O / 15
    196, 197  X to move, O to move

Per point with n checkers: u1 = n>=1, u2 = n>=2, u3 = n>=3, u4 = (n-3)/2 if n>3.
Because O's half uses O's numbering, encode(flip(p), x_to_move=not t) equals
encode(p, t) with the two halves (and paired scalar units) swapped.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

N_UNITS = 198


def _point_units(n: np.ndarray) -> np.ndarray:
    """[b, 24] counts -> [b, 96] truncated unary units."""
    u = np.stack([n >= 1, n >= 2, n >= 3, np.maximum(n - 3, 0) / 2.0], axis=-1)
    return u.reshape(n.shape[0], 96)


def encode_batch(positions: Sequence[Sequence[int]] | np.ndarray,
                 x_to_move: bool | np.ndarray = True) -> np.ndarray:
    """positions [b, 28] (perspective X) -> float32 [b, 198].

    ``x_to_move``: True for positions where the perspective player is on roll;
    False for afterstates (the opponent rolls next). Scalar or [b] bool array.
    """
    p = np.asarray(positions, dtype=np.int16).reshape(-1, 28)
    b = p.shape[0]
    board = p[:, 1:25]
    out = np.empty((b, N_UNITS), dtype=np.float32)
    out[:, 0:96] = _point_units(np.maximum(board, 0))
    out[:, 96:192] = _point_units(np.maximum(-board, 0)[:, ::-1])
    out[:, 192] = p[:, 0] / 2.0
    out[:, 193] = p[:, 25] / 2.0
    out[:, 194] = p[:, 26] / 15.0
    out[:, 195] = p[:, 27] / 15.0
    t = np.broadcast_to(np.asarray(x_to_move, dtype=bool), (b,))
    out[:, 196] = t
    out[:, 197] = ~t
    return out


def encode(position: Sequence[int], x_to_move: bool = True) -> np.ndarray:
    """Single position -> float32 [198]."""
    return encode_batch([position], x_to_move)[0]
