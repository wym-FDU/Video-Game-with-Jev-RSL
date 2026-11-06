"""Batched Tetris afterstate features (numpy, row-bitmask lookup tables).

Columns of the feature matrix (see ``feature_names``):

* El-Tetris / Dellacherie (6): landing height, eroded piece cells, row
  transitions (walls count as filled, all 22 rows), column transitions (floor
  counts as filled), holes (empty cells below a filled cell), cumulative wells
  (each well cell contributes its depth from the top of its well segment).
* Bertsekas-style (24): 10 column heights, 9 |height differences|, max height,
  holes, hole depth (sum over holes of filled cells above them), rows with
  holes, bumpiness (sum of |height differences|).
* lines cleared by the placement (1).

``EL_TETRIS_WEIGHTS`` applied to the first 6 columns gives the El-Tetris score.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .base import Option
from .tetris import FULL, H, W, Placement, options_from_state

EL_TETRIS_WEIGHTS = (-4.500158825082766, 3.4181268101392694, -3.2178882868487753,
                     -9.348695305445199, -7.899265427351652, -3.3855972247263626)
EL_W = np.array(EL_TETRIS_WEIGHTS)

feature_names: list[str] = (
    ["landing_height", "eroded_cells", "row_transitions", "col_transitions", "holes",
     "cum_wells"]
    + [f"h{c}" for c in range(W)] + [f"dh{c}" for c in range(W - 1)]
    + ["max_height", "holes_b", "hole_depth", "rows_with_holes", "bumpiness", "lines"])
N_FEATURES = len(feature_names)

_M = np.arange(1 << W)
ROWBITS = ((_M[:, None] >> np.arange(W)) & 1).astype(bool)          # [1024, 10]
POP = ROWBITS.sum(1).astype(np.int64)
_PADDED = np.concatenate([np.ones((1 << W, 1), bool), ROWBITS, np.ones((1 << W, 1), bool)], 1)
ROW_TRANS = (_PADDED[:, 1:] != _PADDED[:, :-1]).sum(1).astype(np.int64)


def board_features(rows: np.ndarray, landing: np.ndarray | None = None,
                   eroded: np.ndarray | None = None,
                   lines: np.ndarray | None = None) -> np.ndarray:
    """rows: int [n, H] bottom-up masks -> float [n, N_FEATURES]."""
    rows = np.asarray(rows, dtype=np.int64)
    n = rows.shape[0]
    out = np.zeros((n, N_FEATURES))
    if landing is not None:
        out[:, 0] = landing
    if eroded is not None:
        out[:, 1] = eroded
    if lines is not None:
        out[:, -1] = lines
    out[:, 2] = ROW_TRANS[rows].sum(1)
    below = np.empty_like(rows)
    below[:, 0] = FULL
    below[:, 1:] = rows[:, :-1]
    out[:, 3] = POP[rows ^ below].sum(1)

    td = rows[:, ::-1]                                    # top-down
    cover = np.bitwise_or.accumulate(td, axis=1)
    holemask = cover & ~td
    holes = POP[holemask].sum(1)
    out[:, 4] = holes
    filled_above = np.cumsum(ROWBITS[td], axis=1, dtype=np.int16)
    hole_depth = (filled_above * ROWBITS[holemask]).sum((1, 2))

    wm = ROWBITS[~td & (((td << 1) | 1) & FULL) & ((td >> 1) | (1 << (W - 1)))]
    c = np.cumsum(wm, axis=1, dtype=np.int16)
    last = np.maximum.accumulate(np.where(wm, 0, c), axis=1)
    out[:, 5] = ((c - last) * wm).sum((1, 2))

    heights = ROWBITS[cover].sum(1)                       # [n, W]
    diffs = np.abs(np.diff(heights, axis=1))
    out[:, 6:6 + W] = heights
    out[:, 6 + W:5 + 2 * W] = diffs
    k = 5 + 2 * W
    out[:, k] = heights.max(1)
    out[:, k + 1] = holes
    out[:, k + 2] = hole_depth
    out[:, k + 3] = (holemask != 0).sum(1)
    out[:, k + 4] = diffs.sum(1)
    return out


def placement_features(placements: Sequence[Placement]) -> np.ndarray:
    if not placements:
        return np.zeros((0, N_FEATURES))
    return board_features(np.array([p.rows for p in placements], dtype=np.int64),
                          np.array([p.landing for p in placements]),
                          np.array([p.eroded for p in placements]),
                          np.array([p.lines for p in placements]))


def features_for_options(session_or_obs, options: Sequence[Option] | None = None) -> np.ndarray:
    """[n_opts, N_FEATURES] for ``options`` (default: the source's legal options)."""
    if options is None:
        options = (options_from_state(session_or_obs) if isinstance(session_or_obs, dict)
                   else session_or_obs.legal_options())
    return placement_features([o.payload if isinstance(o, Option) else o for o in options])


def state_features(rows: Sequence[int]) -> np.ndarray:
    """Features of the current board alone (landing/eroded/lines = 0) -> [N_FEATURES]."""
    return board_features(np.asarray(rows, dtype=np.int64)[None, :H])[0]


def el_tetris_scores(features: np.ndarray) -> np.ndarray:
    return features[:, :6] @ EL_W
