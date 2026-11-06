"""Hand-written heuristic engines (re-export: Tetris + Backgammon if present)."""
from .heuristic_tetris import TetrisElTetris  # noqa: F401

try:
    from .heuristic_backgammon import *  # noqa: F401,F403
except ImportError:
    pass
