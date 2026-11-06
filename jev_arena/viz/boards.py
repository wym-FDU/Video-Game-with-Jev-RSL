"""Board renderers (Tetris, Backgammon) and frame -> GIF helpers.

- ``render_tetris(obs_or_session, ax, highlight_option=None, probs=None)``:
  stack cells, the highlighted placement (option id or Placement) in teal,
  and an optional inset bar chart of the top-k Choice probabilities.
- ``render_backgammon(obs, ax)``: classic board from player 0's fixed view
  (player 0 = navy, moves 24 -> 1, home bottom-right; player 1 = orange).
- ``tetris_frames`` / ``backgammon_frames`` record an episode;
  ``save_gif(frames, render, name)`` writes figures/<name>.gif (PillowWriter).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle, Polygon, Rectangle

from ..games import backgammon as bg
from ..games import tetris as tt
from .style import FIGURES, GREY, GRID, LIGHT_TEAL, NAVY, ORANGE, TEAL, TEXT, lighten

# ---------------------------------------------------------------- Tetris


def _tetris_obs(src: Any) -> tuple[dict, Any]:
    if isinstance(src, Mapping):
        return dict(src), src.get("_session")
    return src.observation(), src


def placement_cells(piece: str, pl: tt.Placement) -> list[tuple[int, int]]:
    """(column, row) cells (row 0 = floor) of a placement before line clears."""
    return [(pl.bx + cx, pl.by - cy) for cx, cy in tt.ROTATIONS[piece][pl.rot]]


def render_tetris(src: Any, ax: plt.Axes, highlight_option: Any = None,
                  probs: Mapping[str, float] | None = None, top_k: int = 5,
                  title: str | None = None, show_hidden: bool = True) -> plt.Axes | None:
    """Draw a Tetris board from an observation dict or a TetrisSession.

    ``highlight_option``: option id or ``Placement`` of the current piece.
    ``probs``: option id -> probability; top_k drawn as an inset bar chart to the
    right of the board (returned). Chosen / highlighted bar in teal."""
    obs, sess = _tetris_obs(src)
    rows = obs["rows"]
    n_rows = tt.H if show_hidden else tt.VISIBLE
    ax.set_xlim(0, tt.W)
    ax.set_ylim(0, n_rows)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), tt.W, tt.VISIBLE, fc="white", ec=GRID, lw=1.0))
    if show_hidden:
        ax.add_patch(Rectangle((0, tt.VISIBLE), tt.W, tt.H - tt.VISIBLE, fc="#F3F5F8", ec=GRID, lw=0.6))
    for x in range(1, tt.W):
        ax.plot([x, x], [0, n_rows], color=GRID, lw=0.3, zorder=1)
    for y in range(1, n_rows):
        ax.plot([0, tt.W], [y, y], color=GRID, lw=0.3, zorder=1)
    for y in range(n_rows):
        for c in range(tt.W):
            if rows[y] >> c & 1:
                ax.add_patch(Rectangle((c + 0.05, y + 0.05), 0.9, 0.9, fc=lighten(NAVY, 0.25),
                                       ec="none", zorder=2))
    pl = None
    if highlight_option is not None:
        if isinstance(highlight_option, tt.Placement):
            pl = highlight_option
        else:
            opts = sess.legal_options() if sess is not None and not sess.done else tt.options_from_state(obs)
            pl = next((o.payload for o in opts if o.id == highlight_option), None)
    if pl is not None:
        for c, y in placement_cells(obs["current"], pl):
            if 0 <= y < n_rows:
                ax.add_patch(Rectangle((c + 0.05, y + 0.05), 0.9, 0.9, fc=TEAL, ec="white",
                                       lw=0.8, zorder=3))
    head = title if title is not None else (
        f"{obs['current']} next {obs['preview']}   lines {obs['lines']}   level {obs['level']}")
    ax.set_title(head, fontsize=plt.rcParams["axes.labelsize"], color=TEXT, loc="left")
    if not probs:
        return None
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:top_k]
    sel = pl.id if pl is not None else top[0][0]
    pax = ax.inset_axes([1.08, 0.55, 0.75, 0.40])
    ys = list(range(len(top)))[::-1]
    pax.barh(ys, [p for _, p in top], color=[TEAL if k == sel else LIGHT_TEAL for k, _ in top], height=0.7)
    pax.set_yticks(ys, [k for k, _ in top])
    pax.set_xlim(0, 1)
    pax.set_xticks([0, 0.5, 1])
    pax.grid(axis="x", color=GRID, lw=0.5)
    pax.grid(axis="y", visible=False)
    for sp in ("top", "right"):
        pax.spines[sp].set_visible(False)
    for y, (_, p) in zip(ys, top):
        pax.text(min(p, 1) + 0.02, y, f"{p:.2f}", va="center", fontsize=plt.rcParams["xtick.labelsize"] * 0.9,
                 color=TEXT)
    pax.set_title("Jev P(choice)", fontsize=plt.rcParams["xtick.labelsize"], loc="left", color=TEXT)
    pax.tick_params(labelsize=plt.rcParams["xtick.labelsize"] * 0.9)
    return pax


# ------------------------------------------------------------- Backgammon

_BAR_W, _OFF_W, _H = 1.0, 1.2, 11.0
_TRI_H, _R = 4.4, 0.42
P0_COLOR, P1_COLOR = NAVY, ORANGE


def _player0_position(obs: Mapping[str, Any]) -> tuple:
    pos = bg.position_from_observation(obs)
    return pos if obs.get("to_move", 0) == 0 else bg.flip(pos)


def _point_xy(pt: int) -> tuple[float, bool]:
    """Centre x of point ``pt`` (player 0 view) and whether it is on the top row."""
    top = pt >= 13
    col = pt - 13 if top else 12 - pt                 # 0..11, left -> right
    return col + 0.5 + (_BAR_W if col >= 6 else 0.0), top


def render_backgammon(obs: Mapping[str, Any], ax: plt.Axes, title: str | None = None,
                      last_move: str | None = None) -> None:
    """Classic board drawing; perspective fixed to player 0 (frames don't flip)."""
    pos = _player0_position(obs)
    width = 12 + _BAR_W
    ax.set_xlim(-0.1, width + _OFF_W + 0.1)
    ax.set_ylim(-0.6, _H + 0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0, 0), width, _H, fc="#F7F8FA", ec=GREY, lw=1.2))
    ax.add_patch(Rectangle((6, 0), _BAR_W, _H, fc=lighten(GRID, 0.3), ec=GREY, lw=0.8))
    ax.add_patch(Rectangle((width + 0.1, 0), _OFF_W - 0.1, _H, fc="white", ec=GREY, lw=0.8))
    fs = plt.rcParams["xtick.labelsize"] * 0.8
    for pt in range(1, 25):
        x, top = _point_xy(pt)
        base, tip = (_H, _H - _TRI_H) if top else (0.0, _TRI_H)
        fc = LIGHT_TEAL if pt % 2 else lighten(GRID, 0.1)
        ax.add_patch(Polygon([(x - 0.5, base), (x + 0.5, base), (x, tip)], closed=True, fc=fc, ec="none"))
        ax.text(x, _H + 0.3 if top else -0.3, str(pt), ha="center", va="center", fontsize=fs, color=GREY)
        n = pos[pt]
        if n:
            color = P0_COLOR if n > 0 else P1_COLOR
            k = abs(n)
            for i in range(min(k, 5)):
                y = (_H - _R - 0.05 - 2 * _R * i) if top else (_R + 0.05 + 2 * _R * i)
                ax.add_patch(Circle((x, y), _R * 0.95, fc=color, ec="white", lw=0.8, zorder=3))
            if k > 5:
                y = (_H - _R - 0.05 - 8 * _R) if top else (_R + 0.05 + 8 * _R)
                ax.text(x, y, str(k), ha="center", va="center", color="white", fontsize=fs,
                        weight="bold", zorder=4)
    bx = 6 + _BAR_W / 2
    for cnt, color, y0, d in ((pos[bg.BAR], P0_COLOR, _H / 2 + 0.6, 1), (pos[bg.OPP_BAR], P1_COLOR, _H / 2 - 0.6, -1)):
        for i in range(min(cnt, 4)):
            ax.add_patch(Circle((bx, y0 + d * 2 * _R * i), _R * 0.95, fc=color, ec="white", lw=0.8, zorder=3))
        if cnt > 4:
            ax.text(bx, y0 + d * 6 * _R, str(cnt), ha="center", va="center", color="white",
                    fontsize=fs, weight="bold", zorder=4)
    ox = width + 0.1 + (_OFF_W - 0.1) / 2
    for cnt, color, y0, d in ((pos[bg.OFF], P0_COLOR, 0.15, 1), (pos[bg.OPP_OFF], P1_COLOR, _H - 0.15, -1)):
        for i in range(cnt):
            y = y0 + d * 0.3 * i
            ax.add_patch(Rectangle((ox - 0.4, y if d > 0 else y - 0.25), 0.8, 0.25, fc=color, ec="white",
                                   lw=0.5, zorder=3))
    mover = obs.get("to_move", 0)
    dice = obs.get("dice") or []
    dx0 = 9.5 + _BAR_W if mover == 0 else 3.0
    for i, d in enumerate(dice):
        x = dx0 - 0.55 + 1.1 * i
        ax.add_patch(Rectangle((x - 0.4, _H / 2 - 0.4), 0.8, 0.8, fc="white",
                               ec=P0_COLOR if mover == 0 else P1_COLOR, lw=1.4, zorder=3))
        ax.text(x, _H / 2, str(d), ha="center", va="center", fontsize=fs * 1.3, color=TEXT, zorder=4)
    pm, po = bg.pip_counts(pos)
    head = title if title is not None else (
        f"turn {obs.get('turn', 0)}   {'navy' if mover == 0 else 'orange'} to move"
        f"   pips {pm}-{po}" + (f"   last: {last_move}" if last_move else ""))
    ax.set_title(head, fontsize=plt.rcParams["axes.labelsize"], color=TEXT, loc="left")


# ------------------------------------------------------------------ frames

def tetris_frames(engine: Any, seed: int, n_pieces: int = 60, **session_kw: Any) -> list[dict]:
    """Play up to n_pieces; frame = {obs (pre-move), choice, probs, latency_ms, reason}."""
    s = tt.TetrisSession(seed, **session_kw)
    frames = []
    while not s.done and len(frames) < n_pieces:
        obs = s.observation()
        st = dict(obs, _session=s)
        res = engine.decide(st, tt.tetris_questions(obs, ("action",)))
        lat = float(res.meta.get("sim_latency_ms", res.latency_ms)) if res.meta else res.latency_ms
        ans = res.answers["action"]
        hl = next((o.payload for o in s.legal_options() if o.id == ans.choice), None)
        info = s.step(ans.choice, lat)
        frames.append({"obs": obs, "choice": ans.choice, "placement": hl,
                       "probs": dict(ans.probabilities), "latency_ms": lat, "reason": info.info["reason"]})
    return frames


def backgammon_frames(engines: Sequence[Any], seed: int, max_turns: int = 200, **session_kw: Any) -> list[dict]:
    """Play one game; frame = {obs (pre-move), move, latency_ms, reason}; forced moves included."""
    s = bg.BackgammonSession(seed, **session_kw)
    frames = []
    while not s.done and len(frames) < max_turns:
        opts = s.legal_options()
        obs = s.observation()
        if len(opts) == 1:
            mv, lat = opts[0].id, 0.0
        else:
            res = engines[s.to_move].decide(obs, bg.make_questions(opts, False))
            mv = res.choice("action")
            lat = float(res.meta.get("sim_latency_ms", res.latency_ms)) if res.meta else res.latency_ms
        info = s.step(mv, lat)
        frames.append({"obs": obs, "move": info.info["move"], "latency_ms": lat, "reason": info.info["reason"]})
    return frames


def render_tetris_frame(frame: Mapping[str, Any], ax: plt.Axes) -> None:
    render_tetris(frame["obs"], ax, frame.get("placement"), frame.get("probs"))


def render_backgammon_frame(frame: Mapping[str, Any], ax: plt.Axes) -> None:
    render_backgammon(frame["obs"], ax, last_move=frame.get("move"))


def save_gif(frames: Sequence[Any], render: Callable[[Any, plt.Axes], Any], name: str,
             fps: float = 4.0, figsize: tuple[float, float] = (6.0, 6.0), dpi: int = 100,
             path: Path | str | None = None) -> Path:
    """Render each frame with ``render(frame, ax)`` on a cleared figure -> GIF."""
    out = Path(path) if path is not None else FIGURES / f"{name}.gif"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=figsize)

    def draw(i: int) -> list:
        fig.clf()
        ax = fig.add_axes([0.04, 0.04, 0.55, 0.88]) if render is render_tetris_frame else fig.add_subplot(111)
        render(frames[i], ax)
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    return out
