"""Tetris RSL plugin: Jev plays, System Two relabels (DAgger), self-outcome heads, paired gate.

BENCH ("rising cheese", turn-based)
-----------------------------------
Clean-board turn-based Tetris saturates (El-Tetris ~ the 200-line cap at 500
pieces), so gating and curves use a garbage-pressure variant that measures
how long a policy can keep a stack under control. ``GarbageSession``: the game
starts with ``start_rows`` = 6 rows of garbage (9 filled cells + 1 hole); after
every ``every`` = 3 placed pieces a new garbage row is pushed in from the floor
(the stack moves up; a block pushed out of the 22-row field tops out). The hole
column of consecutive rows repeats with probability 1 - ``messiness`` (0.7 ->
new uniform column with p = 0.7), as in standard multiplayer garbage. Score =
lines cleared (garbage included) within ``max_pieces`` = 300 pieces. The
incoming rate (1 row / 3 pieces = 3.3 cells per piece out of 4) leaves little
slack, so score is essentially survival time and separates policies strongly:
random ~0, El-Tetris ~34, 2-ply ~69, deep search ~117 lines (8 seeds). An
El-Tetris episode costs ~10 ms. Garbage randomness comes from its own RNG
seeded by the episode seed, so the piece sequence AND the garbage are paired.

Generation g (``improve``)
--------------------------
(a) PLAY: champion samples from its own softmax (temperature x ``explore_temp``)
    over ``episodes`` seeded episodes, alternating clean (``play_max_pieces``) and
    BENCH-garbage boards, logging all option features, preview, board state, Jev
    probabilities and confidence.
(b) RELABEL: lowest-confidence ``relabel_q`` fraction + random ``relabel_rand`` of the
    rest (at least ``min_relabel``, at most ``max_relabel`` decisions) get the teacher's
    softmax(scores / ``teacher_temperature``) distribution:
    ``search2`` (TetrisSearch, El-Tetris leaves), ``deep`` (TetrisDeepSearch, bag-aware)
    or ``expert`` (TetrisSearch with the champion's own value head at the leaves).
(c) SELF-OUTCOME labels from the trajectories (k = pieces placed from the decision on,
    incl. itself; censored when the episode was truncated before the label is known):
    danger = topped out with k <= 30; health = critical (top-out, k <= 10), poor
    (top-out, k <= 30), else by lines cleared in the next 30 pieces: ok < 6 <= good < 10
    <= excellent. Value: 20-step TD target gamma = 0.99 of future lines of the chosen
    afterstate, bootstrapped on the champion's value head (0 after a top-out).
(d) TRAIN: warm start from the champion; aggregated DAgger set (all relabelled decisions
    of all generations, capped at ``dagger_cap``) and outcome set (``outcome_cap``),
    saved as ``dagger.npz`` / ``outcome.npz`` in the run dir (rows tagged by gen so a
    resumed run drops a crashed generation); listwise CE to the teacher + BCE danger +
    CE health + Huber value; Adam.

``paired_eval``: greedy candidate - greedy champion BENCH lines on identical seeds.
``benchmark``: BENCH mean/median on held-out seeds, clean turn-based lines, real-time
lines at levels {0, 9, 19} with measured latency, decide latency, agreement with the
2-ply teacher on a fixed held-out labelled set (El-Tetris-sampled states), ECE of
max-probability / confidence vs agreement, Brier/ECE of the danger head on the
model's own BENCH trajectories.

CLI::

    python -m jev_arena.rsl.tetris_rsl --run-id NAME --generations G --episodes N \
        --teacher search2|deep|expert [--quick]
"""
from __future__ import annotations

import argparse
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from ..engines.heuristic_tetris import tetris_action_scores
from ..engines.jev_tetris import PIECE_IDX, VALUE_SCALE, JevTetris, JevTetrisModel, NumpyJev, softmax_np
from ..engines.search_tetris import TetrisSearch
from ..engines.search_tetris_deep import TetrisDeepSearch, bag_remaining
from ..games.tetris import FULL, H, HEALTH_LEVELS, W, TetrisSession, options_from_state, play_episode, \
    tetris_questions
from ..games.tetris_features import N_FEATURES, placement_features, state_features
from ..jev import Timer, normalised_confidence
from .loop import gate_seeds, heldout_seeds, run_rsl, train_seeds
from .store import RunStore

DANGER_HORIZON, HEALTH_CRITICAL = 30, 10
HEALTH_LINES = (6, 10)                        # ok < 6 <= good < 10 <= excellent
HELDOUT_LABEL_BASE = 900_000                  # seeds of the held-out labelled set


# ------------------------------------------------------------------ BENCH

@dataclass(frozen=True)
class GarbageBench:
    start_rows: int = 6
    every: int = 3
    messiness: float = 0.7
    max_pieces: int = 300


BENCH = GarbageBench()


class GarbageSession(TetrisSession):
    """Turn-based (default) Tetris with a seeded rising-garbage schedule (see module doc)."""

    def __init__(self, seed: int, bench: GarbageBench = BENCH, **kw: Any):
        kw.setdefault("realtime", False)
        kw.setdefault("max_pieces", bench.max_pieces)
        super().__init__(seed, **kw)
        self.bench = bench
        self._grng = random.Random(f"garbage-{seed}")
        self._hole = self._grng.randrange(W)
        self.garbage_rows = 0
        self.load_board([self._garbage_row() for _ in range(bench.start_rows)])

    def _garbage_row(self) -> int:
        if self._grng.random() < self.bench.messiness:
            self._hole = self._grng.randrange(W)
        self.garbage_rows += 1
        return FULL & ~(1 << self._hole)

    def step(self, option_id: str | None, latency_ms: float):
        info = super().step(option_id, latency_ms)
        if not self.done and self.bench.every > 0 and self.pieces % self.bench.every == 0:
            if self.rows[H - 1]:
                self.done = self.topped_out = True
            else:
                self.load_board([self._garbage_row()] + self.rows[:H - 1], self.current)
            info.info["topped_out"] = self.topped_out
        return info


def bench_episode(engine: Any, seed: int, bench: GarbageBench = BENCH,
                  questions: Sequence[str] = ("action",)) -> dict:
    """One BENCH episode with any DecisionEngine (turn-based) -> lines, pieces, danger preds."""
    s = GarbageSession(seed, bench)
    danger: list[float] = []
    lat: list[float] = []
    while not s.done:
        state = s.observation()
        qs = tetris_questions(state, questions)
        state["_session"] = s
        with Timer() as t:
            res = engine.decide(state, qs)
        lat.append(t.ms)
        if "danger" in res.answers:
            danger.append(float(res.answers["danger"].noul))
        s.step(res.choice("action"), 0.0)
    return {"seed": seed, "lines": s.lines, "pieces": s.pieces, "topped_out": s.topped_out,
            "danger": danger, "latencies": lat}


# ------------------------------------------------------------- labels / metrics

def outcome_labels(n: int, topped_out: bool, lines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """danger [n] in {0, 1, -1 censored}, health [n] in {0..4, -1} for decisions 0..n-1."""
    k = n - np.arange(n)                       # pieces placed from decision t on (incl.)
    csum = np.concatenate([[0], np.cumsum(lines)])
    t = np.arange(n)
    l30 = csum[np.minimum(t + DANGER_HORIZON, n)] - csum[t]
    known = k > DANGER_HORIZON
    danger = np.where(known, 0, 1 if topped_out else -1).astype(np.int8)
    health = np.where(l30 < HEALTH_LINES[0], 2, np.where(l30 < HEALTH_LINES[1], 3, 4))
    if topped_out:
        health = np.where(k <= HEALTH_CRITICAL, 0, np.where(k <= DANGER_HORIZON, 1, health))
    else:
        health = np.where(known, health, -1)
    return danger, health.astype(np.int8)


def td_targets(lines: np.ndarray, v_after: np.ndarray, topped_out: bool, n_step: int = 20,
               gamma: float = 0.99) -> np.ndarray:
    """n-step TD target of the chosen afterstate t: sum_{k=1..n} g^{k-1} lines[t+k] + g^n V[t+n]."""
    n = len(lines)
    out = np.zeros(n)
    for t in range(n):
        end = min(t + n_step, n - 1)
        g = gamma ** np.arange(end - t)
        out[t] = (g * lines[t + 1:end + 1]).sum()
        if not (topped_out and end == n - 1):       # the top-out afterstate is terminal: V = 0
            out[t] += gamma ** (end - t) * v_after[end]
    return out


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float | None:
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    if conf.size == 0:
        return None
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(conf[b == k].mean() - correct[b == k].mean()) * (b == k).sum()
                     for k in range(bins) if (b == k).any()) / conf.size)


# ------------------------------------------------------------------ teachers

Teacher = Callable[[Sequence[int], str, str, str], np.ndarray]   # rows, current, preview, bag -> scores


def make_teacher(kind: str, champion: NumpyJev | None = None, beam1: int = 8,
                 beam2: int = 6) -> Teacher:
    if kind == "search2":
        eng = TetrisSearch()
        return lambda rows, cur, pv, bag: eng.action_scores(
            options_from_state({"rows": list(rows), "current": cur}), pv)[0]
    if kind == "deep":
        eng = TetrisDeepSearch(beam1, beam2)
        return lambda rows, cur, pv, bag: eng.action_scores(
            options_from_state({"rows": list(rows), "current": cur}), pv,
            {p: 1.0 / len(bag) for p in bag})[0]
    if kind == "expert":
        if champion is None:
            raise ValueError("expert teacher needs the champion network")
        eng = TetrisSearch(value_fn=champion.q_value)
        return lambda rows, cur, pv, bag: eng.action_scores(
            options_from_state({"rows": list(rows), "current": cur}), pv)[0]
    raise ValueError(f"unknown teacher {kind!r} (search2|deep|expert)")


# ------------------------------------------------------------------ config

@dataclass
class TetrisRSLConfig:
    episodes: int = 64
    play_max_pieces: int = 500
    explore_temp: float = 1.0
    teacher: str = "search2"
    teacher_temperature: float = 4.0        # El-Tetris-scale scores: T=1 gives ~one-hot targets
    relabel_q: float = 0.15
    relabel_rand: float = 0.1
    min_relabel: int = 2000
    max_relabel: int = 6000                # cap per generation (the deep teacher is ~8x search2)
    dagger_cap: int = 100_000
    outcome_cap: int = 200_000
    td_n: int = 20
    gamma: float = 0.99
    steps: int = 3000
    batch: int = 256
    lr: float = 1e-3
    w_board: float = 0.5
    w_value: float = 0.5
    gate_pairs: int = 128                  # 64 pairs: ~20% min detectable effect at 80% power
    bench_n: int = 64
    clean_n: int = 4
    clean_max_pieces: int = 500
    rt_levels: tuple[int, ...] = (0, 9, 19)
    rt_n: int = 2
    rt_max_pieces: int = 300
    heldout_episodes: int = 8
    heldout_decisions: int = 1000
    hidden: tuple[int, ...] = (64, 64)

    @classmethod
    def quick(cls, **kw: Any) -> "TetrisRSLConfig":
        base = dict(episodes=24, play_max_pieces=200, min_relabel=1000, steps=1500, gate_pairs=32,
                    bench_n=32, clean_n=2, clean_max_pieces=300, rt_n=1, rt_max_pieces=150,
                    heldout_episodes=4, heldout_decisions=400)
        return cls(**(base | kw))


# ------------------------------------------------------------------ data

@dataclass
class Episode:
    rows: list[tuple[int, ...]] = field(default_factory=list)
    current: list[int] = field(default_factory=list)
    preview: list[int] = field(default_factory=list)
    bag: list[str] = field(default_factory=list)
    feats: list[np.ndarray] = field(default_factory=list)
    chosen: list[int] = field(default_factory=list)
    conf: list[float] = field(default_factory=list)
    lines: list[int] = field(default_factory=list)
    topped_out: bool = False
    garbage: bool = False


def play_logged(net: NumpyJev, seed: int, garbage: bool, rng: np.random.Generator,
                explore_temp: float = 1.0, max_pieces: int = 500,
                bench: GarbageBench = BENCH) -> Episode:
    """Champion samples from softmax(u / (T * explore_temp)); turn-based."""
    s = GarbageSession(seed, bench) if garbage else TetrisSession(seed, realtime=False,
                                                                  max_pieces=max_pieces)
    ep = Episode(garbage=garbage)
    T = net.temperature
    while not s.done:
        opts = s.legal_options()
        feats = placement_features([o.payload for o in opts])
        u = net.utilities(feats, PIECE_IDX[s.preview])
        p = softmax_np(u / T)
        q = p if explore_temp == 1.0 else softmax_np(u / (T * explore_temp))
        i = int(rng.choice(len(q), p=q))
        ep.rows.append(tuple(s.rows))
        ep.current.append(PIECE_IDX[s.current])
        ep.preview.append(PIECE_IDX[s.preview])
        ep.bag.append(bag_remaining(s.history, s.preview))
        ep.feats.append(feats.astype(np.float32))
        ep.chosen.append(i)
        ep.conf.append(float(normalised_confidence(p)))
        ep.lines.append(opts[i].payload.lines)
        s.step(opts[i].id, 0.0)
    ep.topped_out = s.topped_out
    return ep


class Buffer:
    """Column store of equal-length numpy arrays, with ``gen`` tags and a FIFO cap.
    DAgger buffers keep option features flat (``flat_*`` columns) addressed by ``off``/``cnt``."""

    def __init__(self, flat: Sequence[str] = ()):
        self.cols: dict[str, np.ndarray] = {}
        self.flat_names = tuple(flat)

    def __len__(self) -> int:
        return len(self.cols["gen"]) if self.cols else 0

    def add(self, rows: dict[str, np.ndarray], flat: dict[str, np.ndarray] | None = None) -> None:
        if flat:
            base = len(self.cols.get("flat_" + self.flat_names[0], ())) if self.cols else 0
            rows = dict(rows, off=rows["off"] + base)
            flat = {"flat_" + k: v for k, v in flat.items()}
        for k, v in list(rows.items()) + list((flat or {}).items()):
            self.cols[k] = v if k not in self.cols else np.concatenate([self.cols[k], v])

    def keep(self, mask: np.ndarray) -> None:
        """Keep decisions where mask; compacts flat columns."""
        if not self.flat_names:
            self.cols = {k: v[mask] for k, v in self.cols.items()}
            return
        off, cnt = self.cols["off"][mask], self.cols["cnt"][mask]
        idx = np.concatenate([np.arange(o, o + c) for o, c in zip(off, cnt)]) if len(off) else \
            np.zeros(0, np.int64)
        new = {k: v[mask] for k, v in self.cols.items() if not k.startswith("flat_")}
        new.update({k: v[idx] for k, v in self.cols.items() if k.startswith("flat_")})
        new["off"] = np.concatenate([[0], np.cumsum(cnt)[:-1]]).astype(np.int64)
        self.cols = new

    def cap(self, n: int) -> None:
        if len(self) > n:
            m = np.zeros(len(self), bool)
            m[-n:] = True
            self.keep(m)

    def save(self, path: Path) -> None:
        tmp = path.with_name(path.stem + ".tmp.npz")
        np.savez(tmp, **self.cols)
        tmp.replace(path)

    def load(self, path: Path, before_gen: int) -> None:
        with np.load(path) as z:
            self.cols = {k: z[k] for k in z.files}
        if self.cols:
            self.keep(self.cols["gen"] < before_gen)


# ------------------------------------------------------------------ plugin

class TetrisRSLPlugin:
    game = "tetris"

    def __init__(self, cfg: TetrisRSLConfig | None = None, log: Callable[[str], None] = print,
                 cache_dir: Path | str | None = None):
        self.cfg = cfg or TetrisRSLConfig()
        self.log = log
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.dagger = Buffer(flat=("feats", "target"))
        self.outcome = Buffer()
        self._loaded_from: Path | None = None
        self._heldout: dict[str, Any] | None = None

    # -- protocol
    def init_model(self, seed: int) -> JevTetrisModel:
        return JevTetrisModel(hidden=self.cfg.hidden, seed=seed)

    def save_payload(self, model: JevTetrisModel) -> dict:
        return model.to_dict()

    def load_payload(self, payload: Any) -> JevTetrisModel:
        return JevTetrisModel.from_dict(payload)

    # -- data persistence
    def _sync(self, store: RunStore, gen: int) -> None:
        if self._loaded_from == store.dir:
            for b in (self.dagger, self.outcome):
                if len(b):
                    b.keep(b.cols["gen"] < gen)
            return
        self._loaded_from = store.dir
        for b, name in ((self.dagger, "dagger.npz"), (self.outcome, "outcome.npz")):
            if (store.dir / name).exists():
                b.load(store.dir / name, gen)

    def collect(self, net: NumpyJev, gen: int, rng: np.random.Generator) -> tuple[list[Episode], dict]:
        c = self.cfg
        seeds = train_seeds(rng, c.episodes)
        eps = [play_logged(net, sd, garbage=bool(k % 2), rng=rng, explore_temp=c.explore_temp,
                           max_pieces=c.play_max_pieces) for k, sd in enumerate(seeds)]
        clean = [e for e in eps if not e.garbage]
        garb = [e for e in eps if e.garbage]
        stats = {"decisions": sum(len(e.chosen) for e in eps),
                 "play_clean_lines": float(np.mean([sum(e.lines) for e in clean])) if clean else None,
                 "play_garbage_lines": float(np.mean([sum(e.lines) for e in garb])) if garb else None,
                 "play_conf": float(np.mean([x for e in eps for x in e.conf]))}
        return eps, stats

    def relabel(self, eps: list[Episode], teacher: Teacher, gen: int,
                rng: np.random.Generator) -> dict:
        c = self.cfg
        idx = [(k, t) for k, e in enumerate(eps) for t in range(len(e.chosen))]
        conf = np.array([eps[k].conf[t] for k, t in idx])
        n = len(idx)
        cap = c.max_relabel if c.max_relabel > 0 else n
        n_low = min(int(round(c.relabel_q * n)), cap)
        order = np.argsort(conf, kind="stable")
        sel = set(order[:n_low].tolist())
        rest = order[n_low:]
        n_rand = min(max(int(round(c.relabel_rand * n)), min(c.min_relabel, n) - len(sel)), cap - n_low)
        if len(rest) and n_rand > 0:
            sel |= set(rng.choice(rest, size=min(n_rand, len(rest)), replace=False).tolist())
        sel_l = sorted(sel)
        feats, targets, cnt, prev, agree = [], [], [], [], []
        for j in sel_l:
            k, t = idx[j]
            e = eps[k]
            sc = np.asarray(teacher(e.rows[t], "IJLOSTZ"[e.current[t]], "IJLOSTZ"[e.preview[t]],
                                    e.bag[t]), float)
            if len(sc) != len(e.feats[t]):
                raise RuntimeError("teacher options do not match logged options")
            q = softmax_np(sc / c.teacher_temperature)
            feats.append(e.feats[t])
            targets.append(q.astype(np.float32))
            cnt.append(len(q))
            prev.append(e.preview[t])
            agree.append(int(q.argmax()) == e.chosen[t])
        if not sel_l:
            return {"relabelled": 0}
        cnt_a = np.array(cnt, np.int64)
        self.dagger.add({"gen": np.full(len(cnt), gen, np.int16), "preview": np.array(prev, np.int8),
                         "cnt": cnt_a, "off": np.concatenate([[0], np.cumsum(cnt_a)[:-1]]).astype(np.int64)},
                        {"feats": np.concatenate(feats).astype(np.float16),
                         "target": np.concatenate(targets)})
        self.dagger.cap(c.dagger_cap)
        return {"relabelled": len(sel_l), "relabel_conf_mean": float(conf[sel_l].mean()),
                "play_agree_on_relabelled": float(np.mean(agree))}

    def add_outcomes(self, eps: list[Episode], net: NumpyJev, gen: int) -> dict:
        c = self.cfg
        cols: dict[str, list] = {k: [] for k in ("sfeat", "cur", "prev", "danger", "health", "vfeat", "vtarget")}
        for e in eps:
            n = len(e.chosen)
            if n == 0:
                continue
            lines = np.array(e.lines, float)
            d, h = outcome_labels(n, e.topped_out, lines)
            vf = np.stack([e.feats[t][e.chosen[t]] for t in range(n)]).astype(np.float64)
            cols["sfeat"].append(np.stack([state_features(r) for r in e.rows]))
            cols["cur"].append(np.array(e.current, np.int8))
            cols["prev"].append(np.array(e.preview, np.int8))
            cols["danger"].append(d)
            cols["health"].append(h)
            cols["vfeat"].append(vf)
            cols["vtarget"].append(td_targets(lines, net.value(vf), e.topped_out, c.td_n, c.gamma))
        if not cols["cur"]:
            return {}
        arr = {k: np.concatenate(v) for k, v in cols.items()}
        n = len(arr["cur"])
        self.outcome.add({"gen": np.full(n, gen, np.int16), "cur": arr["cur"], "prev": arr["prev"],
                          "danger": arr["danger"], "health": arr["health"],
                          "sfeat": arr["sfeat"].astype(np.float16), "vfeat": arr["vfeat"].astype(np.float16),
                          "vtarget": arr["vtarget"].astype(np.float32)})
        self.outcome.cap(c.outcome_cap)
        return {"danger_rate": float(arr["danger"][arr["danger"] >= 0].mean()) if (arr["danger"] >= 0).any() else None,
                "vtarget_mean": float(arr["vtarget"].mean())}

    # -- training
    def train(self, model: JevTetrisModel, seed: int) -> dict:
        c = self.cfg
        torch.manual_seed(seed)
        dg, oc = self.dagger.cols, self.outcome.cols
        D, N = len(self.dagger), len(self.outcome)
        if D == 0:
            return {"steps": 0}
        K = int(dg["cnt"].max())
        ar = np.arange(K)
        valid_np = ar[None, :] < dg["cnt"][:, None]
        idx = torch.from_numpy(np.where(valid_np, dg["off"][:, None] + ar[None, :], 0))
        valid = torch.from_numpy(valid_np)
        F = torch.from_numpy(dg["flat_feats"].astype(np.float32))
        Q = torch.from_numpy(dg["flat_target"].astype(np.float32))
        pv = torch.from_numpy(dg["preview"].astype(np.int64))
        if N:
            sf = torch.from_numpy(oc["sfeat"].astype(np.float32))
            cur, prv = (torch.from_numpy(oc[k].astype(np.int64)) for k in ("cur", "prev"))
            dang = torch.from_numpy(oc["danger"].astype(np.float32))
            heal = torch.from_numpy(oc["health"].astype(np.int64))
            vf = torch.from_numpy(oc["vfeat"].astype(np.float32))
            vt = torch.from_numpy(oc["vtarget"].astype(np.float32))
        opt = torch.optim.Adam(model.parameters(), lr=c.lr)
        bce, ce = nn.functional.binary_cross_entropy_with_logits, nn.functional.cross_entropy
        hist: list[list[float]] = []
        model.train()
        for step in range(c.steps):
            b = torch.randint(0, D, (c.batch,))
            I, M = idx[b], valid[b]
            logits = model.policy_logits(F[I], pv[b], M)
            q = Q[I] * M
            l_pol = -(q * torch.log_softmax(logits, -1).masked_fill(~M, 0.0)).sum(-1).mean()
            loss = l_pol
            row = [l_pol.item(), (logits.argmax(-1) == q.argmax(-1)).float().mean().item(), 0.0, 0.0, 0.0]
            if N:
                o = torch.randint(0, N, (c.batch,))
                dl, hl = model.board_heads(sf[o], cur[o], prv[o])
                dm, hm = dang[o] >= 0, heal[o] >= 0
                if dm.any():
                    l_d = bce(dl[dm], dang[o][dm])
                    loss = loss + c.w_board * l_d
                    row[2] = l_d.item()
                if hm.any():
                    l_h = ce(hl[hm], heal[o][hm])
                    loss = loss + c.w_board * l_h
                    row[3] = l_h.item()
                l_v = nn.functional.smooth_l1_loss(model.value(vf[o]) / VALUE_SCALE, vt[o] / VALUE_SCALE)
                loss = loss + c.w_value * l_v
                row[4] = l_v.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            hist.append(row)
        model.eval()
        tail = np.array(hist[-max(1, len(hist) // 5):]).mean(0)
        with torch.no_grad():                   # accuracy vs teacher over the whole DAgger set
            hits = []
            for s in range(0, D, 4096):
                I, M = idx[s:s + 4096], valid[s:s + 4096]
                lg = model.policy_logits(F[I], pv[s:s + 4096], M)
                hits.append((lg.argmax(-1) == (Q[I] * M).argmax(-1)).numpy())
            hits_a = np.concatenate(hits)
        newest = dg["gen"] == dg["gen"].max()
        return {"steps": c.steps, "dagger_size": D, "outcome_size": N,
                "loss_policy": float(tail[0]), "acc_batch": float(tail[1]), "loss_danger": float(tail[2]),
                "loss_health": float(tail[3]), "loss_value": float(tail[4]),
                "acc_vs_teacher": float(hits_a.mean()), "acc_vs_teacher_newest": float(hits_a[newest].mean()),
                "temperature": float(model.temperature.detach())}

    def improve(self, champion: JevTetrisModel, gen: int, rng: np.random.Generator,
                store: RunStore) -> tuple[JevTetrisModel, dict]:
        self._sync(store, gen)
        net = NumpyJev(champion)
        with Timer() as t_play:
            eps, stats = self.collect(net, gen, rng)
        with Timer() as t_lab:
            stats |= self.relabel(eps, make_teacher(self.cfg.teacher, net), gen, rng)
            stats |= self.add_outcomes(eps, net, gen)
        cand = JevTetrisModel.from_dict(champion.to_dict())
        with Timer() as t_train:
            stats |= self.train(cand, seed=int(rng.integers(2 ** 31)))
        self.dagger.save(store.dir / "dagger.npz")
        self.outcome.save(store.dir / "outcome.npz")
        stats["time_s"] = {"play": t_play.ms / 1e3, "relabel": t_lab.ms / 1e3, "train": t_train.ms / 1e3}
        self.log(f"[tetris-rsl] gen {gen}: decisions={stats['decisions']} relabelled={stats.get('relabelled')} "
                 f"dagger={stats.get('dagger_size')} loss={stats.get('loss_policy', float('nan')):.3f} "
                 f"acc={stats.get('acc_vs_teacher', float('nan')):.3f} "
                 f"play clean/garb lines={stats['play_clean_lines']}/{stats['play_garbage_lines']}")
        return cand, stats

    # -- evaluation
    def paired_eval(self, candidate: JevTetrisModel, champion: JevTetrisModel, gen: int,
                    seeds: Sequence[int] | None = None) -> list[float]:
        seeds = gate_seeds(max(gen, 0), self.cfg.gate_pairs) if seeds is None else seeds
        a, b = JevTetris(candidate), JevTetris(champion)
        return [float(bench_episode(a, s)["lines"] - bench_episode(b, s)["lines"]) for s in seeds]

    def heldout_set(self) -> dict[str, Any]:
        """Fixed labelled states (El-Tetris softmax(score/2) play, clean + garbage), teacher argmax."""
        if self._heldout is not None:
            return self._heldout
        c = self.cfg
        kind = "deep" if c.teacher == "deep" else "search2"
        path = self.cache_dir / f"heldout_{kind}_{c.heldout_episodes}_{c.heldout_decisions}.npz" \
            if self.cache_dir else None
        if path is not None and path.exists():
            with np.load(path) as z:
                d = {k: z[k] for k in z.files}
        else:
            rng = np.random.default_rng(HELDOUT_LABEL_BASE)
            recs = []
            for i in range(c.heldout_episodes):
                seed = HELDOUT_LABEL_BASE + i
                s = GarbageSession(seed) if i % 2 else TetrisSession(seed, realtime=False, max_pieces=300)
                while not s.done:
                    opts = s.legal_options()
                    p = softmax_np(tetris_action_scores(opts) / 2.0)
                    recs.append((tuple(s.rows), s.current, s.preview, bag_remaining(s.history, s.preview)))
                    s.step(opts[int(rng.choice(len(p), p=p))].id, 0.0)
            pick = rng.choice(len(recs), size=min(c.heldout_decisions, len(recs)), replace=False)
            teacher = make_teacher(kind)
            feats, cnt, pv, best = [], [], [], []
            for j in sorted(pick.tolist()):
                rows, cur, prev, bag = recs[j]
                f = placement_features([o.payload for o in options_from_state({"rows": list(rows), "current": cur})])
                feats.append(f)
                cnt.append(len(f))
                pv.append(PIECE_IDX[prev])
                best.append(int(np.argmax(teacher(rows, cur, prev, bag))))
            d = {"feats": np.concatenate(feats), "cnt": np.array(cnt), "preview": np.array(pv),
                 "best": np.array(best)}
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, **d)
        d["off"] = np.concatenate([[0], np.cumsum(d["cnt"])[:-1]])
        self._heldout = d
        return d

    def agreement(self, net: NumpyJev) -> dict:
        d = self.heldout_set()
        pm, cf, ok = [], [], []
        for o, n, pv, best in zip(d["off"], d["cnt"], d["preview"], d["best"]):
            p = softmax_np(net.utilities(d["feats"][o:o + n], int(pv)) / net.temperature)
            pm.append(p.max())
            cf.append(normalised_confidence(p))
            ok.append(float(int(p.argmax()) == best))
        ok_a = np.array(ok)
        return {"agree": float(ok_a.mean()), "choice_ece": ece(np.array(pm), ok_a),
                "conf_ece": ece(np.array(cf), ok_a), "mean_maxprob": float(np.mean(pm)),
                "heldout_n": int(len(ok))}

    def benchmark(self, model: JevTetrisModel, gen: int) -> dict:
        c = self.cfg
        eng = JevTetris(model)
        res = [bench_episode(eng, s, questions=("action", "danger")) for s in heldout_seeds(c.bench_n)]
        lines = np.array([r["lines"] for r in res], float)
        dp, dy = [], []
        for r in res:
            d, _ = outcome_labels(len(r["danger"]), r["topped_out"], np.zeros(len(r["danger"])))
            m = d >= 0
            dp += np.array(r["danger"])[m].tolist()
            dy += d[m].tolist()
        dp_a, dy_a = np.array(dp), np.array(dy, float)
        out: dict[str, Any] = {"bench_mean": float(lines.mean()), "bench_median": float(np.median(lines)),
                               "bench_pieces": float(np.mean([r["pieces"] for r in res])),
                               "danger_brier": float(((dp_a - dy_a) ** 2).mean()) if dp else None,
                               "danger_ece": ece(dp_a, dy_a), "danger_n": len(dp)}
        out["clean_mean"] = float(np.mean([
            play_episode(eng, s, questions=("action",), realtime=False, max_pieces=c.clean_max_pieces)["lines"]
            for s in heldout_seeds(c.clean_n)]))
        out["clean_frac"] = out["clean_mean"] / (0.4 * c.clean_max_pieces)   # 10 cells/line, 4 per piece
        lat: list[float] = []
        for lv in c.rt_levels:
            rs = [play_episode(eng, s, realtime=True, level=lv, max_pieces=c.rt_max_pieces)
                  for s in heldout_seeds(c.rt_n)]
            out[f"rt_l{lv}"] = float(np.mean([r["lines"] for r in rs]))
            out[f"rt_l{lv}_frac"] = out[f"rt_l{lv}"] / (0.4 * c.rt_max_pieces)   # of the line cap
            lat += [x for r in rs for x in r["latencies"]]
        out["lat_median_ms"] = float(np.median(lat)) if lat else None
        out["lat_mean_ms"] = float(np.mean(lat)) if lat else None
        out |= self.agreement(eng.net)
        out["temperature"] = eng.net.temperature
        return out


# ------------------------------------------------------------------ CLI

def main(argv: Sequence[str] | None = None) -> list[dict]:
    ap = argparse.ArgumentParser(description="Tetris RSL: Jev plays, System Two relabels, paired gate.")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--generations", type=int, default=None)
    ap.add_argument("--episodes", type=int, default=None)
    ap.add_argument("--teacher", choices=("search2", "deep", "expert"), default="search2")
    ap.add_argument("--quick", action="store_true",
                    help="smoke run: 3 gens x 24 episodes, 1500 train steps, 32 gate pairs")
    ap.add_argument("--root", default="runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--relabel-q", type=float, default=None)
    ap.add_argument("--gate-pairs", type=int, default=None)
    ap.add_argument("--max-rounds", type=int, default=2,
                    help="sequential gate: extra rounds of gate_pairs seeds for inconclusive candidates")
    ap.add_argument("--first-margin", type=float, default=2.0,
                    help="gen 1 is promoted if mean > 0 and gate LCB > -margin (lines)")
    ap.add_argument("--teacher-temperature", type=float, default=None)
    ap.add_argument("--max-relabel", type=int, default=None)
    ap.add_argument("--final-check", type=int, default=0, help="champion vs gen 0 on N held-out seeds")
    a = ap.parse_args(argv)
    cfg = TetrisRSLConfig.quick() if a.quick else TetrisRSLConfig()
    cfg.teacher = a.teacher
    for k, v in (("episodes", a.episodes), ("steps", a.steps), ("relabel_q", a.relabel_q),
                 ("gate_pairs", a.gate_pairs), ("teacher_temperature", a.teacher_temperature),
                 ("max_relabel", a.max_relabel)):
        if v is not None:
            setattr(cfg, k, v)
    gens = a.generations if a.generations is not None else (3 if a.quick else 20)
    store = RunStore(a.root, "tetris", a.run_id)
    plugin = TetrisRSLPlugin(cfg, cache_dir=store.dir)
    hist = run_rsl(plugin, gens, store, seed=a.seed, always_promote_first=True,
                   first_margin=a.first_margin, gate_pairs=cfg.gate_pairs, max_rounds=a.max_rounds, config=asdict(cfg))
    print("gen  promoted  bench_mean  clean  agree  lat_ms")
    for e in hist:
        b = e["metrics"]["bench"]
        print(f"{e['gen']:3d}  {'P' if e['promoted'] else '.'}  {b['bench_mean']:8.1f}  {b['clean_mean']:6.1f}"
              f"  {b['agree']:.3f}  {b['lat_median_ms']:.3f}")
    if a.final_check:
        from .loop import final_check
        print("final check:", final_check(plugin, store, a.final_check).get("gate"))
    return hist


if __name__ == "__main__":
    main()
