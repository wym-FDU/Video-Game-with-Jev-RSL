"""Run store for RSL: generation registry, model payloads, metrics, JSONL logs.

Layout (all writes atomic: tmp file + ``os.replace``)::

    <root>/<game>/<run_id>/
        registry.json        {game, run_id, champion, generations: [...]}
        config.json          (write_json("config", ...))
        gen_000/model.pt     torch.save(payload) unless a custom save_fn is given
        gen_000/metrics.json
        <name>.jsonl         append_jsonl(name, records)

Reopening an existing ``run_id`` continues from its registry (resume).
All JSON is strict (no NaN/Infinity: non-finite floats are written as null).
``append_jsonl`` tags records with ``store.gen`` (set by the RSL loop) and
repairs a partial last line left by a crash; ``drop_records_after(gen)``
removes records of a generation that crashed before being registered.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

SaveFn = Callable[[Any, Path], None]
LoadFn = Callable[[Path], Any]


def _torch_save(payload: Any, path: Path) -> None:
    import torch
    torch.save(payload, path)


def _torch_load(path: Path) -> Any:
    import torch
    # Our own files; payloads may be arbitrary picklables (not just tensors).
    return torch.load(path, map_location="cpu", weights_only=False)


def _json_default(o: Any) -> Any:
    if hasattr(o, "tolist"):        # numpy / torch arrays and scalars
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _sanitize(o: Any) -> Any:
    """Recursively make ``o`` strict-JSON-able (non-finite floats -> None)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {(k if isinstance(k, str) else str(k)): _sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [_sanitize(v) for v in o]
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    return _sanitize(_json_default(o))


def dumps(obj: Any, **kw: Any) -> str:
    """Strict JSON; fast path first, sanitise only if NaN/Inf (or odd types) occur."""
    try:
        return json.dumps(obj, default=_json_default, allow_nan=False, **kw)
    except ValueError:
        return json.dumps(_sanitize(obj), allow_nan=False, **kw)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_json_atomic(path: Path, obj: Any) -> None:
    _atomic_write_text(Path(path), dumps(obj, indent=2))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


class RunStore:
    def __init__(self, root: Path | str, game: str, run_id: str | None = None,
                 save_fn: SaveFn | None = None, load_fn: LoadFn | None = None):
        self.root, self.game = Path(root), game
        if run_id is None:
            base = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
            run_id, k = base, 1
            while (self.root / game / run_id).exists():
                run_id, k = f"{base}-{k}", k + 1
        self.run_id = run_id
        self.dir = self.root / game / run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.save_fn, self.load_fn = save_fn or _torch_save, load_fn or _torch_load
        self.gen: int | None = None        # generation in progress; tags JSONL records
        reg = self.dir / "registry.json"
        if reg.exists():
            self.registry: dict[str, Any] = json.loads(reg.read_text())
            if self.registry.get("game") != game:
                raise ValueError(f"run {self.dir} belongs to game {self.registry.get('game')!r}")
        else:
            self.registry = {"game": game, "run_id": run_id, "champion": None, "generations": []}
            self._flush()

    # ------------------------------------------------------------ internals
    def _flush(self) -> None:
        write_json_atomic(self.dir / "registry.json", self.registry)

    def gen_dir(self, gen: int) -> Path:
        return self.dir / f"gen_{gen:03d}"

    def _entry(self, gen: int) -> dict | None:
        return next((e for e in self.registry["generations"] if e["gen"] == gen), None)

    # --------------------------------------------------------------- public
    def save_generation(self, gen: int, payload: Any, metrics: dict, parent: int | None,
                        promoted: bool, notes: str = "") -> dict:
        """Write model + metrics, (re)register ``gen``; promoted -> becomes champion."""
        d = self.gen_dir(gen)
        d.mkdir(parents=True, exist_ok=True)
        model = d / "model.pt"
        tmp = d / "model.pt.tmp"
        self.save_fn(payload, tmp)
        os.replace(tmp, model)
        write_json_atomic(d / "metrics.json", metrics)
        entry = {"gen": gen, "parent": parent, "promoted": bool(promoted), "metrics": metrics,
                 "model_path": str(model.relative_to(self.dir)), "model_sha256": sha256_file(model),
                 "created_at": _now(), "notes": notes}
        gens = [e for e in self.registry["generations"] if e["gen"] != gen]
        gens.append(entry)
        gens.sort(key=lambda e: e["gen"])
        self.registry["generations"] = gens
        if promoted:
            self.registry["champion"] = gen
        self._flush()
        return entry

    def load_generation(self, gen: int) -> Any:
        e = self._entry(gen)
        if e is None:
            raise KeyError(f"generation {gen} not in {self.dir}")
        return self.load_fn(self.dir / e["model_path"])

    def champion(self) -> tuple[int, Any] | None:
        g = self.registry["champion"]
        return None if g is None else (g, self.load_generation(g))

    def set_champion(self, gen: int) -> None:
        if self._entry(gen) is None:
            raise KeyError(f"generation {gen} not in {self.dir}")
        self.registry["champion"] = gen
        self._flush()

    def history(self) -> list[dict]:
        return [dict(e) for e in self.registry["generations"]]

    def last_gen(self) -> int | None:
        gens = self.registry["generations"]
        return gens[-1]["gen"] if gens else None

    def write_json(self, name: str, obj: Any) -> Path:
        path = self.dir / (name if name.endswith(".json") else name + ".json")
        write_json_atomic(path, obj)
        return path

    def read_json(self, name: str) -> Any:
        return json.loads((self.dir / (name if name.endswith(".json") else name + ".json")).read_text())

    def _jsonl_path(self, name: str) -> Path:
        return self.dir / (name if name.endswith(".jsonl") else name + ".jsonl")

    @staticmethod
    def _repair_tail(path: Path) -> None:
        """Truncate a partial (newline-less) last line left by a crash mid-append."""
        size = path.stat().st_size
        if size == 0:
            return
        with open(path, "rb+") as f:
            f.seek(size - 1)
            if f.read(1) == b"\n":
                return
            pos, chunk = size, 1 << 16
            while pos > 0:
                start = max(0, pos - chunk)
                f.seek(start)
                j = f.read(pos - start).rfind(b"\n")
                if j >= 0:
                    f.truncate(start + j + 1)
                    return
                pos = start
            f.truncate(0)

    def append_jsonl(self, name: str, records: Iterable[dict]) -> Path:
        """Append records (one JSON object per line); flushed + fsynced once per call.

        Records without a ``gen`` key get ``gen = self.gen`` when a generation is in progress.
        """
        path = self._jsonl_path(name)
        g = self.gen
        if g is not None:
            records = (r if "gen" in r else {"gen": g, **r} for r in records)
        lines = "".join(dumps(r) + "\n" for r in records)
        if path.exists():
            self._repair_tail(path)
        with open(path, "a") as f:
            f.write(lines)
            f.flush()
            os.fsync(f.fileno())
        return path

    def read_jsonl(self, name: str) -> list[dict]:
        """All records; a truncated last line (crash mid-append) is skipped."""
        path = self._jsonl_path(name)
        if not path.exists():
            return []
        lines = [l for l in path.read_text().split("\n") if l.strip()]
        out = [json.loads(l) for l in lines[:-1]]
        if lines:
            try:
                out.append(json.loads(lines[-1]))
            except json.JSONDecodeError:
                pass
        return out

    def drop_records_after(self, gen: int) -> int:
        """Remove JSONL records tagged with ``gen`` > ``gen`` (crashed, unregistered gens)."""
        dropped = 0
        for path in sorted(self.dir.glob("*.jsonl")):
            recs = self.read_jsonl(path.name)
            keep = [r for r in recs if not (isinstance(r.get("gen"), int) and r["gen"] > gen)]
            if len(keep) != len(recs) or path.read_bytes()[-1:] not in (b"", b"\n"):
                dropped += len(recs) - len(keep)
                _atomic_write_text(path, "".join(dumps(r) + "\n" for r in keep))
        return dropped
