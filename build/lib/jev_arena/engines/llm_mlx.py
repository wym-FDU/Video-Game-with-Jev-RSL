"""Local LLM System-Two engine (mlx-lm, Qwen2.5-Instruct 4-bit) for Tetris and Backgammon.

``MLXLLMEngine.decide`` renders the observation with ``prompts.render`` (rules
digest + board + numbered options), decodes greedily (temperature 0) and parses
the answer:

- ``style="index"``: first integer in the output.
- ``style="json"``: ``json`` object starting at the first ``{``, key ``choice``.

A missing / unparsable / out-of-range answer gives ``choice=None``, uniform
probabilities, confidence 0 and ``meta["parse_ok"]=False`` (never raises).

Option order. Options are shuffled with a per-state seed (crc32 of the engine
seed and the option ids, so reproducible across processes) before numbering,
then the answer is mapped back. Small models have a strong "answer 1" bias and
option 1 is the canonical first move (also the blitz-clock fallback), so
without shuffling E2/E6 would largely measure "play the first option".
``meta["shown_position"]`` is the 1-based number the chosen option had in the
prompt; ``measure`` reports how often it is 1 next to chance. If there are
more than ``max_options`` options, a random (seeded) subset is shown.

Probabilities (index style, n <= 99 shown options). Qwen tokenises digits
individually, so the answer "k" is the token sequence digits(k) then a stop
(any non-digit, normally <|im_end|>). The backend returns the first-step digit
distribution P(d) and, for every first digit d that starts a two-digit option
(10d <= n), the next-step distribution P(. | d) (taken from the greedy step
when d was generated, else one cached single-token probe). Then

    P(k = d)  = P(d) * P(stop | d)     (= P(d) when no option starts with d0..d9)
    P(k = de) = P(d) * P(e | d)

renormalised over the n valid answers (``meta["valid_mass"]`` = mass the model
put on well-formed in-range answers). ``choice`` is the argmax of this
distribution (``meta["greedy_choice"]``/``"greedy_agrees"`` record the decoded
text's answer), so choice == argmax as in ``jev.choice_answer``. Confidence is
computed over the shown options only. If the first token is not a digit (or in
json style) the answer is one-hot. ``meta["prob_source"]`` says which was used.

The static system prompt's KV cache is prefilled once per (model, system text)
and trimmed back after each call (``prompt_cache=True``), so only the
position-dependent user turn is prefilled per decision. Models load once per
process (``_MODELS``); the first ``decide`` on a real backend first calls
``warmup()`` outside the timed region (``auto_warmup``), so no cold-start
outlier enters latency measurements. Single-option questions are answered
without an LLM call. Other heads (danger/health, win/outcome) get neutral
answers, native False.

CLI (measurement, real models; 1.5B ~3-6 min, 7B ~10-15 min for n=150):
    HF_HUB_OFFLINE=1 ../.venv/bin/python -m jev_arena.engines.llm_mlx \
        --model mlx-community/Qwen2.5-1.5B-Instruct-4bit --n 150 --style index [--out results/llm.json]
"""
from __future__ import annotations

import json
import math
import random
import re
import time
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from ..jev import Choice, ChoiceAnswer, DecisionResult, Question, Timer, normalised_confidence
from .prompts import DEFAULT_MAX_OPTIONS, render
from .random_engine import neutral_answer

DEFAULT_MAX_TOKENS = {"index": 6, "json": 48}
QWEN_1_5B = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
QWEN_7B = "mlx-community/Qwen2.5-7B-Instruct-4bit"


@dataclass
class Generation:
    """Output of one generate call (real backend or a test fake)."""
    text: str
    prompt_tokens: int = 0
    generated_tokens: int = 0
    step_texts: list[str] = field(default_factory=list)          # first <= 2 generated tokens
    first_digit_probs: list[float] | None = None                 # P('0'..'9') at the first step
    next_digit_probs: dict[int, list[float]] = field(default_factory=dict)  # d -> P('0'..'9' | d)
    ttft_ms: float | None = None
    cached_tokens: int = 0
    probe_ms: float = 0.0


# (system, user, max_tokens, probe_digits) -> Generation; probe_digits = first digits whose
# next-step distribution is needed (in next_digit_probs)
GenerateFn = Callable[[str, str, int, Sequence[int]], Generation]


# ------------------------------------------------------------------ parsing

_INT = re.compile(r"\d+")


def parse_index(text: str) -> tuple[int | None, str | None]:
    m = _INT.search(text)
    return (int(m.group()), None) if m else (None, "no_integer")


def parse_json(text: str) -> tuple[int | None, str | None]:
    i = text.find("{")
    if i < 0:
        return None, "no_json_object"
    try:
        obj, _ = json.JSONDecoder().raw_decode(text[i:])
    except json.JSONDecodeError:
        return None, "json_decode_error"
    c = obj.get("choice") if isinstance(obj, dict) else None
    if isinstance(c, bool):
        return None, "choice_not_int"
    if isinstance(c, int):
        return c, None
    if isinstance(c, float) and c.is_integer():
        return int(c), None
    if isinstance(c, str) and c.strip().isdigit():
        return int(c.strip()), None
    return None, "choice_missing" if c is None else "choice_not_int"


def probe_digits(n: int) -> list[int]:
    """First digits d whose continuation distribution is needed: those with an option d0..d9."""
    return [d for d in range(1, 10) if 10 * d <= n] if n <= 99 else []


def digit_option_probs(n: int, p1: Sequence[float],
                       nxt: Mapping[int, Sequence[float]]) -> tuple[list[float], float] | None:
    """(P(option k) for k = 1..n renormalised over valid answers, valid mass) or None.

    ``p1`` = first-step P('0'..'9'); ``nxt[d]`` = P('0'..'9' | first digit d), required for
    every d in ``probe_digits(n)``. Non-digit continuation = stop.
    """
    if not 1 <= n <= 99 or any(d not in nxt for d in probe_digits(n)):
        return None
    first = [max(0.0, float(x)) for x in p1]
    out = []
    for k in range(1, n + 1):
        d = k // 10 if k >= 10 else k
        if k < 10:
            q = nxt.get(k) if 10 * k <= n else None
            out.append(first[k] * (max(0.0, 1.0 - sum(q)) if q is not None else 1.0))
        else:
            out.append(first[d] * max(0.0, float(nxt[d][k % 10])))
    z = sum(out)
    return ([x / z for x in out], min(1.0, z)) if z > 0 else None


# ------------------------------------------------------------------ backend

_MODELS: dict[str, tuple[Any, Any]] = {}


def load_model(model_id: str) -> tuple[Any, Any]:
    """(model, tokenizer), loaded once per process."""
    if model_id not in _MODELS:
        from mlx_lm import load
        _MODELS[model_id] = load(model_id)
    return _MODELS[model_id]


class MLXBackend:
    """Greedy decoding with an optional reusable KV cache for the system prefix.

    Own decode loop (not ``generate_step``) so the cache can be trimmed back to
    the end of the prompt for the single-token continuation probes.
    """

    def __init__(self, model_id: str, prompt_cache: bool = True, seed: int = 0):
        import mlx.core as mx
        from mlx_lm.models import cache as mcache
        self.mx, self.mcache = mx, mcache
        mx.random.seed(seed)
        self.model, self.tok = load_model(model_id)
        self.use_cache = prompt_cache
        self.eos = set(self.tok.eos_token_ids)
        ids = [self.tok.encode(str(d), add_special_tokens=False) for d in range(10)]
        self.digit_ids = [i[0] for i in ids] if all(len(i) == 1 for i in ids) else None
        self._digit_arr = mx.array(self.digit_ids) if self.digit_ids else None
        self._prefix: dict[str, tuple[list[int], list[Any]]] = {}

    def _encode(self, system: str, user: str) -> tuple[list[int], list[int]]:
        sys_msg = [{"role": "system", "content": system}]
        pre = self.tok.apply_chat_template(sys_msg, tokenize=False, add_generation_prompt=False)
        full = self.tok.apply_chat_template(sys_msg + [{"role": "user", "content": user}],
                                            tokenize=False, add_generation_prompt=True)
        assert full.startswith(pre), "chat template prefix mismatch"
        if system not in self._prefix:
            self._prefix[system] = (self.tok.encode(pre, add_special_tokens=False), [])
        return self._prefix[system][0], self.tok.encode(full[len(pre):], add_special_tokens=False)

    def _cache_for(self, system: str) -> tuple[list[Any], int]:
        pre_ids, cache = self._prefix[system]
        if not cache:
            cache = self.mcache.make_prompt_cache(self.model)
            self.model(self.mx.array(pre_ids)[None], cache=cache)
            self.mx.eval([c.state for c in cache])
            self._prefix[system] = (pre_ids, cache)
        self._trim(cache, len(pre_ids))
        return cache, len(pre_ids)

    def _trim(self, cache: list[Any], length: int) -> None:
        extra = cache[0].offset - length
        if extra > 0:
            self.mcache.trim_prompt_cache(cache, extra)

    def _logprobs(self, tokens: list[int], cache: list[Any]) -> Any:
        """Next-token log-probs after ``tokens``. For Qwen2-style models only the last hidden
        state goes through the LM head (prefill of ~700 tokens x 152k vocab otherwise dominates)."""
        x, m = self.mx.array(tokens)[None], self.model
        inner, args = getattr(m, "model", None), getattr(m, "args", None)
        if inner is not None and args is not None:
            h = inner(x, cache)[:, -1:]
            logits = inner.embed_tokens.as_linear(h) if getattr(args, "tie_word_embeddings", False) \
                else m.lm_head(h)
        else:
            logits = m(x, cache=cache)
        logits = logits[0, -1].astype(self.mx.float32)
        return logits - self.mx.logsumexp(logits)

    def _digits(self, lp: Any) -> list[float] | None:
        return self.mx.exp(lp[self._digit_arr]).tolist() if self._digit_arr is not None else None

    def __call__(self, system: str, user: str, max_tokens: int,
                 probe_digits: Sequence[int] = ()) -> Generation:
        mx = self.mx
        t0 = time.perf_counter()
        pre_ids, suf_ids = self._encode(system, user)
        if self.use_cache:
            cache, cached = self._cache_for(system)
            prompt = suf_ids
        else:
            cache, cached, prompt = self.mcache.make_prompt_cache(self.model), 0, pre_ids + suf_ids
        end = cached + len(prompt)              # cache offset at the end of the prompt
        lp = self._logprobs(prompt, cache)
        first = self._digits(lp)
        out: list[int] = []
        step_texts: list[str] = []
        nxt: dict[int, list[float]] = {}
        ttft = None
        seen_digit = seen_brace = False
        for step in range(max_tokens):
            tok = int(mx.argmax(lp).item())
            if ttft is None:
                ttft = (time.perf_counter() - t0) * 1000.0
            # P(. | first digit) is the distribution of this (second) step, even if it ends in EOS
            if step == 1 and len(step_texts) == 1 and step_texts[0].isdigit() and len(step_texts[0]) == 1:
                d = self._digits(lp)
                if d is not None:
                    nxt[int(step_texts[0])] = d
            if tok in self.eos:
                break
            out.append(tok)
            piece = self.tok.decode([tok])
            if len(step_texts) < 2:
                step_texts.append(piece)
            # stop once the answer is complete: a JSON object closed, or a number ended
            if "{" in piece:
                seen_brace = True
            if seen_brace:
                if "}" in piece:
                    break
            elif piece.strip().isdigit():
                seen_digit = True
            elif seen_digit:
                break
            if step + 1 < max_tokens:
                lp = self._logprobs([tok], cache)
        t1 = time.perf_counter()
        if self.digit_ids is not None:
            for d in probe_digits:
                if d not in nxt:
                    self._trim(cache, end)
                    nxt[d] = self._digits(self._logprobs([self.digit_ids[d]], cache))
        probe_ms = (time.perf_counter() - t1) * 1000.0
        return Generation(self.tok.decode(out), len(pre_ids) + len(suf_ids), len(out), step_texts,
                          first, nxt, ttft, cached, probe_ms)


# ------------------------------------------------------------------ engine

@dataclass
class MLXLLMEngine:
    model_id: str
    style: str = "index"
    max_tokens: int | None = None
    max_options: int = DEFAULT_MAX_OPTIONS
    name: str | None = None
    seed: int = 0
    prompt_cache: bool = True
    shuffle: bool = True                        # per-state seeded option order (position-bias control)
    auto_warmup: bool = True                    # warm the real backend before the first timed decide
    generate_fn: GenerateFn | None = None       # inject a fake for tests (no model load, no warmup)

    def __post_init__(self) -> None:
        if self.style not in DEFAULT_MAX_TOKENS:
            raise ValueError(f"style must be one of {tuple(DEFAULT_MAX_TOKENS)}")
        if self.max_tokens is None:
            self.max_tokens = DEFAULT_MAX_TOKENS[self.style]
        if self.name is None:
            short = self.model_id.split("/")[-1].replace("-Instruct-4bit", "").lower()
            self.name = f"llm-{short}" + ("" if self.style == "index" else f"-{self.style}")
        self._gen = self.generate_fn
        self._warm = self.generate_fn is not None or not self.auto_warmup

    @property
    def backend(self) -> GenerateFn:
        if self._gen is None:
            self._gen = MLXBackend(self.model_id, self.prompt_cache, self.seed)
        return self._gen

    def warmup(self) -> None:
        """Load the model, prefill both games' system prompts, run one decode each."""
        from ..games.backgammon import BackgammonSession, make_questions
        from ..games.tetris import TetrisSession, tetris_questions
        self._warm = True
        t = TetrisSession(0).observation()
        b = BackgammonSession(0)
        self.decide(t, tetris_questions(t, ("action",)))
        self.decide(b.observation(), make_questions(b.legal_options(), heads=False))

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        if not self._warm:
            self.warmup()                       # outside the Timer: no cold-start latency outlier
        with Timer() as t:
            answers: dict = {}
            native: dict[str, bool] = {}
            meta: dict[str, Any] = {"model_id": self.model_id, "style": self.style}
            for key, q in questions.items():
                if key == "action" and isinstance(q, Choice):
                    answers[key] = self._action(state, q, meta)
                    native[key] = True
                else:
                    answers[key], native[key] = neutral_answer(q, state), False
            meta["native"] = native
        return DecisionResult(answers, self.name, t.ms, meta)

    def _order(self, opts: list[dict]) -> list[dict]:
        if not self.shuffle:
            return opts
        key = f"{self.seed}|" + "|".join(o["id"] for o in opts)
        out = list(opts)
        random.Random(zlib.crc32(key.encode())).shuffle(out)
        return out

    def _action(self, state: dict, q: Choice, meta: dict) -> ChoiceAnswer:
        # the question's options are authoritative (prompt, probabilities and choice use only them)
        opts = ([{"id": i, "label": lab} for i, lab in q.options.items()] if q.options
                else [{"id": o["id"], "label": o["label"]} for o in state.get("options", [])])
        ids = [o["id"] for o in opts]
        meta.update(prompt_tokens=0, generated_tokens=0, raw="", parse_ok=True, parse_error=None,
                    truncated_options=0, n_options=len(ids), n_shown=len(ids), ttft_ms=None,
                    llm_called=False, prob_source="forced", shown_position=1 if ids else None)
        if len(ids) <= 1:
            return ChoiceAnswer(ids[0] if ids else None, {i: 1.0 for i in ids}, 1.0 if ids else 0.0)
        prompt = render({**state, "options": self._order(opts)}, self.style, self.max_options)
        n = len(prompt.option_ids)
        probes = probe_digits(n) if self.style == "index" else []
        g = self.backend(prompt.system, prompt.user, self.max_tokens, probes)
        k, err = (parse_index if self.style == "index" else parse_json)(g.text)
        if k is not None and not 1 <= k <= n:
            k, err = None, "out_of_range"
        meta.update(prompt_tokens=g.prompt_tokens, cached_prompt_tokens=g.cached_tokens,
                    generated_tokens=g.generated_tokens, raw=g.text, parse_ok=k is not None,
                    parse_error=err, truncated_options=prompt.truncated, n_shown=n, ttft_ms=g.ttft_ms,
                    probe_ms=g.probe_ms, llm_called=True, shown_position=k)
        if k is None:
            meta["prob_source"] = "uniform"
            return ChoiceAnswer(None, {i: 1.0 / len(ids) for i in ids}, 0.0)
        greedy = prompt.option_ids[k - 1]
        res = None
        if self.style == "index" and g.first_digit_probs and g.step_texts and g.step_texts[0].strip().isdigit():
            res = digit_option_probs(n, g.first_digit_probs, g.next_digit_probs)
        dist = dict.fromkeys(ids, 0.0)
        if res is None:
            meta["prob_source"] = "one_hot"
            dist[greedy] = 1.0
            return ChoiceAnswer(greedy, dist, 1.0)
        probs, valid = res
        best = max(range(n), key=probs.__getitem__)          # ties -> lowest shown number
        cid = prompt.option_ids[best]
        meta.update(prob_source="digit_logits", valid_mass=valid, greedy_choice=greedy,
                    greedy_agrees=cid == greedy, shown_position=best + 1)
        for oid, p in zip(prompt.option_ids, probs):
            dist[oid] = p
        return ChoiceAnswer(cid, dist, normalised_confidence(probs))


# ------------------------------------------------------------------ measurement CLI

def sample_states(game: str, n: int, seed: int = 0) -> list[tuple[dict, dict, str]]:
    """n diverse (state, questions, reference choice) triples from reference-engine play.

    Tetris: El-Tetris turn-based episode, every 7th piece. Backgammon:
    BackgammonHeuristic self-play, non-forced turns, every 3rd decision.
    """
    out: list[tuple[dict, dict, str]] = []
    if game == "tetris":
        from ..games.tetris import TetrisSession, tetris_questions
        from .heuristic_tetris import TetrisElTetris
        ref, s, i = TetrisElTetris(), None, 0
        while len(out) < n:
            if s is None or s.done:
                s = TetrisSession(seed + i, realtime=False, max_pieces=400)
                i += 1
            st = s.observation()
            qs = tetris_questions(st, ("action",))
            c = ref.decide(st, qs).choice()
            if s.pieces % 7 == 3:
                out.append((st, qs, c))
            s.step(c, 0.0)
        return out
    from ..games.backgammon import BackgammonSession, make_questions
    from .heuristic_backgammon import BackgammonHeuristic
    ref, s, i, k = BackgammonHeuristic(), None, 0, 0
    while len(out) < n:
        if s is None or s.done:
            s = BackgammonSession(seed + i, move_time_ms=None)
            i += 1
        opts = s.legal_options()
        st = s.observation()
        qs = make_questions(opts, heads=False)
        c = ref.decide(st, qs).choice() if len(opts) > 1 else opts[0].id
        if len(opts) > 1:
            k += 1
            if k % 3 == 0:
                out.append((st, qs, c))
        s.step(c, 0.0)
    return out


def _pct(xs: Sequence[float], q: float) -> float:
    ys = sorted(xs)
    return ys[min(len(ys) - 1, max(0, math.ceil(q * len(ys)) - 1))] if ys else float("nan")


def measure(engine: MLXLLMEngine, game: str, n: int = 150, seed: int = 0) -> dict:
    """Latency / parse rate / agreement with the reference engine over n sampled states.

    n=150 separates ~0.15 from ~0.30 agreement (80 % power); use >= 100 for p90/p99.
    ``first_position_rate`` = fraction of answers that were the first listed
    option, next to its chance level ``mean(1/n_shown)``.
    """
    lat, ok, agree, chance, trunc, gtok, ptok, first, first_chance, agree_greedy = \
        [], 0, 0, 0.0, 0, [], [], 0, 0.0, 0
    for st, qs, ref in sample_states(game, n, seed):
        res = engine.decide(st, qs)
        m = res.meta
        lat.append(res.latency_ms)
        ok += m["parse_ok"]
        agree += res.choice() == ref
        chance += 1.0 / len(qs["action"].options)
        trunc += m["truncated_options"] > 0
        first += m["shown_position"] == 1
        first_chance += 1.0 / max(1, m["n_shown"])
        agree_greedy += m.get("greedy_agrees", True)
        gtok.append(m["generated_tokens"])
        ptok.append(m["prompt_tokens"])
    a = agree / n
    return {"game": game, "engine": engine.name, "model_id": engine.model_id, "style": engine.style,
            "n": n, "seed": seed, "prompt_cache": engine.prompt_cache, "shuffle": engine.shuffle,
            "median_ms": _pct(lat, 0.5), "p90_ms": _pct(lat, 0.9), "p99_ms": _pct(lat, 0.99),
            "mean_ms": sum(lat) / n, "parse_rate": ok / n,
            "agree_with_reference": a, "agree_ci95": 1.96 * math.sqrt(a * (1 - a) / n),
            "chance_agreement": chance / n, "first_position_rate": first / n,
            "first_position_chance": first_chance / n, "greedy_agree_rate": agree_greedy / n,
            "truncated_frac": trunc / n, "mean_prompt_tokens": sum(ptok) / n,
            "mean_generated_tokens": sum(gtok) / n, "latencies_ms": lat}


def main(argv: Sequence[str] | None = None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Measure MLX LLM engine latency / parse rate / agreement")
    ap.add_argument("--model", default=QWEN_1_5B)
    ap.add_argument("--style", choices=tuple(DEFAULT_MAX_TOKENS), default="index")
    ap.add_argument("--games", default="tetris,backgammon")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-prompt-cache", action="store_true")
    ap.add_argument("--no-shuffle", action="store_true", help="canonical option order (position-bias baseline)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    eng = MLXLLMEngine(a.model, style=a.style, seed=a.seed, prompt_cache=not a.no_prompt_cache,
                       shuffle=not a.no_shuffle)
    eng.warmup()
    rows = []
    for game in a.games.split(","):
        r = measure(eng, game, a.n, a.seed)
        rows.append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "latencies_ms"}))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
