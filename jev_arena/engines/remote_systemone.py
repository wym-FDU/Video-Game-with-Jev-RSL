"""HTTP adapter for a TypeSafe/StartLux-style System-One endpoint (stdlib only).

Request (POST JSON to ``url``, default ``$SYSTEMONE_URL``)::

    {"model": ..., "state": "<json of state without '_' keys>",
     "questions": {key: {"type": "choice", "instructions": ..., "criteria": {id: label}}
                       | {"type": "score", "instructions": ..., "levels": [...]}
                       | {"type": "noul", "statement": ...}},
     "think_mode": "never"}

Response: ``{"answers": {key: {choice, probabilities, confidence} | {score,
probabilities, confidence} | {noul}}}``. Every answer is validated strictly
(probabilities in [0, 1] summing to 1 +- ``PROB_TOL``, keys within the option
ids / levels, choice among the option ids, confidence in [0, 1]); an invalid or
missing answer becomes ``choice=None`` (Choice) or a neutral answer (Score /
Noul) and is reported in ``meta["errors"]``. Network / HTTP / JSON errors
(including malformed status lines, truncated bodies, absurdly nested JSON and
non-finite / overflowing numbers) are caught the same way: ``decide`` never
raises into the game loop (``Exception`` subclasses; KeyboardInterrupt passes).

Requests bypass the environment / system HTTP proxy by default
(``use_proxy=False``): a proxy hop would distort the measured latency and see
the Bearer key in plain text on http:// URLs.

The API key (``api_key_file`` or ``$SYSTEMONE_API_KEY_FILE``) is read once and
sent only as ``Authorization: Bearer``; it never appears in meta, repr or logs.
"""
from __future__ import annotations

import json
import math
import os
import ssl
import urllib.error
import urllib.request
from typing import Any, Callable, Mapping

from ..jev import (Answer, Choice, ChoiceAnswer, DecisionResult, Noul, NoulAnswer, Question,
                   Score, ScoreAnswer, Timer, normalised_confidence)
from .random_engine import neutral_answer

def _ssl_context() -> ssl.SSLContext | None:
    """Return a verifying SSL context using certifi or macOS system CA bundle if available."""
    cafile = None
    try:
        import certifi
        cafile = certifi.where()
    except ImportError:
        for cand in ("/etc/ssl/cert.pem", "/opt/homebrew/etc/openssl@3/cert.pem"):
            if os.path.exists(cand):
                cafile = cand
                break
    return ssl.create_default_context(cafile=cafile) if cafile else None


class AnswerError(ValueError):
    pass


def question_payload(q: Question) -> dict:
    if isinstance(q, Choice):
        return {"type": "choice", "instructions": q.instructions, "criteria": dict(q.options)}
    if isinstance(q, Score):
        return {"type": "score", "instructions": q.instructions, "levels": list(q.levels)}
    if isinstance(q, Noul):
        return {"type": "noul", "statement": q.statement}
    raise TypeError(f"unknown question type {type(q).__name__}")


def public_state(state: Mapping) -> dict:
    """Drop private keys (``_session`` etc.): they are process-local handles."""
    return {k: v for k, v in state.items() if not str(k).startswith("_")}


def _number(x: Any, what: str) -> float:
    """Finite float from a JSON number; huge ints (OverflowError), NaN, inf, bools -> AnswerError."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise AnswerError(f"{what} must be a number, got {type(x).__name__}")
    try:
        f = float(x)
    except (OverflowError, ValueError):
        raise AnswerError(f"{what} is not a representable number") from None
    if not math.isfinite(f):
        raise AnswerError(f"{what} must be finite, got {f!r}")
    return f


def _prob(x: Any, what: str) -> float:
    f = _number(x, what)
    if not 0.0 <= f <= 1.0:
        raise AnswerError(f"{what} must be in [0, 1], got {f!r}")
    return f


def _distribution(raw: Any, keys: list[str]) -> dict[str, float]:
    if not isinstance(raw, dict):
        raise AnswerError("probabilities must be an object")
    extra = set(raw) - set(keys)
    if extra:
        raise AnswerError(f"probabilities for unknown keys {sorted(extra)[:5]}")
    dist = {k: _prob(raw.get(k, 0.0), f"probabilities[{k}]") for k in keys}
    if abs(sum(dist.values()) - 1.0) > PROB_TOL:
        raise AnswerError(f"probabilities sum to {sum(dist.values()):.4f}, not 1")
    return dist


def _confidence(a: dict, dist: dict[str, float]) -> float:
    return _prob(a["confidence"], "confidence") if "confidence" in a else normalised_confidence(list(dist.values()))


def parse_answer(q: Question, a: Any) -> Answer:
    """Validate one remote answer against its question; raises AnswerError."""
    if not isinstance(a, dict):
        raise AnswerError("answer must be an object")
    if isinstance(q, Choice):
        ids = list(q.options)
        c = a.get("choice")
        if not isinstance(c, str) or c not in q.options:
            raise AnswerError(f"choice {c!r} is not an option id")
        dist = _distribution(a.get("probabilities"), ids)
        return ChoiceAnswer(c, dist, _confidence(a, dist))
    if isinstance(q, Score):
        levels = list(q.levels)
        raw_probs = a.get("probabilities")
        if (isinstance(raw_probs, dict) and raw_probs
                and set(raw_probs) == {str(i) for i in range(len(levels))}):
            raw_probs = {levels[i]: raw_probs[str(i)] for i in range(len(levels))}
        dist = _distribution(raw_probs, levels)
        s = a.get("score")
        if isinstance(s, str) and s in levels:
            s = levels.index(s)
        s = _number(s, "score")
        if not 0 <= s <= len(levels) - 1:
            raise AnswerError(f"score {s!r} outside [0, {len(levels) - 1}]")
        return ScoreAnswer(s, dist, _confidence(a, dist))
    if isinstance(q, Noul):
        return NoulAnswer(_prob(a.get("noul"), "noul"))
    raise AnswerError(f"unknown question type {type(q).__name__}")


def _invalid(q: Question, state: Mapping) -> Answer:
    ans = neutral_answer(q, state)
    if isinstance(ans, ChoiceAnswer):
        ans.choice, ans.confidence = None, 0.0
    return ans


PROB_TOL = 1e-3


class RemoteSystemOne:
    def __init__(self, url: str | None = None, api_key_file: str | None = None,
                 model: str | None = None, timeout_s: float = 10.0, name: str = "remote-systemone",
                 use_proxy: bool = False,
                 state_formatter: Callable[[Mapping], str] | None = None,
                 noul_field: str = "statement",
                 score_criteria: bool = False):
        self.url = url or os.environ.get("SYSTEMONE_URL")
        if not self.url:
            raise ValueError("RemoteSystemOne needs url= or $SYSTEMONE_URL")
        key_file = api_key_file or os.environ.get("SYSTEMONE_API_KEY_FILE")
        self._api_key: str | None = None
        if key_file:
            with open(os.path.expanduser(key_file)) as f:
                self._api_key = f.read().strip() or None
        self.model, self.timeout_s, self.name = model, timeout_s, name
        self.state_formatter = state_formatter
        self.noul_field = noul_field
        self.score_criteria = score_criteria
        # default opener honours $http_proxy / system proxies; ProxyHandler({}) disables them
        handlers: list[Any] = []
        if not use_proxy:
            handlers.append(urllib.request.ProxyHandler({}))
        ctx = _ssl_context()
        if ctx is not None:
            handlers.append(urllib.request.HTTPSHandler(context=ctx))
        self._opener = urllib.request.build_opener(*handlers)

    def __repr__(self) -> str:
        return (f"RemoteSystemOne(url={self.url!r}, model={self.model!r}, "
                f"auth={'yes' if self._api_key else 'no'}, timeout_s={self.timeout_s})")

    def payload(self, state: Mapping, questions: Mapping[str, Question]) -> dict:
        state_str = (self.state_formatter(state) if self.state_formatter is not None
                     else json.dumps(public_state(state), separators=(",", ":"), default=str))
        q_map = {}
        for k, q in questions.items():
            qp = question_payload(q)
            if isinstance(q, Noul) and self.noul_field != "statement":
                qp = {"type": "noul", self.noul_field: q.statement}
            elif isinstance(q, Score) and self.score_criteria:
                qp = {"type": "score", "instructions": q.instructions, "criteria": list(q.levels)}
            q_map[k] = qp
        p: dict[str, Any] = {"state": state_str,
                             "questions": q_map,
                             "think_mode": "never"}
        if self.model is not None:
            p = {"model": self.model, **p}
        return p

    def _post(self, body: bytes) -> Any:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        with self._opener.open(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def decide(self, state: dict, questions: Mapping[str, Question]) -> DecisionResult:
        meta: dict[str, Any] = {"url": self.url, "model": self.model, "errors": {}}
        answers: dict[str, Answer] = {}
        with Timer() as t:
            try:
                resp = self._post(json.dumps(self.payload(state, questions)).encode("utf-8"))
                raw = resp.get("answers") if isinstance(resp, dict) else None
                if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
                    meta["usage"] = dict(resp["usage"])
                if not isinstance(raw, dict):
                    raise AnswerError("response has no 'answers' object")
            except urllib.error.HTTPError as e:
                raw, meta["error"] = None, f"http {e.code}"
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                raw, meta["error"] = None, f"network: {getattr(e, 'reason', e)}"
            except (ValueError, UnicodeDecodeError) as e:     # JSON errors, AnswerError
                raw, meta["error"] = None, f"bad response: {e}"
            except Exception as e:      # BadStatusLine, IncompleteRead, RecursionError, ...
                raw, meta["error"] = None, f"bad response: {type(e).__name__}: {str(e)[:200]}"
            for key, q in questions.items():
                if raw is None:
                    answers[key] = _invalid(q, state)
                    continue
                try:
                    answers[key] = parse_answer(q, raw.get(key))
                except Exception as e:     # AnswerError or anything unexpected in a hostile answer
                    answers[key], meta["errors"][key] = _invalid(q, state), str(e)[:200]
        meta["parse_ok"] = "error" not in meta and not meta["errors"]
        meta["native"] = {k: raw is not None and k not in meta["errors"] for k in questions}
        return DecisionResult(answers, self.name, t.ms, meta)
