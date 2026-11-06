"""Prompt rendering, LLM answer parsing (fake generator) and the remote System-One adapter."""
from __future__ import annotations

import json
import math
import re
import socket
import socketserver
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from jev_arena.engines.llm_mlx import (_MODELS, QWEN_1_5B, QWEN_7B, Generation, MLXBackend,
                                       MLXLLMEngine, digit_option_probs, parse_index, parse_json,
                                       probe_digits)
from jev_arena.engines.prompts import render, render_backgammon, render_tetris
from jev_arena.engines.remote_systemone import RemoteSystemOne
from jev_arena.games.backgammon import BackgammonSession, make_questions
from jev_arena.games.tetris import TetrisSession, tetris_questions
from jev_arena.jev import (Choice, ChoiceAnswer, DecisionEngine, NoulAnswer, ScoreAnswer,
                          normalised_confidence)


def tetris_state(seed: int = 0, pieces: int = 5):
    s = TetrisSession(seed, realtime=False)
    for _ in range(pieces):
        s.step(s.legal_options()[-1].id, 0.0)
    st = s.observation()
    return st, tetris_questions(st)


def bg_state(seed: int = 3, min_options: int = 2):
    s = BackgammonSession(seed, move_time_ms=None)
    while len(s.legal_options()) < min_options:
        s.step(s.legal_options()[0].id, 0.0)
    return s.observation(), make_questions(s.legal_options())


def bg_many_options():
    for seed in range(200):
        s = BackgammonSession(seed, move_time_ms=None)
        for _ in range(30):
            if s.done:
                break
            if len(s.legal_options()) > 40:
                return s.observation(), make_questions(s.legal_options())
            s.step(s.legal_options()[0].id, 0.0)
    pytest.skip("no state with > 40 options found")


# ------------------------------------------------------------------ prompts

def test_render_tetris():
    st, _ = tetris_state()
    p = render_tetris(st)
    assert p.truncated == 0 and p.option_ids == [o["id"] for o in st["options"]]
    lines = p.user.splitlines()
    rows = [l[3:] for l in lines if len(l) == 13 and l[:2].strip().isdigit()]
    assert rows == st["board"] and len(rows) == 20 and set("".join(rows)) <= {".", "#"}
    assert f"Current piece: {st['current']}. Next piece: {st['preview']}." in p.user
    assert f"1. {st['options'][0]['label']}" in lines
    assert f"{len(st['options'])}. {st['options'][-1]['label']}" in lines
    assert "holes" in p.system and "option number only" in p.system
    assert "JSON" in render_tetris(st, "json").system
    assert render(st).user == p.user


def test_render_backgammon_and_truncation():
    st, _ = bg_state()
    p = render_backgammon(st)
    assert st["ascii"] in p.user and f"you (X) {st['pip_mover']}" in p.user
    assert f"Dice: {st['dice'][0]} and {st['dice'][1]}" in p.user
    assert p.option_ids == [o["id"] for o in st["options"]][:40]
    big, _ = bg_many_options()
    pb = render(big, max_options=40)
    n = len(big["options"])
    assert pb.truncated == n - 40 and len(pb.option_ids) == 40
    assert pb.option_ids == [o["id"] for o in big["options"][:40]]     # canonical order, no ranking
    assert f"only 40 of the {n}" in pb.user and "41." not in pb.user
    with pytest.raises(ValueError):
        render(st, style="prose")


# ------------------------------------------------------------------ parsing

def test_parsers():
    assert parse_index(" 12\n") == (12, None)
    assert parse_index("Option 3 is best") == (3, None)
    assert parse_index("none")[0] is None
    assert parse_json('{"choice": 4, "reason": "flat"}') == (4, None)
    assert parse_json('Sure: {"choice": "7", "reason": "x"} ok') == (7, None)
    assert parse_json('{"choice": true}')[0] is None
    assert parse_json('{"reason": "x"}') == (None, "choice_missing")
    assert parse_json('{"choice": 4, "reason": "unterminated')[0] is None
    assert parse_json("4")[0] is None


def test_digit_option_probs():
    p1 = [0.0, 0.6, 0.3, 0.1] + [0.0] * 6
    probs, valid = digit_option_probs(3, p1, {})
    assert probs == pytest.approx([0.6, 0.3, 0.1]) and valid == pytest.approx(1.0)
    assert probe_digits(3) == [] and probe_digits(12) == [1] and probe_digits(40) == [1, 2, 3, 4]
    # n = 12: after '1' 30 % stop, 70 % '1' -> option 11; no other 1x continuation
    pr, valid = digit_option_probs(12, p1, {1: [0.0, 0.7] + [0.0] * 8})
    assert sum(pr) == pytest.approx(1.0) and valid == pytest.approx(1.0)
    assert pr[0] == pytest.approx(0.6 * 0.3) and pr[10] == pytest.approx(0.6 * 0.7)
    assert pr[1] == pytest.approx(0.3) and pr[9] == pytest.approx(0.0) and pr[11] == 0.0
    # invalid continuation '9' after '1' (option 19 does not exist) is dropped, then renormalised
    pr, valid = digit_option_probs(12, p1, {1: [0.0] * 9 + [0.5]})
    assert valid == pytest.approx(0.7) and pr[0] == pytest.approx(0.3 / 0.7)
    assert digit_option_probs(12, p1, {}) is None                  # missing continuation for '1'
    assert digit_option_probs(5, [0.0] * 10, {}) is None


def _reviewer_case(n: int = 20):
    """Answer '1' then EOS on 20 options, P('1')=0.80, P('2')=0.15 (review issue 1)."""
    p1 = [0.0, 0.80, 0.15] + [0.05 / 7] * 7
    stop = {1: [0.01] * 10, 2: [0.02] * 10}          # mostly EOS after either digit
    return p1, stop


def test_digit_probs_single_digit_answer_many_options():
    p1, nxt = _reviewer_case()
    pr, _ = digit_option_probs(20, p1, nxt)
    assert max(range(20), key=pr.__getitem__) == 0 and pr[0] > 0.7
    assert normalised_confidence(pr) > 0.5


class FakeGen:
    """Mimics MLXBackend's contract: first-step digit probs + continuation probs for probe digits."""

    def __init__(self, text: str, first=None, nxt=None):
        self.text, self.first, self.nxt, self.calls = text, first, nxt or {}, []

    def __call__(self, system: str, user: str, max_tokens: int, probes=()) -> Generation:
        self.calls.append((system, user, max_tokens, list(probes)))
        steps = [self.text[:1], self.text[1:2]] if self.text else []
        nxt = {d: self.nxt.get(d, [0.0] * 10) for d in probes}
        return Generation(self.text, 100, len(self.text), steps, self.first, nxt, ttft_ms=1.0)


def _numbered_ids(user: str) -> list[str]:
    return [l.split(". ", 1)[1] for l in user.splitlines() if re.match(r"^\d+\. ", l)]


def test_engine_index_with_fake_generator():
    st, qs = tetris_state()
    n = len(st["options"])
    p1 = [0.0, 0.1, 0.8, 0.1] + [0.0] * 6
    g = FakeGen("2", p1, {})
    eng = MLXLLMEngine("fake/model", generate_fn=g)
    assert isinstance(eng, DecisionEngine)
    res = eng.decide(st, qs)
    a = res.answers["action"]
    labels = _numbered_ids(g.calls[0][1])
    label_to_id = {o["label"]: o["id"] for o in st["options"]}
    assert a.choice == label_to_id[labels[1]] and res.meta["parse_ok"] and res.meta["shown_position"] == 2
    assert set(a.probabilities) == set(qs["action"].options)
    assert sum(a.probabilities.values()) == pytest.approx(1.0)
    assert max(a.probabilities, key=a.probabilities.get) == a.choice and res.meta["greedy_agrees"]
    assert 0.0 < a.confidence < 1.0 and res.meta["prob_source"] == "digit_logits"
    for k in ("model_id", "prompt_tokens", "generated_tokens", "raw", "parse_ok",
              "truncated_options", "ttft_ms"):
        assert k in res.meta
    assert res.meta["native"] == {"action": True, "danger": False, "health": False}
    assert isinstance(res.answers["danger"], NoulAnswer) and res.answers["danger"].noul == 0.5
    assert isinstance(res.answers["health"], ScoreAnswer)
    assert len(g.calls) == 1 and g.calls[0][2] == eng.max_tokens and n > 2
    assert g.calls[0][3] == probe_digits(n)


def test_engine_shuffle_is_seeded_and_mapped_back():
    st, qs = bg_state(min_options=8)
    users = []
    for seed in (0, 0, 1):
        g = FakeGen("1")
        r = MLXLLMEngine("fake/model", seed=seed, style="json", generate_fn=FakeGen('{"choice": 1}')).decide(st, qs)
        MLXLLMEngine("fake/model", seed=seed, generate_fn=g).decide(st, qs)
        users.append(g.calls[0][1])
        first_label = _numbered_ids(g.calls[0][1])[0]
        assert qs["action"].options[r.choice()] == first_label
    assert users[0] == users[1] and users[0] != users[2]
    g = FakeGen("1")
    MLXLLMEngine("fake/model", shuffle=False, generate_fn=g).decide(st, qs)
    assert _numbered_ids(g.calls[0][1]) == [o["label"] for o in st["options"]][:40]


def test_engine_subset_question_keys():
    """Question with 2 of the state's options: prompt, keys and mass only over those 2 (issue 2)."""
    st, _ = bg_state(min_options=10)
    sub = {o["id"]: o["label"] for o in st["options"][3:5]}
    g = FakeGen("2", [0.0, 0.3, 0.7] + [0.0] * 7)
    a = MLXLLMEngine("fake/model", generate_fn=g).decide(st, {"action": Choice("x", sub)}).answers["action"]
    assert set(a.probabilities) == set(sub) and sum(a.probabilities.values()) == pytest.approx(1.0)
    assert len(_numbered_ids(g.calls[0][1])) == 2 and a.choice in sub


def test_engine_truncated_confidence_over_shown_options():
    """Uniform answer over the 40 shown options -> confidence 0 even if 100+ are legal (issue 3)."""
    st, qs = bg_many_options()
    nxt = {}
    # P(d) * P(stop|d) = P(d) * P(e|d) for all members: groups 1-3 have 11 members, 4 has 2, 5-9 have 1
    w = {1: 11, 2: 11, 3: 11, 4: 2}
    p1 = [0.0] + [w.get(d, 1) / 40 for d in range(1, 10)]
    for d, m in w.items():
        nxt[d] = [1.0 / m if 10 * d + e <= 40 else 0.0 for e in range(10)]
    a = MLXLLMEngine("fake/model", generate_fn=FakeGen("1", p1, nxt)).decide(st, qs)
    ans = a.answers["action"]
    assert a.meta["truncated_options"] > 0 and a.meta["n_shown"] == 40
    shown = [p for p in ans.probabilities.values() if p > 0]
    assert len(shown) == 40 and all(p == pytest.approx(1 / 40) for p in shown)
    assert ans.confidence == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("text", ["", "I would rotate", "999", "0"])
def test_engine_parse_failure(text):
    st, qs = bg_state()
    res = MLXLLMEngine("fake/model", generate_fn=FakeGen(text)).decide(st, qs)
    a = res.answers["action"]
    assert a.choice is None and a.confidence == 0.0 and res.meta["parse_ok"] is False
    assert res.meta["raw"] == text
    assert all(p == pytest.approx(1 / len(qs["action"].options)) for p in a.probabilities.values())


def test_engine_json_style_and_forced():
    st, qs = bg_state()
    eng = MLXLLMEngine("fake/model", style="json", generate_fn=FakeGen('{"choice": 3, "reason": "safe"}'))
    res = eng.decide(st, qs)
    a = res.answers["action"]
    assert a.probabilities[a.choice] == 1.0
    assert a.confidence == 1.0 and res.meta["prob_source"] == "one_hot"
    labels = _numbered_ids(eng.backend.calls[0][1])
    assert qs["action"].options[a.choice] == labels[2]
    assert eng.name.endswith("-json") and "JSON" in eng.backend.calls[0][0]
    # single option: answered without calling the LLM
    g = FakeGen("1")
    one = {**st, "options": st["options"][:1]}
    r1 = MLXLLMEngine("fake/model", generate_fn=g).decide(
        one, {"action": Choice("x", {st["options"][0]["id"]: st["options"][0]["label"]})})
    assert r1.choice() == st["options"][0]["id"] and not g.calls


# ------------------------------------------------------------------ real backend loop on a tiny fake mlx model

class _Tok:
    """Char-level tokenizer: '0'..'9' -> 0..9, EOS = 10, anything else -> 11."""
    eos_token_ids = [10]

    def encode(self, text, add_special_tokens=False):
        return [int(c) if c.isdigit() else 11 for c in text]

    def decode(self, ids):
        return "".join(str(i) if i < 10 else ("" if i == 10 else "x") for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        return "".join(f"<{m['role']}>{m['content']}" for m in msgs) + ("<a>" if add_generation_prompt else "")


class _TinyLM:
    """Next-token log-probs depend only on the last token (via a fixed table); advances a real KV cache."""

    def __init__(self, table):
        import mlx.core as mx
        self.mx, self.layers, self.table = mx, [None], mx.log(mx.array(table, dtype=mx.float32))

    def __call__(self, x, cache=None):
        mx = self.mx
        L = x.shape[1]
        kv = mx.zeros((1, 1, L, 1))
        cache[0].update_and_fetch(kv, kv)
        return self.table[x[0]][None]


def _table():
    import numpy as np
    t = np.full((12, 12), 1e-9)
    t[11, 1], t[11, 2], t[11, 3:10] = 0.80, 0.15, 0.05 / 7      # after prompt text: first digit
    for d in range(10):
        t[d, 10], t[d, 0:10] = 0.90, 0.01                         # after a digit: mostly EOS
    t[2, 10], t[2, 0] = 0.40, 0.51                                # after '2': option 20 likely
    return (t / t.sum(1, keepdims=True)).tolist()


def test_backend_loop_eos_step_and_probes():
    """Answer '1'+EOS on 20 options: the EOS step's distribution must be kept (review issue 1)."""
    pytest.importorskip("mlx.core")
    _MODELS["fake/tiny"] = (_TinyLM(_table()), _Tok())
    try:
        st, qs = bg_state(min_options=20)
        opts = {o["id"]: o["label"] for o in st["options"][:20]}
        for cache in (True, False):
            be = MLXBackend("fake/tiny", prompt_cache=cache)
            eng = MLXLLMEngine("fake/tiny", generate_fn=be)
            for _ in range(2):                                    # second call reuses the trimmed cache
                res = eng.decide(st, {"action": Choice("x", opts)})
                a, m = res.answers["action"], res.meta
                assert m["raw"] == "1" and m["prob_source"] == "digit_logits"
                assert a.choice == max(a.probabilities, key=a.probabilities.get) and m["greedy_agrees"]
                p = sorted(a.probabilities.values(), reverse=True)
                assert p[0] == pytest.approx(0.8 * 0.9 / m["valid_mass"], rel=1e-3)
                assert p[1] == pytest.approx(0.15 * 0.51 / m["valid_mass"], rel=1e-3)   # option 20
                assert a.confidence > 0.5
            if cache:
                pre = next(iter(be._prefix.values()))[0]
                assert be._prefix and next(iter(be._prefix.values()))[1][0].offset >= len(pre)
    finally:
        _MODELS.pop("fake/tiny", None)


# ------------------------------------------------------------------ remote adapter

class _Handler(BaseHTTPRequestHandler):
    response: object = None
    seen: list = []

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        _Handler.seen.append((dict(self.headers), body.decode()))
        resp = _Handler.response(json.loads(body)) if callable(_Handler.response) else _Handler.response
        out = resp.encode() if isinstance(resp, str) else json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


class _Server(HTTPServer):
    def server_bind(self):          # HTTPServer.server_bind does a (slow) reverse-DNS lookup
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = "127.0.0.1", self.server_address[1]


@pytest.fixture()
def server():
    srv = _Server(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    th.start()
    _Handler.seen = []
    yield f"http://127.0.0.1:{srv.server_address[1]}/v1/systemone"
    srv.shutdown()
    srv.server_close()


def _valid(payload):
    qs = payload["questions"]
    ids = list(qs["action"]["criteria"])
    out = {"action": {"choice": ids[1], "probabilities": {ids[0]: 0.2, ids[1]: 0.8}, "confidence": 0.6}}
    if "danger" in qs:
        out["danger"] = {"noul": 0.25}
        lv = qs["health"]["levels"]
        out["health"] = {"score": 3.0, "probabilities": {l: (1.0 if l == lv[3] else 0.0) for l in lv}}
    return {"answers": out}


def test_remote_valid_auth_and_payload(server, tmp_path):
    key = "sk-test-SECRET-123"
    kf = tmp_path / "key"
    kf.write_text(key + "\n")
    st, qs = tetris_state()
    st["_session"] = object()                     # private, must not be sent
    _Handler.response = _valid
    eng = RemoteSystemOne(server, api_key_file=str(kf), model="jev-small")
    res = eng.decide(st, qs)
    headers, body = _Handler.seen[-1]
    assert headers["Authorization"] == f"Bearer {key}"
    assert key not in body and key not in repr(eng) and key not in json.dumps(res.meta, default=str)
    payload = json.loads(body)
    assert payload["model"] == "jev-small" and payload["think_mode"] == "never"
    sent = json.loads(payload["state"])
    assert "_session" not in sent and sent["board"] == st["board"]
    assert payload["questions"]["action"]["type"] == "choice"
    assert payload["questions"]["action"]["criteria"] == dict(qs["action"].options)
    assert payload["questions"]["danger"] == {"type": "noul", "statement": qs["danger"].statement}
    assert payload["questions"]["health"]["levels"] == list(qs["health"].levels)
    a = res.answers["action"]
    assert a.choice == st["options"][1]["id"] and a.probabilities[a.choice] == 0.8 and a.confidence == 0.6
    assert res.answers["danger"].noul == 0.25 and res.answers["health"].score == 3.0
    assert 0 <= res.answers["health"].confidence <= 1
    assert res.meta["parse_ok"] and res.meta["errors"] == {}


def _bad(kind):
    def f(payload):
        r = _valid(payload)
        a = r["answers"]["action"]
        ids = list(payload["questions"]["action"]["criteria"])
        if kind == "unknown_choice":
            a["choice"] = "r9x99"
        elif kind == "sum":
            a["probabilities"] = {ids[0]: 0.5, ids[1]: 0.8}
        elif kind == "negative":
            a["probabilities"] = {ids[0]: -0.2, ids[1]: 1.2}
        elif kind == "unknown_key":
            a["probabilities"] = {"nope": 1.0}
        elif kind == "conf_out_of_range":
            a["confidence"] = 7
        elif kind == "nan_conf":
            a["confidence"] = float("nan")              # json.dumps writes NaN, json.loads accepts it
        elif kind == "inf_prob":
            a["probabilities"] = {ids[0]: float("inf"), ids[1]: 0.0}
        elif kind == "missing":
            del r["answers"]["action"]
        return r
    return f


@pytest.mark.parametrize("kind", ["unknown_choice", "sum", "negative", "unknown_key", "conf_out_of_range",
                                  "nan_conf", "inf_prob", "missing"])
def test_remote_invalid_answers(server, kind):
    st, qs = bg_state()
    _Handler.response = _bad(kind)
    res = RemoteSystemOne(server).decide(st, qs)
    assert res.answers["action"].choice is None and res.answers["action"].confidence == 0.0
    assert "action" in res.meta["errors"] and not res.meta["parse_ok"]
    assert "Authorization" not in _Handler.seen[-1][0]


@pytest.mark.parametrize("resp", ["not json", "[1, 2]", {"answers": 3}])
def test_remote_bad_response_never_raises(server, resp):
    st, qs = bg_state()
    _Handler.response = resp
    res = RemoteSystemOne(server).decide(st, qs)
    assert res.answers["action"].choice is None and "error" in res.meta
    assert isinstance(res.answers["win"], NoulAnswer) and res.answers["win"].noul == 0.5


def test_remote_unreachable_and_env(monkeypatch):
    st, qs = bg_state()
    monkeypatch.setenv("SYSTEMONE_URL", "http://127.0.0.1:9/v1/systemone")
    res = RemoteSystemOne(timeout_s=0.5).decide(st, qs)
    assert res.answers["action"].choice is None and res.meta["error"].startswith("network")
    monkeypatch.delenv("SYSTEMONE_URL")
    with pytest.raises(ValueError):
        RemoteSystemOne()


def _raw_server(raw: bytes):
    """One-shot raw-socket HTTP server: reads the full request, replies with ``raw`` verbatim."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)

    def run():
        while True:
            try:
                c, _ = srv.accept()
            except OSError:
                return
            data = b""
            while b"\r\n\r\n" not in data:
                data += c.recv(65536)
            head, body = data.split(b"\r\n\r\n", 1)
            n = int(re.search(rb"(?i)content-length: *(\d+)", head).group(1))
            while len(body) < n:
                body += c.recv(65536)
            c.sendall(raw)
            c.close()
    threading.Thread(target=run, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.getsockname()[1]}/v1/systemone"


def _http(body: bytes, length: int | None = None) -> bytes:
    return (b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n"
            + f"Content-Length: {len(body) if length is None else length}\r\n\r\n".encode() + body)


def _huge_int_answer(field: str) -> bytes:
    st, qs = bg_state()
    i = next(iter(qs["action"].options))
    a = {"choice": i, "probabilities": {i: 1.0}, "confidence": 0.5}
    txt = json.dumps({"answers": {"action": a}}).replace('"confidence": 0.5', f'"confidence": 1{"0" * 400}') \
        if field == "confidence" else json.dumps({"answers": {"action": a}}).replace("1.0", "1" + "0" * 400)
    return _http(txt.encode())


@pytest.mark.parametrize("raw", ["huge_conf", "huge_prob", "bad_status", "incomplete", "deep_nesting"])
def test_remote_hostile_responses_never_raise(raw):
    """Huge ints (OverflowError), BadStatusLine, IncompleteRead, RecursionError (review issues 4, 5)."""
    payload = {"huge_conf": lambda: _huge_int_answer("confidence"),
               "huge_prob": lambda: _huge_int_answer("prob"),
               "bad_status": lambda: b"GARBAGE\r\n\r\n",
               "incomplete": lambda: _http(b'{"answers": {', 500),
               "deep_nesting": lambda: _http(b"[" * 100_000)}[raw]()
    srv, url = _raw_server(payload)
    try:
        st, qs = bg_state()
        res = RemoteSystemOne(url, timeout_s=2.0).decide(st, qs)
        assert res.answers["action"].choice is None and not res.meta["parse_ok"]
        assert "error" in res.meta or "action" in res.meta["errors"]
        assert "http 502" not in str(res.meta.get("error"))
    finally:
        srv.close()


def test_remote_bypasses_proxy_by_default(server, monkeypatch):
    """A (dead) environment proxy must not be used unless use_proxy=True (review issue 6)."""
    for k in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    st, qs = tetris_state()
    _Handler.response = _valid
    assert RemoteSystemOne(server).decide(st, qs).meta["parse_ok"]
    res = RemoteSystemOne(server, use_proxy=True, timeout_s=1.0).decide(st, qs)
    assert not res.meta["parse_ok"] and "error" in res.meta


# ------------------------------------------------------------------ real models (slow)

@pytest.mark.slow
@pytest.mark.parametrize("model_id", [QWEN_1_5B, QWEN_7B])
def test_real_model_decides(model_id, monkeypatch):
    pytest.importorskip("mlx_lm")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    eng = MLXLLMEngine(model_id)                        # auto-warmup on first decide
    lat = []
    for st, qs in (tetris_state(), bg_state(min_options=12), bg_many_options(), tetris_state()):
        res = eng.decide(st, qs)
        lat.append(res.latency_ms)
        a, m = res.answers["action"], res.meta
        assert isinstance(a, ChoiceAnswer) and m["llm_called"]
        assert m["prompt_tokens"] > 100 and m["cached_prompt_tokens"] > 0
        assert set(a.probabilities) == set(qs["action"].options)
        assert math.isclose(sum(a.probabilities.values()), 1.0, rel_tol=1e-6)
        assert 0.0 <= a.confidence <= 1.0
        if m["parse_ok"]:
            assert a.choice in qs["action"].options
            assert a.choice == max(a.probabilities, key=a.probabilities.get)
            if m["prob_source"] == "digit_logits":
                assert m["valid_mass"] > 0.5
    assert lat[0] < 2.0 * lat[-1] + 300.0                 # same state: no cold-start outlier in the first call
