"""Live viewer: server on a random localhost port, page + JSON endpoints, one short game."""
from __future__ import annotations

import http.client
import json
import threading
import time

import pytest

from jev_arena.web import server as W


@pytest.fixture
def srv():
    s = W.ViewerServer(port=0)
    t = threading.Thread(target=s.serve_forever, daemon=True)
    t.start()
    yield s
    s.shutdown()
    s.server_close()


def _req(srv, method, path, body=None, host=None, ctype="application/json"):
    port = srv.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    headers = {"Host": host or f"127.0.0.1:{port}"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = ctype
    c.request(method, path, body=data, headers=headers)
    r = c.getresponse()
    out = r.status, r.getheader("Content-Type"), r.read()
    c.close()
    return out


def test_binds_localhost_only(srv):
    assert srv.server_address[0] == "127.0.0.1"


def test_index_and_json(srv):
    code, ctype, body = _req(srv, "GET", "/")
    assert code == 200 and ctype.startswith("text/html") and b"<canvas" in body
    code, ctype, body = _req(srv, "GET", "/api/config")
    cfg = json.loads(body)
    assert code == 200 and "jev" in cfg["tetris"]["engines"] and "live" in cfg["latency_modes"]
    code, _, body = _req(srv, "GET", "/static/app.js")
    assert code == 200 and b"EventSource" in body
    assert _req(srv, "GET", "/static/../server.py")[0] == 404


def test_guards(srv):
    assert _req(srv, "GET", "/api/state", host="evil.example:80")[0] == 403
    assert _req(srv, "POST", "/api/start", {"game": "tetris"}, ctype="text/plain")[0] == 415
    assert _req(srv, "POST", "/api/start", {"game": "tetris", "engine": "rm -rf"})[0] == 400
    assert _req(srv, "POST", "/api/start", {"game": "tetris", "level": 99})[0] == 400


def test_short_tetris_game_and_stop(srv):
    code, _, _ = _req(srv, "POST", "/api/start", {"game": "tetris", "engine": "el-tetris", "level": 19,
                                                  "pace_ms": 0, "max_pieces": 8, "jev_view": False})
    assert code == 200
    t0, fr = time.time(), {}
    while time.time() - t0 < 20:
        fr = json.loads(_req(srv, "GET", "/api/state")[2])
        if fr.get("status") in ("done", "error"):
            break
        time.sleep(0.1)
    assert fr["status"] == "done", fr.get("error")
    assert fr["totals"]["pieces"] == 8 and len(fr["board"]["rows"]) == 20
    assert fr["decision"]["reason"] in fr["totals"]["reasons"]
    assert _req(srv, "POST", "/api/stop", {})[0] == 200


def test_stale_run_frames_dropped():
    r = W.GameRunner()
    old = threading.Event()
    r.publish({"status": "running"}, old)            # not the current run -> dropped
    assert r.snapshot()["status"] == "idle"
    r.publish({"status": "running"}, r._stop)
    assert r.snapshot()["status"] == "running" and r.seq == 1


def test_to_json_non_finite():
    assert json.loads(W.to_json({"a": float("inf"), "b": [float("nan"), 1.0]})) == {"a": None, "b": [None, 1.0]}


def test_bad_content_length(srv):
    """Review #5: negative / non-numeric Content-Length -> 400, no hang, no reset."""
    import socket
    for cl in ("-1", "abc"):
        sk = socket.create_connection(("127.0.0.1", srv.server_address[1]), timeout=5)
        sk.sendall(f"POST /api/stop HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
                   f"Content-Length: {cl}\r\n\r\n{{}}".encode())
        assert sk.recv(64).startswith(b"HTTP/1.1 400"), cl
        sk.close()


def test_restart_never_runs_two_games():
    """Review #4: a restart while the old game is stuck in decide is refused (Busy),
    so at most one game thread exists; once the old thread exits a start succeeds."""
    r = W.GameRunner()
    active, peak, gate, lk = [0], [0], threading.Event(), threading.Lock()

    def slow(cfg, stop):
        with lk:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
        gate.wait(10)                                 # a decide call that ignores stop
        with lk:
            active[0] -= 1

    r._tetris = slow
    cfg = {"game": "tetris"}
    r.start(cfg)
    time.sleep(0.1)
    with pytest.raises(W.Busy):
        r.start(cfg, join_s=0.3)
    assert peak[0] == 1
    gate.set()
    r.start(cfg, join_s=5.0)                          # old thread exits -> accepted
    time.sleep(0.1)
    r.stop()
    assert peak[0] == 1
