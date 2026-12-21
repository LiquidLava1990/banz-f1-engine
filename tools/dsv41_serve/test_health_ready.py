"""Tests of health_dsv41.py's readiness gate against a stub server: /ready answers 503 while the runner starts (the
engram table going resident), then 200. python3 -I -m pytest -q -p no:cacheprovider test_health_ready.py
"""

import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import health_dsv41 as hd  # noqa: E402


def stub_server(not_ready_hits):
    hits = {"ready": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (http.server's name)
            hits["ready"] += self.path == "/ready"
            ok = self.path != "/ready" or hits["ready"] > not_ready_hits
            body = json.dumps({"status": "ready" if ok else "not_ready"}).encode()
            self.send_response(200 if ok else 503)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, "http://127.0.0.1:%d" % srv.server_address[1], hits


@pytest.fixture
def slow_start():
    srv, base, hits = stub_server(2)
    yield base, hits
    srv.shutdown()


def test_ready_state_reads_503_without_raising(slow_start):
    base, _ = slow_start
    code, body = hd.ready_state(base)
    assert (code, body["status"]) == (503, "not_ready")


def test_wait_ready_polls_until_200(slow_start, capsys):
    base, hits = slow_start
    assert hd.wait_ready(base, 10.0, poll=0.01) is True
    assert hits["ready"] == 3
    assert capsys.readouterr().out.count("waiting for /ready: 503") == 2


def test_wait_ready_gives_up_at_the_deadline():
    srv, base, _ = stub_server(10 ** 6)
    try:
        assert hd.wait_ready(base, 0.05, poll=0.01) is False
    finally:
        srv.shutdown()


def test_endpoint_checks_fail_while_not_ready():
    srv, base, _ = stub_server(10 ** 6)
    try:
        checks = dict((name, ok) for name, ok, _ in hd.endpoint_checks(base, "m"))
    finally:
        srv.shutdown()
    assert checks["GET /ready 200 (runner ready, engram table resident)"] is False
