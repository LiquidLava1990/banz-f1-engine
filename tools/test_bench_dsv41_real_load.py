"""Unit tests for tools/bench_dsv41_real_load.py using an in-process mock SSE server."""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if THIS_DIR not in sys.path:
    sys.path.insert(0, THIS_DIR)

import bench_dsv41_real_load as bench


@dataclass
class MockServerState:
    """Mutable behavior knobs shared between a test and the mock HTTP server."""

    ttft_s: float = 0.01
    itl_s: float = 0.005
    num_tokens: int = 6
    fallback_count: int = 0
    scal_evictions: int = 0
    bump_fallback_on_req: int = 0
    bump_evict_on_req: int = 0
    fail_status: int = 0
    fail_body: str = "internal error"
    fail_on_req: int = 0
    req_count: int = 0
    schedule_fn: Callable[[int, dict[str, Any]], tuple[float, float, int]] | None = None
    token_fn: Callable[[int, int], str] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def _write_chunk(wfile: Any, payload: bytes) -> None:
    """Write one HTTP/1.1 chunked-encoding frame and flush immediately."""
    wfile.write(f"{len(payload):x}\r\n".encode("ascii"))
    wfile.write(payload)
    wfile.write(b"\r\n")
    wfile.flush()


class _MockHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer carrying a shared MockServerState instance."""

    def __init__(self, state: MockServerState) -> None:
        self.mock_state = state
        super().__init__(("127.0.0.1", 0), _MockSSEHandler)


class _MockSSEHandler(BaseHTTPRequestHandler):
    """HTTP/1.1 mock handler serving /metrics and chunked SSE /v1/chat/completions."""

    protocol_version = "HTTP/1.1"

    @property
    def _state(self) -> MockServerState:
        assert isinstance(self.server, _MockHTTPServer)
        return self.server.mock_state

    def log_message(self, fmt: str, *args: Any) -> None:
        return

    def do_GET(self) -> None:
        if self.path != "/metrics":
            self._send_json(404, {"error": "not found"})
            return
        st = self._state
        with st.lock:
            body = (
                "# TYPE fallback_count counter\n"
                f"fallback_count {st.fallback_count}\n"
                "# TYPE scal_evictions counter\n"
                f"scal_evictions {st.scal_evictions}\n"
            ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if self.path != "/v1/chat/completions":
            self._send_json(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        doc = json.loads(raw.decode("utf-8"))
        st = self._state
        req_num = self._record_request()
        if st.fail_status and (st.fail_on_req == 0 or req_num == st.fail_on_req):
            self._send_json(st.fail_status, {"error": st.fail_body})
            return
        self._stream_sse(req_num, doc)

    def _record_request(self) -> int:
        st = self._state
        with st.lock:
            st.req_count += 1
            num = st.req_count
            if st.bump_fallback_on_req and num == st.bump_fallback_on_req:
                st.fallback_count += 1
            if st.bump_evict_on_req and num == st.bump_evict_on_req:
                st.scal_evictions += 2
            return num

    def _send_json(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _stream_sse(self, req_num: int, doc: dict[str, Any]) -> None:
        st = self._state
        ttft, itl, count = (
            st.schedule_fn(req_num, doc)
            if st.schedule_fn is not None
            else (st.ttft_s, st.itl_s, st.num_tokens)
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        time.sleep(max(0.0, ttft))
        for idx in range(count):
            if idx > 0 and itl > 0:
                time.sleep(itl)
            piece = st.token_fn(req_num, idx) if st.token_fn is not None else f"t{idx} "
            evt = {"choices": [{"index": 0, "delta": {"content": piece}}]}
            _write_chunk(self.wfile, f"data: {json.dumps(evt)}\n\n".encode("utf-8"))
        _write_chunk(self.wfile, b"data: [DONE]\n\n")
        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()


class RunningMockServer:
    """Context manager running ThreadingHTTPServer on an ephemeral loopback port."""

    def __init__(self, state: MockServerState) -> None:
        self.state = state
        self.server = _MockHTTPServer(state)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}"

    def __enter__(self) -> RunningMockServer:
        self.thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


def _run_cli(args: list[str]) -> tuple[int, str, dict[str, Any]]:
    """Run bench.main with a temp JSON output file and capture stdout."""
    with tempfile.TemporaryDirectory() as tmp:
        out_path = os.path.join(tmp, "report.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = bench.main([*args, "--out", out_path])
        with open(out_path, "r", encoding="utf-8") as fh:
            report = json.load(fh)
        return rc, buf.getvalue(), report


def test_writing_while_reading_isolation_math() -> None:
    """Verify exact token/interval isolation during overlapping prefill windows."""
    # Lane 0 decodes across [0.0, 1.0]: 10 tok/s inside [0.2, 0.7), faster outside.
    toks_l0 = (
        0.0, 0.05, 0.10, 0.15,          # outside prefill (3 decode tokens)
        0.25, 0.35, 0.45, 0.55, 0.65,   # inside [0.2, 0.7): 5 decode tokens in 0.5s = 10 tok/s
        0.75, 0.80, 0.85, 0.90, 1.00,   # outside prefill
    )
    tr0 = bench.RequestTrace(0, 0, 1000, 1.0, -0.1, 0.0, 1.0, toks_l0, http_status=200)
    # Lane 1 prefills during [0.2, 0.7), then emits 1 decode token at 0.75.
    tr1 = bench.RequestTrace(1, 0, 1000, 1.0, 0.2, 0.7, 0.75, (0.7, 0.75), http_status=200)
    summary = bench.summarize_traces([tr0, tr1], wall_s=1.1)
    assert abs(summary["writing_while_reading_s"] - 0.5) < 1e-6
    assert summary["tokens_while_reading"] == 5
    assert abs(summary["writing_while_reading_tok_s"] - 10.0) < 1e-3


def test_writing_while_reading_live_mock() -> None:
    """Verify staggered b8 run isolates decode rate while another lane is in TTFT."""
    def sched(req_num: int, _doc: dict[str, Any]) -> tuple[float, float, int]:
        if req_num == 1:
            return (0.01, 0.02, 18)  # decodes ~50 tok/s for ~0.35s
        return (0.20, 0.02, 2)       # sits in prefill for 0.20s while req 1 decodes

    state = MockServerState(schedule_fn=sched)
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "b8", "--base-url", srv.base_url, "--concurrency", "2",
            "--requests-per-lane", "1", "--stagger-s", "0.06",
            "--min-prompt-len", "64", "--max-prompt-len", "64", "--max-tokens", "18",
        ])
    assert rc == 0
    s = rep["summary"]
    assert s["writing_while_reading_s"] >= 0.08
    assert s["tokens_while_reading"] >= 3
    assert 15.0 <= s["writing_while_reading_tok_s"] <= 120.0


def test_drain_tail_cycle_scheduling() -> None:
    """Verify b23-soak cycles through configured drain-tail levels and returns to peak."""
    assert bench.build_cycle_levels(23, "") == (23, 16, 8, 1)
    state = MockServerState(ttft_s=0.005, itl_s=0.005, num_tokens=3)
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "b23-soak", "--base-url", srv.base_url,
            "--concurrency", "4", "--cycle-levels", "4,2,1",
            "--phase-s", "0.10", "--duration-s", "0.45",
            "--min-prompt-len", "64", "--max-prompt-len", "64", "--max-tokens", "3",
        ])
    assert rc == 0
    targets = [ev["target"] for ev in rep["detail"]["cycle_events"]]
    assert targets[:4] == [4, 2, 1, 4], f"unexpected cycle sequence: {targets}"
    phase_one = next(ev for ev in rep["detail"]["cycle_events"] if ev["target"] == 1)
    assert phase_one["end_inflight"] <= 1


def test_quick_180s_not_a_release_gate_tag() -> None:
    """Verify quick-180s prints NOT_A_RELEASE_GATE and marks JSON report accordingly."""
    state = MockServerState(ttft_s=0.005, itl_s=0.003, num_tokens=3)
    with RunningMockServer(state) as srv:
        rc, stdout, rep = _run_cli([
            "--mode", "quick-180s", "--base-url", srv.base_url,
            "--concurrency", "2", "--duration-s", "0.12", "--phase-s", "0.06",
            "--min-prompt-len", "64", "--max-prompt-len", "64",
        ])
    assert rc == 0
    assert "NOT_A_RELEASE_GATE" in stdout
    assert rep["release_gate"] is False
    assert rep["tag"] == "NOT_A_RELEASE_GATE"


def test_gate_pass_when_clean_with_nonzero_baseline() -> None:
    """Verify gate passes when metrics start non-zero and do not increase."""
    state = MockServerState(ttft_s=0.005, itl_s=0.003, num_tokens=3, fallback_count=5, scal_evictions=3)
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "b23-soak", "--base-url", srv.base_url,
            "--concurrency", "2", "--cycle-levels", "2,1",
            "--phase-s", "0.08", "--duration-s", "0.18",
            "--min-prompt-len", "64", "--max-prompt-len", "64",
        ])
    assert rc == 0
    assert rep["gate_passed"] is True
    assert rep["metrics_delta"]["fallback_count_delta"] == 0.0
    assert rep["metrics_delta"]["scal_evictions_delta"] == 0.0


def test_gate_fail_on_fallback_count_delta() -> None:
    """Verify gate fails non-zero when fallback_count increments during soak."""
    state = MockServerState(ttft_s=0.005, itl_s=0.003, num_tokens=3, bump_fallback_on_req=1)
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "b23-soak", "--base-url", srv.base_url,
            "--concurrency", "2", "--cycle-levels", "2,1",
            "--phase-s", "0.08", "--duration-s", "0.18",
            "--min-prompt-len", "64", "--max-prompt-len", "64",
        ])
    assert rc != 0
    assert rep["gate_passed"] is False
    assert any("fallback_count_delta" in f for f in rep["gate_failures"])


def test_gate_fail_on_scal_eviction_delta() -> None:
    """Verify gate fails non-zero when scal_evictions increments during soak."""
    state = MockServerState(ttft_s=0.005, itl_s=0.003, num_tokens=3, bump_evict_on_req=1)
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "b23-soak", "--base-url", srv.base_url,
            "--concurrency", "2", "--cycle-levels", "2,1",
            "--phase-s", "0.08", "--duration-s", "0.18",
            "--min-prompt-len", "64", "--max-prompt-len", "64",
        ])
    assert rc != 0
    assert rep["gate_passed"] is False
    assert any("scal_evictions_delta" in f for f in rep["gate_failures"])


def test_gate_fail_on_http_500_oom() -> None:
    """Verify gate flags both HTTP 5xx and OOM error payloads."""
    state = MockServerState(fail_status=500, fail_body="device out of memory allocating kv")
    with RunningMockServer(state) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "parity", "--base-url", srv.base_url,
            "--prompt-lens", "64", "--temperatures", "0.0",
        ])
    assert rc != 0
    assert rep["summary"]["http_5xx"] == 1
    assert rep["summary"]["oom_indicators"] == 1


def test_deterministic_prompt_generator() -> None:
    """Verify prompt determinism, shared prefix reuse, distinct lanes, and non-degeneracy."""
    shared = bench.build_shared_prefix(128, seed=7)
    p0a = bench.build_prompt(512, lane_id=0, req_id=0, seed=7, shared_prefix=shared)
    p0b = bench.build_prompt(512, lane_id=0, req_id=0, seed=7, shared_prefix=shared)
    p1 = bench.build_prompt(512, lane_id=1, req_id=0, seed=7, shared_prefix=shared)
    assert p0a == p0b
    assert p0a != p1
    assert shared[:200] in p0a and shared[:200] in p1
    assert len(set(p0a.split())) >= 80
    assert 1800 <= len(p0a) <= 2200


def test_dynamic_card6_guard_compare() -> None:
    """Verify Card-6 comparison passes on rotation, fails on restart or non-trading grab."""
    before = bench.HostGuardSnapshot("ai-trading-leaps-hpu=T1", {"0": 0})
    same = bench.HostGuardSnapshot("ai-trading-leaps-hpu=T1", {"0": 0})
    assert bench.compare_host_guards(before, same) == []

    rotated = bench.HostGuardSnapshot("ai-trading-moonshot-hpu=T2", {"0": 0})
    err_buf = io.StringIO()
    with contextlib.redirect_stderr(err_buf):
        assert bench.compare_host_guards(before, rotated) == []
    assert "[WARN] Card 6 container rotated" in err_buf.getvalue()

    restarted = bench.HostGuardSnapshot("ai-trading-leaps-hpu=T2", {"0": 0})
    assert any("card6_restarted" in f for f in bench.compare_host_guards(before, restarted))

    grabbed = bench.HostGuardSnapshot("ai-trading-leaps-hpu=T1,rogue=T2", {"0": 0})
    assert any("card6_grabbed_non_trading: rogue" in f for f in bench.compare_host_guards(before, grabbed))

    assert any("card6_disappeared" in f for f in bench.compare_host_guards(before, rotated, "ai-trading-leaps-hpu"))


def test_dynamic_card6_guard_discovery(monkeypatch: Any) -> None:
    """Verify capture_host_guards discovers trading glob, accel1, and module 6, plus override."""
    payload = [
        {"Name": "/ai-trading-moonshot-hpu", "State": {"StartedAt": "T1"}, "HostConfig": {}, "Config": {}},
        {
            "Name": "/dev-holder",
            "State": {"StartedAt": "T2"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/accel/accel1"}]},
            "Config": {},
        },
        {"Name": "/mod6-holder", "State": {"StartedAt": "T3"}, "Config": {"Env": ["HABANA_VISIBLE_MODULES=6"]}},
        {"Name": "/qwen4", "State": {"StartedAt": "T4"}, "Config": {"Env": ["HABANA_VISIBLE_MODULES=4"]}},
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, "id1\nid2\n", "")
        if cmd[:2] == ["docker", "inspect"] and "--format" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "T_EXPLICIT\n", "")
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        if cmd[0] == "hl-smi":
            return subprocess.CompletedProcess(cmd, 0, "0, 0\n6, 0\n", "")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    snap = bench.capture_host_guards()
    assert snap.errors == ()
    assert snap.card6_started_at == "ai-trading-moonshot-hpu=T1,dev-holder=T2,mod6-holder=T3"
    snap_ovr = bench.capture_host_guards("my-c6")
    assert snap_ovr.card6_started_at == "my-c6=T_EXPLICIT"
    assert bench.parse_config(["--mode", "parity", "--card6-container", "my-c6"]).card6_container == "my-c6"


def test_hl_smi_unsets_habana_visible_modules(monkeypatch: Any) -> None:
    """Verify capture_host_guards strips HABANA_VISIBLE_MODULES before invoking hl-smi."""
    monkeypatch.setenv("HABANA_VISIBLE_MODULES", "0,1,2,3")
    seen_env: dict[str, str] = {}

    def fake_run(cmd: list[str], **kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, "", "")
        if cmd[0] == "hl-smi":
            env = kw.get("env")
            assert isinstance(env, dict), "hl-smi must receive explicit env dict"
            seen_env.update(env)
            rows = "\n".join(f"{i}, 0" for i in range(8)) + "\n"
            return subprocess.CompletedProcess(cmd, 0, rows, "")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    snap = bench.capture_host_guards()
    assert snap.errors == ()
    assert "HABANA_VISIBLE_MODULES" not in seen_env
    assert snap.ecc_counts == {str(i): 0 for i in range(8)}


def test_ecc_absolute_zero_required() -> None:
    """Verify compare_host_guards enforces absolute 0/8 uncorrected ECC, not just delta=0."""
    clean = {str(i): 0 for i in range(8)}
    b_clean = bench.HostGuardSnapshot("NONE", dict(clean))
    a_clean = bench.HostGuardSnapshot("NONE", dict(clean))
    assert bench.compare_host_guards(b_clean, a_clean) == []

    # Pre-existing non-zero ECC with zero delta must still fail.
    dirty = dict(clean)
    dirty["5"] = 2
    fails_static = bench.compare_host_guards(
        bench.HostGuardSnapshot("NONE", dict(dirty)),
        bench.HostGuardSnapshot("NONE", dict(dirty)),
    )
    assert any("ecc_nonzero_before_mod_5" in f for f in fails_static)
    assert any("ecc_nonzero_after_mod_5" in f for f in fails_static)

    # New ECC error during run must fail both absolute and delta checks.
    after_err = dict(clean)
    after_err["6"] = 1
    fails_delta = bench.compare_host_guards(b_clean, bench.HostGuardSnapshot("NONE", after_err))
    assert any("ecc_nonzero_after_mod_6" in f for f in fails_delta)
    assert any("ecc_changed_mod_6" in f for f in fails_delta)


def test_card6_uverbs4_guard_blocks_dsv41_container(monkeypatch: Any) -> None:
    """Verify Card-6 guard detects /dev/infiniband/uverbs4 and fails if a non-trading container holds it."""
    payload = [
        {"Name": "/ai-trading-leaps-hpu", "State": {"StartedAt": "T1"}, "HostConfig": {}, "Config": {}},
        {
            "Name": "/banz-f1-dsv41-tp4-a",
            "State": {"StartedAt": "T2"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/infiniband/uverbs4"}]},
            "Config": {"Env": ["HABANA_VISIBLE_MODULES=0,1,2,3"]},
        },
        {
            "Name": "/banz-f1-dsv41-tp4-b",
            "State": {"StartedAt": "T3"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/infiniband/uverbs0", "PathInContainer": "/dev/infiniband/uverbs4"}]},
            "Config": {"Env": ["HABANA_VISIBLE_MODULES=0,1,2,3"]},
        },
        {
            "Name": "/banz-f1-dsv41-clean",
            "State": {"StartedAt": "T4"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/infiniband/uverbs1"}]},
            "Config": {"Env": ["HABANA_VISIBLE_MODULES=0,1,2,3"]},
        },
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, "id1\n", "")
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")
        if cmd[0] == "hl-smi":
            return subprocess.CompletedProcess(cmd, 0, "\n".join(f"{i}, 0" for i in range(8)) + "\n", "")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(bench.subprocess, "run", fake_run)
    snap = bench.capture_host_guards()
    assert snap.errors == ()
    assert "banz-f1-dsv41-tp4-a=T2" in snap.card6_started_at
    assert "banz-f1-dsv41-tp4-b=T3" in snap.card6_started_at
    assert "banz-f1-dsv41-clean" not in snap.card6_started_at

    # Even when already running before the soak starts, compare_host_guards must fail.
    fails_pre = bench.compare_host_guards(snap, snap)
    assert any("card6_held_non_trading: banz-f1-dsv41-tp4-a" in f for f in fails_pre)
    assert any("card6_held_non_trading: banz-f1-dsv41-tp4-b" in f for f in fails_pre)

    # Appearing mid-run must also fail.
    clean_snap = bench.HostGuardSnapshot("ai-trading-leaps-hpu=T1", {str(i): 0 for i in range(8)})
    fails_mid = bench.compare_host_guards(clean_snap, snap)
    assert any("card6_grabbed_non_trading: banz-f1-dsv41-tp4-a" in f for f in fails_mid)


def test_parity_repeat_determinism_pass_and_fail() -> None:
    """Verify parity repeats the shortest T=0 prompt by default, fails on drift, and allows opt-out."""
    st_ok = MockServerState(ttft_s=0.002, itl_s=0.001, num_tokens=4)
    with RunningMockServer(st_ok) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "parity", "--base-url", srv.base_url,
            "--prompt-lens", "128,64", "--temperatures", "0.0,1.0",
        ])
    assert rc == 0
    assert rep["gate_passed"] is True
    rd = rep["detail"]["repeat_determinism"]
    assert rd["checked"] is True
    assert rd["prompt_len"] == 64
    assert rd["temperature"] == 0.0
    assert rd["matched"] is True
    assert rd["first_sha256"] == rd["second_sha256"]
    assert st_ok.req_count == 5  # 4 cells + 1 repeat of shortest T=0

    st_drift = MockServerState(
        ttft_s=0.002, itl_s=0.001, num_tokens=4,
        token_fn=lambda req_num, idx: f"t{idx} " if req_num == 1 else f"drift{idx} ",
    )
    with RunningMockServer(st_drift) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "parity", "--base-url", srv.base_url,
            "--prompt-lens", "64", "--temperatures", "0.0",
        ])
    assert rc != 0
    assert rep["gate_passed"] is False
    assert rep["detail"]["repeat_determinism"]["checked"] is True
    assert rep["detail"]["repeat_determinism"]["matched"] is False
    assert any("parity_repeat_mismatch" in f for f in rep["gate_failures"])

    st_skip = MockServerState(ttft_s=0.002, itl_s=0.001, num_tokens=4)
    with RunningMockServer(st_skip) as srv:
        rc, _out, rep = _run_cli([
            "--mode", "parity", "--base-url", srv.base_url,
            "--prompt-lens", "64", "--temperatures", "0.0", "--no-repeat-parity",
        ])
    assert rc == 0
    assert "repeat_determinism" not in rep["detail"]
    assert st_skip.req_count == 1
