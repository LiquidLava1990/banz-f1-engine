#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for tools/banz_autotune_dsv41.py."""

from __future__ import annotations

import http.server
import json
import os
import shlex
import socketserver
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_autotune_dsv41 as at  # noqa: E402

MOCK_RUNNER_CODE = r'''#!/usr/bin/env python3
import json
import os
import sys
import time

scal_path = os.environ.get("SCAL_CFG_OVERRIDE_PATH", "")
if scal_path and os.path.exists(scal_path):
    patch = json.loads(open(scal_path, encoding="utf-8").read())
    size = next((op["value"] for op in patch if op.get("op") == "replace"), 128)
    max_scal = int(os.environ.get("MOCK_MAX_SCAL", "224"))
    if size > max_scal:
        sys.stderr.write(f"[ERROR] scal_init failed: hbm_shared={size} exceeds {max_scal}\n")
        sys.stderr.flush()
        sys.exit(1)

if os.environ.get("MOCK_OOM") == "1":
    sys.stderr.write("[ERROR] synOutOfDeviceMemory: out of memory during init\n")
    sys.stderr.flush()
    sys.exit(1)

sys.stdout.write(json.dumps({"event": "loading"}) + "\n")
sys.stdout.write(json.dumps({"event": "ready", "tp": 4, "protocol_version": 1}) + "\n")
sys.stdout.flush()
sys.stderr.write("[STATS] ready fallback_count=0\n")
sys.stderr.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    cmd = json.loads(line)
    if cmd.get("cmd") == "shutdown":
        break
    if cmd.get("cmd") != "generate":
        continue
    rid = cmd.get("id", 1)
    ecb = os.environ.get("BANZ_LEVER_CHAINED_STEP_ECB", "0")
    k3 = os.environ.get("BANZ_DSV41_K3_MOE", "0")
    zos = os.environ.get("BANZ_DSV41_ZOS", "auto")
    kmode = os.environ.get("BANZ_DSV41_KERNEL_MODE", "unpack_sram")
    delay = float(os.environ.get("MOCK_BASE_DELAY_S", "0.04"))
    if ecb == "1":
        delay -= 0.015
    if k3 == "1":
        delay -= 0.015
    if zos == "1":
        delay = 0.005  # fastest, but injected with fallback_count=2
    if kmode == "rgemv":
        delay = 0.005  # fastest, but injected with wrong golden token
    time.sleep(max(0.002, delay))
    tokens = [10, 20, 30]
    if kmode == "rgemv":
        tokens = [10, 99, 30]
    sys.stdout.write(json.dumps({"event": "progress", "id": rid}) + "\n")
    for idx, tok in enumerate(tokens):
        is_last = idx == len(tokens) - 1
        frame = {"id": rid, "tok": tok, "done": is_last}
        if is_last:
            frame["finish_reason"] = "length"
            frame["output_tokens"] = len(tokens)
        sys.stdout.write(json.dumps(frame) + "\n")
    sys.stdout.flush()
    fb = 2 if zos == "1" else int(os.environ.get("MOCK_FALLBACK", "0"))
    ev = int(os.environ.get("MOCK_EVICTIONS", "0"))
    sys.stderr.write(f"[STATS] request fallback_count={fb} scal_evictions={ev}\n")
    sys.stderr.flush()
'''


def _write_mock_runner(tmp_path: Path) -> Path:
    runner = tmp_path / "mock_runner.py"
    runner.write_text(MOCK_RUNNER_CODE, encoding="utf-8")
    runner.chmod(0o755)
    return runner


def _runner_cmd(runner: Path) -> str:
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(runner))}"


class _MockHttpState:
    def __init__(self) -> None:
        self.status = 200
        self.tokens = [10, 20, 30]
        self.fallback_inc = 0
        self.evict_inc = 0
        self.fallback_total = 0
        self.evict_total = 0
        self.delay_s = 0.005


def _start_mock_http(state: _MockHttpState) -> tuple[socketserver.TCPServer, int]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, ctype: str, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/ready":
                self._send(200, "text/plain", b"ok")
            elif self.path == "/metrics":
                body = f"banz_fallback_count_total {state.fallback_total}\nscal_evictions_total {state.evict_total}\n"
                self._send(200, "text/plain", body.encode("utf-8"))
            else:
                self._send(404, "text/plain", b"")

        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            time.sleep(state.delay_s)
            state.fallback_total += state.fallback_inc
            state.evict_total += state.evict_inc
            if state.status != 200:
                self._send(state.status, "text/plain", b"server error")
                return
            payload = {
                "choices": [{"token_ids": list(state.tokens), "message": {"content": "ok"}}],
                "usage": {"completion_tokens": len(state.tokens)},
            }
            self._send(200, "application/json", json.dumps(payload).encode("utf-8"))

    socketserver.TCPServer.allow_reuse_address = True
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, srv.server_address[1]


@pytest.mark.parametrize(
    ("args", "extra_env"),
    [
        (["--dry-run", "--modules", "0,1,2,6"], {}),
        (["--dry-run", "--modules", "6"], {}),
        (["--dry-run"], {"BANZ_ALLOWED_MODULES": "4,5,6,7"}),
        (["--dry-run"], {"HABANA_VISIBLE_MODULES": "0,6"}),
    ],
)
def test_refuses_module_6(
    args: list[str], extra_env: dict[str, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"):
        monkeypatch.delenv(key, raising=False)
    for key, val in extra_env.items():
        monkeypatch.setenv(key, val)
    with pytest.raises(SystemExit) as exc:
        at.main(args)
    assert exc.value.code == 2


def test_dry_run_plan_and_dual_step_batch_gate(capsys: pytest.CaptureFixture[str]) -> None:
    rc = at.main(["--dry-run", "--modules", "0,1,2,3", "--batch-size", "1"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "tmp_dir: /mnt/data2/Deletable Test/banz_autotune" in out
    assert "scal_sweep: mode=binary" in out
    assert "BANZ_LEVER_CHAINED_STEP_ECB" in out
    assert "BANZ_DSV41_CHAIN" in out
    assert "BANZ_DSV41_DUAL_STEP" in out
    assert "[fixed: batch_size < min_batch]" in out

    rc2 = at.main(["--dry-run", "--modules", "0,1,2,3", "--batch-size", "2"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "['0', '1'] (B>=2 only)" in out2
    assert "batch_size < min_batch" not in out2


def test_stdio_sweep_picks_fastest_passing_and_writes_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"):
        monkeypatch.delenv(key, raising=False)
    runner = _write_mock_runner(tmp_path)
    out_env = tmp_path / "best_config.env"
    out_json = tmp_path / "best_config.json"
    out_md = tmp_path / "best_config.md"
    scal_tmp = tmp_path / "scal_patches"
    rc = at.main([
        "--backend", "stdio",
        "--runner-cmd", _runner_cmd(runner),
        "--modules", "0,1,2,3",
        "--prompt-ids", "5,6,7",
        "--golden-tokens", "10,20,30",
        "--tmp-dir", str(scal_tmp),
        "--scal-values", "128,192,224,256,320,384,448",
        "--only-toggles", "BANZ_LEVER_CHAINED_STEP_ECB,BANZ_DSV41_K3_MOE,BANZ_DSV41_ZOS,kernel_mode",
        "--out-env", str(out_env),
        "--out-json", str(out_json),
        "--out-md", str(out_md),
    ])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    winner = data["winner"]
    assert winner is not None and winner["passed"] is True
    assert winner["candidate"]["scal_mib"] == 224
    assert winner["candidate"]["toggles"]["BANZ_LEVER_CHAINED_STEP_ECB"] == "1"
    assert winner["candidate"]["toggles"]["BANZ_DSV41_K3_MOE"] == "1"
    assert winner["candidate"]["toggles"]["BANZ_DSV41_ZOS"] != "1"
    assert winner["candidate"]["toggles"]["kernel_mode"] in ("unpack_sram", "hybrid")
    assert any("fallback_count=2" in f for r in data["leaderboard"] for f in r["failures"])
    assert any("golden_mismatch" in f for r in data["leaderboard"] for f in r["failures"])
    assert any("scal_init_failed" in f for r in data["leaderboard"] for f in r["failures"])
    env_text = out_env.read_text(encoding="utf-8")
    assert "export BANZ_DSV41_SCAL_HBM_SHARED_MIB=224" in env_text
    assert "export BANZ_LEVER_CHAINED_STEP_ECB=1" in env_text
    assert "\u2014" not in out_md.read_text(encoding="utf-8")
    assert "\u2013" not in out_md.read_text(encoding="utf-8")
    chk = subprocess.run(["bash", "-n", str(out_env)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr


def test_stdio_scal_linear_and_eviction_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MOCK_MAX_SCAL", "192")
    monkeypatch.setenv("MOCK_EVICTIONS", "0")
    runner = _write_mock_runner(tmp_path)
    out_json = tmp_path / "lin.json"
    rc = at.main([
        "--backend", "stdio",
        "--runner-cmd", _runner_cmd(runner),
        "--scal-values", "128,192,256",
        "--scal-mode", "linear",
        "--only-toggles", "BANZ_DSV41_K3_MOE",
        "--toggle", "BANZ_DSV41_K3_MOE=0",
        "--golden-tokens", "10,20,30",
        "--tmp-dir", str(tmp_path / "tmp"),
        "--out-json", str(out_json),
    ])
    assert rc == 0
    assert json.loads(out_json.read_text())["winner"]["candidate"]["scal_mib"] == 192

    monkeypatch.setenv("MOCK_EVICTIONS", "3")
    out_ev = tmp_path / "ev.json"
    rc_ev = at.main([
        "--backend", "stdio",
        "--runner-cmd", _runner_cmd(runner),
        "--skip-scal",
        "--only-toggles", "BANZ_DSV41_K3_MOE",
        "--toggle", "BANZ_DSV41_K3_MOE=0",
        "--golden-tokens", "10,20,30",
        "--out-json", str(out_ev),
    ])
    assert rc_ev == 1
    rep = json.loads(out_ev.read_text())
    assert rep["winner"] is None
    assert "scal_evictions=3" in rep["leaderboard"][0]["failures"]


def test_stdio_prompt_jsonl_and_oom_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for key in ("BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"):
        monkeypatch.delenv(key, raising=False)
    runner = _write_mock_runner(tmp_path)
    pfile = tmp_path / "prompt.jsonl"
    pfile.write_text(json.dumps({"cmd": "generate", "prompt_ids": [1, 2], "max_tokens": 3}) + "\n")
    monkeypatch.setenv("MOCK_OOM", "1")
    out_json = tmp_path / "oom.json"
    rc = at.main([
        "--backend", "stdio",
        "--runner-cmd", _runner_cmd(runner),
        "--skip-scal",
        "--prompt-jsonl", str(pfile),
        "--only-toggles", "BANZ_DSV41_K3_MOE",
        "--toggle", "BANZ_DSV41_K3_MOE=0",
        "--out-json", str(out_json),
    ])
    assert rc == 1
    rep = json.loads(out_json.read_text())
    assert "oom_detected" in rep["leaderboard"][0]["failures"]


def test_http_backend_pass_and_gate_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("BANZ_ALLOWED_MODULES", "HABANA_VISIBLE_MODULES"):
        monkeypatch.delenv(key, raising=False)
    state = _MockHttpState()
    srv, port = _start_mock_http(state)
    url = f"http://127.0.0.1:{port}"
    try:
        base_args = [
            "--backend", "http",
            "--url", url,
            "--skip-scal",
            "--only-toggles", "BANZ_DSV41_K3_MOE",
            "--toggle", "BANZ_DSV41_K3_MOE=0",
            "--golden-tokens", "10,20,30",
        ]
        out_ok = tmp_path / "ok.json"
        assert at.main(base_args + ["--out-json", str(out_ok)]) == 0
        assert json.loads(out_ok.read_text())["winner"]["passed"] is True

        state.fallback_inc = 1
        assert at.main(base_args + ["--out-json", str(tmp_path / "fb.json")]) == 1
        assert "fallback_count=1" in json.loads((tmp_path / "fb.json").read_text())["leaderboard"][0]["failures"]

        state.fallback_inc = 0
        state.evict_inc = 2
        assert at.main(base_args + ["--out-json", str(tmp_path / "ev.json")]) == 1
        assert "scal_evictions=2" in json.loads((tmp_path / "ev.json").read_text())["leaderboard"][0]["failures"]

        state.evict_inc = 0
        state.tokens = [10, 20, 999]
        assert at.main(base_args + ["--out-json", str(tmp_path / "tok.json")]) == 1
        assert any("golden_mismatch" in f for f in json.loads((tmp_path / "tok.json").read_text())["leaderboard"][0]["failures"])

        state.tokens = [10, 20, 30]
        state.status = 500
        assert at.main(base_args + ["--out-json", str(tmp_path / "e500.json")]) == 1
        assert "http_status=500" in json.loads((tmp_path / "e500.json").read_text())["leaderboard"][0]["failures"]
    finally:
        srv.shutdown()
        srv.server_close()


def test_host_guards_diff(capsys: pytest.CaptureFixture[str]) -> None:
    before = at.HostGuardSnapshot("2026-12-17T00:00:00Z", {"0": "0", "6": "0"}, [])
    same = at.HostGuardSnapshot("2026-12-17T00:00:00Z", {"0": "0", "6": "0"}, [])
    assert at.diff_host_guards(before, same) == []
    changed = at.HostGuardSnapshot("2026-12-17T01:00:00Z", {"0": "0", "6": "1"}, [])
    assert len(at.diff_host_guards(before, changed)) == 2

    b_dyn = at.HostGuardSnapshot("ai-trading-leaps-hpu=2026-12-17T00:00:00Z", {"0": "0"}, [])
    a_rot = at.HostGuardSnapshot("ai-trading-moonshot-hpu=2026-12-17T01:00:00Z", {"0": "0"}, [])
    assert at.diff_host_guards(b_dyn, a_rot) == []
    assert "[WARN] Card 6 container rotated" in capsys.readouterr().err

    a_restart = at.HostGuardSnapshot("ai-trading-leaps-hpu=2026-12-17T02:00:00Z", {"0": "0"}, [])
    assert any("StartedAt changed" in x for x in at.diff_host_guards(b_dyn, a_restart))

    a_grab = at.HostGuardSnapshot(
        "ai-trading-leaps-hpu=2026-12-17T00:00:00Z,rogue-job=2026-12-17T01:00:00Z", {"0": "0"}, []
    )
    assert any("non-trading container grabbed Card 6: rogue-job" in x for x in at.diff_host_guards(b_dyn, a_grab))

    assert any("disappeared" in x for x in at.diff_host_guards(b_dyn, a_rot, "ai-trading-leaps-hpu"))


def test_host_guards_dynamic_discovery_and_override(monkeypatch: pytest.MonkeyPatch) -> None:
    inspect_payload = [
        {"Name": "/ai-trading-moonshot-hpu", "State": {"StartedAt": "T1"}, "HostConfig": {}, "Config": {}},
        {
            "Name": "/dev-accel1-holder",
            "State": {"StartedAt": "T2"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/accel/accel1"}]},
            "Config": {},
        },
        {
            "Name": "/env-mod6-holder",
            "State": {"StartedAt": "T3"},
            "HostConfig": {},
            "Config": {"Env": ["HABANA_VISIBLE_MODULES=4,6"]},
        },
        {
            "Name": "/banz-f1-qwen4-m5",
            "State": {"StartedAt": "T4"},
            "HostConfig": {"Devices": [{"PathOnHost": "/dev/accel/accel7"}]},
            "Config": {"Env": ["HABANA_VISIBLE_MODULES=5"]},
        },
    ]

    def fake_run(cmd: list[str], **_kw: Any) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["docker", "ps"]:
            return subprocess.CompletedProcess(cmd, 0, "c1\nc2\nc3\nc4\n", "")
        if cmd[:2] == ["docker", "inspect"] and "--format" in cmd:
            return subprocess.CompletedProcess(cmd, 0, "T_OVR\n", "")
        if cmd[:2] == ["docker", "inspect"]:
            return subprocess.CompletedProcess(cmd, 0, json.dumps(inspect_payload), "")
        if cmd[0] == "hl-smi":
            return subprocess.CompletedProcess(cmd, 0, "0, 0\n6, 0\n", "")
        raise AssertionError(f"unexpected cmd: {cmd}")

    monkeypatch.setattr(at.subprocess, "run", fake_run)
    snap = at.capture_host_guards()
    assert snap.errors == []
    assert snap.card6_started_at == "ai-trading-moonshot-hpu=T1,dev-accel1-holder=T2,env-mod6-holder=T3"

    snap_ovr = at.capture_host_guards("custom-c6")
    assert snap_ovr.errors == []
    assert snap_ovr.card6_started_at == "custom-c6=T_OVR"
    assert at.build_arg_parser().parse_args(["--card6-container", "custom-c6"]).card6_container == "custom-c6"


def test_default_tmp_dir_and_chain_toggle() -> None:
    expected_tmp = "/mnt/data2/Deletable Test/banz_autotune"
    assert at.DEFAULT_TMP_DIR == expected_tmp
    assert at.build_arg_parser().parse_args([]).tmp_dir == expected_tmp

    names = [spec.name for spec in at.DEFAULT_TOGGLES]
    assert "BANZ_LEVER_CHAINED_STEP_ECB" in names
    assert "BANZ_DSV41_CHAIN" in names
    chain_spec = next(s for s in at.DEFAULT_TOGGLES if s.name == "BANZ_DSV41_CHAIN")
    assert chain_spec.env_var == "BANZ_DSV41_CHAIN"
    assert chain_spec.values == ("0", "1")

    ns = at.build_arg_parser().parse_args([
        "--backend", "stdio",
        "--runner-cmd", "/bin/true",
        "--skip-scal",
        "--only-toggles", "BANZ_LEVER_CHAINED_STEP_ECB,BANZ_DSV41_CHAIN",
    ])
    cfg = at.config_from_args(ns)
    seen_chain: list[str] = []

    def fake_eval(cand: at.Candidate, phase: str) -> at.TrialResult:
        env = at.build_candidate_env(cfg, cand, {})
        val = env["BANZ_DSV41_CHAIN"]
        seen_chain.append(val)
        tok_s = 120.0 if val == "1" else 100.0
        return at.TrialResult(
            phase=phase,
            candidate=cand,
            passed=True,
            latency_ms=10.0 if val == "1" else 12.0,
            tok_s=tok_s,
            output_tokens=16,
        )

    _, winner = at.run_coordinate_sweep(cfg, fake_eval)
    assert set(seen_chain) == {"0", "1"}
    assert winner is not None
    assert winner.candidate.toggles["BANZ_DSV41_CHAIN"] == "1"
