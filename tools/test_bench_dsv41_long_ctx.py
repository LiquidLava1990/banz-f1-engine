#!/usr/bin/env python3
"""Unit tests for tools/bench_dsv41_long_ctx.py using a mock stdio runner."""
from __future__ import annotations

import json
from pathlib import Path
import shlex
import sys
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import bench_dsv41_long_ctx as bench  # noqa: E402

MOCK_RUNNER_CODE = """
import json, os, sys, time

with open(sys.argv[1], encoding="utf-8") as _cf:
    cfg = json.load(_cf)
proto = int(cfg.get("protocol_version", 1))
max_slots = int(cfg.get("max_slots", 1))
log_path = cfg.get("log_path", "")
seen = []

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\\n")
    sys.stdout.flush()

def err_line(msg):
    sys.stderr.write(msg + "\\n")
    sys.stderr.flush()

def record(item):
    seen.append(item)
    if log_path:
        with open(log_path, "w", encoding="utf-8") as fh:
            json.dump({"commands": seen, "env": {
                "BANZ_ALLOWED_MODULES": os.environ.get("BANZ_ALLOWED_MODULES", ""),
                "HABANA_VISIBLE_MODULES": os.environ.get("HABANA_VISIBLE_MODULES", ""),
                "BANZ_RUNNER_TIMING": os.environ.get("BANZ_RUNNER_TIMING", ""),
                "BANZ_DSV41_PROTO_V2": os.environ.get("BANZ_DSV41_PROTO_V2", ""),
            }}, fh)

if cfg.get("emit_loading", True):
    emit({"event": "loading"})
err_line("[STATS] ready fallback_count=0")
ready = {
    "event": "ready",
    "model": "deepseek_v4.1_flash_1214",
    "tp": 4,
    "protocol_version": proto,
    "max_slots": max_slots,
}
emit(ready)

replies = list(cfg.get("replies", []))
reply_idx = 0
fb_total = 0

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    cmd = json.loads(line)
    record(cmd)
    kind = cmd.get("cmd", "")
    if kind == "ping":
        emit({"event": "pong", "seq": cmd.get("seq", 0)})
        continue
    if kind in ("shutdown", "exit"):
        break
    rid = cmd.get("req_id", cmd.get("id", 0))
    is_v2 = (kind == "enqueue")
    spec = replies[reply_idx] if reply_idx < len(replies) else {}
    reply_idx += 1
    if spec.get("sleep_s", 0) > 0:
        time.sleep(float(spec["sleep_s"]))
    if spec.get("error"):
        frame = {"id": rid, "done": True, "error": spec["error"]}
        if is_v2:
            frame.update({"event": "error", "req_id": rid})
        emit(frame)
        err_line(f"[STATS] request fallback_count={fb_total}")
        continue
    if spec.get("progress", False):
        pf = {"event": "progress", "id": rid, "done_tokens": 128}
        if is_v2:
            pf["req_id"] = rid
        emit(pf)
    toks = list(spec.get("tokens", [10, 11, 12]))
    reason = spec.get("finish_reason", "length")
    tok_delay = float(spec.get("tok_delay_s", 0.0))
    if reason == "length" and toks:
        stream_toks, final_tok = toks[:-1], toks[-1]
    else:
        stream_toks, final_tok = toks, None
    for t in stream_toks:
        if tok_delay > 0:
            time.sleep(tok_delay)
        tf = {"id": rid, "tok": t, "is_thinking": False, "done": False}
        if is_v2:
            tf.update({"event": "token", "req_id": rid})
        emit(tf)
    if tok_delay > 0 and final_tok is not None:
        time.sleep(tok_delay)
    stats = dict(spec.get("stats", {}))
    stats.setdefault("prompt_tokens", len(cmd.get("prompt_ids", [])))
    stats.setdefault("output_tokens", len(toks))
    done_f = {"id": rid, "is_thinking": False, "done": True, "finish_reason": reason, "stats": stats}
    if final_tok is not None:
        done_f["tok"] = final_tok
    if is_v2:
        done_f.update({"event": "done", "req_id": rid})
    emit(done_f)
    fb_total += int(spec.get("fallback_delta", 0))
    if spec.get("emit_timing", True):
        err_line(f"[TIMING] id={rid} prefill_ms=10.000 decode_ms=20.000 step_ms=5.000 fallback_count={fb_total}")
    err_line(f"[STATS] request fallback_count={fb_total}")
"""


def write_golden(tmp_path: Path, tokens: list[int], expected: list[int]) -> Path:
    root = tmp_path / "golden"
    case_dir = root / "long2k"
    case_dir.mkdir(parents=True)
    (case_dir / "prompt.json").write_text(
        json.dumps({"case": "sample", "tokens": tokens, "token_types": [-1] * len(tokens)}),
        encoding="utf-8",
    )
    manifest = {
        "prompts": {
            "long2k": {
                "prompt_len": len(tokens),
                "generated": expected,
                "generated_text": "sample",
            }
        }
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return case_dir


def write_mock_runner(tmp_path: Path, cfg: dict[str, Any]) -> tuple[str, Path]:
    script = tmp_path / "mock_runner.py"
    cfg_path = tmp_path / "mock_cfg.json"
    log_path = tmp_path / "mock_log.json"
    full_cfg = dict(cfg)
    full_cfg["log_path"] = str(log_path)
    script.write_text(MOCK_RUNNER_CODE, encoding="utf-8")
    cfg_path.write_text(json.dumps(full_cfg), encoding="utf-8")
    return shlex.join([sys.executable, str(script), str(cfg_path)]), log_path


def clear_module_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in bench.MODULE_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize(
    ("cli_args", "env_extra"),
    [
        (["--modules", "6"], {}),
        (["--modules", "0,1,2,6"], {}),
        (["--modules", "06"], {}),
        (["--modules", "0,1,2,3"], {"HABANA_VISIBLE_MODULES": "6"}),
        (["--modules", "0,1,2,3"], {"BANZ_ALLOWED_MODULES": "0,6"}),
        ([], {"HL_VISIBLE_MODULES": "4,5,6,7"}),
        (["--env", "HABANA_VISIBLE_MODULES=6"], {}),
        (["--runner-cmd", "python3 fake.py --modules 0,6"], {}),
        (["--runner-cmd", "python3 fake.py --modules=6"], {}),
        (["--extra-arg=--modules", "--extra-arg=6"], {}),
        (["--extra-arg=--modules=6"], {}),
        (["--modules", "8"], {}),
        (["--modules", "abc"], {}),
    ],
)
def test_refuses_module_6_and_invalid_modules(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    cli_args: list[str],
    env_extra: dict[str, str],
) -> None:
    clear_module_env(monkeypatch)
    for key, val in env_extra.items():
        monkeypatch.setenv(key, val)
    rc = bench.main(["--dry-run", "--no-golden", "--synth-lengths", "64", *cli_args])
    assert rc == 2
    assert "REFUSED:" in capsys.readouterr().err


def test_golden_loading_modes_and_override(tmp_path: Path) -> None:
    case_dir = write_golden(tmp_path, [0, 10, 20, 30], [15, 22, 33])
    c1 = bench.load_golden_case(case_dir, "long2k", None, None, 0)
    assert c1.name == "golden:long2k"
    assert c1.prompt_ids == [0, 10, 20, 30]
    assert c1.expected_tokens == [15, 22, 33]
    assert c1.max_tokens == 3

    c2 = bench.load_golden_case(case_dir.parent, "long2k", None, [99, 100], 2)
    assert c2.expected_tokens == [99, 100]
    assert c2.max_tokens == 2

    with pytest.raises(bench.RefusedError):
        bench.load_golden_case(tmp_path / "missing", "long2k", None, None, 0)


def test_synth_tokens_deterministic_and_safe() -> None:
    a = bench.make_synth_tokens(512, seed=7, vocab_size=128000)
    b = bench.make_synth_tokens(512, seed=7, vocab_size=128000)
    c = bench.make_synth_tokens(2048, seed=7, vocab_size=128000)
    assert a == b
    assert len(a) == 512 and len(c) == 2048
    assert a[0] == 0
    assert bench.SPECIAL_IDS.isdisjoint(a[1:])
    assert bench.SPECIAL_IDS.isdisjoint(c[1:])


def test_protocol_v1_golden_pass_and_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    clear_module_env(monkeypatch)
    case_dir = write_golden(tmp_path, [0] + list(range(10, 50)), [15, 22651, 4374, 1465, 13582])
    reply = {
        "progress": True,
        "tokens": [15, 22651, 4374, 1465, 13582],
        "stats": {"ttft_ms": 200.0, "step_ms": 12.5, "decode_tok_s": 80.0, "free_hbm_gib": 61.25},
    }
    cmd, log_path = write_mock_runner(tmp_path, {"protocol_version": 1, "max_slots": 1, "replies": [reply]})
    out_path = tmp_path / "report.json"
    rc = bench.main(["--runner-cmd", cmd, "--modules", "0,1,2,3", "--golden-dir", str(case_dir), "--out", str(out_path)])
    assert rc == 0
    report = json.loads(out_path.read_text(encoding="utf-8"))
    assert report["protocol_version"] == 1
    assert report["summary"]["all_ok"] is True
    assert report["summary"]["parity_passed"] == 1
    row = report["cases"][0]
    assert row["generated_tokens"] == [15, 22651, 4374, 1465, 13582]
    assert row["parity_ok"] is True
    assert row["ttft_s"] == pytest.approx(0.2)
    assert row["prefill_tok_s"] == pytest.approx(41 / 0.2)
    assert row["decode_tok_s"] == pytest.approx(80.0)
    assert row["step_ms"] == pytest.approx(12.5)
    assert row["free_hbm_gib"] == pytest.approx(61.25)
    assert row["fallback_count"] == 0
    assert "golden:long2k" in capsys.readouterr().out

    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["commands"][0]["cmd"] == "generate"
    assert log["commands"][0]["temperature"] == 0.0
    assert log["commands"][-1]["cmd"] == "shutdown"
    assert log["env"]["BANZ_ALLOWED_MODULES"] == "0,1,2,3"
    assert log["env"]["BANZ_RUNNER_TIMING"] == "1"


def test_protocol_v1_golden_mismatch_and_early_eos(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_module_env(monkeypatch)
    case_dir = write_golden(tmp_path, [0, 2, 3, 4], [15, 22, 33, 44])
    cmd, _ = write_mock_runner(
        tmp_path,
        {"protocol_version": 1, "replies": [{"tokens": [15, 99, 33, 44]}]},
    )
    out1 = tmp_path / "r1.json"
    assert bench.main(["--runner-cmd", cmd, "--golden-dir", str(case_dir), "--out", str(out1)]) == 1
    r1 = json.loads(out1.read_text(encoding="utf-8"))
    assert r1["cases"][0]["parity_ok"] is False
    assert r1["cases"][0]["first_mismatch_idx"] == 1

    cmd2, _ = write_mock_runner(
        tmp_path,
        {"protocol_version": 1, "replies": [{"tokens": [15, 22], "finish_reason": "stop"}]},
    )
    out2 = tmp_path / "r2.json"
    assert bench.main(["--runner-cmd", cmd2, "--golden-dir", str(case_dir), "--out", str(out2)]) == 1
    r2 = json.loads(out2.read_text(encoding="utf-8"))
    assert r2["cases"][0]["parity_ok"] is False
    assert r2["cases"][0]["first_mismatch_idx"] == 2
    assert r2["cases"][0]["finish_reason"] == "stop"


def test_protocol_v2_synth_and_fallback_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_module_env(monkeypatch)
    case_dir = write_golden(tmp_path, [0, 5, 6], [7, 8])
    hbm_bytes = int(48.5 * (1 << 30))
    cmd, log_path = write_mock_runner(
        tmp_path,
        {
            "protocol_version": 2,
            "max_slots": 4,
            "replies": [
                {"tokens": [7, 8], "fallback_delta": 0, "stats": {"free_hbm_bytes": hbm_bytes}},
                {"tokens": [3, 4, 5], "fallback_delta": 2, "stats": {"free_hbm_bytes": hbm_bytes}},
            ],
        },
    )
    out_path = tmp_path / "v2.json"
    rc = bench.main([
        "--runner-cmd", cmd,
        "--golden-dir", str(case_dir),
        "--synth-lengths", "512",
        "--max-tokens", "2",
        "--fail-on-fallback",
        "--out", str(out_path),
    ])
    assert rc == 1
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    assert rep["protocol_version"] == 2
    assert len(rep["cases"]) == 2
    assert rep["cases"][0]["ok"] is True
    assert rep["cases"][0]["fallback_count"] == 0
    assert rep["cases"][0]["free_hbm_gib"] == pytest.approx(48.5)
    assert rep["cases"][1]["name"] == "synth:512"
    assert rep["cases"][1]["prompt_tokens"] == 512
    assert rep["cases"][1]["parity_ok"] is None
    assert rep["cases"][1]["fallback_count"] == 2
    assert rep["cases"][1]["fallback_count_total"] == 2
    assert rep["cases"][1]["ok"] is False
    assert rep["summary"]["total_fallbacks"] == 2

    log = json.loads(log_path.read_text(encoding="utf-8"))
    assert log["commands"][0]["cmd"] == "enqueue"
    assert log["commands"][0]["req_id"] == 1
    assert log["commands"][1]["cmd"] == "enqueue"
    assert log["commands"][1]["req_id"] == 2


def test_error_frame_and_wallclock_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_module_env(monkeypatch)
    cmd, _ = write_mock_runner(
        tmp_path,
        {
            "protocol_version": 1,
            "replies": [
                {"tokens": [2, 3, 4], "tok_delay_s": 0.01, "emit_timing": False, "stats": {}},
                {"error": "prompt exceeds max_positions"},
            ],
        },
    )
    out_path = tmp_path / "wc.json"
    rc = bench.main([
        "--runner-cmd", cmd,
        "--no-golden",
        "--synth-lengths", "32,64",
        "--max-tokens", "3",
        "--out", str(out_path),
    ])
    assert rc == 1
    rep = json.loads(out_path.read_text(encoding="utf-8"))
    c0, c1 = rep["cases"]
    assert c0["ok"] is True
    assert c0["ttft_s"] > 0.0
    assert c0["step_ms"] > 0.0
    assert c0["decode_tok_s"] > 0.0
    assert c1["ok"] is False
    assert "max_positions" in c1["error"]


def test_dry_run_writes_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_module_env(monkeypatch)
    out_path = tmp_path / "plan.json"
    rc = bench.main([
        "--dry-run",
        "--modules", "0,1,2,3",
        "--no-golden",
        "--synth-lengths", "512,2048,8192",
        "--out", str(out_path),
    ])
    assert rc == 0
    plan = json.loads(out_path.read_text(encoding="utf-8"))
    assert plan["dry_run"] is True
    assert "--serve-stdio" in plan["argv"]
    assert [c["prompt_tokens"] for c in plan["cases"]] == [512, 2048, 8192]


def test_live_golden_long2k_read_only_if_present() -> None:
    gdir = Path(bench.DEFAULT_GOLDEN_DIR)
    if not (gdir / "prompt.json").is_file():
        pytest.skip("golden long2k directory not present on this host")
    case = bench.load_golden_case(gdir, "long2k", None, None, 0)
    assert case.prompt_ids and len(case.prompt_ids) == 2048
    assert case.expected_tokens == [15, 22651, 4374, 1465, 13582]
