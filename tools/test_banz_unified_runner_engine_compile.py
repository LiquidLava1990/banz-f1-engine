"""`banz_unified_runner --engine-compile-json`: the engine compile front (ModelGraphSpec + LayerGraph::compile) as one
JSON document per spec, the entry point the forge `run` and the per-model plan-compile tests call (plan dsv41-tp4 4a,
E2). Exit 0 compile passed, 1 compile gate failed (JSON still printed), 2 spec unreadable or usage."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
MODELS_DIR = TOOLS_DIR.parent / "models"
RUNNER_BIN = Path(os.environ.get("BANZ_UNIFIED_RUNNER_BIN", str(TOOLS_DIR.parent / "build" / "bin" / "banz_unified_runner")))
SCRATCH_DIR = Path(os.environ.get("BANZ_TEST_SCRATCH", "/mnt/data2/Deletable Test/engine_compile_tests"))


def _run(args: List[str]) -> Tuple[int, Dict[str, Any]]:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    proc = subprocess.run([str(RUNNER_BIN), "--engine-compile-json", *args], capture_output=True, text=True, check=False)
    try:
        doc = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        pytest.fail(f"stdout is not one JSON document ({exc}); rc={proc.returncode} stderr={proc.stderr[:400]}")
    return proc.returncode, doc


def test_qwen4_tp1_compiles_and_reports_every_section() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "qwen4_35b_a3b.json"), "--tp", "1"])
    assert rc == 0, doc.get("errors")
    assert doc["schema"] == "banz.engine_compile.v1"
    assert doc["ok"] is True and doc["tp"] == 1 and doc["rank"] == 0
    for key in ("errors", "unhandled_spec_keys", "referenced_kernels", "missing_kernels", "required_mme_shapes"):
        assert isinstance(doc[key], list), key
    assert doc["hbm"]["fits"] is True and doc["hbm"]["total_bytes"] > 0
    assert doc["ops"]["layers"] == 40 and doc["ops"]["by_kind"]["OpAttention"] > 0


def test_unsupported_tp_is_a_gate_fail_with_errors() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "qwen4_35b_a3b.json"), "--tp", "3"])
    assert rc == 1
    assert doc["ok"] is False
    assert any("world_size" in e for e in doc["errors"]), doc["errors"]


def test_unreadable_spec_exits_2_with_ok_false() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "no_such_spec.json")])
    assert rc == 2
    assert doc["ok"] is False and doc["errors"]


def test_strict_spec_refuses_a_key_the_engine_does_not_read() -> None:
    spec = json.loads((MODELS_DIR / "qwen4_35b_a3b.json").read_text(encoding="utf-8"))
    spec["dimensions"]["compress_ratios"] = [0, 2]
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    path = SCRATCH_DIR / "qwen4_with_compress_ratios.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    rc_plan, plan = _run(["--model-spec", str(path), "--tp", "1"])
    assert rc_plan == 0 and "dimensions.compress_ratios" in plan["unhandled_spec_keys"]
    rc_strict, strict = _run(["--model-spec", str(path), "--tp", "1", "--strict-spec"])
    assert rc_strict == 1 and strict["strict_spec"] is True
    assert any("dimensions.compress_ratios" in e for e in strict["errors"]), strict["errors"]


def test_rank_and_rows_reach_the_compile() -> None:
    rc, doc = _run(["--model-spec", str(MODELS_DIR / "glm53_flash.json"), "--tp", "4", "--rank", "3", "--rows", "16"])
    assert rc == 0, doc.get("errors")
    assert doc["tp"] == 4 and doc["rank"] == 3


@pytest.mark.parametrize("flag,value", [
    ("--tp", "4294967297"), ("--rank", "4294967296"), ("--tp", "-1"), ("--tp", "4x"), ("--tp", "+4"), ("--tp", " 4"),
    ("--rows", "0x10"), ("--context-len", ""), ("--max-seqs", "99999999999999999999"), ("--dp", "1.5")])
def test_unsigned_flags_take_whole_32_bit_tokens_or_exit_2(flag: str, value: str) -> None:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    args = ["--engine-compile-json", "--model-spec", str(MODELS_DIR / "glm53_flash.json"), "--tp", "4", flag, value]
    proc = subprocess.run([str(RUNNER_BIN), *args], capture_output=True, text=True, check=False)
    assert proc.returncode == 2, (flag, value, proc.returncode, proc.stdout[:200])
    assert proc.stderr.startswith("ERROR: ") and flag in proc.stderr, proc.stderr


def test_module6_guard_has_no_override() -> None:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"banz_unified_runner not found at {RUNNER_BIN}; build it or set BANZ_UNIFIED_RUNNER_BIN")
    env = os.environ | {"BANZ_ALLOW_MODULE_6": "1"}
    proc = subprocess.run([str(RUNNER_BIN), "--selftest", "--json"], capture_output=True, text=True, check=False, env=env)
    checks = {c["name"]: c for c in json.loads(proc.stdout)["checks"]}
    guard = checks.get("module6_refused_no_override")
    assert guard is not None and guard["pass"] is True and "no override" in guard["detail"], guard
