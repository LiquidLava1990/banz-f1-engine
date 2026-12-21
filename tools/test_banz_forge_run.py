# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/banz_forge_run.py (`banz_forge.py run`, B7): card guard, knob mirror, comparator, stages."""
from __future__ import annotations

import json
import struct
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402
import banz_forge_run as fr  # noqa: E402

REPO = TOOLS_DIR.parent
MODELS_DIR = REPO / "models"
SPEC = MODELS_DIR / "mimo_v26_flash.json"


def _e2(model_id: str, tp: int) -> Dict[str, Any]:
    return {"schema": "banz.engine_compile.v1", "model_id": model_id, "tp": tp, "ok": True, "errors": [],
            "unhandled_spec_keys": ["decode_loop.x"], "referenced_kernels": ["rms_norm_bf16"], "missing_kernels": [],
            "hbm": {"weights_bytes": 2450000000, "kv_cache_bytes": 0, "total_bytes": 2450000000, "fits": True}}


def _fake_runner(tmp_path: Path, flags: List[str]) -> Path:
    path = tmp_path / "fake_runner"
    path.write_bytes(b"\x7fELF...usage " + b" ".join(f.encode() for f in flags))
    return path


def _dump(dirpath: Path, layers: List[List[float]]) -> Path:
    dirpath.mkdir(parents=True, exist_ok=True)
    (dirpath / "manifest.json").write_text(json.dumps({"layers": len(layers), "dtype": "f32"}), encoding="utf-8")
    for i, vals in enumerate(layers):
        (dirpath / f"layer_{i}.bin").write_bytes(struct.pack(f"<{len(vals)}f", *vals))
    return dirpath


@pytest.mark.parametrize("cards,allow,tp,msg", [
    ([0, 1, 2, 6], [0, 1, 2, 3, 6], 4, "module 6"), ([0, 1], [0, 1, 6], 2, "module 6"),
    ([0, 1, 4, 5], [0, 1, 2, 3], 4, "outside the allow list"), ([0, 1], [0, 1, 2, 3], 4, "TP4 needs 4 cards")])
def test_card_guard_refuses(cards: List[int], allow: List[int], tp: int, msg: str) -> None:
    with pytest.raises(fr.GuardError, match=msg):
        fr.guard_cards(cards, allow, tp)


def test_module_lists_must_be_distinct_and_real() -> None:
    for bad in ("0,0", "8", "", "0,-1"):
        with pytest.raises(fr.GuardError):
            fr.parse_modules(bad)
    assert fr.parse_modules("3,1,0,2") == [3, 1, 0, 2]


def test_run_requires_cards_and_refuses_module_6(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        bf.main(["run", str(SPEC), "--allow-modules", "0,1,2,3", "--out-dir", str(tmp_path)])
    rc = bf.main(["run", str(SPEC), "--cards", "0,1,2,6", "--allow-modules", "0,1,2,3,6", "--out-dir", str(tmp_path)])
    assert rc == 2 and not any(tmp_path.iterdir())


def test_entry_points_come_from_a_byte_scan(tmp_path: Path) -> None:
    runner = _fake_runner(tmp_path, ["--engine-compile-json", "--tier2-parity"])
    assert fr.runner_entry_points(runner) == {"e2": True, "e3": True, "e4": False, "e5": False}
    assert fr.runner_entry_points(tmp_path / "missing") == {"e2": False, "e3": False, "e4": False, "e5": False}


def test_knob_mirror_matches_header_schema_and_docs() -> None:
    reg = fr.load_knob_registry()
    assert len(reg) == 10 and reg["read_slice_rows"] == fr.Knob("read_slice_rows", "prefill_interleave_slice",
                                                               "GatedShape", 256, 64, 4096)
    schema = json.loads((MODELS_DIR / "schema.json").read_text(encoding="utf-8"))
    knobs = schema["properties"]["autotune"]["properties"]["knobs"]["propertyNames"]["enum"]
    assert sorted(knobs) == sorted(reg)
    doc = (REPO / "SPEED_LEVERS.md").read_text(encoding="utf-8")
    section = doc[doc.find("## 11."):]
    assert section.startswith("## 11.") and all(f"`{name}`" in section for name in reg)


def test_gated_lines_and_tuned_args() -> None:
    reg = fr.load_knob_registry()
    spec = {"autotune": {"knobs": {"read_slice_rows": {"gated_candidates": [256, 1024]}, "max_seqs": {"value": 8}}}}
    assert fr.gated_candidate_lines(spec, reg) == ["read_slice_rows=256,1024"]
    with pytest.raises(ValueError, match="not in the registry"):
        fr.gated_candidate_lines({"autotune": {"knobs": {"kv_dtype": {"gated_candidates": [4]}}}}, reg)
    with pytest.raises(ValueError, match="outside"):
        fr.gated_candidate_lines({"autotune": {"knobs": {"draft_k": {"gated_candidates": [9]}}}}, reg)
    args = fr.tuned_args({"read_slice_rows": 1024, "max_seqs": 24, "draft_k": 2}, reg)
    assert args == ["MAX_SEQS=24", "--lever prefill_interleave_slice=1024"]


def test_find_cache_picks_the_newest_entry_for_this_copy(tmp_path: Path) -> None:
    root = tmp_path / "autotune" / "mimo-v2.6-flash"
    root.mkdir(parents=True)
    key = "model=mimo-v2.6-flash;weights=w;topology=tp4;cards={};fw=f;engine=e;elf=x;synapse=s"
    for name, cards, t in (("a", "0:s,1:s,2:s,3:s", 10), ("b", "0:s,1:s,2:s,3:s", 20), ("c", "4:s,5:s,6:s,7:s", 30)):
        (root / f"{name}.json").write_text(json.dumps({"schema": 1, "key_text": key.format(cards), "created_unix": t,
                                                       "knob.read_slice_rows": 1024}), encoding="utf-8")
    found = fr.find_cache(tmp_path / "autotune", "mimo-v2.6-flash", 4, [3, 2, 1, 0])
    assert found is not None and found["path"].endswith("b.json")
    assert fr.find_cache(tmp_path / "autotune", "mimo-v2.6-flash", 8, [0, 1, 2, 3]) is None


def test_comparator_gates_cosine_and_nan(tmp_path: Path) -> None:
    ref = _dump(tmp_path / "ref", [[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    same = _dump(tmp_path / "same", [[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    off = _dump(tmp_path / "off", [[1.0, 2.0, 3.0], [2.0, 1.0, -2.0]])
    nan = _dump(tmp_path / "nan", [[1.0, float("nan"), 3.0], [0.5, -1.0, 2.0]])
    assert all(r["ok"] for r in fr.compare_dumps(ref, same))
    assert [r["ok"] for r in fr.compare_dumps(ref, off)] == [True, False]
    assert fr.compare_dumps(ref, nan)[0]["nan"] is True
    bf16 = struct.unpack("<f", struct.pack("<I", 0x3F800000))[0]
    (tmp_path / "x.bin").write_bytes(struct.pack("<H", 0x3F80))
    assert fr.read_dump(tmp_path / "x.bin", "bf16") == [bf16] == [1.0]


def _receipt(tmp_path: Path) -> Path:
    path = tmp_path / "plan.json"
    entry = {"model_id": "mimo-v2.6-flash", "engine_compile": {"4": {"exit_code": 0, "report": _e2("mimo-v2.6-flash", 4)}}}
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def test_run_without_card_entry_points_is_honest(tmp_path: Path) -> None:
    runner = _fake_runner(tmp_path, [])
    rc = bf.main(["run", str(SPEC), "--cards", "0,1,2,3", "--allow-modules", "0,1,2,3", "--runner", str(runner),
                  "--plan-json", str(_receipt(tmp_path)), "--autotune-root", str(tmp_path / "none"),
                  "--out-dir", str(tmp_path / "out")])
    doc = json.loads((tmp_path / "out" / "mimo-v2.6-flash" / "run_report.json").read_text(encoding="utf-8"))
    status = {s["name"]: s["status"] for s in doc["stages"]}
    assert rc == 0 and doc["verdict"] == "INCOMPLETE"
    assert status == {"compile": "PASS", "card_gap": "BLOCKED", "tier2": "STUB", "tier1": "STUB",
                      "autotune": "STUB", "lanes": "BLOCKED"}
    tier1 = next(s for s in doc["stages"] if s["name"] == "tier1")
    assert tier1["data"]["full_weight_stream_ms"] == 1.0
    assert (tmp_path / "out" / "mimo-v2.6-flash" / "run_report.md").is_file()


LAYERS = [[1.0, 2.0], [3.0, 4.0]]


def _ranked(dirpath: Path, ranks: int) -> Path:
    """Candidate dumps the CPU comparator reads at TP > 1: <dir>/rank<r>/layer_<i>.bin for each rank."""
    for rank in range(ranks):
        _dump(dirpath / f"rank{rank}", LAYERS)
    return dirpath


def _cpu_tier2(tmp_path: Path, cards: str, cand: Path) -> Dict[str, Any]:
    ref = _dump(tmp_path / "ref", LAYERS)
    rc = bf.main(["run", str(SPEC), "--cards", cards, "--allow-modules", "0,1,2,3", "--runner",
                  str(_fake_runner(tmp_path, [])), "--ref-dir", str(ref), "--candidate-dir", str(cand),
                  "--out-dir", str(tmp_path / "out")])
    doc = json.loads((tmp_path / "out" / "mimo-v2.6-flash" / "run_report.json").read_text(encoding="utf-8"))
    return next(s for s in doc["stages"] if s["name"] == "tier2") | {"rc": rc}


def test_cpu_parity_needs_every_rank_of_the_selected_tp(tmp_path: Path) -> None:
    flat = _cpu_tier2(tmp_path / "flat", "0,1,2,3", _dump(tmp_path / "flat" / "cand", LAYERS))
    assert flat["status"] == "FAIL" and "rank0/layer_0.bin" in flat["detail"], "rankless dumps prove nothing at TP4"
    three = _cpu_tier2(tmp_path / "three", "0,1,2,3", _ranked(tmp_path / "three" / "cand", 3))
    assert three["status"] == "FAIL" and "rank 3 layer 0: no dump" in three["detail"], "rank 3 has no dumps"
    assert len(three["data"]["problems"]) == 2 and "parity" not in three["data"]
    full = _cpu_tier2(tmp_path / "full", "0,1,2,3", _ranked(tmp_path / "full" / "cand", 4))
    assert full["status"] == "PASS" and {(r["rank"], r["layer"]) for r in full["data"]["per_layer"]} == {
        (r, lay) for r in range(4) for lay in range(2)}
    assert full["data"]["parity"] == {"source": "cpu", "tp": 4, "layers": 2}
    one = _cpu_tier2(tmp_path / "one", "0", _dump(tmp_path / "one" / "cand", LAYERS))
    assert one["status"] == "PASS", "at TP1 the flat dump directory is rank 0"


def _window(start_h: float, end_h: float) -> str:
    """A card window from now + start_h hours to now + end_h hours, ISO 8601 with offsets."""
    now = datetime.now(timezone.utc)
    return f"{(now + timedelta(hours=start_h)).isoformat()}/{(now + timedelta(hours=end_h)).isoformat()}"


def _parity(ranks: int, layers: int, cosine: float = 0.99999) -> List[Dict[str, Any]]:
    return [{"rank": r, "layer": lay, "cosine": cosine} for r in range(ranks) for lay in range(layers)]


def _good_e3() -> Dict[str, Any]:
    return {"exit": 0, "doc": {"ok": True, "per_layer": _parity(4, 2)}}


def _trace(monkeypatch: pytest.MonkeyPatch, e2: Dict[str, Any], e3: Dict[str, Any],
           on_e4: Optional[Callable[[int], None]] = None) -> List[List[str]]:
    """Fakes run_runner: E2 and E3 answer as given, E4 passes (then on_e4(E4 calls so far)); the command trace."""
    calls: List[List[str]] = []

    def fake_run(cmd: List[str]) -> Dict[str, Any]:
        calls.append(cmd)
        if fr.ENTRY_FLAGS["e2"] in cmd:
            return e2
        if fr.ENTRY_FLAGS["e3"] in cmd:
            return e3
        if on_e4 is not None:
            on_e4(sum(fr.ENTRY_FLAGS["e4"] in c for c in calls))
        return {"exit": 0, "doc": {"lanes": {"1": {"tok_s": 30.0}}}}

    monkeypatch.setattr(fr, "run_runner", fake_run)
    return calls


def _card_run(tmp_path: Path, *extra: str, flags: Optional[List[str]] = None) -> Dict[str, Any]:
    """`run` with the entry points (default: all) and --execute on modules 0..3; the report with rc and statuses."""
    ref = _dump(tmp_path / "ref", [[1.0, 2.0], [3.0, 4.0]])
    runner = _fake_runner(tmp_path, list(fr.ENTRY_FLAGS.values()) if flags is None else flags)
    rc = bf.main(["run", str(SPEC), "--cards", "0,1,2,3", "--allow-modules", "0,1,2,3", "--runner", str(runner),
                  "--execute", "--pack-dir", str(tmp_path), "--ref-dir", str(ref), "--autotune-root",
                  str(tmp_path / "autotune"), "--out-dir", str(tmp_path / "out"), *extra])
    doc = json.loads((tmp_path / "out" / "mimo-v2.6-flash" / "run_report.json").read_text(encoding="utf-8"))
    return doc | {"rc": rc, "status": {s["name"]: s["status"] for s in doc["stages"]},
                  "detail": {s["name"]: s["detail"] for s in doc["stages"]}}


def _flags(calls: List[List[str]]) -> List[str]:
    return [next(f for f in fr.ENTRY_FLAGS.values() if f in c) for c in calls]


def _autotune_cache(tmp_path: Path) -> None:
    """One cache entry for mimo-v2.6-flash TP4 on modules 0..3, so the lane matrix adds the tuned config."""
    root = tmp_path / "autotune" / "mimo-v2.6-flash"
    root.mkdir(parents=True)
    key = "model=mimo-v2.6-flash;weights=w;topology=tp4;cards=0:s,1:s,2:s,3:s;fw=f;engine=e;elf=x;synapse=s"
    (root / "k.json").write_text(json.dumps({"schema": 1, "key_text": key, "created_unix": 1,
                                             "knob.read_slice_rows": 1024}), encoding="utf-8")


def test_run_with_entry_points_drives_the_runner_on_allowed_cards_only(tmp_path: Path,
                                                                       monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _trace(monkeypatch, {"exit": 0, "doc": _e2("mimo-v2.6-flash", 4)}, _good_e3())
    _autotune_cache(tmp_path)
    run = _card_run(tmp_path, "--card-window", _window(-1, 1))
    status = run["status"]
    assert run["rc"] == 0 and status["tier2"] == status["tier1"] == status["lanes"] == status["autotune"] == "PASS"
    card_calls = [c for c in calls if "--modules" in c]
    assert card_calls and all(c[c.index("--modules") + 1] == "0,1,2,3" for c in card_calls)
    assert any(fr.ENTRY_FLAGS["e5"] in c for c in calls), "the tuned lane config passes the cache with --knobs"


E2_OK = {"exit": 0, "doc": _e2("mimo-v2.6-flash", 4)}


@pytest.mark.parametrize("name,e2,e3,window,trace,why", [
    ("compile fails", {"exit": 1, "doc": _e2("mimo-v2.6-flash", 4) | {"ok": False, "errors": ["x"]}}, _good_e3(),
     (-1, 1), ["--engine-compile-json"], "compile stage must PASS"),
    ("E2 prints no JSON", {"exit": 0, "doc": None, "parse_error": "stdout is not JSON: Expecting value"}, _good_e3(),
     (-1, 1), ["--engine-compile-json"], "compile stage must PASS"),
    ("E2 exit 2 says ok", {"exit": 2, "doc": _e2("mimo-v2.6-flash", 4)}, _good_e3(), (-1, 1),
     ["--engine-compile-json"], "compile stage must PASS"),
    ("E3 empty per_layer", E2_OK, {"exit": 0, "doc": {"ok": True, "per_layer": []}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("E3 misses rank 3", E2_OK, {"exit": 0, "doc": {"ok": True, "per_layer": _parity(3, 2)}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("E3 NaN cosine", E2_OK, {"exit": 0, "doc": {"ok": True, "per_layer": _parity(4, 2, float("nan"))}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("E3 exit 1", E2_OK, {"exit": 1, "doc": {"ok": False, "per_layer": _parity(4, 2)}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("E3 cosine 5", E2_OK, {"exit": 0, "doc": {"ok": True, "per_layer": _parity(4, 2, 5.0)}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("E3 integer cosine past float range", E2_OK,
     {"exit": 0, "doc": {"ok": True, "per_layer": _parity(4, 2, 10 ** 400)}}, (-1, 1),
     ["--engine-compile-json", "--tier2-parity"], "tier2 parity must PASS"),
    ("window closed", E2_OK, _good_e3(), (-3, -1), ["--engine-compile-json"], "outside the card window"),
    ("window not open yet", E2_OK, _good_e3(), (1, 3), ["--engine-compile-json"], "outside the card window"),
    ("no window", E2_OK, _good_e3(), None, ["--engine-compile-json"], "no --card-window"),
])
def test_card_entry_points_need_every_prerequisite(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str,
                                                   e2: Dict[str, Any], e3: Dict[str, Any], window: Any,
                                                   trace: List[str], why: str) -> None:
    calls = _trace(monkeypatch, e2, e3)
    run = _card_run(tmp_path, *(["--card-window", _window(*window)] if window else []))
    assert _flags(calls) == trace, name
    assert fr.ENTRY_FLAGS["e4"] not in sum(calls, []), f"{name}: E4 must not run"
    assert run["status"]["tier1"] == run["status"]["lanes"] == "BLOCKED", name
    assert why in run["detail"]["tier1"] + run["detail"]["tier2"], (name, run["detail"])


def test_e2_diagnostics_stay_in_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _trace(monkeypatch, {"exit": 3, "doc": None, "parse_error": "stdout is not JSON: Expecting value",
                         "stderr_tail": "card error"}, _good_e3())
    run = _card_run(tmp_path, "--card-window", _window(-1, 1))
    compile_stage = next(s for s in run["stages"] if s["name"] == "compile")
    assert run["rc"] == 1 and compile_stage["status"] == "FAIL"
    assert compile_stage["data"]["exit"] == 3 and "not JSON" in compile_stage["data"]["parse_error"]
    assert compile_stage["data"]["stderr_tail"] == "card error"


class _Clock(datetime):
    """datetime whose now() runs `shift` ahead of the wall clock, so a card window can expire mid-run."""
    shift = timedelta(0)

    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
        return datetime.now(tz) + cls.shift


def test_window_is_rechecked_right_before_every_e4_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_Clock, "shift", timedelta(0))
    monkeypatch.setattr(fr, "datetime", _Clock)

    def expire_after_the_default_lanes(e4_calls: int) -> None:
        if e4_calls == 2:  # tier1, then the default lane config
            _Clock.shift = timedelta(hours=2)

    calls = _trace(monkeypatch, E2_OK, _good_e3(), expire_after_the_default_lanes)
    _autotune_cache(tmp_path)
    run = _card_run(tmp_path, "--card-window", _window(-1, 1))
    assert _flags(calls) == ["--engine-compile-json", "--tier2-parity", "--tier1-speed", "--tier1-speed"]
    assert not any(fr.ENTRY_FLAGS["e5"] in c for c in calls), "the tuned lane command must not start"
    lanes = next(s for s in run["stages"] if s["name"] == "lanes")
    assert lanes["status"] == "BLOCKED" and "outside the card window" in lanes["detail"]
    assert lanes["data"]["default"]["exit"] == 0 and "outside the card window" in lanes["data"]["skipped"]["tuned"]


@pytest.mark.parametrize("ranks", [0, 4])
def test_e4_needs_the_runners_own_e3_parity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ranks: int) -> None:
    """A TP4 CPU comparison, rankless (0) or complete (4), never licenses E4 on a runner without E3."""
    calls = _trace(monkeypatch, E2_OK, _good_e3())
    cand = _ranked(tmp_path / "cand", ranks) if ranks else _dump(tmp_path / "cand", LAYERS)
    run = _card_run(tmp_path, "--card-window", _window(-1, 1), "--candidate-dir", str(cand),
                    flags=[fr.ENTRY_FLAGS[k] for k in ("e2", "e4", "e5")])
    assert _flags(calls) == ["--engine-compile-json"], "no E3 in the runner means no E4 call"
    assert run["status"]["tier2"] == ("PASS" if ranks else "FAIL")
    assert run["status"]["tier1"] == run["status"]["lanes"] == "BLOCKED"
    why = "own E3 parity" if ranks else "tier2 parity must PASS"
    assert why in run["detail"]["tier1"], run["detail"]["tier1"]


def test_parity_problems_need_one_finite_result_per_rank_and_layer() -> None:
    assert fr.parity_problems(_parity(2, 2), 2, 2) == []
    assert fr.parity_problems([], 2, 2) and fr.parity_problems(None, 2, 2)
    assert fr.parity_problems(_parity(2, 1), 2, 2), "a missing layer fails"
    assert fr.parity_problems(_parity(2, 2) + [{"rank": 0, "layer": 0, "cosine": 1.0}], 2, 2), "a repeat fails"
    assert fr.parity_problems(_parity(2, 2) + [{"rank": 2, "layer": 0, "cosine": 1.0}], 2, 2), "an extra rank fails"
    assert fr.parity_problems(_parity(2, 2) + [{"rank": 10 ** 400, "layer": 0, "cosine": 1.0}], 2, 2)
    for bad in (float("inf"), float("nan"), 0.9, "0.99999", None, True, 5, 5.0, 1.0 + 1e-5, 10 ** 400, -(10 ** 400)):
        rows = _parity(2, 2)
        rows[3]["cosine"] = bad
        assert fr.parity_problems(rows, 2, 2), bad
    for edge in (1.0, 1.0 + 0.5 * fr.COSINE_ROUNDING, fr.COSINE_GATE, 1):
        assert fr.parity_problems(_parity(2, 2, edge), 2, 2) == [], edge
    rows = _parity(2, 2)
    rows[0]["nan"] = True
    assert fr.parity_problems(rows, 2, 2)
    assert fr.parity_problems([{"layer": 0, "cosine": 1.0}], 1, 1), "an entry without its rank fails"


def test_card_window_must_be_an_open_window_with_offsets() -> None:
    now = datetime(2026, 12, 16, 20, 30, tzinfo=timezone.utc)
    assert fr.card_window_problem("2026-12-16T15:00-05:00/2026-12-16T16:00-05:00", now) == ""
    for bad in (None, "", "2026-12-16T15:00/2026-12-16T16:00", "2026-12-16T16:00-05:00/2026-12-16T15:00-05:00",
                "tomorrow", "2026-12-16T15:00-05:00", "2026-12-16T13:00-05:00/2026-12-16T14:00-05:00"):
        assert fr.card_window_problem(bad, now), bad


@pytest.mark.parametrize("model_id", ["../escape", "/abs/path", "a/b", "..", ".hidden", "a\\b", "", "x" * 129])
def test_model_id_must_be_one_safe_path_component(tmp_path: Path, model_id: str) -> None:
    spec = json.loads(SPEC.read_text(encoding="utf-8")) | {"model_id": model_id}
    spec_path = tmp_path / "specs" / "spec.json"
    spec_path.parent.mkdir()
    spec_path.write_text(json.dumps(spec), encoding="utf-8")
    out = tmp_path / "work" / "out"
    rc = bf.main(["run", str(spec_path), "--cards", "0,1,2,3", "--allow-modules", "0,1,2,3", "--runner",
                  str(_fake_runner(tmp_path, [])), "--out-dir", str(out)])
    assert rc == 2 and not (tmp_path / "work").exists() and not (tmp_path / "abs").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fake_runner", "specs"]


def test_report_dir_symlink_out_of_the_out_dir_is_refused(tmp_path: Path) -> None:
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    (out / "mimo-v2.6-flash").symlink_to(elsewhere, target_is_directory=True)
    rc = bf.main(["run", str(SPEC), "--cards", "0,1,2,3", "--allow-modules", "0,1,2,3", "--runner",
                  str(_fake_runner(tmp_path, [])), "--out-dir", str(out)])
    assert rc == 2 and not any(elsewhere.iterdir())


def test_dumps_need_exact_lengths_and_a_known_dtype(tmp_path: Path) -> None:
    ref = _dump(tmp_path / "ref", [[1.0, 2.0, 3.0]])
    cand = _dump(tmp_path / "cand", [[1.0, 2.0, 3.0]])
    (cand / "layer_0.bin").write_bytes((cand / "layer_0.bin").read_bytes() + b"\x00\x00")
    rows = fr.compare_dumps(ref, cand)
    assert rows[0]["ok"] is False and "not a whole number" in rows[0]["why"]
    (ref / "manifest.json").write_text(json.dumps({"layers": 1, "dtype": "f16"}), encoding="utf-8")
    assert fr.compare_dumps(ref, ref)[0]["ok"] is False
    with pytest.raises(ValueError, match="unsupported dump dtype"):
        fr.read_dump(ref / "layer_0.bin", "f16")
