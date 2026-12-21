# SPDX-License-Identifier: Apache-2.0
"""Tests for tools/banz_card_gap.py: the honest per-model card gap and its forge hooks (B7, port plan V11-18)."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS_DIR))

import banz_card_gap as cg  # noqa: E402
import banz_forge as bf  # noqa: E402

MODELS_DIR = TOOLS_DIR.parent / "models"
NOT_RUNNING = ("deepseek_v4_engram", "diffusion_gemma", "ernie55_flash", "mimo_v26_flash", "minimax_m3", "qwen_engram")


def _load(name: str) -> Dict[str, Any]:
    return json.loads((MODELS_DIR / f"{name}.json").read_text(encoding="utf-8"))


def _e2_doc(model_id: str, tp: int, ok: bool, errors: List[str], unread: List[str],
            kernels: List[str]) -> Dict[str, Any]:
    """An E2 document as `banz_unified_runner --engine-compile-json` prints it (schema banz.engine_compile.v1)."""
    return {"schema": "banz.engine_compile.v1", "spec": "x.json", "model_id": model_id, "tp": tp, "rank": 0,
            "strict_spec": False, "ok": ok, "errors": errors, "unhandled_spec_keys": unread,
            "referenced_kernels": kernels, "missing_kernels": [], "pending_optional_kernels": [],
            "required_mme_shapes": [], "hbm": {"total_bytes": 1, "budget_bytes": 2, "fits": ok}, "sram": {},
            "ops": {}}


def _receipt(tmp_path: Path, model_id: str, reports: Dict[int, Dict[str, Any]]) -> Path:
    path = tmp_path / "plan.json"
    entry = {"model_id": model_id, "engine_compile": {
        str(tp): {"exit_code": 0 if doc["ok"] else 1, "report": doc} for tp, doc in reports.items()}}
    path.write_text(json.dumps([entry]), encoding="utf-8")
    return path


def test_compile_facts_read_the_e2_document() -> None:
    facts = cg.compile_facts_from_e2(_e2_doc("m", 4, False, ["tp 4 not supported"], ["a.b"], ["rms_norm_bf16"]))
    assert (facts.ok, facts.errors, facts.unhandled_spec_keys, facts.hbm_fits) == (
        False, ["tp 4 not supported"], ["a.b"], False)
    with pytest.raises(ValueError, match="engine compile report"):
        cg.compile_facts_from_e2({"schema": "other", "ok": True})


def test_receipt_compile_report_drives_the_gap(tmp_path: Path) -> None:
    receipt = _receipt(tmp_path, "minimax-m3", {
        8: _e2_doc("minimax-m3", 8, True, [], ["dimensions.ffn.moe.x", "decode_loop.y"], ["rms_norm_bf16"]),
        4: _e2_doc("minimax-m3", 4, False, ["TP 4 not in supported_tp"], [], [])})
    gap8 = cg.card_gap(_load("minimax_m3"), 8, bf, cg.GapInputs(plan_receipt=receipt))
    assert [k.name for k in gap8.kernels] == ["rms_norm_bf16"]
    lines = cg.format_card_gap(gap8.to_dict())
    assert "  [SPEC KEY NOT READ] dimensions.ffn.moe.x (engine compile report)" in lines
    lines4 = cg.format_card_gap(cg.card_gap(_load("minimax_m3"), 4, bf, cg.GapInputs(plan_receipt=receipt)).to_dict())
    assert "  [COMPILE ERROR] TP 4 not in supported_tp" in lines4
    assert any(line.startswith("  [HBM]") for line in lines4)


def test_compile_json_must_describe_this_model_and_tp(tmp_path: Path) -> None:
    doc = tmp_path / "e2.json"
    doc.write_text(json.dumps(_e2_doc("glm-5.3-flash", 4, True, [], [], [])), encoding="utf-8")
    with pytest.raises(ValueError, match="not minimax-m3 TP8"):
        cg.card_gap(_load("minimax_m3"), 8, bf, cg.GapInputs(compile_json=doc))


def test_no_compile_report_is_said_not_hidden() -> None:
    gap = cg.card_gap(_load("minimax_m3"), 8, bf).to_dict()
    assert gap["compile"]["ok"] is None
    assert any(line.startswith("  [NO COMPILE REPORT]") for line in cg.format_card_gap(gap))


def test_hf_keys_not_in_spec_is_a_lower_bound() -> None:
    hf = {"text_config": {"hidden_size": 5120, "compress_ratios": [0, 2, 1], "o_groups": 8, "use_cache": True}}
    spec = {"architecture": {"hidden_size": 5120}, "dimensions": {"moe": {"top_k": 8}}}
    assert cg.hf_keys_not_in_spec(hf, spec) == ["compress_ratios"]


def test_hf_needs_name_the_work_and_size_it() -> None:
    gap = cg.CardGap("m", 4, "banz_unified_runner", False, None, ["compress_ratios", "compress_rope_theta",
                     "engram_vocab_size", "engram_num_embeddings", "brand_new_key"], [], [])
    needs = {n["need"]: n for n in gap.hf_needs()}
    engram = next(n for n in needs.values() if "engram" in n["need"])
    assert engram["keys"] == ["engram_vocab_size", "engram_num_embeddings"] and engram["loc"] == 40
    assert any(n["keys"] == ["brand_new_key"] and n["basis"] == "unknown" for n in needs.values())
    assert gap.loc_total() == 520 + 20 + 40
    lines = cg.format_card_gap(gap.to_dict())
    assert any(line.startswith("  [HF NOT IN SPEC] compress_ratios:") for line in lines)


def test_kernel_arg_count_reads_main_signature() -> None:
    src = "void main(tensor a,\n tensor b, float scale, int mode) { }"
    assert cg.kernel_arg_count(src) == 4
    assert cg.kernel_arg_count("int helper(void) { return 0; }") == 0


def test_kernel_status_marks_elf_and_binder(tmp_path: Path) -> None:
    src = tmp_path / "kernels" / "src"
    src.mkdir(parents=True)
    (src / "k_one.c").write_text("void main(tensor x, tensor y) {}", encoding="utf-8")
    elf = tmp_path / "elf"
    elf.mkdir()
    (elf / "k_one.o").write_bytes(b"\x7fELF")
    eng = tmp_path / "engine_src"
    eng.mkdir()
    rows = cg.kernel_status(["k_one", "k_two"], elf, (src,), eng)
    assert [(r.name, bool(r.source), r.elf, r.args, r.bound) for r in rows] == [
        ("k_one", True, True, 2, False), ("k_two", False, False, 0, False)]
    (eng / "tpc_arg_bind_attention.cpp").write_text('bind("k_one", ...);', encoding="utf-8")
    assert not cg.kernel_status(["k_one"], elf, (src,), eng)[0].bound, "a bare literal is not a registration"
    (eng / "tpc_arg_bind_attention.cpp").write_text(
        'void register_attention_rules(Table& t) {\n    t["k_one"] = rule_one;\n}\n', encoding="utf-8")
    row = cg.kernel_status(["k_one"], elf, (src,), eng)[0]
    assert row.ready() and row.binder == "tpc_arg_bind_attention.cpp"


BINDER_FIXTURE = """// t["k_comment"] = rule_x;
/* void register_core_rules(Table& t) { t["k_block"] = rule_y; } */
static const char* kNote = "t[\\"k_escaped\\"] = rule_z;";
void helper(Table& t) { log("k_two"); t["k_helper"] = rule_h; }
void register_core_rules(Table& t) {
    t["k_one"] = rule_one;  // t["k_tail"] = rule_t;
    const char* brace = "}";
    t["k_after_brace"] = rule_b;
    if (t["k_compare"] == nullptr) {}
}
void register_unused_rules(Table& t) { t["k_unused"] = rule_u; }
"""


def test_binder_inventory_counts_registrations_only(tmp_path: Path) -> None:
    (tmp_path / "tpc_arg_bind_core.cpp").write_text(BINDER_FIXTURE, encoding="utf-8")
    (tmp_path / "unrelated.cpp").write_text('void register_x_rules(Table& t) { t["k_other"] = r; }', encoding="utf-8")
    assert cg.binder_inventory(tmp_path) == {
        "k_one": "tpc_arg_bind_core.cpp", "k_after_brace": "tpc_arg_bind_core.cpp",
        "k_unused": "tpc_arg_bind_core.cpp"}
    (tmp_path / cg.BINDER_TABLE_FILE).write_text(
        "const Map& rule_table() {\n    register_core_rules(t);\n    // register_unused_rules(t);\n}\n",
        encoding="utf-8")
    assert set(cg.binder_inventory(tmp_path)) == {"k_one", "k_after_brace"}, "rule_table() must call the function"


def test_repo_binder_inventory_is_the_rule_table() -> None:
    inventory = cg.binder_inventory(TOOLS_DIR.parent / "engine" / "src")
    assert len(inventory) >= 25, inventory
    assert inventory["rms_norm_bf16"] == "tpc_arg_bind_core.cpp"
    assert inventory["mla_dsa_attn_decode_bf16"] == "tpc_arg_bind_attention.cpp"
    assert {"argmax_finish_i32", "kda_recurrent"} <= set(inventory)


@pytest.mark.parametrize("name,tp,runner", [
    ("glm53_flash", 4, "banz_glm53_runner"), ("qwen4_35b_a3b", 1, "banz_qwen4_runner"),
    ("qwen4_35b_a3b", 2, "banz_qwen4_tp_runner")])
def test_dedicated_runner_models_are_card_ready(name: str, tp: int, runner: str) -> None:
    gap = cg.card_gap(_load(name), tp, bf)
    assert gap.card_ready and gap.runner == runner and gap.features == [] and gap.loc_total() == 0
    basis = gap.to_dict()["card_basis"]
    assert basis.startswith(f"dedicated runner {runner}, selected by model identity"), basis
    assert f"  [BASIS] {basis}" in cg.format_card_gap(gap.to_dict())


@pytest.mark.parametrize("name", NOT_RUNNING)
def test_spec_path_models_are_not_card_ready_and_say_why(name: str) -> None:
    spec = _load(name)
    tp = int(spec["sharding"]["default_tp"])
    gap = cg.card_gap(spec, tp, bf).to_dict()
    assert gap["card_ready"] is False and gap["runner"] == bf.UNIFIED_RUNNER_NAME
    assert gap["card_basis"].startswith("spec path (banz_unified_runner)")
    keys = {f["key"] for f in gap["features"]}
    assert {"live_step_driver", "paged_kv", "decode_loop"} <= keys
    assert "weight_upload" not in keys  # B8's uploader is in the repo since 12-16 (weight_upload.hpp upload_rank)
    assert ("collective_binding" in keys) == (tp >= 2)
    # Since B8's binder rules landed (12-16) some kernels of these models are bound; the count must name the rest.
    unbound = [k["name"] for k in gap["kernels"] if not k["bound"]]
    assert gap["kernels"] and gap["kernels_unbound"] == len(unbound), unbound
    assert gap["binder_loc"] > 0 and gap["loc_total"] > gap["binder_loc"]


def test_features_drop_out_once_their_code_lands(tmp_path: Path) -> None:
    probe = cg.Feature("demo", "need", "evidence", "owner", 10, "judgement: test",
                       ("engine/src/demo.cpp", r"\bbool\s+run_demo\s*\("))
    assert not cg.feature_landed(probe, tmp_path)
    (tmp_path / "engine" / "src").mkdir(parents=True)
    (tmp_path / "engine" / "src" / "demo.cpp").write_text("bool other() { return true; }\n", encoding="utf-8")
    assert not cg.feature_landed(probe, tmp_path)
    (tmp_path / "engine" / "src" / "demo.cpp").write_text("bool run_demo() { return true; }\n", encoding="utf-8")
    assert cg.feature_landed(probe, tmp_path)
    assert not cg.feature_landed(cg.Feature("plain", "n", "e", "o", 1, "judgement: x"), tmp_path)
    keys = {f.key for f in cg.features_for(_load("minimax_m3"), 8, root=tmp_path)}
    assert "weight_upload" in keys  # a tree without the uploader still needs it


def test_conditional_features_follow_the_spec() -> None:
    keys = {f.key for f in cg.features_for(_load("diffusion_gemma"), 1)}
    assert "block_diffusion_loop" in keys and "collective_binding" not in keys
    assert "recurrent_state" in {f.key for f in cg.features_for(_load("qwen_engram"), 2)}
    assert "fp8_fnuz_rebias" in {f.key for f in cg.features_for(_load("minimax_m3"), 8)}


def test_format_lines_lead_with_the_card_answer() -> None:
    gap = cg.card_gap(_load("minimax_m3"), 8, bf)
    lines = cg.format_card_gap(gap.to_dict())
    assert lines[0].startswith("--- Card Gap (minimax-m3, TP8): NOT CARD READY")
    assert any("live_step_driver" in line for line in lines)


def test_forge_kernel_gap_reports_card_readiness_honestly() -> None:
    gap = bf.compute_kernel_gap_diff(_load("minimax_m3"))
    assert gap["missing_count"] == 0 and gap["card_ready"] is False
    assert gap["card_gap"]["features"], "a not-ready model must list what it still needs"
    assert bf.compute_kernel_gap_diff(_load("glm53_flash"))["card_ready"] is True


def test_forge_card_gap_subcommand_json(capsys: pytest.CaptureFixture[str]) -> None:
    rc = bf.main(["card-gap", str(MODELS_DIR / "mimo_v26_flash.json"), "--tp", "4", "--json"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out[0]["model_id"] == "mimo-v2.6-flash" and out[0]["card_ready"] is False


def test_forge_card_gap_refuses_one_report_for_many_specs(tmp_path: Path) -> None:
    doc = tmp_path / "e2.json"
    doc.write_text(json.dumps(_e2_doc("mimo-v2.6-flash", 4, True, [], [], [])), encoding="utf-8")
    specs = [str(MODELS_DIR / "mimo_v26_flash.json"), str(MODELS_DIR / "minimax_m3.json")]
    assert bf.main(["card-gap", *specs, "--compile-json", str(doc)]) == 2
