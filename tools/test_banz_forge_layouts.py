#!/usr/bin/env python3
"""Tests for tools/banz_forge_layouts.py and its thin hooks in tools/banz_forge.py, on the real DeepSeek V4.1
Flash 1214 config.json and safetensors index (read only) plus synthetic configs for the paths that must not move.
Gaudi host, CPU only:
  nice -n 10 taskset -c 32-35,104-107 python3 -m pytest tools/test_banz_forge_layouts.py"""
from __future__ import annotations

import difflib
import json
import os
import re
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402
import banz_forge_layouts as fl  # noqa: E402

MODEL_DIR = Path(os.environ.get("DSV41_MODEL_DIR", "/mnt/data2/models/DeepSeek-V4.1-Flash-1214"))
LIVE_FORGE = Path(os.environ.get("BANZ_LIVE_FORGE", "/mnt/fastmodels/banz-f1/tools/banz_forge.py"))
RUNNER_BIN = Path(os.environ.get("BANZ_UNIFIED_RUNNER_BIN", str(TOOLS_DIR.parent / "build" / "bin" / "banz_unified_runner")))
PATCH = TOOLS_DIR / "banz_forge_layouts.patch"
VISION = ["vision.", "aligner.", "image_"]


@pytest.fixture(scope="module")
def cfg() -> dict[str, Any]:
    return json.loads((MODEL_DIR / "config.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def widx() -> dict[str, Any]:
    return json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def spec(cfg: dict[str, Any], widx: dict[str, Any]) -> dict[str, Any]:
    out, family = bf.build_model_spec(str(MODEL_DIR), cfg, widx)
    assert family == "deepseek_v4"
    return out


def test_fp4_experts_detected_beside_fp8_dense(spec: dict[str, Any]) -> None:
    assert spec["dimensions"]["ffn"]["moe"]["expert_weight_dtype"] == "FP4_E2M1"
    assert spec["hf_reference"]["quantization"] == "fp8_e4m3_block32_dynamic_act_experts_fp4_e2m1_ue8m0"
    assert spec["family"] == "mla_dsa_mhc_engram_fp4_moe" and "moe_experts" not in spec["primitives"]
    gap = bf.compute_kernel_gap_diff(spec)
    rows = {row["op"]: row["kernel"] for row in gap["covered"] + gap["pending"] + gap["missing"]}
    assert rows["mxfp4_weight_unpack"] == "banz_mxfp4_weight_unpack_sram.c" and gap["missing_count"] == 0


def test_expert_overlay_leaves_other_configs_alone() -> None:
    cases = (
        ({"quant_method": "fp8", "weight_block_size": [128, 128], "activation_scheme": "dynamic"},
         ("fp8_e4m3_block128_dynamic_act", "F8_E4M3")),
        ({"quant_method": "mxfp4"}, ("fp4_e2m1_experts_fp8_dense", "FP4_E2M1")),
        (None, ("bf16", "BF16")),
    )
    for qcfg, want in cases:
        root = {"quantization_config": qcfg} if qcfg else {}
        assert bf._detect_quantization(root, {}, []) == want
        assert fl.expert_dtype_overlay(root, {}, want) == want
    fp4 = {"quantization_config": {"quant_method": "fp8", "expert_dtype": "fp4"}}
    assert fl.expert_dtype_overlay(fp4, {}, ("fp8_e4m3", "F8_E4M3")) == ("fp8_e4m3_experts_fp4_e2m1", "FP4_E2M1")


def test_router_score_function_kept(spec: dict[str, Any]) -> None:
    moe = spec["dimensions"]["ffn"]["moe"]
    assert moe["scoring_func"] == "sqrtsoftplus" and moe["routed_scaling_factor"] == 1.5
    assert moe["n_routed_experts"] == 384 and moe["num_experts_per_tok"] == 6
    assert spec["dimensions"]["ffn"]["dense_intermediate_size"] == 2304


def test_latent_kv_head_is_absorbed_mla(spec: dict[str, Any]) -> None:
    att = spec["dimensions"]["attention"]
    assert att["kind"] == "MLA_DSA" and att["num_key_value_heads"] == 1
    assert (att["kv_lora_rank"], att["qk_nope_head_dim"], att["qk_rope_head_dim"], att["v_head_dim"]) == (512, 448, 64, 512)
    assert att["rope"] == {"enabled": True, "rotary_dim": 64, "interleaved": True, "theta": 10000.0,
                           "output_inverse": True,  # test_latent_kv_reaches_the_engine_spec
                           "sparse_layers": att["rope"]["sparse_layers"]}  # values: test_sink_and_sparse_rope_...
    assert att["sparse_indexer"]["kpool"] == 2 and att["sparse_indexer"]["topk_tokens"] == 512
    assert spec["dimensions"]["norm"]["qk_norm"] is False and spec["dimensions"]["norm"]["qk_norm_type"] == "none"
    assert spec["primitives"]["token_mixer"] == ["Attention(MLA)", "Attention(Sliding)", "Attention(DSA)"]
    assert spec["architecture"]["bos_token_id"] == 0


def test_compressed_kv_layout_and_window_only_layers(spec: dict[str, Any], cfg: dict[str, Any]) -> None:
    lay = spec["deepseek_v41"]["layers"]
    assert lay["compress_ratios"] == cfg["text_config"]["compress_ratios"] and lay["n_mtp_layers"] == 3
    assert lay["kv_source_layers"] == [2, 8, 14, 20] and lay["index_source_layers"] == [2, 8, 14, 20, 24, 28, 32, 36]
    assert spec["layer_schedule"]["kv_source_layers"] == [2, 8, 14, 20]  # read by the engine parser
    assert spec["layer_schedule"]["compress_ratios"] == lay["compress_ratios"][:40] == [0, 0] + [2] * 18 + [1] * 20
    assert lay["window_only_attention_layers"] == [0, 1, 40, 41, 42]
    assert lay["window_only_cache_layers"] == [i for i in range(43) if i not in (2, 8, 14, 20)]
    assert (lay["kv_owner"]["3"], lay["kv_owner"]["21"], lay["kv_owner"]["39"]) == (2, 20, 20) and "1" not in lay["kv_owner"]
    assert (lay["index_owner"]["21"], lay["index_owner"]["25"], lay["index_owner"]["39"]) == (20, 24, 36)
    assert lay["candidate_source_layer"] == 20 and lay["candidate_reader_layers"] == [24, 28, 32, 36]
    ladder = spec["deepseek_v41"]["yoco_ladder"]
    assert ladder["enabled"] is False and ladder["full_rows_through_layer"] == 20
    assert ladder["exact_rows"]["39"] == 128 and ladder["exact_rows"]["21"] == 128 + 127 * 18
    sched = spec["layer_schedule"]
    assert sched["sliding_attention_layers"] == [0, 1] and sched["sparse_attention_layers"] == list(range(2, 40))


def test_inconsistent_layer_sources_are_refused() -> None:
    text = {"num_hidden_layers": 3, "compress_ratios": [2, 2, 0], "kv_source_layer_ids": [1], "num_key_value_heads": 1}
    with pytest.raises(ValueError, match="layer 0"):
        fl.layer_roles(text)


def test_four_bit_kv_pools(spec: dict[str, Any]) -> None:
    pools = spec["deepseek_v41"]["kv_pools"]
    assert pools["value_bits"] == 4 and pools["replicated_cp_attention_copy"] is False
    assert (pools["window"]["layers"], pools["window"]["bytes_per_slot"]) == (43, 288)
    assert (pools["compressed"]["entries_per_token"], pools["compressed"]["bytes_per_entry"]) == (2.5, 288)
    assert (pools["index_keys"]["entries_per_token"], pools["index_keys"]["bytes_per_entry"]) == (2.5, 68)
    assert pools["compressed"]["lossless"] is True and pools["window"]["default"] in fl.FOUR_BIT_FORMATS
    assert "cp_degrees" not in spec["context_regimes"]["long"]


def test_engram_and_dspark_come_from_config_keys(spec: dict[str, Any]) -> None:
    eng = spec["dimensions"]["engram_host_prefetch"]
    got = (eng["layers"], eng["max_ngram"], eng["num_heads"], eng["head_dim"], eng["hash_cols"], eng["packed_row_bytes"])
    assert got == ([1, 14], 4, 8, 256, 24, 264) and "engram.embed" in eng["host_tensor_patterns"]
    ds = spec["deepseek_v41"]
    assert ds["engram"]["num_embeddings"] == [384006168, 384016682] and ds["engram"]["host_table"]["shared_per_host"]
    assert ds["engram"]["host_table"]["dir"] == "/mnt/data1/banz-packs/deepseek_v4_1_flash_1214_engram"
    sp = spec["decode_loop"]["speculation"]
    assert "dspark" in sp["supported_drafters"] and sp["drafter_block_sizes"] == {"dspark": 5}
    assert ds["dspark"]["target_layers"] == [37, 38, 39] and ds["dspark"]["n_activated_experts"] == 3
    assert ds["experts"] == {"storage": "fp4_e2m1", "test_only_storage": ["fp8_e4m3_expanded"],
                             "routed": {"layers": 384, "mtp": 128}}
    assert ds["ep_layouts"]["ep4"]["backbone_local"] == 96 and ds["ep_layouts"]["ep8"]["mtp_local"] == 16


def test_vision_config_detected(spec: dict[str, Any], widx: dict[str, Any]) -> None:
    vis = spec["vision"]
    dims = (vis["layers"], vis["dim"], vis["heads"], vis["inter"], vis["patch"], vis["merge"], vis["rope_theta"])
    assert dims == (32, 1024, 16, 2816, 14, 3, 10000.0) and vis["lm_dim"] == 5120
    assert (vis["image_token_id"], vis["max_image_tokens"], vis["min_pixels"]) == (129264, 1024, 295936)
    names = [n for n in widx["weight_map"] if n.startswith(tuple(VISION))]
    assert vis["tensor_prefixes"] == VISION and vis["tensor_count"] == len(names) == 266
    assert vis["vl_routing_bias_tensors"] == 43 and spec["hf_reference"]["multimodal_vision"] is True
    assert (vis["sidecar_dir"], vis["sidecar_gib"]) == ("vision", 0.9)  # 970,536,960 BF16 bytes, whole per card
    rules = spec["sharding"]["rules"]
    assert rules["exclude_patterns"] == VISION and "optional_text_only_excludes" not in rules
    flat = [p for key in ("column_parallel", "row_parallel", "replicated") for p in rules[key]]
    assert not [p for p in flat if p in ("attn.wqkv", "mlp.w1", "attn.wo.weight", "mlp.w2", "attn.wo.bias",
                                         "patch_embed", "aligner.", "image_")], "the rank files hold no vision tensor"


def test_rules_send_the_vision_encoder_to_the_sidecar_and_keep_bias_vl(spec: dict[str, Any], widx: dict[str, Any]) -> None:
    import banz_dsv41_pack as pk

    rules = pk.compile_rules(spec)
    cats = {name: pk.classify(name, rules) for name in widx["weight_map"]}
    assert [n for n, c in cats.items() if c == "sidecar"] == [n for n in cats if n.startswith(tuple(VISION))]
    assert sum(c == "sidecar" for c in cats.values()) == 266
    assert [cats[n] for n in cats if n.endswith(".bias_vl")] == ["replicated"] * 43


def test_tp4_fits_on_measured_weights(spec: dict[str, Any]) -> None:
    """Rank files are text only, with wo_a in BF16 for the engine's grouped output (convert.py's exact dequant): TP4
    73.54 GiB per card, B3's 73.23 plus 0.34 for BF16 wo_a less 0.03 for the split indexer."""
    sh = spec["sharding"]
    assert sh["supported_tp"] == [4, 8] and sh["default_tp"] == 4 and sh["ep_mode"] == "ep_local_experts"
    assert sh["weights_source"] == "shard_headers" and "topology" not in sh
    assert 73.5 < sh["hbm_per_rank_gib"]["4"] < 73.6 and 37.9 < sh["hbm_per_rank_gib"]["8"] < 38.1


def test_config_estimate_leaves_host_tables_out(cfg: dict[str, Any], widx: dict[str, Any]) -> None:
    text = cfg["text_config"]
    host = fl.host_table_bytes(text, {"enabled": True, "packed_row_bytes": 264})
    assert host == (384006168 + 384016682) * 264
    per_rank = fl.estimate_rank_bytes(int(widx["metadata"]["total_size"]), host, text, 4)
    assert 70 * fl.GIB < per_rank < 76 * fl.GIB, "the 189 GiB engram tables are host RAM, not HBM"


def test_deploy_layouts_and_module6_guard(spec: dict[str, Any]) -> None:
    lays = {lay["name"]: lay for lay in spec["sharding"]["deploy_layouts"]}
    assert lays["tp4"] == {"name": "tp4", "dp": 1, "tp": 4, "modules": [[0, 1, 2, 3]], "needs_owner_card6": False}
    assert lays["dp2_tp4"]["modules"] == [[0, 1, 2, 3], [4, 5, 6, 7]] and lays["dp2_tp4"]["needs_owner_card6"]
    assert lays["tp8"]["modules"] == [list(range(8))] and lays["tp8"]["needs_owner_card6"]
    fl.check_modules([0, 1, 2, 3], {})
    for env in ({}, {"OWNER_FREED_CARD6": "yes"}, {"BANZ_ALLOW_MODULE_6": "1"}):
        with pytest.raises(ValueError, match="module 6"):
            fl.check_modules([4, 5, 6, 7], env)
    fl.check_modules([4, 5, 6, 7], {"OWNER_FREED_CARD6": "yes", "BANZ_ALLOW_MODULE_6": "1"})
    assert fl.default_modules(spec, 4, {}) == "0,1,2,3" and fl.default_modules(spec, 8, {}) == ""
    assert fl.default_modules({"sharding": {}}, 4, {}) == ""


def test_turbo_plan_tp4(spec: dict[str, Any], widx: dict[str, Any]) -> None:
    plan = bf.build_turbo_plan(spec, tp=4, weight_index=widx)
    t1, t2 = plan["tier1_synthetic_2layer"], plan["tier2_real_weight_parity_l0_l1"]
    assert t1["representative_layers"] == [2, 3]
    assert t1["full_model_hbm_per_rank_gib"] == spec["sharding"]["hbm_per_rank_gib"]["4"]
    assert t2["layers_loaded"] == [0, 1, 2, 3]
    wmap = widx["weight_map"]
    assert {wmap[n] for n in ("embed.weight", "head.weight", "norm.weight")} <= set(t2["required_shards"])
    assert t2["host_tables"] == ["layers.1.engram.embed.scale", "layers.1.engram.embed.weight"]
    assert "model-00048-of-00048.safetensors" not in t2["required_shards"]
    tier3 = " ".join(plan["tier3_resident_hot_reload_checklist"])
    assert "modules 0,1,2,3" in tier3 and not re.search(r"modules [0-9,]*6", tier3)


def test_tier3_never_names_card6_for_other_models() -> None:
    other = {"model_id": "m", "family": "f", "architecture": {"num_hidden_layers": 2, "hidden_size": 128, "vocab_size": 256},
             "dimensions": {}, "layer_schedule": {}, "sharding": {"supported_tp": [4], "default_tp": 4}}
    tier3 = " ".join(bf.build_turbo_plan(other, tp=4)["tier3_resident_hot_reload_checklist"])
    assert "4,5,6,7" not in tier3 and "OWNER_FREED_CARD6=yes" in tier3


def test_deploy_wrapper_defaults_to_cards_0_to_3(spec: dict[str, Any]) -> None:
    text = bf.recommend_lever_profile(spec, tp=4)["deploy_wrapper_sh"]
    assert "_MODULES:-0,1,2,3}" in text
    guards = [line for line in text.splitlines() if "BANZ_ALLOW_MODULE_6:-0" in line]
    assert guards and all('"${OWNER_FREED_CARD6:-no}" != "yes"' in line for line in guards)


def test_wrapper_hardening_is_idempotent() -> None:
    v1 = 'if [ "${MOD}" = "6" ] && [ "${BANZ_ALLOW_MODULE_6:-0}" != "1" ]; then\n  echo "set BANZ_ALLOW_MODULE_6=1 to override."\n'
    once = fl.harden_wrapper(v1)
    assert fl.harden_wrapper(once) == once and once.count("OWNER_FREED_CARD6") == 2


def _pack_dirs(wrapper: str) -> list[str]:
    return [line.split()[1] for line in wrapper.splitlines() if line.strip().startswith("--pack-dir ")]


def test_deploy_wrapper_reads_the_pack_where_it_is_written(spec: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    """The packs and the engram table are written under PACKS_ROOT (/mnt/data1 since 12-16), and the server never hands
    its --weights to the runner, so the wrapper's --pack-dir is the pack the runner reads. V1 keeps its root."""
    text = bf.recommend_lever_profile(spec, tp=4)["deploy_wrapper_sh"]
    assert _pack_dirs(text) == [f"{fl.PACKS_ROOT}/deepseek_v4_1_flash_1214_tp4"]
    assert fl.finish_wrapper(text, spec) == text
    monkeypatch.setenv("BANZ_FORGE_LAYOUTS", "0")
    v1 = bf.recommend_lever_profile(spec, tp=4)["deploy_wrapper_sh"]
    assert _pack_dirs(v1) == [f"{fl.V1_PACKS_ROOT}/deepseek_v4_1_flash_1214_tp4"]


def test_wrapper_pack_root_refuses_text_it_cannot_place(spec: dict[str, Any]) -> None:
    line = f"  --pack-dir {fl.V1_PACKS_ROOT}/m_tp4 \\\n"
    assert fl.finish_wrapper(line, {"model_id": "m"}) == line  # not a model this module lays out
    for text in ("exec runner \\\n", line + line):
        with pytest.raises(ValueError, match="--pack-dir"):
            fl.finish_wrapper(text, spec)


def test_engine_spec_and_layouts_doc_round_trip(spec: dict[str, Any], tmp_path: Path) -> None:
    out = tmp_path / "models" / "m.json"
    engine = fl.split_to_layouts_file(spec, out)
    out.write_text(json.dumps(engine), encoding="utf-8")
    assert fl.layouts_path(out) == tmp_path / "models" / "layouts" / "m.json"
    for key in ("deepseek_v41", "vision", "runner_levers"):
        assert key not in engine, key
    assert "deploy_layouts" not in engine["sharding"] and "drafter_block_sizes" not in engine["decode_loop"]["speculation"]
    assert fl.load_spec(out) == spec and list((tmp_path / "models").glob("*.json")) == [out]


def _engine_compile(spec_path: Path, tp: int, strict: bool = True) -> tuple[int, dict[str, Any]]:
    if not RUNNER_BIN.is_file():
        pytest.fail(f"no banz_unified_runner with --engine-compile-json at {RUNNER_BIN}; set BANZ_UNIFIED_RUNNER_BIN")
    cmd = [str(RUNNER_BIN), "--engine-compile-json", "--model-spec", str(spec_path), "--tp", str(tp)]
    proc = subprocess.run(cmd + (["--strict-spec"] if strict else []), capture_output=True, text=True, check=False,
                          timeout=600)
    try:
        return proc.returncode, json.loads(proc.stdout)
    except json.JSONDecodeError:
        pytest.fail(f"rc={proc.returncode}, stdout is not one JSON document: {proc.stdout[:300]} {proc.stderr[:300]}")


@pytest.mark.parametrize("tp", [4, 8])
def test_engine_compiles_the_forge_spec_with_zero_unread_keys(spec: dict[str, Any], tmp_path: Path, tp: int) -> None:
    out = tmp_path / "models" / "deepseek_v4_1_flash_1214.json"
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps(fl.split_to_layouts_file(spec, out), indent=2) + "\n", encoding="utf-8")
    rc, doc = _engine_compile(out, tp)
    assert (rc, doc["ok"], doc["errors"], doc["unhandled_spec_keys"]) == (0, True, [], []), doc
    assert doc["tp"] == tp and doc["strict_spec"] is True and doc["hbm"]["fits"] is True and doc["missing_kernels"] == []


def _has_path(doc: dict[str, Any], dotted: str) -> bool:
    node: Any = doc
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            return False
        node = node[key]
    return True


def _skipped_by_parser(path: str, unread: list[str]) -> bool:
    """E2 names an unread object once by its own path, or each member of an unread map."""
    return any(u == path or u.startswith(path + ".") or path.startswith(u + ".") for u in unread)


def test_grouped_output_reaches_the_engine_spec(spec: dict[str, Any]) -> None:
    """Plan F-2 item 1: the engine lowers dimensions.attention.o_groups, o_lora_rank and o_act_quant (model.py wo_a,
    wo_b and act_quant of o, fp8_block_size 32 with ue8m0 scales)."""
    att = spec["dimensions"]["attention"]
    assert (att["o_groups"], att["o_lora_rank"]) == (8, 1024)
    assert att["o_act_quant"] == {"dtype": "fp8_e4m3", "block_size": 32, "scale_fmt": "ue8m0"}
    assert fl.grouped_output({}, {}) == {}
    assert fl.grouped_output({"o_lora_rank": 64, "o_groups": 2}, {}) == {"o_groups": 2, "o_lora_rank": 64}
    fp8 = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    assert fl.grouped_output({"o_lora_rank": 64}, fp8)["o_act_quant"] == {"dtype": "fp8_e4m3", "block_size": 128,
                                                                          "scale_fmt": "fp32"}


def test_latent_kv_reaches_the_engine_spec(spec: dict[str, Any]) -> None:
    """Plan F-2 items 3 and 4: the engine lowers dimensions.attention.latent_kv (K = V = the normed wkv row with RoPE on
    its tail, no kv_b; model.py:644-645, :704-707), kv_act_quant (the window KV fake quant, :708, with the
    checkpoint's FP8 block and scale format, the same as o's) and rope.output_inverse (:782)."""
    att = spec["dimensions"]["attention"]
    assert att["latent_kv"] is True and att["rope"]["output_inverse"] is True
    assert att["kv_act_quant"] == att["o_act_quant"] == {"dtype": "fp8_e4m3", "block_size": 32, "scale_fmt": "ue8m0"}
    assert fl.fp8_act_quant({}) == {}
    assert fl.fp8_act_quant({"quant_method": "fp8", "weight_block_size": [128, 128]}) == {
        "dtype": "fp8_e4m3", "block_size": 128, "scale_fmt": "fp32"}


def test_sink_and_sparse_rope_reach_the_engine_spec(spec: dict[str, Any]) -> None:
    """Plan F-2 items 2 and 5: the engine lowers dimensions.attention.attn_sink (model.py attn_sink) and
    rope.sparse_layers (compressed layers: compress_rope_theta with YaRN; window layers keep rope_theta), so the
    layouts block no longer parks attention fields."""
    att = spec["dimensions"]["attention"]
    assert att["attn_sink"] is True and att["rope"]["theta"] == 10000.0
    assert att["rope"]["sparse_layers"] == {"theta": 160000.0, "yarn": {"factor": 16.0, "original_seq_len": 65536,
                                                                       "beta_fast": 32.0, "beta_slow": 1.0}}
    assert "attention" not in spec["deepseek_v41"]
    assert fl.sparse_layer_rope({}) == {}
    assert fl.sparse_layer_rope({"compress_rope_theta": 40000.0}) == {"theta": 40000.0}
    with pytest.raises(ValueError, match="rope_scaling type linear"):
        fl.sparse_layer_rope({"rope_scaling": {"rope_type": "linear", "factor": 2.0}})
    assert not fl.has_attn_sink(["layers.0.attn.wq_a.weight"])


def test_layouts_doc_holds_only_what_the_parser_skips(spec: dict[str, Any], tmp_path: Path) -> None:
    """The split moves a path out of the engine spec only while the engine parser skips it: the day the parser reads
    one (plan F-2) this fails until the path leaves LAYOUT_PATHS or V1_UNREAD_PATHS, so the engine never loses a
    field it reads."""
    full = tmp_path / "full_view.json"
    full.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    rc, doc = _engine_compile(full, 4, strict=False)
    unread = doc["unhandled_spec_keys"]
    moved = [p for p in fl.LAYOUT_PATHS + fl.V1_UNREAD_PATHS if _has_path(spec, p)]
    assert rc == 0 and {"deepseek_v41", "vision"} <= set(moved), (rc, moved)
    assert [p for p in moved if not _skipped_by_parser(p, unread)] == [], unread
    assert not _skipped_by_parser("dimensions.ffn.moe.n_routed_experts", unread)  # control: a key the parser reads


def test_fp4_tile_unpack_exactness_rule_matches_kernel_mirror() -> None:
    e_max = 140
    for spread in range(0, 22):
        exact = all(
            bf.fp8_143_to_f32(bf.mxfp4_nibble_to_fp8_143_exact(nib, e_max - spread, e_max - 5)) * 2.0 ** (e_max - 5 - 127)
            == bf.decode_e2m1_nibble(nib) * 2.0 ** (e_max - spread - 127)
            for nib in range(1, 16) if nib != 8
        )
        assert fl.fp4_tile_unpack_exact(spread) is exact, spread


def _forge_without_hooks(tmp_dir: Path) -> tuple[str, Path]:
    """(source, path it runs as) of the forge without the layouts hooks: the live tree's forge while it still lacks
    them, or, once they are landed there, tools/banz_forge.py with the exported patch taken back out, which also
    proves the export still matches the code."""
    ours = TOOLS_DIR / "banz_forge.py"
    if not LIVE_FORGE.is_file():
        pytest.skip(f"no live forge at {LIVE_FORGE}")
    live_text = LIVE_FORGE.read_text(encoding="utf-8")
    if "banz_forge_layouts" not in live_text:
        return live_text, LIVE_FORGE
    base = tmp_dir / "banz_forge_without_hooks.py"
    undo = subprocess.run(["patch", "-R", "-s", "-o", str(base), str(ours), str(PATCH)], capture_output=True, text=True)
    assert undo.returncode == 0, f"{PATCH.name} no longer reverses out of {ours}; re-export it: {undo.stdout}{undo.stderr}"
    return base.read_text(encoding="utf-8"), ours


def _load_forge(source: str, runs_as: Path) -> Any:
    mod = types.ModuleType("banz_forge_live")
    mod.__file__ = str(runs_as)  # the forge finds models/ and schema.json from its own path
    sys.modules[mod.__name__] = mod  # and itself by name (sys.modules[__name__], B7's card gap)
    exec(compile(source, str(runs_as), "exec"), mod.__dict__)
    return mod


def test_layouts_off_is_the_live_forge(cfg: dict[str, Any], widx: dict[str, Any], monkeypatch: pytest.MonkeyPatch,
                                       tmp_path: Path) -> None:
    monkeypatch.setenv("BANZ_FORGE_LAYOUTS", "0")
    ours, _ = bf.build_model_spec(str(MODEL_DIR), cfg, widx)
    live, _ = _load_forge(*_forge_without_hooks(tmp_path)).build_model_spec(str(MODEL_DIR), cfg, widx)
    assert ours == live and "deepseek_v41" not in ours and "vision" not in ours
    assert ours["sharding"]["default_tp"] == 8 and ours["dimensions"]["ffn"]["moe"]["expert_weight_dtype"] == "F8_E4M3"


def test_hook_points_are_thin_and_exported(tmp_path: Path) -> None:
    live = _forge_without_hooks(tmp_path)[0].splitlines(keepends=True)
    ours = (TOOLS_DIR / "banz_forge.py").read_text(encoding="utf-8").splitlines(keepends=True)
    diff = list(difflib.unified_diff(live, ours, n=0))
    added = [ln[1:] for ln in diff if ln.startswith("+") and not ln.startswith("+++")]
    removed = [ln for ln in diff if ln.startswith("-") and not ln.startswith("---")]
    assert 0 < len(added) <= 20 and len(removed) <= 10, (len(added), len(removed))
    assert sum("forge_layouts" in ln for ln in added) >= 8
    patch = PATCH.read_text(encoding="utf-8")
    assert all(ln.rstrip("\n") in patch for ln in added)
