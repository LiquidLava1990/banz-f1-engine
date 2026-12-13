# SPDX-License-Identifier: Apache-2.0
"""Pytest unit tests for `tools/banz_forge.py` FP4/MXFP4 SRAM weight packing & inspection."""

from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys
from pathlib import Path
from typing import Sequence

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402


def _write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, object] = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body.extend(raw)
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [start, len(body)]}
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        fh.write(body)


def _floats_to_bf16_bytes(vals: Sequence[float]) -> bytes:
    u32s = struct.unpack(f"<{len(vals)}I", struct.pack(f"<{len(vals)}f", *vals))
    u16s = []
    for u in u32s:
        if (u & 0x7FFFFFFF) > 0x7F800000:
            u16s.append(0x7FC0)
        else:
            u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFFFFFF
            u16s.append(u >> 16)
    return struct.pack(f"<{len(u16s)}H", *u16s)


def test_fp4_e2m1_table_and_rne_midpoints() -> None:
    expected = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
    for code in range(16):
        v = bf.decode_e2m1_nibble(code)
        assert v == expected[code]
        if code != 8:
            assert bf.quantize_e2m1_nibble(v) == code
    # Exact IEEE round-to-nearest-even tie-breaking on all 7 midpoints.
    assert bf.quantize_e2m1_nibble(0.25) == 0
    assert bf.quantize_e2m1_nibble(0.75) == 2
    assert bf.quantize_e2m1_nibble(1.25) == 2
    assert bf.quantize_e2m1_nibble(1.75) == 4
    assert bf.quantize_e2m1_nibble(2.50) == 4
    assert bf.quantize_e2m1_nibble(3.50) == 6
    assert bf.quantize_e2m1_nibble(5.00) == 6
    assert bf.quantize_e2m1_nibble(-0.75) == 10
    assert bf.quantize_e2m1_nibble(99.0) == 7
    assert bf.quantize_e2m1_nibble(-99.0) == 15
    assert bf.quantize_e2m1_nibble(float("nan")) == 0


def test_fp4_block32_exact_roundtrip_and_edge_cases() -> None:
    for e in (0, 1, 12, 120, 127, 134, 250, 254):
        sc = math.ldexp(1.0, e - 127)
        vals = [bf.decode_e2m1_nibble(i & 15) * sc for i in range(32)]
        packed, ue = bf.pack_mxfp4_block32(vals)
        assert ue == e
        dec = bf.unpack_mxfp4_block32(packed, ue)
        assert dec == vals

    # All-zero block -> ue8m0 == 0 (never inflates tile e_max!).
    pz, uz = bf.pack_mxfp4_block32([0.0] * 32)
    assert uz == 0
    assert pz == bytes(16)

    # NaN block -> ue8m0 == 255 -> unpacks to all NaNs.
    vals_nan = [1.0] * 31 + [float("nan")]
    pn, un = bf.pack_mxfp4_block32(vals_nan, preserve_nan=True)
    assert un == 255
    dec_nan = bf.unpack_mxfp4_block32(pn, un)
    assert all(math.isnan(x) for x in dec_nan)


def test_fp4_matrix_pack_sram_fp8_unpack_and_validation() -> None:
    rng = random.Random(0xF4B123)
    k, n = 300, 8  # Non-256-aligned K tests automatic 256-tile zero-padding (300 -> 512)
    weights = [rng.gauss(0.0, 0.08) for _ in range(k * n)]
    # Make first block all zeros to verify zero-block neutrality.
    for i in range(32):
        weights[i] = 0.0

    pk = bf.pack_mxfp4_matrix_kn(weights, k=k, n=n, pad_k_256=True)
    assert pk["k_orig"] == 300
    assert pk["k_padded"] == 512
    assert pk["num_tiles_k"] == 2
    assert pk["effective_bits_per_weight"] == 4.25
    assert 1.85 < pk["compression_vs_fp8"] < 1.95
    assert 3.70 < pk["compression_vs_bf16"] < 3.80

    val = bf.validate_mxfp4_pack(
        pk["packed_w"], pk["scales_ue8m0"], pk["k_padded"], n, ref_weights_kn=weights, k_orig=k
    )
    assert val["valid"] is True
    assert val["errors"] == []
    assert val["cosine_similarity"] > 0.985
    assert val["zero_scale_blocks"] >= 1

    # Verify e=0 zero-FTZ loss & RHNE subnormal edge cases matching C++ & TPC kernel!
    assert bf.mxfp4_nibble_to_fp8_143_exact(1, 0, 1) == 0x28
    assert bf.fp8_143_to_f32(0x28) == 0.25
    assert bf.mxfp4_nibble_to_fp8_143_exact(3, 100, 109) == 0x02  # RNE tie-to-even
    assert bf.mxfp4_nibble_to_fp8_143_exact(5, 255, 127) == 0x7F  # NaN

    # Fail-closed validation check on truncated scale buffer.
    bad_val = bf.validate_mxfp4_pack(pk["packed_w"], pk["scales_ue8m0"][:-1], pk["k_padded"], n)
    assert bad_val["valid"] is False
    assert len(bad_val["errors"]) >= 1


def test_fp4_weight_plan_600b_footprint() -> None:
    spec_600b = {
        "dimensions": {
            "num_layers": 64,
            "hidden_size": 7168,
            "vocab_size": 129280,
            "intermediate_size": 18432,
            "moe": {
                "num_routed_experts": 256,
                "moe_intermediate_size": 2048,
                "num_shared_experts": 1,
            },
            "moe_layer_indices": list(range(3, 64)),
        },
        "sharding": {"default_tp": 8},
    }
    plan = bf.compute_fp4_weight_plan(spec_600b, tp=8)
    assert plan["quant_mode"] == "mxfp4_e2m1_block32"
    assert plan["tpc_unpack_kernel_fp8_sram"] == "fp4_to_fp8_unpack_sram.o"
    assert plan["effective_bits_per_weight"] == 4.25
    assert plan["hbm_saving_vs_fp8"] > 1.85
    assert plan["hbm_saving_vs_bf16"] > 3.70
    assert plan["fits_gaudi2_96gb_per_rank"] is True


def test_fp4_weight_plan_schema_v1_real_specs() -> None:
    """[W12-Audit P1-5] Real schema-v1 specs (GLM-5.3, Qwen4) must produce multi-GiB FP4 plans, not 1.2 GiB fallback."""
    models_dir = TOOLS_DIR.parent / "models"
    glm53_path = models_dir / "glm53_flash.json"
    qwen4_path = models_dir / "qwen4_35b_a3b.json"
    assert glm53_path.is_file(), f"Missing {glm53_path}"
    assert qwen4_path.is_file(), f"Missing {qwen4_path}"

    glm_spec = json.loads(glm53_path.read_text(encoding="utf-8"))
    glm_plan = bf.compute_fp4_weight_plan(glm_spec, tp=4)
    # GLM-5.3 has ~309B linear params -> ~155 GiB total MXFP4, ~38.8 GiB/rank @ TP4!
    assert glm_plan["estimated_linear_params_b"] > 250.0
    assert 120.0 < glm_plan["mxfp4_total_gib"] < 200.0
    assert 30.0 < glm_plan["mxfp4_per_rank_gib"] < 55.0
    assert glm_plan["hbm_saving_vs_fp8"] > 1.80
    assert glm_plan["fits_gaudi2_96gb_per_rank"] is True

    qwen_spec = json.loads(qwen4_path.read_text(encoding="utf-8"))
    qwen_plan = bf.compute_fp4_weight_plan(qwen_spec, tp=1)
    # Qwen4-35B-A3B has ~33B linear params -> ~18 GiB total MXFP4 @ TP1!
    assert qwen_plan["estimated_linear_params_b"] > 28.0
    assert 15.0 < qwen_plan["mxfp4_total_gib"] < 25.0
    assert qwen_plan["fits_gaudi2_96gb_per_rank"] is True


def test_cli_pack_fp4_and_inspect_quant_fp4(tmp_path: Path) -> None:
    hf_dir = tmp_path / "hf_tiny"
    hf_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "vocab_size": 1024,
        "max_position_embeddings": 4096,
    }
    (hf_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    rng = random.Random(77)
    w_proj = [rng.gauss(0.0, 0.1) for _ in range(16 * 256)]
    w_norm = [1.0] * 256
    _write_synthetic_safetensors(
        hf_dir / "model.safetensors",
        {
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [16, 256], _floats_to_bf16_bytes(w_proj)),
            "model.layers.0.input_layernorm.weight": ("BF16", [256], _floats_to_bf16_bytes(w_norm)),
        },
    )

    # 1) CLI `inspect --quant fp4 --json`
    p_ins = subprocess.run(
        [sys.executable, str(TOOLS_DIR / "banz_forge.py"), "inspect", str(hf_dir), "--quant", "fp4", "--json"],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_ins.returncode == 0, p_ins.stderr
    ins_data = json.loads(p_ins.stdout)
    assert "fp4_weight_plan" in ins_data
    assert ins_data["fp4_weight_plan"]["tpc_unpack_kernel_fp8_sram"] == "fp4_to_fp8_unpack_sram.o"

    # 2) CLI `pack-fp4 --quant fp4 --json`
    out_dir = tmp_path / "fp4_out"
    p_pk = subprocess.run(
        [
            sys.executable,
            str(TOOLS_DIR / "banz_forge.py"),
            "pack-fp4",
            str(hf_dir),
            "--quant",
            "fp4",
            "--out-dir",
            str(out_dir),
            "--json",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p_pk.returncode == 0, p_pk.stderr
    manifest = json.loads(p_pk.stdout)
    assert manifest["all_valid"] is True
    assert manifest["packed_tensor_count"] == 1
    assert manifest["skipped_tensor_count"] == 1
    assert manifest["tensors"][0]["validation"]["cosine_similarity"] > 0.985
    assert (out_dir / "fp4_manifest.json").is_file()
    assert (out_dir / manifest["tensors"][0]["packed_w_file"]).is_file()
    assert (out_dir / manifest["tensors"][0]["scales_file"]).is_file()
