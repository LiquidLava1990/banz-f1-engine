#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Auto-Fused LUT-Free Gaudi 2 TPC-C Elementwise Micro-Kernel Generator (`banz_codegen_tpc.py`).

Reads a declarative JSON fusion recipe and emits a clean-room Apache-2.0, 100% SFU/LUT-free
Intel Gaudi 2 TPC-C `.c` kernel adhering to every Direct-SCAL hardware invariant:
  - Uses `tpc_math_safe.h` pure-VPU polynomials (`.tpc_metadata[4] == 0x00`, full VLM unlocked)
  - Pure-VPU 6-step butterfly add reductions (ZERO `v_f32_reduce_*` / `lookup_1c/2c` / `calc_fp_special`)
  - Explicit `0` element-offset on every `*_partial` load and store
  - ZERO `SW_L0CS` on stores (which aliases `SW_PACK_DT` on Gaudi 2)
  - ZERO `SW_LANE_k` predicates and ZERO `.rodata`
  - Strict `get_dim_size` bounds guards before entering hot loops
  - `SW_LINEAR` lane conversion on partial tails, scalar lane broadcasts, and FP32 outputs
  - Built-in static source linter + optional `tpc-clang` ELF verifier (`.tpc_metadata[4] == 0x00`,
    `.text < 65,536 B`, `.rodata == 0`, `0` regalloc VLM spills)

Supported fusion recipe ops:
  `residual_add`, `hc_post_inject`, `rms_norm` (with optional `+1` Gemma `weight_offset` &
  `group_size`), `scale`, `silu`, `sigmoid`, `mul`, `add`, `bias_add`, `cast_bf16_f32`.

Usage:
  python3 tools/banz_codegen_tpc.py --list-presets
  python3 tools/banz_codegen_tpc.py --preset qwen4_hc_post_norm_fused_bf16 --out out.c
  python3 tools/banz_codegen_tpc.py --recipe my_fusion.json --out my_kernel.c --compile my_kernel.o
  python3 tools/banz_codegen_tpc.py --self-test "/var/tmp/banz-scratch/default/worker_b1/codegen_st"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_COMMON_INCLUDE = "../common/tpc_math_safe.h"
ICACHE_LIMIT_BYTES = 65536
DEFAULT_VLM_CACHE_ELEMS = 4096  # 32 * 128 BF16 = 8 KiB (fits both 16 KiB small & 64 KiB large VLM)
MAX_VLM_CACHE_ELEMS = 8192      # 64 * 128 BF16 = 16 KiB cap

SUPPORTED_OPS = frozenset({
    "residual_add",
    "hc_post_inject",
    "rms_norm",
    "scale",
    "silu",
    "sigmoid",
    "mul",
    "add",
    "bias_add",
    "cast_bf16_f32",
})

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "tensor",
    "main", "begin", "end",
})

# Static forbidden patterns in generated Gaudi 2 TPC-C source.
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("v_f32_reduce_* SFU intrinsic", re.compile(r"\bv_f32_reduce_[a-z0-9_]+\b")),
    ("lookup_* SFU LUT intrinsic", re.compile(r"\blookup_[a-z0-9_]+\b")),
    ("calc_fp_special SFU intrinsic", re.compile(r"\bcalc_fp_special\b")),
    ("SW_LANE_k predicate", re.compile(r"\bSW_LANE_\d+\b")),
    ("SFU v_rsqrt/v_sqrt/v_exp/v_reciprocal", re.compile(r"\bv_(?:rsqrt|sqrt|exp|reciprocal)_[a-z0-9_]+\b")),
    ("SW_L0CS on store", re.compile(r"st_tnsr[a-z0-9_]*\s*\([^;]*\bSW_L0CS\b")),
)


def _check_ident(name: str, kind: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name) or name in _C_KEYWORDS:
        raise ValueError(f"Invalid C identifier for {kind}: {name!r}")
    return name


def _fmt_f32(val: float) -> str:
    v = float(val)
    if v == 0.0:
        return "0.0f"
    s = repr(v)
    if "." not in s and "e" not in s and "E" not in s:
        s += ".0"
    return s + "f"


# ---------------------------------------------------------------------------
# Built-in Declarative Fusion Presets
# ---------------------------------------------------------------------------

BUILTIN_PRESETS: dict[str, dict[str, Any]] = {
    "qwen4_hc_post_norm_fused_bf16": {
        "name": "qwen4_hc_post_norm_fused_bf16",
        "description": (
            "Fuses Qwen4 HyperConnection post-inject h_s += 2*sigmoid(raw_inj_s * inj_scale) * y "
            "directly into the next block's grouped 4x2048 +1 GemmaRMSNorm (eliminates 80 kernel "
            "launches and 80 full HBM passes over the 4-stream residual h per decode step)."
        ),
        "inputs": [
            {"name": "h", "dtype": "bf16", "rank": 2},
            {"name": "y", "dtype": "bf16", "rank": 2},
            {"name": "raw_inj", "dtype": "bf16", "rank": 2},
            {"name": "gamma", "dtype": "bf16", "rank": 1},
        ],
        "outputs": [
            {"name": "h_out", "dtype": "bf16", "rank": 2, "may_alias": "h"},
            {"name": "h_norm_out", "dtype": "bf16", "rank": 2},
        ],
        "srfs": [
            {"name": "group_size", "type": "int", "default": 2048},
            {"name": "inj_scale", "type": "float", "default": 0.25},
            {"name": "epsilon", "type": "float", "default": 1e-6},
            {"name": "weight_offset", "type": "float", "default": 1.0},
        ],
        "vlm_cache_elems": 4096,
        "steps": [
            {
                "op": "hc_post_inject",
                "h": "h",
                "y": "y",
                "raw_inj": "raw_inj",
                "scale_srf": "inj_scale",
                "out": "h_new",
                "store": "h_out",
                "round_bf16": True,
            },
            {
                "op": "rms_norm",
                "in": "h_new",
                "gamma": "gamma",
                "eps_srf": "epsilon",
                "weight_offset_srf": "weight_offset",
                "group_size_srf": "group_size",
                "two_step_rounding": False,
                "out": "h_norm",
                "store": "h_norm_out",
            },
        ],
    },
    "residual_add_gemma_rmsnorm_bf16": {
        "name": "residual_add_gemma_rmsnorm_bf16",
        "description": "Fused residual_add + +1 GemmaRMSNorm (single-step, VLM-cached, in-place safe).",
        "inputs": [
            {"name": "x", "dtype": "bf16", "rank": 2},
            {"name": "residual", "dtype": "bf16", "rank": 2},
            {"name": "gamma", "dtype": "bf16", "rank": 1},
        ],
        "outputs": [
            {"name": "residual_out", "dtype": "bf16", "rank": 2, "may_alias": "residual"},
            {"name": "norm_out", "dtype": "bf16", "rank": 2},
        ],
        "srfs": [
            {"name": "epsilon", "type": "float", "default": 1e-6},
            {"name": "weight_offset", "type": "float", "default": 1.0},
        ],
        "vlm_cache_elems": 4096,
        "steps": [
            {
                "op": "residual_add",
                "a": "x",
                "b": "residual",
                "out": "res",
                "store": "residual_out",
                "round_bf16": True,
            },
            {
                "op": "rms_norm",
                "in": "res",
                "gamma": "gamma",
                "eps_srf": "epsilon",
                "weight_offset_srf": "weight_offset",
                "out": "y",
                "store": "norm_out",
            },
        ],
    },
    "silu_mul_bias_bf16": {
        "name": "silu_mul_bias_bf16",
        "description": "Fused elementwise out = bf16(scale * silu(gate + bias) * up).",
        "inputs": [
            {"name": "gate", "dtype": "bf16", "rank": 2},
            {"name": "up", "dtype": "bf16", "rank": 2},
            {"name": "bias", "dtype": "bf16", "rank": 1},
        ],
        "outputs": [
            {"name": "out", "dtype": "bf16", "rank": 2, "may_alias": "gate"},
        ],
        "srfs": [
            {"name": "out_scale", "type": "float", "default": 1.0},
        ],
        "steps": [
            {"op": "bias_add", "in": "gate", "bias": "bias", "out": "g_b"},
            {"op": "silu", "in": "g_b", "out": "g_act"},
            {"op": "mul", "a": "g_act", "b": "up", "out": "prod"},
            {"op": "scale", "in": "prod", "scale_srf": "out_scale", "out": "scaled", "store": "out"},
        ],
    },
    "sigmoid_gate_cast_f32": {
        "name": "sigmoid_gate_cast_f32",
        "description": "Fused elementwise sigmoid(gate) * (x + delta) -> FP32 output tensor.",
        "inputs": [
            {"name": "x", "dtype": "bf16", "rank": 2},
            {"name": "delta", "dtype": "bf16", "rank": 2},
            {"name": "gate", "dtype": "bf16", "rank": 2},
        ],
        "outputs": [
            {"name": "out_f32", "dtype": "f32", "rank": 2},
        ],
        "srfs": [],
        "steps": [
            {"op": "add", "a": "x", "b": "delta", "out": "sum_v"},
            {"op": "sigmoid", "in": "gate", "out": "g_v"},
            {"op": "mul", "a": "sum_v", "b": "g_v", "out": "gated"},
            {"op": "cast_bf16_f32", "in": "gated", "out": "out_val", "store": "out_f32"},
        ],
    },
}


# ---------------------------------------------------------------------------
# Recipe Validation & Code Generation
# ---------------------------------------------------------------------------

def validate_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(recipe, dict):
        raise ValueError("Recipe root must be a JSON object")
    kname = _check_ident(str(recipe.get("name", "")), "recipe.name")
    inputs = recipe.get("inputs")
    outputs = recipe.get("outputs")
    steps = recipe.get("steps")
    srfs = recipe.get("srfs", [])
    if not isinstance(inputs, list) or not inputs:
        raise ValueError("Recipe must specify at least one input tensor")
    if not isinstance(outputs, list) or not outputs:
        raise ValueError("Recipe must specify at least one output tensor")
    if not isinstance(steps, list) or not steps:
        raise ValueError("Recipe must specify at least one op step")
    if not isinstance(srfs, list):
        raise ValueError("Recipe srfs must be a list")

    seen_params: set[str] = set()
    in_map: dict[str, dict[str, Any]] = {}
    out_map: dict[str, dict[str, Any]] = {}
    srf_map: dict[str, dict[str, Any]] = {}

    for spec in inputs:
        nm = _check_ident(spec["name"], "input tensor")
        dt = str(spec.get("dtype", "bf16")).lower()
        rank = int(spec.get("rank", 2))
        if dt not in ("bf16", "f32"):
            raise ValueError(f"Unsupported input dtype {dt!r} for {nm} (use bf16 or f32)")
        if rank not in (1, 2):
            raise ValueError(f"Unsupported input rank {rank} for {nm} (use 1 or 2)")
        if nm in seen_params:
            raise ValueError(f"Duplicate parameter name: {nm}")
        seen_params.add(nm)
        in_map[nm] = {"name": nm, "dtype": dt, "rank": rank}

    for spec in outputs:
        nm = _check_ident(spec["name"], "output tensor")
        dt = str(spec.get("dtype", "bf16")).lower()
        rank = int(spec.get("rank", 2))
        if dt not in ("bf16", "f32"):
            raise ValueError(f"Unsupported output dtype {dt!r} for {nm} (use bf16 or f32)")
        if rank != 2:
            raise ValueError(f"Output tensor {nm} must have rank 2 ([D, T])")
        if nm in seen_params:
            raise ValueError(f"Duplicate parameter name: {nm}")
        seen_params.add(nm)
        out_map[nm] = {"name": nm, "dtype": dt, "rank": rank, "may_alias": spec.get("may_alias")}

    for spec in srfs:
        nm = _check_ident(spec["name"], "SRF parameter")
        ty = str(spec.get("type", "float")).lower()
        if ty not in ("int", "float"):
            raise ValueError(f"Unsupported SRF type {ty!r} for {nm} (use int or float)")
        if nm in seen_params:
            raise ValueError(f"Duplicate parameter name: {nm}")
        seen_params.add(nm)
        srf_map[nm] = {"name": nm, "type": ty, "default": spec.get("default")}

    norm_indices: list[int] = []
    hc_indices: list[int] = []
    for idx, st in enumerate(steps):
        if not isinstance(st, dict):
            raise ValueError(f"Step {idx} must be a JSON object")
        op = str(st.get("op", ""))
        if op not in SUPPORTED_OPS:
            raise ValueError(f"Step {idx}: unsupported op {op!r}; supported: {sorted(SUPPORTED_OPS)}")
        _check_ident(st["out"], f"step[{idx}].out")
        if "store" in st and st["store"] is not None:
            st_name = str(st["store"])
            if st_name not in out_map:
                raise ValueError(f"Step {idx}: store target {st_name!r} not declared in outputs")
        if op == "rms_norm":
            norm_indices.append(idx)
        if op == "hc_post_inject":
            hc_indices.append(idx)

    if len(norm_indices) > 1:
        raise ValueError("At most one `rms_norm` reduction barrier is supported per fused kernel")
    if len(hc_indices) > 1:
        raise ValueError("At most one `hc_post_inject` op is supported per fused kernel")
    if hc_indices and norm_indices and hc_indices[0] > norm_indices[0]:
        raise ValueError("`hc_post_inject` must precede `rms_norm` in fused recipe")

    vlm_elems = int(recipe.get("vlm_cache_elems", DEFAULT_VLM_CACHE_ELEMS))
    if vlm_elems <= 0 or (vlm_elems & 127) != 0 or vlm_elems > MAX_VLM_CACHE_ELEMS:
        raise ValueError(
            f"vlm_cache_elems={vlm_elems} must be a positive multiple of 128 and <= {MAX_VLM_CACHE_ELEMS}"
        )

    return {
        "name": kname,
        "description": str(recipe.get("description", f"Auto-fused Gaudi 2 TPC-C kernel {kname}")),
        "inputs": [in_map[x["name"]] for x in inputs],
        "outputs": [out_map[x["name"]] for x in outputs],
        "srfs": [srf_map[x["name"]] for x in srfs],
        "in_map": in_map,
        "out_map": out_map,
        "srf_map": srf_map,
        "steps": steps,
        "norm_idx": norm_indices[0] if norm_indices else None,
        "hc_idx": hc_indices[0] if hc_indices else None,
        "vlm_cache_elems": vlm_elems,
    }


def _scalar_expr(
    step: dict[str, Any],
    srf_key: str,
    val_key: str,
    default: float,
    srf_map: dict[str, dict[str, Any]],
) -> str:
    if srf_key in step and step[srf_key] is not None:
        sn = str(step[srf_key])
        if sn not in srf_map or srf_map[sn]["type"] != "float":
            raise ValueError(f"Expected float SRF {sn!r} for {srf_key}")
        return sn
    return _fmt_f32(float(step.get(val_key, default)))


def _emit_helpers(
    need_reduce: bool,
    need_bcast0: bool,
    need_ld_bf16_swz: bool,
    need_ld_bf16_lin: bool,
    need_st_bf16_swz: bool,
    need_st_bf16_lin: bool,
    need_ld_f32: bool,
    need_st_f32: bool,
    need_silu: bool,
    need_sigmoid: bool,
) -> list[str]:
    lines: list[str] = []
    if need_reduce:
        lines.extend([
            "// Pure-VPU 6-step butterfly add reduction (ZERO SFU LUTs -> .tpc_metadata[4] == 0x00).",
            "static inline float64 banz_cg_reduce_add_f32_nolut(float64 x) {",
            "  const uint64 g = read_lane_id_4b_b() & 7u;",
            "  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);",
            "  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);",
            "  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);",
            "  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);",
            "  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);",
            "  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,",
            "                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |",
            "                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,",
            "                            0);",
            "  x = x + v_f32_shuffle_b(x, m4, 0, 0);",
            "  x = x + v_f32_shuffle_b(x, m2, 0, 0);",
            "  x = x + v_f32_shuffle_b(x, m1, 0, 0);",
            "  return x;",
            "}",
            "",
        ])
    if need_bcast0:
        lines.extend([
            "// Pure-VPU broadcast of lane 0 across all 64 FP32 lanes (ZERO SFU LUTs).",
            "static inline float64 banz_cg_bcast_lane0_f32(float64 v) {",
            "  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);",
            "  g = v_f32_mov_group_b(g, 0xFFFFFFFFu,",
            "                        SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |",
            "                            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,",
            "                        g);",
            "  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);",
            "}",
            "",
        ])
    if need_ld_bf16_swz:
        lines.extend([
            "static inline float128 banz_cg_ld_bf16_f32(tensor t, int5 pos, int valid) {",
            "  const bfloat128 raw = (valid == 128)",
            "                            ? v_bf16_ld_tnsr_b(pos, t)",
            "                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);",
            "  return v_convert_bf16_to_f32_all_b(raw);",
            "}",
            "",
        ])
    if need_ld_bf16_lin:
        lines.extend([
            "static inline float128 banz_cg_ld_bf16_f32_lin(tensor t, int5 pos, int valid) {",
            "  const bfloat128 raw = (valid == 128)",
            "                            ? v_bf16_ld_tnsr_b(pos, t)",
            "                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);",
            "  return convert_bfloat128_to_float128(raw, SW_LINEAR);",
            "}",
            "",
        ])
    if need_st_bf16_swz:
        lines.extend([
            "static inline void banz_cg_st_f32_bf16(tensor t, int5 pos, float128 v, int valid) {",
            "  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_RHNE);",
            "  if (valid == 128) {",
            "    v_bf16_st_tnsr(pos, t, obf);",
            "  } else {",
            "    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);",
            "  }",
            "}",
            "",
        ])
    if need_st_bf16_lin:
        lines.extend([
            "static inline void banz_cg_st_f32_bf16_lin(tensor t, int5 pos, float128 v, int valid) {",
            "  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_LINEAR | SW_RHNE);",
            "  if (valid == 128) {",
            "    v_bf16_st_tnsr(pos, t, obf);",
            "  } else {",
            "    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);",
            "  }",
            "}",
            "",
        ])
    if need_ld_f32:
        lines.extend([
            "static inline float128 banz_cg_ld_f32_pair(tensor t, int col, int row, int valid) {",
            "  const int c0 = s_i32_min(64, valid);",
            "  const int5 p0 = {col, row, 0, 0, 0};",
            "  const float64 v0 = (c0 == 64)",
            "                         ? v_f32_ld_tnsr_b(p0, t)",
            "                         : v_f32_ld_tnsr_partial_b(p0, t, (char)(c0 - 1), 0);",
            "  float64 v1 = 0.0f;",
            "  if (valid > 64) {",
            "    const int c1 = valid - 64;",
            "    const int5 p1 = {col + 64, row, 0, 0, 0};",
            "    v1 = (c1 == 64)",
            "             ? v_f32_ld_tnsr_b(p1, t)",
            "             : v_f32_ld_tnsr_partial_b(p1, t, (char)(c1 - 1), 0);",
            "  }",
            "  return (float128){v0, v1};",
            "}",
            "",
        ])
    if need_st_f32:
        lines.extend([
            "static inline void banz_cg_st_f32_pair(tensor t, int col, int row, float128 v, int valid) {",
            "  const int c0 = s_i32_min(64, valid);",
            "  const int5 p0 = {col, row, 0, 0, 0};",
            "  if (c0 == 64) {",
            "    v_f32_st_tnsr(p0, t, v.v1);",
            "  } else {",
            "    v_f32_st_tnsr_partial(p0, t, v.v1, (char)(c0 - 1), 0);",
            "  }",
            "  if (valid > 64) {",
            "    const int c1 = valid - 64;",
            "    const int5 p1 = {col + 64, row, 0, 0, 0};",
            "    if (c1 == 64) {",
            "      v_f32_st_tnsr(p1, t, v.v2);",
            "    } else {",
            "      v_f32_st_tnsr_partial(p1, t, v.v2, (char)(c1 - 1), 0);",
            "    }",
            "  }",
            "}",
            "",
        ])
    if need_silu:
        lines.extend([
            "static inline float128 banz_cg_silu_f128(float128 x) {",
            "  float64 o0 = 0.0f;",
            "  float64 o1 = 0.0f;",
            "  #pragma clang loop unroll(disable)",
            "  for (int h = 0; h < 2; ++h) {",
            "    const float64 z = (h == 0) ? x.v1 : x.v2;",
            "    const float64 y = z * tpc_sigmoid_f32_safe(z);",
            "    if (h == 0) o0 = y;",
            "    else        o1 = y;",
            "  }",
            "  return (float128){o0, o1};",
            "}",
            "",
        ])
    if need_sigmoid:
        lines.extend([
            "static inline float128 banz_cg_sigmoid_f128(float128 x) {",
            "  float64 o0 = 0.0f;",
            "  float64 o1 = 0.0f;",
            "  #pragma clang loop unroll(disable)",
            "  for (int h = 0; h < 2; ++h) {",
            "    const float64 z = (h == 0) ? x.v1 : x.v2;",
            "    const float64 y = tpc_sigmoid_f32_safe(z);",
            "    if (h == 0) o0 = y;",
            "    else        o1 = y;",
            "  }",
            "  return (float128){o0, o1};",
            "}",
            "",
        ])
    return lines


def _emit_step_block(
    steps: list[dict[str, Any]],
    in_map: dict[str, dict[str, Any]],
    out_map: dict[str, dict[str, Any]],
    srf_map: dict[str, dict[str, Any]],
    defined_vars: set[str],
    indent: str,
    col_expr: str,
    row_expr: str,
    valid_expr: str,
    use_linear: bool,
    full_128_only: bool,
    allow_stores: bool,
    hc_local_col_expr: str = "d",
    hc_weight_var: str = "w_s",
) -> list[str]:
    """Emit C statements evaluating a sequence of elementwise `float128` steps."""
    lines: list[str] = []
    loaded_tensors: dict[tuple[str, str], str] = {}

    def _ref(name: str, is_1d: bool = False, override_col: str | None = None) -> str:
        if name in defined_vars:
            return f"v_{name}"
        if name not in in_map:
            raise ValueError(f"Reference to undefined tensor/SSA value: {name!r}")
        spec = in_map[name]
        c_e = override_col if override_col is not None else col_expr
        r_e = "0" if (is_1d or spec["rank"] == 1) else row_expr
        key = (name, f"{c_e}|{r_e}")
        if key in loaded_tensors:
            return loaded_tensors[key]
        var = f"ld_{name}_{len(loaded_tensors)}"
        if spec["dtype"] == "f32":
            lines.append(f"{indent}const float128 {var} = banz_cg_ld_f32_pair({name}, {c_e}, {r_e}, {valid_expr});")
        elif full_128_only:
            if use_linear:
                lines.append(
                    f"{indent}const float128 {var} = convert_bfloat128_to_float128("
                    f"v_bf16_ld_tnsr_b((int5){{{c_e}, {r_e}, 0, 0, 0}}, {name}), SW_LINEAR);"
                )
            else:
                lines.append(
                    f"{indent}const float128 {var} = v_convert_bf16_to_f32_all_b("
                    f"v_bf16_ld_tnsr_b((int5){{{c_e}, {r_e}, 0, 0, 0}}, {name}));"
                )
        else:
            fn = "banz_cg_ld_bf16_f32_lin" if use_linear else "banz_cg_ld_bf16_f32"
            lines.append(
                f"{indent}const float128 {var} = {fn}({name}, (int5){{{c_e}, {r_e}, 0, 0, 0}}, {valid_expr});"
            )
        loaded_tensors[key] = var
        return var

    def _emit_store(out_name: str, var_name: str, bf_var: str | None = None) -> None:
        if not allow_stores:
            return
        ospec = out_map[out_name]
        if ospec["dtype"] == "f32":
            lines.append(
                f"{indent}banz_cg_st_f32_pair({out_name}, {col_expr}, {row_expr}, {var_name}, {valid_expr});"
            )
        elif bf_var is not None:
            if full_128_only:
                lines.append(
                    f"{indent}v_bf16_st_tnsr((int5){{{col_expr}, {row_expr}, 0, 0, 0}}, {out_name}, {bf_var});"
                )
            else:
                lines.extend([
                    f"{indent}if ({valid_expr} == 128) {{",
                    f"{indent}  v_bf16_st_tnsr((int5){{{col_expr}, {row_expr}, 0, 0, 0}}, {out_name}, {bf_var});",
                    f"{indent}}} else {{",
                    f"{indent}  v_bf16_st_tnsr_partial((int5){{{col_expr}, {row_expr}, 0, 0, 0}}, {out_name}, {bf_var}, (char)({valid_expr} - 1), 0);",
                    f"{indent}}}",
                ])
        elif full_128_only:
            sw = "SW_LINEAR | SW_RHNE" if use_linear else "SW_RHNE"
            lines.append(
                f"{indent}v_bf16_st_tnsr((int5){{{col_expr}, {row_expr}, 0, 0, 0}}, {out_name}, "
                f"convert_float128_to_bfloat128({var_name}, {sw}));"
            )
        else:
            fn = "banz_cg_st_f32_bf16_lin" if use_linear else "banz_cg_st_f32_bf16"
            lines.append(
                f"{indent}{fn}({out_name}, (int5){{{col_expr}, {row_expr}, 0, 0, 0}}, {var_name}, {valid_expr});"
            )

    for st in steps:
        op = st["op"]
        out_id = st["out"]
        vout = f"v_{out_id}"
        bf_var: str | None = None
        if op == "hc_post_inject":
            vh = _ref(st["h"])
            vy = _ref(st["y"], override_col=hc_local_col_expr)
            if st.get("round_bf16", True):
                sw = "SW_LINEAR | SW_RHNE" if use_linear else "SW_RHNE"
                bf_var = f"bf_{out_id}"
                lines.append(
                    f"{indent}const float128 raw_{out_id} = {{"
                    f"v_f32_mac_b({hc_weight_var}, {vy}.v1, {vh}.v1, 0), "
                    f"v_f32_mac_b({hc_weight_var}, {vy}.v2, {vh}.v2, 0)}};"
                )
                lines.append(f"{indent}const bfloat128 {bf_var} = convert_float128_to_bfloat128(raw_{out_id}, {sw});")
                if use_linear:
                    lines.append(f"{indent}const float128 {vout} = convert_bfloat128_to_float128({bf_var}, SW_LINEAR);")
                else:
                    lines.append(f"{indent}const float128 {vout} = v_convert_bf16_to_f32_all_b({bf_var});")
            else:
                lines.append(
                    f"{indent}const float128 {vout} = {{"
                    f"v_f32_mac_b({hc_weight_var}, {vy}.v1, {vh}.v1, 0), "
                    f"v_f32_mac_b({hc_weight_var}, {vy}.v2, {vh}.v2, 0)}};"
                )
        elif op == "residual_add":
            va = _ref(st["a"])
            vb = _ref(st["b"])
            if st.get("round_bf16", True):
                sw = "SW_LINEAR | SW_RHNE" if use_linear else "SW_RHNE"
                bf_var = f"bf_{out_id}"
                lines.append(f"{indent}const float128 raw_{out_id} = {{{va}.v1 + {vb}.v1, {va}.v2 + {vb}.v2}};")
                lines.append(f"{indent}const bfloat128 {bf_var} = convert_float128_to_bfloat128(raw_{out_id}, {sw});")
                if use_linear:
                    lines.append(f"{indent}const float128 {vout} = convert_bfloat128_to_float128({bf_var}, SW_LINEAR);")
                else:
                    lines.append(f"{indent}const float128 {vout} = v_convert_bf16_to_f32_all_b({bf_var});")
            else:
                lines.append(f"{indent}const float128 {vout} = {{{va}.v1 + {vb}.v1, {va}.v2 + {vb}.v2}};")
        elif op == "add":
            va = _ref(st["a"])
            vb = _ref(st["b"])
            lines.append(f"{indent}const float128 {vout} = {{{va}.v1 + {vb}.v1, {va}.v2 + {vb}.v2}};")
        elif op == "mul":
            va = _ref(st["a"])
            vb = _ref(st["b"])
            lines.append(f"{indent}const float128 {vout} = {{{va}.v1 * {vb}.v1, {va}.v2 * {vb}.v2}};")
        elif op == "bias_add":
            vx = _ref(st["in"])
            vb = _ref(st["bias"], is_1d=True)
            lines.append(f"{indent}const float128 {vout} = {{{vx}.v1 + {vb}.v1, {vx}.v2 + {vb}.v2}};")
        elif op == "scale":
            vx = _ref(st["in"])
            sc = _scalar_expr(st, "scale_srf", "factor", 1.0, srf_map)
            lines.append(f"{indent}const float128 {vout} = {{{vx}.v1 * ({sc}), {vx}.v2 * ({sc})}};")
        elif op == "silu":
            vx = _ref(st["in"])
            lines.append(f"{indent}const float128 {vout} = banz_cg_silu_f128({vx});")
        elif op == "sigmoid":
            vx = _ref(st["in"])
            lines.append(f"{indent}const float128 {vout} = banz_cg_sigmoid_f128({vx});")
        elif op == "cast_bf16_f32":
            vx = _ref(st["in"])
            lines.append(f"{indent}const float128 {vout} = {vx};")
        else:
            raise ValueError(f"Unexpected op inside elementwise block: {op!r}")

        defined_vars.add(out_id)
        if st.get("store"):
            _emit_store(str(st["store"]), vout, bf_var=bf_var)
        lines.append(f"{indent}(void){vout};")

    return lines


def generate_tpc_c(recipe: dict[str, Any], include_path: str = DEFAULT_COMMON_INCLUDE) -> str:
    """Compile a declarative JSON fusion recipe into clean-room Apache-2.0 Gaudi 2 TPC-C source."""
    vr = validate_recipe(recipe)
    kname = vr["name"]
    desc = vr["description"]
    inputs = vr["inputs"]
    outputs = vr["outputs"]
    srfs = vr["srfs"]
    in_map = vr["in_map"]
    out_map = vr["out_map"]
    srf_map = vr["srf_map"]
    steps = vr["steps"]
    norm_idx = vr["norm_idx"]
    hc_idx = vr["hc_idx"]
    vlm_elems = vr["vlm_cache_elems"]
    vlm_vecs = vlm_elems // 128

    has_f32_in = any(x["dtype"] == "f32" for x in inputs)
    has_f32_out = any(x["dtype"] == "f32" for x in outputs)
    has_cast_f32 = any(st["op"] == "cast_bf16_f32" for st in steps)
    need_silu = any(st["op"] == "silu" for st in steps)
    need_sigmoid = any(st["op"] == "sigmoid" for st in steps)
    need_linear = has_f32_in or has_f32_out or has_cast_f32

    header: list[str] = [
        "// SPDX-License-Identifier: Apache-2.0",
        f"// Auto-generated by Banz F1 `tools/banz_codegen_tpc.py`, kernel: `{kname}`",
        f"// {desc}",
        "//",
        "// Guaranteed Gaudi 2 Direct-SCAL invariants:",
        "//   * 0 SFU LUTs (pure-VPU tpc_math_safe.h + 6-step butterfly -> .tpc_metadata[4] == 0x00)",
        "//   * 0 SW_L0CS on stores, 0 SW_LANE_k, 0 .rodata, explicit 0 offset on all *_partial ops",
        "//   * Strict get_dim_size bounds guards on every tensor operand",
        "//",
        "// Compile:",
        f"//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -Isrc -Icommon -c {kname}.c -o {kname}.o",
        "",
        f'#include "{include_path}"',
        "",
    ]

    sig_params: list[str] = []
    for x in inputs:
        sig_params.append(f"tensor {x['name']}")
    for x in outputs:
        sig_params.append(f"tensor {x['name']}")
    for s in srfs:
        sig_params.append(f"{s['type']} {s['name']}")

    def _sig_lines() -> list[str]:
        out = [f"void main({sig_params[0]}" + ("," if len(sig_params) > 1 else ") {")]
        for i in range(1, len(sig_params)):
            sfx = "," if i + 1 < len(sig_params) else ") {"
            out.append(f"          {sig_params[i]}{sfx}")
        return out

    # ------------------------------------------------------------------
    # Case A: Single-pass streaming elementwise fusion (no `rms_norm`).
    # ------------------------------------------------------------------
    if norm_idx is None:
        if hc_idx is not None:
            raise ValueError("Standalone `hc_post_inject` without `rms_norm` should use qwen4_hc_ops_bf16 mode 2")
        need_bf16_in = any(x["dtype"] == "bf16" for x in inputs)
        need_bf16_out = any(x["dtype"] == "bf16" for x in outputs)
        helpers = _emit_helpers(
            need_reduce=False,
            need_bcast0=False,
            need_ld_bf16_swz=need_bf16_in and not need_linear,
            need_ld_bf16_lin=need_bf16_in and need_linear,
            need_st_bf16_swz=need_bf16_out and not need_linear,
            need_st_bf16_lin=need_bf16_out and need_linear,
            need_ld_f32=has_f32_in,
            need_st_f32=has_f32_out,
            need_silu=need_silu,
            need_sigmoid=need_sigmoid,
        )
        body: list[str] = _sig_lines()
        all_t = [x["name"] for x in inputs] + [x["name"] for x in outputs]
        dim2_t = [x["name"] for x in inputs if x["rank"] == 2] + [x["name"] for x in outputs]
        body.append(f"  int width = (int)get_dim_size({all_t[0]}, 0);")
        for tn in all_t[1:]:
            body.append(f"  width = s_i32_min(width, (int)get_dim_size({tn}, 0));")
        body.append(f"  int rows = (int)get_dim_size({dim2_t[0]}, 1);")
        for tn in dim2_t[1:]:
            body.append(f"  rows = s_i32_min(rows, (int)get_dim_size({tn}, 1));")
        body.append("  if (width <= 0 || rows <= 0) return;")
        body.append("  const int5 begin = get_index_space_offset();")
        body.append("  const int5 end = begin + get_index_space_size();")
        body.append("  const int r_end = s_i32_min(end[1], rows);")
        body.append("  const int t_end = s_i32_min(end[0], (width + 127) >> 7);")
        body.append("  #pragma clang loop unroll(disable)")
        body.append("  for (int r = begin[1]; r < r_end; ++r) {")
        body.append("    #pragma clang loop unroll(disable)")
        body.append("    for (int tile = begin[0]; tile < t_end; ++tile) {")
        body.append("      const int col = tile << 7;")
        body.append("      const int valid = s_i32_min(128, width - col);")
        body.append("      if (valid <= 0) continue;")
        body.extend(
            _emit_step_block(
                steps=steps,
                in_map=in_map,
                out_map=out_map,
                srf_map=srf_map,
                defined_vars=set(),
                indent="      ",
                col_expr="col",
                row_expr="r",
                valid_expr="valid",
                use_linear=need_linear,
                full_128_only=False,
                allow_stores=True,
            )
        )
        body.append("    }")
        body.append("  }")
        body.append("}")
        body.append("")
        return "\n".join(header + helpers + body)

    # ------------------------------------------------------------------
    # Case B: Fused Pre-Op + (Grouped) RMSNorm / +1 GemmaRMSNorm + Post-Op.
    #   Dedicated tight VLM-cached fast path for `G % 128 == 0 && G <= vlm_cache_elems`
    #   plus hazard-free arbitrary-G / tail fallback (`h_out == h` in-place safe!).
    # ------------------------------------------------------------------
    pre_steps = steps[:norm_idx]
    norm_step = steps[norm_idx]
    post_steps = steps[norm_idx + 1 :]
    norm_in = str(norm_step["in"])
    norm_gamma = str(norm_step["gamma"])
    if norm_gamma not in in_map:
        raise ValueError(f"rms_norm gamma tensor {norm_gamma!r} not in recipe inputs")
    norm_out_id = str(norm_step["out"])
    norm_store = norm_step.get("store")
    eps_expr = _scalar_expr(norm_step, "eps_srf", "epsilon", 1e-6, srf_map)
    woff_expr = _scalar_expr(norm_step, "weight_offset_srf", "weight_offset", 0.0, srf_map)
    two_step = bool(norm_step.get("two_step_rounding", False))
    has_group = ("group_size_srf" in norm_step) or (int(norm_step.get("group_size", 0) or 0) > 0) or (hc_idx is not None)
    hc_step = steps[hc_idx] if hc_idx is not None else None
    hc_scale_expr = (
        _scalar_expr(hc_step, "scale_srf", "scale", 0.25, srf_map) if hc_step is not None else "0.25f"
    )
    hc_y_name = str(hc_step["y"]) if hc_step is not None else ""
    hc_inj_name = str(hc_step["raw_inj"]) if hc_step is not None else ""

    # Determine tensors whose dim0 is full width `S * G` vs `G` (`y`) vs `S` (`raw_inj`).
    full_w_tensors = [
        x["name"] for x in inputs if x["name"] not in (hc_y_name, hc_inj_name)
    ] + [x["name"] for x in outputs]
    row_tensors = [x["name"] for x in inputs if x["rank"] == 2] + [x["name"] for x in outputs]

    # Pre-check if fallback uses `banz_cg_ld_bf16_f32_lin` / `banz_cg_st_f32_bf16_lin`.
    need_bf16_in = any(x["dtype"] == "bf16" for x in inputs)
    need_bf16_out = any(x["dtype"] == "bf16" for x in outputs)
    helpers = _emit_helpers(
        need_reduce=True,
        need_bcast0=(hc_step is not None),
        need_ld_bf16_swz=False,
        need_ld_bf16_lin=need_bf16_in,
        need_st_bf16_swz=False,
        need_st_bf16_lin=need_bf16_out,
        need_ld_f32=has_f32_in,
        need_st_f32=has_f32_out,
        need_silu=need_silu,
        need_sigmoid=need_sigmoid,
    )

    body = _sig_lines()
    body.append(f"  int total_w = (int)get_dim_size({full_w_tensors[0]}, 0);")
    for tn in full_w_tensors[1:]:
        body.append(f"  total_w = s_i32_min(total_w, (int)get_dim_size({tn}, 0));")
    body.append(f"  int rows = (int)get_dim_size({row_tensors[0]}, 1);")
    for tn in row_tensors[1:]:
        body.append(f"  rows = s_i32_min(rows, (int)get_dim_size({tn}, 1));")

    if has_group:
        if "group_size_srf" in norm_step and norm_step["group_size_srf"] is not None:
            gsrf = str(norm_step["group_size_srf"])
            if gsrf not in srf_map or srf_map[gsrf]["type"] != "int":
                raise ValueError(f"Expected int SRF {gsrf!r} for group_size_srf")
            fb_g = f"(int)get_dim_size({hc_y_name}, 0)" if hc_step is not None else "total_w"
            body.append(f"  const int G = ({gsrf} > 0) ? {gsrf} : {fb_g};")
        else:
            g_const = int(norm_step.get("group_size", 0) or 0)
            fb_g = f"(int)get_dim_size({hc_y_name}, 0)" if hc_step is not None else "total_w"
            body.append(f"  const int G = {g_const if g_const > 0 else fb_g};")
        body.append("  if (G <= 0 || total_w < G || rows <= 0) return;")
        body.append("  const int S = total_w / G;")
        if hc_step is not None:
            body.append(f"  if ((int)get_dim_size({hc_y_name}, 0) < G) return;")
            body.append(f"  if ((int)get_dim_size({hc_inj_name}, 0) < S) return;")
        body.append("  const int5 begin = get_index_space_offset();")
        body.append("  const int5 end = begin + get_index_space_size();")
        body.append("  const int s_end = s_i32_min(end[0], S);")
        body.append("  const int r_end = s_i32_min(end[1], rows);")
    else:
        body.append("  const int G = total_w;")
        body.append("  if (G <= 0 || rows <= 0) return;")
        body.append("  const int5 begin = get_index_space_offset();")
        body.append("  const int5 end = begin + get_index_space_size();")
        body.append("  const int r_end = s_i32_min(end[0], rows);")

    body.append("  const float64 inv_g = tpc_rcp_nonneg_f32((float64)(float)G);")
    body.append(f"  bfloat128 saved[{vlm_vecs}];")
    body.append("")

    # Helper for norm multiply + optional two-step rounding + post-steps
    def _emit_norm_scale(
        indent: str,
        x_var: str,
        col_e: str,
        row_e: str,
        valid_e: str,
        use_lin: bool,
        full_only: bool,
    ) -> list[str]:
        out_l: list[str] = []
        g_spec = in_map[norm_gamma]
        if g_spec["dtype"] == "f32":
            out_l.append(f"{indent}const float128 wg = banz_cg_ld_f32_pair({norm_gamma}, {col_e}, 0, {valid_e});")
        elif full_only:
            if use_lin:
                out_l.append(
                    f"{indent}const float128 wg = convert_bfloat128_to_float128("
                    f"v_bf16_ld_tnsr_b((int5){{{col_e}, 0, 0, 0, 0}}, {norm_gamma}), SW_LINEAR);"
                )
            else:
                out_l.append(
                    f"{indent}const float128 wg = v_convert_bf16_to_f32_all_b("
                    f"v_bf16_ld_tnsr_b((int5){{{col_e}, 0, 0, 0, 0}}, {norm_gamma}));"
                )
        else:
            out_l.append(
                f"{indent}const float128 wg = banz_cg_ld_bf16_f32_lin("
                f"{norm_gamma}, (int5){{{col_e}, 0, 0, 0, 0}}, {valid_e});"
            )
        out_l.append(f"{indent}float128 n_f = {{{x_var}.v1 * inv_rms, {x_var}.v2 * inv_rms}};")
        if two_step:
            sw = "SW_LINEAR | SW_RHNE" if use_lin else "SW_RHNE"
            if use_lin:
                out_l.append(f"{indent}n_f = convert_bfloat128_to_float128(convert_float128_to_bfloat128(n_f, {sw}), SW_LINEAR);")
            else:
                out_l.append(f"{indent}n_f = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(n_f, {sw}));")
        out_l.append(
            f"{indent}const float128 v_{norm_out_id} = {{"
            f"n_f.v1 * (wg.v1 + ({woff_expr})), "
            f"n_f.v2 * (wg.v2 + ({woff_expr}))}};"
        )
        if norm_store:
            ospec = out_map[str(norm_store)]
            if ospec["dtype"] == "f32":
                out_l.append(
                    f"{indent}banz_cg_st_f32_pair({norm_store}, {col_e}, {row_e}, v_{norm_out_id}, {valid_e});"
                )
            elif full_only:
                sw = "SW_LINEAR | SW_RHNE" if use_lin else "SW_RHNE"
                out_l.append(
                    f"{indent}v_bf16_st_tnsr((int5){{{col_e}, {row_e}, 0, 0, 0}}, {norm_store}, "
                    f"convert_float128_to_bfloat128(v_{norm_out_id}, {sw}));"
                )
            else:
                out_l.append(
                    f"{indent}banz_cg_st_f32_bf16_lin({norm_store}, (int5){{{col_e}, {row_e}, 0, 0, 0}}, "
                    f"v_{norm_out_id}, {valid_e});"
                )
        out_l.append(f"{indent}(void)v_{norm_out_id};")
        if post_steps:
            out_l.extend(
                _emit_step_block(
                    steps=post_steps,
                    in_map=in_map,
                    out_map=out_map,
                    srf_map=srf_map,
                    defined_vars={norm_out_id},
                    indent=indent,
                    col_expr=col_e,
                    row_expr=row_e,
                    valid_expr=valid_e,
                    use_linear=use_lin,
                    full_128_only=full_only,
                    allow_stores=True,
                )
            )
        return out_l

    def _emit_hc_weight(indent: str) -> list[str]:
        if hc_step is None:
            return []
        return [
            f"{indent}const bfloat128 raw_inj_bf = v_bf16_ld_tnsr_partial_b((int5){{s, r, 0, 0, 0}}, {hc_inj_name}, 0, 0);",
            f"{indent}const float64 raw_inj_f = convert_bfloat128_to_float128(raw_inj_bf, SW_LINEAR).v1 * ({hc_scale_expr});",
            f"{indent}const float64 w_s = banz_cg_bcast_lane0_f32(2.0f * tpc_sigmoid_f32_safe(raw_inj_f));",
        ]

    # Fast path: `(G & 127) == 0 && G <= vlm_elems` (zero HBM re-read of updated residual!)
    fast_lin = need_linear
    body.append(f"  if ((G & 127) == 0 && G <= {vlm_elems}) {{")
    body.append("    #pragma clang loop unroll(disable)")
    body.append(f"    for (int r = {'begin[1]' if has_group else 'begin[0]'}; r < r_end; ++r) {{")
    inner_ind = "      "
    if has_group:
        body.append("      #pragma clang loop unroll(disable)")
        body.append("      for (int s = begin[0]; s < s_end; ++s) {")
        body.append("        const int base_d = s * G;")
        inner_ind = "        "
    else:
        body.append("      const int base_d = 0;")
    body.extend(_emit_hc_weight(inner_ind))
    body.append(f"{inner_ind}float128 ss = {{(float64)0.0f, (float64)0.0f}};")
    body.append(f"{inner_ind}#pragma clang loop unroll(disable)")
    body.append(f"{inner_ind}for (int d = 0; d < G; d += 128) {{")
    body.append(f"{inner_ind}  const int col = base_d + d;")
    pre_def: set[str] = set()
    if pre_steps:
        body.extend(
            _emit_step_block(
                steps=pre_steps,
                in_map=in_map,
                out_map=out_map,
                srf_map=srf_map,
                defined_vars=pre_def,
                indent=inner_ind + "  ",
                col_expr="col",
                row_expr="r",
                valid_expr="128",
                use_linear=fast_lin,
                full_128_only=True,
                allow_stores=True,
            )
        )
        last_st = next((x for x in reversed(pre_steps) if x["out"] == norm_in), None)
        if last_st is not None and last_st["op"] in ("hc_post_inject", "residual_add") and last_st.get("round_bf16", True):
            body.append(f"{inner_ind}  const bfloat128 x_bf = bf_{norm_in};")
        else:
            sw = "SW_LINEAR | SW_RHNE" if fast_lin else "SW_RHNE"
            body.append(f"{inner_ind}  const bfloat128 x_bf = convert_float128_to_bfloat128(v_{norm_in}, {sw});")
    else:
        if in_map[norm_in]["dtype"] == "f32":
            body.append(f"{inner_ind}  const float128 x_f = banz_cg_ld_f32_pair({norm_in}, col, r, 128);")
            body.append(f"{inner_ind}  const bfloat128 x_bf = convert_float128_to_bfloat128(x_f, SW_LINEAR | SW_RHNE);")
        else:
            body.append(f"{inner_ind}  const bfloat128 x_bf = v_bf16_ld_tnsr_b((int5){{col, r, 0, 0, 0}}, {norm_in});")
    body.append(f"{inner_ind}  saved[d >> 7] = x_bf;")
    body.append(f"{inner_ind}  ss = v_bf16_mac_acc32_b(x_bf, x_bf, ss);")
    body.append(f"{inner_ind}}}")
    body.append(f"{inner_ind}const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);")
    body.append(f"{inner_ind}const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + ({eps_expr}));")
    body.append(f"{inner_ind}#pragma clang loop unroll(disable)")
    body.append(f"{inner_ind}for (int d = 0; d < G; d += 128) {{")
    body.append(f"{inner_ind}  const int col = base_d + d;")
    if fast_lin:
        body.append(f"{inner_ind}  const float128 x_val = convert_bfloat128_to_float128(saved[d >> 7], SW_LINEAR);")
    else:
        body.append(f"{inner_ind}  const float128 x_val = v_convert_bf16_to_f32_all_b(saved[d >> 7]);")
    body.extend(_emit_norm_scale(inner_ind + "  ", "x_val", "col", "r", "128", fast_lin, True))
    body.append(f"{inner_ind}}}")
    if has_group:
        body.append("      }")
    body.append("    }")
    body.append("    return;")
    body.append("  }")
    body.append("")

    # General fallback: non-128-aligned `G` or `G > vlm_elems` (strictly SW_LINEAR + hazard-free alias).
    body.append("  const int64 lanes = (int64)read_lane_id_4b_b();")
    body.append("  #pragma clang loop unroll(disable)")
    body.append(f"  for (int r = {'begin[1]' if has_group else 'begin[0]'}; r < r_end; ++r) {{")
    fb_ind = "    "
    if has_group:
        body.append("    #pragma clang loop unroll(disable)")
        body.append("    for (int s = begin[0]; s < s_end; ++s) {")
        body.append("      const int base_d = s * G;")
        fb_ind = "      "
    else:
        body.append("    const int base_d = 0;")
    body.extend(_emit_hc_weight(fb_ind))
    body.append(f"{fb_ind}float128 ss = {{(float64)0.0f, (float64)0.0f}};")
    body.append(f"{fb_ind}#pragma clang loop unroll(disable)")
    body.append(f"{fb_ind}for (int d = 0; d < G; d += 128) {{")
    body.append(f"{fb_ind}  const int col = base_d + d;")
    body.append(f"{fb_ind}  const int valid = s_i32_min(128, G - d);")
    if pre_steps:
        body.extend(
            _emit_step_block(
                steps=pre_steps,
                in_map=in_map,
                out_map=out_map,
                srf_map=srf_map,
                defined_vars=set(),
                indent=fb_ind + "  ",
                col_expr="col",
                row_expr="r",
                valid_expr="valid",
                use_linear=True,
                full_128_only=False,
                allow_stores=False,
            )
        )
        last_st = next((x for x in reversed(pre_steps) if x["out"] == norm_in), None)
        if last_st is not None and last_st["op"] in ("hc_post_inject", "residual_add") and last_st.get("round_bf16", True):
            body.append(f"{fb_ind}  const bfloat128 x_bf = bf_{norm_in};")
        else:
            body.append(f"{fb_ind}  const bfloat128 x_bf = convert_float128_to_bfloat128(v_{norm_in}, SW_LINEAR | SW_RHNE);")
        # Cache d < vlm_elems and write side outputs ONLY when cached (defer d >= vlm_elems to pass 2 for alias safety!).
        body.append(f"{fb_ind}  if (d < {vlm_elems}) {{")
        body.append(f"{fb_ind}    saved[d >> 7] = x_bf;")
        for pst in pre_steps:
            if pst.get("store"):
                snm = str(pst["store"])
                if out_map[snm]["dtype"] == "f32":
                    body.append(f"{fb_ind}    banz_cg_st_f32_pair({snm}, col, r, v_{pst['out']}, valid);")
                else:
                    body.append(f"{fb_ind}    banz_cg_st_f32_bf16_lin({snm}, (int5){{col, r, 0, 0, 0}}, v_{pst['out']}, valid);")
        body.append(f"{fb_ind}  }}")
    else:
        if in_map[norm_in]["dtype"] == "f32":
            body.append(f"{fb_ind}  const float128 x_in_f = banz_cg_ld_f32_pair({norm_in}, col, r, valid);")
            body.append(f"{fb_ind}  const bfloat128 x_bf = convert_float128_to_bfloat128(x_in_f, SW_LINEAR | SW_RHNE);")
        else:
            body.append(
                f"{fb_ind}  const bfloat128 x_bf = (valid == 128) "
                f"? v_bf16_ld_tnsr_b((int5){{col, r, 0, 0, 0}}, {norm_in}) "
                f": v_bf16_ld_tnsr_partial_b((int5){{col, r, 0, 0, 0}}, {norm_in}, (char)(valid - 1), 0);"
            )
        body.append(f"{fb_ind}  if (d < {vlm_elems}) saved[d >> 7] = x_bf;")
    body.extend([
        f"{fb_ind}  if (valid == 128) {{",
        f"{fb_ind}    ss = v_bf16_mac_acc32_b(x_bf, x_bf, ss);",
        f"{fb_ind}  }} else {{",
        f"{fb_ind}    const float128 rf = convert_bfloat128_to_float128(x_bf, SW_LINEAR);",
        f"{fb_ind}    const float64 r0 = v_f32_sel_less_i32_b(lanes, valid, rf.v1, 0.0f);",
        f"{fb_ind}    const float64 r1 = v_f32_sel_less_i32_b(lanes + 64, valid, rf.v2, 0.0f);",
        f"{fb_ind}    ss.v1 = v_f32_mac_b(r0, r0, ss.v1, 0);",
        f"{fb_ind}    ss.v2 = v_f32_mac_b(r1, r1, ss.v2, 0);",
        f"{fb_ind}  }}",
        f"{fb_ind}}}",
        f"{fb_ind}const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);",
        f"{fb_ind}const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + ({eps_expr}));",
        f"{fb_ind}#pragma clang loop unroll(disable)",
        f"{fb_ind}for (int d = 0; d < G; d += 128) {{",
        f"{fb_ind}  const int col = base_d + d;",
        f"{fb_ind}  const int valid = s_i32_min(128, G - d);",
        f"{fb_ind}  bfloat128 r_bf;",
        f"{fb_ind}  if (d < {vlm_elems}) {{",
        f"{fb_ind}    r_bf = saved[d >> 7];",
        f"{fb_ind}  }} else {{",
    ])
    if pre_steps:
        body.extend(
            _emit_step_block(
                steps=pre_steps,
                in_map=in_map,
                out_map=out_map,
                srf_map=srf_map,
                defined_vars=set(),
                indent=fb_ind + "    ",
                col_expr="col",
                row_expr="r",
                valid_expr="valid",
                use_linear=True,
                full_128_only=False,
                allow_stores=True,
            )
        )
        last_st = next((x for x in reversed(pre_steps) if x["out"] == norm_in), None)
        if last_st is not None and last_st["op"] in ("hc_post_inject", "residual_add") and last_st.get("round_bf16", True):
            body.append(f"{fb_ind}    r_bf = bf_{norm_in};")
        else:
            body.append(f"{fb_ind}    r_bf = convert_float128_to_bfloat128(v_{norm_in}, SW_LINEAR | SW_RHNE);")
    else:
        if in_map[norm_in]["dtype"] == "f32":
            body.append(f"{fb_ind}    const float128 x_in2 = banz_cg_ld_f32_pair({norm_in}, col, r, valid);")
            body.append(f"{fb_ind}    r_bf = convert_float128_to_bfloat128(x_in2, SW_LINEAR | SW_RHNE);")
        else:
            body.append(
                f"{fb_ind}    r_bf = (valid == 128) "
                f"? v_bf16_ld_tnsr_b((int5){{col, r, 0, 0, 0}}, {norm_in}) "
                f": v_bf16_ld_tnsr_partial_b((int5){{col, r, 0, 0, 0}}, {norm_in}, (char)(valid - 1), 0);"
            )
    body.append(f"{fb_ind}  }}")
    body.append(f"{fb_ind}  const float128 x_val = convert_bfloat128_to_float128(r_bf, SW_LINEAR);")
    body.extend(_emit_norm_scale(fb_ind + "  ", "x_val", "col", "r", "valid", True, False))
    body.append(f"{fb_ind}}}")
    if has_group:
        body.append("    }")
    body.append("  }")
    body.append("}")
    body.append("")
    return "\n".join(header + helpers + body)


# ---------------------------------------------------------------------------
# Static Safety Linter & Pure-Python ELF Verifier
# ---------------------------------------------------------------------------

def lint_tpc_source(src: str) -> list[str]:
    """Static safety audit for Gaudi 2 Direct-SCAL TPC-C constraints."""
    errors: list[str] = []
    # Strip line comments before regex scanning so explanatory comments never false-positive.
    code_only = "\n".join(line.split("//", 1)[0] for line in src.splitlines())
    if "SPDX-License-Identifier: Apache-2.0" not in src.splitlines()[0]:
        errors.append("Missing Apache-2.0 SPDX header on line 1")
    if "tpc_math_safe.h" not in code_only:
        errors.append("Missing #include of tpc_math_safe.h")
    if "get_dim_size(" not in code_only:
        errors.append("Missing get_dim_size bounds guard")
    for label, pat in _FORBIDDEN_PATTERNS:
        m = pat.search(code_only)
        if m:
            errors.append(f"Forbidden pattern ({label}): {m.group(0)!r}")
    # Verify every `*_partial` call provides an explicit `0` element-offset (4th/5th arg).
    for m in re.finditer(r"\bv_[a-z0-9]+_(ld|st)_tnsr_partial(?:_b)?\s*\(([^;]+)\)", code_only):
        kind = m.group(1)
        args_str = m.group(2)
        # Split top-level commas (ignore commas inside `(int5){...}` or nested casts/calls).
        parts: list[str] = []
        depth_p = depth_b = 0
        cur: list[str] = []
        for ch in args_str:
            if ch == "(":
                depth_p += 1
            elif ch == ")":
                depth_p -= 1
            elif ch == "{":
                depth_b += 1
            elif ch == "}":
                depth_b -= 1
            if ch == "," and depth_p == 0 and depth_b == 0:
                parts.append("".join(cur).strip())
                cur = []
            else:
                cur.append(ch)
        if cur:
            parts.append("".join(cur).strip())
        off_idx = 3 if kind == "ld" else 4
        if len(parts) <= off_idx or parts[off_idx] != "0":
            errors.append(f"Partial {kind} missing explicit `0` element offset: {m.group(0)!r}")
    return errors


def inspect_tpc_elf(obj_path: Path) -> dict[str, Any]:
    """Parse ELF32/ELF64 section headers in pure Python to extract `.text`, `.rodata`, `.tpc_metadata`."""
    raw = obj_path.read_bytes()
    if len(raw) < 52 or raw[:4] != b"\x7fELF":
        raise ValueError(f"{obj_path}: not a valid ELF file")
    ei_class = raw[4]
    if ei_class == 1:  # ELF32
        shoff = struct.unpack_from("<I", raw, 32)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 46)
        sh_fmt = "<IIIIIIIIII"
        is_64 = False
    elif ei_class == 2:  # ELF64
        shoff = struct.unpack_from("<Q", raw, 40)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 58)
        sh_fmt = "<IIQQQQIIQQ"
        is_64 = True
    else:
        raise ValueError(f"{obj_path}: unsupported ELF class {ei_class}")

    def _read_sh(idx: int) -> tuple[int, int, int]:
        vals = struct.unpack_from(sh_fmt, raw, shoff + idx * shentsize)
        return (int(vals[0]), int(vals[4]), int(vals[5]))  # sh_name, sh_offset, sh_size

    _, str_off, str_sz = _read_sh(shstrndx)
    shstr = raw[str_off : str_off + str_sz]

    def _sname(off: int) -> str:
        end = shstr.find(b"\x00", off)
        return shstr[off : (end if end >= 0 else len(shstr))].decode("ascii", errors="replace")

    text_size = 0
    rodata_size = 0
    meta_bytes = b""
    sections: dict[str, int] = {}
    for i in range(shnum):
        nm_off, s_off, s_sz = _read_sh(i)
        nm = _sname(nm_off)
        sections[nm] = s_sz
        if nm == ".text":
            text_size = s_sz
        elif nm == ".rodata" or nm.startswith(".rodata."):
            rodata_size += s_sz
        elif nm in (".tpc_metadata", ".IndexMap", ".tpc_meta") and nm == ".tpc_metadata":
            meta_bytes = raw[s_off : s_off + s_sz]

    meta4 = meta_bytes[4] if len(meta_bytes) > 4 else None
    return {
        "file": str(obj_path),
        "elf_bits": 64 if is_64 else 32,
        "file_bytes": len(raw),
        "text_bytes": text_size,
        "rodata_bytes": rodata_size,
        "tpc_metadata_bytes": len(meta_bytes),
        "meta4": f"0x{meta4:02x}" if meta4 is not None else "none",
        "meta4_int": meta4,
        "meta_hex_prefix": meta_bytes[:16].hex(),
    }


def find_tpc_clang(explicit: str = "") -> str | None:
    if explicit:
        return explicit if Path(explicit).is_file() else None
    for cand in ("/opt/habanalabs/bin/tpc-clang", shutil.which("tpc-clang") or ""):
        if cand and Path(cand).is_file():
            return cand
    return None


def compile_and_verify_tpc(
    c_path: Path,
    o_path: Path,
    include_dirs: list[Path],
    tpc_clang: str,
) -> dict[str, Any]:
    """Compile `.c` -> `.o` with strict Gaudi 2 flags and inspect ELF metadata + regalloc spills."""
    o_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        tpc_clang,
        "-march=gaudi2",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Rpass-analysis=regalloc",
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc)])
    cmd.extend(["-c", str(c_path), "-o", str(o_path)])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(
            f"tpc-clang failed ({proc.returncode}) on {c_path}:\n{proc.stdout}\n{proc.stderr}"
        )

    regalloc_lines = [ln.strip() for ln in proc.stderr.splitlines() if "spill" in ln.lower() or "reload" in ln.lower()]
    vlm_spills = len(regalloc_lines)

    info = inspect_tpc_elf(o_path)
    info["regalloc_spill_lines"] = vlm_spills
    info["regalloc_notes"] = regalloc_lines

    # Also disassemble if `llvm-objdump` / `tpc-llvm-objdump` sits alongside `tpc-clang` to verify 0 LUT ops.
    tpc_dir = Path(tpc_clang).parent
    lut_hits = 0
    for dump_name in ("tpc-llvm-objdump", "llvm-objdump"):
        dp = tpc_dir / dump_name
        if dp.is_file():
            dproc = subprocess.run([str(dp), "-d", str(o_path)], capture_output=True, text=True, timeout=60)
            if dproc.returncode == 0:
                dis = dproc.stdout
                lut_hits = len(re.findall(r"\b(?:lookup_1c|lookup_2c|lookup_c|calc_fp_special)\b", dis))
                info["disasm_lut_ops"] = lut_hits
            break

    if info["meta4_int"] is not None and info["meta4_int"] != 0:
        raise AssertionError(f"{o_path}: .tpc_metadata[4] == {info['meta4']} (expected 0x00, LUT-free!)")
    if info["text_bytes"] <= 0 or info["text_bytes"] >= ICACHE_LIMIT_BYTES:
        raise AssertionError(f"{o_path}: .text={info['text_bytes']} B outside (0, {ICACHE_LIMIT_BYTES})")
    if info["rodata_bytes"] != 0:
        raise AssertionError(f"{o_path}: unexpected .rodata={info['rodata_bytes']} B (expected 0)")
    if vlm_spills != 0:
        raise AssertionError(f"{o_path}: regalloc reported {vlm_spills} spills: {regalloc_lines[:5]}")
    if lut_hits != 0:
        raise AssertionError(f"{o_path}: disassembly contains {lut_hits} SFU LUT instructions!")
    return info


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def default_selftest_dir() -> Path:
    if os.name == "nt":
        return Path("C:/banz-scratch/default/Temporary/worker_b1/codegen_st")
    return Path("/var/tmp/banz-scratch/default/worker_b1/codegen_st")


def run_self_test(work_dir: Path, tpc_clang_override: str = "", require_compile: bool = False) -> int:
    work_dir.mkdir(parents=True, exist_ok=True)
    common_hdr = REPO_ROOT / "kernels" / "common" / "tpc_math_safe.h"
    include_arg = "tpc_math_safe.h"
    inc_dirs = [REPO_ROOT / "kernels" / "common", REPO_ROOT / "kernels" / "src"]

    tpc_clang = find_tpc_clang(tpc_clang_override)
    if require_compile and tpc_clang is None:
        print("ERROR: --require-compile specified but tpc-clang not found", file=sys.stderr)
        return 2

    # Custom JSON recipe testing norm + post-op chain (silu + bias_add + scale + mul + cast_bf16_f32).
    custom_recipe: dict[str, Any] = {
        "name": "custom_norm_post_chain_f32",
        "description": "Custom recipe exercising residual_add -> rms_norm -> bias_add -> silu -> scale -> cast_bf16_f32",
        "inputs": [
            {"name": "x", "dtype": "bf16", "rank": 2},
            {"name": "res_in", "dtype": "bf16", "rank": 2},
            {"name": "gamma", "dtype": "bf16", "rank": 1},
            {"name": "bias", "dtype": "bf16", "rank": 1},
        ],
        "outputs": [
            {"name": "res_out", "dtype": "bf16", "rank": 2, "may_alias": "res_in"},
            {"name": "y_f32", "dtype": "f32", "rank": 2},
        ],
        "srfs": [
            {"name": "eps", "type": "float", "default": 1e-6},
            {"name": "alpha", "type": "float", "default": 0.5},
        ],
        "vlm_cache_elems": 2048,
        "steps": [
            {"op": "residual_add", "a": "x", "b": "res_in", "out": "rsum", "store": "res_out", "round_bf16": True},
            {"op": "rms_norm", "in": "rsum", "gamma": "gamma", "eps_srf": "eps", "weight_offset": 1.0, "out": "normed"},
            {"op": "bias_add", "in": "normed", "bias": "bias", "out": "biased"},
            {"op": "silu", "in": "biased", "out": "act"},
            {"op": "scale", "in": "act", "scale_srf": "alpha", "out": "scaled"},
            {"op": "cast_bf16_f32", "in": "scaled", "out": "final_v", "store": "y_f32"},
        ],
    }

    recipes = list(BUILTIN_PRESETS.values()) + [custom_recipe]
    compiled_count = 0
    for rec in recipes:
        rpath = work_dir / f"{rec['name']}.json"
        rpath.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        loaded = json.loads(rpath.read_text(encoding="utf-8"))
        # Emit with project-relative header if compiling via `-I kernels/common`, or validate default path too.
        default_src = generate_tpc_c(loaded, include_path=DEFAULT_COMMON_INCLUDE)
        errs = lint_tpc_source(default_src)
        assert not errs, f"Lint failed for {rec['name']}: {errs}"

        c_path = work_dir / f"{rec['name']}.c"
        # Use `tpc_math_safe.h` when writing to external scratch so `-I kernels/common` resolves cleanly.
        compile_src = generate_tpc_c(loaded, include_path=include_arg if common_hdr.is_file() else DEFAULT_COMMON_INCLUDE)
        errs2 = lint_tpc_source(compile_src)
        assert not errs2, f"Compile-src lint failed for {rec['name']}: {errs2}"
        c_path.write_text(compile_src, encoding="utf-8")

        if tpc_clang is not None and common_hdr.is_file():
            o_path = work_dir / f"{rec['name']}.o"
            info = compile_and_verify_tpc(c_path, o_path, inc_dirs, tpc_clang)
            compiled_count += 1
            print(
                f"  [PASS+ELF] {rec['name']:<34s} .text={info['text_bytes']:5d} B "
                f".rodata={info['rodata_bytes']} meta4={info['meta4']} "
                f"spills={info['regalloc_spill_lines']} lut_ops={info.get('disasm_lut_ops', 'n/a')}"
            )
        else:
            print(f"  [PASS+LINT] {rec['name']:<33s} lines={len(compile_src.splitlines()):3d} (tpc-clang absent)")

    # Negative linter tests: ensure forbidden patterns are caught!
    bad_cases = [
        "// SPDX-License-Identifier: Apache-2.0\n#include \"tpc_math_safe.h\"\nint x=get_dim_size(a,0); float64 y=v_f32_reduce_add(z);",
        "// SPDX-License-Identifier: Apache-2.0\n#include \"tpc_math_safe.h\"\nint x=get_dim_size(a,0); v_bf16_st_tnsr_partial(p, t, v, 3, 1);",
        "// SPDX-License-Identifier: Apache-2.0\n#include \"tpc_math_safe.h\"\nint x=get_dim_size(a,0); v_bf16_st_tnsr(p, t, v, SW_L0CS);",
        "// SPDX-License-Identifier: Apache-2.0\n#include \"tpc_math_safe.h\"\nint x=get_dim_size(a,0); lookup_1c(a, 0);",
    ]
    for bc in bad_cases:
        assert lint_tpc_source(bc), f"Linter failed to catch bad pattern: {bc}"

    # Negative identifier injection test
    try:
        validate_recipe({"name": "bad;name", "inputs": [{"name": "a"}], "outputs": [{"name": "b"}], "steps": [{"op": "silu", "in": "a", "out": "c"}]})
        raise AssertionError("Expected ValueError for invalid recipe identifier")
    except ValueError:
        pass

    print(
        f"BANZ_CODEGEN_TPC_SELF_TEST PASS (recipes={len(recipes)}/{len(recipes)} lint_clean, "
        f"elf_compiled={compiled_count}, negative_guards=5/5)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Banz F1 Auto-Fused LUT-Free Gaudi 2 TPC-C Micro-Kernel Generator"
    )
    ap.add_argument("--list-presets", action="store_true", help="List built-in fusion presets")
    ap.add_argument("--preset", default="", help="Built-in preset name (e.g. qwen4_hc_post_norm_fused_bf16)")
    ap.add_argument("--dump-recipe", action="store_true", help="Print preset JSON recipe instead of C source")
    ap.add_argument("--recipe", default="", help="Path to JSON fusion recipe file")
    ap.add_argument("--out", default="", help="Output `.c` file path (default: stdout)")
    ap.add_argument("--include", default=DEFAULT_COMMON_INCLUDE, help="#include path for tpc_math_safe.h")
    ap.add_argument("--compile", default="", help="Optional `.o` path to compile & verify with tpc-clang")
    ap.add_argument("--tpc-clang", default="", help="Explicit path to tpc-clang binary")
    ap.add_argument("--include-dir", action="append", default=[], help="Extra -I dir(s) for --compile")
    ap.add_argument("--require-compile", action="store_true", help="Fail --self-test if tpc-clang is absent")
    ap.add_argument("--self-test", nargs="?", const="__DEFAULT__", default=None, help="Run codegen self-test (optional scratch dir)")
    args = ap.parse_args(argv)

    if args.list_presets:
        for nm, rec in sorted(BUILTIN_PRESETS.items()):
            print(f"  {nm:<34s} {rec['description']}")
        return 0

    if args.self_test is not None:
        st_dir = default_selftest_dir() if args.self_test == "__DEFAULT__" else Path(args.self_test).resolve()
        return run_self_test(st_dir, tpc_clang_override=args.tpc_clang, require_compile=args.require_compile)

    if args.preset:
        if args.preset not in BUILTIN_PRESETS:
            print(f"ERROR: unknown preset {args.preset!r}; available: {sorted(BUILTIN_PRESETS)}", file=sys.stderr)
            return 2
        recipe = BUILTIN_PRESETS[args.preset]
    elif args.recipe:
        recipe = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    else:
        ap.print_help()
        return 0

    if args.dump_recipe:
        print(json.dumps(recipe, indent=2))
        return 0

    src = generate_tpc_c(recipe, include_path=args.include)
    lint_errs = lint_tpc_source(src)
    if lint_errs:
        for e in lint_errs:
            print(f"LINT_ERROR: {e}", file=sys.stderr)
        return 1

    if args.out:
        out_p = Path(args.out).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(src, encoding="utf-8")
        print(f"BANZ_CODEGEN_WROTE {out_p} ({len(src.splitlines())} lines, 0 lint errors)")
        if args.compile:
            tc = find_tpc_clang(args.tpc_clang)
            if tc is None:
                print("ERROR: tpc-clang not found for --compile", file=sys.stderr)
                return 2
            inc_dirs = [Path(d) for d in args.include_dir] or [
                REPO_ROOT / "kernels" / "common",
                REPO_ROOT / "kernels" / "src",
            ]
            info = compile_and_verify_tpc(out_p, Path(args.compile).resolve(), inc_dirs, tc)
            print("BANZ_CODEGEN_ELF_OK", json.dumps(info))
    else:
        if args.compile:
            ap.error("--compile requires --out <kernel.c>")
        sys.stdout.write(src)
    return 0


if __name__ == "__main__":
    sys.exit(main())
