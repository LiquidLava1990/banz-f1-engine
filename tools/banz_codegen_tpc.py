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
  python3 tools/banz_codegen_tpc.py --self-test <scratch_dir>
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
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
_PARTIAL_CALL_RE = re.compile(r"\bv_[a-z0-9]+_(ld|st)_tnsr_partial(?:_b)?\s*\(([^;]+)\)")
_DISASM_LUT_RE = re.compile(r"\b(?:lookup_1c|lookup_2c|lookup_c|calc_fp_special)\b")

_C_KEYWORDS = frozenset({
    "auto", "break", "case", "char", "const", "continue", "default", "do", "double",
    "else", "enum", "extern", "float", "for", "goto", "if", "inline", "int", "long",
    "register", "restrict", "return", "short", "signed", "sizeof", "static", "struct",
    "switch", "typedef", "union", "unsigned", "void", "volatile", "while", "tensor",
    "main", "begin", "end",
})

_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("v_f32_reduce_* SFU intrinsic", re.compile(r"\bv_f32_reduce_[a-z0-9_]+\b")),
    ("lookup_* SFU LUT intrinsic", re.compile(r"\blookup_[a-z0-9_]+\b")),
    ("calc_fp_special SFU intrinsic", re.compile(r"\bcalc_fp_special\b")),
    ("SW_LANE_k predicate", re.compile(r"\bSW_LANE_\d+\b")),
    ("SFU v_rsqrt/v_sqrt/v_exp/v_reciprocal", re.compile(r"\bv_(?:rsqrt|sqrt|exp|reciprocal)_[a-z0-9_]+\b")),
    ("SW_L0CS on store", re.compile(r"st_tnsr[a-z0-9_]*\s*\([^;]*\bSW_L0CS\b")),
)


class CodegenError(ValueError):
    """Typed recipe validation or code generation error."""

    errcode: str = "E2000_CODEGEN_RECIPE"


class CodegenCompileError(RuntimeError):
    """Typed error raised when tpc-clang compilation or ELF verification fails."""

    errcode: str = "E2001_CODEGEN_COMPILE"


@dataclass(frozen=True)
class HelperFlags:
    """Boolean toggles selecting which inline TPC-C helper functions to emit."""

    need_reduce: bool = False
    need_bcast0: bool = False
    need_ld_bf16_swz: bool = False
    need_ld_bf16_lin: bool = False
    need_st_bf16_swz: bool = False
    need_st_bf16_lin: bool = False
    need_ld_f32: bool = False
    need_st_f32: bool = False
    need_silu: bool = False
    need_sigmoid: bool = False


@dataclass
class StepEmitContext:
    """Parameters and mutable operand state for emitting an elementwise step block."""

    in_map: dict[str, dict[str, Any]]
    out_map: dict[str, dict[str, Any]]
    srf_map: dict[str, dict[str, Any]]
    defined_vars: set[str]
    indent: str
    col_expr: str
    row_expr: str
    valid_expr: str
    use_linear: bool
    full_128_only: bool
    allow_stores: bool
    hc_local_col_expr: str = "d"
    hc_weight_var: str = "w_s"
    loaded_tensors: dict[tuple[str, str], str] = field(default_factory=dict)


@dataclass(frozen=True)
class NormKernelSpec:
    """Validated metadata for emitting a fused (grouped) RMSNorm kernel."""

    vr: dict[str, Any]
    pre_steps: list[dict[str, Any]]
    norm_step: dict[str, Any]
    post_steps: list[dict[str, Any]]
    norm_in: str
    norm_gamma: str
    norm_out_id: str
    norm_store: str | None
    eps_expr: str
    woff_expr: str
    two_step: bool
    has_group: bool
    hc_step: dict[str, Any] | None
    hc_scale_expr: str
    hc_y_name: str
    hc_inj_name: str
    need_linear: bool


def _check_ident(name: str, kind: str) -> str:
    if not isinstance(name, str) or not _IDENT_RE.match(name) or name in _C_KEYWORDS:
        raise CodegenError(f"Invalid C identifier for {kind}: {name!r}")
    return name


def _fmt_f32(val: float) -> str:
    v = float(val)
    if math.isclose(v, 0.0, abs_tol=0.0):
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

_HELPER_SNIPPETS: dict[str, str] = {
    "need_reduce": """// Pure-VPU 6-step butterfly add reduction (ZERO SFU LUTs -> .tpc_metadata[4] == 0x00).
static inline float64 banz_cg_reduce_add_f32_nolut(float64 x) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}
""",
    "need_bcast0": """// Pure-VPU broadcast of lane 0 across all 64 FP32 lanes (ZERO SFU LUTs).
static inline float64 banz_cg_bcast_lane0_f32(float64 v) {
  float64 g = v_f32_mov_dual_group_all_b(v, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  g = v_f32_mov_group_b(g, 0xFFFFFFFFu,
                        SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                            SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                        g);
  return v_f32_shuffle_b(g, (uchar256)((uint64)(0x80u * 0x01010101u)), 0, 0);
}
""",
    "need_ld_bf16_swz": """static inline float128 banz_cg_ld_bf16_f32(tensor t, int5 pos, int valid) {
  const bfloat128 raw = (valid == 128)
                            ? v_bf16_ld_tnsr_b(pos, t)
                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
  return v_convert_bf16_to_f32_all_b(raw);
}
""",
    "need_ld_bf16_lin": """static inline float128 banz_cg_ld_bf16_f32_lin(tensor t, int5 pos, int valid) {
  const bfloat128 raw = (valid == 128)
                            ? v_bf16_ld_tnsr_b(pos, t)
                            : v_bf16_ld_tnsr_partial_b(pos, t, (char)(valid - 1), 0);
  return convert_bfloat128_to_float128(raw, SW_LINEAR);
}
""",
    "need_st_bf16_swz": """static inline void banz_cg_st_f32_bf16(tensor t, int5 pos, float128 v, int valid) {
  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(pos, t, obf);
  } else {
    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);
  }
}
""",
    "need_st_bf16_lin": """static inline void banz_cg_st_f32_bf16_lin(tensor t, int5 pos, float128 v, int valid) {
  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_LINEAR | SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(pos, t, obf);
  } else {
    v_bf16_st_tnsr_partial(pos, t, obf, (char)(valid - 1), 0);
  }
}
""",
    "need_ld_f32": """static inline float128 banz_cg_ld_f32_pair(tensor t, int col, int row, int valid) {
  const int c0 = s_i32_min(64, valid);
  const int5 p0 = {col, row, 0, 0, 0};
  const float64 v0 = (c0 == 64)
                         ? v_f32_ld_tnsr_b(p0, t)
                         : v_f32_ld_tnsr_partial_b(p0, t, (char)(c0 - 1), 0);
  float64 v1 = 0.0f;
  if (valid > 64) {
    const int c1 = valid - 64;
    const int5 p1 = {col + 64, row, 0, 0, 0};
    v1 = (c1 == 64)
             ? v_f32_ld_tnsr_b(p1, t)
             : v_f32_ld_tnsr_partial_b(p1, t, (char)(c1 - 1), 0);
  }
  return (float128){v0, v1};
}
""",
    "need_st_f32": """static inline void banz_cg_st_f32_pair(tensor t, int col, int row, float128 v, int valid) {
  const int c0 = s_i32_min(64, valid);
  const int5 p0 = {col, row, 0, 0, 0};
  if (c0 == 64) {
    v_f32_st_tnsr(p0, t, v.v1);
  } else {
    v_f32_st_tnsr_partial(p0, t, v.v1, (char)(c0 - 1), 0);
  }
  if (valid > 64) {
    const int c1 = valid - 64;
    const int5 p1 = {col + 64, row, 0, 0, 0};
    if (c1 == 64) {
      v_f32_st_tnsr(p1, t, v.v2);
    } else {
      v_f32_st_tnsr_partial(p1, t, v.v2, (char)(c1 - 1), 0);
    }
  }
}
""",
    "need_silu": """static inline float128 banz_cg_silu_f128(float128 x) {
  float64 o0 = 0.0f;
  float64 o1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 2; ++h) {
    const float64 z = (h == 0) ? x.v1 : x.v2;
    const float64 y = z * tpc_sigmoid_f32_safe(z);
    if (h == 0) o0 = y;
    else        o1 = y;
  }
  return (float128){o0, o1};
}
""",
    "need_sigmoid": """static inline float128 banz_cg_sigmoid_f128(float128 x) {
  float64 o0 = 0.0f;
  float64 o1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 2; ++h) {
    const float64 z = (h == 0) ? x.v1 : x.v2;
    const float64 y = tpc_sigmoid_f32_safe(z);
    if (h == 0) o0 = y;
    else        o1 = y;
  }
  return (float128){o0, o1};
}
""",
}


# ---------------------------------------------------------------------------
# Recipe Validation & Code Generation
# ---------------------------------------------------------------------------

def _validate_tensor_specs(
    specs: list[Any],
    kind: str,
    allowed_ranks: tuple[int, ...],
    seen_params: set[str],
    *,
    include_alias: bool = False,
) -> dict[str, dict[str, Any]]:
    tensor_map: dict[str, dict[str, Any]] = {}
    for spec in specs:
        nm = _check_ident(spec["name"], f"{kind} tensor")
        dt = str(spec.get("dtype", "bf16")).lower()
        rank = int(spec.get("rank", 2))
        if dt not in ("bf16", "f32"):
            raise CodegenError(f"Unsupported {kind} dtype {dt!r} for {nm} (use bf16 or f32)")
        if rank not in allowed_ranks:
            raise CodegenError(f"Unsupported {kind} rank {rank} for {nm} (allowed: {allowed_ranks})")
        if nm in seen_params:
            raise CodegenError(f"Duplicate parameter name: {nm}")
        seen_params.add(nm)
        entry: dict[str, Any] = {"name": nm, "dtype": dt, "rank": rank}
        if include_alias:
            entry["may_alias"] = spec.get("may_alias")
        tensor_map[nm] = entry
    return tensor_map


def _validate_srfs(srfs: list[Any], seen_params: set[str]) -> dict[str, dict[str, Any]]:
    srf_map: dict[str, dict[str, Any]] = {}
    for spec in srfs:
        nm = _check_ident(spec["name"], "SRF parameter")
        ty = str(spec.get("type", "float")).lower()
        if ty not in ("int", "float"):
            raise CodegenError(f"Unsupported SRF type {ty!r} for {nm} (use int or float)")
        if nm in seen_params:
            raise CodegenError(f"Duplicate parameter name: {nm}")
        seen_params.add(nm)
        srf_map[nm] = {"name": nm, "type": ty, "default": spec.get("default")}
    return srf_map


def _validate_steps(steps: list[Any], out_map: dict[str, dict[str, Any]]) -> tuple[int | None, int | None]:
    errors: list[str] = []
    norm_indices: list[int] = []
    hc_indices: list[int] = []
    for idx, st in enumerate(steps):
        if not isinstance(st, dict):
            errors.append(f"Step {idx} must be a JSON object")
            continue
        op = str(st.get("op", ""))
        if op not in SUPPORTED_OPS:
            errors.append(f"Step {idx}: unsupported op {op!r}; supported: {sorted(SUPPORTED_OPS)}")
        _check_ident(st["out"], f"step[{idx}].out")
        dest_key = st.get("store")
        if dest_key is not None and out_map.get(str(dest_key)) is None:
            errors.append(f"Step {idx}: store target {dest_key!r} not declared in outputs")
        if op == "rms_norm":
            norm_indices.append(idx)
        elif op == "hc_post_inject":
            hc_indices.append(idx)
    if len(norm_indices) > 1:
        errors.append("At most one `rms_norm` reduction barrier is supported per fused kernel")
    if len(hc_indices) > 1:
        errors.append("At most one `hc_post_inject` op is supported per fused kernel")
    if hc_indices and norm_indices and hc_indices[0] > norm_indices[0]:
        errors.append("`hc_post_inject` must precede `rms_norm` in fused recipe")
    if errors:
        raise CodegenError("; ".join(errors))
    return (norm_indices[0] if norm_indices else None), (hc_indices[0] if hc_indices else None)


def _require_recipe_lists(recipe: Any) -> tuple[str, list[Any], list[Any], list[Any], list[Any]]:
    if not isinstance(recipe, dict):
        raise CodegenError("Recipe root must be a JSON object")
    kname = _check_ident(str(recipe.get("name", "")), "recipe.name")
    inputs = recipe.get("inputs")
    outputs = recipe.get("outputs")
    steps = recipe.get("steps")
    srfs = recipe.get("srfs", [])
    bad_fields = [
        lbl
        for lbl, val, non_empty in (
            ("inputs", inputs, True),
            ("outputs", outputs, True),
            ("steps", steps, True),
            ("srfs", srfs, False),
        )
        if not isinstance(val, list) or (non_empty and not val)
    ]
    if bad_fields:
        raise CodegenError(f"Recipe missing or invalid list field(s): {bad_fields}")
    return kname, inputs, outputs, steps, srfs


def validate_recipe(recipe: dict[str, Any]) -> dict[str, Any]:
    """Validate a declarative JSON fusion recipe and return normalized metadata."""
    kname, inputs, outputs, steps, srfs = _require_recipe_lists(recipe)
    seen_params: set[str] = set()
    in_map = _validate_tensor_specs(inputs, "input", (1, 2), seen_params)
    out_map = _validate_tensor_specs(outputs, "output", (2,), seen_params, include_alias=True)
    srf_map = _validate_srfs(srfs, seen_params)
    norm_idx, hc_idx = _validate_steps(steps, out_map)

    vlm_elems = int(recipe.get("vlm_cache_elems", DEFAULT_VLM_CACHE_ELEMS))
    if vlm_elems <= 0 or (vlm_elems & 127) != 0 or vlm_elems > MAX_VLM_CACHE_ELEMS:
        raise CodegenError(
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
        "norm_idx": norm_idx,
        "hc_idx": hc_idx,
        "vlm_cache_elems": vlm_elems,
    }


def _scalar_expr(
    step: dict[str, Any],
    srf_key: str,
    val_key: str,
    default: float,
    srf_map: dict[str, dict[str, Any]],
) -> str:
    if (sn_raw := step.get(srf_key)) is not None:
        sn = str(sn_raw)
        if sn not in srf_map or srf_map[sn]["type"] != "float":
            raise CodegenError(f"Expected float SRF {sn!r} for {srf_key}")
        return sn
    return _fmt_f32(float(step.get(val_key, default)))


def _emit_helpers(flags: HelperFlags) -> list[str]:
    """Emit all requested inline TPC-C helper definitions in deterministic order."""
    lines: list[str] = []
    for key, snippet in _HELPER_SNIPPETS.items():
        if getattr(flags, key):
            lines.extend(snippet.split("\n"))
    return lines


def _format_main_signature(
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
    srfs: list[dict[str, Any]],
) -> list[str]:
    """Format the TPC-C `void main(...)` parameter signature lines."""
    sig_params = [f"tensor {x['name']}" for x in inputs]
    sig_params.extend(f"tensor {x['name']}" for x in outputs)
    sig_params.extend(f"{s['type']} {s['name']}" for s in srfs)
    out = [f"void main({sig_params[0]}" + ("," if len(sig_params) > 1 else ") {")]
    for idx in range(1, len(sig_params)):
        sfx = "," if idx + 1 < len(sig_params) else ") {"
        out.append(f"          {sig_params[idx]}{sfx}")
    return out


def _resolve_operand(
    ctx: StepEmitContext,
    lines: list[str],
    name: str,
    *,
    is_1d: bool = False,
    override_col: str | None = None,
) -> str:
    """Resolve an SSA value or emit a cached tensor load into `lines`."""
    if name in ctx.defined_vars:
        return f"v_{name}"
    if name not in ctx.in_map:
        raise CodegenError(f"Reference to undefined tensor/SSA value: {name!r}")
    spec = ctx.in_map[name]
    c_e = override_col if override_col is not None else ctx.col_expr
    r_e = "0" if (is_1d or spec["rank"] == 1) else ctx.row_expr
    key = (name, f"{c_e}|{r_e}")
    if key in ctx.loaded_tensors:
        return ctx.loaded_tensors[key]
    var = f"ld_{name}_{len(ctx.loaded_tensors)}"
    if spec["dtype"] == "f32":
        lines.append(f"{ctx.indent}const float128 {var} = banz_cg_ld_f32_pair({name}, {c_e}, {r_e}, {ctx.valid_expr});")
    elif ctx.full_128_only:
        conv = (
            f"convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){{{c_e}, {r_e}, 0, 0, 0}}, {name}), SW_LINEAR)"
            if ctx.use_linear
            else f"v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){{{c_e}, {r_e}, 0, 0, 0}}, {name}))"
        )
        lines.append(f"{ctx.indent}const float128 {var} = {conv};")
    else:
        fn = "banz_cg_ld_bf16_f32_lin" if ctx.use_linear else "banz_cg_ld_bf16_f32"
        lines.append(
            f"{ctx.indent}const float128 {var} = {fn}({name}, (int5){{{c_e}, {r_e}, 0, 0, 0}}, {ctx.valid_expr});"
        )
    ctx.loaded_tensors[key] = var
    return var


def _emit_store_stmt(
    ctx: StepEmitContext,
    lines: list[str],
    out_name: str,
    var_name: str,
    bf_var: str | None = None,
) -> None:
    """Emit tensor store statement(s) respecting dtype, partial tails, and alignment."""
    if not ctx.allow_stores:
        return
    ospec = ctx.out_map[out_name]
    pos = f"(int5){{{ctx.col_expr}, {ctx.row_expr}, 0, 0, 0}}"
    if ospec["dtype"] == "f32":
        st_args = f"{out_name}, {ctx.col_expr}, {ctx.row_expr}, {var_name}, {ctx.valid_expr}"
        lines.append(f"{ctx.indent}banz_cg_st_f32_pair({st_args});")
        return
    if bf_var is not None:
        if ctx.full_128_only:
            lines.append(f"{ctx.indent}v_bf16_st_tnsr({pos}, {out_name}, {bf_var});")
            return
        partial_call = (
            f"v_bf16_st_tnsr_partial({pos}, {out_name}, {bf_var}, (char)({ctx.valid_expr} - 1), 0);"
        )
        lines.extend([
            f"{ctx.indent}if ({ctx.valid_expr} == 128) {{",
            f"{ctx.indent}  v_bf16_st_tnsr({pos}, {out_name}, {bf_var});",
            f"{ctx.indent}}} else {{",
            f"{ctx.indent}  {partial_call}",
            f"{ctx.indent}}}",
        ])
        return
    if ctx.full_128_only:
        sw = "SW_LINEAR | SW_RHNE" if ctx.use_linear else "SW_RHNE"
        lines.append(
            f"{ctx.indent}v_bf16_st_tnsr({pos}, {out_name}, convert_float128_to_bfloat128({var_name}, {sw}));"
        )
        return
    fn = "banz_cg_st_f32_bf16_lin" if ctx.use_linear else "banz_cg_st_f32_bf16"
    lines.append(f"{ctx.indent}{fn}({out_name}, {pos}, {var_name}, {ctx.valid_expr});")


def _emit_round_bf16_pair(
    ctx: StepEmitContext,
    lines: list[str],
    out_id: str,
    rhs_expr: str,
    round_bf16: bool,
) -> str | None:
    """Emit optional BF16 RHNE round-trip for hc_post_inject or residual_add."""
    vout = f"v_{out_id}"
    if not round_bf16:
        lines.append(f"{ctx.indent}const float128 {vout} = {rhs_expr};")
        return None
    sw = "SW_LINEAR | SW_RHNE" if ctx.use_linear else "SW_RHNE"
    bf_var = f"bf_{out_id}"
    lines.append(f"{ctx.indent}const float128 raw_{out_id} = {rhs_expr};")
    lines.append(f"{ctx.indent}const bfloat128 {bf_var} = convert_float128_to_bfloat128(raw_{out_id}, {sw});")
    if ctx.use_linear:
        lines.append(f"{ctx.indent}const float128 {vout} = convert_bfloat128_to_float128({bf_var}, SW_LINEAR);")
    else:
        lines.append(f"{ctx.indent}const float128 {vout} = v_convert_bf16_to_f32_all_b({bf_var});")
    return bf_var


def _emit_single_op(ctx: StepEmitContext, st: dict[str, Any], lines: list[str]) -> str | None:
    """Emit C statements for one elementwise step; return optional `bf_*` variable name."""
    op = st["op"]
    out_id = st["out"]
    vout = f"v_{out_id}"
    match op:
        case "hc_post_inject":
            vh = _resolve_operand(ctx, lines, st["h"])
            vy = _resolve_operand(ctx, lines, st["y"], override_col=ctx.hc_local_col_expr)
            rhs = (
                f"{{v_f32_mac_b({ctx.hc_weight_var}, {vy}.v1, {vh}.v1, 0), "
                f"v_f32_mac_b({ctx.hc_weight_var}, {vy}.v2, {vh}.v2, 0)}}"
            )
            return _emit_round_bf16_pair(ctx, lines, out_id, rhs, bool(st.get("round_bf16", True)))
        case "residual_add":
            va = _resolve_operand(ctx, lines, st["a"])
            vb = _resolve_operand(ctx, lines, st["b"])
            return _emit_round_bf16_pair(
                ctx, lines, out_id, f"{{{va}.v1 + {vb}.v1, {va}.v2 + {vb}.v2}}", bool(st.get("round_bf16", True))
            )
        case "add":
            va = _resolve_operand(ctx, lines, st["a"])
            vb = _resolve_operand(ctx, lines, st["b"])
            lines.append(f"{ctx.indent}const float128 {vout} = {{{va}.v1 + {vb}.v1, {va}.v2 + {vb}.v2}};")
        case "mul":
            va = _resolve_operand(ctx, lines, st["a"])
            vb = _resolve_operand(ctx, lines, st["b"])
            lines.append(f"{ctx.indent}const float128 {vout} = {{{va}.v1 * {vb}.v1, {va}.v2 * {vb}.v2}};")
        case "bias_add":
            vx = _resolve_operand(ctx, lines, st["in"])
            vb = _resolve_operand(ctx, lines, st["bias"], is_1d=True)
            lines.append(f"{ctx.indent}const float128 {vout} = {{{vx}.v1 + {vb}.v1, {vx}.v2 + {vb}.v2}};")
        case "scale":
            vx = _resolve_operand(ctx, lines, st["in"])
            sc = _scalar_expr(st, "scale_srf", "factor", 1.0, ctx.srf_map)
            lines.append(f"{ctx.indent}const float128 {vout} = {{{vx}.v1 * ({sc}), {vx}.v2 * ({sc})}};")
        case "silu":
            vx = _resolve_operand(ctx, lines, st["in"])
            lines.append(f"{ctx.indent}const float128 {vout} = banz_cg_silu_f128({vx});")
        case "sigmoid":
            vx = _resolve_operand(ctx, lines, st["in"])
            lines.append(f"{ctx.indent}const float128 {vout} = banz_cg_sigmoid_f128({vx});")
        case "cast_bf16_f32":
            vx = _resolve_operand(ctx, lines, st["in"])
            lines.append(f"{ctx.indent}const float128 {vout} = {vx};")
        case _:
            raise CodegenError(f"Unexpected op inside elementwise block: {op!r}")
    return None


def _emit_step_block(steps: list[dict[str, Any]], ctx: StepEmitContext) -> list[str]:
    """Emit C statements evaluating a sequence of elementwise `float128` steps."""
    lines: list[str] = []
    for st in steps:
        out_id = st["out"]
        vout = f"v_{out_id}"
        bf_var = _emit_single_op(ctx, st, lines)
        ctx.defined_vars.add(out_id)
        if st.get("store"):
            _emit_store_stmt(ctx, lines, str(st["store"]), vout, bf_var=bf_var)
        lines.append(f"{ctx.indent}(void){vout};")
    return lines


def _build_file_header(kname: str, desc: str, include_path: str) -> list[str]:
    return [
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
        (
            "//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror "
            f"-Isrc -Icommon -c {kname}.c -o {kname}.o"
        ),
        "",
        f'#include "{include_path}"',
        "",
    ]


def _emit_min_dim_lines(var_name: str, dim_idx: int, tensor_names: list[str]) -> list[str]:
    """Emit `int <var_name> = min(get_dim_size(t, dim_idx), ...)` statements."""
    lines = [f"  int {var_name} = (int)get_dim_size({tensor_names[0]}, {dim_idx});"]
    for tn in tensor_names[1:]:
        lines.append(f"  {var_name} = s_i32_min({var_name}, (int)get_dim_size({tn}, {dim_idx}));")
    return lines


def _emit_index_space_vars(
    dim0_var: str,
    dim0_max: str,
    dim1_var: str = "",
    dim1_max: str = "",
) -> list[str]:
    """Emit `begin`/`end` index space declarations and clamped upper bounds."""
    lines = [
        "  const int5 begin = get_index_space_offset();",
        "  const int5 end = begin + get_index_space_size();",
    ]
    if dim1_var:
        lines.append(f"  const int {dim1_var} = s_i32_min(end[1], {dim1_max});")
    lines.append(f"  const int {dim0_var} = s_i32_min(end[0], {dim0_max});")
    return lines


def _emit_entry_header(
    vr: dict[str, Any],
    width_var: str,
    exclude_width: tuple[str, ...] = (),
) -> list[str]:
    """Emit `void main(...)` signature plus `min(get_dim_size(...))` for dim 0 and dim 1."""
    inputs, outputs = vr["inputs"], vr["outputs"]
    w_tensors = [x["name"] for x in inputs if x["name"] not in exclude_width] + [x["name"] for x in outputs]
    r_tensors = [x["name"] for x in inputs if x["rank"] == 2] + [x["name"] for x in outputs]
    lines = _format_main_signature(inputs, outputs, vr["srfs"])
    lines.extend(_emit_min_dim_lines(width_var, 0, w_tensors))
    lines.extend(_emit_min_dim_lines("rows", 1, r_tensors))
    return lines


def _select_helper_flags(
    vr: dict[str, Any],
    *,
    need_reduce: bool,
    need_bcast0: bool,
    force_linear_bf16: bool,
) -> HelperFlags:
    """Build HelperFlags from recipe tensor dtypes and op list."""
    inputs, outputs, steps = vr["inputs"], vr["outputs"], vr["steps"]
    need_bf16_in = any(x["dtype"] == "bf16" for x in inputs)
    need_bf16_out = any(x["dtype"] == "bf16" for x in outputs)
    return HelperFlags(
        need_reduce=need_reduce,
        need_bcast0=need_bcast0,
        need_ld_bf16_swz=need_bf16_in and not force_linear_bf16,
        need_ld_bf16_lin=need_bf16_in and force_linear_bf16,
        need_st_bf16_swz=need_bf16_out and not force_linear_bf16,
        need_st_bf16_lin=need_bf16_out and force_linear_bf16,
        need_ld_f32=any(x["dtype"] == "f32" for x in inputs),
        need_st_f32=any(x["dtype"] == "f32" for x in outputs),
        need_silu=any(st["op"] == "silu" for st in steps),
        need_sigmoid=any(st["op"] == "sigmoid" for st in steps),
    )


def _emit_streaming_kernel(vr: dict[str, Any], header: list[str], need_linear: bool) -> str:
    """Emit Case A: single-pass streaming elementwise fusion (no `rms_norm`)."""
    if vr["hc_idx"] is not None:
        raise CodegenError("Standalone `hc_post_inject` without `rms_norm` should use qwen4_hc_ops_bf16 mode 2")
    steps = vr["steps"]
    helpers = _emit_helpers(
        _select_helper_flags(vr, need_reduce=False, need_bcast0=False, force_linear_bf16=need_linear)
    )
    body = _emit_entry_header(vr, "width")
    body.append("  if (width <= 0 || rows <= 0) return;")
    body.extend(_emit_index_space_vars("t_end", "(width + 127) >> 7", "r_end", "rows"))
    body.extend([
        "  #pragma clang loop unroll(disable)",
        "  for (int r = begin[1]; r < r_end; ++r) {",
        "    #pragma clang loop unroll(disable)",
        "    for (int tile = begin[0]; tile < t_end; ++tile) {",
        "      const int col = tile << 7;",
        "      const int valid = s_i32_min(128, width - col);",
        "      if (valid <= 0) continue;",
    ])
    ctx = StepEmitContext(
        in_map=vr["in_map"],
        out_map=vr["out_map"],
        srf_map=vr["srf_map"],
        defined_vars=set(),
        indent="      ",
        col_expr="col",
        row_expr="r",
        valid_expr="valid",
        use_linear=need_linear,
        full_128_only=False,
        allow_stores=True,
    )
    body.extend(_emit_step_block(steps, ctx))
    body.extend(["    }", "  }", "}", ""])
    return "\n".join(header + helpers + body)


def _emit_hc_weight_lines(spec: NormKernelSpec, indent: str) -> list[str]:
    if spec.hc_step is None:
        return []
    return [
        (
            f"{indent}const bfloat128 raw_inj_bf = "
            f"v_bf16_ld_tnsr_partial_b((int5){{s, r, 0, 0, 0}}, {spec.hc_inj_name}, 0, 0);"
        ),
        (
            f"{indent}const float64 raw_inj_f = "
            f"convert_bfloat128_to_float128(raw_inj_bf, SW_LINEAR).v1 * ({spec.hc_scale_expr});"
        ),
        f"{indent}const float64 w_s = banz_cg_bcast_lane0_f32(2.0f * tpc_sigmoid_f32_safe(raw_inj_f));",
    ]


def _emit_norm_scale_lines(
    spec: NormKernelSpec,
    indent: str,
    valid_e: str,
    use_lin: bool,
    full_only: bool,
) -> list[str]:
    """Emit gamma load, RMS scaling, optional two-step rounding, store, and post-steps."""
    out_l: list[str] = []
    vr = spec.vr
    g_spec = vr["in_map"][spec.norm_gamma]
    if g_spec["dtype"] == "f32":
        out_l.append(f"{indent}const float128 wg = banz_cg_ld_f32_pair({spec.norm_gamma}, col, 0, {valid_e});")
    elif full_only:
        conv = (
            f"convert_bfloat128_to_float128(v_bf16_ld_tnsr_b((int5){{col, 0, 0, 0, 0}}, {spec.norm_gamma}), SW_LINEAR)"
            if use_lin
            else f"v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){{col, 0, 0, 0, 0}}, {spec.norm_gamma}))"
        )
        out_l.append(f"{indent}const float128 wg = {conv};")
    else:
        out_l.append(
            f"{indent}const float128 wg = banz_cg_ld_bf16_f32_lin("
            f"{spec.norm_gamma}, (int5){{col, 0, 0, 0, 0}}, {valid_e});"
        )
    out_l.append(f"{indent}float128 n_f = {{x_val.v1 * inv_rms, x_val.v2 * inv_rms}};")
    if spec.two_step:
        sw = "SW_LINEAR | SW_RHNE" if use_lin else "SW_RHNE"
        if use_lin:
            out_l.append(
                f"{indent}n_f = convert_bfloat128_to_float128("
                f"convert_float128_to_bfloat128(n_f, {sw}), SW_LINEAR);"
            )
        else:
            out_l.append(f"{indent}n_f = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(n_f, {sw}));")
    out_l.append(
        f"{indent}const float128 v_{spec.norm_out_id} = {{"
        f"n_f.v1 * (wg.v1 + ({spec.woff_expr})), "
        f"n_f.v2 * (wg.v2 + ({spec.woff_expr}))}};"
    )
    if spec.norm_store:
        ospec = vr["out_map"][spec.norm_store]
        if ospec["dtype"] == "f32":
            out_l.append(
                f"{indent}banz_cg_st_f32_pair({spec.norm_store}, col, r, v_{spec.norm_out_id}, {valid_e});"
            )
        elif full_only:
            sw = "SW_LINEAR | SW_RHNE" if use_lin else "SW_RHNE"
            out_l.append(
                f"{indent}v_bf16_st_tnsr((int5){{col, r, 0, 0, 0}}, {spec.norm_store}, "
                f"convert_float128_to_bfloat128(v_{spec.norm_out_id}, {sw}));"
            )
        else:
            out_l.append(
                f"{indent}banz_cg_st_f32_bf16_lin({spec.norm_store}, (int5){{col, r, 0, 0, 0}}, "
                f"v_{spec.norm_out_id}, {valid_e});"
            )
    out_l.append(f"{indent}(void)v_{spec.norm_out_id};")
    if spec.post_steps:
        post_ctx = StepEmitContext(
            in_map=vr["in_map"],
            out_map=vr["out_map"],
            srf_map=vr["srf_map"],
            defined_vars={spec.norm_out_id},
            indent=indent,
            col_expr="col",
            row_expr="r",
            valid_expr=valid_e,
            use_linear=use_lin,
            full_128_only=full_only,
            allow_stores=True,
        )
        out_l.extend(_emit_step_block(spec.post_steps, post_ctx))
    return out_l


def _emit_pre_norm_value(
    spec: NormKernelSpec,
    indent: str,
    target_decl: str,
    *,
    valid_expr: str,
    use_linear: bool,
    full_128_only: bool,
    allow_stores: bool,
) -> list[str]:
    """Emit pre-norm evaluation or direct load into `target_decl` (e.g. `const bfloat128 x_bf`)."""
    vr = spec.vr
    lines: list[str] = []
    if spec.pre_steps:
        ctx = StepEmitContext(
            in_map=vr["in_map"],
            out_map=vr["out_map"],
            srf_map=vr["srf_map"],
            defined_vars=set(),
            indent=indent,
            col_expr="col",
            row_expr="r",
            valid_expr=valid_expr,
            use_linear=use_linear,
            full_128_only=full_128_only,
            allow_stores=allow_stores,
        )
        lines.extend(_emit_step_block(spec.pre_steps, ctx))
        if (
            (last_st := next((x for x in reversed(spec.pre_steps) if x["out"] == spec.norm_in), None)) is not None
            and last_st["op"] in ("hc_post_inject", "residual_add")
            and last_st.get("round_bf16", True)
        ):
            lines.append(f"{indent}{target_decl} = bf_{spec.norm_in};")
        else:
            sw = "SW_LINEAR | SW_RHNE" if use_linear else "SW_RHNE"
            lines.append(f"{indent}{target_decl} = convert_float128_to_bfloat128(v_{spec.norm_in}, {sw});")
        return lines

    if vr["in_map"][spec.norm_in]["dtype"] == "f32":
        tmp_name = "x_f" if full_128_only else ("x_in_f" if target_decl.startswith("const") else "x_in2")
        lines.append(f"{indent}const float128 {tmp_name} = banz_cg_ld_f32_pair({spec.norm_in}, col, r, {valid_expr});")
        lines.append(f"{indent}{target_decl} = convert_float128_to_bfloat128({tmp_name}, SW_LINEAR | SW_RHNE);")
    elif full_128_only:
        lines.append(f"{indent}{target_decl} = v_bf16_ld_tnsr_b((int5){{col, r, 0, 0, 0}}, {spec.norm_in});")
    else:
        lines.append(
            f"{indent}{target_decl} = (valid == 128) "
            f"? v_bf16_ld_tnsr_b((int5){{col, r, 0, 0, 0}}, {spec.norm_in}) "
            f": v_bf16_ld_tnsr_partial_b((int5){{col, r, 0, 0, 0}}, {spec.norm_in}, (char)(valid - 1), 0);"
        )
    return lines


def _emit_norm_preamble(spec: NormKernelSpec) -> list[str]:
    """Emit dimension guards, group bounds, and VLM cache declaration for Case B."""
    vr = spec.vr
    body = _emit_entry_header(vr, "total_w", exclude_width=(spec.hc_y_name, spec.hc_inj_name))

    if spec.has_group:
        fb_g = f"(int)get_dim_size({spec.hc_y_name}, 0)" if spec.hc_step is not None else "total_w"
        if (gsrf_raw := spec.norm_step.get("group_size_srf")) is not None:
            gsrf = str(gsrf_raw)
            if gsrf not in vr["srf_map"] or vr["srf_map"][gsrf]["type"] != "int":
                raise CodegenError(f"Expected int SRF {gsrf!r} for group_size_srf")
            body.append(f"  const int G = ({gsrf} > 0) ? {gsrf} : {fb_g};")
        else:
            g_const = int(spec.norm_step.get("group_size", 0) or 0)
            body.append(f"  const int G = {g_const if g_const > 0 else fb_g};")
        body.extend(["  if (G <= 0 || total_w < G || rows <= 0) return;", "  const int S = total_w / G;"])
        if spec.hc_step is not None:
            body.append(f"  if ((int)get_dim_size({spec.hc_y_name}, 0) < G) return;")
            body.append(f"  if ((int)get_dim_size({spec.hc_inj_name}, 0) < S) return;")
        body.extend([
            "  const int5 begin = get_index_space_offset();",
            "  const int5 end = begin + get_index_space_size();",
            "  const int s_end = s_i32_min(end[0], S);",
            "  const int r_end = s_i32_min(end[1], rows);",
        ])
    else:
        body.append("  const int G = total_w;")
        body.append("  if (G <= 0 || rows <= 0) return;")
        body.extend(_emit_index_space_vars("r_end", "rows"))
    body.extend([
        "  const float64 inv_g = tpc_rcp_nonneg_f32((float64)(float)G);",
        f"  bfloat128 saved[{vr['vlm_cache_elems'] // 128}];",
        "",
    ])
    return body


def _emit_d_tile_loop_open(indent: str) -> list[str]:
    """Emit the 128-element tile loop header over dimension G."""
    return [
        f"{indent}#pragma clang loop unroll(disable)",
        f"{indent}for (int d = 0; d < G; d += 128) {{",
        f"{indent}  const int col = base_d + d;",
    ]


def _emit_norm_loop_header(spec: NormKernelSpec, outer_ind: str) -> tuple[list[str], str]:
    """Emit outer row loop and optional group loop opening, returning (lines, body_indent)."""
    lines = [
        f"{outer_ind}#pragma clang loop unroll(disable)",
        f"{outer_ind}for (int r = {'begin[1]' if spec.has_group else 'begin[0]'}; r < r_end; ++r) {{",
    ]
    if spec.has_group:
        lines.extend([
            f"{outer_ind}  #pragma clang loop unroll(disable)",
            f"{outer_ind}  for (int s = begin[0]; s < s_end; ++s) {{",
            f"{outer_ind}    const int base_d = s * G;",
        ])
        inner_ind = outer_ind + "    "
    else:
        lines.append(f"{outer_ind}  const int base_d = 0;")
        inner_ind = outer_ind + "  "
    lines.extend(_emit_hc_weight_lines(spec, inner_ind))
    lines.append(f"{inner_ind}float128 ss = {{(float64)0.0f, (float64)0.0f}};")
    lines.extend(_emit_d_tile_loop_open(inner_ind))
    return lines, inner_ind


def _emit_norm_fast_path(spec: NormKernelSpec) -> list[str]:
    """Emit VLM-cached fast path for `(G & 127) == 0 && G <= vlm_elems`."""
    vlm_elems = spec.vr["vlm_cache_elems"]
    fast_lin = spec.need_linear
    loop_hdr, inner_ind = _emit_norm_loop_header(spec, "    ")
    body = [f"  if ((G & 127) == 0 && G <= {vlm_elems}) {{"] + loop_hdr
    body.extend(
        _emit_pre_norm_value(
            spec,
            inner_ind + "  ",
            "const bfloat128 x_bf",
            valid_expr="128",
            use_linear=fast_lin,
            full_128_only=True,
            allow_stores=True,
        )
    )
    body.extend([
        f"{inner_ind}  saved[d >> 7] = x_bf;",
        f"{inner_ind}  ss = v_bf16_mac_acc32_b(x_bf, x_bf, ss);",
        f"{inner_ind}}}",
        f"{inner_ind}const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);",
        f"{inner_ind}const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + ({spec.eps_expr}));",
    ])
    body.extend(_emit_d_tile_loop_open(inner_ind))
    body.append(
        f"{inner_ind}  const float128 x_val = convert_bfloat128_to_float128(saved[d >> 7], SW_LINEAR);"
        if fast_lin
        else f"{inner_ind}  const float128 x_val = v_convert_bf16_to_f32_all_b(saved[d >> 7]);"
    )
    body.extend(_emit_norm_scale_lines(spec, inner_ind + "  ", "128", fast_lin, True))
    body.append(f"{inner_ind}}}")
    if spec.has_group:
        body.append("      }")
    body.extend(["    }", "    return;", "  }", ""])
    return body


def _emit_norm_fallback_pass2(spec: NormKernelSpec, fb_ind: str) -> list[str]:
    """Emit pass 2 of the general fallback path (VLM read or alias-safe recompute + scale)."""
    vlm_elems = spec.vr["vlm_cache_elems"]
    body = [
        f"{fb_ind}const float64 total_sq = banz_cg_reduce_add_f32_nolut(ss.v1 + ss.v2);",
        f"{fb_ind}const float64 inv_rms = tpc_rsqrt_f32_safe(total_sq * inv_g + ({spec.eps_expr}));",
    ]
    body.extend(_emit_d_tile_loop_open(fb_ind))
    body.extend([
        f"{fb_ind}  const int valid = s_i32_min(128, G - d);",
        f"{fb_ind}  bfloat128 r_bf;",
        f"{fb_ind}  if (d < {vlm_elems}) {{",
        f"{fb_ind}    r_bf = saved[d >> 7];",
        f"{fb_ind}  }} else {{",
    ])
    body.extend(
        _emit_pre_norm_value(
            spec,
            fb_ind + "    ",
            "r_bf",
            valid_expr="valid",
            use_linear=True,
            full_128_only=False,
            allow_stores=True,
        )
    )
    body.append(f"{fb_ind}  }}")
    body.append(f"{fb_ind}  const float128 x_val = convert_bfloat128_to_float128(r_bf, SW_LINEAR);")
    body.extend(_emit_norm_scale_lines(spec, fb_ind + "  ", "valid", True, False))
    body.append(f"{fb_ind}}}")
    if spec.has_group:
        body.append("    }")
    body.extend(["  }", "}", ""])
    return body


def _emit_norm_fallback_path(spec: NormKernelSpec) -> list[str]:
    """Emit general alias-safe fallback path for non-128-aligned `G` or `G > vlm_elems`."""
    vlm_elems = spec.vr["vlm_cache_elems"]
    out_map = spec.vr["out_map"]
    loop_hdr, fb_ind = _emit_norm_loop_header(spec, "  ")
    body = ["  const int64 lanes = (int64)read_lane_id_4b_b();"] + loop_hdr
    body.append(f"{fb_ind}  const int valid = s_i32_min(128, G - d);")
    body.extend(
        _emit_pre_norm_value(
            spec,
            fb_ind + "  ",
            "const bfloat128 x_bf",
            valid_expr="valid",
            use_linear=True,
            full_128_only=False,
            allow_stores=False,
        )
    )
    if spec.pre_steps:
        body.append(f"{fb_ind}  if (d < {vlm_elems}) {{")
        body.append(f"{fb_ind}    saved[d >> 7] = x_bf;")
        for pst in spec.pre_steps:
            if (store_name := pst.get("store")) is None:
                continue
            snm = str(store_name)
            if out_map[snm]["dtype"] == "f32":
                body.append(f"{fb_ind}    banz_cg_st_f32_pair({snm}, col, r, v_{pst['out']}, valid);")
            else:
                body.append(
                    f"{fb_ind}    banz_cg_st_f32_bf16_lin("
                    f"{snm}, (int5){{col, r, 0, 0, 0}}, v_{pst['out']}, valid);"
                )
        body.append(f"{fb_ind}  }}")
    else:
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
    ])
    body.extend(_emit_norm_fallback_pass2(spec, fb_ind))
    return body


def _emit_norm_kernel(vr: dict[str, Any], header: list[str], need_linear: bool) -> str:
    """Emit Case B: fused pre-op + (grouped) RMSNorm + post-op kernel."""
    steps = vr["steps"]
    norm_idx = vr["norm_idx"]
    hc_idx = vr["hc_idx"]
    norm_step = steps[norm_idx]
    norm_gamma = str(norm_step["gamma"])
    if norm_gamma not in vr["in_map"]:
        raise CodegenError(f"rms_norm gamma tensor {norm_gamma!r} not in recipe inputs")
    hc_step = steps[hc_idx] if hc_idx is not None else None
    spec = NormKernelSpec(
        vr=vr,
        pre_steps=steps[:norm_idx],
        norm_step=norm_step,
        post_steps=steps[norm_idx + 1 :],
        norm_in=str(norm_step["in"]),
        norm_gamma=norm_gamma,
        norm_out_id=str(norm_step["out"]),
        norm_store=str(norm_step["store"]) if norm_step.get("store") else None,
        eps_expr=_scalar_expr(norm_step, "eps_srf", "epsilon", 1e-6, vr["srf_map"]),
        woff_expr=_scalar_expr(norm_step, "weight_offset_srf", "weight_offset", 0.0, vr["srf_map"]),
        two_step=bool(norm_step.get("two_step_rounding", False)),
        has_group=(
            ("group_size_srf" in norm_step)
            or (int(norm_step.get("group_size", 0) or 0) > 0)
            or (hc_idx is not None)
        ),
        hc_step=hc_step,
        hc_scale_expr=(
            _scalar_expr(hc_step, "scale_srf", "scale", 0.25, vr["srf_map"])
            if hc_step is not None
            else "0.25f"
        ),
        hc_y_name=str(hc_step["y"]) if hc_step is not None else "",
        hc_inj_name=str(hc_step["raw_inj"]) if hc_step is not None else "",
        need_linear=need_linear,
    )
    helpers = _emit_helpers(
        _select_helper_flags(vr, need_reduce=True, need_bcast0=(hc_step is not None), force_linear_bf16=True)
    )
    body = _emit_norm_preamble(spec) + _emit_norm_fast_path(spec) + _emit_norm_fallback_path(spec)
    return "\n".join(header + helpers + body)


def generate_tpc_c(recipe: dict[str, Any], include_path: str = DEFAULT_COMMON_INCLUDE) -> str:
    """Compile a declarative JSON fusion recipe into clean-room Apache-2.0 Gaudi 2 TPC-C source."""
    vr = validate_recipe(recipe)
    need_linear = (
        any(x["dtype"] == "f32" for x in vr["inputs"])
        or any(x["dtype"] == "f32" for x in vr["outputs"])
        or any(st["op"] == "cast_bf16_f32" for st in vr["steps"])
    )
    header = _build_file_header(vr["name"], vr["description"], include_path)
    if vr["norm_idx"] is None:
        return _emit_streaming_kernel(vr, header, need_linear)
    return _emit_norm_kernel(vr, header, need_linear)


# ---------------------------------------------------------------------------
# Static Safety Linter & Pure-Python ELF Verifier
# ---------------------------------------------------------------------------

def _split_top_level_args(args_str: str) -> list[str]:
    """Split a C argument list on top-level commas, respecting nested `()` and `{}`."""
    parts: list[str] = []
    depth_p = 0
    depth_b = 0
    cur: list[str] = []
    for ch in args_str:
        match ch:
            case "(":
                depth_p += 1
            case ")":
                depth_p -= 1
            case "{":
                depth_b += 1
            case "}":
                depth_b -= 1
            case "," if depth_p == 0 and depth_b == 0:
                parts.append("".join(cur).strip())
                cur = []
                continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur).strip())
    return parts


def lint_tpc_source(src: str) -> list[str]:
    """Static safety audit for Gaudi 2 Direct-SCAL TPC-C constraints."""
    errors: list[str] = []
    lines = src.splitlines()
    code_only = "\n".join(line.split("//", 1)[0] for line in lines)
    if not lines or "SPDX-License-Identifier: Apache-2.0" not in lines[0]:
        errors.append("Missing Apache-2.0 SPDX header on line 1")
    if "tpc_math_safe.h" not in code_only:
        errors.append("Missing #include of tpc_math_safe.h")
    if "get_dim_size(" not in code_only:
        errors.append("Missing get_dim_size bounds guard")
    for label, pat in _FORBIDDEN_PATTERNS:
        if (match := pat.search(code_only)) is not None:
            errors.append(f"Forbidden pattern ({label}): {match.group(0)!r}")
    for match in _PARTIAL_CALL_RE.finditer(code_only):
        kind = match.group(1)
        parts = _split_top_level_args(match.group(2))
        off_idx = 3 if kind == "ld" else 4
        if len(parts) <= off_idx or parts[off_idx] != "0":
            errors.append(f"Partial {kind} missing explicit `0` element offset: {match.group(0)!r}")
    return errors


def _read_elf_sh_entry(raw: bytes, sh_fmt: str, shoff: int, shentsize: int, idx: int) -> tuple[int, int, int]:
    vals = struct.unpack_from(sh_fmt, raw, shoff + idx * shentsize)
    return int(vals[0]), int(vals[4]), int(vals[5])


def _decode_shstr_entry(shstr: bytes, off: int) -> str:
    end = shstr.find(b"\x00", off)
    chunk = shstr[off:end] if end >= 0 else shstr[off:]
    return chunk.decode("ascii", errors="replace")


def inspect_tpc_elf(obj_path: Path) -> dict[str, Any]:
    """Parse ELF32/ELF64 section headers in pure Python to extract `.text`, `.rodata`, `.tpc_metadata`."""
    raw = obj_path.read_bytes()
    if len(raw) < 52 or raw[:4] != b"\x7fELF":
        raise CodegenError(f"{obj_path}: not a valid ELF file")
    ei_class = raw[4]
    if ei_class == 1:
        shoff = struct.unpack_from("<I", raw, 32)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 46)
        sh_fmt, is_64 = "<IIIIIIIIII", False
    elif ei_class == 2:
        shoff = struct.unpack_from("<Q", raw, 40)[0]
        shentsize, shnum, shstrndx = struct.unpack_from("<HHH", raw, 58)
        sh_fmt, is_64 = "<IIQQQQIIQQ", True
    else:
        raise CodegenError(f"{obj_path}: unsupported ELF class {ei_class}")

    _, str_off, str_sz = _read_elf_sh_entry(raw, sh_fmt, shoff, shentsize, shstrndx)
    shstr = raw[str_off : str_off + str_sz]

    text_size = 0
    rodata_size = 0
    meta_bytes = b""
    for idx in range(shnum):
        nm_off, s_off, s_sz = _read_elf_sh_entry(raw, sh_fmt, shoff, shentsize, idx)
        nm = _decode_shstr_entry(shstr, nm_off)
        if nm == ".text":
            text_size = s_sz
        elif nm == ".rodata" or nm.startswith(".rodata."):
            rodata_size += s_sz
        elif nm == ".tpc_metadata":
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
    """Locate the Gaudi 2 `tpc-clang` compiler binary if available."""
    if explicit:
        return explicit if Path(explicit).is_file() else None
    for cand in ("/opt/habanalabs/bin/tpc-clang", shutil.which("tpc-clang") or ""):
        if cand and Path(cand).is_file():
            return cand
    return None


def _count_disasm_lut_ops(tpc_dir: Path, o_path: Path) -> int | None:
    """Disassemble ELF object if llvm-objdump exists beside tpc-clang and count LUT ops."""
    for dump_name in ("tpc-llvm-objdump", "llvm-objdump"):
        dp = (tpc_dir / dump_name).resolve()
        if dp.is_file():
            dproc = subprocess.run(
                [str(dp), "-d", str(o_path)],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
            if dproc.returncode == 0:
                return len(_DISASM_LUT_RE.findall(dproc.stdout))
            return None
    return None


def _verify_elf_invariants(o_path: Path, info: dict[str, Any], vlm_spills: int, lut_hits: int) -> None:
    """Enforce zero-LUT, zero-rodata, zero-spill, and I-cache size invariants on compiled ELF."""
    violations: list[str] = []
    if info["meta4_int"] is not None and info["meta4_int"] != 0:
        violations.append(f".tpc_metadata[4] == {info['meta4']} (expected 0x00)")
    if info["text_bytes"] <= 0 or info["text_bytes"] >= ICACHE_LIMIT_BYTES:
        violations.append(f".text={info['text_bytes']} B outside (0, {ICACHE_LIMIT_BYTES})")
    if info["rodata_bytes"] != 0:
        violations.append(f"unexpected .rodata={info['rodata_bytes']} B (expected 0)")
    if vlm_spills != 0:
        violations.append(f"regalloc reported {vlm_spills} spills")
    if lut_hits != 0:
        violations.append(f"disassembly contains {lut_hits} SFU LUT instructions")
    if violations:
        raise CodegenCompileError(f"{o_path}: " + "; ".join(violations))


def compile_and_verify_tpc(
    c_path: Path,
    o_path: Path,
    include_dirs: list[Path],
    tpc_clang: str,
) -> dict[str, Any]:
    """Compile `.c` -> `.o` with strict Gaudi 2 flags and inspect ELF metadata + regalloc spills."""
    clang_bin = Path(tpc_clang).resolve()
    if not clang_bin.is_file():
        raise CodegenCompileError(f"tpc-clang binary not found: {clang_bin}")
    o_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(clang_bin),
        "-march=gaudi2",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Rpass-analysis=regalloc",
    ]
    for inc in include_dirs:
        cmd.extend(["-I", str(inc.resolve())])
    cmd.extend(["-c", str(c_path.resolve()), "-o", str(o_path.resolve())])

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise CodegenCompileError(
            f"tpc-clang failed ({proc.returncode}) on {c_path}:\n{proc.stdout}\n{proc.stderr}"
        )

    regalloc_lines = [ln.strip() for ln in proc.stderr.splitlines() if "spill" in ln.lower() or "reload" in ln.lower()]
    vlm_spills = len(regalloc_lines)
    info = inspect_tpc_elf(o_path)
    info["regalloc_spill_lines"] = vlm_spills
    info["regalloc_notes"] = regalloc_lines
    lut_opt = _count_disasm_lut_ops(clang_bin.parent, o_path)
    lut_hits = lut_opt if lut_opt is not None else 0
    if lut_opt is not None:
        info["disasm_lut_ops"] = lut_opt
    _verify_elf_invariants(o_path, info, vlm_spills, lut_hits)
    return info


# ---------------------------------------------------------------------------
# Self-Test
# ---------------------------------------------------------------------------

def default_selftest_dir() -> Path:
    """Return a platform-appropriate scratch directory for `--self-test`."""
    return Path(tempfile.gettempdir()) / "banz_codegen_selftest"


def _custom_selftest_recipe() -> dict[str, Any]:
    return {
        "name": "custom_norm_post_chain_f32",
        "description": (
            "Custom recipe exercising residual_add -> rms_norm -> "
            "bias_add -> silu -> scale -> cast_bf16_f32"
        ),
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


def _run_negative_selftest_guards() -> None:
    """Verify the static linter and identifier validator reject forbidden constructs."""
    hdr = '// SPDX-License-Identifier: Apache-2.0\n#include "tpc_math_safe.h"\nint x=get_dim_size(a,0); '
    bad_cases = (
        hdr + "float64 y=v_f32_reduce_add(z);",
        hdr + "v_bf16_st_tnsr_partial(p, t, v, 3, 1);",
        hdr + "v_bf16_st_tnsr(p, t, v, SW_L0CS);",
        hdr + "lookup_1c(a, 0);",
    )
    for bc in bad_cases:
        if not lint_tpc_source(bc):
            raise CodegenError(f"Linter failed to catch bad pattern: {bc}")
    rejected = False
    try:
        validate_recipe({
            "name": "bad;name",
            "inputs": [{"name": "a"}],
            "outputs": [{"name": "b"}],
            "steps": [{"op": "silu", "in": "a", "out": "c"}],
        })
    except CodegenError:
        rejected = True
    if not rejected:
        raise CodegenError("Expected CodegenError for invalid recipe identifier")


def run_self_test(work_dir: Path, tpc_clang_override: str = "", require_compile: bool = False) -> int:
    """Generate, statically lint, and optionally compile all built-in + custom TPC recipes."""
    work_dir.mkdir(parents=True, exist_ok=True)
    common_hdr = REPO_ROOT / "kernels" / "common" / "tpc_math_safe.h"
    inc_dirs = [REPO_ROOT / "kernels" / "common", REPO_ROOT / "kernels" / "src"]

    tpc_clang = find_tpc_clang(tpc_clang_override)
    if require_compile and tpc_clang is None:
        print("ERROR: --require-compile specified but tpc-clang not found", file=sys.stderr)
        return 2

    recipes = list(BUILTIN_PRESETS.values()) + [_custom_selftest_recipe()]
    compiled_count = 0
    for rec in recipes:
        rpath = work_dir / f"{rec['name']}.json"
        rpath.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
        loaded = json.loads(rpath.read_text(encoding="utf-8"))
        if (errs := lint_tpc_source(generate_tpc_c(loaded, include_path=DEFAULT_COMMON_INCLUDE))):
            raise CodegenError(f"Lint failed for {rec['name']}: {errs}")

        c_path = work_dir / f"{rec['name']}.c"
        compile_src = generate_tpc_c(
            loaded, include_path="tpc_math_safe.h" if common_hdr.is_file() else DEFAULT_COMMON_INCLUDE
        )
        if (errs2 := lint_tpc_source(compile_src)):
            raise CodegenError(f"Compile-src lint failed for {rec['name']}: {errs2}")
        c_path.write_text(compile_src, encoding="utf-8")

        if tpc_clang is not None and common_hdr.is_file():
            info = compile_and_verify_tpc(c_path, work_dir / f"{rec['name']}.o", inc_dirs, tpc_clang)
            compiled_count += 1
            print(
                f"  [PASS+ELF] {rec['name']:<34s} .text={info['text_bytes']:5d} B "
                f".rodata={info['rodata_bytes']} meta4={info['meta4']} "
                f"spills={info['regalloc_spill_lines']} lut_ops={info.get('disasm_lut_ops', 'n/a')}"
            )
        else:
            print(f"  [PASS+LINT] {rec['name']:<33s} lines={len(compile_src.splitlines()):3d} (tpc-clang absent)")

    _run_negative_selftest_guards()
    print(
        f"BANZ_CODEGEN_TPC_SELF_TEST PASS (recipes={len(recipes)}/{len(recipes)} lint_clean, "
        f"elf_compiled={compiled_count}, negative_guards=5/5)"
    )
    return 0


def _resolve_contained_output(raw_path: str) -> Path:
    """Resolve output path and reject `..` traversal escaping its base directory."""
    candidate = Path(raw_path)
    if ".." in candidate.parts:
        raise CodegenError(f"Refusing parent-traversal path: {raw_path!r}")
    base_dir = candidate.parent.resolve() if candidate.is_absolute() else Path.cwd().resolve()
    resolved = (base_dir / candidate.name if candidate.is_absolute() else base_dir / candidate).resolve()
    if not resolved.is_relative_to(base_dir):
        raise CodegenError(f"Output path {resolved} escapes base directory {base_dir}")
    return resolved


def _write_and_compile_output(args: argparse.Namespace, src: str) -> int:
    """Write generated C source to `--out` and optionally compile + verify ELF."""
    out_p = _resolve_contained_output(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(src, encoding="utf-8")
    print(f"BANZ_CODEGEN_WROTE {out_p} ({len(src.splitlines())} lines, 0 lint errors)")
    if not args.compile:
        return 0
    tc = find_tpc_clang(args.tpc_clang)
    if tc is None:
        print("ERROR: tpc-clang not found for --compile", file=sys.stderr)
        return 2
    inc_dirs = [Path(d) for d in args.include_dir] or [
        REPO_ROOT / "kernels" / "common",
        REPO_ROOT / "kernels" / "src",
    ]
    info = compile_and_verify_tpc(out_p, _resolve_contained_output(args.compile), inc_dirs, tc)
    print("BANZ_CODEGEN_ELF_OK", json.dumps(info))
    return 0


def _build_cli_parser() -> argparse.ArgumentParser:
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
    ap.add_argument(
        "--self-test",
        nargs="?",
        const="__DEFAULT__",
        default=None,
        help="Run codegen self-test (optional scratch dir)",
    )
    return ap


def _load_cli_recipe(args: argparse.Namespace) -> dict[str, Any] | None:
    """Resolve CLI `--preset` or `--recipe` into a recipe dict."""
    if args.preset:
        if args.preset not in BUILTIN_PRESETS:
            raise CodegenError(f"unknown preset {args.preset!r}; available: {sorted(BUILTIN_PRESETS)}")
        return BUILTIN_PRESETS[args.preset]
    if args.recipe:
        return json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    return None


def _execute_recipe_cli(ap: argparse.ArgumentParser, args: argparse.Namespace, recipe: dict[str, Any]) -> int:
    if args.dump_recipe:
        print(json.dumps(recipe, indent=2))
        return 0
    src = generate_tpc_c(recipe, include_path=args.include)
    if (lint_errs := lint_tpc_source(src)):
        for err in lint_errs:
            print(f"LINT_ERROR: {err}", file=sys.stderr)
        return 1
    if args.out:
        return _write_and_compile_output(args, src)
    if args.compile:
        ap.error("--compile requires --out <kernel.c>")
    sys.stdout.write(src)
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for generating, linting, and verifying Gaudi 2 TPC-C kernels."""
    ap = _build_cli_parser()
    args = ap.parse_args(argv)
    if args.list_presets:
        for nm, rec in sorted(BUILTIN_PRESETS.items()):
            print(f"  {nm:<34s} {rec['description']}")
        return 0
    if args.self_test is not None:
        st_dir = default_selftest_dir() if args.self_test == "__DEFAULT__" else Path(args.self_test).resolve()
        return run_self_test(st_dir, tpc_clang_override=args.tpc_clang, require_compile=args.require_compile)
    try:
        recipe = _load_cli_recipe(args)
    except CodegenError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    if recipe is None:
        ap.print_help()
        return 0
    return _execute_recipe_cli(ap, args, recipe)


if __name__ == "__main__":
    sys.exit(main())
