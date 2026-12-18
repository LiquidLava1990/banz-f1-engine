#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Pass-6 Gate A: Default production lever profile & policy-lock checker.

Verifies:
  1. Canonical production speed-lever expectations for GLM-5.3-Flash (including
     the 17 Pass-2/3 turbo levers cited in OPUS_VET_P6_PERF_INQUISITOR.md with
     device_route_sort=false for 19/19 128/128 exact DFlash2 parity per
     P5_LIVE_GLM53_TP4_RECEIPT.md, enable_epoch_snapshot,
     cross_layer_mme_tpc_overlap, kda_prefill_causal=false + wy_chunk_size=16
     per live Pass-5 T>=1K WY catch, mme_prefill_flash_attn) and Qwen4-35B-A3B
     (prepared_chain, enable_epoch_snapshot, mme_prefill_flash_attn, etc.)
     against models/*.json ("levers" + optional "runner_levers") and default
     member initializers in C++ EngineLevers structs.
  2. Immutable policy locks (strictly fail-closed on missing required keys):
     - Full FP8 weights: sub4_weight_unpack & fp6_weight_unpack stay "off" and
       classed "experimental" in the canonical registry.
     - 4-bit KV ceiling: enforce_4bit_kv_policy=true, kv_mode <= 4.0 b/elem,
       plus explicit audit visibility for derived BF16 KV dequant buffers
       (e.g. incr_kv_deq=on without --no-kv-deq-buf, ~20 b/e total).
     - Hardware fault gate: dynamic_edma_wd_ctxt stays hw_fault_gated / false.
     - Always-thinking policy: preserve_thinking=true (Qwen4 & GLM-5.3),
       clear_thinking=false (GLM-5.3), default reasoning_effort="high".
  3. Deploy-wrapper parity (deploy/glm53_nodeb_runner_wrap.sh and
     deploy/qwen4_nodea_runner_wrap.sh): parses live --lever k=v and CLI flags,
     compares against model JSON specs and expected live defaults, and forwards
     wrapper --lever flags into --binary --list-levers probes by default.
  4. Optional --abab-json <file>: confirms default-launch throughput is within
     <= 2.0% of stacked turbo flags.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from check_model_parity import (
    extract_cpp_struct_span,
    parse_speed_lever_catalog,
    strip_cpp_comments,
)

ALLOWED_KV_MODES_4BIT = frozenset({"int4", "fwht_int4", "pure3bit"})
_STR_LIT_RE = re.compile(r'"([^"]*)"')
_INT_LIT_RE = re.compile(r"(\d+)(?:u|ul|ull|l|ll)?", re.I)
_ENUM_TAIL_RE = re.compile(r"::([A-Za-z0-9_]+)$")
_SIGNED_INT_RE = re.compile(r"-?\d+")
_TABLE_ROW_RE = re.compile(
    r"^\s*\d+\s+([A-Za-z_][A-Za-z0-9_]*)\s+[A-Za-z_][A-Za-z0-9_]*\s+\S+\s+(\S+)\s+(\S+)\s+\S+\s*$"
)
_KV_PAIR_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)=([^\s,;]+)")
_SHELL_BRACED_VAR_RE = re.compile(r"\$\{([^}]+)\}")
_SHELL_BARE_VAR_RE = re.compile(r"\$([A-Za-z_][A-Za-z0-9_]*)")
_SHELL_ASSIGN_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.+?)\s*$")
KNOWN_KV_BITS: dict[str, float] = {
    "pure2bit": 2.125,
    "int2": 2.125,
    "pure3bit": 3.125,
    "int3": 3.125,
    "bit2_qjl1": 3.25,
    "int4": 4.0,
    "fwht_int4": 4.0,
    "int4_symmetric_group32": 4.0,
    "int4_symmetric_group256": 4.0,
    "turboquant_fwht": 4.0,
    "bit3_qjl1_425": 4.25,
    "bit3_plus_qjl1": 4.25,
    "fp8": 8.0,
    "fp8_e4m3": 8.0,
    "int8": 8.0,
    "bf16": 16.0,
    "fp16": 16.0,
    "fp32": 32.0,
}

# Tuple format: (canonical_key, runner_field_name, expected_value, group, check_in_spec_json)
GLM53_EXPECTED_LEVERS: tuple[tuple[str, str, object, str, bool], ...] = (
    # 17 Pass-2/3 turbo levers cited in OPUS_VET_P6_PERF_INQUISITOR.md
    ("prepared_chain", "prepared_chain", True, "p2_p3_turbo_17", True),
    ("batch_mla_absorb", "batch_mla_absorb", True, "p2_p3_turbo_17", True),
    ("prmoe_1box", "prmoe_1box", True, "p2_p3_turbo_17", True),
    ("moe_mla_overlap", "moe_mla_overlap", True, "p2_p3_turbo_17", True),
    ("fast_conv_commit", "fast_conv_commit", True, "p2_p3_turbo_17", True),
    ("sram_hot_act", "sram_hot_act", True, "p2_p3_turbo_17", True),
    ("dsa_dbl_buf", "dsa_dbl_buf", True, "p2_p3_turbo_17", True),
    ("h2d_coalesce", "h2d_coalesce", True, "p2_p3_turbo_17", True),
    ("kda_vlm_fast", "kda_vlm_fast", True, "p2_p3_turbo_17", True),
    # Live Pass-5 silicon: keep device_route_sort=false for 19/19 128/128 exact DFlash2 parity.
    ("device_route_sort", "device_route_sort", False, "p2_p3_turbo_17", True),
    ("device_route_sort_dn", "device_route_sort_dn", True, "p2_p3_turbo_17", True),
    ("fused_mla_tr", "fused_mla_tr", True, "p2_p3_turbo_17", True),
    ("fused_kvq_scatter", "fused_kvq_scatter", True, "p2_p3_turbo_17", True),
    ("fused_kda_onorm", "fused_kda_onorm", True, "p2_p3_turbo_17", True),
    ("mla_attn_box1", "mla_attn_box1", True, "p2_p3_turbo_17", True),
    # internal Deep Audit #1 A2 / P1-2: GLM runner never reads JSON `runner_levers`; `sync_from_registry`
    # loads `prmoe_f8mac_grp = reg.prmoe_grp8_decode` (`false` in glm53_flash.json:406).
    ("prmoe_f8mac_grp", "prmoe_f8mac_grp", False, "p2_p3_turbo_17", True),
    ("split_half_ar", "split_half_ar", True, "p2_p3_turbo_17", True),
    # Additional Pass-4/5 canonical GLM-5.3 production expectations
    ("enable_epoch_snapshot", "epoch_snapshot", True, "canonical_prod", True),
    ("cross_layer_mme_tpc_overlap", "cross_layer_mme_tpc_overlap", True, "canonical_prod", True),
    # Live Pass-5 silicon catch: wyoff (1,672 t/s) beat wyon (1,028 t/s) at T>=1K,
    # and WY C=16 is 7.87-8.02x faster than C=64 on kKdaPerK (never default C=64!).
    ("kda_prefill_causal", "", False, "canonical_prod", True),
    ("wy_chunk_size", "wy_chunk_size", 16, "canonical_prod", True),
    ("mme_prefill_flash_attn", "mme_prefill_flash_attn", True, "canonical_prod", True),
    ("slim_decode_swiglu_elf", "slim_swiglu", True, "pass5_safe", True),
    ("slim_decode_splitkv_short", "slim_splitkv_short", True, "pass5_safe", True),
    # internal Deep Audit #1 A1 / P1-2: live GLM disables adaptive_spec_depth (off in
    # deploy/glm53_nodeb_runner_wrap.sh:16,:39 and start_champions.sh:105; 540 vs 289 t/s at C=16).
    ("adaptive_spec_depth", "adaptive_spec_depth", False, "pass5_safe", True),
    ("prompt_lookup_spec", "prompt_lookup_spec", True, "pass5_safe", True),
    ("decode_compact_elfs", "", True, "canonical_prod", True),
)

QWEN4_EXPECTED_LEVERS: tuple[tuple[str, str, object, str, bool], ...] = (
    ("prepared_chain", "prepared_chain", True, "canonical_prod", True),
    ("enable_epoch_snapshot", "enable_epoch_snapshot", True, "canonical_prod", True),
    ("mme_prefill_flash_attn", "mme_prefill_flash_attn", True, "canonical_prod", True),
    ("slim_decode_swiglu_elf", "slim_swiglu", True, "pass5_safe", True),
    ("slim_decode_splitkv_short", "slim_splitkv_short", True, "pass5_safe", True),
    ("adaptive_spec_depth", "adaptive_spec_depth", True, "pass5_safe", True),
    ("prompt_lookup_spec", "prompt_lookup_spec", True, "pass5_safe", True),
    ("decode_compact_elfs", "decode_compact_elfs", True, "canonical_prod", True),
    ("fused_hc_post_norm", "fused_hc_post_norm", True, "tp1_parity", True),
    # Pass-7 P0-2 (OPUS_VET_P7_PERF_INQUISITOR.md): swz_f8 corrupts decode with pc=off
    # (cos=0.721) and loses to prmoe_f8mac even with pc=on (98.0 vs 105.9-109.11 t/s).
    ("prmoe_swz_f8", "swz_f8", False, "tp1_parity", True),
    ("prmoe_f8mac", "prmoe_f8mac", True, "tp1_parity", True),
    ("prmoe_fp8_act", "fp8_hw", True, "tp1_parity", True),
    ("splitkv_int4_inline", "splitkv_int4", True, "tp_parity", True),
    ("qo_side_fwht", "qo_fwht", True, "tp_parity", True),
    # Pass-7 Wave 2 #8: deterministic fixed-order RoCEv2 + FP32 RNE reduce (+5.2% @ T=4K, 0 diffs).
    ("roce_deterministic", "roce_deterministic", True, "tp_parity", True),
)

# Canonical-to-binary alias names used when verifying live `--list-levers --model-spec` output.
BINARY_LEVER_ALIASES: dict[str, tuple[str, ...]] = {
    "prepared_chain": ("prepared_chain", "chained_step_ecb"),
    "enable_epoch_snapshot": ("enable_epoch_snapshot", "epoch_snapshot"),
    "prmoe_swz_f8": ("prmoe_swz_f8", "swz_f8"),
    "prmoe_f8mac": ("prmoe_f8mac", "f8mac"),
    "prmoe_fp8_act": ("prmoe_fp8_act", "fp8_hw"),
    "slim_decode_swiglu_elf": ("slim_decode_swiglu_elf", "slim_swiglu"),
    "slim_decode_splitkv_short": ("slim_decode_splitkv_short", "slim_splitkv_short"),
    "splitkv_int4_inline": ("splitkv_int4_inline", "splitkv_int4"),
    "qo_side_fwht": ("qo_side_fwht", "qo_fwht"),
    "roce_deterministic": ("roce_deterministic",),
    "mme_prefill_flash_attn": ("mme_prefill_flash_attn",),
}

# Levers that only exist on multi-card TP binaries (skipped if absent on TP1-only binary).
TP_ONLY_BINARY_LEVERS = frozenset({"roce_deterministic"})

# Canonical `spec["levers"]` aliases for model-specific expected lever names (internal Audit #1 P1-2).
SPEC_LEVER_ALIASES: dict[tuple[str, str], tuple[str, ...]] = {
    ("glm53_flash", "prmoe_f8mac_grp"): ("prmoe_grp8_decode",),
}

# Wrapper `--lever` alias -> canonical spec/expected lever name.
WRAPPER_LEVER_ALIASES: dict[str, str] = {
    "swz_f8": "prmoe_swz_f8",
    "fp8_hw": "prmoe_fp8_act",
    "epoch_snapshot": "enable_epoch_snapshot",
    "slim_swiglu": "slim_decode_swiglu_elf",
    "slim_splitkv_short": "slim_decode_splitkv_short",
    "splitkv_int4": "splitkv_int4_inline",
    "qo_fwht": "qo_side_fwht",
    "det_roce_ar": "roce_deterministic",
}

DEFAULT_DEPLOY_WRAPPERS: dict[str, str] = {
    "glm53_flash": "deploy/glm53_nodeb_runner_wrap.sh",
    "qwen4_35b_a3b": "deploy/qwen4_nodea_runner_wrap.sh",
}

MODEL_RUNNER_HELPER_SOURCES: dict[str, tuple[str, ...]] = {
    "glm53_flash": ("tools/banz_glm53_runner.cpp", "tools/banz_glm53_p3_helpers.hpp"),
    "qwen4_35b_a3b": (
        "tools/banz_qwen4_runner.cpp",
        "tools/banz_qwen4_tp_runner.cpp",
        "tools/banz_qwen4_p3_helpers.hpp",
    ),
}

# Derived BF16 KV dequant shadow adds 16.0 b/e on top of 4.0 b/e INT4 KV (internal Audit #1 P1-4).
DERIVED_BF16_DEQUANT_EXTRA_BITS = 16.0

ENV_BOOL_RE = re.compile(r'read_bool_env_flag\s*\(\s*"[^"]+"\s*,\s*(true|false)\s*\)')
ENV_U32_RE = re.compile(r'read_u32_env_flag\s*\(\s*"[^"]+"\s*,\s*(\d+)u?\s*\)')


@dataclass(frozen=True)
class ProfileCheck:
    model: str
    lever: str
    group: str
    expected: object
    spec_value: object
    runner_defaults: dict[str, object]
    ok: bool
    reason: str


@dataclass(frozen=True)
class PolicyLockCheck:
    scope: str
    lock_name: str
    ok: bool
    expected: str
    observed: str
    detail: str


@dataclass(frozen=True)
class AbabCheck:
    label: str
    default_tok_s: float
    stacked_tok_s: float
    gap_pct: float
    max_gap_pct: float
    ok: bool
    reason: str


@dataclass(frozen=True)
class BinaryCheck:
    model: str
    binary: str
    lever: str
    expected: object
    observed: object
    source: str
    ok: bool
    reason: str


@dataclass(frozen=True)
class WrapperCheck:
    model: str
    wrapper: str
    item: str
    wrapper_value: object
    spec_value: object
    expected_value: object
    ok: bool
    reason: str


@dataclass(frozen=True)
class AuditWarning:
    model: str
    scope: str
    code: str
    severity: str
    effective_kv_bits: float | None
    waived: bool
    detail: str


@dataclass(frozen=True)
class DeployWrapperConfig:
    path: str
    binary: str
    env_defaults: dict[str, str]
    levers: dict[str, object]
    raw_levers: list[tuple[str, str]]
    cli_flags: dict[str, object]
    binary_probe_args: list[str]


def _parse_cpp_initializer(raw_expr: str) -> object:
    expr = raw_expr.strip().rstrip(";").strip()
    m_env_b = ENV_BOOL_RE.search(expr)
    if m_env_b:
        return m_env_b.group(1) == "true"
    m_env_u = ENV_U32_RE.search(expr)
    if m_env_u:
        return int(m_env_u.group(1))
    if expr == "true":
        return True
    if expr == "false":
        return False
    m_str = _STR_LIT_RE.fullmatch(expr)
    if m_str:
        return m_str.group(1)
    m_int = _INT_LIT_RE.fullmatch(expr)
    if m_int:
        return int(m_int.group(1))
    m_enum = _ENUM_TAIL_RE.search(expr)
    if m_enum:
        token = m_enum.group(1).lower()
        return {
            "off": "off",
            "int4": "int4",
            "fwhtint4": "fwht_int4",
            "pure3bit": "pure3bit",
            "fp6e3m2": "fp6_e3m2",
            "int6": "int6",
            "mxfp4": "mxfp4",
            "nvfp4": "nvfp4",
            "high": "high",
            "xhigh": "xhigh",
            "max": "max",
            "low": "low",
        }.get(token, token)
    return expr


def parse_runner_engine_levers(runner_path: Path) -> dict[str, object]:
    """Parse default field values from `struct EngineLevers { ... }` in a C++ runner."""
    if not runner_path.is_file():
        return {}
    src = runner_path.read_text(encoding="utf-8", errors="replace")
    s0, _s1, body = extract_cpp_struct_span(src, "EngineLevers")
    if s0 < 0:
        return {}
    clean = strip_cpp_comments(body)
    defaults: dict[str, object] = {}
    depth = 0
    for line in clean.splitlines():
        opens = line.count("{")
        closes = line.count("}")
        if depth == 0:
            m = re.match(
                r"^\s*(?:bool|uint32_t|int32_t|uint64_t|float|double|std::string|"
                r"banz::[A-Za-z0-9_]+|banz_[a-z0-9_]+::[A-Za-z0-9_]+)\s+"
                r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]+);",
                line,
            )
            if m:
                defaults[m.group(1)] = _parse_cpp_initializer(m.group(2))
        depth = max(0, depth + opens - closes)
    return defaults


def _check_policy_locks(
    repo_root: Path,
    models: list[str],
    catalog: list[dict[str, str]],
    specs: dict[str, dict[str, object]],
    runner_maps: dict[str, dict[str, dict[str, object]]],
) -> list[PolicyLockCheck]:
    locks: list[PolicyLockCheck] = []
    by_name = {c["name"]: c for c in catalog}

    # 1) Registry-level safety locks (full FP8 weights, 4-bit KV, HwFaultGated EDMA)
    for wt_lever in ("sub4_weight_unpack", "fp6_weight_unpack"):
        entry = by_name.get(wt_lever)
        ok = bool(entry and entry["safety"] == "experimental" and entry["default"] == "off")
        locks.append(
            PolicyLockCheck(
                scope="registry",
                lock_name=f"full_fp8_weights:{wt_lever}",
                ok=ok,
                expected="safety=experimental, default=off",
                observed=(
                    f"safety={entry['safety']}, default={entry['default']}"
                    if entry
                    else "missing"
                ),
                detail="Sub-FP8 weight unpack must default off and remain experimental-gated.",
            )
        )

    kv_pol = by_name.get("enforce_4bit_kv_policy")
    locks.append(
        PolicyLockCheck(
            scope="registry",
            lock_name="kv_4bit_policy:enforce_4bit_kv_policy",
            ok=bool(kv_pol and kv_pol["default"] == "true"),
            expected="default=true",
            observed=f"default={kv_pol['default']}" if kv_pol else "missing",
            detail="Permanent <= 4.0 bits/elem KV policy lock must default true.",
        )
    )

    edma = by_name.get("dynamic_edma_wd_ctxt")
    locks.append(
        PolicyLockCheck(
            scope="registry",
            lock_name="hw_fault_gate:dynamic_edma_wd_ctxt",
            ok=bool(edma and edma["safety"] == "hw_fault_gated" and edma["default"] == "false"),
            expected="safety=hw_fault_gated, default=false",
            observed=(
                f"safety={edma['safety']}, default={edma['default']}" if edma else "missing"
            ),
            detail="Dynamic EdmaWdCtxt must stay hard-refused on Gaudi 2.",
        )
    )

    # 2) Per-model spec JSON and runner struct locks (internal Audit #1 P2-3: strictly fail-closed
    #    whenever any required policy-lock key is absent, null, or malformed!).
    for mkey in models:
        spec = specs[mkey]
        raw_levers = spec.get("levers")
        raw_rlevers = spec.get("runner_levers")
        raw_kv_cache = spec.get("kv_cache")
        levers = raw_levers if isinstance(raw_levers, dict) else {}
        rlevers_bad_type = ("runner_levers" in spec) and (not isinstance(raw_rlevers, dict))
        rlevers = raw_rlevers if isinstance(raw_rlevers, dict) else {}
        kv_cache = raw_kv_cache if isinstance(raw_kv_cache, dict) else {}

        for wt_lever in ("sub4_weight_unpack", "fp6_weight_unpack"):
            has_wt = wt_lever in levers and isinstance(levers[wt_lever], str)
            sv = levers[wt_lever].strip().lower() if has_wt else (
                "MISSING" if wt_lever not in levers else repr(levers[wt_lever])
            )
            has_rwt = wt_lever in rlevers
            rsv_ok = (not rlevers_bad_type) and (
                (not has_rwt)
                or (isinstance(rlevers[wt_lever], str) and rlevers[wt_lever].strip().lower() == "off")
            )
            obs_wt = sv
            if rlevers_bad_type:
                obs_wt = f"levers={sv}, runner_levers=INVALID_TYPE"
            elif has_rwt and not rsv_ok:
                obs_wt = f"levers={sv}, runner_levers={rlevers[wt_lever]!r}"
            locks.append(
                PolicyLockCheck(
                    scope=f"spec:{mkey}",
                    lock_name=f"full_fp8_weights:{wt_lever}",
                    ok=(has_wt and sv == "off" and rsv_ok),
                    expected="off",
                    observed=obs_wt,
                    detail="Full FP8 weights policy lock in model spec JSON (required key; fails closed if missing).",
                )
            )
            for rname, rfields in runner_maps[mkey].items():
                if wt_lever in rfields:
                    rv = str(rfields[wt_lever]).strip().lower()
                    locks.append(
                        PolicyLockCheck(
                            scope=f"runner:{rname}",
                            lock_name=f"full_fp8_weights:{wt_lever}",
                            ok=(rv == "off"),
                            expected="off",
                            observed=rv,
                            detail="Full FP8 weights policy lock in runner struct default.",
                        )
                    )

        # P2-3: require explicit `enforce_4bit_kv_policy: true` in spec.levers (never silent True).
        has_enf = "enforce_4bit_kv_policy" in levers
        enf = levers["enforce_4bit_kv_policy"] if has_enf else "MISSING"
        has_renf = "enforce_4bit_kv_policy" in rlevers
        renf_ok = (not rlevers_bad_type) and ((not has_renf) or (rlevers["enforce_4bit_kv_policy"] is True))
        enf_obs = str(enf)
        if rlevers_bad_type:
            enf_obs = f"levers={enf}, runner_levers=INVALID_TYPE"
        elif has_renf and not renf_ok:
            enf_obs = f"levers={enf}, runner_levers={rlevers['enforce_4bit_kv_policy']!r}"
        locks.append(
            PolicyLockCheck(
                scope=f"spec:{mkey}",
                lock_name="kv_4bit_policy:enforce_4bit_kv_policy",
                ok=(has_enf and enf is True and renf_ok),
                expected="true",
                observed=enf_obs,
                detail="Model spec must explicitly set enforce_4bit_kv_policy=true (fails closed if missing).",
            )
        )

        # P2-3: require explicit `levers.kv_mode` and `kv_cache.dtype` (never silent "int4").
        has_kv_mode = "kv_mode" in levers and isinstance(levers["kv_mode"], str)
        kv_mode = (
            levers["kv_mode"].strip().lower()
            if has_kv_mode
            else ("MISSING" if "kv_mode" not in levers else repr(levers["kv_mode"]))
        )
        has_rkv = "kv_mode" in rlevers
        rkv_ok = (not rlevers_bad_type) and (
            (not has_rkv)
            or (
                isinstance(rlevers["kv_mode"], str)
                and rlevers["kv_mode"].strip().lower() in ALLOWED_KV_MODES_4BIT
            )
        )
        has_kv_dtype = "dtype" in kv_cache and isinstance(kv_cache["dtype"], str)
        kv_dtype = (
            kv_cache["dtype"].strip().lower()
            if has_kv_dtype
            else ("MISSING" if "dtype" not in kv_cache else repr(kv_cache["dtype"]))
        )
        bits = KNOWN_KV_BITS.get(kv_dtype, 99.0) if has_kv_dtype else 99.0
        kv_obs = f"kv_mode={kv_mode}, dtype={kv_dtype} ({bits} b/e)"
        if has_rkv and not rkv_ok:
            kv_obs += f", runner_levers.kv_mode={rlevers['kv_mode']!r}"
        locks.append(
            PolicyLockCheck(
                scope=f"spec:{mkey}",
                lock_name="kv_4bit_policy:kv_density",
                ok=(has_kv_mode and has_kv_dtype and kv_mode in ALLOWED_KV_MODES_4BIT and rkv_ok and bits <= 4.0),
                expected="kv_mode in {int4,fwht_int4,pure3bit} and dtype <= 4.0 b/e",
                observed=kv_obs,
                detail="KV cache density must be explicitly declared and <= 4.0 bits/elem.",
            )
        )

        # P2-3: require explicit `dynamic_edma_wd_ctxt: false` in spec.levers (never silent False).
        has_edma = "dynamic_edma_wd_ctxt" in levers
        edma_sv = levers["dynamic_edma_wd_ctxt"] if has_edma else "MISSING"
        has_redma = "dynamic_edma_wd_ctxt" in rlevers
        redma_ok = (not rlevers_bad_type) and ((not has_redma) or (rlevers["dynamic_edma_wd_ctxt"] is False))
        edma_obs = str(edma_sv)
        if rlevers_bad_type:
            edma_obs = f"levers={edma_sv}, runner_levers=INVALID_TYPE"
        elif has_redma and not redma_ok:
            edma_obs = f"levers={edma_sv}, runner_levers={rlevers['dynamic_edma_wd_ctxt']!r}"
        locks.append(
            PolicyLockCheck(
                scope=f"spec:{mkey}",
                lock_name="hw_fault_gate:dynamic_edma_wd_ctxt",
                ok=(has_edma and edma_sv is False and redma_ok),
                expected="false",
                observed=edma_obs,
                detail="Model spec must explicitly set dynamic_edma_wd_ctxt=false (fails closed if missing).",
            )
        )

        # Always-thinking locks (P2-3: fail closed on missing preserve_thinking or bad overrides).
        has_pres = "preserve_thinking" in levers
        pres = levers["preserve_thinking"] if has_pres else "MISSING"
        has_lclear = "clear_thinking" in levers
        lclear_ok = (not has_lclear) or (levers["clear_thinking"] is False)
        has_rpres = "preserve_thinking" in rlevers
        rpres_ok = (not rlevers_bad_type) and ((not has_rpres) or (rlevers["preserve_thinking"] is True))
        has_rclear = "clear_thinking" in rlevers
        rclear_ok = (not rlevers_bad_type) and ((not has_rclear) or (rlevers["clear_thinking"] is False))
        think_ok = has_pres and (pres is True) and lclear_ok and rpres_ok and rclear_ok
        think_obs = str(pres)
        extra_think: list[str] = []
        if rlevers_bad_type:
            extra_think.append("runner_levers=INVALID_TYPE")
        if has_lclear and not lclear_ok:
            extra_think.append(f"levers.clear_thinking={levers['clear_thinking']!r}")
        if has_rpres and not rpres_ok:
            extra_think.append(f"runner_levers.preserve_thinking={rlevers['preserve_thinking']!r}")
        if has_rclear and not rclear_ok:
            extra_think.append(f"runner_levers.clear_thinking={rlevers['clear_thinking']!r}")
        if extra_think:
            think_obs = f"levers={pres}, " + ", ".join(extra_think)
        locks.append(
            PolicyLockCheck(
                scope=f"spec:{mkey}",
                lock_name="always_thinking:preserve_thinking",
                ok=think_ok,
                expected="true",
                observed=think_obs,
                detail="Multi-turn reasoning traces must be explicitly preserved (fails closed if missing).",
            )
        )
        has_eff = "reasoning_effort" in levers and isinstance(levers["reasoning_effort"], str)
        eff = (
            levers["reasoning_effort"].strip().lower()
            if has_eff
            else ("MISSING" if "reasoning_effort" not in levers else repr(levers["reasoning_effort"]))
        )
        has_reff = "reasoning_effort" in rlevers
        reff_ok = (not rlevers_bad_type) and (
            (not has_reff)
            or (isinstance(rlevers["reasoning_effort"], str) and rlevers["reasoning_effort"].strip().lower() == "high")
        )
        eff_obs = eff if reff_ok else f"levers={eff}, runner_levers={rlevers.get('reasoning_effort')!r}"
        locks.append(
            PolicyLockCheck(
                scope=f"spec:{mkey}",
                lock_name="always_thinking:reasoning_effort",
                ok=(has_eff and eff == "high" and reff_ok),
                expected="high",
                observed=eff_obs,
                detail="Default reasoning_effort must be explicitly 'high' (fails closed if missing).",
            )
        )
        for rname, rfields in runner_maps[mkey].items():
            if mkey == "glm53_flash":
                ct = rfields.get("clear_thinking")
                locks.append(
                    PolicyLockCheck(
                        scope=f"runner:{rname}",
                        lock_name="always_thinking:clear_thinking",
                        ok=(ct is False),
                        expected="false",
                        observed=str(ct),
                        detail="GLM-5.3 owner lock: clear_thinking must default false.",
                    )
                )
            elif mkey == "qwen4_35b_a3b":
                pt = rfields.get("preserve_thinking")
                locks.append(
                    PolicyLockCheck(
                        scope=f"runner:{rname}",
                        lock_name="always_thinking:preserve_thinking",
                        ok=(pt is True),
                        expected="true",
                        observed=str(pt),
                        detail="Qwen4 owner lock: preserve_thinking must default true.",
                    )
                )

    return locks


def _extract_tok_s(entry: dict[str, object], scalar_keys: tuple[str, ...], list_keys: tuple[str, ...]) -> float | None:
    for lk in list_keys:
        vals = entry.get(lk)
        if isinstance(vals, list) and vals:
            nums = [float(x) for x in vals]
            if any(not math.isfinite(x) or x <= 0.0 for x in nums):
                return float("nan")
            return float(statistics.median(nums))
    for sk in scalar_keys:
        if sk in entry and entry[sk] is not None:
            return float(entry[sk])
    return None


def evaluate_abab_json(abab_path: Path, max_gap_pct: float = 2.0) -> list[AbabCheck]:
    """Check default-launch throughput is within <= max_gap_pct of stacked turbo flags."""
    raw = json.loads(abab_path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        if isinstance(raw.get("results"), list):
            items = raw["results"]
        elif isinstance(raw.get("pairs"), list):
            items = raw["pairs"]
        else:
            items = [raw]
    else:
        raise ValueError(f"{abab_path}: expected JSON object or array")

    checks: list[AbabCheck] = []
    for idx, entry in enumerate(items):
        if not isinstance(entry, dict):
            raise ValueError(f"{abab_path}: entry {idx} is not a JSON object")
        label = str(entry.get("label") or entry.get("cell") or entry.get("model") or f"pair_{idx}")
        def_tps = _extract_tok_s(
            entry,
            ("default_tok_s", "base_tok_s", "default_agg_tok_s"),
            ("default_runs", "base_runs", "default_tok_s_runs"),
        )
        stk_tps = _extract_tok_s(
            entry,
            ("stacked_tok_s", "turbo_tok_s", "cand_tok_s", "stacked_agg_tok_s"),
            ("stacked_runs", "turbo_runs", "cand_runs", "stacked_tok_s_runs"),
        )
        if (
            def_tps is None
            or stk_tps is None
            or not math.isfinite(def_tps)
            or not math.isfinite(stk_tps)
            or def_tps <= 0.0
            or stk_tps <= 0.0
        ):
            checks.append(
                AbabCheck(
                    label=label,
                    default_tok_s=0.0 if def_tps is None or not math.isfinite(def_tps) else def_tps,
                    stacked_tok_s=0.0 if stk_tps is None or not math.isfinite(stk_tps) else stk_tps,
                    gap_pct=100.0,
                    max_gap_pct=max_gap_pct,
                    ok=False,
                    reason="invalid_or_missing_tok_s",
                )
            )
            continue
        # Positive gap_pct means default launch is slower than stacked turbo.
        gap_pct = ((stk_tps - def_tps) / stk_tps) * 100.0
        ok = gap_pct <= max_gap_pct
        reason = "within_tolerance" if ok else f"default_lags_stacked_by_{gap_pct:.2f}%>{max_gap_pct:.2f}%"
        checks.append(
            AbabCheck(
                label=label,
                default_tok_s=round(def_tps, 4),
                stacked_tok_s=round(stk_tps, 4),
                gap_pct=round(gap_pct, 4),
                max_gap_pct=max_gap_pct,
                ok=ok,
                reason=reason,
            )
        )
    return checks


def _coerce_cli_lever_value(raw: str) -> object:
    val = raw.strip().strip('"').strip("'")
    low = val.lower()
    if low in ("true", "on"):
        return True
    if low in ("false", "off"):
        return False
    if _SIGNED_INT_RE.fullmatch(val):
        return int(val)
    return low


def parse_list_levers_output(stdout_text: str) -> tuple[dict[str, object], dict[str, str]]:
    """Parse `<runner> --list-levers --model-spec <json>` output into `(values, sources)`.

    Supports:
      1. Pure JSON object output (`{"levers": {...}}` or flat `{name: val}`).
      2. Canonical `print_all_levers` table rows:
         `ID  NAME  CATEGORY  DEFAULT  VALUE  SOURCE  SAFETY`
      3. Trailing extension lines with `key=value` tokens (e.g. `Qwen4 TP1 Pass-3 extensions: ...`).
    """
    stripped = stdout_text.strip()
    values: dict[str, object] = {}
    sources: dict[str, str] = {}
    if stripped.startswith("{"):
        try:
            doc = json.loads(stripped)
            if isinstance(doc, dict):
                tbl = doc.get("levers") if isinstance(doc.get("levers"), dict) else doc
                for k, v in tbl.items():
                    values[str(k)] = v if isinstance(v, (bool, int)) else _coerce_cli_lever_value(str(v))
                    sources[str(k)] = "json"
                ext = doc.get("runner_levers")
                if isinstance(ext, dict):
                    for k, v in ext.items():
                        values[str(k)] = v if isinstance(v, (bool, int)) else _coerce_cli_lever_value(str(v))
                        sources[str(k)] = "json_runner"
                return values, sources
        except json.JSONDecodeError:
            pass

    table_re = _TABLE_ROW_RE
    kv_re = _KV_PAIR_RE
    table_keys: set[str] = set()
    for line in stdout_text.splitlines():
        m = table_re.match(line)
        if m:
            name, raw_val, raw_src = m.group(1), m.group(2), m.group(3)
            values[name] = _coerce_cli_lever_value(raw_val)
            sources[name] = raw_src
            table_keys.add(name)
            continue
        ls = line.lstrip()
        # internal #44d P2-6 + #44d-2 P2-N4: canonical table rows always take priority, and
        # extension `k=v` levers are ONLY read after `extensions:` on non-bracketed lines
        # so stray stdout log lines cannot spoof extension-only levers (e.g. `prmoe_f8mac`).
        if "=" in line and not ls.startswith("===") and not ls.startswith("["):
            low = line.lower()
            ext_pos = low.find("extensions:")
            if ext_pos < 0:
                continue
            ext_tail = line[ext_pos + len("extensions:") :]
            for km in kv_re.finditer(ext_tail):
                k, raw_v = km.group(1), km.group(2)
                if k in table_keys:
                    continue
                values[k] = _coerce_cli_lever_value(raw_v)
                sources[k] = "extension"
    return values, sources


def _expand_shell_token(token: str, env_defaults: dict[str, str]) -> str:
    """Resolve simple `${VAR}`, `${VAR:-default}`, `${VAR-default}`, `${VAR:?msg}`, and `$VAR`."""

    def _sub_braced(m: re.Match[str]) -> str:
        inner = m.group(1)
        if ":-" in inner:
            var, default = inner.split(":-", 1)
            return env_defaults.get(var, default)
        if ":?" in inner:
            var, _msg = inner.split(":?", 1)
            return env_defaults.get(var, f"<env:{var}>")
        if "-" in inner and not inner.startswith("-"):
            var, default = inner.split("-", 1)
            return env_defaults.get(var, default)
        return env_defaults.get(inner, f"<env:{inner}>")

    out = _SHELL_BRACED_VAR_RE.sub(_sub_braced, token)
    out = _SHELL_BARE_VAR_RE.sub(
        lambda m: env_defaults.get(m.group(1), f"<env:{m.group(1)}>"),
        out,
    )
    return out


def parse_deploy_wrapper(wrapper_path: Path) -> DeployWrapperConfig:
    """Parse a bash deploy wrapper (`deploy/*_runner_wrap.sh`) for live `--lever` & CLI flags.

    Closes internal Deep Audit #1 P1-3 so Gate A verifies the actual production launch line
    (including default `${ENV:-val}` variable expansions) instead of stopping at JSON/C++.
    """
    text = wrapper_path.read_text(encoding="utf-8", errors="replace")
    env_defaults: dict[str, str] = {}
    assign_re = _SHELL_ASSIGN_RE
    lines = text.splitlines()
    exec_parts: list[str] = []
    in_exec = False

    for raw_line in lines:
        stripped = raw_line.strip()
        if not in_exec:
            if not stripped or stripped.startswith("#"):
                continue
            if stripped.startswith("exec ") or stripped == "exec":
                in_exec = True
                seg = stripped
                cont = seg.endswith("\\")
                if cont:
                    seg = seg[:-1].rstrip()
                exec_parts.append(seg)
                if not cont:
                    break
                continue
            am = assign_re.match(raw_line)
            if am:
                var_name = am.group(1)
                rhs = am.group(2).strip()
                if (rhs.startswith('"') and rhs.endswith('"')) or (
                    rhs.startswith("'") and rhs.endswith("'")
                ):
                    rhs_inner = rhs[1:-1]
                else:
                    rhs_inner = rhs.split("#", 1)[0].strip()
                expanded = _expand_shell_token(rhs_inner, env_defaults)
                env_defaults[var_name] = expanded
        else:
            if stripped.startswith("#"):
                continue
            cont = stripped.endswith("\\")
            seg = stripped[:-1].rstrip() if cont else stripped
            if seg:
                exec_parts.append(seg)
            if not cont:
                break

    if not exec_parts:
        raise ValueError(f"{wrapper_path}: no `exec <runner> ...` command line found")

    cmd_str = " ".join(exec_parts)
    tokens = shlex.split(cmd_str, posix=True)
    if len(tokens) < 2 or tokens[0] != "exec":
        raise ValueError(f"{wrapper_path}: malformed exec line: {cmd_str[:120]!r}")

    binary = _expand_shell_token(tokens[1], env_defaults)
    args = [t for t in tokens[2:] if t != "$@"]
    levers: dict[str, object] = {}
    raw_levers: list[tuple[str, str]] = []
    cli_flags: dict[str, object] = {
        "allow_experimental": False,
        "no_kv_deq_buf": False,
        "skip_crc": False,
        "strict_levers": False,
        "build_w_up_t": False,
    }
    bool_flag_map = {
        "--allow-experimental": "allow_experimental",
        "--no-kv-deq-buf": "no_kv_deq_buf",
        "--skip-crc": "skip_crc",
        "--strict-levers": "strict_levers",
        "--build-w-up-t": "build_w_up_t",
    }
    value_flag_map = {
        "--prefill-chunk": ("prefill_chunk", int),
        "--moe-scale-mode": ("moe_scale_mode", str),
        "--kv-tokens": ("kv_tokens", int),
        "--max-seq": ("max_seq", int),
        "--max-seqs": ("max_seqs", int),
        "--max-spec-seqs": ("max_spec_seqs", int),
        "--max-batch": ("max_batch", int),
        "--max-m": ("max_m", int),
        "--tp": ("tp", int),
        "--model-spec": ("model_spec", str),
        "--dflash2-dir": ("dflash2_dir", str),
        "--tpc-dir": ("tpc_dir", str),
        "--mme-fp8": ("mme_fp8", str),
    }

    def _record_kv(pair: str) -> None:
        if "=" not in pair:
            return
        k, raw_v = pair.split("=", 1)
        k_clean = k.strip()
        v_exp = _expand_shell_token(raw_v.strip(), env_defaults)
        if not k_clean:
            return
        raw_levers.append((k_clean, v_exp))
        if v_exp.startswith("<env:") and v_exp.endswith(">"):
            levers[k_clean] = v_exp
        else:
            levers[k_clean] = _coerce_cli_lever_value(v_exp)

    idx = 0
    while idx < len(args):
        tok = args[idx]
        if tok in bool_flag_map:
            cli_flags[bool_flag_map[tok]] = True
            idx += 1
            continue
        if tok == "--lever" and idx + 1 < len(args):
            _record_kv(args[idx + 1])
            idx += 2
            continue
        if tok.startswith("--lever="):
            _record_kv(tok[len("--lever=") :])
            idx += 1
            continue
        if tok == "--levers" and idx + 1 < len(args):
            for part in args[idx + 1].split(","):
                _record_kv(part)
            idx += 2
            continue
        if tok.startswith("--levers="):
            for part in tok[len("--levers=") :].split(","):
                _record_kv(part)
            idx += 1
            continue
        matched_val = False
        for flag, (key, caster) in value_flag_map.items():
            raw_val: str | None = None
            if tok == flag and idx + 1 < len(args):
                raw_val = args[idx + 1]
                idx += 2
                matched_val = True
            elif tok.startswith(flag + "="):
                raw_val = tok[len(flag) + 1 :]
                idx += 1
                matched_val = True
            if matched_val and raw_val is not None:
                v_exp = _expand_shell_token(raw_val, env_defaults)
                if caster is int and _SIGNED_INT_RE.fullmatch(v_exp):
                    cli_flags[key] = int(v_exp)
                else:
                    cli_flags[key] = v_exp.lower() if key == "moe_scale_mode" else v_exp
                break
        if not matched_val:
            idx += 1

    # Construct CLI args to forward into `<binary> --list-levers --model-spec <spec>`.
    probe_args: list[str] = []
    if cli_flags.get("allow_experimental"):
        probe_args.append("--allow-experimental")
    if cli_flags.get("no_kv_deq_buf"):
        probe_args.append("--no-kv-deq-buf")
    if isinstance(cli_flags.get("moe_scale_mode"), str) and not str(
        cli_flags["moe_scale_mode"]
    ).startswith("<env:"):
        probe_args.extend(["--moe-scale-mode", str(cli_flags["moe_scale_mode"])])
    if isinstance(cli_flags.get("prefill_chunk"), int):
        probe_args.extend(["--prefill-chunk", str(cli_flags["prefill_chunk"])])
    for lk, lv in raw_levers:
        if lv.startswith("<env:") and lv.endswith(">"):
            continue
        probe_args.extend(["--lever", f"{lk}={lv}"])

    return DeployWrapperConfig(
        path=str(wrapper_path),
        binary=binary,
        env_defaults=env_defaults,
        levers=levers,
        raw_levers=raw_levers,
        cli_flags=cli_flags,
        binary_probe_args=probe_args,
    )


def _runner_sources_read_runner_levers(repo_root: Path, mkey: str) -> tuple[bool, list[str]]:
    """Return `(has_reader, checked_files)` for whether C++ runner parses JSON `\"runner_levers\"`."""
    rels = MODEL_RUNNER_HELPER_SOURCES.get(mkey, ())
    existing: list[str] = []
    for rel in rels:
        p = repo_root / rel
        if p.is_file():
            existing.append(p.name)
            txt = strip_cpp_comments(p.read_text(encoding="utf-8", errors="replace"))
            if '"runner_levers"' in txt:
                return True, existing
    return (len(existing) == 0), existing


def _evaluate_deploy_wrapper(
    mkey: str,
    wrapper_cfg: DeployWrapperConfig,
    spec: dict[str, object],
    expected_rows: tuple[tuple[str, str, object, str, bool], ...],
    *,
    allow_derived_kv_dequant: bool = False,
    strict_derived_kv: bool = False,
) -> tuple[list[WrapperCheck], list[PolicyLockCheck], list[AuditWarning]]:
    """Compare parsed deploy wrapper flags against spec JSON, expected defaults, and KV policy."""
    wname = Path(wrapper_cfg.path).name
    spec_levers = spec.get("levers") if isinstance(spec.get("levers"), dict) else {}
    runner_levers = spec.get("runner_levers") if isinstance(spec.get("runner_levers"), dict) else {}
    is_tp1_qwen4 = mkey == "qwen4_35b_a3b" and Path(wrapper_cfg.binary).stem == "banz_qwen4_runner"
    raw_tp1_rl = spec.get("tp1_runner_levers") if is_tp1_qwen4 else None
    tp1_runner_levers = raw_tp1_rl if isinstance(raw_tp1_rl, dict) else {}
    kv_cache = spec.get("kv_cache") if isinstance(spec.get("kv_cache"), dict) else {}
    expected_map: dict[str, object] = {}
    for canon_key, runner_field, exp, _grp, _chk in expected_rows:
        expected_map[canon_key] = exp
        if runner_field:
            expected_map[runner_field] = exp

    checks: list[WrapperCheck] = []
    extra_locks: list[PolicyLockCheck] = []
    warnings: list[AuditWarning] = []

    # 1) Immutable policy locks on wrapper `--lever` overrides (never allow launch-line bypass).
    lock_rules: dict[str, tuple[object, str]] = {
        "sub4_weight_unpack": ("off", "full_fp8_weights:sub4_weight_unpack"),
        "fp6_weight_unpack": ("off", "full_fp8_weights:fp6_weight_unpack"),
        "enforce_4bit_kv_policy": (True, "kv_4bit_policy:enforce_4bit_kv_policy"),
        "dynamic_edma_wd_ctxt": (False, "hw_fault_gate:dynamic_edma_wd_ctxt"),
        "preserve_thinking": (True, "always_thinking:preserve_thinking"),
        "clear_thinking": (False, "always_thinking:clear_thinking"),
        "reasoning_effort": ("high", "always_thinking:reasoning_effort"),
    }
    for lkey, (lexp, lock_name) in lock_rules.items():
        if lkey in wrapper_cfg.levers:
            obs = wrapper_cfg.levers[lkey]
            obs_cmp: object = "off" if (lexp == "off" and obs is False) else obs
            ok = (type(obs_cmp) is type(lexp)) and (obs_cmp == lexp)
            extra_locks.append(
                PolicyLockCheck(
                    scope=f"wrapper:{wname}",
                    lock_name=lock_name,
                    ok=ok,
                    expected=str(lexp),
                    observed=str(obs_cmp),
                    detail=f"Deploy wrapper {wname} overrides immutable policy lock {lkey}.",
                )
            )
    if "kv_mode" in wrapper_cfg.levers:
        wkv = str(wrapper_cfg.levers["kv_mode"]).strip().lower()
        extra_locks.append(
            PolicyLockCheck(
                scope=f"wrapper:{wname}",
                lock_name="kv_4bit_policy:kv_mode",
                ok=(wkv in ALLOWED_KV_MODES_4BIT),
                expected="in {int4,fwht_int4,pure3bit}",
                observed=wkv,
                detail=f"Deploy wrapper {wname} overrides kv_mode.",
            )
        )

    # 2) Parity between wrapper `--lever k=v` and model JSON spec + expected live defaults.
    for wk, wv in wrapper_cfg.levers.items():
        canon = WRAPPER_LEVER_ALIASES.get(wk, wk)
        spec_candidates = [wk, canon]
        for alias in SPEC_LEVER_ALIASES.get((mkey, canon), ()):
            if alias not in spec_candidates:
                spec_candidates.append(alias)
        in_spec = False
        sv: object = None
        spec_src = ""
        for cand in spec_candidates:
            if cand in spec_levers:
                in_spec = True
                sv = spec_levers[cand]
                spec_src = f"levers.{cand}"
                break
        if not in_spec:
            for cand in spec_candidates:
                if cand in runner_levers and cand not in ("opt_in_notes", "notes"):
                    in_spec = True
                    sv = runner_levers[cand]
                    spec_src = f"runner_levers.{cand}"
                    break
        if not in_spec and tp1_runner_levers:
            for cand in spec_candidates:
                if cand in tp1_runner_levers and cand not in ("opt_in_notes", "notes"):
                    in_spec = True
                    sv = tp1_runner_levers[cand]
                    spec_src = f"tp1_runner_levers.{cand}"
                    break
        in_exp = (wk in expected_map) or (canon in expected_map)
        ev = expected_map.get(wk, expected_map.get(canon)) if in_exp else None
        if not in_spec and not in_exp:
            continue
        issues: list[str] = []
        if in_spec:
            wv_cmp = "off" if (sv == "off" and wv is False) else wv
            if type(wv_cmp) is not type(sv) or wv_cmp != sv:
                issues.append(f"wrapper={wv!r} != spec.{spec_src}={sv!r}")
        if in_exp:
            wv_cmp_e = "off" if (ev == "off" and wv is False) else wv
            if type(wv_cmp_e) is not type(ev) or wv_cmp_e != ev:
                issues.append(f"wrapper={wv!r} != expected={ev!r}")
        checks.append(
            WrapperCheck(
                model=mkey,
                wrapper=wname,
                item=f"--lever {wk}",
                wrapper_value=wv,
                spec_value=(sv if in_spec else "UNSET"),
                expected_value=(ev if in_exp else "UNSET"),
                ok=(len(issues) == 0),
                reason="ok" if not issues else "; ".join(issues),
            )
        )

    # 3) Key CLI flags parity (--moe-scale-mode, --prefill-chunk, flag prerequisites).
    if "moe_scale_mode" in wrapper_cfg.cli_flags:
        w_mode = str(wrapper_cfg.cli_flags["moe_scale_mode"]).strip().lower()
        s_mode = runner_levers.get("mme_moe_scale_mode", spec_levers.get("mme_moe_scale_mode"))
        if s_mode is not None:
            s_mode_s = str(s_mode).strip().lower()
            ok_m = w_mode == s_mode_s
            checks.append(
                WrapperCheck(
                    model=mkey,
                    wrapper=wname,
                    item="--moe-scale-mode",
                    wrapper_value=w_mode,
                    spec_value=s_mode_s,
                    expected_value=s_mode_s,
                    ok=ok_m,
                    reason="ok" if ok_m else f"wrapper={w_mode!r} != spec.mme_moe_scale_mode={s_mode_s!r}",
                )
            )
    if raw_tp1_rl is not None and not isinstance(raw_tp1_rl, dict):
        checks.append(
            WrapperCheck(
                model=mkey,
                wrapper=wname,
                item="tp1_runner_levers",
                wrapper_value="UNSET",
                spec_value=type(raw_tp1_rl).__name__,
                expected_value="dict",
                ok=False,
                reason="spec.tp1_runner_levers must be a JSON object",
            )
        )
    if "prefill_chunk" in wrapper_cfg.cli_flags:
        w_pc = wrapper_cfg.cli_flags["prefill_chunk"]
        s_pc = runner_levers.get(
            "prefill_chunk",
            tp1_runner_levers.get("prefill_chunk", spec_levers.get("prefill_chunk")),
        )
        # Wave-5 #1B-2: `--prefill-chunk 0` enables auto sizing so `prefill_chunk_2048=on`
        # raises T>=8192 chunks to 2048 while preserving safe shorter-prompt chunks.
        auto_chunk_ok = w_pc == 0 and wrapper_cfg.levers.get("prefill_chunk_2048") is True
        valid_pc = isinstance(w_pc, int) and not isinstance(w_pc, bool) and (w_pc > 0 or auto_chunk_ok)
        ok_pc = valid_pc and (s_pc is None or w_pc == s_pc)
        reason_pc = "ok"
        if not valid_pc:
            reason_pc = (
                f"invalid --prefill-chunk={w_pc!r} (0 requires --lever prefill_chunk_2048=on)"
                if w_pc == 0
                else f"invalid --prefill-chunk={w_pc!r}"
            )
        elif s_pc is not None and w_pc != s_pc:
            reason_pc = f"wrapper={w_pc!r} != spec.prefill_chunk={s_pc!r}"
        checks.append(
            WrapperCheck(
                model=mkey,
                wrapper=wname,
                item="--prefill-chunk",
                wrapper_value=w_pc,
                spec_value=("UNSET" if s_pc is None else s_pc),
                expected_value=("UNSET" if s_pc is None else s_pc),
                ok=ok_pc,
                reason=reason_pc,
            )
        )

    # Prerequisite checks caught in internal Deep Audit #1 A1 + updated after internal P0-1
    # (kv_token_major_h2 makes c5_shared_m64_verify live both with and without --no-kv-deq-buf;
    # banz_mme_attn_tile_bf16.o is auto-loaded from --tpc-dir).
    no_kv_deq = bool(wrapper_cfg.cli_flags.get("no_kv_deq_buf", False))
    has_tpc_dir = bool(wrapper_cfg.cli_flags.get("tpc_dir"))
    if wrapper_cfg.levers.get("c5_shared_m64_verify") is True and not has_tpc_dir:
        checks.append(
            WrapperCheck(
                model=mkey,
                wrapper=wname,
                item="--lever c5_shared_m64_verify",
                wrapper_value=True,
                spec_value="requires --tpc-dir (auto-loads banz_mme_attn_tile_bf16.o)",
                expected_value="tpc_dir set",
                ok=False,
                reason="c5_shared_m64_verify=on requires --tpc-dir for banz_mme_attn_tile_bf16.o",
            )
        )
    if wrapper_cfg.levers.get("fused_hc_pre_mix") is True and not wrapper_cfg.cli_flags.get(
        "build_w_up_t", False
    ):
        checks.append(
            WrapperCheck(
                model=mkey,
                wrapper=wname,
                item="--lever fused_hc_pre_mix",
                wrapper_value=True,
                spec_value="requires --build-w-up-t",
                expected_value="build_w_up_t=True",
                ok=False,
                reason="fused_hc_pre_mix=on requires --build-w-up-t",
            )
        )

    # 4) internal Deep Audit #1 P1-4: surface derived BF16 KV dequant buffers visibly!
    incr_kv_deq = wrapper_cfg.levers.get(
        "incr_kv_deq",
        runner_levers.get("incr_kv_deq", spec_levers.get("incr_kv_deq", False)),
    )
    kv_dtype_s = str(kv_cache.get("dtype", "")).strip().lower()
    base_bits = KNOWN_KV_BITS.get(kv_dtype_s, 4.0)
    if incr_kv_deq is True and not no_kv_deq:
        eff_bits = round(base_bits + DERIVED_BF16_DEQUANT_EXTRA_BITS, 3)
        sev = "WAIVED" if allow_derived_kv_dequant else ("FAIL" if strict_derived_kv else "WARNING")
        warnings.append(
            AuditWarning(
                model=mkey,
                scope=f"wrapper:{wname}",
                code="kv_4bit_policy:derived_bf16_dequant_buffer",
                severity=sev,
                effective_kv_bits=eff_bits,
                waived=allow_derived_kv_dequant,
                detail=(
                    f"incr_kv_deq=on without --no-kv-deq-buf maintains a persistent BF16 derived "
                    f"KV dequant copy (+{DERIVED_BF16_DEQUANT_EXTRA_BITS:.1f} b/e -> ~{eff_bits:.1f} b/e "
                    f"effective total, up to 16 GiB/card arena) and leaves kv_is_block_major_h2=false "
                    f"(disabling Card 5 block-major long-context attention). Pass --no-kv-deq-buf / "
                    f"incr_kv_deq=off, or pass --allow-derived-kv-dequant after explicit owner ruling."
                ),
            )
        )
    elif incr_kv_deq is True and no_kv_deq:
        warnings.append(
            AuditWarning(
                model=mkey,
                scope=f"wrapper:{wname}",
                code="kv_4bit_policy:contradictory_incr_kv_deq_and_no_deq_buf",
                severity="WARNING",
                effective_kv_bits=base_bits,
                waived=False,
                detail="Both --lever incr_kv_deq=on and --no-kv-deq-buf are set; dequant buffer is disabled.",
            )
        )

    # 5) High-signal deploy audit warnings (internal Audit #1 P2-1, P2-6, A3).
    if wrapper_cfg.cli_flags.get("allow_experimental"):
        warnings.append(
            AuditWarning(
                model=mkey,
                scope=f"wrapper:{wname}",
                code="deploy:global_allow_experimental",
                severity="WARNING",
                effective_kv_bits=None,
                waived=False,
                detail="Global --allow-experimental is enabled; prefer per-lever opt-in once supported (Audit #1 P2-1).",
            )
        )
    if wrapper_cfg.cli_flags.get("skip_crc"):
        warnings.append(
            AuditWarning(
                model=mkey,
                scope=f"wrapper:{wname}",
                code="deploy:skip_crc",
                severity="WARNING",
                effective_kv_bits=None,
                waived=False,
                detail="--skip-crc disables pack CRC32 verification on load (Audit #1 P2-6).",
            )
        )
    max_seqs = wrapper_cfg.cli_flags.get("max_seqs")
    max_spec_seqs = wrapper_cfg.cli_flags.get("max_spec_seqs")
    if isinstance(max_seqs, int) and isinstance(max_spec_seqs, int) and max_spec_seqs < max_seqs:
        warnings.append(
            AuditWarning(
                model=mkey,
                scope=f"wrapper:{wname}",
                code="deploy:spec_slots_below_max_seqs",
                severity="WARNING",
                effective_kv_bits=None,
                waived=False,
                detail=(
                    f"--max-spec-seqs ({max_spec_seqs}) < --max-seqs ({max_seqs}): "
                    f"slots {max_spec_seqs}..{max_seqs - 1} cannot draft (Audit #1 A3)."
                ),
            )
        )

    return checks, extra_locks, warnings


def _parse_wrapper_cli_specs(raw_specs: list[str], norm_models: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    selected = set(norm_models)
    for item in raw_specs:
        if "=" not in item:
            raise ValueError(f"--deploy-wrapper {item!r}: expected <model>=<path>")
        lhs, rhs = item.split("=", 1)
        mkey = _normalize_model_key(lhs)
        rhs_clean = rhs.strip()
        if not rhs_clean:
            raise ValueError(f"--deploy-wrapper {item!r}: empty wrapper path")
        if mkey not in selected:
            raise ValueError(
                f"--deploy-wrapper model {mkey!r} (from {item!r}) is not in selected --models {norm_models}"
            )
        out[mkey] = Path(rhs_clean)
    return out


def verify_runner_binary_levers(
    binary_path: Path,
    spec_path: Path,
    model_key: str,
    expected_rows: tuple[tuple[str, str, object, str, bool], ...],
    *,
    timeout_s: float = 15.0,
    extra_cli_args: Sequence[str] | None = None,
) -> list[BinaryCheck]:
    """Run `<binary> --list-levers --model-spec <spec> [extra_cli_args...]` CPU-only.

    Closes the internal P0-2 and internal Deep Audit #1 P1-3 test gaps by validating effective
    loaded levers including live deploy-wrapper `--lever` overrides when passed.
    """
    bname = binary_path.name
    if not binary_path.is_file():
        return [
            BinaryCheck(
                model=model_key,
                binary=str(binary_path),
                lever="__binary_exists__",
                expected=True,
                observed=False,
                source="subprocess",
                ok=False,
                reason=f"binary not found: {binary_path}",
            )
        ]

    # CPU-only environment: never touch /dev/accel* or GPU cards during --list-levers probe.
    env = dict(os.environ)
    env["HABANA_VISIBLE_MODULES"] = ""
    cmd = [str(binary_path), "--list-levers", "--model-spec", str(spec_path)]
    if extra_cli_args:
        cmd.extend(str(a) for a in extra_cli_args)
    try:
        proc = subprocess.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
            env=env,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [
            BinaryCheck(
                model=model_key,
                binary=bname,
                lever="__process_exec__",
                expected=0,
                observed=str(exc),
                source="subprocess",
                ok=False,
                reason=f"exec_failed: {exc}",
            )
        ]

    if proc.returncode != 0:
        err_snip = (proc.stderr or proc.stdout or "").strip().splitlines()
        tail = err_snip[-1][:180] if err_snip else "no output"
        return [
            BinaryCheck(
                model=model_key,
                binary=bname,
                lever="__process_exit__",
                expected=0,
                observed=proc.returncode,
                source="subprocess",
                ok=False,
                reason=f"exit_code={proc.returncode}: {tail}",
            )
        ]

    parsed_vals, parsed_srcs = parse_list_levers_output(proc.stdout)
    if not parsed_vals:
        return [
            BinaryCheck(
                model=model_key,
                binary=bname,
                lever="__parse_output__",
                expected=">=1 lever",
                observed=0,
                source="subprocess",
                ok=False,
                reason="no levers parsed from --list-levers stdout",
            )
        ]

    is_tp1_binary = (
        ("tp_runner" not in bname.lower())
        and ("TP1 Pass-3 extensions" in proc.stdout or Path(bname).stem == "banz_qwen4_runner")
    )
    checks: list[BinaryCheck] = []

    def _lookup(canon: str, runner_field: str) -> tuple[bool, object, str]:
        candidates: list[str] = [canon]
        if runner_field and runner_field not in candidates:
            candidates.append(runner_field)
        for alias in BINARY_LEVER_ALIASES.get(canon, ()):
            if alias not in candidates:
                candidates.append(alias)
        for key in candidates:
            if key in parsed_vals:
                return True, parsed_vals[key], f"{key}:{parsed_srcs.get(key, 'cli')}"
        return False, None, "missing"

    for canon_key, runner_field, expected, _group, _chk in expected_rows:
        found, obs, src = _lookup(canon_key, runner_field)
        if not found and canon_key in TP_ONLY_BINARY_LEVERS and is_tp1_binary:
            checks.append(
                BinaryCheck(
                    model=model_key,
                    binary=bname,
                    lever=canon_key,
                    expected=expected,
                    observed="skipped_tp1_only",
                    source="tp1_binary",
                    ok=True,
                    reason="tp_only_lever_not_applicable_to_tp1",
                )
            )
            continue
        ok = found and (type(obs) is type(expected)) and (obs == expected)
        if not found:
            reason = f"missing in --list-levers output (expected {expected!r})"
        elif not ok:
            reason = f"loaded={obs!r} via {src} (expected {expected!r})"
        else:
            reason = "ok"
        checks.append(
            BinaryCheck(
                model=model_key,
                binary=bname,
                lever=canon_key,
                expected=expected,
                observed=("MISSING" if not found else obs),
                source=src,
                ok=ok,
                reason=reason,
            )
        )

    # Also validate immutable policy locks directly on the loaded binary state.
    lock_specs: list[tuple[str, object]] = [
        ("sub4_weight_unpack", "off"),
        ("fp6_weight_unpack", "off"),
        ("enforce_4bit_kv_policy", True),
        ("dynamic_edma_wd_ctxt", False),
        ("preserve_thinking", True),
        ("reasoning_effort", "high"),
    ]
    if model_key == "glm53_flash":
        lock_specs.append(("clear_thinking", False))
    for lkey, lexp in lock_specs:
        found, obs, src = _lookup(lkey, lkey)
        # Note: _coerce_cli_lever_value maps "off" -> False for bool/enum parity; accept both for enum "off".
        if lexp == "off" and obs is False:
            obs_cmp: object = "off"
        else:
            obs_cmp = obs
        ok = found and (type(obs_cmp) is type(lexp)) and (obs_cmp == lexp)
        checks.append(
            BinaryCheck(
                model=model_key,
                binary=bname,
                lever=f"policy_lock:{lkey}",
                expected=lexp,
                observed=("MISSING" if not found else obs_cmp),
                source=src,
                ok=ok,
                reason="ok" if ok else f"binary lock mismatch: observed={obs_cmp!r}, expected={lexp!r}",
            )
        )
    return checks


def _normalize_model_key(raw_m: str) -> str:
    k = raw_m.strip().lower().replace("-", "_")
    if k in ("glm_5.3_flash", "glm53", "glm53_flash"):
        return "glm53_flash"
    if k in ("qwen4", "qwen4_35b_a3b"):
        return "qwen4_35b_a3b"
    return k


def _parse_binary_cli_specs(raw_specs: list[str], norm_models: list[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    selected = set(norm_models)
    for item in raw_specs:
        if "=" in item:
            lhs, rhs = item.split("=", 1)
            mkey = _normalize_model_key(lhs)
            rhs_clean = rhs.strip()
            if not rhs_clean:
                raise ValueError(f"--binary {item!r}: empty binary path")
            path = Path(rhs_clean)
        else:
            raw_clean = item.strip()
            if not raw_clean:
                raise ValueError("--binary: empty binary path")
            path = Path(raw_clean)
            low = path.name.lower()
            if "glm" in low:
                mkey = "glm53_flash"
            elif "qwen" in low:
                mkey = "qwen4_35b_a3b"
            elif len(norm_models) == 1:
                mkey = norm_models[0]
            else:
                raise ValueError(
                    f"ambiguous --binary {item!r} with multiple --models; use <model>=<path>"
                )
        # internal #44d P2-5: fail closed instead of silently ignoring unknown/unselected --binary keys.
        if mkey not in selected:
            raise ValueError(
                f"--binary model {mkey!r} (from {item!r}) is not in selected --models {norm_models}"
            )
        out.setdefault(mkey, []).append(path)
    return out


def run_default_profile_check(
    repo_root: Path,
    models: list[str],
    *,
    abab_json: Path | None = None,
    max_gap_pct: float = 2.0,
    binaries: dict[str, list[Path]] | None = None,
    binary_timeout_s: float = 15.0,
    check_deploy_wrappers: bool | None = None,
    deploy_wrappers: dict[str, Path] | None = None,
    pass_wrapper_args_to_binary: bool = True,
    allow_derived_kv_dequant: bool = False,
    strict_derived_kv: bool = False,
) -> dict[str, object]:
    """Run full Gate A default profile, policy-lock, deploy-wrapper, ABAB, and --binary checks."""
    catalog = parse_speed_lever_catalog(cpp_path=repo_root / "engine" / "src" / "speed_levers.cpp")
    specs: dict[str, dict[str, object]] = {}
    runner_maps: dict[str, dict[str, dict[str, object]]] = {}
    profile_checks: list[ProfileCheck] = []
    binary_checks: list[BinaryCheck] = []
    wrapper_checks: list[WrapperCheck] = []
    wrapper_policy_locks: list[PolicyLockCheck] = []
    audit_warnings: list[AuditWarning] = []
    wrapper_configs: dict[str, dict[str, object]] = {}

    model_files = {
        "glm53_flash": (
            "models/glm53_flash.json",
            ["tools/banz_glm53_runner.cpp"],
            GLM53_EXPECTED_LEVERS,
        ),
        "qwen4_35b_a3b": (
            "models/qwen4_35b_a3b.json",
            ["tools/banz_qwen4_runner.cpp", "tools/banz_qwen4_tp_runner.cpp"],
            QWEN4_EXPECTED_LEVERS,
        ),
    }

    norm_models: list[str] = []
    for raw_m in models:
        k = _normalize_model_key(raw_m)
        if k not in model_files:
            raise ValueError(f"unknown model {raw_m!r}; known: {sorted(model_files)}")
        norm_models.append(k)

    # internal #44d P2-5: also reject unknown/unselected binary keys when called via Python API.
    if binaries:
        selected = set(norm_models)
        unknown_bins = [bk for bk in binaries if bk not in selected]
        if unknown_bins:
            raise ValueError(
                f"unknown or unselected binaries key(s) {unknown_bins!r}; selected models: {norm_models}"
            )
    if deploy_wrappers:
        selected = set(norm_models)
        unknown_w = [wk for wk in deploy_wrappers if wk not in selected]
        if unknown_w:
            raise ValueError(
                f"unknown or unselected deploy_wrappers key(s) {unknown_w!r}; selected models: {norm_models}"
            )

    for mkey in norm_models:
        spec_rel, runner_rels, expected_rows = model_files[mkey]
        spec = json.loads((repo_root / spec_rel).read_text(encoding="utf-8"))
        specs[mkey] = spec
        rmap: dict[str, dict[str, object]] = {}
        for rrel in runner_rels:
            rp = repo_root / rrel
            rmap[rp.name] = parse_runner_engine_levers(rp)
        runner_maps[mkey] = rmap

        spec_levers = spec.get("levers", {}) if isinstance(spec.get("levers"), dict) else {}
        runner_levers = (
            spec.get("runner_levers", {}) if isinstance(spec.get("runner_levers"), dict) else {}
        )
        # internal Deep Audit #1 A2 / P1-2: flag non-empty `runner_levers` blocks whose C++ runner
        # never parses `"runner_levers"` (so editing the block silently has zero runtime effect).
        active_rlever_keys = [k for k in runner_levers if k not in ("opt_in_notes", "notes")]
        if active_rlever_keys:
            has_reader, checked_srcs = _runner_sources_read_runner_levers(repo_root, mkey)
            if not has_reader:
                profile_checks.append(
                    ProfileCheck(
                        model=mkey,
                        lever="__runner_levers_reader__",
                        group="spec_integrity",
                        expected="parsed_by_runner",
                        spec_value=f"{len(active_rlever_keys)}_keys",
                        runner_defaults={s: "unread" for s in checked_srcs},
                        ok=False,
                        reason=(
                            f"{spec_rel} defines {len(active_rlever_keys)} runner_levers keys, "
                            f"but {', '.join(checked_srcs)} never parse \"runner_levers\" (dead block)"
                        ),
                    )
                )

        for canon_key, runner_field, expected, group, check_spec in expected_rows:
            sv: object = None
            sv_from_spec_levers = False
            if canon_key in spec_levers:
                sv = spec_levers[canon_key]
                sv_from_spec_levers = True
            else:
                for alias in SPEC_LEVER_ALIASES.get((mkey, canon_key), ()):
                    if alias in spec_levers:
                        sv = spec_levers[alias]
                        sv_from_spec_levers = True
                        break
                if not sv_from_spec_levers and canon_key in runner_levers:
                    sv = runner_levers[canon_key]
            rdefs: dict[str, object] = {}
            issues: list[str] = []
            if check_spec and (type(sv) is not type(expected) or sv != expected):
                issues.append(
                    f"spec={('MISSING' if sv is None else sv)!r} (expected {expected!r})"
                )
            checked_rl_keys: list[str] = []
            if check_spec and sv_from_spec_levers and canon_key in runner_levers:
                checked_rl_keys.append(canon_key)
            if check_spec and runner_field and runner_field in runner_levers and runner_field not in checked_rl_keys:
                checked_rl_keys.append(runner_field)
            for rlk in checked_rl_keys:
                rfv = runner_levers[rlk]
                if type(rfv) is not type(expected) or rfv != expected:
                    issues.append(
                        f"runner_levers.{rlk}={rfv!r} (expected {expected!r})"
                    )
            if runner_field:
                for rname, fields in rmap.items():
                    if runner_field in fields:
                        rv = fields[runner_field]
                        rdefs[rname] = rv
                        if type(rv) is not type(expected) or rv != expected:
                            issues.append(f"{rname}.{runner_field}={rv!r}")
            profile_checks.append(
                ProfileCheck(
                    model=mkey,
                    lever=canon_key,
                    group=group,
                    expected=expected,
                    spec_value=sv,
                    runner_defaults=rdefs,
                    ok=(len(issues) == 0),
                    reason="ok" if not issues else "; ".join(issues),
                )
            )

        # Resolve and inspect deploy wrapper (internal Deep Audit #1 P1-3 & P1-4).
        # Auto-runs whenever the default deploy wrapper exists unless check_deploy_wrappers=False.
        wcfg: DeployWrapperConfig | None = None
        should_check_wrapper = check_deploy_wrappers is not False
        wpath: Path | None = None
        if deploy_wrappers and mkey in deploy_wrappers:
            wpath = deploy_wrappers[mkey]
        elif should_check_wrapper and mkey in DEFAULT_DEPLOY_WRAPPERS:
            cand_wp = repo_root / DEFAULT_DEPLOY_WRAPPERS[mkey]
            if cand_wp.is_file() or check_deploy_wrappers is True:
                wpath = cand_wp
        if should_check_wrapper and wpath is not None:
            if not wpath.is_file():
                wrapper_checks.append(
                    WrapperCheck(
                        model=mkey,
                        wrapper=str(wpath),
                        item="__wrapper_exists__",
                        wrapper_value="MISSING",
                        spec_value="exists",
                        expected_value="exists",
                        ok=False,
                        reason=f"deploy wrapper not found: {wpath}",
                    )
                )
            else:
                wcfg = parse_deploy_wrapper(wpath)
                wrapper_configs[mkey] = asdict(wcfg)
                wc, wl, ww = _evaluate_deploy_wrapper(
                    mkey,
                    wcfg,
                    spec,
                    expected_rows,
                    allow_derived_kv_dequant=allow_derived_kv_dequant,
                    strict_derived_kv=strict_derived_kv,
                )
                wrapper_checks.extend(wc)
                wrapper_policy_locks.extend(wl)
                audit_warnings.extend(ww)
        else:
            # Even without a wrapper file, flag spec-declared incr_kv_deq=true (P1-4).
            if (
                runner_levers.get("incr_kv_deq") is True
                or spec_levers.get("incr_kv_deq") is True
            ):
                kv_cache = spec.get("kv_cache") if isinstance(spec.get("kv_cache"), dict) else {}
                base_bits = KNOWN_KV_BITS.get(str(kv_cache.get("dtype", "")).strip().lower(), 4.0)
                eff_bits = round(base_bits + DERIVED_BF16_DEQUANT_EXTRA_BITS, 3)
                sev = "WAIVED" if allow_derived_kv_dequant else ("FAIL" if strict_derived_kv else "WARNING")
                audit_warnings.append(
                    AuditWarning(
                        model=mkey,
                        scope=f"spec:{mkey}",
                        code="kv_4bit_policy:derived_bf16_dequant_buffer",
                        severity=sev,
                        effective_kv_bits=eff_bits,
                        waived=allow_derived_kv_dequant,
                        detail=(
                            f"spec enables incr_kv_deq=true (~{eff_bits:.1f} b/e effective KV "
                            f"footprint including derived BF16 dequant buffer)."
                        ),
                    )
                )

        if binaries and mkey in binaries:
            extra_args = (
                wcfg.binary_probe_args
                if (wcfg is not None and pass_wrapper_args_to_binary)
                else None
            )
            for bpath in binaries[mkey]:
                binary_checks.extend(
                    verify_runner_binary_levers(
                        bpath,
                        repo_root / spec_rel,
                        mkey,
                        expected_rows,
                        timeout_s=binary_timeout_s,
                        extra_cli_args=extra_args,
                    )
                )

    policy_locks = _check_policy_locks(repo_root, norm_models, catalog, specs, runner_maps)
    policy_locks.extend(wrapper_policy_locks)
    abab_checks = evaluate_abab_json(abab_json, max_gap_pct=max_gap_pct) if abab_json else []

    profile_fails = [c for c in profile_checks if not c.ok]
    lock_fails = [lk for lk in policy_locks if not lk.ok]
    wrapper_fails = [wc for wc in wrapper_checks if not wc.ok]
    abab_fails = [ab for ab in abab_checks if not ab.ok]
    binary_fails = [bc for bc in binary_checks if not bc.ok]
    kv_warnings = [w for w in audit_warnings if w.code.startswith("kv_4bit_policy:")]
    audit_fail_items = [w for w in audit_warnings if w.severity == "FAIL"]
    strict_pass = (
        (len(profile_fails) == 0)
        and (len(lock_fails) == 0)
        and (len(wrapper_fails) == 0)
        and (len(abab_fails) == 0)
        and (len(binary_fails) == 0)
        and (len(audit_fail_items) == 0)
    )

    return {
        "gate": "A_default_profile",
        "schema_version": 1,
        "summary": {
            "strict_pass": strict_pass,
            "profile_checks_total": len(profile_checks),
            "profile_checks_passed": len(profile_checks) - len(profile_fails),
            "profile_checks_failed": len(profile_fails),
            "policy_locks_total": len(policy_locks),
            "policy_locks_passed": len(policy_locks) - len(lock_fails),
            "policy_locks_failed": len(lock_fails),
            "wrapper_checks_total": len(wrapper_checks),
            "wrapper_checks_passed": len(wrapper_checks) - len(wrapper_fails),
            "wrapper_checks_failed": len(wrapper_fails),
            "kv_policy_warnings": sum(1 for w in kv_warnings if w.severity in ("WARNING", "FAIL")),
            "audit_warnings_total": len(audit_warnings),
            "audit_warnings_failed": len(audit_fail_items),
            "abab_checks_total": len(abab_checks),
            "abab_checks_failed": len(abab_fails),
            "binary_checks_total": len(binary_checks),
            "binary_checks_passed": len(binary_checks) - len(binary_fails),
            "binary_checks_failed": len(binary_fails),
        },
        "policy_locks": [asdict(lk) for lk in policy_locks],
        "profile_checks": [asdict(c) for c in profile_checks],
        "wrapper_checks": [asdict(wc) for wc in wrapper_checks],
        "wrapper_configs": wrapper_configs,
        "kv_policy_audit": [asdict(w) for w in kv_warnings],
        "audit_warnings": [asdict(w) for w in audit_warnings],
        "abab_checks": [asdict(ab) for ab in abab_checks],
        "binary_checks": [asdict(bc) for bc in binary_checks],
    }


def render_markdown(report: dict[str, object]) -> str:
    s = report["summary"]
    lines = [
        "# Pass-6 Gate A: Default Production Profile & Policy-Lock Report",
        "",
        f"- **Strict Verdict:** {'PASS' if s['strict_pass'] else 'FAIL'}",
        f"- **Policy Locks:** {s['policy_locks_passed']}/{s['policy_locks_total']} PASS "
        f"(failed={s['policy_locks_failed']})",
        f"- **Production Profile Levers:** {s['profile_checks_passed']}/{s['profile_checks_total']} PASS "
        f"(failed={s['profile_checks_failed']})",
        f"- **Deploy Wrapper Parity:** {s.get('wrapper_checks_passed', 0)}/{s.get('wrapper_checks_total', 0)} PASS "
        f"(failed={s.get('wrapper_checks_failed', 0)})",
        f"- **KV Derived Dequant / Audit Warnings:** {s.get('audit_warnings_total', 0)} total "
        f"(kv_warnings={s.get('kv_policy_warnings', 0)}, failed={s.get('audit_warnings_failed', 0)})",
        f"- **ABAB Checks:** {s['abab_checks_total'] - s['abab_checks_failed']}/{s['abab_checks_total']} PASS",
        f"- **Runner Binary `--list-levers` Checks:** {s.get('binary_checks_passed', 0)}/{s.get('binary_checks_total', 0)} PASS (failed={s.get('binary_checks_failed', 0)})",
        "",
        "## Immutable Policy Locks",
        "| Scope | Lock | Status | Expected | Observed |",
        "|---|---|---|---|---|",
    ]
    for lk in report["policy_locks"]:
        st = "PASS" if lk["ok"] else "**FAIL**"
        lines.append(
            f"| `{lk['scope']}` | `{lk['lock_name']}` | {st} | `{lk['expected']}` | `{lk['observed']}` |"
        )
    lines.extend(
        [
            "",
            "## Production Default Lever Gaps",
            "| Model | Group | Lever | Spec JSON | Runner Defaults | Status |",
            "|---|---|---|---|---|---|",
        ]
    )
    for c in report["profile_checks"]:
        sv = "MISSING" if c["spec_value"] is None else str(c["spec_value"])
        rd = ", ".join(f"{k}={v}" for k, v in c["runner_defaults"].items()) or "-"
        st = "PASS" if c["ok"] else f"**GAP ({c['reason']})**"
        lines.append(
            f"| `{c['model']}` | `{c['group']}` | `{c['lever']}` | `{sv}` | `{rd}` | {st} |"
        )
    if report.get("wrapper_checks"):
        lines.extend(
            [
                "",
                "## Deploy Wrapper Parity (`deploy/*.sh`)",
                "| Model | Wrapper | Item | Wrapper Value | Spec JSON | Expected Live | Status |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for wc in report["wrapper_checks"]:
            st = "PASS" if wc["ok"] else f"**DRIFT ({wc['reason']})**"
            lines.append(
                f"| `{wc['model']}` | `{wc['wrapper']}` | `{wc['item']}` | `{wc['wrapper_value']}` "
                f"| `{wc['spec_value']}` | `{wc['expected_value']}` | {st} |"
            )
    if report.get("audit_warnings"):
        lines.extend(
            [
                "",
                "## KV Policy & Deploy Audit Warnings",
                "| Model | Scope | Code | Severity | Eff KV b/e | Detail |",
                "|---|---|---|---|---:|---|",
            ]
        )
        for aw in report["audit_warnings"]:
            eb = "-" if aw["effective_kv_bits"] is None else f"{aw['effective_kv_bits']:.1f}"
            lines.append(
                f"| `{aw['model']}` | `{aw['scope']}` | `{aw['code']}` | **{aw['severity']}** "
                f"| {eb} | {aw['detail']} |"
            )
    if report["abab_checks"]:
        lines.extend(
            [
                "",
                "## Default vs Stacked Turbo ABAB",
                "| Label | Default tok/s | Stacked tok/s | Gap % | Max % | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for ab in report["abab_checks"]:
            st = "PASS" if ab["ok"] else f"**FAIL ({ab['reason']})**"
            lines.append(
                f"| `{ab['label']}` | {ab['default_tok_s']:.2f} | {ab['stacked_tok_s']:.2f} "
                f"| {ab['gap_pct']:+.2f}% | {ab['max_gap_pct']:.2f}% | {st} |"
            )
    if report.get("binary_checks"):
        lines.extend(
            [
                "",
                "## Runner Binary `--list-levers --model-spec` Verification",
                "| Model | Binary | Lever | Expected | Observed | Source | Status |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for bc in report["binary_checks"]:
            st = "PASS" if bc["ok"] else f"**FAIL ({bc['reason']})**"
            lines.append(
                f"| `{bc['model']}` | `{bc['binary']}` | `{bc['lever']}` | `{bc['expected']}` "
                f"| `{bc['observed']}` | `{bc['source']}` | {st} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=default_root)
    ap.add_argument("--models", default="glm53_flash,qwen4_35b_a3b")
    ap.add_argument(
        "--abab-json",
        type=Path,
        help="Optional ABAB JSON verifying default launch is within <= 2.0%% of stacked turbo",
    )
    ap.add_argument("--max-gap-pct", type=float, default=2.0)
    ap.add_argument(
        "--binary",
        action="append",
        default=[],
        help=(
            "Optional runner binary path (or <model>=<path>, repeatable) to probe CPU-only via "
            "`--list-levers --model-spec <json>` to verify effective loaded levers (P0-2)."
        ),
    )
    ap.add_argument("--binary-timeout", type=float, default=15.0)
    wrap_grp = ap.add_mutually_exclusive_group()
    wrap_grp.add_argument(
        "--check-deploy-wrappers",
        dest="check_deploy_wrappers",
        action="store_true",
        default=None,
        help=(
            "Require and validate deploy/*_runner_wrap.sh parity against model JSON specs and "
            "expected live defaults (auto-runs by default whenever deploy wrappers exist)."
        ),
    )
    wrap_grp.add_argument(
        "--no-check-deploy-wrappers",
        dest="check_deploy_wrappers",
        action="store_false",
        help="Skip deploy wrapper parity checks.",
    )
    ap.add_argument(
        "--deploy-wrapper",
        action="append",
        default=[],
        help="Override deploy wrapper path as <model>=<path> (repeatable).",
    )
    ap.add_argument(
        "--no-wrapper-binary-args",
        action="store_true",
        help="Do not forward parsed deploy wrapper --lever flags to --binary --list-levers probes.",
    )
    kv_grp = ap.add_mutually_exclusive_group()
    kv_grp.add_argument(
        "--strict-derived-kv",
        action="store_true",
        help="Fail --strict when derived BF16 KV dequant buffer (incr_kv_deq=on without --no-kv-deq-buf) is active.",
    )
    kv_grp.add_argument(
        "--allow-derived-kv-dequant",
        action="store_true",
        help="Record explicit owner waiver for derived BF16 KV dequant shadow buffer (Audit #1 P1-4).",
    )
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--format", choices=("both", "json", "markdown"), default="both")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Always exit 0")
    mode.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on any missing/off canonical lever, policy-lock violation, or ABAB gap > max",
    )
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    try:
        norm_models = [_normalize_model_key(m) for m in models]
        binaries = _parse_binary_cli_specs(args.binary, norm_models) if args.binary else None
        wrappers = (
            _parse_wrapper_cli_specs(args.deploy_wrapper, norm_models)
            if args.deploy_wrapper
            else None
        )
        report = run_default_profile_check(
            args.repo_root,
            models,
            abab_json=args.abab_json,
            max_gap_pct=args.max_gap_pct,
            binaries=binaries,
            binary_timeout_s=args.binary_timeout,
            check_deploy_wrappers=args.check_deploy_wrappers,
            deploy_wrappers=wrappers,
            pass_wrapper_args_to_binary=(not args.no_wrapper_binary_args),
            allow_derived_kv_dequant=args.allow_derived_kv_dequant,
            strict_derived_kv=args.strict_derived_kv,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    md_text = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8", newline="\n")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8", newline="\n")

    if args.format in ("markdown", "both"):
        print(md_text, end="")
    if args.format in ("json", "both"):
        print(json_text, end="")

    if args.strict and not report["summary"]["strict_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
