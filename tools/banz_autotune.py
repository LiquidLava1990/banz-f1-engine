#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 ABAB speed-lever auto-tuner (clean-room, zero third-party deps).

Runs paired A-B-A-B benchmarks over candidate toggleable engine levers, rejects
any toggle that introduces NaNs, cosine drift, exact-match diffs, or speed
regressions, and emits a locked JSON profile ready for models/<name>.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

def _require(cond: object, msg: object = "invariant check failed") -> None:
    """Enforce a runtime invariant unconditionally (never stripped by python -O)."""
    if not cond:
        raise ValueError(str(msg))


FORBIDDEN_LEVERS = frozenset({"dynamic_edma_wd_ctxt", "qwen4_swz_f8", "b2b_no_fence"})
LOCKED_TRUE_LEVERS = frozenset({"enforce_4bit_kv_policy"})
# Full FP8 weights policy lock: sub-FP8 weight unpack levers stay "off" unless --allow-experimental.
LOCKED_OFF_WEIGHT_LEVERS = frozenset({"sub4_weight_unpack", "fp6_weight_unpack"})

# Canonical 15 experimental levers in the 76-lever registry (require --allow-experimental).
EXPERIMENTAL_LEVERS = frozenset(
    {
        # Pass-1 / Pass-3 experimental levers (8, incl. sub4_weight_unpack full-FP8 policy lock)
        "two_lane_directwave",
        "chained_step_ecb",
        "prmoe_expert_dedup",
        "sub4_weight_unpack",
        "sram_hot_expert_pin",
        "prefix_prefill_skip",
        "direct_scaleup_nic",
        "expert_parallel_moe",
        # Pass-5 experimental levers (7)
        "mme_prefill_flash_attn",
        "mme_prefill_flash_fp8",
        "fwht_k_fp8_mme",
        "diag_k_scale_eq",
        "fp6_weight_unpack",
        "edma5_sram_prefetch",
        "native_mtp_draft",
    }
)

# Pass-5 safe candidate levers (5, eligible without --allow-experimental).
PASS5_SAFE_CANDIDATES: list[tuple[str, list[object]]] = [
    ("prmoe_grp8_decode", [True]),
    ("adaptive_spec_depth", [True]),
    ("prompt_lookup_spec", [True]),
    ("slim_decode_swiglu_elf", [True, False]),
    ("slim_decode_splitkv_short", [True, False]),
]

# Pass-5 experimental candidate levers (7, opt-in via --allow-experimental).
# Full FP8 ("off") remains locked default for sub4_weight_unpack and fp6_weight_unpack.
PASS5_EXPERIMENTAL_CANDIDATES: list[tuple[str, list[object]]] = [
    ("mme_prefill_flash_attn", [True]),
    ("mme_prefill_flash_fp8", [True]),
    ("fwht_k_fp8_mme", [True]),
    ("diag_k_scale_eq", [True]),
    ("fp6_weight_unpack", ["fp6_e3m2", "int6"]),
    ("edma5_sram_prefetch", [True]),
    ("native_mtp_draft", [True]),
]

# Canonical allowed values for all 7 enum levers (exact parity with C++/Rust registry).
ENUM_LEVER_VALUES: dict[str, tuple[str, ...]] = {
    "sram_lm_head_shortlist": ("off", "16k", "32k"),
    "sub4_weight_unpack": ("off", "int4", "mxfp4", "nvfp4"),
    "drafter_mode": ("off", "mtp", "dflash2", "dspine2", "dfly2", "prompt_lookup"),
    "kv_mode": ("int4", "fwht_int4", "pure3bit"),
    "reasoning_effort": ("high", "xhigh", "max", "low"),
    "expert_parallel_moe": ("off", "ep2", "ep4", "ep8"),
    "fp6_weight_unpack": ("off", "fp6_e3m2", "int6"),
}

# Canonical defaults for all 76 speed levers (exact parity with C++ kCatalog / Rust LEVER_CATALOG).
LEVER_DEFAULTS: dict[str, object] = {
    # runtime (14)
    "async_cached_ccb": True,
    "warm_tpc_icache": True,
    "barrier_collapse": True,
    "b2b_no_fence": False,
    "ecb_cmd_sfg": True,
    "high_priority_stream": True,
    "raw_fence_spin": True,
    "depth2_enqueue_ahead": True,
    "two_lane_directwave": False,
    "chained_step_ecb": False,
    "tpc_two_boxes": False,
    "resident_hot_swap": True,
    "tdp_600w_lock": True,
    "lean_numa1_pin": True,
    # kernels (8)
    "prmoe_swz_f8": True,
    "prmoe_expert_dedup": False,
    "prmoe_fp8_act": True,
    "fused_hc_post_norm": True,
    "fused_hc_pre_mix": True,
    "gdn_diag_inv16": True,
    "kda_prefill_causal": True,
    "ple_host_pdma_overlap": True,
    # mme (7)
    "ocp_fp8_div2": True,
    "dense_fp8_143": True,
    "lm_head_fp8_143": True,
    "mme_rmw_bf16_add": True,
    "mme_dual_out_03ff": True,
    "sram_lm_head_shortlist": "off",
    "sub4_weight_unpack": "off",
    # memory (4)
    "sram_arena_persist": True,
    "sram_hot_expert_pin": False,
    "static_qman_5edma": True,
    "dynamic_edma_wd_ctxt": False,
    # speculation (4)
    "drafter_mode": "off",
    "dflash2_early_tap_overlap": False,
    "adaptive_curve_k": True,
    "ple_conv_spec_rollback": True,
    # kv (4)
    "kv_mode": "int4",
    "enforce_4bit_kv_policy": True,
    "cascade_prefix_attn": False,
    "prefix_prefill_skip": False,
    # collectives (4)
    "fast_ar_shm": True,
    "pdma_tx_bf16_add": True,
    "split_half_mme_ar": False,
    "direct_scaleup_nic": False,
    # loader (4)
    "skip_load_crc": False,
    "parallel_load_crc": True,
    "load_odirect": True,
    "pdma_4mib_double_buf": True,
    # scheduler (4)
    "nanoflow_mixed_step": True,
    "thinking_always_on": False,
    "preserve_thinking": True,
    "reasoning_effort": "high",
    # Pass-3 levers (11)
    "mme_grouped_moe_prefill": True,
    "mme_grouped_moe_decode": True,
    "mme_longctx_attn": True,
    "splitkv_int4_inline": True,
    "qo_side_fwht": True,
    "batched_dsa_indexer_mme": True,
    "decode_compact_elfs": True,
    "inner_layer_fusion": True,
    "expert_parallel_moe": "off",
    "batched_drafter_oncard": True,
    "hugepages_dma": False,
    # Pass-5 levers (12)
    "mme_prefill_flash_attn": False,
    "mme_prefill_flash_fp8": False,
    "fwht_k_fp8_mme": False,
    "diag_k_scale_eq": False,
    "fp6_weight_unpack": "off",
    "edma5_sram_prefetch": False,
    "prmoe_grp8_decode": False,
    "adaptive_spec_depth": False,
    "native_mtp_draft": False,
    "prompt_lookup_spec": False,
    "slim_decode_swiglu_elf": True,
    "slim_decode_splitkv_short": True,
}


def normalize_lever_name(raw: str) -> str:
    """Normalize a speed lever name identically to C++/Rust `normalize_key` (`-` -> `_`, lower)."""
    return raw.strip().replace("-", "_").lower()


def _is_true_value(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() in ("on", "true", "1", "yes", "enable", "enabled")


def _is_enabling_value(val: object) -> bool:
    if isinstance(val, bool):
        return val
    return str(val).strip().lower() not in ("off", "none", "false", "0", "no", "disable", "disabled")


def lever_default(lever: str) -> object:
    """Return the canonical registry default value for `lever` (normalizing `-`/`_`/case)."""
    return LEVER_DEFAULTS.get(normalize_lever_name(lever), False)


def is_experimental_enabling(lever: str, candidate_val: object) -> bool:
    """Return True if setting `lever = candidate_val` enables an experimental lever."""
    norm = normalize_lever_name(lever)
    if norm not in EXPERIMENTAL_LEVERS:
        return False
    return _is_enabling_value(candidate_val)


def is_weight_policy_blocked(
    lever: str, candidate_val: object, allow_experimental: bool = False
) -> bool:
    """Return True if `lever = candidate_val` violates the locked-off full-FP8 weight policy."""
    if allow_experimental:
        return False
    return normalize_lever_name(lever) in LOCKED_OFF_WEIGHT_LEVERS and _is_enabling_value(
        candidate_val
    )


def parse_val_for_lever(lever: str, raw: str) -> object:
    """Parse a CLI option token keeping string form for enum levers (e.g. 'off' stays 'off')."""
    norm = normalize_lever_name(lever)
    if norm in ENUM_LEVER_VALUES:
        return normalize_lever_name(raw)
    return parse_val(raw)


def parse_candidates_arg(
    raw_candidates: str, initial: dict[str, object]
) -> list[tuple[str, list[object]]]:
    """Parse `--candidates` CSV, normalizing keys and expanding bare bool/enum levers accurately."""
    norm_initial = {normalize_lever_name(k): v for k, v in initial.items()}
    cands: list[tuple[str, list[object]]] = []
    for item in raw_candidates.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            k, opts = item.split("=", 1)
            nk = normalize_lever_name(k)
            cands.append((nk, [parse_val_for_lever(nk, o) for o in opts.split("|") if o.strip()]))
        else:
            nk = normalize_lever_name(item)
            cur = norm_initial.get(nk, lever_default(nk))
            if nk in ENUM_LEVER_VALUES:
                cur_s = normalize_lever_name(fmt_val(cur))
                cands.append((nk, [opt for opt in ENUM_LEVER_VALUES[nk] if opt != cur_s]))
            else:
                cands.append((nk, [not _is_true_value(cur)]))
    return cands


def build_pass5_candidates(include_experimental: bool = False) -> list[tuple[str, list[object]]]:
    """Return Pass-5 ABAB candidate list (experimental levers included only when opted in)."""
    cands = [(k, list(opts)) for k, opts in PASS5_SAFE_CANDIDATES]
    if include_experimental:
        cands.extend((k, list(opts)) for k, opts in PASS5_EXPERIMENTAL_CANDIDATES)
    return cands


@dataclass(frozen=True)
class TrialMetrics:
    tok_s: float
    step_ms: float = 0.0
    cos: float = 1.0
    nan_count: int = 0
    exact: bool = True
    ok: bool = True
    note: str = ""


@dataclass(frozen=True)
class LeverDecision:
    lever: str
    old_val: str
    new_val: str
    base_tok_s: float
    cand_tok_s: float
    gain_pct: float
    min_cos: float
    accepted: bool
    reason: str


def fmt_val(val: object) -> str:
    if isinstance(val, bool):
        return "on" if val else "off"
    return str(val)


def parse_val(raw: str) -> object:
    low = raw.strip().lower()
    if low in ("on", "true", "1"):
        return True
    if low in ("off", "false", "0"):
        return False
    return raw.strip()


def format_levers_arg(levers: dict[str, object]) -> str:
    return ",".join(f"{k}={fmt_val(v)}" for k, v in sorted(levers.items()))


_RE_RUNNER_TOK_S = re.compile(r"(?:agg_)?tok[_/]s\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_RE_RUNNER_STEP_MS = re.compile(r"step_ms\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_RE_RUNNER_COS = re.compile(r"cos(?:_final)?\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_RE_RUNNER_NAN = re.compile(r"nan(?:_count)?\s*[:=]\s*([0-9]+)", re.I)
_RE_RUNNER_EXACT = re.compile(r"exact\s*[:=]\s*(true|false|1|0)", re.I)


def parse_runner_output(stdout: str) -> TrialMetrics:
    """Parse JSON line (preferred) or key=value metrics from runner stdout."""
    for line in reversed(stdout.splitlines()):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if "tok_s" in obj or "agg_tok_s" in obj:
                    tok_s = float(obj.get("tok_s", obj.get("agg_tok_s", 0.0)))
                    return TrialMetrics(
                        tok_s=tok_s,
                        step_ms=float(obj.get("step_ms", 0.0)),
                        cos=float(obj.get("cos", obj.get("cos_final", 1.0))),
                        nan_count=int(obj.get("nan_count", obj.get("nan", 0))),
                        exact=bool(obj.get("exact", True)),
                        ok=math.isfinite(tok_s) and tok_s > 0.0,
                    )
            except (ValueError, TypeError):
                pass
    m_tok = _RE_RUNNER_TOK_S.search(stdout)
    if not m_tok:
        return TrialMetrics(0.0, ok=False, note="missing tok_s in output")
    m_ms = _RE_RUNNER_STEP_MS.search(stdout)
    m_cos = _RE_RUNNER_COS.search(stdout)
    m_nan = _RE_RUNNER_NAN.search(stdout)
    m_ex = _RE_RUNNER_EXACT.search(stdout)
    exact = True if not m_ex else m_ex.group(1).lower() in ("true", "1")
    return TrialMetrics(
        tok_s=float(m_tok.group(1)),
        step_ms=float(m_ms.group(1)) if m_ms else 0.0,
        cos=float(m_cos.group(1)) if m_cos else 1.0,
        nan_count=int(m_nan.group(1)) if m_nan else 0,
        exact=exact,
        ok=True,
    )


def abab_evaluate(
    lever: str,
    candidate_val: object,
    current: dict[str, object],
    run_fn: Callable[[dict[str, object]], TrialMetrics],
    min_gain_pct: float = 0.5,
    min_cos: float = 0.995,
    require_exact: bool = False,
    pairs: int = 2,
    allow_experimental: bool = False,
) -> LeverDecision:
    norm_lever = normalize_lever_name(lever)
    old_val = current.get(norm_lever, current.get(lever, lever_default(norm_lever)))
    old_s, new_s = fmt_val(old_val), fmt_val(candidate_val)
    if norm_lever in FORBIDDEN_LEVERS:
        return LeverDecision(norm_lever, old_s, new_s, 0.0, 0.0, 0.0, 1.0, False, "hw_fault_gated")
    if norm_lever in LOCKED_TRUE_LEVERS and not _is_true_value(candidate_val):
        return LeverDecision(norm_lever, old_s, new_s, 0.0, 0.0, 0.0, 1.0, False, "policy_locked_true")
    if is_weight_policy_blocked(norm_lever, candidate_val, allow_experimental=allow_experimental):
        return LeverDecision(
            norm_lever, old_s, new_s, 0.0, 0.0, 0.0, 1.0, False, "weight_policy_locked_off"
        )
    if is_experimental_enabling(norm_lever, candidate_val) and not allow_experimental:
        return LeverDecision(norm_lever, old_s, new_s, 0.0, 0.0, 0.0, 1.0, False, "experimental_gated")

    cand_cfg = dict(current)
    cand_cfg[norm_lever] = candidate_val
    base_runs: list[TrialMetrics] = []
    cand_runs: list[TrialMetrics] = []
    for _ in range(max(1, pairs)):
        a = run_fn(current)
        if not a.ok:
            return LeverDecision(norm_lever, old_s, new_s, 0.0, 0.0, 0.0, a.cos, False, f"base_fail:{a.note}")
        b = run_fn(cand_cfg)
        if not b.ok:
            return LeverDecision(norm_lever, old_s, new_s, a.tok_s, 0.0, -100.0, b.cos, False, f"cand_fail:{b.note}")
        if b.nan_count > 0:
            return LeverDecision(norm_lever, old_s, new_s, a.tok_s, b.tok_s, 0.0, b.cos, False, "nan_detected")
        if b.cos < min_cos:
            return LeverDecision(norm_lever, old_s, new_s, a.tok_s, b.tok_s, 0.0, b.cos, False, f"cos<{min_cos}")
        if require_exact and not b.exact:
            return LeverDecision(norm_lever, old_s, new_s, a.tok_s, b.tok_s, 0.0, b.cos, False, "not_exact")
        base_runs.append(a)
        cand_runs.append(b)

    base_med = statistics.median(r.tok_s for r in base_runs)
    cand_med = statistics.median(r.tok_s for r in cand_runs)
    gain_pct = ((cand_med / base_med) - 1.0) * 100.0 if base_med > 0.0 else 0.0
    worst_cos = min(r.cos for r in cand_runs)
    accepted = gain_pct >= min_gain_pct
    reason = "accepted" if accepted else f"gain<{min_gain_pct:.2f}%"
    return LeverDecision(norm_lever, old_s, new_s, base_med, cand_med, gain_pct, worst_cos, accepted, reason)


def autotune(
    initial: dict[str, object],
    candidates: list[tuple[str, list[object]]],
    run_fn: Callable[[dict[str, object]], TrialMetrics],
    min_gain_pct: float = 0.5,
    min_cos: float = 0.995,
    require_exact: bool = False,
    pairs: int = 2,
    allow_experimental: bool = False,
) -> tuple[dict[str, object], list[LeverDecision]]:
    best: dict[str, object] = {}
    for raw_k, raw_v in initial.items():
        nk = normalize_lever_name(raw_k)
        if nk in FORBIDDEN_LEVERS:
            continue
        if nk in LOCKED_OFF_WEIGHT_LEVERS and not allow_experimental and _is_enabling_value(raw_v):
            best[nk] = "off"
            continue
        best[nk] = raw_v
    best["enforce_4bit_kv_policy"] = True
    decisions: list[LeverDecision] = []
    for raw_lever, options in candidates:
        lever = normalize_lever_name(raw_lever)
        for opt in options:
            if fmt_val(opt) == fmt_val(best.get(lever, lever_default(lever))):
                continue
            dec = abab_evaluate(
                lever, opt, best, run_fn,
                min_gain_pct=min_gain_pct,
                min_cos=min_cos,
                require_exact=require_exact,
                pairs=pairs,
                allow_experimental=allow_experimental,
            )
            decisions.append(dec)
            if dec.accepted:
                best[lever] = opt
    return best, decisions


def make_shell_runner(cmd_template: str, timeout_s: int) -> Callable[[dict[str, object]], TrialMetrics]:
    def _run(cfg: dict[str, object]) -> TrialMetrics:
        levers_arg = format_levers_arg(cfg)
        argv = [tok.replace("{levers}", levers_arg) for tok in shlex.split(cmd_template)]
        if not argv:
            return TrialMetrics(0.0, ok=False, note="empty_cmd")
        try:
            proc = subprocess.run(
                [argv[0], *argv[1:]], capture_output=True, text=True, timeout=timeout_s, check=False
            )
        except subprocess.TimeoutExpired:
            return TrialMetrics(0.0, ok=False, note="timeout")
        if proc.returncode != 0:
            return TrialMetrics(0.0, ok=False, note=f"rc={proc.returncode}")
        return parse_runner_output(proc.stdout + "\n" + proc.stderr)
    return _run


def self_test() -> int:
    def mock_run(cfg: dict[str, object]) -> TrialMetrics:
        if cfg.get("bad_nan"):
            return TrialMetrics(200.0, cos=0.999, nan_count=2)
        if cfg.get("bad_cos"):
            return TrialMetrics(250.0, cos=0.980)
        if cfg.get("bad_exact"):
            return TrialMetrics(180.0, cos=0.999, exact=False)
        spd = 100.0
        if cfg.get("good_fast"):
            spd *= 1.18
        if cfg.get("slow_lever"):
            spd *= 0.92
        if cfg.get("kv_mode") == "pure3bit":
            spd *= 1.07
        return TrialMetrics(spd, step_ms=1000.0 / spd, cos=0.9985, nan_count=0, exact=True)

    init: dict[str, object] = {"good_fast": False, "slow_lever": False, "kv_mode": "fwht_int4"}
    cands = [
        ("dynamic_edma_wd_ctxt", [True]),
        ("enforce_4bit_kv_policy", [False]),
        ("good_fast", [True]),
        ("slow_lever", [True]),
        ("bad_nan", [True]),
        ("bad_cos", [True]),
        ("bad_exact", [True]),
        ("kv_mode", ["int4", "pure3bit"]),
    ]
    tuned, decs = autotune(init, cands, mock_run, min_gain_pct=0.5, min_cos=0.995, require_exact=True, pairs=2)
    by_name = {d.lever: d for d in decs if d.accepted or d.lever != "kv_mode"}
    _require(tuned["good_fast"] is True, 'tuned["good_fast"] is True')
    _require(tuned["slow_lever"] is False, 'tuned["slow_lever"] is False')
    _require(tuned["kv_mode"] == "pure3bit", 'tuned["kv_mode"] == "pure3bit"')
    _require(tuned["enforce_4bit_kv_policy"] is True, 'tuned["enforce_4bit_kv_policy"] is True')
    _require("dynamic_edma_wd_ctxt" not in tuned, '"dynamic_edma_wd_ctxt" not in tuned')
    _require(by_name["dynamic_edma_wd_ctxt"].reason == "hw_fault_gated", 'by_name["dynamic_edma_wd_ctxt"].reason == "hw_fault_gated"')
    _require(by_name["enforce_4bit_kv_policy"].reason == "policy_locked_true", 'by_name["enforce_4bit_kv_policy"].reason == "policy_locked_true"')
    _require(by_name["bad_nan"].reason == "nan_detected", 'by_name["bad_nan"].reason == "nan_detected"')
    _require(by_name["bad_cos"].reason.startswith("cos<"), 'by_name["bad_cos"].reason.startswith("cos<")')
    _require(by_name["bad_exact"].reason == "not_exact", 'by_name["bad_exact"].reason == "not_exact"')
    p1 = parse_runner_output('log\n{"agg_tok_s": 165.7, "step_ms": 48.3, "cos_final": 0.9991, "nan": 0}')
    _require(abs(p1.tok_s - 165.7) < 1e-6 and abs(p1.cos - 0.9991) < 1e-6, 'abs(p1.tok_s - 165.7) < 1e-6 and abs(p1.cos - 0.9991) < 1e-6')
    p2 = parse_runner_output("BENCH tok_s=285.74 step_ms=3.50 cos=0.9977 nan=0 exact=true")
    _require(abs(p2.tok_s - 285.74) < 1e-6 and p2.exact, 'abs(p2.tok_s - 285.74) < 1e-6 and p2.exact')

    # Pass-5 candidate catalog & experimental / full-FP8 weight policy gate checks.
    _require(len(LEVER_DEFAULTS) == 76, 'len(LEVER_DEFAULTS) == 76')
    _require(len(ENUM_LEVER_VALUES) == 7, 'len(ENUM_LEVER_VALUES) == 7')
    _require(len(EXPERIMENTAL_LEVERS) == 15, 'len(EXPERIMENTAL_LEVERS) == 15')
    _require(LOCKED_OFF_WEIGHT_LEVERS == frozenset({"sub4_weight_unpack", "fp6_weight_unpack"}), 'LOCKED_OFF_WEIGHT_LEVERS == frozenset({"sub4_weight_unpack", "fp6_weight_unpack"})')
    safe_p5 = build_pass5_candidates(include_experimental=False)
    all_p5 = build_pass5_candidates(include_experimental=True)
    _require(len(safe_p5) == 5, 'len(safe_p5) == 5')
    _require(len(all_p5) == 12, 'len(all_p5) == 12')

    def mock_p5(cfg: dict[str, object]) -> TrialMetrics:
        spd = 100.0
        if cfg.get("prmoe_grp8_decode"):
            spd *= 1.12
        if cfg.get("mme_prefill_flash_attn"):
            spd *= 1.25
        if cfg.get("fp6_weight_unpack") == "fp6_e3m2":
            spd *= 1.15
        if cfg.get("sub4_weight_unpack") == "nvfp4":
            spd *= 1.20
        if not cfg.get("slim_decode_swiglu_elf", True):
            spd *= 0.94
        return TrialMetrics(spd, step_ms=1000.0 / spd, cos=0.999, nan_count=0, exact=True)

    p5_base: dict[str, object] = {
        "slim_decode_swiglu_elf": True,
        "slim_decode_splitkv_short": True,
        "fp6_weight_unpack": "off",
        "sub4_weight_unpack": "off",
    }
    strict_tuned, strict_decs = autotune(
        p5_base, all_p5 + [("sub4_weight_unpack", ["int4", "nvfp4"])], mock_p5, allow_experimental=False
    )
    _require(strict_tuned["prmoe_grp8_decode"] is True, 'strict_tuned["prmoe_grp8_decode"] is True')
    _require(strict_tuned["slim_decode_swiglu_elf"] is True, 'strict_tuned["slim_decode_swiglu_elf"] is True')
    _require(strict_tuned["fp6_weight_unpack"] == "off", 'strict_tuned["fp6_weight_unpack"] == "off"')
    _require(strict_tuned["sub4_weight_unpack"] == "off", 'strict_tuned["sub4_weight_unpack"] == "off"')
    _require(not strict_tuned.get("mme_prefill_flash_attn", False), 'not strict_tuned.get("mme_prefill_flash_attn", False)')
    exp_gated = {d.lever for d in strict_decs if d.reason == "experimental_gated"}
    wt_locked = {d.lever for d in strict_decs if d.reason == "weight_policy_locked_off"}
    _require(len(exp_gated) == 6 and "mme_prefill_flash_attn" in exp_gated, 'len(exp_gated) == 6 and "mme_prefill_flash_attn" in exp_gated')
    _require(wt_locked == {"fp6_weight_unpack", "sub4_weight_unpack"}, 'wt_locked == {"fp6_weight_unpack", "sub4_weight_unpack"}')

    exp_tuned, _ = autotune(
        p5_base, all_p5 + [("sub4_weight_unpack", ["nvfp4"])], mock_p5, allow_experimental=True
    )
    _require(exp_tuned["mme_prefill_flash_attn"] is True, 'exp_tuned["mme_prefill_flash_attn"] is True')
    _require(exp_tuned["fp6_weight_unpack"] == "fp6_e3m2", 'exp_tuned["fp6_weight_unpack"] == "fp6_e3m2"')
    _require(exp_tuned["sub4_weight_unpack"] == "nvfp4", 'exp_tuned["sub4_weight_unpack"] == "nvfp4"')
    _require(exp_tuned["prmoe_grp8_decode"] is True, 'exp_tuned["prmoe_grp8_decode"] is True')

    # Pre-Pass-5 profile omitting slim_decode_* inherits default ON (evaluates on->off, not off->on).
    omitted_base: dict[str, object] = {}
    _, omitted_decs = autotune(omitted_base, safe_p5, mock_p5, allow_experimental=False)
    slim_dec = next(d for d in omitted_decs if d.lever == "slim_decode_swiglu_elf")
    _require(slim_dec.old_val == "on" and slim_dec.new_val == "off" and not slim_dec.accepted, 'slim_dec.old_val == "on" and slim_dec.new_val == "off" and not slim_dec.accepted')

    # Opus #32 P2-13: registry defaults for true & enum levers, bare candidate expansion, and
    # case/hyphen normalization on forbidden & locked levers (DYNAMIC-EDMA-WD-CTXT, etc.).
    _require(lever_default("warm-tpc-icache") is True, 'lever_default("warm-tpc-icache") is True')
    _require(lever_default("KV-MODE") == "int4", 'lever_default("KV-MODE") == "int4"')
    _require(lever_default("reasoning_effort") == "high", 'lever_default("reasoning_effort") == "high"')
    _require(lever_default("tpc_two_boxes") is False, 'lever_default("tpc_two_boxes") is False')
    bare_parsed = parse_candidates_arg("warm-tpc-icache,kv_mode,tpc_two_boxes,sub4_weight_unpack=off|int4", {})
    _require(bare_parsed == [
        ("warm_tpc_icache", [False]),
        ("kv_mode", ["fwht_int4", "pure3bit"]),
        ("tpc_two_boxes", [True]),
        ("sub4_weight_unpack", ["off", "int4"]),
    ], 'bare_parsed == [ ("warm_tpc_icache", [False]), ("kv_mode", ["fwht_int4", "pure3bit"]), ("tpc_...')
    poisoned_init: dict[str, object] = {
        "DYNAMIC-EDMA-WD-CTXT": True,
        "ENFORCE-4BIT-KV-POLICY": False,
        "SUB4-WEIGHT-UNPACK": "int4",
        "FP6-WEIGHT-UNPACK": "fp6_e3m2",
    }
    alias_cands = [
        ("DYNAMIC-EDMA-WD-CTXT", [True]),
        ("ENFORCE-4BIT-KV-POLICY", [False]),
        ("SUB4-WEIGHT-UNPACK", ["nvfp4"]),
        ("FP6-WEIGHT-UNPACK", ["int6"]),
    ]
    clean_tuned, alias_decs = autotune(poisoned_init, alias_cands, mock_p5, allow_experimental=False)
    _require("dynamic_edma_wd_ctxt" not in clean_tuned and "DYNAMIC-EDMA-WD-CTXT" not in clean_tuned, '"dynamic_edma_wd_ctxt" not in clean_tuned and "DYNAMIC-EDMA-WD-CTXT" not in clean_tuned')
    _require(clean_tuned["enforce_4bit_kv_policy"] is True, 'clean_tuned["enforce_4bit_kv_policy"] is True')
    _require(clean_tuned["sub4_weight_unpack"] == "off", 'clean_tuned["sub4_weight_unpack"] == "off"')
    _require(clean_tuned["fp6_weight_unpack"] == "off", 'clean_tuned["fp6_weight_unpack"] == "off"')
    alias_reasons = {d.lever: d.reason for d in alias_decs}
    _require(alias_reasons == {
        "dynamic_edma_wd_ctxt": "hw_fault_gated",
        "enforce_4bit_kv_policy": "policy_locked_true",
        "sub4_weight_unpack": "weight_policy_locked_off",
        "fp6_weight_unpack": "weight_policy_locked_off",
    }, 'alias_reasons == { "dynamic_edma_wd_ctxt": "hw_fault_gated", "enforce_4bit_kv_policy": "polic...')

    print("BANZ_AUTOTUNE_SELFTEST_PASS (24/24 checks)")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--model-json", type=Path, help="Base models/<name>.json file")
    ap.add_argument("--candidates", help="Comma list: lever or lever=opt1|opt2")
    ap.add_argument(
        "--preset",
        choices=("pass5",),
        help="Optional built-in candidate lever preset (e.g. 'pass5')",
    )
    ap.add_argument(
        "--allow-experimental",
        action="store_true",
        help="Opt in to evaluating experimental speed levers (default: gated off)",
    )
    ap.add_argument("--cmd", help="Shell command template containing {levers}")
    ap.add_argument("--out", type=Path, help="Write tuned JSON profile here")
    ap.add_argument("--pairs", type=int, default=2, help="AB pairs per candidate (2 = ABAB)")
    ap.add_argument("--min-gain-pct", type=float, default=0.5)
    ap.add_argument("--min-cos", type=float, default=0.995)
    ap.add_argument("--require-exact", action="store_true")
    ap.add_argument("--timeout", type=int, default=180)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.cmd or (not args.candidates and not args.preset):
        ap.error("--cmd and (--candidates or --preset) are required unless --self-test is set")

    initial: dict[str, object] = {}
    if args.model_json:
        spec = json.loads(args.model_json.read_text(encoding="utf-8"))
        initial = dict(spec.get("levers", {}))
    cands: list[tuple[str, list[object]]] = []
    if args.preset == "pass5":
        cands.extend(build_pass5_candidates(include_experimental=args.allow_experimental))
    if args.candidates:
        cands.extend(parse_candidates_arg(args.candidates, initial))

    tuned, decs = autotune(
        initial, cands, make_shell_runner(args.cmd, args.timeout),
        min_gain_pct=args.min_gain_pct,
        min_cos=args.min_cos,
        require_exact=args.require_exact,
        pairs=args.pairs,
        allow_experimental=args.allow_experimental,
    )
    print("| Lever | Change | Base tok/s | Cand tok/s | Gain % | Min Cos | Status |")
    print("|---|---|---:|---:|---:|---:|---|")
    for d in decs:
        st = "KEEP" if d.accepted else f"SKIP ({d.reason})"
        print(f"| `{d.lever}` | {d.old_val}->{d.new_val} | {d.base_tok_s:.2f} | {d.cand_tok_s:.2f} | {d.gain_pct:+.2f}% | {d.min_cos:.5f} | {st} |")
    if args.out:
        payload = {"levers": tuned, "decisions": [asdict(d) for d in decs]}
        args.out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote tuned profile to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

