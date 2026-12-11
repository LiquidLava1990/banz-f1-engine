#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run unified concurrency x context x prompt benchmarks for Banz F1 Engine.

Sweeps repeatable matrices across:
  - Models: Qwen4-35B-A3B, GLM-5.3-Flash (or any OpenAI / runner target)
  - Topologies: TP1 (C1-4, burst 8), 4x TP1 DP4, TP2 (C1-6, burst 12), TP4 (C1-9, burst 16), TP8 (C1-16, burst 32)
  - Context lengths: 1K, 4K, 32K, 130K, 300K, 500K (enforcing the 512K practical cap)
  - Workload classes: raw_factual, python_code, math_reasoning, agent_tool_call, agent_heavy_256k, shared_prefix_cascade, mixed_prefill_decode
  - Thinking effort modes: high, xhigh (on GLM-5.3-Flash, xhigh cleanly normalizes to template effort 'max')

Safety locks:
  - Enforces BANZ_ALLOWED_MODULES subset of {4,5,6,7} (Node A) by default; refuses modules 0..3 (Node B r1)
    unless --allow-tp8-maintenance is explicitly passed.
  - Captures pre/post hl-smi ECC counters and flags any new uncorrected error.
  - Emits JSON, Markdown, and a self-contained theme-safe HTML bar chart report (no em/en dashes).
  - Supports --compare base.json cand.json for instant A/B speedup & regression diffs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import html
import json
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

PRACTICAL_MAX_CONTEXT = 524_288  # 512K locked owner policy
NODE_A_MODULES = {4, 5, 6, 7}

_DEC_OUT_RE = re.compile(r"decode[^0-9]*([0-9]+\.[0-9]+)\s*ms/tok[^0-9]*([0-9]+\.[0-9]+)\s*tok/s", re.I)
_PRE_OUT_RE = re.compile(r"prefill[^0-9]*([0-9]+\.[0-9]+)\s*ms[^0-9]*([0-9]+\.[0-9]+)\s*tok/s", re.I)
_COS_OUT_RE = re.compile(r"logits[^0-9]*cos[=:\s]+([0-9]+\.[0-9]+)", re.I)


def _require(cond: object, msg: object = "invariant check failed") -> None:
    """Enforce a runtime invariant unconditionally (never stripped by python -O)."""
    if not cond:
        raise ValueError(str(msg))

# Lean NUMA-1 physical-core defaults (2 phys/card TP1, 3-4 phys/card TP2/TP4),
# keeping >= 20-28 physical NUMA-1 cores free for CPU tests & host apps and NEVER touching NUMA 0.
DEFAULT_NUMA1_CPUSET = {
    "tp1": "36-37,108-109",
    "dp4": "36-43,108-115",
    "tp2": "36-42,108-114",
    "tp4": "36-49,108-121",
    "tp8": "36-51,108-123",
}

PRESETS: dict[str, dict[str, Any]] = {
    "quick": {
        "concurrencies": [1, 4],
        "contexts": [1024, 4096],
        "workloads": ["raw_factual", "python_code", "math_reasoning"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 64,
    },
    "tp1": {
        "concurrencies": [1, 2, 4, 8],
        "contexts": [1024, 4096, 32768, 131072],
        "workloads": ["raw_factual", "python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 128,
    },
    "tp2": {
        "concurrencies": [1, 2, 4, 6, 8, 12],
        "contexts": [1024, 4096, 32768, 131072, 307200],
        "workloads": ["python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade", "mixed_prefill_decode"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 128,
    },
    "tp4": {
        "concurrencies": [1, 2, 4, 8, 9, 16],
        "contexts": [1024, 4096, 32768, 131072, 307200, 512000],
        "workloads": ["python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade", "mixed_prefill_decode"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 128,
    },
    "glm53": {
        "concurrencies": [1, 2, 4, 8, 9, 16],
        "contexts": [1024, 4096, 32768, 131072, 307200, 512000],
        "workloads": ["raw_factual", "python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade", "mixed_prefill_decode"],
        "efforts": ["high", "max"],
        "max_new_tokens": 128,
    },
    "c8_256k_agent": {
        "concurrencies": [8],
        "contexts": [262144],
        "workloads": ["agent_heavy_256k", "shared_prefix_cascade"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 64,
    },
    "tp8": {
        "concurrencies": [1, 4, 8, 16, 24, 32],
        "contexts": [4096, 32768, 131072, 307200, 512000],
        "workloads": ["python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade", "mixed_prefill_decode"],
        "efforts": ["high", "max"],
        "max_new_tokens": 128,
    },
    "full": {
        "concurrencies": [1, 2, 4, 6, 8, 9, 12, 16],
        "contexts": [1024, 4096, 32768, 131072, 307200, 512000],
        "workloads": ["raw_factual", "python_code", "math_reasoning", "agent_tool_call", "shared_prefix_cascade", "mixed_prefill_decode"],
        "efforts": ["high", "xhigh"],
        "max_new_tokens": 128,
    },
}

PROMPT_TEMPLATES: dict[str, str] = {
    "raw_factual": (
        "Explain step by step how paged KV-cache block tables prevent external memory "
        "fragmentation during concurrent batched decode, and compute the exact HBM bytes "
        "required for 8 sequences at 32,768 tokens with 4 KV heads, head_dim=128, 40 layers, "
        "and 4-bit quantized KV storage (ignoring scale overhead)."
    ),
    "python_code": (
        "Write a clean, well-typed Python 3.12 LRU cache class with O(1) get and put "
        "operations using a doubly linked list and dictionary, plus unit tests."
    ),
    "math_reasoning": (
        "A train leaves Station A at 9:00 AM traveling east at 72 km/h. Another train leaves "
        "Station B, 450 km east of A, at 9:45 AM traveling west at 90 km/h. At what exact time "
        "do they meet, and how far from Station A? Show concise reasoning."
    ),
    "agent_tool_call": (
        "Inspect the failing unit test log below, decide which tool call to issue first "
        "(read_file, grep_search, or run_pytest), and output a single JSON tool call with exact arguments.\n"
        "Log: AssertionError in engine/kv_pool.py:142 expected 128 free blocks, got 127 after rollback."
    ),
    "agent_heavy_256k": (
        "You are an autonomous systems engineer debugging worker lane {lane_id} across a multi-turn repository trace.\n"
        "Review the earlier file reads, grep results, compiler diagnostics, and unit-test diffs above, then emit:\n"
        "1) One exact JSON tool call (`edit_file` or `run_command`) to fix the root cause without breaking callers.\n"
        "2) One concise verification command checking zero regressions and zero memory leaks."
    ),
    "shared_prefix_cascade": (
        "Using the shared repository specification above, list the top 3 concrete bugs in module "
        "slot {lane_id} and propose minimal one-line patches with exact verification commands."
    ),
    "mixed_prefill_decode": (
        "Summarize the telemetry window for worker {lane_id} and compute the exact p99 latency delta "
        "between warm and cold cache runs."
    ),
}


@dataclass
class CellSpec:
    model: str
    topology: str
    concurrency: int
    context_tokens: int
    workload: str
    effort: str
    max_new_tokens: int
    drafter: str = "none"
    kv_mode: str = "int4"
    preserve_thinking: bool = True

    @property
    def cell_key(self) -> str:
        return (
            f"{self.model}|{self.topology}|C{self.concurrency}|"
            f"ctx{self.context_tokens}|{self.workload}|{self.effort}|{self.drafter}|{self.kv_mode}"
        )


@dataclass
class CellResult:
    cell: CellSpec
    status: str  # PASS | FAIL | PLANNED
    ttft_ms_p50: float = 0.0
    ttft_ms_p95: float = 0.0
    itl_ms_p50: float = 0.0
    itl_ms_p95: float = 0.0
    itl_ms_p99: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s_per_user: float = 0.0
    decode_tok_s_total: float = 0.0
    mean_accept_len: float = 1.0
    prefix_hit_pct: float = 0.0
    generated_tokens: int = 0
    prompt_tokens: int = 0
    wall_s: float = 0.0
    hbm_used_mib: int = 0
    cosine_vs_ref: float | None = None
    ecc_delta_uncorr: int = 0
    thinking_closed_count: int = 0
    sample_output: str = ""
    error: str = ""


@dataclass
class SuiteReport:
    schema_version: int = 1
    created_et: str = ""
    label: str = ""
    backend: str = ""
    modules: list[int] = field(default_factory=list)
    cpuset: str = ""
    levers: str = ""
    artifact_sha256: str = ""
    ecc_pre: dict[str, int] = field(default_factory=dict)
    ecc_post: dict[str, int] = field(default_factory=dict)
    results: list[CellResult] = field(default_factory=list)


def now_eastern_str() -> str:
    est = dt.timezone(dt.timedelta(hours=-5))
    return dt.datetime.now(est).strftime("%Y-%m-%d %I:%M:%S %p ET")


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (rank - lo)


def validate_modules(modules: list[int], allow_tp8_maintenance: bool) -> list[int]:
    if not modules:
        raise ValueError("At least one Gaudi module ID is required.")
    bad = [m for m in modules if m < 0 or m > 7]
    if bad:
        raise ValueError(f"Invalid Gaudi module IDs (must be 0..7): {bad}")
    node_b = [m for m in modules if m not in NODE_A_MODULES]
    if node_b and not allow_tp8_maintenance:
        raise PermissionError(
            f"Refusing to touch live Node B modules {node_b}. Allowed Node A modules are 4,5,6,7 "
            "(pass --allow-tp8-maintenance only during an approved maintenance window)."
        )
    return sorted(set(modules))


def build_prompt_for_context(workload: str, context_tokens: int, lane_id: int) -> str:
    base = PROMPT_TEMPLATES[workload].format(lane_id=lane_id)
    if context_tokens <= 128 or workload == "raw_factual":
        return base
    # Approximate ~4 chars/token filler; shared across lanes for shared_prefix_cascade.
    target_chars = max(0, (context_tokens - 64) * 4)
    if target_chars == 0:
        return base
    if workload == "shared_prefix_cascade":
        unit = "module spec line: check aligned 128-token KV block index and zero overflow. "
    elif workload == "agent_heavy_256k":
        # Shared repo history plus unique per-lane tool call tail simulating real 256K coding agent turns.
        shared_unit = (
            "[tool:read_file engine/src/step_executor.cpp] "
            "if (slot.epoch != active_epoch) { rollback_kv_blocks(slot.seq_id, slot.saved_len); } "
            "[tool:grep_search rollback_kv_blocks] engine/src/kv_pool.cpp:142 free_count += released; "
        )
        lane_unit = (
            f"[lane {lane_id} tool:run_pytest] PASS test_batch_{lane_id} (12.4 ms) "
            f"WARN slot_refcount=1 residual_block={lane_id % 64} diff_bytes=256. "
        )
        shared_chars = int(target_chars * 0.65)
        lane_chars = max(0, target_chars - shared_chars)
        s_part = (shared_unit * max(1, (shared_chars // len(shared_unit)) + 1))[:shared_chars]
        l_part = (lane_unit * max(1, (lane_chars // len(lane_unit)) + 1))[:lane_chars]
        return f"{s_part}\n{l_part}\n\n{base}"
    else:
        unit = f"lane {lane_id} telemetry row: latency ok status nominal checksum verified. "
    reps = max(1, target_chars // len(unit))
    prefix = (unit * reps)[:target_chars]
    return f"{prefix}\n\n{base}"


def normalize_effort(model_family: str, effort: str) -> str:
    """Normalizes reasoning effort to each model's live chat_template.jinja contract.

    GLM-5.3-Flash supports 'low', 'high', and 'max' (default when undefined); user 'xhigh' maps to 'max'.
    Qwen4-35B-A3B supports 'off', 'low', 'high', and 'xhigh' (default 'high').
    """
    eff = effort.strip().lower()
    if "glm" in model_family.lower():
        if eff == "xhigh":
            return "max"
        if eff not in ("low", "high", "max", "off"):
            raise ValueError(f"Unsupported GLM reasoning effort '{effort}'. Valid: low, high, max (or xhigh->max), off.")
        return eff
    if eff == "max":
        return "xhigh"
    if eff not in ("low", "high", "xhigh", "off"):
        raise ValueError(f"Unsupported reasoning effort '{effort}'. Valid: low, high, xhigh (or max->xhigh), off.")
    return eff


def format_chat_prompt(model_family: str, user_text: str, effort: str, preserve_thinking: bool = True) -> str:
    fam = model_family.lower()
    norm = normalize_effort(model_family, effort)
    if "glm" in fam:
        eff_cap = norm.capitalize()
        think_tag = "<think></think>" if norm == "off" else "<think>"
        return (
            f"[gMASK]<sop><|system|>Reasoning Effort: {eff_cap}"
            f"<|user|>\n{user_text}<|assistant|>{think_tag}"
        )
    # Default: Qwen4 exact template contract (encoding_qwen4.py)
    _ = preserve_thinking
    think_tag = "<think></think>" if norm == "off" else "<think>"
    return (
        f"<|im_start|>system\nReasoning effort is set to {norm}.<|im_end|>\n"
        f"<|im_start|>user\n{user_text}<|im_end|>\n"
        f"<|im_start|>assistant\n{think_tag}"
    )


def query_hl_smi_ecc() -> tuple[dict[str, int], dict[int, int]]:
    """Returns (module_id_str -> uncorr_vol_ecc, module_id -> mem_used_mib)."""
    try:
        out = subprocess.check_output(
            [
                "hl-smi",
                "--query-aip=module_id,memory.used,ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=10,
        )
    except (FileNotFoundError, subprocess.SubprocessError, OSError):
        return {}, {}
    ecc: dict[str, int] = {}
    mem: dict[int, int] = {}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            mid = int(parts[0])
            mem_mib = int(float(parts[1])) if parts[1].replace(".", "", 1).isdigit() else 0
            err_cnt = int(parts[2]) if parts[2].isdigit() else 0
            ecc[str(mid)] = err_cnt
            mem[mid] = mem_mib
        except ValueError:
            continue
    return ecc, mem


def file_sha256(path: str) -> str:
    p = Path(path)
    if not path or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_http_cell(cell: CellSpec, base_url: str, api_key: str, timeout_s: float) -> CellResult:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    def fire_one(lane_id: int) -> dict[str, Any]:
        prompt = build_prompt_for_context(cell.workload, cell.context_tokens, lane_id)
        payload: dict[str, Any] = {
            "model": cell.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": cell.max_new_tokens,
            "temperature": 0.0,
            "stream": True,
            "reasoning_effort": cell.effort,
            "chat_template_kwargs": {
                "enable_thinking": cell.effort != "off",
                "reasoning_effort": cell.effort,
                "preserve_thinking": cell.preserve_thinking,
                "clear_thinking": not cell.preserve_thinking,
            },
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        t0 = time.perf_counter()
        t_first: float | None = None
        t_prev: float | None = None
        itls: list[float] = []
        pieces: list[str] = []
        tok_count = 0
        closed_think = False
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw in resp:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_s = line[5:].strip()
                if data_s == "[DONE]":
                    break
                obj = json.loads(data_s)
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                txt = (delta.get("reasoning_content") or "") + (delta.get("content") or "")
                if txt:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    elif t_prev is not None:
                        itls.append((now - t_prev) * 1000.0)
                    t_prev = now
                    tok_count += 1
                    if len("".join(pieces)) < 240:
                        pieces.append(txt)
                    if "</think>" in txt or (delta.get("content") and not delta.get("reasoning_content")):
                        closed_think = True
        t_end = time.perf_counter()
        ttft_ms = ((t_first - t0) * 1000.0) if t_first is not None else (t_end - t0) * 1000.0
        gen_s = max(1e-6, (t_end - t_first) if t_first is not None else (t_end - t0))
        return {
            "ttft_ms": ttft_ms,
            "itls": itls,
            "tok_count": tok_count,
            "gen_s": gen_s,
            "closed_think": closed_think,
            "sample": "".join(pieces)[:180],
        }

    t_wall0 = time.perf_counter()
    ttfts: list[float] = []
    all_itls: list[float] = []
    tot_toks = 0
    closed = 0
    sample = ""
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=cell.concurrency) as pool:
            futs = [pool.submit(fire_one, i) for i in range(cell.concurrency)]
            for idx, fut in enumerate(futs):
                r = fut.result()
                ttfts.append(r["ttft_ms"])
                all_itls.extend(r["itls"])
                tot_toks += r["tok_count"]
                closed += 1 if r["closed_think"] else 0
                if idx == 0:
                    sample = r["sample"]
    except (urllib.error.URLError, TimeoutError, OSError, ValueError, json.JSONDecodeError) as exc:
        return CellResult(cell=cell, status="FAIL", error=str(exc))

    wall_s = max(1e-6, time.perf_counter() - t_wall0)
    if tot_toks <= 0:
        return CellResult(
            cell=cell,
            status="FAIL",
            wall_s=wall_s,
            error="HTTP server returned zero generated tokens.",
        )
    mean_ttft_s = (statistics.mean(ttfts) / 1000.0) if ttfts else 0.0
    decode_s = max(1e-6, wall_s - mean_ttft_s)
    total_tps = tot_toks / decode_s
    return CellResult(
        cell=cell,
        status="PASS",
        ttft_ms_p50=percentile(ttfts, 50),
        ttft_ms_p95=percentile(ttfts, 95),
        itl_ms_p50=percentile(all_itls, 50),
        itl_ms_p95=percentile(all_itls, 95),
        itl_ms_p99=percentile(all_itls, 99),
        prefill_tok_s=(cell.context_tokens * cell.concurrency) / max(1e-6, mean_ttft_s),
        decode_tok_s_per_user=total_tps / max(1, cell.concurrency),
        decode_tok_s_total=total_tps,
        generated_tokens=tot_toks,
        prompt_tokens=cell.context_tokens * cell.concurrency,
        wall_s=wall_s,
        thinking_closed_count=closed,
        sample_output=sample,
    )


def parse_runner_stdout(stdout: str, cell: CellSpec, wall_s: float) -> CellResult:
    """Extracts metrics from JSON line (`BANZ_BENCH_JSON {...}`) or regex fallback."""
    for line in reversed(stdout.splitlines()):
        if "BANZ_BENCH_JSON" in line:
            jtxt = line.split("BANZ_BENCH_JSON", 1)[1].strip()
            d = json.loads(jtxt)
            return CellResult(
                cell=cell,
                status="PASS" if d.get("ok", True) else "FAIL",
                ttft_ms_p50=float(d.get("ttft_ms", d.get("prefill_ms", 0.0))),
                ttft_ms_p95=float(d.get("ttft_ms_p95", d.get("prefill_ms", 0.0))),
                itl_ms_p50=float(d.get("ms_per_tok", d.get("itl_ms_p50", 0.0))),
                itl_ms_p95=float(d.get("itl_ms_p95", d.get("ms_per_tok", 0.0))),
                itl_ms_p99=float(d.get("itl_ms_p99", d.get("ms_per_tok", 0.0))),
                prefill_tok_s=float(d.get("prefill_tok_s", 0.0)),
                decode_tok_s_per_user=float(d.get("tok_s_per_user", d.get("decode_tok_s", 0.0))),
                decode_tok_s_total=float(d.get("tok_s_total", d.get("decode_tok_s", 0.0))),
                mean_accept_len=float(d.get("mean_accept_len", 1.0)),
                prefix_hit_pct=float(d.get("prefix_hit_pct", 0.0)),
                generated_tokens=int(d.get("generated_tokens", cell.max_new_tokens * cell.concurrency)),
                prompt_tokens=int(d.get("prompt_tokens", cell.context_tokens * cell.concurrency)),
                wall_s=wall_s,
                hbm_used_mib=int(d.get("hbm_used_mib", 0)),
                cosine_vs_ref=d.get("cosine_vs_ref"),
                sample_output=str(d.get("sample_output", ""))[:180],
                error=str(d.get("error", "")),
            )
    m_dec = _DEC_OUT_RE.search(stdout)
    m_pre = _PRE_OUT_RE.search(stdout)
    m_cos = _COS_OUT_RE.search(stdout)
    if not m_dec:
        return CellResult(cell=cell, status="FAIL", wall_s=wall_s, error="Could not parse decode tok/s from runner output.")
    itl = float(m_dec.group(1))
    tps = float(m_dec.group(2))
    return CellResult(
        cell=cell,
        status="PASS",
        ttft_ms_p50=float(m_pre.group(1)) if m_pre else 0.0,
        itl_ms_p50=itl,
        prefill_tok_s=float(m_pre.group(2)) if m_pre else 0.0,
        decode_tok_s_per_user=tps / max(1, cell.concurrency),
        decode_tok_s_total=tps,
        generated_tokens=cell.max_new_tokens * cell.concurrency,
        prompt_tokens=cell.context_tokens * cell.concurrency,
        wall_s=wall_s,
        cosine_vs_ref=float(m_cos.group(1)) if m_cos else None,
    )


def render_markdown(report: SuiteReport) -> str:
    lines = [
        f"# Banz F1 Benchmark Suite Report: {report.label}",
        "",
        f"- **Time:** {report.created_et}",
        f"- **Backend:** `{report.backend}` | **Modules:** `{report.modules}` | **CPUSet:** `{report.cpuset}`",
        f"- **Levers:** `{report.levers or 'model-default'}` | **Artifact SHA-256 (prefix):** `{report.artifact_sha256 or 'n/a'}`",
        "",
        "| Model | Topo | C | Context | Workload | Effort | Drafter | Status | TTFT p50 (ms) | ITL p50 (ms) | User tok/s | Total tok/s | Accept tau | Cosine | ECC + |",
        "|---|---|---:|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report.results:
        c = r.cell
        if r.status == "PLANNED":
            lines.append(
                f"| {c.model} | {c.topology} | {c.concurrency} | {c.context_tokens} | {c.workload} | "
                f"{c.effort} | {c.drafter} | PLANNED | n/a | n/a | n/a | n/a | n/a | n/a | n/a |"
            )
            continue
        cos_s = f"{r.cosine_vs_ref:.4f}" if r.cosine_vs_ref is not None else "n/a"
        lines.append(
            f"| {c.model} | {c.topology} | {c.concurrency} | {c.context_tokens} | {c.workload} | "
            f"{c.effort} | {c.drafter} | {r.status} | {r.ttft_ms_p50:.1f} | {r.itl_ms_p50:.2f} | "
            f"{r.decode_tok_s_per_user:.1f} | **{r.decode_tok_s_total:.1f}** | {r.mean_accept_len:.2f} | "
            f"{cos_s} | {r.ecc_delta_uncorr} |"
        )
    return "\n".join(lines) + "\n"


def render_html_chart(report: SuiteReport) -> str:
    rows = report.results[:18]
    max_tps = max((r.decode_tok_s_total for r in rows if r.status == "PASS"), default=1.0)
    max_tps = max(max_tps, 1.0)
    bar_html: list[str] = []
    # Put FAIL items first, then PLANNED, then PASS descending.
    def _sort_key(r: CellResult) -> tuple[int, float]:
        if r.status == "FAIL":
            return (0, 0.0)
        if r.status != "PASS":
            return (1, 0.0)
        return (2, -r.decode_tok_s_total)

    ordered = sorted(rows, key=_sort_key)
    for r in ordered:
        c = r.cell
        label = html.escape(f"{c.topology.upper()} C{c.concurrency} {c.context_tokens//1024}K {c.effort} ({c.workload.replace('_',' ')})")
        if r.status == "PASS":
            pct = min(100.0, max(2.0, (r.decode_tok_s_total / max_tps) * 100.0))
            color = "var(--success)" if c.drafter != "none" else "var(--chart-1)"
            val = html.escape(f"{r.decode_tok_s_total:.1f} tok/s ({r.decode_tok_s_per_user:.1f}/u)")
        elif r.status == "PLANNED":
            pct = 2.0
            color = "var(--muted-foreground,#888)"
            val = "PLANNED"
        else:
            pct = 4.0
            color = "var(--error)"
            val = html.escape(r.status)
        bar_html.append(
            f'<div class="row"><span class="lbl" title="{label}">{label}</span>'
            f'<div class="track"><div class="fill" style="width:{pct:.1f}%;background:{color}"></div></div>'
            f'<span class="val">{val}</span></div>'
        )
    title = html.escape(report.label or "Banz F1 Suite")
    ts = html.escape(report.created_et)
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'><style>"
        "body{margin:0;padding:8px 0;background:transparent;color:var(--foreground,#111);font:12px/1.4 system-ui,sans-serif}"
        ".hdr{display:flex;justify-content:space-between;padding-bottom:6px;margin-bottom:6px;border-bottom:1px solid var(--card-border,#ccc);font-weight:600}"
        ".muted{color:var(--muted-foreground,#666);font-weight:400}"
        ".row{display:grid;grid-template-columns:minmax(0,1.5fr) minmax(0,1.2fr) 132px;gap:8px;align-items:center;margin:4px 0}"
        ".lbl{white-space:nowrap;overflow:hidden;text-overflow:ellipsis}"
        ".track{height:13px;border-radius:4px;background:var(--card,#eee);border:1px solid var(--card-border,#ccc);overflow:hidden}"
        ".fill{height:100%;border-radius:3px}"
        ".val{text-align:right;font-family:ui-monospace,monospace;font-variant-numeric:tabular-nums}"
        "</style></head><body>"
        f"<div class='hdr'><span>{title}</span><span class='muted'>{ts}</span></div>"
        + "".join(bar_html)
        + "</body></html>\n"
    )


def compare_reports(base_path: Path, cand_path: Path) -> tuple[str, int]:
    base = json.loads(base_path.read_text(encoding="utf-8"))
    cand = json.loads(cand_path.read_text(encoding="utf-8"))

    def key_of(entry: dict[str, Any]) -> str:
        c = entry["cell"]
        return f"{c['model']}|{c['topology']}|C{c['concurrency']}|ctx{c['context_tokens']}|{c['workload']}|{c['effort']}|{c['kv_mode']}"

    bmap = {key_of(e): e for e in base.get("results", [])}
    lines = [
        f"# A/B Compare: {base.get('label','base')} vs {cand.get('label','cand')}",
        "",
        "| Cell | Base tok/s | Cand tok/s | Speedup | Base ITL ms | Cand ITL ms | Base cos | Cand cos | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    regressions = 0
    for e in cand.get("results", []):
        k = key_of(e)
        b = bmap.get(k)
        if not b:
            continue
        bt = float(b.get("decode_tok_s_total", 0.0))
        ct = float(e.get("decode_tok_s_total", 0.0))
        sp = (ct / bt) if bt > 0 else 0.0
        bi = float(b.get("itl_ms_p50", 0.0))
        ci = float(e.get("itl_ms_p50", 0.0))
        bc = b.get("cosine_vs_ref")
        cc = e.get("cosine_vs_ref")
        flag = "OK"
        if e.get("status") != "PASS" or int(e.get("ecc_delta_uncorr", 0)) > 0:
            flag = "FAIL"
            regressions += 1
        elif bt > 0 and sp < 0.95:
            flag = "REGRESS"
            regressions += 1
        elif bc is not None and cc is not None and float(cc) < float(bc) - 0.01:
            flag = "COS_DROP"
            regressions += 1
        bcs = f"{float(bc):.4f}" if bc is not None else "n/a"
        ccs = f"{float(cc):.4f}" if cc is not None else "n/a"
        lines.append(
            f"| {k} | {bt:.1f} | {ct:.1f} | **{sp:.2f}x** | {bi:.2f} | {ci:.2f} | {bcs} | {ccs} | {flag} |"
        )
    return "\n".join(lines) + "\n", regressions


def expand_matrix(args: argparse.Namespace) -> list[CellSpec]:
    preset = PRESETS[args.preset]
    concs = [int(x) for x in args.concurrencies.split(",")] if args.concurrencies else list(preset["concurrencies"])
    ctxs = [int(x) for x in args.contexts.split(",")] if args.contexts else list(preset["contexts"])
    works = [x.strip() for x in args.workloads.split(",")] if args.workloads else list(preset["workloads"])
    efforts = [x.strip() for x in args.efforts.split(",")] if args.efforts else list(preset["efforts"])
    max_new = args.max_new if args.max_new is not None else int(preset["max_new_tokens"])

    for ctx in ctxs:
        if ctx <= 0 or ctx > PRACTICAL_MAX_CONTEXT:
            raise ValueError(f"Context length {ctx} violates locked practical cap 1..{PRACTICAL_MAX_CONTEXT} (512K).")
    for w in works:
        if w not in PROMPT_TEMPLATES:
            raise ValueError(f"Unknown workload '{w}'. Valid: {sorted(PROMPT_TEMPLATES)}")
    for c in concs:
        if c <= 0 or c > 64:
            raise ValueError(f"Invalid concurrency {c}.")

    cells: list[CellSpec] = []
    seen_efforts: list[str] = []
    for eff in efforts:
        ne = normalize_effort(args.model, eff)
        if ne not in seen_efforts:
            seen_efforts.append(ne)
    for eff in seen_efforts:
        for ctx in ctxs:
            for c in concs:
                for w in works:
                    cells.append(
                        CellSpec(
                            model=args.model,
                            topology=args.topology,
                            concurrency=c,
                            context_tokens=ctx,
                            workload=w,
                            effort=eff,
                            max_new_tokens=max_new,
                            drafter=args.drafter,
                            kv_mode=args.kv_mode,
                            preserve_thinking=not args.clear_thinking,
                        )
                    )
    return cells


def run_self_test(tmp_dir: str) -> int:
    root = Path(tmp_dir)
    root.mkdir(parents=True, exist_ok=True)
    # 1. Node B safety guard must refuse modules 0..3 by default.
    blocked_node_b = False
    try:
        validate_modules([0, 1, 2, 3], allow_tp8_maintenance=False)
    except PermissionError:
        blocked_node_b = True
    _require(blocked_node_b, "validate_modules failed to block Node B!")
    _require(validate_modules([4, 5, 6, 7], allow_tp8_maintenance=False) == [4, 5, 6, 7], "Node A modules mismatch")
    _require(validate_modules([0, 4], allow_tp8_maintenance=True) == [0, 4], "TP8 maintenance override mismatch")

    # 2. Chat template & effort normalization check (Qwen4 high/xhigh vs GLM high/max with xhigh->max).
    q_high = format_chat_prompt("qwen4-35b-a3b", "hi", "high")
    _require("Reasoning effort is set to high." in q_high and q_high.endswith("<think>"), "qwen4 high template")
    q_max = format_chat_prompt("qwen4-35b-a3b", "hi", "max")
    _require("Reasoning effort is set to xhigh." in q_max, "qwen4 max->xhigh template")
    q_off = format_chat_prompt("qwen4-35b-a3b", "hi", "off")
    _require(q_off.endswith("<think></think>"), "qwen4 off template")
    g_high = format_chat_prompt("glm-5.3-flash", "hi", "high")
    _require("Reasoning Effort: High" in g_high and g_high.endswith("<think>"), "glm high template")
    g_xhigh = format_chat_prompt("glm-5.3-flash", "hi", "xhigh")
    _require("Reasoning Effort: Max" in g_xhigh and g_xhigh.endswith("<think>"), "glm xhigh->max template")

    # 2b. Fast c8_256k_agent stress preset check (both Qwen4 and GLM effort normalization).
    ns_stress_g = argparse.Namespace(
        preset="c8_256k_agent", model="glm-5.3-flash", topology="tp4", concurrencies="",
        contexts="", workloads="", efforts="", max_new=None, drafter="dspine2",
        kv_mode="fwht_int4", clear_thinking=False,
    )
    sc_g = expand_matrix(ns_stress_g)
    _require(len(sc_g) == 4 and {c.effort for c in sc_g} == {"high", "max"}, "c8_256k_agent efforts")
    _require(all(c.concurrency == 8 and c.context_tokens == 262144 and c.max_new_tokens == 64 for c in sc_g), "c8_256k_agent cells")
    heavy_p = build_prompt_for_context("agent_heavy_256k", 2048, 3)
    _require("[tool:read_file" in heavy_p and "[lane 3 tool:run_pytest]" in heavy_p, "heavy agent prompt")

    # 3. 512K context cap check.
    ns_bad = argparse.Namespace(
        preset="quick", model="qwen4", topology="tp1", concurrencies="1",
        contexts="1048576", workloads="raw_factual", efforts="high",
        max_new=16, drafter="none", kv_mode="int4", clear_thinking=False,
    )
    rejected_over_cap = False
    try:
        expand_matrix(ns_bad)
    except ValueError:
        rejected_over_cap = True
    _require(rejected_over_cap, "expand_matrix allowed >512K context!")

    # 4. Plan-only matrix + JSON/MD/HTML rendering check (status=PLANNED, zero fabricated numbers).
    ns = argparse.Namespace(
        preset="quick", model="qwen4-35b-a3b", topology="tp1", concurrencies="1,4",
        contexts="1024,4096", workloads="python_code,math_reasoning", efforts="high,xhigh",
        max_new=64, drafter="none", kv_mode="int4", clear_thinking=False,
    )
    cells = expand_matrix(ns)
    _require(len(cells) == 16, "quick matrix size")
    plan_rep = SuiteReport(
        created_et=now_eastern_str(),
        label="selftest-plan",
        backend="plan_only",
        modules=[4],
        cpuset=DEFAULT_NUMA1_CPUSET["tp1"],
        results=[CellResult(cell=c, status="PLANNED", mean_accept_len=0.0) for c in cells],
    )
    _require(all(r.status == "PLANNED" and r.decode_tok_s_total == 0.0 and r.cosine_vs_ref is None for r in plan_rep.results), "planned zero fabricated")
    (root / "plan.json").write_text(json.dumps(asdict(plan_rep), indent=2), encoding="utf-8")
    md = render_markdown(plan_rep)
    ht = render_html_chart(plan_rep)
    _require("PLANNED" in md and "PASS" not in md, "planned markdown")
    _require("\u2014" not in md and "\u2013" not in md, "no dashes in md")
    _require("\u2014" not in ht and "\u2013" not in ht, "no dashes in html")
    (root / "plan.md").write_text(md, encoding="utf-8")
    (root / "plan.html").write_text(ht, encoding="utf-8")

    # 5. Runner stdout parser check (JSON line & regex) + A/B compare on parsed fixtures.
    c0 = CellSpec("qwen4", "tp1", 4, 4096, "python_code", "xhigh", 128, "dflash2", "int4")
    p_json = parse_runner_stdout(
        'log\nBANZ_BENCH_JSON {"ok":true,"prefill_ms":25.0,"ms_per_tok":4.9,"tok_s_total":203.3,"tok_s_per_user":50.8,"mean_accept_len":4.24,"cosine_vs_ref":0.9942}\n',
        c0,
        1.2,
    )
    _require(p_json.status == "PASS" and abs(p_json.decode_tok_s_total - 203.3) < 0.01, "json stdout parse")
    p_rx = parse_runner_stdout("prefill: 252.90 ms (367.73 tok/s)\ndecode: 12.10 ms/tok (82.64 tok/s)\nlogits cos=0.9940\n", c0, 0.5)
    _require(p_rx.status == "PASS" and abs(p_rx.decode_tok_s_total - 82.64) < 0.01, "regex stdout parse")
    base_rep = SuiteReport(created_et=now_eastern_str(), label="parse-base", backend="runner", modules=[4], results=[p_rx])
    cand_rep = SuiteReport(created_et=now_eastern_str(), label="parse-cand", backend="runner", modules=[4], results=[p_json])
    (root / "base.json").write_text(json.dumps(asdict(base_rep), indent=2), encoding="utf-8")
    (root / "cand.json").write_text(json.dumps(asdict(cand_rep), indent=2), encoding="utf-8")
    diff_md, regs = compare_reports(root / "base.json", root / "cand.json")
    _require(regs == 0 and "x**" in diff_md, "compare reports")
    (root / "compare.md").write_text(diff_md, encoding="utf-8")

    # 6. Live HTTP backend MUST fail closed when server is unreachable.
    fail_res = run_http_cell(cells[0], "http://127.0.0.1:1", "", 1.0)
    _require(fail_res.status == "FAIL" and bool(fail_res.error), "http fail closed")

    print(f"BANZ_BENCH_SUITE_SELFTEST_PASS cells=16 dir={root}")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Banz F1 Unified Benchmark Matrix Suite")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="quick")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--topology", choices=sorted(DEFAULT_NUMA1_CPUSET), default="tp1")
    ap.add_argument("--modules", default="4", help="Comma-separated Gaudi module IDs (default 4; Node A is 4,5,6,7)")
    ap.add_argument("--allow-tp8-maintenance", action="store_true", help="Explicitly unlock modules 0..3 (Node B)")
    ap.add_argument("--cpuset", default="", help="Override NUMA-1 cpuset (default lean per-topology pin)")
    ap.add_argument("--backend", choices=["http", "runner"], default="http")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", ""))
    ap.add_argument("--runner-cmd", default="", help="Command template supporting {concurrency} {context} {effort} {max_new} {workload} {modules}")
    ap.add_argument("--artifact-path", default="", help="Optional binary/ELF path hashed into the receipt")
    ap.add_argument("--concurrencies", default="")
    ap.add_argument("--contexts", default="")
    ap.add_argument("--workloads", default="")
    ap.add_argument("--efforts", default="")
    ap.add_argument("--max-new", type=int, default=None)
    ap.add_argument("--drafter", default="none", choices=["none", "mtp", "dflash2", "dspine2", "dfly2", "prompt_lookup"])
    ap.add_argument("--kv-mode", default="int4", choices=["int4", "fwht_int4", "pure3bit"])
    ap.add_argument("--levers", default="", help="Comma-separated speed lever overrides (e.g. fused_hc=on,mme_rmw=on)")
    ap.add_argument("--clear-thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_JSON", "CAND_JSON"))
    ap.add_argument(
        "--plan-only",
        "--dry-run",
        "--list-plan",
        dest="plan_only",
        action="store_true",
        help="Print planned benchmark matrix cells (status=PLANNED, zero fake metrics) and exit.",
    )
    ap.add_argument("--self-test", nargs="?", const="__auto__", default=None)
    args = ap.parse_args(argv)

    if args.self_test is not None:
        tdir = args.self_test
        if tdir == "__auto__":
            tdir = os.path.join(tempfile.gettempdir(), "banz_bench_selftest")
        return run_self_test(tdir)

    if args.compare:
        diff_md, regs = compare_reports(Path(args.compare[0]), Path(args.compare[1]))
        print(diff_md)
        return 1 if regs > 0 else 0

    modules = validate_modules([int(x) for x in args.modules.split(",") if x.strip()], args.allow_tp8_maintenance)
    cpuset = args.cpuset or DEFAULT_NUMA1_CPUSET[args.topology]
    cells = expand_matrix(args)

    if args.plan_only:
        planned = [CellResult(cell=c, status="PLANNED", mean_accept_len=0.0) for c in cells]
        for i, c in enumerate(cells, 1):
            print(f"[PLANNED] {i:3d}. {c.cell_key} max_new={c.max_new_tokens}")
        print(f"TOTAL_CELLS={len(cells)} status=PLANNED modules={modules} cpuset={cpuset}")
        if args.out_dir:
            report = SuiteReport(
                created_et=now_eastern_str(),
                label=args.label or f"{args.model}-{args.topology}-{args.drafter}-plan",
                backend="plan_only",
                modules=modules,
                cpuset=cpuset,
                levers=args.levers,
                artifact_sha256=file_sha256(args.artifact_path),
                results=planned,
            )
            od = Path(args.out_dir)
            od.mkdir(parents=True, exist_ok=True)
            (od / "results.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
            (od / "summary.md").write_text(render_markdown(report), encoding="utf-8")
            (od / "report.html").write_text(render_html_chart(report), encoding="utf-8")
            print(f"PLAN_SAVED dir={od}")
        return 0

    ecc_pre, _ = query_hl_smi_ecc()
    results: list[CellResult] = []
    for c in cells:
        if args.backend == "http":
            res = run_http_cell(c, args.url, args.api_key, args.timeout)
        else:
            if not args.runner_cmd:
                raise ValueError("--runner-cmd is required when --backend=runner")
            cmd = args.runner_cmd.format(
                concurrency=c.concurrency,
                context=c.context_tokens,
                effort=c.effort,
                max_new=c.max_new_tokens,
                workload=c.workload,
                modules=",".join(str(m) for m in modules),
                drafter=c.drafter,
                kv_mode=c.kv_mode,
                levers=args.levers,
            )
            env = dict(os.environ)
            env["BANZ_ALLOWED_MODULES"] = ",".join(str(m) for m in modules)
            cmd_argv = shlex.split(cmd)
            t0 = time.perf_counter()
            proc = subprocess.run(cmd_argv, shell=False, env=env, capture_output=True, text=True, timeout=args.timeout)
            wall_s = time.perf_counter() - t0
            if proc.returncode != 0:
                res = CellResult(cell=c, status="FAIL", wall_s=wall_s, error=(proc.stderr or proc.stdout)[-400:])
            else:
                res = parse_runner_stdout(proc.stdout, c, wall_s)
        ecc_now, mem_now = query_hl_smi_ecc()
        if ecc_pre and ecc_now:
            res.ecc_delta_uncorr = sum(max(0, ecc_now.get(str(m), 0) - ecc_pre.get(str(m), 0)) for m in modules)
        if mem_now and res.hbm_used_mib == 0:
            res.hbm_used_mib = max((mem_now.get(m, 0) for m in modules), default=0)
        results.append(res)
        print(
            f"[{res.status}] {c.cell_key} -> {res.decode_tok_s_total:.1f} tok/s "
            f"({res.decode_tok_s_per_user:.1f}/u, itl={res.itl_ms_p50:.2f} ms, tau={res.mean_accept_len:.2f})",
            flush=True,
        )

    ecc_post, _ = query_hl_smi_ecc()
    report = SuiteReport(
        created_et=now_eastern_str(),
        label=args.label or f"{args.model}-{args.topology}-{args.drafter}",
        backend=args.backend,
        modules=modules,
        cpuset=cpuset,
        levers=args.levers,
        artifact_sha256=file_sha256(args.artifact_path),
        ecc_pre=ecc_pre,
        ecc_post=ecc_post,
        results=results,
    )
    md = render_markdown(report)
    if args.out_dir:
        od = Path(args.out_dir)
        od.mkdir(parents=True, exist_ok=True)
        (od / "results.json").write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        (od / "summary.md").write_text(md, encoding="utf-8")
        (od / "report.html").write_text(render_html_chart(report), encoding="utf-8")
        print(f"REPORT_SAVED dir={od}")
    else:
        print(md)
    any_fail = any(r.status != "PASS" or r.ecc_delta_uncorr > 0 for r in results)
    return 1 if any_fail else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

