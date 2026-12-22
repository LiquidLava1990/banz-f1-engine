#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic, zero-LLM-token silicon auto-tuner for banz-f1 runners and servers.

Runs a SCAL hbm_shared binary/linear search followed by coordinate descent over
runtime toggles. Evaluates candidates via either a --serve-stdio JSONL subprocess
or an OpenAI-compatible HTTP endpoint + /metrics, enforcing strict parity and
zero-fallback/eviction/OOM gates.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

DEFAULT_TMP_DIR = "/mnt/data2/Deletable Test/banz_autotune"
DEFAULT_SCAL_MIB = (128, 192, 224, 256, 320, 384, 448)
CARD6_NAME_GLOB = "ai-trading-*-hpu"
CARD6_ACCEL_DEVICE = "/dev/accel/accel1"

FALLBACK_METRICS: frozenset[str] = frozenset({
    "fallback_count",
    "fallback_count_total",
    "banz_fallback_count",
    "banz_fallback_count_total",
    "banz_raw_ccb_fallbacks_total",
    "scal_fallback_total",
    "scal_fallbacks_total",
})

SCAL_EVICTION_METRICS: frozenset[str] = frozenset({
    "scal_evictions",
    "scal_evictions_total",
    "banz_scal_evictions",
    "banz_scal_evictions_total",
    "scal_pool_evictions_total",
    "scal_hbm_evictions_total",
})

OOM_METRICS: frozenset[str] = frozenset({
    "oom_count",
    "oom_total",
    "banz_oom_total",
})

RE_FALLBACK = re.compile(r"\bfallback_count\s*=\s*(\d+)")
RE_EVICTIONS = re.compile(r"\bscal_evictions\s*=\s*(\d+)")
RE_PROM_LINE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)"
)
SCAL_FAIL_MARKERS = (
    "scal_init",
    "scal init",
    "failed to initialize scal",
    "scal_cfg_override",
    "control_cores_memory_pools",
    "hbm_shared",
)
OOM_MARKERS = (
    "out of memory",
    "oom",
    "synoutofdevicememory",
    "hl_alloc failed",
    "cannot allocate",
    "enomem",
)


@dataclass(frozen=True)
class ToggleSpec:
    """One tunable runtime axis."""

    name: str
    env_var: str
    values: tuple[str, ...]
    min_batch: int = 1
    req_field: str | None = None
    note: str = ""


DEFAULT_TOGGLES: tuple[ToggleSpec, ...] = (
    ToggleSpec("BANZ_LEVER_CHAINED_STEP_ECB", "BANZ_LEVER_CHAINED_STEP_ECB", ("0", "1")),
    ToggleSpec("BANZ_DSV41_CHAIN", "BANZ_DSV41_CHAIN", ("0", "1")),
    ToggleSpec("BANZ_ASYNC_CHAIN", "BANZ_ASYNC_CHAIN", ("0", "1")),
    ToggleSpec("BANZ_CHAIN_CACHE_CAP", "BANZ_CHAIN_CACHE_CAP", ("0", "256", "512")),
    ToggleSpec("BANZ_CHAIN_DELTA_COMPACTION", "BANZ_CHAIN_DELTA_COMPACTION", ("1", "0")),
    ToggleSpec("BANZ_CHAIN_SINGLE_OP", "BANZ_CHAIN_SINGLE_OP", ("1", "0")),
    ToggleSpec("BANZ_CHAIN_TURBO", "BANZ_CHAIN_TURBO", ("1", "0")),
    ToggleSpec("BANZ_CHAIN_MME_B2B", "BANZ_CHAIN_MME_B2B", ("1", "0")),
    ToggleSpec("BANZ_CHAIN_BATCH_CCB", "BANZ_CHAIN_BATCH_CCB", ("1", "0")),
    ToggleSpec("BANZ_DSV41_CHAIN_SLAB_MIB", "BANZ_DSV41_CHAIN_SLAB_MIB", ("200", "192", "176", "128")),
    ToggleSpec("BANZ_DSV41_BUCKETS", "BANZ_DSV41_BUCKETS", ("1,8,32,128,2048", "1,8,32,2048", "1,8,32,1024,4096", "1,8,32,512", "1,8,32")),
    ToggleSpec("BANZ_DSV41_ENGRAM_THREADS", "BANZ_DSV41_ENGRAM_THREADS", ("16", "8", "4", "2", "1")),
    ToggleSpec("BANZ_DSV41_CACHE_DENSE_BF16", "BANZ_DSV41_CACHE_DENSE_BF16", ("0", "1")),
    ToggleSpec("BANZ_DSV41_BATCH_STEP", "BANZ_DSV41_BATCH_STEP", ("1", "0")),
    ToggleSpec("BANZ_DSV41_PREFILL_DENSE_MOE", "BANZ_DSV41_PREFILL_DENSE_MOE", ("0", "1")),
    ToggleSpec("BANZ_DSV41_PREFILL_DENSE_MIN_ROWS", "BANZ_DSV41_PREFILL_DENSE_MIN_ROWS", ("256", "64", "128", "32")),
    ToggleSpec("BANZ_GROUP_EQUAL_WAITS", "BANZ_GROUP_EQUAL_WAITS", ("1", "0")),
    ToggleSpec("BANZ_INLINE_FIRST_BOX", "BANZ_INLINE_FIRST_BOX", ("1", "0")),
    ToggleSpec("BANZ_DSV41_ROCE_FP32", "BANZ_DSV41_ROCE_FP32", ("0", "1")),
    ToggleSpec("BANZ_DSV41_ROCE_BF16", "BANZ_DSV41_ROCE_BF16", ("1", "0")),
    ToggleSpec("BANZ_DSV41_ACTIVE_IDX_SLOTS", "BANZ_DSV41_ACTIVE_IDX_SLOTS", ("1", "0")),
    ToggleSpec("BANZ_DSV41_SKIP_SLOT_ZERO", "BANZ_DSV41_SKIP_SLOT_ZERO", ("1", "0")),
    ToggleSpec("BANZ_DSV41_MERGE_ROUTED_RUNS", "BANZ_DSV41_MERGE_ROUTED_RUNS", ("1", "0")),
    ToggleSpec("BANZ_DSV41_COMPACT_MOE_MME", "BANZ_DSV41_COMPACT_MOE_MME", ("1", "0")),
    ToggleSpec("BANZ_DSV41_COMPACT_MOE_ARENA", "BANZ_DSV41_COMPACT_MOE_ARENA", ("1", "0")),
    ToggleSpec("BANZ_DSV41_COMPACT_MOE_M", "BANZ_DSV41_COMPACT_MOE_M", ("128", "256", "64", "32", "16")),
    ToggleSpec("BANZ_DSV41_BATCH_OVF", "BANZ_DSV41_BATCH_OVF", ("1", "0")),
    ToggleSpec("BANZ_DSV41_MTP_MAX_SLOTS", "BANZ_DSV41_MTP_MAX_SLOTS", ("8", "4", "1")),
    ToggleSpec("BANZ_DSV41_MME_ATTN", "BANZ_DSV41_MME_ATTN", ("1", "0")),
    ToggleSpec("BANZ_DSV41_MME_ATTN_MAX_CH", "BANZ_DSV41_MME_ATTN_MAX_CH", ("8192", "4096", "1536", "512", "256")),
    ToggleSpec("BANZ_DSV41_SHARED_MME_ATTN", "BANZ_DSV41_SHARED_MME_ATTN", ("1", "0")),
    ToggleSpec("BANZ_DSV41_SWZ_WEIGHTS", "BANZ_DSV41_SWZ_WEIGHTS", ("1", "0")),
    ToggleSpec("BANZ_DSV41_SHARED_ENGRAM", "BANZ_DSV41_SHARED_ENGRAM", ("1", "0")),
    ToggleSpec("BANZ_DSV41_ROCE_MIN_BYTES", "BANZ_DSV41_ROCE_MIN_BYTES", ("65536", "0")),
    ToggleSpec("BANZ_DSV41_FP32_RS_AG", "BANZ_DSV41_FP32_RS_AG", ("1", "0")),
    ToggleSpec("BANZ_DSV41_ASYNC_FFN_AR", "BANZ_DSV41_ASYNC_FFN_AR", ("1", "0")),
    ToggleSpec("BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES", "BANZ_DSV41_ASYNC_FFN_AR_MIN_BYTES", ("262144", "0")),
    ToggleSpec("BANZ_DSV41_ROCE_SINGLE_LINK_BYTES", "BANZ_DSV41_ROCE_SINGLE_LINK_BYTES", ("262144", "0")),
    ToggleSpec("BANZ_DSV41_WB_AR", "BANZ_DSV41_WB_AR", ("1", "0")),
    ToggleSpec("BANZ_CHAIN_HOST_SPILL", "BANZ_CHAIN_HOST_SPILL", ("1", "0")),
    ToggleSpec("BANZ_DSV41_PREFIX_REUSE", "BANZ_DSV41_PREFIX_REUSE", ("1", "0")),
    ToggleSpec("BANZ_TILE_OVERLAP", "BANZ_TILE_OVERLAP", ("0", "1")),
    ToggleSpec("BANZ_DSV41_K3_MOE", "BANZ_DSV41_K3_MOE", ("0", "1")),
    ToggleSpec("BANZ_DSV41_SPLIT_MOE_ROWS", "BANZ_DSV41_SPLIT_MOE_ROWS", ("0", "1")),
    ToggleSpec(
        "BANZ_DSV41_DUAL_STEP",
        "BANZ_DSV41_DUAL_STEP",
        ("0", "1"),
        min_batch=2,
        note="B>=2 only",
    ),
    ToggleSpec("BANZ_DSV41_ZOS", "BANZ_DSV41_ZOS", ("auto", "0", "1")),
    ToggleSpec(
        "prefill_budget",
        "BANZ_DSV41_PREFILL_BUDGET",
        ("512", "1024", "2048", "4096"),
        req_field="prefill_budget_tokens",
    ),
    ToggleSpec("nextn", "BANZ_DSV41_NEXTN", ("0", "3", "5")),
    ToggleSpec("kernel_mode", "BANZ_DSV41_KERNEL_MODE", ("unpack_sram", "rgemv", "hybrid")),
)


@dataclass(frozen=True)
class Candidate:
    """A single evaluated configuration."""

    scal_mib: int | None
    toggles: dict[str, str]
    scal_patch_path: str | None = None

    def key(self) -> tuple[int | None, tuple[tuple[str, str], ...]]:
        return (self.scal_mib, tuple(sorted(self.toggles.items())))

    def label(self) -> str:
        parts = []
        if self.scal_mib is not None:
            parts.append(f"scal={self.scal_mib}")
        for k in sorted(self.toggles):
            parts.append(f"{k}={self.toggles[k]}")
        return " ".join(parts) if parts else "default"


@dataclass
class TrialResult:
    """Outcome of running one Candidate against a backend."""

    phase: str
    candidate: Candidate
    passed: bool
    latency_ms: float
    tok_s: float
    output_tokens: int
    tokens: list[int] = field(default_factory=list)
    fallback_count: int = 0
    scal_evictions: int | None = None
    oom_detected: bool = False
    scal_init_failed: bool = False
    exit_code: int = 0
    http_status: int | None = None
    failures: list[str] = field(default_factory=list)
    error_detail: str = ""


@dataclass
class HostGuardSnapshot:
    """Snapshot of protected host state before or after tuning."""

    card6_started_at: str | None
    ecc_counts: dict[str, str]
    errors: list[str] = field(default_factory=list)


@dataclass
class TuneConfig:
    """Resolved CLI configuration for the auto-tuner."""

    backend: str
    runner_cmd: list[str]
    url: str
    metrics_url: str
    restart_cmd: list[str]
    http_endpoint: str
    model: str
    prompt_ids: list[int]
    prompt_text: str
    prompt_jsonl: str | None
    golden_tokens: list[int] | None
    max_tokens: int
    batch_size: int
    modules: str
    tmp_dir: Path
    scal_values: list[int]
    scal_mode: str
    skip_scal: bool
    toggles: list[ToggleSpec]
    rounds: int
    warmup_runs: int
    bench_runs: int
    startup_timeout_s: float
    request_timeout_s: float
    dry_run: bool
    check_host_guards: bool
    out_env: Path | None
    out_json: Path | None
    out_md: Path | None
    card6_container: str = ""


def parse_int_list(raw: str, name: str) -> list[int]:
    """Parse a comma-separated list of integers."""
    if not raw.strip():
        return []
    out: list[int] = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        try:
            out.append(int(tok))
        except ValueError as exc:
            raise ValueError(f"invalid integer '{tok}' in {name}") from exc
    return out


def parse_modules(raw: str) -> list[str]:
    """Split a module list on commas or whitespace."""
    return [p.strip() for p in re.split(r"[,\s]+", raw.strip()) if p.strip()]


def assert_no_module_6(modules_arg: str, env: dict[str, str]) -> None:
    """Refuse module 6 in CLI arg or environment variables (exit 2)."""
    sources = [
        ("--modules", modules_arg),
        ("BANZ_ALLOWED_MODULES", env.get("BANZ_ALLOWED_MODULES", "")),
        ("HABANA_VISIBLE_MODULES", env.get("HABANA_VISIBLE_MODULES", "")),
    ]
    for label, val in sources:
        if "6" in parse_modules(val):
            print(
                f"REFUSED: module 6 is forbidden ({label}={val!r}). "
                "Remove module 6 before running the auto-tuner.",
                file=sys.stderr,
            )
            sys.exit(2)


def resolve_toggles(
    overrides: list[str], only: str | None
) -> list[ToggleSpec]:
    """Build the ordered toggle list applying --toggle overrides and --only-toggles."""
    by_name = {spec.name: spec for spec in DEFAULT_TOGGLES}
    order = [spec.name for spec in DEFAULT_TOGGLES]
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"--toggle expects NAME=v1,v2,..., got {item!r}")
        name, vals_raw = item.split("=", 1)
        name = name.strip()
        vals = tuple(v.strip() for v in vals_raw.split(",") if v.strip())
        if not vals:
            raise ValueError(f"--toggle {name!r} has no values")
        if name in by_name:
            old = by_name[name]
            by_name[name] = ToggleSpec(
                old.name, old.env_var, vals, old.min_batch, old.req_field, old.note
            )
        else:
            by_name[name] = ToggleSpec(name, name, vals)
            order.append(name)
    if only is not None:
        wanted = [n.strip() for n in only.split(",") if n.strip()]
        unknown = [n for n in wanted if n not in by_name]
        if unknown:
            raise ValueError(f"unknown toggle(s) in --only-toggles: {unknown}")
        order = wanted
    return [by_name[n] for n in order]


def write_scal_patch(tmp_dir: Path, mib: int) -> Path:
    """Write a temporary SCAL JSON patch setting hbm_shared to mib."""
    tmp_dir.mkdir(parents=True, exist_ok=True)
    patch = [
        {
            "op": "test",
            "path": "/gaudi2/memory/control_cores_memory_pools/2/name",
            "value": "hbm_shared",
        },
        {
            "op": "replace",
            "path": "/gaudi2/memory/control_cores_memory_pools/2/size",
            "value": mib,
        },
    ]
    path = tmp_dir / f"scal_hbm_shared_{mib}.json"
    path.write_text(json.dumps(patch, indent=1) + "\n", encoding="utf-8")
    return path


def is_scal_init_failure(text: str, ready: bool, exit_code: int) -> bool:
    """Return True when logs indicate SCAL initialization rejected the config."""
    if ready and exit_code == 0:
        return False
    low = text.lower()
    return any(marker in low for marker in SCAL_FAIL_MARKERS)


def has_oom_signal(text: str) -> bool:
    """Return True when logs contain an out-of-memory indicator."""
    low = text.lower()
    return any(marker in low for marker in OOM_MARKERS)


def parse_stderr_stats(stderr_text: str) -> tuple[int, int | None]:
    """Extract max fallback_count and optional scal_evictions from runner stderr."""
    fallbacks = [int(m.group(1)) for m in RE_FALLBACK.finditer(stderr_text)]
    evictions = [int(m.group(1)) for m in RE_EVICTIONS.finditer(stderr_text)]
    fb = max(fallbacks) if fallbacks else 0
    ev = max(evictions) if evictions else None
    return fb, ev


def parse_prom_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus exposition format into summed counter/gauge values."""
    totals: dict[str, float] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = RE_PROM_LINE.match(stripped)
        if not m:
            continue
        name = m.group(1)
        try:
            val = float(m.group(2))
        except ValueError:
            continue
        totals[name] = totals.get(name, 0.0) + val
    return totals


def sum_metric_group(
    metrics: dict[str, float], names: frozenset[str]
) -> float | None:
    """Sum present metrics from a group, or return None if none were found."""
    found = [metrics[n] for n in names if n in metrics]
    return sum(found) if found else None


def build_candidate_env(
    cfg: TuneConfig, cand: Candidate, base_env: dict[str, str]
) -> dict[str, str]:
    """Construct the subprocess environment for a candidate."""
    env = dict(base_env)
    if cfg.modules:
        env["BANZ_ALLOWED_MODULES"] = cfg.modules
        env["HABANA_VISIBLE_MODULES"] = cfg.modules
    if cand.scal_patch_path:
        env["SCAL_CFG_OVERRIDE_PATH"] = cand.scal_patch_path
        env["BANZ_DSV41_SCAL_CFG"] = cand.scal_patch_path
    spec_map = {s.name: s for s in cfg.toggles}
    for name, val in cand.toggles.items():
        env_var = spec_map[name].env_var if name in spec_map else name
        env[env_var] = val
    return env


class _StderrCollector:
    """Background reader that drains subprocess stderr without deadlocking."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream
        self._lines: list[str] = []
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            for line in self._stream:
                with self._lock:
                    self._lines.append(line)
        except OSError:
            pass

    def text(self, timeout_s: float = 2.0) -> str:
        self._thread.join(timeout=timeout_s)
        with self._lock:
            return "".join(self._lines)


def _readline_timeout(stream: Any, timeout_s: float) -> str | None:
    """Read a single line from stream with a timeout (returns None on timeout)."""
    result: list[str | None] = [None]

    def _read() -> None:
        try:
            result[0] = stream.readline()
        except OSError:
            result[0] = ""

    th = threading.Thread(target=_read, daemon=True)
    th.start()
    th.join(timeout=max(0.01, timeout_s))
    return result[0] if not th.is_alive() else None


def read_stdio_until_ready(
    proc: subprocess.Popen[str], timeout_s: float
) -> tuple[bool, str]:
    """Wait for the runner's JSONL ready event."""
    deadline = time.monotonic() + timeout_s
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return False, f"startup timeout after {timeout_s:.1f}s"
        line = _readline_timeout(proc.stdout, rem)
        if line is None:
            return False, f"startup timeout after {timeout_s:.1f}s"
        if line == "":
            return False, "runner exited before ready"
        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            continue
        if frame.get("event") == "ready":
            return True, ""
        if frame.get("event") == "error" or "error" in frame:
            return False, str(frame.get("error", frame))


def build_stdio_request(
    cfg: TuneConfig, cand: Candidate, req_id: int
) -> dict[str, Any]:
    """Build one --serve-stdio generate JSONL payload."""
    if cfg.prompt_jsonl:
        raw = Path(cfg.prompt_jsonl).read_text(encoding="utf-8").splitlines()
        first = next((ln for ln in raw if ln.strip()), "")
        payload = json.loads(first)
        payload["id"] = req_id
        payload.setdefault("temperature", 0.0)
        return payload
    payload: dict[str, Any] = {
        "cmd": "generate",
        "id": req_id,
        "prompt_ids": list(cfg.prompt_ids),
        "max_tokens": cfg.max_tokens,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
    }
    if "prefill_budget" in cand.toggles:
        payload["prefill_budget_tokens"] = int(cand.toggles["prefill_budget"])
    return payload


def read_stdio_response(
    proc: subprocess.Popen[str], timeout_s: float
) -> tuple[list[int], str]:
    """Read token frames until a terminal frame or error."""
    tokens: list[int] = []
    deadline = time.monotonic() + timeout_s
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            return tokens, f"request timeout after {timeout_s:.1f}s"
        line = _readline_timeout(proc.stdout, rem)
        if line is None:
            return tokens, f"request timeout after {timeout_s:.1f}s"
        if line == "":
            return tokens, "runner closed stdout mid-request"
        try:
            frame = json.loads(line)
        except json.JSONDecodeError:
            continue
        if frame.get("event") == "error" or "error" in frame:
            return tokens, str(frame.get("error", frame))
        if frame.get("event") == "progress":
            continue
        tok = frame.get("tok", frame.get("token_id"))
        if isinstance(tok, int) and not isinstance(tok, bool):
            tokens.append(tok)
        if frame.get("done") is True or frame.get("event") == "done":
            return tokens, ""


def _stop_process(proc: subprocess.Popen[str]) -> int:
    """Send shutdown command if possible, wait briefly, then kill."""
    if proc.stdin and not proc.stdin.closed:
        try:
            if proc.poll() is None:
                proc.stdin.write('{"cmd":"shutdown"}\n')
                proc.stdin.flush()
        except OSError:
            pass
        finally:
            try:
                proc.stdin.close()
            except OSError:
                pass
    try:
        return proc.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        proc.terminate()
        try:
            return proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            return proc.wait(timeout=3.0)


def _run_stdio_loop(
    cfg: TuneConfig, cand: Candidate, proc: subprocess.Popen[str]
) -> tuple[list[int], float, str]:
    """Execute warmup and timed bench requests on a ready stdio runner."""
    last_tokens: list[int] = []
    latencies: list[float] = []
    total = cfg.warmup_runs + cfg.bench_runs
    for idx in range(1, total + 1):
        req = build_stdio_request(cfg, cand, idx)
        assert proc.stdin is not None
        t0 = time.perf_counter()
        proc.stdin.write(json.dumps(req) + "\n")
        proc.stdin.flush()
        tokens, err = read_stdio_response(proc, cfg.request_timeout_s)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if err:
            return tokens, dt_ms, err
        last_tokens = tokens
        if idx > cfg.warmup_runs:
            latencies.append(dt_ms)
    mean_ms = sum(latencies) / max(1, len(latencies))
    return last_tokens, mean_ms, ""


def eval_stdio_candidate(
    cfg: TuneConfig, cand: Candidate, phase: str, base_env: dict[str, str]
) -> TrialResult:
    """Launch a --serve-stdio runner for one candidate and evaluate all gates."""
    env = build_candidate_env(cfg, cand, base_env)
    if not cfg.runner_cmd:
        raise ValueError("runner_cmd must not be empty")
    proc = subprocess.Popen(
        [cfg.runner_cmd[0], *cfg.runner_cmd[1:]],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    collector = _StderrCollector(proc.stderr)
    ready, err = read_stdio_until_ready(proc, cfg.startup_timeout_s)
    tokens: list[int] = []
    mean_ms = 0.0
    if ready:
        tokens, mean_ms, err = _run_stdio_loop(cfg, cand, proc)
    rc = _stop_process(proc)
    stderr_text = collector.text()
    fb, ev = parse_stderr_stats(stderr_text)
    tok_s = (len(tokens) / (mean_ms / 1000.0)) if mean_ms > 0 and tokens else 0.0
    combined = f"{err}\n{stderr_text}"
    res = TrialResult(
        phase=phase,
        candidate=cand,
        passed=False,
        latency_ms=round(mean_ms, 3),
        tok_s=round(tok_s, 3),
        output_tokens=len(tokens),
        tokens=tokens,
        fallback_count=fb,
        scal_evictions=ev,
        oom_detected=has_oom_signal(combined),
        scal_init_failed=is_scal_init_failure(combined, ready, rc),
        exit_code=rc,
        error_detail=err[:400],
    )
    return check_candidate_gates(cfg, res)


def scrape_metrics(url: str, timeout_s: float = 5.0) -> dict[str, float] | None:
    """Fetch and parse Prometheus /metrics, returning None if unreachable."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            if resp.status != 200:
                return None
            return parse_prom_metrics(resp.read().decode("utf-8", errors="replace"))
    except (urllib.error.URLError, TimeoutError, OSError):
        return None


def wait_http_ready(base_url: str, timeout_s: float) -> bool:
    """Poll /ready, /health, and /metrics until one returns HTTP 200."""
    deadline = time.monotonic() + timeout_s
    root = base_url.rstrip("/")
    probes = (f"{root}/ready", f"{root}/health", f"{root}/metrics")
    while time.monotonic() < deadline:
        for probe in probes:
            try:
                with urllib.request.urlopen(probe, timeout=2.0) as resp:
                    if resp.status == 200:
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                pass
        time.sleep(0.2)
    return False


def extract_http_tokens(data: dict[str, Any]) -> tuple[list[int], int]:
    """Extract emitted token IDs and output token count from an OpenAI response."""
    top_ids = data.get("token_ids")
    if isinstance(top_ids, list):
        return [int(t) for t in top_ids], len(top_ids)
    choices = data.get("choices") or []
    if choices:
        ch = choices[0]
        if isinstance(ch.get("token_ids"), list):
            ids = [int(t) for t in ch["token_ids"]]
            return ids, len(ids)
        lp = ch.get("logprobs")
        if isinstance(lp, dict) and isinstance(lp.get("token_ids"), list):
            ids = [int(t) for t in lp["token_ids"]]
            return ids, len(ids)
    usage = data.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0))
    return [], comp


def send_http_request(
    cfg: TuneConfig, cand: Candidate
) -> tuple[int, list[int], int, float, str]:
    """Send one greedy completion request to the OpenAI-compatible endpoint."""
    root = cfg.url.rstrip("/")
    if cfg.http_endpoint == "completions":
        endpoint = f"{root}/v1/completions"
        body: dict[str, Any] = {
            "model": cfg.model,
            "prompt": cfg.prompt_ids if cfg.prompt_ids else cfg.prompt_text,
            "max_tokens": cfg.max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    else:
        endpoint = f"{root}/v1/chat/completions"
        body = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": cfg.prompt_text}],
            "max_tokens": cfg.max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    raw = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        endpoint, data=raw, headers={"Content-Type": "application/json"}, method="POST"
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=cfg.request_timeout_s) as resp:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            data = json.loads(resp.read().decode("utf-8"))
            tokens, count = extract_http_tokens(data)
            return resp.status, tokens, count, dt_ms, ""
    except urllib.error.HTTPError as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        msg = exc.read().decode("utf-8", errors="replace")[:300]
        return exc.code, [], 0, dt_ms, f"HTTP {exc.code}: {msg}"
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return 0, [], 0, dt_ms, str(exc)


def _metric_delta(
    before: dict[str, float] | None,
    after: dict[str, float] | None,
    names: frozenset[str],
) -> int | None:
    """Compute integer delta between after and before metric group sums."""
    if after is None:
        return None
    val_after = sum_metric_group(after, names)
    if val_after is None:
        return None
    val_before = sum_metric_group(before, names) if before is not None else 0.0
    if val_before is None:
        val_before = 0.0
    return int(round(max(0.0, val_after - val_before)))


def _run_http_restart(
    cfg: TuneConfig, env: dict[str, str]
) -> tuple[bool, int, str]:
    """Run optional --restart-cmd and wait for HTTP readiness."""
    if not cfg.restart_cmd:
        return False, 1, "restart_cmd must not be empty"
    proc = subprocess.run(
        [cfg.restart_cmd[0], *cfg.restart_cmd[1:]],
        env=env,
        capture_output=True,
        text=True,
        timeout=cfg.startup_timeout_s,
    )
    if proc.returncode != 0:
        return False, proc.returncode, f"restart failed: {proc.stderr[-300:]}"
    if not wait_http_ready(cfg.url, cfg.startup_timeout_s):
        return False, 1, f"server not ready within {cfg.startup_timeout_s:.1f}s"
    return True, 0, ""


def eval_http_candidate(
    cfg: TuneConfig, cand: Candidate, phase: str, base_env: dict[str, str]
) -> TrialResult:
    """Evaluate one candidate against an HTTP server and /metrics."""
    env = build_candidate_env(cfg, cand, base_env)
    rc = 0
    if cfg.restart_cmd:
        ok, rc, err = _run_http_restart(cfg, env)
        if not ok:
            res = TrialResult(
                phase=phase, candidate=cand, passed=False, latency_ms=0.0,
                tok_s=0.0, output_tokens=0, exit_code=rc, error_detail=err,
                scal_init_failed=is_scal_init_failure(err, False, rc),
                oom_detected=has_oom_signal(err),
            )
            return check_candidate_gates(cfg, res)
    m_before = scrape_metrics(cfg.metrics_url)
    latencies: list[float] = []
    last_tokens: list[int] = []
    last_count, last_status, err = 0, 200, ""
    for idx in range(1, cfg.warmup_runs + cfg.bench_runs + 1):
        status, tokens, count, dt_ms, req_err = send_http_request(cfg, cand)
        last_status = status
        if req_err:
            err = req_err
            break
        last_tokens, last_count = tokens, count
        if idx > cfg.warmup_runs:
            latencies.append(dt_ms)
    m_after = scrape_metrics(cfg.metrics_url)
    fb = _metric_delta(m_before, m_after, FALLBACK_METRICS) or 0
    ev = _metric_delta(m_before, m_after, SCAL_EVICTION_METRICS)
    oom_d = _metric_delta(m_before, m_after, OOM_METRICS) or 0
    mean_ms = sum(latencies) / max(1, len(latencies)) if latencies else 0.0
    tok_s = (last_count / (mean_ms / 1000.0)) if mean_ms > 0 and last_count > 0 else 0.0
    res = TrialResult(
        phase=phase, candidate=cand, passed=False, latency_ms=round(mean_ms, 3),
        tok_s=round(tok_s, 3), output_tokens=last_count, tokens=last_tokens,
        fallback_count=fb, scal_evictions=ev, oom_detected=(oom_d > 0 or has_oom_signal(err)),
        exit_code=rc, http_status=last_status, error_detail=err[:400],
    )
    return check_candidate_gates(cfg, res)


def check_candidate_gates(cfg: TuneConfig, res: TrialResult) -> TrialResult:
    """Apply all hard pass/fail gates to a TrialResult."""
    fails: list[str] = []
    if res.exit_code != 0:
        fails.append(f"exit_code={res.exit_code}")
    if res.scal_init_failed:
        fails.append("scal_init_failed")
    if res.oom_detected:
        fails.append("oom_detected")
    if res.http_status is not None and (res.http_status == 0 or res.http_status >= 400):
        fails.append(f"http_status={res.http_status}")
    if res.error_detail:
        fails.append(f"error={res.error_detail[:120]}")
    if res.fallback_count != 0:
        fails.append(f"fallback_count={res.fallback_count}")
    if res.scal_evictions is not None and res.scal_evictions != 0:
        fails.append(f"scal_evictions={res.scal_evictions}")
    if cfg.golden_tokens is not None:
        if not res.tokens:
            fails.append("missing_tokens_for_golden_check")
        elif res.tokens != cfg.golden_tokens:
            fails.append(f"golden_mismatch got={res.tokens} want={cfg.golden_tokens}")
    res.failures = fails
    res.passed = len(fails) == 0
    return res


def is_better_result(cand: TrialResult, best: TrialResult | None) -> bool:
    """Return True if cand is strictly better than best."""
    if not cand.passed:
        return False
    if best is None or not best.passed:
        return True
    if cand.tok_s != best.tok_s:
        return cand.tok_s > best.tok_s
    return cand.latency_ms < best.latency_ms


def _is_trading_card6_name(name: str) -> bool:
    """Return True if a container name matches the rotating Card-6 trading glob."""
    return fnmatch.fnmatchcase(name, CARD6_NAME_GLOB)


def _container_uses_card6(item: dict[str, Any], name: str) -> bool:
    """Return True if a running docker inspect object targets Card 6 (module 6 / accel1)."""
    if _is_trading_card6_name(name):
        return True
    devices = (item.get("HostConfig") or {}).get("Devices") or []
    if any((d.get("PathOnHost") or "") == CARD6_ACCEL_DEVICE for d in devices if isinstance(d, dict)):
        return True
    envs = (item.get("Config") or {}).get("Env") or []
    for entry in envs:
        if isinstance(entry, str) and entry.startswith("HABANA_VISIBLE_MODULES="):
            mods = {tok.strip() for tok in entry.split("=", 1)[1].split(",")}
            if "6" in mods:
                return True
    return False


def _capture_card6_snapshot(card6_container: str = "") -> tuple[str | None, list[str]]:
    """Discover Card-6 containers (or one explicit override) as sorted name=StartedAt CSV."""
    try:
        if card6_container:
            p = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.StartedAt}}", card6_container],
                capture_output=True, text=True, timeout=10.0,
            )
            if p.returncode == 0 and p.stdout.strip():
                return f"{card6_container}={p.stdout.strip()}", []
            return None, [f"docker inspect failed: {p.stderr.strip()[:120]}"]
        ps = subprocess.run(
            ["docker", "ps", "-q", "--no-trunc"],
            capture_output=True, text=True, timeout=10.0,
        )
        if ps.returncode != 0:
            return None, [f"docker ps failed: {ps.stderr.strip()[:120]}"]
        ids = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
        if not ids:
            return "NONE", []
        insp = subprocess.run(
            ["docker", "inspect", *ids],
            capture_output=True, text=True, timeout=15.0,
        )
        if insp.returncode != 0:
            return None, [f"docker inspect failed: {insp.stderr.strip()[:120]}"]
        items = json.loads(insp.stdout)
    except (OSError, subprocess.SubprocessError, json.JSONDecodeError) as exc:
        return None, [f"docker inspect error: {exc}"]
    pairs: list[str] = []
    for item in items if isinstance(items, list) else []:
        name = str(item.get("Name") or "").lstrip("/")
        if name and _container_uses_card6(item, name):
            started = str((item.get("State") or {}).get("StartedAt") or "").strip()
            pairs.append(f"{name}={started}")
    pairs.sort()
    return (",".join(pairs) if pairs else "NONE"), []


def _parse_card6_snapshot(raw: str | None) -> dict[str, str]:
    """Parse sorted name=StartedAt CSV (or legacy single timestamp) into a dict."""
    if not raw or raw == "NONE":
        return {}
    out: dict[str, str] = {}
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if "=" in tok:
            key, val = tok.split("=", 1)
            out[key.strip()] = val.strip()
        else:
            out["card6"] = tok
    return out


def _diff_card6_snapshots(
    before_raw: str | None, after_raw: str | None, card6_container: str = ""
) -> list[str]:
    """Compare pre/post Card-6 snapshots; warn on trading rotation, fail on restart or grab."""
    if before_raw is None or after_raw is None:
        return [] if before_raw == after_raw else [f"card6 state unavailable: {before_raw} -> {after_raw}"]
    bmap, amap = _parse_card6_snapshot(before_raw), _parse_card6_snapshot(after_raw)
    issues: list[str] = []
    removed: list[str] = []
    added_trading: list[str] = []
    for name in sorted(bmap):
        if name in amap:
            if bmap[name] != amap[name]:
                issues.append(f"card6 StartedAt changed ({name}): {bmap[name]} -> {amap[name]}")
        elif card6_container:
            issues.append(f"card6 container disappeared: {name}")
        else:
            removed.append(name)
    for name in sorted(amap):
        if name in bmap:
            continue
        if not card6_container and _is_trading_card6_name(name):
            added_trading.append(name)
        else:
            issues.append(f"non-trading container grabbed Card 6: {name}")
    if removed or added_trading:
        rem_s = " ".join(removed) or "none"
        add_s = " ".join(added_trading) or "none"
        print(f"[WARN] Card 6 container rotated: removed={rem_s} added={add_s}", file=sys.stderr, flush=True)
    return issues


def capture_host_guards(card6_container: str = "") -> HostGuardSnapshot:
    """Capture Card 6 container StartedAt snapshot and hl-smi uncorrected ECC counts."""
    started, errors = _capture_card6_snapshot(card6_container)
    ecc: dict[str, str] = {}
    clean_env = {k: v for k, v in os.environ.items() if k != "HABANA_VISIBLE_MODULES"}
    try:
        p = subprocess.run(
            [
                "hl-smi",
                "--query-aip=module_id,ecc.errors.uncorrected.volatile.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True, text=True, timeout=15.0, env=clean_env,
        )
        if p.returncode == 0:
            for line in p.stdout.splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) == 2:
                    ecc[parts[0]] = parts[1]
        else:
            errors.append(f"hl-smi failed: {p.stderr.strip()[:120]}")
    except (OSError, subprocess.SubprocessError) as exc:
        errors.append(f"hl-smi error: {exc}")
    return HostGuardSnapshot(started, ecc, errors)


def diff_host_guards(
    before: HostGuardSnapshot, after: HostGuardSnapshot, card6_container: str = ""
) -> list[str]:
    """Return failure messages if protected host state changed."""
    issues = list(before.errors) + [f"post: {e}" for e in after.errors]
    issues.extend(_diff_card6_snapshots(before.card6_started_at, after.card6_started_at, card6_container))
    if before.ecc_counts != after.ecc_counts:
        issues.append(f"hl-smi ECC changed: {before.ecc_counts} -> {after.ecc_counts}")
    return issues


def active_toggle_values(spec: ToggleSpec, batch_size: int) -> tuple[str, ...]:
    """Filter toggle values when batch_size is below min_batch."""
    if batch_size < spec.min_batch:
        return (spec.values[0],)
    return spec.values


def build_dry_run_plan(cfg: TuneConfig) -> dict[str, Any]:
    """Return a structured description of the planned sweep without executing it."""
    axes = []
    for spec in cfg.toggles:
        vals = active_toggle_values(spec, cfg.batch_size)
        axes.append({
            "name": spec.name,
            "env_var": spec.env_var,
            "values": list(vals),
            "skipped_for_batch": list(vals) != list(spec.values),
            "note": spec.note,
        })
    return {
        "backend": cfg.backend,
        "modules": cfg.modules,
        "batch_size": cfg.batch_size,
        "tmp_dir": str(cfg.tmp_dir),
        "scal_sweep": {
            "enabled": not cfg.skip_scal and bool(cfg.scal_values),
            "mode": cfg.scal_mode,
            "values_mib": cfg.scal_values,
        },
        "rounds": cfg.rounds,
        "toggles": axes,
    }


def format_dry_run_plan(plan: dict[str, Any]) -> str:
    """Render a compact human-readable dry-run plan."""
    lines = [
        f"DRY RUN: backend={plan['backend']} modules={plan['modules'] or 'env'} "
        f"batch_size={plan['batch_size']} rounds={plan['rounds']}",
        f"tmp_dir: {plan['tmp_dir']}",
    ]
    sc = plan["scal_sweep"]
    if sc["enabled"]:
        lines.append(f"scal_sweep: mode={sc['mode']} values_mib={sc['values_mib']}")
    else:
        lines.append("scal_sweep: disabled")
    for ax in plan["toggles"]:
        extra = " [fixed: batch_size < min_batch]" if ax["skipped_for_batch"] else ""
        note = f" ({ax['note']})" if ax["note"] else ""
        lines.append(f"toggle {ax['name']} ({ax['env_var']}): {ax['values']}{note}{extra}")
    return "\n".join(lines)


EvalFn = Callable[[Candidate, str], TrialResult]


def run_scal_search(
    cfg: TuneConfig,
    base_toggles: dict[str, str],
    evaluate: EvalFn,
) -> tuple[int | None, str | None, TrialResult | None]:
    """Find the highest SCAL hbm_shared MiB that passes scal_init (preferring passing)."""
    vals = sorted(set(cfg.scal_values))
    best_mib: int | None = None
    best_path: str | None = None
    best_res: TrialResult | None = None
    init_mib: int | None = None
    init_path: str | None = None
    if cfg.scal_mode == "linear":
        for mib in vals:
            path = str(write_scal_patch(cfg.tmp_dir, mib))
            res = evaluate(Candidate(mib, dict(base_toggles), path), "scal")
            if not res.scal_init_failed and res.exit_code == 0:
                init_mib, init_path = mib, path
            if res.passed:
                best_mib, best_path, best_res = mib, path, res
        return (best_mib, best_path, best_res) if best_res else (init_mib, init_path, None)
    lo, hi = 0, len(vals) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        mib = vals[mid]
        path = str(write_scal_patch(cfg.tmp_dir, mib))
        res = evaluate(Candidate(mib, dict(base_toggles), path), "scal")
        if res.passed or (not res.scal_init_failed and res.exit_code == 0):
            init_mib, init_path = mib, path
            if res.passed:
                best_mib, best_path, best_res = mib, path, res
            lo = mid + 1
        else:
            hi = mid - 1
    return (best_mib, best_path, best_res) if best_res else (init_mib, init_path, None)


def run_coordinate_sweep(
    cfg: TuneConfig, eval_raw: Callable[[Candidate, str], TrialResult]
) -> tuple[list[TrialResult], TrialResult | None]:
    """Execute SCAL search followed by coordinate descent over runtime toggles."""
    cache: dict[tuple[Any, ...], TrialResult] = {}
    history: list[TrialResult] = []

    def evaluate(cand: Candidate, phase: str) -> TrialResult:
        k = cand.key()
        if k in cache:
            return cache[k]
        res = eval_raw(cand, phase)
        cache[k] = res
        history.append(res)
        return res

    cur_toggles = {
        s.name: active_toggle_values(s, cfg.batch_size)[0] for s in cfg.toggles
    }
    scal_mib: int | None = None
    scal_path: str | None = None
    best: TrialResult | None = None
    if not cfg.skip_scal and cfg.scal_values:
        scal_mib, scal_path, best = run_scal_search(cfg, cur_toggles, evaluate)
    base_res = evaluate(Candidate(scal_mib, dict(cur_toggles), scal_path), "base")
    if is_better_result(base_res, best):
        best = base_res
    for r in range(1, cfg.rounds + 1):
        improved = False
        for spec in cfg.toggles:
            for val in active_toggle_values(spec, cfg.batch_size):
                if val == cur_toggles[spec.name]:
                    continue
                trial_toggles = dict(cur_toggles)
                trial_toggles[spec.name] = val
                cand = Candidate(scal_mib, trial_toggles, scal_path)
                res = evaluate(cand, f"r{r}:{spec.name}")
                if is_better_result(res, best):
                    best = res
                    cur_toggles = dict(trial_toggles)
                    improved = True
        if not improved:
            break
    return history, best


def sort_leaderboard(results: list[TrialResult]) -> list[TrialResult]:
    """Sort trials: passing first, then highest tok_s, then lowest latency_ms."""
    return sorted(
        results,
        key=lambda r: (0 if r.passed else 1, -r.tok_s, r.latency_ms),
    )


def write_out_env(cfg: TuneConfig, winner: TrialResult | None, path: Path) -> None:
    """Write a shell-sourceable best_config.env file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Generated by tools/banz_autotune_dsv41.py"]
    if winner is None:
        lines.append("# No candidate passed all gates.")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return
    cand = winner.candidate
    if cand.scal_mib is not None:
        lines.append(f"export BANZ_DSV41_SCAL_HBM_SHARED_MIB={shlex.quote(str(cand.scal_mib))}")
    if cand.scal_patch_path:
        q = shlex.quote(cand.scal_patch_path)
        lines.append(f"export BANZ_DSV41_SCAL_CFG={q}")
        lines.append(f"export SCAL_CFG_OVERRIDE_PATH={q}")
    spec_map = {s.name: s for s in cfg.toggles}
    for name in sorted(cand.toggles):
        env_var = spec_map[name].env_var if name in spec_map else name
        lines.append(f"export {env_var}={shlex.quote(cand.toggles[name])}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_out_json(
    cfg: TuneConfig,
    results: list[TrialResult],
    winner: TrialResult | None,
    guard_report: dict[str, Any] | None,
    path: Path,
) -> None:
    """Write full leaderboard and winner JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sort_leaderboard(results)
    payload = {
        "backend": cfg.backend,
        "modules": cfg.modules,
        "batch_size": cfg.batch_size,
        "total_trials": len(results),
        "passed_trials": sum(1 for r in results if r.passed),
        "winner": asdict(winner) if winner is not None else None,
        "leaderboard": [asdict(r) for r in ranked],
        "host_guards": guard_report,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def write_out_md(
    results: list[TrialResult], winner: TrialResult | None, path: Path
) -> None:
    """Write a compact markdown leaderboard (no em/en dashes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ranked = sort_leaderboard(results)
    lines = ["# Auto-Tune Leaderboard", ""]
    if winner is not None:
        lines.append(
            f"Winner: `{winner.candidate.label()}` "
            f"({winner.tok_s:.2f} tok/s, {winner.latency_ms:.2f} ms)"
        )
    else:
        lines.append("Winner: NONE (no candidate passed all gates)")
    lines.extend([
        "",
        "| Rank | Status | Phase | tok/s | ms | fb | evict | Config | Gate Failures |",
        "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    for idx, r in enumerate(ranked, 1):
        st = "PASS" if r.passed else "FAIL"
        ev = "-" if r.scal_evictions is None else str(r.scal_evictions)
        fails = "; ".join(r.failures) if r.failures else "-"
        lines.append(
            f"| {idx} | {st} | {r.phase} | {r.tok_s:.2f} | {r.latency_ms:.2f} | "
            f"{r.fallback_count} | {ev} | `{r.candidate.label()}` | {fails} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    ap = argparse.ArgumentParser(description="Deterministic banz-f1 silicon auto-tuner")
    ap.add_argument("--backend", choices=("stdio", "http"), default="stdio")
    ap.add_argument("--runner-cmd", default="", help="Command line for --serve-stdio runner")
    ap.add_argument("--url", default="http://127.0.0.1:8000", help="Base URL for HTTP backend")
    ap.add_argument("--metrics-url", default="", help="Override Prometheus /metrics URL")
    ap.add_argument("--restart-cmd", default="", help="Optional command to restart HTTP server")
    ap.add_argument("--http-endpoint", choices=("chat", "completions"), default="chat")
    ap.add_argument("--model", default="deepseek_v4.1_flash_1214")
    ap.add_argument("--prompt-ids", default="1,2,3,4", help="Comma-separated prompt token IDs")
    ap.add_argument("--prompt-text", default="Hello", help="Prompt text for HTTP chat backend")
    ap.add_argument("--prompt-jsonl", default=None, help="JSONL file with stdio generate command")
    ap.add_argument("--golden-tokens", default=None, help="Expected greedy token IDs (CSV)")
    ap.add_argument("--max-tokens", type=int, default=0, help="Max output tokens (0=auto)")
    ap.add_argument("--batch-size", type=int, default=1, help="Batch size for dual-step gating")
    ap.add_argument("--modules", default="", help="Allowed module list (module 6 refused)")
    ap.add_argument("--tmp-dir", default=DEFAULT_TMP_DIR, help="Dir for temporary SCAL patches")
    ap.add_argument(
        "--scal-values",
        default=",".join(str(x) for x in DEFAULT_SCAL_MIB),
        help="Comma-separated SCAL hbm_shared MiB candidates",
    )
    ap.add_argument("--scal-mode", choices=("binary", "linear"), default="binary")
    ap.add_argument("--skip-scal", action="store_true", help="Skip SCAL hbm_shared sweep")
    ap.add_argument("--toggle", action="append", default=[], help="Override NAME=v1,v2,...")
    ap.add_argument("--only-toggles", default=None, help="Restrict sweep to CSV toggle names")
    ap.add_argument("--rounds", type=int, default=1, help="Max coordinate descent rounds")
    ap.add_argument("--warmup-runs", type=int, default=0)
    ap.add_argument("--bench-runs", type=int, default=1)
    ap.add_argument("--startup-timeout", type=float, default=300.0)
    ap.add_argument("--request-timeout", type=float, default=120.0)
    ap.add_argument("--dry-run", action="store_true", help="Print sweep plan and exit")
    ap.add_argument("--check-host-guards", action="store_true")
    ap.add_argument(
        "--card6-container",
        default="",
        help="Override Card-6 container name to guard (default: auto-discover)",
    )
    ap.add_argument("--out-env", default=None, help="Output path for best_config.env")
    ap.add_argument("--out-json", default=None, help="Output path for best_config.json")
    ap.add_argument("--out-md", default=None, help="Output path for leaderboard markdown")
    return ap


def config_from_args(ns: argparse.Namespace) -> TuneConfig:
    """Convert parsed CLI namespace into a validated TuneConfig."""
    golden = parse_int_list(ns.golden_tokens, "--golden-tokens") if ns.golden_tokens is not None else None
    max_toks = ns.max_tokens if ns.max_tokens > 0 else (len(golden) if golden else 16)
    metrics_url = ns.metrics_url or f"{ns.url.rstrip('/')}/metrics"
    runner_cmd = shlex.split(ns.runner_cmd) if ns.runner_cmd else []
    restart_cmd = shlex.split(ns.restart_cmd) if ns.restart_cmd else []
    if not ns.dry_run and ns.backend == "stdio" and not runner_cmd:
        raise ValueError("--runner-cmd is required when --backend stdio")
    return TuneConfig(
        backend=ns.backend,
        runner_cmd=runner_cmd,
        url=ns.url,
        metrics_url=metrics_url,
        restart_cmd=restart_cmd,
        http_endpoint=ns.http_endpoint,
        model=ns.model,
        prompt_ids=parse_int_list(ns.prompt_ids, "--prompt-ids"),
        prompt_text=ns.prompt_text,
        prompt_jsonl=ns.prompt_jsonl,
        golden_tokens=golden,
        max_tokens=max_toks,
        batch_size=ns.batch_size,
        modules=ns.modules,
        tmp_dir=Path(ns.tmp_dir),
        scal_values=parse_int_list(ns.scal_values, "--scal-values"),
        scal_mode=ns.scal_mode,
        skip_scal=ns.skip_scal,
        toggles=resolve_toggles(ns.toggle, ns.only_toggles),
        rounds=max(1, ns.rounds),
        warmup_runs=max(0, ns.warmup_runs),
        bench_runs=max(1, ns.bench_runs),
        startup_timeout_s=ns.startup_timeout,
        request_timeout_s=ns.request_timeout,
        dry_run=ns.dry_run,
        check_host_guards=ns.check_host_guards,
        out_env=Path(ns.out_env) if ns.out_env else None,
        out_json=Path(ns.out_json) if ns.out_json else None,
        out_md=Path(ns.out_md) if ns.out_md else None,
        card6_container=ns.card6_container,
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point for the deterministic silicon auto-tuner."""
    ns = build_arg_parser().parse_args(argv)
    base_env = dict(os.environ)
    assert_no_module_6(ns.modules, base_env)
    cfg = config_from_args(ns)
    if cfg.dry_run:
        print(format_dry_run_plan(build_dry_run_plan(cfg)))
        return 0
    guard_before = capture_host_guards(cfg.card6_container) if cfg.check_host_guards else None
    def eval_fn(cand: Candidate, phase: str) -> TrialResult:
        if cfg.backend == "stdio":
            return eval_stdio_candidate(cfg, cand, phase, base_env)
        return eval_http_candidate(cfg, cand, phase, base_env)
    results, winner = run_coordinate_sweep(cfg, eval_fn)
    guard_report: dict[str, Any] | None = None
    guard_issues: list[str] = []
    if guard_before is not None:
        guard_after = capture_host_guards(cfg.card6_container)
        guard_issues = diff_host_guards(guard_before, guard_after, cfg.card6_container)
        guard_report = {
            "before": asdict(guard_before),
            "after": asdict(guard_after),
            "issues": guard_issues,
        }
    if cfg.out_env:
        write_out_env(cfg, winner, cfg.out_env)
    if cfg.out_json:
        write_out_json(cfg, results, winner, guard_report, cfg.out_json)
    if cfg.out_md:
        write_out_md(results, winner, cfg.out_md)
    if guard_issues:
        print(f"HOST GUARD FAILURE: {guard_issues}", file=sys.stderr)
        return 3
    if winner is None:
        print("NO PASSING CANDIDATE", file=sys.stderr)
        return 1
    print(f"WINNER: {winner.candidate.label()} tok_s={winner.tok_s:.2f} ms={winner.latency_ms:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())




