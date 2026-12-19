#!/usr/bin/env python3
"""Real-load streaming SSE benchmark and soak harness for DeepSeek-V4.1-Flash-1214.

Supports four modes against an OpenAI-compatible /v1/chat/completions endpoint and /metrics:
  - parity: B=1 single-stream TTFT and decode tok/s across prompt lengths and temperatures.
  - b8: B=8 (configurable) staggered mixed read+write concurrency at 44K-100K prompts.
  - b23-soak: B=23 (configurable) continuous soak with explicit drain-tail cycles and gates.
  - quick-180s: dev-only 180s sanity run explicitly tagged NOT_A_RELEASE_GATE.

Pure Python 3.12+ standard library only. Zero external dependencies.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import fnmatch
import hashlib
import http.client
import json
import math
import os
import random
import re
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import urlsplit

DEFAULT_BASE_URL = "http://127.0.0.1:18275"
DEFAULT_MODEL = "deepseek_v4.1_flash_1214"
CHARS_PER_TOKEN = 4.0
CARD6_NAME_GLOB = "ai-trading-*-hpu"
CARD6_NAME_GLOBS = ("ai-trading-*-hpu", "desk-*")
CARD6_ACCEL_DEVICE = "/dev/accel/accel1"
CARD6_UVERBS_DEVICE = "/dev/infiniband/uverbs4"
CARD6_DEVICES = (CARD6_ACCEL_DEVICE, CARD6_UVERBS_DEVICE)

VOCAB: tuple[str, ...] = (
    "adaptive", "allocate", "anchor", "archive", "array", "atlas", "audit", "balance",
    "band", "batch", "beacon", "benchmark", "binary", "block", "border", "branch",
    "bridge", "bucket", "buffer", "bundle", "burst", "cache", "cadence", "calibrate",
    "canvas", "capacity", "capture", "cascade", "catalog", "channel", "chapter", "checkpoint",
    "cipher", "circuit", "clause", "client", "clock", "cluster", "codec", "cohort",
    "column", "commit", "compact", "compile", "compute", "conduit", "config", "context",
    "contour", "control", "copper", "corpus", "counter", "cursor", "cycle", "daemon",
    "datum", "decode", "delta", "dense", "deploy", "depth", "derive", "device",
    "digest", "direct", "dispatch", "domain", "drain", "drift", "driver", "duplex",
    "dynamic", "edge", "element", "emit", "encode", "engine", "entry", "epoch",
    "evict", "event", "exact", "execute", "expand", "export", "fabric", "factor",
    "fence", "fetch", "field", "filter", "final", "fixed", "flash", "flight",
    "floor", "flush", "focus", "format", "frame", "fusion", "gather", "gauge",
    "global", "grain", "graph", "guard", "handle", "hash", "header", "health",
    "height", "helper", "hidden", "history", "horizon", "host", "hybrid", "index",
    "ingest", "inline", "input", "inspect", "interval", "invoke", "island", "isolate",
    "kernel", "label", "lane", "latency", "layer", "layout", "ledger", "length",
    "level", "limit", "linear", "link", "loader", "local", "lock", "lookup",
    "margin", "marker", "matrix", "median", "memory", "merge", "metric", "mirror",
    "mixed", "module", "moment", "monitor", "motion", "mount", "narrow", "native",
    "network", "node", "normal", "offset", "online", "opcode", "order", "output",
    "overlap", "packet", "page", "panel", "parallel", "parity", "parser", "patch",
    "path", "pattern", "payload", "peak", "pending", "phase", "pivot", "plane",
    "point", "policy", "pool", "portal", "prefix", "prefill", "probe", "profile",
    "prompt", "proof", "protocol", "pulse", "queue", "quota", "radix", "range",
    "rank", "ratio", "reader", "ready", "record", "reduce", "region", "relay",
    "remote", "render", "repeat", "replay", "report", "request", "reserve", "reset",
    "resize", "resolve", "result", "resume", "retry", "return", "ring", "route",
    "router", "sample", "scale", "scan", "scatter", "schema", "scope", "score",
    "script", "search", "sector", "segment", "select", "sender", "sensor", "sequence",
    "server", "session", "shard", "shared", "shift", "signal", "simple", "single",
    "slice", "slot", "smoke", "snapshot", "socket", "source", "span", "sparse",
)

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
    "banz_runner_oom_total",
})

OOM_PATTERN = re.compile(
    r"(out of memory|\boom\b|cannot allocate memory|\benomem\b|alloc(?:ation)? failed)",
    re.IGNORECASE,
)

PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|NaN|[+-]Inf)"
)


@dataclass(frozen=True)
class RequestTrace:
    """Timing and outcome record for one streaming chat completion request."""

    lane_id: int
    req_id: int
    prompt_tokens_est: int
    temperature: float
    t_start: float
    t_first: float | None
    t_end: float
    token_times: tuple[float, ...]
    http_status: int | None = None
    timed_out: bool = False
    oom: bool = False
    error: str = ""
    usage_completion_tokens: int | None = None
    output_text: str = ""


@dataclass
class PhaseRecord:
    """Observed drain-tail cycle phase record."""

    index: int
    target: int
    start_s: float
    end_s: float = 0.0
    peak_inflight: int = 0
    end_inflight: int = 0
    completed: int = 0


@dataclass(frozen=True)
class HostGuardSnapshot:
    """Pre/post host guard capture for Card 6 container and ECC counters."""

    card6_started_at: str
    ecc_counts: dict[str, int]
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class RunConfig:
    """Normalized execution parameters parsed from CLI arguments."""

    mode: str
    base_url: str
    model: str
    api_key: str
    out_path: str
    prompt_lens: tuple[int, ...]
    temperatures: tuple[float, ...]
    min_prompt_len: int
    max_prompt_len: int
    shared_prefix_tokens: int
    max_tokens: int
    concurrency: int
    requests_per_lane: int
    stagger_s: float
    duration_s: float
    cycle_levels: tuple[int, ...]
    phase_s: float
    timeout_s: float
    seed: int
    check_host_guards: bool
    require_metrics: bool
    fallback_metric: str
    scal_eviction_metric: str
    card6_container: str = ""
    repeat_parity: bool = True


def _make_text_block(target_chars: int, rng: random.Random, tag: str) -> str:
    """Build deterministic, varied prose of at least target_chars characters."""
    if target_chars <= 0:
        return ""
    parts: list[str] = []
    total = 0
    n_vocab = len(VOCAB)
    clause_idx = 0
    while total < target_chars:
        w = [VOCAB[rng.randrange(n_vocab)] for _ in range(12)]
        clause = (
            f"[{tag}:{clause_idx}] {w[0]} {w[1]} {w[2]} {w[3]}, "
            f"{w[4]} {w[5]} {w[6]} {w[7]}; {w[8]} {w[9]} {w[10]} {w[11]}.\n"
        )
        parts.append(clause)
        total += len(clause)
        clause_idx += 1
    return "".join(parts)[:target_chars]


def build_shared_prefix(tokens: int, seed: int) -> str:
    """Generate a deterministic shared prefix for prefix-cache testing."""
    if tokens <= 0:
        return ""
    rng = random.Random(seed ^ 0x5A17C0DE)
    target_chars = int(round(tokens * CHARS_PER_TOKEN))
    return _make_text_block(target_chars, rng, "shared")


def build_prompt(
    target_tokens: int,
    lane_id: int,
    req_id: int,
    seed: int,
    shared_prefix: str = "",
) -> str:
    """Generate a deterministic prompt of approximately target_tokens length."""
    target_chars = max(32, int(round(target_tokens * CHARS_PER_TOKEN)))
    sig = hashlib.sha256(f"{seed}:{lane_id}:{req_id}".encode("utf-8")).hexdigest()[:12]
    header = (
        f"Summarize the telemetry digest below concisely in plain text. "
        f"lane={lane_id} req={req_id} sig={sig}\n"
    )
    prefix = shared_prefix[: max(0, target_chars - len(header) - 32)]
    rem = max(0, target_chars - len(header) - len(prefix))
    rng = random.Random((seed << 20) ^ (lane_id << 10) ^ req_id ^ 0x9E3779B9)
    body = _make_text_block(rem, rng, f"l{lane_id}r{req_id}")
    return f"{header}{prefix}{body}"


def merge_intervals(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Merge overlapping half-open [start, end) intervals."""
    clean = sorted((s, e) for s, e in intervals if e > s)
    if not clean:
        return []
    merged: list[list[float]] = [[clean[0][0], clean[0][1]]]
    for start, end in clean[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(a, b) for a, b in merged]


def intersect_intervals(
    first: list[tuple[float, float]], second: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """Return sorted disjoint intersection of two merged interval lists."""
    out: list[tuple[float, float]] = []
    i = 0
    j = 0
    while i < len(first) and j < len(second):
        lo = max(first[i][0], second[j][0])
        hi = min(first[i][1], second[j][1])
        if hi > lo:
            out.append((lo, hi))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return out


def point_in_intervals(ts: float, merged: list[tuple[float, float]]) -> bool:
    """Binary-search whether timestamp ts falls inside any [start, end) interval."""
    lo = 0
    hi = len(merged) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        start, end = merged[mid]
        if ts < start:
            hi = mid - 1
        elif ts >= end:
            lo = mid + 1
        else:
            return True
    return False


def percentile(values: list[float], pct: float) -> float:
    """Compute linear-interpolated percentile in [0, 100]; returns 0.0 if empty."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] + frac * (ordered[hi] - ordered[lo])


def _extract_trace_metrics(
    traces: list[RequestTrace],
) -> tuple[list[tuple[float, float]], list[tuple[float, float]], list[float], list[float], list[float]]:
    """Collect prefill/decode intervals, decode timestamps, TTFTs, and TPOTs."""
    prefills: list[tuple[float, float]] = []
    decodes: list[tuple[float, float]] = []
    decode_ts: list[float] = []
    ttfts_ms: list[float] = []
    tpots_ms: list[float] = []
    for tr in traces:
        if tr.error or tr.timed_out or tr.t_first is None:
            continue
        prefills.append((tr.t_start, tr.t_first))
        ttfts_ms.append((tr.t_first - tr.t_start) * 1000.0)
        if len(tr.token_times) >= 2 and tr.t_end > tr.t_first:
            decodes.append((tr.t_first, tr.t_end))
            for idx in range(1, len(tr.token_times)):
                decode_ts.append(tr.token_times[idx])
                tpots_ms.append((tr.token_times[idx] - tr.token_times[idx - 1]) * 1000.0)
    return prefills, decodes, decode_ts, ttfts_ms, tpots_ms


def summarize_traces(traces: list[RequestTrace], wall_s: float) -> dict[str, Any]:
    """Compute aggregate throughput, isolation, latency, and error statistics."""
    prefills, decodes, decode_ts, ttfts_ms, tpots_ms = _extract_trace_metrics(traces)
    read_union = merge_intervals(prefills)
    write_union = merge_intervals(decodes)
    overlap = intersect_intervals(read_union, write_union)
    read_s = sum(e - s for s, e in read_union)
    write_s = sum(e - s for s, e in write_union)
    overlap_s = sum(e - s for s, e in overlap)
    toks_while_read = sum(1 for ts in decode_ts if point_in_intervals(ts, read_union))
    ok_traces = [t for t in traces if not t.error and not t.timed_out and t.t_first is not None]
    total_out = sum(len(t.token_times) for t in ok_traces)
    total_prompt = sum(t.prompt_tokens_est for t in ok_traces)
    http_5xx = sum(1 for t in traces if t.http_status is not None and t.http_status >= 500)
    timeouts = sum(1 for t in traces if t.timed_out)
    ooms = sum(1 for t in traces if t.oom)
    errors = sum(1 for t in traces if t.error or t.timed_out)
    safe_wall = max(wall_s, 1e-9)
    return {
        "requests_total": len(traces),
        "requests_ok": len(ok_traces),
        "requests_error": errors,
        "http_5xx": http_5xx,
        "timeouts": timeouts,
        "oom_indicators": ooms,
        "total_prompt_tokens_est": total_prompt,
        "total_output_tokens": total_out,
        "total_decode_tokens": len(decode_ts),
        "wall_s": round(wall_s, 6),
        "written_tok_s": round(total_out / safe_wall, 3),
        "decode_active_tok_s": round(len(decode_ts) / write_s, 3) if write_s > 0 else 0.0,
        "writing_while_reading_tok_s": round(toks_while_read / overlap_s, 3) if overlap_s > 0 else 0.0,
        "writing_while_reading_s": round(overlap_s, 6),
        "tokens_while_reading": toks_while_read,
        "prefill_tok_s": round(total_prompt / read_s, 3) if read_s > 0 else 0.0,
        "ttft_p50_ms": round(percentile(ttfts_ms, 50.0), 3),
        "ttft_p95_ms": round(percentile(ttfts_ms, 95.0), 3),
        "ttft_p99_ms": round(percentile(ttfts_ms, 99.0), 3),
        "tpot_p50_ms": round(percentile(tpots_ms, 50.0), 3),
        "tpot_p95_ms": round(percentile(tpots_ms, 95.0), 3),
        "tpot_p99_ms": round(percentile(tpots_ms, 99.0), 3),
    }


def _open_connection(base_url: str, timeout_s: float) -> tuple[http.client.HTTPConnection, str]:
    """Open an HTTP or HTTPS connection and return (conn, base_path)."""
    parts = urlsplit(base_url)
    scheme = parts.scheme.lower()
    host = parts.hostname or "127.0.0.1"
    port = parts.port
    if scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(host, port or 443, timeout=timeout_s)
    elif scheme == "http":
        conn = http.client.HTTPConnection(host, port or 80, timeout=timeout_s)
    else:
        raise ValueError(f"unsupported URL scheme: {scheme!r}")
    return conn, parts.path.rstrip("/")


def _auth_headers(api_key: str) -> dict[str, str]:
    """Build optional auth headers without logging secrets."""
    if not api_key:
        return {}
    return {"Authorization": f"Bearer {api_key}", "x-api-key": api_key}


def _parse_sse_chunk(data_str: str) -> tuple[str, bool, int | None, str]:
    """Parse one SSE JSON data payload -> (piece_text, is_oom, completion_tokens, err_msg)."""
    try:
        doc = json.loads(data_str)
    except ValueError:
        return "", bool(OOM_PATTERN.search(data_str)), None, ""
    if not isinstance(doc, dict):
        return "", False, None, ""
    if "error" in doc and doc["error"]:
        msg = json.dumps(doc["error"], ensure_ascii=True)
        return "", bool(OOM_PATTERN.search(msg)), None, msg
    comp_toks: int | None = None
    usage = doc.get("usage")
    if isinstance(usage, dict) and isinstance(usage.get("completion_tokens"), int):
        comp_toks = usage["completion_tokens"]
    choices = doc.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", False, comp_toks, ""
    delta = choices[0].get("delta") if isinstance(choices[0], dict) else None
    if not isinstance(delta, dict):
        return "", False, comp_toks, ""
    piece = delta.get("content") or delta.get("reasoning_content")
    return (piece if isinstance(piece, str) else ""), False, comp_toks, ""


def _read_sse_stream(
    resp: http.client.HTTPResponse,
    capture_text: bool = False,
) -> tuple[list[float], bool, int | None, str, str]:
    """Consume an SSE response stream and record per-token monotonic arrival times."""
    token_times: list[float] = []
    chunks: list[str] = []
    oom = False
    comp_toks: int | None = None
    err_msg = ""
    while True:
        raw = resp.readline()
        if not raw:
            break
        line = raw.decode("utf-8", errors="replace").strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        piece, chunk_oom, chunk_usage, chunk_err = _parse_sse_chunk(payload)
        if chunk_usage is not None:
            comp_toks = chunk_usage
        if chunk_oom:
            oom = True
        if chunk_err:
            err_msg = chunk_err
            break
        if piece:
            token_times.append(time.monotonic())
            if capture_text:
                chunks.append(piece)
    return token_times, oom, comp_toks, err_msg, ("".join(chunks) if capture_text else "")


def send_chat_stream(
    cfg: RunConfig,
    lane_id: int,
    req_id: int,
    prompt: str,
    prompt_tokens_est: int,
    temperature: float,
    capture_text: bool = False,
) -> RequestTrace:
    """Execute one streaming /v1/chat/completions request and return its trace."""
    body = json.dumps({
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": cfg.max_tokens,
        "temperature": temperature,
        "stream": True,
    }, ensure_ascii=True).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    headers.update(_auth_headers(cfg.api_key))
    t_start = time.monotonic()
    conn: http.client.HTTPConnection | None = None
    try:
        conn, base_path = _open_connection(cfg.base_url, cfg.timeout_s)
        conn.request("POST", f"{base_path}/v1/chat/completions", body=body, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            err_body = resp.read(4096).decode("utf-8", errors="replace")
            return RequestTrace(
                lane_id, req_id, prompt_tokens_est, temperature, t_start, None, time.monotonic(),
                (), resp.status, False, bool(OOM_PATTERN.search(err_body)), f"HTTP {resp.status}: {err_body[:240]}",
            )
        toks, oom, comp_toks, err_msg, out_text = _read_sse_stream(resp, capture_text=capture_text)
        t_end = time.monotonic()
        t_first = toks[0] if toks else None
        return RequestTrace(
            lane_id, req_id, prompt_tokens_est, temperature, t_start, t_first, t_end,
            tuple(toks), 200, False, oom, err_msg, comp_toks, out_text,
        )
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        is_to = isinstance(exc, TimeoutError) or "timed out" in str(exc).lower()
        return RequestTrace(
            lane_id, req_id, prompt_tokens_est, temperature, t_start, None, time.monotonic(),
            (), None, is_to, False, f"{type(exc).__name__}: {exc}",
        )
    finally:
        if conn is not None:
            conn.close()


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition format, summing series across label sets."""
    totals: dict[str, float] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = PROM_LINE_RE.match(line)
        if not match:
            continue
        name, val_s = match.group(1), match.group(2)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if math.isfinite(val):
            totals[name] = totals.get(name, 0.0) + val
    return totals


def scrape_metrics(base_url: str, api_key: str, timeout_s: float = 10.0) -> tuple[dict[str, float], str]:
    """Fetch and parse GET /metrics (Prometheus text or flat JSON)."""
    conn: http.client.HTTPConnection | None = None
    try:
        conn, base_path = _open_connection(base_url, min(timeout_s, 15.0))
        conn.request("GET", f"{base_path}/metrics", headers=_auth_headers(api_key))
        resp = conn.getresponse()
        raw = resp.read(4 * 1024 * 1024).decode("utf-8", errors="replace")
        if resp.status != 200:
            return {}, f"HTTP {resp.status} scraping /metrics"
        stripped = raw.lstrip()
        if stripped.startswith("{"):
            doc = json.loads(stripped)
            if isinstance(doc, dict):
                return {str(k): float(v) for k, v in doc.items() if isinstance(v, (int, float))}, ""
        return parse_prometheus_metrics(raw), ""
    except (TimeoutError, OSError, ValueError, http.client.HTTPException) as exc:
        return {}, f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            conn.close()


def _sum_metric_group(metrics: dict[str, float], names: set[str]) -> float:
    """Sum all matching metric names present in the scraped snapshot."""
    return sum(metrics[k] for k in names if k in metrics)


def compute_metrics_delta(
    before: dict[str, float],
    after: dict[str, float],
    fallback_metric: str,
    scal_metric: str,
) -> dict[str, float]:
    """Compute tracked counter deltas between pre-run and post-run /metrics."""
    fb_names = {fallback_metric} if fallback_metric else set(FALLBACK_METRICS)
    ev_names = {scal_metric} if scal_metric else set(SCAL_EVICTION_METRICS)
    oom_names = set(OOM_METRICS)
    return {
        "fallback_count_delta": round(_sum_metric_group(after, fb_names) - _sum_metric_group(before, fb_names), 6),
        "scal_evictions_delta": round(_sum_metric_group(after, ev_names) - _sum_metric_group(before, ev_names), 6),
        "oom_metric_delta": round(_sum_metric_group(after, oom_names) - _sum_metric_group(before, oom_names), 6),
        "fallback_count_before": round(_sum_metric_group(before, fb_names), 6),
        "fallback_count_after": round(_sum_metric_group(after, fb_names), 6),
        "scal_evictions_before": round(_sum_metric_group(before, ev_names), 6),
        "scal_evictions_after": round(_sum_metric_group(after, ev_names), 6),
    }


def _is_trading_card6_name(name: str) -> bool:
    """Return True if a container name matches the rotating Card-6 trading globs."""
    return any(fnmatch.fnmatchcase(name, pat) for pat in CARD6_NAME_GLOBS)


def _container_uses_card6(item: dict[str, Any], name: str) -> bool:
    """Return True if a running docker inspect object targets Card 6 (module 6, accel1, or uverbs4)."""
    if fnmatch.fnmatchcase(name, CARD6_NAME_GLOB):
        return True
    devices = (item.get("HostConfig") or {}).get("Devices") or []
    for dev in devices:
        if not isinstance(dev, dict):
            continue
        if (dev.get("PathOnHost") or "") in CARD6_DEVICES or (dev.get("PathInContainer") or "") in CARD6_DEVICES:
            return True
    envs = (item.get("Config") or {}).get("Env") or []
    for entry in envs:
        if isinstance(entry, str) and entry.startswith("HABANA_VISIBLE_MODULES="):
            mods = {tok.strip() for tok in entry.split("=", 1)[1].split(",")}
            if "6" in mods:
                return True
    return False


def _capture_card6_snapshot(card6_container: str = "") -> tuple[str, list[str]]:
    """Discover Card-6 containers (or one explicit override) as sorted name=StartedAt CSV."""
    try:
        if card6_container:
            proc = subprocess.run(
                ["docker", "inspect", "--format", "{{.State.StartedAt}}", card6_container],
                capture_output=True, text=True, timeout=10, check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return f"{card6_container}={proc.stdout.strip()}", []
            return "MISSING", [f"docker inspect failed: {proc.stderr.strip()[:120]}"]
        ps = subprocess.run(
            ["docker", "ps", "-q", "--no-trunc"],
            capture_output=True, text=True, timeout=10, check=False,
        )
        if ps.returncode != 0:
            return "MISSING", [f"docker ps failed: {ps.stderr.strip()[:120]}"]
        ids = [ln.strip() for ln in ps.stdout.splitlines() if ln.strip()]
        if not ids:
            return "NONE", []
        insp = subprocess.run(
            ["docker", "inspect", *ids],
            capture_output=True, text=True, timeout=15, check=False,
        )
        if insp.returncode != 0:
            return "MISSING", [f"docker inspect failed: {insp.stderr.strip()[:120]}"]
        items = json.loads(insp.stdout)
    except (FileNotFoundError, subprocess.SubprocessError, OSError, json.JSONDecodeError) as exc:
        return "MISSING", [f"docker inspect error: {exc}"]
    pairs: list[str] = []
    for item in items if isinstance(items, list) else []:
        name = str(item.get("Name") or "").lstrip("/")
        if name and _container_uses_card6(item, name):
            started = str((item.get("State") or {}).get("StartedAt") or "").strip()
            pairs.append(f"{name}={started}")
    pairs.sort()
    return (",".join(pairs) if pairs else "NONE"), []


def _parse_card6_snapshot(raw: str) -> dict[str, str]:
    """Parse sorted name=StartedAt CSV (or legacy single timestamp) into a dict."""
    if not raw or raw in ("NONE", "MISSING"):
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


def _compare_card6_snapshots(
    before_raw: str, after_raw: str, card6_container: str = ""
) -> list[str]:
    """Compare pre/post Card-6 snapshots; warn on trading rotation, fail on restart or grab."""
    if before_raw == "MISSING" or after_raw == "MISSING":
        return [] if before_raw == after_raw else [f"card6_unavailable: {before_raw} -> {after_raw}"]
    bmap, amap = _parse_card6_snapshot(before_raw), _parse_card6_snapshot(after_raw)
    failures: list[str] = []
    removed: list[str] = []
    added_trading: list[str] = []
    for name in sorted(bmap):
        if not card6_container and not _is_trading_card6_name(name):
            failures.append(f"card6_held_non_trading: {name}")
        if name in amap:
            if bmap[name] != amap[name]:
                failures.append(f"card6_restarted ({name}): {bmap[name]} -> {amap[name]}")
        elif card6_container:
            failures.append(f"card6_disappeared: {name}")
        else:
            removed.append(name)
    for name in sorted(amap):
        if name in bmap:
            continue
        if not card6_container and _is_trading_card6_name(name):
            added_trading.append(name)
        else:
            failures.append(f"card6_grabbed_non_trading: {name}")
    if removed or added_trading:
        rem_s = " ".join(removed) or "none"
        add_s = " ".join(added_trading) or "none"
        print(f"[WARN] Card 6 container rotated: removed={rem_s} added={add_s}", file=sys.stderr, flush=True)
    return failures


def capture_host_guards(card6_container: str = "") -> HostGuardSnapshot:
    """Capture Card 6 container StartedAt snapshot and hl-smi ECC counters."""
    started, errors = _capture_card6_snapshot(card6_container)
    ecc: dict[str, int] = {}
    try:
        hl_env = os.environ.copy()
        hl_env.pop("HABANA_VISIBLE_MODULES", None)
        proc = subprocess.run(
            ["hl-smi", "--query-aip=module_id,ecc.errors.uncorrected.volatile.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=False, env=hl_env,
        )
        if proc.returncode != 0:
            errors.append(f"hl-smi failed: {proc.stderr.strip()[:120]}")
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2 and parts[0]:
                ecc[parts[0]] = int(parts[1]) if parts[1].isdigit() else 0
    except (FileNotFoundError, subprocess.SubprocessError, OSError) as exc:
        errors.append(f"hl-smi error: {exc}")
    return HostGuardSnapshot(started, ecc, tuple(errors))


def compare_host_guards(
    before: HostGuardSnapshot, after: HostGuardSnapshot, card6_container: str = ""
) -> list[str]:
    """Return gate failure messages if Card 6 StartedAt or ECC counters changed."""
    failures: list[str] = []
    for err in before.errors + after.errors:
        failures.append(f"host_guard: {err}")
    failures.extend(_compare_card6_snapshots(before.card6_started_at, after.card6_started_at, card6_container))
    if set(before.ecc_counts) != set(after.ecc_counts):
        failures.append(f"ecc_module_set_changed: {sorted(before.ecc_counts)} -> {sorted(after.ecc_counts)}")
    for mod in sorted(set(before.ecc_counts) | set(after.ecc_counts)):
        val_before = before.ecc_counts.get(mod, 0)
        val_after = after.ecc_counts.get(mod, 0)
        if val_before > 0:
            failures.append(f"ecc_nonzero_before_mod_{mod}: {val_before}")
        if val_after > 0:
            failures.append(f"ecc_nonzero_after_mod_{mod}: {val_after}")
        if val_after != val_before:
            failures.append(f"ecc_changed_mod_{mod}: {val_before} -> {val_after}")
    return failures


def build_cycle_levels(concurrency: int, spec: str) -> tuple[int, ...]:
    """Resolve drain-tail concurrency cycle levels."""
    if spec.strip():
        levels = [int(x.strip()) for x in spec.split(",") if x.strip()]
        if not levels or any(v < 1 for v in levels):
            raise ValueError("--cycle-levels must contain positive integers")
        return tuple(levels)
    if concurrency == 23:
        return (23, 16, 8, 1)
    if concurrency <= 1:
        return (1,)
    raw = [concurrency, max(1, round(concurrency * 16 / 23)), max(1, round(concurrency * 8 / 23)), 1]
    dedup: list[int] = []
    for val in raw:
        if not dedup or dedup[-1] != val:
            dedup.append(val)
    return tuple(dedup)


def run_parity(cfg: RunConfig, shared_prefix: str) -> tuple[list[RequestTrace], dict[str, Any]]:
    """Run B=1 parity sweep across configured prompt lengths and temperatures."""
    traces: list[RequestTrace] = []
    cells: list[dict[str, Any]] = []
    req_id = 0
    shortest_t0: tuple[int, str, RequestTrace] | None = None
    for plen in cfg.prompt_lens:
        for temp in cfg.temperatures:
            prompt = build_prompt(plen, 0, req_id, cfg.seed, shared_prefix)
            want_text = cfg.repeat_parity and temp == 0.0
            t0 = time.monotonic()
            trace = send_chat_stream(cfg, 0, req_id, prompt, plen, temp, capture_text=want_text)
            cell_wall = time.monotonic() - t0
            traces.append(trace)
            cell = summarize_traces([trace], cell_wall)
            cell["prompt_len"] = plen
            cell["temperature"] = temp
            cell["error"] = trace.error
            cells.append(cell)
            if want_text and (shortest_t0 is None or plen < shortest_t0[0]):
                shortest_t0 = (plen, prompt, trace)
            req_id += 1
    detail: dict[str, Any] = {"cells": cells}
    if cfg.repeat_parity and shortest_t0 is not None:
        plen, prompt, first = shortest_t0
        if first.http_status == 200 and not first.error and not first.timed_out:
            t0 = time.monotonic()
            second = send_chat_stream(cfg, 0, req_id, prompt, plen, 0.0, capture_text=True)
            rep_wall = time.monotonic() - t0
            traces.append(second)
            matched = (
                second.http_status == 200
                and not second.error
                and not second.timed_out
                and first.output_text == second.output_text
            )
            detail["repeat_determinism"] = {
                "checked": True,
                "prompt_len": plen,
                "temperature": 0.0,
                "matched": matched,
                "first_len_chars": len(first.output_text),
                "second_len_chars": len(second.output_text),
                "first_sha256": hashlib.sha256(first.output_text.encode("utf-8")).hexdigest()[:16],
                "second_sha256": hashlib.sha256(second.output_text.encode("utf-8")).hexdigest()[:16],
                "wall_s": round(rep_wall, 4),
                "error": second.error,
            }
        else:
            detail["repeat_determinism"] = {
                "checked": False,
                "prompt_len": plen,
                "temperature": 0.0,
                "skipped_reason": "initial_request_failed",
            }
    return traces, detail


def _pick_prompt_len(cfg: RunConfig, rng: random.Random) -> int:
    """Select a prompt length uniformly within [min_prompt_len, max_prompt_len]."""
    lo = min(cfg.min_prompt_len, cfg.max_prompt_len)
    hi = max(cfg.min_prompt_len, cfg.max_prompt_len)
    return lo if lo == hi else rng.randint(lo, hi)


def run_b8(cfg: RunConfig, shared_prefix: str) -> tuple[list[RequestTrace], dict[str, Any]]:
    """Run staggered concurrent mixed read+write lanes."""
    traces: list[RequestTrace] = []
    lock = threading.Lock()
    temp = cfg.temperatures[0] if cfg.temperatures else 1.0
    t_origin = time.monotonic()
    deadline = t_origin + cfg.duration_s if cfg.duration_s > 0 else None

    def worker(lane_id: int) -> None:
        rng = random.Random(cfg.seed + lane_id * 7919)
        if cfg.stagger_s > 0 and lane_id > 0:
            time.sleep(cfg.stagger_s * lane_id)
        req_id = 0
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                break
            if deadline is None and req_id >= cfg.requests_per_lane:
                break
            plen = _pick_prompt_len(cfg, rng)
            prompt = build_prompt(plen, lane_id, req_id, cfg.seed, shared_prefix)
            tr = send_chat_stream(cfg, lane_id, req_id, prompt, plen, temp)
            with lock:
                traces.append(tr)
            req_id += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(cfg.concurrency)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    return traces, {"concurrency": cfg.concurrency, "stagger_s": cfg.stagger_s, "temperature": temp}


class DrainCoordinator:
    """Coordinates dynamic target concurrency across soak worker threads."""

    def __init__(self, initial_target: int, t_origin: float) -> None:
        self._cond = threading.Condition()
        self.target = initial_target
        self.inflight = 0
        self.stop = False
        self.t_origin = t_origin
        self.phases: list[PhaseRecord] = [PhaseRecord(0, initial_target, 0.0)]

    def wait_slot(self, lane_id: int) -> bool:
        """Wait until this lane is permitted to launch; return False when stopped."""
        with self._cond:
            while not self.stop and lane_id >= self.target:
                self._cond.wait(timeout=0.05)
            if self.stop:
                return False
            self.inflight += 1
            cur = self.phases[-1]
            if self.inflight > cur.peak_inflight:
                cur.peak_inflight = self.inflight
            return True

    def release_slot(self) -> None:
        """Record completion of one in-flight request."""
        with self._cond:
            self.inflight = max(0, self.inflight - 1)
            self.phases[-1].completed += 1
            self._cond.notify_all()

    def set_target(self, new_target: int) -> None:
        """Transition to the next drain-tail concurrency level."""
        now_s = time.monotonic() - self.t_origin
        with self._cond:
            prev = self.phases[-1]
            prev.end_s = round(now_s, 4)
            prev.end_inflight = self.inflight
            self.target = new_target
            self.phases.append(
                PhaseRecord(
                    index=len(self.phases),
                    target=new_target,
                    start_s=round(now_s, 4),
                    peak_inflight=self.inflight,
                )
            )
            self._cond.notify_all()

    def finish(self) -> None:
        """Signal all waiting workers to exit and close the final phase."""
        now_s = time.monotonic() - self.t_origin
        with self._cond:
            self.stop = True
            prev = self.phases[-1]
            prev.end_s = round(now_s, 4)
            prev.end_inflight = self.inflight
            self._cond.notify_all()


def run_soak(cfg: RunConfig, shared_prefix: str) -> tuple[list[RequestTrace], dict[str, Any]]:
    """Run timed continuous soak with explicit drain-tail concurrency cycles."""
    levels = cfg.cycle_levels
    max_conc = max(cfg.concurrency, max(levels))
    phase_s = cfg.phase_s if cfg.phase_s > 0 else max(0.05, cfg.duration_s / max(len(levels) + 1, 2))
    temp = cfg.temperatures[0] if cfg.temperatures else 1.0
    t_origin = time.monotonic()
    coord = DrainCoordinator(levels[0], t_origin)
    traces: list[RequestTrace] = []
    trace_lock = threading.Lock()

    def worker(lane_id: int) -> None:
        rng = random.Random(cfg.seed + lane_id * 104729)
        req_id = 0
        while coord.wait_slot(lane_id):
            plen = _pick_prompt_len(cfg, rng)
            prompt = build_prompt(plen, lane_id, req_id, cfg.seed, shared_prefix)
            tr = send_chat_stream(cfg, lane_id, req_id, prompt, plen, temp)
            with trace_lock:
                traces.append(tr)
            coord.release_slot()
            req_id += 1

    threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(max_conc)]
    for th in threads:
        th.start()
    step_idx = 0
    while True:
        elapsed = time.monotonic() - t_origin
        if elapsed >= cfg.duration_s:
            break
        next_switch = (step_idx + 1) * phase_s
        sleep_s = min(next_switch, cfg.duration_s) - elapsed
        if sleep_s > 0:
            time.sleep(sleep_s)
        if time.monotonic() - t_origin >= cfg.duration_s:
            break
        step_idx += 1
        coord.set_target(levels[step_idx % len(levels)])
    coord.finish()
    for th in threads:
        th.join()
    return traces, {
        "cycle_levels": list(levels),
        "phase_s": round(phase_s, 4),
        "cycle_events": [dataclasses.asdict(p) for p in coord.phases],
    }


def evaluate_gates(
    cfg: RunConfig,
    summary: dict[str, Any],
    metrics_delta: dict[str, float],
    metrics_errors: list[str],
    guard_failures: list[str],
    detail: dict[str, Any] | None = None,
) -> list[str]:
    """Evaluate pass/fail release gates; return list of failure reasons."""
    failures: list[str] = []
    if summary["http_5xx"] > 0:
        failures.append(f"http_5xx={summary['http_5xx']}")
    if summary["timeouts"] > 0:
        failures.append(f"timeouts={summary['timeouts']}")
    if summary["requests_error"] > 0 and summary["http_5xx"] == 0 and summary["timeouts"] == 0:
        failures.append(f"requests_error={summary['requests_error']}")
    if summary["oom_indicators"] > 0:
        failures.append(f"oom_indicators={summary['oom_indicators']}")
    if metrics_delta.get("oom_metric_delta", 0.0) > 0:
        failures.append(f"oom_metric_delta={metrics_delta['oom_metric_delta']}")
    if metrics_delta.get("scal_evictions_delta", 0.0) > 0:
        failures.append(f"scal_evictions_delta={metrics_delta['scal_evictions_delta']}")
    if metrics_delta.get("fallback_count_delta", 0.0) > 0:
        failures.append(f"fallback_count_delta={metrics_delta['fallback_count_delta']}")
    if cfg.require_metrics and metrics_errors:
        failures.extend(f"metrics_error: {e}" for e in metrics_errors)
    if detail:
        rep = detail.get("repeat_determinism")
        if isinstance(rep, dict) and rep.get("checked") and not rep.get("matched") and not rep.get("error"):
            failures.append(
                f"parity_repeat_mismatch(prompt_len={rep.get('prompt_len')},"
                f"first={rep.get('first_sha256')},second={rep.get('second_sha256')})"
            )
    failures.extend(guard_failures)
    return failures


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    ap = argparse.ArgumentParser(description="Real-load streaming SSE harness for DeepSeek-V4.1-Flash-1214.")
    ap.add_argument("--mode", choices=("parity", "b8", "b23-soak", "quick-180s"), required=True)
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL, help=f"Server base URL (default: {DEFAULT_BASE_URL})")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"Model ID (default: {DEFAULT_MODEL})")
    ap.add_argument("--api-key", default=os.environ.get("BANZ_API_KEY", ""), help="Optional API key (or BANZ_API_KEY)")
    ap.add_argument("--out", default="", help="Optional path to write JSON report")
    ap.add_argument("--prompt-lens", default="2048,32768,100000", help="Comma-separated prompt lengths for parity")
    ap.add_argument("--temperatures", default="", help="Comma-separated temperatures (default: 0,1 for parity; 1.0 else)")
    ap.add_argument("--min-prompt-len", type=int, default=44000, help="Min prompt tokens for b8/soak (default: 44000)")
    ap.add_argument("--max-prompt-len", type=int, default=100000, help="Max prompt tokens for b8/soak (default: 100000)")
    ap.add_argument("--shared-prefix-tokens", type=int, default=0, help="Shared prefix tokens across lanes (default: 0)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max decode tokens per request (default: 128)")
    ap.add_argument("--concurrency", type=int, default=0, help="Worker count (default: 1 parity, 8 b8/quick, 23 soak)")
    ap.add_argument("--requests-per-lane", type=int, default=2, help="Requests per lane in b8 mode when duration=0")
    ap.add_argument("--stagger-s", type=float, default=2.0, help="Per-lane launch stagger in seconds for b8 mode")
    ap.add_argument("--duration-s", type=float, default=-1.0, help="Duration seconds (900 soak, 180 quick-180s, 0 b8)")
    ap.add_argument("--cycle-levels", default="", help="Comma-separated drain-tail levels (default: 23,16,8,1)")
    ap.add_argument("--phase-s", type=float, default=0.0, help="Seconds per drain-tail phase (0 = auto)")
    ap.add_argument("--timeout-s", type=float, default=300.0, help="Per-request HTTP/read timeout seconds")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42)")
    ap.add_argument("--check-host-guards", action="store_true", help="Check Card 6 StartedAt and hl-smi ECC pre/post")
    ap.add_argument(
        "--card6-container", default="",
        help="Override Card-6 container name to guard (default: auto-discover)",
    )
    ap.add_argument("--no-require-metrics", action="store_true", help="Do not fail gate if /metrics is unreachable")
    ap.add_argument("--fallback-metric", default="", help="Override /metrics counter name for fallback_count")
    ap.add_argument("--scal-eviction-metric", default="", help="Override /metrics counter name for scal_evictions")
    ap.add_argument(
        "--repeat-parity", action=argparse.BooleanOptionalAction, default=True,
        help="Repeat the shortest T=0 parity prompt to verify identical token text (default: on)",
    )
    return ap


def parse_config(argv: list[str] | None = None) -> RunConfig:
    """Parse CLI arguments into a validated RunConfig."""
    ns = build_parser().parse_args(argv)
    plens = tuple(int(x.strip()) for x in ns.prompt_lens.split(",") if x.strip())
    if not plens or any(v < 1 for v in plens):
        raise SystemExit("--prompt-lens must contain positive integers")
    if ns.temperatures.strip():
        temps = tuple(float(x.strip()) for x in ns.temperatures.split(",") if x.strip())
    else:
        temps = (0.0, 1.0) if ns.mode == "parity" else (1.0,)
    default_conc = {"parity": 1, "b8": 8, "b23-soak": 23, "quick-180s": 8}[ns.mode]
    conc = ns.concurrency if ns.concurrency > 0 else default_conc
    default_dur = {"parity": 0.0, "b8": 0.0, "b23-soak": 900.0, "quick-180s": 180.0}[ns.mode]
    dur = ns.duration_s if ns.duration_s >= 0.0 else default_dur
    levels = build_cycle_levels(conc, ns.cycle_levels)
    require_metrics = (ns.mode in ("b23-soak", "quick-180s")) and not ns.no_require_metrics
    return RunConfig(
        mode=ns.mode, base_url=ns.base_url.rstrip("/"), model=ns.model, api_key=ns.api_key,
        out_path=ns.out, prompt_lens=plens, temperatures=temps, min_prompt_len=ns.min_prompt_len,
        max_prompt_len=ns.max_prompt_len, shared_prefix_tokens=ns.shared_prefix_tokens,
        max_tokens=ns.max_tokens, concurrency=conc, requests_per_lane=ns.requests_per_lane,
        stagger_s=ns.stagger_s, duration_s=dur, cycle_levels=levels, phase_s=ns.phase_s,
        timeout_s=ns.timeout_s, seed=ns.seed, check_host_guards=ns.check_host_guards,
        require_metrics=require_metrics, fallback_metric=ns.fallback_metric,
        scal_eviction_metric=ns.scal_eviction_metric, card6_container=ns.card6_container,
        repeat_parity=ns.repeat_parity,
    )


def _execute_mode(cfg: RunConfig, shared_prefix: str) -> tuple[list[RequestTrace], dict[str, Any]]:
    """Dispatch execution to the requested benchmark mode."""
    if cfg.mode == "parity":
        return run_parity(cfg, shared_prefix)
    if cfg.mode == "b8":
        return run_b8(cfg, shared_prefix)
    return run_soak(cfg, shared_prefix)


def _print_summary(report: dict[str, Any]) -> None:
    """Print a compact terminal summary of the completed benchmark."""
    s = report["summary"]
    md = report["metrics_delta"]
    verdict = "PASS" if report["gate_passed"] else "FAIL"
    print(
        f"[{report['mode']}] verdict={verdict} tag={report['tag']} "
        f"ok={s['requests_ok']}/{s['requests_total']} err={s['requests_error']} "
        f"written={s['written_tok_s']} tok/s wwr={s['writing_while_reading_tok_s']} tok/s "
        f"prefill={s['prefill_tok_s']} tok/s"
    )
    print(
        f"  ttft_ms p50={s['ttft_p50_ms']} p95={s['ttft_p95_ms']} p99={s['ttft_p99_ms']} | "
        f"tpot_ms p50={s['tpot_p50_ms']} p95={s['tpot_p95_ms']} p99={s['tpot_p99_ms']} | "
        f"fb_delta={md['fallback_count_delta']} scal_evict_delta={md['scal_evictions_delta']}"
    )
    if report["gate_failures"]:
        print(f"  gate_failures={', '.join(report['gate_failures'])}")


def run_benchmark(cfg: RunConfig) -> dict[str, Any]:
    """Run the configured benchmark, scrape metrics, evaluate gates, and return report."""
    is_quick = cfg.mode == "quick-180s"
    if is_quick:
        print("=" * 72, flush=True)
        print("NOT_A_RELEASE_GATE: dev-only quick-180s sanity run (do not use for promotion)", flush=True)
        print("=" * 72, flush=True)
    shared_prefix = build_shared_prefix(cfg.shared_prefix_tokens, cfg.seed)
    guard_before = capture_host_guards(cfg.card6_container) if cfg.check_host_guards else None
    m_before, err_before = scrape_metrics(cfg.base_url, cfg.api_key, cfg.timeout_s)
    t0 = time.monotonic()
    traces, detail = _execute_mode(cfg, shared_prefix)
    wall_s = time.monotonic() - t0
    m_after, err_after = scrape_metrics(cfg.base_url, cfg.api_key, cfg.timeout_s)
    guard_after = capture_host_guards(cfg.card6_container) if cfg.check_host_guards else None
    metrics_errors = [e for e in (err_before, err_after) if e]
    metrics_delta = compute_metrics_delta(m_before, m_after, cfg.fallback_metric, cfg.scal_eviction_metric)
    guard_failures = (
        compare_host_guards(guard_before, guard_after, cfg.card6_container)
        if guard_before and guard_after
        else []
    )
    summary = summarize_traces(traces, wall_s)
    failures = evaluate_gates(cfg, summary, metrics_delta, metrics_errors, guard_failures, detail)
    tag = "NOT_A_RELEASE_GATE" if is_quick else {"parity": "PARITY", "b8": "B8_MIXED", "b23-soak": "SOAK_GATE"}[cfg.mode]
    report: dict[str, Any] = {
        "mode": cfg.mode,
        "base_url": cfg.base_url,
        "model": cfg.model,
        "release_gate": not is_quick,
        "tag": tag,
        "gate_passed": len(failures) == 0,
        "gate_failures": failures,
        "summary": summary,
        "metrics_delta": metrics_delta,
        "metrics_errors": metrics_errors,
        "detail": detail,
        "errors_sample": [t.error for t in traces if t.error][:20],
    }
    if cfg.out_path:
        parent = os.path.dirname(os.path.abspath(cfg.out_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(cfg.out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2, sort_keys=True)
            fh.write("\n")
    _print_summary(report)
    return report


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning 0 on gate pass, 1 on gate fail."""
    cfg = parse_config(argv)
    report = run_benchmark(cfg)
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
