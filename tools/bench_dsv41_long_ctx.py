#!/usr/bin/env python3
"""Long-context parity and throughput benchmark for banz_dsv41_runner --serve-stdio.

Drives protocol v1 or v2 JSONL over stdio against golden prompts (such as long2k)
and optional deterministic synthetic context lengths. Pure Python 3.12+ stdlib.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import queue
import re
import shlex
import subprocess
import sys
import threading
import time
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = 1
FORBIDDEN_MODULE = 6
MODULE_ENV_KEYS: tuple[str, ...] = (
    "HABANA_VISIBLE_MODULES",
    "BANZ_ALLOWED_MODULES",
    "HL_VISIBLE_MODULES",
)
DEFAULT_GOLDEN_DIR = "/mnt/data1/dsv41_golden/long2k"
DEFAULT_SYNTH_MAX_TOKENS = 16
DEFAULT_VOCAB_SIZE = 128000
SPECIAL_IDS: frozenset[int] = frozenset({0, 1, 128821, 128822})

_RE_STATS_FB = re.compile(r"\[STATS\]\s+(\S+)\s+.*?\bfallback_count=(\d+)")
_RE_TIMING = re.compile(
    r"\[TIMING\]\s+id=(\d+)\s+prefill_ms=([0-9.]+)\s+decode_ms=([0-9.]+)"
    r"\s+step_ms=([0-9.]+)(?:\s+fallback_count=(\d+))?"
)


class RefusedError(RuntimeError):
    """Raised when safety guards or CLI contracts refuse execution (exit 2)."""


@dataclass(frozen=True)
class BenchCase:
    name: str
    kind: str
    prompt_ids: list[int]
    max_tokens: int
    expected_tokens: list[int] | None = None


@dataclass
class CaseResult:
    name: str
    kind: str
    prompt_tokens: int
    max_tokens: int
    output_tokens: int = 0
    generated_tokens: list[int] = field(default_factory=list)
    finish_reason: str = ""
    ttft_s: float = 0.0
    prefill_tok_s: float = 0.0
    decode_tok_s: float = 0.0
    step_ms: float = 0.0
    free_hbm_gib: float | None = None
    fallback_count: int = 0
    fallback_count_total: int = 0
    expected_tokens: list[int] | None = None
    parity_ok: bool | None = None
    first_mismatch_idx: int | None = None
    error: str = ""
    ok: bool = False


def parse_module_list(raw: str, source: str) -> list[int]:
    """Parse a comma-separated module list and refuse module 6 or bad entries."""
    items = [part.strip() for part in raw.split(",") if part.strip()]
    modules: list[int] = []
    for item in items:
        try:
            mod = int(item, 10)
        except ValueError as exc:
            raise RefusedError(f"invalid module '{item}' in {source}") from exc
        if mod < 0 or mod > 7:
            raise RefusedError(f"module {mod} out of range 0..7 in {source}")
        if mod == FORBIDDEN_MODULE:
            raise RefusedError(f"module 6 is forbidden ({source}={raw!r})")
        modules.append(mod)
    return modules


def extract_cmd_modules(argv: Sequence[str]) -> list[str]:
    """Return any --modules values embedded inside a command argv."""
    found: list[str] = []
    idx = 0
    while idx < len(argv):
        tok = argv[idx]
        if tok == "--modules" and idx + 1 < len(argv):
            found.append(argv[idx + 1])
            idx += 2
            continue
        if tok.startswith("--modules="):
            found.append(tok.split("=", 1)[1])
        idx += 1
    return found


def guard_modules(
    modules_arg: str,
    env: Mapping[str, str],
    cmd_argv: Sequence[str] = (),
) -> list[int]:
    """Validate CLI, environment, and runner command against module 6."""
    parsed = parse_module_list(modules_arg, "--modules") if modules_arg else []
    for key in MODULE_ENV_KEYS:
        val = env.get(key, "")
        if val.strip():
            parse_module_list(val, f"env {key}")
    for embedded in extract_cmd_modules(cmd_argv):
        parse_module_list(embedded, "--runner-cmd --modules")
    return parsed


def parse_int_csv(raw: str, label: str) -> list[int]:
    """Parse a comma-separated list of positive integers."""
    if not raw.strip():
        return []
    out: list[int] = []
    for part in raw.split(","):
        text = part.strip()
        if not text:
            continue
        try:
            val = int(text, 10)
        except ValueError as exc:
            raise RefusedError(f"invalid integer '{text}' in {label}") from exc
        if val < 0:
            raise RefusedError(f"negative integer {val} in {label}")
        out.append(val)
    return out


def load_manifest_generated(
    manifest_path: Path | None, case_name: str
) -> list[int] | None:
    """Read expected greedy generated tokens for case_name from manifest.json."""
    if manifest_path is None or not manifest_path.is_file():
        return None
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    prompts = data.get("prompts", {})
    entry = prompts.get(case_name)
    if not isinstance(entry, dict) or "generated" not in entry:
        return None
    return [int(t) for t in entry["generated"]]


def load_golden_case(
    golden_dir: Path,
    case_name: str,
    manifest_override: Path | None,
    tokens_override: list[int] | None,
    max_tokens_arg: int,
) -> BenchCase:
    """Load prompt tokens and optional golden outputs from a golden folder."""
    if (golden_dir / "prompt.json").is_file():
        prompt_path = golden_dir / "prompt.json"
        resolved_name = golden_dir.name
        manifest_path = manifest_override or (golden_dir.parent / "manifest.json")
    else:
        prompt_path = golden_dir / case_name / "prompt.json"
        resolved_name = case_name
        manifest_path = manifest_override or (golden_dir / "manifest.json")
    if not prompt_path.is_file():
        raise RefusedError(f"golden prompt file not found: {prompt_path}")
    payload = json.loads(prompt_path.read_text(encoding="utf-8"))
    raw_tokens = payload.get("tokens")
    if not isinstance(raw_tokens, list) or not raw_tokens:
        raise RefusedError(f"golden prompt lacks non-empty 'tokens': {prompt_path}")
    prompt_ids = [int(t) for t in raw_tokens]
    expected = (
        list(tokens_override)
        if tokens_override is not None
        else load_manifest_generated(manifest_path, resolved_name)
    )
    if max_tokens_arg > 0:
        max_toks = max_tokens_arg
    elif expected:
        max_toks = len(expected)
    else:
        max_toks = DEFAULT_SYNTH_MAX_TOKENS
    return BenchCase(
        name=f"golden:{resolved_name}",
        kind="golden",
        prompt_ids=prompt_ids,
        max_tokens=max_toks,
        expected_tokens=expected,
    )


def make_synth_tokens(length: int, seed: int, vocab_size: int) -> list[int]:
    """Generate deterministic non-EOS token IDs of the requested length."""
    if length <= 0:
        raise RefusedError(f"synthetic length must be positive, got {length}")
    usable = max(64, min(vocab_size, 128000) - 16)
    out = [0]
    state = (seed * 1103515245 + 12345 + length) & 0x7FFFFFFF
    while len(out) < length:
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        tok = 16 + (state % usable)
        if tok in SPECIAL_IDS:
            tok = 2
        out.append(tok)
    return out


def build_cases(args: argparse.Namespace) -> list[BenchCase]:
    """Assemble ordered golden and synthetic benchmark cases from CLI args."""
    cases: list[BenchCase] = []
    override = (
        parse_int_csv(args.golden_tokens, "--golden-tokens")
        if args.golden_tokens is not None
        else None
    )
    manifest = Path(args.manifest) if args.manifest else None
    if not args.no_golden:
        cases.append(
            load_golden_case(
                Path(args.golden_dir),
                args.golden_case,
                manifest,
                override,
                args.max_tokens,
            )
        )
    for length in parse_int_csv(args.synth_lengths, "--synth-lengths"):
        if length == 0:
            raise RefusedError("synthetic length must be >= 1")
        max_toks = args.max_tokens if args.max_tokens > 0 else DEFAULT_SYNTH_MAX_TOKENS
        cases.append(
            BenchCase(
                name=f"synth:{length}",
                kind="synthetic",
                prompt_ids=make_synth_tokens(length, args.synth_seed, args.vocab_size),
                max_tokens=max_toks,
                expected_tokens=None,
            )
        )
    if not cases:
        raise RefusedError("no benchmark cases selected (enable golden or --synth-lengths)")
    return cases


def build_runner_argv(args: argparse.Namespace) -> list[str]:
    """Construct the subprocess command list for banz_dsv41_runner."""
    if args.runner_cmd:
        argv = shlex.split(args.runner_cmd)
        if not argv:
            raise RefusedError("--runner-cmd is empty")
        if "--serve-stdio" not in argv:
            argv.append("--serve-stdio")
        return argv
    argv = [args.runner_bin]
    pairs = (
        ("--tp", args.tp),
        ("--modules", args.modules),
        ("--pack-dir", args.pack_dir),
        ("--model-spec", args.model_spec),
        ("--tpc-dir", args.tpc_dir),
        ("--kv-tokens", args.kv_tokens),
        ("--max-seqs", args.max_seqs),
        ("--max-positions", args.max_positions),
        ("--prefill-budget-tokens", args.prefill_budget_tokens),
        ("--indexer-on-card", args.indexer_on_card),
        ("--engram-tables", args.engram_tables),
        ("--engram-table", args.engram_table),
    )
    for flag, val in pairs:
        if val is not None and str(val) != "":
            argv.extend([flag, str(val)])
    argv.extend(args.extra_arg)
    argv.append("--serve-stdio")
    return argv


def build_child_env(args: argparse.Namespace, base_env: Mapping[str, str]) -> dict[str, str]:
    """Prepare child environment after module-6 validation."""
    env = dict(base_env)
    for item in args.env:
        if "=" not in item:
            raise RefusedError(f"--env entry must be KEY=VALUE, got {item!r}")
        key, val = item.split("=", 1)
        env[key] = val
    guard_modules(args.modules, env, build_runner_argv(args))
    if args.modules:
        env["BANZ_ALLOWED_MODULES"] = args.modules
        env["HABANA_VISIBLE_MODULES"] = args.modules
    env["BANZ_RUNNER_TIMING"] = "1"
    if args.protocol == "v2":
        env["BANZ_DSV41_PROTO_V2"] = "1"
    return env


class StderrTracker:
    """Thread-safe parser for runner [STATS] and [TIMING] stderr lines."""

    def __init__(self, echo: bool = False) -> None:
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._echo = echo
        self.fallback_total = 0
        self.stats_events = 0
        self.timings: dict[int, dict[str, float]] = {}

    def feed(self, line: str) -> None:
        if self._echo:
            sys.stderr.write(f"[runner] {line}")
            sys.stderr.flush()
        with self._cv:
            m_fb = _RE_STATS_FB.search(line)
            if m_fb:
                self.fallback_total = int(m_fb.group(2))
                if m_fb.group(1) == "request":
                    self.stats_events += 1
                self._cv.notify_all()
            m_tm = _RE_TIMING.search(line)
            if m_tm:
                req_id = int(m_tm.group(1))
                entry: dict[str, float] = {
                    "prefill_ms": float(m_tm.group(2)),
                    "decode_ms": float(m_tm.group(3)),
                    "step_ms": float(m_tm.group(4)),
                }
                if m_tm.group(5) is not None:
                    fb = int(m_tm.group(5))
                    entry["fallback_count"] = float(fb)
                    self.fallback_total = max(self.fallback_total, fb)
                self.timings[req_id] = entry
                self._cv.notify_all()

    def snapshot(self) -> tuple[int, int]:
        with self._lock:
            return self.fallback_total, self.stats_events

    def wait_request_stats(
        self, req_id: int, prev_events: int, timeout_s: float
    ) -> tuple[int, dict[str, float] | None]:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while self.stats_events <= prev_events:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cv.wait(timeout=rem)
            return self.fallback_total, self.timings.get(req_id)


class StdioRunnerClient:
    """Line-oriented JSONL client for banz_dsv41_runner --serve-stdio."""

    def __init__(
        self,
        argv: Sequence[str],
        env: Mapping[str, str],
        echo_stderr: bool = False,
    ) -> None:
        cmd = [str(a) for a in argv]
        if not cmd:
            raise ValueError("runner argv must not be empty")
        self._proc = subprocess.Popen(
            [cmd[0], *cmd[1:]],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=dict(env),
        )
        self._stdout_q: queue.Queue[str | None] = queue.Queue()
        self.stderr = StderrTracker(echo=echo_stderr)
        self._t_out = threading.Thread(target=self._read_stdout, daemon=True)
        self._t_err = threading.Thread(target=self._read_stderr, daemon=True)
        self._t_out.start()
        self._t_err.start()

    def _read_stdout(self) -> None:
        assert self._proc.stdout is not None
        for line in self._proc.stdout:
            self._stdout_q.put(line)
        self._stdout_q.put(None)

    def _read_stderr(self) -> None:
        assert self._proc.stderr is not None
        for line in self._proc.stderr:
            self.stderr.feed(line)

    def send(self, payload: Mapping[str, Any]) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()

    def recv_frame(self, timeout_s: float) -> dict[str, Any] | None:
        try:
            raw = self._stdout_q.get(timeout=timeout_s)
        except queue.Empty as exc:
            raise TimeoutError(f"timed out after {timeout_s:.1f}s waiting for frame") from exc
        if raw is None:
            return None
        text = raw.strip()
        if not text:
            return {}
        return json.loads(text)

    def wait_ready(self, timeout_s: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("timed out waiting for runner ready event")
            frame = self.recv_frame(rem)
            if frame is None:
                rc = self._proc.poll()
                raise RuntimeError(f"runner exited before ready (rc={rc})")
            event = frame.get("event")
            if event == "ready":
                return frame
            if event == "error":
                raise RuntimeError(f"runner startup error: {frame.get('error', '')}")

    def close(self, timeout_s: float = 10.0) -> None:
        try:
            if self._proc.stdin and not self._proc.stdin.closed:
                if self._proc.poll() is None:
                    self.send({"cmd": "shutdown"})
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        self._t_out.join(timeout=1.0)
        self._t_err.join(timeout=1.0)
        for stream in (self._proc.stdout, self._proc.stderr):
            try:
                if stream is not None and not stream.closed:
                    stream.close()
            except OSError:
                pass


def resolve_protocol(requested: str, ready: Mapping[str, Any]) -> int:
    """Resolve effective stdio protocol version (1 or 2)."""
    if requested == "v1":
        return 1
    if requested == "v2":
        return 2
    return 2 if int(ready.get("protocol_version", 1)) >= 2 else 1


def build_request(case: BenchCase, req_id: int, protocol: int) -> dict[str, Any]:
    """Build a greedy v1 generate or v2 enqueue command frame."""
    base: dict[str, Any] = {
        "id": req_id,
        "prompt_ids": case.prompt_ids,
        "max_tokens": case.max_tokens,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
    }
    if protocol >= 2:
        base["cmd"] = "enqueue"
        base["req_id"] = req_id
    else:
        base["cmd"] = "generate"
    return base


def extract_free_hbm_gib(stats: Mapping[str, Any]) -> float | None:
    """Read free_hbm_gib from a terminal stats object."""
    if "free_hbm_gib" in stats and stats["free_hbm_gib"] is not None:
        return float(stats["free_hbm_gib"])
    if "free_hbm_bytes" in stats and stats["free_hbm_bytes"] is not None:
        return float(stats["free_hbm_bytes"]) / float(1 << 30)
    return None


def compare_golden(
    generated: Sequence[int], expected: Sequence[int] | None, max_tokens: int
) -> tuple[bool | None, int | None]:
    """Compare generated tokens against the expected golden prefix."""
    if expected is None:
        return None, None
    target = list(expected[:max_tokens]) if max_tokens > 0 else list(expected)
    for idx, exp_tok in enumerate(target):
        if idx >= len(generated) or generated[idx] != exp_tok:
            return False, idx
    return True, None


def populate_metrics(
    res: CaseResult,
    stats: Mapping[str, Any],
    timing: Mapping[str, float] | None,
    t_send: float,
    t_first: float | None,
    t_done: float,
) -> None:
    """Fill timing, throughput, and HBM fields from runner stats or wall clock."""
    ttft_ms = float(stats.get("ttft_ms", 0.0) or 0.0)
    if ttft_ms > 0.0:
        res.ttft_s = ttft_ms / 1000.0
    elif t_first is not None:
        res.ttft_s = max(0.0, t_first - t_send)
    else:
        res.ttft_s = max(0.0, t_done - t_send)
    if res.ttft_s > 0.0:
        res.prefill_tok_s = res.prompt_tokens / res.ttft_s

    step_ms = float(stats.get("step_ms", 0.0) or 0.0)
    if step_ms <= 0.0 and timing is not None:
        step_ms = float(timing.get("step_ms", 0.0) or 0.0)
    if step_ms <= 0.0 and t_first is not None and len(res.generated_tokens) > 1:
        step_ms = max(0.0, (t_done - t_first) * 1000.0) / float(len(res.generated_tokens) - 1)
    res.step_ms = step_ms

    dec_tps = float(stats.get("decode_tok_s", 0.0) or 0.0)
    if dec_tps <= 0.0 and step_ms > 0.0:
        dec_tps = 1000.0 / step_ms
    res.decode_tok_s = dec_tps
    res.free_hbm_gib = extract_free_hbm_gib(stats)


def _collect_response(
    client: StdioRunnerClient, res: CaseResult, req_id: int, deadline: float, timeout_s: float
) -> tuple[dict[str, Any], float | None, float | None]:
    """Read frames for req_id until done, error, EOF, or timeout."""
    t_first: float | None = None
    stats: dict[str, Any] = {}
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            res.error = f"request {req_id} timed out after {timeout_s:.1f}s"
            return stats, t_first, None
        try:
            frame = client.recv_frame(rem)
        except TimeoutError:
            res.error = f"request {req_id} timed out after {timeout_s:.1f}s"
            return stats, t_first, None
        if frame is None:
            res.error = f"runner exited mid-request {req_id}"
            return stats, t_first, None
        if not frame or frame.get("event") in ("progress", "pong", "loading"):
            continue
        fid = frame.get("req_id", frame.get("id"))
        if fid != req_id:
            if frame.get("event") == "error" and fid in (None, 0):
                res.error = str(frame.get("error", "runner command error"))
                return stats, t_first, None
            continue
        if "tok" in frame and frame["tok"] is not None:
            t_first = t_first if t_first is not None else time.monotonic()
            res.generated_tokens.append(int(frame["tok"]))
        if frame.get("done") or frame.get("event") in ("done", "error"):
            res.finish_reason = str(frame.get("finish_reason", ""))
            if frame.get("error"):
                res.error = str(frame["error"])
            if isinstance(frame.get("stats"), dict):
                stats = frame["stats"]
            return stats, t_first, time.monotonic()


def run_case(
    client: StdioRunnerClient,
    case: BenchCase,
    req_id: int,
    protocol: int,
    timeout_s: float,
    fail_on_fallback: bool,
) -> CaseResult:
    """Execute one benchmark case over an active stdio runner connection."""
    res = CaseResult(
        name=case.name,
        kind=case.kind,
        prompt_tokens=len(case.prompt_ids),
        max_tokens=case.max_tokens,
        expected_tokens=list(case.expected_tokens) if case.expected_tokens is not None else None,
    )
    fb_before, prev_events = client.stderr.snapshot()
    t_send = time.monotonic()
    client.send(build_request(case, req_id, protocol))
    stats, t_first, t_done = _collect_response(client, res, req_id, t_send + timeout_s, timeout_s)
    if t_done is None:
        return res
    return finalize_case(
        client, res, req_id, fb_before, prev_events, stats, t_send, t_first, t_done, fail_on_fallback
    )


def finalize_case(
    client: StdioRunnerClient,
    res: CaseResult,
    req_id: int,
    fb_before: int,
    prev_events: int,
    stats: Mapping[str, Any],
    t_send: float,
    t_first: float | None,
    t_done: float,
    fail_on_fallback: bool,
) -> CaseResult:
    """Attach stderr counters, metrics, and parity verdict to a finished case."""
    fb_after, timing = client.stderr.wait_request_stats(req_id, prev_events, 0.25)
    if "fallback_count" in stats and stats["fallback_count"] is not None:
        res.fallback_count = int(stats["fallback_count"])
        res.fallback_count_total = max(fb_after, fb_before + res.fallback_count)
    else:
        res.fallback_count_total = fb_after
        res.fallback_count = max(0, fb_after - fb_before)
    res.output_tokens = int(stats.get("output_tokens", len(res.generated_tokens)) or len(res.generated_tokens))
    populate_metrics(res, stats, timing, t_send, t_first, t_done)
    if not res.error:
        res.parity_ok, res.first_mismatch_idx = compare_golden(
            res.generated_tokens, res.expected_tokens, res.max_tokens
        )
    parity_pass = res.parity_ok is not False
    fb_pass = not (fail_on_fallback and res.fallback_count > 0)
    res.ok = (not res.error) and parity_pass and fb_pass
    return res


def summarize(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Compute aggregate report summary across all completed cases."""
    passed = sum(1 for r in results if r.ok)
    parity_checked = sum(1 for r in results if r.parity_ok is not None)
    parity_passed = sum(1 for r in results if r.parity_ok is True)
    hbms = [r.free_hbm_gib for r in results if r.free_hbm_gib is not None]
    return {
        "total": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "parity_checked": parity_checked,
        "parity_passed": parity_passed,
        "total_fallbacks": sum(r.fallback_count for r in results),
        "min_free_hbm_gib": round(min(hbms), 3) if hbms else None,
        "all_ok": passed == len(results) and len(results) > 0,
    }


def format_summary_lines(results: Sequence[CaseResult], protocol: int) -> list[str]:
    """Render a compact ASCII summary table for stdout."""
    lines = [
        f"bench_dsv41_long_ctx protocol=v{protocol}",
        "case | ctx | out | ttft_s | prefill_tok_s | decode_tok_s | step_ms | free_hbm_gib | fb | parity | status",
    ]
    for r in results:
        hbm = f"{r.free_hbm_gib:.3f}" if r.free_hbm_gib is not None else "n/a"
        parity = "PASS" if r.parity_ok is True else ("FAIL" if r.parity_ok is False else "n/a")
        status = "OK" if r.ok else f"ERR({r.error or 'check'})"
        lines.append(
            f"{r.name} | {r.prompt_tokens} | {r.output_tokens} | {r.ttft_s:.4f} | "
            f"{r.prefill_tok_s:.2f} | {r.decode_tok_s:.2f} | {r.step_ms:.3f} | "
            f"{hbm} | {r.fallback_count} | {parity} | {status}"
        )
    return lines


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    ap = argparse.ArgumentParser(
        description="Long-context parity and throughput benchmark for banz_dsv41_runner."
    )
    ap.add_argument("--runner-cmd", default="", help="Full command string for stdio runner")
    ap.add_argument("--runner-bin", default="banz_dsv41_runner", help="Runner executable path")
    ap.add_argument("--tp", type=int, default=None, help="Tensor parallel rank count")
    ap.add_argument("--modules", default="", help="Comma-separated module IDs (module 6 refused)")
    ap.add_argument("--pack-dir", default="", help="Weight pack directory")
    ap.add_argument("--model-spec", default="", help="Model graph spec JSON")
    ap.add_argument("--tpc-dir", default="", help="TPC ELF directory")
    ap.add_argument("--kv-tokens", type=int, default=None, help="KV cache token budget")
    ap.add_argument("--max-seqs", type=int, default=None, help="Max concurrent slots")
    ap.add_argument("--max-positions", type=int, default=None, help="Max sequence positions")
    ap.add_argument("--prefill-budget-tokens", type=int, default=None, help="Prefill chunk budget")
    ap.add_argument("--indexer-on-card", type=int, choices=(0, 1), default=None)
    ap.add_argument("--engram-tables", default="", help="Engram hash tables file")
    ap.add_argument("--engram-table", default="", help="Engram host table file")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra runner arg (repeatable)")
    ap.add_argument("--env", action="append", default=[], help="Extra child env KEY=VALUE")
    ap.add_argument("--protocol", choices=("auto", "v1", "v2"), default="auto")
    ap.add_argument("--golden-dir", default=DEFAULT_GOLDEN_DIR, help="Golden case or root directory")
    ap.add_argument("--golden-case", default="long2k", help="Case name if --golden-dir is root")
    ap.add_argument("--manifest", default="", help="Optional manifest.json path override")
    ap.add_argument("--golden-tokens", default=None, help="Override expected greedy token IDs (CSV)")
    ap.add_argument("--no-golden", action="store_true", help="Skip the golden prompt case")
    ap.add_argument("--synth-lengths", default="", help="CSV synthetic lengths, e.g. 512,2048,8192,32768,100000")
    ap.add_argument("--synth-seed", type=int, default=42, help="Deterministic synthetic seed")
    ap.add_argument("--vocab-size", type=int, default=DEFAULT_VOCAB_SIZE, help="Synthetic vocab cap")
    ap.add_argument("--max-tokens", type=int, default=0, help="Generated tokens per case (0=auto)")
    ap.add_argument("--startup-timeout", type=float, default=900.0, help="Seconds to wait for ready")
    ap.add_argument("--request-timeout", type=float, default=600.0, help="Seconds per request")
    ap.add_argument("--fail-on-fallback", action="store_true", help="Fail cases with fallback_count > 0")
    ap.add_argument("--echo-stderr", action="store_true", help="Forward runner stderr lines")
    ap.add_argument("--dry-run", action="store_true", help="Validate config and print plan without launching")
    ap.add_argument("--out", default="", help="Write structured JSON report to this path")
    return ap


def write_report(path_str: str, report: Mapping[str, Any]) -> None:
    """Write formatted JSON report, creating parent directories if needed."""
    if not path_str:
        return
    out_path = Path(path_str)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def execute(args: argparse.Namespace) -> int:
    """Validate inputs, drive the stdio runner, and emit summary and report."""
    argv = build_runner_argv(args)
    child_env = build_child_env(args, os.environ)
    cases = build_cases(args)
    if args.dry_run:
        plan = {
            "schema_version": SCHEMA_VERSION,
            "dry_run": True,
            "argv": argv,
            "modules": args.modules,
            "cases": [{"name": c.name, "prompt_tokens": len(c.prompt_ids), "max_tokens": c.max_tokens} for c in cases],
        }
        write_report(args.out, plan)
        print(f"DRY RUN: {len(cases)} case(s), cmd={' '.join(argv)}")
        return 0
    client = StdioRunnerClient(argv, child_env, echo_stderr=args.echo_stderr)
    try:
        ready = client.wait_ready(args.startup_timeout)
        protocol = resolve_protocol(args.protocol, ready)
        results = [
            run_case(client, case, idx + 1, protocol, args.request_timeout, args.fail_on_fallback)
            for idx, case in enumerate(cases)
        ]
    finally:
        client.close()
    summary = summarize(results)
    report = {
        "schema_version": SCHEMA_VERSION,
        "protocol_version": protocol,
        "ready_event": ready,
        "modules": args.modules,
        "cases": [asdict(r) for r in results],
        "summary": summary,
    }
    write_report(args.out, report)
    for line in format_summary_lines(results, protocol):
        print(line)
    return 0 if summary["all_ok"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 (pass), 1 (case failure), or 2 (refused)."""
    try:
        args = build_parser().parse_args(argv)
        return execute(args)
    except RefusedError as exc:
        sys.stderr.write(f"REFUSED: {exc}\n")
        return 2
    except (RuntimeError, TimeoutError, json.JSONDecodeError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
