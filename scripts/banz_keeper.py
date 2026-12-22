#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Supervise a single Banz F1 server instance with ECC-spike fencing.

Checks HTTP /ready (gated by 1-tok golden boot check) and hl-smi uncorrected ECC
on the allowed module subset ONLY (default 4,5,6,7; never touches live Node B 0-3).
Fences immediately on any new uncorrected ECC delta instead of restart-looping.
"""
from __future__ import annotations

import argparse
import json
import shlex
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable


def _require(cond: object, msg: object = "invariant check failed") -> None:
    """Enforce a runtime invariant unconditionally (never stripped by python -O)."""
    if not cond:
        raise ValueError(str(msg))


def acquire_lock(lock_path: Path) -> object | None:
    """Acquire an exclusive non-blocking POSIX lock on lock_path."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fh = lock_path.open("a+", encoding="utf-8")
    try:
        import fcntl  # POSIX only
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError:
        return fh
    except OSError:
        fh.close()
        return None
    return fh


def query_uncorrected_ecc(allowed_modules: set[int]) -> dict[int, int]:
    """Query uncorrected aggregate ECC counters for the allowed Gaudi modules."""
    proc = subprocess.run(
        ["hl-smi", "-Q", "module_id,ecc.errors.uncorrected.aggregate.total", "-f", "csv,noheader,nounits"],
        capture_output=True, text=True, timeout=10, check=True,
    )
    out: dict[int, int] = {}
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 2:
            continue
        mod = int(parts[0])
        if mod in allowed_modules:
            out[mod] = int(parts[1])
    return out


def check_ready(url: str, timeout_s: float = 5.0) -> bool:
    """Return True iff the server readiness endpoint responds with HTTP 200."""
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def detect_ecc_spike(baseline: dict[int, int], current: dict[int, int]) -> list[tuple[int, int, int]]:
    """Return (module, baseline, current) tuples for any module with increased ECC errors."""
    spikes: list[tuple[int, int, int]] = []
    for mod, val in sorted(current.items()):
        base = baseline.get(mod, 0)
        if val > base:
            spikes.append((mod, base, val))
    return spikes


class ChildServer:
    """A server process this keeper starts and owns."""

    def __init__(self, argv: list[str]) -> None:
        self._argv = argv
        self._proc: subprocess.Popen[bytes] | None = None

    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def hands_off(self) -> bool:
        return False

    def stop(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None

    def start(self) -> None:
        self.stop()
        if not self._argv or not self._argv[0]:
            raise ValueError("ChildServer requires a non-empty command argv")
        self._proc = subprocess.Popen([self._argv[0], *self._argv[1:]])


class DockerServer:
    """A container this keeper watches. A stopped or restarting one belongs to an operator or docker: hands off."""

    def __init__(self, name: str) -> None:
        self._name = name

    def _docker(self, *args: str) -> str:
        proc = subprocess.run(["docker", *args, self._name], capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            print(json.dumps({"ts": time.time(), "event": "docker_error", "cmd": args[0],
                              "error": proc.stderr.strip()[:200]}), flush=True)
        return proc.stdout.strip()

    def alive(self) -> bool:
        return self._docker("inspect", "--format", "{{.State.Status}}") == "running"

    def hands_off(self) -> bool:
        return not self.alive()

    def stop(self) -> None:
        self._docker("stop", "-t", "20")

    def start(self) -> None:
        self._docker("restart", "-t", "20")


def counts_as_ready(server: ChildServer | DockerServer, ready_fn: Callable[[], bool], now: float,
                    boot_deadline: float) -> bool:
    """Ready, still inside its boot time, or not ours to restart."""
    if server.hands_off():
        return True
    return server.alive() and (now < boot_deadline or ready_fn())


def keeper_step(
    baseline_ecc: dict[int, int],
    ecc_fn: Callable[[], dict[int, int]],
    ready_fn: Callable[[], bool],
    restart_fn: Callable[[], None],
    fence_fn: Callable[[list[tuple[int, int, int]]], None],
    miss_count: int,
    max_misses: int,
) -> tuple[str, int]:
    """Execute one supervision poll step, fencing on ECC spike or restarting after max_misses."""
    cur_ecc = ecc_fn()
    spikes = detect_ecc_spike(baseline_ecc, cur_ecc)
    if spikes:
        fence_fn(spikes)
        return ("fenced_ecc", miss_count)
    if ready_fn():
        return ("healthy", 0)
    miss_count += 1
    if miss_count >= max_misses:
        restart_fn()
        return ("restarted", 0)
    return ("degraded", miss_count)


def self_test() -> int:
    """Run deterministic offline self-tests for healthy, degraded, restart, and ECC fence paths."""
    events: list[str] = []
    base = {4: 0, 5: 0, 6: 0, 7: 0}
    st, m = keeper_step(base, lambda: dict(base), lambda: True, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), 0, 2)
    _require(st == "healthy" and m == 0 and not events, f"healthy check failed: {st}, {m}, {events}")
    st, m = keeper_step(base, lambda: dict(base), lambda: False, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), 0, 2)
    _require(st == "degraded" and m == 1 and not events, f"degraded check failed: {st}, {m}, {events}")
    st, m = keeper_step(base, lambda: dict(base), lambda: False, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), m, 2)
    _require(st == "restarted" and m == 0 and events == ["rst"], f"restart check failed: {st}, {m}, {events}")
    bad = {4: 0, 5: 1, 6: 0, 7: 0}
    st, m = keeper_step(base, lambda: bad, lambda: True, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s[0][0]}"), 0, 2)
    _require(st == "fenced_ecc" and events == ["rst", "fence:5"], f"fence check failed: {st}, {events}")
    print("BANZ_KEEPER_SELFTEST_PASS (4/4 checks)")
    return 0


def main(argv: list[str]) -> int:
    """CLI entry point for the Banz F1 server keeper."""
    default_lock = Path.home() / ".cache" / "banz-f1" / "keeper.lock"
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ready-url", default="http://127.0.0.1:18280/ready")
    ap.add_argument("--start-cmd", help="Command string launching banz-f1-server")
    ap.add_argument("--container", help="Watch this running docker container instead of starting a command")
    ap.add_argument("--boot-grace", type=float, default=240.0, help="Seconds a restarted server gets to become ready")
    ap.add_argument("--forgive-after", type=float, default=600.0, help="Healthy seconds that reset the restart count")
    ap.add_argument("--modules", default="4,5,6,7", help="Allowed Gaudi module IDs (never 0,1,2,3 unless intended)")
    ap.add_argument("--interval", type=int, default=15)
    ap.add_argument("--max-misses", type=int, default=3)
    ap.add_argument("--max-restarts", type=int, default=5)
    ap.add_argument("--lock-file", type=Path, default=default_lock)
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if bool(args.start_cmd) == bool(args.container):
        ap.error("give exactly one of --start-cmd or --container (or --self-test)")

    start_argv = shlex.split(args.start_cmd or "")
    if not start_argv and not args.container:
        ap.error("--start-cmd parsed to an empty command")
    if args.container and args.lock_file == default_lock:
        args.lock_file = default_lock.with_name(f"keeper-{args.container}.lock")

    lock = acquire_lock(args.lock_file)
    if lock is None:
        print(json.dumps({"event": "already_running", "lock": str(args.lock_file)}), flush=True)
        return 0

    allowed = {int(x.strip()) for x in args.modules.split(",") if x.strip()}
    baseline_ecc = query_uncorrected_ecc(allowed)
    server = DockerServer(args.container) if args.container else ChildServer(start_argv)
    boot_deadline = last_restart = 0.0
    restarts = 0
    misses = 0
    stop = threading.Event()

    def _stop(_sig: int, _frm: object) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _stop)

    def _restart() -> None:
        nonlocal restarts, boot_deadline, last_restart
        restarts += 1
        backoff = min(60, 2 ** min(restarts, 6))
        print(json.dumps({"ts": time.time(), "event": "restart", "count": restarts, "backoff_s": backoff}), flush=True)
        if restarts > 1:
            stop.wait(backoff)
        if not stop.is_set():
            server.start()
            last_restart = time.monotonic()
            boot_deadline = last_restart + args.boot_grace

    def _fence(spikes: list[tuple[int, int, int]]) -> None:
        server.stop()
        print(json.dumps({"ts": time.time(), "event": "fence_ecc", "spikes": spikes}), flush=True)
        stop.set()

    if not args.container:
        _restart()
    while not stop.wait(args.interval):
        st, misses = keeper_step(
            baseline_ecc,
            lambda: query_uncorrected_ecc(allowed),
            lambda: counts_as_ready(server, lambda: check_ready(args.ready_url), time.monotonic(), boot_deadline),
            _restart,
            _fence,
            misses,
            args.max_misses,
        )
        if st == "healthy" and time.monotonic() - last_restart > args.boot_grace + args.forgive_after:
            restarts = 0
        print(json.dumps({"ts": time.time(), "event": st, "misses": misses, "restarts": restarts}), flush=True)
        if st == "fenced_ecc":
            return 2
        if restarts >= args.max_restarts and st == "restarted":
            print(json.dumps({"ts": time.time(), "event": "max_restarts_exceeded"}), flush=True)
            server.stop()
            return 3
    if not args.container:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
