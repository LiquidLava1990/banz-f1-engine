#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Lightweight single-instance Banz F1 server keeper (follows claude_gaudi_keeper pattern).

Checks HTTP /ready (gated by 1-tok golden boot check) and hl-smi uncorrected ECC
on the allowed module subset ONLY (default 4,5,6,7; never touches live Node B 0-3).
Fences immediately on any new uncorrected ECC delta instead of restart-looping.
"""
from __future__ import annotations

import argparse
import json
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable


def acquire_lock(lock_path: Path) -> object | None:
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
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as resp:
            return resp.status == 200
    except (urllib.error.URLError, TimeoutError, OSError):
        return False


def detect_ecc_spike(baseline: dict[int, int], current: dict[int, int]) -> list[tuple[int, int, int]]:
    spikes: list[tuple[int, int, int]] = []
    for mod, val in sorted(current.items()):
        base = baseline.get(mod, 0)
        if val > base:
            spikes.append((mod, base, val))
    return spikes


def keeper_step(
    baseline_ecc: dict[int, int],
    ecc_fn: Callable[[], dict[int, int]],
    ready_fn: Callable[[], bool],
    restart_fn: Callable[[], None],
    fence_fn: Callable[[list[tuple[int, int, int]]], None],
    miss_count: int,
    max_misses: int,
) -> tuple[str, int]:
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
    events: list[str] = []
    base = {4: 0, 5: 0, 6: 0, 7: 0}
    st, m = keeper_step(base, lambda: dict(base), lambda: True, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), 0, 2)
    assert st == "healthy" and m == 0 and not events
    st, m = keeper_step(base, lambda: dict(base), lambda: False, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), 0, 2)
    assert st == "degraded" and m == 1 and not events
    st, m = keeper_step(base, lambda: dict(base), lambda: False, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s}"), m, 2)
    assert st == "restarted" and m == 0 and events == ["rst"]
    bad = {4: 0, 5: 1, 6: 0, 7: 0}
    st, m = keeper_step(base, lambda: bad, lambda: True, lambda: events.append("rst"),
                        lambda s: events.append(f"fence:{s[0][0]}"), 0, 2)
    assert st == "fenced_ecc" and events == ["rst", "fence:5"]
    print("BANZ_KEEPER_SELFTEST_PASS (4/4 checks)")
    return 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--ready-url", default="http://127.0.0.1:18280/ready")
    ap.add_argument("--start-cmd", help="Command string launching banz-f1-server")
    ap.add_argument("--modules", default="4,5,6,7", help="Allowed Gaudi module IDs (never 0,1,2,3 unless intended)")
    ap.add_argument("--interval", type=int, default=15)
    ap.add_argument("--max-misses", type=int, default=3)
    ap.add_argument("--max-restarts", type=int, default=5)
    ap.add_argument("--lock-file", type=Path, default=Path("/var/tmp/banz-f1-keeper.lock"))
    args = ap.parse_args(argv)
    if args.self_test:
        return self_test()
    if not args.start_cmd:
        ap.error("--start-cmd is required unless --self-test is set")

    lock = acquire_lock(args.lock_file)
    if lock is None:
        print(json.dumps({"event": "already_running", "lock": str(args.lock_file)}), flush=True)
        return 0

    allowed = {int(x.strip()) for x in args.modules.split(",") if x.strip()}
    baseline_ecc = query_uncorrected_ecc(allowed)
    child: subprocess.Popen[bytes] | None = None
    restarts = 0
    misses = 0
    stop = threading.Event()

    def _stop(_sig: int, _frm: object) -> None:
        stop.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, _stop)

    def _kill_child() -> None:
        nonlocal child
        if child and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
        child = None

    def _restart() -> None:
        nonlocal child, restarts
        _kill_child()
        restarts += 1
        backoff = min(60, 2 ** min(restarts, 6))
        print(json.dumps({"ts": time.time(), "event": "restart", "count": restarts, "backoff_s": backoff}), flush=True)
        if restarts > 1:
            stop.wait(backoff)
        if not stop.is_set():
            child = subprocess.Popen(args.start_cmd, shell=True)

    def _fence(spikes: list[tuple[int, int, int]]) -> None:
        _kill_child()
        print(json.dumps({"ts": time.time(), "event": "fence_ecc", "spikes": spikes}), flush=True)
        stop.set()

    _restart()
    while not stop.wait(args.interval):
        st, misses = keeper_step(
            baseline_ecc,
            lambda: query_uncorrected_ecc(allowed),
            lambda: (child is not None and child.poll() is None and check_ready(args.ready_url)),
            _restart,
            _fence,
            misses,
            args.max_misses,
        )
        print(json.dumps({"ts": time.time(), "event": st, "misses": misses, "restarts": restarts}), flush=True)
        if st == "fenced_ecc":
            return 2
        if restarts >= args.max_restarts and st == "restarted":
            print(json.dumps({"ts": time.time(), "event": "max_restarts_exceeded"}), flush=True)
            _kill_child()
            return 3
    _kill_child()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

