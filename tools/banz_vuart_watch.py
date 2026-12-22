#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Banz F1 Engine Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""24/7 Read-Only VUART Firmware & Crash Health Monitor for Intel Gaudi 2.

Clean-room pure Python standard-library monitor that observes all Gaudi 2 cards
without opening any /dev/accel* device node and without disrupting live
containers or inference workloads.

Hardware interface:
  - Discovers Intel Gaudi 2 PCIe devices under /sys/bus/pci/devices/*
    (strictly vendor 0x1da3, Gaudi 2 device IDs 0x1020 / 0x1021 only; never
    matches Gaudi 1 or Gaudi 3) and correlates read-only sysfs attributes
    under /sys/class/accel/accel*/device.
  - Maps PCIe BAR0 (resource0) strictly read-only (O_RDONLY + mmap.PROT_READ)
    at the Gaudi 2 PCIE_WRAP VUART page (`mmPCIE_WRAP_BASE`):
        VUART_BAR_OFFSET = 0x4000000
        VUART_CFG_OFFSET = 0x4C01000
        PAGE_OFFSET      = (0x4000000 + 0x4C01000) & ~4095 == 0x8C01000
    Verified Gaudi 2 PCIE_WRAP 32-bit mailbox registers (`pcie_wrap_regs.h`):
        VUART_RX_0: +0x100   VUART_TX_0: +0x10C   (channel VUART0)
        VUART_RX_1: +0x104   VUART_TX_1: +0x110   (channel VUART1)
        VUART_RX_2: +0x108   VUART_TX_2: +0x114   (channel VUART2)
    Each poll performs a single read-only 32-bit snapshot of RX_0..2 and
    TX_0..2 with change-detection and ring capture (zero 16550 bit-0 spin
    flooding!).
  - When non-root lacks read permission on resource0 (EACCES), reports the
    exact capability status and remediation hint, retries on subsequent polls
    for transient errors, and gracefully falls back to read-only sysfs
    telemetry (AER, hard_reset_cnt, status, clocks, versions), hl-smi CSV
    telemetry, and kernel log scanning (dmesg / journalctl /
    /var/log/kern.log).
  - Maintains bounded per-(bdf, channel) ring buffers in memory, persists
    snapshots atomically to JSON, and optionally serves GET /api/vuart and
    GET /health on 127.0.0.1:18299.
"""

from __future__ import annotations

import argparse
from collections import deque
import csv
from dataclasses import dataclass, field
from datetime import datetime, timezone
import errno
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import mmap
import os
from pathlib import Path
import re
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple
from urllib.parse import parse_qs, urlparse


# ---------------------------------------------------------------------------
# Gaudi 2 PCIe & VUART Hardware Constants
# ---------------------------------------------------------------------------

GAUDI_PCI_VENDOR = 0x1DA3
GAUDI2_PCI_DEVICE_IDS = frozenset({0x1020, 0x1021})
_ACCEL_IDX_RE = re.compile(r"accel(\d+)")
_FLOAT_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")

# Verified Gaudi 2 BAR0 -> CFG -> PCIE_WRAP (`mmPCIE_WRAP_BASE`) mapping:
#   VUART_BAR_OFFSET (0x4000000) + VUART_CFG_OFFSET (0x4C01000) == 0x8C01000
VUART_BAR_OFFSET = 0x4000000
VUART_CFG_OFFSET = 0x4C01000
VUART_PAGE_SIZE = 4096
PAGE_OFFSET = (VUART_BAR_OFFSET + VUART_CFG_OFFSET) & ~(VUART_PAGE_SIZE - 1)  # 0x8C01000

# Verified Gaudi 2 PCIE_WRAP VUART 32-bit mailbox registers (`pcie_wrap_regs.h:87-97`,
# `pcie_wrap_masks.h:85-91`): all 3 RX registers and all 3 TX registers are full 32-bit
# mailboxes (NOT 16550 data/status register pairs).
VUART_RX_REGISTERS: Dict[str, int] = {
    "VUART_RX_0": 0x100,  # mmPCIE_WRAP_VUART_RX_0 (0x4C01100)
    "VUART_RX_1": 0x104,  # mmPCIE_WRAP_VUART_RX_1 (0x4C01104)
    "VUART_RX_2": 0x108,  # mmPCIE_WRAP_VUART_RX_2 (0x4C01108)
}
VUART_TX_REGISTERS: Dict[str, int] = {
    "VUART_TX_0": 0x10C,  # mmPCIE_WRAP_VUART_TX_0 (0x4C0110C)
    "VUART_TX_1": 0x110,  # mmPCIE_WRAP_VUART_TX_1 (0x4C01110)
    "VUART_TX_2": 0x114,  # mmPCIE_WRAP_VUART_TX_2 (0x4C01114)
}
VUART_REGISTERS: Dict[str, int] = {
    **VUART_RX_REGISTERS,
    **VUART_TX_REGISTERS,
}

# Bidirectional Gaudi 2 VUART mailbox channels: (rx_offset, tx_offset) within PAGE_OFFSET.
VUART_CHANNELS: Dict[str, Tuple[int, int]] = {
    "VUART0": (0x100, 0x10C),  # (VUART_RX_0, VUART_TX_0)
    "VUART1": (0x104, 0x110),  # (VUART_RX_1, VUART_TX_1)
    "VUART2": (0x108, 0x114),  # (VUART_RX_2, VUART_TX_2)
}
CHANNEL_ORDER: Tuple[str, ...] = ("VUART0", "VUART1", "VUART2")

PCIE_BUS_ERROR_WORD = 0xFFFFFFFF

DEFAULT_OUT_PATH = "/mnt/data2/Deletable Test/gemini/vuart_status.json"
DEFAULT_BIND = "127.0.0.1:18299"
DEFAULT_RING_BYTES = 16384
DEFAULT_RING_LINES = 200
DEFAULT_MAX_RECENT_WORDS = 64

CRASH_LINE_RE = re.compile(
    r"(?i)\b("
    r"razwi|panic|assert(?:ion)?|fatal|watchdog|hung|hang|uncorrectable|"
    r"ecc\s+(?:err|fault|dbe)|machine\s+check|hard[_\s-]?reset|crash|"
    r"fault|oom|timeout|thermal\s+trip|kernel\s+bug|segfault|exception|"
    r"eq\s+error|tpc\s+err|mme\s+err|qman\s+err|arc\d?\s+err|cpucp\s+err"
    r")\b"
)

KLOG_RELEVANT_RE = re.compile(
    r"(?i)(habanalabs|gaudi|razwi|hl_device|hl_ctx|aer|pcie\s+bus\s+error|"
    r"1da3:102[01]|hard[_\s-]?reset|watchdog|thermal\s+trip)"
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


# ---------------------------------------------------------------------------
# Bounded Per-(Card, Channel) Ring Buffer
# ---------------------------------------------------------------------------


class ChannelRingBuffer:
    """Fixed-capacity byte ring buffer with line assembly and crash detection."""

    def __init__(
        self,
        capacity_bytes: int = DEFAULT_RING_BYTES,
        max_lines: int = DEFAULT_RING_LINES,
        max_alerts: int = 20,
    ) -> None:
        if capacity_bytes < 16:
            raise ValueError("capacity_bytes must be >= 16")
        if max_lines < 1:
            raise ValueError("max_lines must be >= 1")
        self.capacity_bytes = int(capacity_bytes)
        self.max_lines = int(max_lines)
        self._buf = bytearray(self.capacity_bytes)
        self._write_pos = 0
        self._used_bytes = 0
        self.total_bytes = 0
        self.dropped_bytes = 0
        self.wrapped = False

        self._partial = bytearray()
        self._lines: Deque[str] = deque(maxlen=self.max_lines)
        self.total_lines = 0

        self.alerts: Deque[Dict[str, str]] = deque(maxlen=max_alerts)
        self.alert_count = 0
        self.bus_error_count = 0
        self.rx_change_count = 0
        self.tx_change_count = 0
        self.last_rx_word: Optional[int] = None
        self.last_tx_word: Optional[int] = None
        self.last_rx_utc: Optional[str] = None
        self.last_tx_utc: Optional[str] = None
        self.recent_rx_words: Deque[Dict[str, str]] = deque(maxlen=DEFAULT_MAX_RECENT_WORDS)

    @property
    def used_bytes(self) -> int:
        return self._used_bytes

    def write_bytes(self, data: bytes, timestamp_utc: Optional[str] = None) -> int:
        """Append raw bytes into the ring buffer, overwriting oldest on wrap."""
        if not data:
            return 0
        ts = timestamp_utc or utc_now_iso()
        n = len(data)
        self.total_bytes += n
        self.last_rx_utc = ts

        cap = self.capacity_bytes
        if n >= cap:
            # Keep only the final `cap` bytes; everything prior is overwritten.
            overflow = (self._used_bytes + n) - cap
            if overflow > 0:
                self.dropped_bytes += overflow
                self.wrapped = True
            tail = data[-cap:]
            self._buf[:] = tail
            self._write_pos = 0
            self._used_bytes = cap
        else:
            overflow = (self._used_bytes + n) - cap
            if overflow > 0:
                self.dropped_bytes += overflow
                self.wrapped = True
            first = min(n, cap - self._write_pos)
            self._buf[self._write_pos : self._write_pos + first] = data[:first]
            rem = n - first
            if rem > 0:
                self._buf[0:rem] = data[first:]
                self._write_pos = rem
            else:
                self._write_pos = (self._write_pos + first) % cap
            self._used_bytes = min(cap, self._used_bytes + n)

        self._consume_lines(data, ts)
        return n

    def _consume_lines(self, data: bytes, ts: str) -> None:
        for b in data:
            if b == 0x0D:  # '\r'
                continue
            if b == 0x0A:  # '\n'
                line = self._partial.decode("utf-8", errors="replace")
                self._partial.clear()
                self._record_line(line, ts)
            else:
                self._partial.append(b)
                if len(self._partial) >= 4096:
                    line = self._partial.decode("utf-8", errors="replace")
                    self._partial.clear()
                    self._record_line(line, ts)

    def _record_line(self, line: str, ts: str) -> None:
        self._lines.append(line)
        self.total_lines += 1
        if line and CRASH_LINE_RE.search(line):
            self.record_alert(line, ts)

    def record_alert(self, message: str, timestamp_utc: Optional[str] = None) -> None:
        self.alert_count += 1
        self.alerts.append(
            {
                "ts": timestamp_utc or utc_now_iso(),
                "message": message[:512],
            }
        )

    def read_bytes(self) -> bytes:
        """Return retained bytes in chronological order (oldest -> newest)."""
        if self._used_bytes == 0:
            return b""
        if not self.wrapped and self._used_bytes < self.capacity_bytes:
            start = (self._write_pos - self._used_bytes) % self.capacity_bytes
            if start + self._used_bytes <= self.capacity_bytes:
                return bytes(self._buf[start : start + self._used_bytes])
            return bytes(self._buf[start:] + self._buf[: self._write_pos])
        # Buffer is full; oldest byte sits at _write_pos.
        return bytes(self._buf[self._write_pos :] + self._buf[: self._write_pos])

    def get_lines(self, include_partial: bool = True, tail: Optional[int] = None) -> List[str]:
        lines = list(self._lines)
        if include_partial and self._partial:
            lines.append(self._partial.decode("utf-8", errors="replace"))
        if tail is not None and tail >= 0:
            return lines[-tail:] if tail > 0 else []
        return lines

    def snapshot(self, tail_lines: int = 50, tail_bytes: int = 2048) -> Dict[str, Any]:
        raw = self.read_bytes()
        if tail_bytes > 0 and len(raw) > tail_bytes:
            raw_tail = raw[-tail_bytes:]
        else:
            raw_tail = raw
        return {
            "capacity_bytes": self.capacity_bytes,
            "used_bytes": self._used_bytes,
            "total_bytes": self.total_bytes,
            "dropped_bytes": self.dropped_bytes,
            "wrapped": self.wrapped,
            "total_lines": self.total_lines,
            "bus_error_count": self.bus_error_count,
            "rx_change_count": self.rx_change_count,
            "tx_change_count": self.tx_change_count,
            "last_rx_word": (
                f"0x{self.last_rx_word:08x}"
                if self.last_rx_word is not None
                else None
            ),
            "last_tx_word": (
                f"0x{self.last_tx_word:08x}"
                if self.last_tx_word is not None
                else None
            ),
            "last_rx_utc": self.last_rx_utc,
            "last_tx_utc": self.last_tx_utc,
            "recent_rx_words": list(self.recent_rx_words),
            "alert_count": self.alert_count,
            "recent_alerts": list(self.alerts),
            "tail_lines": self.get_lines(include_partial=True, tail=tail_lines),
            "tail_text": raw_tail.decode("utf-8", errors="replace"),
        }


# ---------------------------------------------------------------------------
# Read-Only PCIe BAR0 MMIO Reader & FIFO Drainer
# ---------------------------------------------------------------------------


class Bar0Reader(Protocol):
    """Protocol for a read-only 32-bit BAR0 VUART page reader."""

    def read_u32(self, reg_offset: int) -> int:
        ...

    def close(self) -> None:
        ...


class MmapBar0Reader:
    """Strictly read-only mmap reader for a PCIe BAR0 resource0 file.

    Never opens O_RDWR and never issues writes. Maps PAGE_OFFSET (0x8C01000)
    with PROT_READ (or ACCESS_READ on Windows for local file tests).
    """

    def __init__(
        self,
        resource0_path: str | Path,
        page_offset: int = PAGE_OFFSET,
        page_size: int = VUART_PAGE_SIZE,
    ) -> None:
        self.path = str(resource0_path)
        self.page_offset = int(page_offset)
        self.page_size = int(page_size)
        self._fd: Optional[int] = None
        self._mm: Optional[mmap.mmap] = None
        self._inner_offset = 0

        open_flags = os.O_RDONLY
        if hasattr(os, "O_BINARY"):
            open_flags |= os.O_BINARY  # Windows binary mode for test files
        fd = os.open(self.path, open_flags)
        try:
            st = os.fstat(fd)
            needed = self.page_offset + self.page_size
            if st.st_size < needed:
                raise OSError(
                    errno.EINVAL,
                    f"resource0 too small ({st.st_size} < {needed}) for VUART page",
                    self.path,
                )
            gran = mmap.ALLOCATIONGRANULARITY
            aligned_offset = (self.page_offset // gran) * gran
            self._inner_offset = self.page_offset - aligned_offset
            map_len = self._inner_offset + self.page_size
            if os.name == "nt":
                mm = mmap.mmap(
                    fd,
                    length=map_len,
                    access=mmap.ACCESS_READ,
                    offset=aligned_offset,
                )
            else:
                mm = mmap.mmap(
                    fd,
                    length=map_len,
                    flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ,
                    offset=aligned_offset,
                )
            self._fd = fd
            self._mm = mm
        except (OSError, ValueError, BufferError):
            os.close(fd)
            raise

    def read_u32(self, reg_offset: int) -> int:
        if self._mm is None:
            raise RuntimeError("BAR0 mmap reader is closed")
        if reg_offset < 0 or reg_offset + 4 > self.page_size or (reg_offset & 3) != 0:
            raise ValueError(f"Invalid 32-bit VUART register offset: 0x{reg_offset:x}")
        return struct.unpack_from("<I", self._mm, self._inner_offset + reg_offset)[0]

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            finally:
                self._mm = None
        if self._fd is not None:
            try:
                os.close(self._fd)
            finally:
                self._fd = None

    def __enter__(self) -> "MmapBar0Reader":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


@dataclass
class SampleResult:
    channel: str
    rx_word: int
    tx_word: int
    rx_changed: bool = False
    tx_changed: bool = False
    bytes_captured: int = 0
    bus_error: bool = False


def _is_printable_ascii_bytes(data: bytes) -> bool:
    return all(b in (0x09, 0x0A, 0x0D) or 0x20 <= b <= 0x7E for b in data)


def sample_vuart_channel(
    reader: Bar0Reader,
    channel_name: str,
    rx_offset: int,
    tx_offset: int,
    ring: ChannelRingBuffer,
    timestamp_utc: Optional[str] = None,
) -> SampleResult:
    """Take a single non-spinning read-only snapshot of one Gaudi 2 VUART RX/TX mailbox pair.

    Performs exactly 1 RX read and 1 TX read per call (zero 16550 bit-0 spin flooding).
    Detects PCIe bus errors (0xFFFFFFFF) and captures changed non-zero RX mailbox dwords
    into `ring` (decoding ASCII payload bytes directly when printable, or recording a
    formatted hex dword entry for binary mailbox traffic).
    """
    ts = timestamp_utc or utc_now_iso()
    rx_word = reader.read_u32(rx_offset)
    tx_word = reader.read_u32(tx_offset)

    if rx_word == PCIE_BUS_ERROR_WORD or tx_word == PCIE_BUS_ERROR_WORD:
        ring.last_rx_word = rx_word
        ring.last_tx_word = tx_word
        ring.bus_error_count += 1
        which = []
        if rx_word == PCIE_BUS_ERROR_WORD:
            which.append("rx=0xFFFFFFFF")
        if tx_word == PCIE_BUS_ERROR_WORD:
            which.append("tx=0xFFFFFFFF")
        ring.record_alert(
            f"{channel_name}: PCIe bus error ({', '.join(which)})",
            ts,
        )
        return SampleResult(
            channel=channel_name,
            rx_word=rx_word,
            tx_word=tx_word,
            bus_error=True,
        )

    prev_rx = ring.last_rx_word
    prev_tx = ring.last_tx_word
    ring.last_rx_word = rx_word
    ring.last_tx_word = tx_word

    rx_changed = rx_word != 0 and rx_word != prev_rx
    tx_changed = tx_word != 0 and tx_word != prev_tx
    bytes_captured = 0

    if rx_changed:
        ring.rx_change_count += 1
        ring.recent_rx_words.append({"ts": ts, "word": f"0x{rx_word:08x}"})
        raw4 = struct.pack("<I", rx_word)
        non_null = bytes(b for b in raw4 if b != 0)
        if non_null and _is_printable_ascii_bytes(non_null):
            bytes_captured = ring.write_bytes(non_null, timestamp_utc=ts)
        else:
            line = f"[{channel_name}] rx=0x{rx_word:08x}\n".encode("ascii")
            bytes_captured = ring.write_bytes(line, timestamp_utc=ts)

    if tx_changed:
        ring.tx_change_count += 1
        ring.last_tx_utc = ts

    return SampleResult(
        channel=channel_name,
        rx_word=rx_word,
        tx_word=tx_word,
        rx_changed=rx_changed,
        tx_changed=tx_changed,
        bytes_captured=bytes_captured,
        bus_error=False,
    )


# ---------------------------------------------------------------------------
# Sysfs Auto-Discovery & Read-Only Telemetry (Zero /dev/accel* Access)
# ---------------------------------------------------------------------------


def _read_text_file(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _parse_hex_int(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    try:
        return int(raw.strip(), 0)
    except ValueError:
        return None


def _parse_int(raw: Optional[str]) -> Optional[int]:
    if not raw:
        return None
    try:
        return int(raw.strip(), 10)
    except ValueError:
        return None


def _parse_aer_file(path: Path) -> Dict[str, Any]:
    text = _read_text_file(path)
    if text is None:
        return {"readable": False, "total": None, "nonzero": {}}
    total = 0
    nonzero: Dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        name = parts[0]
        val = _parse_int(parts[-1])
        if val is None:
            continue
        if name.startswith("TOTAL_ERR_"):
            continue
        total += val
        if val > 0:
            nonzero[name] = val
    return {"readable": True, "total": total, "nonzero": nonzero}


def _inspect_resource0(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "path": str(path),
        "exists": False,
        "size_bytes": None,
        "mode": None,
        "uid": None,
        "gid": None,
        "readable_hint": False,
    }
    try:
        st = path.stat()
    except OSError as exc:
        info["stat_error"] = f"{exc.errno}: {exc.strerror}"
        return info
    info["exists"] = True
    info["size_bytes"] = st.st_size
    info["mode"] = f"{stat.S_IMODE(st.st_mode):04o}"
    info["uid"] = st.st_uid
    info["gid"] = st.st_gid
    info["readable_hint"] = os.access(path, os.R_OK)
    return info


@dataclass
class Gaudi2DeviceInfo:
    card_idx: int
    bdf: str
    vendor_id: int
    device_id: int
    pci_path: str
    resource0_path: str
    accel_idx: Optional[int] = None
    module_id: Optional[int] = None
    resource0_info: Dict[str, Any] = field(default_factory=dict)
    sysfs_telemetry: Dict[str, Any] = field(default_factory=dict)


def _discover_accel_map(sys_accel_root: Path) -> Dict[str, int]:
    """Map PCIe BDF -> accelN index using /sys/class/accel/accel*/device."""
    mapping: Dict[str, int] = {}
    if not sys_accel_root.is_dir():
        return mapping
    for entry in sorted(sys_accel_root.iterdir(), key=lambda p: p.name):
        m = _ACCEL_IDX_RE.fullmatch(entry.name)
        if not m:
            continue
        accel_idx = int(m.group(1))
        dev_link = entry / "device"
        try:
            resolved = Path(os.path.realpath(dev_link))
        except OSError:
            continue
        bdf = _read_text_file(resolved / "pci_addr") or resolved.name
        if bdf:
            mapping[bdf] = accel_idx
        if resolved.name:
            mapping[resolved.name] = accel_idx
    return mapping


def _collect_sysfs_telemetry(pci_dir: Path) -> Dict[str, Any]:
    """Read non-intrusive sysfs health/version attributes for a Gaudi 2 card."""
    str_attrs = (
        "device_type",
        "status",
        "power_state",
        "driver_ver",
        "cpucp_ver",
        "fw_os_ver",
        "armcp_ver",
        "current_link_speed",
        "current_link_width",
        "max_link_speed",
        "max_link_width",
    )
    int_attrs = (
        "module_id",
        "hard_reset_cnt",
        "soft_reset_cnt",
        "clk_cur_freq_mhz",
        "clk_max_freq_mhz",
        "max_power",
    )
    telem: Dict[str, Any] = {}
    for attr in str_attrs:
        val = _read_text_file(pci_dir / attr)
        if val is not None:
            telem[attr] = val
    for attr in int_attrs:
        val = _parse_int(_read_text_file(pci_dir / attr))
        if val is not None:
            telem[attr] = val

    telem["aer_fatal"] = _parse_aer_file(pci_dir / "aer_dev_fatal")
    telem["aer_nonfatal"] = _parse_aer_file(pci_dir / "aer_dev_nonfatal")
    telem["aer_correctable"] = _parse_aer_file(pci_dir / "aer_dev_correctable")
    return telem


def discover_gaudi2_devices(
    sys_pci_root: str | Path = "/sys/bus/pci/devices",
    sys_accel_root: str | Path = "/sys/class/accel",
) -> List[Gaudi2DeviceInfo]:
    """Auto-discover all Intel Gaudi 2 PCIe devices read-only via sysfs."""
    pci_root = Path(sys_pci_root)
    accel_root = Path(sys_accel_root)
    bdf_to_accel = _discover_accel_map(accel_root)

    raw_devices: List[Gaudi2DeviceInfo] = []
    if not pci_root.is_dir():
        return raw_devices

    for entry in sorted(pci_root.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        bdf = _read_text_file(entry / "pci_addr") or entry.name
        vendor = _parse_hex_int(_read_text_file(entry / "vendor"))
        dev_id = _parse_hex_int(_read_text_file(entry / "device"))
        if vendor != GAUDI_PCI_VENDOR:
            continue
        # P1-8: Strictly match verified Gaudi 2 PCI device IDs (0x1020 / 0x1021) ONLY;
        # never match Gaudi 1 (0x1000) or Gaudi 3 (0x1060/0x1061) even if accelN exists!
        if dev_id not in GAUDI2_PCI_DEVICE_IDS:
            continue
        accel_idx = bdf_to_accel.get(bdf)
        if accel_idx is None:
            accel_idx = bdf_to_accel.get(entry.name)

        sysfs_telem = _collect_sysfs_telemetry(entry)
        res0 = entry / "resource0"
        raw_devices.append(
            Gaudi2DeviceInfo(
                card_idx=-1,
                bdf=bdf,
                vendor_id=vendor,
                device_id=dev_id if dev_id is not None else 0,
                pci_path=str(entry),
                resource0_path=str(res0),
                accel_idx=accel_idx,
                module_id=sysfs_telem.get("module_id"),
                resource0_info=_inspect_resource0(res0),
                sysfs_telemetry=sysfs_telem,
            )
        )

    raw_devices.sort(
        key=lambda d: (
            d.accel_idx if d.accel_idx is not None else 999,
            d.bdf,
        )
    )
    for idx, dev in enumerate(raw_devices):
        dev.card_idx = idx
    return raw_devices


# ---------------------------------------------------------------------------
# Fallback Telemetry: hl-smi & Kernel Log Scanner
# ---------------------------------------------------------------------------


def _parse_first_float(raw: str) -> Optional[float]:
    m = _FLOAT_NUM_RE.search(raw or "")
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def collect_hl_smi_telemetry(
    runner: Callable[..., Any] = subprocess.run,
    timeout_s: float = 5.0,
) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Query read-only hl-smi CSV telemetry indexed by PCIe bus_id."""
    cmd = [
        "hl-smi",
        "-Q",
        "index,module_id,bus_id,temperature.aip,power.draw,"
        "memory.used,memory.total,utilization.aip,driver_version",
        "--format=csv",
    ]
    try:
        proc = runner(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except FileNotFoundError:
        return (
            {"status": "unavailable", "error": "hl-smi binary not found"},
            {},
        )
    except subprocess.TimeoutExpired:
        return (
            {"status": "unavailable", "error": f"hl-smi timed out after {timeout_s}s"},
            {},
        )
    except OSError as exc:
        return (
            {"status": "unavailable", "error": f"hl-smi exec failed: {exc}"},
            {},
        )

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()[:240]
        return (
            {
                "status": "unavailable",
                "error": f"hl-smi exited {proc.returncode}: {err}",
            },
            {},
        )

    by_bdf: Dict[str, Dict[str, Any]] = {}
    reader = csv.DictReader(io.StringIO(proc.stdout))
    for row in reader:
        norm = {
            (k.strip().lower() if k else ""): (v.strip() if v else "")
            for k, v in row.items()
        }
        bdf = norm.get("bus_id", "")
        if not bdf:
            continue
        by_bdf[bdf] = {
            "hl_smi_index": _parse_int(norm.get("index")),
            "module_id": _parse_int(norm.get("module_id")),
            "bus_id": bdf,
            "temperature_c": _parse_first_float(
                norm.get("temperature.aip [c]", norm.get("temperature.aip", ""))
            ),
            "power_w": _parse_first_float(
                norm.get("power.draw [w]", norm.get("power.draw", ""))
            ),
            "memory_used_mib": _parse_first_float(
                norm.get("memory.used [mib]", norm.get("memory.used", ""))
            ),
            "memory_total_mib": _parse_first_float(
                norm.get("memory.total [mib]", norm.get("memory.total", ""))
            ),
            "utilization_pct": _parse_first_float(
                norm.get("utilization.aip [%]", norm.get("utilization.aip", ""))
            ),
            "driver_version": norm.get("driver_version") or None,
        }
    return ({"status": "available", "cards_reported": len(by_bdf)}, by_bdf)


def collect_kernel_logs(
    bdfs: Sequence[str] = (),
    max_lines: int = 40,
    kern_log_path: str | Path = "/var/log/kern.log",
    runner: Callable[..., Any] = subprocess.run,
    timeout_s: float = 5.0,
) -> Dict[str, Any]:
    """Scan kernel logs read-only via dmesg -> journalctl -k -> /var/log/kern.log."""
    errors: Dict[str, str] = {}
    raw_lines: Optional[List[str]] = None
    source = "unavailable"

    # 1. Try dmesg
    try:
        proc = runner(
            ["dmesg"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode == 0:
            raw_lines = proc.stdout.splitlines()
            source = "dmesg"
        else:
            errors["dmesg"] = (proc.stderr or f"exit {proc.returncode}").strip()[:200]
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
        errors["dmesg"] = str(exc)[:200]

    # 2. Fallback to journalctl -k (works for adm / systemd-journal group)
    if raw_lines is None:
        try:
            proc = runner(
                ["journalctl", "-k", "-n", "400", "--no-pager"],
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                raw_lines = proc.stdout.splitlines()
                source = "journalctl"
            else:
                errors["journalctl"] = (
                    proc.stderr or f"exit {proc.returncode}"
                ).strip()[:200]
        except (FileNotFoundError, subprocess.TimeoutExpired, OSError) as exc:
            errors["journalctl"] = str(exc)[:200]

    # 3. Fallback to tail of /var/log/kern.log (readable by adm group on Ubuntu)
    if raw_lines is None:
        kpath = Path(kern_log_path)
        try:
            with kpath.open("rb") as fh:
                fh.seek(0, os.SEEK_END)
                size = fh.tell()
                tail_bytes = min(size, 262144)
                fh.seek(size - tail_bytes)
                chunk = fh.read().decode("utf-8", errors="replace")
            raw_lines = chunk.splitlines()
            source = str(kpath)
        except OSError as exc:
            errors[str(kpath)] = str(exc)[:200]

    if raw_lines is None:
        return {
            "source": "unavailable",
            "relevant_lines": [],
            "crash_lines": [],
            "errors": errors,
        }

    bdf_set = [b.lower() for b in bdfs if b]
    relevant: List[str] = []
    crash_lines: List[str] = []
    for line in raw_lines:
        low = line.lower()
        is_rel = bool(KLOG_RELEVANT_RE.search(line)) or any(b in low for b in bdf_set)
        if is_rel:
            relevant.append(line)
            if CRASH_LINE_RE.search(line):
                crash_lines.append(line)

    return {
        "source": source,
        "relevant_count": len(relevant),
        "crash_count": len(crash_lines),
        "relevant_lines": relevant[-max_lines:],
        "crash_lines": crash_lines[-max_lines:],
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Atomic JSON Persistence
# ---------------------------------------------------------------------------


def atomic_write_json(path: str | Path, payload: Dict[str, Any]) -> None:
    """Persist JSON atomically using same-directory temp file + fsync + replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    tmp_path = target.parent / tmp_name
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    replaced = False
    try:
        with tmp_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialized)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, target)
        replaced = True
    finally:
        if not replaced:
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Core Monitor Orchestrator
# ---------------------------------------------------------------------------


ReaderFactory = Callable[[Gaudi2DeviceInfo], Bar0Reader]


def default_reader_factory(dev: Gaudi2DeviceInfo) -> Bar0Reader:
    return MmapBar0Reader(
        dev.resource0_path,
        page_offset=PAGE_OFFSET,
        page_size=VUART_PAGE_SIZE,
    )


class VuartMonitor:
    """Stateful read-only monitor managing all Gaudi 2 cards & VUART rings."""

    def __init__(
        self,
        sys_pci_root: str | Path = "/sys/bus/pci/devices",
        sys_accel_root: str | Path = "/sys/class/accel",
        ring_bytes: int = DEFAULT_RING_BYTES,
        ring_lines: int = DEFAULT_RING_LINES,
        enable_hl_smi: bool = True,
        enable_klog: bool = True,
        kern_log_path: str | Path = "/var/log/kern.log",
        reader_factory: ReaderFactory = default_reader_factory,
        subprocess_runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        self.sys_pci_root = Path(sys_pci_root)
        self.sys_accel_root = Path(sys_accel_root)
        self.ring_bytes = int(ring_bytes)
        self.ring_lines = int(ring_lines)
        self.enable_hl_smi = bool(enable_hl_smi)
        self.enable_klog = bool(enable_klog)
        self.kern_log_path = Path(kern_log_path)
        self._reader_factory = reader_factory
        self._subprocess_runner = subprocess_runner

        self._lock = threading.RLock()
        self._started_monotonic = time.monotonic()
        self._started_utc = utc_now_iso()
        self._poll_count = 0
        self._last_poll_utc: Optional[str] = None

        self._devices: List[Gaudi2DeviceInfo] = []
        self._readers: Dict[str, Optional[Bar0Reader]] = {}
        self._reader_errors: Dict[str, Optional[str]] = {}
        # Keyed by stable physical PCIe BDF `(dev.bdf, ch)` so device reordering never mixes rings.
        self._rings: Dict[Tuple[str, str], ChannelRingBuffer] = {}
        self._last_snapshot: Optional[Dict[str, Any]] = None

    def _ensure_devices_and_rings(self) -> List[Gaudi2DeviceInfo]:
        devices = discover_gaudi2_devices(
            sys_pci_root=self.sys_pci_root,
            sys_accel_root=self.sys_accel_root,
        )
        self._devices = devices
        active_bdfs = {d.bdf for d in devices}

        # Close readers for any device that disappeared.
        for bdf in list(self._readers):
            if bdf not in active_bdfs:
                rdr = self._readers.pop(bdf, None)
                if rdr is not None:
                    rdr.close()
                self._reader_errors.pop(bdf, None)

        for dev in devices:
            for ch in CHANNEL_ORDER:
                key = (dev.bdf, ch)
                if key not in self._rings:
                    self._rings[key] = ChannelRingBuffer(
                        capacity_bytes=self.ring_bytes,
                        max_lines=self.ring_lines,
                    )
            # Retry opening BAR0 if not yet open (allows recovery from transient BAR0 errors
            # or post-start udev/permission updates instead of permanently pinning None).
            if self._readers.get(dev.bdf) is None:
                self._try_open_reader(dev)

        return devices

    def _try_open_reader(self, dev: Gaudi2DeviceInfo) -> None:
        try:
            self._readers[dev.bdf] = self._reader_factory(dev)
            self._reader_errors[dev.bdf] = None
        except PermissionError as exc:
            self._readers[dev.bdf] = None
            mode = dev.resource0_info.get("mode") or "unknown"
            self._reader_errors[dev.bdf] = (
                f"EACCES: cannot open {dev.resource0_path} read-only "
                f"(mode={mode}, errno={exc.errno})"
            )
        except OSError as exc:
            self._readers[dev.bdf] = None
            err_code = errno.errorcode.get(exc.errno, str(exc.errno)) if exc.errno else "OSError"
            self._reader_errors[dev.bdf] = (
                f"{err_code}: cannot map {dev.resource0_path} at "
                f"0x{PAGE_OFFSET:x}: {exc.strerror or exc}"
            )

    def poll_once(self) -> Dict[str, Any]:
        """Execute one complete read-only poll cycle and return JSON snapshot."""
        now_utc = utc_now_iso()
        with self._lock:
            devices = self._ensure_devices_and_rings()
            self._poll_count += 1
            self._last_poll_utc = now_utc

            hl_smi_cap: Dict[str, Any] = {"status": "disabled"}
            hl_smi_by_bdf: Dict[str, Dict[str, Any]] = {}
            if self.enable_hl_smi:
                hl_smi_cap, hl_smi_by_bdf = collect_hl_smi_telemetry(
                    runner=self._subprocess_runner,
                )

            klog_info: Dict[str, Any] = {"source": "disabled", "relevant_lines": [], "crash_lines": []}
            if self.enable_klog:
                klog_info = collect_kernel_logs(
                    bdfs=[d.bdf for d in devices],
                    kern_log_path=self.kern_log_path,
                    runner=self._subprocess_runner,
                )

            cards_payload: List[Dict[str, Any]] = []
            readable_count = 0
            eacces_count = 0
            total_vuart_bytes = 0
            total_alerts = 0
            healthy_cards = 0
            degraded_cards = 0
            fault_cards = 0

            for dev in devices:
                reader = self._readers.get(dev.bdf)
                reader_err = self._reader_errors.get(dev.bdf)
                bar0_readable = reader is not None
                if bar0_readable:
                    readable_count += 1
                elif reader_err and "EACCES" in reader_err:
                    eacces_count += 1

                channels_payload: Dict[str, Any] = {}
                raw_registers: Dict[str, Optional[str]] = {
                    name: None for name in VUART_REGISTERS
                }
                card_bus_error = False
                card_vuart_alerts = 0

                for ch_idx, ch in enumerate(CHANNEL_ORDER):
                    ring = self._rings[(dev.bdf, ch)]
                    rx_off, tx_off = VUART_CHANNELS[ch]
                    if reader is not None:
                        try:
                            res = sample_vuart_channel(
                                reader=reader,
                                channel_name=ch,
                                rx_offset=rx_off,
                                tx_offset=tx_off,
                                ring=ring,
                                timestamp_utc=now_utc,
                            )
                            raw_registers[f"VUART_RX_{ch_idx}"] = f"0x{res.rx_word:08x}"
                            raw_registers[f"VUART_TX_{ch_idx}"] = f"0x{res.tx_word:08x}"
                            if res.bus_error:
                                card_bus_error = True
                        except OSError as exc:
                            reader.close()
                            self._readers[dev.bdf] = None
                            self._reader_errors[dev.bdf] = f"BAR0 read failed: {exc}"
                            reader_err = self._reader_errors[dev.bdf]
                            if bar0_readable:
                                readable_count -= 1
                            bar0_readable = False
                            reader = None

                    ch_snap = ring.snapshot()
                    ch_snap["rx_offset"] = f"0x{rx_off:03x}"
                    ch_snap["tx_offset"] = f"0x{tx_off:03x}"
                    channels_payload[ch] = ch_snap
                    total_vuart_bytes += ring.total_bytes
                    card_vuart_alerts += ring.alert_count

                total_alerts += card_vuart_alerts
                hl_smi_card = hl_smi_by_bdf.get(dev.bdf)
                health, reasons = self._evaluate_card_health(
                    dev=dev,
                    hl_smi_card=hl_smi_card,
                    card_bus_error=card_bus_error,
                    card_vuart_alerts=card_vuart_alerts,
                )
                if health == "fault":
                    fault_cards += 1
                elif health == "degraded":
                    degraded_cards += 1
                else:
                    healthy_cards += 1

                cards_payload.append(
                    {
                        "card_idx": dev.card_idx,
                        "accel_idx": dev.accel_idx,
                        "module_id": (
                            dev.module_id
                            if dev.module_id is not None
                            else (hl_smi_card.get("module_id") if hl_smi_card else None)
                        ),
                        "bdf": dev.bdf,
                        "vendor_id": f"0x{dev.vendor_id:04x}",
                        "device_id": f"0x{dev.device_id:04x}",
                        "health": health,
                        "health_reasons": reasons,
                        "bar0_vuart": {
                            "readable": bar0_readable,
                            "page_offset": f"0x{PAGE_OFFSET:x}",
                            "page_size": VUART_PAGE_SIZE,
                            "error": reader_err,
                            "registers": raw_registers,
                            "resource0": dev.resource0_info,
                        },
                        "channels": channels_payload,
                        "sysfs": dev.sysfs_telemetry,
                        "hl_smi": hl_smi_card,
                    }
                )

            if not devices:
                bar0_status = "no_devices"
                perm_hint = None
            elif readable_count == len(devices):
                bar0_status = "available"
                perm_hint = None
            elif readable_count > 0:
                bar0_status = "partial"
                perm_hint = (
                    "Some cards lack read permission on resource0; grant read-only "
                    "udev group access (0440 root:adm) or run as a read-only systemd "
                    "unit with CAP_DAC_READ_SEARCH."
                )
            elif eacces_count > 0:
                bar0_status = "fallback_eacces"
                perm_hint = (
                    "Non-root user lacks read permission on /sys/bus/pci/devices/*/resource0 "
                    "(mode 0600 root:root). Falling back to read-only sysfs + hl-smi + kernel logs. "
                    "To enable direct BAR0 VUART reads without root shell: add a udev rule "
                    "setting resource0 to 0440 root:adm, or run banz_vuart_watch.py under a "
                    "hardened read-only systemd service with AmbientCapabilities=CAP_DAC_READ_SEARCH "
                    "and ReadOnlyPaths=/sys."
                )
            else:
                bar0_status = "fallback_error"
                perm_hint = "BAR0 mmap failed; see per-card bar0_vuart.error for details."

            overall_health = "ok"
            if fault_cards > 0 or klog_info.get("crash_count", 0) > 0:
                overall_health = "fault"
            elif degraded_cards > 0:
                overall_health = "degraded"

            snapshot: Dict[str, Any] = {
                "schema_version": 1,
                "service": "banz-vuart-watch",
                "read_only": True,
                "touches_dev_accel": False,
                "timestamp_utc": now_utc,
                "started_utc": self._started_utc,
                "uptime_s": round(time.monotonic() - self._started_monotonic, 3),
                "poll_count": self._poll_count,
                "vuart_spec": {
                    "bar_offset": f"0x{VUART_BAR_OFFSET:x}",
                    "cfg_offset": f"0x{VUART_CFG_OFFSET:x}",
                    "page_offset": f"0x{PAGE_OFFSET:x}",
                    "page_size": VUART_PAGE_SIZE,
                    "registers": {
                        name: f"0x{off:03x}"
                        for name, off in VUART_REGISTERS.items()
                    },
                    "channels": {
                        ch: {
                            "rx_offset": f"0x{offs[0]:03x}",
                            "tx_offset": f"0x{offs[1]:03x}",
                        }
                        for ch, offs in VUART_CHANNELS.items()
                    },
                },
                "capabilities": {
                    "bar0_vuart": bar0_status,
                    "bar0_readable_cards": readable_count,
                    "bar0_total_cards": len(devices),
                    "bar0_permission_hint": perm_hint,
                    "sysfs_telemetry": "available" if devices else "no_devices",
                    "hl_smi": hl_smi_cap,
                    "kernel_log": {
                        "source": klog_info.get("source"),
                        "errors": klog_info.get("errors", {}),
                    },
                },
                "summary": {
                    "overall_health": overall_health,
                    "total_cards": len(devices),
                    "healthy_cards": healthy_cards,
                    "degraded_cards": degraded_cards,
                    "fault_cards": fault_cards,
                    "total_vuart_bytes": total_vuart_bytes,
                    "total_vuart_alerts": total_alerts,
                    "kernel_crash_lines": klog_info.get("crash_count", 0),
                },
                "cards": cards_payload,
                "kernel_log": klog_info,
            }
            self._last_snapshot = snapshot
            return snapshot

    @staticmethod
    def _evaluate_card_health(
        dev: Gaudi2DeviceInfo,
        hl_smi_card: Optional[Dict[str, Any]],
        card_bus_error: bool,
        card_vuart_alerts: int,
    ) -> Tuple[str, List[str]]:
        fault_reasons: List[str] = []
        degraded_reasons: List[str] = []

        if card_bus_error:
            fault_reasons.append("pcie_bar0_bus_error_0xffffffff")
        if card_vuart_alerts > 0:
            fault_reasons.append(f"vuart_crash_alerts={card_vuart_alerts}")

        sysfs = dev.sysfs_telemetry
        status_str = sysfs.get("status")
        if status_str and status_str.lower() != "operational":
            fault_reasons.append(f"sysfs_status={status_str}")

        hard_resets = sysfs.get("hard_reset_cnt")
        if isinstance(hard_resets, int) and hard_resets > 0:
            fault_reasons.append(f"hard_reset_cnt={hard_resets}")

        aer_fatal = sysfs.get("aer_fatal", {})
        if isinstance(aer_fatal.get("total"), int) and aer_fatal["total"] > 0:
            fault_reasons.append(f"aer_fatal={aer_fatal['total']}")

        aer_nonfatal = sysfs.get("aer_nonfatal", {})
        if isinstance(aer_nonfatal.get("total"), int) and aer_nonfatal["total"] > 0:
            degraded_reasons.append(f"aer_nonfatal={aer_nonfatal['total']}")

        if hl_smi_card:
            temp = hl_smi_card.get("temperature_c")
            if isinstance(temp, (int, float)) and temp >= 85.0:
                degraded_reasons.append(f"high_temp_c={temp}")

        if fault_reasons:
            return ("fault", fault_reasons + degraded_reasons)
        if degraded_reasons:
            return ("degraded", degraded_reasons)
        return ("ok", [])

    def get_snapshot(
        self,
        card_idx: Optional[int] = None,
        channel: Optional[str] = None,
        tail_lines: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Return latest snapshot, optionally filtered for HTTP queries."""
        with self._lock:
            if self._last_snapshot is None:
                snap = self.poll_once()
            else:
                snap = self._last_snapshot
            if card_idx is None and channel is None and tail_lines is None:
                return snap

            filtered = dict(snap)
            cards = list(snap.get("cards", []))
            if card_idx is not None:
                cards = [c for c in cards if c.get("card_idx") == card_idx]

            out_cards = []
            ch_upper = channel.upper() if channel else None
            for c in cards:
                c_copy = dict(c)
                bdf = c_copy.get("bdf", "")
                ch_map = dict(c.get("channels", {}))
                if ch_upper is not None:
                    ch_map = {k: v for k, v in ch_map.items() if k == ch_upper}
                if tail_lines is not None:
                    new_ch_map = {}
                    for k, v in ch_map.items():
                        v_copy = dict(v)
                        # Slice live ring buffer directly so tail_lines > 50 returns full history!
                        live_ring = self._rings.get((bdf, k))
                        if live_ring is not None:
                            v_copy["tail_lines"] = live_ring.get_lines(
                                include_partial=True,
                                tail=max(0, tail_lines),
                            )
                        else:
                            lines = v_copy.get("tail_lines", [])
                            v_copy["tail_lines"] = lines[-tail_lines:] if tail_lines > 0 else []
                        new_ch_map[k] = v_copy
                    ch_map = new_ch_map
                c_copy["channels"] = ch_map
                out_cards.append(c_copy)
            filtered["cards"] = out_cards
            return filtered

    def get_health_payload(self) -> Dict[str, Any]:
        with self._lock:
            snap = self._last_snapshot or self.poll_once()
            return {
                "status": "ok",
                "service": snap["service"],
                "read_only": True,
                "overall_health": snap["summary"]["overall_health"],
                "total_cards": snap["summary"]["total_cards"],
                "healthy_cards": snap["summary"]["healthy_cards"],
                "degraded_cards": snap["summary"]["degraded_cards"],
                "fault_cards": snap["summary"]["fault_cards"],
                "bar0_vuart": snap["capabilities"]["bar0_vuart"],
                "poll_count": snap["poll_count"],
                "timestamp_utc": snap["timestamp_utc"],
                "uptime_s": snap["uptime_s"],
            }

    def close(self) -> None:
        with self._lock:
            for rdr in self._readers.values():
                if rdr is not None:
                    try:
                        rdr.close()
                    except OSError:
                        pass
            self._readers.clear()


# ---------------------------------------------------------------------------
# HTTP Endpoint Server (/api/vuart, /health)
# ---------------------------------------------------------------------------


def parse_bind_address(bind_str: str) -> Tuple[str, int]:
    """Parse HOST:PORT bind string."""
    s = bind_str.strip()
    if ":" not in s:
        raise ValueError(f"Expected HOST:PORT for --bind, got {bind_str!r}")
    host, port_s = s.rsplit(":", 1)
    host = host.strip("[]") or "127.0.0.1"
    port = int(port_s)
    if not (0 <= port <= 65535):
        raise ValueError(f"Invalid port: {port}")
    return host, port


class VuartHttpServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: Tuple[str, int],
        monitor: VuartMonitor,
    ) -> None:
        self.monitor = monitor
        super().__init__(server_address, _VuartRequestHandler)


class _VuartRequestHandler(BaseHTTPRequestHandler):
    server: VuartHttpServer  # type: ignore[assignment]

    def log_message(self, format: str, *args: object) -> None:
        # Suppress noisy default stderr access logs during 24/7 monitoring.
        return

    def _send_json(self, code: int, payload: Dict[str, Any]) -> None:
        body = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, self.server.monitor.get_health_payload())
            return

        if parsed.path == "/api/vuart":
            qs = parse_qs(parsed.query)
            card_idx: Optional[int] = None
            tail_lines: Optional[int] = None
            channel: Optional[str] = None
            try:
                if "card" in qs and qs["card"]:
                    card_idx = int(qs["card"][0])
                if "tail" in qs and qs["tail"]:
                    tail_lines = int(qs["tail"][0])
                if "channel" in qs and qs["channel"]:
                    channel = qs["channel"][0]
            except ValueError as exc:
                self._send_json(400, {"error": f"Invalid query parameter: {exc}"})
                return
            payload = self.server.monitor.get_snapshot(
                card_idx=card_idx,
                channel=channel,
                tail_lines=tail_lines,
            )
            self._send_json(200, payload)
            return

        self._send_json(
            404,
            {
                "error": "not_found",
                "endpoints": ["/health", "/api/vuart"],
            },
        )


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def format_human_summary(snapshot: Dict[str, Any]) -> str:
    """Format a concise human-readable status summary for --once CLI output."""
    caps = snapshot["capabilities"]
    summ = snapshot["summary"]
    lines = [
        f"banz-vuart-watch | ts={snapshot['timestamp_utc']} | "
        f"health={summ['overall_health']} | cards={summ['total_cards']} "
        f"(ok={summ['healthy_cards']} degraded={summ['degraded_cards']} "
        f"fault={summ['fault_cards']})",
        f"capabilities | bar0_vuart={caps['bar0_vuart']} "
        f"({caps['bar0_readable_cards']}/{caps['bar0_total_cards']}) | "
        f"hl_smi={caps['hl_smi'].get('status')} | "
        f"klog={caps['kernel_log'].get('source')}",
    ]
    if caps.get("bar0_permission_hint"):
        lines.append(f"permission_hint | {caps['bar0_permission_hint']}")

    for c in snapshot["cards"]:
        hl = c.get("hl_smi") or {}
        sysfs = c.get("sysfs") or {}
        temp = hl.get("temperature_c")
        pwr = hl.get("power_w")
        temp_s = f"{temp:.0f}C" if isinstance(temp, (int, float)) else "-"
        pwr_s = f"{pwr:.0f}W" if isinstance(pwr, (int, float)) else "-"
        ch_bytes = ",".join(
            f"{ch}={c['channels'][ch]['total_bytes']}B"
            for ch in CHANNEL_ORDER
            if ch in c["channels"]
        )
        lines.append(
            f"  card[{c['card_idx']}] accel={c['accel_idx']} mod={c['module_id']} "
            f"bdf={c['bdf']} dev={c['device_id']} health={c['health']} "
            f"status={sysfs.get('status', '-')} rst={sysfs.get('hard_reset_cnt', '-')} "
            f"temp={temp_s} pwr={pwr_s} bar0={'RO' if c['bar0_vuart']['readable'] else 'DENIED'} "
            f"vuart({ch_bytes})"
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "24/7 Read-Only Gaudi 2 VUART Firmware & Crash Health Monitor "
            "(zero /dev/accel* access)."
        )
    )
    p.add_argument(
        "--once",
        action="store_true",
        help="Capture one read-only snapshot, write --out JSON, and exit 0.",
    )
    p.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Polling interval in seconds for daemon mode (default: 1.0).",
    )
    p.add_argument(
        "--out",
        default=DEFAULT_OUT_PATH,
        help=f"Atomic JSON snapshot output path (default: {DEFAULT_OUT_PATH}).",
    )
    p.add_argument(
        "--no-write",
        action="store_true",
        help="Do not write JSON snapshot to disk.",
    )
    p.add_argument(
        "--bind",
        default=DEFAULT_BIND,
        help=(
            f"HTTP server bind address HOST:PORT for daemon mode "
            f"(default: {DEFAULT_BIND}; pass 'none' to disable)."
        ),
    )
    p.add_argument(
        "--ring-bytes",
        type=int,
        default=DEFAULT_RING_BYTES,
        help=f"Per-(card, channel) ring capacity in bytes (default: {DEFAULT_RING_BYTES}).",
    )
    p.add_argument(
        "--ring-lines",
        type=int,
        default=DEFAULT_RING_LINES,
        help=f"Per-(card, channel) max retained lines (default: {DEFAULT_RING_LINES}).",
    )
    p.add_argument(
        "--sys-pci",
        default="/sys/bus/pci/devices",
        help="PCI sysfs root (default: /sys/bus/pci/devices).",
    )
    p.add_argument(
        "--sys-accel",
        default="/sys/class/accel",
        help="Accel sysfs root (default: /sys/class/accel).",
    )
    p.add_argument(
        "--no-hl-smi",
        action="store_true",
        help="Disable hl-smi fallback query.",
    )
    p.add_argument(
        "--no-klog",
        action="store_true",
        help="Disable kernel log fallback scan.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON snapshot to stdout in --once mode.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    monitor = VuartMonitor(
        sys_pci_root=args.sys_pci,
        sys_accel_root=args.sys_accel,
        ring_bytes=args.ring_bytes,
        ring_lines=args.ring_lines,
        enable_hl_smi=not args.no_hl_smi,
        enable_klog=not args.no_klog,
    )

    try:
        if args.once:
            snap = monitor.poll_once()
            if not args.no_write and args.out:
                atomic_write_json(args.out, snap)
            if args.json:
                print(json.dumps(snap, indent=2))
            else:
                print(format_human_summary(snap))
            return 0

        stop_event = threading.Event()

        def _handle_sig(signum: int, _frame: Any) -> None:
            stop_event.set()

        signal.signal(signal.SIGINT, _handle_sig)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, _handle_sig)

        http_server: Optional[VuartHttpServer] = None
        http_thread: Optional[threading.Thread] = None

        # Initial snapshot before serving HTTP so /api/vuart is immediately warm.
        snap = monitor.poll_once()
        if not args.no_write and args.out:
            atomic_write_json(args.out, snap)

        if args.bind and args.bind.strip().lower() not in ("none", "off", ""):
            host, port = parse_bind_address(args.bind)
            http_server = VuartHttpServer((host, port), monitor)
            http_thread = threading.Thread(
                target=http_server.serve_forever,
                kwargs={"poll_interval": 0.25},
                name="vuart-http",
                daemon=True,
            )
            http_thread.start()

        interval = max(0.05, float(args.interval))
        try:
            while not stop_event.wait(interval):
                snap = monitor.poll_once()
                if not args.no_write and args.out:
                    atomic_write_json(args.out, snap)
        finally:
            if http_server is not None:
                http_server.shutdown()
                http_server.server_close()
            if http_thread is not None:
                http_thread.join(timeout=2.0)
        return 0
    finally:
        monitor.close()


if __name__ == "__main__":
    sys.exit(main())
