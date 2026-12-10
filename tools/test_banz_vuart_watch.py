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
"""Unit and integration tests for banz_vuart_watch.py."""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
import struct
import subprocess
import threading
from typing import Any, Dict, List, Tuple
from urllib.error import HTTPError
from urllib.request import urlopen

import pytest

import banz_vuart_watch as vw


# ---------------------------------------------------------------------------
# Mock Hardware & Sysfs Fixtures
# ---------------------------------------------------------------------------


class MockBar0Mailboxes:
    """In-memory mock Gaudi 2 PCIE_WRAP BAR0 VUART mailbox page (RX_0..2, TX_0..2)."""

    def __init__(self) -> None:
        self.regs: Dict[int, int] = {off: 0 for off in vw.VUART_REGISTERS.values()}
        self.read_counts: Dict[int, int] = {off: 0 for off in vw.VUART_REGISTERS.values()}
        self.closed = False

    def set_rx_word(self, channel: str, word: int) -> None:
        rx_off, _tx_off = vw.VUART_CHANNELS[channel]
        self.regs[rx_off] = word & 0xFFFFFFFF

    def set_tx_word(self, channel: str, word: int) -> None:
        _rx_off, tx_off = vw.VUART_CHANNELS[channel]
        self.regs[tx_off] = word & 0xFFFFFFFF

    def set_rx_ascii4(self, channel: str, chunk: bytes) -> None:
        assert 1 <= len(chunk) <= 4
        padded = chunk + b"\x00" * (4 - len(chunk))
        word = struct.unpack("<I", padded)[0]
        self.set_rx_word(channel, word)

    def read_u32(self, reg_offset: int) -> int:
        if self.closed:
            raise RuntimeError("MockBar0Mailboxes closed")
        self.read_counts[reg_offset] = self.read_counts.get(reg_offset, 0) + 1
        return self.regs.get(reg_offset, 0)

    def close(self) -> None:
        self.closed = True


def _create_mock_sysfs(
    root: Path,
    cards: List[Dict[str, Any]],
    include_non_gaudi: bool = True,
) -> Tuple[Path, Path]:
    pci_root = root / "sys_pci"
    accel_root = root / "sys_accel"
    pci_root.mkdir(parents=True, exist_ok=True)
    accel_root.mkdir(parents=True, exist_ok=True)

    if include_non_gaudi:
        other_name = "0000_00_01.0" if os.name == "nt" else "0000:00:01.0"
        other = pci_root / other_name
        other.mkdir(exist_ok=True)
        (other / "pci_addr").write_text("0000:00:01.0\n", encoding="utf-8")
        (other / "vendor").write_text("0x8086\n", encoding="utf-8")
        (other / "device").write_text("0x1234\n", encoding="utf-8")

    for spec in cards:
        bdf = spec["bdf"]
        dir_name = bdf.replace(":", "_") if os.name == "nt" else bdf
        dev_dir = pci_root / dir_name
        dev_dir.mkdir(parents=True, exist_ok=True)
        (dev_dir / "pci_addr").write_text(bdf + "\n", encoding="utf-8")
        (dev_dir / "vendor").write_text(
            spec.get("vendor", "0x1da3") + "\n", encoding="utf-8"
        )
        (dev_dir / "device").write_text(
            spec.get("device", "0x1020") + "\n", encoding="utf-8"
        )
        (dev_dir / "device_type").write_text(
            spec.get("device_type", "GAUDI2") + "\n", encoding="utf-8"
        )
        (dev_dir / "status").write_text(
            spec.get("status", "Operational") + "\n", encoding="utf-8"
        )
        (dev_dir / "module_id").write_text(
            str(spec.get("module_id", 0)) + "\n", encoding="utf-8"
        )
        (dev_dir / "hard_reset_cnt").write_text(
            str(spec.get("hard_reset_cnt", 0)) + "\n", encoding="utf-8"
        )
        (dev_dir / "clk_cur_freq_mhz").write_text("1650\n", encoding="utf-8")
        (dev_dir / "clk_max_freq_mhz").write_text("1650\n", encoding="utf-8")
        (dev_dir / "cpucp_ver").write_text("arcmgmt-1.24.0\n", encoding="utf-8")
        (dev_dir / "fw_os_ver").write_text("Zephyr-3.7.1\n", encoding="utf-8")

        fatal_cnt = spec.get("aer_fatal", 0)
        nonfatal_cnt = spec.get("aer_nonfatal", 0)
        (dev_dir / "aer_dev_fatal").write_text(
            f"Undefined 0\nDLP {fatal_cnt}\nTOTAL_ERR_FATAL {fatal_cnt}\n",
            encoding="utf-8",
        )
        (dev_dir / "aer_dev_nonfatal").write_text(
            f"Undefined 0\nTLP {nonfatal_cnt}\nTOTAL_ERR_NONFATAL {nonfatal_cnt}\n",
            encoding="utf-8",
        )
        (dev_dir / "aer_dev_correctable").write_text(
            "RxErr 0\nTOTAL_ERR_COR 0\n",
            encoding="utf-8",
        )
        (dev_dir / "resource0").write_bytes(b"\x00" * 16)

        if "accel_idx" in spec and spec["accel_idx"] is not None:
            accel_entry = accel_root / f"accel{spec['accel_idx']}"
            accel_entry.mkdir(parents=True, exist_ok=True)
            link_path = accel_entry / "device"
            if not link_path.exists() and not link_path.is_symlink():
                try:
                    os.symlink(dev_dir, link_path, target_is_directory=True)
                except (OSError, NotImplementedError):
                    pass

    # Add a control node entry to verify it is ignored
    (accel_root / "accel_controlD0").mkdir(exist_ok=True)
    return pci_root, accel_root


# ---------------------------------------------------------------------------
# Tests: P0-2 Verified Gaudi 2 PCIE_WRAP Constants & Ring Buffer Wrap-Around
# ---------------------------------------------------------------------------


def test_hardware_constants_verified_gaudi2_pcie_wrap() -> None:
    assert vw.VUART_BAR_OFFSET == 0x4000000
    assert vw.VUART_CFG_OFFSET == 0x4C01000
    assert vw.PAGE_OFFSET == 0x8C01000
    assert vw.PAGE_OFFSET == ((0x4000000 + 0x4C01000) & ~4095)

    assert vw.VUART_RX_REGISTERS == {
        "VUART_RX_0": 0x100,
        "VUART_RX_1": 0x104,
        "VUART_RX_2": 0x108,
    }
    assert vw.VUART_TX_REGISTERS == {
        "VUART_TX_0": 0x10C,
        "VUART_TX_1": 0x110,
        "VUART_TX_2": 0x114,
    }
    assert vw.VUART_CHANNELS == {
        "VUART0": (0x100, 0x10C),
        "VUART1": (0x104, 0x110),
        "VUART2": (0x108, 0x114),
    }


def test_ring_buffer_wrap_around_and_order() -> None:
    ring = vw.ChannelRingBuffer(capacity_bytes=20, max_lines=3)
    assert ring.used_bytes == 0
    assert ring.read_bytes() == b""
    assert not ring.wrapped

    ring.write_bytes(b"line1\nline2\n")
    assert ring.used_bytes == 12
    assert ring.total_bytes == 12
    assert ring.dropped_bytes == 0
    assert not ring.wrapped
    assert ring.read_bytes() == b"line1\nline2\n"

    ring.write_bytes(b"line3\nline4\n")
    assert ring.wrapped is True
    assert ring.used_bytes == 20
    assert ring.total_bytes == 24
    assert ring.dropped_bytes == 4
    assert ring.read_bytes() == b"1\nline2\nline3\nline4\n"
    assert ring.get_lines() == ["line2", "line3", "line4"]

    ring.write_bytes(b"ABCDEFGHIJKLMNOPQRSTUVWXYZ0123")
    assert ring.used_bytes == 20
    assert ring.total_bytes == 54
    assert ring.dropped_bytes == 34
    assert ring.read_bytes() == b"KLMNOPQRSTUVWXYZ0123"


def test_ring_buffer_partial_lines_and_crash_detection() -> None:
    ring = vw.ChannelRingBuffer(capacity_bytes=512, max_lines=10)
    ring.write_bytes(b"[VUART0] boot ok\r\n[VUART0] RAZWI ")
    assert ring.alert_count == 0
    assert ring.get_lines(include_partial=False) == ["[VUART0] boot ok"]
    assert ring.get_lines(include_partial=True) == ["[VUART0] boot ok", "[VUART0] RAZWI "]

    ring.write_bytes(b"detected at MME0\r\n")
    assert ring.alert_count == 1
    assert "RAZWI detected at MME0" in ring.alerts[0]["message"]


# ---------------------------------------------------------------------------
# Tests: P0-2 Non-Spinning Mailbox Sampling & Real MmapBar0Reader
# ---------------------------------------------------------------------------


def test_mailbox_sampling_no_bit0_spin_flood_and_change_detection() -> None:
    mb = MockBar0Mailboxes()
    ring = vw.ChannelRingBuffer(capacity_bytes=512)
    rx_off, tx_off = vw.VUART_CHANNELS["VUART0"]

    # Set bit 0 == 1 in both RX and TX words (would trigger 4096-iter spin flood on bogus 16550!)
    mb.set_rx_word("VUART0", 0xCAFE0001)
    mb.set_tx_word("VUART0", 0xBEEF0001)

    for i in range(5):
        res = vw.sample_vuart_channel(mb, "VUART0", rx_off, tx_off, ring)
        assert res.bus_error is False
        assert res.rx_word == 0xCAFE0001
        assert res.tx_word == 0xBEEF0001
        if i == 0:
            assert res.rx_changed is True
            assert res.tx_changed is True
        else:
            assert res.rx_changed is False
            assert res.tx_changed is False

    # Strictly 1 RX read + 1 TX read per poll (5 total each, ZERO spin flooding!)
    assert mb.read_counts[rx_off] == 5
    assert mb.read_counts[tx_off] == 5
    assert ring.rx_change_count == 1
    assert ring.tx_change_count == 1
    assert ring.get_lines() == ["[VUART0] rx=0xcafe0001"]

    # Feed printable ASCII chunks across mailbox changes -> assembles line & triggers crash alert!
    for chunk in (b"RAZW", b"I fa", b"ult\n"):
        mb.set_rx_ascii4("VUART0", chunk)
        res = vw.sample_vuart_channel(mb, "VUART0", rx_off, tx_off, ring)
        assert res.rx_changed is True
    assert ring.get_lines()[-1] == "RAZWI fault"
    assert ring.alert_count == 1


def test_mailbox_bus_error_detection() -> None:
    mb = MockBar0Mailboxes()
    mb.set_rx_word("VUART1", vw.PCIE_BUS_ERROR_WORD)
    ring = vw.ChannelRingBuffer(capacity_bytes=128)
    rx_off, tx_off = vw.VUART_CHANNELS["VUART1"]
    res = vw.sample_vuart_channel(mb, "VUART1", rx_off, tx_off, ring)
    assert res.bus_error is True
    assert ring.bus_error_count == 1
    assert ring.alert_count == 1
    assert ring.total_bytes == 0

    mb.set_rx_word("VUART1", 0)
    mb.set_tx_word("VUART1", vw.PCIE_BUS_ERROR_WORD)
    res2 = vw.sample_vuart_channel(mb, "VUART1", rx_off, tx_off, ring)
    assert res2.bus_error is True
    assert ring.bus_error_count == 2


def test_mmap_bar0_reader_readonly_and_exact_page_offset(tmp_path: Path) -> None:
    bar0_file = tmp_path / "resource0"
    with bar0_file.open("wb") as fh:
        fh.seek(vw.PAGE_OFFSET + vw.VUART_PAGE_SIZE - 1)
        fh.write(b"\x00")
        # Write all 6 verified Gaudi 2 PCIE_WRAP VUART_RX_0..2 & VUART_TX_0..2 dwords
        fh.seek(vw.PAGE_OFFSET + 0x100)
        fh.write(struct.pack("<6I", 0x11110001, 0x22220002, 0x33330003,
                             0xAAAA0004, 0xBBBB0005, 0xCCCC0006))

    with vw.MmapBar0Reader(bar0_file, page_offset=vw.PAGE_OFFSET) as rdr:
        assert rdr.read_u32(vw.VUART_RX_REGISTERS["VUART_RX_0"]) == 0x11110001
        assert rdr.read_u32(vw.VUART_RX_REGISTERS["VUART_RX_1"]) == 0x22220002
        assert rdr.read_u32(vw.VUART_RX_REGISTERS["VUART_RX_2"]) == 0x33330003
        assert rdr.read_u32(vw.VUART_TX_REGISTERS["VUART_TX_0"]) == 0xAAAA0004
        assert rdr.read_u32(vw.VUART_TX_REGISTERS["VUART_TX_1"]) == 0xBBBB0005
        assert rdr.read_u32(vw.VUART_TX_REGISTERS["VUART_TX_2"]) == 0xCCCC0006

        with pytest.raises(ValueError):
            rdr.read_u32(0x101)
        with pytest.raises(ValueError):
            rdr.read_u32(vw.VUART_PAGE_SIZE)

    tiny = tmp_path / "tiny_res0"
    tiny.write_bytes(b"\x00" * 64)
    with pytest.raises(OSError):
        vw.MmapBar0Reader(tiny, page_offset=vw.PAGE_OFFSET)


# ---------------------------------------------------------------------------
# Tests: P1-8 Strict Gaudi 2 Device ID Discovery & Graceful EACCES Fallback
# ---------------------------------------------------------------------------


def test_p1_8_discovery_strictly_rejects_gaudi1_and_gaudi3(tmp_path: Path) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[
            {"bdf": "0000:10:00.0", "device": "0x1000", "device_type": "GAUDI", "accel_idx": 0},
            {"bdf": "0000:20:00.0", "device": "0x1060", "device_type": "GAUDI3", "accel_idx": 1},
            {"bdf": "0000:30:00.0", "device": "0x1061", "device_type": "GAUDI3", "accel_idx": 2},
            {"bdf": "0000:40:00.0", "device": "0x1020", "device_type": "GAUDI2", "accel_idx": 3},
            {"bdf": "0000:50:00.0", "device": "0x1021", "device_type": "GAUDI2", "accel_idx": 4},
        ],
    )
    devs = vw.discover_gaudi2_devices(sys_pci_root=pci_root, sys_accel_root=accel_root)
    assert [d.bdf for d in devs] == ["0000:40:00.0", "0000:50:00.0"]
    assert all(d.device_id in vw.GAUDI2_PCI_DEVICE_IDS for d in devs)


def test_discovery_and_graceful_eacces_fallback(tmp_path: Path) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[
            {"bdf": "0000:19:00.0", "device": "0x1020", "module_id": 2, "accel_idx": 0},
            {
                "bdf": "0000:43:00.0",
                "device": "0x1021",
                "module_id": 0,
                "accel_idx": 4,
                "hard_reset_cnt": 1,
                "aer_fatal": 2,
            },
        ],
    )
    kern_log = tmp_path / "kern.log"
    kern_log.write_text(
        "Dec 10 02:00:01 host kernel: normal boot line\n"
        "Dec 10 02:01:00 host kernel: habanalabs hl4: RAZWI detected on 0000:43:00.0\n",
        encoding="utf-8",
    )

    def _deny_bar0(_dev: vw.Gaudi2DeviceInfo) -> vw.Bar0Reader:
        raise PermissionError(errno.EACCES, "Permission denied")

    def _mock_subprocess(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "hl-smi":
            csv_out = (
                "index, module_id, bus_id, temperature.aip [C], power.draw [W], "
                "memory.used [MiB], memory.total [MiB], utilization.aip [%], driver_version\n"
                "0, 2, 0000:19:00.0, 31 C, 75 W, 98304 MiB, 98304 MiB, 12 %, 1.24.2\n"
                "4, 0, 0000:43:00.0, 40 C, 82 W, 4096 MiB, 98304 MiB, 0 %, 1.24.2\n"
            )
            return subprocess.CompletedProcess(cmd, 0, stdout=csv_out, stderr="")
        if cmd[0] == "dmesg":
            return subprocess.CompletedProcess(
                cmd, 1, stdout="", stderr="dmesg: read kernel buffer failed: Operation not permitted"
            )
        if cmd[0] == "journalctl":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No journal files")
        return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="unknown")

    mon = vw.VuartMonitor(
        sys_pci_root=pci_root,
        sys_accel_root=accel_root,
        kern_log_path=kern_log,
        reader_factory=_deny_bar0,
        subprocess_runner=_mock_subprocess,
    )
    try:
        snap = mon.poll_once()
    finally:
        mon.close()

    assert snap["read_only"] is True
    assert snap["touches_dev_accel"] is False
    assert snap["capabilities"]["bar0_vuart"] == "fallback_eacces"
    assert snap["capabilities"]["bar0_readable_cards"] == 0
    assert snap["capabilities"]["bar0_total_cards"] == 2
    assert snap["capabilities"]["bar0_permission_hint"] is not None
    assert snap["capabilities"]["hl_smi"]["status"] == "available"
    assert snap["capabilities"]["kernel_log"]["source"] == str(kern_log)

    assert snap["summary"]["total_cards"] == 2
    assert snap["summary"]["healthy_cards"] == 1
    assert snap["summary"]["fault_cards"] == 1
    assert snap["summary"]["overall_health"] == "fault"
    assert snap["summary"]["kernel_crash_lines"] == 1

    c0, c1 = snap["cards"]
    assert c0["bdf"] == "0000:19:00.0"
    assert c0["health"] == "ok"
    assert c0["bar0_vuart"]["readable"] is False
    assert "EACCES" in c0["bar0_vuart"]["error"]
    assert c0["hl_smi"]["temperature_c"] == 31.0

    assert c1["bdf"] == "0000:43:00.0"
    assert c1["health"] == "fault"
    assert any("hard_reset_cnt=1" in r for r in c1["health_reasons"])
    assert any("aer_fatal=2" in r for r in c1["health_reasons"])


# ---------------------------------------------------------------------------
# Tests: P2 Regressions (Stable BDF Ring Key, Transient Retry, Live tail_lines)
# ---------------------------------------------------------------------------


def test_p2_transient_bar0_error_retries_and_recovers(tmp_path: Path) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[{"bdf": "0000:19:00.0", "device": "0x1020", "module_id": 4, "accel_idx": 6}],
    )
    mb = MockBar0Mailboxes()
    mb.set_rx_word("VUART0", 0x12345678)
    attempts = {"count": 0}

    def _flaky_factory(_dev: vw.Gaudi2DeviceInfo) -> vw.Bar0Reader:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise OSError(errno.EIO, "Transient BAR0 I/O error")
        return mb

    mon = vw.VuartMonitor(
        sys_pci_root=pci_root,
        sys_accel_root=accel_root,
        enable_hl_smi=False,
        enable_klog=False,
        reader_factory=_flaky_factory,
    )
    try:
        snap1 = mon.poll_once()
        assert snap1["capabilities"]["bar0_vuart"] == "fallback_error"
        assert snap1["cards"][0]["bar0_vuart"]["readable"] is False

        # Second poll MUST retry opening BAR0 and succeed!
        snap2 = mon.poll_once()
        assert attempts["count"] == 2
        assert snap2["capabilities"]["bar0_vuart"] == "available"
        assert snap2["cards"][0]["bar0_vuart"]["readable"] is True
        assert snap2["cards"][0]["bar0_vuart"]["registers"]["VUART_RX_0"] == "0x12345678"
    finally:
        mon.close()


def test_p2_rings_keyed_by_stable_bdf_and_live_tail_lines(tmp_path: Path) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[{"bdf": "0000:50:00.0", "device": "0x1020", "module_id": 5, "accel_idx": 7}],
    )
    mb_map: Dict[str, MockBar0Mailboxes] = {
        "0000:50:00.0": MockBar0Mailboxes(),
        "0000:10:00.0": MockBar0Mailboxes(),
    }

    mon = vw.VuartMonitor(
        sys_pci_root=pci_root,
        sys_accel_root=accel_root,
        ring_bytes=32768,
        ring_lines=200,
        enable_hl_smi=False,
        enable_klog=False,
        reader_factory=lambda dev: mb_map[dev.bdf],
    )
    try:
        mon.poll_once()
        # Inject 120 lines into 0000:50:00.0's VUART0 live ring (exceeds default 50-line snapshot!)
        ring50 = mon._rings[("0000:50:00.0", "VUART0")]
        for i in range(120):
            ring50.write_bytes(f"msg-{i:03d}\n".encode("ascii"))

        snap_poll = mon.poll_once()
        # Default snapshot has 50 lines, but get_snapshot(tail_lines=100) slices LIVE ring -> 100 lines!
        assert len(snap_poll["cards"][0]["channels"]["VUART0"]["tail_lines"]) == 50
        snap_100 = mon.get_snapshot(card_idx=0, channel="VUART0", tail_lines=100)
        lines_100 = snap_100["cards"][0]["channels"]["VUART0"]["tail_lines"]
        assert len(lines_100) == 100
        assert lines_100[0] == "msg-020"
        assert lines_100[-1] == "msg-119"

        # Now add an earlier-sorting card 0000:10:00.0 so 0000:50:00.0 shifts from card_idx=0 -> 1!
        _create_mock_sysfs(
            tmp_path,
            cards=[{"bdf": "0000:10:00.0", "device": "0x1020", "module_id": 4, "accel_idx": 6}],
            include_non_gaudi=False,
        )
        snap_reordered = mon.poll_once()
        by_bdf = {c["bdf"]: c for c in snap_reordered["cards"]}
        assert by_bdf["0000:10:00.0"]["card_idx"] == 0
        assert by_bdf["0000:50:00.0"]["card_idx"] == 1
        # Ring history stayed attached to 0000:50:00.0 (NOT leaked to 0000:10:00.0)!
        assert by_bdf["0000:10:00.0"]["channels"]["VUART0"]["total_lines"] == 0
        assert by_bdf["0000:50:00.0"]["channels"]["VUART0"]["total_lines"] == 120
    finally:
        mon.close()


# ---------------------------------------------------------------------------
# Tests: Atomic JSON, HTTP API & CLI
# ---------------------------------------------------------------------------


def test_atomic_write_json(tmp_path: Path) -> None:
    out_file = tmp_path / "nested" / "vuart_status.json"
    vw.atomic_write_json(out_file, {"v": 1, "status": "first"})
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"v": 1, "status": "first"}

    vw.atomic_write_json(out_file, {"v": 2, "status": "second"})
    assert json.loads(out_file.read_text(encoding="utf-8")) == {"v": 2, "status": "second"}

    leftovers = [p.name for p in out_file.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_http_endpoints_api_vuart_and_health(tmp_path: Path) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[
            {"bdf": "0000:19:00.0", "device": "0x1020", "module_id": 2, "accel_idx": 0},
        ],
    )
    mock_mb = MockBar0Mailboxes()
    mock_mb.set_rx_word("VUART0", 0x0A314F4B)  # "KO1\n"
    mock_mb.set_tx_word("VUART0", 0x00000001)

    mon = vw.VuartMonitor(
        sys_pci_root=pci_root,
        sys_accel_root=accel_root,
        enable_hl_smi=False,
        enable_klog=False,
        reader_factory=lambda _dev: mock_mb,
    )
    mon.poll_once()
    ring0 = mon._rings[("0000:19:00.0", "VUART0")]
    ring0.write_bytes(b"boot line 2\nboot line 3\n")
    mon.poll_once()

    srv = vw.VuartHttpServer(("127.0.0.1", 0), mon)
    host, port = srv.server_address
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    t.start()
    try:
        with urlopen(f"http://{host}:{port}/health", timeout=5) as resp:
            assert resp.status == 200
            health = json.loads(resp.read().decode("utf-8"))
            assert health["status"] == "ok"
            assert health["bar0_vuart"] == "available"
            assert health["total_cards"] == 1

        with urlopen(f"http://{host}:{port}/api/vuart", timeout=5) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert len(data["cards"]) == 1
            assert data["vuart_spec"]["bar_offset"] == "0x4000000"
            assert data["vuart_spec"]["cfg_offset"] == "0x4c01000"
            assert data["vuart_spec"]["page_offset"] == "0x8c01000"
            assert data["cards"][0]["channels"]["VUART0"]["tail_lines"] == [
                "KO1",
                "boot line 2",
                "boot line 3",
            ]
            assert data["cards"][0]["bar0_vuart"]["registers"]["VUART_TX_0"] == "0x00000001"

        with urlopen(f"http://{host}:{port}/api/vuart?card=0&channel=VUART0&tail=2", timeout=5) as resp:
            assert resp.status == 200
            filtered = json.loads(resp.read().decode("utf-8"))
            assert list(filtered["cards"][0]["channels"].keys()) == ["VUART0"]
            assert filtered["cards"][0]["channels"]["VUART0"]["tail_lines"] == [
                "boot line 2",
                "boot line 3",
            ]

        with pytest.raises(HTTPError) as exc_400:
            urlopen(f"http://{host}:{port}/api/vuart?card=notanint", timeout=5)
        assert exc_400.value.code == 400

        with pytest.raises(HTTPError) as exc_404:
            urlopen(f"http://{host}:{port}/nonexistent", timeout=5)
        assert exc_404.value.code == 404
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=2.0)
        mon.close()


def test_cli_once_mode_writes_json_and_exits_zero(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pci_root, accel_root = _create_mock_sysfs(
        tmp_path,
        cards=[
            {"bdf": "0000:19:00.0", "device": "0x1020", "module_id": 2, "accel_idx": 0},
        ],
    )
    out_path = tmp_path / "out" / "vuart.json"
    rc = vw.main(
        [
            "--once",
            "--sys-pci",
            str(pci_root),
            "--sys-accel",
            str(accel_root),
            "--out",
            str(out_path),
            "--no-hl-smi",
            "--no-klog",
            "--json",
        ]
    )
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    disk_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_payload["summary"]["total_cards"] == 1
    assert disk_payload["summary"]["total_cards"] == 1
    assert disk_payload["vuart_spec"]["bar_offset"] == "0x4000000"
    assert disk_payload["vuart_spec"]["cfg_offset"] == "0x4c01000"
    assert disk_payload["vuart_spec"]["page_offset"] == "0x8c01000"
