#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline TP4 MoE repacker for DeepSeek V4.1 1214 `.bnzw` packs (`banz_dsv41_repack_tp4_moe.py`).

Reads a 4 rank EP4 pack (`rank0..3.bnzw` + `manifest.json`: 96 whole routed experts a rank, intermediate 2304) and
writes a pack whose routed experts are sharded along the intermediate dim instead: all 384 experts on every rank, 576
wide, with `w1` and `w3` stored back to back. It holds the same number of weight bytes a rank as the source
(384 x 576 == 96 x 2304).

NOT RUNNABLE YET: nothing in the engine can run a TP4-sharded pack today, so writing one needs
`--allow-unrunnable-tp4`. The 576-wide side of `w2` is refused or cut short by `banz_dsv4_dec_rmw_2op_f8` Mode 1, by
the boot swizzle and by `banz_dsv4_mxfp4_vmoe_f8`, and tools/banz_dsv41_session.hpp looks experts up as
`4 * local + rank` and reads them 2304 wide, so it would misread this pack. Until those take a 64-wide tail and the
session reads `moe_layout`, only the `--contig-w13-only` pack is usable. On a card the sharded form is also not bit
equal to EP4: the SwiGLU output is quantized per row over a rank's 576 values, not over all 2304.

What moves, for every `layers.L.ffn.experts.E` (MXFP4: I8 weights with two E2M1 values a byte, linear nibbles with the
even value in the low nibble, and F8_E8M0 scales, one per 32 values along the input dim; shapes as stored, in bytes):
  w1, w3  weight [2304, 2560] / scale [2304, 160]: rank r keeps rows    [576 r, 576 (r + 1))
  w2      weight [5120, 1152] / scale [5120, 72]:  rank r keeps columns [288 r, 288 (r + 1)) / [18 r, 18 (r + 1))
A rank's 576 values start on a byte and on a group of 32, so every slice is a plain byte slice and no value, nibble or
scale is recomputed. This only holds for the linear nibbles of a pack on disk: the engine swizzles weights in card
memory at boot in 128 byte tiles, and a swizzled image must never be resharded.

Layout of the routed experts in each rank file, after every other tensor (which stays byte for byte, in source order):
  per layer, per expert in id order: [w1.weight][w3.weight][w1.scale][w3.scale][w2.weight][w2.scale]
Every part is a multiple of 256 B, so the block has no padding, `w3` sits at `w1 + nbytes(w1)` for weights and scales,
and one stride (the block size) steps from expert to expert for all four tensor kinds: the checks
tools/banz_dsv41_session.hpp runs before it takes the contiguous `w13` path. The TOC of every rank and the manifest
carry `moe_layout` (`tp4_shard_576_contig_w13`) and a `moe_repack` block with the exact sizes and offsets, plus
`runtime_ready` and what the runtime still lacks. The pack's `ep` flag stays as in the source: the MTP block's experts
keep their owner rank, and `moe_layout` alone says how the routed experts of the layers are stored.

`--contig-w13-only` keeps the EP4 sharding (96 experts x 2304 a rank) and only applies the layout; the session's
existing check then takes its contiguous `w13` path with no other change.
The MTP block's experts, dense weights, norms, embeddings and the files next to the rank files are not touched.

Usage:
  python3 banz_dsv41_repack_tp4_moe.py --src-dir <ep4_pack> --dst-dir <ep4_contig_pack> --contig-w13-only [--jobs 8]
  python3 banz_dsv41_repack_tp4_moe.py --src-dir <ep4_pack> --dst-dir <tp4_pack> --dry-run
  python3 banz_dsv41_repack_tp4_moe.py --src-dir <ep4_pack> --dst-dir <tp4_pack> --allow-unrunnable-tp4
  python3 banz_dsv41_repack_tp4_moe.py --src-dir <ep4_pack> --dst-dir <pack> --verify-only
Exit codes: 0 done, 1 verification failed, 2 refused (nothing usable was written), 3 file system error.
"""
from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import shutil
import struct
import sys
import threading
import time
from typing import Any, Callable, Iterable
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
import banz_pack as bp  # noqa: E402  (the one definition of the `.bnzw` format)

ROUTED_RE = re.compile(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123]\.(?:weight|scale))")
RANK_FILE_RE = re.compile(r"rank\d+\.bnzw(?:\.tmp)?")
BLOCK_ORDER = ("w1.weight", "w3.weight", "w1.scale", "w3.scale", "w2.weight", "w2.scale")
PART_DTYPE = {"weight": "I8", "scale": "F8_E8M0"}
GROUP = 32  # values one UE8M0 scale covers
COPY_CHUNK = 16 * 1024 * 1024
REPACK_VERSION = 1
EXIT_OK, EXIT_VERIFY_FAILED, EXIT_REFUSED, EXIT_IO_ERROR = 0, 1, 2, 3
TP_RUNTIME_NEEDS = (
    "banz_dsv4_dec_rmw_2op_f8 Mode 1 with a 64-wide tail (SwiGLU returns when inter & 255, the w2 unpack drops 64)",
    "banz_mxfp4_swizzle_inplace_u8 with a 64-wide tail (returns when bytes_k & 127)",
    "banz_dsv4_mxfp4_vmoe_f8 Mode 1 with a 64-wide K tail",
    "tools/banz_dsv41_session.hpp: read moe_layout, look up all experts on every rank, size them by local_inter",
)


class RepackRefused(ValueError):
    """The inputs cannot be repacked exactly; nothing usable was written."""


class VerifyFailed(ValueError):
    """A written pack does not match its source or its own layout rules."""


@dataclass(frozen=True)
class MoeGeometry:
    world: int
    hidden: int
    full_inter: int
    layers: tuple[int, ...]
    experts: int

    @property
    def local_inter(self) -> int:
        return self.full_inter // self.world


def shard_axis(part: str) -> int:
    """`w2` is split along its input (columns), `w1` and `w3` along their output (rows)."""
    return 1 if part.startswith("w2") else 0


def full_shape(geom: MoeGeometry, part: str) -> list[int]:
    """Stored [rows, bytes a row] of one unsharded routed expert tensor."""
    name, kind = part.split(".")
    out_dim, in_dim = (geom.hidden, geom.full_inter) if name == "w2" else (geom.full_inter, geom.hidden)
    return [out_dim, in_dim // 2 if kind == "weight" else in_dim // GROUP]


def local_shape(geom: MoeGeometry, part: str, tp_shard: bool) -> list[int]:
    shape = full_shape(geom, part)
    if tp_shard:
        shape[shard_axis(part)] //= geom.world
    return shape


def part_bytes(geom: MoeGeometry, tp_shard: bool) -> dict[str, int]:
    """Bytes of each tensor of one expert as a rank stores it."""
    return {part: math.prod(local_shape(geom, part, tp_shard)) for part in BLOCK_ORDER}


def layout_name(geom: MoeGeometry, tp_shard: bool) -> str:
    if tp_shard:
        return f"tp{geom.world}_shard_{geom.local_inter}_contig_w13"
    return f"ep{geom.world}_contig_w13"


def expert_tensor_name(layer: int, gid: int, part: str) -> str:
    return f"layers.{layer}.ffn.experts.{gid}.{part}"


def crc_text(crc: int) -> str:
    return f"0x{crc & 0xFFFFFFFF:08x}"


class PositionalFile:
    """One file shared by the worker threads: `os.pread` / `os.pwrite` where the platform has them, else a locked seek."""

    def __init__(self, path: Path, writable: bool = False, size: int | None = None) -> None:
        flags = (os.O_RDWR | os.O_CREAT | os.O_TRUNC) if writable else os.O_RDONLY
        self.path = path
        self._fd = os.open(path, flags | getattr(os, "O_BINARY", 0), 0o644)
        self._lock = None if hasattr(os, "pread") else threading.Lock()
        if size is not None:
            os.ftruncate(self._fd, size)

    def _read_once(self, offset: int, nbytes: int) -> bytes:
        if self._lock is None:
            return os.pread(self._fd, nbytes, offset)
        with self._lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            return os.read(self._fd, nbytes)

    def _write_once(self, offset: int, data: memoryview) -> int:
        if self._lock is None:
            return os.pwrite(self._fd, data, offset)
        with self._lock:
            os.lseek(self._fd, offset, os.SEEK_SET)
            return os.write(self._fd, data)

    def read_at(self, offset: int, nbytes: int) -> bytes:
        chunks: list[bytes] = []
        got = 0
        while got < nbytes:
            chunk = self._read_once(offset + got, nbytes - got)
            if not chunk:
                raise RepackRefused(f"{self.path}: file ends {nbytes - got} B short of a tensor at offset {offset}")
            chunks.append(chunk)
            got += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def write_at(self, offset: int, data: bytes | memoryview) -> None:
        view = memoryview(data).cast("B")
        done = 0
        while done < len(view):
            done += self._write_once(offset + done, view[done:])

    def close(self, sync: bool = False) -> None:
        if self._fd < 0:
            return
        if sync:
            os.fsync(self._fd)
        os.close(self._fd)
        self._fd = -1


@dataclass
class RankFile:
    path: Path
    rank: int
    world: int
    flags: int
    toc: dict[str, Any]
    data_offset: int
    data_bytes: int
    by_name: dict[str, dict[str, Any]] = field(default_factory=dict)


def read_rank_file(path: Path) -> RankFile:
    """Header and TOC of one v2 rank file, with the TOC checked against its CRC (payload CRCs are checked as read)."""
    if not path.is_file():
        raise RepackRefused(f"missing rank file {path}")
    with path.open("rb") as f:
        raw_head = f.read(bp.HEADER_SIZE + bp.HEADER_V2_EXT_SIZE)
        if len(raw_head) != bp.HEADER_SIZE + bp.HEADER_V2_EXT_SIZE:
            raise RepackRefused(f"{path}: shorter than a .bnzw v2 header")
        magic, version, flags, rank, world, align, count, toc_off, toc_len, data_off, data_bytes = struct.unpack(
            bp.HEADER_FMT, raw_head[:bp.HEADER_SIZE])
        if magic != bp.MAGIC or version != bp.VERSION or align != bp.ALIGN:
            raise RepackRefused(f"{path}: not a .bnzw v2 file with {bp.ALIGN} B alignment (repack needs per tensor CRC32)")
        f.seek(toc_off)
        raw_toc = f.read(toc_len)
    toc_crc = struct.unpack(bp.HEADER_V2_EXT_FMT, raw_head[bp.HEADER_SIZE:])[0]
    if len(raw_toc) != toc_len or bp.crc32_update(raw_toc) != toc_crc:
        raise RepackRefused(f"{path}: TOC CRC32 mismatch, the file is damaged")
    toc = json.loads(raw_toc.decode("utf-8"))
    tensors = toc.get("tensors")
    if not isinstance(tensors, list) or len(tensors) != count:
        raise RepackRefused(f"{path}: header lists {count} tensors, the TOC another number")
    if data_off + data_bytes > path.stat().st_size:
        raise RepackRefused(f"{path}: payload runs past the end of the file")
    by_name = {t["name"]: t for t in tensors}
    if len(by_name) != len(tensors):
        raise RepackRefused(f"{path}: duplicate tensor names in the TOC")
    return RankFile(path, rank, world, flags, toc, data_off, data_bytes, by_name)


@dataclass
class SourcePack:
    root: Path
    manifest: dict[str, Any]
    ranks: list[RankFile]

    @property
    def world(self) -> int:
        return len(self.ranks)


def load_pack(root: Path) -> SourcePack:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise RepackRefused(f"no manifest.json in {root}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    world = int(manifest.get("world_size", 0))
    if world not in (2, 4, 8):
        raise RepackRefused(f"{manifest_path}: world_size {world} is not 2, 4 or 8")
    ranks = [read_rank_file(root / f"rank{r}.bnzw") for r in range(world)]
    for r, rf in enumerate(ranks):
        if rf.rank != r or rf.world != world:
            raise RepackRefused(f"{rf.path}: header says rank {rf.rank} of {rf.world}, expected rank {r} of {world}")
    return SourcePack(root, manifest, ranks)


def collect_routed(pack: SourcePack) -> dict[tuple[int, int], dict[str, int]]:
    """{(layer, expert id): {part: owner rank}} of every routed expert tensor, refusing a tensor on two ranks."""
    found: dict[tuple[int, int], dict[str, int]] = {}
    for rf in pack.ranks:
        for name in rf.by_name:
            m = ROUTED_RE.fullmatch(name)
            if m is None:
                continue
            parts = found.setdefault((int(m.group(1)), int(m.group(2))), {})
            if m.group(3) in parts:
                raise RepackRefused(f"{name} is stored on ranks {parts[m.group(3)]} and {rf.rank}: not an EP pack")
            parts[m.group(3)] = rf.rank
    if not found:
        raise RepackRefused(f"{pack.root}: no layers.*.ffn.experts.* tensors, nothing to repack")
    return found


def check_expert_entry(rf: RankFile, name: str, part: str, geom: MoeGeometry) -> None:
    t = rf.by_name[name]
    want_shape = full_shape(geom, part)
    want_dtype = PART_DTYPE[part.split(".")[1]]
    if t["dtype"] != want_dtype:
        raise RepackRefused(f"{name}: dtype {t['dtype']}, the repack needs FP4 experts ({want_dtype}); "
                            "pack the checkpoint with deepseek_v41.experts.storage = fp4_e2m1")
    if list(t["shape"]) != want_shape or int(t["nbytes"]) != math.prod(want_shape):
        raise RepackRefused(f"{name}: shape {t['shape']} ({t['nbytes']} B), expected {want_shape}")
    if t.get("shard_mode") != "ep":
        raise RepackRefused(f"{name}: shard_mode {t.get('shard_mode')!r}, the source must hold whole experts (ep)")
    if "layout" in t or "fused_splits" in t:
        raise RepackRefused(f"{name}: stored with layout {t.get('layout')!r} / fused splits, not the checkpoint's "
                            "row order; the byte slices would cut the wrong values")
    if "crc32" not in t:
        raise RepackRefused(f"{name}: no CRC32 in the TOC, the source cannot be checked while it is read")


def discover_geometry(pack: SourcePack) -> MoeGeometry:
    """The routed expert grid of an EP source pack, refusing anything the byte slices would not reshard exactly."""
    for rf in pack.ranks:
        if "moe_repack" in rf.toc:
            raise RepackRefused(f"{rf.path} is already repacked ({rf.toc.get('moe_layout')}); "
                                "start from the original EP pack")
    routed = collect_routed(pack)
    world = pack.world
    layers = tuple(sorted({layer for layer, _ in routed}))
    experts = max(gid for _, gid in routed) + 1
    first = pack.ranks[0].by_name.get(expert_tensor_name(layers[0], 0, "w1.weight"))
    if first is None or len(first["shape"]) != 2:
        raise RepackRefused(f"{pack.root}: rank 0 holds no 2D {expert_tensor_name(layers[0], 0, 'w1.weight')}")
    geom = MoeGeometry(world, int(first["shape"][1]) * 2, int(first["shape"][0]), layers, experts)
    if experts % world or geom.hidden % GROUP or geom.full_inter % (world * GROUP):
        raise RepackRefused(f"{experts} experts, hidden {geom.hidden}, intermediate {geom.full_inter}: every rank "
                            f"needs whole experts and whole groups of {GROUP} at world {world}")
    for layer in layers:
        for gid in range(experts):
            owners = routed.get((layer, gid), {})
            for part in BLOCK_ORDER:
                name = expert_tensor_name(layer, gid, part)
                if owners.get(part) != gid % world:
                    raise RepackRefused(f"{name}: found on rank {owners.get(part)}, expected on rank {gid % world}")
                check_expert_entry(pack.ranks[gid % world], name, part, geom)
    return geom


@dataclass
class DstTensor:
    entry: dict[str, Any]
    src_rank: int
    src_name: str
    slice_index: int | None = None  # None: the whole source tensor


def routed_tensor(pack: SourcePack, geom: MoeGeometry, rank: int, layer: int, gid: int, part: str,
                  tp_shard: bool) -> DstTensor:
    name = expert_tensor_name(layer, gid, part)
    src_rank = gid % geom.world
    entry = {k: v for k, v in pack.ranks[src_rank].by_name[name].items() if k not in ("offset", "crc32")}
    if not tp_shard:
        return DstTensor(entry, src_rank, name)
    shape = local_shape(geom, part, tp_shard=True)
    entry.update(shape=shape, nbytes=math.prod(shape), global_shape=full_shape(geom, part), shard_mode="shard",
                 shard_axis=shard_axis(part), shard_index=rank)
    return DstTensor(entry, src_rank, name, slice_index=rank)


def plan_rank(pack: SourcePack, geom: MoeGeometry, rank: int, tp_shard: bool) -> list[DstTensor]:
    """Every tensor of one output rank in file order, offsets assigned: the untouched tensors in source order, then
    the routed experts layer by layer in id order, each as one contiguous block."""
    plan = [DstTensor({k: v for k, v in t.items() if k not in ("offset", "crc32")}, rank, t["name"])
            for t in pack.ranks[rank].toc["tensors"] if ROUTED_RE.fullmatch(t["name"]) is None]
    gids = range(geom.experts) if tp_shard else range(rank, geom.experts, geom.world)
    for layer in geom.layers:
        for gid in gids:
            plan.extend(routed_tensor(pack, geom, rank, layer, gid, part, tp_shard) for part in BLOCK_ORDER)
    cursor = 0
    for t in plan:
        t.entry["offset"] = bp.align_up(cursor, bp.ALIGN)
        cursor = t.entry["offset"] + int(t.entry["nbytes"])
    return plan


def layer_block_offsets(entries: dict[str, dict[str, Any]], geom: MoeGeometry, gids: list[int],
                        tp_shard: bool) -> list[list[int]]:
    """[[layer, offset of its first expert block]] after proving the layout the engine's contiguous `w13` path needs:
    every part where the block order puts it, so `w3` follows `w1` with no gap and one stride serves every kind."""
    sizes = part_bytes(geom, tp_shard)
    stride = sum(sizes.values())
    if any(n % bp.ALIGN for n in sizes.values()) or stride >= 2 ** 32:
        raise RepackRefused(f"expert tensor sizes {sizes} are not multiples of {bp.ALIGN} B (or the block passes 4 GiB): "
                            "w1 and w3 cannot sit back to back in a .bnzw file")
    out: list[list[int]] = []
    for layer in geom.layers:
        base = int(entries[expert_tensor_name(layer, gids[0], BLOCK_ORDER[0])]["offset"])
        for slot, gid in enumerate(gids):
            want = base + slot * stride
            for part in BLOCK_ORDER:
                t = entries.get(expert_tensor_name(layer, gid, part))
                if t is None or int(t["offset"]) != want or int(t["nbytes"]) != sizes[part]:
                    raise VerifyFailed(f"{expert_tensor_name(layer, gid, part)}: not at offset {want} with "
                                       f"{sizes[part]} B, the routed experts of layer {layer} are not contiguous")
                want += sizes[part]
        out.append([layer, base])
    return out


def rank_gids(geom: MoeGeometry, rank: int, tp_shard: bool) -> list[int]:
    return list(range(geom.experts)) if tp_shard else list(range(rank, geom.experts, geom.world))


def moe_meta(geom: MoeGeometry, tp_shard: bool) -> dict[str, Any]:
    """The layout facts every rank shares (the `moe_repack` block of the TOC and the manifest)."""
    sizes = part_bytes(geom, tp_shard)
    offsets, cursor = {}, 0
    for part in BLOCK_ORDER:
        offsets[part] = cursor
        cursor += sizes[part]
    return {
        "version": REPACK_VERSION,
        "mode": "tp_shard" if tp_shard else "ep_contig",
        "world_size": geom.world,
        "hidden": geom.hidden,
        "full_inter": geom.full_inter,
        "local_inter": geom.local_inter if tp_shard else geom.full_inter,
        "num_experts": geom.experts,
        "experts_per_rank": geom.experts if tp_shard else geom.experts // geom.world,
        "layers": list(geom.layers),
        "nibble_layout": "linear_low_nibble_even",
        "expert_block_order": list(BLOCK_ORDER),
        "part_bytes": sizes,
        "part_offset_in_block": offsets,
        "expert_stride_bytes": cursor,
        "w13_weight_bytes": sizes["w1.weight"] + sizes["w3.weight"],
        "w13_scale_bytes": sizes["w1.scale"] + sizes["w3.scale"],
        "mtp_experts": "ep",  # untouched: whole experts on their owner rank
        "runtime_ready": not tp_shard,
        "runtime_needs": list(TP_RUNTIME_NEEDS) if tp_shard else [],
    }


def encode_toc(toc: dict[str, Any]) -> tuple[bytes, int]:
    """(TOC JSON bytes, data offset): the data offset sits inside the JSON, so iterate until its digits settle."""
    toc_offset = bp.HEADER_SIZE + bp.HEADER_V2_EXT_SIZE
    data_offset = -1
    for _ in range(6):
        raw = json.dumps(toc, separators=(",", ":")).encode("utf-8")
        settled = bp.align_up(toc_offset + len(raw), bp.ALIGN)
        if settled == data_offset:
            return raw, data_offset
        data_offset = settled
        toc["data_offset"] = data_offset
    raise RepackRefused("the TOC data offset did not settle")


@dataclass
class RankOutput:
    rank: int
    src: RankFile
    plan: list[DstTensor]
    toc: dict[str, Any]
    toc_len: int
    data_offset: int
    data_bytes: int

    @property
    def file_bytes(self) -> int:
        return self.data_offset + self.data_bytes


def build_rank_output(pack: SourcePack, geom: MoeGeometry, rank: int, tp_shard: bool) -> RankOutput:
    plan = plan_rank(pack, geom, rank, tp_shard)
    for t in plan:
        t.entry["crc32"] = bp.CRC_PLACEHOLDER
    entries = {t.entry["name"]: t.entry for t in plan}
    meta = moe_meta(geom, tp_shard)
    meta["layer_block_offsets"] = layer_block_offsets(entries, geom, rank_gids(geom, rank, tp_shard), tp_shard)
    src = pack.ranks[rank]
    data_bytes = bp.align_up(plan[-1].entry["offset"] + int(plan[-1].entry["nbytes"]), bp.ALIGN)
    toc = dict(src.toc)
    toc.update(tensors=[t.entry for t in plan], data_bytes=data_bytes, moe_layout=layout_name(geom, tp_shard),
               moe_repack=meta)
    raw, data_offset = encode_toc(toc)
    return RankOutput(rank, src, plan, toc, len(raw), data_offset, data_bytes)


def take_slice(buf: bytes, shape: list[int], axis: int, index: int, parts: int) -> bytes | memoryview:
    """Part `index` of `parts` of a [rows, bytes a row] tensor along `axis`: rows are one byte range, columns a gather."""
    rows, cols = shape
    if axis == 0:
        step = rows // parts * cols
        return memoryview(buf)[index * step:(index + 1) * step]
    np = bp._require_numpy()
    width = cols // parts
    grid = np.frombuffer(buf, np.uint8).reshape(rows, cols)
    return np.ascontiguousarray(grid[:, index * width:(index + 1) * width]).tobytes()


@dataclass
class Job:
    """One source tensor and every output tensor cut from it."""
    src_rank: int
    src_entry: dict[str, Any]
    targets: list[tuple[int, DstTensor]] = field(default_factory=list)


def build_jobs(pack: SourcePack, outputs: list[RankOutput]) -> list[Job]:
    jobs: dict[tuple[int, str], Job] = {}
    for out in outputs:
        for t in out.plan:
            key = (t.src_rank, t.src_name)
            if key not in jobs:
                jobs[key] = Job(t.src_rank, pack.ranks[t.src_rank].by_name[t.src_name])
            jobs[key].targets.append((out.rank, t))
    return sorted(jobs.values(), key=lambda j: (j.src_rank, int(j.src_entry["offset"])))


@dataclass
class PackIo:
    src: list[PositionalFile]
    src_data_offsets: list[int]
    dst: list[PositionalFile]
    dst_data_offsets: list[int]
    check_src_crc: bool
    world: int


def check_source_crc(job: Job, crc: int, io: PackIo) -> None:
    if io.check_src_crc and crc != bp.parse_crc32_value(job.src_entry["crc32"]):
        raise RepackRefused(f"{job.src_entry['name']} on source rank {job.src_rank}: CRC32 {crc_text(crc)} does not "
                            f"match the TOC ({job.src_entry['crc32']}); the source pack is damaged")


def copy_whole(job: Job, io: PackIo, write: bool) -> None:
    """Stream one untouched tensor to its targets in chunks, checking the source CRC on the way."""
    base = io.src_data_offsets[job.src_rank] + int(job.src_entry["offset"])
    nbytes = int(job.src_entry["nbytes"])
    crc = 0
    for pos in range(0, nbytes, COPY_CHUNK):
        chunk = io.src[job.src_rank].read_at(base + pos, min(COPY_CHUNK, nbytes - pos))
        crc = zlib.crc32(chunk, crc)
        for dst_rank, t in job.targets if write else ():
            io.dst[dst_rank].write_at(io.dst_data_offsets[dst_rank] + int(t.entry["offset"]) + pos, chunk)
    check_source_crc(job, crc & 0xFFFFFFFF, io)
    for _, t in job.targets:
        t.entry["crc32"] = crc_text(crc)


def copy_slices(job: Job, io: PackIo, write: bool) -> None:
    """Read one routed expert tensor once and cut every rank's slice from it."""
    buf = io.src[job.src_rank].read_at(io.src_data_offsets[job.src_rank] + int(job.src_entry["offset"]),
                                       int(job.src_entry["nbytes"]))
    check_source_crc(job, zlib.crc32(buf) & 0xFFFFFFFF, io)
    for dst_rank, t in job.targets:
        piece = take_slice(buf, list(job.src_entry["shape"]), int(t.entry["shard_axis"]), int(t.slice_index), io.world)
        if len(piece) != int(t.entry["nbytes"]):
            raise RepackRefused(f"{t.entry['name']}: slice is {len(piece)} B, planned {t.entry['nbytes']} B")
        t.entry["crc32"] = crc_text(zlib.crc32(piece))
        if write:
            io.dst[dst_rank].write_at(io.dst_data_offsets[dst_rank] + int(t.entry["offset"]), piece)


def run_job(job: Job, io: PackIo, write: bool) -> int:
    """Fill the CRC32 of every target of `job` (and write the bytes when `write`); returns the bytes produced."""
    if any(t.slice_index is not None for _, t in job.targets):
        copy_slices(job, io, write)
    else:
        copy_whole(job, io, write)
    return sum(int(t.entry["nbytes"]) for _, t in job.targets)


def run_jobs(jobs: list[Job], io: PackIo, workers: int, write: bool, progress: Callable[[int], None]) -> None:
    """Run every job on a thread pool; the first failure cancels what has not started and is raised."""
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures: list[Future[int]] = [pool.submit(run_job, job, io, write) for job in jobs]
        completed = False
        try:
            for fut in as_completed(futures):
                progress(fut.result())
            completed = True
        finally:
            if not completed:
                for fut in futures:
                    fut.cancel()


def finish_rank_file(out: RankOutput, handle: PositionalFile) -> dict[str, Any]:
    """Write the header, the TOC CRC and the final TOC (every tensor CRC filled) and return the manifest row."""
    raw = json.dumps(out.toc, separators=(",", ":")).encode("utf-8")
    if len(raw) != out.toc_len:
        raise RepackRefused(f"rank {out.rank}: TOC length changed after the CRC fill ({len(raw)} != {out.toc_len})")
    toc_offset = bp.HEADER_SIZE + bp.HEADER_V2_EXT_SIZE
    header = struct.pack(bp.HEADER_FMT, bp.MAGIC, bp.VERSION, out.src.flags, out.rank, out.src.world, bp.ALIGN,
                         len(out.plan), toc_offset, len(raw), out.data_offset, out.data_bytes)
    toc_crc = bp.crc32_update(raw)
    handle.write_at(0, header + struct.pack(bp.HEADER_V2_EXT_FMT, toc_crc, 0) + raw)
    return {"rank": out.rank, "file": f"rank{out.rank}.bnzw", "version": bp.VERSION, "file_bytes": out.file_bytes,
            "toc_crc32": crc_text(toc_crc), "data_offset": out.data_offset, "data_bytes": out.data_bytes,
            "tensor_count": len(out.plan)}


def tree_bytes(item: Path) -> int:
    """Bytes a copy of `item` takes (a link is followed, as the copy fallback would follow it)."""
    if item.is_dir():
        return sum(p.stat().st_size for p in item.rglob("*") if p.is_file())
    return item.stat().st_size if item.exists() else 0


def carry_aux_item(item: Path, target: Path, link: bool) -> None:
    """One file or folder that sits next to the rank files: a link in the source stays a link to the same place, a
    real file is copied (or linked with `link`). Where the system refuses links the item is copied, with a warning."""
    if target.is_symlink() or target.is_file():
        target.unlink()
    elif target.is_dir():
        shutil.rmtree(target)
    if item.is_symlink() or link:
        try:
            target.symlink_to(item.resolve(), target_is_directory=item.is_dir())
            return
        except OSError as err:
            print(f"[repack] WARNING: cannot link {target.name} ({err}); copying {tree_bytes(item)} B instead",
                  file=sys.stderr, flush=True)
    if item.is_dir():
        shutil.copytree(item, target)
    else:
        shutil.copy2(item, target)


def aux_items(src: Path) -> list[Path]:
    """Everything next to the rank files that belongs to the pack (engram table link, vision sidecar, ...)."""
    return [item for item in sorted(src.iterdir())
            if item.name != "manifest.json" and RANK_FILE_RE.fullmatch(item.name) is None]


def carry_aux(src: Path, dst: Path, link: bool) -> list[str]:
    for item in aux_items(src):
        carry_aux_item(item, dst / item.name, link)
    return [item.name for item in aux_items(src)]


def build_manifest(pack: SourcePack, geom: MoeGeometry, tp_shard: bool, outputs: list[RankOutput],
                   rows: list[dict[str, Any]], aux: list[str]) -> dict[str, Any]:
    meta = moe_meta(geom, tp_shard)
    meta["layer_block_offsets_by_rank"] = [out.toc["moe_repack"]["layer_block_offsets"] for out in outputs]
    meta["extra_weight_bytes_per_rank"] = [out.data_bytes - out.src.data_bytes for out in outputs]
    meta["aux_files"] = aux
    meta["source"] = {"ep": bool(pack.manifest.get("ep")), "moe_layout": pack.manifest.get("moe_layout"),
                      "toc_crc32": [r.get("toc_crc32") for r in pack.manifest.get("ranks", [])]}
    manifest = dict(pack.manifest)
    manifest.update(ranks=rows, moe_layout=layout_name(geom, tp_shard), moe_repack=meta)
    return manifest


def describe_plan(geom: MoeGeometry, tp_shard: bool, outputs: list[RankOutput]) -> list[str]:
    meta = moe_meta(geom, tp_shard)
    lines = [f"[repack] layout={layout_name(geom, tp_shard)} world={geom.world} layers={len(geom.layers)} "
             f"experts={geom.experts} ({meta['experts_per_rank']} a rank) hidden={geom.hidden} "
             f"intermediate {geom.full_inter} -> {meta['local_inter']} expert stride {meta['expert_stride_bytes']} B"]
    for out in outputs:
        lines.append(f"[repack] rank{out.rank}: {len(out.plan)} tensors, {out.file_bytes} B "
                     f"({out.file_bytes / 2 ** 30:.3f} GiB), extra weight bytes per rank: "
                     f"{out.data_bytes - out.src.data_bytes}")
    if tp_shard:
        lines.append("[repack] NOT RUNNABLE YET, the runtime still needs: " + "; ".join(TP_RUNTIME_NEEDS))
    return lines


def check_destination(src: Path, dst: Path, need_bytes: int, force: bool) -> None:
    """Refuse a destination that is, holds or sits inside the source, that already holds a pack (without `force`),
    or that lacks room for the rank files plus a full copy of the files next to them."""
    src_real, dst_real = src.resolve(), dst.resolve()
    if dst_real == src_real or src_real in dst_real.parents or dst_real in src_real.parents:
        raise RepackRefused("--dst-dir must be a directory outside the source pack that does not contain it; the "
                            "repack never edits a pack in place")
    taken = [p.name for p in [dst / "manifest.json", *dst.glob("rank*.bnzw"), *(dst / i.name for i in aux_items(src))]
             if p.exists() or p.is_symlink()]
    if taken and not force:
        raise RepackRefused(f"{dst} already holds {', '.join(sorted(set(taken))[:4])}; pass --force to replace them")
    probe = dst
    while not probe.exists():
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    need = need_bytes + sum(tree_bytes(item) for item in aux_items(src))
    if free < need:
        raise RepackRefused(f"{dst} has {free} B free, the pack and the files next to it need {need} B")


class ProgressLine:
    """Thread safe byte counter that prints a line about every 5 percent."""

    def __init__(self, total: int, quiet: bool) -> None:
        self._total, self._quiet, self._done, self._mark = max(1, total), quiet, 0, 0
        self._lock = threading.Lock()
        self._t0 = time.monotonic()

    def __call__(self, nbytes: int) -> None:
        with self._lock:
            self._done += nbytes
            step = self._done * 20 // self._total
            if self._quiet or step == self._mark:
                return
            self._mark = step
            rate = self._done / 2 ** 30 / max(1e-6, time.monotonic() - self._t0)
            print(f"[repack] {step * 5:3d}% {self._done / 2 ** 30:.2f} GiB ({rate:.2f} GiB/s)", flush=True)


def open_io(pack: SourcePack, outputs: list[RankOutput], dst_paths: list[Path] | None, check_src_crc: bool) -> PackIo:
    src = [PositionalFile(rf.path) for rf in pack.ranks]
    dst = [PositionalFile(p, writable=True, size=o.file_bytes) for p, o in zip(dst_paths or [], outputs)]
    return PackIo(src, [rf.data_offset for rf in pack.ranks], dst, [o.data_offset for o in outputs], check_src_crc,
                  pack.world)


def close_io(io: PackIo, sync: bool) -> None:
    for handle in io.src:
        handle.close()
    for handle in io.dst:
        handle.close(sync=sync)


def write_pack(pack: SourcePack, geom: MoeGeometry, tp_shard: bool, outputs: list[RankOutput], dst: Path,
               args: argparse.Namespace) -> None:
    """Write every rank to `rankN.bnzw.tmp`, publish them together, then the files next to them and the manifest."""
    dst.mkdir(parents=True, exist_ok=True)
    tmp_paths = [dst / f"rank{o.rank}.bnzw.tmp" for o in outputs]
    io = open_io(pack, outputs, tmp_paths, not args.skip_src_crc)
    closed = False
    try:
        jobs = build_jobs(pack, outputs)
        run_jobs(jobs, io, args.jobs, True, ProgressLine(sum(o.data_bytes for o in outputs), args.quiet))
        rows = [finish_rank_file(out, handle) for out, handle in zip(outputs, io.dst)]
        close_io(io, sync=True)
        closed = True
    finally:
        if not closed:
            close_io(io, sync=False)
            for path in tmp_paths:
                path.unlink(missing_ok=True)
    # A replaced pack loses its manifest and every old rank file first, so a publish that is cut short leaves
    # missing ranks and no manifest, never an old manifest beside new or mixed rank files.
    (dst / "manifest.json").unlink(missing_ok=True)
    for old in list(dst.glob("rank*.bnzw")):
        old.unlink()
    for path in tmp_paths:
        os.replace(path, path.with_suffix(""))
    aux = carry_aux(pack.root, dst, args.link_aux)
    manifest = build_manifest(pack, geom, tp_shard, outputs, rows, aux)
    bp.atomic_write_bytes(dst / "manifest.json", json.dumps(manifest, indent=2).encode("utf-8"))


def repack(args: argparse.Namespace) -> int:
    src, dst = Path(args.src_dir), Path(args.dst_dir)
    pack = load_pack(src)
    geom = discover_geometry(pack)
    tp_shard = not args.contig_w13_only
    outputs = [build_rank_output(pack, geom, rank, tp_shard) for rank in range(pack.world)]
    if not args.quiet or args.dry_run:
        print("\n".join(describe_plan(geom, tp_shard, outputs)), flush=True)
    if args.dry_run:
        print("[repack] dry run: nothing written", flush=True)
        return EXIT_OK
    if tp_shard and not args.allow_unrunnable_tp4:
        raise RepackRefused("a TP-sharded pack cannot run yet (" + "; ".join(TP_RUNTIME_NEEDS) + "). Use "
                            "--contig-w13-only for the pack today's engine runs, or pass --allow-unrunnable-tp4 to "
                            "write this one for kernel bring-up")
    check_destination(src, dst, sum(o.file_bytes for o in outputs), args.force)
    t0 = time.monotonic()
    write_pack(pack, geom, tp_shard, outputs, dst, args)
    if not args.quiet:
        print(f"[repack] done in {time.monotonic() - t0:.1f} s: {dst}", flush=True)
    return EXIT_OK


def geometry_from_meta(meta: dict[str, Any]) -> tuple[MoeGeometry, bool]:
    geom = MoeGeometry(int(meta["world_size"]), int(meta["hidden"]), int(meta["full_inter"]),
                       tuple(int(x) for x in meta["layers"]), int(meta["num_experts"]))
    return geom, meta.get("mode") == "tp_shard"


def verify_layout(dst_pack: SourcePack) -> tuple[MoeGeometry, bool]:
    """Every rank file whole (all CRCs), tagged alike, and laid out the way its own `moe_repack` block says."""
    metas = [rf.toc.get("moe_repack") for rf in dst_pack.ranks]
    if any(m is None for m in metas):
        raise VerifyFailed(f"{dst_pack.root}: a rank has no moe_repack block, this is not a repacked pack")
    geom, tp_shard = geometry_from_meta(metas[0])
    want = moe_meta(geom, tp_shard)
    for rf, meta in zip(dst_pack.ranks, metas):
        try:
            bp.verify_bnzw_file(rf.path)
        except (ValueError, EOFError) as err:
            raise VerifyFailed(str(err)) from err
        offsets = layer_block_offsets(rf.by_name, geom, rank_gids(geom, rf.rank, tp_shard), tp_shard)
        if {k: meta.get(k) for k in want} != want or meta.get("layer_block_offsets") != offsets:
            raise VerifyFailed(f"{rf.path}: moe_repack block does not describe the tensors in the file")
        if {rf.toc.get("moe_layout"), dst_pack.manifest.get("moe_layout")} != {layout_name(geom, tp_shard)}:
            raise VerifyFailed(f"{rf.path}: moe_layout tag differs from {layout_name(geom, tp_shard)}")
    return geom, tp_shard


TOC_KEYS = ("name", "dtype", "shape", "global_shape", "shard_mode", "shard_axis", "shard_index", "offset", "nbytes",
            "crc32")


def compare_with_source(src_pack: SourcePack, dst_pack: SourcePack, geom: MoeGeometry, tp_shard: bool,
                        args: argparse.Namespace) -> None:
    """Recompute every tensor's bytes from the source (CRC32 of each copy and each slice) and hold the written TOCs
    to that plan: names, order, shapes, offsets and contents."""
    if discover_geometry(src_pack) != geom:
        raise VerifyFailed(f"{dst_pack.root} was not cut from {src_pack.root}: the expert grids differ")
    outputs = [build_rank_output(src_pack, geom, rank, tp_shard) for rank in range(src_pack.world)]
    io = open_io(src_pack, outputs, None, not args.skip_src_crc)
    try:
        run_jobs(build_jobs(src_pack, outputs), io, args.jobs, False,
                 ProgressLine(sum(o.data_bytes for o in outputs), args.quiet))
    finally:
        close_io(io, sync=False)
    for out, rf in zip(outputs, dst_pack.ranks):
        got = rf.toc["tensors"]
        if len(got) != len(out.plan) or rf.data_bytes != out.data_bytes:
            raise VerifyFailed(f"{rf.path}: {len(got)} tensors in {rf.data_bytes} B, the source gives "
                               f"{len(out.plan)} in {out.data_bytes} B")
        for have, want in zip(got, out.plan):
            for key in TOC_KEYS:
                if have.get(key) != want.entry.get(key):
                    raise VerifyFailed(f"{rf.path}: {want.entry['name']} {key} is {have.get(key)!r}, the source "
                                       f"gives {want.entry.get(key)!r}")


def verify(args: argparse.Namespace) -> int:
    try:
        dst_pack = load_pack(Path(args.dst_dir))
    except RepackRefused as err:  # a pack under test that cannot even be opened has failed its check
        raise VerifyFailed(str(err)) from err
    geom, tp_shard = verify_layout(dst_pack)
    if args.src_dir:
        compare_with_source(load_pack(Path(args.src_dir)), dst_pack, geom, tp_shard, args)
    if not args.quiet:
        scope = "layout and contents against the source" if args.src_dir else "layout and CRCs (no --src-dir given)"
        print(f"[repack] verify OK: {layout_name(geom, tp_shard)}, {scope}", flush=True)
    return EXIT_OK


def parse_args(argv: Iterable[str] | None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Reshard the routed FP4 experts of a DeepSeek V4.1 EP4 .bnzw pack along "
                                             "the intermediate dim (TP4) with w1 and w3 stored back to back.")
    ap.add_argument("--src-dir", help="EP pack: rank0..N.bnzw and manifest.json (never modified)")
    ap.add_argument("--dst-dir", required=True, help="Output pack directory")
    ap.add_argument("--contig-w13-only", action="store_true", help="Keep whole experts on their rank, only lay w1 and "
                    "w3 back to back")
    ap.add_argument("--allow-unrunnable-tp4", action="store_true", help="Write the TP-sharded pack although no "
                    "kernel or session can run it yet (see the module docstring)")
    ap.add_argument("--dry-run", action="store_true", help="Plan and print the layout, write nothing")
    ap.add_argument("--verify-only", action="store_true", help="Check --dst-dir (against --src-dir when given)")
    ap.add_argument("--jobs", type=int, default=min(bp.MAX_CPU_JOBS, os.cpu_count() or 1), help="Worker threads")
    ap.add_argument("--force", action="store_true", help="Replace a pack that already sits in --dst-dir")
    ap.add_argument("--skip-src-crc", action="store_true", help="Do not check source tensor CRC32s while reading")
    ap.add_argument("--link-aux", action="store_true", help="Link the files next to the rank files instead of copying")
    ap.add_argument("--quiet", action="store_true", help="No progress output")
    args = ap.parse_args(None if argv is None else list(argv))
    if not args.verify_only and not args.src_dir:
        ap.error("--src-dir is required unless --verify-only is given")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        return verify(args) if args.verify_only else repack(args)
    except VerifyFailed as err:
        print(f"VERIFY FAILED: {err}", file=sys.stderr)
        return EXIT_VERIFY_FAILED
    except RepackRefused as err:
        print(f"REFUSED: {err}", file=sys.stderr)
        return EXIT_REFUSED
    except OSError as err:
        print(f"FILE SYSTEM ERROR: {err}", file=sys.stderr)
        return EXIT_IO_ERROR


if __name__ == "__main__":
    raise SystemExit(main())
