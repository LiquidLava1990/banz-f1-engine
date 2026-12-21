"""Offline TP4 MoE repacker (tools/banz_dsv41_repack_tp4_moe.py): a synthetic 4 rank EP4 `.bnzw` pack is written
here by an independent writer, repacked, and read back. The checks are byte level (rank slices concatenate to the
source tensors, every other tensor is untouched), layout level (w1 and w3 back to back, one expert stride a layer,
the checks tools/banz_dsv41_session.hpp runs at boot) and exact math (FP4 E2M1 values with UE8M0 group 32 scales in
rational arithmetic). Use: python -m pytest -q tests/test_banz_dsv41_repack_tp4_moe.py"""
from __future__ import annotations

from fractions import Fraction
import json
import math
from pathlib import Path
import random
import struct
import sys
import zlib

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import banz_dsv41_repack_tp4_moe as repack  # noqa: E402
import banz_pack  # noqa: E402

WORLD = 4
HIDDEN = 256
INTER = 128
LOCAL = INTER // WORLD
LAYERS = (0, 1)
EXPERTS = 8
ALIGN = 256
HEADER_FMT = "<8sIIIIIIQQQQ"
TP4 = "--allow-unrunnable-tp4"  # no kernel or session runs a TP-sharded pack yet, so writing one is opt in
E2M1 = (Fraction(0), Fraction(1, 2), Fraction(1), Fraction(3, 2), Fraction(2), Fraction(3), Fraction(4), Fraction(6))
PARTS = ("w1.weight", "w1.scale", "w2.weight", "w2.scale", "w3.weight", "w3.scale")  # checkpoint order: not contiguous
BLOCK = ("w1.weight", "w3.weight", "w1.scale", "w3.scale", "w2.weight", "w2.scale")


def part_shape(part: str, inter: int = INTER) -> list[int]:
    """Stored shape of one routed expert tensor: FP4 weights hold two values a byte, scales one byte per 32 values."""
    name, kind = part.split(".")
    out_rows, in_cols = (HIDDEN, inter) if name == "w2" else (inter, HIDDEN)
    return [out_rows, in_cols // 2] if kind == "weight" else [out_rows, in_cols // 32]


def expert_name(layer: int, gid: int, part: str, stage: str = "layers") -> str:
    return f"{stage}.{layer}.ffn.experts.{gid}.{part}"


def expert_payload(rng: random.Random, part: str) -> bytes:
    """Random FP4 nibbles, or UE8M0 scales near 2^0 so every value stays a small dyadic rational."""
    count = math.prod(part_shape(part))
    if part.endswith("weight"):
        return bytes(rng.getrandbits(8) for _ in range(count))
    return bytes(rng.randint(120, 127) for _ in range(count))


def entry(name: str, dtype: str, shape: list[int], payload: bytes, mode: str = "rep", axis: int = -1,
          index: int = 0, global_shape: list[int] | None = None) -> dict:
    return {"name": name, "dtype": dtype, "shape": shape, "global_shape": global_shape or shape,
            "shard_mode": mode, "shard_axis": axis, "shard_index": index, "payload": payload}


def rank_tensors(rank: int, seed: int) -> list[dict]:
    """One rank of an EP4 pack in checkpoint order: replicated and column sharded dense tensors around the experts."""
    rng = random.Random(seed * 1000 + rank)
    shared = random.Random(seed)
    out = [entry("embed.weight", "BF16", [40, HIDDEN], shared.randbytes(40 * HIDDEN * 2))]
    for layer in LAYERS:
        out.append(entry(f"layers.{layer}.attn.wq_b.weight", "F8_E4M3", [64, 32], rng.randbytes(64 * 32),
                         "shard", 0, rank, [256, 32]))
        out.append(entry(f"layers.{layer}.hc_attn_fn", "F32", [5], shared.randbytes(20)))
        for gid in range(rank, EXPERTS, WORLD):
            for part in PARTS:
                dtype = "I8" if part.endswith("weight") else "F8_E8M0"
                out.append(entry(expert_name(layer, gid, part), dtype, part_shape(part), expert_payload(rng, part),
                                 "ep", 0, rank))
        out.append(entry(f"layers.{layer}.ffn.gate.weight", "BF16", [EXPERTS, HIDDEN],
                         shared.randbytes(EXPERTS * HIDDEN * 2)))
    for gid in range(rank, WORLD * 2, WORLD):  # the MTP block keeps its EP experts
        for part in PARTS:
            dtype = "I8" if part.endswith("weight") else "F8_E8M0"
            out.append(entry(expert_name(0, gid, part, "mtp"), dtype, part_shape(part), expert_payload(rng, part),
                             "ep", 0, rank))
    out.append(entry("norm.weight", "BF16", [HIDDEN], shared.randbytes(HIDDEN * 2)))
    return out


def write_rank_file(path: Path, rank: int, tensors: list[dict], toc_extra: dict | None = None) -> dict:
    """An independent `.bnzw` v2 writer (64 B header, 8 B TOC CRC extension, JSON TOC, 256 B aligned payload)."""
    toc_tensors, payloads, cursor = [], [], 0
    for t in tensors:
        cursor = (cursor + ALIGN - 1) // ALIGN * ALIGN
        item = {k: v for k, v in t.items() if k != "payload"}
        item.update(offset=cursor, nbytes=len(t["payload"]), crc32=f"0x{zlib.crc32(t['payload']) & 0xFFFFFFFF:08x}")
        toc_tensors.append(item)
        payloads.append((cursor, t["payload"]))
        cursor += len(t["payload"])
    data_bytes = (cursor + ALIGN - 1) // ALIGN * ALIGN
    toc = {"format": "bnzw", "version": 2, "model_id": "synthetic-dsv41", "model_spec": "", "rank": rank,
           "world_size": WORLD, "ep": True, "align_bytes": ALIGN, "data_offset": 0, "data_bytes": data_bytes,
           "engram": {"enabled": False}, "diffusion": {"enabled": False}, "tensors": toc_tensors}
    toc.update(toc_extra or {})
    data_offset = 0
    for _ in range(4):
        toc["data_offset"] = data_offset
        raw = json.dumps(toc, separators=(",", ":")).encode("utf-8")
        data_offset = (72 + len(raw) + ALIGN - 1) // ALIGN * ALIGN
    raw = json.dumps(toc, separators=(",", ":")).encode("utf-8")
    blob = bytearray(data_offset + data_bytes)
    blob[:64] = struct.pack(HEADER_FMT, b"BNZW0001", 2, 4, rank, WORLD, ALIGN, len(toc_tensors), 72, len(raw),
                            data_offset, data_bytes)
    blob[64:72] = struct.pack("<II", zlib.crc32(raw) & 0xFFFFFFFF, 0)
    blob[72:72 + len(raw)] = raw
    for off, payload in payloads:
        blob[data_offset + off:data_offset + off + len(payload)] = payload
    path.write_bytes(bytes(blob))
    return {"rank": rank, "file": path.name, "version": 2, "file_bytes": len(blob),
            "toc_crc32": f"0x{zlib.crc32(raw) & 0xFFFFFFFF:08x}", "data_offset": data_offset,
            "data_bytes": data_bytes, "tensor_count": len(toc_tensors)}


def write_source_pack(root: Path, seed: int = 7, mutate=None) -> Path:
    """A 4 rank EP4 pack with a manifest, an engram host table and a vision sidecar. `mutate(rank, tensors)` edits one
    rank's tensor list before it is written."""
    src = root / "src"
    (src / "vision").mkdir(parents=True)
    (src / "vision" / "vision.bnzv").write_bytes(b"vision-sidecar" * 37)
    (src / "engram_host_table.bin").write_bytes(b"engram" * 512)
    reports = []
    for rank in range(WORLD):
        tensors = rank_tensors(rank, seed)
        if mutate is not None:
            mutate(rank, tensors)
        reports.append(write_rank_file(src / f"rank{rank}.bnzw", rank, tensors))
    manifest = {"format": "bnzw", "version": 2, "magic": "BNZW0001", "align_bytes": ALIGN, "model_id": "synthetic-dsv41",
                "world_size": WORLD, "ep": True, "ranks": reports, "engram": {"enabled": False},
                "diffusion": {"enabled": False}, "config": {"hidden_size": HIDDEN}}
    (src / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return src


def read_rank(path: Path) -> tuple[dict, dict[str, dict], bytes]:
    """(toc, entries by name, payload area) of one rank file, parsed straight from the bytes."""
    blob = path.read_bytes()
    head = struct.unpack(HEADER_FMT, blob[:64])
    toc = json.loads(blob[head[7]:head[7] + head[8]])
    assert zlib.crc32(blob[head[7]:head[7] + head[8]]) & 0xFFFFFFFF == struct.unpack("<II", blob[64:72])[0]
    return toc, {t["name"]: t for t in toc["tensors"]}, blob[head[9]:head[9] + head[10]]


def tensor_bytes(entries: dict[str, dict], data: bytes, name: str) -> bytes:
    t = entries[name]
    return data[t["offset"]:t["offset"] + t["nbytes"]]


def tensor_array(entries: dict[str, dict], data: bytes, name: str) -> np.ndarray:
    return np.frombuffer(tensor_bytes(entries, data, name), np.uint8).reshape(entries[name]["shape"])


def run(*argv: str) -> int:
    return repack.main([str(a) for a in argv])


@pytest.fixture()
def packs(tmp_path: Path) -> tuple[Path, Path]:
    src = write_source_pack(tmp_path)
    dst = tmp_path / "dst"
    assert run("--src-dir", src, "--dst-dir", dst, "--jobs", 3, "--quiet", TP4) == 0
    return src, dst


def fp4_values(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Exact values of an MXFP4 matrix as Fractions: linear nibbles (even value in the low nibble), E2M1 magnitude,
    sign in bit 3, one UE8M0 exponent per 32 values along the input dim."""
    rows, half = weight.shape
    nib = np.empty((rows, half * 2), np.uint8)
    nib[:, 0::2] = weight & 0x0F
    nib[:, 1::2] = weight >> 4
    out = np.empty(nib.shape, object)
    for r in range(rows):
        for c in range(half * 2):
            mag = E2M1[int(nib[r, c]) & 7] * Fraction(2) ** (int(scale[r, c // 32]) - 127)
            out[r, c] = -mag if nib[r, c] & 8 else mag
    return out


def swiglu_mid(w1: np.ndarray, w3: np.ndarray, x: np.ndarray) -> np.ndarray:
    """silu(w1 @ x) * (w3 @ x) a row at a time: the dots are exact, the float steps depend on the row alone."""
    gate, up = w1.dot(x), w3.dot(x)
    return np.array([Fraction(float(g) / (1.0 + math.exp(-float(g))) * float(u)) for g, u in zip(gate, up)], object)


def test_source_fixture_is_a_valid_bnzw_pack(tmp_path: Path) -> None:
    src = write_source_pack(tmp_path)
    for rank in range(WORLD):
        rep = banz_pack.verify_bnzw_file(src / f"rank{rank}.bnzw")
        assert rep["crc32_mode"] == "full" and rep["world_size"] == WORLD


def test_tp4_pack_is_valid_and_tagged(packs: tuple[Path, Path]) -> None:
    _, dst = packs
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["moe_layout"] == f"tp{WORLD}_shard_{LOCAL}_contig_w13"
    assert manifest["ep"] is True and manifest["world_size"] == WORLD  # the MTP block's experts stay EP
    assert manifest["moe_repack"]["local_inter"] == LOCAL and manifest["moe_repack"]["experts_per_rank"] == EXPERTS
    assert manifest["moe_repack"]["runtime_ready"] is False and len(manifest["moe_repack"]["runtime_needs"]) == 4
    for rank, info in enumerate(manifest["ranks"]):
        path = dst / info["file"]
        rep = banz_pack.verify_bnzw_file(path)
        assert rep["crc32_mode"] == "full" and rep["rank"] == rank
        assert info["file_bytes"] == path.stat().st_size and info["toc_crc32"] == rep["toc_crc32"]
        toc, entries, _ = read_rank(path)
        assert toc["ep"] is True and toc["moe_layout"] == manifest["moe_layout"]
        assert toc["moe_repack"]["mode"] == "tp_shard" and toc["moe_repack"]["mtp_experts"] == "ep"
        assert info["tensor_count"] == len(entries) == len(toc["tensors"])


def test_every_rank_holds_every_expert_at_local_width(packs: tuple[Path, Path]) -> None:
    _, dst = packs
    for rank in range(WORLD):
        _, entries, _ = read_rank(dst / f"rank{rank}.bnzw")
        for layer in LAYERS:
            for gid in range(EXPERTS):
                for part in PARTS:
                    t = entries[expert_name(layer, gid, part)]
                    axis = 1 if part.startswith("w2") else 0
                    want = part_shape(part)
                    want[axis] //= WORLD
                    assert t["shape"] == want and t["global_shape"] == part_shape(part)
                    assert (t["shard_mode"], t["shard_axis"], t["shard_index"]) == ("shard", axis, rank)
                    assert t["dtype"] == ("I8" if part.endswith("weight") else "F8_E8M0")


def test_rank_slices_concatenate_to_the_source_bits(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    dst_ranks = [read_rank(dst / f"rank{r}.bnzw") for r in range(WORLD)]
    for layer in LAYERS:
        for gid in range(EXPERTS):
            _, s_entries, s_data = read_rank(src / f"rank{gid % WORLD}.bnzw")
            for part in PARTS:
                name = expert_name(layer, gid, part)
                axis = 1 if part.startswith("w2") else 0
                joined = np.concatenate([tensor_array(e, d, name) for _, e, d in dst_ranks], axis=axis)
                assert joined.tobytes() == tensor_bytes(s_entries, s_data, name), name


def test_every_other_tensor_is_byte_identical(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    for rank in range(WORLD):
        _, s_entries, s_data = read_rank(src / f"rank{rank}.bnzw")
        _, d_entries, d_data = read_rank(dst / f"rank{rank}.bnzw")
        kept = [n for n in s_entries if not n.startswith("layers.") or ".ffn.experts." not in n]
        assert any(n.startswith("mtp.0.ffn.experts.") for n in kept)
        assert [n for n in d_entries if n in kept] == kept  # source order survives
        for name in kept:
            s, d = s_entries[name], d_entries[name]
            assert tensor_bytes(d_entries, d_data, name) == tensor_bytes(s_entries, s_data, name), name
            for key in ("dtype", "shape", "global_shape", "shard_mode", "shard_axis", "shard_index", "crc32"):
                assert d[key] == s[key], (name, key)
        assert len(d_entries) == len(kept) + len(LAYERS) * EXPERTS * len(PARTS)


def assert_contiguous_w13(entries: dict[str, dict], layer: int, gids: list[int]) -> dict[str, int]:
    """The boot checks of tools/banz_dsv41_session.hpp: w3 right behind w1 (weights and scales) and one stride per
    tensor kind across the rank's experts in id order. Returns the four strides."""
    first = {p: entries[expert_name(layer, gids[0], p)]["offset"] for p in PARTS}
    strides = {p: entries[expert_name(layer, gids[1], p)]["offset"] - first[p] for p in PARTS}
    for slot, gid in enumerate(gids):
        t = {p: entries[expert_name(layer, gid, p)] for p in PARTS}
        assert t["w3.weight"]["offset"] == t["w1.weight"]["offset"] + t["w1.weight"]["nbytes"]
        assert t["w3.scale"]["offset"] == t["w1.scale"]["offset"] + t["w1.scale"]["nbytes"]
        for part in PARTS:
            assert t[part]["offset"] == first[part] + slot * strides[part], (layer, gid, part)
    assert all(0 < s < 2 ** 32 for s in strides.values())
    return strides


def test_w13_is_contiguous_with_one_expert_stride(packs: tuple[Path, Path]) -> None:
    _, dst = packs
    for rank in range(WORLD):
        toc, entries, _ = read_rank(dst / f"rank{rank}.bnzw")
        meta = toc["moe_repack"]
        assert meta["expert_block_order"] == list(BLOCK)
        assert meta["expert_stride_bytes"] == sum(meta["part_bytes"][p] for p in BLOCK)
        for layer in LAYERS:
            strides = assert_contiguous_w13(entries, layer, list(range(EXPERTS)))
            assert set(strides.values()) == {meta["expert_stride_bytes"]}
            base = dict(map(tuple, meta["layer_block_offsets"]))[layer]
            for part in BLOCK:
                want = base + meta["part_offset_in_block"][part]
                assert entries[expert_name(layer, 0, part)]["offset"] == want


def test_no_extra_weight_bytes(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    s_manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    d_manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    for s, d in zip(s_manifest["ranks"], d_manifest["ranks"]):
        assert d["data_bytes"] == s["data_bytes"]  # 8 experts x 32 wide == 2 experts x 128 wide
    assert d_manifest["moe_repack"]["extra_weight_bytes_per_rank"] == [0] * WORLD


def test_fp4_e8m0_math_is_exact_across_the_four_ranks(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    rng = random.Random(11)
    x = np.array([Fraction(rng.randint(-8, 8), 4) for _ in range(HIDDEN)], object)
    dst_ranks = [read_rank(dst / f"rank{r}.bnzw") for r in range(WORLD)]
    for layer, gid in ((0, 0), (0, 5), (1, 3), (1, 6)):
        _, s_entries, s_data = read_rank(src / f"rank{gid % WORLD}.bnzw")

        def mats(entries: dict[str, dict], data: bytes) -> list[np.ndarray]:
            return [fp4_values(tensor_array(entries, data, expert_name(layer, gid, f"{w}.weight")),
                               tensor_array(entries, data, expert_name(layer, gid, f"{w}.scale")))
                    for w in ("w1", "w2", "w3")]

        w1, w2, w3 = mats(s_entries, s_data)
        full = w2.dot(swiglu_mid(w1, w3, x))
        total = np.array([Fraction(0)] * HIDDEN, object)
        for _, entries, data in dst_ranks:
            r1, r2, r3 = mats(entries, data)
            assert r1.shape == (LOCAL, HIDDEN) and r2.shape == (HIDDEN, LOCAL)
            total = total + r2.dot(swiglu_mid(r1, r3, x))
        assert any(v != 0 for v in full)
        assert list(total) == list(full), (layer, gid)


def test_contig_w13_only_keeps_ep4_sharding(tmp_path: Path) -> None:
    src = write_source_pack(tmp_path)
    dst = tmp_path / "contig"
    assert run("--src-dir", src, "--dst-dir", dst, "--contig-w13-only", "--quiet") == 0
    manifest = json.loads((dst / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["moe_layout"] == f"ep{WORLD}_contig_w13" and manifest["ep"] is True
    assert manifest["moe_repack"]["runtime_ready"] is True and manifest["moe_repack"]["runtime_needs"] == []
    for rank in range(WORLD):
        assert banz_pack.verify_bnzw_file(dst / f"rank{rank}.bnzw")["crc32_mode"] == "full"
        _, s_entries, s_data = read_rank(src / f"rank{rank}.bnzw")
        toc, d_entries, d_data = read_rank(dst / f"rank{rank}.bnzw")
        assert toc["ep"] is True and sorted(d_entries) == sorted(s_entries)
        for name, s in s_entries.items():
            assert tensor_bytes(d_entries, d_data, name) == tensor_bytes(s_entries, s_data, name), name
            assert (d_entries[name]["shape"], d_entries[name]["shard_mode"]) == (s["shape"], s["shard_mode"])
        for layer in LAYERS:
            gids = list(range(rank, EXPERTS, WORLD))
            assert_contiguous_w13(d_entries, layer, gids)
            with pytest.raises(AssertionError):
                assert_contiguous_w13(s_entries, layer, gids)  # the checkpoint order is not contiguous


def test_dry_run_writes_nothing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = write_source_pack(tmp_path)
    dst = tmp_path / "dry"
    assert run("--src-dir", src, "--dst-dir", dst, "--dry-run") == 0
    assert not dst.exists()
    out = capsys.readouterr().out
    assert f"tp{WORLD}_shard_{LOCAL}_contig_w13" in out and "extra weight bytes per rank: 0" in out
    assert "NOT RUNNABLE YET" in out


def test_tp4_pack_is_written_only_on_request(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = write_source_pack(tmp_path)
    dst = tmp_path / "dst"
    assert run("--src-dir", src, "--dst-dir", dst, "--quiet") == 2
    assert not dst.exists()
    err = capsys.readouterr().err
    assert "--contig-w13-only" in err and TP4 in err and "64-wide" in err


def test_aux_files_travel_with_the_pack(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    for rel in ("engram_host_table.bin", "vision/vision.bnzv"):
        assert (dst / rel).read_bytes() == (src / rel).read_bytes()


def test_verify_only_passes_then_catches_a_flipped_byte(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    assert run("--src-dir", src, "--dst-dir", dst, "--verify-only", "--quiet") == 0
    _, entries, _ = read_rank(dst / "rank2.bnzw")
    head = struct.unpack(HEADER_FMT, (dst / "rank2.bnzw").read_bytes()[:64])
    victim = entries[expert_name(1, 4, "w2.weight")]
    with (dst / "rank2.bnzw").open("r+b") as f:
        f.seek(head[9] + victim["offset"] + 5)
        byte = f.read(1)
        f.seek(-1, 1)
        f.write(bytes([byte[0] ^ 0x10]))
    assert run("--src-dir", src, "--dst-dir", dst, "--verify-only", "--quiet") == 1
    blob = bytearray((dst / "rank3.bnzw").read_bytes())
    blob[80] ^= 0x01  # inside the TOC: the file no longer opens as a pack
    (dst / "rank3.bnzw").write_bytes(bytes(blob))
    assert run("--dst-dir", dst, "--verify-only", "--quiet") == 1


def test_verify_only_without_a_source_checks_layout_and_crcs(packs: tuple[Path, Path]) -> None:
    _, dst = packs
    assert run("--dst-dir", dst, "--verify-only", "--quiet") == 0


def test_verify_only_catches_a_wrong_slice_with_a_valid_crc(tmp_path: Path) -> None:
    """A pack that is self consistent (every CRC right) but holds rank 0's slice on rank 1 must still fail."""
    src = write_source_pack(tmp_path)
    dst = tmp_path / "dst"
    assert run("--src-dir", src, "--dst-dir", dst, "--quiet", TP4) == 0
    tocs = [read_rank(dst / f"rank{r}.bnzw") for r in (0, 1)]
    name = expert_name(0, 2, "w1.weight")
    wrong = tensor_bytes(tocs[0][1], tocs[0][2], name)
    path = dst / "rank1.bnzw"
    blob = bytearray(path.read_bytes())
    head = struct.unpack(HEADER_FMT, bytes(blob[:64]))
    victim = tocs[1][1][name]
    blob[head[9] + victim["offset"]:head[9] + victim["offset"] + victim["nbytes"]] = wrong
    toc = tocs[1][0]
    next(t for t in toc["tensors"] if t["name"] == name)["crc32"] = f"0x{zlib.crc32(wrong) & 0xFFFFFFFF:08x}"
    raw = json.dumps(toc, separators=(",", ":")).encode("utf-8")
    assert len(raw) == head[8]
    blob[72:72 + len(raw)] = raw
    blob[64:72] = struct.pack("<II", zlib.crc32(raw) & 0xFFFFFFFF, 0)
    path.write_bytes(bytes(blob))
    assert banz_pack.verify_bnzw_file(path)["crc32_mode"] == "full"
    assert run("--src-dir", src, "--dst-dir", dst, "--verify-only", "--quiet") == 1


def test_refuses_to_overwrite_or_run_in_place(packs: tuple[Path, Path]) -> None:
    src, dst = packs
    assert run("--src-dir", src, "--dst-dir", dst, "--quiet", TP4) == 2
    assert run("--src-dir", src, "--dst-dir", src, "--quiet", TP4) == 2
    assert run("--src-dir", src, "--dst-dir", src / "inside", "--quiet", TP4) == 2
    assert run("--src-dir", src, "--dst-dir", src.parent, "--quiet", TP4) == 2
    assert not (src / "inside").exists() and sorted(p.name for p in src.parent.iterdir()) == ["dst", "src"]
    stale = dst / "rank7.bnzw"
    stale.write_bytes(b"left over from another pack")
    assert run("--src-dir", src, "--dst-dir", dst, "--force", "--quiet", TP4) == 0
    assert not stale.exists()  # a replaced pack keeps no rank file of the old one
    assert run("--src-dir", src, "--dst-dir", dst, "--verify-only", "--quiet") == 0


def test_refuses_a_second_reshard(packs: tuple[Path, Path], tmp_path: Path) -> None:
    _, dst = packs
    assert run("--src-dir", dst, "--dst-dir", tmp_path / "again", "--quiet", TP4) == 2
    assert run("--src-dir", dst, "--dst-dir", tmp_path / "again2", "--contig-w13-only", "--quiet") == 2


@pytest.mark.parametrize("case", ["expanded_dtype", "missing_scale", "wrong_owner", "odd_width", "bad_crc",
                                  "pretransposed"])
def test_refuses_a_source_it_cannot_reshard_exactly(tmp_path: Path, case: str) -> None:
    def mutate(rank: int, tensors: list[dict]) -> None:
        victim = expert_name(0, rank, "w3.weight" if case == "expanded_dtype" else "w2.scale")
        idx = next(i for i, t in enumerate(tensors) if t["name"] == victim)
        if case == "expanded_dtype" and rank == 1:
            tensors[idx]["dtype"] = "F8_E4M3"
        elif case == "missing_scale" and rank == 2:
            del tensors[idx]
        elif case == "wrong_owner" and rank == 3:
            tensors[idx]["name"] = expert_name(0, 2, "w2.scale")  # expert 2 belongs to rank 2
        elif case == "odd_width" and rank == 0:
            tensors[idx]["shape"] = [HIDDEN * 2, 2]
            tensors[idx]["global_shape"] = [HIDDEN * 2, 2]
        elif case == "pretransposed" and rank == 1:
            tensors[idx]["layout"] = "n_fastest"

    src = write_source_pack(tmp_path, mutate=mutate)
    if case == "bad_crc":
        blob = bytearray((src / "rank1.bnzw").read_bytes())
        blob[-300] ^= 0x01
        (src / "rank1.bnzw").write_bytes(bytes(blob))
    dst = tmp_path / "dst"
    assert run("--src-dir", src, "--dst-dir", dst, "--quiet", TP4) == 2
    assert not dst.exists() or not any(dst.glob("rank*.bnzw"))
    assert run("--src-dir", src, "--dst-dir", dst, "--quiet", "--contig-w13-only") == 2


def test_real_dims_match_the_engine_constants() -> None:
    """384 experts x 576 on every rank against 96 x 2304: the byte sizes tools/banz_dsv41_tp4_moe.hpp states."""
    geom = repack.MoeGeometry(world=4, hidden=5120, full_inter=2304, layers=tuple(range(40)), experts=384)
    sizes = repack.part_bytes(geom, tp_shard=True)
    assert geom.local_inter == 576 == 2 * 256 + 64 and geom.local_inter % 32 == 0
    assert sizes["w1.weight"] == sizes["w3.weight"] == 2560 * 576 and sizes["w1.scale"] == 160 * 576
    assert sizes["w2.weight"] == 288 * 5120 and sizes["w2.scale"] == 18 * 5120
    assert all(v % 256 == 0 for v in sizes.values())
    stride = sum(sizes.values())
    assert stride * 384 == sum(repack.part_bytes(geom, tp_shard=False).values()) * 96
    assert stride < 2 ** 32 and repack.layout_name(geom, tp_shard=True) == "tp4_shard_576_contig_w13"
