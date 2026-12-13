#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clean-room standalone TP4 `.bnzw` v2 packer & verifier for GLM-5.3-Flash native 1-layer MTP sidecar.

Packs ONLY `model.language_model.layers.45.*` (1,760 full-precision FP8/BF16/F32 tensors, zero mHC weights)
from `/mnt/fastmodels/GLM-5.3-Flash-FP8` into a standalone sidecar directory:
  `/mnt/fastmodels/banz-packs/glm53_flash_tp4_mtp_l45/`
    - `mtp_l45_rank0.bnzw` .. `mtp_l45_rank3.bnzw`
    - `manifest.json`

Reuses `tools/banz_pack.py` directly so the binary `.bnzw` v2 format matches `glm53_flash_tp4/rank{0..3}.bnzw`
bit-for-bit:
  - 64-byte LE header (`magic="BNZW0001"`, `version=2`, `flags=FLAG_HAS_CRC32`, `align_bytes=256`)
  - 8-byte v2 extension (`toc_crc32`, `reserved=0`) at [64, 72)
  - Compact UTF-8 JSON TOC with per-tensor IEEE CRC-32, `global_shape`, `shard_mode`, `shard_axis`, `shard_index`
  - Exact block-[128,128] OCP E4M3FN -> Gaudi 2 IEEE FP8_143 (`/2` exponent shift, `scale * 2.0f`)
  - Routed MoE (`experts.0..287`) pre-transposed N-fastest (`[N,K] -> [K,N]`) for weights and scales
  - All `*_scale_inv` tensors grouped strictly after non-scale weights (289 zero-gap `gate;up` pairs/rank)
  - Atomic writes (`*.tmp` + `fsync` + `os.replace`) with zero edits to main `glm53_flash_tp4/` shards
  - Strictly CPU-only (zero `/dev/accel*` access); defaults to `--jobs 1` for low I/O contention.

Usage (gentle background I/O alongside live Gaudi workloads):
  nice -n 19 ionice -c 3 taskset -c 58-59 python3 tools/pack_glm_mtp_sidecar.py --pack --verify
  nice -n 19 ionice -c 3 taskset -c 58-59 python3 tools/pack_glm_mtp_sidecar.py --verify
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import shutil
import struct
import sys
import time
from typing import Any

# Import sibling clean-room `banz_pack.py` without mutating it.
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import banz_pack as bp  # noqa: E402

DEFAULT_MODEL_DIR = "/mnt/fastmodels/GLM-5.3-Flash-FP8"
DEFAULT_SPEC_PATH = "/mnt/fastmodels/banz-f1/models/glm53_flash.json"
DEFAULT_REF_PACK_DIR = "/mnt/fastmodels/banz-packs/glm53_flash_tp4"
DEFAULT_OUT_DIR = "/mnt/fastmodels/banz-packs/glm53_flash_tp4_mtp_l45"
DEFAULT_PREFIX = "model.language_model.layers.45."
DEFAULT_FILE_PREFIX = "mtp_l45_rank"
DEFAULT_TP = 4
DEFAULT_EXPECTED_TENSORS = 1760
DEFAULT_EXPECTED_BYTES = 7493399168
DEFAULT_MIN_FREE_GIB = 30.0
DEFAULT_NUM_EXPERTS = 288
DEFAULT_REF_LAYER_PREFIX = "model.language_model.layers.43."
DEFAULT_REF_MOE_LAYERS = (3, 43, 44)

# Exact schema for the 32 non-expert tensors of `model.language_model.layers.45.*` (pre-transform HF coordinates).
# Format: suffix -> (dtype, hf_shape, shard_mode, hf_shard_axis)
EXPECTED_L45_NON_EXPERT: dict[str, tuple[str, list[int], str, int]] = {
    "eh_proj.weight": ("BF16", [4096, 8192], "rep", -1),
    "enorm.weight": ("BF16", [4096], "rep", -1),
    "hnorm.weight": ("BF16", [4096], "rep", -1),
    "input_layernorm.weight": ("BF16", [4096], "rep", -1),
    "post_attention_layernorm.weight": ("BF16", [4096], "rep", -1),
    "shared_head.norm.weight": ("BF16", [4096], "rep", -1),
    "mlp.gate.e_score_correction_bias": ("F32", [288], "rep", -1),
    "mlp.gate.weight": ("BF16", [288, 4096], "rep", -1),
    "mlp.shared_experts.down_proj.weight": ("F8_E4M3", [4096, 2048], "shard", 1),
    "mlp.shared_experts.down_proj.weight_scale_inv": ("F32", [32, 16], "shard", 1),
    "mlp.shared_experts.gate_proj.weight": ("F8_E4M3", [2048, 4096], "shard", 0),
    "mlp.shared_experts.gate_proj.weight_scale_inv": ("F32", [16, 32], "shard", 0),
    "mlp.shared_experts.up_proj.weight": ("F8_E4M3", [2048, 4096], "shard", 0),
    "mlp.shared_experts.up_proj.weight_scale_inv": ("F32", [16, 32], "shard", 0),
    "self_attn.indexer.index_kpool_compress_ape": ("BF16", [4, 128], "rep", -1),
    "self_attn.indexer.index_kpool_compress_gate": ("BF16", [128, 4096], "rep", -1),
    "self_attn.indexer.k_norm.bias": ("BF16", [128], "rep", -1),
    "self_attn.indexer.k_norm.weight": ("BF16", [128], "rep", -1),
    "self_attn.indexer.weights_proj.weight": ("BF16", [32, 4096], "rep", -1),
    "self_attn.indexer.wk.weight": ("BF16", [128, 4096], "rep", -1),
    "self_attn.indexer.wq_b.weight": ("BF16", [4096, 1536], "rep", -1),
    "self_attn.kv_a_layernorm.weight": ("BF16", [512], "rep", -1),
    "self_attn.kv_a_proj_with_mqa.weight": ("F8_E4M3", [512, 4096], "rep", -1),
    "self_attn.kv_a_proj_with_mqa.weight_scale_inv": ("F32", [4, 32], "rep", -1),
    "self_attn.kv_b_proj.weight": ("BF16", [32768, 512], "shard", 0),
    "self_attn.o_proj.weight": ("F8_E4M3", [4096, 16384], "shard", 1),
    "self_attn.o_proj.weight_scale_inv": ("F32", [32, 128], "shard", 1),
    "self_attn.q_a_layernorm.weight": ("BF16", [1536], "rep", -1),
    "self_attn.q_a_proj.weight": ("F8_E4M3", [1536, 4096], "rep", -1),
    "self_attn.q_a_proj.weight_scale_inv": ("F32", [12, 32], "rep", -1),
    "self_attn.q_b_proj.weight": ("F8_E4M3", [16384, 1536], "shard", 0),
    "self_attn.q_b_proj.weight_scale_inv": ("F32", [128, 12], "shard", 0),
}

# Exact schema per routed expert `mlp.experts.{eid}.<subkey>` (pre-transform HF coordinates).
EXPECTED_L45_EXPERT_SUBKEYS: dict[str, tuple[str, list[int], str, int]] = {
    "down_proj.weight": ("F8_E4M3", [4096, 2048], "shard", 1),
    "down_proj.weight_scale_inv": ("F32", [32, 16], "shard", 1),
    "gate_proj.weight": ("F8_E4M3", [2048, 4096], "shard", 0),
    "gate_proj.weight_scale_inv": ("F32", [16, 32], "shard", 0),
    "up_proj.weight": ("F8_E4M3", [2048, 4096], "shard", 0),
    "up_proj.weight_scale_inv": ("F32", [16, 32], "shard", 0),
}

# MTP-only keys absent from main MLA+DSA+MoE layer 43.
MTP_ONLY_SUFFIXES = frozenset({
    "eh_proj.weight",
    "enorm.weight",
    "hnorm.weight",
    "shared_head.norm.weight",
})

# Main-layer mHC keys intentionally absent from MTP layer 45.
MHC_ONLY_SUFFIXES = frozenset({
    "hc_attn_base",
    "hc_attn_fn",
    "hc_attn_scale",
    "hc_ffn_base",
    "hc_ffn_fn",
    "hc_ffn_scale",
})


def _existing_ancestor(path: Path) -> Path:
    cur = path.resolve()
    while not cur.exists():
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return cur


def check_free_space(out_dir: Path, min_free_gib: float) -> dict[str, Any]:
    anchor = _existing_ancestor(out_dir)
    usage = shutil.disk_usage(anchor)
    free_gib = usage.free / (1024.0 ** 3)
    total_gib = usage.total / (1024.0 ** 3)
    if free_gib < min_free_gib:
        raise RuntimeError(
            f"Insufficient free space under {anchor}: {free_gib:.2f} GiB free < {min_free_gib:.2f} GiB required"
        )
    return {
        "anchor": str(anchor),
        "total_bytes": int(usage.total),
        "used_bytes": int(usage.used),
        "free_bytes": int(usage.free),
        "total_gib": round(total_gib, 4),
        "free_gib": round(free_gib, 4),
    }


def guard_safe_out_dir(out_dir: Path, model_dir: Path, ref_pack_dir: Path | None) -> None:
    out_r = out_dir.resolve()
    mod_r = model_dir.resolve()
    if out_r == mod_r or mod_r in out_r.parents or out_r in mod_r.parents:
        raise ValueError(f"Refusing to write inside/overlapping model_dir: out={out_r}, model={mod_r}")
    if ref_pack_dir is not None:
        ref_r = ref_pack_dir.resolve()
        if out_r == ref_r or ref_r in out_r.parents or out_r in ref_r.parents:
            raise ValueError(f"Refusing to write inside/overlapping ref_pack_dir: out={out_r}, ref={ref_r}")
    if out_r.exists() and any((out_r / f"rank{r}.bnzw").exists() for r in range(8)):
        raise ValueError(f"Refusing to write into directory containing main rank*.bnzw files: {out_r}")


def scan_hf_prefix(
    model_dir: Path,
    include_prefix: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], int, int, list[str]]:
    """Read ONLY safetensors headers across all shards in `model_dir` and select `include_prefix`."""
    cfg, all_tensors = bp.scan_model(model_dir)
    selected: list[dict[str, Any]] = []
    excluded_count = 0
    excluded_bytes = 0
    for t in all_tensors:
        if t["name"].startswith(include_prefix):
            selected.append(t)
        else:
            excluded_count += 1
            excluded_bytes += int(t["src_nbytes"])
    selected.sort(key=lambda x: bp._natural_key(x["name"]))
    source_shards = sorted({t["file"].name for t in selected}, key=bp._natural_key)
    return cfg, selected, excluded_count, excluded_bytes, source_shards


def validate_reference_manifest(ref_pack_dir: Path, tp: int) -> dict[str, Any]:
    mpath = ref_pack_dir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Reference manifest not found: {mpath}")
    rm = json.loads(mpath.read_text(encoding="utf-8"))
    if rm.get("format") != "bnzw" or int(rm.get("version", 0)) != bp.VERSION:
        raise ValueError(f"Reference manifest format/version mismatch: {rm.get('format')}/{rm.get('version')}")
    if rm.get("magic") != bp.MAGIC.decode("ascii"):
        raise ValueError(f"Reference manifest magic mismatch: {rm.get('magic')!r}")
    if int(rm.get("align_bytes", 0)) != bp.ALIGN:
        raise ValueError(f"Reference manifest align mismatch: {rm.get('align_bytes')}")
    if int(rm.get("world_size", 0)) != tp:
        raise ValueError(f"Reference manifest world_size={rm.get('world_size')} != tp={tp}")
    if bool(rm.get("ep", False)):
        raise ValueError("Reference manifest has ep=True; expected TP-sharded experts (ep=False)")
    if rm.get("fp8_format") != "gaudi2_ieee_143" or not rm.get("ocp_to_g2_fp8", {}).get("enabled"):
        raise ValueError("Reference manifest does not use ocp_to_g2_fp8 / gaudi2_ieee_143")
    if rm.get("moe_layout") != "n_fastest" or not rm.get("scales_grouped_after_weights"):
        raise ValueError("Reference manifest does not use moe_layout=n_fastest + scales_grouped_after_weights")
    if rm.get("quant_dense_fp8", {}).get("enabled"):
        raise ValueError("Reference manifest has quant_dense_fp8 enabled; sidecar expects full native BF16/FP8")
    if rm.get("gdn_params_upcast_f32"):
        raise ValueError("Reference manifest has gdn_params_upcast_f32 enabled unexpectedly")
    return rm


def validate_strict_l45_plan(
    hbm_plan: list[dict[str, Any]],
    include_prefix: str,
    tp: int,
    expected_tensors: int,
    expected_bytes: int,
    num_experts: int = DEFAULT_NUM_EXPERTS,
) -> None:
    """Fail-closed validation that EVERY L45 tensor matches GLM-5.3-Flash native 1L MTP TP4 layout."""
    if tp != 4:
        raise ValueError(f"Strict L45 TP4 schema validation requires tp=4, got tp={tp}")
    if len(hbm_plan) != expected_tensors:
        raise ValueError(f"Expected {expected_tensors} L45 tensors, got {len(hbm_plan)}")
    total_b = sum(int(it["src_nbytes"]) for it in hbm_plan)
    if expected_bytes > 0 and total_b != expected_bytes:
        raise ValueError(f"Expected {expected_bytes} global L45 bytes, got {total_b}")

    expected_map: dict[str, tuple[str, list[int], str, int]] = dict(EXPECTED_L45_NON_EXPERT)
    for eid in range(num_experts):
        for sub, spec_t in EXPECTED_L45_EXPERT_SUBKEYS.items():
            expected_map[f"mlp.experts.{eid}.{sub}"] = spec_t
    if len(expected_map) != expected_tensors:
        raise AssertionError(f"Internal schema map size {len(expected_map)} != {expected_tensors}")

    seen: set[str] = set()
    for it in hbm_plan:
        name = it["name"]
        if not name.startswith(include_prefix):
            raise ValueError(f"Non-L45 tensor leaked into plan: {name}")
        sfx = name[len(include_prefix) :]
        if sfx in seen:
            raise ValueError(f"Duplicate tensor in plan: {name}")
        seen.add(sfx)
        if "hc_" in sfx:
            raise ValueError(f"Unexpected mHC tensor in MTP layer 45: {name}")
        if sfx not in expected_map:
            raise ValueError(f"Unexpected extra L45 tensor: {name} ({it['dtype']} {it['shape']})")
        exp_dt, exp_shape, exp_mode, exp_axis = expected_map[sfx]
        if it["dtype"] != exp_dt:
            raise ValueError(f"{name}: dtype {it['dtype']} != expected {exp_dt}")
        if list(it["shape"]) != exp_shape:
            raise ValueError(f"{name}: shape {it['shape']} != expected {exp_shape}")
        if it["mode"] != exp_mode or int(it["axis"]) != exp_axis:
            raise ValueError(
                f"{name}: sharding ({it['mode']}, axis={it['axis']}) != expected ({exp_mode}, axis={exp_axis})"
            )

    missing = sorted(set(expected_map) - seen)
    if missing:
        raise ValueError(f"Missing {len(missing)} expected L45 tensor(s): {missing[:8]}")


def _read_bnzw_toc(path: Path) -> tuple[tuple[Any, ...], int, dict[str, Any]]:
    with path.open("rb") as f:
        hdr = struct.unpack(bp.HEADER_FMT, f.read(bp.HEADER_SIZE))
        version = int(hdr[1])
        toc_crc_ext = 0
        if version == bp.VERSION:
            toc_crc_ext, _reserved = struct.unpack(bp.HEADER_V2_EXT_FMT, f.read(bp.HEADER_V2_EXT_SIZE))
        f.seek(int(hdr[7]))
        toc_raw = f.read(int(hdr[8]))
        toc = json.loads(toc_raw.decode("utf-8"))
    return hdr, toc_crc_ext, toc


def _scan_rank_fp8_exp15(path: Path, toc: dict[str, Any], data_offset: int) -> dict[str, int]:
    """Scan every F8_E4M3 tensor in a packed `.bnzw` shard for finite OCP exp==15 bytes (0x78..0x7E)."""
    np = bp._require_numpy()
    fp8_count = 0
    total_fp8_bytes = 0
    finite_exp15 = 0
    nan_bytes = 0
    with path.open("rb") as f:
        for te in toc["tensors"]:
            if te["dtype"] != "F8_E4M3":
                continue
            fp8_count += 1
            nb = int(te["nbytes"])
            total_fp8_bytes += nb
            f.seek(data_offset + int(te["offset"]))
            rem = nb
            while rem > 0:
                chunk = f.read(min(bp.STREAM_CHUNK_BYTES, rem))
                if not chunk:
                    raise EOFError(f"Unexpected EOF scanning {te['name']} in {path}")
                arr = np.frombuffer(chunk, dtype=np.uint8)
                n8 = (arr.size // 8) * 8
                if n8 > 0:
                    wu = arr[:n8].view(np.uint64)
                    x = wu & np.uint64(0x7F7F7F7F7F7F7F7F)
                    is_nan = (x + np.uint64(0x0101010101010101)) & np.uint64(0x8080808080808080)
                    hit = ((x + np.uint64(0x0808080808080808)) & ~is_nan) & np.uint64(0x8080808080808080)
                    if bool(hit.any()):
                        mag = arr[:n8] & np.uint8(0x7F)
                        finite_exp15 += int(((mag >= np.uint8(0x78)) & (mag <= np.uint8(0x7E))).sum())
                    if bool(is_nan.any()):
                        nan_bytes += int(((arr[:n8] & np.uint8(0x7F)) == np.uint8(0x7F)).sum())
                if n8 < arr.size:
                    mag = arr[n8:] & np.uint8(0x7F)
                    finite_exp15 += int(((mag >= np.uint8(0x78)) & (mag <= np.uint8(0x7E))).sum())
                    nan_bytes += int((mag == np.uint8(0x7F)).sum())
                rem -= len(chunk)
    return {
        "fp8_tensors": fp8_count,
        "fp8_bytes": total_fp8_bytes,
        "remaining_finite_exp15_bytes": finite_exp15,
        "nan_bytes": nan_bytes,
    }


def _pack_rank_to_sidecar_name(
    rank: int,
    world_size: int,
    out_dir: Path,
    staging_dir: Path,
    file_prefix: str,
    hbm_plan: list[dict[str, Any]],
    model_id: str,
    spec_path: str,
    engram_meta: dict[str, Any],
    diffusion_meta: dict[str, Any],
    ep: bool,
) -> dict[str, Any]:
    rep = bp.pack_single_rank(
        rank=rank,
        world_size=world_size,
        out_dir=staging_dir,
        hbm_plan=hbm_plan,
        model_id=model_id,
        spec_path=spec_path,
        engram_meta=engram_meta,
        diffusion_meta=diffusion_meta,
        ep=ep,
    )
    src_file = staging_dir / f"rank{rank}.bnzw"
    dst_name = f"{file_prefix}{rank}.bnzw"
    dst_file = out_dir / dst_name
    os.replace(src_file, dst_file)
    rep["file"] = dst_name
    rep["file_bytes"] = dst_file.stat().st_size
    return rep


def pack_sidecar(
    model_dir: Path,
    spec_path: Path,
    out_dir: Path,
    ref_pack_dir: Path | None,
    include_prefix: str = DEFAULT_PREFIX,
    file_prefix: str = DEFAULT_FILE_PREFIX,
    tp: int = DEFAULT_TP,
    jobs: int = 1,
    min_free_gib: float = DEFAULT_MIN_FREE_GIB,
    strict_l45_schema: bool = True,
    expected_tensors: int = DEFAULT_EXPECTED_TENSORS,
    expected_bytes: int = DEFAULT_EXPECTED_BYTES,
) -> dict[str, Any]:
    t0 = time.monotonic()
    guard_safe_out_dir(out_dir, model_dir, ref_pack_dir)
    disk_before = check_free_space(out_dir, min_free_gib)

    if ref_pack_dir is not None:
        validate_reference_manifest(ref_pack_dir, tp)

    spec: dict[str, Any] | None = None
    spec_str = ""
    if str(spec_path):
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        spec_str = str(spec_path)

    effective_ep = bp.resolve_ep_flag(spec, False)
    if effective_ep:
        raise ValueError("Expected ep=False (TP-sharded experts) for GLM-5.3-Flash MTP sidecar")

    cfg, tensors, excluded_count, excluded_bytes, source_shards = scan_hf_prefix(model_dir, include_prefix)
    if not tensors:
        raise ValueError(f"Zero tensors matched prefix {include_prefix!r} in {model_dir}")

    policy = bp.ShardingPolicy(spec, extra_engram_patterns=[], cfg=cfg)
    hbm_plan, host_tensors = bp.build_sharding_plan(tensors, policy, tp, ep=False)
    if host_tensors:
        raise ValueError(f"Unexpected host_ram_only tensors in MTP sidecar: {[t['name'] for t in host_tensors[:5]]}")

    if strict_l45_schema:
        validate_strict_l45_plan(
            hbm_plan=hbm_plan,
            include_prefix=include_prefix,
            tp=tp,
            expected_tensors=expected_tensors,
            expected_bytes=expected_bytes,
        )

    source_total_bytes = sum(int(t["src_nbytes"]) for t in tensors)
    configured_blk = policy.weight_block_size or bp.DENSE_FP8_BLOCK
    if configured_blk != 128:
        raise ValueError(f"Expected FP8 block size 128, got {configured_blk}")

    # Match `glm53_flash_tp4/manifest.json` transforms exactly:
    #   ocp_to_g2_fp8=True, pretranspose_moe_n_fast=True, quant_dense_fp8=False, upcast_gdn_params=False
    hbm_plan, xform_meta = bp.apply_pack_transforms(
        hbm_plan,
        world_size=tp,
        configured_blk=configured_blk,
        ocp_to_g2_fp8=True,
        pretranspose_moe_n_fast=True,
        quant_dense_fp8=False,
        quant_lm_head=False,
        upcast_gdn_params=False,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    staging_dir = out_dir / ".pack_staging"
    staging_dir.mkdir(parents=True, exist_ok=True)

    engram_meta = {"enabled": False, "host_table_file": "", "total_bytes": 0, "tables": []}
    diffusion_meta = bp.extract_diffusion_meta(spec, cfg)
    model_id = str((spec or {}).get("model_id", model_dir.name))

    capped_jobs = max(1, min(int(jobs), bp.MAX_CPU_JOBS, tp))
    rank_reports: list[dict[str, Any]] = []
    try:
        if capped_jobs == 1:
            for r in range(tp):
                rt0 = time.monotonic()
                rep = _pack_rank_to_sidecar_name(
                    r, tp, out_dir, staging_dir, file_prefix, hbm_plan,
                    model_id, spec_str, engram_meta, diffusion_meta, False,
                )
                print(
                    f"PACK_RANK_DONE rank={r} file={rep['file']} file_bytes={rep['file_bytes']} "
                    f"data_bytes={rep['data_bytes']} tensors={rep['tensor_count']} "
                    f"toc_crc32={rep['toc_crc32']} elapsed={time.monotonic() - rt0:.2f}s",
                    flush=True,
                )
                rank_reports.append(rep)
        else:
            with ThreadPoolExecutor(max_workers=capped_jobs) as pool:
                futs = [
                    pool.submit(
                        _pack_rank_to_sidecar_name,
                        r, tp, out_dir, staging_dir, file_prefix, hbm_plan,
                        model_id, spec_str, engram_meta, diffusion_meta, False,
                    )
                    for r in range(tp)
                ]
                for fut in as_completed(futs):
                    rep = fut.result()
                    print(
                        f"PACK_RANK_DONE rank={rep['rank']} file={rep['file']} "
                        f"file_bytes={rep['file_bytes']} toc_crc32={rep['toc_crc32']}",
                        flush=True,
                    )
                    rank_reports.append(rep)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    rank_reports.sort(key=lambda x: x["rank"])

    seen_ocp_shards: dict[tuple[str, int], dict[str, int]] = {}
    rank0_zero_gap = 0
    for rr in rank_reports:
        for tname, sidx, st in rr.pop("_ocp_shard_stats", []):
            seen_ocp_shards[(tname, sidx)] = st
        zg = int(rr.pop("_zero_gap_gate_up", 0))
        if rr["rank"] == 0:
            rank0_zero_gap = zg

    scanned_tensors = {k[0] for k in seen_ocp_shards}
    modified_tensors = {k[0] for k, st in seen_ocp_shards.items() if st["shifted_blocks"] > 0}
    pt = xform_meta.get("pretranspose_plan", {})

    manifest: dict[str, Any] = {
        "format": "bnzw",
        "version": bp.VERSION,
        "magic": bp.MAGIC.decode("ascii"),
        "align_bytes": bp.ALIGN,
        "model_id": model_id,
        "model_source": str(model_dir),
        "model_spec": spec_str,
        "world_size": tp,
        "ep": False,
        "exclude_patterns": [],
        "excluded_tensors": excluded_count,
        "excluded_bytes": excluded_bytes,
        "ranks": rank_reports,
        "engram": engram_meta,
        "diffusion": diffusion_meta,
        "config": {
            k: cfg[k]
            for k in (
                "model_type",
                "architectures",
                "hidden_size",
                "num_hidden_layers",
                "num_attention_heads",
                "vocab_size",
                "max_position_embeddings",
            )
            if k in cfg
        },
        "fp8_format": "gaudi2_ieee_143",
        "ocp_to_g2_fp8": {
            "enabled": True,
            "tensors_scanned": len(scanned_tensors),
            "tensors_modified": len(modified_tensors),
            "total_blocks": sum(st["total_blocks"] for st in seen_ocp_shards.values()),
            "shifted_blocks": sum(st["shifted_blocks"] for st in seen_ocp_shards.values()),
            "remaining_finite_exp15_bytes": sum(
                st["remaining_finite_exp15_bytes"] for st in seen_ocp_shards.values()
            ),
            "nan_bytes_canonicalized": sum(
                st["nan_bytes_canonicalized"] for st in seen_ocp_shards.values()
            ),
            "scale_overflow_count": sum(
                st["scale_overflow_count"] for st in seen_ocp_shards.values()
            ),
            "unscaled_fp8_tensors_skipped": xform_meta.get("ocp_unscaled_skipped", []),
        },
        "moe_layout": "n_fastest",
        "scales_grouped_after_weights": True,
        "conv1d_channel_fastest": True,
        "pretranspose_summary": {
            "moe_weights_transposed": int(pt.get("moe_weights_transposed", 0)),
            "moe_scales_transposed": int(pt.get("moe_scales_transposed", 0)),
            "conv1d_weights_transposed": int(pt.get("conv1d_weights_transposed", 0)),
            "rank0_gate_up_zero_gap_pairs": rank0_zero_gap,
        },
        "gdn_params_f32_note": xform_meta.get(
            "gdn_params_f32_note",
            {
                "f32_already_count": 0,
                "non_f32_candidate_count": 0,
                "non_f32_candidates": [],
                "upcast_applied": False,
                "upcast_tensors": [],
                "recommendation": "all A_log/dt_bias tensors already F32",
            },
        ),
        "sidecar": {
            "kind": "native_mtp_l45",
            "include_prefix": include_prefix,
            "layer_index": bp.extract_layer_id(tensors[0]["name"]),
            "has_mhc": False,
            "source_shards": source_shards,
            "source_tensor_count": len(tensors),
            "source_total_bytes": source_total_bytes,
            "file_prefix": file_prefix,
            "reference_pack": str(ref_pack_dir) if ref_pack_dir is not None else "",
            "packer": "tools/pack_glm_mtp_sidecar.py",
        },
    }

    manifest_path = out_dir / "manifest.json"
    bp.atomic_write_bytes(manifest_path, (json.dumps(manifest, indent=2) + "\n").encode("utf-8"))

    # Confirm zero leftover *.tmp files after atomic publish.
    leftover_tmp = list(out_dir.glob("*.tmp"))
    if leftover_tmp:
        raise RuntimeError(f"Leftover .tmp file(s) found in {out_dir}: {leftover_tmp}")

    disk_after = check_free_space(out_dir, min_free_gib=0.0)
    elapsed = time.monotonic() - t0
    total_written = sum(int(r["file_bytes"]) for r in rank_reports) + manifest_path.stat().st_size
    print(
        f"MTP_SIDECAR_PACK_DONE out={out_dir} tp={tp} jobs={capped_jobs} "
        f"tensors={len(tensors)} written_bytes={total_written} ({total_written / (1024**3):.4f} GiB) "
        f"ocp_shifted={manifest['ocp_to_g2_fp8']['shifted_blocks']}/{manifest['ocp_to_g2_fp8']['total_blocks']} "
        f"zero_gap_gu={rank0_zero_gap} free_after={disk_after['free_gib']:.2f} GiB elapsed={elapsed:.2f}s",
        flush=True,
    )
    return {
        "manifest": manifest,
        "disk_before": disk_before,
        "disk_after": disk_after,
        "elapsed_s": round(elapsed, 3),
        "total_written_bytes": total_written,
    }


def _read_hf_tensor_bytes(open_files: dict[Path, Any], t: dict[str, Any]) -> bytes:
    sp: Path = t["file"]
    if sp not in open_files:
        open_files[sp] = sp.open("rb")
    f = open_files[sp]
    f.seek(int(t["src_offset"]))
    raw = f.read(int(t["src_nbytes"]))
    if len(raw) != int(t["src_nbytes"]):
        raise EOFError(f"Short read on HF tensor {t['name']}")
    return raw


def verify_sidecar(
    out_dir: Path,
    model_dir: Path,
    ref_pack_dir: Path | None,
    include_prefix: str = DEFAULT_PREFIX,
    expected_tensors: int = DEFAULT_EXPECTED_TENSORS,
    verify_all_tensors: bool = False,
    scan_all_fp8_exp15: bool = True,
    sample_experts: tuple[int, ...] = (0, 143, 287),
    strict_l45_schema: bool = True,
) -> dict[str, Any]:
    """Full CPU-only integrity, CRC32, HF reconstruction, and reference-pack TOC parity verification."""
    t0 = time.monotonic()
    np = bp._require_numpy()
    mpath = out_dir / "manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(f"Sidecar manifest not found: {mpath}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    tp = int(manifest["world_size"])
    ranks_meta = manifest["ranks"]
    if len(ranks_meta) != tp:
        raise ValueError(f"manifest ranks count {len(ranks_meta)} != world_size {tp}")

    # 1. Scan all HF safetensors headers for ground-truth `include_prefix` tensor list.
    _cfg, hf_tensors, excl_cnt, excl_bytes, source_shards = scan_hf_prefix(model_dir, include_prefix)
    hf_by_name = {t["name"]: t for t in hf_tensors}
    hf_names = set(hf_by_name.keys())
    if expected_tensors > 0 and len(hf_tensors) != expected_tensors:
        raise ValueError(f"HF {include_prefix}* count={len(hf_tensors)} != expected {expected_tensors}")

    # 2. Verify every rank `.bnzw` binary header, v2 toc_crc32, alignment, non-overlap, and FULL per-tensor CRC32.
    rank_verify_reports: list[dict[str, Any]] = []
    rank_tocs: list[dict[str, Any]] = []
    rank_by_name: list[dict[str, dict[str, Any]]] = []
    rank_data_offsets: list[int] = []
    rank_files: list[Path] = []
    exp15_reports: list[dict[str, int]] = []

    for r_expected, rinfo in enumerate(sorted(ranks_meta, key=lambda x: int(x["rank"]))):
        if int(rinfo["rank"]) != r_expected:
            raise ValueError(f"Non-contiguous rank {rinfo['rank']} (expected {r_expected})")
        rpath = out_dir / str(rinfo["file"])
        vrep = bp.verify_bnzw_file(rpath, compute_fnv1a=True)
        if vrep["version"] != bp.VERSION or vrep["crc32_mode"] != "full":
            raise ValueError(f"{rpath}: expected v2 full CRC32, got {vrep}")
        fsize = rpath.stat().st_size
        if fsize != int(rinfo["file_bytes"]):
            raise ValueError(f"{rpath}: size {fsize} != manifest {rinfo['file_bytes']}")
        if vrep["toc_crc32"] != rinfo["toc_crc32"]:
            raise ValueError(f"{rpath}: toc_crc32 {vrep['toc_crc32']} != manifest {rinfo['toc_crc32']}")
        if int(vrep["data_bytes"]) != int(rinfo["data_bytes"]):
            raise ValueError(f"{rpath}: data_bytes {vrep['data_bytes']} != manifest {rinfo['data_bytes']}")
        if int(vrep["tensors"]) != int(rinfo["tensor_count"]):
            raise ValueError(f"{rpath}: tensor_count {vrep['tensors']} != manifest {rinfo['tensor_count']}")

        hdr, _toc_crc_ext, toc = _read_bnzw_toc(rpath)
        doff = int(hdr[9])
        if doff != int(rinfo["data_offset"]):
            raise ValueError(f"{rpath}: data_offset {doff} != manifest {rinfo['data_offset']}")
        tlist = toc["tensors"]
        by_name = {t["name"]: t for t in tlist}
        tnames = set(by_name.keys())

        missing = sorted(hf_names - tnames)
        extra = sorted(tnames - hf_names)
        non_prefix = sorted(n for n in tnames if not n.startswith(include_prefix))
        if missing or extra or non_prefix:
            raise ValueError(
                f"{rpath}: tensor set mismatch missing={len(missing)} extra={len(extra)} non_prefix={len(non_prefix)}"
            )

        # Verify weights-before-scales grouping and count 0-gap gate->up pairs.
        seen_scale = False
        scale_cnt = 0
        weight_cnt = 0
        zero_gap_gu = 0
        for idx, te in enumerate(tlist):
            if bp.is_fp8_scale_tensor(te["name"]):
                seen_scale = True
                scale_cnt += 1
            else:
                if seen_scale:
                    raise ValueError(f"{rpath}: non-scale tensor {te['name']} appeared after scale tensor")
                weight_cnt += 1
            if idx + 1 < len(tlist):
                te1 = tlist[idx + 1]
                if (
                    te["name"].endswith(".gate_proj.weight")
                    and te1["name"] == te["name"][: -len("gate_proj.weight")] + "up_proj.weight"
                    and int(te1["offset"]) == int(te["offset"]) + int(te["nbytes"])
                ):
                    zero_gap_gu += 1

        if strict_l45_schema and zero_gap_gu != DEFAULT_NUM_EXPERTS + 1:
            raise ValueError(f"{rpath}: zero_gap_gate_up={zero_gap_gu} != expected {DEFAULT_NUM_EXPERTS + 1}")

        vrep["file_bytes"] = fsize
        vrep["data_offset"] = doff
        vrep["weight_count"] = weight_cnt
        vrep["scale_count"] = scale_cnt
        vrep["zero_gap_gate_up_pairs"] = zero_gap_gu

        if scan_all_fp8_exp15:
            er = _scan_rank_fp8_exp15(rpath, toc, doff)
            if er["remaining_finite_exp15_bytes"] != 0:
                raise ValueError(f"{rpath}: found {er['remaining_finite_exp15_bytes']} finite OCP exp==15 bytes!")
            exp15_reports.append(er)
            vrep["fp8_scan"] = er

        rank_verify_reports.append(vrep)
        rank_tocs.append(toc)
        rank_by_name.append(by_name)
        rank_data_offsets.append(doff)
        rank_files.append(rpath)
        print(
            f"VERIFY_RANK_CRC_OK rank={r_expected} file={rpath.name} bytes={fsize} "
            f"tensors={len(tlist)} weights={weight_cnt} scales={scale_cnt} "
            f"zero_gap_gu={zero_gap_gu} toc_crc32={vrep['toc_crc32']} "
            f"sample_crc32={vrep['sample_crc32']} fnv1a={vrep['sample_fnv1a']}",
            flush=True,
        )

    # 3. Cross-check TOC entries against main pack `glm53_flash_tp4/rank0.bnzw` (`layers.43.*` + MoE `layers.3,43,44`).
    ref_parity: dict[str, Any] = {"checked": False}
    if ref_pack_dir is not None and (ref_pack_dir / "rank0.bnzw").is_file():
        validate_reference_manifest(ref_pack_dir, tp)
        _rhdr, _rcrc, rtoc = _read_bnzw_toc(ref_pack_dir / "rank0.bnzw")
        r0_side = rank_by_name[0]
        ref_by_name = {t["name"]: t for t in rtoc["tensors"]}

        # Full suffix-by-suffix comparison against MLA+DSA+MoE layer 43.
        l43_by_sfx = {
            k[len(DEFAULT_REF_LAYER_PREFIX) :]: v
            for k, v in ref_by_name.items()
            if k.startswith(DEFAULT_REF_LAYER_PREFIX)
        }
        l45_by_sfx = {k[len(include_prefix) :]: v for k, v in r0_side.items()}
        shared_sfx = sorted(set(l43_by_sfx) & set(l45_by_sfx), key=bp._natural_key)
        only_l45 = set(l45_by_sfx) - set(l43_by_sfx)
        only_l43 = set(l43_by_sfx) - set(l45_by_sfx)
        if strict_l45_schema:
            if only_l45 != MTP_ONLY_SUFFIXES:
                raise ValueError(f"Unexpected L45-only suffixes vs L43: {sorted(only_l45)}")
            if only_l43 != MHC_ONLY_SUFFIXES:
                raise ValueError(f"Unexpected L43-only suffixes vs L45: {sorted(only_l43)}")
        for sfx in shared_sfx:
            a = l45_by_sfx[sfx]
            b = l43_by_sfx[sfx]
            for fld in ("dtype", "shape", "global_shape", "shard_mode", "shard_axis", "shard_index", "nbytes", "layout"):
                if a.get(fld) != b.get(fld):
                    raise ValueError(
                        f"Ref L43 TOC mismatch for {sfx} field={fld}: sidecar={a.get(fld)!r} vs L43={b.get(fld)!r}"
                    )

        # Also compare all 1,728 routed MoE + 6 shared expert + 2 router keys across layers 3, 43, 44.
        moe_layers_checked = 0
        moe_keys_checked = 0
        for lid in DEFAULT_REF_MOE_LAYERS:
            lpref = f"model.language_model.layers.{lid}."
            for sfx, a in l45_by_sfx.items():
                if not sfx.startswith("mlp."):
                    continue
                b = ref_by_name.get(lpref + sfx)
                if b is None:
                    raise ValueError(f"Missing {lpref + sfx} in reference rank0.bnzw")
                for fld in ("dtype", "shape", "global_shape", "shard_mode", "shard_axis", "nbytes", "layout"):
                    if a.get(fld) != b.get(fld):
                        raise ValueError(
                            f"Ref L{lid} MoE mismatch for {sfx} field={fld}: {a.get(fld)!r} vs {b.get(fld)!r}"
                        )
                moe_keys_checked += 1
            moe_layers_checked += 1

        ref_parity = {
            "checked": True,
            "reference_file": str(ref_pack_dir / "rank0.bnzw"),
            "shared_keys_matched_vs_l43": len(shared_sfx),
            "l45_only_keys": sorted(only_l45),
            "l43_only_keys": sorted(only_l43),
            "moe_layers_checked": list(DEFAULT_REF_MOE_LAYERS),
            "moe_keys_checked": moe_keys_checked,
            "mismatches": 0,
        }
        print(
            f"VERIFY_REF_TOC_OK shared_vs_l43={len(shared_sfx)} l45_only={len(only_l45)} "
            f"l43_only={len(only_l43)} moe_keys_checked={moe_keys_checked} mismatches=0",
            flush=True,
        )

    # 4. Reconstruct and byte-compare tensors directly against source HF safetensors bytes across all ranks.
    if verify_all_tensors:
        target_names = [t["name"] for t in hf_tensors if not bp.is_fp8_scale_tensor(t["name"])]
    else:
        target_set: set[str] = set()
        for t in hf_tensors:
            n = t["name"]
            if bp.is_fp8_scale_tensor(n):
                continue
            if ".mlp.experts." not in n:
                target_set.add(n)
            else:
                eid = bp.extract_expert_id(n)
                if eid in sample_experts:
                    target_set.add(n)
        target_names = sorted(target_set, key=bp._natural_key)

    hf_open: dict[Path, Any] = {}
    rk_open = [p.open("rb") for p in rank_files]
    checked_weights = 0
    checked_scales = 0
    checked_bytes_global = 0
    shifted_blocks_checked = 0
    total_blocks_checked = 0
    replicated_checked = 0
    sharded_untrans_checked = 0
    sharded_nfast_checked = 0
    sample_details: list[dict[str, Any]] = []

    try:
        for wname in target_names:
            ht = hf_by_name[wname]
            dt = str(ht["dtype"])
            hf_shape = list(ht["shape"])
            hf_raw = _read_hf_tensor_bytes(hf_open, ht)
            e0 = rank_by_name[0][wname]
            mode = str(e0["shard_mode"])
            layout = e0.get("layout")
            trans = (layout == "n_fastest")

            sname = wname + "_scale_inv"
            has_scale = (dt == "F8_E4M3" and sname in hf_by_name)
            if dt == "F8_E4M3" and not has_scale:
                raise ValueError(f"Missing companion scale tensor for FP8 weight {wname}")

            if has_scale:
                hs = hf_by_name[sname]
                s_hf_shape = list(hs["shape"])
                s_hf_raw = _read_hf_tensor_bytes(hf_open, hs)
                w_hf_u8 = np.frombuffer(hf_raw, dtype=np.uint8).reshape(hf_shape)
                s_hf_f32 = np.frombuffer(s_hf_raw, dtype=np.dtype("<f4")).reshape(s_hf_shape)
                exp_w_arr, exp_s_arr, st = bp.shift_ocp_e4m3_blocks_to_g2(
                    w_hf_u8, s_hf_f32, configured_blk=128
                )
                shifted_blocks_checked += int(st["shifted_blocks"])
                total_blocks_checked += int(st["total_blocks"])
                exp_w_bytes = np.ascontiguousarray(exp_w_arr).tobytes()
                exp_s_bytes = np.ascontiguousarray(exp_s_arr).tobytes()
            else:
                exp_w_arr = np.frombuffer(hf_raw, dtype=bp._raw_np_dtype(np, dt)).reshape(hf_shape)
                exp_w_bytes = hf_raw
                exp_s_arr = None
                exp_s_bytes = b""

            w_rank_arrs = []
            s_rank_arrs = []
            for r in range(tp):
                er = rank_by_name[r][wname]
                if er["dtype"] != dt or er["shard_mode"] != mode or er.get("layout") != layout:
                    raise ValueError(f"Rank {r} metadata drift on {wname}")
                rk_open[r].seek(rank_data_offsets[r] + int(er["offset"]))
                rb = rk_open[r].read(int(er["nbytes"]))
                if len(rb) != int(er["nbytes"]):
                    raise EOFError(f"Short read rank {r} {wname}")
                rarr = np.frombuffer(rb, dtype=bp._raw_np_dtype(np, dt)).reshape(er["shape"])
                if trans:
                    rarr = np.ascontiguousarray(rarr.T)
                w_rank_arrs.append(rarr)

                if has_scale:
                    es = rank_by_name[r][sname]
                    if es["dtype"] != "F32" or es["shard_mode"] != mode or es.get("layout") != layout:
                        raise ValueError(f"Rank {r} scale metadata drift on {sname}")
                    rk_open[r].seek(rank_data_offsets[r] + int(es["offset"]))
                    sb = rk_open[r].read(int(es["nbytes"]))
                    sarr = np.frombuffer(sb, dtype=np.dtype("<f4")).reshape(es["shape"])
                    if trans:
                        sarr = np.ascontiguousarray(sarr.T)
                    s_rank_arrs.append(sarr)

            if mode == "rep":
                for r in range(tp):
                    if w_rank_arrs[r].tobytes() != exp_w_bytes:
                        raise ValueError(f"BYTE DIFF on replicated tensor {wname} rank {r}!")
                    if has_scale and s_rank_arrs[r].tobytes() != exp_s_bytes:
                        raise ValueError(f"BYTE DIFF on replicated scale {sname} rank {r}!")
                replicated_checked += 1
            elif mode == "shard":
                toc_axis = int(e0["shard_axis"])
                hf_axis = (1 - toc_axis) if (trans and len(hf_shape) == 2) else toc_axis
                rebuilt_w = np.ascontiguousarray(np.concatenate(w_rank_arrs, axis=hf_axis))
                if list(rebuilt_w.shape) != hf_shape or rebuilt_w.tobytes() != exp_w_bytes:
                    raise ValueError(f"BYTE DIFF reconstructing sharded tensor {wname} along HF axis {hf_axis}!")
                if has_scale:
                    if exp_s_arr is None:
                        raise ValueError(f"Expected scale array missing for {wname}")
                    rebuilt_s = np.ascontiguousarray(np.concatenate(s_rank_arrs, axis=hf_axis))
                    if list(rebuilt_s.shape) != list(exp_s_arr.shape) or rebuilt_s.tobytes() != exp_s_bytes:
                        raise ValueError(f"BYTE DIFF reconstructing sharded scale {sname} along HF axis {hf_axis}!")
                if trans:
                    sharded_nfast_checked += 1
                else:
                    sharded_untrans_checked += 1
            else:
                raise ValueError(f"Unexpected shard_mode {mode!r} for {wname}")

            checked_weights += 1
            checked_bytes_global += int(ht["src_nbytes"])
            if has_scale:
                checked_scales += 1
                checked_bytes_global += int(hf_by_name[sname]["src_nbytes"])

            if not verify_all_tensors:
                sample_details.append({
                    "name": wname[len(include_prefix) :],
                    "dtype": dt,
                    "hf_shape": hf_shape,
                    "rank0_shape": list(e0["shape"]),
                    "mode": mode,
                    "toc_axis": int(e0["shard_axis"]),
                    "layout": layout or "row_major",
                    "has_scale": has_scale,
                    "diffs": 0,
                })
    finally:
        for f in hf_open.values():
            f.close()
        for f in rk_open:
            f.close()

    # Check manifest excluded counts match HF checkpoint accounting.
    total_hf_tensors = len(hf_tensors) + excl_cnt
    if int(manifest.get("excluded_tensors", -1)) != excl_cnt:
        raise ValueError(
            f"manifest excluded_tensors={manifest.get('excluded_tensors')} != actual {excl_cnt}"
        )
    if int(manifest.get("excluded_bytes", -1)) != excl_bytes:
        raise ValueError(
            f"manifest excluded_bytes={manifest.get('excluded_bytes')} != actual {excl_bytes}"
        )

    elapsed = time.monotonic() - t0
    report = {
        "status": "PASS",
        "out_dir": str(out_dir),
        "model_dir": str(model_dir),
        "include_prefix": include_prefix,
        "source_shards": source_shards,
        "hf_total_tensors": total_hf_tensors,
        "sidecar_tensors_per_rank": len(hf_tensors),
        "missing_tensors": 0,
        "extra_tensors": 0,
        "non_prefix_tensors": 0,
        "hf_excluded_tensors": excl_cnt,
        "hf_excluded_bytes": excl_bytes,
        "ranks": rank_verify_reports,
        "ref_parity": ref_parity,
        "reconstruction": {
            "mode": "all" if verify_all_tensors else "comprehensive_sample",
            "sample_experts": list(sample_experts) if not verify_all_tensors else "all_0..287",
            "weights_checked": checked_weights,
            "scales_checked": checked_scales,
            "total_tensors_checked": checked_weights + checked_scales,
            "global_bytes_checked": checked_bytes_global,
            "replicated_weights_checked": replicated_checked,
            "sharded_untransposed_weights_checked": sharded_untrans_checked,
            "sharded_n_fastest_weights_checked": sharded_nfast_checked,
            "fp8_shifted_blocks_checked": shifted_blocks_checked,
            "fp8_total_blocks_checked": total_blocks_checked,
            "byte_diffs": 0,
            "samples": sample_details,
        },
        "fp8_exp15_full_scan": {
            "enabled": bool(scan_all_fp8_exp15),
            "total_fp8_shards_scanned": sum(r["fp8_tensors"] for r in exp15_reports),
            "total_fp8_bytes_scanned": sum(r["fp8_bytes"] for r in exp15_reports),
            "remaining_finite_exp15_bytes": sum(r["remaining_finite_exp15_bytes"] for r in exp15_reports),
            "nan_bytes": sum(r["nan_bytes"] for r in exp15_reports),
        },
        "elapsed_s": round(elapsed, 3),
    }
    print(
        f"MTP_SIDECAR_VERIFY_PASS tensors={len(hf_tensors)} missing=0 extra=0 "
        f"reconstructed={checked_weights + checked_scales} (w={checked_weights}, s={checked_scales}) "
        f"byte_diffs=0 rem_exp15={report['fp8_exp15_full_scan']['remaining_finite_exp15_bytes']} "
        f"elapsed={elapsed:.2f}s",
        flush=True,
    )
    return report


def run_self_test(work_dir: Path) -> int:
    """Synthetic TP4 pack + verify self-test (no access to production model or packs)."""
    np = bp._require_numpy()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    src_dir = work_dir / "synth_hf"
    out_dir = work_dir / "synth_out"
    src_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261207)

    eh = rng.integers(0, 65535, size=(128, 256), dtype=np.dtype("<u2")).tobytes()
    enorm = rng.integers(0, 65535, size=(128,), dtype=np.dtype("<u2")).tobytes()
    idx_w = rng.integers(0, 65535, size=(128, 128), dtype=np.dtype("<u2")).tobytes()
    qb = rng.integers(0, 0x78, size=(512, 128), dtype=np.uint8)
    qb[0, 0] = 0x7E
    qb[256, 10] = 0xFE
    qb_sc = np.full((4, 1), 0.25, dtype=np.dtype("<f4"))
    eg = rng.integers(0, 0x78, size=(512, 256), dtype=np.uint8)
    eg[10, 10] = 0x7C
    eg_sc = np.full((4, 2), 0.5, dtype=np.dtype("<f4"))
    eu = rng.integers(0, 0x70, size=(512, 256), dtype=np.uint8)
    eu_sc = np.full((4, 2), 0.75, dtype=np.dtype("<f4"))
    ed = rng.integers(0, 0x78, size=(256, 512), dtype=np.uint8)
    ed[5, 400] = 0x79
    ed_sc = np.full((2, 4), 1.0, dtype=np.dtype("<f4"))
    other = np.zeros((16,), dtype=np.dtype("<u2")).tobytes()

    bp.write_synthetic_safetensors(
        src_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.layers.0.input_layernorm.weight": ("BF16", [16], other),
            "model.visual.patch.weight": ("BF16", [16], other),
            "model.language_model.layers.45.eh_proj.weight": ("BF16", [128, 256], eh),
            "model.language_model.layers.45.enorm.weight": ("BF16", [128], enorm),
            "model.language_model.layers.45.self_attn.indexer.wk.weight": ("BF16", [128, 128], idx_w),
            "model.language_model.layers.45.self_attn.q_b_proj.weight": ("F8_E4M3", [512, 128], qb.tobytes()),
            "model.language_model.layers.45.self_attn.q_b_proj.weight_scale_inv": ("F32", [4, 1], qb_sc.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.down_proj.weight": ("F8_E4M3", [256, 512], ed.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.down_proj.weight_scale_inv": ("F32", [2, 4], ed_sc.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [512, 256], eg.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.gate_proj.weight_scale_inv": ("F32", [4, 2], eg_sc.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.up_proj.weight": ("F8_E4M3", [512, 256], eu.tobytes()),
            "model.language_model.layers.45.mlp.experts.0.up_proj.weight_scale_inv": ("F32", [4, 2], eu_sc.tobytes()),
        },
    )
    (src_dir / "config.json").write_text(
        json.dumps({
            "model_type": "glm5_next",
            "architectures": ["Glm5NextForConditionalGeneration"],
            "quantization_config": {"weight_block_size": [128, 128]},
        }),
        encoding="utf-8",
    )
    spec_p = work_dir / "synth_spec.json"
    spec_p.write_text(
        json.dumps({
            "model_id": "glm-5.3-flash-synth",
            "sharding": {
                "ep_mode": "tp_sharded_experts",
                "rules": {
                    "column_parallel": ["q_b_proj", "kv_b_proj", "gate_proj", "up_proj"],
                    "row_parallel": ["o_proj", "down_proj"],
                    "replicated": ["norm", "layernorm", "indexer.", "q_a_proj", "kv_a_proj", ".mlp.gate.weight"],
                },
            },
        }),
        encoding="utf-8",
    )

    pack_sidecar(
        model_dir=src_dir,
        spec_path=spec_p,
        out_dir=out_dir,
        ref_pack_dir=None,
        tp=4,
        jobs=1,
        min_free_gib=0.1,
        strict_l45_schema=False,
        expected_tensors=11,
        expected_bytes=0,
    )
    rep = verify_sidecar(
        out_dir=out_dir,
        model_dir=src_dir,
        ref_pack_dir=None,
        expected_tensors=11,
        verify_all_tensors=True,
        scan_all_fp8_exp15=True,
        strict_l45_schema=False,
    )
    def _req(cond: object, msg: str) -> None:
        if not cond:
            raise ValueError(msg)

    _req(rep["status"] == "PASS", f"sidecar verify failed: {rep['status']}")
    _req(rep["sidecar_tensors_per_rank"] == 11, f"unexpected sidecar_tensors_per_rank={rep['sidecar_tensors_per_rank']}")
    _req(rep["hf_excluded_tensors"] == 2, f"unexpected hf_excluded_tensors={rep['hf_excluded_tensors']}")
    _req(rep["reconstruction"]["byte_diffs"] == 0, "non-zero reconstruction byte_diffs")
    _req(rep["fp8_exp15_full_scan"]["remaining_finite_exp15_bytes"] == 0, "remaining finite exp15 bytes")
    for r in range(4):
        _req((out_dir / f"mtp_l45_rank{r}.bnzw").is_file(), f"missing mtp_l45_rank{r}.bnzw")
        _req(not (out_dir / f"rank{r}.bnzw").exists(), f"unexpected rank{r}.bnzw")
    print("PACK_GLM_MTP_SIDECAR_SELF_TEST PASS")
    return 0


def default_selftest_dir() -> Path:
    if os.name == "nt":
        return Path("C:/AI Test/Gemini Test/Temporary/mtp_l45_selftest")
    return Path("/mnt/data2/Deletable Test/gemini/mtp_l45_selftest")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Pack and verify GLM-5.3-Flash native 1-layer MTP sidecar (layers.45.*) in exact .bnzw v2 format"
    )
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="Read-only HF safetensors directory")
    ap.add_argument("--spec", default=DEFAULT_SPEC_PATH, help="Read-only models/glm53_flash.json spec")
    ap.add_argument("--ref-pack", default=DEFAULT_REF_PACK_DIR, help="Read-only reference main TP4 pack directory")
    ap.add_argument("--no-ref-pack", action="store_true", help="Skip reference main pack cross-check")
    ap.add_argument("--out", default=DEFAULT_OUT_DIR, help="Output sidecar directory (must be separate from main pack)")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX, help="Exact tensor name prefix to include")
    ap.add_argument("--file-prefix", default=DEFAULT_FILE_PREFIX, help="Per-rank filename prefix (default: mtp_l45_rank)")
    ap.add_argument("--tp", type=int, default=DEFAULT_TP, choices=(1, 2, 4, 8), help="Tensor-parallel degree")
    ap.add_argument("--jobs", type=int, default=1, help="Worker threads (default 1 gentle I/O; hard-capped <= 8)")
    ap.add_argument("--min-free-gib", type=float, default=DEFAULT_MIN_FREE_GIB, help="Minimum free space guard (GiB)")
    ap.add_argument("--expected-tensors", type=int, default=DEFAULT_EXPECTED_TENSORS, help="Expected tensor count")
    ap.add_argument("--expected-bytes", type=int, default=DEFAULT_EXPECTED_BYTES, help="Expected global HF byte count")
    ap.add_argument("--no-strict-l45-schema", action="store_true", help="Disable hardcoded GLM-5.3 L45 TP4 schema check")
    ap.add_argument("--pack", action="store_true", help="Pack sidecar mtp_l45_rank{0..tp-1}.bnzw + manifest.json")
    ap.add_argument("--verify", action="store_true", help="Verify CRC32, schema, ref-pack TOC, and HF reconstruction")
    ap.add_argument("--verify-all-tensors", action="store_true", help="Reconstruct ALL tensors against HF (not just sample)")
    ap.add_argument("--skip-exp15-scan", action="store_true", help="Skip full-rank FP8 finite exp==15 byte scan")
    ap.add_argument("--report-json", default="", help="Optional path to write verification report JSON")
    ap.add_argument("--self-test", nargs="?", const="__DEFAULT__", default=None, help="Run synthetic TP4 self-test")
    args = ap.parse_args()

    if args.self_test is not None:
        st_dir = default_selftest_dir() if args.self_test == "__DEFAULT__" else Path(args.self_test).resolve()
        return run_self_test(st_dir)

    if not args.pack and not args.verify:
        ap.error("Specify --pack, --verify, or both (or --self-test)")

    model_dir = Path(args.model).resolve()
    spec_path = Path(args.spec).resolve() if args.spec else Path("")
    out_dir = Path(args.out).resolve()
    ref_dir = None if (args.no_ref_pack or not args.ref_pack) else Path(args.ref_pack).resolve()
    strict_schema = not args.no_strict_l45_schema

    summary: dict[str, Any] = {}
    if args.pack:
        summary["pack"] = pack_sidecar(
            model_dir=model_dir,
            spec_path=spec_path,
            out_dir=out_dir,
            ref_pack_dir=ref_dir,
            include_prefix=args.prefix,
            file_prefix=args.file_prefix,
            tp=args.tp,
            jobs=args.jobs,
            min_free_gib=args.min_free_gib,
            strict_l45_schema=strict_schema,
            expected_tensors=args.expected_tensors,
            expected_bytes=args.expected_bytes,
        )

    if args.verify:
        summary["verify"] = verify_sidecar(
            out_dir=out_dir,
            model_dir=model_dir,
            ref_pack_dir=ref_dir,
            include_prefix=args.prefix,
            expected_tensors=args.expected_tensors,
            verify_all_tensors=args.verify_all_tensors,
            scan_all_fp8_exp15=not args.skip_exp15_scan,
            strict_l45_schema=strict_schema,
        )

    if args.report_json:
        rp = Path(args.report_json).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        bp.atomic_write_bytes(rp, (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
        print(f"REPORT_WRITTEN path={rp}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
