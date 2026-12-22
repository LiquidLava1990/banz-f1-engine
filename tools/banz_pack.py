#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Engine offline weight inspector & streaming `.bnzw` TP1/TP2/TP4/TP8 packer (`banz_pack.py`).

Reads HuggingFace safetensors checkpoints (optionally guided by a declarative `models/*.json` spec)
and packs each rank's shard into a compact 256-byte-aligned `.bnzw` binary arena file:
  - 64-byte little-endian binary header:
      magic[8]="BNZW0001", version=2, flags, rank, world_size, align_bytes=256,
      tensor_count, toc_offset=72 (64 for v1), toc_len, data_offset, data_bytes
  - 8-byte v2 extension immediately after header at [64, 72):
      toc_crc32 (uint32 IEEE CRC-32 of raw TOC JSON bytes), reserved (uint32 = 0)
  - UTF-8 JSON TOC at [toc_offset, toc_offset + toc_len) carrying per-tensor full streaming
    `crc32`, `global_shape`, `shard_mode` (`rep|shard|fused2|fused3|kv_rep_shard|ep`),
    `shard_axis`, and `shard_index`
  - Contiguous 256-byte-aligned tensor payload streamed directly into ONE HBM arena (zero extra copies, R2 compliant)
  - Atomic writes (`*.tmp` + `fsync` + `os.replace`) for `rank*.bnzw`, `engram_host_table.bin`, and `manifest.json`
  - Optional 4096-byte page-aligned `engram_host_table.bin` mmap-ready host-RAM file (0 HBM bytes!)
    sorted by natural integer order (`shard_2` before `shard_10`) with monotone `global_row_offset`
  - Optional `--exclude-vision` / spec `sharding.rules.exclude_patterns` (off by default so multimodal
    checkpoints are preserved unless text-only serving is explicitly selected; saves ~0.83 GiB on Qwen4)

Usage:
  python3 banz_pack.py --model /mnt/fastmodels/GLM-5.3-Flash-FP8 --spec models/glm53_flash.json --tp 4 --inspect
  python3 banz_pack.py --model /mnt/fastmodels/GLM-5.3-Flash-FP8 --spec models/glm53_flash.json --tp 4 --pack --out /mnt/fastmodels/banz-packs/glm53f_tp4 --jobs 8
  python3 banz_pack.py --verify /mnt/fastmodels/banz-packs/glm53f_tp4
  python3 banz_pack.py --self-test "/mnt/data2/Deletable Test/gemini/bnzw_selftest"
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any, Protocol
import zlib


class _NdArray(Protocol):
    """Minimal structural protocol for NumPy ndarray parameters without importing numpy at module load."""

    @property
    def ndim(self) -> int:
        """Number of array dimensions."""
        ...

    @property
    def shape(self) -> tuple[int, ...]:
        """Tuple of array dimension sizes."""
        ...


class _SeekableReader(Protocol):
    """Minimal binary seekable reader protocol for streaming shard slicing."""

    def seek(self, offset: int, whence: int = 0) -> int:
        """Move stream cursor to byte offset."""
        ...

    def read(self, size: int = -1) -> bytes:
        """Read up to size bytes from the stream."""
        ...


class _ByteWriter(Protocol):
    """Minimal binary writer protocol for streaming shard emission."""

    def write(self, data: bytes | bytearray | memoryview) -> int:
        """Write raw bytes to the output stream."""
        ...

def _require(cond: object, msg: object = "invariant check failed") -> None:
    """Enforce a runtime invariant unconditionally (never stripped by python -O)."""
    if not cond:
        raise ValueError(str(msg))


MAGIC = b"BNZW0001"
VERSION_V1 = 1
VERSION = 2
SUPPORTED_VERSIONS = (VERSION_V1, VERSION)
HEADER_FMT = "<8sIIIIIIQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
_require(HEADER_SIZE == 64, 'HEADER_SIZE == 64')

HEADER_V2_EXT_FMT = "<II"
HEADER_V2_EXT_SIZE = struct.calcsize(HEADER_V2_EXT_FMT)
_require(HEADER_V2_EXT_SIZE == 8, 'HEADER_V2_EXT_SIZE == 8')

ALIGN = 256
ENGRAM_HOST_ALIGN = 4096
STREAM_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming window
MAX_CPU_JOBS = 8

FLAG_HAS_ENGRAM = 1 << 0
FLAG_HAS_DIFFUSION = 1 << 1
FLAG_HAS_CRC32 = 1 << 2

CRC_PLACEHOLDER = "0x00000000"

DTYPE_BYTES: dict[str, int] = {
    "F64": 8, "I64": 8, "U64": 8,
    "F32": 4, "I32": 4, "U32": 4,
    "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E4M3FNUZ": 1, "F8_E5M2": 1, "I8": 1, "U8": 1, "BOOL": 1,
    "F8_E8M0": 1,  # exponent-only block scales of FP4 experts (DeepSeek V4.1)
}

# P0-9: Fused [gate(I); up(I)] patterns requiring per-half contiguous `[gate_r | up_r]` sharding.
FUSED_HALF_PATS = ("gate_up_proj", "gate_up", "w13")

# P1-8: Multimodal vision tower patterns used when `--exclude-vision` is specified.
DEFAULT_VISION_EXCLUDE_PATTERNS = (
    "visual.", "vision_tower.", "vision_model.", "mm_projector.",
)

DEFAULT_COL_PATTERNS = (
    "gate_up_proj", "gate_up", "gate_proj", "up_proj", "q_proj", "k_proj", "v_proj",
    "q_b_proj", "kv_b_proj", "w13", "w1", "w3", "lm_head", "in_proj_qkvz", "in_proj_qkv",
)
DEFAULT_ROW_PATTERNS = ("down_proj", "o_proj", "out_proj", "w2", "wo_b")
DEFAULT_REP_PATTERNS = (
    "embed_tokens", "layernorm", ".norm", "norm.", "q_norm", "k_norm",
    "hc_", ".mlp.gate.weight", ".mlp.gate.bias", ".mlp.gate.e_score_correction_bias",
    "routing_bias", "a_log", "dt_bias", "conv1d",
    "q_a_proj", "kv_a_proj", "f_a_proj", "g_a_proj", "indexer.", "o_norm",
)
DEFAULT_ENGRAM_HOST_PATTERNS = (
    "engram.tables.", "engram_table", "engram.embed", "engram_memory.embedding",
)

# Generic recurrent replicated patterns that may be overridden by a more specific
# (or identical explicit) rule in `sharding.rules.column_parallel` (P0-10).
_GENERIC_COL_OVERRIDABLE_REP = frozenset({"conv1d", "a_log", "dt_bias"})

_RECURRENT_HEAD_PATS = (
    "q_conv1d", "k_conv1d", "v_conv1d", "a_log", "dt_bias",
    "b_proj", "f_b_proj", "g_b_proj", "in_proj_z", "in_proj_a", "in_proj_b",
)
_RECURRENT_KEY_HEAD_PATS = ("q_conv1d", "k_conv1d")

FP8_SCALE_SUFFIXES = (".weight_scale_inv", ".weight_scale", ".scale_inv", "_scale_inv")

_MLP_GATE_ROUTER_RE = re.compile(r"(?:^|\.)mlp\.gate(?:\.weight|\.bias|\.e_score|$)")
_Q_PROJ_RE = re.compile(r"(?:^|\.)q_proj(?:\.|$)")
_KV_PROJ_RE = re.compile(r"(?:^|\.)[kv]_proj(?:\.|$)")
_O_PROJ_RE = re.compile(r"(?:^|\.)o_proj(?:\.|$)")
_OUT_PROJ_RE = re.compile(r"(?:^|\.)out_proj(?:\.|$)")
_IN_PROJ_RE = re.compile(r"(?:^|\.)in_proj_[a-z0-9_]+(?:\.|$)")
_FUSED_QKV_RE = re.compile(r"(?:^|\.)in_proj_qkv(?:\.|$)")
_ROUTED_MOE_2D_RE = re.compile(
    r"(?:^|\.)experts\.\d+\.(?:gate_proj|up_proj|down_proj)(?:\.weight)?$"
)
_ROUTED_MOE_3D_RE = re.compile(
    r"(?:^|\.)experts\.(?:gate_up_proj|gate_proj|up_proj|down_proj)(?:\.weight)?$"
)
_CONV1D_WEIGHT_RE = re.compile(r"(?:^|\.)(?:[a-z0-9_]*conv1d)\.weight$")
_GDN_PARAM_RE = re.compile(r"(?:^|\.)(?:a_log|dt_bias)$")
_SHARD_IDX_RE = re.compile(r"^(.*)\.shard_(\d+)(?:\.|$)")
_BLOCK_QUANT_RE = re.compile(r"block(\d+)")
_NATURAL_SPLIT_RE = re.compile(r"(\d+)")

G2_FP8_143_MAX = 240.0
DENSE_FP8_BLOCK = 128
DENSE_FP8_MIN_DIM = 64

_DENSE_FP8_NEVER_TOKENS = (
    "layernorm", ".norm", "norm.", "q_norm", "k_norm", "o_norm", "hc_norm",
    ".bias", "a_log", "dt_bias", "conv1d", "embed_tokens", "embedding",
    "in_proj_a", "in_proj_b", "block_inject_weight", "shared_expert_gate",
    "indexer.", "visual.", "vision_tower.", "vision_model.", "mm_projector.",
    "fc_embedding", "fc_hidden", "routing_bias", "e_score_correction_bias",
)


def _require_numpy() -> Any:
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "numpy is required for --ocp-to-g2-fp8, --pretranspose-moe-n-fast, "
            "--quant-dense-fp8, and --upcast-gdn-params"
        ) from exc
    return np


def _rhne_half_int(val: int) -> int:
    """Round non-negative integer `val / 2` to nearest integer, ties to even (RHNE)."""
    q = val >> 1
    if (val & 1) and (q & 1):
        q += 1
    return q


def build_ocp_e4m3_div2_lut() -> bytes:
    """Exact 256-byte LUT dividing OCP float8_e4m3fn (bias 7) by 2.0 into Gaudi 2 IEEE fp8_143.

    - Normal `e >= 2` (incl. finite `e == 15, m in 0..6` = [256..448]): `e -> e - 1` (0 mantissa loss!).
    - Normal `e == 1`: subnormal `(8 + m) / 2` with RHNE (`m == 7` rounds to `8` -> `e=1, m=0` = `2^-6`).
    - Subnormal `e == 0`: `m / 2` with RHNE (`+0.0 -> 0x00`, `-0.0 -> 0x80`).
    - NaN (`0x7F`, `0xFF`) -> `0x7F` (canonical Gaudi 2 `fp8_143` NaN).
    """
    lut = bytearray(256)
    for b in range(256):
        s = b & 0x80
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15 and m == 7:
            lut[b] = 0x7F
        elif e >= 2:
            lut[b] = s | ((e - 1) << 3) | m
        elif e == 1:
            lut[b] = s | _rhne_half_int(8 + m)
        else:
            lut[b] = s | _rhne_half_int(m)
    return bytes(lut)


def build_fp8_e4m3_to_f32_table(gaudi2_ieee: bool = False) -> list[float]:
    """Decode all 256 FP8 E4M3 byte codes (OCP E4M3FN or Gaudi 2 IEEE FP8_143, bias 7) to float."""
    out: list[float] = [0.0] * 256
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0x0F
        m = b & 0x07
        if e == 15:
            if gaudi2_ieee:
                out[b] = (sign * float("inf")) if m == 0 else float("nan")
            else:
                out[b] = float("nan") if m == 7 else sign * (2.0 ** 8) * (1.0 + m / 8.0)
        elif e == 0:
            out[b] = math.copysign(0.0, sign) if m == 0 else sign * (2.0 ** -6) * (m / 8.0)
        else:
            out[b] = sign * (2.0 ** (e - 7)) * (1.0 + m / 8.0)
    return out


OCP_E4M3_DIV2_LUT_BYTES = build_ocp_e4m3_div2_lut()
# Compile-time mathematical invariant: NO shifted byte can ever be a finite OCP exp==15 code!
_require(all(not (0x78 <= (b & 0x7F) <= 0x7E) for b in OCP_E4M3_DIV2_LUT_BYTES), 'all(not (0x78 <= (b & 0x7F) <= 0x7E) for b in OCP_E4M3_DIV2_LUT_BYTES)')
_NP_CACHE: dict[str, Any] = {}


def _get_fp8_np_luts(np: Any) -> tuple[Any, Any, Any]:
    if "div2" not in _NP_CACHE:
        _NP_CACHE["div2"] = np.frombuffer(OCP_E4M3_DIV2_LUT_BYTES, dtype=np.uint8).copy()
        _NP_CACHE["ocp_f32"] = np.array(build_fp8_e4m3_to_f32_table(False), dtype=np.float32)
        _NP_CACHE["g2_f32"] = np.array(build_fp8_e4m3_to_f32_table(True), dtype=np.float32)
    return _NP_CACHE["div2"], _NP_CACHE["ocp_f32"], _NP_CACHE["g2_f32"]


def _swar_block_exp15_mask(np: Any, we: Any, nr: int, nc: int, blk_r: int, blk_c: int) -> tuple[Any, bool]:
    """Detect `[blk_r, blk_c]` blocks containing any finite OCP `exp==15` byte (`0x78..0x7E`, `0xF8..0xFE`).

    Returns `(blk_mask[nr, nc], has_any_nan)` using zero-carry 8-bytes-per-op SWAR `uint64` math
    when `we` is C-contiguous and `blk_c % 8 == 0` with exact fit:
      - `x = b & 0x7F` (bit 7 strictly 0, so `+0x08` and `+0x01` NEVER carry across lanes!)
      - bit 7 of `(x + 0x08) & ~(x + 0x01)` is 1 iff `x in [0x78..0x7E]` (excludes `0x7F`/`0xFF` NaN!).
      - bit 7 of `(x + 0x01)` is 1 iff `x == 0x7F` (0x7F or 0xFF NaN).
    """
    rows, cols = we.shape
    exact_fit = (rows == nr * blk_r) and (cols == nc * blk_c)
    if exact_fit and we.flags["C_CONTIGUOUS"] and (blk_c % 8 == 0) and (cols % 8 == 0):
        wu = we.view(np.uint64).reshape(nr, blk_r, nc, blk_c // 8)
        m7f = np.uint64(0x7F7F7F7F7F7F7F7F)
        m08 = np.uint64(0x0808080808080808)
        m01 = np.uint64(0x0101010101010101)
        m80 = np.uint64(0x8080808080808080)
        x = wu & m7f
        is_nan_bits = (x + m01) & m80
        hit = ((x + m08) & ~is_nan_bits) & m80
        return hit.any(axis=(1, 3)), bool(is_nan_bits.any())

    # Exact byte fallback for partial tail blocks or tiny unaligned synthetic tests.
    mag = np.bitwise_and(we, np.uint8(0x7F))
    has_nan = bool((mag == np.uint8(0x7F)).any())
    fin_exp15 = (mag >= np.uint8(0x78)) & (mag <= np.uint8(0x7E))
    if not bool(fin_exp15.any()):
        return np.zeros((nr, nc), dtype=np.bool_), has_nan
    if exact_fit:
        return fin_exp15.reshape(nr, blk_r, nc, blk_c).any(axis=(1, 3)), has_nan
    pad_r = nr * blk_r - rows
    pad_c = nc * blk_c - cols
    padded = np.pad(fin_exp15, ((0, pad_r), (0, pad_c)), constant_values=False)
    return padded.reshape(nr, blk_r, nc, blk_c).any(axis=(1, 3)), has_nan


def shift_ocp_e4m3_blocks_to_g2(
    w_u8: _NdArray,
    scale_f32: _NdArray,
    configured_blk: int = 128,
    raw_buf: bytearray | None = None,
) -> tuple[_NdArray, _NdArray, dict[str, int]]:
    """Shift only `[blk_r, blk_c]` blocks containing finite OCP `exp==15` bytes (`[256..448]`) by `÷2`.

    Blocks without finite `exp==15` bytes remain 100% bit-identical. Companion `scale_f32` entries
    for shifted blocks are multiplied by `2.0f`. Supports 2D `[N, K]` and 3D `[E, N, K]`.
    Uses SWAR `uint64` detection + C-level `translate(OCP_E4M3_DIV2_LUT_BYTES)` (~1.5-2.5 GiB/s).
    """
    np = _require_numpy()
    div2_lut, _, _ = _get_fp8_np_luts(np)
    if w_u8.ndim not in (2, 3):
        raise ValueError(f"Expected 2D/3D FP8 weight array, got shape {w_u8.shape}")
    if scale_f32.ndim != w_u8.ndim:
        raise ValueError(f"Scale shape {scale_f32.shape} rank != weight shape {w_u8.shape}")

    is_2d = w_u8.ndim == 2
    w3 = w_u8[np.newaxis, :, :] if is_2d else w_u8
    s3 = scale_f32[np.newaxis, :, :] if is_2d else scale_f32
    e_cnt, rows, cols = w3.shape
    se_cnt, nr, nc = s3.shape
    if se_cnt != e_cnt:
        raise ValueError(f"Expert count mismatch: weight={e_cnt}, scale={se_cnt}")

    blk_r = resolve_scale_block_size(rows, nr, configured_blk)
    blk_c = resolve_scale_block_size(cols, nc, configured_blk)
    blks_per_e = int(nr * nc)
    total_blocks = int(e_cnt * blks_per_e)
    shifted_blocks = 0
    nan_canon = 0
    scale_overflow = 0

    def _shift_2d(we: Any, src_ba: bytearray | None) -> tuple[Any, Any, int, int]:
        m, has_nan = _swar_block_exp15_mask(np, we, nr, nc, blk_r, blk_c)
        cnt = int(m.sum())
        if cnt == 0:
            return we, m, 0, 0
        nan_c = 0
        if cnt == blks_per_e:
            raw_b = src_ba if src_ba is not None else np.ascontiguousarray(we).tobytes()
            if has_nan:
                nan_c = raw_b.count(0xFF)
            tr_b = raw_b.translate(OCP_E4M3_DIV2_LUT_BYTES)
            return np.frombuffer(tr_b, dtype=np.uint8).reshape(rows, cols), m, cnt, nan_c
        if cnt * 2 >= blks_per_e:
            # Majority shifted (e.g. Qwen4 99.8%): C-translate entire matrix, restore rare unshifted blocks!
            raw_b = src_ba if src_ba is not None else np.ascontiguousarray(we).tobytes()
            has_ff = raw_b.count(0xFF) if has_nan else 0
            tr_raw = raw_b.translate(OCP_E4M3_DIV2_LUT_BYTES)
            tr_ba = tr_raw if isinstance(tr_raw, bytearray) else bytearray(tr_raw)
            tr_arr = np.frombuffer(tr_ba, dtype=np.uint8).reshape(rows, cols)
            restored_ff = 0
            for br, bc in np.argwhere(~m):
                r0 = int(br) * blk_r
                r1 = min(rows, r0 + blk_r)
                c0 = int(bc) * blk_c
                c1 = min(cols, c0 + blk_c)
                sub = we[r0:r1, c0:c1]
                if has_ff:
                    restored_ff += int((sub == np.uint8(0xFF)).sum())
                tr_arr[r0:r1, c0:c1] = sub
            nan_c = has_ff - restored_ff
            return tr_arr, m, cnt, nan_c
        # Sparse shift: copy and LUT-translate only touched blocks.
        cp = np.array(we, dtype=np.uint8, copy=True)
        for br, bc in np.argwhere(m):
            r0 = int(br) * blk_r
            r1 = min(rows, r0 + blk_r)
            c0 = int(bc) * blk_c
            c1 = min(cols, c0 + blk_c)
            sub = cp[r0:r1, c0:c1]
            if has_nan:
                nan_c += int((sub == np.uint8(0xFF)).sum())
            cp[r0:r1, c0:c1] = div2_lut[sub]
        return cp, m, cnt, nan_c

    if is_2d:
        out_w, m0, shifted_blocks, nan_canon = _shift_2d(w3[0], raw_buf)
        if shifted_blocks == 0:
            out_s = scale_f32
        else:
            out_s = np.array(scale_f32, dtype=np.dtype("<f4"), copy=True)
            prev_fin = np.isfinite(out_s) & m0
            out_s[m0] = (out_s[m0] * np.float32(2.0)).astype(np.dtype("<f4"))
            scale_overflow = int((prev_fin & ~np.isfinite(out_s)).sum())
    else:
        out_w = None
        out_s = None
        for ei in range(e_cnt):
            we_out, me, cnt, nc_i = _shift_2d(w3[ei], None)
            if cnt > 0:
                if out_w is None:
                    out_w = np.array(w3, dtype=np.uint8, copy=True)
                    out_s = np.array(s3, dtype=np.dtype("<f4"), copy=True)
                out_w[ei] = we_out
                prev_fin = np.isfinite(out_s[ei]) & me
                out_s[ei, me] = (out_s[ei, me] * np.float32(2.0)).astype(np.dtype("<f4"))
                scale_overflow += int((prev_fin & ~np.isfinite(out_s[ei])).sum())
                shifted_blocks += cnt
                nan_canon += nc_i
        if out_w is None:
            out_w = w_u8
            out_s = scale_f32

    return (
        out_w,
        out_s,
        {
            "total_blocks": total_blocks,
            "shifted_blocks": shifted_blocks,
            "remaining_finite_exp15_bytes": 0,
            "nan_bytes_canonicalized": nan_canon,
            "scale_overflow_count": scale_overflow,
        },
    )


def f32_to_g2_fp8_143_rhne(x_f32: _NdArray | float | list[float]) -> _NdArray:
    """Exact vectorized IEEE-754 FP32 -> native Gaudi 2 IEEE FP8_143 (bias 7, max 240.0, RHNE)."""
    np = _require_numpy()
    xf = np.asarray(x_f32, dtype=np.float32)
    u32 = xf.view(np.uint32)
    sign = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u = u32 & np.uint32(0x7FFFFFFF)
    is_nan = abs_u > np.uint32(0x7F800000)

    # Clamp finite/inf magnitudes to 240.0f (`0x43700000` -> `0x77`).
    clipped = np.clip(np.where(is_nan, np.float32(0.0), np.abs(xf)), np.float32(0.0), np.float32(G2_FP8_143_MAX))
    cu = clipped.view(np.uint32)

    # Normal path: |x| >= 2^-6 (`0x3C800000`, exp_f32 >= 121).
    is_norm = cu >= np.uint32(0x3C800000)
    cu_norm = np.where(is_norm, cu, np.uint32(0x3C800000))
    exp_f = (cu_norm >> np.uint32(23)) & np.uint32(0xFF)
    mant_f = cu_norm & np.uint32(0x7FFFFF)
    e = exp_f - np.uint32(120)
    m = mant_f >> np.uint32(20)
    rem = mant_f & np.uint32(0xFFFFF)
    round_up = ((rem > np.uint32(0x80000)) | ((rem == np.uint32(0x80000)) & ((m & np.uint32(1)) != 0))).astype(np.uint32)
    code_norm = np.minimum(((e << np.uint32(3)) | m) + round_up, np.uint32(0x77)).astype(np.uint8)

    # Subnormal path: |x| < 2^-6 -> scale by 2^9 = 512.0 and RHNE (`np.rint` is IEEE ties-to-even).
    # `q == 8` naturally encodes `0x08` (`e=1, m=0` = `2^-6`).
    sub_scaled = np.where(is_norm, np.float32(0.0), clipped * np.float32(512.0))
    code_sub = np.rint(sub_scaled).astype(np.uint8)

    mag_code = np.where(is_norm, code_norm, code_sub)
    out = (sign | mag_code).astype(np.uint8)
    if bool(is_nan.any()):
        out = np.where(is_nan, np.uint8(0x7F), out)
    return out


def quantize_bf16_to_g2_fp8_143_block128(
    w_bf16_u16: _NdArray,
    block_size: int = DENSE_FP8_BLOCK,
) -> tuple[_NdArray, _NdArray, float]:
    """Quantize a 2D BF16 weight `[N, K]` into block-`[128, 128]` native Gaudi 2 FP8_143 + F32 scales.

    Returns `(w_fp8_u8[N, K], weight_scale_inv_f32[ceil(N/blk), ceil(K/blk)], worst_block_cosine)`.
    """
    np = _require_numpy()
    _, _, g2_f32_lut = _get_fp8_np_luts(np)
    if w_bf16_u16.ndim != 2:
        raise ValueError(f"Expected 2D BF16 weight, got shape {w_bf16_u16.shape}")
    rows, cols = w_bf16_u16.shape
    nr = (rows + block_size - 1) // block_size
    nc = (cols + block_size - 1) // block_size
    pad_r = nr * block_size - rows
    pad_c = nc * block_size - cols

    w_f32 = (w_bf16_u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    if pad_r or pad_c:
        w_pad = np.pad(w_f32, ((0, pad_r), (0, pad_c)), constant_values=np.float32(0.0))
    else:
        w_pad = w_f32

    blocks = w_pad.reshape(nr, block_size, nc, block_size)
    abs_blocks = np.where(np.isfinite(blocks), np.abs(blocks), np.float32(0.0))
    amax = abs_blocks.max(axis=(1, 3))
    scale = np.where(amax > np.float32(0.0), amax / np.float32(G2_FP8_143_MAX), np.float32(1.0)).astype(np.float32)
    inv_scale = (np.float32(1.0) / scale)[:, np.newaxis, :, np.newaxis]
    q_blocks = f32_to_g2_fp8_143_rhne(blocks * inv_scale)

    # Compute exact per-block cosine similarity (zero padding adds 0 to dot and norms).
    deq = g2_f32_lut[q_blocks] * scale[:, np.newaxis, :, np.newaxis]
    b64 = np.where(np.isfinite(blocks), blocks, np.float32(0.0)).astype(np.float64)
    d64 = np.where(np.isfinite(deq), deq, np.float32(0.0)).astype(np.float64)
    dot = (b64 * d64).sum(axis=(1, 3))
    nb = np.sqrt((b64 * b64).sum(axis=(1, 3)))
    nd = np.sqrt((d64 * d64).sum(axis=(1, 3)))
    denom = nb * nd
    nonzero = nb > 0.0
    if bool(nonzero.any()):
        cos_vals = np.where(denom > 0.0, dot / np.where(denom > 0.0, denom, 1.0), 0.0)
        worst_cos = float(cos_vals[nonzero].min())
    else:
        worst_cos = 1.0

    w_fp8 = np.ascontiguousarray(q_blocks.reshape(nr * block_size, nc * block_size)[:rows, :cols])
    scale_le = np.ascontiguousarray(scale.astype(np.dtype("<f4")))
    return w_fp8, scale_le, worst_cos


def is_dense_fp8_eligible(
    name: str,
    dtype: str,
    shape: list[int],
    existing_scales: set[str],
    quant_lm_head: bool = False,
) -> bool:
    """Return True iff tensor is an eligible 2D BF16 dense projection for `--quant-dense-fp8`."""
    if dtype != "BF16" or len(shape) != 2:
        return False
    if shape[0] < DENSE_FP8_MIN_DIM or shape[1] < DENSE_FP8_MIN_DIM:
        return False
    low = name.lower()
    if is_fp8_scale_tensor(name):
        return False
    if f"{name}_scale_inv" in existing_scales or f"{name}.weight_scale_inv" in existing_scales:
        return False
    if _MLP_GATE_ROUTER_RE.search(low):
        return False
    if any(tok in low for tok in _DENSE_FP8_NEVER_TOKENS):
        return False
    if ".experts." in low and "shared_expert" not in low:
        return False
    if low == "lm_head.weight" or low.endswith(".lm_head.weight"):
        return bool(quant_lm_head)
    if (
        _IN_PROJ_RE.search(low)
        or _OUT_PROJ_RE.search(low)
        or _Q_PROJ_RE.search(low)
        or _KV_PROJ_RE.search(low)
        or _O_PROJ_RE.search(low)
        or "shared_expert." in low
        or "shared_experts." in low
        or "input_mix_weight_" in low
    ):
        return True
    return False


def is_routed_moe_weight_name(name: str, ndim: int) -> bool:
    low = name.lower()
    if "shared_expert" in low or is_fp8_scale_tensor(name):
        return False
    if ndim == 2:
        return bool(_ROUTED_MOE_2D_RE.search(low))
    if ndim == 3:
        return bool(_ROUTED_MOE_3D_RE.search(low))
    return False


def is_conv1d_weight_name(name: str, shape: list[int]) -> bool:
    low = name.lower()
    if is_fp8_scale_tensor(name):
        return False
    if not _CONV1D_WEIGHT_RE.search(low):
        return False
    # P1-4: Only treat 2D conv1d weights as tap-fastest when D > k (never re-flip [k, D]).
    return (len(shape) == 3 and shape[1] == 1) or (len(shape) == 2 and shape[0] > shape[1])


def is_gdn_scalar_param_name(name: str) -> bool:
    return bool(_GDN_PARAM_RE.search(name.lower()))


def synthetic_scale_name_for(weight_name: str) -> str:
    if weight_name.lower().endswith(".weight"):
        return weight_name + "_scale_inv"
    return weight_name + ".weight_scale_inv"


def _can_shard_with_block128(item: dict[str, Any], world_size: int, block_size: int = DENSE_FP8_BLOCK) -> bool:
    if world_size <= 1:
        return True
    mode = item["mode"]
    axis = item["axis"]
    shape = item["shape"]
    if mode in ("rep", "ep_expert"):
        return True
    if mode == "shard":
        return shape[axis] % block_size == 0 and (shape[axis] // world_size) % block_size == 0
    if mode in ("fused2", "fused3"):
        splits = item.get("fused_splits") or []
        return bool(splits) and all(s % block_size == 0 and (s // world_size) % block_size == 0 for s in splits)
    if mode == "kv_rep_shard":
        kv_h = int(item.get("kv_heads", 0) or 0)
        return kv_h > 0 and shape[axis] % block_size == 0 and (shape[axis] // kv_h) % block_size == 0
    return False


def _natural_key(name: str) -> list[int | str]:
    """P0-11: Natural integer sort key so `shard_2` precedes `shard_10`."""
    return [int(t) if t.isdigit() else t for t in _NATURAL_SPLIT_RE.split(name)]


def dtype_bytes(dtype: str) -> int:
    if dtype not in DTYPE_BYTES:
        raise ValueError(
            f"Unsupported tensor dtype {dtype!r}; supported dtypes: {sorted(DTYPE_BYTES)}"
        )
    return DTYPE_BYTES[dtype]


def resolve_ep_flag(spec: dict[str, Any] | None, ep_override: bool | None) -> bool:
    if ep_override is not None:
        return bool(ep_override)
    return str((spec or {}).get("sharding", {}).get("ep_mode", "none")) == "ep_local_experts"


def align_up(val: int, align: int) -> int:
    return (val + align - 1) & ~(align - 1)


def crc32_update(data: bytes | bytearray | memoryview, seed: int = 0) -> int:
    """C-accelerated IEEE 802.3 CRC-32 checksum (exact parity with C++ bnzw_crc32_update)."""
    return zlib.crc32(data, seed) & 0xFFFFFFFF


def parse_crc32_value(val: object) -> int:
    if isinstance(val, int) and not isinstance(val, bool):
        if 0 <= val <= 0xFFFFFFFF:
            return val
        raise ValueError(f"CRC32 integer out of uint32 range: {val}")
    if isinstance(val, str):
        s = val.strip()
        if s.lower().startswith("0x"):
            s = s[2:]
        if not s or len(s) > 8:
            raise ValueError(f"Malformed hex CRC32 string: {val!r}")
        return int(s, 16)
    raise ValueError(f"Unsupported CRC32 representation: {val!r}")


def fnv1a_64(data: bytes, seed: int = 0xCBF29CE484222325) -> int:
    """Optional FNV-1a 64-bit checksum for cross-checking C++ BnzwLoader::verify_cpu."""
    h = seed
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


class CrcWriter:
    """Streaming file-writer proxy computing full-tensor zlib.crc32 in a single pass."""

    __slots__ = ("_dst", "crc", "nbytes")

    def __init__(self, dst_f: Any) -> None:
        self._dst = dst_f
        self.crc = 0
        self.nbytes = 0

    def reset(self) -> None:
        self.crc = 0
        self.nbytes = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        if not data:
            return 0
        self.crc = zlib.crc32(data, self.crc) & 0xFFFFFFFF
        self.nbytes += len(data)
        return self._dst.write(data)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """P1-7: Write `*.tmp`, flush + fsync, then atomically `os.replace`."""
    tmp_path = path.parent / (path.name + ".tmp")
    moved = False
    try:
        with tmp_path.open("wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        moved = True
    finally:
        if not moved and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def read_safetensors_header(path: Path) -> tuple[dict[str, Any], int]:
    with path.open("rb") as f:
        hlen_bytes = f.read(8)
        if len(hlen_bytes) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        hlen = struct.unpack("<Q", hlen_bytes)[0]
        hdr = json.loads(f.read(hlen).decode("utf-8"))
        return hdr, 8 + hlen


def resolve_exclude_patterns(
    spec: dict[str, Any] | None,
    exclude_vision: bool = False,
    extra_exclude_patterns: list[str] | None = None,
) -> tuple[str, ...]:
    """P1-8: Collect tensor exclusion patterns from spec + CLI flags."""
    pats: list[str] = []
    rules = (spec or {}).get("sharding", {}).get("rules", {})
    spec_excl = rules.get("exclude_patterns") or (spec or {}).get("sharding", {}).get("exclude_patterns") or []
    pats.extend(str(p) for p in spec_excl if p)
    if exclude_vision:
        pats.extend(DEFAULT_VISION_EXCLUDE_PATTERNS)
    if extra_exclude_patterns:
        pats.extend(str(p) for p in extra_exclude_patterns if p)
    return tuple(dict.fromkeys(p.lower() for p in pats if p))


def filter_excluded_tensors(
    tensors: list[dict[str, Any]],
    exclude_patterns: tuple[str, ...],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not exclude_patterns:
        return tensors, []
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    for t in tensors:
        low = t["name"].lower()
        if any(p in low for p in exclude_patterns):
            dropped.append(t)
        else:
            kept.append(t)
    return kept, dropped


def scan_model(model_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    cfg: dict[str, Any] = {}
    cfg_p = model_dir / "config.json"
    if cfg_p.exists():
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))

    shards = sorted(model_dir.glob("*.safetensors"), key=lambda p: _natural_key(p.name))
    tensors: list[dict[str, Any]] = []
    for sh in shards:
        hdr, data_base = read_safetensors_header(sh)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            off0, off1 = meta["data_offsets"]
            dt = str(meta["dtype"])
            dtype_bytes(dt)  # Fail early with clear error on unsupported dtype
            tensors.append({
                "name": name,
                "file": sh,
                "src_offset": data_base + off0,
                "src_nbytes": off1 - off0,
                "dtype": dt,
                "shape": [int(x) for x in meta["shape"]],
            })
    # P0-11: Natural integer sort (`shard_2` precedes `shard_10`, `experts.2` precedes `experts.10`).
    tensors.sort(key=lambda x: _natural_key(x["name"]))
    return cfg, tensors


def _resolve_configured_block_size(spec: dict[str, Any] | None, cfg: dict[str, Any] | None) -> int:
    moe_dim = (spec or {}).get("dimensions", {}).get("ffn", {}).get("moe", {})
    wbs = moe_dim.get("weight_block_size")
    if isinstance(wbs, list) and wbs and int(wbs[0]) > 0:
        return int(wbs[0])
    qcfg = (cfg or {}).get("quantization_config")
    if not isinstance(qcfg, dict):
        tc = (cfg or {}).get("text_config")
        qcfg = tc.get("quantization_config") if isinstance(tc, dict) else {}
    if isinstance(qcfg, dict):
        cwbs = qcfg.get("weight_block_size")
        if isinstance(cwbs, list) and cwbs and int(cwbs[0]) > 0:
            return int(cwbs[0])
    quant_str = str((spec or {}).get("hf_reference", {}).get("quantization", "")).lower()
    m = _BLOCK_QUANT_RE.search(quant_str)
    if m:
        val = int(m.group(1))
        if val > 0:
            return val
    return 0


def resolve_scale_block_size(parent_dim: int, scale_dim: int, configured_blk: int) -> int:
    """Infer exact block size along an FP8 scale axis (honoring configured block size when consistent)."""
    if scale_dim <= 0:
        raise ValueError(f"Invalid scale dimension {scale_dim} for parent_dim={parent_dim}")
    if configured_blk > 0 and -(-parent_dim // configured_blk) == scale_dim:
        return configured_blk
    return -(-parent_dim // scale_dim)


def _matches_fused_half(low: str) -> bool:
    return any(p in low for p in FUSED_HALF_PATS)


class ShardingPolicy:
    def __init__(
        self,
        spec: dict[str, Any] | None,
        extra_engram_patterns: list[str] | None = None,
        num_kv_heads: int = 0,
        head_dim: int = 0,
        cfg: dict[str, Any] | None = None,
    ):
        rules = (spec or {}).get("sharding", {}).get("rules", {})
        self.col_pats = tuple(p.lower() for p in rules.get("column_parallel", DEFAULT_COL_PATTERNS))
        self.row_pats = tuple(p.lower() for p in rules.get("row_parallel", DEFAULT_ROW_PATTERNS))
        self.rep_pats = tuple(p.lower() for p in rules.get("replicated", DEFAULT_REP_PATTERNS))
        host_pats = list(rules.get("host_ram_only", []))
        engram_cfg = (spec or {}).get("dimensions", {}).get("engram_host_prefetch", {})
        if engram_cfg.get("enabled"):
            host_pats.extend(engram_cfg.get("host_tensor_patterns", DEFAULT_ENGRAM_HOST_PATTERNS))
        else:
            host_pats.extend(DEFAULT_ENGRAM_HOST_PATTERNS)
        if extra_engram_patterns:
            host_pats.extend(extra_engram_patterns)
        self.host_pats = tuple(dict.fromkeys(p.lower() for p in host_pats if p))

        # Resolve attention head geometry (P0-1, P1-5).
        attn_dim = (spec or {}).get("dimensions", {}).get("attention", {})
        text_cfg = (cfg or {}).get("text_config") if isinstance((cfg or {}).get("text_config"), dict) else (cfg or {})
        spec_q = int(attn_dim.get("num_attention_heads", 0) or 0)
        cfg_q = int(text_cfg.get("num_attention_heads", 0) or 0)
        self.num_attn_heads = spec_q or cfg_q

        spec_kv = int(attn_dim.get("num_key_value_heads", 0) or 0)
        spec_hd = int(attn_dim.get("head_dim", 0) or 0)
        cfg_kv = int(text_cfg.get("num_key_value_heads", 0) or 0)
        cfg_hd = int(text_cfg.get("head_dim", 0) or 0)
        if cfg_hd == 0:
            h_sz = int(text_cfg.get("hidden_size", 0) or 0)
            if h_sz > 0 and cfg_q > 0 and h_sz % cfg_q == 0:
                cfg_hd = h_sz // cfg_q
        self.num_kv_heads = int(num_kv_heads) if num_kv_heads > 0 else (spec_kv or cfg_kv)
        self.head_dim = int(head_dim) if head_dim > 0 else (spec_hd or cfg_hd)

        # Resolve recurrent (KDA / GDN) head geometry for P0-10 & P1-6 (`fused3`).
        rec_dim = (spec or {}).get("dimensions", {}).get("recurrent", {})
        lin_cfg = text_cfg.get("linear_attn_config") if isinstance(text_cfg.get("linear_attn_config"), dict) else {}
        self.rec_kind = str(rec_dim.get("kind", "")).upper()
        if not self.rec_kind:
            if isinstance(lin_cfg.get("kda_layers"), list) and lin_cfg.get("kda_layers"):
                self.rec_kind = "KDA"
            elif (
                text_cfg.get("linear_num_key_heads") is not None
                or text_cfg.get("linear_num_value_heads") is not None
                or any(
                    "linear_attention" in str(lt).lower() or "gdn" in str(lt).lower()
                    for lt in (text_cfg.get("layer_types") or [])
                )
            ):
                self.rec_kind = "GDN"
        self.rec_num_heads = int(
            rec_dim.get("num_heads")
            or lin_cfg.get("num_heads")
            or text_cfg.get("linear_num_value_heads")
            or 0
        )
        self.rec_num_key_heads = int(
            rec_dim.get("num_key_heads")
            or lin_cfg.get("num_key_heads")
            or text_cfg.get("linear_num_key_heads")
            or self.rec_num_heads
        )
        self.rec_head_dim = int(
            rec_dim.get("head_dim")
            or lin_cfg.get("head_dim")
            or text_cfg.get("linear_key_head_dim")
            or 0
        )
        self.rec_value_head_dim = int(
            rec_dim.get("value_head_dim")
            or lin_cfg.get("value_head_dim")
            or text_cfg.get("linear_value_head_dim")
            or self.rec_head_dim
        )
        if (
            self.rec_num_key_heads > 0
            and self.rec_num_heads > 0
            and self.rec_head_dim > 0
            and self.rec_value_head_dim > 0
        ):
            self.gdn_qkv_splits: tuple[int, int, int] | None = (
                self.rec_num_key_heads * self.rec_head_dim,
                self.rec_num_key_heads * self.rec_head_dim,
                self.rec_num_heads * self.rec_value_head_dim,
            )
        else:
            self.gdn_qkv_splits = None

        self.weight_block_size = _resolve_configured_block_size(spec, cfg)

    def _matching_rep_pats(self, low: str) -> list[str]:
        hits: list[str] = []
        for p in self.rep_pats:
            if p == "mlp.gate":
                if _MLP_GATE_ROUTER_RE.search(low):
                    hits.append(p)
            elif p in low:
                hits.append(p)
        return hits

    def _matches_rep(self, low: str) -> bool:
        rep_hits = self._matching_rep_pats(low)
        if not rep_hits:
            return False
        # P0-10: Allow explicit `column_parallel` rule (e.g. `q_conv1d`, `a_log`, `dt_bias`)
        # to override generic `conv1d`/`a_log`/`dt_bias` replicated entries without ever
        # overriding protective prefixes like `indexer.`, `norm`, `.mlp.gate.`, or `q_a_proj`.
        col_hits = [p for p in self.col_pats if p in low]
        if col_hits and all(
            r in _GENERIC_COL_OVERRIDABLE_REP and any(r in c for c in col_hits)
            for r in rep_hits
        ):
            return False
        return True

    def _is_kv_proj(self, low: str) -> bool:
        return bool(_KV_PROJ_RE.search(low))

    def _is_q_proj(self, low: str) -> bool:
        return bool(_Q_PROJ_RE.search(low))

    def _is_fused_qkv(self, low: str) -> bool:
        return bool(_FUSED_QKV_RE.search(low))

    def _is_gdn_fused_conv1d(self, low: str, shape: list[int]) -> bool:
        """True for asymmetric GDN `linear_attn.conv1d.{weight,bias}` matching `[Q|K|V]` dim0."""
        if self.gdn_qkv_splits is None or not shape:
            return False
        if "linear_attn" not in low or "conv1d" not in low:
            return False
        if any(p in low for p in ("q_conv1d", "k_conv1d", "v_conv1d")):
            return False
        if len(shape) == 3 and shape[1] != 1:
            return False
        if len(shape) not in (1, 2, 3):
            return False
        return sum(self.gdn_qkv_splits) == shape[0]

    def _check_recurrent_head_div(self, name: str, low: str, world_size: int) -> None:
        if any(p in low for p in _RECURRENT_KEY_HEAD_PATS):
            kh = self.rec_num_key_heads or self.rec_num_heads
            if kh > 0 and kh % world_size != 0:
                raise ValueError(
                    f"{name}: recurrent key head count {kh} is not divisible by world_size={world_size}"
                )
        elif any(p in low for p in _RECURRENT_HEAD_PATS):
            if self.rec_num_heads > 0 and self.rec_num_heads % world_size != 0:
                raise ValueError(
                    f"{name}: recurrent head count {self.rec_num_heads} is not divisible by world_size={world_size}"
                )

    def _classify_kv_proj(self, name: str, low: str, dim0: int, world_size: int) -> tuple[str, int]:
        """P1-5: Strict head-split guard for `k_proj`/`v_proj` (never split mid-head!)."""
        kv_h = (
            self.rec_num_key_heads
            if ("linear_attn" in low and self.rec_num_key_heads > 0)
            else self.num_kv_heads
        )
        if kv_h > 0:
            if world_size <= kv_h:
                if kv_h % world_size != 0:
                    raise ValueError(
                        f"{name}: num_kv_heads={kv_h} not divisible by world_size={world_size} "
                        "(would split KV head mid-head)"
                    )
                if dim0 % world_size != 0:
                    raise ValueError(
                        f"{name}: axis-0 size {dim0} not divisible by world_size={world_size}"
                    )
                return ("shard", 0)
            # world_size > kv_h: replicate whole KV heads across contiguous rank groups
            if world_size % kv_h != 0:
                raise ValueError(
                    f"{name}: world_size={world_size} not divisible by num_kv_heads={kv_h} "
                    "(cannot assign whole KV heads evenly across ranks)"
                )
            expected_rows = (
                kv_h * self.head_dim
                if ("linear_attn" not in low and self.head_dim > 0)
                else 0
            )
            if expected_rows > 0 and dim0 != expected_rows:
                raise ValueError(
                    f"{name}: expected axis-0={expected_rows} (kv_heads={kv_h}*head_dim={self.head_dim}), got {dim0}"
                )
            if dim0 < kv_h or dim0 % kv_h != 0:
                raise ValueError(
                    f"{name}: axis-0 size {dim0} not divisible by num_kv_heads={kv_h}"
                )
            return ("kv_rep_shard", 0)
        if dim0 > 1 and dim0 % world_size == 0:
            return ("shard", 0)
        return ("rep", -1)

    def _validate_fused3(self, name: str, dim0: int, world_size: int) -> tuple[int, int, int]:
        """P1-6: Validate grouped `[q_r | k_r | v_r]` sub-block splits for `in_proj_qkv`."""
        if self.gdn_qkv_splits is None:
            raise ValueError(
                f"{name}: fused3 GDN `in_proj_qkv` requires recurrent head geometry "
                "(num_key_heads, num_heads, head_dim, value_head_dim) in spec or config.json "
                f"to shard at TP{world_size}"
            )
        q_sz, k_sz, v_sz = self.gdn_qkv_splits
        if q_sz + k_sz + v_sz != dim0:
            raise ValueError(
                f"{name}: in_proj_qkv axis-0={dim0} != Q({q_sz})+K({k_sz})+V({v_sz})={q_sz + k_sz + v_sz}"
            )
        if self.rec_num_key_heads % world_size != 0 or self.rec_num_heads % world_size != 0:
            raise ValueError(
                f"{name}: GDN heads (key={self.rec_num_key_heads}, val={self.rec_num_heads}) "
                f"not divisible by world_size={world_size}"
            )
        for tag, sz in (("Q", q_sz), ("K", k_sz), ("V", v_sz)):
            if sz % world_size != 0:
                raise ValueError(
                    f"{name}: fused3 sub-block {tag}={sz} not divisible by world_size={world_size}"
                )
        return self.gdn_qkv_splits

    def classify(self, name: str, shape: list[int], world_size: int, ep: bool = False) -> tuple[str, int]:
        """Return (mode, axis_or_eid).

        mode in {'host_ram', 'rep', 'shard', 'fused2', 'fused3', 'kv_rep_shard', 'ep_expert', 'ep_mod0'}.
        """
        low = name.lower()
        if any(p in low for p in self.host_pats):
            return ("host_ram", -1)
        if world_size == 1:
            return ("rep", -1)

        # Expert-parallel mode (`--ep`): route per-expert 2D weights by `eid % world_size`
        # and 3D fused routed expert weights `[E, ...]` along axis 0 (`e % world_size`).
        if ep and "shared_expert" not in low:
            eid = extract_expert_id(name)
            if eid >= 0:
                return ("ep_expert", eid)
            if len(shape) == 3 and not self._matches_rep(low) and "conv1d" not in low:
                is_expert_3d = (
                    "expert" in low
                    or _matches_fused_half(low)
                    or any(p in low for p in self.col_pats)
                    or any(p in low for p in self.row_pats)
                )
                if is_expert_3d and shape[0] >= world_size and shape[0] % world_size == 0:
                    return ("ep_mod0", 0)

        if len(shape) == 0:
            return ("rep", -1)
        # Grouped `[Q_r | K_r | V_r]` axis-0 sharding for asymmetric GDN `linear_attn.conv1d`
        # matching `linear_attn.in_proj_qkv` at TP2/TP4/TP8 (even when generic `"conv1d"` is
        # listed in `replicated` rules; TP1 already returned `("rep", -1)` above).
        if self._is_gdn_fused_conv1d(low, shape):
            self._validate_fused3(name, shape[0], world_size)
            return ("fused3", 0)
        if self._matches_rep(low):
            return ("rep", -1)

        # P0-10: 1D column-parallel tensors (e.g. KDA `A_log [nh]`, `dt_bias [nh*hd]`, col bias).
        if len(shape) == 1:
            if _matches_fused_half(low):
                half = shape[0] // 2
                if shape[0] % 2 != 0 or half % world_size != 0:
                    raise ValueError(f"{name}: fused gate/up 1D axis {shape[0]} not splittable for TP{world_size}")
                return ("fused2", 0)
            if self._is_fused_qkv(low):
                self._validate_fused3(name, shape[0], world_size)
                return ("fused3", 0)
            if any(p in low for p in self.col_pats):
                if self._is_kv_proj(low):
                    return self._classify_kv_proj(name, low, shape[0], world_size)
                self._check_recurrent_head_div(name, low, world_size)
                if shape[0] > 1 and shape[0] % world_size == 0:
                    return ("shard", 0)
                if any(p in low for p in _RECURRENT_HEAD_PATS):
                    raise ValueError(
                        f"{name}: 1D recurrent tensor axis-0={shape[0]} not divisible by world_size={world_size}"
                    )
            return ("rep", -1)

        # 3D tensors: distinguish depthwise Conv1d `[C_out, 1, K]` (axis-0 head shard, P0-10)
        # from fused MoE expert weights `[E, D_out, D_in]` (axis-1 col / axis-2 row shard).
        if len(shape) == 3:
            is_conv1d = ("conv1d" in low) or (shape[1] == 1 and "expert" not in low)
            if is_conv1d and any(p in low for p in self.col_pats):
                if (
                    self.rec_kind == "GDN"
                    and "q_conv1d" not in low
                    and "k_conv1d" not in low
                    and "v_conv1d" not in low
                    and self.gdn_qkv_splits is not None
                    and sum(self.gdn_qkv_splits) == shape[0]
                ):
                    self._validate_fused3(name, shape[0], world_size)
                    return ("fused3", 0)
                self._check_recurrent_head_div(name, low, world_size)
                if shape[0] > 1 and shape[0] % world_size == 0:
                    return ("shard", 0)
                raise ValueError(
                    f"{name}: 3D conv1d axis-0={shape[0]} not divisible by world_size={world_size}"
                )

            # P0-9: Classify fused gate/up BEFORE generic column check!
            if _matches_fused_half(low):
                half = shape[1] // 2
                if shape[1] % 2 != 0 or half % world_size != 0:
                    raise ValueError(
                        f"{name}: 3D fused gate/up axis-1={shape[1]} not splittable for TP{world_size}"
                    )
                return ("fused2", 1)
            if any(p in low for p in self.col_pats):
                if shape[1] > 1 and shape[1] % world_size == 0:
                    return ("shard", 1)
                return ("rep", -1)
            if any(p in low for p in self.row_pats):
                if shape[2] > 1 and shape[2] % world_size == 0:
                    return ("shard", 2)
                return ("rep", -1)
            return ("rep", -1)

        # Standard 2D weight tensors `[D_out, D_in]`
        if len(shape) == 2:
            # P0-9: Fused `[gate(I); up(I)]` BEFORE generic column check (e.g. `up_proj` substring!).
            if _matches_fused_half(low):
                half = shape[0] // 2
                if shape[0] % 2 != 0 or half % world_size != 0:
                    raise ValueError(
                        f"{name}: fused gate/up axis-0={shape[0]} not splittable for TP{world_size}"
                    )
                return ("fused2", 0)
            # P1-6: Grouped `[Q | K | V]` for GDN `linear_attn.in_proj_qkv`.
            if self._is_fused_qkv(low):
                self._validate_fused3(name, shape[0], world_size)
                return ("fused3", 0)
            # P1-5: Strict KV-head split / replication guard for `k_proj`/`v_proj`.
            if self._is_kv_proj(low) and any(p in low for p in self.col_pats):
                return self._classify_kv_proj(name, low, shape[0], world_size)
            if self._is_q_proj(low) and any(p in low for p in self.col_pats):
                qh = (
                    self.rec_num_key_heads
                    if ("linear_attn" in low and self.rec_num_key_heads > 0)
                    else self.num_attn_heads
                )
                if qh > 0 and qh % world_size != 0:
                    raise ValueError(
                        f"{name}: num_heads={qh} not divisible by world_size={world_size} "
                        "(would split Q head mid-head)"
                    )
            if any(p in low for p in self.col_pats):
                self._check_recurrent_head_div(name, low, world_size)
                if shape[0] > 1 and shape[0] % world_size == 0:
                    return ("shard", 0)
            if any(p in low for p in self.row_pats) and shape[1] > 1 and shape[1] % world_size == 0:
                return ("shard", 1)
        return ("rep", -1)


def is_fp8_scale_tensor(name: str) -> bool:
    low = name.lower()
    return any(low.endswith(sfx) for sfx in FP8_SCALE_SUFFIXES)


def fp8_scale_parent_candidates(name: str) -> list[str]:
    low = name.lower()
    if low.endswith(".weight_scale_inv"):
        return [name[: -len("_scale_inv")], name[: -len(".weight_scale_inv")]]
    if low.endswith(".weight_scale"):
        return [name[: -len("_scale")], name[: -len(".weight_scale")]]
    if low.endswith(".scale_inv"):
        stem = name[: -len(".scale_inv")]
        return [stem + ".weight", stem]
    if low.endswith("_scale_inv"):
        return [name[: -len("_scale_inv")]]
    return []


def build_sharding_plan(
    tensors: list[dict[str, Any]],
    policy: ShardingPolicy,
    world_size: int,
    ep: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Classify all tensors, pairing FP8 block-scales (`*.weight_scale_inv`) with strict block alignment."""
    parent_info: dict[str, tuple[str, int, list[int], list[int] | None]] = {}
    classified: dict[str, tuple[str, int, list[int] | None]] = {}

    # Pass 1: classify all primary (non-scale) weight tensors.
    for t in tensors:
        if is_fp8_scale_tensor(t["name"]):
            continue
        mode, axis = policy.classify(t["name"], t["shape"], world_size, ep=ep)
        splits: list[int] | None = None
        if mode == "fused2":
            half = t["shape"][axis] // 2
            splits = [half, half]
        elif mode == "fused3":
            _require(policy.gdn_qkv_splits is not None, 'policy.gdn_qkv_splits is not None')
            splits = list(policy.gdn_qkv_splits)
        classified[t["name"]] = (mode, axis, splits)
        parent_info[t["name"]] = (mode, axis, t["shape"], splits)

    # Pass 2: classify FP8 scale tensors aligned with their parent weight's sharding axis (P0-9, P1-4, P1-6).
    for t in tensors:
        name = t["name"]
        if not is_fp8_scale_tensor(name):
            continue
        shape = t["shape"]
        parent = None
        for cand in fp8_scale_parent_candidates(name):
            if cand in parent_info:
                parent = parent_info[cand]
                break

        if parent is not None:
            p_mode, p_axis, p_shape, p_splits = parent
            if p_mode == "host_ram":
                classified[name] = ("host_ram", -1, None)
            elif p_mode == "ep_expert":
                classified[name] = ("ep_expert", p_axis, None)
            elif p_mode == "ep_mod0":
                if len(shape) >= 1 and shape[0] == p_shape[0]:
                    classified[name] = ("ep_mod0", 0, None)
                elif len(shape) == 0 or (len(shape) >= 1 and shape[0] == 1):
                    classified[name] = ("rep", -1, None)
                else:
                    raise ValueError(
                        f"{name}: EP scale axis-0={shape[0]} does not match parent experts={p_shape[0]}"
                    )
            elif p_mode == "rep":
                classified[name] = ("rep", -1, None)
            elif len(shape) == 0 or p_axis < 0 or p_axis >= len(shape) or shape[p_axis] == 1:
                # Per-tensor scalar scale or broadcast scale axis (size 1) replicates cleanly.
                classified[name] = ("rep", -1, None)
            elif p_mode == "fused2":
                blk = resolve_scale_block_size(p_shape[p_axis], shape[p_axis], policy.weight_block_size)
                p_half = p_shape[p_axis] // 2
                w_per = p_half // world_size
                if (
                    p_shape[p_axis] == shape[p_axis] * blk
                    and p_half % blk == 0
                    and w_per % blk == 0
                    and shape[p_axis] % 2 == 0
                    and (shape[p_axis] // 2) % world_size == 0
                ):
                    s_half = shape[p_axis] // 2
                    classified[name] = ("fused2", p_axis, [s_half, s_half])
                else:
                    raise ValueError(
                        f"{name}: fused2 weight half-shard {w_per} rows is not a multiple of block {blk} "
                        f"(parent_axis={p_shape[p_axis]}, scale_axis={shape[p_axis]}) at TP{world_size}"
                    )
            elif p_mode == "fused3":
                _require(p_splits is not None, 'p_splits is not None')
                blk = resolve_scale_block_size(p_shape[p_axis], shape[p_axis], policy.weight_block_size)
                s_splits: list[int] = []
                for s in p_splits:
                    w_per = s // world_size
                    if s % blk != 0 or w_per % blk != 0:
                        raise ValueError(
                            f"{name}: fused3 sub-block shard {w_per} (sub={s}) is not a multiple of "
                            f"block {blk} at TP{world_size}"
                        )
                    s_splits.append(s // blk)
                if sum(s_splits) != shape[p_axis]:
                    raise ValueError(
                        f"{name}: fused3 scale axis={shape[p_axis]} != sum(sub_blocks/{blk})={sum(s_splits)}"
                    )
                classified[name] = ("fused3", p_axis, s_splits)
            elif p_mode == "kv_rep_shard":
                kv_h = (
                    policy.rec_num_key_heads
                    if ("linear_attn" in name.lower() and policy.rec_num_key_heads > 0)
                    else policy.num_kv_heads
                )
                blk = resolve_scale_block_size(p_shape[p_axis], shape[p_axis], policy.weight_block_size)
                w_per = p_shape[p_axis] // kv_h
                if (
                    kv_h > 0
                    and p_shape[p_axis] == shape[p_axis] * blk
                    and w_per % blk == 0
                    and shape[p_axis] % kv_h == 0
                ):
                    classified[name] = ("kv_rep_shard", p_axis, None)
                else:
                    raise ValueError(
                        f"{name}: kv_rep_shard weight slice {w_per} is not a multiple of block {blk} "
                        f"(scale_axis={shape[p_axis]}, kv_heads={kv_h})"
                    )
            elif p_mode == "shard":
                blk = resolve_scale_block_size(p_shape[p_axis], shape[p_axis], policy.weight_block_size)
                w_per = p_shape[p_axis] // world_size
                if (
                    p_shape[p_axis] == shape[p_axis] * blk
                    and w_per % blk == 0
                    and shape[p_axis] % world_size == 0
                ):
                    classified[name] = ("shard", p_axis, None)
                else:
                    raise ValueError(
                        f"{name}: weight shard {w_per} rows is not a multiple of block {blk} "
                        f"(parent_axis={p_shape[p_axis]}, scale_axis={shape[p_axis]}) at TP{world_size}"
                    )
            else:
                classified[name] = ("rep", -1, None)
        else:
            mode, axis = policy.classify(name, shape, world_size, ep=ep)
            splits = None
            if mode == "fused2":
                s_half = shape[axis] // 2
                splits = [s_half, s_half]
            elif mode == "shard" and (axis < 0 or axis >= len(shape) or shape[axis] <= 1):
                mode, axis = ("rep", -1)
            elif mode == "kv_rep_shard" and (
                axis < 0
                or axis >= len(shape)
                or policy.num_kv_heads <= 0
                or shape[axis] < policy.num_kv_heads
                or shape[axis] % policy.num_kv_heads != 0
            ):
                mode, axis = ("rep", -1)
            classified[name] = (mode, axis, splits)

    hbm_plan: list[dict[str, Any]] = []
    host_tensors: list[dict[str, Any]] = []
    for t in tensors:
        mode, axis, splits = classified[t["name"]]
        if mode == "host_ram":
            host_tensors.append(t)
        else:
            item = dict(t)
            item["mode"] = mode
            item["axis"] = axis
            if splits is not None:
                item["fused_splits"] = splits
            if mode == "kv_rep_shard":
                kv_h = (
                    policy.rec_num_key_heads
                    if ("linear_attn" in t["name"].lower() and policy.rec_num_key_heads > 0)
                    else policy.num_kv_heads
                )
                item["kv_heads"] = kv_h
            hbm_plan.append(item)
    return hbm_plan, host_tensors


def extract_expert_id(name: str) -> int:
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part in ("experts", "expert") and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return -1


def extract_layer_id(name: str) -> int:
    parts = name.split(".")
    for i, part in enumerate(parts):
        if part in ("layers", "blocks") and i + 1 < len(parts) and parts[i + 1].isdigit():
            return int(parts[i + 1])
    return -1


def extract_diffusion_meta(spec: dict[str, Any] | None, cfg: dict[str, Any]) -> dict[str, Any]:
    dec = (spec or {}).get("decode_loop", {})
    if dec.get("kind") == "BlockDiffusion":
        bd = dec.get("block_diffusion", {})
        return {
            "enabled": True,
            "block_size": int(bd.get("block_size", 32)),
            "mask_token_id": int(bd.get("mask_token_id", 0)),
            "max_denoise_steps_per_block": int(bd.get("max_denoise_steps_per_block", 16)),
            "confidence_threshold": float(bd.get("confidence_threshold", 0.90)),
            "remask_threshold": float(bd.get("remask_threshold", 0.0)),
            "min_unmask_per_step": int(bd.get("min_unmask_per_step", 1)),
            "schedule": str(bd.get("schedule", "confidence_threshold")),
            "unmask_kernel": str(bd.get("unmask_kernel", "diffusion_unmask_step")),
            "commit_kv_on_block_converge": bool(bd.get("commit_kv_on_block_converge", True)),
        }
    if "mask_token_id" in cfg and "diffusion_block_size" in cfg:
        return {
            "enabled": True,
            "block_size": int(cfg["diffusion_block_size"]),
            "mask_token_id": int(cfg["mask_token_id"]),
            "max_denoise_steps_per_block": int(cfg.get("max_denoise_steps_per_block", 16)),
            "confidence_threshold": float(cfg.get("confidence_threshold", 0.90)),
            "remask_threshold": float(cfg.get("remask_threshold", 0.0)),
            "min_unmask_per_step": 1,
            "schedule": "confidence_threshold",
            "unmask_kernel": "diffusion_unmask_step",
            "commit_kv_on_block_converge": True,
        }
    return {"enabled": False}


def stream_copy_span(src_f: _SeekableReader, dst_f: _ByteWriter, src_offset: int, nbytes: int) -> None:
    src_f.seek(src_offset)
    rem = nbytes
    while rem > 0:
        chunk = src_f.read(min(STREAM_CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF while reading {nbytes} bytes from offset {src_offset}")
        dst_f.write(chunk)
        rem -= len(chunk)


def stream_slice_axis(
    src_f: _SeekableReader,
    dst_f: _ByteWriter,
    src_offset: int,
    shape: list[int],
    dtype: str,
    axis: int,
    rank: int,
    world_size: int,
) -> None:
    """Streams a contiguous shard slice along any axis `0 <= axis < len(shape)`."""
    elem_bytes = dtype_bytes(dtype)
    outer_blocks = math.prod(shape[:axis]) if axis > 0 else 1
    axis_len = shape[axis]
    inner_bytes = (math.prod(shape[axis + 1 :]) if axis + 1 < len(shape) else 1) * elem_bytes
    full_block_bytes = axis_len * inner_bytes
    shard_len = axis_len // world_size
    shard_bytes = shard_len * inner_bytes
    shard_off = rank * shard_bytes

    if outer_blocks == 1:
        stream_copy_span(src_f, dst_f, src_offset + shard_off, shard_bytes)
        return

    blocks_per_chunk = max(1, STREAM_CHUNK_BYTES // max(1, full_block_bytes))
    src_f.seek(src_offset)

    done_blocks = 0
    while done_blocks < outer_blocks:
        batch_blocks = min(blocks_per_chunk, outer_blocks - done_blocks)
        raw = src_f.read(batch_blocks * full_block_bytes)
        if len(raw) != batch_blocks * full_block_bytes:
            raise EOFError(f"Unexpected EOF during axis-{axis} streaming slice")
        mv = memoryview(raw)
        out_buf = bytearray(batch_blocks * shard_bytes)
        out_mv = memoryview(out_buf)
        for b in range(batch_blocks):
            s0 = b * full_block_bytes + shard_off
            d0 = b * shard_bytes
            out_mv[d0 : d0 + shard_bytes] = mv[s0 : s0 + shard_bytes]
        dst_f.write(out_buf)
        done_blocks += batch_blocks


def stream_slice_fused_splits(
    src_f: _SeekableReader,
    dst_f: _ByteWriter,
    src_offset: int,
    shape: list[int],
    dtype: str,
    axis: int,
    splits: list[int],
    rank: int,
    world_size: int,
) -> None:
    """Streams grouped per-subblock contiguous slices `[s0_r | s1_r | ...]` (P0-9 `fused2`, P1-6 `fused3`).

    Preserves non-interleaved per-rank sub-blocks (e.g. `[gate_r | up_r]`, eliminating `DmaTranspose`).
    """
    elem_bytes = dtype_bytes(dtype)
    if sum(splits) != shape[axis]:
        raise ValueError(f"fused splits {splits} do not sum to axis {shape[axis]}")
    for s in splits:
        if s % world_size != 0:
            raise ValueError(f"fused split {s} not divisible by TP{world_size}")

    outer = math.prod(shape[:axis]) if axis > 0 else 1
    inner = (math.prod(shape[axis + 1 :]) if axis + 1 < len(shape) else 1) * elem_bytes
    full = shape[axis] * inner
    for o in range(outer):
        base = src_offset + o * full
        cursor = 0
        for s in splits:
            per = s // world_size
            stream_copy_span(src_f, dst_f, base + (cursor + rank * per) * inner, per * inner)
            cursor += s


def stream_slice_fused_halves(
    src_f: _SeekableReader,
    dst_f: _ByteWriter,
    src_offset: int,
    shape: list[int],
    dtype: str,
    axis: int,
    rank: int,
    world_size: int,
) -> None:
    """P0-9: Slice `[gate(I); up(I)]` into contiguous `[gate_r | up_r]` per rank."""
    if shape[axis] % 2 != 0:
        raise ValueError(f"fused gate/up axis {shape[axis]} is odd")
    half = shape[axis] // 2
    stream_slice_fused_splits(src_f, dst_f, src_offset, shape, dtype, axis, [half, half], rank, world_size)


def stream_slice_ep_mod0(
    src_f: _SeekableReader,
    dst_f: _ByteWriter,
    src_offset: int,
    shape: list[int],
    dtype: str,
    rank: int,
    world_size: int,
) -> None:
    """Streams expert-parallel strided slices `e % world_size == rank` along axis 0."""
    elem_bytes = dtype_bytes(dtype)
    num_experts = shape[0]
    expert_bytes = math.prod(shape[1:]) * elem_bytes
    for e in range(rank, num_experts, world_size):
        stream_copy_span(src_f, dst_f, src_offset + e * expert_bytes, expert_bytes)


def stream_slice_last_axis(
    src_f: _SeekableReader, dst_f: _ByteWriter, src_offset: int, shape: list[int], dtype: str, rank: int, world_size: int
) -> None:
    stream_slice_axis(src_f, dst_f, src_offset, shape, dtype, len(shape) - 1, rank, world_size)


class _BufWriter:
    """In-memory sink matching `.write(...)` for reusing streaming shard slicers."""

    __slots__ = ("buf", "_pos")

    def __init__(self, total_bytes: int) -> None:
        self.buf = bytearray(total_bytes)
        self._pos = 0

    def write(self, data: bytes | bytearray | memoryview) -> int:
        n = len(data)
        if n == 0:
            return 0
        self.buf[self._pos : self._pos + n] = data
        self._pos += n
        return n


def _raw_np_dtype(np: Any, dt: str) -> Any:
    """Bit-preserving little-endian numpy dtype matching `dt` width."""
    eb = dtype_bytes(dt)
    if eb == 1:
        return np.uint8
    if eb == 2:
        return np.dtype("<u2")
    if eb == 4:
        return np.dtype("<f4") if dt == "F32" else np.dtype("<u4")
    if eb == 8:
        return np.dtype("<f8") if dt == "F64" else np.dtype("<u8")
    raise ValueError(f"Unsupported element width {eb} for dtype {dt}")


def _local_raw_shape_and_bytes(
    item: dict[str, Any], rank: int, world_size: int
) -> tuple[list[int], int, str, int, int, list[int] | None] | None:
    """Compute pre-transform local `(shape, nbytes, toc_mode, toc_axis, shard_index, local_splits)`."""
    mode = item["mode"]
    axis = item["axis"]
    global_shape = list(item["shape"])
    shape = list(global_shape)
    nbytes = int(item["src_nbytes"])
    toc_mode = mode
    toc_axis = axis
    shard_index = 0
    local_splits: list[int] | None = None

    if mode == "ep_expert":
        if axis % world_size != rank:
            return None
        toc_mode = "ep"
        toc_axis = 0
        shard_index = rank
    elif mode == "ep_mod0":
        local_e = len(range(rank, shape[0], world_size))
        if local_e == 0:
            return None
        nbytes = (nbytes // shape[0]) * local_e
        shape[0] = local_e
        toc_mode = "ep"
        toc_axis = 0
        shard_index = rank
    elif mode == "kv_rep_shard":
        kv_heads = int(item["kv_heads"])
        shape[axis] = shape[axis] // kv_heads
        nbytes = nbytes // kv_heads
        toc_mode = "kv_rep_shard"
        toc_axis = axis
        shard_index = rank // (world_size // kv_heads)
    elif mode in ("shard", "fused2", "fused3"):
        shape[axis] = shape[axis] // world_size
        nbytes = nbytes // world_size
        toc_mode = mode
        toc_axis = axis
        shard_index = rank
        if "fused_splits" in item:
            local_splits = [s // world_size for s in item["fused_splits"]]
    return shape, nbytes, toc_mode, toc_axis, shard_index, local_splits


def _read_local_slice_bytes(
    open_files: dict[Path, Any],
    item: dict[str, Any],
    raw_nbytes: int,
    rank: int,
    world_size: int,
) -> bytearray:
    src_path: Path = item["file"]
    if src_path not in open_files:
        open_files[src_path] = src_path.open("rb")
    src_f = open_files[src_path]
    sink = _BufWriter(raw_nbytes)
    mode = item["mode"]
    axis = item["axis"]
    if mode in ("rep", "ep_expert"):
        stream_copy_span(src_f, sink, item["src_offset"], raw_nbytes)
    elif mode == "ep_mod0":
        stream_slice_ep_mod0(
            src_f, sink, item["src_offset"], item["shape"], item["dtype"], rank, world_size
        )
    elif mode == "kv_rep_shard":
        kv_heads = int(item["kv_heads"])
        kv_idx = rank // (world_size // kv_heads)
        stream_slice_axis(
            src_f, sink, item["src_offset"], item["shape"], item["dtype"], axis, kv_idx, kv_heads
        )
    elif mode == "shard":
        stream_slice_axis(
            src_f, sink, item["src_offset"], item["shape"], item["dtype"], axis, rank, world_size
        )
    elif mode == "fused2":
        stream_slice_fused_halves(
            src_f, sink, item["src_offset"], item["shape"], item["dtype"], axis, rank, world_size
        )
    elif mode == "fused3":
        stream_slice_fused_splits(
            src_f, sink, item["src_offset"], item["shape"], item["dtype"], axis,
            item["fused_splits"], rank, world_size,
        )
    else:
        raise ValueError(
            f"Unsupported shard mode {mode} axis {axis} for tensor {item['name']} shape={item['shape']}"
        )
    if sink._pos != raw_nbytes:
        raise IOError(f"Short read slicing {item['name']}: got {sink._pos}, expected {raw_nbytes}")
    return sink.buf


def apply_pack_transforms(
    hbm_plan: list[dict[str, Any]],
    world_size: int,
    configured_blk: int,
    ocp_to_g2_fp8: bool = False,
    pretranspose_moe_n_fast: bool = False,
    quant_dense_fp8: bool = False,
    quant_lm_head: bool = False,
    upcast_gdn_params: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Annotate and reorder `hbm_plan` for optional fast-pack upgrades (no-op when all flags False)."""
    if not (ocp_to_g2_fp8 or pretranspose_moe_n_fast or quant_dense_fp8 or upcast_gdn_params):
        return hbm_plan, {}

    _require_numpy()  # Fail fast with clear message before touching output files.
    plan = [dict(it) for it in hbm_plan]
    existing_scales = {it["name"] for it in plan if is_fp8_scale_tensor(it["name"])}
    meta: dict[str, Any] = {}

    # 1. `--quant-dense-fp8`: quantize eligible 2D BF16 dense projections into block-[128,128] FP8_143.
    quantized_names: list[str] = []
    skipped_misaligned: list[str] = []
    bf16_bytes_before = 0
    fp8_plus_scale_after = 0
    if quant_dense_fp8:
        new_scales: list[dict[str, Any]] = []
        for it in plan:
            if not is_dense_fp8_eligible(
                it["name"], it["dtype"], it["shape"], existing_scales, quant_lm_head=quant_lm_head
            ):
                continue
            if not _can_shard_with_block128(it, world_size, DENSE_FP8_BLOCK):
                skipped_misaligned.append(it["name"])
                continue
            rows, cols = int(it["shape"][0]), int(it["shape"][1])
            nr = (rows + DENSE_FP8_BLOCK - 1) // DENSE_FP8_BLOCK
            nc = (cols + DENSE_FP8_BLOCK - 1) // DENSE_FP8_BLOCK
            sc_name = synthetic_scale_name_for(it["name"])
            it["quant_to_fp8_143"] = True
            it["quant_scale_name"] = sc_name
            it["out_dtype"] = "F8_E4M3"

            sc_item: dict[str, Any] = {
                "name": sc_name,
                "file": it["file"],
                "src_offset": 0,
                "src_nbytes": nr * nc * 4,
                "dtype": "F32",
                "shape": [nr, nc],
                "mode": it["mode"],
                "axis": it["axis"],
                "synthetic_scale_for": it["name"],
            }
            if "fused_splits" in it:
                sc_item["fused_splits"] = [s // DENSE_FP8_BLOCK for s in it["fused_splits"]]
            if "kv_heads" in it:
                sc_item["kv_heads"] = it["kv_heads"]
            new_scales.append(sc_item)
            existing_scales.add(sc_name)
            quantized_names.append(it["name"])
            bf16_bytes_before += rows * cols * 2
            fp8_plus_scale_after += rows * cols + nr * nc * 4

        plan.extend(new_scales)
        # Group all FP8 scale tensors strictly after weight tensors so synthetic `*_scale_inv`
        # entries NEVER physically split contiguous paired weight runs (e.g. `in_proj_qkv` +
        # `in_proj_z`, `shared_expert.gate_proj` + `up_proj`, `experts.{e}.gate_proj` + `up_proj`).
        plan.sort(key=lambda x: (1 if is_fp8_scale_tensor(x["name"]) else 0, _natural_key(x["name"])))
        meta["quant_dense_fp8_plan"] = {
            "quant_lm_head": bool(quant_lm_head),
            "quantized_tensors": sorted(quantized_names, key=_natural_key),
            "skipped_misaligned_tensors": sorted(skipped_misaligned, key=_natural_key),
            "bf16_bytes_before": bf16_bytes_before,
            "fp8_plus_scale_bytes_after": fp8_plus_scale_after,
        }

    # 2. `--upcast-gdn-params` (and metadata note when `--pretranspose-moe-n-fast` is set).
    gdn_f32_already: list[str] = []
    gdn_non_f32: list[str] = []
    gdn_upcast_applied: list[str] = []
    for it in plan:
        if is_gdn_scalar_param_name(it["name"]):
            if it["dtype"] == "F32":
                gdn_f32_already.append(it["name"])
            elif it["dtype"] in ("BF16", "F16"):
                gdn_non_f32.append(it["name"])
                if upcast_gdn_params:
                    it["upcast_f32"] = True
                    it["out_dtype"] = "F32"
                    gdn_upcast_applied.append(it["name"])
    if pretranspose_moe_n_fast or upcast_gdn_params:
        meta["gdn_params_f32_note"] = {
            "f32_already_count": len(gdn_f32_already),
            "non_f32_candidate_count": len(gdn_non_f32),
            "non_f32_candidates": gdn_non_f32,
            "upcast_applied": bool(upcast_gdn_params),
            "upcast_tensors": gdn_upcast_applied,
            "recommendation": (
                "upcast applied to F32"
                if upcast_gdn_params
                else ("pass --upcast-gdn-params to pre-upcast BF16/F16 A_log/dt_bias to F32" if gdn_non_f32 else "all A_log/dt_bias tensors already F32")
            ),
        }

    # 3. `--ocp-to-g2-fp8`: pair existing F8_E4M3 2D/3D tensors with companion F32 scale tensors.
    by_name = {it["name"]: it for it in plan}
    existing_fp8_total = 0
    unscaled_fp8: list[str] = []
    if ocp_to_g2_fp8:
        parent_to_scale: dict[str, str] = {}
        for it in plan:
            if not is_fp8_scale_tensor(it["name"]) or it.get("synthetic_scale_for"):
                continue
            for cand in fp8_scale_parent_candidates(it["name"]):
                if cand in by_name:
                    p_it = by_name[cand]
                    if p_it["dtype"] == "F8_E4M3" and not p_it.get("quant_to_fp8_143"):
                        parent_to_scale[cand] = it["name"]
                    break
        for it in plan:
            if it["dtype"] == "F8_E4M3" and not it.get("quant_to_fp8_143"):
                existing_fp8_total += 1
                sname = parent_to_scale.get(it["name"])
                if sname is not None and len(it["shape"]) in (2, 3):
                    s_it = by_name[sname]
                    if s_it["dtype"] != "F32":
                        raise ValueError(
                            f"--ocp-to-g2-fp8 expects F32 companion scale for {it['name']}, "
                            f"got {sname} dtype={s_it['dtype']}"
                        )
                    if len(s_it["shape"]) == len(it["shape"]):
                        it["ocp_shift_scale_name"] = sname
                        it["ocp_configured_blk"] = configured_blk
                        s_it["ocp_shift_parent_name"] = it["name"]
                    else:
                        unscaled_fp8.append(it["name"])
                else:
                    unscaled_fp8.append(it["name"])
        meta["ocp_unscaled_skipped"] = sorted(unscaled_fp8, key=_natural_key)
        if unscaled_fp8:
            sample = ", ".join(meta["ocp_unscaled_skipped"][:8])
            raise ValueError(
                f"--ocp-to-g2-fp8 refused {len(unscaled_fp8)} HBM F8_E4M3 tensor(s) without a matching "
                f"same-rank F32 block scale (finite OCP exp==15 bytes [256..448] would become Inf on "
                f"Gaudi 2 FP8_143): {sample}"
            )
    else:
        for it in plan:
            if it["dtype"] == "F8_E4M3" and not it.get("quant_to_fp8_143"):
                existing_fp8_total += 1
    meta["existing_unquantized_fp8_count"] = existing_fp8_total

    # 4. `--pretranspose-moe-n-fast`: transpose routed MoE weights + scales (`[N,K]->[K,N]`),
    #    transpose `*.conv1d.weight` (`[D,1,k]`/`[D,k]->[k,D]`), and group scales AFTER weights.
    if pretranspose_moe_n_fast:
        moe_w_cnt = 0
        moe_s_cnt = 0
        conv_cnt = 0
        moe_parent_names: set[str] = set()
        for it in plan:
            if is_routed_moe_weight_name(it["name"], len(it["shape"])):
                it["transpose_mode"] = "moe_n_fastest"
                moe_parent_names.add(it["name"])
                moe_w_cnt += 1
            elif is_conv1d_weight_name(it["name"], it["shape"]):
                it["transpose_mode"] = "conv1d_channel_fastest"
                conv_cnt += 1
        for it in plan:
            if not is_fp8_scale_tensor(it["name"]):
                continue
            for cand in fp8_scale_parent_candidates(it["name"]):
                if cand in moe_parent_names and len(it["shape"]) in (2, 3):
                    it["transpose_mode"] = "moe_n_fastest"
                    moe_s_cnt += 1
                    break
        plan.sort(key=lambda x: (1 if is_fp8_scale_tensor(x["name"]) else 0, _natural_key(x["name"])))
        meta["pretranspose_plan"] = {
            "moe_weights_transposed": moe_w_cnt,
            "moe_scales_transposed": moe_s_cnt,
            "conv1d_weights_transposed": conv_cnt,
        }

    return plan, meta


def _transform_shape_and_axis(
    shape: list[int],
    global_shape: list[int],
    toc_axis: int,
    tmode: str | None,
) -> tuple[list[int], list[int], int]:
    if tmode == "moe_n_fastest":
        if len(shape) == 2:
            new_axis = (1 - toc_axis) if toc_axis in (0, 1) else toc_axis
            return [shape[1], shape[0]], [global_shape[1], global_shape[0]], new_axis
        if len(shape) == 3:
            new_axis = (3 - toc_axis) if toc_axis in (1, 2) else toc_axis
            return (
                [shape[0], shape[2], shape[1]],
                [global_shape[0], global_shape[2], global_shape[1]],
                new_axis,
            )
    elif tmode == "conv1d_channel_fastest":
        if len(shape) == 3 and shape[1] == 1:
            new_axis = 1 if toc_axis == 0 else (0 if toc_axis == 2 else toc_axis)
            return [shape[2], shape[0]], [global_shape[2], global_shape[0]], new_axis
        if len(shape) == 2:
            new_axis = (1 - toc_axis) if toc_axis in (0, 1) else toc_axis
            return [shape[1], shape[0]], [global_shape[1], global_shape[0]], new_axis
    elif tmode == "dsv41_fp4_to_e4m3":  # dsv41 hook: one E4M3 code per FP4 value doubles the last dim
        return shape[:-1] + [shape[-1] * 2], global_shape[:-1] + [global_shape[-1] * 2], toc_axis
    return shape, global_shape, toc_axis


def _apply_transpose_array(np: Any, arr: Any, tmode: str | None) -> Any:
    if tmode == "moe_n_fastest":
        if arr.ndim == 2:
            return np.ascontiguousarray(arr.T)
        if arr.ndim == 3:
            return np.ascontiguousarray(arr.transpose(0, 2, 1))
    elif tmode == "conv1d_channel_fastest":
        if arr.ndim == 3 and arr.shape[1] == 1:
            return np.ascontiguousarray(arr.reshape(arr.shape[0], arr.shape[2]).T)
        if arr.ndim == 2:
            return np.ascontiguousarray(arr.T)
    elif tmode == "dsv41_fp4_to_e4m3":  # dsv41 hook: lossless, byte-invertible FP4 -> E4M3 expand
        import dsv41_fp4  # dsv41
        return dsv41_fp4.fp4_bytes_to_e4m3(arr)
    return arr


def _engram_table_stem(name: str) -> tuple[str, int | None]:
    m = _SHARD_IDX_RE.match(name)
    if m:
        return m.group(1), int(m.group(2))
    return name, None


def pack_engram_host_table(
    out_dir: Path,
    host_tensors: list[dict[str, Any]],
    spec: dict[str, Any] | None,
) -> dict[str, Any]:
    engram_cfg = (spec or {}).get("dimensions", {}).get("engram_host_prefetch", {})
    if not host_tensors:
        return {"enabled": False, "host_table_file": "", "total_bytes": 0, "tables": []}

    # P0-11: Enforce natural integer ordering even if caller supplied unsorted list.
    ordered = sorted(host_tensors, key=lambda x: _natural_key(x["name"]))

    table_filename = str(engram_cfg.get("host_table_file", "engram_host_table.bin"))
    table_path = out_dir / table_filename
    tmp_path = out_dir / (table_filename + ".tmp")

    tables_meta: list[dict[str, Any]] = []
    cursor = 0
    stem_row_cursor: dict[str, int] = {}
    stem_last_shard_idx: dict[str, int] = {}
    num_2d_shards = 0
    total_2d_rows = 0
    first_2d_dtype = ""
    first_2d_rows = 0
    first_2d_row_bytes = 0

    open_files: dict[Path, Any] = {}
    replaced = False
    try:
        with tmp_path.open("wb") as dst_f:
            cw = CrcWriter(dst_f)
            for t in ordered:
                pad = align_up(cursor, ENGRAM_HOST_ALIGN) - cursor
                if pad:
                    dst_f.write(b"\x00" * pad)
                    cursor += pad

                src_path: Path = t["file"]
                if src_path not in open_files:
                    open_files[src_path] = src_path.open("rb")

                cw.reset()
                stream_copy_span(open_files[src_path], cw, t["src_offset"], t["src_nbytes"])
                if cw.nbytes != t["src_nbytes"]:
                    raise IOError(f"Short write on engram table {t['name']}")

                shape = t["shape"]
                stem, shard_idx = _engram_table_stem(t["name"])
                if shard_idx is not None:
                    prev_idx = stem_last_shard_idx.get(stem, -1)
                    if shard_idx <= prev_idx:
                        raise ValueError(
                            f"Non-monotone shard order for {t['name']}: shard_{shard_idx} after shard_{prev_idx}"
                        )
                    stem_last_shard_idx[stem] = shard_idx

                if len(shape) >= 2:
                    row_off = stem_row_cursor.get(stem, 0)
                    rows_here = int(shape[0])
                    stem_row_cursor[stem] = row_off + rows_here
                    num_2d_shards += 1
                    total_2d_rows += rows_here
                    if not first_2d_dtype:
                        first_2d_dtype = t["dtype"]
                        first_2d_rows = rows_here
                        first_2d_row_bytes = math.prod(shape[1:]) * dtype_bytes(t["dtype"])
                else:
                    row_off = -1  # 1D metadata buffer (e.g. weight_scale, layer_multipliers, offsets)

                tables_meta.append({
                    "name": t["name"],
                    "layer_id": extract_layer_id(t["name"]),
                    "offset": cursor,
                    "nbytes": t["src_nbytes"],
                    "global_row_offset": row_off,
                    "dtype": t["dtype"],
                    "shape": shape,
                    "crc32": f"0x{cw.crc:08x}",
                })
                cursor += t["src_nbytes"]

            final_pad = align_up(cursor, ENGRAM_HOST_ALIGN) - cursor
            if final_pad:
                dst_f.write(b"\x00" * final_pad)
                cursor += final_pad
            dst_f.flush()
            os.fsync(dst_f.fileno())

        # Assert monotone contiguous global_row_offset per table stem (P0-11).
        verify_cursor: dict[str, int] = {}
        for tm in tables_meta:
            if tm["global_row_offset"] < 0:
                continue
            stem, _ = _engram_table_stem(tm["name"])
            expected_off = verify_cursor.get(stem, 0)
            if tm["global_row_offset"] != expected_off:
                raise AssertionError(
                    f"Discontiguous engram global_row_offset for {tm['name']}: "
                    f"got {tm['global_row_offset']}, expected {expected_off}"
                )
            verify_cursor[stem] = expected_off + int(tm["shape"][0])

        os.replace(tmp_path, table_path)
        replaced = True
    finally:
        for f in open_files.values():
            f.close()
        if not replaced and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    storage_dtype = str(engram_cfg.get("storage_dtype") or first_2d_dtype or "BF16")
    packed_row_bytes = int(engram_cfg.get("packed_row_bytes") or first_2d_row_bytes or 0)
    weight_scale_f32 = float(engram_cfg.get("weight_scale_bf16_f32", 1.0))

    return {
        "enabled": True,
        "host_table_file": table_filename,
        "align_bytes": ENGRAM_HOST_ALIGN,
        "total_bytes": cursor,
        "max_ngram": int(engram_cfg.get("max_ngram", 4)),
        "num_heads": int(engram_cfg.get("num_heads", 8)),
        "head_dim": int(engram_cfg.get("head_dim", 128)),
        "hash_cols": int(engram_cfg.get("hash_cols", 0)),
        "split_ngram_parts": int(engram_cfg.get("split_ngram_parts", num_2d_shards)),
        "rows_per_shard": int(engram_cfg.get("rows_per_shard", first_2d_rows)),
        "total_ngram_rows": int(engram_cfg.get("total_ngram_rows", total_2d_rows)),
        "storage_dtype": storage_dtype,
        "weight_scale_bf16_f32": weight_scale_f32,
        "packed_row_bytes": packed_row_bytes,
        "prefetch_overlap_layers": int(engram_cfg.get("prefetch_overlap_layers", 1)),
        "fuse_kernel": str(engram_cfg.get("fuse_kernel", "engram_gate_fuse_bf16")),
        "tables": tables_meta,
    }


def _group_conv_weights(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep equal BF16 Q/K/V filters in one tensor-descriptor stride."""
    groups: dict[str, dict[str, int]] = {}
    for i, item in enumerate(plan):
        match = re.fullmatch(r"(.*\.)([qkv])_conv1d\.weight", item["name"])
        if match and item["dtype"] == "BF16":
            groups.setdefault(match[1], {})[match[2]] = i
    blocks = {}
    moved = set()
    for indices in groups.values():
        if len(indices) != 3:
            continue
        block = [plan[indices[key]] for key in "qkv"]
        if any(any(t.get(k) != block[0].get(k) for k in
                   ("shape", "mode", "axis", "transpose_mode")) for t in block[1:]):
            continue
        blocks[min(indices.values())] = block
        moved.update(indices.values())
    if not blocks:
        return plan
    ordered = []
    for i, item in enumerate(plan):
        if i in blocks:
            ordered.extend(blocks[i])
        elif i not in moved:
            ordered.append(item)
    return ordered


def pack_single_rank(
    rank: int,
    world_size: int,
    out_dir: Path,
    hbm_plan: list[dict[str, Any]],
    model_id: str,
    spec_path: str,
    engram_meta: dict[str, Any],
    diffusion_meta: dict[str, Any],
    ep: bool = False,
) -> dict[str, Any]:
    out_path = out_dir / f"rank{rank}.bnzw"
    tmp_path = out_dir / f"rank{rank}.bnzw.tmp"
    rank_items: list[dict[str, Any]] = []
    rank_raw_info: list[tuple[list[int], int]] = []
    toc_tensors: list[dict[str, Any]] = []
    rel_cursor = 0
    item_by_name = {it["name"]: it for it in hbm_plan}
    needs_np = any(
        it.get("ocp_shift_scale_name")
        or it.get("ocp_shift_parent_name")
        or it.get("quant_to_fp8_143")
        or it.get("synthetic_scale_for")
        or it.get("transpose_mode")
        or it.get("upcast_f32")
        for it in hbm_plan
    )
    np = _require_numpy() if needs_np else None

    for item in _group_conv_weights(hbm_plan):
        local = _local_raw_shape_and_bytes(item, rank, world_size)
        if local is None:
            continue
        raw_shape, raw_nbytes, toc_mode, toc_axis, shard_index, local_splits = local
        global_shape = list(item["shape"])
        out_dtype = str(item.get("out_dtype", item["dtype"]))
        tmode = item.get("transpose_mode")
        shape, out_global_shape, out_axis = _transform_shape_and_axis(
            raw_shape, global_shape, toc_axis, tmode
        )
        numel = math.prod(shape) if shape else 1
        nbytes = numel * dtype_bytes(out_dtype)

        rel_off = align_up(rel_cursor, ALIGN)
        rank_items.append(item)
        rank_raw_info.append((raw_shape, raw_nbytes))
        entry: dict[str, Any] = {
            "name": item["name"],
            "offset": rel_off,
            "nbytes": nbytes,
            "dtype": out_dtype,
            "shape": shape,
            "global_shape": out_global_shape,
            "shard_mode": toc_mode,
            "shard_axis": out_axis,
            "shard_index": shard_index,
            "crc32": CRC_PLACEHOLDER,
        }
        if local_splits is not None:
            entry["fused_splits"] = local_splits
        if tmode == "moe_n_fastest":
            entry["layout"] = "n_fastest"
        elif tmode == "conv1d_channel_fastest":
            entry["layout"] = "channel_fastest"
        toc_tensors.append(entry)
        rel_cursor = rel_off + nbytes

    data_bytes = align_up(rel_cursor, ALIGN)
    flags = FLAG_HAS_CRC32
    if engram_meta.get("enabled"):
        flags |= FLAG_HAS_ENGRAM
    if diffusion_meta.get("enabled"):
        flags |= FLAG_HAS_DIFFUSION

    toc_offset = HEADER_SIZE + HEADER_V2_EXT_SIZE
    toc_obj: dict[str, Any] = {
        "format": "bnzw",
        "version": VERSION,
        "model_id": model_id,
        "model_spec": spec_path,
        "rank": rank,
        "world_size": world_size,
        "ep": bool(ep),
        "align_bytes": ALIGN,
        "data_offset": 0,
        "data_bytes": data_bytes,
        "engram": engram_meta,
        "diffusion": diffusion_meta,
        "tensors": toc_tensors,
    }
    # Iterate up to 4 times to converge data_offset digit count inside JSON text.
    data_offset = 0
    toc_bytes = b""
    for _ in range(4):
        toc_obj["data_offset"] = data_offset
        toc_bytes = json.dumps(toc_obj, separators=(",", ":")).encode("utf-8")
        next_data_offset = align_up(toc_offset + len(toc_bytes), ALIGN)
        if next_data_offset == data_offset:
            break
        data_offset = next_data_offset

    placeholder_toc_len = len(toc_bytes)
    header = struct.pack(
        HEADER_FMT,
        MAGIC,
        VERSION,
        flags,
        rank,
        world_size,
        ALIGN,
        len(toc_tensors),
        toc_offset,
        placeholder_toc_len,
        data_offset,
        data_bytes,
    )

    open_files: dict[Path, Any] = {}
    computed_scales: dict[str, Any] = {}
    ocp_shard_stats: list[tuple[str, int, dict[str, int]]] = []
    quant_worst_cos = 1.0
    quant_ran = False
    toc_crc32 = 0
    replaced = False
    try:
        with tmp_path.open("wb") as dst_f:
            # Reserve exact header + v2 ext + TOC bytes, filled with real CRC32s after single streaming pass.
            dst_f.write(header)
            dst_f.write(struct.pack(HEADER_V2_EXT_FMT, 0, 0))
            dst_f.write(toc_bytes)
            hdr_pad = data_offset - (toc_offset + placeholder_toc_len)
            if hdr_pad > 0:
                dst_f.write(b"\x00" * hdr_pad)

            cw = CrcWriter(dst_f)
            written_rel = 0
            for item, (raw_shape, raw_nbytes), entry in zip(rank_items, rank_raw_info, toc_tensors, strict=True):
                pad = entry["offset"] - written_rel
                if pad > 0:
                    dst_f.write(b"\x00" * pad)
                    written_rel += pad

                cw.reset()
                has_transform = bool(
                    item.get("ocp_shift_scale_name")
                    or item.get("ocp_shift_parent_name")
                    or item.get("quant_to_fp8_143")
                    or item.get("synthetic_scale_for")
                    or item.get("transpose_mode")
                    or item.get("upcast_f32")
                )

                if not has_transform:
                    src_path: Path = item["file"]
                    if src_path not in open_files:
                        open_files[src_path] = src_path.open("rb")
                    src_f = open_files[src_path]
                    mode = item["mode"]
                    axis = item["axis"]
                    if mode in ("rep", "ep_expert"):
                        stream_copy_span(src_f, cw, item["src_offset"], entry["nbytes"])
                    elif mode == "ep_mod0":
                        stream_slice_ep_mod0(
                            src_f, cw, item["src_offset"], item["shape"], item["dtype"], rank, world_size
                        )
                    elif mode == "kv_rep_shard":
                        kv_heads = int(item["kv_heads"])
                        kv_idx = rank // (world_size // kv_heads)
                        stream_slice_axis(
                            src_f, cw, item["src_offset"], item["shape"], item["dtype"], axis, kv_idx, kv_heads
                        )
                    elif mode == "shard":
                        stream_slice_axis(
                            src_f, cw, item["src_offset"], item["shape"], item["dtype"], axis, rank, world_size
                        )
                    elif mode == "fused2":
                        stream_slice_fused_halves(
                            src_f, cw, item["src_offset"], item["shape"], item["dtype"], axis, rank, world_size
                        )
                    elif mode == "fused3":
                        stream_slice_fused_splits(
                            src_f, cw, item["src_offset"], item["shape"], item["dtype"], axis,
                            item["fused_splits"], rank, world_size,
                        )
                    else:
                        raise ValueError(
                            f"Unsupported shard mode {mode} axis {axis} for tensor {item['name']} shape={item['shape']}"
                        )
                else:
                    _require(np is not None, 'np is not None')
                    tmode = item.get("transpose_mode")
                    arr: Any
                    if item.get("ocp_shift_scale_name"):
                        sname = str(item["ocp_shift_scale_name"])
                        s_item = item_by_name[sname]
                        s_local = _local_raw_shape_and_bytes(s_item, rank, world_size)
                        _require(s_local is not None, 's_local is not None')
                        s_shape, s_nbytes = s_local[0], s_local[1]
                        w_buf = _read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size)
                        s_buf = _read_local_slice_bytes(open_files, s_item, s_nbytes, rank, world_size)
                        w_u8 = np.frombuffer(w_buf, dtype=np.uint8).reshape(raw_shape)
                        sc_f32 = np.frombuffer(s_buf, dtype=np.dtype("<f4")).reshape(s_shape)
                        w_out, sc_out, st = shift_ocp_e4m3_blocks_to_g2(
                            w_u8,
                            sc_f32,
                            configured_blk=int(item.get("ocp_configured_blk", 128)),
                            raw_buf=w_buf if len(raw_shape) == 2 else None,
                        )
                        computed_scales[sname] = sc_out
                        ocp_shard_stats.append((item["name"], int(entry["shard_index"]), st))
                        arr = w_out
                    elif item.get("ocp_shift_parent_name"):
                        if item["name"] in computed_scales:
                            arr = computed_scales.pop(item["name"])
                        else:
                            # Rare naming where scale sorts before parent (e.g. `foo.scale_inv` < `foo.weight`).
                            pname = str(item["ocp_shift_parent_name"])
                            p_item = item_by_name[pname]
                            p_local = _local_raw_shape_and_bytes(p_item, rank, world_size)
                            _require(p_local is not None, 'p_local is not None')
                            w_buf = _read_local_slice_bytes(open_files, p_item, p_local[1], rank, world_size)
                            s_buf = _read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size)
                            w_u8 = np.frombuffer(w_buf, dtype=np.uint8).reshape(p_local[0])
                            sc_f32 = np.frombuffer(s_buf, dtype=np.dtype("<f4")).reshape(raw_shape)
                            _, sc_out, _ = shift_ocp_e4m3_blocks_to_g2(
                                w_u8, sc_f32, configured_blk=int(p_item.get("ocp_configured_blk", 128))
                            )
                            arr = sc_out
                    elif item.get("quant_to_fp8_143"):
                        sname = str(item["quant_scale_name"])
                        w_buf = _read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size)
                        w_u16 = np.frombuffer(w_buf, dtype=np.dtype("<u2")).reshape(raw_shape)
                        w_fp8, sc_f32, wcos = quantize_bf16_to_g2_fp8_143_block128(w_u16, DENSE_FP8_BLOCK)
                        computed_scales[sname] = sc_f32
                        quant_ran = True
                        if wcos < quant_worst_cos:
                            quant_worst_cos = wcos
                        arr = w_fp8
                    elif item.get("synthetic_scale_for"):
                        if item["name"] in computed_scales:
                            arr = computed_scales.pop(item["name"])
                        else:
                            pname = str(item["synthetic_scale_for"])
                            p_item = item_by_name[pname]
                            p_local = _local_raw_shape_and_bytes(p_item, rank, world_size)
                            _require(p_local is not None, 'p_local is not None')
                            w_buf = _read_local_slice_bytes(open_files, p_item, p_local[1], rank, world_size)
                            w_u16 = np.frombuffer(w_buf, dtype=np.dtype("<u2")).reshape(p_local[0])
                            _, sc_f32, _ = quantize_bf16_to_g2_fp8_143_block128(w_u16, DENSE_FP8_BLOCK)
                            arr = sc_f32
                    elif tmode == "dsv41_fp8_block_to_bf16":  # dsv41 hook: wo_a as convert.py's exact BF16
                        import banz_dsv41_pack  # dsv41
                        arr = banz_dsv41_pack.dequant_local(open_files, item, raw_shape, raw_nbytes, rank, world_size)
                    elif item.get("upcast_f32"):
                        raw_buf = _read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size)
                        u16 = np.frombuffer(raw_buf, dtype=np.dtype("<u2")).reshape(raw_shape)
                        if item["dtype"] == "BF16":
                            arr = np.ascontiguousarray(
                                (u16.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.dtype("<f4"))
                            )
                        else:
                            arr = np.ascontiguousarray(u16.view(np.dtype("<f2")).astype(np.dtype("<f4")))
                    else:
                        raw_buf = _read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size)
                        arr = np.frombuffer(raw_buf, dtype=_raw_np_dtype(np, item["dtype"])).reshape(raw_shape)

                    arr = _apply_transpose_array(np, arr, tmode)
                    if not arr.flags["C_CONTIGUOUS"]:
                        arr = np.ascontiguousarray(arr)
                    cw.write(memoryview(arr).cast("B"))

                if cw.nbytes != entry["nbytes"]:
                    raise IOError(
                        f"Byte count mismatch writing {item['name']}: wrote {cw.nbytes}, expected {entry['nbytes']}"
                    )
                entry["crc32"] = f"0x{cw.crc:08x}"
                written_rel += entry["nbytes"]

            tail_pad = data_bytes - written_rel
            if tail_pad > 0:
                dst_f.write(b"\x00" * tail_pad)

            # Finalize v2 TOC with fixed-width 10-char CRC32 hex strings and write toc_crc32 header ext.
            final_toc_bytes = json.dumps(toc_obj, separators=(",", ":")).encode("utf-8")
            if len(final_toc_bytes) != placeholder_toc_len:
                raise AssertionError(
                    f"TOC length drifted after CRC32 fill ({len(final_toc_bytes)} != {placeholder_toc_len})"
                )
            toc_crc32 = crc32_update(final_toc_bytes)
            dst_f.seek(0)
            dst_f.write(header)
            dst_f.write(struct.pack(HEADER_V2_EXT_FMT, toc_crc32, 0))
            dst_f.write(final_toc_bytes)
            dst_f.flush()
            os.fsync(dst_f.fileno())

        # P1-7: Atomic publish
        os.replace(tmp_path, out_path)
        replaced = True
    finally:
        for f in open_files.values():
            f.close()
        if not replaced and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    # Count 0-gap contiguous `gate_proj.weight -> up_proj.weight` pairs on this rank.
    zero_gap_gate_up = 0
    for idx in range(len(toc_tensors) - 1):
        t0_e = toc_tensors[idx]
        t1_e = toc_tensors[idx + 1]
        if (
            t0_e["name"].endswith(".gate_proj.weight")
            and t1_e["name"] == t0_e["name"][: -len("gate_proj.weight")] + "up_proj.weight"
            and t1_e["offset"] == t0_e["offset"] + t0_e["nbytes"]
        ):
            zero_gap_gate_up += 1

    rep: dict[str, Any] = {
        "rank": rank,
        "file": out_path.name,
        "version": VERSION,
        "file_bytes": out_path.stat().st_size,
        "toc_crc32": f"0x{toc_crc32:08x}",
        "data_offset": data_offset,
        "data_bytes": data_bytes,
        "tensor_count": len(toc_tensors),
    }
    if ocp_shard_stats:
        rep["_ocp_shard_stats"] = ocp_shard_stats
    if quant_ran:
        rep["_quant_worst_cos"] = quant_worst_cos
    if zero_gap_gate_up > 0:
        rep["_zero_gap_gate_up"] = zero_gap_gate_up
    return rep


def _stream_file_crc32(f: Any, file_offset: int, nbytes: int) -> int:
    f.seek(file_offset)
    crc = 0
    rem = nbytes
    while rem > 0:
        chunk = f.read(min(STREAM_CHUNK_BYTES, rem))
        if not chunk:
            raise EOFError(f"Unexpected EOF while hashing {nbytes} bytes at offset {file_offset}")
        crc = zlib.crc32(chunk, crc) & 0xFFFFFFFF
        rem -= len(chunk)
    return crc


def verify_c2_broadcast(path: Path, rank: int, world: int) -> int:
    """Validate the scale invariant of BANZ_C2_BROADCAST_SCALES on one rank."""
    with path.open("rb") as f:
        magic, version, flags, r, tp, _, count, off, length, data, size = struct.unpack(
            HEADER_FMT, f.read(HEADER_SIZE))
        if (magic != MAGIC or version != VERSION or not flags & 8 or (r, tp) != (rank, world)
                or not 0 < length <= data - off or data + size > path.stat().st_size):
            raise ValueError(f"{path}: expected a complete C2 rank")
        f.seek(off)
        toc = json.loads(f.read(length))
        c2 = toc["c2_pack"]
        fused = c2["fused_gate_up"]
        if (c2["version"] != 1 or c2["scale_mode"] != "per_nblk128" or c2["splitk"] != 0
                or fused != bool(flags & 16)):
            raise ValueError(f"{path}: unsupported C2 layout")
        items = {t["name"]: t for t in toc["tensors"]}
        if len(items) != count or len(toc["tensors"]) != count:
            raise ValueError(f"{path}: invalid tensor directory")
        first, layers, experts = c2["first_moe_layer"], c2["moe_layers"], c2["num_experts"]
        hidden, inter = c2["hidden"], c2["moe_inter"]
        if min(layers, experts, hidden, inter) <= 0 or hidden % 128 or inter % 128:
            raise ValueError(f"{path}: invalid expert shape")
        for layer in range(first, first + layers):
            for expert in range(experts):
                gate_block = b""
                gate_end = 0
                for proj in ("gate", "up", "down"):
                    name = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj.weight_scale_inv"
                    t = items[name]
                    k, n = (inter, hidden) if proj == "down" else (hidden, inter)
                    stride = (n // 128) * 4
                    # A fused gate/up stream interleaves both output blocks.
                    if fused and proj != "down":
                        stride *= 2
                    total = (k // 128) * (n // 128) * 4
                    if (t["dtype"] != "F32" or t["shape"] != [k // 128, n // 128]
                            or t["nbytes"] != total or not 0 <= t["offset"] <= size - total):
                        raise ValueError(f"{path}: bad scale layout for {name}")
                    f.seek(data + t["offset"])
                    raw = f.read(total)
                    if len(raw) != total or raw != raw[:stride] * (total // stride):
                        raise ValueError(f"{path}: scales vary across K for {name}")
                    if fused and proj == "gate":
                        gate_block = raw[:stride]
                        gate_end = t["offset"] + total
                    if fused and proj == "up" and (t["offset"] != gate_end or raw[:stride] != gate_block):
                        raise ValueError(f"{path}: discontinuous fused gate/up scales for {name}")
        return layers * experts * 3


def verify_bnzw_file(path: Path, compute_fnv1a: bool = False) -> dict[str, Any]:
    fsize = path.stat().st_size
    if fsize < HEADER_SIZE:
        raise ValueError(f"{path}: file too small ({fsize} bytes)")
    with path.open("rb") as f:
        hdr_raw = f.read(HEADER_SIZE)
        (
            magic, version, flags, rank, world_size, align_bytes,
            tensor_count, toc_offset, toc_len, data_offset, data_bytes,
        ) = struct.unpack(HEADER_FMT, hdr_raw)

        if magic != MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"{path}: unsupported version {version} (supported: {SUPPORTED_VERSIONS})")
        if world_size not in (1, 2, 4, 8) or rank >= world_size:
            raise ValueError(f"{path}: invalid rank/world_size {rank}/{world_size}")
        if align_bytes != ALIGN:
            raise ValueError(f"{path}: unexpected alignment {align_bytes}")
        min_toc_off = HEADER_SIZE + HEADER_V2_EXT_SIZE if version == VERSION else HEADER_SIZE
        if toc_offset < min_toc_off or toc_len == 0 or toc_offset + toc_len > data_offset:
            raise ValueError(f"{path}: invalid toc_offset={toc_offset} / toc_len={toc_len} vs data_offset={data_offset}")
        if data_offset % ALIGN != 0 or data_bytes % ALIGN != 0:
            raise ValueError(f"{path}: data_offset/data_bytes not {ALIGN}B aligned")
        if data_offset + data_bytes > fsize:
            raise ValueError(f"{path}: payload extends past EOF")

        expected_toc_crc: int | None = None
        if version == VERSION:
            f.seek(HEADER_SIZE)
            ext_raw = f.read(HEADER_V2_EXT_SIZE)
            if len(ext_raw) != HEADER_V2_EXT_SIZE:
                raise ValueError(f"{path}: truncated v2 header extension")
            expected_toc_crc, _reserved = struct.unpack(HEADER_V2_EXT_FMT, ext_raw)

        f.seek(toc_offset)
        toc_raw = f.read(toc_len)
        if len(toc_raw) != toc_len:
            raise ValueError(f"{path}: truncated TOC")
        actual_toc_crc = crc32_update(toc_raw)
        if expected_toc_crc is not None and actual_toc_crc != expected_toc_crc:
            raise ValueError(
                f"{path}: v2 TOC CRC32 mismatch (got 0x{actual_toc_crc:08x}, expected 0x{expected_toc_crc:08x})"
            )

        toc = json.loads(toc_raw.decode("utf-8"))
        tensors = toc["tensors"]
        if len(tensors) != tensor_count:
            raise ValueError(f"{path}: header tensor_count={tensor_count} != TOC {len(tensors)}")

        seen_names: set[str] = set()
        spans: list[tuple[int, int]] = []
        crc32_val = 0
        fnv_val = 0xCBF29CE484222325
        full_crc_count = 0
        for t in tensors:
            tname = t["name"]
            if not tname or tname in seen_names:
                raise ValueError(f"{path}: empty or duplicate tensor name {tname!r}")
            seen_names.add(tname)
            off = int(t["offset"])
            nb = int(t["nbytes"])
            if off < 0 or nb < 0:
                raise ValueError(f"{path}: negative offset/nbytes for {tname}")
            dt = t["dtype"]
            shape = t["shape"]
            if any(int(d) < 0 for d in shape):
                raise ValueError(f"{path}: negative dimension in shape for {tname}: {shape}")
            if off % ALIGN != 0:
                raise ValueError(f"{path}: tensor {tname} offset {off} not {ALIGN}B aligned")
            eb = dtype_bytes(dt)
            expected = math.prod(shape) * eb if shape else eb
            if expected != nb:
                raise ValueError(f"{path}: tensor {tname} nbytes={nb} != shape*dtype={expected}")
            if off + nb > data_bytes:
                raise ValueError(f"{path}: tensor {tname} exceeds data_bytes")
            spans.append((off, off + nb))

            if "crc32" in t:
                exp_crc = parse_crc32_value(t["crc32"])
                act_crc = _stream_file_crc32(f, data_offset + off, nb)
                if act_crc != exp_crc:
                    raise ValueError(
                        f"{path}: CRC32 mismatch for {tname} "
                        f"(got 0x{act_crc:08x}, expected 0x{exp_crc:08x})"
                    )
                crc32_val = crc32_update(struct.pack("<I", act_crc), crc32_val)
                full_crc_count += 1
            elif nb > 0:
                head_n = min(64, nb)
                f.seek(data_offset + off)
                head_bytes = f.read(head_n)
                crc32_val = crc32_update(head_bytes, crc32_val)
                if nb > 64:
                    tail_n = min(64, nb - head_n)
                    f.seek(data_offset + off + nb - tail_n)
                    tail_bytes = f.read(tail_n)
                    crc32_val = crc32_update(tail_bytes, crc32_val)

            if compute_fnv1a and nb > 0:
                head_n = min(64, nb)
                f.seek(data_offset + off)
                fnv_val = fnv1a_64(f.read(head_n), fnv_val)
                if nb > 64:
                    tail_n = min(64, nb - head_n)
                    f.seek(data_offset + off + nb - tail_n)
                    fnv_val = fnv1a_64(f.read(tail_n), fnv_val)

        spans.sort()
        for i in range(1, len(spans)):
            if spans[i][0] < spans[i - 1][1]:
                raise ValueError(f"{path}: overlapping tensor spans at index {i}")

    report: dict[str, Any] = {
        "file": str(path),
        "version": version,
        "rank": rank,
        "world_size": world_size,
        "flags": flags,
        "tensors": tensor_count,
        "data_bytes": data_bytes,
        "crc32_mode": "full" if full_crc_count == tensor_count and (version == VERSION or tensor_count > 0) else "sample_v1",
        "toc_crc32": f"0x{actual_toc_crc:08x}",
        "sample_crc32": f"0x{crc32_val:08x}",
    }
    if compute_fnv1a:
        report["sample_fnv1a"] = f"0x{fnv_val:016x}"
    return report


def verify_engram_host_table(vdir: Path, engram_meta: dict[str, Any]) -> dict[str, Any]:
    """P1-1 / P0-11: Verify `engram_host_table.bin` alignment, bounds, row offsets, and full CRC32."""
    fname = str(engram_meta.get("host_table_file") or "engram_host_table.bin")
    tpath = vdir / fname
    if not tpath.is_file():
        raise ValueError(f"Engram host table missing: {tpath}")
    fsize = tpath.stat().st_size
    align = int(engram_meta.get("align_bytes", ENGRAM_HOST_ALIGN))
    total_bytes = int(engram_meta.get("total_bytes", 0))
    if align <= 0 or fsize < total_bytes:
        raise ValueError(f"{tpath}: file_size={fsize} < manifest total_bytes={total_bytes}")

    tables = engram_meta.get("tables", [])
    spans: list[tuple[int, int]] = []
    stem_row_cursor: dict[str, int] = {}
    full_crc_count = 0
    seen: set[str] = set()
    with tpath.open("rb") as f:
        for t in tables:
            name = str(t["name"])
            if not name or name in seen:
                raise ValueError(f"{tpath}: duplicate/empty engram table entry {name!r}")
            seen.add(name)
            off = int(t["offset"])
            nb = int(t["nbytes"])
            shape = t["shape"]
            dt = str(t["dtype"])
            if off < 0 or nb < 0 or off % align != 0:
                raise ValueError(f"{tpath}: bad offset/nbytes for {name} (off={off}, align={align})")
            expected = math.prod(shape) * dtype_bytes(dt) if shape else dtype_bytes(dt)
            if expected != nb:
                raise ValueError(f"{tpath}: {name} nbytes={nb} != shape*dtype={expected}")
            if off + nb > fsize:
                raise ValueError(f"{tpath}: {name} extends past EOF")
            spans.append((off, off + nb))

            if "global_row_offset" in t and int(t["global_row_offset"]) >= 0:
                stem, _ = _engram_table_stem(name)
                exp_row = stem_row_cursor.get(stem, 0)
                got_row = int(t["global_row_offset"])
                if got_row != exp_row:
                    raise ValueError(
                        f"{tpath}: discontiguous global_row_offset for {name}: got {got_row}, expected {exp_row}"
                    )
                stem_row_cursor[stem] = exp_row + int(shape[0])

            if "crc32" in t:
                exp_crc = parse_crc32_value(t["crc32"])
                act_crc = _stream_file_crc32(f, off, nb)
                if act_crc != exp_crc:
                    raise ValueError(
                        f"{tpath}: CRC32 mismatch for {name} (got 0x{act_crc:08x}, expected 0x{exp_crc:08x})"
                    )
                full_crc_count += 1

    spans.sort()
    for i in range(1, len(spans)):
        if spans[i][0] < spans[i - 1][1]:
            raise ValueError(f"{tpath}: overlapping engram table spans at index {i}")

    return {
        "file": str(tpath),
        "tables": len(tables),
        "file_bytes": fsize,
        "crc32_mode": "full" if full_crc_count == len(tables) else "metadata_only_v1",
    }


def write_synthetic_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
    hdr: dict[str, Any] = {}
    cursor = 0
    payload = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dtype, "shape": shape, "data_offsets": [cursor, cursor + len(raw)]}
        payload.extend(raw)
        cursor += len(raw)
    hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        f.write(payload)


def _test_c2_broadcast(work_dir: Path) -> None:
    path = work_dir / "synthetic_c2_scales.bnzw"
    for fused in (False, True):
        meta = dict(version=1, scale_mode="per_nblk128", splitk=0, fused_gate_up=fused,
                    first_moe_layer=0, moe_layers=1, num_experts=1, hidden=512, moe_inter=256)
        tensors = [
            dict(name=f"model.language_model.layers.0.mlp.experts.0.{p}_proj.weight_scale_inv",
                 shape=[2, 4] if p == "down" else [4, 2], dtype="F32", nbytes=32, offset=i * 32)
            for i, p in enumerate(("gate", "up", "down"))
        ]
        toc = json.dumps(dict(c2_pack=meta, tensors=tensors)).encode()
        offset = HEADER_SIZE + HEADER_V2_EXT_SIZE
        header = struct.pack(HEADER_FMT, MAGIC, VERSION, 24 if fused else 8, 0, 1, ALIGN,
                             3, offset, len(toc), 2048, 96)
        prefix = (header.ljust(offset, b"\0") + toc).ljust(2048, b"\0")
        data = struct.pack("<2f", 1, 2) * 8 + struct.pack("<4f", 3, 4, 5, 6) * 2
        path.write_bytes(prefix + data)
        _require(verify_c2_broadcast(path, 0, 1) == 3, "valid broadcast scales")
        different_up = data[:32] + struct.pack("<2f", 4, 5) * 4 + data[64:]
        for sample, valid in ((data[:-1] + b"\0", False), (different_up, not fused)):
            path.write_bytes(prefix + sample)
            try:
                verify_c2_broadcast(path, 0, 1)
            except ValueError:
                _require(not valid, "rejected independent unfused scales")
            else:
                _require(valid, "accepted mismatched C2 scales")


def run_self_test(work_dir: Path) -> int:
    work_dir.mkdir(parents=True, exist_ok=True)
    _test_c2_broadcast(work_dir)
    src_dir = work_dir / "synthetic_hf"
    out_tp2 = work_dir / "packed_tp2"
    out_ep2 = work_dir / "packed_ep2"
    src_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Core TP2 & EP2 pack + v2 CRC32 + fused2 [gate_r | up_r] + natural sort engram
    # ------------------------------------------------------------------
    q_raw = bytes((i % 251) for i in range(8 * 16))                 # F8_E4M3 [8, 16] -> col-shard [4, 16]
    q_sc = bytes(((i * 5) % 251) for i in range(4 * 2 * 4))         # F32 [4, 2]      -> col-shard [2, 2] (blk=2)
    o_raw = bytes(((i * 7) % 251) for i in range(8 * 16 * 2))       # BF16 [8, 16]    -> row-shard [8, 8]
    o_sc = bytes(((i * 13) % 251) for i in range(2 * 4 * 4))        # F32 [2, 4]      -> row-shard [2, 2] (blk=4)
    norm_raw = bytes(((i * 3) % 251) for i in range(16 * 2))        # BF16 [16]       -> rep [16]
    # 3D fused gate_up [E=4, 2*I=8, H=16]: for each expert e, rows 0..3 are gate, rows 4..7 are up!
    e3d_gu = bytes(((i * 17 + 1) % 251) for i in range(4 * 8 * 16))
    # 3D FP8 scale [4, 4, 2] (blk=2 along axis 1): rows 0..1 are gate scales, rows 2..3 are up scales!
    e3d_gu_sc = bytes(((i * 19 + 3) % 251) for i in range(4 * 4 * 2 * 4))
    e3d_dn = bytes(((i * 23) % 251) for i in range(4 * 16 * 8))     # F8_E4M3 [4,16,8]-> TP axis2 [4,16,4]
    exp2d = [bytes((((e + 1) * 29 + i) % 251) for i in range(4 * 8 * 2)) for e in range(4)]
    vis_raw = bytes(((i * 59) % 251) for i in range(8 * 8 * 2))     # BF16 [8, 8] vision tensor (P1-8)

    # P0-11: 12 PLE shards named shard_0..shard_11 (lexicographic puts shard_10 before shard_2!)
    ple_shards: dict[int, bytes] = {}
    for k in range(12):
        ple_shards[k] = bytes(((k * 13 + i) % 251) for i in range(4 * 16))  # F8_E4M3 [4, 16]
    ple_scale_raw = struct.pack("<H", 15272)  # BF16 scalar 0.005126953125

    tensors_dict: dict[str, tuple[str, list[int], bytes]] = {
        "model.layers.0.self_attn.q_proj.weight": ("F8_E4M3", [8, 16], q_raw),
        "model.layers.0.self_attn.q_proj.weight_scale_inv": ("F32", [4, 2], q_sc),
        "model.layers.0.self_attn.o_proj.weight": ("BF16", [8, 16], o_raw),
        "model.layers.0.self_attn.o_proj.weight_scale_inv": ("F32", [2, 4], o_sc),
        "model.layers.0.input_layernorm.weight": ("BF16", [16], norm_raw),
        "model.layers.0.mlp.experts.gate_up_proj": ("F8_E4M3", [4, 8, 16], e3d_gu),
        "model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv": ("F32", [4, 4, 2], e3d_gu_sc),
        "model.layers.0.mlp.experts.down_proj": ("F8_E4M3", [4, 16, 8], e3d_dn),
        "model.visual.blocks.0.attn.qkv.weight": ("BF16", [8, 8], vis_raw),
        "model.layers.1.engram.tables.weight_scale": ("BF16", [1], ple_scale_raw),
    }
    # Deliberately insert in reverse/scrambled order to test natural integer sorting.
    for k in (10, 2, 11, 0, 9, 1, 8, 3, 7, 4, 6, 5):
        tensors_dict[f"model.layers.1.engram.tables.ngram_embedding.shard_{k}.weight"] = (
            "F8_E4M3", [4, 16], ple_shards[k],
        )
    for e in range(4):
        tensors_dict[f"model.layers.0.mlp.experts.{e}.gate_proj.weight"] = ("BF16", [4, 8], exp2d[e])

    write_synthetic_safetensors(src_dir / "model-00001-of-00001.safetensors", tensors_dict)
    (src_dir / "config.json").write_text(
        json.dumps({
            "model_type": "synthetic_engram_diffusion",
            "hidden_size": 16,
            "num_hidden_layers": 2,
            "vocab_size": 64,
            "diffusion_block_size": 8,
            "mask_token_id": 63,
        }),
        encoding="utf-8",
    )

    rc = execute_pack(
        src_dir, out_tp2, tp=2, spec_path="", jobs=2, extra_engram_patterns=[],
        ep=False, exclude_vision=True,
    )
    _require(rc == 0, 'rc == 0')
    # P1-7: No leftover *.tmp files after atomic replace.
    _require(not list(out_tp2.glob("*.tmp")), "Orphan .tmp file left after atomic pack!")

    tp2_manifest = json.loads((out_tp2 / "manifest.json").read_text(encoding="utf-8"))
    _require(tp2_manifest["version"] == VERSION, 'tp2_manifest["version"] == VERSION')
    _require(tp2_manifest["excluded_tensors"] == 1, "Vision tensor should have been excluded with --exclude-vision")

    # P0-11: Verify natural integer shard order & monotone contiguous global_row_offset!
    eng_m = tp2_manifest["engram"]
    _require(eng_m["enabled"] is True, 'eng_m["enabled"] is True')
    _require(eng_m["storage_dtype"] == "F8_E4M3", 'eng_m["storage_dtype"] == "F8_E4M3"')
    _require(eng_m["split_ngram_parts"] == 12, 'eng_m["split_ngram_parts"] == 12')
    _require(eng_m["rows_per_shard"] == 4, 'eng_m["rows_per_shard"] == 4')
    _require(eng_m["packed_row_bytes"] == 16, 'eng_m["packed_row_bytes"] == 16')
    _require("weight_scale_bf16_f32" in eng_m and "hash_cols" in eng_m, '"weight_scale_bf16_f32" in eng_m and "hash_cols" in eng_m')
    shard_entries = [t for t in eng_m["tables"] if ".shard_" in t["name"]]
    _require([t["name"] for t in shard_entries] == [
        f"model.layers.1.engram.tables.ngram_embedding.shard_{k}.weight" for k in range(12)
    ], f"Shard ordering is NOT natural integer order: {[t['name'] for t in shard_entries]}")
    _require([t["global_row_offset"] for t in shard_entries] == [k * 4 for k in range(12)], '[t["global_row_offset"] for t in shard_entries] == [k * 4 for k in range(12)]')
    eng_rep = verify_engram_host_table(out_tp2, eng_m)
    _require(eng_rep["crc32_mode"] == "full", 'eng_rep["crc32_mode"] == "full"')
    print("SELF_TEST_ENGRAM_VERIFY", json.dumps(eng_rep))

    for r in range(2):
        rep = verify_bnzw_file(out_tp2 / f"rank{r}.bnzw", compute_fnv1a=True)
        _require(rep["version"] == 2 and rep["crc32_mode"] == "full", rep)
        print("SELF_TEST_TP2_VERIFY", json.dumps(rep))

    o_slices, gu_slices, gusc_slices, dn_slices = [], [], [], []
    for r in range(2):
        p = out_tp2 / f"rank{r}.bnzw"
        with p.open("rb") as f:
            hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            _require(hdr[1] == 2 and hdr[7] == HEADER_SIZE + HEADER_V2_EXT_SIZE, 'hdr[1] == 2 and hdr[7] == HEADER_SIZE + HEADER_V2_EXT_SIZE')
            f.seek(hdr[7])
            toc = json.loads(f.read(hdr[8]).decode("utf-8"))
            data_off = hdr[9]
            by_name = {t["name"]: t for t in toc["tensors"]}
            _require("model.visual.blocks.0.attn.qkv.weight" not in by_name, '"model.visual.blocks.0.attn.qkv.weight" not in by_name')
            _require("model.layers.1.engram.tables.ngram_embedding.shard_0.weight" not in by_name, '"model.layers.1.engram.tables.ngram_embedding.shard_0.weight" not in by_name')

            # P1-4: global_shape + shard_index + crc32 on EVERY TOC entry!
            for te in toc["tensors"]:
                _require("global_shape" in te and "shard_index" in te and "crc32" in te, te)

            qe = by_name["model.layers.0.self_attn.q_proj.weight"]
            _require(qe["shape"] == [4, 16] and qe["global_shape"] == [8, 16] and qe["shard_index"] == r, 'qe["shape"] == [4, 16] and qe["global_shape"] == [8, 16] and qe["shard_index"] == r')
            f.seek(data_off + qe["offset"])
            _require(f.read(qe["nbytes"]) == q_raw[r * qe["nbytes"] : (r + 1) * qe["nbytes"]], 'f.read(qe["nbytes"]) == q_raw[r * qe["nbytes"] : (r + 1) * qe["nbytes"]]')

            qsce = by_name["model.layers.0.self_attn.q_proj.weight_scale_inv"]
            _require(qsce["shape"] == [2, 2] and qsce["global_shape"] == [4, 2] and qsce["shard_axis"] == 0, 'qsce["shape"] == [2, 2] and qsce["global_shape"] == [4, 2] and qsce["shard_axis"] == 0')

            oe = by_name["model.layers.0.self_attn.o_proj.weight"]
            _require(oe["shape"] == [8, 8] and oe["global_shape"] == [8, 16] and oe["shard_axis"] == 1, 'oe["shape"] == [8, 8] and oe["global_shape"] == [8, 16] and oe["shard_axis"] == 1')
            f.seek(data_off + oe["offset"])
            o_slices.append(f.read(oe["nbytes"]))

            osce = by_name["model.layers.0.self_attn.o_proj.weight_scale_inv"]
            _require(osce["shape"] == [2, 2] and osce["shard_mode"] == "shard" and osce["shard_axis"] == 1, 'osce["shape"] == [2, 2] and osce["shard_mode"] == "shard" and osce["shard_axis"] == 1')

            # P0-9: 3D fused gate_up MUST be `fused2` on axis=1: rank r gets [gate_r(2 rows) | up_r(2 rows)]!
            gue = by_name["model.layers.0.mlp.experts.gate_up_proj"]
            _require(gue["shape"] == [4, 4, 16] and gue["global_shape"] == [4, 8, 16], 'gue["shape"] == [4, 4, 16] and gue["global_shape"] == [4, 8, 16]')
            _require(gue["shard_mode"] == "fused2" and gue["shard_axis"] == 1, gue)
            _require(gue["fused_splits"] == [2, 2], gue)
            f.seek(data_off + gue["offset"])
            gu_slices.append(f.read(gue["nbytes"]))

            gusce = by_name["model.layers.0.mlp.experts.gate_up_proj.weight_scale_inv"]
            _require(gusce["shape"] == [4, 2, 2] and gusce["shard_mode"] == "fused2" and gusce["shard_axis"] == 1, gusce)
            f.seek(data_off + gusce["offset"])
            gusc_slices.append(f.read(gusce["nbytes"]))

            dne = by_name["model.layers.0.mlp.experts.down_proj"]
            _require(dne["shape"] == [4, 16, 4] and dne["shard_axis"] == 2, 'dne["shape"] == [4, 16, 4] and dne["shard_axis"] == 2')
            f.seek(data_off + dne["offset"])
            dn_slices.append(f.read(dne["nbytes"]))

    # Byte-exact verification that rank 0 got [gate_0 | up_0] and rank 1 got [gate_1 | up_1]!
    for e in range(4):
        src_e = e3d_gu[e * 8 * 16 : (e + 1) * 8 * 16]
        gate_0 = src_e[0 * 16 : 2 * 16]
        gate_1 = src_e[2 * 16 : 4 * 16]
        up_0 = src_e[4 * 16 : 6 * 16]
        up_1 = src_e[6 * 16 : 8 * 16]
        _require(gu_slices[0][e * 64 : (e + 1) * 64] == gate_0 + up_0, "rank 0 did NOT get [gate_0 | up_0]!")
        _require(gu_slices[1][e * 64 : (e + 1) * 64] == gate_1 + up_1, "rank 1 did NOT get [gate_1 | up_1]!")

        sc_e = e3d_gu_sc[e * 4 * 8 : (e + 1) * 4 * 8]  # [4, 2] F32 => 8B per row
        _require(gusc_slices[0][e * 16 : (e + 1) * 16] == sc_e[0:8] + sc_e[16:24], "rank 0 fused2 scale mismatch!")
        _require(gusc_slices[1][e * 16 : (e + 1) * 16] == sc_e[8:16] + sc_e[24:32], "rank 1 fused2 scale mismatch!")

    rebuilt_o = bytearray()
    for row in range(8):
        rebuilt_o.extend(o_slices[0][row * 16 : (row + 1) * 16])
        rebuilt_o.extend(o_slices[1][row * 16 : (row + 1) * 16])
    _require(bytes(rebuilt_o) == o_raw, "2D axis-1 row shard mismatch!")

    rebuilt_dn = bytearray()
    for row in range(4 * 16):
        rebuilt_dn.extend(dn_slices[0][row * 4 : (row + 1) * 4])
        rebuilt_dn.extend(dn_slices[1][row * 4 : (row + 1) * 4])
    _require(bytes(rebuilt_dn) == e3d_dn, "3D axis-2 down shard mismatch!")

    # P1-1: Corrupt 1 payload byte and 1 TOC byte -> verify_bnzw_file MUST raise ValueError!
    corrupt_p = work_dir / "corrupt_payload.bnzw"
    orig_bytes = bytearray((out_tp2 / "rank0.bnzw").read_bytes())
    orig_hdr = struct.unpack(HEADER_FMT, bytes(orig_bytes[:HEADER_SIZE]))
    bad_pay = bytearray(orig_bytes)
    bad_pay[orig_hdr[9] + 3] ^= 0x01
    corrupt_p.write_bytes(bad_pay)
    try:
        verify_bnzw_file(corrupt_p)
        raise AssertionError("Expected CRC32 mismatch on corrupted payload!")
    except ValueError as ex:
        _require("CRC32 mismatch" in str(ex), ex)

    corrupt_toc = work_dir / "corrupt_toc.bnzw"
    bad_toc = bytearray(orig_bytes)
    bad_toc[orig_hdr[7] + 2] ^= 0x01
    corrupt_toc.write_bytes(bad_toc)
    try:
        verify_bnzw_file(corrupt_toc)
        raise AssertionError("Expected TOC CRC32 mismatch on corrupted TOC!")
    except ValueError as ex:
        _require("TOC CRC32 mismatch" in str(ex), ex)

    # Verify v1 backward compatibility in verify_bnzw_file!
    v1_path = work_dir / "compat_v1.bnzw"
    v1_payload = bytes(range(256))
    v1_toc = json.dumps({
        "format": "bnzw", "version": 1, "rank": 0, "world_size": 1, "align_bytes": 256,
        "data_bytes": 256, "tensors": [
            {"name": "t0", "offset": 0, "nbytes": 256, "dtype": "U8", "shape": [256],
             "shard_mode": "rep", "shard_axis": -1}
        ],
    }, separators=(",", ":")).encode("utf-8")
    v1_data_off = align_up(HEADER_SIZE + len(v1_toc), ALIGN)
    v1_hdr = struct.pack(HEADER_FMT, MAGIC, 1, 0, 0, 1, ALIGN, 1, HEADER_SIZE, len(v1_toc), v1_data_off, 256)
    v1_path.write_bytes(v1_hdr + v1_toc + b"\x00" * (v1_data_off - HEADER_SIZE - len(v1_toc)) + v1_payload)
    v1_rep = verify_bnzw_file(v1_path)
    _require(v1_rep["version"] == 1 and v1_rep["crc32_mode"] == "sample_v1", v1_rep)

    # ------------------------------------------------------------------
    # 2. EP2 Pack & Verify (`--ep`: `e % world_size == rank`)
    # ------------------------------------------------------------------
    rc = execute_pack(src_dir, out_ep2, tp=2, spec_path="", jobs=2, extra_engram_patterns=[], ep=True)
    _require(rc == 0, 'rc == 0')
    ep_gu_slices = []
    for r in range(2):
        rep = verify_bnzw_file(out_ep2 / f"rank{r}.bnzw")
        print("SELF_TEST_EP2_VERIFY", json.dumps(rep))
        with (out_ep2 / f"rank{r}.bnzw").open("rb") as f:
            hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            f.seek(hdr[7])
            toc = json.loads(f.read(hdr[8]).decode("utf-8"))
            data_off = hdr[9]
            by_name = {t["name"]: t for t in toc["tensors"]}
            _require(toc["ep"] is True, 'toc["ep"] is True')
            # Default exclude_vision=False preserves vision weights!
            _require("model.visual.blocks.0.attn.qkv.weight" in by_name, '"model.visual.blocks.0.attn.qkv.weight" in by_name')
            for e in range(4):
                ename = f"model.layers.0.mlp.experts.{e}.gate_proj.weight"
                if e % 2 == r:
                    _require(ename in by_name and by_name[ename]["shape"] == [4, 8], 'ename in by_name and by_name[ename]["shape"] == [4, 8]')
                    f.seek(data_off + by_name[ename]["offset"])
                    _require(f.read(by_name[ename]["nbytes"]) == exp2d[e], 'f.read(by_name[ename]["nbytes"]) == exp2d[e]')
                else:
                    _require(ename not in by_name, 'ename not in by_name')
            gue = by_name["model.layers.0.mlp.experts.gate_up_proj"]
            _require(gue["shape"] == [2, 8, 16] and gue["shard_mode"] == "ep", 'gue["shape"] == [2, 8, 16] and gue["shard_mode"] == "ep"')
            f.seek(data_off + gue["offset"])
            ep_gu_slices.append(f.read(gue["nbytes"]))
    rebuilt_ep_gu = bytearray()
    for e in range(4):
        owner = e % 2
        local_idx = e // 2
        rebuilt_ep_gu.extend(ep_gu_slices[owner][local_idx * 128 : (local_idx + 1) * 128])
    _require(bytes(rebuilt_ep_gu) == e3d_gu, 'bytes(rebuilt_ep_gu) == e3d_gu')

    # ------------------------------------------------------------------
    # 3. TP8 KV-head replication + 2D fused2 gate_up_proj + mlp.gate router + F8_E4M3FNUZ
    # ------------------------------------------------------------------
    gqa_dir = work_dir / "synthetic_gqa_tp8"
    out_tp8 = work_dir / "packed_gqa_tp8"
    gqa_dir.mkdir(parents=True, exist_ok=True)
    k_raw = bytes(((i * 31 + 7) % 251) for i in range(64 * 32))
    v_raw = bytes(((i * 37 + 11) % 251) for i in range(64 * 32))
    k_sc = bytes(((i * 13 + 3) % 251) for i in range(4 * 1 * 4))
    dense_gate_raw = bytes(((i * 41) % 251) for i in range(64 * 32 * 2))
    dense_gu_raw = bytes(((i * 43 + 5) % 251) for i in range(128 * 32 * 2))  # BF16 [2*64, 32]
    router_w_raw = bytes(((i * 47) % 251) for i in range(16 * 32 * 4))
    router_b_raw = bytes(((i * 53) % 251) for i in range(16 * 4))

    write_synthetic_safetensors(
        gqa_dir / "model-00001-of-00001.safetensors",
        {
            "model.layers.0.self_attn.k_proj.weight": ("F8_E4M3FNUZ", [64, 32], k_raw),
            "model.layers.0.self_attn.k_proj.weight_scale_inv": ("F32", [4, 1], k_sc),
            "model.layers.0.self_attn.v_proj.weight": ("F8_E4M3FNUZ", [64, 32], v_raw),
            "model.layers.0.mlp.gate_proj.weight": ("BF16", [64, 32], dense_gate_raw),
            "model.layers.0.mlp.gate_up_proj.weight": ("BF16", [128, 32], dense_gu_raw),
            "model.layers.3.mlp.gate.weight": ("F32", [16, 32], router_w_raw),
            "model.layers.3.mlp.gate.e_score_correction_bias": ("F32", [16], router_b_raw),
        },
    )
    (gqa_dir / "config.json").write_text(
        json.dumps({
            "model_type": "minimax_m3_vl", "hidden_size": 32, "num_hidden_layers": 4,
            "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 16,
        }),
        encoding="utf-8",
    )
    gqa_spec_path = work_dir / "gqa_tp8_spec.json"
    gqa_spec_path.write_text(
        json.dumps({
            "model_id": "synthetic-gqa-tp8",
            "dimensions": {
                "attention": {"num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 16},
                "engram_host_prefetch": {"enabled": True, "host_table_file": "engram_host_table.bin"},
            },
            "sharding": {
                "ep_mode": "ep_local_experts",
                "rules": {
                    "column_parallel": ["q_proj", "k_proj", "v_proj", "gate_proj", "gate_up_proj"],
                    "row_parallel": ["o_proj", "down_proj"],
                    "replicated": ["embed_tokens", "norm", "mlp.gate"],
                    "host_ram_only": ["engram.tables."],
                },
            },
        }),
        encoding="utf-8",
    )
    rc = execute_pack(gqa_dir, out_tp8, tp=8, spec_path=str(gqa_spec_path), jobs=4, extra_engram_patterns=[], ep=None)
    _require(rc == 0, 'rc == 0')
    gqa_manifest = json.loads((out_tp8 / "manifest.json").read_text(encoding="utf-8"))
    _require(gqa_manifest["ep"] is True and gqa_manifest["engram"]["enabled"] is False, 'gqa_manifest["ep"] is True and gqa_manifest["engram"]["enabled"] is False')
    _require(not (out_tp8 / "engram_host_table.bin").exists(), 'not (out_tp8 / "engram_host_table.bin").exists()')

    kv_head_bytes = 16 * 32
    gu_row_b = 32 * 2  # BF16
    for r in range(8):
        verify_bnzw_file(out_tp8 / f"rank{r}.bnzw")
        with (out_tp8 / f"rank{r}.bnzw").open("rb") as f:
            hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            f.seek(hdr[7])
            toc = json.loads(f.read(hdr[8]).decode("utf-8"))
            data_off = hdr[9]
            by_name = {t["name"]: t for t in toc["tensors"]}
            kv_idx = r // 2
            ke = by_name["model.layers.0.self_attn.k_proj.weight"]
            _require(ke["shape"] == [16, 32] and ke["shard_mode"] == "kv_rep_shard" and ke["shard_index"] == kv_idx, 'ke["shape"] == [16, 32] and ke["shard_mode"] == "kv_rep_shard" and ke["shard_index"] == kv_idx')
            f.seek(data_off + ke["offset"])
            _require(f.read(ke["nbytes"]) == k_raw[kv_idx * kv_head_bytes : (kv_idx + 1) * kv_head_bytes], 'f.read(ke["nbytes"]) == k_raw[kv_idx * kv_head_bytes : (kv_idx + 1) * kv_head_bytes]')

            # P0-9: 2D dense gate_up_proj [128, 32] -> rank r gets [gate_r(8 rows) | up_r(8 rows)]!
            gup = by_name["model.layers.0.mlp.gate_up_proj.weight"]
            _require(gup["shape"] == [16, 32] and gup["shard_mode"] == "fused2" and gup["shard_axis"] == 0, gup)
            f.seek(data_off + gup["offset"])
            got_gup = f.read(gup["nbytes"])
            exp_gate = dense_gu_raw[(r * 8) * gu_row_b : ((r + 1) * 8) * gu_row_b]
            exp_up = dense_gu_raw[(64 + r * 8) * gu_row_b : (64 + (r + 1) * 8) * gu_row_b]
            _require(got_gup == exp_gate + exp_up, f"2D fused2 mismatch on rank {r}!")

            _require(by_name["model.layers.3.mlp.gate.weight"]["shard_mode"] == "rep", 'by_name["model.layers.3.mlp.gate.weight"]["shard_mode"] == "rep"')
            _require(by_name["model.layers.3.mlp.gate.e_score_correction_bias"]["shard_mode"] == "rep", 'by_name["model.layers.3.mlp.gate.e_score_correction_bias"]["shard_mode"] == "rep"')

    # ------------------------------------------------------------------
    # 4. P0-10 (1D/3D KDA head sharding) + P1-6 (fused3 GDN in_proj_qkv)
    # ------------------------------------------------------------------
    kda_dir = work_dir / "synthetic_kda_tp4"
    out_kda = work_dir / "packed_kda_tp4"
    kda_dir.mkdir(parents=True, exist_ok=True)
    # nh=8, hd=4 -> nh*hd=32, H=16
    write_synthetic_safetensors(
        kda_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.layers.0.self_attn.q_conv1d.weight": ("BF16", [32, 1, 4], bytes(range(32 * 4 * 2))[:32 * 4 * 2] if False else bytes((i % 251) for i in range(32 * 1 * 4 * 2))),
            "model.language_model.layers.0.self_attn.k_conv1d.weight": ("BF16", [32, 1, 4], bytes(((i + 3) % 251) for i in range(32 * 1 * 4 * 2))),
            "model.language_model.layers.0.self_attn.v_conv1d.weight": ("BF16", [32, 1, 4], bytes(((i + 7) % 251) for i in range(32 * 1 * 4 * 2))),
            "model.language_model.layers.0.self_attn.A_log": ("F32", [8], bytes(((i * 3) % 251) for i in range(8 * 4))),
            "model.language_model.layers.0.self_attn.dt_bias": ("BF16", [32], bytes(((i * 5) % 251) for i in range(32 * 2))),
            "model.language_model.layers.0.self_attn.b_proj.weight": ("BF16", [8, 16], bytes(((i * 7) % 251) for i in range(8 * 16 * 2))),
            "model.language_model.layers.0.self_attn.f_b_proj.weight": ("BF16", [32, 8], bytes(((i * 11) % 251) for i in range(32 * 8 * 2))),
            "model.language_model.layers.0.self_attn.g_b_proj.weight": ("BF16", [32, 8], bytes(((i * 13) % 251) for i in range(32 * 8 * 2))),
            "model.language_model.layers.0.self_attn.f_a_proj.weight": ("BF16", [8, 16], bytes(8 * 16 * 2)),
            "model.language_model.layers.0.self_attn.o_norm.weight": ("BF16", [4], bytes(4 * 2)),
            "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight": ("BF16", [16, 16], bytes(16 * 16 * 2)),
        },
    )
    kda_spec = work_dir / "kda_spec.json"
    kda_spec.write_text(
        json.dumps({
            "model_id": "synth-kda",
            "dimensions": {
                "attention": {"num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 4},
                "recurrent": {"enabled": True, "kind": "KDA", "num_heads": 8, "head_dim": 4},
            },
            "sharding": {
                "rules": {
                    "column_parallel": [
                        "q_proj", "k_proj", "v_proj", "b_proj", "f_b_proj", "g_b_proj",
                        "q_conv1d", "k_conv1d", "v_conv1d", "A_log", "dt_bias",
                    ],
                    "row_parallel": ["o_proj"],
                    # Intentionally keep generic "conv1d" in replicated to prove column_parallel overrides it!
                    "replicated": ["conv1d", "f_a_proj", "g_a_proj", "o_norm", "indexer."],
                }
            },
        }),
        encoding="utf-8",
    )
    _require(execute_pack(kda_dir, out_kda, tp=4, spec_path=str(kda_spec), jobs=2, extra_engram_patterns=[]) == 0, 'execute_pack(kda_dir, out_kda, tp=4, spec_path=str(kda_spec), jobs=2, extra_engram_patterns=[...')
    with (out_kda / "rank0.bnzw").open("rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        f.seek(hdr[7])
        by_name = {t["name"]: t for t in json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]}
        q, k, v = (by_name[f"model.language_model.layers.0.self_attn.{key}_conv1d.weight"]
                   for key in "qkv")
        _require(k["offset"] - q["offset"] == v["offset"] - k["offset"] == align_up(q["nbytes"], ALIGN),
                 "fused recurrence requires equal positive Q/K/V strides")
        _require(by_name["model.language_model.layers.0.self_attn.q_conv1d.weight"]["shape"] == [8, 1, 4], 'by_name["model.language_model.layers.0.self_attn.q_conv1d.weight"]["shape"] == [8, 1, 4]')
        _require(by_name["model.language_model.layers.0.self_attn.k_conv1d.weight"]["shape"] == [8, 1, 4], 'by_name["model.language_model.layers.0.self_attn.k_conv1d.weight"]["shape"] == [8, 1, 4]')
        _require(by_name["model.language_model.layers.0.self_attn.v_conv1d.weight"]["shape"] == [8, 1, 4], 'by_name["model.language_model.layers.0.self_attn.v_conv1d.weight"]["shape"] == [8, 1, 4]')
        _require(by_name["model.language_model.layers.0.self_attn.A_log"]["shape"] == [2], 'by_name["model.language_model.layers.0.self_attn.A_log"]["shape"] == [2]')
        _require(by_name["model.language_model.layers.0.self_attn.dt_bias"]["shape"] == [8], 'by_name["model.language_model.layers.0.self_attn.dt_bias"]["shape"] == [8]')
        _require(by_name["model.language_model.layers.0.self_attn.b_proj.weight"]["shape"] == [2, 16], 'by_name["model.language_model.layers.0.self_attn.b_proj.weight"]["shape"] == [2, 16]')
        _require(by_name["model.language_model.layers.0.self_attn.f_b_proj.weight"]["shape"] == [8, 8], 'by_name["model.language_model.layers.0.self_attn.f_b_proj.weight"]["shape"] == [8, 8]')
        _require(by_name["model.language_model.layers.0.self_attn.g_b_proj.weight"]["shape"] == [8, 8], 'by_name["model.language_model.layers.0.self_attn.g_b_proj.weight"]["shape"] == [8, 8]')
        # Protective replicated rules MUST remain replicated (incl. indexer.index_qk_proj containing "k_proj"!)
        _require(by_name["model.language_model.layers.0.self_attn.f_a_proj.weight"]["shard_mode"] == "rep", 'by_name["model.language_model.layers.0.self_attn.f_a_proj.weight"]["shard_mode"] == "rep"')
        _require(by_name["model.language_model.layers.0.self_attn.o_norm.weight"]["shard_mode"] == "rep", 'by_name["model.language_model.layers.0.self_attn.o_norm.weight"]["shard_mode"] == "rep"')
        _require(by_name["model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"]["shard_mode"] == "rep", 'by_name["model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"]["shard_mode"]...')

    # P1-6: fused3 GDN `in_proj_qkv` `[Q=32 | K=32 | V=64] x H=16` at TP2
    gdn_dir = work_dir / "synthetic_gdn_tp2"
    out_gdn = work_dir / "packed_gdn_tp2"
    gdn_dir.mkdir(parents=True, exist_ok=True)
    gdn_qkv_raw = bytes(((i * 29 + 3) % 251) for i in range(128 * 16))      # F8_E4M3 [128, 16]
    gdn_qkv_sc = bytes(((i * 7 + 1) % 251) for i in range(8 * 1 * 4))      # F32 [8, 1] (blk=16: Q=2, K=2, V=4)
    write_synthetic_safetensors(
        gdn_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("F8_E4M3", [128, 16], gdn_qkv_raw),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv": ("F32", [8, 1], gdn_qkv_sc),
        },
    )
    gdn_spec = work_dir / "gdn_spec.json"
    gdn_spec.write_text(
        json.dumps({
            "model_id": "synth-gdn",
            "dimensions": {
                "recurrent": {
                    "enabled": True, "kind": "GDN",
                    "num_key_heads": 4, "num_heads": 8, "head_dim": 8, "value_head_dim": 8,
                },
            },
            "sharding": {"rules": {"column_parallel": ["in_proj_qkv"], "row_parallel": ["out_proj"], "replicated": []}},
        }),
        encoding="utf-8",
    )
    _require(execute_pack(gdn_dir, out_gdn, tp=2, spec_path=str(gdn_spec), jobs=2, extra_engram_patterns=[]) == 0, 'execute_pack(gdn_dir, out_gdn, tp=2, spec_path=str(gdn_spec), jobs=2, extra_engram_patterns=[...')
    for r in range(2):
        verify_bnzw_file(out_gdn / f"rank{r}.bnzw")
        with (out_gdn / f"rank{r}.bnzw").open("rb") as f:
            hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            f.seek(hdr[7])
            by_name = {t["name"]: t for t in json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]}
            qe = by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
            _require(qe["shard_mode"] == "fused3" and qe["shape"] == [64, 16] and qe["fused_splits"] == [16, 16, 32], qe)
            f.seek(hdr[9] + qe["offset"])
            got = f.read(qe["nbytes"])
            exp_q = gdn_qkv_raw[(0 + r * 16) * 16 : (0 + (r + 1) * 16) * 16]
            exp_k = gdn_qkv_raw[(32 + r * 16) * 16 : (32 + (r + 1) * 16) * 16]
            exp_v = gdn_qkv_raw[(64 + r * 32) * 16 : (64 + (r + 1) * 32) * 16]
            _require(got == exp_q + exp_k + exp_v, f"fused3 rank {r} mismatch!")

            qse = by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv"]
            _require(qse["shard_mode"] == "fused3" and qse["shape"] == [4, 1] and qse["fused_splits"] == [1, 1, 2], qse)
            f.seek(hdr[9] + qse["offset"])
            got_sc = f.read(qse["nbytes"])
            exp_sc = (
                gdn_qkv_sc[(0 + r) * 4 : (0 + r + 1) * 4]
                + gdn_qkv_sc[(2 + r) * 4 : (2 + r + 1) * 4]
                + gdn_qkv_sc[(4 + r * 2) * 4 : (4 + (r + 1) * 2) * 4]
            )
            _require(got_sc == exp_sc, f"fused3 scale rank {r} mismatch!")

    # ------------------------------------------------------------------
    # 5. Negative guards: P1-4 block-scale alignment & P1-5 head-split divisibility & unknown dtype
    # ------------------------------------------------------------------
    # P1-4a: Odd scale axis [2, 3] at TP2 -> MUST raise ValueError!
    p_default = ShardingPolicy(None)
    try:
        build_sharding_plan(
            [
                {"name": "model.layers.0.self_attn.o_proj.weight", "shape": [8, 16], "dtype": "F8_E4M3", "src_nbytes": 128, "file": Path("x"), "src_offset": 0},
                {"name": "model.layers.0.self_attn.o_proj.weight_scale_inv", "shape": [2, 3], "dtype": "F32", "src_nbytes": 24, "file": Path("x"), "src_offset": 0},
            ],
            p_default, world_size=2,
        )
        raise AssertionError("Expected ValueError for misaligned [2, 3] block scale!")
    except ValueError:
        pass

    # P1-4b: Classic N=1000, scale=8, [128,128] block scale at TP4 (w_per=250 not multiple of 128!) -> MUST raise!
    p_blk128 = ShardingPolicy({"dimensions": {"ffn": {"moe": {"weight_block_size": [128, 128]}}}})
    try:
        build_sharding_plan(
            [
                {"name": "model.layers.0.mlp.gate_proj.weight", "shape": [1000, 1024], "dtype": "F8_E4M3", "src_nbytes": 1000 * 1024, "file": Path("x"), "src_offset": 0},
                {"name": "model.layers.0.mlp.gate_proj.weight_scale_inv", "shape": [8, 8], "dtype": "F32", "src_nbytes": 256, "file": Path("x"), "src_offset": 0},
            ],
            p_blk128, world_size=4,
        )
        raise AssertionError("Expected ValueError for N=1000 [128,128] block scale at TP4!")
    except ValueError:
        pass

    # P1-5: kv_heads=6 at TP4 (mid-head split!) and kv_heads=3 at TP4 (uneven replication!) -> MUST raise!
    for bad_kv in (6, 3):
        p_bad_kv = ShardingPolicy({"dimensions": {"attention": {"num_attention_heads": 16, "num_key_value_heads": bad_kv, "head_dim": 16}}})
        try:
            p_bad_kv.classify("model.layers.0.self_attn.k_proj.weight", [bad_kv * 16, 32], world_size=4)
            raise AssertionError(f"Expected ValueError for num_kv_heads={bad_kv} at TP4!")
        except ValueError:
            pass

    try:
        dtype_bytes("FP4_UNKNOWN_TEST")
        raise AssertionError("Expected ValueError for unknown dtype")
    except ValueError:
        pass

    # ------------------------------------------------------------------
    # 6. Fast-Pack Upgrades:
    #    (6a) Exact ÷2 OCP E4M3FN -> Gaudi 2 IEEE FP8_143 bit math + LUT exhaustive check
    #    (6b) `--ocp-to-g2-fp8` + `--pretranspose-moe-n-fast` + `--upcast-gdn-params`
    #         + `--quant-dense-fp8` (with and without `--quant-lm-head`)
    #    (6c) Asymmetric GDN TP1 (unchanged rep) / TP2 / TP4 `[Q_r|K_r|V_r]` on BOTH
    #         `linear_attn.in_proj_qkv.weight` AND `linear_attn.conv1d.weight`
    # ------------------------------------------------------------------
    np = _require_numpy()
    ocp_tbl = build_fp8_e4m3_to_f32_table(gaudi2_ieee=False)
    g2_tbl = build_fp8_e4m3_to_f32_table(gaudi2_ieee=True)
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x00] == 0x00, "+0.0 must stay 0x00")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x80] == 0x80, "-0.0 must stay 0x80")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x7F] == 0x7F, "+NaN must map to 0x7F")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0xFF] == 0x7F, "-NaN must map to canonical 0x7F")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x7E] == 0x76 and g2_tbl[0x76] == 224.0, "448 -> 224 failed")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0xFE] == 0xF6 and g2_tbl[0xF6] == -224.0, "-448 -> -224 failed")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x0F] == 0x08, "e=1,m=7 (15/2=7.5) RHNE must tie-to-even 8 (e=1,m=0)")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x09] == 0x04, "e=1,m=1 (9/2=4.5) RHNE must tie-to-even 4")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x01] == 0x00, "e=0,m=1 (0.5) RHNE must tie-to-even 0")
    _require(OCP_E4M3_DIV2_LUT_BYTES[0x81] == 0x80, "-subnormal m=1 must preserve -0.0 sign")
    max_norm_abs = 0.0
    max_norm_rel = 0.0
    max_sub_abs = 0.0
    for b in range(256):
        e = (b >> 3) & 0x0F
        m = b & 0x07
        out_b = OCP_E4M3_DIV2_LUT_BYTES[b]
        if e == 15 and m == 7:
            _require(out_b == 0x7F, 'out_b == 0x7F')
            continue
        _require((out_b & 0x78) != 0x78, f"byte 0x{b:02x} shifted to invalid G2 exp==15 byte 0x{out_b:02x}")
        expected_v = ocp_tbl[b] * 0.5
        got_v = g2_tbl[out_b]
        _require(math.isfinite(got_v), f"byte 0x{b:02x} -> 0x{out_b:02x} not finite in G2 fp8_143")
        err = abs(got_v - expected_v)
        if e >= 2:
            max_norm_abs = max(max_norm_abs, err)
            max_norm_rel = max(max_norm_rel, err / abs(expected_v))
            _require(got_v == expected_v, f"Normal e>=2 rounding loss at 0x{b:02x}: {got_v} != {expected_v}")
        else:
            max_sub_abs = max(max_sub_abs, err)
            _require(err <= (2.0 ** -10) + 1e-12, f"e<=1 RHNE err too big at 0x{b:02x}: {err}")
    _require(max_norm_abs == 0.0 and max_norm_rel == 0.0, 'max_norm_abs == 0.0 and max_norm_rel == 0.0')
    # Exhaustively verify zero-carry SWAR uint64 detector across all 256 byte codes (incl. 0x7F/0xFF NaN!).
    for b in range(256):
        blk_test = np.full((8, 8), b, dtype=np.uint8)
        got_m, got_nan = _swar_block_exp15_mask(np, blk_test, 1, 1, 8, 8)
        got_hit = bool(got_m[0, 0])
        exp_hit = (0x78 <= (b & 0x7F) <= 0x7E)
        exp_nan = ((b & 0x7F) == 0x7F)
        _require(got_hit == exp_hit and got_nan == exp_nan, f"SWAR detector mismatch at byte 0x{b:02x}: got=({got_hit},{got_nan}), exp=({exp_hit},{exp_nan})")
    # Also test majority-shifted branch (cnt*2 >= blks_per_e, 1 unshifted block with 0xFF preserved bit-identical!).
    maj_w = np.full((256, 256), 0x7E, dtype=np.uint8)
    maj_w[0, 0] = 0xFF        # NaN in shifted block (0,0) -> canonicalized to 0x7F
    maj_w[128:, 128:] = 0x38  # unshifted block (1,1)
    maj_w[128, 128] = 0xFF    # NaN in unshifted block (1,1) -> stays 0xFF bit-identical!
    maj_s = np.ones((2, 2), dtype=np.dtype("<f4"))
    mw_out, ms_out, m_st = shift_ocp_e4m3_blocks_to_g2(maj_w, maj_s, configured_blk=128)
    _require(m_st["shifted_blocks"] == 3 and m_st["nan_bytes_canonicalized"] == 1, 'm_st["shifted_blocks"] == 3 and m_st["nan_bytes_canonicalized"] == 1')
    _require(mw_out[0, 0] == 0x7F and mw_out[0, 1] == 0x76, 'mw_out[0, 0] == 0x7F and mw_out[0, 1] == 0x76')
    _require(np.array_equal(mw_out[128:, 128:], maj_w[128:, 128:]) and mw_out[128, 128] == 0xFF, 'np.array_equal(mw_out[128:, 128:], maj_w[128:, 128:]) and mw_out[128, 128] == 0xFF')
    _require(np.array_equal(ms_out, np.array([[2.0, 2.0], [2.0, 1.0]], dtype=np.dtype("<f4"))), 'np.array_equal(ms_out, np.array([[2.0, 2.0], [2.0, 1.0]], dtype=np.dtype("<f4")))')
    print(
        f"SELF_TEST_OCP_LUT_EXACT max_norm_abs={max_norm_abs:.1e} "
        f"max_norm_rel={max_norm_rel:.1e} max_sub_abs={max_sub_abs:.7f} (<=2^-10)"
    )

    # Build synthetic Qwen4-style checkpoint with [256, 256] FP8 routed experts (4 blocks of [128,128]),
    # BF16 dense projections, protected never-quantize tensors, conv1d [256, 1, 4], and asymmetric GDN!
    rng = np.random.default_rng(42)

    def _f32_to_bf16_bytes(arr_f32: Any) -> bytes:
        u32 = np.asarray(arr_f32, dtype=np.dtype("<f4")).view(np.dtype("<u4"))
        lsb = (u32 >> np.uint32(16)) & np.uint32(1)
        rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
        return np.ascontiguousarray(rounded.astype(np.dtype("<u2"))).tobytes()

    # Expert 0 gate_proj/up_proj [512, 256] (8 blocks of [128,128], non-square -> verifies shape swap!)
    # and down_proj [256, 512] (cleanly divisible by TP4 * 128 = 512, matching real Qwen4 moe_inter=512!):
    #   block (0,0): contains OCP exp==15 finite bytes [0x78..0x7E, 0xF8..0xFE], -0.0, +0.0, 0x7F, 0xFF -> SHIFTED!
    #   block (0,1), (1,0), etc.: strictly <= 0x77 (no exp==15) -> MUST STAY 100% BIT-IDENTICAL!
    #   block (3,1): contains 0xFE (-448.0) -> SHIFTED!
    e0_gate = rng.integers(0, 0x78, size=(512, 256), dtype=np.uint8)
    e0_gate |= (rng.integers(0, 2, size=(512, 256), dtype=np.uint8) << np.uint8(7))
    special_bytes = [0x78, 0x79, 0x7A, 0x7B, 0x7C, 0x7D, 0x7E, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFE, 0x00, 0x80, 0x7F, 0xFF]
    for i, sb in enumerate(special_bytes):
        e0_gate[0, i] = np.uint8(sb)
    e0_gate[450, 200] = np.uint8(0xFE)
    e0_gate_sc = np.array(
        [[0.25, 0.5], [0.75, 1.0], [0.125, 0.375], [0.625, 1.25]],
        dtype=np.dtype("<f4"),
    )

    e0_up = rng.integers(0, 0x70, size=(512, 256), dtype=np.uint8)  # 0 exp==15 bytes -> untouched!
    e0_up_sc = np.full((4, 2), 0.2, dtype=np.dtype("<f4"))
    e0_dn = rng.integers(0, 0x70, size=(256, 512), dtype=np.uint8)
    e0_dn[10, 10] = np.uint8(0x7E)  # 1 shifted block (0,0)
    e0_dn_sc = np.full((2, 4), 0.5, dtype=np.dtype("<f4"))

    # Non-multiple-of-128 edge-block test for `shift_ocp_e4m3_blocks_to_g2` directly:
    edge_w = np.full((150, 140), 0x38, dtype=np.uint8)  # 1.0 in fp8_143
    edge_w[145, 135] = np.uint8(0x7C)  # +384.0 in bottom-right partial block (1,1)
    edge_s = np.ones((2, 2), dtype=np.dtype("<f4"))
    ew_out, es_out, e_st = shift_ocp_e4m3_blocks_to_g2(edge_w, edge_s, configured_blk=128)
    _require(e_st["shifted_blocks"] == 1 and e_st["remaining_finite_exp15_bytes"] == 0, 'e_st["shifted_blocks"] == 1 and e_st["remaining_finite_exp15_bytes"] == 0')
    _require(es_out[0, 0] == 1.0 and es_out[0, 1] == 1.0 and es_out[1, 0] == 1.0 and es_out[1, 1] == 2.0, 'es_out[0, 0] == 1.0 and es_out[0, 1] == 1.0 and es_out[1, 0] == 1.0 and es_out[1, 1] == 2.0')
    _require(ew_out[145, 135] == 0x74 and ew_out[0, 0] == 0x38, 'ew_out[145, 135] == 0x74 and ew_out[0, 0] == 0x38')

    # BF16 dense projections (eligible) + protected tensors (must NEVER be quantized)
    # Qwen4-scaled asymmetric GDN: nkh=4, nvh=8, khd=128, vhd=128 -> Q=512, K=512, V=1024 -> total 2048!
    qkv_f32 = (rng.standard_normal((2048, 256)) * 0.05).astype(np.float32)
    out_p_f32 = (rng.standard_normal((256, 1024)) * 0.05).astype(np.float32)
    q_proj_f32 = (rng.standard_normal((256, 256)) * 0.04).astype(np.float32)
    sh_gate_f32 = (rng.standard_normal((256, 256)) * 0.06).astype(np.float32)
    mix_dn_f32 = (rng.standard_normal((128, 256)) * 0.05).astype(np.float32)
    lm_head_f32 = (rng.standard_normal((256, 256)) * 0.03).astype(np.float32)
    embed_f32 = (rng.standard_normal((256, 256)) * 0.03).astype(np.float32)
    in_proj_a_f32 = (rng.standard_normal((8, 256)) * 0.1).astype(np.float32)
    in_proj_b_f32 = (rng.standard_normal((8, 256)) * 0.1).astype(np.float32)
    blk_inj_f32 = (rng.standard_normal((4, 256)) * 0.1).astype(np.float32)
    sh_egate_f32 = (rng.standard_normal((1, 256)) * 0.1).astype(np.float32)
    router_bf16_f32 = (rng.standard_normal((128, 256)) * 0.1).astype(np.float32)
    norm_bf16_f32 = (rng.standard_normal((256,)) * 0.05).astype(np.float32)
    conv1d_u16 = rng.integers(0, 65535, size=(2048, 1, 4), dtype=np.dtype("<u2"))
    conv1d_2d_u16 = rng.integers(0, 65535, size=(128, 4), dtype=np.dtype("<u2"))
    a_log_f32 = np.array([-1.0, -2.0, -0.5, -1.5, -0.25, -0.75, -1.25, -2.5], dtype=np.dtype("<f4"))
    dt_bias_f32 = np.array([0.5, -0.25, 1.0, 0.125, -0.5, 0.75, 0.25, -1.0], dtype=np.float32)

    fp_dir = work_dir / "synthetic_fastpack"
    fp_dir.mkdir(parents=True, exist_ok=True)
    write_synthetic_safetensors(
        fp_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.embed_tokens.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(embed_f32)),
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight": ("BF16", [256], _f32_to_bf16_bytes(norm_bf16_f32)),
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight": ("BF16", [128, 256], _f32_to_bf16_bytes(mix_dn_f32)),
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight": ("BF16", [4, 256], _f32_to_bf16_bytes(blk_inj_f32)),
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [2048, 256], _f32_to_bf16_bytes(qkv_f32)),
            "model.language_model.layers.0.linear_attn.in_proj_a.weight": ("BF16", [8, 256], _f32_to_bf16_bytes(in_proj_a_f32)),
            "model.language_model.layers.0.linear_attn.in_proj_b.weight": ("BF16", [8, 256], _f32_to_bf16_bytes(in_proj_b_f32)),
            "model.language_model.layers.0.linear_attn.out_proj.weight": ("BF16", [256, 1024], _f32_to_bf16_bytes(out_p_f32)),
            "model.language_model.layers.0.linear_attn.conv1d.weight": ("BF16", [2048, 1, 4], conv1d_u16.tobytes()),
            "model.language_model.layers.1.ple.conv1d.weight": ("BF16", [128, 4], conv1d_2d_u16.tobytes()),
            "model.language_model.layers.0.linear_attn.A_log": ("F32", [8], a_log_f32.tobytes()),
            "model.language_model.layers.0.linear_attn.dt_bias": ("BF16", [8], _f32_to_bf16_bytes(dt_bias_f32)),
            "model.language_model.layers.3.self_attn.q_proj.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(q_proj_f32)),
            "model.language_model.layers.0.mlp.gate.weight": ("BF16", [128, 256], _f32_to_bf16_bytes(router_bf16_f32)),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(sh_gate_f32)),
            "model.language_model.layers.0.mlp.shared_expert_gate.weight": ("BF16", [1, 256], _f32_to_bf16_bytes(sh_egate_f32)),
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight": ("F8_E4M3", [256, 512], e0_dn.tobytes()),
            "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv": ("F32", [2, 4], e0_dn_sc.tobytes()),
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": ("F8_E4M3", [512, 256], e0_gate.tobytes()),
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv": ("F32", [4, 2], e0_gate_sc.tobytes()),
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight": ("F8_E4M3", [512, 256], e0_up.tobytes()),
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale_inv": ("F32", [4, 2], e0_up_sc.tobytes()),
            "lm_head.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(lm_head_f32)),
        },
    )
    (fp_dir / "config.json").write_text(
        json.dumps({
            "model_type": "qwen4_moe",
            "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]},
            "text_config": {
                "model_type": "qwen4_moe_text",
                "hidden_size": 256,
                "num_hidden_layers": 4,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 32,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_key_head_dim": 128,
                "linear_value_head_dim": 128,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            },
        }),
        encoding="utf-8",
    )

    # 6b: Pack TP1 with ALL fast-pack flags enabled (default quant_lm_head=False first).
    out_fp_tp1 = work_dir / "packed_fastpack_tp1"
    _require(execute_pack(
        fp_dir, out_fp_tp1, tp=1, spec_path="", jobs=2, extra_engram_patterns=[],
        ocp_to_g2_fp8=True, pretranspose_moe_n_fast=True, quant_dense_fp8=True,
        quant_lm_head=False, upcast_gdn_params=True,
    ) == 0, 'execute_pack( fp_dir, out_fp_tp1, tp=1, spec_path="", jobs=2, extra_engram_patterns=[], ocp_t...')
    rep_fp1 = verify_bnzw_file(out_fp_tp1 / "rank0.bnzw")
    _require(rep_fp1["crc32_mode"] == "full", 'rep_fp1["crc32_mode"] == "full"')
    m_fp1 = json.loads((out_fp_tp1 / "manifest.json").read_text(encoding="utf-8"))
    _require(m_fp1["fp8_format"] == "gaudi2_ieee_143", 'm_fp1["fp8_format"] == "gaudi2_ieee_143"')
    _require(m_fp1["ocp_to_g2_fp8"]["shifted_blocks"] == 3, m_fp1["ocp_to_g2_fp8"])  # 2 in gate + 1 in down
    _require(m_fp1["ocp_to_g2_fp8"]["total_blocks"] == 24, 'm_fp1["ocp_to_g2_fp8"]["total_blocks"] == 24')
    _require(m_fp1["ocp_to_g2_fp8"]["remaining_finite_exp15_bytes"] == 0, 'm_fp1["ocp_to_g2_fp8"]["remaining_finite_exp15_bytes"] == 0')
    _require(m_fp1["ocp_to_g2_fp8"]["nan_bytes_canonicalized"] == 1, 'm_fp1["ocp_to_g2_fp8"]["nan_bytes_canonicalized"] == 1')
    _require(m_fp1["moe_layout"] == "n_fastest", 'm_fp1["moe_layout"] == "n_fastest"')
    _require(m_fp1["scales_grouped_after_weights"] is True, 'm_fp1["scales_grouped_after_weights"] is True')
    _require(m_fp1["conv1d_channel_fastest"] is True, 'm_fp1["conv1d_channel_fastest"] is True')
    _require(m_fp1["gdn_params_upcast_f32"] is True, 'm_fp1["gdn_params_upcast_f32"] is True')
    _require(m_fp1["pretranspose_summary"]["rank0_gate_up_zero_gap_pairs"] == 1, 'm_fp1["pretranspose_summary"]["rank0_gate_up_zero_gap_pairs"] == 1')
    q_info = m_fp1["quant_dense_fp8"]
    _require(q_info["tensor_count"] == 5, q_info["quantized_tensors"])
    _require(q_info["worst_block_cosine"] > 0.999, q_info)
    _require("lm_head.weight" not in q_info["quantized_tensors"], '"lm_head.weight" not in q_info["quantized_tensors"]')

    with (out_fp_tp1 / "rank0.bnzw").open("rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        f.seek(hdr[7])
        toc = json.loads(f.read(hdr[8]).decode("utf-8"))
        doff = hdr[9]
        tlist = toc["tensors"]
        by_name = {t["name"]: t for t in tlist}

        # Verify ALL scale tensors are grouped STRICTLY after ALL weight tensors!
        seen_scale = False
        for te in tlist:
            if is_fp8_scale_tensor(te["name"]):
                seen_scale = True
            else:
                _require(not seen_scale, f"Weight tensor {te['name']} appeared after a scale tensor!")

        # Verify 0-gap contiguous `[gate_proj.weight; up_proj.weight]` + non-square `[512,256]->[256,512]` transpose!
        ge = by_name["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]
        ue = by_name["model.language_model.layers.0.mlp.experts.0.up_proj.weight"]
        de = by_name["model.language_model.layers.0.mlp.experts.0.down_proj.weight"]
        _require(ue["offset"] == ge["offset"] + ge["nbytes"], f"Expected 0 gap between gate and up, got {ue['offset'] - (ge['offset'] + ge['nbytes'])}")
        _require(ge["layout"] == "n_fastest" and ge["shape"] == [256, 512], 'ge["layout"] == "n_fastest" and ge["shape"] == [256, 512]')
        _require(ue["layout"] == "n_fastest" and ue["shape"] == [256, 512], 'ue["layout"] == "n_fastest" and ue["shape"] == [256, 512]')
        _require(de["layout"] == "n_fastest" and de["shape"] == [512, 256], 'de["layout"] == "n_fastest" and de["shape"] == [512, 256]')

        # Verify transposed shifted gate_proj bytes + unshifted blocks bit-identical + transposed scales!
        f.seek(doff + ge["offset"])
        got_gate_t = np.frombuffer(f.read(ge["nbytes"]), dtype=np.uint8).reshape(256, 512)
        got_gate = got_gate_t.T  # Undo N-fastest transpose -> original [N=512, K=256] coords
        rem_mag = got_gate & np.uint8(0x7F)
        _require(int(((rem_mag >= 0x78) & (rem_mag <= 0x7E)).sum()) == 0, 'int(((rem_mag >= 0x78) & (rem_mag <= 0x7E)).sum()) == 0')
        # Unshifted blocks (0,1), (1,0), (1,1), (2,0), (2,1), (3,0) MUST be 100% bit-identical!
        _require(np.array_equal(got_gate[:128, 128:], e0_gate[:128, 128:]), 'np.array_equal(got_gate[:128, 128:], e0_gate[:128, 128:])')
        _require(np.array_equal(got_gate[128:384, :], e0_gate[128:384, :]), 'np.array_equal(got_gate[128:384, :], e0_gate[128:384, :])')
        _require(np.array_equal(got_gate[384:, :128], e0_gate[384:, :128]), 'np.array_equal(got_gate[384:, :128], e0_gate[384:, :128])')
        # Shifted block (0,0) special bytes: 0x7E->0x76, 0xFE->0xF6, 0x00->0x00, 0x80->0x80, 0x7F->0x7F, 0xFF->0x7F
        _require(got_gate[0, 6] == 0x76 and got_gate[0, 13] == 0xF6, 'got_gate[0, 6] == 0x76 and got_gate[0, 13] == 0xF6')
        _require(got_gate[0, 14] == 0x00 and got_gate[0, 15] == 0x80, 'got_gate[0, 14] == 0x00 and got_gate[0, 15] == 0x80')
        _require(got_gate[0, 16] == 0x7F and got_gate[0, 17] == 0x7F, 'got_gate[0, 16] == 0x7F and got_gate[0, 17] == 0x7F')
        _require(got_gate[450, 200] == 0xF6, 'got_gate[450, 200] == 0xF6')

        gse = by_name["model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"]
        _require(gse["layout"] == "n_fastest" and gse["shape"] == [2, 4], 'gse["layout"] == "n_fastest" and gse["shape"] == [2, 4]')
        f.seek(doff + gse["offset"])
        got_gsc_t = np.frombuffer(f.read(gse["nbytes"]), dtype=np.dtype("<f4")).reshape(2, 4)
        exp_gsc = e0_gate_sc.copy()
        exp_gsc[0, 0] *= 2.0
        exp_gsc[3, 1] *= 2.0
        _require(np.array_equal(got_gsc_t, exp_gsc.T), f"Scale transpose/shift mismatch: {got_gsc_t} vs {exp_gsc.T}")

        # Verify conv1d `[2048,1,4]->[4,2048]` and `[128,4]->[4,128]` channel-fastest transpose!
        ce = by_name["model.language_model.layers.0.linear_attn.conv1d.weight"]
        _require(ce["shape"] == [4, 2048] and ce["layout"] == "channel_fastest" and ce["shard_mode"] == "rep", 'ce["shape"] == [4, 2048] and ce["layout"] == "channel_fastest" and ce["shard_mode"] == "rep"')
        f.seek(doff + ce["offset"])
        got_conv = np.frombuffer(f.read(ce["nbytes"]), dtype=np.dtype("<u2")).reshape(4, 2048)
        _require(np.array_equal(got_conv, conv1d_u16.reshape(2048, 4).T), 'np.array_equal(got_conv, conv1d_u16.reshape(2048, 4).T)')

        ce2 = by_name["model.language_model.layers.1.ple.conv1d.weight"]
        _require(ce2["shape"] == [4, 128] and ce2["layout"] == "channel_fastest", 'ce2["shape"] == [4, 128] and ce2["layout"] == "channel_fastest"')
        f.seek(doff + ce2["offset"])
        got_conv2 = np.frombuffer(f.read(ce2["nbytes"]), dtype=np.dtype("<u2")).reshape(4, 128)
        _require(np.array_equal(got_conv2, conv1d_2d_u16.T), 'np.array_equal(got_conv2, conv1d_2d_u16.T)')

        # Verify shared_expert stayed untransposed (only routed MoE transposed) & was quantized to FP8_143!
        she = by_name["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"]
        _require(she["dtype"] == "F8_E4M3" and "layout" not in she, 'she["dtype"] == "F8_E4M3" and "layout" not in she')
        _require("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_scale_inv" in by_name, '"model.language_model.layers.0.mlp.shared_expert.gate_proj.weight_scale_inv" in by_name')

        # Verify dt_bias was upcast BF16 -> F32 accurately!
        dbe = by_name["model.language_model.layers.0.linear_attn.dt_bias"]
        _require(dbe["dtype"] == "F32" and dbe["shape"] == [8] and dbe["nbytes"] == 32, 'dbe["dtype"] == "F32" and dbe["shape"] == [8] and dbe["nbytes"] == 32')
        f.seek(doff + dbe["offset"])
        got_db = np.frombuffer(f.read(32), dtype=np.dtype("<f4"))
        _require(np.allclose(got_db, dt_bias_f32, atol=1e-6), 'np.allclose(got_db, dt_bias_f32, atol=1e-6)')

        # Verify protected tensors were NEVER quantized!
        for prot in (
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight",
            "model.language_model.layers.0.linear_attn.in_proj_b.weight",
            "model.language_model.layers.0.mlp.gate.weight",
            "model.language_model.layers.0.mlp.shared_expert_gate.weight",
            "lm_head.weight",
        ):
            _require(by_name[prot]["dtype"] == "BF16", f"Protected tensor {prot} was unexpectedly quantized!")

        # Verify ZERO remaining finite exp==15 bytes in ANY quantized dense tensor!
        for qname in q_info["quantized_tensors"]:
            qe = by_name[qname]
            _require(qe["dtype"] == "F8_E4M3", 'qe["dtype"] == "F8_E4M3"')
            f.seek(doff + qe["offset"])
            qb = np.frombuffer(f.read(qe["nbytes"]), dtype=np.uint8)
            _require(int((((qb & 0x7F) >= 0x78) & ((qb & 0x7F) <= 0x7E)).sum()) == 0, 'int((((qb & 0x7F) >= 0x78) & ((qb & 0x7F) <= 0x7E)).sum()) == 0')

    # Verify `--quant-lm-head` opts in `lm_head.weight`!
    out_fp_lmh = work_dir / "packed_fastpack_tp1_lmh"
    _require(execute_pack(
        fp_dir, out_fp_lmh, tp=1, spec_path="", jobs=2, extra_engram_patterns=[],
        quant_dense_fp8=True, quant_lm_head=True,
    ) == 0, 'execute_pack( fp_dir, out_fp_lmh, tp=1, spec_path="", jobs=2, extra_engram_patterns=[], quant...')
    m_lmh = json.loads((out_fp_lmh / "manifest.json").read_text(encoding="utf-8"))
    _require("lm_head.weight" in m_lmh["quant_dense_fp8"]["quantized_tensors"], '"lm_head.weight" in m_lmh["quant_dense_fp8"]["quantized_tensors"]')
    _require(m_lmh["quant_dense_fp8"]["tensor_count"] == 6, 'm_lmh["quant_dense_fp8"]["tensor_count"] == 6')
    _require(m_lmh.get("scales_grouped_after_weights") is True, 'm_lmh["scales_grouped_after_weights"] is True')
    _require(verify_bnzw_file(out_fp_lmh / "rank0.bnzw")["crc32_mode"] == "full", 'verify_bnzw_file(out_fp_lmh / "rank0.bnzw")["crc32_mode"] == "full"')
    with (out_fp_lmh / "rank0.bnzw").open("rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        f.seek(hdr[7])
        tlist_lmh = json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]
        seen_scale_lmh = False
        for te in tlist_lmh:
            if is_fp8_scale_tensor(te["name"]):
                seen_scale_lmh = True
            else:
                _require(not seen_scale_lmh, f"Weight tensor {te['name']} appeared after scale tensor (quant_dense_fp8 only)!")

    # Regression test (W23-B4): `--quant-dense-fp8` WITHOUT `--pretranspose-moe-n-fast` must NEVER
    # interleave synthetic `*_scale_inv` between contiguous paired weights (`in_proj_qkv`+`in_proj_z`,
    # `shared_expert.gate_proj`+`shared_expert.up_proj`).
    contig_dir = work_dir / "synthetic_contig_pairs"
    contig_dir.mkdir(parents=True, exist_ok=True)
    write_synthetic_safetensors(
        contig_dir / "model-00001-of-00001.safetensors",
        {
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(q_proj_f32)),
            "model.language_model.layers.0.linear_attn.in_proj_z.weight": ("BF16", [128, 256], _f32_to_bf16_bytes(mix_dn_f32)),
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(sh_gate_f32)),
            "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": ("BF16", [256, 256], _f32_to_bf16_bytes(sh_gate_f32)),
        },
    )
    (contig_dir / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "hidden_size": 256}), encoding="utf-8")
    out_contig = work_dir / "packed_contig_pairs_fp8"
    _require(execute_pack(
        contig_dir, out_contig, tp=1, spec_path="", jobs=1, extra_engram_patterns=[],
        quant_dense_fp8=True,
    ) == 0, "execute_pack(contig_dir, quant_dense_fp8=True)")
    _require(verify_bnzw_file(out_contig / "rank0.bnzw")["crc32_mode"] == "full", "verify_bnzw_file(out_contig)")
    with (out_contig / "rank0.bnzw").open("rb") as f:
        hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
        f.seek(hdr[7])
        tlist_c = json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]
        by_c = {t["name"]: t for t in tlist_c}
        seen_sc_c = False
        for te in tlist_c:
            if is_fp8_scale_tensor(te["name"]):
                seen_sc_c = True
            else:
                _require(not seen_sc_c, f"Scale interleaved before weight {te['name']}!")
        qkv_e = by_c["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
        z_e   = by_c["model.language_model.layers.0.linear_attn.in_proj_z.weight"]
        sg_e  = by_c["model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"]
        su_e  = by_c["model.language_model.layers.0.mlp.shared_expert.up_proj.weight"]
        _require(z_e["offset"] == qkv_e["offset"] + qkv_e["nbytes"], "in_proj_qkv + in_proj_z not contiguous!")
        _require(su_e["offset"] == sg_e["offset"] + sg_e["nbytes"], "shared_expert gate_proj + up_proj not contiguous!")

    # 6c: Asymmetric GDN TP2 & TP4 grouped `[Q_r | K_r | V_r]` on BOTH `in_proj_qkv` AND `conv1d`!
    # Also include explicit `"conv1d"` inside spec `replicated` (matching `models/qwen4_35b_a3b.json`!)
    q4_style_spec = work_dir / "q4_gdn_spec.json"
    q4_style_spec.write_text(
        json.dumps({
            "model_id": "synth-q4-gdn",
            "dimensions": {
                "attention": {"num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 32},
                "recurrent": {
                    "enabled": True, "kind": "GDN",
                    "num_key_heads": 4, "num_heads": 8, "head_dim": 128, "value_head_dim": 128,
                },
            },
            "sharding": {
                "rules": {
                    "column_parallel": ["q_proj", "in_proj_qkv", "gate_proj", "up_proj", "lm_head"],
                    "row_parallel": ["o_proj", "out_proj", "down_proj"],
                    "replicated": ["embed_tokens", "norm", "conv1d", "A_log", "dt_bias", "hyper_connection", "mlp.gate", "shared_expert_gate"],
                }
            },
        }),
        encoding="utf-8",
    )
    qkv_bf16_raw = _f32_to_bf16_bytes(qkv_f32)
    qkv_row_b = 256 * 2
    for tp_deg, use_spec in ((2, ""), (4, str(q4_style_spec))):
        out_gtp = work_dir / f"packed_q4_gdn_tp{tp_deg}"
        _require(execute_pack(
            fp_dir, out_gtp, tp=tp_deg, spec_path=use_spec, jobs=2, extra_engram_patterns=[],
        ) == 0, 'execute_pack( fp_dir, out_gtp, tp=tp_deg, spec_path=use_spec, jobs=2, extra_engram_patterns=[...')
        qp = 512 // tp_deg
        kp = 512 // tp_deg
        vp = 1024 // tp_deg
        for r in range(tp_deg):
            verify_bnzw_file(out_gtp / f"rank{r}.bnzw")
            with (out_gtp / f"rank{r}.bnzw").open("rb") as f:
                hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
                f.seek(hdr[7])
                by_name = {t["name"]: t for t in json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]}
                doff = hdr[9]
                qe = by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
                _require(qe["shard_mode"] == "fused3" and qe["shape"] == [2048 // tp_deg, 256], 'qe["shard_mode"] == "fused3" and qe["shape"] == [2048 // tp_deg, 256]')
                _require(qe["fused_splits"] == [qp, kp, vp], qe)
                f.seek(doff + qe["offset"])
                got_qkv = f.read(qe["nbytes"])
                exp_qkv = (
                    qkv_bf16_raw[(0 + r * qp) * qkv_row_b : (0 + (r + 1) * qp) * qkv_row_b]
                    + qkv_bf16_raw[(512 + r * kp) * qkv_row_b : (512 + (r + 1) * kp) * qkv_row_b]
                    + qkv_bf16_raw[(1024 + r * vp) * qkv_row_b : (1024 + (r + 1) * vp) * qkv_row_b]
                )
                _require(got_qkv == exp_qkv, f"GDN TP{tp_deg} in_proj_qkv rank {r} mismatch!")

                ce = by_name["model.language_model.layers.0.linear_attn.conv1d.weight"]
                _require(ce["shard_mode"] == "fused3" and ce["shape"] == [2048 // tp_deg, 1, 4], ce)
                _require(ce["fused_splits"] == [qp, kp, vp], ce)
                f.seek(doff + ce["offset"])
                got_c = np.frombuffer(f.read(ce["nbytes"]), dtype=np.dtype("<u2")).reshape(2048 // tp_deg, 1, 4)
                exp_c = np.concatenate(
                    [
                        conv1d_u16[0 + r * qp : 0 + (r + 1) * qp],
                        conv1d_u16[512 + r * kp : 512 + (r + 1) * kp],
                        conv1d_u16[1024 + r * vp : 1024 + (r + 1) * vp],
                    ],
                    axis=0,
                )
                _require(np.array_equal(got_c, exp_c), f"GDN TP{tp_deg} conv1d rank {r} mismatch!")

                # Non-GDN `ple.conv1d.weight` [128, 4] stays replicated!
                _require(by_name["model.language_model.layers.1.ple.conv1d.weight"]["shard_mode"] == "rep", 'by_name["model.language_model.layers.1.ple.conv1d.weight"]["shard_mode"] == "rep"')

    # Also verify TP2 composition: fused3 conv1d + pretranspose_moe_n_fast -> `[4, 1024]` + `shard_axis=1`!
    out_gtp2_pt = work_dir / "packed_q4_gdn_tp2_pretrans"
    _require(execute_pack(
        fp_dir, out_gtp2_pt, tp=2, spec_path=str(q4_style_spec), jobs=2, extra_engram_patterns=[],
        ocp_to_g2_fp8=True, pretranspose_moe_n_fast=True, quant_dense_fp8=True,
    ) == 0, 'execute_pack( fp_dir, out_gtp2_pt, tp=2, spec_path=str(q4_style_spec), jobs=2, extra_engram_p...')
    for r in range(2):
        verify_bnzw_file(out_gtp2_pt / f"rank{r}.bnzw")
        with (out_gtp2_pt / f"rank{r}.bnzw").open("rb") as f:
            hdr = struct.unpack(HEADER_FMT, f.read(HEADER_SIZE))
            f.seek(hdr[7])
            by_name = {t["name"]: t for t in json.loads(f.read(hdr[8]).decode("utf-8"))["tensors"]}
            ce = by_name["model.language_model.layers.0.linear_attn.conv1d.weight"]
            _require(ce["shape"] == [4, 1024] and ce["global_shape"] == [4, 2048], 'ce["shape"] == [4, 1024] and ce["global_shape"] == [4, 2048]')
            _require(ce["shard_mode"] == "fused3" and ce["shard_axis"] == 1 and ce["fused_splits"] == [256, 256, 512], 'ce["shard_mode"] == "fused3" and ce["shard_axis"] == 1 and ce["fused_splits"] == [256, 256, 512]')
            _require(by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv"]["fused_splits"] == [2, 2, 4], 'by_name["model.language_model.layers.0.linear_attn.in_proj_qkv.weight_scale_inv"]["fused_spli...')

    print(
        f"SELF_TEST_FASTPACK_OK ocp_shifted=3/24 rem_exp15=0 quant_dense_min_cos={q_info['worst_block_cosine']:.6f} "
        "moe_n_fastest_zero_gap=1 gdn_fused3_tp2_tp4_conv1d=PASS"
    )

    print(
        "BANZ_PACK_SELF_TEST PASS (v2 full CRC32 + toc_crc32 + v1 compat, fused2 [gate_r|up_r], "
        "fused3 [q_r|k_r|v_r] + GDN conv1d TP2/TP4, 1D/3D KDA head shard, natural sort shard_2<shard_10 + engram verify, "
        "block-scale [128,128] guard, head-split guard, atomic write, --exclude-vision, "
        "--ocp-to-g2-fp8, --pretranspose-moe-n-fast, --upcast-gdn-params, --quant-dense-fp8!)"
    )
    return 0


def load_spec_file(spec_path: str | Path) -> dict[str, Any]:
    """dsv41 hook: a forged spec is read with its layouts doc (models/layouts/<name>); others are read as they are."""
    import banz_forge_layouts  # dsv41
    return banz_forge_layouts.load_spec(Path(spec_path))


def plan_for_spec(spec: Any, tensors: list[dict[str, Any]], policy: Any, world_size: int, ep: bool) -> Any:
    """dsv41 hook: DeepSeek V4.1 specs plan through banz_dsv41_pack; every other spec is unchanged."""
    if isinstance(spec, dict) and "deepseek_v41" in spec:
        import banz_dsv41_pack  # dsv41
        return banz_dsv41_pack.build_dsv41_plan(tensors, spec, world_size, ep)
    return build_sharding_plan(tensors, policy, world_size, ep=ep)


def engram_for_spec(out_dir: Path, host_tensors: list[dict[str, Any]], spec: Any) -> dict[str, Any]:
    """dsv41 hook: DeepSeek V4.1 packs link the one shared host table instead of writing a copy per pack."""
    if isinstance(spec, dict) and "deepseek_v41" in spec:
        import banz_dsv41_pack  # dsv41
        return banz_dsv41_pack.link_shared_engram(out_dir, host_tensors, spec)
    return pack_engram_host_table(out_dir, host_tensors, spec)


def sidecar_for_spec(out_dir: Path, dropped: list[dict[str, Any]], spec: Any) -> None:
    """dsv41 hook: DeepSeek V4.1 packs write the excluded vision encoder to the vision/ sidecar B8 uploads."""
    if isinstance(spec, dict) and "deepseek_v41" in spec:
        import dsv41_vision_sidecar  # dsv41
        print(f"[dsv41] vision/ sidecar: {dsv41_vision_sidecar.write_vision_sidecar(out_dir, dropped, spec)}")
    return None


def execute_pack(
    model_dir: Path,
    out_dir: Path,
    tp: int,
    spec_path: str,
    jobs: int,
    extra_engram_patterns: list[str],
    max_layers: int = -1,
    ep: bool | None = None,
    exclude_vision: bool = False,
    extra_exclude_patterns: list[str] | None = None,
    ocp_to_g2_fp8: bool = False,
    pretranspose_moe_n_fast: bool = False,
    quant_dense_fp8: bool = False,
    quant_lm_head: bool = False,
    upcast_gdn_params: bool = False,
) -> int:
    t0 = time.monotonic()
    spec: dict[str, Any] | None = None
    if spec_path:
        spec = load_spec_file(spec_path)
    effective_ep = resolve_ep_flag(spec, ep)
    if isinstance(spec, dict) and "deepseek_v41" in spec:  # dsv41 hook: other models' transforms do not apply
        import banz_dsv41_pack  # dsv41
        banz_dsv41_pack.refuse_foreign_transforms(spec, ocp_to_g2_fp8=ocp_to_g2_fp8, pretranspose_moe_n_fast=pretranspose_moe_n_fast, quant_dense_fp8=quant_dense_fp8, quant_lm_head=quant_lm_head, upcast_gdn_params=upcast_gdn_params)

    cfg, tensors = scan_model(model_dir)
    if max_layers >= 0:
        tensors = [t for t in tensors if extract_layer_id(t["name"]) < max_layers]

    exclude_pats = resolve_exclude_patterns(spec, exclude_vision=exclude_vision, extra_exclude_patterns=extra_exclude_patterns)
    tensors, dropped = filter_excluded_tensors(tensors, exclude_pats)

    policy = ShardingPolicy(spec, extra_engram_patterns, cfg=cfg)
    hbm_plan, host_tensors = plan_for_spec(spec, tensors, policy, tp, effective_ep)
    hbm_plan, xform_meta = apply_pack_transforms(
        hbm_plan,
        world_size=tp,
        configured_blk=policy.weight_block_size or DENSE_FP8_BLOCK,
        ocp_to_g2_fp8=ocp_to_g2_fp8,
        pretranspose_moe_n_fast=pretranspose_moe_n_fast,
        quant_dense_fp8=quant_dense_fp8,
        quant_lm_head=quant_lm_head,
        upcast_gdn_params=upcast_gdn_params,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    engram_meta = engram_for_spec(out_dir, host_tensors, spec)
    sidecar_for_spec(out_dir, dropped, spec)
    diffusion_meta = extract_diffusion_meta(spec, cfg)
    model_id = str((spec or {}).get("model_id", model_dir.name))

    capped_jobs = max(1, min(jobs, MAX_CPU_JOBS, tp))
    rank_reports: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=capped_jobs) as pool:
        futs = [
            pool.submit(
                pack_single_rank,
                r, tp, out_dir, hbm_plan, model_id, spec_path, engram_meta, diffusion_meta, effective_ep,
            )
            for r in range(tp)
        ]
        for fut in as_completed(futs):
            rank_reports.append(fut.result())
    rank_reports.sort(key=lambda x: x["rank"])

    # Aggregate optional transform statistics (deduped across replicated `(name, shard_index)`).
    seen_ocp_shards: dict[tuple[str, int], dict[str, int]] = {}
    quant_worst_vals: list[float] = []
    rank0_zero_gap = 0
    for rr in rank_reports:
        for tname, sidx, st in rr.pop("_ocp_shard_stats", []):
            seen_ocp_shards[(tname, sidx)] = st
        if "_quant_worst_cos" in rr:
            quant_worst_vals.append(float(rr.pop("_quant_worst_cos")))
        zg = int(rr.pop("_zero_gap_gate_up", 0))
        if rr["rank"] == 0:
            rank0_zero_gap = zg

    manifest: dict[str, Any] = {
        "format": "bnzw",
        "version": VERSION,
        "magic": MAGIC.decode("ascii"),
        "align_bytes": ALIGN,
        "model_id": model_id,
        "model_source": str(model_dir),
        "model_spec": spec_path,
        "world_size": tp,
        "ep": bool(effective_ep),
        "exclude_patterns": list(exclude_pats),
        "excluded_tensors": len(dropped),
        "excluded_bytes": sum(int(t["src_nbytes"]) for t in dropped),
        "ranks": rank_reports,
        "engram": engram_meta,
        "diffusion": diffusion_meta,
        "config": {
            k: cfg[k]
            for k in (
                "model_type", "architectures", "hidden_size", "num_hidden_layers",
                "num_attention_heads", "vocab_size", "max_position_embeddings",
            )
            if k in cfg
        },
    }

    if ocp_to_g2_fp8:
        scanned_tensors = {k[0] for k in seen_ocp_shards}
        modified_tensors = {k[0] for k, st in seen_ocp_shards.items() if st["shifted_blocks"] > 0}
        manifest["fp8_format"] = "gaudi2_ieee_143"
        manifest["ocp_to_g2_fp8"] = {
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
        }

    if pretranspose_moe_n_fast:
        pt = xform_meta.get("pretranspose_plan", {})
        manifest["moe_layout"] = "n_fastest"
        manifest["scales_grouped_after_weights"] = True
        manifest["conv1d_channel_fastest"] = True
        manifest["pretranspose_summary"] = {
            "moe_weights_transposed": int(pt.get("moe_weights_transposed", 0)),
            "moe_scales_transposed": int(pt.get("moe_scales_transposed", 0)),
            "conv1d_weights_transposed": int(pt.get("conv1d_weights_transposed", 0)),
            "rank0_gate_up_zero_gap_pairs": rank0_zero_gap,
        }

    if "gdn_params_f32_note" in xform_meta:
        manifest["gdn_params_f32_note"] = xform_meta["gdn_params_f32_note"]
    if upcast_gdn_params:
        manifest["gdn_params_upcast_f32"] = True

    if quant_dense_fp8:
        qp = xform_meta.get("quant_dense_fp8_plan", {})
        b_before = int(qp.get("bf16_bytes_before", 0))
        b_after = int(qp.get("fp8_plus_scale_bytes_after", 0))
        manifest["scales_grouped_after_weights"] = True
        if not ocp_to_g2_fp8:
            manifest["dense_fp8_format"] = "gaudi2_ieee_143"
            if int(xform_meta.get("existing_unquantized_fp8_count", 0)) == 0:
                manifest["fp8_format"] = "gaudi2_ieee_143"
        manifest["quant_dense_fp8"] = {
            "enabled": True,
            "quant_lm_head": bool(qp.get("quant_lm_head", False)),
            "block_size": [DENSE_FP8_BLOCK, DENSE_FP8_BLOCK],
            "fp8_format": "gaudi2_ieee_143",
            "tensor_count": len(qp.get("quantized_tensors", [])),
            "quantized_tensors": qp.get("quantized_tensors", []),
            "skipped_misaligned_tensors": qp.get("skipped_misaligned_tensors", []),
            "bf16_bytes_before": b_before,
            "fp8_plus_scale_bytes_after": b_after,
            "bytes_saved": max(0, b_before - b_after),
            "worst_block_cosine": round(min(quant_worst_vals), 8) if quant_worst_vals else 1.0,
        }

    manifest_path = out_dir / "manifest.json"
    atomic_write_bytes(manifest_path, json.dumps(manifest, indent=2).encode("utf-8"))

    elapsed = max(1e-6, time.monotonic() - t0)
    total_written = sum(r["file_bytes"] for r in rank_reports) + int(engram_meta.get("total_bytes", 0))
    mode_tag = f"EP{tp}" if effective_ep else f"TP{tp}"
    excl_note = f" excluded={len(dropped)}" if dropped else ""
    xtags = []
    if ocp_to_g2_fp8:
        xtags.append(f"g2_fp8_shifted={manifest['ocp_to_g2_fp8']['shifted_blocks']}")
    if pretranspose_moe_n_fast:
        xtags.append("moe=n_fastest")
    if quant_dense_fp8:
        xtags.append(
            f"quant_dense={manifest['quant_dense_fp8']['tensor_count']}"
            f"(min_cos={manifest['quant_dense_fp8']['worst_block_cosine']:.6f})"
        )
    if upcast_gdn_params:
        xtags.append("gdn_f32")
    xnote = (" " + " ".join(xtags)) if xtags else ""
    print(
        f"BANZ_PACK_DONE out={out_dir} version={VERSION} mode={mode_tag} jobs={capped_jobs}{excl_note}{xnote} "
        f"written={total_written / (1024**3):.3f} GiB elapsed={elapsed:.2f}s "
        f"manifest={manifest_path}"
    )
    return 0


def default_selftest_dir() -> Path:
    if os.name == "nt":
        return Path("C:/AI Test/Gemini Test/Temporary/banz_pack_selftest")
    return Path("/mnt/data2/Deletable Test/gemini/banz_pack_selftest")


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Banz F1 single-arena weight inspector & streaming TP1/TP2/TP4/TP8 + EP4/EP8 .bnzw v2 packer"
    )
    ap.add_argument("--model", default="", help="Path to HuggingFace safetensors directory")
    ap.add_argument("--spec", default="", help="Optional declarative models/*.json spec")
    ap.add_argument("--tp", type=int, default=4, choices=(1, 2, 4, 8))
    ap.add_argument("--ep", action="store_true", help="Enable Expert-Parallel sharding (`e %% world_size`) for MoE experts")
    ap.add_argument("--no-ep", action="store_true", help="Force-disable Expert-Parallel sharding even if spec sets ep_local_experts")
    ap.add_argument("--inspect", action="store_true", help="Inspect geometry & HBM/Host-RAM footprint")
    ap.add_argument("--pack", action="store_true", help="Stream-pack 256B-aligned rank{r}.bnzw v2 shards + manifest.json")
    ap.add_argument("--out", default="", help="Output directory for .bnzw rank packs")
    ap.add_argument("--jobs", type=int, default=4, help="Worker threads (hard-capped <= 8)")
    ap.add_argument("--max-layers", type=int, default=-1, help="Optional layer cap for fast bring-up packs")
    ap.add_argument("--engram-pattern", action="append", default=[], help="Extra substring pattern for host-RAM Engram tables")
    ap.add_argument(
        "--exclude-vision",
        action="store_true",
        help="Exclude multimodal vision tower tensors (visual., vision_tower., vision_model., mm_projector.); "
             "off by default so multimodal models stay intact (text-only saves ~0.83 GiB HBM on Qwen4).",
    )
    ap.add_argument("--exclude-pattern", action="append", default=[], help="Extra substring pattern to exclude from packing")
    ap.add_argument(
        "--ocp-to-g2-fp8",
        action="store_true",
        help="Exact power-of-2 ÷2 exponent shift on [128,128] F8_E4M3 blocks containing finite OCP exp==15 "
             "bytes ([256..448]) -> native Gaudi 2 IEEE FP8_143 (<=240), multiplying companion F32 scale by 2.0f",
    )
    ap.add_argument(
        "--pretranspose-moe-n-fast",
        action="store_true",
        help="Pre-transpose routed MoE weights & scales ([N,K]->[K,N] N-fastest), conv1d weights "
             "([D,1,k]/[D,k]->[k,D] channel-fastest), and sort *_scale_inv tensors after weights (0-gap gate;up)",
    )
    ap.add_argument(
        "--upcast-gdn-params",
        action="store_true",
        help="Upcast BF16/F16 recurrent A_log and dt_bias tensors to F32 inside .bnzw",
    )
    ap.add_argument(
        "--quant-dense-fp8",
        action="store_true",
        help="Offline quantize eligible 2D BF16 dense projections to block-[128,128] native Gaudi 2 FP8_143 "
             "+ F32 .weight_scale_inv (never quantizes norms, biases, A_log/dt_bias, conv1d, embed, router, or N<64)",
    )
    ap.add_argument(
        "--quant-lm-head",
        action="store_true",
        help="Include lm_head.weight when --quant-dense-fp8 is set",
    )
    ap.add_argument("--verify", default="", help="Verify an existing packed .bnzw directory (ranks + engram host table)")
    ap.add_argument("--verify-c2-broadcast", type=Path, help="Check every routed scale before using C2 decode kernels")
    ap.add_argument("--fnv1a", action="store_true", help="Also compute sample_fnv1a alongside full zlib.crc32 during --verify")
    ap.add_argument("--self-test", nargs="?", const="__DEFAULT__", default=None, help="Run synthetic pack+verify self-test (optional directory)")
    args = ap.parse_args()

    if args.self_test is not None:
        st_dir = default_selftest_dir() if args.self_test == "__DEFAULT__" else Path(args.self_test).resolve()
        return run_self_test(st_dir)

    if args.verify_c2_broadcast:
        root = args.verify_c2_broadcast
        world = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["world_size"]
        if world not in (1, 2, 4, 8):
            raise ValueError("Unsupported C2 rank count")
        total = sum(verify_c2_broadcast(root / f"rank{r}.bnzw", r, world) for r in range(world))
        print(f"C2 broadcast verified on {world} ranks across {total} scale tensors")
        return 0

    if args.verify:
        vdir = Path(args.verify).resolve()
        mpath = vdir / "manifest.json"
        if not mpath.exists():
            print(f"ERROR: manifest.json not found in {vdir}", file=sys.stderr)
            return 1
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        for rinfo in manifest["ranks"]:
            rep = verify_bnzw_file(vdir / rinfo["file"], compute_fnv1a=args.fnv1a)
            print("BANZ_VERIFY_OK", json.dumps(rep))
        eng_meta = manifest.get("engram") or {}
        if eng_meta.get("enabled"):
            erep = verify_engram_host_table(vdir, eng_meta)
            print("BANZ_VERIFY_ENGRAM_OK", json.dumps(erep))
        return 0

    if args.quant_lm_head and not args.quant_dense_fp8:
        ap.error("--quant-lm-head requires --quant-dense-fp8")

    if args.pack and not args.out:
        ap.error("--pack requires --out <dir>")

    if not args.model:
        print("ERROR: --model is required unless --verify or --self-test is used", file=sys.stderr)
        return 1

    model_dir = Path(args.model).resolve()
    if not model_dir.is_dir():
        print(f"ERROR: model dir not found: {model_dir}", file=sys.stderr)
        return 1

    spec = load_spec_file(args.spec) if args.spec else None
    ep_override = True if args.ep else (False if args.no_ep else None)
    effective_ep = resolve_ep_flag(spec, ep_override)

    cfg, raw_tensors = scan_model(model_dir)
    exclude_pats = resolve_exclude_patterns(spec, exclude_vision=args.exclude_vision, extra_exclude_patterns=args.exclude_pattern)
    tensors, dropped = filter_excluded_tensors(raw_tensors, exclude_pats)
    policy = ShardingPolicy(spec, args.engram_pattern, cfg=cfg)
    hbm_plan, host_tensors = plan_for_spec(spec, tensors, policy, args.tp, effective_ep)

    total_bytes = sum(t["src_nbytes"] for t in tensors)
    rank_bytes = 0
    host_ram_bytes = sum(align_up(t["src_nbytes"], ENGRAM_HOST_ALIGN) for t in host_tensors)
    sharded_cnt = 0
    fused_cnt = 0
    ep_cnt = 0
    rep_cnt = 0
    host_cnt = len(host_tensors)
    dtypes: dict[str, int] = {}

    for t in tensors:
        dt = t["dtype"]
        dtypes[dt] = dtypes.get(dt, 0) + 1

    for item in hbm_plan:
        mode = item["mode"]
        axis = item["axis"]
        if mode == "ep_expert":
            if axis % args.tp == 0:
                rank_bytes += align_up(item["src_nbytes"], ALIGN)
            ep_cnt += 1
        elif mode == "ep_mod0":
            rank_bytes += align_up(item["src_nbytes"] // args.tp, ALIGN)
            ep_cnt += 1
        elif mode == "kv_rep_shard":
            rank_bytes += align_up(item["src_nbytes"] // int(item["kv_heads"]), ALIGN)
            sharded_cnt += 1
        elif mode in ("fused2", "fused3"):
            rank_bytes += align_up(item["src_nbytes"] // args.tp, ALIGN)
            fused_cnt += 1
        elif mode == "shard":
            rank_bytes += align_up(item["src_nbytes"] // args.tp, ALIGN)
            sharded_cnt += 1
        else:
            rank_bytes += align_up(item["src_nbytes"], ALIGN)
            rep_cnt += 1
    if isinstance(spec, dict) and "deepseek_v41" in spec:  # dsv41 hook: the bytes written (BF16 wo_a, E4M3 experts)
        import banz_dsv41_pack  # dsv41
        rank_bytes = max(banz_dsv41_pack.rank_totals(hbm_plan, args.tp))

    mode_label = f"EP{args.tp}+TP{args.tp}" if effective_ep else f"TP{args.tp}"
    print(f"BANZ_PACK model={model_dir.name} arch={cfg.get('model_type', cfg.get('architectures', ['?']))}")
    print(f"  tensors={len(tensors)} (excluded={len(dropped)}) total={total_bytes / (1024**3):.2f} GiB dtypes={dtypes}")
    print(
        f"  {mode_label}: per_rank_hbm={rank_bytes / (1024**3):.2f} GiB "
        f"(sharded={sharded_cnt}, fused={fused_cnt}, ep={ep_cnt}, replicated={rep_cnt}, align={ALIGN}B)"
    )
    if host_cnt > 0:
        print(
            f"  Engram Host-RAM table: {host_ram_bytes / (1024**3):.2f} GiB "
            f"({host_cnt} tensors -> engram_host_table.bin, 0 GiB HBM!)"
        )
    print(f"  HBM headroom per Gaudi2 card (96 GiB): ~{96.0 - rank_bytes / (1024**3):.2f} GiB for INT4 KV + activations")

    if args.inspect or not args.pack:
        return 0

    return execute_pack(
        model_dir=model_dir,
        out_dir=Path(args.out).resolve(),
        tp=args.tp,
        spec_path=args.spec,
        jobs=args.jobs,
        extra_engram_patterns=args.engram_pattern,
        max_layers=args.max_layers,
        ep=ep_override,
        exclude_vision=args.exclude_vision,
        extra_exclude_patterns=args.exclude_pattern,
        ocp_to_g2_fp8=args.ocp_to_g2_fp8,
        pretranspose_moe_n_fast=args.pretranspose_moe_n_fast,
        quant_dense_fp8=args.quant_dense_fp8,
        quant_lm_head=args.quant_lm_head,
        upcast_gdn_params=args.upcast_gdn_params,
    )


if __name__ == "__main__":
    sys.exit(main())

