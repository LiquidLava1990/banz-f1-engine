#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Engine: Offline FWHT K-Rotation + Diagonal s_k + SmoothQuant + FP6 Audit.

Read-only quantization accuracy audit over real `.bnzw` weight packs (e.g.
`glm53_flash_tp4/rank0.bnzw` and `qwen4_tp1_g2fp8_nfast/rank0.bnzw`). Never modifies
any file under the pack directory.

Evaluates:
  (ref)   Exact block-128 Gaudi 2 IEEE FP8_143 (zero collapse baseline / Split-K=128 ref)
  (a)     Naive `per_nblk128` FP8_143 (reproduces why `(c2)` drifted on greedy rollout)
  (b)     True per-N-channel (`per_chan`) FP8_143 without rotation
  (c)     Diagonal K-block & per-K-channel equalization `s_k` (`rms`, `geomean`, `absmax`)
          + SmoothQuant (`alpha=0.5`) with per-N / per-nblk128 FP8_143
  (d)     Block-Hadamard FWHT K-rotation (`x H @ (W H)^T`) across
          `B_h in {128, 256, 512, 1024, 2048, 4096}` with optional deterministic Knuth
          sign flip (`+/-1`, matching `turboquant_fwht_bf16.c` zero-LUT TPC hash)
  (e)     Combined Diagonal `s_k` + FWHT K-rotation (and SmoothQuant + FWHT)
  (f)     All-layer scan across ALL 45 GLM-5.3 layers & ALL 40 Qwen4 layers, plus a
          100% full-checkpoint scan of every MoE block-128 scale tensor to pinpoint the
          exact global worst-case outlier experts and selective mixed-exactness savings
  (fp6)   Optional 6-bit aligned 4+2 split-plane accuracy (`FP6_E3M2` OCP and `INT6`
          symmetric, both 2D `[128, 128]` and 1D `[1, 128]` block scales)

Every GEMM metric is reported BOTH for:
  - Weight-only FP8 (`x_f32 @ W_hat^T`, isolating weight scale/rounding loss vs W_ref)
  - Native Gaudi 2 MME `FP8_143 x FP8_143` (`q_fp8(x_t) @ W_hat^T`, per-row dynamic
    activation quantization after applying any K-transform `s_k` / `H`!)
under BOTH Gaussian `N(0, 1)` AND heavy-outlier (`absmax = 600`) activations.

Gaudi 2 FP8_143 pre-shift note:
  Packs generated with `banz_pack.py --ocp-to-g2-fp8` (`manifest.json`:
  `"fp8_format": "gaudi2_ieee_143"`, `"ocp_to_g2_fp8": {"enabled": true}`) already
  pre-shifted finite OCP `exp==15` blocks by `0.5x` (`e -> e-1`, RHNE) AND multiplied
  their stored `weight_scale_inv` by `2.0f`. Decoding with the Gaudi 2 IEEE E4M3 bias-7
  LUT (`exp==15` = Inf/NaN, max finite `240.0`) and multiplying by the stored scale
  reconstructs exact FP32 weights. Pass `--raw-ocp` only for unshifted OCP E4M3FN packs.

Usage:
  python3 tools/banz_fwht_fp8_audit.py --self-test
  python3 tools/banz_fwht_fp8_audit.py \\
    --glm /mnt/fastmodels/banz-packs/glm53_flash_tp4/rank0.bnzw \\
    --qwen /mnt/fastmodels/banz-packs/qwen4_tp1_g2fp8_nfast/rank0.bnzw \\
    --out-json "/mnt/data2/Deletable Test/gemini/p5_fwht_fp6/fwht_audit.json"
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import struct
import sys
import time
from typing import Any
import zlib

import numpy as np

MAGIC = b"BNZW0001"
HEADER_FMT = "<8sIIIIIIQQQQ"
HEADER_SIZE = struct.calcsize(HEADER_FMT)
HEADER_V2_EXT_FMT = "<II"
HEADER_V2_EXT_SIZE = struct.calcsize(HEADER_V2_EXT_FMT)

G2_FP8_MAX = np.float32(240.0)
KNUTH_HASH_U32 = np.uint32(2654435761)
COS_GO_THRESHOLD = 0.9995
BLK = 128

_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_RE = re.compile(r"(?:^|\.)experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$")


def build_fp8_e4m3_lut(gaudi2_ieee: bool = True) -> np.ndarray:
    """Return 256-entry float32 decode LUT for Gaudi 2 IEEE fp8_143 or OCP e4m3fn (bias 7)."""
    out = np.zeros(256, dtype=np.float32)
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


G2_FP8_LUT = build_fp8_e4m3_lut(gaudi2_ieee=True)
OCP_FP8_LUT = build_fp8_e4m3_lut(gaudi2_ieee=False)


def build_fp6_e3m2_lut() -> np.ndarray:
    """Return 64-entry float32 decode LUT for OCP MXFP6 E3M2 (bias 3, all 64 finite, max 28.0)."""
    out = np.zeros(64, dtype=np.float32)
    for c in range(64):
        sign = -1.0 if (c & 0x20) else 1.0
        e = (c >> 2) & 0x07
        m = c & 0x03
        if e == 0:
            out[c] = math.copysign(0.0, sign) if m == 0 else sign * (2.0 ** -4) * float(m)
        else:
            out[c] = sign * (2.0 ** (e - 3)) * (1.0 + m / 4.0)
    return out


FP6_E3M2_LUT = build_fp6_e3m2_lut()
FP6_E3M2_POS_VALS = FP6_E3M2_LUT[:32].copy()
FP6_E3M2_MAX = np.float32(28.0)


def f32_to_g2_fp8_143_rhne(x_f32: np.ndarray) -> np.ndarray:
    """Exact vectorized IEEE-754 FP32 -> Gaudi 2 IEEE FP8_143 (bias 7, max 240.0, RHNE)."""
    xf = np.asarray(x_f32, dtype=np.float32)
    u32 = xf.view(np.uint32)
    sign = ((u32 >> np.uint32(24)) & np.uint32(0x80)).astype(np.uint8)
    abs_u = u32 & np.uint32(0x7FFFFFFF)
    is_nan = abs_u > np.uint32(0x7F800000)

    clipped = np.clip(
        np.where(is_nan, np.float32(0.0), np.abs(xf)),
        np.float32(0.0),
        G2_FP8_MAX,
    )
    cu = clipped.view(np.uint32)

    is_norm = cu >= np.uint32(0x3C800000)  # |x| >= 2^-6
    cu_norm = np.where(is_norm, cu, np.uint32(0x3C800000))
    exp_f = (cu_norm >> np.uint32(23)) & np.uint32(0xFF)
    mant_f = cu_norm & np.uint32(0x7FFFFF)
    e = exp_f - np.uint32(120)
    m = mant_f >> np.uint32(20)
    rem = mant_f & np.uint32(0xFFFFF)
    round_up = (
        (rem > np.uint32(0x80000))
        | ((rem == np.uint32(0x80000)) & ((m & np.uint32(1)) != 0))
    ).astype(np.uint32)
    code_norm = np.minimum(((e << np.uint32(3)) | m) + round_up, np.uint32(0x77)).astype(np.uint8)

    sub_scaled = np.where(is_norm, np.float32(0.0), clipped * np.float32(512.0))
    code_sub = np.rint(sub_scaled).astype(np.uint8)

    out = (sign | np.where(is_norm, code_norm, code_sub)).astype(np.uint8)
    if bool(is_nan.any()):
        out = np.where(is_nan, np.uint8(0x7F), out)
    return out


def fake_quant_g2_fp8(x_f32: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Quantize `x_f32` to Gaudi 2 fp8_143 with broadcastable positive `scale`, then dequant."""
    safe_s = np.maximum(scale.astype(np.float32), np.float32(1e-30))
    q = f32_to_g2_fp8_143_rhne(x_f32 / safe_s)
    return G2_FP8_LUT[q] * safe_s


def fake_quant_fp6_e3m2_rhne(x_f32: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 RHNE quantize+dequant to OCP MXFP6 E3M2 (bias 3, max 28.0)."""
    xf = np.asarray(x_f32, dtype=np.float32)
    sign = np.where(np.signbit(xf), np.uint8(0x20), np.uint8(0))
    ax = np.clip(np.abs(np.nan_to_num(xf, nan=0.0, posinf=28.0, neginf=28.0)), 0.0, 28.0)
    cu = ax.astype(np.float32).view(np.uint32)

    is_norm = cu >= np.uint32(0x3E800000)  # |x| >= 0.25 (2^-2)
    cu_n = np.where(is_norm, cu, np.uint32(0x3E800000))
    exp_f = (cu_n >> np.uint32(23)) & np.uint32(0xFF)
    mant_f = cu_n & np.uint32(0x7FFFFF)
    e = exp_f - np.uint32(124)  # bias 127 -> bias 3
    m = mant_f >> np.uint32(21)  # top 2 mantissa bits
    rem = mant_f & np.uint32(0x1FFFFF)
    round_up = (
        (rem > np.uint32(0x100000))
        | ((rem == np.uint32(0x100000)) & ((m & np.uint32(1)) != 0))
    ).astype(np.uint32)
    code_norm = np.minimum(((e << np.uint32(2)) | m) + round_up, np.uint32(0x1F)).astype(np.uint8)

    sub_scaled = np.where(is_norm, np.float32(0.0), ax * np.float32(16.0))
    code_sub = np.rint(sub_scaled).astype(np.uint8)
    codes = (sign | np.where(is_norm, code_norm, code_sub)).astype(np.uint8)
    return FP6_E3M2_LUT[codes]


def knuth_signs(length: int, block_size: int | None = None) -> np.ndarray:
    """Deterministic +/-1 sign vector matching `turboquant_fwht_bf16.c` Knuth hash."""
    idx = np.arange(length, dtype=np.uint32)
    if block_size is not None:
        idx = idx % np.uint32(block_size)
    prod = (idx * KNUTH_HASH_U32)  # wraps mod 2^32 in numpy uint32
    neg = (prod & np.uint32(0x80000000)) != 0
    return np.where(neg, np.float32(-1.0), np.float32(1.0))


def largest_pow2_divisor(k: int) -> int:
    """Return largest power of 2 dividing positive integer `k`."""
    return k & (-k)


def fwht_last_axis(
    x: np.ndarray,
    block_size: int,
    sign_mode: str = "none",
) -> np.ndarray:
    """Normalized orthogonal block-FWHT along the last axis `K` (`x @ H`, `H^T H = I`).

    `sign_mode`:
      - "none"      : pure self-inverse Hadamard blocks
      - "knuth"     : pre-multiply by global Knuth +/-1 signs over `[0, K)` before FWHT
      - "knuth_blk" : pre-multiply by block-local Knuth +/-1 signs over `[0, B_h)`
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    k = x.shape[-1]
    if k % block_size != 0:
        raise ValueError(f"K={k} is not divisible by block_size={block_size}")
    y = np.array(x, dtype=np.float32, copy=True)
    if sign_mode == "knuth":
        y *= knuth_signs(k, None)
    elif sign_mode == "knuth_blk":
        y *= knuth_signs(k, block_size)
    elif sign_mode != "none":
        raise ValueError(f"unknown sign_mode={sign_mode!r}")

    orig_shape = y.shape
    num_blk = k // block_size
    y = y.reshape(-1, num_blk, block_size)
    h = 1
    while h < block_size:
        v = y.reshape(-1, num_blk, block_size // (2 * h), 2, h)
        a = v[..., 0, :].copy()
        b = v[..., 1, :]
        v[..., 0, :] = a + b
        v[..., 1, :] = a - b
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(float(block_size)))
    return y.reshape(orig_shape)


def cosine_and_sqnr(ref: np.ndarray, approx: np.ndarray) -> tuple[float, float, float]:
    """Return `(cosine, sqnr_db, rel_rmse)` computed in float64."""
    r = ref.astype(np.float64, copy=False).ravel()
    a = approx.astype(np.float64, copy=False).ravel()
    nr2 = float(np.dot(r, r))
    na2 = float(np.dot(a, a))
    if nr2 == 0.0 and na2 == 0.0:
        return 1.0, 120.0, 0.0
    if nr2 == 0.0 or na2 == 0.0:
        return 0.0, -120.0, 1.0
    dot = float(np.dot(r, a))
    cos = max(-1.0, min(1.0, dot / math.sqrt(nr2 * na2)))
    diff = r - a
    err2 = float(np.dot(diff, diff))
    if err2 <= 0.0:
        return 1.0, 120.0, 0.0
    sqnr = 10.0 * math.log10(nr2 / err2)
    rel_rmse = math.sqrt(err2 / nr2)
    return cos, sqnr, rel_rmse


def block128_scale_spread(w_nk: np.ndarray) -> dict[str, float]:
    """Compute `[N/128, K/128]` absmax scale dynamic-range collapse along K."""
    n, k = w_nk.shape
    nr = (n + BLK - 1) // BLK
    nc = (k + BLK - 1) // BLK
    if nr * BLK != n or nc * BLK != k:
        wp = np.pad(w_nk, ((0, nr * BLK - n), (0, nc * BLK - k)))
    else:
        wp = w_nk
    bmax = np.abs(wp).reshape(nr, BLK, nc, BLK).max(axis=(1, 3)).astype(np.float64)
    eps = 1e-12
    row_max = bmax.max(axis=1)
    row_med = np.maximum(np.median(bmax, axis=1), eps)
    row_min = np.maximum(bmax.min(axis=1), eps)
    r_med = row_max / row_med
    r_min = row_max / row_min
    glob_ratio = float(bmax.max() / max(float(bmax.min()), eps))
    return {
        "max_over_med_p50": float(np.median(r_med)),
        "max_over_med_max": float(r_med.max()),
        "max_over_min_p50": float(np.median(r_min)),
        "max_over_min_max": float(r_min.max()),
        "global_max_min": glob_ratio,
    }


def make_activations(k: int, m: int = 32, seed: int = 42) -> dict[str, np.ndarray]:
    """Build deterministic Gaussian + realistic heavy-outlier (`absmax=600`) activations."""
    rng = np.random.default_rng(seed + k)
    x_gauss = rng.standard_normal((m, k), dtype=np.float32)

    # Heavy structured channel outliers (absmax = 600.0) mimicking deep Transformer layers,
    # plus 2% moderate heavy-tail channels (~20-40).
    x_out = rng.standard_normal((m, k), dtype=np.float32)
    n_mod = max(4, k // 50)
    mod_idx = rng.choice(k, size=n_mod, replace=False)
    mod_scales = rng.uniform(8.0, 25.0, size=n_mod).astype(np.float32)
    x_out[:, mod_idx] *= mod_scales[None, :]
    # 4 persistent massive-outlier channels hitting exact absmax = 600.0 across the batch.
    hot_idx = rng.choice(k, size=min(4, k), replace=False)
    hot_signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=(m, len(hot_idx)))
    hot_mags = rng.uniform(250.0, 600.0, size=(m, len(hot_idx))).astype(np.float32)
    hot_mags[0, 0] = 600.0
    x_out[:, hot_idx] = hot_signs * hot_mags

    # Sporadic per-token outliers (absmax = 600.0 at different K coords per token),
    # testing FWHT invariance when static per-channel SmoothQuant cannot predict index.
    x_spike = rng.standard_normal((m, k), dtype=np.float32)
    for row in range(m):
        sp_idx = rng.choice(k, size=min(2, k), replace=False)
        x_spike[row, sp_idx[0]] = np.float32(600.0 if (row % 2 == 0) else -600.0)
        if len(sp_idx) > 1:
            x_spike[row, sp_idx[1]] = np.float32(-320.0 if (row % 2 == 0) else 320.0)

    return {
        "gauss": x_gauss,
        "outlier600": x_out,
        "tok_spike600": x_spike,
    }


def quant_row_fp8(x_mk: np.ndarray) -> np.ndarray:
    """Dynamic per-row Gaudi 2 fp8_143 activation quantization (matches Mode 0 kernel)."""
    rmax = np.abs(x_mk).max(axis=1, keepdims=True)
    sc = np.maximum(rmax / G2_FP8_MAX, np.float32(1e-12))
    return fake_quant_g2_fp8(x_mk, sc)


def quant_w_per_nblk128(w_nk: np.ndarray) -> np.ndarray:
    """Collapse scale along K into one FP32 scale per 128 output channels (`[N/128, 1]`)."""
    n, k = w_nk.shape
    nr = (n + BLK - 1) // BLK
    pad_n = nr * BLK - n
    wp = np.pad(w_nk, ((0, pad_n), (0, 0))) if pad_n else w_nk
    bmax = np.abs(wp).reshape(nr, BLK, k).max(axis=(1, 2), keepdims=True)
    sc = np.maximum(bmax / G2_FP8_MAX, np.float32(1e-12))
    q = fake_quant_g2_fp8(wp.reshape(nr, BLK, k), sc).reshape(nr * BLK, k)
    return q[:n, :]


def quant_w_per_chan(w_nk: np.ndarray) -> np.ndarray:
    """True per-N-channel scalar FP8_143 (`[N, 1]`)."""
    rmax = np.abs(w_nk).max(axis=1, keepdims=True)
    sc = np.maximum(rmax / G2_FP8_MAX, np.float32(1e-12))
    return fake_quant_g2_fp8(w_nk, sc)


def quant_w_block128(w_nk: np.ndarray) -> np.ndarray:
    """Exact 2D `[128, 128]` block FP8_143."""
    n, k = w_nk.shape
    nr = (n + BLK - 1) // BLK
    nc = (k + BLK - 1) // BLK
    pad_n, pad_k = nr * BLK - n, nc * BLK - k
    wp = np.pad(w_nk, ((0, pad_n), (0, pad_k))) if (pad_n or pad_k) else w_nk
    w4 = wp.reshape(nr, BLK, nc, BLK)
    sc = np.maximum(np.abs(w4).max(axis=(1, 3), keepdims=True) / G2_FP8_MAX, np.float32(1e-12))
    q4 = fake_quant_g2_fp8(w4, sc)
    return q4.reshape(nr * BLK, nc * BLK)[:n, :k]


def quant_w_fp6(w_nk: np.ndarray, fmt: str, mode_1d: bool) -> np.ndarray:
    """Quantize+dequant `[N, K]` to `FP6_E3M2` or symmetric `INT6` (`[-31..31]`).

    `mode_1d=False`: 2D `[128, 128]` block scale (`0.7502 B/wt`, `-25.0%` vs FP8).
    `mode_1d=True` : 1D `[1, 128]` per-K-block per-N scale (`0.7813 B/wt` F32, `-21.9%` vs FP8).
    """
    n, k = w_nk.shape
    nr = (n + BLK - 1) // BLK
    nc = (k + BLK - 1) // BLK
    pad_n, pad_k = nr * BLK - n, nc * BLK - k
    wp = np.pad(w_nk, ((0, pad_n), (0, pad_k))) if (pad_n or pad_k) else w_nk
    qmax = FP6_E3M2_MAX if fmt == "fp6_e3m2" else np.float32(31.0)
    if mode_1d:
        w3 = wp.reshape(nr * BLK, nc, BLK)
        sc = np.maximum(np.abs(w3).max(axis=2, keepdims=True) / qmax, np.float32(1e-12))
        scaled = w3 / sc
        if fmt == "fp6_e3m2":
            dq = fake_quant_fp6_e3m2_rhne(scaled) * sc
        else:
            dq = np.clip(np.rint(scaled), -31.0, 31.0).astype(np.float32) * sc
        return dq.reshape(nr * BLK, nc * BLK)[:n, :k]
    w4 = wp.reshape(nr, BLK, nc, BLK)
    sc = np.maximum(np.abs(w4).max(axis=(1, 3), keepdims=True) / qmax, np.float32(1e-12))
    scaled = w4 / sc
    if fmt == "fp6_e3m2":
        dq = fake_quant_fp6_e3m2_rhne(scaled) * sc
    else:
        dq = np.clip(np.rint(scaled), -31.0, 31.0).astype(np.float32) * sc
    return dq.reshape(nr * BLK, nc * BLK)[:n, :k]


def compute_diag_sk(w_nk: np.ndarray, kind: str, block_k: bool = True) -> np.ndarray:
    """Compute diagonal K-equalization factor `s_k` (`[K]`, normalized to geomean 1).

    Applied as `W' = W / s_k`, `x' = x * s_k` so `x' @ W'^T == x @ W^T`.
    """
    n, k = w_nk.shape
    eps = 1e-8
    if block_k and (k % BLK == 0):
        nr = (n + BLK - 1) // BLK
        pad_n = nr * BLK - n
        wp = np.pad(w_nk, ((0, pad_n), (0, 0))) if pad_n else w_nk
        nc = k // BLK
        if kind == "geomean":
            bmax = np.abs(wp).reshape(nr, BLK, nc, BLK).max(axis=(1, 3)).astype(np.float64)
            s_blk = np.exp(np.mean(np.log(np.maximum(bmax, eps)), axis=0))
        elif kind == "rms":
            w3 = w_nk.reshape(n, nc, BLK).astype(np.float64)
            s_blk = np.sqrt(np.mean(w3 * w3, axis=(0, 2)) + eps * eps)
        elif kind == "absmax":
            w3 = np.abs(w_nk).reshape(n, nc, BLK).astype(np.float64)
            s_blk = np.maximum(w3.max(axis=(0, 2)), eps)
        else:
            raise ValueError(f"unknown s_k kind={kind!r}")
        s_k = np.repeat(s_blk, BLK)
    else:
        aw = np.abs(w_nk).astype(np.float64)
        if kind == "geomean":
            # Block-max over N/128 strips per K column or robust quantile geomean.
            s_k = np.exp(np.mean(np.log(np.maximum(aw, 1e-6)), axis=0))
        elif kind == "rms":
            s_k = np.sqrt(np.mean(aw * aw, axis=0) + eps * eps)
        elif kind == "absmax":
            s_k = np.maximum(aw.max(axis=0), eps)
        else:
            raise ValueError(f"unknown s_k kind={kind!r}")
    gm = math.exp(float(np.mean(np.log(np.maximum(s_k, eps)))))
    s_k = np.clip(s_k / max(gm, eps), 1e-4, 1e4)
    return s_k.astype(np.float32)


def compute_smoothquant_sk(w_nk: np.ndarray, x_mk: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """Classic SmoothQuant `s_k = max(|x_k|)^alpha / max(|W_k|)^(1-alpha)`.

    Note convention: `x' = x / s_k`, `W' = W * s_k`, so return `inv_s = 1 / s_k`
    to match `W' = W / d_k`, `x' = x * d_k`!
    """
    eps = 1e-6
    x_max = np.maximum(np.abs(x_mk).max(axis=0).astype(np.float64), eps)
    w_max = np.maximum(np.abs(w_nk).max(axis=0).astype(np.float64), eps)
    sq_s = (x_max ** alpha) / (w_max ** (1.0 - alpha))
    d_k = 1.0 / np.clip(sq_s, 1e-4, 1e4)
    gm = math.exp(float(np.mean(np.log(np.maximum(d_k, 1e-8)))))
    return np.clip(d_k / max(gm, 1e-8), 1e-4, 1e4).astype(np.float32)


class BnzwReader:
    """Strictly read-only `.bnzw` v1/v2 weight pack reader."""

    def __init__(self, path: str | Path, raw_ocp: bool = False) -> None:
        self.path = Path(path)
        self.fp = self.path.open("rb")
        self.manifest: dict[str, Any] = {}
        man_path = self.path.parent / "manifest.json"
        if man_path.is_file():
            self.manifest = json.loads(man_path.read_text(encoding="utf-8"))

        hdr = struct.unpack(HEADER_FMT, self.fp.read(HEADER_SIZE))
        (
            magic, self.version, self.flags, self.rank, self.world_size,
            self.align_bytes, self.tensor_count, toc_offset, toc_len,
            self.data_offset, self.data_bytes,
        ) = hdr
        if magic != MAGIC:
            raise ValueError(f"{self.path}: bad magic {magic!r}")
        if self.version == 2:
            exp_crc, _ = struct.unpack(HEADER_V2_EXT_FMT, self.fp.read(HEADER_V2_EXT_SIZE))
        else:
            exp_crc = None
        self.fp.seek(toc_offset)
        toc_raw = self.fp.read(toc_len)
        if exp_crc is not None:
            got_crc = zlib.crc32(toc_raw) & 0xFFFFFFFF
            if got_crc != exp_crc:
                raise ValueError(f"{self.path}: TOC CRC32 mismatch {got_crc:#x} != {exp_crc:#x}")
        toc = json.loads(toc_raw.decode("utf-8"))
        self.tensors: list[dict[str, Any]] = toc["tensors"]
        self.by_name: dict[str, dict[str, Any]] = {t["name"]: t for t in self.tensors}
        self.moe_n_fastest: bool = self.manifest.get("moe_layout") == "n_fastest"
        self.fp8_format: str = (
            "ocp_e4m3fn" if raw_ocp else str(self.manifest.get("fp8_format", "gaudi2_ieee_143"))
        )
        self.fp8_lut = OCP_FP8_LUT if self.fp8_format == "ocp_e4m3fn" else G2_FP8_LUT
        self.ocp_shifted = bool(self.manifest.get("ocp_to_g2_fp8", {}).get("enabled", False))

    def close(self) -> None:
        self.fp.close()

    def __enter__(self) -> "BnzwReader":
        return self

    def __exit__(self, *_args: Any) -> None:
        self.close()

    def read_raw(self, entry: dict[str, Any]) -> bytes:
        self.fp.seek(self.data_offset + int(entry["offset"]))
        buf = self.fp.read(int(entry["nbytes"]))
        if len(buf) != int(entry["nbytes"]):
            raise EOFError(f"Short read on {entry['name']}")
        return buf

    def read_f32(self, name: str) -> np.ndarray:
        e = self.by_name[name]
        if e["dtype"] != "F32":
            raise ValueError(f"{name}: expected F32, got {e['dtype']}")
        return np.frombuffer(self.read_raw(e), dtype="<f4").reshape(e["shape"]).copy()

    def is_moe_transposed(self, name: str) -> bool:
        return self.moe_n_fastest and bool(_EXPERT_RE.search(name))

    def load_weight_nk_f32(self, name: str) -> tuple[np.ndarray, dict[str, Any]]:
        """Load 2D weight tensor in canonical `[N, K]` FP32 plus metadata & byte audit."""
        e = self.by_name[name]
        dtype = e["dtype"]
        shape = list(e["shape"])
        raw = self.read_raw(e)
        meta: dict[str, Any] = {
            "name": name,
            "stored_dtype": dtype,
            "stored_shape": shape,
            "transposed_from_n_fast": False,
            "finite_exp15_bytes": 0,
            "nan_bytes": 0,
        }
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
            w = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            meta["canonical_shape_nk"] = list(w.shape)
            return w.copy(), meta

        if dtype != "F8_E4M3":
            raise ValueError(f"{name}: unsupported weight dtype {dtype}")

        wu = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        mag = wu & np.uint8(0x7F)
        meta["finite_exp15_bytes"] = int(((mag >= 0x78) & (mag <= 0x7E)).sum())
        meta["nan_bytes"] = int((mag == 0x7F).sum())

        sc_name = name + "_scale_inv"
        if sc_name not in self.by_name:
            sc_name = name.replace(".weight", ".weight_scale_inv")
        sc = self.read_f32(sc_name)

        if self.is_moe_transposed(name):
            wu = np.ascontiguousarray(wu.T)
            sc = np.ascontiguousarray(sc.T)
            meta["transposed_from_n_fast"] = True

        n, k = wu.shape
        nr, nc = sc.shape
        wf = self.fp8_lut[wu]
        if n == nr * BLK and k == nc * BLK:
            w = (wf.reshape(nr, BLK, nc, BLK) * sc[:, None, :, None]).reshape(n, k)
        else:
            sc_rep = np.repeat(np.repeat(sc, BLK, axis=0), BLK, axis=1)[:n, :k]
            w = wf * sc_rep
        meta["canonical_shape_nk"] = [n, k]
        meta["scale_shape_nk"] = [nr, nc]
        meta["scale_max_over_med"] = float(
            np.max(sc.max(axis=1) / np.maximum(np.median(sc, axis=1), 1e-12))
        )
        meta["scale_global_max_min"] = float(sc.max() / max(float(sc.min()), 1e-12))
        return w.astype(np.float32, copy=False), meta


def scan_all_moe_scales(reader: BnzwReader, prefix: str = "model.language_model.") -> dict[str, Any]:
    """Scan 100% of MoE block-128 scale tensors to find exact global worst-case experts."""
    t0 = time.perf_counter()
    ratios_med: list[float] = []
    ratios_min: list[float] = []
    per_layer_worst: dict[int, tuple[float, float, str]] = {}
    top_outliers: list[tuple[float, float, str]] = []
    count = 0

    for t in reader.tensors:
        nm = t["name"]
        if not nm.startswith(prefix) or not nm.endswith(".weight_scale_inv"):
            continue
        w_nm = nm[:-len("_scale_inv")]
        if not _EXPERT_RE.search(w_nm):
            continue
        sc = reader.read_f32(nm)
        if reader.moe_n_fastest:
            sc = sc.T  # canonical [N/128, K/128]
        rmax = sc.max(axis=1).astype(np.float64)
        rmed = np.maximum(np.median(sc, axis=1).astype(np.float64), 1e-12)
        rmin = np.maximum(sc.min(axis=1).astype(np.float64), 1e-12)
        val_med = float((rmax / rmed).max())
        val_min = float((rmax / rmin).max())
        ratios_med.append(val_med)
        ratios_min.append(val_min)
        count += 1

        m_lay = _LAYER_RE.search(nm)
        if m_lay:
            lid = int(m_lay.group(1))
            prev = per_layer_worst.get(lid)
            if prev is None or val_med > prev[0]:
                per_layer_worst[lid] = (val_med, val_min, w_nm)

        if len(top_outliers) < 12:
            top_outliers.append((val_med, val_min, w_nm))
            top_outliers.sort(reverse=True)
        elif val_med > top_outliers[-1][0]:
            top_outliers[-1] = (val_med, val_min, w_nm)
            top_outliers.sort(reverse=True)

    arr_med = np.array(ratios_med, dtype=np.float64) if ratios_med else np.zeros(1)
    arr_min = np.array(ratios_min, dtype=np.float64) if ratios_min else np.zeros(1)
    return {
        "scanned_tensors": count,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_over_med_p50": float(np.percentile(arr_med, 50)),
        "max_over_med_p95": float(np.percentile(arr_med, 95)),
        "max_over_med_p99": float(np.percentile(arr_med, 99)),
        "max_over_med_max": float(arr_med.max()),
        "max_over_min_p50": float(np.percentile(arr_min, 50)),
        "max_over_min_p95": float(np.percentile(arr_min, 95)),
        "max_over_min_p99": float(np.percentile(arr_min, 99)),
        "max_over_min_max": float(arr_min.max()),
        "top_outliers": [
            {"name": n, "max_over_med": round(rm, 4), "max_over_min": round(rn, 4)}
            for rm, rn, n in top_outliers
        ],
        "per_layer_worst": {
            str(k): {"name": v[2], "max_over_med": round(v[0], 4), "max_over_min": round(v[1], 4)}
            for k, v in sorted(per_layer_worst.items())
        },
    }


def eval_method_on_weight(
    w_ref: np.ndarray,
    acts: dict[str, np.ndarray],
    y_refs: dict[str, np.ndarray],
    w_trans: np.ndarray,
    w_hat_trans: np.ndarray,
    x_transforms: dict[str, np.ndarray],
    w_hat_orig_for_wcos: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate scale spread, weight SQNR, weight-only GEMM, and FP8xFP8 MME GEMM."""
    sp = block128_scale_spread(w_trans)
    if w_hat_orig_for_wcos is not None:
        w_cos, w_sqnr, _ = cosine_and_sqnr(w_ref, w_hat_orig_for_wcos)
    else:
        w_cos, w_sqnr, _ = cosine_and_sqnr(w_trans, w_hat_trans)

    res: dict[str, Any] = {
        "max_k_over_med_k_p50": round(sp["max_over_med_p50"], 4),
        "max_k_over_med_k_max": round(sp["max_over_med_max"], 4),
        "max_k_over_min_k_max": round(sp["max_over_min_max"], 4),
        "w_cos": round(w_cos, 7),
        "w_sqnr_db": round(w_sqnr, 3),
    }
    wt = w_hat_trans.T
    for aname in acts:
        xt = x_transforms[aname]
        y_wo = xt @ wt
        c_wo, s_wo, _ = cosine_and_sqnr(y_refs[aname], y_wo)
        xq = quant_row_fp8(xt)
        y_f8 = xq @ wt
        c_f8, s_f8, _ = cosine_and_sqnr(y_refs[aname], y_f8)
        res[f"{aname}_wo_cos"] = round(c_wo, 7)
        res[f"{aname}_wo_db"] = round(s_wo, 3)
        res[f"{aname}_f8_cos"] = round(c_f8, 7)
        res[f"{aname}_f8_db"] = round(s_f8, 3)
    return res


def audit_single_tensor_deep(
    w_ref: np.ndarray,
    meta: dict[str, Any],
    m_toks: int = 32,
    seed: int = 42,
    include_fp6: bool = True,
) -> dict[str, Any]:
    """Run full (ref, a, b, c, d, e, fp6) sweep on one `[N, K]` weight tensor."""
    n, k = w_ref.shape
    acts = make_activations(k, m=m_toks, seed=seed)
    y_refs = {an: x @ w_ref.T for an, x in acts.items()}
    methods: dict[str, dict[str, Any]] = {}

    # (ref) Exact block-128 FP8 (zero collapse; reproduces Split-K=128 FP8xFP8 ceiling)
    w_b128 = w_ref if meta["stored_dtype"] == "F8_E4M3" else quant_w_block128(w_ref)
    methods["ref_blk128"] = eval_method_on_weight(w_ref, acts, y_refs, w_ref, w_b128, acts)

    # (a) Naive per_nblk128 (reproduces c2 drift)
    w_a = quant_w_per_nblk128(w_ref)
    methods["a_naive_per_nblk128"] = eval_method_on_weight(w_ref, acts, y_refs, w_ref, w_a, acts)

    # (b) Per-N-channel without rotation
    w_b = quant_w_per_chan(w_ref)
    methods["b_per_chan"] = eval_method_on_weight(w_ref, acts, y_refs, w_ref, w_b, acts)

    # (c) Diagonal K-block equalization s_k + SmoothQuant
    for kind, blk_flag in (("geomean", True), ("rms", True), ("rms", False)):
        tag = f"c_diag_{kind}_{'blk128' if blk_flag else 'ch'}_per_chan"
        sk = compute_diag_sk(w_ref, kind=kind, block_k=blk_flag)
        wt = w_ref / sk[None, :]
        wq = quant_w_per_chan(wt)
        xts = {an: x * sk[None, :] for an, x in acts.items()}
        methods[tag] = eval_method_on_weight(
            w_ref, acts, y_refs, wt, wq, xts, w_hat_orig_for_wcos=wq * sk[None, :]
        )
    # Also geomean blk128 with per_nblk128
    sk_geo = compute_diag_sk(w_ref, kind="geomean", block_k=True)
    wt_geo = w_ref / sk_geo[None, :]
    wq_geo_nb = quant_w_per_nblk128(wt_geo)
    xts_geo = {an: x * sk_geo[None, :] for an, x in acts.items()}
    methods["c_diag_geomean_blk128_per_nblk128"] = eval_method_on_weight(
        w_ref, acts, y_refs, wt_geo, wq_geo_nb, xts_geo, w_hat_orig_for_wcos=wq_geo_nb * sk_geo[None, :]
    )

    # SmoothQuant alpha=0.5 calibrated on outlier600 activation channels
    dk_sq = compute_smoothquant_sk(w_ref, acts["outlier600"], alpha=0.5)
    wt_sq = w_ref / dk_sq[None, :]
    wq_sq = quant_w_per_chan(wt_sq)
    xts_sq = {an: x * dk_sq[None, :] for an, x in acts.items()}
    methods["c_smoothquant_a05_per_chan"] = eval_method_on_weight(
        w_ref, acts, y_refs, wt_sq, wq_sq, xts_sq, w_hat_orig_for_wcos=wq_sq * dk_sq[None, :]
    )

    # (d) Block-Hadamard FWHT K-rotation across valid power-of-2 block sizes dividing K
    max_bh = largest_pow2_divisor(k)
    bh_list = [b for b in (128, 256, 512, 1024, 2048, 4096) if b <= max_bh]
    if not bh_list:
        bh_list = [max_bh]
    for bh in bh_list:
        for sm in ("none", "knuth"):
            # Skip redundant non-signed intermediate sizes except 128 and max_bh to keep runtime crisp
            if sm == "none" and bh not in (128, 512, max_bh):
                continue
            wr = fwht_last_axis(w_ref, bh, sign_mode=sm)
            xrs = {an: fwht_last_axis(x, bh, sign_mode=sm) for an, x in acts.items()}
            wq_ch = quant_w_per_chan(wr)
            methods[f"d_fwht{bh}_{sm}_per_chan"] = eval_method_on_weight(
                w_ref, acts, y_refs, wr, wq_ch, xrs
            )
            if bh in (128, 512, max_bh) and sm == "knuth":
                wq_nb = quant_w_per_nblk128(wr)
                methods[f"d_fwht{bh}_{sm}_per_nblk128"] = eval_method_on_weight(
                    w_ref, acts, y_refs, wr, wq_nb, xrs
                )

    # (e) Combined Diagonal s_k + FWHT K-rotation (and SmoothQuant + FWHT)
    for bh in sorted(set([b for b in (128, max_bh) if b in bh_list])):
        for label, dvec in (("geo", sk_geo), ("rms", compute_diag_sk(w_ref, "rms", True))):
            wt = w_ref / dvec[None, :]
            wr = fwht_last_axis(wt, bh, sign_mode="knuth")
            xrs = {an: fwht_last_axis(x * dvec[None, :], bh, sign_mode="knuth") for an, x in acts.items()}
            wq_ch = quant_w_per_chan(wr)
            methods[f"e_diag_{label}_fwht{bh}_knuth_per_chan"] = eval_method_on_weight(
                w_ref, acts, y_refs, wr, wq_ch, xrs
            )
        # SmoothQuant + FWHT at max_bh
        if bh == max_bh:
            wr_sq = fwht_last_axis(wt_sq, bh, sign_mode="knuth")
            xrs_sq = {an: fwht_last_axis(x * dk_sq[None, :], bh, sign_mode="knuth") for an, x in acts.items()}
            wq_sqh = quant_w_per_chan(wr_sq)
            methods[f"e_sq_a05_fwht{bh}_knuth_per_chan"] = eval_method_on_weight(
                w_ref, acts, y_refs, wr_sq, wq_sqh, xrs_sq
            )

    # (fp6) Optional 6-bit aligned 4+2 split-plane accuracy (for Deliverable 2 cross-check)
    if include_fp6:
        for fmt in ("fp6_e3m2", "int6_sym"):
            for mode_1d in (False, True):
                s_tag = "g128_1d" if mode_1d else "b128_2d"
                wq6 = quant_w_fp6(w_ref, fmt=fmt, mode_1d=mode_1d)
                methods[f"fp6_{fmt}_{s_tag}"] = eval_method_on_weight(
                    w_ref, acts, y_refs, w_ref, wq6, acts
                )

    return {
        "meta": meta,
        "shape_nk": [n, k],
        "max_pow2_bh": max_bh,
        "methods": methods,
    }


def eval_2gemm_swiglu_mlp(
    w_gate: np.ndarray,
    w_up: np.ndarray,
    w_down: np.ndarray,
    limit: float,
    m_toks: int = 32,
    seed: int = 123,
) -> dict[str, dict[str, float]]:
    """Full 2-GEMM + Clamped SwiGLU expert MLP accuracy (exact FP32 vs FP8 methods)."""
    h_dim = w_gate.shape[1]
    i_dim = w_gate.shape[0]
    acts = make_activations(h_dim, m=m_toks, seed=seed)
    bh_h = largest_pow2_divisor(h_dim)
    bh_i = largest_pow2_divisor(i_dim)

    def swiglu(g: np.ndarray, u: np.ndarray) -> np.ndarray:
        gf = g.astype(np.float32)
        uf = u.astype(np.float32)
        if limit > 0.0:
            gf = np.minimum(gf, np.float32(limit))
            uf = np.clip(uf, np.float32(-limit), np.float32(limit))
        sig = np.float32(1.0) / (np.float32(1.0) + np.exp(-np.clip(gf, -40.0, 40.0)))
        return (gf * sig) * uf

    def run_variant(x: np.ndarray, mode: str) -> np.ndarray:
        if mode == "exact_blk128_f8":
            xq = quant_row_fp8(x)
            g = xq @ w_gate.T
            u = xq @ w_up.T
            mid = quant_row_fp8(swiglu(g, u))
            return mid @ w_down.T
        if mode == "naive_c2_per_nblk128":
            xq = quant_row_fp8(x)
            g = xq @ quant_w_per_nblk128(w_gate).T
            u = xq @ quant_w_per_nblk128(w_up).T
            mid = quant_row_fp8(swiglu(g, u))
            return mid @ quant_w_per_nblk128(w_down).T
        if mode == "per_chan_no_rot":
            xq = quant_row_fp8(x)
            g = xq @ quant_w_per_chan(w_gate).T
            u = xq @ quant_w_per_chan(w_up).T
            mid = quant_row_fp8(swiglu(g, u))
            return mid @ quant_w_per_chan(w_down).T
        if mode == "fwht_max_knuth_per_chan":
            xr = quant_row_fp8(fwht_last_axis(x, bh_h, "knuth"))
            g = xr @ quant_w_per_chan(fwht_last_axis(w_gate, bh_h, "knuth")).T
            u = xr @ quant_w_per_chan(fwht_last_axis(w_up, bh_h, "knuth")).T
            mr = quant_row_fp8(fwht_last_axis(swiglu(g, u), bh_i, "knuth"))
            return mr @ quant_w_per_chan(fwht_last_axis(w_down, bh_i, "knuth")).T
        if mode == "diag_fwht_max_knuth_per_chan":
            # Shared gate+up s_k so x only rotates once for fused gate_up!
            w_gu = np.concatenate([w_gate, w_up], axis=0)
            sk_gu = compute_diag_sk(w_gu, "geomean", True)
            sk_dn = compute_diag_sk(w_down, "geomean", True)
            xr = quant_row_fp8(fwht_last_axis(x * sk_gu[None, :], bh_h, "knuth"))
            g = xr @ quant_w_per_chan(fwht_last_axis(w_gate / sk_gu[None, :], bh_h, "knuth")).T
            u = xr @ quant_w_per_chan(fwht_last_axis(w_up / sk_gu[None, :], bh_h, "knuth")).T
            mr = quant_row_fp8(fwht_last_axis(swiglu(g, u) * sk_dn[None, :], bh_i, "knuth"))
            return mr @ quant_w_per_chan(fwht_last_axis(w_down / sk_dn[None, :], bh_i, "knuth")).T
        if mode == "fp6_e3m2_b128_bf16act":
            g = x @ quant_w_fp6(w_gate, "fp6_e3m2", False).T
            u = x @ quant_w_fp6(w_up, "fp6_e3m2", False).T
            mid = swiglu(g, u)
            return mid @ quant_w_fp6(w_down, "fp6_e3m2", False).T
        raise ValueError(mode)

    out: dict[str, dict[str, float]] = {}
    modes = (
        "exact_blk128_f8",
        "naive_c2_per_nblk128",
        "per_chan_no_rot",
        "fwht_max_knuth_per_chan",
        "diag_fwht_max_knuth_per_chan",
        "fp6_e3m2_b128_bf16act",
    )
    for aname in ("gauss", "outlier600"):
        x = acts[aname]
        y_ref = swiglu(x @ w_gate.T, x @ w_up.T) @ w_down.T
        out[aname] = {}
        for md in modes:
            c, db, _ = cosine_and_sqnr(y_ref, run_variant(x, md))
            out[aname][md] = {"cos": round(c, 7), "sqnr_db": round(db, 3)}
    return out


def scan_all_layers(
    reader: BnzwReader,
    model_kind: str,
    moe_scale_scan: dict[str, Any],
    m_toks: int = 16,
) -> dict[str, Any]:
    """Scan EVERY layer (45L GLM-5.3 or 40L Qwen4) for selective mixed-exactness profiling."""
    t0 = time.perf_counter()
    num_layers = 45 if model_kind == "glm53" else 40
    rows: list[dict[str, Any]] = []
    act_cache: dict[int, dict[str, np.ndarray]] = {}

    def get_acts(k: int) -> dict[str, np.ndarray]:
        if k not in act_cache:
            act_cache[k] = make_activations(k, m=m_toks, seed=77)
        return act_cache[k]

    for lid in range(num_layers):
        lp = f"model.language_model.layers.{lid}."
        candidates: list[tuple[str, str]] = []
        if model_kind == "glm53":
            if lid < 3:
                for p in ("mlp.gate_proj.weight", "mlp.down_proj.weight"):
                    if lp + p in reader.by_name:
                        candidates.append(("dense_ffn", lp + p))
            else:
                # Shared expert + worst-case routed expert (from full 100% scale scan!)
                if lp + "mlp.shared_experts.gate_proj.weight" in reader.by_name:
                    candidates.append(("shared_exp", lp + "mlp.shared_experts.gate_proj.weight"))
                if lp + "mlp.shared_experts.down_proj.weight" in reader.by_name:
                    candidates.append(("shared_exp", lp + "mlp.shared_experts.down_proj.weight"))
                w_info = moe_scale_scan["per_layer_worst"].get(str(lid))
                if w_info:
                    candidates.append(("moe_worst", w_info["name"]))
                if lp + "mlp.experts.0.gate_proj.weight" in reader.by_name:
                    candidates.append(("moe_e0", lp + "mlp.experts.0.gate_proj.weight"))
                if lp + "mlp.experts.0.down_proj.weight" in reader.by_name:
                    candidates.append(("moe_e0", lp + "mlp.experts.0.down_proj.weight"))
            # Attention: MLA FP8 or KDA BF16
            if lp + "self_attn.o_proj.weight" in reader.by_name:
                dt = reader.by_name[lp + "self_attn.o_proj.weight"]["dtype"]
                role = "mla_fp8" if dt == "F8_E4M3" else "kda_bf16"
                candidates.append((role, lp + "self_attn.o_proj.weight"))
            if lp + "self_attn.q_b_proj.weight" in reader.by_name:
                candidates.append(("mla_fp8", lp + "self_attn.q_b_proj.weight"))
        else:
            # Qwen4: all 40 layers are MoE + (GDN linear_attn or full self_attn)
            w_info = moe_scale_scan["per_layer_worst"].get(str(lid))
            if w_info:
                candidates.append(("moe_worst", w_info["name"]))
            if lp + "mlp.experts.0.gate_proj.weight" in reader.by_name:
                candidates.append(("moe_e0", lp + "mlp.experts.0.gate_proj.weight"))
            if lp + "mlp.experts.0.down_proj.weight" in reader.by_name:
                candidates.append(("moe_e0", lp + "mlp.experts.0.down_proj.weight"))
            if lp + "mlp.shared_expert.down_proj.weight" in reader.by_name:
                candidates.append(("shared_bf16", lp + "mlp.shared_expert.down_proj.weight"))
            if lp + "linear_attn.out_proj.weight" in reader.by_name:
                candidates.append(("gdn_bf16", lp + "linear_attn.out_proj.weight"))
            elif lp + "self_attn.o_proj.weight" in reader.by_name:
                candidates.append(("attn_bf16", lp + "self_attn.o_proj.weight"))

        for role, tname in candidates:
            w, meta = reader.load_weight_nk_f32(tname)
            n, k = w.shape
            bh = largest_pow2_divisor(k)
            acts = get_acts(k)
            yg_ref = acts["gauss"] @ w.T
            yo_ref = acts["outlier600"] @ w.T
            sp_orig = block128_scale_spread(w)

            w_c2 = quant_w_per_nblk128(w)
            w_pc = quant_w_per_chan(w)
            wr = fwht_last_axis(w, bh, "knuth")
            sp_rot = block128_scale_spread(wr)
            w_fw = quant_w_per_chan(wr)
            w_fw_nb = quant_w_per_nblk128(wr)

            sk = compute_diag_sk(w, "geomean", True)
            wdr = fwht_last_axis(w / sk[None, :], bh, "knuth")
            w_dfw = quant_w_per_chan(wdr)

            xg_q = quant_row_fp8(acts["gauss"])
            xo_q = quant_row_fp8(acts["outlier600"])
            xgr = fwht_last_axis(acts["gauss"], bh, "knuth")
            xor = fwht_last_axis(acts["outlier600"], bh, "knuth")
            xgr_q = quant_row_fp8(xgr)
            xor_q = quant_row_fp8(xor)
            xdgr_q = quant_row_fp8(fwht_last_axis(acts["gauss"] * sk[None, :], bh, "knuth"))
            xdor_q = quant_row_fp8(fwht_last_axis(acts["outlier600"] * sk[None, :], bh, "knuth"))

            c_c2_wo, db_c2_wo, _ = cosine_and_sqnr(yg_ref, acts["gauss"] @ w_c2.T)
            c_c2_f8, _, _ = cosine_and_sqnr(yg_ref, xg_q @ w_c2.T)
            c_c2_o8, _, _ = cosine_and_sqnr(yo_ref, xo_q @ w_c2.T)

            c_pc_wo, _, _ = cosine_and_sqnr(yg_ref, acts["gauss"] @ w_pc.T)
            c_fw_wo, db_fw_wo, _ = cosine_and_sqnr(yg_ref, xgr @ w_fw.T)
            c_fw_f8, db_fw_f8, _ = cosine_and_sqnr(yg_ref, xgr_q @ w_fw.T)
            c_fw_o8, db_fw_o8, _ = cosine_and_sqnr(yo_ref, xor_q @ w_fw.T)
            c_fwnb_wo, _, _ = cosine_and_sqnr(yg_ref, xgr @ w_fw_nb.T)
            c_dfw_f8, _, _ = cosine_and_sqnr(yg_ref, xdgr_q @ w_dfw.T)
            c_dfw_o8, _, _ = cosine_and_sqnr(yo_ref, xdor_q @ w_dfw.T)

            # Weight-only exact ref for FP8xFP8 comparison
            c_ref_f8, _, _ = cosine_and_sqnr(yg_ref, xg_q @ w.T)
            c_ref_o8, _, _ = cosine_and_sqnr(yo_ref, xo_q @ w.T)

            rows.append({
                "layer": lid,
                "role": role,
                "name": tname,
                "dtype": meta["stored_dtype"],
                "shape_nk": [n, k],
                "bh": bh,
                "ratio_orig": round(sp_orig["max_over_med_max"], 3),
                "ratio_fwht": round(sp_rot["max_over_med_max"], 3),
                "ref_f8_cos": round(c_ref_f8, 7),
                "ref_o8_cos": round(c_ref_o8, 7),
                "c2_wo_cos": round(c_c2_wo, 7),
                "c2_wo_db": round(db_c2_wo, 2),
                "c2_f8_cos": round(c_c2_f8, 7),
                "c2_o8_cos": round(c_c2_o8, 7),
                "pc_wo_cos": round(c_pc_wo, 7),
                "fw_wo_cos": round(c_fw_wo, 7),
                "fw_wo_db": round(db_fw_wo, 2),
                "fwnb_wo_cos": round(c_fwnb_wo, 7),
                "fw_f8_cos": round(c_fw_f8, 7),
                "fw_f8_db": round(db_fw_f8, 2),
                "fw_o8_cos": round(c_fw_o8, 7),
                "fw_o8_db": round(db_fw_o8, 2),
                "dfw_f8_cos": round(c_dfw_f8, 7),
                "dfw_o8_cos": round(c_dfw_o8, 7),
            })

    # Per-layer error concentration (sum of 1 - cos across layers for moe_worst & all FP8 roles)
    def error_concentration(subset: list[dict[str, Any]], key: str) -> dict[str, Any]:
        if not subset:
            return {}
        errs = sorted([(max(0.0, 1.0 - r[key]), r["layer"], r["role"], r["name"], r[key]) for r in subset], reverse=True)
        tot = sum(e[0] for e in errs)
        def share(k_top: int) -> float:
            return round(100.0 * sum(e[0] for e in errs[:k_top]) / tot, 2) if tot > 0 else 0.0
        cos_vals = np.array([r[key] for r in subset], dtype=np.float64)
        return {
            "count": len(subset),
            "min_cos": round(float(cos_vals.min()), 7),
            "p05_cos": round(float(np.percentile(cos_vals, 5)), 7),
            "p50_cos": round(float(np.percentile(cos_vals, 50)), 7),
            "pct_ge_09995": round(100.0 * float((cos_vals >= COS_GO_THRESHOLD).mean()), 2),
            "top2_err_share_pct": share(2),
            "top4_err_share_pct": share(4),
            "top8_err_share_pct": share(8),
            "worst5": [
                {"layer": e[1], "role": e[2], "cos": e[4], "name": e[3]}
                for e in errs[:5]
            ],
        }

    moe_worst_rows = [r for r in rows if r["role"] == "moe_worst"]
    all_fp8_rows = [r for r in rows if r["dtype"] == "F8_E4M3"]
    all_bf16_rows = [r for r in rows if r["dtype"] == "BF16"]
    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "num_layers": num_layers,
        "num_tensors_eval": len(rows),
        "summary_moe_worst": {
            "c2_wo": error_concentration(moe_worst_rows, "c2_wo_cos"),
            "c2_f8": error_concentration(moe_worst_rows, "c2_f8_cos"),
            "c2_o8": error_concentration(moe_worst_rows, "c2_o8_cos"),
            "fw_wo": error_concentration(moe_worst_rows, "fw_wo_cos"),
            "fw_f8": error_concentration(moe_worst_rows, "fw_f8_cos"),
            "fw_o8": error_concentration(moe_worst_rows, "fw_o8_cos"),
            "dfw_f8": error_concentration(moe_worst_rows, "dfw_f8_cos"),
            "dfw_o8": error_concentration(moe_worst_rows, "dfw_o8_cos"),
            "ref_f8": error_concentration(moe_worst_rows, "ref_f8_cos"),
            "ref_o8": error_concentration(moe_worst_rows, "ref_o8_cos"),
        },
        "summary_all_fp8": {
            "c2_wo": error_concentration(all_fp8_rows, "c2_wo_cos"),
            "fw_wo": error_concentration(all_fp8_rows, "fw_wo_cos"),
            "fw_f8": error_concentration(all_fp8_rows, "fw_f8_cos"),
            "fw_o8": error_concentration(all_fp8_rows, "fw_o8_cos"),
            "c2_o8": error_concentration(all_fp8_rows, "c2_o8_cos"),
        },
        "summary_all_bf16": {
            "c2_wo": error_concentration(all_bf16_rows, "c2_wo_cos"),
            "fw_wo": error_concentration(all_bf16_rows, "fw_wo_cos"),
            "fw_f8": error_concentration(all_bf16_rows, "fw_f8_cos"),
            "fw_o8": error_concentration(all_bf16_rows, "fw_o8_cos"),
            "c2_o8": error_concentration(all_bf16_rows, "c2_o8_cos"),
        },
        "rows": rows,
    }


def audit_model(path: str, model_kind: str, raw_ocp: bool = False) -> dict[str, Any]:
    """Run complete read-only quantization audit on one model pack."""
    print(f"\n================ AUDITING {model_kind.upper()}: {path} ================", flush=True)
    with BnzwReader(path, raw_ocp=raw_ocp) as r:
        print(
            f"  format={r.fp8_format} ocp_shifted={r.ocp_shifted} "
            f"moe_n_fast={r.moe_n_fastest} tensors={r.tensor_count}",
            flush=True,
        )
        scale_scan = scan_all_moe_scales(r)
        print(
            f"  full MoE scale scan: n={scale_scan['scanned_tensors']} ({scale_scan['elapsed_s']}s) "
            f"max/med p50={scale_scan['max_over_med_p50']:.3f}x "
            f"p95={scale_scan['max_over_med_p95']:.3f}x "
            f"p99={scale_scan['max_over_med_p99']:.3f}x "
            f"MAX={scale_scan['max_over_med_max']:.3f}x "
            f"(max/min MAX={scale_scan['max_over_min_max']:.3f}x)",
            flush=True,
        )
        for o in scale_scan["top_outliers"][:5]:
            print(f"    outlier: {o['name']} max/med={o['max_over_med']}x max/min={o['max_over_min']}x", flush=True)

        # Representative + worst-case outlier deep sweep tensors
        deep_names: list[tuple[str, str]] = []
        if model_kind == "glm53":
            deep_names = [
                ("L0_dense_gate", "model.language_model.layers.0.mlp.gate_proj.weight"),
                ("L0_dense_down", "model.language_model.layers.0.mlp.down_proj.weight"),
                ("L0_kda_o_bf16", "model.language_model.layers.0.self_attn.o_proj.weight"),
                ("L3_mla_qb_fp8", "model.language_model.layers.3.self_attn.q_b_proj.weight"),
                ("L3_mla_o_fp8", "model.language_model.layers.3.self_attn.o_proj.weight"),
                ("L3_moe_e0_gate", "model.language_model.layers.3.mlp.experts.0.gate_proj.weight"),
                ("L20_moe_e0_down", "model.language_model.layers.20.mlp.experts.0.down_proj.weight"),
                ("L44_shared_down", "model.language_model.layers.44.mlp.shared_experts.down_proj.weight"),
                ("L44_moe_e0_gate", "model.language_model.layers.44.mlp.experts.0.gate_proj.weight"),
                ("L44_moe_e0_down", "model.language_model.layers.44.mlp.experts.0.down_proj.weight"),
            ]
        else:
            deep_names = [
                ("L0_gdn_out_bf16", "model.language_model.layers.0.linear_attn.out_proj.weight"),
                ("L0_moe_e0_gate", "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"),
                ("L0_moe_e0_down", "model.language_model.layers.0.mlp.experts.0.down_proj.weight"),
                ("L1_moe_e0_gate", "model.language_model.layers.1.mlp.experts.0.gate_proj.weight"),
                ("L3_attn_o_bf16", "model.language_model.layers.3.self_attn.o_proj.weight"),
                ("L20_moe_e0_gate", "model.language_model.layers.20.mlp.experts.0.gate_proj.weight"),
                ("L20_moe_e0_down", "model.language_model.layers.20.mlp.experts.0.down_proj.weight"),
                ("L39_shared_down_bf16", "model.language_model.layers.39.mlp.shared_expert.down_proj.weight"),
                ("L39_moe_e0_gate", "model.language_model.layers.39.mlp.experts.0.gate_proj.weight"),
                ("L39_moe_e0_down", "model.language_model.layers.39.mlp.experts.0.down_proj.weight"),
            ]
        # Append top 2 global worst-case outlier experts discovered from full scale scan
        seen = {n for _, n in deep_names}
        added = 0
        for o in scale_scan["top_outliers"]:
            if o["name"] not in seen:
                added += 1
                deep_names.append((f"GLOBAL_WORST_{added}", o["name"]))
                seen.add(o["name"])
            if added >= 2:
                break

        deep_results: dict[str, Any] = {}
        exp15_total = 0
        nan_total = 0
        for tag, tname in deep_names:
            if tname not in r.by_name:
                continue
            w, meta = r.load_weight_nk_f32(tname)
            exp15_total += meta["finite_exp15_bytes"]
            nan_total += meta["nan_bytes"]
            dr = audit_single_tensor_deep(w, meta, m_toks=32, seed=42, include_fp6=True)
            deep_results[tag] = dr
            ma = dr["methods"]["a_naive_per_nblk128"]
            mb = dr["methods"]["b_per_chan"]
            max_bh = dr["max_pow2_bh"]
            md = dr["methods"][f"d_fwht{max_bh}_knuth_per_chan"]
            me = dr["methods"][f"e_diag_geo_fwht{max_bh}_knuth_per_chan"]
            m6 = dr["methods"]["fp6_fp6_e3m2_b128_2d"]
            print(
                f"  [{tag:20s}] {dr['shape_nk']} Bh={max_bh:4d} "
                f"ratio {ma['max_k_over_med_k_max']:5.2f}x->{md['max_k_over_med_k_max']:4.2f}x | "
                f"WO_cos: c2={ma['gauss_wo_cos']:.6f} pc={mb['gauss_wo_cos']:.6f} "
                f"fw={md['gauss_wo_cos']:.6f} dfw={me['gauss_wo_cos']:.6f} | "
                f"O600_f8: c2={ma['outlier600_f8_cos']:.6f} fw={md['outlier600_f8_cos']:.6f} | "
                f"FP6_b128={m6['gauss_wo_cos']:.6f}",
                flush=True,
            )

        # Full 2-GEMM + Clamped SwiGLU MLP accuracy on key layers + worst expert
        mlp_results: dict[str, Any] = {}
        limit = 10.0 if model_kind == "glm53" else 0.0
        mlp_targets = (
            [("L3_e0", 3, 0), ("L20_e0", 20, 0), ("L44_e0", 44, 0)]
            if model_kind == "glm53"
            else [("L0_e0", 0, 0), ("L20_e0", 20, 0), ("L39_e0", 39, 0)]
        )
        # Also include the layer/expert of GLOBAL_WORST_1
        if scale_scan["top_outliers"]:
            wn = scale_scan["top_outliers"][0]["name"]
            ml = _LAYER_RE.search(wn)
            mx = _EXPERT_RE.search(wn)
            if ml and mx:
                mlp_targets.append((f"WORST_L{ml.group(1)}_e{mx.group(1)}", int(ml.group(1)), int(mx.group(1))))
        for tag, lid, eid in mlp_targets:
            bp = f"model.language_model.layers.{lid}.mlp.experts.{eid}."
            wg, _ = r.load_weight_nk_f32(bp + "gate_proj.weight")
            wu, _ = r.load_weight_nk_f32(bp + "up_proj.weight")
            wd, _ = r.load_weight_nk_f32(bp + "down_proj.weight")
            mr = eval_2gemm_swiglu_mlp(wg, wu, wd, limit=limit, m_toks=32, seed=123 + lid)
            mlp_results[tag] = mr
            print(
                f"  [MLP {tag:14s}] gauss: ref={mr['gauss']['exact_blk128_f8']['cos']:.6f} "
                f"c2={mr['gauss']['naive_c2_per_nblk128']['cos']:.6f} "
                f"fw={mr['gauss']['fwht_max_knuth_per_chan']['cos']:.6f} | "
                f"out600: ref={mr['outlier600']['exact_blk128_f8']['cos']:.6f} "
                f"c2={mr['outlier600']['naive_c2_per_nblk128']['cos']:.6f} "
                f"fw={mr['outlier600']['fwht_max_knuth_per_chan']['cos']:.6f}",
                flush=True,
            )

        # All-layer selective mixed-exactness scan
        layer_scan = scan_all_layers(r, model_kind, scale_scan, m_toks=16)
        sm = layer_scan["summary_moe_worst"]
        print(
            f"  ALL-{layer_scan['num_layers']}L scan ({layer_scan['num_tensors_eval']} tensors, "
            f"{layer_scan['elapsed_s']}s) moe_worst:\n"
            f"    c2_wo min={sm['c2_wo']['min_cos']:.6f} p50={sm['c2_wo']['p50_cos']:.6f} "
            f"top4_err={sm['c2_wo']['top4_err_share_pct']}% | "
            f"fw_wo min={sm['fw_wo']['min_cos']:.6f} p50={sm['fw_wo']['p50_cos']:.6f} "
            f">=0.9995: {sm['fw_wo']['pct_ge_09995']}%\n"
            f"    ref_f8 min={sm['ref_f8']['min_cos']:.6f} fw_f8 min={sm['fw_f8']['min_cos']:.6f} "
            f"p50={sm['fw_f8']['p50_cos']:.6f} | "
            f"out600: ref_o8 min={sm['ref_o8']['min_cos']:.6f} "
            f"c2_o8 min={sm['c2_o8']['min_cos']:.6f} fw_o8 min={sm['fw_o8']['min_cos']:.6f}",
            flush=True,
        )

        return {
            "model_kind": model_kind,
            "path": path,
            "fp8_format": r.fp8_format,
            "ocp_to_g2_shifted": r.ocp_shifted,
            "moe_n_fastest": r.moe_n_fastest,
            "tensor_count": r.tensor_count,
            "byte_audit_deep": {"finite_exp15_bytes": exp15_total, "nan_bytes": nan_total},
            "moe_scale_scan_100pct": scale_scan,
            "deep_tensors": deep_results,
            "mlp_2gemm": mlp_results,
            "all_layer_scan": layer_scan,
        }


def run_self_test() -> int:
    """Verify FP8_143 RHNE, FP6_E3M2 exactness in FP8_143, and FWHT orthogonality."""
    # 1. Every finite Gaudi 2 fp8_143 byte round-trips identically through LUT -> RHNE.
    for b in range(256):
        e = (b >> 3) & 0x0F
        if e == 15:
            continue
        val = G2_FP8_LUT[b]
        got = int(f32_to_g2_fp8_143_rhne(np.array([val], dtype=np.float32))[0])
        if (b & 0x7F) == 0:
            if (got & 0x7F) != 0:
                raise ValueError(f"fp8 zero roundtrip mismatch byte {b:#x} got={got:#x}")
        elif got != b:
            raise ValueError(f"fp8 roundtrip mismatch byte {b:#x} val={val} got={got:#x}")
    # 2. Every single one of the 64 OCP FP6_E3M2 values is 100% BIT-EXACT in Gaudi 2 fp8_143!
    q6_as_f8 = f32_to_g2_fp8_143_rhne(FP6_E3M2_LUT)
    rt = G2_FP8_LUT[q6_as_f8]
    if not np.array_equal(rt, FP6_E3M2_LUT):
        raise ValueError("FP6_E3M2 not bit-exact in Gaudi 2 fp8_143!")
    # 3. FWHT exact orthogonality across block sizes & sign modes.
    rng = np.random.default_rng(0)
    x = rng.standard_normal((8, 512), dtype=np.float32)
    w = rng.standard_normal((16, 512), dtype=np.float32)
    y_ref = x @ w.T
    for bh in (128, 256, 512):
        for sm in ("none", "knuth", "knuth_blk"):
            xr = fwht_last_axis(x, bh, sm)
            wr = fwht_last_axis(w, bh, sm)
            rel = float(np.linalg.norm(y_ref - xr @ wr.T) / np.linalg.norm(y_ref))
            if rel >= 1e-5:
                raise ValueError(f"FWHT orthogonality failed bh={bh} sm={sm} rel={rel}")
    # 4. Synthetic K-block outlier weight (32x jump in one K-block) is flattened by FWHT!
    wo = rng.standard_normal((128, 1024), dtype=np.float32)
    wo[:, :128] *= 32.0
    sp0 = block128_scale_spread(wo)["max_over_med_max"]
    sp1 = block128_scale_spread(fwht_last_axis(wo, 1024, "knuth"))["max_over_med_max"]
    if not (sp0 > 20.0 and sp1 < 2.0):
        raise ValueError(f"FWHT failed to flatten outlier: {sp0} -> {sp1}")
    print(f"[PASS] banz_fwht_fp8_audit self-test OK (outlier spread {sp0:.2f}x -> {sp1:.2f}x)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Read-only FWHT + diagonal s_k + FP6 audit for .bnzw packs")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic unit tests and exit")
    ap.add_argument("--glm", type=str, default="", help="Path to GLM-5.3 rank0.bnzw")
    ap.add_argument("--qwen", type=str, default="", help="Path to Qwen4 rank0.bnzw")
    ap.add_argument("--raw-ocp", action="store_true", help="Decode FP8 bytes as unshifted OCP E4M3FN")
    ap.add_argument("--out-json", type=str, default="", help="Optional output JSON report path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()
    if not args.glm and not args.qwen:
        ap.error("Provide --self-test, --glm, and/or --qwen")

    # Always run quick self-test invariant before touching real packs.
    run_self_test()
    report: dict[str, Any] = {
        "schema": "banz_fwht_fp8_audit_v1",
        "cos_go_threshold": COS_GO_THRESHOLD,
        "models": {},
    }
    if args.glm:
        report["models"]["glm53"] = audit_model(args.glm, "glm53", raw_ocp=args.raw_ocp)
    if args.qwen:
        report["models"]["qwen4"] = audit_model(args.qwen, "qwen4", raw_ocp=args.raw_ocp)

    # Compute crisp overall GO / NO-GO summary
    verdicts: dict[str, Any] = {}
    for mk, mdata in report["models"].items():
        sm = mdata["all_layer_scan"]["summary_moe_worst"]
        wo_min = sm["fw_wo"]["min_cos"]
        wo_p50 = sm["fw_wo"]["p50_cos"]
        f8_min = sm["fw_f8"]["min_cos"]
        f8_p50 = sm["fw_f8"]["p50_cos"]
        o8_c2_min = sm["c2_o8"]["min_cos"]
        o8_fw_min = sm["fw_o8"]["min_cos"]
        verdicts[mk] = {
            "fwht_weight_only_min_cos": wo_min,
            "fwht_weight_only_p50_cos": wo_p50,
            "fwht_weight_only_ge_09995_all": wo_min >= COS_GO_THRESHOLD,
            "fwht_fp8xfp8_gauss_min_cos": f8_min,
            "fwht_fp8xfp8_gauss_p50_cos": f8_p50,
            "naive_c2_fp8xfp8_out600_min_cos": o8_c2_min,
            "fwht_fp8xfp8_out600_min_cos": o8_fw_min,
            "out600_error_reduction_x": round(
                (1.0 - o8_c2_min) / max(1.0 - o8_fw_min, 1e-12), 2
            ),
        }
    report["verdicts"] = verdicts
    print("\n================ SUMMARY VERDICTS ================", flush=True)
    print(json.dumps(verdicts, indent=2), flush=True)

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Saved JSON report to {out_p} ({out_p.stat().st_size} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
