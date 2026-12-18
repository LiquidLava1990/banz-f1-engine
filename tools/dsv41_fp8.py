"""FP8 E4M3 block weights of DeepSeek V4.1 Flash 1214 that model.py runs in BF16.

model.py builds every wo_a in bfloat16 and convert.py dequantizes the checkpoint's E4M3 codes with their E8M0 block
scales (32 x 32 or 128 x 128) and drops the scale. An E4M3 value has at most 4 significant bits and an E8M0 scale is
a power of two, so the product is exact in FP32 and, above BF16's subnormal range, exact in BF16: there convert.py's
round to nearest changes nothing. dequant_blocks_bf16() returns those BF16 bits and refuses every value BF16 cannot
hold exactly (NaN codes, overflow, a product under BF16's normal range that would round), so a pack written with it
holds convert.py's tensor bit for bit."""
from __future__ import annotations

import numpy as np

from dsv41_fp4 import e8m0_to_f32

BLOCKS = ((32, 32), (128, 128))  # the wo_a block shapes convert.py accepts


def _e4m3fn_table() -> np.ndarray:
    """E4M3FN code -> float32 (bias 7, no infinities; 0x7F and 0xFF are NaN)."""
    codes = np.arange(256)
    exp, man = (codes >> 3) & 0xF, (codes & 0x7).astype(np.float64)
    mag = np.where(exp == 0, man / 8.0 * 2.0**-6, (1.0 + man / 8.0) * np.exp2(exp - 7.0))
    val = np.where(codes & 0x80, -mag, mag)
    val[(codes & 0x7F) == 0x7F] = np.nan
    return val.astype(np.float32)


_E4M3FN = _e4m3fn_table()


def block_shape(weight_shape: tuple[int, ...], scale_shape: tuple[int, ...]) -> tuple[int, int]:
    """(rows, cols) of one scale block; only whole 32 x 32 or 128 x 128 blocks, as convert.py asserts."""
    if len(weight_shape) != 2 or len(scale_shape) != 2 or 0 in scale_shape:
        raise ValueError(f"FP8 block dequant takes 2-D weight and scale, got {weight_shape} and {scale_shape}")
    (rows, cols), (s_rows, s_cols) = weight_shape, scale_shape
    if rows % s_rows or cols % s_cols or (rows // s_rows, cols // s_cols) not in BLOCKS:
        raise ValueError(f"weight {weight_shape} over scale {scale_shape} is not whole 32 x 32 or 128 x 128 blocks")
    return rows // s_rows, cols // s_cols


def dequant_blocks_bf16(weight: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """BF16 bits (uint16, the weight's shape) of E4M3FN `weight` codes (uint8 [rows, cols]) times their E8M0 `scale`
    codes (uint8 [rows / block, cols / block]); exact, or ValueError naming why not."""
    w_u8, s_u8 = np.asarray(weight, dtype=np.uint8), np.asarray(scale, dtype=np.uint8)
    bo, bi = block_shape(w_u8.shape, s_u8.shape)
    if ((w_u8 & 0x7F) == 0x7F).any():
        raise ValueError("NaN code (0x7F or 0xFF) in an E4M3FN weight")
    s = e8m0_to_f32(s_u8)  # refuses the E8M0 NaN byte (0xFF) with its own message
    rows, cols = w_u8.shape
    with np.errstate(over="ignore", under="ignore"):  # both are checked exactly below, never left to a warning
        prod = (_E4M3FN[w_u8].reshape(rows // bo, bo, cols // bi, bi) * s[:, None, :, None]).reshape(rows, cols)
    if not np.isfinite(prod).all():
        raise ValueError("an E4M3 value times its E8M0 scale is not finite in FP32")
    bits = np.ascontiguousarray(prod, dtype=np.float32).view(np.uint32)
    if (bits & 0xFFFF).any():
        raise ValueError("an E4M3 value times its E8M0 scale would round in BF16 (under its normal range)")
    return (bits >> 16).astype(np.uint16)
