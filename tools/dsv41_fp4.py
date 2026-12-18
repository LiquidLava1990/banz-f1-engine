"""FP4 E2M1 experts and E8M0 scales of DeepSeek V4.1 Flash 1214: the lossless expand references.

Checkpoint storage: I8 [out, in/2], two E2M1 codes per byte, low nibble = even element (convert.py FP4_TABLE
order), with F8_E8M0 scales [out, in/32] along K. Every E2M1 value is an E4M3 value with exponent field <= 9, so
the byte-for-code expand below is exact in both OCP E4M3FN (max 448) and Gaudi 2 FP8-143 (max 240) and keeps the
per-32 scales unchanged. Folding scales into 32x32 blocks (convert.py cast_e2m1fn_to_e4m3fn) is exact only per
element; fold_exact_blocks() measures it instead of assuming it."""
from __future__ import annotations

import numpy as np

# E2M1 code -> E4M3 byte (bias 7): 0.5 0x30, 1 0x38, 1.5 0x3C, 2 0x40, 3 0x44, 4 0x48, 6 0x4C; code 8 is -0 (0x80)
E4M3_OF_FP4 = np.array(
    [0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C, 0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC], dtype=np.uint8
)
FP4_F32 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], np.float32)
_BYTE = np.arange(256)
_PAIR_E4M3 = (E4M3_OF_FP4[_BYTE & 0x0F].astype(np.uint16) | (E4M3_OF_FP4[_BYTE >> 4].astype(np.uint16) << 8)).astype("<u2")
_FP4_OF_E4M3 = np.full(256, 0xFF, dtype=np.uint8)
_FP4_OF_E4M3[E4M3_OF_FP4] = np.arange(16, dtype=np.uint8)
E4M3_MIN_SUBNORMAL = 2.0**-9


def _u8(arr: np.ndarray) -> np.ndarray:
    a = np.ascontiguousarray(arr)
    if a.dtype.itemsize != 1:
        raise TypeError(f"expected a 1 byte dtype, got {a.dtype}")
    return a.view(np.uint8)


def fp4_bytes_to_e4m3(arr: np.ndarray) -> np.ndarray:
    """[..., K/2] FP4 bytes -> [..., K] E4M3 bytes, element 2i from the low nibble. Lossless, invertible."""
    u8 = _u8(arr)
    return _PAIR_E4M3[u8].view(np.uint8).reshape(*u8.shape[:-1], u8.shape[-1] * 2)


def e4m3_to_fp4_bytes(arr: np.ndarray) -> np.ndarray:
    """Inverse of fp4_bytes_to_e4m3; a byte that is not an expanded FP4 code is an error."""
    codes = _FP4_OF_E4M3[_u8(arr)]
    if codes.shape[-1] % 2 or (codes == 0xFF).any():
        raise ValueError("not an FP4-expanded E4M3 tensor (odd width or a byte outside the 16 expanded codes)")
    pairs = codes.reshape(*codes.shape[:-1], -1, 2)
    return (pairs[..., 0] | (pairs[..., 1] << 4)).astype(np.uint8)


def e8m0_to_f32(scale: np.ndarray) -> np.ndarray:
    """ue8m0 bytes -> exact fp32 powers of two (2^(e - 127)); 0xFF (NaN) is refused."""
    u8 = _u8(scale)
    if (u8 == 0xFF).any():
        raise ValueError("E8M0 NaN byte (0xFF) in a scale tensor")
    return np.ldexp(np.float32(1.0), u8.astype(np.int32) - 127).astype(np.float32)


def expand_fp4_f32(weight: np.ndarray, scale: np.ndarray, block: int = 32) -> np.ndarray:
    """Dequant used by the MoE path: FP4 value x 2^(e-127) per `block` along K, fp32, exact."""
    u8 = _u8(weight)
    vals = np.stack([FP4_F32[u8 & 0x0F], FP4_F32[u8 >> 4]], axis=-1).reshape(*u8.shape[:-1], u8.shape[-1] * 2)
    s = e8m0_to_f32(scale)
    if s.shape != (vals.shape[0], vals.shape[-1] // block):
        raise ValueError(f"scale {s.shape} does not fit weight {vals.shape} at block {block}")
    return (vals.reshape(vals.shape[0], -1, block) * s[..., None]).reshape(vals.shape)


def fold_spread(scale: np.ndarray, block: int = 32) -> np.ndarray:
    """Per 32x32 block: binades between the largest and smallest per-row scale (what a block fold must absorb)."""
    e = _u8(scale).astype(np.int32)
    rows = e.reshape(e.shape[0] // block, block, e.shape[1])
    return rows.max(axis=1) - rows.min(axis=1)


def fold_exact_blocks(weight: np.ndarray, scale: np.ndarray, offset_bits: int, fp8_max: float, block: int = 32) -> np.ndarray:
    """True where folding the block's per-row scales into one block scale (max / 2^offset_bits, as convert.py) keeps
    every element exact in E4M3: each value times 2^(offset_bits - d) must be on the E4M3 grid and <= fp8_max."""
    u8 = _u8(weight)
    mags = np.abs(np.stack([FP4_F32[u8 & 0x0F], FP4_F32[u8 >> 4]], axis=-1).reshape(u8.shape[0], -1)).astype(np.float64)
    e = _u8(scale).astype(np.int32)
    out_b, k_b = e.shape[0] // block, e.shape[1]
    d = e.reshape(out_b, block, k_b).max(axis=1, keepdims=True) - e.reshape(out_b, block, k_b)
    shift = np.repeat((offset_bits - d).reshape(e.shape), block, axis=1)
    scaled = np.ldexp(mags, shift)
    sub = scaled < 2.0**-6
    on_grid = np.where(sub, np.mod(scaled, E4M3_MIN_SUBNORMAL) == 0, True) & (scaled <= fp8_max)
    return on_grid.reshape(out_b, block, k_b, block).all(axis=(1, 3))


def g2_shift_audit(weight: np.ndarray, scale: np.ndarray, block: int = 32) -> dict[str, int]:
    """Dense OCP E4M3FN weights [N, K] with ue8m0 [N/32, K/32] scales on Gaudi 2 (FP8-143 has no finite exponent
    15). Counts 32x32 blocks holding exponent 15 bytes (|v| 256..448) and how many survive an exact halving of
    every code (scale + 1): a code halves exactly unless it drops a set bit at the bottom of the subnormal grid."""
    u8 = _u8(weight)
    n_b, k_b = u8.shape[0] // block, u8.shape[1] // block
    blocks = u8[: n_b * block, : k_b * block].reshape(n_b, block, k_b, block).transpose(0, 2, 1, 3).reshape(n_b, k_b, -1)
    exp, man = (blocks >> 3) & 0x0F, blocks & 0x07
    has15 = (exp == 15).any(axis=-1)
    lossy = ((exp == 0) & (man & 1).astype(bool)) | ((exp == 1) & (man & 1).astype(bool))
    exact = has15 & ~lossy.any(axis=-1)
    s = _u8(scale)[:n_b, :k_b]
    return {"blocks": int(has15.size), "exp15_blocks": int(has15.sum()), "shift_exact": int(exact.sum()),
            "scale_overflow": int((has15 & (s >= 254)).sum())}
