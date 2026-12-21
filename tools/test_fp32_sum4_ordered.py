"""CPU bit-exact reference tests for kernels/src/banz_fp32_sum4_ordered.c."""

from __future__ import annotations

import re
import struct
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_PATH = REPO_ROOT / "kernels" / "src" / "banz_fp32_sum4_ordered.c"
TILE_LANES = 64
CANARY_U32 = np.uint32(0xDEADBEEF)
SIZES = (1, 17, 63, 64, 65, 5120, 7168)


def f32_from_u32(bits: int) -> np.float32:
    """Reinterpret a 32-bit unsigned integer as an IEEE-754 binary32 scalar."""
    return np.frombuffer(struct.pack("<I", bits & 0xFFFFFFFF), dtype=np.float32)[0]


def u32_of(val: np.ndarray) -> np.ndarray:
    """Return a uint32 bit view of a contiguous float32 array."""
    return np.ascontiguousarray(val, dtype=np.float32).view(np.uint32)


def assert_fp32_bit_exact(got: np.ndarray, exp: np.ndarray) -> None:
    """Assert identical IEEE-754 bits for non-NaN lanes and NaN-for-NaN otherwise."""
    assert got.dtype == np.float32 and exp.dtype == np.float32
    assert got.shape == exp.shape
    got_nan = np.isnan(got)
    exp_nan = np.isnan(exp)
    assert np.array_equal(got_nan, exp_nan), f"NaN mask mismatch: {got_nan} vs {exp_nan}"
    mask = ~exp_nan
    assert np.array_equal(u32_of(got)[mask], u32_of(exp)[mask])


def sum4_ordered_scalar_ref(
    r0: np.ndarray, r1: np.ndarray, r2: np.ndarray, r3: np.ndarray, n: int
) -> np.ndarray:
    """Exact rank-order left-associative scalar FP32 sum matching rank_order_collective."""
    out = np.empty(n, dtype=np.float32)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for i in range(n):
            acc = np.float32(r0[i]) + np.float32(r1[i])
            acc = acc + np.float32(r2[i])
            acc = acc + np.float32(r3[i])
            out[i] = acc
    return out


def sum4_ordered_kernel_sim(
    r0: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    out: np.ndarray,
    n: int,
    slices: Sequence[tuple[int, int]] | None = None,
) -> None:
    """Simulate banz_fp32_sum4_ordered.c across 64-lane tiles and odd partial tails."""
    if n <= 0 or min(len(r0), len(r1), len(r2), len(r3), len(out)) < n:
        return
    total_tiles = (n + TILE_LANES - 1) >> 6
    full_tiles = n >> 6
    work: Iterable[tuple[int, int]] = [(0, total_tiles)] if slices is None else slices
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for begin, size in work:
            t_end = min(begin + size, total_tiles)
            fast_end = min(t_end, full_tiles)
            tile = max(begin, 0)
            while tile < fast_end:
                col = tile << 6
                _sim_tile(r0, r1, r2, r3, out, col, TILE_LANES)
                tile += 1
            if tile < t_end:
                col = tile << 6
                valid = min(TILE_LANES, n - col)
                if valid > 0:
                    _sim_tile(r0, r1, r2, r3, out, col, valid)


def _sim_tile(
    r0: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    r3: np.ndarray,
    out: np.ndarray,
    col: int,
    valid: int,
) -> None:
    """Load all four rank slices first (in-place safe), then add sequentially."""
    v0 = np.array(r0[col : col + valid], dtype=np.float32, copy=True)
    v1 = np.array(r1[col : col + valid], dtype=np.float32, copy=True)
    v2 = np.array(r2[col : col + valid], dtype=np.float32, copy=True)
    v3 = np.array(r3[col : col + valid], dtype=np.float32, copy=True)
    s = v0 + v1
    s = s + v2
    s = s + v3
    out[col : col + valid] = s


def _make_canary_out(n: int, pad: int = 128) -> np.ndarray:
    """Allocate a float32 output buffer filled with a sentinel bit pattern."""
    return np.full(n + pad, f32_from_u32(int(CANARY_U32)), dtype=np.float32)


def _partition_tiles(total_tiles: int, workers: int = 24) -> list[tuple[int, int]]:
    """Split a tile range across workers, including trailing empty slices."""
    chunk = max(1, (total_tiles + workers - 1) // workers)
    return [(i * chunk, chunk) for i in range(workers)]


def test_kernel_source_contract() -> None:
    """Verify the TPC-C kernel exposes the required ABI and sequential add order."""
    src = KERNEL_PATH.read_text(encoding="utf-8")
    assert "void main(tensor r0, tensor r1, tensor r2, tensor r3, tensor out, int n)" in src
    adds = re.findall(r"v_f32_add_b\s*\([^;]+\)", src)
    assert len(adds) == 3, f"Expected exactly 3 sequential v_f32_add_b calls, got {len(adds)}"
    assert "v_f32_add_b(v0, v1)" in adds[0]
    assert "v_f32_add_b(s, v2)" in adds[1]
    assert "v_f32_add_b(s, v3)" in adds[2]
    assert "v_f32_ld_tnsr_partial_b" in src
    assert "v_f32_st_tnsr_partial" in src
    for line in src.splitlines():
        if "v_f32_st_tnsr" in line and not line.strip().startswith("//"):
            assert "SW_L0CS" not in line


@pytest.mark.parametrize("n", SIZES)
def test_random_sizes_bit_exact_and_no_oob(n: int) -> None:
    """Match scalar left-associative FP32 sum bit-for-bit across full and odd sizes."""
    rng = np.random.default_rng(20261217 + n)
    ranks = [rng.standard_normal(n).astype(np.float32) * np.float32(3.7) for _ in range(4)]
    expected = sum4_ordered_scalar_ref(*ranks, n)

    out = _make_canary_out(n)
    sum4_ordered_kernel_sim(*ranks, out, n)
    assert_fp32_bit_exact(out[:n], expected)
    assert np.all(u32_of(out[n:]) == CANARY_U32)

    sharded = _make_canary_out(n)
    total_tiles = (n + TILE_LANES - 1) >> 6
    sum4_ordered_kernel_sim(*ranks, sharded, n, slices=_partition_tiles(total_tiles))
    assert_fp32_bit_exact(sharded[:n], expected)
    assert np.all(u32_of(sharded[n:]) == CANARY_U32)


def test_cancellation_proves_left_associative_order() -> None:
    """Verify cases where tree reassociation (r0+r3)+(r1+r2) differs from ((r0+r1)+r2)+r3."""
    fmax = np.finfo(np.float32).max
    eps_half = np.float32(2.0 ** -24)
    cases = [
        (np.float32(1.0e20), np.float32(1.0), np.float32(1.0), np.float32(-1.0e20), np.float32(0.0)),
        (np.float32(1.0e20), np.float32(1.0), np.float32(-1.0e20), np.float32(0.0), np.float32(0.0)),
        (np.float32(1.0), eps_half, eps_half, np.float32(0.0), np.float32(1.0)),
        (np.float32(2.0 ** 24), np.float32(0.0), np.float32(0.5), np.float32(0.5), np.float32(2.0 ** 24)),
        (fmax, fmax, -fmax, np.float32(0.0), np.float32(np.inf)),
    ]
    r0 = np.array([c[0] for c in cases], dtype=np.float32)
    r1 = np.array([c[1] for c in cases], dtype=np.float32)
    r2 = np.array([c[2] for c in cases], dtype=np.float32)
    r3 = np.array([c[3] for c in cases], dtype=np.float32)
    want = np.array([c[4] for c in cases], dtype=np.float32)

    out = _make_canary_out(len(cases))
    sum4_ordered_kernel_sim(r0, r1, r2, r3, out, len(cases))
    assert_fp32_bit_exact(out[: len(cases)], want)
    assert_fp32_bit_exact(out[: len(cases)], sum4_ordered_scalar_ref(r0, r1, r2, r3, len(cases)))

    with np.errstate(over="ignore", invalid="ignore"):
        alt_outer = (r0 + r3) + (r1 + r2)
    assert not np.array_equal(u32_of(alt_outer), u32_of(want))
    assert u32_of(alt_outer[0]) != u32_of(want[0])
    assert u32_of(alt_outer[2]) != u32_of(want[2])


def test_signed_zeros_inf_nan_and_subnormals() -> None:
    """Verify IEEE-754 +0/-0 sign bits, NaN propagation, infinities, and subnormals."""
    pz = f32_from_u32(0x00000000)
    nz = f32_from_u32(0x80000000)
    pinf = f32_from_u32(0x7F800000)
    ninf = f32_from_u32(0xFF800000)
    qnan = f32_from_u32(0x7FC00001)
    min_sub = f32_from_u32(0x00000001)
    max_sub = f32_from_u32(0x007FFFFF)
    min_norm = f32_from_u32(0x00800000)
    one = np.float32(1.0)
    cases = [
        (nz, nz, nz, nz, 0x80000000),
        (nz, nz, nz, pz, 0x00000000),
        (pz, nz, nz, nz, 0x00000000),
        (one, -one, nz, nz, 0x00000000),
        (pinf, one, np.float32(2.0), np.float32(3.0), 0x7F800000),
        (ninf, one, np.float32(-2.0), pz, 0xFF800000),
        (min_sub, min_sub, min_sub, min_sub, 0x00000004),
        (max_sub, min_sub, pz, pz, 0x00800000),
        (min_norm, -max_sub, pz, pz, 0x00000001),
        (-min_sub, -min_sub, min_sub, min_sub, 0x00000000),
        (-min_sub, pz, pz, pz, 0x80000001),
    ]
    r0 = np.array([c[0] for c in cases] + [qnan, pinf, one], dtype=np.float32)
    r1 = np.array([c[1] for c in cases] + [one, ninf, qnan], dtype=np.float32)
    r2 = np.array([c[2] for c in cases] + [pz, pz, pz], dtype=np.float32)
    r3 = np.array([c[3] for c in cases] + [pz, pz, pz], dtype=np.float32)
    out = _make_canary_out(len(r0))
    sum4_ordered_kernel_sim(r0, r1, r2, r3, out, len(r0))
    exp_bits = np.array([c[4] for c in cases], dtype=np.uint32)
    assert np.array_equal(u32_of(out[: len(cases)]), exp_bits)
    assert np.all(np.isnan(out[len(cases) : len(r0)]))
    assert np.all(u32_of(out[len(r0) :]) == CANARY_U32)


@pytest.mark.parametrize("alias_rank", (0, 1, 2, 3))
def test_in_place_aliasing_matches_out_of_place(alias_rank: int) -> None:
    """Ensure aliasing out with any rank buffer yields identical results."""
    n = 131
    rng = np.random.default_rng(700 + alias_rank)
    base = [rng.standard_normal(n).astype(np.float32) for _ in range(4)]
    expected = sum4_ordered_scalar_ref(*base, n)
    ranks = [arr.copy() for arr in base]
    sum4_ordered_kernel_sim(*ranks, ranks[alias_rank], n)
    assert_fp32_bit_exact(ranks[alias_rank], expected)


def test_fail_closed_invalid_bounds() -> None:
    """Zero/negative n or undersized tensor descriptors must leave output untouched."""
    ok = np.ones(64, dtype=np.float32)
    short = np.ones(16, dtype=np.float32)
    out = _make_canary_out(64, pad=0)
    sum4_ordered_kernel_sim(ok, ok, ok, ok, out, 0)
    sum4_ordered_kernel_sim(ok, ok, ok, ok, out, -5)
    sum4_ordered_kernel_sim(short, ok, ok, ok, out, 64)
    sum4_ordered_kernel_sim(ok, ok, ok, short, out, 64)
    assert np.all(u32_of(out) == CANARY_U32)
