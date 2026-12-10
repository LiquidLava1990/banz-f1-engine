#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU Math Oracle + Gaudi 2 64-lane TPC ISA micro-simulator for banz_splitkv_int4_attn_bf16.c.

Verifies:
  1. Exact 64-lane Gaudi 2 hardware permutations & pure-VPU math from banz_splitkv_int4_attn_bf16.c:
     - SW_UNPACK | SW_UNPCK_4_TO_8, sign-extend i4->i8
     - SWZ v_convert_i8_to_bf16_all_b(si, 0) vs LIN convert_char256_to_bfloat256(si, SW_LINEAR)
     - v_bf16_mac_acc32_b even/odd FP32 accumulators (g128/g256 layout-independent; g32/g64 gated)
     - Dual-group g32/g64/g128/g256 scale broadcast shuffle masks (sc_idx_lo, sc_idx_hi)
     - 19-op skv_reduce4_f32 butterfly reduction + SKV_ROT_DG
     - Intra-group skv_zip_even_odd_f32 inverse even/odd unzip
     - Pure-VPU tpc_exp_f32_safe, tpc_scalar_exp_f32_safe, tpc_rcp_nonneg_f32
  2. P1-2 config gating & bad_cfg qNaN sentinel (0x7FC00000):
     - g128 and g256 allowed by default (both auto group_size=0 and explicit)
     - g32 and g64 REJECTED unless SKV_FLAG_ALLOW_SUB128_G (bit 3, 0x8) is set
     - Rejects invalid D, mode, H_q % H_kv != 0, non-pow2 group_size, undersized scales
  3. Qwen4 D=256 (mode=0 separate K/V GQA, 4Q:1KV, plus 16Q:2KV, 2Q:1KV, 3Q:1KV):
     - B=1, 8; L=512, 4096; num_splits=1, 3, 24; LIN & SWZ; g256, g128, plus opt-in g64, g32
     - Also validates FP32 tolerance vs BF16-rounded dequant (banz_int4_kv_dequant_bf16 path)
  4. GLM-5.3 D=512 (mode=1 shared latent K==V absorbed MLA, qk_rope=0, 16Q:1KV):
     - B=1, 8; L=2500; dense & sparse idx_table (K_sparse=2176 w/ -1 pad);
     - num_splits=1, 6, 24; LIN & SWZ; g256 & opt-in g32
  5. Compatibility with attn_online_finalize_bf16.o (num_splits=1 EMIT_PARTIAL & mode=2 EMIT_PARTIAL)
  6. Q/O-side FWHT-128 mathematical identity with 25x outlier spike (both sign_mode=0 and +1/-1):
     - inv_FWHT(Attn(FWHT(Q), INT4(FWHT(K)), INT4(FWHT(V)))) vs
       Attn(Q, inv_FWHT(INT4(FWHT(K))), inv_FWHT(INT4(FWHT(V)))) -> cos >= 0.999999
  7. Edge cases: seq_len=0, 1, 129, non-pow2 block_tokens=100, empty splits (m=-inf, l=0, out=0),
     all -1 sparse indices, mixed empty/valid sparse splits, extreme negative logits (-7680),
     unmapped block_table holes (-1), num_splits=70 (>64 splits).
"""

import math
import time
import numpy as np

NEG_INF_U32 = np.uint32(0xFF800000)
QNAN_U32 = np.uint32(0x7FC00000)
NEG_INF_F32 = np.float32(-np.inf)
FWHT_KNUTH_HASH = np.uint32(2654435761)

SKV_FLAG_SWIZZLED = 1
SKV_FLAG_EMIT_PARTIAL = 2
SKV_FLAG_WRITE_ML_ON_DIRECT = 4
SKV_FLAG_ALLOW_SUB128_G = 8
SKV_FLAG_L0_CACHE = 16


def f32_to_bf16_f32(x: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> BF16 -> FP32."""
    a = np.asarray(x, dtype=np.float32)
    u = a.view(np.uint32).copy()
    is_nan = (u & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rounding = np.uint32(0x7FFF) + lsb
    u_r = (u + rounding) & np.uint32(0xFFFF0000)
    u_out = np.where(is_nan, (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000), u_r)
    return u_out.view(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(af, bf) / (na * nb))


def max_abs_err(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


# ---- Exact config gate mirror of banz_splitkv_int4_attn_bf16.c ----

def validate_kernel_config(
    d_head: int,
    h_q: int,
    num_b: int,
    h_kv: int,
    mode: int,
    num_splits: int,
    ks_d0: int,
    group_size: int,
    flags: int,
) -> tuple:
    """Returns (ok, scale_kind_or_neg1). Mirrors main() bad_cfg checks."""
    if mode not in (0, 1):
        return False, -1
    if d_head not in (256, 512) or h_q <= 0 or num_b <= 0 or num_splits <= 0:
        return False, -1
    if h_kv <= 0 or h_q < h_kv or (h_q % h_kv) != 0 or ks_d0 <= 0:
        return False, -1
    num_tiles = d_head >> 8
    if group_size == 0:
        if ks_d0 < num_tiles or ks_d0 > (num_tiles << 3) or (ks_d0 & (ks_d0 - 1)) != 0:
            return False, -1
        lsb = (ks_d0 & -ks_d0).bit_length() - 1
        scale_kind = lsb - (num_tiles - 1)
    else:
        if group_size < 32 or group_size > 256 or (group_size & (group_size - 1)) != 0:
            return False, -1
        lsb = (group_size & -group_size).bit_length() - 1
        scale_kind = 8 - lsb
    # P1-2 gate: reject g64 (2) and g32 (3) unless SKV_FLAG_ALLOW_SUB128_G is set
    if scale_kind >= 2 and (flags & SKV_FLAG_ALLOW_SUB128_G) == 0:
        return False, -1
    scales_per_head = num_tiles << scale_kind
    if ks_d0 < scales_per_head:
        return False, -1
    return True, scale_kind


# ---- Exact Gaudi 2 TPC pure-VPU math from kernels/common/tpc_math_safe.h ----

def tpc_exp_f32_safe_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    xabs = x.view(np.uint32) & np.uint32(0x7FFFFFFF)
    with np.errstate(invalid="ignore"):
        xc = np.minimum(np.maximum(x, np.float32(-87.33654022)), np.float32(88.37626266))
        ni = np.rint(xc * np.float32(1.4426950408889634)).astype(np.int32)
        nf = ni.astype(np.float32)
        r = xc - nf * np.float32(6.9314575195e-01)
        r = r - nf * np.float32(1.4286067653e-06)
        r2 = r * r
        r4 = r2 * r2
        q0 = r2 * np.float32(1.3875052100e-03) + (r * np.float32(8.3728292957e-03) + np.float32(4.1667692363e-02))
        q1 = r2 * (r * np.float32(1.6666479409e-01) + np.float32(4.9999994040e-01)) + (r + np.float32(1.0))
        mant = r4 * q0 + q1
        res = (mant.view(np.int32) + (ni << np.int32(23))).view(np.float32)
        res = np.where(x < np.float32(-87.33654022), np.float32(0.0), res)
        res = np.where(x > np.float32(88.72283911), np.float32(np.inf), res)
        res = np.where(xabs > np.uint32(0x7F800000), x, res)
    return res.astype(np.float32)


def tpc_scalar_exp_f32_safe_py(x: float) -> np.float32:
    xf = np.float32(x)
    if np.isnan(xf):
        return xf
    if xf < np.float32(-87.33654022):
        return np.float32(0.0)
    if xf > np.float32(88.72283911):
        return np.float32(np.inf)
    xc = np.minimum(xf, np.float32(88.37626266))
    ni = np.int32(np.rint(xc * np.float32(1.4426950408889634)))
    nf = np.float32(ni)
    r = np.float32(xc - nf * np.float32(0.693145751953125) - nf * np.float32(1.428606765330187e-6))
    r2 = np.float32(r * r)
    r4 = np.float32(r2 * r2)
    p = np.float32(
        (np.float32(1.0) + r)
        + r2 * (np.float32(0.5) + np.float32(0.1666666716337204) * r)
        + r4 * (
            np.float32(0.0416666679084301)
            + (np.float32(0.008333333767950535) + np.float32(0.0013888889225199819) * r) * r
        )
    )
    bits = np.int32(np.array(p, dtype=np.float32).view(np.int32))
    out = np.array(bits + (ni << np.int32(23)), dtype=np.int32).view(np.float32)
    return np.float32(out)


def tpc_rcp_nonneg_f32_np(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    xbits = x.view(np.uint32)
    xabs = xbits & np.uint32(0x7FFFFFFF)
    x_fin = np.where(xbits > np.uint32(0x7F7FFFFF), np.float32(1.0), x)
    safe = np.where(x > np.float32(0.0), x_fin, np.float32(1.0))
    sbits = safe.view(np.uint32)
    scaled = np.where(sbits > np.uint32(0x7DFFFFFF), safe * np.float32(0.0625), safe)
    y = (np.int32(0x7EF127EA) - scaled.view(np.int32)).view(np.float32)
    for _ in range(3):
        y = y * (np.float32(1.0) - scaled * y) + y
    y = np.where(sbits > np.uint32(0x7DFFFFFF), y * np.float32(0.0625), y)
    y = np.where(xbits == np.uint32(0x7F800000), np.float32(0.0), y)
    y = np.where(x > np.float32(0.0), y, np.float32(0.0))
    y = np.where(xabs > np.uint32(0x7F800000), x, y)
    return y.astype(np.float32)


# ---- Exact 64-lane Gaudi 2 TPC ISA primitive simulator ----

def g2_mov_dg(src: np.ndarray, sdg: tuple, weg: tuple, income: np.ndarray) -> np.ndarray:
    out = income.copy() if income is not None else np.zeros(64, dtype=np.float32)
    for d in range(4):
        s = sdg[d]
        w = weg[d]
        if w & 1:
            out[d * 16 : d * 16 + 8] = src[s * 16 : s * 16 + 8]
        if w & 2:
            out[d * 16 + 8 : d * 16 + 16] = src[s * 16 + 8 : s * 16 + 16]
    return out


def g2_mov_group(src: np.ndarray, g0_en: bool, g1_en: bool, income: np.ndarray) -> np.ndarray:
    out = income.copy() if income is not None else np.zeros(64, dtype=np.float32)
    for d in range(4):
        if g0_en:
            out[d * 16 : d * 16 + 8] = src[d * 16 + 8 : d * 16 + 16]
        if g1_en:
            out[d * 16 + 8 : d * 16 + 16] = src[d * 16 : d * 16 + 8]
    return out


def g2_shuffle_f32_intragroup(src: np.ndarray, idx_byte: np.ndarray, income: np.ndarray) -> np.ndarray:
    out = income.copy() if income is not None else np.zeros(64, dtype=np.float32)
    for l in range(64):
        b = int(idx_byte[l])
        if b & 0x80:
            dg = l // 16
            sg = (b >> 5) & 1
            dst_g = (l // 8) & 1
            assert sg == dst_g, f"Expected strictly intra-group shuffle at lane {l}: sg={sg}, dst_g={dst_g}"
            elem = b & 7
            out[l] = src[dg * 16 + sg * 8 + elem]
    return out


def g2_skv_bcast_g0(sv: np.ndarray) -> np.ndarray:
    d = g2_mov_dg(sv, (0, 0, 0, 0), (3, 3, 3, 3), None)
    return g2_mov_group(d, False, True, d)


def g2_skv_reduce4(s0, s1, s2, s3):
    lid = np.arange(64, dtype=np.uint32)
    g8 = lid & 7
    grp_bit = (lid & 8) << 2
    m4 = 0x80 | grp_bit | (g8 ^ 4)
    m2 = 0x80 | grp_bit | (g8 ^ 2)
    m1 = 0x80 | grp_bit | (g8 ^ 1)
    a01 = g2_mov_dg(s1, (0, 0, 0, 1), (0, 0, 3, 3), s0)
    b01 = g2_mov_dg(s0, (2, 3, 0, 0), (3, 3, 0, 0), s1)
    p01 = a01 + b01
    a23 = g2_mov_dg(s3, (0, 0, 0, 1), (0, 0, 3, 3), s2)
    b23 = g2_mov_dg(s2, (2, 3, 0, 0), (3, 3, 0, 0), s3)
    p23 = a23 + b23
    u = g2_mov_dg(p01, (0, 2, 0, 0), (3, 3, 0, 0), None)
    u = g2_mov_dg(p23, (0, 0, 0, 2), (0, 0, 3, 3), u)
    w = g2_mov_dg(p01, (1, 3, 0, 0), (3, 3, 0, 0), None)
    w = g2_mov_dg(p23, (0, 0, 1, 3), (0, 0, 3, 3), w)
    q = u + w
    q = q + g2_mov_group(q, True, True, None)
    q = q + g2_shuffle_f32_intragroup(q, m4, None)
    q = q + g2_shuffle_f32_intragroup(q, m2, None)
    q = q + g2_shuffle_f32_intragroup(q, m1, None)
    return q


def g2_skv_zip_even_odd(ev: np.ndarray, od: np.ndarray):
    lid = np.arange(64, dtype=np.uint32)
    g_bit = (lid & 8) << 2
    base_a = 0x80 | g_bit | ((lid & 7) >> 1)
    idx_a = base_a
    idx_b = base_a | 4
    is_odd = (lid & 1) != 0
    z_a = np.where(is_odd, g2_shuffle_f32_intragroup(od, idx_a, od), g2_shuffle_f32_intragroup(ev, idx_a, ev))
    z_b = np.where(is_odd, g2_shuffle_f32_intragroup(od, idx_b, od), g2_shuffle_f32_intragroup(ev, idx_b, ev))
    za_g1_to_g0 = g2_mov_group(z_a, True, False, z_a)
    zb_g0_to_g1 = g2_mov_group(z_b, False, True, z_b)
    lo = g2_mov_dg(z_a, (0, 0, 1, 1), (1, 0, 1, 0), None)
    lo = g2_mov_dg(za_g1_to_g0, (0, 0, 1, 1), (0, 1, 0, 1), lo)
    lo = g2_mov_dg(zb_g0_to_g1, (0, 0, 1, 1), (2, 0, 2, 0), lo)
    lo = g2_mov_dg(z_b, (0, 0, 1, 1), (0, 2, 0, 2), lo)
    hi = g2_mov_dg(z_a, (2, 2, 3, 3), (1, 0, 1, 0), None)
    hi = g2_mov_dg(za_g1_to_g0, (2, 2, 3, 3), (0, 1, 0, 1), hi)
    hi = g2_mov_dg(zb_g0_to_g1, (2, 2, 3, 3), (2, 0, 2, 0), hi)
    hi = g2_mov_dg(z_b, (2, 2, 3, 3), (0, 2, 0, 2), hi)
    return lo, hi


def g2_unpack_4_to_8_sign_extend(packed_128: np.ndarray) -> np.ndarray:
    """Simulates v_u8_ld_tnsr_b(SW_UNPACK | SW_UNPCK_4_TO_8 [| SW_L0CS]) + ((char256)(u<<4))>>4."""
    assert packed_128.shape == (128,) and packed_128.dtype == np.uint8
    u = np.empty(256, dtype=np.uint8)
    u[0::2] = packed_128 & np.uint8(0x0F)
    u[1::2] = (packed_128 >> np.uint8(4)) & np.uint8(0x0F)
    si = ((u << np.uint8(4)).view(np.int8)) >> np.int8(4)
    return si


def g2_i8_to_bf16_tile(si: np.ndarray, is_swizzled: bool):
    if is_swizzled:
        return f32_to_bf16_f32(si[0::2].astype(np.float32)), f32_to_bf16_f32(si[1::2].astype(np.float32))
    return f32_to_bf16_f32(si[0:128].astype(np.float32)), f32_to_bf16_f32(si[128:256].astype(np.float32))


def verify_isa_lane_primitives(rng: np.random.Generator) -> None:
    """Checks EVERY 64-lane Gaudi 2 TPC vector helper in banz_splitkv_int4_attn_bf16.c."""
    vecs = [rng.standard_normal(64).astype(np.float32) for _ in range(4)]
    r4 = g2_skv_reduce4(*vecs)
    for d in range(4):
        ref = float(np.sum(vecs[d], dtype=np.float64))
        assert np.all(r4[d * 16 : (d + 1) * 16] == r4[d * 16]), "DG lanes not uniform!"
        assert abs(float(r4[d * 16]) - ref) < 1e-5, f"reduce4 DG{d} mismatch"

    x128 = np.arange(128, dtype=np.float32) * 1.25 - 50.0
    ev, od = x128[0::2], x128[1::2]
    lo, hi = g2_skv_zip_even_odd(ev, od)
    assert np.array_equal(np.concatenate([lo, hi]), x128), "zip_even_odd_f32 lane mismatch!"

    lid = np.arange(64, dtype=np.uint32)
    grp_bit = (lid & 8) << 2
    dg = lid >> 4
    q256 = f32_to_bf16_f32(rng.standard_normal(256).astype(np.float32))
    k_raw = rng.standard_normal(256).astype(np.float32)
    for gs, sk in [(256, 0), (128, 1), (64, 2), (32, 3)]:
        for swz in [False, True]:
            packed, scales = pack_int4_kv(k_raw[None, :], gs, swz, bf16_round_scale=(gs == 256))
            si = g2_unpack_4_to_8_sign_extend(packed[0])
            k_lo, k_hi = g2_i8_to_bf16_tile(si, swz)
            if sk == 0:
                sc_lo = np.full(64, scales[0, 0], dtype=np.float32)
                sc_hi = sc_lo
            else:
                sv = np.zeros(64, dtype=np.float32)
                cnt = 1 << sk
                sv[:cnt] = scales[0, :cnt]
                rep = g2_skv_bcast_g0(sv)
                if sk == 1:
                    sel_lo, sel_hi = np.zeros(64, dtype=np.uint32), np.ones(64, dtype=np.uint32)
                elif sk == 2:
                    sel_lo, sel_hi = dg >> 1, (dg >> 1) + 2
                else:
                    sel_lo, sel_hi = dg, dg + 4
                idx_lo = 0x80 | grp_bit | sel_lo
                idx_hi = 0x80 | grp_bit | sel_hi
                sc_lo = g2_shuffle_f32_intragroup(rep, idx_lo, rep)
                sc_hi = g2_shuffle_f32_intragroup(rep, idx_hi, rep)
            # Even/odd lane assumption (verified for g128/g256 regardless of permutation;
            # g32/g64 gated behind SKV_FLAG_ALLOW_SUB128_G pending live Card 4 proof).
            p0_ev = q256[0:128:2] * k_lo[0::2]
            p0_od = q256[1:128:2] * k_lo[1::2]
            p1_ev = q256[128:256:2] * k_hi[0::2]
            p1_od = q256[129:256:2] * k_hi[1::2]
            dh = (p0_ev + p0_od) * sc_lo + (p1_ev + p1_od) * sc_hi
            dot_sim = float(g2_skv_reduce4(dh, np.zeros(64, np.float32), np.zeros(64, np.float32), np.zeros(64, np.float32))[0])
            k_deq_ref = unpack_int4_kv(packed, scales, gs, swz)[0]
            dot_ref = float(np.dot(q256.astype(np.float64), k_deq_ref.astype(np.float64)))
            assert abs(dot_sim - dot_ref) < 2e-5, f"ISA QK mismatch gs={gs} swz={swz}: {dot_sim} vs {dot_ref}"

            # Verify g128 and g256 are invariant even under hypothetical linear-halves mac_acc32!
            if gs in (128, 256):
                p0_lh = q256[0:64] * k_lo[0:64] + q256[64:128] * k_lo[64:128]
                p1_lh = q256[128:192] * k_hi[0:64] + q256[192:256] * k_hi[64:128]
                dh_lh = p0_lh * sc_lo + p1_lh * sc_hi
                dot_lh = float(g2_skv_reduce4(dh_lh, np.zeros(64, np.float32), np.zeros(64, np.float32), np.zeros(64, np.float32))[0])
                assert abs(dot_lh - dot_ref) < 2e-5, f"g{gs} not layout-invariant!"

            # Verify PV even/odd accumulation + zip matches exact linear dequant
            o0_ev = k_lo[0::2] * sc_lo
            o0_od = k_lo[1::2] * sc_lo
            o1_ev = k_hi[0::2] * sc_hi
            o1_od = k_hi[1::2] * sc_hi
            z0_lo, z0_hi = g2_skv_zip_even_odd(o0_ev, o0_od)
            z1_lo, z1_hi = g2_skv_zip_even_odd(o1_ev, o1_od)
            v_sim = np.concatenate([z0_lo, z0_hi, z1_lo, z1_hi])
            assert np.array_equal(v_sim, k_deq_ref), f"ISA PV lane mismatch gs={gs} swz={swz}!"

    xs = np.linspace(-87.0, 0.0, 2001, dtype=np.float32)
    e_vec = tpc_exp_f32_safe_np(xs)
    e_ref = np.exp(xs.astype(np.float64))
    rel = np.max(np.abs(e_vec.astype(np.float64) - e_ref) / np.maximum(e_ref, 1e-38))
    assert rel < 2e-6, f"tpc_exp_f32_safe rel err {rel}"
    assert tpc_exp_f32_safe_np(np.array([-100.0, -np.inf], dtype=np.float32)).tolist() == [0.0, 0.0]
    assert np.isnan(tpc_exp_f32_safe_np(np.array([np.nan], dtype=np.float32))[0])
    for xv in [-100.0, -50.0, -5.3, -1e-4, 0.0]:
        es = float(tpc_scalar_exp_f32_safe_py(xv))
        er = 0.0 if xv < -87.33654 else math.exp(xv)
        assert abs(es - er) <= max(1e-38, 2e-6 * er), f"scalar exp mismatch at {xv}: {es} vs {er}"
    rs = np.array([1e-10, 0.1, 1.0, 7.3, 12345.0, 1e30, 0.0, -1.0, np.inf], dtype=np.float32)
    rv = tpc_rcp_nonneg_f32_np(rs)
    assert rv[2] == np.float32(1.0) and rv[6] == 0.0 and rv[7] == 0.0 and rv[8] == 0.0
    for i in range(6):
        assert abs(float(rv[i]) - 1.0 / float(rs[i])) / (1.0 / float(rs[i])) < 1e-6
    print("[PASS] ISA 64-lane micro-sim: reduce4, zip_even_odd, UNPCK_4_TO_8 (LIN/SWZ), "
          "g128/g256 layout-invariance, g32/g64 DG-shuffle, exp_safe, rcp_nonneg")


def verify_p1_2_config_gates() -> int:
    """Tests P1-2 sub-128 group_size gate and bad_cfg checks."""
    checks = 0
    for D in (256, 512):
        # Production g256 and g128 MUST pass without SKV_FLAG_ALLOW_SUB128_G
        for gs in (256, 128):
            ks_d0 = D // gs
            assert validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, 0, 0)[0]
            assert validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, gs, 0)[0]
            assert validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, gs, SKV_FLAG_L0_CACHE)[0]
            checks += 3
        # Sub-128 g64 and g32 MUST fail by default (both auto and explicit)
        for gs in (64, 32):
            ks_d0 = D // gs
            assert not validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, 0, 0)[0]
            assert not validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, gs, 0)[0]
            assert not validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, gs, SKV_FLAG_SWIZZLED)[0]
            # And MUST pass with explicit SKV_FLAG_ALLOW_SUB128_G
            assert validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, 0, SKV_FLAG_ALLOW_SUB128_G)[0]
            assert validate_kernel_config(D, 4, 1, 1, 0, 1, ks_d0, gs, SKV_FLAG_ALLOW_SUB128_G)[0]
            checks += 5
    # Other invalid configs rejected
    assert not validate_kernel_config(192, 4, 1, 1, 0, 1, 1, 256, 0)[0]
    assert not validate_kernel_config(256, 4, 1, 1, 3, 1, 1, 256, 0)[0]
    assert not validate_kernel_config(256, 5, 1, 2, 0, 1, 1, 256, 0)[0]
    assert not validate_kernel_config(256, 4, 1, 1, 0, 1, 1, 96, SKV_FLAG_ALLOW_SUB128_G)[0]
    assert not validate_kernel_config(256, 4, 1, 1, 0, 1, 1, 16, SKV_FLAG_ALLOW_SUB128_G)[0]
    assert not validate_kernel_config(512, 4, 1, 1, 1, 1, 1, 256, 0)[0]  # undersized k_scales
    checks += 6
    print(f"[PASS] P1-2 config gating: {checks}/{checks} checks (g32/g64 gated behind ALLOW_SUB128_G=0x8)")
    return checks


# ---- Vectorized INT4 KV quantization/dequantization matching banz_int4_kv_quant_bf16.c ----

def pack_int4_kv(x: np.ndarray, group_size: int, swizzled: bool, bf16_round_scale: bool = False):
    """Quantize [..., D] float32 -> packed uint8 [..., D/2], scales float32 [..., D/G]."""
    assert x.shape[-1] % 256 == 0 and group_size in (32, 64, 128, 256)
    lead = x.shape[:-1]
    d = x.shape[-1]
    xg = x.reshape(*lead, d // group_size, group_size).astype(np.float32)
    amax = np.max(np.abs(xg), axis=-1)
    s_raw = amax * np.float32(1.0 / 7.0)
    if bf16_round_scale:
        s_raw = f32_to_bf16_f32(s_raw)
    scales = np.where(s_raw > np.float32(0.0), s_raw, np.float32(1.0)).astype(np.float32)
    inv_s = np.where(s_raw > np.float32(0.0), np.float32(1.0) / scales, np.float32(0.0)).astype(np.float32)
    q = np.clip(np.rint(xg * inv_s[..., None]), -7, 7).astype(np.int8).reshape(*lead, d)
    nib = (q.view(np.uint8) & np.uint8(0x0F)).reshape(*lead, d // 256, 256)
    if swizzled:
        packed = (nib[..., :128] | (nib[..., 128:] << np.uint8(4))).reshape(*lead, d // 2)
    else:
        packed = (nib[..., 0::2] | (nib[..., 1::2] << np.uint8(4))).reshape(*lead, d // 2)
    return packed.astype(np.uint8), scales.astype(np.float32)


def unpack_int4_kv(
    packed: np.ndarray,
    scales: np.ndarray,
    group_size: int,
    swizzled: bool,
    round_deq_bf16: bool = False,
) -> np.ndarray:
    """Inverse of pack_int4_kv returning linear FP32 [..., D] (optionally BF16-rounded)."""
    lead = packed.shape[:-1]
    d = packed.shape[-1] * 2
    pt = packed.reshape(*lead, d // 256, 128)
    lo = (((pt & np.uint8(0x0F)) << np.uint8(4)).view(np.int8)) >> np.int8(4)
    hi = ((pt & np.uint8(0xF0)).view(np.int8)) >> np.int8(4)
    q = np.empty((*lead, d // 256, 256), dtype=np.int8)
    if swizzled:
        q[..., :128] = lo
        q[..., 128:] = hi
    else:
        q[..., 0::2] = lo
        q[..., 1::2] = hi
    qf = q.reshape(*lead, d // group_size, group_size).astype(np.float32)
    sc = f32_to_bf16_f32(scales) if round_deq_bf16 else scales
    prod = (qf * sc[..., None]).reshape(*lead, d).astype(np.float32)
    return f32_to_bf16_f32(prod) if round_deq_bf16 else prod


# ---- Exact FWHT-128 matching kernels/src/turboquant_fwht_bf16.c ----

def fwht_128(x: np.ndarray, sign_mode: int = 0) -> np.ndarray:
    """Normalized orthogonal FWHT-128 matching turboquant_fwht_bf16.c."""
    a = np.asarray(x, dtype=np.float32).copy()
    assert a.shape[-1] % 128 == 0
    orig_shape = a.shape
    a = a.reshape(-1, 128)
    idx = np.arange(128, dtype=np.uint32)
    sgn = np.where(((idx * FWHT_KNUTH_HASH) >> np.uint32(31)) & np.uint32(1), np.float32(-1.0), np.float32(1.0))
    if sign_mode > 0:
        a = a * sgn[None, :]
    step = 1
    while step < 128:
        a = a.reshape(-1, 128 // (2 * step), 2, step)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        step <<= 1
    a = a * np.float32(0.0883883476)
    if sign_mode < 0:
        a = a * sgn[None, :]
    return a.reshape(orig_shape)


# ---- Exact kernel algorithmic oracle (4-token batched online softmax + single-pass mode=2) ----

def kernel_splitkv_int4_oracle(
    q_bf16: np.ndarray,
    k_packed: np.ndarray,
    k_scales: np.ndarray,
    v_packed: np.ndarray,
    v_scales: np.ndarray,
    block_table: np.ndarray,
    seq_lens: np.ndarray,
    idx_table: np.ndarray,
    scale: float,
    mode: int,
    num_splits: int,
    k_sparse: int,
    swizzled: bool,
    group_size: int = 0,
    emit_partial_flag: bool = False,
    finalize_emit_unnorm: bool = False,
    allow_sub128_g: bool = False,
    use_l0_cache: bool = False,
):
    """Exact mirror of banz_splitkv_int4_attn_bf16.c (modes 0/1 + mode 2 finalize)."""
    B, H_q, D = q_bf16.shape
    num_blks, H_kv, block_tokens, half_d = k_packed.shape
    assert half_d == D // 2
    ks_d0 = k_scales.shape[-1]
    flags = (
        (SKV_FLAG_SWIZZLED if swizzled else 0)
        | (SKV_FLAG_EMIT_PARTIAL if emit_partial_flag else 0)
        | (SKV_FLAG_ALLOW_SUB128_G if allow_sub128_g else 0)
        | (SKV_FLAG_L0_CACHE if use_l0_cache else 0)
    )
    ok, scale_kind = validate_kernel_config(D, H_q, B, H_kv, mode, num_splits, ks_d0, group_size, flags)
    out_part = np.zeros((B, H_q, num_splits, D), dtype=np.float32)
    m_part = np.full((B, H_q, num_splits), NEG_INF_F32, dtype=np.float32)
    l_part = np.zeros((B, H_q, num_splits), dtype=np.float32)
    out_bf16 = np.zeros((B, H_q, D), dtype=np.float32)
    if not ok:
        m_part[0, 0, 0] = np.array(QNAN_U32, dtype=np.uint32).view(np.float32)
        return out_bf16, out_part, m_part, l_part

    eff_gs = 256 >> scale_kind
    gqa_group = H_q // H_kv
    scale_f = np.float32(scale)
    emit_partial = (num_splits > 1) or emit_partial_flag

    for b in range(B):
        slen = max(int(seq_lens[b]), 0)
        eff_ks = min(k_sparse, idx_table.shape[1]) if (k_sparse > 0 and idx_table is not None) else 0
        tot_work = 0 if slen <= 0 else (eff_ks if k_sparse > 0 else slen)
        chunk = ((tot_work - 1) // num_splits) + 1 if tot_work > 0 else 0

        for s in range(num_splits):
            if chunk > 0 and s <= (tot_work - 1) // chunk:
                w_st = s * chunk
                w_end = w_st + min(chunk, tot_work - w_st)
            else:
                w_st = tot_work
                w_end = tot_work

            if w_st >= w_end:
                continue

            if k_sparse == 0:
                pos = np.arange(w_st, w_end, dtype=np.int32)
                lb = pos // block_tokens
                sl = pos - lb * block_tokens
                in_bt = (lb >= 0) & (lb < block_table.shape[1])
                if not np.all(in_bt):
                    first_bad = int(np.argmax(~in_bt))
                    lb, sl = lb[:first_bad], sl[:first_bad]
                pb = block_table[b, lb] if lb.size > 0 else np.empty(0, dtype=np.int32)
                ok_pb = (pb >= 0) & (pb < num_blks)
                pb, sl = pb[ok_pb], sl[ok_pb]
            else:
                kv_pos = idx_table[b, w_st:w_end]
                kv_pos = kv_pos[(kv_pos >= 0) & (kv_pos < slen)]
                lb = kv_pos // block_tokens
                sl = kv_pos - lb * block_tokens
                ok2 = (lb >= 0) & (lb < block_table.shape[1])
                lb, sl = lb[ok2], sl[ok2]
                pb = block_table[b, lb] if lb.size > 0 else np.empty(0, dtype=np.int32)
                ok3 = (pb >= 0) & (pb < num_blks)
                pb, sl = pb[ok3], sl[ok3]

            n_tok = pb.size
            if n_tok == 0:
                continue

            for kv_h in range(H_kv):
                h0 = kv_h * gqa_group
                h1 = h0 + gqa_group
                qh = q_bf16[b, h0:h1, :]

                kf = unpack_int4_kv(k_packed[pb, kv_h, sl, :], k_scales[pb, kv_h, sl, :], eff_gs, swizzled)
                if mode == 1:
                    vf = kf
                else:
                    vf = unpack_int4_kv(v_packed[pb, kv_h, sl, :], v_scales[pb, kv_h, sl, :], eff_gs, swizzled)

                logits_all = (qh @ kf.T).astype(np.float32) * scale_f
                m_st = np.full(gqa_group, NEG_INF_F32, dtype=np.float32)
                l_st = np.zeros(gqa_group, dtype=np.float32)
                o_acc = np.zeros((gqa_group, D), dtype=np.float32)

                for t0 in range(0, n_tok, 4):
                    t1 = min(t0 + 4, n_tok)
                    blk = logits_all[:, t0:t1]
                    m_blk = np.max(blk, axis=1)
                    has = l_st > np.float32(0.0)
                    m_new = np.where(has, np.maximum(m_st, m_blk), m_blk)
                    m_st_safe = np.where(has, m_st, m_new)
                    m_diff = np.where(has, m_st_safe - m_new, np.float32(-100.0))
                    ap = np.where(has, tpc_exp_f32_safe_np(m_diff), np.float32(0.0))
                    wt = tpc_exp_f32_safe_np(blk - m_new[:, None])
                    l_st = l_st * ap + np.sum(wt, axis=1)
                    m_st = m_new
                    o_acc = o_acc * ap[:, None] + (wt @ vf[t0:t1, :]).astype(np.float32)

                if emit_partial:
                    out_part[b, h0:h1, s, :] = o_acc
                    m_part[b, h0:h1, s] = m_st
                    l_part[b, h0:h1, s] = l_st
                else:
                    inv_l = tpc_rcp_nonneg_f32_np(l_st)
                    out_bf16[b, h0:h1, :] = f32_to_bf16_f32(o_acc * inv_l[:, None])
                    m_part[b, h0:h1, 0] = m_st
                    l_part[b, h0:h1, 0] = l_st

    if not emit_partial:
        return out_bf16, out_part, m_part, l_part

    out_unnorm = np.zeros((B, H_q, 1, D), dtype=np.float32)
    l_fin = np.zeros((B, H_q, 1), dtype=np.float32)
    for b in range(B):
        for h in range(H_q):
            acc = np.zeros(D, dtype=np.float32)
            mg = NEG_INF_F32
            lg = np.float32(0.0)
            for s in range(num_splits):
                ls = l_part[b, h, s]
                if ls <= np.float32(0.0):
                    continue
                ms = m_part[b, h, s]
                mn = ms
                a_old = np.float32(0.0)
                a_new = np.float32(1.0)
                if lg > np.float32(0.0):
                    take_new = bool(ms > mg)
                    mn = ms if take_new else (ms if np.isnan(ms) else mg)
                    diff = np.float32(mg - ms) if take_new else np.float32(ms - mg)
                    e = np.float32(1.0) if (ms == mg) else tpc_scalar_exp_f32_safe_py(float(diff))
                    a_old = e if take_new else np.float32(1.0)
                    a_new = np.float32(1.0) if take_new else e
                lg = np.float32(lg * a_old + ls * a_new)
                mg = mn
                acc = acc * a_old + a_new * out_part[b, h, s, :]
            if finalize_emit_unnorm:
                out_unnorm[b, h, 0, :] = acc
                l_fin[b, h, 0] = lg
            else:
                inv_l = tpc_rcp_nonneg_f32_np(np.array([lg], dtype=np.float32))[0]
                out_bf16[b, h, :] = f32_to_bf16_f32(acc * inv_l)

    if finalize_emit_unnorm:
        inv_l = tpc_rcp_nonneg_f32_np(l_fin)
        out_bf16 = f32_to_bf16_f32(out_unnorm * inv_l[..., None])[:, :, 0, :]

    return out_bf16, out_part, m_part, l_part


def exact_fp64_dequant_attn_ref(
    q_bf16, k_packed, k_scales, v_packed, v_scales, block_table, seq_lens, idx_table,
    scale, mode, k_sparse, swizzled, group_size, round_deq_bf16: bool = False
):
    """Gold FP64 attention reference over dequantized INT4 KV tokens."""
    B, H_q, D = q_bf16.shape
    num_blks, H_kv, block_tokens, _ = k_packed.shape
    gqa = H_q // H_kv
    out = np.zeros((B, H_q, D), dtype=np.float64)
    for b in range(B):
        slen = max(int(seq_lens[b]), 0)
        if slen <= 0:
            continue
        if k_sparse == 0:
            pos = np.arange(0, slen, dtype=np.int32)
            lb = pos // block_tokens
            sl = pos - lb * block_tokens
            in_bt = (lb >= 0) & (lb < block_table.shape[1])
            if not np.all(in_bt):
                first_bad = int(np.argmax(~in_bt))
                lb, sl = lb[:first_bad], sl[:first_bad]
            pb = block_table[b, lb] if lb.size > 0 else np.empty(0, dtype=np.int32)
            ok = (pb >= 0) & (pb < num_blks)
            pb, sl = pb[ok], sl[ok]
        else:
            eff_ks = min(k_sparse, idx_table.shape[1])
            kv_pos = idx_table[b, :eff_ks]
            kv_pos = kv_pos[(kv_pos >= 0) & (kv_pos < slen)]
            lb = kv_pos // block_tokens
            sl = kv_pos - lb * block_tokens
            ok2 = (lb >= 0) & (lb < block_table.shape[1])
            lb, sl = lb[ok2], sl[ok2]
            pb = block_table[b, lb] if lb.size > 0 else np.empty(0, dtype=np.int32)
            ok3 = (pb >= 0) & (pb < num_blks)
            pb, sl = pb[ok3], sl[ok3]
        if pb.size == 0:
            continue
        for kv_h in range(H_kv):
            h0, h1 = kv_h * gqa, (kv_h + 1) * gqa
            kf = unpack_int4_kv(
                k_packed[pb, kv_h, sl, :], k_scales[pb, kv_h, sl, :],
                group_size, swizzled, round_deq_bf16=round_deq_bf16
            ).astype(np.float64)
            vf = kf if mode == 1 else unpack_int4_kv(
                v_packed[pb, kv_h, sl, :], v_scales[pb, kv_h, sl, :],
                group_size, swizzled, round_deq_bf16=round_deq_bf16
            ).astype(np.float64)
            sc = (q_bf16[b, h0:h1, :].astype(np.float64) @ kf.T) * float(scale)
            mx = np.max(sc, axis=1, keepdims=True)
            ex = np.exp(sc - mx)
            pr = ex / np.sum(ex, axis=1, keepdims=True)
            out[b, h0:h1, :] = pr @ vf
    return out.astype(np.float32)


def make_paged_kv(rng, B, seq_lens, H_kv, D, block_tokens, group_size, swizzled, mode, bf16_sc=False, add_hole=False):
    max_len = max(int(np.max(seq_lens)), 1)
    max_blks = (max_len + block_tokens - 1) // block_tokens
    tot_blks = B * max_blks + 3
    perm = rng.permutation(tot_blks).astype(np.int32)
    bt = np.full((B, max_blks), -1, dtype=np.int32)
    cur = 0
    for b in range(B):
        nb = (max(int(seq_lens[b]), 0) + block_tokens - 1) // block_tokens
        bt[b, :nb] = perm[cur : cur + nb]
        cur += nb
    if add_hole and max_blks >= 2:
        bt[0, 1] = -1
    k_raw = (rng.standard_normal((tot_blks, H_kv, block_tokens, D)) * 0.7).astype(np.float32)
    kp, ks = pack_int4_kv(k_raw, group_size, swizzled, bf16_round_scale=bf16_sc)
    if mode == 1:
        return kp, ks, kp, ks, bt
    v_raw = (rng.standard_normal((tot_blks, H_kv, block_tokens, D)) * 0.7).astype(np.float32)
    vp, vs = pack_int4_kv(v_raw, group_size, swizzled, bf16_round_scale=bf16_sc)
    return kp, ks, vp, vs, bt


def run_suite() -> int:
    t_start = time.time()
    rng = np.random.default_rng(20261207)

    verify_isa_lane_primitives(rng)
    passed = verify_p1_2_config_gates()

    worst_cos = 1.0
    worst_err = 0.0

    def check_case(name, q, kp, ks, vp, vs, bt, sl, idx, scale, mode, splits_list, k_sparse, swz, gs,
                   check_finalize_chain=False, check_bf16_deq=False):
        nonlocal worst_cos, worst_err, passed
        sub128 = gs < 128
        # Verify default launch rejects sub-128 with qNaN sentinel in m_part[0,0,0]
        if sub128:
            _, _, mp_bad, _ = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, splits_list[0], k_sparse, swz,
                group_size=0, allow_sub128_g=False
            )
            assert mp_bad[0, 0, 0].view(np.uint32) == QNAN_U32, f"{name}: g{gs} not gated!"

        ref = exact_fp64_dequant_attn_ref(q, kp, ks, vp, vs, bt, sl, idx, scale, mode, k_sparse, swz, gs)
        ref_bf16 = f32_to_bf16_f32(ref)
        for sp in splits_list:
            out, op, mp, lp = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, sp, k_sparse, swz,
                group_size=0, allow_sub128_g=sub128, use_l0_cache=(sp == splits_list[-1])
            )
            assert not np.any(np.isnan(out)), f"{name} S={sp}: NaN in out!"
            assert not np.any(np.isinf(out)), f"{name} S={sp}: Inf in out!"
            c_f32 = cosine_sim(out, ref)
            c_bf = cosine_sim(out, ref_bf16)
            e_bf = max_abs_err(out, ref_bf16)
            worst_cos = min(worst_cos, c_f32)
            worst_err = max(worst_err, e_bf)
            assert c_f32 >= 0.99995, f"{name} S={sp}: cos vs fp32={c_f32:.7f} too low!"
            assert c_bf >= 0.99999, f"{name} S={sp}: cos vs bf16_ref={c_bf:.7f} too low!"
            if sp > 1:
                empty_mask = lp == 0.0
                if np.any(empty_mask):
                    assert np.all(mp[empty_mask].view(np.uint32) == NEG_INF_U32)
                    assert np.all(op[empty_mask] == 0.0)
            passed += 1
        if check_bf16_deq:
            ref_deq_bf = exact_fp64_dequant_attn_ref(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, k_sparse, swz, gs, round_deq_bf16=True
            )
            c_deq = cosine_sim(out, ref_deq_bf)
            assert c_deq >= 0.99995, f"{name}: cos vs bf16-rounded dequant={c_deq:.7f}!"
            passed += 1
        if check_finalize_chain:
            o_dir, _, _, _ = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, 1, k_sparse, swz,
                0, False, False, allow_sub128_g=sub128
            )
            o_ch1, _, _, _ = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, 1, k_sparse, swz,
                0, True, True, allow_sub128_g=sub128
            )
            assert np.array_equal(o_dir, o_ch1), f"{name}: S=1 EMIT_PARTIAL chain mismatch!"
            o_m2, _, _, _ = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, splits_list[-1], k_sparse, swz,
                0, False, False, allow_sub128_g=sub128
            )
            o_m2c, _, _, _ = kernel_splitkv_int4_oracle(
                q, kp, ks, vp, vs, bt, sl, idx, scale, mode, splits_list[-1], k_sparse, swz,
                0, False, True, allow_sub128_g=sub128
            )
            assert np.array_equal(o_m2, o_m2c), f"{name}: mode=2 EMIT_PARTIAL chain mismatch!"
            passed += 2
        print(f"[PASS] {name:46s} splits={splits_list} cos_f32>={c_f32:.7f} max_bf16_err={e_bf:.6f}")

    # Qwen4 D=256 (mode=0 separate K/V GQA)
    scale_256 = 1.0 / math.sqrt(256.0)
    for B, L in [(1, 512), (8, 512), (1, 4096), (8, 4096)]:
        sl = np.full(B, L, dtype=np.int32)
        if B == 8:
            sl = np.array([L, L - 1, L - 7, L // 2, 129, 257, L - 13, L], dtype=np.int32)
        q = f32_to_bf16_f32((rng.standard_normal((B, 4, 256)) * 0.8).astype(np.float32))
        for gs in [32, 256]:
            for swz in [False, True]:
                kp, ks, vp, vs, bt = make_paged_kv(
                    rng, B, sl, 1, 256, 128, gs, swz, mode=0, bf16_sc=(gs == 256)
                )
                tag = "SWZ" if swz else "LIN"
                check_case(
                    f"Qwen4 D=256 4Q:1KV B={B} L={L} g{gs} {tag}",
                    q, kp, ks, vp, vs, bt, sl, None, scale_256, 0, [1, 3, 24], 0, swz, gs,
                    check_finalize_chain=(B == 1 and L == 512 and gs == 256 and swz),
                    check_bf16_deq=(B == 1 and L == 512 and gs == 256),
                )

    for hq, hkv, gs, swz in [(16, 2, 256, True), (2, 1, 32, False), (3, 1, 64, True), (4, 1, 128, False)]:
        sl = np.array([300, 129], dtype=np.int32)
        q = f32_to_bf16_f32((rng.standard_normal((2, hq, 256)) * 0.8).astype(np.float32))
        kp, ks, vp, vs, bt = make_paged_kv(rng, 2, sl, hkv, 256, 128, gs, swz, mode=0)
        check_case(
            f"Qwen4 D=256 {hq}Q:{hkv}KV B=2 g{gs} {'SWZ' if swz else 'LIN'}",
            q, kp, ks, vp, vs, bt, sl, None, scale_256, 0, [1, 3, 24], 0, swz, gs,
        )

    # GLM-5.3 D=512 absorbed MLA (mode=1 shared latent K==V, qk_rope=0, 16Q:1KV)
    scale_mla = 0.0625
    for B in [1, 8]:
        L = 2500
        sl = np.full(B, L, dtype=np.int32)
        if B == 8:
            sl = np.array([2500, 2499, 2048, 129, 1024, 2176, 513, 2500], dtype=np.int32)
        q = f32_to_bf16_f32((rng.standard_normal((B, 16, 512)) * 0.6).astype(np.float32))
        for gs in [32, 256]:
            for swz in [False, True]:
                kp, ks, vp, vs, bt = make_paged_kv(
                    rng, B, sl, 1, 512, 128, gs, swz, mode=1, bf16_sc=(gs == 256)
                )
                tag = "SWZ" if swz else "LIN"
                check_case(
                    f"GLM53 D=512 16Q:1KV B={B} L={L} DENSE g{gs} {tag}",
                    q, kp, ks, vp, vs, bt, sl, None, scale_mla, 1, [1, 6, 24], 0, swz, gs,
                    check_finalize_chain=(B == 1 and gs == 256 and swz),
                    check_bf16_deq=(B == 1 and gs == 256 and swz),
                )
                k_sp = 2176
                idx = np.full((B, k_sp), -1, dtype=np.int32)
                for b in range(B):
                    n_valid = 64 if b == 3 else min(2048, int(sl[b]))
                    chosen = np.sort(rng.choice(int(sl[b]), size=n_valid, replace=False)).astype(np.int32)
                    idx[b, :n_valid] = chosen
                    if n_valid + 2 < k_sp:
                        idx[b, n_valid] = int(sl[b]) + 5
                check_case(
                    f"GLM53 D=512 16Q:1KV B={B} SPARSE2176 g{gs} {tag}",
                    q, kp, ks, vp, vs, bt, sl, idx, scale_mla, 1, [1, 6, 24], k_sp, swz, gs,
                )

    # Q/O-side FWHT-128 mathematical identity with 25x outlier spike
    print("\n--- Q/O-side FWHT-128 Identity Tests (25x Outlier Spike) ---")
    fwht_min_cos_f32 = 1.0
    fwht_min_cos_bf16 = 1.0
    for D, mode, hq in [(256, 0, 4), (512, 1, 16)]:
        L_f = 512
        q_orig = (rng.standard_normal((1, hq, D)) * 0.6).astype(np.float32)
        k_orig = (rng.standard_normal((L_f, D)) * 0.6).astype(np.float32)
        v_orig = k_orig.copy() if mode == 1 else (rng.standard_normal((L_f, D)) * 0.6).astype(np.float32)
        for ch in [3, 67, 131, D - 5]:
            k_orig[:, ch] *= 25.0
            v_orig[:, ch] *= 25.0
            q_orig[:, :, ch] *= 1.5
        sc_f = 1.0 / math.sqrt(256.0)
        sc_true = (q_orig[0].astype(np.float64) @ k_orig.astype(np.float64).T) * sc_f
        p_true = np.exp(sc_true - np.max(sc_true, axis=1, keepdims=True))
        p_true /= np.sum(p_true, axis=1, keepdims=True)
        o_true = (p_true @ v_orig.astype(np.float64)).astype(np.float32)

        for gs in [32, 256]:
            kp_nr, ks_nr = pack_int4_kv(k_orig, gs, True)
            vp_nr, vs_nr = (kp_nr, ks_nr) if mode == 1 else pack_int4_kv(v_orig, gs, True)
            kd_nr = unpack_int4_kv(kp_nr, ks_nr, gs, True).astype(np.float64)
            vd_nr = kd_nr if mode == 1 else unpack_int4_kv(vp_nr, vs_nr, gs, True).astype(np.float64)
            s_nr = (q_orig[0].astype(np.float64) @ kd_nr.T) * sc_f
            p_nr = np.exp(s_nr - np.max(s_nr, axis=1, keepdims=True))
            p_nr /= np.sum(p_nr, axis=1, keepdims=True)
            cos_norot = cosine_sim(p_nr @ vd_nr, o_true)

            for fwd_sm, inv_sm in [(0, 0), (1, -1)]:
                k_rot = fwht_128(k_orig, fwd_sm)
                v_rot = k_rot if mode == 1 else fwht_128(v_orig, fwd_sm)
                kp_r, ks_r = pack_int4_kv(k_rot, gs, True, bf16_round_scale=(gs == 256))
                vp_r, vs_r = (kp_r, ks_r) if mode == 1 else pack_int4_kv(v_rot, gs, True, bf16_round_scale=(gs == 256))
                kd_rot = unpack_int4_kv(kp_r, ks_r, gs, True)
                vd_rot = kd_rot if mode == 1 else unpack_int4_kv(vp_r, vs_r, gs, True)

                kd_unrot = fwht_128(kd_rot, inv_sm).astype(np.float64)
                vd_unrot = kd_unrot if mode == 1 else fwht_128(vd_rot, inv_sm).astype(np.float64)
                s_old = (q_orig[0].astype(np.float64) @ kd_unrot.T) * sc_f
                p_old = np.exp(s_old - np.max(s_old, axis=1, keepdims=True))
                p_old /= np.sum(p_old, axis=1, keepdims=True)
                o_old = (p_old @ vd_unrot).astype(np.float32)

                q_rot = fwht_128(q_orig, fwd_sm)
                s_new = (q_rot[0].astype(np.float64) @ kd_rot.astype(np.float64).T) * sc_f
                p_new = np.exp(s_new - np.max(s_new, axis=1, keepdims=True))
                p_new /= np.sum(p_new, axis=1, keepdims=True)
                o_new_f32 = fwht_128((p_new @ vd_rot.astype(np.float64)).astype(np.float32), inv_sm)
                c_id_f32 = cosine_sim(o_new_f32, o_old)
                fwht_min_cos_f32 = min(fwht_min_cos_f32, c_id_f32)
                assert c_id_f32 >= 0.999999, f"FWHT FP32 identity failed: cos={c_id_f32:.9f}"

                nb = L_f // 128
                kp_4d = kp_r.reshape(nb, 128, D // 2)[:, None, :, :]
                ks_4d = ks_r.reshape(nb, 128, D // gs)[:, None, :, :]
                vp_4d = vp_r.reshape(nb, 128, D // 2)[:, None, :, :]
                vs_4d = vs_r.reshape(nb, 128, D // gs)[:, None, :, :]
                bt_4d = np.arange(nb, dtype=np.int32)[None, :]
                sl_4d = np.array([L_f], dtype=np.int32)
                o_kern_rot, _, _, _ = kernel_splitkv_int4_oracle(
                    f32_to_bf16_f32(q_rot), kp_4d, ks_4d, vp_4d, vs_4d, bt_4d, sl_4d, None,
                    sc_f, mode, 24, 0, True, 0, allow_sub128_g=(gs < 128)
                )
                o_kern = fwht_128(o_kern_rot[0], inv_sm)
                c_id_bf = cosine_sim(o_kern, o_old)
                c_vs_true = cosine_sim(o_kern, o_true)
                fwht_min_cos_bf16 = min(fwht_min_cos_bf16, c_id_bf)
                assert c_id_bf >= 0.9999, f"FWHT BF16 kernel identity failed: cos={c_id_bf:.7f}"
                passed += 1
                print(
                    f"[PASS] FWHT-128 D={D} m={mode} g{gs:3d} sm={fwd_sm:+d}/{inv_sm:+d}: "
                    f"id_f32={c_id_f32:.9f} id_bf16_S24={c_id_bf:.7f} "
                    f"vs_unquant={c_vs_true:.5f} (no_rot={cos_norot:.5f})"
                )

    # Edge cases
    print("\n--- Edge Case Tests ---")
    for mode, D, hq in [(0, 256, 4), (1, 512, 16)]:
        sl0 = np.array([0], dtype=np.int32)
        q0 = f32_to_bf16_f32(rng.standard_normal((1, hq, D)).astype(np.float32))
        kp, ks, vp, vs, bt = make_paged_kv(rng, 1, np.array([128]), 1, D, 128, 256, True, mode)
        for sp in [1, 3, 24]:
            out, op, mp, lp = kernel_splitkv_int4_oracle(q0, kp, ks, vp, vs, bt, sl0, None, 0.0625, mode, sp, 0, True)
            assert np.all(out == 0.0) and not np.any(np.isnan(out))
            assert np.all(lp == 0.0) and np.all(mp.view(np.uint32) == NEG_INF_U32)
            assert np.all(op == 0.0)
            passed += 1
    print("[PASS] Edge seq_len=0 (D=256/512, S=1/3/24): exact m=-inf(0xFF800000), l=0, out=0, 0 NaN")

    for mode, D, hq in [(0, 256, 4), (1, 512, 16)]:
        sl1 = np.array([1], dtype=np.int32)
        q1 = f32_to_bf16_f32(rng.standard_normal((1, hq, D)).astype(np.float32))
        kp, ks, vp, vs, bt = make_paged_kv(rng, 1, sl1, 1, D, 128, 256, True, mode)
        check_case(f"Edge seq_len=1 D={D} mode={mode}", q1, kp, ks, vp, vs, bt, sl1, None, 0.0625, mode, [1, 3, 24], 0, True, 256)

    for mode, D, hq in [(0, 256, 4), (1, 512, 16)]:
        sl129 = np.array([129, 5, 0, 1], dtype=np.int32)
        q129 = f32_to_bf16_f32(rng.standard_normal((4, hq, D)).astype(np.float32))
        kp, ks, vp, vs, bt = make_paged_kv(rng, 4, sl129, 1, D, 128, 32, False, mode)
        check_case(f"Edge seq_len=[129,5,0,1] D={D} m={mode}", q129, kp, ks, vp, vs, bt, sl129, None, 0.0625, mode, [1, 3, 24, 70], 0, False, 32)

    sl_np2 = np.array([253, 101], dtype=np.int32)
    q_np2 = f32_to_bf16_f32(rng.standard_normal((2, 4, 256)).astype(np.float32))
    kp, ks, vp, vs, bt = make_paged_kv(rng, 2, sl_np2, 1, 256, 100, 256, True, 0, add_hole=True)
    check_case("Edge block=100 non-pow2 + hole(-1)", q_np2, kp, ks, vp, vs, bt, sl_np2, None, 0.0625, 0, [1, 5, 24], 0, True, 256)

    for mode, D, hq in [(0, 256, 4), (1, 512, 16)]:
        sl_s = np.array([512, 512], dtype=np.int32)
        q_s = f32_to_bf16_f32(rng.standard_normal((2, hq, D)).astype(np.float32))
        kp, ks, vp, vs, bt = make_paged_kv(rng, 2, sl_s, 1, D, 128, 256, True, mode)
        idx_neg = np.full((2, 256), -1, dtype=np.int32)
        for sp in [1, 6, 24]:
            out, op, mp, lp = kernel_splitkv_int4_oracle(q_s, kp, ks, vp, vs, bt, sl_s, idx_neg, 0.0625, mode, sp, 256, True)
            assert np.all(out == 0.0) and not np.any(np.isnan(out))
            assert np.all(lp == 0.0) and np.all(mp.view(np.uint32) == NEG_INF_U32)
            assert np.all(op == 0.0)
            passed += 1
    print("[PASS] Edge sparse ALL -1 sentinels (D=256/512, S=1/6/24): exact m=-inf, l=0, out=0, 0 NaN")

    sl_ex = np.array([16], dtype=np.int32)
    q_ex = np.full((1, 4, 256), -10.0, dtype=np.float32)
    k_ex = np.full((1, 1, 128, 256), 3.0, dtype=np.float32)
    k_ex[0, 0, 11, :] = 1.0
    v_ex = rng.standard_normal((1, 1, 128, 256)).astype(np.float32)
    kp, ks = pack_int4_kv(k_ex, 256, True, bf16_round_scale=True)
    vp, vs = pack_int4_kv(v_ex, 256, True, bf16_round_scale=True)
    bt_ex = np.array([[0]], dtype=np.int32)
    check_case("Edge extreme negative logits (~-7680)", q_ex, kp, ks, vp, vs, bt_ex, sl_ex, None, 1.0, 0, [1, 4, 24], 0, True, 256)

    elapsed = time.time() - t_start
    print(
        f"\n[SUMMARY] ALL {passed} ORACLE CHECKS PASSED in {elapsed:.2f}s | "
        f"min_cos_f32={worst_cos:.7f} | max_bf16_err={worst_err:.6f} | "
        f"fwht_id_f32_min_cos={fwht_min_cos_f32:.9f} | fwht_id_bf16_S24_min_cos={fwht_min_cos_bf16:.7f}"
    )
    return 0


def test_splitkv_int4_oracle():
    """Pytest entry point."""
    assert run_suite() == 0


if __name__ == "__main__":
    raise SystemExit(run_suite())
