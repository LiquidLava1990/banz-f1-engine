// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC Low-Batch Decode Native FP8_143 SWZ-0x100 MXFP4 Vector-MoE Kernel
// for DeepSeek V4.1 (`banz_dsv4_mxfp4_vmoe_f8.c`).
//
// High-throughput pure-FP8_143 sibling of `banz_dsv4_mxfp4_vmoe_bf16.c` with native pre-unpacked
// hot-expert FP8_143 cache support (`VMOE_FLAG_HOT_FP8`), dispatched when `BANZ_DSV41_VMOE_FP8_MAC=1`
// on SWZ-0x100 weights with `K <= 8192`.
//
// Key Optimizations:
//   - Cost-weighted Mode 0 flattened 1D (ae, N/128) 256B line-disjoint partitioning via
//     branchless `vmoe_ae_cost(cnt)` (2x cold vs 1x hot weight when `VMOE_FLAG_HOT_FP8` is active)
//     and Mode 1 `VMOE_FLAG_M1_SPLIT_REM` token-sliced remainder N-tile balance.
//   - Pre-unpacked native linear FP8_143 hot-expert fast path (`dot4x1_hot_f8`, `dot2x2_hot_f8`,
//     `dot1x4_hot_f8`) consuming `banz_dsv4_mxfp4_unpack_sram_f8_pc` layout (`t_hot_w` + `t_hot_cs`
//     + `t_hot_map`): supports both uniform per-layer slots `[0..k-1]` and flat global slot pools
//     `[0..total_slots-1]` with arbitrary variable `k_L` per layer via `get_dim_size(t_hot_w, 3)`
//     with zero inner-loop overhead; skips `prep_scales16` completely and runs read-once `SW_L0CS`
//     software-pipelined 256B loads + `v_f8_mac_acc32_b` with 0 VLM spills and 4x reuse for g_eff>=3.
//   - Native 256-wide zero-spill cold MXFP4 FP8_143 engines (`dot4x1` zero-NOP 4x1 for g_eff==1,
//     `dot2x2` 2-tile interleaved 2x2 for g_eff==2, `dot1x4` 2-tile interleaved 1x4 for g_eff>=3),
//     each using 4 `float256` accumulators (16 VRFs, 0 VLM spills) so EVERY weight row is loaded
//     and MXFP4-decoded AT MOST ONCE across up to 4 routed tokens (2x decode + HBM cut for g>=3).
//   - Full HBM L0D prefetch pipeline on cold MXFP4: prolog prefetches (tiles 2, 4) + in-loop
//     6-tile-ahead cache-line prefetches hidden inside VPU decode slots, next-k tile-0 weight
//     prefetches before `vmoe_all_add4`, and 16-row-ahead scale prefetches.
//   - 16-row packed `vmoe_fp8_prep_scales16` (4 rows packed per `uchar256` across DG0..DG3 so
//     the 5-step intra-32B u8 max-reduction, clamp, and FP32 `c_scale` math execute 4-way
//     interleaved across 16 rows simultaneously in 9 bundles/step with zero cold HBM stalls).
//
// Hardware Hygiene (Intel Gaudi 2 TPC):
//   - Strictly < 48 KiB .text (< 64 KiB limit), 0 B .rodata, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 compiler VLM spills (75.00 KiB < 80 KiB Big VLM), NEVER SW_L0CS on stores or sub-256B loads,
//     explicit 0 offset on all *_partial stores.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp4_vmoe_f8.c -o banz_dsv4_mxfp4_vmoe_f8.o

#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv4_lanes.h"

#define VMOE_MAX_T              128
#define VMOE_MAX_GRP            4
#define VMOE_CACHE_SLOTS        8
#define VMOE_Y_VLM_VECS         128                                // 128 x 256B = 32 KiB
#define VMOE_POOL_VLM_VECS      240                                // 240 x 256B = 60 KiB shared pool

#define VMOE_FLAG_LINEAR_W      (1 << 0)
#define VMOE_FLAG_ACCUM_Y       (1 << 1)
#define VMOE_FLAG_Q32_ACT       (1 << 2)
#define VMOE_FLAG_MUL_W_IN_MID  (1 << 3)
#define VMOE_FLAG_BALANCED_N    (1 << 4)
#define VMOE_FLAG_M1_SPLIT_REM  (1 << 5)
#define VMOE_FLAG_FP8_MAC       (1 << 6)
#define VMOE_FLAG_HOT_FP8       (1 << 7)
#define VMOE_WORKER_CNT_SHIFT   8

// Keep L0 caching enabled on 128B 4->8 hardware unpack loads (NO SW_L0CS, host l0cd=0) so
// adjacent 128B K-tiles coalesce into single 256B HBM cache lines without 2x HBM amplification.
#define VMOE_LD_W   (SW_UNPACK | SW_UNPCK_4_TO_8)

#define VMOE_BCAST_DG0_U8(V) \
  v_u8_mov_dual_group_all_b((V), 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)

#define VMOE_ROT_DG_U8(V) \
  v_u8_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

// 60.00 KiB shared static VLM pool:
//   Mode 0: g_vmoe_pool[0..239] holds persistent FP8 token cache (up to 8 tokens @ K=5120)
//           plus 2*num_tiles single-pass BF16 quantization scratch at the top.
//   Mode 1: g_vmoe_pool[0..127] holds FP32 y accumulators,
//           g_vmoe_pool[128..239] holds FP8 mid activation cache (up to 4 tokens @ K=2304)
//           plus 2*num_tiles quantization scratch at the top.
static __local__ bfloat128 g_vmoe_pool[VMOE_POOL_VLM_VECS];
// 15.00 KiB VLM scratch: sc[16] + csc[16] + pk[4] + xm[6] + pm[6] + ov[4] + cxsc[8] = 60 vecs
// (total static VLM = 300 vecs = 75.00 KiB < 80 KiB Big VLM, 0 compiler spills).
static __local__ uchar256  g_vmoe_sc[16];
static __local__ float64   g_vmoe_csc[16];
static __local__ uchar256  g_vmoe_pk[4];
static __local__ uchar256  g_vmoe_xm[6];
static __local__ uchar256  g_vmoe_pm[6];  // 0..4: xor 16,8,4,2,1; 5: duplicate of 4
static __local__ float64   g_vmoe_ov[VMOE_MAX_GRP];
static __local__ float64   g_vmoe_cxsc[VMOE_CACHE_SLOTS];
// 692 B static SLM for cold Mode 0 config, per-block tables, routing metadata & Mode 0 costs.
static __local__ int       g_vmoe_cfg[3];   // 0:m0_cl_lim, 1:m0_u_beg, 2:m0_u_end
static __local__ int       g_vmoe_n0[5];    // Precomputed Mode 1 n0 offsets for bi in [0..bi_tot-1]
static __local__ int       g_vmoe_yb[5];    // Precomputed Mode 1 y_base offsets (y_off - tb)
static __local__ int       g_vmoe_tok[VMOE_MAX_GRP];  // < 0 encodes invalid/OOB token
static __local__ float     g_vmoe_rw[VMOE_MAX_GRP];
static __local__ int       g_vmoe_hit[VMOE_MAX_GRP + 1];
static __local__ int       g_vmoe_xoff[VMOE_MAX_GRP + 1];
static __local__ int       g_vmoe_ctok[VMOE_CACHE_SLOTS];
static __local__ int       g_vmoe_cost[384];

typedef struct {
  float256 a, b, c, d;
} vmoe_a4;

typedef struct {
  float64 a, b, c, d;
} vmoe_f4;

static inline vmoe_f4 vmoe_reduce_a4(const vmoe_a4 acc) {
  const float64 p0 = acc.a.v1 + acc.a.v2, q0 = acc.a.v3 + acc.a.v4;
  const float64 p1 = acc.b.v1 + acc.b.v2, q1 = acc.b.v3 + acc.b.v4;
  const float64 p2 = acc.c.v1 + acc.c.v2, q2 = acc.c.v3 + acc.c.v4;
  const float64 p3 = acc.d.v1 + acc.d.v2, q3 = acc.d.v3 + acc.d.v4;
  const vmoe_f4 r = {p0 + q0, p1 + q1, p2 + q2, p3 + q3};
  return r;
}

// 100% branchless, mul-free per-tile compute weight of an expert with `cnt` routed tokens:
// cnt<=1 -> 4 (dot4x1), 2 -> 5 (dot2x2), 3..4 -> 6 (single-pass dot1x4), 4k+r -> 6k + {4,5,6,6}[r-1].
static inline int vmoe_ae_cost(const int cnt) {
  const int cm1 = s_i32_max(cnt, 1) - 1;
  const int q4 = cm1 & ~3;
  const int u = cm1 & 3;
  return q4 + (q4 >> 1) + 4 + s_i32_min(u, 2);
}

// Compact integer floor division `num / den` for small quotients.
static inline int vmoe_udiv_small(int num, const int den) {
  int q = 0;
  #pragma clang loop unroll(disable)
  while (num >= den) {
    num -= den;
    ++q;
  }
  return q;
}

// Period-8 E2M1 -> fp8_143 top-shifted magnitude LUT (`w_e2m1 * 2^5`, max 192.0 = 0x74 <= 0x77,
// zero clipping even at diff == 0 / bs == 254, bit 7 == 0, 0 B .rodata).
static inline uchar256 vmoe_build_fp8_mag_lut(const uchar256 lid) {
  const uchar256 mag = lid & (unsigned char)7u;
  uchar256 lut = (mag << (unsigned char)2u) + (unsigned char)0x58u;
  lut = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x58u, lut);
  return v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, lut);
}

// Interleaved 4-way 64-lane FP32 butterfly sum reduction (zero-MOV shuffles, compact 3-iter loop).
static inline vmoe_f4 vmoe_all_add4(float64 a,
                                    float64 b,
                                    float64 c,
                                    float64 d) {
  float64 ta = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 tb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 tc = v_f32_mov_dual_group_all_b(c, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  float64 td = v_f32_mov_dual_group_all_b(d, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  ta = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  tb = v_f32_mov_dual_group_all_b(b, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  tc = v_f32_mov_dual_group_all_b(c, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  td = v_f32_mov_dual_group_all_b(d, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  ta = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  tb = v_f32_mov_group_b(b, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  tc = v_f32_mov_group_b(c, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  td = v_f32_mov_group_b(d, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;

  uchar256 xm = g_vmoe_xm[0];
  #pragma clang loop unroll(disable)
  for (int st = 0; st < 3; ++st) {
    const uchar256 xm_nxt = g_vmoe_xm[st + 1];
    ta = v_f32_shuffle_b(a, xm, 0, ta);
    tb = v_f32_shuffle_b(b, xm, 0, tb);
    tc = v_f32_shuffle_b(c, xm, 0, tc);
    td = v_f32_shuffle_b(d, xm, 0, td);
    a = a + ta; b = b + tb; c = c + tc; d = d + td;
    xm = xm_nxt;
  }
  const vmoe_f4 r = {a, b, c, d};
  return r;
}

// 1-way 64-lane (or 32-lane when full64==0) FP32 max reduction reusing VLM xor masks.
static inline float64 vmoe_all_max1(float64 a, const int full64) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, t);
  if (full64) {
    t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    a = v_f32_max_b(a, t);
  }
  t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  #pragma clang loop unroll(disable)
  for (int st = 0; st < 3; ++st) {
    t = v_f32_shuffle_b(a, g_vmoe_xm[st], 0, t);
    a = v_f32_max_b(a, t);
  }
  return a;
}

// Quantize one full BF16 activation row into FP8_143 vectors in VLM (`num_tiles` vectors = K / 256)
// with exact power-of-two `row_scale` (0-ULP lossless prior to FP8 rounding):
//   - `linear_f8 == 0`: SWZ-0x100 even/odd interleaved layout matching cold `SW_UNPCK_4_TO_8` loads.
//   - `linear_f8 != 0`: linear `[0..255]` layout matching pre-unpacked `t_hot_w` FP8_143 weights.
// Single-pass HBM load using upper `g_vmoe_pool[tmp_off..]` as BF16 staging.
static inline void vmoe_cache_tok_vlm_f8(tensor x,
                                         const int5 cx_base,
                                         const int dst_off,
                                         const int tmp_off,
                                         const int num_tiles,
                                         const int has_tail64,
                                         const int slot,
                                         const int linear_f8) {
  int5 cx = cx_base;
  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
  const int n_vecs = (num_tiles << 1) + has_tail64;
  #pragma clang loop unroll(disable)
  for (int v = 0; v < n_vecs; ++v) {
    const bfloat128 raw = v_bf16_ld_tnsr_b(cx, x);
    const ushort128 ab = (ushort128)raw & (unsigned short)0x7FFFu;
    const bfloat128 xv = v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, raw, (bfloat128)(bf16)0.0f);
    g_vmoe_pool[tmp_off + v] = xv;
    vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(xv));
    cx[0] += 128;
  }
  const float128 vf = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = v_f32_max_b(vmoe_all_max1(v_f32_max_b(vf.v1, vf.v2), 1), 1.0e-30f);
  const uint64 sc_bits = (((uint64)amax) - 0x03700001u) & 0x7F800000u;
  g_vmoe_cxsc[slot] = (float64)sc_bits;
  const float64 inv_scale_f = (float64)(0x7F000000u - sc_bits);
  const bfloat128 inv_scale_bf =
      convert_float128_to_bfloat128((float128){inv_scale_f, inv_scale_f}, SW_RHNE);

  if (linear_f8) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < num_tiles; ++t) {
      const bfloat128 xa = v_bf16_mul_b(g_vmoe_pool[tmp_off + (t << 1)], inv_scale_bf);
      const bfloat128 xb = v_bf16_mul_b(g_vmoe_pool[tmp_off + (t << 1) + 1], inv_scale_bf);
      g_vmoe_pool[dst_off + t] = (bfloat128)convert_bfloat256_to_minifloat256(
          (bfloat256){xa, xb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < num_tiles; ++t) {
      const bfloat128 xa = v_bf16_mul_b(g_vmoe_pool[tmp_off + (t << 1)], inv_scale_bf);
      const bfloat128 xb = v_bf16_mul_b(g_vmoe_pool[tmp_off + (t << 1) + 1], inv_scale_bf);
      g_vmoe_pool[dst_off + t] =
          (bfloat128)convert_bfloat256_to_minifloat256((bfloat256){xa, xb}, SW_RHNE | SW_CLIP_FP);
    }
  }
  const int pad_end = (num_tiles + 3) & ~3;
  #pragma clang loop unroll(disable)
  for (int t = num_tiles; t < pad_end; ++t) {
    g_vmoe_pool[dst_off + t] = (bfloat128)(bf16)0.0f;
  }
  if (has_tail64) {
    const bfloat128 xt = v_bf16_mul_b(g_vmoe_pool[tmp_off + (num_tiles << 1)], inv_scale_bf);
    const bfloat128 zb = (bfloat128)(bf16)0.0f;
    g_vmoe_pool[dst_off + pad_end] = (bfloat128)convert_bfloat256_to_minifloat256(
        (bfloat256){xt, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  }
}

// ============================================================================
// Native 256-wide Gaudi 2 FP8_143 16-Row Packed Scale Prep & Multi-Token Engines
// ============================================================================

// Branch-free 16-row packed scale preparation (called 4x per 64-row tile instead of 16x):
// packs 4 rows into DG0..DG3 of each `g_vmoe_pk[j]`, reduces all 16 rows simultaneously in a
// 9-bundle software-pipelined 5-step butterfly, and prefetches the next 16 scale rows into L0D.
static inline void vmoe_fp8_prep_scales16(tensor scale, int5 cs, int5 pf_cs) {
  #pragma clang loop unroll(disable)
  for (int j = 0; j < 4; ++j) {
    prefetch(gen_addr(pf_cs, scale), 0); pf_cs[1] += 1;
    prefetch(gen_addr(pf_cs, scale), 0); pf_cs[1] += 1;
    prefetch(gen_addr(pf_cs, scale), 0); pf_cs[1] += 1;
    prefetch(gen_addr(pf_cs, scale), 0); pf_cs[1] += 1;

    const uchar256 r0 = v_u8_ld_tnsr_b(cs, scale, 0); cs[1] += 1;
    const uchar256 r1 = v_u8_ld_tnsr_b(cs, scale, 0); cs[1] += 1;
    const uchar256 r2 = v_u8_ld_tnsr_b(cs, scale, 0); cs[1] += 1;
    const uchar256 r3 = v_u8_ld_tnsr_b(cs, scale, 0); cs[1] += 1;
    const int base = j << 2;
    g_vmoe_sc[base + 0] = r0;
    g_vmoe_sc[base + 1] = r1;
    g_vmoe_sc[base + 2] = r2;
    g_vmoe_sc[base + 3] = r3;

    uchar256 t0 = v_u8_mov_dual_group_all_b(r0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    uchar256 t1 = v_u8_mov_dual_group_all_b(r1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    uchar256 t2 = v_u8_mov_dual_group_all_b(r2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    uchar256 t3 = v_u8_mov_dual_group_all_b(r3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
    uchar256 x0 = v_u8_max_b(r0, t0);
    uchar256 x1 = v_u8_max_b(r1, t1);
    uchar256 x2 = v_u8_max_b(r2, t2);
    uchar256 x3 = v_u8_max_b(r3, t3);

    t0 = v_u8_mov_dual_group_all_b(x0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t1 = v_u8_mov_dual_group_all_b(x1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t2 = v_u8_mov_dual_group_all_b(x2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    t3 = v_u8_mov_dual_group_all_b(x3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
    x0 = v_u8_max_b(x0, t0); x1 = v_u8_max_b(x1, t1); x2 = v_u8_max_b(x2, t2); x3 = v_u8_max_b(x3, t3);

    t0 = v_u8_mov_group_b(x0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t1 = v_u8_mov_group_b(x1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t2 = v_u8_mov_group_b(x2, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    t3 = v_u8_mov_group_b(x3, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
    x0 = v_u8_max_b(x0, t0); x1 = v_u8_max_b(x1, t1); x2 = v_u8_max_b(x2, t2); x3 = v_u8_max_b(x3, t3);

    uchar256 p = v_u8_mov_dual_group_all_b(x1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), x0);
    p = v_u8_mov_dual_group_all_b(x2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), p);
    g_vmoe_pk[j] = v_u8_mov_dual_group_all_b(x3, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), p);
  }

  uchar256 p0 = g_vmoe_pk[0];
  uchar256 p1 = g_vmoe_pk[1];
  uchar256 p2 = g_vmoe_pk[2];
  uchar256 p3 = g_vmoe_pk[3];

  // Zero-NOP branchless software-pipelined 5-step intra-32B u8 max across all 16 rows at once.
  uchar256 mk = g_vmoe_pm[0];
  uchar256 t0 = p0, t1 = p1, t2 = p2, t3 = p3;
  #pragma clang loop unroll(disable)
  for (int st = 0; st < 5; ++st) {
    const uchar256 mk_nxt = g_vmoe_pm[st + 1];
    t0 = v_u8_shuffle_b(p0, mk, 0, t0);
    t1 = v_u8_shuffle_b(p1, mk, 0, t1);
    t2 = v_u8_shuffle_b(p2, mk, 0, t2);
    t3 = v_u8_shuffle_b(p3, mk, 0, t3);
    p0 = v_u8_max_b(p0, t0);
    p1 = v_u8_max_b(p1, t1);
    p2 = v_u8_max_b(p2, t2);
    p3 = v_u8_max_b(p3, t3);
    mk = mk_nxt;
  }

  const uchar256 c0 = v_u8_max_b(v_u8_min_b(p0, (unsigned char)254u), (unsigned char)6u);
  const uchar256 c1 = v_u8_max_b(v_u8_min_b(p1, (unsigned char)254u), (unsigned char)6u);
  const uchar256 c2 = v_u8_max_b(v_u8_min_b(p2, (unsigned char)254u), (unsigned char)6u);
  const uchar256 c3 = v_u8_max_b(v_u8_min_b(p3, (unsigned char)254u), (unsigned char)6u);
  g_vmoe_pk[0] = c0;
  g_vmoe_pk[1] = c1;
  g_vmoe_pk[2] = c2;
  g_vmoe_pk[3] = c3;

  const uint64 ex0 = (((uint64)(c0 - (unsigned char)5u)) << 23u) & 0x7F800000u;
  const uint64 ex1 = (((uint64)(c1 - (unsigned char)5u)) << 23u) & 0x7F800000u;
  const uint64 ex2 = (((uint64)(c2 - (unsigned char)5u)) << 23u) & 0x7F800000u;
  const uint64 ex3 = (((uint64)(c3 - (unsigned char)5u)) << 23u) & 0x7F800000u;
  // Stash packed FP32 scales in g_vmoe_csc[12..15]: loop j=0..3 reads [12+j] before writing [4j..4j+3].
  g_vmoe_csc[12] = (float64)v_u32_sel_eq_u32_b((uint64)p0, 0xFFFFFFFFu, 0x7FC00000u, ex0);
  g_vmoe_csc[13] = (float64)v_u32_sel_eq_u32_b((uint64)p1, 0xFFFFFFFFu, 0x7FC00000u, ex1);
  g_vmoe_csc[14] = (float64)v_u32_sel_eq_u32_b((uint64)p2, 0xFFFFFFFFu, 0x7FC00000u, ex2);
  g_vmoe_csc[15] = (float64)v_u32_sel_eq_u32_b((uint64)p3, 0xFFFFFFFFu, 0x7FC00000u, ex3);

  #pragma clang loop unroll(disable)
  for (int j = 0; j < 4; ++j) {
    const int base = j << 2;
    const uchar256 cp = g_vmoe_pk[j];
    const float64 csc_p = g_vmoe_csc[12 + j];
    const uchar256 r0 = g_vmoe_sc[base + 0];
    const uchar256 r1 = g_vmoe_sc[base + 1];
    const uchar256 r2 = g_vmoe_sc[base + 2];
    const uchar256 r3 = g_vmoe_sc[base + 3];

    const uchar256 cr0 = v_u8_mov_dual_group_all_b(cp, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    const uchar256 cr1 = v_u8_mov_dual_group_all_b(cp, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    const uchar256 cr2 = v_u8_mov_dual_group_all_b(cp, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    const uchar256 cr3 = v_u8_mov_dual_group_all_b(cp, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

    g_vmoe_csc[base + 0] = v_f32_mov_dual_group_all_b(csc_p, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    g_vmoe_csc[base + 1] = v_f32_mov_dual_group_all_b(csc_p, 0xFFFFFFFFu, 1, 1, 1, 1, MkWrA(3, 3, 3, 3), 0);
    g_vmoe_csc[base + 2] = v_f32_mov_dual_group_all_b(csc_p, 0xFFFFFFFFu, 2, 2, 2, 2, MkWrA(3, 3, 3, 3), 0);
    g_vmoe_csc[base + 3] = v_f32_mov_dual_group_all_b(csc_p, 0xFFFFFFFFu, 3, 3, 3, 3, MkWrA(3, 3, 3, 3), 0);

    uchar256 d0 = v_u8_min_b(v_u8_sub_b(cr0, r0, SW_SAT), (unsigned char)16u);
    uchar256 d1 = v_u8_min_b(v_u8_sub_b(cr1, r1, SW_SAT), (unsigned char)16u);
    uchar256 d2 = v_u8_min_b(v_u8_sub_b(cr2, r2, SW_SAT), (unsigned char)16u);
    uchar256 d3 = v_u8_min_b(v_u8_sub_b(cr3, r3, SW_SAT), (unsigned char)16u);

    d0 = v_u8_sel_eq_u8_b(r0, (unsigned char)0u, (unsigned char)16u, d0);
    d1 = v_u8_sel_eq_u8_b(r1, (unsigned char)0u, (unsigned char)16u, d1);
    d2 = v_u8_sel_eq_u8_b(r2, (unsigned char)0u, (unsigned char)16u, d2);
    d3 = v_u8_sel_eq_u8_b(r3, (unsigned char)0u, (unsigned char)16u, d3);

    g_vmoe_sc[base + 0] = d0 << (unsigned char)3u;
    g_vmoe_sc[base + 1] = d1 << (unsigned char)3u;
    g_vmoe_sc[base + 2] = d2 << (unsigned char)3u;
    g_vmoe_sc[base + 3] = d3 << (unsigned char)3u;
  }
}

// 4 weight rows x 1 FP8 VLM token: zero-spill single-tile HW loop (29 bnd/tile, 0 NOPs, 0 spills),
// prolog tiles 2 & 4 prefetch + staggered 2-row/tile in-loop 6-tile-ahead prefetch hidden inside
// free LD/SPU slots (100% unique cache-line coverage, eliminates outer 48-bundle prefetch loop).
static inline vmoe_a4 vmoe_fp8_dot4x1_raw(tensor w,
                                          const int num_tiles,
                                          const int kb,
                                          const int x_off0,
                                          const int5 at0,
                                          const int sc_off) {
  int5 cw0 = at0;
  int5 cw1 = cw0; cw1[1] += 1;
  int5 cw2 = cw1; cw2[1] += 1;
  int5 cw3 = cw2; cw3[1] += 1;
  const uchar256 mlut = g_vmoe_xm[4];
  const uchar256 slut = g_vmoe_xm[5];
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a0 = z256, a1 = z256, a2 = z256, a3 = z256;

  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
  uchar256 u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_LD_W); cw2[0] += 128;
  uchar256 u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_LD_W); cw3[0] += 128;

  const int last_tile = num_tiles - 1;
  const int pf_lim = s_i32_max(0, kb - 128);
  {
    const int p2 = s_i32_min(2, last_tile) << 7;
    const int p4 = s_i32_min(4, last_tile) << 7;
    int5 pf = at0;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      pf[0] = p2; prefetch(gen_addr(pf, w), 0);
      pf[0] = p4; prefetch(gen_addr(pf, w), 0);
      pf[1] += 1;
    }
  }

  uchar256 mt0 = mlut, mt1 = mlut, sg0 = slut, sg1 = slut;
  #pragma clang loop unroll(disable)
  for (int t8 = 0; t8 < num_tiles; t8 += 8) {
    const uchar256 c0 = g_vmoe_sc[sc_off + 0];
    const uchar256 c1 = g_vmoe_sc[sc_off + 1];
    const uchar256 c2 = g_vmoe_sc[sc_off + 2];
    const uchar256 c3 = g_vmoe_sc[sc_off + 3];
    const uchar256 sd0 = VMOE_BCAST_DG0_U8(c0);
    const uchar256 sd1 = VMOE_BCAST_DG0_U8(c1);
    const uchar256 sd2 = VMOE_BCAST_DG0_U8(c2);
    const uchar256 sd3 = VMOE_BCAST_DG0_U8(c3);
    if (num_tiles > 8) {
      g_vmoe_sc[sc_off + 0] = VMOE_ROT_DG_U8(c0);
      g_vmoe_sc[sc_off + 1] = VMOE_ROT_DG_U8(c1);
      g_vmoe_sc[sc_off + 2] = VMOE_ROT_DG_U8(c2);
      g_vmoe_sc[sc_off + 3] = VMOE_ROT_DG_U8(c3);
    }
    uchar256 ix = g_vmoe_xm[3];

    const int sub_n = s_i32_min(8, num_tiles - t8);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < sub_n; ++t) {
      const uchar256 o0 = u0 | m80;
      const uchar256 o1 = u1 | m80;
      const uchar256 sh0 = v_u8_shuffle_b(sd0, ix, 0, u0);
      const uchar256 sh1 = v_u8_shuffle_b(sd1, ix, 0, u1);
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      const minifloat256 xv = (minifloat256)g_vmoe_pool[x_off0 + t8 + t];
      mt0 = v_u8_shuffle_b(mlut, o0, 0, mt0);
      mt1 = v_u8_shuffle_b(mlut, o1, 0, mt1);
      sg0 = v_u8_shuffle_b(slut, o0, 0, sg0);
      sg1 = v_u8_shuffle_b(slut, o1, 0, sg1);
      const uchar256 o2 = u2 | m80;
      const uchar256 o3 = u3 | m80;
      const uchar256 sh2 = v_u8_shuffle_b(sd2, ix, 0, u2);
      const uchar256 sh3 = v_u8_shuffle_b(sd3, ix, 0, u3);
      u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_LD_W); cw2[0] += 128;
      u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_LD_W); cw3[0] += 128;
      {
        int5 pf = cw0;
        pf[0] = s_i32_min(cw0[0] + 512, pf_lim);
        pf[1] = at0[1] + ((t & 1) << 1);
        prefetch(gen_addr(pf, w), 0); pf[1] += 1;
        prefetch(gen_addr(pf, w), 0);
      }
      const uchar256 ms0 = v_u8_sub_b(mt0, sh0, SW_SAT);
      const uchar256 ms1 = v_u8_sub_b(mt1, sh1, SW_SAT);
      mt0 = v_u8_shuffle_b(mlut, o2, 0, mt0);
      mt1 = v_u8_shuffle_b(mlut, o3, 0, mt1);
      const minifloat256 w0 = (minifloat256)(ms0 | sg0);
      const minifloat256 w1 = (minifloat256)(ms1 | sg1);
      sg0 = v_u8_shuffle_b(slut, o2, 0, sg0);
      sg1 = v_u8_shuffle_b(slut, o3, 0, sg1);
      const uchar256 ms2 = v_u8_sub_b(mt0, sh2, SW_SAT);
      const uchar256 ms3 = v_u8_sub_b(mt1, sh3, SW_SAT);
      const minifloat256 w2 = (minifloat256)(ms2 | sg0);
      const minifloat256 w3 = (minifloat256)(ms3 | sg1);
      a0 = v_f8_mac_acc32_b(xv, w0, a0);
      a1 = v_f8_mac_acc32_b(xv, w1, a1);
      ix = v_u8_add_b(ix, (unsigned char)8u);
      a2 = v_f8_mac_acc32_b(xv, w2, a2);
      a3 = v_f8_mac_acc32_b(xv, w3, a3);
    }
  }
  const vmoe_a4 r = {a0, a1, a2, a3};
  return r;
}

// 2 weight rows x 2 FP8 VLM tokens (g_eff == 2): 2-tile pair interleaving (4 decodes in flight ->
// 0 decode NOPs), 2x weight reuse, 4 float256 accumulators (0 spills), prolog tiles 2 & 4 prefetch
// + 6-tile-ahead in-loop prefetch, HW-loop t8 inner pair loop, and even-padded auto_inc x loads.
static inline vmoe_a4 vmoe_fp8_dot2x2_raw(tensor w,
                                          const int num_tiles,
                                          const int kb,
                                          const int x_off0,
                                          const int x_off1,
                                          const int5 at0,
                                          const int sc_off) {
  int5 cw0 = at0;
  int5 cw1 = cw0; cw1[1] += 1;
  const uchar256 mlut = g_vmoe_xm[4];
  const uchar256 slut = g_vmoe_xm[5];
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a00 = z256, a01 = z256, a10 = z256, a11 = z256;

  uchar256 u0a = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1a = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
  const int last_tile = num_tiles - 1;
  const int pf_lim = s_i32_max(0, kb - 128);
  {
    const int p2 = s_i32_min(2, last_tile) << 7;
    const int p4 = s_i32_min(4, last_tile) << 7;
    int5 pf = at0;
    pf[0] = p2; prefetch(gen_addr(pf, w), 0);
    pf[1] += 1; prefetch(gen_addr(pf, w), 0);
    pf[0] = p4; prefetch(gen_addr(pf, w), 0);
    pf[1] -= 1; prefetch(gen_addr(pf, w), 0);
  }

  uchar256 sc0 = g_vmoe_sc[sc_off + 0];
  uchar256 sc1 = g_vmoe_sc[sc_off + 1];
  uchar256 mt0 = mlut, mt1 = mlut, sg0 = slut, sg1 = slut;
  #pragma clang loop unroll(disable)
  for (int t8 = 0; t8 < num_tiles; t8 += 8) {
    const uchar256 sd0 = VMOE_BCAST_DG0_U8(sc0); sc0 = VMOE_ROT_DG_U8(sc0);
    const uchar256 sd1 = VMOE_BCAST_DG0_U8(sc1); sc1 = VMOE_ROT_DG_U8(sc1);
    uchar256 ix = g_vmoe_xm[3];

    const int rem8 = s_i32_min(8, num_tiles - t8);
    #pragma clang loop unroll(disable)
    for (int dt = 0; dt < rem8; dt += 2) {
      const int tile = t8 + dt;
      // When num_tiles is odd and tile==last_tile, cw[0]==kb (HW OOB -> 0x00) and pool[x_off+num_tiles]==0.0!
      const uchar256 u0b = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      const uchar256 u1b = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      {
        int5 pf = cw0;
        pf[0] = s_i32_min(cw0[0] + 512, pf_lim);
        prefetch(gen_addr(pf, w), 0); pf[1] += 1;
        prefetch(gen_addr(pf, w), 0);
      }
      const uchar256 o0a = u0a | m80;
      const uchar256 o1a = u1a | m80;
      const uchar256 sh0a = v_u8_shuffle_b(sd0, ix, 0, u0a);
      const uchar256 sh1a = v_u8_shuffle_b(sd1, ix, 0, u1a);
      u0a = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1a = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      const uchar256 ix_b = v_u8_add_b(ix, (unsigned char)8u);
      const uchar256 o0b = u0b | m80;
      const uchar256 o1b = u1b | m80;
      const uchar256 sh0b = v_u8_shuffle_b(sd0, ix_b, 0, u0b);
      const uchar256 sh1b = v_u8_shuffle_b(sd1, ix_b, 0, u1b);
      ix = v_u8_add_b(ix_b, (unsigned char)8u);

      mt0 = v_u8_shuffle_b(mlut, o0a, 0, mt0);
      mt1 = v_u8_shuffle_b(mlut, o1a, 0, mt1);
      sg0 = v_u8_shuffle_b(slut, o0a, 0, sg0);
      sg1 = v_u8_shuffle_b(slut, o1a, 0, sg1);
      const uchar256 ms0a = v_u8_sub_b(mt0, sh0a, SW_SAT);
      const uchar256 ms1a = v_u8_sub_b(mt1, sh1a, SW_SAT);
      const uchar256 mt0b = v_u8_shuffle_b(mlut, o0b, 0, o0a);
      const uchar256 mt1b = v_u8_shuffle_b(mlut, o1b, 0, o1a);
      const minifloat256 w0a = (minifloat256)(ms0a | sg0);
      const minifloat256 w1a = (minifloat256)(ms1a | sg1);
      const uchar256 sg0b = v_u8_shuffle_b(slut, o0b, 0, sh0a);
      const uchar256 sg1b = v_u8_shuffle_b(slut, o1b, 0, sh1a);
      const uchar256 ms0b = v_u8_sub_b(mt0b, sh0b, SW_SAT);
      const uchar256 ms1b = v_u8_sub_b(mt1b, sh1b, SW_SAT);

      const minifloat256 x0a = (minifloat256)g_vmoe_pool[x_off0 + tile];
      const minifloat256 x1a = (minifloat256)g_vmoe_pool[x_off1 + tile];
      const minifloat256 w0b = (minifloat256)(ms0b | sg0b);
      const minifloat256 w1b = (minifloat256)(ms1b | sg1b);
      const minifloat256 x0b = (minifloat256)g_vmoe_pool[x_off0 + tile + 1];
      const minifloat256 x1b = (minifloat256)g_vmoe_pool[x_off1 + tile + 1];
      a00 = v_f8_mac_acc32_b(x0a, w0a, a00);
      a01 = v_f8_mac_acc32_b(x1a, w0a, a01);
      a10 = v_f8_mac_acc32_b(x0a, w1a, a10);
      a11 = v_f8_mac_acc32_b(x1a, w1a, a11);
      a00 = v_f8_mac_acc32_b(x0b, w0b, a00);
      a01 = v_f8_mac_acc32_b(x1b, w0b, a01);
      a10 = v_f8_mac_acc32_b(x0b, w1b, a10);
      a11 = v_f8_mac_acc32_b(x1b, w1b, a11);
    }
  }
  const vmoe_a4 r = {a00, a01, a10, a11};
  return r;
}

// 1 weight row x 4 FP8 VLM tokens (g_eff >= 3): single-pass 4x weight reuse (cuts HBM reads and
// MXFP4 decode by 2x vs calling dot2x2 twice), 4-tile quad interleaved zero-NOP decode (4 decodes
// in flight -> 0 VPU latency stalls, ~12 bnd/tile), 4 float256 accumulators (16 VRFs, 0 spills),
// prolog tiles 2 & 4 prefetch + 6/8-tile-ahead in-loop cache-line prefetches.
static inline vmoe_a4 vmoe_fp8_dot1x4_raw(tensor w,
                                          const int num_tiles,
                                          const int kb,
                                          const int x_off0,
                                          const int x_off1,
                                          const int x_off2,
                                          const int x_off3,
                                          const int5 at0,
                                          const int sc_off) {
  int5 cw0 = at0;
  const uchar256 mlut = g_vmoe_xm[4];
  const uchar256 slut = g_vmoe_xm[5];
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a0 = z256, a1 = z256, a2 = z256, a3 = z256;

  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  const int last_tile = num_tiles - 1;
  const int pf_lim = s_i32_max(0, kb - 128);
  {
    int5 pf = at0;
    pf[0] = s_i32_min(2, last_tile) << 7; prefetch(gen_addr(pf, w), 0);
    pf[0] = s_i32_min(4, last_tile) << 7; prefetch(gen_addr(pf, w), 0);
  }

  uchar256 sc0 = g_vmoe_sc[sc_off];
  uchar256 mt0 = mlut, mt1 = mlut, sg0 = slut, sg1 = slut;
  #pragma clang loop unroll(disable)
  for (int t8 = 0; t8 < num_tiles; t8 += 8) {
    const uchar256 sd0 = VMOE_BCAST_DG0_U8(sc0); sc0 = VMOE_ROT_DG_U8(sc0);
    uchar256 ix = g_vmoe_xm[3];

    const int rem8 = s_i32_min(8, num_tiles - t8);
    #pragma clang loop unroll(disable)
    for (int dt = 0; dt < rem8; dt += 4) {
      const int tile = t8 + dt;
      // Prefetch next 2 cache lines (tiles +6 and +8) once per 4 tiles = 100% cache line coverage.
      {
        int5 pf = cw0;
        pf[0] = s_i32_min(cw0[0] + 512, pf_lim); prefetch(gen_addr(pf, w), 0);
        pf[0] = s_i32_min(cw0[0] + 768, pf_lim); prefetch(gen_addr(pf, w), 0);
      }
      const uchar256 u2 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      const uchar256 u3 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;

      // Quad-interleaved decode: tiles 0, 1, 2, 3 (4 independent lanes -> 0 VPU latency bubbles).
      const uchar256 o0 = u0 | m80;
      const uchar256 o1 = u1 | m80;
      const uchar256 o2 = u2 | m80;
      const uchar256 o3 = u3 | m80;
      const uchar256 ix1 = v_u8_add_b(ix, (unsigned char)8u);
      const uchar256 sh0 = v_u8_shuffle_b(sd0, ix, 0, u0);
      const uchar256 ix2 = v_u8_add_b(ix, (unsigned char)16u);
      const uchar256 ix3 = v_u8_add_b(ix, (unsigned char)24u);
      ix = v_u8_add_b(ix, (unsigned char)32u);
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;

      const uchar256 sh1 = v_u8_shuffle_b(sd0, ix1, 0, o1);
      const uchar256 sh2 = v_u8_shuffle_b(sd0, ix2, 0, u2);
      const uchar256 sh3 = v_u8_shuffle_b(sd0, ix3, 0, u3);
      mt0 = v_u8_shuffle_b(mlut, o0, 0, mt0);
      mt1 = v_u8_shuffle_b(mlut, o1, 0, mt1);
      sg0 = v_u8_shuffle_b(slut, o0, 0, sg0);
      sg1 = v_u8_shuffle_b(slut, o1, 0, sg1);
      const uchar256 ms0 = v_u8_sub_b(mt0, sh0, SW_SAT);
      const uchar256 ms1 = v_u8_sub_b(mt1, sh1, SW_SAT);
      const uchar256 mt2 = v_u8_shuffle_b(mlut, o2, 0, o0);
      const uchar256 mt3 = v_u8_shuffle_b(mlut, o3, 0, o1);
      const minifloat256 w0 = (minifloat256)(ms0 | sg0);
      const minifloat256 w1 = (minifloat256)(ms1 | sg1);
      const uchar256 sg2 = v_u8_shuffle_b(slut, o2, 0, sh0);
      const uchar256 sg3 = v_u8_shuffle_b(slut, o3, 0, sh1);
      const uchar256 ms2 = v_u8_sub_b(mt2, sh2, SW_SAT);
      const uchar256 ms3 = v_u8_sub_b(mt3, sh3, SW_SAT);

      const minifloat256 x0a = (minifloat256)g_vmoe_pool[x_off0 + tile];
      const minifloat256 x1a = (minifloat256)g_vmoe_pool[x_off1 + tile];
      const minifloat256 x2a = (minifloat256)g_vmoe_pool[x_off2 + tile];
      const minifloat256 x3a = (minifloat256)g_vmoe_pool[x_off3 + tile];
      const minifloat256 w2 = (minifloat256)(ms2 | sg2);
      const minifloat256 w3 = (minifloat256)(ms3 | sg3);
      a0 = v_f8_mac_acc32_b(x0a, w0, a0);
      a1 = v_f8_mac_acc32_b(x1a, w0, a1);
      a2 = v_f8_mac_acc32_b(x2a, w0, a2);
      a3 = v_f8_mac_acc32_b(x3a, w0, a3);

      const minifloat256 x0b = (minifloat256)g_vmoe_pool[x_off0 + tile + 1];
      const minifloat256 x1b = (minifloat256)g_vmoe_pool[x_off1 + tile + 1];
      const minifloat256 x2b = (minifloat256)g_vmoe_pool[x_off2 + tile + 1];
      const minifloat256 x3b = (minifloat256)g_vmoe_pool[x_off3 + tile + 1];
      a0 = v_f8_mac_acc32_b(x0b, w1, a0);
      a1 = v_f8_mac_acc32_b(x1b, w1, a1);
      a2 = v_f8_mac_acc32_b(x2b, w1, a2);
      a3 = v_f8_mac_acc32_b(x3b, w1, a3);

      const minifloat256 x0c = (minifloat256)g_vmoe_pool[x_off0 + tile + 2];
      const minifloat256 x1c = (minifloat256)g_vmoe_pool[x_off1 + tile + 2];
      const minifloat256 x2c = (minifloat256)g_vmoe_pool[x_off2 + tile + 2];
      const minifloat256 x3c = (minifloat256)g_vmoe_pool[x_off3 + tile + 2];
      a0 = v_f8_mac_acc32_b(x0c, w2, a0);
      a1 = v_f8_mac_acc32_b(x1c, w2, a1);
      a2 = v_f8_mac_acc32_b(x2c, w2, a2);
      a3 = v_f8_mac_acc32_b(x3c, w2, a3);

      const minifloat256 x0d = (minifloat256)g_vmoe_pool[x_off0 + tile + 3];
      const minifloat256 x1d = (minifloat256)g_vmoe_pool[x_off1 + tile + 3];
      const minifloat256 x2d = (minifloat256)g_vmoe_pool[x_off2 + tile + 3];
      const minifloat256 x3d = (minifloat256)g_vmoe_pool[x_off3 + tile + 3];
      a0 = v_f8_mac_acc32_b(x0d, w3, a0);
      a1 = v_f8_mac_acc32_b(x1d, w3, a1);
      a2 = v_f8_mac_acc32_b(x2d, w3, a2);
      a3 = v_f8_mac_acc32_b(x3d, w3, a3);
    }
  }
  const vmoe_a4 r = {a0, a1, a2, a3};
  return r;
}

// Single shared 64-element linear tail helper (for TP4 K=576 -> kb=288 = 2*128 + 32): branchless VLM store keeps .text < 64 KiB.
static inline vmoe_f4 vmoe_fp8_add_tail64(tensor w, const int num_tiles, const int5 at0, const int sc_off,
                                          const int is_4x1, const int is_1x4,
                                          const int x_off0, const int x_off1, const int x_off2, const int x_off3,
                                          vmoe_f4 raw) {
  const int tail_x = (num_tiles + 3) & ~3;
  const uchar256 lid8 = (uchar256)read_lane_id_1b_b();
  const uchar256 ix_t = (unsigned char)0x80u | ((lid8 >> (unsigned char)5u) + (unsigned char)((num_tiles & 7) << 3));
  const uchar256 mlut = g_vmoe_xm[4];
  const uchar256 slut = g_vmoe_xm[5];
  const uchar256 m80  = (uchar256)(unsigned char)0x80u;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  int5 ct = at0;
  ct[0] = num_tiles << 7;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 4; ++i) {
    const int ri = is_1x4 ? 0 : (is_4x1 ? i : (i >> 1));
    const int ti = is_4x1 ? 0 : (is_1x4 ? i : (i & 1));
    const int xo = (ti == 0) ? x_off0 : ((ti == 1) ? x_off1 : ((ti == 2) ? x_off2 : x_off3));
    ct[1] = at0[1] + ri;
    const uchar256 u  = v_u8_ld_tnsr_b(ct, w, VMOE_LD_W);
    const uchar256 sd = VMOE_BCAST_DG0_U8(g_vmoe_sc[sc_off + ri]);
    const uchar256 mt = v_u8_shuffle_b(mlut, u | m80, 0, mlut);
    const uchar256 sg = v_u8_shuffle_b(slut, u | m80, 0, slut);
    const uchar256 sh = v_u8_shuffle_b(sd, ix_t, 0, u);
    const minifloat256 wr = (minifloat256)(v_u8_sub_b(mt, sh, SW_SAT) | sg);
    const float256 t = v_f8_mac_acc32_b((minifloat256)g_vmoe_pool[xo + tail_x], wr, z256);
    g_vmoe_pk[i] = (uchar256)((t.v1 + t.v2) + (t.v3 + t.v4));
  }
  raw.a = raw.a + (float64)g_vmoe_pk[0];
  raw.b = raw.b + (float64)g_vmoe_pk[1];
  raw.c = raw.c + (float64)g_vmoe_pk[2];
  raw.d = raw.d + (float64)g_vmoe_pk[3];
  return raw;
}

// Unified pre-unpacked native linear FP8_143 hot-expert dot product (4x1, 2x2, 1x4): keeps .text < 64 KiB.
static inline vmoe_a4 vmoe_fp8_dot_hot_f8(tensor hot_w,
                                          const int num_tiles,
                                          const int is_4x1,
                                          const int is_1x4,
                                          const int x_off0,
                                          const int x_off1,
                                          const int x_off2,
                                          const int x_off3,
                                          const int5 at0) {
  int5 cw0 = at0;
  int5 cw1 = cw0; cw1[1] += is_1x4 ? 0 : 1;
  int5 cw2 = cw0; cw2[1] += is_4x1 ? 2 : 0;
  int5 cw3 = cw0; cw3[1] += is_4x1 ? 3 : 0;
  const float256 z256 = {(float64)0.0f, (float64)0.0f, (float64)0.0f, (float64)0.0f};
  float256 a0 = z256, a1 = z256, a2 = z256, a3 = z256;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < num_tiles; ++t) {
    const minifloat256 w0 = (minifloat256)v_u8_ld_tnsr_b(cw0, hot_w, SW_L0CS); cw0[0] += 256;
    const minifloat256 x0 = (minifloat256)g_vmoe_pool[x_off0 + t];
    if (is_1x4) {
      a0 = v_f8_mac_acc32_b(x0, w0, a0);
      a1 = v_f8_mac_acc32_b((minifloat256)g_vmoe_pool[x_off1 + t], w0, a1);
      a2 = v_f8_mac_acc32_b((minifloat256)g_vmoe_pool[x_off2 + t], w0, a2);
      a3 = v_f8_mac_acc32_b((minifloat256)g_vmoe_pool[x_off3 + t], w0, a3);
    } else if (is_4x1) {
      const minifloat256 w1 = (minifloat256)v_u8_ld_tnsr_b(cw1, hot_w, SW_L0CS); cw1[0] += 256;
      const minifloat256 w2 = (minifloat256)v_u8_ld_tnsr_b(cw2, hot_w, SW_L0CS); cw2[0] += 256;
      const minifloat256 w3 = (minifloat256)v_u8_ld_tnsr_b(cw3, hot_w, SW_L0CS); cw3[0] += 256;
      a0 = v_f8_mac_acc32_b(x0, w0, a0);
      a1 = v_f8_mac_acc32_b(x0, w1, a1);
      a2 = v_f8_mac_acc32_b(x0, w2, a2);
      a3 = v_f8_mac_acc32_b(x0, w3, a3);
    } else {
      const minifloat256 w1 = (minifloat256)v_u8_ld_tnsr_b(cw1, hot_w, SW_L0CS); cw1[0] += 256;
      const minifloat256 x1 = (minifloat256)g_vmoe_pool[x_off1 + t];
      a0 = v_f8_mac_acc32_b(x0, w0, a0);
      a1 = v_f8_mac_acc32_b(x1, w0, a1);
      a2 = v_f8_mac_acc32_b(x0, w1, a2);
      a3 = v_f8_mac_acc32_b(x1, w1, a3);
    }
  }
  const vmoe_a4 r = {a0, a1, a2, a3};
  return r;
}

// Mode 0 epilogue: SwiGLU (pure-VPU interleaved sigmoid + uw clamp to hide 4-cycle VPU latency)
// + exact block-32 E4M3FN fake quant -> BF16.
static inline bfloat128 vmoe_swiglu_bf16(float64 g,
                                         float64 u,
                                         const float rw,
                                         const float lim,
                                         const int flags) {
  g = v_f32_min_b(g, lim);
  const float64 u_lo = v_f32_max_b(u, -lim);
  const uint64 in_u = (uint64)g | 0x80000000u;
  const float64 in = (float64)in_u;
  const float64 u_cl = v_f32_min_b(u_lo, lim);
  const float64 xc = v_f32_max_b(in, -87.33654022f);
  const float64 uw = u_cl * rw;
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  const float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  const float64 r2 = r * r;
  const float64 c23 = v_f32_mac_b(r, 1.66666672e-01f, 0.5f, 0);
  const float64 p = v_f32_mac_b(r2, v_f32_mac_b(r2, 4.16666679e-02f, c23, 0), r + 1.0f, 0);
  const float64 e = v_f32_sel_less_f32_b(
      in, -87.33654022f, 0.0f, (float64)v_i32_add_b((int64)p, v_i32_shl_b(ni, 23)));
  const float64 d = 1.0f + e;
  const float64 e2 = e * e;
  const float64 q0 = v_f32_mac_b(e, -8.91733289e-01f, 1.0f, 0);
  const float64 q1 = v_f32_mac_b(e, -1.42703161e-01f, 5.34430265e-01f, 0);
  const float64 y0 = v_f32_mac_b(e2, q1, q0, 0);
  const float64 y = v_f32_mac_b(y0, v_f32_mac_b(-d, y0, 1.0f, 0), y0, 0);
  const float64 res = v_f32_sel_geq_f32_b(g, 0.0f, y, e * y);
  const float64 sig = v_f32_sel_grt_u32_b(in_u, 0xFF800000u, g, res);
  float64 h = (g * sig) * uw;
  if (flags & VMOE_FLAG_Q32_ACT) {
    // Bit-exact block-32 E4M3FN fake quant (`dsv4_q32_exp` + `dsv4_q32_half`) with fused bit math.
    h = v_f32_sel_less_i32_b((int64)read_lane_id_4b_b(), 32, h, 0.0f);
    const bfloat128 b_tmp = convert_float128_to_bfloat128((float128){h, (float64)0.0f}, SW_RHNE);
    const float64 hb = convert_bfloat128_to_float128(b_tmp, 0).v1;
    const float64 amax = vmoe_all_max1(v_f32_abs_b(hb), 0);
    const uint64 tb = (uint64)(v_f32_max_b(amax, 1e-4f) * (1.0f / 448.0f));
    const uint64 s_bits = (tb + 0x007FFFFFu) & 0x7F800000u;
    const uint64 vb = (uint64)(hb * (float64)(0x7F000000u - s_bits));
    const uint64 ab = vb & 0x7FFFFFFFu;
    const float64 magic = (float64)(v_u32_max_b(ab & 0x7F800000u, 121u << 23u) + 0x0A400000u);
    const float64 rq = ((float64)ab + magic) - magic;
    h = (float64)((uint64)rq | (vb & 0x80000000u)) * (float64)s_bits;
  }
  return convert_float128_to_bfloat128((float128){h, (float64)0.0f}, SW_LINEAR | SW_RHNE);
}

void main(tensor x,
          tensor w,
          tensor scale,
          tensor active_e,
          tensor active_cnt,
          tensor active_tok,
          tensor active_w,
          tensor meta_out,
          tensor out,
          tensor t_hot_map,
          tensor t_hot_w,
          tensor t_hot_cs,
          int mode,
          int num_tokens,
          int flags,
          float swiglu_limit) {
  const int5 idx_start = get_index_space_offset();
  const int5 idx_end = idx_start + get_index_space_size();

  const int kb = (int)get_dim_size(w, 0);
  const int n_dim = (int)get_dim_size(w, 1);
  const int parts = (int)get_dim_size(w, 2);
  const int e_local = (int)get_dim_size(w, 3);
  const int is_m0 = (mode == 0) ? 1 : 0;
  const int out_d0 = (int)get_dim_size(out, 0);
  const int out_d1 = (int)get_dim_size(out, 1);
  const int x_d1 = (int)get_dim_size(x, 1);
  const int max_slots = s_i32_min((int)get_dim_size(active_tok, 0), is_m0 ? out_d1 : x_d1);
  const int t_eff = s_i32_min(num_tokens, is_m0 ? x_d1 : s_i32_min(out_d1, VMOE_MAX_T));
  const int n_tiles = s_i32_min(n_dim, out_d0) >> (is_m0 ? 5 : 6);
  // Fail-closed unified guard across both modes: requires SWZ-0x100 weights (or 32B/64-elem linear tail, e.g. K=576) & K <= 8192.
  const int has_tail64 = ((kb & 127) == 32) ? 1 : 0;
  const unsigned int b0 = (((unsigned int)(kb - 1)) & ~4095u) | (has_tail64 ? 0u : (((unsigned int)kb) & 127u));
  const unsigned int b1 = (((unsigned int)mode) & ~1u) | (((unsigned int)flags) & (unsigned int)VMOE_FLAG_LINEAR_W);
  const unsigned int b2 = ((unsigned int)n_dim) & (is_m0 ? 31u : 63u);
  const int num_tiles = kb >> 7;  // Full K/256 SWZ tiles, guaranteed in [1..32]
  const int min_pos = s_i32_min(s_i32_min(s_i32_min(e_local, t_eff), num_tiles), s_i32_min(n_tiles, parts - is_m0));
  if (((b0 | b1) | b2) != 0u || min_pos <= 0) {
    return;
  }
  const int n_act_raw = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, meta_out));
  const int n_act_cap = s_i32_min(e_local, is_m0 ? (int)get_dim_size(out, 2) : (int)get_dim_size(x, 2));
  int n_act_eff = s_i32_min(s_i32_max(n_act_raw, 0), n_act_cap);
  const int accum_y = (flags & VMOE_FLAG_ACCUM_Y) ? 1 : 0;
  if (s_i32_min(n_act_eff, max_slots) <= 0) {
    if (is_m0 || accum_y) return;
    n_act_eff = 0;
  }

  const int w_cnt = (flags & VMOE_FLAG_BALANCED_N) ? ((flags >> VMOE_WORKER_CNT_SHIFT) & 0xFF) : 0;
  const int w_in_mid = (flags & VMOE_FLAG_MUL_W_IN_MID) ? 1 : 0;
  const int want_rw = is_m0 ? w_in_mid : (1 - w_in_mid);

  // Strictly gated on VMOE_FLAG_HOT_FP8: never touches t_hot_map/t_hot_w/t_hot_cs when unset.
  int hot_slots = 0;
  int hot_rec_hits = 0;
  if (flags & VMOE_FLAG_HOT_FP8) {
    const int hs = (int)get_dim_size(t_hot_w, 3);
    const int req_parts = is_m0 ? 2 : 1;
    if (hs > 0 &&
        (int)get_dim_size(t_hot_map, 0) >= e_local &&
        (int)get_dim_size(t_hot_w, 0) == (kb << 1) &&
        (int)get_dim_size(t_hot_w, 1) >= n_dim &&
        (int)get_dim_size(t_hot_w, 2) >= req_parts &&
        (int)get_dim_size(t_hot_cs, 0) >= n_dim &&
        (int)get_dim_size(t_hot_cs, 1) >= req_parts &&
        (int)get_dim_size(t_hot_cs, 2) >= hs) {
      hot_slots = hs;
      if (is_m0 && (int)get_dim_size(t_hot_map, 1) >= 2) {
        hot_rec_hits = 1;
      }
    }
  }

  // Mode-specific balanced work partitioning:
  //   Mode 0: division-free cost-weighted flattened 1D (ae, N/128) partition via vmoe_ae_cost(c).
  //   Mode 1: balanced N-tiles + VMOE_FLAG_M1_SPLIT_REM token-sliced remainder tile balance.
  int ae_beg = is_m0 ? idx_start[1] : 0;
  int ae_end = is_m0 ? s_i32_min(idx_end[1], n_act_eff) : n_act_eff;
  int m0_cl_lim = 0;
  int m0_u_beg = idx_start[0];
  int m0_u_end = s_i32_min(idx_end[0], n_tiles);
  int nt_beg = is_m0 ? 0 : m0_u_beg;
  int nt_end = is_m0 ? 1 : m0_u_end;
  int m1_has_rem = 0, m1_rem_nt = 0, rem_tb = 0, rem_te = 0;

  if (w_cnt > 0 && (!is_m0 || n_act_eff <= 384)) {
    const int w_id = idx_start[0];
    if ((unsigned int)w_id >= (unsigned int)w_cnt) return;
    if (is_m0) {
      m0_cl_lim = (n_tiles + 3) >> 2;
      int sum_w = 0;
      #pragma clang loop unroll(disable)
      for (int ae = 0; ae < n_act_eff; ++ae) {
        const int c_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
        const int c_cl = s_i32_min(s_i32_max(c_raw, 0), max_slots);
        int w_ae = vmoe_ae_cost(c_cl);
        if (hot_slots > 0) {
          const int e_ae = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_e));
          int is_h = 0;
          if ((unsigned int)e_ae < (unsigned int)e_local) {
            const int hs = s_i32_ld_g(gen_addr((int5){e_ae, 0, 0, 0, 0}, t_hot_map));
            if ((unsigned int)hs < (unsigned int)hot_slots) is_h = 1;
            if (hot_rec_hits && w_id == 0 && c_cl > 0) {
              int __global__ *p_hc = (int __global__ *)gen_addr((int5){e_ae, 1, 0, 0, 0}, t_hot_map);
              s_i32_st_g(p_hc, s_i32_ld_g(p_hc) + c_cl);
            }
          }
          // Cold MXFP4 takes ~2x longer per tile than pre-unpacked FP8_143: weight cold 2x for 24-TPC balance.
          if (!is_h) w_ae <<= 1;
        }
        g_vmoe_cost[ae] = w_ae;
        sum_w += w_ae;
      }
      const int total_cost = sum_w * m0_cl_lim;
      m0_u_beg = 0;
      m0_u_end = n_act_eff * m0_cl_lim;
      ae_beg = 0;
      ae_end = n_act_eff;
      // Exact division-free prefix-sum split: floor(T / w_cnt) >= P(u) <=> P(u) * w_cnt <= T.
      #pragma clang loop unroll(disable)
      for (int side = 0; side < 2; ++side) {
        const int tgt_w = (w_id + side) * total_cost;
        int lhs = 0, u_base = 0;
        #pragma clang loop unroll(disable)
        for (int ae = 0; ae < n_act_eff; ++ae) {
          const int step = g_vmoe_cost[ae] * w_cnt;
          const int lhs_next = lhs + step * m0_cl_lim;
          if (tgt_w < lhs_next) {
            int cl = 0;
            #pragma clang loop unroll(disable)
            while (lhs + step <= tgt_w) { lhs += step; ++cl; }
            const int u_pos = u_base + cl;
            if (side == 0) { ae_beg = ae; m0_u_beg = u_pos; }
            else { m0_u_end = u_pos; ae_end = (cl == 0) ? ae : (ae + 1); }
            break;
          }
          lhs = lhs_next;
          u_base += m0_cl_lim;
        }
      }
    } else {
      const int q = vmoe_udiv_small(n_tiles, w_cnt);
      const int rem = n_tiles - q * w_cnt;
      const int t_lim = (rem * 3 <= w_cnt) ? 96 : ((rem * 2 <= w_cnt) ? 85 : 0);
      if ((flags & VMOE_FLAG_M1_SPLIT_REM) && rem > 0 && t_eff >= 2 && (q == 0 || t_eff <= t_lim)) {
        nt_beg = w_id * q;
        nt_end = nt_beg + q;
        int grp = 0, grp_beg = 0, grp_end = 0, acc_g = 0;
        #pragma clang loop unroll(disable)
        for (int g_i = 0; g_i < rem; ++g_i) {
          acc_g += w_cnt;
          #pragma clang loop unroll(disable)
          while (acc_g >= rem) { acc_g -= rem; ++grp_end; }
          if (w_id < grp_end) { grp = g_i; break; }
          grp_beg = grp_end;
        }
        m1_rem_nt = q * w_cnt + grp;
        const int grp_sz = grp_end - grp_beg;
        const int sub = w_id - grp_beg;
        #pragma clang loop unroll(disable)
        for (int sd = 0; sd < 2; ++sd) {
          const int tv = vmoe_udiv_small((sub + sd) * t_eff, grp_sz);
          if (sd == 0) rem_tb = tv; else rem_te = tv;
        }
        m1_has_rem = (rem_tb < rem_te) ? 1 : 0;
      } else {
        nt_beg = w_id * q + s_i32_min(w_id, rem);
        nt_end = nt_beg + q + ((w_id < rem) ? 1 : 0);
      }
    }
  }
  if (is_m0 ? (m0_u_beg >= m0_u_end || ae_beg >= ae_end) : (nt_beg >= nt_end && !m1_has_rem)) {
    return;
  }
  g_vmoe_cfg[0] = m0_cl_lim;
  g_vmoe_cfg[1] = m0_u_beg;
  g_vmoe_cfg[2] = m0_u_end;

  // Compact shared VPU constant & Mode 0 cache tag setup in a single 8-step loop.
  {
    const uint64 lid4 = read_lane_id_4b_b();
    const uint64 l_hi = 0x80u | ((lid4 & 8u) << 2u);
    const uint64 l_lo = lid4 & 7u;
    const uchar256 lid8 = (uchar256)read_lane_id_1b_b();
    const uchar256 odd4 =
        v_u8_sel_eq_u8_b(lid8 & (unsigned char)1u, (unsigned char)0u, (unsigned char)0u, (unsigned char)4u);
    g_vmoe_xm[3] = (unsigned char)0x80u | ((lid8 >> (unsigned char)6u) | odd4);
    g_vmoe_xm[4] = vmoe_build_fp8_mag_lut(lid8);
    g_vmoe_xm[5] = v_u8_sel_eq_u8_b(
        lid8 & (unsigned char)8u, (unsigned char)0u, (unsigned char)0u, (unsigned char)0x80u);
    const uchar256 l6 = lid8 & (unsigned char)63u;
    unsigned int xbit = 4u;
    unsigned char pbit = (unsigned char)16u;
    #pragma clang loop unroll(disable)
    for (int st = 0; st < 5; ++st) {
      g_vmoe_ctok[st] = -1;
      g_vmoe_ctok[st + 3] = -1;
      const uchar256 pv = (unsigned char)0x80u | (l6 ^ pbit);
      g_vmoe_pm[st] = pv;
      g_vmoe_pm[5] = pv;
      pbit >>= 1u;
      if (st < 3) {
        g_vmoe_xm[st] = (uchar256)((l_hi | (l_lo ^ xbit)) * 0x01010101u);
        xbit >>= 1u;
      }
    }
  }

  const int tile_stride = ((num_tiles + 3) & ~3) + has_tail64;
  const int x_base = is_m0 ? 0 : VMOE_Y_VLM_VECS;
  const int tmp_off = VMOE_POOL_VLM_VECS - ((num_tiles << 1) + has_tail64);
  const int vcap = (is_m0 || num_tiles <= 16) ? 4 : ((num_tiles <= 24) ? 2 : 1);
  const int m0_dc = (is_m0 && (t_eff <= ((num_tiles <= 20) ? 8 : 4))) ? 1 : 0;
  const float lim_eff = (swiglu_limit > 0.0f) ? swiglu_limit : 1.0e30f;
  const int blk_lim = (nt_beg < nt_end) ? nt_end : (nt_beg + 1);

  #pragma clang loop unroll(disable)
  for (int blk_beg = nt_beg; blk_beg < blk_lim;) {
    const int blk_rem = (!is_m0 && m1_has_rem && blk_beg == nt_beg) ? 1 : 0;
    const int blk_step = is_m0 ? 1
                               : ((t_eff <= (blk_rem ? 24 : 32))
                                      ? 4
                                      : ((t_eff <= (blk_rem ? 32 : 42))
                                             ? 3
                                             : ((t_eff <= (blk_rem ? 42 : 64)) ? 2 : 1)));
    const int blk_end = (nt_beg < nt_end) ? s_i32_min(blk_beg + blk_step, nt_end) : blk_beg;
    const int blk_nt = blk_end - blk_beg;
    const int bi_tot = blk_nt + blk_rem;

    if (!is_m0) {
      const float64 zf = (float64)0.0f;
      int y_off = 0;
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < bi_tot; ++bi) {
        const int is_r = (blk_rem && bi == blk_nt) ? 1 : 0;
        const int n0_y = (is_r ? m1_rem_nt : (blk_beg + bi)) << 6;
        const int tb = is_r ? rem_tb : 0;
        const int te = is_r ? rem_te : t_eff;
        g_vmoe_n0[bi] = n0_y;
        g_vmoe_yb[bi] = y_off - tb;
        #pragma clang loop unroll(disable)
        for (int t = tb; t < te; ++t) {
          g_vmoe_pool[y_off++] = (bfloat128)(
              accum_y ? v_f32_ld_tnsr_b((int5){n0_y, t, 0, 0, 0}, out) : zf);
        }
      }
    }

    #pragma clang loop unroll(disable)
    for (int ae = ae_beg; ae < ae_end; ++ae) {
      const int e = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_e));
      const int cnt_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
      if ((unsigned int)e >= (unsigned int)e_local || cnt_raw <= 0) continue;
      const int cnt = s_i32_min(cnt_raw, max_slots);

      int hslot = -1;
      if (hot_slots > 0) {
        const int hs = s_i32_ld_g(gen_addr((int5){e, 0, 0, 0, 0}, t_hot_map));
        if ((unsigned int)hs < (unsigned int)hot_slots) hslot = hs;
        if (hot_rec_hits && g_vmoe_cfg[0] == 0 && idx_start[0] == 0) {
          int __global__ *p_hc = (int __global__ *)gen_addr((int5){e, 1, 0, 0, 0}, t_hot_map);
          s_i32_st_g(p_hc, s_i32_ld_g(p_hc) + cnt);
        }
      }
      const int is_hot = (hslot >= 0) ? 1 : 0;

      int ae_it_beg = 0;
      int ae_it_end = bi_tot;
      if (is_m0) {
        const int cl = g_vmoe_cfg[0];
        ae_it_beg = g_vmoe_cfg[1];
        ae_it_end = g_vmoe_cfg[2];
        if (cl > 0) {
          const int base_cl = ae * cl;
          ae_it_beg = ((ae == ae_beg) ? (ae_it_beg - base_cl) : 0) << 2;
          ae_it_end = s_i32_min(((ae + 1 == ae_end) ? (ae_it_end - base_cl) : cl) << 2, n_tiles);
        }
      }
      if (ae_it_beg >= ae_it_end) continue;

      #pragma clang loop unroll(disable)
      for (int s = 0; s < cnt;) {
        const int rem_s = cnt - s;
        const int g = (rem_s >= vcap) ? vcap : rem_s;
        int rem_hit_cnt = 0;

        g_vmoe_xoff[0] = x_base; g_vmoe_xoff[1] = x_base;
        g_vmoe_xoff[2] = x_base; g_vmoe_xoff[3] = x_base;
        g_vmoe_hit[0] = 0; g_vmoe_hit[1] = 0; g_vmoe_hit[2] = 0; g_vmoe_hit[3] = 0;

        #pragma clang loop unroll(disable)
        for (int m = 0; m < g; ++m) {
          const int tok_raw = s_i32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_tok));
          const int tok = ((unsigned int)tok_raw < (unsigned int)t_eff) ? tok_raw : -1;
          g_vmoe_tok[m] = tok;
          g_vmoe_rw[m] = want_rw ? s_f32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_w)) : 1.0f;
          if (tok >= 0) {
            const int slot = m0_dc ? tok : m;
            const int xoff = x_base + slot * tile_stride;
            g_vmoe_xoff[m] = xoff;
            if (blk_rem && tok >= rem_tb && tok < rem_te) {
              g_vmoe_hit[rem_hit_cnt] = m;
              ++rem_hit_cnt;
            }
            const int ctag = (tok << 1) | is_hot;
            if (!is_m0 || g_vmoe_ctok[slot] != ctag) {
              const int5 cx_ld = is_m0 ? (int5){0, tok, 0, 0, 0}
                                       : (int5){0, s + m, ae, 0, 0};
              vmoe_cache_tok_vlm_f8(x, cx_ld, xoff, tmp_off, num_tiles, has_tail64, slot, is_hot);
              if (is_m0) g_vmoe_ctok[slot] = ctag;
            }
          }
        }

        // Warm L0D with the first 4 rows of tile-0 cold MXFP4 weights & scales (hot FP8 uses SW_L0CS).
        if (!is_hot) {
          int5 pf_s = (int5){0, is_m0 ? (ae_it_beg << 5) : g_vmoe_n0[ae_it_beg], 0, e, 0};
          #pragma clang loop unroll(disable)
          for (int pr = 0; pr < 4; ++pr) {
            prefetch(gen_addr(pf_s, scale), 0); prefetch(gen_addr(pf_s, w), 0); pf_s[1] += 1;
          }
        }

        #pragma clang loop unroll(disable)
        for (int it = ae_it_beg; it < ae_it_end; ++it) {
          const int is_rem_it = (blk_rem && it == blk_nt) ? 1 : 0;
          if (is_rem_it && rem_hit_cnt == 0) continue;
          const int n0 = is_m0 ? (it << 5) : g_vmoe_n0[it];
          const int g_eff = is_rem_it ? rem_hit_cnt : g;
          const float64 zf = (float64)0.0f;
          g_vmoe_ov[0] = zf; g_vmoe_ov[1] = zf; g_vmoe_ov[2] = zf; g_vmoe_ov[3] = zf;

          const int is_4x1 = (g_eff == 1);
          const int is_1x4 = (g_eff >= 3);
          const int k_step = is_4x1 ? 4 : (is_1x4 ? 1 : 2);
          const int x_off0 = g_vmoe_xoff[is_rem_it ? g_vmoe_hit[0] : 0];
          const int x_off1 = g_vmoe_xoff[is_rem_it ? g_vmoe_hit[1] : 1];
          const int x_off2 = g_vmoe_xoff[is_rem_it ? g_vmoe_hit[2] : 2];
          const int x_off3 = g_vmoe_xoff[is_rem_it ? g_vmoe_hit[3] : 3];
          const int it_nxt = (it + 1 < ae_it_end) ? (it + 1) : it;
          const int n0_nxt = is_m0 ? (it_nxt << 5) : g_vmoe_n0[it_nxt];

          #pragma clang loop unroll(disable)
          for (int k16 = 0; k16 < 64; k16 += 16) {
            const int part16 = is_m0 ? (k16 >> 5) : 0;
            const int nr16 = is_m0 ? (n0 + (k16 & 31)) : (n0 + k16);
            if (is_hot) {
              // Hot FP8_143: skip prep_scales16 completely; load 16 precomputed FP32 c_scale scalars once.
              #pragma clang loop unroll(disable)
              for (int j = 0; j < 16; ++j) {
                g_vmoe_csc[j] = (float64)s_f32_ld_g(gen_addr((int5){nr16 + j, part16, hslot, 0, 0}, t_hot_cs));
              }
            } else {
              const int kn16 = k16 + 16;
              const int5 sc_nxt = (k16 < 48)
                                      ? (int5){0, n0 + (is_m0 ? (kn16 & 31) : kn16), is_m0 ? (kn16 >> 5) : 0, e, 0}
                                      : (int5){0, n0_nxt, 0, e, 0};
              vmoe_fp8_prep_scales16(scale, (int5){0, nr16, part16, e, 0}, sc_nxt);
            }

            #pragma clang loop unroll(disable)
            for (int kd = 0; kd < 16; kd += k_step) {
              const int k = k16 + kd;
              const int5 a0 = (int5){0, nr16 + kd, part16, is_hot ? hslot : e, 0};
              const vmoe_a4 acc =
                  is_hot
                      ? vmoe_fp8_dot_hot_f8(t_hot_w, num_tiles, is_4x1, is_1x4,
                                            x_off0, x_off1, x_off2, x_off3, a0)
                      : (is_4x1
                             ? vmoe_fp8_dot4x1_raw(w, num_tiles, kb, x_off0, a0, kd)
                             : (is_1x4
                                    ? vmoe_fp8_dot1x4_raw(w, num_tiles, kb, x_off0, x_off1, x_off2, x_off3, a0, kd)
                                    : vmoe_fp8_dot2x2_raw(w, num_tiles, kb, x_off0, x_off1, a0, kd)));
              vmoe_f4 raw = vmoe_reduce_a4(acc);
              if (has_tail64 && !is_hot) {
                raw = vmoe_fp8_add_tail64(w, num_tiles, a0, kd, is_4x1, is_1x4,
                                          x_off0, x_off1, x_off2, x_off3, raw);
              }

              // Prefetch tile 0 of the next k_step cold MXFP4 rows into L0D BEFORE vmoe_all_add4!
              if (!is_hot) {
                const int kn = k + k_step;
                const int nxt_nr = (kn < 64) ? (n0 + (is_m0 ? (kn & 31) : kn)) : n0_nxt;
                const int nxt_pt = (kn < 64 && is_m0) ? (kn >> 5) : 0;
                int5 pf = (int5){0, nxt_nr, nxt_pt, e, 0};
                #pragma clang loop unroll(disable)
                for (int r = 0; r < k_step; ++r) {
                  prefetch(gen_addr(pf, w), 0);
                  pf[1] += 1;
                }
              }

              const int64 lid = (int64)read_lane_id_4b_b();
              const vmoe_f4 red = vmoe_all_add4(raw.a, raw.b, raw.c, raw.d);
              const int not_1x4 = 1 - is_1x4;
              const float64 v0 = red.a * g_vmoe_csc[kd];
              const float64 v1 = red.b * g_vmoe_csc[kd + is_4x1];
              const float64 v2 = red.c * g_vmoe_csc[kd + not_1x4 + is_4x1];
              const float64 v3 = red.d * g_vmoe_csc[kd + not_1x4 + (is_4x1 << 1)];
              if (is_1x4) {
                g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid, k, v0, g_vmoe_ov[0]);
                g_vmoe_ov[1] = v_f32_sel_eq_i32_b(lid, k, v1, g_vmoe_ov[1]);
                g_vmoe_ov[2] = v_f32_sel_eq_i32_b(lid, k, v2, g_vmoe_ov[2]);
                g_vmoe_ov[3] = v_f32_sel_eq_i32_b(lid, k, v3, g_vmoe_ov[3]);
              } else if (is_4x1) {
                const float64 p01 = v_f32_sel_eq_i32_b(lid, k, v0, v1);
                const float64 p23 = v_f32_sel_eq_i32_b(lid, k + 2, v2, v3);
                const float64 p03 = v_f32_sel_less_i32_b(lid, k + 2, p01, p23);
                g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid & (~3), k, p03, g_vmoe_ov[0]);
              } else {
                const int64 lid_q2 = lid & (~1);
                const float64 t0 = v_f32_sel_eq_i32_b(lid, k, v0, v2);
                const float64 t1 = v_f32_sel_eq_i32_b(lid, k, v1, v3);
                g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid_q2, k, t0, g_vmoe_ov[0]);
                g_vmoe_ov[1] = v_f32_sel_eq_i32_b(lid_q2, k, t1, g_vmoe_ov[1]);
              }
            }
          }

          // Unified epilogue across both modes (single `st_tnsr_partial`, shared rescale).
          const int y_base = is_m0 ? 0 : g_vmoe_yb[it];
          #pragma clang loop unroll(disable)
          for (int m = 0; m < g_eff; ++m) {
            const int sm = is_rem_it ? g_vmoe_hit[m] : m;
            const int tok = g_vmoe_tok[sm];
            const int slot = (m0_dc && tok >= 0) ? tok : sm;
            const float64 ov = g_vmoe_ov[m] * g_vmoe_cxsc[slot];
            if (is_m0) {
              bfloat128 bf = (bfloat128)0;
              if (tok >= 0) {
                const float64 uv = v_f32_mov_dual_group_all_b(
                    ov, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                bf = vmoe_swiglu_bf16(ov, uv, g_vmoe_rw[sm], lim_eff, flags);
              }
              v_bf16_st_tnsr_partial((int5){n0, s + sm, ae, 0, 0}, out, bf, 31, 0, 0);
            } else if (tok >= 0) {
              const int yi = y_base + tok;
              g_vmoe_pool[yi] = (bfloat128)v_f32_mac_b(ov, g_vmoe_rw[sm], (float64)g_vmoe_pool[yi], 0);
            }
          }
        }
        s += g;
      }
    }

    if (!is_m0) {
      int y_off = 0;
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < bi_tot; ++bi) {
        const int is_r = (blk_rem && bi == blk_nt) ? 1 : 0;
        const int n0_y = g_vmoe_n0[bi];
        const int tb = is_r ? rem_tb : 0;
        const int te = is_r ? rem_te : t_eff;
        #pragma clang loop unroll(disable)
        for (int t = tb; t < te; ++t) {
          v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, (float64)g_vmoe_pool[y_off++]);
        }
      }
    }
    blk_beg = (nt_beg < nt_end) ? blk_end : blk_lim;
  }
}
