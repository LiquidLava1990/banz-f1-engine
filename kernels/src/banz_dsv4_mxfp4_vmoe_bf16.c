// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: 24-TPC Low-Batch Decode SWZ-0x100 MXFP4 Vector-MoE Kernel for DeepSeek V4.1.
//
// Reads existing SWZ-0x100 split-halves packed OCP MXFP4 weights directly from HBM (no M=1 MME
// unpack-to-SRAM waste, no 96-slot idle scan, no CPU routing round-trip), consuming the dense
// active-expert plan produced on-device by banz_dsv4_moe_active_plan_i32.c.
//
// Supported Modes (SRF 0 `mode`):
//   mode == 0 (Fused Gate+Up + SwiGLU, w1 & w3, e.g. K=5120, N=2304):
//     Computes mid[n, s, ae] = BF16(silu(dot(x[tok], w1[e, n])) * dot(x[tok], w3[e, n]))
//     in FP32 -> BF16 using pure-VPU tpc_sigmoid_f32_safe (0 SFU LUTs).
//     Optional flags enable DSV4.1 1214 SwiGLU clamp (swiglu_limit=10.0f), pre-w2 route-weight
//     scaling (VMOE_FLAG_MUL_W_IN_MID), and exact block-32 E4M3FN fake quant (VMOE_FLAG_Q32_ACT).
//     Supports both legacy (N/32, max_ae) tiling and cost-weighted flattened 1D (ae, N/128)
//     256B cache-line-disjoint partitioning across all w_cnt TPCs via VMOE_FLAG_BALANCED_N | (w_cnt << 8).
//
//   mode == 1 (Down projection + weighted FP32 accumulation, w2, e.g. K=2304, N=5120):
//     Computes y_out[n, tok] = [y_out +] sum_{ae=0..n_act-1} w * dot(mid[:, s, ae], w2[e, n])
//     in FP32 -> y_out[N, T] (matching banz_dsv4_moe_combine_f32 FP32 partial output buffer).
//     Supports strictly 64-float (256B cache-line) balanced 24-TPC partitioning via
//     VMOE_FLAG_BALANCED_N + worker count in flags[15:8], plus optional token-sliced remainder
//     N-tile partitioning via VMOE_FLAG_M1_SPLIT_REM (at N=5120, 80 tiles = 24x3 full tiles +
//     8 remainder tiles each split across 3 TPCs along the token dimension -> 100% 256B
//     cache-line-disjoint stores, deterministic ascending-expert FP32 order, cuts tail imbalance
//     from 33% to ~1%).
//
// Hardware Optimizations (Intel Gaudi 2 TPC):
//   - Zero-MOV dead-register shuffle chaining across dot4x1, dot4x2, dot2x4, and vmoe_all_add4
//     (zero %Vdst == %Vidx hazards, zero extra VPU MOV copies, zero compiler VLM spills).
//   - Branchless HW-clipped 128B 4->8 unpack loads (`SW_UNPACK | SW_UNPCK_4_TO_8`, NO `SW_L0CS`,
//     host `l0cd=0`) with branchless 2-tile-ahead L0D prefetch (`prefetch(gen_addr(...), 0)`).
//   - Shared 64 KiB VLM pool (`g_vmoe_pool[256]`): caches up to 4 full tokens at K=5120 in Mode 0
//     (64 KiB) and 4x32 FP32 accumulators (32 KiB) + 4 full tokens at K=2304 (32 KiB) in Mode 1.
//     Total static VLM = 68.25 KiB (< 80 KiB Big VLM with small_vlm=0, 0 compiler spills).
//   - Branch-free VLM-resident dot4x1, dot4x2, and dot2x4 engines + parallel tree scatter.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_dsv4_mxfp4_vmoe_bf16.c -o banz_dsv4_mxfp4_vmoe_bf16.o
#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv4_lanes.h"
#define VMOE_MAX_T              128
#define VMOE_M1_MAX_NT_BLK      4
#define VMOE_Y_VLM_VECS         128                                // 128 x 256B = 32 KiB
#define VMOE_POOL_VLM_VECS      256                                // 256 x 256B = 64 KiB shared pool
#define VMOE_M1_ACT_VLM_VECS    (VMOE_POOL_VLM_VECS - VMOE_Y_VLM_VECS)  // 128 vecs = 32 KiB
#define VMOE_FLAG_LINEAR_W      (1 << 0)
#define VMOE_FLAG_ACCUM_Y       (1 << 1)
#define VMOE_FLAG_Q32_ACT       (1 << 2)
#define VMOE_FLAG_MUL_W_IN_MID  (1 << 3)
#define VMOE_FLAG_BALANCED_N    (1 << 4)
#define VMOE_FLAG_M1_SPLIT_REM  (1 << 5)
#define VMOE_WORKER_CNT_SHIFT   8
// Keep L0 caching enabled on 128B 4->8 hardware unpack loads (NO SW_L0CS, host l0cd=0) so
// adjacent 128B K-tiles coalesce into single 256B HBM cache lines instead of 2x HBM amplification.
#define VMOE_LD_W   (SW_UNPACK | SW_UNPCK_4_TO_8)
#define VMOE_LD_SC  (SW_UNPACK | SW_UNPCK_8_TO_16)
#define VMOE_BCAST_DG0_BF16(V) \
  v_bf16_mov_dual_group_all_b((V), 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)
#define VMOE_ROT_DG_BF16(V) \
  v_bf16_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)
// 64 KiB shared static VLM pool:
//   Mode 0: g_vmoe_pool[0..255] holds BF16 activation cache (up to 4 tokens @ K<=8192).
//   Mode 1: g_vmoe_pool[0..127] holds FP32 y accumulators (4 tiles x 32 toks),
//           g_vmoe_pool[128..255] holds BF16 mid activation cache (up to 4 tokens @ K<=4096).
static __local__ bfloat128 g_vmoe_pool[VMOE_POOL_VLM_VECS];
// 4.25 KiB VLM scratch: sc[4] + r1[4] + xm[5] (xm4,xm2,xm1,ix0,lut) + ov[4].
static __local__ bfloat128 g_vmoe_sc[4];
static __local__ float64   g_vmoe_r1[4];
static __local__ uchar256  g_vmoe_xm[5];
static __local__ float64   g_vmoe_ov[4];
// 576 B static SLM for per-group routing metadata and Mode 0 cost-weighted partition cache.
static __local__ int       g_vmoe_valid[4];
static __local__ int       g_vmoe_tok[4];
static __local__ float     g_vmoe_rw[4];
static __local__ int       g_vmoe_hit[4];
static __local__ int       g_vmoe_cost[128];
typedef struct {
  float64 a, b, c, d;} vmoe_f4;
// Relative per-tile compute weight of an expert with `cnt` routed tokens (strictly >= 4).
static inline int vmoe_ae_cost(const int cnt) {
  if (cnt <= 1) return 4;
  if (cnt == 2) return 5;
  if (cnt == 3) return 7;
  if (cnt == 4) return 8;
  const int full4 = cnt >> 2;
  const int rem = cnt & 3;
  const int rem_c = (rem == 0) ? 0 : ((rem == 1) ? 4 : ((rem == 2) ? 5 : 7));
  return full4 * 8 + rem_c;
}
// Integer floor division `num / den` for non-negative `num`, positive `den` (no HW div on TPC).
static inline int vmoe_udiv_small(int num, const int den) {
  int q = 0;
  
#pragma clang loop unroll(disable)
  while (num >= den) {
    num -= den;
    ++q;
  }
  return q;
}
// 16-entry BF16 E2M1 LUT replicated across all 8 groups of bfloat128 (0 SFU LUTs).
static inline bfloat128 vmoe_build_e2m1_lut(void) {
  const ushort128 g = (ushort128)read_lane_id_2b_b() & (unsigned short)15u;
  const ushort128 sign_bf = (g & (unsigned short)8u) << (unsigned short)12u;
  const ushort128 mag = g & (unsigned short)7u;
  const ushort128 bf_norm = (mag << (unsigned short)6u) + (unsigned short)0x3F00u;
  const ushort128 bf_nz =
      v_u16_sel_eq_u16_b(mag, (unsigned short)1u, (unsigned short)0x3F00u, bf_norm);
  const ushort128 bf_abs =
      v_u16_sel_eq_u16_b(mag, (unsigned short)0u, (unsigned short)0x0000u, bf_nz);
  return (bfloat128)(bf_abs | sign_bf);
}
// Pure-VPU UE8M0 decode to BF16 power of 2 (exact for all normal e in [1..254]; e=0 -> 0; e=255 -> NaN).
static inline bfloat128 vmoe_decode_ue8m0(const ushort128 e) {
  ushort128 bits = e << (unsigned short)7u;
  bits = v_u16_sel_eq_u16_b(e, (unsigned short)255u, (unsigned short)0x7FC0u, bits);
  return (bfloat128)bits;
}
static inline bfloat128 vmoe_load_scales_128(tensor scale, const int5 cs) {
  const ushort128 e_lo =
      ((ushort128)v_u8_ld_tnsr_b(cs, scale, VMOE_LD_SC)) & (unsigned short)0x00FFu;
  return vmoe_decode_ue8m0(e_lo);
}
// 1-way 64-lane FP32 butterfly sum reduction reusing VLM xor masks with zero-MOV shuffles.
static inline float64 vmoe_all_add1(float64 a) {
  const uchar256 xm4 = g_vmoe_xm[0];
  const uchar256 xm2 = g_vmoe_xm[1];
  const uchar256 xm1 = g_vmoe_xm[2];
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = a + t;
  t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = a + t;
  t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = a + t;
  t = v_f32_shuffle_b(a, xm4, 0, t);
  a = a + t;
  t = v_f32_shuffle_b(a, xm2, 0, t);
  a = a + t;
  t = v_f32_shuffle_b(a, xm1, 0, t);
  return a + t;
}
// Interleaved 4-way 64-lane FP32 butterfly sum reduction (hides 4-cycle VPU latency, zero-MOV shuffles).
static inline vmoe_f4 vmoe_all_add4(float64 a,
                                    float64 b,
                                    float64 c,
                                    float64 d,
                                    const uchar256 xm4,
                                    const uchar256 xm2,
                                    const uchar256 xm1) {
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
  // Dead ta..td reused as shuffle income (guaranteed != xm4/xm2/xm1, zero MOV 0 emitted).
  ta = v_f32_shuffle_b(a, xm4, 0, ta);
  tb = v_f32_shuffle_b(b, xm4, 0, tb);
  tc = v_f32_shuffle_b(c, xm4, 0, tc);
  td = v_f32_shuffle_b(d, xm4, 0, td);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;
  ta = v_f32_shuffle_b(a, xm2, 0, ta);
  tb = v_f32_shuffle_b(b, xm2, 0, tb);
  tc = v_f32_shuffle_b(c, xm2, 0, tc);
  td = v_f32_shuffle_b(d, xm2, 0, td);
  a = a + ta; b = b + tb; c = c + tc; d = d + td;
  ta = v_f32_shuffle_b(a, xm1, 0, ta);
  tb = v_f32_shuffle_b(b, xm1, 0, tb);
  tc = v_f32_shuffle_b(c, xm1, 0, tc);
  td = v_f32_shuffle_b(d, xm1, 0, td);
  const vmoe_f4 r = {a + ta, b + tb, c + tc, d + td};
  return r;
}
// Compute how many full BF16 token vectors (each n_vecs = K/128 bfloat128s) fit in `pool_vecs`.
static inline int vmoe_vlm_tok_cap(const int n_vecs, const int pool_vecs) {
  if ((n_vecs << 2) <= pool_vecs) return 4;
  if ((n_vecs * 3) <= pool_vecs) return 3;
  if ((n_vecs << 1) <= pool_vecs) return 2;
  if (n_vecs <= pool_vecs) return 1;
  return 0;
}
// Load one full BF16 activation row (K = n_vecs * 128 elements) into VLM cache g_vmoe_pool[dst_off..].
static inline void vmoe_cache_tok_vlm(tensor x, const int5 cx_base, const int dst_off, const int n_vecs) {
  int5 cx = cx_base;
  
#pragma clang loop unroll(disable)
  for (int v = 0; v < n_vecs; ++v) {
    g_vmoe_pool[dst_off + v] = v_bf16_ld_tnsr_b(cx, x);
    cx[0] += 128;
  }
}
// Zero-MOV 4-row x 1-token dequant + MAC body:
//   - Every shuffle reuses a dead non-index register as `income` (0 MOVs, 0 %Vdst == %Vidx).
//   - Peak live VRFs <= 33 (0 compiler VLM spills).
//   - >= 4 VPU instructions between every producer and consumer (0 pipeline stall NOPs).
#define VMOE_DOT4X1_BODY(VI_EXPR, STEP_IMM)                                                    \
  do {                                                                                         \
    const int _vi = (VI_EXPR);                                                                 \
    const ushort256 _t0 = convert_uchar256_to_ushort256(o0, 0);                                \
    const ushort256 _t1 = convert_uchar256_to_ushort256(o1, 0);                                \
    const ushort256 _t2 = convert_uchar256_to_ushort256(o2, 0);                                \
    const ushort256 _t3 = convert_uchar256_to_ushort256(o3, 0);                                \
    const bfloat128 _xa = g_vmoe_pool[_vi];                                                    \
    const bfloat128 _xb = g_vmoe_pool[_vi + 1];                                                \
    const bfloat128 _s0a = v_bf16_shuffle_b(sd0, ma, 0, (bfloat128)o0);                        \
    const bfloat128 _s1a = v_bf16_shuffle_b(sd1, ma, 0, (bfloat128)o1);                        \
    const bfloat128 _w0a = v_bf16_shuffle_b(lut, (uchar256)_t0.v1, 0, (bfloat128)o2);          \
    const bfloat128 _w1a = v_bf16_shuffle_b(lut, (uchar256)_t1.v1, 0, (bfloat128)o3);          \
    const bfloat128 _w0b = v_bf16_shuffle_b(lut, (uchar256)_t0.v2, 0, (bfloat128)_t0.v1);      \
    const bfloat128 _w1b = v_bf16_shuffle_b(lut, (uchar256)_t1.v2, 0, (bfloat128)_t1.v1);      \
    const bfloat128 _d0a = v_bf16_mul_b(_w0a, _s0a);                                           \
    const bfloat128 _d1a = v_bf16_mul_b(_w1a, _s1a);                                           \
    const bfloat128 _s0b = v_bf16_shuffle_b(sd0, mb, 0, (bfloat128)_t0.v2);                    \
    const bfloat128 _s1b = v_bf16_shuffle_b(sd1, mb, 0, (bfloat128)_t1.v2);                    \
    const bfloat128 _s2a = v_bf16_shuffle_b(sd2, ma, 0, _w0a);                                 \
    const bfloat128 _s3a = v_bf16_shuffle_b(sd3, ma, 0, _w1a);                                 \
    const bfloat128 _w2a = v_bf16_shuffle_b(lut, (uchar256)_t2.v1, 0, _s0a);                   \
    const bfloat128 _w3a = v_bf16_shuffle_b(lut, (uchar256)_t3.v1, 0, _s1a);                   \
    acc0 = v_bf16_mac_acc32_b(_xa, _d0a, acc0);                                                \
    const bfloat128 _d0b = v_bf16_mul_b(_w0b, _s0b);                                           \
    acc1 = v_bf16_mac_acc32_b(_xa, _d1a, acc1);                                                \
    const bfloat128 _d1b = v_bf16_mul_b(_w1b, _s1b);                                           \
    const bfloat128 _w2b = v_bf16_shuffle_b(lut, (uchar256)_t2.v2, 0, (bfloat128)_t2.v1);      \
    const bfloat128 _w3b = v_bf16_shuffle_b(lut, (uchar256)_t3.v2, 0, (bfloat128)_t3.v1);      \
    const bfloat128 _d2a = v_bf16_mul_b(_w2a, _s2a);                                           \
    const bfloat128 _d3a = v_bf16_mul_b(_w3a, _s3a);                                           \
    const bfloat128 _s2b = v_bf16_shuffle_b(sd2, mb, 0, (bfloat128)_t2.v2);                    \
    const bfloat128 _s3b = v_bf16_shuffle_b(sd3, mb, 0, (bfloat128)_t3.v2);                    \
    acc0 = v_bf16_mac_acc32_b(_xb, _d0b, acc0);                                                \
    acc1 = v_bf16_mac_acc32_b(_xb, _d1b, acc1);                                                \
    acc2 = v_bf16_mac_acc32_b(_xa, _d2a, acc2);                                                \
    const bfloat128 _d2b = v_bf16_mul_b(_w2b, _s2b);                                           \
    acc3 = v_bf16_mac_acc32_b(_xa, _d3a, acc3);                                                \
    const bfloat128 _d3b = v_bf16_mul_b(_w3b, _s3b);                                           \
    ma = v_u8_add_b(ma, (unsigned char)(STEP_IMM));                                            \
    mb = v_u8_add_b(mb, (unsigned char)(STEP_IMM));                                            \
    acc2 = v_bf16_mac_acc32_b(_xb, _d2b, acc2);                                                \
    acc3 = v_bf16_mac_acc32_b(_xb, _d3b, acc3);                                                \
  } while (0)
// 4 weight rows x 1 VLM-cached activation stream (SWZ-0x100 fast path; L0-coalesced 128B 4->8 loads,
// 2-tile pair unroll, 6-tile-ahead L0D prefetch, zero-MOV shuffles, zero VLM spills).
static inline vmoe_f4 vmoe_dot4x1_raw(tensor w,
                                      tensor scale,
                                      const int num_tiles,
                                      const int kb,
                                      const int x_off0,
                                      const int5 at0,
                                      const int5 at1,
                                      const int5 at2,
                                      const int5 at3) {
  int5 cw0 = at0, cw1 = at1, cw2 = at2, cw3 = at3;
  int5 cs0 = at0, cs1 = at1, cs2 = at2, cs3 = at3;
  const bfloat128 lut = (bfloat128)g_vmoe_xm[4];
  const float128 z128 = {(float64)0.0f, (float64)0.0f};
  float128 acc0 = z128, acc1 = z128, acc2 = z128, acc3 = z128;
  // Prolog: issue tile 0 loads and branchless L0D prefetches for tiles 2 & 4.
  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
  uchar256 u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_LD_W); cw2[0] += 128;
  uchar256 u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_LD_W); cw3[0] += 128;
  {
    const int p2 = (num_tiles > 2) ? 256 : 0;
    const int p4 = (num_tiles > 4) ? 512 : p2;
    int5 pf0 = at0, pf1 = at1, pf2 = at2, pf3 = at3;
    pf0[0] = p2; pf1[0] = p2; pf2[0] = p2; pf3[0] = p2;
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
    prefetch(gen_addr(pf2, w), 0);
    prefetch(gen_addr(pf3, w), 0);
    pf0[0] = p4; pf1[0] = p4; pf2[0] = p4; pf3[0] = p4;
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
    prefetch(gen_addr(pf2, w), 0);
    prefetch(gen_addr(pf3, w), 0);
  }
  bfloat128 sd0 = (bfloat128)0, sd1 = (bfloat128)0, sd2 = (bfloat128)0, sd3 = (bfloat128)0;
  uchar256 ma = g_vmoe_xm[3];
  uchar256 mb = ma;
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  
#pragma clang loop unroll(disable)
  for (int t4 = 0; t4 < num_tiles; t4 += 4) {
    if ((t4 & 15) == 0) {
      g_vmoe_sc[0] = vmoe_load_scales_128(scale, cs0); cs0[0] += 128;
      g_vmoe_sc[1] = vmoe_load_scales_128(scale, cs1); cs1[0] += 128;
      g_vmoe_sc[2] = vmoe_load_scales_128(scale, cs2); cs2[0] += 128;
      g_vmoe_sc[3] = vmoe_load_scales_128(scale, cs3); cs3[0] += 128;
    }
    const bfloat128 c0 = g_vmoe_sc[0];
    const bfloat128 c1 = g_vmoe_sc[1];
    const bfloat128 c2 = g_vmoe_sc[2];
    const bfloat128 c3 = g_vmoe_sc[3];
    sd0 = VMOE_BCAST_DG0_BF16(c0); g_vmoe_sc[0] = VMOE_ROT_DG_BF16(c0);
    sd1 = VMOE_BCAST_DG0_BF16(c1); g_vmoe_sc[1] = VMOE_ROT_DG_BF16(c1);
    sd2 = VMOE_BCAST_DG0_BF16(c2); g_vmoe_sc[2] = VMOE_ROT_DG_BF16(c2);
    sd3 = VMOE_BCAST_DG0_BF16(c3); g_vmoe_sc[3] = VMOE_ROT_DG_BF16(c3);
    ma = g_vmoe_xm[3];
    mb = v_u8_add_b(ma, (unsigned char)4u);
    const int pairs = (t4 + 2 < num_tiles) ? 2 : 1;
    
#pragma clang loop unroll(disable)
    for (int p = 0; p < pairs; ++p) {
      const int tile = t4 + (p << 1);
      // Even tile: load odd half + branchless 6-tile-ahead (3 cache lines = 768 B) L0D prefetch.
      uchar256 o0 = u0 | m80;
      uchar256 o1 = u1 | m80;
      uchar256 o2 = u2 | m80;
      uchar256 o3 = u3 | m80;
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_LD_W); cw2[0] += 128;
      u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_LD_W); cw3[0] += 128;
      const int pf_cand = cw0[0] + 512;
      const int pf_x = (pf_cand < kb) ? pf_cand : 0;
      int5 pf0 = cw0, pf1 = cw1, pf2 = cw2, pf3 = cw3;
      pf0[0] = pf_x; pf1[0] = pf_x; pf2[0] = pf_x; pf3[0] = pf_x;
      prefetch(gen_addr(pf0, w), 0);
      prefetch(gen_addr(pf1, w), 0);
      prefetch(gen_addr(pf2, w), 0);
      prefetch(gen_addr(pf3, w), 0);
      VMOE_DOT4X1_BODY(x_off0 + (tile << 1), 8u);
      if (tile + 1 >= num_tiles) break;
      // Odd tile: load prefetched tile + 2 (break barrier keeps 0 VLM spills!).
      o0 = u0 | m80;
      o1 = u1 | m80;
      o2 = u2 | m80;
      o3 = u3 | m80;
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      u2 = v_u8_ld_tnsr_b(cw2, w, VMOE_LD_W); cw2[0] += 128;
      u3 = v_u8_ld_tnsr_b(cw3, w, VMOE_LD_W); cw3[0] += 128;
      VMOE_DOT4X1_BODY(x_off0 + ((tile + 1) << 1), 24u);
    }
  }
  const vmoe_f4 r = {acc0.v1 + acc0.v2, acc1.v1 + acc1.v2, acc2.v1 + acc2.v2, acc3.v1 + acc3.v2};
  return r;
}
#undef VMOE_DOT4X1_BODY
// Zero-MOV, zero-spill 2-row x 2-token dequant + MAC body (peak <= 25 VRFs, 0 VLM spills, 0 MOVs!).
#define VMOE_DOT2X2_BODY(VI_EXPR, STEP_IMM)                                                    \
  do {                                                                                         \
    const int _vi = (VI_EXPR);                                                                 \
    const ushort256 _t0 = convert_uchar256_to_ushort256(o0, 0);                                \
    const ushort256 _t1 = convert_uchar256_to_ushort256(o1, 0);                                \
    const bfloat128 _s0a = v_bf16_shuffle_b(sd0, ma, 0, (bfloat128)o0);                        \
    const bfloat128 _s1a = v_bf16_shuffle_b(sd1, ma, 0, (bfloat128)o1);                        \
    const bfloat128 _w0a = v_bf16_shuffle_b(lut, (uchar256)_t0.v1, 0, (bfloat128)o0);          \
    const bfloat128 _w1a = v_bf16_shuffle_b(lut, (uchar256)_t1.v1, 0, (bfloat128)o1);          \
    const bfloat128 _w0b = v_bf16_shuffle_b(lut, (uchar256)_t0.v2, 0, (bfloat128)_t0.v1);      \
    const bfloat128 _w1b = v_bf16_shuffle_b(lut, (uchar256)_t1.v2, 0, (bfloat128)_t1.v1);      \
    const bfloat128 _d0a = v_bf16_mul_b(_w0a, _s0a);                                           \
    const bfloat128 _d1a = v_bf16_mul_b(_w1a, _s1a);                                           \
    const bfloat128 _s0b = v_bf16_shuffle_b(sd0, mb, 0, (bfloat128)_t0.v2);                    \
    const bfloat128 _s1b = v_bf16_shuffle_b(sd1, mb, 0, (bfloat128)_t1.v2);                    \
    const bfloat128 _x0a = g_vmoe_pool[x_off0 + _vi];                                          \
    const bfloat128 _x1a = g_vmoe_pool[x_off1 + _vi];                                          \
    const bfloat128 _d0b = v_bf16_mul_b(_w0b, _s0b);                                           \
    const bfloat128 _d1b = v_bf16_mul_b(_w1b, _s1b);                                           \
    a00 = v_bf16_mac_acc32_b(_x0a, _d0a, a00);                                                 \
    a01 = v_bf16_mac_acc32_b(_x1a, _d0a, a01);                                                 \
    const bfloat128 _x0b = g_vmoe_pool[x_off0 + _vi + 1];                                      \
    const bfloat128 _x1b = g_vmoe_pool[x_off1 + _vi + 1];                                      \
    a10 = v_bf16_mac_acc32_b(_x0a, _d1a, a10);                                                 \
    a11 = v_bf16_mac_acc32_b(_x1a, _d1a, a11);                                                 \
    ma = v_u8_add_b(ma, (unsigned char)(STEP_IMM));                                            \
    mb = v_u8_add_b(mb, (unsigned char)(STEP_IMM));                                            \
    a00 = v_bf16_mac_acc32_b(_x0b, _d0b, a00);                                                 \
    a01 = v_bf16_mac_acc32_b(_x1b, _d0b, a01);                                                 \
    a10 = v_bf16_mac_acc32_b(_x0b, _d1b, a10);                                                 \
    a11 = v_bf16_mac_acc32_b(_x1b, _d1b, a11);                                                 \
  } while (0)
// Zero-MOV, zero-spill 2 weight rows x 2 VLM-cached activation streams (SWZ-0x100 fast path).
// Single-tile HW loop with outer-loop 4/6-tile-ahead L0D prefetch -> ~26 bnd/tile, 0 spills, 0 MOVs, compact .text!
static inline vmoe_f4 vmoe_dot2x2_raw(tensor w,
                                      tensor scale,
                                      const int num_tiles,
                                      const int x_off0,
                                      const int x_off1,
                                      const int5 at0,
                                      const int5 at1) {
  int5 cw0 = at0, cw1 = at1, cs0 = at0, cs1 = at1;
  const bfloat128 lut = (bfloat128)g_vmoe_xm[4];
  const float128 z128 = {(float64)0.0f, (float64)0.0f};
  float128 a00 = z128, a01 = z128, a10 = z128, a11 = z128;
  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
  {
    const int p2 = (num_tiles > 2) ? 256 : 0;
    int5 pf0 = at0, pf1 = at1;
    pf0[0] = p2; pf1[0] = p2;
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
  }
  bfloat128 sd0 = (bfloat128)0, sd1 = (bfloat128)0;
  uchar256 ma = g_vmoe_xm[3];
  uchar256 mb = ma;
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  
#pragma clang loop unroll(disable)
  for (int t4 = 0; t4 < num_tiles; t4 += 4) {
    if ((t4 & 15) == 0) {
      g_vmoe_sc[0] = vmoe_load_scales_128(scale, cs0); cs0[0] += 128;
      g_vmoe_sc[1] = vmoe_load_scales_128(scale, cs1); cs1[0] += 128;
    }
    const int p4 = (t4 + 4 < num_tiles) ? ((t4 + 4) << 7) : 0;
    const int p6 = (t4 + 6 < num_tiles) ? ((t4 + 6) << 7) : p4;
    int5 pf0 = at0, pf1 = at1, pf2 = at0, pf3 = at1;
    pf0[0] = p4; pf1[0] = p4; pf2[0] = p6; pf3[0] = p6;
    const bfloat128 c0 = g_vmoe_sc[0];
    const bfloat128 c1 = g_vmoe_sc[1];
    sd0 = VMOE_BCAST_DG0_BF16(c0); g_vmoe_sc[0] = VMOE_ROT_DG_BF16(c0);
    sd1 = VMOE_BCAST_DG0_BF16(c1); g_vmoe_sc[1] = VMOE_ROT_DG_BF16(c1);
    ma = g_vmoe_xm[3];
    mb = v_u8_add_b(ma, (unsigned char)4u);
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
    prefetch(gen_addr(pf2, w), 0);
    prefetch(gen_addr(pf3, w), 0);
    const int sub_n = s_i32_min(4, num_tiles - t4);
    
#pragma clang loop unroll(disable)
    for (int t = 0; t < sub_n; ++t) {
      const uchar256 o0 = u0 | m80;
      const uchar256 o1 = u1 | m80;
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      const unsigned char step = (t == 1) ? (unsigned char)24u : (unsigned char)8u;
      VMOE_DOT2X2_BODY((t4 + t) << 1, step);
    }
  }
  const vmoe_f4 r = {a00.v1 + a00.v2, a01.v1 + a01.v2, a10.v1 + a10.v2, a11.v1 + a11.v2};
  return r;
}
#undef VMOE_DOT2X2_BODY
// Branch-free, zero-MOV, zero-spill 2 weight rows x 4 VLM-cached activation streams (g == 3 or 4).
// Single-tile HW loop (40 bnd/tile, 0 spills) with outer-loop 4/6-tile-ahead L0D prefetch!
static inline vmoe_f4 vmoe_dot2x4_vlm_raw(tensor w,
                                          tensor scale,
                                          const int num_tiles,
                                          const int x_off0,
                                          const int x_off1,
                                          const int x_off2,
                                          const int x_off3,
                                          const int5 at0,
                                          const int5 at1) {
  int5 cw0 = at0, cw1 = at1, cs0 = at0, cs1 = at1;
  const bfloat128 lut = (bfloat128)g_vmoe_xm[4];
  const float128 z128 = {(float64)0.0f, (float64)0.0f};
  float128 a00 = z128, a01 = z128, a02 = z128, a03 = z128;
  float128 a10 = z128, a11 = z128, a12 = z128, a13 = z128;
  uchar256 u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
  uchar256 u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
  {
    const int p2 = (num_tiles > 2) ? 256 : 0;
    int5 pf0 = at0, pf1 = at1;
    pf0[0] = p2; pf1[0] = p2;
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
  }
  bfloat128 sd0 = (bfloat128)0, sd1 = (bfloat128)0;
  uchar256 ma = g_vmoe_xm[3];
  uchar256 mb = ma;
  const uchar256 m80 = (uchar256)(unsigned char)0x80u;
  
#pragma clang loop unroll(disable)
  for (int t4 = 0; t4 < num_tiles; t4 += 4) {
    if ((t4 & 15) == 0) {
      g_vmoe_sc[0] = vmoe_load_scales_128(scale, cs0); cs0[0] += 128;
      g_vmoe_sc[1] = vmoe_load_scales_128(scale, cs1); cs1[0] += 128;
    }
    const int p4 = (t4 + 4 < num_tiles) ? ((t4 + 4) << 7) : 0;
    const int p6 = (t4 + 6 < num_tiles) ? ((t4 + 6) << 7) : p4;
    int5 pf0 = at0, pf1 = at1, pf2 = at0, pf3 = at1;
    pf0[0] = p4; pf1[0] = p4; pf2[0] = p6; pf3[0] = p6;
    const bfloat128 c0 = g_vmoe_sc[0];
    const bfloat128 c1 = g_vmoe_sc[1];
    sd0 = VMOE_BCAST_DG0_BF16(c0); g_vmoe_sc[0] = VMOE_ROT_DG_BF16(c0);
    sd1 = VMOE_BCAST_DG0_BF16(c1); g_vmoe_sc[1] = VMOE_ROT_DG_BF16(c1);
    ma = g_vmoe_xm[3];
    mb = v_u8_add_b(ma, (unsigned char)4u);
    prefetch(gen_addr(pf0, w), 0);
    prefetch(gen_addr(pf1, w), 0);
    prefetch(gen_addr(pf2, w), 0);
    prefetch(gen_addr(pf3, w), 0);
    const int sub_n = s_i32_min(4, num_tiles - t4);
    
#pragma clang loop unroll(disable)
    for (int t = 0; t < sub_n; ++t) {
      const uchar256 o0 = u0 | m80;
      const uchar256 o1 = u1 | m80;
      u0 = v_u8_ld_tnsr_b(cw0, w, VMOE_LD_W); cw0[0] += 128;
      u1 = v_u8_ld_tnsr_b(cw1, w, VMOE_LD_W); cw1[0] += 128;
      const ushort256 t0 = convert_uchar256_to_ushort256(o0, 0);
      const ushort256 t1 = convert_uchar256_to_ushort256(o1, 0);
      const bfloat128 s0a = v_bf16_shuffle_b(sd0, ma, 0, (bfloat128)o0);
      const bfloat128 w0a = v_bf16_shuffle_b(lut, (uchar256)t0.v1, 0, (bfloat128)o1);
      const bfloat128 w0b = v_bf16_shuffle_b(lut, (uchar256)t0.v2, 0, (bfloat128)t0.v1);
      const bfloat128 s0b = v_bf16_shuffle_b(sd0, mb, 0, (bfloat128)t0.v2);
      const bfloat128 d0a = v_bf16_mul_b(w0a, s0a);
      const bfloat128 s1a = v_bf16_shuffle_b(sd1, ma, 0, w0a);
      const bfloat128 w1a = v_bf16_shuffle_b(lut, (uchar256)t1.v1, 0, s0a);
      const bfloat128 d0b = v_bf16_mul_b(w0b, s0b);
      const bfloat128 w1b = v_bf16_shuffle_b(lut, (uchar256)t1.v2, 0, (bfloat128)t1.v1);
      const bfloat128 s1b = v_bf16_shuffle_b(sd1, mb, 0, (bfloat128)t1.v2);
      const bfloat128 d1a = v_bf16_mul_b(w1a, s1a);
      const unsigned char step = (t == 1) ? (unsigned char)24u : (unsigned char)8u;
      ma = v_u8_add_b(ma, step);
      mb = v_u8_add_b(mb, step);
      const bfloat128 d1b = v_bf16_mul_b(w1b, s1b);
      const int vi = (t4 + t) << 1;
      const bfloat128 x0a = g_vmoe_pool[x_off0 + vi];
      const bfloat128 x1a = g_vmoe_pool[x_off1 + vi];
      const bfloat128 x2a = g_vmoe_pool[x_off2 + vi];
      const bfloat128 x3a = g_vmoe_pool[x_off3 + vi];
      a00 = v_bf16_mac_acc32_b(x0a, d0a, a00); a10 = v_bf16_mac_acc32_b(x0a, d1a, a10);
      a01 = v_bf16_mac_acc32_b(x1a, d0a, a01); a11 = v_bf16_mac_acc32_b(x1a, d1a, a11);
      a02 = v_bf16_mac_acc32_b(x2a, d0a, a02); a12 = v_bf16_mac_acc32_b(x2a, d1a, a12);
      a03 = v_bf16_mac_acc32_b(x3a, d0a, a03); a13 = v_bf16_mac_acc32_b(x3a, d1a, a13);
      const bfloat128 x0b = g_vmoe_pool[x_off0 + vi + 1];
      const bfloat128 x1b = g_vmoe_pool[x_off1 + vi + 1];
      const bfloat128 x2b = g_vmoe_pool[x_off2 + vi + 1];
      const bfloat128 x3b = g_vmoe_pool[x_off3 + vi + 1];
      a00 = v_bf16_mac_acc32_b(x0b, d0b, a00); a10 = v_bf16_mac_acc32_b(x0b, d1b, a10);
      a01 = v_bf16_mac_acc32_b(x1b, d0b, a01); a11 = v_bf16_mac_acc32_b(x1b, d1b, a11);
      a02 = v_bf16_mac_acc32_b(x2b, d0b, a02); a12 = v_bf16_mac_acc32_b(x2b, d1b, a12);
      a03 = v_bf16_mac_acc32_b(x3b, d0b, a03); a13 = v_bf16_mac_acc32_b(x3b, d1b, a13);
    }
  }
  g_vmoe_r1[0] = a10.v1 + a10.v2;
  g_vmoe_r1[1] = a11.v1 + a11.v2;
  g_vmoe_r1[2] = a12.v1 + a12.v2;
  g_vmoe_r1[3] = a13.v1 + a13.v2;
  const vmoe_f4 r0 = {a00.v1 + a00.v2, a01.v1 + a01.v2, a02.v1 + a02.v2, a03.v1 + a03.v2};
  return r0;
}
// Compact linear-MXFP4 / oversized-K fallback shared by both modes.
static inline float64 vmoe_dot1x1_stream(tensor x,
                                         tensor w,
                                         tensor scale,
                                         const int num_tiles,
                                         const int is_lin,
                                         const int5 at0,
                                         const int5 cx_base) {
  int5 cw = at0, cs = at0, cx = cx_base;
  const bfloat128 lut = (bfloat128)g_vmoe_xm[4];
  const uchar256 ix0 = g_vmoe_xm[3];
  const uchar256 ix1 = v_u8_add_b(ix0, (unsigned char)4u);
  float128 acc = {(float64)0.0f, (float64)0.0f};
  
#pragma clang loop unroll(disable)
  for (int tile = 0; tile < num_tiles; ++tile) {
    const bfloat128 sd = VMOE_BCAST_DG0_BF16(vmoe_load_scales_128(scale, cs));
    cs[0] += 8;
    const uchar256 u = v_u8_ld_tnsr_b(cw, w, VMOE_LD_W);
    cw[0] += 128;
    const uchar256 o = u | (uchar256)(unsigned char)0x80u;
    const ushort256 t = is_lin ? convert_uchar256_to_ushort256(o, SW_LINEAR)
                               : convert_uchar256_to_ushort256(o, 0);
    const bfloat128 sa = v_bf16_shuffle_b(sd, ix0, 0, (bfloat128)o);
    const bfloat128 wa = v_bf16_shuffle_b(lut, (uchar256)t.v1, 0, (bfloat128)t.v2);
    const bfloat128 wb = v_bf16_shuffle_b(lut, (uchar256)t.v2, 0, (bfloat128)t.v1);
    const bfloat128 da = v_bf16_mul_b(wa, sa);
    const bfloat128 sb = v_bf16_shuffle_b(sd, ix1, 0, wa);
    const bfloat128 xa = v_bf16_ld_tnsr_b(cx, x); cx[0] += 128;
    const bfloat128 xb = v_bf16_ld_tnsr_b(cx, x); cx[0] += 128;
    acc = v_bf16_mac_acc32_b(xa, da, acc);
    acc = v_bf16_mac_acc32_b(xb, v_bf16_mul_b(wb, sb), acc);
  }
  return vmoe_all_add1(acc.v1 + acc.v2);
}
// 1-way 64-lane FP32 max reduction reusing VLM xor masks with zero-MOV shuffles.
static inline float64 vmoe_all_max1(float64 a) {
  float64 t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, t);
  t = v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  a = v_f32_max_b(a, t);
  t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, g_vmoe_xm[0], 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, g_vmoe_xm[1], 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, g_vmoe_xm[2], 0, t);
  return v_f32_max_b(a, t);
}
// Mode 0 epilogue: SwiGLU (pure-VPU tpc_sigmoid_f32_safe) + optional clamp / weight / q32 + store 32 BF16s.
static inline void vmoe_swiglu_store32(tensor out,
                                       const int n0,
                                       const int s,
                                       const int ae,
                                       float64 g,
                                       float64 u,
                                       const float rw,
                                       const float limit,
                                       const int flags,
                                       const int64 lane_id) {
  if (limit > 0.0f) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, -limit), limit);
  }
  float64 h = (g * tpc_sigmoid_f32_safe(g)) * u;
  if (flags & VMOE_FLAG_MUL_W_IN_MID) {
    h = h * rw;
  }
  h = v_f32_sel_less_i32_b(lane_id, 32, h, 0.0f);
  const float128 p0 = {h, (float64)0.0f};
  bfloat128 bf = convert_float128_to_bfloat128(p0, SW_LINEAR | SW_RHNE);
  if (flags & VMOE_FLAG_Q32_ACT) {
    const float64 hb = v_f32_sel_less_i32_b(
        lane_id, 32, convert_bfloat128_to_float128(bf, SW_LINEAR).v1, 0.0f);
    const float64 amax = vmoe_all_max1(v_f32_abs_b(hb));
    const uint64 qe = dsv4_q32_exp(amax);
    const float64 hq = v_f32_sel_less_i32_b(lane_id, 32, dsv4_q32_half(hb, qe), 0.0f);
    const float128 p1 = {hq, (float64)0.0f};
    bf = convert_float128_to_bfloat128(p1, SW_LINEAR | SW_RHNE);
  }
  v_bf16_st_tnsr_partial((int5){n0, s, ae, 0, 0}, out, bf, 31, 0, 0);
}
static inline void vmoe_store_zero32(tensor out, const int n0, const int s, const int ae) {
  const bfloat128 z = (bfloat128)0;
  v_bf16_st_tnsr_partial((int5){n0, s, ae, 0, 0}, out, z, 31, 0, 0);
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
  if (kb <= 0 || (kb & 127) != 0 || n_dim <= 0 || e_local <= 0) return;
  const int num_tiles = kb >> 7;
  // K / 256
  const int e_plan_cap = s_i32_min((int)get_dim_size(active_e, 0), (int)get_dim_size(active_cnt, 0));
  const int max_ae_plan = s_i32_min(e_local, e_plan_cap);
  const int max_slots_plan = s_i32_min((int)get_dim_size(active_tok, 0), (int)get_dim_size(active_w, 0));
  if (max_ae_plan <= 0 || max_slots_plan <= 0) return;
  const int n_act_raw = s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, meta_out));
  const int n_act = (n_act_raw <= 0) ? 0 : s_i32_min(n_act_raw, max_ae_plan);
  const int is_lin = (flags & VMOE_FLAG_LINEAR_W) ? 1 : 0;
  const int n_vecs = num_tiles << 1;
  // K / 128 bfloat128 vectors per token
  const int x_base = (mode == 0) ? 0 : VMOE_Y_VLM_VECS;
  const int act_pool_vecs = (mode == 0) ? VMOE_POOL_VLM_VECS : VMOE_M1_ACT_VLM_VECS;
  const int vlm_cap = vmoe_vlm_tok_cap(n_vecs, act_pool_vecs);
  const int w_cnt = (flags & VMOE_FLAG_BALANCED_N) ? ((flags >> VMOE_WORKER_CNT_SHIFT) & 0xFF) : 0;
  // Mode-specific bounds and fast early exits BEFORE building shared VPU LUT / shuffle constants.
  int ae_beg = 0, ae_end = 0;
  int m0_flat = 0, m0_cl_lim = 0, m0_u_beg = 0, m0_u_end = 0;
  int m0_nt_beg = 0, m0_nt_end = 0;
  int nt_beg = 0, nt_end = 0;
  int m1_has_rem = 0, m1_rem_nt = 0, m1_rem_t_beg = 0, m1_rem_t_end = 0;
  int max_slots = 0, t_eff = 0, n_act_eff = 0, accum_y = 0, w_in_mid = 0;
  if (mode == 0) {
    if (parts < 2 || (n_dim & 31) != 0) return;
    if (n_act <= 0) return;
    const int max_ae_out = (int)get_dim_size(out, 2);
    const int max_slots_out = (int)get_dim_size(out, 1);
    n_act_eff = s_i32_min(n_act, max_ae_out);
    max_slots = s_i32_min(max_slots_plan, max_slots_out);
    const int m0_nt_lim = s_i32_min(n_dim, (int)get_dim_size(out, 0)) >> 5;
    t_eff = s_i32_min(num_tokens, (int)get_dim_size(x, 1));
    if (n_act_eff <= 0 || max_slots <= 0 || m0_nt_lim <= 0 || t_eff <= 0) return;
    if (w_cnt > 0 && n_act_eff <= 128 && (m0_nt_lim & 3) == 0) {
      const int w_id = idx_start[0];
      if (w_id < 0 || w_id >= w_cnt) return;
      m0_cl_lim = m0_nt_lim >> 2;
      int sum_w = 0;
      
#pragma clang loop unroll(disable)
      for (int ae = 0; ae < n_act_eff; ++ae) {
        const int c_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
        const int c = (c_raw <= 0) ? 0 : s_i32_min(c_raw, max_slots);
        const int w_ae = vmoe_ae_cost(c);
        g_vmoe_cost[ae] = w_ae;
        sum_w += w_ae;
      }
      const int total_cost = sum_w * m0_cl_lim;
      int q_c = 0;
      int r_c = total_cost;
      int d_c = w_cnt;
      int bit_c = 1;
      
#pragma clang loop unroll(disable)
      while ((d_c << 1) > 0 && (d_c << 1) <= r_c) {
        d_c <<= 1;
        bit_c <<= 1;
      }
      
#pragma clang loop unroll(disable)
      while (bit_c > 0) {
        if (r_c >= d_c) {
          r_c -= d_c;
          q_c |= bit_c;
        }
        d_c >>= 1;
        bit_c >>= 1;
      }
      m0_u_beg = 0;
      m0_u_end = n_act_eff * m0_cl_lim;
      ae_beg = 0;
      ae_end = n_act_eff;
      
#pragma clang loop unroll(disable)
      for (int side = 0; side < 2; ++side) {
        const int k = w_id + side;
        if (k > 0 && k < w_cnt) {
          const int ext = vmoe_udiv_small(k * r_c, w_cnt);
          const int tgt = k * q_c + ext;
          int c_acc = 0;
          
#pragma clang loop unroll(disable)
          for (int ae = 0; ae < n_act_eff; ++ae) {
            const int w_ae = g_vmoe_cost[ae];
            const int c_next = c_acc + w_ae * m0_cl_lim;
            if (tgt < c_next) {
              const int cl = vmoe_udiv_small(tgt - c_acc, w_ae);
              const int u_pos = ae * m0_cl_lim + cl;
              if (side == 0) {
                ae_beg = ae;
                m0_u_beg = u_pos;
              } else {
                m0_u_end = u_pos;
                ae_end = (cl == 0) ? ae : (ae + 1);
              }
              break;
            }
            c_acc = c_next;
          }
        }
      }
      if (m0_u_beg >= m0_u_end) return;
      m0_flat = 1;
    } else {
      ae_beg = idx_start[1];
      ae_end = s_i32_min(idx_end[1], n_act_eff);
      m0_nt_beg = idx_start[0];
      m0_nt_end = s_i32_min(idx_end[0], m0_nt_lim);
      if (ae_beg >= ae_end || m0_nt_beg >= m0_nt_end) return;
    }
    nt_beg = 0;
    nt_end = 1;
  } else if (mode == 1) {
    if (parts < 1 || (n_dim & 63) != 0) return;
    const int t_cap = (int)get_dim_size(out, 1);
    t_eff = s_i32_min(num_tokens, s_i32_min(t_cap, VMOE_MAX_T));
    const int nt_lim = s_i32_min(n_dim, (int)get_dim_size(out, 0)) >> 6;
    if (t_eff <= 0 || nt_lim <= 0) return;
    if (w_cnt > 0) {
      const int w_id = idx_start[0];
      if (w_id < 0 || w_id >= w_cnt) return;
      const int q = vmoe_udiv_small(nt_lim, w_cnt);
      const int rem = nt_lim - q * w_cnt;
      const int rem_fits = (q == 0) ||
                           ((rem * 3 <= w_cnt) ? (t_eff <= 96)
                                               : ((rem * 2 <= w_cnt) ? (t_eff <= 85) : 0));
      const int want_split = (flags & VMOE_FLAG_M1_SPLIT_REM) && (rem > 0) &&
                             (t_eff >= 2) && rem_fits;
      if (want_split) {
        nt_beg = w_id * q;
        nt_end = nt_beg + q;
        int grp = 0;
        int grp_beg = 0;
        int grp_end = w_cnt;
        
#pragma clang loop unroll(disable)
        for (int g_i = 0; g_i < rem; ++g_i) {
          const int g_end = vmoe_udiv_small((g_i + 1) * w_cnt, rem);
          if (w_id < g_end) {
            grp = g_i;
            grp_end = g_end;
            break;
          }
          grp_beg = g_end;
        }
        const int grp_sz = grp_end - grp_beg;
        const int sub = w_id - grp_beg;
        m1_rem_nt = q * w_cnt + grp;
        m1_rem_t_beg = vmoe_udiv_small(sub * t_eff, grp_sz);
        m1_rem_t_end = vmoe_udiv_small((sub + 1) * t_eff, grp_sz);
        m1_has_rem = (m1_rem_t_beg < m1_rem_t_end) ? 1 : 0;
      } else {
        if (w_id < rem) {
          nt_beg = w_id * (q + 1);
          nt_end = nt_beg + q + 1;
        } else {
          nt_beg = rem * (q + 1) + (w_id - rem) * q;
          nt_end = nt_beg + q;
        }
      }
    } else {
      nt_beg = idx_start[0];
      nt_end = s_i32_min(idx_end[0], nt_lim);
    }
    if (nt_beg >= nt_end && !m1_has_rem) return;
    const int max_slots_mid = (int)get_dim_size(x, 1);
    const int max_ae_mid = (int)get_dim_size(x, 2);
    max_slots = s_i32_min(max_slots_plan, max_slots_mid);
    n_act_eff = s_i32_min(n_act, max_ae_mid);
    accum_y = (flags & VMOE_FLAG_ACCUM_Y) ? 1 : 0;
    w_in_mid = (flags & VMOE_FLAG_MUL_W_IN_MID) ? 1 : 0;
    if (n_act_eff <= 0 || max_slots <= 0) {
      if (!accum_y) {
        const float64 zf = (float64)0.0f;
        
#pragma clang loop unroll(disable)
        for (int nt = nt_beg; nt < nt_end; ++nt) {
          const int n0_y = nt << 6;
          
#pragma clang loop unroll(disable)
          for (int t = 0; t < t_eff; ++t) {
            v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, zf);
          }
        }
        if (m1_has_rem) {
          const int n0_y = m1_rem_nt << 6;
          
#pragma clang loop unroll(disable)
          for (int t = m1_rem_t_beg; t < m1_rem_t_end; ++t) {
            v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, zf);
          }
        }
      }
      return;
    }
    ae_beg = 0;
    ae_end = n_act_eff;
  } else {
    return;
  }
  // Single shared VPU constant setup for both modes; stash xor masks, ix0 & lut in VLM.
  const ushort128 dg_e = (((ushort128)read_lane_id_2b_b()) >> (unsigned short)5u) | (unsigned short)0x80u;
  g_vmoe_xm[0] = dsv4_xor_mask(4u);
  g_vmoe_xm[1] = dsv4_xor_mask(2u);
  g_vmoe_xm[2] = dsv4_xor_mask(1u);
  g_vmoe_xm[3] = (uchar256)(dg_e | (dg_e << (unsigned short)8u));
  g_vmoe_xm[4] = (uchar256)vmoe_build_e2m1_lut();
  const int blk_lim = (nt_beg < nt_end) ? nt_end : (nt_beg + 1);
  
#pragma clang loop unroll(disable)
  for (int blk_beg = nt_beg; blk_beg < blk_lim;) {
    const int blk_rem = (mode == 1 && m1_has_rem && blk_beg == nt_beg) ? 1 : 0;
    const int avail_y = VMOE_Y_VLM_VECS - (blk_rem ? (m1_rem_t_end - m1_rem_t_beg) : 0);
    const int blk_step = (mode == 0)
                             ? 1
                             : (((t_eff << 2) <= avail_y)
                                    ? 4
                                    : (((t_eff * 3) <= avail_y)
                                           ? 3
                                           : (((t_eff << 1) <= avail_y) ? 2 : 1)));
    const int blk_end = (nt_beg < nt_end) ? s_i32_min(blk_beg + blk_step, nt_end) : blk_beg;
    const int blk_nt = blk_end - blk_beg;
    if (mode == 1) {
      const float64 zf = (float64)0.0f;
      
#pragma clang loop unroll(disable)
      for (int bi = 0; bi < blk_nt; ++bi) {
        const int n0_y = (blk_beg + bi) << 6;
        const int y_base = bi * t_eff;
        
#pragma clang loop unroll(disable)
        for (int t = 0; t < t_eff; ++t) {
          const float64 y0 = accum_y ? v_f32_ld_tnsr_b((int5){n0_y, t, 0, 0, 0}, out) : zf;
          g_vmoe_pool[y_base + t] = (bfloat128)y0;
        }
      }
      if (blk_rem) {
        const int n0_y = m1_rem_nt << 6;
        const int y_base = blk_nt * t_eff - m1_rem_t_beg;
        
#pragma clang loop unroll(disable)
        for (int t = m1_rem_t_beg; t < m1_rem_t_end; ++t) {
          const float64 y0 = accum_y ? v_f32_ld_tnsr_b((int5){n0_y, t, 0, 0, 0}, out) : zf;
          g_vmoe_pool[y_base + t] = (bfloat128)y0;
        }
      }
    }
    
#pragma clang loop unroll(disable)
    for (int ae = ae_beg; ae < ae_end; ++ae) {
      const int e = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_e));
      const int cnt_raw = s_i32_ld_g(gen_addr((int5){ae, 0, 0, 0, 0}, active_cnt));
      if (e < 0 || e >= e_local || cnt_raw <= 0) continue;
      const int cnt = s_i32_min(cnt_raw, max_slots);
      int ae_it_beg = 0;
      int ae_it_end = blk_nt + blk_rem;
      if (mode == 0) {
        if (m0_flat) {
          const int cl_beg = (ae == ae_beg) ? (m0_u_beg - ae * m0_cl_lim) : 0;
          const int cl_end = (ae + 1 == ae_end) ? (m0_u_end - ae * m0_cl_lim) : m0_cl_lim;
          ae_it_beg = cl_beg << 2;
          ae_it_end = cl_end << 2;
        } else {
          ae_it_beg = m0_nt_beg;
          ae_it_end = m0_nt_end;
        }
      }
      if (ae_it_beg >= ae_it_end) continue;
      const int max_g = (is_lin || vlm_cap <= 0) ? 1 : vlm_cap;
      int s = 0;
      
#pragma clang loop unroll(disable)
      for (; s < cnt;) {
        const int rem_s = cnt - s;
        const int g = (rem_s >= max_g) ? max_g : rem_s;
        const int use_vlm = (!is_lin && vlm_cap >= 1) ? 1 : 0;
        int rem_hit_cnt = 0;
        
#pragma clang loop unroll(disable)
        for (int m = 0; m < 4; ++m) {
          if (m < g) {
            const int tok = s_i32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_tok));
            const int valid = (tok >= 0 && tok < t_eff) ? 1 : 0;
            const int safe_tok = valid ? tok : 0;
            g_vmoe_valid[m] = valid;
            g_vmoe_tok[m] = safe_tok;
            g_vmoe_rw[m] = (mode == 1 && w_in_mid)
                               ? 1.0f
                               : s_f32_ld_g(gen_addr((int5){s + m, ae, 0, 0, 0}, active_w));
            if (blk_rem && valid && tok >= m1_rem_t_beg && tok < m1_rem_t_end) {
              g_vmoe_hit[rem_hit_cnt] = m;
              ++rem_hit_cnt;
            }
            if (use_vlm && (g > 1 || valid)) {
              const int5 cx_ld = (mode == 0) ? (int5){0, safe_tok, 0, 0, 0}

                                             : (int5){0, s + m, ae, 0, 0};
              vmoe_cache_tok_vlm(x, cx_ld, x_base + m * n_vecs, n_vecs);
            }
          } else {
            g_vmoe_valid[m] = 0;
            g_vmoe_tok[m] = 0;
            g_vmoe_rw[m] = 0.0f;
          }
        }
        const int5 cx0 = (mode == 0) ? (int5){0, g_vmoe_tok[0], 0, 0, 0}

                                     : (int5){0, s, ae, 0, 0};
        
#pragma clang loop unroll(disable)
        for (int it = ae_it_beg; it < ae_it_end; ++it) {
          const int is_rem_it = (blk_rem && it == blk_nt) ? 1 : 0;
          if (is_rem_it && rem_hit_cnt == 0) continue;
          const int n0 = (mode == 0) ? (it << 5)
                                     : ((is_rem_it ? m1_rem_nt : (blk_beg + it)) << 6);
          const int g_eff = is_rem_it ? rem_hit_cnt : g;
          const int s_m0 = is_rem_it ? g_vmoe_hit[0] : 0;
          const int s_m1 = (g_eff >= 2) ? (is_rem_it ? g_vmoe_hit[1] : 1) : s_m0;
          const int s_m2 = (g_eff >= 3) ? (is_rem_it ? g_vmoe_hit[2] : 2) : s_m0;
          const int s_m3 = (g_eff >= 4) ? (is_rem_it ? g_vmoe_hit[3] : 3) : s_m0;
          const float64 zf = (float64)0.0f;
          g_vmoe_ov[0] = zf;
          if (g_eff >= 2) g_vmoe_ov[1] = zf;
          if (g_eff >= 3) {
            g_vmoe_ov[2] = zf;
            g_vmoe_ov[3] = zf;
          }
          if (g_eff > 1 || g_vmoe_valid[s_m0]) {
            if (!use_vlm) {
              
#pragma clang loop unroll(disable)
              for (int k = 0; k < 64; ++k) {
                const int part = (mode == 0) ? (k >> 5) : 0;
                const int nr = (mode == 0) ? (n0 + (k & 31)) : (n0 + k);
                const float64 ds = vmoe_dot1x1_stream(
                    x, w, scale, num_tiles, is_lin, (int5){0, nr, part, e, 0}, cx0);
                const int64 lid = (int64)read_lane_id_4b_b();
                g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid, k, ds, g_vmoe_ov[0]);
              }
            } else {
              const int x_off0 = x_base + s_m0 * n_vecs;
              const int x_off1 = x_base + s_m1 * n_vecs;
              const int x_off2 = x_base + s_m2 * n_vecs;
              const int x_off3 = x_base + s_m3 * n_vecs;
              const int is_4x1 = (g_eff == 1);
              const int is_2x2 = (g_eff == 2);
              const int k_step = is_4x1 ? 4 : 2;
              const int n_red = (is_4x1 || is_2x2) ? 1 : 2;
              
#pragma clang loop unroll(disable)
              for (int k = 0; k < 64; k += k_step) {
                const int part = (mode == 0) ? (k >> 5) : 0;
                const int nr = (mode == 0) ? (n0 + (k & 31)) : (n0 + k);
                const int kn = (k + k_step < 64) ? (k + k_step) : k;
                const int nxt_part = (mode == 0) ? (kn >> 5) : 0;
                const int nxt_nr = (mode == 0) ? (n0 + (kn & 31)) : (n0 + kn);
                const int5 nxt0 = (int5){0, nxt_nr, nxt_part, e, 0};
                vmoe_f4 raw;
                if (is_4x1) {
                  raw = vmoe_dot4x1_raw(
                      w, scale, num_tiles, kb, x_off0,
                      (int5){0, nr, part, e, 0}, (int5){0, nr + 1, part, e, 0},
                      (int5){0, nr + 2, part, e, 0}, (int5){0, nr + 3, part, e, 0});
                } else if (is_2x2) {
                  raw = vmoe_dot2x2_raw(
                      w, scale, num_tiles, x_off0, x_off1,
                      (int5){0, nr, part, e, 0}, (int5){0, nr + 1, part, e, 0});
                } else {
                  raw = vmoe_dot2x4_vlm_raw(
                      w, scale, num_tiles, x_off0, x_off1, x_off2, x_off3,
                      (int5){0, nr, part, e, 0}, (int5){0, nr + 1, part, e, 0});
                }
                // Prefetch tile 0 of the next k-group into L0D BEFORE the ~80-cycle
                // vmoe_all_add4 + scatter epilogue so the next dot* starts with L0D hits!
                {
                  int5 pf = nxt0;
                  prefetch(gen_addr(pf, w), 0); pf[1] += 1;
                  prefetch(gen_addr(pf, w), 0);
                  if (is_4x1) {
                    pf[1] += 1; prefetch(gen_addr(pf, w), 0);
                    pf[1] += 1; prefetch(gen_addr(pf, w), 0);
                  }
                }
                // Compute lid & load xor masks AFTER inner dot loops so zero VRFs are occupied across dot*.
                const uchar256 xm4 = g_vmoe_xm[0];
                const uchar256 xm2 = g_vmoe_xm[1];
                const uchar256 xm1 = g_vmoe_xm[2];
                const int64 lid = (int64)read_lane_id_4b_b();
                const int64 lid_q4 = lid & (~3);
                const int64 lid_q2 = lid & (~1);
                
#pragma clang loop unroll(disable)
                for (int ri = 0; ri < n_red; ++ri) {
                  const float64 ra = (ri == 0) ? raw.a : g_vmoe_r1[0];
                  const float64 rb = (ri == 0) ? raw.b : g_vmoe_r1[1];
                  const float64 rc = (ri == 0) ? raw.c : g_vmoe_r1[2];
                  const float64 rd = (ri == 0) ? raw.d : g_vmoe_r1[3];
                  const vmoe_f4 red = vmoe_all_add4(ra, rb, rc, rd, xm4, xm2, xm1);
                  if (is_4x1) {
                    const float64 p01 = v_f32_sel_eq_i32_b(lid, k, red.a, red.b);
                    const float64 p23 = v_f32_sel_eq_i32_b(lid, k + 2, red.c, red.d);
                    const float64 p03 = v_f32_sel_less_i32_b(lid, k + 2, p01, p23);
                    g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid_q4, k, p03, g_vmoe_ov[0]);
                  } else if (is_2x2) {
                    const float64 t0 = v_f32_sel_eq_i32_b(lid, k, red.a, red.c);
                    const float64 t1 = v_f32_sel_eq_i32_b(lid, k, red.b, red.d);
                    g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid_q2, k, t0, g_vmoe_ov[0]);
                    g_vmoe_ov[1] = v_f32_sel_eq_i32_b(lid_q2, k, t1, g_vmoe_ov[1]);
                  } else {
                    const int kr = k + ri;
                    g_vmoe_ov[0] = v_f32_sel_eq_i32_b(lid, kr, red.a, g_vmoe_ov[0]);
                    g_vmoe_ov[1] = v_f32_sel_eq_i32_b(lid, kr, red.b, g_vmoe_ov[1]);
                    g_vmoe_ov[2] = v_f32_sel_eq_i32_b(lid, kr, red.c, g_vmoe_ov[2]);
                    g_vmoe_ov[3] = v_f32_sel_eq_i32_b(lid, kr, red.d, g_vmoe_ov[3]);
                  }
                }
              }
            }
          }
          if (mode == 0) {
            const int64 lane_id = (int64)read_lane_id_4b_b();
            
#pragma clang loop unroll(disable)
            for (int m = 0; m < g; ++m) {
              if (g_vmoe_valid[m]) {
                const float64 gv = g_vmoe_ov[m];
                const float64 uv = v_f32_mov_dual_group_all_b(
                    gv, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
                vmoe_swiglu_store32(out, n0, s + m, ae, gv, uv,
                                    g_vmoe_rw[m], swiglu_limit, flags, lane_id);
              } else {
                vmoe_store_zero32(out, n0, s + m, ae);
              }
            }
          } else {
            const int y_base = is_rem_it ? (blk_nt * t_eff - m1_rem_t_beg) : (it * t_eff);
            if (g_vmoe_valid[s_m0]) {
              const int yi = y_base + g_vmoe_tok[s_m0];
              g_vmoe_pool[yi] = (bfloat128)v_f32_mac_b(
                  g_vmoe_ov[0], g_vmoe_rw[s_m0], (float64)g_vmoe_pool[yi], 0);
            }
            if (g_eff >= 2 && g_vmoe_valid[s_m1]) {
              const int yi = y_base + g_vmoe_tok[s_m1];
              g_vmoe_pool[yi] = (bfloat128)v_f32_mac_b(
                  g_vmoe_ov[1], g_vmoe_rw[s_m1], (float64)g_vmoe_pool[yi], 0);
            }
            if (g_eff >= 3 && g_vmoe_valid[s_m2]) {
              const int yi = y_base + g_vmoe_tok[s_m2];
              g_vmoe_pool[yi] = (bfloat128)v_f32_mac_b(
                  g_vmoe_ov[2], g_vmoe_rw[s_m2], (float64)g_vmoe_pool[yi], 0);
            }
            if (g_eff >= 4 && g_vmoe_valid[s_m3]) {
              const int yi = y_base + g_vmoe_tok[s_m3];
              g_vmoe_pool[yi] = (bfloat128)v_f32_mac_b(
                  g_vmoe_ov[3], g_vmoe_rw[s_m3], (float64)g_vmoe_pool[yi], 0);
            }
          }
        }
        s += g;
      }
    }
    if (mode == 1) {
      
#pragma clang loop unroll(disable)
      for (int bi = 0; bi < blk_nt; ++bi) {
        const int n0_y = (blk_beg + bi) << 6;
        const int y_base = bi * t_eff;
        
#pragma clang loop unroll(disable)
        for (int t = 0; t < t_eff; ++t) {
          v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, (float64)g_vmoe_pool[y_base + t]);
        }
      }
      if (blk_rem) {
        const int n0_y = m1_rem_nt << 6;
        const int y_base = blk_nt * t_eff - m1_rem_t_beg;
        
#pragma clang loop unroll(disable)
        for (int t = m1_rem_t_beg; t < m1_rem_t_end; ++t) {
          v_f32_st_tnsr((int5){n0_y, t, 0, 0, 0}, out, (float64)g_vmoe_pool[y_base + t]);
        }
      }
    }
    blk_beg = (nt_beg < nt_end) ? blk_end : blk_lim;
  }
}
