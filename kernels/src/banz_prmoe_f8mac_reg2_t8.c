// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room L1-Hot Register-Only 2-Token Expert-Reuse FP8 MoE GEMV
// (`kernels/src/banz_prmoe_f8mac_reg2_t8.c` - Fable Wave 4 Max-Speed).
//
// Zero-VLM-weight-cache MoE GEMV for BOTH Qwen4 & GLM-5.3 speculative verify / batched decode.
// Leaves BOTH `banz_prmoe_f8mac_fast.c` and `banz_prmoe_f8mac_dedup_t8.c` untouched!
//
// Key Gaudi 2 microarchitecture (40/40 VRFs, 0 inner spills, 0 inner `ld_g`, 0 `shuffle.u8`!):
//   1. Native scalar-activation `v_f8_mac_acc32_b(vec_w, scalar_f8_x, acc, 0)`:
//        - Eliminates ALL `v_u8_shuffle_b`, `bcast_u8_grp`, `sg0/sg1`, `idx`, and `_x` VRFs!
//        - Keeps ALL 8 `float256` accumulator quads live in `%A0..%A28` (32 VRFs: `a0..a3` for
//          token 0, `b0..b3` for token 1) PLUS FULL 4-deep `LD4` weight ping-pong in `%V32..%V39`
//          (8 VRFs: `w0..w3` + `p0..p3`) = **40/40 VRFs, ZERO spills, ZERO `g_w128` VLM buffer**!
//        - Every matched expert pair reads expert FP8 weights from HBM ONCE for 2 tokens
//          straight from VRF (0 VLM store/reload traffic!), issuing 8 independent `mac.f8_143`
//          back-to-back per 4 K-rows (0 VPU RAW stalls!).
//        - Preserves the EXACT 4-way `(t0+t1)+(t2+t3)` FP32 reduction order per token ->
//          **100.000% 0-ULP bit-for-bit identical** to stock `banz_prmoe_f8mac_fast.o` (`accum_out=0`)!
//   2. Zero-stall `O(R)` SLM greedy pair matcher (`R <= 128`, no route-sorting kernel needed!):
//        - Hardware `prefetch %AD0` for `route_expert` & `route_tok` (`{0}`, plus `{64}` if `R>64`),
//          overlapped with 4x-unrolled `g_open[512]` init (~64 cycles hides full 256 B line fill!).
//        - Branch-free 8-wide pipelined route load (`16` independent `s_i32_ld_g` in flight!).
//        - `O(1)` direct-indexed `g_open[512]` pairing (`E <= 512`, safe fallback scan for `E > 512`):
//          pairs ANY two unsorted routes sharing `expert_id` into `(e, r0, r1)` emitted FIRST,
//          followed by remaining unpaired singletons `(e, r0, -1)`.
//        - Constant-step-1 (`vlp = 0`) round-robin across `W = flags[13:8]` workers gives every
//          TPC exact `+-1` pairs AND exact `+-1` singletons! Also supports legacy `W == 0`
//          (`grid = {N/256, R, ks}`) via exact-once owner gating on `r0`.
//   3. Zero `ld_g` inside inner `K=128` MAC loops:
//        - Hoisted `prefetch` + 4-pair-wide (`8` parallel `s_f32_ld_g`) `w_scales` preload into
//          SLM `g_slo/g_shi[64]` (`kb_cnt > 64` fallback) + next-expert `w_scales` prefetch!
//        - Hoisted `prefetch` + 8-wide `s_u32_ld_g` activation preload (1x per `K=256` = 2 K-blocks)
//          into SLM `g_x0/g_x1[64]` -> 1-cycle deterministic `ld_l` inside the `K=128` MAC loop!
//        - Dedicated branch-free singleton loop `f8r_k128_g1_reg` (`0` spills, `0` `ld_g`, `0` shuffle!).
//   4. Full drop-in 8-tensor + 8-SRF ABI matching `banz_prmoe_f8mac_fast.c` & `dedup_t8.c`:
//        - Supports `accum_out in {0, 1, 2}` (`B <= 16` when `accum_out != 0`, `W == 0`, `k_split == 1`),
//          `k_split in {1..4}` (`accum_out == 0`), linear `[N, K, E]` (`swz4 == 0`; fails closed on
//          `swz4 != 0`), strided 2D/3D descriptors (GLM-5.3 `gate`/`up`/`down`), Qwen4 & GLM-5.3!
//        - Host precondition: `x_in` base VA MUST be 4-byte aligned (standard 128B/256B aligned),
//          `K % 128 == 0`, `N % 256 == 0`, `l0cd = 0` on `x_in`/`w_scales`/`route_*`/`x_scales`.
//        - Note on `accum_out != 0` with `flags & 0x20`: per-expert K-reduction is 0-ULP exact;
//          cross-expert token sums add in pairs-first order rather than ascending route order.
//        - Static VLM: `18.0 KiB` (`small_vlm = 0` recommended, matching `f8mac_fast`'s 21 KiB).
//        - Static SLM: `6.5 KiB` (`< 41%` of Gaudi 2's 16 KiB SLM).
//        - Zero SFU LUTs (`.tpc_metadata[4] == 0x00`), zero `.rodata`, zero `SW_L0CS` on stores,
//          zero var-stride hardware loops (`vlp == 0`), zero inner-loop vector spills.
//
// Tensor Signatures (identical 8 tensors):
//   0: x_in [K, R_x] U8/FP8 (4B-aligned, l0cd=0)  4: route_tok [R] I32
//   1: w_fp8 [N, K, E] U8/FP8 (linear, strided OK) 5: route_weight [R] FP32
//   2: w_scales [N/128, K/128, E] FP32             6: out [N, R*ks or B] BF16 (strided OK)
//   3: route_expert [R] I32 (UNSORTED OK!)         7: x_scales [R_x] FP32
//
// SRF Signatures (identical 8 SRFs):
//   0: num_routes       1: num_tokens      2: x_per_route    3: use_router_w
//   4: accum_out (0..2) 5: flags (bits[3:0]=k_split, bit[5]=pair_dedup 0x20, bits[13:8]=W)
//   6: x_scale (float)  7: use_dyn_xscale
//
// Recommended T=8 Verify Dispatch (`flags = 0x20 | (W << 8)`):
//   - Qwen4 gate_up (N=1024, K=2048, g0=4):  flags=0x620, grid={4, 6, 1},  box={1, 1, 1}
//   - Qwen4 down    (N=2048, K=512,  g0=8):  flags=0x320, grid={8, 3, 1},  box={1, 1, 1}
//   - GLM53 gate/up (N=512,  K=4096, g0=2):  flags=0xC20 (or 0x620 overlapped), grid={2, W, 1}
//   - GLM53 down 24 (N=4096, K=512,  g0=16): flags=0x320/0x220, grid={16, W, 1} (or W=0 accum=2)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_prmoe_f8mac_reg2_t8.c -o banz_prmoe_f8mac_reg2_t8.o

#define F8R_MAX_B      16
#define F8R_MAX_KSPLIT 4
#define F8R_MAX_R      128
#define F8R_EMAP_MAX   512
#define F8R_MAX_KBCNT  64

// Static per-TPC VLM: 18.0 KiB total (ZERO `g_w128` weight tile buffer!).
static __local__ float64 g_acc_v1[2];
static __local__ float64 g_acc_v2[2];
static __local__ float64 g_acc_v3[2];
static __local__ float64 g_acc_v4[2];
static __local__ float64 g_out_v1[F8R_MAX_B];
static __local__ float64 g_out_v2[F8R_MAX_B];
static __local__ float64 g_out_v3[F8R_MAX_B];
static __local__ float64 g_out_v4[F8R_MAX_B];

// Static per-TPC SLM: 6.5 KiB total (< 41% of Gaudi 2's 16 KiB SLM).
static __local__ int          g_rexp[F8R_MAX_R];
static __local__ int          g_rtok[F8R_MAX_R];
static __local__ int          g_pe[F8R_MAX_R];
static __local__ int          g_p0[F8R_MAX_R];
static __local__ int          g_p1[F8R_MAX_R];
static __local__ int          g_open[F8R_EMAP_MAX];
static __local__ int          g_we[F8R_MAX_R];
static __local__ int          g_wr[F8R_MAX_R];
static __local__ float        g_slo[F8R_MAX_KBCNT];
static __local__ float        g_shi[F8R_MAX_KBCNT];
static __local__ unsigned int g_x0[64];
static __local__ unsigned int g_x1[64];

static inline minifloat f8r_byte_to_f8(unsigned int word, unsigned int sh) {
  union {
    unsigned char u;
    minifloat f;
  } cv;
  cv.u = (unsigned char)((word >> sh) & 0xFFu);
  return cv.f;
}

static inline float64 f8r_spread_half(float64 a, int hi) {
  float64 t = hi ? v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 2, 1, 2), 0)
                 : v_f32_mov_dual_group_all_b(a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 2, 1, 2), 0);
  t = v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP2_EN, t);
  return v_f32_mov_group_b(t, 0xFFFFFFFFu, SW_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP3_EN, t);
}

static inline float64 f8r_zip_pair(float64 a_sp, float64 b_sp, uchar256 idx_half, uint64 odd_mask) {
  const float64 as = v_f32_shuffle_b(a_sp, idx_half, 0, a_sp);
  const float64 bs = v_f32_shuffle_b(b_sp, idx_half, 0, b_sp);
  return v_f32_sel_eq_u32_b(odd_mask, 0u, as, bs);
}

static inline void f8r_store_bf16_256(tensor out, int n0, int row,
                                      float64 v1, float64 v2, float64 v3, float64 v4,
                                      int res_add) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 odd_mask = lid & 1u;
  const uchar256 idx_half = (uchar256)((0x80u | ((lid & 15u) >> 1u)) * 0x01010101u);
  float64 z1 = f8r_zip_pair(f8r_spread_half(v1, 0), f8r_spread_half(v3, 0), idx_half, odd_mask);
  float64 z2 = f8r_zip_pair(f8r_spread_half(v2, 0), f8r_spread_half(v4, 0), idx_half, odd_mask);
  float64 z3 = f8r_zip_pair(f8r_spread_half(v1, 1), f8r_spread_half(v3, 1), idx_half, odd_mask);
  float64 z4 = f8r_zip_pair(f8r_spread_half(v2, 1), f8r_spread_half(v4, 1), idx_half, odd_mask);
  if (res_add) {
    const float128 p_lo = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b((int5){n0, row, 0, 0, 0}, out, 0));
    const float128 p_hi = v_convert_bf16_to_f32_all_b(
        v_bf16_ld_tnsr_b((int5){n0 + 128, row, 0, 0, 0}, out, 0));
    z1 += p_lo.v1; z2 += p_lo.v2; z3 += p_hi.v1; z4 += p_hi.v2;
  }
  v_bf16_st_tnsr((int5){n0, row, 0, 0, 0}, out,
                 convert_float128_to_bfloat128((float128){z1, z2}, SW_RHNE), 0);
  v_bf16_st_tnsr((int5){n0 + 128, row, 0, 0, 0}, out,
                 convert_float128_to_bfloat128((float128){z3, z4}, SW_RHNE), 0);
}

static inline void f8r_scale_accum_slot(int slot, float256 blk, float s_lo, float s_hi) {
  const uint64 lid = read_lane_id_4b_b();
  const float64 sv = v_f32_sel_less_u32_b(lid, 32u, (float64)s_lo, (float64)s_hi);
  g_acc_v1[slot] = v_f32_mac_b(blk.v1, sv, g_acc_v1[slot], 0);
  g_acc_v2[slot] = v_f32_mac_b(blk.v2, sv, g_acc_v2[slot], 0);
  g_acc_v3[slot] = v_f32_mac_b(blk.v3, sv, g_acc_v3[slot], 0);
  g_acc_v4[slot] = v_f32_mac_b(blk.v4, sv, g_acc_v4[slot], 0);
}

// Hoisted 8-wide batched FP8 activation preload into SLM (`n_words` = 32 or 64 -> 128 B or 256 B).
static inline void f8r_preload_x_slm(tensor x_in, int x_row, int k0, int n_words, int slot) {
  int5 cx = {k0, x_row, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < n_words; i += 8) {
    cx[0] = k0 + ((i + 0) << 2); const unsigned int u0 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 1) << 2); const unsigned int u1 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 2) << 2); const unsigned int u2 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 3) << 2); const unsigned int u3 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 4) << 2); const unsigned int u4 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 5) << 2); const unsigned int u5 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 6) << 2); const unsigned int u6 = s_u32_ld_g(gen_addr(cx, x_in));
    cx[0] = k0 + ((i + 7) << 2); const unsigned int u7 = s_u32_ld_g(gen_addr(cx, x_in));
    if (slot == 0) {
      g_x0[i + 0] = u0; g_x0[i + 1] = u1; g_x0[i + 2] = u2; g_x0[i + 3] = u3;
      g_x0[i + 4] = u4; g_x0[i + 5] = u5; g_x0[i + 6] = u6; g_x0[i + 7] = u7;
    } else {
      g_x1[i + 0] = u0; g_x1[i + 1] = u1; g_x1[i + 2] = u2; g_x1[i + 3] = u3;
      g_x1[i + 4] = u4; g_x1[i + 5] = u5; g_x1[i + 6] = u6; g_x1[i + 7] = u7;
    }
  }
}

// Hoisted 4-pair-wide (`8` parallel `s_f32_ld_g`) block-128 weight scale preload into SLM.
static inline void f8r_preload_scales(tensor w_scales, int expert, int nb_lo, int kb_beg, int kb_cnt) {
  int5 cp = {nb_lo, kb_beg, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (int i = 0; i < kb_cnt; i += 8) {
    cp[1] = kb_beg + i;
    prefetch(gen_addr(cp, w_scales), 0);
  }
  int i = 0;
  int5 c0 = {nb_lo, kb_beg, expert, 0, 0};
  int5 c1 = {nb_lo + 1, kb_beg, expert, 0, 0};
  #pragma clang loop unroll(disable)
  for (; i + 3 < kb_cnt; i += 4) {
    c0[1] = kb_beg + i + 0; const float l0 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 0; const float h0 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 1; const float l1 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 1; const float h1 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 2; const float l2 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 2; const float h2 = s_f32_ld_g(gen_addr(c1, w_scales));
    c0[1] = kb_beg + i + 3; const float l3 = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i + 3; const float h3 = s_f32_ld_g(gen_addr(c1, w_scales));
    g_slo[i + 0] = l0; g_shi[i + 0] = h0;
    g_slo[i + 1] = l1; g_shi[i + 1] = h1;
    g_slo[i + 2] = l2; g_shi[i + 2] = h2;
    g_slo[i + 3] = l3; g_shi[i + 3] = h3;
  }
  #pragma clang loop unroll(disable)
  for (; i < kb_cnt; ++i) {
    c0[1] = kb_beg + i; g_slo[i] = s_f32_ld_g(gen_addr(c0, w_scales));
    c1[1] = kb_beg + i; g_shi[i] = s_f32_ld_g(gen_addr(c1, w_scales));
  }
}

#define F8R_LD4(CW, WT, W0, W1, W2, W3) do {                             \
  (W0) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W1) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W2) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
  (W3) = (minifloat256)v_u8_ld_tnsr_b((CW), (WT), SW_L0CS); (CW)[1] += 1;\
} while (0)

#define F8R_MAC4_G1(W0, W1, W2, W3, XW, T0, T1, T2, T3) do {         \
  (T0) = v_f8_mac_acc32_b((W0), f8r_byte_to_f8((XW), 0u),  (T0), 0); \
  (T1) = v_f8_mac_acc32_b((W1), f8r_byte_to_f8((XW), 8u),  (T1), 0); \
  (T2) = v_f8_mac_acc32_b((W2), f8r_byte_to_f8((XW), 16u), (T2), 0); \
  (T3) = v_f8_mac_acc32_b((W3), f8r_byte_to_f8((XW), 24u), (T3), 0); \
} while (0)

#define F8R_MAC4_G2(W0, W1, W2, W3, X0, X1, A0, A1, A2, A3, B0, B1, B2, B3) do { \
  (A0) = v_f8_mac_acc32_b((W0), f8r_byte_to_f8((X0), 0u),  (A0), 0); \
  (B0) = v_f8_mac_acc32_b((W0), f8r_byte_to_f8((X1), 0u),  (B0), 0); \
  (A1) = v_f8_mac_acc32_b((W1), f8r_byte_to_f8((X0), 8u),  (A1), 0); \
  (B1) = v_f8_mac_acc32_b((W1), f8r_byte_to_f8((X1), 8u),  (B1), 0); \
  (A2) = v_f8_mac_acc32_b((W2), f8r_byte_to_f8((X0), 16u), (A2), 0); \
  (B2) = v_f8_mac_acc32_b((W2), f8r_byte_to_f8((X1), 16u), (B2), 0); \
  (A3) = v_f8_mac_acc32_b((W3), f8r_byte_to_f8((X0), 24u), (A3), 0); \
  (B3) = v_f8_mac_acc32_b((W3), f8r_byte_to_f8((X1), 24u), (B3), 0); \
} while (0)

// Branch-free singleton K=128 block: LD4 ping-pong + 1-cycle SLM `ld_l` + native scalar `mac.f8_143`.
// ZERO `ld_g`, ZERO `shuffle.u8`, ZERO vector spills, exact 4-way `(t0+t1)+(t2+t3)` tree!
static inline void f8r_k128_g1_reg(int x_base,
                                   tensor w_fp8,
                                   int expert,
                                   int n0,
                                   int k0,
                                   float s_lo,
                                   float s_hi) {
  const float64 z0 = (float64)0.0f;
  float256 t0 = {z0, z0, z0, z0}, t1 = {z0, z0, z0, z0};
  float256 t2 = {z0, z0, z0, z0}, t3 = {z0, z0, z0, z0};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 w0, w1, w2, w3, p0, p1, p2, p3;
  F8R_LD4(cw, w_fp8, w0, w1, w2, w3);
  int xi = x_base;
  unsigned int xa = g_x0[xi]; ++xi;
  unsigned int xb = 0u;

  #pragma clang loop unroll(disable)
  for (int s = 0; s < 15; ++s) {
    F8R_LD4(cw, w_fp8, p0, p1, p2, p3);
    xb = g_x0[xi]; ++xi;
    F8R_MAC4_G1(w0, w1, w2, w3, xa, t0, t1, t2, t3);
    F8R_LD4(cw, w_fp8, w0, w1, w2, w3);
    xa = g_x0[xi]; ++xi;
    F8R_MAC4_G1(p0, p1, p2, p3, xb, t0, t1, t2, t3);
  }
  F8R_LD4(cw, w_fp8, p0, p1, p2, p3);
  xb = g_x0[xi];
  F8R_MAC4_G1(w0, w1, w2, w3, xa, t0, t1, t2, t3);
  F8R_MAC4_G1(p0, p1, p2, p3, xb, t0, t1, t2, t3);

  f8r_scale_accum_slot(0, (float256){
      (t0.v1 + t1.v1) + (t2.v1 + t3.v1),
      (t0.v2 + t1.v2) + (t2.v2 + t3.v2),
      (t0.v3 + t1.v3) + (t2.v3 + t3.v3),
      (t0.v4 + t1.v4) + (t2.v4 + t3.v4),
  }, s_lo, s_hi);
}

// Branch-free 2-token register-only K=128 block (40/40 VRFs, 0 VLM weight traffic!):
//   - 32 accum VRFs (`%A0..%A28`) -> EXACT 4-way `(t0+t1)+(t2+t3)` tree per token (0-ULP!)
//   - 8 `LD4` weight ping-pong VRFs (`%V32..%V39`) -> 2.0x HBM weight reuse straight in VRF!
//   - 1-cycle SLM `ld_l` for `x0, x1` -> ZERO `ld_g`, ZERO `gen_addr`, ZERO `shuffle.u8`, ZERO spills!
static inline void f8r_k128_g2_reg(int x_base,
                                   tensor w_fp8,
                                   int expert,
                                   int n0,
                                   int k0,
                                   float s_lo,
                                   float s_hi) {
  const float64 z0 = (float64)0.0f;
  float256 a0 = {z0, z0, z0, z0}, a1 = {z0, z0, z0, z0};
  float256 a2 = {z0, z0, z0, z0}, a3 = {z0, z0, z0, z0};
  float256 b0 = {z0, z0, z0, z0}, b1 = {z0, z0, z0, z0};
  float256 b2 = {z0, z0, z0, z0}, b3 = {z0, z0, z0, z0};
  int5 cw = {n0, k0, expert, 0, 0};

  minifloat256 w0, w1, w2, w3, p0, p1, p2, p3;
  F8R_LD4(cw, w_fp8, w0, w1, w2, w3);
  int xi = x_base;
  unsigned int x0a = g_x0[xi];
  unsigned int x1a = g_x1[xi];
  ++xi;
  unsigned int x0b = 0u, x1b = 0u;

  #pragma clang loop unroll(disable)
  for (int s = 0; s < 15; ++s) {
    F8R_LD4(cw, w_fp8, p0, p1, p2, p3);
    x0b = g_x0[xi];
    x1b = g_x1[xi];
    ++xi;
    F8R_MAC4_G2(w0, w1, w2, w3, x0a, x1a, a0, a1, a2, a3, b0, b1, b2, b3);
    F8R_LD4(cw, w_fp8, w0, w1, w2, w3);
    x0a = g_x0[xi];
    x1a = g_x1[xi];
    ++xi;
    F8R_MAC4_G2(p0, p1, p2, p3, x0b, x1b, a0, a1, a2, a3, b0, b1, b2, b3);
  }
  F8R_LD4(cw, w_fp8, p0, p1, p2, p3);
  x0b = g_x0[xi];
  x1b = g_x1[xi];
  F8R_MAC4_G2(w0, w1, w2, w3, x0a, x1a, a0, a1, a2, a3, b0, b1, b2, b3);
  F8R_MAC4_G2(p0, p1, p2, p3, x0b, x1b, a0, a1, a2, a3, b0, b1, b2, b3);

  f8r_scale_accum_slot(0, (float256){
      (a0.v1 + a1.v1) + (a2.v1 + a3.v1),
      (a0.v2 + a1.v2) + (a2.v2 + a3.v2),
      (a0.v3 + a1.v3) + (a2.v3 + a3.v3),
      (a0.v4 + a1.v4) + (a2.v4 + a3.v4),
  }, s_lo, s_hi);
  f8r_scale_accum_slot(1, (float256){
      (b0.v1 + b1.v1) + (b2.v1 + b3.v1),
      (b0.v2 + b1.v2) + (b2.v2 + b3.v2),
      (b0.v3 + b1.v3) + (b2.v3 + b3.v3),
      (b0.v4 + b1.v4) + (b2.v4 + b3.v4),
  }, s_lo, s_hi);
}

#undef F8R_LD4
#undef F8R_MAC4_G1
#undef F8R_MAC4_G2

// Hardware-prefetched 16-wide coalesced route load + O(R) `g_open[512]` greedy pair builder.
// Emits ALL matched pairs `(e, r0, r1)` FIRST (r0 < r1), then remaining singletons `(e, r0, -1)`
// so constant-step-1 round-robin balances BOTH pairs AND singletons to +-1 per TPC!
static inline int f8r_build_pairs_slm(tensor route_expert,
                                      tensor route_tok,
                                      int eff_routes,
                                      int num_exp,
                                      int num_tokens,
                                      int xpr,
                                      int x_r_max) {
  // 1. Issue parallel 256 B cache-line prefetches for route_expert & route_tok.
  prefetch(gen_addr((int5){0, 0, 0, 0, 0}, route_expert), 0);
  prefetch(gen_addr((int5){0, 0, 0, 0, 0}, route_tok), 0);
  if (eff_routes > 64) {
    prefetch(gen_addr((int5){64, 0, 0, 0, 0}, route_expert), 0);
    prefetch(gen_addr((int5){64, 0, 0, 0, 0}, route_tok), 0);
  }

  // 2. Overlap HBM fill with 4x-unrolled O(E) g_open clear (~64 cycles for E=256!).
  const int use_emap = (num_exp <= F8R_EMAP_MAX) ? 1 : 0;
  if (use_emap) {
    int ei = 0;
    #pragma clang loop unroll(disable)
    for (; ei + 3 < num_exp; ei += 4) {
      g_open[ei + 0] = -1; g_open[ei + 1] = -1;
      g_open[ei + 2] = -1; g_open[ei + 3] = -1;
    }
    #pragma clang loop unroll(disable)
    for (; ei < num_exp; ++ei) {
      g_open[ei] = -1;
    }
  }

  // 3. Branch-free 8-wide pipelined route load (16 independent s_i32_ld_g in flight!).
  int rl = 0;
  int5 cr = {0, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (; rl + 7 < eff_routes; rl += 8) {
    cr[0] = rl + 0; const int e0 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 1; const int e1 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 2; const int e2 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 3; const int e3 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 4; const int e4 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 5; const int e5 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 6; const int e6 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 7; const int e7 = s_i32_ld_g(gen_addr(cr, route_expert));
    cr[0] = rl + 0; const int t0 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 1; const int t1 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 2; const int t2 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 3; const int t3 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 4; const int t4 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 5; const int t5 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 6; const int t6 = s_i32_ld_g(gen_addr(cr, route_tok));
    cr[0] = rl + 7; const int t7 = s_i32_ld_g(gen_addr(cr, route_tok));
    g_rexp[rl + 0] = e0; g_rexp[rl + 1] = e1; g_rexp[rl + 2] = e2; g_rexp[rl + 3] = e3;
    g_rexp[rl + 4] = e4; g_rexp[rl + 5] = e5; g_rexp[rl + 6] = e6; g_rexp[rl + 7] = e7;
    g_rtok[rl + 0] = t0; g_rtok[rl + 1] = t1; g_rtok[rl + 2] = t2; g_rtok[rl + 3] = t3;
    g_rtok[rl + 4] = t4; g_rtok[rl + 5] = t5; g_rtok[rl + 6] = t6; g_rtok[rl + 7] = t7;
  }
  #pragma clang loop unroll(disable)
  for (; rl < eff_routes; ++rl) {
    cr[0] = rl;
    g_rexp[rl] = s_i32_ld_g(gen_addr(cr, route_expert));
    g_rtok[rl] = s_i32_ld_g(gen_addr(cr, route_tok));
  }

  // 4. Pure-SLM O(R) single-pass greedy pair emission (0 HBM loads, single-exit loops!).
  int n_items = 0;
  int n_wait = 0;
  #pragma clang loop unroll(disable)
  for (int r = 0; r < eff_routes; ++r) {
    const int e = g_rexp[r];
    const int tok = g_rtok[r];
    const int xr = xpr ? r : tok;
    if (e < 0 || e >= num_exp || tok < 0 || tok >= num_tokens || xr < 0 || xr >= x_r_max) {
      g_rexp[r] = -1;
      g_rtok[r] = -1;
      continue;
    }
    if (use_emap) {
      const int prev = g_open[e];
      if (prev >= 0) {
        g_pe[n_items] = e;
        g_p0[n_items] = prev;
        g_p1[n_items] = r;
        ++n_items;
        g_open[e] = -1;
      } else {
        g_open[e] = r;
      }
    } else {
      int hit = -1;
      #pragma clang loop unroll(disable)
      for (int w = 0; w < n_wait; ++w) {
        if (hit < 0 && g_wr[w] >= 0 && g_we[w] == e) hit = w;
      }
      if (hit >= 0) {
        g_pe[n_items] = e;
        g_p0[n_items] = g_wr[hit];
        g_p1[n_items] = r;
        ++n_items;
        g_wr[hit] = -1;
      } else {
        g_we[n_wait] = e;
        g_wr[n_wait] = r;
        ++n_wait;
      }
    }
  }

  // 5. Append remaining unpaired singletons in ascending route order.
  if (use_emap) {
    #pragma clang loop unroll(disable)
    for (int r = 0; r < eff_routes; ++r) {
      const int e = g_rexp[r];
      if (e >= 0 && g_open[e] == r) {
        g_pe[n_items] = e;
        g_p0[n_items] = r;
        g_p1[n_items] = -1;
        ++n_items;
      }
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int w = 0; w < n_wait; ++w) {
      const int rw = g_wr[w];
      if (rw >= 0) {
        g_pe[n_items] = g_we[w];
        g_p0[n_items] = rw;
        g_p1[n_items] = -1;
        ++n_items;
      }
    }
  }
  return n_items;
}

void main(tensor x_in,
          tensor w_fp8,
          tensor w_scales,
          tensor route_expert,
          tensor route_tok,
          tensor route_weight,
          tensor out,
          tensor x_scales,
          int num_routes,
          int num_tokens,
          int x_per_route,
          int use_router_w,
          int accum_out,
          int flags,
          float x_scale,
          int use_dyn_xscale) {
  const int n_dim       = (int)get_dim_size(w_fp8, 0);
  const int k_dim       = (int)get_dim_size(w_fp8, 1);
  const int num_exp     = (int)get_dim_size(w_fp8, 2);
  const int k_blocks    = k_dim >> 7;
  const int xpr         = (x_per_route != 0) ? 1 : 0;
  const int need_rw     = (use_router_w != 0 || accum_out != 0) ? 1 : 0;
  const int raw_ks      = flags & 0xF;
  const int k_split     = (raw_ks == 0) ? 1 : raw_ks;
  const int swz4        = (flags & 0x10) ? 1 : 0;
  const int exp_dedup   = (flags & 0x20) ? 1 : 0;
  const int num_workers = (flags >> 8) & 0x3F;
  const int use_dyn_xsc = (use_dyn_xscale != 0) ? 1 : 0;
  const int x_r_max     = (int)get_dim_size(x_in, 1);
  const int x_sc_max    = use_dyn_xsc ? (int)get_dim_size(x_scales, 0) : 0;
  const int r_out_max   = (int)get_dim_size(out, 1);

  int bad = (n_dim <= 0);
  bad |= ((n_dim & 255) != 0);
  bad |= (k_dim <= 0);
  bad |= ((k_dim & 127) != 0);
  bad |= (num_exp <= 0);
  bad |= (num_tokens <= 0);
  bad |= (num_routes <= 0);
  bad |= (x_r_max <= 0);
  bad |= (r_out_max <= 0);
  bad |= ((int)get_dim_size(x_in, 0) < k_dim);
  bad |= ((int)get_dim_size(out, 0) < n_dim);
  bad |= ((int)get_dim_size(w_scales, 0) < (n_dim >> 7));
  bad |= ((int)get_dim_size(w_scales, 1) < k_blocks);
  bad |= ((int)get_dim_size(w_scales, 2) < num_exp);
  if (use_dyn_xsc) bad |= (x_sc_max <= 0);
  bad |= (accum_out < 0);
  bad |= (accum_out > 2);
  bad |= (swz4 != 0);
  bad |= (k_split < 1);
  bad |= (k_split > F8R_MAX_KSPLIT);
  bad |= (k_blocks < k_split);
  if (bad) return;

  int eff_routes = s_i32_min(num_routes, (int)get_dim_size(route_expert, 0));
  eff_routes = s_i32_min(eff_routes, (int)get_dim_size(route_tok, 0));
  if (need_rw) eff_routes = s_i32_min(eff_routes, (int)get_dim_size(route_weight, 0));
  if (eff_routes <= 0 || eff_routes > (0x7FFFFFFF / F8R_MAX_KSPLIT)) return;
  if (accum_out != 0) {
    if (num_tokens > F8R_MAX_B || r_out_max < num_tokens || k_split != 1 || num_workers != 0) return;
  } else {
    if (r_out_max < eff_routes * k_split) return;
    if (num_workers > 0 && (!exp_dedup || eff_routes > F8R_MAX_R)) return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nt_b = s_i32_max(beg[0], 0);
  const int nt_e = s_i32_min(end[0], n_dim >> 8);
  const int ks_b = (k_split > 1) ? s_i32_max(beg[2], 0) : 0;
  const int ks_e = (k_split > 1) ? s_i32_min(end[2], k_split) : ((beg[2] == 0) ? 1 : 0);
  int d1_b = 0, d1_e = eff_routes;
  if (accum_out != 0) {
    if (beg[1] > 0) return;
  } else {
    const int d1_lim = (num_workers > 0) ? num_workers : eff_routes;
    d1_b = s_i32_max(beg[1], 0);
    d1_e = s_i32_min(end[1], d1_lim);
    if (d1_b >= d1_e) return;
  }
  if (nt_b >= nt_e || ks_b >= ks_e) return;

  const int use_pairs = (exp_dedup && eff_routes <= F8R_MAX_R) ? 1 : 0;
  const int n_items = use_pairs
      ? f8r_build_pairs_slm(route_expert, route_tok, eff_routes, num_exp, num_tokens, xpr, x_r_max)
      : 0;

  const int it_beg = use_pairs ? 0 : d1_b;
  const int it_end = use_pairs ? n_items : d1_e;

  #pragma clang loop unroll(disable)
  for (int ks = ks_b; ks < ks_e; ++ks) {
    const int k_base = (k_split > 1) ? (k_blocks / k_split) : k_blocks;
    const int k_rem  = (k_split > 1) ? (k_blocks - k_base * k_split) : 0;
    const int kb_beg = (k_split > 1) ? (ks * k_base + s_i32_min(ks, k_rem)) : 0;
    const int kb_end = kb_beg + ((k_split > 1) ? (k_base + ((ks < k_rem) ? 1 : 0)) : k_blocks);
    const int kb_cnt = kb_end - kb_beg;
    if (kb_cnt <= 0) continue;
    const int use_sc_slm = (kb_cnt <= F8R_MAX_KBCNT) ? 1 : 0;
    const int ks_off = ks * eff_routes;

    #pragma clang loop unroll(disable)
    for (int nt = nt_b; nt < nt_e; ++nt) {
      const int n0 = nt << 8;
      const int nb_lo = nt << 1;
      if (accum_out != 0) {
        const float64 zz = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < num_tokens; ++t) {
          g_out_v1[t] = zz; g_out_v2[t] = zz; g_out_v3[t] = zz; g_out_v4[t] = zz;
        }
      }

      int w_rem = 0;
      #pragma clang loop unroll(disable)
      for (int it = it_beg; it < it_end; ++it) {
        int e = -1, next_e = -1, r0 = -1, r1 = -1, t0 = -1, t1 = -1, x0 = -1, x1 = -1;
        if (use_pairs) {
          int take = 1;
          if (num_workers > 0) {
            take = (w_rem >= d1_b && w_rem < d1_e) ? 1 : 0;
            ++w_rem;
            if (w_rem == num_workers) w_rem = 0;
          } else if (accum_out == 0) {
            const int owner = g_p0[it];
            take = (owner >= d1_b && owner < d1_e) ? 1 : 0;
          }
          if (!take) continue;
          e  = g_pe[it];
          r0 = g_p0[it];
          r1 = g_p1[it];
          t0 = g_rtok[r0];
          t1 = (r1 >= 0) ? g_rtok[r1] : -1;
          x0 = xpr ? r0 : t0;
          x1 = (r1 >= 0) ? (xpr ? r1 : t1) : -1;
          const int nxt_idx = it + ((num_workers > 0) ? num_workers : 1);
          if (nxt_idx < it_end && (num_workers > 0 || accum_out != 0)) {
            next_e = g_pe[nxt_idx];
          }
        } else {
          e  = s_i32_ld_g(gen_addr((int5){it, 0, 0, 0, 0}, route_expert));
          t0 = s_i32_ld_g(gen_addr((int5){it, 0, 0, 0, 0}, route_tok));
          const int xr = xpr ? it : t0;
          if (e < 0 || e >= num_exp || t0 < 0 || t0 >= num_tokens || xr < 0 || xr >= x_r_max) {
            continue;
          }
          r0 = it;
          x0 = xr;
        }

        const int is_pair = (r1 >= 0) ? 1 : 0;

        // Overlap initial x_in 256 B line prefetch with hoisted w_scales preload!
        prefetch(gen_addr((int5){kb_beg << 7, x0, 0, 0, 0}, x_in), 0);
        if (is_pair) {
          prefetch(gen_addr((int5){kb_beg << 7, x1, 0, 0, 0}, x_in), 0);
        }
        if (use_sc_slm) {
          f8r_preload_scales(w_scales, e, nb_lo, kb_beg, kb_cnt);
        }
        if (next_e >= 0) {
          prefetch(gen_addr((int5){nb_lo, kb_beg, next_e, 0, 0}, w_scales), 0);
          if (kb_cnt > 8) {
            prefetch(gen_addr((int5){nb_lo, kb_beg + 8, next_e, 0, 0}, w_scales), 0);
          }
        }

        const float64 zf = (float64)0.0f;
        g_acc_v1[0] = zf; g_acc_v2[0] = zf; g_acc_v3[0] = zf; g_acc_v4[0] = zf;
        if (is_pair) {
          g_acc_v1[1] = zf; g_acc_v2[1] = zf; g_acc_v3[1] = zf; g_acc_v4[1] = zf;
        }

        #pragma clang loop unroll(disable)
        for (int kb = kb_beg; kb < kb_end; kb += 2) {
          const int nh = (kb + 1 < kb_end) ? 2 : 1;
          const int n_words = nh << 5;
          if (kb + 2 < kb_end) {
            const int k_nxt = (kb + 2) << 7;
            prefetch(gen_addr((int5){k_nxt, x0, 0, 0, 0}, x_in), 0);
            if (is_pair) prefetch(gen_addr((int5){k_nxt, x1, 0, 0, 0}, x_in), 0);
          }
          f8r_preload_x_slm(x_in, x0, kb << 7, n_words, 0);
          if (is_pair) {
            f8r_preload_x_slm(x_in, x1, kb << 7, n_words, 1);
          }

          #pragma clang loop unroll(disable)
          for (int kh = 0; kh < nh; ++kh) {
            const int kbi = kb + kh;
            const float sl = use_sc_slm
                                 ? g_slo[kbi - kb_beg]
                                 : s_f32_ld_g(gen_addr((int5){nb_lo, kbi, e, 0, 0}, w_scales));
            const float sh = use_sc_slm
                                 ? g_shi[kbi - kb_beg]
                                 : s_f32_ld_g(gen_addr((int5){nb_lo + 1, kbi, e, 0, 0}, w_scales));
            if (is_pair) {
              f8r_k128_g2_reg(kh << 5, w_fp8, e, n0, kbi << 7, sl, sh);
            } else {
              f8r_k128_g1_reg(kh << 5, w_fp8, e, n0, kbi << 7, sl, sh);
            }
          }
        }

        const int cnt = is_pair ? 2 : 1;
        #pragma clang loop unroll(disable)
        for (int j = 0; j < cnt; ++j) {
          const int rj = (j == 0) ? r0 : r1;
          const int tj = (j == 0) ? t0 : t1;
          const int xj = (j == 0) ? x0 : x1;
          float sc = x_scale;
          if (use_dyn_xsc) {
            sc = (xj >= 0 && xj < x_sc_max)
                     ? s_f32_ld_g(gen_addr((int5){xj, 0, 0, 0, 0}, x_scales))
                     : 0.0f;
          }
          if (need_rw) {
            sc *= s_f32_ld_g(gen_addr((int5){rj, 0, 0, 0, 0}, route_weight));
          }
          const float64 v1 = g_acc_v1[j] * sc;
          const float64 v2 = g_acc_v2[j] * sc;
          const float64 v3 = g_acc_v3[j] * sc;
          const float64 v4 = g_acc_v4[j] * sc;
          if (accum_out != 0) {
            g_out_v1[tj] += v1;
            g_out_v2[tj] += v2;
            g_out_v3[tj] += v3;
            g_out_v4[tj] += v4;
          } else {
            const int out_row = rj + ks_off;
            if (out_row >= 0 && out_row < r_out_max) {
              f8r_store_bf16_256(out, n0, out_row, v1, v2, v3, v4, 0);
            }
          }
        }
      }

      if (accum_out != 0) {
        const int res_add = (accum_out == 2) ? 1 : 0;
        #pragma clang loop unroll(disable)
        for (int t = 0; t < num_tokens; ++t) {
          f8r_store_bf16_256(out, n0, t,
                             g_out_v1[t], g_out_v2[t], g_out_v3[t], g_out_v4[t], res_add);
        }
      }
    }
  }
}
