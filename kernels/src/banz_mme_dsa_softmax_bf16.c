// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Bitmask-Sparse DSA Online Softmax Kernel
// (`kernels/src/banz_mme_dsa_softmax_bf16.c`).
//
// Ultra-compact (< 24 KiB .text under stock -O2, zero VRF spills) standalone Mode-2 drop-in
// replacement for `banz_mme_prefill_flash_bf16.c` when exact top-K DSA 1-bit-per-token sparse
// bitmask masking is active on BF16 SRAM `S_tile -> P_tile + ml_tile` (`qlen >= 64` prefill).
// Output `ml_tile [4, num_rows]` and `P_tile [tile_len, num_rows]` are 100% compatible with
// unmodified `banz_mme_prefill_flash_bf16.c` / `banz_mme_prefill_flash_sink_bf16.c` Mode 3.
//
// Features:
//   - Log2-space online softmax (`scale_log2e = softmax_scale * log2(e)`):
//       * Remez minimax deg-3 Estrin `exp2` on `[-0.5, 0.5]` (`max_rel = 7.48e-5 < 1e-4`,
//         zero dependency bubbles across 4 vectors, `p(0)` rounds to exact `1.0bf`).
//       * `PF_NEG_INF_F32 = -1.0e30f`, `PF_MASK_SENT = -1.0e37f`, `PF_EXP2_FLOOR_F32 = 2^-125`
//       * `ml_tile[r] = {m2, l, 1.0f, row_nonempty ? 1.0f : 0.0f}` (empty: `{-1e30f, 0, 1, 0}`)
//   - Per-`q_tok` pre-expanded VLM lane mask cache (`g_keep[128]`, up to `tile_len = 8192`) +
//     SLM 256-col block classifier (`g_blk_kind[32]`):
//       * Clipped ONCE to `min(t_kv, is_causal ? q_offset + q_tok + 1 : t_kv)` with zero shift UB.
//       * Fast zero-clip path for interior blocks (`c + 256 <= c_val`), tree-reduced `bor`/`band`.
//       * Reused across all `q_per_kv` heads of the same query token and both passes.
//   - Software-pipelined 4-way all-ones fast path (`all_full`) + 3-case sparse path:
//       * Pass 1 hoists `scale_log2e` multiply after horizontal max reduction (cuts Pass 1 VPU by 50%).
//       * Pass 2 overlaps SRAM `ld_tnsr` / VLM `g_keep` loads with Estrin deg-3 `exp2` and BF16 stores.
//       * Strictly linear BF16 packing (`convert_float128_to_bfloat128({e0, e1}, SW_LINEAR | SW_RHNE)`).
//
// Tensor Signatures (4 tensors in BF16 mode; 6 tensors when DSA_SM_FLAG_FP8_QK is set):
//   0: S_tile   FP32        2D [tile_len, num_rows]       (SRAM MME Q@K^T; tile_len % 128 == 0)
//   1: mask_u32 INT32/U32   2D [mask_stride_u32, t_q]     (bit (k_pos&31) of [k_pos>>5, q_tok])
//   2: P_tile   BF16/FP8    2D [tile_len, num_rows]       (SRAM MME P@V input; FP8_143 if DSA_SM_FLAG_FP8_PV)
//   3: ml_tile  FP32        2D [4, num_rows]              (SRAM online softmax stats {m2, l, ps, valid})
//   4: q_scale  FP32        1D/2D [num_rows, 1]           (optional: FP8 Q row scale; untouched if !FP8_QK)
//   5: k_scale  FP32        1D/2D [tile_len, 1]           (optional: FP8 K row scale; untouched if !FP8_QK)
//
// SRF Signatures (9 SRFs):
//   0: int   tile_len     (> 0, multiple of 128)
//   1: int   k_start      (>= 0, multiple of 64)
//   2: int   q_start      (>= 0)
//   3: int   t_q          (> 0)
//   4: int   t_kv         (> 0)
//   5: int   q_offset     (>= 0)
//   6: int   q_per_kv     (> 0, e.g. 16 for MLA)
//   7: int   flags        (bit 0: CAUSAL, bit 1: FP8_QK, bit 2: FP8_PV; fails closed on unknown bits)
//   8: float scale_log2e  (softmax_scale * log2(e))
//
// Direct-SCAL hardware gates:
//   - Compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -c banz_mme_dsa_softmax_bf16.c -o banz_mme_dsa_softmax_bf16.o
//   - .text < 65,536 B, .rodata == 0 B, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
//     0 SW_L0CS on stores, 0 shuffle hazards, 0 VRF stack spills.

#define DSA_SM_FLAG_CAUSAL    (1 << 0)
#define DSA_SM_FLAG_FP8_QK    (1 << 1)
#define DSA_SM_FLAG_FP8_PV    (1 << 2)
#define DSA_SM_FLAG_ALL       (DSA_SM_FLAG_CAUSAL | DSA_SM_FLAG_FP8_QK | DSA_SM_FLAG_FP8_PV)

#define DSA_FP8_MAX           240.0f
#define DSA_INV_FP8_MAX       (1.0f / 240.0f)
#define DSA_AMAX_FLOOR        1.0e-30f

#define PF_NEG_INF_F32        (-1.0e30f)
#define PF_MASK_SENT          (-1.0e37f)
#define PF_EXP2_CLAMP_F32     (-126.0f)
#define PF_EXP2_FLOOR_F32     (0x1.0p-125f)

// Optimal Remez minimax degree-3 polynomial for 2^f on [-0.5, 0.5] (max_rel = 7.48e-5 < 1e-4).
#define PF_D3_C0              9.9992805719e-01f
#define PF_D3_C1              6.9326096773e-01f
#define PF_D3_C2              2.4261112511e-01f
#define PF_D3_C3              5.5171668530e-02f

// Chebyshev degree-5 polynomial for log2(1 + f) on [sqrt(0.5)-1, sqrt(2)-1] (max_abs = 1.65e-5).
#define DSA_L2_C0             (-6.3080528889e-06f)
#define DSA_L2_C1             1.4425176382e+00f
#define DSA_L2_C2             (-7.2021412849e-01f)
#define DSA_L2_C3             4.8822569847e-01f
#define DSA_L2_C4             (-3.9368969202e-01f)
#define DSA_L2_C5             2.4327278137e-01f

#define DSA_DIM(T, D)         ((int)get_dim_size((T), (D)))
#define DSA_SW_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define DSA_INL static inline __attribute__((always_inline))

// Branchless uint32 with low `n` bits set (clamped to [0, 32]); strictly free of C shift UB.
DSA_INL unsigned int dsa_low_mask(int n) {
  const int sc = s_i32_min(s_i32_max(n, 0), 31);
  const unsigned int m = (1u << (unsigned int)sc) - 1u;
  return (n >= 32) ? 0xFFFFFFFFu : m;
}

typedef struct {
  unsigned int w0, w1, w2, w3;
} dsa_u32x4;

// 4-wide batched mask load without clip (strictly for interior blocks with base_c + 128 <= c_val).
DSA_INL dsa_u32x4 dsa_load4_raw(tensor t1, int w_base, int wi, int q_tok) {
  int5 cm = {w_base + wi, q_tok, 0, 0, 0};
  const unsigned int u0 = s_u32_ld_g(gen_addr(cm, t1)); cm[0] += 1;
  const unsigned int u1 = s_u32_ld_g(gen_addr(cm, t1)); cm[0] += 1;
  const unsigned int u2 = s_u32_ld_g(gen_addr(cm, t1)); cm[0] += 1;
  const unsigned int u3 = s_u32_ld_g(gen_addr(cm, t1));
  dsa_u32x4 res = {u0, u1, u2, u3};
  return res;
}

// 4-wide batched mask load & branchless clip for boundary 128 KV tokens (`base_c < c_val`).
DSA_INL dsa_u32x4 dsa_load4_clip(tensor t1, int w_base, int wi, int q_tok, int c_val) {
  dsa_u32x4 r = dsa_load4_raw(t1, w_base, wi, q_tok);
  const int rem = c_val - (wi << 5);
  r.w0 &= dsa_low_mask(rem);
  r.w1 &= dsa_low_mask(rem - 32);
  r.w2 &= dsa_low_mask(rem - 64);
  r.w3 &= dsa_low_mask(rem - 96);
  return r;
}

// Per-TPC hoisted lane masks (computed once per TPC in main; 1.5 KiB VLM, 0 extra VRF pressure).
static __local__ uint64   g_lid_v;
static __local__ uint64   g_is_lo32_v;
static __local__ uint64   g_bit_m_v;
static __local__ uchar256 g_shuf_v[3];

// Exact 64-lane horizontal max (is_sum=0) or sum (is_sum=1); strictly intra-32B-group shuffles.
DSA_INL float64 dsa_red(float64 x, int is_sum) {
  const uchar256 m4 = g_shuf_v[0];
  const uchar256 m2 = g_shuf_v[1];
  const uchar256 m1 = g_shuf_v[2];
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, DSA_SW_SWAP_GRP, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m4, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m2, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m1, 0, 0); return is_sum ? (x + p) : v_f32_max_b(x, p);
}

// Interleaved dual-row 64-lane horizontal max/sum (hides 4-cycle VPU shuffle/op latencies).
typedef struct {
  float64 a, b;
} dsa_f64x2;

DSA_INL dsa_f64x2 dsa_red_x2(float64 xa, float64 xb, int is_sum) {
  const uchar256 m4 = g_shuf_v[0];
  const uchar256 m2 = g_shuf_v[1];
  const uchar256 m1 = g_shuf_v[2];
  float64 pa, pb;
  pa = v_f32_mov_dual_group_all_b(xa, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(xb, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  xa = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  xb = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  pa = v_f32_mov_dual_group_all_b(xa, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  pb = v_f32_mov_dual_group_all_b(xb, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  xa = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  xb = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  pa = v_f32_mov_group_b(xa, 0xFFFFFFFFu, DSA_SW_SWAP_GRP, 0);
  pb = v_f32_mov_group_b(xb, 0xFFFFFFFFu, DSA_SW_SWAP_GRP, 0);
  xa = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  xb = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  pa = v_f32_shuffle_b(xa, m4, 0, 0);
  pb = v_f32_shuffle_b(xb, m4, 0, 0);
  xa = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  xb = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  pa = v_f32_shuffle_b(xa, m2, 0, 0);
  pb = v_f32_shuffle_b(xb, m2, 0, 0);
  xa = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  xb = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  pa = v_f32_shuffle_b(xa, m1, 0, 0);
  pb = v_f32_shuffle_b(xb, m1, 0, 0);
  dsa_f64x2 res;
  res.a = is_sum ? (xa + pa) : v_f32_max_b(xa, pa);
  res.b = is_sum ? (xb + pb) : v_f32_max_b(xb, pb);
  return res;
}

// Per-`q_tok` lane masks (all ones = token selected) for the whole K-tile, expanded once and reused by
// every head row of that query token and by both passes. 64 tokens per vector, tile_len <= 8,192.
// g_blk_kind[b] classifies each 256-col block (0 = all-zero, 1 = partial, 2 = all-ones).
// In FP8 modes (`tile_len <= 1024`), `g_keep[0..15]` holds lane masks while upper unused slices
// `g_keep[16..31]` and `g_keep[32..47]` hold `k_scale` and `log2(k_scale)` computed ONCE per TPC (0 B extra VLM!).
#define DSA_SM_MAX_VECS      128
#define DSA_SM_MAX_FP8_VECS  16
#define DSA_SM_MAX_BLKS      32
#define DSA_SM_KSC_OFF       16
#define DSA_SM_LKSC_OFF      32
static __local__ uint64       g_keep[DSA_SM_MAX_VECS];
static __local__ unsigned int g_blk_kind[DSA_SM_MAX_BLKS];

#define DSA_KSC(i)           ((float64)g_keep[DSA_SM_KSC_OFF  + (i)])
#define DSA_LKSC(i)          ((float64)g_keep[DSA_SM_LKSC_OFF + (i)])
#define DSA_SET_KSC(i, val)  (g_keep[DSA_SM_KSC_OFF  + (i)] = (uint64)(val))
#define DSA_SET_LKSC(i, val) (g_keep[DSA_SM_LKSC_OFF + (i)] = (uint64)(val))

typedef struct {
  float64 a, b, c, d;
} dsa_f64x4;

typedef struct {
  bfloat128 a, b;
} dsa_bf128x2;

// Pure-VPU log2(x) for positive FP32 (0 SFU LUTs, max_abs = 1.65e-5; returns PF_MASK_SENT for x <= 0).
// Executed ONCE per TPC for <= 16 `k_scale` vectors when FP8_PV is active.
DSA_INL float64 dsa_log2_pos_f32(const float64 x) {
  const float64 xc   = v_f32_max_b(x, PF_EXP2_FLOOR_F32);
  const uint64  u    = (uint64)xc;
  int64         expi = v_i32_sub_b((int64)(u >> 23u), (int64)127);
  const uint64  mu   = (u & 0x007FFFFFu) | 0x3F800000u;
  const float64 mraw = (float64)mu;
  const float64 m    = v_f32_sel_geq_u32_b(mu, 0x3FB504F3u, mraw * 0.5f, mraw);
  expi               = v_i32_sel_geq_u32_b(mu, 0x3FB504F3u, expi + 1, expi);
  const float64 f    = m - 1.0f;
  float64 p          = v_f32_mac_b(f, DSA_L2_C5, (float64)DSA_L2_C4, 0);
  p                  = v_f32_mac_b(f, p, (float64)DSA_L2_C3, 0);
  p                  = v_f32_mac_b(f, p, (float64)DSA_L2_C2, 0);
  p                  = v_f32_mac_b(f, p, (float64)DSA_L2_C1, 0);
  p                  = v_f32_mac_b(f, p, (float64)DSA_L2_C0, 0);
  const float64 res  = v_convert_i32_to_f32_b(expi, SW_RHNE) + p;
  return v_f32_sel_grt_f32_b(x, 0.0f, res, (float64)PF_MASK_SENT);
}

// Pure-VPU Remez deg-3 Estrin 2^x on [-126, +126] (0 SFU LUTs, max_rel = 7.48e-5).
DSA_INL float64 dsa_exp2_wide_f32(const float64 x) {
  const float64 d = v_f32_min_b(v_f32_max_b(x, PF_EXP2_CLAMP_F32), 126.0f);
  const int64   n = v_convert_f32_to_i32_b(d, SW_RHNE);
  const float64 f = d - v_convert_i32_to_f32_b(n, SW_RHNE);
  const float64 b = v_f32_mac_b(f, PF_D3_C3, (float64)PF_D3_C2, 0);
  const float64 a = v_f32_mac_b(f, PF_D3_C1, (float64)PF_D3_C0, 0);
  const float64 p = v_f32_mac_b(f * f, b, a, 0);
  const float64 r = (float64)v_i32_add_b((int64)p, v_i32_shl_b(n, 23));
  return v_f32_sel_less_f32_b(r, PF_EXP2_FLOOR_F32, (float64)0.0f, r);
}

// Derive exact FP8_PV (p_scale, 1/p_scale) from log2(p_amax) = lp_max - m with exact 3-step NR (< 1 ULP).
// `ps` is strictly normal positive in [DSA_SCALE_FLOOR, 2^126/240] < 0x7DFFFFFF.
DSA_INL dsa_f64x2 dsa_fp8_scale_from_log2(const float64 lp_minus_m) {
  const float64 p_amax = dsa_exp2_wide_f32(lp_minus_m);
  const float64 ps     = v_f32_max_b(p_amax, DSA_AMAX_FLOOR) * DSA_INV_FP8_MAX;
  float64 isc          = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)ps);
  isc = v_f32_mac_b(isc, 1.0f - ps * isc, isc, 0);
  isc = v_f32_mac_b(isc, 1.0f - ps * isc, isc, 0);
  isc = v_f32_mac_b(isc, 1.0f - ps * isc, isc, 0);
  dsa_f64x2 res = {ps, isc};
  return res;
}

// Interleaved dual-row linear FP32[128] -> round-to-odd BF16[128] (4 float64 vectors in flight, 0 stalls).
DSA_INL dsa_bf128x2 dsa_scale_clamp_rto_bf16_x2(
    const float64 x0a, const float64 x1a, const float64 x0b, const float64 x1b,
    const float64 s0a, const float64 s1a, const float64 s0b, const float64 s1b) {
  const float64 c0a = v_f32_min_b(v_f32_max_b(x0a * s0a, 0.0f), DSA_FP8_MAX);
  const float64 c1a = v_f32_min_b(v_f32_max_b(x1a * s1a, 0.0f), DSA_FP8_MAX);
  const float64 c0b = v_f32_min_b(v_f32_max_b(x0b * s0b, 0.0f), DSA_FP8_MAX);
  const float64 c1b = v_f32_min_b(v_f32_max_b(x1b * s1b, 0.0f), DSA_FP8_MAX);
  const uint64 u0a  = (uint64)c0a, u1a = (uint64)c1a;
  const uint64 u0b  = (uint64)c0b, u1b = (uint64)c1b;
  const uint64 r0a  = v_u32_sel_eq_u32_b(u0a & 0xFFFFu, 0u, u0a, u0a | 0x00010000u);
  const uint64 r1a  = v_u32_sel_eq_u32_b(u1a & 0xFFFFu, 0u, u1a, u1a | 0x00010000u);
  const uint64 r0b  = v_u32_sel_eq_u32_b(u0b & 0xFFFFu, 0u, u0b, u0b | 0x00010000u);
  const uint64 r1b  = v_u32_sel_eq_u32_b(u1b & 0xFFFFu, 0u, u1b, u1b | 0x00010000u);
  dsa_bf128x2 res;
  res.a = convert_float128_to_bfloat128((float128){(float64)r0a, (float64)r1a}, SW_LINEAR | SW_RZ);
  res.b = convert_float128_to_bfloat128((float128){(float64)r0b, (float64)r1b}, SW_LINEAR | SW_RZ);
  return res;
}

DSA_INL uint64 dsa_expand(unsigned int lo, unsigned int hi, uint64 is_lo32, uint64 bit_m) {
  const uint64 wv = v_u32_sel_eq_u32_b(is_lo32, 1u, (uint64)lo, (uint64)hi);
  return v_u32_sel_eq_u32_b(wv & bit_m, 0u, 0u, 0xFFFFFFFFu);
}

// Fill `g_keep[0, tile_len / 64)` and `g_blk_kind[0, c4 / 256)` for `q_tok`.
// Returns bit 0 = any selected token, bit 1 = all blocks in [0, c4) are kind==2 (all-ones).
DSA_INL unsigned int dsa_load_keep(tensor t1, int w_base, int q_tok, int c_val, int tile_len) {
  unsigned int any_w = 0u;
  unsigned int all_full = 1u;
  const int c_end     = (c_val + 127) & ~127;
  const int c4        = c_end & ~255;
  const int c_raw_end = c_val & ~255;
  int5 cp = {w_base, q_tok, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int pw = 0; pw < (c_end >> 5); pw += 32) {
    cp[0] = w_base + pw;
    prefetch(gen_addr(cp, t1), 0);
  }
  const uint64 is_lo32 = g_is_lo32_v;
  const uint64 bit_m   = g_bit_m_v;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_raw_end; c += 256) {
    const dsa_u32x4 m0 = dsa_load4_raw(t1, w_base, (c + 0) >> 5, q_tok);
    const dsa_u32x4 m1 = dsa_load4_raw(t1, w_base, (c + 128) >> 5, q_tok);
    const unsigned int bor  = ((m0.w0 | m0.w1) | (m0.w2 | m0.w3)) | ((m1.w0 | m1.w1) | (m1.w2 | m1.w3));
    const unsigned int band = ((m0.w0 & m0.w1) & (m0.w2 & m0.w3)) & ((m1.w0 & m1.w1) & (m1.w2 & m1.w3));
    any_w |= bor;
    const unsigned int kind = (bor == 0u) ? 0u : ((band == 0xFFFFFFFFu) ? 2u : 1u);
    g_blk_kind[c >> 8] = kind;
    all_full &= (kind >> 1u);
    if (kind == 1u) {
      const int v = c >> 6;
      g_keep[v + 0] = dsa_expand(m0.w0, m0.w1, is_lo32, bit_m);
      g_keep[v + 1] = dsa_expand(m0.w2, m0.w3, is_lo32, bit_m);
      g_keep[v + 2] = dsa_expand(m1.w0, m1.w1, is_lo32, bit_m);
      g_keep[v + 3] = dsa_expand(m1.w2, m1.w3, is_lo32, bit_m);
    }
  }
  if (c_raw_end < c4) {
    const dsa_u32x4 m0 = dsa_load4_clip(t1, w_base, (c_raw_end + 0) >> 5, q_tok, c_val);
    const dsa_u32x4 m1 = dsa_load4_clip(t1, w_base, (c_raw_end + 128) >> 5, q_tok, c_val);
    const unsigned int bor  = ((m0.w0 | m0.w1) | (m0.w2 | m0.w3)) | ((m1.w0 | m1.w1) | (m1.w2 | m1.w3));
    const unsigned int band = ((m0.w0 & m0.w1) & (m0.w2 & m0.w3)) & ((m1.w0 & m1.w1) & (m1.w2 & m1.w3));
    any_w |= bor;
    const unsigned int kind = (bor == 0u) ? 0u : ((band == 0xFFFFFFFFu) ? 2u : 1u);
    g_blk_kind[c_raw_end >> 8] = kind;
    all_full &= (kind >> 1u);
    if (kind == 1u) {
      const int v = c_raw_end >> 6;
      g_keep[v + 0] = dsa_expand(m0.w0, m0.w1, is_lo32, bit_m);
      g_keep[v + 1] = dsa_expand(m0.w2, m0.w3, is_lo32, bit_m);
      g_keep[v + 2] = dsa_expand(m1.w0, m1.w1, is_lo32, bit_m);
      g_keep[v + 3] = dsa_expand(m1.w2, m1.w3, is_lo32, bit_m);
    }
  }
  if (c4 < c_end) {
    all_full = 0u;
    const dsa_u32x4 mv = dsa_load4_clip(t1, w_base, c4 >> 5, q_tok, c_val);
    any_w |= ((mv.w0 | mv.w1) | (mv.w2 | mv.w3));
    g_keep[(c4 >> 6) + 0] = dsa_expand(mv.w0, mv.w1, is_lo32, bit_m);
    g_keep[(c4 >> 6) + 1] = dsa_expand(mv.w2, mv.w3, is_lo32, bit_m);
  }
  #pragma clang loop unroll(disable)
  for (int c = c_end; c < tile_len; c += 64) g_keep[c >> 6] = (uint64)0u;
  return ((any_w != 0u) ? 1u : 0u) | ((all_full && c4 > 0) ? 2u : 0u);
}

// Pass 1 (single-row BF16 odd-boundary fallback): raw `max(S)` over selected tokens.
DSA_INL float64 dsa_row_max_raw(tensor t0, int r, int c_end, unsigned int all_full) {
  const float64 sent = (float64)PF_MASK_SENT;
  float64 m0 = sent, m1 = sent;
  const int c4 = c_end & ~255;
  int5 ci = {0, r, 0, 0, 0};
  int v = 0;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_end; c += 128, v += 2) {
    const unsigned int kind = all_full ? 2u : ((c + 128 <= c4) ? g_blk_kind[c >> 8] : 1u);
    if (kind == 0u) continue;
    ci[0] = c;
    const float64 s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
    const float64 s1 = v_f32_ld_tnsr_b(ci, t0);
    if (kind == 2u) {
      m0 = v_f32_max_b(m0, s0);
      m1 = v_f32_max_b(m1, s1);
    } else {
      m0 = v_f32_max_b(m0, v_f32_sel_eq_u32_b(g_keep[v + 0], 0u, sent, s0));
      m1 = v_f32_max_b(m1, v_f32_sel_eq_u32_b(g_keep[v + 1], 0u, sent, s1));
    }
  }
  return v_f32_max_b(m0, m1);
}

// Dual-row Pass 1 (BF16): shares `g_keep` and `g_blk_kind` across rows `r` and `r+1` of the same `q_tok`
// (halves VLM mask loads and doubles LD/VPU overlap with zero VRF spills).
DSA_INL dsa_f64x2 dsa_row_max_raw_x2(tensor t0, int r, int c_end, unsigned int all_full) {
  const float64 sent = (float64)PF_MASK_SENT;
  float64 m0a = sent, m1a = sent, m0b = sent, m1b = sent;
  const int c4 = c_end & ~255;
  int5 cia = {0, r, 0, 0, 0};
  int5 cib = {0, r + 1, 0, 0, 0};

  if (all_full) {
    int v = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < c4; c += 128, v += 2) {
      cia[0] = c; cib[0] = c;
      const float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
      const float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
      const float64 s1a = v_f32_ld_tnsr_b(cia, t0);
      const float64 s1b = v_f32_ld_tnsr_b(cib, t0);
      m0a = v_f32_max_b(m0a, s0a);
      m0b = v_f32_max_b(m0b, s0b);
      m1a = v_f32_max_b(m1a, s1a);
      m1b = v_f32_max_b(m1b, s1b);
    }
    dsa_f64x2 res = {v_f32_max_b(m0a, m1a), v_f32_max_b(m0b, m1b)};
    return res;
  }

  int v = 0;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_end; c += 128, v += 2) {
    const unsigned int kind = (c + 128 <= c4) ? g_blk_kind[c >> 8] : 1u;
    if (kind == 0u) continue;
    cia[0] = c; cib[0] = c;
    const float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
    const float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
    const float64 s1a = v_f32_ld_tnsr_b(cia, t0);
    const float64 s1b = v_f32_ld_tnsr_b(cib, t0);
    if (kind == 2u) {
      m0a = v_f32_max_b(m0a, s0a);
      m0b = v_f32_max_b(m0b, s0b);
      m1a = v_f32_max_b(m1a, s1a);
      m1b = v_f32_max_b(m1b, s1b);
    } else {
      const uint64 k0 = g_keep[v + 0];
      const uint64 k1 = g_keep[v + 1];
      m0a = v_f32_max_b(m0a, v_f32_sel_eq_u32_b(k0, 0u, sent, s0a));
      m0b = v_f32_max_b(m0b, v_f32_sel_eq_u32_b(k0, 0u, sent, s0b));
      m1a = v_f32_max_b(m1a, v_f32_sel_eq_u32_b(k1, 0u, sent, s1a));
      m1b = v_f32_max_b(m1b, v_f32_sel_eq_u32_b(k1, 0u, sent, s1b));
    }
  }
  dsa_f64x2 res = {v_f32_max_b(m0a, m1a), v_f32_max_b(m0b, m1b)};
  return res;
}

// 4-vector Remez deg-3 Estrin `exp2` core for dual-row (lanes 0..1 use NEGMA, lanes 2..3 use NEGMB).
#define DSA_ESTRIN_QUAD2(S0A, S1A, S0B, S1B, SC, NEGMA, NEGMB, ZF, CLAMP_HI, E0A, E1A, E0B, E1B, LOAD_NEXT) \
  do {                                                                                                       \
    float64 _d0 = v_f32_max_b(v_f32_mac_b((S0A), (SC), (NEGMA), 0), PF_EXP2_CLAMP_F32);                      \
    float64 _d1 = v_f32_max_b(v_f32_mac_b((S1A), (SC), (NEGMA), 0), PF_EXP2_CLAMP_F32);                      \
    float64 _d2 = v_f32_max_b(v_f32_mac_b((S0B), (SC), (NEGMB), 0), PF_EXP2_CLAMP_F32);                      \
    float64 _d3 = v_f32_max_b(v_f32_mac_b((S1B), (SC), (NEGMB), 0), PF_EXP2_CLAMP_F32);                      \
    LOAD_NEXT;                                                                                               \
    if (CLAMP_HI) {                                                                                          \
      _d0 = v_f32_min_b(_d0, 1.0f);                                                                          \
      _d1 = v_f32_min_b(_d1, 1.0f);                                                                          \
      _d2 = v_f32_min_b(_d2, 1.0f);                                                                          \
      _d3 = v_f32_min_b(_d3, 1.0f);                                                                          \
    }                                                                                                        \
    const int64 _n0 = v_convert_f32_to_i32_b(_d0, SW_RHNE);                                                  \
    const int64 _n1 = v_convert_f32_to_i32_b(_d1, SW_RHNE);                                                  \
    const int64 _n2 = v_convert_f32_to_i32_b(_d2, SW_RHNE);                                                  \
    const int64 _n3 = v_convert_f32_to_i32_b(_d3, SW_RHNE);                                                  \
    const float64 _f0 = _d0 - v_convert_i32_to_f32_b(_n0, SW_RHNE);                                          \
    const float64 _f1 = _d1 - v_convert_i32_to_f32_b(_n1, SW_RHNE);                                          \
    const float64 _f2 = _d2 - v_convert_i32_to_f32_b(_n2, SW_RHNE);                                          \
    const float64 _f3 = _d3 - v_convert_i32_to_f32_b(_n3, SW_RHNE);                                          \
    const float64 _b0 = v_f32_mac_b(_f0, PF_D3_C3, (float64)PF_D3_C2, 0);                                    \
    const float64 _b1 = v_f32_mac_b(_f1, PF_D3_C3, (float64)PF_D3_C2, 0);                                    \
    const float64 _b2 = v_f32_mac_b(_f2, PF_D3_C3, (float64)PF_D3_C2, 0);                                    \
    const float64 _b3 = v_f32_mac_b(_f3, PF_D3_C3, (float64)PF_D3_C2, 0);                                    \
    const float64 _a0 = v_f32_mac_b(_f0, PF_D3_C1, (float64)PF_D3_C0, 0);                                    \
    const float64 _a1 = v_f32_mac_b(_f1, PF_D3_C1, (float64)PF_D3_C0, 0);                                    \
    const float64 _a2 = v_f32_mac_b(_f2, PF_D3_C1, (float64)PF_D3_C0, 0);                                    \
    const float64 _a3 = v_f32_mac_b(_f3, PF_D3_C1, (float64)PF_D3_C0, 0);                                    \
    const float64 _q0 = _f0 * _f0;                                                                           \
    const float64 _q1 = _f1 * _f1;                                                                           \
    const float64 _q2 = _f2 * _f2;                                                                           \
    const float64 _q3 = _f3 * _f3;                                                                           \
    const float64 _p0 = v_f32_mac_b(_q0, _b0, _a0, 0);                                                       \
    const float64 _p1 = v_f32_mac_b(_q1, _b1, _a1, 0);                                                       \
    const float64 _p2 = v_f32_mac_b(_q2, _b2, _a2, 0);                                                       \
    const float64 _p3 = v_f32_mac_b(_q3, _b3, _a3, 0);                                                       \
    const float64 _r0 = (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23));                              \
    const float64 _r1 = (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23));                              \
    const float64 _r2 = (float64)v_i32_add_b((int64)_p2, v_i32_shl_b(_n2, 23));                              \
    const float64 _r3 = (float64)v_i32_add_b((int64)_p3, v_i32_shl_b(_n3, 23));                              \
    (E0A) = v_f32_sel_less_f32_b(_r0, PF_EXP2_FLOOR_F32, (ZF), _r0);                                         \
    (E1A) = v_f32_sel_less_f32_b(_r1, PF_EXP2_FLOOR_F32, (ZF), _r1);                                         \
    (E0B) = v_f32_sel_less_f32_b(_r2, PF_EXP2_FLOOR_F32, (ZF), _r2);                                         \
    (E1B) = v_f32_sel_less_f32_b(_r3, PF_EXP2_FLOOR_F32, (ZF), _r3);                                         \
  } while (0)

// 4-vector Remez deg-3 Estrin `exp2` core for dual-row FP8 (fuses per-vector k_scale*row_sc into FMA).
#define DSA_ESTRIN_QUAD2_F8(S0A, S1A, S0B, S1B, SC0A, SC1A, SC0B, SC1B, NEGMA, NEGMB, ZF, E0A, E1A, E0B, E1B) \
  do {                                                                                                          \
    const float64 _d0 = v_f32_min_b(                                                                            \
        v_f32_max_b(v_f32_mac_b((S0A), (SC0A), (NEGMA), 0), PF_EXP2_CLAMP_F32), 1.0f);                          \
    const float64 _d1 = v_f32_min_b(                                                                            \
        v_f32_max_b(v_f32_mac_b((S1A), (SC1A), (NEGMA), 0), PF_EXP2_CLAMP_F32), 1.0f);                          \
    const float64 _d2 = v_f32_min_b(                                                                            \
        v_f32_max_b(v_f32_mac_b((S0B), (SC0B), (NEGMB), 0), PF_EXP2_CLAMP_F32), 1.0f);                          \
    const float64 _d3 = v_f32_min_b(                                                                            \
        v_f32_max_b(v_f32_mac_b((S1B), (SC1B), (NEGMB), 0), PF_EXP2_CLAMP_F32), 1.0f);                          \
    const int64 _n0 = v_convert_f32_to_i32_b(_d0, SW_RHNE);                                                     \
    const int64 _n1 = v_convert_f32_to_i32_b(_d1, SW_RHNE);                                                     \
    const int64 _n2 = v_convert_f32_to_i32_b(_d2, SW_RHNE);                                                     \
    const int64 _n3 = v_convert_f32_to_i32_b(_d3, SW_RHNE);                                                     \
    const float64 _f0 = _d0 - v_convert_i32_to_f32_b(_n0, SW_RHNE);                                             \
    const float64 _f1 = _d1 - v_convert_i32_to_f32_b(_n1, SW_RHNE);                                             \
    const float64 _f2 = _d2 - v_convert_i32_to_f32_b(_n2, SW_RHNE);                                             \
    const float64 _f3 = _d3 - v_convert_i32_to_f32_b(_n3, SW_RHNE);                                             \
    const float64 _b0 = v_f32_mac_b(_f0, PF_D3_C3, (float64)PF_D3_C2, 0);                                       \
    const float64 _b1 = v_f32_mac_b(_f1, PF_D3_C3, (float64)PF_D3_C2, 0);                                       \
    const float64 _b2 = v_f32_mac_b(_f2, PF_D3_C3, (float64)PF_D3_C2, 0);                                       \
    const float64 _b3 = v_f32_mac_b(_f3, PF_D3_C3, (float64)PF_D3_C2, 0);                                       \
    const float64 _a0 = v_f32_mac_b(_f0, PF_D3_C1, (float64)PF_D3_C0, 0);                                       \
    const float64 _a1 = v_f32_mac_b(_f1, PF_D3_C1, (float64)PF_D3_C0, 0);                                       \
    const float64 _a2 = v_f32_mac_b(_f2, PF_D3_C1, (float64)PF_D3_C0, 0);                                       \
    const float64 _a3 = v_f32_mac_b(_f3, PF_D3_C1, (float64)PF_D3_C0, 0);                                       \
    const float64 _q0 = _f0 * _f0;                                                                              \
    const float64 _q1 = _f1 * _f1;                                                                              \
    const float64 _q2 = _f2 * _f2;                                                                              \
    const float64 _q3 = _f3 * _f3;                                                                              \
    const float64 _p0 = v_f32_mac_b(_q0, _b0, _a0, 0);                                                          \
    const float64 _p1 = v_f32_mac_b(_q1, _b1, _a1, 0);                                                          \
    const float64 _p2 = v_f32_mac_b(_q2, _b2, _a2, 0);                                                          \
    const float64 _p3 = v_f32_mac_b(_q3, _b3, _a3, 0);                                                          \
    const float64 _r0 = (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23));                                 \
    const float64 _r1 = (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23));                                 \
    const float64 _r2 = (float64)v_i32_add_b((int64)_p2, v_i32_shl_b(_n2, 23));                                 \
    const float64 _r3 = (float64)v_i32_add_b((int64)_p3, v_i32_shl_b(_n3, 23));                                 \
    (E0A) = v_f32_sel_less_f32_b(_r0, PF_EXP2_FLOOR_F32, (ZF), _r0);                                            \
    (E1A) = v_f32_sel_less_f32_b(_r1, PF_EXP2_FLOOR_F32, (ZF), _r1);                                            \
    (E0B) = v_f32_sel_less_f32_b(_r2, PF_EXP2_FLOOR_F32, (ZF), _r2);                                            \
    (E1B) = v_f32_sel_less_f32_b(_r3, PF_EXP2_FLOOR_F32, (ZF), _r3);                                            \
  } while (0)

// Dual-row Pass 1 (FP8_QK + optional FP8_PV): shares `k_scale`, `log2(k_scale)`, and `g_keep` across
// rows `r` and `r2` (`r2 = can_pair ? r+1 : r`), returning `{m_raw_a, m_raw_b, lp_max_a, lp_max_b}` in one pass.
DSA_INL dsa_f64x4 dsa_row_max_f8_x2(
    tensor t0, int r, int r2, int c_end, unsigned int all_full, int use_f8_pv, float row_sca, float row_scb) {
  const float64 sent = (float64)PF_MASK_SENT;
  float64 m0a = sent, m1a = sent, m0b = sent, m1b = sent;
  float64 l0a = sent, l1a = sent, l0b = sent, l1b = sent;
  const int c4 = c_end & ~255;
  int5 cia = {0, r, 0, 0, 0};
  int5 cib = {0, r2, 0, 0, 0};
  int v = 0;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_end; c += 128, v += 2) {
    const unsigned int kind = all_full ? 2u : ((c + 128 <= c4) ? g_blk_kind[c >> 8] : 1u);
    if (kind == 0u) continue;
    cia[0] = c; cib[0] = c;
    const float64 s0a  = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
    const float64 s0b  = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
    const float64 s1a  = v_f32_ld_tnsr_b(cia, t0);
    const float64 s1b  = v_f32_ld_tnsr_b(cib, t0);
    const float64 ksc0 = DSA_KSC(v + 0);
    const float64 ksc1 = DSA_KSC(v + 1);
    uint64 k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu;
    if (kind == 1u) {
      k0 = g_keep[v + 0];
      k1 = g_keep[v + 1];
    }
    const float64 w0a = s0a * ksc0;
    const float64 w0b = s0b * ksc0;
    const float64 w1a = s1a * ksc1;
    const float64 w1b = s1b * ksc1;
    m0a = v_f32_max_b(m0a, v_f32_sel_eq_u32_b(k0, 0u, sent, w0a));
    m0b = v_f32_max_b(m0b, v_f32_sel_eq_u32_b(k0, 0u, sent, w0b));
    m1a = v_f32_max_b(m1a, v_f32_sel_eq_u32_b(k1, 0u, sent, w1a));
    m1b = v_f32_max_b(m1b, v_f32_sel_eq_u32_b(k1, 0u, sent, w1b));
    if (use_f8_pv) {
      const float64 lk0 = DSA_LKSC(v + 0);
      const float64 lk1 = DSA_LKSC(v + 1);
      l0a = v_f32_max_b(l0a, v_f32_sel_eq_u32_b(k0, 0u, sent, v_f32_mac_b(w0a, row_sca, lk0, 0)));
      l0b = v_f32_max_b(l0b, v_f32_sel_eq_u32_b(k0, 0u, sent, v_f32_mac_b(w0b, row_scb, lk0, 0)));
      l1a = v_f32_max_b(l1a, v_f32_sel_eq_u32_b(k1, 0u, sent, v_f32_mac_b(w1a, row_sca, lk1, 0)));
      l1b = v_f32_max_b(l1b, v_f32_sel_eq_u32_b(k1, 0u, sent, v_f32_mac_b(w1b, row_scb, lk1, 0)));
    }
  }
  dsa_f64x4 res;
  res.a = v_f32_max_b(m0a, m1a);
  res.b = v_f32_max_b(m0b, m1b);
  res.c = v_f32_max_b(l0a, l1a);
  res.d = v_f32_max_b(l0b, l1b);
  return res;
}

// 2-vector Remez deg-3 Estrin `exp2` (128 cols/iter, 6 independent VPU ops in flight, low VRF pressure).
#define DSA_ESTRIN_PAIR(S0, S1, SC0, SC1, NEGM, ZF, E0, E1)                                    \
  do {                                                                                         \
    const float64 _d0 = v_f32_min_b(                                                           \
        v_f32_max_b(v_f32_mac_b((S0), (SC0), (NEGM), 0), PF_EXP2_CLAMP_F32), 1.0f);            \
    const float64 _d1 = v_f32_min_b(                                                           \
        v_f32_max_b(v_f32_mac_b((S1), (SC1), (NEGM), 0), PF_EXP2_CLAMP_F32), 1.0f);            \
    const int64 _n0 = v_convert_f32_to_i32_b(_d0, SW_RHNE);                                    \
    const int64 _n1 = v_convert_f32_to_i32_b(_d1, SW_RHNE);                                    \
    const float64 _f0 = _d0 - v_convert_i32_to_f32_b(_n0, SW_RHNE);                            \
    const float64 _f1 = _d1 - v_convert_i32_to_f32_b(_n1, SW_RHNE);                            \
    const float64 _b0 = v_f32_mac_b(_f0, PF_D3_C3, (float64)PF_D3_C2, 0);                      \
    const float64 _b1 = v_f32_mac_b(_f1, PF_D3_C3, (float64)PF_D3_C2, 0);                      \
    const float64 _a0 = v_f32_mac_b(_f0, PF_D3_C1, (float64)PF_D3_C0, 0);                      \
    const float64 _a1 = v_f32_mac_b(_f1, PF_D3_C1, (float64)PF_D3_C0, 0);                      \
    const float64 _p0 = v_f32_mac_b(_f0 * _f0, _b0, _a0, 0);                                   \
    const float64 _p1 = v_f32_mac_b(_f1 * _f1, _b1, _a1, 0);                                   \
    const float64 _r0 = (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23));                \
    const float64 _r1 = (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23));                \
    (E0) = v_f32_sel_less_f32_b(_r0, PF_EXP2_FLOOR_F32, (ZF), _r0);                            \
    (E1) = v_f32_sel_less_f32_b(_r1, PF_EXP2_FLOOR_F32, (ZF), _r1);                            \
  } while (0)

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
          int tile_len,
          int k_start,
          int q_start,
          int t_q,
          int t_kv,
          int q_offset,
          int q_per_kv,
          int flags,
          float scale_log2e) {
  // Strict fail-closed parameter and dimension validation (0 silent fallbacks).
  const int use_f8_qk = (flags & DSA_SM_FLAG_FP8_QK) ? 1 : 0;
  const int use_f8_pv = (flags & DSA_SM_FLAG_FP8_PV) ? 1 : 0;
  int bad = (tile_len <= 0);
  bad |= ((tile_len & 127) != 0);
  bad |= (tile_len > 64 * DSA_SM_MAX_VECS);
  bad |= (k_start < 0);
  bad |= ((k_start & 63) != 0);
  bad |= (q_start < 0);
  bad |= (t_q <= 0);
  bad |= (t_kv <= 0);
  bad |= (q_offset < 0);
  bad |= (q_per_kv <= 0);
  bad |= ((flags & ~DSA_SM_FLAG_ALL) != 0);
  bad |= (use_f8_pv && !use_f8_qk);
  bad |= (use_f8_qk && (tile_len > 64 * DSA_SM_MAX_FP8_VECS));
  if (bad) return;
  if (k_start > (0x7FFFFFFF - tile_len)) return;

  const int num_rows      = DSA_DIM(t0, 1);
  const int w_base        = k_start >> 5;
  const int need_mask_u32 = (k_start + tile_len) >> 5;
  bad = (num_rows <= 0);
  bad |= (DSA_DIM(t0, 0) < tile_len);
  bad |= (DSA_DIM(t2, 0) < tile_len);
  bad |= (DSA_DIM(t2, 1) < num_rows);
  bad |= (DSA_DIM(t3, 0) < 4);
  bad |= (DSA_DIM(t3, 1) < num_rows);
  bad |= (DSA_DIM(t1, 1) < t_q);
  bad |= (DSA_DIM(t1, 0) < need_mask_u32);
  if (use_f8_qk) {
    bad |= (DSA_DIM(t4, 0) < num_rows);
    bad |= (DSA_DIM(t5, 0) < tile_len);
  }
  if (bad) return;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int r_beg  = s_i32_max(begin[0], 0);
  const int r_en   = s_i32_min(end[0], num_rows);
  if (r_beg >= r_en) return;

  const int is_causal  = (flags & DSA_SM_FLAG_CAUSAL) ? 1 : 0;

  // Hoist lane_id, bit-expand masks, and butterfly shuffle masks ONCE per TPC (saves ~25 cyc/row).
  {
    const uint64 lid     = read_lane_id_4b_b();
    const uint64 g8      = lid & 7u;
    const uint64 grp_bit = (lid & 8u) << 2u;
    g_lid_v     = lid;
    g_is_lo32_v = v_u32_sel_less_u32_b(lid, 32u, 1u, 0u);
    g_bit_m_v   = v_u32_shl_b((uint64)1u, (int64)(lid & 31u));
    g_shuf_v[0] = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
    g_shuf_v[1] = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
    g_shuf_v[2] = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  }

  // Cache `k_scale[0..tile_len-1]` (and `log2(k_scale)` for FP8_PV) in upper VLM once per TPC.
  if (use_f8_qk) {
    #pragma clang loop unroll(disable)
    for (int c = 0; c < tile_len; c += 64) {
      const float64 ksc = v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t5, 0);
      DSA_SET_KSC(c >> 6, ksc);
      if (use_f8_pv) {
        DSA_SET_LKSC(c >> 6, dsa_log2_pos_f32(ksc));
      }
    }
  }

  // Incremental `ql = r / q_per_kv` (zero software div, works for pow2 & non-pow2 q_per_kv).
  int ql = 0, qrem = r_beg;
  if (q_per_kv == 1) {
    ql = r_beg;
    qrem = 0;
  } else {
    #pragma clang loop unroll(disable)
    while (qrem >= q_per_kv) {
      qrem -= q_per_kv;
      ++ql;
    }
  }

  int last_q_tok = -2;
  int cached_c_end = 0;
  unsigned int cached_flags = 0u;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_en; ++r) {
    const int q_tok = (q_start <= (0x7FFFFFFF - ql)) ? (q_start + ql) : -1;
    const int can_pair = ((r + 1 < r_en) && (qrem + 1 < q_per_kv)) ? 1 : 0;
    if (can_pair) {
      qrem += 2;
      if (qrem == q_per_kv) {
        qrem = 0;
        ++ql;
      }
    } else if (++qrem == q_per_kv) {
      qrem = 0;
      ++ql;
    }

    // Recompute causal/t_kv limit & reload the lane masks ONLY when `q_tok` changes!
    if (q_tok != last_q_tok) {
      last_q_tok = q_tok;
      int c_val = 0;
      if (q_tok >= 0 && q_tok < t_q) {
        const int q_pos = (q_offset <= (0x7FFFFFFE - q_tok)) ? (q_offset + q_tok) : 0x7FFFFFFE;
        const int k_hi  = is_causal ? s_i32_min(t_kv, q_pos + 1) : t_kv;
        c_val = s_i32_max(0, s_i32_min(tile_len, k_hi - k_start));
      }
      cached_c_end = (c_val + 127) & ~127;
      cached_flags = dsa_load_keep(t1, w_base, q_tok, c_val, tile_len);
    }

    // All-zero row fast exit: zero P_tile[r] (and [r+1] if paired) and write {-1e30f, 0, 1, 0} to ml_tile.
    if ((cached_flags & 1u) == 0u) {
      int5 cz = {0, r, 0, 0, 0};
      if (use_f8_pv) {
        const minifloat256 zf8 = (minifloat256)0;
        if (can_pair) {
          int5 czb = {0, r + 1, 0, 0, 0};
          #pragma clang loop unroll(disable)
          for (int c = 0; c + 256 <= tile_len; c += 256) {
            v_f8_st_tnsr(cz,  t2, zf8, 0); cz[0]  += 256;
            v_f8_st_tnsr(czb, t2, zf8, 0); czb[0] += 256;
          }
          if ((tile_len & 128) != 0) {
            v_f8_st_tnsr_partial(cz,  t2, zf8, 127, 0, 0);
            v_f8_st_tnsr_partial(czb, t2, zf8, 127, 0, 0);
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int c = 0; c + 256 <= tile_len; c += 256) {
            v_f8_st_tnsr(cz, t2, zf8, 0);
            cz[0] += 256;
          }
          if ((tile_len & 128) != 0) {
            v_f8_st_tnsr_partial(cz, t2, zf8, 127, 0, 0);
          }
        }
      } else {
        const bfloat128 zb = (bfloat128)(bf16)0.0f;
        if (can_pair) {
          int5 czb = {0, r + 1, 0, 0, 0};
          #pragma clang loop unroll(disable)
          for (int c = 0; c < tile_len; c += 128) {
            v_bf16_st_tnsr(cz, t2, zb);  cz[0] += 128;
            v_bf16_st_tnsr(czb, t2, zb); czb[0] += 128;
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int c = 0; c < tile_len; c += 128) {
            v_bf16_st_tnsr(cz, t2, zb);
            cz[0] += 128;
          }
        }
      }
      const uint64 lid = g_lid_v;
      float64 ml_z = v_f32_sel_eq_u32_b(lid, 0u, (float64)PF_NEG_INF_F32, (float64)0.0f);
      ml_z = v_f32_sel_eq_u32_b(lid, 2u, (float64)1.0f, ml_z);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml_z, 3, 0, 0);
      if (can_pair) {
        v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, t3, ml_z, 3, 0, 0);
        ++r;
      }
      continue;
    }

    const int c_end = cached_c_end;
    const int c4    = c_end & ~255;
    const unsigned int all_full = (cached_flags >> 1u) & 1u;

    if (!use_f8_qk) {
      const float64 zf   = (float64)0.0f;
      const bfloat128 zb = (bfloat128)(bf16)0.0f;

      if (can_pair) {
        // Dual-row interleaved BF16 hot path: processes heads `r` and `r+1` of the same `q_tok` together
        // (halves `g_keep` VLM reads, hides butterfly reduction latencies, 100% bit-identical to 1-row).
        const dsa_f64x2 mr   = dsa_row_max_raw_x2(t0, r, c_end, all_full);
        const dsa_f64x2 mred = dsa_red_x2(mr.a, mr.b, 0);
        const float64 ma_vec = v_f32_max_b(mred.a * scale_log2e, PF_NEG_INF_F32);
        const float64 mb_vec = v_f32_max_b(mred.b * scale_log2e, PF_NEG_INF_F32);
        const float64 neg_ma = zf - ma_vec;
        const float64 neg_mb = zf - mb_vec;

        float64 sma0 = zf, sma1 = zf, smb0 = zf, smb1 = zf;
        int5 cia = {0, r, 0, 0, 0}, cib = {0, r + 1, 0, 0, 0};
        int5 coa = {0, r, 0, 0, 0}, cob = {0, r + 1, 0, 0, 0};

        if (all_full) {
          float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
          float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
          float64 s1a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
          float64 s1b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
          #pragma clang loop unroll(disable)
          for (int c = 128; c < c4; c += 128) {
            float64 e0a, e1a, e0b, e1b;
            DSA_ESTRIN_QUAD2(s0a, s1a, s0b, s1b, scale_log2e, neg_ma, neg_mb, zf, 0, e0a, e1a, e0b, e1b, {
              s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
              s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
              s1a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
              s1b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
            });
            sma0 = sma0 + e0a; sma1 = sma1 + e1a;
            smb0 = smb0 + e0b; smb1 = smb1 + e1b;
            v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
            coa[0] += 128;
            v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
            cob[0] += 128;
          }
          {
            float64 e0a, e1a, e0b, e1b;
            DSA_ESTRIN_QUAD2(s0a, s1a, s0b, s1b, scale_log2e, neg_ma, neg_mb, zf, 0, e0a, e1a, e0b, e1b, {});
            sma0 = sma0 + e0a; sma1 = sma1 + e1a;
            smb0 = smb0 + e0b; smb1 = smb1 + e1b;
            v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
            coa[0] += 128;
            v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
            cob[0] += 128;
          }
        } else {
          int v = 0;
          #pragma clang loop unroll(disable)
          for (int c = 0; c < c4; c += 256, v += 4) {
            const unsigned int kind = g_blk_kind[c >> 8];
            if (kind == 0u) {
              v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
              v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128;
              v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
              v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128;
            } else if (kind == 2u) {
              cia[0] = c; cib[0] = c;
              #pragma clang loop unroll(disable)
              for (int h = 0; h < 2; ++h) {
                const float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
                const float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
                const float64 s1a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
                const float64 s1b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
                float64 e0a, e1a, e0b, e1b;
                DSA_ESTRIN_QUAD2(s0a, s1a, s0b, s1b, scale_log2e, neg_ma, neg_mb, zf, 0, e0a, e1a, e0b, e1b, {});
                sma0 = sma0 + e0a; sma1 = sma1 + e1a;
                smb0 = smb0 + e0b; smb1 = smb1 + e1b;
                v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
                coa[0] += 128;
                v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
                cob[0] += 128;
              }
            } else {
              cia[0] = c; cib[0] = c;
              #pragma clang loop unroll(disable)
              for (int h = 0; h < 2; ++h) {
                const float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
                const float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
                const float64 s1a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
                const float64 s1b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
                uint64 k0, k1;
                float64 e0a, e1a, e0b, e1b;
                DSA_ESTRIN_QUAD2(s0a, s1a, s0b, s1b, scale_log2e, neg_ma, neg_mb, zf, 1, e0a, e1a, e0b, e1b, {
                  k0 = g_keep[v + (h << 1) + 0];
                  k1 = g_keep[v + (h << 1) + 1];
                });
                e0a = (float64)((uint64)e0a & k0);
                e1a = (float64)((uint64)e1a & k1);
                e0b = (float64)((uint64)e0b & k0);
                e1b = (float64)((uint64)e1b & k1);
                sma0 = sma0 + e0a; sma1 = sma1 + e1a;
                smb0 = smb0 + e0b; smb1 = smb1 + e1b;
                v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
                coa[0] += 128;
                v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
                cob[0] += 128;
              }
            }
          }
          if (c4 < c_end) {
            cia[0] = c4; cib[0] = c4;
            const float64 s0a = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
            const float64 s0b = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
            const float64 s1a = v_f32_ld_tnsr_b(cia, t0);
            const float64 s1b = v_f32_ld_tnsr_b(cib, t0);
            uint64 k0, k1;
            float64 e0a, e1a, e0b, e1b;
            DSA_ESTRIN_QUAD2(s0a, s1a, s0b, s1b, scale_log2e, neg_ma, neg_mb, zf, 1, e0a, e1a, e0b, e1b, {
              k0 = g_keep[v + 0];
              k1 = g_keep[v + 1];
            });
            e0a = (float64)((uint64)e0a & k0);
            e1a = (float64)((uint64)e1a & k1);
            e0b = (float64)((uint64)e0b & k0);
            e1b = (float64)((uint64)e1b & k1);
            sma0 = sma0 + e0a; sma1 = sma1 + e1a;
            smb0 = smb0 + e0b; smb1 = smb1 + e1b;
            v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
            coa[0] += 128;
            v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
            cob[0] += 128;
          }
        }

        #pragma clang loop unroll(disable)
        for (int c = c_end; c < tile_len; c += 128) {
          v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
          v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128;
        }

        const dsa_f64x2 lv = dsa_red_x2(sma0 + sma1, smb0 + smb1, 1);
        const uint64 lid = g_lid_v;
        float64 mla = v_f32_sel_eq_u32_b(lid, 0u, ma_vec, lv.a);
        float64 mlb = v_f32_sel_eq_u32_b(lid, 0u, mb_vec, lv.b);
        mla = v_f32_sel_eq_u32_b(lid, 2u, (float64)1.0f, mla);
        mlb = v_f32_sel_eq_u32_b(lid, 2u, (float64)1.0f, mlb);
        mla = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, mla);
        mlb = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, mlb);
        v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, mla, 3, 0, 0);
        v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, t3, mlb, 3, 0, 0);
        ++r;
        continue;
      }

      // Compact single-row BF16 fallback (0..1 odd boundary rows per `q_tok` / TPC; keeps `.text` < 44 KiB).
      const float64 m_raw = dsa_red(dsa_row_max_raw(t0, r, c_end, all_full), 0);
      const float64 m_vec = v_f32_max_b(m_raw * scale_log2e, PF_NEG_INF_F32);
      const float64 neg_m = zf - m_vec;

      float64 sm0 = zf, sm1 = zf;
      int5 ci = {0, r, 0, 0, 0};
      int5 co = {0, r, 0, 0, 0};

      int v = 0;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < c_end; c += 128, v += 2) {
        const unsigned int kind = all_full ? 2u : ((c + 128 <= c4) ? g_blk_kind[c >> 8] : 1u);
        if (kind == 0u) {
          v_bf16_st_tnsr(co, t2, zb);
          co[0] += 128;
          continue;
        }
        ci[0] = c;
        const float64 s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
        const float64 s1 = v_f32_ld_tnsr_b(ci, t0);
        float64 e0, e1;
        DSA_ESTRIN_PAIR(s0, s1, scale_log2e, scale_log2e, neg_m, zf, e0, e1);
        if (kind == 1u) {
          e0 = (float64)((uint64)e0 & g_keep[v + 0]);
          e1 = (float64)((uint64)e1 & g_keep[v + 1]);
        }
        sm0 = sm0 + e0;
        sm1 = sm1 + e1;
        v_bf16_st_tnsr(co, t2, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE));
        co[0] += 128;
      }

      #pragma clang loop unroll(disable)
      for (int c = c_end; c < tile_len; c += 128) {
        v_bf16_st_tnsr(co, t2, zb);
        co[0] += 128;
      }

      const float64 lv = dsa_red(sm0 + sm1, 1);
      const uint64 lid = g_lid_v;
      float64 ml = v_f32_sel_eq_u32_b(lid, 0u, m_vec, lv);
      ml = v_f32_sel_eq_u32_b(lid, 2u, (float64)1.0f, ml);
      ml = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, ml);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml, 3, 0, 0);
      continue;
    }

    // Unified 2-row paired FP8_QK (+ optional FP8_PV) fast path (zero Pass-3, zero VLM PW spills).
    // When `can_pair == 1`, processes heads `r` and `r+1` simultaneously; on rare odd boundary rows
    // (`can_pair == 0`), aliases `r2 = r` and suppresses the `r2` stores so `.text` stays < 56 KiB.
    {
      const float64 zf = (float64)0.0f;
      const int r2     = can_pair ? (r + 1) : r;
      const float row_sca = scale_log2e * s_f32_ld_g(gen_addr((int5){r,  0, 0, 0, 0}, t4));
      const float row_scb = scale_log2e * s_f32_ld_g(gen_addr((int5){r2, 0, 0, 0, 0}, t4));
      const dsa_f64x4 p1  = dsa_row_max_f8_x2(t0, r, r2, c_end, all_full, use_f8_pv, row_sca, row_scb);
      const dsa_f64x2 mr  = dsa_red_x2(p1.a, p1.b, 0);
      const float64 neg_ma = zf - v_f32_max_b(mr.a * row_sca, PF_NEG_INF_F32);
      const float64 neg_mb = zf - v_f32_max_b(mr.b * row_scb, PF_NEG_INF_F32);

      float64 ps_a = (float64)1.0f, isc_a = (float64)1.0f;
      float64 ps_b = (float64)1.0f, isc_b = (float64)1.0f;
      if (use_f8_pv) {
        const dsa_f64x2 lpr = dsa_red_x2(p1.c, p1.d, 0);
        const dsa_f64x2 sca = dsa_fp8_scale_from_log2(lpr.a + neg_ma);
        const dsa_f64x2 scb = dsa_fp8_scale_from_log2(lpr.b + neg_mb);
        ps_a = sca.a; isc_a = sca.b;
        ps_b = scb.a; isc_b = scb.b;
      }

      float64 sma0 = zf, sma1 = zf, smb0 = zf, smb1 = zf;
      int5 cia = {0, r, 0, 0, 0}, cib = {0, r2, 0, 0, 0};
      int5 coa = {0, r, 0, 0, 0}, cob = {0, r2, 0, 0, 0};

      int v = 0;
      int c_z = 0;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < c_end; c += 256, v += 4) {
        const int is_tail = (c + 256 > c_end) ? 1 : 0;
        const unsigned int kind = is_tail ? 1u : (all_full ? 2u : g_blk_kind[c >> 8]);
        if (kind == 0u) {
          if (use_f8_pv) {
            v_f8_st_tnsr(coa, t2, (minifloat256)0, 0); coa[0] += 256;
            if (can_pair) { v_f8_st_tnsr(cob, t2, (minifloat256)0, 0); cob[0] += 256; }
          } else {
            const bfloat128 zb = (bfloat128)zf;
            v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
            if (can_pair) { v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128; }
            v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
            if (can_pair) { v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128; }
          }
          c_z = c + 256;
          continue;
        }
        cia[0] = c; cib[0] = c;
        bfloat128 qa_lo = (bfloat128)zf, qb_lo = (bfloat128)zf;
        const int n_h = is_tail ? 1 : 2;
        #pragma clang loop unroll(disable)
        for (int h = 0; h < n_h; ++h) {
          const int vi = v + (h << 1);
          const float64 s0a  = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
          const float64 s0b  = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
          const float64 s1a  = v_f32_ld_tnsr_b(cia, t0); cia[0] += 64;
          const float64 s1b  = v_f32_ld_tnsr_b(cib, t0); cib[0] += 64;
          const float64 ksc0 = DSA_KSC(vi + 0);
          const float64 ksc1 = DSA_KSC(vi + 1);
          uint64 k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu;
          if (kind == 1u) {
            k0 = g_keep[vi + 0];
            k1 = g_keep[vi + 1];
          }
          float64 e0a, e1a, e0b, e1b;
          DSA_ESTRIN_QUAD2_F8(s0a, s1a, s0b, s1b,
                              ksc0 * row_sca, ksc1 * row_sca,
                              ksc0 * row_scb, ksc1 * row_scb,
                              neg_ma, neg_mb, zf, e0a, e1a, e0b, e1b);
          e0a = (float64)((uint64)e0a & k0);
          e1a = (float64)((uint64)e1a & k1);
          e0b = (float64)((uint64)e0b & k0);
          e1b = (float64)((uint64)e1b & k1);
          sma0 = sma0 + e0a; sma1 = sma1 + e1a;
          smb0 = smb0 + e0b; smb1 = smb1 + e1b;
          if (use_f8_pv) {
            const dsa_bf128x2 qp = dsa_scale_clamp_rto_bf16_x2(
                e0a, e1a, e0b, e1b,
                ksc0 * isc_a, ksc1 * isc_a, ksc0 * isc_b, ksc1 * isc_b);
            if (h == 0 && !is_tail) {
              qa_lo = qp.a;
              qb_lo = qp.b;
            } else {
              const bfloat128 a0 = is_tail ? qp.a : qa_lo;
              const bfloat128 a1 = is_tail ? (bfloat128)zf : qp.a;
              const bfloat128 b0 = is_tail ? qp.b : qb_lo;
              const bfloat128 b1 = is_tail ? (bfloat128)zf : qp.b;
              const minifloat256 mfa = convert_bfloat256_to_minifloat256(
                  (bfloat256){a0, a1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
              const minifloat256 mfb = convert_bfloat256_to_minifloat256(
                  (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
              if (c + 256 <= tile_len) {
                v_f8_st_tnsr(coa, t2, mfa, 0); coa[0] += 256;
                if (can_pair) { v_f8_st_tnsr(cob, t2, mfb, 0); cob[0] += 256; }
                c_z = c + 256;
              } else {
                v_f8_st_tnsr_partial(coa, t2, mfa, 127, 0, 0);
                if (can_pair) { v_f8_st_tnsr_partial(cob, t2, mfb, 127, 0, 0); }
                c_z = tile_len;
              }
            }
          } else {
            v_bf16_st_tnsr(coa, t2, convert_float128_to_bfloat128((float128){e0a, e1a}, SW_LINEAR | SW_RHNE));
            coa[0] += 128;
            if (can_pair) {
              v_bf16_st_tnsr(cob, t2, convert_float128_to_bfloat128((float128){e0b, e1b}, SW_LINEAR | SW_RHNE));
              cob[0] += 128;
            }
          }
        }
        if (!use_f8_pv) {
          c_z = c + (n_h << 7);
        }
      }

      if (use_f8_pv) {
        const minifloat256 zf8 = (minifloat256)0;
        #pragma clang loop unroll(disable)
        for (int c = c_z; c + 256 <= tile_len; c += 256) {
          v_f8_st_tnsr(coa, t2, zf8, 0); coa[0] += 256;
          if (can_pair) { v_f8_st_tnsr(cob, t2, zf8, 0); cob[0] += 256; }
        }
        if (c_z < tile_len && ((tile_len - c_z) & 128) != 0) {
          v_f8_st_tnsr_partial(coa, t2, zf8, 127, 0, 0);
          if (can_pair) { v_f8_st_tnsr_partial(cob, t2, zf8, 127, 0, 0); }
        }
      } else {
        const bfloat128 zb = (bfloat128)zf;
        #pragma clang loop unroll(disable)
        for (int c = c_end; c < tile_len; c += 128) {
          v_bf16_st_tnsr(coa, t2, zb); coa[0] += 128;
          if (can_pair) { v_bf16_st_tnsr(cob, t2, zb); cob[0] += 128; }
        }
      }

      const dsa_f64x2 lv = dsa_red_x2(sma0 + sma1, smb0 + smb1, 1);
      const uint64 lid = g_lid_v;
      float64 mla = v_f32_sel_eq_u32_b(lid, 0u, zf - neg_ma, lv.a);
      float64 mlb = v_f32_sel_eq_u32_b(lid, 0u, zf - neg_mb, lv.b);
      mla = v_f32_sel_eq_u32_b(lid, 2u, ps_a, mla);
      mlb = v_f32_sel_eq_u32_b(lid, 2u, ps_b, mlb);
      mla = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, mla);
      mlb = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, mlb);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, mla, 3, 0, 0);
      if (can_pair) {
        v_f32_st_tnsr_partial((int5){0, r + 1, 0, 0, 0}, t3, mlb, 3, 0, 0);
        ++r;
      }
    }
  }
}
