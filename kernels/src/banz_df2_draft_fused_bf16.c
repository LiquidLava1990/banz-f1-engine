// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Fused DFlash2 / DSpine2 Draft Block Kernels
// (`kernels/src/banz_df2_draft_fused_bf16.c` - Fable Wave 6).
//
// Ultra-compact (< 24 KiB .text, 0 VRF spills, 0 SFU LUTs) 0-ULP bit-exact fused
// TPC kernel eliminating 20 ARC barriers across Qwen4-35B-A3B's 5-layer DFlash2
// draft loop (`D_head = 128`, `rotary_dim = 128`, plain RMSNorm `weight_offset = 0.0f`
// with exact P1-13 two-step BF16 rounding; also supports GLM DFlash2/DSpine2 `32Q/8KV`,
// `D = 4096`, `block_size = 16`, and Gemma `weight_offset != 0.0f`):
//
//   - Mode 0 (`qknorm_rope128_kvscatter`, -2 barriers/layer x 5 = -10 barriers):
//       Fuses Q RMSNorm-128 + K RMSNorm-128 + NeoX split-half RoPE-128 (Q & K) +
//       2D paged ring K-cache scatter + optional V-cache scatter into ONE launch
//       (replaces 3 barriers / 6 launches per layer!). Optional `SKIP_Q` flag also
//       supports context KV fill (`k_norm + rope128 + scatter_k + scatter_v`).
//       Preserves exact intermediate BF16 rounding between RMSNorm and RoPE in-register
//       for 0-ULP bit-exact parity vs separate `rms_norm_bf16` + `dflash2_conv_bf16`.
//
//   - Mode 1 (`conv2_res_rmsnorm`, -1 barrier x 2/layer x 5 = -10 barriers):
//       Fuses `DFlashGroupedConv` (k=2, g=16, `stg` kproj layout, side 0 or 1) +
//       residual add (`residual_out` may alias `residual`) + next-sublayer RMSNorm
//       into ONE launch with zero `s_df2_ao2` HBM traffic. Preserves exact BF16
//       rounding of conv2 output and residual sum + compensated `norm_sum_squares`
//       for 0-ULP bit-exact parity vs `dflash2_conv_bf16(0)` + `residual_add_rms_norm_bf16`.
//
// Shared Tensor ABI (13 tensors: read-only inputs t0..t9, outputs t10..t12; 0 RMW hazards):
//   Mode 0 (`mode == 0`):
//     t0  (q_in):        BF16  [128, Hq, T]                     (dummy if SKIP_Q)
//     t1  (k_in):        BF16  [128, Hkv, T]
//     t2  (v_in):        BF16  [128, Hkv, T]                    (dummy if !SCATTER_V)
//     t3  (q_norm_w):    BF16  [128]                            (dummy if SKIP_Q)
//     t4  (k_norm_w):    BF16  [128]
//     t5  (positions):   INT32 [T]
//     t6  (cos_tab):     FP32  [64, max_pos]
//     t7  (sin_tab):     FP32  [64, max_pos]
//     t8  (block_table): INT32 [max_blocks, num_seqs]
//     t9  (seq_ids):     INT32 [T]                              (dummy if SINGLE_SEQ)
//     t10 (q_out):       BF16  [128, Hq, T]                     (may alias q_in; dummy if SKIP_Q)
//     t11 (k_cache):     BF16  [128, block_tokens, Hkv, num_blocks]
//     t12 (v_cache):     BF16  [128, block_tokens, Hkv, num_blocks] (dummy if !SCATTER_V)
//     Index space: dim0 = [0, (SKIP_Q ? 0 : Hq) + Hkv + (SCATTER_V ? Hkv : 0)), dim1 = [0, T)
//
//   Mode 1 (`mode == 1`):
//     t0  (x_in):         BF16 [D, T]  (READ-ONLY; MUST NOT alias t10/t11 when block_size > 1!)
//     t1  (kproj):        BF16 [4 * (D / 16), T] (`stg` layout: [T, side=2, tap=2, grp=D/16])
//     t2  (base_k):       BF16 [D, 4] (or 3D [D, 2, 2], or pre-sliced [D, 2])
//     t3  (residual):     BF16 [D, T]
//     t4  (gamma):        BF16 [D]
//     t5..t9:             dummy descriptors (never accessed in mode 1)
//     t10 (residual_out): BF16 [D, T]  (may alias t3 residual!)
//     t11 (norm_out):     BF16 [D, T]
//     t12:                dummy descriptor (never accessed in mode 1)
//     Index space: dim0 = [0, T)
//
// Shared SRF ABI (6 SRFs):
//   SRF 0 (mode):          int    0 = qknorm_rope128_kvscatter, 1 = conv2_res_rmsnorm
//   SRF 1 (param0):        int    mode 0: ring_blocks (>=0; 18 Qwen4, 0=no wrap)
//                                 mode 1: side_idx (0 or 1; 1=post-sublayer)
//   SRF 2 (param1):        int    mode 0: flags bit0=SINGLE_SEQ(1), bit1=SKIP_Q(2), bit2=SCATTER_V(4)
//                                 mode 1: block_size (>0; 8 Qwen4, 16 GLM)
//   SRF 3 (epsilon):       float  RMSNorm epsilon (e.g. 1e-6f; finite > 0.0f)
//   SRF 4 (weight_offset): float  0.0f plain two-step (DFlash2), 1.0f Gemma single-step (finite)
//   SRF 5 (num_tokens):    int    0 = auto min dim; >0 = exact active T (fail-closed if > dims)
//
// Host Precondition Asserts:
//   1. Set `small_vlm = 0` on Direct-SCAL descriptor (16 KiB static VLM `g_saved[64]`, 0 LUTs).
//   2. Mode 0: `head_dim == 128` strictly on Q/K/V and K/V caches; `T <= ring_blocks * block_tokens`
//      when `SINGLE_SEQ` and `ring_blocks > 0` (also enforced in-kernel, overflow-safe, Opus C2).
//      Tokens with `pos < 0 || pos >= max_pos` are skipped entirely (neither Q nor K/V cache written).
//      Set `l0cd = 0` on `positions`, `block_table`, `seq_ids`, `q_norm_w`, `k_norm_w`.
//   3. Mode 1: `0 < D <= 8192 && (D % 128) == 0`; `base_k` dim1 must be `2` or `>= 4` (`3` rejected).
//      `residual_out` and `norm_out` MUST NOT alias `x_in` when `block_size > 1` (Opus C1).
//      `residual_out` MAY alias `residual`.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I/workspace/kernels/src -I/workspace/kernels/common \
//       -c banz_df2_draft_fused_bf16.c -o banz_df2_draft_fused_bf16.o

// Self-contained pure-VPU math (0 SFU LUTs; exact 0-ULP match to `tpc_math_safe.h`).

#define DF2F_MODE_QKNORM_ROPE_SCATTER 0
#define DF2F_MODE_CONV2_RES_RMSNORM   1

#define DF2F_M0_SINGLE_SEQ            (1 << 0)
#define DF2F_M0_SKIP_Q                (1 << 1)
#define DF2F_M0_SCATTER_V             (1 << 2)
#define DF2F_M0_FLAGS_KNOWN           (DF2F_M0_SINGLE_SEQ | DF2F_M0_SKIP_Q | DF2F_M0_SCATTER_V)

#define DF2F_M1_MAX_D                 8192
#define DF2F_M1_MAX_TILES             (DF2F_M1_MAX_D / 128)  // 64 bfloat128 = 16 KiB VLM

#define DF2F_DIM(T, D)                ((int)get_dim_size((T), (D)))
#define DF2F_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                      \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 16 KiB static VLM row cache for Mode 1 (D <= 8192 BF16; 0 SFU LUTs, requires small_vlm = 0).
static __local__ bfloat128 g_saved[DF2F_M1_MAX_TILES];

static inline int df2f_is_finite_f32(float v) {
  union {
    float f;
    unsigned int u;
  } cv;
  cv.f = v;
  return ((cv.u & 0x7FFFFFFFu) < 0x7F800000u) ? 1 : 0;
}

static inline int df2f_is_pos_finite_f32(float v) {
  union {
    float f;
    unsigned int u;
  } cv;
  cv.f = v;
  // Accepts strictly positive finite FP32 (incl. positive subnormals); rejects +-0, neg, +-Inf, NaN.
  return (cv.u > 0u && cv.u < 0x7F800000u) ? 1 : 0;
}

// Exact 0-ULP match to `tpc_rcp_nonneg_f32` for validated finite normal `D in [128, 8192]`.
static inline float64 df2f_rcp_dim_f32(float d) {
  const float64 x = (float64)d;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  #pragma clang loop unroll(disable)
  for (int it = 0; it < 3; ++it) {
    y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  }
  return y;
}

// Exact 0-ULP match to `tpc_rsqrt_f32_safe` with rolled 4-step NR loop (compact .text, 0 LUTs).
static inline float64 df2f_rsqrt_f32_safe(float64 x) {
  const uint64 xbits = (uint64)x;
  const uint64 xabs = xbits & 0x7FFFFFFFu;
  const float64 safe =
      v_f32_sel_grt_f32_b(x, 0.0f, v_f32_sel_eq_u32_b(xbits, 0x7F800000u, 1.0f, x), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  #pragma clang loop unroll(disable)
  for (int it = 0; it < 4; ++it) {
    y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  }
  y = v_f32_sel_eq_f32_b(x, 0.0f, (float64)(uint64)0x7F800000u, y);
  y = v_f32_sel_eq_u32_b(xbits, 0x7F800000u, 0.0f, y);
  y = v_f32_sel_less_f32_b(x, 0.0f, (float64)(uint64)0x7FC00000u, y);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, y);
}

// Pure-VPU 6-step butterfly add reduction with strictly intra-32B-group shuffle masks.
static inline float64 df2f_reduce_add_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DF2F_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

// Exact compensated sum-of-squares matching `kernels/src/norm_math.h` bit-for-bit
// (shares 1 `df2f_reduce_add_f32` expansion via 2-iter rolled loop for compact .text).
static inline float64 df2f_norm_sum_squares(float128 sums, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 lanes = sums.v1 + sums.v2;
  const float64 first_err = (sums.v1 - lanes) + sums.v2;
  const float64 second_err = (sums.v2 - lanes) + sums.v1;
  const float64 join_err = v_f32_sel_geq_f32_b(sums.v1, sums.v2, first_err, second_err);
  float64 total = (float64)0.0f;
  float64 residual = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int ri = 0; ri < 2; ++ri) {
    const float64 src = (ri == 0) ? lanes : ((lanes - total * (1.0f / 64.0f)) + join_err);
    const float64 red = df2f_reduce_add_f32(src, m4, m2, m1);
    if (ri == 0) total = red;
    else residual = red;
  }
  residual = v_f32_sel_eq_f32_b(total, (float64)((uint64)0x7F800000u), 0.0f, residual);
  return total + residual;
}

// Exact P1-13 RMSNorm scale-to-BF16 (two-step when weight_offset == 0.0f, single-step Gemma).
static inline bfloat128 df2f_norm_scale_bf16(float128 xf,
                                             float64 inv,
                                             float64 w0,
                                             float64 w1,
                                             int two_step) {
  float128 nf = {xf.v1 * inv, xf.v2 * inv};
  if (two_step != 0) {
    nf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(nf, SW_RHNE));
  }
  return convert_float128_to_bfloat128((float128){nf.v1 * w0, nf.v2 * w1}, SW_RHNE);
}

// Expand 8 contiguous BF16 group deltas into 128 linear FP32 lanes (1 group = 16 lanes = 1 DG).
static inline float128 df2f_expand_group8_f32(tensor kproj,
                                              int5 pos,
                                              uchar256 mask_lo,
                                              uchar256 mask_hi) {
  const bfloat128 d_bf = v_bf16_ld_tnsr_partial_b(pos, kproj, 7, 0);
  const float64 d_f = convert_bfloat128_to_float128(d_bf, SW_LINEAR).v1;
  float64 d_rep = v_f32_mov_dual_group_all_b(d_f, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  d_rep = v_f32_mov_group_b(d_rep, 0xFFFFFFFFu,
                            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            d_rep);
  return (float128){
      v_f32_shuffle_b(d_rep, mask_lo, 0, 0),
      v_f32_shuffle_b(d_rep, mask_hi, 0, 0),
  };
}

// Mode 0: Fused Q/K RMSNorm-128 + NeoX split-half RoPE-128 + 2D paged ring K(/V) scatter.
static inline void df2f_run_mode0(tensor q_in,
                                  tensor k_in,
                                  tensor v_in,
                                  tensor q_norm_w,
                                  tensor k_norm_w,
                                  tensor positions,
                                  tensor cos_tab,
                                  tensor sin_tab,
                                  tensor block_table,
                                  tensor seq_ids,
                                  tensor q_out,
                                  tensor k_cache,
                                  tensor v_cache,
                                  int ring_blocks,
                                  int flags,
                                  float epsilon,
                                  float weight_offset,
                                  int num_tokens,
                                  int5 begin,
                                  int5 end,
                                  uchar256 m4,
                                  uchar256 m2,
                                  uchar256 m1) {
  if ((flags & ~DF2F_M0_FLAGS_KNOWN) != 0 || ring_blocks < 0) return;

  const int single_seq = (flags & DF2F_M0_SINGLE_SEQ) ? 1 : 0;
  const int skip_q = (flags & DF2F_M0_SKIP_Q) ? 1 : 0;
  const int scatter_v = (flags & DF2F_M0_SCATTER_V) ? 1 : 0;

  const int h_kv = DF2F_DIM(k_in, 1);
  const int h_q = skip_q ? 0 : DF2F_DIM(q_in, 1);
  const int block_tokens = DF2F_DIM(k_cache, 1);
  const int num_blocks = DF2F_DIM(k_cache, 3);
  const int max_blocks = DF2F_DIM(block_table, 0);
  const int num_seqs = DF2F_DIM(block_table, 1);
  const int max_pos = s_i32_min(DF2F_DIM(cos_tab, 1), DF2F_DIM(sin_tab, 1));

  int min_t = s_i32_min(DF2F_DIM(k_in, 2), DF2F_DIM(positions, 0));
  if (!skip_q) min_t = s_i32_min(min_t, s_i32_min(DF2F_DIM(q_in, 2), DF2F_DIM(q_out, 2)));
  if (!single_seq) min_t = s_i32_min(min_t, DF2F_DIM(seq_ids, 0));
  if (scatter_v) min_t = s_i32_min(min_t, DF2F_DIM(v_in, 2));

  const int T = (num_tokens > 0) ? num_tokens : min_t;

  int bad = (DF2F_DIM(k_in, 0) != 128);
  bad |= (DF2F_DIM(k_cache, 0) != 128);
  bad |= (DF2F_DIM(k_norm_w, 0) < 128);
  bad |= (h_kv <= 0);
  bad |= (DF2F_DIM(k_cache, 2) < h_kv);
  bad |= (block_tokens <= 0);
  bad |= (num_blocks <= 0);
  bad |= (max_blocks <= 0);
  bad |= (num_seqs <= 0);
  bad |= (DF2F_DIM(cos_tab, 0) < 64);
  bad |= (DF2F_DIM(sin_tab, 0) < 64);
  bad |= (max_pos <= 0);
  bad |= (T <= 0);
  bad |= (T > min_t);
  if (!skip_q) {
    bad |= (DF2F_DIM(q_in, 0) != 128);
    bad |= (DF2F_DIM(q_out, 0) != 128);
    bad |= (DF2F_DIM(q_norm_w, 0) < 128);
    bad |= (h_q <= 0);
    bad |= (DF2F_DIM(q_out, 1) < h_q);
  }
  if (scatter_v) {
    bad |= (DF2F_DIM(v_in, 0) != 128);
    bad |= (DF2F_DIM(v_in, 1) < h_kv);
    bad |= (DF2F_DIM(v_cache, 0) != 128);
    bad |= (DF2F_DIM(v_cache, 1) != block_tokens);
    bad |= (DF2F_DIM(v_cache, 2) < h_kv);
    bad |= (DF2F_DIM(v_cache, 3) < num_blocks);
  }
  if (bad) return;
  // Overflow-safe Opus C2 ring-capacity guard (`T > ring_blocks * block_tokens` <=> `(T-1)/bt >= rb`).
  if (single_seq && ring_blocks > 0) {
    const unsigned int cap_lb = ((unsigned int)(T - 1)) / ((unsigned int)block_tokens);
    if (cap_lb >= (unsigned int)ring_blocks) return;
  }

  const int k_base = h_q;
  const int v_base = h_q + h_kv;
  const int total_h = v_base + (scatter_v ? h_kv : 0);

  const int hs_start = s_i32_max(begin[0], 0);
  const int hs_end = s_i32_min(end[0], total_h);
  const int t_start = s_i32_max(begin[1], 0);
  const int t_end = s_i32_min(end[1], T);
  if (hs_start >= hs_end || t_start >= t_end) return;

  const int two_step = (weight_offset == 0.0f) ? 1 : 0;
  const int need_q = (hs_start < k_base) ? 1 : 0;
  const int need_k = (hs_start < v_base && hs_end > k_base) ? 1 : 0;
  const int need_kv = (hs_end > k_base) ? 1 : 0;
  const int need_rope = (hs_start < v_base) ? 1 : 0;
  const int bt_is_128 = (block_tokens == 128) ? 1 : 0;

  // Hoist Q and K RMSNorm weights in linear [0..63], [64..127] split-half order once per box.
  float64 wq0 = (float64)0.0f, wq1 = (float64)0.0f;
  float64 wk0 = (float64)0.0f, wk1 = (float64)0.0f;
  if (need_q) {
    const float128 wg = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, q_norm_w), SW_LINEAR);
    wq0 = wg.v1 + weight_offset;
    wq1 = wg.v2 + weight_offset;
  }
  if (need_k) {
    const float128 wg = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_b((int5){0, 0, 0, 0, 0}, k_norm_w), SW_LINEAR);
    wk0 = wg.v1 + weight_offset;
    wk1 = wg.v2 + weight_offset;
  }

  #pragma clang loop unroll(disable)
  for (int t = t_start; t < t_end; ++t) {
    const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
    // Fail closed on out-of-range positions (matching `dflash2_conv_bf16.c:234-236`):
    // skips Q update AND prevents K/V scatter from wrapping onto and corrupting live ring slots!
    if (pos < 0 || pos >= max_pos) continue;

    // Resolve paged ring KV slot ONCE per token `t` (shared across K & V heads).
    int kv_ok = 0;
    int sl = 0;
    int pb = 0;
    if (need_kv) {
      const int seq = single_seq ? 0 : s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, seq_ids));
      if (seq >= 0 && seq < num_seqs) {
        unsigned int lb_raw;
        if (bt_is_128) {
          lb_raw = ((unsigned int)pos) >> 7u;
          sl = pos & 127;
        } else {
          lb_raw = ((unsigned int)pos) / ((unsigned int)block_tokens);
          sl = (int)(((unsigned int)pos) - lb_raw * ((unsigned int)block_tokens));
        }
        unsigned int lb_u = lb_raw;
        if (ring_blocks > 0) {
          const unsigned int rb_u = (unsigned int)ring_blocks;
          lb_u = lb_raw - (lb_raw / rb_u) * rb_u;
        }
        const int lb = (int)lb_u;
        if (lb >= 0 && lb < max_blocks) {
          const int cand_pb = s_i32_ld_g(gen_addr((int5){lb, seq, 0, 0, 0}, block_table));
          if (cand_pb >= 0 && cand_pb < num_blocks) {
            pb = cand_pb;
            kv_ok = 1;
          }
        }
      }
    }

    // Hoist cos/sin FP32[64] ONCE per token `t` across all Q and K heads in this box.
    float64 cos_v = (float64)0.0f;
    float64 sin_v = (float64)0.0f;
    if (need_rope && (need_q || kv_ok)) {
      cos_v = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, cos_tab);
      sin_v = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, sin_tab);
    }

    #pragma clang loop unroll(disable)
    for (int hs = hs_start; hs < hs_end; ++hs) {
      if (hs >= v_base) {
        // Direct V-cache scatter (no norm, no RoPE).
        if (kv_ok) {
          const int hv = hs - v_base;
          const bfloat128 vv = v_bf16_ld_tnsr_b((int5){0, hv, t, 0, 0}, v_in);
          v_bf16_st_tnsr((int5){0, sl, hv, pb, 0}, v_cache, vv);
        }
        continue;
      }

      const int is_q = (hs < k_base) ? 1 : 0;
      if (!is_q && !kv_ok) continue;

      const int h = is_q ? hs : (hs - k_base);
      const int5 pin = {0, h, t, 0, 0};
      const bfloat128 x_raw = is_q ? v_bf16_ld_tnsr_b(pin, q_in) : v_bf16_ld_tnsr_b(pin, k_in);

      // Exact single shared RMSNorm-128 matching `rms_norm_bf16.c:139-153, 238-240` bit-for-bit.
      // Sum-of-squares uses exact even/odd `v_bf16_mac_acc32_b` order; elementwise scale stays in
      // linear split-half `([0..63], [64..127])` using 2-instr even/odd BF16 RHNE round-trip so
      // RoPE-128 requires ZERO extra unpack/shuffle ops!
      const float128 ss = v_bf16_mac_acc32_b(x_raw, x_raw, (float128){(float64)0.0f, (float64)0.0f});
      const float64 sum_sq = df2f_reduce_add_f32(ss.v1 + ss.v2, m4, m2, m1);
      const float64 inv = df2f_rsqrt_f32_safe(sum_sq * (1.0f / 128.0f) + epsilon);
      const float128 xf = convert_bfloat128_to_float128(x_raw, SW_LINEAR);
      float128 nf = {xf.v1 * inv, xf.v2 * inv};
      if (two_step != 0) {
        nf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(nf, SW_RHNE));
      }
      const float64 w0 = is_q ? wq0 : wk0;
      const float64 w1 = is_q ? wq1 : wk1;
      float128 rf = {nf.v1 * w0, nf.v2 * w1};

      // Exact in-register NeoX split-half RoPE-128 matching `dflash2_conv_bf16.c:243-249`!
      // (`0 <= pos < max_pos` guaranteed by loop-entry guard above.)
      rf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(rf, SW_RHNE));
      const float64 y1 = v_f32_mac_b(-rf.v2, sin_v, rf.v1 * cos_v, 0);
      const float64 y2 = v_f32_mac_b(rf.v1, sin_v, rf.v2 * cos_v, 0);
      const bfloat128 obf =
          convert_float128_to_bfloat128((float128){y1, y2}, SW_LINEAR | SW_RHNE);

      if (is_q) {
        v_bf16_st_tnsr(pin, q_out, obf);
      } else {
        v_bf16_st_tnsr((int5){0, sl, h, pb, 0}, k_cache, obf);
      }
    }
  }
}

// Mode 1: Fused DFlashGroupedConv (k=2, g=16, `stg`) + Residual Add + RMSNorm.
static inline void df2f_run_mode1(tensor x_in,
                                  tensor kproj,
                                  tensor base_k,
                                  tensor residual,
                                  tensor gamma,
                                  tensor residual_out,
                                  tensor norm_out,
                                  int side_idx,
                                  int block_size,
                                  float epsilon,
                                  float weight_offset,
                                  int num_tokens,
                                  int5 begin,
                                  int5 end,
                                  uint64 lid,
                                  uchar256 m4,
                                  uchar256 m2,
                                  uchar256 m1) {
  const int D = DF2F_DIM(x_in, 0);
  const int num_groups = D >> 4;
  const int base_d1 = DF2F_DIM(base_k, 1);
  const int base_d2 = DF2F_DIM(base_k, 2);

  int min_t = s_i32_min(DF2F_DIM(x_in, 1), DF2F_DIM(kproj, 1));
  min_t = s_i32_min(min_t, s_i32_min(DF2F_DIM(residual, 1), DF2F_DIM(residual_out, 1)));
  min_t = s_i32_min(min_t, DF2F_DIM(norm_out, 1));
  const int T = (num_tokens > 0) ? num_tokens : min_t;

  int bad = (side_idx != 0 && side_idx != 1);
  bad |= (block_size <= 0);
  bad |= (D <= 0);
  bad |= ((D & 127) != 0);
  bad |= (D > DF2F_M1_MAX_D);
  bad |= (T <= 0);
  bad |= (T > min_t);
  bad |= (DF2F_DIM(kproj, 0) < (num_groups << 2));
  bad |= (DF2F_DIM(base_k, 0) < D);
  bad |= (base_d1 < 2 || base_d1 == 3);
  bad |= (DF2F_DIM(residual, 0) < D);
  bad |= (DF2F_DIM(gamma, 0) < D);
  bad |= (DF2F_DIM(residual_out, 0) < D);
  bad |= (DF2F_DIM(norm_out, 0) < D);
  if (bad) return;

  const int t_start = s_i32_max(begin[0], 0);
  const int t_end = s_i32_min(end[0], T);
  if (t_start >= t_end) return;

  // Resolve base_k layout identically to `dflash2_conv_bf16.c:110-126`.
  int b0_d1 = 0;
  int b1_d1 = 1;
  int b_d2 = 0;
  if (base_d1 >= 4) {
    b0_d1 = side_idx << 1;
    b1_d1 = b0_d1 + 1;
  } else if (base_d2 >= 2) {
    b_d2 = side_idx;
  }

  // Dual-group index per FP32 lane with explicit intra-32B-group bit `grp_bit`.
  const uint64 dg = (lid >> 4) & 3u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 mask_lo = (uchar256)((0x80u | grp_bit | dg) * 0x01010101u);
  const uchar256 mask_hi = (uchar256)((0x80u | grp_bit | (dg + 4u)) * 0x01010101u);

  const int tap0_off = (side_idx << 1) * num_groups;
  const int tap1_off = tap0_off + num_groups;
  const int num_tiles = D >> 7;
  const int two_step = (weight_offset == 0.0f) ? 1 : 0;
  const float64 inv_width_v = df2f_rcp_dim_f32((float)D);

  const unsigned int bs_u = (unsigned int)block_size;
  const unsigned int ts_u = (unsigned int)t_start;
  int r_in_blk = (int)(ts_u - (ts_u / bs_u) * bs_u);

  #pragma clang loop unroll(disable)
  for (int t = t_start; t < t_end; ++t) {
    const int n_taps = (r_in_blk != 0) ? 2 : 1;
    float128 ss = {(float64)0.0f, (float64)0.0f};

    // Pass 1: grouped conv2 (k=2, g=16) -> exact BF16 -> + residual -> exact BF16 -> VLM + sum_sq.
    // Single shared tap body (`tap = 0..n_taps-1`) keeps .text well under 24 KiB with 0 spills!
    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int col = tile << 7;
      const int grp_base = tile << 3;
      const int5 pos = {col, t, 0, 0, 0};

      float64 y_lo = (float64)0.0f;
      float64 y_hi = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int tap = 0; tap < n_taps; ++tap) {
        const int bd1 = (tap == 0) ? b0_d1 : b1_d1;
        const int toff = (tap == 0) ? tap0_off : tap1_off;
        const float128 bv = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, bd1, b_d2, 0, 0}, base_k), SW_LINEAR);
        const float128 xv = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, t - tap, 0, 0, 0}, x_in), SW_LINEAR);
        const float128 dv =
            df2f_expand_group8_f32(kproj, (int5){toff + grp_base, t, 0, 0, 0}, mask_lo, mask_hi);
        const float64 k_lo = bv.v1 + dv.v1;
        const float64 k_hi = bv.v2 + dv.v2;
        if (tap == 0) {
          y_lo = k_lo * xv.v1;
          y_hi = k_hi * xv.v2;
        } else {
          y_lo = v_f32_mac_b(k_lo, xv.v1, y_lo, 0);
          y_hi = v_f32_mac_b(k_hi, xv.v2, y_hi, 0);
        }
      }

      // Exact intermediate BF16 matching `dflash2_conv_bf16.c:186-187` + `residual_add_rms_norm_bf16.c:96-102`.
      const bfloat128 conv_bf =
          convert_float128_to_bfloat128((float128){y_lo, y_hi}, SW_LINEAR | SW_RHNE);
      const float128 a = v_convert_bf16_to_f32_all_b(conv_bf);
      const float128 b = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(pos, residual));
      const bfloat128 rounded =
          convert_float128_to_bfloat128((float128){a.v1 + b.v1, a.v2 + b.v2}, SW_RHNE);

      g_saved[tile] = rounded;
      v_bf16_st_tnsr(pos, residual_out, rounded);
      ss = v_bf16_mac_acc32_b(rounded, rounded, ss);
    }

    const float64 total_sq = df2f_norm_sum_squares(ss, m4, m2, m1);
    const float64 inv_rms = df2f_rsqrt_f32_safe(total_sq * inv_width_v + epsilon);

    // Pass 2: normalize cached BF16 residual from VLM -> `norm_out`.
    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < num_tiles; ++tile) {
      const int col = tile << 7;
      const float128 val = v_convert_bf16_to_f32_all_b(g_saved[tile]);
      const float128 wg =
          v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, gamma));
      const bfloat128 out_bf =
          df2f_norm_scale_bf16(val, inv_rms, wg.v1 + weight_offset, wg.v2 + weight_offset, two_step);
      v_bf16_st_tnsr((int5){col, t, 0, 0, 0}, norm_out, out_bf);
    }

    if (++r_in_blk == block_size) r_in_blk = 0;
  }
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
          tensor t6,
          tensor t7,
          tensor t8,
          tensor t9,
          tensor t10,
          tensor t11,
          tensor t12,
          int mode,
          int param0,
          int param1,
          float epsilon,
          float weight_offset,
          int num_tokens) {
  int bad = (mode != DF2F_MODE_QKNORM_ROPE_SCATTER && mode != DF2F_MODE_CONV2_RES_RMSNORM);
  bad |= (num_tokens < 0);
  bad |= (!df2f_is_pos_finite_f32(epsilon));
  bad |= (!df2f_is_finite_f32(weight_offset));
  if (bad) return;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  if (mode == DF2F_MODE_QKNORM_ROPE_SCATTER) {
    df2f_run_mode0(t0, t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12,
                   param0, param1, epsilon, weight_offset, num_tokens,
                   begin, end, m4, m2, m1);
  } else {
    df2f_run_mode1(t0, t1, t2, t3, t4, t10, t11,
                   param0, param1, epsilon, weight_offset, num_tokens,
                   begin, end, lid, m4, m2, m1);
  }
}
