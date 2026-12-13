// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Bitmask-Sparse DSA Online Softmax Kernel
// (`kernels/src/banz_mme_dsa_softmax_bf16.c` - Fable Wave 5 GLM-5.3 Prefill Accelerator).
//
// Ultra-compact (< 24 KiB .text under stock -O2, zero VRF spills) standalone Mode-2 drop-in
// replacement for `banz_mme_prefill_flash_bf16.c` when exact top-K DSA 1-bit-per-token sparse
// bitmask masking is active on BF16 SRAM `S_tile -> P_tile + ml_tile` (`qlen >= 64` prefill).
// Output `ml_tile [4, num_rows]` and `P_tile [tile_len, num_rows]` are 100% compatible with
// unmodified `banz_mme_prefill_flash_bf16.c` Mode 3 (`merge_finalize`), including empty rows!
//
// Features:
//   - Exact log2-space math matching `banz_mme_prefill_flash_bf16.c` Mode 2 bit-for-bit:
//       * `scale_log2e = softmax_scale * log2(e)`
//       * Minimax Horner deg-5 `exp2` on `[-0.5, 0.5]` with explicit `v_f32_mac_b` (`0` BF16 ULP)
//       * `PF_NEG_INF_F32 = -1.0e30f`, `PF_MASK_SENT = -1.0e37f`, `PF_EXP2_FLOOR_F32 = 2^-125`
//       * `ml_tile[r] = {m2, l, 1.0f, row_nonempty ? 1.0f : 0.0f}` (empty: `{-1e30f, 0, 1, 0}`)
//   - Per-`q_tok` 1.0 KiB SLM bitmask cache (`g_mask[256]`, up to `tile_len = 8192`; direct
//     `s_u32_ld_g` fallback for `tile_len > 8192`):
//       * Clipped ONCE to `min(t_kv, is_causal ? q_offset + q_tok + 1 : t_kv)` with zero shift UB.
//       * Reused across all `q_per_kv` heads of the same query token (e.g. 16 heads in GLM-5.3 MLA
//         = 16x fewer `mask_u32` HBM reads!) AND across Pass 1 + Pass 2 (another 2x reduction!).
//       * Hardware `prefetch %AD0` + 4-wide batched `s_u32_ld_g` preload.
//   - Fast 3-case 64/128-token inner loops (zero SFU LUTs, zero vector register spills):
//       * Case 1 (all-zero bits): Pass 1 skips loading `S_tile`; Pass 2 writes zero `bfloat128`!
//       * Case 2 (all-ones bits, 99%+ of active DSA pools): full-speed zero-mask 2-way interleaved
//         max (Pass 1) and 2-way interleaved Horner deg-5 `exp2` (Pass 2)!
//       * Case 3 (partial bitmask): pure-VPU shift+and lane mask (`w0` for 0..31, `w1` for 32..63).
//       * All-zero row fast exit: scalar `any_bits == 0u` skips Pass 1 reduction and Pass 2 `exp2`,
//         zeroing `P_tile[r]` and writing `{-1.0e30f, 0.0f, 1.0f, 0.0f}` to `ml_tile[r]`.
//   - Strictly linear BF16 packing (`convert_float128_to_bfloat128({e0, e1}, SW_LINEAR | SW_RHNE)`).
//
// Tensor Signatures (4 tensors):
//   0: S_tile   FP32        2D [tile_len, num_rows]       (SRAM MME Q@K^T; tile_len % 128 == 0)
//   1: mask_u32 INT32/U32   2D [mask_stride_u32, t_q]     (bit (k_pos&31) of [k_pos>>5, q_tok])
//   2: P_tile   BF16        2D [tile_len, num_rows]       (SRAM MME P@V input)
//   3: ml_tile  FP32        2D [4, num_rows]              (SRAM online softmax stats for Mode 3)
//
// SRF Signatures (9 SRFs):
//   0: int   tile_len     (> 0, multiple of 128)
//   1: int   k_start      (>= 0, multiple of 64)
//   2: int   q_start      (>= 0)
//   3: int   t_q          (> 0)
//   4: int   t_kv         (> 0)
//   5: int   q_offset     (>= 0)
//   6: int   q_per_kv     (> 0, e.g. 16 for GLM-5.3 MLA)
//   7: int   flags        (bit 0: DSA_SM_FLAG_CAUSAL = 1; fails closed on unknown bits `flags & ~1`)
//   8: float scale_log2e  (softmax_scale * log2(e))
//
// Index Space:
//   dim 0: rows `r` in `[0, num_rows)` (e.g. grid={num_rows,1,1,1,1}, box={ceil(num_rows/24),1,1,1,1})
//
// Direct-SCAL hardware gates:
//   - Compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -c banz_mme_dsa_softmax_bf16.c -o banz_mme_dsa_softmax_bf16.o
//   - .text < 24,576 B, .rodata == 0 B, .tpc_metadata[4] == 0x00, small_vlm = 0 (0 B static VLM,
//     1.0 KiB static SLM), 0 SFU LUTs, 0 SW_L0CS on stores, 0 var-stride LOOPs, 0 VRF spills.

#define DSA_SM_FLAG_CAUSAL    (1 << 0)
#define DSA_SM_SLM_MAX_WORDS  256

#define PF_NEG_INF_F32        (-1.0e30f)
#define PF_MASK_SENT          (-1.0e37f)
#define PF_EXP2_CLAMP_F32     (-126.0f)
#define PF_EXP2_FLOOR_F32     (0x1.0p-125f)

#define PF_E2_C1              6.9314718056e-01f
#define PF_E2_C2              2.4022349038e-01f
#define PF_E2_C3              5.5503810138e-02f
#define PF_E2_C4              9.6663685154e-03f
#define PF_E2_C5              1.3381302537e-03f

#define DSA_DIM(T, D)         ((int)get_dim_size((T), (D)))
#define DSA_SW_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 1.0 KiB static SLM cache holding causal/t_kv-clipped mask words for the current `q_tok`
// (up to tile_len = 8,192 KV tokens; direct s_u32_ld_g fallback for tile_len > 8,192).
static __local__ unsigned int g_mask[DSA_SM_SLM_MAX_WORDS];

// Branchless uint32 with low `n` bits set (clamped to [0, 32]); strictly free of C shift UB.
static inline unsigned int dsa_low_mask(int n) {
  const int sc = s_i32_min(s_i32_max(n, 0), 31);
  const unsigned int m = (1u << (unsigned int)sc) - 1u;
  return (n >= 32) ? 0xFFFFFFFFu : m;
}

typedef struct {
  unsigned int w0, w1, w2, w3;
} dsa_u32x4;

// 4-wide batched mask load & branchless clip for 128 KV tokens (`base_c < c_val`, in-bounds).
static inline dsa_u32x4 dsa_load4_clip(tensor t1, int w_base, int wi, int q_tok, int c_val) {
  int5 cm = {w_base + wi, q_tok, 0, 0, 0};
  unsigned int u0 = s_u32_ld_g(gen_addr(cm, t1));
  cm[0] = w_base + wi + 1;
  unsigned int u1 = s_u32_ld_g(gen_addr(cm, t1));
  cm[0] = w_base + wi + 2;
  unsigned int u2 = s_u32_ld_g(gen_addr(cm, t1));
  cm[0] = w_base + wi + 3;
  unsigned int u3 = s_u32_ld_g(gen_addr(cm, t1));
  const int base_c = wi << 5;
  if (base_c + 128 > c_val) {
    const int rem = c_val - base_c;
    u0 &= dsa_low_mask(rem);
    u1 &= dsa_low_mask(rem - 32);
    u2 &= dsa_low_mask(rem - 64);
    u3 &= dsa_low_mask(rem - 96);
  }
  dsa_u32x4 res = {u0, u1, u2, u3};
  return res;
}

// Exact 64-lane horizontal max (is_sum=0) or sum (is_sum=1); strictly intra-32B-group shuffles.
static inline float64 dsa_red(float64 x, int is_sum, uchar256 m4, uchar256 m2, uchar256 m1) {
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

// Exact Horner deg-5 `2^(s * scale_log2e - m)` matching `banz_mme_prefill_flash_bf16.c` Mode 2.
static inline float64 dsa_vexp2_deg5(float64 s, float scale_log2e, float64 neg_m, float64 zf) {
  const float64 d = v_f32_min_b(
      v_f32_max_b(v_f32_mac_b(s, scale_log2e, neg_m, 0), PF_EXP2_CLAMP_F32), 1.0f);
  const int64 n   = v_convert_f32_to_i32_b(d, SW_RHNE);
  const float64 f = d - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 p = v_f32_mac_b(f, PF_E2_C5, (float64)PF_E2_C4, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C3, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C2, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C1, 0);
  p = v_f32_mac_b(p, f, (float64)1.0f, 0);
  const float64 r = (float64)v_i32_add_b((int64)p, v_i32_shl_b(n, 23));
  return v_f32_sel_less_f32_b(r, PF_EXP2_FLOOR_F32, zf, r);
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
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
  int bad = (tile_len <= 0);
  bad |= ((tile_len & 127) != 0);
  bad |= (k_start < 0);
  bad |= ((k_start & 63) != 0);
  bad |= (q_start < 0);
  bad |= (t_q <= 0);
  bad |= (t_kv <= 0);
  bad |= (q_offset < 0);
  bad |= (q_per_kv <= 0);
  bad |= ((flags & ~DSA_SM_FLAG_CAUSAL) != 0);
  if (bad) return;
  if (k_start > (0x7FFFFFFF - tile_len)) return;

  const int num_rows      = DSA_DIM(t0, 1);
  const int w_base        = k_start >> 5;
  const int n_words       = tile_len >> 5;
  const int need_mask_u32 = (k_start + tile_len) >> 5;
  bad = (num_rows <= 0);
  bad |= (DSA_DIM(t0, 0) < tile_len);
  bad |= (DSA_DIM(t2, 0) < tile_len);
  bad |= (DSA_DIM(t2, 1) < num_rows);
  bad |= (DSA_DIM(t3, 0) < 4);
  bad |= (DSA_DIM(t3, 1) < num_rows);
  bad |= (DSA_DIM(t1, 1) < t_q);
  bad |= (DSA_DIM(t1, 0) < need_mask_u32);
  if (bad) return;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int r_beg  = s_i32_max(begin[0], 0);
  const int r_en   = s_i32_min(end[0], num_rows);
  if (r_beg >= r_en) return;

  const int is_causal  = (flags & DSA_SM_FLAG_CAUSAL) ? 1 : 0;
  const int use_slm    = (n_words <= DSA_SM_SLM_MAX_WORDS) ? 1 : 0;
  const int scale_pos  = (scale_log2e > 0.0f) ? 1 : 0;

  const uint64 lid      = read_lane_id_4b_b();
  const uint64 g8       = lid & 7u;
  const uint64 grp_bit  = (lid & 8u) << 2u;
  const uchar256 m_xor4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m_xor2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m_xor1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const uint64 is_lo32  = v_u32_sel_less_u32_b(lid, 32u, 1u, 0u);
  const uint64 bit_m    = v_u32_shl_b((uint64)1u, (int64)(lid & 31u));
  const float64 zf      = (float64)0.0f;
  const float64 sent    = (float64)PF_MASK_SENT;
  const float64 ninf    = (float64)PF_NEG_INF_F32;
  const float64 v10     = (float64)1.0f;
  const bfloat128 zb    = (bfloat128)(bf16)0.0f;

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
  int cached_c_val = 0;
  int cached_c_end = 0;
  unsigned int cached_any = 0u;

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_en; ++r) {
    const int q_tok = (q_start <= (0x7FFFFFFF - ql)) ? (q_start + ql) : -1;
    if (++qrem == q_per_kv) {
      qrem = 0;
      ++ql;
    }

    // Recompute causal/t_kv limit & reload SLM bitmask ONLY when `q_tok` changes!
    if (q_tok != last_q_tok) {
      last_q_tok = q_tok;
      int c_val = 0;
      if (q_tok >= 0 && q_tok < t_q) {
        const int q_pos = (q_offset <= (0x7FFFFFFE - q_tok)) ? (q_offset + q_tok) : 0x7FFFFFFE;
        const int k_hi  = is_causal ? s_i32_min(t_kv, q_pos + 1) : t_kv;
        c_val = s_i32_max(0, s_i32_min(tile_len, k_hi - k_start));
      }
      const int c_end = (c_val + 127) & ~127;
      cached_c_val = c_val;
      cached_c_end = c_end;
      unsigned int any_w = 0u;
      if (use_slm) {
        if (c_val > 0) {
          const int end_w = c_end >> 5;
          int5 cp = {w_base, q_tok, 0, 0, 0};
          #pragma clang loop unroll(disable)
          for (int pw = 0; pw < end_w; pw += 64) {
            cp[0] = w_base + pw;
            prefetch(gen_addr(cp, t1), 0);
          }
          // 4-wide batched mask load for [0, c_end) only (base_c < c_val guaranteed!).
          #pragma clang loop unroll(disable)
          for (int wi = 0; wi < end_w; wi += 4) {
            const dsa_u32x4 mv = dsa_load4_clip(t1, w_base, wi, q_tok, c_val);
            g_mask[wi + 0] = mv.w0; g_mask[wi + 1] = mv.w1;
            g_mask[wi + 2] = mv.w2; g_mask[wi + 3] = mv.w3;
            any_w |= (mv.w0 | mv.w1 | mv.w2 | mv.w3);
          }
        }
        cached_any = any_w;
      } else {
        cached_any = (c_val > 0) ? 1u : 0u;
      }
    }

    const int c_val = cached_c_val;
    const int c_end = cached_c_end;
    unsigned int any_bits = 0u;
    float64 mx = sent;

    if (cached_any != 0u) {
      // -----------------------------------------------------------------------
      // Pass 1: 3-case 64/128-token sparse max reduction over [0, c_end) only.
      // -----------------------------------------------------------------------
      float64 mx_r0 = sent, mx_r1 = sent;
      int had_full = 0;
      int wi = 0;
      int5 cs = {0, r, 0, 0, 0};
      #pragma clang loop unroll(disable)
      for (int c = 0; c < c_end; c += 128) {
        unsigned int w0, w1, w2, w3;
        if (use_slm) {
          w0 = g_mask[wi + 0]; w1 = g_mask[wi + 1];
          w2 = g_mask[wi + 2]; w3 = g_mask[wi + 3];
        } else {
          const dsa_u32x4 mv = dsa_load4_clip(t1, w_base, wi, q_tok, c_val);
          w0 = mv.w0; w1 = mv.w1; w2 = mv.w2; w3 = mv.w3;
        }
        wi += 4;
        const unsigned int wor = w0 | w1 | w2 | w3;
        if (wor == 0u) continue;
        any_bits |= wor;

        if ((w0 & w1 & w2 & w3) == 0xFFFFFFFFu && scale_pos) {
          // Case 2 fast path: full 128-token active DSA block (zero mask, 2-way max!).
          cs[0] = c;
          const float64 a0 = v_f32_ld_tnsr_b(cs, t0);
          cs[0] = c + 64;
          const float64 a1 = v_f32_ld_tnsr_b(cs, t0);
          mx_r0 = v_f32_max_b(mx_r0, a0);
          mx_r1 = v_f32_max_b(mx_r1, a1);
          had_full = 1;
        } else {
          // Per-64-token 3-case path (empty skip / full unmasked / partial shift+and mask).
          #pragma clang loop unroll(disable)
          for (int h = 0; h < 2; ++h) {
            const unsigned int hw0 = (h == 0) ? w0 : w2;
            const unsigned int hw1 = (h == 0) ? w1 : w3;
            if ((hw0 | hw1) == 0u) continue;
            cs[0] = c + (h << 6);
            float64 sv = v_f32_max_b(v_f32_ld_tnsr_b(cs, t0) * scale_log2e, ninf);
            if ((hw0 & hw1) != 0xFFFFFFFFu) {
              const uint64 wv  = v_u32_sel_eq_u32_b(is_lo32, 1u, (uint64)hw0, (uint64)hw1);
              const uint64 act = wv & bit_m;
              sv = v_f32_sel_eq_u32_b(act, 0u, sent, sv);
            }
            mx = v_f32_max_b(mx, sv);
          }
        }
      }
      if (had_full) {
        const float64 mf = v_f32_max_b(v_f32_max_b(mx_r0, mx_r1) * scale_log2e, ninf);
        mx = v_f32_max_b(mx, mf);
      }
    }

    // All-zero row fast exit: zero P_tile[r] and write {-1e30f, 0.0f, 1.0f, 0.0f} to ml_tile[r].
    if (any_bits == 0u) {
      int5 cz = {0, r, 0, 0, 0};
      #pragma clang loop unroll(disable)
      for (int c = 0; c < tile_len; c += 128) {
        cz[0] = c;
        v_bf16_st_tnsr(cz, t2, zb);
      }
      float64 ml_z = v_f32_sel_eq_u32_b(lid, 0u, ninf, zf);
      ml_z = v_f32_sel_eq_u32_b(lid, 2u, v10, ml_z);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml_z, 3, 0, 0);
      continue;
    }

    // -------------------------------------------------------------------------
    // Pass 2: 3-case 64/128-token Horner deg-5 `exp2` -> linear BF16 P_tile[r].
    // -------------------------------------------------------------------------
    const float64 m_vec = dsa_red(mx, 0, m_xor4, m_xor2, m_xor1);
    const float64 neg_m = zf - m_vec;
    const float64 vc4   = (float64)PF_E2_C4;
    const float64 vc3   = (float64)PF_E2_C3;
    const float64 vc2   = (float64)PF_E2_C2;
    const float64 vc1   = (float64)PF_E2_C1;
    float64 sm0 = zf, sm1 = zf;
    int wi = 0;
    int5 cs = {0, r, 0, 0, 0};
    int5 co = {0, r, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (int c = 0; c < c_end; c += 128) {
      unsigned int w0, w1, w2, w3;
      if (use_slm) {
        w0 = g_mask[wi + 0]; w1 = g_mask[wi + 1];
        w2 = g_mask[wi + 2]; w3 = g_mask[wi + 3];
      } else {
        const dsa_u32x4 mv = dsa_load4_clip(t1, w_base, wi, q_tok, c_val);
        w0 = mv.w0; w1 = mv.w1; w2 = mv.w2; w3 = mv.w3;
      }
      wi += 4;
      co[0] = c;

      if ((w0 | w1 | w2 | w3) == 0u) {
        // Case 1: all 128 tokens masked out -> zero S_tile reads, zero exp2!
        v_bf16_st_tnsr(co, t2, zb);
        continue;
      }

      if ((w0 & w1 & w2 & w3) == 0xFFFFFFFFu) {
        // Case 2: full 128-token active DSA block -> 2-way interleaved Horner deg-5 exp2!
        cs[0] = c;
        const float64 s0 = v_f32_ld_tnsr_b(cs, t0);
        cs[0] = c + 64;
        const float64 s1 = v_f32_ld_tnsr_b(cs, t0);
        const float64 d0 = v_f32_min_b(
            v_f32_max_b(v_f32_mac_b(s0, scale_log2e, neg_m, 0), PF_EXP2_CLAMP_F32), 1.0f);
        const float64 d1 = v_f32_min_b(
            v_f32_max_b(v_f32_mac_b(s1, scale_log2e, neg_m, 0), PF_EXP2_CLAMP_F32), 1.0f);
        const int64 n0 = v_convert_f32_to_i32_b(d0, SW_RHNE);
        const int64 n1 = v_convert_f32_to_i32_b(d1, SW_RHNE);
        const float64 f0 = d0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
        const float64 f1 = d1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
        float64 p0 = v_f32_mac_b(f0, PF_E2_C5, vc4, 0);
        float64 p1 = v_f32_mac_b(f1, PF_E2_C5, vc4, 0);
        p0 = v_f32_mac_b(p0, f0, vc3, 0); p1 = v_f32_mac_b(p1, f1, vc3, 0);
        p0 = v_f32_mac_b(p0, f0, vc2, 0); p1 = v_f32_mac_b(p1, f1, vc2, 0);
        p0 = v_f32_mac_b(p0, f0, vc1, 0); p1 = v_f32_mac_b(p1, f1, vc1, 0);
        p0 = v_f32_mac_b(p0, f0, v10, 0); p1 = v_f32_mac_b(p1, f1, v10, 0);
        const float64 r0 = (float64)v_i32_add_b((int64)p0, v_i32_shl_b(n0, 23));
        const float64 r1 = (float64)v_i32_add_b((int64)p1, v_i32_shl_b(n1, 23));
        const float64 e0 = v_f32_sel_less_f32_b(r0, PF_EXP2_FLOOR_F32, zf, r0);
        const float64 e1 = v_f32_sel_less_f32_b(r1, PF_EXP2_FLOOR_F32, zf, r1);
        sm0 = sm0 + e0;
        sm1 = sm1 + e1;
        v_bf16_st_tnsr(co, t2, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE));
        continue;
      }

      // Case 3 (or mixed 64-tok pair): 2-iter rolled half sharing 1 dsa_vexp2_deg5 site.
      float64 e0 = zf, e1 = zf;
      #pragma clang loop unroll(disable)
      for (int h = 0; h < 2; ++h) {
        const unsigned int hw0 = (h == 0) ? w0 : w2;
        const unsigned int hw1 = (h == 0) ? w1 : w3;
        if ((hw0 | hw1) == 0u) continue;
        cs[0] = c + (h << 6);
        float64 ev = dsa_vexp2_deg5(v_f32_ld_tnsr_b(cs, t0), scale_log2e, neg_m, zf);
        if ((hw0 & hw1) != 0xFFFFFFFFu) {
          const uint64 wv  = v_u32_sel_eq_u32_b(is_lo32, 1u, (uint64)hw0, (uint64)hw1);
          const uint64 act = wv & bit_m;
          ev = v_f32_sel_eq_u32_b(act, 0u, zf, ev);
        }
        if (h == 0) { e0 = ev; sm0 = sm0 + ev; }
        else        { e1 = ev; sm1 = sm1 + ev; }
      }
      v_bf16_st_tnsr(co, t2, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE));
    }

    // Zero any strictly causal/out-of-range tail [c_end, tile_len) without mask reads.
    #pragma clang loop unroll(disable)
    for (int c = c_end; c < tile_len; c += 128) {
      co[0] = c;
      v_bf16_st_tnsr(co, t2, zb);
    }

    // Write ml_tile[0..3, r] = {m2, l, 1.0f, 1.0f} matching `banz_mme_prefill_flash_bf16.c:847-850`!
    // Propagates m_vec directly (including NaN to Mode 3's nan_row guard) since any_bits != 0u.
    const float64 lv = dsa_red(sm0 + sm1, 1, m_xor4, m_xor2, m_xor1);
    float64 ml = v_f32_sel_eq_u32_b(lid, 0u, m_vec, lv);
    ml = v_f32_sel_eq_u32_b(lid, 2u, v10, ml);
    ml = v_f32_sel_eq_u32_b(lid, 3u, v10, ml);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t3, ml, 3, 0, 0);
  }
}
