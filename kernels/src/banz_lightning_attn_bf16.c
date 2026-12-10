// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Lightning Attention Kernel (BF16 I/O, FP32 State)
// (`kernels/src/banz_lightning_attn_bf16.c`, Kernel #80, MiniMax M3.1 G1+G2 primitive).
//
// Pure-VPU / SPU implementation with static per-head exponential decay slope `slope[h] >= 0`
// (`gamma_h = exp(-slope[h])`, NO delta rule, NO dynamic gate tensor, ZERO SFU LUTs):
//   - Recurrence (Mode 0, decode & (1+K) sequential verify with optional CoW rollback):
//       S_t = exp(-slope[h]) * S_{t-1} + k_t^T v_t
//       o_t = (q_t * q_scale) S_t
//   - Chunked prefill (Mode 1, chunk_size in {16, 32, 64}, algebraically identical to Mode 0):
//       o_i = sum_{j=0}^{i} ((q_i * q_scale) . k_j) * exp(-slope[h] * (i - j)) * v_j
//           + exp(-slope[h] * (i + 1)) * (q_i * q_scale) S_prev
//       S_out = exp(-slope[h] * clen) * S_prev
//             + sum_{i=0}^{clen-1} exp(-slope[h] * (clen - 1 - i)) * k_i^T v_i
//     Per-head slopes and chunk decay factors live in static SLM (`1,284 B`); chunk outputs
//     accumulate in FP32 inside static VLM (`32 KiB`) with cached BF16 `V` (`16 KiB`, `48 KiB`
//     total VLM safely inside unlocked 64 KiB Big-VLM) and round once to BF16 at final store.
//   - WY-style MME prep (Mode 2, optional `ModelKind::kLightningSlope = 2u` bridge):
//       t6 q_g    [D_k, C, n_chunks * H_q] BF16: q * q_scale * exp(-slope[h] * (i + 1))
//       t7 k_end  [D_k, C, n_chunks * H_q] BF16: k * exp(-slope[h] * (clen - 1 - i))
//       t8 d_mask [C, C, H_q]              BF16: lower-tri exp(-slope[h] * (i - j)), 0 upper
//       t5 state_out [>=1, >=1, H_q, >=1]  FP32: [0,0,h,0] = exp(-slope[h] * C);
//                                                [1,0,h,0] = exp(-slope[h] * last_clen) if dim0>=2
//
// Supported geometry:
//   - 1 <= D_k <= 128, 1 <= D_v <= 128 (covers synth D=64 and production MiniMax M3.1 D=128).
//   - 1 <= H_q <= 256, 1 <= H_kv <= H_q, H_q % H_kv == 0 (MHA and GQA broadcast).
//   - Mode 0/1 flags:
//       bit 0 LA_FLAG_COW_SLOTS    (1): read {src_slot, dst_slot, has_init} from slot_map[0..2, b]
//       bit 1 LA_FLAG_HAS_INIT     (2): initialize from state_in[..., src_slot] (when !COW_SLOTS)
//       bit 2 LA_FLAG_WRITE_STATE  (4): write final state to state_out[..., dst_slot]
//       bit 3 LA_FLAG_COW_PER_STEP (8): Mode 0 only, write step t state to dst_slot + t
//     Reserved flag bits (~0x0F), negative/NaN/Inf slopes, non-finite q_scale, or bad tensor dims
//     return early (fail-closed) with zero memory writes.
//   - Aliasing contract: active batch items must use disjoint dst_slot ranges; state_in may alias
//     state_out with src_slot == dst_slot (in-place update). When LA_FLAG_WRITE_STATE is 0 (and
//     LA_FLAG_COW_PER_STEP is 0 in Mode 0), multi-step Mode 0 (steps > 1) and multi-chunk Mode 1
//     (seq_len > chunk_size) fail closed instead of mutating state_out.
//
// Tensors (9):
//   t0: q         BF16  [D_k, H_q, T_total]
//   t1: k         BF16  [D_k, H_kv, T_total]
//   t2: v         BF16  [D_v, H_q, T_total]
//   t3: slopes    FP32  [H_q]
//   t4: state_in  FP32  [D_v, D_k, H_q, num_slots_in]
//   t5: state_out FP32  [D_v, D_k, H_q, num_slots_out]
//   t6: out       BF16  [D_v, H_q, T_total] (Modes 0,1) | q_g BF16 [D_k, C, n_chunks*H_q] (Mode 2)
//   t7: slot_map  INT32 [3, B] (Modes 0,1 if COW_SLOTS) | k_end BF16 [D_k, C, n_chunks*H_q] (Mode 2)
//   t8: aux_out   dummy (Modes 0,1) | d_mask BF16 [C, C, H_q] (Mode 2)
//
// SRFs (9):
//   0: int mode         (0 = decode/recurrent, 1 = chunked prefill, 2 = WY MME prep)
//   1: int h_q          (1..256)
//   2: int h_kv         (1..h_q, divides h_q)
//   3: int seq_len      (Mode 0: steps_per_seq >= 1; Mode 1/2: tokens_per_seq >= 1)
//   4: int chunk_size   (Mode 0: batch >= 1; Mode 1/2: chunk length in {16, 32, 64})
//   5: int src_slot     (default source slot when !LA_FLAG_COW_SLOTS)
//   6: int dst_slot     (default destination slot when !LA_FLAG_COW_SLOTS)
//   7: int flags        (bitmask of LA_FLAG_*)
//   8: float q_scale    (finite query multiplier, e.g. 1.0f / sqrt(D_k))
//
// Index space:
//   Mode 0: grid = {h_q, batch, 1},    box = {1, 1, 1}
//   Mode 1: grid = {h_q, batch, 1},    box = {1, 1, 1}  (batch = dim2(q) / seq_len, usually 1)
//   Mode 2: grid = {h_q, n_chunks, 1}, box = {1, 1, 1}
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Icommon -c banz_lightning_attn_bf16.c -o banz_lightning_attn_bf16.o

#include "../common/tpc_math_safe.h"

#define LA_MAX_HEADS 256
#define LA_MAX_DIM   128
#define LA_MAX_CHUNK 64

#define LA_FLAG_COW_SLOTS    (1 << 0)
#define LA_FLAG_HAS_INIT     (1 << 1)
#define LA_FLAG_WRITE_STATE  (1 << 2)
#define LA_FLAG_COW_PER_STEP (1 << 3)
#define LA_VALID_FLAGS       0x0F

#define LA_DIM(T, D) ((int)get_dim_size((T), (D)))
#define LA_SW_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ float g_la_slopes[LA_MAX_HEADS];
static __local__ float g_la_dec[LA_MAX_CHUNK + 1];
static __local__ float64 g_la_o[LA_MAX_CHUNK * 2];
static __local__ bfloat128 g_la_v[LA_MAX_CHUNK];

static inline int la_is_finite_f32(float x) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = x;
  return ((v.u & 0x7FFFFFFFu) < 0x7F800000u) ? 1 : 0;
}

static inline int la_is_nonneg_finite_f32(float x) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = x;
  return (((v.u & 0x80000000u) == 0u && v.u < 0x7F800000u) || v.u == 0x80000000u) ? 1 : 0;
}

static inline float la_ld_bf16_scalar(tensor t, int5 coord) {
  const bf16 raw = s_bf16_ld_g(gen_addr(coord, t));
  return s_convert_bf16_to_f32(raw);
}

static inline bfloat128 la_ld_bf128_raw(tensor t, int5 coord, int d) {
  if (d == 128) {
    return v_bf16_ld_tnsr_b(coord, t);
  }
  return v_bf16_ld_tnsr_partial_b(coord, t, (char)(d - 1), 0);
}

static inline float128 la_unpack_bf128(bfloat128 raw, int d, int64 lanes) {
  float128 out = convert_bfloat128_to_float128(raw, SW_LINEAR);
  if (d < 128) {
    out.v1 = v_f32_sel_less_i32_b(lanes, d, out.v1, 0.0f);
    out.v2 = (d > 64) ? v_f32_sel_less_i32_b(lanes + 64, d, out.v2, 0.0f) : (float64)0.0f;
  }
  return out;
}

static inline float128 la_ld_bf128(tensor t, int5 coord, int d, int64 lanes) {
  return la_unpack_bf128(la_ld_bf128_raw(t, coord, d), d, lanes);
}

static inline void la_st_bf128(tensor t, int5 coord, float64 v0, float64 v1, int d) {
  const float128 pair = {v0, v1};
  const bfloat128 bv = convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE);
  if (d == 128) {
    v_bf16_st_tnsr(coord, t, bv);
  } else {
    v_bf16_st_tnsr_partial(coord, t, bv, (char)(d - 1), 0);
  }
}

static inline float128 la_ld_state_row(tensor st, int dk, int h, int slot, int d_v, int64 lanes) {
  float64 s0 = (float64)0.0f;
  float64 s1 = (float64)0.0f;
  if (d_v == 128) {
    s0 = v_f32_ld_tnsr_b((int5){0, dk, h, slot, 0}, st);
    s1 = v_f32_ld_tnsr_b((int5){64, dk, h, slot, 0}, st);
  } else {
    const int n0 = s_i32_min(64, d_v);
    s0 = v_f32_ld_tnsr_partial_b((int5){0, dk, h, slot, 0}, st, (char)(n0 - 1), 0);
    if (n0 < 64) {
      s0 = v_f32_sel_less_i32_b(lanes, n0, s0, 0.0f);
    }
    if (d_v > 64) {
      const int n1 = d_v - 64;
      s1 = v_f32_ld_tnsr_partial_b((int5){64, dk, h, slot, 0}, st, (char)(n1 - 1), 0);
      if (n1 < 64) {
        s1 = v_f32_sel_less_i32_b(lanes, n1, s1, 0.0f);
      }
    }
  }
  const float128 res = {s0, s1};
  return res;
}

static inline void la_st_state_row(tensor st, int dk, int h, int slot,
                                   float64 s0, float64 s1, int d_v) {
  if (d_v == 128) {
    v_f32_st_tnsr((int5){0, dk, h, slot, 0}, st, s0);
    v_f32_st_tnsr((int5){64, dk, h, slot, 0}, st, s1);
  } else {
    const int n0 = s_i32_min(64, d_v);
    v_f32_st_tnsr_partial((int5){0, dk, h, slot, 0}, st, s0, (char)(n0 - 1), 0);
    if (d_v > 64) {
      const int n1 = d_v - 64;
      v_f32_st_tnsr_partial((int5){64, dk, h, slot, 0}, st, s1, (char)(n1 - 1), 0);
    }
  }
}

static inline float64 la_red_sum_bcast(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, LA_SW_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline void la_fill_decays(float slope_h, int count) {
  g_la_dec[0] = 1.0f;
  #pragma clang loop unroll(disable)
  for (int m = 1; m <= count; ++m) {
    const float mf = s_convert_i32_to_f32(m, SW_RHNE);
    g_la_dec[m] = tpc_scalar_exp_f32_safe(-slope_h * mf);
  }
}

static inline int la_state_dims_ok(tensor st, int d_v, int d_k, int h_q) {
  return (LA_DIM(st, 0) >= d_v && LA_DIM(st, 1) >= d_k &&
          LA_DIM(st, 2) >= h_q && LA_DIM(st, 3) > 0) ? 1 : 0;
}

void main(tensor q,
          tensor k,
          tensor v,
          tensor slopes,
          tensor state_in,
          tensor state_out,
          tensor out,
          tensor slot_map,
          tensor aux_out,
          int mode,
          int h_q,
          int h_kv,
          int seq_len,
          int chunk_size,
          int src_slot,
          int dst_slot,
          int flags,
          float q_scale) {
  if ((mode != 0 && mode != 1 && mode != 2) || (flags & ~LA_VALID_FLAGS) != 0) {
    return;
  }
  if (!la_is_finite_f32(q_scale)) {
    return;
  }
  if (h_q <= 0 || h_q > LA_MAX_HEADS || h_kv <= 0 || h_kv > h_q || (h_q % h_kv) != 0 ||
      seq_len <= 0) {
    return;
  }

  const int d_k = LA_DIM(q, 0);
  const int q_d1 = LA_DIM(q, 1);
  const int q_d2 = LA_DIM(q, 2);
  const int k_d0 = LA_DIM(k, 0);
  const int k_d1 = LA_DIM(k, 1);
  const int k_d2 = LA_DIM(k, 2);
  if (d_k <= 0 || d_k > LA_MAX_DIM || q_d1 < h_q || k_d0 < d_k || k_d1 < h_kv ||
      LA_DIM(slopes, 0) < h_q) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int h_beg = s_i32_max(begin[0], 0);
  const int h_end = s_i32_min(end[0], h_q);
  if (h_beg >= h_end) {
    return;
  }

  // Load owned per-head static slopes into SLM once and fail closed on negative/NaN/Inf slope.
  #pragma clang loop unroll(disable)
  for (int h = h_beg; h < h_end; ++h) {
    const float sh = s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, slopes));
    if (!la_is_nonneg_finite_f32(sh)) {
      return;
    }
    g_la_slopes[h] = (sh == 0.0f) ? 0.0f : sh;
  }

  const int gqa_group = h_q / h_kv;
  const uint64 lid = read_lane_id_4b_b();
  const int64 lanes = (int64)lid;
  const uint64 g8 = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf = (float64)0.0f;

  // ---------------------------------------------------------------------------
  // Mode 2: WY-style MME prep (q_g, k_end, lower-triangular d_mask, decay_end).
  // ---------------------------------------------------------------------------
  if (mode == 2) {
    if (flags != 0) {
      return;
    }
    const int cs = chunk_size;
    if (cs != 16 && cs != 32 && cs != 64) {
      return;
    }
    if (q_d2 < seq_len || k_d2 < seq_len) {
      return;
    }
    const int n_chunks = ((seq_len - 1) / cs) + 1;
    const int total_ch = (n_chunks <= 2147483647 / h_q) ? (n_chunks * h_q) : -1;
    if (total_ch <= 0 ||
        LA_DIM(out, 0) < d_k || LA_DIM(out, 1) < cs || LA_DIM(out, 2) < total_ch ||
        LA_DIM(slot_map, 0) < d_k || LA_DIM(slot_map, 1) < cs || LA_DIM(slot_map, 2) < total_ch ||
        LA_DIM(aux_out, 0) < cs || LA_DIM(aux_out, 1) < cs || LA_DIM(aux_out, 2) < h_q ||
        LA_DIM(state_out, 0) < 1 || LA_DIM(state_out, 1) < 1 ||
        LA_DIM(state_out, 2) < h_q || LA_DIM(state_out, 3) < 1) {
      return;
    }
    const int write_last_dec = (LA_DIM(state_out, 0) >= 2) ? 1 : 0;
    const int last_rem = seq_len - (n_chunks - 1) * cs;
    const int c_beg = s_i32_max(begin[1], 0);
    const int c_end = s_i32_min(end[1], n_chunks);
    const float64 qsc_v = (float64)q_scale;

    #pragma clang loop unroll(disable)
    for (int h = h_beg; h < h_end; ++h) {
      const int kv_h = (h_kv == 1) ? 0 : (h / gqa_group);
      la_fill_decays(g_la_slopes[h], cs);
      #pragma clang loop unroll(disable)
      for (int ch = c_beg; ch < c_end; ++ch) {
        const int t_base = ch * cs;
        const int clen = s_i32_min(cs, seq_len - t_base);
        const int slice = h * n_chunks + ch;
        #pragma clang loop unroll(disable)
        for (int i = 0; i < cs; ++i) {
          if (i < clen) {
            const float128 qi = la_ld_bf128(q, (int5){0, h, t_base + i, 0, 0}, d_k, lanes);
            const float128 ki = la_ld_bf128(k, (int5){0, kv_h, t_base + i, 0, 0}, d_k, lanes);
            const float64 qg_sc = qsc_v * (float64)g_la_dec[i + 1];
            const float64 ke_sc = (float64)g_la_dec[clen - 1 - i];
            la_st_bf128(out, (int5){0, i, slice, 0, 0}, qi.v1 * qg_sc, qi.v2 * qg_sc, d_k);
            la_st_bf128(slot_map, (int5){0, i, slice, 0, 0}, ki.v1 * ke_sc, ki.v2 * ke_sc, d_k);
          } else {
            la_st_bf128(out, (int5){0, i, slice, 0, 0}, zf, zf, d_k);
            la_st_bf128(slot_map, (int5){0, i, slice, 0, 0}, zf, zf, d_k);
          }
        }
        if (ch == 0) {
          const float dec_c = g_la_dec[cs];
          v_f32_st_tnsr_partial((int5){0, 0, h, 0, 0}, state_out, (float64)dec_c, 0, 0);
          if (write_last_dec != 0) {
            const float dec_l = g_la_dec[last_rem];
            v_f32_st_tnsr_partial((int5){1, 0, h, 0, 0}, state_out, (float64)dec_l, 0, 0);
          }
          const float64 neg_sh = (float64)(-g_la_slopes[h]);
          #pragma clang loop unroll(disable)
          for (int i = 0; i < cs; ++i) {
            const int64 diff_i = (int64)i - lanes;
            const float64 diff_f = v_convert_i32_to_f32_b(diff_i, SW_RHNE);
            const float64 val = tpc_exp_f32_safe(neg_sh * diff_f);
            float64 row_v = v_f32_sel_leq_i32_b(lanes, i, val, zf);
            row_v = v_f32_sel_eq_i32_b(lanes, i, (float64)1.0f, row_v);
            row_v = v_f32_sel_less_i32_b(lanes, cs, row_v, zf);
            la_st_bf128(aux_out, (int5){0, i, h, 0, 0}, row_v, zf, cs);
          }
        }
      }
    }
    return;
  }

  // ---------------------------------------------------------------------------
  // Modes 0 (decode / sequential CoW recurrence) & 1 (chunked prefill).
  // ---------------------------------------------------------------------------
  (void)aux_out;
  const int d_v = LA_DIM(v, 0);
  const int v_d1 = LA_DIM(v, 1);
  const int v_d2 = LA_DIM(v, 2);
  const int o_d0 = LA_DIM(out, 0);
  const int o_d1 = LA_DIM(out, 1);
  const int o_d2 = LA_DIM(out, 2);
  if (d_v <= 0 || d_v > LA_MAX_DIM || v_d1 < h_q || o_d0 < d_v || o_d1 < h_q) {
    return;
  }

  const int use_cow = (flags & LA_FLAG_COW_SLOTS) ? 1 : 0;
  const int write_state = (flags & LA_FLAG_WRITE_STATE) ? 1 : 0;
  const int per_step = (flags & LA_FLAG_COW_PER_STEP) ? 1 : 0;
  if (mode == 1 && per_step != 0) {
    return;
  }
  if (mode == 1 && chunk_size != 16 && chunk_size != 32 && chunk_size != 64) {
    return;
  }
  if (mode == 0 && chunk_size <= 0) {
    return;
  }

  const int min_t = s_i32_min(q_d2, s_i32_min(k_d2, s_i32_min(v_d2, o_d2)));
  const int batch = (mode == 0) ? chunk_size : (q_d2 / seq_len);
  if (batch <= 0 || batch > min_t / seq_len) {
    return;
  }
  if (mode == 1 && batch * seq_len != q_d2) {
    return;
  }
  if (use_cow != 0 && (LA_DIM(slot_map, 0) < 3 || LA_DIM(slot_map, 1) < batch)) {
    return;
  }

  const int n_chunks = (mode == 1) ? (((seq_len - 1) / chunk_size) + 1) : 1;
  const int need_out =
      (write_state != 0 || per_step != 0 || (mode == 0 && seq_len > 1) ||
       (mode == 1 && n_chunks > 1))
          ? 1
          : 0;
  if (need_out != 0 && write_state == 0 && per_step == 0) {
    return;
  }
  const int st_in_ok = la_state_dims_ok(state_in, d_v, d_k, h_q);
  const int st_out_ok = la_state_dims_ok(state_out, d_v, d_k, h_q);
  const int n_slots_in = st_in_ok ? LA_DIM(state_in, 3) : 0;
  const int n_slots_out = st_out_ok ? LA_DIM(state_out, 3) : 0;
  if (need_out != 0 && !st_out_ok) {
    return;
  }

  const int b_beg = s_i32_max(begin[1], 0);
  const int b_end = s_i32_min(end[1], batch);
  const int step_slots = (mode == 0 && per_step != 0) ? seq_len : 1;

  #pragma clang loop unroll(disable)
  for (int b = b_beg; b < b_end; ++b) {
    const int s_slot =
        use_cow ? s_i32_ld_g(gen_addr((int5){0, b, 0, 0, 0}, slot_map)) : src_slot;
    const int d_slot =
        use_cow ? s_i32_ld_g(gen_addr((int5){1, b, 0, 0, 0}, slot_map)) : dst_slot;
    const int has_init =
        use_cow ? ((s_i32_ld_g(gen_addr((int5){2, b, 0, 0, 0}, slot_map)) != 0) ? 1 : 0)
                : ((flags & LA_FLAG_HAS_INIT) ? 1 : 0);
    if (has_init != 0 && (!st_in_ok || s_slot < 0 || s_slot >= n_slots_in)) {
      continue;
    }
    if (need_out != 0 && (d_slot < 0 || d_slot > n_slots_out - step_slots)) {
      continue;
    }
    const int seq_base = b * seq_len;

    #pragma clang loop unroll(disable)
    for (int h = h_beg; h < h_end; ++h) {
      const int kv_h = (h_kv == 1) ? 0 : (h / gqa_group);
      const float slope_h = g_la_slopes[h];

      if (mode == 0) {
        const float gamma = tpc_scalar_exp_f32_safe(-slope_h);
        const float64 gamma_v = (float64)gamma;
        #pragma clang loop unroll(disable)
        for (int step = 0; step < seq_len; ++step) {
          const int t_idx = seq_base + step;
          const int read_in = (step == 0) ? 1 : 0;
          const int load_st = (step == 0) ? has_init : 1;
          const int rs = read_in ? s_slot : (per_step ? (d_slot + step - 1) : d_slot);
          const int ws = per_step ? (d_slot + step) : d_slot;
          const float128 vt = la_ld_bf128(v, (int5){0, h, t_idx, 0, 0}, d_v, lanes);
          float64 o0 = zf;
          float64 o1 = zf;
          #pragma clang loop unroll(disable)
          for (int dk = 0; dk < d_k; ++dk) {
            float64 s0 = zf;
            float64 s1 = zf;
            if (load_st != 0) {
              const float128 sr = read_in ? la_ld_state_row(state_in, dk, h, rs, d_v, lanes)
                                          : la_ld_state_row(state_out, dk, h, rs, d_v, lanes);
              s0 = sr.v1;
              s1 = sr.v2;
            }
            const float ks = la_ld_bf16_scalar(k, (int5){dk, kv_h, t_idx, 0, 0});
            const float qs = la_ld_bf16_scalar(q, (int5){dk, h, t_idx, 0, 0}) * q_scale;
            s0 = v_f32_mac_b((float64)ks, vt.v1, s0 * gamma_v, 0);
            o0 = v_f32_mac_b((float64)qs, s0, o0, 0);
            if (d_v > 64) {
              s1 = v_f32_mac_b((float64)ks, vt.v2, s1 * gamma_v, 0);
              o1 = v_f32_mac_b((float64)qs, s1, o1, 0);
            }
            if (need_out != 0) {
              la_st_state_row(state_out, dk, h, ws, s0, s1, d_v);
            }
          }
          la_st_bf128(out, (int5){0, h, t_idx, 0, 0}, o0, o1, d_v);
        }
      } else {
        // Mode 1: Chunked prefill (intra-chunk decayed attention + inter-chunk state projection).
        const int cs = chunk_size;
        const float64 qsc_v = (float64)q_scale;
        la_fill_decays(slope_h, cs);

        #pragma clang loop unroll(disable)
        for (int ch = 0; ch < n_chunks; ++ch) {
          const int t_base = seq_base + ch * cs;
          const int clen = s_i32_min(cs, seq_len - ch * cs);
          const int read_in = (ch == 0) ? 1 : 0;
          const int load_st = (ch == 0) ? has_init : 1;
          const int rs = read_in ? s_slot : d_slot;
          const float64 dec_end_v = (float64)g_la_dec[clen];

          // Cache raw BF16 V chunk once in static VLM (<= 16 KiB) for intra-chunk & state carry.
          #pragma clang loop unroll(disable)
          for (int i = 0; i < clen; ++i) {
            g_la_v[i] = la_ld_bf128_raw(v, (int5){0, h, t_base + i, 0, 0}, d_v);
          }

          // Intra-chunk: o_i = sum_{j <= i} ((q_i * q_scale) . k_j) * exp(-slope * (i - j)) * v_j.
          #pragma clang loop unroll(disable)
          for (int i = 0; i < clen; ++i) {
            const float128 qi_raw = la_ld_bf128(q, (int5){0, h, t_base + i, 0, 0}, d_k, lanes);
            const float64 qi0 = qi_raw.v1 * qsc_v;
            const float64 qi1 = qi_raw.v2 * qsc_v;
            float64 o0 = zf;
            float64 o1 = zf;
            #pragma clang loop unroll(disable)
            for (int j = 0; j <= i; ++j) {
              const float128 kj = la_ld_bf128(k, (int5){0, kv_h, t_base + j, 0, 0}, d_k, lanes);
              const float64 dot = v_f32_mac_b(qi0, kj.v1, qi1 * kj.v2, 0);
              const float64 pv = la_red_sum_bcast(dot, m4, m2, m1) * (float64)g_la_dec[i - j];
              const float128 vj = la_unpack_bf128(g_la_v[j], d_v, lanes);
              o0 = v_f32_mac_b(pv, vj.v1, o0, 0);
              if (d_v > 64) {
                o1 = v_f32_mac_b(pv, vj.v2, o1, 0);
              }
            }
            g_la_o[(i << 1) + 0] = o0;
            g_la_o[(i << 1) + 1] = o1;
          }

          // Inter-chunk projection + decayed recurrent state carry across D_k rows.
          if (load_st != 0 || need_out != 0) {
            #pragma clang loop unroll(disable)
            for (int dk = 0; dk < d_k; ++dk) {
              float64 s0 = zf;
              float64 s1 = zf;
              if (load_st != 0) {
                const float128 sr = read_in ? la_ld_state_row(state_in, dk, h, rs, d_v, lanes)
                                            : la_ld_state_row(state_out, dk, h, rs, d_v, lanes);
                s0 = sr.v1;
                s1 = sr.v2;
                #pragma clang loop unroll(disable)
                for (int i = 0; i < clen; ++i) {
                  const float qs = la_ld_bf16_scalar(q, (int5){dk, h, t_base + i, 0, 0}) *
                                   q_scale * g_la_dec[i + 1];
                  const int oi = i << 1;
                  g_la_o[oi + 0] = v_f32_mac_b((float64)qs, s0, g_la_o[oi + 0], 0);
                  if (d_v > 64) {
                    g_la_o[oi + 1] = v_f32_mac_b((float64)qs, s1, g_la_o[oi + 1], 0);
                  }
                }
              }
              if (need_out != 0) {
                s0 = s0 * dec_end_v;
                if (d_v > 64) {
                  s1 = s1 * dec_end_v;
                }
                #pragma clang loop unroll(disable)
                for (int i = 0; i < clen; ++i) {
                  const float ks = la_ld_bf16_scalar(k, (int5){dk, kv_h, t_base + i, 0, 0}) *
                                   g_la_dec[clen - 1 - i];
                  const float128 vi = la_unpack_bf128(g_la_v[i], d_v, lanes);
                  s0 = v_f32_mac_b((float64)ks, vi.v1, s0, 0);
                  if (d_v > 64) {
                    s1 = v_f32_mac_b((float64)ks, vi.v2, s1, 0);
                  }
                }
                la_st_state_row(state_out, dk, h, d_slot, s0, s1, d_v);
              }
            }
          }

          #pragma clang loop unroll(disable)
          for (int i = 0; i < clen; ++i) {
            const int oi = i << 1;
            la_st_bf128(out, (int5){0, h, t_base + i, 0, 0}, g_la_o[oi + 0], g_la_o[oi + 1], d_v);
          }
        }
      }
    }
  }
}
