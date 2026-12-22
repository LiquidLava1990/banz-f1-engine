// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Fused Qwen4 MLP Prep (`router_topk + shared_swiglu [+ mixed_f8_quant]`)
// (`banz_qwen4_moe_prep_bf16.c`).
//
// Replaces 3 independent TPC ops per layer x 40 layers = -80 ops/step (or 2 ops = -40 ops/step
// in dense FP8 mode when `mixed_f8` is quantized ahead of `sh_gate_up_f8`!):
//   - task 0: Exact Qwen4 Softmax + Bitonic Top-8 (`E=256, K=8, renorm=1, scale=routed_scale`),
//             0-ULP identical tie-break & ordering to `banz_moe_router_topk_fast_bf16.c`.
//   - task 1: Exact Shared Expert SwiGLU (`shared_in [2*I, R] -> sh_out_bf16 [I, R]`, OR
//             when `flags & 1`: FP8_143 `sh_out_f8 [I, R]` + `sh_out_sc [R]` for dense FP8 sh_down!).
//   - task 2: Exact Dynamic FP8_143 Quant (`mixed_in [H, R] -> mixed_f8 [H, R]`, `mixed_sc [R]`,
//             skipped when `flags & 2`!), 0-ULP identical to `banz_decode_slim_swiglu_f8.c` Mode 2.
//
// Grid: `{skip_quant ? 2 : 3, R, 1}`, `box = {1, 1, 1}` -> 3 * 8 = 24/24 TPCs saturated at R=8!
//
// Tensors (9 tensors):
//   t0 router_logits  BF16  [256, R]    (strided OK: stride=1280 for joint router_shared)
//   t1 shared_gu      BF16  [1024, R]   (strided OK: stride=1280 for joint router_shared)
//   t2 mixed_in       BF16  [H, R]      (dummy if skip_quant)
//   t3 topk_ids       INT32 [8, R]
//   t4 topk_weights   FP32  [8, R]
//   t5 sh_out_bf16    BF16  [512, R]    (dummy if flags & 1)
//   t6 sh_out_f8      UINT8 [512, R]    (dummy if !(flags & 1))
//   t7 sh_out_sc      FP32  [R]         (dummy if !(flags & 1))
//   t8 mixed_f8       UINT8 [H, R]      (dummy if flags & 2)
//   t9 mixed_sc       FP32  [R]         (dummy if flags & 2)
//
// SRFs (5 scalars):
//   0: H             (int)   hidden dim (2048; <= 4096, % 128 == 0)
//   1: shared_inter  (int)   shared expert intermediate dim (512; <= 2048, % 128 == 0)
//   2: num_rows      (int)   active rows R
//   3: flags         (int)   bit0(1)=sh_emit_f8, bit1(2)=skip_mixed_quant
//   4: routed_scale  (float) router scaling factor (1.0f)
//
// Hardware hygiene: .text < 24 KiB, .rodata == 0, .tpc_metadata[4] == 0x00, 0 SFU LUTs,
// 0 VRF spills, 16 KiB static VLM (`small_vlm = 0`), 0 SW_L0CS on stores.

#include "../common/tpc_math_safe.h"

#define MP_FLAG_SH_F8      (1 << 0)
#define MP_FLAG_SKIP_QUANT (1 << 1)
#define MP_FLAGS_VALID     (MP_FLAG_SH_F8 | MP_FLAG_SKIP_QUANT)
#define MP_INVALID_ID      0x7FFFFFFFu
#define MP_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ float64 g_mp_buf[64]; // 16 KiB static VLM (`small_vlm = 0`)

static inline float64 mp_san_f32(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 mp_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, MP_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 mp_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, MP_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 mp_red8_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline uint64 mp_f32_to_key(float64 val) {
  const uint64 bits   = (uint64)val;
  const uint64 abs_b  = bits & 0x7FFFFFFFu;
  const uint64 canon  = v_u32_sel_eq_u32_b(bits, 0x80000000u, 0u, bits);
  const uint64 neg_k  = canon ^ 0xFFFFFFFFu;
  const uint64 pos_k  = canon ^ 0x80000000u;
  const uint64 ord    = v_u32_sel_grt_u32_b(canon, 0x7FFFFFFFu, neg_k, pos_k);
  const uint64 no_nan = v_u32_sel_grt_u32_b(abs_b, 0x7F800000u, 0u, ord);
  return v_u32_sel_eq_u32_b(bits, 0xFF800000u, 0u, no_nan);
}

static inline uint64 mp_is_better(uint64 ka, uint64 ida, uint64 kb, uint64 idb) {
  const uint64 id_lt = v_u32_sel_less_u32_b(ida, idb, 1u, 0u);
  const uint64 eq_bt = v_u32_sel_eq_u32_b(ka, kb, id_lt, 0u);
  return v_u32_sel_grt_u32_b(ka, kb, 1u, eq_bt);
}

typedef struct {
  uint64  k;
  uint64  id;
  float64 w;
} mp_state_t;

static inline uint64 mp_pair_u32(uint64 x, unsigned int step, uint64 lid) {
  const uint64 g8 = lid & 7u;
  const uint64 gb = (lid & 8u) << 2u;
  const uchar256 sm = (uchar256)((0x80u | gb | (g8 ^ step)) * 0x01010101u);
  return v_u32_shuffle_b(x, sm, 0, 0);
}

// Exact 0-ULP bitonic compare-and-swap matching `banz_moe_router_topk_fast_bf16.c`:
// `dir_desc == 1` puts better element in lower lane (`(lid & step) == 0`);
// `dir_desc == 0` puts better element in upper lane (`(lid & step) != 0`).
static inline mp_state_t mp_cas8(mp_state_t st, unsigned int step, uint64 dir_desc, uint64 lid) {
  const uint64  pk  = mp_pair_u32(st.k,  step, lid);
  const uint64  pid = mp_pair_u32(st.id, step, lid);
  const float64 pw  = (float64)mp_pair_u32((uint64)st.w, step, lid);
  const uint64  cb  = mp_is_better(st.k, st.id, pk, pid);
  const uint64  up  = v_u32_sel_eq_u32_b(lid & step, 0u, 0u, 1u);
  const uint64  wb  = dir_desc ^ up;
  st.k  = v_u32_sel_eq_u32_b(cb, wb, st.k,  pk);
  st.id = v_u32_sel_eq_u32_b(cb, wb, st.id, pid);
  st.w  = v_f32_sel_eq_u32_b(cb, wb, st.w,  pw);
  return st;
}

// Sorts ALL 8 groups of 8 lanes independently in DESCENDING order (best in lane 0 of each 8-group).
static inline mp_state_t mp_bitonic_sort8_desc(mp_state_t st, uint64 lid) {
  #pragma clang loop unroll(disable)
  for (unsigned int blk = 2u; blk <= 8u; blk <<= 1u) {
    const uint64 is_d = (blk == 8u)
                            ? (uint64)1u
                            : v_u32_sel_eq_u32_b(lid & blk, 0u, 0u, 1u);
    #pragma clang loop unroll(disable)
    for (unsigned int step = blk >> 1u; step >= 1u; step >>= 1u) {
      st = mp_cas8(st, step, is_d, lid);
    }
  }
  return st;
}

static inline mp_state_t mp_bitonic_merge8_desc(mp_state_t st, uint64 lid) {
  #pragma clang loop unroll(disable)
  for (unsigned int step = 4u; step >= 1u; step >>= 1u) {
    st = mp_cas8(st, step, (uint64)1u, lid);
  }
  return st;
}

static inline mp_state_t mp_merge_group8(mp_state_t top, mp_state_t cand, uint64 lid) {
  const uint64 g8 = lid & 7u;
  const uint64 gb = (lid & 8u) << 2u;
  const uchar256 rev = (uchar256)((0x80u | gb | (g8 ^ 7u)) * 0x01010101u);
  const uint64  rck  = v_u32_shuffle_b(cand.k,  rev, 0, 0);
  const uint64  rcid = v_u32_shuffle_b(cand.id, rev, 0, 0);
  const float64 rcw  = v_f32_shuffle_b(cand.w,  rev, 0, 0);
  const uint64  take = mp_is_better(rck, rcid, top.k, top.id);
  top.k  = v_u32_sel_eq_u32_b(take, 1u, rck,  top.k);
  top.id = v_u32_sel_eq_u32_b(take, 1u, rcid, top.id);
  top.w  = v_f32_sel_eq_u32_b(take, 1u, rcw,  top.w);
  return mp_bitonic_merge8_desc(top, lid);
}

static inline void mp_emit_f8_from_vlm(int width,
                                       int row,
                                       tensor out_f8,
                                       tensor out_sc,
                                       uchar256 m4,
                                       uchar256 m2,
                                       uchar256 m1) {
  const int nvecs = width >> 6;
  float64 vmax = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int vi = 0; vi < nvecs; ++vi) {
    vmax = v_f32_max_b(vmax, v_f32_abs_b(g_mp_buf[vi]));
  }
  const float64 rmax = mp_san_f32(mp_red_max(vmax, m4, m2, m1));
  const float64 sc   = v_f32_max_b(rmax * (1.0f / 240.0f), 1.0e-12f);
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){row, 0, 0, 0, 0}, out_sc, sc, 0, 0, 0);

  const int n256 = width >> 8;
  #pragma clang loop unroll(disable)
  for (int t = 0; t < n256; ++t) {
    const int vi = t << 2;
    const float64 c0 = v_f32_min_b(v_f32_max_b(g_mp_buf[vi + 0] * isc, -240.0f), 240.0f);
    const float64 c1 = v_f32_min_b(v_f32_max_b(g_mp_buf[vi + 1] * isc, -240.0f), 240.0f);
    const float64 c2 = v_f32_min_b(v_f32_max_b(g_mp_buf[vi + 2] * isc, -240.0f), 240.0f);
    const float64 c3 = v_f32_min_b(v_f32_max_b(g_mp_buf[vi + 3] * isc, -240.0f), 240.0f);
    const bfloat128 b0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
    const bfloat128 b1 = convert_float128_to_bfloat128((float128){c2, c3}, SW_LINEAR | SW_RHNE);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    v_u8_st_tnsr((int5){t << 8, row, 0, 0, 0}, out_f8, (uchar256)mf);
  }
}

void main(tensor router_logits,
          tensor shared_gu,
          tensor mixed_in,
          tensor topk_ids,
          tensor topk_weights,
          tensor sh_out_bf16,
          tensor sh_out_f8,
          tensor sh_out_sc,
          tensor mixed_f8,
          tensor mixed_sc,
          int H,
          int shared_inter,
          int num_rows,
          int flags,
          float routed_scale) {
  if ((flags & ~MP_FLAGS_VALID) != 0 || H <= 0 || H > 4096 || (H & 255) != 0 ||
      shared_inter <= 0 || shared_inter > 2048 || (shared_inter & 255) != 0 || num_rows <= 0) {
    return;
  }
  const int sh_f8      = (flags & MP_FLAG_SH_F8) ? 1 : 0;
  const int skip_quant = (flags & MP_FLAG_SKIP_QUANT) ? 1 : 0;
  const int num_tasks  = skip_quant ? 2 : 3;

  if ((int)get_dim_size(router_logits, 0) < 256 || (int)get_dim_size(router_logits, 1) < num_rows ||
      (int)get_dim_size(shared_gu, 0) < (shared_inter << 1) || (int)get_dim_size(shared_gu, 1) < num_rows ||
      (int)get_dim_size(topk_ids, 0) < 8 || (int)get_dim_size(topk_ids, 1) < num_rows ||
      (int)get_dim_size(topk_weights, 0) < 8 || (int)get_dim_size(topk_weights, 1) < num_rows) {
    return;
  }
  if (sh_f8 != 0) {
    if ((int)get_dim_size(sh_out_f8, 0) < shared_inter || (int)get_dim_size(sh_out_f8, 1) < num_rows ||
        (int)get_dim_size(sh_out_sc, 0) < num_rows) return;
  } else {
    if ((int)get_dim_size(sh_out_bf16, 0) < shared_inter || (int)get_dim_size(sh_out_bf16, 1) < num_rows) return;
  }
  if (skip_quant == 0) {
    if ((int)get_dim_size(mixed_in, 0) < H || (int)get_dim_size(mixed_in, 1) < num_rows ||
        (int)get_dim_size(mixed_f8, 0) < H || (int)get_dim_size(mixed_f8, 1) < num_rows ||
        (int)get_dim_size(mixed_sc, 0) < num_rows) return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int t_b = s_i32_max(beg[0], 0);
  const int t_e = s_i32_min(end[0], num_tasks);
  const int r_b = s_i32_max(beg[1], 0);
  const int r_e = s_i32_min(end[1], num_rows);
  if (t_b >= t_e || r_b >= r_e) return;

  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u);

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    // ---- Task 0: Exact Qwen4 E=256 Softmax + Bitonic Top-8 ----
    if (t_b <= 0 && t_e > 0) {
      const float neg_inf = -1.0f / 0.0f;
      float64 cx[4];
      float64 max_vec = (float64)neg_inf;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 4; ++c) {
        const bfloat128 raw = v_bf16_ld_tnsr_partial_b((int5){c << 6, r, 0, 0, 0}, router_logits, 63, 0, 0);
        const float64 x = convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
        cx[c] = x;
        max_vec = v_f32_max_b(max_vec, x);
      }
      const float64 row_max = mp_red_max(max_vec, m4, m2, m1);

      float64 sum_vec = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 4; ++c) {
        const float64 ev = tpc_exp_f32_safe(cx[c] - row_max);
        cx[c] = ev;
        sum_vec = sum_vec + ev;
      }
      const float64 inv_sum = tpc_rcp_nonneg_f32(mp_red_add(sum_vec, m4, m2, m1) + 1e-20f);

      mp_state_t top = {(uint64)0u, (uint64)MP_INVALID_ID, (float64)0.0f};
      #pragma clang loop unroll(disable)
      for (int c = 0; c < 4; ++c) {
        const float64 sc = cx[c] * inv_sum;
        mp_state_t cand = {mp_f32_to_key(sc), lid + (unsigned int)(c << 6), sc};
        cand = mp_bitonic_sort8_desc(cand, lid);
        if (c == 0) {
          top = cand;
        } else {
          top = mp_merge_group8(top, cand, lid);
        }
      }

      // Reduce across the 8 groups of 8 lanes into group 0 (lanes 0..7).
      {
        const mp_state_t peer = {
            v_u32_mov_group_b(top.k, 0xFFFFFFFFu, MP_SWAP_GRP, 0),
            v_u32_mov_group_b(top.id, 0xFFFFFFFFu, MP_SWAP_GRP, 0),
            v_f32_mov_group_b(top.w, 0xFFFFFFFFu, MP_SWAP_GRP, 0),
        };
        top = mp_merge_group8(top, peer, lid);
      }
      {
        const mp_state_t peer = {
            v_u32_mov_dual_group_all_b(top.k, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0),
            v_u32_mov_dual_group_all_b(top.id, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0),
            v_f32_mov_dual_group_all_b(top.w, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0),
        };
        top = mp_merge_group8(top, peer, lid);
      }
      {
        const mp_state_t peer = {
            v_u32_mov_dual_group_all_b(top.k, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0),
            v_u32_mov_dual_group_all_b(top.id, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0),
            v_f32_mov_dual_group_all_b(top.w, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0),
        };
        top = mp_merge_group8(top, peer, lid);
      }

      // Renormalize top-8 weights & apply routed_scale (lanes 0..7).
      const float64 wsum = mp_red8_add(top.w, m4, m2, m1);
      const float64 wmul = tpc_rcp_nonneg_f32(wsum + 1e-20f) * routed_scale;
      top.w = top.w * wmul;
      const int64 out_id = v_i32_sel_eq_u32_b(top.id, MP_INVALID_ID, 0, (int64)top.id);
      v_i32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_ids, out_id, 7, 0, 0);
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, topk_weights, top.w, 7, 0, 0);
    }

    // ---- Task 1: Exact Shared Expert SwiGLU (BF16 or FP8_143) ----
    if (t_b <= 1 && t_e > 1) {
      const int ntiles = shared_inter >> 7;
      #pragma clang loop unroll(disable)
      for (int ti = 0; ti < ntiles; ++ti) {
        const int col = ti << 7;
        const bfloat128 gb0 = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, shared_gu);
        const bfloat128 ub0 = v_bf16_ld_tnsr_b((int5){col + shared_inter, r, 0, 0, 0}, shared_gu);
        if (sh_f8 != 0) {
          const float128 gf = convert_bfloat128_to_float128(gb0, SW_LINEAR);
          const float128 uf = convert_bfloat128_to_float128(ub0, SW_LINEAR);
          const float64 y0 = mp_san_f32((gf.v1 * tpc_sigmoid_f32_safe(gf.v1)) * uf.v1);
          const float64 y1 = mp_san_f32((gf.v2 * tpc_sigmoid_f32_safe(gf.v2)) * uf.v2);
          g_mp_buf[(ti << 1) + 0] = y0;
          g_mp_buf[(ti << 1) + 1] = y1;
        } else {
          const float128 gf = v_convert_bf16_to_f32_all_b(gb0);
          const float128 uf = v_convert_bf16_to_f32_all_b(ub0);
          const float64 y0 = (gf.v1 * tpc_sigmoid_f32_safe(gf.v1)) * uf.v1;
          const float64 y1 = (gf.v2 * tpc_sigmoid_f32_safe(gf.v2)) * uf.v2;
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, sh_out_bf16,
                         convert_float128_to_bfloat128((float128){y0, y1}, SW_RHNE));
        }
      }
      if (sh_f8 != 0) {
        mp_emit_f8_from_vlm(shared_inter, r, sh_out_f8, sh_out_sc, m4, m2, m1);
      }
    }

    // ---- Task 2: Exact Dynamic FP8_143 Quant of mixed_in ----
    if (skip_quant == 0 && t_b <= 2 && t_e > 2) {
      const int ntiles = H >> 7;
      #pragma clang loop unroll(disable)
      for (int ti = 0; ti < ntiles; ++ti) {
        const float128 xf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){ti << 7, r, 0, 0, 0}, mixed_in), SW_LINEAR);
        g_mp_buf[(ti << 1) + 0] = mp_san_f32(xf.v1);
        g_mp_buf[(ti << 1) + 1] = mp_san_f32(xf.v2);
      }
      mp_emit_f8_from_vlm(H, r, mixed_f8, mixed_sc, m4, m2, m1);
    }
  }
}
