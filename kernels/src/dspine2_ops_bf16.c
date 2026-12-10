// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU `DSpine2` AdjacentInjection Bridge,
// Precomputed `TG`/`TSV` Exact Serial-Table Refinement, & 15-Token Greedy Walk
// (`dspine2_ops_bf16`).
//
// Provenance & License Attribution:
//   * Algorithm & serial-table decomposition derived from MIT-licensed `Gaudium`
//     (Copyright (c) 2026 Joseph Stackhouse: `ds_bridge_gaudi2.c`, `ds_tail_gaudi2.c`,
//     `ds_gwalk_gaudi2.c`) and the `GLM-5.3-Flash-DSpine` checkpoint `dspine2_model.py`
//     math contract documented in `GLM53_EXACT_MATH_CONTRACT.md` Section 7.3.
//   * Clean-room rewritten for Direct-SCAL safety with ZERO SFU LUTs (replaces all
//     `v_rsqrt_f32`, `v_reciprocal_f32`, `v_sigmoid_f32`, `v_exp_f32` calls with pure-VPU
//     `tpc_math_safe.h` + 6-step butterfly reductions -> `.tpc_metadata[4] == 0x00`).
//   * Fixes `Gaudium`'s hardcoded `1e-6` RMSNorm epsilon and mandatory two-step rounding:
//     defaults to GLM-5.3's exact **`rms_norm_eps = 1e-5f`** (parameterized via `eps` SRF)
//     and single-step FP32 `(x * inv * w).to(bf16)` (optional `two_step` flag).
//   * Operates directly on standard linear checkpoint BF16 weights (`norm.weight`, `injection.bias`,
//     `transfer_codes`, `lm_head`, `TG`, `TSV`) using lane-local `v_convert_bf16_to_f32_all_b`
//     (zero host-side lane deinterleaving, zero `SW_LINEAR` shuffles!).
//   * Supports multi-sequence batched blocks (`T_total = B_seqs * block_size`, e.g. `block_size=16`
//     for 1 anchor + 15 parallel draft tokens, resetting anchor/row-0 at every `t % block_size == 0`).
//   * Supports both padded (`[K, B_seqs * block_size]`) and compact (`[K, B_seqs * (block_size-1)]`)
//     candidate index layouts (`flags & 1`).
//
// Safety & ISA guarantees:
//   * `.tpc_metadata[4] == 0x00`, `.rodata == 0`, `.text << 65,536 B`.
//   * Zero `lookup_1c/2c`, zero `calc_fp_special`, zero `SW_L0CS` on stores, zero `SW_LANE_k`.
//   * Explicit `0` element-offset on ALL `*_partial` loads/stores.
//   * Strict `get_dim_size` bounds checks before ALL scalar `s_*_ld_g` reads.
//   * Zero scalar `s_*_st_g` writes (100% vector stores -> immune to scalar D-cache hazards).
//   * Zero regalloc spills.
//
// Unified 7-Mode Kernel (`mode` SRF, 9 tensor slots `t0..t8`, 5 SRFs):
//   SRFs:
//     mode       : int    0=READ, 1=CODES, 2=MSG, 3=FINISH, 4=TAIL_BASE, 5=TAIL_SCORE, 6=GREEDY_WALK
//     block_size : int    draft block length >= 2 (16 for GLM-5.3 DSpine2 -> 15 drafts; <= 0 -> 16)
//     top_k      : int    candidate width K in 1..16 (modes 4/5/6; <= 0 -> 16)
//     flags      : int    bit 0: compact_cand (`[K, B*(block_size-1)]` instead of `[K, B*block_size]`)
//                         bit 1: mode 3 -> two_step RMSNorm; mode 6 -> prepend anchor (`[block_size, B]`)
//                         bit 2: mode 3 -> skip writing `normed` (write `out` only)
//     eps_or_sc  : float  mode 0: bridge_eps (<=0 -> 1e-6f)
//                         mode 1: sqrt_C (<=0 -> 32.0f for C=1024; bridge_eps = 1e-6f)
//                         mode 3: rms_norm_eps (<=0 -> 1e-5f for GLM-5.3 DSpine2!)
//                         mode 6: optional vocab_size upper bound (<=0 -> check cfg[3], else INT_MAX)
//
//   Mode 0 (`BRIDGE_READ`):
//     t0=x BF16 [H, T] -> t7=nrm BF16 [H, T], t8=rms FP32 [64, T] (broadcast all 64 lanes; or [1, T])
//     rms[t] = sqrt(max(mean(x[:, t]^2), FLT_MIN)); nrm[:, t] = bf16(x[:, t] / (rms[t] + bridge_eps))
//     Grid: [T]
//
//   Mode 1 (`BRIDGE_CODES`):
//     t0=z BF16 [C, T] (`nrm @ readouts[l].T`), t1=codebook BF16 [C, V] (`transfer_codes`),
//     t2=ids INT32 [T] (`ids[b*block_size] = anchor_id`) -> t8=codes BF16 [C, T]
//     Row r==0 (t % block_size == 0): bf16(sqrt_C * codebook[:, anchor_id])
//     Row r>=1: bf16(sqrt_C * z[:, t] / (sqrt(max(sum(z[:, t]^2), FLT_MIN)) + 1e-6f))
//     Grid: [T]
//
//   Mode 2 (`BRIDGE_MSG`):
//     t0=packed BF16 [3R, T] (`[q_g | s_g | v_m]`), t1=bias BF16 [R] -> t8=msg BF16 [R, T]
//     Row r==0: 0; Row r>=1: bf16(sigmoid(q_g[:, t] + s_g[:, t-1] + bias) * v_m[:, t-1])
//     Grid: [T]
//
//   Mode 3 (`BRIDGE_FINISH`):
//     t0=raw BF16 [H, T], t1=delta BF16 [H, T] (`msg @ writes[l].T`), t2=rms FP32 [64, T] (or [1, T]),
//     t3=w_norm BF16 [H] -> t7=out BF16 [H, T], t8=normed BF16 [H, T]
//     Row r==0: out = raw; Row r>=1: out = bf16(raw + rms[t] * delta)
//     normed = rms_norm(out, w_norm, eps=1e-5f) (skipped if flags & 4; recomputes `out` on pass 2
//     to avoid reading back TPC writes).
//     Grid: [T]
//
//   Mode 4 (`TAIL_BASE`):
//     Precomputed base logits for pre-injection layer-4 hidden state (zero per-edge H-dim work):
//     t0=raw BF16 [H, T], t1=w_norm BF16 [H], t2=cand INT32 [K, R_cand], t3=lm_head BF16 [H, V]
//     -> t8=base FP32 [K_stride, R_cand] (`K_stride >= K`; 64 recommended for 256B align)
//     base[k, rc] = sum_h f32(raw[h, t]) * f32(w_norm[h]) * f32(lm_head[h, cand[k, rc]])
//     Grid: [B_seqs * (block_size - 1)]
//
//   Mode 5 (`TAIL_SCORE`):
//     Exact serial-table edge scores (`225` unique edges for `block_size=16, K=16`):
//     t0=cand INT32 [K, R_cand], t1=base FP32 [K_stride, R_cand], t2=packed BF16 [>=R, T] (`q_g` at 0..R-1),
//     t3=rms FP32 [64, T] (or [1, T]), t4=bias BF16 [R], t5=tsv BF16 [2R, V], t6=tg BF16 [R, V],
//     t7=ids INT32 [T] -> t8=scores FP32 [K_stride, K, B_seqs * (block_size - 1)]
//     Grid: [B_seqs * (block_size - 1) * K]   (p -> b = p/(S*K), s = (p/K)%S, j = p%K)
//
//   Mode 6 (`GREEDY_WALK`):
//     Serial 15-token (general `S = block_size - 1 <= 63`) greedy walk + survival confidence:
//     t0=scores FP32 [K_stride, K, B_seqs * S], t1=cand INT32 [K, R_cand],
//     t2=rms FP32 [64, T] (or [1, T]), t3=ids INT32 [T] (for anchor when flags & 2),
//     t4=cfg FP32 [>=3] (`[pskip, pcut, smin, vocab_opt]`, optional; defaults [0, 0, S, INT_MAX])
//     -> t6=alts INT32 [S, B_seqs] (2nd-best, optional), t7=meta INT32 [4, B_seqs] (`[valid, conf, 0, 0]`),
//        t8=drafts INT32 [S, B_seqs] (or `[block_size, B_seqs]` when `flags & 2`)
//     Fail-safe (P1-W1): if `cand` row is OOB, every candidate is invalid (`cid < 0 || cid >= vocab`),
//     or any valid candidate / best score is NaN (`wk == 0x7fffffff`), leaves `drafts[s..S-1] = -1`
//     (and `alts[s..S-1] = -1`), clamps `valid = min(valid, s)` (and `conf = min(conf, s)`), and halts.
//     Grid: [B_seqs]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c dspine2_ops_bf16.c -o dspine2_ops_bf16.o

#include "../common/tpc_math_safe.h"

#define DS_BRIDGE_EPS_DEFAULT 1.0e-6f
#define DS_NORM_EPS_DEFAULT   1.0e-5f
#define DS_F32_TINY           1.1754943508222875e-38f
#define DS_NEG_INF            (-3.0e38f)
#define DS_MAX_K              16

// ---- Pure-VPU 6-step butterfly reductions (ZERO SFU LUTs!) ----

static inline float64 ds_reduce_add_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

static inline float64 ds_reduce_max_f32(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 ds_reduce_min_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                       0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 ds_reduce_max_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                                       0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

// Pure-VPU positive-finite reciprocal (0 SFU LUTs, <= 1 ULP for normal x in [2^-126, 2^125]).
// Callers guarantee x > 0 (clamped via `v_f32_max_b(x, DS_F32_TINY)` or `1.0f`).
static inline float64 ds_rcp_pos_f32(float64 x) {
  const uint64 xbits = (uint64)x;
  const float64 scaled = v_f32_sel_grt_u32_b(xbits, 0x7dffffffu, x * 0.0625f, x);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)scaled);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - scaled * y, y, 0);
  return v_f32_sel_grt_u32_b(xbits, 0x7dffffffu, y * 0.0625f, y);
}

// Compute {sigmoid(x0)*v0, sigmoid(x1)*v1} with a single non-unrolled `tpc_sigmoid_f32_safe`
// instantiation (halves .text footprint to stay comfortably under Gaudi 2's 64 KiB I-cache).
static inline float128 ds_sigmoid_mul_pair(float64 x0, float64 x1, float64 v0, float64 v1) {
  float64 o0 = 0.0f;
  float64 o1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int hi = 0; hi < 2; ++hi) {
    const float64 xi = (hi == 0) ? x0 : x1;
    const float64 vi = (hi == 0) ? v0 : v1;
    const float64 r = tpc_exp_f32_safe(-v_f32_abs_b(xi));
    const float64 inv_s = ds_rcp_pos_f32(1.0f + r);
    const float64 sig = v_f32_sel_geq_f32_b(xi, 0.0f, inv_s, r * inv_s);
    const float64 out_r = v_f32_sel_grt_u32_b((uint64)xi & 0x7fffffffu, 0x7f800000u, xi, sig) * vi;
    if (hi == 0) {
      o0 = out_r;
    } else {
      o1 = out_r;
    }
  }
  const float128 out = {o0, o1};
  return out;
}

// Pure-SPU scalar IEEE-754 positive normal reciprocal (0 SFU LUTs, <= 1 ULP, 0 VRF usage).
static inline float ds_scalar_rcp_pos(float x) {
  union {
    float f;
    unsigned int u;
  } ux, uy;
  ux.f = x;
  uy.u = 0x7EF127EAu - ux.u;
  float y = uy.f;
  y = y + y * (1.0f - x * y);
  y = y + y * (1.0f - x * y);
  y = y + y * (1.0f - x * y);
  return y;
}

static inline float64 ds_ld_rms_broadcast(tensor rms, int t, int rms_d0) {
  if (rms_d0 >= 64) {
    return v_f32_ld_tnsr_b((int5){0, t, 0, 0, 0}, rms);
  }
  return (float64)s_f32_ld_g(gen_addr((int5){0, t, 0, 0, 0}, rms));
}

static inline float64 ds_ld_f32_row(tensor t, int5 coord, int k) {
  return v_f32_ld_tnsr_partial_b(coord, t, (char)(k - 1), 0);
}

static inline void ds_st_f32_row(tensor t, int5 coord, float64 v, int d0, int k) {
  const int cnt = (d0 >= 64) ? 64 : k;
  v_f32_st_tnsr_partial(coord, t, v, (char)(cnt - 1), 0);
}

static inline int64 ds_ld_i32_row(tensor t, int5 coord, int k) {
  return v_i32_ld_tnsr_partial_b(coord, t, (char)(k - 1), 0);
}

static inline int ds_cand_row(int b, int s, int block_size, int compact_cand) {
  return (compact_cand != 0) ? (b * (block_size - 1) + s) : (b * block_size + s + 1);
}

static inline int ds_row_is_anchor(int t, int block_size) {
  return ((t - (t / block_size) * block_size) == 0) ? 1 : 0;
}

// ---- Modes 0 (BRIDGE_READ) & 1 (BRIDGE_CODES) unified to share rsqrt/rcp/reduce .text ----
static inline void ds_run_read_or_codes(int is_codes,
                                        tensor in_x,
                                        tensor codebook,
                                        tensor ids,
                                        tensor out_nrm,
                                        tensor out_rms_or_codes,
                                        int block_size,
                                        float eps_or_sc,
                                        uchar256 m4,
                                        uchar256 m2,
                                        uchar256 m1,
                                        int t_begin,
                                        int t_end_in) {
  int D, T;
  int V = 0;
  int ids_len = 0;
  int rms_d0 = 0;
  if (is_codes == 0) {
    D = s_i32_min(get_dim_size(in_x, 0), get_dim_size(out_nrm, 0));
    T = s_i32_min(s_i32_min(get_dim_size(in_x, 1), get_dim_size(out_nrm, 1)),
                  get_dim_size(out_rms_or_codes, 1));
    rms_d0 = get_dim_size(out_rms_or_codes, 0);
    if (D <= 0 || (D & 127) != 0 || T <= 0 || rms_d0 <= 0) {
      return;
    }
  } else {
    D = s_i32_min(s_i32_min(get_dim_size(in_x, 0), get_dim_size(codebook, 0)),
                  get_dim_size(out_rms_or_codes, 0));
    T = s_i32_min(get_dim_size(in_x, 1), get_dim_size(out_rms_or_codes, 1));
    V = get_dim_size(codebook, 1);
    ids_len = get_dim_size(ids, 0);
    if (D <= 0 || (D & 127) != 0 || T <= 0 || V <= 0 || ids_len <= 0) {
      return;
    }
  }

  const float ss_mul = (is_codes == 0) ? ds_scalar_rcp_pos((float)D) : 1.0f;
  const float out_sc = (is_codes == 0) ? 1.0f : ((eps_or_sc > 0.0f) ? eps_or_sc : 32.0f);
  const float beps = (is_codes == 0 && eps_or_sc > 0.0f) ? eps_or_sc : DS_BRIDGE_EPS_DEFAULT;
  const int t_end = s_i32_min(t_end_in, T);

  #pragma clang loop unroll(disable)
  for (int t = t_begin; t < t_end; ++t) {
    if (is_codes != 0 && ds_row_is_anchor(t, block_size) != 0) {
      int anchor = 0;
      if (t < ids_len) {
        anchor = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, ids));
      }
      if (anchor < 0 || anchor >= V) {
        anchor = 0;
      }
      #pragma clang loop unroll(disable)
      for (int c = 0; c < D; c += 128) {
        const float128 a = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){c, anchor, 0, 0, 0}, codebook));
        const float128 o = {a.v1 * out_sc, a.v2 * out_sc};
        v_bf16_st_tnsr((int5){c, t, 0, 0, 0}, out_rms_or_codes,
                       convert_float128_to_bfloat128(o, SW_RHNE));
      }
      continue;
    }

    float64 s0 = 0.0f;
    float64 s1 = 0.0f;
    #pragma clang loop unroll(disable)
    for (int d = 0; d < D; d += 128) {
      const float128 a = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, in_x));
      s0 = v_f32_mac_b(a.v1, a.v1, s0, 0);
      s1 = v_f32_mac_b(a.v2, a.v2, s1, 0);
    }
    const float64 val = v_f32_max_b(ds_reduce_add_f32(s0 + s1, m4, m2, m1) * ss_mul, DS_F32_TINY);
    const float64 r = tpc_sqrt_f32_safe(val);
    const float64 inv = out_sc * ds_rcp_pos_f32(r + beps);

    #pragma clang loop unroll(disable)
    for (int d = 0; d < D; d += 128) {
      const float128 a = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){d, t, 0, 0, 0}, in_x));
      const float128 o = {a.v1 * inv, a.v2 * inv};
      const bfloat128 obf = convert_float128_to_bfloat128(o, SW_RHNE);
      if (is_codes == 0) {
        v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, out_nrm, obf);
      } else {
        v_bf16_st_tnsr((int5){d, t, 0, 0, 0}, out_rms_or_codes, obf);
      }
    }

    if (is_codes == 0) {
      const int rcnt = s_i32_min(rms_d0, 64);
      v_f32_st_tnsr_partial((int5){0, t, 0, 0, 0}, out_rms_or_codes, r, (char)(rcnt - 1), 0);
    }
  }
}

// ---- Mode 2: BRIDGE_MSG ----
static inline void ds_run_msg(tensor packed,
                              tensor bias,
                              tensor msg,
                              int block_size,
                              int t_begin,
                              int t_end_in) {
  const int R = s_i32_min(get_dim_size(bias, 0), get_dim_size(msg, 0));
  const int T = s_i32_min(get_dim_size(packed, 1), get_dim_size(msg, 1));
  if (R <= 0 || (R & 127) != 0 || (int)get_dim_size(packed, 0) < 3 * R || T <= 0) {
    return;
  }

  const int t_end = s_i32_min(t_end_in, T);
  const bfloat128 zero_bf = (bfloat128)0;

  #pragma clang loop unroll(disable)
  for (int t = t_begin; t < t_end; ++t) {
    const int is_anc = ds_row_is_anchor(t, block_size);
    #pragma clang loop unroll(disable)
    for (int r = 0; r < R; r += 128) {
      if (is_anc != 0 || t == 0) {
        v_bf16_st_tnsr((int5){r, t, 0, 0, 0}, msg, zero_bf);
      } else {
        const float128 q = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){r, t, 0, 0, 0}, packed));
        const float128 s = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){R + r, t - 1, 0, 0, 0}, packed));
        const float128 v = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){2 * R + r, t - 1, 0, 0, 0}, packed));
        const float128 b = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){r, 0, 0, 0, 0}, bias));
        const float128 m = ds_sigmoid_mul_pair((q.v1 + s.v1) + b.v1,
                                               (q.v2 + s.v2) + b.v2,
                                               v.v1,
                                               v.v2);
        v_bf16_st_tnsr((int5){r, t, 0, 0, 0}, msg, convert_float128_to_bfloat128(m, SW_RHNE));
      }
    }
  }
}

// ---- Mode 3: BRIDGE_FINISH (default norm eps = 1e-5f, single-step FP32 RMSNorm!) ----
static inline void ds_run_finish(tensor raw,
                                 tensor delta,
                                 tensor rms,
                                 tensor w_norm,
                                 tensor out,
                                 tensor normed,
                                 int block_size,
                                 int flags,
                                 float eps_arg,
                                 uchar256 m4,
                                 uchar256 m2,
                                 uchar256 m1,
                                 int t_begin,
                                 int t_end_in) {
  const int skip_norm = (flags & 4) ? 1 : 0;
  const int two_step  = (flags & 2) ? 1 : 0;

  int H = s_i32_min(s_i32_min(get_dim_size(raw, 0), get_dim_size(delta, 0)),
                    get_dim_size(out, 0));
  int T = s_i32_min(s_i32_min(get_dim_size(raw, 1), get_dim_size(delta, 1)),
                    s_i32_min(get_dim_size(rms, 1), get_dim_size(out, 1)));
  if (skip_norm == 0) {
    H = s_i32_min(H, s_i32_min(get_dim_size(w_norm, 0), get_dim_size(normed, 0)));
    T = s_i32_min(T, get_dim_size(normed, 1));
  }
  const int rms_d0 = get_dim_size(rms, 0);
  if (H <= 0 || (H & 127) != 0 || T <= 0 || rms_d0 <= 0) {
    return;
  }

  const float neps = (eps_arg > 0.0f) ? eps_arg : DS_NORM_EPS_DEFAULT;
  const float inv_h = ds_scalar_rcp_pos((float)H);
  const int t_end = s_i32_min(t_end_in, T);

  #pragma clang loop unroll(disable)
  for (int t = t_begin; t < t_end; ++t) {
    const float64 rv = (ds_row_is_anchor(t, block_size) != 0)
                           ? (float64)0.0f
                           : ds_ld_rms_broadcast(rms, t, rms_d0);
    float64 s0 = 0.0f;
    float64 s1 = 0.0f;

    #pragma clang loop unroll(disable)
    for (int h = 0; h < H; h += 128) {
      const float128 a = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){h, t, 0, 0, 0}, raw));
      const float128 d = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){h, t, 0, 0, 0}, delta));
      const float128 sum = {
          v_f32_mac_b(rv, d.v1, a.v1, 0),
          v_f32_mac_b(rv, d.v2, a.v2, 0),
      };
      const bfloat128 obf = convert_float128_to_bfloat128(sum, SW_RHNE);
      v_bf16_st_tnsr((int5){h, t, 0, 0, 0}, out, obf);
      if (skip_norm == 0) {
        const float128 ob = v_convert_bf16_to_f32_all_b(obf);
        s0 = v_f32_mac_b(ob.v1, ob.v1, s0, 0);
        s1 = v_f32_mac_b(ob.v2, ob.v2, s1, 0);
      }
    }

    if (skip_norm != 0) {
      continue;
    }

    const float64 ms = ds_reduce_add_f32(s0 + s1, m4, m2, m1) * inv_h;
    const float64 inv = tpc_rsqrt_f32_safe(ms + neps);

    // Recompute `out` from `raw` + `delta` to avoid intra-kernel read-after-write hazard.
    #pragma clang loop unroll(disable)
    for (int h = 0; h < H; h += 128) {
      const float128 a = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){h, t, 0, 0, 0}, raw));
      const float128 d = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){h, t, 0, 0, 0}, delta));
      const float128 sum = {
          v_f32_mac_b(rv, d.v1, a.v1, 0),
          v_f32_mac_b(rv, d.v2, a.v2, 0),
      };
      const float128 ob = v_convert_bf16_to_f32_all_b(
          convert_float128_to_bfloat128(sum, SW_RHNE));
      const float128 w = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){h, 0, 0, 0, 0}, w_norm));
      float128 nf = {ob.v1 * inv, ob.v2 * inv};
      if (two_step != 0) {
        nf = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(nf, SW_RHNE));
      }
      const float128 y = {nf.v1 * w.v1, nf.v2 * w.v2};
      v_bf16_st_tnsr((int5){h, t, 0, 0, 0}, normed, convert_float128_to_bfloat128(y, SW_RHNE));
    }
  }
}

// ---- Mode 4: TAIL_BASE ----
static inline void ds_run_tail_base(tensor raw,
                                    tensor w_norm,
                                    tensor cand,
                                    tensor lm_head,
                                    tensor base_out,
                                    int block_size,
                                    int K,
                                    int compact_cand,
                                    uchar256 m4,
                                    uchar256 m2,
                                    uchar256 m1,
                                    int p_begin,
                                    int p_end_in) {
  const int H = s_i32_min(s_i32_min(get_dim_size(raw, 0), get_dim_size(w_norm, 0)),
                          get_dim_size(lm_head, 0));
  const int T = get_dim_size(raw, 1);
  const int V = get_dim_size(lm_head, 1);
  const int cand_d0 = get_dim_size(cand, 0);
  const int cand_d1 = get_dim_size(cand, 1);
  const int base_d0 = get_dim_size(base_out, 0);
  const int base_d1 = get_dim_size(base_out, 1);
  const int S = block_size - 1;
  if (H <= 0 || (H & 127) != 0 || T < block_size || V <= 0 || S <= 0 ||
      cand_d0 < K || base_d0 < K) {
    return;
  }

  const int B_seqs = T / block_size;
  const int total_props = B_seqs * S;
  const int p_end = s_i32_min(p_end_in, total_props);
  const int64 lane = (int64)read_lane_id_4b_b();

  #pragma clang loop unroll(disable)
  for (int idx = p_begin; idx < p_end; ++idx) {
    const int b = idx / S;
    const int s = idx - b * S;
    const int t = b * block_size + s + 1;
    const int rc = ds_cand_row(b, s, block_size, compact_cand);
    if (rc < 0 || rc >= cand_d1 || rc >= base_d1) {
      continue;
    }

    float64 out = DS_NEG_INF;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < K; ++k) {
      const int cid = s_i32_ld_g(gen_addr((int5){k, rc, 0, 0, 0}, cand));
      if (cid < 0 || cid >= V) {
        continue;
      }
      float64 e0 = 0.0f;
      float64 e1 = 0.0f;
      #pragma clang loop unroll(disable)
      for (int h = 0; h < H; h += 128) {
        const float128 rv = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){h, t, 0, 0, 0}, raw));
        const float128 nw = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){h, 0, 0, 0, 0}, w_norm));
        const float128 lw = v_convert_bf16_to_f32_all_b(
            v_bf16_ld_tnsr_b((int5){h, cid, 0, 0, 0}, lm_head));
        e0 = v_f32_mac_b(rv.v1 * nw.v1, lw.v1, e0, 0);
        e1 = v_f32_mac_b(rv.v2 * nw.v2, lw.v2, e1, 0);
      }
      const float64 dot = ds_reduce_add_f32(e0 + e1, m4, m2, m1);
      out = v_f32_sel_eq_i32_b(lane, k, dot, out);
    }
    ds_st_f32_row(base_out, (int5){0, rc, 0, 0, 0}, out, base_d0, K);
  }
}

// ---- Mode 5: TAIL_SCORE (exact TG / TSV serial-table edge scores, fast VRF cache for R<=512) ----
static inline void ds_run_tail_score(tensor cand,
                                     tensor base_in,
                                     tensor packed,
                                     tensor rms,
                                     tensor bias,
                                     tensor tsv,
                                     tensor tg,
                                     tensor ids,
                                     tensor scores,
                                     int block_size,
                                     int K,
                                     int compact_cand,
                                     uchar256 m4,
                                     uchar256 m2,
                                     uchar256 m1,
                                     int p_begin,
                                     int p_end_in) {
  const int R = s_i32_min(get_dim_size(bias, 0), get_dim_size(tg, 0));
  const int T = s_i32_min(get_dim_size(packed, 1), get_dim_size(rms, 1));
  const int V_tsv = get_dim_size(tsv, 1);
  const int V_tg  = get_dim_size(tg, 1);
  const int cand_d0 = get_dim_size(cand, 0);
  const int cand_d1 = get_dim_size(cand, 1);
  const int base_d0 = get_dim_size(base_in, 0);
  const int base_d1 = get_dim_size(base_in, 1);
  const int rms_d0  = get_dim_size(rms, 0);
  const int ids_len = get_dim_size(ids, 0);
  const int sc_d0   = get_dim_size(scores, 0);
  const int sc_d1   = get_dim_size(scores, 1);
  const int sc_d2   = get_dim_size(scores, 2);
  const int S = block_size - 1;

  if (R <= 0 || (R & 127) != 0 || (int)get_dim_size(packed, 0) < R ||
      (int)get_dim_size(tsv, 0) < 2 * R || T < block_size ||
      V_tsv <= 0 || V_tg <= 0 || S <= 0 || rms_d0 <= 0 || ids_len <= 0 ||
      cand_d0 < K || base_d0 < K || sc_d0 < K || sc_d1 < K) {
    return;
  }

  const int B_seqs = T / block_size;
  const int total_s = s_i32_min(B_seqs * S, sc_d2);
  const int total_p = total_s * K;
  const int p_end = s_i32_min(p_end_in, total_p);
  const int64 lane = (int64)read_lane_id_4b_b();

  #pragma clang loop unroll(disable)
  for (int p = p_begin; p < p_end; ++p) {
    const int bs = p / K;
    const int j  = p - bs * K;
    const int b  = bs / S;
    const int s  = bs - b * S;
    const int t  = b * block_size + s + 1;
    const int rc = ds_cand_row(b, s, block_size, compact_cand);
    if (rc < 0 || rc >= cand_d1 || rc >= base_d1) {
      continue;
    }

    int sid = 0;
    if (s == 0) {
      const int anc_idx = b * block_size;
      if (anc_idx < ids_len) {
        sid = s_i32_ld_g(gen_addr((int5){anc_idx, 0, 0, 0, 0}, ids));
      }
    } else {
      const int prev_rc = ds_cand_row(b, s - 1, block_size, compact_cand);
      if (prev_rc >= 0 && prev_rc < cand_d1) {
        sid = s_i32_ld_g(gen_addr((int5){j, prev_rc, 0, 0, 0}, cand));
      }
    }
    if (sid < 0 || sid >= V_tsv) {
      sid = 0;
    }

    // Process R in 512-dim VRF-cached chunks (1 chunk for GLM-5.3 DSpine2 R=512; supports
    // arbitrary R % 128 == 0 with a single non-duplicated code path and 0 register spills).
    float64 acc = 0.0f;
    #pragma clang loop unroll(disable)
    for (int r_chunk = 0; r_chunk < R; r_chunk += 512) {
      const int rem_r = s_i32_min(512, R - r_chunk);
      const int nblk = rem_r >> 7;
      float64 m0a = 0.0f, m0b = 0.0f;
      float64 m1a = 0.0f, m1b = 0.0f;
      float64 m2a = 0.0f, m2b = 0.0f;
      float64 m3a = 0.0f, m3b = 0.0f;

      #pragma clang loop unroll(disable)
      for (int bi_idx = 0; bi_idx < nblk; ++bi_idx) {
        const int r0 = r_chunk + (bi_idx << 7);
        const float128 q = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){r0, t, 0, 0, 0}, packed));
        const float128 g = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){r0, sid, 0, 0, 0}, tsv));
        const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){R + r0, sid, 0, 0, 0}, tsv));
        const float128 bi = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){r0, 0, 0, 0, 0}, bias));
        const float128 mv = ds_sigmoid_mul_pair((q.v1 + g.v1) + bi.v1,
                                                (q.v2 + g.v2) + bi.v2,
                                                v.v1,
                                                v.v2);
        if (bi_idx == 0) {
          m0a = mv.v1; m0b = mv.v2;
        } else if (bi_idx == 1) {
          m1a = mv.v1; m1b = mv.v2;
        } else if (bi_idx == 2) {
          m2a = mv.v1; m2b = mv.v2;
        } else {
          m3a = mv.v1; m3b = mv.v2;
        }
      }

      #pragma clang loop unroll(disable)
      for (int k = 0; k < K; ++k) {
        int cid = s_i32_ld_g(gen_addr((int5){k, rc, 0, 0, 0}, cand));
        if (cid < 0 || cid >= V_tg) {
          cid = 0;
        }
        float64 e = 0.0f;
        #pragma clang loop unroll(disable)
        for (int bi_idx = 0; bi_idx < nblk; ++bi_idx) {
          const int r0 = r_chunk + (bi_idx << 7);
          const float128 gw = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){r0, cid, 0, 0, 0}, tg));
          float64 ma = m0a;
          float64 mb = m0b;
          if (bi_idx == 1) {
            ma = m1a; mb = m1b;
          } else if (bi_idx == 2) {
            ma = m2a; mb = m2b;
          } else if (bi_idx == 3) {
            ma = m3a; mb = m3b;
          }
          e = v_f32_mac_b(ma, gw.v1, e, 0);
          e = v_f32_mac_b(mb, gw.v2, e, 0);
        }
        const float64 red = ds_reduce_add_f32(e, m4, m2, m1);
        acc = v_f32_sel_eq_i32_b(lane, k, acc + red, acc);
      }
    }

    const float64 bv = ds_ld_f32_row(base_in, (int5){0, rc, 0, 0, 0}, K);
    const float64 rv = ds_ld_rms_broadcast(rms, t, rms_d0);
    float64 sc = v_f32_mac_b(rv, acc, bv, 0);
    sc = v_f32_sel_less_i32_b(lane, K, sc, DS_NEG_INF);
    ds_st_f32_row(scores, (int5){0, j, bs, 0, 0}, sc, sc_d0, K);
  }
}

// ---- Mode 6: GREEDY_WALK (15-token serial walk + survival confidence, 100% pure-VPU) ----
static inline void ds_run_greedy_walk(tensor scores,
                                      tensor cand,
                                      tensor rms,
                                      tensor ids,
                                      tensor cfg,
                                      tensor alts_out,
                                      tensor meta_out,
                                      tensor drafts_out,
                                      int block_size,
                                      int K,
                                      int flags,
                                      float vocab_arg,
                                      uchar256 m4,
                                      uchar256 m2,
                                      uchar256 m1,
                                      int b_begin,
                                      int b_end_in) {
  const int compact_cand   = (flags & 1) ? 1 : 0;
  const int prepend_anchor = (flags & 2) ? 1 : 0;
  const int S = block_size - 1;
  const int out_len = (prepend_anchor != 0) ? block_size : S;
  if (S <= 0 || out_len > 64) {
    return;
  }

  const int sc_d0 = get_dim_size(scores, 0);
  const int sc_d1 = get_dim_size(scores, 1);
  const int sc_d2 = get_dim_size(scores, 2);
  const int cand_d0 = get_dim_size(cand, 0);
  const int cand_d1 = get_dim_size(cand, 1);
  const int rms_d0  = get_dim_size(rms, 0);
  const int rms_d1  = get_dim_size(rms, 1);
  const int ids_len = get_dim_size(ids, 0);
  const int dr_d0   = get_dim_size(drafts_out, 0);
  const int dr_d1   = get_dim_size(drafts_out, 1);
  if (sc_d0 < K || sc_d1 < K || sc_d2 < S || cand_d0 < K || rms_d0 <= 0 || dr_d0 < out_len) {
    return;
  }

  const int B_seqs = s_i32_min(sc_d2 / S, dr_d1);
  const int b_end  = s_i32_min(b_end_in, B_seqs);
  if (b_begin >= b_end) {
    return;
  }

  float pskip = 0.0f;
  float pcut  = 0.0f;
  int   smin  = S;
  const int cfg_d0 = get_dim_size(cfg, 0);
  if (cfg_d0 >= 3) {
    pskip = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, cfg));
    pcut  = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, cfg));
    const float smin_f = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, cfg));
    if (smin_f == smin_f) {
      smin = (int)s_f32_min(s_f32_max(smin_f, 0.0f), (float)S);
    } else {
      smin = 0;
    }
  }
  int vocab_lim = 0x7fffffff;
  float vf = vocab_arg;
  if (!(vf == vf && vf > 0.0f) && cfg_d0 >= 4) {
    vf = s_f32_ld_g(gen_addr((int5){3, 0, 0, 0, 0}, cfg));
  }
  if (vf == vf && vf > 0.0f && vf < 16777216.0f) {
    vocab_lim = (int)vf;
  }

  const int write_alts = ((int)get_dim_size(alts_out, 0) >= S && (int)get_dim_size(alts_out, 1) >= B_seqs) ? 1 : 0;
  const int meta_d0 = get_dim_size(meta_out, 0);
  const int write_meta = (meta_d0 >= 2 && (int)get_dim_size(meta_out, 1) >= B_seqs) ? 1 : 0;

  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 one = 1;
  const int64 zero = 0;

  #pragma clang loop unroll(disable)
  for (int b = b_begin; b < b_end; ++b) {
    int64 prev = 0;
    int64 alive = one;
    float64 surv = 1.0f;
    int64 valid = 1;
    int64 conf  = 1;
    // Pre-fill outputs with -1 so any truncated suffix `s..S-1` is guaranteed -1 (P1-W1).
    int64 drafts_v = -1;
    int64 alts_v   = -1;

    if (prepend_anchor != 0) {
      int anc = 0;
      const int anc_idx = b * block_size;
      if (anc_idx < ids_len) {
        anc = s_i32_ld_g(gen_addr((int5){anc_idx, 0, 0, 0, 0}, ids));
      }
      drafts_v = v_i32_sel_eq_i32_b(lane, 0, (int64)anc, drafts_v);
    }

    #pragma clang loop unroll(disable)
    for (int s = 0; s < S; ++s) {
      const int bs = b * S + s;
      const int rc = ds_cand_row(b, s, block_size, compact_cand);
      const int t  = b * block_size + s + 1;
      if (rc < 0 || rc >= cand_d1) {
        // Out-of-range candidate row: leave drafts[s..S-1] = -1, clamp valid = min(valid, s), break.
        valid = v_i32_min_b(valid, (int64)s);
        conf  = v_i32_min_b(conf, (int64)s);
        break;
      }

      // Select sender row `prev` across 0..K-1 entirely in VRF (zero VRF->SRF stall!).
      float64 row_sc = DS_NEG_INF;
      const int j_lim = (s == 0) ? 1 : K;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < j_lim; ++j) {
        const float64 rj = ds_ld_f32_row(scores, (int5){0, j, bs, 0, 0}, K);
        row_sc = v_f32_sel_eq_i32_b(prev, j, rj, row_sc);
      }

      const int64 cv = ds_ld_i32_row(cand, (int5){0, rc, 0, 0, 0}, K);
      // Mask valid candidate lanes: lane < K && 0 <= cid < vocab_lim.
      int64 cand_ok = v_i32_sel_less_i32_b(lane, K, one, zero);
      cand_ok = v_i32_sel_geq_i32_b(cv, zero, cand_ok, zero);
      cand_ok = v_i32_sel_less_i32_b(cv, (int64)vocab_lim, cand_ok, zero);
      row_sc = v_f32_sel_eq_i32_b(cand_ok, one, row_sc, DS_NEG_INF);

      // Detect NaN on any active candidate regardless of hardware maxNum vs NaN-propagation.
      // Folding `nan_lane -> -1` into `ix` lets the single `ds_reduce_min_i32` catch all 3 failure
      // states (`wk == -1` for any NaN, `wk == 0x7fffffff` for all-invalid / NaN max) with zero extra butterfly.
      const int64 nan_lane = v_i32_sel_grt_u32_b((uint64)row_sc & 0x7fffffffu, 0x7f800000u, cand_ok, zero);

      // Keep unmodified masked scores for survival calculation after step validity is established.
      const float64 surv_sc = row_sc;

      // Top-1 greedy argmax (+ optional runner-up alt), deterministic lowest-lane tie-break.
      const int n_ranks = (write_alts != 0) ? 2 : 1;
      #pragma clang loop unroll(disable)
      for (int rk = 0; rk < n_ranks; ++rk) {
        const float64 mv = ds_reduce_max_f32(row_sc, m4, m2, m1);
        const int64 valid_lane = v_i32_sel_eq_i32_b(cand_ok, one, lane, 0x7fffffff);
        int64 ix = v_i32_sel_eq_f32_b(row_sc, mv, valid_lane, 0x7fffffff);
        ix = v_i32_sel_eq_i32_b(nan_lane, one, -1, ix);
        const int64 wk = ds_reduce_min_i32(ix, m4, m2, m1);
        const int64 tokk = ds_reduce_max_i32(v_i32_sel_eq_i32_b(lane, wk, cv, -1), m4, m2, m1);
        if (rk == 0) {
          // P1-W1: Halt walk if all candidates invalid (wk == 0x7fffffff) or any/best score is NaN (wk == -1).
          const int64 step_ok = v_i32_sel_geq_i32_b(
              wk, zero, v_i32_sel_less_i32_b(wk, K, one, zero), zero);
          const int64 new_alive = v_i32_sel_eq_i32_b(alive, one, step_ok, zero);
          const int64 just_failed = alive - new_alive;
          valid = v_i32_sel_eq_i32_b(just_failed, one, v_i32_min_b(valid, (int64)s), valid);
          conf  = v_i32_sel_eq_i32_b(just_failed, one, v_i32_min_b(conf, (int64)s), conf);
          alive = new_alive;

          const int dst_slot = (prepend_anchor != 0) ? (s + 1) : s;
          const int64 emit_tok = v_i32_sel_eq_i32_b(alive, one, tokk, -1);
          drafts_v = v_i32_sel_eq_i32_b(lane, dst_slot, emit_tok, drafts_v);
          prev = v_i32_sel_eq_i32_b(alive, one, wk, -1);
          cand_ok = v_i32_sel_eq_i32_b(lane, wk, zero, cand_ok);
          row_sc = v_f32_sel_eq_i32_b(lane, wk, DS_NEG_INF, row_sc);
        } else {
          const int64 emit_alt = v_i32_sel_eq_i32_b(alive, one, tokk, -1);
          alts_v = v_i32_sel_eq_i32_b(lane, s, emit_alt, alts_v);
        }
      }

      // Pure-VPU cumulative survival probability estimate (gated by `alive == 1`).
      if (t < rms_d1) {
        const float64 r_val = ds_ld_rms_broadcast(rms, t, rms_d0);
        float64 y = surv_sc * ds_rcp_pos_f32(v_f32_max_b(r_val, DS_F32_TINY));
        y = v_f32_sel_less_i32_b(lane, K, y, DS_NEG_INF);
        const float64 ym = ds_reduce_max_f32(y, m4, m2, m1);
        float64 e = tpc_exp_f32_safe(v_f32_max_b(y - ym, -30.0f));
        e = v_f32_sel_less_i32_b(lane, K, e, 0.0f);
        const float64 zsum = ds_reduce_add_f32(e, m4, m2, m1);
        const float64 next_surv = surv * ds_rcp_pos_f32(v_f32_max_b(zsum, 1.0f));
        surv = v_f32_sel_eq_i32_b(alive, one, next_surv, surv);
        int64 inc = v_i32_sel_grt_f32_b(surv, (float64)pskip, one, zero);
        if (s < smin) {
          inc = one;
        }
        inc = v_i32_sel_eq_i32_b(alive, one, inc, zero);
        const int64 cinc = v_i32_sel_eq_i32_b(
            alive, one, v_i32_sel_grt_f32_b(surv, (float64)pcut, one, zero), zero);
        valid = valid + inc;
        conf  = conf + cinc;
      }
    }

    // Single coalesced vector store per sequence (zero scalar D-cache writes!).
    v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, drafts_out, drafts_v, (char)(out_len - 1), 0);
    if (write_alts != 0) {
      v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, alts_out, alts_v, (char)(S - 1), 0);
    }
    if (write_meta != 0) {
      const int64 mv = v_i32_sel_eq_i32_b(lane, 0, valid,
                                          v_i32_sel_eq_i32_b(lane, 1, conf, zero));
      const int mcnt = s_i32_min(meta_d0, 4);
      v_i32_st_tnsr_partial((int5){0, b, 0, 0, 0}, meta_out, mv, (char)(mcnt - 1), 0);
    }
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
          int mode,
          int block_size,
          int top_k,
          int flags,
          float eps_or_sc) {
  const int bs = (block_size >= 2) ? block_size : 16;
  int K = (top_k > 0) ? top_k : DS_MAX_K;
  if (K > DS_MAX_K) {
    K = DS_MAX_K;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int i_begin = begin[0];
  const int i_end   = end[0];
  if (i_begin >= i_end) {
    return;
  }

  const uint64 g = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  if (mode == 0 || mode == 1) {
    ds_run_read_or_codes(mode, t0, t1, t2, t7, t8, bs, eps_or_sc, m4, m2, m1, i_begin, i_end);
  } else if (mode == 2) {
    ds_run_msg(t0, t1, t8, bs, i_begin, i_end);
  } else if (mode == 3) {
    ds_run_finish(t0, t1, t2, t3, t7, t8, bs, flags, eps_or_sc, m4, m2, m1, i_begin, i_end);
  } else if (mode == 4) {
    ds_run_tail_base(t0, t1, t2, t3, t8, bs, K, flags & 1, m4, m2, m1, i_begin, i_end);
  } else if (mode == 5) {
    ds_run_tail_score(t0, t1, t2, t3, t4, t5, t6, t7, t8, bs, K, flags & 1, m4, m2, m1, i_begin, i_end);
  } else if (mode == 6) {
    ds_run_greedy_walk(t0, t1, t2, t3, t4, t6, t7, t8, bs, K, flags, eps_or_sc, m4, m2, m1, i_begin, i_end);
  }
}
