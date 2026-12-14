// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 24 Lane M2 — R57-08):
// Clean-Room Fast Pure-In-Register Bitonic Top-8 BF16 MoE Router Kernel
// (`banz_moe_router_topk_fast_bf16.c`).
//
// Same five tensors and eight SRFs as moe_router_topk_bf16.c.
// Softmax routing keeps full-row normalization before bitonic selection.
// Normalizing only the winners changed token choices on Qwen4.
//   - GLM-5.3-Flash (`E=288, K=8, sigmoid + correction_bias, renorm=1, scale=2.5`):
//       Single streaming pass over 5 chunks directly into the 8-Group In-Register Bitonic Top-8
//       (carrying unbiased `sigmoid(x)` alongside biased selection key `sigmoid(x) + bias`),
//       followed by 3-shuffle intra-group renormalization!
//   - Full drop-in support for `E <= 512`, `K in [1..64]` (64-lane in-register bitonic merge),
//     `scoring_mode in {0, 1, 2}`, `has_bias`, `renormalize`, `routed_scale`, `n_group/topk_group`,
//     and `exec_mode in {0, 1, 2}`.
//   - Spreads cleanly across all 24 TPCs via `grid = {T, 1, 1}` (box = `{ceil(T/24), 1, 1}`).
//
// Guaranteed Gaudi 2 Direct-SCAL Hardware Hygiene:
//   * `.tpc_metadata[4] == 0x00`, `.rodata == 0 B`, `0` relocs, `.text < 64 KiB`
//   * `0` SFU LUTs (`lookup_*`, `calc_fp_special`), `0` VRF spills (`st_l_v == 0, ld_l_v == 0`)
//   * `0` `SW_L0CS` on stores, explicit `0` offset on all `*_partial`
//
// Tensor ABI (5 tensors — identical to `moe_router_topk_bf16.c`):
//   t0 logits:          BF16  [E, N]   router logits per token (E <= 512)
//   t1 correction_bias: FP32  [E]      aux-loss-free routing bias (unread when has_bias == 0)
//   t2 topk_ids:        INT32 [K, N]   selected global expert IDs
//   t3 topk_weights:    FP32  [K, N]   selected (optionally normalized & scaled) routing weights
//   t4 expert_hist:     INT32 [E]      per-expert token assignment histogram (exec_mode 1 or 2)
//
// SRF ABI (8 scalars — identical to `moe_router_topk_bf16.c`):
//   SRF 0 top_k:        int    experts per token (1..64)
//   SRF 1 scoring_mode: int    0 = softmax, 1 = sigmoid, 2 = sqrt-softplus
//   SRF 2 renormalize:  int    non-zero normalizes top-K weights to sum to 1 before scaling
//   SRF 3 has_bias:     int    non-zero adds correction_bias for selection only (unbiased weights)
//   SRF 4 routed_scale: float  post-norm scaling factor (e.g. 1.0f Qwen4, 2.5f GLM-5.3)
//   SRF 5 exec_mode:    int    0 = parallel topk, 1 = 1-TPC fused topk+hist, 2 = 1-TPC hist only
//   SRF 6 n_group:      int    DeepSeek-V3/V4 group count (<= 1 disables group-limited routing)
//   SRF 7 topk_group:   int    number of top groups kept
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_moe_router_topk_fast_bf16.c

#include "tpc_math_safe.h"

#define MRF_MAX_EXPERTS 512
#define MRF_MAX_GROUPS  64
#define MRF_INVALID_ID  0x7FFFFFFFu
#define MRF_SWAP_GRP                                                                           \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// Pure-VPU 6-step butterfly reductions (masks computed locally -> 0 extra VRFs held live!).
static inline float64 mrf_red_add_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, MRF_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u), 0, 0);
}

static inline float64 mrf_red_max_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, MRF_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u), 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u), 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u), 0, 0));
}

static inline int64 mrf_red_min_i32(int64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, MRF_SWAP_GRP, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u), 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u), 0, 0));
  return v_i32_min_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u), 0, 0));
}

static inline int64 mrf_red_max_i32(int64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, MRF_SWAP_GRP, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u), 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u), 0, 0));
  return v_i32_max_b(x, v_i32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u), 0, 0));
}

// 3-shuffle intra-group sum (lanes 0..7) for K <= 8 renormalization!
static inline float64 mrf_red8_add_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g8  = lid & 7u;
  const uint64 gb  = (lid & 8u) << 2u;
  x = x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 4u)) * 0x01010101u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 2u)) * 0x01010101u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)((0x80u | gb | (g8 ^ 1u)) * 0x01010101u), 0, 0);
}

// Branchless FP32 -> monotonic uint32 order key:
//   - NaN (`(bits & 0x7FFFFFFF) > 0x7F800000`) and `-Inf` (`0xFF800000`) -> 0u (excluded).
//   - `-0.0f` (`0x80000000`) canonicalized to `+0.0f` (`0x00000000`) -> 0x80000000u.
//   - Negative finite -> `~bits` in `[0x00800000 .. 0x7FFFFFFE]`.
//   - Positive finite + `+Inf` -> `bits ^ 0x80000000u` in `[0x80000000 .. 0xFF800000]`.
static inline uint64 mrf_f32_to_key(float64 val) {
  const uint64 bits   = (uint64)val;
  const uint64 abs_b  = bits & 0x7FFFFFFFu;
  const uint64 canon  = v_u32_sel_eq_u32_b(bits, 0x80000000u, 0u, bits);
  const uint64 neg_k  = canon ^ 0xFFFFFFFFu;
  const uint64 pos_k  = canon ^ 0x80000000u;
  const uint64 ord    = v_u32_sel_grt_u32_b(canon, 0x7FFFFFFFu, neg_k, pos_k);
  const uint64 no_nan = v_u32_sel_grt_u32_b(abs_b, 0x7F800000u, 0u, ord);
  return v_u32_sel_eq_u32_b(bits, 0xFF800000u, 0u, no_nan);
}

// Strict-better predicate under (key desc, expert_id asc): 1u iff (ka, ida) > (kb, idb).
static inline uint64 mrf_is_better(uint64 ka, uint64 ida, uint64 kb, uint64 idb) {
  const uint64 id_lt = v_u32_sel_less_u32_b(ida, idb, 1u, 0u);
  const uint64 eq_bt = v_u32_sel_eq_u32_b(ka, kb, id_lt, 0u);
  return v_u32_sel_grt_u32_b(ka, kb, 1u, eq_bt);
}

// Dynamic-stride perm for `st in {32, 16, 8, 4, 2, 1}` (unified for both 8-group & 64-lane!).
static inline uint64 mrf_perm_u32(uint64 x, unsigned int st, uint64 lid) {
  if (st < 8u) {
    const uint64 g8 = lid & 7u;
    const uint64 gb = (lid & 8u) << 2u;
    const uchar256 m = (uchar256)((0x80u | gb | (g8 ^ st)) * 0x01010101u);
    return v_u32_shuffle_b(x, m, 0, 0);
  }
  if (st == 8u) {
    return v_u32_mov_group_b(x, 0xFFFFFFFFu, MRF_SWAP_GRP, 0);
  }
  if (st == 16u) {
    return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  }
  return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
}

// Unified bitonic merge on `(K, ID, W)` from `START_ST` down to `1` (`START_ST = 4` for 8-group, `32` for 64-lane).
#define MRF_MERGE_DESC(K, ID, W, START_ST, LID)                                                \
  do {                                                                                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (unsigned int _st = (START_ST); _st >= 1u; _st >>= 1u) {                               \
      const uint64  _pk = mrf_perm_u32((K),  _st, (LID));                                      \
      const uint64  _pi = mrf_perm_u32((ID), _st, (LID));                                      \
      const float64 _pw = (float64)mrf_perm_u32((uint64)(W), _st, (LID));                      \
      const uint64  _cb = mrf_is_better((K), (ID), _pk, _pi);                                  \
      const uint64  _wb = v_u32_sel_eq_u32_b((LID) & _st, 0u, 1u, 0u);                         \
      (K)  = v_u32_sel_eq_u32_b(_cb, _wb, (K),  _pk);                                          \
      (ID) = v_u32_sel_eq_u32_b(_cb, _wb, (ID), _pi);                                          \
      (W)  = v_f32_sel_eq_u32_b(_cb, _wb, (W),  _pw);                                          \
    }                                                                                          \
  } while (0)

// Unified bitonic sort on `(K, ID, W)` up to `MAX_BLK` (`8` for 8-group Top-8, `64` for K>8):
//   `DIR_DESC == 0`: ascending, `DIR_DESC == 1`: descending.
#define MRF_SORT_BLK(K, ID, W, MAX_BLK, DIR_DESC, LID)                                         \
  do {                                                                                         \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (unsigned int _blk = 2u; _blk <= (MAX_BLK); _blk <<= 1u) {                             \
      const uint64 _is_d = (_blk == (MAX_BLK))                                                 \
                               ? (uint64)(DIR_DESC)                                            \
                               : v_u32_sel_eq_u32_b((LID) & _blk, 0u, 0u, 1u);                 \
      _Pragma("clang loop unroll(disable)")                                                    \
      for (unsigned int _st = _blk >> 1u; _st >= 1u; _st >>= 1u) {                             \
        const uint64  _pk = mrf_perm_u32((K),  _st, (LID));                                    \
        const uint64  _pi = mrf_perm_u32((ID), _st, (LID));                                    \
        const float64 _pw = (float64)mrf_perm_u32((uint64)(W), _st, (LID));                    \
        const uint64  _cb = mrf_is_better((K), (ID), _pk, _pi);                                \
        const uint64  _up = v_u32_sel_eq_u32_b((LID) & _st, 0u, 0u, 1u);                       \
        const uint64  _wb = _is_d ^ _up;                                                       \
        (K)  = v_u32_sel_eq_u32_b(_cb, _wb, (K),  _pk);                                        \
        (ID) = v_u32_sel_eq_u32_b(_cb, _wb, (ID), _pi);                                        \
        (W)  = v_f32_sel_eq_u32_b(_cb, _wb, (W),  _pw);                                        \
      }                                                                                        \
    }                                                                                          \
  } while (0)

// Rolled 3-step collapse: 8 sorted-descending 8-lane groups -> exact global Top-8 in Group 0!
#define MRF_COLLAPSE8_TO_TOP8(K, ID, W, LID)                                                   \
  do {                                                                                         \
    const uchar256 _mrev =                                                                     \
        (uchar256)((0x80u | (((LID) & 8u) << 2u) | (((LID) & 7u) ^ 7u)) * 0x01010101u);        \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (int _step = 0; _step < 3; ++_step) {                                                  \
      uint64  _pk;                                                                             \
      uint64  _pi;                                                                             \
      float64 _pw;                                                                             \
      if (_step == 0) {                                                                        \
        _pk = v_u32_mov_group_b((K),  0xFFFFFFFFu, MRF_SWAP_GRP, 0);                           \
        _pi = v_u32_mov_group_b((ID), 0xFFFFFFFFu, MRF_SWAP_GRP, 0);                           \
        _pw = v_f32_mov_group_b((W),  0xFFFFFFFFu, MRF_SWAP_GRP, 0);                           \
      } else if (_step == 1) {                                                                 \
        _pk = v_u32_mov_dual_group_all_b((K),  0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        _pi = v_u32_mov_dual_group_all_b((ID), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
        _pw = v_f32_mov_dual_group_all_b((W),  0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
      } else {                                                                                 \
        _pk = v_u32_mov_dual_group_all_b((K),  0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        _pi = v_u32_mov_dual_group_all_b((ID), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
        _pw = v_f32_mov_dual_group_all_b((W),  0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
      }                                                                                        \
      _pk = v_u32_shuffle_b(_pk, _mrev, 0, 0);                                                 \
      _pi = v_u32_shuffle_b(_pi, _mrev, 0, 0);                                                 \
      _pw = v_f32_shuffle_b(_pw, _mrev, 0, 0);                                                 \
      const uint64 _tc = mrf_is_better(_pk, _pi, (K), (ID));                                   \
      (K)  = v_u32_sel_eq_u32_b(_tc, 1u, _pk, (K));                                            \
      (ID) = v_u32_sel_eq_u32_b(_tc, 1u, _pi, (ID));                                           \
      (W)  = v_f32_sel_eq_u32_b(_tc, 1u, _pw, (W));                                            \
      MRF_MERGE_DESC((K), (ID), (W), 4u, (LID));                                               \
    }                                                                                          \
  } while (0)

// Compact 64-lane BF16 logit load -> FP32.
static inline float64 mrf_ld_logit_chunk(tensor logits, int col, int row, int valid) {
  const bfloat128 raw = v_bf16_ld_tnsr_partial_b(
      (int5){col, row, 0, 0, 0}, logits, (char)(valid - 1), 0, 0);
  return convert_bfloat128_to_float128(raw, SW_LINEAR).v1;
}

// Compact 64-lane FP32 bias load.
static inline float64 mrf_ld_bias_chunk(tensor correction_bias, int col, int valid) {
  return (valid == 64)
             ? v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, correction_bias, 0)
             : v_f32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, correction_bias, (char)(valid - 1), 0, 0);
}

// Compact 3-iter FMA NR reciprocal (0 SFU LUTs).
static inline float64 mrf_rcp_pos(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

// Single-exp unified score evaluator for ALL 3 scoring modes (0=softmax, 1=sigmoid, 2=sqrt-softplus).
// Shares ONE `tpc_exp_f32_safe` instance across all 3 modes -> tiny `.text` and zero VRF spills!
static inline float64 mrf_eval_score(float64 x,
                                     int scoring_mode,
                                     float64 row_max,
                                     float64 inv_sum) {
  const uint64  xabs = (uint64)x & 0x7FFFFFFFu;
  const float64 ax   = (float64)xabs;
  const float64 arg  = (scoring_mode == 0) ? (x - row_max) : (-ax);
  const float64 e    = tpc_exp_f32_safe(arg);
  if (scoring_mode == 0) {
    return e * inv_sum;
  }
  if (scoring_mode == 1) {
    const float64 inv = mrf_rcp_pos(1.0f + e);
    const float64 res = v_f32_sel_geq_f32_b(x, 0.0f, inv, e * inv);
    return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
  }
  // scoring_mode == 2: sqrt(softplus(x, beta=1, threshold=20))
  const float64 s  = e * mrf_rcp_pos(2.0f + e);
  const float64 s2 = s * s;
  float64 poly = (1.0f / 11.0f);
  poly = v_f32_mac_b(poly, s2, 1.0f / 9.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 7.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 5.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f / 3.0f, 0);
  poly = v_f32_mac_b(poly, s2, 1.0f, 0);
  const float64 sp   = v_f32_sel_grt_f32_b(x, 20.0f, x, v_f32_max_b(x, 0.0f) + 2.0f * s * poly);
  const float64 safe = v_f32_sel_grt_f32_b(sp, 0.0f, sp, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return v_f32_sel_grt_f32_b(sp, 0.0f, sp * y, 0.0f);
}

void main(tensor logits,
          tensor correction_bias,
          tensor topk_ids,
          tensor topk_weights,
          tensor expert_hist,
          int top_k,
          int scoring_mode,
          int renormalize,
          int has_bias,
          float routed_scale,
          int exec_mode,
          int n_group,
          int topk_group) {
  const int num_experts = (int)get_dim_size(logits, 0);
  const int num_rows    = (int)get_dim_size(logits, 1);
  const int out_k_cap   = s_i32_min((int)get_dim_size(topk_ids, 0), (int)get_dim_size(topk_weights, 0));
  if (num_experts <= 0 || num_experts > MRF_MAX_EXPERTS ||
      top_k < 1 || top_k > 64 || (exec_mode != 2 && top_k > out_k_cap)) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  // Mode 2: 1-TPC deterministic histogram build from precomputed topk_ids (after SOB barrier).
  if (exec_mode == 2) {
    if (begin[0] != 0) return;
    int hist_local[MRF_MAX_EXPERTS];
    #pragma clang loop unroll(disable)
    for (int e = 0; e < num_experts; ++e) {
      hist_local[e] = 0;
    }
    #pragma clang loop unroll(disable)
    for (int row = 0; row < num_rows; ++row) {
      #pragma clang loop unroll(disable)
      for (int k = 0; k < top_k; ++k) {
        const int eid = s_i32_ld_g(gen_addr((int5){k, row, 0, 0, 0}, topk_ids));
        if ((unsigned int)eid < (unsigned int)num_experts) {
          hist_local[eid] += 1;
        }
      }
    }
    #pragma clang loop unroll(disable)
    for (int e = 0; e < num_experts; ++e) {
      s_i32_st_g(gen_addr((int5){e, 0, 0, 0, 0}, expert_hist), hist_local[e]);
    }
    return;
  }

  const int use_groups =
      (n_group > 1 && n_group <= MRF_MAX_GROUPS && topk_group > 0 && topk_group < n_group &&
       (num_experts % n_group) == 0)
          ? 1
          : 0;
  const int group_size = (use_groups != 0) ? (num_experts / n_group) : num_experts;
  const int num_chunks = (num_experts + 63) >> 6;

  int row_start = s_i32_max(begin[0], 0);
  int row_end   = s_i32_min(end[0], num_rows);
  if (exec_mode == 1) {
    if (begin[0] != 0) return;
    row_start = 0;
    row_end   = num_rows;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < num_chunks; ++c) {
      const int col   = c << 6;
      const int valid = s_i32_min(64, num_experts - col);
      if (valid == 64) {
        v_i32_st_tnsr((int5){col, 0, 0, 0, 0}, expert_hist, (int64)0, 0);
      } else if (valid > 0) {
        v_i32_st_tnsr_partial((int5){col, 0, 0, 0, 0}, expert_hist, (int64)0, (char)(valid - 1), 0, 0);
      }
    }
  }
  if (row_start >= row_end) return;

  const uint64 lid    = read_lane_id_4b_b();
  const int64  lane   = (int64)lid;
  const float neg_inf = -1.0f / 0.0f;
  const char out_cnt  = (char)(top_k - 1);

  const int use_bitonic8 = (top_k <= 8) ? 1 : 0;
  const unsigned int max_blk  = (use_bitonic8 != 0) ? 8u : 64u;
  const unsigned int merge_st = (use_bitonic8 != 0) ? 4u : 32u;

  #pragma clang loop unroll(disable)
  for (int row = row_start; row < row_end; ++row) {
    float64 row_max = (float64)0.0f;
    float64 inv_sum = (float64)1.0f;

    // Fast single-load single-exp softmax path when `scoring_mode == 0 && use_groups == 0 && num_chunks <= 5`
    // (covers Qwen4 E=256 [4 chunks] and E<=320): eliminates 2x redundant HBM logit loads & 2x exp() calls!
    const int cache_softmax = (scoring_mode == 0 && use_groups == 0 && num_chunks <= 5) ? 1 : 0;
    float64 cached_exp[5];
    if (scoring_mode == 0) {
      float64 max_vec = (float64)neg_inf;
      if (cache_softmax != 0) {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < num_chunks; ++c) {
          const int col   = c << 6;
          const int valid = s_i32_min(64, num_experts - col);
          const float64 x = mrf_ld_logit_chunk(logits, col, row, valid);
          cached_exp[c] = x;
          max_vec = v_f32_max_b(max_vec, v_f32_sel_less_i32_b(lane, valid, x, neg_inf));
        }
        row_max = mrf_red_max_f32(max_vec);

        float64 sum_vec = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < num_chunks; ++c) {
          const int col   = c << 6;
          const int valid = s_i32_min(64, num_experts - col);
          const float64 ev = v_f32_sel_less_i32_b(lane, valid, tpc_exp_f32_safe(cached_exp[c] - row_max), 0.0f);
          cached_exp[c] = ev;
          sum_vec = sum_vec + ev;
        }
        inv_sum = tpc_rcp_nonneg_f32(mrf_red_add_f32(sum_vec) + 1e-20f);
      } else {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < num_chunks; ++c) {
          const int col   = c << 6;
          const int valid = s_i32_min(64, num_experts - col);
          const float64 x = mrf_ld_logit_chunk(logits, col, row, valid);
          max_vec = v_f32_max_b(max_vec, v_f32_sel_less_i32_b(lane, valid, x, neg_inf));
        }
        row_max = mrf_red_max_f32(max_vec);

        float64 sum_vec = (float64)0.0f;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < num_chunks; ++c) {
          const int col   = c << 6;
          const int valid = s_i32_min(64, num_experts - col);
          const float64 x = mrf_ld_logit_chunk(logits, col, row, valid);
          sum_vec = sum_vec + v_f32_sel_less_i32_b(lane, valid, tpc_exp_f32_safe(x - row_max), 0.0f);
        }
        inv_sum = tpc_rcp_nonneg_f32(mrf_red_add_f32(sum_vec) + 1e-20f);
      }
    }

    // Optional DeepSeek-V3/V4 group-limited routing -> `keep_mask` (lane g == 1 iff kept).
    int64 keep_mask = (int64)1;
    if (use_groups != 0) {
      float64 grp_scores = (float64)neg_inf;
      #pragma clang loop unroll(disable)
      for (int g = 0; g < n_group; ++g) {
        const int g_lo = g * group_size;
        const int g_hi = g_lo + group_size;
        float64 m1_val = (float64)neg_inf;
        int64   m1_idx = (int64)0x7FFFFFFF;
        float64 m2_val = (float64)neg_inf;
        #pragma clang loop unroll(disable)
        for (int pass = 0; pass < 2; ++pass) {
          if (pass == 1 && group_size < 2) break;
          const int64 excl_id = (pass == 1)
                                    ? mrf_red_min_i32(v_i32_sel_eq_f32_b(
                                          m1_val, mrf_red_max_f32(m1_val), m1_idx, 0x7FFFFFFF))
                                    : (int64)(-1);
          #pragma clang loop unroll(disable)
          for (int c = 0; c < num_chunks; ++c) {
            const int col   = c << 6;
            const int valid = s_i32_min(64, num_experts - col);
            const float64 sc  = mrf_eval_score(mrf_ld_logit_chunk(logits, col, row, valid),
                                               scoring_mode, row_max, inv_sum);
            const float64 key = (has_bias != 0) ? (sc + mrf_ld_bias_chunk(correction_bias, col, valid)) : sc;
            const float64 cv  = v_f32_sel_less_i32_b(lane, valid, key, neg_inf);
            const int64 cid   = lane + col;
            const float64 in_g = v_f32_sel_geq_i32_b(
                cid, g_lo, v_f32_sel_less_i32_b(cid, g_hi, cv, neg_inf), neg_inf);
            if (pass == 0) {
              m1_idx = v_i32_sel_grt_f32_b(in_g, m1_val, cid, m1_idx);
              m1_val = v_f32_sel_grt_f32_b(in_g, m1_val, in_g, m1_val);
            } else {
              m2_val = v_f32_max_b(m2_val, v_f32_sel_eq_i32_b(cid, excl_id, neg_inf, in_g));
            }
          }
        }
        const float64 top1_v = mrf_red_max_f32(m1_val);
        const float64 g_sum  = (group_size >= 2) ? (top1_v + mrf_red_max_f32(m2_val)) : top1_v;
        grp_scores = v_f32_sel_eq_i32_b(lane, g, g_sum, grp_scores);
      }

      keep_mask = (int64)0;
      #pragma clang loop unroll(disable)
      for (int tg = 0; tg < topk_group; ++tg) {
        const float64 gmax = mrf_red_max_f32(grp_scores);
        const int64   gwin = mrf_red_min_i32(v_i32_sel_eq_f32_b(grp_scores, gmax, lane, 0x7FFFFFFF));
        keep_mask  = v_i32_sel_eq_i32_b(lane, gwin, 1, keep_mask);
        grp_scores = v_f32_sel_eq_i32_b(lane, gwin, neg_inf, grp_scores);
      }
    }

    // =======================================================================
    // UNIFIED SINGLE-PASS PURE-IN-REGISTER BITONIC TOP-K (0 VLM, 0 SPILLS!)
    //   - `K <= 8`: 8-group bitonic (`max_blk = 8`, `merge_st = 4`) + 3-step collapse!
    //   - `K in 9..64`: 64-lane bitonic (`max_blk = 64`, `merge_st = 32`)!
    // =======================================================================
    uint64  acc_k  = (uint64)0u;
    uint64  acc_id = (uint64)MRF_INVALID_ID;
    float64 acc_w  = (float64)0.0f;

    #pragma clang loop unroll(disable)
    for (int c = 0; c < num_chunks; ++c) {
      const int col   = c << 6;
      const int valid = s_i32_min(64, num_experts - col);
      float64 cw;
      if (cache_softmax != 0) {
        cw = cached_exp[c] * inv_sum;
      } else {
        const float64 x = mrf_ld_logit_chunk(logits, col, row, valid);
        cw = v_f32_sel_less_i32_b(lane, valid, mrf_eval_score(x, scoring_mode, row_max, inv_sum), 0.0f);
      }
      const float64 choice = (has_bias != 0) ? (cw + mrf_ld_bias_chunk(correction_bias, col, valid)) : cw;

      uint64 ck = v_u32_sel_less_i32_b(lane, valid, mrf_f32_to_key(choice), 0u);
      const uint64 raw_cid = (uint64)col + lid;

      if (use_groups != 0) {
        uint64 in_kept = (uint64)0u;
        #pragma clang loop unroll(disable)
        for (int g = 0; g < n_group; ++g) {
          const int64 is_k = mrf_red_max_i32(v_i32_sel_eq_i32_b(lane, g, keep_mask, 0));
          const int g_lo = g * group_size;
          const int g_hi = g_lo + group_size;
          const uint64 hit = v_u32_sel_geq_i32_b(
              (int64)raw_cid, g_lo,
              v_u32_sel_less_i32_b((int64)raw_cid, g_hi, (uint64)is_k, 0u), 0u);
          in_kept = in_kept | hit;
        }
        ck = v_u32_sel_eq_u32_b(in_kept, 0u, 0u, ck);
      }

      uint64 cid = v_u32_sel_eq_u32_b(ck, 0u, MRF_INVALID_ID, raw_cid);

      if (c == 0) {
        MRF_SORT_BLK(ck, cid, cw, max_blk, 1, lid);
        acc_k  = ck;
        acc_id = cid;
        acc_w  = cw;
      } else {
        MRF_SORT_BLK(ck, cid, cw, max_blk, 0, lid);
        const uint64 tc = mrf_is_better(ck, cid, acc_k, acc_id);
        acc_k  = v_u32_sel_eq_u32_b(tc, 1u, ck,  acc_k);
        acc_id = v_u32_sel_eq_u32_b(tc, 1u, cid, acc_id);
        acc_w  = v_f32_sel_eq_u32_b(tc, 1u, cw,  acc_w);
        MRF_MERGE_DESC(acc_k, acc_id, acc_w, merge_st, lid);
      }
    }

    if (use_bitonic8 != 0) {
      MRF_COLLAPSE8_TO_TOP8(acc_k, acc_id, acc_w, lid);
    }

    const uint64 is_valid_slot =
        v_u32_sel_less_i32_b(lane, top_k, v_u32_sel_eq_u32_b(acc_k, 0u, 0u, 1u), 0u);
    const int64 out_id = (int64)v_u32_sel_eq_u32_b(is_valid_slot, 1u, acc_id, 0xFFFFFFFFu);

    float64 out_w = v_f32_sel_eq_u32_b(is_valid_slot, 1u, acc_w, 0.0f);
    if (renormalize != 0) {
      const float64 w_sum = (use_bitonic8 != 0) ? mrf_red8_add_f32(out_w) : mrf_red_add_f32(out_w);
      out_w = out_w * (routed_scale * tpc_rcp_nonneg_f32(w_sum + 1e-20f));
    } else {
      out_w = out_w * routed_scale;
    }

    const int5 out_pos = {0, row, 0, 0, 0};
    v_i32_st_tnsr_partial(out_pos, topk_ids, out_id, out_cnt, 0, 0);
    v_f32_st_tnsr_partial(out_pos, topk_weights, out_w, out_cnt, 0, 0);

    if (exec_mode == 1) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < num_chunks; ++c) {
        const int col   = c << 6;
        const int valid = s_i32_min(64, num_experts - col);
        const int64 cid = lane + col;
        int64 hv = (valid == 64)
                       ? v_i32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, expert_hist, 0)
                       : v_i32_ld_tnsr_partial_b((int5){col, 0, 0, 0, 0}, expert_hist, (char)(valid - 1), 0, 0);
        #pragma clang loop unroll(disable)
        for (int k = 0; k < top_k; ++k) {
          const int64 wk = mrf_red_max_i32(v_i32_sel_eq_i32_b(lane, k, out_id, -2));
          hv = hv + v_i32_sel_eq_i32_b(cid, wk, 1, 0);
        }
        if (valid == 64) {
          v_i32_st_tnsr((int5){col, 0, 0, 0, 0}, expert_hist, hv, 0);
        } else if (valid > 0) {
          v_i32_st_tnsr_partial((int5){col, 0, 0, 0, 0}, expert_hist, hv, (char)(valid - 1), 0, 0);
        }
      }
    }
  }
}
