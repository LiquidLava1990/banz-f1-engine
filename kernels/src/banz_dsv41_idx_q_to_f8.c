// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DeepSeek V4.1 FP8_143 Matrix-Engine DSA Indexer Prep Kernel
// (`banz_dsv41_idx_q_to_f8.c`).
//
// Dual-mode 24-TPC FP8_143 preparation kernel feeding Gaudi 2 MME FP8_143->BF16
// indexer dot products (`Q_f8 [R_tile*H, 128] x K_f8 [S_tile, 128]^T -> dots_bf16`):
//
//   Mode 0 (`IDX_Q2F8_MODE_QUANT_Q`, grid `{R_pad, 1}`):
//     - Reads `idx_q` BF16 `[128, H_local, R_real]` and `idx_w` BF16/FP32 `[H_local, R_real]`.
//     - Dynamically quantizes each 128-dim query head `(h, r)` to native Gaudi 2 FP8_143:
//         q_scale = max(amax, 1e-30f) / 240.0f
//         q_f8[d, r*H + h] = fp8_143(clamp(q[d, h, r] / q_scale, -240, 240))
//       and fuses the per-head query scale into the FP32 effective weight:
//         w_eff[h, r] = (w[h, r] * w_scale) * q_scale
//     - Zero-fills trailing padded rows (`R_real <= r < R_pad`) and (when `FLAG_CHECK_POS`
//       is set) padding rows with `positions[r] < 0`.
//
//   Mode 1 (`IDX_Q2F8_MODE_GATHER_K`, grid `{S_tile, 1}`):
//     - Gathers active paged indexer keys from `keys_pool` BF16 `[128, blk_size, 1, num_blks]`
//       via `block_tables` I32 `[MB, bt_rows]` (and optional `cand` I32 `[MC, bt_rows]` when
//       `FLAG_USE_CAND` is set) for slot window `[s_start, s_start + s_tile)`.
//     - Dynamically quantizes each gathered 128-dim key `j in [0, s_tile)` to contiguous
//       SRAM/HBM `k_f8` FP8_143 `[128, s_tile]` + `k_scale` FP32 `[s_tile]`:
//         k_scale[j] = max(amax, 1e-30f) / 240.0f
//         k_f8[d, j] = fp8_143(clamp(k[d, j] / k_scale[j], -240, 240))
//     - Out-of-range or invalid slots emit exact `0x00` FP8 bytes and `0.0f` scale.
//
//   Mode 2 (`IDX_Q2F8_MODE_CHECK_CAND`, grid `{24, 1}`):
//     - 24-TPC SIMD verifier checking that `cand` I32 `[MC, R]` is prefix-uniform across all
//       active rows `[0..ref_row]` (where `ref_row` is the last row with `positions[r] >= 0`):
//       every active row holds a contiguous `>= 0` prefix matching `cand[:, ref_row]` followed
//       strictly by `< 0` sentinels.
//     - Writes one 256B cache-line-disjoint status vector per TPC (`probe_res` I32 `[64, 24]`):
//       lane0=tag, lane1=ok (1 or 0), lane2=ref_row, lane3=MC.
//
// Tensor ABI (5 tensors, t0..t4):
//   t0  src_data   Mode 0: idx_q BF16 [128, H, R]       | Mode 1: keys_pool BF16 [128, B, 1, N] | Mode 2: positions I32 [R]
//   t1  src_aux    Mode 0: idx_w BF16/FP32 [H, R]       | Mode 1: block_tables I32 [MB, R_bt]   | Mode 2: unused
//   t2  src_cand   Mode 0: positions I32 [R] (opt)      | Mode 1: cand I32 [MC, R_bt] (opt)     | Mode 2: cand I32 [MC, R]
//   t3  out_f8     Mode 0: q_f8 U8/FP8_143 [128, H*Rp]  | Mode 1: k_f8 U8/FP8_143 [128, S_tile] | Mode 2: unused
//   t4  out_sc     Mode 0: w_eff FP32 [H, R_pad]        | Mode 1: k_scale FP32 [S_tile]         | Mode 2: probe_res I32 [64, 24]
//
// SRF ABI (7 scalars):
//   SRF 0  mode     int    0 = quant_q, 1 = gather_k_f8, 2 = check_cand
//   SRF 1  p1       int    Mode 0: H_local (1..32)      | Mode 1: s_start (>= 0)     | Mode 2: MC (>= 1)
//   SRF 2  p2       int    Mode 0: R_real (>= 0)        | Mode 1: s_tile (> 0)       | Mode 2: R (>= 1)
//   SRF 3  p3       int    Mode 0: R_pad (>= R_real)    | Mode 1: s_valid_max (>= 0) | Mode 2: tag (non-zero)
//   SRF 4  w_scale  float  Mode 0: idx weight scale     | Mode 1: unused (0.0f)      | Mode 2: unused (0.0f)
//   SRF 5  bt_row   int    Mode 0: unused (0)           | Mode 1: block_tables/cand row | Mode 2: unused (0)
//   SRF 6  flags    int    Mode 0: bit0=W_FP32, bit1=CHECK_POS
//                          Mode 1: bit0=USE_CAND
//                          Mode 2: unused (0)
//
// Hardware Hygiene:
//   - Zero SFU LUTs, zero .rodata, 0 B static VLM, 0 B static SLM, < 16 KiB .text.
//   - Zero SW_L0CS on stores; explicit 0 offset on all *_partial stores.
//   - Zero runtime hardware integer division.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/common -c kernels/src/banz_dsv41_idx_q_to_f8.c

#include "../common/tpc_math_safe.h"

#define IDX_Q2F8_MODE_QUANT_Q    0
#define IDX_Q2F8_MODE_GATHER_K   1
#define IDX_Q2F8_MODE_CHECK_CAND 2

#define IDX_Q2F8_FLAG_W_FP32    (1 << 0)
#define IDX_Q2F8_FLAG_CHECK_POS (1 << 1)
#define IDX_Q2F8_FLAG_USE_CAND  (1 << 0)

#define IDX_Q2F8_FP8_MAX     240.0f
#define IDX_Q2F8_INV_FP8_MAX (1.0f / 240.0f)
#define IDX_Q2F8_AMAX_FLOOR  1e-30f

#define IDX_Q2F8_SWAP_GRP                                                                   \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

static inline float64 idx_q2f8_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

static inline float idx_q2f8_sanitize_scalar(float x) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = x;
  return ((v.u & 0x7FFFFFFFu) < 0x7F800000u) ? x : 0.0f;
}

static inline uchar256 idx_q2f8_xor_mask(unsigned int bit) {
  const uint64 g = read_lane_id_4b_b() & 7u;
  return (uchar256)((128u + (g ^ bit)) * 0x01010101u);
}

// Pure-VPU 6-step butterfly max reduction across all 64 FP32 lanes (0 SFU LUTs).
static inline float64 idx_q2f8_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 idx_q2f8_red_max_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_max_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_max_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline int64 idx_q2f8_red_min_i32(int64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_i32_min_b(x, v_i32_mov_group_b(x, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m4, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m2, 0, 0));
  x = v_i32_min_b(x, v_i32_shuffle_b(x, m1, 0, 0));
  return x;
}

static inline uint64 idx_q2f8_red_or_u32(uint64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x | v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x | v_u32_mov_group_b(x, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0);
  x = x | v_u32_shuffle_b(x, m4, 0, 0);
  x = x | v_u32_shuffle_b(x, m2, 0, 0);
  x = x | v_u32_shuffle_b(x, m1, 0, 0);
  return x;
}

typedef struct {
  float64  scale;
  uchar256 bytes;
} IdxQuant128;

typedef struct {
  int q;
  int r;
} IdxDivMod;

// Bit-exact reciprocal for positive finite scale in [1e-30/240, BF16_MAX/240] (strictly below
// tpc_rcp_nonneg_f32's 0x7dffffff downscale threshold): matches tpc_rcp_nonneg_f32 bit-for-bit.
static inline float64 idx_q2f8_rcp_scale(float64 s) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  return y;
}

// Quantizes one 128-dim BF16 vector to 128 bytes of native Gaudi 2 FP8_143 (in low 128B of
// uchar256) and returns broadcast FP32 scale = max(amax, 1e-30f) / 240.0f.
static inline IdxQuant128 idx_q2f8_quant128(bfloat128 raw,
                                            uchar256 m4,
                                            uchar256 m2,
                                            uchar256 m1,
                                            bfloat128 zb) {
  const float128 f = v_convert_bf16_to_f32_all_b(raw, 0);
  const float64 v0 = idx_q2f8_sanitize_f32(f.v1);
  const float64 v1 = idx_q2f8_sanitize_f32(f.v2);
  const float64 local_max = v_f32_max_b(v_f32_abs_b(v0), v_f32_abs_b(v1));
  const float64 amax = idx_q2f8_red_max(local_max, m4, m2, m1);
  const float64 scale = v_f32_max_b(amax, (float64)IDX_Q2F8_AMAX_FLOOR) * IDX_Q2F8_INV_FP8_MAX;
  const float64 inv_scale = idx_q2f8_rcp_scale(scale);
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * inv_scale, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * inv_scale, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);
  const bfloat128 q0 = convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
  const minifloat256 mf = convert_bfloat256_to_minifloat256(
      (bfloat256){q0, zb}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
  IdxQuant128 res;
  res.scale = scale;
  res.bytes = (uchar256)mf;
  return res;
}

// 4-way interleaved FP8_143 quantization of four 128-dim BF16 vectors in parallel:
// hides 4-cycle VPU latency across convert, sanitize, 6-step butterfly reduction, 3-step NR
// reciprocal, clamp, and FP8 pack with 0 SFU LUTs and bit-exact IEEE-754 parity.
#define IDX_Q2F8_QUANT128_QUAD(r0, r1, r2, r3, m4, m2, m1, zb, sc0, sc1, sc2, sc3, o0, o1, o2, o3) \
  do {                                                                                              \
    const float128 _f0 = v_convert_bf16_to_f32_all_b((r0), 0);                                      \
    const float128 _f1 = v_convert_bf16_to_f32_all_b((r1), 0);                                      \
    const float128 _f2 = v_convert_bf16_to_f32_all_b((r2), 0);                                      \
    const float128 _f3 = v_convert_bf16_to_f32_all_b((r3), 0);                                      \
    const float64 _a0 = idx_q2f8_sanitize_f32(_f0.v1);                                              \
    const float64 _b0 = idx_q2f8_sanitize_f32(_f0.v2);                                              \
    const float64 _a1 = idx_q2f8_sanitize_f32(_f1.v1);                                              \
    const float64 _b1 = idx_q2f8_sanitize_f32(_f1.v2);                                              \
    const float64 _a2 = idx_q2f8_sanitize_f32(_f2.v1);                                              \
    const float64 _b2 = idx_q2f8_sanitize_f32(_f2.v2);                                              \
    const float64 _a3 = idx_q2f8_sanitize_f32(_f3.v1);                                              \
    const float64 _b3 = idx_q2f8_sanitize_f32(_f3.v2);                                              \
    float64 _x0 = v_f32_max_b(v_f32_abs_b(_a0), v_f32_abs_b(_b0));                                  \
    float64 _x1 = v_f32_max_b(v_f32_abs_b(_a1), v_f32_abs_b(_b1));                                  \
    float64 _x2 = v_f32_max_b(v_f32_abs_b(_a2), v_f32_abs_b(_b2));                                  \
    float64 _x3 = v_f32_max_b(v_f32_abs_b(_a3), v_f32_abs_b(_b3));                                  \
    float64 _t0 = v_f32_mov_dual_group_all_b(_x0, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);   \
    float64 _t1 = v_f32_mov_dual_group_all_b(_x1, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);   \
    float64 _t2 = v_f32_mov_dual_group_all_b(_x2, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);   \
    float64 _t3 = v_f32_mov_dual_group_all_b(_x3, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);   \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    _t0 = v_f32_mov_dual_group_all_b(_x0, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);           \
    _t1 = v_f32_mov_dual_group_all_b(_x1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);           \
    _t2 = v_f32_mov_dual_group_all_b(_x2, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);           \
    _t3 = v_f32_mov_dual_group_all_b(_x3, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);           \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    _t0 = v_f32_mov_group_b(_x0, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0);                                \
    _t1 = v_f32_mov_group_b(_x1, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0);                                \
    _t2 = v_f32_mov_group_b(_x2, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0);                                \
    _t3 = v_f32_mov_group_b(_x3, 0xFFFFFFFFu, IDX_Q2F8_SWAP_GRP, 0);                                \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    _t0 = v_f32_shuffle_b(_x0, (m4), 0, 0);                                                         \
    _t1 = v_f32_shuffle_b(_x1, (m4), 0, 0);                                                         \
    _t2 = v_f32_shuffle_b(_x2, (m4), 0, 0);                                                         \
    _t3 = v_f32_shuffle_b(_x3, (m4), 0, 0);                                                         \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    _t0 = v_f32_shuffle_b(_x0, (m2), 0, 0);                                                         \
    _t1 = v_f32_shuffle_b(_x1, (m2), 0, 0);                                                         \
    _t2 = v_f32_shuffle_b(_x2, (m2), 0, 0);                                                         \
    _t3 = v_f32_shuffle_b(_x3, (m2), 0, 0);                                                         \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    _t0 = v_f32_shuffle_b(_x0, (m1), 0, 0);                                                         \
    _t1 = v_f32_shuffle_b(_x1, (m1), 0, 0);                                                         \
    _t2 = v_f32_shuffle_b(_x2, (m1), 0, 0);                                                         \
    _t3 = v_f32_shuffle_b(_x3, (m1), 0, 0);                                                         \
    _x0 = v_f32_max_b(_x0, _t0);                                                                    \
    _x1 = v_f32_max_b(_x1, _t1);                                                                    \
    _x2 = v_f32_max_b(_x2, _t2);                                                                    \
    _x3 = v_f32_max_b(_x3, _t3);                                                                    \
    const float64 _s0 = v_f32_max_b(_x0, (float64)IDX_Q2F8_AMAX_FLOOR) * IDX_Q2F8_INV_FP8_MAX;      \
    const float64 _s1 = v_f32_max_b(_x1, (float64)IDX_Q2F8_AMAX_FLOOR) * IDX_Q2F8_INV_FP8_MAX;      \
    const float64 _s2 = v_f32_max_b(_x2, (float64)IDX_Q2F8_AMAX_FLOOR) * IDX_Q2F8_INV_FP8_MAX;      \
    const float64 _s3 = v_f32_max_b(_x3, (float64)IDX_Q2F8_AMAX_FLOOR) * IDX_Q2F8_INV_FP8_MAX;      \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                              \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                              \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                              \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                              \
    _y0 = v_f32_mac_b(_y0, 1.0f - _s0 * _y0, _y0, 0);                                               \
    _y1 = v_f32_mac_b(_y1, 1.0f - _s1 * _y1, _y1, 0);                                               \
    _y2 = v_f32_mac_b(_y2, 1.0f - _s2 * _y2, _y2, 0);                                               \
    _y3 = v_f32_mac_b(_y3, 1.0f - _s3 * _y3, _y3, 0);                                               \
    _y0 = v_f32_mac_b(_y0, 1.0f - _s0 * _y0, _y0, 0);                                               \
    _y1 = v_f32_mac_b(_y1, 1.0f - _s1 * _y1, _y1, 0);                                               \
    _y2 = v_f32_mac_b(_y2, 1.0f - _s2 * _y2, _y2, 0);                                               \
    _y3 = v_f32_mac_b(_y3, 1.0f - _s3 * _y3, _y3, 0);                                               \
    _y0 = v_f32_mac_b(_y0, 1.0f - _s0 * _y0, _y0, 0);                                               \
    _y1 = v_f32_mac_b(_y1, 1.0f - _s1 * _y1, _y1, 0);                                               \
    _y2 = v_f32_mac_b(_y2, 1.0f - _s2 * _y2, _y2, 0);                                               \
    _y3 = v_f32_mac_b(_y3, 1.0f - _s3 * _y3, _y3, 0);                                               \
    const float64 _c0a =                                                                            \
        v_f32_min_b(v_f32_max_b(_a0 * _y0, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c0b =                                                                            \
        v_f32_min_b(v_f32_max_b(_b0 * _y0, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c1a =                                                                            \
        v_f32_min_b(v_f32_max_b(_a1 * _y1, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c1b =                                                                            \
        v_f32_min_b(v_f32_max_b(_b1 * _y1, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c2a =                                                                            \
        v_f32_min_b(v_f32_max_b(_a2 * _y2, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c2b =                                                                            \
        v_f32_min_b(v_f32_max_b(_b2 * _y2, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c3a =                                                                            \
        v_f32_min_b(v_f32_max_b(_a3 * _y3, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const float64 _c3b =                                                                            \
        v_f32_min_b(v_f32_max_b(_b3 * _y3, -IDX_Q2F8_FP8_MAX), IDX_Q2F8_FP8_MAX);                   \
    const bfloat128 _q0 = convert_float128_to_bfloat128((float128){_c0a, _c0b}, SW_RHNE);           \
    const bfloat128 _q1 = convert_float128_to_bfloat128((float128){_c1a, _c1b}, SW_RHNE);           \
    const bfloat128 _q2 = convert_float128_to_bfloat128((float128){_c2a, _c2b}, SW_RHNE);           \
    const bfloat128 _q3 = convert_float128_to_bfloat128((float128){_c3a, _c3b}, SW_RHNE);           \
    const minifloat256 _mf0 =                                                                       \
        convert_bfloat256_to_minifloat256((bfloat256){_q0, (zb)}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);\
    const minifloat256 _mf1 =                                                                       \
        convert_bfloat256_to_minifloat256((bfloat256){_q1, (zb)}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);\
    const minifloat256 _mf2 =                                                                       \
        convert_bfloat256_to_minifloat256((bfloat256){_q2, (zb)}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);\
    const minifloat256 _mf3 =                                                                       \
        convert_bfloat256_to_minifloat256((bfloat256){_q3, (zb)}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);\
    (sc0) = _s0;                                                                                    \
    (sc1) = _s1;                                                                                    \
    (sc2) = _s2;                                                                                    \
    (sc3) = _s3;                                                                                    \
    (o0) = (uchar256)_mf0;                                                                          \
    (o1) = (uchar256)_mf1;                                                                          \
    (o2) = (uchar256)_mf2;                                                                          \
    (o3) = (uchar256)_mf3;                                                                          \
  } while (0)

static inline int idx_q2f8_pow2_shift(int x) {
  if (x <= 0 || (x & (x - 1)) != 0) return -1;
  int sh = 0;
  int v = x;
#pragma clang loop unroll(disable)
  while (v > 1) {
    v >>= 1;
    sh += 1;
  }
  return sh;
}

static inline IdxDivMod idx_q2f8_div_nonneg(int x, int d, int sh) {
  IdxDivMod dm;
  if (sh >= 0) {
    dm.q = x >> sh;
    dm.r = x & (d - 1);
    return dm;
  }
  int q = 0;
  int r = x;
#pragma clang loop unroll(disable)
  while (r >= d) {
    r -= d;
    q += 1;
  }
  dm.q = q;
  dm.r = r;
  return dm;
}

static void idx_q2f8_run_quant_q(tensor idx_q,
                                 tensor idx_w,
                                 tensor positions,
                                 tensor q_f8_out,
                                 tensor w_eff_out,
                                 int H,
                                 int r_real,
                                 int r_pad,
                                 float w_scale,
                                 int flags) {
  if (H < 1 || H > 32 || r_pad <= 0) return;
  if ((int)get_dim_size(idx_q, 0) != 128 || (int)get_dim_size(idx_q, 1) < H) return;
  if ((int)get_dim_size(idx_w, 0) < H) return;
  if ((int)get_dim_size(q_f8_out, 0) != 128 || (int)get_dim_size(q_f8_out, 1) < H * r_pad) return;
  if ((int)get_dim_size(w_eff_out, 0) < H || (int)get_dim_size(w_eff_out, 1) < r_pad) return;

  const int q_rows = (int)get_dim_size(idx_q, 2);
  const int w_rows = (int)get_dim_size(idx_w, 1);
  int r_lim = r_real;
  if (r_lim > q_rows) r_lim = q_rows;
  if (r_lim > w_rows) r_lim = w_rows;
  if (r_lim > r_pad) r_lim = r_pad;
  if (r_lim < 0) r_lim = 0;

  const int check_pos = (flags & IDX_Q2F8_FLAG_CHECK_POS) != 0;
  const int pos_rows = check_pos ? (int)get_dim_size(positions, 0) : 0;
  const int w_is_f32 = (flags & IDX_Q2F8_FLAG_W_FP32) != 0;
  const float ws_clean = idx_q2f8_sanitize_scalar(w_scale);

  const int5 off = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int r_begin = off[0];
  int r_end = off[0] + sz[0];
  if (r_end > r_pad) r_end = r_pad;
  if (r_begin >= r_end) return;

  const uchar256 m4 = idx_q2f8_xor_mask(4u);
  const uchar256 m2 = idx_q2f8_xor_mask(2u);
  const uchar256 m1 = idx_q2f8_xor_mask(1u);
  const uint64 lane_u = read_lane_id_4b_b();
  const bfloat128 zb = (bfloat128)(bf16)0.0f;
  const uchar256 zu = (uchar256)(unsigned char)0u;
  const float64 zf = (float64)0.0f;
  const float64 ws_v = (float64)ws_clean;
  const char w_part_sz = (char)(H - 1);

#pragma clang loop unroll(disable)
  for (int r = r_begin; r < r_end; ++r) {
    int active = (r < r_lim) ? 1 : 0;
    if (active != 0 && check_pos != 0) {
      if (r >= pos_rows || s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) {
        active = 0;
      }
    }
    const int dst_row_base = r * H;
    if (active == 0) {
#pragma clang loop unroll(disable)
      for (int h = 0; h < H; ++h) {
        v_u8_st_tnsr_partial((int5){0, dst_row_base + h, 0, 0, 0}, q_f8_out, zu, (char)127, 0, 0);
      }
      v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, w_eff_out, zf, w_part_sz, 0, 0);
      continue;
    }

    float64 w_row;
    if (w_is_f32 != 0) {
      w_row = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, idx_w, 0);
    } else {
      const bfloat128 w_bf = v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, idx_w, 0);
      w_row = convert_bfloat128_to_float128(w_bf, SW_LINEAR).v1;
    }
    const float64 w_scaled_row = idx_q2f8_sanitize_f32(w_row) * ws_v;
    float64 qsc_row = zf;

    int h = 0;
#pragma clang loop unroll(disable)
    for (; h + 4 <= H; h += 4) {
      const bfloat128 raw0 = v_bf16_ld_tnsr_b((int5){0, h, r, 0, 0}, idx_q, 0);
      const bfloat128 raw1 = v_bf16_ld_tnsr_b((int5){0, h + 1, r, 0, 0}, idx_q, 0);
      const bfloat128 raw2 = v_bf16_ld_tnsr_b((int5){0, h + 2, r, 0, 0}, idx_q, 0);
      const bfloat128 raw3 = v_bf16_ld_tnsr_b((int5){0, h + 3, r, 0, 0}, idx_q, 0);
      float64 sc0, sc1, sc2, sc3;
      uchar256 o0, o1, o2, o3;
      IDX_Q2F8_QUANT128_QUAD(raw0, raw1, raw2, raw3, m4, m2, m1, zb, sc0, sc1, sc2, sc3, o0, o1,
                             o2, o3);
      v_u8_st_tnsr_partial((int5){0, dst_row_base + h, 0, 0, 0}, q_f8_out, o0, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, dst_row_base + h + 1, 0, 0, 0}, q_f8_out, o1, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, dst_row_base + h + 2, 0, 0, 0}, q_f8_out, o2, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, dst_row_base + h + 3, 0, 0, 0}, q_f8_out, o3, (char)127, 0, 0);
      qsc_row = v_f32_sel_eq_u32_b(lane_u, (unsigned int)h, sc0, qsc_row);
      qsc_row = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(h + 1), sc1, qsc_row);
      qsc_row = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(h + 2), sc2, qsc_row);
      qsc_row = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(h + 3), sc3, qsc_row);
    }

#pragma clang loop unroll(disable)
    for (; h < H; ++h) {
      const bfloat128 raw = v_bf16_ld_tnsr_b((int5){0, h, r, 0, 0}, idx_q, 0);
      const IdxQuant128 qr = idx_q2f8_quant128(raw, m4, m2, m1, zb);
      v_u8_st_tnsr_partial((int5){0, dst_row_base + h, 0, 0, 0}, q_f8_out, qr.bytes, (char)127, 0,
                           0);
      qsc_row = v_f32_sel_eq_u32_b(lane_u, (unsigned int)h, qr.scale, qsc_row);
    }

    const float64 w_eff_row = idx_q2f8_sanitize_f32(w_scaled_row * qsc_row);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, w_eff_out, w_eff_row, w_part_sz, 0, 0);
  }
}

#ifdef __TPC__
#define IDX_Q2F8_LD_KEY(PB, BOFF) \
  v_bf16_ld_tnsr_b((int5){0, (BOFF), 0, (PB), 0}, keys_pool, SW_L0CS)
#else
#define IDX_Q2F8_LD_KEY(PB, BOFF) v_bf16_ld_tnsr_b((int5){0, (BOFF), 0, (PB), 0}, keys_pool)
#endif

#define IDX_Q2F8_RESOLVE_KEY(J_VAL, V_OUT, PB_OUT, BOFF_OUT)                                \
  do {                                                                                      \
    const int _s = s_start + (J_VAL);                                                       \
    int _ci = _s;                                                                           \
    if (use_cand != 0) {                                                                    \
      const int _g = _s >> 3;                                                               \
      if (_g >= mc) {                                                                       \
        _ci = -1;                                                                           \
      } else {                                                                              \
        if (_g != last_g) {                                                                 \
          cached_cb = s_i32_ld_g(gen_addr((int5){_g, cand_r, 0, 0, 0}, cand));              \
          last_g = _g;                                                                      \
        }                                                                                   \
        _ci = (cached_cb < 0) ? -1 : ((cached_cb << 3) + (_s & 7));                         \
      }                                                                                     \
    }                                                                                       \
    int _v = (_ci >= 0 && _ci < s_valid_max) ? 1 : 0;                                       \
    int _bo = 0;                                                                            \
    int _pb = -1;                                                                           \
    if (_v != 0) {                                                                          \
      const IdxDivMod _dm = idx_q2f8_div_nonneg(_ci, bsz, bsz_sh);                          \
      const int _lb = _dm.q;                                                                \
      _bo = _dm.r;                                                                          \
      if (_lb < 0 || _lb >= mb) {                                                           \
        _v = 0;                                                                             \
      } else {                                                                              \
        if (_lb != last_lb) {                                                               \
          cached_pb = s_i32_ld_g(gen_addr((int5){_lb, bt_r, 0, 0, 0}, block_tables));       \
          last_lb = _lb;                                                                    \
        }                                                                                   \
        _pb = cached_pb;                                                                    \
        if (_pb < 0 || _pb >= num_blks) _v = 0;                                             \
      }                                                                                     \
    }                                                                                       \
    (V_OUT) = _v;                                                                           \
    (PB_OUT) = _pb;                                                                         \
    (BOFF_OUT) = _bo;                                                                       \
  } while (0)

static void idx_q2f8_run_gather_k(tensor keys_pool,
                                  tensor block_tables,
                                  tensor cand,
                                  tensor k_f8_out,
                                  tensor k_scale_out,
                                  int s_start,
                                  int s_tile,
                                  int s_valid_max,
                                  int bt_row,
                                  int flags) {
  if (s_start < 0 || s_tile <= 0) return;
  const int bsz = (int)get_dim_size(keys_pool, 1);
  const int num_blks = (int)get_dim_size(keys_pool, 3);
  const int mb = (int)get_dim_size(block_tables, 0);
  const int bt_rows = (int)get_dim_size(block_tables, 1);
  if ((int)get_dim_size(keys_pool, 0) != 128 || bsz < 1 || num_blks < 1 || mb < 1 || bt_rows < 1) {
    return;
  }
  if ((int)get_dim_size(k_f8_out, 0) != 128 || (int)get_dim_size(k_f8_out, 1) < s_tile) return;
  if ((int)get_dim_size(k_scale_out, 0) < s_tile) return;

  const int use_cand = (flags & IDX_Q2F8_FLAG_USE_CAND) != 0;
  const int mc = use_cand ? (int)get_dim_size(cand, 0) : 0;
  const int cand_rows = use_cand ? (int)get_dim_size(cand, 1) : 0;
  if (use_cand != 0 && (mc < 1 || cand_rows < 1)) return;

  int bt_r = bt_row;
  if (bt_r < 0) bt_r = 0;
  if (bt_r >= bt_rows) bt_r = bt_rows - 1;
  int cand_r = bt_row;
  if (use_cand != 0) {
    if (cand_r < 0) cand_r = 0;
    if (cand_r >= cand_rows) cand_r = cand_rows - 1;
  }

  const int5 off = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int j_begin = off[0];
  int j_end = off[0] + sz[0];
  if (j_end > s_tile) j_end = s_tile;
  if (j_begin >= j_end) return;

  const int bsz_sh = idx_q2f8_pow2_shift(bsz);
  const uchar256 m4 = idx_q2f8_xor_mask(4u);
  const uchar256 m2 = idx_q2f8_xor_mask(2u);
  const uchar256 m1 = idx_q2f8_xor_mask(1u);
  const uint64 lane_u = read_lane_id_4b_b();
  const bfloat128 zb = (bfloat128)(bf16)0.0f;
  const uchar256 zu = (uchar256)(unsigned char)0u;
  const float64 zf = (float64)0.0f;

  int last_g = -1;
  int cached_cb = -1;
  int last_lb = -1;
  int cached_pb = -1;

  float64 sc_buf = zf;
  int sc_base = j_begin;
  int sc_cnt = 0;

  int j = j_begin;
#pragma clang loop unroll(disable)
  for (; j + 4 <= j_end; j += 4) {
    int vv[4];
    int pp[4];
    int bb[4];
#pragma clang loop unroll(disable)
    for (int k = 0; k < 4; ++k) {
      int vk, pbk, bok;
      IDX_Q2F8_RESOLVE_KEY(j + k, vk, pbk, bok);
      vv[k] = vk;
      pp[k] = pbk;
      bb[k] = bok;
    }

    if ((vv[0] & vv[1] & vv[2] & vv[3]) != 0) {
      const bfloat128 raw0 = IDX_Q2F8_LD_KEY(pp[0], bb[0]);
      const bfloat128 raw1 = IDX_Q2F8_LD_KEY(pp[1], bb[1]);
      const bfloat128 raw2 = IDX_Q2F8_LD_KEY(pp[2], bb[2]);
      const bfloat128 raw3 = IDX_Q2F8_LD_KEY(pp[3], bb[3]);
      float64 sc0, sc1, sc2, sc3;
      uchar256 o0, o1, o2, o3;
      IDX_Q2F8_QUANT128_QUAD(raw0, raw1, raw2, raw3, m4, m2, m1, zb, sc0, sc1, sc2, sc3, o0, o1,
                             o2, o3);
      v_u8_st_tnsr_partial((int5){0, j, 0, 0, 0}, k_f8_out, o0, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 1, 0, 0, 0}, k_f8_out, o1, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 2, 0, 0, 0}, k_f8_out, o2, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 3, 0, 0, 0}, k_f8_out, o3, (char)127, 0, 0);
      sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)sc_cnt, sc0, sc_buf);
      sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(sc_cnt + 1), sc1, sc_buf);
      sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(sc_cnt + 2), sc2, sc_buf);
      sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(sc_cnt + 3), sc3, sc_buf);
    } else if ((vv[0] | vv[1] | vv[2] | vv[3]) == 0) {
      v_u8_st_tnsr_partial((int5){0, j, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 1, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 2, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
      v_u8_st_tnsr_partial((int5){0, j + 3, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
    } else {
#pragma clang loop unroll(disable)
      for (int k = 0; k < 4; ++k) {
        if (vv[k] == 0) {
          v_u8_st_tnsr_partial((int5){0, j + k, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
        } else {
          const bfloat128 raw = IDX_Q2F8_LD_KEY(pp[k], bb[k]);
          const IdxQuant128 kr = idx_q2f8_quant128(raw, m4, m2, m1, zb);
          v_u8_st_tnsr_partial((int5){0, j + k, 0, 0, 0}, k_f8_out, kr.bytes, (char)127, 0, 0);
          sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)(sc_cnt + k), kr.scale, sc_buf);
        }
      }
    }

    sc_cnt += 4;
    if (sc_cnt == 64) {
      v_f32_st_tnsr((int5){sc_base, 0, 0, 0, 0}, k_scale_out, sc_buf, 0);
      sc_buf = zf;
      sc_base += 64;
      sc_cnt = 0;
    }
  }

#pragma clang loop unroll(disable)
  for (; j < j_end; ++j) {
    int valid, pb, boff;
    IDX_Q2F8_RESOLVE_KEY(j, valid, pb, boff);
    if (valid == 0) {
      v_u8_st_tnsr_partial((int5){0, j, 0, 0, 0}, k_f8_out, zu, (char)127, 0, 0);
    } else {
      const bfloat128 raw = IDX_Q2F8_LD_KEY(pb, boff);
      const IdxQuant128 kr = idx_q2f8_quant128(raw, m4, m2, m1, zb);
      v_u8_st_tnsr_partial((int5){0, j, 0, 0, 0}, k_f8_out, kr.bytes, (char)127, 0, 0);
      sc_buf = v_f32_sel_eq_u32_b(lane_u, (unsigned int)sc_cnt, kr.scale, sc_buf);
    }
    sc_cnt += 1;
  }

  if (sc_cnt > 0) {
    v_f32_st_tnsr_partial((int5){sc_base, 0, 0, 0, 0}, k_scale_out, sc_buf, (char)(sc_cnt - 1), 0,
                          0);
  }
}

static void idx_q2f8_run_check_cand(tensor positions,
                                    tensor cand,
                                    tensor probe_res,
                                    int mc,
                                    int rows,
                                    int tag) {
  if (mc < 1 || rows < 1) return;
  if ((int)get_dim_size(positions, 0) < rows) return;
  if ((int)get_dim_size(cand, 0) < mc || (int)get_dim_size(cand, 1) < rows) return;
  if ((int)get_dim_size(probe_res, 0) < 64 || (int)get_dim_size(probe_res, 1) < 24) return;

  const int5 off = get_index_space_offset();
  const int5 sz = get_index_space_size();
  const int tid_begin = off[0];
  int tid_end = off[0] + sz[0];
  if (tid_end > 24) tid_end = 24;
  if (tid_begin >= tid_end) return;

  int last_active = rows - 1;
#pragma clang loop unroll(disable)
  while (last_active >= 0) {
    if (s_i32_ld_g(gen_addr((int5){last_active, 0, 0, 0, 0}, positions)) >= 0) break;
    last_active -= 1;
  }

  const uchar256 m4 = idx_q2f8_xor_mask(4u);
  const uchar256 m2 = idx_q2f8_xor_mask(2u);
  const uchar256 m1 = idx_q2f8_xor_mask(1u);
  const uint64 lane_u = read_lane_id_4b_b();
  const int64 lane_i = (int64)lane_u;
  const int64 neg1 = (int64)-1;
  const int64 big_pos = (int64)0x7FFFFFFF;

#pragma clang loop unroll(disable)
  for (int tid = tid_begin; tid < tid_end; ++tid) {
    int scalar_ok = (last_active >= 0) ? 1 : 0;
    const int ref_row = (last_active >= 0) ? last_active : 0;
    uint64 fail_v = (uint64)0u;
    uint64 all_bad_eq = (uint64)0u;

    if (scalar_ok != 0 && tid == 0) {
      int64 max_pos = neg1;
      int64 min_neg = big_pos;
#pragma clang loop unroll(disable)
      for (int g = 0; g < mc; g += 64) {
        const int64 idx = lane_i + g;
        const int64 raw_ref = v_i32_ld_tnsr_b((int5){g, ref_row, 0, 0, 0}, cand, 0);
        const int64 c_ref = v_i32_sel_less_i32_b(idx, mc, raw_ref, neg1);
        max_pos = v_i32_max_b(max_pos, v_i32_sel_geq_i32_b(c_ref, 0, idx, neg1));
        min_neg = v_i32_min_b(min_neg, v_i32_sel_less_i32_b(c_ref, 0, idx, big_pos));
      }
      const int64 mp = idx_q2f8_red_max_i32(max_pos, m4, m2, m1);
      const int64 mn = idx_q2f8_red_min_i32(min_neg, m4, m2, m1);
      fail_v = fail_v | v_u32_sel_less_i32_b(mp, mn, (uint64)0u, (uint64)1u);
    }

    if (scalar_ok != 0) {
#pragma clang loop unroll(disable)
      for (int r = tid; r < ref_row; r += 24) {
        if (s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) {
          scalar_ok = 0;
          break;
        }
        int64 max_pos = neg1;
        int64 min_neg = big_pos;
#pragma clang loop unroll(disable)
        for (int g = 0; g < mc; g += 64) {
          const int64 idx = lane_i + g;
          const int64 raw_r = v_i32_ld_tnsr_b((int5){g, r, 0, 0, 0}, cand, 0);
          const int64 raw_ref = v_i32_ld_tnsr_b((int5){g, ref_row, 0, 0, 0}, cand, 0);
          const int64 c_r = v_i32_sel_less_i32_b(idx, mc, raw_r, neg1);
          const int64 c_ref = v_i32_sel_less_i32_b(idx, mc, raw_ref, neg1);
          max_pos = v_i32_max_b(max_pos, v_i32_sel_geq_i32_b(c_r, 0, idx, neg1));
          min_neg = v_i32_min_b(min_neg, v_i32_sel_less_i32_b(c_r, 0, idx, big_pos));
          all_bad_eq = all_bad_eq |
                       v_u32_sel_geq_i32_b(c_r, 0, (uint64)(c_r ^ c_ref), (uint64)0u);
        }
        const int64 mp = idx_q2f8_red_max_i32(max_pos, m4, m2, m1);
        const int64 mn = idx_q2f8_red_min_i32(min_neg, m4, m2, m1);
        fail_v = fail_v | v_u32_sel_less_i32_b(mp, mn, (uint64)0u, (uint64)1u);
      }
      fail_v = fail_v | idx_q2f8_red_or_u32(all_bad_eq, m4, m2, m1);
    }

    const int64 ok_v =
        (scalar_ok != 0) ? v_i32_sel_eq_u32_b(fail_v, 0u, (int64)1, (int64)0) : (int64)0;
    int64 out_v = (int64)0;
    out_v = v_i32_sel_eq_u32_b(lane_u, 0u, (int64)tag, out_v);
    out_v = v_i32_sel_eq_u32_b(lane_u, 1u, ok_v, out_v);
    out_v = v_i32_sel_eq_u32_b(lane_u, 2u, (int64)ref_row, out_v);
    out_v = v_i32_sel_eq_u32_b(lane_u, 3u, (int64)mc, out_v);
    v_i32_st_tnsr((int5){0, tid, 0, 0, 0}, probe_res, out_v, 0);
  }
}

void main(tensor src_data,
          tensor src_aux,
          tensor src_cand,
          tensor out_f8,
          tensor out_sc,
          int mode,
          int p1,
          int p2,
          int p3,
          float w_scale,
          int bt_row,
          int flags) {
  if (mode == IDX_Q2F8_MODE_QUANT_Q) {
    idx_q2f8_run_quant_q(src_data, src_aux, src_cand, out_f8, out_sc, p1, p2, p3, w_scale, flags);
  } else if (mode == IDX_Q2F8_MODE_GATHER_K) {
    idx_q2f8_run_gather_k(src_data, src_aux, src_cand, out_f8, out_sc, p1, p2, p3, bt_row, flags);
  } else if (mode == IDX_Q2F8_MODE_CHECK_CAND) {
    idx_q2f8_run_check_cand(src_data, src_cand, out_sc, p1, p2, p3);
  }
}
