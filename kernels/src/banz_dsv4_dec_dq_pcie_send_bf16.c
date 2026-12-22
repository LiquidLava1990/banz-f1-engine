// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Dual-Purpose Decode FP8 Dequant -> Direct PCIe Send & 4-Head SRAM MLA Softmax
// (`kernels/src/banz_dsv4_dec_dq_pcie_send_bf16.c`).
//
// Compact (< 24 KiB .text, 10.5 KiB VLM, 0 SFU LUTs, 0 VLM spills) dual-mode decode kernel:
//
//   - Mode 0 (`mode == 0`): FP8 Post-MME Dequant + Optional Residual/Routed Add -> Direct PCIe BF16 Store
//       Dequantizes `attn_o_b_proj` or `dsv4_shared_down` MME output (`raw_out * col_scale * row_scale`),
//       optionally adds an FP32 routed-expert buffer or BF16 residual, and writes BF16 directly to
//       PCIe-mapped `fast_ar_send_va` (zero `memcpy_d2h`). Supports column striping (`n_parts`) so
//       `b=6, N=5120, n_parts=4` saturates all 24 TPCs with 256B-aligned PCIe burst stores, plus
//       optional 4-byte sequence ready signaling to a PCIe-mapped host flag (`t5`).
//
//   - Mode 1 (`mode == 1`): 4-Head Interleaved SRAM MLA Softmax + `inv_l = 1/l`
//       Single-pass 4-head interleaved softmax over Window (256 keys) + Compressed (512 keys) BF16
//       scores in SRAM using 8-way interleaved degree-2 minimax `exp2` + `attn_sink` + 2-iteration
//       Newton-Raphson reciprocal `inv_l = 1/l`, writing BF16 `P_win`, `P_comp`, and FP32 `inv_l`
//       straight to SRAM in ONE 24-TPC launch (`Q=6, H=16, n_groups=4 -> 24 items, 4 heads/TPC`).
//
// Tensor Bindings (8 tensors, dim 0 fastest):
//   Mode 0 (FP8 Dequant -> Direct PCIe Send):
//     0 t0: raw_out    BF16 [N, R] (or FP32 [N, R] when `flags & DQ_FLAG_RAW_F32`)
//     1 t1: row_scale  FP32 [R] or [1, R]
//     2 t2: col_scale  FP32 [N] (linear by default; pre-interleaved [even64, odd64] if `DQ_FLAG_COL_INTERLEAVED`)
//     3 t3: add_buf    FP32 [N, R] (`DQ_FLAG_ADD_F32`) or BF16 [N, R] (`DQ_FLAG_ADD_BF16`); unread if neither set
//     4 t4: out_bf16   BF16 [N, R] (PCIe-mapped `fast_ar_send_va` or HBM/SRAM)
//     5 t5: sig_out    INT32 [1]   (optional PCIe host ready flag; written iff `DQ_FLAG_WRITE_SIG` or `DQ_FLAG_SIG_ONLY`)
//     6 t6: unused     (untouched in Mode 0)
//     7 t7: unused     (untouched in Mode 0)
//
//   Mode 1 (4-Head Interleaved SRAM MLA Softmax):
//     0 t0: s_win      BF16 [256, Rows]  window QK scores in SRAM
//     1 t1: s_comp     BF16 [512, Rows]  compressed/selected QK scores in SRAM (unread if `SM_FLAG_WIN_ONLY`)
//     2 t2: win_mask   BF16 [256, Q]     binary mask (0.0 valid, -inf [0xFF80] masked)
//     3 t3: comp_mask  BF16 [512, Q]     binary mask (unread if `SM_FLAG_WIN_ONLY`)
//     4 t4: attn_sink  FP32 [H]          per-head attention sink logit (unread if `SM_FLAG_NO_SINK`)
//     5 t5: p_win      BF16 [256, Rows]  output window probabilities in SRAM
//     6 t6: p_comp     BF16 [512, Rows]  output compressed probabilities in SRAM (untouched if `SM_FLAG_WIN_ONLY`)
//     7 t7: inv_l      FP32 [Rows] or [1, Rows]  output `1 / l` in SRAM
//
// SRFs (5 scalar arguments):
//   0 mode    int    0 = FP8 dequant -> PCIe BF16 store, 1 = 4-head SRAM MLA softmax + inv_l
//   1 flags   int    Mode 0: bit0 ADD_F32, bit1 ADD_BF16, bit2 RAW_F32, bit3 WRITE_SIG (on start[0]==0),
//                            bit4 SIG_ONLY (1-TPC post-barrier flush + sig write), bit5 COL_INTERLEAVED,
//                            bit6 USE_ALPHA
//                    Mode 1: bit0 WIN_ONLY (skip comp 512), bit1 NO_SINK, bit2 S_F32 (FP32 s_win)
//   2 scale   float  Mode 0: optional alpha multiplier (`DQ_FLAG_USE_ALPHA`); Mode 1: softmax scale `1/sqrt(d)`
//   3 param0  int    Mode 0: `n_parts >= 1` column partitions per row; Mode 1: `n_heads` (multiple of 4)
//   4 param1  int    Mode 0: `sig_val` 32-bit ready flag value; Mode 1: `n_groups >= 1` head groups per query
//
// Index Space / Grid Geometry:
//   Mode 0: `dim 0 = item in [0, R * n_parts)`, `grid = {R * n_parts, 1, 1}`, `box = {ceil(R * n_parts / 24), 1, 1}`
//           (or `{1, 1, 1}` for `DQ_FLAG_SIG_ONLY`).
//   Mode 1: `dim 0 = item in [0, Q * n_groups)`, `grid = {Q * n_groups, 1, 1}`, `box = {ceil(Q * n_groups / 24), 1, 1}`.
//
// Hardware Hygiene:
//   - `.text <= 32 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs), 10.5 KiB VLM (0 spills),
//     NEVER `SW_L0CS` on stores.

#pragma clang fp contract(off)

#include "tpc_math_safe.h"

#define DQ_FLAG_ADD_F32          (1 << 0)
#define DQ_FLAG_ADD_BF16         (1 << 1)
#define DQ_FLAG_RAW_F32          (1 << 2)
#define DQ_FLAG_WRITE_SIG        (1 << 3)
#define DQ_FLAG_SIG_ONLY         (1 << 4)
#define DQ_FLAG_COL_INTERLEAVED  (1 << 5)
#define DQ_FLAG_USE_ALPHA        (1 << 6)

#define SM_FLAG_WIN_ONLY         (1 << 0)
#define SM_FLAG_NO_SINK          (1 << 1)
#define SM_FLAG_S_F32            (1 << 2)

#define DQSM_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | \
   SW_DUAL_GROUP3_EN)

// 10.5 KiB static VLM workspace for Mode 1 (4-head interleaved SRAM MLA softmax; 0 spills).
static __local__ bfloat128 g_sm_sw[8];     // 4 heads x 2 window vecs (2 KiB)
static __local__ bfloat128 g_sm_ss[16];    // 4 heads x 4 comp vecs   (4 KiB)
static __local__ ushort128 g_sm_mk[6];     // 2 win_mask + 4 comp_mask (1.5 KiB)
static __local__ float64   g_sm_m[4];      // 4 heads row max         (1 KiB)
static __local__ float64   g_sm_se[4];     // 4 heads sink exp        (1 KiB)
static __local__ float64   g_sm_sum[4];    // 4 heads partial sum     (1 KiB)

// 4-head interleaved 64-lane horizontal max reduction (pure VPU, hides 4-cycle shuffle latency).
#define DQSM_RED_MAX4(V0, V1, V2, V3, M4, M2, M1) do {                                           \
  (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
  (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
  (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
  (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0)); \
  (V0) = v_f32_max_b((V0), v_f32_mov_dual_group_all_b((V0), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
  (V1) = v_f32_max_b((V1), v_f32_mov_dual_group_all_b((V1), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
  (V2) = v_f32_max_b((V2), v_f32_mov_dual_group_all_b((V2), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
  (V3) = v_f32_max_b((V3), v_f32_mov_dual_group_all_b((V3), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0)); \
  (V0) = v_f32_max_b((V0), v_f32_mov_group_b((V0), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0));              \
  (V1) = v_f32_max_b((V1), v_f32_mov_group_b((V1), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0));              \
  (V2) = v_f32_max_b((V2), v_f32_mov_group_b((V2), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0));              \
  (V3) = v_f32_max_b((V3), v_f32_mov_group_b((V3), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0));              \
  (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (M4), 0, (V0)));                                \
  (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (M4), 0, (V1)));                                \
  (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (M4), 0, (V2)));                                \
  (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (M4), 0, (V3)));                                \
  (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (M2), 0, (V0)));                                \
  (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (M2), 0, (V1)));                                \
  (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (M2), 0, (V2)));                                \
  (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (M2), 0, (V3)));                                \
  (V0) = v_f32_max_b((V0), v_f32_shuffle_b((V0), (M1), 0, (V0)));                                \
  (V1) = v_f32_max_b((V1), v_f32_shuffle_b((V1), (M1), 0, (V1)));                                \
  (V2) = v_f32_max_b((V2), v_f32_shuffle_b((V2), (M1), 0, (V2)));                                \
  (V3) = v_f32_max_b((V3), v_f32_shuffle_b((V3), (M1), 0, (V3)));                                \
} while (0)

// 4-head interleaved 64-lane horizontal sum reduction.
#define DQSM_RED_SUM4(V0, V1, V2, V3, M4, M2, M1) do {                                           \
  (V0) = (V0) + v_f32_mov_dual_group_all_b((V0), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
  (V1) = (V1) + v_f32_mov_dual_group_all_b((V1), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
  (V2) = (V2) + v_f32_mov_dual_group_all_b((V2), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
  (V3) = (V3) + v_f32_mov_dual_group_all_b((V3), 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0); \
  (V0) = (V0) + v_f32_mov_dual_group_all_b((V0), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
  (V1) = (V1) + v_f32_mov_dual_group_all_b((V1), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
  (V2) = (V2) + v_f32_mov_dual_group_all_b((V2), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
  (V3) = (V3) + v_f32_mov_dual_group_all_b((V3), 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0); \
  (V0) = (V0) + v_f32_mov_group_b((V0), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0);                          \
  (V1) = (V1) + v_f32_mov_group_b((V1), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0);                          \
  (V2) = (V2) + v_f32_mov_group_b((V2), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0);                          \
  (V3) = (V3) + v_f32_mov_group_b((V3), 0xFFFFFFFFu, DQSM_SWAP_GRP, 0);                          \
  (V0) = (V0) + v_f32_shuffle_b((V0), (M4), 0, (V0));                                            \
  (V1) = (V1) + v_f32_shuffle_b((V1), (M4), 0, (V1));                                            \
  (V2) = (V2) + v_f32_shuffle_b((V2), (M4), 0, (V2));                                            \
  (V3) = (V3) + v_f32_shuffle_b((V3), (M4), 0, (V3));                                            \
  (V0) = (V0) + v_f32_shuffle_b((V0), (M2), 0, (V0));                                            \
  (V1) = (V1) + v_f32_shuffle_b((V1), (M2), 0, (V1));                                            \
  (V2) = (V2) + v_f32_shuffle_b((V2), (M2), 0, (V2));                                            \
  (V3) = (V3) + v_f32_shuffle_b((V3), (M2), 0, (V3));                                            \
  (V0) = (V0) + v_f32_shuffle_b((V0), (M1), 0, (V0));                                            \
  (V1) = (V1) + v_f32_shuffle_b((V1), (M1), 0, (V1));                                            \
  (V2) = (V2) + v_f32_shuffle_b((V2), (M1), 0, (V2));                                            \
  (V3) = (V3) + v_f32_shuffle_b((V3), (M1), 0, (V3));                                            \
} while (0)

// 4-way 2-iteration Newton-Raphson reciprocal `1 / V` (rel err < 4e-6, 0 SFU LUTs).
#define DQSM_RCP_NR2_X4(V0, V1, V2, V3, O0, O1, O2, O3) do {                                     \
  float64 _r0 = (float64)v_i32_sub_b((int64)0x7EF311C3, (int64)(V0));                            \
  float64 _r1 = (float64)v_i32_sub_b((int64)0x7EF311C3, (int64)(V1));                            \
  float64 _r2 = (float64)v_i32_sub_b((int64)0x7EF311C3, (int64)(V2));                            \
  float64 _r3 = (float64)v_i32_sub_b((int64)0x7EF311C3, (int64)(V3));                            \
  _r0 = _r0 * v_f32_mac_b(-(V0), _r0, (float64)2.0f, 0);                                         \
  _r1 = _r1 * v_f32_mac_b(-(V1), _r1, (float64)2.0f, 0);                                         \
  _r2 = _r2 * v_f32_mac_b(-(V2), _r2, (float64)2.0f, 0);                                         \
  _r3 = _r3 * v_f32_mac_b(-(V3), _r3, (float64)2.0f, 0);                                         \
  (O0) = _r0 * v_f32_mac_b(-(V0), _r0, (float64)2.0f, 0);                                        \
  (O1) = _r1 * v_f32_mac_b(-(V1), _r1, (float64)2.0f, 0);                                        \
  (O2) = _r2 * v_f32_mac_b(-(V2), _r2, (float64)2.0f, 0);                                        \
  (O3) = _r3 * v_f32_mac_b(-(V3), _r3, (float64)2.0f, 0);                                        \
} while (0)

// 4-way degree-2 minimax biased `exp2(T - 127)` for T <= 127 (exact 2^0 = 1.0, < 0.25 BF16 ULP, 0 LUTs).
#define DQSM_EXP2_D2_X4(T0, T1, T2, T3, O0, O1, O2, O3) do {                                     \
  const float64 _tc0 = v_f32_max_b((T0), (float64)0.0f);                                         \
  const float64 _tc1 = v_f32_max_b((T1), (float64)0.0f);                                         \
  const float64 _tc2 = v_f32_max_b((T2), (float64)0.0f);                                         \
  const float64 _tc3 = v_f32_max_b((T3), (float64)0.0f);                                         \
  const float64 _z0  = _tc0 + 12582912.0f;                                                       \
  const float64 _z1  = _tc1 + 12582912.0f;                                                       \
  const float64 _z2  = _tc2 + 12582912.0f;                                                       \
  const float64 _z3  = _tc3 + 12582912.0f;                                                       \
  const float64 _f0  = _tc0 - (_z0 - 12582912.0f);                                               \
  const float64 _f1  = _tc1 - (_z1 - 12582912.0f);                                               \
  const float64 _f2  = _tc2 - (_z2 - 12582912.0f);                                               \
  const float64 _f3  = _tc3 - (_z3 - 12582912.0f);                                               \
  const int64   _b0  = v_i32_shl_b((int64)_z0, 23);                                              \
  const int64   _b1  = v_i32_shl_b((int64)_z1, 23);                                              \
  const int64   _b2  = v_i32_shl_b((int64)_z2, 23);                                              \
  const int64   _b3  = v_i32_shl_b((int64)_z3, 23);                                              \
  float64 _p0 = v_f32_mac_b(_f0, 0.24022651f, (float64)0.70260000f, 0);                          \
  float64 _p1 = v_f32_mac_b(_f1, 0.24022651f, (float64)0.70260000f, 0);                          \
  float64 _p2 = v_f32_mac_b(_f2, 0.24022651f, (float64)0.70260000f, 0);                          \
  float64 _p3 = v_f32_mac_b(_f3, 0.24022651f, (float64)0.70260000f, 0);                          \
  _p0 = v_f32_mac_b(_p0, _f0, (float64)1.0f, 0);                                                 \
  _p1 = v_f32_mac_b(_p1, _f1, (float64)1.0f, 0);                                                 \
  _p2 = v_f32_mac_b(_p2, _f2, (float64)1.0f, 0);                                                 \
  _p3 = v_f32_mac_b(_p3, _f3, (float64)1.0f, 0);                                                 \
  (O0) = _p0 * (float64)_b0;                                                                     \
  (O1) = _p1 * (float64)_b1;                                                                     \
  (O2) = _p2 * (float64)_b2;                                                                     \
  (O3) = _p3 * (float64)_b3;                                                                     \
} while (0)

// 8-way degree-2 minimax biased `exp2(T - 127)` saturating the VPU FMA pipeline.
#define DQSM_EXP2_D2_X8(T0, T1, T2, T3, T4, T5, T6, T7, O0, O1, O2, O3, O4, O5, O6, O7) do {     \
  DQSM_EXP2_D2_X4(T0, T1, T2, T3, O0, O1, O2, O3);                                               \
  DQSM_EXP2_D2_X4(T4, T5, T6, T7, O4, O5, O6, O7);                                               \
} while (0)

static inline bfloat128 dq_process_tile128(tensor raw_out,
                                           tensor col_scale,
                                           tensor add_buf,
                                           const int col,
                                           const int r,
                                           const float64 rs,
                                           const int raw_f32,
                                           const int col_interleaved,
                                           const int add_f32,
                                           const int add_bf16) {
  const float64 cs0 = v_f32_ld_tnsr_b((int5){col, 0, 0, 0, 0}, col_scale, 0) * rs;
  const float64 cs1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, col_scale, 0) * rs;

  float128 val;
  if (raw_f32) {
    val.v1 = v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, raw_out, SW_L0CS) * cs0;
    val.v2 = v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, raw_out, SW_L0CS) * cs1;
    if (add_f32) {
      val.v1 = val.v1 + v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, add_buf, SW_L0CS);
      val.v2 = val.v2 + v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, add_buf, SW_L0CS);
    } else if (add_bf16) {
      const float128 af = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, add_buf, SW_L0CS), SW_LINEAR);
      val.v1 = val.v1 + af.v1;
      val.v2 = val.v2 + af.v2;
    }
    return convert_float128_to_bfloat128(val, SW_LINEAR | SW_RHNE);
  }

  const bfloat128 raw_b = v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, raw_out, SW_L0CS);
  if (col_interleaved && !add_f32) {
    const float128 rf = v_convert_bf16_to_f32_all_b(raw_b);
    bfloat128 out_b   = convert_float128_to_bfloat128((float128){rf.v1 * cs0, rf.v2 * cs1}, SW_RHNE);
    if (add_bf16) {
      out_b = out_b + v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, add_buf, SW_L0CS);
    }
    return out_b;
  }

  val = convert_bfloat128_to_float128(raw_b, SW_LINEAR);
  val.v1 = val.v1 * cs0;
  val.v2 = val.v2 * cs1;
  if (add_f32) {
    val.v1 = val.v1 + v_f32_ld_tnsr_b((int5){col, r, 0, 0, 0}, add_buf, SW_L0CS);
    val.v2 = val.v2 + v_f32_ld_tnsr_b((int5){col + 64, r, 0, 0, 0}, add_buf, SW_L0CS);
  } else if (add_bf16) {
    const float128 af = convert_bfloat128_to_float128(
        v_bf16_ld_tnsr_b((int5){col, r, 0, 0, 0}, add_buf, SW_L0CS), SW_LINEAR);
    val.v1 = val.v1 + af.v1;
    val.v2 = val.v2 + af.v2;
  }
  return convert_float128_to_bfloat128(val, SW_LINEAR | SW_RHNE);
}

static inline void dq_mode0_pcie_send(tensor raw_out,
                                      tensor row_scale,
                                      tensor col_scale,
                                      tensor add_buf,
                                      tensor out_bf16,
                                      tensor sig_out,
                                      const int flags,
                                      const float alpha,
                                      const int n_parts_in,
                                      const int sig_val) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  if (flags & DQ_FLAG_SIG_ONLY) {
    if (beg[0] == 0 && beg[1] == 0) {
      cache_flush(0);
      s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, sig_out), sig_val);
      cache_flush(0);
    }
    return;
  }

  const int N = (int)get_dim_size(raw_out, 0);
  const int R = (int)get_dim_size(raw_out, 1);
  if (N <= 0 || (N & 127) != 0 || R <= 0) return;

  const int parts       = (n_parts_in > 1) ? n_parts_in : 1;
  const int total_items = R * parts;
  const int it_beg      = s_i32_max(beg[0], 0);
  const int it_end      = s_i32_min(end[0], total_items);
  if (it_beg >= it_end) return;

  const int total_tiles     = N >> 7;
  const int add_f32         = (flags & DQ_FLAG_ADD_F32) ? 1 : 0;
  const int add_bf16        = (!add_f32 && (flags & DQ_FLAG_ADD_BF16)) ? 1 : 0;
  const int raw_f32         = (flags & DQ_FLAG_RAW_F32) ? 1 : 0;
  const int col_interleaved = (flags & DQ_FLAG_COL_INTERLEAVED) ? 1 : 0;
  const int use_alpha       = (flags & DQ_FLAG_USE_ALPHA) ? 1 : 0;
  const int rs_is_2d        = ((int)get_dim_size(row_scale, 1) > 1) ? 1 : 0;

  int prev_r = -1;
  float64 rs = (float64)1.0f;

  #pragma clang loop unroll(disable)
  for (int item = it_beg; item < it_end; ++item) {
    const int r    = (parts == 1) ? item : (item / parts);
    const int part = (parts == 1) ? 0 : (item - r * parts);
    const int t0   = (total_tiles * part) / parts;
    const int t1   = (total_tiles * (part + 1)) / parts;

    if (r != prev_r) {
      const int5 rs_at = rs_is_2d ? (int5){0, r, 0, 0, 0} : (int5){r, 0, 0, 0, 0};
      const float rsf  = s_f32_ld_g(gen_addr(rs_at, row_scale));
      rs               = (float64)(use_alpha ? (rsf * alpha) : rsf);
      prev_r           = r;
    }

    #pragma clang loop unroll(disable)
    for (int t = t0; t < t1; ++t) {
      const int c0 = t << 7;
      const bfloat128 b0 = dq_process_tile128(
          raw_out, col_scale, add_buf, c0, r, rs, raw_f32, col_interleaved, add_f32, add_bf16);
      v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out_bf16, b0, 0);
    }
  }

  if ((flags & DQ_FLAG_WRITE_SIG) && beg[0] == 0 && beg[1] == 0) {
    cache_flush(0);
    s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, sig_out), sig_val);
    cache_flush(0);
  }
}

// Exact FP32/BF16 arbitrary-width (`1 <= win_w <= 256`, e.g. DSpark exact `w=160/192/256`)
// window-only 4-head interleaved SRAM MLA softmax + `inv_l = 1/l`.
// Uses Cody-Waite degree-6 `TPC_EXP_NEG_F32_QUAD` (<= 2 FP32 ULP, exact 0.0f for masked lanes)
// and 3-iter NR `tpc_rcp_nonneg_f32` (<= 1 FP32 ULP), reusing `g_sm_ss[16]` (0 extra VLM!).
static inline void sm_mode1_mla_4head_win_exact(tensor s_win,
                                                tensor win_mask,
                                                tensor attn_sink,
                                                tensor p_win,
                                                tensor inv_l_out,
                                                const int win_w,
                                                const int s_f32,
                                                const int use_sink,
                                                const int inv_is_2d,
                                                const float scale_w,
                                                const int n_heads,
                                                const int n_groups,
                                                const int h_per_g,
                                                const int it_beg,
                                                const int it_end,
                                                const uchar256 m4,
                                                const uchar256 m2,
                                                const uchar256 m1) {
  if (win_w <= 0 || win_w > 256) return;

  const ushort128 ninf_u16  = (unsigned short)0xFF80u;
  const float64   ninf_f32  = (float64)(uint64)0xFF800000u;
  const ushort128 lid16     = read_lane_id_2b_b();

  #pragma clang loop unroll(disable)
  for (int item = it_beg; item < it_end; ++item) {
    const int q        = (n_groups == 1) ? item : (item / n_groups);
    const int grp      = (n_groups == 1) ? 0 : (item - q * n_groups);
    const int h_beg    = grp * h_per_g;
    const int h_end    = h_beg + h_per_g;
    const int row_base = q * n_heads;

    ushort128 m16_0;
    if (win_w >= 128) {
      m16_0 = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, win_mask);
    } else {
      m16_0 = v_u16_ld_tnsr_partial_b((int5){0, q, 0, 0, 0}, win_mask, (char)(win_w - 1), 0, 0);
      m16_0 = v_u16_sel_less_u16_b(lid16, (unsigned short)win_w, m16_0, ninf_u16);
    }
    ushort128 m16_1 = ninf_u16;
    if (win_w >= 256) {
      m16_1 = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, win_mask);
    } else if (win_w > 128) {
      const int rem = win_w - 128;
      m16_1 = v_u16_ld_tnsr_partial_b((int5){128, q, 0, 0, 0}, win_mask, (char)(rem - 1), 0, 0);
      m16_1 = v_u16_sel_less_u16_b(lid16, (unsigned short)rem, m16_1, ninf_u16);
    }

    const float128 mf0 = convert_bfloat128_to_float128((bfloat128)m16_0, SW_LINEAR);
    const float128 mf1 = convert_bfloat128_to_float128((bfloat128)m16_1, SW_LINEAR);
    g_sm_mk[0] = (ushort128)mf0.v1;
    g_sm_mk[1] = (ushort128)mf0.v2;
    g_sm_mk[2] = (ushort128)mf1.v1;
    g_sm_mk[3] = (ushort128)mf1.v2;

    #pragma clang loop unroll(disable)
    for (int h0 = h_beg; h0 < h_end; h0 += 4) {
      const uint64 um0 = (uint64)g_sm_mk[0];
      const uint64 um1 = (uint64)g_sm_mk[1];
      const uint64 um2 = (uint64)g_sm_mk[2];
      const uint64 um3 = (uint64)g_sm_mk[3];

      // Pass 1: Load exact FP32 or BF16 scores [0..win_w), mask NaN/invalid to -inf, scale, local max.
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 4; ++k) {
        const int r = row_base + h0 + k;
        float64 s0 = ninf_f32, s1 = ninf_f32, s2 = ninf_f32, s3 = ninf_f32;
        if (s_f32) {
          if (win_w >= 64) {
            s0 = v_f32_ld_tnsr_b((int5){0, r, 0, 0, 0}, s_win);
          } else {
            s0 = v_f32_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, s_win, (char)(win_w - 1), 0, 0);
          }
          if (win_w >= 128) {
            s1 = v_f32_ld_tnsr_b((int5){64, r, 0, 0, 0}, s_win);
          } else if (win_w > 64) {
            s1 = v_f32_ld_tnsr_partial_b((int5){64, r, 0, 0, 0}, s_win, (char)(win_w - 65), 0, 0);
          }
          if (win_w >= 192) {
            s2 = v_f32_ld_tnsr_b((int5){128, r, 0, 0, 0}, s_win);
          } else if (win_w > 128) {
            s2 = v_f32_ld_tnsr_partial_b((int5){128, r, 0, 0, 0}, s_win, (char)(win_w - 129), 0, 0);
          }
          if (win_w >= 256) {
            s3 = v_f32_ld_tnsr_b((int5){192, r, 0, 0, 0}, s_win);
          } else if (win_w > 192) {
            s3 = v_f32_ld_tnsr_partial_b((int5){192, r, 0, 0, 0}, s_win, (char)(win_w - 193), 0, 0);
          }
        } else {
          const bfloat128 b0 = (win_w >= 128)
                                   ? v_bf16_ld_tnsr_b((int5){0, r, 0, 0, 0}, s_win)
                                   : v_bf16_ld_tnsr_partial_b((int5){0, r, 0, 0, 0}, s_win, (char)(win_w - 1), 0, 0);
          const float128 f0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
          s0 = f0.v1;
          s1 = f0.v2;
          if (win_w > 128) {
            const bfloat128 b1 =
                (win_w >= 256)
                    ? v_bf16_ld_tnsr_b((int5){128, r, 0, 0, 0}, s_win)
                    : v_bf16_ld_tnsr_partial_b((int5){128, r, 0, 0, 0}, s_win, (char)(win_w - 129), 0, 0);
            const float128 f1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
            s2 = f1.v1;
            s3 = f1.v2;
          }
        }

        s0 = v_f32_sel_geq_u32_b(um0, 0xE0000000u, ninf_f32, s0) * (float64)scale_w;
        s1 = v_f32_sel_geq_u32_b(um1, 0xE0000000u, ninf_f32, s1) * (float64)scale_w;
        s2 = v_f32_sel_geq_u32_b(um2, 0xE0000000u, ninf_f32, s2) * (float64)scale_w;
        s3 = v_f32_sel_geq_u32_b(um3, 0xE0000000u, ninf_f32, s3) * (float64)scale_w;

        g_sm_ss[4 * k + 0] = (bfloat128)s0;
        g_sm_ss[4 * k + 1] = (bfloat128)s1;
        g_sm_ss[4 * k + 2] = (bfloat128)s2;
        g_sm_ss[4 * k + 3] = (bfloat128)s3;

        g_sm_m[k] = v_f32_max_b(v_f32_max_b(s0, s1), v_f32_max_b(s2, s3));
      }

      // 4-head interleaved max reduction + attention sink fold.
      float64 mv0 = g_sm_m[0], mv1 = g_sm_m[1], mv2 = g_sm_m[2], mv3 = g_sm_m[3];
      DQSM_RED_MAX4(mv0, mv1, mv2, mv3, m4, m2, m1);

      if (use_sink) {
        const float64 sk0 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 0, 0, 0, 0, 0}, attn_sink));
        const float64 sk1 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 1, 0, 0, 0, 0}, attn_sink));
        const float64 sk2 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 2, 0, 0, 0, 0}, attn_sink));
        const float64 sk3 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 3, 0, 0, 0, 0}, attn_sink));
        mv0 = v_f32_max_b(mv0, v_f32_max_b(sk0, (float64)(-1.0e30f)));
        mv1 = v_f32_max_b(mv1, v_f32_max_b(sk1, (float64)(-1.0e30f)));
        mv2 = v_f32_max_b(mv2, v_f32_max_b(sk2, (float64)(-1.0e30f)));
        mv3 = v_f32_max_b(mv3, v_f32_max_b(sk3, (float64)(-1.0e30f)));
        float64 se0, se1, se2, se3;
        TPC_EXP_NEG_F32_QUAD(sk0 - mv0, sk1 - mv1, sk2 - mv2, sk3 - mv3, se0, se1, se2, se3);
        g_sm_se[0] = se0; g_sm_se[1] = se1; g_sm_se[2] = se2; g_sm_se[3] = se3;
      } else {
        mv0 = v_f32_max_b(mv0, (float64)(-1.0e30f));
        mv1 = v_f32_max_b(mv1, (float64)(-1.0e30f));
        mv2 = v_f32_max_b(mv2, (float64)(-1.0e30f));
        mv3 = v_f32_max_b(mv3, (float64)(-1.0e30f));
        g_sm_se[0] = (float64)0.0f; g_sm_se[1] = (float64)0.0f;
        g_sm_se[2] = (float64)0.0f; g_sm_se[3] = (float64)0.0f;
      }
      g_sm_m[0] = mv0; g_sm_m[1] = mv1; g_sm_m[2] = mv2; g_sm_m[3] = mv3;

      // Pass 2: Exact exp(s - m) -> mask exact 0.0f -> linear BF16 store [0..win_w) + partial sum.
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 4; ++k) {
        const int r       = row_base + h0 + k;
        const float64 mv  = g_sm_m[k];
        const float64 s0  = (float64)g_sm_ss[4 * k + 0];
        const float64 s1  = (float64)g_sm_ss[4 * k + 1];
        const float64 s2  = (float64)g_sm_ss[4 * k + 2];
        const float64 s3  = (float64)g_sm_ss[4 * k + 3];

        float64 p0, p1, p2, p3;
        TPC_EXP_NEG_F32_QUAD(s0 - mv, s1 - mv, s2 - mv, s3 - mv, p0, p1, p2, p3);
        p0 = v_f32_sel_geq_u32_b(um0, 0xE0000000u, (float64)0.0f, p0);
        p1 = v_f32_sel_geq_u32_b(um1, 0xE0000000u, (float64)0.0f, p1);
        p2 = v_f32_sel_geq_u32_b(um2, 0xE0000000u, (float64)0.0f, p2);
        p3 = v_f32_sel_geq_u32_b(um3, 0xE0000000u, (float64)0.0f, p3);

        g_sm_sum[k] = (p0 + p1) + (p2 + p3);

        const bfloat128 pb0 = convert_float128_to_bfloat128((float128){p0, p1}, SW_LINEAR | SW_RHNE);
        if (win_w >= 128) {
          v_bf16_st_tnsr((int5){0, r, 0, 0, 0}, p_win, pb0, 0);
        } else {
          v_bf16_st_tnsr_partial((int5){0, r, 0, 0, 0}, p_win, pb0, (char)(win_w - 1), 0, 0);
        }
        if (win_w > 128) {
          const bfloat128 pb1 = convert_float128_to_bfloat128((float128){p2, p3}, SW_LINEAR | SW_RHNE);
          if (win_w >= 256) {
            v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, p_win, pb1, 0);
          } else {
            v_bf16_st_tnsr_partial((int5){128, r, 0, 0, 0}, p_win, pb1, (char)(win_w - 129), 0, 0);
          }
        }
      }

      // Interleaved 4-head sum reduction + sink add + exact 3-iter NR reciprocal `inv_l = 1 / l`.
      float64 sv0 = g_sm_sum[0], sv1 = g_sm_sum[1], sv2 = g_sm_sum[2], sv3 = g_sm_sum[3];
      DQSM_RED_SUM4(sv0, sv1, sv2, sv3, m4, m2, m1);
      sv0 = v_f32_max_b(sv0 + g_sm_se[0], (float64)1.0e-30f);
      sv1 = v_f32_max_b(sv1 + g_sm_se[1], (float64)1.0e-30f);
      sv2 = v_f32_max_b(sv2 + g_sm_se[2], (float64)1.0e-30f);
      sv3 = v_f32_max_b(sv3 + g_sm_se[3], (float64)1.0e-30f);

      const float64 il0 = tpc_rcp_nonneg_f32(sv0);
      const float64 il1 = tpc_rcp_nonneg_f32(sv1);
      const float64 il2 = tpc_rcp_nonneg_f32(sv2);
      const float64 il3 = tpc_rcp_nonneg_f32(sv3);

      const int r0 = row_base + h0;
      const int5 d0 = inv_is_2d ? (int5){0, r0 + 0, 0, 0, 0} : (int5){r0 + 0, 0, 0, 0, 0};
      const int5 d1 = inv_is_2d ? (int5){0, r0 + 1, 0, 0, 0} : (int5){r0 + 1, 0, 0, 0, 0};
      const int5 d2 = inv_is_2d ? (int5){0, r0 + 2, 0, 0, 0} : (int5){r0 + 2, 0, 0, 0, 0};
      const int5 d3 = inv_is_2d ? (int5){0, r0 + 3, 0, 0, 0} : (int5){r0 + 3, 0, 0, 0, 0};
      v_f32_st_tnsr_partial(d0, inv_l_out, il0, 0, 0, 0);
      v_f32_st_tnsr_partial(d1, inv_l_out, il1, 0, 0, 0);
      v_f32_st_tnsr_partial(d2, inv_l_out, il2, 0, 0, 0);
      v_f32_st_tnsr_partial(d3, inv_l_out, il3, 0, 0, 0);
    }
  }
}

static inline void sm_mode1_mla_4head(tensor s_win,
                                      tensor s_comp,
                                      tensor win_mask,
                                      tensor comp_mask,
                                      tensor attn_sink,
                                      tensor p_win,
                                      tensor p_comp,
                                      tensor inv_l_out,
                                      const int flags,
                                      const float scale_w,
                                      const int n_heads,
                                      const int n_groups_in) {
  if (n_heads <= 0 || (n_heads & 3) != 0) return;
  const int n_groups = (n_groups_in > 0) ? n_groups_in : 1;
  const int h_per_g  = n_heads / n_groups;
  if (h_per_g <= 0 || (h_per_g & 3) != 0 || h_per_g * n_groups != n_heads) return;

  const int total_rows = (int)get_dim_size(s_win, 1);
  if (total_rows <= 0) return;
  const int Q           = total_rows / n_heads;
  const int total_items = Q * n_groups;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int it_beg = s_i32_max(beg[0], 0);
  const int it_end = s_i32_min(end[0], total_items);
  if (it_beg >= it_end) return;

  const int win_only  = (flags & SM_FLAG_WIN_ONLY) ? 1 : 0;
  const int use_sink  = (flags & SM_FLAG_NO_SINK) ? 0 : 1;
  const int s_f32     = (flags & SM_FLAG_S_F32) ? 1 : 0;
  const int win_w     = (int)get_dim_size(s_win, 0);
  const int inv_is_2d = ((int)get_dim_size(inv_l_out, 1) > 1) ? 1 : 0;

  const float kl_w           = scale_w * TPC_LOG2E_F32;
  const ushort128 ninf_u16   = (unsigned short)0xFF80u;
  const ushort128 mask_thr16 = (unsigned short)0xE000u;

  const uint64 g    = read_lane_id_4b_b() & 7u;
  const uchar256 m4 = (uchar256)((128u + (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((128u + (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((128u + (g ^ 1u)) * 0x01010101u);

  if (win_only && (s_f32 || win_w != 256)) {
    sm_mode1_mla_4head_win_exact(s_win, win_mask, attn_sink, p_win, inv_l_out,
                                 win_w, s_f32, use_sink, inv_is_2d, scale_w,
                                 n_heads, n_groups, h_per_g, it_beg, it_end, m4, m2, m1);
    return;
  }

  #pragma clang loop unroll(disable)
  for (int item = it_beg; item < it_end; ++item) {
    const int q        = (n_groups == 1) ? item : (item / n_groups);
    const int grp      = (n_groups == 1) ? 0 : (item - q * n_groups);
    const int h_beg    = grp * h_per_g;
    const int h_end    = h_beg + h_per_g;
    const int row_base = q * n_heads;

    g_sm_mk[0] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, win_mask);
    g_sm_mk[1] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, win_mask);
    if (!win_only) {
      g_sm_mk[2] = v_u16_ld_tnsr_b((int5){0, q, 0, 0, 0}, comp_mask);
      g_sm_mk[3] = v_u16_ld_tnsr_b((int5){128, q, 0, 0, 0}, comp_mask);
      g_sm_mk[4] = v_u16_ld_tnsr_b((int5){256, q, 0, 0, 0}, comp_mask);
      g_sm_mk[5] = v_u16_ld_tnsr_b((int5){384, q, 0, 0, 0}, comp_mask);
    }

    #pragma clang loop unroll(disable)
    for (int h0 = h_beg; h0 < h_end; h0 += 4) {
      const ushort128 mk0 = g_sm_mk[0];
      const ushort128 mk1 = g_sm_mk[1];

      // Pass 1: Load + binary mask + local BF16 max across 4 heads (2 heads/iter).
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 4; k += 2) {
        const int ra = row_base + h0 + k;
        const int rb = ra + 1;
        const bfloat128 bwa0 = (bfloat128)v_u16_sel_geq_u16_b(
            mk0, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, s_win));
        const bfloat128 bwa1 = (bfloat128)v_u16_sel_geq_u16_b(
            mk1, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, s_win));
        const bfloat128 bwb0 = (bfloat128)v_u16_sel_geq_u16_b(
            mk0, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, s_win));
        const bfloat128 bwb1 = (bfloat128)v_u16_sel_geq_u16_b(
            mk1, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, s_win));

        g_sm_sw[2 * k + 0] = bwa0;
        g_sm_sw[2 * k + 1] = bwa1;
        g_sm_sw[2 * k + 2] = bwb0;
        g_sm_sw[2 * k + 3] = bwb1;

        bfloat128 mba = v_bf16_max_b(bwa0, bwa1);
        bfloat128 mbb = v_bf16_max_b(bwb0, bwb1);

        if (!win_only) {
          const ushort128 mk2 = g_sm_mk[2], mk3 = g_sm_mk[3], mk4 = g_sm_mk[4], mk5 = g_sm_mk[5];
          const bfloat128 bsa0 = (bfloat128)v_u16_sel_geq_u16_b(
              mk2, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){0, ra, 0, 0, 0}, s_comp));
          const bfloat128 bsa1 = (bfloat128)v_u16_sel_geq_u16_b(
              mk3, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){128, ra, 0, 0, 0}, s_comp));
          const bfloat128 bsa2 = (bfloat128)v_u16_sel_geq_u16_b(
              mk4, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){256, ra, 0, 0, 0}, s_comp));
          const bfloat128 bsa3 = (bfloat128)v_u16_sel_geq_u16_b(
              mk5, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){384, ra, 0, 0, 0}, s_comp));
          const bfloat128 bsb0 = (bfloat128)v_u16_sel_geq_u16_b(
              mk2, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){0, rb, 0, 0, 0}, s_comp));
          const bfloat128 bsb1 = (bfloat128)v_u16_sel_geq_u16_b(
              mk3, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){128, rb, 0, 0, 0}, s_comp));
          const bfloat128 bsb2 = (bfloat128)v_u16_sel_geq_u16_b(
              mk4, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){256, rb, 0, 0, 0}, s_comp));
          const bfloat128 bsb3 = (bfloat128)v_u16_sel_geq_u16_b(
              mk5, mask_thr16, ninf_u16, v_u16_ld_tnsr_b((int5){384, rb, 0, 0, 0}, s_comp));

          g_sm_ss[4 * k + 0] = bsa0; g_sm_ss[4 * k + 1] = bsa1;
          g_sm_ss[4 * k + 2] = bsa2; g_sm_ss[4 * k + 3] = bsa3;
          g_sm_ss[4 * k + 4] = bsb0; g_sm_ss[4 * k + 5] = bsb1;
          g_sm_ss[4 * k + 6] = bsb2; g_sm_ss[4 * k + 7] = bsb3;

          mba = v_bf16_max_b(mba, v_bf16_max_b(v_bf16_max_b(bsa0, bsa1), v_bf16_max_b(bsa2, bsa3)));
          mbb = v_bf16_max_b(mbb, v_bf16_max_b(v_bf16_max_b(bsb0, bsb1), v_bf16_max_b(bsb2, bsb3)));
        }

        const float128 mfa = v_convert_bf16_to_f32_all_b(mba);
        const float128 mfb = v_convert_bf16_to_f32_all_b(mbb);
        g_sm_m[k + 0]      = v_f32_max_b(mfa.v1, mfa.v2) * scale_w;
        g_sm_m[k + 1]      = v_f32_max_b(mfb.v1, mfb.v2) * scale_w;
      }

      // Interleaved 4-head max reduction + attention sink fold.
      float64 mv0 = g_sm_m[0], mv1 = g_sm_m[1], mv2 = g_sm_m[2], mv3 = g_sm_m[3];
      DQSM_RED_MAX4(mv0, mv1, mv2, mv3, m4, m2, m1);

      if (use_sink) {
        const float64 sk0 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 0, 0, 0, 0, 0}, attn_sink));
        const float64 sk1 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 1, 0, 0, 0, 0}, attn_sink));
        const float64 sk2 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 2, 0, 0, 0, 0}, attn_sink));
        const float64 sk3 = (float64)s_f32_ld_g(gen_addr((int5){h0 + 3, 0, 0, 0, 0}, attn_sink));
        mv0 = v_f32_max_b(mv0, v_f32_max_b(sk0, (float64)(-1.0e30f)));
        mv1 = v_f32_max_b(mv1, v_f32_max_b(sk1, (float64)(-1.0e30f)));
        mv2 = v_f32_max_b(mv2, v_f32_max_b(sk2, (float64)(-1.0e30f)));
        mv3 = v_f32_max_b(mv3, v_f32_max_b(sk3, (float64)(-1.0e30f)));
        float64 se0, se1, se2, se3;
        DQSM_EXP2_D2_X4(v_f32_mac_b(sk0 - mv0, (float64)TPC_LOG2E_F32, (float64)127.0f, 0),
                        v_f32_mac_b(sk1 - mv1, (float64)TPC_LOG2E_F32, (float64)127.0f, 0),
                        v_f32_mac_b(sk2 - mv2, (float64)TPC_LOG2E_F32, (float64)127.0f, 0),
                        v_f32_mac_b(sk3 - mv3, (float64)TPC_LOG2E_F32, (float64)127.0f, 0),
                        se0, se1, se2, se3);
        g_sm_se[0] = se0; g_sm_se[1] = se1; g_sm_se[2] = se2; g_sm_se[3] = se3;
      } else {
        mv0 = v_f32_max_b(mv0, (float64)(-1.0e30f));
        mv1 = v_f32_max_b(mv1, (float64)(-1.0e30f));
        mv2 = v_f32_max_b(mv2, (float64)(-1.0e30f));
        mv3 = v_f32_max_b(mv3, (float64)(-1.0e30f));
        g_sm_se[0] = (float64)0.0f; g_sm_se[1] = (float64)0.0f;
        g_sm_se[2] = (float64)0.0f; g_sm_se[3] = (float64)0.0f;
      }
      g_sm_m[0] = mv0; g_sm_m[1] = mv1; g_sm_m[2] = mv2; g_sm_m[3] = mv3;

      // Pass 2A: Window-256 exp2 -> P_win BF16 store (2 heads / 8 vectors per iter).
      #pragma clang loop unroll(disable)
      for (int k = 0; k < 4; k += 2) {
        const int ra      = row_base + h0 + k;
        const int rb      = ra + 1;
        const float64 nba = v_f32_mac_b(g_sm_m[k + 0], (float64)(-TPC_LOG2E_F32), (float64)127.0f, 0);
        const float64 nbb = v_f32_mac_b(g_sm_m[k + 1], (float64)(-TPC_LOG2E_F32), (float64)127.0f, 0);
        const float128 fa0 = v_convert_bf16_to_f32_all_b(g_sm_sw[2 * k + 0]);
        const float128 fa1 = v_convert_bf16_to_f32_all_b(g_sm_sw[2 * k + 1]);
        const float128 fb0 = v_convert_bf16_to_f32_all_b(g_sm_sw[2 * k + 2]);
        const float128 fb1 = v_convert_bf16_to_f32_all_b(g_sm_sw[2 * k + 3]);

        float64 pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o;
        DQSM_EXP2_D2_X8(v_f32_mac_b(fa0.v1, (float64)kl_w, nba, 0),
                        v_f32_mac_b(fa0.v2, (float64)kl_w, nba, 0),
                        v_f32_mac_b(fa1.v1, (float64)kl_w, nba, 0),
                        v_f32_mac_b(fa1.v2, (float64)kl_w, nba, 0),
                        v_f32_mac_b(fb0.v1, (float64)kl_w, nbb, 0),
                        v_f32_mac_b(fb0.v2, (float64)kl_w, nbb, 0),
                        v_f32_mac_b(fb1.v1, (float64)kl_w, nbb, 0),
                        v_f32_mac_b(fb1.v2, (float64)kl_w, nbb, 0),
                        pa0e, pa0o, pa1e, pa1o, pb0e, pb0o, pb1e, pb1o);

        g_sm_sum[k + 0] = (pa0e + pa0o) + (pa1e + pa1o);
        g_sm_sum[k + 1] = (pb0e + pb0o) + (pb1e + pb1o);

        v_bf16_st_tnsr((int5){0,   ra, 0, 0, 0}, p_win,
                       convert_float128_to_bfloat128((float128){pa0e, pa0o}, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){128, ra, 0, 0, 0}, p_win,
                       convert_float128_to_bfloat128((float128){pa1e, pa1o}, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){0,   rb, 0, 0, 0}, p_win,
                       convert_float128_to_bfloat128((float128){pb0e, pb0o}, SW_RHNE), 0);
        v_bf16_st_tnsr((int5){128, rb, 0, 0, 0}, p_win,
                       convert_float128_to_bfloat128((float128){pb1e, pb1o}, SW_RHNE), 0);
      }

      // Pass 2B: Compressed-512 exp2 -> P_comp BF16 store (1 head / 8 vectors per iter).
      if (!win_only) {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < 4; ++k) {
          const int r       = row_base + h0 + k;
          const float64 nb  = v_f32_mac_b(g_sm_m[k], (float64)(-TPC_LOG2E_F32), (float64)127.0f, 0);
          const float128 f0 = v_convert_bf16_to_f32_all_b(g_sm_ss[4 * k + 0]);
          const float128 f1 = v_convert_bf16_to_f32_all_b(g_sm_ss[4 * k + 1]);
          const float128 f2 = v_convert_bf16_to_f32_all_b(g_sm_ss[4 * k + 2]);
          const float128 f3 = v_convert_bf16_to_f32_all_b(g_sm_ss[4 * k + 3]);

          float64 p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o;
          DQSM_EXP2_D2_X8(v_f32_mac_b(f0.v1, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f0.v2, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f1.v1, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f1.v2, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f2.v1, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f2.v2, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f3.v1, (float64)kl_w, nb, 0),
                          v_f32_mac_b(f3.v2, (float64)kl_w, nb, 0),
                          p0e, p0o, p1e, p1o, p2e, p2o, p3e, p3o);

          const float64 csum = ((p0e + p0o) + (p1e + p1o)) + ((p2e + p2o) + (p3e + p3o));
          g_sm_sum[k]        = g_sm_sum[k] + csum;

          v_bf16_st_tnsr((int5){0,   r, 0, 0, 0}, p_comp,
                         convert_float128_to_bfloat128((float128){p0e, p0o}, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){128, r, 0, 0, 0}, p_comp,
                         convert_float128_to_bfloat128((float128){p1e, p1o}, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){256, r, 0, 0, 0}, p_comp,
                         convert_float128_to_bfloat128((float128){p2e, p2o}, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){384, r, 0, 0, 0}, p_comp,
                         convert_float128_to_bfloat128((float128){p3e, p3o}, SW_RHNE), 0);
        }
      }

      // Interleaved 4-head sum reduction + sink add + 2-iter NR `inv_l = 1 / l` store.
      float64 sv0 = g_sm_sum[0], sv1 = g_sm_sum[1], sv2 = g_sm_sum[2], sv3 = g_sm_sum[3];
      DQSM_RED_SUM4(sv0, sv1, sv2, sv3, m4, m2, m1);
      sv0 = v_f32_max_b(sv0 + g_sm_se[0], (float64)1.0e-30f);
      sv1 = v_f32_max_b(sv1 + g_sm_se[1], (float64)1.0e-30f);
      sv2 = v_f32_max_b(sv2 + g_sm_se[2], (float64)1.0e-30f);
      sv3 = v_f32_max_b(sv3 + g_sm_se[3], (float64)1.0e-30f);

      float64 il0, il1, il2, il3;
      DQSM_RCP_NR2_X4(sv0, sv1, sv2, sv3, il0, il1, il2, il3);

      const int r0 = row_base + h0;
      const int5 d0 = inv_is_2d ? (int5){0, r0 + 0, 0, 0, 0} : (int5){r0 + 0, 0, 0, 0, 0};
      const int5 d1 = inv_is_2d ? (int5){0, r0 + 1, 0, 0, 0} : (int5){r0 + 1, 0, 0, 0, 0};
      const int5 d2 = inv_is_2d ? (int5){0, r0 + 2, 0, 0, 0} : (int5){r0 + 2, 0, 0, 0, 0};
      const int5 d3 = inv_is_2d ? (int5){0, r0 + 3, 0, 0, 0} : (int5){r0 + 3, 0, 0, 0, 0};
      v_f32_st_tnsr_partial(d0, inv_l_out, il0, 0, 0, 0);
      v_f32_st_tnsr_partial(d1, inv_l_out, il1, 0, 0, 0);
      v_f32_st_tnsr_partial(d2, inv_l_out, il2, 0, 0, 0);
      v_f32_st_tnsr_partial(d3, inv_l_out, il3, 0, 0, 0);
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
          int mode,
          int flags,
          float scale,
          int param0,
          int param1) {
  if (mode == 0) {
    dq_mode0_pcie_send(t0, t1, t2, t3, t4, t5, flags, scale, param0, param1);
  } else if (mode == 1) {
    sm_mode1_mla_4head(t0, t1, t2, t3, t4, t5, t6, t7, flags, scale, param0, param1);
  }
}
