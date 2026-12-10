// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C 16x16 Block-Recursive Causal Diagonal Inverse
// (`H1 Tier 1 #11`, Qwen4 GDN + GLM-5.3 KDA prefill WY inverse).
//
// Computes the exact matrix inverse U = (I + scale_a * strict_lower(A))^-1 for batched
// 16x16 lower-triangular diagonal blocks, eliminating 6 full [BV, 64, 64] doubling GEMMs
// and ~44 MiB/layer of intermediate HBM writes during chunked GDN/KDA prefill.
//
// Vectorization & Gaudi 2 hardware design:
//   - Solves 4 INDEPENDENT 16x16 blocks simultaneously in a single `float64` VRF register:
//       DG0 (lanes  0..15) = block b + 0
//       DG1 (lanes 16..31) = block b + 1
//       DG2 (lanes 32..47) = block b + 2
//       DG3 (lanes 48..63) = block b + 3
//   - Compact 4 KiB VLM row bank (`g_u_vlm[16]`) holds solved rows U[0..i-1] on-chip with
//     ZERO compiler VLM/SLM register spills, ZERO scalar HBM reloads inside the 16x16 solve,
//     and tiny `.text` (~6 KiB, < 10% of the 64 KiB TPC I-cache!).
//   - Dual-group broadcast of `A[i, k]` across all 4 independent blocks simultaneously uses
//     ONE `v_f32_shuffle_b` per elimination step with Gaudi 2 bit-5 (`0x20`) source-group encoding:
//       idx(k) = 0x80 | ((k & 8) << 2) | (k & 7)   for k in [0..15].
//   - Diagonal and upper-triangular entries of `a_in` (j >= i) are NEVER read into the solve:
//     row 0 is exact e_0 = [1, 0, ..., 0], row i solves:
//       U[i, :] = e_i - sum_{k=0}^{i-1} (scale_a * A[i, k]) * U[k, :]
//     via fused `v_f32_mac_b(a_ik, u_k, u_i, SW_NEG)`.
//   - Strictly < 64 KiB .text, ZERO SFU LUTs (`lookup_1c/2c == 0`, `calc_fp_special == 0`,
//     `.tpc_metadata[4] == 0`), ZERO `.rodata`, ZERO `SW_LANE_k`, explicit `(cnt, 0, SW_L0CS)`
//     on loads and `(cnt, 0, 0)` on stores (never `SW_L0CS` on stores, which aliases `SW_PACK_DT`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c gdn_diag_inv16_bf16.c -o gdn_diag_inv16_bf16.o
//
// Tensor 0 (a_in):       BF16 [16, 16, num_blocks]  (PyTorch [num_blocks, 16, 16], dim0 = col j)
// Tensor 1 (u_out):      BF16 or FP32 [16, 16, num_blocks] (selected by `out_is_f32`)
// SRF 0 (num_blocks):    int    number of 16x16 blocks (if <= 0, inferred from get_dim_size(a_in, 2))
// SRF 1 (out_is_f32):    int    0 = BF16 (SW_RHNE) output, non-zero = FP32 output
//                               (recommended: default out_is_f32 = 1 at call sites so WY inverse
//                                entry growth avoids BF16 rounding before downstream WY products)
// SRF 2 (scale_a):       float  scalar multiplier on A (1.0f for (I+A)^-1, -1.0f for (I-A)^-1)
//
// Index space:
//   dim 0 = block index b in [0, num_blocks), cleanly partitioned across all 24 TPCs.

// 16 rows x 256 B = 4 KiB static on-chip VLM (5% of 80 KiB unlocked Large-VLM).
static __local__ float64 g_u_vlm[16];

// Load row `row_i` (16 BF16 elements) for up to 4 blocks [b_base .. b_base + n_valid - 1]
// into the 4 dual-groups (DG0..DG3) of a single FP32 `float64` register.
static inline float64 gdn_load_row4_bf16(tensor a_in,
                                         int row_i,
                                         int b_base,
                                         int n_valid,
                                         float scale_a) {
  const bfloat128 r0 =
      v_bf16_ld_tnsr_partial_b((int5){0, row_i, b_base, 0, 0}, a_in, (char)15, 0, SW_L0CS);
  float64 packed = convert_bfloat128_to_float128(r0, SW_LINEAR).v1;

  if (n_valid > 1) {
    const bfloat128 r1 =
        v_bf16_ld_tnsr_partial_b((int5){0, row_i, b_base + 1, 0, 0}, a_in, (char)15, 0, SW_L0CS);
    const float64 f1 = convert_bfloat128_to_float128(r1, SW_LINEAR).v1;
    packed = v_f32_mov_dual_group_all_b(f1, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 3, 0, 0), packed);
  }
  if (n_valid > 2) {
    const bfloat128 r2 =
        v_bf16_ld_tnsr_partial_b((int5){0, row_i, b_base + 2, 0, 0}, a_in, (char)15, 0, SW_L0CS);
    const float64 f2 = convert_bfloat128_to_float128(r2, SW_LINEAR).v1;
    packed = v_f32_mov_dual_group_all_b(f2, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 3, 0), packed);
  }
  if (n_valid > 3) {
    const bfloat128 r3 =
        v_bf16_ld_tnsr_partial_b((int5){0, row_i, b_base + 3, 0, 0}, a_in, (char)15, 0, SW_L0CS);
    const float64 f3 = convert_bfloat128_to_float128(r3, SW_LINEAR).v1;
    packed = v_f32_mov_dual_group_all_b(f3, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(0, 0, 0, 3), packed);
  }
  if (scale_a != 1.0f) {
    packed = packed * scale_a;
  }
  return packed;
}

// Store 16-element solved row `ui` from DG0..DG3 to u_out for [b_base .. b_base + n_valid - 1].
static inline void gdn_store_row4(tensor u_out,
                                  int row_i,
                                  int b_base,
                                  int n_valid,
                                  int out_is_f32,
                                  float64 ui,
                                  float64 zero_f) {
  if (out_is_f32 != 0) {
    v_f32_st_tnsr_partial((int5){0, row_i, b_base, 0, 0}, u_out, ui, (char)15, 0, 0);
    if (n_valid > 1) {
      const float64 d1 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
      v_f32_st_tnsr_partial((int5){0, row_i, b_base + 1, 0, 0}, u_out, d1, (char)15, 0, 0);
    }
    if (n_valid > 2) {
      const float64 d2 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 2, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
      v_f32_st_tnsr_partial((int5){0, row_i, b_base + 2, 0, 0}, u_out, d2, (char)15, 0, 0);
    }
    if (n_valid > 3) {
      const float64 d3 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
      v_f32_st_tnsr_partial((int5){0, row_i, b_base + 3, 0, 0}, u_out, d3, (char)15, 0, 0);
    }
    return;
  }

  const bfloat128 b0 = convert_float128_to_bfloat128((float128){ui, zero_f}, SW_LINEAR | SW_RHNE);
  v_bf16_st_tnsr_partial((int5){0, row_i, b_base, 0, 0}, u_out, b0, (char)15, 0, 0);
  if (n_valid > 1) {
    const float64 d1 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 1, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
    const bfloat128 b1 = convert_float128_to_bfloat128((float128){d1, zero_f}, SW_LINEAR | SW_RHNE);
    v_bf16_st_tnsr_partial((int5){0, row_i, b_base + 1, 0, 0}, u_out, b1, (char)15, 0, 0);
  }
  if (n_valid > 2) {
    const float64 d2 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 2, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
    const bfloat128 b2 = convert_float128_to_bfloat128((float128){d2, zero_f}, SW_LINEAR | SW_RHNE);
    v_bf16_st_tnsr_partial((int5){0, row_i, b_base + 2, 0, 0}, u_out, b2, (char)15, 0, 0);
  }
  if (n_valid > 3) {
    const float64 d3 = v_f32_mov_dual_group_all_b(ui, 0xFFFFFFFFu, 3, 0, 0, 0, MkWrA(3, 0, 0, 0), zero_f);
    const bfloat128 b3 = convert_float128_to_bfloat128((float128){d3, zero_f}, SW_LINEAR | SW_RHNE);
    v_bf16_st_tnsr_partial((int5){0, row_i, b_base + 3, 0, 0}, u_out, b3, (char)15, 0, 0);
  }
}

void main(tensor a_in, tensor u_out, int num_blocks, int out_is_f32, float scale_a) {
  const int dim_col = (int)get_dim_size(a_in, 0);
  const int dim_row = (int)get_dim_size(a_in, 1);
  const int dim_blk = (int)get_dim_size(a_in, 2);
  if (dim_col < 16 || dim_row < 16 || dim_blk <= 0) {
    return;
  }

  const int total_blocks = (num_blocks > 0) ? s_i32_min(num_blocks, dim_blk) : dim_blk;
  if ((int)get_dim_size(u_out, 0) < 16 || (int)get_dim_size(u_out, 1) < 16 ||
      (int)get_dim_size(u_out, 2) < total_blocks) {
    return;
  }

  const int5 begin  = get_index_space_offset();
  const int5 end    = begin + get_index_space_size();
  const int b_begin = s_i32_max(begin[0], 0);
  const int b_end   = s_i32_min(end[0], total_blocks);
  if (b_begin >= b_end) {
    return;
  }

  const uint64 col     = read_lane_id_4b_b() & 15u;
  const float64 zero_f = (float64)0.0f;
  const float64 one_f  = (float64)1.0f;

  // Row 0 of U = (I + strict_lower(A))^-1 is identically e_0 = [1, 0, ..., 0] for every block.
  const float64 u0 = v_f32_sel_eq_u32_b(col, 0u, one_f, zero_f);
  g_u_vlm[0] = u0;

  #pragma clang loop unroll(disable)
  for (int b = b_begin; b < b_end; b += 4) {
    const int n_valid = s_i32_min(4, b_end - b);
    gdn_store_row4(u_out, 0, b, n_valid, out_is_f32, u0, zero_f);

    // Rolled vectorized forward-substitution: 4 independent 16x16 blocks solved in parallel,
    // ZERO compiler VLM/SLM register spills, ZERO scalar HBM reloads inside the solve!
    #pragma clang loop unroll(disable)
    for (int i = 1; i < 16; ++i) {
      const float64 ai = gdn_load_row4_bf16(a_in, i, b, n_valid, scale_a);
      float64 ui = v_f32_sel_eq_u32_b(col, (unsigned int)i, one_f, zero_f);

      #pragma clang loop unroll(disable)
      for (int k = 0; k < i; ++k) {
        const unsigned int idx_k =
            0x80u | (((unsigned int)k & 8u) << 2u) | ((unsigned int)k & 7u);
        const float64 aik = v_f32_shuffle_b(ai, (uchar256)(unsigned char)idx_k, 0, ai);
        ui = v_f32_mac_b(aik, g_u_vlm[k], ui, SW_NEG);
      }

      g_u_vlm[i] = ui;
      gdn_store_row4(u_out, i, b, n_valid, out_is_f32, ui, zero_f);
    }
  }
}
