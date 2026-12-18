// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Partial NeoX Split-Half Head RoPE (dims [0:64]) +
// Optional Paged BF16 KV Scatter-Write Helper (`rope_neox_head_bf16`).
//
// Zero SFU LUT usage (`.tpc_metadata[4] == 0x00`), zero `SW_L0CS` on stores, zero `SW_LANE_k`,
// full 256-byte cache-line loads & stores (for `head_dim % 128 == 0`, e.g. Qwen4 QSA D=256 and
// Sparse Indexer D=128).
//
// Modes (`mode` SRF):
//   0 = neox_head64_rope:
//         Rotates FIRST 64 dims `[0:64]` with NeoX split-half `rotate_half`:
//           y[i]    = x[i]    * cos[p, i] - x[i+32] * sin[p, i]   (i in 0..31)
//           y[i+32] = x[i+32] * cos[p, i] + x[i]    * sin[p, i]   (i in 0..31)
//         Leaves dims `[64:head_dim]` untouched (copies `[128:head_dim]` when `copy_tail != 0`).
//         Tensor 0 (input):     BF16  [head_dim, num_heads, num_tokens]
//         Tensor 1 (positions): INT32 [num_tokens]
//         Tensor 2 (table):     FP32  [128, max_pos]
//                               table[0..31,  p] = cos(p * inv_freq[0..31])
//                               table[32..63, p] = cos(p * inv_freq[0..31])
//                               table[64..95, p] = sin(p * inv_freq[0..31])
//                               table[96..127,p] = sin(p * inv_freq[0..31])
//         Tensor 3 (output):    BF16  [head_dim, num_heads, num_tokens] (may alias input)
//         SRF 0 (mode):         0
//         SRF 1 (copy_tail):    non-zero copies dims [128:head_dim] (use 0 for in-place)
//         SRF 2 (rotary_dim):   must be 64 (fails safely / no-op otherwise)
//         grid: [num_heads, num_tokens]
//
//   1 = paged_kv_scatter_bf16 (100% backward-compatible + internal Qwen4 P1-2 multi-seq 2D support!):
//         Scatters BF16 KV `[head_dim, num_kv_heads, num_tokens]` into paged cache
//         `[head_dim, block_tokens, num_kv_heads, num_blocks]` at logical `positions[t]`.
//         Tensor 0 (input):     BF16  [head_dim, num_kv_heads, num_tokens]
//         Tensor 1 (positions): INT32 [num_tokens] (1D) OR [num_tokens, 2] (row 0=pos, row 1=seq_id)
//         Tensor 2 (table):     INT32 [max_blocks_per_seq] OR [max_blocks_per_seq, num_seqs]
//         Tensor 3 (output):    BF16  [head_dim, block_tokens, num_kv_heads, num_blocks]
//         SRF 1 (copy_tail):    optional uniform `tokens_per_seq` when `dim1(table) > 1` & 1D `positions`
//                               (0 = legacy single-seq `seq_id = 0`; e.g. 1 for decode, 1+K for verify)
//         grid: [num_kv_heads, num_tokens]
//
//   2 = paged_kv_scatter_packed_bf16 (internal Qwen4 P1-2 packed 1D multi-seq fast path):
//         Same tensors as mode 1 with 1D `positions[t]` encoding `(seq_id << 20) | (pos & 0xFFFFF)`
//         (supports `pos` in `[0, 1_048_575]` for full Qwen4 1M context and `seq_id` in `[0, 2_047]`;
//          negative entries skipped as padding).
//         Both mode 1 and mode 2 replace scalar `/` with shift/mask when `block_tokens` is pow2 (`P2-13`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c rope_neox_head_bf16.c -o rope_neox_head_bf16.o

void main(tensor input,
          tensor positions,
          tensor table,
          tensor output,
          int mode,
          int copy_tail,
          int rotary_dim) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  if (mode == 0) {
    const int head_dim   = s_i32_min(get_dim_size(input, 0), get_dim_size(output, 0));
    const int num_heads  = s_i32_min(get_dim_size(input, 1), get_dim_size(output, 1));
    const int num_tokens = s_i32_min(s_i32_min(get_dim_size(input, 2), get_dim_size(output, 2)),
                                     get_dim_size(positions, 0));
    const int max_pos    = get_dim_size(table, 1);
    if (rotary_dim != 64 || head_dim < 128 || (head_dim & 127) != 0 ||
        num_heads <= 0 || num_tokens <= 0 || get_dim_size(table, 0) < 128 || max_pos <= 0) {
      return;
    }

    const int h_end = s_i32_min(end[0], num_heads);
    const int t_end = s_i32_min(end[1], num_tokens);
    const int64 lane = (int64)read_lane_id_4b_b();

    #pragma clang loop unroll(disable)
    for (int t = begin[1]; t < t_end; ++t) {
      const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
      if (pos < 0 || pos >= max_pos) {
        continue;
      }
      const float64 cos_v = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, table);
      const float64 sin_v = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, table);

      #pragma clang loop unroll(disable)
      for (int h = begin[0]; h < h_end; ++h) {
        const int5 p0 = {0, h, t, 0, 0};
        const bfloat128 raw = v_bf16_ld_tnsr_b(p0, input);
        const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
        // Swap 32-lane halves: DG0(0..15)<->DG2(32..47), DG1(16..31)<->DG3(48..63).
        const float64 x_swap = v_f32_mov_dual_group_all_b(
            xf.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 rot_half = v_f32_sel_less_i32_b(lane, 32, -x_swap, x_swap);
        const float64 y_rot = v_f32_mac_b(rot_half, sin_v, xf.v1 * cos_v, 0);
        const bfloat128 obf = convert_float128_to_bfloat128(
            (float128){y_rot, xf.v2}, SW_LINEAR | SW_RHNE);
        v_bf16_st_tnsr(p0, output, obf);

        if (copy_tail != 0) {
          #pragma clang loop unroll(disable)
          for (int col = 128; col < head_dim; col += 128) {
            const int5 pc = {col, h, t, 0, 0};
            v_bf16_st_tnsr(pc, output, v_bf16_ld_tnsr_b(pc, input));
          }
        }
      }
    }
    return;
  }

  if (mode == 1 || mode == 2) {
    // paged_kv_scatter_bf16 (mode 1) & paged_kv_scatter_packed_bf16 (mode 2):
    // [D, H_kv, T] -> [D, block_tokens, H_kv, num_blocks]
    // Supports single-seq 1D table [max_lb] and batched multi-seq 2D table [max_lb, num_seqs] (P1-2).
    const int head_dim     = s_i32_min(get_dim_size(input, 0), get_dim_size(output, 0));
    const int num_kv_heads = s_i32_min(get_dim_size(input, 1), get_dim_size(output, 2));
    const int num_tokens   = s_i32_min(get_dim_size(input, 2), get_dim_size(positions, 0));
    const int block_tokens = get_dim_size(output, 1);
    const int num_blocks   = get_dim_size(output, 3);
    const int max_lb       = get_dim_size(table, 0);
    const int num_seqs     = s_i32_max(1, get_dim_size(table, 1));
    const int pos_dim1     = s_i32_max(1, get_dim_size(positions, 1));
    if (head_dim <= 0 || (head_dim & 127) != 0 || num_kv_heads <= 0 || num_tokens <= 0 ||
        block_tokens <= 0 || num_blocks <= 0 || max_lb <= 0) {
      return;
    }

    // P2-13: Replace scalar `/` and `%` with shift & mask when `block_tokens` is a power of 2.
    const int blk_is_pow2 = (block_tokens & (block_tokens - 1)) == 0;
    const int blk_shift   = blk_is_pow2
                                ? (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB)
                                : 0;
    const int blk_mask    = block_tokens - 1;

    const int use_2d_seq_row = (mode == 1 && num_seqs > 1 && pos_dim1 >= 2);
    const int use_uniform_seq = (mode == 1 && num_seqs > 1 && !use_2d_seq_row && copy_tail > 0);
    const int tps_is_pow2 = use_uniform_seq && ((copy_tail & (copy_tail - 1)) == 0);
    const int tps_shift   = tps_is_pow2
                                ? (int)s_u32_find_first((unsigned int)copy_tail, SW_FIND_ONE | SW_LSB)
                                : 0;

    const int h_end = s_i32_min(end[0], num_kv_heads);
    const int t_end = s_i32_min(end[1], num_tokens);

    #pragma clang loop unroll(disable)
    for (int t = begin[1]; t < t_end; ++t) {
      const int raw_pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, positions));
      if (raw_pos < 0) continue;

      int pos = raw_pos;
      int seq_id = 0;
      if (mode == 2) {
        pos    = raw_pos & 0x000FFFFF;         // 20-bit logical position [0 .. 1,048,575]
        seq_id = (raw_pos >> 20) & 0x000007FF; // 11-bit sequence index   [0 .. 2,047]
      } else if (use_2d_seq_row) {
        seq_id = s_i32_ld_g(gen_addr((int5){t, 1, 0, 0, 0}, positions));
      } else if (use_uniform_seq) {
        seq_id = tps_is_pow2 ? (t >> tps_shift) : (t / copy_tail);
      }
      if (seq_id < 0 || seq_id >= num_seqs) continue;

      const int lb = blk_is_pow2 ? (pos >> blk_shift) : (pos / block_tokens);
      if (lb < 0 || lb >= max_lb) continue;
      const int sl = blk_is_pow2 ? (pos & blk_mask) : (pos - lb * block_tokens);
      const int pb = s_i32_ld_g(gen_addr((int5){lb, seq_id, 0, 0, 0}, table));
      if (pb < 0 || pb >= num_blocks) continue;

      #pragma clang loop unroll(disable)
      for (int h = begin[0]; h < h_end; ++h) {
        #pragma clang loop unroll(disable)
        for (int col = 0; col < head_dim; col += 128) {
          const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, h, t, 0, 0}, input);
          v_bf16_st_tnsr((int5){col, sl, h, pb, 0}, output, v);
        }
      }
    }
    return;
  }
}
