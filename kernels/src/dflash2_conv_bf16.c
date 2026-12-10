// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU DFlash2 / DSpine2 Dynamic Grouped Conv,
// Full NeoX Split-Half RoPE-128 (plus general rotary_dim), and Multi-Sequence
// 2D Paged BF16 Ring KV Scatter Helper (`dflash2_conv_bf16`).
//
// Strictly LUT-free Direct-SCAL hardware guarantees:
//   * Zero SFU LUTs (`.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked)
//   * Zero `SW_L0CS` on stores, zero `SW_LANE_k`, zero `.rodata`, zero VLM/SLM spills
//   * Explicit `0` element-offset on every `*_partial` op
//   * Strict `get_dim_size` bounds guards on every accessed tensor
//
// Tensor ABI (5 slots: 4 read-only inputs + 1 output):
//   mode = 0 (DFlashGroupedConv, k=2, g=16, D % 128 == 0, `stg` kproj layout):
//     y[c, t] = bf16(k0[c, t] * x[c, t] + [t % block_size != 0] * k1[c, t] * x[c, t - 1])
//     where k_tap[c, t] = f32(base[side_idx, tap, c]) + f32(kproj[side_idx, tap, c / 16, t]).
//     t0 (x_in):    BF16  [D, T]
//     t1 (kproj):   BF16  [4 * (D / 16), T]  (row-major [T, side=2, tap=2, group=D/16], `stg`)
//     t2 (base_k):  BF16  [D, 4]             (row-major [side=2, tap=2, D]; also accepts 3D
//                                             [D, 2, 2] with dim1=tap, dim2=side, or pre-sliced
//                                             [D, 2] with dim1=tap)
//     t3 (unused):  dummy descriptor (never accessed in mode 0)
//     out:          BF16  [D, T]             (MUST NOT alias x_in when block_size > 1)
//     param0:       side_idx    (0 = pre-sublayer, 1 = post-sublayer)
//     param1:       block_size  (8 for Qwen4 DFlash2, 16 for GLM DFlash2/DSpine2)
//     grid:         [D / 128, T]
//
//   mode = 1 (NeoX split-half RoPE: fast path rotary_dim=128 pairs (c, c+64);
//             also supports rotary_dim=64 and arbitrary rotary_dim % 128 == 0):
//     Supports Qwen4 DFlash2 (16Q / 2KV, D=128, theta=1e7) and
//     GLM DFlash2/DSpine2 (32Q / 8KV, D=128, theta=10000).
//     t0 (x_in):      BF16  [head_dim, num_heads, T]   (head_dim % 128 == 0)
//     t1 (positions): INT32 [T]
//     t2 (cos_tab):   FP32  [half_rot, max_pos]        ([64, max_pos] for rotary_dim=128)
//     t3 (sin_tab):   FP32  [half_rot, max_pos]        ([64, max_pos] for rotary_dim=128)
//     out:            BF16  [head_dim, num_heads, T]   (may alias x_in for in-place RoPE)
//     param0:         copy_tail   (non-zero copies [rotary_dim:head_dim] when out != x_in)
//     param1:         rotary_dim  (<= 0 defaults to 128; accepts 64 or multiple of 128)
//     grid:           [num_heads, T]
//
//   mode = 2 (Multi-sequence 2D paged BF16 ring KV scatter, C = 1..32+):
//     Scatters kv_in[d, h, t] into kv_cache[d, sl, h, pb] where:
//       lb_raw = pos / block_tokens, sl = pos - lb_raw * block_tokens,
//       lb     = (ring_blocks > 0) ? (lb_raw % ring_blocks) : lb_raw,
//       seq    = (use_single_seq == 0) ? seq_ids[t] : 0,
//       pb     = block_table[lb, seq].
//     t0 (kv_in):       BF16  [head_dim, num_kv_heads, T]  (head_dim % 128 == 0)
//     t1 (positions):   INT32 [T]
//     t2 (block_table): INT32 [max_blocks, num_seqs]
//     t3 (seq_ids):     INT32 [T]                          (unused when param1 != 0)
//     out (kv_cache):   BF16  [head_dim, block_tokens, num_kv_heads, num_blocks]
//     param0:           ring_blocks     (> 0 wraps lb % ring_blocks, e.g. 18 for 2304 ring)
//     param1:           use_single_seq  (0 = read seq_ids[t]; non-zero = force seq 0)
//     grid:             [num_kv_heads, T]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c dflash2_conv_bf16.c -o dflash2_conv_bf16.o

// Expand 8 contiguous BF16 group deltas at `pos` into 128 FP32 linear lanes
// (each group `g in 0..7` replicated across its 16 contiguous channels = 1 Dual Group).
static inline float128 df2_expand_group8_f32(tensor kproj,
                                             int5 pos,
                                             uchar256 mask_lo,
                                             uchar256 mask_hi) {
  const bfloat128 d_bf = v_bf16_ld_tnsr_partial_b(pos, kproj, 7, 0);
  const float64 d_f = convert_bfloat128_to_float128(d_bf, SW_LINEAR).v1;
  // Replicate Group 0 (lanes 0..7 = deltas[0..7]) into every 8-lane group of `d_rep`.
  float64 d_rep = v_f32_mov_dual_group_all_b(d_f, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  d_rep = v_f32_mov_group_b(d_rep, 0xFFFFFFFFu,
                            SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            d_rep);
  const float128 out = {
      v_f32_shuffle_b(d_rep, mask_lo, 0, 0),
      v_f32_shuffle_b(d_rep, mask_hi, 0, 0),
  };
  return out;
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor out,
          int mode,
          int param0,
          int param1) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  if (mode == 0) {
    // DFlashGroupedConv (k=2, g=16, D % 128 == 0, `stg` layout).
    const int side_idx = param0;
    const int block_size = param1;
    const int D = s_i32_min((int)get_dim_size(t0, 0), (int)get_dim_size(out, 0));
    const int T = s_i32_min(s_i32_min((int)get_dim_size(t0, 1), (int)get_dim_size(out, 1)),
                            (int)get_dim_size(t1, 1));
    const int num_groups = D >> 4;
    const int kproj_w = (int)get_dim_size(t1, 0);
    const int base_d0 = (int)get_dim_size(t2, 0);
    const int base_d1 = (int)get_dim_size(t2, 1);
    const int base_d2 = (int)get_dim_size(t2, 2);

    if ((side_idx != 0 && side_idx != 1) || block_size <= 0 ||
        D <= 0 || (D & 127) != 0 || T <= 0 ||
        kproj_w < (num_groups << 2) || base_d0 < D || base_d1 < 2) {
      return;
    }

    // Resolve base_kernel layout: [D, 4], 3D [D, 2, 2], or pre-sliced [D, 2].
    int b0_d1 = 0;
    int b1_d1 = 1;
    int b_d2 = 0;
    if (base_d1 >= 4) {
      b0_d1 = side_idx * 2;
      b1_d1 = b0_d1 + 1;
      b_d2 = 0;
    } else if (base_d2 >= 2) {
      b0_d1 = 0;
      b1_d1 = 1;
      b_d2 = side_idx;
    } else {
      b0_d1 = 0;
      b1_d1 = 1;
      b_d2 = 0;
    }

    const int num_tiles = D >> 7;
    const int tile_start = s_i32_max(begin[0], 0);
    const int tile_end = s_i32_min(end[0], num_tiles);
    const int t_start = s_i32_max(begin[1], 0);
    const int t_end = s_i32_min(end[1], T);
    if (tile_start >= tile_end || t_start >= t_end) {
      return;
    }

    // Dual-group index per FP32 lane: DG0(0..15)->0, DG1->1, DG2->2, DG3->3.
    const uint64 dg = (read_lane_id_4b_b() >> 4) & 3u;
    const uchar256 mask_lo = (uchar256)((128u + dg) * 0x01010101u);
    const uchar256 mask_hi = (uchar256)((128u + (dg + 4u)) * 0x01010101u);

    // `stg` layout inside row `t`: [side=0 tap=0 | side=0 tap=1 | side=1 tap=0 | side=1 tap=1].
    const int tap0_off = (side_idx << 1) * num_groups;
    const int tap1_off = tap0_off + num_groups;
    const int init_blk = t_start / block_size;
    const int init_r = t_start - init_blk * block_size;

    #pragma clang loop unroll(disable)
    for (int tile = tile_start; tile < tile_end; ++tile) {
      const int col = tile << 7;
      const int grp_base = tile << 3;
      const float128 base0 = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){col, b0_d1, b_d2, 0, 0}, t2), SW_LINEAR);
      const float128 base1 = convert_bfloat128_to_float128(
          v_bf16_ld_tnsr_b((int5){col, b1_d1, b_d2, 0, 0}, t2), SW_LINEAR);

      int r_in_blk = init_r;
      float128 x_prev = {(float64)0.0f, (float64)0.0f};
      if (r_in_blk != 0) {
        // r_in_blk == t_start % block_size > 0 guarantees t_start >= 1.
        x_prev = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, t_start - 1, 0, 0, 0}, t0), SW_LINEAR);
      }

      #pragma clang loop unroll(disable)
      for (int t = t_start; t < t_end; ++t) {
        const int5 x_pos = {col, t, 0, 0, 0};
        const float128 x_cur =
            convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(x_pos, t0), SW_LINEAR);
        const float128 d0 =
            df2_expand_group8_f32(t1, (int5){tap0_off + grp_base, t, 0, 0, 0}, mask_lo, mask_hi);
        const float64 k0_lo = base0.v1 + d0.v1;
        const float64 k0_hi = base0.v2 + d0.v2;
        float64 y_lo = k0_lo * x_cur.v1;
        float64 y_hi = k0_hi * x_cur.v2;

        if (r_in_blk != 0) {
          const float128 d1 =
              df2_expand_group8_f32(t1, (int5){tap1_off + grp_base, t, 0, 0, 0}, mask_lo, mask_hi);
          const float64 k1_lo = base1.v1 + d1.v1;
          const float64 k1_hi = base1.v2 + d1.v2;
          y_lo = v_f32_mac_b(k1_lo, x_prev.v1, y_lo, 0);
          y_hi = v_f32_mac_b(k1_hi, x_prev.v2, y_hi, 0);
        }

        const bfloat128 obf =
            convert_float128_to_bfloat128((float128){y_lo, y_hi}, SW_LINEAR | SW_RHNE);
        v_bf16_st_tnsr(x_pos, out, obf);

        x_prev = x_cur;
        r_in_blk += 1;
        if (r_in_blk == block_size) {
          r_in_blk = 0;
        }
      }
    }
    return;
  }

  if (mode == 1) {
    // NeoX split-half RoPE: fast path rotary_dim == 128 (pairs (c, c+64)),
    // plus rotary_dim == 64 and general rotary_dim % 128 == 0.
    const int copy_tail = param0;
    const int rotary_dim = (param1 > 0) ? param1 : 128;
    const int half_rot = rotary_dim >> 1;

    const int head_dim = s_i32_min((int)get_dim_size(t0, 0), (int)get_dim_size(out, 0));
    const int num_heads = s_i32_min((int)get_dim_size(t0, 1), (int)get_dim_size(out, 1));
    const int num_tokens = s_i32_min(s_i32_min((int)get_dim_size(t0, 2), (int)get_dim_size(out, 2)),
                                     (int)get_dim_size(t1, 0));
    const int cos_w = (int)get_dim_size(t2, 0);
    const int sin_w = (int)get_dim_size(t3, 0);
    const int max_pos = s_i32_min((int)get_dim_size(t2, 1), (int)get_dim_size(t3, 1));

    const int valid_rdim = (rotary_dim == 64) || (rotary_dim >= 128 && (rotary_dim & 127) == 0);
    if (!valid_rdim || head_dim < 128 || (head_dim & 127) != 0 || rotary_dim > head_dim ||
        num_heads <= 0 || num_tokens <= 0 || cos_w < half_rot || sin_w < half_rot ||
        max_pos <= 0) {
      return;
    }

    const int h_start = s_i32_max(begin[0], 0);
    const int h_end = s_i32_min(end[0], num_heads);
    const int t_start = s_i32_max(begin[1], 0);
    const int t_end = s_i32_min(end[1], num_tokens);
    if (h_start >= h_end || t_start >= t_end) {
      return;
    }

    if (rotary_dim == 128) {
      #pragma clang loop unroll(disable)
      for (int t = t_start; t < t_end; ++t) {
        const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
        if (pos < 0 || pos >= max_pos) {
          continue;
        }
        const float64 cos_v = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, t2);
        const float64 sin_v = v_f32_ld_tnsr_b((int5){0, pos, 0, 0, 0}, t3);

        #pragma clang loop unroll(disable)
        for (int h = h_start; h < h_end; ++h) {
          const int5 p0 = {0, h, t, 0, 0};
          const float128 xf =
              convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, t0), SW_LINEAR);
          const float64 y1 = v_f32_mac_b(-xf.v2, sin_v, xf.v1 * cos_v, 0);
          const float64 y2 = v_f32_mac_b(xf.v1, sin_v, xf.v2 * cos_v, 0);
          const bfloat128 obf =
              convert_float128_to_bfloat128((float128){y1, y2}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr(p0, out, obf);

          if (copy_tail != 0) {
            #pragma clang loop unroll(disable)
            for (int col = 128; col < head_dim; col += 128) {
              const int5 pc = {col, h, t, 0, 0};
              v_bf16_st_tnsr(pc, out, v_bf16_ld_tnsr_b(pc, t0));
            }
          }
        }
      }
      return;
    }

    if (rotary_dim == 64) {
      const int64 lane = (int64)read_lane_id_4b_b();
      #pragma clang loop unroll(disable)
      for (int t = t_start; t < t_end; ++t) {
        const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
        if (pos < 0 || pos >= max_pos) {
          continue;
        }
        const float64 c_raw = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t2, 31, 0);
        const float64 s_raw = v_f32_ld_tnsr_partial_b((int5){0, pos, 0, 0, 0}, t3, 31, 0);
        // Duplicate 32-lane cos/sin (DG0, DG1) into (DG2, DG3).
        const float64 cos_v =
            v_f32_mov_dual_group_all_b(c_raw, 0xFFFFFFFFu, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);
        const float64 sin_v =
            v_f32_mov_dual_group_all_b(s_raw, 0xFFFFFFFFu, 0, 1, 0, 1, MkWrA(3, 3, 3, 3), 0);

        #pragma clang loop unroll(disable)
        for (int h = h_start; h < h_end; ++h) {
          const int5 p0 = {0, h, t, 0, 0};
          const float128 xf =
              convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p0, t0), SW_LINEAR);
          const float64 x_swap =
              v_f32_mov_dual_group_all_b(xf.v1, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
          const float64 rot_half = v_f32_sel_less_i32_b(lane, 32, -x_swap, x_swap);
          const float64 y_rot = v_f32_mac_b(rot_half, sin_v, xf.v1 * cos_v, 0);
          const bfloat128 obf =
              convert_float128_to_bfloat128((float128){y_rot, xf.v2}, SW_LINEAR | SW_RHNE);
          v_bf16_st_tnsr(p0, out, obf);

          if (copy_tail != 0) {
            #pragma clang loop unroll(disable)
            for (int col = 128; col < head_dim; col += 128) {
              const int5 pc = {col, h, t, 0, 0};
              v_bf16_st_tnsr(pc, out, v_bf16_ld_tnsr_b(pc, t0));
            }
          }
        }
      }
      return;
    }

    // General rotary_dim >= 256 (multiple of 128 -> half_rot is a multiple of 64).
    #pragma clang loop unroll(disable)
    for (int t = t_start; t < t_end; ++t) {
      const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
      if (pos < 0 || pos >= max_pos) {
        continue;
      }
      #pragma clang loop unroll(disable)
      for (int h = h_start; h < h_end; ++h) {
        if ((half_rot & 127) == 0) {
          // Full 256-byte cache-line loads & stores (e.g. rotary_dim = 256, 512).
          #pragma clang loop unroll(disable)
          for (int c = 0; c < half_rot; c += 128) {
            const float64 c0 = v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, t2);
            const float64 c1 = v_f32_ld_tnsr_b((int5){c + 64, pos, 0, 0, 0}, t2);
            const float64 s0 = v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, t3);
            const float64 s1 = v_f32_ld_tnsr_b((int5){c + 64, pos, 0, 0, 0}, t3);
            const int5 p_lo = {c, h, t, 0, 0};
            const int5 p_hi = {half_rot + c, h, t, 0, 0};
            const float128 x_lo =
                convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p_lo, t0), SW_LINEAR);
            const float128 x_hi =
                convert_bfloat128_to_float128(v_bf16_ld_tnsr_b(p_hi, t0), SW_LINEAR);
            const float128 y_lo = {
                v_f32_mac_b(-x_hi.v1, s0, x_lo.v1 * c0, 0),
                v_f32_mac_b(-x_hi.v2, s1, x_lo.v2 * c1, 0),
            };
            const float128 y_hi = {
                v_f32_mac_b(x_lo.v1, s0, x_hi.v1 * c0, 0),
                v_f32_mac_b(x_lo.v2, s1, x_hi.v2 * c1, 0),
            };
            v_bf16_st_tnsr(p_lo, out, convert_float128_to_bfloat128(y_lo, SW_LINEAR | SW_RHNE));
            v_bf16_st_tnsr(p_hi, out, convert_float128_to_bfloat128(y_hi, SW_LINEAR | SW_RHNE));
          }
        } else {
          // Odd multiple of 128 (e.g. rotary_dim = 384 -> half_rot = 192).
          #pragma clang loop unroll(disable)
          for (int c = 0; c < half_rot; c += 64) {
            const float64 cv = v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, t2);
            const float64 sv = v_f32_ld_tnsr_b((int5){c, pos, 0, 0, 0}, t3);
            const int5 p_lo = {c, h, t, 0, 0};
            const int5 p_hi = {half_rot + c, h, t, 0, 0};
            const float64 x1 = convert_bfloat128_to_float128(
                                   v_bf16_ld_tnsr_partial_b(p_lo, t0, 63, 0), SW_LINEAR)
                                   .v1;
            const float64 x2 = convert_bfloat128_to_float128(
                                   v_bf16_ld_tnsr_partial_b(p_hi, t0, 63, 0), SW_LINEAR)
                                   .v1;
            const float64 y1 = v_f32_mac_b(-x2, sv, x1 * cv, 0);
            const float64 y2 = v_f32_mac_b(x1, sv, x2 * cv, 0);
            v_bf16_st_tnsr_partial(
                p_lo, out,
                convert_float128_to_bfloat128((float128){y1, y1}, SW_LINEAR | SW_RHNE), 63, 0);
            v_bf16_st_tnsr_partial(
                p_hi, out,
                convert_float128_to_bfloat128((float128){y2, y2}, SW_LINEAR | SW_RHNE), 63, 0);
          }
        }
        if (copy_tail != 0) {
          #pragma clang loop unroll(disable)
          for (int col = rotary_dim; col < head_dim; col += 128) {
            const int5 pc = {col, h, t, 0, 0};
            v_bf16_st_tnsr(pc, out, v_bf16_ld_tnsr_b(pc, t0));
          }
        }
      }
    }
    return;
  }

  if (mode == 2) {
    // Multi-sequence 2D paged BF16 ring KV scatter:
    //   [head_dim, num_kv_heads, T] -> [head_dim, block_tokens, num_kv_heads, num_blocks]
    const int ring_blocks = param0;
    const int use_single_seq = param1;

    const int head_dim = s_i32_min((int)get_dim_size(t0, 0), (int)get_dim_size(out, 0));
    const int num_kv_heads = s_i32_min((int)get_dim_size(t0, 1), (int)get_dim_size(out, 2));
    int num_tokens = s_i32_min((int)get_dim_size(t0, 2), (int)get_dim_size(t1, 0));
    if (use_single_seq == 0) {
      num_tokens = s_i32_min(num_tokens, (int)get_dim_size(t3, 0));
    }
    const int block_tokens = (int)get_dim_size(out, 1);
    const int num_blocks = (int)get_dim_size(out, 3);
    const int max_blocks = (int)get_dim_size(t2, 0);
    const int num_seqs = (int)get_dim_size(t2, 1);

    if (head_dim <= 0 || (head_dim & 127) != 0 || num_kv_heads <= 0 || num_tokens <= 0 ||
        block_tokens <= 0 || num_blocks <= 0 || max_blocks <= 0 || num_seqs <= 0) {
      return;
    }

    const int h_start = s_i32_max(begin[0], 0);
    const int h_end = s_i32_min(end[0], num_kv_heads);
    const int t_start = s_i32_max(begin[1], 0);
    const int t_end = s_i32_min(end[1], num_tokens);
    if (h_start >= h_end || t_start >= t_end) {
      return;
    }

    #pragma clang loop unroll(disable)
    for (int t = t_start; t < t_end; ++t) {
      const int pos = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t1));
      if (pos < 0) {
        continue;
      }
      const int seq = (use_single_seq == 0)
                          ? s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, t3))
                          : 0;
      if (seq < 0 || seq >= num_seqs) {
        continue;
      }
      const int lb_raw = pos / block_tokens;
      const int sl = pos - lb_raw * block_tokens;
      int lb = lb_raw;
      if (ring_blocks > 0) {
        const int wrap_q = lb_raw / ring_blocks;
        lb = lb_raw - wrap_q * ring_blocks;
      }
      if (lb < 0 || lb >= max_blocks) {
        continue;
      }
      const int pb = s_i32_ld_g(gen_addr((int5){lb, seq, 0, 0, 0}, t2));
      if (pb < 0 || pb >= num_blocks) {
        continue;
      }

      #pragma clang loop unroll(disable)
      for (int h = h_start; h < h_end; ++h) {
        #pragma clang loop unroll(disable)
        for (int col = 0; col < head_dim; col += 128) {
          const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, h, t, 0, 0}, t0);
          v_bf16_st_tnsr((int5){col, sl, h, pb, 0}, out, v);
        }
      }
    }
    return;
  }
}
