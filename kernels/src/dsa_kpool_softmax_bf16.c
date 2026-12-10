// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Learned Softmax DSA `kpool=4` Key Compression
// & Pool-to-Token Index Expansion + Tail Append (`dsa_kpool_softmax_bf16`).
//
// Matches `GLM53_EXACT_MATH_CONTRACT.md` Sections 0.7, 5.3, and 9.1 EXACTLY:
//   - exec_mode == 0 (Learned Per-Dim Softmax `kpool=4` Compression):
//       For each pool `p` (covering tokens `t0 = 4*(start_pool + p) .. t0 + 3`) and channel `d`:
//         z[s, d]     = f32(gate[d, t0 + s, h]) + f32(ape[d, s])      (s = 0..3)
//         alpha[s, d] = softmax_s(z[0..3, d])                          (pure-VPU max-shifted exp)
//         k_pool[d, out_p, h] = bf16_rhne(sum_{s=0..3} alpha[s, d] * f32(k_in[d, t0 + s, h]))
//       Supports `start_pool` (`offset_or_k`) for incremental decode single-pool commit, plus
//       optional trailing partial pool (`opt_flag != 0`) and arbitrary channel widths `D >= 1`.
//       Default (`opt_flag == 0`): processes only complete 4-token pools (`floor(L / 4)`), while
//       incomplete tail tokens `[4*(L//4) .. L-1]` are always appended in `exec_mode == 1`.
//
//   - exec_mode == 1 (Pool-to-Token Expand + Tail Append + Optional Dense Short-Seq Bypass):
//       For each query row `t` (`L_t = seq_lens[t]`):
//         * If `dense_thresh > 0` and `L_t <= dense_thresh`: directly emits `[0, 1, ..., L_t-1]`.
//         * Otherwise: reads up to `K_pools` selected pool indices `p = pool_idx[i, t]`; for each
//           valid complete pool `0 <= p < (L_t >> 2)`, expands to `[4p, 4p+1, 4p+2, 4p+3]`.
//           When `opt_flag != 0` (`index_kpool_always_select_tail = true`), appends incomplete tail
//           tokens `[4*(L_t >> 2) .. L_t - 1]` (`0..3` tokens).
//         * Records total emitted valid token count into `out_tok_cnt` (supports 2D `[stride, T]`
//           with 256B-aligned stride or 1D `[T]`) and pads remaining slots up to `W_out` (e.g. 2176)
//           with `-1`.
//       Uses 64-lane vector `v_i32_st_tnsr` / `v_i32_st_tnsr_partial` exclusively (ZERO scalar
//       dirty D-cache stores!).
//
// Safety & ISA guarantees:
//   * Strictly LUT-free (`tpc_math_safe.h`, ZERO `lookup_1c/2c` / `calc_fp_special` ->
//     `.tpc_metadata[4] == 0x00`, full 64 KiB VLM unlocked).
//   * Lane-local `v_convert_bf16_to_f32_all_b` <-> `convert_float128_to_bfloat128(..., SW_RHNE)`
//     (zero `SW_LINEAR` shuffles!).
//   * Zero `SW_L0CS` on stores, zero `.rodata`, explicit `0` element-offset on all `*_partial` ops,
//     strict `get_dim_size` bounds checks before ALL scalar `s_*_ld_g` reads, zero regalloc spills.
//
// Tensor ABI (5 slots):
//   t_in0:  mode 0 -> `k_in`     BF16  [D, L, H]     | mode 1 -> `pool_idx`    INT32 [K_pools, T]
//   t_in1:  mode 0 -> `gate`     BF16  [D, L, H]     | mode 1 -> `seq_lens`    INT32 [T]
//   t_ape:  mode 0 -> `ape`      BF16  [D, 4]        | mode 1 -> dummy unused
//   t_out0: mode 0 -> `k_pool`   BF16  [D, P_cap, H] | mode 1 -> `out_tok_idx` INT32 [W_out, T]
//   t_out1: mode 0 -> dummy unused                   | mode 1 -> `out_tok_cnt` INT32 [T] or [stride, T]
// SRFs:
//   exec_mode:    0 = learned softmax kpool=4, 1 = pool-to-token expand + tail append
//   opt_flag:     mode 0 -> include_partial_pool (0/1) | mode 1 -> append_tail (0/1, default 1)
//   offset_or_k:  mode 0 -> start_pool (>= 0)          | mode 1 -> max_pools (<= 0 uses dim0)
//   dense_thresh: mode 0 -> unused (0)                 | mode 1 -> if > 0 and L_t <= dense_thresh, dense emit
// Grid:
//   mode 0: [ceil(D / 128), num_pools_to_run, H]
//   mode 1: [T]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c dsa_kpool_softmax_bf16.c -o dsa_kpool_softmax_bf16.o

#include "../common/tpc_math_safe.h"

static inline bfloat128 kp_ld_bf16_raw(tensor t, int5 coord, int valid) {
  return (valid == 128)
             ? v_bf16_ld_tnsr_b(coord, t)
             : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0);
}

static inline void kp_st_f32_bf16(tensor t, int5 coord, float128 v, int valid) {
  const bfloat128 obf = convert_float128_to_bfloat128(v, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(coord, t, obf);
  } else {
    v_bf16_st_tnsr_partial(coord, t, obf, (char)(valid - 1), 0);
  }
}

static inline void kp_run_softmax_pool(tensor k_in,
                                       tensor gate,
                                       tensor ape,
                                       tensor k_pool,
                                       int include_partial,
                                       int start_pool) {
  if (start_pool < 0 || get_dim_size(ape, 1) < 4) {
    return;
  }
  const int dim_d = s_i32_min(
      s_i32_min(get_dim_size(k_in, 0), get_dim_size(gate, 0)),
      s_i32_min(get_dim_size(ape, 0), get_dim_size(k_pool, 0)));
  const int seq_l = s_i32_min(get_dim_size(k_in, 1), get_dim_size(gate, 1));
  const int out_cap = get_dim_size(k_pool, 1);
  const int heads = s_i32_min(
      s_i32_min(get_dim_size(k_in, 2), get_dim_size(gate, 2)),
      get_dim_size(k_pool, 2));
  if (dim_d <= 0 || seq_l <= 0 || out_cap <= 0 || heads <= 0) {
    return;
  }

  const int total_pools = (include_partial != 0) ? ((seq_l + 3) >> 2) : (seq_l >> 2);
  const int max_pool = s_i32_min(total_pools, out_cap);
  if (start_pool >= max_pool) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int n_dtiles = (dim_d + 127) >> 7;
  const int d_end = s_i32_min(end[0], n_dtiles);
  const int rel_max = max_pool - start_pool;
  const int p_end = s_i32_min(end[1], rel_max);
  const int h_end = s_i32_min(end[2], heads);

  // Two-pass low-VRF online softmax over s in 0..valid_t-1: keeps <= ~12 live VRFs
  // (0 vector spills!) and tiny .text (single inlined `tpc_exp_f32_safe` per half).
  #pragma clang loop unroll(disable)
  for (int dt = begin[0]; dt < d_end; ++dt) {
    const int d0 = dt << 7;
    const int valid_d = s_i32_min(128, dim_d - d0);
    if (valid_d <= 0) {
      continue;
    }

    #pragma clang loop unroll(disable)
    for (int h = begin[2]; h < h_end; ++h) {
      #pragma clang loop unroll(disable)
      for (int rp = begin[1]; rp < p_end; ++rp) {
        const int p = start_pool + rp;
        const int t0 = p << 2;
        const int valid_t = s_i32_min(4, seq_l - t0);
        if (valid_t <= 0) {
          continue;
        }
        if (valid_t < 4 && include_partial == 0) {
          continue;
        }

        // Pass 1: per-channel max logit over s = 0..valid_t-1 (online, 0 VRF spills).
        float64 mx0 = -3.0e38f;
        float64 mx1 = -3.0e38f;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < valid_t; ++s) {
          const float128 gs = v_convert_bf16_to_f32_all_b(
              kp_ld_bf16_raw(gate, (int5){d0, t0 + s, h, 0, 0}, valid_d));
          const float128 as = v_convert_bf16_to_f32_all_b(
              kp_ld_bf16_raw(ape, (int5){d0, s, 0, 0, 0}, valid_d));
          mx0 = v_f32_max_b(mx0, gs.v1 + as.v1);
          mx1 = v_f32_max_b(mx1, gs.v2 + as.v2);
        }

        // Pass 2: sum exp(z_s - mx) and weighted sum exp(z_s - mx) * k_s (gate+ape hot in L1/L2).
        float64 den0 = 0.0f;
        float64 den1 = 0.0f;
        float64 acc0 = 0.0f;
        float64 acc1 = 0.0f;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < valid_t; ++s) {
          const float128 gs = v_convert_bf16_to_f32_all_b(
              kp_ld_bf16_raw(gate, (int5){d0, t0 + s, h, 0, 0}, valid_d));
          const float128 as = v_convert_bf16_to_f32_all_b(
              kp_ld_bf16_raw(ape, (int5){d0, s, 0, 0, 0}, valid_d));
          const float64 e0 = tpc_exp_f32_safe((gs.v1 + as.v1) - mx0);
          const float64 e1 = tpc_exp_f32_safe((gs.v2 + as.v2) - mx1);
          const float128 ks = v_convert_bf16_to_f32_all_b(
              kp_ld_bf16_raw(k_in, (int5){d0, t0 + s, h, 0, 0}, valid_d));
          den0 = den0 + e0;
          den1 = den1 + e1;
          acc0 = v_f32_mac_b(e0, ks.v1, acc0, 0);
          acc1 = v_f32_mac_b(e1, ks.v2, acc1, 0);
        }

        const float128 out_v = {
            acc0 * tpc_rcp_nonneg_f32(den0),
            acc1 * tpc_rcp_nonneg_f32(den1),
        };
        kp_st_f32_bf16(k_pool, (int5){d0, p, h, 0, 0}, out_v, valid_d);
      }
    }
  }
}

static inline void kp_flush_i32_vec(tensor out_idx, int base, int row, int w_out, int64 buf) {
  const int rem = s_i32_min(64, w_out - base);
  if (rem <= 0) {
    return;
  }
  if (rem == 64) {
    v_i32_st_tnsr((int5){base, row, 0, 0, 0}, out_idx, buf);
  } else {
    v_i32_st_tnsr_partial((int5){base, row, 0, 0, 0}, out_idx, buf, (char)(rem - 1), 0);
  }
}

static inline void kp_run_expand_tokens(tensor pool_idx,
                                        tensor seq_lens,
                                        tensor out_tok_idx,
                                        tensor out_tok_cnt,
                                        int append_tail,
                                        int max_pools,
                                        int dense_thresh) {
  const int k_dim = get_dim_size(pool_idx, 0);
  const int k_lim = (max_pools > 0) ? s_i32_min(max_pools, k_dim) : k_dim;
  const int w_out = get_dim_size(out_tok_idx, 0);
  const int rows = s_i32_min(
      s_i32_min(get_dim_size(pool_idx, 1), get_dim_size(seq_lens, 0)),
      get_dim_size(out_tok_idx, 1));
  if (w_out <= 0 || rows <= 0) {
    return;
  }

  const int cnt_d0 = get_dim_size(out_tok_cnt, 0);
  const int cnt_d1 = get_dim_size(out_tok_cnt, 1);
  const int cnt_is_2d = (cnt_d1 >= rows && cnt_d0 >= 1) ? 1 : 0;
  const int cnt_is_1d = (cnt_is_2d == 0 && cnt_d0 >= rows) ? 1 : 0;

  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 neg1 = -1;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int t_end  = s_i32_min(end[0], rows);

  #pragma clang loop unroll(disable)
  for (int t = begin[0]; t < t_end; ++t) {
    int seq_l = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, seq_lens));
    if (seq_l < 0) {
      seq_l = 0;
    }

    int emitted = 0;

    if (dense_thresh > 0 && seq_l <= dense_thresh) {
      // Short-sequence causal dense bypass: emit [0, 1, ..., min(seq_l, w_out) - 1] + pad (-1).
      const int dense_n = s_i32_min(seq_l, w_out);
      emitted = dense_n;
      #pragma clang loop unroll(disable)
      for (int base = 0; base < w_out; base += 64) {
        const int64 ids = lane + base;
        const int64 v = v_i32_sel_less_i32_b(ids, dense_n, ids, neg1);
        kp_flush_i32_vec(out_tok_idx, base, t, w_out, v);
      }
    } else {
      const int n_full_pools = seq_l >> 2;
      int buf_base = 0;
      int buf_len  = 0;
      int64 buf    = neg1;

      // Expand valid selected complete pools `p` -> `[4p, 4p+1, 4p+2, 4p+3]`.
      #pragma clang loop unroll(disable)
      for (int i = 0; i < k_lim; ++i) {
        if (emitted >= w_out) {
          break;
        }
        const int p = s_i32_ld_g(gen_addr((int5){i, t, 0, 0, 0}, pool_idx));
        if (p < 0 || p >= n_full_pools) {
          continue;
        }
        const int tok_base = p << 2;
        const int take = s_i32_min(4, w_out - emitted);
        if (buf_len + take <= 64) {
          const int64 rel = lane - buf_len;
          const int64 in_hi = v_i32_sel_less_i32_b(rel, take, tok_base + rel, buf);
          buf = v_i32_sel_geq_i32_b(rel, 0, in_hi, buf);
          buf_len += take;
          emitted += take;
          if (buf_len == 64) {
            kp_flush_i32_vec(out_tok_idx, buf_base, t, w_out, buf);
            buf_base += 64;
            buf_len = 0;
            buf = neg1;
          }
        } else {
          #pragma clang loop unroll(disable)
          for (int s = 0; s < take; ++s) {
            buf = v_i32_sel_eq_i32_b(lane, buf_len, tok_base + s, buf);
            ++buf_len;
            ++emitted;
            if (buf_len == 64) {
              kp_flush_i32_vec(out_tok_idx, buf_base, t, w_out, buf);
              buf_base += 64;
              buf_len = 0;
              buf = neg1;
            }
          }
        }
      }

      // Append incomplete tail tokens `[4*(L//4) .. L-1]` (`index_kpool_always_select_tail`).
      if (append_tail != 0) {
        const int tail_start = n_full_pools << 2;
        #pragma clang loop unroll(disable)
        for (int tok = tail_start; tok < seq_l && emitted < w_out; ++tok) {
          buf = v_i32_sel_eq_i32_b(lane, buf_len, tok, buf);
          ++buf_len;
          ++emitted;
          if (buf_len == 64) {
            kp_flush_i32_vec(out_tok_idx, buf_base, t, w_out, buf);
            buf_base += 64;
            buf_len = 0;
            buf = neg1;
          }
        }
      }

      // Flush trailing partial vector and pad remainder up to `w_out` with `-1`.
      if (buf_len > 0) {
        kp_flush_i32_vec(out_tok_idx, buf_base, t, w_out, buf);
        buf_base += 64;
      }
      #pragma clang loop unroll(disable)
      for (; buf_base < w_out; buf_base += 64) {
        kp_flush_i32_vec(out_tok_idx, buf_base, t, w_out, neg1);
      }
    }

    // Store per-row valid token count via vector store (zero scalar D-cache writes).
    if (cnt_is_2d != 0) {
      const int64 cv = (int64)emitted;
      if (cnt_d0 >= 64) {
        v_i32_st_tnsr((int5){0, t, 0, 0, 0}, out_tok_cnt, cv);
      } else {
        v_i32_st_tnsr_partial((int5){0, t, 0, 0, 0}, out_tok_cnt, cv, 0, 0);
      }
    } else if (cnt_is_1d != 0) {
      v_i32_st_tnsr_partial((int5){t, 0, 0, 0, 0}, out_tok_cnt, (int64)emitted, 0, 0);
    }
  }
}

void main(tensor t_in0,
          tensor t_in1,
          tensor t_ape,
          tensor t_out0,
          tensor t_out1,
          int exec_mode,
          int opt_flag,
          int offset_or_k,
          int dense_thresh) {
  if (exec_mode == 0) {
    kp_run_softmax_pool(t_in0, t_in1, t_ape, t_out0, opt_flag, offset_or_k);
  } else if (exec_mode == 1) {
    kp_run_expand_tokens(t_in0, t_in1, t_out0, t_out1, opt_flag, offset_or_k, dense_thresh);
  }
}
