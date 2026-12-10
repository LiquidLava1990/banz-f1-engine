// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Short Causal Depthwise 1D Conv (k=4, optional SiLU)
// with rolling state update `[D, 3, B]`, per-draft-position (1+K) CoW state slots for
// speculative verification rollback, and optional varlen (`query_start_loc`) support for
// KDA / GDN / Mamba linear-attention layers (GLM-5.3-Flash, Qwen4-35B-A3B).
//
// Zero SFU LUT usage (pure-VPU `tpc_sigmoid_f32_safe` from `tpc_math_safe.h`) so full
// 64 KiB VLM stays unlocked across all 24 TPCs.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c causal_conv1d_bf16.c -o causal_conv1d_bf16.o
//
// Tensor 0 (in_x):           BF16  [D, T, B] (or [D, total_toks, 1] when use_varlen == 2)
// Tensor 1 (weight):         BF16  [D, 4]    4 causal taps (tap 0=t-3, 1=t-2, 2=t-1, 3=t)
// Tensor 2 (bias):           BF16  [D]       optional per-channel bias (unread if has_bias == 0)
// Tensor 3 (conv_state):     BF16  [D, 3, B] canonical rolling state [t-3, t-2, t-1]
// Tensor 4 (out_y):          BF16  [D, T, B] (or [D, total_toks, 1]; may alias in_x)
// Tensor 5 (conv_state_pos): BF16  [D, 3, S] per-position CoW state pool (unread if cow_mode == 0)
// Tensor 6 (cow_slot_table): INT32 [K_max, B] output slot per draft position (unread if cow_mode == 0)
// Tensor 7 (query_start_loc):INT32 [B + 1]   CSR token offsets (unread if use_varlen == 0)
// SRF 0 (has_bias):          int   non-zero adds bias[d]
// SRF 1 (apply_silu):        int   non-zero applies SiLU(y) = y * sigmoid(y)
// SRF 2 (has_init_state):    int   non-zero loads initial [t-3, t-2, t-1] from conv_state (else 0)
// SRF 3 (cow_mode):          int   0 = write canonical conv_state only;
//                                  1 = write per-position CoW slots ONLY (canonical untouched);
//                                  2 = write per-position CoW slots AND canonical conv_state
// SRF 4 (use_varlen):        int   0 = fixed seq_len = dim1(in_x) on [D, T, B];
//                                  1 = padded [D, T, B] with per-seq len = qsl[b+1]-qsl[b];
//                                  2 = packed [D, total_toks, 1] with range [qsl[b], qsl[b+1])
// SRF 5 (batch_size):        int   <= 0 defaults to dim2(conv_state) (or dim2(in_x) when use_varlen < 2)

#include "../common/tpc_math_safe.h"

// Lane-local even/odd paired BF16 <-> FP32 conversion (zero extra SW_LINEAR shuffles).
static inline float128 load_bf16_as_f32(tensor t, int5 coord, int valid) {
  const bfloat128 raw =
      (valid == 128)
          ? v_bf16_ld_tnsr_b(coord, t)
          : v_bf16_ld_tnsr_partial_b(coord, t, (char)(valid - 1), 0);
  return v_convert_bf16_to_f32_all_b(raw);
}

static inline void store_f32_as_bf16(tensor t, int5 coord, float128 val, int valid) {
  const bfloat128 out = convert_float128_to_bfloat128(val, SW_RHNE);
  if (valid == 128) {
    v_bf16_st_tnsr(coord, t, out);
  } else {
    v_bf16_st_tnsr_partial(coord, t, out, (char)(valid - 1), 0);
  }
}

void main(tensor in_x,
          tensor weight,
          tensor bias,
          tensor conv_state,
          tensor out_y,
          tensor conv_state_pos,
          tensor cow_slot_table,
          tensor query_start_loc,
          int has_bias,
          int apply_silu,
          int has_init_state,
          int cow_mode,
          int use_varlen,
          int batch_size) {
  const int channels   = get_dim_size(in_x, 0);
  const int seq_dim    = get_dim_size(in_x, 1);
  const int state_b    = get_dim_size(conv_state, 2);
  const int in_b       = get_dim_size(in_x, 2);
  const int default_b  = (use_varlen == 2) ? state_b : s_i32_min(in_b, state_b);
  const int batch      = (batch_size > 0) ? s_i32_min(batch_size, default_b) : default_b;
  if (channels <= 0 || seq_dim <= 0 || batch <= 0) {
    return;
  }

  const int num_cow_slots = (cow_mode != 0) ? get_dim_size(conv_state_pos, 2) : 0;
  const int cow_max_steps = (cow_mode != 0) ? get_dim_size(cow_slot_table, 0) : 0;
  const int cow_max_b     = (cow_mode != 0) ? get_dim_size(cow_slot_table, 1) : 0;
  const int qsl_len       = (use_varlen != 0) ? get_dim_size(query_start_loc, 0) : 0;

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  const int b_begin = begin[1];
  const int b_end   = s_i32_min(end[1], batch);

  for (int b = b_begin; b < b_end; ++b) {
    int tok_start = 0;
    int tok_end   = seq_dim;
    int x_b       = b;
    if (use_varlen != 0) {
      if (b + 1 >= qsl_len) {
        continue;
      }
      const int q0 = s_i32_ld_g(gen_addr((int5){b,     0, 0, 0, 0}, query_start_loc));
      const int q1 = s_i32_ld_g(gen_addr((int5){b + 1, 0, 0, 0, 0}, query_start_loc));
      if (use_varlen == 2) {
        tok_start = s_i32_max(q0, 0);
        tok_end   = s_i32_min(q1, seq_dim);
        x_b       = 0;
      } else {
        const int len = s_i32_max(q1 - q0, 0);
        tok_start = 0;
        tok_end   = s_i32_min(len, seq_dim);
      }
    }

    for (int c_tile = begin[0]; c_tile < end[0]; ++c_tile) {
      const int c0 = c_tile * 128;
      const int valid = s_i32_min(128, channels - c0);
      if (valid <= 0) {
        continue;
      }

      // Load k=4 causal filter taps and optional bias ONCE per (channel_tile, batch).
      const float128 w0 = load_bf16_as_f32(weight, (int5){c0, 0, 0, 0, 0}, valid);
      const float128 w1 = load_bf16_as_f32(weight, (int5){c0, 1, 0, 0, 0}, valid);
      const float128 w2 = load_bf16_as_f32(weight, (int5){c0, 2, 0, 0, 0}, valid);
      const float128 w3 = load_bf16_as_f32(weight, (int5){c0, 3, 0, 0, 0}, valid);

      float128 b_vec = {(float64)0.0f, (float64)0.0f};
      if (has_bias != 0) {
        b_vec = load_bf16_as_f32(bias, (int5){c0, 0, 0, 0, 0}, valid);
      }

      // Load rolling state [t-3, t-2, t-1] into VRF (or zero-init for fresh prefill).
      float128 s0 = {(float64)0.0f, (float64)0.0f};
      float128 s1 = {(float64)0.0f, (float64)0.0f};
      float128 s2 = {(float64)0.0f, (float64)0.0f};
      if (has_init_state != 0) {
        s0 = load_bf16_as_f32(conv_state, (int5){c0, 0, b, 0, 0}, valid);
        s1 = load_bf16_as_f32(conv_state, (int5){c0, 1, b, 0, 0}, valid);
        s2 = load_bf16_as_f32(conv_state, (int5){c0, 2, b, 0, 0}, valid);
      }

      // Stream active tokens [tok_start, tok_end) keeping rolling state in VRF registers.
      #pragma clang loop unroll(disable)
      for (int t = tok_start; t < tok_end; ++t) {
        const float128 xt = load_bf16_as_f32(in_x, (int5){c0, t, x_b, 0, 0}, valid);

        float64 y0 = v_f32_mac_b(s0.v1, w0.v1, b_vec.v1, 0);
        float64 y1 = v_f32_mac_b(s0.v2, w0.v2, b_vec.v2, 0);
        y0 = v_f32_mac_b(s1.v1, w1.v1, y0, 0);
        y1 = v_f32_mac_b(s1.v2, w1.v2, y1, 0);
        y0 = v_f32_mac_b(s2.v1, w2.v1, y0, 0);
        y1 = v_f32_mac_b(s2.v2, w2.v2, y1, 0);
        y0 = v_f32_mac_b(xt.v1, w3.v1, y0, 0);
        y1 = v_f32_mac_b(xt.v2, w3.v2, y1, 0);

        if (apply_silu != 0) {
          y0 = y0 * tpc_sigmoid_f32_safe(y0);
          y1 = y1 * tpc_sigmoid_f32_safe(y1);
        }

        const float128 y_out = {y0, y1};
        store_f32_as_bf16(out_y, (int5){c0, t, x_b, 0, 0}, y_out, valid);

        // Shift rolling state in VRF: [s0, s1, s2] <- [s1, s2, xt]
        s0 = s1;
        s1 = s2;
        s2 = xt;

        // Per-draft-position CoW state save for speculative (1+K) verification rollback.
        if (cow_mode != 0) {
          const int t_rel = t - tok_start;
          if (t_rel < cow_max_steps && b < cow_max_b) {
            const int pos_slot =
                s_i32_ld_g(gen_addr((int5){t_rel, b, 0, 0, 0}, cow_slot_table));
            if (pos_slot >= 0 && pos_slot < num_cow_slots) {
              store_f32_as_bf16(conv_state_pos, (int5){c0, 0, pos_slot, 0, 0}, s0, valid);
              store_f32_as_bf16(conv_state_pos, (int5){c0, 1, pos_slot, 0, 0}, s1, valid);
              store_f32_as_bf16(conv_state_pos, (int5){c0, 2, pos_slot, 0, 0}, s2, valid);
            }
          }
        }
      }

      // Write back updated canonical state unless cow_mode == 1 (preserve canonical for rollback).
      if (cow_mode == 0 || cow_mode == 2) {
        store_f32_as_bf16(conv_state, (int5){c0, 0, b, 0, 0}, s0, valid);
        store_f32_as_bf16(conv_state, (int5){c0, 1, b, 0, 0}, s1, valid);
        store_f32_as_bf16(conv_state, (int5){c0, 2, b, 0, 0}, s2, valid);
      }
    }
  }
}
