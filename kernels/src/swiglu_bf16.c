// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Pure-VPU BF16 Fused SiLU / SwiGLU / SwiGLUOAI / GeGLU Activation Kernel.
//
// Unified gated-FFN activation covering all Banz F1 model families:
//   - GLM-5.3-Flash:  act_mode=0 (SwiGLU), alpha=1.0, limit=10.0, up_bias=0.0
//   - MiniMax-M3:     act_mode=0 (SwiGLUOAI), alpha=1.702, limit=7.0, up_bias=1.0 (or 0.0)
//   - DeepSeek/Qwen:  act_mode=0 (SwiGLU), alpha=1.0, limit=0.0 (no clamp), up_bias=0.0
//   - Gemma/DiffGemma: act_mode=1 (GeGLU tanh-approx), limit=0.0, up_bias=0.0
//
// Zero SFU LUT usage (pure-VPU Cody-Waite exp/sigmoid/tanh via `tpc_math_safe.h`) so the
// full 64 KiB VLM stays unlocked on Gaudi 2. Supports 2D `[2*I, R]` or 3D `[2*I, R, B]`
// packed gate_up layouts with arbitrary width I (256-BF16 unrolled fast path + 128 + tail).
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c swiglu_bf16.c
//
// Tensor 0 (gate_up): BF16 [2*I, R, (B)]  packed [gate(0..I-1), up(I..2*I-1)]
// Tensor 1 (output):  BF16 [I,   R, (B)]  activated gated output
// SRF 0 (alpha):      float               sigmoid steepness (1.0f for SwiGLU, 1.702f for SwiGLUOAI)
// SRF 1 (limit):      float               clamp limit (> 0 enables min(g, limit) & clamp(u, -limit, limit))
// SRF 2 (up_bias):    float               additive bias on up branch (0.0f standard, 1.0f for OAI variant)
// SRF 3 (act_mode):   int                 0 = SwiGLU/SwiGLUOAI, 1 = GeGLU (gelu_pytorch_tanh)

#include "../common/tpc_math_safe.h"

static inline float64 banz_gated_act_vec(float64 g,
                                         float64 u,
                                         float alpha,
                                         int do_clamp,
                                         float limit,
                                         float neg_limit,
                                         float up_bias,
                                         int act_mode) {
  if (do_clamp) {
    g = v_f32_min_b(g, limit);
    u = v_f32_min_b(v_f32_max_b(u, neg_limit), limit);
  }
  float64 act;
  if (act_mode == 1) {
    act = tpc_gelu_tanh_f32_safe(g);
  } else {
    act = g * tpc_sigmoid_f32_safe(g * alpha);
  }
  return act * (u + up_bias);
}

static inline float128 banz_gated_act_pair(float128 g,
                                           float128 u,
                                           float alpha,
                                           int do_clamp,
                                           float limit,
                                           float neg_limit,
                                           float up_bias,
                                           int act_mode) {
  float64 o0 = 0.0f, o1 = 0.0f;
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 2; ++h) {
    const float64 gh = (h == 0) ? g.v1 : g.v2;
    const float64 uh = (h == 0) ? u.v1 : u.v2;
    const float64 yh = banz_gated_act_vec(gh, uh, alpha, do_clamp, limit, neg_limit, up_bias, act_mode);
    if (h == 0) {
      o0 = yh;
    } else {
      o1 = yh;
    }
  }
  return (float128){o0, o1};
}

void main(tensor gate_up,
          tensor output,
          float alpha,
          float limit,
          float up_bias,
          int act_mode) {
  const int width = get_dim_size(output, 0);
  const int rows = get_dim_size(output, 1);
  const int gate_up_width = get_dim_size(gate_up, 0);
  if (width <= 0 || rows <= 0 || gate_up_width < width * 2) {
    return;
  }
  const int do_clamp = (limit > 0.0f) ? 1 : 0;
  const float neg_limit = -limit;
  const float safe_alpha = (alpha > 0.0f) ? alpha : 1.0f;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int batches = get_dim_size(output, 2);
  const int b_end = (batches > 1)
                        ? s_i32_min(end[2], batches)
                        : ((end[2] > begin[2]) ? s_i32_min(end[2], 1)
                                               : ((begin[2] == 0) ? 1 : begin[2]));

  for (int b = begin[2]; b < b_end; ++b) {
    for (int row = begin[1]; row < end[1]; ++row) {
      if (row >= rows) {
        continue;
      }

      int tile = begin[0];
      // 2x unrolled 256-BF16 fast path (keeps back-to-back loads while staying < 64 KiB .text)
      #pragma clang loop unroll(disable)
      for (; tile + 1 < end[0]; tile += 2) {
        const int c0 = tile * 128;
        const int c1 = c0 + 128;
        if (c1 + 128 > width) {
          break;
        }
        const int5 gp0 = {c0, row, b, 0, 0};
        const int5 up0 = {c0 + width, row, b, 0, 0};
        const int5 gp1 = {c1, row, b, 0, 0};
        const int5 up1 = {c1 + width, row, b, 0, 0};

        const float128 g0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gp0, gate_up));
        const float128 u0 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(up0, gate_up));
        const float128 g1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(gp1, gate_up));
        const float128 u1 = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(up1, gate_up));

        const float128 y0 = banz_gated_act_pair(g0, u0, safe_alpha, do_clamp, limit, neg_limit, up_bias, act_mode);
        const float128 y1 = banz_gated_act_pair(g1, u1, safe_alpha, do_clamp, limit, neg_limit, up_bias, act_mode);

        v_bf16_st_tnsr(gp0, output, convert_float128_to_bfloat128(y0, SW_RHNE));
        v_bf16_st_tnsr(gp1, output, convert_float128_to_bfloat128(y1, SW_RHNE));
      }

      // Remaining 128-BF16 tiles and partial tail (shared activation body)
      #pragma clang loop unroll(disable)
      for (; tile < end[0]; ++tile) {
        const int col = tile * 128;
        if (col >= width) {
          break;
        }
        const int valid = s_i32_min(128, width - col);
        const int5 gp = {col, row, b, 0, 0};
        const int5 up = {col + width, row, b, 0, 0};
        const char cnt = (char)(valid - 1);
        const bfloat128 gr = (valid == 128) ? v_bf16_ld_tnsr_b(gp, gate_up)
                                            : v_bf16_ld_tnsr_partial_b(gp, gate_up, cnt, 0);
        const bfloat128 ur = (valid == 128) ? v_bf16_ld_tnsr_b(up, gate_up)
                                            : v_bf16_ld_tnsr_partial_b(up, gate_up, cnt, 0);
        const float128 y = banz_gated_act_pair(
            v_convert_bf16_to_f32_all_b(gr), v_convert_bf16_to_f32_all_b(ur),
            safe_alpha, do_clamp, limit, neg_limit, up_bias, act_mode);
        const bfloat128 obf = convert_float128_to_bfloat128(y, SW_RHNE);
        if (valid == 128) {
          v_bf16_st_tnsr(gp, output, obf);
        } else {
          v_bf16_st_tnsr_partial(gp, output, obf, cnt, 0);
        }
      }
    }
  }
}
