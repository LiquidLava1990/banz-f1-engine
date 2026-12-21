// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Grouped MME MoE Helper Kernel (`banz_moe_mme_ops_bf16.c`).
//
// Compact (< 32 KiB .text, 0 .rodata, 0 SFU LUTs, meta4 = 0x00, 0 inner-loop spills)
// TPC-C helper covering Qwen4-35B-A3B (H=2048, I=512, E=256, k=8, limit=0.0) and
// GLM-5.3-Flash TP4 (H=4096, I=512, E=288, k=8, limit=10.0), plus general MoE shapes.
//
// Uniform 6-tensor / 6-SRF ABI (`main(t0,t1,t2,t3,t4,t5, mode,dim0,dim1,dim2,flags,fparam)`):
//   - mode 0 (gather_f8_buckets):
//       Packs FP8_143 tokens [K, T] -> [K, M_tot] using slot_tok[M_tot] (<0 zero-pads).
//       flags bit 0 (1): multiply scale by slot_wsc[m] (t5) into slot_sc_out (t4).
//       flags bit 1 (2): fuse BF16 [K, T] -> FP8_143 dynamic row quant (NaN/Inf safe,
//                        EXACT0 zero rows, arbitrary K % 256 == 0).
//       flags bit 2 (4): skip scale output write.
//       Tensors: t0=x_in, t1=slot_tok(I32), t2=x_sc(F32), t3=x_bkt(U8/FP8),
//                t4=slot_sc_out(F32, may alias t5), t5=slot_wsc(F32).
//       SRFs: dim0=K (K%256==0), dim1=M_tot, dim2=0, flags, fparam=0.
//       Grid: dim0=M_tot.
//       (Tip: for BF16 token gather without quant, pass BF16 [K,T] buffers as UINT8
//        [2*K, T] descriptors with mode=0, flags=4 -> zero-overhead 256B raw copy!)
//   - mode 1 (fp8_blk128_dequant_sram):
//       Batched multi-expert native Gaudi 2 fp8_143 [N, K, E] -> BF16 [N, K, G_exp]
//       direct-to-48-MiB-SRAM block-128 dequantizer (N-fastest, zero transpose).
//       flags bit 0 (1): fast BF16 scale multiply (bf16(fp8) * bf16(scale), cos=0.999997).
//       flags bit 1 (2): contiguous expert range starting at e = dim2.
//       Tensors: t0=w_fp8(FP8/U8 [N,K,E], l0cd=0), t1=w_scales(F32 [N/128,K/128,E], l0cd=0),
//                t2=dst_bf16(BF16 [N,K,G_exp]), t3=exp_ids(I32 [G_exp]), t4/t5=dummy.
//       SRFs: dim0=N (N%256==0), dim1=K (K%128==0), dim2=G_exp (or base_e if flags&2).
//       Grid: dim0=N/256, dim1=K/128, dim2=G_exp.
//   - mode 2 (blk128_partial_accum):
//       Exact Split-K=128 (or K=256 FP4 super-scale) block-scale FP32 partial-sum
//       accumulation epilogue: out[n,m] = x_sc[m] * sum_kb(partial[n,m,kb] * w_sc).
//       With num_kb=1, acts as single-shot per-N-block-128 or per-channel post-scale.
//       flags bit 0 (1): FP32 partials (default 0 = BF16 partials).
//       flags bit 1 (2): per-column super-scale w_scales [N, num_kb, E] (FP4 consumer).
//       flags bit 2 (4): residual add into out_bf16.
//       flags bit 3 (8): skip slot_xsc (treat as 1.0f).
//       flags bit 4 (16): skip out_bf16 store on invalid expert rows (e < 0 || e >= E; num_kb==1 fast path).
//       Tensors: t0=partials([N,M_tot,num_kb]), t1=w_scales, t2=slot_exp(I32 [M_tot]),
//                t3=slot_xsc(F32 [M_tot]), t4=out_bf16(BF16 [N,M_tot]), t5=dummy.
//       SRFs: dim0=N (N%128==0), dim1=M_tot, dim2=num_kb (>=1), flags.
//       Grid: dim0=N/128, dim1=M_tot.
//   - mode 3 (clamped_swiglu_f8):
//       Single-read VLM Clamped SwiGLU (limit=0.0 Qwen4, limit=10.0 GLM-5.3) -> FP8_143
//       (per-row dynamic scale, NaN/Inf safe, EXACT0 zero row) or BF16 (flags & 8).
//       flags bit 1 (2): separate gate/up [I, M_tot] (default 0 = packed [2*I, M_tot]).
//       flags bit 2 (4): skip row pre-scale (treat as 1.0f; inputs already scaled).
//       flags bit 3 (8): output BF16 instead of FP8_143 (no mid_sc write).
//       flags bit 4 (16): separate up_row_sc in t5 (when gate & up have distinct scales).
//       flags bit 5 (32): multiply BF16 output by router weight in t4 (for MME RMW down).
//       Tensors: t0=gate_in(BF16), t1=up_in(BF16), t2=row_sc(F32 [M_tot]),
//                t3=mid_out(U8/FP8 or BF16 [I,M_tot]), t4=mid_sc_or_rw(F32 [M_tot]),
//                t5=up_row_sc(F32 [M_tot]).
//       SRFs: dim0=I (I%256==0, I<=2048), dim1=M_tot, dim2=0, flags, fparam=limit.
//       Grid: dim0=M_tot.
//   - mode 4 (weighted_scatter_add_bf16):
//       Race-free token-owned top-k weighted FP32 gather-reduce into out[H, T] BF16.
//       flags bit 0 (1): residual add into out_bf16 (e.g. add onto shared expert out).
//       flags bit 1 (2): skip mid_sc load (treat as 1.0f when dn_bkt is already scaled).
//       Tensors: t0=dn_bkt(BF16 [H,M_tot]), t1=tok_slot(I32 [top_k,T]),
//                t2=tok_w(F32 [top_k,T]), t3=mid_sc(F32 [M_tot]),
//                t4=out_bf16(BF16 [H,T]), t5=dummy.
//       SRFs: dim0=H (H%128==0), dim1=T, dim2=top_k (1..32), flags.
//       Grid: dim0=H/128, dim1=T.
//   - mode 6 (fused_up_rescale_swiglu_q32_f8):
//       Fused post-Up-MME pipeline (0-ULP bit-exact vs Mode-2 rescale + dsv4_swiglu_q32 +
//       dsv4_bf16_to_f8_row Mode 0): per-column/row BF16 rescale -> clamped SwiGLU * route_w ->
//       UE8M0 Q32 fake-quant -> single-read VLM dynamic per-row FP8_143 quant + row_scale.
//       flags bit 0 (1): single-expert col_scale (e = 0; e.g. EPLB replica or single-expert ovf).
//       flags bit 1 (2): fixed-bucket expert mapping (e = m / dim2, requires dim2 > 0).
//       flags bit 2 (4): skip route_w load (treat w = 1.0f).
//       flags bit 3 (8): skip act_f8 / row_scale stores on invalid expert pad rows (e < 0 || e >= E).
//       flags bit 4 (16): 8-row block-cyclic row distribution across TPCs (requires !(flags&2) &&
//                         dim2 > 0; grid dim0 = dim2 = tpcs, box dim0 = 1).
//       Tensors: t0=moe_gu(BF16 [2*I,M_tot]), t1=up_col_scale(F32 [2*I,E]),
//                t2=slot_exp(I32 [M_tot]), t3=act_f8(U8/FP8 [I,M_tot]),
//                t4=row_scales(F32 [M_tot,2]: row 0=x_row_scale in, row 1=act_row_scale out;
//                              dim1==1 operates in-place on row 0),
//                t5=route_w(F32 [M_tot]).
//       SRFs: dim0=I (I%256==0, I<=6144), dim1=M_tot, dim2=m_exp (if flags&2) or tpcs (if flags&16),
//             flags, fparam=limit.
//       Grid: dim0=M_tot (or dim0=tpcs with box0=1 when flags&16).
//   - mode 7 (fused_gather_f8_exact):
//       Single-read VLM BF16 gather + exact per-row FP8_143 dynamic quant (0-ULP bit-exact vs
//       Mode-0 gather + dsv4_bf16_to_f8_row Mode 0; skips HBM reads on tok < 0 pad rows).
//       flags bit 3 (8): skip x_f8 / row_scale stores on invalid pad rows (tok < 0 || tok >= T).
//       flags bit 4 (16): 8-row block-cyclic row distribution across TPCs (requires dim2 > 0;
//                         grid dim0 = dim2 = tpcs, box dim0 = 1).
//       Tensors: t0=x_in(BF16 [K,T]), t1=slot_tok(I32 [M_tot]), t2=dummy,
//                t3=x_f8(U8/FP8 [K,M_tot]), t4=row_scale(F32 [M_tot]), t5=dummy.
//       SRFs: dim0=K (K%256==0, K<=6144), dim1=M_tot, dim2=0 (or tpcs if flags&16), flags, fparam=0.
//       Grid: dim0=M_tot (or dim0=tpcs with box0=1 when flags&16).
//
// Host Preconditions:
//   - small_vlm = 0 or 1 safe (12 KiB static VLM g_vlm_buf, .tpc_metadata[4] == 0x00).
//   - l0cd = 0 on index/scale tensors and mode 1 w_fp8 (for 2x128B L0 coalescing).

#include "../common/tpc_math_safe.h"
#include "../common/banz_dsv4_lanes.h"
#ifdef BANZ_NATIVE_PANEL_GU
#include "../common/tpc_fp8_zip.h"
// Native FP8 partials are [column bank, K panel, route]. Keep the
// four banks separate through scaling and SwiGLU, then zip only once.
static inline float256 moe_native_sum(tensor p, tensor ws, int m, int col,
                                      int e, int panels, float xs) {
  const float64 z = 0;
  float256 a = {z,z,z,z};
  if (e < 0 || e >= (int)get_dim_size(ws,2)) return a;
  #pragma clang loop unroll(disable)
  for (int b = 0; b < panels; ++b) {
    const float l = s_f32_ld_g(gen_addr((int5){col/128,b,e,0,0},ws));
    const float h = s_f32_ld_g(gen_addr((int5){col/128+1,b,e,0,0},ws));
    const float64 s = v_f32_sel_less_u32_b(read_lane_id_4b_b(),32u,(float64)l,(float64)h);
    const int row = m*panels+b;
    a.v1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col,row,0,0,0},p,0),s,a.v1,0);
    a.v2 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col+64,row,0,0,0},p,0),s,a.v2,0);
    a.v3 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col+128,row,0,0,0},p,0),s,a.v3,0);
    a.v4 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){col+192,row,0,0,0},p,0),s,a.v4,0);
  }
  return (float256){a.v1*xs,a.v2*xs,a.v3*xs,a.v4*xs};
}
#endif

// 12 KiB shared per-TPC VLM scratch (48 x 256 B < 16 KiB small_vlm budget, 0 spills).
// Mode 3 stores up to 32 float64 vectors (I <= 2048); Modes 6 & 7 store up to 48 bfloat128
// vectors (width <= 6144) for single-pass HBM reads.
static __local__ bfloat128 g_vlm_buf[48];

#ifdef BANZ_MOE_REPAIR_MASK
#ifndef BANZ_MOE_FP32_GATE_UP
#error "Repair masks require the FP32 gate/up handoff"
#endif
// FP8_143 bias 7. Conversion rounds through BF16. Each FP8 midpoint is
// representable in BF16, so test both adjacent BF16 decision boundaries.
// Adding 2^-6 to subnormals gives them the minimum normal bin spacing.
static inline uint64 moe_boundary_mask(float64 normalized) {
  const float64 v = v_f32_abs_b(normalized);
  const float64 shift = v_f32_sel_less_f32_b(v, 0.015625f, (float64)0.015625f, 0.0f);
  const uint64 bits = (uint64)(v + shift);
  const float64 step = (float64)((bits & 0x7f800000u) - 0x01800000u);
  const float64 tie = (float64)((bits & 0xfff00000u) | 0x80000u) - shift;
  const float64 lo = (float64)((uint64)tie - 0x8000u);
  const float64 hi = (float64)((uint64)tie + 0x8000u);
  const float64 distance = v_f32_min_b(v_f32_abs_b(v - lo), v_f32_abs_b(v - hi));
  // Empirical margin in FP8 steps, including reciprocal rounding.
  return v_u32_sel_leq_f32_b(distance, step * 0.00101f, 1u, 0u) |
         v_u32_sel_leq_f32_b(v_f32_abs_b(v - tie), step * 0.00001f, 1u, 0u);
}
#endif

// Pure-VPU 6-step butterfly max reduction across all 64 float32 lanes (0 SFU LUTs, intra-32B-group).
static inline float64 moe_reduce_max_f32(float64 x) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 g = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4 = (uchar256)((0x80u | grp_bit | (g ^ 4u)) * 0x01010101u);
  const uchar256 m2 = (uchar256)((0x80u | grp_bit | (g ^ 2u)) * 0x01010101u);
  const uchar256 m1 = (uchar256)((0x80u | grp_bit | (g ^ 1u)) * 0x01010101u);
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu,
                                       SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                           SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |
                                           SW_DUAL_GROUP3_EN,
                                       0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
  return x;
}

#if defined(BANZ_MOE_FP32_GATE_UP) && defined(BANZ_WAVE_FP32_PARTIALS)
#error "The two experimental mode 3 layouts are mutually exclusive"
#endif
#ifdef BANZ_MOE_FP32_GATE_UP
static inline float128 moe_load_linear_pair(tensor src, int col, int row) {
  return (float128){v_f32_ld_tnsr_b((int5){col, row, 0, 0, 0}, src, 0),
                    v_f32_ld_tnsr_b((int5){col + 64, row, 0, 0, 0}, src, 0)};
}
#else
// Pure-VPU 2-step Newton-Raphson reciprocal for strictly positive finite normals
// (0 SFU LUTs, zero branches, rel err < 1.5e-6 = 20-bit mantissa, 100x+ finer than BF16/FP8).
static inline float64 moe_rcp_pos_f32(float64 x) {
  float64 r = (float64)((uint64)0x7EF311C3u - (uint64)x);
  r = r * v_f32_mac_b(-x, r, (float64)2.0f, 0);
  r = r * v_f32_mac_b(-x, r, (float64)2.0f, 0);
  return r;
}
#endif

static inline float64 moe_sanitize_f32(float64 x) {
  const uint64 ax = (uint64)x & 0x7FFFFFFFu;
  return v_f32_sel_geq_u32_b(ax, 0x7F800000u, (float64)0.0f, x);
}

static inline bfloat128 moe_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

// Single-rounded FP32 -> round-to-odd BF16 (`SW_RZ`) so subsequent RHNE BF16 -> `fp8_143`
// matches `banz_dsv4_bf16_to_f8_row.c` with 0-ULP / bit-exact parity.
static inline bfloat128 moe_f8_scale_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -240.0f), 240.0f);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -240.0f), 240.0f);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Finalize per-row `row_scale = max(amax, 1e-30f) / 240.0f` and emit FP8_143 row from `g_vlm_buf`.
static inline void moe_f8_emit_vlm_row(tensor dst_f8,
                                       tensor dst_sc,
                                       const int m,
                                       const int sc_row,
                                       const int chunks256,
                                       const bfloat128 vmax_bf) {
  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = moe_sanitize_f32(moe_reduce_max_f32(v_f32_max_b(vf.v1, vf.v2)));
  const float64 sc   = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  v_f32_st_tnsr_partial((int5){m, sc_row, 0, 0, 0}, dst_sc, sc, 0, 0, 0);
  #pragma clang loop unroll(disable)
  for (int c = 0; c < chunks256; ++c) {
    const int vi = c << 1;
    const bfloat128 q0 = moe_f8_scale_rto_bf16(g_vlm_buf[vi], isc);
    const bfloat128 q1 = moe_f8_scale_rto_bf16(g_vlm_buf[vi + 1], isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    v_u8_st_tnsr((int5){c << 8, m, 0, 0, 0}, dst_f8, (uchar256)mf, 0);
  }
}

// Mode 0 (flags&2 == 0): 256B raw gather copy (handles FP8 [K,T] or BF16 as U8 [2*K,T]).
static inline void moe_gather_u8(tensor x_in,
                                 tensor slot_tok,
                                 tensor x_sc,
                                 tensor x_bkt,
                                 tensor slot_sc_out,
                                 tensor slot_wsc,
                                 int k_dim,
                                 int m_tot,
                                 int flags,
                                 int5 beg,
                                 int5 end) {
  if (k_dim <= 0 || (k_dim & 255) != 0 || m_tot <= 0 ||
      (int)get_dim_size(x_in, 0) < k_dim || (int)get_dim_size(x_bkt, 0) < k_dim) {
    return;
  }
  const int wr_sc = (flags & 4) == 0;
  const int mul_wsc = wr_sc && ((flags & 1) != 0);
  const int mb = s_i32_max(beg[0], 0);
  int me = s_i32_min(end[0], s_i32_min(m_tot, s_i32_min((int)get_dim_size(slot_tok, 0),
                                                        (int)get_dim_size(x_bkt, 1))));
  if (wr_sc) {
    me = s_i32_min(me, (int)get_dim_size(slot_sc_out, 0));
  }
  if (mul_wsc) {
    me = s_i32_min(me, (int)get_dim_size(slot_wsc, 0));
  }
  const int t_max = (int)get_dim_size(x_in, 1);
  const int xsc_max = (int)get_dim_size(x_sc, 0);
  const int chunks = k_dim >> 8;
  const uchar256 zu = (uchar256)(unsigned char)0u;

  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
    const int tok = s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_tok));
    const int valid = (tok >= 0 && tok < t_max);
    int5 lp = (int5){0, tok, 0, 0, 0};
    int5 sp = (int5){0, m, 0, 0, 0};
    if (valid) {
      int c = 0;
      #pragma clang loop unroll(disable)
      for (; c + 4 <= chunks; c += 4) {
        const int5 lp0 = lp;
        const int5 lp1 = (int5){lp[0] + 256, tok, 0, 0, 0};
        const int5 lp2 = (int5){lp[0] + 512, tok, 0, 0, 0};
        const int5 lp3 = (int5){lp[0] + 768, tok, 0, 0, 0};
        const uchar256 v0 = v_u8_ld_tnsr_b(lp0, x_in, SW_L0CS);
        const uchar256 v1 = v_u8_ld_tnsr_b(lp1, x_in, SW_L0CS);
        const uchar256 v2 = v_u8_ld_tnsr_b(lp2, x_in, SW_L0CS);
        const uchar256 v3 = v_u8_ld_tnsr_b(lp3, x_in, SW_L0CS);
        v_u8_st_tnsr(sp, x_bkt, v0, 0);
        sp[0] += 256;
        v_u8_st_tnsr(sp, x_bkt, v1, 0);
        sp[0] += 256;
        v_u8_st_tnsr(sp, x_bkt, v2, 0);
        sp[0] += 256;
        v_u8_st_tnsr(sp, x_bkt, v3, 0);
        sp[0] += 256;
        lp[0] += 1024;
      }
      #pragma clang loop unroll(disable)
      for (; c < chunks; ++c) {
        const uchar256 v = v_u8_ld_tnsr_b(lp, x_in, SW_L0CS);
        v_u8_st_tnsr(sp, x_bkt, v, 0);
        lp[0] += 256;
        sp[0] += 256;
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks; ++c) {
        v_u8_st_tnsr(sp, x_bkt, zu, 0);
        sp[0] += 256;
      }
    }
    if (wr_sc) {
      float out_s = 0.0f;
      if (valid) {
        const float xs = (tok < xsc_max)
                             ? s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, x_sc))
                             : 1.0f;
        const float ws = mul_wsc
                             ? s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_wsc))
                             : 1.0f;
        out_s = xs * ws;
      }
      v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, slot_sc_out, (float64)out_s, 0, 0, 0);
    }
  }
}

// Unified dynamic FP8_143 row-quantizer for mode 0 (flags&2 BF16 gather+quant) and mode 3 (SwiGLU).
// Output tensors align on t3 (data) and t4 (scale) to eliminate duplicate store branches.
static inline void moe_quant_or_swiglu(tensor t0,
                                       tensor t1,
                                       tensor t2,
                                       tensor t3,
                                       tensor t4,
                                       tensor t5,
                                       int is_swiglu,
                                       int width,
                                       int m_tot,
                                       int flags,
                                       float limit,
                                       int5 beg,
                                       int5 end) {
  if (width <= 0 || (width & 255) != 0 || m_tot <= 0 || (is_swiglu && width > 2048)) {
    return;
  }
  const int sep_up = is_swiglu && ((flags & 2) != 0);
  const int skip_sc = is_swiglu && ((flags & 4) != 0);
  const int out_bf16 = is_swiglu && ((flags & 8) != 0);
  const int sep_upsc = is_swiglu && ((flags & 16) != 0);
  const int mul_rw = out_bf16 && ((flags & 32) != 0);
  const int g_wr_sc = (!is_swiglu) && ((flags & 4) == 0);
  const int g_mul_wsc = g_wr_sc && ((flags & 1) != 0);

  const int req_t0_w = (is_swiglu && !sep_up) ? (width << 1) : width;
#ifdef BANZ_NATIVE_PANEL_GU
  const int token_shift = flags == 448 ? 3 : 0;
  const int panels = (int)get_dim_size(t1,1);
  if (is_swiglu && flags == 196 &&
      (panels <= 0 || (int)get_dim_size(t1,0) != width/64 ||
       (int)get_dim_size(t2,0) < m_tot || (int)get_dim_size(t5,0) < m_tot ||
      (int)get_dim_size(t0,1)/panels < m_tot)) return;
#else
  const int token_shift = 0;
#endif
#ifdef BANZ_MOE_REPAIR_MASK
  // Dedicated override. t5 holds two 64-word masks per row, peak then edge.
  if (is_swiglu && flags == 68 &&
      (get_dim_size(t5, 0) != 128 || (int)get_dim_size(t5, 1) < m_tot)) return;
#endif
  if ((int)get_dim_size(t0, 0) < req_t0_w || (int)get_dim_size(t3, 0) < width) {
    return;
  }
  if (sep_up && (int)get_dim_size(t1, 0) < width) {
    return;
  }

  const int mb = s_i32_max(beg[0], 0);
  int me = s_i32_min(end[0], s_i32_min(m_tot, (int)get_dim_size(t3, 1)));
  if (is_swiglu) {
    me = s_i32_min(me, (int)get_dim_size(t0, 1));
    if (sep_up) {
      me = s_i32_min(me, (int)get_dim_size(t1, 1));
    }
    if (!skip_sc) {
      me = s_i32_min(me, (int)get_dim_size(t2, 0) << token_shift);
    }
  } else {
    me = s_i32_min(me, (int)get_dim_size(t1, 0));
  }
  if ((is_swiglu && (!out_bf16 || mul_rw)) || g_wr_sc) {
    me = s_i32_min(me, (int)get_dim_size(t4, 0));
  }
  if ((is_swiglu && !skip_sc && sep_upsc) || g_mul_wsc) {
    me = s_i32_min(me, (int)get_dim_size(t5, 0));
  }

  const int t_max = (int)get_dim_size(t0, 1);
  const int do_clamp = (limit > 0.0f) ? 1 : 0;
  const float neg_lim = -limit;
  const int chunks128 = width >> 7;
  const int chunks256 = width >> 8;
  const uchar256 zu = (uchar256)(unsigned char)0u;

  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
    const int src_row = is_swiglu ? m : s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t1));
    if (src_row < 0 || src_row >= t_max) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        v_u8_st_tnsr((int5){c << 8, m, 0, 0, 0}, t3, zu, 0);
      }
      if (g_wr_sc) {
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t4, (float64)0.0f, 0, 0, 0);
      }
      continue;
    }

    const float gsc = (is_swiglu && !skip_sc)
                          ? s_f32_ld_g(gen_addr((int5){m >> token_shift, 0, 0, 0, 0}, t2))
                          : 1.0f;
    const float usc = (is_swiglu && !skip_sc && sep_upsc)
                          ? s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t5))
                          : gsc;
    const float rw = mul_rw ? s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t4)) : 1.0f;

    float64 vmax = (float64)0.0f;
    if (is_swiglu) {
      // P6-15: 256-elem 4-way quad-interleaved SwiGLU (width % 256 == 0 guaranteed).
      // Identical 3-step NR FP32 sigmoid for every row regardless of batch size M=1..4096.
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col0 = c << 8;
        const int col1 = col0 + 128;
#ifdef BANZ_MOE_FP32_GATE_UP
        // Mode 3 flag 68 consumes pre-scaled packed FP32 gate/up.
        float128 gf0, gf1, uf0, uf1;
#ifdef BANZ_NATIVE_PANEL_GU
        if (flags == 192 || flags == 448) {
          // The native loop already applied the K-panel scales. Multiply
          // by the activation scale below, in the same order as mode 196.
          gf0 = moe_load_linear_pair(t0, col0, m);
          gf1 = moe_load_linear_pair(t0, col1, m);
          uf0 = moe_load_linear_pair(t0, col0 + width, m);
          uf1 = moe_load_linear_pair(t0, col1 + width, m);
        } else if (flags == 196) {
          const int e = s_i32_ld_g(gen_addr((int5){m,0,0,0,0},t5));
          const float xs = s_f32_ld_g(gen_addr((int5){m,0,0,0,0},t2));
          const float256 g = moe_native_sum(t0,t1,m,col0,e,panels,xs);
          const float256 u = moe_native_sum(t0,t1,m,col0+width,e,panels,xs);
          gf0=(float128){g.v1,g.v2}; gf1=(float128){g.v3,g.v4};
          uf0=(float128){u.v1,u.v2}; uf1=(float128){u.v3,u.v4};
        } else
#endif
        if (flags == 68) {
          gf0 = moe_load_linear_pair(t0, col0, m);
          gf1 = moe_load_linear_pair(t0, col1, m);
          uf0 = moe_load_linear_pair(t0, col0 + width, m);
          uf1 = moe_load_linear_pair(t0, col1 + width, m);
        } else {
          const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){col0, src_row, 0, 0, 0}, t0, SW_L0CS);
          const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){col1, src_row, 0, 0, 0}, t0, SW_L0CS);
          const bfloat128 u0b = sep_up
                                    ? v_bf16_ld_tnsr_b((int5){col0, m, 0, 0, 0}, t1, SW_L0CS)
                                    : v_bf16_ld_tnsr_b((int5){col0 + width, m, 0, 0, 0}, t0, SW_L0CS);
          const bfloat128 u1b = sep_up
                                    ? v_bf16_ld_tnsr_b((int5){col1, m, 0, 0, 0}, t1, SW_L0CS)
                                    : v_bf16_ld_tnsr_b((int5){col1 + width, m, 0, 0, 0}, t0, SW_L0CS);
          gf0 = v_convert_bf16_to_f32_all_b(g0b);
          gf1 = v_convert_bf16_to_f32_all_b(g1b);
          uf0 = v_convert_bf16_to_f32_all_b(u0b);
          uf1 = v_convert_bf16_to_f32_all_b(u1b);
        }
#else
        const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){col0, src_row, 0, 0, 0}, t0, SW_L0CS);
        const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){col1, src_row, 0, 0, 0}, t0, SW_L0CS);
        const bfloat128 u0b = sep_up
                                  ? v_bf16_ld_tnsr_b((int5){col0, m, 0, 0, 0}, t1, SW_L0CS)
                                  : v_bf16_ld_tnsr_b((int5){col0 + width, m, 0, 0, 0}, t0, SW_L0CS);
        const bfloat128 u1b = sep_up
                                  ? v_bf16_ld_tnsr_b((int5){col1, m, 0, 0, 0}, t1, SW_L0CS)
                                  : v_bf16_ld_tnsr_b((int5){col1 + width, m, 0, 0, 0}, t0, SW_L0CS);
        const float128 gf0 = v_convert_bf16_to_f32_all_b(g0b);
        const float128 gf1 = v_convert_bf16_to_f32_all_b(g1b);
#endif
        float64 gv0 = moe_sanitize_f32(gf0.v1 * gsc);
        float64 gv1 = moe_sanitize_f32(gf0.v2 * gsc);
        float64 gv2 = moe_sanitize_f32(gf1.v1 * gsc);
        float64 gv3 = moe_sanitize_f32(gf1.v2 * gsc);
        if (do_clamp) {
          gv0 = v_f32_min_b(gv0, limit);
          gv1 = v_f32_min_b(gv1, limit);
          gv2 = v_f32_min_b(gv2, limit);
          gv3 = v_f32_min_b(gv3, limit);
        }
        float64 sg0, sg1, sg2, sg3;
        TPC_SIGMOID_F32_QUAD(gv0, gv1, gv2, gv3, sg0, sg1, sg2, sg3);
#ifndef BANZ_MOE_FP32_GATE_UP
        const float128 uf0 = v_convert_bf16_to_f32_all_b(u0b);
        const float128 uf1 = v_convert_bf16_to_f32_all_b(u1b);
#endif
        float64 uv0 = moe_sanitize_f32(uf0.v1 * usc);
        float64 uv1 = moe_sanitize_f32(uf0.v2 * usc);
        float64 uv2 = moe_sanitize_f32(uf1.v1 * usc);
        float64 uv3 = moe_sanitize_f32(uf1.v2 * usc);
        if (do_clamp) {
          uv0 = v_f32_min_b(v_f32_max_b(uv0, neg_lim), limit);
          uv1 = v_f32_min_b(v_f32_max_b(uv1, neg_lim), limit);
          uv2 = v_f32_min_b(v_f32_max_b(uv2, neg_lim), limit);
          uv3 = v_f32_min_b(v_f32_max_b(uv3, neg_lim), limit);
        }
        const float64 y0 = moe_sanitize_f32((gv0 * sg0) * uv0);
        const float64 y1 = moe_sanitize_f32((gv1 * sg1) * uv1);
        const float64 y2 = moe_sanitize_f32((gv2 * sg2) * uv2);
        const float64 y3 = moe_sanitize_f32((gv3 * sg3) * uv3);
        if (out_bf16) {
          v_bf16_st_tnsr((int5){col0, m, 0, 0, 0}, t3,
                         convert_float128_to_bfloat128((float128){y0 * rw, y1 * rw}, SW_RHNE), 0);
          v_bf16_st_tnsr((int5){col1, m, 0, 0, 0}, t3,
                         convert_float128_to_bfloat128((float128){y2 * rw, y3 * rw}, SW_RHNE), 0);
        } else {
          const int vi = c << 2;
          float128 lo = {y0, y1}, hi = {y2, y3};
#ifdef BANZ_NATIVE_PANEL_GU
          if (flags == 196 || flags == 192 || flags == 448) {
            const float256 ordered = f8gu_fixed_zip((float256){y0,y1,y2,y3});
            lo=(float128){ordered.v1,ordered.v2};
            hi=(float128){ordered.v3,ordered.v4};
          }
#endif
#ifdef BANZ_WAVE_FP32_PARTIALS
          // Mode 3, bit 6 matches standalone SwiGLU's BF16 output before
          // computing the row maximum. This changes the FP8 scale as well.
          if (flags & 64) {
            lo = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(lo, SW_RHNE));
            hi = v_convert_bf16_to_f32_all_b(convert_float128_to_bfloat128(hi, SW_RHNE));
          }
#endif
          g_vlm_buf[vi + 0] = (bfloat128)lo.v1;
          g_vlm_buf[vi + 1] = (bfloat128)lo.v2;
          g_vlm_buf[vi + 2] = (bfloat128)hi.v1;
          g_vlm_buf[vi + 3] = (bfloat128)hi.v2;
          const float64 am01 = v_f32_max_b(v_f32_abs_b(lo.v1), v_f32_abs_b(lo.v2));
          const float64 am23 = v_f32_max_b(v_f32_abs_b(hi.v1), v_f32_abs_b(hi.v2));
          vmax = v_f32_max_b(vmax, v_f32_max_b(am01, am23));
        }
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks128; ++c) {
        const int col = c << 7;
        const float128 gf =
            v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, src_row, 0, 0, 0}, t0, 0));
        const float64 y0 = moe_sanitize_f32(gf.v1);
        const float64 y1 = moe_sanitize_f32(gf.v2);
        vmax = v_f32_max_b(vmax, v_f32_max_b(v_f32_abs_b(y0), v_f32_abs_b(y1)));
      }
    }

    if (!out_bf16) {
      const float64 rmax = moe_reduce_max_f32(vmax);
      const float64 sc_v = v_f32_max_b(rmax * (1.0f / 240.0f), (float64)1e-12f);
#ifdef BANZ_MOE_FP32_GATE_UP
      // Match the vector SwiGLU kernel at FP8 rounding boundaries.
      const float64 isc = tpc_rcp_nonneg_f32(sc_v);
#else
      const float64 isc = moe_rcp_pos_f32(sc_v);
#endif
#ifdef BANZ_MOE_REPAIR_MASK
      uint64 peaks = 0u, edges = 0u;
#endif
      if (is_swiglu || g_wr_sc) {
        const float ws = g_mul_wsc ? s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t5)) : 1.0f;
        v_f32_st_tnsr_partial((int5){m, 0, 0, 0, 0}, t4, sc_v * ws, 0, 0, 0);
      }
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col = c << 8;
        bfloat128 q0 = (bfloat128)zu;
        bfloat128 q1 = (bfloat128)zu;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          float64 v0;
          float64 v1;
          if (is_swiglu) {
            const int vi = (c << 2) + (p << 1);
            v0 = (float64)g_vlm_buf[vi];
            v1 = (float64)g_vlm_buf[vi + 1];
          } else {
            const float128 xf = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){col + (p << 7), src_row, 0, 0, 0}, t0, 0));
            v0 = moe_sanitize_f32(xf.v1);
            v1 = moe_sanitize_f32(xf.v2);
          }
          const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -240.0f), 240.0f);
          const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -240.0f), 240.0f);
#ifdef BANZ_MOE_REPAIR_MASK
          if (is_swiglu && flags == 68) {
            const unsigned bit = (c << 2) + (p << 1);
            peaks |= (v_u32_sel_geq_f32_b(v_f32_abs_b(v0), rmax, 1u, 0u) |
                      v_u32_sel_geq_f32_b(v_f32_abs_b(v1), rmax, 2u, 0u)) << bit;
            edges |= (moe_boundary_mask(c0) | (moe_boundary_mask(c1) << 1)) << bit;
          }
#endif
          const bfloat128 qp =
#ifdef BANZ_MOE_FP32_GATE_UP
              (is_swiglu && flags == 68) ? convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE) :
#endif
              convert_float128_to_bfloat128((float128){c0, c1}, SW_RHNE);
          if (p == 0) {
            q0 = qp;
          } else {
            q1 = qp;
          }
        }
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_u8_st_tnsr((int5){col, m, 0, 0, 0}, t3, (uchar256)mf, 0);
      }
#ifdef BANZ_MOE_REPAIR_MASK
      if (is_swiglu && flags == 68) {
        v_u32_st_tnsr((int5){0, m, 0, 0, 0}, t5, peaks);
        v_u32_st_tnsr((int5){64, m, 0, 0, 0}, t5, edges);
      }
#endif
    }
  }
}

static inline void moe_mode1_dequant_sram(tensor w_fp8,
                                          tensor w_scales,
                                          tensor dst_bf16,
                                          tensor exp_ids,
                                          int n_dim,
                                          int k_dim,
                                          int dim2_arg,
                                          int flags,
                                          int5 beg,
                                          int5 end) {
  if (n_dim <= 0 || (n_dim & 255) != 0 || k_dim <= 0 || (k_dim & 127) != 0) {
    return;
  }
  const int n_tiles = n_dim >> 8;
  const int k_blks = k_dim >> 7;
  const int num_e = (int)get_dim_size(w_fp8, 2);
  const int dst_g = (int)get_dim_size(dst_bf16, 2);
  if ((int)get_dim_size(w_fp8, 0) < n_dim || (int)get_dim_size(w_fp8, 1) < k_dim ||
      (int)get_dim_size(dst_bf16, 0) < n_dim || (int)get_dim_size(dst_bf16, 1) < k_dim ||
      (int)get_dim_size(w_scales, 0) < (n_dim >> 7) ||
      (int)get_dim_size(w_scales, 1) < k_blks ||
      (int)get_dim_size(w_scales, 2) < num_e) {
    return;
  }
  const int fast_bf16 = (flags & 1) != 0;
  const int contig_e = (flags & 2) != 0;
  const int g_lim = contig_e ? dst_g
                             : s_i32_min(dim2_arg, s_i32_min(dst_g, (int)get_dim_size(exp_ids, 0)));
  const int base_e = contig_e ? dim2_arg : 0;
  const int gb = s_i32_max(beg[2], 0);
  const int ge_end = s_i32_min(end[2], g_lim);
  const int kb_beg = s_i32_max(beg[1], 0);
  const int kb_end = s_i32_min(end[1], k_blks);
  const int nt_beg = s_i32_max(beg[0], 0);
  const int nt_end = s_i32_min(end[0], n_tiles);

  for (int g = gb; g < ge_end; ++g) {
    const int e = contig_e ? (base_e + g)
                           : s_i32_ld_g(gen_addr((int5){g, 0, 0, 0, 0}, exp_ids));
    if (e < 0 || e >= num_e) {
      continue;
    }
    for (int kb = kb_beg; kb < kb_end; ++kb) {
      const int r0 = kb << 7;
      for (int nt = nt_beg; nt < nt_end; ++nt) {
        const int col0 = nt << 8;
        const int nb0 = nt << 1;
        const float s0 = s_f32_ld_g(gen_addr((int5){nb0, kb, e, 0, 0}, w_scales));
        const float s1 = s_f32_ld_g(gen_addr((int5){nb0 + 1, kb, e, 0, 0}, w_scales));
        const bfloat128 bs0 =
            convert_float128_to_bfloat128((float128){(float64)s0, (float64)s0}, SW_RHNE);
        const bfloat128 bs1 =
            convert_float128_to_bfloat128((float128){(float64)s1, (float64)s1}, SW_RHNE);
        // 4-row software-pipelined full-256B SW_L0CS streaming loads (1 KiB in flight/TPC).
        if (fast_bf16) {
          int5 lp = (int5){col0, r0, e, 0, 0};
          int5 sp0 = (int5){col0, r0, g, 0, 0};
          int5 sp1 = (int5){col0 + 128, r0, g, 0, 0};
          #pragma clang loop unroll(disable)
          for (int r = 0; r < 32; ++r) {
            const minifloat256 v0 = v_f8_ld_tnsr_b(lp, w_fp8, SW_L0CS); lp[1] += 1;
            const minifloat256 v1 = v_f8_ld_tnsr_b(lp, w_fp8, SW_L0CS); lp[1] += 1;
            const minifloat256 v2 = v_f8_ld_tnsr_b(lp, w_fp8, SW_L0CS); lp[1] += 1;
            const minifloat256 v3 = v_f8_ld_tnsr_b(lp, w_fp8, SW_L0CS); lp[1] += 1;
            const bfloat256 x0 = convert_minifloat256_to_bfloat256(v0, SW_LINEAR);
            const bfloat256 x1 = convert_minifloat256_to_bfloat256(v1, SW_LINEAR);
            v_bf16_st_tnsr(sp0, dst_bf16, v_bf16_mul_b(x0.v1, bs0), 0); sp0[1] += 1;
            v_bf16_st_tnsr(sp1, dst_bf16, v_bf16_mul_b(x0.v2, bs1), 0); sp1[1] += 1;
            v_bf16_st_tnsr(sp0, dst_bf16, v_bf16_mul_b(x1.v1, bs0), 0); sp0[1] += 1;
            v_bf16_st_tnsr(sp1, dst_bf16, v_bf16_mul_b(x1.v2, bs1), 0); sp1[1] += 1;
            const bfloat256 x2 = convert_minifloat256_to_bfloat256(v2, SW_LINEAR);
            const bfloat256 x3 = convert_minifloat256_to_bfloat256(v3, SW_LINEAR);
            v_bf16_st_tnsr(sp0, dst_bf16, v_bf16_mul_b(x2.v1, bs0), 0); sp0[1] += 1;
            v_bf16_st_tnsr(sp1, dst_bf16, v_bf16_mul_b(x2.v2, bs1), 0); sp1[1] += 1;
            v_bf16_st_tnsr(sp0, dst_bf16, v_bf16_mul_b(x3.v1, bs0), 0); sp0[1] += 1;
            v_bf16_st_tnsr(sp1, dst_bf16, v_bf16_mul_b(x3.v2, bs1), 0); sp1[1] += 1;
          }
        } else {
          // Exact single-rounded FP32 scale multiply -> BF16 SW_RHNE (256B SW_L0CS).
          int5 lp = (int5){col0, r0, e, 0, 0};
          int5 sp = (int5){col0, r0, g, 0, 0};
          #pragma clang loop unroll(disable)
          for (int r = 0; r < 128; ++r) {
            const bfloat256 x0 = convert_minifloat256_to_bfloat256(
                v_f8_ld_tnsr_b(lp, w_fp8, SW_L0CS), SW_LINEAR);
            lp[1] += 1;
            const float128 f0 = v_convert_bf16_to_f32_all_b(x0.v1);
            const float128 f1 = v_convert_bf16_to_f32_all_b(x0.v2);
            sp[0] = col0;
            v_bf16_st_tnsr(sp, dst_bf16,
                           convert_float128_to_bfloat128((float128){f0.v1 * s0, f0.v2 * s0}, SW_RHNE), 0);
            sp[0] = col0 + 128;
            v_bf16_st_tnsr(sp, dst_bf16,
                           convert_float128_to_bfloat128((float128){f1.v1 * s1, f1.v2 * s1}, SW_RHNE), 0);
            sp[1] += 1;
          }
        }
      }
    }
  }
}

static inline void moe_mode2_partial_accum(tensor partials,
                                           tensor w_scales,
                                           tensor slot_exp,
                                           tensor slot_xsc,
                                           tensor out_bf16,
                                           int n_dim,
                                           int m_tot,
                                           int num_kb,
                                           int flags,
                                           int5 beg,
                                           int5 end) {
  if (n_dim <= 0 || (n_dim & 127) != 0 || m_tot <= 0 || num_kb <= 0) {
    return;
  }
  const int n_blks = n_dim >> 7;
  const int f32_in = (flags & 1) != 0;
  const int per_col = (flags & 2) != 0;
  const int res_add = (flags & 4) != 0;
  const int skip_xsc = (flags & 8) != 0;
  const int skip_inv_store = (flags & 16) != 0;

  if ((int)get_dim_size(partials, 0) < n_dim ||
      (int)get_dim_size(partials, 2) < num_kb ||
      (int)get_dim_size(out_bf16, 0) < n_dim ||
      (int)get_dim_size(w_scales, 0) < (per_col ? n_dim : n_blks) ||
      (int)get_dim_size(w_scales, 1) < num_kb) {
    return;
  }
  const int num_e = (int)get_dim_size(w_scales, 2);
  const int sexp_max = (int)get_dim_size(slot_exp, 0);
  const int nb_beg = s_i32_max(beg[0], 0);
  const int nb_end = s_i32_min(end[0], n_blks);
  const int mb = s_i32_max(beg[1], 0);
  int me = s_i32_min(end[1], s_i32_min(m_tot, s_i32_min((int)get_dim_size(partials, 1),
                                                        (int)get_dim_size(out_bf16, 1))));
  if (!skip_xsc) {
    me = s_i32_min(me, (int)get_dim_size(slot_xsc, 0));
  }
  const float64 zf = (float64)0.0f;

  // Fast path for single-shot BF16 per-column post-MME rescale (num_kb == 1, per_col, !f32_in, !res_add):
  // - Uses SW_L0CS on full-256B `partials` loads so L0-cached `w_scales` stay 100% resident across rows.
  // - Pairs adjacent rows of the same expert (`e0 == e1`) to halve `w_scales` L0 loads and overlap 2 HBM streams.
  // - Optionally skips unused pad rows (`e < 0 || e >= num_e`) completely when `flags & 16` is set.
  if (num_kb == 1 && per_col && !f32_in && !res_add) {
    const bfloat128 zbf = (bfloat128)(bf16)0.0f;
    #pragma clang loop unroll(disable)
    for (int m = mb; m < me; ++m) {
      const int e0 = (m < sexp_max) ? s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_exp)) : 0;
      if (e0 < 0 || e0 >= num_e) {
        if (!skip_inv_store) {
          #pragma clang loop unroll(disable)
          for (int nb = nb_beg; nb < nb_end; ++nb) {
            v_bf16_st_tnsr((int5){nb << 7, m, 0, 0, 0}, out_bf16, zbf, 0);
          }
        }
        continue;
      }
      const float xs0 = skip_xsc ? 1.0f : s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_xsc));
      const float64 xv0 = (float64)xs0;
      if (m + 1 < me) {
        const int e1 = (m + 1 < sexp_max) ? s_i32_ld_g(gen_addr((int5){m + 1, 0, 0, 0, 0}, slot_exp)) : 0;
        if (e1 == e0) {
          const float xs1 = skip_xsc ? 1.0f : s_f32_ld_g(gen_addr((int5){m + 1, 0, 0, 0, 0}, slot_xsc));
          const float64 xv1 = (float64)xs1;
          #pragma clang loop unroll(disable)
          for (int nb = nb_beg; nb < nb_end; ++nb) {
            const int col = nb << 7;
            const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){col, m, 0, 0, 0}, partials, SW_L0CS);
            const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){col, m + 1, 0, 0, 0}, partials, SW_L0CS);
            const float64 s0 = v_f32_ld_tnsr_b((int5){col, 0, e0, 0, 0}, w_scales, 0);
            const float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, 0, e0, 0, 0}, w_scales, 0);
            const float128 p0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
            const float128 p1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
            const float64 y00 = (p0.v1 * s0) * xv0;
            const float64 y01 = (p0.v2 * s1) * xv0;
            const float64 y10 = (p1.v1 * s0) * xv1;
            const float64 y11 = (p1.v2 * s1) * xv1;
            v_bf16_st_tnsr((int5){col, m, 0, 0, 0}, out_bf16,
                           convert_float128_to_bfloat128((float128){y00, y01}, SW_LINEAR | SW_RHNE), 0);
            v_bf16_st_tnsr((int5){col, m + 1, 0, 0, 0}, out_bf16,
                           convert_float128_to_bfloat128((float128){y10, y11}, SW_LINEAR | SW_RHNE), 0);
          }
          ++m;
          continue;
        }
      }
      #pragma clang loop unroll(disable)
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        const int col = nb << 7;
        const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){col, m, 0, 0, 0}, partials, SW_L0CS);
        const float64 s0 = v_f32_ld_tnsr_b((int5){col, 0, e0, 0, 0}, w_scales, 0);
        const float64 s1 = v_f32_ld_tnsr_b((int5){col + 64, 0, e0, 0, 0}, w_scales, 0);
        const float128 p0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
        v_bf16_st_tnsr((int5){col, m, 0, 0, 0}, out_bf16,
                       convert_float128_to_bfloat128((float128){(p0.v1 * s0) * xv0, (p0.v2 * s1) * xv0},
                                                     SW_LINEAR | SW_RHNE),
                       0);
      }
    }
    return;
  }

  #pragma clang loop unroll(disable)
  for (int m = mb; m < me; ++m) {
    const int e = (m < sexp_max) ? s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_exp)) : 0;
    const float xs = skip_xsc ? 1.0f : s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, slot_xsc));
    const int e_valid = (e >= 0 && e < num_e);

    #pragma clang loop unroll(disable)
    for (int nb = nb_beg; nb < nb_end; ++nb) {
      const int col = nb << 7;
      float64 a0 = zf;
      float64 a1 = zf;
      if (e_valid) {
        int5 pp = (int5){col, m, 0, 0, 0};
        int5 sp_c = (int5){col, 0, e, 0, 0};
        #pragma clang loop unroll(disable)
        for (int kb = 0; kb < num_kb; ++kb) {
          float64 s0;
          float64 s1;
          if (per_col) {
            sp_c[0] = col;
            s0 = v_f32_ld_tnsr_b(sp_c, w_scales, 0);
            sp_c[0] = col + 64;
            s1 = v_f32_ld_tnsr_b(sp_c, w_scales, 0);
            sp_c[1] += 1;
          } else {
            const float ws = s_f32_ld_g(gen_addr((int5){nb, kb, e, 0, 0}, w_scales));
            s0 = (float64)ws;
            s1 = (float64)ws;
          }
          float64 p0;
          float64 p1;
          if (f32_in) {
            pp[0] = col;
            p0 = v_f32_ld_tnsr_b(pp, partials, 0);
            pp[0] = col + 64;
            p1 = v_f32_ld_tnsr_b(pp, partials, 0);
          } else {
            pp[0] = col;
            const float128 pf = convert_bfloat128_to_float128(
                v_bf16_ld_tnsr_b(pp, partials, 0), SW_LINEAR);
            p0 = pf.v1;
            p1 = pf.v2;
          }
          pp[2] += 1;
          a0 = v_f32_mac_b(p0, s0, a0, 0);
          a1 = v_f32_mac_b(p1, s1, a1, 0);
        }
        a0 = a0 * xs;
        a1 = a1 * xs;
      }
      if (res_add) {
        if (!e_valid) {
          continue;
        }
        const float128 pf = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col, m, 0, 0, 0}, out_bf16, 0), SW_LINEAR);
        a0 = a0 + pf.v1;
        a1 = a1 + pf.v2;
      }
#ifdef BANZ_MOE_FP32_GATE_UP
      // Mode 2 flag 17 preserves FP32 partials through the gate/up handoff.
      if (flags == 17) {
        v_f32_st_tnsr((int5){col, m, 0, 0, 0}, out_bf16, a0, 0);
        v_f32_st_tnsr((int5){col + 64, m, 0, 0, 0}, out_bf16, a1, 0);
        continue;
      }
#endif
      v_bf16_st_tnsr((int5){col, m, 0, 0, 0}, out_bf16,
                     convert_float128_to_bfloat128((float128){a0, a1}, SW_LINEAR | SW_RHNE), 0);
    }
  }
}

static inline void moe_mode4_scatter_add(tensor dn_bkt,
                                         tensor tok_slot,
                                         tensor tok_w,
                                         tensor mid_sc,
                                         tensor out_bf16,
                                         int h_dim,
                                         int num_tok,
                                         int top_k,
                                         int flags,
                                         int5 beg,
                                         int5 end) {
  if (h_dim <= 0 || (h_dim & 127) != 0 || num_tok <= 0 || top_k <= 0 || top_k > 32) {
    return;
  }
  if ((int)get_dim_size(dn_bkt, 0) < h_dim ||
      (int)get_dim_size(out_bf16, 0) < h_dim ||
      (int)get_dim_size(tok_slot, 0) < top_k ||
      (int)get_dim_size(tok_w, 0) < top_k) {
    return;
  }
  const int res_add = (flags & 1) != 0;
  const int skip_msc = (flags & 2) != 0;
  const int nb = s_i32_max(beg[0], 0);
  const int ne = s_i32_min(end[0], h_dim >> 7);
  const int tb = s_i32_max(beg[1], 0);
  int te = s_i32_min(end[1], s_i32_min(num_tok, s_i32_min((int)get_dim_size(out_bf16, 1),
                                                          s_i32_min((int)get_dim_size(tok_slot, 1),
                                                                    (int)get_dim_size(tok_w, 1)))));
  const int m_max = (int)get_dim_size(dn_bkt, 1);
  const int msc_max = (int)get_dim_size(mid_sc, 0);
  const float64 zf = (float64)0.0f;

  int sl_cache[32];
  float sc_cache[32];

  #pragma clang loop unroll(disable)
  for (int t = tb; t < te; ++t) {
    // Hoist scalar slot & combined weight loads ONCE per token (amortized across H/128 tiles).
    int n_act = 0;
    #pragma clang loop unroll(disable)
    for (int k = 0; k < top_k; ++k) {
      const int sl = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot));
      if (sl >= 0 && sl < m_max) {
        const float tw = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_w));
        const float ms = (skip_msc || sl >= msc_max)
                             ? 1.0f
                             : s_f32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, mid_sc));
        sl_cache[n_act] = sl;
        sc_cache[n_act] = tw * ms;
        ++n_act;
      }
    }
    int5 op = (int5){nb << 7, t, 0, 0, 0};
    int5 dp = (int5){nb << 7, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int nt = nb; nt < ne; ++nt) {
      float64 a0 = zf;
      float64 a1 = zf;
      if (res_add) {
        const float128 prev = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, out_bf16, 0));
        a0 = prev.v1;
        a1 = prev.v2;
      }
      #pragma clang loop unroll(disable)
      for (int k = 0; k < n_act; ++k) {
        dp[1] = sl_cache[k];
        const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, dn_bkt, SW_L0CS));
        const float sc = sc_cache[k];
        a0 = v_f32_mac_b(v.v1, sc, a0, 0);
        a1 = v_f32_mac_b(v.v2, sc, a1, 0);
      }
      v_bf16_st_tnsr(op, out_bf16, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
      op[0] += 128;
      dp[0] += 128;
    }
  }
}

#ifdef BANZ_MOE_REPAIR_MASK
// One box owns one (route, lane) pair. Each set bit identifies a distinct
// output column, so no two workers update the same gate/up element.
static inline void moe_repair(tensor x, tensor w, tensor ws, tensor gu,
                              tensor masks, tensor ids, tensor xs,
                              int width, int routes, int hidden, int stage,
                              int5 beg, int5 end) {
  if (width <= 0 || width > 2048 || (width & 255) || hidden <= 0 || (hidden & 127) ||
      routes <= 0 || (stage != 0 && stage != 1) ||
      (int)get_dim_size(x,0) != hidden || (int)get_dim_size(x,1) < routes ||
      (int)get_dim_size(w,0) != width*2 || (int)get_dim_size(w,1) != hidden ||
      (int)get_dim_size(ws,0) != width/64 || (int)get_dim_size(ws,1) != hidden/128 ||
      (int)get_dim_size(gu,0) != width*2 || (int)get_dim_size(gu,1) < routes ||
      (int)get_dim_size(masks,0) != 128 || (int)get_dim_size(masks,1) < routes ||
      (int)get_dim_size(ids,0) < routes || (int)get_dim_size(xs,0) < routes) return;
  for (int r = beg[1]; r < end[1] && r < routes; ++r) {
    const int e = s_i32_ld_g(gen_addr((int5){r,0,0,0,0},ids));
    if (e < 0 || e >= (int)get_dim_size(w,2) || e >= (int)get_dim_size(ws,2)) continue;
    const float xscale = s_f32_ld_g(gen_addr((int5){r,0,0,0,0},xs));
    for (int lane = beg[0]; lane < end[0] && lane < 64; ++lane) {
      unsigned bits = s_u32_ld_g(gen_addr((int5){lane + stage*64,r,0,0,0},masks));
      for (int c = lane; bits && c < width; c += 64, bits >>= 1) {
        if (!(bits & 1u)) continue;
        float gate = 0.0f, up = 0.0f;
        for (int b = 0; b < hidden/128; ++b) {
          float g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
          #pragma clang loop unroll(disable)
          for (int k = b*128; k < b*128+128; k += 2) {
            const minifloat a = s_f8_ld_g(gen_addr((int5){k,r,0,0,0},x));
            const minifloat d = s_f8_ld_g(gen_addr((int5){k+1,r,0,0,0},x));
            g0 = s_f8_mac_acc32(a,s_f8_ld_g(gen_addr((int5){c,k,e,0,0},w)),g0);
            g1 = s_f8_mac_acc32(d,s_f8_ld_g(gen_addr((int5){c,k+1,e,0,0},w)),g1);
            u0 = s_f8_mac_acc32(a,s_f8_ld_g(gen_addr((int5){c+width,k,e,0,0},w)),u0);
            u1 = s_f8_mac_acc32(d,s_f8_ld_g(gen_addr((int5){c+width,k+1,e,0,0},w)),u1);
          }
          const float gs = s_f32_ld_g(gen_addr((int5){c/128,b,e,0,0},ws));
          const float us = s_f32_ld_g(gen_addr((int5){(c+width)/128,b,e,0,0},ws));
          gate = s_f32_mac(g0+g1,gs,gate);
          up = s_f32_mac(u0+u1,us,up);
        }
        s_f32_st_g(gen_addr((int5){c,r,0,0,0},gu),gate*xscale);
        s_f32_st_g(gen_addr((int5){c+width,r,0,0,0},gu),up*xscale);
      }
    }
  }
}
#endif

// Unified Modes 6 & 7: single-read 12 KiB VLM exact FP8_143 row-quantizer.
//   is_fused_mid == 1 (Mode 6): Fused Up-Rescale + Clamped SwiGLU * route_w + UE8M0 Q32 + FP8_143 quant.
//   is_fused_mid == 0 (Mode 7): Fused BF16 Gather + exact per-row FP8_143 quant.
// Sharing one emission tail keeps .text well under 64 KiB with 0 spills and 0-ULP parity.
static inline void moe_mode67_fused_f8(tensor t0,
                                       tensor t1,
                                       tensor t2,
                                       tensor t3,
                                       tensor t4,
                                       tensor t5,
                                       int is_fused_mid,
                                       int width,
                                       int m_tot,
                                       int m_exp,
                                       int flags,
                                       float limit,
                                       int5 beg,
                                       int5 end) {
  if (width <= 0 || (width & 255) != 0 || width > 6144 || m_tot <= 0 ||
      (int)get_dim_size(t3, 0) < width) {
    return;
  }
  const int single_exp     = is_fused_mid && ((flags & 1) != 0);
  const int fixed_bkt      = is_fused_mid && (!single_exp) && ((flags & 2) != 0);
  const int skip_rw        = is_fused_mid && ((flags & 4) != 0);
  const int skip_inv_store = (flags & 8) != 0;
  const int blk8_cyclic    = (!fixed_bkt) && ((flags & 16) != 0) && (m_exp > 0);
  const int req_t0_w       = is_fused_mid ? (width << 1) : width;
  if ((int)get_dim_size(t0, 0) < req_t0_w) {
    return;
  }
  int num_e = 1;
  if (is_fused_mid) {
    if (fixed_bkt && m_exp <= 0) {
      return;
    }
    num_e = (int)get_dim_size(t1, 1);
    if ((int)get_dim_size(t1, 0) < req_t0_w || num_e <= 0) {
      return;
    }
  }
  const int out_sc_row = (is_fused_mid && (int)get_dim_size(t4, 1) > 1) ? 1 : 0;
  int m_lim = s_i32_min(m_tot, s_i32_min((int)get_dim_size(t3, 1),
                                         (int)get_dim_size(t4, 0)));
  if (is_fused_mid) {
    m_lim = s_i32_min(m_lim, (int)get_dim_size(t0, 1));
    if (!single_exp && !fixed_bkt) {
      m_lim = s_i32_min(m_lim, (int)get_dim_size(t2, 0));
    }
    if (!skip_rw) {
      m_lim = s_i32_min(m_lim, (int)get_dim_size(t5, 0));
    }
  } else {
    m_lim = s_i32_min(m_lim, (int)get_dim_size(t1, 0));
  }
  const int t_start = s_i32_max(beg[0], 0);
  const int t_stop  = blk8_cyclic ? end[0] : (t_start + 1);
  if (m_lim <= 0 || t_start >= t_stop) {
    return;
  }
  if (!blk8_cyclic && t_start >= s_i32_min(end[0], m_lim)) {
    return;
  }

  const int t_max      = (int)get_dim_size(t0, 1);
  const int do_clamp   = (limit > 0.0f) ? 1 : 0;
  const float neg_lim  = -limit;
  const int chunks256  = width >> 8;
  const uchar256 zu    = (uchar256)(unsigned char)0u;
  const bfloat128 zbf  = (bfloat128)(bf16)0.0f;
  const float64 min_sc = (float64)(1.0e-30f * (1.0f / 240.0f));

  int e_cur  = 0;
  int e_next = m_exp;
  if (fixed_bkt) {
    #pragma clang loop unroll(disable)
    while (e_next <= t_start) {
      e_next += m_exp;
      ++e_cur;
    }
  }

  #pragma clang loop unroll(disable)
  for (int t = t_start; t < t_stop; ++t) {
    int blk = blk8_cyclic ? t : 0;
    #pragma clang loop unroll(disable)
    for (;;) {
      const int mb = blk8_cyclic ? (blk << 3) : t_start;
      const int me = blk8_cyclic ? s_i32_min(mb + 8, m_lim) : s_i32_min(end[0], m_lim);
      if (mb >= me) {
        break;
      }
      #pragma clang loop unroll(disable)
      for (int m = mb; m < me; ++m) {
        if (fixed_bkt && m == e_next) {
          ++e_cur;
          e_next += m_exp;
        }
        int is_pad_row = 0;
        int skip_row = 0;
        int e = 0;
        int tok = m;
        float w = 1.0f;
        if (is_fused_mid) {
          e = single_exp ? 0 : (fixed_bkt ? e_cur : s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t2)));
          is_pad_row = (e < 0 || e >= num_e);
          if (!is_pad_row && !skip_rw) {
            w = s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t5));
          }
          skip_row = (is_pad_row || (!skip_rw && w == 0.0f));
        } else {
          tok = s_i32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t1));
          is_pad_row = (tok < 0 || tok >= t_max);
          skip_row = is_pad_row;
        }

        if (skip_row) {
          if (!(skip_inv_store && is_pad_row)) {
            v_f32_st_tnsr_partial((int5){m, out_sc_row, 0, 0, 0}, t4, min_sc, 0, 0, 0);
            #pragma clang loop unroll(disable)
            for (int c = 0; c < chunks256; ++c) {
              v_u8_st_tnsr((int5){c << 8, m, 0, 0, 0}, t3, zu, 0);
            }
          }
          continue;
        }

    bfloat128 vmax_bf = zbf;
    if (is_fused_mid) {
      const float xs = s_f32_ld_g(gen_addr((int5){m, 0, 0, 0, 0}, t4));
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col0 = c << 8;
        const int col1 = col0 + 128;

        const bfloat128 g0_raw = v_bf16_ld_tnsr_b((int5){col0, m, 0, 0, 0}, t0, SW_L0CS);
        const bfloat128 g1_raw = v_bf16_ld_tnsr_b((int5){col1, m, 0, 0, 0}, t0, SW_L0CS);
        const float64 cg00 = v_f32_ld_tnsr_b((int5){col0, e, 0, 0, 0}, t1, 0);
        const float64 cg01 = v_f32_ld_tnsr_b((int5){col0 + 64, e, 0, 0, 0}, t1, 0);
        const float64 cg10 = v_f32_ld_tnsr_b((int5){col1, e, 0, 0, 0}, t1, 0);
        const float64 cg11 = v_f32_ld_tnsr_b((int5){col1 + 64, e, 0, 0, 0}, t1, 0);

        const float128 gl0 = convert_bfloat128_to_float128(g0_raw, SW_LINEAR);
        const float128 gl1 = convert_bfloat128_to_float128(g1_raw, SW_LINEAR);
        const bfloat128 g0_rs = convert_float128_to_bfloat128(
            (float128){v_f32_mul_b(gl0.v1 * cg00, xs), v_f32_mul_b(gl0.v2 * cg01, xs)},
            SW_LINEAR | SW_RHNE);
        const bfloat128 g1_rs = convert_float128_to_bfloat128(
            (float128){v_f32_mul_b(gl1.v1 * cg10, xs), v_f32_mul_b(gl1.v2 * cg11, xs)},
            SW_LINEAR | SW_RHNE);

        float128 g0 = convert_bfloat128_to_float128(g0_rs, 0);
        float128 g1 = convert_bfloat128_to_float128(g1_rs, 0);
        if (do_clamp) {
          g0.v1 = v_f32_min_b(g0.v1, limit);
          g0.v2 = v_f32_min_b(g0.v2, limit);
          g1.v1 = v_f32_min_b(g1.v1, limit);
          g1.v2 = v_f32_min_b(g1.v2, limit);
        }

        float64 s00, s01, s10, s11;
        TPC_SIGMOID_F32_QUAD(g0.v1, g0.v2, g1.v1, g1.v2, s00, s01, s10, s11);
        const float64 silu00 = g0.v1 * s00;
        const float64 silu01 = g0.v2 * s01;
        const float64 silu10 = g1.v1 * s10;
        const float64 silu11 = g1.v2 * s11;

        const int vi = c << 1;
        #pragma clang loop unroll(disable)
        for (int p = 0; p < 2; ++p) {
          const int ucol = width + col0 + (p << 7);
          const bfloat128 u_raw = v_bf16_ld_tnsr_b((int5){ucol, m, 0, 0, 0}, t0, SW_L0CS);
          const float64 cu0 = v_f32_ld_tnsr_b((int5){ucol, e, 0, 0, 0}, t1, 0);
          const float64 cu1 = v_f32_ld_tnsr_b((int5){ucol + 64, e, 0, 0, 0}, t1, 0);
          const float128 ul = convert_bfloat128_to_float128(u_raw, SW_LINEAR);
          const bfloat128 u_rs = convert_float128_to_bfloat128(
              (float128){v_f32_mul_b(ul.v1 * cu0, xs), v_f32_mul_b(ul.v2 * cu1, xs)},
              SW_LINEAR | SW_RHNE);
          float128 up = convert_bfloat128_to_float128(u_rs, 0);
          if (do_clamp) {
            up.v1 = v_f32_min_b(v_f32_max_b(up.v1, neg_lim), limit);
            up.v2 = v_f32_min_b(v_f32_max_b(up.v2, neg_lim), limit);
          }
          const float64 slo = (p == 0) ? silu00 : silu10;
          const float64 shi = (p == 0) ? silu01 : silu11;
          g_vlm_buf[vi + p] = convert_float128_to_bfloat128(
              (float128){v_f32_mul_b(slo * up.v1, w), v_f32_mul_b(shi * up.v2, w)}, SW_RHNE);
        }
      }

      // Separate VLM-only Q32 fake-quant + absmax pass (zero sigmoid VRF pressure -> 0 spills).
      const int chunks128 = chunks256 << 1;
      #pragma clang loop unroll(disable)
      for (int vi = 0; vi < chunks128; ++vi) {
        const float128 hb = convert_bfloat128_to_float128(g_vlm_buf[vi], 0);
        const bfloat128 q = moe_sanitize_bf16(convert_float128_to_bfloat128(dsv4_q32_chunk(hb), SW_RHNE));
        g_vlm_buf[vi] = q;
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(q));
      }
    } else {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col0 = c << 8;
        const bfloat128 x0 = moe_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col0, tok, 0, 0, 0}, t0, SW_L0CS));
        const bfloat128 x1 = moe_sanitize_bf16(v_bf16_ld_tnsr_b((int5){col0 + 128, tok, 0, 0, 0}, t0, SW_L0CS));
        const int vi = c << 1;
        g_vlm_buf[vi]     = x0;
        g_vlm_buf[vi + 1] = x1;
        vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_max_b(v_bf16_abs_b(x0), v_bf16_abs_b(x1)));
      }
    }

        moe_f8_emit_vlm_row(t3, t4, m, out_sc_row, chunks256, vmax_bf);
      }
      if (!blk8_cyclic) {
        break;
      }
      blk += m_exp;
    }
  }
}

void main(tensor t0,
          tensor t1,
          tensor t2,
          tensor t3,
          tensor t4,
          tensor t5,
#ifdef BANZ_MOE_REPAIR_MASK
          tensor t6,
#endif
          int mode,
          int dim0,
          int dim1,
          int dim2,
          int flags,
          float fparam) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

#ifdef BANZ_MOE_REPAIR_MASK
  if (mode == 5) {
    moe_repair(t0,t1,t2,t3,t4,t5,t6,dim0,dim1,dim2,flags,beg,end);
    return;
  }
#endif
  if (mode == 1) {
    moe_mode1_dequant_sram(t0, t1, t2, t3, dim0, dim1, dim2, flags, beg, end);
  } else if (mode == 2) {
    moe_mode2_partial_accum(t0, t1, t2, t3, t4, dim0, dim1, dim2, flags, beg, end);
  } else if (mode == 4) {
    moe_mode4_scatter_add(t0, t1, t2, t3, t4, dim0, dim1, dim2, flags, beg, end);
  } else if (mode == 6 || mode == 7) {
    moe_mode67_fused_f8(t0, t1, t2, t3, t4, t5, mode == 6, dim0, dim1, dim2, flags, fparam, beg, end);
  } else if (mode == 0 && (flags & 2) == 0) {
    moe_gather_u8(t0, t1, t2, t3, t4, t5, dim0, dim1, flags, beg, end);
  } else if (mode == 3 || (mode == 0 && (flags & 2) != 0)) {
    moe_quant_or_swiglu(t0, t1, t2, t3, t4, t5, mode == 3, dim0, dim1, flags, fparam, beg, end);
  }
}
