// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU Gaudi 2 Per-Route MoE GEMV (`qwen4_prmoe_g2f8_fast`).
//
// Precision & weight contract:
//   - Full BF16 activations (`x_in`, zero activation quantization loss).
//   - Native Gaudi 2 hardware `fp8_143` weights (`w_fp8` [N, K, E], N-fastest,
//     pre-shifted by 0.5x with scale *= 2.0f; exact for normals with exp >= 2,
//     subnormal and exp == 1 LSB rounded RNE).
//   - Hardware safety guarantees:
//       * Zero SFU LUTs (`.tpc_metadata[4] == 0x00`, full 80 KiB Big VLM unlocked).
//       * Zero `.rodata`, zero `SW_LANE_k`, zero `SW_L0CS` on stores.
//       * Vector weight loads use `SW_L0CS`; scalar index/activation/scale loads
//         use standard global `s_*_ld_g`.
//
// `layout_mode` SRF (SRF 5) bit packing (100% backward-compatible with legacy 1 & 2):
//   - bits [3:0] base_mode:
//       1 = LINEAR (`[N, K, E]` via `convert_minifloat256_to_bfloat256(..., SW_LINEAR)`)
//       2 = SWZ256 (split-halves `tile[2*j]=w[j], tile[2*j+1]=w[j+128]`, matching
//           `banz_int4_kv_dequant_bf16(-T)`, zero-shuffle `v_convert_f8_to_bf16_all_b`)
//   - bits [7:4] k_split:
//       0 or 1 = full K reduction (default)
//       2..4   = split K-blocks along grid dim 2 (`ks in [0, k_split)`),
//                requires `accum_out == 0`, writes `out[n0..n0+255, r + ks * num_routes]`.
//   - bit [8] expert_dedup (0 = off, 1 = group duplicate `expert_id` routes for B >= 2):
//       Requires `accum_out == 0`. First occurrence `r` of each `expert_id` streams
//       the expert weight tile ONCE across pairs of sharing routes.

#define Q4_PRMOE_MAX_B 16
#define Q4_PRMOE_MAX_KSPLIT 4

static __local__ float64 g_acc_lo_ev[Q4_PRMOE_MAX_B];
static __local__ float64 g_acc_lo_od[Q4_PRMOE_MAX_B];
static __local__ float64 g_acc_hi_ev[Q4_PRMOE_MAX_B];
static __local__ float64 g_acc_hi_od[Q4_PRMOE_MAX_B];

struct q4_prmoe_cfg {
  int valid;
  int N;
  int K;
  int num_exp;
  int k_blocks;
  int eff_routes;
  int base_mode;
  int k_split;
  int dedup;
  int r_out_m;
  int x_r_max;
};

struct q4_acc_pair {
  float256 a0;
  float256 a1;
};

static inline float256 apply_block_scale(float256 acc,
                                         float128 t_lo,
                                         float128 t_hi,
                                         float s_lo,
                                         float s_hi) {
  acc.v1 = v_f32_mac_b(t_lo.v1, s_lo, acc.v1, 0);
  acc.v2 = v_f32_mac_b(t_lo.v2, s_lo, acc.v2, 0);
  acc.v3 = v_f32_mac_b(t_hi.v1, s_hi, acc.v3, 0);
  acc.v4 = v_f32_mac_b(t_hi.v2, s_hi, acc.v4, 0);
  return acc;
}

#define Q4_SWZ_MAC4_DUAL(w0, w1, w2, w3, xp0, xp1, lo0, hi0, lo1, hi1) do { \
  const bfloat256 _bf0 = v_convert_f8_to_bf16_all_b(w0); \
  const bfloat256 _bf1 = v_convert_f8_to_bf16_all_b(w1); \
  const bfloat256 _bf2 = v_convert_f8_to_bf16_all_b(w2); \
  const bfloat256 _bf3 = v_convert_f8_to_bf16_all_b(w3); \
  const bfloat128 _xv0 = (bfloat128)(ushort128)(unsigned short)((xp0) & 0xFFFFu); \
  const bfloat128 _xv1 = (bfloat128)(ushort128)(unsigned short)((xp0) >> 16u); \
  const bfloat128 _xv2 = (bfloat128)(ushort128)(unsigned short)((xp1) & 0xFFFFu); \
  const bfloat128 _xv3 = (bfloat128)(ushort128)(unsigned short)((xp1) >> 16u); \
  (lo0) = v_bf16_mac_acc32_b(_bf0.v1, _xv0, (lo0)); \
  (hi0) = v_bf16_mac_acc32_b(_bf0.v2, _xv0, (hi0)); \
  (lo1) = v_bf16_mac_acc32_b(_bf1.v1, _xv1, (lo1)); \
  (hi1) = v_bf16_mac_acc32_b(_bf1.v2, _xv1, (hi1)); \
  (lo0) = v_bf16_mac_acc32_b(_bf2.v1, _xv2, (lo0)); \
  (hi0) = v_bf16_mac_acc32_b(_bf2.v2, _xv2, (hi0)); \
  (lo1) = v_bf16_mac_acc32_b(_bf3.v1, _xv3, (lo1)); \
  (hi1) = v_bf16_mac_acc32_b(_bf3.v2, _xv3, (hi1)); \
} while (0)

// 8x-unrolled double-buffered dual-accumulator zero-shuffle K=128 tile (SWZ256).
// Eliminates 4-cycle mac.bf16 latency stalls and register-shift movs while keeping
// 8x 256B `ld_tnsr l0cs` fetches in flight.
static inline float256 q4_kblock_128_swz(tensor x_in,
                                         tensor w_fp8,
                                         int x_row,
                                         int expert,
                                         int n0,
                                         int k0,
                                         float s_lo,
                                         float s_hi,
                                         float256 acc,
                                         float64 zero_f) {
  float128 t_lo0 = {zero_f, zero_f};
  float128 t_hi0 = {zero_f, zero_f};
  float128 t_lo1 = {zero_f, zero_f};
  float128 t_hi1 = {zero_f, zero_f};

  int5 cw = {n0, k0, expert, 0, 0};
  int5 cx = {k0, x_row, 0, 0, 0};

  unsigned int xa0 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
  unsigned int xa1 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
  minifloat256 wa0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 wa1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 wa2 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 wa3 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;

  // 15 iterations x 8 rows = 120 rows; drain final 8 rows below (total = 128).
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 15; ++i) {
    const unsigned int xb0 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
    const unsigned int xb1 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
    const minifloat256 wb0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const minifloat256 wb1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const minifloat256 wb2 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const minifloat256 wb3 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    Q4_SWZ_MAC4_DUAL(wa0, wa1, wa2, wa3, xa0, xa1, t_lo0, t_hi0, t_lo1, t_hi1);

    xa0 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
    xa1 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
    wa0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    wa1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    wa2 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    wa3 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    Q4_SWZ_MAC4_DUAL(wb0, wb1, wb2, wb3, xb0, xb1, t_lo0, t_hi0, t_lo1, t_hi1);
  }

  // Last 8 K rows (k0 + 120 .. k0 + 127): 4 prefetched in wa*, 4 fetched into wb*.
  const unsigned int xb0 = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
  const unsigned int xb1 = s_u32_ld_g(gen_addr(cx, x_in));
  const minifloat256 wb0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  const minifloat256 wb1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  const minifloat256 wb2 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  const minifloat256 wb3 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS);
  Q4_SWZ_MAC4_DUAL(wa0, wa1, wa2, wa3, xa0, xa1, t_lo0, t_hi0, t_lo1, t_hi1);
  Q4_SWZ_MAC4_DUAL(wb0, wb1, wb2, wb3, xb0, xb1, t_lo0, t_hi0, t_lo1, t_hi1);

  const float128 t_lo = {t_lo0.v1 + t_lo1.v1, t_lo0.v2 + t_lo1.v2};
  const float128 t_hi = {t_hi0.v1 + t_hi1.v1, t_hi0.v2 + t_hi1.v2};
  return apply_block_scale(acc, t_lo, t_hi, s_lo, s_hi);
}

// 2-route shared-expert K=128 tile (streams each 256B weight line ONCE across 2 tokens).
static inline struct q4_acc_pair q4_kblock_128_x2(tensor x_in,
                                                  tensor w_fp8,
                                                  int xr0,
                                                  int xr1,
                                                  int expert,
                                                  int n0,
                                                  int k0,
                                                  float s_lo,
                                                  float s_hi,
                                                  int base_mode,
                                                  struct q4_acc_pair ap,
                                                  float64 zero_f) {
  float128 lo0 = {zero_f, zero_f}, hi0 = {zero_f, zero_f};
  float128 lo1 = {zero_f, zero_f}, hi1 = {zero_f, zero_f};
  int5 cw = {n0, k0, expert, 0, 0};
  int5 c0 = {k0, xr0, 0, 0, 0};
  int5 c1 = {k0, xr1, 0, 0, 0};

  #pragma clang loop unroll(disable)
  for (int i = 0; i < 64; ++i) {
    const unsigned int p0 = s_u32_ld_g(gen_addr(c0, x_in)); c0[0] += 2;
    const unsigned int p1 = s_u32_ld_g(gen_addr(c1, x_in)); c1[0] += 2;
    const minifloat256 w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const minifloat256 w1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const bfloat256 bf0 = (base_mode == 2) ? v_convert_f8_to_bf16_all_b(w0)
                                           : convert_minifloat256_to_bfloat256(w0, SW_LINEAR);
    const bfloat256 bf1 = (base_mode == 2) ? v_convert_f8_to_bf16_all_b(w1)
                                           : convert_minifloat256_to_bfloat256(w1, SW_LINEAR);
    const bfloat128 x0a = (bfloat128)(ushort128)(unsigned short)(p0 & 0xFFFFu);
    const bfloat128 x1a = (bfloat128)(ushort128)(unsigned short)(p1 & 0xFFFFu);
    const bfloat128 x0b = (bfloat128)(ushort128)(unsigned short)(p0 >> 16u);
    const bfloat128 x1b = (bfloat128)(ushort128)(unsigned short)(p1 >> 16u);
    lo0 = v_bf16_mac_acc32_b(bf0.v1, x0a, lo0);
    hi0 = v_bf16_mac_acc32_b(bf0.v2, x0a, hi0);
    lo1 = v_bf16_mac_acc32_b(bf0.v1, x1a, lo1);
    hi1 = v_bf16_mac_acc32_b(bf0.v2, x1a, hi1);
    lo0 = v_bf16_mac_acc32_b(bf1.v1, x0b, lo0);
    hi0 = v_bf16_mac_acc32_b(bf1.v2, x0b, hi0);
    lo1 = v_bf16_mac_acc32_b(bf1.v1, x1b, lo1);
    hi1 = v_bf16_mac_acc32_b(bf1.v2, x1b, hi1);
  }
  ap.a0 = apply_block_scale(ap.a0, lo0, hi0, s_lo, s_hi);
  ap.a1 = apply_block_scale(ap.a1, lo1, hi1, s_lo, s_hi);
  return ap;
}

// Standard linear [N, K, E] K=128 tile (dual accumulators).
static inline float256 q4_kblock_128_lin(tensor x_in,
                                         tensor w_fp8,
                                         int x_row,
                                         int expert,
                                         int n0,
                                         int k0,
                                         float s_lo,
                                         float s_hi,
                                         float256 acc,
                                         float64 zero_f) {
  float128 t_lo0 = {zero_f, zero_f};
  float128 t_hi0 = {zero_f, zero_f};
  float128 t_lo1 = {zero_f, zero_f};
  float128 t_hi1 = {zero_f, zero_f};
  int5 cw = {n0, k0, expert, 0, 0};
  int5 cx = {k0, x_row, 0, 0, 0};

  unsigned int xp = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
  minifloat256 w0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
  minifloat256 w1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;

  #pragma clang loop unroll(disable)
  for (int i = 0; i < 63; ++i) {
    const unsigned int xc = xp;
    xp = s_u32_ld_g(gen_addr(cx, x_in)); cx[0] += 2;
    const minifloat256 nw0 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const minifloat256 nw1 = (minifloat256)v_u8_ld_tnsr_b(cw, w_fp8, SW_L0CS); cw[1] += 1;
    const bfloat128 xv0 = (bfloat128)(ushort128)(unsigned short)(xc & 0xFFFFu);
    const bfloat128 xv1 = (bfloat128)(ushort128)(unsigned short)(xc >> 16u);
    const bfloat256 bf0 = convert_minifloat256_to_bfloat256(w0, SW_LINEAR);
    const bfloat256 bf1 = convert_minifloat256_to_bfloat256(w1, SW_LINEAR);
    t_lo0 = v_bf16_mac_acc32_b(bf0.v1, xv0, t_lo0);
    t_hi0 = v_bf16_mac_acc32_b(bf0.v2, xv0, t_hi0);
    t_lo1 = v_bf16_mac_acc32_b(bf1.v1, xv1, t_lo1);
    t_hi1 = v_bf16_mac_acc32_b(bf1.v2, xv1, t_hi1);
    w0 = nw0;
    w1 = nw1;
  }
  {
    const bfloat128 xv0 = (bfloat128)(ushort128)(unsigned short)(xp & 0xFFFFu);
    const bfloat128 xv1 = (bfloat128)(ushort128)(unsigned short)(xp >> 16u);
    const bfloat256 bf0 = convert_minifloat256_to_bfloat256(w0, SW_LINEAR);
    const bfloat256 bf1 = convert_minifloat256_to_bfloat256(w1, SW_LINEAR);
    t_lo0 = v_bf16_mac_acc32_b(bf0.v1, xv0, t_lo0);
    t_hi0 = v_bf16_mac_acc32_b(bf0.v2, xv0, t_hi0);
    t_lo1 = v_bf16_mac_acc32_b(bf1.v1, xv1, t_lo1);
    t_hi1 = v_bf16_mac_acc32_b(bf1.v2, xv1, t_hi1);
  }
  const float128 t_lo = {t_lo0.v1 + t_lo1.v1, t_lo0.v2 + t_lo1.v2};
  const float128 t_hi = {t_hi0.v1 + t_hi1.v1, t_hi0.v2 + t_hi1.v2};
  return apply_block_scale(acc, t_lo, t_hi, s_lo, s_hi);
}

static inline struct q4_prmoe_cfg validate_shapes(tensor x_in,
                                                  tensor w_fp8,
                                                  tensor w_scales,
                                                  tensor route_expert,
                                                  tensor route_tok,
                                                  tensor route_weight,
                                                  tensor out,
                                                  int num_routes,
                                                  int num_tokens,
                                                  int use_router_w,
                                                  int accum_out,
                                                  int layout_mode) {
  struct q4_prmoe_cfg cfg = {0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0};
  const int base_mode = layout_mode & 0x0F;
  const int ks_raw = (layout_mode >> 4) & 0x0F;
  const int k_split = (ks_raw == 0) ? 1 : ks_raw;
  const int dedup = (layout_mode >> 8) & 0x01;
  if ((layout_mode & ~0x1FF) != 0 || (base_mode != 1 && base_mode != 2) ||
      k_split < 1 || k_split > Q4_PRMOE_MAX_KSPLIT) {
    return cfg;
  }
  if (accum_out != 0 && (num_tokens > Q4_PRMOE_MAX_B || k_split != 1 || dedup != 0)) {
    return cfg;
  }
  const int N = (int)get_dim_size(w_fp8, 0);
  const int K = (int)get_dim_size(w_fp8, 1);
  const int num_exp = (int)get_dim_size(w_fp8, 2);
  if (N <= 0 || K <= 0 || num_exp <= 0 || num_routes <= 0 || num_tokens <= 0 ||
      (N & 255) != 0 || (K & 127) != 0) {
    return cfg;
  }
  if (get_dim_stride(x_in, 0) != 1u || (get_dim_stride(x_in, 1) & 1u) != 0u ||
      (get_tensor_base_addr_low(x_in) & 3u) != 0u) {
    return cfg;
  }
  const int n_blocks = N >> 7;
  const int k_blocks = K >> 7;
  if ((int)get_dim_size(x_in, 0) < K || (int)get_dim_size(out, 0) < N ||
      (int)get_dim_size(w_scales, 0) < n_blocks ||
      (int)get_dim_size(w_scales, 1) < k_blocks ||
      (int)get_dim_size(w_scales, 2) < num_exp) {
    return cfg;
  }
  int max_r = s_i32_min((int)get_dim_size(route_expert, 0), (int)get_dim_size(route_tok, 0));
  if (use_router_w != 0 || accum_out != 0) {
    max_r = s_i32_min(max_r, (int)get_dim_size(route_weight, 0));
  }
  const int eff_routes = s_i32_min(num_routes, max_r);
  if (eff_routes <= 0) {
    return cfg;
  }
  cfg.valid = 1;
  cfg.N = N;
  cfg.K = K;
  cfg.num_exp = num_exp;
  cfg.k_blocks = k_blocks;
  cfg.eff_routes = eff_routes;
  cfg.base_mode = base_mode;
  cfg.k_split = k_split;
  cfg.dedup = dedup;
  cfg.r_out_m = (int)get_dim_size(out, 1);
  cfg.x_r_max = (int)get_dim_size(x_in, 1);
  return cfg;
}

static inline int k_split_start(int k_blocks, int k_split, int ks) {
  if (k_split <= 1) return 0;
  const int base = k_blocks / k_split;
  const int rem = k_blocks - base * k_split;
  return ks * base + ((ks < rem) ? ks : rem);
}

static inline float256 route_gemv_tile(tensor x_in,
                                       tensor w_fp8,
                                       tensor w_scales,
                                       int x_row,
                                       int expert,
                                       int nt,
                                       int kb_b,
                                       int kb_e,
                                       int base_mode,
                                       float64 zero_f) {
  const int n0 = nt << 8;
  const int nb_lo = nt << 1;
  float256 acc = {zero_f, zero_f, zero_f, zero_f};
  if (base_mode == 2) {
    #pragma clang loop unroll(disable)
    for (int kb = kb_b; kb < kb_e; ++kb) {
      const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo,     kb, expert, 0, 0}, w_scales));
      const float s_hi = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales));
      acc = q4_kblock_128_swz(x_in, w_fp8, x_row, expert, n0, kb << 7, s_lo, s_hi, acc, zero_f);
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int kb = kb_b; kb < kb_e; ++kb) {
      const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo,     kb, expert, 0, 0}, w_scales));
      const float s_hi = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales));
      acc = q4_kblock_128_lin(x_in, w_fp8, x_row, expert, n0, kb << 7, s_lo, s_hi, acc, zero_f);
    }
  }
  return acc;
}

static inline void emit_route(tensor route_weight,
                              tensor out,
                              int r,
                              int out_row,
                              int tok,
                              int n0,
                              int use_router_w,
                              int accum_out,
                              int r_out_m,
                              float256 acc) {
  if (accum_out != 0) {
    const float rw = (use_router_w != 0)
                         ? s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_weight))
                         : 1.0f;
    g_acc_lo_ev[tok] = v_f32_mac_b(acc.v1, rw, g_acc_lo_ev[tok], 0);
    g_acc_lo_od[tok] = v_f32_mac_b(acc.v2, rw, g_acc_lo_od[tok], 0);
    g_acc_hi_ev[tok] = v_f32_mac_b(acc.v3, rw, g_acc_hi_ev[tok], 0);
    g_acc_hi_od[tok] = v_f32_mac_b(acc.v4, rw, g_acc_hi_od[tok], 0);
    return;
  }
  if (out_row < 0 || out_row >= r_out_m) {
    return;
  }
  if (use_router_w != 0) {
    const float rw = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_weight));
    acc.v1 = acc.v1 * rw;
    acc.v2 = acc.v2 * rw;
    acc.v3 = acc.v3 * rw;
    acc.v4 = acc.v4 * rw;
  }
  v_bf16_st_tnsr((int5){n0,       out_row, 0, 0, 0}, out,
                 convert_float128_to_bfloat128((float128){acc.v1, acc.v2}, SW_RHNE), 0);
  v_bf16_st_tnsr((int5){n0 + 128, out_row, 0, 0, 0}, out,
                 convert_float128_to_bfloat128((float128){acc.v3, acc.v4}, SW_RHNE), 0);
}

static inline void flush_accum(tensor out, int n0, int num_tokens, int r_out_m) {
  const int tmax = s_i32_min(num_tokens, r_out_m);
  #pragma clang loop unroll(disable)
  for (int t = 0; t < tmax; ++t) {
    v_bf16_st_tnsr((int5){n0,       t, 0, 0, 0}, out,
                   convert_float128_to_bfloat128((float128){g_acc_lo_ev[t], g_acc_lo_od[t]}, SW_RHNE), 0);
    v_bf16_st_tnsr((int5){n0 + 128, t, 0, 0, 0}, out,
                   convert_float128_to_bfloat128((float128){g_acc_hi_ev[t], g_acc_hi_od[t]}, SW_RHNE), 0);
  }
}

static inline void run_dedup_owner(tensor x_in,
                                   tensor w_fp8,
                                   tensor w_scales,
                                   tensor route_expert,
                                   tensor route_tok,
                                   tensor route_weight,
                                   tensor out,
                                   struct q4_prmoe_cfg cfg,
                                   int num_tokens,
                                   int num_routes,
                                   int x_per_route,
                                   int use_router_w,
                                   int nt,
                                   int r_first,
                                   int expert,
                                   int ks,
                                   int kb_b,
                                   int kb_e,
                                   float64 zero_f) {
  #pragma clang loop unroll(disable)
  for (int rp = 0; rp < r_first; ++rp) {
    if (s_i32_ld_g(gen_addr((int5){rp, 0, 0, 0, 0}, route_expert)) == expert) {
      return;
    }
  }
  const int n0 = nt << 8;
  const int nb_lo = nt << 1;
  const int out_base = ks * num_routes;
  int r_cur = r_first;
  #pragma clang loop unroll(disable)
  while (r_cur < cfg.eff_routes) {
    int r0 = -1, xr0 = 0;
    int r1 = -1, xr1 = 0;
    #pragma clang loop unroll(disable)
    for (; r_cur < cfg.eff_routes; ++r_cur) {
      if (s_i32_ld_g(gen_addr((int5){r_cur, 0, 0, 0, 0}, route_expert)) != expert) {
        continue;
      }
      const int tk = s_i32_ld_g(gen_addr((int5){r_cur, 0, 0, 0, 0}, route_tok));
      const int xr = (x_per_route != 0) ? r_cur : tk;
      if (tk < 0 || tk >= num_tokens || xr < 0 || xr >= cfg.x_r_max) {
        continue;
      }
      if (r0 < 0) {
        r0 = r_cur;
        xr0 = xr;
      } else {
        r1 = r_cur;
        xr1 = xr;
        ++r_cur;
        break;
      }
    }
    if (r0 < 0) break;
    if (r1 >= 0) {
      struct q4_acc_pair ap;
      ap.a0 = (float256){zero_f, zero_f, zero_f, zero_f};
      ap.a1 = (float256){zero_f, zero_f, zero_f, zero_f};
      #pragma clang loop unroll(disable)
      for (int kb = kb_b; kb < kb_e; ++kb) {
        const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo,     kb, expert, 0, 0}, w_scales));
        const float s_hi = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales));
        ap = q4_kblock_128_x2(x_in, w_fp8, xr0, xr1, expert, n0, kb << 7,
                              s_lo, s_hi, cfg.base_mode, ap, zero_f);
      }
      emit_route(route_weight, out, r0, out_base + r0, 0, n0, use_router_w, 0, cfg.r_out_m, ap.a0);
      emit_route(route_weight, out, r1, out_base + r1, 0, n0, use_router_w, 0, cfg.r_out_m, ap.a1);
    } else {
      const float256 a0 = route_gemv_tile(x_in, w_fp8, w_scales, xr0, expert,
                                          nt, kb_b, kb_e, cfg.base_mode, zero_f);
      emit_route(route_weight, out, r0, out_base + r0, 0, n0, use_router_w, 0, cfg.r_out_m, a0);
    }
  }
}

static inline void process_nt_tile(tensor x_in,
                                   tensor w_fp8,
                                   tensor w_scales,
                                   tensor route_expert,
                                   tensor route_tok,
                                   tensor route_weight,
                                   tensor out,
                                   struct q4_prmoe_cfg cfg,
                                   int num_routes,
                                   int num_tokens,
                                   int x_per_route,
                                   int use_router_w,
                                   int accum_out,
                                   int nt,
                                   int r_b,
                                   int r_e,
                                   int ks,
                                   float64 zero_f) {
  const int n0 = nt << 8;
  const int kb_b = k_split_start(cfg.k_blocks, cfg.k_split, ks);
  const int kb_e = (cfg.k_split <= 1) ? cfg.k_blocks : k_split_start(cfg.k_blocks, cfg.k_split, ks + 1);
  if (accum_out != 0) {
    #pragma clang loop unroll(disable)
    for (int t = 0; t < num_tokens; ++t) {
      g_acc_lo_ev[t] = zero_f;
      g_acc_lo_od[t] = zero_f;
      g_acc_hi_ev[t] = zero_f;
      g_acc_hi_od[t] = zero_f;
    }
  }
  const int out_base = ks * num_routes;
  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    const int expert = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_expert));
    if (expert < 0 || expert >= cfg.num_exp) continue;
    if (cfg.dedup != 0) {
      run_dedup_owner(x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out,
                      cfg, num_tokens, num_routes, x_per_route, use_router_w,
                      nt, r, expert, ks, kb_b, kb_e, zero_f);
      continue;
    }
    const int tok = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_tok));
    const int x_row = (x_per_route != 0) ? r : tok;
    if (tok < 0 || tok >= num_tokens || x_row < 0 || x_row >= cfg.x_r_max) continue;
    const float256 acc = route_gemv_tile(x_in, w_fp8, w_scales, x_row, expert,
                                         nt, kb_b, kb_e, cfg.base_mode, zero_f);
    emit_route(route_weight, out, r, out_base + r, tok, n0,
               use_router_w, accum_out, cfg.r_out_m, acc);
  }
  if (accum_out != 0) {
    flush_accum(out, n0, num_tokens, cfg.r_out_m);
  }
}

void main(tensor x_in,
          tensor w_fp8,
          tensor w_scales,
          tensor route_expert,
          tensor route_tok,
          tensor route_weight,
          tensor out,
          int num_routes,
          int num_tokens,
          int x_per_route,
          int use_router_w,
          int accum_out,
          int layout_mode) {
  const struct q4_prmoe_cfg cfg = validate_shapes(
      x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out,
      num_routes, num_tokens, use_router_w, accum_out, layout_mode);
  if (cfg.valid == 0) return;
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nt_b = s_i32_max(beg[0], 0);
  const int nt_e = s_i32_min(end[0], cfg.N >> 8);
  const int r_b = (accum_out == 0) ? s_i32_max(beg[1], 0) : 0;
  const int r_e = (accum_out == 0) ? s_i32_min(end[1], cfg.eff_routes) : cfg.eff_routes;
  const int ks_b = (cfg.k_split > 1) ? s_i32_max(beg[2], 0) : 0;
  const int ks_e = (cfg.k_split > 1) ? s_i32_min(end[2], cfg.k_split) : 1;
  if (nt_b >= nt_e || r_b >= r_e || ks_b >= ks_e) return;
  if ((accum_out != 0 && beg[1] > 0) || (cfg.k_split == 1 && beg[2] > 0)) return;
  const float64 zero_f = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int ks = ks_b; ks < ks_e; ++ks) {
    #pragma clang loop unroll(disable)
    for (int nt = nt_b; nt < nt_e; ++nt) {
      process_nt_tile(x_in, w_fp8, w_scales, route_expert, route_tok, route_weight, out,
                      cfg, num_routes, num_tokens, x_per_route, use_router_w, accum_out,
                      nt, r_b, r_e, ks, zero_f);
    }
  }
}
