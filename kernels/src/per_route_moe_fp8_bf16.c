// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Low-Batch (B=1..8) Per-Route FP8 MoE GEMV
// (`O_COOKBOOK_PER_ROUTE_MOE_1202`).
//
// Bypasses heavy grouped-GEMM padding/dispatch overhead at low decode batch B in [1..8]
// (num_routes = B * top_k) by partitioning work in 2D across ALL 24 TPCs:
//   - dim 0 = 256-column output tile `nt in [0, ceil(N / 256))`
//   - dim 1 = route index `r in [0, num_routes)` when `accum_out == 0` (e.g. Qwen4 W_gate/W_up
//             N=512 has only 2 N-tiles, so splitting dim1 lights up all 24 TPCs at C=1..16!).
//             When `accum_out != 0` (`down_proj`), each TPC runs all routes `[0, num_routes)`
//             for its disjoint N-tile (zero cross-TPC write races); any extra dim1 slice
//             with `offset[1] > 0` returns early immediately for safety.
//
// Supported FP8 formats (`fp8_fmt` SRF; any value outside {0, 1} returns early immediately):
//   - fp8_fmt == 0 (`OCP_E4M3FN`):
//       Exact IEEE/OCP float8_e4m3fn weights (bias 7, 0x7F/0xFF NaN only, NO Inf, finite
//       magnitudes up to 448.0 including [256..448]!) with BF16 activations.
//       Packed 32-bit `s_u32_ld_g` loads 2x BF16 activations per scalar load with
//       1-iteration-ahead `xpair` prefetch (gated on actual descriptor row stride,
//       dim0 stride <= 1, and 4B base-address alignment; misaligned inputs fall back
//       cleanly to scalar `s_bf16_ld_g`). Decoded via exact zero-rounding 128-lane
//       `e4m3fn_to_bf16` and accumulated in FP32 via `v_bf16_mac_acc32_b`. Full 256-col
//       tiles use ONE 256B `v_u8_ld_tnsr_b` cache-line fetch per K step!
//   - fp8_fmt == 1 (`GAUDI2_IEEE_143`):
//       Native Gaudi 2 hardware `fp8_143` (bias 7, max 240.0) weights AND activations.
//       Packed 32-bit `s_u32_ld_g` loads 4x FP8 activations per scalar load with
//       1-iteration-ahead `xquad` prefetch (gated on quad row stride, dim0 stride <= 1,
//       and 4B base-address alignment), accumulated across 256 output columns via native
//       `v_f8_mac_acc32_b`!
//
// Block-scale, layout & descriptor contracts (internal vet P1-1, P1-5..P1-8, P2-7..P2-9):
//   - WEIGHT LAYOUT (P1-8): expects `N`-FASTEST transposed tensors:
//       * `w_fp8`    : [N, K, E] (dim0 = N fastest, dim1 = K, dim2 = E)
//       * `w_scales` : [ceil(N/128), ceil(K/128), E] (dim0 = N/128 fastest)
//     HF/PyTorch checkpoints store `[E, N, K]` (K fastest) and must undergo a one-time
//     transpose at weight-load time before invoking this kernel.
//   - `small_vlm = 0` REQUIRED on the Direct-SCAL descriptor (`16 KiB` static VLM sits
//     exactly at the 16 KiB small-VLM cap; legal because ZERO SFU/LUTs are emitted).
//   - `l0cd = 0` recommended on scalar-loaded tensors (`x_in`, `w_scales`, `route_*`)
//     to keep scalar L0 caching enabled and avoid Gate-3 throughput collapse (P2-9).
//   - `x_in` base address should be 4-byte aligned (with even BF16 / quad FP8 row stride)
//     to hit the fast packed `s_u32_ld_g` path; misaligned descriptors safely run scalar tail.
//   - ZERO hot-loop scalar scale thrashing: `w_scales` dims are validated ONCE at entry
//     (P2-7), and each per-[128, 128] FP32 block scale is loaded once per K=128 tile.
//   - `num_routes` is clamped at entry against `route_expert`, `route_tok`, and (when
//     `use_router_w || accum_out`) `route_weight` dim0 (P1-5).
//   - Optional router-weight multiply-accumulate (`accum_out` mode for `down_proj`):
//       * accum_out == 0: writes `out[:, r]` (optionally scaled by `route_weight[r]`).
//       * accum_out == 1: keeps per-token FP32 accumulators in VLM for B <= 16 (zero BF16
//         intermediate rounding across all top_k experts and zero RMW traffic!), storing
//         `out[:, tok]` ONCE at the end of all routes.
//       * accum_out == 2: same as 1, initialized from existing `out[:, tok]` (residual add).
//   - Strictly < 64 KiB .text, ZERO SFU LUTs (`lookup_1c/2c == 0`, `calc_fp_special == 0`,
//     `.tpc_metadata[4] == 0`), ZERO `.rodata`, ZERO `SW_LANE_k`, explicit `(cnt, 0, SW_L0CS)`
//     on loads and `(cnt, 0, 0)` on stores (never `SW_L0CS` on stores, which aliases `SW_PACK_DT`).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c per_route_moe_fp8_bf16.c -o per_route_moe_fp8_bf16.o
//
// Tensor 0 (x_in):         BF16 [K, R_x] (fp8_fmt==0) OR U8/FP8 [K, R_x] (fp8_fmt==1), 4B-aligned base
// Tensor 1 (w_fp8):        U8/FP8 [N, K, E] (N-fastest transposed; dim0=N, dim1=K, dim2=E)
// Tensor 2 (w_scales):     FP32 [ceil(N/128), ceil(K/128), E] (N/128-fastest transposed block scales)
// Tensor 3 (route_expert): INT32 [num_routes] (expert id in [0..E-1], < 0 skips route)
// Tensor 4 (route_tok):    INT32 [num_routes] (token id in [0..B-1])
// Tensor 5 (route_weight): FP32 [num_routes] (router gate weight)
// Tensor 6 (out):          BF16 [N, R_out] (R_out = num_routes if accum_out==0 else B)
// SRF 0 (num_routes):      int    number of active routes (B * top_k; clamped to route tensor dims)
// SRF 1 (num_tokens):      int    batch size B (1..8 target; guarded to <= 16 when accum_out!=0)
// SRF 2 (fp8_fmt):         int    0 = OCP_E4M3FN (+BF16 x_in), 1 = GAUDI2_IEEE_143 (+FP8 x_in)
// SRF 3 (x_per_route):     int    0 = x_in[:, route_tok[r]], non-zero = x_in[:, r] (down_proj)
// SRF 4 (use_router_w):    int    0 = unscaled (when accum_out==0), non-zero = mul route_weight[r]
// SRF 5 (accum_out):       int    0 = per-route store, 1 = FP32 zero-init accum, 2 = FP32 add accum
// SRF 6 (x_scale):         float  global activation dequant scale for fp8_fmt==1 (1.0f if unscaled)
//
// Index space:
//   dim 0 = 256-column output tile index `nt in [0, ceil(N / 256))`
//   dim 1 = route index `r in [0, num_routes)` (active when accum_out == 0; when accum_out != 0,
//           set size[1]=1, offset[1]=0 — offset[1] > 0 returns early to keep accumulation race-free).

#define PRMOE_MAX_B_FAST 16

// Up to 16 tokens * 4 float64 vectors (256 cols in even/odd layout) = 16 KiB static VLM.
static __local__ float64 g_tok_acc_lo_ev[PRMOE_MAX_B_FAST];
static __local__ float64 g_tok_acc_lo_od[PRMOE_MAX_B_FAST];
static __local__ float64 g_tok_acc_hi_ev[PRMOE_MAX_B_FAST];
static __local__ float64 g_tok_acc_hi_od[PRMOE_MAX_B_FAST];

// Exact zero-rounding 128-lane decode: OCP FP8 E4M3FN (bias 7, 0x7F/0xFF NaN, max 448) -> BF16.
static inline bfloat128 prmoe_e4m3fn_to_bf16(ushort128 b) {
  const ushort128 s = (b & (unsigned short)0x80u) << (unsigned short)8u;
  const ushort128 e = (b >> (unsigned short)3u) & (unsigned short)0x0Fu;
  const ushort128 m = b & (unsigned short)0x07u;

  ushort128 bits = s |
                   ((e + (unsigned short)120u) << (unsigned short)7u) |
                   (m << (unsigned short)4u);

  // Exact BF16 bit encodings for E4M3FN subnormals (e == 0): m * 2^-9, m in 0..7.
  const ushort128 sub =
      v_u16_sel_eq_u16_b(m, (unsigned short)0u, (unsigned short)0x0000u,
      v_u16_sel_eq_u16_b(m, (unsigned short)1u, (unsigned short)0x3B00u,
      v_u16_sel_eq_u16_b(m, (unsigned short)2u, (unsigned short)0x3B80u,
      v_u16_sel_eq_u16_b(m, (unsigned short)3u, (unsigned short)0x3BC0u,
      v_u16_sel_eq_u16_b(m, (unsigned short)4u, (unsigned short)0x3C00u,
      v_u16_sel_eq_u16_b(m, (unsigned short)5u, (unsigned short)0x3C20u,
      v_u16_sel_eq_u16_b(m, (unsigned short)6u, (unsigned short)0x3C40u,
                                                (unsigned short)0x3C60u)))))));

  bits = v_u16_sel_eq_u16_b(e, (unsigned short)0u, s | sub, bits);
  bits = v_u16_sel_eq_u16_b(
      b & (unsigned short)0x7Fu, (unsigned short)0x7Fu, (unsigned short)0x7FC0u, bits);
  return (bfloat128)bits;
}

static inline void prmoe_store_bf16_chunk(tensor out,
                                          int col0,
                                          int row,
                                          int valid_n,
                                          float128 acc_eo) {
  if (valid_n <= 0) {
    return;
  }
  // `acc_eo` matches `v_bf16_mac_acc32_b` / `v_convert_bf16_to_f32_all_b` even/odd lane order.
  const bfloat128 obf = convert_float128_to_bfloat128(acc_eo, SW_RHNE);
  if (valid_n >= 128) {
    v_bf16_st_tnsr((int5){col0, row, 0, 0, 0}, out, obf, 0);
  } else {
    v_bf16_st_tnsr_partial((int5){col0, row, 0, 0, 0}, out, obf, (char)(valid_n - 1), 0, 0);
  }
}

static inline float128 prmoe_load_bf16_chunk_eo(tensor out,
                                                int col0,
                                                int row,
                                                int valid_n,
                                                float64 zero_f) {
  if (valid_n <= 0) {
    return (float128){zero_f, zero_f};
  }
  const bfloat128 raw =
      (valid_n >= 128)
          ? v_bf16_ld_tnsr_b((int5){col0, row, 0, 0, 0}, out, SW_L0CS)
          : v_bf16_ld_tnsr_partial_b((int5){col0, row, 0, 0, 0}, out, (char)(valid_n - 1), 0, SW_L0CS);
  return v_convert_bf16_to_f32_all_b(raw);
}

// Accumulate one K=128 block for OCP_E4M3FN across n0..n0+valid_n-1 (up to 256 cols).
// Returns updated {acc_lo.v1, acc_lo.v2, acc_hi.v1, acc_hi.v2} by value (pure VRF, 0 spills).
static inline float256 prmoe_ocp_kblock(tensor x_in,
                                        tensor w_fp8,
                                        int x_row,
                                        int expert,
                                        int n0,
                                        int n_lo,
                                        int n_hi,
                                        int k0,
                                        int k_end,
                                        int k_even_aligned,
                                        float s_lo,
                                        float s_hi,
                                        float256 acc,
                                        float64 zero_f) {
  float128 t_lo = {zero_f, zero_f};
  float128 t_hi = {zero_f, zero_f};
  const int is_full256 = (n_lo == 128 && n_hi == 128) ? 1 : 0;

  int k = k0;
  if (k_even_aligned != 0 && k + 1 < k_end) {
    // Packed 32-bit `s_u32_ld_g` loads 2x BF16 activations per scalar load with
    // 1-iteration-ahead `xpair` prefetch to hide scalar load latency behind MACs!
    unsigned int xpair = s_u32_ld_g(gen_addr((int5){k, x_row, 0, 0, 0}, x_in));
    #pragma clang loop unroll(disable)
    for (; k + 1 < k_end; k += 2) {
      const unsigned int xcur = xpair;
      if (k + 3 < k_end) {
        xpair = s_u32_ld_g(gen_addr((int5){k + 2, x_row, 0, 0, 0}, x_in));
      }
      const bfloat128 xv0 = (bfloat128)(ushort128)(unsigned short)(xcur & 0xFFFFu);
      const bfloat128 xv1 = (bfloat128)(ushort128)(unsigned short)(xcur >> 16u);

      if (is_full256 != 0) {
        // Single 256B full cache-line HBM load covering both 128-col blocks!
        const uchar256 raw0 = v_u8_ld_tnsr_b((int5){n0, k, expert, 0, 0}, w_fp8, SW_L0CS);
        const ushort256 u0  = convert_uchar256_to_ushort256(raw0, SW_LINEAR);
        t_lo = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u0.v1), xv0, t_lo);
        t_hi = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u0.v2), xv0, t_hi);

        const uchar256 raw1 = v_u8_ld_tnsr_b((int5){n0, k + 1, expert, 0, 0}, w_fp8, SW_L0CS);
        const ushort256 u1  = convert_uchar256_to_ushort256(raw1, SW_LINEAR);
        t_lo = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u1.v1), xv1, t_lo);
        t_hi = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u1.v2), xv1, t_hi);
      } else {
        const uchar256 r0l = v_u8_ld_tnsr_partial_b(
            (int5){n0, k, expert, 0, 0}, w_fp8, (char)(n_lo - 1), 0, SW_L0CS);
        t_lo = v_bf16_mac_acc32_b(
            prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(r0l, SW_LINEAR).v1), xv0, t_lo);
        const uchar256 r1l = v_u8_ld_tnsr_partial_b(
            (int5){n0, k + 1, expert, 0, 0}, w_fp8, (char)(n_lo - 1), 0, SW_L0CS);
        t_lo = v_bf16_mac_acc32_b(
            prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(r1l, SW_LINEAR).v1), xv1, t_lo);
        if (n_hi > 0) {
          const uchar256 r0h = v_u8_ld_tnsr_partial_b(
              (int5){n0 + 128, k, expert, 0, 0}, w_fp8, (char)(n_hi - 1), 0, SW_L0CS);
          t_hi = v_bf16_mac_acc32_b(
              prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(r0h, SW_LINEAR).v1), xv0, t_hi);
          const uchar256 r1h = v_u8_ld_tnsr_partial_b(
              (int5){n0 + 128, k + 1, expert, 0, 0}, w_fp8, (char)(n_hi - 1), 0, SW_L0CS);
          t_hi = v_bf16_mac_acc32_b(
              prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(r1h, SW_LINEAR).v1), xv1, t_hi);
        }
      }
    }
  }

  // Scalar tail (odd K or unaligned row stride).
  #pragma clang loop unroll(disable)
  for (; k < k_end; ++k) {
    const bf16 xs = s_bf16_ld_g(gen_addr((int5){k, x_row, 0, 0, 0}, x_in));
    const bfloat128 xv = (bfloat128)xs;
    if (is_full256 != 0) {
      const uchar256 raw = v_u8_ld_tnsr_b((int5){n0, k, expert, 0, 0}, w_fp8, SW_L0CS);
      const ushort256 u  = convert_uchar256_to_ushort256(raw, SW_LINEAR);
      t_lo = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u.v1), xv, t_lo);
      t_hi = v_bf16_mac_acc32_b(prmoe_e4m3fn_to_bf16(u.v2), xv, t_hi);
    } else {
      const uchar256 rl = v_u8_ld_tnsr_partial_b(
          (int5){n0, k, expert, 0, 0}, w_fp8, (char)(n_lo - 1), 0, SW_L0CS);
      t_lo = v_bf16_mac_acc32_b(
          prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(rl, SW_LINEAR).v1), xv, t_lo);
      if (n_hi > 0) {
        const uchar256 rh = v_u8_ld_tnsr_partial_b(
            (int5){n0 + 128, k, expert, 0, 0}, w_fp8, (char)(n_hi - 1), 0, SW_L0CS);
        t_hi = v_bf16_mac_acc32_b(
            prmoe_e4m3fn_to_bf16(convert_uchar256_to_ushort256(rh, SW_LINEAR).v1), xv, t_hi);
      }
    }
  }

  // Apply per-[128, 128] FP32 block scale ONCE per K=128 tile!
  acc.v1 = v_f32_mac_b(t_lo.v1, s_lo, acc.v1, 0);
  acc.v2 = v_f32_mac_b(t_lo.v2, s_lo, acc.v2, 0);
  if (n_hi > 0) {
    acc.v3 = v_f32_mac_b(t_hi.v1, s_hi, acc.v3, 0);
    acc.v4 = v_f32_mac_b(t_hi.v2, s_hi, acc.v4, 0);
  }
  return acc;
}

// Reorder native `v_f8_mac_acc32_b` 4-way interleaved float256 (v1=4i+0, v2=4i+1,
// v3=4i+2, v4=4i+3) into {lo_ev, lo_od, hi_ev, hi_od} matching `prmoe_store_bf16_chunk`.
// Note: each 32-bit slot i in [0..31] maps to cols [0..127] (s_lo), and i in [32..63]
// maps to cols [128..255] (s_hi).
static inline float256 prmoe_f8_acc_to_eo(float256 f256, uchar256 zip_idx) {
  // v1 = [c0, c4, c8, ..., c252], v3 = [c2, c6, c10, ..., c254] -> zip gives ALL even cols!
  // v2 = [c1, c5, c9, ..., c253], v4 = [c3, c7, c11, ..., c255] -> zip gives ALL odd  cols!
  const float64 v1_g1 = v_f32_mov_group_b(
      f256.v1, 0xFFFFFFFFu,
      SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      f256.v1);
  const float64 v3_g0 = v_f32_mov_group_b(
      f256.v3, 0xFFFFFFFFu,
      SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      f256.v3);
  float64 ev_lo_m = v_f32_mov_dual_group_all_b(f256.v1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  ev_lo_m         = v_f32_mov_dual_group_all_b(v1_g1,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), ev_lo_m);
  ev_lo_m         = v_f32_mov_dual_group_all_b(v3_g0,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), ev_lo_m);
  ev_lo_m         = v_f32_mov_dual_group_all_b(f256.v3, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), ev_lo_m);
  float64 ev_hi_m = v_f32_mov_dual_group_all_b(f256.v1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  ev_hi_m         = v_f32_mov_dual_group_all_b(v1_g1,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), ev_hi_m);
  ev_hi_m         = v_f32_mov_dual_group_all_b(v3_g0,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), ev_hi_m);
  ev_hi_m         = v_f32_mov_dual_group_all_b(f256.v3, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), ev_hi_m);

  const float64 v2_g1 = v_f32_mov_group_b(
      f256.v2, 0xFFFFFFFFu,
      SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      f256.v2);
  const float64 v4_g0 = v_f32_mov_group_b(
      f256.v4, 0xFFFFFFFFu,
      SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
      f256.v4);
  float64 od_lo_m = v_f32_mov_dual_group_all_b(f256.v2, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  od_lo_m         = v_f32_mov_dual_group_all_b(v2_g1,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), od_lo_m);
  od_lo_m         = v_f32_mov_dual_group_all_b(v4_g0,   0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), od_lo_m);
  od_lo_m         = v_f32_mov_dual_group_all_b(f256.v4, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), od_lo_m);
  float64 od_hi_m = v_f32_mov_dual_group_all_b(f256.v2, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  od_hi_m         = v_f32_mov_dual_group_all_b(v2_g1,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), od_hi_m);
  od_hi_m         = v_f32_mov_dual_group_all_b(v4_g0,   0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), od_hi_m);
  od_hi_m         = v_f32_mov_dual_group_all_b(f256.v4, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), od_hi_m);

  return (float256){
      v_f32_shuffle_b(ev_lo_m, zip_idx, 0, ev_lo_m),
      v_f32_shuffle_b(od_lo_m, zip_idx, 0, od_lo_m),
      v_f32_shuffle_b(ev_hi_m, zip_idx, 0, ev_hi_m),
      v_f32_shuffle_b(od_hi_m, zip_idx, 0, od_hi_m),
  };
}

// Accumulate full 256-col K=128 block via native Gaudi 2 `v_f8_mac_acc32_b`
// with packed 32-bit `s_u32_ld_g` loading 4x FP8 activations per scalar load!
static inline float256 prmoe_g2f8_kblock_full256(tensor x_in,
                                                 tensor w_fp8,
                                                 int x_row,
                                                 int expert,
                                                 int n0,
                                                 int k0,
                                                 int k_end,
                                                 int k_quad_aligned,
                                                 float64 blk_scale_v,
                                                 float256 acc,
                                                 float64 zero_f) {
  float256 t = {zero_f, zero_f, zero_f, zero_f};
  int k = k0;

  if (k_quad_aligned != 0 && k + 3 < k_end) {
    // 1-iteration-ahead `xquad` prefetch hides scalar load latency behind 4x FP8 MACs!
    unsigned int x4 = s_u32_ld_g(gen_addr((int5){k, x_row, 0, 0, 0}, x_in));
    #pragma clang loop unroll(disable)
    for (; k + 3 < k_end; k += 4) {
      const unsigned int xcur = x4;
      if (k + 7 < k_end) {
        x4 = s_u32_ld_g(gen_addr((int5){k + 4, x_row, 0, 0, 0}, x_in));
      }
      const minifloat256 xv0 = (minifloat256)(uchar256)(unsigned char)(xcur & 0xFFu);
      const minifloat256 xv1 = (minifloat256)(uchar256)(unsigned char)((xcur >> 8u) & 0xFFu);
      const minifloat256 xv2 = (minifloat256)(uchar256)(unsigned char)((xcur >> 16u) & 0xFFu);
      const minifloat256 xv3 = (minifloat256)(uchar256)(unsigned char)(xcur >> 24u);

      const minifloat256 w0 = v_f8_ld_tnsr_b((int5){n0, k,     expert, 0, 0}, w_fp8, SW_L0CS);
      const minifloat256 w1 = v_f8_ld_tnsr_b((int5){n0, k + 1, expert, 0, 0}, w_fp8, SW_L0CS);
      const minifloat256 w2 = v_f8_ld_tnsr_b((int5){n0, k + 2, expert, 0, 0}, w_fp8, SW_L0CS);
      const minifloat256 w3 = v_f8_ld_tnsr_b((int5){n0, k + 3, expert, 0, 0}, w_fp8, SW_L0CS);

      t = v_f8_mac_acc32_b(w0, xv0, t, 0);
      t = v_f8_mac_acc32_b(w1, xv1, t, 0);
      t = v_f8_mac_acc32_b(w2, xv2, t, 0);
      t = v_f8_mac_acc32_b(w3, xv3, t, 0);
    }
  }

  #pragma clang loop unroll(disable)
  for (; k < k_end; ++k) {
    const unsigned char xb = s_u8_ld_g(gen_addr((int5){k, x_row, 0, 0, 0}, x_in));
    const minifloat256 xv  = (minifloat256)(uchar256)xb;
    const minifloat256 wk  = v_f8_ld_tnsr_b((int5){n0, k, expert, 0, 0}, w_fp8, SW_L0CS);
    t = v_f8_mac_acc32_b(wk, xv, t, 0);
  }

  acc.v1 = v_f32_mac_b(t.v1, blk_scale_v, acc.v1, 0);
  acc.v2 = v_f32_mac_b(t.v2, blk_scale_v, acc.v2, 0);
  acc.v3 = v_f32_mac_b(t.v3, blk_scale_v, acc.v3, 0);
  acc.v4 = v_f32_mac_b(t.v4, blk_scale_v, acc.v4, 0);
  return acc;
}

// Tail (< 256 cols) path for native Gaudi 2 `fp8_143` using safe cnt in [0..127].
static inline float256 prmoe_g2f8_kblock_tail(tensor x_in,
                                              tensor w_fp8,
                                              int x_row,
                                              int expert,
                                              int n0,
                                              int n_lo,
                                              int n_hi,
                                              int k0,
                                              int k_end,
                                              float s_lo,
                                              float s_hi,
                                              float256 acc,
                                              float64 zero_f) {
  float128 t_lo = {zero_f, zero_f};
  float128 t_hi = {zero_f, zero_f};

  #pragma clang loop unroll(disable)
  for (int k = k0; k < k_end; ++k) {
    const unsigned char xb = s_u8_ld_g(gen_addr((int5){k, x_row, 0, 0, 0}, x_in));
    const minifloat256 xm  = (minifloat256)(uchar256)xb;
    const bfloat128 xbf    = v_convert_f8_to_bf16_b(xm);

    const minifloat256 wl = v_f8_ld_tnsr_partial_b(
        (int5){n0, k, expert, 0, 0}, w_fp8, (char)(n_lo - 1), 0,
        SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
    t_lo = v_bf16_mac_acc32_b(v_convert_f8_to_bf16_b(wl), xbf, t_lo);

    if (n_hi > 0) {
      const minifloat256 wh = v_f8_ld_tnsr_partial_b(
          (int5){n0 + 128, k, expert, 0, 0}, w_fp8, (char)(n_hi - 1), 0,
          SW_L0CS | SW_UNPACK | SW_UNPCK_8_TO_16, 0, 1);
      t_hi = v_bf16_mac_acc32_b(v_convert_f8_to_bf16_b(wh), xbf, t_hi);
    }
  }

  acc.v1 = v_f32_mac_b(t_lo.v1, s_lo, acc.v1, 0);
  acc.v2 = v_f32_mac_b(t_lo.v2, s_lo, acc.v2, 0);
  if (n_hi > 0) {
    acc.v3 = v_f32_mac_b(t_hi.v1, s_hi, acc.v3, 0);
    acc.v4 = v_f32_mac_b(t_hi.v2, s_hi, acc.v4, 0);
  }
  return acc;
}

// Shared per-route output write / FP32-accum helper (zero redundant live predicates).
static inline void prmoe_emit_route(tensor route_weight,
                                    tensor out,
                                    int r,
                                    int tok,
                                    int n0,
                                    int n_lo,
                                    int n_hi,
                                    int r_out_max,
                                    int use_router_w,
                                    int accum_out,
                                    float256 acc) {
  if (accum_out != 0) {
    const float rw = (use_router_w != 0)
                         ? s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_weight))
                         : 1.0f;
    g_tok_acc_lo_ev[tok] = v_f32_mac_b(acc.v1, rw, g_tok_acc_lo_ev[tok], 0);
    g_tok_acc_lo_od[tok] = v_f32_mac_b(acc.v2, rw, g_tok_acc_lo_od[tok], 0);
    if (n_hi > 0) {
      g_tok_acc_hi_ev[tok] = v_f32_mac_b(acc.v3, rw, g_tok_acc_hi_ev[tok], 0);
      g_tok_acc_hi_od[tok] = v_f32_mac_b(acc.v4, rw, g_tok_acc_hi_od[tok], 0);
    }
  } else if (r < r_out_max) {
    if (use_router_w != 0) {
      const float rw = s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_weight));
      acc.v1 = acc.v1 * rw;
      acc.v2 = acc.v2 * rw;
      acc.v3 = acc.v3 * rw;
      acc.v4 = acc.v4 * rw;
    }
    prmoe_store_bf16_chunk(out, n0, r, n_lo, (float128){acc.v1, acc.v2});
    prmoe_store_bf16_chunk(out, n0 + 128, r, n_hi, (float128){acc.v3, acc.v4});
  }
}

static inline void prmoe_init_accum(tensor out,
                                    int n0,
                                    int n_lo,
                                    int n_hi,
                                    int num_tokens,
                                    int r_out_max,
                                    int accum_out,
                                    float64 zero_f) {
  if (accum_out == 0) {
    return;
  }
  #pragma clang loop unroll(disable)
  for (int t = 0; t < num_tokens; ++t) {
    if (accum_out == 2 && t < r_out_max) {
      const float128 p_lo = prmoe_load_bf16_chunk_eo(out, n0, t, n_lo, zero_f);
      const float128 p_hi = prmoe_load_bf16_chunk_eo(out, n0 + 128, t, n_hi, zero_f);
      g_tok_acc_lo_ev[t] = p_lo.v1;
      g_tok_acc_lo_od[t] = p_lo.v2;
      g_tok_acc_hi_ev[t] = p_hi.v1;
      g_tok_acc_hi_od[t] = p_hi.v2;
    } else {
      g_tok_acc_lo_ev[t] = zero_f;
      g_tok_acc_lo_od[t] = zero_f;
      g_tok_acc_hi_ev[t] = zero_f;
      g_tok_acc_hi_od[t] = zero_f;
    }
  }
}

static inline void prmoe_flush_accum(tensor out,
                                     int n0,
                                     int n_lo,
                                     int n_hi,
                                     int num_tokens,
                                     int r_out_max,
                                     int accum_out) {
  if (accum_out != 0) {
    const int t_lim = s_i32_min(num_tokens, r_out_max);
    #pragma clang loop unroll(disable)
    for (int t = 0; t < t_lim; ++t) {
      prmoe_store_bf16_chunk(
          out, n0, t, n_lo, (float128){g_tok_acc_lo_ev[t], g_tok_acc_lo_od[t]});
      prmoe_store_bf16_chunk(
          out, n0 + 128, t, n_hi, (float128){g_tok_acc_hi_ev[t], g_tok_acc_hi_od[t]});
    }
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
          int fp8_fmt,
          int x_per_route,
          int use_router_w,
          int accum_out,
          float x_scale) {
  const int N       = (int)get_dim_size(w_fp8, 0);
  const int K       = (int)get_dim_size(w_fp8, 1);
  const int num_exp = (int)get_dim_size(w_fp8, 2);

  if (N <= 0 || K <= 0 || num_exp <= 0 || num_routes <= 0 || num_tokens <= 0) {
    return;
  }
  // Reject unsupported fp8_fmt explicitly (P2-8).
  if (fp8_fmt != 0 && fp8_fmt != 1) {
    return;
  }
  if (accum_out != 0 && num_tokens > PRMOE_MAX_B_FAST) {
    return;
  }
  if ((int)get_dim_size(x_in, 0) < K || (int)get_dim_size(out, 0) < N) {
    return;
  }

  // Validate per-[128, 128] block scale tensor shape once at entry (P2-7).
  const int n_blocks_128 = (N + 127) >> 7;
  const int k_blocks     = (K + 127) >> 7;
  if ((int)get_dim_size(w_scales, 0) < n_blocks_128 ||
      (int)get_dim_size(w_scales, 1) < k_blocks ||
      (int)get_dim_size(w_scales, 2) < num_exp) {
    return;
  }

  // Clamp num_routes to actual route descriptor sizes so scalar ld_g never over-reads (P1-5).
  int max_routes = s_i32_min((int)get_dim_size(route_expert, 0),
                             (int)get_dim_size(route_tok, 0));
  if (use_router_w != 0 || accum_out != 0) {
    max_routes = s_i32_min(max_routes, (int)get_dim_size(route_weight, 0));
  }
  const int eff_routes = s_i32_min(num_routes, max_routes);
  if (eff_routes <= 0) {
    return;
  }

  const int5 begin   = get_index_space_offset();
  const int5 end     = begin + get_index_space_size();
  const int nt_begin = s_i32_max(begin[0], 0);
  const int nt_end   = s_i32_min(end[0], (N + 255) >> 8);
  if (nt_begin >= nt_end) {
    return;
  }

  // 2D index space (P1-7): split routes over dim1 when accum_out == 0 to light up all 24 TPCs
  // on narrow-N layers (e.g. Qwen4 W_gate/W_up N=512). Keep full [0, eff_routes) when
  // accum_out != 0 and return early on offset[1] > 0 so accidental 2D launches cannot race!
  int r_begin = 0;
  int r_end   = eff_routes;
  if (accum_out == 0) {
    r_begin = s_i32_max(begin[1], 0);
    r_end   = s_i32_min(end[1], eff_routes);
    if (r_begin >= r_end) {
      return;
    }
  } else if (begin[1] > 0) {
    return;
  }

  const float64 zero_f = (float64)0.0f;

  // Split fp8_fmt == 1 (native Gaudi 2 fp8_143) vs 0 (OCP E4M3FN) at top level so
  // predicate/scalar register pressure stays well under Gaudi 2's 16 %SP registers!
  if (fp8_fmt == 1) {
    const uint64 lid      = read_lane_id_4b_b();
    const uchar256 zip_id = (uchar256)((0x80u | ((lid & 1u) << 5u) | ((lid & 15u) >> 1u)) * 0x01010101u);
    // Guard packed 4-byte s_u32_ld_g on dense dim0 stride (== 1, rejecting broadcast 0),
    // quad-aligned row stride, and 4B base alignment (P1-6, NIT-1, NIT-5).
    const int x_quad_ok = (get_dim_stride(x_in, 0) == 1u &&
                           (get_dim_stride(x_in, 1) & 3u) == 0u &&
                           (get_tensor_base_addr_low(x_in) & 3u) == 0u)
                              ? 1
                              : 0;
    #pragma clang loop unroll(disable)
    for (int nt = nt_begin; nt < nt_end; ++nt) {
      const int n0      = nt << 8;
      const int valid_n = s_i32_min(256, N - n0);
      const int n_lo    = s_i32_min(128, valid_n);
      const int n_hi    = (valid_n > 128) ? (valid_n - 128) : 0;
      const int nb_lo   = nt << 1;
      const int r_out_m = (int)get_dim_size(out, 1);
      prmoe_init_accum(out, n0, n_lo, n_hi, num_tokens, r_out_m, accum_out, zero_f);

      #pragma clang loop unroll(disable)
      for (int r = r_begin; r < r_end; ++r) {
        const int expert = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_expert));
        const int tok    = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_tok));
        const int x_row  = (x_per_route != 0) ? r : tok;
        if (expert < 0 || expert >= num_exp || tok < 0 || tok >= num_tokens ||
            x_row < 0 || x_row >= (int)get_dim_size(x_in, 1)) {
          continue;
        }
        float256 acc = {zero_f, zero_f, zero_f, zero_f};
        if (n_hi == 128) {
          #pragma clang loop unroll(disable)
          for (int kb = 0; kb < k_blocks; ++kb) {
            const int k0 = kb << 7;
            const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo, kb, expert, 0, 0}, w_scales)) * x_scale;
            const float s_hi = s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales)) * x_scale;
            const float64 sv = v_f32_sel_less_u32_b(lid, 32u, (float64)s_lo, (float64)s_hi);
            acc = prmoe_g2f8_kblock_full256(
                x_in, w_fp8, x_row, expert, n0, k0, s_i32_min(K, k0 + 128), x_quad_ok, sv, acc, zero_f);
          }
          acc = prmoe_f8_acc_to_eo(acc, zip_id);
        } else {
          #pragma clang loop unroll(disable)
          for (int kb = 0; kb < k_blocks; ++kb) {
            const int k0 = kb << 7;
            const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo, kb, expert, 0, 0}, w_scales)) * x_scale;
            const float s_hi =
                (n_hi > 0)
                    ? s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales)) * x_scale
                    : x_scale;
            acc = prmoe_g2f8_kblock_tail(
                x_in, w_fp8, x_row, expert, n0, n_lo, n_hi, k0, s_i32_min(K, k0 + 128), s_lo, s_hi, acc, zero_f);
          }
        }
        prmoe_emit_route(route_weight, out, r, tok, n0, n_lo, n_hi, r_out_m,
                         use_router_w, accum_out, acc);
      }
      prmoe_flush_accum(out, n0, n_lo, n_hi, num_tokens, r_out_m, accum_out);
    }
    return;
  }

  // Default path: fp8_fmt == 0 (exact OCP E4M3FN incl. [256..448], BF16 activations).
  // Guard packed 2x BF16 s_u32_ld_g once outside loops (P1-6, NIT-1, NIT-5).
  const int x_pair_ok = (get_dim_stride(x_in, 0) == 1u &&
                         (get_dim_stride(x_in, 1) & 1u) == 0u &&
                         (get_tensor_base_addr_low(x_in) & 3u) == 0u)
                            ? 1
                            : 0;
  #pragma clang loop unroll(disable)
  for (int nt = nt_begin; nt < nt_end; ++nt) {
    const int n0      = nt << 8;
    const int valid_n = s_i32_min(256, N - n0);
    const int n_lo    = s_i32_min(128, valid_n);
    const int n_hi    = (valid_n > 128) ? (valid_n - 128) : 0;
    const int nb_lo   = nt << 1;
    const int r_out_m = (int)get_dim_size(out, 1);
    prmoe_init_accum(out, n0, n_lo, n_hi, num_tokens, r_out_m, accum_out, zero_f);

    #pragma clang loop unroll(disable)
    for (int r = r_begin; r < r_end; ++r) {
      const int expert = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_expert));
      const int tok    = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, route_tok));
      const int x_row  = (x_per_route != 0) ? r : tok;
      if (expert < 0 || expert >= num_exp || tok < 0 || tok >= num_tokens ||
          x_row < 0 || x_row >= (int)get_dim_size(x_in, 1)) {
        continue;
      }
      float256 acc = {zero_f, zero_f, zero_f, zero_f};
      #pragma clang loop unroll(disable)
      for (int kb = 0; kb < k_blocks; ++kb) {
        const int k0 = kb << 7;
        const float s_lo = s_f32_ld_g(gen_addr((int5){nb_lo, kb, expert, 0, 0}, w_scales));
        const float s_hi =
            (n_hi > 0)
                ? s_f32_ld_g(gen_addr((int5){nb_lo + 1, kb, expert, 0, 0}, w_scales))
                : 1.0f;
        acc = prmoe_ocp_kblock(x_in, w_fp8, x_row, expert, n0, n_lo, n_hi,
                               k0, s_i32_min(K, k0 + 128), x_pair_ok, s_lo, s_hi, acc, zero_f);
      }
      prmoe_emit_route(route_weight, out, r, tok, n0, n_lo, n_hi, r_out_m,
                       use_router_w, accum_out, acc);
    }
    prmoe_flush_accum(out, n0, n_lo, n_hi, num_tokens, r_out_m, accum_out);
  }
}
