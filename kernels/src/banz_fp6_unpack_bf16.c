// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Aligned 4+2 Split-Plane 6-Bit Weight Unpack Kernel
// (`kernels/src/banz_fp6_unpack_bf16.c`, 24 TPCs -> 48 MiB SRAM -> MME).
//
// Full FP8_143 remains default across Banz F1; this opt-in kernel unpacks aligned
// 6-bit (64-level = 4x of 4-bit) weights with ~22-25% HBM savings (~17-19 GiB/card
// freed on GLM-5.3 TP4) straight into N-fastest `[N, K, G_exp]` SRAM tiles for
// zero-transpose (`trans_b=0`) MME consumption.
//
// Aligned 4-bit + 2-bit split-plane layout (100% full 256B cache-line SW_L0CS loads,
// ZERO half-line 128B loads, ZERO `.rodata`!, 1-cycle intra-32B-group E3M2 LUT):
//   For each 6-bit code `c(n, k, e) in [0..63]` (`N % 256 == 0`, `K % 128 == 0`):
//     - `in_lo4` UINT8 `[N, K/2, E]` (0.50 B/elem):
//         `lo4[n, p, e] = (c(n, 2*p, e) & 0x0F) | ((c(n, 2*p + 1, e) & 0x0F) << 4)`
//     - `in_hi2` UINT8 `[N, K/4, E]` (0.25 B/elem):
//         `h_r = (c(n, 4*q + r, e) >> 4) & 0x03` for `r in {0, 1, 2, 3}`
//         `hi2[n, q, e] = h_0 | (h_1 << 2) | (h_2 << 4) | (h_3 << 6)`
//   Total payload = 0.75 B/elem (3x 256B lines per 1,024 weights vs 4x for FP8).
//   With 2D `[128, 128]` FP32 scales: 0.75024 B/elem (-25.0% vs FP8).
//   With 1D `[1, 128]` per-K-block FP32 scales: 0.78125 B/elem (-21.9% vs FP8).
//
// Supported encodings (SRF 0 `mode`; outside [0..3] safely returns no-op):
//   - mode 0: `FP6_E3M2 -> BF16`    (OCP MXFP6 E3M2, bias 3, max 28.0, all 64 finite,
//                                    scaled by per-128 block FP32 scale -> BF16 MME;
//                                    note: Gaudi 2 HW cvt.bf16.f8 canonicalizes -0.0 -> +0.0)
//   - mode 1: `INT6_SYM -> BF16`    (two's-complement signed 6-bit [-32..+31],
//                                    scaled by per-128 block FP32 scale -> BF16 MME)
//   - mode 2: `FP6_E3M2 -> FP8_143` (unscaled 0-ULP BIT-EXACT into Gaudi 2 fp8_143 ->
//                                    native 865 TFLOPS Split-K=128 FP8 MME + Mode 2!)
//   - mode 3: `INT6_SYM -> FP8_143` (unscaled IEEE RHNE into Gaudi 2 fp8_143 ->
//                                    native Split-K=128 FP8 MME + Mode 2!)
//
// Mathematical property: ALL 64 OCP FP6_E3M2 values (`0`, subnormals `0.0625..0.1875`,
// normals `0.25..28.0`, both signs) are 100% BIT-EXACT in Gaudi 2 IEEE `fp8_143`
// (bias 7, max 240.0). Because `|mag| = 32` exactly fills one 32-byte TPC vector
// group (`256 = 8 x 32`), a SINGLE strictly intra-group `v_u8_shuffle_b` maps all
// 256 magnitudes -> `fp8_143` in 1 VPU instruction (zero `.rodata`, zero cross-group)!
//
// Flags (SRF 4 `flags`):
//   - bit 0 (`1`, FP6_FLAG_FAST_BF16) : fast BF16 scale multiply (`bf16(w) * bf16(s)`);
//                                       default 0 = single-rounded FP32 -> BF16 SW_RHNE
//   - bit 1 (`2`, FP6_FLAG_CONTIG_E)  : contiguous expert range `[dim2_arg, dim2_arg + G)`
//                                       (for dense 2D weights set `E=1, G=1, dim2_arg=0, flags|=2`)
//   - bit 2 (`4`, FP6_FLAG_SCALE_1D_K): per-N per-128-K-block FP32 scales `[N, K/128, E]`
//                                       instead of 2D `[N/128, K/128, E]` (modes 0, 1)
//   - bit 3 (`8`, FP6_FLAG_SWZ_HALF)  : optional offline even/odd split-halves within each
//                                       256-col tile (`packed[2*j] = col[j]`,
//                                       `packed[2*j+1] = col[j+128]`), eliminating all
//                                       `unpack.i8` + `mov_dg` ops on BF16 fast outputs
//                                       (modes 0, 1 with FP6_FLAG_FAST_BF16; fails closed
//                                       no-op otherwise to prevent silent lane mismatch).
//
// Tensors:
//   t0 (in_lo4)    : UINT8   [N, K/2, E]
//   t1 (in_hi2)    : UINT8   [N, K/4, E]
//   t2 (in_scales) : FP32    [N/128, K/128, E] or [N, K/128, E] (dummy allowed for modes 2, 3)
//   t3 (out_sram)  : BF16    [N, K, G_exp] (modes 0, 1) or FP8_143 [N, K, G_exp] (modes 2, 3)
//   t4 (exp_ids)   : INT32   [G_exp] (ignored when FP6_FLAG_CONTIG_E is set)
//
// Grid (index space):
//   dim0 = N / 256, dim1 = K / 128, dim2 = G_exp.
//
// Direct-SCAL hardware gates:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c banz_fp6_unpack_bf16.c -o banz_fp6_unpack_bf16.o
//   `.text < 32,768 B`, `.rodata == 0 B`, `.tpc_metadata[4] == 0x00` (small_vlm=0),
//   0 SFU LUTs, 0 SW_L0CS on stores, 0 variable-stride LOOPs, 0 VRF spills.

#include "../common/tpc_math_safe.h"

#define FP6_MODE_E3M2_TO_BF16 0
#define FP6_MODE_INT6_TO_BF16 1
#define FP6_MODE_E3M2_TO_FP8  2
#define FP6_MODE_INT6_TO_FP8  3

#define FP6_FLAG_FAST_BF16    (1 << 0)
#define FP6_FLAG_CONTIG_E     (1 << 1)
#define FP6_FLAG_SCALE_1D_K   (1 << 2)
#define FP6_FLAG_SWZ_HALF     (1 << 3)

// Build 32-entry OCP FP6_E3M2 magnitude [0..31] -> Gaudi 2 IEEE fp8_143 LUT replicated
// identically across all 8 independent 32-byte groups of `uchar256` (zero `.rodata`!).
static inline uchar256 fp6_build_e3m2_mag_lut(const uchar256 lid) {
  const uchar256 m    = lid & (unsigned char)31u;
  const uchar256 norm = (m << (unsigned char)1u) + (unsigned char)0x20u;
  uchar256 lut = v_u8_sel_eq_u8_b(m, (unsigned char)3u, (unsigned char)0x24u, norm);
  lut = v_u8_sel_eq_u8_b(m, (unsigned char)2u, (unsigned char)0x20u, lut);
  lut = v_u8_sel_eq_u8_b(m, (unsigned char)1u, (unsigned char)0x18u, lut);
  lut = v_u8_sel_eq_u8_b(m, (unsigned char)0u, (unsigned char)0x00u, lut);
  return lut;
}

// 1-instruction strictly intra-32B-group FP6_E3M2 -> Gaudi 2 fp8_143 lookup (0 ULP!).
// `gbit_en = (lid & 32u) | 0x80u` forces bit 5 = own 32B group inside each 64B DG.
static inline minifloat256 fp6_e3m2_to_fp8_lut(const uchar256 c,
                                               const uchar256 e3m2_lut,
                                               const uchar256 gbit_en) {
  const uchar256 idx  = (c & (unsigned char)0x1Fu) | gbit_en;
  const uchar256 mag8 = v_u8_shuffle_b(e3m2_lut, idx, 0, e3m2_lut);
  const uchar256 sgn8 = (c & (unsigned char)0x20u) << (unsigned char)2u;
  return (minifloat256)(mag8 | sgn8);
}

// Bit-exact 256-lane two's-complement INT6 ([-32..+31]) -> BF16 pair (linear or split-halves).
static inline bfloat256 fp6_int6_to_bf16(const uchar256 c, const int swz_half) {
  const char256 si = ((char256)(c << (unsigned char)2u)) >> (char)2;
  return swz_half ? v_convert_i8_to_bf16_all_b(si, 0)
                  : convert_char256_to_bfloat256(si, SW_LINEAR);
}

// IEEE RHNE 256-lane INT6 ([-32..+31]) -> Gaudi 2 IEEE fp8_143 (exact for [-16..+16] and evens).
static inline minifloat256 fp6_int6_to_fp8(const uchar256 c) {
  const char256 si = ((char256)(c << (unsigned char)2u)) >> (char)2;
  return convert_bfloat256_to_minifloat256(
      v_convert_i8_to_bf16_all_b(si, 0), SW_RHNE | SW_CLIP_FP);
}

static inline bfloat256 fp6_decode_row_bf16(const uchar256 c,
                                            const uchar256 e3m2_lut,
                                            const uchar256 gbit_en,
                                            const int is_int6,
                                            const int swz_half) {
  if (is_int6) {
    return fp6_int6_to_bf16(c, swz_half);
  }
  const minifloat256 mf = fp6_e3m2_to_fp8_lut(c, e3m2_lut, gbit_en);
  return swz_half ? v_convert_f8_to_bf16_all_b(mf, 0)
                  : convert_minifloat256_to_bfloat256(mf, SW_LINEAR);
}

// Unpack 4 rows (1,024 weights) from (L0, L1, H) full-256B aligned cache lines.
#define FP6_UNPACK_4ROWS(L0, L1, H, C0, C1, C2, C3)                                 \
  const uchar256 C0 = ((L0) & (unsigned char)0x0Fu) |                               \
                      (((H) << (unsigned char)4u) & (unsigned char)0x30u);          \
  const uchar256 C1 = ((L0) >> (unsigned char)4u) |                                 \
                      (((H) << (unsigned char)2u) & (unsigned char)0x30u);          \
  const uchar256 C2 = ((L1) & (unsigned char)0x0Fu) |                               \
                      ((H) & (unsigned char)0x30u);                                 \
  const uchar256 C3 = ((L1) >> (unsigned char)4u) |                                 \
                      (((H) >> (unsigned char)2u) & (unsigned char)0x30u)

#define FP6_EMIT_2ROWS_BF16_FAST(CA, CB, LUT, GB, IS_I6, SWZ, BS0, BS1, OUT_T, SP0, SP1) \
  do {                                                                                    \
    const bfloat256 _xa = fp6_decode_row_bf16((CA), (LUT), (GB), (IS_I6), (SWZ));         \
    const bfloat256 _xb = fp6_decode_row_bf16((CB), (LUT), (GB), (IS_I6), (SWZ));         \
    const bfloat128 _a0 = v_bf16_mul_b(_xa.v1, (BS0));                                    \
    const bfloat128 _a1 = v_bf16_mul_b(_xa.v2, (BS1));                                    \
    const bfloat128 _b0 = v_bf16_mul_b(_xb.v1, (BS0));                                    \
    const bfloat128 _b1 = v_bf16_mul_b(_xb.v2, (BS1));                                    \
    v_bf16_st_tnsr((SP0), (OUT_T), _a0, 0); (SP0)[1] += 1;                                \
    v_bf16_st_tnsr((SP1), (OUT_T), _a1, 0); (SP1)[1] += 1;                                \
    v_bf16_st_tnsr((SP0), (OUT_T), _b0, 0); (SP0)[1] += 1;                                \
    v_bf16_st_tnsr((SP1), (OUT_T), _b1, 0); (SP1)[1] += 1;                                \
  } while (0)

#define FP6_STORE_ROW_BF16_F32(C_VEC, LUT, GB, IS_I6, SWZ, SA0, SA1, SB0, SB1, OUT_T, SP0, SP1) \
  do {                                                                                           \
    const bfloat256 _x  = fp6_decode_row_bf16((C_VEC), (LUT), (GB), (IS_I6), (SWZ));             \
    const float128 _f0  = convert_bfloat128_to_float128(_x.v1, SW_LINEAR);                       \
    const float128 _f1  = convert_bfloat128_to_float128(_x.v2, SW_LINEAR);                       \
    const bfloat128 _o0 = convert_float128_to_bfloat128(                                         \
        (float128){_f0.v1 * (SA0), _f0.v2 * (SA1)}, SW_LINEAR | SW_RHNE);                        \
    const bfloat128 _o1 = convert_float128_to_bfloat128(                                         \
        (float128){_f1.v1 * (SB0), _f1.v2 * (SB1)}, SW_LINEAR | SW_RHNE);                        \
    v_bf16_st_tnsr((SP0), (OUT_T), _o0, 0); (SP0)[1] += 1;                                       \
    v_bf16_st_tnsr((SP1), (OUT_T), _o1, 0); (SP1)[1] += 1;                                       \
  } while (0)

static inline void fp6_run_tile_bf16_fast(tensor in_lo4,
                                          tensor in_hi2,
                                          tensor out_sram,
                                          int col0,
                                          int r0,
                                          int e,
                                          int g,
                                          bfloat128 bs0,
                                          bfloat128 bs1,
                                          uchar256 e3m2_lut,
                                          uchar256 gbit_en,
                                          int is_int6,
                                          int swz_half) {
  int5 p4  = (int5){col0, r0 >> 1, e, 0, 0};
  int5 p2  = (int5){col0, r0 >> 2, e, 0, 0};
  int5 sp0 = (int5){col0, r0, g, 0, 0};
  int5 sp1 = (int5){col0 + 128, r0, g, 0, 0};

  uchar256 l0 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
  uchar256 l1 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
  uchar256 h  = v_u8_ld_tnsr_b(p2, in_hi2, SW_L0CS); p2[1] += 1;

  #pragma clang loop unroll(disable)
  for (int q = 0; q < 31; ++q) {
    const uchar256 nl0 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 nl1 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 nh  = v_u8_ld_tnsr_b(p2, in_hi2, SW_L0CS); p2[1] += 1;
    FP6_UNPACK_4ROWS(l0, l1, h, c0, c1, c2, c3);
    FP6_EMIT_2ROWS_BF16_FAST(c0, c1, e3m2_lut, gbit_en, is_int6, swz_half, bs0, bs1, out_sram, sp0, sp1);
    FP6_EMIT_2ROWS_BF16_FAST(c2, c3, e3m2_lut, gbit_en, is_int6, swz_half, bs0, bs1, out_sram, sp0, sp1);
    l0 = nl0;
    l1 = nl1;
    h  = nh;
  }
  FP6_UNPACK_4ROWS(l0, l1, h, d0, d1, d2, d3);
  FP6_EMIT_2ROWS_BF16_FAST(d0, d1, e3m2_lut, gbit_en, is_int6, swz_half, bs0, bs1, out_sram, sp0, sp1);
  FP6_EMIT_2ROWS_BF16_FAST(d2, d3, e3m2_lut, gbit_en, is_int6, swz_half, bs0, bs1, out_sram, sp0, sp1);
}

static inline void fp6_run_tile_bf16_f32(tensor in_lo4,
                                         tensor in_hi2,
                                         tensor out_sram,
                                         int col0,
                                         int r0,
                                         int e,
                                         int g,
                                         float64 sa0,
                                         float64 sa1,
                                         float64 sb0,
                                         float64 sb1,
                                         uchar256 e3m2_lut,
                                         uchar256 gbit_en,
                                         int is_int6,
                                         int swz_half) {
  int5 p4  = (int5){col0, r0 >> 1, e, 0, 0};
  int5 p2  = (int5){col0, r0 >> 2, e, 0, 0};
  int5 sp0 = (int5){col0, r0, g, 0, 0};
  int5 sp1 = (int5){col0 + 128, r0, g, 0, 0};

  #pragma clang loop unroll(disable)
  for (int q = 0; q < 32; ++q) {
    const uchar256 l0 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 l1 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 h  = v_u8_ld_tnsr_b(p2, in_hi2, SW_L0CS); p2[1] += 1;
    FP6_UNPACK_4ROWS(l0, l1, h, c0, c1, c2, c3);
    FP6_STORE_ROW_BF16_F32(c0, e3m2_lut, gbit_en, is_int6, swz_half, sa0, sa1, sb0, sb1, out_sram, sp0, sp1);
    FP6_STORE_ROW_BF16_F32(c1, e3m2_lut, gbit_en, is_int6, swz_half, sa0, sa1, sb0, sb1, out_sram, sp0, sp1);
    FP6_STORE_ROW_BF16_F32(c2, e3m2_lut, gbit_en, is_int6, swz_half, sa0, sa1, sb0, sb1, out_sram, sp0, sp1);
    FP6_STORE_ROW_BF16_F32(c3, e3m2_lut, gbit_en, is_int6, swz_half, sa0, sa1, sb0, sb1, out_sram, sp0, sp1);
  }
}

static inline void fp6_run_tile_fp8(tensor in_lo4,
                                    tensor in_hi2,
                                    tensor out_sram,
                                    int col0,
                                    int r0,
                                    int e,
                                    int g,
                                    uchar256 e3m2_lut,
                                    uchar256 gbit_en,
                                    int is_int6) {
  int5 p4 = (int5){col0, r0 >> 1, e, 0, 0};
  int5 p2 = (int5){col0, r0 >> 2, e, 0, 0};
  int5 sp = (int5){col0, r0, g, 0, 0};

  uchar256 l0 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
  uchar256 l1 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
  uchar256 h  = v_u8_ld_tnsr_b(p2, in_hi2, SW_L0CS); p2[1] += 1;

  #pragma clang loop unroll(disable)
  for (int q = 0; q < 31; ++q) {
    const uchar256 nl0 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 nl1 = v_u8_ld_tnsr_b(p4, in_lo4, SW_L0CS); p4[1] += 1;
    const uchar256 nh  = v_u8_ld_tnsr_b(p2, in_hi2, SW_L0CS); p2[1] += 1;
    FP6_UNPACK_4ROWS(l0, l1, h, c0, c1, c2, c3);
    if (is_int6) {
      const minifloat256 m0 = fp6_int6_to_fp8(c0);
      const minifloat256 m1 = fp6_int6_to_fp8(c1);
      const minifloat256 m2 = fp6_int6_to_fp8(c2);
      const minifloat256 m3 = fp6_int6_to_fp8(c3);
      v_f8_st_tnsr(sp, out_sram, m0, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m1, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m2, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m3, 0); sp[1] += 1;
    } else {
      const minifloat256 m0 = fp6_e3m2_to_fp8_lut(c0, e3m2_lut, gbit_en);
      const minifloat256 m1 = fp6_e3m2_to_fp8_lut(c1, e3m2_lut, gbit_en);
      const minifloat256 m2 = fp6_e3m2_to_fp8_lut(c2, e3m2_lut, gbit_en);
      const minifloat256 m3 = fp6_e3m2_to_fp8_lut(c3, e3m2_lut, gbit_en);
      v_f8_st_tnsr(sp, out_sram, m0, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m1, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m2, 0); sp[1] += 1;
      v_f8_st_tnsr(sp, out_sram, m3, 0); sp[1] += 1;
    }
    l0 = nl0;
    l1 = nl1;
    h  = nh;
  }
  FP6_UNPACK_4ROWS(l0, l1, h, d0, d1, d2, d3);
  if (is_int6) {
    v_f8_st_tnsr(sp, out_sram, fp6_int6_to_fp8(d0), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_int6_to_fp8(d1), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_int6_to_fp8(d2), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_int6_to_fp8(d3), 0); sp[1] += 1;
  } else {
    v_f8_st_tnsr(sp, out_sram, fp6_e3m2_to_fp8_lut(d0, e3m2_lut, gbit_en), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_e3m2_to_fp8_lut(d1, e3m2_lut, gbit_en), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_e3m2_to_fp8_lut(d2, e3m2_lut, gbit_en), 0); sp[1] += 1;
    v_f8_st_tnsr(sp, out_sram, fp6_e3m2_to_fp8_lut(d3, e3m2_lut, gbit_en), 0); sp[1] += 1;
  }
}

void main(tensor in_lo4,
          tensor in_hi2,
          tensor in_scales,
          tensor out_sram,
          tensor exp_ids,
          int mode,
          int n_dim,
          int k_dim,
          int dim2_arg,
          int flags) {
  if (mode < FP6_MODE_E3M2_TO_BF16 || mode > FP6_MODE_INT6_TO_FP8) {
    return;
  }
  if (n_dim <= 0 || (n_dim & 255) != 0 || k_dim <= 0 || (k_dim & 127) != 0) {
    return;
  }

  const int n_tiles  = n_dim >> 8;
  const int k_blks   = k_dim >> 7;
  const int out_fp8  = (mode == FP6_MODE_E3M2_TO_FP8 || mode == FP6_MODE_INT6_TO_FP8);
  const int is_int6  = (mode == FP6_MODE_INT6_TO_BF16 || mode == FP6_MODE_INT6_TO_FP8);
  const int fast_bf  = (flags & FP6_FLAG_FAST_BF16) != 0;
  const int contig_e = (flags & FP6_FLAG_CONTIG_E) != 0;
  const int sc_1d_k  = (flags & FP6_FLAG_SCALE_1D_K) != 0;
  const int swz_half = (flags & FP6_FLAG_SWZ_HALF) != 0;
  if (swz_half && (out_fp8 || !fast_bf)) {
    return;
  }

  const int num_e = (int)get_dim_size(in_lo4, 2);
  const int dst_g = (int)get_dim_size(out_sram, 2);
  if (num_e <= 0 || dst_g <= 0 ||
      (int)get_dim_size(in_lo4, 0) < n_dim || (int)get_dim_size(in_lo4, 1) < (k_dim >> 1) ||
      (int)get_dim_size(in_hi2, 0) < n_dim || (int)get_dim_size(in_hi2, 1) < (k_dim >> 2) ||
      (int)get_dim_size(in_hi2, 2) < num_e ||
      (int)get_dim_size(out_sram, 0) < n_dim || (int)get_dim_size(out_sram, 1) < k_dim) {
    return;
  }
  if (!out_fp8) {
    const int req_sc_d0 = sc_1d_k ? n_dim : (n_dim >> 7);
    if ((int)get_dim_size(in_scales, 0) < req_sc_d0 ||
        (int)get_dim_size(in_scales, 1) < k_blks ||
        (int)get_dim_size(in_scales, 2) < num_e) {
      return;
    }
  }

  const int g_lim = contig_e
                        ? dst_g
                        : s_i32_min(dim2_arg, s_i32_min(dst_g, (int)get_dim_size(exp_ids, 0)));
  const int base_e = contig_e ? dim2_arg : 0;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int nt_beg = s_i32_max(beg[0], 0);
  const int nt_end = s_i32_min(end[0], n_tiles);
  const int kb_beg = s_i32_max(beg[1], 0);
  const int kb_end = s_i32_min(end[1], k_blks);
  const int g_beg  = s_i32_max(beg[2], 0);
  const int g_end  = s_i32_min(end[2], g_lim);
  if (nt_beg >= nt_end || kb_beg >= kb_end || g_beg >= g_end) {
    return;
  }

  const uchar256 lid      = read_lane_id_1b_b();
  const uchar256 gbit_en  = (lid & (unsigned char)32u) | (unsigned char)0x80u;
  const uchar256 e3m2_lut = fp6_build_e3m2_mag_lut(lid);

  #pragma clang loop unroll(disable)
  for (int g = g_beg; g < g_end; ++g) {
    const int e = contig_e ? (base_e + g)
                           : s_i32_ld_g(gen_addr((int5){g, 0, 0, 0, 0}, exp_ids));
    if (e < 0 || e >= num_e) {
      continue;
    }
    #pragma clang loop unroll(disable)
    for (int kb = kb_beg; kb < kb_end; ++kb) {
      const int r0 = kb << 7;
      #pragma clang loop unroll(disable)
      for (int nt = nt_beg; nt < nt_end; ++nt) {
        const int col0 = nt << 8;
        if (out_fp8) {
          if (is_int6) {
            fp6_run_tile_fp8(in_lo4, in_hi2, out_sram, col0, r0, e, g, e3m2_lut, gbit_en, 1);
          } else {
            fp6_run_tile_fp8(in_lo4, in_hi2, out_sram, col0, r0, e, g, e3m2_lut, gbit_en, 0);
          }
        } else {
          float64 sa0, sa1, sb0, sb1;
          if (sc_1d_k) {
            sa0 = v_f32_ld_tnsr_b((int5){col0,       kb, e, 0, 0}, in_scales, 0);
            sa1 = v_f32_ld_tnsr_b((int5){col0 + 64,  kb, e, 0, 0}, in_scales, 0);
            sb0 = v_f32_ld_tnsr_b((int5){col0 + 128, kb, e, 0, 0}, in_scales, 0);
            sb1 = v_f32_ld_tnsr_b((int5){col0 + 192, kb, e, 0, 0}, in_scales, 0);
          } else {
            const int nb0 = nt << 1;
            const float s0 = s_f32_ld_g(gen_addr((int5){nb0,     kb, e, 0, 0}, in_scales));
            const float s1 = s_f32_ld_g(gen_addr((int5){nb0 + 1, kb, e, 0, 0}, in_scales));
            sa0 = (float64)s0;
            sa1 = (float64)s0;
            sb0 = (float64)s1;
            sb1 = (float64)s1;
          }
          if (fast_bf) {
            const bfloat128 bs0 =
                convert_float128_to_bfloat128((float128){sa0, sa1}, SW_LINEAR | SW_RHNE);
            const bfloat128 bs1 =
                convert_float128_to_bfloat128((float128){sb0, sb1}, SW_LINEAR | SW_RHNE);
            if (swz_half) {
              if (is_int6) {
                fp6_run_tile_bf16_fast(in_lo4, in_hi2, out_sram, col0, r0, e, g, bs0, bs1, e3m2_lut, gbit_en, 1, 1);
              } else {
                fp6_run_tile_bf16_fast(in_lo4, in_hi2, out_sram, col0, r0, e, g, bs0, bs1, e3m2_lut, gbit_en, 0, 1);
              }
            } else {
              if (is_int6) {
                fp6_run_tile_bf16_fast(in_lo4, in_hi2, out_sram, col0, r0, e, g, bs0, bs1, e3m2_lut, gbit_en, 1, 0);
              } else {
                fp6_run_tile_bf16_fast(in_lo4, in_hi2, out_sram, col0, r0, e, g, bs0, bs1, e3m2_lut, gbit_en, 0, 0);
              }
            }
          } else {
            if (is_int6) {
              fp6_run_tile_bf16_f32(in_lo4, in_hi2, out_sram, col0, r0, e, g, sa0, sa1, sb0, sb1, e3m2_lut, gbit_en, 1, 0);
            } else {
              fp6_run_tile_bf16_f32(in_lo4, in_hi2, out_sram, col0, r0, e, g, sa0, sa1, sb0, sb1, e3m2_lut, gbit_en, 0, 0);
            }
          }
        }
      }
    }
  }
}
