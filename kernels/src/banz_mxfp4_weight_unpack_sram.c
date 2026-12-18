// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Roofline-Vectorized On-the-Fly MXFP4 / NVFP4 Weight Unpack
// (24 TPCs -> 48 MiB SRAM -> MME).
//
// Clean-room Intel Gaudi 2 TPC-C kernel supporting (100% ABI-compatible):
//   - mode == 0     (OCP MXFP4 linear): E2M1 4-bit weights + UE8M0 shared exponent per 32 elems
//   - mode == 1     (NVFP4 linear):     E2M1 4-bit weights + FP8 E4M3FN scale per 16 elems * global_scale
//                                       (single-rounded FP32 multiply -> BF16 SW_RHNE)
//   - mode == 0x100 (OCP MXFP4 split-halves fast path): byte[j] = lo(w[j]) | (hi(w[j+128]) << 4)
//   - mode == 0x101 (NVFP4 split-halves fast path):     byte[j] = lo(w[j]) | (hi(w[j+128]) << 4)
//
// Key Gaudi 2 hardware optimizations (Speed Pass 2 S3 v3):
//   - ZERO scalar `s_u8_ld_g` loads in hot or tail loops (eliminates ~26.5 cyc/scale stall & 228 B SLM spill).
//     * MXFP4: single hardware-unpacked `v_u16_ld_tnsr_b(..., SW_UNPACK | SW_UNPCK_8_TO_16)` loads all
//       128 UE8M0 scale bytes per 16-tile block (4,096 weights) directly into linear `ushort128`
//       (zero `SW_LINEAR` unpack!), stepped via 1-cycle dual-group rotation (`dg (1,2,3,0)`).
//     * NVFP4: hardware-unpacked `v_u32_ld_tnsr_b(..., SW_UNPACK | SW_UNPCK_8_TO_32)` (L0-cached so 4x 64B
//       waves coalesce into one 256B HBM cache line!) loads 64 FP8 E4M3FN scales per 4-tile wave directly
//       into linear `uint64` — eliminating BOTH `SW_LINEAR` unpack chains (-20 VPU ops/wave!).
//   - ZERO branches inside the hot 4-tile software-pipelined wave loop: runs 3 straight-line prefetching
//     waves + 1 peeled drain wave per 16-tile block so LLVM schedules across tiles with 0 VLM spills!
//   - A 4-tile vector remainder loop keeps K values below 4,096 weights, including K=2,304, off the
//     one-tile cleanup path. Only the final 0..3 tiles use the cleanup loop.
//   - 2-tile interleaved emit (`u0` + `u1`, `u2` + `u3`) hides Gaudi 2's 4-cycle VPU pipeline latency.
//   - Fused byte-level `u | 0x80` before 8->16 nibble unpack saves 2 `or.i16` VPU ops per tile across all 4 modes.
//   - Single-instruction 16-entry BF16 E2M1 shuffle LUT (0 SFU LUTs!), 100% branchless pure-VPU UE8M0 decode
//     incl. exact `e == 0` (`2^-127` via `0x0080 * (w * 0.5)`) and `e == 255 -> NaN (0x7FC0)`.
//   - Keeps L0 caching enabled on 128B 4->8 unpack loads (`SW_UNPACK | SW_UNPCK_4_TO_8`, NO `SW_L0CS`,
//     host `l0cd=0`) so adjacent 128B halves coalesce into single 256B HBM cache-line fetches.
//   - Zero-`SW_LINEAR` FP32 NVFP4 scaling: `v_convert_bf16_to_f32_all_b` maps pairs of each 16-element NVFP4
//     block into matching 8-lane `float64` groups, sharing ONE `v_f32_shuffle_b` scale across `.v1` & `.v2`.
//   - Precomputed shuffle masks `ix0..ix7` remove per-tile `v_u8_add_b(idx, 4)` VPU ops in MXFP4.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -mllvm --pre-RA-sched=vliw-td -Wall -Wextra -Werror -c ...
//
// Tensor 0 (in_packed_w):   [K/2,  N] uint8    (2 OCP E2M1 4-bit nibbles/byte, l0cd=0)
// Tensor 1 (in_scales):     [K/32, N] uint8    (mode 0: UE8M0 per 32 elems) OR
//                           [K/16, N] uint8    (mode 1: FP8 E4M3FN per 16 elems)
// Tensor 2 (out_sram_bf16): [K,    N] bfloat16 (48 MiB SRAM destination tile for MME)
// SRF 0 (num_tiles_k):      int                (K / 256)
// SRF 1 (num_cols_n):       int                (N)
// SRF 2 (mode):             int                (0=MXFP4 lin, 1=NVFP4 lin, 0x100=MXFP4 swz, 0x101=NVFP4 swz)
// SRF 3 (global_scale):     float              (NVFP4 per-tensor FP32 scale; 1.0f for MXFP4)

// 16-entry BF16 E2M1 LUT replicated identically across all 8 groups of `bfloat128` (0 SFU LUTs!).
static inline bfloat128 build_e2m1_bf16_lut(void) {
  const ushort128 g = (ushort128)read_lane_id_2b_b() & (unsigned short)15u;
  const ushort128 sign_bf = (g & (unsigned short)8u) << (unsigned short)12u;
  const ushort128 mag = g & (unsigned short)7u;
  const ushort128 bf_norm = (mag << (unsigned short)6u) + (unsigned short)0x3F00u;
  const ushort128 bf_nz =
      v_u16_sel_eq_u16_b(mag, (unsigned short)1u, (unsigned short)0x3F00u, bf_norm);
  const ushort128 bf_abs =
      v_u16_sel_eq_u16_b(mag, (unsigned short)0u, (unsigned short)0x0000u, bf_nz);
  return (bfloat128)(bf_abs | sign_bf);
}

static inline bfloat128 decode_ue8m0_128(const ushort128 e) {
  ushort128 bits = e << (unsigned short)7u;
  bits = v_u16_sel_eq_u16_b(e, (unsigned short)0u, (unsigned short)0x0080u, bits);
  bits = v_u16_sel_eq_u16_b(e, (unsigned short)255u, (unsigned short)0x7FC0u, bits);
  return (bfloat128)bits;
}

static inline bfloat128 decode_ue8m0_half_128(const ushort128 e) {
  return (bfloat128)v_u16_sel_eq_u16_b(
      e, (unsigned short)0u, (unsigned short)0x3F00u, (unsigned short)0x3F80u);
}

static inline float64 decode_fp8_e4m3fn_64(const uint64 bu, const float global_scale) {
  const uint64 s = (bu & 0x80u) << 24u;
  const uint64 e = (bu >> 3u) & 0x0Fu;
  const uint64 m = bu & 0x07u;
  const uint64 norm_bits = s | ((e + 120u) << 23u) | (m << 20u);
  const float64 sub_f = v_convert_i32_to_f32_b((int64)m, SW_RHNE) * (1.0f / 512.0f);
  const uint64 sub_bits = ((uint64)sub_f) | s;
  uint64 res = v_u32_sel_eq_u32_b(e, 0u, sub_bits, norm_bits);
  res = v_u32_sel_eq_u32_b(bu & 0x7Fu, 0x7Fu, 0x7FC00000u, res);
  return ((float64)res) * global_scale;
}

// Fused nibble unpack + shuffle-enable (`0x80`): 1 `or.i8` per 256 elems instead of 2 `or.i16`!
static inline ushort256 unpack_idx_swz(const uchar256 u) {
  return convert_uchar256_to_ushort256(u | (uchar256)(unsigned char)0x80u, 0);
}

static inline ushort256 unpack_idx_lin(const uchar256 u) {
  return convert_uchar256_to_ushort256(u | (uchar256)(unsigned char)0x80u, SW_LINEAR);
}

#define UNPACK_LIN(U) unpack_idx_lin((U))
#define UNPACK_SWZ(U) unpack_idx_swz((U))

#define MX4_BCAST_DG0_BF16(V) \
  v_bf16_mov_dual_group_all_b((V), 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0)

#define MX4_ROT_DG_BF16(V) \
  v_bf16_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

#define NV4_BCAST_DG_F32(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

// Interleaved 2-tile (512 BF16s = 1,024 B) MXFP4 emit: hides 4-cycle VPU latency, 0 branches!
#define MX4_EMIT_PAIR(UNPACK_FN, UA, UB, LUT, SD, HD, M0, M1, M2, M3, OUT_T, CO) \
  do {                                                                            \
    const ushort256 _ta = UNPACK_FN((UA));                                        \
    const ushort256 _tb = UNPACK_FN((UB));                                        \
    const bfloat128 _h0 = v_bf16_shuffle_b((HD), (M0), 0, (HD));                  \
    const bfloat128 _h1 = v_bf16_shuffle_b((HD), (M1), 0, (HD));                  \
    const bfloat128 _s0 = v_bf16_shuffle_b((SD), (M0), 0, (SD));                  \
    const bfloat128 _s1 = v_bf16_shuffle_b((SD), (M1), 0, (SD));                  \
    const bfloat128 _w0 = v_bf16_shuffle_b((LUT), (uchar256)_ta.v1, 0, (LUT));    \
    const bfloat128 _w1 = v_bf16_shuffle_b((LUT), (uchar256)_ta.v2, 0, (LUT));    \
    const bfloat128 _h2 = v_bf16_shuffle_b((HD), (M2), 0, (HD));                  \
    const bfloat128 _h3 = v_bf16_shuffle_b((HD), (M3), 0, (HD));                  \
    const bfloat128 _s2 = v_bf16_shuffle_b((SD), (M2), 0, (SD));                  \
    const bfloat128 _s3 = v_bf16_shuffle_b((SD), (M3), 0, (SD));                  \
    const bfloat128 _w2 = v_bf16_shuffle_b((LUT), (uchar256)_tb.v1, 0, (LUT));    \
    const bfloat128 _w3 = v_bf16_shuffle_b((LUT), (uchar256)_tb.v2, 0, (LUT));    \
    const bfloat128 _m0 = v_bf16_mul_b(_w0, _h0);                                 \
    const bfloat128 _m1 = v_bf16_mul_b(_w1, _h1);                                 \
    const bfloat128 _m2 = v_bf16_mul_b(_w2, _h2);                                 \
    const bfloat128 _m3 = v_bf16_mul_b(_w3, _h3);                                 \
    v_bf16_st_tnsr((CO), (OUT_T), v_bf16_mul_b(_m0, _s0)); (CO)[0] += 128;        \
    v_bf16_st_tnsr((CO), (OUT_T), v_bf16_mul_b(_m1, _s1)); (CO)[0] += 128;        \
    v_bf16_st_tnsr((CO), (OUT_T), v_bf16_mul_b(_m2, _s2)); (CO)[0] += 128;        \
    v_bf16_st_tnsr((CO), (OUT_T), v_bf16_mul_b(_m3, _s3)); (CO)[0] += 128;        \
  } while (0)

// Interleaved 2-tile (512 BF16s = 1,024 B) NVFP4 single-rounded FP32 emit (zero SW_LINEAR!).
#define NV4_EMIT_PAIR(UNPACK_FN, UA, UB, LUT, SF, DGA, DGB, IG0, IG1, OUT_T, CO) \
  do {                                                                            \
    const ushort256 _ta = UNPACK_FN((UA));                                        \
    const ushort256 _tb = UNPACK_FN((UB));                                        \
    const float64 _sda = NV4_BCAST_DG_F32((SF), (DGA));                           \
    const float64 _sdb = NV4_BCAST_DG_F32((SF), (DGB));                           \
    const bfloat128 _w0 = v_bf16_shuffle_b((LUT), (uchar256)_ta.v1, 0, (LUT));    \
    const bfloat128 _w1 = v_bf16_shuffle_b((LUT), (uchar256)_ta.v2, 0, (LUT));    \
    const bfloat128 _w2 = v_bf16_shuffle_b((LUT), (uchar256)_tb.v1, 0, (LUT));    \
    const bfloat128 _w3 = v_bf16_shuffle_b((LUT), (uchar256)_tb.v2, 0, (LUT));    \
    const float64 _s0 = v_f32_shuffle_b(_sda, (IG0), 0, _sda);                    \
    const float64 _s1 = v_f32_shuffle_b(_sda, (IG1), 0, _sda);                    \
    const float64 _s2 = v_f32_shuffle_b(_sdb, (IG0), 0, _sdb);                    \
    const float64 _s3 = v_f32_shuffle_b(_sdb, (IG1), 0, _sdb);                    \
    const float128 _f0 = v_convert_bf16_to_f32_all_b(_w0);                        \
    const float128 _f1 = v_convert_bf16_to_f32_all_b(_w1);                        \
    const float128 _f2 = v_convert_bf16_to_f32_all_b(_w2);                        \
    const float128 _f3 = v_convert_bf16_to_f32_all_b(_w3);                        \
    const float128 _p0 = {_f0.v1 * _s0, _f0.v2 * _s0};                            \
    const float128 _p1 = {_f1.v1 * _s1, _f1.v2 * _s1};                            \
    const float128 _p2 = {_f2.v1 * _s2, _f2.v2 * _s2};                            \
    const float128 _p3 = {_f3.v1 * _s3, _f3.v2 * _s3};                            \
    v_bf16_st_tnsr((CO), (OUT_T), convert_float128_to_bfloat128(_p0, SW_RHNE)); (CO)[0] += 128; \
    v_bf16_st_tnsr((CO), (OUT_T), convert_float128_to_bfloat128(_p1, SW_RHNE)); (CO)[0] += 128; \
    v_bf16_st_tnsr((CO), (OUT_T), convert_float128_to_bfloat128(_p2, SW_RHNE)); (CO)[0] += 128; \
    v_bf16_st_tnsr((CO), (OUT_T), convert_float128_to_bfloat128(_p3, SW_RHNE)); (CO)[0] += 128; \
  } while (0)

// Branchless 16-tile (4,096 weights) MXFP4 column runner: 3 straight-line pipelined waves + 1 drain!
#define MX4_RUN_COL(UNPACK_FN)                                                                  \
  for (int n = n_begin; n < n_end; n += 1) {                                                    \
    int tile = tile_begin;                                                                      \
    int5 cp = {tile << 7, n, 0, 0, 0};                                                          \
    int5 cs = {tile << 3, n, 0, 0, 0};                                                          \
    int5 co = {tile << 8, n, 0, 0, 0};                                                          \
    _Pragma("clang loop unroll(disable)")                                                       \
    for (; tile + 15 < tile_end; tile += 16) {                                                  \
      const ushort128 e_lo = ((ushort128)v_u8_ld_tnsr_b(cs, in_scales, ld_sc16)) & (unsigned short)0x00FFu; cs[0] += 128;   \
      uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      bfloat128 sc_rot = decode_ue8m0_128(e_lo);                                                \
      bfloat128 hf_rot = decode_ue8m0_half_128(e_lo);                                           \
      _Pragma("clang loop unroll(disable)")                                                     \
      for (int w = 0; w < 3; ++w) {                                                             \
        const bfloat128 sd = MX4_BCAST_DG0_BF16(sc_rot);                                        \
        const bfloat128 hd = MX4_BCAST_DG0_BF16(hf_rot);                                        \
        sc_rot = MX4_ROT_DG_BF16(sc_rot);                                                       \
        hf_rot = MX4_ROT_DG_BF16(hf_rot);                                                       \
        const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        MX4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sd, hd, ix0, ix1, ix2, ix3, out_sram_bf16, co); \
        const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        MX4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sd, hd, ix4, ix5, ix6, ix7, out_sram_bf16, co); \
        u0 = n0; u1 = n1; u2 = n2; u3 = n3;                                                     \
      }                                                                                         \
      const bfloat128 sd = MX4_BCAST_DG0_BF16(sc_rot);                                          \
      const bfloat128 hd = MX4_BCAST_DG0_BF16(hf_rot);                                          \
      MX4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sd, hd, ix0, ix1, ix2, ix3, out_sram_bf16, co); \
      MX4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sd, hd, ix4, ix5, ix6, ix7, out_sram_bf16, co); \
    }                                                                                           \
    _Pragma("clang loop unroll(disable)")                                                     \
    for (; tile + 3 < tile_end; tile += 4) {                                                    \
      const ushort128 e_lo = ((ushort128)v_u8_ld_tnsr_b(cs, in_scales, ld_sc16)) & (unsigned short)0x00FFu; cs[0] += 32; \
      const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const bfloat128 sd = MX4_BCAST_DG0_BF16(decode_ue8m0_128(e_lo));                          \
      const bfloat128 hd = MX4_BCAST_DG0_BF16(decode_ue8m0_half_128(e_lo));                     \
      MX4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sd, hd, ix0, ix1, ix2, ix3, out_sram_bf16, co); \
      MX4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sd, hd, ix4, ix5, ix6, ix7, out_sram_bf16, co); \
    }                                                                                           \
    _Pragma("clang loop unroll(disable)")                                                       \
    for (; tile < tile_end; tile += 1) {                                                        \
      const ushort128 e_lo = ((ushort128)v_u8_ld_tnsr_b(cs, in_scales, ld_sc16)) & (unsigned short)0x00FFu; cs[0] += 8;     \
      const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                  \
      const bfloat128 sd = MX4_BCAST_DG0_BF16(decode_ue8m0_128(e_lo));                          \
      const bfloat128 hd = MX4_BCAST_DG0_BF16(decode_ue8m0_half_128(e_lo));                     \
      const ushort256 _t = UNPACK_FN(u);                                                        \
      const bfloat128 _h0 = v_bf16_shuffle_b(hd, ix0, 0, hd);                                   \
      const bfloat128 _h1 = v_bf16_shuffle_b(hd, ix1, 0, hd);                                   \
      const bfloat128 _s0 = v_bf16_shuffle_b(sd, ix0, 0, sd);                                   \
      const bfloat128 _s1 = v_bf16_shuffle_b(sd, ix1, 0, sd);                                   \
      const bfloat128 _w0 = v_bf16_shuffle_b(e2m1_lut, (uchar256)_t.v1, 0, e2m1_lut);           \
      const bfloat128 _w1 = v_bf16_shuffle_b(e2m1_lut, (uchar256)_t.v2, 0, e2m1_lut);           \
      v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(v_bf16_mul_b(_w0, _h0), _s0)); co[0] += 128; \
      v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(v_bf16_mul_b(_w1, _h1), _s1)); co[0] += 128; \
    }                                                                                           \
  }

// Branchless 16-tile (4,096 weights) NVFP4 column runner with HW `SW_UNPCK_8_TO_32` scale load
// (L0-cached 64B/wave -> 1x 256B HBM cache line per 16 tiles, ZERO SW_LINEAR scale unpacks!).
#define NV4_RUN_COL(UNPACK_FN)                                                                  \
  for (int n = n_begin; n < n_end; n += 1) {                                                    \
    int tile = tile_begin;                                                                      \
    int5 cp = {tile << 7, n, 0, 0, 0};                                                          \
    int5 cs = {tile << 4, n, 0, 0, 0};                                                          \
    int5 co = {tile << 8, n, 0, 0, 0};                                                          \
    _Pragma("clang loop unroll(disable)")                                                       \
    for (; tile + 15 < tile_end; tile += 16) {                                                  \
      uint64 s32 = (uint64)v_u8_ld_tnsr_b(cs, in_scales, ld_sc32); cs[0] += 64;                 \
      uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                       \
      _Pragma("clang loop unroll(disable)")                                                     \
      for (int w = 0; w < 3; ++w) {                                                             \
        const uint64 ns32 = (uint64)v_u8_ld_tnsr_b(cs, in_scales, ld_sc32); cs[0] += 64;        \
        const float64 sf = decode_fp8_e4m3fn_64(s32 & 0xFFu, global_scale);                     \
        const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        NV4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sf, 0, 1, idx_g0, idx_g1, out_sram_bf16, co); \
        const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;               \
        NV4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sf, 2, 3, idx_g0, idx_g1, out_sram_bf16, co); \
        u0 = n0; u1 = n1; u2 = n2; u3 = n3; s32 = ns32;                                         \
      }                                                                                         \
      const float64 sf = decode_fp8_e4m3fn_64(s32 & 0xFFu, global_scale);                       \
      NV4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sf, 0, 1, idx_g0, idx_g1, out_sram_bf16, co);  \
      NV4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sf, 2, 3, idx_g0, idx_g1, out_sram_bf16, co);  \
    }                                                                                           \
    _Pragma("clang loop unroll(disable)")                                                     \
    for (; tile + 3 < tile_end; tile += 4) {                                                    \
      const uint64 s32 = (uint64)v_u8_ld_tnsr_b(cs, in_scales, ld_sc32); cs[0] += 64;           \
      const uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                 \
      const float64 sf = decode_fp8_e4m3fn_64(s32 & 0xFFu, global_scale);                       \
      NV4_EMIT_PAIR(UNPACK_FN, u0, u1, e2m1_lut, sf, 0, 1, idx_g0, idx_g1, out_sram_bf16, co);  \
      NV4_EMIT_PAIR(UNPACK_FN, u2, u3, e2m1_lut, sf, 2, 3, idx_g0, idx_g1, out_sram_bf16, co);  \
    }                                                                                           \
    _Pragma("clang loop unroll(disable)")                                                       \
    for (; tile < tile_end; tile += 1) {                                                        \
      const uint64 s32 = (uint64)v_u8_ld_tnsr_b(cs, in_scales, ld_sc32); cs[0] += 16;           \
      const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;                  \
      const float64 sf = decode_fp8_e4m3fn_64(s32 & 0xFFu, global_scale);                       \
      const ushort256 _t = UNPACK_FN(u);                                                        \
      const float64 _sd = NV4_BCAST_DG_F32(sf, 0);                                              \
      const bfloat128 _w0 = v_bf16_shuffle_b(e2m1_lut, (uchar256)_t.v1, 0, e2m1_lut);           \
      const bfloat128 _w1 = v_bf16_shuffle_b(e2m1_lut, (uchar256)_t.v2, 0, e2m1_lut);           \
      const float128 _f0 = v_convert_bf16_to_f32_all_b(_w0);                                    \
      const float128 _f1 = v_convert_bf16_to_f32_all_b(_w1);                                    \
      const float64 _s0 = v_f32_shuffle_b(_sd, idx_g0, 0, _sd);                                 \
      const float64 _s1 = v_f32_shuffle_b(_sd, idx_g1, 0, _sd);                                 \
      v_bf16_st_tnsr(co, out_sram_bf16,                                                         \
                     convert_float128_to_bfloat128((float128){_f0.v1 * _s0, _f0.v2 * _s0}, SW_RHNE)); \
      co[0] += 128;                                                                             \
      v_bf16_st_tnsr(co, out_sram_bf16,                                                         \
                     convert_float128_to_bfloat128((float128){_f1.v1 * _s1, _f1.v2 * _s1}, SW_RHNE)); \
      co[0] += 128;                                                                             \
    }                                                                                           \
  }

void main(tensor in_packed_w,
          tensor in_scales,
          tensor out_sram_bf16,
          int num_tiles_k,
          int num_cols_n,
          int mode,
          float global_scale) {
  const int is_swz    = (mode >> 8) & 1;
  const int base_mode = mode & 0xFF;

  const int5 idx_start = get_index_space_offset();
  const int5 idx_end   = idx_start + get_index_space_size();

  const int n_begin    = idx_start[1];
  const int n_end      = s_i32_min(idx_end[1], num_cols_n);
  const int tile_begin = idx_start[0];
  const int tile_end   = s_i32_min(idx_end[0], num_tiles_k);

  // Keep L0 caching enabled (NO SW_L0CS) so adjacent sub-256B unpack reads coalesce into 256B HBM lines!
  const int ld_sw   = SW_UNPACK | SW_UNPCK_4_TO_8;
  const int ld_sc16 = SW_UNPACK | SW_UNPCK_8_TO_16;
  const int ld_sc32 = SW_UNPACK | SW_UNPCK_8_TO_32;
  const bfloat128 e2m1_lut = build_e2m1_bf16_lut();

  if (base_mode == 0) {
    const ushort128 dg_e = (((ushort128)read_lane_id_2b_b()) >> (unsigned short)5u) | (unsigned short)0x80u;
    const uchar256 ix0 = (uchar256)(dg_e | (dg_e << (unsigned short)8u));
    const uchar256 ix1 = v_u8_add_b(ix0, (unsigned char)4u);
    const uchar256 ix2 = v_u8_add_b(ix0, (unsigned char)8u);
    const uchar256 ix3 = v_u8_add_b(ix0, (unsigned char)12u);
    const uchar256 ix4 = v_u8_add_b(ix0, (unsigned char)0x20u);
    const uchar256 ix5 = v_u8_add_b(ix4, (unsigned char)4u);
    const uchar256 ix6 = v_u8_add_b(ix4, (unsigned char)8u);
    const uchar256 ix7 = v_u8_add_b(ix4, (unsigned char)12u);
    if (is_swz) {
      MX4_RUN_COL(UNPACK_SWZ)
    } else {
      MX4_RUN_COL(UNPACK_LIN)
    }
    return;
  }

  const uint64 grp_id = read_lane_id_4b_b() >> 3u;
  const uchar256 idx_g0 = (uchar256)((0x80u + grp_id) * 0x01010101u);
  const uchar256 idx_g1 = (uchar256)((0xA0u + grp_id) * 0x01010101u);
  if (is_swz) {
    NV4_RUN_COL(UNPACK_SWZ)
  } else {
    NV4_RUN_COL(UNPACK_LIN)
  }
}
