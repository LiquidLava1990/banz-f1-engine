// Banz F1 Engine: DeepSeek V4.1 Flash 1214 routed expert FP4 weight expand into a BF16 tile for the MME (P1 K2).
//
// model.py's expert Linear runs kernel.py fp4_gemm with one E8M0 scale per 32 weights along K: each weight enters the
// product as E2M1(code) * 2^(s - 127), a normal BF16 number for scale bytes in [F4_SC_LO, F4_SC_HI], so the tile holds
// the reference dequant bit for bit and a BF16 MME over it matches fp4_gemm up to FP32 summation order. The live
// banz_mxfp4_weight_unpack_sram mode 0 reads this layout too but writes +0.0 for code 8 (-0.0): the card's BF16
// multiply drops the sign of a zero product (P1 card A/B 12-17), so here the table value's sign is ORed back after
// the multiply. The weight stays FP4 in HBM; only this tile is BF16.
//
// Tensors (dim 0 fastest):
//   0 w      U8   [K/2, N]   two E2M1 codes a byte, low nibble = even k ([out, in/2] row major)
//   1 scale  U8   [K/32, N]  E8M0 scale bytes ([out, in/32] row major; base and row pitch on 4 bytes: word loads)
//   2 out    BF16 [K, T]     the tile: rows of the w view, K contiguous (may be a strided view, row pitch > K)
// No SRFs: e2 offsets the w, scale and out views to the tile's first row (K1's view rules).
// Index space {K / 256, T / 32}: one member box per (256 columns, 32 rows); boxes never overlap.
// Per 256 weights: a 4-to-8 unpack load (natural nibble order), two word scale loads, then per 128 lanes a signed
// 16 entry E2M1 table read by shuffle, one multiply by the lane's 2^(s - 127) and the sign OR.
// Outside the contract (the loader scans the pack and refuses): scale bytes outside [F4_SC_LO, F4_SC_HI], K off the
// 256 grid (the experts have 5120 and 2304), T off the 32 grid.

#include "banz_dsv4_expand.h"

#define F4_SC_LO 2
#define F4_SC_HI 252
#define F4_LD (SW_UNPACK | SW_UNPCK_4_TO_8)

// BF16 2^(s - 127) per 32 lane group from the four E8M0 bytes of w4 (byte g for lanes 32 g to 32 g + 31).
static inline bfloat128 f4_scales(const unsigned w4, const ushort128 grp) {
  return (bfloat128)dsv4_by_group(grp, (unsigned short)((w4 << 7) & 0x7F80u), (unsigned short)((w4 >> 1) & 0x7F80u),
                                  (unsigned short)((w4 >> 9) & 0x7F80u), (unsigned short)((w4 >> 17) & 0x7F80u));
}

// 128 weights: the table value times the scale, with the table value's sign put back (code 8 is -0.0).
static inline bfloat128 f4_value(const bfloat128 table, const ushort128 idx, const bfloat128 sc) {
  const bfloat128 e = v_bf16_shuffle_b(table, (uchar256)idx, 0, table);
  return (bfloat128)(((ushort128)v_bf16_mul_b(e, sc)) | (((ushort128)e) & (unsigned short)0x8000u));
}

// One member box: 32 rows of the 256 weights at chunk q, written to tile rows b * 32 + r.
static inline void f4_box(tensor w, tensor scale, tensor out, const bfloat128 table, const ushort128 grp,
                          const int q, const int b) {
  int5 cw = {q << 7, b << 5, 0, 0, 0};
  int5 cs = {q << 3, b << 5, 0, 0, 0};
  int5 co = {q << 8, b << 5, 0, 0, 0};
#pragma unroll 2
  for (int r = 0; r < 32; ++r) {
    const unsigned s_lo = s_u32_ld_g(gen_addr(cs, scale));
    cs[0] += 4;
    const unsigned s_hi = s_u32_ld_g(gen_addr(cs, scale));
    const uchar256 codes = (v_u8_ld_tnsr_b(cw, w, F4_LD) & (unsigned char)15u) | (unsigned char)0x80u;
    const ushort256 idx = convert_uchar256_to_ushort256(codes, SW_LINEAR);
    v_bf16_st_tnsr(co, out, f4_value(table, idx.v1, f4_scales(s_lo, grp)));
    co[0] += 128;
    v_bf16_st_tnsr(co, out, f4_value(table, idx.v2, f4_scales(s_hi, grp)));
    cs[0] -= 4;
    cs[1] += 1;
    cw[1] += 1;
    co[0] -= 128;
    co[1] += 1;
  }
}

void main(tensor w, tensor scale, tensor out) {
  const int5 lo = get_index_space_offset();
  const int5 hi = lo + get_index_space_size();
  const int q_end = s_i32_min(hi[0], (int)get_dim_size(w, 0) >> 7);
  const int b_end = s_i32_min(hi[1], (int)get_dim_size(out, 1) >> 5);
  const ushort128 lane = read_lane_id_2b_b();
  const ushort128 grp = lane >> (unsigned short)5u;
  const bfloat128 table = (bfloat128)dsv4_e2m1_bf16(lane & (unsigned short)15u, (ushort128)(unsigned short)0x3F00u);
  for (int b = lo[1]; b < b_end; ++b) {
    for (int q = lo[0]; q < q_end; ++q) {
      f4_box(w, scale, out, table, grp, q, b);
    }
  }
}
