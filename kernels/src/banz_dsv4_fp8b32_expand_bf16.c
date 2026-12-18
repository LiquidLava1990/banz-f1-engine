// Banz F1 Engine: DeepSeek V4.1 Flash 1214 dense FP8 weight expand into a BF16 tile for the MME (P1 serving
// route for every FP8 Linear: qkv_a, q_b, wo_b and the replicated shared expert w1, w3, w2).
//
// model.py's Linear(fp8) runs kernel.py fp8_gemm with one E8M0 scale per 32 x 32 block: each weight enters the
// product as fp32(E4M3FN code) * fp32(2^(s - 127)). That product is exact in FP32 and, for scale bytes in
// [FX_SC_LO, FX_SC_HI], a normal BF16 number, so the tile holds the reference dequant bit for bit and a BF16 MME over
// it matches fp8_gemm up to FP32 summation order. The weight stays FP8 in HBM; only this tile is BF16.
//
// Tensors (dim 0 fastest):
//   0 w      U8   [K, N]        E4M3FN codes as packed: [out, in] row major, K contiguous per row
//   1 scale  U8   [K/32, N/32]  E8M0 scale bytes, [out/32, in/32] row major
//   2 out    BF16 [K, T]        the tile: rows of the w view, K contiguous (may be a strided view, row pitch > K)
// No SRFs. e2 offsets the w, scale and out views to the tile's first row.
// Index space {ceil(K / 128), T / 32}: one member box per (128 columns, 32 rows); boxes never overlap.
//
// Integer decode, no subnormal arithmetic anywhere (11 VPU ops per 128 weights), byte exact on the card. A faster
// decode through BF16 subnormal products was dropped: the card flushes them to zero (P1 card A/B, 12-17).
// Outside the contract (the loader scans the pack and refuses): NaN codes 0x7F and 0xFF, scale bytes outside
// [FX_SC_LO, FX_SC_HI], K or T not a multiple of 32. A K below the 128 grid runs a tail vector whose lanes past K
// are dropped by the tensor store (K 576, the TP4 shared w2 shard: 64 columns; K 288 at TP8: 32 columns); its scale
// byte index is tensor-bounded. Lanes past K are dropped by the output store.

#include "banz_dsv4_expand.h"

#define FX_SC_LO 10
#define FX_SC_HI 134
#define FX_LD (SW_UNPACK | SW_UNPCK_8_TO_16)

typedef struct {
  bfloat128 mul;  // per lane 2^(s - 127)
  bfloat128 sub;  // per lane 2^(s - 133): what the decode removes from a lifted E4M3 subnormal
} fx_scales;

// The four E8M0 bytes of block row nb that cover the 128 columns of vector v.
static inline fx_scales fx_load_scales(tensor scale, const ushort128 grp, const int v, const int nb) {
  const int5 cs = {v << 2, nb, 0, 0, 0};
  const ushort128 e = (ushort128)v_u8_ld_tnsr_b(cs, scale, FX_LD) & (unsigned short)0x00FFu;
  const ushort128 sel = grp | (unsigned short)0x0080u;
  const uchar256 ix = (uchar256)(sel | (sel << (unsigned short)8u));
  const ushort128 mul_bits = e << (unsigned short)7u;
  const ushort128 sub_bits = ((e + (unsigned short)250u) & (unsigned short)0x00FFu) << (unsigned short)7u;
  const bfloat128 mul_src =
      v_bf16_mov_dual_group_all_b((bfloat128)mul_bits, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  const bfloat128 sub_src =
      v_bf16_mov_dual_group_all_b((bfloat128)sub_bits, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
  fx_scales r;
  r.mul = v_bf16_shuffle_b(mul_src, ix, 0, mul_src);
  r.sub = v_bf16_shuffle_b(sub_src, ix, 0, sub_src);
  return r;
}

// An E4M3FN subnormal (exponent 0) is lifted to exponent 1 (value + 2^-6), scaled, and the scaled 2^-6 is
// taken off again (exact: Sterbenz). Zero codes come out as +0 and take the code's sign, like fp32(-0.0) * s.
static inline bfloat128 fx_exact(const ushort128 x, const fx_scales sc) {
  const ushort128 m7 = x & (unsigned short)0x7Fu;
  const ushort128 lifted = v_u16_sel_less_u16_b(m7, (unsigned short)8u, m7 | (unsigned short)8u, m7);
  const ushort128 bits = (lifted << (unsigned short)4u) + (unsigned short)0x3C00u;
  const ushort128 off = v_u16_sel_less_u16_b(m7, (unsigned short)8u, (ushort128)sc.sub, (ushort128)(unsigned short)0u);
  const bfloat128 val = v_bf16_sub_b(v_bf16_mul_b((bfloat128)bits, sc.mul), (bfloat128)off);
  return (bfloat128)(((ushort128)val) | ((x & (unsigned short)0x80u) << (unsigned short)8u));
}

// One member box: 32 weight rows of block nb, 128 columns at vector v, written to tile rows b * 32 + r.
static inline void fx_box(tensor w, tensor scale, tensor out, const ushort128 grp, const int nb, const int b,
                          const int v) {
  const fx_scales sc = fx_load_scales(scale, grp, v, nb);
  int5 cw = {v << 7, nb << 5, 0, 0, 0};
  int5 co = {v << 7, b << 5, 0, 0, 0};
#pragma unroll 4
  for (int r = 0; r < 32; ++r) {
    v_bf16_st_tnsr(co, out, fx_exact((ushort128)v_u8_ld_tnsr_b(cw, w, FX_LD), sc));
    cw[1] += 1;
    co[1] += 1;
  }
}

void main(tensor w, tensor scale, tensor out) {
  const int5 lo = get_index_space_offset();
  const int5 hi = lo + get_index_space_size();
  const int v_end = s_i32_min(hi[0], ((int)get_dim_size(w, 0) + 127) >> 7);
  const int b_end = s_i32_min(hi[1], (int)get_dim_size(out, 1) >> 5);
  const ushort128 grp = ((ushort128)read_lane_id_2b_b()) >> (unsigned short)5u;
  for (int b = lo[1]; b < b_end; ++b) {
    for (int v = lo[0]; v < v_end; ++v) {
      fx_box(w, scale, out, grp, b, b, v);
    }
  }
}
