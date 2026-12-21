// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: In-place OCP MXFP4 linear -> split-halves (mode 0x100) nibble swizzle.
// Converts each 128-byte tile (256 4-bit weights):
//   linear:       byte[m] = lo(w[2m]) | (hi(w[2m+1]) << 4)
//   split-halves: byte[k] = lo(w[k])  | (hi(w[k+128]) << 4)
// Tensor 0 (w): [K/2, N] uint8 (K % 256 == 0). Index space: {1, N, 1}, box {1, row_box(N), 1}.
// Pure VPU, 0 SFU LUTs (.tpc_metadata[4] == 0x00), 0 B .rodata, 0 extra HBM.

static inline ushort128 swz_tile(tensor w, int5 cp) {
  const uchar256 u = v_u8_ld_tnsr_b(cp, w, SW_UNPACK | SW_UNPCK_4_TO_8);
  const ushort256 p = convert_uchar256_to_ushort256(u, SW_LINEAR);
  return (ushort128)((p.v1 & (ushort128)(unsigned short)0x0Fu) |
                     ((p.v2 & (ushort128)(unsigned short)0x0Fu) << (ushort128)(unsigned short)4u));
}

void main(tensor w) {
  const int bytes_k = get_dim_size(w, 0);
  const int rows = get_dim_size(w, 1);
  if (bytes_k <= 0 || (bytes_k & 31) != 0 || rows <= 0) return;
  const int swz_bytes = bytes_k & ~127;  // Full 128B (256-weight) tiles; any <128B tail (e.g. 32B for K=576) stays linear.
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_end = s_i32_min(end[1], rows);
  for (int row = beg[1]; row < r_end; ++row) {
    int col = 0;
    for (; col + 256 <= swz_bytes; col += 256) {
      const int5 c0 = {col, row, 0, 0, 0};
      const int5 c1 = {col + 128, row, 0, 0, 0};
      ushort256 pair;
      pair.v1 = swz_tile(w, c0);
      pair.v2 = swz_tile(w, c1);
      v_u8_st_tnsr(c0, w, convert_ushort256_to_uchar256(pair, SW_LINEAR));
    }
    if (col < swz_bytes) {
      const int5 c0 = {col, row, 0, 0, 0};
      ushort256 pair;
      pair.v1 = swz_tile(w, c0);
      pair.v2 = pair.v1;
      v_u8_st_tnsr_partial(c0, w, convert_ushort256_to_uchar256(pair, SW_LINEAR), 127, 0);
    }
  }
}

