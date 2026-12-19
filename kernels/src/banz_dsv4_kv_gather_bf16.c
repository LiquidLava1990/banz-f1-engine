// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Paged BF16 KV union gather for DeepSeek V4.1 1214 MME flash attention.
// Copies `count` rows of 512 BF16 elements (4 x bfloat128) from paged k_cache (pb >= 0)
// or the split win_cache window ring (pb < 0, chat slot ~pb) into contiguous k_out [512, count].
// Entries with sl < 0 write zeros.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//     -c banz_dsv4_kv_gather_bf16.c -o banz_dsv4_kv_gather_bf16.o

void main(tensor k_cache, tensor win_cache, tensor u_pb, tensor u_sl, tensor k_out, int count) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int n_out = (int)get_dim_size(k_out, 1);
  const int n_pb  = (int)get_dim_size(u_pb, 0);
  const int n_sl  = (int)get_dim_size(u_sl, 0);
  const int lim   = s_i32_min(count, s_i32_min(n_out, s_i32_min(n_pb, n_sl)));
  const int i0    = s_i32_max(beg[0], 0);
  const int i1    = s_i32_min(end[0], lim);
  if (i0 >= i1 || get_dim_size(k_out, 0) < 512u) return;

  const bfloat128 z = (bfloat128)0.0bf;
  int i = i0;
  #pragma clang loop unroll(disable)
  for (; i + 1 < i1; i += 2) {
    const int pb0 = s_i32_ld_g(gen_addr((int5){i,     0, 0, 0, 0}, u_pb));
    const int sl0 = s_i32_ld_g(gen_addr((int5){i,     0, 0, 0, 0}, u_sl));
    const int pb1 = s_i32_ld_g(gen_addr((int5){i + 1, 0, 0, 0, 0}, u_pb));
    const int sl1 = s_i32_ld_g(gen_addr((int5){i + 1, 0, 0, 0, 0}, u_sl));
    bfloat128 a0 = z, a1 = z, a2 = z, a3 = z;
    bfloat128 b0 = z, b1 = z, b2 = z, b3 = z;
    if (sl0 >= 0) {
      const tensor src0 = (pb0 < 0) ? win_cache : k_cache;
      const int bk0 = (pb0 < 0) ? ~pb0 : pb0;
      a0 = v_bf16_ld_tnsr_b((int5){0,   sl0, 0, bk0, 0}, src0, SW_L0CS);
      a1 = v_bf16_ld_tnsr_b((int5){128, sl0, 0, bk0, 0}, src0, SW_L0CS);
      a2 = v_bf16_ld_tnsr_b((int5){256, sl0, 0, bk0, 0}, src0, SW_L0CS);
      a3 = v_bf16_ld_tnsr_b((int5){384, sl0, 0, bk0, 0}, src0, SW_L0CS);
    }
    if (sl1 >= 0) {
      const tensor src1 = (pb1 < 0) ? win_cache : k_cache;
      const int bk1 = (pb1 < 0) ? ~pb1 : pb1;
      b0 = v_bf16_ld_tnsr_b((int5){0,   sl1, 0, bk1, 0}, src1, SW_L0CS);
      b1 = v_bf16_ld_tnsr_b((int5){128, sl1, 0, bk1, 0}, src1, SW_L0CS);
      b2 = v_bf16_ld_tnsr_b((int5){256, sl1, 0, bk1, 0}, src1, SW_L0CS);
      b3 = v_bf16_ld_tnsr_b((int5){384, sl1, 0, bk1, 0}, src1, SW_L0CS);
    }
    v_bf16_st_tnsr((int5){0,   i,     0, 0, 0}, k_out, a0);
    v_bf16_st_tnsr((int5){128, i,     0, 0, 0}, k_out, a1);
    v_bf16_st_tnsr((int5){256, i,     0, 0, 0}, k_out, a2);
    v_bf16_st_tnsr((int5){384, i,     0, 0, 0}, k_out, a3);
    v_bf16_st_tnsr((int5){0,   i + 1, 0, 0, 0}, k_out, b0);
    v_bf16_st_tnsr((int5){128, i + 1, 0, 0, 0}, k_out, b1);
    v_bf16_st_tnsr((int5){256, i + 1, 0, 0, 0}, k_out, b2);
    v_bf16_st_tnsr((int5){384, i + 1, 0, 0, 0}, k_out, b3);
  }
  if (i < i1) {
    const int pb = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_pb));
    const int sl = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_sl));
    bfloat128 v0 = z, v1 = z, v2 = z, v3 = z;
    if (sl >= 0) {
      const tensor src = (pb < 0) ? win_cache : k_cache;
      const int b = (pb < 0) ? ~pb : pb;
      v0 = v_bf16_ld_tnsr_b((int5){0,   sl, 0, b, 0}, src, SW_L0CS);
      v1 = v_bf16_ld_tnsr_b((int5){128, sl, 0, b, 0}, src, SW_L0CS);
      v2 = v_bf16_ld_tnsr_b((int5){256, sl, 0, b, 0}, src, SW_L0CS);
      v3 = v_bf16_ld_tnsr_b((int5){384, sl, 0, b, 0}, src, SW_L0CS);
    }
    v_bf16_st_tnsr((int5){0,   i, 0, 0, 0}, k_out, v0);
    v_bf16_st_tnsr((int5){128, i, 0, 0, 0}, k_out, v1);
    v_bf16_st_tnsr((int5){256, i, 0, 0, 0}, k_out, v2);
    v_bf16_st_tnsr((int5){384, i, 0, 0, 0}, k_out, v3);
  }
}

