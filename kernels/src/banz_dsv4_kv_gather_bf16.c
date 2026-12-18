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
  #pragma clang loop unroll(disable)
  for (int i = i0; i < i1; ++i) {
    const int pb = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_pb));
    const int sl = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, u_sl));
    bfloat128 v0 = z, v1 = z, v2 = z, v3 = z;
    if (sl >= 0) {
      const tensor src = (pb < 0) ? win_cache : k_cache;
      const int b = (pb < 0) ? ~pb : pb;
      v0 = v_bf16_ld_tnsr_b((int5){0,   sl, 0, b, 0}, src);
      v1 = v_bf16_ld_tnsr_b((int5){128, sl, 0, b, 0}, src);
      v2 = v_bf16_ld_tnsr_b((int5){256, sl, 0, b, 0}, src);
      v3 = v_bf16_ld_tnsr_b((int5){384, sl, 0, b, 0}, src);
    }
    v_bf16_st_tnsr((int5){0,   i, 0, 0, 0}, k_out, v0);
    v_bf16_st_tnsr((int5){128, i, 0, 0, 0}, k_out, v1);
    v_bf16_st_tnsr((int5){256, i, 0, 0, 0}, k_out, v2);
    v_bf16_st_tnsr((int5){384, i, 0, 0, 0}, k_out, v3);
  }
}

