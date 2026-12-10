// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Vectorized Gaudi 2 TPC-C Token ID -> BF16 Hidden State Embedding Lookup.
//
// Gathers `out[d, r] = emb_table[d, token_ids[r]] * embed_scale` (or 0 if OOB when clamp_oob=1).
// Supports `n_parts` column partitioning across dim 0 of the index space so even decode batch R=1..8
// saturates all 24 Gaudi 2 TPC cores, plus optional Gemma `sqrt(D)` scaling (`embed_scale != 1.0f`)
// and arbitrary hidden dimension D (4x-unrolled 128-BF16 fast path + partial tail).
//
// Compiled with: /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -c embedding_lookup_bf16.c
//
// Tensor 0 (emb_table): BF16  [D, vocab_size]  token embedding table in HBM
// Tensor 1 (token_ids): INT32 [R]              input token IDs
// Tensor 2 (out):       BF16  [D, R]           output BF16 hidden states
// SRF 0 (num_tokens):   int                    active rows R
// SRF 1 (n_parts):      int                    column partitions per row (>= 1; e.g. 4 for decode)
// SRF 2 (clamp_oob):    int                    non-zero zeroes rows whose token_id >= vocab_size or < 0
// SRF 3 (embed_scale):  float                  optional multiplier (1.0f for GLM/DeepSeek/Qwen, sqrt(D) for Gemma)

void main(tensor emb_table,
          tensor token_ids,
          tensor out,
          int num_tokens,
          int n_parts,
          int clamp_oob,
          float embed_scale) {
  const int hidden_dim = get_dim_size(emb_table, 0);
  const int vocab_size = get_dim_size(emb_table, 1);
  const int eff_tokens = s_i32_min(num_tokens,
                                   s_i32_min(get_dim_size(token_ids, 0), get_dim_size(out, 1)));
  if (hidden_dim <= 0 || vocab_size <= 0 || eff_tokens <= 0) {
    return;
  }
  const int total_tiles = (hidden_dim + 127) >> 7;
  const int parts = (n_parts > 1) ? n_parts : 1;
  const int do_scale = (embed_scale != 1.0f) ? 1 : 0;
  const bfloat128 zero_bf = (bfloat128)0;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  for (int item = begin[0]; item < end[0]; ++item) {
    const int r = (parts == 1) ? item : (item / parts);
    if (r >= eff_tokens) {
      continue;
    }
    const int part = (parts == 1) ? 0 : (item - r * parts);
    const int t_beg = (total_tiles * part) / parts;
    const int t_end = (total_tiles * (part + 1)) / parts;

    const int tok = s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, token_ids));
    const int oob = (clamp_oob != 0) && ((unsigned int)tok >= (unsigned int)vocab_size);

    if (oob) {
      for (int t = t_beg; t < t_end; ++t) {
        const int col = t << 7;
        const int valid = s_i32_min(128, hidden_dim - col);
        if (valid == 128) {
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, zero_bf);
        } else if (valid > 0) {
          v_bf16_st_tnsr_partial((int5){col, r, 0, 0, 0}, out, zero_bf, (char)(valid - 1), 0);
        }
      }
      continue;
    }

    int t = t_beg;
    if (do_scale == 0) {
      // Pure copy 4x unrolled fast path (full 128-BF16 tiles)
      for (; t + 3 < t_end; t += 4) {
        const int c0 = t << 7;
        const int c3 = c0 + 384;
        if (c3 + 128 > hidden_dim) {
          break;
        }
        const bfloat128 v0 = v_bf16_ld_tnsr_b((int5){c0, tok, 0, 0, 0}, emb_table);
        const bfloat128 v1 = v_bf16_ld_tnsr_b((int5){c0 + 128, tok, 0, 0, 0}, emb_table);
        const bfloat128 v2 = v_bf16_ld_tnsr_b((int5){c0 + 256, tok, 0, 0, 0}, emb_table);
        const bfloat128 v3 = v_bf16_ld_tnsr_b((int5){c3, tok, 0, 0, 0}, emb_table);
        v_bf16_st_tnsr((int5){c0, r, 0, 0, 0}, out, v0);
        v_bf16_st_tnsr((int5){c0 + 128, r, 0, 0, 0}, out, v1);
        v_bf16_st_tnsr((int5){c0 + 256, r, 0, 0, 0}, out, v2);
        v_bf16_st_tnsr((int5){c3, r, 0, 0, 0}, out, v3);
      }
      for (; t < t_end; ++t) {
        const int col = t << 7;
        const int valid = s_i32_min(128, hidden_dim - col);
        if (valid == 128) {
          const bfloat128 v = v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, emb_table);
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, v);
        } else if (valid > 0) {
          const char cnt = (char)(valid - 1);
          const bfloat128 v = v_bf16_ld_tnsr_partial_b((int5){col, tok, 0, 0, 0}, emb_table, cnt, 0);
          v_bf16_st_tnsr_partial((int5){col, r, 0, 0, 0}, out, v, cnt, 0);
        }
      }
    } else {
      // Scaled lookup path (Gemma sqrt(D) embedding scale)
      for (; t < t_end; ++t) {
        const int col = t << 7;
        const int valid = s_i32_min(128, hidden_dim - col);
        if (valid == 128) {
          float128 f = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b((int5){col, tok, 0, 0, 0}, emb_table));
          f.v1 *= embed_scale;
          f.v2 *= embed_scale;
          v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, out, convert_float128_to_bfloat128(f, SW_RHNE));
        } else if (valid > 0) {
          const char cnt = (char)(valid - 1);
          float128 f = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_partial_b((int5){col, tok, 0, 0, 0}, emb_table, cnt, 0));
          f.v1 *= embed_scale;
          f.v2 *= embed_scale;
          v_bf16_st_tnsr_partial((int5){col, r, 0, 0, 0}, out,
                                 convert_float128_to_bfloat128(f, SW_RHNE), cnt, 0);
        }
      }
    }
  }
}
