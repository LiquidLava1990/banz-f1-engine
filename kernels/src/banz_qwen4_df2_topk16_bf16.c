// SPDX-License-Identifier: Apache-2.0
// Exact top-16 of each {shard, row} of the DFlash2 draft logits, one pass, no scalar loads, no memory handshake.
// Every lane keeps its own sorted top-16 of (order key << 16) | (0xFFFF - local id); lanes then merge in pairs.
// Uses a single 16-VRF descending list with 2-way pipelined (x, y) wavefront insertion for zero VRF spills.
// Order: score descending, then lowest local id. NaN and -Inf are dropped (id -1, score -Inf).
//
// t0 logits BF16 [V, rows]   t1 ids INT32 [>=16, rows * splits]   t2 scores BF16 [>=16, rows * splits]
// SRF 0 splits, 1 chunk (multiple of 128, at most 65536), 2 vocab (multiple of 128), 3 k (16), 4 rows
// Grid {splits, rows, 1}. Compile: tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror

#define T16_K 16
#define T16_GRP_ALL                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static __local__ uint64 g_t[T16_K];

static inline ushort128 t16_key(ushort128 bits) {
  const ushort128 abs_b = bits & (unsigned short)0x7FFFu;
  const ushort128 canon =
      v_u16_sel_eq_u16_b(bits, (unsigned short)0x8000u, (unsigned short)0x0000u, bits);
  const ushort128 neg_k = canon ^ (unsigned short)0xFFFFu;
  const ushort128 pos_k = canon ^ (unsigned short)0x8000u;
  const ushort128 ord = v_u16_sel_grt_u16_b(canon, (unsigned short)0x7FFFu, neg_k, pos_k);
  const ushort128 no_nan =
      v_u16_sel_grt_u16_b(abs_b, (unsigned short)0x7F80u, (unsigned short)0x0000u, ord);
  return v_u16_sel_eq_u16_b(bits, (unsigned short)0xFF80u, (unsigned short)0x0000u, no_nan);
}

static inline uint64 t16_perm(uint64 x, unsigned int s, uchar256 m4, uchar256 m2, uchar256 m1) {
  if (s == 32u) return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  if (s == 16u) return v_u32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  if (s == 8u) return v_u32_mov_group_b(x, 0xFFFFFFFFu, T16_GRP_ALL, 0);
  if (s == 4u) return v_u32_shuffle_b(x, m4, 0, 0);
  if (s == 2u) return v_u32_shuffle_b(x, m2, 0, 0);
  return v_u32_shuffle_b(x, m1, 0, 0);
}

// Keeps the larger value in T and passes the smaller one down.
#define T16_CX(T, X)                                                                           \
  do {                                                                                         \
    const uint64 _hi = v_u32_max_b((T), (X));                                                  \
    (X) = v_u32_min_b((T), (X));                                                               \
    (T) = _hi;                                                                                 \
  } while (0)

// Bitonic merge of the 16 levels, descending, in every lane at once.
static inline void t16_sort_desc(void) {
  #pragma clang loop unroll(disable)
  for (int st = 8; st >= 1; st >>= 1) {
    #pragma clang loop unroll(disable)
    for (int j = 0; j < T16_K; ++j) {
      if ((j & st) != 0) continue;
      const uint64 a = g_t[j];
      const uint64 b = g_t[j + st];
      g_t[j]      = v_u32_max_b(a, b);
      g_t[j + st] = v_u32_min_b(a, b);
    }
  }
}

void main(tensor logits, tensor out_ids, tensor out_scs,
          int splits, int chunk, int vocab, int k_out, int rows) {
  if (splits <= 0 || rows <= 0 || k_out != T16_K || chunk <= 0 || chunk > 65536 ||
      (chunk & 127) != 0 || vocab <= 0 || (vocab & 127) != 0) {
    return;
  }
  const unsigned int n_out = (unsigned int)splits * (unsigned int)rows;
  if (get_dim_size(logits, 0) < (unsigned int)vocab || get_dim_size(logits, 1) < (unsigned int)rows ||
      get_dim_size(out_ids, 0) < (unsigned int)T16_K || get_dim_size(out_ids, 1) < n_out ||
      get_dim_size(out_scs, 0) < (unsigned int)T16_K || get_dim_size(out_scs, 1) < n_out) {
    return;
  }
  const uint64 lid = read_lane_id_4b_b();

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int s_end = s_i32_min(end[0], splits);
  const int r_end = s_i32_min(end[1], rows);

  #pragma clang loop unroll(disable)
  for (int row = beg[1]; row < r_end; ++row) {
    #pragma clang loop unroll(disable)
    for (int s = beg[0]; s < s_end; ++s) {
      const int col0  = s * chunk;
      const int len   = s_i32_min(chunk, vocab - col0);
      const int n_blk = (len > 0) ? (len >> 7) : 0;

      uint64 a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, a4 = 0u, a5 = 0u, a6 = 0u, a7 = 0u;
      uint64 a8 = 0u, a9 = 0u, a10 = 0u, a11 = 0u, a12 = 0u, a13 = 0u, a14 = 0u, a15 = 0u;

      int5 co = {col0, row, 0, 0, 0};
      unsigned int inv = 0xFFFFu;  // 0xFFFF minus the block's first local id
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < n_blk; ++bi) {
        const bfloat128 raw = v_bf16_ld_tnsr_b(co, logits, SW_L0CS);
        co[0] += 128;
        const uint128 wk = convert_ushort128_to_uint128(t16_key((ushort128)raw), SW_LINEAR);
        uint64 x = v_u32_sel_eq_u32_b(wk.v1, 0u, 0u, (wk.v1 << 16u) | ((uint64)inv - lid));
        uint64 y = v_u32_sel_eq_u32_b(wk.v2, 0u, 0u, (wk.v2 << 16u) | ((uint64)(inv - 64u) - lid));
        inv -= 128u;
        // 2-way pipelined wavefront insertion: x leads y by 1 level across a0..a15 (16 VRFs, 0 spills).
        T16_CX(a0, x);
        T16_CX(a1, x);  T16_CX(a0, y);
        T16_CX(a2, x);  T16_CX(a1, y);
        T16_CX(a3, x);  T16_CX(a2, y);
        T16_CX(a4, x);  T16_CX(a3, y);
        T16_CX(a5, x);  T16_CX(a4, y);
        T16_CX(a6, x);  T16_CX(a5, y);
        T16_CX(a7, x);  T16_CX(a6, y);
        T16_CX(a8, x);  T16_CX(a7, y);
        T16_CX(a9, x);  T16_CX(a8, y);
        T16_CX(a10, x); T16_CX(a9, y);
        T16_CX(a11, x); T16_CX(a10, y);
        T16_CX(a12, x); T16_CX(a11, y);
        T16_CX(a13, x); T16_CX(a12, y);
        T16_CX(a14, x); T16_CX(a13, y);
        a15 = v_u32_max_b(a15, x);
        T16_CX(a14, y);
        a15 = v_u32_max_b(a15, y);
      }

      // a0..a15 is already sorted descending in every lane.
      g_t[0]  = a0;  g_t[1]  = a1;  g_t[2]  = a2;  g_t[3]  = a3;
      g_t[4]  = a4;  g_t[5]  = a5;  g_t[6]  = a6;  g_t[7]  = a7;
      g_t[8]  = a8;  g_t[9]  = a9;  g_t[10] = a10; g_t[11] = a11;
      g_t[12] = a12; g_t[13] = a13; g_t[14] = a14; g_t[15] = a15;

      const uint64 gbit = (lid & 8u) << 2u;
      const uint64 l8   = lid & 7u;
      const uchar256 m4 = (uchar256)((0x80u | gbit | (l8 ^ 4u)) * 0x01010101u);
      const uchar256 m2 = (uchar256)((0x80u | gbit | (l8 ^ 2u)) * 0x01010101u);
      const uchar256 m1 = (uchar256)((0x80u | gbit | (l8 ^ 1u)) * 0x01010101u);

      // Six lane merges leave the shard's sorted top-16 in every lane.
      #pragma clang loop unroll(disable)
      for (unsigned int st = 32u; st >= 1u; st >>= 1u) {
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
          const uint64 p = g_t[j];
          const uint64 q = g_t[15 - j];
          g_t[j]      = v_u32_max_b(p, t16_perm(q, st, m4, m2, m1));
          g_t[15 - j] = v_u32_max_b(q, t16_perm(p, st, m4, m2, m1));
        }
        t16_sort_desc();
      }

      uint64 o = (uint64)0u;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < T16_K; ++j) {
        o = v_u32_sel_eq_u32_b(lid, (unsigned int)j, g_t[j], o);
      }
      const uint64 key  = o >> 16u;
      const uint64 loc  = (uint64)0xFFFFu - (o & 0xFFFFu);
      const uint64 pos  = key ^ 0x8000u;
      const uint64 neg  = (key ^ 0xFFFFu) & 0xFFFFu;
      const uint64 bits = v_u32_sel_eq_u32_b(key, 0u, 0xFF80u, v_u32_sel_geq_u32_b(key, 0x8000u, pos, neg));
      const uint128 pair = {bits, (uint64)0xFF80u};
      const ushort128 bf = convert_uint128_to_ushort128(pair, SW_LINEAR);
      const int5 oc = {0, row * splits + s, 0, 0, 0};
      v_i32_st_tnsr_partial(oc, out_ids, (int64)v_u32_sel_eq_u32_b(key, 0u, 0xFFFFFFFFu, loc),
                            (char)(T16_K - 1), 0, 0);
      v_bf16_st_tnsr_partial(oc, out_scs, (bfloat128)bf, (char)(T16_K - 1), 0, 0);
    }
  }
}
