// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 16 KiB .text) Wave-8 On-Device DFlash2
// Split-Shard Top-K Merge + Bilinear Rank-256 (rank <= 2048) Greedy Selector Kernel.
//
// Eliminates the mid-draft host D2H (12.3 KiB) + `merge_df2_split_topk_host` CPU merge +
// H2D (1.2 KiB) + 2nd `df2_sel_k16` PreparedChain submit round-trip on EVERY Qwen4 DFlash2
// draft call (est. -0.15 to -0.25 ms/draft!), keeping 100% of draft inside ONE GPU chain.
//
// Exact 0-ULP bit-for-bit parity with `merge_df2_split_topk_host` (`banz_qwen4_runner.cpp:4902`)
// AND `dflash2_selector_bf16.c` Mode 1:
//   - Local -> global ID mapping: `gid = s * shard_chunk_128 + lid`, skipping
//     `lid < 0 || lid >= col_len || gid >= active_vocab`.
//   - Exact monotonic BF16 order key (`dsa_kpool_topk_bf16.c:38-46`):
//       NaN -> 0x0000, -0.0bf -> +0.0bf, neg -> ~bits, pos -> bits ^ 0x8000.
//   - Exact global top-`k_raw` (64) selection on `(key desc, gid asc)` via O(1)-SLM
//     min-threshold replacement buffer (handles arbitrary `splits >= 1`, even `x_sc <= 0`!).
//   - Optional exact 2-step BF16 RHNE FP8 scale (`flags & 1`):
//       mid = bf16_rhne(f32(raw_bf) * x_sc[r]); sbf = bf16_rhne(f32(mid) * w_scale);
//     Uses hardware `s_convert_f32_to_bf16(..., SW_RHNE)` matching Gaudi 2 BF16 RHNE.
//   - Drops NaN scaled scores; selects exact sorted top-`k_out` (16) on `(f32(sbf) desc, gid asc)`
//     with missing slots padded to `(gid = -1, bf = 0xFF80 = -Inf)`.
//   - Mode 1 runs the exact bilinear selector walk (`rank % 128 == 0`, `rank <= 2048`),
//     caching `wr = bf16_rhne(pred[prev] * hproj[hp_row])` once per step in 4 KiB VLM,
//     with coherent dynamic-tag VRF->SRF handoff (`0xA/0x5` nibble, spin timeout -> `-1`
//     unary fallback) and `-1` tail fill when all candidates are NaN/OOB.
//
// Tensors (10 tensors, t0..t9):
//   t0  split_ids      INT32 [k_per_shard, max_ops]  row si = r*splits+s (stride1=64 elems=256B ok)
//   t1  split_scs      BF16  [k_per_shard, max_ops]  row si = r*splits+s (stride1=128 elems=256B ok)
//   t2  x_scales       FP32  [m_lm]                  per-row FP8 act scale (when flags&1, else dummy)
//   t3  out_ids        INT32 [k_out, m_lm] (mode 0) OR [block_size, B] / 1D [B*block_size] (mode 1)
//   t4  out_scs        BF16  [k_out, m_lm] (mode 0, or mode 1 when flags&4; else dummy)
//   t5  bonus_ids      INT32 [B]                     (mode 1; else dummy)
//   t6  hproj          BF16  [rank, B*block_size]    (mode 1; else dummy)
//   t7  pred_emb       BF16  [rank, vocab_size]      (mode 1; full codebook, else dummy)
//   t8  succ_emb       BF16  [rank, vocab_size]      (mode 1; full codebook, else dummy)
//   t9  opt_merged_ids INT32 [k_out, m_lm]           (mode 1 when flags&4; else dummy)
//
// SRFs (9 scalar arguments):
//   0: mode            (int)   0 = merge only (grid={m_lm}), 1 = fused merge + sel walk (grid={B})
//   1: splits          (int)   shards per row (>= 1, e.g. 3 for 21-TPC split)
//   2: shard_chunk_128 (int)   128-aligned column width per shard (> 0, from plan_df2_split_topk)
//   3: active_vocab    (int)   active vocab size (> 0, e.g. 248320)
//   4: k_per_shard     (int)   candidate slots per shard buffer (1..64, typically 64)
//   5: k_out           (int)   merged top-k output size (1..64, typically 16)
//   6: m_or_blk        (int)   mode 0: m_lm (> 0); mode 1: block_size (>= 2, e.g. 8)
//   7: flags           (int)   bit0=use_fp8_scale(1), bit1=skip_anchor_row(2, mode 1 only),
//                              bit2=write_merged_out(4, mode 1 only). Other bits fail closed.
//   8: w_scale         (float) FP8 lm_head weight scale (used when flags&1)
//
// Memory: 512 B SLM + 4,096 B VLM (`g_wr[16]`, fits both `small_vlm=0` and `small_vlm=1`!).
// Hardware hygiene: .text < 16,384 B, .rodata == 0, meta[4] == 0x00, 0 SFU LUTs,
// 0 SW_L0CS on stores, 0 SW_LANE_*, explicit 0 offsets on *_partial, 0 VRF spills.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -I../common -c banz_df2_topk_merge_sel_bf16.c -o banz_df2_topk_merge_sel_bf16.o

#define DF2M_MAX_K          64
#define DF2M_MAX_RANK_BLK   16 // supports rank up to 2048 (DFlash2 uses rank=256)
#define DF2M_MAX_VOCAB_ID   0x0FFFFFFF
#define DF2M_FLAG_FP8_SCALE (1 << 0)
#define DF2M_FLAG_SKIP_ANCH (1 << 1)
#define DF2M_FLAG_WR_MERGED (1 << 2)
#define DF2M_FLAG_MASK      (DF2M_FLAG_FP8_SCALE | DF2M_FLAG_SKIP_ANCH | DF2M_FLAG_WR_MERGED)
#define DF2M_SWAP_GRP                                                                          \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 512 B SLM + 4,096 B VLM (tiny; fits both small_vlm=0 and small_vlm=1).
static __local__ int          g_r_gid[DF2M_MAX_K];
static __local__ unsigned int g_r_pack[DF2M_MAX_K]; // low16 = raw_bf (then sbf), high16 = order_key
static __local__ bfloat128    g_wr[DF2M_MAX_RANK_BLK];

static inline float df2m_u32_as_f32(unsigned int u) {
  union { unsigned int u; float f; } v;
  v.u = u;
  return v.f;
}

static inline unsigned int df2m_bf16_as_u16(bfloat b) {
  union { bfloat b; unsigned short u; } v;
  v.b = b;
  return (unsigned int)v.u;
}

static inline bfloat df2m_u16_as_bf16(unsigned int u) {
  union { unsigned short u; bfloat b; } v;
  v.u = (unsigned short)u;
  return v.b;
}

// Branchless monotonic BF16 order key (caller already skips NaN).
static inline unsigned int df2m_order_key(unsigned int bits) {
  const unsigned int cb = (bits == 0x8000u) ? 0x0000u : bits;
  return (((cb & 0x8000u) != 0u) ? (~cb) : (cb ^ 0x8000u)) & 0xFFFFu;
}

// Branchless strict-worse predicate under (key desc, gid asc).
static inline int df2m_raw_worse(unsigned int ka, int ga, unsigned int kb, int gb) {
  return (ka != kb) ? (int)(ka < kb) : (int)(ga > gb);
}

// Bit 31 is 1 iff (int)d < req (including negative d == INT32_MIN), for req in [0, INT32_MAX].
static inline unsigned int df2m_fail_lt(int d, int req) {
  const unsigned int ud = (unsigned int)d;
  return ud | (ud - (unsigned int)req);
}

void main(tensor split_ids,
          tensor split_scs,
          tensor x_scales,
          tensor out_ids,
          tensor out_scs,
          tensor bonus_ids,
          tensor hproj,
          tensor pred_emb,
          tensor succ_emb,
          tensor opt_merged_ids,
          int mode,
          int splits,
          int shard_chunk_128,
          int active_vocab,
          int k_per_shard,
          int k_out,
          int m_or_blk,
          int flags,
          float w_scale) {
  const int fa = (mode == 1) ? DF2M_FLAG_MASK : DF2M_FLAG_FP8_SCALE;
  const int bon0      = (mode == 1) ? (int)get_dim_size(bonus_ids, 0) : 1;
  const int blk       = (mode == 1) ? m_or_blk : 1;
  const int outer_n   = (mode == 1) ? bon0 : m_or_blk;
  const int inner_n   = (mode == 1) ? (int)((unsigned int)blk - 1u) : 1;
  const int tk_stride = (mode == 1) ? (((flags & DF2M_FLAG_SKIP_ANCH) != 0) ? blk : inner_n) : 1;

  // Combined fail-closed header + single overflow-safe int32 product guard (0 udiv).
  // Since splits >= 1 and tk_stride <= blk, outer_n*blk*splits >= max(bon0*blk, outer_n*tk_stride*splits).
  // Note: blk >= 2 when mode==1 (df2m_fail_lt(blk, mode+1) rejects m_or_blk==INT32_MIN safely).
  const unsigned int f_hdr =
      df2m_fail_lt(s_i32_min(splits, s_i32_min(shard_chunk_128, active_vocab)), 1) |
      df2m_fail_lt(s_i32_min(k_per_shard, k_out), 1) |
      df2m_fail_lt(DF2M_MAX_K, s_i32_max(k_per_shard, k_out)) |
      df2m_fail_lt(outer_n, 1) | df2m_fail_lt(blk, (mode == 1) ? 2 : 1) |
      (unsigned int)(-(int)((unsigned int)mode > 1u)) |
      (unsigned int)(-(int)((flags & ~fa) != 0)) |
      (unsigned int)(-(int)((float)outer_n * (float)blk * (float)splits > 2147482624.0f));
  if ((int)f_hdr < 0) return;

  const int hp_req = bon0 * blk;
  const int tk_req = outer_n * tk_stride;
  const int req_ops = tk_req * splits;
  const int wr_merged = (mode == 0) ? 1 : ((flags >> 2) & 1);
  const int oid0 = (int)get_dim_size(out_ids, 0);
  const int oid1 = (int)get_dim_size(out_ids, 1);
  const int mid0 = (mode == 0) ? oid0 : (int)get_dim_size(opt_merged_ids, 0);
  const int mid1 = (mode == 0) ? oid1 : (int)get_dim_size(opt_merged_ids, 1);
  const int out_2d = (int)(oid0 >= blk) & (int)(oid1 >= bon0);
  const int out_1d = (int)(oid0 >= hp_req) & (int)(oid1 >= 1);
  const int pe1 = (int)get_dim_size(pred_emb, 1);
  const int se1 = (int)get_dim_size(succ_emb, 1);
  const int rank = s_i32_min((int)get_dim_size(hproj, 0),
                             s_i32_min((int)get_dim_size(pred_emb, 0),
                                       (int)get_dim_size(succ_emb, 0)));

  const unsigned int fail =
      df2m_fail_lt(s_i32_min((int)get_dim_size(split_ids, 0), (int)get_dim_size(split_scs, 0)), k_per_shard) |
      df2m_fail_lt(s_i32_min((int)get_dim_size(split_ids, 1), (int)get_dim_size(split_scs, 1)), req_ops) |
      ((unsigned int)(-(flags & DF2M_FLAG_FP8_SCALE)) & df2m_fail_lt((int)get_dim_size(x_scales, 0), tk_req)) |
      ((unsigned int)(-wr_merged) &
       (df2m_fail_lt(s_i32_min((int)get_dim_size(out_scs, 0), mid0), k_out) |
        df2m_fail_lt(s_i32_min((int)get_dim_size(out_scs, 1), mid1), tk_req))) |
      ((unsigned int)(-mode) &
       (df2m_fail_lt((int)get_dim_size(hproj, 1), hp_req) |
        df2m_fail_lt(s_i32_min(pe1, se1), 1) |
        df2m_fail_lt(rank, 128) |
        df2m_fail_lt(DF2M_MAX_RANK_BLK << 7, rank) |
        (unsigned int)(-(int)((rank & 127) != 0)) |
        (unsigned int)(-(int)((out_2d | out_1d) == 0))));
  if ((int)fail < 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int o_b = s_i32_max(beg[0], 0);
  const int o_e = s_i32_min(end[0], outer_n);
  if (o_b >= o_e) return;

  const unsigned int u_vocab = (unsigned int)active_vocab;
  const unsigned int u_chunk = (unsigned int)shard_chunk_128;
  const int n_rblk = rank >> 7;
  const int cid_limit = s_i32_min(se1, DF2M_MAX_VOCAB_ID);
  const float neg_inf = df2m_u32_as_f32(0xFF800000u);

  // Explicit intra-group shuffle base matching P6-09 hygiene (grp_bit = (lid & 8) << 2).
  const uint64 lid_v = read_lane_id_4b_b();
  const uint64 gbase = 0x80u | ((lid_v & 8u) << 2u);
  const uint64 l8 = lid_v & 7u;

  // Unified outer/inner loop: merge + store + walk exist ONCE in .text (< 16 KiB!).
  #pragma clang loop unroll(disable)
  for (int ob = o_b; ob < o_e; ++ob) {
    int5 out_p = {(out_2d != 0) ? 0 : (ob * blk), (out_2d != 0) ? ob : 0, 0, 0, 0};
    int tk_row = ob * tk_stride + ((mode != 0) ? ((flags >> 1) & 1) : 0);
    int hp_row = ob * blk;
    int prev_tok = -1;
    int dead_walk = 0;
    if (mode != 0) {
      prev_tok = s_i32_ld_g(gen_addr((int5){ob, 0, 0, 0, 0}, bonus_ids));
      v_i32_st_tnsr_partial(out_p, out_ids, (int64)prev_tok, 0, 0, 0);
    }

    #pragma clang loop unroll(disable)
    for (int st = 0; st < inner_n; ++st) {
      out_p[0] += 1;
      hp_row += 1;
      const int run_sel = mode & (1 - dead_walk);
      float64 best_score_v = (float64)neg_inf;
      int64 best_cid_v = (int64)(-1);
      int c_valid = 0;

      if ((dead_walk == 0) || (wr_merged != 0)) {
        // ---- Step A: Merge all active shards into global top-64 raw buffer ----
        int n_raw = 0;
        int w_pos = 0;
        unsigned int w_key = 0u;
        int w_gid = 0;
        unsigned int col_start = 0u;
        #pragma clang loop unroll(disable)
        for (int s = 0; s < splits; ++s) {
          const unsigned int rem_v = u_vocab - col_start;
          const unsigned int col_len = (u_chunk < rem_v) ? u_chunk : rem_v;
          const int si = tk_row * splits + s;
          #pragma clang loop unroll(disable)
          for (int k = 0; k < k_per_shard; ++k) {
            const int lid = s_i32_ld_g(gen_addr((int5){k, si, 0, 0, 0}, split_ids));
            if ((unsigned int)lid >= col_len) continue;
            const int gid = (int)(col_start + (unsigned int)lid);
            const unsigned int rbf = df2m_bf16_as_u16(
                s_bf16_ld_g(gen_addr((int5){k, si, 0, 0, 0}, split_scs)));
            if ((rbf & 0x7FFFu) > 0x7F80u) continue; // raw NaN never enters top-k output
            const unsigned int key = df2m_order_key(rbf);
            if (n_raw >= DF2M_MAX_K && df2m_raw_worse(w_key, w_gid, key, gid) == 0) continue;
            const int slot = (n_raw < DF2M_MAX_K) ? n_raw++ : w_pos;
            g_r_gid[slot] = gid;
            g_r_pack[slot] = (key << 16) | rbf;
            if (n_raw < DF2M_MAX_K) continue;
            w_pos = 0;
            w_key = g_r_pack[0] >> 16;
            w_gid = g_r_gid[0];
            #pragma clang loop unroll(disable)
            for (int i = 1; i < DF2M_MAX_K; ++i) {
              const unsigned int ik = g_r_pack[i] >> 16;
              const int ig = g_r_gid[i];
              const int w = df2m_raw_worse(ik, ig, w_key, w_gid);
              w_pos = (w != 0) ? i : w_pos;
              w_key = (w != 0) ? ik : w_key;
              w_gid = (w != 0) ? ig : w_gid;
            }
          }
          if (rem_v <= u_chunk) break;
          col_start += u_chunk;
        }

        // ---- Step B: Optional exact 2-step HW BF16 RHNE FP8 scale (skipped when !(flags&1)) ----
        if ((flags & DF2M_FLAG_FP8_SCALE) != 0) {
          const float x_sc = s_f32_ld_g(gen_addr((int5){tk_row, 0, 0, 0, 0}, x_scales));
          #pragma clang loop unroll(disable)
          for (int i = 0; i < n_raw; ++i) {
            const bfloat mid = s_convert_f32_to_bf16(
                (float)df2m_u16_as_bf16(g_r_pack[i]) * x_sc, SW_RHNE);
            const unsigned int sbf = df2m_bf16_as_u16(
                s_convert_f32_to_bf16((float)mid * w_scale, SW_RHNE));
            const int cur_g = g_r_gid[i];
            g_r_pack[i] = sbf;
            g_r_gid[i] = ((sbf & 0x7FFFu) > 0x7F80u) ? -1 : cur_g;
          }
        }

        // ---- Preload VLM `g_wr = bf16_rhne(pred[prev] * hproj[hp_row])` once per live step ----
        const int prev_valid = run_sel & (int)((unsigned int)prev_tok < (unsigned int)pe1);
        if (prev_valid != 0) {
          #pragma clang loop unroll(disable)
          for (int rb = 0; rb < n_rblk; ++rb) {
            const int d = rb << 7;
            const float128 hp = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){d, hp_row, 0, 0, 0}, hproj, 0));
            const float128 pr = v_convert_bf16_to_f32_all_b(
                v_bf16_ld_tnsr_b((int5){d, prev_tok, 0, 0, 0}, pred_emb, 0));
            g_wr[rb] = convert_float128_to_bfloat128((float128){pr.v1 * hp.v1, pr.v2 * hp.v2}, SW_RHNE);
          }
        }

        // ---- Fused Step C+D+E: Sorted top-`k_out` + optional store + inline bilinear scoring ----
        int5 mp = {0, tk_row, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int o = 0; o < k_out; ++o) {
          int bp = -1;
          float bsc = neg_inf;
          int bgid = 0x7FFFFFFF;
          bfloat obf = df2m_u16_as_bf16(0xFF80u);
          #pragma clang loop unroll(disable)
          for (int i = 0; i < n_raw; ++i) {
            const int igid = g_r_gid[i];
            if (igid < 0) continue;
            const bfloat ibf = df2m_u16_as_bf16(g_r_pack[i]);
            const float isc = (float)ibf;
            const int bet = (int)(isc > bsc) | ((int)(isc == bsc) & (int)(igid < bgid));
            bp   = (bet != 0) ? i : bp;
            bsc  = (bet != 0) ? isc : bsc;
            bgid = (bet != 0) ? igid : bgid;
            obf  = (bet != 0) ? ibf : obf;
          }
          int ogid = -1;
          if (bp >= 0) {
            g_r_gid[bp] = -1;
            ogid = bgid;
          }
          if (wr_merged != 0) {
            if (mode == 0) v_i32_st_tnsr_partial(mp, out_ids, (int64)ogid, 0, 0, 0);
            else           v_i32_st_tnsr_partial(mp, opt_merged_ids, (int64)ogid, 0, 0, 0);
            v_bf16_st_tnsr_partial(mp, out_scs, (bfloat128)obf, 0, 0, 0);
            mp[0] += 1;
          }
          if (run_sel == 0 || (unsigned int)ogid >= (unsigned int)cid_limit) continue;
          float64 pair_v = (float64)0.0f;
          if (prev_valid != 0) {
            float128 acc = {(float64)0.0f, (float64)0.0f};
            #pragma clang loop unroll(disable)
            for (int rb = 0; rb < n_rblk; ++rb) {
              acc = v_bf16_mac_acc32_b(
                  g_wr[rb], v_bf16_ld_tnsr_b((int5){rb << 7, ogid, 0, 0, 0}, succ_emb, 0), acc);
            }
            float64 x = acc.v1 + acc.v2;
            x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
            x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
            x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DF2M_SWAP_GRP, 0);
            #pragma clang loop unroll(disable)
            for (unsigned int mask = 4u; mask != 0u; mask >>= 1u) {
              const uchar256 ms = (uchar256)((gbase | (l8 ^ mask)) * 0x01010101u);
              x = x + v_f32_shuffle_b(x, ms, 0, 0);
            }
            pair_v = v_convert_bf16_to_f32_all_b(
                         convert_float128_to_bfloat128((float128){x, x}, SW_RHNE)).v1;
          }
          const float64 tot_v = (float64)bsc + pair_v;
          const float64 safe_tot = v_f32_sel_eq_f32_b(tot_v, tot_v, tot_v, (float64)neg_inf);
          const int64 cid_v = (int64)ogid;
          const int64 n_cid = v_i32_sel_grt_f32_b(safe_tot, best_score_v, cid_v, best_cid_v);
          const float64 n_sc = v_f32_sel_grt_f32_b(safe_tot, best_score_v, safe_tot, best_score_v);
          best_cid_v = (c_valid == 0) ? cid_v : n_cid;
          best_score_v = (c_valid == 0) ? safe_tot : n_sc;
          c_valid = 1;
        }
      }

      tk_row += 1;
      if (mode == 0) continue;
      int next_prev = -1;
      if (run_sel == 0 || c_valid == 0) {
        dead_walk = 1;
      } else if (st + 1 < inner_n) {
        __global void* slot_addr = gen_addr(out_p, out_ids);
        cache_invalidate(SW_D | SW_RST_D_PREF);
        const unsigned int old_w = (unsigned int)s_i32_ld_g(slot_addr);
        const unsigned int tag =
            ((old_w & 0xF0000000u) == 0xA0000000u) ? 0x50000000u : 0xA0000000u;
        const int64 tagged_v =
            (int64)(((uint64)best_cid_v & (unsigned int)DF2M_MAX_VOCAB_ID) | (uint64)tag);
        v_i32_st_tnsr_partial(out_p, out_ids, tagged_v, 0, 0, 0);
        unsigned int v = 0u;
        int sp = 0;
        #pragma clang loop unroll(disable)
        do {
          cache_invalidate(SW_D | SW_RST_D_PREF);
          v = (unsigned int)s_i32_ld_g(slot_addr);
        } while ((v & 0xF0000000u) != tag && (++sp <= 4096));
        if ((v & 0xF0000000u) == tag) {
          next_prev = (int)(v & (unsigned int)DF2M_MAX_VOCAB_ID);
        }
      }
      v_i32_st_tnsr_partial(out_p, out_ids, best_cid_v, 0, 0, 0);
      prev_tok = next_prev;
    }
  }
}
