// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Pure-VPU DFlash2 Block Input Builder & Bilinear
// Rank-256 Top-16 Greedy Candidate Selector Walk (`dflash2_selector_bf16`).
//
// Matches `QWEN4_DFLASH2_CONTRACT.md` Section 4.4 EXACTLY:
//   * Strictly LUT-free: pure-VPU 6-step butterfly add reductions
//     (ZERO `v_f32_reduce_*` / `lookup_*` / `calc_fp_special` -> `.tpc_metadata[4] == 0x00`)
//   * Zero `SW_L0CS` on stores, zero `SW_LANE_k`, zero `.rodata`, zero VLM/SLM spills
//   * Explicit `0` element-offset on every `*_partial` load and store
//   * Strict `get_dim_size` bounds guards on every accessed tensor
//   * 100% coherent VRF->SRF step handoff via dynamic-tag `st_tnsr_partial` + L0CD invalidate
//     (zero dirty scalar D-cache writes; immune to stale buffer contents; on spin timeout
//      sets `prev_tok = -1` -> safe unary-only fallback rather than reading stale payload)
//   * If all `K_in` candidates in a row are NaN/OOB, writes `-1` sentinel for the current
//     and all remaining draft slots of that sequence and ends the walk cleanly.
//
// Host launcher required asserts (mode 1):
//   * `pred_emb` and `succ_emb` MUST be the full codebook indexed by raw token ID
//     (`get_dim_size(pred_emb, 1) == vocab_size`, `get_dim_size(succ_emb, 1) == vocab_size`,
//      e.g. `248320` for Qwen4-35B-A3B-Dflash2, `154880` for GLM-5.3-Flash-DFlash2).
//   * `topk_scores` descriptor dtype MUST match `scores_are_f32` (`0`=BF16, non-zero=FP32).
//   * If `topk_ids`/`topk_scores` are compact `[(block_size-1)*B]` while `hproj` is padded
//     `[block_size*B]`, pass `skip_anchor_row=0, hp_stride=block_size, hp_off=1`.
//
// Tensor ABI (8 slots: 6 read-only inputs + 2 write-only outputs):
//   mode = 0 (Block input builder):
//     Writes ids_blk[b * block_size + 0] = bonus_ids[b],
//            ids_blk[b * block_size + r] = mask_token_id   (r = 1 .. block_size - 1),
//            pos_blk[b * block_size + r] = cur_pos[b] + r  (r = 0 .. block_size - 1).
//     Accepts either 1D [B * block_size] or 2D [block_size, B] output descriptors.
//     bonus_ids:    INT32 [B]
//     t_ids_or_pos: INT32 [B]                (`cur_pos`)
//     topk_scores:  unused dummy descriptor
//     hproj:        unused dummy descriptor
//     pred_emb:     unused dummy descriptor
//     succ_emb:     unused dummy descriptor
//     out_ids:      INT32 [B * block_size]   (or 2D [block_size, B])
//     out_pos:      INT32 [B * block_size]   (or 2D [block_size, B])
//     SRF 0 (mode):            0
//     SRF 1 (block_size):      block length >= 1 (8 for Qwen4 DFlash2, 16 for GLM DSpine2)
//     SRF 2 (mask_or_topk):    mask_token_id (248077 for Qwen4, 154856 for GLM)
//     SRF 3 (scores_are_f32):  0 (unused)
//     SRF 4 (skip_anchor_row): 0 (unused)
//     SRF 5 (hp_stride):       0 (unused)
//     SRF 6 (hp_off):          0 (unused)
//     grid: [B]
//
//   mode = 1 (Bilinear Rank-256 Top-K Greedy Selector Walk; also supports rank % 128 == 0):
//     For each sequence b in 0..B-1:
//       prev = bonus_ids[b]
//       next_verify_ids[0, b] = prev
//       for s in 0 .. block_size - 2:
//         tk_row = b * tk_stride + tk_off + s
//         hp_row = b * eff_hp_stride + eff_hp_off + s
//         w_r = bf16_rhne(f32(pred_emb[:, prev]) * f32(hproj[:, hp_row]))
//         Select top `top_k_sel` candidates from `topk_ids[0..K_in-1, tk_row]` sorted descending
//         by unary `topk_scores` (tie-break: lowest token ID; works on unsorted K_in=64 output
//         from `dsa_kpool_topk_bf16` OR pre-sorted K_in=16 output).
//         For each candidate c in 0 .. top_k_sel - 1:
//           pair[c]  = f32(bf16_rhne(dot_f32(w_r, succ_emb[:, cand[c]])))   // scale = 1.0!
//           total[c] = f32(unary[c]) + pair[c]
//         best_c = argmax(total) with strict `>` (ties -> lowest c = highest unary logit)
//         prev   = cand[best_c]  (or -1 unary-only fallback if coherence poll times out)
//         next_verify_ids[s + 1, b] = cand[best_c]  (or -1 + stop walk if no valid cand)
//     bonus_ids:    INT32 [B]
//     t_ids_or_pos: INT32 [K_in, tk_rows]       (`topk_ids`, arbitrary K_in >= 1)
//     topk_scores:  BF16 or FP32 [K_in, tk_rows](dtype MUST match `scores_are_f32`)
//     hproj:        BF16 [rank, hp_rows]        (rank % 128 == 0; fast VRF cache for rank=256)
//     pred_emb:     BF16 [rank, vocab_size]     (full codebook indexed by raw token ID)
//     succ_emb:     BF16 [rank, vocab_size]     (full codebook indexed by raw token ID)
//     out_ids:      INT32 [block_size, B]       (`next_verify_ids`; also accepts 1D [B*block_size])
//     out_pos:      unused dummy descriptor
//     SRF 0 (mode):            1
//     SRF 1 (block_size):      block length >= 2 (8 for Qwen4 DFlash2, 16 for GLM DFlash2)
//     SRF 2 (mask_or_topk):    top_k_sel (<= 0 defaults to 16; clamped to K_in)
//     SRF 3 (scores_are_f32):  0 = BF16 topk_scores, non-zero = FP32 topk_scores
//     SRF 4 (skip_anchor_row): top-k layout: 0 = compact [(blk-1)*B], non-zero = padded [blk*B]
//     SRF 5 (hp_stride):       hproj rows/seq; <= 0 inherits top-k stride & offset
//     SRF 6 (hp_off):          hproj draft row offset in [0, hp_stride - (blk - 1)]
//                              (when hp_stride <= 0, values <= 0 inherit top-k offset)
//     grid: [B]
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c dflash2_selector_bf16.c -o dflash2_selector_bf16.o

#define DSEL_MAX_VOCAB_ID 0x0FFFFFFF

// Pure-VPU 6-step butterfly FP32 sum reduction (ZERO v_f32_reduce_* / SFU LUTs).
static inline float64 dsel_reduce_add_f32_nolut(float64 x,
                                                uchar256 m4,
                                                uchar256 m2,
                                                uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu,
                            SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN |
                                SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                            0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  x = x + v_f32_shuffle_b(x, m1, 0, 0);
  return x;
}

// Result of coherent VRF->SRF upper-nibble tag poll (pure scalar regs, no pointer addr-space).
typedef struct {
  int matched;
  unsigned int payload;
} dsel_poll_t;

// Coherently read a 28-bit payload written by vector `st_tnsr_partial` carrying `tag` in [31:28].
// Returns `{matched=1, payload}` on tag match, or `{matched=0, payload=0}` on spin timeout (4096 polls).
static inline dsel_poll_t dsel_ld_hibits_u32(__global void* addr,
                                             unsigned int mask,
                                             unsigned int tag) {
  unsigned int v = (unsigned int)s_i32_ld_g(addr);
  #pragma clang loop unroll(disable)
  for (int sp = 0; sp < 4096 && (v & mask) != tag; ++sp) {
    cache_invalidate(SW_D | SW_RST_D_PREF);
    v = (unsigned int)s_i32_ld_g(addr);
  }
  dsel_poll_t res;
  if ((v & mask) != tag) {
    res.matched = 0;
    res.payload = 0u;
    return res;
  }
  res.matched = 1;
  res.payload = v & ~mask;
  return res;
}

static inline float dsel_neg_inf_f32(void) {
  union {
    unsigned int u;
    float f;
  } v = {0xFF800000u};
  return v.f;
}

// Strict total order predicate: returns 1 iff (sc, cid, j) strictly follows (last_sc, last_cid, last_j)
// under descending unary score, ascending token ID, ascending slot index (eliminates K_in bitmask!).
static inline int dsel_is_after_last(float sc,
                                     int cid,
                                     int j,
                                     float last_sc,
                                     int last_cid,
                                     int last_j) {
  if (sc < last_sc) return 1;
  if (sc == last_sc) {
    if (cid > last_cid) return 1;
    if (cid == last_cid && j > last_j) return 1;
  }
  return 0;
}

static inline float64 dsel_pair_score_v(int rank,
                                        int hp_row,
                                        int prev_tok,
                                        int pick_cid,
                                        bfloat128 wr0_bf,
                                        bfloat128 wr1_bf,
                                        tensor hproj,
                                        tensor pred_emb,
                                        tensor succ_emb,
                                        uchar256 m4,
                                        uchar256 m2,
                                        uchar256 m1) {
  float128 acc = {(float64)0.0f, (float64)0.0f};
  if (rank == 256) {
    const bfloat128 sc0 = v_bf16_ld_tnsr_b((int5){0, pick_cid, 0, 0, 0}, succ_emb);
    const bfloat128 sc1 = v_bf16_ld_tnsr_b((int5){128, pick_cid, 0, 0, 0}, succ_emb);
    acc = v_bf16_mac_acc32_b(wr0_bf, sc0, acc);
    acc = v_bf16_mac_acc32_b(wr1_bf, sc1, acc);
  } else {
    #pragma clang loop unroll(disable)
    for (int d = 0; d < rank; d += 128) {
      const float128 hp = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){d, hp_row, 0, 0, 0}, hproj));
      const float128 pr = v_convert_bf16_to_f32_all_b(
          v_bf16_ld_tnsr_b((int5){d, prev_tok, 0, 0, 0}, pred_emb));
      const bfloat128 wr_bf = convert_float128_to_bfloat128(
          (float128){pr.v1 * hp.v1, pr.v2 * hp.v2}, SW_RHNE);
      const bfloat128 sc_bf = v_bf16_ld_tnsr_b((int5){d, pick_cid, 0, 0, 0}, succ_emb);
      acc = v_bf16_mac_acc32_b(wr_bf, sc_bf, acc);
    }
  }
  const float64 dot_f = dsel_reduce_add_f32_nolut(acc.v1 + acc.v2, m4, m2, m1);
  const bfloat128 dot_bf = convert_float128_to_bfloat128((float128){dot_f, dot_f}, SW_RHNE);
  return v_convert_bf16_to_f32_all_b(dot_bf).v1;
}

static inline int dsel_commit_and_handoff(int5 slot_pos,
                                          int need_next,
                                          int64 best_cid_v,
                                          tensor out_ids) {
  int next_prev = -1;
  if (need_next != 0) {
    // Choose upper-nibble tag guaranteed distinct from current HBM word in `slot_pos`.
    __global void* slot_addr = gen_addr(slot_pos, out_ids);
    cache_invalidate(SW_D | SW_RST_D_PREF);
    const unsigned int old_w = (unsigned int)s_i32_ld_g(slot_addr);
    const unsigned int tag =
        ((old_w & 0xF0000000u) == 0xA0000000u) ? 0x50000000u : 0xA0000000u;
    const int64 tagged_v =
        (int64)(((uint64)best_cid_v & (unsigned int)DSEL_MAX_VOCAB_ID) | (uint64)tag);
    v_i32_st_tnsr_partial(slot_pos, out_ids, tagged_v, 0, 0);
    cache_invalidate(SW_D | SW_RST_D_PREF);
    const dsel_poll_t poll = dsel_ld_hibits_u32(slot_addr, 0xF0000000u, tag);
    // On spin timeout, return -1 (prev_valid=0, unary-only next step) instead of stale bits.
    next_prev = (poll.matched != 0) ? (int)poll.payload : -1;
  }
  // Final in-order clean untagged vector store of winning candidate token ID.
  v_i32_st_tnsr_partial(slot_pos, out_ids, best_cid_v, 0, 0);
  return next_prev;
}

static inline void dsel_run_block_builder(tensor bonus_ids,
                                          tensor cur_pos,
                                          tensor out_ids,
                                          tensor out_pos,
                                          int block_size,
                                          int mask_token_id,
                                          int5 begin,
                                          int5 end) {
  const int B = s_i32_min((int)get_dim_size(bonus_ids, 0), (int)get_dim_size(cur_pos, 0));
  if (B <= 0 || block_size <= 0) {
    return;
  }

  const int oid_d0 = (int)get_dim_size(out_ids, 0);
  const int oid_d1 = (int)get_dim_size(out_ids, 1);
  const int opos_d0 = (int)get_dim_size(out_pos, 0);
  const int opos_d1 = (int)get_dim_size(out_pos, 1);

  const int ids_2d = (oid_d0 >= block_size && oid_d1 >= B) ? 1 : 0;
  const int ids_1d = (oid_d0 >= B * block_size && oid_d1 >= 1) ? 1 : 0;
  const int pos_2d = (opos_d0 >= block_size && opos_d1 >= B) ? 1 : 0;
  const int pos_1d = (opos_d0 >= B * block_size && opos_d1 >= 1) ? 1 : 0;
  if ((ids_2d == 0 && ids_1d == 0) || (pos_2d == 0 && pos_1d == 0)) {
    return;
  }

  const int b_start = s_i32_max(begin[0], 0);
  const int b_end = s_i32_min(end[0], B);
  if (b_start >= b_end) {
    return;
  }

  const int64 lane = (int64)read_lane_id_4b_b();
  const int64 mask_v = (int64)mask_token_id;

  #pragma clang loop unroll(disable)
  for (int b = b_start; b < b_end; ++b) {
    const int bonus_tok = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, bonus_ids));
    const int cur_p = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, cur_pos));
    const int64 bonus_v = (int64)bonus_tok;

    #pragma clang loop unroll(disable)
    for (int r0 = 0; r0 < block_size; r0 += 64) {
      const int valid = s_i32_min(64, block_size - r0);
      const int64 r_idx = lane + (int64)r0;
      const int64 ids_v = v_i32_sel_eq_i32_b(r_idx, 0, bonus_v, mask_v);
      const int64 pos_v = (int64)cur_p + r_idx;

      const int5 id_coord = (ids_2d != 0) ? (int5){r0, b, 0, 0, 0}
                                          : (int5){b * block_size + r0, 0, 0, 0, 0};
      const int5 pos_coord = (pos_2d != 0) ? (int5){r0, b, 0, 0, 0}
                                           : (int5){b * block_size + r0, 0, 0, 0, 0};
      if (valid == 64) {
        v_i32_st_tnsr(id_coord, out_ids, ids_v);
        v_i32_st_tnsr(pos_coord, out_pos, pos_v);
      } else {
        const char cnt = (char)(valid - 1);
        v_i32_st_tnsr_partial(id_coord, out_ids, ids_v, cnt, 0);
        v_i32_st_tnsr_partial(pos_coord, out_pos, pos_v, cnt, 0);
      }
    }
  }
}

void main(tensor bonus_ids,
          tensor t_ids_or_pos,
          tensor topk_scores,
          tensor hproj,
          tensor pred_emb,
          tensor succ_emb,
          tensor out_ids,
          tensor out_pos,
          int mode,
          int block_size,
          int mask_or_topk,
          int scores_are_f32,
          int skip_anchor_row,
          int hp_stride,
          int hp_off) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();

  if (mode == 0) {
    dsel_run_block_builder(
        bonus_ids, t_ids_or_pos, out_ids, out_pos, block_size, mask_or_topk, begin, end);
    return;
  }

  if (mode == 1) {
    const int B = (int)get_dim_size(bonus_ids, 0);
    if (B <= 0 || block_size < 2) {
      return;
    }

    const int num_draft = block_size - 1;
    const int tk_stride = (skip_anchor_row != 0) ? block_size : num_draft;
    const int tk_off = (skip_anchor_row != 0) ? 1 : 0;
    // Separate hproj layout: hp_stride <= 0 inherits top-k stride/offset cleanly.
    const int eff_hp_stride = (hp_stride > 0) ? hp_stride : tk_stride;
    const int eff_hp_off = (hp_stride > 0) ? hp_off : ((hp_off > 0) ? hp_off : tk_off);
    if (eff_hp_off < 0 || eff_hp_off + num_draft > eff_hp_stride) {
      return;
    }

    const int k_in = s_i32_min((int)get_dim_size(t_ids_or_pos, 0),
                               (int)get_dim_size(topk_scores, 0));
    const int tk_rows_avail =
        s_i32_min((int)get_dim_size(t_ids_or_pos, 1), (int)get_dim_size(topk_scores, 1));
    const int hp_rows_avail = (int)get_dim_size(hproj, 1);
    const int rank = s_i32_min((int)get_dim_size(hproj, 0),
                               s_i32_min((int)get_dim_size(pred_emb, 0),
                                         (int)get_dim_size(succ_emb, 0)));
    const int vocab_pred = (int)get_dim_size(pred_emb, 1);
    const int vocab_succ = (int)get_dim_size(succ_emb, 1);

    const int oid_d0 = (int)get_dim_size(out_ids, 0);
    const int oid_d1 = (int)get_dim_size(out_ids, 1);
    const int out_2d = (oid_d0 >= block_size && oid_d1 >= B) ? 1 : 0;
    const int out_1d = (oid_d0 >= B * block_size && oid_d1 >= 1) ? 1 : 0;

    if (k_in <= 0 ||
        tk_rows_avail < B * tk_stride || hp_rows_avail < B * eff_hp_stride ||
        rank <= 0 || (rank & 127) != 0 || vocab_pred <= 0 || vocab_succ <= 0 ||
        (out_2d == 0 && out_1d == 0)) {
      return;
    }

    const int top_k_req = (mask_or_topk > 0) ? mask_or_topk : 16;
    const int k_sel = s_i32_min(top_k_req, k_in);
    const int cid_limit = s_i32_min(vocab_succ, DSEL_MAX_VOCAB_ID);

    const int b_start = s_i32_max(begin[0], 0);
    const int b_end = s_i32_min(end[0], B);
    if (b_start >= b_end) {
      return;
    }

    const uint64 g_lane = read_lane_id_4b_b() & 7u;
    const uchar256 m4 = (uchar256)((128u + (g_lane ^ 4u)) * 0x01010101u);
    const uchar256 m2 = (uchar256)((128u + (g_lane ^ 2u)) * 0x01010101u);
    const uchar256 m1 = (uchar256)((128u + (g_lane ^ 1u)) * 0x01010101u);
    const float neg_inf = dsel_neg_inf_f32();

    #pragma clang loop unroll(disable)
    for (int b = b_start; b < b_end; ++b) {
      int prev_tok = s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, bonus_ids));
      const int5 b0_pos = (out_2d != 0) ? (int5){0, b, 0, 0, 0}
                                        : (int5){b * block_size, 0, 0, 0, 0};
      v_i32_st_tnsr_partial(b0_pos, out_ids, (int64)prev_tok, 0, 0);

      #pragma clang loop unroll(disable)
      for (int s = 0; s < num_draft; ++s) {
        const int tk_row = b * tk_stride + tk_off + s;
        const int hp_row = b * eff_hp_stride + eff_hp_off + s;
        const int prev_valid = (prev_tok >= 0 && prev_tok < vocab_pred) ? 1 : 0;

        bfloat128 wr0_bf = (bfloat128)0;
        bfloat128 wr1_bf = (bfloat128)0;
        if (rank == 256 && prev_valid != 0) {
          const float128 hp0 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){0, hp_row, 0, 0, 0}, hproj));
          const float128 hp1 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){128, hp_row, 0, 0, 0}, hproj));
          const float128 pr0 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){0, prev_tok, 0, 0, 0}, pred_emb));
          const float128 pr1 = v_convert_bf16_to_f32_all_b(
              v_bf16_ld_tnsr_b((int5){128, prev_tok, 0, 0, 0}, pred_emb));
          wr0_bf = convert_float128_to_bfloat128(
              (float128){pr0.v1 * hp0.v1, pr0.v2 * hp0.v2}, SW_RHNE);
          wr1_bf = convert_float128_to_bfloat128(
              (float128){pr1.v1 * hp1.v1, pr1.v2 * hp1.v2}, SW_RHNE);
        }

        float last_sc = 0.0f;
        int last_cid = -1;
        int last_j = -1;
        float64 best_score_v = (float64)neg_inf;
        int64 best_cid_v = (int64)(-1);
        int c_valid = 0;

        #pragma clang loop unroll(disable)
        for (int c = 0; c < k_sel; ++c) {
          int found = 0;
          int pick_j = -1;
          int pick_cid = 0;
          float pick_sc = neg_inf;

          #pragma clang loop unroll(disable)
          for (int j = 0; j < k_in; ++j) {
            const int cid_j = s_i32_ld_g(gen_addr((int5){j, tk_row, 0, 0, 0}, t_ids_or_pos));
            if (cid_j < 0 || cid_j >= cid_limit) {
              continue;
            }
            const float sc_j =
                (scores_are_f32 != 0)
                    ? s_f32_ld_g(gen_addr((int5){j, tk_row, 0, 0, 0}, topk_scores))
                    : (float)s_bf16_ld_g(gen_addr((int5){j, tk_row, 0, 0, 0}, topk_scores));
            if (sc_j != sc_j) {
              continue;
            }
            if (c_valid != 0 &&
                dsel_is_after_last(sc_j, cid_j, j, last_sc, last_cid, last_j) == 0) {
              continue;
            }
            if (found == 0 || sc_j > pick_sc || (sc_j == pick_sc && cid_j < pick_cid)) {
              found = 1;
              pick_j = j;
              pick_cid = cid_j;
              pick_sc = sc_j;
            }
          }

          if (found == 0) {
            break;
          }
          last_sc = pick_sc;
          last_cid = pick_cid;
          last_j = pick_j;

          const float64 pair_v =
              (prev_valid != 0)
                  ? dsel_pair_score_v(rank, hp_row, prev_tok, pick_cid, wr0_bf, wr1_bf,
                                      hproj, pred_emb, succ_emb, m4, m2, m1)
                  : (float64)0.0f;
          const float64 total_v = (float64)pick_sc + pair_v;
          const float64 safe_tot_v =
              v_f32_sel_eq_f32_b(total_v, total_v, total_v, (float64)neg_inf);
          if (c_valid == 0) {
            best_score_v = safe_tot_v;
            best_cid_v = (int64)pick_cid;
            c_valid = 1;
          } else {
            best_cid_v = v_i32_sel_grt_f32_b(safe_tot_v, best_score_v, (int64)pick_cid, best_cid_v);
            best_score_v = v_f32_sel_grt_f32_b(safe_tot_v, best_score_v, safe_tot_v, best_score_v);
          }
        }

        if (c_valid == 0) {
          // No valid candidate (all NaN/OOB): write -1 sentinel to this & remaining slots, stop.
          #pragma clang loop unroll(disable)
          for (int sr = s; sr < num_draft; ++sr) {
            const int5 rem_pos = (out_2d != 0) ? (int5){sr + 1, b, 0, 0, 0}
                                               : (int5){b * block_size + sr + 1, 0, 0, 0, 0};
            v_i32_st_tnsr_partial(rem_pos, out_ids, (int64)(-1), 0, 0);
          }
          break;
        }

        const int5 slot_pos = (out_2d != 0) ? (int5){s + 1, b, 0, 0, 0}
                                            : (int5){b * block_size + s + 1, 0, 0, 0, 0};
        prev_tok = dsel_commit_and_handoff(slot_pos, (s + 1 < num_draft) ? 1 : 0,
                                           best_cid_v, out_ids);
      }
    }
    return;
  }
}
