// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room O(1) On-Device Vocab Seen-Token Bitset & CTRL Penalty Kernel
// (`O_PREFILL_END_SAMPLING_TENSOR_STALL_1202`, `K_WINDOW_C_B5_BOUND_1205`).
//
// Replaces host-side `num_reqs x max_prompt_len` INT64 sampling tensor construction
// with a compact per-sequence bitset `[ceil(vocab_size / 32), max_seqs]` uint32_t
// (~18.55 KiB/req for 151,936 vocab, ~18.91 KiB/req for 154,880 vocab).
//
// Modes:
//   mode == 0: Clear sequence bitset via vectorized 256B (64 x u32) stores across 24 TPCs.
//              If `num_items <= 0`, clears all sequences `[0, max_seqs)`.
//              If `num_items > 0`, clears sequences listed in `seq_indices[0..num_items-1]`.
//   mode == 1: Race-free, STU->SLD hazard-free scatter-set of prompt/decode token IDs from CSR
//              arrays `token_ids[seq_offsets[item] .. seq_offsets[item+1])` into `bitset[:, seq]`.
//              Partitioned strictly by unique sequence ID (`seq % ntid == worker`), merging any
//              duplicate `seq_indices` entries inside ONE worker before touching HBM!
//              Uses a 16-entry dedup table for tiny decode/verify batches (`<= 16` tokens) and
//              an 8 KiB SLM bit-OR slice buffer (`2048` words/slice, covering arbitrary vocab
//              sizes including 151K, 154K, 248K Qwen4, etc.) for prefill chunks so NO bitset
//              word is ever reloaded after being stored within the same launch.
//   mode == 2: Apply CTRL repetition penalty directly in-place onto BF16 (`logits_is_f32 == 0`)
//              or FP32 (`logits_is_f32 != 0`) logits:
//                  seen(v) ? (logit > 0 ? logit * inv_penalty : logit * penalty) : logit
//              Uses caller-supplied scalar `inv_penalty` (or pure-VPU `tpc_rcp_nonneg_f32`
//              fallback if `inv_penalty <= 0 && penalty > 0`). Fast-skips 256B logit cache
//              lines whenever all corresponding bitset words are 0.
//
// Hardware hygiene guarantees:
//   - Strictly < 64 KiB .text
//   - ZERO `calc_fp_special` SFU LUTs (full 64 KiB VLM unlocked)
//   - ZERO `SW_LANE_k` swizzles, ZERO VLM spills
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Isrc -Icommon -c vocab_seen_bitset_update.c -o vocab_seen_bitset_update.o
//
// Tensor 0 (bitset):      UINT32/INT32 [num_words, max_seqs]  (num_words >= ceil(vocab_size / 32))
// Tensor 1 (token_ids):   INT32        [total_tokens]         packed CSR token IDs (mode == 1)
// Tensor 2 (seq_offsets): INT32        [num_items + 1]        CSR offsets into token_ids (mode == 1)
// Tensor 3 (seq_indices): INT32        [num_items]            sequence slot index per item/row
// Tensor 4 (logits):      BF16 or FP32 [vocab_size, num_rows] in-place logits (mode == 2)
// SRF 0 (mode):           int          0=clear, 1=scatter-set, 2=apply CTRL repetition penalty
// SRF 1 (num_items):      int          mode 0: #seqs (<=0 all); mode 1: #seqs; mode 2: #logit rows
// SRF 2 (vocab_size):     int          vocabulary size V
// SRF 3 (logits_is_f32):  int          mode 2: 0=BF16 logits, non-zero=FP32 logits
// SRF 4 (penalty):        float        mode 2: CTRL repetition penalty (1.0f -> instant no-op)
// SRF 5 (inv_penalty):    float        mode 2: scalar 1.0f / penalty (<=0 uses pure-VPU rcp)
// SRF 6 (num_workers):    int          total TPC workers for 1D balanced split (e.g. 24)

#include "../common/tpc_math_safe.h"

static inline unsigned int load_bitset_word(tensor bitset, int word_idx, int seq, int num_words) {
  if (word_idx < 0 || word_idx >= num_words) {
    return 0u;
  }
  return (unsigned int)s_i32_ld_g(gen_addr((int5){word_idx, seq, 0, 0, 0}, bitset));
}

static inline float64 ctrl_penalty_64(float64 x,
                                      unsigned int w0,
                                      unsigned int w1,
                                      uint64 lanes,
                                      uint64 lane_bit,
                                      float penalty,
                                      float64 inv_pen_v) {
  if ((w0 | w1) == 0u) {
    return x;
  }
  const uint64 words    = v_u32_sel_less_u32_b(lanes, 32u, w0, w1);
  const uint64 seen     = words & lane_bit;
  const float64 pen_val = v_f32_sel_grt_f32_b(x, 0.0f, x * inv_pen_v, x * penalty);
  return v_f32_sel_eq_u32_b(seen, 0u, x, pen_val);
}

static inline void run_mode_clear(tensor bitset,
                                  tensor seq_indices,
                                  int num_items,
                                  int words_to_clear,
                                  int max_seqs,
                                  int tid0,
                                  int tid1,
                                  int ntid) {
  const int clear_all   = (num_items <= 0) ? 1 : 0;
  const int clear_count = (clear_all != 0) ? max_seqs : num_items;
  if (clear_count <= 0 || words_to_clear <= 0) {
    return;
  }

  // 64 x uint32_t = 256 bytes per aligned TPC vector store.
  const int word_chunks = (words_to_clear + 63) >> 6;
  const int total       = clear_count * word_chunks;
  const int per         = total / ntid;
  const int rem         = total % ntid;
  const int start       = tid0 * per + s_i32_min(tid0, rem);
  const int end         = tid1 * per + s_i32_min(tid1, rem);

  const int64 zero_v = (int64)0;

  #pragma clang loop unroll(disable)
  for (int idx = start; idx < end; ++idx) {
    const int item = idx / word_chunks;
    const int wc   = idx - item * word_chunks;
    const int seq  = (clear_all != 0)
                         ? item
                         : s_i32_ld_g(gen_addr((int5){item, 0, 0, 0, 0}, seq_indices));
    if (seq < 0 || seq >= max_seqs) {
      continue;
    }
    const int w0    = wc << 6;
    const int valid = s_i32_min(64, words_to_clear - w0);
    const int5 p    = {w0, seq, 0, 0, 0};
    if (valid == 64) {
      v_i32_st_tnsr(p, bitset, zero_v);
    } else if (valid > 0) {
      v_i32_st_tnsr_partial(p, bitset, zero_v, (char)(valid - 1), 0);
    }
  }
}

#define BITSET_SLICE_WORDS 2048  /* 8 KiB SLM (< 16 KiB Gaudi 2 SLM limit); loops cover any V */
#define BITSET_SMALL_DEDUP 16

static inline void run_mode_scatter_set(tensor bitset,
                                        tensor token_ids,
                                        tensor seq_offsets,
                                        tensor seq_indices,
                                        int num_items,
                                        int eff_vocab,
                                        int active_words,
                                        int max_seqs,
                                        int tid0,
                                        int tid1,
                                        int ntid) {
  if (num_items <= 0 || eff_vocab <= 0 || active_words <= 0) {
    return;
  }
  const int total_tokens = get_dim_size(token_ids, 0);
  const int max_items_idx = get_dim_size(seq_indices, 0);
  const int max_items_off = get_dim_size(seq_offsets, 0) - 1;
  const int eff_items = s_i32_min(num_items, s_i32_min(max_items_idx, max_items_off));
  if (total_tokens <= 0 || eff_items <= 0) {
    return;
  }

  unsigned int slm_or[BITSET_SLICE_WORDS];
  int uniq_w[BITSET_SMALL_DEDUP];
  unsigned int uniq_m[BITSET_SMALL_DEDUP];

  // Assign each unique sequence ID `seq` exclusively to worker `(seq % ntid)`.
  // Any duplicate `seq_indices` entries in the same launch are merged on the first
  // occurrence inside the owning worker, eliminating BOTH cross-TPC RMW races AND
  // single-TPC STU->SLD self-write reload hazards.
  #pragma clang loop unroll(disable)
  for (int item = 0; item < eff_items; ++item) {
    const int seq = s_i32_ld_g(gen_addr((int5){item, 0, 0, 0, 0}, seq_indices));
    if (seq < 0 || seq >= max_seqs) {
      continue;
    }
    const int owner = seq % ntid;
    if (owner < tid0 || owner >= tid1) {
      continue;
    }

    // Skip if `seq` was already processed (merged) at an earlier item index.
    int seen_earlier = 0;
    #pragma clang loop unroll(disable)
    for (int prev = 0; prev < item; ++prev) {
      if (s_i32_ld_g(gen_addr((int5){prev, 0, 0, 0, 0}, seq_indices)) == seq) {
        seen_earlier = 1;
        break;
      }
    }
    if (seen_earlier != 0) {
      continue;
    }

    // Count total CSR tokens belonging to `seq` across all items [item .. eff_items).
    int seq_tok_total = 0;
    #pragma clang loop unroll(disable)
    for (int j = item; j < eff_items; ++j) {
      if (j != item && s_i32_ld_g(gen_addr((int5){j, 0, 0, 0, 0}, seq_indices)) != seq) {
        continue;
      }
      int tb = s_i32_ld_g(gen_addr((int5){j,     0, 0, 0, 0}, seq_offsets));
      int te = s_i32_ld_g(gen_addr((int5){j + 1, 0, 0, 0, 0}, seq_offsets));
      if (tb < 0) tb = 0;
      if (te > total_tokens) te = total_tokens;
      if (te > tb) {
        seq_tok_total += (te - tb);
      }
    }
    if (seq_tok_total <= 0) {
      continue;
    }

    // Fast path for decode / spec-decode verify (<= 16 tokens for this sequence):
    // deduplicate unique (word_idx, or_mask) in 128B local arrays, then perform
    // strictly ONE read + conditional write per distinct word (zero reloads!).
    if (seq_tok_total <= BITSET_SMALL_DEDUP) {
      int n_uniq = 0;
      #pragma clang loop unroll(disable)
      for (int j = item; j < eff_items; ++j) {
        if (j != item && s_i32_ld_g(gen_addr((int5){j, 0, 0, 0, 0}, seq_indices)) != seq) {
          continue;
        }
        int tb = s_i32_ld_g(gen_addr((int5){j,     0, 0, 0, 0}, seq_offsets));
        int te = s_i32_ld_g(gen_addr((int5){j + 1, 0, 0, 0, 0}, seq_offsets));
        if (tb < 0) tb = 0;
        if (te > total_tokens) te = total_tokens;
        #pragma clang loop unroll(disable)
        for (int t = tb; t < te; ++t) {
          const int tok = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, token_ids));
          if (tok < 0 || tok >= eff_vocab) {
            continue;
          }
          const int w = tok >> 5;
          const unsigned int bit = 1u << ((unsigned int)tok & 31u);
          int found = 0;
          for (int u = 0; u < n_uniq; ++u) {
            if (uniq_w[u] == w) {
              uniq_m[u] |= bit;
              found = 1;
              break;
            }
          }
          if (found == 0 && n_uniq < BITSET_SMALL_DEDUP) {
            uniq_w[n_uniq] = w;
            uniq_m[n_uniq] = bit;
            n_uniq += 1;
          }
        }
      }
      #pragma clang loop unroll(disable)
      for (int u = 0; u < n_uniq; ++u) {
        const int w = uniq_w[u];
        const unsigned int mask = uniq_m[u];
        const unsigned int old_v =
            (unsigned int)s_i32_ld_g(gen_addr((int5){w, seq, 0, 0, 0}, bitset));
        const unsigned int new_v = old_v | mask;
        if (new_v != old_v) {
          s_i32_st_g(gen_addr((int5){w, seq, 0, 0, 0}, bitset), (int)new_v);
        }
      }
      continue;
    }

    // General prefill path: accumulate OR-masks per 2048-word (8 KiB) SLM slice,
    // then apply strictly ONE load + conditional store per touched word.
    #pragma clang loop unroll(disable)
    for (int w_lo = 0; w_lo < active_words; w_lo += BITSET_SLICE_WORDS) {
      const int slice_len = s_i32_min(BITSET_SLICE_WORDS, active_words - w_lo);
      const int w_hi = w_lo + slice_len;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < slice_len; ++k) {
        slm_or[k] = 0u;
      }

      int any_in_slice = 0;
      #pragma clang loop unroll(disable)
      for (int j = item; j < eff_items; ++j) {
        if (j != item && s_i32_ld_g(gen_addr((int5){j, 0, 0, 0, 0}, seq_indices)) != seq) {
          continue;
        }
        int tb = s_i32_ld_g(gen_addr((int5){j,     0, 0, 0, 0}, seq_offsets));
        int te = s_i32_ld_g(gen_addr((int5){j + 1, 0, 0, 0, 0}, seq_offsets));
        if (tb < 0) tb = 0;
        if (te > total_tokens) te = total_tokens;
        #pragma clang loop unroll(disable)
        for (int t = tb; t < te; ++t) {
          const int tok = s_i32_ld_g(gen_addr((int5){t, 0, 0, 0, 0}, token_ids));
          if (tok < 0 || tok >= eff_vocab) {
            continue;
          }
          const int w = tok >> 5;
          if (w >= w_lo && w < w_hi) {
            slm_or[w - w_lo] |= 1u << ((unsigned int)tok & 31u);
            any_in_slice = 1;
          }
        }
      }

      if (any_in_slice == 0) {
        continue;
      }

      #pragma clang loop unroll(disable)
      for (int k = 0; k < slice_len; ++k) {
        const unsigned int mask = slm_or[k];
        if (mask != 0u) {
          const int w = w_lo + k;
          const unsigned int old_v =
              (unsigned int)s_i32_ld_g(gen_addr((int5){w, seq, 0, 0, 0}, bitset));
          const unsigned int new_v = old_v | mask;
          if (new_v != old_v) {
            s_i32_st_g(gen_addr((int5){w, seq, 0, 0, 0}, bitset), (int)new_v);
          }
        }
      }
    }
  }
}

static inline void run_mode_apply_penalty(tensor bitset,
                                          tensor seq_indices,
                                          tensor logits,
                                          int num_rows,
                                          int eff_vocab,
                                          int num_words,
                                          int max_seqs,
                                          int logits_is_f32,
                                          float penalty,
                                          float inv_penalty,
                                          int tid0,
                                          int tid1,
                                          int ntid) {
  if (num_rows <= 0 || eff_vocab <= 0 || penalty <= 0.0f || penalty == 1.0f) {
    return;
  }

  const int logits_cols = get_dim_size(logits, 0);
  const int logits_rows = get_dim_size(logits, 1);
  const int active_cols = s_i32_min(eff_vocab, logits_cols);
  const int active_rows = s_i32_min(num_rows, logits_rows);
  if (active_cols <= 0 || active_rows <= 0) {
    return;
  }

  // Prefer precomputed scalar inv_penalty; pure-VPU Newton-Raphson fallback (0 SFU LUTs).
  const float64 inv_pen_v =
      (inv_penalty > 0.0f)
          ? (float64)inv_penalty
          : ((penalty > 0.0f) ? tpc_rcp_nonneg_f32((float64)penalty) : (float64)1.0f);

  const uint64 lanes    = read_lane_id_4b_b();
  const uint64 lane_bit = v_u32_shl_b((uint64)1u, (int64)(lanes & 31u));

  const int step   = (logits_is_f32 != 0) ? 64 : 128;
  const int chunks = (active_cols + step - 1) / step;
  const int total  = active_rows * chunks;
  const int per    = total / ntid;
  const int rem    = total % ntid;
  const int start  = tid0 * per + s_i32_min(tid0, rem);
  const int end    = tid1 * per + s_i32_min(tid1, rem);

  if (logits_is_f32 == 0) {
    // BF16 in-place path: 128 BF16 (256B cache line) = 4 x uint32_t bitset words.
    #pragma clang loop unroll(disable)
    for (int idx = start; idx < end; ++idx) {
      const int row = idx / chunks;
      const int seq = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, seq_indices));
      if (seq < 0 || seq >= max_seqs) {
        continue;
      }
      const int col   = (idx - row * chunks) << 7;
      const int wbase = col >> 5;
      const unsigned int w0 = load_bitset_word(bitset, wbase + 0, seq, num_words);
      const unsigned int w1 = load_bitset_word(bitset, wbase + 1, seq, num_words);
      const unsigned int w2 = load_bitset_word(bitset, wbase + 2, seq, num_words);
      const unsigned int w3 = load_bitset_word(bitset, wbase + 3, seq, num_words);
      if ((w0 | w1 | w2 | w3) == 0u) {
        // Fast skip: no seen tokens in this 128-token cache line -> zero logit HBM traffic!
        continue;
      }

      const int valid  = s_i32_min(128, active_cols - col);
      const int5 p     = {col, row, 0, 0, 0};
      const bfloat128 raw =
          (valid == 128)
              ? v_bf16_ld_tnsr_b(p, logits, SW_L0CS)
              : v_bf16_ld_tnsr_partial_b(p, logits, (char)(valid - 1), 0, SW_L0CS);
      const float128 xf = convert_bfloat128_to_float128(raw, SW_LINEAR);
      const float64 o0  = ctrl_penalty_64(xf.v1, w0, w1, lanes, lane_bit, penalty, inv_pen_v);
      const float64 o1  = ctrl_penalty_64(xf.v2, w2, w3, lanes, lane_bit, penalty, inv_pen_v);
      const bfloat128 out =
          convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
      if (valid == 128) {
        v_bf16_st_tnsr(p, logits, out);
      } else {
        v_bf16_st_tnsr_partial(p, logits, out, (char)(valid - 1), 0);
      }
    }
    return;
  }

  // FP32 in-place path: 64 FP32 (256B cache line) = 2 x uint32_t bitset words.
  #pragma clang loop unroll(disable)
  for (int idx = start; idx < end; ++idx) {
    const int row = idx / chunks;
    const int seq = s_i32_ld_g(gen_addr((int5){row, 0, 0, 0, 0}, seq_indices));
    if (seq < 0 || seq >= max_seqs) {
      continue;
    }
    const int col   = (idx - row * chunks) << 6;
    const int wbase = col >> 5;
    const unsigned int w0 = load_bitset_word(bitset, wbase + 0, seq, num_words);
    const unsigned int w1 = load_bitset_word(bitset, wbase + 1, seq, num_words);
    if ((w0 | w1) == 0u) {
      continue;
    }

    const int valid = s_i32_min(64, active_cols - col);
    const int5 p    = {col, row, 0, 0, 0};
    const float64 x = (valid == 64)
                          ? v_f32_ld_tnsr_b(p, logits, SW_L0CS)
                          : v_f32_ld_tnsr_partial_b(p, logits, (char)(valid - 1), 0, SW_L0CS);
    const float64 o = ctrl_penalty_64(x, w0, w1, lanes, lane_bit, penalty, inv_pen_v);
    if (valid == 64) {
      v_f32_st_tnsr(p, logits, o);
    } else {
      v_f32_st_tnsr_partial(p, logits, o, (char)(valid - 1), 0);
    }
  }
}

void main(tensor bitset,
          tensor token_ids,
          tensor seq_offsets,
          tensor seq_indices,
          tensor logits,
          int mode,
          int num_items,
          int vocab_size,
          int logits_is_f32,
          float penalty,
          float inv_penalty,
          int num_workers) {
  const int num_words = get_dim_size(bitset, 0);
  const int max_seqs  = get_dim_size(bitset, 1);
  if (num_words <= 0 || max_seqs <= 0) {
    return;
  }

  const int req_words      = (vocab_size > 0) ? ((vocab_size + 31) >> 5) : num_words;
  const int words_to_clear = s_i32_min(num_words, req_words);
  const int max_vocab_bits = (num_words <= 67108863) ? (num_words << 5) : 2147483647;
  const int eff_vocab      = (vocab_size > 0) ? s_i32_min(vocab_size, max_vocab_bits) : 0;

  const int tid0 = get_index_space_offset()[0];
  const int ntid = s_i32_max(1, num_workers);
  const int tid1 = s_i32_min(ntid, tid0 + get_index_space_size()[0]);
  if (tid0 >= tid1) {
    return;
  }

  if (mode == 0) {
    run_mode_clear(bitset, seq_indices, num_items, words_to_clear, max_seqs, tid0, tid1, ntid);
  } else if (mode == 1) {
    run_mode_scatter_set(
        bitset, token_ids, seq_offsets, seq_indices, num_items, eff_vocab, words_to_clear,
        max_seqs, tid0, tid1, ntid);
  } else if (mode == 2) {
    run_mode_apply_penalty(
        bitset, seq_indices, logits, num_items, eff_vocab, num_words, max_seqs,
        logits_is_f32, penalty, inv_penalty, tid0, tid1, ntid);
  }
}
