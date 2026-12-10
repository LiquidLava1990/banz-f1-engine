// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Zero-Host-Sync Async MTP Kernel.
//
// Performs speculative Multi-Token Prediction (MTP) verification, on-device
// MtpState (128-byte ABI) update + KV cursor advancement, next-step token
// handoff, and 24-TPC vectorized BF16 gather of the last accepted hidden row
// so `mtp.layers.0` consumes it in-graph with ZERO host CPU synchronization.
//
// Hardware hygiene guarantees:
//   - Strictly < 64 KiB .text (target < 4 KiB)
//   - Pure VPU/SPU only (ZERO SFU LUTs -> full 64 KiB VLM stays unlocked)
//   - ZERO SW_LANE_k swizzles, ZERO stack/VLM spills
//   - All 24 TPCs compute identical O(K) (K <= 16) verification in scalar regs;
//     only workgroup (index_space_start[0] == 0 && index_space_start[1] == 0)
//     writes `mtp_state_io` and `next_step_input_tokens_out` (zero race);
//     all 24 TPCs split `hidden_dim` in 128-BF16 (256-byte) streaming chunks.
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c mtp_verify_advance_bf16.c -o mtp_verify_advance_bf16.elf
//
// MtpState 128-byte ABI (32 x int32 words):
//   word[0]:      accepted_count     (1 .. K+1, where K in [1, 16])
//   word[1]:      bonus_token_id     (target_argmax_ids[accepted_count - 1])
//   word[2]:      last_accepted_idx  (accepted_count - 1, in 0..K)
//   word[3]:      kv_write_pos_prev  (input base KV position for this step)
//   word[4]:      kv_write_pos_next  (clamped kv_write_pos_prev + accepted_count)
//   word[5]:      eos_hit_flag       (1 if any accepted token == eos or eos2, else 0)
//   word[6]:      step_seq_id        (incremented by 1 on-device)
//   word[7]:      num_draft_k        (K clamped to [1, 16])
//   word[8..23]:  accepted_tokens[16] (accepted tokens contiguously, padded with -1;
//                                      for K=16 full accept (17 tokens), words 8..23 hold
//                                      tokens 0..15 and word[1] holds token 16)
//   word[24..31]: reserved[8]        (preserved from prev_mtp_state_in for rng_state, spec stats, etc.)
//
// Tensor 0 (target_argmax_ids):          INT32 [K + 1]
// Tensor 1 (draft_token_ids):            INT32 [K]
// Tensor 2 (hidden_states_bf16):         BF16  [hidden_dim, K + 1] (dim0=hidden_dim, dim1=pos)
// Tensor 3 (prev_mtp_state_in):          INT32 [32]                (128B read-only: slot[N & 1])
// Tensor 4 (mtp_state_io):               INT32 [32]                (128B write:     slot[(N+1) & 1]; may alias prev_mtp_state_in)
// Tensor 5 (mtp_selected_hidden_out):    BF16  [hidden_dim, 1]     (dim0=hidden_dim, dim1=0)
// Tensor 6 (next_step_input_tokens_out): INT32 [1]                 (bonus_token_id for mtp.layers.0)
// SRF 0 (num_draft_k):                   int   (clamped to [1, 16])
// SRF 1 (hidden_dim):                    int   (hidden state width in BF16 elements)
// SRF 2 (eos_token_id):                  int   (primary EOS token ID; < 0 disables)
// SRF 3 (eos_token_id_2):                int   (secondary EOS token ID; < 0 disables)
// SRF 4 (max_seq_len):                   int   (KV cursor upper clamp; <= 0 disables)

void main(tensor target_argmax_ids,
          tensor draft_token_ids,
          tensor hidden_states_bf16,
          tensor prev_mtp_state_in,
          tensor mtp_state_io,
          tensor mtp_selected_hidden_out,
          tensor next_step_input_tokens_out,
          int num_draft_k,
          int hidden_dim,
          int eos_token_id,
          int eos_token_id_2,
          int max_seq_len) {
  const int5 index_space_start = get_index_space_offset();
  const int5 index_space_end   = index_space_start + get_index_space_size();

  // Clamp draft depth K to [1, 16].
  int k = num_draft_k;
  if (k < 1) {
    k = 1;
  } else if (k > 16) {
    k = 16;
  }

  // Phase 1: Deterministic O(K) speculative verification in scalar registers on all 24 TPCs.
  // Zero local arrays -> zero stack/VLM spills.
  int accepted_count = 0;
  int bonus_token_id = 0;
  int eos_hit        = 0;
  int matched_all    = 1;

  for (int i = 0; i < k; ++i) {
    const int t_tok = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, target_argmax_ids));
    const int d_tok = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, draft_token_ids));
    const int is_eos = ((eos_token_id >= 0 && t_tok == eos_token_id) ||
                        (eos_token_id_2 >= 0 && t_tok == eos_token_id_2))
                           ? 1
                           : 0;

    if (t_tok != d_tok) {
      // Mismatch at position i: accept target correction t_tok and stop.
      accepted_count = i + 1;
      bonus_token_id = t_tok;
      eos_hit        = is_eos;
      matched_all    = 0;
      break;
    }

    if (is_eos != 0) {
      // EOS hit mid-draft: truncate cleanly at position i (inclusive) and set eos_hit_flag.
      accepted_count = i + 1;
      bonus_token_id = t_tok;
      eos_hit        = 1;
      matched_all    = 0;
      break;
    }
  }

  if (matched_all != 0) {
    // All K draft tokens matched without EOS: accept K draft tokens + 1 bonus token.
    const int b_tok = s_i32_ld_g(gen_addr((int5){k, 0, 0, 0, 0}, target_argmax_ids));
    accepted_count  = k + 1;
    bonus_token_id  = b_tok;
    if ((eos_token_id >= 0 && b_tok == eos_token_id) ||
        (eos_token_id_2 >= 0 && b_tok == eos_token_id_2)) {
      eos_hit = 1;
    }
  }

  const int last_accepted_idx = accepted_count - 1;

  // Phase 2: Single-core write of 128-byte MtpState + next_step_input_tokens_out (zero race).
  // Reads cursor & step counter from `prev_mtp_state_in` (step N's slot[N & 1]) and writes
  // step N+1's result to `mtp_state_io` (slot[(N+1) & 1]), fixing depth-2 ring chaining.
  if (index_space_start[0] == 0 && index_space_start[1] == 0) {
    const int old_kv_prev = s_i32_ld_g(gen_addr((int5){3, 0, 0, 0, 0}, prev_mtp_state_in));
    const int old_kv_next = s_i32_ld_g(gen_addr((int5){4, 0, 0, 0, 0}, prev_mtp_state_in));
    const int old_step_id = s_i32_ld_g(gen_addr((int5){6, 0, 0, 0, 0}, prev_mtp_state_in));

    // Read words 24..31 before any write so aliasing prev_mtp_state_in == mtp_state_io is safe.
    int res_words[8];
    for (int r = 0; r < 8; ++r) {
      res_words[r] = s_i32_ld_g(gen_addr((int5){24 + r, 0, 0, 0, 0}, prev_mtp_state_in));
    }

    // On initial seed (old_step_id == 0), allow host to seed either (prev=P, next=0) or
    // (prev=P, next=P). On all chained steps (old_step_id > 0), strictly chain from old_kv_next.
    int kv_base = (old_step_id == 0) ? s_i32_max(old_kv_prev, old_kv_next) : old_kv_next;
    if (kv_base < 0) {
      kv_base = 0;
    }

    int kv_next;
    if (max_seq_len > 0) {
      if (kv_base >= max_seq_len) {
        kv_next = max_seq_len;
      } else if (accepted_count > max_seq_len - kv_base) {
        kv_next = max_seq_len;
      } else {
        kv_next = kv_base + accepted_count;
      }
    } else {
      kv_next = kv_base + accepted_count;
    }

    // Header words 0..7
    s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, mtp_state_io), accepted_count);
    s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, mtp_state_io), bonus_token_id);
    s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, mtp_state_io), last_accepted_idx);
    s_i32_st_g(gen_addr((int5){3, 0, 0, 0, 0}, mtp_state_io), kv_base);
    s_i32_st_g(gen_addr((int5){4, 0, 0, 0, 0}, mtp_state_io), kv_next);
    s_i32_st_g(gen_addr((int5){5, 0, 0, 0, 0}, mtp_state_io), eos_hit);
    s_i32_st_g(gen_addr((int5){6, 0, 0, 0, 0}, mtp_state_io), old_step_id + 1);
    s_i32_st_g(gen_addr((int5){7, 0, 0, 0, 0}, mtp_state_io), k);

    // Words 8..23: accepted_tokens[16] contiguously, padded with -1.
    const int n_write = s_i32_min(accepted_count, 16);
    for (int i = 0; i < 16; ++i) {
      int tok_out = -1;
      if (i < n_write) {
        tok_out = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, target_argmax_ids));
      }
      s_i32_st_g(gen_addr((int5){8 + i, 0, 0, 0, 0}, mtp_state_io), tok_out);
    }

    // Words 24..31: carry reserved[8] (e.g. rng_state, spec stats) forward from prev slot.
    for (int r = 0; r < 8; ++r) {
      s_i32_st_g(gen_addr((int5){24 + r, 0, 0, 0, 0}, mtp_state_io), res_words[r]);
    }

    // Next-step token handoff for immediate mtp.layers.0 embedding lookup.
    s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, next_step_input_tokens_out), bonus_token_id);
  }

  // Phase 3: All 24 TPCs split `hidden_dim` in 128-BF16 (256-byte) chunks to gather
  // `hidden_states_bf16[:, last_accepted_idx] -> mtp_selected_hidden_out[:, 0]`.
  if (hidden_dim > 0) {
    const int total_chunks = (hidden_dim + 127) >> 7;
    int c                  = index_space_start[0];
    const int c_end        = s_i32_min(index_space_end[0], total_chunks);

    // 4x unrolled streaming fast path (1024 bytes / iteration, SW_L0CS for l0cd streaming).
    for (; c + 3 < c_end; c += 4) {
      const int col0 = c << 7;
      if (col0 + 512 > hidden_dim) {
        break;
      }
      const bfloat128 v0 =
          v_bf16_ld_tnsr_b((int5){col0,       last_accepted_idx, 0, 0, 0}, hidden_states_bf16, SW_L0CS);
      const bfloat128 v1 =
          v_bf16_ld_tnsr_b((int5){col0 + 128, last_accepted_idx, 0, 0, 0}, hidden_states_bf16, SW_L0CS);
      const bfloat128 v2 =
          v_bf16_ld_tnsr_b((int5){col0 + 256, last_accepted_idx, 0, 0, 0}, hidden_states_bf16, SW_L0CS);
      const bfloat128 v3 =
          v_bf16_ld_tnsr_b((int5){col0 + 384, last_accepted_idx, 0, 0, 0}, hidden_states_bf16, SW_L0CS);

      v_bf16_st_tnsr((int5){col0,       0, 0, 0, 0}, mtp_selected_hidden_out, v0);
      v_bf16_st_tnsr((int5){col0 + 128, 0, 0, 0, 0}, mtp_selected_hidden_out, v1);
      v_bf16_st_tnsr((int5){col0 + 256, 0, 0, 0, 0}, mtp_selected_hidden_out, v2);
      v_bf16_st_tnsr((int5){col0 + 384, 0, 0, 0, 0}, mtp_selected_hidden_out, v3);
    }

    // Remaining full 128-BF16 chunks + partial tail (< 128 elements).
    for (; c < c_end; ++c) {
      const int col   = c << 7;
      const int valid = s_i32_min(128, hidden_dim - col);
      if (valid == 128) {
        const bfloat128 v =
            v_bf16_ld_tnsr_b((int5){col, last_accepted_idx, 0, 0, 0}, hidden_states_bf16, SW_L0CS);
        v_bf16_st_tnsr((int5){col, 0, 0, 0, 0}, mtp_selected_hidden_out, v);
      } else if (valid > 0) {
        const char cnt = (char)(valid - 1);
        const bfloat128 v = v_bf16_ld_tnsr_partial_b(
            (int5){col, last_accepted_idx, 0, 0, 0}, hidden_states_bf16, cnt, 0, SW_L0CS);
        v_bf16_st_tnsr_partial((int5){col, 0, 0, 0, 0}, mtp_selected_hidden_out, v, cnt, 0);
      }
    }
  }
}
