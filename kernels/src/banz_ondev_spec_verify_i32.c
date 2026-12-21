// SPDX-License-Identifier: Apache-2.0
// On-Device Speculative Verification & PCIe Completion Ring Publisher
// (`kernels/src/banz_ondev_spec_verify_i32.c`).
//
// Model-agnostic 1-TPC speculative verification kernel shared across DeepSeek and Qwen4.
// Runs directly on-device after `lm_head` argmax / sampled token selection for up to
// `B <= 24` active batch slots and draft block size `K <= 7` (up to `K + 1` target tokens
// per slot), supporting:
//   - Greedy verification (`mode == 0`), matching host `SpecDecoder::accept_greedy` bit-for-bit
//   - Lossless stochastic rejection sampling (`mode == 1`), exact IEEE-754 `u * p_d < p_t`
//     with `p_t >= p_d` fast accept and zero division / zero SFU LUTs
//   - Per-slot mixed greedy/stochastic dispatch (`mode == 2`, `slot_meta[3, b]` bit 1)
//   - EOS early-stop, inactive slot preservation, and `draft_len == 0..K`
//   - Lock-free PCIe host completion ring packet publication (`cache_flush(0)` BEFORE & AFTER
//     writing the sentinel `step_seq` word so the host polls asynchronously with zero GPU stall)
//
// Tensors (9 tensors, dim 0 fastest):
//   0 draft_ids      INT32 [K, B]     Proposed draft token IDs per active slot
//   1 target_ids     INT32 [K+1, B]   Target greedy or pre-drawn residual/bonus token IDs
//   2 target_probs   FP32  [K, B]     Optional p_target(draft_i) for stochastic mode (`mode != 0`)
//   3 draft_probs    FP32  [K, B]     Optional p_draft(draft_i) for stochastic mode (`mode != 0`)
//   4 rand_u         FP32  [K, B]     Optional uniform [0, 1) draws for stochastic mode (`mode != 0`)
//   5 slot_meta      INT32 [4, B]     [0]=cur_pos, [1]=draft_len (0..K), [2]=eos_id (<0 disables),
//                                     [3]=flags (bit0=active, bit1=stochastic)
//   6 out_slot_meta  INT32 [4, B]     [0]=new_pos, [1]=accept_cnt (0 if inactive, else 1..L+1),
//                                     [2]=bonus_or_reject_tok (-1 if inactive or EOS on draft),
//                                     [3]=hit_eos (0 or 1)
//   7 out_emitted    INT32 [K+1, B]   Exact emitted tokens per slot, padded with -1
//   8 host_pkt       INT32 [8/10/11, B]     PCIe host-mapped completion ring packet per slot:
//                                       [0]    = step_seq (sentinel written last after flush)
//                                       [1]    = accept_cnt
//                                       [2..7] = emitted_tok[0..5] (padded with -1)
//                                     Optional extended words if dim0 >= 9/10/11:
//                                       [8]    = emitted_tok[6] (bonus token when K==6 full accept)
//                                       [9]    = hit_eos (0 or 1)
//                                       [10]   = emitted_tok[7] (full acceptance with K==7)
//
// SRFs (5 scalar arguments):
//   0 batch_size     int   Active batch slot count B (clamped to 1..24)
//   1 max_k          int   Draft block size K (clamped to 0..7)
//   2 mode           int   0=greedy, 1=stochastic all slots, 2=per-slot via slot_meta[3] bit1
//   3 step_seq       int   Monotonic step sequence sentinel written to host_pkt[0, b]
//   4 flags          int   bit0 (1): SPEC_KFLAG_SKIP_HOST_PKT (skip PCIe host_pkt stores)
//
// Index Space / Grid Geometry:
//   `grid = {1, 1, 1}`, `box = {1, 1, 1}` (single TPC, 28 B SLM, 0 B VLM).
//
// Hardware Hygiene:
//   `.text <= 24 KiB`, `.rodata = 0 B`, `.tpc_metadata[4] = 0x00` (0 SFU LUTs),
//   0 B VLM (0 spills), 0 `SW_L0CS` stores, explicit `cache_flush(0)` before & after
//   writing `host_pkt[0, b] = step_seq`.

#pragma clang fp contract(off)

#define SPEC_VERIFY_MAX_SLOTS       24
#define SPEC_VERIFY_MAX_K           7
#define SPEC_VERIFY_MAX_EMIT        8

#define SPEC_VERIFY_MODE_GREEDY     0
#define SPEC_VERIFY_MODE_STOCHASTIC 1
#define SPEC_VERIFY_MODE_PER_SLOT   2

#define SPEC_SLOT_FLAG_ACTIVE       (1 << 0)
#define SPEC_SLOT_FLAG_STOCHASTIC   (1 << 1)

#define SPEC_KFLAG_SKIP_HOST_PKT    (1 << 0)

// 28 B static SLM scratch for current slot's emitted tokens (0 B VLM, 0 spills, 0 .rodata).
static __local__ int g_spec_emit[SPEC_VERIFY_MAX_EMIT];

static inline int spec_stochastic_accept(tensor target_probs,
                                         tensor draft_probs,
                                         tensor rand_u,
                                         const int j,
                                         const int b) {
  const int5 at = {j, b, 0, 0, 0};
  const unsigned int pt_u = (unsigned int)s_i32_ld_g(gen_addr(at, target_probs));
  const unsigned int pd_u = (unsigned int)s_i32_ld_g(gen_addr(at, draft_probs));
  // Require strictly positive finite FP32 probabilities: bits in [0x00000001, 0x7F7FFFFF].
  if ((pt_u - 1u) >= 0x7F7FFFFFu) return 0;
  if ((pd_u - 1u) >= 0x7F7FFFFFu) return 0;

  const unsigned int u_u = (unsigned int)s_i32_ld_g(gen_addr(at, rand_u));
  // Require finite u in [0, 1): +0.0f..nextafter(1.0f, 0.0f) or -0.0f.
  if (!(u_u < 0x3F800000u || u_u == 0x80000000u)) return 0;

  // Unsigned bit order matches IEEE-754 order on positive finite floats: p_t >= p_d => accept.
  if (pt_u >= pd_u) return 1;
  // u == +/-0.0f with p_t > 0 => accept.
  if ((u_u & 0x7FFFFFFFu) == 0u) return 1;

  const float pt = s_f32_ld_g(gen_addr(at, target_probs));
  const float pd = s_f32_ld_g(gen_addr(at, draft_probs));
  const float u  = s_f32_ld_g(gen_addr(at, rand_u));
  return ((u * pd) < pt) ? 1 : 0;
}

void main(tensor draft_ids,
          tensor target_ids,
          tensor target_probs,
          tensor draft_probs,
          tensor rand_u,
          tensor slot_meta,
          tensor out_slot_meta,
          tensor out_emitted,
          tensor host_pkt,
          int batch_size,
          int max_k,
          int mode,
          int step_seq,
          int flags) {
  const int5 beg = get_index_space_offset();
  if (beg[0] != 0 || beg[1] != 0 || beg[2] != 0) return;

  if (batch_size <= 0) return;
  if (mode < SPEC_VERIFY_MODE_GREEDY || mode > SPEC_VERIFY_MODE_PER_SLOT) return;

  int b_eff = s_i32_min(batch_size, SPEC_VERIFY_MAX_SLOTS);
  b_eff = s_i32_min(b_eff, (int)get_dim_size(target_ids, 1));
  b_eff = s_i32_min(b_eff, (int)get_dim_size(slot_meta, 1));
  b_eff = s_i32_min(b_eff, (int)get_dim_size(out_slot_meta, 1));
  b_eff = s_i32_min(b_eff, (int)get_dim_size(out_emitted, 1));

  const int write_host = ((flags & SPEC_KFLAG_SKIP_HOST_PKT) == 0) ? 1 : 0;
  const int hp_d0      = write_host ? (int)get_dim_size(host_pkt, 0) : 0;
  if (write_host) {
    b_eff = s_i32_min(b_eff, (int)get_dim_size(host_pkt, 1));
  }
  if (b_eff <= 0) return;

  const int sm_d0   = (int)get_dim_size(slot_meta, 0);
  const int osm_d0  = (int)get_dim_size(out_slot_meta, 0);
  const int tgt_d0  = (int)get_dim_size(target_ids, 0);
  const int emit_d0 = s_i32_min((int)get_dim_size(out_emitted, 0), SPEC_VERIFY_MAX_EMIT);
  if (sm_d0 < 4 || osm_d0 < 4 || tgt_d0 < 1 || emit_d0 < 1) return;

  int k_eff = max_k;
  if (k_eff < 0) k_eff = 0;
  if (k_eff > SPEC_VERIFY_MAX_K) k_eff = SPEC_VERIFY_MAX_K;
  k_eff = s_i32_min(k_eff, tgt_d0 - 1);
  k_eff = s_i32_min(k_eff, emit_d0 - 1);
  if (k_eff > 0) {
    k_eff = s_i32_min(k_eff, (int)get_dim_size(draft_ids, 0));
    b_eff = s_i32_min(b_eff, (int)get_dim_size(draft_ids, 1));
    if (mode != SPEC_VERIFY_MODE_GREEDY) {
      k_eff = s_i32_min(k_eff, (int)get_dim_size(target_probs, 0));
      k_eff = s_i32_min(k_eff, (int)get_dim_size(draft_probs, 0));
      k_eff = s_i32_min(k_eff, (int)get_dim_size(rand_u, 0));
      b_eff = s_i32_min(b_eff, (int)get_dim_size(target_probs, 1));
      b_eff = s_i32_min(b_eff, (int)get_dim_size(draft_probs, 1));
      b_eff = s_i32_min(b_eff, (int)get_dim_size(rand_u, 1));
    }
  }
  if (b_eff <= 0) return;

  // Pass 1: Verify every slot, write device metadata + emitted tokens, and write all
  // non-sentinel `host_pkt` payload words (`[1..7]` and optional `[8..9]`).
  #pragma clang loop unroll(disable)
  for (int b = 0; b < b_eff; ++b) {
    const int cur_pos    = s_i32_ld_g(gen_addr((int5){0, b, 0, 0, 0}, slot_meta));
    const int draft_len  = s_i32_ld_g(gen_addr((int5){1, b, 0, 0, 0}, slot_meta));
    const int eos_id     = s_i32_ld_g(gen_addr((int5){2, b, 0, 0, 0}, slot_meta));
    const int slot_flags = s_i32_ld_g(gen_addr((int5){3, b, 0, 0, 0}, slot_meta));

    #pragma clang loop unroll(disable)
    for (int i = 0; i < SPEC_VERIFY_MAX_EMIT; ++i) {
      g_spec_emit[i] = -1;
    }

    int new_pos    = cur_pos;
    int accept_cnt = 0;
    int bonus_tok  = -1;
    int hit_eos    = 0;

    if ((slot_flags & SPEC_SLOT_FLAG_ACTIVE) != 0) {
      int len = draft_len;
      if (len < 0) len = 0;
      if (len > k_eff) len = k_eff;

      const int use_stoch =
          (mode == SPEC_VERIFY_MODE_STOCHASTIC) ||
          ((mode == SPEC_VERIFY_MODE_PER_SLOT) && ((slot_flags & SPEC_SLOT_FLAG_STOCHASTIC) != 0));

      int accepted_drafts = 0;
      #pragma clang loop unroll(disable)
      for (int j = 0; j < len; ++j) {
        const int d_tok = s_i32_ld_g(gen_addr((int5){j, b, 0, 0, 0}, draft_ids));
        int ok = 0;
        if (d_tok >= 0) {
          if (use_stoch) {
            ok = spec_stochastic_accept(target_probs, draft_probs, rand_u, j, b);
          } else {
            const int t_tok = s_i32_ld_g(gen_addr((int5){j, b, 0, 0, 0}, target_ids));
            ok = (t_tok >= 0 && t_tok == d_tok) ? 1 : 0;
          }
        }
        if (!ok) break;
        g_spec_emit[accepted_drafts] = d_tok;
        ++accepted_drafts;
        if (eos_id >= 0 && d_tok == eos_id) {
          hit_eos = 1;
          break;
        }
      }

      if (hit_eos) {
        accept_cnt = accepted_drafts;
        bonus_tok  = -1;
      } else {
        const int final_tok = s_i32_ld_g(gen_addr((int5){accepted_drafts, b, 0, 0, 0}, target_ids));
        g_spec_emit[accepted_drafts] = final_tok;
        accept_cnt = accepted_drafts + 1;
        bonus_tok  = final_tok;
        if (eos_id >= 0 && final_tok == eos_id) {
          hit_eos = 1;
        }
      }
      new_pos = cur_pos + accept_cnt;
    }

    s_i32_st_g(gen_addr((int5){0, b, 0, 0, 0}, out_slot_meta), new_pos);
    s_i32_st_g(gen_addr((int5){1, b, 0, 0, 0}, out_slot_meta), accept_cnt);
    s_i32_st_g(gen_addr((int5){2, b, 0, 0, 0}, out_slot_meta), bonus_tok);
    s_i32_st_g(gen_addr((int5){3, b, 0, 0, 0}, out_slot_meta), hit_eos);

    #pragma clang loop unroll(disable)
    for (int i = 0; i < emit_d0; ++i) {
      s_i32_st_g(gen_addr((int5){i, b, 0, 0, 0}, out_emitted), g_spec_emit[i]);
    }

    if (write_host && hp_d0 >= 8) {
      s_i32_st_g(gen_addr((int5){1, b, 0, 0, 0}, host_pkt), accept_cnt);
      #pragma clang loop unroll(disable)
      for (int i = 0; i < 6; ++i) {
        s_i32_st_g(gen_addr((int5){2 + i, b, 0, 0, 0}, host_pkt), g_spec_emit[i]);
      }
      if (hp_d0 >= 9) {
        s_i32_st_g(gen_addr((int5){8, b, 0, 0, 0}, host_pkt), g_spec_emit[6]);
      }
      if (hp_d0 >= 11) {
        s_i32_st_g(gen_addr((int5){10, b, 0, 0, 0}, host_pkt), g_spec_emit[7]);
      }
      if (hp_d0 >= 10) {
        s_i32_st_g(gen_addr((int5){9, b, 0, 0, 0}, host_pkt), hit_eos);
      }
    }
  }

  // Drain all device output stores and PCIe host payload words BEFORE publishing sentinel `step_seq`.
  cache_flush(0);

  if (write_host && hp_d0 >= 1) {
    #pragma clang loop unroll(disable)
    for (int b = b_eff - 1; b >= 0; --b) {
      s_i32_st_g(gen_addr((int5){0, b, 0, 0, 0}, host_pkt), step_seq);
    }
    cache_flush(0);
  }
}
