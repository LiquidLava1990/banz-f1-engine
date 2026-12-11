// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C On-Device In-Place BF16 Penalty Kernel
// (`banz_apply_penalties_bf16`).
//
// Applies standard OpenAI / Anthropic / CTRL repetition_penalty, frequency_penalty, and
// presence_penalty directly in-place on device BF16 logits `[V_shard, B]` using a compact
// per-slot deduplicated `(token_ids[K_pen, B], counts[K_pen, B])` table strictly BEFORE
// `banz_topk64_bf16` runs.
//
// Eliminates the full-vocab PCIe D2H fallback whenever penalties are enabled:
//   - H2D penalty table: only `8 * K_pen * B` bytes (e.g., 8 KiB for B=1, K_pen=1024)
//     vs transferring 496.6 KiB/row (Qwen4 V=248,320) or 309.8 KiB/row (GLM-5.3 V=154,880) D2H!
//   - Works natively for both TP1 (`vocab_offset = 0`) and TP-sharded LM heads
//     (`vocab_offset = geom.vocab_base`, `vocab_shard = geom.vocab_local`): each rank
//     automatically modifies only token IDs falling in `[vocab_offset, vocab_offset + vocab_shard)`.
//   - Supports BOTH uniform batch penalties (`use_per_slot_params == 0`, scalar SRFs 4..7) AND
//     heterogeneous continuous-batching per-slot penalties (`use_per_slot_params == 1`, reading
//     `{rep, inv_rep, freq, pres}` per row from Tensor 3 `slot_params[4, B]`).
//
// Direct-SCAL Gaudi 2 TPC-C Hygiene Invariants:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs; full 64 KiB VLM unlocked; Direct-SCAL safe).
//   - ZERO division / reciprocal in TPC-C (host passes precomputed `inv_rep = 1.0f / rep`).
//   - `.rodata == 0` bytes.
//   - ZERO VRF / SLM spills (`st_l_v=0`, `ld_l_v=0`, `st_l=0`, `ld_l=0`).
//   - ZERO `SW_L0CS` on stores; explicit `cache_invalidate` at entry and `cache_flush(0)` on exit.
//   - Tiny `.text` (< 4 KiB, well under 64 KiB TPC L1 I-cache).
//   - Caller packs `box_size[0]` to a multiple of `128 / gcd(vocab_shard, 128)` so no two TPCs
//     ever touch the same 256-byte HBM cache line of `logits`.
//
// Exact Penalty Math (per valid unique `(tid, cnt)` entry with `cnt > 0` and finite BF16 logit):
//   1) `repetition_penalty != 1.0f`:
//        logit = (logit > 0.0f) ? (logit * inv_rep) : (logit * rep)
//   2) `frequency_penalty != 0.0f`:
//        logit -= freq * float(cnt)
//   3) `presence_penalty != 0.0f`:
//        logit -= pres
//   4) Convert back to BF16 via `SW_RHNE` (round-to-nearest-even) and store in-place.
//   Non-finite logits (`NaN`, `+Inf`, `-Inf`) are preserved untouched.
//   Invalid/padding token IDs (`tid < vocab_offset` or `tid >= vocab_offset + vocab_shard`)
//   and non-positive counts (`cnt <= 0`) are skipped cleanly.
//
// Tensor ABI (4 tensors):
//   Tensor 0 (`logits`):      BF16  [V_shard, num_rows]  in-place BF16 logits
//   Tensor 1 (`token_ids`):   INT32 [K_pen,   num_rows]  deduplicated global token IDs (-1 = pad)
//   Tensor 2 (`counts`):      INT32 [K_pen,   num_rows]  occurrence counts per token (<= 0 = skip)
//   Tensor 3 (`slot_params`): FP32  [4,       num_rows]  row r = {rep, inv_rep, freq, pres}
//                                                        (when use_per_slot_params == 1), OR
//                             FP32  [1] dummy            (when use_per_slot_params == 0)
//
// SRF ABI (9 scalar arguments):
//   SRF 0 (`num_rows`):            int    B >= 1
//   SRF 1 (`vocab_shard`):         int    V_shard >= 1
//   SRF 2 (`vocab_offset`):        int    global base token ID (>= 0; 0 for TP1)
//   SRF 3 (`k_pen`):               int    compact table width K_pen >= 1
//   SRF 4 (`rep_penalty`):         float  CTRL repetition penalty (1.0f disables; > 0.0f)
//   SRF 5 (`inv_rep_penalty`):     float  precomputed 1.0f / rep_penalty (zero div/LUT!)
//   SRF 6 (`freq_penalty`):        float  OpenAI frequency penalty (0.0f disables)
//   SRF 7 (`pres_penalty`):        float  OpenAI presence penalty (0.0f disables)
//   SRF 8 (`use_per_slot_params`): int    0 = use SRFs 4..7; 1 = load per-row from slot_params
//
// Index space:
//   dim 0 = row in [0, num_rows)
//
// Compile (never pass -tpc-fma-opt):
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_apply_penalties_bf16.c -o banz_apply_penalties_bf16.o

static inline unsigned int pen_bf16_as_u16(bfloat b) {
  union {
    bfloat b;
    unsigned short u;
  } v;
  v.b = b;
  return (unsigned int)v.u;
}

static inline unsigned int pen_f32_as_u32(float f) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = f;
  return v.u;
}

static inline int pen_is_finite_f32(float f) {
  return ((pen_f32_as_u32(f) & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

void main(tensor logits,
          tensor token_ids,
          tensor counts,
          tensor slot_params,
          int num_rows,
          int vocab_shard,
          int vocab_offset,
          int k_pen,
          float rep_penalty,
          float inv_rep_penalty,
          float freq_penalty,
          float pres_penalty,
          int use_per_slot_params) {
  // Fail-closed scalar & tensor dimension validation.
  if (num_rows <= 0 || vocab_shard <= 0 || vocab_offset < 0 || k_pen <= 0) {
    return;
  }
  if (use_per_slot_params != 0 && use_per_slot_params != 1) {
    return;
  }

  const unsigned int u_rows  = (unsigned int)num_rows;
  const unsigned int u_vocab = (unsigned int)vocab_shard;
  const unsigned int u_kpen  = (unsigned int)k_pen;

  if (get_dim_size(logits, 0) < u_vocab ||
      get_dim_size(logits, 1) < u_rows ||
      get_dim_size(token_ids, 0) < u_kpen ||
      get_dim_size(token_ids, 1) < u_rows ||
      get_dim_size(counts, 0) < u_kpen ||
      get_dim_size(counts, 1) < u_rows) {
    return;
  }
  if (use_per_slot_params == 1) {
    if (get_dim_size(slot_params, 0) < 4u ||
        get_dim_size(slot_params, 1) < u_rows) {
      return;
    }
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_begin = s_i32_max(beg[0], 0);
  const int r_end   = s_i32_min(end[0], num_rows);
  if (r_begin >= r_end) {
    return;
  }

  // Ensure fresh scalar D-cache reads of HBM buffers written by prior MME/DMA ops.
  cache_invalidate(SW_D | SW_RST_D_PREF);

  int did_write = 0;

  #pragma clang loop unroll(disable)
  for (int row = r_begin; row < r_end; ++row) {
    float eff_rep     = rep_penalty;
    float eff_inv_rep = inv_rep_penalty;
    float eff_freq    = freq_penalty;
    float eff_pres    = pres_penalty;

    if (use_per_slot_params == 1) {
      eff_rep     = s_f32_ld_g(gen_addr((int5){0, row, 0, 0, 0}, slot_params));
      eff_inv_rep = s_f32_ld_g(gen_addr((int5){1, row, 0, 0, 0}, slot_params));
      eff_freq    = s_f32_ld_g(gen_addr((int5){2, row, 0, 0, 0}, slot_params));
      eff_pres    = s_f32_ld_g(gen_addr((int5){3, row, 0, 0, 0}, slot_params));
    }

    // Sanitize penalty parameters (fail-closed on NaN/Inf/non-positive rep).
    const int rep_valid = pen_is_finite_f32(eff_rep) &&
                          pen_is_finite_f32(eff_inv_rep) &&
                          (eff_rep > 0.0f) &&
                          (eff_inv_rep > 0.0f);
    if (!rep_valid) {
      eff_rep     = 1.0f;
      eff_inv_rep = 1.0f;
    }
    if (!pen_is_finite_f32(eff_freq)) {
      eff_freq = 0.0f;
    }
    if (!pen_is_finite_f32(eff_pres)) {
      eff_pres = 0.0f;
    }

    const int do_rep  = (eff_rep != 1.0f) ? 1 : 0;
    const int do_freq = (eff_freq != 0.0f) ? 1 : 0;
    const int do_pres = (eff_pres != 0.0f) ? 1 : 0;
    if ((do_rep | do_freq | do_pres) == 0) {
      continue;
    }

    #pragma clang loop unroll(disable)
    for (int k = 0; k < k_pen; ++k) {
      const int tid = s_i32_ld_g(gen_addr((int5){k, row, 0, 0, 0}, token_ids));
      if (tid < vocab_offset) {
        continue;
      }
      const unsigned int loc = (unsigned int)(tid - vocab_offset);
      if (loc >= u_vocab) {
        continue;
      }
      const int cnt = s_i32_ld_g(gen_addr((int5){k, row, 0, 0, 0}, counts));
      if (cnt <= 0) {
        continue;
      }

      const int5 l_coord = (int5){(int)loc, row, 0, 0, 0};
      const bfloat raw_bf = s_bf16_ld_g(gen_addr(l_coord, logits));
      const unsigned int raw_bits = pen_bf16_as_u16(raw_bf);

      // Preserve NaN, +Inf, and -Inf untouched (matches Qwen4 & GLM-5.3 host semantics).
      if ((raw_bits & 0x7F80u) == 0x7F80u) {
        continue;
      }

      float val = s_convert_bf16_to_f32(raw_bf);
      if (do_rep != 0) {
        val = (val > 0.0f) ? (val * eff_inv_rep) : (val * eff_rep);
      }
      if (do_freq != 0) {
        val -= eff_freq * s_convert_i32_to_f32(cnt, SW_RHNE);
      }
      if (do_pres != 0) {
        val -= eff_pres;
      }

      const bfloat out_bf = s_convert_f32_to_bf16(val, SW_RHNE);
      s_bf16_st_g(gen_addr(l_coord, logits), out_bf);
      did_write = 1;
    }
  }

  // Flush dirty scalar D-cache lines to L2/HBM so immediately-following `banz_topk64_bf16`
  // sees every penalized BF16 logit coherently.
  if (did_write != 0) {
    cache_flush(0);
  }
}
