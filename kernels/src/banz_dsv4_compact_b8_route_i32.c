// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: On-Device Zero-Host-Sync CompactMoE Route Bucketing Kernel for 8-User Decode
// (`banz_dsv4_compact_b8_route_i32.c`).
//
// Eliminates the per-layer host D2H -> CPU bucketing -> H2D -> temp-chain compile round-trip
// in `banz_dsv41_compact_moe.hpp` for multi-user decode (`b = 16..128`, e.g. 8-user `b = 48`).
//
// Runs 100% on-device (ZERO host PCIe stores, ZERO host mailbox) ahead of `banz_patch_mme_ecb.o`:
//   1. Filters `topk_ids[top_k, R]` + `topk_w[top_k, R]` to this rank's local experts
//      (contiguous `[rank*n_local ..)` or strided `eid % world == rank, eid / world`), skipping
//      masked rows (`positions[r] < 0` when `CB8_ROUTE_FLAG_CHECK_POS`), invalid `eid < 0`,
//      and non-positive / NaN weights.
//   2. Packs active local experts in strictly ascending local expert ID order into lossless
//      fixed-cap wave slots `s in [0, max_slots)` (splitting any expert with `cnt > cap` across
//      `ceil(cnt / cap)` consecutive slots so ZERO tokens are dropped).
//   3. Writes `wave_eid[0..n_used-1]` = local expert IDs and pads `wave_eid[n_used..max_slots-1] = -1`
//      directly into HBM so `banz_patch_mme_ecb.o` activates used MME wave slots and asserts
//      hardware `NULL_DESC` on all unused slots in ~10 ns with zero host sync.
//   4. Writes `slot_tok[0..cap-1, s]` (padded `-1`), `slot_w[0..cap-1, s]` (padded `0.0f`),
//      `wave_cnt[s]` (active rows per slot, padded `0`), and `wave_meta[0..3]` =
//      `{n_used, total_routed, overflow_flag, CB8_ROUTE_ABI_MAGIC}`.
//
// Tensor ABI (9 tensors, dim 0 fastest, all strictly HBM/SRAM — ZERO host PCIe stores):
//   0 topk_ids   INT32 [top_k, R]          Router global expert IDs
//   1 topk_w     FP32  [top_k, R]          Router routing weights
//   2 positions  INT32 [R]                 Optional row validity mask (< 0 skipped if bit 0)
//   3 wave_eid   INT32 [max_slots]         Local expert ID per wave slot (-1 = inactive / NULL_DESC)
//   4 wave_cnt   INT32 [max_slots]         Active routed rows in each wave slot (0 = inactive)
//   5 slot_tok   INT32 [cap, max_slots]    Token indices per slot (tail padded -1)
//   6 slot_w     FP32  [cap, max_slots]    Routing weights per slot (tail padded 0.0f)
//   7 wave_meta  INT32 [64]                Summary: [0]=n_used, [1]=total_routed, [2]=overflow, [3]=magic
//   8 slot_row   INT32 [top_k, R]          Optional moe_rout row index per (k, r) (-1 if skipped; bit 2)
//
// SRF ABI (7 scalars):
//   0 rows       int  Active rows R (clamped to topk_ids dim 1)
//   1 top_k      int  Router picks per token (clamped to topk_ids dim 0)
//   2 n_local    int  Local expert count on this rank (1..384; 96 on EP4, 384 on TP4)
//   3 cap        int  Max rows per wave slot (clamped to slot_tok dim 0; e.g. 8 or 16)
//   4 rank       int  EP/TP rank in [0, world - 1]
//   5 world      int  EP/TP world size (>= 1)
//   6 flags      int  bit 0 (1): CB8_ROUTE_FLAG_CHECK_POS
//                     bit 1 (2): CB8_ROUTE_FLAG_STRIDED_EP
//                     bit 2 (4): CB8_ROUTE_FLAG_WRITE_SLOT_ROW
//
// Index Space:
//   grid = {1, 1, 1}, box = {1, 1, 1} (single TPC, 6 KiB static SLM, 0 B VLM).
//
// Hardware Hygiene:
//   - .text < 8 KiB, .rodata == 0 B, 0 SFU LUTs (.tpc_metadata[4] == 0x00),
//     0 B VLM, 0 VRF spills, 0 host-PCIe stores, 0 SW_L0CS on stores,
//     strict scalar-store coherence + cache_flush(0) for downstream 24-TPC readers.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/common -c kernels/src/banz_dsv4_compact_b8_route_i32.c

#include "../common/tpc_math_safe.h"

#define CB8_ROUTE_MAX_LOCAL           384
#define CB8_ROUTE_FLAG_CHECK_POS      (1 << 0)
#define CB8_ROUTE_FLAG_STRIDED        (1 << 1)
#define CB8_ROUTE_FLAG_WRITE_SLOT_ROW (1 << 2)
#define CB8_ROUTE_ABI_MAGIC           0x43423831

// 6,144 B static SLM (well under 16 KiB SLM; 0 B VLM).
static __local__ int g_cb8_cnt[CB8_ROUTE_MAX_LOCAL];
static __local__ int g_cb8_slot0[CB8_ROUTE_MAX_LOCAL];
static __local__ int g_cb8_cur_slot[CB8_ROUTE_MAX_LOCAL];
static __local__ int g_cb8_cur_pos[CB8_ROUTE_MAX_LOCAL];

static inline int cb8_pow2_shift(int v) {
  if (v <= 0 || (v & (v - 1)) != 0) return -1;
  int s = 0;
#pragma clang loop unroll(disable)
  while (v > 1) {
    v >>= 1;
    ++s;
  }
  return s;
}

static inline int cb8_map_local(int eid, int n_local, int rank, int world, int strided, int w_shift) {
  if (eid < 0) return -1;
  int l;
  if (!strided) {
    l = eid - rank * n_local;
  } else if (w_shift >= 0) {
    if ((eid & (world - 1)) != rank) return -1;
    l = eid >> w_shift;
  } else {
    int rem = eid;
    int q = 0;
#pragma clang loop unroll(disable)
    while (rem >= world) {
      rem -= world;
      ++q;
    }
    if (rem != rank) return -1;
    l = q;
  }
  return ((unsigned int)l < (unsigned int)n_local) ? l : -1;
}

static inline void cb8_publish_meta(tensor wave_meta, int n_used, int total_routed, int overflow) {
  const int d0 = (int)get_dim_size(wave_meta, 0);
  if (d0 >= 1) s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, wave_meta), n_used);
  if (d0 >= 2) s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, wave_meta), total_routed);
  if (d0 >= 3) s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, wave_meta), overflow);
  if (d0 >= 4) s_i32_st_g(gen_addr((int5){3, 0, 0, 0, 0}, wave_meta), CB8_ROUTE_ABI_MAGIC);
  cache_flush(0);
}

void main(tensor topk_ids,
          tensor topk_w,
          tensor positions,
          tensor wave_eid,
          tensor wave_cnt,
          tensor slot_tok,
          tensor slot_w,
          tensor wave_meta,
          tensor slot_row,
          int rows,
          int top_k,
          int n_local,
          int cap,
          int rank,
          int world,
          int flags) {
  const int5 lo = get_index_space_offset();
  if (lo[0] != 0 || lo[1] != 0 || lo[2] != 0) return;

  const int max_slots = s_i32_min(
      s_i32_min((int)get_dim_size(wave_eid, 0), (int)get_dim_size(wave_cnt, 0)),
      s_i32_min((int)get_dim_size(slot_tok, 1), (int)get_dim_size(slot_w, 1)));
  const int cap_eff = s_i32_min(
      cap, s_i32_min((int)get_dim_size(slot_tok, 0), (int)get_dim_size(slot_w, 0)));

  if (world <= 0 || rank < 0 || rank >= world || n_local <= 0 || n_local > CB8_ROUTE_MAX_LOCAL ||
      max_slots <= 0 || cap_eff <= 0) {
    cb8_publish_meta(wave_meta, 0, 0, 2);
    return;
  }

  const int k_eff = s_i32_min(
      top_k, s_i32_min((int)get_dim_size(topk_ids, 0), (int)get_dim_size(topk_w, 0)));
  const int r_eff = s_i32_min(
      rows, s_i32_min((int)get_dim_size(topk_ids, 1), (int)get_dim_size(topk_w, 1)));
  const int check_pos = ((flags & CB8_ROUTE_FLAG_CHECK_POS) != 0 &&
                         (int)get_dim_size(positions, 0) >= r_eff)
                            ? 1
                            : 0;
  const int strided = ((flags & CB8_ROUTE_FLAG_STRIDED) != 0) ? 1 : 0;
  const int sr_k    = (int)get_dim_size(slot_row, 0);
  const int sr_rows = (int)get_dim_size(slot_row, 1);
  const int write_sr = ((flags & CB8_ROUTE_FLAG_WRITE_SLOT_ROW) != 0 && sr_k >= k_eff && sr_rows >= r_eff) ? 1 : 0;
  const int w_shift = cb8_pow2_shift(world);

  // If emitting `slot_row` for downstream `moe_combine`, clear every (k, r) entry to -1 upfront.
  if (write_sr != 0 && sr_k > 0 && sr_rows > 0) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < sr_rows; ++r) {
#pragma clang loop unroll(disable)
      for (int k = 0; k < sr_k; ++k) {
        s_i32_st_g(gen_addr((int5){k, r, 0, 0, 0}, slot_row), -1);
      }
    }
  }

  // Pass 0: zero local expert histogram in SLM.
#pragma clang loop unroll(disable)
  for (int l = 0; l < n_local; ++l) {
    g_cb8_cnt[l] = 0;
  }

  // Pass 1: count local expert picks across active rows.
  if (k_eff > 0 && r_eff > 0) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < r_eff; ++r) {
      if (check_pos != 0 && s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) {
        continue;
      }
#pragma clang loop unroll(disable)
      for (int k = 0; k < k_eff; ++k) {
        const int5 at = {k, r, 0, 0, 0};
        const int eid = s_i32_ld_g(gen_addr(at, topk_ids));
        const int l   = cb8_map_local(eid, n_local, rank, world, strided, w_shift);
        if (l < 0) continue;
        const unsigned int wu = (unsigned int)s_i32_ld_g(gen_addr(at, topk_w));
        if ((wu - 1u) >= 0x7F800000u) continue;
        g_cb8_cnt[l] = g_cb8_cnt[l] + 1;
      }
    }
  }

  // Pass 2: assign strictly ascending lossless wave slots (splitting cnt > cap_eff across consecutive slots).
  int n_used       = 0;
  int total_routed = 0;
  int overflow     = 0;
#pragma clang loop unroll(disable)
  for (int l = 0; l < n_local; ++l) {
    const int c = g_cb8_cnt[l];
    if (c <= 0) {
      g_cb8_slot0[l]    = -1;
      g_cb8_cur_slot[l] = -1;
      g_cb8_cur_pos[l]  = 0;
      continue;
    }
    g_cb8_slot0[l]    = n_used;
    g_cb8_cur_slot[l] = n_used;
    g_cb8_cur_pos[l]  = 0;

    int rem = c;
#pragma clang loop unroll(disable)
    while (rem > 0) {
      if (n_used >= max_slots) {
        overflow = 1;
        break;
      }
      const int take = (rem > cap_eff) ? cap_eff : rem;
      s_i32_st_g(gen_addr((int5){n_used, 0, 0, 0, 0}, wave_eid), l);
      s_i32_st_g(gen_addr((int5){n_used, 0, 0, 0, 0}, wave_cnt), take);
      total_routed += take;
      rem -= take;
      n_used += 1;
    }
  }

  // Pad inactive wave tail [n_used .. max_slots - 1] with -1 so `banz_patch_mme_ecb` writes NULL_DESC.
#pragma clang loop unroll(disable)
  for (int s = n_used; s < max_slots; ++s) {
    s_i32_st_g(gen_addr((int5){s, 0, 0, 0, 0}, wave_eid), -1);
    s_i32_st_g(gen_addr((int5){s, 0, 0, 0, 0}, wave_cnt), 0);
  }

  // Pass 3: scatter (token, route_weight) into 2D [cap_eff, max_slots] in ascending token order.
  if (n_used > 0 && k_eff > 0 && r_eff > 0) {
#pragma clang loop unroll(disable)
    for (int r = 0; r < r_eff; ++r) {
      if (check_pos != 0 && s_i32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, positions)) < 0) {
        continue;
      }
#pragma clang loop unroll(disable)
      for (int k = 0; k < k_eff; ++k) {
        const int5 at = {k, r, 0, 0, 0};
        const int eid = s_i32_ld_g(gen_addr(at, topk_ids));
        const int l   = cb8_map_local(eid, n_local, rank, world, strided, w_shift);
        if (l < 0) continue;
        const unsigned int wu = (unsigned int)s_i32_ld_g(gen_addr(at, topk_w));
        if ((wu - 1u) >= 0x7F800000u) continue;
        const int cur_s = g_cb8_cur_slot[l];
        if (cur_s < 0 || cur_s >= n_used) continue;
        const int pos = g_cb8_cur_pos[l];
        const int5 dst = {pos, cur_s, 0, 0, 0};
        s_i32_st_g(gen_addr(dst, slot_tok), r);
        s_i32_st_g(gen_addr(dst, slot_w), (int)wu);
        if (write_sr != 0) {
          s_i32_st_g(gen_addr(at, slot_row), cur_s * cap_eff + pos);
        }
        const int nxt_pos = pos + 1;
        if (nxt_pos >= cap_eff) {
          g_cb8_cur_slot[l] = cur_s + 1;
          g_cb8_cur_pos[l]  = 0;
        } else {
          g_cb8_cur_pos[l] = nxt_pos;
        }
      }
    }

    // Pad unused rows inside each active slot [cnt .. cap_eff - 1] cleanly.
#pragma clang loop unroll(disable)
    for (int s = 0; s < n_used; ++s) {
      const int cnt = s_i32_ld_g(gen_addr((int5){s, 0, 0, 0, 0}, wave_cnt));
#pragma clang loop unroll(disable)
      for (int m = cnt; m < cap_eff; ++m) {
        const int5 dst = {m, s, 0, 0, 0};
        s_i32_st_g(gen_addr(dst, slot_tok), -1);
        s_f32_st_g(gen_addr(dst, slot_w), 0.0f);
      }
    }
  }

  cb8_publish_meta(wave_meta, n_used, total_routed, overflow);
}
