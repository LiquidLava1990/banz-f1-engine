// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23): Unified LUT-Free On-Device MoE Expert Deduplication Packer
// & Companion Weighted Scatter Kernel (`banz_moe_dedup_pack_f8_bf16.c`).
//
// Targets BOTH Qwen4-35B-A3B (T=1..32, E=256, K=8, H=2048) and GLM-5.3-Flash
// (T=1..128, E=288, K=8, H=4096) for Wave MME `op9` (`fw_v1.2a` ABI v4 Heterogeneous-M
// and `fw_v1.2b` ABI v5 Dynamic-M) with ZERO host D2H/H2D roundtrips!
//
// Modes (SRF 0 = mode):
//   - Mode 0 (`DEDUP_PACK`, 24-TPC fused plan + pack):
//       1. Deterministically scans `topk_ids[K, T]` (up to R = T*K <= 1024 routes, E <= 512)
//          into O(R + E) SLM linked lists (`10.0 KiB` SLM < 16 KiB limit).
//       2. Greedily bins active experts into heterogeneous-M tiers (`M=8`, `M=4`, `M=2`, `M=1`)
//          using SRF slot counts `(n_m8, n_m4, n_m2, n_m1)` with clean multi-slot splitting
//          and overflow fallback across all tiers -> ZERO dropped routes!
//       3. TPC 0 (`beg[0] == 0`) emits:
//            - `op9_exp_ids[S]`  INT32: expert ID per MME slot (`-1` = NULL_DESC for unused slots)
//            - `slot_eid[m_tot]` INT32: per-row expert ID (`-1` for unused/pad rows -> early exit
//                                       in `banz_moe_gu_scale_swiglu_f8_bf16` & `dn_scale_scatter`)
//            - `slot_tok[m_tot]` INT32: per-row source token index (`-1` for unused/pad rows)
//            - `tok_slot[K, T]`  INT32: reverse scatter map `(k, t) -> packed row r in [0..m_tot)`
//            - Compact v5 only (flag 16): t10 is an aligned INT32[2] active count and reserved word.
//              Uniform M8 slots form one dense prefix, including split experts.
//       4. ALL 24 TPCs (`beg[0]..end[0]` over packed rows `r in [0..m_tot)`) in parallel:
//            - If `flags & 1` (`X_IS_FP8`): gathers pre-quantized FP8_143 rows from
//              `x_in [H, T]` (U8) + `x_in_sc [T]` (FP32) -> `x_bkt [H, m_tot]` + `x_sc_out [m_tot]`.
//            - Else (`x_in` is BF16 `[H, T]`): dynamically quantizes `x_in [H, tok]` -> FP8_143
//              `x_bkt [H, r]` + `x_sc_out [r] = max(absmax / 240.0f, 1e-12f)` (0 LUTs!).
//            - Unused/padding rows (`row_tok < 0`) are cleanly zero-padded in `x_bkt` with
//              `x_sc_out[r] = 1e-12f`.
//            - If `flags & 32` (`META_ONLY`): skips `x_bkt`/`x_sc_out` packing (metadata only).
//       Grid (Mode 0): `dim0 = m_tot`, `dim1 = 1, dim2 = 1`, `box0 = ceil(m_tot / 24)`.
//       (Caller MUST include row 0 in the launch so TPC 0 emits the metadata tables.)
//
//   - Mode 1 (`DEDUP_SCATTER`, 24-TPC companion direct weighted scatter):
//       Reads deduplicated `op9` DN output buckets `x_in` (= `dn_bkt [H, m_tot]` BF16),
//       reverse map `tok_slot [K, T]` (INT32), `topk_w [K, T]` (FP32), `slot_eid [m_tot]` (INT32),
//       optional per-row scale `x_in_sc [m_tot]` (FP32 when `flags & 8`), optional
//       `shared_out [H, T]` (BF16 in `op9_exp_ids`? No: dedicated `t10` `aux_bf16`!),
//       accumulates weighted sum in FP32, and writes `out_bf16 [H, T]` (in `x_bkt` tensor slot)!
//       Wait: to keep tensor types 100% clean across both modes:
//         - `t0`: `x_in`       Mode 0: BF16 or U8 `[H, T]`; Mode 1: BF16 `dn_bkt [H, m_tot]`
//         - `t1`: `x_in_sc`    Mode 0: FP32 `[T]` (if X_IS_FP8); Mode 1: FP32 `row_sc [m_tot]` (if flags & 8)
//         - `t2`: `topk_ids`   INT32 `[K, T]` (Mode 0)
//         - `t3`: `topk_w`     FP32  `[K, T]` (Mode 1)
//         - `t4`: `op9_exp_ids` INT32 `[S]` (Mode 0 output; Mode 1 unused)
//         - `t5`: `slot_eid`   INT32 `[m_tot]` (Mode 0 output; Mode 1 input guard)
//         - `t6`: `slot_tok`   INT32 `[m_tot]` (Mode 0 output; Mode 1 unused)
//         - `t7`: `tok_slot`   INT32 `[K, T]` (Mode 0 output; Mode 1 input reverse map)
//         - `t8`: `x_bkt`      Mode 0: U8/FP8 `[H, m_tot]` output; Mode 1: BF16 `out [H, T]` output
//         - `t9`: `x_sc_out`   Mode 0: FP32 `[m_tot]` output; Mode 1: BF16 `shared_out [H, T]` (if flags & 2)
//         - `t10`: `res_in`    Mode 0: unused/dummy; Mode 1: BF16 `residual_in [H, T]` (if flags & 4)
//       Grid (Mode 1): `dim0 = H / 128`, `dim1 = T`, `dim2 = 1`.
//
// Hardware Hygiene (Direct-SCAL Verified):
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, 0 ELF relocations, `.text << 64 KiB`
//   - Static SLM = 10.0 KiB (< 16 KiB limit); Static VLM = 16.0 KiB (`small_vlm = 0`)
//   - 0 `SW_L0CS` on stores; 0 hardware integer divisions; `cache_invalidate` + `cache_flush(0)`
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_moe_dedup_pack_f8_bf16.c

#include "tpc_math_safe.h"

#define DP_MAX_EXPERTS  512
#define DP_MAX_ROUTES   1024
#define DP_MAX_ROWS     2048
#define DP_MAX_TOPK     32
#define DP_FP8_MAX      240.0f
#define DP_INV_FP8_MAX  (1.0f / 240.0f)
#define DP_SCALE_FLOOR  1e-12f

#define DP_FLAG_X_IS_FP8     1
#define DP_FLAG_ADD_SHARED   2
#define DP_FLAG_ADD_RESIDUAL 4
#define DP_FLAG_USE_ROW_SC   8
#define DP_FLAG_COMPACT_V5  16
#define DP_FLAG_META_ONLY    32
#define DP_FLAG_V5_PACKED    64

#define DP_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

// 10.0 KiB static SLM (< 16 KiB Gaudi 2 SLM limit; strictly 32-bit int arrays per TPC-C ABI):
//   g_dp_einfo[e]       = ((ehead + 1) << 16) | (ecnt & 0xFFFF)
//   g_dp_rinfo[ri]      = (((t << 5) | k) << 16) | ((rnext + 1) & 0xFFFF)
//   g_dp_row_tok[r>>1]  = ((tok_odd + 1) << 16) | ((tok_even + 1) & 0xFFFF)
static __local__ unsigned int g_dp_einfo[DP_MAX_EXPERTS];
static __local__ unsigned int g_dp_rinfo[DP_MAX_ROUTES];
static __local__ unsigned int g_dp_row_tok[DP_MAX_ROWS >> 1];

// 16.0 KiB static VLM (holds up to H = 4096 FP32 elements for single-read BF16->FP8 quant).
static __local__ float64      g_dp_vlm[64];

static inline void dp_set_row_tok(int r, int tok) {
  const int idx = r >> 1;
  const unsigned int v = (unsigned int)(tok + 1) & 0xFFFFu;
  unsigned int cur = g_dp_row_tok[idx];
  if ((r & 1) == 0) {
    cur = (cur & 0xFFFF0000u) | v;
  } else {
    cur = (cur & 0x0000FFFFu) | (v << 16);
  }
  g_dp_row_tok[idx] = cur;
}

static inline int dp_get_row_tok(int r) {
  const unsigned int cur = g_dp_row_tok[r >> 1];
  const unsigned int v = ((r & 1) == 0) ? (cur & 0xFFFFu) : (cur >> 16);
  return (int)v - 1;
}

static inline float64 dp_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 dp_red_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DP_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 dp_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return v_f32_mac_b(y, 1.0f - x * y, y, 0);
}

static inline bfloat128 dp_qhalf(float64 v0, float64 v1, float64 isc) {
  const float64 c0 = v_f32_min_b(v_f32_max_b(v0 * isc, -DP_FP8_MAX), DP_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(v1 * isc, -DP_FP8_MAX), DP_FP8_MAX);
  return convert_float128_to_bfloat128((float128){c0, c1}, SW_LINEAR | SW_RHNE);
}

void main(tensor x_in,
          tensor x_in_sc,
          tensor topk_ids,
          tensor topk_w,
          tensor op9_exp_ids,
          tensor slot_eid,
          tensor slot_tok,
          tensor tok_slot,
          tensor x_bkt,
          tensor x_sc_out,
          tensor res_in,
          int mode,
          int h_dim,
          int num_tok,
          int top_k,
          int num_experts,
          int n_m8,
          int n_m4,
          int n_m2,
          int n_m1,
          int flags,
          float rout_scale) {
  if (h_dim <= 0 || (h_dim & 255) != 0 || h_dim > 4096 ||
      num_tok <= 0 || num_tok > DP_MAX_ROUTES ||
      top_k <= 0 || top_k > DP_MAX_TOPK) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  // =========================================================================
  // Mode 1: Companion Direct Weighted Scatter (`dn_bkt -> out_bf16`)
  // =========================================================================
  if (mode == 1) {
    const int n_blks       = h_dim >> 7;
    const int add_shared   = ((flags & DP_FLAG_ADD_SHARED) != 0) ? 1 : 0;
    const int add_residual = ((flags & DP_FLAG_ADD_RESIDUAL) != 0) ? 1 : 0;
    const int use_row_sc   = ((flags & DP_FLAG_USE_ROW_SC) != 0) ? 1 : 0;

    if ((int)get_dim_size(x_in, 0) < h_dim ||
        (int)get_dim_size(x_bkt, 0) < h_dim ||
        (int)get_dim_size(tok_slot, 0) < top_k ||
        (int)get_dim_size(topk_w, 0) < top_k) {
      return;
    }
    if (add_shared != 0 && (int)get_dim_size(x_sc_out, 0) < h_dim) return;
    if (add_residual != 0 && (int)get_dim_size(res_in, 0) < h_dim) return;

    const int nb_beg = s_i32_max(beg[0], 0);
    const int nb_end = s_i32_min(end[0], n_blks);
    const int tb     = s_i32_max(beg[1], 0);
    int te = s_i32_min(end[1], s_i32_min(num_tok, s_i32_min((int)get_dim_size(x_bkt, 1),
                                                            (int)get_dim_size(topk_w, 1))));
    te = s_i32_min(te, (int)get_dim_size(tok_slot, 1));
    if (add_shared != 0)   te = s_i32_min(te, (int)get_dim_size(x_sc_out, 1));
    if (add_residual != 0) te = s_i32_min(te, (int)get_dim_size(res_in, 1));
    if (nb_beg >= nb_end || tb >= te) return;

    const int m_max    = (int)get_dim_size(x_in, 1);
    const int seid_max = (int)get_dim_size(slot_eid, 0);
    const int rsc_max  = (int)get_dim_size(x_in_sc, 0);
    const float64 zf   = (float64)0.0f;

    int   sl_c[DP_MAX_TOPK];
    float tw_c[DP_MAX_TOPK];

    #pragma clang loop unroll(disable)
    for (int t = tb; t < te; ++t) {
      int n_act = 0;
      #pragma clang loop unroll(disable)
      for (int k = 0; k < top_k; ++k) {
        const int sl = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot));
        if (sl >= 0 && sl < m_max) {
          const int eid =
              (sl < seid_max) ? s_i32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, slot_eid)) : 0;
          if (eid >= 0) {
            float w = s_f32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, topk_w)) * rout_scale;
            if (use_row_sc != 0 && sl < rsc_max) {
              w *= s_f32_ld_g(gen_addr((int5){sl, 0, 0, 0, 0}, x_in_sc));
            }
            sl_c[n_act] = sl;
            tw_c[n_act] = w;
            ++n_act;
          }
        }
      }

      int5 op = (int5){nb_beg << 7, t, 0, 0, 0};
      int5 dp = (int5){nb_beg << 7, 0, 0, 0, 0};
      #pragma clang loop unroll(disable)
      for (int nb = nb_beg; nb < nb_end; ++nb) {
        float64 a0 = zf;
        float64 a1 = zf;
        if (add_residual != 0) {
          const float128 r = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, res_in, 0));
          a0 = r.v1;
          a1 = r.v2;
        }
        if (add_shared != 0) {
          const float128 sh = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(op, x_sc_out, 0));
          a0 = a0 + sh.v1;
          a1 = a1 + sh.v2;
        }
        #pragma clang loop unroll(disable)
        for (int k = 0; k < n_act; ++k) {
          dp[1] = sl_c[k];
          const float128 v = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(dp, x_in, SW_L0CS));
          const float sc = tw_c[k];
          a0 = v_f32_mac_b(v.v1, sc, a0, 0);
          a1 = v_f32_mac_b(v.v2, sc, a1, 0);
        }
        v_bf16_st_tnsr(op, x_bkt, convert_float128_to_bfloat128((float128){a0, a1}, SW_RHNE), 0);
        op[0] += 128;
        dp[0] += 128;
      }
    }
    return;
  }

  // =========================================================================
  // Mode 0: On-Device Dedup Plan + Heterogeneous-M Tier Binning + FP8 Pack
  // =========================================================================
  if (mode != 0) return;
  if (num_experts <= 0 || num_experts > DP_MAX_EXPERTS ||
      n_m8 < 0 || n_m4 < 0 || n_m2 < 0 || n_m1 < 0) {
    return;
  }

  const int total_routes = num_tok * top_k;
  if (total_routes <= 0 || total_routes > DP_MAX_ROUTES) return;

  const int total_slots = n_m8 + n_m4 + n_m2 + n_m1;
  const int m_tot       = (n_m8 << 3) + (n_m4 << 2) + (n_m2 << 1) + n_m1;
  if (total_slots <= 0 || m_tot <= 0 || m_tot > DP_MAX_ROWS) return;

  const int x_is_fp8  = ((flags & DP_FLAG_X_IS_FP8) != 0) ? 1 : 0;
  const int meta_only = ((flags & DP_FLAG_META_ONLY) != 0) ? 1 : 0;
  const int compact_v5 = flags & DP_FLAG_COMPACT_V5;
  const int v5_packed = ((flags & DP_FLAG_V5_PACKED) != 0) ? 1 : 0;
  if (compact_v5 && (n_m8 != total_routes || total_slots != n_m8 ||
                     total_routes > 256 || (int)get_dim_size(res_in, 0) < 2)) return;

  if ((int)get_dim_size(topk_ids, 0) < top_k ||
      (int)get_dim_size(topk_ids, 1) < num_tok ||
      (int)get_dim_size(op9_exp_ids, 0) < total_slots ||
      (int)get_dim_size(slot_eid, 0) < m_tot ||
      (int)get_dim_size(slot_tok, 0) < m_tot ||
      (int)get_dim_size(tok_slot, 0) < top_k ||
      (int)get_dim_size(tok_slot, 1) < num_tok) {
    return;
  }
  if (meta_only == 0) {
    if ((int)get_dim_size(x_in, 0) < h_dim ||
        (int)get_dim_size(x_in, 1) < num_tok ||
        (int)get_dim_size(x_bkt, 0) < h_dim ||
        (int)get_dim_size(x_bkt, 1) < m_tot ||
        (int)get_dim_size(x_sc_out, 0) < m_tot) {
      return;
    }
    if (x_is_fp8 != 0 && (int)get_dim_size(x_in_sc, 0) < num_tok) {
      return;
    }
  }

  if (s_i32_max(beg[0], 0) >= s_i32_min(end[0], m_tot)) return;

  const int is_leader = (s_i32_max(beg[0], 0) == 0) ? 1 : 0;

  // Ensure fresh scalar D-cache reads of router topk_ids.
  cache_invalidate(SW_D | SW_RST_D_PREF);

  // Step 1: Clear SLM histogram & linked list heads.
  #pragma clang loop unroll(disable)
  for (int e = 0; e < num_experts; ++e) {
    g_dp_einfo[e] = 0u; // ecnt = 0, ehead + 1 = 0 (empty)
  }
  const int row_pairs = (m_tot + 1) >> 1;
  #pragma clang loop unroll(disable)
  for (int rp = 0; rp < row_pairs; ++rp) {
    g_dp_row_tok[rp] = 0u; // both tok + 1 = 0 (-1 sentinel)
  }

  // Step 2: Scan topk_ids[K, T] in reverse order so linked lists pop in ascending (t, k) order!
  int ri = total_routes;
  #pragma clang loop unroll(disable)
  for (int t = num_tok - 1; t >= 0; --t) {
    #pragma clang loop unroll(disable)
    for (int k = top_k - 1; k >= 0; --k) {
      --ri;
      const int eid = s_i32_ld_g(gen_addr((int5){k, t, 0, 0, 0}, topk_ids));
      if (eid >= 0 && eid < num_experts) {
        const unsigned int ei = g_dp_einfo[eid];
        const unsigned int prev_head_p1 = ei >> 16;
        const unsigned int new_cnt      = (ei & 0xFFFFu) + 1u;
        const unsigned int tk_code      = (unsigned int)((t << 5) | k);
        g_dp_rinfo[ri]  = (tk_code << 16) | (prev_head_p1 & 0xFFFFu);
        g_dp_einfo[eid] = ((unsigned int)(ri + 1) << 16) | (new_cnt & 0xFFFFu);
      } else {
        g_dp_rinfo[ri] = 0u;
        if (is_leader != 0) {
          s_i32_st_g(gen_addr((int5){k, t, 0, 0, 0}, tok_slot), -1);
        }
      }
    }
  }

  // Tier base offsets in slot space [0..total_slots) and packed row space [0..m_tot).
  const int s_base8 = 0;
  const int s_base4 = n_m8;
  const int s_base2 = s_base4 + n_m4;
  const int s_base1 = s_base2 + n_m2;

  const int r_base8 = 0;
  const int r_base4 = n_m8 << 3;
  const int r_base2 = r_base4 + (n_m4 << 2);
  const int r_base1 = r_base2 + (n_m2 << 1);

  int u8 = 0, u4 = 0, u2 = 0, u1 = 0;

  // Step 3: Greedy tightest-tier assignment with clean multi-slot split & overflow fallback!
  #pragma clang loop unroll(disable)
  for (int e = 0; e < num_experts; ++e) {
    const unsigned int ei = g_dp_einfo[e];
    int rem = (int)(ei & 0xFFFFu);
    if (rem <= 0) continue;
    int cur = (int)(ei >> 16) - 1;

    #pragma clang loop unroll(disable)
    while (rem > 0) {
      int chosen_tier = -1; // 3=M8, 2=M4, 1=M2, 0=M1
      if (rem >= 5) {
        if      (u8 < n_m8) chosen_tier = 3;
        else if (u4 < n_m4) chosen_tier = 2;
        else if (u2 < n_m2) chosen_tier = 1;
        else if (u1 < n_m1) chosen_tier = 0;
      } else if (rem >= 3) {
        if      (u4 < n_m4) chosen_tier = 2;
        else if (u2 < n_m2) chosen_tier = 1;
        else if (u1 < n_m1) chosen_tier = 0;
        else if (u8 < n_m8) chosen_tier = 3;
      } else if (rem == 2) {
        if      (u2 < n_m2) chosen_tier = 1;
        else if (u1 < n_m1) chosen_tier = 0;
        else if (u4 < n_m4) chosen_tier = 2;
        else if (u8 < n_m8) chosen_tier = 3;
      } else {
        if      (u1 < n_m1) chosen_tier = 0;
        else if (u2 < n_m2) chosen_tier = 1;
        else if (u4 < n_m4) chosen_tier = 2;
        else if (u8 < n_m8) chosen_tier = 3;
      }

      if (chosen_tier < 0) {
        // Malformed caller slot table: mark unmapped remaining routes -1 cleanly.
        if (is_leader != 0) {
          #pragma clang loop unroll(disable)
          while (cur >= 0) {
            const unsigned int rv = g_dp_rinfo[cur];
            const unsigned int tk = rv >> 16;
            s_i32_st_g(gen_addr((int5){(int)(tk & 31u), (int)(tk >> 5), 0, 0, 0}, tok_slot), -1);
            cur = (int)(rv & 0xFFFFu) - 1;
          }
        }
        break;
      }

      int m_w = 1;
      int slot_idx = 0;
      int row_base = 0;
      if (chosen_tier == 3) {
        m_w = 8; slot_idx = s_base8 + u8; row_base = r_base8 + (u8 << 3); ++u8;
      } else if (chosen_tier == 2) {
        m_w = 4; slot_idx = s_base4 + u4; row_base = r_base4 + (u4 << 2); ++u4;
      } else if (chosen_tier == 1) {
        m_w = 2; slot_idx = s_base2 + u2; row_base = r_base2 + (u2 << 1); ++u2;
      } else {
        m_w = 1; slot_idx = s_base1 + u1; row_base = r_base1 + u1; ++u1;
      }

      if (is_leader != 0) {
        const int op9_val = (v5_packed != 0)
            ? ((e & 0x3FF) | ((chosen_tier & 3) << 10) | ((row_base & 0x7FFF) << 13))
            : e;
        s_i32_st_g(gen_addr((int5){slot_idx, 0, 0, 0, 0}, op9_exp_ids), op9_val);
      }

      const int take = s_i32_min(rem, m_w);
      #pragma clang loop unroll(disable)
      for (int j = 0; j < m_w; ++j) {
        const int r = row_base + j;
        if (j < take && cur >= 0) {
          const unsigned int rv = g_dp_rinfo[cur];
          const unsigned int tk = rv >> 16;
          const int tok_i = (int)(tk >> 5);
          const int k_i   = (int)(tk & 31u);
          dp_set_row_tok(r, tok_i);
          if (is_leader != 0) {
            s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, slot_eid), e);
            s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, slot_tok), tok_i);
            s_i32_st_g(gen_addr((int5){k_i, tok_i, 0, 0, 0}, tok_slot), r);
          }
          cur = (int)(rv & 0xFFFFu) - 1;
        } else {
          dp_set_row_tok(r, -1);
          if (is_leader != 0) {
            s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, slot_eid), -1);
            s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, slot_tok), -1);
          }
        }
      }
      rem -= take;
    }
  }

  // Step 4: Leader writes -1 (or 0x3FF in fw_v1.3 packed mode) for all unused tier slots & their packed rows.
  if (is_leader != 0) {
    const int null_op9 = (v5_packed != 0) ? 0x3FF : -1;
    if (!compact_v5) {
      #pragma clang loop unroll(disable)
      for (int i = u8; i < n_m8; ++i) {
        s_i32_st_g(gen_addr((int5){s_base8 + i, 0, 0, 0, 0}, op9_exp_ids), null_op9);
        const int rb = r_base8 + (i << 3);
        #pragma clang loop unroll(disable)
        for (int j = 0; j < 8; ++j) {
          s_i32_st_g(gen_addr((int5){rb + j, 0, 0, 0, 0}, slot_eid), -1);
          s_i32_st_g(gen_addr((int5){rb + j, 0, 0, 0, 0}, slot_tok), -1);
        }
      }
    }
    #pragma clang loop unroll(disable)
    for (int i = u4; i < n_m4; ++i) {
      s_i32_st_g(gen_addr((int5){s_base4 + i, 0, 0, 0, 0}, op9_exp_ids), null_op9);
      const int rb = r_base4 + (i << 2);
      #pragma clang loop unroll(disable)
      for (int j = 0; j < 4; ++j) {
        s_i32_st_g(gen_addr((int5){rb + j, 0, 0, 0, 0}, slot_eid), -1);
        s_i32_st_g(gen_addr((int5){rb + j, 0, 0, 0, 0}, slot_tok), -1);
      }
    }
    #pragma clang loop unroll(disable)
    for (int i = u2; i < n_m2; ++i) {
      s_i32_st_g(gen_addr((int5){s_base2 + i, 0, 0, 0, 0}, op9_exp_ids), null_op9);
      const int rb = r_base2 + (i << 1);
      s_i32_st_g(gen_addr((int5){rb + 0, 0, 0, 0, 0}, slot_eid), -1);
      s_i32_st_g(gen_addr((int5){rb + 0, 0, 0, 0, 0}, slot_tok), -1);
      s_i32_st_g(gen_addr((int5){rb + 1, 0, 0, 0, 0}, slot_eid), -1);
      s_i32_st_g(gen_addr((int5){rb + 1, 0, 0, 0, 0}, slot_tok), -1);
    }
    #pragma clang loop unroll(disable)
    for (int i = u1; i < n_m1; ++i) {
      s_i32_st_g(gen_addr((int5){s_base1 + i, 0, 0, 0, 0}, op9_exp_ids), null_op9);
      const int rb = r_base1 + i;
      s_i32_st_g(gen_addr((int5){rb, 0, 0, 0, 0}, slot_eid), -1);
      s_i32_st_g(gen_addr((int5){rb, 0, 0, 0, 0}, slot_tok), -1);
    }
    if (compact_v5) {
      s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, res_in), 0);
      s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, res_in), u8);
    }
    cache_flush(0);
  }

  if (meta_only != 0) return;

  // Step 5: ALL 24 TPCs pack FP8 activations [H, r_beg..r_end) + per-row scales in parallel!
  const int r_beg      = s_i32_max(beg[0], 0);
  const int r_end      = s_i32_min(end[0], m_tot);
  const int chunks256  = h_dim >> 8;
  const uchar256 zu    = (uchar256)(unsigned char)0u;
  const float64 zf     = (float64)0.0f;
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4    = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const int active_r_end = compact_v5 ? (u8 << 3) : m_tot;
  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_end; ++r) {
    if (r >= active_r_end) {
      // compact_v5 inactive slot: only mark slot_eid=-1 in parallel across 24 TPCs; skip dead x_bkt zero-writes!
      s_i32_st_g(gen_addr((int5){r, 0, 0, 0, 0}, slot_eid), -1);
      continue;
    }
    const int tok = dp_get_row_tok(r);
    if (tok < 0 || tok >= num_tok) {
      // Zero-pad partial-bucket row inside active slots cleanly.
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        v_u8_st_tnsr((int5){c << 8, r, 0, 0, 0}, x_bkt, zu, 0);
      }
      v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, x_sc_out, (float64)DP_SCALE_FLOOR, 0, 0, 0);
      continue;
    }

    if (x_is_fp8 != 0) {
      // Fast path: x_in is already FP8_143 + x_in_sc[tok] (zero re-quantization!).
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const uchar256 xv = v_u8_ld_tnsr_b((int5){c << 8, tok, 0, 0, 0}, x_in, 0);
        v_u8_st_tnsr((int5){c << 8, r, 0, 0, 0}, x_bkt, xv, 0);
      }
      const float sc = s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, x_in_sc));
      v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, x_sc_out, (float64)sc, 0, 0, 0);
    } else {
      // Dynamic BF16 -> FP8_143 per-row quantize (single HBM read via 16 KiB VLM).
      float64 vmax = zf;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col0 = c << 8;
        const int vi   = c << 2;
        const float128 f0 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col0, tok, 0, 0, 0}, x_in, 0), SW_LINEAR);
        const float128 f1 = convert_bfloat128_to_float128(
            v_bf16_ld_tnsr_b((int5){col0 + 128, tok, 0, 0, 0}, x_in, 0), SW_LINEAR);
        const float64 v0 = dp_san(f0.v1);
        const float64 v1 = dp_san(f0.v2);
        const float64 v2 = dp_san(f1.v1);
        const float64 v3 = dp_san(f1.v2);
        g_dp_vlm[vi + 0] = v0;
        g_dp_vlm[vi + 1] = v1;
        g_dp_vlm[vi + 2] = v2;
        g_dp_vlm[vi + 3] = v3;
        const float64 am01 = v_f32_max_b(v_f32_abs_b(v0), v_f32_abs_b(v1));
        const float64 am23 = v_f32_max_b(v_f32_abs_b(v2), v_f32_abs_b(v3));
        vmax = v_f32_max_b(vmax, v_f32_max_b(am01, am23));
      }
      const float64 am  = dp_san(dp_red_max(vmax, m4, m2, m1));
      const float64 sc  = v_f32_max_b(am * DP_INV_FP8_MAX, (float64)DP_SCALE_FLOOR);
      const float64 isc = dp_rcp_pos(sc);
      v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, x_sc_out, sc, 0, 0, 0);

      #pragma clang loop unroll(disable)
      for (int c = 0; c < chunks256; ++c) {
        const int col0 = c << 8;
        const int vi   = c << 2;
        const bfloat128 q0 = dp_qhalf(g_dp_vlm[vi + 0], g_dp_vlm[vi + 1], isc);
        const bfloat128 q1 = dp_qhalf(g_dp_vlm[vi + 2], g_dp_vlm[vi + 3], isc);
        const minifloat256 mf = convert_bfloat256_to_minifloat256(
            (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
        v_u8_st_tnsr((int5){col0, r, 0, 0, 0}, x_bkt, (uchar256)mf, 0);
      }
    }
  }
}
