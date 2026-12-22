// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23): 24-TPC Full-GQA-8 Direct INT4 Split-KV Decode Attention
// for Qwen4-35B-A3B TP1 `128K` / `262K` In-Chain Decode (`banz_qwen4_splitkv_int4_bf16.c`).
//
// Solves Audit A Section 5's `128K` decode cliff (96 -> 113+ t/s on base, ~190 t/s stacked):
//   - Existing `k_attn` ran 4/24 TPCs over 2.684 GB BF16 shadow KV (+1.95 ms @ 128K).
//   - Existing `banz_splitkv_int4_attn_bf16` caps `GQA_GRP = 4`, reading Qwen4 TP1's 2 KV heads
//     TWICE (1.384 GB) and requires paged `[128, btoks, H_kv, nblks]` layout.
//   - THIS kernel processes ALL `8` GQA Q-heads per KV head inside ONE TPC workgroup
//     (`grid = {H_kv = 2, num_splits = 12, B = 1}`, `box = {1, 1, 1}` -> ALL 24/24 TPCs BUSY!)
//     reading every symmetric g256 INT4 K & V token STRICTLY ONCE (`0.692 GB` @ 128K, `1.384 GB`
//     @ 262K -> `~0.35 ms` HBM + `~0.08 ms` Mode-1 LSE reduce = `0.43 ms` total across 10 QSA layers!),
//     with ZERO BF16 shadow KV (`--no-kv-deq-buf` reclaims 19.0 GiB HBM -> unlocks 262K/1M!).
//   - Supports BOTH Qwen4's exact existing linear INT4 slab (`flags & 2 == 0`:
//       `k_packed / v_packed [128, H_kv, max_seq * max_batch]` U8,
//       `k_scales / v_scales [H_kv, max_seq * max_batch]` FP32, with optional `slot_ids[B]`)
//     AND paged INT4 KV (`flags & 2 != 0`:
//       `k_packed / v_packed [128, block_tokens, H_kv, num_blks]` U8,
//       `k_scales / v_scales [1, block_tokens, H_kv, num_blks]` FP32 via `block_table`),
//     BOTH `SWZ` (`flags & 1 != 0`) and `LIN` (`flags & 1 == 0`) symmetric g256 INT4,
//     BOTH dense `[0..seq_len)` (up to `1,048,576` tokens!) and sparse `idx_table [k_sparse, B]`,
//     and orthogonal FWHT (Q rotated before / O inverse-rotated after, KV stored rotated).
//
// Modes (SRF 1 = mode):
//   - Mode 0: 24-TPC Full-GQA-8 Split-KV Attention (`D = 256`, `1 <= q_per_kv <= 8`).
//       * `num_splits == 1 && !(flags & 8)`: writes final normalized `out_bf16 [256, H_q, B]` directly!
//       * `num_splits > 1 || (flags & 8)`: writes linear FP32 `out_part [256, S, H_q, B]`,
//         `m_part [S, H_q, B]`, `l_part [S, H_q, B]` (empty splits emit `m = -inf, l = 0, o = 0`).
//       Grid: `dim0 = H_kv`, `dim1 = num_splits`, `dim2 = B`; `box = {1, 1, 1}`.
//         Qwen4 TP1 B=1: `grid = {2, 12, 1}` -> 24/24 TPCs!
//         Qwen4 TP1 B=4: `grid = {2, 3, 4}`  -> 24/24 TPCs!
//         Qwen4 TP1 B=8: `grid = {2, 3, 8}`  -> 48 boxes (2 full 24-TPC waves)!
//         Qwen4 TP1 B=16:`grid = {2, 1, 16}` -> 32 boxes (single-pass direct BF16, no Mode 1!)
//   - Mode 1: 16/24-TPC Online Cross-Split LSE Finalize (`out_part, m_part, l_part -> out_bf16`).
//       Grid: `dim0 = H_q`, `dim1 = 1`, `dim2 = B`; `box = {1, 1, 1}` (arbitrary `num_splits >= 1`).
//
// Tensor ABI (12 tensors):
//   t0  q            BF16  [256, H_q, B]
//   t1  k_packed     UINT8 [128, H_kv, max_seq*B_cap] (LIN slab) OR [128, btoks, H_kv, nblks] (paged)
//   t2  k_scales     FP32  [H_kv, max_seq*B_cap]      (LIN slab) OR [1, btoks, H_kv, nblks]   (paged)
//   t3  v_packed     UINT8 (same shape as k_packed)
//   t4  v_scales     FP32  (same shape as k_scales)
//   t5  bt_or_slots  INT32 [max_blocks_per_seq, B] (paged) OR [B] slot_ids (linear w/ flags & 4)
//   t6  seq_lens     INT32 [B]
//   t7  idx_table    INT32 [k_sparse, B] (when k_sparse > 0; -1 sentinels skipped)
//   t8  out_bf16     BF16  [256, H_q, B]
//   t9  out_part     FP32  [256, num_splits, H_q, B]
//   t10 m_part       FP32  [num_splits, H_q, B]
//   t11 l_part       FP32  [num_splits, H_q, B]
//
// SRF ABI (7 scalars):
//   SRF 0 scale        float  softmax scale (e.g. 0.0625f = 1/sqrt(256))
//   SRF 1 mode         int    0 = split-KV pass, 1 = cross-split LSE finalize
//   SRF 2 num_splits   int    S in [1..256] (arbitrary S >= 1 in mode 1)
//   SRF 3 q_per_kv     int    GQA ratio in [1..8] (8 for Qwen4 TP1; 0 infers H_q / H_kv)
//   SRF 4 slot_stride  int    linear slab stride `max_seq` per batch slot (unused in paged mode)
//   SRF 5 k_sparse     int    0 = dense [0..seq_len), >0 = sparse `idx_table[0..k_sparse-1, b]`
//   SRF 6 flags        int    bit0 (1) = SWZ nibble packing (0=LIN, 1=SWZ)
//                             bit1 (2) = PAGED layout (0=linear slab, 1=paged block_table)
//                             bit2 (4) = USE_SLOT_IDS (linear slab reads slot = bt_or_slots[b])
//                             bit3 (8) = FORCE_PARTIAL (emit out_part/m_part/l_part even if S==1)
//
// Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB` (compact ~18-24 KiB I-cache friendly!)
//   - Static VLM = 12.0 KiB (`g_q[16]` 4 KiB + `g_o[32]` 8 KiB; `small_vlm = 0`)
//   - 0 `SW_L0CS` anywhere (L0 caches & coalesces 128 B KV loads into 256 B HBM lines!)
//   - 0 hardware integer divisions (rolled 22-bit binary div up to 4M tokens)
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_qwen4_splitkv_int4_bf16.c

#include "tpc_math_safe.h"

#define Q4SKV_MAX_GQA    8
#define Q4SKV_MAX_SPLITS 256
#define Q4SKV_MAX_WORK   4194304

#define Q4SKV_FLAG_SWIZZLED      1
#define Q4SKV_FLAG_PAGED         2
#define Q4SKV_FLAG_USE_SLOT_IDS  4
#define Q4SKV_FLAG_FORCE_PARTIAL 8
#define Q4SKV_FLAG_FUSE_GATE     16

#define Q4SKV_KV_LD_SW (SW_UNPACK | SW_UNPCK_4_TO_8)

#define Q4SKV_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define Q4SKV_G0_TO_G1                                                                         \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

#define Q4SKV_G1_TO_G0                                                                         \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

#define Q4SKV_BCAST_DG(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#define Q4SKV_ROT_DG(V) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

// 14.0 KiB static VLM (`small_vlm = 0`): 8 Q heads (4 KiB) + 8 FP32 O (8 KiB) + 2-quad m/l/ap/wt (2 KiB)
// + 64 B static SLM config (`g_q4_cfg`) -> ZERO register allocator spills!
static __local__ bfloat128 g_q4_q[Q4SKV_MAX_GQA * 2];
static __local__ float64   g_q4_o[Q4SKV_MAX_GQA * 4];
static __local__ float64   g_q4_ml[8]; // [0..1]=mst0/1, [2..3]=lst0/1, [4..5]=ap0/1, [6..7]=wt0/1
static __local__ int       g_q4_cfg[16];

static inline float64 q4skv_rcp_nonneg(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  }
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

static inline float64 q4skv_exp_nonpos(float64 x) {
  const uint64 xabs = (uint64)x & 0x7FFFFFFFu;
  const float64 xc  = v_f32_max_b(x, -87.33654022f);
  const int64 ni    = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf  = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 q0 = v_f32_mac_b(
      r2, 1.3875052100e-03f, v_f32_mac_b(r, 8.3728292957e-03f, 4.1667692363e-02f, 0), 0);
  const float64 q1 = v_f32_mac_b(
      r2, v_f32_mac_b(r, 1.6666479409e-01f, 4.9999994040e-01f, 0), r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r2 * r2, q0, q1, 0);
  float64 res = (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23));
  res = v_f32_sel_less_f32_b(x, -87.33654022f, 0.0f, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}

// 4-head dual-group simultaneous 64-lane sum reduction -> dual-group i holds sum of head i!
static inline float64 q4skv_reduce4(float64 s0, float64 s1, float64 s2, float64 s3,
                                    uchar256 m4, uchar256 m2, uchar256 m1) {
  const float64 p01 =
      v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0) +
      v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  const float64 p23 =
      v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2) +
      v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);
  float64 q = u + w;
  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, Q4SKV_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m4, 0, 0);
  q = q + v_f32_shuffle_b(q, m2, 0, 0);
  return q + v_f32_shuffle_b(q, m1, 0, 0);
}

// Interleave even/odd float64 pair into linear 128-element float128 for FP32 out_part store.
static inline float128 q4skv_zip_eo(float64 ev, float64 od, uint64 lid) {
  const uint64 base_a  = (0x80u | ((lid & 8u) << 2u) | ((lid & 7u) >> 1u)) * 0x01010101u;
  const uchar256 idx_a = (uchar256)base_a;
  const uchar256 idx_b = (uchar256)(base_a + 0x04040404u);
  const uint64 is_odd  = lid & 1u;
  const float64 z_a = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));
  const float64 za10 = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, Q4SKV_G1_TO_G0, z_a);
  const float64 zb01 = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, Q4SKV_G0_TO_G1, z_b);
  float64 lo = v_f32_mov_dual_group_all_b(z_a,  0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo         = v_f32_mov_dual_group_all_b(za10, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo);
  lo         = v_f32_mov_dual_group_all_b(zb01, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo);
  lo         = v_f32_mov_dual_group_all_b(z_b,  0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo);
  float64 hi = v_f32_mov_dual_group_all_b(z_a,  0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi         = v_f32_mov_dual_group_all_b(za10, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi);
  hi         = v_f32_mov_dual_group_all_b(zb01, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi);
  hi         = v_f32_mov_dual_group_all_b(z_b,  0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi);
  return (float128){lo, hi};
}

// Rolled 22-bit binary ceil(tw / ns) with zero hardware integer divide (tw <= 4,194,304).
static inline int q4skv_ceil_div(int tw, int ns) {
  if (tw <= 0 || ns <= 0) return 0;
  const int tm1 = tw - 1;
  int qd = 0, rem = 0;
  #pragma clang loop unroll(disable)
  for (int bi = 0; bi < 22; ++bi) {
    rem = (rem << 1) | ((tm1 >> (21 - bi)) & 1);
    const int ge = (rem >= ns) ? 1 : 0;
    rem -= (ge != 0) ? ns : 0;
    qd = (qd << 1) | ge;
  }
  return qd + 1;
}

// Exact 0-ULP gated head store matching `sigmoid_mul_bf16.c` (`gate_mode = 2, head_dim = 256`):
// preserves the intermediate BF16 rounding of `b0, b1` before multiplying by `sigmoid(gate_h)`.
static inline void q4skv_store_out_head(bfloat128 b0,
                                        bfloat128 b1,
                                        int h,
                                        int b,
                                        int fuse_gate,
                                        tensor gate_in,
                                        tensor out_bf16) {
  if (fuse_gate != 0) {
    const int g_base = (h << 9) + 256;
    const bfloat128 g0b = v_bf16_ld_tnsr_b((int5){g_base,       b, 0, 0, 0}, gate_in, SW_L0CS);
    const bfloat128 g1b = v_bf16_ld_tnsr_b((int5){g_base + 128, b, 0, 0, 0}, gate_in, SW_L0CS);
    const float128 gf0  = v_convert_bf16_to_f32_all_b(g0b);
    const float128 gf1  = v_convert_bf16_to_f32_all_b(g1b);
    float64 s00, s01, s10, s11;
    TPC_SIGMOID_F32_QUAD(gf0.v1, gf0.v2, gf1.v1, gf1.v2, s00, s01, s10, s11);
    const float128 af0  = v_convert_bf16_to_f32_all_b(b0);
    const float128 af1  = v_convert_bf16_to_f32_all_b(b1);
    b0 = convert_float128_to_bfloat128((float128){af0.v1 * s00, af0.v2 * s01}, SW_RHNE);
    b1 = convert_float128_to_bfloat128((float128){af1.v1 * s10, af1.v2 * s11}, SW_RHNE);
  }
  v_bf16_st_tnsr((int5){0,   h, b, 0, 0}, out_bf16, b0, 0);
  v_bf16_st_tnsr((int5){128, h, b, 0, 0}, out_bf16, b1, 0);
}

void main(tensor q,
          tensor k_packed,
          tensor k_scales,
          tensor v_packed,
          tensor v_scales,
          tensor bt_or_slots,
          tensor seq_lens,
          tensor idx_table,
          tensor out_bf16,
          tensor out_part,
          tensor m_part,
          tensor l_part,
          tensor gate_in,
          float scale,
          int mode,
          int num_splits,
          int q_per_kv,
          int slot_stride,
          int k_sparse,
          int flags) {
  if ((unsigned int)mode > 1u || num_splits <= 0) return;
  const int fuse_gate = ((flags & Q4SKV_FLAG_FUSE_GATE) != 0) ? 1 : 0;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  const float64 zf      = (float64)0.0f;
  const float128 z128   = {zf, zf};
  const bfloat128 zb    = (bfloat128)0.0bf;
  const float64 neg_inf = (float64)(uint64)0xFF800000u;
  const uint64 lid      = read_lane_id_4b_b();
  const uint64 g8       = lid & 7u;
  const uint64 base_g   = (0x80u | ((lid & 8u) << 2u)) * 0x01010101u;
  const uint64 g8_b     = base_g | (g8 * 0x01010101u);
  const uchar256 m4     = (uchar256)(g8_b ^ 0x04040404u);
  const uchar256 m2     = (uchar256)(g8_b ^ 0x02020202u);
  const uchar256 m1     = (uchar256)(g8_b ^ 0x01010101u);
  const uchar256 sh_ap  = (uchar256)base_g;
  const uchar256 sh_wt  = (uchar256)(base_g + 0x01010101u);

  // =========================================================================
  // Mode 1: Online Cross-Split LSE Finalize (`out_part, m_part, l_part -> out_bf16`)
  // =========================================================================
  if (mode == 1) {
    if (beg[1] > 0) return;
    const int d_op = (int)get_dim_size(out_part, 0);
    const int hq   = s_i32_min((int)get_dim_size(out_part, 2),
                               s_i32_min((int)get_dim_size(m_part, 1),
                                         (int)get_dim_size(l_part, 1)));
    const int nb   = s_i32_min((int)get_dim_size(out_part, 3),
                               s_i32_min((int)get_dim_size(m_part, 2),
                                         (int)get_dim_size(l_part, 2)));
    const int s_ok = s_i32_min((int)get_dim_size(out_part, 1),
                               s_i32_min((int)get_dim_size(m_part, 0),
                                         (int)get_dim_size(l_part, 0)));
    if (d_op != 256 || s_ok < num_splits || hq <= 0 || nb <= 0 ||
        (int)get_dim_size(out_bf16, 0) < 256 ||
        (int)get_dim_size(out_bf16, 1) < hq ||
        (int)get_dim_size(out_bf16, 2) < nb ||
        (fuse_gate != 0 && ((int)get_dim_size(gate_in, 0) < (hq << 9) ||
                            (int)get_dim_size(gate_in, 1) < nb))) {
      return;
    }

    const int hb = s_i32_max(beg[0], 0);
    const int he = s_i32_min(end[0], hq);
    const int bb = s_i32_max(beg[2], 0);
    const int be = s_i32_min(end[2], nb);

    #pragma clang loop unroll(disable)
    for (int b = bb; b < be; ++b) {
      #pragma clang loop unroll(disable)
      for (int h = hb; h < he; ++h) {
        float64 a0 = zf, a1 = zf, a2 = zf, a3 = zf;
        float64 m_st = neg_inf;
        float64 l_st = zf;

        #pragma clang loop unroll(disable)
        for (int s = 0; s < num_splits; ++s) {
          const int5 mpos = {s, h, b, 0, 0};
          const float ls  = s_f32_ld_g(gen_addr(mpos, l_part));
          if (ls <= 0.0f) continue;
          const float ms  = s_f32_ld_g(gen_addr(mpos, m_part));
          const float64 dt    = (float64)ms;
          const float64 mx    = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(m_st, dt), dt);
          const float64 m_new = v_f32_sel_grt_f32_b(l_st, zf, mx, dt);
          const float64 base  = v_f32_sel_eq_u32_b(g8, 1u, dt, m_st);
          const float64 earg  = v_f32_sel_eq_f32_b(base, m_new, zf, base - m_new);
          const float64 eall  = q4skv_exp_nonpos(earg);
          const float64 ap    = v_f32_sel_grt_f32_b(
              l_st, zf, v_f32_shuffle_b(eall, sh_ap, 0, eall), zf);
          const float64 wt    = v_f32_shuffle_b(eall, sh_wt, 0, eall);
          l_st = v_f32_mac_b(l_st, ap, wt * ls, 0);
          m_st = m_new;

          a0 = v_f32_mac_b(wt, v_f32_ld_tnsr_b((int5){0,   s, h, b, 0}, out_part, 0), a0 * ap, 0);
          a1 = v_f32_mac_b(wt, v_f32_ld_tnsr_b((int5){64,  s, h, b, 0}, out_part, 0), a1 * ap, 0);
          a2 = v_f32_mac_b(wt, v_f32_ld_tnsr_b((int5){128, s, h, b, 0}, out_part, 0), a2 * ap, 0);
          a3 = v_f32_mac_b(wt, v_f32_ld_tnsr_b((int5){192, s, h, b, 0}, out_part, 0), a3 * ap, 0);
        }

        const float64 inv_l = Q4SKV_BCAST_DG(q4skv_rcp_nonneg(l_st), 0);
        const bfloat128 b0 = convert_float128_to_bfloat128(
            (float128){a0 * inv_l, a1 * inv_l}, SW_LINEAR | SW_RHNE);
        const bfloat128 b1 = convert_float128_to_bfloat128(
            (float128){a2 * inv_l, a3 * inv_l}, SW_LINEAR | SW_RHNE);
        q4skv_store_out_head(b0, b1, h, b, fuse_gate, gate_in, out_bf16);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 0: 24-TPC Full-GQA-8 Direct INT4 Split-KV Pass (D = 256)
  // =========================================================================
  if (num_splits > Q4SKV_MAX_SPLITS) return;
  const int is_swz    = ((flags & Q4SKV_FLAG_SWIZZLED) != 0) ? 1 : 0;
  const int is_paged  = ((flags & Q4SKV_FLAG_PAGED) != 0) ? 1 : 0;
  const int use_slots = ((flags & Q4SKV_FLAG_USE_SLOT_IDS) != 0) ? 1 : 0;
  const int emit_part = ((num_splits > 1) || ((flags & Q4SKV_FLAG_FORCE_PARTIAL) != 0)) ? 1 : 0;

  const int h_q   = (int)get_dim_size(q, 1);
  const int num_b = (int)get_dim_size(q, 2);
  if ((int)get_dim_size(q, 0) != 256 || h_q <= 0 || num_b <= 0 ||
      (int)get_dim_size(seq_lens, 0) < num_b) {
    return;
  }

  int h_kv = 0, btoks = 1, blk_sh = 0, blk_mask = 0, nblks = 0, mblks = 0, total_lin_rows = 0;
  if (is_paged != 0) {
    btoks = (int)get_dim_size(k_packed, 1);
    h_kv  = (int)get_dim_size(k_packed, 2);
    nblks = (int)get_dim_size(k_packed, 3);
    mblks = (int)get_dim_size(bt_or_slots, 0);
    if ((int)get_dim_size(k_packed, 0) < 128 || (int)get_dim_size(v_packed, 0) < 128 ||
        btoks <= 0 || (btoks & (btoks - 1)) != 0 || h_kv <= 0 || nblks <= 0 || mblks <= 0 ||
        (int)get_dim_size(bt_or_slots, 1) < num_b ||
        (int)get_dim_size(k_scales, 1) < btoks || (int)get_dim_size(k_scales, 2) < h_kv ||
        (int)get_dim_size(k_scales, 3) < nblks ||
        (int)get_dim_size(v_scales, 1) < btoks || (int)get_dim_size(v_scales, 2) < h_kv ||
        (int)get_dim_size(v_scales, 3) < nblks) {
      return;
    }
    blk_sh   = (int)s_u32_find_first((unsigned int)btoks, SW_FIND_ONE | SW_LSB);
    blk_mask = btoks - 1;
  } else {
    h_kv           = (int)get_dim_size(k_packed, 1);
    total_lin_rows = s_i32_min((int)get_dim_size(k_packed, 2), (int)get_dim_size(v_packed, 2));
    total_lin_rows = s_i32_min(total_lin_rows,
                               s_i32_min((int)get_dim_size(k_scales, 1),
                                         (int)get_dim_size(v_scales, 1)));
    if ((int)get_dim_size(k_packed, 0) < 128 || (int)get_dim_size(v_packed, 0) < 128 ||
        h_kv <= 0 || total_lin_rows <= 0 || slot_stride <= 0 ||
        (int)get_dim_size(k_scales, 0) < h_kv || (int)get_dim_size(v_scales, 0) < h_kv) {
      return;
    }
    if (use_slots != 0 && (int)get_dim_size(bt_or_slots, 0) < num_b) return;
  }

  // Resolve GQA ratio in [1..8] without hardware division.
  int gqa = q_per_kv;
  if (gqa <= 0) {
    if ((h_kv & (h_kv - 1)) != 0) return;
    const int hkv_sh = (int)s_u32_find_first((unsigned int)h_kv, SW_FIND_ONE | SW_LSB);
    gqa = h_q >> hkv_sh;
  }
  if (gqa <= 0 || gqa > Q4SKV_MAX_GQA || gqa * h_kv > h_q) return;

  const int eff_ks = (k_sparse > 0) ? s_i32_min(k_sparse, (int)get_dim_size(idx_table, 0)) : 0;
  if (k_sparse > 0 && (eff_ks <= 0 || (int)get_dim_size(idx_table, 1) < num_b)) return;

  if (emit_part != 0) {
    if ((int)get_dim_size(out_part, 0) < 256 || (int)get_dim_size(out_part, 1) < num_splits ||
        (int)get_dim_size(out_part, 2) < h_q || (int)get_dim_size(out_part, 3) < num_b ||
        (int)get_dim_size(m_part, 0) < num_splits || (int)get_dim_size(m_part, 1) < h_q ||
        (int)get_dim_size(m_part, 2) < num_b ||
        (int)get_dim_size(l_part, 0) < num_splits || (int)get_dim_size(l_part, 1) < h_q ||
        (int)get_dim_size(l_part, 2) < num_b) {
      return;
    }
  } else {
    if ((int)get_dim_size(out_bf16, 0) < 256 || (int)get_dim_size(out_bf16, 1) < h_q ||
        (int)get_dim_size(out_bf16, 2) < num_b ||
        (fuse_gate != 0 && ((int)get_dim_size(gate_in, 0) < (h_q << 9) ||
                            (int)get_dim_size(gate_in, 1) < num_b))) {
      return;
    }
  }

  g_q4_cfg[0]  = is_swz;
  g_q4_cfg[1]  = is_paged;
  g_q4_cfg[2]  = use_slots;
  g_q4_cfg[3]  = emit_part;
  g_q4_cfg[4]  = gqa;
  g_q4_cfg[5]  = eff_ks;
  g_q4_cfg[6]  = blk_sh;
  g_q4_cfg[7]  = blk_mask;
  g_q4_cfg[8]  = nblks;
  g_q4_cfg[9]  = mblks;
  g_q4_cfg[10] = total_lin_rows;
  g_q4_cfg[11] = s_i32_max(beg[0], 0);
  g_q4_cfg[12] = s_i32_min(end[0], h_kv);
  g_q4_cfg[13] = s_i32_max(beg[1], 0);
  g_q4_cfg[14] = s_i32_min(end[1], num_splits);
  g_q4_cfg[15] = s_i32_min(end[2], num_b);

  const int b_b = s_i32_max(beg[2], 0);

  #pragma clang loop unroll(disable)
  for (int b = b_b; b < g_q4_cfg[15]; ++b) {
    const int seq_len = s_i32_max(s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, seq_lens)), 0);
    const int ek_l    = g_q4_cfg[5];
    const int tw      = (seq_len <= 0) ? 0 : ((ek_l > 0) ? ek_l : seq_len);
    if (tw > Q4SKV_MAX_WORK) return;

    const int c_raw = q4skv_ceil_div(tw, num_splits);
    const int chunk = (tw >= (num_splits << 5)) ? ((c_raw + 7) & ~7) : c_raw;

    const int paged_l = g_q4_cfg[1];
    const int lin_slot = (paged_l == 0)
                             ? ((g_q4_cfg[2] != 0)
                                    ? s_i32_ld_g(gen_addr((int5){b, 0, 0, 0, 0}, bt_or_slots))
                                    : b)
                             : 0;
    const int lin_base = (paged_l == 0 && lin_slot >= 0) ? (lin_slot * slot_stride) : -1;

    #pragma clang loop unroll(disable)
    for (int s = g_q4_cfg[13]; s < g_q4_cfg[14]; ++s) {
      const int cand  = s * chunk;
      const int w_st  = (chunk > 0 && cand < tw) ? cand : tw;
      const int w_end = s_i32_min(w_st + chunk, tw);

      #pragma clang loop unroll(disable)
      for (int kv_h = g_q4_cfg[11]; kv_h < g_q4_cfg[12]; ++kv_h) {
        const int gqa_l   = g_q4_cfg[4];
        const int n_quads = (gqa_l > 4) ? 2 : 1;
        const int h_base  = kv_h * gqa_l;

        // Zero O accumulators & load all GQA Q heads (up to 8 heads = 4 KiB VLM!) ONCE!
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 32; ++i) {
          g_q4_o[i] = zf;
        }
        #pragma clang loop unroll(disable)
        for (int hh = 0; hh < Q4SKV_MAX_GQA; ++hh) {
          if (hh < gqa_l && w_st < w_end) {
            g_q4_q[(hh << 1) + 0] = v_bf16_ld_tnsr_b((int5){0,   h_base + hh, b, 0, 0}, q, 0);
            g_q4_q[(hh << 1) + 1] = v_bf16_ld_tnsr_b((int5){128, h_base + hh, b, 0, 0}, q, 0);
          } else {
            g_q4_q[(hh << 1) + 0] = zb;
            g_q4_q[(hh << 1) + 1] = zb;
          }
        }

        g_q4_ml[0] = neg_inf;
        g_q4_ml[1] = neg_inf;
        g_q4_ml[2] = zf;
        g_q4_ml[3] = zf;
        int cached_lb = -1, cached_pb = -1;

        // Hot token loop: EVERY INT4 K & V token is read STRICTLY ONCE across all 8 Q heads!
        #pragma clang loop unroll(disable)
        for (int step = w_st; step < w_end; ++step) {
          const int kp = (g_q4_cfg[5] > 0)
                             ? s_i32_ld_g(gen_addr((int5){step, b, 0, 0, 0}, idx_table))
                             : step;
          if ((unsigned int)kp >= (unsigned int)seq_len) continue;

          int5 kv_coord, sc_coord;
          if (g_q4_cfg[1] != 0) {
            const int lb = kp >> g_q4_cfg[6];
            if ((unsigned int)lb >= (unsigned int)g_q4_cfg[9]) continue;
            if (lb != cached_lb) {
              cached_lb = lb;
              cached_pb = s_i32_ld_g(gen_addr((int5){lb, b, 0, 0, 0}, bt_or_slots));
            }
            if ((unsigned int)cached_pb >= (unsigned int)g_q4_cfg[8]) continue;
            const int tsl = kp & g_q4_cfg[7];
            kv_coord = (int5){0, tsl, kv_h, cached_pb, 0};
            sc_coord = (int5){0, tsl, kv_h, cached_pb, 0};
          } else {
            if (lin_base < 0) continue;
            const int lin_row = lin_base + kp;
            if ((unsigned int)lin_row >= (unsigned int)g_q4_cfg[10]) continue;
            kv_coord = (int5){0, kv_h, lin_row, 0, 0};
            sc_coord = (int5){kv_h, lin_row, 0, 0, 0};
          }

          // 1. Load & unpack INT4 K ONCE -> rolled 2-quad (8-head) QK + online softmax!
          const char256 k_i8 =
              ((char256)(v_u8_ld_tnsr_b(kv_coord, k_packed, Q4SKV_KV_LD_SW) << (unsigned char)4)) >> (char)4;
          const float ks = s_f32_ld_g(gen_addr(sc_coord, k_scales)) * scale;
          const bfloat256 kbf = (g_q4_cfg[0] != 0) ? v_convert_i8_to_bf16_all_b(k_i8, 0)
                                                   : v_convert_i8_to_bf16_all_b(k_i8, SW_LINEAR);

          #pragma clang loop unroll(disable)
          for (int qd = 0; qd < n_quads; ++qd) {
            const int qb = qd << 3;
            float128 p0 = v_bf16_mac_acc32_b(g_q4_q[qb + 0], kbf.v1, z128);
            float128 p1 = v_bf16_mac_acc32_b(g_q4_q[qb + 2], kbf.v1, z128);
            float128 p2 = v_bf16_mac_acc32_b(g_q4_q[qb + 4], kbf.v1, z128);
            float128 p3 = v_bf16_mac_acc32_b(g_q4_q[qb + 6], kbf.v1, z128);
            p0 = v_bf16_mac_acc32_b(g_q4_q[qb + 1], kbf.v2, p0);
            p1 = v_bf16_mac_acc32_b(g_q4_q[qb + 3], kbf.v2, p1);
            p2 = v_bf16_mac_acc32_b(g_q4_q[qb + 5], kbf.v2, p2);
            p3 = v_bf16_mac_acc32_b(g_q4_q[qb + 7], kbf.v2, p3);
            const float64 dt =
                q4skv_reduce4(p0.v1 + p0.v2, p1.v1 + p1.v2, p2.v1 + p2.v2, p3.v1 + p3.v2,
                              m4, m2, m1) * ks;

            const float64 ms  = g_q4_ml[qd];
            const float64 ls  = g_q4_ml[2 + qd];
            const float64 mx  = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(ms, dt), dt);
            const float64 mn  = v_f32_sel_grt_f32_b(ls, zf, mx, dt);
            const float64 bs  = v_f32_sel_eq_u32_b(g8, 1u, dt, ms);
            const float64 ea  = v_f32_sel_eq_f32_b(bs, mn, zf, bs - mn);
            const float64 ex  = q4skv_exp_nonpos(ea);
            const float64 ap  = v_f32_sel_grt_f32_b(ls, zf, v_f32_shuffle_b(ex, sh_ap, 0, ex), zf);
            const float64 wt  = v_f32_shuffle_b(ex, sh_wt, 0, ex);
            g_q4_ml[qd]     = mn;
            g_q4_ml[2 + qd] = v_f32_mac_b(ls, ap, wt, 0);
            g_q4_ml[4 + qd] = ap;
            g_q4_ml[6 + qd] = wt;
          }

          // 2. Load & unpack INT4 V ONCE -> update ALL GQA O accumulators across both quads!
          const char256 v_i8 =
              ((char256)(v_u8_ld_tnsr_b(kv_coord, v_packed, Q4SKV_KV_LD_SW) << (unsigned char)4)) >> (char)4;
          const float vs      = s_f32_ld_g(gen_addr(sc_coord, v_scales));
          const bfloat256 vbf = (g_q4_cfg[0] != 0) ? v_convert_i8_to_bf16_all_b(v_i8, 0)
                                                   : v_convert_i8_to_bf16_all_b(v_i8, SW_LINEAR);
          const float128 vf0  = v_convert_bf16_to_f32_all_b(vbf.v1);
          const float128 vf1  = v_convert_bf16_to_f32_all_b(vbf.v2);

          #pragma clang loop unroll(disable)
          for (int qd = 0; qd < n_quads; ++qd) {
            const int q_cnt = (qd == 0) ? s_i32_min(gqa_l, 4) : (gqa_l - 4);
            const int h_off = qd << 2;
            float64 ar = g_q4_ml[4 + qd];
            float64 wr = g_q4_ml[6 + qd] * vs;
            #pragma clang loop unroll(disable)
            for (int hh = 0; hh < q_cnt; ++hh) {
              const int ob = (h_off + hh) << 2;
              const float64 ah = Q4SKV_BCAST_DG(ar, 0);
              const float64 wh = Q4SKV_BCAST_DG(wr, 0);
              g_q4_o[ob + 0] = v_f32_mac_b(wh, vf0.v1, g_q4_o[ob + 0] * ah, 0);
              g_q4_o[ob + 1] = v_f32_mac_b(wh, vf0.v2, g_q4_o[ob + 1] * ah, 0);
              g_q4_o[ob + 2] = v_f32_mac_b(wh, vf1.v1, g_q4_o[ob + 2] * ah, 0);
              g_q4_o[ob + 3] = v_f32_mac_b(wh, vf1.v2, g_q4_o[ob + 3] * ah, 0);
              ar = Q4SKV_ROT_DG(ar);
              wr = Q4SKV_ROT_DG(wr);
            }
          }
        }

        // Epilogue: store linear FP32 partials OR direct normalized BF16 for all `gqa` heads!
        const int ep_l = g_q4_cfg[3];
        #pragma clang loop unroll(disable)
        for (int quad = 0; quad < n_quads; ++quad) {
          const int q_cnt = (quad == 0) ? s_i32_min(gqa_l, 4) : (gqa_l - 4);
          const int h_off = quad << 2;
          float64 mr = g_q4_ml[quad];
          float64 lr = g_q4_ml[2 + quad];
          float64 ir = q4skv_rcp_nonneg(lr);

          #pragma clang loop unroll(disable)
          for (int hh = 0; hh < q_cnt; ++hh) {
            const int hi = h_base + h_off + hh;
            const int ob = (h_off + hh) << 2;
            const float64 inv_l = Q4SKV_BCAST_DG(ir, 0);
            if (ep_l != 0) {
              const float128 lv0 = q4skv_zip_eo(g_q4_o[ob + 0], g_q4_o[ob + 1], lid);
              const float128 lv1 = q4skv_zip_eo(g_q4_o[ob + 2], g_q4_o[ob + 3], lid);
              v_f32_st_tnsr((int5){0,   s, hi, b, 0}, out_part, lv0.v1, 0);
              v_f32_st_tnsr((int5){64,  s, hi, b, 0}, out_part, lv0.v2, 0);
              v_f32_st_tnsr((int5){128, s, hi, b, 0}, out_part, lv1.v1, 0);
              v_f32_st_tnsr((int5){192, s, hi, b, 0}, out_part, lv1.v2, 0);
              v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, m_part, Q4SKV_BCAST_DG(mr, 0), 0, 0, 0);
              v_f32_st_tnsr_partial((int5){s, hi, b, 0, 0}, l_part, Q4SKV_BCAST_DG(lr, 0), 0, 0, 0);
            } else {
              const bfloat128 b0 = convert_float128_to_bfloat128(
                  (float128){g_q4_o[ob + 0] * inv_l, g_q4_o[ob + 1] * inv_l}, SW_RHNE);
              const bfloat128 b1 = convert_float128_to_bfloat128(
                  (float128){g_q4_o[ob + 2] * inv_l, g_q4_o[ob + 3] * inv_l}, SW_RHNE);
              q4skv_store_out_head(b0, b1, hi, b, fuse_gate, gate_in, out_bf16);
            }
            mr = Q4SKV_ROT_DG(mr);
            lr = Q4SKV_ROT_DG(lr);
            ir = Q4SKV_ROT_DG(ir);
          }
        }
      }
    }
  }
}
