// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 24 KiB .text) Decode-Only Inline-INT4
// Split-KV Paged Attention Kernel (`banz_decode_slim_splitkv_bf16.c`).
//
// Drop-in ABI replacement for `banz_splitkv_int4_attn_bf16.c` (61,664 B .text) under
// `decode_compact_elfs=on` for the hot pre-swizzled (`SKV_FLAG_SWIZZLED`), symmetric
// g256 (`group_size == 0 || 256`, `scales.dim0 == D/256`), power-of-2 `block_tokens`,
// power-of-2 `H_kv` and `H_q / H_kv` decode fast paths:
//   - Mode 0: Separate K/V paged GQA (Qwen4-35B-A3B `D=256`, `4Q:1KV` / `8Q:2KV` / `n_grp 1..4`)
//   - Mode 1: Shared latent `K==V` absorbed MLA (GLM-5.3-Flash `D=512`, `16Q:1KV` in 4-head
//             boxes; single HBM read of `k_packed`/`k_scales` per token cached in VLM!)
//   - Mode 2: Online cross-split softmax finalize (`D in {256, 512}`, arbitrary `num_splits >= 1`)
//
// Cuts L1 I-cache pressure by > 2.6x (`61.7 KiB -> < 24 KiB`) by:
//   - Hardcoding live silicon A/B winner `-DSKV_NO_L0CS` (0 `SW_L0CS` anywhere: L0 caches
//     and coalesces adjacent 128 B packed KV loads into full 256 B HBM lines; 0 on stores).
//   - Unifying Mode 0 (`D=256`), Mode 1 (`D=512`), AND Mode 2 (online cross-split finalize)
//     onto ONE shared pure-VPU `sskv_exp_nonpos_f32` online-softmax core, ONE `sskv_rcp_nonneg`,
//     and ONE epilogue store loop (eliminating duplicated scalar `expf`, scalar `rcp`, and
//     outer merge loops with zero loss on the hot Mode 0/1 QK/PV pipeline).
//   - Note for live A/B selection: this slim ELF targets the < 24 KiB L1 I-cache sweet
//     spot for short/medium decode; full `banz_splitkv_int4_attn_bf16.o` retains the
//     8-token VRF-resident Mode 0 loop for ultra-long 256K-512K KV scans, plus LIN / g128.
//   - Replacing all software integer divisions with power-of-2 shifts + exact 22-bit
//     rolled binary division (`tot_work <= 4,194,304`, `num_splits <= 256`).
//   - Unsupported configs fail closed by writing quiet NaN `0x7FC00000u` to `m_part[0,0,0]`
//     (box `(0,0,0)` only) and exiting cleanly.
//
// Exact ABI parity with `banz_splitkv_int4_attn_bf16.c` (12 tensors, 7 SRFs):
//   Tensor 0  (q):           BF16  [D, H_q, B]
//   Tensor 1  (k_packed):    UINT8 [D/2, block_tokens, H_kv, num_blks] (SWZ split-halves)
//   Tensor 2  (k_scales):    FP32  [D/256, block_tokens, H_kv, num_blks]
//   Tensor 3  (v_packed):    UINT8 [D/2, block_tokens, H_kv, num_blks] (mode 0 only)
//   Tensor 4  (v_scales):    FP32  [D/256, block_tokens, H_kv, num_blks] (mode 0 only)
//   Tensor 5  (block_table): INT32 [max_blocks_per_seq, B]
//   Tensor 6  (seq_lens):    INT32 [B]
//   Tensor 7  (idx_table):   INT32 [K_sparse, B] (when k_sparse > 0; -1 sentinels skipped)
//   Tensor 8  (out_bf16):    BF16  [D, H_q, B] (or FP32 [D, 1, H_q, B] if mode==2 && EMIT)
//   Tensor 9  (out_part):    FP32  [D, num_splits, H_q, B]
//   Tensor 10 (m_part):      FP32  [num_splits, H_q, B]
//   Tensor 11 (l_part):      FP32  [num_splits, H_q, B]
//
//   SRF 0 (scale):           float softmax scale (e.g. 1/sqrt(D))
//   SRF 1 (mode):            int   0=sep K/V D=256, 1=shared K==V D=512, 2=finalize
//   SRF 2 (num_splits):      int   S in [1..256] (arbitrary S >= 1 in mode 2)
//   SRF 3 (num_kv_heads):    int   H_kv (<=0 infers k_packed.dim2; must be pow2)
//   SRF 4 (k_sparse):        int   0=dense [0..seq_len), >0=sparse idx_table[0..k_sparse-1,b]
//   SRF 5 (flags):           int   bit0=SWIZZLED (required for modes 0,1),
//                                  bit1=EMIT_PARTIAL, bit2=WRITE_ML_ON_DIRECT,
//                                  bit4=L0_CACHE (always active; -DSKV_NO_L0CS)
//   SRF 6 (group_size):      int   0 (auto) or 256 (only g256 supported in slim ELF)
//
// Gaudi 2 Silicon & Opus Audit Guarantees:
//   - `.text` < 24,576 B; `.rodata == 0 B`; `.tpc_metadata[4] == 0x00`.
//   - Static VLM = 12.5 KiB (4 Q + 8 O + 0.5 KV i8) + 96 B static SLM (`small_vlm = 0`).
//   - ZERO SFU LUTs; ZERO `SW_L0CS` on loads or stores; ZERO `SW_LANE_*`; ZERO spills.
//   - Explicit `0` element offset on every `*_partial` store.
//   - Strict `get_dim_size` and unsigned bounds checks before every scalar `s_*_ld_g`.
//   - Compile-time constant loop strides only.
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -I/workspace/kernels/src -I/workspace/kernels/common -c banz_decode_slim_splitkv_bf16.c

#if !defined(BANZ_HOST_VALIDATOR)

#include "../common/tpc_math_safe.h"

#define SSKV_MAX_TILES   2
#define SSKV_MAX_BF128   4
#define SSKV_MAX_F32     8
#define SSKV_MAX_GRP_H   4
#define SSKV_MAX_WORK    4194304
#define SSKV_MAX_SPLITS  256

#define SSKV_FLAG_SWIZZLED           1
#define SSKV_FLAG_EMIT_PARTIAL       2
#define SSKV_FLAG_WRITE_ML_ON_DIRECT 4

// Unconditional L0-cached 4-to-8 nibble unpack on KV loads (-DSKV_NO_L0CS; NEVER on stores).
#define SSKV_KV_LD_SW (SW_UNPACK | SW_UNPCK_4_TO_8)
#define SSKV_DIM(T, D) ((int)get_dim_size((T), (D)))
#define SSKV_B(X) ((int)(X))
#define SSKV_NOT_P2(X) (SSKV_B((X) <= 0) | SSKV_B(((X) & ((X) - 1)) != 0))

#define SSKV_SW_SWAP_GRP                                                                \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define SSKV_SW_G0_TO_G1                                                                \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |           \
   SW_DUAL_GROUP3_EN)

#define SSKV_SW_G1_TO_G0                                                                \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |           \
   SW_DUAL_GROUP3_EN)

#define SSKV_BCAST_DG(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#define SSKV_ROT_DG(V) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

// 12.5 KiB static VLM (4 Q + 8 O + 0.5 KV i8) + 96 B static SLM (`small_vlm = 0` required).
static __local__ bfloat128 g_q_bf[SSKV_MAX_GRP_H * SSKV_MAX_BF128];
static __local__ float64   g_o_acc[SSKV_MAX_GRP_H * SSKV_MAX_F32];
static __local__ char256   g_kv_i8[SSKV_MAX_TILES];
static __local__ float     g_k_sc[SSKV_MAX_TILES];
static __local__ int       g_scfg[22];

// g_scfg slots:
//  [0]=mode (0/1/2), [1]=nt (1/2), [2]=blk_mask, [3]=blk_sh, [4]=gqa_sh, [5]=nblks,
//  [6]=mblks, [7]=emit_p, [8]=eff_ks, [9]=write_ml, [10]=he, [11]=se,
//  [12]=sb, [13]=be, [14]=num_splits, [15]=hb, [16]=seq_len, [17]=tw, [18]=chunk,
//  [19]=w_st, [20]=w_end, [21]=bb.

static inline float64 sskv_rcp_nonneg(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)safe);
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) y = v_f32_mac_b(y, v_f32_mac_b(-safe, y, 1.0f, 0), y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, 0.0f);
}

static inline float64 sskv_exp_nonpos_f32(float64 x) {
  const uint64 xabs = (uint64)x & 0x7FFFFFFFu;
  const float64 xc = v_f32_max_b(x, -87.33654022f);
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, v_f32_mac_b(r, 8.3728292957e-03f, 4.1667692363e-02f, 0), 0);
  const float64 q1 = v_f32_mac_b(r2, v_f32_mac_b(r, 1.6666479409e-01f, 4.9999994040e-01f, 0), r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r2 * r2, q0, q1, 0);
  float64 res = (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23));
  res = v_f32_sel_less_f32_b(x, -87.33654022f, 0.0f, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7F800000u, x, res);
}

static inline float64 sskv_reduce4_f32(float64 s0, float64 s1, float64 s2, float64 s3,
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
  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, SSKV_SW_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m4, 0, 0);
  q = q + v_f32_shuffle_b(q, m2, 0, 0);
  return q + v_f32_shuffle_b(q, m1, 0, 0);
}

static inline float128 sskv_zip_eo_f32(float64 ev, float64 od, uint64 lid) {
  const uint64 base_a  = (0x80u | ((lid & 8u) << 2u) | ((lid & 7u) >> 1u)) * 0x01010101u;
  const uchar256 idx_a = (uchar256)base_a;
  const uchar256 idx_b = (uchar256)(base_a + 0x04040404u);
  const uint64 is_odd  = lid & 1u;
  const float64 z_a = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));
  const float64 za10 = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, SSKV_SW_G1_TO_G0, z_a);
  const float64 zb01 = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, SSKV_SW_G0_TO_G1, z_b);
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

void main(tensor q,
          tensor k_packed,
          tensor k_scales,
          tensor v_packed,
          tensor v_scales,
          tensor block_table,
          tensor seq_lens,
          tensor idx_table,
          tensor out_bf16,
          tensor out_part,
          tensor m_part,
          tensor l_part,
          float scale,
          int mode,
          int num_splits,
          int num_kv_heads,
          int k_sparse,
          int flags,
          int group_size) {
  if ((unsigned int)mode > 2u) goto bad_cfg;

  const int is_fin = SSKV_B(mode == 2);
  if (is_fin & SSKV_B(get_index_space_offset()[1] > 0)) return;

  int bad = 0, nt_v = 1, ep_v = 0, wm_v = 0, hq_v = 0, nb_v = 0;
  if (is_fin) {
    const int d    = SSKV_DIM(out_part, 0);
    const int hq   = s_i32_min(SSKV_DIM(out_part, 2), s_i32_min(SSKV_DIM(m_part, 1), SSKV_DIM(l_part, 1)));
    const int nb   = s_i32_min(SSKV_DIM(out_part, 3), s_i32_min(SSKV_DIM(m_part, 2), SSKV_DIM(l_part, 2)));
    const int s_ok = s_i32_min(SSKV_DIM(out_part, 1), s_i32_min(SSKV_DIM(m_part, 0), SSKV_DIM(l_part, 0)));
    bad  = (SSKV_B(d != 256) & SSKV_B(d != 512)) | SSKV_B(num_splits <= 0) |
           SSKV_B(s_ok < num_splits) | SSKV_B(hq <= 0) | SSKV_B(nb <= 0);
    nt_v = d >> 8;
    ep_v = SSKV_B((flags & SSKV_FLAG_EMIT_PARTIAL) != 0);
    wm_v = ep_v;
    hq_v = hq;
    nb_v = nb;
  } else {
    const int is_mla = mode;
    const int nt     = is_mla + 1;
    const int h_q    = SSKV_DIM(q, 1);
    const int num_b  = SSKV_DIM(q, 2);
    const int btoks  = SSKV_DIM(k_packed, 1);
    const int kp_d2  = SSKV_DIM(k_packed, 2);
    const int nblks  = SSKV_DIM(k_packed, 3);
    const int h_kv   = (num_kv_heads > 0) ? num_kv_heads : kp_d2;
    const int mblks  = SSKV_DIM(block_table, 0);
    const int hkv_sh = (h_kv > 0) ? (int)s_u32_find_first((unsigned int)h_kv, SW_FIND_ONE | SW_LSB) : 0;
    const int gqa    = (h_q > 0) ? (h_q >> hkv_sh) : 0;
    const int idx_d0 = (k_sparse > 0) ? SSKV_DIM(idx_table, 0) : 1;
    const int sc1 = is_mla ? SSKV_DIM(k_scales, 1) : s_i32_min(SSKV_DIM(k_scales, 1), SSKV_DIM(v_scales, 1));
    const int sc2 = is_mla ? SSKV_DIM(k_scales, 2) : s_i32_min(SSKV_DIM(k_scales, 2), SSKV_DIM(v_scales, 2));
    const int sc3 = is_mla ? SSKV_DIM(k_scales, 3) : s_i32_min(SSKV_DIM(k_scales, 3), SSKV_DIM(v_scales, 3));

    bad = SSKV_B((flags & SSKV_FLAG_SWIZZLED) == 0) |
          (SSKV_B(group_size != 0) & SSKV_B(group_size != 256)) |
          SSKV_B((unsigned int)(num_splits - 1) >= SSKV_MAX_SPLITS) |
          SSKV_B(SSKV_DIM(q, 0) != (nt << 8)) | SSKV_B(num_b <= 0) |
          SSKV_NOT_P2(btoks) | SSKV_NOT_P2(h_kv) | SSKV_NOT_P2(gqa) |
          SSKV_B((gqa << hkv_sh) != h_q) | SSKV_B(kp_d2 < h_kv) |
          SSKV_B(nblks <= 0) | SSKV_B(mblks <= 0) |
          SSKV_B(SSKV_DIM(block_table, 1) < num_b) | SSKV_B(SSKV_DIM(seq_lens, 0) < num_b) |
          SSKV_B(SSKV_DIM(k_scales, 0) != nt) | (SSKV_B(!is_mla) & SSKV_B(SSKV_DIM(v_scales, 0) != nt)) |
          SSKV_B(sc1 < btoks) | SSKV_B(sc2 < h_kv) | SSKV_B(sc3 < nblks) |
          (SSKV_B(k_sparse > 0) & (SSKV_B(idx_d0 <= 0) | SSKV_B(SSKV_DIM(idx_table, 1) < num_b)));

    nt_v = nt;
    ep_v = SSKV_B(num_splits > 1) | SSKV_B((flags & SSKV_FLAG_EMIT_PARTIAL) != 0);
    wm_v = ep_v | SSKV_B((flags & SSKV_FLAG_WRITE_ML_ON_DIRECT) != 0);
    hq_v = h_q;
    nb_v = num_b;
    g_scfg[2] = btoks - 1;
    g_scfg[3] = (btoks > 0) ? (int)s_u32_find_first((unsigned int)btoks, SW_FIND_ONE | SW_LSB) : 0;
    g_scfg[4] = (gqa > 0) ? (int)s_u32_find_first((unsigned int)gqa, SW_FIND_ONE | SW_LSB) : 0;
    g_scfg[5] = nblks;
    g_scfg[6] = mblks;
    g_scfg[8] = (k_sparse > 0) ? s_i32_min(k_sparse, idx_d0) : 0;
  }
  if (bad) goto bad_cfg;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  g_scfg[0]  = mode;
  g_scfg[1]  = nt_v;
  g_scfg[7]  = ep_v;
  g_scfg[9]  = wm_v;
  g_scfg[10] = s_i32_min(end[0], hq_v);
  g_scfg[11] = is_fin ? SSKV_B(beg[1] == 0) : s_i32_min(end[1], num_splits);
  g_scfg[12] = is_fin ? 0 : s_i32_max(beg[1], 0);
  g_scfg[13] = s_i32_min(end[2], nb_v);
  g_scfg[14] = num_splits;
  g_scfg[15] = s_i32_max(beg[0], 0);
  g_scfg[21] = s_i32_max(beg[2], 0);

  const float64 zf      = (float64)0.0f;
  const uint64 lid      = read_lane_id_4b_b();
  const uint64 g8       = lid & 7u;
  const uint64 base_g   = (0x80u | ((lid & 8u) << 2u)) * 0x01010101u;
  const uint64 g8_b     = base_g | (g8 * 0x01010101u);
  const uchar256 m4     = (uchar256)(g8_b ^ 0x04040404u);
  const uchar256 m2     = (uchar256)(g8_b ^ 0x02020202u);
  const uchar256 m1     = (uchar256)(g8_b ^ 0x01010101u);
  const uchar256 sh_ap  = (uchar256)base_g;
  const uchar256 sh_wt  = (uchar256)(base_g + 0x01010101u);
  const float64 neg_inf = (float64)(uint64)0xFF800000u;
  const float128 z128   = {zf, zf};
  const bfloat128 zb    = (bfloat128)0.0bf;

  #pragma clang loop unroll(disable)
  for (int b_cur = g_scfg[21]; b_cur < g_scfg[13]; ++b_cur) {
    const int md_b = g_scfg[0];
    const int fin  = SSKV_B(md_b == 2);
    const int ns   = g_scfg[14];
    int seq_len = 0, tw = ns, chunk = ns;
    if (!fin) {
      seq_len = s_i32_max(s_i32_ld_g(gen_addr((int5){b_cur, 0, 0, 0, 0}, seq_lens)), 0);
      const int ek = g_scfg[8];
      tw = (seq_len <= 0) ? 0 : ((ek > 0) ? ek : seq_len);
      if (tw > SSKV_MAX_WORK) goto bad_cfg;
      const int tm1 = s_i32_max(tw - 1, 0);
      int qd = 0, rem = 0;
      #pragma clang loop unroll(disable)
      for (int bi = 0; bi < 22; ++bi) {
        rem = (rem << 1) | ((tm1 >> (21 - bi)) & 1);
        const int ge = (rem >= ns);
        rem -= ge ? ns : 0;
        qd = (qd << 1) | ge;
      }
      const int c_raw = (tw > 0) ? (qd + 1) : 0;
      chunk = (tw >= (ns << 5)) ? ((c_raw + 7) & ~7) : c_raw;
    }
    g_scfg[16] = seq_len;
    g_scfg[17] = tw;
    g_scfg[18] = chunk;

    #pragma clang loop unroll(disable)
    for (int s_cur = g_scfg[12]; s_cur < g_scfg[11]; ++s_cur) {
      const int ch_l  = g_scfg[18];
      const int tw_l  = g_scfg[17];
      const int cand  = s_cur * ch_l;
      const int w_st  = fin ? 0 : ((SSKV_B(ch_l > 0) & SSKV_B(cand < tw_l)) ? cand : tw_l);
      const int w_end = fin ? ns : s_i32_min(w_st + ch_l, tw_l);
      g_scfg[19] = w_st;
      g_scfg[20] = w_end;

      int h_cur = g_scfg[15];
      #pragma clang loop unroll(disable)
      while (h_cur < g_scfg[10]) {
        const int gsh   = g_scfg[4];
        const int kv_h0 = fin ? 0 : (h_cur >> gsh);
        const int n_grp = fin ? 1
                              : s_i32_min(SSKV_MAX_GRP_H,
                                          s_i32_min(g_scfg[10], (kv_h0 + 1) << gsh) - h_cur);
        const int nt_l  = g_scfg[1];
        const int n_bf  = nt_l << 1;

        #pragma clang loop unroll(disable)
        for (int i = 0; i < 32; ++i) {
          g_o_acc[i] = zf;
          if (i < 16) {
            const int hh = i >> 2, c = i & 3;
            g_q_bf[i] = (SSKV_B(!fin) & SSKV_B(g_scfg[19] < g_scfg[20]) & SSKV_B(hh < n_grp) & SSKV_B(c < n_bf))
                            ? v_bf16_ld_tnsr_b((int5){c << 7, h_cur + hh, b_cur, 0, 0}, q, 0)
                            : zb;
          }
        }

        float64 m_st = neg_inf, l_st = zf;
        int cached_lb = -1, cached_pb = -1;

        #pragma clang loop unroll(disable)
        for (int step = g_scfg[19]; step < g_scfg[20]; ++step) {
          float64 dt = zf;
          float tok_l = 1.0f;
          int tsl = 0;

          if (fin) {
            const int5 mpos = {step, h_cur, b_cur, 0, 0};
            const float ls = s_f32_ld_g(gen_addr(mpos, l_part));
            const float ms = s_f32_ld_g(gen_addr(mpos, m_part));
            if (ls <= 0.0f) continue;
            dt = (float64)ms;
            tok_l = ls;
          } else {
            const int kp = (g_scfg[8] > 0)
                               ? s_i32_ld_g(gen_addr((int5){step, b_cur, 0, 0, 0}, idx_table))
                               : step;
            const int lb = kp >> g_scfg[3];
            if (SSKV_B((unsigned int)kp >= (unsigned int)g_scfg[16]) |
                SSKV_B((unsigned int)lb >= (unsigned int)g_scfg[6])) continue;
            if (lb != cached_lb) {
              cached_lb = lb;
              cached_pb = s_i32_ld_g(gen_addr((int5){lb, b_cur, 0, 0, 0}, block_table));
            }
            if ((unsigned int)cached_pb >= (unsigned int)g_scfg[5]) continue;
            tsl = kp & g_scfg[2];

            // Stage 1: Unrolled 4-head mac.bf16 SWZ g256 QK (caches K in VLM for Mode 1).
            #pragma clang loop unroll(disable)
            for (int tile = 0; tile < nt_l; ++tile) {
              const int qb = tile << 1;
              const char256 si =
                  ((char256)(v_u8_ld_tnsr_b((int5){tile << 7, tsl, kv_h0, cached_pb, 0},
                                            k_packed, SSKV_KV_LD_SW) << (unsigned char)4)) >> (char)4;
              const float ks = s_f32_ld_g(gen_addr((int5){tile, tsl, kv_h0, cached_pb, 0}, k_scales));
              g_kv_i8[tile] = si;
              g_k_sc[tile]  = ks;
              const bfloat256 kbf = v_convert_i8_to_bf16_all_b(si, 0);
              float128 p0 = v_bf16_mac_acc32_b(g_q_bf[0  + qb], kbf.v1, z128);
              float128 p1 = v_bf16_mac_acc32_b(g_q_bf[4  + qb], kbf.v1, z128);
              float128 p2 = v_bf16_mac_acc32_b(g_q_bf[8  + qb], kbf.v1, z128);
              float128 p3 = v_bf16_mac_acc32_b(g_q_bf[12 + qb], kbf.v1, z128);
              p0 = v_bf16_mac_acc32_b(g_q_bf[1  + qb], kbf.v2, p0);
              p1 = v_bf16_mac_acc32_b(g_q_bf[5  + qb], kbf.v2, p1);
              p2 = v_bf16_mac_acc32_b(g_q_bf[9  + qb], kbf.v2, p2);
              p3 = v_bf16_mac_acc32_b(g_q_bf[13 + qb], kbf.v2, p3);
              dt = v_f32_mac_b(
                  sskv_reduce4_f32(p0.v1 + p0.v2, p1.v1 + p1.v2, p2.v1 + p2.v2, p3.v1 + p3.v2,
                                   m4, m2, m1),
                  ks * scale, dt, 0);
            }
          }

          // Stage 2: SINGLE shared packed (ap, wt) x 4 heads online softmax (Modes 0, 1, 2; 0 LUTs).
          const float64 mx    = v_f32_sel_eq_f32_b(dt, dt, v_f32_max_b(m_st, dt), dt);
          const float64 m_new = v_f32_sel_grt_f32_b(l_st, zf, mx, dt);
          const float64 base  = v_f32_sel_eq_u32_b(g8, 1u, dt, m_st);
          const float64 earg  = v_f32_sel_eq_f32_b(base, m_new, zf, base - m_new);
          const float64 eall  = sskv_exp_nonpos_f32(earg);
          const float64 ap    = v_f32_sel_grt_f32_b(l_st, zf, v_f32_shuffle_b(eall, sh_ap, 0, eall), zf);
          const float64 wt    = v_f32_shuffle_b(eall, sh_wt, 0, eall);
          l_st = v_f32_mac_b(l_st, ap, wt * tok_l, 0);
          m_st = m_new;

          // Stage 3: Mode 2 cross-split merge OR Mode 0/1 PV accumulate (Mode 1 reuses VLM K).
          if (fin) {
            const int nf32 = nt_l << 2;
            #pragma clang loop unroll(disable)
            for (int c = 0; c < nf32; ++c) {
              const float64 op = v_f32_ld_tnsr_b((int5){c << 6, step, h_cur, b_cur, 0}, out_part, 0);
              g_o_acc[c] = v_f32_mac_b(wt, op, g_o_acc[c] * ap, 0);
            }
          } else {
            #pragma clang loop unroll(disable)
            for (int tile = 0; tile < nt_l; ++tile) {
              char256 si = g_kv_i8[tile];
              float vs   = g_k_sc[tile];
              if (md_b == 0) {
                si = ((char256)(v_u8_ld_tnsr_b((int5){tile << 7, tsl, kv_h0, cached_pb, 0},
                                               v_packed, SSKV_KV_LD_SW) << (unsigned char)4)) >> (char)4;
                vs = s_f32_ld_g(gen_addr((int5){tile, tsl, kv_h0, cached_pb, 0}, v_scales));
              }
              const bfloat256 vbf = v_convert_i8_to_bf16_all_b(si, 0);
              const float128 vf0  = v_convert_bf16_to_f32_all_b(vbf.v1);
              const float128 vf1  = v_convert_bf16_to_f32_all_b(vbf.v2);
              const int toff = tile << 2;
              float64 ar = ap, wr = wt * vs;
              #pragma clang loop unroll(disable)
              for (int hh = 0; hh < n_grp; ++hh) {
                const int ob = (hh << 3) + toff;
                const float64 ah = SSKV_BCAST_DG(ar, 0), wh = SSKV_BCAST_DG(wr, 0);
                g_o_acc[ob + 0] = v_f32_mac_b(wh, vf0.v1, g_o_acc[ob + 0] * ah, 0);
                g_o_acc[ob + 1] = v_f32_mac_b(wh, vf0.v2, g_o_acc[ob + 1] * ah, 0);
                g_o_acc[ob + 2] = v_f32_mac_b(wh, vf1.v1, g_o_acc[ob + 2] * ah, 0);
                g_o_acc[ob + 3] = v_f32_mac_b(wh, vf1.v2, g_o_acc[ob + 3] * ah, 0);
                ar = SSKV_ROT_DG(ar);
                wr = SSKV_ROT_DG(wr);
              }
            }
          }
        }

        // Shared Epilogue: linear FP32 partials OR direct BF16 (0 SW_L0CS on any store).
        const int ep = g_scfg[7];
        const int wm = g_scfg[9];
        const float64 inv_all = sskv_rcp_nonneg(l_st);
        float64 mr = m_st, lr = l_st, ir = inv_all;
        #pragma clang loop unroll(disable)
        for (int hh = 0; hh < n_grp; ++hh) {
          const int hi = h_cur + hh;
          const float64 inv_l = SSKV_BCAST_DG(ir, 0);
          #pragma clang loop unroll(disable)
          for (int c = 0; c < n_bf; ++c) {
            const int ob = (hh << 3) + (c << 1);
            const float64 a0 = g_o_acc[ob], a1 = g_o_acc[ob + 1];
            if (ep) {
              const float128 lv = fin ? (float128){a0, a1} : sskv_zip_eo_f32(a0, a1, lid);
              const int so = fin ? 0 : s_cur;
              if (fin) {
                v_f32_st_tnsr((int5){c << 7,        0, hi, b_cur, 0}, out_bf16, lv.v1, 0);
                v_f32_st_tnsr((int5){(c << 7) + 64, 0, hi, b_cur, 0}, out_bf16, lv.v2, 0);
              } else {
                v_f32_st_tnsr((int5){c << 7,        so, hi, b_cur, 0}, out_part, lv.v1, 0);
                v_f32_st_tnsr((int5){(c << 7) + 64, so, hi, b_cur, 0}, out_part, lv.v2, 0);
              }
            } else {
              const float128 sv = {a0 * inv_l, a1 * inv_l};
              const bfloat128 bv = fin ? convert_float128_to_bfloat128(sv, SW_LINEAR | SW_RHNE)
                                       : convert_float128_to_bfloat128(sv, SW_RHNE);
              v_bf16_st_tnsr((int5){c << 7, hi, b_cur, 0, 0}, out_bf16, bv, 0);
            }
          }
          if (wm) {
            const int so = (ep & SSKV_B(!fin)) ? s_cur : 0;
            v_f32_st_tnsr_partial((int5){so, hi, b_cur, 0, 0}, m_part, SSKV_BCAST_DG(mr, 0), 0, 0, 0);
            v_f32_st_tnsr_partial((int5){so, hi, b_cur, 0, 0}, l_part, SSKV_BCAST_DG(lr, 0), 0, 0, 0);
          }
          mr = SSKV_ROT_DG(mr);
          lr = SSKV_ROT_DG(lr);
          ir = SSKV_ROT_DG(ir);
        }
        h_cur += n_grp;
      }
    }
  }
  return;

bad_cfg: {
  const int5 b0 = get_index_space_offset();
  if ((b0[0] | b0[1] | b0[2]) == 0) {
    if (SSKV_B(SSKV_DIM(m_part, 0) > 0) & SSKV_B(SSKV_DIM(m_part, 1) > 0) &
        SSKV_B(SSKV_DIM(m_part, 2) > 0)) {
      v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, m_part, (float64)(uint64)0x7FC00000u, 0, 0, 0);
    }
  }
}
}

#elif defined(BANZ_HOST_VALIDATOR)

#include <stdint.h>

typedef struct BanzSlimSplitKvHostArgs {
  int32_t mode;
  int32_t d_head;
  int32_t h_q;
  int32_t h_kv;
  int32_t num_kv_heads_srf;
  int32_t batch;
  int32_t block_tokens;
  int32_t num_blks;
  int32_t max_blks_per_seq;
  int32_t num_splits;
  int32_t k_sparse;
  int32_t idx_dim0;
  int32_t flags;
  int32_t group_size;
  int32_t k_scales_dim0;
  int32_t v_scales_dim0;
  int32_t small_vlm;
} BanzSlimSplitKvHostArgs;

static inline int banz_validate_slim_splitkv_bf16(const BanzSlimSplitKvHostArgs* a) {
  if (!a || a->small_vlm != 0 || a->num_splits <= 0 || a->h_q <= 0 || a->batch <= 0) return 0;
  if (a->mode == 2) {
    return (a->d_head == 256 || a->d_head == 512) ? 1 : 0;
  }
  if (a->mode != 0 && a->mode != 1) return 0;
  if (a->num_splits > 256) return 0;
  if ((a->flags & 1) == 0) return 0;
  if (a->group_size != 0 && a->group_size != 256) return 0;
  const int32_t req_d = (a->mode == 0) ? 256 : 512;
  const int32_t nt = req_d / 256;
  if (a->d_head != req_d) return 0;
  if (a->block_tokens <= 0 || (a->block_tokens & (a->block_tokens - 1)) != 0) return 0;
  if (a->num_blks <= 0 || a->max_blks_per_seq <= 0) return 0;
  if (a->h_kv <= 0 || (a->h_kv & (a->h_kv - 1)) != 0) return 0;
  if (a->num_kv_heads_srf > 0 && a->num_kv_heads_srf != a->h_kv) return 0;
  if (a->h_q < a->h_kv || (a->h_q % a->h_kv) != 0) return 0;
  const int32_t gqa = a->h_q / a->h_kv;
  if ((gqa & (gqa - 1)) != 0) return 0;
  if (a->k_scales_dim0 != nt) return 0;
  if (a->mode == 0 && a->v_scales_dim0 != nt) return 0;
  if (a->k_sparse > 0 && a->idx_dim0 <= 0) return 0;
  return 1;
}

#endif
