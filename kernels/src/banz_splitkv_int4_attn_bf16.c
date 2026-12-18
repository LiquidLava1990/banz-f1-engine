// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room 24-TPC Fused Split-KV Paged INT4 Decode Attention Kernel
// (`banz_splitkv_int4_attn_bf16.c`).
//
// Usable without BF16 KV dequantization scratch buffers by BOTH:
//   - Qwen4-35B-A3B: mode=0 (separate K/V paged GQA, D=256, H_kv=1..2, q_per_kv=2..16, block=128)
//   - GLM-5.3-Flash: mode=1 (shared latent K==V absorbed MLA, D=512, H_kv=1, q_per_kv=16, block=128)
//   - Cross-split online-softmax reduction: mode=2 (merges FP32 (out_part, m_part, l_part) -> BF16)
//
// Orthogonal FWHT invariance note (8 query tokens vs 2,097,152 cached KV rows at C=8 @ 256K):
//   Because normalized Hadamard rotation R = H * S (with diagonal sign flip S in {+1,-1}^D
//   and symmetric orthogonal H = H^T = H^-1) preserves inner products (<R q, R k> = <q, k>)
//   and commutes with softmax weighting (sum_t p_t (R v_t) = R (sum_t p_t v_t)), callers rotate
//   Q ONCE (forward, sign_mode=0 or +1) before this kernel and inverse-rotate O ONCE
//   (inverse, sign_mode=0 or -1) after finalize, leaving cached INT4 KV rotated in HBM
//   (at C=8 @ 256K: 8 query tokens vs 2,097,152 cached KV tokens per sequence set; for Qwen4
//   TP4 this is 32 Q + 32 O head-rows instead of 4,194,304 K+V head-rows per step).
//
// Microarchitectural highlights:
//   - Inline symmetric signed INT4 dequantization via hardware `SW_UNPACK | SW_UNPCK_4_TO_8`:
//       * Linear interleaved (LIN, flag bit 0 == 0):
//           byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)
//       * Pre-swizzled split-halves fast path (SWZ, flag bit 0 == 1):
//           byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)
//         matching `banz_int4_kv_quant_bf16(-T)` with 1-op `v_convert_i8_to_bf16_all_b(si, 0)`.
//   - Production symmetric group sizes: g256 (exact match to `banz_int4_kv_quant_bf16.c`) and
//     g128 (auto-detected from `D / get_dim_size(k_scales, 0)` or explicit `group_size`).
//     Sub-128 group sizes (g64, g32) are gated behind `SKV_FLAG_ALLOW_SUB128_G` (bit 3) and
//     rejected with `bad_cfg` by default until live silicon confirms `v_bf16_mac_acc32_b`
//     even/odd lane pairing across 32- and 64-element scale group boundaries.
//   - QK dot product via native 128-wide `v_bf16_mac_acc32_b` (`bf16(q) * bf16(int4_k)` has
//     <= 11 mantissa bits): FP32 scaled sum matching BF16-rounded dequant within <= 1 BF16 ULP.
//   - Mode 1 (K==V absorbed MLA, requires qk_rope_head_dim == 0) reads `k_packed` and `k_scales`
//     ONCE per token and caches sign-extended `char256` tiles + scales inside static VLM.
//   - 4-token online-softmax batching with 4-way back-to-back packed KV `ld_tnsr` issue (4x MLP),
//     up to 4-head GQA KV reuse (`n_grp in [1..4]`), and 19-op `skv_reduce4_f32` reduction.
//     Supports live A/B of 256 B L0 cache-line coalescing on packed KV loads via runtime
//     `SKV_FLAG_L0_CACHE` (bit 4) or compile-time `-DSKV_NO_L0CS` (0 `SW_L0CS` on any store!).
//   - Unified dense contiguous (`block_table` hoisted per block, shift/mask for pow2 block_tokens)
//     and sparse DSA (`idx_table [K_sparse, B]`, skipping `-1` sentinels with last-block cache).
//   - Single-pass online cross-split finalize (mode=2) supports arbitrary `num_splits >= 1` using
//     pure-SPU `tpc_scalar_exp_f32_safe`, skipping empty splits (`l_s <= 0.0f`) cleanly with zero
//     transient `(-inf) - (-inf)` NaN.
//   - Exact empty-split handling (`split_start >= total_work` or all indices skipped/invalid):
//     emits `m_part = -inf (0xFF800000u)`, `l_part = 0.0f`, `out_part = 0.0f` (zero NaN in mode 2!).
//   - 16.0 KiB total static VLM (4 KiB Q + 8 KiB O + 2 KiB K/V i8 + 2 KiB K/V scales) + 156 B SLM.
//
// Direct-SCAL Safety Gates:
//   - Compiled with:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -Isrc -Icommon -c banz_splitkv_int4_attn_bf16.c -o banz_splitkv_int4_attn_bf16.o
//   - `.text` strictly < 60,000 B (< 65,536 B I-cache).
//   - `.rodata` == 0 B.
//   - `.tpc_metadata[4]` == 0x00 (`small_vlm = 0`).
//   - Zero SFU LUTs (no `lookup_*`, `v_f32_reduce_*`, `v_rsqrt`, `v_reciprocal`, `v_exp`,
//     or `calc_fp_special`).
//   - Zero `SW_LANE_k` swizzles.
//   - `SW_L0CS` used ONLY on streaming KV packed vector loads (0 `SW_L0CS` on ANY store!).
//   - Explicit `0` offset on every `*_partial` load/store call.
//   - Strict `get_dim_size` bounds validation before every scalar `s_*_ld_g`.
//   - Zero scalar/vector register allocator spills.
//
// Host Precondition Asserts (caller MUST enforce before dispatch):
//   1. Set `small_vlm = 0` on the Direct-SCAL TPC descriptor (matches `.tpc_metadata[4] == 0x00`).
//   2. Set `l0cd = 0` on `q`, `k_scales`, `v_scales`, `block_table`, `seq_lens`, `idx_table`,
//      and finalize `m_part`/`l_part` descriptors so scalar/small vector loads hit L0 cache.
//   3. `mode in {0, 1, 2}`:
//        * 0: Separate K/V paged GQA (`k_packed/k_scales` and `v_packed/v_scales` valid).
//        * 1: Shared latent K==V absorbed MLA (`v_packed/v_scales` unread; may alias dummy).
//        * 2: Cross-split online-softmax finalize (`out_part, m_part, l_part -> out_bf16`).
//   4. `D in {256, 512}` (`D % 256 == 0`), `H_q >= 1`, `B >= 1`, `num_splits >= 1`.
//   5. For `mode in {0, 1}`: `H_kv >= 1`, `H_q >= H_kv`, `(H_q % H_kv) == 0`, `block_tokens >= 1`,
//      `num_blks >= 1`, `max_blocks_per_seq >= 1`.
//   6. Production `group_size in {0, 128, 256}` (`0` auto-detects `D / get_dim_size(k_scales, 0)`).
//      Sub-128 (`32`, `64`) is rejected (`bad_cfg` qNaN) unless `flags & SKV_FLAG_ALLOW_SUB128_G`
//      (bit 3, experimental pending live silicon check of `v_bf16_mac_acc32_b` lane order).
//      Caller should enforce `k_scales.dim0 == D / eff_group_size` (and `v_scales.dim0` in mode 0).
//   7. `k_packed` nibble packing MUST match `flags & SKV_FLAG_SWIZZLED` (`0 = LIN`, `1 = SWZ`).
//      When `mode == 0`, `v_packed` uses the same nibble packing and `eff_group_size` as `k_packed`.
//      Set `flags & SKV_FLAG_L0_CACHE` (bit 4) or compile with `-DSKV_NO_L0CS` to enable L0 line
//      coalescing on 128 B packed KV loads (requires `l0cd = 0` on `k_packed`/`v_packed`).
//   8. 3D index space:
//        * `mode in {0, 1}`: `grid_size = {H_q, num_splits, B}`, `box_size = {min(4, q_per_kv), 1, 1}`
//          (e.g. Qwen4 TP4 B=1: grid={4,24,1}, box={4,1,1} -> 24 TPCs;
//                Qwen4 TP4 B=8: grid={4,3,8},  box={4,1,1} -> 24 TPCs;
//                GLM53 TP4 B=1: grid={16,6,1}, box={4,1,1} -> 24 TPCs;
//                GLM53 TP4 B=8: grid={16,3,8}, box={4,1,1} -> 96 boxes = 4 full 24-TPC waves).
//        * `mode == 2`: `grid_size = {H_q, 1, B}`, `box_size = {1, 1, 1}` (boxes with `begin[1] > 0`
//          no-op safely). If `flags & SKV_FLAG_EMIT_PARTIAL`, `out_bf16` is bound as FP32
//          `[D, 1, H_q, B]` and slot 0 of `m_part`/`l_part` is overwritten in place after reading
//          all splits (non-idempotent: launch mode 2 once immediately after mode 0/1) for direct
//          consumption by `attn_online_finalize_bf16.o` (sums=`l_part`, acc=`out_bf16`).
//   9. Tensor `out_part` [D, num_splits, H_q, B], `m_part` [num_splits, H_q, B], and
//      `l_part` [num_splits, H_q, B] MUST be FP32 when `num_splits > 1` or `EMIT_PARTIAL` or `mode==2`.
//      On invalid config/dims, worker `(0,0,0)` writes quiet NaN `0x7FC00000u` to `m_part[0,0,0]`
//      (if `m_part` dims > 0) and exits cleanly without OOB access.
//
// Tensor Signatures (12 tensors):
//   Tensor 0  (q):           BF16  [D, H_q, B]
//   Tensor 1  (k_packed):    UINT8 [D/2, block_tokens, H_kv, num_blks]
//   Tensor 2  (k_scales):    FP32  [D/G, block_tokens, H_kv, num_blks]
//   Tensor 3  (v_packed):    UINT8 [D/2, block_tokens, H_kv, num_blks]
//   Tensor 4  (v_scales):    FP32  [D/G, block_tokens, H_kv, num_blks]
//   Tensor 5  (block_table): INT32 [max_blocks_per_seq, B]
//   Tensor 6  (seq_lens):    INT32 [B]
//   Tensor 7  (idx_table):   INT32 [K_sparse, B]
//   Tensor 8  (out_bf16):    BF16  [D, H_q, B]  (or FP32 [D, 1, H_q, B] if mode==2 && EMIT_PARTIAL)
//   Tensor 9  (out_part):    FP32  [D, num_splits, H_q, B]
//   Tensor 10 (m_part):      FP32  [num_splits, H_q, B]
//   Tensor 11 (l_part):      FP32  [num_splits, H_q, B]
//
// SRF Signatures (7 SRFs):
//   SRF 0 (scale):           float softmax scale (e.g. 0.0625f = 1/sqrt(256))
//   SRF 1 (mode):            int   0=sep K/V GQA, 1=shared K==V MLA, 2=cross-split finalize
//   SRF 2 (num_splits):      int   S >= 1
//   SRF 3 (num_kv_heads):    int   H_kv (<=0 infers from get_dim_size(k_packed, 2))
//   SRF 4 (k_sparse):        int   0=dense [0..seq_len), >0=sparse idx_table[0..k_sparse-1, b]
//   SRF 5 (flags):           int   bit0=SWIZZLED, bit1=EMIT_PARTIAL, bit2=WRITE_ML_ON_DIRECT,
//                                  bit3=ALLOW_SUB128_G (opt-in g32/g64), bit4=L0_CACHE (disable L0CS)
//   SRF 6 (group_size):      int   0=auto from k_scales.dim0, or explicit 128/256 (32/64 w/ bit3)

#include "../common/tpc_math_safe.h"

#if defined(BANZ_SPLITKV_NO_L0CS) && !defined(SKV_NO_L0CS)
#define SKV_NO_L0CS
#endif

#define SKV_MAX_TILES   2  // 2 * 256 = 512 elements max
#define SKV_MAX_BF128   4  // 4 * 128 = 512 BF16 elements
#define SKV_MAX_F32     8  // 8 * 64  = 512 FP32 elements
#define SKV_MAX_GRP_H   4  // up to 4 query heads sharing 1 KV head
#define SKV_BATCH_T     4  // 4 KV tokens per online-softmax update

#define SKV_FLAG_SWIZZLED           1
#define SKV_FLAG_EMIT_PARTIAL       2
#define SKV_FLAG_WRITE_ML_ON_DIRECT 4
#define SKV_FLAG_ALLOW_SUB128_G     8
#define SKV_FLAG_L0_CACHE           16

// Packed KV vector load switches (NEVER applied to any store!).
// Compile with -DSKV_NO_L0CS to force L0 caching unconditionally (0 SW_L0CS),
// or pass runtime flags |= SKV_FLAG_L0_CACHE to A/B 256 B HBM line coalescing.
#define SKV_KV_LD_SW_CACHED (SW_UNPACK | SW_UNPCK_4_TO_8)
#define SKV_KV_LD_SW_STREAM (SW_UNPACK | SW_UNPCK_4_TO_8 | SW_L0CS)

#define SKV_DIM(T, D) ((int)get_dim_size((T), (D)))

#define SKV_SW_SWAP_GRP                                                                   \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                  \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

#define SKV_SW_G0_TO_G1                                                                   \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |             \
   SW_DUAL_GROUP3_EN)

#define SKV_SW_G1_TO_G0                                                                   \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |             \
   SW_DUAL_GROUP3_EN)

#define SKV_BCAST_DG(V, DG) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, (DG), (DG), (DG), (DG), MkWrA(3, 3, 3, 3), 0)

#define SKV_ROT_DG(V) \
  v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, 1, 2, 3, 0, MkWrA(3, 3, 3, 3), 0)

// Exact 16.0 KiB static VLM (4 + 8 + 2 + 2 = 16 KiB) + 156 B static SLM (0 regalloc spills).
static __local__ bfloat128 g_q_bf[SKV_MAX_GRP_H * SKV_MAX_BF128];
static __local__ float64   g_o_acc[SKV_MAX_GRP_H * SKV_MAX_F32];
static __local__ char256   g_kv_i8[SKV_BATCH_T * SKV_MAX_TILES];
static __local__ float64   g_kv_sc[SKV_BATCH_T * SKV_MAX_TILES];

static __local__ int            g_tok_pb[SKV_BATCH_T];
static __local__ int            g_tok_sl[SKV_BATCH_T];
static volatile __local__ float g_scale_s;

enum {
  CFG_BLK_TOKS = 0,
  CFG_NUM_BLKS = 1,
  CFG_MAX_BLKS = 2,
  CFG_H_KV     = 3,
  CFG_GQA_GRP  = 4,
  CFG_POW2_BLK = 5,
  CFG_BLK_SH   = 6,
  CFG_EFF_KS   = 7,
  CFG_H_BEGIN  = 8,
  CFG_H_END    = 9,
  CFG_S_BEGIN  = 10,
  CFG_S_END    = 11,
  CFG_B_END    = 12,
  CFG_SEQ_LEN  = 13,
  CFG_WORK_ST  = 14,
  CFG_WORK_END = 15,
  CFG_CHUNK    = 16,
  CFG_TOT_WORK = 17,
  CFG_MODE     = 18,
  CFG_NSPLITS  = 19,
  CFG_FLAGS    = 20,
  CFG_NTILES   = 21,
  CFG_SC_KIND  = 22,
  CFG_EMIT_P   = 23,
  CFG_B_CUR    = 24,
  CFG_S_CUR    = 25,
  CFG_HEAD_CUR = 26,
  CFG_KV_H0    = 27,
  CFG_N_GRP    = 28,
  CFG_Q_CNT    = 29,
  CFG_WIN_LO   = 30,
  CFG_COUNT    = 31
};
static volatile __local__ int g_cfg[CFG_COUNT];

#if defined(SKV_GLM_TURBO)
#define SKV_CFG_MODE    1
#define SKV_CFG_SC_KIND 0
#define SKV_CFG_SWZ     SKV_FLAG_SWIZZLED
#else
#define SKV_CFG_MODE    g_cfg[CFG_MODE]
#define SKV_CFG_SC_KIND g_cfg[CFG_SC_KIND]
#define SKV_CFG_SWZ     (g_cfg[CFG_FLAGS] & SKV_FLAG_SWIZZLED)
#endif

static inline float64 skv_neg_inf_f32(void) {
  return (float64)(uint64)0xFF800000u;
}

static inline float skv_neg_inf_scalar(void) {
  union {
    unsigned int u;
    float f;
  } v = {0xFF800000u};
  return v.f;
}

static inline float64 skv_bcast_g0_f32(float64 sv) {
  const float64 d = SKV_BCAST_DG(sv, 0);
  return v_f32_mov_group_b(d, 0xFFFFFFFFu, SKV_SW_G0_TO_G1, d);
}

// Pure-VPU 4-way simultaneous 64-lane FP32 sum reduction (0 SFU LUTs, 19 VPU ops).
// Result: DG0 = sum(s0), DG1 = sum(s1), DG2 = sum(s2), DG3 = sum(s3).
static inline float64 skv_reduce4_f32(float64 s0,
                                      float64 s1,
                                      float64 s2,
                                      float64 s3,
                                      uchar256 m4,
                                      uchar256 m2,
                                      uchar256 m1) {
  const float64 a01 = v_f32_mov_dual_group_all_b(s1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s0);
  const float64 b01 = v_f32_mov_dual_group_all_b(s0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s1);
  const float64 p01 = a01 + b01;

  const float64 a23 = v_f32_mov_dual_group_all_b(s3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), s2);
  const float64 b23 = v_f32_mov_dual_group_all_b(s2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), s3);
  const float64 p23 = a23 + b23;

  float64 u = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
  u         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u);
  float64 w = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
  w         = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w);

  float64 q = u + w;
  q = q + v_f32_mov_group_b(q, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
  q = q + v_f32_shuffle_b(q, m4, 0, 0);
  q = q + v_f32_shuffle_b(q, m2, 0, 0);
  q = q + v_f32_shuffle_b(q, m1, 0, 0);
  return q;
}

static inline uint64 skv_rep_byte4(uint64 b) {
  b = b | (b << 8u);
  return b | (b << 16u);
}

// Exact inverse of `v_convert_bf16_to_f32_all_b`: interleaves even=[x0,x2,...,x126] and
// odd=[x1,x3,...,x127] into linear lo=[x0..x63] and hi=[x64..x127] using intra-group shuffles.
static inline float128 skv_zip_even_odd_f32(float64 ev, float64 od, uint64 lid) {
  const uint64 g_bit   = (lid & 8u) << 2u;
  const uint64 base_a  = 0x80u | g_bit | ((lid & 7u) >> 1u);
  const uchar256 idx_a = (uchar256)skv_rep_byte4(base_a);
  const uchar256 idx_b = (uchar256)skv_rep_byte4(base_a | 4u);
  const uint64 is_odd  = lid & 1u;

  const float64 z_a = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_a, 0, ev), v_f32_shuffle_b(od, idx_a, 0, od));
  const float64 z_b = v_f32_sel_eq_u32_b(
      is_odd, 0u, v_f32_shuffle_b(ev, idx_b, 0, ev), v_f32_shuffle_b(od, idx_b, 0, od));

  const float64 za_g1_to_g0 = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, SKV_SW_G1_TO_G0, z_a);
  const float64 zb_g0_to_g1 = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, SKV_SW_G0_TO_G1, z_b);

  float64 lo = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
  lo         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), lo);
  lo         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), lo);
  lo         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), lo);

  float64 hi = v_f32_mov_dual_group_all_b(z_a,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
  hi         = v_f32_mov_dual_group_all_b(za_g1_to_g0, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), hi);
  hi         = v_f32_mov_dual_group_all_b(zb_g0_to_g1, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), hi);
  hi         = v_f32_mov_dual_group_all_b(z_b,         0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), hi);

  const float128 res = {lo, hi};
  return res;
}

static inline char256 skv_sign_extend_i4(uchar256 u) {
  return ((char256)(u << (unsigned char)4)) >> (char)4;
}

static inline bfloat256 skv_i8_to_bf16_tile(char256 si, int is_swizzled) {
  if (is_swizzled != 0) {
    return v_convert_i8_to_bf16_all_b(si, 0);
  }
  return convert_char256_to_bfloat256(si, SW_LINEAR);
}

// Load per-tile scale representation (L0-cached, NO SW_L0CS):
//   scale_kind == 0 (g256): broadcast single FP32 scale across all 64 lanes.
//   scale_kind == 1 (g128): replicate [s0, s1] in every 8-lane group.
//   scale_kind == 2 (g64):  replicate [s0..s3] in every 8-lane group.
//   scale_kind == 3 (g32):  replicate [s0..s7] in every 8-lane group.
static inline float64 skv_load_scale_rep(tensor scales_t,
                                         int tile,
                                         int sl,
                                         int kv_h,
                                         int pb,
                                         int scale_kind) {
  const int cnt_m1 = (1 << scale_kind) - 1;
  const float64 sv = v_f32_ld_tnsr_partial_b(
      (int5){tile << scale_kind, sl, kv_h, pb, 0}, scales_t, (char)cnt_m1, 0);
  return skv_bcast_g0_f32(sv);
}

static inline int skv_check_kv_4d(tensor packed_t,
                                  tensor scales_t,
                                  int half_d,
                                  int scales_per_head,
                                  int block_tokens,
                                  int h_kv,
                                  int num_cache_blocks) {
  if (SKV_DIM(packed_t, 0) < half_d ||
      SKV_DIM(packed_t, 1) < block_tokens ||
      SKV_DIM(packed_t, 2) < h_kv ||
      SKV_DIM(packed_t, 3) < num_cache_blocks ||
      SKV_DIM(scales_t, 0) < scales_per_head ||
      SKV_DIM(scales_t, 1) < block_tokens ||
      SKV_DIM(scales_t, 2) < h_kv ||
      SKV_DIM(scales_t, 3) < num_cache_blocks) {
    return 0;
  }
  return 1;
}

static inline int skv_check_ml_3d(tensor m_part, tensor l_part, int d0, int h_q, int num_b) {
  if (SKV_DIM(m_part, 0) < d0 || SKV_DIM(m_part, 1) < h_q || SKV_DIM(m_part, 2) < num_b ||
      SKV_DIM(l_part, 0) < d0 || SKV_DIM(l_part, 1) < h_q || SKV_DIM(l_part, 2) < num_b) {
    return 0;
  }
  return 1;
}

// Compute 256-element QK partial dot product for one head via `v_bf16_mac_acc32_b`
// (FP32 scaled sum matching BF16-rounded dequant within <= 1 BF16 ULP).
// Dual independent accumulators hide the 4-cycle mac.bf16 RAW latency; branchless across
// all group sizes (for g256, sc_lo == sc_hi == broadcast tile scale).
static inline float64 skv_qk_head_tile(int hh,
                                       int tile,
                                       bfloat128 k_lo,
                                       bfloat128 k_hi,
                                       float64 sc_lo,
                                       float64 sc_hi) {
  const int qb = hh * SKV_MAX_BF128 + (tile << 1);
  const float128 z128 = {(float64)0.0f, (float64)0.0f};
  const float128 p0 = v_bf16_mac_acc32_b(g_q_bf[qb + 0], k_lo, z128);
  const float128 p1 = v_bf16_mac_acc32_b(g_q_bf[qb + 1], k_hi, z128);
  return v_f32_mac_b(p1.v1 + p1.v2, sc_hi, (p0.v1 + p0.v2) * sc_lo, 0);
}

// Single-pass online cross-split softmax reduction (mode == 2, arbitrary num_splits >= 1).
// Uses pure-SPU `tpc_scalar_exp_f32_safe` (0 SFU LUTs, 0 VRF waste, tiny .text).
// Skips empty splits (l_s <= 0.0f) and avoids (-inf) - (-inf) NaN cleanly.
static inline int skv_run_finalize(tensor out_bf16,
                                   tensor out_part,
                                   tensor m_part,
                                   tensor l_part,
                                   int num_splits,
                                   int flags,
                                   int5 begin,
                                   int5 end) {
  if (begin[1] > 0) {
    return 1;
  }
  const int d_head = SKV_DIM(out_part, 0);
  const int s_dim  = SKV_DIM(out_part, 1);
  const int h_q    = SKV_DIM(out_part, 2);
  const int num_b  = SKV_DIM(out_part, 3);
  const int emit_unnorm = ((flags & SKV_FLAG_EMIT_PARTIAL) != 0) ? 1 : 0;

  if ((d_head != 256 && d_head != 512) || num_splits <= 0 || s_dim < num_splits ||
      h_q <= 0 || num_b <= 0 || !skv_check_ml_3d(m_part, l_part, num_splits, h_q, num_b)) {
    return 0;
  }
  if (emit_unnorm != 0) {
    if (SKV_DIM(out_bf16, 0) < d_head || SKV_DIM(out_bf16, 1) < 1 ||
        SKV_DIM(out_bf16, 2) < h_q || SKV_DIM(out_bf16, 3) < num_b) {
      return 0;
    }
  } else {
    if (SKV_DIM(out_bf16, 0) < d_head || SKV_DIM(out_bf16, 1) < h_q ||
        SKV_DIM(out_bf16, 2) < num_b) {
      return 0;
    }
  }

  const int n_f32   = d_head >> 6;  // 4 or 8
  const int n_bf128 = d_head >> 7;  // 2 or 4
  const int h_end   = s_i32_min(end[0], h_q);
  const int b_end   = s_i32_min(end[2], num_b);
  const float64 zero_f = (float64)0.0f;

  #pragma clang loop unroll(disable)
  for (int b = begin[2]; b < b_end; ++b) {
    #pragma clang loop unroll(disable)
    for (int h = begin[0]; h < h_end; ++h) {
      #pragma clang loop unroll(disable)
      for (int c = 0; c < n_f32; ++c) {
        g_o_acc[c] = zero_f;
      }

      float m_glob = skv_neg_inf_scalar();
      float l_glob = 0.0f;

      #pragma clang loop unroll(disable)
      for (int s = 0; s < num_splits; ++s) {
        const float ls = s_f32_ld_g(gen_addr((int5){s, h, b, 0, 0}, l_part));
        if (ls <= 0.0f) {
          continue;
        }
        const float ms = s_f32_ld_g(gen_addr((int5){s, h, b, 0, 0}, m_part));
        float m_new = ms;
        float a_old = 0.0f;
        float a_new = 1.0f;
        if (l_glob > 0.0f) {
          const int take_new = (ms > m_glob) ? 1 : 0;
          m_new = (take_new != 0) ? ms : ((ms != ms) ? ms : m_glob);
          const float diff = (take_new != 0) ? (m_glob - ms) : (ms - m_glob);
          const float e = (ms == m_glob) ? 1.0f : tpc_scalar_exp_f32_safe(diff);
          a_old = (take_new != 0) ? e : 1.0f;
          a_new = (take_new != 0) ? 1.0f : e;
        }
        l_glob = l_glob * a_old + ls * a_new;
        m_glob = m_new;

        const float64 va_old = (float64)a_old;
        const float64 va_new = (float64)a_new;
        #pragma clang loop unroll(disable)
        for (int c = 0; c < n_f32; ++c) {
          const float64 op = v_f32_ld_tnsr_b((int5){c << 6, s, h, b, 0}, out_part);
          g_o_acc[c] = v_f32_mac_b(va_new, op, g_o_acc[c] * va_old, 0);
        }
      }

      if (emit_unnorm != 0) {
        #pragma clang loop unroll(disable)
        for (int c = 0; c < n_f32; ++c) {
          v_f32_st_tnsr((int5){c << 6, 0, h, b, 0}, out_bf16, g_o_acc[c]);
        }
        v_f32_st_tnsr_partial((int5){0, h, b, 0, 0}, m_part, (float64)m_glob, 0, 0);
        v_f32_st_tnsr_partial((int5){0, h, b, 0, 0}, l_part, (float64)l_glob, 0, 0);
      } else {
        const float64 inv_l = tpc_rcp_nonneg_f32((float64)l_glob);
        #pragma clang loop unroll(disable)
        for (int c = 0; c < n_bf128; ++c) {
          const float128 pair = {
              g_o_acc[(c << 1) + 0] * inv_l,
              g_o_acc[(c << 1) + 1] * inv_l,
          };
          v_bf16_st_tnsr((int5){c << 7, h, b, 0, 0}, out_bf16,
                         convert_float128_to_bfloat128(pair, SW_LINEAR | SW_RHNE));
        }
      }
    }
  }
  return 1;
}


static inline uchar256 skv_ld_kv_u8(tensor t, int col, int sl, int kv_h, int pb, int use_l0) {
#ifdef SKV_NO_L0CS
  (void)use_l0;
  return v_u8_ld_tnsr_b((int5){col, sl, kv_h, pb, 0}, t, SKV_KV_LD_SW_CACHED);
#else
  if (use_l0 != 0) {
    return v_u8_ld_tnsr_b((int5){col, sl, kv_h, pb, 0}, t, SKV_KV_LD_SW_CACHED);
  }
  return v_u8_ld_tnsr_b((int5){col, sl, kv_h, pb, 0}, t, SKV_KV_LD_SW_STREAM);
#endif
}

// 4x-MLP prefetch + 4-way interleaved INT4 sign-extend (kept for fallback reference).
static inline __attribute__((unused)) void skv_prefetch8_i4(tensor t, int sb, int kv_h, int pb, int use_l0) {
  #pragma clang loop unroll(disable)
  for (int h = 0; h < 8; h += 4) {
    const int s = sb + h;
    uchar256 u0 = skv_ld_kv_u8(t, 0, s + 0, kv_h, pb, use_l0);
    uchar256 u1 = skv_ld_kv_u8(t, 0, s + 1, kv_h, pb, use_l0);
    uchar256 u2 = skv_ld_kv_u8(t, 0, s + 2, kv_h, pb, use_l0);
    uchar256 u3 = skv_ld_kv_u8(t, 0, s + 3, kv_h, pb, use_l0);
    u0 = u0 << (unsigned char)4;
    u1 = u1 << (unsigned char)4;
    u2 = u2 << (unsigned char)4;
    u3 = u3 << (unsigned char)4;
    g_kv_i8[h + 0] = ((char256)u0) >> (char)4;
    g_kv_i8[h + 1] = ((char256)u1) >> (char)4;
    g_kv_i8[h + 2] = ((char256)u2) >> (char)4;
    g_kv_i8[h + 3] = ((char256)u3) >> (char)4;
  }
}

// Non-positive pure-VPU Cody-Waite + Estrin degree-6 minimax expf (x <= 0, flushes < -87.33 to 0, propagates NaN).
static inline float64 skv_exp_nonpos_f32(float64 x) {
  const uint64 xabs = (uint64)x & 0x7fffffffu;
  const float64 xc = v_f32_max_b(x, -87.33654022f);
  const int64 ni = v_convert_f32_to_i32_b(xc * TPC_LOG2E_F32, SW_RHNE);
  const float64 nf = v_convert_i32_to_f32_b(ni, SW_RHNE);
  float64 r = v_f32_mac_b(nf, -TPC_LN2_HI_F32, xc, 0);
  r = v_f32_mac_b(nf, -TPC_LN2_LO_F32, r, 0);
  const float64 r2 = r * r;
  const float64 r4 = r2 * r2;
  const float64 q0 = v_f32_mac_b(r2, 1.3875052100e-03f, r * 8.3728292957e-03f + 4.1667692363e-02f, 0);
  const float64 q1 = v_f32_mac_b(r2, r * 1.6666479409e-01f + 4.9999994040e-01f, r + 1.0f, 0);
  const float64 mant = v_f32_mac_b(r4, q0, q1, 0);
  float64 res = (float64)v_i32_add_b((int64)mant, v_i32_shl_b(ni, 23));
  res = v_f32_sel_less_f32_b(x, -87.33654022f, 0.0f, res);
  return v_f32_sel_grt_u32_b(xabs, 0x7f800000u, x, res);
}

// High-throughput branchless 8-token VRF-resident Mode 0 (D=256, g256, SWZ, 4Q:1KV, dense, pow2 block).
// Reuses existing static VLM g_kv_i8[8] and g_kv_sc[8] (0 extra VLM!), keeps all 16 FP32 output
// accumulators resident in VRFs across the entire split, interleaves 4-way INT4 sign-extend and
// 4-token intra-DG butterfly reduction to hide 4-cycle VPU RAW latency, packs all 9 softmax
// exponents x 4 heads (36 exps) into ONE skv_exp_nonpos_f32 call, and runs 16 zero-NOP mac.f32
// per token in PV with incrementing shuffle mask (zero mul.i32 inside inner loop).
static inline __attribute__((unused)) float128 skv_fast_m0_d256_4h_swz_g256(tensor k_packed,
                                                    tensor k_scales,
                                                    tensor v_packed,
                                                    tensor v_scales,
                                                    tensor block_table,
                                                    int b_loc,
                                                    int kv_h0,
                                                    int w_st,
                                                    int w_end_a8,
                                                    int btoks,
                                                    int nblks,
                                                    int mblks,
                                                    int bsh,
                                                    int use_l0,
                                                    float scale_f,
                                                    uint64 lid,
                                                    uchar256 m4,
                                                    uchar256 m2,
                                                    uchar256 m1,
                                                    float64 m_st,
                                                    float64 l_st) {
  const float64 zf = (float64)0.0f;
  const float128 z128 = {zf, zf};
  float64 o00 = zf, o01 = zf, o02 = zf, o03 = zf;
  float64 o10 = zf, o11 = zf, o12 = zf, o13 = zf;
  float64 o20 = zf, o21 = zf, o22 = zf, o23 = zf;
  float64 o30 = zf, o31 = zf, o32 = zf, o33 = zf;
  const int bmask = btoks - 1;
  const uint64 shm_base_u = (0x80u | ((lid & 8u) << 2u)) * 0x01010101u;

  int pos = w_st;
  #pragma clang loop unroll(disable)
  while (pos < w_end_a8) {
    const int lb = pos >> bsh;
    if (lb < 0 || lb >= mblks) {
      break;
    }
    int sl = pos & bmask;
    const int take = s_i32_min(w_end_a8 - pos, btoks - sl);
    pos += take;
    const int pb = s_i32_ld_g(gen_addr((int5){lb, b_loc, 0, 0, 0}, block_table));
    if (pb < 0 || pb >= nblks) {
      continue;
    }

    const int n8 = take >> 3;
    #pragma clang loop unroll(disable)
    for (int bi = 0; bi < n8; ++bi) {
      const int sb = sl;
      sl += 8;

      // Stage 1a (Wave-27 direct-register + 2-token interleaved cross-DG): ZERO g_kv_i8 VLM round-trip!
      #pragma clang loop unroll(disable)
      for (int tk = 0; tk < 8; tk += 2) {
        uchar256 ku0 = skv_ld_kv_u8(k_packed, 0, sb + tk + 0, kv_h0, pb, use_l0);
        uchar256 ku1 = skv_ld_kv_u8(k_packed, 0, sb + tk + 1, kv_h0, pb, use_l0);
        ku0 = ku0 << (unsigned char)4;
        ku1 = ku1 << (unsigned char)4;
        const char256 ki0 = ((char256)ku0) >> (char)4;
        const char256 ki1 = ((char256)ku1) >> (char)4;
        const bfloat256 kbf0 = v_convert_i8_to_bf16_all_b(ki0, 0);
        const bfloat256 kbf1 = v_convert_i8_to_bf16_all_b(ki1, 0);
        float128 p0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 0], kbf0.v1, z128);
        float128 p1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 0], kbf0.v1, z128);
        float128 p2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 0], kbf0.v1, z128);
        float128 p3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 0], kbf0.v1, z128);
        p0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 1], kbf0.v2, p0);
        p1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 1], kbf0.v2, p1);
        p2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 1], kbf0.v2, p2);
        p3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 1], kbf0.v2, p3);
        const float64 d0 = p0.v1 + p0.v2;
        const float64 d1 = p1.v1 + p1.v2;
        const float64 d2 = p2.v1 + p2.v2;
        const float64 d3 = p3.v1 + p3.v2;

        float128 q0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 0], kbf1.v1, z128);
        float128 q1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 0], kbf1.v1, z128);
        float128 q2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 0], kbf1.v1, z128);
        float128 q3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 0], kbf1.v1, z128);
        q0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 1], kbf1.v2, q0);
        q1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 1], kbf1.v2, q1);
        q2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 1], kbf1.v2, q2);
        q3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 1], kbf1.v2, q3);
        const float64 e0 = q0.v1 + q0.v2;
        const float64 e1 = q1.v1 + q1.v2;
        const float64 e2 = q2.v1 + q2.v2;
        const float64 e3 = q3.v1 + q3.v2;

        // Interleaved 2-token cross-DG reduction (hides 4-cycle VPU RAW latency!)
        const float64 a01 = v_f32_mov_dual_group_all_b(d1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), d0);
        const float64 b01 = v_f32_mov_dual_group_all_b(d0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), d1);
        const float64 a23 = v_f32_mov_dual_group_all_b(d3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), d2);
        const float64 b23 = v_f32_mov_dual_group_all_b(d2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), d3);
        const float64 c01 = v_f32_mov_dual_group_all_b(e1, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), e0);
        const float64 f01 = v_f32_mov_dual_group_all_b(e0, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), e1);
        const float64 c23 = v_f32_mov_dual_group_all_b(e3, 0xFFFFFFFFu, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), e2);
        const float64 f23 = v_f32_mov_dual_group_all_b(e2, 0xFFFFFFFFu, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), e3);
        const float64 p01 = a01 + b01;
        const float64 p23 = a23 + b23;
        const float64 q01 = c01 + f01;
        const float64 q23 = c23 + f23;
        float64 u0 = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
        float64 w0 = v_f32_mov_dual_group_all_b(p01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
        float64 u1 = v_f32_mov_dual_group_all_b(q01, 0xFFFFFFFFu, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
        float64 w1 = v_f32_mov_dual_group_all_b(q01, 0xFFFFFFFFu, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
        u0 = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u0);
        w0 = v_f32_mov_dual_group_all_b(p23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w0);
        u1 = v_f32_mov_dual_group_all_b(q23, 0xFFFFFFFFu, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u1);
        w1 = v_f32_mov_dual_group_all_b(q23, 0xFFFFFFFFu, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w1);
        g_kv_sc[tk + 0] = u0 + w0;
        g_kv_sc[tk + 1] = u1 + w1;
      }

      // Stage 1b: 4-token INTERLEAVED intra-DG butterfly (eliminates 4-cycle VPU RAW stalls!)
      float64 m_blk = skv_neg_inf_f32();
      #pragma clang loop unroll(disable)
      for (int h = 0; h < 8; h += 4) {
        const float ks0 = s_f32_ld_g(gen_addr((int5){0, sb + h + 0, kv_h0, pb, 0}, k_scales)) * scale_f;
        const float ks1 = s_f32_ld_g(gen_addr((int5){0, sb + h + 1, kv_h0, pb, 0}, k_scales)) * scale_f;
        const float ks2 = s_f32_ld_g(gen_addr((int5){0, sb + h + 2, kv_h0, pb, 0}, k_scales)) * scale_f;
        const float ks3 = s_f32_ld_g(gen_addr((int5){0, sb + h + 3, kv_h0, pb, 0}, k_scales)) * scale_f;
        float64 r0 = g_kv_sc[h + 0], r1 = g_kv_sc[h + 1], r2 = g_kv_sc[h + 2], r3 = g_kv_sc[h + 3];
        r0 = r0 + v_f32_mov_group_b(r0, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
        r1 = r1 + v_f32_mov_group_b(r1, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
        r2 = r2 + v_f32_mov_group_b(r2, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
        r3 = r3 + v_f32_mov_group_b(r3, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
        r0 = r0 + v_f32_shuffle_b(r0, m4, 0, 0);
        r1 = r1 + v_f32_shuffle_b(r1, m4, 0, 0);
        r2 = r2 + v_f32_shuffle_b(r2, m4, 0, 0);
        r3 = r3 + v_f32_shuffle_b(r3, m4, 0, 0);
        r0 = r0 + v_f32_shuffle_b(r0, m2, 0, 0);
        r1 = r1 + v_f32_shuffle_b(r1, m2, 0, 0);
        r2 = r2 + v_f32_shuffle_b(r2, m2, 0, 0);
        r3 = r3 + v_f32_shuffle_b(r3, m2, 0, 0);
        r0 = (r0 + v_f32_shuffle_b(r0, m1, 0, 0)) * ks0;
        r1 = (r1 + v_f32_shuffle_b(r1, m1, 0, 0)) * ks1;
        r2 = (r2 + v_f32_shuffle_b(r2, m1, 0, 0)) * ks2;
        r3 = (r3 + v_f32_shuffle_b(r3, m1, 0, 0)) * ks3;
        g_kv_sc[h + 0] = r0; g_kv_sc[h + 1] = r1; g_kv_sc[h + 2] = r2; g_kv_sc[h + 3] = r3;
        const float64 mh = v_f32_max_b(v_f32_max_b(r0, r1), v_f32_max_b(r2, r3));
        m_blk = (h == 0) ? mh : v_f32_max_b(m_blk, mh);
      }

      // Stage 2: Single-call 16-lane-packed online softmax (ap + 8 tokens x 4 heads = 36 exps!)
      const float64 m_new  = v_f32_sel_grt_f32_b(l_st, zf, v_f32_max_b(m_st, m_blk), m_blk);
      const float64 m_safe = v_f32_sel_grt_f32_b(l_st, zf, m_st, m_new);
      float64 earg = v_f32_sel_grt_f32_b(l_st, zf, m_safe - m_new, -100.0f);
      const uint64 g16 = lid & 15u;
      #pragma clang loop unroll(disable)
      for (int tk = 0; tk < 8; ++tk) {
        earg = v_f32_sel_eq_u32_b(g16, (unsigned int)tk, g_kv_sc[tk] - m_new, earg);
      }
      const float64 eall  = skv_exp_nonpos_f32(earg);
      const float64 ap_dg = v_f32_mov_group_b(eall, 0xFFFFFFFFu, SKV_SW_G1_TO_G0, eall);
      const float64 ap    = v_f32_sel_grt_f32_b(l_st, zf, ap_dg, zf);

      float64 wsum = eall;
      wsum = wsum + v_f32_shuffle_b(wsum, m4, 0, 0);
      wsum = wsum + v_f32_shuffle_b(wsum, m2, 0, 0);
      wsum = wsum + v_f32_shuffle_b(wsum, m1, 0, 0);
      wsum = v_f32_mov_group_b(wsum, 0xFFFFFFFFu, SKV_SW_G0_TO_G1, wsum);
      l_st = v_f32_mac_b(l_st, ap, wsum, 0);
      m_st = m_new;

      const float64 a0 = SKV_BCAST_DG(ap, 0), a1 = SKV_BCAST_DG(ap, 1);
      const float64 a2 = SKV_BCAST_DG(ap, 2), a3 = SKV_BCAST_DG(ap, 3);
      o00 = o00 * a0; o10 = o10 * a1; o20 = o20 * a2; o30 = o30 * a3;
      o01 = o01 * a0; o11 = o11 * a1; o21 = o21 * a2; o31 = o31 * a3;
      o02 = o02 * a0; o12 = o12 * a1; o22 = o22 * a2; o32 = o32 * a3;
      o03 = o03 * a0; o13 = o13 * a1; o23 = o23 * a2; o33 = o33 * a3;

      const float64 ew = v_f32_mov_group_b(eall, 0xFFFFFFFFu, SKV_SW_G0_TO_G1, eall);
      uint64 shm_u = shm_base_u;

      // Stage 3 (Wave-27 direct-register V streaming): ZERO g_kv_i8 VLM round-trip, exact FP32 PV!
      #pragma clang loop unroll(disable)
      for (int tk = 0; tk < 8; ++tk) {
        const float vs = s_f32_ld_g(gen_addr((int5){0, sb + tk, kv_h0, pb, 0}, v_scales));
        uchar256 vu = skv_ld_kv_u8(v_packed, 0, sb + tk, kv_h0, pb, use_l0);
        vu = vu << (unsigned char)4;
        const char256 vi = ((char256)vu) >> (char)4;
        const bfloat256 vbf = v_convert_i8_to_bf16_all_b(vi, 0);
        const float64 sw = v_f32_shuffle_b(ew, (uchar256)shm_u, 0, ew) * vs;
        shm_u = shm_u + 0x01010101u;
        const float128 vf0 = v_convert_bf16_to_f32_all_b(vbf.v1);
        const float128 vf1 = v_convert_bf16_to_f32_all_b(vbf.v2);
        const float64 w0 = SKV_BCAST_DG(sw, 0), w1 = SKV_BCAST_DG(sw, 1);
        const float64 w2 = SKV_BCAST_DG(sw, 2), w3 = SKV_BCAST_DG(sw, 3);
        o00 = v_f32_mac_b(w0, vf0.v1, o00, 0); o10 = v_f32_mac_b(w1, vf0.v1, o10, 0);
        o20 = v_f32_mac_b(w2, vf0.v1, o20, 0); o30 = v_f32_mac_b(w3, vf0.v1, o30, 0);
        o01 = v_f32_mac_b(w0, vf0.v2, o01, 0); o11 = v_f32_mac_b(w1, vf0.v2, o11, 0);
        o21 = v_f32_mac_b(w2, vf0.v2, o21, 0); o31 = v_f32_mac_b(w3, vf0.v2, o31, 0);
        o02 = v_f32_mac_b(w0, vf1.v1, o02, 0); o12 = v_f32_mac_b(w1, vf1.v1, o12, 0);
        o22 = v_f32_mac_b(w2, vf1.v1, o22, 0); o32 = v_f32_mac_b(w3, vf1.v1, o32, 0);
        o03 = v_f32_mac_b(w0, vf1.v2, o03, 0); o13 = v_f32_mac_b(w1, vf1.v2, o13, 0);
        o23 = v_f32_mac_b(w2, vf1.v2, o23, 0); o33 = v_f32_mac_b(w3, vf1.v2, o33, 0);
      }
    }
  }

  g_o_acc[0 * SKV_MAX_F32 + 0] = o00; g_o_acc[0 * SKV_MAX_F32 + 1] = o01;
  g_o_acc[0 * SKV_MAX_F32 + 2] = o02; g_o_acc[0 * SKV_MAX_F32 + 3] = o03;
  g_o_acc[1 * SKV_MAX_F32 + 0] = o10; g_o_acc[1 * SKV_MAX_F32 + 1] = o11;
  g_o_acc[1 * SKV_MAX_F32 + 2] = o12; g_o_acc[1 * SKV_MAX_F32 + 3] = o13;
  g_o_acc[2 * SKV_MAX_F32 + 0] = o20; g_o_acc[2 * SKV_MAX_F32 + 1] = o21;
  g_o_acc[2 * SKV_MAX_F32 + 2] = o22; g_o_acc[2 * SKV_MAX_F32 + 3] = o23;
  g_o_acc[3 * SKV_MAX_F32 + 0] = o30; g_o_acc[3 * SKV_MAX_F32 + 1] = o31;
  g_o_acc[3 * SKV_MAX_F32 + 2] = o32; g_o_acc[3 * SKV_MAX_F32 + 3] = o33;
  const float128 ml = {m_st, l_st};
  return ml;
}

#if defined(SKV_GLM_TURBO)
// Sparse absorbed MLA for long chats: 4 query heads share one latent K==V row of 512 INT4 values, one FP32 scale per
// 256. Selected tokens come in runs of 4 (one pool). Packed INT4 is used as 16 * q (a left shift alone puts it in a
// signed byte), so the scales carry 1/16 and every product stays exact. All loops are unrolled enough to keep the
// vector slot busy; packed rows, weights and the 32 FP32 sums live in VLM.
static __local__ char256 g_t_i8[2 * 4];      // [tile][token]
static __local__ float64 g_t_w[2 * 4 * 4];   // [tile][token][head], scaled softmax weights
static __local__ float64 g_t_d[4];           // [token], 4 head logits, one per dual group
static __local__ float   g_t_s[2 * 4];       // [tile][token]
static __local__ int     g_t_pos;

#define SKV_T_MOVDG(V, A, B, C, D, M, I) v_f32_mov_dual_group_all_b((V), 0xFFFFFFFFu, A, B, C, D, M, (I))

// Eight 128 lane products for one token and one 256 value tile: 4 heads, both halves.
#define SKV_T_QK(P, KB, TL)                                                         \
  P##0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 2 * (TL) + 0], KB.v1, z128); \
  P##1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 2 * (TL) + 0], KB.v1, z128); \
  P##2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 2 * (TL) + 0], KB.v1, z128); \
  P##3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 2 * (TL) + 0], KB.v1, z128); \
  P##0 = v_bf16_mac_acc32_b(g_q_bf[0 * SKV_MAX_BF128 + 2 * (TL) + 1], KB.v2, P##0); \
  P##1 = v_bf16_mac_acc32_b(g_q_bf[1 * SKV_MAX_BF128 + 2 * (TL) + 1], KB.v2, P##1); \
  P##2 = v_bf16_mac_acc32_b(g_q_bf[2 * SKV_MAX_BF128 + 2 * (TL) + 1], KB.v2, P##2); \
  P##3 = v_bf16_mac_acc32_b(g_q_bf[3 * SKV_MAX_BF128 + 2 * (TL) + 1], KB.v2, P##3)

static inline float128 skv_turbo_run(tensor k_packed, tensor k_scales, tensor block_table, tensor idx_table,
                                     uint64 g8, uint64 grp_bit, uchar256 m4, uchar256 m2, uchar256 m1,
                                     float64 m_st, float64 l_st) {
  const float64 zf = (float64)0.0f;
  const float128 z128 = {zf, zf};
  const int b_loc = g_cfg[CFG_B_CUR];
  const int kv_h = g_cfg[CFG_KV_H0];
  const int last = g_cfg[CFG_WORK_END] - 3;
  const int bsh = g_cfg[CFG_BLK_SH];
  const int bmask = g_cfg[CFG_BLK_TOKS] - 1;
  const int nblks = g_cfg[CFG_NUM_BLKS];
  const int lim = s_i32_min(g_cfg[CFG_SEQ_LEN], g_cfg[CFG_MAX_BLKS] << bsh) - 3;
  const int wlo = g_cfg[CFG_WIN_LO];
  const int sparse = (g_cfg[CFG_EFF_KS] > 0) ? 1 : 0;
  const float scale_16 = g_scale_s * 0.0625f;
  int pos = g_t_pos;

  #pragma clang loop unroll(disable)
  while (pos < last) {
    int t0 = pos;
    int odd = 0;
    if (sparse != 0) {
      t0 = s_i32_ld_g(gen_addr((int5){pos + 0, b_loc, 0, 0, 0}, idx_table));
      const int t1 = s_i32_ld_g(gen_addr((int5){pos + 1, b_loc, 0, 0, 0}, idx_table));
      const int t2 = s_i32_ld_g(gen_addr((int5){pos + 2, b_loc, 0, 0, 0}, idx_table));
      const int t3 = s_i32_ld_g(gen_addr((int5){pos + 3, b_loc, 0, 0, 0}, idx_table));
      odd = (t1 - t0 - 1) | (t2 - t0 - 2) | (t3 - t0 - 3) | (int)(t0 < wlo);
    }
    const int sl = t0 & bmask;
    odd |= (int)(t0 >= lim) | (int)(sl + 3 > bmask);
    if (odd != 0) {
      break;
    }
    const int pb = s_i32_ld_g(gen_addr((int5){t0 >> bsh, b_loc, 0, 0, 0}, block_table));
    pos += 4;
    if (pb < 0 || pb >= nblks) {
      continue;
    }

    // Logits: two tokens at a time hide the 4 cycle latency.
    #pragma clang loop unroll(disable)
    for (int tk = 0; tk < 4; tk += 2) {
      const char256 a0 = (char256)(skv_ld_kv_u8(k_packed, 0, sl + tk, kv_h, pb, 1) << (unsigned char)4);
      const char256 a1 = (char256)(skv_ld_kv_u8(k_packed, 128, sl + tk, kv_h, pb, 1) << (unsigned char)4);
      const char256 b0 = (char256)(skv_ld_kv_u8(k_packed, 0, sl + tk + 1, kv_h, pb, 1) << (unsigned char)4);
      const char256 b1 = (char256)(skv_ld_kv_u8(k_packed, 128, sl + tk + 1, kv_h, pb, 1) << (unsigned char)4);
      const float sa0 = s_f32_ld_g(gen_addr((int5){0, sl + tk, kv_h, pb, 0}, k_scales));
      const float sa1 = s_f32_ld_g(gen_addr((int5){1, sl + tk, kv_h, pb, 0}, k_scales));
      const float sb0 = s_f32_ld_g(gen_addr((int5){0, sl + tk + 1, kv_h, pb, 0}, k_scales));
      const float sb1 = s_f32_ld_g(gen_addr((int5){1, sl + tk + 1, kv_h, pb, 0}, k_scales));
      g_t_i8[0 + tk] = a0; g_t_i8[4 + tk] = a1; g_t_i8[0 + tk + 1] = b0; g_t_i8[4 + tk + 1] = b1;
      g_t_s[0 + tk] = sa0; g_t_s[4 + tk] = sa1; g_t_s[0 + tk + 1] = sb0; g_t_s[4 + tk + 1] = sb1;
      const float ca0 = sa0 * scale_16, ca1 = sa1 * scale_16, cb0 = sb0 * scale_16, cb1 = sb1 * scale_16;

      float128 p0, p1, p2, p3, r0, r1, r2, r3;
      const bfloat256 ka0 = v_convert_i8_to_bf16_all_b(a0, 0);
      const bfloat256 kb0 = v_convert_i8_to_bf16_all_b(b0, 0);
      SKV_T_QK(p, ka0, 0);
      SKV_T_QK(r, kb0, 0);
      float64 d0 = (p0.v1 + p0.v2) * ca0, d1 = (p1.v1 + p1.v2) * ca0, d2 = (p2.v1 + p2.v2) * ca0, d3 = (p3.v1 + p3.v2) * ca0;
      float64 e0 = (r0.v1 + r0.v2) * cb0, e1 = (r1.v1 + r1.v2) * cb0, e2 = (r2.v1 + r2.v2) * cb0, e3 = (r3.v1 + r3.v2) * cb0;
      const bfloat256 ka1 = v_convert_i8_to_bf16_all_b(a1, 0);
      const bfloat256 kb1 = v_convert_i8_to_bf16_all_b(b1, 0);
      SKV_T_QK(p, ka1, 1);
      SKV_T_QK(r, kb1, 1);
      d0 = v_f32_mac_b(p0.v1 + p0.v2, ca1, d0, 0); d1 = v_f32_mac_b(p1.v1 + p1.v2, ca1, d1, 0);
      d2 = v_f32_mac_b(p2.v1 + p2.v2, ca1, d2, 0); d3 = v_f32_mac_b(p3.v1 + p3.v2, ca1, d3, 0);
      e0 = v_f32_mac_b(r0.v1 + r0.v2, cb1, e0, 0); e1 = v_f32_mac_b(r1.v1 + r1.v2, cb1, e1, 0);
      e2 = v_f32_mac_b(r2.v1 + r2.v2, cb1, e2, 0); e3 = v_f32_mac_b(r3.v1 + r3.v2, cb1, e3, 0);

      // 4 heads x 64 lanes -> one value per head, two tokens interleaved.
      const float64 p01 = SKV_T_MOVDG(d1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), d0) + SKV_T_MOVDG(d0, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), d1);
      const float64 q01 = SKV_T_MOVDG(e1, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), e0) + SKV_T_MOVDG(e0, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), e1);
      const float64 p23 = SKV_T_MOVDG(d3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), d2) + SKV_T_MOVDG(d2, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), d3);
      const float64 q23 = SKV_T_MOVDG(e3, 0, 0, 0, 1, MkWrA(0, 0, 3, 3), e2) + SKV_T_MOVDG(e2, 2, 3, 0, 0, MkWrA(3, 3, 0, 0), e3);
      float64 u0 = SKV_T_MOVDG(p01, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0), u1 = SKV_T_MOVDG(q01, 0, 2, 0, 0, MkWrA(3, 3, 0, 0), 0);
      float64 w0 = SKV_T_MOVDG(p01, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0), w1 = SKV_T_MOVDG(q01, 1, 3, 0, 0, MkWrA(3, 3, 0, 0), 0);
      u0 = SKV_T_MOVDG(p23, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u0); u1 = SKV_T_MOVDG(q23, 0, 0, 0, 2, MkWrA(0, 0, 3, 3), u1);
      w0 = SKV_T_MOVDG(p23, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w0); w1 = SKV_T_MOVDG(q23, 0, 0, 1, 3, MkWrA(0, 0, 3, 3), w1);
      u0 = u0 + w0; u1 = u1 + w1;
      u0 = u0 + v_f32_mov_group_b(u0, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0); u1 = u1 + v_f32_mov_group_b(u1, 0xFFFFFFFFu, SKV_SW_SWAP_GRP, 0);
      u0 = u0 + v_f32_shuffle_b(u0, m4, 0, 0); u1 = u1 + v_f32_shuffle_b(u1, m4, 0, 0);
      u0 = u0 + v_f32_shuffle_b(u0, m2, 0, 0); u1 = u1 + v_f32_shuffle_b(u1, m2, 0, 0);
      u0 = u0 + v_f32_shuffle_b(u0, m1, 0, 0); u1 = u1 + v_f32_shuffle_b(u1, m1, 0, 0);
      g_t_d[tk] = u0; g_t_d[tk + 1] = u1;
    }

    // Online softmax over the 4 tokens and the running state (one packed exp, as in the general path).
    const float64 d0 = g_t_d[0], d1 = g_t_d[1], d2 = g_t_d[2], d3 = g_t_d[3];
    const float64 mb = v_f32_max_b(v_f32_max_b(d0, d1), v_f32_max_b(d2, d3));
    const float64 m_new = v_f32_sel_grt_f32_b(l_st, zf, v_f32_max_b(m_st, mb), mb);
    const float64 m_safe = v_f32_sel_grt_f32_b(l_st, zf, m_st, m_new);
    float64 earg = v_f32_sel_grt_f32_b(l_st, zf, m_safe - m_new, -100.0f);
    earg = v_f32_sel_eq_u32_b(g8, 1u, d0 - m_new, earg);
    earg = v_f32_sel_eq_u32_b(g8, 2u, d1 - m_new, earg);
    earg = v_f32_sel_eq_u32_b(g8, 3u, d2 - m_new, earg);
    earg = v_f32_sel_eq_u32_b(g8, 4u, d3 - m_new, earg);
    const float64 eall = skv_exp_nonpos_f32(earg);
    const uint64 sh = (0x80u | grp_bit) * 0x01010101u;
    const float64 ap = v_f32_sel_grt_f32_b(l_st, zf, v_f32_shuffle_b(eall, (uchar256)sh, 0, eall), zf);
    const float64 wt0 = v_f32_shuffle_b(eall, (uchar256)(sh + 0x01010101u), 0, eall);
    const float64 wt1 = v_f32_shuffle_b(eall, (uchar256)(sh + 0x02020202u), 0, eall);
    const float64 wt2 = v_f32_shuffle_b(eall, (uchar256)(sh + 0x03030303u), 0, eall);
    const float64 wt3 = v_f32_shuffle_b(eall, (uchar256)(sh + 0x04040404u), 0, eall);
    l_st = v_f32_mac_b(l_st, ap, (wt0 + wt1) + (wt2 + wt3), 0);
    m_st = m_new;
    const float64 ap0 = SKV_BCAST_DG(ap, 0), ap1 = SKV_BCAST_DG(ap, 1), ap2 = SKV_BCAST_DG(ap, 2), ap3 = SKV_BCAST_DG(ap, 3);

    #pragma clang loop unroll(disable)
    for (int tl = 0; tl < 2; ++tl) {
      const int wb = tl << 4;
      const float64 x0 = wt0 * (g_t_s[(tl << 2) + 0] * 0.0625f), x1 = wt1 * (g_t_s[(tl << 2) + 1] * 0.0625f);
      const float64 x2 = wt2 * (g_t_s[(tl << 2) + 2] * 0.0625f), x3 = wt3 * (g_t_s[(tl << 2) + 3] * 0.0625f);
      g_t_w[wb + 0] = SKV_BCAST_DG(x0, 0); g_t_w[wb + 1] = SKV_BCAST_DG(x0, 1); g_t_w[wb + 2] = SKV_BCAST_DG(x0, 2); g_t_w[wb + 3] = SKV_BCAST_DG(x0, 3);
      g_t_w[wb + 4] = SKV_BCAST_DG(x1, 0); g_t_w[wb + 5] = SKV_BCAST_DG(x1, 1); g_t_w[wb + 6] = SKV_BCAST_DG(x1, 2); g_t_w[wb + 7] = SKV_BCAST_DG(x1, 3);
      g_t_w[wb + 8] = SKV_BCAST_DG(x2, 0); g_t_w[wb + 9] = SKV_BCAST_DG(x2, 1); g_t_w[wb + 10] = SKV_BCAST_DG(x2, 2); g_t_w[wb + 11] = SKV_BCAST_DG(x2, 3);
      g_t_w[wb + 12] = SKV_BCAST_DG(x3, 0); g_t_w[wb + 13] = SKV_BCAST_DG(x3, 1); g_t_w[wb + 14] = SKV_BCAST_DG(x3, 2); g_t_w[wb + 15] = SKV_BCAST_DG(x3, 3);
    }

    // Values: 8 independent sums per half tile, 4 tokens each.
    #pragma clang loop unroll(disable)
    for (int tl = 0; tl < 2; ++tl) {
     const int wb = tl << 4;
     #pragma clang loop unroll(full)
     for (int hi = 0; hi < 2; ++hi) {
      const int ob = (tl << 2) + (hi << 1);
      float64 o00 = g_o_acc[0 * SKV_MAX_F32 + ob] * ap0, o01 = g_o_acc[0 * SKV_MAX_F32 + ob + 1] * ap0;
      float64 o10 = g_o_acc[1 * SKV_MAX_F32 + ob] * ap1, o11 = g_o_acc[1 * SKV_MAX_F32 + ob + 1] * ap1;
      float64 o20 = g_o_acc[2 * SKV_MAX_F32 + ob] * ap2, o21 = g_o_acc[2 * SKV_MAX_F32 + ob + 1] * ap2;
      float64 o30 = g_o_acc[3 * SKV_MAX_F32 + ob] * ap3, o31 = g_o_acc[3 * SKV_MAX_F32 + ob + 1] * ap3;
      #pragma clang loop unroll(full)
      for (int tk = 0; tk < 4; ++tk) {
        const bfloat256 vb = v_convert_i8_to_bf16_all_b(g_t_i8[(tl << 2) + tk], 0);
        const float128 vf = v_convert_bf16_to_f32_all_b(hi == 0 ? vb.v1 : vb.v2);
        const float64 h0 = g_t_w[wb + (tk << 2) + 0], h1 = g_t_w[wb + (tk << 2) + 1];
        const float64 h2 = g_t_w[wb + (tk << 2) + 2], h3 = g_t_w[wb + (tk << 2) + 3];
        o00 = v_f32_mac_b(h0, vf.v1, o00, 0); o01 = v_f32_mac_b(h0, vf.v2, o01, 0);
        o10 = v_f32_mac_b(h1, vf.v1, o10, 0); o11 = v_f32_mac_b(h1, vf.v2, o11, 0);
        o20 = v_f32_mac_b(h2, vf.v1, o20, 0); o21 = v_f32_mac_b(h2, vf.v2, o21, 0);
        o30 = v_f32_mac_b(h3, vf.v1, o30, 0); o31 = v_f32_mac_b(h3, vf.v2, o31, 0);
      }
      g_o_acc[0 * SKV_MAX_F32 + ob] = o00; g_o_acc[0 * SKV_MAX_F32 + ob + 1] = o01;
      g_o_acc[1 * SKV_MAX_F32 + ob] = o10; g_o_acc[1 * SKV_MAX_F32 + ob + 1] = o11;
      g_o_acc[2 * SKV_MAX_F32 + ob] = o20; g_o_acc[2 * SKV_MAX_F32 + ob + 1] = o21;
      g_o_acc[3 * SKV_MAX_F32 + ob] = o30; g_o_acc[3 * SKV_MAX_F32 + ob + 1] = o31;
     }
    }
  }
  g_t_pos = pos;
  const float128 ml = {m_st, l_st};
  return ml;
}
#endif  // SKV_GLM_TURBO

// Four-token sparse absorbed-MLA path. The eight packed D=512 tiles and their
// scales stay in VRFs from QK through PV, so shared K==V is never staged in VLM.
static inline __attribute__((unused)) float128 skv_fast_m1_sparse_d512_4h_q4(tensor k_packed,
                                                       tensor k_scales,
                                                       int sl,
                                                       int kv_h,
                                                       int pb,
                                                       int scale_kind,
                                                       int use_l0,
                                                       float scale_f,
                                                       uint64 g8,
                                                       uint64 grp_bit,
                                                       uchar256 sc_idx_lo,
                                                       uchar256 sc_idx_hi,
                                                       uchar256 m4,
                                                       uchar256 m2,
                                                       uchar256 m1,
                                                       float64 m_st,
                                                       float64 l_st) {
  const char256 i00 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 0, sl + 0, kv_h, pb, use_l0));
  const char256 i01 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 128, sl + 0, kv_h, pb, use_l0));
  const char256 i10 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 0, sl + 1, kv_h, pb, use_l0));
  const char256 i11 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 128, sl + 1, kv_h, pb, use_l0));
  const char256 i20 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 0, sl + 2, kv_h, pb, use_l0));
  const char256 i21 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 128, sl + 2, kv_h, pb, use_l0));
  const char256 i30 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 0, sl + 3, kv_h, pb, use_l0));
  const char256 i31 = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, 128, sl + 3, kv_h, pb, use_l0));
  const float64 s00 = skv_load_scale_rep(k_scales, 0, sl + 0, kv_h, pb, scale_kind);
  const float64 s01 = skv_load_scale_rep(k_scales, 1, sl + 0, kv_h, pb, scale_kind);
  const float64 s10 = skv_load_scale_rep(k_scales, 0, sl + 1, kv_h, pb, scale_kind);
  const float64 s11 = skv_load_scale_rep(k_scales, 1, sl + 1, kv_h, pb, scale_kind);
  const float64 s20 = skv_load_scale_rep(k_scales, 0, sl + 2, kv_h, pb, scale_kind);
  const float64 s21 = skv_load_scale_rep(k_scales, 1, sl + 2, kv_h, pb, scale_kind);
  const float64 s30 = skv_load_scale_rep(k_scales, 0, sl + 3, kv_h, pb, scale_kind);
  const float64 s31 = skv_load_scale_rep(k_scales, 1, sl + 3, kv_h, pb, scale_kind);

  float64 d0 = (float64)0.0f, d1 = (float64)0.0f;
  float64 d2 = (float64)0.0f, d3 = (float64)0.0f;
  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const char256 ia = (tk == 0) ? i00 : ((tk == 1) ? i10 : ((tk == 2) ? i20 : i30));
    const char256 ib = (tk == 0) ? i01 : ((tk == 1) ? i11 : ((tk == 2) ? i21 : i31));
    const float64 sa = (tk == 0) ? s00 : ((tk == 1) ? s10 : ((tk == 2) ? s20 : s30));
    const float64 sb = (tk == 0) ? s01 : ((tk == 1) ? s11 : ((tk == 2) ? s21 : s31));
    float64 dt = (float64)0.0f;
    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < 2; ++tile) {
      const char256 si = (tile == 0) ? ia : ib;
      const float64 sr = (tile == 0) ? sa : sb;
      const bfloat256 kb = skv_i8_to_bf16_tile(si, 1);
      const float64 scl = v_f32_shuffle_b(sr, sc_idx_lo, 0, sr);
      const float64 sch = v_f32_shuffle_b(sr, sc_idx_hi, 0, sr);
      float64 h0 = (float64)0.0f, h1 = (float64)0.0f;
      float64 h2 = (float64)0.0f, h3 = (float64)0.0f;
      #pragma clang loop unroll(disable)
      for (int hh = 0; hh < 4; ++hh) {
        const float64 dh = skv_qk_head_tile(hh, tile, kb.v1, kb.v2, scl, sch);
        if (hh == 0) h0 = dh;
        else if (hh == 1) h1 = dh;
        else if (hh == 2) h2 = dh;
        else h3 = dh;
      }
      dt = dt + skv_reduce4_f32(h0, h1, h2, h3, m4, m2, m1);
    }
    dt = dt * scale_f;
    if (tk == 0) d0 = dt;
    else if (tk == 1) d1 = dt;
    else if (tk == 2) d2 = dt;
    else d3 = dt;
  }

  const float64 zf = (float64)0.0f;
  const float64 mb = v_f32_max_b(v_f32_max_b(d0, d1), v_f32_max_b(d2, d3));
  const float64 m_new = v_f32_sel_grt_f32_b(l_st, zf, v_f32_max_b(m_st, mb), mb);
  const float64 m_safe = v_f32_sel_grt_f32_b(l_st, zf, m_st, m_new);
  float64 earg = v_f32_sel_grt_f32_b(l_st, zf, m_safe - m_new, -100.0f);
  earg = v_f32_sel_eq_u32_b(g8, 1u, d0 - m_new, earg);
  earg = v_f32_sel_eq_u32_b(g8, 2u, d1 - m_new, earg);
  earg = v_f32_sel_eq_u32_b(g8, 3u, d2 - m_new, earg);
  earg = v_f32_sel_eq_u32_b(g8, 4u, d3 - m_new, earg);
  const float64 eall = skv_exp_nonpos_f32(earg);
  const uchar256 p0 = (uchar256)((0x80u | grp_bit) * 0x01010101u);
  const uchar256 p1 = (uchar256)((0x80u | grp_bit | 1u) * 0x01010101u);
  const uchar256 p2 = (uchar256)((0x80u | grp_bit | 2u) * 0x01010101u);
  const uchar256 p3 = (uchar256)((0x80u | grp_bit | 3u) * 0x01010101u);
  const uchar256 p4 = (uchar256)((0x80u | grp_bit | 4u) * 0x01010101u);
  const float64 ap = v_f32_sel_grt_f32_b(l_st, zf, v_f32_shuffle_b(eall, p0, 0, eall), zf);
  const float64 wt0 = v_f32_shuffle_b(eall, p1, 0, eall);
  const float64 wt1 = v_f32_shuffle_b(eall, p2, 0, eall);
  const float64 wt2 = v_f32_shuffle_b(eall, p3, 0, eall);
  const float64 wt3 = v_f32_shuffle_b(eall, p4, 0, eall);
  l_st = v_f32_mac_b(l_st, ap, (wt0 + wt1) + (wt2 + wt3), 0);
  m_st = m_new;

  float64 ar = ap;
  #pragma clang loop unroll(disable)
  for (int hh = 0; hh < 4; ++hh) {
    const float64 ah = SKV_BCAST_DG(ar, 0);
    const int ob = hh * SKV_MAX_F32;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < SKV_MAX_F32; ++c) {
      g_o_acc[ob + c] = g_o_acc[ob + c] * ah;
    }
    ar = SKV_ROT_DG(ar);
  }

  #pragma clang loop unroll(disable)
  for (int tk = 0; tk < 4; ++tk) {
    const char256 ia = (tk == 0) ? i00 : ((tk == 1) ? i10 : ((tk == 2) ? i20 : i30));
    const char256 ib = (tk == 0) ? i01 : ((tk == 1) ? i11 : ((tk == 2) ? i21 : i31));
    const float64 sa = (tk == 0) ? s00 : ((tk == 1) ? s10 : ((tk == 2) ? s20 : s30));
    const float64 sb = (tk == 0) ? s01 : ((tk == 1) ? s11 : ((tk == 2) ? s21 : s31));
    const float64 wt = (tk == 0) ? wt0 : ((tk == 1) ? wt1 : ((tk == 2) ? wt2 : wt3));
    #pragma clang loop unroll(disable)
    for (int tile = 0; tile < 2; ++tile) {
      const char256 si = (tile == 0) ? ia : ib;
      const float64 sr = (tile == 0) ? sa : sb;
      const bfloat256 vb = skv_i8_to_bf16_tile(si, 1);
      float128 vf0 = v_convert_bf16_to_f32_all_b(vb.v1);
      float128 vf1 = v_convert_bf16_to_f32_all_b(vb.v2);
      const float64 scl = v_f32_shuffle_b(sr, sc_idx_lo, 0, sr);
      const float64 sch = v_f32_shuffle_b(sr, sc_idx_hi, 0, sr);
      vf0.v1 = vf0.v1 * scl; vf0.v2 = vf0.v2 * scl;
      vf1.v1 = vf1.v1 * sch; vf1.v2 = vf1.v2 * sch;
      float64 wr = wt;
      #pragma clang loop unroll(disable)
      for (int hh = 0; hh < 4; ++hh) {
        const int ob = hh * SKV_MAX_F32 + (tile << 2);
        const float64 wh = SKV_BCAST_DG(wr, 0);
        g_o_acc[ob + 0] = v_f32_mac_b(wh, vf0.v1, g_o_acc[ob + 0], 0);
        g_o_acc[ob + 1] = v_f32_mac_b(wh, vf0.v2, g_o_acc[ob + 1], 0);
        g_o_acc[ob + 2] = v_f32_mac_b(wh, vf1.v1, g_o_acc[ob + 2], 0);
        g_o_acc[ob + 3] = v_f32_mac_b(wh, vf1.v2, g_o_acc[ob + 3], 0);
        wr = SKV_ROT_DG(wr);
      }
    }
  }
  const float128 ml = {m_st, l_st};
  return ml;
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
          int group_size,
          int win_lo) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  if (mode == 2) {
    if (!skv_run_finalize(out_bf16, out_part, m_part, l_part, num_splits, flags, begin, end)) {
      goto bad_cfg;
    }
    return;
  }

#if defined(SKV_GLM_TURBO)
  if (mode != 1 || (flags & SKV_FLAG_SWIZZLED) == 0 || SKV_DIM(q, 0) != 512 || (group_size != 256 && SKV_DIM(k_scales, 0) != 2)) {
    goto bad_cfg;
  }
#else
  if (mode != 0 && mode != 1) {
    goto bad_cfg;
  }
#endif

  const int d_head           = SKV_DIM(q, 0);
  const int h_q              = SKV_DIM(q, 1);
  const int num_b            = SKV_DIM(q, 2);
  const int block_tokens     = SKV_DIM(k_packed, 1);
  const int kp_d2            = SKV_DIM(k_packed, 2);
  const int num_cache_blocks = SKV_DIM(k_packed, 3);
  const int ks_d0            = SKV_DIM(k_scales, 0);
  const int h_kv             = (num_kv_heads > 0) ? num_kv_heads : kp_d2;
  const int max_blocks       = SKV_DIM(block_table, 0);

  if ((d_head != 256 && d_head != 512) || h_q <= 0 || num_b <= 0 || num_splits <= 0 ||
      block_tokens <= 0 || num_cache_blocks <= 0 || max_blocks <= 0 ||
      h_kv <= 0 || h_q < h_kv || (h_q % h_kv) != 0 ||
      ks_d0 <= 0 || SKV_DIM(block_table, 1) < num_b || SKV_DIM(seq_lens, 0) < num_b) {
    goto bad_cfg;
  }

  const int num_tiles = d_head >> 8;  // 1 (D=256) or 2 (D=512)
  int scale_kind = 0;
  if (group_size == 0) {
    if (ks_d0 < num_tiles || ks_d0 > (num_tiles << 3) || (ks_d0 & (ks_d0 - 1)) != 0) {
      goto bad_cfg;
    }
    scale_kind = (int)s_u32_find_first((unsigned int)ks_d0, SW_FIND_ONE | SW_LSB) - (num_tiles - 1);
  } else {
    if (group_size < 32 || group_size > 256 || (group_size & (group_size - 1)) != 0) {
      goto bad_cfg;
    }
    scale_kind = 8 - (int)s_u32_find_first((unsigned int)group_size, SW_FIND_ONE | SW_LSB);
  }

  // Gate sub-128 group sizes (g64=2, g32=3) behind explicit opt-in flag until live
  // silicon verifies v_bf16_mac_acc32_b lane pairing across sub-128 group boundaries.
  if (scale_kind >= 2 && (flags & SKV_FLAG_ALLOW_SUB128_G) == 0) {
    goto bad_cfg;
  }

  const int scales_per_head = num_tiles << scale_kind;
  if (!skv_check_kv_4d(k_packed, k_scales, d_head >> 1, scales_per_head,
                       block_tokens, h_kv, num_cache_blocks)) {
    goto bad_cfg;
  }
  if (mode == 0 &&
      !skv_check_kv_4d(v_packed, v_scales, d_head >> 1, scales_per_head,
                       block_tokens, h_kv, num_cache_blocks)) {
    goto bad_cfg;
  }

  int eff_k_sparse = 0;
  if (k_sparse > 0) {
    const int idx_d0 = SKV_DIM(idx_table, 0);
    if (idx_d0 <= 0 || SKV_DIM(idx_table, 1) < num_b) {
      goto bad_cfg;
    }
    eff_k_sparse = s_i32_min(k_sparse, idx_d0);
  }

  const int emit_partial = (num_splits > 1 || ((flags & SKV_FLAG_EMIT_PARTIAL) != 0)) ? 1 : 0;
  if (emit_partial != 0) {
    if (SKV_DIM(out_part, 0) < d_head || SKV_DIM(out_part, 1) < num_splits ||
        SKV_DIM(out_part, 2) < h_q || SKV_DIM(out_part, 3) < num_b ||
        !skv_check_ml_3d(m_part, l_part, num_splits, h_q, num_b)) {
      goto bad_cfg;
    }
  } else {
    if (SKV_DIM(out_bf16, 0) < d_head || SKV_DIM(out_bf16, 1) < h_q ||
        SKV_DIM(out_bf16, 2) < num_b) {
      goto bad_cfg;
    }
    if ((flags & SKV_FLAG_WRITE_ML_ON_DIRECT) != 0 &&
        !skv_check_ml_3d(m_part, l_part, 1, h_q, num_b)) {
      goto bad_cfg;
    }
  }

  // Park outer/config scalars in static SLM (156 B of 16 KiB SLM) for 0 SPU regalloc spills.
  const int is_pow2_blk = ((block_tokens & (block_tokens - 1)) == 0) ? 1 : 0;
  g_scale_s           = scale;
  g_cfg[CFG_BLK_TOKS] = block_tokens;
  g_cfg[CFG_NUM_BLKS] = num_cache_blocks;
  g_cfg[CFG_MAX_BLKS] = max_blocks;
  g_cfg[CFG_H_KV]     = h_kv;
  g_cfg[CFG_GQA_GRP]  = h_q / h_kv;
  g_cfg[CFG_POW2_BLK] = is_pow2_blk;
  g_cfg[CFG_BLK_SH] =
      is_pow2_blk ? (int)s_u32_find_first((unsigned int)block_tokens, SW_FIND_ONE | SW_LSB) : 0;
  g_cfg[CFG_EFF_KS]   = eff_k_sparse;
  g_cfg[CFG_H_BEGIN]  = begin[0];
  g_cfg[CFG_H_END]    = s_i32_min(end[0], h_q);
  g_cfg[CFG_S_BEGIN]  = begin[1];
  g_cfg[CFG_S_END]    = s_i32_min(end[1], num_splits);
  g_cfg[CFG_B_END]    = s_i32_min(end[2], num_b);
  g_cfg[CFG_MODE]     = mode;
  g_cfg[CFG_NSPLITS]  = num_splits;
  g_cfg[CFG_FLAGS]    = flags;
  g_cfg[CFG_NTILES]   = num_tiles;
  g_cfg[CFG_SC_KIND]  = scale_kind;
  g_cfg[CFG_EMIT_P]   = emit_partial;
  g_cfg[CFG_WIN_LO]   = (win_lo > 0) ? win_lo : 0;

  // Intra-group shuffle masks + dual-group scale broadcast masks (0 LUTs).
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4    = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);

  const uint64 dg = lid >> 4u;
  uint64 sel_lo = dg;
  uint64 sel_hi = dg + 4u;
  if (scale_kind == 0) {
    sel_lo = (uint64)0u;
    sel_hi = (uint64)0u;
  } else if (scale_kind == 1) {
    sel_lo = (uint64)0u;
    sel_hi = (uint64)1u;
  } else if (scale_kind == 2) {
    sel_lo = dg >> 1u;
    sel_hi = (dg >> 1u) + 2u;
  }
  const uchar256 sc_idx_lo = (uchar256)((0x80u | grp_bit | sel_lo) * 0x01010101u);
  const uchar256 sc_idx_hi = (uchar256)((0x80u | grp_bit | sel_hi) * 0x01010101u);

  const float64 neg_inf = skv_neg_inf_f32();
  const float64 zero_f  = (float64)0.0f;

  g_cfg[CFG_B_CUR] = begin[2];
  #pragma clang loop unroll(disable)
  while (g_cfg[CFG_B_CUR] < g_cfg[CFG_B_END]) {
    const int b_cur = g_cfg[CFG_B_CUR];
    const int seq_len = s_i32_max(s_i32_ld_g(gen_addr((int5){b_cur, 0, 0, 0, 0}, seq_lens)), 0);
    const int wlo = g_cfg[CFG_WIN_LO];
    const int dense_lo = (g_cfg[CFG_EFF_KS] == 0 && wlo > 0) ? s_i32_min(wlo, seq_len) : 0;
    const int tot_work =
        (seq_len <= 0) ? 0 : ((g_cfg[CFG_EFF_KS] > 0) ? g_cfg[CFG_EFF_KS] : (seq_len - dense_lo));
    int chunk = (tot_work > 0) ? (((tot_work - 1) / g_cfg[CFG_NSPLITS]) + 1) : 0;
    if (tot_work >= (g_cfg[CFG_NSPLITS] << 5)) {
      chunk = (chunk + 7) & ~7;
    }
    g_cfg[CFG_SEQ_LEN]  = seq_len;
    g_cfg[CFG_TOT_WORK] = tot_work;
    g_cfg[CFG_CHUNK]    = chunk;

    g_cfg[CFG_S_CUR] = g_cfg[CFG_S_BEGIN];
    #pragma clang loop unroll(disable)
    while (g_cfg[CFG_S_CUR] < g_cfg[CFG_S_END]) {
      const int s_cur = g_cfg[CFG_S_CUR];
      const int tw    = g_cfg[CFG_TOT_WORK];
      const int ch    = g_cfg[CFG_CHUNK];
      int w_st  = dense_lo + tw;
      int w_end = dense_lo + tw;
      if (ch > 0 && s_cur <= (tw - 1) / ch) {
        const int rel_st = s_cur * ch;
        w_st  = dense_lo + rel_st;
        w_end = w_st + s_i32_min(ch, tw - rel_st);
      }
      g_cfg[CFG_WORK_ST]  = w_st;
      g_cfg[CFG_WORK_END] = w_end;

      g_cfg[CFG_HEAD_CUR] = g_cfg[CFG_H_BEGIN];
      #pragma clang loop unroll(disable)
      while (g_cfg[CFG_HEAD_CUR] < g_cfg[CFG_H_END]) {
        {
          const int h_cur   = g_cfg[CFG_HEAD_CUR];
          const int loc_hkv = g_cfg[CFG_H_KV];
          const int ggrp    = g_cfg[CFG_GQA_GRP];
          const int h_lim   = g_cfg[CFG_H_END];
          const int kv_h0   = (loc_hkv == 1) ? 0 : (h_cur / ggrp);
          const int kv_end  = (loc_hkv == 1) ? h_lim : s_i32_min(h_lim, (kv_h0 + 1) * ggrp);
          const int n_grp   = s_i32_min(SKV_MAX_GRP_H, kv_end - h_cur);
          const int nt      = g_cfg[CFG_NTILES];
          const int n_bf128 = nt << 1;
          const int n_f32   = nt << 2;
          const int non_emp = (g_cfg[CFG_WORK_ST] < g_cfg[CFG_WORK_END]) ? 1 : 0;
          const int b_loc   = g_cfg[CFG_B_CUR];
          g_cfg[CFG_KV_H0]  = kv_h0;
          g_cfg[CFG_N_GRP]  = n_grp;

          #pragma clang loop unroll(disable)
          for (int hh = 0; hh < n_grp; ++hh) {
            if (non_emp != 0) {
              const int hi = h_cur + hh;
              #pragma clang loop unroll(disable)
              for (int c = 0; c < n_bf128; ++c) {
                g_q_bf[hh * SKV_MAX_BF128 + c] =
                    v_bf16_ld_tnsr_b((int5){c << 7, hi, b_loc, 0, 0}, q);
              }
            }
            #pragma clang loop unroll(disable)
            for (int c = 0; c < n_f32; ++c) {
              g_o_acc[hh * SKV_MAX_F32 + c] = zero_f;
            }
          }
        }

        float64 m_st = neg_inf;
        float64 l_st = zero_f;

        int cur_pos   = g_cfg[CFG_WORK_ST];
        int cached_lb = -1;
        int cached_pb = -1;
        int blk_rem   = 0;
        int blk_sl    = 0;

        #pragma clang loop unroll(disable)
        while (cur_pos < g_cfg[CFG_WORK_END]) {
#if defined(SKV_GLM_TURBO)
          if (blk_rem == 0 && g_cfg[CFG_POW2_BLK] != 0 && g_cfg[CFG_N_GRP] == 4) {
            g_t_pos = cur_pos;
            const float128 ml_run = skv_turbo_run(k_packed, k_scales, block_table, idx_table, g8, grp_bit, m4, m2, m1, m_st, l_st);
            m_st = ml_run.v1;
            l_st = ml_run.v2;
            cur_pos = g_t_pos;
            if (cur_pos >= g_cfg[CFG_WORK_END]) {
              continue;
            }
          }
          const int ran_sparse_q4 = 0;
#else
          int ran_sparse_q4 = 0;
          if (g_cfg[CFG_MODE] == 1 && g_cfg[CFG_NTILES] == 2 &&
              g_cfg[CFG_SC_KIND] <= 1 &&
              (g_cfg[CFG_FLAGS] & SKV_FLAG_SWIZZLED) != 0 &&
              g_cfg[CFG_N_GRP] == 4 && g_cfg[CFG_EFF_KS] > 0 &&
              cur_pos + 3 < g_cfg[CFG_WORK_END]) {
            const int b_loc = g_cfg[CFG_B_CUR];
            const int t0 = s_i32_ld_g(gen_addr((int5){cur_pos + 0, b_loc, 0, 0, 0}, idx_table));
            const int t1 = s_i32_ld_g(gen_addr((int5){cur_pos + 1, b_loc, 0, 0, 0}, idx_table));
            const int t2 = s_i32_ld_g(gen_addr((int5){cur_pos + 2, b_loc, 0, 0, 0}, idx_table));
            const int t3 = s_i32_ld_g(gen_addr((int5){cur_pos + 3, b_loc, 0, 0, 0}, idx_table));
            const int btoks = g_cfg[CFG_BLK_TOKS];
            const int bmask = btoks - 1;
            if (t0 >= 0 && t0 >= g_cfg[CFG_WIN_LO] && t0 + 3 < g_cfg[CFG_SEQ_LEN] &&
                t1 == t0 + 1 && t2 == t0 + 2 && t3 == t0 + 3 &&
                (t0 & bmask) + 3 < btoks) {
              const int pow2 = g_cfg[CFG_POW2_BLK];
              const int lb = pow2 ? (t0 >> g_cfg[CFG_BLK_SH]) : (t0 / btoks);
              const int q4_sl = pow2 ? (t0 & bmask) : (t0 - lb * btoks);
              if (q4_sl + 3 < btoks && lb >= 0 && lb < g_cfg[CFG_MAX_BLKS]) {
                const int pb = s_i32_ld_g(gen_addr((int5){lb, b_loc, 0, 0, 0}, block_table));
                cached_lb = lb;
                cached_pb = pb;
                cur_pos += 4;
                if (pb < 0 || pb >= g_cfg[CFG_NUM_BLKS]) {
                  continue;
                }
                const float128 ml_q4 = skv_fast_m1_sparse_d512_4h_q4(
                    k_packed, k_scales, q4_sl, g_cfg[CFG_KV_H0], pb,
                    g_cfg[CFG_SC_KIND], g_cfg[CFG_FLAGS] & SKV_FLAG_L0_CACHE,
                    g_scale_s, g8, grp_bit, sc_idx_lo, sc_idx_hi, m4, m2, m1,
                    m_st, l_st);
                m_st = ml_q4.v1;
                l_st = ml_q4.v2;
                ran_sparse_q4 = 1;
              }
            }
          }
#endif
          if (ran_sparse_q4 != 0) {
            continue;
          }

          int q_cnt = 0;
          {
            const int b_loc = g_cfg[CFG_B_CUR];
            const int we    = g_cfg[CFG_WORK_END];
            const int btoks = g_cfg[CFG_BLK_TOKS];
            const int nblks = g_cfg[CFG_NUM_BLKS];
            const int mblks = g_cfg[CFG_MAX_BLKS];
            const int pow2  = g_cfg[CFG_POW2_BLK];
            const int bsh   = g_cfg[CFG_BLK_SH];
            const int bmask = btoks - 1;

            if (g_cfg[CFG_EFF_KS] == 0) {
              {
                #pragma clang loop unroll(disable)
                while (q_cnt < 1 && cur_pos < we) {
                  if (blk_rem == 0) {
                    const int lb = pow2 ? (cur_pos >> bsh) : (cur_pos / btoks);
                    if (lb < 0 || lb >= mblks) {
                      cur_pos = we;
                      break;
                    }
                    const int sl = pow2 ? (cur_pos & bmask) : (cur_pos - lb * btoks);
                    const int take = s_i32_min(we - cur_pos, btoks - sl);
                    cached_lb = lb;
                    cached_pb = s_i32_ld_g(gen_addr((int5){lb, b_loc, 0, 0, 0}, block_table));
                    if (cached_pb < 0 || cached_pb >= nblks) {
                      cur_pos += take;
                      continue;
                    }
                    blk_sl  = sl;
                    blk_rem = take;
                  }
                  g_tok_pb[q_cnt] = cached_pb;
                  g_tok_sl[q_cnt] = blk_sl;
                  q_cnt   += 1;
                  blk_sl  += 1;
                  blk_rem -= 1;
                  cur_pos += 1;
                }
              }
            } else {
              const int slen = g_cfg[CFG_SEQ_LEN];
              #pragma clang loop unroll(disable)
              while (q_cnt < 1 && cur_pos < we) {
                const int step = cur_pos++;
                const int kv_pos = s_i32_ld_g(gen_addr((int5){step, b_loc, 0, 0, 0}, idx_table));
                if (kv_pos < g_cfg[CFG_WIN_LO] || kv_pos >= slen) {
                  continue;
                }
                const int lb = pow2 ? (kv_pos >> bsh) : (kv_pos / btoks);
                if (lb < 0 || lb >= mblks) {
                  continue;
                }
                if (lb != cached_lb) {
                  cached_lb = lb;
                  cached_pb = s_i32_ld_g(gen_addr((int5){lb, b_loc, 0, 0, 0}, block_table));
                }
                if (cached_pb < 0 || cached_pb >= nblks) {
                  continue;
                }
                g_tok_pb[q_cnt] = cached_pb;
                g_tok_sl[q_cnt] = pow2 ? (kv_pos & bmask) : (kv_pos - lb * btoks);
                q_cnt += 1;
              }
            }
          }

          if (q_cnt == 0) {
            break;
          }
          g_cfg[CFG_Q_CNT] = q_cnt;

          // General fallback path (Mode 1, sparse, LIN, g128/g64/g32, n_grp<4, or <8 tail tokens).
          // Compact 1-token path with single-call packed softmax keeps .text strictly < 60,000 B.
          float64 dt0 = zero_f;
          {
            const int nt     = g_cfg[CFG_NTILES];
            const int sk     = SKV_CFG_SC_KIND;
            const int swz    = SKV_CFG_SWZ;
            const int use_l0 = g_cfg[CFG_FLAGS] & SKV_FLAG_L0_CACHE;
            const int is_mla = SKV_CFG_MODE;
            const int kv_h0  = g_cfg[CFG_KV_H0];
            const int n_grp  = g_cfg[CFG_N_GRP];
            const int t_sl   = g_tok_sl[0];
            const int t_pb   = g_tok_pb[0];

            #pragma clang loop unroll(disable)
            for (int tile = 0; tile < nt; ++tile) {
              const char256 si = skv_sign_extend_i4(skv_ld_kv_u8(k_packed, tile << 7, t_sl, kv_h0, t_pb, use_l0));
              const float64 sc_rep = skv_load_scale_rep(k_scales, tile, t_sl, kv_h0, t_pb, sk);
              if (is_mla == 1) {
                g_kv_i8[tile] = si;
                g_kv_sc[tile] = sc_rep;
              }
              const bfloat256 k_bf = skv_i8_to_bf16_tile(si, swz);
              const float64 sc_lo = v_f32_shuffle_b(sc_rep, sc_idx_lo, 0, sc_rep);
              const float64 sc_hi = v_f32_shuffle_b(sc_rep, sc_idx_hi, 0, sc_rep);
              float64 d0 = zero_f, d1 = zero_f, d2 = zero_f, d3 = zero_f;
              #pragma clang loop unroll(disable)
              for (int hh = 0; hh < n_grp; ++hh) {
                const float64 dh = skv_qk_head_tile(hh, tile, k_bf.v1, k_bf.v2, sc_lo, sc_hi);
                if (hh == 0) d0 = dh;
                else if (hh == 1) d1 = dh;
                else if (hh == 2) d2 = dh;
                else d3 = dh;
              }
              const float64 part_s = skv_reduce4_f32(d0, d1, d2, d3, m4, m2, m1);
              dt0 = (tile == 0) ? part_s : (dt0 + part_s);
            }
          }

          dt0 = dt0 * g_scale_s;
          const float64 m_new     = v_f32_sel_grt_f32_b(l_st, zero_f, v_f32_max_b(m_st, dt0), dt0);
          const float64 m_st_safe = v_f32_sel_grt_f32_b(l_st, zero_f, m_st, m_new);
          const float64 m_diff    = v_f32_sel_grt_f32_b(l_st, zero_f, m_st_safe - m_new, -100.0f);
          const float64 earg      = v_f32_sel_eq_u32_b(g8, 1u, dt0 - m_new, m_diff);
          const float64 eall      = skv_exp_nonpos_f32(earg);
          const float64 ap        = v_f32_sel_grt_f32_b(
              l_st, zero_f, v_f32_shuffle_b(eall, (uchar256)((0x80u | grp_bit) * 0x01010101u), 0, eall), zero_f);
          const float64 wt0       = v_f32_shuffle_b(eall, (uchar256)((0x80u | grp_bit | 1u) * 0x01010101u), 0, eall);
          l_st = v_f32_mac_b(l_st, ap, wt0, 0);
          m_st = m_new;

          {
            const int nt     = g_cfg[CFG_NTILES];
            const int sk     = SKV_CFG_SC_KIND;
            const int swz    = SKV_CFG_SWZ;
            const int use_l0 = g_cfg[CFG_FLAGS] & SKV_FLAG_L0_CACHE;
            const int is_mla = SKV_CFG_MODE;
            const int kv_h0  = g_cfg[CFG_KV_H0];
            const int n_grp  = g_cfg[CFG_N_GRP];
            const int t_sl   = g_tok_sl[0];
            const int t_pb   = g_tok_pb[0];

            #pragma clang loop unroll(disable)
            for (int tile = 0; tile < nt; ++tile) {
              const char256 si = (is_mla == 1)
                  ? g_kv_i8[tile]
                  : skv_sign_extend_i4(skv_ld_kv_u8(v_packed, tile << 7, t_sl, kv_h0, t_pb, use_l0));
              const float64 sc_rep = (is_mla == 1)
                  ? g_kv_sc[tile]
                  : skv_load_scale_rep(v_scales, tile, t_sl, kv_h0, t_pb, sk);
              const bfloat256 v_bf = skv_i8_to_bf16_tile(si, swz);
              float128 vf0 = v_convert_bf16_to_f32_all_b(v_bf.v1);
              float128 vf1 = v_convert_bf16_to_f32_all_b(v_bf.v2);
              float64 wr = wt0;
              const float64 sc_lo = v_f32_shuffle_b(sc_rep, sc_idx_lo, 0, sc_rep);
              const float64 sc_hi = v_f32_shuffle_b(sc_rep, sc_idx_hi, 0, sc_rep);
              vf0.v1 = vf0.v1 * sc_lo; vf0.v2 = vf0.v2 * sc_lo;
              vf1.v1 = vf1.v1 * sc_hi; vf1.v2 = vf1.v2 * sc_hi;
              const int toff = tile << 2;
              float64 ar = ap;
              #pragma clang loop unroll(disable)
              for (int hh = 0; hh < n_grp; ++hh) {
                const int ob = hh * SKV_MAX_F32 + toff;
                const float64 ah = SKV_BCAST_DG(ar, 0);
                const float64 wh = SKV_BCAST_DG(wr, 0);
                g_o_acc[ob + 0] = v_f32_mac_b(wh, vf0.v1, g_o_acc[ob + 0] * ah, 0);
                g_o_acc[ob + 1] = v_f32_mac_b(wh, vf0.v2, g_o_acc[ob + 1] * ah, 0);
                g_o_acc[ob + 2] = v_f32_mac_b(wh, vf1.v1, g_o_acc[ob + 2] * ah, 0);
                g_o_acc[ob + 3] = v_f32_mac_b(wh, vf1.v2, g_o_acc[ob + 3] * ah, 0);
                ar = SKV_ROT_DG(ar);
                wr = SKV_ROT_DG(wr);
              }
            }
          }
        }

        // Epilogue: linear FP32 partials (m=-inf, l=0, out=0 on empty split / all -1 sparse)
        // OR direct normalized BF16 (0.0 if empty). ZERO SW_L0CS on any store!
        {
          const int h_cur   = g_cfg[CFG_HEAD_CUR];
          const int n_grp   = g_cfg[CFG_N_GRP];
          const int n_bf128 = g_cfg[CFG_NTILES] << 1;
          const int emit_p  = g_cfg[CFG_EMIT_P];
          const int wr_ml   = g_cfg[CFG_FLAGS] & SKV_FLAG_WRITE_ML_ON_DIRECT;
          const int s_loc   = g_cfg[CFG_S_CUR];
          const int b_loc   = g_cfg[CFG_B_CUR];

          float64 mr = m_st;
          float64 lr = l_st;
          #pragma clang loop unroll(disable)
          for (int hh = 0; hh < n_grp; ++hh) {
            const int hi = h_cur + hh;
            const float64 mv = SKV_BCAST_DG(mr, 0);
            const float64 lv = SKV_BCAST_DG(lr, 0);
            if (emit_p != 0) {
              #pragma clang loop unroll(disable)
              for (int c = 0; c < n_bf128; ++c) {
                const int col = c << 7;
                const int ob  = hh * SKV_MAX_F32 + (c << 1);
                const float128 lin = skv_zip_even_odd_f32(g_o_acc[ob + 0], g_o_acc[ob + 1], lid);
                v_f32_st_tnsr((int5){col,      s_loc, hi, b_loc, 0}, out_part, lin.v1);
                v_f32_st_tnsr((int5){col + 64, s_loc, hi, b_loc, 0}, out_part, lin.v2);
              }
              v_f32_st_tnsr_partial((int5){s_loc, hi, b_loc, 0, 0}, m_part, mv, 0, 0);
              v_f32_st_tnsr_partial((int5){s_loc, hi, b_loc, 0, 0}, l_part, lv, 0, 0);
            } else {
              const float64 inv_l = tpc_rcp_nonneg_f32(lv);
              #pragma clang loop unroll(disable)
              for (int c = 0; c < n_bf128; ++c) {
                const int ob = hh * SKV_MAX_F32 + (c << 1);
                const float128 pair = {
                    g_o_acc[ob + 0] * inv_l,
                    g_o_acc[ob + 1] * inv_l,
                };
                v_bf16_st_tnsr((int5){c << 7, hi, b_loc, 0, 0}, out_bf16,
                               convert_float128_to_bfloat128(pair, SW_RHNE));
              }
              if (wr_ml != 0) {
                v_f32_st_tnsr_partial((int5){0, hi, b_loc, 0, 0}, m_part, mv, 0, 0);
                v_f32_st_tnsr_partial((int5){0, hi, b_loc, 0, 0}, l_part, lv, 0, 0);
              }
            }
            mr = SKV_ROT_DG(mr);
            lr = SKV_ROT_DG(lr);
          }

          g_cfg[CFG_HEAD_CUR] = h_cur + n_grp;
        }
      }
      g_cfg[CFG_S_CUR] = s_cur + 1;
    }
    g_cfg[CFG_B_CUR] = b_cur + 1;
  }
  return;

bad_cfg:
  if (begin[0] == 0 && begin[1] == 0 && begin[2] == 0 &&
      SKV_DIM(m_part, 0) > 0 && SKV_DIM(m_part, 1) > 0 && SKV_DIM(m_part, 2) > 0) {
    const float64 qnan = (float64)(uint64)0x7FC00000u;
    v_f32_st_tnsr_partial((int5){0, 0, 0, 0, 0}, m_part, qnan, 0, 0);
  }
}
