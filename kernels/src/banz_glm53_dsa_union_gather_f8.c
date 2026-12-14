// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23 Round 2): GLM-5.3 Sparse DSA `O(L * 4096)` On-Device
// Union-Gather + INT4->FP8_143/BF16 Pack + Local Bitmask Remap Kernel
// (`banz_glm53_dsa_union_gather_f8.c`).
//
// Solves Audit B Section 4 (D2/D3): eliminates quadratic `O(L^2)` dense-masked MME prefill
// (`13.31 s` @ 23K, `~100 s` @ 64K) AND `16x` wasted full-KV dequant on 23K-64K decode!
// Given per-query top-K pool indices across a Q-block of `bq` queries (`bq = 1..256`),
// computes the compact sorted deduplicated union `U_kv` (`|U_kv| <= 4096` tokens even at
// `64K..256K` context!), gathers + dequantizes ONLY those active INT4 KV tokens into
// contiguous FP8_143 (or BF16) SRAM `K_union` / `V_union` tiles across ALL 24/24 TPCs, and
// emits the exact remapped `local_mask_u32` directly consumable by `banz_mme_dsa_softmax_bf16.o`!
//
// Modes (SRF 0 = mode):
//   - Mode 0 (`UG_BUILD_UNION`, 1-TPC SLM Bitset Deduplication up to 256K Context = 65,536 pools):
//       1. Scans `q_topk_pools [k_pools, q_total]` across `r in [q_start .. q_start + bq)` using
//          an 8 KiB SLM bitset (`g_ug_bits[2048]` = 65,536 pools = 262,144 tokens @ kpool=4!).
//       2. Enforces exact causality (`sl = causal ? min(t_kv, q_offset + q_start + r + 1) : t_kv`),
//          `always_select_tail` (trailing partial pool), and dense short-context (`n_full <= k_pools`).
//       3. Compacts active pools via `s_u32_find_first` into strictly ascending `union_pools [max_u_pools]`
//          and expands into `union_tok_ids [max_union_toks]` (`-1`-padded to `u_toks_padded = align_up(u_toks, tile_align)`).
//       4. Writes `union_meta [4] = {u_toks, u_toks_padded, u_pools, overflow}`.
//       Grid: `dim0 = 1, dim1 = 1, dim2 = 1`.
//
//   - Mode 1 (`UG_GATHER_DEQ_PACK_24TPC`, ALL 24/24 TPCs!):
//       Reads `union_tok_ids [max_union_toks]` and `union_meta [4]`, early-exits `j >= u_toks_padded`,
//       gathers INT4 g256 KV (`D = 512` GLM-5.3 absorbed shared latent OR `D = 256` unabsorbed K/V;
//       paged via `block_table` OR linear slab; `SWZ` OR `LIN` nibble layout), and writes contiguous:
//         * `UG_FLAG_OUT_FP8`: compact FP8_143 `k_union_out [D, max_union_toks]` + `k_sc_out [max_union_toks]`
//           (0-ULP bit-exact `v_u8_shuffle_b` LUT for `D=256`; exact unified scale
//           `max(|s0|,|s1|)*(8/239)` matching `banz_mme_prefill_flash_bf16.c:491` for `D=512`!).
//         * `!UG_FLAG_OUT_FP8`: exact linear BF16 `k_union_out [D, max_union_toks]`.
//         * `UG_FLAG_DUAL_KV`: also gathers + packs `v_packed, v_scales -> v_union_out, v_sc_out`.
//       Grid: `dim0 = max_union_toks`, `dim1 = 1, dim2 = 1`, `box = {ceil(max_union_toks/24), 1, 1}`.
//
//   - Mode 2 (`UG_REMAP_LOCAL_MASK_24TPC`, ALL 24/24 TPCs — runs in parallel with Mode 1!):
//       Loads `union_pools [0..u_pools-1]` once into 4 KiB SLM, precomputes each pool's exact
//       starting compact token index, and for each query `r in [0 .. bq)` maps its selected global
//       pools (+ causal tail / dense short-ctx) via `O(log u_pools)` binary search into exact
//       remapped bits in `local_mask_u32 [local_mask_stride, bq]` (using a local SLM mask row
//       for zero global read-modify-write traffic!).
//       Output `local_mask_u32` feeds directly into `banz_mme_dsa_softmax_bf16.o` with
//       `k_start = 0, t_kv = u_toks_padded, flags = 0` (causality already baked bit-exact!).
//       Grid: `dim0 = bq`, `dim1 = 1, dim2 = 1`, `box = {ceil(bq/24), 1, 1}`.
//
//   - Mode 4 (`UG_BUILD_UNION_SHARD_24TPC`, Phase A):
//       TPC `c` scans only pool shard `c`, compacts sorted pool IDs to
//       `block_table [UG_SHARD_POOL_CAP, 24]`, and writes its count to
//       `v_sc_or_mask [24]` using INT32 accesses. Grid: `dim0 = 24`, box0 = 1.
//
//   - Mode 5 (`UG_MERGE_UNION_SHARDS_24TPC`, Phase B):
//       TPC `c` computes the deterministic exclusive prefix of the 24 counts,
//       copies its shard from `block_table` to `union_pools`, and expands token IDs.
//       TPC 0 writes `union_meta`. Grid: `dim0 = 24`, box0 = 1.
//
// Tensor ABI (13 tensors, t0..t12):
//   t0   q_topk_pools    INT32  [k_pools, q_total]              Mode 0 & Mode 2 input
//   t1   block_table     INT32  [max_blocks]                    Mode 1 input (when PAGED) OR
//                        INT32  [UG_SHARD_POOL_CAP, 24]          Mode 4/5 local pool scratch
//   t2   k_packed        U8     [D/2, btoks, H_kv, nblks] (paged) OR [D/2, H_kv, t_kv] (linear)
//   t3   k_scales        FP32   [D/256, btoks, H_kv, nblks] (paged) OR [D/256, H_kv, t_kv] (linear)
//   t4   v_packed        U8     (same layout as k_packed; Mode 1 when DUAL_KV, else dummy)
//   t5   v_scales        FP32   (same layout as k_scales; Mode 1 when DUAL_KV, else dummy)
//   t6   union_pools     INT32  [max_u_pools]                   Mode 0 output / Mode 2 input
//   t7   union_tok_ids   INT32  [max_union_toks]                Mode 0 output / Mode 1 input
//   t8   union_meta      INT32  [4]                             `{u_toks, u_toks_padded, u_pools, overflow}`
//   t9   k_union_out     U8/BF16 [D, max_union_toks]            Mode 1 output (FP8_143 or BF16)
//   t10  k_sc_out        FP32   [max_union_toks]                Mode 1 output (when OUT_FP8)
//   t11  v_union_out     U8/BF16 [D, max_union_toks]            Mode 1 output (when DUAL_KV)
//   t12  v_sc_or_mask    FP32   [max_union_toks] (Mode 1 DUAL_KV+OUT_FP8) OR
//                        U32    [local_mask_stride, bq] (Mode 2 `local_mask_u32` output) OR
//                        INT32  [24] (Mode 4 output / Mode 5 input shard counts)
//
// SRF ABI (11 scalars):
//   SRF 0  mode              int  0=build_union, 1=gather_deq_pack, 2=remap_local_mask,
//                                 4=sharded_union_phase_a, 5=sharded_union_phase_b
//   SRF 1  q_start           int  starting query row in `q_topk_pools` (>= 0)
//   SRF 2  bq                int  number of queries in Q-block (1..2048)
//   SRF 3  t_kv              int  total valid KV length (> 0, <= 262144 for kpool=4)
//   SRF 4  q_offset          int  global sequence offset of query row 0 (>= 0)
//   SRF 5  k_pools           int  top-K pools per query (e.g. 512 for 2048 tokens @ kpool=4)
//   SRF 6  kpool_size        int  pool compression ratio (1, 2, 4, or 8; 4 for GLM-5.3 DSA)
//   SRF 7  max_union_toks    int  compact union token capacity (e.g. 4096; <= 4096, %128==0)
//   SRF 8  dim_d             int  head/latent dimension (256 or 512)
//   SRF 9  kv_head           int  KV head index (0 for GLM-5.3 absorbed MLA)
//   SRF 10 flags             int  bit0(1)=OUT_FP8, bit1(2)=INT4_SWZ, bit2(4)=PAGED,
//                                 bit3(8)=CAUSAL, bit4(16)=ALWAYS_TAIL, bit5(32)=DUAL_KV,
//                                 bit6(64)=KEEP_SWZ_ORDER (D=256 FP8 direct swz),
//                                 bit7(128)=FLAT_SCALES (paged scales [btoks*(D/256), H_kv, nblks]),
//                                 bit8(256)=ALIGN_256 (pad u_toks to 256 instead of 128)
//
// Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB`, 0 ELF relocations
//   - Static SLM = 12.0 KiB (< 16 KiB limit), 0 B static VLM (`small_vlm = 0`), 0 VRF spills
//   - 0 `SW_L0CS` on stores; 0 hardware integer divisions; explicit 0 offset on `*_partial`
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -c kernels/src/banz_glm53_dsa_union_gather_f8.c

#define UG_FLAG_OUT_FP8        (1 << 0)
#define UG_FLAG_INT4_SWZ       (1 << 1)
#define UG_FLAG_PAGED          (1 << 2)
#define UG_FLAG_CAUSAL         (1 << 3)
#define UG_FLAG_ALWAYS_TAIL    (1 << 4)
#define UG_FLAG_DUAL_KV        (1 << 5)
#define UG_FLAG_KEEP_SWZ_ORDER (1 << 6)
#define UG_FLAG_FLAT_SCALES    (1 << 7)
#define UG_FLAG_ALIGN_256      (1 << 8)
#define UG_FLAGS_MASK          0x1FF

#define UG_MAX_BIT_WORDS  2048  // 65,536 pools (262,144 tokens @ kpool=4)
#define UG_MAX_U_POOLS    1024  // 4,096 tokens @ kpool=4 (or 1,024 @ kpool=1)
#define UG_MAX_U_TOKS     4096
#define UG_MAX_MASK_WORDS 128   // 4,096 / 32 = 128 uint32 words
#define UG_NUM_SHARDS      24
#define UG_SHARD_POOL_CAP  2731 // ceil(65,536 / 24)
#define UG_LD_I4_SW       (SW_UNPACK | SW_UNPCK_4_TO_8)

// 12.0 KiB static SLM (< 16 KiB Gaudi 2 SLM cap), 0 B static VLM (`small_vlm = 0`).
//   Mode 0: g_ug_bits[0..2047] = pool bitset; g_ug_pools[0..1023] = sorted union pools.
//   Mode 2: g_ug_pools[0..1023] = sorted union pools;
//           g_ug_bits[0..1023]  = loc_tok_start[i];
//           g_ug_bits[1024..1151] = row_mask[0..127] (4096 bits = 512 B).
static __local__ unsigned int g_ug_bits[UG_MAX_BIT_WORDS];
static __local__ int          g_ug_pools[UG_MAX_U_POOLS];

static inline int ug_kpool_shift(int kp) {
  if (kp == 1) return 0;
  if (kp == 2) return 1;
  if (kp == 4) return 2;
  if (kp == 8) return 3;
  return -1;
}

static inline unsigned int ug_low_mask(int n) {
  const int sc = s_i32_min(s_i32_max(n, 0), 31);
  const unsigned int m = (1u << (unsigned int)sc) - 1u;
  return (n >= 32) ? 0xFFFFFFFFu : m;
}

static inline void ug_set_bit_slm(int bit_idx, int max_bits) {
  if (bit_idx < 0 || bit_idx >= max_bits) return;
  const int w = bit_idx >> 5;
  g_ug_bits[w] |= (1u << (unsigned int)(bit_idx & 31));
}

static inline void ug_set_range_slm(int lo, int hi, int max_bits) {
  if (lo < 0) lo = 0;
  if (hi > max_bits) hi = max_bits;
  if (lo >= hi) return;
  const int w0 = lo >> 5;
  const int w1 = (hi - 1) >> 5;
  const int b0 = lo & 31;
  const int b1 = hi - (w1 << 5); // 1..32
  if (w0 == w1) {
    g_ug_bits[w0] |= (ug_low_mask(hi - lo) << (unsigned int)b0);
    return;
  }
  g_ug_bits[w0] |= (0xFFFFFFFFu << (unsigned int)b0);
  #pragma clang loop unroll(disable)
  for (int w = w0 + 1; w < w1; ++w) {
    g_ug_bits[w] = 0xFFFFFFFFu;
  }
  g_ug_bits[w1] |= ug_low_mask(b1);
}

static inline void ug_set_row_mask_range(int lo, int hi, int max_bits) {
  if (lo < 0) lo = 0;
  if (hi > max_bits) hi = max_bits;
  if (lo >= hi) return;
  const int w0 = lo >> 5;
  const int w1 = (hi - 1) >> 5;
  const int b0 = lo & 31;
  const int b1 = hi - (w1 << 5);
  if (w0 == w1) {
    g_ug_bits[1024 + w0] |= (ug_low_mask(hi - lo) << (unsigned int)b0);
    return;
  }
  g_ug_bits[1024 + w0] |= (0xFFFFFFFFu << (unsigned int)b0);
  #pragma clang loop unroll(disable)
  for (int w = w0 + 1; w < w1; ++w) {
    g_ug_bits[1024 + w] = 0xFFFFFFFFu;
  }
  g_ug_bits[1024 + w1] |= ug_low_mask(b1);
}

// Binary search for `target` in sorted `g_ug_pools[0..n-1]`; returns index or -1.
static inline int ug_bsearch_pool(int target, int n) {
  int lo = 0;
  int hi = n - 1;
  #pragma clang loop unroll(disable)
  while (lo <= hi) {
    const int mid = (lo + hi) >> 1;
    const int v   = g_ug_pools[mid];
    if (v == target) return mid;
    if (v < target) lo = mid + 1;
    else hi = mid - 1;
  }
  return -1;
}

static inline float ug_srcp_pos(float x) {
  if (!(x > 0.0f)) return 0.0f;
  union {
    float f;
    int i;
    unsigned int u;
  } u;
  u.f = x;
  if (u.u >= 0x7F800000u) return 0.0f;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int k = 0; k < 3; ++k) {
    y = y + y * (1.0f - x * y);
  }
  return y;
}

// Exact 0-ULP INT4 two's-complement -> IEEE FP8_143 (bias=7) shuffle LUT (matches prefill flash!).
static inline uchar256 ug_i4_fp8_lut(uchar256 lid8) {
  const uchar256 g   = lid8 & (unsigned char)15u;
  const uchar256 neg = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 mag = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)16u - g, g);
  uchar256 c = (unsigned char)0x40u + (mag << (unsigned char)1u);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x44u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x40u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x38u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, c);
  return neg | c;
}

static inline int ug_div_nonneg(int x, int d, int is_pow2, int sh) {
  if (is_pow2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) {
    x -= d;
    q += 1;
  }
  return q;
}

static inline float ug_read_i4_scale(tensor sc_t, int si, int n_tiles, int sl, int kh,
                                     int pb, int is_paged, int is_flat) {
  if (is_paged != 0) {
    const int5 cs = (is_flat != 0) ? (int5){sl * n_tiles + si, kh, pb, 0, 0}
                                   : (int5){si, sl, kh, pb, 0};
    return s_f32_ld_g(gen_addr(cs, sc_t));
  }
  return s_f32_ld_g(gen_addr((int5){si, kh, sl, 0, 0}, sc_t));
}

static inline void ug_gather_one_kv(tensor kv_packed,
                                    tensor kv_scales,
                                    tensor kv_out,
                                    tensor sc_out,
                                    int j,
                                    int sl,
                                    int kh,
                                    int pb,
                                    int is_d512,
                                    int out_fp8,
                                    int is_swz,
                                    int keep_swz,
                                    int is_paged,
                                    int is_flat,
                                    uchar256 i4_lut,
                                    uchar256 hi_bit) {
  const int n_tiles = (is_d512 != 0) ? 2 : 1;
  const int5 base_c = (is_paged != 0) ? (int5){0, sl, kh, pb, 0} : (int5){0, kh, sl, 0, 0};
  const float s0 = ug_read_i4_scale(kv_scales, 0, n_tiles, sl, kh, pb, is_paged, is_flat);
  const float s1 = (is_d512 != 0)
                       ? ug_read_i4_scale(kv_scales, 1, n_tiles, sl, kh, pb, is_paged, is_flat)
                       : s0;

  if (out_fp8 != 0 && is_d512 == 0) {
    // D=256 direct 0-ULP INT4 -> FP8_143!
    const uchar256 u = v_u8_ld_tnsr_b(base_c, kv_packed, UG_LD_I4_SW);
    if (is_swz == 0 || keep_swz != 0) {
      v_f8_st_tnsr((int5){0, j, 0, 0, 0}, kv_out,
                   (minifloat256)v_u8_shuffle_b(i4_lut, u | hi_bit, 0, i4_lut));
    } else {
      // Unswizzle split-halves INT4 -> exact 0-ULP linear FP8_143 (integers [-8..+7] exact in BF16 & FP8!).
      const char256 si   = ((char256)(u << (unsigned char)4u)) >> (char)4;
      const bfloat256 bf = v_convert_i8_to_bf16_all_b(si, 0);
      v_f8_st_tnsr((int5){0, j, 0, 0, 0}, kv_out,
                   convert_bfloat256_to_minifloat256(bf, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    }
    v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, sc_out, (float64)s0, 0, 0, 0);
    return;
  }

  float inv_ss = 1.0f;
  if (out_fp8 != 0) {
    // D=512 unified row scale matching `banz_mme_prefill_flash_bf16.c:491` bit-for-bit!
    const float ss = s_f32_max(s_f32_abs(s0), s_f32_abs(s1)) * (8.0f / 239.0f);
    inv_ss = ug_srcp_pos(ss);
    v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, sc_out, (float64)ss, 0, 0, 0);
  }

  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    int5 c = base_c;
    c[0] = ti << 7;
    const uchar256 u   = v_u8_ld_tnsr_b(c, kv_packed, UG_LD_I4_SW);
    const char256 si   = ((char256)(u << (unsigned char)4u)) >> (char)4;
    const bfloat256 bf = (is_swz != 0) ? v_convert_i8_to_bf16_all_b(si, 0)
                                       : convert_char256_to_bfloat256(si, SW_LINEAR);
    const bf16 fs = s_convert_f32_to_bf16(((ti == 0) ? s0 : s1) * inv_ss, SW_RHNE);
    const bfloat128 b0 = v_bf16_mul_b(bf.v1, fs);
    const bfloat128 b1 = v_bf16_mul_b(bf.v2, fs);
    if (out_fp8 != 0) {
      v_f8_st_tnsr((int5){ti << 8, j, 0, 0, 0}, kv_out,
                   convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                     SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    } else {
      v_bf16_st_tnsr((int5){ti << 8,         j, 0, 0, 0}, kv_out, b0);
      v_bf16_st_tnsr((int5){(ti << 8) + 128, j, 0, 0, 0}, kv_out, b1);
    }
  }
}

void main(tensor q_topk_pools,
          tensor block_table,
          tensor k_packed,
          tensor k_scales,
          tensor v_packed,
          tensor v_scales,
          tensor union_pools,
          tensor union_tok_ids,
          tensor union_meta,
          tensor k_union_out,
          tensor k_sc_out,
          tensor v_union_out,
          tensor v_sc_or_mask,
          int mode,
          int q_start,
          int bq,
          int t_kv,
          int q_offset,
          int k_pools,
          int kpool_size,
          int max_union_toks,
          int dim_d,
          int kv_head,
          int flags) {
  const int kp_sh = ug_kpool_shift(kpool_size);
  const int d_bad = (int)(dim_d != 256) * (int)(dim_d != 512);
  const int mode_bad = ((unsigned int)mode > 2u && mode != 4 && mode != 5) ? 1 : 0;
  if (mode_bad != 0 || (flags & ~UG_FLAGS_MASK) != 0 || kp_sh < 0 || d_bad != 0 ||
      q_start < 0 || bq <= 0 || t_kv <= 0 || q_offset < 0 || k_pools <= 0 || kv_head < 0 ||
      max_union_toks <= 0 || max_union_toks > UG_MAX_U_TOKS || (max_union_toks & 127) != 0) {
    return;
  }

  const int max_u_pools = s_i32_min(max_union_toks >> kp_sh, UG_MAX_U_POOLS);
  const int n_tot_pools = (t_kv + kpool_size - 1) >> kp_sh;
  if (n_tot_pools <= 0 || n_tot_pools > (UG_MAX_BIT_WORDS << 5)) return;

  const int out_fp8     = ((flags & UG_FLAG_OUT_FP8) != 0) ? 1 : 0;
  const int is_swz      = ((flags & UG_FLAG_INT4_SWZ) != 0) ? 1 : 0;
  const int is_paged    = ((flags & UG_FLAG_PAGED) != 0) ? 1 : 0;
  const int is_causal   = ((flags & UG_FLAG_CAUSAL) != 0) ? 1 : 0;
  const int always_tail = ((flags & UG_FLAG_ALWAYS_TAIL) != 0) ? 1 : 0;
  const int dual_kv     = ((flags & UG_FLAG_DUAL_KV) != 0) ? 1 : 0;
  const int keep_swz    = ((flags & UG_FLAG_KEEP_SWZ_ORDER) != 0) ? 1 : 0;
  const int is_flat     = ((flags & UG_FLAG_FLAT_SCALES) != 0) ? 1 : 0;
  const int align256    = ((flags & UG_FLAG_ALIGN_256) != 0) ? 1 : 0;
  const int tile_align  = (align256 != 0) ? 256 : 128;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();

  // =========================================================================
  // Mode 4: 24-TPC Sharded Union Scan and Local Compaction, Phase A
  // =========================================================================
  if (mode == 4) {
    const int core_id = beg[0];
    if (core_id < 0 || core_id >= UG_NUM_SHARDS ||
        (int)get_dim_size(q_topk_pools, 0) < k_pools ||
        (int)get_dim_size(q_topk_pools, 1) < (q_start + bq) ||
        (int)get_dim_size(block_table, 0) < UG_SHARD_POOL_CAP ||
        (int)get_dim_size(block_table, 1) < UG_NUM_SHARDS ||
        (int)get_dim_size(v_sc_or_mask, 0) < UG_NUM_SHARDS) {
      return;
    }

    cache_invalidate(SW_D | SW_RST_D_PREF);
    const int shard_span = (n_tot_pools + UG_NUM_SHARDS - 1) / UG_NUM_SHARDS;
    const int p_lo = s_i32_min(core_id * shard_span, n_tot_pools);
    const int p_hi = s_i32_min(p_lo + shard_span, n_tot_pools);
    const int shard_pools = p_hi - p_lo;
    const int n_bit_words = (shard_pools + 31) >> 5;

    #pragma clang loop unroll(disable)
    for (int w = 0; w < n_bit_words; ++w) {
      g_ug_bits[w] = 0u;
    }

    const int kp_mask = kpool_size - 1;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < bq; ++r) {
      const int qr = q_start + r;
      const int sl = (is_causal != 0) ? s_i32_min(t_kv, q_offset + qr + 1) : t_kv;
      if (sl <= 0) continue;
      const int n_full = sl >> kp_sh;
      const int has_tl = ((sl & kp_mask) != 0) ? 1 : 0;
      const int p_lim = n_full + has_tl;

      if (n_full <= k_pools) {
        const int lo = s_i32_max(p_lo, 0);
        const int hi = s_i32_min(p_hi, p_lim);
        ug_set_range_slm(lo - p_lo, hi - p_lo, shard_pools);
      } else {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < k_pools; ++k) {
          const int pid = s_i32_ld_g(gen_addr((int5){k, qr, 0, 0, 0}, q_topk_pools));
          if (pid >= p_lo && pid < p_hi && pid < n_full) {
            ug_set_bit_slm(pid - p_lo, shard_pools);
          }
        }
        if (always_tail != 0 && has_tl != 0 && n_full >= p_lo && n_full < p_hi) {
          ug_set_bit_slm(n_full - p_lo, shard_pools);
        }
      }
    }

    int local_count = 0;
    #pragma clang loop unroll(disable)
    for (int w = 0; w < n_bit_words; ++w) {
      unsigned int bits = g_ug_bits[w];
      const int p_base = p_lo + (w << 5);
      #pragma clang loop unroll(disable)
      while (bits != 0u) {
        const unsigned int b = s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
        bits ^= (1u << b);
        const int p = p_base + (int)b;
        if (p < p_hi) {
          s_i32_st_g(gen_addr((int5){local_count, core_id, 0, 0, 0}, block_table), p);
          local_count += 1;
        }
      }
    }
    s_i32_st_g(gen_addr((int5){core_id, 0, 0, 0, 0}, v_sc_or_mask), local_count);
    cache_flush(0);
    return;
  }

  // =========================================================================
  // Mode 5: Deterministic 24-Shard Prefix Merge and Global Emit, Phase B
  // =========================================================================
  if (mode == 5) {
    const int core_id = beg[0];
    if (core_id < 0 || core_id >= UG_NUM_SHARDS ||
        (int)get_dim_size(block_table, 0) < UG_SHARD_POOL_CAP ||
        (int)get_dim_size(block_table, 1) < UG_NUM_SHARDS ||
        (int)get_dim_size(v_sc_or_mask, 0) < UG_NUM_SHARDS ||
        (int)get_dim_size(union_pools, 0) < max_u_pools ||
        (int)get_dim_size(union_tok_ids, 0) < max_union_toks ||
        (int)get_dim_size(union_meta, 0) < 4) {
      return;
    }

    cache_invalidate(SW_D | SW_RST_D_PREF);
    int prefix = 0;
    #pragma clang loop unroll(disable)
    for (int c = 0; c < core_id; ++c) {
      const int count = s_i32_ld_g(gen_addr((int5){c, 0, 0, 0, 0}, v_sc_or_mask));
      prefix += s_i32_min(s_i32_max(count, 0), UG_SHARD_POOL_CAP);
    }
    const int local_count = s_i32_min(
        s_i32_max(s_i32_ld_g(gen_addr((int5){core_id, 0, 0, 0, 0}, v_sc_or_mask)), 0),
        UG_SHARD_POOL_CAP);
    const int base_off = s_i32_min(prefix, max_u_pools);
    const int take = s_i32_min(local_count, s_i32_max(max_u_pools - base_off, 0));

    #pragma clang loop unroll(disable)
    for (int i = 0; i < take; ++i) {
      const int p = s_i32_ld_g(gen_addr((int5){i, core_id, 0, 0, 0}, block_table));
      const int dst_pool = base_off + i;
      s_i32_st_g(gen_addr((int5){dst_pool, 0, 0, 0, 0}, union_pools), p);
      const int t0 = p << kp_sh;
      const int t1 = s_i32_min(t_kv, t0 + kpool_size);
      const int tok_base = dst_pool << kp_sh;
      #pragma clang loop unroll(disable)
      for (int t = t0; t < t1; ++t) {
        s_i32_st_g(gen_addr((int5){tok_base + t - t0, 0, 0, 0, 0}, union_tok_ids), t);
      }
    }

    if (core_id == 0) {
      int total_pools = 0;
      int last_pool = -1;
      int overflow = 0;
      #pragma clang loop unroll(disable)
      for (int c = 0; c < UG_NUM_SHARDS; ++c) {
        const int count = s_i32_min(
            s_i32_max(s_i32_ld_g(gen_addr((int5){c, 0, 0, 0, 0}, v_sc_or_mask)), 0),
            UG_SHARD_POOL_CAP);
        if (total_pools < max_u_pools && count > 0) {
          const int keep = s_i32_min(count, max_u_pools - total_pools);
          last_pool = s_i32_ld_g(gen_addr((int5){keep - 1, c, 0, 0, 0}, block_table));
        }
        total_pools += count;
      }
      if (total_pools > max_u_pools) overflow = 1;
      const int u_pools = s_i32_min(total_pools, max_u_pools);
      int u_toks = 0;
      if (u_pools > 0) {
        const int last_t0 = last_pool << kp_sh;
        u_toks = ((u_pools - 1) << kp_sh) +
                 s_i32_max(s_i32_min(t_kv, last_t0 + kpool_size) - last_t0, 0);
      }
      int u_padded = (u_toks > 0) ? ((u_toks + tile_align - 1) & ~(tile_align - 1))
                                   : tile_align;
      if (u_padded > max_union_toks) u_padded = max_union_toks;
      #pragma clang loop unroll(disable)
      for (int j = u_toks; j < u_padded; ++j) {
        s_i32_st_g(gen_addr((int5){j, 0, 0, 0, 0}, union_tok_ids), -1);
      }
      s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, union_meta), u_toks);
      s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, union_meta), u_padded);
      s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, union_meta), u_pools);
      s_i32_st_g(gen_addr((int5){3, 0, 0, 0, 0}, union_meta), overflow);
    }
    cache_flush(0);
    return;
  }

  // =========================================================================
  // Mode 0: 1-TPC SLM Bitset Deduplicated Union Build (`O(bq * k_pools)`)
  // =========================================================================
  if (mode == 0) {
    if (beg[0] > 0) return;
    if ((int)get_dim_size(q_topk_pools, 0) < k_pools ||
        (int)get_dim_size(q_topk_pools, 1) < (q_start + bq) ||
        (int)get_dim_size(union_pools, 0) < max_u_pools ||
        (int)get_dim_size(union_tok_ids, 0) < max_union_toks ||
        (int)get_dim_size(union_meta, 0) < 4) {
      return;
    }

    cache_invalidate(SW_D | SW_RST_D_PREF);

    const int n_bit_words = (n_tot_pools + 31) >> 5;
    #pragma clang loop unroll(disable)
    for (int w = 0; w < n_bit_words; ++w) {
      g_ug_bits[w] = 0u;
    }

    const int kp_mask = kpool_size - 1;
    #pragma clang loop unroll(disable)
    for (int r = 0; r < bq; ++r) {
      const int qr = q_start + r;
      const int sl = (is_causal != 0) ? s_i32_min(t_kv, q_offset + qr + 1) : t_kv;
      if (sl <= 0) continue;
      const int n_full = sl >> kp_sh;
      const int has_tl = ((sl & kp_mask) != 0) ? 1 : 0;
      const int p_lim  = n_full + has_tl;

      if (n_full <= k_pools) {
        // Dense short-context query: mark all active pools `[0 .. p_lim)`.
        ug_set_range_slm(0, p_lim, n_tot_pools);
      } else {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < k_pools; ++k) {
          const int pid = s_i32_ld_g(gen_addr((int5){k, qr, 0, 0, 0}, q_topk_pools));
          if (pid >= 0 && pid < n_full) {
            ug_set_bit_slm(pid, n_tot_pools);
          }
        }
        if (always_tail != 0 && has_tl != 0) {
          ug_set_bit_slm(n_full, n_tot_pools);
        }
      }
    }

    // Compact SLM bitset into strictly sorted `union_pools` & `union_tok_ids`.
    int u_pools  = 0;
    int u_toks   = 0;
    int overflow = 0;

    #pragma clang loop unroll(disable)
    for (int w = 0; w < n_bit_words; ++w) {
      unsigned int bits = g_ug_bits[w];
      const int p_base  = w << 5;
      #pragma clang loop unroll(disable)
      while (bits != 0u) {
        const unsigned int b = s_u32_find_first(bits, SW_FIND_ONE | SW_LSB);
        bits ^= (1u << b);
        const int p = p_base + (int)b;
        if (p >= n_tot_pools) continue;
        const int t0   = p << kp_sh;
        const int t1   = s_i32_min(t_kv, t0 + kpool_size);
        const int tcnt = t1 - t0;
        if (tcnt <= 0) continue;

        if (u_pools < max_u_pools && (u_toks + tcnt) <= max_union_toks) {
          g_ug_pools[u_pools] = p;
          s_i32_st_g(gen_addr((int5){u_pools, 0, 0, 0, 0}, union_pools), p);
          u_pools += 1;
          #pragma clang loop unroll(disable)
          for (int t = t0; t < t1; ++t) {
            s_i32_st_g(gen_addr((int5){u_toks, 0, 0, 0, 0}, union_tok_ids), t);
            u_toks += 1;
          }
        } else {
          overflow = 1;
        }
      }
    }

    // Pad `union_tok_ids` up to `u_toks_padded = align_up(u_toks, tile_align)` (at least `tile_align`).
    int u_padded = (u_toks > 0) ? ((u_toks + tile_align - 1) & ~(tile_align - 1)) : tile_align;
    if (u_padded > max_union_toks) u_padded = max_union_toks;
    #pragma clang loop unroll(disable)
    for (int j = u_toks; j < u_padded; ++j) {
      s_i32_st_g(gen_addr((int5){j, 0, 0, 0, 0}, union_tok_ids), -1);
    }

    s_i32_st_g(gen_addr((int5){0, 0, 0, 0, 0}, union_meta), u_toks);
    s_i32_st_g(gen_addr((int5){1, 0, 0, 0, 0}, union_meta), u_padded);
    s_i32_st_g(gen_addr((int5){2, 0, 0, 0, 0}, union_meta), u_pools);
    s_i32_st_g(gen_addr((int5){3, 0, 0, 0, 0}, union_meta), overflow);
    cache_flush(0);
    return;
  }

  // =========================================================================
  // Mode 1: 24/24-TPC Compact INT4 KV Union-Gather + FP8_143 / BF16 Pack
  // =========================================================================
  if (mode == 1) {
    const int is_d512 = (dim_d == 512) ? 1 : 0;
    const int n_tiles = (is_d512 != 0) ? 2 : 1;
    int bad1 = (int)((int)get_dim_size(union_tok_ids, 0) < max_union_toks) +
               (int)((int)get_dim_size(union_meta, 0) < 4) +
               (int)((int)get_dim_size(k_packed, 0) < (dim_d >> 1)) +
               (int)((int)get_dim_size(k_union_out, 0) < dim_d) +
               (int)((int)get_dim_size(k_union_out, 1) < max_union_toks);
    if (out_fp8 != 0) {
      bad1 += (int)((int)get_dim_size(k_sc_out, 0) < max_union_toks);
    }
    if (dual_kv != 0) {
      bad1 += (int)((int)get_dim_size(v_packed, 0) < (dim_d >> 1)) +
              (int)((int)get_dim_size(v_union_out, 0) < dim_d) +
              (int)((int)get_dim_size(v_union_out, 1) < max_union_toks);
      if (out_fp8 != 0) {
        bad1 += (int)((int)get_dim_size(v_sc_or_mask, 0) < max_union_toks);
      }
    }
    if (bad1 != 0) return;

    cache_invalidate(SW_D | SW_RST_D_PREF);
    const int u_padded = s_i32_min(
        s_i32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, union_meta)), max_union_toks);
    if (u_padded <= 0) return;

    const int j_b = s_i32_max(beg[0], 0);
    const int j_e = s_i32_min(end[0], u_padded);
    if (j_b >= j_e) return;

    const int blk_toks = (is_paged != 0) ? (int)get_dim_size(k_packed, 1) : 1;
    const int num_blks = (is_paged != 0) ? (int)get_dim_size(k_packed, 3) : 1;
    const int max_blks = (is_paged != 0) ? (int)get_dim_size(block_table, 0) : 1;
    if (is_paged != 0 && (blk_toks <= 0 || num_blks <= 0 || max_blks <= 0)) return;

    const int is_pow2 = ((blk_toks & (blk_toks - 1)) == 0) ? 1 : 0;
    const int blk_sh  = (is_pow2 != 0) ? (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB) : 0;
    const int blk_msk = blk_toks - 1;

    const uchar256 lid8   = read_lane_id_1b_b();
    const uchar256 hi_bit = (lid8 & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 i4_lut = (out_fp8 != 0 && is_d512 == 0)
                                ? ug_i4_fp8_lut(lid8)
                                : (uchar256)(unsigned char)0u;
    const minifloat256 zf8 = (minifloat256)(unsigned char)0u;
    const bfloat128 zb     = (bfloat128)0.0bf;
    const float64 zf       = (float64)0.0f;

    int last_lb = -1;
    int last_pb = -1;

    #pragma clang loop unroll(disable)
    for (int j = j_b; j < j_e; ++j) {
      const int gtok = s_i32_ld_g(gen_addr((int5){j, 0, 0, 0, 0}, union_tok_ids));
      int valid = (gtok >= 0 && gtok < t_kv) ? 1 : 0;
      int pb = 0;
      int sl = gtok;

      if (valid != 0 && is_paged != 0) {
        const int lb = ug_div_nonneg(sl, blk_toks, is_pow2, blk_sh);
        sl = (is_pow2 != 0) ? (sl & blk_msk) : (sl - lb * blk_toks);
        if (lb >= 0 && lb < max_blks) {
          if (lb != last_lb) {
            last_lb = lb;
            last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, block_table));
          }
          pb = last_pb;
        } else {
          pb = -1;
        }
        if (pb < 0 || pb >= num_blks) valid = 0;
      }

      if (valid == 0) {
        #pragma clang loop unroll(disable)
        for (int ti = 0; ti < n_tiles; ++ti) {
          if (out_fp8 != 0) {
            v_f8_st_tnsr((int5){ti << 8, j, 0, 0, 0}, k_union_out, zf8);
            if (dual_kv != 0) {
              v_f8_st_tnsr((int5){ti << 8, j, 0, 0, 0}, v_union_out, zf8);
            }
          } else {
            v_bf16_st_tnsr((int5){ti << 8,         j, 0, 0, 0}, k_union_out, zb);
            v_bf16_st_tnsr((int5){(ti << 8) + 128, j, 0, 0, 0}, k_union_out, zb);
            if (dual_kv != 0) {
              v_bf16_st_tnsr((int5){ti << 8,         j, 0, 0, 0}, v_union_out, zb);
              v_bf16_st_tnsr((int5){(ti << 8) + 128, j, 0, 0, 0}, v_union_out, zb);
            }
          }
        }
        if (out_fp8 != 0) {
          v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, k_sc_out, zf, 0, 0, 0);
          if (dual_kv != 0) {
            v_f32_st_tnsr_partial((int5){j, 0, 0, 0, 0}, v_sc_or_mask, zf, 0, 0, 0);
          }
        }
        continue;
      }

      ug_gather_one_kv(k_packed, k_scales, k_union_out, k_sc_out, j, sl, kv_head, pb,
                       is_d512, out_fp8, is_swz, keep_swz, is_paged, is_flat, i4_lut, hi_bit);
      if (dual_kv != 0) {
        ug_gather_one_kv(v_packed, v_scales, v_union_out, v_sc_or_mask, j, sl, kv_head, pb,
                         is_d512, out_fp8, is_swz, keep_swz, is_paged, is_flat, i4_lut, hi_bit);
      }
    }
    return;
  }

  // =========================================================================
  // Mode 2: 24/24-TPC Exact Remapped Local Bitmask Emit -> `local_mask_u32`
  // =========================================================================
  const int mask_stride = (int)get_dim_size(v_sc_or_mask, 0);
  if (mask_stride <= 0 || mask_stride > UG_MAX_MASK_WORDS ||
      (int)get_dim_size(v_sc_or_mask, 1) < bq ||
      (int)get_dim_size(q_topk_pools, 0) < k_pools ||
      (int)get_dim_size(q_topk_pools, 1) < (q_start + bq) ||
      (int)get_dim_size(union_pools, 0) < max_u_pools ||
      (int)get_dim_size(union_meta, 0) < 4) {
    return;
  }

  const int r_b = s_i32_max(beg[0], 0);
  const int r_e = s_i32_min(end[0], bq);
  if (r_b >= r_e) return;

  cache_invalidate(SW_D | SW_RST_D_PREF);

  const int u_toks  = s_i32_min(s_i32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, union_meta)), max_union_toks);
  const int u_pools = s_i32_min(s_i32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, union_meta)), max_u_pools);
  const int max_mask_bits = s_i32_min(u_toks, mask_stride << 5);

  // Load `union_pools[0..u_pools-1]` ONCE into SLM and compute exact local starting token offsets!
  int loc_acc = 0;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < u_pools; ++i) {
    const int p = s_i32_ld_g(gen_addr((int5){i, 0, 0, 0, 0}, union_pools));
    g_ug_pools[i] = p;
    g_ug_bits[i]  = (unsigned int)loc_acc;
    const int t0  = p << kp_sh;
    const int t1  = s_i32_min(t_kv, t0 + kpool_size);
    loc_acc += s_i32_max(t1 - t0, 0);
  }

  const int kp_mask = kpool_size - 1;

  #pragma clang loop unroll(disable)
  for (int r = r_b; r < r_e; ++r) {
    const int qr = q_start + r;
    const int sl = (is_causal != 0) ? s_i32_min(t_kv, q_offset + qr + 1) : t_kv;

    // Clear SLM row mask (zero global RMW traffic!).
    #pragma clang loop unroll(disable)
    for (int w = 0; w < mask_stride; ++w) {
      g_ug_bits[1024 + w] = 0u;
    }

    if (sl > 0 && u_pools > 0) {
      const int n_full = sl >> kp_sh;
      const int has_tl = ((sl & kp_mask) != 0) ? 1 : 0;

      if (n_full <= k_pools) {
        // Dense short-context query: set bits for every union pool whose tokens fall in [0..sl).
        #pragma clang loop unroll(disable)
        for (int i = 0; i < u_pools; ++i) {
          const int p  = g_ug_pools[i];
          const int t0 = p << kp_sh;
          if (t0 >= sl) break;
          const int t1 = s_i32_min(sl, t0 + kpool_size);
          const int l0 = (int)g_ug_bits[i];
          ug_set_row_mask_range(l0, l0 + (t1 - t0), max_mask_bits);
        }
      } else {
        #pragma clang loop unroll(disable)
        for (int k = 0; k < k_pools; ++k) {
          const int pid = s_i32_ld_g(gen_addr((int5){k, qr, 0, 0, 0}, q_topk_pools));
          if (pid < 0 || pid >= n_full) continue;
          const int idx = ug_bsearch_pool(pid, u_pools);
          if (idx >= 0) {
            const int t0 = pid << kp_sh;
            const int t1 = s_i32_min(sl, t0 + kpool_size);
            const int l0 = (int)g_ug_bits[idx];
            ug_set_row_mask_range(l0, l0 + (t1 - t0), max_mask_bits);
          }
        }
        if (always_tail != 0 && has_tl != 0) {
          const int idx = ug_bsearch_pool(n_full, u_pools);
          if (idx >= 0) {
            const int t0 = n_full << kp_sh;
            const int t1 = s_i32_min(sl, t0 + kpool_size);
            const int l0 = (int)g_ug_bits[idx];
            ug_set_row_mask_range(l0, l0 + (t1 - t0), max_mask_bits);
          }
        }
      }
    }

    // Flush compact SLM bitmask row sequentially to `v_sc_or_mask` (`local_mask_u32`).
    #pragma clang loop unroll(disable)
    for (int w = 0; w < mask_stride; ++w) {
      s_u32_st_g(gen_addr((int5){w, r, 0, 0, 0}, v_sc_or_mask), g_ug_bits[1024 + w]);
    }
  }
  cache_flush(0);
}
