// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C Tiled Causal MME FlashAttention Prefill Kernel
// (`kernels/src/banz_mme_prefill_flash_bf16.c`).
//
// High-throughput (< 64 KiB .text under stock -O2, zero VLM spills) companion TPC kernel
// for the 48 MiB SRAM overlapped MME FlashAttention prefill pipeline
// (`tools/banz_mme_prefill_flash_dispatch.hpp`), supporting:
//   - Qwen4 GQA causal prefill: D=256, Hq in {4, 8, 16}, Hkv in {1, 2}, GQA broadcast
//     q_per_kv = Hq / Hkv, optional chunked prefix q_offset > 0, BF16 or INT4 (LIN/SWZ,
//     linear or paged g256) KV, both BF16 exact MME and FP8_143 fast MME.
//   - GLM-5.3 MLA causal prefill: D=256 unabsorbed (K_nope + V, strided or contiguous,
//     Hq=16) and D=512 absorbed shared latent (K == V, Hq=16, Hkv=1), zero RoPE, exact
//     softmax scale (default 256**-0.5 = 0.0625f), full causal, q_offset > 0, optional
//     sliding window (window_size > 0).
//
// Modes (SRF 0 `mode`):
//   0: stage_q              - Gather Q tile [D, q_per_kv, BQ] from HBM 3D [D, Hq, Tq]
//                             (or [D, Tq, Hq] if PF_FLAG_HEAD_MAJOR) -> SRAM [D, M_tile]
//                             BF16 or FP8_143 (+ q_sc[M_tile] FP32). Zeroes tail q_tok >= t_q.
//                             Optional PF_FLAG_SWZ interleaves [j, j+128] for D=256 INT4 SWZ FP8.
//   1: stage_kv             - Stage/unpack/quantize K or V tile [D, BK] from HBM -> SRAM
//                             BF16 or FP8_143 (+ kv_sc[BK] FP32): BF16 linear/strided/paged,
//                             INT4 g256 (LIN/SWZ) linear/paged. D=256 INT4 -> FP8_143 is 0-ULP
//                             bit-exact via v_u8_shuffle_b LUT. Zeroes padded tail k_tok >= t_kv.
//   2: softmax_causal_tile  - Exact 2-pass read-only FP32 online softmax in log2 space
//                             (`scale_log2e = softmax_scale * log2(e)`) on SRAM S_tile [BK, M]
//                             with per-row causal mask (`k_pos <= q_offset + q_tok`), optional
//                             sliding window (`k_pos > q_offset + q_tok - window_size`), and
//                             exact 0-ULP power-of-2 FP8 P scale via ceil(log2(|v_sc|)).
//                             * BF16 hot path (full AND diagonal prefixes [0, c_val & ~255)):
//                               zero-branch 4-way interleaved Horner deg-5 exp2 (~75 G elem/s!).
//                             * FP8 hot path (full AND diagonal prefixes [0, c_val & ~255)):
//                               zero-branch 2-way interleaved Horner deg-5 exp2 + direct 256B store!
//                             * General/window/tail (< 256 cols): compact 1-way constant-step.
//   3: merge_finalize       - Online-softmax (m2, l, O_acc) merge in log2 space with zero-branch
//                             4-vector unrolled steady-state path and optional fused BF16
//                             normalize + scatter to O_out [D, Hq, Tq] (or head-major).
//
// Direct-SCAL hardware gates:
//   - Stock compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -c banz_mme_prefill_flash_bf16.c -o banz_mme_prefill_flash_bf16.o
//   - .text < 65,536 B, .rodata == 0 B, .tpc_metadata[4] == 0x00, small_vlm = 0.
//   - 0 SFU LUTs, 0 SW_L0CS on stores, 0 lane-swizzle macros, explicit 0 offset on *_partial,
//     strictly intra-32B-group shuffle_b, ZERO variable-stride LOOPs, 0 VLM spills.

#define PF_FLAG_FP8          (1 << 0)
#define PF_FLAG_SWZ          (1 << 1)
#define PF_FLAG_HEAD_MAJOR   (1 << 2)
#define PF_FLAG_KV_INT4      (1 << 3)
#define PF_FLAG_KV_PAGED     (1 << 4)
#define PF_FLAG_FLAT_SCALES  (1 << 5)
#define PF_FLAG_CAUSAL       (1 << 6)
#define PF_FLAG_K_SCALE      (1 << 7)
#define PF_FLAG_V_SCALE      (1 << 8)
#define PF_FLAG_Q_SCALE      (1 << 9)
#define PF_FLAG_RESET_ACC    (1 << 10)
#define PF_FLAG_FINALIZE     (1 << 11)
#define PF_FLAG_WRITE_ML          (1 << 12)
#define PF_FLAG_UNMASKED          (1 << 13)
#define PF_FLAG_EXP2_DEG4         (1 << 14)
#define PF_FLAG_EXP2_DEG3_ESTRIN  (1 << 15)
#define PF_FLAG_SOFTCAP           (1 << 17)
#define PF_LOG2E_F32              1.4426950408889634f
#define PF_NEG_2LOG2E_F32         (-2.8853900817779268f)

#define PF_NEG_INF_F32       (-1.0e30f)
#define PF_MASK_SENT         (-1.0e37f)
#define PF_MASK_THRESH       (-5.0e36f)
#define PF_EXP2_MIN_F32      (-125.0f)
#define PF_EXP2_CLAMP_F32    (-126.0f)
#define PF_EXP2_FLOOR_F32    (0x1.0p-125f)
#define PF_DIM(T, D)         ((int)get_dim_size((T), (D)))
#define PF_LD_I4_SW          (SW_UNPACK | SW_UNPCK_4_TO_8)

// Minimax polynomials for 2^f on [-0.5, 0.5] (exact 1.0f at f=0; P6-13 explicit v_f32_mac_b):
//   - Deg-5 (default, 0 BF16 ULP, max_rel = 2.26e-7, live Card 5: 25.02 us = 1.20x vs unfused)
//   - Deg-4 (PF_FLAG_EXP2_DEG4, 1 BF16 ULP, max_rel = 6.98e-6, live Card 5: 23.65 us = 1.27x)
//   - Deg-3 Estrin (PF_FLAG_EXP2_DEG3_ESTRIN, 1 BF16 ULP, max_rel = 1.99e-4, 21.99 us = 1.36x)
// Scope note (internal #39 P2-6/P2-7): PF_FLAG_EXP2_DEG4 and PF_FLAG_EXP2_DEG3_ESTRIN apply strictly
// to the Mode 2 BF16 fast 256-aligned prefix `[0, c_val & ~255)`; tail `[c_p2, c_vpad)` and FP8
// paths always use exact Deg-5. Fused `v_f32_mac_b` is ABI-compatible (FP32 numerics re-baselined).
#define PF_E2_C1             6.9314718056e-01f
#define PF_E2_C2             2.4022349038e-01f
#define PF_E2_C3             5.5503810138e-02f
#define PF_E2_C4             9.6663685154e-03f
#define PF_E2_C5             1.3381302537e-03f

#define PF_D4_C1             6.9313673388e-01f
#define PF_D4_C2             2.4022530097e-01f
#define PF_D4_C3             5.5838282946e-02f
#define PF_D4_C4             9.6567102885e-03f

#define PF_D3_C1             6.9314718056e-01f
#define PF_D3_C2             2.4203533019e-01f
#define PF_D3_C3             5.5754649780e-02f

#define PF_SW_SWAP_GRP                                                                         \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)
#define PF_SW_G0_TO_G1                                                                         \
  (SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)
#define PF_SW_G1_TO_G0                                                                         \
  (SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN | SW_DUAL_GROUP2_EN |                  \
   SW_DUAL_GROUP3_EN)

static inline int pf_div(int x, int d, int p2, int sh) {
  if (p2 != 0) return x >> sh;
  int q = 0;
  #pragma clang loop unroll(disable)
  while (x >= d) { x -= d; ++q; }
  return q;
}

static inline float pf_srcp(float x) {
  if (x != x) return x;
  if (!(x > 0.0f)) return 0.0f;
  union { float f; int i; unsigned int u; } u;
  u.f = x;
  if (u.u >= 0x7f800000u) return 0.0f;
  u.i = 0x7EF127EA - u.i;
  float y = u.f;
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = y + y * (1.0f - x * y);
  return y;
}

static inline float64 pf_vrcp(float64 x) {
  const float64 s = v_f32_sel_grt_f32_b(x, 0.0f, x, (float64)1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)s);
  #pragma clang loop unroll(disable)
  for (int i = 0; i < 3; ++i) y = v_f32_mac_b(y, 1.0f - s * y, y, 0);
  return v_f32_sel_grt_f32_b(x, 0.0f, y, (float64)0.0f);
}

static inline float pf_sexp2_neg(float x) {
  if (x != x) return x;
  if (x < PF_EXP2_MIN_F32) return 0.0f;
  if (x >= 0.0f) return 1.0f;
  const int ni = s_convert_f32_to_i32(x, SW_RHNE);
  const float f = x - s_convert_i32_to_f32(ni, SW_RHNE);
  float p = PF_E2_C5 * f + PF_E2_C4;
  p = p * f + PF_E2_C3;
  p = p * f + PF_E2_C2;
  p = p * f + PF_E2_C1;
  p = p * f + 1.0f;
  union { float f; unsigned int u; } u;
  u.f = p;
  u.u += ((unsigned int)ni << 23u);
  return u.f;
}

#ifdef PF_ATTN_SINK
// Attention sink (DeepSeek V4.1 1214, model.py:640 and :781, kernel.py:383): with PF_FLAG_SINK the mode 3
// finalize adds exp(attn_sink[h] - m) = 2^(attn_sink[h] * log2(e) - m2) to l before the normalize; t6 holds
// the FP32 logits [H_q]. The written l includes the term, so O * l stays the unnormalized accumulator.
#define PF_FLAG_SINK (1 << 16)
// 2^x of any sign for the sink term (pf_sexp2_neg clamps x >= 0 to 1): same Deg-5 polynomial,
// 0 below 2^-125, +Inf from 2^128.
static inline float pf_sexp2_sink(float x) {
  if (x != x) return x;
  if (x < PF_EXP2_MIN_F32) return 0.0f;
  union { float f; unsigned int u; } u;
  if (x >= 128.0f) {
    u.u = 0x7F800000u;
    return u.f;
  }
  const int ni = s_convert_f32_to_i32(x, SW_RHNE);
  const float f = x - s_convert_i32_to_f32(ni, SW_RHNE);
  float p = PF_E2_C5 * f + PF_E2_C4;
  p = p * f + PF_E2_C3;
  p = p * f + PF_E2_C2;
  p = p * f + PF_E2_C1;
  p = p * f + 1.0f;
  u.f = p;
  u.u += ((unsigned int)ni << 23u);
  return u.f;
}
#endif
static inline float64 pf_vexp2_one(float64 x, float64 zf) {
  const float64 d = v_f32_min_b(v_f32_max_b(x, PF_EXP2_MIN_F32), 1.0f);
  const int64 n   = v_convert_f32_to_i32_b(d, SW_RHNE);
  const float64 f = d - v_convert_i32_to_f32_b(n, SW_RHNE);
  float64 p = v_f32_mac_b(f, PF_E2_C5, (float64)PF_E2_C4, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C3, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C2, 0);
  p = v_f32_mac_b(p, f, (float64)PF_E2_C1, 0);
  p = v_f32_mac_b(p, f, (float64)1.0f, 0);
  p = (float64)v_i32_add_b((int64)p, v_i32_shl_b(n, 23));
  return v_f32_sel_less_f32_b(x, PF_EXP2_MIN_F32, zf, p);
}

static inline int pf_is_pos_normal(float x) {
  union { float f; unsigned int u; } u;
  u.f = x;
  return ((u.u & 0x80000000u) == 0u && u.u >= 0x00800000u && u.u < 0x7F800000u) ? 1 : 0;
}

static inline float64 pf_red(float64 x, int is_sum, uchar256 m4, uchar256 m2, uchar256 m1) {
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, PF_SW_SWAP_GRP, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m4, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m2, 0, 0); x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, m1, 0, 0); return is_sum ? (x + p) : v_f32_max_b(x, p);
}

static inline uchar256 pf_i4_fp8_lut(uchar256 lid8) {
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

static inline float pf_read_i4_scale(tensor sc_t, int si, int n_tiles, int sl, int kh,
                                     int pb, int paged, int flat, int head_maj) {
  if (paged) {
    return s_f32_ld_g(gen_addr(
        flat ? (int5){sl * n_tiles + si, kh, pb, 0, 0}
             : (int5){si, sl, kh, pb, 0},
        sc_t));
  }
  return s_f32_ld_g(gen_addr(
      head_maj ? (int5){si, sl, kh, 0, 0} : (int5){si, kh, sl, 0, 0}, sc_t));
}

// 4-way interleaved SW-pipelined fused-MAC exp2(x) loops for unmasked x <= 0 (P6-13).
// Explicit v_f32_mac_b fixes tpc-clang -O2 -ffp-contract=off unfused mul+add emission!
#define PF_EXP2_PAIR_FLUSH(X0, X1, O0, O1, VC4, VC3, VC2, VC1, V10, ZF)                        \
  do {                                                                                         \
    const float64 _d0 = v_f32_max_b((X0), PF_EXP2_MIN_F32);                                    \
    const float64 _d1 = v_f32_max_b((X1), PF_EXP2_MIN_F32);                                    \
    int64 _n0 = v_convert_f32_to_i32_b(_d0, SW_RHNE);                                          \
    int64 _n1 = v_convert_f32_to_i32_b(_d1, SW_RHNE);                                          \
    const float64 _f0 = _d0 - v_convert_i32_to_f32_b(_n0, SW_RHNE);                            \
    const float64 _f1 = _d1 - v_convert_i32_to_f32_b(_n1, SW_RHNE);                            \
    float64 _p0 = v_f32_mac_b(_f0, PF_E2_C5, (VC4), 0);                                        \
    float64 _p1 = v_f32_mac_b(_f1, PF_E2_C5, (VC4), 0);                                        \
    _p0 = v_f32_mac_b(_p0, _f0, (VC3), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC3), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (VC2), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC2), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (VC1), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (VC1), 0);                                                     \
    _p0 = v_f32_mac_b(_p0, _f0, (V10), 0);                                                     \
    _p1 = v_f32_mac_b(_p1, _f1, (V10), 0);                                                     \
    _p0 = (float64)v_i32_add_b((int64)_p0, v_i32_shl_b(_n0, 23));                              \
    _p1 = (float64)v_i32_add_b((int64)_p1, v_i32_shl_b(_n1, 23));                              \
    (O0) = v_f32_sel_less_f32_b((X0), PF_EXP2_MIN_F32, (ZF), _p0);                             \
    (O1) = v_f32_sel_less_f32_b((X1), PF_EXP2_MIN_F32, (ZF), _p1);                             \
  } while (0)

// ---------------------------------------------------------------------------------------------------------------
// main is split into always-inline helpers (50 lines, nesting 3 at most), one call site each except the two quad
// steps both mode 2 exp2 loops share, so the binary holds the same code paths as the single-function kernel.
// TPC-C gives pointer parameters the __local__ address space while a kernel's locals are private, so callers pass
// locals through PF_REF; once inlined, SROA turns the pointed-to structs back into registers. Structs hold either
// scalars or 256-byte vectors, never both. Every arithmetic expression is kept whole, so -ffp-contract=on forms
// the same fused MACs as before the split.
// ---------------------------------------------------------------------------------------------------------------
#define PF_INL static inline __attribute__((always_inline))
#define PF_REF(x) ((__local__ __typeof__(x) *)&(x))

// Launch tensors (roles per mode in the header).
typedef struct {
  tensor t0, t1, t2, t3, t4, t5, t6, t7;
} PfTensors;

// Launch SRFs, the member's index box and its start in the GQA row walk (row r = q_tok * qpk + head in group).
typedef struct {
  int flags, tile_len, q_start, k_start, t_q, t_kv, q_offset, kv_h, window_size;
  float scale_log2e, softcap;
  int5 begin, end;
  int head_maj, qpk, qpk_p2, qpk_sh, r_beg, ql_init, qrem_init;
} PfCfg;

// Lane ids, the intra-group shuffle masks of pf_red and the zero vectors.
typedef struct {
  uint64 lid, grp_bit;
  int64 lid_i;
  uchar256 m_xor4, m_xor2, m_xor1;
  float64 zf;
  bfloat128 zb;
  minifloat256 zf8;
} PfLanes;

PF_INL void pf_read_lanes(__local__ PfLanes *lanes) {
  const uint64 lid     = read_lane_id_4b_b();
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  lanes->lid     = lid;
  lanes->lid_i   = (int64)lid;
  lanes->grp_bit = grp_bit;
  lanes->m_xor4  = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  lanes->m_xor2  = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  lanes->m_xor1  = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  lanes->zf      = (float64)0.0f;
  lanes->zb      = (bfloat128)(bf16)0.0f;
  lanes->zf8     = (minifloat256)(uchar256)(unsigned char)0u;
}

// The member's index box and where its first row sits in the GQA row walk.
PF_INL void pf_read_box(__local__ PfCfg *cfg, int q_per_kv) {
  const int5 begin  = get_index_space_offset();
  const int qpk     = (q_per_kv > 0) ? q_per_kv : 1;
  const int qpk_p2  = ((qpk & (qpk - 1)) == 0) ? 1 : 0;
  const int qpk_sh  = qpk_p2 ? (int)s_u32_find_first((unsigned int)qpk, SW_FIND_ONE | SW_LSB) : 0;
  const int r_beg   = s_i32_max(begin[0], 0);
  const int ql_init = pf_div(r_beg, qpk, qpk_p2, qpk_sh);
  cfg->begin     = begin;
  cfg->end       = begin + get_index_space_size();
  cfg->head_maj  = (cfg->flags & PF_FLAG_HEAD_MAJOR) ? 1 : 0;
  cfg->qpk       = qpk;
  cfg->qpk_p2    = qpk_p2;
  cfg->qpk_sh    = qpk_sh;
  cfg->r_beg     = r_beg;
  cfg->ql_init   = ql_init;
  cfg->qrem_init = r_beg - ql_init * qpk;
}

#ifndef PF_ATTN_SINK
// ---------------------------------------------------------------------------
// Modes 0 (stage_q) & 1 (stage_kv): Unified compact SRAM stage / unpack / FP8 quant.
// ---------------------------------------------------------------------------
// SRF modes, shapes and the row range of one staging launch.
typedef struct {
  int is_q, n_tiles, is_d512, is_fp8, is_int4, is_paged, is_swz, do_qswz, is_flat;
  int tok_lim, r_en, blk_toks, num_blks, max_blks;
} PfStageCfg;

// One staged row: its token, head, physical block and slot, and whether the source row exists.
typedef struct {
  int r, h, tok, pb, sl, valid;
} PfStageRow;

// Paged KV block lookup: block size split (power of 2 or not) and the last block table hit.
typedef struct {
  int is_pow2, blk_sh, blk_msk, last_lb, last_pb;
} PfPager;

// INT4 -> FP8 nibble LUT (D=256 FP8 path) and the lane's LUT half select.
typedef struct {
  uchar256 hi_bit, lut;
} PfI4Lut;

// The two per-tile INT4 scales of a row.
typedef struct {
  float s0, s1;
} PfI4Scales;

PF_INL void pf_stage_modes(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, int mode,
                           __local__ PfStageCfg *st) {
  const int flags   = cfg->flags;
  const int is_q    = (mode == 0) ? 1 : 0;
  const int n_tiles = PF_DIM(ten->t1, 0) >> 8;
  const int is_d512 = (n_tiles == 2) ? 1 : 0;
  const int is_fp8  = (flags & PF_FLAG_FP8) ? 1 : 0;
  const int is_swz  = (flags & PF_FLAG_SWZ) ? 1 : 0;
  st->is_q     = is_q;
  st->n_tiles  = n_tiles;
  st->is_d512  = is_d512;
  st->is_fp8   = is_fp8;
  st->is_int4  = (!is_q && (flags & PF_FLAG_KV_INT4)) ? 1 : 0;
  st->is_paged = (!is_q && (flags & PF_FLAG_KV_PAGED)) ? 1 : 0;
  st->is_swz   = is_swz;
  st->do_qswz  = (is_q && is_fp8 && !is_d512 && is_swz) ? 1 : 0;
  st->is_flat  = (flags & PF_FLAG_FLAT_SCALES) ? 1 : 0;
}

// INT4 scale tensor (t3) shape checks: paged flat or 4D, else [tiles, tok, head] or [tiles, head, tok].
PF_INL int pf_stage_i4_bad(tensor t3, const __local__ PfStageCfg *st, int h_dim, int head_maj) {
  const int n_tiles = st->n_tiles, blk_toks = st->blk_toks, num_blks = st->num_blks, tok_lim = st->tok_lim;
  const int s_d0 = PF_DIM(t3, 0), s_d1 = PF_DIM(t3, 1), s_d2 = PF_DIM(t3, 2);
  if (st->is_paged) {
    return st->is_flat
               ? ((int)(s_d0 < n_tiles * blk_toks) + (int)(s_d1 < h_dim) + (int)(s_d2 < num_blks))
               : ((int)(s_d0 < n_tiles) + (int)(s_d1 < blk_toks) + (int)(s_d2 < h_dim) +
                  (int)(PF_DIM(t3, 3) < num_blks));
  }
  return (int)(s_d0 < n_tiles) + (head_maj ? ((int)(s_d1 < tok_lim) + (int)(s_d2 < h_dim))
                                           : ((int)(s_d1 < h_dim) + (int)(s_d2 < tok_lim)));
}

// Shape checks of a staging launch (and the shapes the row walk needs); returns the failed count, 0 = run.
PF_INL int pf_stage_bad(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, __local__ PfStageCfg *st) {
  const tensor t0 = ten->t0, t1 = ten->t1;
  const int head_maj = cfg->head_maj, kv_h = cfg->kv_h, t_kv = cfg->t_kv;
  const int is_q = st->is_q, is_int4 = st->is_int4, is_paged = st->is_paged;
  const int d_head   = PF_DIM(t1, 0);
  const int n_rows   = is_q ? PF_DIM(t1, 1) : cfg->tile_len;
  const int req_d0   = is_int4 ? (d_head >> 1) : d_head;
  int bad = (int)(d_head != 256 && d_head != 512) + (int)(n_rows <= 0) +
            (int)(PF_DIM(t1, 1) < n_rows) + (int)(PF_DIM(t0, 0) < req_d0) + (int)(kv_h < 0);
  if (st->is_fp8) bad += (int)(PF_DIM(ten->t2, 0) < n_rows);
  const int blk_toks = is_paged ? PF_DIM(t0, 1) : 1;
  const int h_dim    = is_paged ? PF_DIM(t0, 2) : (head_maj ? PF_DIM(t0, 2) : PF_DIM(t0, 1));
  const int num_blks = is_paged ? PF_DIM(t0, 3) : 1;
  const int max_blks = is_paged ? PF_DIM(ten->t4, 0) : 1;
  const int tok_lim  = is_q ? s_i32_min(cfg->t_q, head_maj ? PF_DIM(t0, 1) : PF_DIM(t0, 2))
                            : (is_paged ? t_kv : s_i32_min(t_kv, head_maj ? PF_DIM(t0, 1) : PF_DIM(t0, 2)));
  bad += (int)(is_q ? ((kv_h + 1) * cfg->qpk > h_dim) : (kv_h >= h_dim));
  bad += (int)(blk_toks <= 0) + (int)(num_blks <= 0) + (int)(max_blks <= 0);
  st->tok_lim  = tok_lim;
  st->r_en     = s_i32_min(cfg->end[0], n_rows);
  st->blk_toks = blk_toks;
  st->num_blks = num_blks;
  st->max_blks = max_blks;
  if (is_int4) bad += pf_stage_i4_bad(ten->t3, st, h_dim, head_maj);
  return bad;
}

// Zero-branch pipelined linear BF16 KV copy fast path (saturates HBM->SRAM bandwidth!): two rows per step, then
// the odd and the out-of-range rows (zeros) one 256-column tile at a time.
PF_INL void pf_stage_linear(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                            const __local__ PfLanes *lanes, const __local__ PfStageCfg *st) {
  const tensor t0 = ten->t0, t1 = ten->t1;
  const int kv_h = cfg->kv_h, k_start = cfg->k_start, r_en = st->r_en, n_tiles = st->n_tiles;
  const bfloat128 zb = lanes->zb;
  const int v_en = s_i32_min(r_en, s_i32_max(0, st->tok_lim - k_start));
  int r = cfg->r_beg;
  const int r2 = (!st->is_d512) ? (r + ((v_en - r) & ~1)) : r;
  #pragma clang loop unroll(disable)
  for (; r < r2; r += 2) {
    const int g0 = k_start + r;
    const bfloat128 a0 = v_bf16_ld_tnsr_b((int5){0,   kv_h, g0,     0, 0}, t0);
    const bfloat128 a1 = v_bf16_ld_tnsr_b((int5){128, kv_h, g0,     0, 0}, t0);
    const bfloat128 b0 = v_bf16_ld_tnsr_b((int5){0,   kv_h, g0 + 1, 0, 0}, t0);
    const bfloat128 b1 = v_bf16_ld_tnsr_b((int5){128, kv_h, g0 + 1, 0, 0}, t0);
    v_bf16_st_tnsr((int5){0,   r,     0, 0, 0}, t1, a0);
    v_bf16_st_tnsr((int5){128, r,     0, 0, 0}, t1, a1);
    v_bf16_st_tnsr((int5){0,   r + 1, 0, 0, 0}, t1, b0);
    v_bf16_st_tnsr((int5){128, r + 1, 0, 0, 0}, t1, b1);
  }
  #pragma clang loop unroll(disable)
  for (; r < r_en; ++r) {
    const int ok_r = (r < v_en) ? 1 : 0;
    const int g0 = k_start + r;
    #pragma clang loop unroll(disable)
    for (int ti = 0; ti < n_tiles; ++ti) {
      const int col = ti << 8;
      const bfloat128 a0 = ok_r ? v_bf16_ld_tnsr_b((int5){col,       kv_h, g0, 0, 0}, t0) : zb;
      const bfloat128 a1 = ok_r ? v_bf16_ld_tnsr_b((int5){col + 128, kv_h, g0, 0, 0}, t0) : zb;
      v_bf16_st_tnsr((int5){col,       r, 0, 0, 0}, t1, a0);
      v_bf16_st_tnsr((int5){col + 128, r, 0, 0, 0}, t1, a1);
    }
  }
}

// Paged KV: logical block -> physical block through the block table (t4, the last hit cached) and the slot in
// it; an unmapped or out-of-range block makes the row invalid.
PF_INL void pf_stage_page(tensor t4, const __local__ PfStageCfg *st, __local__ PfPager *pg,
                          __local__ PfStageRow *rw) {
  const int blk_toks = st->blk_toks, max_blks = st->max_blks, num_blks = st->num_blks;
  const int is_pow2 = pg->is_pow2, sl = rw->sl;
  const int lb = pf_div(sl, blk_toks, is_pow2, pg->blk_sh);
  rw->sl = is_pow2 ? (sl & pg->blk_msk) : (sl - lb * blk_toks);
  int pb = -1;
  if (lb >= 0 && lb < max_blks) {
    if (lb != pg->last_lb) {
      pg->last_lb = lb;
      pg->last_pb = s_i32_ld_g(gen_addr((int5){lb, 0, 0, 0, 0}, t4));
    }
    pb = pg->last_pb;
  }
  rw->pb = pb;
  if (pb < 0 || pb >= num_blks) rw->valid = 0;
}

// An invalid row stages zeros (FP8: and scale 1 for Q, 0 for KV).
PF_INL void pf_stage_zero_row(const __local__ PfTensors *ten, const __local__ PfLanes *lanes,
                              const __local__ PfStageCfg *st, int r) {
  const tensor t1 = ten->t1;
  const int n_tiles = st->n_tiles, is_fp8 = st->is_fp8;
  const float64 zf = lanes->zf;
  const bfloat128 zb = lanes->zb;
  const minifloat256 zf8 = lanes->zf8;
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    if (is_fp8) {
      v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1, zf8);
    } else {
      v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, zb);
      v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, zb);
    }
  }
  if (is_fp8) {
    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, ten->t2, st->is_q ? (float64)1.0f : zf, 0, 0, 0);
  }
}

// BF16 copy of one row, 256 columns per step.
PF_INL void pf_stage_bf16(const __local__ PfTensors *ten, int n_tiles, int5 base_c, int r) {
  const tensor t0 = ten->t0, t1 = ten->t1;
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    int5 c = base_c; c[0] = ti << 8;
    const bfloat128 v0 = v_bf16_ld_tnsr_b(c, t0); c[0] += 128;
    const bfloat128 v1 = v_bf16_ld_tnsr_b(c, t0);
    v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, v0);
    v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, v1);
  }
}

// The scaled FP8 row tile by tile: v * (1 / scale) in BF16, then FP8_143 with clipping.
PF_INL void pf_stage_fp8_tiles(tensor t1, int n_tiles, bfloat128 v0, bfloat128 v1, bfloat128 v2, bfloat128 v3,
                               float64 inv_s, int r) {
  const bfloat128 inv_bf = convert_float128_to_bfloat128((float128){inv_s, inv_s},
                                                         SW_LINEAR | SW_RHNE);
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    const bfloat128 va = (ti == 0) ? v0 : v2;
    const bfloat128 vb = (ti == 0) ? v1 : v3;
    v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1,
                 convert_bfloat256_to_minifloat256(
                     (bfloat256){v_bf16_mul_b(va, inv_bf), v_bf16_mul_b(vb, inv_bf)},
                     SW_LINEAR | SW_RHNE | SW_CLIP_FP));
  }
}

// The swizzled FP8 Q row (D=256, PF_FLAG_SWZ): columns j and j + 128 interleaved across the lane groups.
PF_INL void pf_stage_fp8_swz(tensor t1, const __local__ PfLanes *lanes, bfloat128 v0, bfloat128 v1,
                             float64 inv_s, int r) {
  const uint64 lid = lanes->lid, grp_bit = lanes->grp_bit;
  const bfloat128 zb = lanes->zb;
  const uint64 base_a  = 0x80u | grp_bit | ((lid & 7u) >> 1u);
  const uchar256 idx_a = (uchar256)(base_a * 0x01010101u);
  const uchar256 idx_b = (uchar256)((base_a | 4u) * 0x01010101u);
  const uint64 is_odd  = lid & 1u;
  const float128 fa = convert_bfloat128_to_float128(v0, SW_LINEAR);
  const float128 fb = convert_bfloat128_to_float128(v1, SW_LINEAR);
  bfloat128 ob0 = zb, ob1 = zb;
  #pragma clang loop unroll(disable)
  for (int p = 0; p < 2; ++p) {
    const float64 a = ((p == 0) ? fa.v1 : fa.v2) * inv_s;
    const float64 b = ((p == 0) ? fb.v1 : fb.v2) * inv_s;
    const float64 z_a = v_f32_sel_eq_u32_b(
        is_odd, 0u, v_f32_shuffle_b(a, idx_a, 0, a), v_f32_shuffle_b(b, idx_a, 0, b));
    const float64 z_b = v_f32_sel_eq_u32_b(
        is_odd, 0u, v_f32_shuffle_b(a, idx_b, 0, a), v_f32_shuffle_b(b, idx_b, 0, b));
    const float64 zag = v_f32_mov_group_b(z_a, 0xFFFFFFFFu, PF_SW_G1_TO_G0, z_a);
    const float64 zbg = v_f32_mov_group_b(z_b, 0xFFFFFFFFu, PF_SW_G0_TO_G1, z_b);
    float64 o0 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(1, 0, 1, 0), 0);
    o0 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 1, 0, 1), o0);
    o0 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(2, 0, 2, 0), o0);
    o0 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 0, 0, 1, 1, MkWrA(0, 2, 0, 2), o0);
    float64 o1 = v_f32_mov_dual_group_all_b(z_a, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(1, 0, 1, 0), 0);
    o1 = v_f32_mov_dual_group_all_b(zag, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 1, 0, 1), o1);
    o1 = v_f32_mov_dual_group_all_b(zbg, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(2, 0, 2, 0), o1);
    o1 = v_f32_mov_dual_group_all_b(z_b, 0xFFFFFFFFu, 2, 2, 3, 3, MkWrA(0, 2, 0, 2), o1);
    const bfloat128 cur = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
    if (p == 0) ob0 = cur; else ob1 = cur;
  }
  v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t1,
               convert_bfloat256_to_minifloat256((bfloat256){ob0, ob1},
                                                 SW_LINEAR | SW_RHNE | SW_CLIP_FP));
}

// Single-load BF16 -> FP8_143 (keeps v0..v3 in VRF; avoids 2nd HBM read!): the row scale amax / 239 goes to t2.
PF_INL void pf_stage_fp8(const __local__ PfTensors *ten, const __local__ PfLanes *lanes,
                         const __local__ PfStageCfg *st, int5 base_c, int r) {
  const tensor t0 = ten->t0;
  const float64 zf = lanes->zf;
  int5 c = base_c;
  const bfloat128 v0 = v_bf16_ld_tnsr_b(c, t0); c[0] = 128;
  const bfloat128 v1 = v_bf16_ld_tnsr_b(c, t0);
  bfloat128 v2 = lanes->zb, v3 = lanes->zb;
  bfloat128 bmax = v_bf16_max_b(v_bf16_abs_b(v0), v_bf16_abs_b(v1));
  if (st->is_d512) {
    c[0] = 256; v2 = v_bf16_ld_tnsr_b(c, t0);
    c[0] = 384; v3 = v_bf16_ld_tnsr_b(c, t0);
    bmax = v_bf16_max_b(bmax, v_bf16_max_b(v_bf16_abs_b(v2), v_bf16_abs_b(v3)));
  }
  const float128 fm   = v_convert_bf16_to_f32_all_b(bmax);
  const float64 amax  = pf_red(v_f32_max_b(fm.v1, fm.v2), 0, lanes->m_xor4, lanes->m_xor2, lanes->m_xor1);
  const uint64 nz     = v_u32_sel_grt_f32_b(amax, 1.0e-34f, 1u, 0u);
  const float inv_den = 1.0f / 239.0f;
  const float64 sc    = v_f32_sel_eq_u32_b(nz, 1u, amax * inv_den, (float64)1.0f);
  const float64 inv_s = v_f32_sel_eq_u32_b(nz, 1u, pf_vrcp(sc), zf);
  v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, ten->t2, sc, 0, 0, 0);
  if (!st->do_qswz) {
    pf_stage_fp8_tiles(ten->t1, st->n_tiles, v0, v1, v2, v3, inv_s, r);
  } else {
    pf_stage_fp8_swz(ten->t1, lanes, v0, v1, inv_s, r);
  }
}

// The row's INT4 scales: tile 0, and tile 1 for D=512 BF16.
PF_INL void pf_stage_i4_scales(tensor t3, int head_maj, const __local__ PfStageCfg *st,
                               const __local__ PfStageRow *rw, __local__ PfI4Scales *s) {
  const int is_d512 = st->is_d512, is_fp8 = st->is_fp8, n_tiles = st->n_tiles;
  const int is_paged = st->is_paged, is_flat = st->is_flat, sl = rw->sl, h = rw->h, pb = rw->pb;
  const int ns_rd = (is_d512 && !(is_fp8 && !is_d512)) ? 2 : 1;
  #pragma clang loop unroll(disable)
  for (int si = 0; si < ns_rd; ++si) {
    const float sv_sc = pf_read_i4_scale(t3, si, n_tiles, sl, h, pb, is_paged, is_flat, head_maj);
    if (si == 0) s->s0 = sv_sc; else s->s1 = sv_sc;
  }
}

// INT4 KV row: D=256 FP8 maps nibbles to FP8 through the LUT (scale to t2); otherwise nibbles unpack to BF16
// times the tile scale, FP8 re-scaled by max |scale| * 8 / 239 (to t2).
PF_INL void pf_stage_int4(const __local__ PfTensors *ten, int head_maj, const __local__ PfStageCfg *st,
                          const __local__ PfI4Lut *lut, const __local__ PfStageRow *rw, int5 base_c) {
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2;
  const int is_fp8 = st->is_fp8, is_d512 = st->is_d512, n_tiles = st->n_tiles, is_swz = st->is_swz;
  const int r = rw->r;
  PfI4Scales s;
  s.s0 = 0.0f; s.s1 = 0.0f;
  pf_stage_i4_scales(ten->t3, head_maj, st, rw, PF_REF(s));
  if (is_fp8 && !is_d512) {
    const uchar256 i4_lut = lut->lut;
    const uchar256 u = v_u8_ld_tnsr_b(base_c, t0, PF_LD_I4_SW);
    v_f8_st_tnsr((int5){0, r, 0, 0, 0}, t1,
                 (minifloat256)v_u8_shuffle_b(i4_lut, u | lut->hi_bit, 0, i4_lut));
    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, (float64)s.s0, 0, 0, 0);
    return;
  }
  const float s0 = s.s0, s1 = is_d512 ? s.s1 : s.s0;
  float inv_ss = 1.0f;
  if (is_fp8) {
    const float ss = s_f32_max(s_f32_abs(s0), s_f32_abs(s1)) * (8.0f / 239.0f);
    inv_ss = pf_srcp(ss);
    v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t2, (float64)ss, 0, 0, 0);
  }
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    int5 c = base_c; c[0] = ti << 7;
    const uchar256 u  = v_u8_ld_tnsr_b(c, t0, PF_LD_I4_SW);
    const char256  si = ((char256)(u << (unsigned char)4u)) >> (char)4;
    const bfloat256 bf = is_swz ? v_convert_i8_to_bf16_all_b(si, 0)
                                : convert_char256_to_bfloat256(si, SW_LINEAR);
    const bf16 fs = s_convert_f32_to_bf16(((ti == 0) ? s0 : s1) * inv_ss, SW_RHNE);
    const bfloat128 b0 = v_bf16_mul_b(bf.v1, fs);
    const bfloat128 b1 = v_bf16_mul_b(bf.v2, fs);
    if (is_fp8) {
      v_f8_st_tnsr((int5){ti << 8, r, 0, 0, 0}, t1,
                   convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                     SW_LINEAR | SW_RHNE | SW_CLIP_FP));
    } else {
      v_bf16_st_tnsr((int5){ti << 8,         r, 0, 0, 0}, t1, b0);
      v_bf16_st_tnsr((int5){(ti << 8) + 128, r, 0, 0, 0}, t1, b1);
    }
  }
}

// One valid row: BF16 copy, BF16 -> FP8 quant (Q optionally swizzled) or INT4 unpack (KV).
PF_INL void pf_stage_row(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                         const __local__ PfLanes *lanes, const __local__ PfStageCfg *st,
                         const __local__ PfI4Lut *lut, const __local__ PfStageRow *rw) {
  const int head_maj = cfg->head_maj, is_paged = st->is_paged, sl = rw->sl, h = rw->h, pb = rw->pb, r = rw->r;
  int5 base_c = (int5){0, h, sl, 0, 0};
  if (is_paged || head_maj) {
    base_c[1] = sl;
    base_c[2] = h;
  }
  if (is_paged) base_c[3] = pb;
  if (!st->is_int4) {
    if (!st->is_fp8) {
      pf_stage_bf16(ten, st->n_tiles, base_c, r);
    } else {
      pf_stage_fp8(ten, lanes, st, base_c, r);
    }
  } else {
    pf_stage_int4(ten, head_maj, st, lut, rw, base_c);
  }
}

// The general staging walk: each row's token and head (Q: GQA row walk), its paged block, then the row.
PF_INL void pf_stage_rows(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                          const __local__ PfLanes *lanes, const __local__ PfStageCfg *st) {
  const int is_q = st->is_q, is_paged = st->is_paged, tok_lim = st->tok_lim, r_en = st->r_en;
  const int blk_toks = st->blk_toks, kv_h = cfg->kv_h, qpk = cfg->qpk;
  const int q_start = cfg->q_start, k_start = cfg->k_start;
  PfPager pg;
  pg.is_pow2 = ((blk_toks & (blk_toks - 1)) == 0) ? 1 : 0;
  pg.blk_sh  = pg.is_pow2 ? (int)s_u32_find_first((unsigned int)blk_toks, SW_FIND_ONE | SW_LSB) : 0;
  pg.blk_msk = blk_toks - 1;
  pg.last_lb = -1;
  pg.last_pb = -1;
  const uchar256 lid8 = read_lane_id_1b_b();
  PfI4Lut lut;
  lut.hi_bit = (lid8 & (unsigned char)32u) | (unsigned char)0x80u;
  lut.lut    = (st->is_int4 && st->is_fp8 && !st->is_d512) ? pf_i4_fp8_lut(lid8)
                                                           : (uchar256)(unsigned char)0u;
  int ql_cur = cfg->ql_init, qr_cur = cfg->qrem_init;
  #pragma clang loop unroll(disable)
  for (int r = cfg->r_beg; r < r_en; ++r) {
    PfStageRow rw;
    rw.r = r;
    rw.h = kv_h;
    rw.tok = k_start + r;
    if (is_q) {
      rw.tok = q_start + ql_cur;
      rw.h   = kv_h * qpk + qr_cur;
    }
    if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
    rw.pb = 0;
    rw.sl = rw.tok;
    rw.valid = (rw.tok >= 0 && rw.tok < tok_lim) ? 1 : 0;
    if (rw.valid && is_paged) pf_stage_page(ten->t4, st, PF_REF(pg), PF_REF(rw));
    if (!rw.valid) {
      pf_stage_zero_row(ten, lanes, st, r);
      continue;
    }
    pf_stage_row(ten, cfg, lanes, st, PF_REF(lut), PF_REF(rw));
  }
}

PF_INL void pf_stage(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, const __local__ PfLanes *lanes,
                     int mode) {
  PfStageCfg st;
  pf_stage_modes(ten, cfg, mode, PF_REF(st));
  if (pf_stage_bad(ten, cfg, PF_REF(st)) != 0) return;
  if (!st.is_q && !st.is_int4 && !st.is_paged && !st.is_fp8 && !cfg->head_maj && cfg->k_start >= 0) {
    pf_stage_linear(ten, cfg, lanes, PF_REF(st));
    return;
  }
  pf_stage_rows(ten, cfg, lanes, PF_REF(st));
}

// ---------------------------------------------------------------------------
// Mode 2: softmax_causal_tile (read-only FP32 S_tile -> BF16/FP8 P_tile + ml_tile)
// ---------------------------------------------------------------------------
// SRF modes, the row range and the logit softcap in the log2 domain.
typedef struct {
  int p_fp8, align_msk, use_ks, use_vs, use_qs, is_caus, hint_unm, has_win, use_scap, fast_bf, fast_f8, r_en;
  float cap_l2, inv_cl2;
} PfSoftCfg;

// One row: live columns [c_lo, c_val), the fast prefix [0, c_q4), the pass 1 tail start c_p2 and padded end
// c_vpad, the zero prefix [0, c_zpre) and the row's score scale.
typedef struct {
  int r, c_lo, c_val, use_fast, c_q4, c_p2, c_vpad, c_zpre;
  float row_sc;
} PfSoftRow;

// The row's softmax state: max m_vec, sum lv, P scale p_sc and its inverse inv_p, -m, the pass 0 maxima of the
// score (mx) and of score + V exponent (ux, reduced to u_vec), and the pass 1 sum sm.
typedef struct {
  float64 m_vec, p_sc, lv, mx, ux, u_vec, neg_m, inv_p, sm;
} PfSoftAcc;

// One tail vector's score and its last exp2.
typedef struct {
  float64 sv, e_res;
} PfScore;

// Pass 1 packing: the even 64 columns wait for the odd ones (BF16 pair), FP8 also keeps the first BF16 half.
typedef struct {
  float64 e_prev;
  bfloat128 b_prev;
} PfPack;

// The fast BF16 exp2 loop: four score vectors (one quad ahead, SW pipelined) and four partial sums.
typedef struct {
  float64 s0, s1, s2, s3, sm0, sm1, sm2, sm3;
} PfQuadAcc;

// Its 256-column cursors: ci reads S, co writes P.
typedef struct {
  int5 ci, co;
} PfQuadCur;

// One quad's four lane vectors (the exp2 fractions f, then the polynomials p) and their exponents n.
typedef struct {
  float64 v0, v1, v2, v3;
} PfQuad;
typedef struct {
  int64 n0, n1, n2, n3;
} PfQuadN;

// Shape checks and SRF modes of a softmax launch; returns the failed check count, 0 = run.
PF_INL int pf_soft_cfg(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, __local__ PfSoftCfg *sc) {
  const tensor t0 = ten->t0, t3 = ten->t3, t4 = ten->t4;
  const int flags = cfg->flags, tile_len = cfg->tile_len;
  const int num_rows  = PF_DIM(t0, 1);
  const int p_fp8     = (flags & PF_FLAG_FP8) ? 1 : 0;
  const int align_msk = p_fp8 ? 255 : 127;
  int bad2 = (int)(tile_len <= 0) + (int)((tile_len & align_msk) != 0) +
             (int)(s_i32_min(PF_DIM(t0, 0), PF_DIM(t3, 0)) < tile_len) +
             (int)(PF_DIM(t3, 1) < num_rows) + (int)(PF_DIM(t4, 0) < 4) +
             (int)(PF_DIM(t4, 1) < num_rows);
  const int use_ks   = (flags & PF_FLAG_K_SCALE) ? 1 : 0;
  const int use_vs   = (flags & PF_FLAG_V_SCALE) ? 1 : 0;
  const int use_qs   = (flags & PF_FLAG_Q_SCALE) ? 1 : 0;
  const float raw_cap = (flags & PF_FLAG_SOFTCAP) ? cfg->softcap : 0.0f;
  const int cap_ok_s  = pf_is_pos_normal(raw_cap);
  const float cap_l2  = cap_ok_s ? (raw_cap * PF_LOG2E_F32) : 0.0f;
  union { float f; unsigned int u; } cap_u;
  cap_u.f = cap_l2;
  const int use_scap  = (cap_ok_s && cap_u.u >= 0x00800000u && cap_u.u <= 0x7DFFFFFFu) ? 1 : 0;
  if (use_ks) bad2 += (int)(PF_DIM(ten->t1, 0) < tile_len);
  if (use_vs) bad2 += (int)(PF_DIM(ten->t2, 0) < tile_len);
  if (use_qs) bad2 += (int)(PF_DIM(ten->t5, 0) < num_rows);
  sc->p_fp8     = p_fp8;
  sc->align_msk = align_msk;
  sc->use_ks    = use_ks;
  sc->use_vs    = use_vs;
  sc->use_qs    = use_qs;
  sc->is_caus   = (flags & PF_FLAG_CAUSAL) ? 1 : 0;
  sc->hint_unm  = (flags & PF_FLAG_UNMASKED) ? 1 : 0;
  sc->has_win   = (cfg->window_size > 0) ? 1 : 0;
  sc->use_scap  = use_scap;
  sc->cap_l2    = cap_l2;
  sc->inv_cl2   = use_scap ? pf_srcp(cap_l2) : 1.0f;
  sc->fast_bf   = (!use_ks && !use_vs && !p_fp8 && (tile_len & 255) == 0) ? 1 : 0;
  sc->fast_f8   = (use_ks && use_vs && p_fp8 && (tile_len & 255) == 0) ? 1 : 0;
  sc->r_en      = s_i32_min(cfg->end[0], num_rows);
  return bad2;
}

// The row's live columns: causal (k <= q_pos) and window (k > q_pos - window) limits in tile columns.
PF_INL void pf_soft_cols(const __local__ PfCfg *cfg, const __local__ PfSoftCfg *sc, int ql_r,
                         __local__ PfSoftRow *rw) {
  const int q_start = cfg->q_start, t_q = cfg->t_q, t_kv = cfg->t_kv, q_offset = cfg->q_offset;
  const int k_start = cfg->k_start, tile_len = cfg->tile_len, window_size = cfg->window_size;
  const int is_caus = sc->is_caus, has_win = sc->has_win;
  const int q_tok = q_start + ql_r;
  if (q_tok < 0 || q_tok >= t_q) {
    rw->c_val = 0;
    return;
  }
  const int q_pos = q_offset + q_tok;
  const int k_hi  = is_caus ? s_i32_min(t_kv, q_pos + 1) : t_kv;
  const int c_val = s_i32_max(0, s_i32_min(tile_len, k_hi - k_start));
  rw->c_val = c_val;
  if (has_win) {
    const int k_lo = s_i32_max(0, q_pos + 1 - window_size);
    rw->c_lo = s_i32_max(0, s_i32_min(c_val, k_lo - k_start));
  }
}

// Pass 1, fast BF16 prefix: the row max of s * row_sc over [0, c_q4), four vectors per step.
PF_INL void pf_soft_max_bf(tensor t0, const __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc) {
  const int r = rw->r, c_q4 = rw->c_q4;
  const float row_sc = rw->row_sc;
  const float64 sent = (float64)PF_MASK_SENT;
  float64 mx0 = sent, mx1 = sent, mx2 = sent, mx3 = sent;
  int5 c1 = {0, r, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_q4; c += 256) {
    const float64 a0 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
    const float64 a1 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
    const float64 a2 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
    const float64 a3 = v_f32_ld_tnsr_b(c1, t0); c1[0] += 64;
    mx0 = v_f32_max_b(mx0, a0);
    mx1 = v_f32_max_b(mx1, a1);
    mx2 = v_f32_max_b(mx2, a2);
    mx3 = v_f32_max_b(mx3, a3);
  }
  acc->mx = v_f32_max_b(v_f32_max_b(v_f32_max_b(mx0, mx1), v_f32_max_b(mx2, mx3)) * row_sc,
                        (float64)PF_NEG_INF_F32);
}

// Pass 1, fast FP8 prefix: the row max of s * row_sc * k_scale (mx) and of it plus the V scale exponent (ux).
PF_INL void pf_soft_max_f8(const __local__ PfTensors *ten, const __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc) {
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2;
  const int r = rw->r, c_q4 = rw->c_q4;
  const float row_sc = rw->row_sc;
  const float64 sent = (float64)PF_MASK_SENT;
  float64 mx0 = sent, mx1 = sent, ux0 = sent, ux1 = sent;
  int5 cs1 = {0, r, 0, 0, 0}, ck1 = {0, 0, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_q4; c += 128) {
    const float64 ks0 = v_f32_ld_tnsr_b(ck1, t1);
    const float64 vt0 = v_f32_abs_b(v_f32_ld_tnsr_b(ck1, t2)); ck1[0] += 64;
    const float64 ks1 = v_f32_ld_tnsr_b(ck1, t1);
    const float64 vt1 = v_f32_abs_b(v_f32_ld_tnsr_b(ck1, t2)); ck1[0] += 64;
    const float64 s0 = v_f32_max_b((v_f32_ld_tnsr_b(cs1, t0) * row_sc) * ks0,
                                   (float64)PF_NEG_INF_F32); cs1[0] += 64;
    const float64 s1 = v_f32_max_b((v_f32_ld_tnsr_b(cs1, t0) * row_sc) * ks1,
                                   (float64)PF_NEG_INF_F32); cs1[0] += 64;
    mx0 = v_f32_max_b(mx0, s0);
    mx1 = v_f32_max_b(mx1, s1);
    const int64 ec0   = (int64)(((uint64)vt0 + 0x007FFFFFu) >> 23u) - 127;
    const int64 ec1   = (int64)(((uint64)vt1 + 0x007FFFFFu) >> 23u) - 127;
    ux0 = v_f32_max_b(ux0, v_f32_sel_grt_f32_b(vt0, 1.17549435e-38f,
                                               s0 + v_convert_i32_to_f32_b(ec0, SW_RHNE), sent));
    ux1 = v_f32_max_b(ux1, v_f32_sel_grt_f32_b(vt1, 1.17549435e-38f,
                                               s1 + v_convert_i32_to_f32_b(ec1, SW_RHNE), sent));
  }
  acc->mx = v_f32_max_b(mx0, mx1);
  acc->ux = v_f32_max_b(ux0, ux1);
}

// cap * tanh(x) for x = s / cap: odd polynomial below |x| 0.625, else 1 - 2 / (1 + exp2(-2|x| log2 e)) with three
// Newton steps for the reciprocal and x's sign; a NaN x passes through.
PF_INL float64 pf_soft_tanh(float64 sx, uint64 xbits, uint64 xabs, float64 ax, float64 e_res, float cap_l2) {
  const float64 u = ax * ax;
  float64 p = 2.298947191e-03f;
  p = v_f32_mac_b(p, u, -8.350013755e-03f, 0);
  p = v_f32_mac_b(p, u, 2.177099697e-02f, 0);
  p = v_f32_mac_b(p, u, -5.395955220e-02f, 0);
  p = v_f32_mac_b(p, u, 1.333330572e-01f, 0);
  p = v_f32_mac_b(p, u, -3.333333433e-01f, 0);
  const float64 t_small = v_f32_mac_b(ax * u, p, ax, 0);
  const float64 d = 1.0f + e_res;
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)d);
  #pragma clang loop unroll(disable)
  for (int ni = 0; ni < 3; ++ni) y = v_f32_mac_b(y, 1.0f - d * y, y, 0);
  const float64 mag = v_f32_sel_less_f32_b(ax, 0.625f, t_small, 1.0f - (2.0f * e_res) * y);
  const float64 tr = (float64)((xbits & 0x80000000u) | (uint64)mag);
  return (float64)cap_l2 * v_f32_sel_grt_u32_b(xabs, 0x7F800000u, sx, tr);
}

// The score's exp2 steps: with the softcap the first feeds tanh (s becomes cap * tanh(s / cap)); in pass 1 the
// last gives e = exp2(s - m).
PF_INL void pf_soft_cap_exp(const __local__ PfSoftCfg *sc, const __local__ PfSoftAcc *acc, int pass, float64 zf,
                            __local__ PfScore *so) {
  const int use_scap = sc->use_scap;
  const float inv_cl2 = sc->inv_cl2, cap_l2 = sc->cap_l2;
  const float64 neg_m = acc->neg_m;
  float64 sv = so->sv, e_res = so->e_res;
  const int n_exp = use_scap + pass;
  #pragma clang loop unroll(disable)
  for (int ek = 0; ek < n_exp; ++ek) {
    const int do_th = (use_scap && ek == 0) ? 1 : 0;
    const float64 sx = sv * (float64)inv_cl2;
    const uint64 xbits = (uint64)sx;
    const uint64 xabs = xbits & 0x7FFFFFFFu;
    const float64 ax = (float64)xabs;
    const float64 sc_cl = v_f32_max_b(sv, (float64)PF_NEG_INF_F32);
    const float64 ex_arg = do_th ? (ax * (float64)PF_NEG_2LOG2E_F32) : (sc_cl + neg_m);
    e_res = pf_vexp2_one(ex_arg, zf);
    if (do_th) sv = pf_soft_tanh(sx, xbits, xabs, ax, e_res, cap_l2);
  }
  so->sv = sv;
  so->e_res = e_res;
}

// Pass 0: the masked score into the row max (mx) and, with V scales, score + V exponent into ux.
PF_INL void pf_soft_col_max(tensor t2, const __local__ PfSoftCfg *sc, __local__ PfSoftAcc *acc, uint64 ok,
                            float64 sv, int c) {
  const float64 sent = (float64)PF_MASK_SENT;
  const float64 sc_cl = v_f32_max_b(sv, (float64)PF_NEG_INF_F32);
  const float64 svm = v_f32_sel_eq_u32_b(ok, 1u, sc_cl, sent);
  acc->mx = v_f32_max_b(acc->mx, svm);
  if (sc->use_vs) {
    const float64 vt = v_f32_abs_b(v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2));
    const int64 ec   = (int64)(((uint64)vt + 0x007FFFFFu) >> 23u) - 127;
    const uint64 vok = ok & v_u32_sel_grt_f32_b(vt, 1.17549435e-38f, 1u, 0u);
    acc->ux = v_f32_max_b(acc->ux, v_f32_sel_eq_u32_b(vok, 1u, svm + v_convert_i32_to_f32_b(ec, SW_RHNE), sent));
  }
}

// Pass 1: the masked exp2 into the sum sm; P = e (FP8: times V scale and inv_p, or times inv_p).
PF_INL float64 pf_soft_col_exp(tensor t2, const __local__ PfSoftCfg *sc, __local__ PfSoftAcc *acc, uint64 ok,
                               float64 e_res, float64 zf, int c) {
  const float64 inv_p = acc->inv_p;
  float64 ev = v_f32_sel_eq_u32_b(ok, 1u, e_res, zf);
  acc->sm = acc->sm + ev;
  if (sc->use_vs) ev = v_f32_sel_eq_u32_b(ok, 1u, (ev * v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, t2)) * inv_p, zf);
  else if (sc->p_fp8) ev = ev * inv_p;
  return ev;
}

// One 64-column tail vector: the scaled (k-scaled) score, softcapped when on; pass 0 folds it into the maxima,
// pass 1 returns its P value.
PF_INL float64 pf_soft_col(const __local__ PfTensors *ten, const __local__ PfLanes *lanes,
                           const __local__ PfSoftCfg *sc, const __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc,
                           int pass, int c) {
  const int r = rw->r, c_lo = rw->c_lo, c_val = rw->c_val;
  const float64 zf = lanes->zf;
  const int64 lid_i = lanes->lid_i;
  PfScore so;
  so.sv = v_f32_ld_tnsr_b((int5){c, r, 0, 0, 0}, ten->t0) * rw->row_sc;
  if (sc->use_ks) so.sv = so.sv * v_f32_ld_tnsr_b((int5){c, 0, 0, 0, 0}, ten->t1);
  so.e_res = zf;
  pf_soft_cap_exp(sc, acc, pass, zf, PF_REF(so));
  const uint64 ok = v_u32_sel_geq_i32_b(lid_i + c, c_lo, 1u, 0u) &
                    v_u32_sel_less_i32_b(lid_i + c, c_val, 1u, 0u);
  if (pass == 0) {
    pf_soft_col_max(ten->t2, sc, acc, ok, so.sv, c);
    return zf;
  }
  return pf_soft_col_exp(ten->t2, sc, acc, ok, so.e_res, zf, c);
}

// Pass 1 packing: two 64-column vectors make one BF16 store; FP8 keeps the first BF16 half and stores 256 columns.
PF_INL void pf_soft_pack(tensor t3, const __local__ PfSoftCfg *sc, int r, int c, float64 ev,
                         __local__ PfPack *pk) {
  if ((c & 64) == 0) {
    pk->e_prev = ev;
    return;
  }
  const bfloat128 bc = convert_float128_to_bfloat128((float128){pk->e_prev, ev}, SW_LINEAR | SW_RHNE);
  if (!sc->p_fp8) v_bf16_st_tnsr((int5){c - 64, r, 0, 0, 0}, t3, bc);
  else if ((c & 128) == 0) pk->b_prev = bc;
  else v_f8_st_tnsr((int5){c - 192, r, 0, 0, 0}, t3,
                    convert_bfloat256_to_minifloat256((bfloat256){pk->b_prev, bc},
                                                      SW_LINEAR | SW_RHNE | SW_CLIP_FP));
}

// Single shared horizontal max/sum reduction across pass 0 (mx, ux) and pass 1 (sm).
PF_INL void pf_soft_reduce(const __local__ PfLanes *lanes, const __local__ PfSoftCfg *sc, __local__ PfSoftAcc *acc,
                           int pass) {
  const uchar256 m_xor4 = lanes->m_xor4, m_xor2 = lanes->m_xor2, m_xor1 = lanes->m_xor1;
  const float64 sm = acc->sm, mx = acc->mx, ux = acc->ux;
  const int n_red = (pass == 0) ? (1 + sc->use_vs) : 1;
  acc->u_vec = (float64)PF_MASK_SENT;
  #pragma clang loop unroll(disable)
  for (int ri = 0; ri < n_red; ++ri) {
    const float64 rin = (pass != 0) ? sm : ((ri == 0) ? mx : ux);
    const float64 rv = pf_red(rin, pass, m_xor4, m_xor2, m_xor1);
    if (pass != 0) acc->lv = rv;
    else if (ri == 0) acc->m_vec = rv;
    else acc->u_vec = rv;
  }
}

// Row statistics after pass 0: -m, the P scale p_sc (FP8 1 / 128) and, with V scales, p_sc = 2^(k - 7) and
// inv_p = 2^(7 - k) with k = rhne(u - m + 0.51) clamped to [-118, 118] (rows with no live V: 1 and 0).
PF_INL void pf_soft_stats(const __local__ PfLanes *lanes, const __local__ PfSoftCfg *sc, __local__ PfSoftAcc *acc) {
  const float64 zf = lanes->zf, m_vec = acc->m_vec, u_vec = acc->u_vec;
  acc->neg_m = zf - m_vec;
  acc->p_sc = sc->p_fp8 ? (float64)(1.0f / 128.0f) : (float64)1.0f;
  if (sc->use_vs) {
    const uint64 uok = v_u32_sel_grt_f32_b(u_vec, (float64)PF_MASK_THRESH, 1u, 0u);
    const int64 kk   = v_i32_min_b(v_i32_max_b(v_convert_f32_to_i32_b((u_vec - m_vec) + 0.51f, SW_RHNE), -118), 118);
    acc->p_sc  = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(kk + 120, 23), (float64)1.0f);
    acc->inv_p = v_f32_sel_eq_u32_b(uok, 1u, (float64)v_i32_shl_b(134 - kk, 23), zf);
  }
}

// Exponent arguments d = max(s * row_sc - m, -126) of one quad, the next quad's scores (SW pipelined, while
// more), and the split d = n + f with n = rhne(d).
PF_INL void pf_quad_split(tensor t0, float row_sc, float64 neg_m, int more, __local__ PfQuadAcc *qa,
                          __local__ PfQuadCur *cur, __local__ PfQuad *f, __local__ PfQuadN *n) {
  const float64 d0 = v_f32_max_b(v_f32_mac_b(qa->s0, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
  const float64 d1 = v_f32_max_b(v_f32_mac_b(qa->s1, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
  const float64 d2 = v_f32_max_b(v_f32_mac_b(qa->s2, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
  const float64 d3 = v_f32_max_b(v_f32_mac_b(qa->s3, row_sc, neg_m, 0), PF_EXP2_CLAMP_F32);
  if (more) {
    int5 ci = cur->ci;
    qa->s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
    qa->s1 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
    qa->s2 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
    qa->s3 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
    cur->ci = ci;
  }
  const int64 n0 = v_convert_f32_to_i32_b(d0, SW_RHNE);
  const int64 n1 = v_convert_f32_to_i32_b(d1, SW_RHNE);
  const int64 n2 = v_convert_f32_to_i32_b(d2, SW_RHNE);
  const int64 n3 = v_convert_f32_to_i32_b(d3, SW_RHNE);
  f->v0 = d0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
  f->v1 = d1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
  f->v2 = d2 - v_convert_i32_to_f32_b(n2, SW_RHNE);
  f->v3 = d3 - v_convert_i32_to_f32_b(n3, SW_RHNE);
  n->n0 = n0;
  n->n1 = n1;
  n->n2 = n2;
  n->n3 = n3;
}

// 2^d = p * 2^n of one quad, then P2-5: flush x < -125.0f (`r < 2^-125`) to exact 0.0f matching tail/FP8
// (0 extra VRFs!); the four sums grow and the quad goes out as two BF16 stores.
PF_INL void pf_quad_store(tensor t3, float64 zf, const __local__ PfQuad *p, const __local__ PfQuadN *n,
                          __local__ PfQuadAcc *qa, __local__ PfQuadCur *cur) {
  const float64 r0 = (float64)v_i32_add_b((int64)p->v0, v_i32_shl_b(n->n0, 23));
  const float64 r1 = (float64)v_i32_add_b((int64)p->v1, v_i32_shl_b(n->n1, 23));
  const float64 r2 = (float64)v_i32_add_b((int64)p->v2, v_i32_shl_b(n->n2, 23));
  const float64 r3 = (float64)v_i32_add_b((int64)p->v3, v_i32_shl_b(n->n3, 23));
  const float64 e0 = v_f32_sel_less_f32_b(r0, PF_EXP2_FLOOR_F32, zf, r0);
  const float64 e1 = v_f32_sel_less_f32_b(r1, PF_EXP2_FLOOR_F32, zf, r1);
  const float64 e2 = v_f32_sel_less_f32_b(r2, PF_EXP2_FLOOR_F32, zf, r2);
  const float64 e3 = v_f32_sel_less_f32_b(r3, PF_EXP2_FLOOR_F32, zf, r3);
  qa->sm0 = qa->sm0 + e0; qa->sm1 = qa->sm1 + e1; qa->sm2 = qa->sm2 + e2; qa->sm3 = qa->sm3 + e3;
  int5 co = cur->co;
  v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  v_bf16_st_tnsr(co, t3, convert_float128_to_bfloat128((float128){e2, e3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
  cur->co = co;
}

// Dedicated zero-branch Deg-3 Estrin loop (live Card 5: 21.99 us = 1.36x!).
PF_INL void pf_quad_estrin(tensor t0, tensor t3, float row_sc, float64 neg_m, float64 zf, int nq,
                           __local__ PfQuadAcc *qa, __local__ PfQuadCur *cur) {
  const float64 v10 = (float64)1.0f;
  const float64 vc2 = (float64)PF_D3_C2;
  #pragma clang loop unroll(disable)
  for (int q = 0; q < nq; ++q) {
    PfQuad f, p;
    PfQuadN n;
    pf_quad_split(t0, row_sc, neg_m, q + 1 < nq, qa, cur, PF_REF(f), PF_REF(n));
    const float64 a0 = v_f32_mac_b(f.v0, PF_D3_C1, v10, 0);
    const float64 a1 = v_f32_mac_b(f.v1, PF_D3_C1, v10, 0);
    const float64 a2 = v_f32_mac_b(f.v2, PF_D3_C1, v10, 0);
    const float64 a3 = v_f32_mac_b(f.v3, PF_D3_C1, v10, 0);
    const float64 b0 = v_f32_mac_b(f.v0, PF_D3_C3, vc2, 0);
    const float64 b1 = v_f32_mac_b(f.v1, PF_D3_C3, vc2, 0);
    const float64 b2 = v_f32_mac_b(f.v2, PF_D3_C3, vc2, 0);
    const float64 b3 = v_f32_mac_b(f.v3, PF_D3_C3, vc2, 0);
    p.v0 = v_f32_mac_b(f.v0 * f.v0, b0, a0, 0);
    p.v1 = v_f32_mac_b(f.v1 * f.v1, b1, a1, 0);
    p.v2 = v_f32_mac_b(f.v2 * f.v2, b2, a2, 0);
    p.v3 = v_f32_mac_b(f.v3 * f.v3, b3, a3, 0);
    pf_quad_store(t3, zf, PF_REF(p), PF_REF(n), qa, cur);
  }
}

// Shared SW-pipelined Horner loop for exact Deg-5 (default, 0 ULP) and Deg-4 (1 ULP).
PF_INL void pf_quad_horner(tensor t0, tensor t3, float row_sc, float64 neg_m, float64 zf, int nq, int is_d4,
                           __local__ PfQuadAcc *qa, __local__ PfQuadCur *cur) {
  const float64 v10 = (float64)1.0f;
  const float64 vc4 = (float64)PF_E2_C4;
  const float64 vc3 = (float64)(is_d4 ? PF_D4_C3 : PF_E2_C3);
  const float64 vc2 = (float64)(is_d4 ? PF_D4_C2 : PF_E2_C2);
  const float64 vc1 = (float64)(is_d4 ? PF_D4_C1 : PF_E2_C1);
  #pragma clang loop unroll(disable)
  for (int q = 0; q < nq; ++q) {
    PfQuad f, p;
    PfQuadN n;
    pf_quad_split(t0, row_sc, neg_m, q + 1 < nq, qa, cur, PF_REF(f), PF_REF(n));
    if (is_d4) {
      p.v0 = v_f32_mac_b(f.v0, PF_D4_C4, vc3, 0);
      p.v1 = v_f32_mac_b(f.v1, PF_D4_C4, vc3, 0);
      p.v2 = v_f32_mac_b(f.v2, PF_D4_C4, vc3, 0);
      p.v3 = v_f32_mac_b(f.v3, PF_D4_C4, vc3, 0);
    } else {
      p.v0 = v_f32_mac_b(f.v0, PF_E2_C5, vc4, 0);
      p.v1 = v_f32_mac_b(f.v1, PF_E2_C5, vc4, 0);
      p.v2 = v_f32_mac_b(f.v2, PF_E2_C5, vc4, 0);
      p.v3 = v_f32_mac_b(f.v3, PF_E2_C5, vc4, 0);
      p.v0 = v_f32_mac_b(p.v0, f.v0, vc3, 0); p.v1 = v_f32_mac_b(p.v1, f.v1, vc3, 0);
      p.v2 = v_f32_mac_b(p.v2, f.v2, vc3, 0); p.v3 = v_f32_mac_b(p.v3, f.v3, vc3, 0);
    }
    p.v0 = v_f32_mac_b(p.v0, f.v0, vc2, 0); p.v1 = v_f32_mac_b(p.v1, f.v1, vc2, 0);
    p.v2 = v_f32_mac_b(p.v2, f.v2, vc2, 0); p.v3 = v_f32_mac_b(p.v3, f.v3, vc2, 0);
    p.v0 = v_f32_mac_b(p.v0, f.v0, vc1, 0); p.v1 = v_f32_mac_b(p.v1, f.v1, vc1, 0);
    p.v2 = v_f32_mac_b(p.v2, f.v2, vc1, 0); p.v3 = v_f32_mac_b(p.v3, f.v3, vc1, 0);
    p.v0 = v_f32_mac_b(p.v0, f.v0, v10, 0); p.v1 = v_f32_mac_b(p.v1, f.v1, v10, 0);
    p.v2 = v_f32_mac_b(p.v2, f.v2, v10, 0); p.v3 = v_f32_mac_b(p.v3, f.v3, v10, 0);
    pf_quad_store(t3, zf, PF_REF(p), PF_REF(n), qa, cur);
  }
}

// P6-13: SW-pipelined loads + incrementing int5 + explicit v_f32_mac_b (0-ULP deg-5 default,
// opt-in deg-4 via PF_FLAG_EXP2_DEG4 or deg-3 Estrin via PF_FLAG_EXP2_DEG3_ESTRIN).
PF_INL void pf_soft_exp_bf(const __local__ PfTensors *ten, int flags, float64 zf, const __local__ PfSoftRow *rw,
                           __local__ PfSoftAcc *acc) {
  const tensor t0 = ten->t0, t3 = ten->t3;
  const int r = rw->r, nq = rw->c_q4 >> 8;
  const float row_sc = rw->row_sc;
  const float64 neg_m = acc->neg_m;
  PfQuadAcc qa;
  PfQuadCur cur;
  int5 ci = {0, r, 0, 0, 0};
  qa.s0 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
  qa.s1 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
  qa.s2 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
  qa.s3 = v_f32_ld_tnsr_b(ci, t0); ci[0] += 64;
  qa.sm0 = zf; qa.sm1 = zf; qa.sm2 = zf; qa.sm3 = zf;
  cur.ci = ci;
  cur.co = (int5){0, r, 0, 0, 0};
  if (flags & PF_FLAG_EXP2_DEG3_ESTRIN) {
    pf_quad_estrin(t0, t3, row_sc, neg_m, zf, nq, PF_REF(qa), PF_REF(cur));
  } else {
    pf_quad_horner(t0, t3, row_sc, neg_m, zf, nq, (flags & PF_FLAG_EXP2_DEG4) ? 1 : 0, PF_REF(qa), PF_REF(cur));
  }
  acc->sm = (qa.sm0 + qa.sm1) + (qa.sm2 + qa.sm3);
}

// Pass 2, fast FP8 prefix: exp2(s * row_sc * k_scale - m) two vectors at a time, summed, times V scale and inv_p,
// then 256 columns to FP8_143 per store.
PF_INL void pf_soft_exp_f8(const __local__ PfTensors *ten, const __local__ PfLanes *lanes,
                           const __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc) {
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2, t3 = ten->t3;
  const int r = rw->r, c_q4 = rw->c_q4;
  const float row_sc = rw->row_sc;
  const float64 zf = lanes->zf, neg_m = acc->neg_m, inv_p = acc->inv_p;
  const bfloat128 zb = lanes->zb;
  const float64 vc4 = (float64)PF_E2_C4, vc3 = (float64)PF_E2_C3;
  const float64 vc2 = (float64)PF_E2_C2, vc1 = (float64)PF_E2_C1, v10 = (float64)1.0f;
  float64 sm0 = zf, sm1 = zf;
  #pragma clang loop unroll(disable)
  for (int c = 0; c < c_q4; c += 256) {
    bfloat128 b0 = zb, b1 = zb;
    #pragma clang loop unroll(disable)
    for (int h2 = 0; h2 < 2; ++h2) {
      const int cc = c + (h2 << 7);
      const float64 x0 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cc,      r, 0, 0, 0}, t0) * row_sc,
                                     v_f32_ld_tnsr_b((int5){cc,      0, 0, 0, 0}, t1), neg_m, 0);
      const float64 x1 = v_f32_mac_b(v_f32_ld_tnsr_b((int5){cc + 64, r, 0, 0, 0}, t0) * row_sc,
                                     v_f32_ld_tnsr_b((int5){cc + 64, 0, 0, 0, 0}, t1), neg_m, 0);
      float64 e0, e1;
      PF_EXP2_PAIR_FLUSH(x0, x1, e0, e1, vc4, vc3, vc2, vc1, v10, zf);
      sm0 = sm0 + e0; sm1 = sm1 + e1;
      e0 = (e0 * v_f32_ld_tnsr_b((int5){cc,      0, 0, 0, 0}, t2)) * inv_p;
      e1 = (e1 * v_f32_ld_tnsr_b((int5){cc + 64, 0, 0, 0, 0}, t2)) * inv_p;
      const bfloat128 bc = convert_float128_to_bfloat128((float128){e0, e1}, SW_LINEAR | SW_RHNE);
      if (h2 == 0) b0 = bc; else b1 = bc;
    }
    v_f8_st_tnsr((int5){c, r, 0, 0, 0}, t3,
                 convert_bfloat256_to_minifloat256((bfloat256){b0, b1},
                                                   SW_LINEAR | SW_RHNE | SW_CLIP_FP));
  }
  acc->sm = sm0 + sm1;
}

// Pass 2: Zero-branch vectorized prefix [0, c_q4) (tail runs in pass == 1 above); without one, the row's zero
// fill covers [0, c_p2).
PF_INL void pf_soft_exp(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, const __local__ PfLanes *lanes,
                        const __local__ PfSoftCfg *sc, __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc) {
  const int use_fast = rw->use_fast, c_q4 = rw->c_q4;
  if (use_fast && sc->fast_bf && c_q4 > 0) {
    pf_soft_exp_bf(ten, cfg->flags, lanes->zf, rw, acc);
  } else if (use_fast && sc->fast_f8 && c_q4 > 0) {
    pf_soft_exp_f8(ten, lanes, rw, acc);
  } else {
    rw->c_zpre = rw->c_p2;
  }
}

// Shared compact 1-way general/tail loop across Pass 0 (max) and Pass 1 (exp2 + pack), keeping fast BF16/FP8
// prefixes untouched and instantiating the tanh softcap exactly once; between the passes the row statistics
// and Pass 2. The tail loop stays inline here: a pass loop whose first block only calls helpers is small
// enough for SimplifyCFG to thread on the known pass values before inlining, which duplicates every pass.
PF_INL void pf_soft_passes(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                           const __local__ PfLanes *lanes, const __local__ PfSoftCfg *sc, __local__ PfSoftRow *rw,
                           __local__ PfSoftAcc *acc) {
  const int r = rw->r, c_lo = rw->c_lo, c_val = rw->c_val, align_msk = sc->align_msk, tile_len = cfg->tile_len;
  const float64 zf = lanes->zf;
  #pragma clang loop unroll(disable)
  for (int pass = 0; pass < 2; ++pass) {
    const int t_beg = (pass == 0) ? rw->c_q4 : rw->c_p2;
    const int t_end = (pass == 0) ? c_val : rw->c_vpad;
    PfPack pk;
    pk.e_prev = zf;
    pk.b_prev = lanes->zb;
    #pragma clang loop unroll(disable)
    for (int c = t_beg; c < t_end; c += 64) {
      float64 ev = zf;
      if (pass == 0 || (c < c_val && c + 64 > c_lo)) ev = pf_soft_col(ten, lanes, sc, rw, acc, pass, c);
      if (pass != 0) pf_soft_pack(ten->t3, sc, r, c, ev, PF_REF(pk));
    }
    pf_soft_reduce(lanes, sc, acc, pass);
    if (pass != 0) break;
    pf_soft_stats(lanes, sc, acc);
    pf_soft_exp(ten, cfg, lanes, sc, rw, acc);
    rw->c_vpad = s_i32_min(tile_len, (c_val + align_msk) & ~align_msk);
  }
}

// A non-empty row: Pass 1 (zero-branch vectorized max over the fast prefix [0, c_q4)), then the tail passes.
PF_INL void pf_soft_row(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, const __local__ PfLanes *lanes,
                        const __local__ PfSoftCfg *sc, __local__ PfSoftRow *rw, __local__ PfSoftAcc *acc) {
  const int use_scap = sc->use_scap, fast_bf = sc->fast_bf, fast_f8 = sc->fast_f8, p_fp8 = sc->p_fp8;
  const int r = rw->r, c_lo = rw->c_lo, c_val = rw->c_val;
  const float scale_log2e = cfg->scale_log2e;
  const float row_sc = sc->use_qs ? (scale_log2e * s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, ten->t5)))
                                  : scale_log2e;
  const int use_fast = (!use_scap && c_lo == 0 && (fast_bf || fast_f8)) ? 1 : 0;
  const int c_q4     = use_fast ? (c_val & ~255) : (c_lo & ~63);
  rw->row_sc   = row_sc;
  rw->use_fast = use_fast;
  rw->c_q4     = c_q4;
  acc->mx = (float64)PF_MASK_SENT;
  acc->ux = (float64)PF_MASK_SENT;
  if (use_fast && c_q4 > 0) {
    if (fast_bf) {
      pf_soft_max_bf(ten->t0, rw, acc);
    } else {
      pf_soft_max_f8(ten, rw, acc);
    }
  }
  acc->neg_m = lanes->zf;
  acc->inv_p = p_fp8 ? (float64)128.0f : (float64)1.0f;
  acc->sm    = lanes->zf;
  rw->c_p2   = use_fast ? c_q4 : (c_lo & ~sc->align_msk);
  pf_soft_passes(ten, cfg, lanes, sc, rw, acc);
}

// Zero fill of the row's dead columns: the prefix [0, c_zpre) and the padded tail [c_vpad, tile_len).
PF_INL void pf_soft_pad(tensor t3, const __local__ PfLanes *lanes, const __local__ PfSoftCfg *sc,
                        const __local__ PfSoftRow *rw, int tile_len) {
  const int p_fp8 = sc->p_fp8, r = rw->r, c_zpre = rw->c_zpre, c_vpad = rw->c_vpad;
  const bfloat128 zb = lanes->zb;
  const minifloat256 zf8 = lanes->zf8;
  #pragma clang loop unroll(disable)
  for (int zs = 0; zs < 2; ++zs) {
    const int zbeg = (zs == 0) ? 0 : c_vpad;
    const int zend = (zs == 0) ? c_zpre : tile_len;
    #pragma clang loop unroll(disable)
    for (int cz = zbeg; cz < zend; cz += 128) {
      if (!p_fp8) v_bf16_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zb);
      else if ((cz & 128) == 0) v_f8_st_tnsr((int5){cz, r, 0, 0, 0}, t3, zf8);
    }
  }
}

// The row's ml_tile entry: lanes 0 to 3 hold m, l, p_scale and the non-empty flag.
PF_INL void pf_soft_ml(tensor t4, const __local__ PfLanes *lanes, const __local__ PfSoftAcc *acc, int row_nonempty,
                       int r) {
  const uint64 lid = lanes->lid;
  float64 ml = v_f32_sel_eq_u32_b(lid, 0u, acc->m_vec, acc->lv);
  ml = v_f32_sel_eq_u32_b(lid, 2u, acc->p_sc, ml);
  ml = v_f32_sel_eq_u32_b(lid, 3u, row_nonempty ? (float64)1.0f : lanes->zf, ml);
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, t4, ml, 3, 0, 0);
}

// Mode 2 rows: each row's live columns (GQA row walk), its softmax when non-empty, zero fill and ml_tile entry.
PF_INL void pf_softmax(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, const __local__ PfLanes *lanes) {
  PfSoftCfg sc;
  if (pf_soft_cfg(ten, cfg, PF_REF(sc)) != 0) return;
  const int r_en = sc.r_en, qpk = cfg->qpk, tile_len = cfg->tile_len, hint_unm = sc.hint_unm;
  int ql_cur = cfg->ql_init, qr_cur = cfg->qrem_init;
  #pragma clang loop unroll(disable)
  for (int r = cfg->r_beg; r < r_en; ++r) {
    PfSoftRow rw;
    rw.r = r;
    rw.c_lo = 0;
    rw.c_val = tile_len;
    rw.c_vpad = 0;
    rw.c_zpre = 0;
    const int ql_r = ql_cur;
    if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
    if (!hint_unm) pf_soft_cols(cfg, PF_REF(sc), ql_r, PF_REF(rw));
    PfSoftAcc acc;
    acc.m_vec = (float64)PF_NEG_INF_F32;
    acc.p_sc  = (float64)1.0f;
    acc.lv    = lanes->zf;
    const int row_nonempty = (rw.c_lo < rw.c_val) ? 1 : 0;
    if (row_nonempty) pf_soft_row(ten, cfg, lanes, PF_REF(sc), PF_REF(rw), PF_REF(acc));
    pf_soft_pad(ten->t3, lanes, PF_REF(sc), PF_REF(rw), tile_len);
    pf_soft_ml(ten->t4, lanes, PF_REF(acc), row_nonempty, r);
  }
}

#endif

// ---------------------------------------------------------------------------
// Mode 3: merge_finalize (zero-branch 4-vec unrolled steady-state + finalize)
// ---------------------------------------------------------------------------
// SRF modes, shapes and the row range of a merge launch.
typedef struct {
  int rst_acc, fin_bf, unswz, wr_ml, eff_tq, n_tiles, r_en;
} PfMergeCfg;

// One row: the running (mo, lo), the tile partial (mt, lt, ps), the merged max mn and sum ln, the weights of
// the running (ao) and tile (an) accumulators, and the FINALIZE output coordinates (c1, c2).
typedef struct {
  int r, q_tok, h, nan_row, c1, c2;
  float mo, lo, mt, lt, ps, mn, ln, ao, an;
} PfMergeRow;

// Shape checks and SRF modes of a merge launch; returns the failed check count, 0 = run.
PF_INL int pf_merge_cfg(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, __local__ PfMergeCfg *mc) {
  const tensor t0 = ten->t0, t1 = ten->t1, t2 = ten->t2, t3 = ten->t3, t4 = ten->t4, t5 = ten->t5;
  const int flags = cfg->flags, head_maj = cfg->head_maj, kv_h = cfg->kv_h, t_q = cfg->t_q;
  const int d_head  = PF_DIM(t0, 0);
  const int m_rows  = PF_DIM(t0, 1);
  const int rst_acc = (flags & PF_FLAG_RESET_ACC) ? 1 : 0;
  const int fin_bf  = (flags & PF_FLAG_FINALIZE) ? 1 : 0;
  const int wr_ml   = (fin_bf && (flags & PF_FLAG_WRITE_ML)) ? 1 : 0;
  int bad3 = (int)(d_head != 256 && d_head != 512) + (int)(m_rows <= 0) +
             (int)(PF_DIM(t1, 0) < 4) + (int)(PF_DIM(t1, 1) < m_rows);
  if (!(rst_acc && fin_bf)) {
    bad3 += (int)(PF_DIM(t2, 0) < d_head) + (int)(PF_DIM(t2, 1) < m_rows) +
            (int)(PF_DIM(t3, 0) < 2) + (int)(PF_DIM(t3, 1) < m_rows);
  }
  const int hq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 2) : PF_DIM(t4, 1)) : 0;
  const int tq_dim = fin_bf ? (head_maj ? PF_DIM(t4, 1) : PF_DIM(t4, 2)) : 0;
  if (fin_bf) bad3 += (int)(PF_DIM(t4, 0) < d_head) + (int)(kv_h < 0) + (int)((kv_h + 1) * cfg->qpk > hq_dim);
  if (wr_ml) {
    const int m_d1 = PF_DIM(t5, 1), m_d2 = PF_DIM(t5, 2);
    bad3 += (int)(PF_DIM(t5, 0) < 2) + (head_maj ? ((int)(m_d1 < tq_dim) + (int)(m_d2 < hq_dim))
                                                 : ((int)(m_d1 < hq_dim) + (int)(m_d2 < tq_dim)));
  }
#ifdef PF_ATTN_SINK
  if (fin_bf && (flags & PF_FLAG_SINK)) bad3 += (int)(PF_DIM(ten->t6, 0) < hq_dim);
#endif
  mc->rst_acc = rst_acc;
  mc->fin_bf  = fin_bf;
  mc->unswz   = (fin_bf && d_head == 256 && (flags & PF_FLAG_SWZ)) ? 1 : 0;
  mc->wr_ml   = wr_ml;
  mc->eff_tq  = fin_bf ? s_i32_min(t_q, tq_dim) : t_q;
  mc->n_tiles = d_head >> 8;
  mc->r_en    = s_i32_min(cfg->end[0], m_rows);
  return bad3;
}

// The row's running (m, l) (none after RESET_ACC) and tile partial (m, l, p_scale); a NaN anywhere marks the row.
PF_INL void pf_merge_load(const __local__ PfTensors *ten, int rst_acc, __local__ PfMergeRow *mr) {
  const tensor t1 = ten->t1, t3 = ten->t3;
  const int r = mr->r;
  const float mo = rst_acc ? PF_NEG_INF_F32 : s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t3));
  const float lo = rst_acc ? 0.0f           : s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t3));
  const float mt = s_f32_ld_g(gen_addr((int5){0, r, 0, 0, 0}, t1));
  const float lt = s_f32_ld_g(gen_addr((int5){1, r, 0, 0, 0}, t1));
  const float ps = s_f32_ld_g(gen_addr((int5){2, r, 0, 0, 0}, t1));
  mr->mo = mo;
  mr->lo = lo;
  mr->mt = mt;
  mr->lt = lt;
  mr->ps = ps;
  mr->nan_row = ((int)(mo != mo) + (int)(lo != lo) + (int)(mt != mt) +
                 (int)(lt != lt) + (int)(ps != ps)) != 0 ? 1 : 0;
}

// The merged max mn and sum ln, and the weights ao (running) and an (tile); a NaN row carries the NaN.
PF_INL void pf_merge_weights(__local__ PfMergeRow *mr) {
  const float mo = mr->mo, lo = mr->lo, mt = mr->mt, lt = mr->lt, ps = mr->ps;
  float mn = PF_NEG_INF_F32, ln = 0.0f, ao = 0.0f, an = 0.0f;
  if (mr->nan_row) {
    mn = mo + lo + mt + lt + ps;
    ln = mn;
  } else if (lo > 0.0f && lt > 0.0f) {
    const int gt = (mt > mo) ? 1 : 0;
    mn = gt ? mt : mo;
    const float e = (mt == mo) ? 1.0f : pf_sexp2_neg(gt ? (mo - mt) : (mt - mo));
    ao = gt ? e : 1.0f;
    an = gt ? 1.0f : e;
    ln = lo * ao + lt * an;
  } else if (lo > 0.0f) {
    mn = mo; ln = lo; ao = 1.0f;
  } else if (lt > 0.0f) {
    mn = mt; ln = lt; an = 1.0f;
  }
  mr->mn = mn;
  mr->ln = ln;
  mr->ao = ao;
  mr->an = an;
}

// Fast steady-state branch-free 4-vector unrolled SRAM accumulate (90%+ of calls!): acc = acc * ao + tile *
// (an * ps), then the row's (m, l).
PF_INL void pf_merge_steady(const __local__ PfTensors *ten, const __local__ PfLanes *lanes, int n_tiles,
                            const __local__ PfMergeRow *mr) {
  const tensor t0 = ten->t0, t2 = ten->t2;
  const uint64 lid = lanes->lid;
  const int r = mr->r;
  const float ao = mr->ao, mn = mr->mn, ln = mr->ln;
  const float van_s = mr->an * mr->ps;
  int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(b0, van_s, a0 * ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(b1, van_s, a1 * ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(b2, van_s, a2 * ao, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(b3, van_s, a3 * ao, 0)); cs[0] += 64;
  }
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3,
                        v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln), 1, 0, 0);
}

// Fast 4-vector unrolled first-tile reset accumulate (tile_kind == 1: lo == 0, lt > 0, !fin_bf):
// preserves exact `v_f32_mac_b(van, t0, zf, 0)` matching `pf_merge_col` bit-for-bit.
PF_INL void pf_merge_rst_steady(const __local__ PfTensors *ten, const __local__ PfLanes *lanes, int n_tiles,
                                const __local__ PfMergeRow *mr) {
  const tensor t0 = ten->t0, t2 = ten->t2;
  const uint64 lid = lanes->lid;
  const float64 zf = lanes->zf;
  const int r = mr->r;
  const float mn = mr->mn, ln = mr->ln;
  const float64 van = (float64)(mr->an * mr->ps);
  int5 cl = {0, r, 0, 0, 0}, cs = {0, r, 0, 0, 0};
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(van, b0, zf, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(van, b1, zf, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(van, b2, zf, 0)); cs[0] += 64;
    v_f32_st_tnsr(cs, t2, v_f32_mac_b(van, b3, zf, 0)); cs[0] += 64;
  }
  v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3,
                        v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln), 1, 0, 0);
}

// Fast 4-vector unrolled finalize path (tile_kind == 0 or 3: fin_bf && !unswz && !nan_row && lt > 0):
// preserves exact `a * vao`, `v_f32_mac_b(van, b, q, 0)`, and sink / inv_ls math bit-for-bit.
PF_INL void pf_merge_fin_steady(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                                const __local__ PfLanes *lanes, const __local__ PfMergeCfg *mc,
                                const __local__ PfMergeRow *mr) {
  const tensor t0 = ten->t0, t2 = ten->t2, t4 = ten->t4;
  const int n_tiles = mc->n_tiles, head_maj = cfg->head_maj;
  const int r = mr->r, q_tok = mr->q_tok, h = mr->h;
  const float mn = mr->mn, ao = mr->ao, an = mr->an, ps = mr->ps, lo = mr->lo;
  const float64 zf = lanes->zf;
  const uint64 lid = lanes->lid;
  float ln = mr->ln;
#ifdef PF_ATTN_SINK
  if ((cfg->flags & PF_FLAG_SINK) && ln > 0.0f) {
    ln += pf_sexp2_sink(s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, ten->t6)) * PF_LOG2E_F32 - mn);
  }
#endif
  const float inv_ls = pf_srcp(ln);
  const float64 vao  = (float64)(ao * inv_ls);
  const float64 van  = (float64)(an * ps * inv_ls);
  const int c1 = head_maj ? q_tok : h;
  const int c2 = head_maj ? h : q_tok;
  int5 cl = {0, r, 0, 0, 0};
  int5 co = {0, c1, c2, 0, 0};
  if (lo > 0.0f) {
    #pragma clang loop unroll(disable)
    for (int ti = 0; ti < n_tiles; ++ti) {
      const float64 a0 = v_f32_ld_tnsr_b(cl, t2); const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 a1 = v_f32_ld_tnsr_b(cl, t2); const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 a2 = v_f32_ld_tnsr_b(cl, t2); const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 a3 = v_f32_ld_tnsr_b(cl, t2); const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 q0 = v_f32_mac_b(van, b0, a0 * vao, 0);
      const float64 q1 = v_f32_mac_b(van, b1, a1 * vao, 0);
      const float64 q2 = v_f32_mac_b(van, b2, a2 * vao, 0);
      const float64 q3 = v_f32_mac_b(van, b3, a3 * vao, 0);
      v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
      v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q2, q3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
    }
  } else {
    #pragma clang loop unroll(disable)
    for (int ti = 0; ti < n_tiles; ++ti) {
      const float64 b0 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 b1 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 b2 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 b3 = v_f32_ld_tnsr_b(cl, t0); cl[0] += 64;
      const float64 q0 = v_f32_mac_b(van, b0, zf, 0);
      const float64 q1 = v_f32_mac_b(van, b1, zf, 0);
      const float64 q2 = v_f32_mac_b(van, b2, zf, 0);
      const float64 q3 = v_f32_mac_b(van, b3, zf, 0);
      v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q0, q1}, SW_LINEAR | SW_RHNE)); co[0] += 128;
      v_bf16_st_tnsr(co, t4, convert_float128_to_bfloat128((float128){q2, q3}, SW_LINEAR | SW_RHNE)); co[0] += 128;
    }
  }
  if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * 0.6931471805599453f), (float64)ln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// One merged 64-column vector: acc * vao + tile * van, or the NaN of a NaN row.
PF_INL float64 pf_merge_col(const __local__ PfTensors *ten, const __local__ PfMergeRow *mr, float64 zf,
                            float64 vao, float64 van, int cq) {
  const int r = mr->r, nan_row = mr->nan_row;
  const float lo = mr->lo, lt = mr->lt, mn = mr->mn;
  float64 vq = nan_row ? (float64)mn : zf;
  if (!nan_row && lo > 0.0f) {
    vq = v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, ten->t2) * vao;
  }
  if (!nan_row && lt > 0.0f) {
    vq = v_f32_mac_b(van, v_f32_ld_tnsr_b((int5){cq, r, 0, 0, 0}, ten->t0), vq, 0);
  }
  return vq;
}

// One 256-column tile of a general row: merged vectors back to the FP32 accumulator, or with FINALIZE as BF16
// (un-swizzled for the SWZ D=256 layout) into O_out.
PF_INL void pf_merge_tile(const __local__ PfTensors *ten, const __local__ PfLanes *lanes,
                          const __local__ PfMergeCfg *mc, const __local__ PfMergeRow *mr, float64 vao,
                          float64 van, int ti) {
  const tensor t2 = ten->t2, t4 = ten->t4;
  const int fin_bf = mc->fin_bf, unswz = mc->unswz, r = mr->r, c1 = mr->c1, c2 = mr->c2;
  const float64 zf = lanes->zf;
  const int col = ti << 8;
  bfloat128 b0 = lanes->zb, b1 = lanes->zb;
  #pragma clang loop unroll(disable)
  for (int p = 0; p < 2; ++p) {
    const int cc = col + (p << 7);
    float64 v0 = zf, v1 = zf;
    #pragma clang loop unroll(disable)
    for (int q = 0; q < 2; ++q) {
      const int cq = cc + (q << 6);
      const float64 vq = pf_merge_col(ten, mr, zf, vao, van, cq);
      if (!fin_bf) {
        v_f32_st_tnsr((int5){cq, r, 0, 0, 0}, t2, vq);
      } else if (q == 0) {
        v0 = vq;
      } else {
        v1 = vq;
      }
    }
    if (fin_bf) {
      const bfloat128 bc = convert_float128_to_bfloat128((float128){v0, v1}, SW_LINEAR | SW_RHNE);
      if (p == 0) b0 = bc; else b1 = bc;
    }
  }
  if (fin_bf) {
    if (unswz) {
      const float128 e0 = v_convert_bf16_to_f32_all_b(b0);
      const float128 e1 = v_convert_bf16_to_f32_all_b(b1);
      b0 = convert_float128_to_bfloat128((float128){e0.v1, e1.v1}, SW_LINEAR | SW_RHNE);
      b1 = convert_float128_to_bfloat128((float128){e0.v2, e1.v2}, SW_LINEAR | SW_RHNE);
    }
    v_bf16_st_tnsr((int5){col,       c1, c2, 0, 0}, t4, b0);
    v_bf16_st_tnsr((int5){col + 128, c1, c2, 0, 0}, t4, b1);
  }
}

// A general row (NaN, a single live partial, or FINALIZE): the sink term (sink variant, once, at FINALIZE),
// 1 / l when finalizing, every tile, then (m, l) back to the accumulator or with WRITE_ML (m ln 2, l) out.
PF_INL void pf_merge_general(const __local__ PfTensors *ten, const __local__ PfCfg *cfg,
                             const __local__ PfLanes *lanes, const __local__ PfMergeCfg *mc,
                             __local__ PfMergeRow *mr) {
  const int fin_bf = mc->fin_bf, n_tiles = mc->n_tiles, head_maj = cfg->head_maj;
  const int r = mr->r, q_tok = mr->q_tok, h = mr->h;
  const float mn = mr->mn, ao = mr->ao, an = mr->an, ps = mr->ps;
  const uint64 lid = lanes->lid;
  float ln = mr->ln;
#ifdef PF_ATTN_SINK
  if (fin_bf && (cfg->flags & PF_FLAG_SINK) && !mr->nan_row && ln > 0.0f) {
    ln += pf_sexp2_sink(s_f32_ld_g(gen_addr((int5){h, 0, 0, 0, 0}, ten->t6)) * PF_LOG2E_F32 - mn);
  }
#endif
  const float inv_ls = fin_bf ? pf_srcp(ln) : 1.0f;
  const float64 vao  = (float64)(ao * inv_ls);
  const float64 van  = (float64)(an * ps * inv_ls);
  const int c1 = head_maj ? q_tok : h;
  const int c2 = head_maj ? h : q_tok;
  mr->c1 = c1;
  mr->c2 = c2;
  #pragma clang loop unroll(disable)
  for (int ti = 0; ti < n_tiles; ++ti) {
    pf_merge_tile(ten, lanes, mc, mr, vao, van, ti);
  }
  if (!fin_bf) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)mn, (float64)ln);
    v_f32_st_tnsr_partial((int5){0, r, 0, 0, 0}, ten->t3, ml, 1, 0, 0);
  } else if (mc->wr_ml) {
    const float64 ml = v_f32_sel_eq_u32_b(lid, 0u, (float64)(mn * 0.6931471805599453f), (float64)ln);
    v_f32_st_tnsr_partial((int5){0, c1, c2, 0, 0}, ten->t5, ml, 1, 0, 0);
  }
}

// Mode 3 rows (GQA row walk): skip rows past the query range and rows with nothing to merge, then the steady
// state or the general merge.
PF_INL void pf_merge(const __local__ PfTensors *ten, const __local__ PfCfg *cfg, const __local__ PfLanes *lanes) {
  PfMergeCfg mc;
  if (pf_merge_cfg(ten, cfg, PF_REF(mc)) != 0) return;
  const int fin_bf = mc.fin_bf, rst_acc = mc.rst_acc, eff_tq = mc.eff_tq, r_en = mc.r_en;
  const int q_start = cfg->q_start, kv_h = cfg->kv_h, qpk = cfg->qpk;
  int ql_cur = cfg->ql_init, qr_cur = cfg->qrem_init;
  #pragma clang loop unroll(disable)
  for (int r = cfg->r_beg; r < r_en; ++r) {
    PfMergeRow mr;
    mr.r = r;
    mr.q_tok = 0;
    mr.h = 0;
    if (fin_bf) {
      mr.q_tok = q_start + ql_cur;
      mr.h     = kv_h * qpk + qr_cur;
    }
    if (++qr_cur == qpk) { qr_cur = 0; ++ql_cur; }
    if (fin_bf && (mr.q_tok < 0 || mr.q_tok >= eff_tq)) continue;
    pf_merge_load(ten, rst_acc, PF_REF(mr));
    if (!mr.nan_row && mr.lt <= 0.0f && !rst_acc && !fin_bf) continue;
    pf_merge_weights(PF_REF(mr));
    if (!mr.nan_row && !fin_bf && mr.lt > 0.0f) {
      if (mr.lo > 0.0f) {
        pf_merge_steady(ten, lanes, mc.n_tiles, PF_REF(mr));
      } else {
        pf_merge_rst_steady(ten, lanes, mc.n_tiles, PF_REF(mr));
      }
      continue;
    }
    if (!mr.nan_row && fin_bf && !mc.unswz && mr.lt > 0.0f) {
      pf_merge_fin_steady(ten, cfg, lanes, PF_REF(mc), PF_REF(mr));
      continue;
    }
    pf_merge_general(ten, cfg, lanes, PF_REF(mc), PF_REF(mr));
  }
}

void main(tensor t0, tensor t1, tensor t2, tensor t3,
          tensor t4, tensor t5, tensor t6, tensor t7,
          int mode, int flags, float scale_log2e,
          int tile_len, int q_per_kv, int q_start, int k_start,
          int t_q, int t_kv, int q_offset, int kv_h, int window_size,
          float softcap) {
  const PfTensors ten = {t0, t1, t2, t3, t4, t5, t6, t7};
  PfCfg cfg;
  cfg.flags = flags;
  cfg.tile_len = tile_len;
  cfg.q_start = q_start;
  cfg.k_start = k_start;
  cfg.t_q = t_q;
  cfg.t_kv = t_kv;
  cfg.q_offset = q_offset;
  cfg.kv_h = kv_h;
  cfg.window_size = window_size;
  cfg.scale_log2e = scale_log2e;
  cfg.softcap = softcap;
  pf_read_box(PF_REF(cfg), q_per_kv);
  PfLanes lanes;
  pf_read_lanes(PF_REF(lanes));
#ifndef PF_ATTN_SINK
  if (mode == 0 || mode == 1) {
    pf_stage(PF_REF(ten), PF_REF(cfg), PF_REF(lanes), mode);
    return;
  }
  if (mode == 2) {
    pf_softmax(PF_REF(ten), PF_REF(cfg), PF_REF(lanes));
    return;
  }
#endif
  // The sink variant is the mode 3 merge_finalize kernel only (the base kernel runs modes 0 to 2); any other
  // mode writes nothing. Keeps the variant far under the 64 KiB I-cache gate.
  if (mode == 3) {
    pf_merge(PF_REF(ten), PF_REF(cfg), PF_REF(lanes));
  }
}
