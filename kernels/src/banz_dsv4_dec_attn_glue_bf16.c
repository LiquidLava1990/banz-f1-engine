// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Compact Dual-Mode MLA Decode Attention Glue Kernel (`banz_dsv4_dec_attn_glue_bf16.c`).
//
// Pure-VPU, zero-LUT, zero-.rodata, zero-spill (< 32 KiB .text, 15 KiB VLM -> small_vlm = 1 safe)
// fused attention pre-processing kernel for unbroken-chain SCAL decode (`R <= 96`, `b=6..96`):
//
//   Mode 0 (`qkv_a` dq + `q_norm_fp8` + `kv_norm_rope_fq_win_scatter`):
//     - Dequantizes `mla_qkv_a_proj` FP8 MME output (`[1792, R]`) in exact `banz-f1` linear order:
//       `bf16_rhne((fp32(raw[c, r]) * col_scale[c]) * row_scale[r])` (bypassable via `flags & 64`).
//     - On `q_lat` (`[0 .. D_q)`, `D_q = 1280`): applies exact IEEE-RN RMSNorm, optional block-32
//       E4M3FN UE8M0 fake-quant (`flags & 1`), and dynamic per-row `FP8_143` quantization
//       (`row_scale = max(amax, 1e-30f) / 240.0f`, round-to-odd BF16 -> RHNE FP8_143 `<= 240.0f`).
//     - On `kv_lat` (`[D_q .. D_q + 512)`): applies exact IEEE-RN RMSNorm, tail-64 RoPE
//       (`banz-f1` `[128, max_pos]` cos/sin table), block-32 E4M3FN UE8M0 fake-quant (bypassable
//       via `flags & 32`), and scatters directly into the layer's sliding-window KV ring (`pos % ring`,
//       supporting both 4D `[512, ring, 1, N_slots]` and 3D `[512, ring, N_slots]`) plus optional
//       linear output `t_kv_lin` (`flags & 16`) in ONE 24-TPC launch.
//     - Optional `flags & 4` (`split_qkv`) maps grid dim 0 `[0, 2*R)` to even=Q, odd=KV for 2x TPC
//       parallelism at small decode batch sizes (`b=6` -> 12 active TPCs).
//
//   Mode 1 (`q_b` dq + `Q_RoPE`, 16-head parallel):
//     - Dequantizes `mla_q_b_proj` FP8 MME output (`[H*512, R]`, `H=16 -> 8192`) using linear
//       `row_scale[r]` and `col_scale[c]` and applies tail-64 RoPE directly into SRAM/HBM
//       `[512, H, R]` (3D) or `[H*512, R]` (2D) in ONE 24-TPC launch.
//     - Head-major outer loop loads each head's 8 `col_scale` F32 vectors ONCE into VRF registers
//       and reuses them across all rows in the TPC box.
//
// Tensor Bindings (13 tensors, dim 0 fastest):
//   0  t_raw        M0: BF16 [D_q + 512, R] (1792, R)      | M1: BF16 [H*512, R] (8192, R)
//   1  t_row_scale  M0: FP32 [R]                           | M1: FP32 [R]
//   2  t_col_scale  M0: FP32 [D_q + 512] (linear)          | M1: FP32 [H*512] (linear)
//   3  t_q_norm_w   M0: BF16 [D_q] (1280)                  | M1: unused
//   4  t_kv_norm_w  M0: BF16 [512]                         | M1: unused
//   5  t_out0       M0: FP8_143 [D_q, R] (q_lat FP8)       | M1: BF16 [512, H, R] or [H*512, R]
//   6  t_out1       M0: FP32 [R] (q_lat row_scale)         | M1: unused
//   7  t_win_kv     M0: BF16 [512, ring, 1, N] or [512,ring,N] | M1: unused
//   8  t_rope_pos   M0: I32  [R] (RoPE position)           | M1: I32  [R]
//   9  t_kv_pos     M0: I32  [R] (KV ring pos; may alias T8)| M1: unused
//  10  t_row_slots  M0: I32  [R] (KV chat slot per row)    | M1: unused
//  11  t_rope_tab   M0: FP32 [128, max_pos] (64cos, 64sin) | M1: FP32 [128, max_pos]
//  12  t_kv_lin     M0: BF16 [512, R] (only if flags & 16) | M1: unused
//
// Scalar SRFs (4):
//   SRF 0 (mode):     int    0 = qkv_a dq+q_norm_fp8+kv_norm_rope_win_scatter, 1 = q_b dq+Q_RoPE
//   SRF 1 (eps):      float  RMSNorm epsilon (e.g. 1e-6f or 1e-20f)
//   SRF 2 (rope_dim): int    RoPE tail dims (<= 0 defaults to 64; clamped to [0, 128])
//   SRF 3 (flags):    int    bit 0: apply block-32 E4M3 fake-quant on q_lat before FP8_143
//                            bit 1: inverse RoPE (negate sin)
//                            bit 2: Mode 0 split Q/KV across grid dim 0 = 2*R (even=Q, odd=KV)
//                            bit 3: Mode 0 skip KV ring scatter
//                            bit 4: Mode 0 also write linear KV to T12 t_kv_lin [512, R]
//                            bit 5: Mode 0 skip block-32 E4M3 fake-quant on KV
//                            bit 6: skip post-MME FP8 dequant (inputs already rescaled BF16)
//
// Grid Geometry:
//   Mode 0: dim 0 = item in [0, R) (or [0, 2*R) if flags & 4); box_size = {ceil(items / 24), 1, 1}.
//   Mode 1: dim 0 = item in [0, H*R) (head-major); box_size = {ceil((H*R) / 24), 1, 1}.

#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

#define DAG_FP8_MAX       240.0f
#define DAG_INV_FP8_MAX   (1.0f / 240.0f)
#define DAG_AMAX_FLOOR    1.0e-30f
#define DAG_MAX_Q_CHUNKS  12   // up to D_q = 1536 (1280 = 10 chunks -> 3 KiB VLM)
#define DAG_MAX_CS_VECS   32   // up to 2048 F32 scales (1792 = 28 vecs -> 8 KiB VLM)

// Total static VLM = 15 KiB (< 16 KiB small_vlm = 1 safe, 0 VLM spills).
static __local__ bfloat128 g_dag_q[DAG_MAX_Q_CHUNKS];
static __local__ bfloat128 g_dag_qw[DAG_MAX_Q_CHUNKS];
static __local__ bfloat128 g_dag_kw[4];
static __local__ float64   g_dag_cs[DAG_MAX_CS_VECS];

static inline int dag_ld_i32(tensor t, int idx) {
  return s_i32_ld_g(gen_addr((int5){idx, 0, 0, 0, 0}, t));
}

static inline float dag_ld_f32(tensor t, int idx) {
  return s_f32_ld_g(gen_addr((int5){idx, 0, 0, 0, 0}, t));
}

static inline bfloat128 dag_ld_bf16_stream(int5 at, tensor t) {
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline float128 dag_sq_acc(bfloat128 x, float128 acc) {
#ifdef __TPC__
  return v_bf16_mac_acc32_b(x, x, acc);
#else
  const float128 f = convert_bfloat128_to_float128(x, 0);
  acc.v1 = v_f32_mac_b(f.v1, f.v1, acc.v1, 0);
  acc.v2 = v_f32_mac_b(f.v2, f.v2, acc.v2, 0);
  return acc;
#endif
}

static inline bfloat128 dag_sanitize_bf16(bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 dag_sanitize_f32(float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Single-register 32-bit lane base mask for butterfly shuffles (zero VRF pressure / zero VLM spills).
static inline uint64 dag_base_xor_mask(void) {
  const uint64 lid = read_lane_id_4b_b();
  const uint64 sel = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  const uint64 s16 = sel | (sel << 8u);
  return s16 | (s16 << 16u);
}

static inline float64 dag_all_add(float64 x, uint64 bm) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, 0);
  x = x + v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, 0);
  return x + v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, 0);
}

static inline float64 dag_all_max(float64 x, uint64 bm) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x04040404u), 0, x));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x02020202u), 0, x));
  return v_f32_max_b(x, v_f32_shuffle_b(x, (uchar256)(bm ^ 0x01010101u), 0, x));
}

// Pure-VPU positive-input rsqrt(sumsq * inv_d + eps) (0 SFU LUTs, <= 1 ULP for finite v > 0).
static inline float64 dag_rstd_pos(float64 sumsq, float64 inv_d, float eps) {
  const float64 v  = v_f32_mac_b(sumsq, inv_d, (float64)eps, 0);
  const float64 hx = 0.5f * v;
  float64 y = (float64)v_i32_sub_b((int64)0x5f3759df, v_i32_shr_b((int64)v, 1));
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, y);
}

// Pure-VPU positive-input reciprocal (0 SFU LUTs, <= 1 ULP for normal positive FP32).
static inline float64 dag_rcp_pos(float64 x) {
  float64 y = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)x);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  y = v_f32_mac_b(y, 1.0f - x * y, y, 0);
  return y;
}

// Linear post-MME rescale matching `banz_dsv4_bf16_to_f8_row.c` Mode 1 bit-for-bit.
static inline bfloat128 dag_rescale_128(bfloat128 raw, float64 cs0, float64 cs1, float64 rs) {
  const float128 f = convert_bfloat128_to_float128(raw, SW_LINEAR);
  float128 y;
  y.v1 = (f.v1 * cs0) * rs;
  y.v2 = (f.v2 * cs1) * rs;
  return convert_float128_to_bfloat128(y, SW_LINEAR | SW_RHNE);
}

static inline bfloat128 dag_load_dq_128(tensor t_raw, tensor t_col_scale,
                                        int col, int cs_idx, int row,
                                        float64 rs, int skip_dq, int use_cs_cache) {
  const bfloat128 raw = dag_ld_bf16_stream((int5){col, row, 0, 0, 0}, t_raw);
  if (skip_dq) return raw;
  float64 cs0, cs1;
  if (use_cs_cache) {
    cs0 = g_dag_cs[cs_idx];
    cs1 = g_dag_cs[cs_idx + 1];
  } else {
    cs0 = v_f32_ld_tnsr_b((int5){col,      0, 0, 0, 0}, t_col_scale, 0);
    cs1 = v_f32_ld_tnsr_b((int5){col + 64, 0, 0, 0, 0}, t_col_scale, 0);
  }
  return dag_rescale_128(raw, cs0, cs1, rs);
}

// Tail RoPE on a 128-element linear BF16 chunk matching `rope_tail_bf16.c` bit-for-bit.
// Since lane in [0..63], skip_pairs == 0 naturally selects rotated (ev, od) on all lanes.
static inline bfloat128 dag_rope_128(bfloat128 raw, float64 c, float64 s, int64 lane, int skip_pairs) {
  const float128 x = v_convert_bf16_to_f32_all_b(raw);
  const float64 ev = x.v1 * c - x.v2 * s;
  const float64 od = x.v2 * c + x.v1 * s;
  float128 y;
  y.v1 = v_f32_sel_less_i32_b(lane, skip_pairs, x.v1, ev);
  y.v2 = v_f32_sel_less_i32_b(lane, skip_pairs, x.v2, od);
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

// Exact block-32 E4M3FN UE8M0 fake-quant of one 128-BF16 chunk (pure VPU, 0 LUTs, 1-reg mask).
static inline bfloat128 dag_fq_b32_128(bfloat128 v, uint64 bm) {
  float128 x = v_convert_bf16_to_f32_all_b(v);
  float64 a = v_f32_max_b(v_f32_abs_b(x.v1), v_f32_abs_b(x.v2));
  float64 t = v_f32_mov_group_b(a, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x04040404u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x02020202u), 0, t);
  a = v_f32_max_b(a, t);
  t = v_f32_shuffle_b(a, (uchar256)(bm ^ 0x01010101u), 0, t);
  a = v_f32_max_b(a, t);
  const float64 ratio = v_f32_max_b(a, 1.0e-4f) * (1.0f / 448.0f);
  const float64 sc    = (float64)(((uint64)ratio + 0x007FFFFFu) & 0x7F800000u);
  const float64 inv_s = (float64)((uint64)0x7F000000u - (uint64)sc);
  const float64 a1    = v_f32_min_b(v_f32_abs_b(x.v1 * inv_s), 448.0f);
  const float64 a2    = v_f32_min_b(v_f32_abs_b(x.v2 * inv_s), 448.0f);
  const float64 g1    = v_f32_max_b((float64)((uint64)a1 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 g2    = v_f32_max_b((float64)((uint64)a2 & 0x7F800000u) * 1572864.0f, 24576.0f);
  const float64 r1    = ((a1 + g1) - g1) * sc;
  const float64 r2    = ((a2 + g2) - g2) * sc;
  x.v1 = v_f32_form_fp_num_b(r1, x.v1, r1, 0);
  x.v2 = v_f32_form_fp_num_b(r2, x.v2, r2, 0);
  return convert_float128_to_bfloat128(x, SW_RHNE);
}

// Single-rounded FP32 -> round-to-odd BF16 (`<= 240.0f`) matching `banz_dsv4_bf16_to_f8_row.c`.
static inline bfloat128 dag_rto_bf16(bfloat128 x, float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -DAG_FP8_MAX), DAG_FP8_MAX);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -DAG_FP8_MAX), DAG_FP8_MAX);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// Non-negative modulo without libcalls or .rodata (fast bitmask for pow2 rings like 128, shift-sub for 144).
static inline int dag_mod_ring(int p, int ring, int is_pow2) {
  if (is_pow2) return p & (ring - 1);
  int d = ring;
  #pragma clang loop unroll(disable)
  while (d <= (p >> 1)) d <<= 1;
  int rem = p;
  #pragma clang loop unroll(disable)
  while (d >= ring) {
    if (rem >= d) rem -= d;
    d >>= 1;
  }
  return rem;
}

// Mode 1: 16-head-parallel head-major fused `mla_q_b_proj` dequant + tail-64 Q_RoPE.
static inline void dag_run_mode1(tensor t_raw, tensor t_row_scale, tensor t_col_scale,
                                 tensor t_out0, tensor t_rope_pos, tensor t_rope_tab,
                                 int skip_pairs, int inv_rope, int skip_dq,
                                 int item_beg, int item_end) {
  const int d_tot   = get_dim_size(t_raw, 0);
  const int rows    = get_dim_size(t_raw, 1);
  const int heads   = d_tot >> 9;
  const int max_pos = get_dim_size(t_rope_tab, 1);
  const int pos_len = get_dim_size(t_rope_pos, 0);
  if (heads <= 0 || rows <= 0 || (d_tot & 511) != 0 || max_pos <= 0) return;

  const int total_items = heads * rows;
  const int end_clamped = s_i32_min(item_end, total_items);
  if (item_beg >= end_clamped) return;

  const int out_is_3d = (get_dim_size(t_out0, 0) == 512);
  const int64 lane = (int64)read_lane_id_4b_b();

  int h = 0;
  int r = item_beg;
  #pragma clang loop unroll(disable)
  while (r >= rows) {
    r -= rows;
    ++h;
  }

  int cur = item_beg;
  #pragma clang loop unroll(disable)
  while (cur < end_clamped) {
    const int rem_h   = rows - r;
    const int rem_tot = end_clamped - cur;
    const int n_r     = s_i32_min(rem_h, rem_tot);
    const int c_base  = h << 9;

    // Cache all 8 F32 col_scale vectors for head `h` in VLM g_dag_cs[0..7] (zero VRF pressure, zero spills).
    if (!skip_dq) {
      #pragma clang loop unroll(disable)
      for (int sv = 0; sv < 8; ++sv) {
        g_dag_cs[sv] = v_f32_ld_tnsr_b((int5){c_base + (sv << 6), 0, 0, 0, 0}, t_col_scale, 0);
      }
    }

    int5 ir = {c_base, r, 0, 0, 0};
    int5 io = out_is_3d ? (int5){0, h, r, 0, 0} : (int5){c_base, r, 0, 0, 0};
    const int5 io_step = out_is_3d ? (int5){0, 0, 1, 0, 0} : (int5){0, 1, 0, 0, 0};

    #pragma clang loop unroll(disable)
    for (int k = 0; k < n_r; ++k) {
      const float64 rs = skip_dq ? (float64)1.0f : (float64)dag_ld_f32(t_row_scale, r);
      const int pos    = (r < pos_len) ? dag_ld_i32(t_rope_pos, r) : -1;
      const int do_rp  = (pos >= 0 && pos < max_pos);

      #pragma clang loop unroll(disable)
      for (int t = 0; t < 4; ++t) {
        const int off = t << 7;
        int5 ir_t = ir;
        int5 io_t = io;
        ir_t[0] += off;
        io_t[0] += off;
        bfloat128 b = dag_ld_bf16_stream(ir_t, t_raw);
        if (!skip_dq) {
          b = dag_rescale_128(b, g_dag_cs[t << 1], g_dag_cs[(t << 1) + 1], rs);
        }
        if (t == 3 && do_rp) {
          const float64 cv = v_f32_ld_tnsr_b((int5){0,  pos, 0, 0, 0}, t_rope_tab, 0);
          float64 sv       = v_f32_ld_tnsr_b((int5){64, pos, 0, 0, 0}, t_rope_tab, 0);
          if (inv_rope) sv = -sv;
          b = dag_rope_128(b, cv, sv, lane, skip_pairs);
        }
        v_bf16_st_tnsr(io_t, t_out0, b, 0);
      }

      ++r;
      ir[1] += 1;
      io += io_step;
    }

    cur += n_r;
    ++h;
    r = 0;
  }
}

void main(tensor t_raw, tensor t_row_scale, tensor t_col_scale,
          tensor t_q_norm_w, tensor t_kv_norm_w,
          tensor t_out0, tensor t_out1, tensor t_win_kv,
          tensor t_rope_pos, tensor t_kv_pos, tensor t_row_slots,
          tensor t_rope_tab, tensor t_kv_lin,
          int mode, float eps, int rope_dim, int flags) {
  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  if (beg[0] >= end[0]) return;

  const int rdim       = (rope_dim <= 0) ? 64 : s_i32_min(rope_dim, 128);
  const int skip_pairs = (128 - rdim) >> 1;
  const int inv_rope   = (flags >> 1) & 1;
  const int skip_dq    = (flags >> 6) & 1;

  if (mode == 1) {
    dag_run_mode1(t_raw, t_row_scale, t_col_scale, t_out0, t_rope_pos, t_rope_tab,
                  skip_pairs, inv_rope, skip_dq, beg[0], end[0]);
    return;
  }

  // ---- Mode 0: qkv_a dq + q_norm_fp8 + kv_norm_rope_fq_win_scatter ----
  const int q_q32_fq     = flags & 1;
  const int split_qkv    = (flags >> 2) & 1;
  const int skip_scatter = (flags >> 3) & 1;
  const int write_kv_lin = (flags >> 4) & 1;
  const int skip_kv_fq   = (flags >> 5) & 1;
  const int want_kv      = (!skip_scatter) || write_kv_lin;

  const int rows    = get_dim_size(t_raw, 1);
  const int d_q     = get_dim_size(t_q_norm_w, 0);
  const int nt_q    = d_q >> 7;
  const int max_pos = get_dim_size(t_rope_tab, 1);
  const int pos_len = get_dim_size(t_rope_pos, 0);
  if (rows <= 0 || d_q <= 0 || (d_q & 255) != 0 || nt_q > DAG_MAX_Q_CHUNKS || max_pos <= 0) return;

  const int total_items = split_qkv ? (rows << 1) : rows;
  const int item_end    = s_i32_min(end[0], total_items);
  if (beg[0] >= item_end) return;

  const int kv_ring     = skip_scatter ? 0 : get_dim_size(t_win_kv, 1);
  const int kv_d2       = skip_scatter ? 0 : get_dim_size(t_win_kv, 2);
  const int kv_is_3d    = (kv_d2 > 1);
  const int kv_nslots   = skip_scatter ? 0 : (kv_is_3d ? kv_d2 : get_dim_size(t_win_kv, 3));
  const int kv_ring_p2  = (kv_ring > 0) && ((kv_ring & (kv_ring - 1)) == 0);
  const int kv_pos_len  = skip_scatter ? 0 : get_dim_size(t_kv_pos, 0);
  const int kv_slot_len = skip_scatter ? 0 : get_dim_size(t_row_slots, 0);

  const int n_items      = item_end - beg[0];
  const int n_s_vecs     = (d_q + (want_kv ? 512 : 0)) >> 6;
  const int use_cs_cache = (!skip_dq) && (n_s_vecs <= DAG_MAX_CS_VECS) &&
                           ((!split_qkv && n_items >= 2) || (split_qkv && n_items >= 4));
  if (use_cs_cache) {
    #pragma clang loop unroll(disable)
    for (int sv = 0; sv < n_s_vecs; ++sv) {
      g_dag_cs[sv] = v_f32_ld_tnsr_b((int5){sv << 6, 0, 0, 0, 0}, t_col_scale, 0);
    }
  }

  const uint64 bm     = dag_base_xor_mask();
  const int64 lane    = (int64)read_lane_id_4b_b();
  const float64 inv_q = (d_q == 1280) ? (float64)0.00078125f : dag_rcp_pos((float64)(float)d_q);

  int qw_loaded = 0;
  int kw_loaded = 0;

  #pragma clang loop unroll(disable)
  for (int item = beg[0]; item < item_end; ++item) {
    const int r     = split_qkv ? (item >> 1) : item;
    const int do_q  = split_qkv ? ((item & 1) == 0) : 1;
    const int do_kv = want_kv && (split_qkv ? ((item & 1) == 1) : 1);
    const float64 rs = skip_dq ? (float64)1.0f : (float64)dag_ld_f32(t_row_scale, r);

    // Unified 2-part loop (part 0 = Q, part 1 = KV) shares dq + RMSNorm + fake-quant code cleanly.
    #pragma clang loop unroll(disable)
    for (int part = 0; part < 2; ++part) {
      if (part == 0 && !do_q) continue;

      int do_ring  = 0;
      int ring_row = 0;
      int slot     = -1;
      if (part == 1) {
        if (!do_kv) continue;
        if (!skip_scatter && kv_ring > 0 && kv_nslots > 0 && r < kv_pos_len && r < kv_slot_len) {
          const int kp = dag_ld_i32(t_kv_pos, r);
          slot = dag_ld_i32(t_row_slots, r);
          if (kp >= 0 && slot >= 0 && slot < kv_nslots) {
            int superseded = 0;
            if (r + kv_ring < rows && r + kv_ring < kv_pos_len && r + kv_ring < kv_slot_len) {
              if (dag_ld_i32(t_kv_pos, r + kv_ring) == kp + kv_ring &&
                  dag_ld_i32(t_row_slots, r + kv_ring) == slot) {
                superseded = 1;
              }
            }
            if (!superseded) {
              ring_row = dag_mod_ring(kp, kv_ring, kv_ring_p2);
              do_ring  = 1;
            }
          }
        }
        if (!do_ring && !write_kv_lin) continue;
      }

      const int nt      = (part == 0) ? nt_q : 4;
      const int c_off   = (part == 0) ? 0 : d_q;
      const int cs_off  = c_off >> 6;
      const float64 ivd = (part == 0) ? inv_q : (float64)0.001953125f;
      const int apply_fq = (part == 0) ? q_q32_fq : (!skip_kv_fq);

      float128 sq = {0};
      #pragma clang loop unroll(disable)
      for (int t = 0; t < nt; ++t) {
        const int col = t << 7;
        const bfloat128 b = dag_load_dq_128(
            t_raw, t_col_scale, c_off + col, cs_off + (t << 1), r, rs, skip_dq, use_cs_cache);
        g_dag_q[t] = b;
        sq = dag_sq_acc(b, sq);
        if (part == 0 && !qw_loaded) {
          g_dag_qw[t] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_q_norm_w, 0);
        } else if (part == 1 && !kw_loaded) {
          g_dag_kw[t] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, t_kv_norm_w, 0);
        }
      }
      if (part == 0) qw_loaded = 1; else kw_loaded = 1;

      const float64 sumsq = dag_all_add(sq.v1 + sq.v2, bm);
      const float64 rstd  = dag_rstd_pos(sumsq, ivd, eps);

      const int rp    = (part == 1 && r < pos_len) ? dag_ld_i32(t_rope_pos, r) : -1;
      const int do_rp = (part == 1 && rp >= 0 && rp < max_pos);

      bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;
      #pragma clang loop unroll(disable)
      for (int t = 0; t < nt; ++t) {
        const float128 xf = convert_bfloat128_to_float128(g_dag_q[t], 0);
        const float128 wf = convert_bfloat128_to_float128((part == 0) ? g_dag_qw[t] : g_dag_kw[t], 0);
        bfloat128 nb = convert_float128_to_bfloat128(
            (float128){wf.v1 * (xf.v1 * rstd), wf.v2 * (xf.v2 * rstd)}, SW_RHNE);
        if (do_rp && t == 3) {
          const float64 cv = v_f32_ld_tnsr_b((int5){0,  rp, 0, 0, 0}, t_rope_tab, 0);
          float64 sv       = v_f32_ld_tnsr_b((int5){64, rp, 0, 0, 0}, t_rope_tab, 0);
          if (inv_rope) sv = -sv;
          nb = dag_rope_128(nb, cv, sv, lane, skip_pairs);
        }
        if (apply_fq) {
          nb = dag_fq_b32_128(nb, bm);
        }
        if (part == 0) {
          nb = dag_sanitize_bf16(nb);
          g_dag_q[t] = nb;
          vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(nb));
        } else {
          const int col = t << 7;
          if (do_ring) {
            const int5 w_at = kv_is_3d ? (int5){col, ring_row, slot, 0, 0}
                                       : (int5){col, ring_row, 0, slot, 0};
            v_bf16_st_tnsr(w_at, t_win_kv, nb, 0);
          }
          if (write_kv_lin) {
            v_bf16_st_tnsr((int5){col, r, 0, 0, 0}, t_kv_lin, nb, 0);
          }
        }
      }

      if (part == 0) {
        const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
        const float64 amax = dag_sanitize_f32(dag_all_max(v_f32_max_b(vf.v1, vf.v2), bm));
        const float64 sc   = v_f32_max_b(amax, DAG_AMAX_FLOOR) * DAG_INV_FP8_MAX;
        const float64 isc  = dag_rcp_pos(sc);
        v_f32_st_tnsr_partial((int5){r, 0, 0, 0, 0}, t_out1, sc, 0, 0, 0);

        #pragma clang loop unroll(disable)
        for (int t = 0; t < nt_q; t += 2) {
          const bfloat128 q0    = dag_rto_bf16(g_dag_q[t], isc);
          const bfloat128 q1    = dag_rto_bf16(g_dag_q[t + 1], isc);
          const minifloat256 mf = convert_bfloat256_to_minifloat256(
              (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
          v_f8_st_tnsr((int5){t << 7, r, 0, 0, 0}, t_out0, mf, 0);
        }
      }
    }
  }
}
