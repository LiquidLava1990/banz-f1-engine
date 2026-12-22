// Banz F1 Engine: DeepSeek V4.1 hc_pre collapse + RMSNorm + exact per-32 FP8 activation grid.
//
// Per row (Block.hc_pre, RMSNorm.forward, then act_quant inside the next linear):
//   y    = bf16(((0 + p0 x0) + p1 x1 + p2 x2) + p3 x3)  over the 4 hc copies (flags bit 0), else y = x (one stream)
//   ms   = sum(y^2) / D               parallel FP32 multi-accumulator sum + IEEE divide
//   rstd = 1 / sqrt(ms + eps)         IEEE sqrt, then IEEE divide; 0 when ms is +inf
//   n    = bf16(w * (y * rstd))       one BF16 rounding, w the BF16 norm weight
//   out = n (flags bit 1); out_q = act_quant(n, 32, "ue8m0") dequantized to BF16 (flags bit 2),
//   OR when flags bit 3 (0x8) is set: out_q is FP8_143 [D, R, 2] with dim_2_stride = align_up_256(D * R),
//   where plane z=0 holds dynamic per-row FP8_143 quantized act_quant(n, 32, "ue8m0") and plane z=1 holds
//   contiguous FP32 row_scale[R] (4 bytes/row starting at out_q_va + dim_2_stride). Bit 1 (write BF16 `out`)
//   remains independently usable alongside bit 3 (e.g. flags=11 writes both BF16 `out` and FP8 `out_q`).
//   OR when flags bit 5 (0x20) is set: dual-emits FP8_143 + plane-1 FP32 row_scale[R] to trailing T12 `out_f8`
//   (`FP8_143 [D, R, 2]`, `dim_2_stride = align_up_256(D * R)`) while preserving BF16 Q32 `out_q` (flags bit 2)
//   and optional BF16 `out` (flags bit 1).
//
// Tensors (dim 0 fastest):
//   0 x        BF16 [D, 4, R]  hc stream (flags bit 0), or BF16 [D, R] one stream
//   1 pre      F32  [R, 4]     hc pre mix: pre_t of previous stage (token fastest); unread for one stream
//   2 weight   BF16 [D]        RMSNorm weight
//   3 out      BF16 [D, R]     normed rows (written iff flags bit 1)
//   4 out_q    BF16 [D, R]     fake-quantized normed rows (flags bit 2), or FP8_143 [D, R, 2] (flags bit 3)
//   --- Optional trailing tensors (accessed ONLY when flags bit 4 / 0x10 is set) ---
//   5 mixes_t  F32  [R, 24]    direct MME/TPC mixes output (token fastest)
//   6 ms       F32  [R]        per-token mean square from mhc_ms_bf16 / hc_mixes
//   7 scale    F32  [3]        Sinkhorn (pre_scale, post_scale, res_scale)
//   8 base     F32  [24]       Sinkhorn (pre_bias[4], post_bias[4], res_bias[16])
//   9 pre_out  F32  [R, 4]     Sinkhorn output pre_t (token fastest)
//  10 post_out F32  [R, 4]     Sinkhorn output post_t (token fastest)
//  11 comb_out F32  [R, 16]    Sinkhorn output comb_t (token fastest)
//   --- Optional trailing tensor (accessed ONLY when flags bit 5 / 0x20 is set) ---
//  12 out_f8   FP8  [D, R, 2]  dual-emitted FP8_143 (z=0) + contiguous FP32 row_scale[R] (z=1)
// SRFs:
//   0 eps             float    RMSNorm epsilon (1e-20f for 1214)
//   1 flags           int      bit 0 hc_pre, bit 1 write BF16 out, bit 2 write BF16 out_q,
//                              bit 3 write FP8 out_q + row_scale, bit 4 fused Sinkhorn prologue,
//                              bit 5 dual-emit FP8 out_f8 + row_scale (usable alongside bit 2)
//   --- Optional trailing SRFs (accessed ONLY when flags bit 4 / 0x10 is set) ---
//   2 rms_eps         float    Sinkhorn rsqrt epsilon
//   3 hc_pre_eps      float    Sinkhorn pre floor epsilon
//   4 hc_sinkhorn_eps float    Sinkhorn row/col norm denominator epsilon
//   5 post_mult       float    Sinkhorn post multiplier (2.0f)
//   6 sinkhorn_iters  int      Sinkhorn iteration count (20)
// Index space: {R}; one member per row (D % 128 == 0, D < 2^24).
// Cacheline coherence for fused Sinkhorn (flags bit 4):
//   - When (R & 63) == 0, channel strides are multiples of 256 B; each 64-token tile t = 64 * k
//     is owned by the unique TPC with begin[0] <= t < r_end (full aligned 256 B cachelines,
//     zero cross-TPC cacheline sharing).
//   - When (R & 63) != 0, channel c starts at non-256B-aligned offset 4 * R * c; only TPC 0
//     (begin[0] == 0) executes Sinkhorn across all t = 0, 64, ... < R (zero cross-TPC sharing).
// Pure VPU: 0 SFU LUTs, 0 B .rodata, 32 KiB VLM (<= 64 KiB), 0 SW_L0CS on stores.
#include "tpc_math_safe.h"
#include "banz_dsv4_lanes.h"

typedef struct {
  float p0, p1, p2, p3;
  int hc;
} hcn_mix;

static inline bfloat128 hcn_ld_bf16(int5 at, tensor t) {
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

// VLM row & weight caches: 64 * 256 B each = 32 KiB total (<= 64 KiB VLM, covers all D <= 8192).
// Fused Sinkhorn prologue (flags bit 4) aliases its 4 KiB 4x4 matrix workspace onto g_hcn_y_u
// before the norm row loop starts (zero extra VLM bytes).
#define HCN_VLM_MAX_CHUNKS 64
typedef union {
  bfloat128 y[HCN_VLM_MAX_CHUNKS];
  struct {
    float64 c[16];
    float64 rm[4];
  } sink;
} hcn_y_vlm_t;
#ifdef __TPC__
static __local__ hcn_y_vlm_t g_hcn_y_u;
static __local__ bfloat128   g_hcn_w[HCN_VLM_MAX_CHUNKS];
#else
static hcn_y_vlm_t g_hcn_y_u;
static bfloat128   g_hcn_w[HCN_VLM_MAX_CHUNKS];
#endif
#define g_hcn_y       (g_hcn_y_u.y)
#define g_hcn_sink_c  (g_hcn_y_u.sink.c)
#define g_hcn_sink_rm (g_hcn_y_u.sink.rm)

// 4-way quad-interleaved 3-step NR reciprocal for non-negative Sinkhorn sums (matches mhc_sinkhorn_f32.c).
// Uses vector predicate masks so X0..X3 die immediately (0 VRF spills in Sinkhorn inner loop).
#define HCN_QUAD_RCP_POS(X0, X1, X2, X3, O0, O1, O2, O3)                                       \
  do {                                                                                         \
    const float64 _one = (float64)1.0f;                                                        \
    const float64 _x0 = (X0), _x1 = (X1), _x2 = (X2), _x3 = (X3);                              \
    const bool256 _p0 = from_bool64(v_f32_cmp_grt_b(_x0, 0.0f));                               \
    const bool256 _p1 = from_bool64(v_f32_cmp_grt_b(_x1, 0.0f));                               \
    const bool256 _p2 = from_bool64(v_f32_cmp_grt_b(_x2, 0.0f));                               \
    const bool256 _p3 = from_bool64(v_f32_cmp_grt_b(_x3, 0.0f));                               \
    const float64 _s0 = v_f32_mov_vb(_x0, 0, _one, to_bool64(_p0), 0);                         \
    const float64 _s1 = v_f32_mov_vb(_x1, 0, _one, to_bool64(_p1), 0);                         \
    const float64 _s2 = v_f32_mov_vb(_x2, 0, _one, to_bool64(_p2), 0);                         \
    const float64 _s3 = v_f32_mov_vb(_x3, 0, _one, to_bool64(_p3), 0);                         \
    float64 _y0 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s0);                         \
    float64 _y1 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s1);                         \
    float64 _y2 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s2);                         \
    float64 _y3 = (float64)v_i32_sub_b((int64)0x7EF127EA, (int64)_s3);                         \
    const float64 _ns0 = -_s0, _ns1 = -_s1, _ns2 = -_s2, _ns3 = -_s3;                          \
    _Pragma("clang loop unroll(disable)")                                                      \
    for (int _k = 0; _k < 3; ++_k) {                                                           \
      const float64 _e0 = v_f32_mac_b(_ns0, _y0, _one, 0);                                     \
      const float64 _e1 = v_f32_mac_b(_ns1, _y1, _one, 0);                                     \
      const float64 _e2 = v_f32_mac_b(_ns2, _y2, _one, 0);                                     \
      const float64 _e3 = v_f32_mac_b(_ns3, _y3, _one, 0);                                     \
      _y0 = v_f32_mac_b(_y0, _e0, _y0, 0);                                                     \
      _y1 = v_f32_mac_b(_y1, _e1, _y1, 0);                                                     \
      _y2 = v_f32_mac_b(_y2, _e2, _y2, 0);                                                     \
      _y3 = v_f32_mac_b(_y3, _e3, _y3, 0);                                                     \
    }                                                                                          \
    (O0) = v_f32_mov_vb(_y0, 0, (float64)0.0f, to_bool64(_p0), 0);                             \
    (O1) = v_f32_mov_vb(_y1, 0, (float64)0.0f, to_bool64(_p1), 0);                             \
    (O2) = v_f32_mov_vb(_y2, 0, (float64)0.0f, to_bool64(_p2), 0);                             \
    (O3) = v_f32_mov_vb(_y3, 0, (float64)0.0f, to_bool64(_p3), 0);                             \
  } while (0)

static inline float64 hcn_add_s(float64 v, float s) {
#ifdef __TPC__
  return v_f32_add_b(s, v);
#else
  return v + s;
#endif
}

static inline float64 hcn_mul_s(float64 v, float s) {
#ifdef __TPC__
  return v_f32_mul_b(s, v);
#else
  return v * s;
#endif
}

#ifdef __TPC__
#define HCN_SINK_LD4_F32(T, R0, TEN, IS_FULL, CNT, V0, V1, V2, V3) do {         \
    const int5 _a0 = {(T), (R0) + 0, 0, 0, 0};                                  \
    const int5 _a1 = {(T), (R0) + 1, 0, 0, 0};                                  \
    const int5 _a2 = {(T), (R0) + 2, 0, 0, 0};                                  \
    const int5 _a3 = {(T), (R0) + 3, 0, 0, 0};                                  \
    if (IS_FULL) {                                                              \
      (V0) = v_f32_ld_tnsr_b(_a0, (TEN), SW_L0CS);                              \
      (V1) = v_f32_ld_tnsr_b(_a1, (TEN), SW_L0CS);                              \
      (V2) = v_f32_ld_tnsr_b(_a2, (TEN), SW_L0CS);                              \
      (V3) = v_f32_ld_tnsr_b(_a3, (TEN), SW_L0CS);                              \
    } else {                                                                    \
      (V0) = v_f32_ld_tnsr_partial_b(_a0, (TEN), (CNT), 0, 0);                  \
      (V1) = v_f32_ld_tnsr_partial_b(_a1, (TEN), (CNT), 0, 0);                  \
      (V2) = v_f32_ld_tnsr_partial_b(_a2, (TEN), (CNT), 0, 0);                  \
      (V3) = v_f32_ld_tnsr_partial_b(_a3, (TEN), (CNT), 0, 0);                  \
    }                                                                           \
  } while (0)
#else
#define HCN_SINK_LD4_F32(T, R0, TEN, IS_FULL, CNT, V0, V1, V2, V3) do {         \
    const int5 _a0 = {(T), (R0) + 0, 0, 0, 0};                                  \
    const int5 _a1 = {(T), (R0) + 1, 0, 0, 0};                                  \
    const int5 _a2 = {(T), (R0) + 2, 0, 0, 0};                                  \
    const int5 _a3 = {(T), (R0) + 3, 0, 0, 0};                                  \
    if (IS_FULL) {                                                              \
      (V0) = v_f32_ld_tnsr_b(_a0, (TEN));                                       \
      (V1) = v_f32_ld_tnsr_b(_a1, (TEN));                                       \
      (V2) = v_f32_ld_tnsr_b(_a2, (TEN));                                       \
      (V3) = v_f32_ld_tnsr_b(_a3, (TEN));                                       \
    } else {                                                                    \
      (V0) = v_f32_ld_tnsr_partial_b(_a0, (TEN), (CNT), 0, 0);                  \
      (V1) = v_f32_ld_tnsr_partial_b(_a1, (TEN), (CNT), 0, 0);                  \
      (V2) = v_f32_ld_tnsr_partial_b(_a2, (TEN), (CNT), 0, 0);                  \
      (V3) = v_f32_ld_tnsr_partial_b(_a3, (TEN), (CNT), 0, 0);                  \
    }                                                                           \
  } while (0)
#endif

static inline void hcn_sink_st4_f32(int t, int r0, tensor ten, int is_full, char count,
                                    float64 v0, float64 v1, float64 v2, float64 v3) {
  const int5 a0 = {t, r0 + 0, 0, 0, 0};
  const int5 a1 = {t, r0 + 1, 0, 0, 0};
  const int5 a2 = {t, r0 + 2, 0, 0, 0};
  const int5 a3 = {t, r0 + 3, 0, 0, 0};
  if (is_full) {
    v_f32_st_tnsr(a0, ten, v0);
    v_f32_st_tnsr(a1, ten, v1);
    v_f32_st_tnsr(a2, ten, v2);
    v_f32_st_tnsr(a3, ten, v3);
  } else {
    v_f32_st_tnsr_partial(a0, ten, v0, count, 0, 0);
    v_f32_st_tnsr_partial(a1, ten, v1, count, 0, 0);
    v_f32_st_tnsr_partial(a2, ten, v2, count, 0, 0);
    v_f32_st_tnsr_partial(a3, ten, v3, count, 0, 0);
  }
}

// Fused Sinkhorn prologue (0-ULP bit-exact match to mhc_sinkhorn_f32.c).
// Fast-exits non-owner TPCs immediately on `rows <= 64`, uses 4-way pipelined `base[0..23]`
// scalar loads, splits full 256B vs partial loads/stores per 4-vector group (zero dual-issued
// `ld_tnsr l0cs` + `ld_tnsr partial` stalls), and keeps SRF scalars in-register (0 VLM spills).
static inline void hcn_run_sinkhorn(tensor mixes_t, tensor ms, tensor scale, tensor base,
                                    tensor pre_out, tensor post_out, tensor comb_out,
                                    int rows, int r_beg, int r_end,
                                    float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
                                    float post_mult, int sinkhorn_iters) {
  int t_first;
  int t_limit;
  if (rows <= 64) {
    if (r_beg != 0) return;
    t_first = 0;
    t_limit = rows;
  } else if ((rows & 63) == 0) {
    t_first = (r_beg + 63) & ~63;
    t_limit = r_end;
    if (t_first >= t_limit) return;
  } else {
    if (r_beg != 0) return;
    t_first = 0;
    t_limit = rows;
  }
  if (get_dim_size(scale, 0) < 3u || get_dim_size(base, 0) < 24u ||
      get_dim_size(mixes_t, 1) < 24u || (int)get_dim_size(ms, 0) < rows) {
    return;
  }

  const float s0 = s_f32_ld_g(gen_addr((int5){0, 0, 0, 0, 0}, scale));
  const float s1 = s_f32_ld_g(gen_addr((int5){1, 0, 0, 0, 0}, scale));
  const float s2 = s_f32_ld_g(gen_addr((int5){2, 0, 0, 0, 0}, scale));
  float b[29];
  {
    int5 bc0 = {0, 0, 0, 0, 0};
    int5 bc1 = {1, 0, 0, 0, 0};
    int5 bc2 = {2, 0, 0, 0, 0};
    int5 bc3 = {3, 0, 0, 0, 0};
    #pragma clang loop unroll(disable)
    for (int i = 0; i < 24; i += 4) {
      const float v0 = s_f32_ld_g(gen_addr(bc0, base)); bc0[0] += 4;
      const float v1 = s_f32_ld_g(gen_addr(bc1, base)); bc1[0] += 4;
      const float v2 = s_f32_ld_g(gen_addr(bc2, base)); bc2[0] += 4;
      const float v3 = s_f32_ld_g(gen_addr(bc3, base)); bc3[0] += 4;
      b[i + 0] = v0;
      b[i + 1] = v1;
      b[i + 2] = v2;
      b[i + 3] = v3;
    }
  }
  b[24] = rms_eps;
  b[25] = post_mult;
  b[26] = s2;
  b[27] = hc_sinkhorn_eps;
  b[28] = 0.0f;

  const int use_entry_floor = (hc_pre_eps > 0.0f) ? 1 : 0;
  int t = t_first;
  #pragma clang loop unroll(disable)
  do {
    const int z = (t == 0x10000000) ? 1 : 0;
    const int rem = rows - t;
    const int is_full = (rem >= 64) ? 1 : 0;
    const char count = (char)((rem < 64 ? rem : 64) - 1);
    float64 ms_v;
    if (is_full) {
#ifdef __TPC__
      ms_v = v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, ms, SW_L0CS);
#else
      ms_v = v_f32_ld_tnsr_b((int5){t, 0, 0, 0, 0}, ms);
#endif
    } else {
      ms_v = v_f32_ld_tnsr_partial_b((int5){t, 0, 0, 0, 0}, ms, count, 0, 0);
    }
    const float64 inv = tpc_rsqrt_f32_safe(hcn_add_s(ms_v, b[24 + z]));

    #pragma clang loop unroll(disable)
    for (int pp = 0; pp < 2; ++pp) {
      const int r0 = pp << 2;
      const float sc = (pp == 0) ? s0 : s1;
      float64 m0, m1, m2, m3;
      HCN_SINK_LD4_F32(t, r0, mixes_t, is_full, count, m0, m1, m2, m3);
      const float64 x0 = hcn_add_s(hcn_mul_s(m0 * inv, sc), b[r0 + 0]);
      const float64 x1 = hcn_add_s(hcn_mul_s(m1 * inv, sc), b[r0 + 1]);
      const float64 x2 = hcn_add_s(hcn_mul_s(m2 * inv, sc), b[r0 + 2]);
      const float64 x3 = hcn_add_s(hcn_mul_s(m3 * inv, sc), b[r0 + 3]);
      float64 o0, o1, o2, o3;
      TPC_SIGMOID_F32_QUAD(x0, x1, x2, x3, o0, o1, o2, o3);
      if (pp == 0) {
        hcn_sink_st4_f32(t, 0, pre_out, is_full, count,
                         hcn_add_s(o0, hc_pre_eps), hcn_add_s(o1, hc_pre_eps),
                         hcn_add_s(o2, hc_pre_eps), hcn_add_s(o3, hc_pre_eps));
      } else {
        const float pm = b[25 + z];
        hcn_sink_st4_f32(t, 0, post_out, is_full, count,
                         hcn_mul_s(o0, pm), hcn_mul_s(o1, pm),
                         hcn_mul_s(o2, pm), hcn_mul_s(o3, pm));
      }
    }

    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float sc2 = b[26 + z];
      float64 m0, m1, m2, m3;
      HCN_SINK_LD4_F32(t, idx + 8, mixes_t, is_full, count, m0, m1, m2, m3);
      const float64 v0 = hcn_add_s(hcn_mul_s(m0 * inv, sc2), b[idx + 8]);
      const float64 v1 = hcn_add_s(hcn_mul_s(m1 * inv, sc2), b[idx + 9]);
      const float64 v2 = hcn_add_s(hcn_mul_s(m2 * inv, sc2), b[idx + 10]);
      const float64 v3 = hcn_add_s(hcn_mul_s(m3 * inv, sc2), b[idx + 11]);
      g_hcn_sink_c[idx + 0] = v0;
      g_hcn_sink_c[idx + 1] = v1;
      g_hcn_sink_c[idx + 2] = v2;
      g_hcn_sink_c[idx + 3] = v3;
      g_hcn_sink_rm[r] = v_f32_max_b(v_f32_max_b(v0, v1), v_f32_max_b(v2, v3));
    }
    if (!use_entry_floor) {
      const float64 mg = v_f32_max_b(v_f32_max_b(g_hcn_sink_rm[0], g_hcn_sink_rm[1]),
                                     v_f32_max_b(g_hcn_sink_rm[2], g_hcn_sink_rm[3]));
      g_hcn_sink_rm[0] = mg; g_hcn_sink_rm[1] = mg; g_hcn_sink_rm[2] = mg; g_hcn_sink_rm[3] = mg;
    }
    #pragma clang loop unroll(disable)
    for (int r = 0; r < 4; ++r) {
      const int idx = r << 2;
      const float64 mr = g_hcn_sink_rm[r];
      float64 e0, e1, e2, e3;
      TPC_EXP_NEG_F32_QUAD(g_hcn_sink_c[idx + 0] - mr, g_hcn_sink_c[idx + 1] - mr,
                           g_hcn_sink_c[idx + 2] - mr, g_hcn_sink_c[idx + 3] - mr,
                           e0, e1, e2, e3);
      g_hcn_sink_c[idx + 0] = e0;
      g_hcn_sink_c[idx + 1] = e1;
      g_hcn_sink_c[idx + 2] = e2;
      g_hcn_sink_c[idx + 3] = e3;
    }

    float64 c0  = g_hcn_sink_c[0],  c1  = g_hcn_sink_c[1],  c2  = g_hcn_sink_c[2],  c3  = g_hcn_sink_c[3];
    float64 c4  = g_hcn_sink_c[4],  c5  = g_hcn_sink_c[5],  c6  = g_hcn_sink_c[6],  c7  = g_hcn_sink_c[7];
    float64 c8  = g_hcn_sink_c[8],  c9  = g_hcn_sink_c[9],  c10 = g_hcn_sink_c[10], c11 = g_hcn_sink_c[11];
    float64 c12 = g_hcn_sink_c[12], c13 = g_hcn_sink_c[13], c14 = g_hcn_sink_c[14], c15 = g_hcn_sink_c[15];

    if (use_entry_floor) {
      float64 r0, r1, r2, r3;
      HCN_QUAD_RCP_POS((c0 + c1) + (c2 + c3),
                       (c4 + c5) + (c6 + c7),
                       (c8 + c9) + (c10 + c11),
                       (c12 + c13) + (c14 + c15), r0, r1, r2, r3);
      c0  = hcn_add_s(c0  * r0, hc_pre_eps); c1  = hcn_add_s(c1  * r0, hc_pre_eps);
      c2  = hcn_add_s(c2  * r0, hc_pre_eps); c3  = hcn_add_s(c3  * r0, hc_pre_eps);
      c4  = hcn_add_s(c4  * r1, hc_pre_eps); c5  = hcn_add_s(c5  * r1, hc_pre_eps);
      c6  = hcn_add_s(c6  * r1, hc_pre_eps); c7  = hcn_add_s(c7  * r1, hc_pre_eps);
      c8  = hcn_add_s(c8  * r2, hc_pre_eps); c9  = hcn_add_s(c9  * r2, hc_pre_eps);
      c10 = hcn_add_s(c10 * r2, hc_pre_eps); c11 = hcn_add_s(c11 * r2, hc_pre_eps);
      c12 = hcn_add_s(c12 * r3, hc_pre_eps); c13 = hcn_add_s(c13 * r3, hc_pre_eps);
      c14 = hcn_add_s(c14 * r3, hc_pre_eps); c15 = hcn_add_s(c15 * r3, hc_pre_eps);
    }

    #pragma clang loop unroll(disable)
    for (int iter = 0; iter < sinkhorn_iters; ++iter) {
      const float seps = b[27 + ((iter == 0x7FFFFFFF) ? 1 : 0)];
      if (iter != 0 || !use_entry_floor) {
        float64 r0, r1, r2, r3;
        HCN_QUAD_RCP_POS(hcn_add_s((c0 + c1) + (c2 + c3), seps),
                         hcn_add_s((c4 + c5) + (c6 + c7), seps),
                         hcn_add_s((c8 + c9) + (c10 + c11), seps),
                         hcn_add_s((c12 + c13) + (c14 + c15), seps),
                         r0, r1, r2, r3);
        c0  = c0  * r0; c1  = c1  * r0; c2  = c2  * r0; c3  = c3  * r0;
        c4  = c4  * r1; c5  = c5  * r1; c6  = c6  * r1; c7  = c7  * r1;
        c8  = c8  * r2; c9  = c9  * r2; c10 = c10 * r2; c11 = c11 * r2;
        c12 = c12 * r3; c13 = c13 * r3; c14 = c14 * r3; c15 = c15 * r3;
      }
      float64 k0, k1, k2, k3;
      HCN_QUAD_RCP_POS(hcn_add_s((c0 + c4) + (c8 + c12), seps),
                       hcn_add_s((c1 + c5) + (c9 + c13), seps),
                       hcn_add_s((c2 + c6) + (c10 + c14), seps),
                       hcn_add_s((c3 + c7) + (c11 + c15), seps),
                       k0, k1, k2, k3);
      c0  = c0  * k0; c1  = c1  * k1; c2  = c2  * k2; c3  = c3  * k3;
      c4  = c4  * k0; c5  = c5  * k1; c6  = c6  * k2; c7  = c7  * k3;
      c8  = c8  * k0; c9  = c9  * k1; c10 = c10 * k2; c11 = c11 * k3;
      c12 = c12 * k0; c13 = c13 * k1; c14 = c14 * k2; c15 = c15 * k3;
    }

    if (is_full) {
      v_f32_st_tnsr((int5){t, 0,  0, 0, 0}, comb_out, c0);
      v_f32_st_tnsr((int5){t, 1,  0, 0, 0}, comb_out, c1);
      v_f32_st_tnsr((int5){t, 2,  0, 0, 0}, comb_out, c2);
      v_f32_st_tnsr((int5){t, 3,  0, 0, 0}, comb_out, c3);
      v_f32_st_tnsr((int5){t, 4,  0, 0, 0}, comb_out, c4);
      v_f32_st_tnsr((int5){t, 5,  0, 0, 0}, comb_out, c5);
      v_f32_st_tnsr((int5){t, 6,  0, 0, 0}, comb_out, c6);
      v_f32_st_tnsr((int5){t, 7,  0, 0, 0}, comb_out, c7);
      v_f32_st_tnsr((int5){t, 8,  0, 0, 0}, comb_out, c8);
      v_f32_st_tnsr((int5){t, 9,  0, 0, 0}, comb_out, c9);
      v_f32_st_tnsr((int5){t, 10, 0, 0, 0}, comb_out, c10);
      v_f32_st_tnsr((int5){t, 11, 0, 0, 0}, comb_out, c11);
      v_f32_st_tnsr((int5){t, 12, 0, 0, 0}, comb_out, c12);
      v_f32_st_tnsr((int5){t, 13, 0, 0, 0}, comb_out, c13);
      v_f32_st_tnsr((int5){t, 14, 0, 0, 0}, comb_out, c14);
      v_f32_st_tnsr((int5){t, 15, 0, 0, 0}, comb_out, c15);
    } else {
      v_f32_st_tnsr_partial((int5){t, 0,  0, 0, 0}, comb_out, c0,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 1,  0, 0, 0}, comb_out, c1,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 2,  0, 0, 0}, comb_out, c2,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 3,  0, 0, 0}, comb_out, c3,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 4,  0, 0, 0}, comb_out, c4,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 5,  0, 0, 0}, comb_out, c5,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 6,  0, 0, 0}, comb_out, c6,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 7,  0, 0, 0}, comb_out, c7,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 8,  0, 0, 0}, comb_out, c8,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 9,  0, 0, 0}, comb_out, c9,  count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 10, 0, 0, 0}, comb_out, c10, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 11, 0, 0, 0}, comb_out, c11, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 12, 0, 0, 0}, comb_out, c12, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 13, 0, 0, 0}, comb_out, c13, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 14, 0, 0, 0}, comb_out, c14, count, 0, 0);
      v_f32_st_tnsr_partial((int5){t, 15, 0, 0, 0}, comb_out, c15, count, 0, 0);
    }
    t += 64;
  } while (t < t_limit);
}
#undef HCN_SINK_LD4_F32

static inline float128 hcn_sq_acc(bfloat128 yb, float128 acc) {
#ifdef __TPC__
  return v_bf16_mac_acc32_b(yb, yb, acc);
#else
  const float128 y = convert_bfloat128_to_float128(yb, 0);
  acc.v1 = v_f32_mac_b(y.v1, y.v1, acc.v1, 0);
  acc.v2 = v_f32_mac_b(y.v2, y.v2, acc.v2, 0);
  return acc;
#endif
}

static inline float64 hcn_all_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

static inline float64 hcn_dg_max_m(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_group_b(x, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m4, 0, 0));
  x = v_f32_max_b(x, v_f32_shuffle_b(x, m2, 0, 0));
  return v_f32_max_b(x, v_f32_shuffle_b(x, m1, 0, 0));
}

static inline float64 hcn_all_max(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0));
  x = v_f32_max_b(x, v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0));
  return hcn_dg_max_m(x, m4, m2, m1);
}

static inline bfloat128 hcn_sanitize_bf16(const bfloat128 v) {
  const ushort128 ab = (ushort128)v & (unsigned short)0x7FFFu;
  return v_bf16_sel_less_u16_b(ab, (unsigned short)0x7F80u, v, (bfloat128)(bf16)0.0f);
}

static inline float64 hcn_sanitize_f32(const float64 v) {
  const uint64 ab = (uint64)v & 0x7FFFFFFFu;
  return v_f32_sel_less_u32_b(ab, 0x7F800000u, v, (float64)0.0f);
}

// Single-rounded FP32 -> round-to-odd BF16 (matching `banz_dsv4_bf16_to_f8_row.c`).
static inline bfloat128 hcn_scale_clamp_rto_bf16(const bfloat128 x, const float64 isc) {
  const float128 f = v_convert_bf16_to_f32_all_b(x);
  const float64 c0 = v_f32_min_b(v_f32_max_b(f.v1 * isc, -240.0f), 240.0f);
  const float64 c1 = v_f32_min_b(v_f32_max_b(f.v2 * isc, -240.0f), 240.0f);
  const uint64 u0  = (uint64)c0;
  const uint64 u1  = (uint64)c1;
  const uint64 r0  = v_u32_sel_eq_u32_b(u0 & 0xFFFFu, 0u, u0, u0 | 0x00010000u);
  const uint64 r1  = v_u32_sel_eq_u32_b(u1 & 0xFFFFu, 0u, u1, u1 | 0x00010000u);
  return convert_float128_to_bfloat128((float128){(float64)r0, (float64)r1}, SW_RZ);
}

// One 64-lane half of the collapse: running sum from +0 (an all -0 column stays +0).
static inline float64 hcn_mix_half(float64 a0, float64 a1, float64 a2, float64 a3, hcn_mix m) {
  const float64 t0 = m.p0 * a0;
  const float64 t1 = m.p1 * a1;
  const float64 t2 = m.p2 * a2;
  const float64 t3 = m.p3 * a3;
  const float64 s0 = 0.0f + t0;
  const float64 s01 = s0 + t1;
  const float64 s012 = s01 + t2;
  return s012 + t3;
}

static inline bfloat128 hcn_y_bf16_one(tensor x, int col, int row, hcn_mix m) {
  if (!m.hc) {
    const int5 at = {col, row, 0, 0, 0};
    return hcn_ld_bf16(at, x);
  }
  const int5 a0 = {col, 0, row, 0, 0};
  const int5 a1 = {col, 1, row, 0, 0};
  const int5 a2 = {col, 2, row, 0, 0};
  const int5 a3 = {col, 3, row, 0, 0};
  const bfloat128 r0 = hcn_ld_bf16(a0, x);
  const bfloat128 r1 = hcn_ld_bf16(a1, x);
  const bfloat128 r2 = hcn_ld_bf16(a2, x);
  const bfloat128 r3 = hcn_ld_bf16(a3, x);
  const float128 x0 = convert_bfloat128_to_float128(r0, 0);
  const float128 x1 = convert_bfloat128_to_float128(r1, 0);
  const float128 x2 = convert_bfloat128_to_float128(r2, 0);
  const float128 x3 = convert_bfloat128_to_float128(r3, 0);
  float128 y;
  y.v1 = hcn_mix_half(x0.v1, x1.v1, x2.v1, x3.v1, m);
  y.v2 = hcn_mix_half(x0.v2, x1.v2, x2.v2, x3.v2, m);
  return convert_float128_to_bfloat128(y, SW_RHNE);
}

// Parallel multi-accumulator sum(y^2) with software-pipelined HBM loads and a single cross-lane
// reduction at the end of the row. Preserves exact 0-ULP accumulation order.
static inline float64 hcn_sumsq(tensor x, int row, int dim, hcn_mix m, int use_cache,
                                uchar256 m4, uchar256 m2, uchar256 m1) {
  float128 ss0, ss1;
  ss0.v1 = 0.0f;
  ss0.v2 = 0.0f;
  ss1.v1 = 0.0f;
  ss1.v2 = 0.0f;
  if (!m.hc) {
    float128 ss2, ss3;
    ss2.v1 = 0.0f;
    ss2.v2 = 0.0f;
    ss3.v1 = 0.0f;
    ss3.v2 = 0.0f;
    int col = 0;
#define HCN_SUMSQ_1S_PIPE(CACHE_Y) do {                                        \
      if (dim >= 512) {                                                        \
        bfloat128 b0 = hcn_ld_bf16((int5){0, row, 0, 0, 0}, x);                \
        bfloat128 b1 = hcn_ld_bf16((int5){128, row, 0, 0, 0}, x);              \
        bfloat128 b2 = hcn_ld_bf16((int5){256, row, 0, 0, 0}, x);              \
        bfloat128 b3 = hcn_ld_bf16((int5){384, row, 0, 0, 0}, x);              \
        for (; col + 1024 <= dim; col += 512) {                                \
          const int nc = col + 512;                                            \
          const bfloat128 n0 = hcn_ld_bf16((int5){nc, row, 0, 0, 0}, x);       \
          const bfloat128 n1 = hcn_ld_bf16((int5){nc + 128, row, 0, 0, 0}, x); \
          const bfloat128 n2 = hcn_ld_bf16((int5){nc + 256, row, 0, 0, 0}, x); \
          const bfloat128 n3 = hcn_ld_bf16((int5){nc + 384, row, 0, 0, 0}, x); \
          if (CACHE_Y) {                                                       \
            const int ci = col >> 7;                                           \
            g_hcn_y[ci]     = b0;                                              \
            g_hcn_y[ci + 1] = b1;                                              \
            g_hcn_y[ci + 2] = b2;                                              \
            g_hcn_y[ci + 3] = b3;                                              \
          }                                                                    \
          ss0 = hcn_sq_acc(b0, ss0);                                           \
          ss1 = hcn_sq_acc(b1, ss1);                                           \
          ss2 = hcn_sq_acc(b2, ss2);                                           \
          ss3 = hcn_sq_acc(b3, ss3);                                           \
          b0 = n0; b1 = n1; b2 = n2; b3 = n3;                                  \
        }                                                                      \
        if (CACHE_Y) {                                                         \
          const int ci = col >> 7;                                             \
          g_hcn_y[ci]     = b0;                                                \
          g_hcn_y[ci + 1] = b1;                                                \
          g_hcn_y[ci + 2] = b2;                                                \
          g_hcn_y[ci + 3] = b3;                                                \
        }                                                                      \
        ss0 = hcn_sq_acc(b0, ss0);                                             \
        ss1 = hcn_sq_acc(b1, ss1);                                             \
        ss2 = hcn_sq_acc(b2, ss2);                                             \
        ss3 = hcn_sq_acc(b3, ss3);                                             \
        col += 512;                                                            \
      }                                                                        \
    } while (0)
    if (use_cache) {
      HCN_SUMSQ_1S_PIPE(1);
    }
#undef HCN_SUMSQ_1S_PIPE
    for (; col < dim; col += 128) {
      const bfloat128 b0 = hcn_ld_bf16((int5){col, row, 0, 0, 0}, x);
      if (use_cache) g_hcn_y[col >> 7] = b0;
      ss0 = hcn_sq_acc(b0, ss0);
    }
    const float64 s01 = (ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2);
    const float64 s23 = (ss2.v1 + ss2.v2) + (ss3.v1 + ss3.v2);
    return hcn_all_add(s01 + s23, m4, m2, m1);
  }

  // 4-copy hyper-connection collapse: software-pipelined 2-chunk (256-elem) loop keeps
  // 16 HBM cachelines in flight per TPC while hiding load + VPU latencies.
  int col = 0;
#define HCN_SUMSQ_HC_COMPUTE(C_OFF, A0, B0, A1, B1, A2, B2, A3, B3, CACHE_Y) do { \
    const float128 fa0 = convert_bfloat128_to_float128((A0), 0);               \
    const float128 fb0 = convert_bfloat128_to_float128((B0), 0);               \
    float128 ya, yb;                                                           \
    ya.v1 = 0.0f + (m.p0 * fa0.v1);                                            \
    ya.v2 = 0.0f + (m.p0 * fa0.v2);                                            \
    yb.v1 = 0.0f + (m.p0 * fb0.v1);                                            \
    yb.v2 = 0.0f + (m.p0 * fb0.v2);                                            \
    const float128 fa1 = convert_bfloat128_to_float128((A1), 0);               \
    const float128 fb1 = convert_bfloat128_to_float128((B1), 0);               \
    ya.v1 = ya.v1 + (m.p1 * fa1.v1);                                           \
    ya.v2 = ya.v2 + (m.p1 * fa1.v2);                                           \
    yb.v1 = yb.v1 + (m.p1 * fb1.v1);                                           \
    yb.v2 = yb.v2 + (m.p1 * fb1.v2);                                           \
    const float128 fa2 = convert_bfloat128_to_float128((A2), 0);               \
    const float128 fb2 = convert_bfloat128_to_float128((B2), 0);               \
    ya.v1 = ya.v1 + (m.p2 * fa2.v1);                                           \
    ya.v2 = ya.v2 + (m.p2 * fa2.v2);                                           \
    yb.v1 = yb.v1 + (m.p2 * fb2.v1);                                           \
    yb.v2 = yb.v2 + (m.p2 * fb2.v2);                                           \
    const float128 fa3 = convert_bfloat128_to_float128((A3), 0);               \
    const float128 fb3 = convert_bfloat128_to_float128((B3), 0);               \
    ya.v1 = ya.v1 + (m.p3 * fa3.v1);                                           \
    ya.v2 = ya.v2 + (m.p3 * fa3.v2);                                           \
    yb.v1 = yb.v1 + (m.p3 * fb3.v1);                                           \
    yb.v2 = yb.v2 + (m.p3 * fb3.v2);                                           \
    const bfloat128 yba = convert_float128_to_bfloat128(ya, SW_RHNE);          \
    const bfloat128 ybb = convert_float128_to_bfloat128(yb, SW_RHNE);          \
    if (CACHE_Y) {                                                             \
      const int ci = (C_OFF) >> 7;                                             \
      g_hcn_y[ci]     = yba;                                                   \
      g_hcn_y[ci + 1] = ybb;                                                   \
    }                                                                          \
    ss0 = hcn_sq_acc(yba, ss0);                                                \
    ss1 = hcn_sq_acc(ybb, ss1);                                                \
  } while (0)

#define HCN_SUMSQ_HC_PIPE(CACHE_Y) do {                                        \
    if (dim >= 256) {                                                          \
      int5 c0 = {0, 0, row, 0, 0};                                             \
      int5 c1 = {0, 1, row, 0, 0};                                             \
      int5 c2 = {0, 2, row, 0, 0};                                             \
      int5 c3 = {0, 3, row, 0, 0};                                             \
      bfloat128 a0 = hcn_ld_bf16(c0, x); c0[0] += 128;                         \
      bfloat128 b0 = hcn_ld_bf16(c0, x); c0[0] += 128;                         \
      bfloat128 a1 = hcn_ld_bf16(c1, x); c1[0] += 128;                         \
      bfloat128 b1 = hcn_ld_bf16(c1, x); c1[0] += 128;                         \
      bfloat128 a2 = hcn_ld_bf16(c2, x); c2[0] += 128;                         \
      bfloat128 b2 = hcn_ld_bf16(c2, x); c2[0] += 128;                         \
      bfloat128 a3 = hcn_ld_bf16(c3, x); c3[0] += 128;                         \
      bfloat128 b3 = hcn_ld_bf16(c3, x); c3[0] += 128;                         \
      for (; col + 512 <= dim; col += 256) {                                   \
        const bfloat128 na0 = hcn_ld_bf16(c0, x); c0[0] += 128;                \
        const bfloat128 nb0 = hcn_ld_bf16(c0, x); c0[0] += 128;                \
        const float128 fa0 = convert_bfloat128_to_float128(a0, 0);             \
        const float128 fb0 = convert_bfloat128_to_float128(b0, 0);             \
        const bfloat128 na1 = hcn_ld_bf16(c1, x); c1[0] += 128;                \
        const bfloat128 nb1 = hcn_ld_bf16(c1, x); c1[0] += 128;                \
        const float128 fa1 = convert_bfloat128_to_float128(a1, 0);             \
        const float128 fb1 = convert_bfloat128_to_float128(b1, 0);             \
        const float64 t0a1 = m.p0 * fa0.v1, t0a2 = m.p0 * fa0.v2;              \
        const float64 t0b1 = m.p0 * fb0.v1, t0b2 = m.p0 * fb0.v2;              \
        const float64 t1a1 = m.p1 * fa1.v1, t1a2 = m.p1 * fa1.v2;              \
        const float64 t1b1 = m.p1 * fb1.v1, t1b2 = m.p1 * fb1.v2;              \
        const bfloat128 na2 = hcn_ld_bf16(c2, x); c2[0] += 128;                \
        const bfloat128 nb2 = hcn_ld_bf16(c2, x); c2[0] += 128;                \
        const float128 fa2 = convert_bfloat128_to_float128(a2, 0);             \
        const float128 fb2 = convert_bfloat128_to_float128(b2, 0);             \
        float128 ya, yb;                                                       \
        ya.v1 = (0.0f + t0a1) + t1a1;                                          \
        ya.v2 = (0.0f + t0a2) + t1a2;                                          \
        yb.v1 = (0.0f + t0b1) + t1b1;                                          \
        yb.v2 = (0.0f + t0b2) + t1b2;                                          \
        const bfloat128 na3 = hcn_ld_bf16(c3, x); c3[0] += 128;                \
        const bfloat128 nb3 = hcn_ld_bf16(c3, x); c3[0] += 128;                \
        const float128 fa3 = convert_bfloat128_to_float128(a3, 0);             \
        const float128 fb3 = convert_bfloat128_to_float128(b3, 0);             \
        const float64 t2a1 = m.p2 * fa2.v1, t2a2 = m.p2 * fa2.v2;              \
        const float64 t2b1 = m.p2 * fb2.v1, t2b2 = m.p2 * fb2.v2;              \
        const float64 t3a1 = m.p3 * fa3.v1, t3a2 = m.p3 * fa3.v2;              \
        const float64 t3b1 = m.p3 * fb3.v1, t3b2 = m.p3 * fb3.v2;              \
        ya.v1 = (ya.v1 + t2a1) + t3a1;                                         \
        ya.v2 = (ya.v2 + t2a2) + t3a2;                                         \
        yb.v1 = (yb.v1 + t2b1) + t3b1;                                         \
        yb.v2 = (yb.v2 + t2b2) + t3b2;                                         \
        const bfloat128 yba = convert_float128_to_bfloat128(ya, SW_RHNE);      \
        const bfloat128 ybb = convert_float128_to_bfloat128(yb, SW_RHNE);      \
        if (CACHE_Y) {                                                         \
          const int ci = col >> 7;                                             \
          g_hcn_y[ci]     = yba;                                               \
          g_hcn_y[ci + 1] = ybb;                                               \
        }                                                                      \
        ss0 = hcn_sq_acc(yba, ss0);                                            \
        ss1 = hcn_sq_acc(ybb, ss1);                                            \
        a0 = na0; b0 = nb0; a1 = na1; b1 = nb1;                                \
        a2 = na2; b2 = nb2; a3 = na3; b3 = nb3;                                \
      }                                                                        \
      HCN_SUMSQ_HC_COMPUTE(col, a0, b0, a1, b1, a2, b2, a3, b3, CACHE_Y);      \
      col += 256;                                                              \
    }                                                                          \
  } while (0)

  if (use_cache) {
    HCN_SUMSQ_HC_PIPE(1);
  }
#undef HCN_SUMSQ_HC_PIPE
#undef HCN_SUMSQ_HC_COMPUTE
  for (; col < dim; col += 128) {
    const bfloat128 yba = hcn_y_bf16_one(x, col, row, m);
    if (use_cache) g_hcn_y[col >> 7] = yba;
    ss0 = hcn_sq_acc(yba, ss0);
  }
  return hcn_all_add((ss0.v1 + ss0.v2) + (ss1.v1 + ss1.v2), m4, m2, m1);
}

// Next float up or down of a positive finite x.
static inline float64 hcn_up(float64 x) { return (float64)((uint64)x + 1u); }
static inline float64 hcn_dn(float64 x) { return (float64)((uint64)x - 1u); }

// RN(a / d) for finite a >= 0 and an integer d in [1, 2^24); +inf stays +inf.
static inline float64 hcn_div_rn(float64 a, float64 d, float64 r) {
  const float64 q0 = a * r;
  const float64 q = v_f32_mac_b(v_f32_mac_b(-q0, d, a, 0), r, q0, 0);
  const float64 up = hcn_up(q);
  const float64 dn = hcn_dn(q);
  const float64 e = v_f32_mac_b(-q, d, a, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, d * ((up - q) * 0.5f), up, q);
  const float64 rn = v_f32_sel_less_f32_b(e, -(d * ((q - dn) * 0.5f)), dn, pick);
  return v_f32_sel_eq_u32_b((uint64)a, 0x7F800000u, a, rn);
}

// RN(sqrt(v)) for v in [2^-80, 2^126].
static inline float64 hcn_sqrt_rn(float64 v, float64 y) {
  const float64 h = 0.5f * y;
  const float64 s0 = v * y;
  const float64 s = v_f32_mac_b(v_f32_mac_b(-s0, s0, v, 0), h, s0, 0);
  const float64 up = hcn_up(s);
  const float64 dn = hcn_dn(s);
  const float64 pick = v_f32_sel_grt_f32_b(v_f32_mac_b(-s, up, v, 0), 0.0f, up, s);
  return v_f32_sel_leq_f32_b(v_f32_mac_b(-s, dn, v, 0), 0.0f, dn, pick);
}

// RN(1 / s) for s in [2^-100, 2^100].
static inline float64 hcn_rcp_rn(float64 s, float64 r0) {
  const float64 r = v_f32_mac_b(v_f32_mac_b(-s, r0, 1.0f, 0), r0, r0, 0);
  const float64 up = hcn_up(r);
  const float64 dn = hcn_dn(r);
  const float64 e = v_f32_mac_b(-s, r, 1.0f, 0);
  const float64 pick = v_f32_sel_grt_f32_b(e, s * ((up - r) * 0.5f), up, r);
  return v_f32_sel_less_f32_b(e, -(s * ((r - dn) * 0.5f)), dn, pick);
}

// Fast positive rsqrt seed (3 NR steps -> <= 1 ULP across [2^-126, 2^126]), reused as BOTH
// hcn_sqrt_rn's rsqrt seed AND hcn_rcp_rn's 1/s seed (cuts redundant tpc_rcp_nonneg_f32(s) while
// preserving 0-ULP IEEE-exact 1/sqrt(ms + eps)).
static inline float64 hcn_rsqrt_seed(float64 v) {
  const uint64 vb = (uint64)v;
  const float64 safe = v_f32_sel_grt_f32_b(v, 0.0f, v_f32_sel_eq_u32_b(vb, 0x7F800000u, 1.0f, v), 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return y;
}

// rsqrt(mean(y^2) + eps) of the row, in every lane: rstd 0 when the sum overflows (1 / sqrt(inf)).
static inline float64 hcn_rstd(float64 sumsq, float64 d, float64 inv_d_seed, float eps) {
  const float64 ms = hcn_div_rn(sumsq, d, inv_d_seed);
#ifdef __TPC__
  const float64 v = v_f32_add_b(ms, eps);
#else
  const float64 v = ms + eps;
#endif
  const float64 y = hcn_rsqrt_seed(v);
  const float64 s = hcn_sqrt_rn(v, y);
  const float64 r = hcn_rcp_rn(s, y);
  const float64 r_fin = v_f32_sel_eq_f32_b(v, 0.0f, (float64)(uint64)0x7F800000u, r);
  return v_f32_sel_eq_u32_b((uint64)v, 0x7F800000u, 0.0f, r_fin);
}

// Fast 0-ULP bit-exact OCP E4M3FN rounding (|v| <= 448, ties to even, subnormals kept):
// masks exponent in-place (avoids shr 23 + sel + shl 23).
static inline float64 hcn_round_e4m3(float64 v) {
  const uint64 vb = (uint64)v;
  const uint64 ab = vb & 0x7FFFFFFFu;
  const uint64 exp_m = v_u32_max_b(ab & 0x7F800000u, 0x3C800000u);
  const float64 magic = (float64)(exp_m + 0x0A400000u);
  const float64 up = (float64)ab + magic;
  const float64 r = up - magic;
  return (float64)((uint64)r | (vb & 0x80000000u));
}

static inline bfloat128 hcn_q32_one(bfloat128 nb, uchar256 m4, uchar256 m2, uchar256 m1) {
  const float128 f = convert_bfloat128_to_float128(nb, 0);
  const float64 amax = hcn_dg_max_m(v_f32_max_b(v_f32_abs_b(f.v1), v_f32_abs_b(f.v2)), m4, m2, m1);
  const uint64 tb = (uint64)(v_f32_max_b(amax, 1e-4f) * (1.0f / 448.0f));
  const uint64 sc_u = (tb + 0x007FFFFFu) & 0x7F800000u;
  const float64 s = (float64)sc_u;
  const float64 inv = (float64)(0x7F000000u - sc_u);
  float128 q;
  q.v1 = hcn_round_e4m3(v_f32_min_b(v_f32_max_b(f.v1 * inv, -448.0f), 448.0f)) * s;
  q.v2 = hcn_round_e4m3(v_f32_min_b(v_f32_max_b(f.v2 * inv, -448.0f), 448.0f)) * s;
  return convert_float128_to_bfloat128(q, SW_RHNE);
}

static inline void hcn_write(tensor x, tensor weight, tensor out, tensor out_q, int row, int dim, int flags,
                             float64 rstd, hcn_mix m, int use_cache, int use_w_cache,
                             uchar256 m4, uchar256 m2, uchar256 m1) {
  const int do_out = flags & 2;
  const int do_q = flags & 4;
  int col = 0;

  // 4-way interleaved (512 elems/iter) Q32 butterfly max + 3-op ceil-pow2 scale + in-place E4M3 round:
  // saturates all 4 Gaudi 2 VPU pipeline stages with zero NOP bubbles while preserving 0-ULP math.
#define HCN_Q32_4WAY(NB0, NB1, NB2, NB3, AT0, AT1, AT2, AT3) do {                             \
    const float128 f0 = convert_bfloat128_to_float128((NB0), 0);                              \
    const float128 f1 = convert_bfloat128_to_float128((NB1), 0);                              \
    const float128 f2 = convert_bfloat128_to_float128((NB2), 0);                              \
    const float128 f3 = convert_bfloat128_to_float128((NB3), 0);                              \
    float64 am0 = v_f32_max_b(v_f32_abs_b(f0.v1), v_f32_abs_b(f0.v2));                        \
    float64 am1 = v_f32_max_b(v_f32_abs_b(f1.v1), v_f32_abs_b(f1.v2));                        \
    float64 am2 = v_f32_max_b(v_f32_abs_b(f2.v1), v_f32_abs_b(f2.v2));                        \
    float64 am3 = v_f32_max_b(v_f32_abs_b(f3.v1), v_f32_abs_b(f3.v2));                        \
    am0 = v_f32_max_b(am0, v_f32_mov_group_b(am0, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));            \
    am1 = v_f32_max_b(am1, v_f32_mov_group_b(am1, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));            \
    am2 = v_f32_max_b(am2, v_f32_mov_group_b(am2, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));            \
    am3 = v_f32_max_b(am3, v_f32_mov_group_b(am3, 0xFFFFFFFFu, DSV4_SWAP_GRP, 0));            \
    am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m4, 0, 0));                                   \
    am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m4, 0, 0));                                   \
    am2 = v_f32_max_b(am2, v_f32_shuffle_b(am2, m4, 0, 0));                                   \
    am3 = v_f32_max_b(am3, v_f32_shuffle_b(am3, m4, 0, 0));                                   \
    am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m2, 0, 0));                                   \
    am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m2, 0, 0));                                   \
    am2 = v_f32_max_b(am2, v_f32_shuffle_b(am2, m2, 0, 0));                                   \
    am3 = v_f32_max_b(am3, v_f32_shuffle_b(am3, m2, 0, 0));                                   \
    am0 = v_f32_max_b(am0, v_f32_shuffle_b(am0, m1, 0, 0));                                   \
    am1 = v_f32_max_b(am1, v_f32_shuffle_b(am1, m1, 0, 0));                                   \
    am2 = v_f32_max_b(am2, v_f32_shuffle_b(am2, m1, 0, 0));                                   \
    am3 = v_f32_max_b(am3, v_f32_shuffle_b(am3, m1, 0, 0));                                   \
    const uint64 tb0 = (uint64)(v_f32_max_b(am0, 1e-4f) * (1.0f / 448.0f));                   \
    const uint64 tb1 = (uint64)(v_f32_max_b(am1, 1e-4f) * (1.0f / 448.0f));                   \
    const uint64 tb2 = (uint64)(v_f32_max_b(am2, 1e-4f) * (1.0f / 448.0f));                   \
    const uint64 tb3 = (uint64)(v_f32_max_b(am3, 1e-4f) * (1.0f / 448.0f));                   \
    const uint64 su0 = (tb0 + 0x007FFFFFu) & 0x7F800000u;                                     \
    const uint64 su1 = (tb1 + 0x007FFFFFu) & 0x7F800000u;                                     \
    const uint64 su2 = (tb2 + 0x007FFFFFu) & 0x7F800000u;                                     \
    const uint64 su3 = (tb3 + 0x007FFFFFu) & 0x7F800000u;                                     \
    const float64 sc0 = (float64)su0, inv0 = (float64)(0x7F000000u - su0);                    \
    const float64 sc1 = (float64)su1, inv1 = (float64)(0x7F000000u - su1);                    \
    const float64 sc2 = (float64)su2, inv2 = (float64)(0x7F000000u - su2);                    \
    const float64 sc3 = (float64)su3, inv3 = (float64)(0x7F000000u - su3);                    \
    const float64 v0a = v_f32_min_b(v_f32_max_b(f0.v1 * inv0, -448.0f), 448.0f);              \
    const float64 v0b = v_f32_min_b(v_f32_max_b(f0.v2 * inv0, -448.0f), 448.0f);              \
    const float64 v1a = v_f32_min_b(v_f32_max_b(f1.v1 * inv1, -448.0f), 448.0f);              \
    const float64 v1b = v_f32_min_b(v_f32_max_b(f1.v2 * inv1, -448.0f), 448.0f);              \
    float128 q0, q1;                                                                          \
    q0.v1 = hcn_round_e4m3(v0a) * sc0;                                                        \
    q0.v2 = hcn_round_e4m3(v0b) * sc0;                                                        \
    q1.v1 = hcn_round_e4m3(v1a) * sc1;                                                        \
    q1.v2 = hcn_round_e4m3(v1b) * sc1;                                                        \
    v_bf16_st_tnsr((AT0), out_q, convert_float128_to_bfloat128(q0, SW_RHNE));                 \
    v_bf16_st_tnsr((AT1), out_q, convert_float128_to_bfloat128(q1, SW_RHNE));                 \
    const float64 v2a = v_f32_min_b(v_f32_max_b(f2.v1 * inv2, -448.0f), 448.0f);              \
    const float64 v2b = v_f32_min_b(v_f32_max_b(f2.v2 * inv2, -448.0f), 448.0f);              \
    const float64 v3a = v_f32_min_b(v_f32_max_b(f3.v1 * inv3, -448.0f), 448.0f);              \
    const float64 v3b = v_f32_min_b(v_f32_max_b(f3.v2 * inv3, -448.0f), 448.0f);              \
    float128 q2, q3;                                                                          \
    q2.v1 = hcn_round_e4m3(v2a) * sc2;                                                        \
    q2.v2 = hcn_round_e4m3(v2b) * sc2;                                                        \
    q3.v1 = hcn_round_e4m3(v3a) * sc3;                                                        \
    q3.v2 = hcn_round_e4m3(v3b) * sc3;                                                        \
    v_bf16_st_tnsr((AT2), out_q, convert_float128_to_bfloat128(q2, SW_RHNE));                 \
    v_bf16_st_tnsr((AT3), out_q, convert_float128_to_bfloat128(q3, SW_RHNE));                 \
  } while (0)

  if (use_cache && dim >= 512) {
    // Unified 4-way (512-elem) cached-Y path for both VLM-cached weights (multi-row) and
    // 2-deep software-pipelined streaming weights (single-row): single HCN_Q32_4WAY site in .text.
    int5 wc = {0, 0, 0, 0, 0};
    bfloat128 wb0, wb1, wb2, wb3;
    if (!use_w_cache) {
      wb0 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
      wb1 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
      wb2 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
      wb3 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
    }
    #pragma clang loop unroll(disable)
    for (; col + 512 <= dim; col += 512) {
      const int ci = col >> 7;
      if (use_w_cache) {
        wb0 = g_hcn_w[ci];
        wb1 = g_hcn_w[ci + 1];
        wb2 = g_hcn_w[ci + 2];
        wb3 = g_hcn_w[ci + 3];
      }
      const bfloat128 yb0 = g_hcn_y[ci];
      const bfloat128 yb1 = g_hcn_y[ci + 1];
      const bfloat128 yb2 = g_hcn_y[ci + 2];
      const bfloat128 yb3 = g_hcn_y[ci + 3];
      const float128 y0 = convert_bfloat128_to_float128(yb0, 0);
      const float128 y1 = convert_bfloat128_to_float128(yb1, 0);
      const float128 w0 = convert_bfloat128_to_float128(wb0, 0);
      const float128 w1 = convert_bfloat128_to_float128(wb1, 0);
      float128 n0, n1;
      n0.v1 = w0.v1 * (y0.v1 * rstd);
      n0.v2 = w0.v2 * (y0.v2 * rstd);
      n1.v1 = w1.v1 * (y1.v1 * rstd);
      n1.v2 = w1.v2 * (y1.v2 * rstd);
      const bfloat128 nb0 = convert_float128_to_bfloat128(n0, SW_RHNE);
      const bfloat128 nb1 = convert_float128_to_bfloat128(n1, SW_RHNE);
      const int5 at0 = {col, row, 0, 0, 0};
      const int5 at1 = {col + 128, row, 0, 0, 0};
      if (do_out) {
        v_bf16_st_tnsr(at0, out, nb0);
        v_bf16_st_tnsr(at1, out, nb1);
      }
      const float128 y2 = convert_bfloat128_to_float128(yb2, 0);
      const float128 y3 = convert_bfloat128_to_float128(yb3, 0);
      const float128 w2 = convert_bfloat128_to_float128(wb2, 0);
      const float128 w3 = convert_bfloat128_to_float128(wb3, 0);
      if (!use_w_cache && col + 1024 <= dim) {
        wb0 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
        wb1 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
        wb2 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
        wb3 = v_bf16_ld_tnsr_b(wc, weight); wc[0] += 128;
      }
      float128 n2, n3;
      n2.v1 = w2.v1 * (y2.v1 * rstd);
      n2.v2 = w2.v2 * (y2.v2 * rstd);
      n3.v1 = w3.v1 * (y3.v1 * rstd);
      n3.v2 = w3.v2 * (y3.v2 * rstd);
      const bfloat128 nb2 = convert_float128_to_bfloat128(n2, SW_RHNE);
      const bfloat128 nb3 = convert_float128_to_bfloat128(n3, SW_RHNE);
      const int5 at2 = {col + 256, row, 0, 0, 0};
      const int5 at3 = {col + 384, row, 0, 0, 0};
      if (do_out) {
        v_bf16_st_tnsr(at2, out, nb2);
        v_bf16_st_tnsr(at3, out, nb3);
      }
      if (do_q) {
        HCN_Q32_4WAY(nb0, nb1, nb2, nb3, at0, at1, at2, at3);
      }
    }
  }
#undef HCN_Q32_4WAY

  for (; col < dim; col += 128) {
    const int ci = col >> 7;
    bfloat128 yb, wb;
    if (use_cache) {
      yb = g_hcn_y[ci];
    } else {
      yb = hcn_y_bf16_one(x, col, row, m);
    }
    if (use_w_cache) {
      wb = g_hcn_w[ci];
    } else {
      wb = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    }
    const float128 y = convert_bfloat128_to_float128(yb, 0);
    const float128 w = convert_bfloat128_to_float128(wb, 0);
    float128 n;
    n.v1 = w.v1 * (y.v1 * rstd);
    n.v2 = w.v2 * (y.v2 * rstd);
    const bfloat128 nb = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (do_out) v_bf16_st_tnsr(at, out, nb);
    if (do_q) v_bf16_st_tnsr(at, out_q, hcn_q32_one(nb, m4, m2, m1));
  }
}

#ifdef __TPC__
// Fused RMSNorm + Q32 UE8M0 fake-quant + dynamic per-row FP8_143 + FP32 row_scale (flags bit 3 or bit 5).
// Reuses `g_hcn_y` in-place (0 extra VLM bytes!) for 1-pass HBM emission on all D <= 8192.
// - When `(flags & 32) != 0` (dual FP8): writes BF16 Q32 to `out_q` iff `(flags & 4) != 0 && !(flags & 8)`,
//   and writes `FP8_143` (plane z=0) + 4-byte FP32 `row_scale[row]` (plane z=1 at `(rs_col, rs_row, 1, 0, 0)`)
//   to trailing T12 `out_f8` (`FP8_143 [D, R, 2]`).
// - When `(flags & 32) == 0` (flags bit 3): writes `FP8_143` + `row_scale[row]` directly to `out_q` and
//   never touches `out_f8`.
// Always writes BF16 `out` iff `(flags & 2) != 0`.
static inline void hcn_write_f8(tensor weight, tensor out, tensor out_q, tensor out_f8,
                                int row, int dim, int flags, float64 rstd,
                                int use_cache, int use_w_cache,
                                int rs_col, int rs_row,
                                uchar256 m4, uchar256 m2, uchar256 m1) {
  if (!use_cache) return;
  const int do_out     = flags & 2;
  const int do_q_bf16  = (flags & 4) && !(flags & 8);
  const int do_dual_f8 = flags & 32;
  bfloat128 vmax_bf = (bfloat128)(bf16)0.0f;

  #pragma clang loop unroll(disable)
  for (int col = 0; col < dim; col += 128) {
    const int ci = col >> 7;
    const bfloat128 yb = g_hcn_y[ci];
    const bfloat128 wb = use_w_cache ? g_hcn_w[ci] : v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    const float128 y = convert_bfloat128_to_float128(yb, 0);
    const float128 w = convert_bfloat128_to_float128(wb, 0);
    float128 n;
    n.v1 = w.v1 * (y.v1 * rstd);
    n.v2 = w.v2 * (y.v2 * rstd);
    const bfloat128 nb = convert_float128_to_bfloat128(n, SW_RHNE);
    const int5 at = {col, row, 0, 0, 0};
    if (do_out) v_bf16_st_tnsr(at, out, nb);
    const bfloat128 qb = hcn_q32_one(nb, m4, m2, m1);
    if (do_q_bf16) v_bf16_st_tnsr(at, out_q, qb);
    const bfloat128 qbs = hcn_sanitize_bf16(qb);
    g_hcn_y[ci] = qbs;
    vmax_bf = v_bf16_max_b(vmax_bf, v_bf16_abs_b(qbs));
  }

  const float128 vf  = v_convert_bf16_to_f32_all_b(vmax_bf);
  const float64 amax = hcn_sanitize_f32(hcn_all_max(v_f32_max_b(vf.v1, vf.v2), m4, m2, m1));
  const float64 sc   = v_f32_max_b(amax, 1.0e-30f) * (1.0f / 240.0f);
  const float64 isc  = tpc_rcp_nonneg_f32(sc);
  if (do_dual_f8) {
    v_f8_st_tnsr_partial((int5){rs_col, rs_row, 1, 0, 0}, out_f8, (minifloat256)sc, 3, 0, 0);
  } else {
    v_f8_st_tnsr_partial((int5){rs_col, rs_row, 1, 0, 0}, out_q, (minifloat256)sc, 3, 0, 0);
  }

  int col = 0;
  int vi  = 0;
  #pragma clang loop unroll(disable)
  for (; col + 256 <= dim; col += 256, vi += 2) {
    const bfloat128 q0    = hcn_scale_clamp_rto_bf16(g_hcn_y[vi], isc);
    const bfloat128 q1    = hcn_scale_clamp_rto_bf16(g_hcn_y[vi + 1], isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (do_dual_f8) {
      v_f8_st_tnsr((int5){col, row, 0, 0, 0}, out_f8, mf, 0);
    } else {
      v_f8_st_tnsr((int5){col, row, 0, 0, 0}, out_q, mf, 0);
    }
  }
  if (col < dim) {
    const bfloat128 q0    = hcn_scale_clamp_rto_bf16(g_hcn_y[vi], isc);
    const minifloat256 mf = convert_bfloat256_to_minifloat256(
        (bfloat256){q0, q0}, SW_LINEAR | SW_RHNE | SW_CLIP_FP);
    if (do_dual_f8) {
      v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, out_f8, mf, 127, 0, 0);
    } else {
      v_f8_st_tnsr_partial((int5){col, row, 0, 0, 0}, out_q, mf, 127, 0, 0);
    }
  }
}
#endif

#ifndef BANZ_HCN_NO_MAIN
void main(tensor x, tensor pre, tensor weight, tensor out, tensor out_q,
          tensor mixes_t, tensor ms, tensor scale, tensor base,
          tensor pre_out, tensor post_out, tensor comb_out,
          tensor out_f8,
          float eps, int flags,
          float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps,
          float post_mult, int sinkhorn_iters) {
  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int dim = get_dim_size(weight, 0);
  const int rows = get_dim_size(out_q, 1);
  const int r_beg = begin[0] > 0 ? begin[0] : 0;
  const int r_end = end[0] < rows ? end[0] : rows;
  if (r_beg >= r_end || dim <= 0) return;
  if (flags & 16) {
    hcn_run_sinkhorn(mixes_t, ms, scale, base, pre_out, post_out, comb_out,
                     rows, r_beg, r_end,
                     rms_eps, hc_pre_eps, hc_sinkhorn_eps, post_mult, sinkhorn_iters);
  }
  const int do_any_f8 = (flags & (8 | 32));
  const int use_cache = (dim <= HCN_VLM_MAX_CHUNKS * 128);
  const int use_w_cache = (r_beg + 1 < r_end && use_cache);
  if (use_w_cache) {
    int col = 0;
    for (; col + 512 <= dim; col += 512) {
      const bfloat128 w0 = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
      const bfloat128 w1 = v_bf16_ld_tnsr_b((int5){col + 128, 0, 0, 0, 0}, weight);
      const bfloat128 w2 = v_bf16_ld_tnsr_b((int5){col + 256, 0, 0, 0, 0}, weight);
      const bfloat128 w3 = v_bf16_ld_tnsr_b((int5){col + 384, 0, 0, 0, 0}, weight);
      const int ci = col >> 7;
      g_hcn_w[ci]     = w0;
      g_hcn_w[ci + 1] = w1;
      g_hcn_w[ci + 2] = w2;
      g_hcn_w[ci + 3] = w3;
    }
    for (; col < dim; col += 128) {
      g_hcn_w[col >> 7] = v_bf16_ld_tnsr_b((int5){col, 0, 0, 0, 0}, weight);
    }
  }
  const float d_scalar = (float)dim;
  const float64 d_vec = d_scalar;
  const float64 inv_d_seed = tpc_rcp_nonneg_f32(d_vec);
  const uchar256 m4 = dsv4_xor_mask(4u);
  const uchar256 m2 = dsv4_xor_mask(2u);
  const uchar256 m1 = dsv4_xor_mask(1u);
  int rs_row = 0;
  int rs_col = r_beg << 2;
  if (do_any_f8) {
    #pragma clang loop unroll(disable)
    while (rs_col >= dim) {
      rs_col -= dim;
      rs_row += 1;
    }
  }
  for (int row = r_beg; row < r_end; ++row) {
    hcn_mix m = {1.0f, 0.0f, 0.0f, 0.0f, flags & 1};
    if (m.hc) {
      const int5 a0 = {row, 0, 0, 0, 0}, a1 = {row, 1, 0, 0, 0}, a2 = {row, 2, 0, 0, 0}, a3 = {row, 3, 0, 0, 0};
      m.p0 = s_f32_ld_g(gen_addr(a0, pre));
      m.p1 = s_f32_ld_g(gen_addr(a1, pre));
      m.p2 = s_f32_ld_g(gen_addr(a2, pre));
      m.p3 = s_f32_ld_g(gen_addr(a3, pre));
    }
    const float64 sumsq = hcn_sumsq(x, row, dim, m, use_cache, m4, m2, m1);
    const float64 rstd = hcn_rstd(sumsq, d_vec, inv_d_seed, eps);
    if (do_any_f8 && use_cache) {
#ifdef __TPC__
      hcn_write_f8(weight, out, out_q, out_f8, row, dim, flags, rstd, use_cache, use_w_cache,
                   rs_col, rs_row, m4, m2, m1);
#else
      (void)out_f8;
      hcn_write(x, weight, out, out_q, row, dim, flags, rstd, m, use_cache, use_w_cache, m4, m2, m1);
#endif
      rs_col += 4;
      if (rs_col >= dim) {
        rs_col -= dim;
        rs_row += 1;
      }
    } else {
      hcn_write(x, weight, out, out_q, row, dim, flags, rstd, m, use_cache, use_w_cache, m4, m2, m1);
    }
  }
}
#endif
