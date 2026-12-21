// Banz F1 Engine: DeepSeek V4.1 MoE combine in FP32, in the order of the 1214 reference.
//
// mode 0 (rank partial): y[:, n] = sum of f32(route_out[:, slot_row[k, n]]) over the token's local slots, added in
//        ascending expert id from y = 0, exactly as MoE.forward's expert loop (`y[idx] += expert(...)`). The routing
//        weight is already inside route_out (it multiplies the SwiGLU output before w2).
// mode 1 (after the FP32 all-reduce of y): out[:, n] = bf16(y[:, n] + f32(shared[:, n])).
// mode 17 (1 | 16, Direct-RX fused TP4 reduce + shared add):
//        out[:, n] = bf16((((y[:, n] + rx0[:, n]) + rx1[:, n]) + rx2[:, n]) + f32(shared[:, n])).
//        Strict left-associative FP32 `v_f32_add_b` order matches `banz_fp32_sum4_ordered` + mode 1 bit-for-bit.
// mode 33 (1 | 32, fused shared post-MME rescale + combine):
//        out[:, n] = bf16(y[:, n] + (f32(shared[:, n]) * sh_col_scale[:]) * sh_row_scale[n]).
// mode 49 (1 | 16 | 32, Direct-RX fused TP4 reduce + shared post-MME rescale + combine):
//        out[:, n] = bf16((((y[:, n] + rx0[:, n]) + rx1[:, n]) + rx2[:, n]) +
//                         (f32(shared[:, n]) * sh_col_scale[:]) * sh_row_scale[n]).
//        Exact `(sh_f32 * cs) * rs` order matches `banz_dsv4_bf16_to_f8_row.c` Mode 1.
// mode 81 (1 | 16 | 64, Direct-RX fused TP4 BF16-wire reduce + shared add) and
// mode 113 (1 | 16 | 32 | 64, Direct-RX fused TP4 BF16-wire reduce + shared post-MME rescale):
//        same canonical FP32 left-associative order, reading BF16 `[D, N]` for `y, rx0, rx1, rx2`.
//
// Tensors (dim 0 fastest):
//   0 route_out BF16 [D, Rr]  mode 0: w2 output rows of this rank's experts;
//                             mode 33/49/113 ((mode & 32) != 0): reused as sh_row_scale F32 [N]
//   1 slot_row  I32  [K, N]   mode 0: route_out row of slot k of token n; < 0 for experts on other ranks;
//                             mode 33/49/113 ((mode & 32) != 0): reused as sh_col_scale F32 [D]
//   2 slot_eid  I32  [K, N]   global expert id of slot k (orders the sum; unread on base_mode 1)
//   3 y         F32/BF16 [D, N] FP32 partial (mode 0/1/17/33/49) or BF16 partial (mode 81/113)
//   4 shared    BF16 [D, N]   shared expert output (mode 1 / 17 / 33 / 49 / 81 / 113)
//   5 out       BF16 [D, N]   final MoE output (mode 1 / 17 / 33 / 49 / 81 / 113)
//   6 rx0       F32/BF16 [D, N] OPTIONAL peer 0 partial (ONLY used when (mode & 16) != 0)
//   7 rx1       F32/BF16 [D, N] OPTIONAL peer 1 partial (ONLY used when (mode & 16) != 0)
//   8 rx2       F32/BF16 [D, N] OPTIONAL peer 2 partial (ONLY used when (mode & 16) != 0)
// SRFs: mode (bits [3:0] base_mode 0/1; bit 4 = fused 3-peer Direct-RX reduce on base_mode 1;
//             bit 5 = fused shared post-MME rescale using T0=sh_row_scale, T1=sh_col_scale on base_mode 1;
//             bit 6 = Direct-RX inputs y/rx0/rx1/rx2 are BF16 instead of FP32),
//       top_k (K <= 16)
// Index space: {ceil(D / 128), N}; a member does one 128-value chunk of one token (D % 64 == 0).
#define CB_MAXK 16

static inline bfloat128 cb_ld_bf16_l0cs(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline bfloat128 cb_ld_bf16_safe(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_bf16_ld_tnsr_b(at, t, 0);
#else
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline float64 cb_ld_f32_l0cs(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_f32_ld_tnsr_b(at, t, SW_L0CS);
#else
  return v_f32_ld_tnsr_b(at, t);
#endif
}

static inline float64 cb_ld_f32_safe(int col, int row, tensor t) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return v_f32_ld_tnsr_b(at, t, 0);
#else
  return v_f32_ld_tnsr_b(at, t);
#endif
}

static __local__ int g_cb_rows[CB_MAXK];
static __local__ int g_cb_eids[CB_MAXK];

// Mode 0 single-chunk helper (full 256B in-bounds loads use L0CS; D%128==64 tail uses switches=0).
static inline void cb_partial1(tensor route_out, tensor y, int n, int col, int tok, int use_l0cs) {
  float64 a1 = 0.0f, a2 = 0.0f;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int i = 0; i < n; ++i) {
    const int r = g_cb_rows[i];
    const bfloat128 raw = use_l0cs ? cb_ld_bf16_l0cs(col, r, route_out) : cb_ld_bf16_safe(col, r, route_out);
    const float128 v = convert_bfloat128_to_float128(raw, SW_LINEAR);
    a1 = a1 + v.v1;
    a2 = a2 + v.v2;
  }
  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, a1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, a2);
}

static inline void cb_partial2_l0cs(tensor route_out, tensor y, int n, int col0, int tok) {
  const int col1 = col0 + 128;
  float64 a1 = 0.0f, a2 = 0.0f, b1 = 0.0f, b2 = 0.0f;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int i = 0; i < n; ++i) {
    const int r = g_cb_rows[i];
    const bfloat128 raw0 = cb_ld_bf16_l0cs(col0, r, route_out);
    const bfloat128 raw1 = cb_ld_bf16_l0cs(col1, r, route_out);
    const float128 v0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
    const float128 v1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
    a1 = a1 + v0.v1;
    a2 = a2 + v0.v2;
    b1 = b1 + v1.v1;
    b2 = b2 + v1.v2;
  }
  v_f32_st_tnsr((int5){col0, tok, 0, 0, 0}, y, a1);
  v_f32_st_tnsr((int5){col0 + 64, tok, 0, 0, 0}, y, a2);
  v_f32_st_tnsr((int5){col1, tok, 0, 0, 0}, y, b1);
  v_f32_st_tnsr((int5){col1 + 64, tok, 0, 0, 0}, y, b2);
}

// Mode 0 zero-fill path (n == 0): 4-chunk (2 KiB/iter) hardware-loop streaming store.
static inline void cb_partial_n0_fast(tensor y, int c_beg, int c_end, int tok) {
  const float64 z = 0.0f;
  int c = c_beg;
  const int n_quad = (c_end - c_beg) >> 2;
  int col = c << 7;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_quad; ++it) {
    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, z);
    col += 512;
  }
  c += (n_quad << 2);
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (; c < c_end; ++c) {
    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, z);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, z);
    col += 128;
  }
}

// Mode 0 2-phase ping-pong 8-chunk (1024 BF16 = 2 KiB read in flight / 4 KiB write) path for n == 1.
static inline int cb_partial_n1_pipe8(tensor route_out, tensor y, int r0, int c_beg, int c_full_end, int tok) {
  const int n_oct = (c_full_end - c_beg) >> 3;
  if (n_oct <= 0) return c_beg;

  const float64 z = 0.0f;
  int col = c_beg << 7;
  bfloat128 a0 = cb_ld_bf16_l0cs(col, r0, route_out);
  bfloat128 a1 = cb_ld_bf16_l0cs(col + 128, r0, route_out);
  bfloat128 a2 = cb_ld_bf16_l0cs(col + 256, r0, route_out);
  bfloat128 a3 = cb_ld_bf16_l0cs(col + 384, r0, route_out);
  bfloat128 b0 = cb_ld_bf16_l0cs(col + 512, r0, route_out);
  bfloat128 b1 = cb_ld_bf16_l0cs(col + 640, r0, route_out);
  bfloat128 b2 = cb_ld_bf16_l0cs(col + 768, r0, route_out);
  bfloat128 b3 = cb_ld_bf16_l0cs(col + 896, r0, route_out);

  const int n_loop = n_oct - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 1024;
    const float128 va0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
    const float128 va1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
    const float128 va2 = convert_bfloat128_to_float128(a2, SW_LINEAR);
    const float128 va3 = convert_bfloat128_to_float128(a3, SW_LINEAR);

    a0 = cb_ld_bf16_l0cs(ncol, r0, route_out);
    a1 = cb_ld_bf16_l0cs(ncol + 128, r0, route_out);
    a2 = cb_ld_bf16_l0cs(ncol + 256, r0, route_out);
    a3 = cb_ld_bf16_l0cs(ncol + 384, r0, route_out);

    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, z + va0.v1);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, z + va0.v2);
    v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, z + va1.v1);
    v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, z + va1.v2);
    v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, z + va2.v1);
    v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, z + va2.v2);
    v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, z + va3.v1);
    v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, z + va3.v2);

    const float128 vb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
    const float128 vb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
    const float128 vb2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
    const float128 vb3 = convert_bfloat128_to_float128(b3, SW_LINEAR);

    b0 = cb_ld_bf16_l0cs(ncol + 512, r0, route_out);
    b1 = cb_ld_bf16_l0cs(ncol + 640, r0, route_out);
    b2 = cb_ld_bf16_l0cs(ncol + 768, r0, route_out);
    b3 = cb_ld_bf16_l0cs(ncol + 896, r0, route_out);

    v_f32_st_tnsr((int5){col + 512, tok, 0, 0, 0}, y, z + vb0.v1);
    v_f32_st_tnsr((int5){col + 576, tok, 0, 0, 0}, y, z + vb0.v2);
    v_f32_st_tnsr((int5){col + 640, tok, 0, 0, 0}, y, z + vb1.v1);
    v_f32_st_tnsr((int5){col + 704, tok, 0, 0, 0}, y, z + vb1.v2);
    v_f32_st_tnsr((int5){col + 768, tok, 0, 0, 0}, y, z + vb2.v1);
    v_f32_st_tnsr((int5){col + 832, tok, 0, 0, 0}, y, z + vb2.v2);
    v_f32_st_tnsr((int5){col + 896, tok, 0, 0, 0}, y, z + vb3.v1);
    v_f32_st_tnsr((int5){col + 960, tok, 0, 0, 0}, y, z + vb3.v2);

    col = ncol;
  }

  const float128 va0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
  const float128 va1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
  const float128 va2 = convert_bfloat128_to_float128(a2, SW_LINEAR);
  const float128 va3 = convert_bfloat128_to_float128(a3, SW_LINEAR);
  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, z + va0.v1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, z + va0.v2);
  v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, z + va1.v1);
  v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, z + va1.v2);
  v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, z + va2.v1);
  v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, z + va2.v2);
  v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, z + va3.v1);
  v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, z + va3.v2);

  const float128 vb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 vb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
  const float128 vb2 = convert_bfloat128_to_float128(b2, SW_LINEAR);
  const float128 vb3 = convert_bfloat128_to_float128(b3, SW_LINEAR);
  v_f32_st_tnsr((int5){col + 512, tok, 0, 0, 0}, y, z + vb0.v1);
  v_f32_st_tnsr((int5){col + 576, tok, 0, 0, 0}, y, z + vb0.v2);
  v_f32_st_tnsr((int5){col + 640, tok, 0, 0, 0}, y, z + vb1.v1);
  v_f32_st_tnsr((int5){col + 704, tok, 0, 0, 0}, y, z + vb1.v2);
  v_f32_st_tnsr((int5){col + 768, tok, 0, 0, 0}, y, z + vb2.v1);
  v_f32_st_tnsr((int5){col + 832, tok, 0, 0, 0}, y, z + vb2.v2);
  v_f32_st_tnsr((int5){col + 896, tok, 0, 0, 0}, y, z + vb3.v1);
  v_f32_st_tnsr((int5){col + 960, tok, 0, 0, 0}, y, z + vb3.v2);
  return c_beg + (n_oct << 3);
}

// Mode 0 4-chunk helper for n == 1 when c_full_end - c_beg in [4..7].
static inline int cb_partial_n1_tile4(tensor route_out, tensor y, int r0, int c_beg, int c_full_end, int tok) {
  if (c_beg + 4 > c_full_end) return c_beg;
  const float64 z = 0.0f;
  const int col = c_beg << 7;
  const bfloat128 raw0 = cb_ld_bf16_l0cs(col, r0, route_out);
  const bfloat128 raw1 = cb_ld_bf16_l0cs(col + 128, r0, route_out);
  const bfloat128 raw2 = cb_ld_bf16_l0cs(col + 256, r0, route_out);
  const bfloat128 raw3 = cb_ld_bf16_l0cs(col + 384, r0, route_out);
  const float128 v0 = convert_bfloat128_to_float128(raw0, SW_LINEAR);
  const float128 v1 = convert_bfloat128_to_float128(raw1, SW_LINEAR);
  const float128 v2 = convert_bfloat128_to_float128(raw2, SW_LINEAR);
  const float128 v3 = convert_bfloat128_to_float128(raw3, SW_LINEAR);
  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, z + v0.v1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, z + v0.v2);
  v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, z + v1.v1);
  v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, z + v1.v2);
  v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, z + v2.v1);
  v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, z + v2.v2);
  v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, z + v3.v1);
  v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, z + v3.v2);
  return c_beg + 4;
}

// Mode 0 2-phase ping-pong 4-chunk (512 BF16 x 2 rows = 2 KiB read in flight / 2 KiB write) path for n == 2.
static inline int cb_partial_n2_pipe4(tensor route_out, tensor y, int r0, int r1, int c_beg, int c_full_end, int tok) {
  const int n_quad = (c_full_end - c_beg) >> 2;
  if (n_quad <= 0) return c_beg;

  const float64 z = 0.0f;
  int col = c_beg << 7;
  bfloat128 a0 = cb_ld_bf16_l0cs(col, r0, route_out);
  bfloat128 a1 = cb_ld_bf16_l0cs(col + 128, r0, route_out);
  bfloat128 b0 = cb_ld_bf16_l0cs(col, r1, route_out);
  bfloat128 b1 = cb_ld_bf16_l0cs(col + 128, r1, route_out);
  bfloat128 c0 = cb_ld_bf16_l0cs(col + 256, r0, route_out);
  bfloat128 c1 = cb_ld_bf16_l0cs(col + 384, r0, route_out);
  bfloat128 d0 = cb_ld_bf16_l0cs(col + 256, r1, route_out);
  bfloat128 d1 = cb_ld_bf16_l0cs(col + 384, r1, route_out);

  const int n_loop = n_quad - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 512;
    const float128 fa0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
    const float128 fa1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
    const float128 fb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
    const float128 fb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);

    a0 = cb_ld_bf16_l0cs(ncol, r0, route_out);
    a1 = cb_ld_bf16_l0cs(ncol + 128, r0, route_out);
    b0 = cb_ld_bf16_l0cs(ncol, r1, route_out);
    b1 = cb_ld_bf16_l0cs(ncol + 128, r1, route_out);

    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, (z + fa0.v1) + fb0.v1);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, (z + fa0.v2) + fb0.v2);
    v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, (z + fa1.v1) + fb1.v1);
    v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, (z + fa1.v2) + fb1.v2);

    const float128 fc0 = convert_bfloat128_to_float128(c0, SW_LINEAR);
    const float128 fc1 = convert_bfloat128_to_float128(c1, SW_LINEAR);
    const float128 fd0 = convert_bfloat128_to_float128(d0, SW_LINEAR);
    const float128 fd1 = convert_bfloat128_to_float128(d1, SW_LINEAR);

    c0 = cb_ld_bf16_l0cs(ncol + 256, r0, route_out);
    c1 = cb_ld_bf16_l0cs(ncol + 384, r0, route_out);
    d0 = cb_ld_bf16_l0cs(ncol + 256, r1, route_out);
    d1 = cb_ld_bf16_l0cs(ncol + 384, r1, route_out);

    v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, (z + fc0.v1) + fd0.v1);
    v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, (z + fc0.v2) + fd0.v2);
    v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, (z + fc1.v1) + fd1.v1);
    v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, (z + fc1.v2) + fd1.v2);

    col = ncol;
  }

  const float128 fa0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
  const float128 fa1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
  const float128 fb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 fb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, (z + fa0.v1) + fb0.v1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, (z + fa0.v2) + fb0.v2);
  v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, (z + fa1.v1) + fb1.v1);
  v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, (z + fa1.v2) + fb1.v2);

  const float128 fc0 = convert_bfloat128_to_float128(c0, SW_LINEAR);
  const float128 fc1 = convert_bfloat128_to_float128(c1, SW_LINEAR);
  const float128 fd0 = convert_bfloat128_to_float128(d0, SW_LINEAR);
  const float128 fd1 = convert_bfloat128_to_float128(d1, SW_LINEAR);
  v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, (z + fc0.v1) + fd0.v1);
  v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, (z + fc0.v2) + fd0.v2);
  v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, (z + fc1.v1) + fd1.v1);
  v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, (z + fc1.v2) + fd1.v2);
  return c_beg + (n_quad << 2);
}

// Mode 0 2-phase ping-pong 4-chunk (512 BF16 x 3 rows = 3 KiB read in flight / 2 KiB write) path for n == 3.
static inline int cb_partial_n3_pipe4(tensor route_out, tensor y, int r0, int r1, int r2,
                                      int c_beg, int c_full_end, int tok) {
  const int n_quad = (c_full_end - c_beg) >> 2;
  if (n_quad <= 0) return c_beg;

  const float64 z = 0.0f;
  int col = c_beg << 7;
  bfloat128 a0 = cb_ld_bf16_l0cs(col, r0, route_out);
  bfloat128 a1 = cb_ld_bf16_l0cs(col + 128, r0, route_out);
  bfloat128 b0 = cb_ld_bf16_l0cs(col, r1, route_out);
  bfloat128 b1 = cb_ld_bf16_l0cs(col + 128, r1, route_out);
  bfloat128 c0 = cb_ld_bf16_l0cs(col, r2, route_out);
  bfloat128 c1 = cb_ld_bf16_l0cs(col + 128, r2, route_out);

  bfloat128 d0 = cb_ld_bf16_l0cs(col + 256, r0, route_out);
  bfloat128 d1 = cb_ld_bf16_l0cs(col + 384, r0, route_out);
  bfloat128 e0 = cb_ld_bf16_l0cs(col + 256, r1, route_out);
  bfloat128 e1 = cb_ld_bf16_l0cs(col + 384, r1, route_out);
  bfloat128 f0 = cb_ld_bf16_l0cs(col + 256, r2, route_out);
  bfloat128 f1 = cb_ld_bf16_l0cs(col + 384, r2, route_out);

  const int n_loop = n_quad - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 512;
    const float128 fa0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
    const float128 fa1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
    const float128 fb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
    const float128 fb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
    const float128 fc0 = convert_bfloat128_to_float128(c0, SW_LINEAR);
    const float128 fc1 = convert_bfloat128_to_float128(c1, SW_LINEAR);

    a0 = cb_ld_bf16_l0cs(ncol, r0, route_out);
    a1 = cb_ld_bf16_l0cs(ncol + 128, r0, route_out);
    b0 = cb_ld_bf16_l0cs(ncol, r1, route_out);
    b1 = cb_ld_bf16_l0cs(ncol + 128, r1, route_out);
    c0 = cb_ld_bf16_l0cs(ncol, r2, route_out);
    c1 = cb_ld_bf16_l0cs(ncol + 128, r2, route_out);

    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, ((z + fa0.v1) + fb0.v1) + fc0.v1);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, ((z + fa0.v2) + fb0.v2) + fc0.v2);
    v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, ((z + fa1.v1) + fb1.v1) + fc1.v1);
    v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, ((z + fa1.v2) + fb1.v2) + fc1.v2);

    const float128 fd0 = convert_bfloat128_to_float128(d0, SW_LINEAR);
    const float128 fd1 = convert_bfloat128_to_float128(d1, SW_LINEAR);
    const float128 fe0 = convert_bfloat128_to_float128(e0, SW_LINEAR);
    const float128 fe1 = convert_bfloat128_to_float128(e1, SW_LINEAR);
    const float128 ff0 = convert_bfloat128_to_float128(f0, SW_LINEAR);
    const float128 ff1 = convert_bfloat128_to_float128(f1, SW_LINEAR);

    d0 = cb_ld_bf16_l0cs(ncol + 256, r0, route_out);
    d1 = cb_ld_bf16_l0cs(ncol + 384, r0, route_out);
    e0 = cb_ld_bf16_l0cs(ncol + 256, r1, route_out);
    e1 = cb_ld_bf16_l0cs(ncol + 384, r1, route_out);
    f0 = cb_ld_bf16_l0cs(ncol + 256, r2, route_out);
    f1 = cb_ld_bf16_l0cs(ncol + 384, r2, route_out);

    v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, ((z + fd0.v1) + fe0.v1) + ff0.v1);
    v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, ((z + fd0.v2) + fe0.v2) + ff0.v2);
    v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, ((z + fd1.v1) + fe1.v1) + ff1.v1);
    v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, ((z + fd1.v2) + fe1.v2) + ff1.v2);

    col = ncol;
  }

  const float128 fa0 = convert_bfloat128_to_float128(a0, SW_LINEAR);
  const float128 fa1 = convert_bfloat128_to_float128(a1, SW_LINEAR);
  const float128 fb0 = convert_bfloat128_to_float128(b0, SW_LINEAR);
  const float128 fb1 = convert_bfloat128_to_float128(b1, SW_LINEAR);
  const float128 fc0 = convert_bfloat128_to_float128(c0, SW_LINEAR);
  const float128 fc1 = convert_bfloat128_to_float128(c1, SW_LINEAR);
  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, ((z + fa0.v1) + fb0.v1) + fc0.v1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, ((z + fa0.v2) + fb0.v2) + fc0.v2);
  v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, ((z + fa1.v1) + fb1.v1) + fc1.v1);
  v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, ((z + fa1.v2) + fb1.v2) + fc1.v2);

  const float128 fd0 = convert_bfloat128_to_float128(d0, SW_LINEAR);
  const float128 fd1 = convert_bfloat128_to_float128(d1, SW_LINEAR);
  const float128 fe0 = convert_bfloat128_to_float128(e0, SW_LINEAR);
  const float128 fe1 = convert_bfloat128_to_float128(e1, SW_LINEAR);
  const float128 ff0 = convert_bfloat128_to_float128(f0, SW_LINEAR);
  const float128 ff1 = convert_bfloat128_to_float128(f1, SW_LINEAR);
  v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, ((z + fd0.v1) + fe0.v1) + ff0.v1);
  v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, ((z + fd0.v2) + fe0.v2) + ff0.v2);
  v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, ((z + fd1.v1) + fe1.v1) + ff1.v1);
  v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, ((z + fd1.v2) + fe1.v2) + ff1.v2);
  return c_beg + (n_quad << 2);
}

// Mode 0 cross-chunk & cross-slot software-pipelined 4-chunk path for n >= 4 (canonical hardware loop).
static inline int cb_partial_ng_pipe4(tensor route_out, tensor y, int n, int c_beg, int c_full_end, int tok) {
  const int n_quad = (c_full_end - c_beg) >> 2;
  if (n_quad <= 0) return c_beg;

  const int r_first = g_cb_rows[0];
  int col = c_beg << 7;
  bfloat128 cur0 = cb_ld_bf16_l0cs(col, r_first, route_out);
  bfloat128 cur1 = cb_ld_bf16_l0cs(col + 128, r_first, route_out);
  bfloat128 cur2 = cb_ld_bf16_l0cs(col + 256, r_first, route_out);
  bfloat128 cur3 = cb_ld_bf16_l0cs(col + 384, r_first, route_out);

  const int n_loop = n_quad - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    float64 a0l = 0.0f, a0h = 0.0f, a1l = 0.0f, a1h = 0.0f;
    float64 a2l = 0.0f, a2h = 0.0f, a3l = 0.0f, a3h = 0.0f;

#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int i = 0; i + 1 < n; ++i) {
      const int rn = g_cb_rows[i + 1];
      const bfloat128 p0 = cb_ld_bf16_l0cs(col, rn, route_out);
      const bfloat128 p1 = cb_ld_bf16_l0cs(col + 128, rn, route_out);
      const bfloat128 p2 = cb_ld_bf16_l0cs(col + 256, rn, route_out);
      const bfloat128 p3 = cb_ld_bf16_l0cs(col + 384, rn, route_out);

      const float128 v0 = convert_bfloat128_to_float128(cur0, SW_LINEAR);
      const float128 v1 = convert_bfloat128_to_float128(cur1, SW_LINEAR);
      const float128 v2 = convert_bfloat128_to_float128(cur2, SW_LINEAR);
      const float128 v3 = convert_bfloat128_to_float128(cur3, SW_LINEAR);

      a0l = a0l + v0.v1;
      a0h = a0h + v0.v2;
      a1l = a1l + v1.v1;
      a1h = a1h + v1.v2;
      a2l = a2l + v2.v1;
      a2h = a2h + v2.v2;
      a3l = a3l + v3.v1;
      a3h = a3h + v3.v2;

      cur0 = p0;
      cur1 = p1;
      cur2 = p2;
      cur3 = p3;
    }

    const int ncol = col + 512;
    const bfloat128 nxt0 = cb_ld_bf16_l0cs(ncol, r_first, route_out);
    const bfloat128 nxt1 = cb_ld_bf16_l0cs(ncol + 128, r_first, route_out);
    const bfloat128 nxt2 = cb_ld_bf16_l0cs(ncol + 256, r_first, route_out);
    const bfloat128 nxt3 = cb_ld_bf16_l0cs(ncol + 384, r_first, route_out);

    const float128 v0 = convert_bfloat128_to_float128(cur0, SW_LINEAR);
    const float128 v1 = convert_bfloat128_to_float128(cur1, SW_LINEAR);
    const float128 v2 = convert_bfloat128_to_float128(cur2, SW_LINEAR);
    const float128 v3 = convert_bfloat128_to_float128(cur3, SW_LINEAR);

    v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, a0l + v0.v1);
    v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, a0h + v0.v2);
    v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, a1l + v1.v1);
    v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, a1h + v1.v2);
    v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, a2l + v2.v1);
    v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, a2h + v2.v2);
    v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, a3l + v3.v1);
    v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, a3h + v3.v2);

    cur0 = nxt0;
    cur1 = nxt1;
    cur2 = nxt2;
    cur3 = nxt3;
    col = ncol;
  }

  float64 a0l = 0.0f, a0h = 0.0f, a1l = 0.0f, a1h = 0.0f;
  float64 a2l = 0.0f, a2h = 0.0f, a3l = 0.0f, a3h = 0.0f;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int i = 0; i + 1 < n; ++i) {
    const int rn = g_cb_rows[i + 1];
    const bfloat128 p0 = cb_ld_bf16_l0cs(col, rn, route_out);
    const bfloat128 p1 = cb_ld_bf16_l0cs(col + 128, rn, route_out);
    const bfloat128 p2 = cb_ld_bf16_l0cs(col + 256, rn, route_out);
    const bfloat128 p3 = cb_ld_bf16_l0cs(col + 384, rn, route_out);

    const float128 v0 = convert_bfloat128_to_float128(cur0, SW_LINEAR);
    const float128 v1 = convert_bfloat128_to_float128(cur1, SW_LINEAR);
    const float128 v2 = convert_bfloat128_to_float128(cur2, SW_LINEAR);
    const float128 v3 = convert_bfloat128_to_float128(cur3, SW_LINEAR);

    a0l = a0l + v0.v1;
    a0h = a0h + v0.v2;
    a1l = a1l + v1.v1;
    a1h = a1h + v1.v2;
    a2l = a2l + v2.v1;
    a2h = a2h + v2.v2;
    a3l = a3l + v3.v1;
    a3h = a3h + v3.v2;

    cur0 = p0;
    cur1 = p1;
    cur2 = p2;
    cur3 = p3;
  }
  const float128 v0 = convert_bfloat128_to_float128(cur0, SW_LINEAR);
  const float128 v1 = convert_bfloat128_to_float128(cur1, SW_LINEAR);
  const float128 v2 = convert_bfloat128_to_float128(cur2, SW_LINEAR);
  const float128 v3 = convert_bfloat128_to_float128(cur3, SW_LINEAR);

  v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, a0l + v0.v1);
  v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, a0h + v0.v2);
  v_f32_st_tnsr((int5){col + 128, tok, 0, 0, 0}, y, a1l + v1.v1);
  v_f32_st_tnsr((int5){col + 192, tok, 0, 0, 0}, y, a1h + v1.v2);
  v_f32_st_tnsr((int5){col + 256, tok, 0, 0, 0}, y, a2l + v2.v1);
  v_f32_st_tnsr((int5){col + 320, tok, 0, 0, 0}, y, a2h + v2.v2);
  v_f32_st_tnsr((int5){col + 384, tok, 0, 0, 0}, y, a3l + v3.v1);
  v_f32_st_tnsr((int5){col + 448, tok, 0, 0, 0}, y, a3h + v3.v2);
  return c_beg + (n_quad << 2);
}

static inline void cb_final1(tensor y, tensor shared, tensor out, int col, int tok, int y_l0cs, int sh_l0cs) {
  const bfloat128 sh = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const float64 yl = y_l0cs ? cb_ld_f32_l0cs(col, tok, y) : cb_ld_f32_safe(col, tok, y);
  const float64 yh = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, y) : cb_ld_f32_safe(col + 64, tok, y);
  const float128 s = convert_bfloat128_to_float128(sh, SW_LINEAR);
  float128 o;
  o.v1 = yl + s.v1;
  o.v2 = yh + s.v2;
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Mode 1 2-phase ping-pong 4-chunk path (12 loads = 3 KiB in flight continuously, hardware loop).
static inline int cb_final_pipe4(tensor y, tensor shared, tensor out, int c_beg, int c_full_end, int tok, int sh_l0cs) {
  const int n_quad = (c_full_end - c_beg) >> 2;
  if (n_quad <= 0) return c_beg;

  int col = c_beg << 7;
  bfloat128 sh0 = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  bfloat128 sh1 = sh_l0cs ? cb_ld_bf16_l0cs(col + 128, tok, shared) : cb_ld_bf16_safe(col + 128, tok, shared);
  float64 y0l = cb_ld_f32_l0cs(col, tok, y);
  float64 y0h = cb_ld_f32_l0cs(col + 64, tok, y);
  float64 y1l = cb_ld_f32_l0cs(col + 128, tok, y);
  float64 y1h = cb_ld_f32_l0cs(col + 192, tok, y);

  bfloat128 sh2 = sh_l0cs ? cb_ld_bf16_l0cs(col + 256, tok, shared) : cb_ld_bf16_safe(col + 256, tok, shared);
  bfloat128 sh3 = sh_l0cs ? cb_ld_bf16_l0cs(col + 384, tok, shared) : cb_ld_bf16_safe(col + 384, tok, shared);
  float64 y2l = cb_ld_f32_l0cs(col + 256, tok, y);
  float64 y2h = cb_ld_f32_l0cs(col + 320, tok, y);
  float64 y3l = cb_ld_f32_l0cs(col + 384, tok, y);
  float64 y3h = cb_ld_f32_l0cs(col + 448, tok, y);

  const int n_loop = n_quad - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 512;
    const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
    const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
    float128 o0, o1;
    o0.v1 = y0l + s0.v1;
    o0.v2 = y0h + s0.v2;
    o1.v1 = y1l + s1.v1;
    o1.v2 = y1h + s1.v2;

    sh0 = sh_l0cs ? cb_ld_bf16_l0cs(ncol, tok, shared) : cb_ld_bf16_safe(ncol, tok, shared);
    sh1 = sh_l0cs ? cb_ld_bf16_l0cs(ncol + 128, tok, shared) : cb_ld_bf16_safe(ncol + 128, tok, shared);
    y0l = cb_ld_f32_l0cs(ncol, tok, y);
    y0h = cb_ld_f32_l0cs(ncol + 64, tok, y);
    y1l = cb_ld_f32_l0cs(ncol + 128, tok, y);
    y1h = cb_ld_f32_l0cs(ncol + 192, tok, y);

    v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));
    v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));

    const float128 s2 = convert_bfloat128_to_float128(sh2, SW_LINEAR);
    const float128 s3 = convert_bfloat128_to_float128(sh3, SW_LINEAR);
    float128 o2, o3;
    o2.v1 = y2l + s2.v1;
    o2.v2 = y2h + s2.v2;
    o3.v1 = y3l + s3.v1;
    o3.v2 = y3h + s3.v2;

    sh2 = sh_l0cs ? cb_ld_bf16_l0cs(ncol + 256, tok, shared) : cb_ld_bf16_safe(ncol + 256, tok, shared);
    sh3 = sh_l0cs ? cb_ld_bf16_l0cs(ncol + 384, tok, shared) : cb_ld_bf16_safe(ncol + 384, tok, shared);
    y2l = cb_ld_f32_l0cs(ncol + 256, tok, y);
    y2h = cb_ld_f32_l0cs(ncol + 320, tok, y);
    y3l = cb_ld_f32_l0cs(ncol + 384, tok, y);
    y3h = cb_ld_f32_l0cs(ncol + 448, tok, y);

    v_bf16_st_tnsr((int5){col + 256, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o2, SW_LINEAR | SW_RHNE));
    v_bf16_st_tnsr((int5){col + 384, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o3, SW_LINEAR | SW_RHNE));

    col = ncol;
  }

  const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
  const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
  float128 o0, o1;
  o0.v1 = y0l + s0.v1;
  o0.v2 = y0h + s0.v2;
  o1.v1 = y1l + s1.v1;
  o1.v2 = y1h + s1.v2;
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));
  v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));

  const float128 s2 = convert_bfloat128_to_float128(sh2, SW_LINEAR);
  const float128 s3 = convert_bfloat128_to_float128(sh3, SW_LINEAR);
  float128 o2, o3;
  o2.v1 = y2l + s2.v1;
  o2.v2 = y2h + s2.v2;
  o3.v1 = y3l + s3.v1;
  o3.v2 = y3h + s3.v2;
  v_bf16_st_tnsr((int5){col + 256, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o2, SW_LINEAR | SW_RHNE));
  v_bf16_st_tnsr((int5){col + 384, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o3, SW_LINEAR | SW_RHNE));
  return c_beg + (n_quad << 2);
}

// Mode 1 2-chunk helper for remainder [2..3].
static inline int cb_final_tile2(tensor y, tensor shared, tensor out, int c_beg, int c_full_end, int tok, int sh_l0cs) {
  if (c_beg + 2 > c_full_end) return c_beg;
  const int col = c_beg << 7;
  const bfloat128 sh0 = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const bfloat128 sh1 = sh_l0cs ? cb_ld_bf16_l0cs(col + 128, tok, shared) : cb_ld_bf16_safe(col + 128, tok, shared);
  const float64 y0l = cb_ld_f32_l0cs(col, tok, y);
  const float64 y0h = cb_ld_f32_l0cs(col + 64, tok, y);
  const float64 y1l = cb_ld_f32_l0cs(col + 128, tok, y);
  const float64 y1h = cb_ld_f32_l0cs(col + 192, tok, y);
  const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
  const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
  float128 o0, o1;
  o0.v1 = y0l + s0.v1;
  o0.v2 = y0h + s0.v2;
  o1.v1 = y1l + s1.v1;
  o1.v2 = y1h + s1.v2;
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));
  v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));
  return c_beg + 2;
}

// Strict left-associative 4-rank FP32 sum matching `banz_fp32_sum4_ordered` bit-for-bit.
static inline float64 cb_add4_ordered(float64 r0, float64 r1, float64 r2, float64 r3) {
  float64 s = v_f32_add_b(r0, r1);
  s = v_f32_add_b(s, r2);
  s = v_f32_add_b(s, r3);
  return s;
}

// Mode 17 (fused 3-peer Direct-RX + shared) single-chunk helper.
static inline void cb_final1_rx3(tensor y, tensor rx0, tensor rx1, tensor rx2,
                                 tensor shared, tensor out, int col, int tok,
                                 int y_l0cs, int sh_l0cs) {
  const bfloat128 sh = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const float64 y0l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, y) : cb_ld_f32_safe(col, tok, y);
  const float64 y0h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, y) : cb_ld_f32_safe(col + 64, tok, y);
  const float64 p0l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx0) : cb_ld_f32_safe(col, tok, rx0);
  const float64 p0h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx0) : cb_ld_f32_safe(col + 64, tok, rx0);
  const float64 p1l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx1) : cb_ld_f32_safe(col, tok, rx1);
  const float64 p1h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx1) : cb_ld_f32_safe(col + 64, tok, rx1);
  const float64 p2l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx2) : cb_ld_f32_safe(col, tok, rx2);
  const float64 p2h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx2) : cb_ld_f32_safe(col + 64, tok, rx2);
  const float128 s   = convert_bfloat128_to_float128(sh, SW_LINEAR);
  float128 o;
  o.v1 = v_f32_add_b(cb_add4_ordered(y0l, p0l, p1l, p2l), s.v1);
  o.v2 = v_f32_add_b(cb_add4_ordered(y0h, p0h, p1h, p2h), s.v2);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Mode 17 2-phase ping-pong 2-chunk path (18 vector loads = 4.5 KiB continuously in flight, HW loop).
static inline int cb_final_rx3_pipe2_l0cs(tensor y, tensor rx0, tensor rx1, tensor rx2,
                                          tensor shared, tensor out, int c_beg, int c_full_end, int tok) {
  const int n_pair = (c_full_end - c_beg) >> 1;
  if (n_pair <= 0) return c_beg;

  int col = c_beg << 7;
  bfloat128 sh0 = cb_ld_bf16_l0cs(col, tok, shared);
  float64 y0l   = cb_ld_f32_l0cs(col, tok, y);
  float64 y0h   = cb_ld_f32_l0cs(col + 64, tok, y);
  float64 a0l   = cb_ld_f32_l0cs(col, tok, rx0);
  float64 a0h   = cb_ld_f32_l0cs(col + 64, tok, rx0);
  float64 b0l   = cb_ld_f32_l0cs(col, tok, rx1);
  float64 b0h   = cb_ld_f32_l0cs(col + 64, tok, rx1);
  float64 c0l   = cb_ld_f32_l0cs(col, tok, rx2);
  float64 c0h   = cb_ld_f32_l0cs(col + 64, tok, rx2);

  bfloat128 sh1 = cb_ld_bf16_l0cs(col + 128, tok, shared);
  float64 y1l   = cb_ld_f32_l0cs(col + 128, tok, y);
  float64 y1h   = cb_ld_f32_l0cs(col + 192, tok, y);
  float64 a1l   = cb_ld_f32_l0cs(col + 128, tok, rx0);
  float64 a1h   = cb_ld_f32_l0cs(col + 192, tok, rx0);
  float64 b1l   = cb_ld_f32_l0cs(col + 128, tok, rx1);
  float64 b1h   = cb_ld_f32_l0cs(col + 192, tok, rx1);
  float64 c1l   = cb_ld_f32_l0cs(col + 128, tok, rx2);
  float64 c1h   = cb_ld_f32_l0cs(col + 192, tok, rx2);

  const int n_loop = n_pair - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 256;

    const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
    float128 o0;
    o0.v1 = v_f32_add_b(cb_add4_ordered(y0l, a0l, b0l, c0l), s0.v1);
    o0.v2 = v_f32_add_b(cb_add4_ordered(y0h, a0h, b0h, c0h), s0.v2);

    sh0 = cb_ld_bf16_l0cs(ncol, tok, shared);
    y0l = cb_ld_f32_l0cs(ncol, tok, y);
    y0h = cb_ld_f32_l0cs(ncol + 64, tok, y);
    a0l = cb_ld_f32_l0cs(ncol, tok, rx0);
    a0h = cb_ld_f32_l0cs(ncol + 64, tok, rx0);
    b0l = cb_ld_f32_l0cs(ncol, tok, rx1);
    b0h = cb_ld_f32_l0cs(ncol + 64, tok, rx1);
    c0l = cb_ld_f32_l0cs(ncol, tok, rx2);
    c0h = cb_ld_f32_l0cs(ncol + 64, tok, rx2);

    v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));

    const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
    float128 o1;
    o1.v1 = v_f32_add_b(cb_add4_ordered(y1l, a1l, b1l, c1l), s1.v1);
    o1.v2 = v_f32_add_b(cb_add4_ordered(y1h, a1h, b1h, c1h), s1.v2);

    sh1 = cb_ld_bf16_l0cs(ncol + 128, tok, shared);
    y1l = cb_ld_f32_l0cs(ncol + 128, tok, y);
    y1h = cb_ld_f32_l0cs(ncol + 192, tok, y);
    a1l = cb_ld_f32_l0cs(ncol + 128, tok, rx0);
    a1h = cb_ld_f32_l0cs(ncol + 192, tok, rx0);
    b1l = cb_ld_f32_l0cs(ncol + 128, tok, rx1);
    b1h = cb_ld_f32_l0cs(ncol + 192, tok, rx1);
    c1l = cb_ld_f32_l0cs(ncol + 128, tok, rx2);
    c1h = cb_ld_f32_l0cs(ncol + 192, tok, rx2);

    v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));

    col = ncol;
  }

  const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
  float128 o0;
  o0.v1 = v_f32_add_b(cb_add4_ordered(y0l, a0l, b0l, c0l), s0.v1);
  o0.v2 = v_f32_add_b(cb_add4_ordered(y0h, a0h, b0h, c0h), s0.v2);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));

  const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
  float128 o1;
  o1.v1 = v_f32_add_b(cb_add4_ordered(y1l, a1l, b1l, c1l), s1.v1);
  o1.v2 = v_f32_add_b(cb_add4_ordered(y1h, a1h, b1h, c1h), s1.v2);
  v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));
  return c_beg + (n_pair << 1);
}

// Mode 33 (1 | 32, fused shared post-MME rescale) single-chunk helper.
// Keeps L0 caching enabled (switches=0) on sh_col_scale so all rows reuse the same c_scale[D].
static inline void cb_final1_rsc(tensor y, tensor shared, tensor sh_col_scale, tensor out,
                                 float64 rs_v, int col, int tok, int y_l0cs, int sh_l0cs) {
  const bfloat128 sh  = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const float64 yl    = y_l0cs ? cb_ld_f32_l0cs(col, tok, y) : cb_ld_f32_safe(col, tok, y);
  const float64 yh    = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, y) : cb_ld_f32_safe(col + 64, tok, y);
  const float64 csl   = cb_ld_f32_safe(col, 0, sh_col_scale);
  const float64 csh   = cb_ld_f32_safe(col + 64, 0, sh_col_scale);
  const float128 s    = convert_bfloat128_to_float128(sh, SW_LINEAR);
  float128 o;
  o.v1 = yl + ((s.v1 * csl) * rs_v);
  o.v2 = yh + ((s.v2 * csh) * rs_v);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Mode 33 2-phase ping-pong 2-chunk path (10 vector loads in flight, compact code size).
static inline int cb_final_rsc_pipe2_l0cs(tensor y, tensor shared, tensor sh_col_scale, tensor out,
                                          float64 rs_v, int c_beg, int c_full_end, int tok) {
  const int n_pair = (c_full_end - c_beg) >> 1;
  if (n_pair <= 0) return c_beg;

  int col = c_beg << 7;
  bfloat128 sh0 = cb_ld_bf16_l0cs(col, tok, shared);
  float64 y0l   = cb_ld_f32_l0cs(col, tok, y);
  float64 y0h   = cb_ld_f32_l0cs(col + 64, tok, y);
  float64 cs0l  = cb_ld_f32_safe(col, 0, sh_col_scale);
  float64 cs0h  = cb_ld_f32_safe(col + 64, 0, sh_col_scale);

  bfloat128 sh1 = cb_ld_bf16_l0cs(col + 128, tok, shared);
  float64 y1l   = cb_ld_f32_l0cs(col + 128, tok, y);
  float64 y1h   = cb_ld_f32_l0cs(col + 192, tok, y);
  float64 cs1l  = cb_ld_f32_safe(col + 128, 0, sh_col_scale);
  float64 cs1h  = cb_ld_f32_safe(col + 192, 0, sh_col_scale);

  const int n_loop = n_pair - 1;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int it = 0; it < n_loop; ++it) {
    const int ncol = col + 256;

    const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
    float128 o0;
    o0.v1 = y0l + ((s0.v1 * cs0l) * rs_v);
    o0.v2 = y0h + ((s0.v2 * cs0h) * rs_v);

    sh0  = cb_ld_bf16_l0cs(ncol, tok, shared);
    y0l  = cb_ld_f32_l0cs(ncol, tok, y);
    y0h  = cb_ld_f32_l0cs(ncol + 64, tok, y);
    cs0l = cb_ld_f32_safe(ncol, 0, sh_col_scale);
    cs0h = cb_ld_f32_safe(ncol + 64, 0, sh_col_scale);

    v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));

    const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
    float128 o1;
    o1.v1 = y1l + ((s1.v1 * cs1l) * rs_v);
    o1.v2 = y1h + ((s1.v2 * cs1h) * rs_v);

    sh1  = cb_ld_bf16_l0cs(ncol + 128, tok, shared);
    y1l  = cb_ld_f32_l0cs(ncol + 128, tok, y);
    y1h  = cb_ld_f32_l0cs(ncol + 192, tok, y);
    cs1l = cb_ld_f32_safe(ncol + 128, 0, sh_col_scale);
    cs1h = cb_ld_f32_safe(ncol + 192, 0, sh_col_scale);

    v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));

    col = ncol;
  }

  const float128 s0 = convert_bfloat128_to_float128(sh0, SW_LINEAR);
  float128 o0;
  o0.v1 = y0l + ((s0.v1 * cs0l) * rs_v);
  o0.v2 = y0h + ((s0.v2 * cs0h) * rs_v);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o0, SW_LINEAR | SW_RHNE));

  const float128 s1 = convert_bfloat128_to_float128(sh1, SW_LINEAR);
  float128 o1;
  o1.v1 = y1l + ((s1.v1 * cs1l) * rs_v);
  o1.v2 = y1h + ((s1.v2 * cs1h) * rs_v);
  v_bf16_st_tnsr((int5){col + 128, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o1, SW_LINEAR | SW_RHNE));
  return c_beg + (n_pair << 1);
}

// Mode 49 (1 | 16 | 32, Direct-RX TP4 + fused shared post-MME rescale) single-chunk helper.
static inline void cb_final1_rx3_rsc(tensor y, tensor rx0, tensor rx1, tensor rx2,
                                     tensor shared, tensor sh_col_scale, tensor out,
                                     float64 rs_v, int col, int tok, int y_l0cs, int sh_l0cs) {
  const bfloat128 sh = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const float64 y0l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, y) : cb_ld_f32_safe(col, tok, y);
  const float64 y0h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, y) : cb_ld_f32_safe(col + 64, tok, y);
  const float64 p0l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx0) : cb_ld_f32_safe(col, tok, rx0);
  const float64 p0h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx0) : cb_ld_f32_safe(col + 64, tok, rx0);
  const float64 p1l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx1) : cb_ld_f32_safe(col, tok, rx1);
  const float64 p1h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx1) : cb_ld_f32_safe(col + 64, tok, rx1);
  const float64 p2l  = y_l0cs ? cb_ld_f32_l0cs(col, tok, rx2) : cb_ld_f32_safe(col, tok, rx2);
  const float64 p2h  = y_l0cs ? cb_ld_f32_l0cs(col + 64, tok, rx2) : cb_ld_f32_safe(col + 64, tok, rx2);
  const float64 csl  = cb_ld_f32_safe(col, 0, sh_col_scale);
  const float64 csh  = cb_ld_f32_safe(col + 64, 0, sh_col_scale);
  const float128 s   = convert_bfloat128_to_float128(sh, SW_LINEAR);
  float128 o;
  o.v1 = v_f32_add_b(cb_add4_ordered(y0l, p0l, p1l, p2l), (s.v1 * csl) * rs_v);
  o.v2 = v_f32_add_b(cb_add4_ordered(y0h, p0h, p1h, p2h), (s.v2 * csh) * rs_v);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Mode 81 (1 | 16 | 64, Direct-RX TP4 BF16-wire reduce + shared add) single-chunk helper.
static inline void cb_final1_rx3_bf16(tensor y, tensor rx0, tensor rx1, tensor rx2, tensor shared, tensor out,
                                      int col, int tok, int y_l0cs, int sh_l0cs) {
  const bfloat128 sh  = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const bfloat128 y0b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, y) : cb_ld_bf16_safe(col, tok, y);
  const bfloat128 p0b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx0) : cb_ld_bf16_safe(col, tok, rx0);
  const bfloat128 p1b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx1) : cb_ld_bf16_safe(col, tok, rx1);
  const bfloat128 p2b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx2) : cb_ld_bf16_safe(col, tok, rx2);
  const float128 s    = convert_bfloat128_to_float128(sh, SW_LINEAR);
  const float128 y0   = convert_bfloat128_to_float128(y0b, SW_LINEAR);
  const float128 p0   = convert_bfloat128_to_float128(p0b, SW_LINEAR);
  const float128 p1   = convert_bfloat128_to_float128(p1b, SW_LINEAR);
  const float128 p2   = convert_bfloat128_to_float128(p2b, SW_LINEAR);
  float128 o;
  o.v1 = v_f32_add_b(cb_add4_ordered(y0.v1, p0.v1, p1.v1, p2.v1), s.v1);
  o.v2 = v_f32_add_b(cb_add4_ordered(y0.v2, p0.v2, p1.v2, p2.v2), s.v2);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Mode 113 (1 | 16 | 32 | 64, Direct-RX TP4 BF16-wire reduce + shared post-MME rescale) single-chunk helper.
static inline void cb_final1_rx3_bf16_rsc(tensor y, tensor rx0, tensor rx1, tensor rx2,
                                          tensor shared, tensor sh_col_scale, tensor out,
                                          float64 rs_v, int col, int tok, int y_l0cs, int sh_l0cs) {
  const bfloat128 sh  = sh_l0cs ? cb_ld_bf16_l0cs(col, tok, shared) : cb_ld_bf16_safe(col, tok, shared);
  const bfloat128 y0b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, y) : cb_ld_bf16_safe(col, tok, y);
  const bfloat128 p0b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx0) : cb_ld_bf16_safe(col, tok, rx0);
  const bfloat128 p1b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx1) : cb_ld_bf16_safe(col, tok, rx1);
  const bfloat128 p2b = y_l0cs ? cb_ld_bf16_l0cs(col, tok, rx2) : cb_ld_bf16_safe(col, tok, rx2);
  const float64 csl   = cb_ld_f32_safe(col, 0, sh_col_scale);
  const float64 csh   = cb_ld_f32_safe(col + 64, 0, sh_col_scale);
  const float128 s    = convert_bfloat128_to_float128(sh, SW_LINEAR);
  const float128 y0   = convert_bfloat128_to_float128(y0b, SW_LINEAR);
  const float128 p0   = convert_bfloat128_to_float128(p0b, SW_LINEAR);
  const float128 p1   = convert_bfloat128_to_float128(p1b, SW_LINEAR);
  const float128 p2   = convert_bfloat128_to_float128(p2b, SW_LINEAR);
  float128 o;
  o.v1 = v_f32_add_b(cb_add4_ordered(y0.v1, p0.v1, p1.v1, p2.v1), (s.v1 * csl) * rs_v);
  o.v2 = v_f32_add_b(cb_add4_ordered(y0.v2, p0.v2, p1.v2, p2.v2), (s.v2 * csh) * rs_v);
  v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
}

// Helper: insert one valid (row, eid) into ascending-eid local tables (stable for equal eids).
static inline int cb_insert_slot(int n, int row, int eid) {
  int j = n;
  while (j > 0 && g_cb_eids[j - 1] > eid) {
    g_cb_eids[j] = g_cb_eids[j - 1];
    g_cb_rows[j] = g_cb_rows[j - 1];
    --j;
  }
  g_cb_eids[j] = eid;
  g_cb_rows[j] = row;
  return n + 1;
}

// Insert one valid (row, eid) into register triple (r0..r2, e0..e2) when n < 3,
// spilling to g_cb_rows/g_cb_eids only when n >= 3 (exact stable ascending-eid order).
#define CB_INS_REG(row_v, eid_v)                                \
  do {                                                          \
    const int _rv = (row_v);                                    \
    if (_rv >= 0) {                                             \
      const int _ev = (eid_v);                                  \
      if (n == 0) {                                             \
        r0 = _rv; e0 = _ev;                                     \
        n = 1;                                                  \
      } else if (n == 1) {                                      \
        if (e0 > _ev) {                                         \
          r1 = r0; e1 = e0;                                     \
          r0 = _rv; e0 = _ev;                                   \
        } else {                                                \
          r1 = _rv; e1 = _ev;                                   \
        }                                                       \
        n = 2;                                                  \
      } else if (n == 2) {                                      \
        if (e1 > _ev) {                                         \
          r2 = r1; e2 = e1;                                     \
          if (e0 > _ev) {                                       \
            r1 = r0; e1 = e0;                                   \
            r0 = _rv; e0 = _ev;                                 \
          } else {                                              \
            r1 = _rv; e1 = _ev;                                 \
          }                                                     \
        } else {                                                \
          r2 = _rv; e2 = _ev;                                   \
        }                                                       \
        n = 3;                                                  \
      } else {                                                  \
        if (n == 3) {                                           \
          g_cb_rows[0] = r0; g_cb_eids[0] = e0;                 \
          g_cb_rows[1] = r1; g_cb_eids[1] = e1;                 \
          g_cb_rows[2] = r2; g_cb_eids[2] = e2;                 \
        }                                                       \
        n = cb_insert_slot(n, _rv, _ev);                        \
      }                                                         \
    }                                                           \
  } while (0)

void main(tensor route_out, tensor slot_row, tensor slot_eid, tensor y, tensor shared, tensor out,
          tensor rx0, tensor rx1, tensor rx2, int mode, int top_k) {
  const int base_mode      = mode & 0x0F;
  const int fused_rx3      = ((mode & 16) != 0) ? 1 : 0;
  const int rescale_shared = ((mode & 32) != 0) ? 1 : 0;
  const int rx_is_bf16     = ((mode & 64) != 0) ? 1 : 0;
  if ((mode & ~0x7F) != 0 ||
      (base_mode == 0 && (fused_rx3 != 0 || rescale_shared != 0 || rx_is_bf16 != 0)) ||
      (rx_is_bf16 != 0 && fused_rx3 == 0)) return;

  const int5 begin = get_index_space_offset();
  const int5 end = begin + get_index_space_size();
  const int dim = get_dim_size(y, 0);
  const int toks = get_dim_size(y, 1);
  const int c_lim = (dim + 127) >> 7;
  const int c_beg = begin[0] > 0 ? begin[0] : 0;
  const int c_end = end[0] < c_lim ? end[0] : c_lim;
  const int t_beg = begin[1] > 0 ? begin[1] : 0;
  const int t_end = end[1] < toks ? end[1] : toks;
  if (c_beg >= c_end || t_beg >= t_end) return;

  const int c_full = dim >> 7;
  const int c_full_end = c_end < c_full ? c_end : c_full;

  if (base_mode != 0) {
    const int sh_dim0 = get_dim_size(shared, 0);
    const int sh_dim1 = get_dim_size(shared, 1);
    const int sh_l0cs = ((c_full_end << 7) <= sh_dim0 && t_end <= sh_dim1) ? 1 : 0;
    if (rescale_shared != 0) {
      if ((int)get_dim_size(route_out, 0) < toks || (int)get_dim_size(slot_row, 0) < dim) {
        return;
      }
      if (fused_rx3 != 0) {
        if ((int)get_dim_size(rx0, 0) < dim || (int)get_dim_size(rx0, 1) < toks ||
            (int)get_dim_size(rx1, 0) < dim || (int)get_dim_size(rx1, 1) < toks ||
            (int)get_dim_size(rx2, 0) < dim || (int)get_dim_size(rx2, 1) < toks) {
          return;
        }
        if (rx_is_bf16 != 0) {
#ifdef __clang__
          #pragma clang loop unroll(disable)
#endif
          for (int tok = t_beg; tok < t_end; ++tok) {
            const float rs_s   = s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, route_out));
            const float64 rs_v = (float64)rs_s;
            int c = c_beg;
#ifdef __clang__
            #pragma clang loop unroll(disable)
#endif
            for (; c < c_full_end; ++c) {
              cb_final1_rx3_bf16_rsc(y, rx0, rx1, rx2, shared, slot_row, out, rs_v, c << 7, tok, 1, sh_l0cs);
            }
            if (c < c_end) {
              cb_final1_rx3_bf16_rsc(y, rx0, rx1, rx2, shared, slot_row, out, rs_v, c << 7, tok, 0, 0);
            }
          }
          return;
        }
#ifdef __clang__
        #pragma clang loop unroll(disable)
#endif
        for (int tok = t_beg; tok < t_end; ++tok) {
          const float rs_s   = s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, route_out));
          const float64 rs_v = (float64)rs_s;
          int c = c_beg;
#ifdef __clang__
          #pragma clang loop unroll(disable)
#endif
          for (; c < c_full_end; ++c) {
            cb_final1_rx3_rsc(y, rx0, rx1, rx2, shared, slot_row, out, rs_v, c << 7, tok, 1, sh_l0cs);
          }
          if (c < c_end) {
            cb_final1_rx3_rsc(y, rx0, rx1, rx2, shared, slot_row, out, rs_v, c << 7, tok, 0, 0);
          }
        }
        return;
      }
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int tok = t_beg; tok < t_end; ++tok) {
        const float rs_s   = s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, route_out));
        const float64 rs_v = (float64)rs_s;
        int c = c_beg;
        if (sh_l0cs) {
          c = cb_final_rsc_pipe2_l0cs(y, shared, slot_row, out, rs_v, c_beg, c_full_end, tok);
          if (c < c_full_end) {
            cb_final1_rsc(y, shared, slot_row, out, rs_v, c << 7, tok, 1, 1);
            ++c;
          }
        } else {
#ifdef __clang__
          #pragma clang loop unroll(disable)
#endif
          for (; c < c_full_end; ++c) {
            cb_final1_rsc(y, shared, slot_row, out, rs_v, c << 7, tok, 1, 0);
          }
        }
        if (c < c_end) {
          cb_final1_rsc(y, shared, slot_row, out, rs_v, c << 7, tok, 0, 0);
        }
      }
      return;
    }
    if (fused_rx3 != 0) {
      if ((int)get_dim_size(rx0, 0) < dim || (int)get_dim_size(rx0, 1) < toks ||
          (int)get_dim_size(rx1, 0) < dim || (int)get_dim_size(rx1, 1) < toks ||
          (int)get_dim_size(rx2, 0) < dim || (int)get_dim_size(rx2, 1) < toks) {
        return;
      }
      if (rx_is_bf16 != 0) {
#ifdef __clang__
        #pragma clang loop unroll(disable)
#endif
        for (int tok = t_beg; tok < t_end; ++tok) {
          int c = c_beg;
#ifdef __clang__
          #pragma clang loop unroll(disable)
#endif
          for (; c < c_full_end; ++c) {
            cb_final1_rx3_bf16(y, rx0, rx1, rx2, shared, out, c << 7, tok, 1, sh_l0cs);
          }
          if (c < c_end) cb_final1_rx3_bf16(y, rx0, rx1, rx2, shared, out, c << 7, tok, 0, 0);
        }
        return;
      }
      if (sh_l0cs) {
#ifdef __clang__
        #pragma clang loop unroll(disable)
#endif
        for (int tok = t_beg; tok < t_end; ++tok) {
          int c = cb_final_rx3_pipe2_l0cs(y, rx0, rx1, rx2, shared, out, c_beg, c_full_end, tok);
          if (c < c_full_end) {
            cb_final1_rx3(y, rx0, rx1, rx2, shared, out, c << 7, tok, 1, 1);
            ++c;
          }
          if (c < c_end) cb_final1_rx3(y, rx0, rx1, rx2, shared, out, c << 7, tok, 0, 0);
        }
      } else {
#ifdef __clang__
        #pragma clang loop unroll(disable)
#endif
        for (int tok = t_beg; tok < t_end; ++tok) {
          int c = c_beg;
#ifdef __clang__
          #pragma clang loop unroll(disable)
#endif
          for (; c < c_full_end; ++c) {
            cb_final1_rx3(y, rx0, rx1, rx2, shared, out, c << 7, tok, 1, 0);
          }
          if (c < c_end) cb_final1_rx3(y, rx0, rx1, rx2, shared, out, c << 7, tok, 0, 0);
        }
      }
      return;
    }
    if (sh_l0cs) {
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int tok = t_beg; tok < t_end; ++tok) {
        int c = cb_final_pipe4(y, shared, out, c_beg, c_full_end, tok, 1);
        c = cb_final_tile2(y, shared, out, c, c_full_end, tok, 1);
        if (c < c_full_end) {
          cb_final1(y, shared, out, c << 7, tok, 1, 1);
          ++c;
        }
        if (c < c_end) cb_final1(y, shared, out, c << 7, tok, 0, 0);
      }
    } else {
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int tok = t_beg; tok < t_end; ++tok) {
        int c = cb_final_pipe4(y, shared, out, c_beg, c_full_end, tok, 0);
        c = cb_final_tile2(y, shared, out, c, c_full_end, tok, 0);
        if (c < c_full_end) {
          cb_final1(y, shared, out, c << 7, tok, 1, 0);
          ++c;
        }
        if (c < c_end) cb_final1(y, shared, out, c << 7, tok, 0, 0);
      }
    }
    return;
  }

  const int k = top_k < 0 ? 0 : (top_k > CB_MAXK ? CB_MAXK : top_k);

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int tok = t_beg; tok < t_end; ++tok) {
    int n = 0;
    int r0 = 0, r1 = 0, r2 = 0;
    int e0 = 0, e1 = 0, e2 = 0;

    if (k == 6) {
      // Unrolled batch issue of all 6 slot_row loads; skip slot_eid entirely when all 6 are < 0.
      const int sr0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, slot_row));
      const int sr1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, slot_row));
      const int sr2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, slot_row));
      const int sr3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, slot_row));
      const int sr4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, slot_row));
      const int sr5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, slot_row));

      if ((sr0 & sr1 & sr2 & sr3 & sr4 & sr5) < 0) {
        cb_partial_n0_fast(y, c_beg, c_end, tok);
        continue;
      }

      const int se0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, slot_eid));
      const int se1 = s_i32_ld_g(gen_addr((int5){1, tok, 0, 0, 0}, slot_eid));
      const int se2 = s_i32_ld_g(gen_addr((int5){2, tok, 0, 0, 0}, slot_eid));
      const int se3 = s_i32_ld_g(gen_addr((int5){3, tok, 0, 0, 0}, slot_eid));
      const int se4 = s_i32_ld_g(gen_addr((int5){4, tok, 0, 0, 0}, slot_eid));
      const int se5 = s_i32_ld_g(gen_addr((int5){5, tok, 0, 0, 0}, slot_eid));

      CB_INS_REG(sr0, se0);
      CB_INS_REG(sr1, se1);
      CB_INS_REG(sr2, se2);
      CB_INS_REG(sr3, se3);
      CB_INS_REG(sr4, se4);
      CB_INS_REG(sr5, se5);
    } else if (k == 1) {
      const int sr0 = s_i32_ld_g(gen_addr((int5){0, tok, 0, 0, 0}, slot_row));
      if (sr0 >= 0) {
        r0 = sr0;
        n = 1;
      }
    } else {
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int idx = 0; idx < k; ++idx) {
        const int5 at = {idx, tok, 0, 0, 0};
        const int row = s_i32_ld_g(gen_addr(at, slot_row));
        if (row < 0) continue;
        const int eid = s_i32_ld_g(gen_addr(at, slot_eid));
        n = cb_insert_slot(n, row, eid);
      }
      if (n >= 1) r0 = g_cb_rows[0];
      if (n >= 2) r1 = g_cb_rows[1];
      if (n >= 3) r2 = g_cb_rows[2];
    }

    if (n == 0) {
      cb_partial_n0_fast(y, c_beg, c_end, tok);
      continue;
    }

    int c = c_beg;
    if (n == 1) {
      c = cb_partial_n1_pipe8(route_out, y, r0, c_beg, c_full_end, tok);
      c = cb_partial_n1_tile4(route_out, y, r0, c, c_full_end, tok);
    } else if (n == 2) {
      c = cb_partial_n2_pipe4(route_out, y, r0, r1, c_beg, c_full_end, tok);
    } else if (n == 3) {
      c = cb_partial_n3_pipe4(route_out, y, r0, r1, r2, c_beg, c_full_end, tok);
    } else {
      c = cb_partial_ng_pipe4(route_out, y, n, c_beg, c_full_end, tok);
    }

    if (c < c_end) {
      if (n <= 3) {
        g_cb_rows[0] = r0;
        if (n >= 2) g_cb_rows[1] = r1;
        if (n >= 3) g_cb_rows[2] = r2;
      }
      if (c + 1 < c_full_end) {
        cb_partial2_l0cs(route_out, y, n, c << 7, tok);
        c += 2;
      }
      if (c < c_full_end) {
        cb_partial1(route_out, y, n, c << 7, tok, 1);
        ++c;
      }
      if (c < c_end) {
        cb_partial1(route_out, y, n, c << 7, tok, 0);
      }
    }
  }
}
