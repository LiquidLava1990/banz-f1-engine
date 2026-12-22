// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: TP4 Shared-Expert Folded MoE Combine TPC Kernel (`banz_dsv4_moe_combine_tp4_f32.c`).
//
// Companion to `banz_dsv4_moe_combine_f32.c` for `BANZ_DSV41_STEP_SHARED_TP4=1`:
//   - mode 32 (0 | 32, pre-AR fold on `moe_combine`):
//       y[:, n] = sum_{i in local_r} f32(route_out[:, slot_row[i, n]])
//               + (f32(shared[:, n]) * sh_col_scale[:]) * sh_row_scale[n]
//       T0=route_out BF16 [D, Rr], T1=slot_row I32 [K, N], T2=slot_eid I32 [K, N],
//       T3=y FP32 [D, N], T4=shared BF16 [D, N], T5=sh_row_scale FP32 [N], T6=sh_col_scale FP32 [D].
//   - mode 2 (post-AR FP32 -> BF16 cast, zero shared read):
//       out[:, n] = bf16_rhne(y[:, n])
//       T3=y FP32 [D, N], T5=out BF16 [D, N].
//   - mode 18 (2 | 16, Direct-RX FP32 reduce without shared read):
//       out[:, n] = bf16_rhne((((y[:, n] + rx0[:, n]) + rx1[:, n]) + rx2[:, n]))
//       T3=y, T5=out, T6=rx0, T7=rx1, T8=rx2 (FP32 [D, N]).
//   - mode 82 (2 | 16 | 64, Direct-RX BF16-wire reduce without shared read):
//       out[:, n] = bf16_rhne((((f32(y) + f32(rx0)) + f32(rx1)) + f32(rx2)))
//       T3=y, T6=rx0, T7=rx1, T8=rx2 (BF16 [D, N]), T5=out (BF16 [D, N]).
//
// Gaudi 2 TPC Hardware Hygiene:
//   - Strictly < 16 KiB `.text`, 0 B `.rodata`, 0 SFU LUTs (`.tpc_metadata[4] == 0x00`), 0 VRF spills
//   - NEVER uses `SW_L0CS` on stores or sub-256B loads
//
// Grid Geometry:
//   {ceil(D / 128), N, 1, 1, 1} (identical to `banz_dsv4_moe_combine_f32.c`).

#define CBTP4_MAXK 16

static __local__ int g_cbtp4_rows[CBTP4_MAXK];
static __local__ int g_cbtp4_eids[CBTP4_MAXK];

static inline bfloat128 cbtp4_ld_bf16(int col, int row, tensor t, int use_l0cs) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return use_l0cs ? v_bf16_ld_tnsr_b(at, t, SW_L0CS) : v_bf16_ld_tnsr_b(at, t, 0);
#else
  (void)use_l0cs;
  return v_bf16_ld_tnsr_b(at, t);
#endif
}

static inline float64 cbtp4_ld_f32(int col, int row, tensor t, int use_l0cs) {
  const int5 at = {col, row, 0, 0, 0};
#ifdef __TPC__
  return use_l0cs ? v_f32_ld_tnsr_b(at, t, SW_L0CS) : v_f32_ld_tnsr_b(at, t, 0);
#else
  (void)use_l0cs;
  return v_f32_ld_tnsr_b(at, t);
#endif
}

static inline float64 cbtp4_add4_ordered(float64 r0, float64 r1, float64 r2, float64 r3) {
  const float64 s01  = v_f32_add_b(r0, r1);
  const float64 s012 = v_f32_add_b(s01, r2);
  return v_f32_add_b(s012, r3);
}

static inline int cbtp4_insert_slot(int n, int row, int eid) {
  int j = n;
#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  while (j > 0 && g_cbtp4_eids[j - 1] > eid) {
    g_cbtp4_eids[j] = g_cbtp4_eids[j - 1];
    g_cbtp4_rows[j] = g_cbtp4_rows[j - 1];
    --j;
  }
  g_cbtp4_eids[j] = eid;
  g_cbtp4_rows[j] = row;
  return n + 1;
}

void main(tensor route_out, tensor slot_row, tensor slot_eid, tensor y, tensor shared, tensor out,
          tensor rx0, tensor rx1, tensor rx2, int mode, int top_k) {
  const int base_mode      = mode & 0x0F;
  const int fused_rx3      = ((mode & 16) != 0) ? 1 : 0;
  const int rescale_shared = ((mode & 32) != 0) ? 1 : 0;
  const int rx_is_bf16     = ((mode & 64) != 0) ? 1 : 0;
  if ((mode & ~0x7F) != 0) return;
  if (!(mode == 32 || (base_mode == 2 && rescale_shared == 0 && (rx_is_bf16 == 0 || fused_rx3 != 0)))) {
    return;
  }

  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();
  const int dim    = get_dim_size(y, 0);
  const int toks   = get_dim_size(y, 1);
  const int c_lim  = (dim + 127) >> 7;
  const int c_beg  = begin[0] > 0 ? begin[0] : 0;
  const int c_end  = end[0] < c_lim ? end[0] : c_lim;
  const int t_beg  = begin[1] > 0 ? begin[1] : 0;
  const int t_end  = end[1] < toks ? end[1] : toks;
  if (c_beg >= c_end || t_beg >= t_end) return;

  const int c_full     = dim >> 7;
  const int c_full_end = c_end < c_full ? c_end : c_full;

  if (base_mode == 2) {
    if (fused_rx3 != 0) {
      if ((int)get_dim_size(rx0, 0) < dim || (int)get_dim_size(rx0, 1) < toks ||
          (int)get_dim_size(rx1, 0) < dim || (int)get_dim_size(rx1, 1) < toks ||
          (int)get_dim_size(rx2, 0) < dim || (int)get_dim_size(rx2, 1) < toks) {
        return;
      }
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int tok = t_beg; tok < t_end; ++tok) {
#ifdef __clang__
        #pragma clang loop unroll(disable)
#endif
        for (int c = c_beg; c < c_end; ++c) {
          const int col    = c << 7;
          const int y_l0cs = (c < c_full_end) ? 1 : 0;
          float128 o;
          if (rx_is_bf16 != 0) {
            const float128 y0 = convert_bfloat128_to_float128(cbtp4_ld_bf16(col, tok, y, y_l0cs), SW_LINEAR);
            const float128 p0 = convert_bfloat128_to_float128(cbtp4_ld_bf16(col, tok, rx0, y_l0cs), SW_LINEAR);
            const float128 p1 = convert_bfloat128_to_float128(cbtp4_ld_bf16(col, tok, rx1, y_l0cs), SW_LINEAR);
            const float128 p2 = convert_bfloat128_to_float128(cbtp4_ld_bf16(col, tok, rx2, y_l0cs), SW_LINEAR);
            o.v1 = cbtp4_add4_ordered(y0.v1, p0.v1, p1.v1, p2.v1);
            o.v2 = cbtp4_add4_ordered(y0.v2, p0.v2, p1.v2, p2.v2);
          } else {
            const float64 y0l = cbtp4_ld_f32(col, tok, y, y_l0cs);
            const float64 y0h = cbtp4_ld_f32(col + 64, tok, y, y_l0cs);
            const float64 p0l = cbtp4_ld_f32(col, tok, rx0, y_l0cs);
            const float64 p0h = cbtp4_ld_f32(col + 64, tok, rx0, y_l0cs);
            const float64 p1l = cbtp4_ld_f32(col, tok, rx1, y_l0cs);
            const float64 p1h = cbtp4_ld_f32(col + 64, tok, rx1, y_l0cs);
            const float64 p2l = cbtp4_ld_f32(col, tok, rx2, y_l0cs);
            const float64 p2h = cbtp4_ld_f32(col + 64, tok, rx2, y_l0cs);
            o.v1 = cbtp4_add4_ordered(y0l, p0l, p1l, p2l);
            o.v2 = cbtp4_add4_ordered(y0h, p0h, p1h, p2h);
          }
          v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
        }
      }
      return;
    }

#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int tok = t_beg; tok < t_end; ++tok) {
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int c = c_beg; c < c_end; ++c) {
        const int col    = c << 7;
        const int y_l0cs = (c < c_full_end) ? 1 : 0;
        float128 o;
        o.v1 = cbtp4_ld_f32(col, tok, y, y_l0cs);
        o.v2 = cbtp4_ld_f32(col + 64, tok, y, y_l0cs);
        v_bf16_st_tnsr((int5){col, tok, 0, 0, 0}, out, convert_float128_to_bfloat128(o, SW_LINEAR | SW_RHNE));
      }
    }
    return;
  }

  // Mode 32: routed rank partial + rescaled TP4 shared partial -> FP32 y.
  const int sh_dim0 = get_dim_size(shared, 0);
  const int sh_dim1 = get_dim_size(shared, 1);
  if (sh_dim0 < dim || sh_dim1 < toks ||
      (int)get_dim_size(out, 0) < toks || (int)get_dim_size(rx0, 0) < dim) {
    return;
  }
  const int sh_l0cs = ((c_full_end << 7) <= sh_dim0 && t_end <= sh_dim1) ? 1 : 0;
  const int k       = top_k < 0 ? 0 : (top_k > CBTP4_MAXK ? CBTP4_MAXK : top_k);

#ifdef __clang__
  #pragma clang loop unroll(disable)
#endif
  for (int tok = t_beg; tok < t_end; ++tok) {
    int n = 0;
#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int idx = 0; idx < k; ++idx) {
      const int5 at  = {idx, tok, 0, 0, 0};
      const int  row = s_i32_ld_g(gen_addr(at, slot_row));
      if (row < 0) continue;
      const int eid = s_i32_ld_g(gen_addr(at, slot_eid));
      n = cbtp4_insert_slot(n, row, eid);
    }
    const float   rs_s = s_f32_ld_g(gen_addr((int5){tok, 0, 0, 0, 0}, out));
    const float64 rs_v = (float64)rs_s;

#ifdef __clang__
    #pragma clang loop unroll(disable)
#endif
    for (int c = c_beg; c < c_end; ++c) {
      const int col      = c << 7;
      const int use_l0cs = (c < c_full_end) ? 1 : 0;
      float64 a1 = 0.0f, a2 = 0.0f;
#ifdef __clang__
      #pragma clang loop unroll(disable)
#endif
      for (int i = 0; i < n; ++i) {
        const bfloat128 raw = cbtp4_ld_bf16(col, g_cbtp4_rows[i], route_out, use_l0cs);
        const float128  v   = convert_bfloat128_to_float128(raw, SW_LINEAR);
        a1 = a1 + v.v1;
        a2 = a2 + v.v2;
      }
      const bfloat128 sh  = cbtp4_ld_bf16(col, tok, shared, use_l0cs ? sh_l0cs : 0);
      const float64   csl = cbtp4_ld_f32(col, 0, rx0, 0);
      const float64   csh = cbtp4_ld_f32(col + 64, 0, rx0, 0);
      const float128  s   = convert_bfloat128_to_float128(sh, SW_LINEAR);
      a1 = v_f32_add_b(a1, (s.v1 * csl) * rs_v);
      a2 = v_f32_add_b(a2, (s.v2 * csh) * rs_v);
      v_f32_st_tnsr((int5){col, tok, 0, 0, 0}, y, a1);
      v_f32_st_tnsr((int5){col + 64, tok, 0, 0, 0}, y, a2);
    }
  }
}
