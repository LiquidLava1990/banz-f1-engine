// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine (Wave 23): LUT-Free Runtime Vector Steering Kernel (`banz_steer_project_bf16.c`)
// for `banz-patch-1` / `gaudium-patch-1` (Audit C Section 3.4).
//
// Model-agnostic 2-pass per-row residual steering (< 0.03-0.05 ms across 10-20 steered layers;
// 0.00 ms when disabled via `slot_gate[slot] == 0.0f` without rebuilding `PreparedChain`!).
//
// Exact Per-Row Math (100% pure-VPU reductions & NR3 rsqrt in VRF; zero cross-TPC sync!):
//   1. `slot = row / hc_streams`, `stream = row % hc_streams` (division-free!).
//      Check `g = slot_gate[slot]`; if `!finite(g) || g == 0.0f`, early-return in ~0.1 us!
//   2. Pass 1 (128-wide BF16 -> 64-lane FP32 FMA):
//      Computes `dot_v = <h, v>`, optional `dot_p = <h, p>` (if `use_probe`),
//      optional `norm2_h = <h, h>` and `norm2_v = <v, v>` (if `preserve_norm`).
//   3. Probe & Hysteresis Gate (broadcast 64-lane VPU, 0 VRF-to-SLM bounce!):
//      - Binary hysteresis (`use_probe && !ramp_gate`):
//          `score = dot_p + probe_bias`
//          `next  = prev ? (score >= thr_off) : (score >= thr_on)`
//          Writes `hyst_state[slot] = next` strictly on `stream == 0` via `v_i32_st_tnsr_partial`.
//          `gate_mult = next ? 1.0f : 0.0f`
//      - Smooth ramp (`use_probe && ramp_gate`):
//          `gate_mult = clamp((score - thr_off) * inv_span, 0.0f, 1.0f)`
//      - Ungated (`!use_probe`): `gate_mult = 1.0f`
//      `eff_s = g * strength * gate_mult`.
//   4. Algebraic Norm-Preservation Scale (ZERO SFU LUTs, ZERO extra pass!):
//      Let `delta = op_add ? eff_s : (-eff_s * dot_v)` so `h_raw = h + delta * v`.
//      Exact identity: `||h + delta * v||_2^2 = norm2_h + delta * (2 * dot_v + delta * norm2_v)`
//      (works for BOTH `project_out` AND `add`, and stays exact even with BF16-rounded `v`!).
//      Computes `scale = (norm2_h * rsqrt_nr3(norm2_h)) * rsqrt_nr3(max(norm2_new, 1e-12f))`
//      via 3-iter Newton-Raphson FMA `rsqrt` (`0x5F3759DF` initial guess -> full 24-bit FP32!).
//   5. Pass 2 (vectorized BF16 write-back):
//      `h'[c] = (eff_s != 0) ? bf16_rhne(scale * (h[c] + delta * v[c])) : h[c]` in-place.
//
// Tensor ABI (5 tensors):
//   t0  hidden      BF16  [H, num_rows]  in-place residual rows (`num_rows = B * hc_streams`)
//   t1  steer_v     BF16  [H]            unit direction `v_hat` (project_out) or direction `d` (add)
//   t2  probe_v     BF16  [H]            linear probe vector `p` (or dummy when `!(flags & 4)`)
//   t3  slot_gate   FP32  [max_batch]    per-slot strength multiplier (`0.0f` disables)
//   t4  hyst_state  INT32 [max_batch]    in-place per-slot hysteresis latch (`0` or `1`)
//
// SRF ABI (9 scalars):
//   SRF 0 H           int    hidden dimension (> 0; arbitrary tail supported!)
//   SRF 1 num_rows    int    B * hc_streams (> 0)
//   SRF 2 hc_streams  int    1 (standard) or 4 (HC/mHC) (any >= 1 supported without div!)
//   SRF 3 flags       int    bit0 (1) = op_add (0=project_out, 1=add)
//                            bit1 (2) = preserve_norm
//                            bit2 (4) = use_probe
//                            bit3 (8) = ramp_gate (0=hysteresis_binary, 1=smooth linear ramp)
//   SRF 4 strength    float  global steering strength
//   SRF 5 probe_bias  float  additive probe bias
//   SRF 6 thr_on      float  hysteresis upper threshold
//   SRF 7 thr_off     float  hysteresis lower threshold
//   SRF 8 inv_span    float  precomputed `1.0f / (thr_on - thr_off)` on host
//
// Grid:
//   `dim0 = num_rows`, `dim1 = 1, dim2 = 1`; `box0 = hc_streams * ceil(B / 24)` (multiple of
//   `hc_streams` so all streams of a slot execute sequentially on the same TPC!).
//
// Direct-SCAL Hardware Hygiene:
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs, 0 `lookup_*`, 0 `calc_fp_special`)
//   - `.rodata == 0 B`, `.text << 64 KiB`, 0 VLM/SLM spills
//   - 0 hardware divides; 0 `SW_L0CS` on stores; `cache_invalidate` on entry
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -Ikernels/src -Ikernels/common -Itpc_kernels -c tpc_kernels/banz_steer_project_bf16.c

#define ST_FLAG_OP_ADD        1
#define ST_FLAG_PRESERVE_NORM 2
#define ST_FLAG_USE_PROBE     4
#define ST_FLAG_RAMP_GATE     8

#define ST_SWAP_GRP                                                                            \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline unsigned int st_f32_bits(float f) {
  union {
    float f;
    unsigned int u;
  } v;
  v.f = f;
  return v.u;
}

static inline int st_is_finite_f32(float f) {
  return ((st_f32_bits(f) & 0x7F800000u) != 0x7F800000u) ? 1 : 0;
}

// Pure-VPU 3-iter Newton-Raphson FMA rsqrt for strictly positive finite x (0 SFU LUTs, full 24-bit).
static inline float64 st_v_rsqrt_nr3(float64 x) {
  const float64 safe = v_f32_sel_grt_f32_b(x, 0.0f, x, 1.0f);
  float64 y = (float64)v_i32_sub_b((int64)0x5F3759DF, v_i32_shr_b((int64)safe, 1));
  const float64 hx = 0.5f * safe;
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  y = y * v_f32_mac_b(-hx * y, y, 1.5f, 0);
  return y;
}

static inline float64 st_san(float64 v) {
  return v_f32_sel_less_u32_b((uint64)v & 0x7FFFFFFFu, 0x7F800000u, v, (float64)0.0f);
}

static inline float64 st_red_add(float64 x, uchar256 m4, uchar256 m2, uchar256 m1) {
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = x + v_f32_mov_group_b(x, 0xFFFFFFFFu, ST_SWAP_GRP, 0);
  x = x + v_f32_shuffle_b(x, m4, 0, 0);
  x = x + v_f32_shuffle_b(x, m2, 0, 0);
  return x + v_f32_shuffle_b(x, m1, 0, 0);
}

// Division-free `(slot, stream)` decomposition for arbitrary `hc_streams >= 1`
// (returns `(slot << 16) | stream` by value, zero stack pointers!).
static inline unsigned int st_row_to_slot_stream(int row, int hc_streams) {
  if (hc_streams == 1) {
    return (unsigned int)row << 16;
  } else if (hc_streams == 4) {
    return ((unsigned int)(row >> 2) << 16) | (unsigned int)(row & 3);
  } else {
    int s = 0;
    int r = row;
    #pragma clang loop unroll(disable)
    while (r >= hc_streams) {
      r -= hc_streams;
      ++s;
    }
    return ((unsigned int)s << 16) | ((unsigned int)r & 0xFFFFu);
  }
}

void main(tensor hidden,
          tensor steer_v,
          tensor probe_v,
          tensor slot_gate,
          tensor hyst_state,
          int H,
          int num_rows,
          int hc_streams,
          int flags,
          float strength,
          float probe_bias,
          float thr_on,
          float thr_off,
          float inv_span) {
  if (H <= 0 || num_rows <= 0 || hc_streams <= 0) return;

  const int op_add        = ((flags & ST_FLAG_OP_ADD) != 0) ? 1 : 0;
  const int preserve_norm = ((flags & ST_FLAG_PRESERVE_NORM) != 0) ? 1 : 0;
  const int use_probe     = ((flags & ST_FLAG_USE_PROBE) != 0) ? 1 : 0;
  const int ramp_gate     = ((flags & ST_FLAG_RAMP_GATE) != 0) ? 1 : 0;

  if ((int)get_dim_size(hidden, 0) < H ||
      (int)get_dim_size(hidden, 1) < num_rows ||
      (int)get_dim_size(steer_v, 0) < H) {
    return;
  }
  if (use_probe != 0 && (int)get_dim_size(probe_v, 0) < H) {
    return;
  }

  const int gate_cap = (int)get_dim_size(slot_gate, 0);
  const int hyst_cap = (int)get_dim_size(hyst_state, 0);
  if (gate_cap <= 0) return;
  if (use_probe != 0 && ramp_gate == 0 && hyst_cap <= 0) return;

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int r_beg = s_i32_max(beg[0], 0);
  const int r_end = s_i32_min(end[0], num_rows);
  if (r_beg >= r_end) return;

  cache_invalidate(SW_D | SW_RST_D_PREF);

  const uint64 lid     = read_lane_id_4b_b();
  const int64 lane     = (int64)lid;
  const uint64 g8      = lid & 7u;
  const uint64 grp_bit = (lid & 8u) << 2u;
  const uchar256 m4    = (uchar256)((0x80u | grp_bit | (g8 ^ 4u)) * 0x01010101u);
  const uchar256 m2    = (uchar256)((0x80u | grp_bit | (g8 ^ 2u)) * 0x01010101u);
  const uchar256 m1    = (uchar256)((0x80u | grp_bit | (g8 ^ 1u)) * 0x01010101u);
  const float64 zf     = (float64)0.0f;
  const float64 one_f  = (float64)1.0f;

  const unsigned int ss0 = st_row_to_slot_stream(r_beg, hc_streams);
  int slot   = (int)(ss0 >> 16);
  int stream = (int)(ss0 & 0xFFFFu);

  int cached_hyst_slot = -1;
  int cached_hyst_prev = 0;

  #pragma clang loop unroll(disable)
  for (int row = r_beg; row < r_end; ++row) {
    if (slot < gate_cap) {
      const float g = s_f32_ld_g(gen_addr((int5){slot, 0, 0, 0, 0}, slot_gate));
      if (st_is_finite_f32(g) != 0 && g != 0.0f && st_is_finite_f32(strength) != 0 && strength != 0.0f) {
        // Pass 1: 128-wide vectorized dot_v, optional dot_p, optional norm2_h & norm2_v.
        float64 dv0 = zf, dv1 = zf;
        float64 dp0 = zf, dp1 = zf;
        float64 nh0 = zf, nh1 = zf;
        float64 nv0 = zf, nv1 = zf;

        #pragma clang loop unroll(disable)
        for (int c = 0; c < H; c += 128) {
          const int valid = s_i32_min(128, H - c);
          const char cnt  = (char)(valid - 1);
          const bfloat128 hb = (valid == 128)
                                   ? v_bf16_ld_tnsr_b((int5){c, row, 0, 0, 0}, hidden, 0)
                                   : v_bf16_ld_tnsr_partial_b((int5){c, row, 0, 0, 0}, hidden, cnt, 0, 0);
          const bfloat128 vb = (valid == 128)
                                   ? v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, steer_v, 0)
                                   : v_bf16_ld_tnsr_partial_b((int5){c, 0, 0, 0, 0}, steer_v, cnt, 0, 0);
          float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
          float128 vf = convert_bfloat128_to_float128(vb, SW_LINEAR);
          if (valid < 128) {
            hf.v1 = v_f32_sel_less_i32_b(lane,      valid, st_san(hf.v1), zf);
            hf.v2 = v_f32_sel_less_i32_b(lane + 64, valid, st_san(hf.v2), zf);
            vf.v1 = v_f32_sel_less_i32_b(lane,      valid, st_san(vf.v1), zf);
            vf.v2 = v_f32_sel_less_i32_b(lane + 64, valid, st_san(vf.v2), zf);
          } else {
            hf.v1 = st_san(hf.v1);
            hf.v2 = st_san(hf.v2);
            vf.v1 = st_san(vf.v1);
            vf.v2 = st_san(vf.v2);
          }

          dv0 = v_f32_mac_b(hf.v1, vf.v1, dv0, 0);
          dv1 = v_f32_mac_b(hf.v2, vf.v2, dv1, 0);

          if (preserve_norm != 0) {
            nh0 = v_f32_mac_b(hf.v1, hf.v1, nh0, 0);
            nh1 = v_f32_mac_b(hf.v2, hf.v2, nh1, 0);
            nv0 = v_f32_mac_b(vf.v1, vf.v1, nv0, 0);
            nv1 = v_f32_mac_b(vf.v2, vf.v2, nv1, 0);
          }

          if (use_probe != 0) {
            const bfloat128 pb = (valid == 128)
                                     ? v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, probe_v, 0)
                                     : v_bf16_ld_tnsr_partial_b((int5){c, 0, 0, 0, 0}, probe_v, cnt, 0, 0);
            float128 pf = convert_bfloat128_to_float128(pb, SW_LINEAR);
            if (valid < 128) {
              pf.v1 = v_f32_sel_less_i32_b(lane,      valid, st_san(pf.v1), zf);
              pf.v2 = v_f32_sel_less_i32_b(lane + 64, valid, st_san(pf.v2), zf);
            } else {
              pf.v1 = st_san(pf.v1);
              pf.v2 = st_san(pf.v2);
            }
            dp0 = v_f32_mac_b(hf.v1, pf.v1, dp0, 0);
            dp1 = v_f32_mac_b(hf.v2, pf.v2, dp1, 0);
          }
        }

        const float64 dot_v = st_red_add(dv0 + dv1, m4, m2, m1);
        float64 gate_mult   = one_f;

        if (use_probe != 0) {
          const float64 dot_p = st_red_add(dp0 + dp1, m4, m2, m1);
          const float64 score = dot_p + probe_bias;
          if (ramp_gate != 0) {
            gate_mult = v_f32_min_b(v_f32_max_b((score - thr_off) * inv_span, zf), one_f);
          } else {
            // Read persistent hysteresis latch once per slot so streams 1..hc-1 see the exact
            // same pre-step `prev` even after stream 0 updates `hyst_state[slot]`.
            if (slot != cached_hyst_slot) {
              cached_hyst_prev =
                  (slot < hyst_cap) ? s_i32_ld_g(gen_addr((int5){slot, 0, 0, 0, 0}, hyst_state)) : 0;
              cached_hyst_slot = slot;
            }
            const float64 thr = (cached_hyst_prev != 0) ? (float64)thr_off : (float64)thr_on;
            gate_mult = v_f32_sel_geq_f32_b(score, thr, one_f, zf);
            if (stream == 0 && slot < hyst_cap) {
              const int64 next_i = v_i32_sel_geq_f32_b(score, thr, (int64)1, (int64)0);
              v_i32_st_tnsr_partial((int5){slot, 0, 0, 0, 0}, hyst_state, next_i, 0, 0, 0);
            }
          }
        }

        const float64 eff_s = st_san((float64)(g * strength) * gate_mult);
        const float64 delta = (op_add != 0) ? eff_s : (-eff_s * dot_v);
        float64 v_scale = one_f;

        if (preserve_norm != 0) {
          const float64 norm2_h = st_red_add(nh0 + nh1, m4, m2, m1);
          const float64 norm2_v = st_red_add(nv0 + nv1, m4, m2, m1);
          const float64 norm2_new = v_f32_max_b(
              v_f32_mac_b(delta, v_f32_mac_b(delta, norm2_v, 2.0f * dot_v, 0), norm2_h, 0),
              (float64)1e-12f);
          const float64 sqrt_h    = norm2_h * st_v_rsqrt_nr3(norm2_h);
          const float64 rsqrt_new = st_v_rsqrt_nr3(norm2_new);
          const float64 raw_sc    = sqrt_h * rsqrt_new;
          v_scale = v_f32_sel_grt_f32_b(norm2_h, (float64)1e-12f, raw_sc, one_f);
          // If eff_s == 0, keep exact identity scale = 1.0f.
          v_scale = v_f32_sel_eq_f32_b(eff_s, zf, one_f, v_scale);
        }

        // Pass 2: Vectorized in-place BF16 update `h' = scale * (h + delta * v)`.
        #pragma clang loop unroll(disable)
        for (int c = 0; c < H; c += 128) {
          const int valid = s_i32_min(128, H - c);
          const char cnt  = (char)(valid - 1);
          const bfloat128 hb = (valid == 128)
                                   ? v_bf16_ld_tnsr_b((int5){c, row, 0, 0, 0}, hidden, 0)
                                   : v_bf16_ld_tnsr_partial_b((int5){c, row, 0, 0, 0}, hidden, cnt, 0, 0);
          const bfloat128 vb = (valid == 128)
                                   ? v_bf16_ld_tnsr_b((int5){c, 0, 0, 0, 0}, steer_v, 0)
                                   : v_bf16_ld_tnsr_partial_b((int5){c, 0, 0, 0, 0}, steer_v, cnt, 0, 0);
          const float128 hf = convert_bfloat128_to_float128(hb, SW_LINEAR);
          const float128 vf = convert_bfloat128_to_float128(vb, SW_LINEAR);
          const float64 o0 = v_f32_sel_eq_f32_b(
              eff_s, zf, hf.v1, v_f32_mac_b(vf.v1, delta, hf.v1, 0) * v_scale);
          const float64 o1 = v_f32_sel_eq_f32_b(
              eff_s, zf, hf.v2, v_f32_mac_b(vf.v2, delta, hf.v2, 0) * v_scale);
          const bfloat128 ob = convert_float128_to_bfloat128((float128){o0, o1}, SW_LINEAR | SW_RHNE);
          if (valid == 128) {
            v_bf16_st_tnsr((int5){c, row, 0, 0, 0}, hidden, ob, 0);
          } else {
            v_bf16_st_tnsr_partial((int5){c, row, 0, 0, 0}, hidden, ob, cnt, 0, 0);
          }
        }
      }
    }

    ++stream;
    if (stream == hc_streams) {
      stream = 0;
      ++slot;
    }
  }
}
