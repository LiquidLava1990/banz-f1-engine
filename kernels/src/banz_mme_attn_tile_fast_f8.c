// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Compact (< 16 KiB .text) Fast 3-Stage FP8 Attention Helper
// (`kernels/src/banz_mme_attn_tile_fast_f8.c`).
//
// Dedicated compact companion ELF for full interior 128-token-aligned tiles in the 33.8 MiB
// 3-stage SRAM ping-pong MME attention pipeline (P6-12 & P6-11). Isolated from the 64 KiB
// general `banz_mme_attn_tile_bf16.c` to keep `.text` strictly < 16 KiB (avoiding icache
// thrash / large-ELF issues noted in `P6_PARITY_AND_KV_RECEIPT.md` Sec 3A).
// NOTE: Use ONLY with 3-stage overlap (`33.8 MiB`); 4-stage regresses via SRAM port contention!
// Use stock `banz_mme_attn_tile_bf16.o` for partial tail tiles, sparse indices, D=512, or BF16.
//
// Live Card-5 verified performance (`poc_3stg`, `D=256, TILE=32768, blk_toks=128`):
//   - Mode 0 (`unp_f8` blk128 8-deep continuous `UNPCK_4_TO_8`): 12.69 -> 6.98 us/tile (1.82x,
//     0.620 TB/s = 80.3% of randomized-16KiB paged HBM ceiling, 0/1,048,576 bit-exact diffs).
//   - Modes 1+2 (`sm_f8` branchless 4-way log2 fused-MAC deg-4 exp2): 17.10 -> 8.02 us (2.13x,
//     cos = 0.9999999, 0 NaN; emits `mg * ln(2)` for exact stock Mode-3 merge ABI compatibility!).
//   - Full 16-tile 512K 3-stage layer: 0.7068 -> 0.4978 ms/L (1.42x, cos=1.0000000, max=0.0).
//
// Multi-head KV support (P6-11):
//   `seq_info = (b_seq & 0xFFFF) | ((kv_h & 0xFFFF) << 16)` (identical to `banz_mme_attn_tile_bf16.c`),
//   supporting Qwen4 TP4/TP2 (`h_kv = 1`, `kv_h = 0`), Qwen4 TP1 (`h_kv = 2`, `kv_h in {0, 1}`),
//   and arbitrary `h_kv >= 1`.
//
// Modes (SRF 0 `mode`):
//   0: unpack_kv_fp8_blk128
//        t0: UINT8   [128, 128, H_kv, num_blocks]  packed signed INT4 g256 KV (host l0cd = 0!)
//        t1: FP32    [128, H_kv, num_blocks]       flat per-token FP32 scales (host l0cd = 0!)
//        t2: FP8_143 [256, tile_len]               SRAM contiguous FP8_143 tile output
//        t3: FP32    [tile_len]                    SRAM per-token FP32 scale output
//        t4: INT32   [max_blocks, batch]           page block table (host l0cd = 0!)
//        t5, t6: dummy
//        SRFs: mode=0, tile_len (%128==0), seq_info, start_blk (start_tok >> 7), 0.0f, 0, 0
//        Grid: {tile_len / 128, 1, 1}, box: {pick_box_all24(tile_len / 128), 1, 1}
//        Out-of-range block entries safely zero-fill SRAM block and emit -1.0f scale sentinel.
//   1: softmax_fp8_split_p1 (branchless 4-way log2 max + ceil-log2 v_scale max)
//        IMPORTANT (P2-3): Partials written to `t4` are in LOG2 units (`m_log2, u_log2`).
//        Mode 1 and Mode 2 MUST both come from this ELF; NEVER mix with stock natural-log
//        `banz_mme_attn_tile_bf16.o` `SM_SPLIT_P1` / `SM_SPLIT_P2`! Only Mode 2's final
//        `ml_out = [mg * ln(2), l_split, p_sc, 1.0f]` matches stock Mode 3 merge.
//        Honors `-1.0f` unmapped-block sentinel (`k_scale < 0.0f` masked to `-1e37f`, P1-1).
//        t0: FP32 [tile_len, M]          SRAM S_tile (read-only)
//        t1: FP32 [tile_len]             SRAM k_scales (`< 0.0f` = unmapped block sentinel)
//        t2: FP32 [tile_len]             SRAM v_scales
//        t3: dummy
//        t4: FP32 [4, M * k_splits]      SRAM partial (m_log2, u_log2) output (`[0..1, r*k_sp+sp]`)
//        t5: FP32 [M]                    SRAM q_scales
//        t6: dummy
//        SRFs: mode=1, tile_len (%256==0), 0, 0, scale_log2e (= softmax_scale * log2(e)),
//              k_splits (1..4096), chunk_256 (%256==0, >0)
//        Grid: {M, k_splits, 1}, box: {b0, b1, 1} (e.g. {1,1,1} for M=4, k_splits=6 -> 24 TPCs)
//   2: softmax_fp8_split_p2 (branchless 4-way fused-MAC deg-4 exp2 -> 256B FP8_143 store)
//        Honors `-1.0f` unmapped-block sentinel (`k_scale < 0.0f` -> `e = 0.0f`, P1-1).
//        MUST consume `t6` produced by this ELF's Mode 1 (log2 units, NEVER stock P1!).
//        t0, t1, t2, t5: same as mode 1
//        t3: FP8_143 [tile_len, M]       SRAM P_tile output
//        t4: FP32 [4, M * k_splits]      SRAM ml_out: [mg*ln(2), l_split, p_sc, 1.0f]
//        t6: FP32 [4, M * k_splits]      SRAM partial (m_log2, u_log2) from mode 1
//        SRFs & Grid: same as mode 1 (with mode=2).
//
// Hardware hygiene gates:
//   - Stock compile:
//       /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//           -c banz_mme_attn_tile_fast_f8.c -o banz_mme_attn_tile_fast_f8.o
//   - `.text` < 16,384 B, `.rodata` == 0 B, `.tpc_metadata[4]` == 0x00, `small_vlm = 0`.
//   - 0 SFU LUTs, 0 `SW_L0CS` on stores, 0 lane-swizzle macros, explicit 0 offset on `*_partial`,
//     strictly intra-32B-group `shuffle.u8` (`(lid8 & 32u) | 0x80u`), 0 variable-stride LOOPs.

#define FF8_LD_I4_SW (SW_UNPACK | SW_UNPCK_4_TO_8)
#define FF8_E2_CLAMP (-126.0f)
#define FF8_E2_FLOOR (0x1.0p-125f)
#define FF8_SENT     (-1.0e37f)
#define FF8_LN2      0.6931471805599453f
#define FF8_D4_C1    6.9313673388e-01f
#define FF8_D4_C2    2.4022530097e-01f
#define FF8_D4_C3    5.5838282946e-02f
#define FF8_D4_C4    9.6567102885e-03f
#define FF8_DIM(T, D) ((int)get_dim_size((T), (D)))
#define FF8_SW_SWAP_GRP                                                                        \
  (SW_GROUP0_EN | SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |                       \
   SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN)

static inline uchar256 ff8_i4_lut(uchar256 lid8) {
  const uchar256 g   = lid8 & (unsigned char)15u;
  const uchar256 neg = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)0x80u, (unsigned char)0u);
  const uchar256 mag = v_u8_sel_grt_u8_b(g, (unsigned char)7u, (unsigned char)16u - g, g);
  // Exact Gaudi 2 fp8_143 (bias 7): 0->0, 1->0x38, 2->0x40, 3->0x44, 4..8->0x48..0x50.
  uchar256 c = (unsigned char)0x40u + (mag << (unsigned char)1u);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)3u, (unsigned char)0x44u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)2u, (unsigned char)0x40u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)1u, (unsigned char)0x38u, c);
  c = v_u8_sel_eq_u8_b(mag, (unsigned char)0u, (unsigned char)0x00u, c);
  return neg | c;
}

static inline float64 ff8_red64(float64 x, int is_sum, uint64 lid) {
  const uint64 b = 0x80u | ((lid & 8u) << 2u) | (lid & 7u);
  float64 p;
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_dual_group_all_b(x, 0xFFFFFFFFu, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_mov_group_b(x, 0xFFFFFFFFu, FF8_SW_SWAP_GRP, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, (uchar256)((b ^ 4u) * 0x01010101u), 0, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, (uchar256)((b ^ 2u) * 0x01010101u), 0, 0);
  x = is_sum ? (x + p) : v_f32_max_b(x, p);
  p = v_f32_shuffle_b(x, (uchar256)((b ^ 1u) * 0x01010101u), 0, 0);
  return is_sum ? (x + p) : v_f32_max_b(x, p);
}

#define FF8_STEP(UV, LUT, HB, T2, CO)                                                          \
  do {                                                                                         \
    v_f8_st_tnsr((CO), (T2), (minifloat256)v_u8_shuffle_b((LUT), (UV) | (HB), 0, (LUT)));      \
    (CO)[1] += 1;                                                                              \
  } while (0)

void main(tensor t0, tensor t1, tensor t2, tensor t3, tensor t4, tensor t5, tensor t6,
          int mode, int tile_len, int seq_info, int start_blk,
          float scale_log2e, int k_splits, int chunk_256) {
  const int5 begin = get_index_space_offset();
  const int5 end   = begin + get_index_space_size();

  // Mode 0: Full 128-token physical block 8-deep continuous INT4 -> FP8_143 unpack (D=256, g256).
  if (mode == 0) {
    const int b_seq    = seq_info & 0xFFFF;
    const int kv_h     = (seq_info >> 16) & 0xFFFF;
    const int num_hkv  = FF8_DIM(t0, 2);
    const int num_blks = FF8_DIM(t0, 3);
    const int max_blks = FF8_DIM(t4, 0);
    // Guard alignment + all scalar gen_addr/s_i32_ld_g bounds (`t4`); tensor ld/st are HW-clamped.
    if (s_i32_min(tile_len, num_blks) <= 0 || (tile_len & 127) != 0 || start_blk < 0 ||
        kv_h >= num_hkv || b_seq >= FF8_DIM(t4, 1)) {
      return;
    }

    const int lb_beg = s_i32_max(begin[0], 0);
    const int lb_end = s_i32_min(end[0], tile_len >> 7);
    const uchar256 lid8   = read_lane_id_1b_b();
    const uchar256 hi_bit = (lid8 & (unsigned char)32u) | (unsigned char)0x80u;
    const uchar256 lut    = ff8_i4_lut(lid8);

    #pragma clang loop unroll(disable)
    for (int bi = lb_beg; bi < lb_end; ++bi) {
      const int lb = start_blk + bi;
      const int pb = ((unsigned int)lb < (unsigned int)max_blks)
                         ? s_i32_ld_g(gen_addr((int5){lb, b_seq, 0, 0, 0}, t4))
                         : -1;
      const int t_cur = bi << 7;
      float64 sv0 = (float64)(-1.0f), sv1 = (float64)(-1.0f);
      if ((unsigned int)pb >= (unsigned int)num_blks) {
        const minifloat256 zf8 = (minifloat256)(uchar256)(unsigned char)0u;
        int5 cz = {0, t_cur, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int z = 0; z < 128; ++z) {
          v_f8_st_tnsr(cz, t2, zf8);
          cz[1] += 1;
        }
      } else {
        // Hoist both full 64-elem scale vectors ahead of the 128-tok unpack to hide HBM latency.
        sv0 = v_f32_ld_tnsr_b((int5){0,  kv_h, pb, 0, 0}, t1);
        sv1 = v_f32_ld_tnsr_b((int5){64, kv_h, pb, 0, 0}, t1);
        int5 cp = {0, 0, kv_h, pb, 0};
        int5 co = {0, t_cur, 0, 0, 0};
        uchar256 u0 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u1 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u2 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u3 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u4 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u5 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u6 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        uchar256 u7 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        #pragma clang loop unroll(disable)
        for (int w = 0; w < 15; ++w) {
          FF8_STEP(u0, lut, hi_bit, t2, co); u0 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u1, lut, hi_bit, t2, co); u1 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u2, lut, hi_bit, t2, co); u2 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u3, lut, hi_bit, t2, co); u3 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u4, lut, hi_bit, t2, co); u4 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u5, lut, hi_bit, t2, co); u5 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u6, lut, hi_bit, t2, co); u6 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
          FF8_STEP(u7, lut, hi_bit, t2, co); u7 = v_u8_ld_tnsr_b(cp, t0, FF8_LD_I4_SW); cp[1] += 1;
        }
        FF8_STEP(u0, lut, hi_bit, t2, co); FF8_STEP(u1, lut, hi_bit, t2, co);
        FF8_STEP(u2, lut, hi_bit, t2, co); FF8_STEP(u3, lut, hi_bit, t2, co);
        FF8_STEP(u4, lut, hi_bit, t2, co); FF8_STEP(u5, lut, hi_bit, t2, co);
        FF8_STEP(u6, lut, hi_bit, t2, co); FF8_STEP(u7, lut, hi_bit, t2, co);
      }
      v_f32_st_tnsr((int5){t_cur,      0, 0, 0, 0}, t3, sv0);
      v_f32_st_tnsr((int5){t_cur + 64, 0, 0, 0, 0}, t3, sv1);
    }
    return;
  }

  // Guard alignment + overflow-safe scalar gen_addr/s_f32_ld_g bounds (`t5`, `t6`, P2-2).
  // `1 <= num_rows <= 65536` and `1 <= k_splits <= 4096` guarantee `num_rows * k_splits <= 2^28`
  // (strictly >= k_splits, zero int32 overflow). Vector ld_tnsr/st_tnsr are descriptor-clamped.
  const int num_rows = s_i32_min(FF8_DIM(t0, 1), FF8_DIM(t5, 0));
  if ((unsigned int)(mode - 1) > 1u || ((tile_len | chunk_256) & 255) != 0 ||
      (unsigned int)(num_rows - 1) >= 65536u || (unsigned int)(k_splits - 1) >= 4096u ||
      s_i32_min(tile_len, chunk_256) <= 0) {
    return;
  }
  if (mode == 2 && (FF8_DIM(t6, 0) < 2 || num_rows * k_splits > FF8_DIM(t6, 1))) {
    return;
  }

  const int r_beg  = s_i32_max(begin[0], 0);
  const int r_en   = s_i32_min(end[0], num_rows);
  const int sp_beg = s_i32_max(begin[1], 0);
  const int sp_en  = s_i32_min(end[1], k_splits);

  #pragma clang loop unroll(disable)
  for (int r = r_beg; r < r_en; ++r) {
    const float rsc_s = scale_log2e * s_f32_ld_g(gen_addr((int5){r, 0, 0, 0, 0}, t5));
    const int rb = r * k_splits;
    #pragma clang loop unroll(disable)
    for (int sp = sp_beg; sp < sp_en; ++sp) {
      const int c_beg  = s_i32_min(sp * chunk_256, tile_len);
      const int c_end  = s_i32_min(c_beg + chunk_256, tile_len);
      const int ml_row = rb + sp;

      float64 r_a = (float64)0.0f, r_b = (float64)0.0f;
      float mg = FF8_SENT, p_sc_f = 1.0f;

      if (mode == 1) {
        // Branchless 4-way log2-space Pass 1: per-split (m_log2, u_log2).
        const float64 sent = (float64)FF8_SENT;
        float64 mx0 = sent, mx1 = sent, mx2 = sent, mx3 = sent;
        float64 ux0 = sent, ux1 = sent, ux2 = sent, ux3 = sent;
        int5 cs = {c_beg, r, 0, 0, 0}, ck = {c_beg, 0, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int c = c_beg; c < c_end; c += 256) {
          const float64 k0 = v_f32_ld_tnsr_b(ck, t1); const float64 v0 = v_f32_abs_b(v_f32_ld_tnsr_b(ck, t2)); ck[0] += 64;
          const float64 k1 = v_f32_ld_tnsr_b(ck, t1); const float64 v1 = v_f32_abs_b(v_f32_ld_tnsr_b(ck, t2)); ck[0] += 64;
          const float64 k2 = v_f32_ld_tnsr_b(ck, t1); const float64 v2 = v_f32_abs_b(v_f32_ld_tnsr_b(ck, t2)); ck[0] += 64;
          const float64 k3 = v_f32_ld_tnsr_b(ck, t1); const float64 v3 = v_f32_abs_b(v_f32_ld_tnsr_b(ck, t2)); ck[0] += 64;
          // P1-1 / P2-N1: mask unmapped (`k_i < 0`) AND NaN `k_scale` to `sent` before `mx` and `ux`!
          const float64 s0 = v_f32_sel_geq_f32_b(k0, 0.0f, v_f32_mul_b(v_f32_ld_tnsr_b(cs, t0) * k0, rsc_s), sent); cs[0] += 64;
          const float64 s1 = v_f32_sel_geq_f32_b(k1, 0.0f, v_f32_mul_b(v_f32_ld_tnsr_b(cs, t0) * k1, rsc_s), sent); cs[0] += 64;
          const float64 s2 = v_f32_sel_geq_f32_b(k2, 0.0f, v_f32_mul_b(v_f32_ld_tnsr_b(cs, t0) * k2, rsc_s), sent); cs[0] += 64;
          const float64 s3 = v_f32_sel_geq_f32_b(k3, 0.0f, v_f32_mul_b(v_f32_ld_tnsr_b(cs, t0) * k3, rsc_s), sent); cs[0] += 64;
          mx0 = v_f32_max_b(mx0, s0); mx1 = v_f32_max_b(mx1, s1);
          mx2 = v_f32_max_b(mx2, s2); mx3 = v_f32_max_b(mx3, s3);
          const int64 e0 = (int64)(((uint64)v0 + 0x007FFFFFu) >> 23u) - 127;
          const int64 e1 = (int64)(((uint64)v1 + 0x007FFFFFu) >> 23u) - 127;
          const int64 e2 = (int64)(((uint64)v2 + 0x007FFFFFu) >> 23u) - 127;
          const int64 e3 = (int64)(((uint64)v3 + 0x007FFFFFu) >> 23u) - 127;
          ux0 = v_f32_max_b(ux0, s0 + v_convert_i32_to_f32_b(e0, SW_RHNE));
          ux1 = v_f32_max_b(ux1, s1 + v_convert_i32_to_f32_b(e1, SW_RHNE));
          ux2 = v_f32_max_b(ux2, s2 + v_convert_i32_to_f32_b(e2, SW_RHNE));
          ux3 = v_f32_max_b(ux3, s3 + v_convert_i32_to_f32_b(e3, SW_RHNE));
        }
        r_a = v_f32_max_b(v_f32_max_b(mx0, mx1), v_f32_max_b(mx2, mx3));
        r_b = v_f32_max_b(v_f32_max_b(ux0, ux1), v_f32_max_b(ux2, ux3));
      } else {
        // Mode 2: Branchless 4-way fused-MAC deg-4 exp2 -> direct 256B FP8_143 store.
        float ug = FF8_SENT;
        #pragma clang loop unroll(disable)
        for (int k = 0; k < k_splits; ++k) {
          mg = s_f32_max(mg, s_f32_ld_g(gen_addr((int5){0, rb + k, 0, 0, 0}, t6)));
          ug = s_f32_max(ug, s_f32_ld_g(gen_addr((int5){1, rb + k, 0, 0, 0}, t6)));
        }
        const float64 zf    = (float64)0.0f;
        const float64 neg_m = (float64)(-mg);
        const int kk_s = s_i32_min(
            s_i32_max(s_convert_f32_to_i32((ug - mg) + 0.51f, SW_RHNE), -118), 118);
        union { unsigned int u; float f; } up, ui;
        up.u = (unsigned int)(kk_s + 120) << 23u;
        ui.u = (unsigned int)(134 - kk_s) << 23u;
        p_sc_f = up.f;
        const float inv_p_s = ui.f;
        const float64 vc3 = (float64)FF8_D4_C3, vc2 = (float64)FF8_D4_C2;
        const float64 vc1 = (float64)FF8_D4_C1, v10 = (float64)1.0f;
        const float64 vcl = (float64)FF8_E2_CLAMP;

        float64 sm0 = zf, sm1 = zf, sm2 = zf, sm3 = zf;
        int5 cs = {c_beg, r, 0, 0, 0}, ck = {c_beg, 0, 0, 0, 0}, cp = {c_beg, r, 0, 0, 0};
        #pragma clang loop unroll(disable)
        for (int c = c_beg; c < c_end; c += 256) {
          // P1-1 / P2-N1: `sel_geq(kr, 0)` masks BOTH negative sentinels AND NaN `k_scale` to
          // `d = -126.0f` (`e = 0.0f`) and `v = +0.0f` (`0x00`), while preserving signed `v_scale`!
          const float64 kr0 = v_f32_ld_tnsr_b(ck, t1);
          const float64 v0  = v_f32_mul_b(v_f32_sel_geq_f32_b(kr0, 0.0f, v_f32_ld_tnsr_b(ck, t2), zf), inv_p_s); ck[0] += 64;
          const float64 kr1 = v_f32_ld_tnsr_b(ck, t1);
          const float64 v1  = v_f32_mul_b(v_f32_sel_geq_f32_b(kr1, 0.0f, v_f32_ld_tnsr_b(ck, t2), zf), inv_p_s); ck[0] += 64;
          const float64 kr2 = v_f32_ld_tnsr_b(ck, t1);
          const float64 v2  = v_f32_mul_b(v_f32_sel_geq_f32_b(kr2, 0.0f, v_f32_ld_tnsr_b(ck, t2), zf), inv_p_s); ck[0] += 64;
          const float64 kr3 = v_f32_ld_tnsr_b(ck, t1);
          const float64 v3  = v_f32_mul_b(v_f32_sel_geq_f32_b(kr3, 0.0f, v_f32_ld_tnsr_b(ck, t2), zf), inv_p_s); ck[0] += 64;
          const float64 d0 = v_f32_sel_geq_f32_b(kr0, 0.0f,
              v_f32_max_b(v_f32_mac_b(v_f32_ld_tnsr_b(cs, t0), v_f32_mul_b(kr0, rsc_s), neg_m, 0), vcl), vcl); cs[0] += 64;
          const float64 d1 = v_f32_sel_geq_f32_b(kr1, 0.0f,
              v_f32_max_b(v_f32_mac_b(v_f32_ld_tnsr_b(cs, t0), v_f32_mul_b(kr1, rsc_s), neg_m, 0), vcl), vcl); cs[0] += 64;
          const float64 d2 = v_f32_sel_geq_f32_b(kr2, 0.0f,
              v_f32_max_b(v_f32_mac_b(v_f32_ld_tnsr_b(cs, t0), v_f32_mul_b(kr2, rsc_s), neg_m, 0), vcl), vcl); cs[0] += 64;
          const float64 d3 = v_f32_sel_geq_f32_b(kr3, 0.0f,
              v_f32_max_b(v_f32_mac_b(v_f32_ld_tnsr_b(cs, t0), v_f32_mul_b(kr3, rsc_s), neg_m, 0), vcl), vcl); cs[0] += 64;
          const int64 n0 = v_convert_f32_to_i32_b(d0, SW_RHNE), n1 = v_convert_f32_to_i32_b(d1, SW_RHNE);
          const int64 n2 = v_convert_f32_to_i32_b(d2, SW_RHNE), n3 = v_convert_f32_to_i32_b(d3, SW_RHNE);
          const float64 f0 = d0 - v_convert_i32_to_f32_b(n0, SW_RHNE);
          const float64 f1 = d1 - v_convert_i32_to_f32_b(n1, SW_RHNE);
          const float64 f2 = d2 - v_convert_i32_to_f32_b(n2, SW_RHNE);
          const float64 f3 = d3 - v_convert_i32_to_f32_b(n3, SW_RHNE);
          float64 p0 = v_f32_mac_b(f0, FF8_D4_C4, vc3, 0), p1 = v_f32_mac_b(f1, FF8_D4_C4, vc3, 0);
          float64 p2 = v_f32_mac_b(f2, FF8_D4_C4, vc3, 0), p3 = v_f32_mac_b(f3, FF8_D4_C4, vc3, 0);
          p0 = v_f32_mac_b(p0, f0, vc2, 0); p1 = v_f32_mac_b(p1, f1, vc2, 0);
          p2 = v_f32_mac_b(p2, f2, vc2, 0); p3 = v_f32_mac_b(p3, f3, vc2, 0);
          p0 = v_f32_mac_b(p0, f0, vc1, 0); p1 = v_f32_mac_b(p1, f1, vc1, 0);
          p2 = v_f32_mac_b(p2, f2, vc1, 0); p3 = v_f32_mac_b(p3, f3, vc1, 0);
          p0 = v_f32_mac_b(p0, f0, v10, 0); p1 = v_f32_mac_b(p1, f1, v10, 0);
          p2 = v_f32_mac_b(p2, f2, v10, 0); p3 = v_f32_mac_b(p3, f3, v10, 0);
          const float64 r0 = (float64)v_i32_add_b((int64)p0, v_i32_shl_b(n0, 23));
          const float64 r1 = (float64)v_i32_add_b((int64)p1, v_i32_shl_b(n1, 23));
          const float64 r2 = (float64)v_i32_add_b((int64)p2, v_i32_shl_b(n2, 23));
          const float64 r3 = (float64)v_i32_add_b((int64)p3, v_i32_shl_b(n3, 23));
          const float64 e0 = v_f32_sel_less_f32_b(r0, FF8_E2_FLOOR, zf, r0);
          const float64 e1 = v_f32_sel_less_f32_b(r1, FF8_E2_FLOOR, zf, r1);
          const float64 e2 = v_f32_sel_less_f32_b(r2, FF8_E2_FLOOR, zf, r2);
          const float64 e3 = v_f32_sel_less_f32_b(r3, FF8_E2_FLOOR, zf, r3);
          sm0 = sm0 + e0; sm1 = sm1 + e1; sm2 = sm2 + e2; sm3 = sm3 + e3;
          const bfloat128 b0 = convert_float128_to_bfloat128((float128){e0 * v0, e1 * v1}, SW_LINEAR | SW_RHNE);
          const bfloat128 b1 = convert_float128_to_bfloat128((float128){e2 * v2, e3 * v3}, SW_LINEAR | SW_RHNE);
          v_f8_st_tnsr(cp, t3, convert_bfloat256_to_minifloat256(
              (bfloat256){b0, b1}, SW_LINEAR | SW_RHNE | SW_CLIP_FP));
          cp[0] += 256;
        }
        r_a = (sm0 + sm1) + (sm2 + sm3);
      }

      // Single shared horizontal 64-lane reduction epilogue (keeps .text strictly < 16 KiB).
      const uint64 lid = read_lane_id_4b_b();
      const int is_m2 = (mode == 2) ? 1 : 0;
      float64 rv0 = r_a, rv1 = r_b;
      #pragma clang loop unroll(disable)
      for (int ri = 0; ri < (is_m2 ? 1 : 2); ++ri) {
        const float64 rv = ff8_red64((ri == 0) ? r_a : r_b, is_m2, lid);
        if (ri == 0) rv0 = rv; else rv1 = rv;
      }
      // Mode 2 converts mg from log2 to natural log for exact stock Mode-3 merge ABI parity.
      float64 ml = v_f32_sel_eq_u32_b(
          lid, 0u, is_m2 ? (float64)(mg * FF8_LN2) : rv0, is_m2 ? rv0 : rv1);
      if (!is_m2) {
        v_f32_st_tnsr_partial((int5){0, ml_row, 0, 0, 0}, t4, ml, 1, 0, 0);
      } else {
        ml = v_f32_sel_eq_u32_b(lid, 2u, (float64)p_sc_f, ml);
        ml = v_f32_sel_eq_u32_b(lid, 3u, (float64)1.0f, ml);
        v_f32_st_tnsr_partial((int5){0, ml_row, 0, 0, 0}, t4, ml, 3, 0, 0);
      }
    }
  }
}
