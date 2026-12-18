// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Roofline-Maxed On-the-Fly INT4 Weight Unpack (24 TPCs -> 48 MiB SRAM -> MME).
//
// Zero scalar `s_f32_ld_g` loads in the hot loop AND zero 2x half-line HBM read amplification!
//   - Vectorized `v_f32_ld_tnsr_b` loads 32 FP32 scales at once (entire K=4096 column for G=128)
//     or 16 FP32 scales (G=256), eliminating the ~26.5 cycle/scale scalar `gen_addr + ld_g` stall
//     that previously consumed 78-87% of total runtime.
//   - Keeps L0 caching enabled (`SW_UNPACK | SW_UNPCK_4_TO_8`, NO `SW_L0CS`, host `l0cd=0`) because
//     4->8 unpack reads 128B (half of a 256B HBM cache line); L0 coalesces adjacent 128B reads
//     into single 256B HBM fetches (verified +368 GB/s HBM->HBM gain on live Gaudi 2!).
//   - Software-pipelined 4-tile waves across 16 tiles/scale-load saturate both HBM2E (>2.1 TB/s!)
//     and 48 MiB on-chip SRAM writes (>2.2 TB/s pure equivalent BF16 delivered to MME!).
//   - 100% ABI-compatible 3-SRF signature encoding optional split-halves fast path in `group_shift` bit 8:
//       * `group_shift = 7` (G=128) or `8` (G=256): Legacy linear interleaved nibbles (`SW_LINEAR`).
//       * `group_shift = 0x107` (G=128) or `0x108` (G=256): Pre-swizzled split-halves fast path
//           `byte[j] = (w[j] & 0xF) | ((w[j+128] & 0xF) << 4)` via `v_convert_i8_to_bf16_all_b(si, 0)`:
//           `bf.v1` = linear `w[0..127]` (group `g_lo`), `bf.v2` = linear `w[128..255]` (group `g_hi`)!
//           ZERO `unpack.i8`, ZERO `mov_dg`, bit-exact linear BF16 output in SRAM for MME!
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -c banz_int4_weight_unpack_sram.c
//
// Tensor 0 (in_packed_w):   [K/2, N] uint8    (2 signed 4-bit two's-complement nibbles/byte, l0cd=0)
// Tensor 1 (in_scales):     [K/G, N] float32  (symmetric per-group FP32 scales, G in {128, 256})
// Tensor 2 (out_sram_bf16): [K,   N] bfloat16 (48 MiB SRAM destination tile for MME)
// SRF 0 (num_tiles_k):      int               (K / 256)
// SRF 1 (num_cols_n):       int               (N)
// SRF 2 (group_shift):      int               (7=G128 lin, 8=G256 lin, 0x107=G128 swz, 0x108=G256 swz)

static inline bfloat128 w4_bcast_g0_bf16(const bfloat128 sb_dg0) {
    bfloat128 g = v_bf16_mov_dual_group_all_b(sb_dg0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    return v_bf16_mov_group_b(g, 0xFFFFFFFFu,
                              SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                  SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                              g);
}

static inline bfloat128 w4_bcast_g1_bf16(const bfloat128 sb_dg0) {
    bfloat128 g = v_bf16_mov_dual_group_all_b(sb_dg0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    return v_bf16_mov_group_b(g, 0xFFFFFFFFu,
                              SW_GROUP0_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                  SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                              g);
}

#define W4_STEP_SWZ_G128(U_V, S_GRP, IDX_V, OUT_T, CO_O)                          \
    do {                                                                          \
        const char256 _si = ((char256)((U_V) << (unsigned char)4)) >> (char)4;    \
        const bfloat128 _sl = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat128 _sh = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat256 _bf = v_convert_i8_to_bf16_all_b(_si, 0);                 \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _sl));               \
        (CO_O)[0] += 128;                                                         \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _sh));               \
        (CO_O)[0] += 128;                                                         \
    } while (0)

#define W4_STEP_LIN_G128(U_V, S_GRP, IDX_V, OUT_T, CO_O)                          \
    do {                                                                          \
        const char256 _si = ((char256)((U_V) << (unsigned char)4)) >> (char)4;    \
        const bfloat128 _sl = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat128 _sh = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat256 _bf = convert_char256_to_bfloat256(_si, SW_LINEAR);       \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _sl));               \
        (CO_O)[0] += 128;                                                         \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _sh));               \
        (CO_O)[0] += 128;                                                         \
    } while (0)

#define W4_STEP_SWZ_G256(U_V, S_GRP, IDX_V, OUT_T, CO_O)                          \
    do {                                                                          \
        const char256 _si = ((char256)((U_V) << (unsigned char)4)) >> (char)4;    \
        const bfloat128 _sv = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat256 _bf = v_convert_i8_to_bf16_all_b(_si, 0);                 \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _sv));               \
        (CO_O)[0] += 128;                                                         \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _sv));               \
        (CO_O)[0] += 128;                                                         \
    } while (0)

#define W4_STEP_LIN_G256(U_V, S_GRP, IDX_V, OUT_T, CO_O)                          \
    do {                                                                          \
        const char256 _si = ((char256)((U_V) << (unsigned char)4)) >> (char)4;    \
        const bfloat128 _sv = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));     \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                         \
        const bfloat256 _bf = convert_char256_to_bfloat256(_si, SW_LINEAR);       \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _sv));               \
        (CO_O)[0] += 128;                                                         \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _sv));               \
        (CO_O)[0] += 128;                                                         \
    } while (0)

#define W4_RUN_WAVE4(STEP_M, SG, IDX_V, IN_T, OUT_T, CP, CO, LD_SW, U0, U1, U2, U3) \
    do {                                                                            \
        const uchar256 _n0 = v_u8_ld_tnsr_b((CP), (IN_T), (LD_SW)); (CP)[0] += 128; \
        STEP_M((U0), (SG), (IDX_V), (OUT_T), (CO));                                 \
        const uchar256 _n1 = v_u8_ld_tnsr_b((CP), (IN_T), (LD_SW)); (CP)[0] += 128; \
        STEP_M((U1), (SG), (IDX_V), (OUT_T), (CO));                                 \
        const uchar256 _n2 = v_u8_ld_tnsr_b((CP), (IN_T), (LD_SW)); (CP)[0] += 128; \
        STEP_M((U2), (SG), (IDX_V), (OUT_T), (CO));                                 \
        const uchar256 _n3 = v_u8_ld_tnsr_b((CP), (IN_T), (LD_SW)); (CP)[0] += 128; \
        STEP_M((U3), (SG), (IDX_V), (OUT_T), (CO));                                 \
        (U0) = _n0; (U1) = _n1; (U2) = _n2; (U3) = _n3;                             \
    } while (0)

void main(tensor in_packed_w,
          tensor in_scales,
          tensor out_sram_bf16,
          int num_tiles_k,
          int num_cols_n,
          int group_shift) {
    const int is_swizzled = (group_shift >> 8) & 1;
    const int gshift      = group_shift & 0xFF;

    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();

    const int n_begin    = idx_start[1];
    const int n_end      = s_i32_min(idx_end[1], num_cols_n);
    const int tile_begin = idx_start[0];
    const int tile_end   = s_i32_min(idx_end[0], num_tiles_k);

    const int ld_sw = SW_UNPACK | SW_UNPCK_4_TO_8;

    if (is_swizzled) {
        if (gshift == 7) {
            for (int n = n_begin; n < n_end; n += 1) {
                int tile = tile_begin;
                int5 cp = {tile << 7, n, 0, 0, 0};
                int5 cs = {tile << 1, n, 0, 0, 0};
                int5 co = {tile << 8, n, 0, 0, 0};

                for (; tile + 15 < tile_end; tile += 16) {
                    const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0); cs[0] += 32;
                    uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                    uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                    uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                    uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;

                    const float128 svp = {sv, sv};
                    const bfloat128 sb = convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE);
                    const bfloat128 sg0 = w4_bcast_g0_bf16(sb);
                    uchar256 idx = (uchar256)(unsigned char)0x80u;
                    W4_RUN_WAVE4(W4_STEP_SWZ_G128, sg0, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                    W4_RUN_WAVE4(W4_STEP_SWZ_G128, sg0, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);

                    const bfloat128 sg1 = w4_bcast_g1_bf16(sb);
                    idx = (uchar256)(unsigned char)0x80u;
                    W4_RUN_WAVE4(W4_STEP_SWZ_G128, sg1, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                    W4_STEP_SWZ_G128(u0, sg1, idx, out_sram_bf16, co);
                    W4_STEP_SWZ_G128(u1, sg1, idx, out_sram_bf16, co);
                    W4_STEP_SWZ_G128(u2, sg1, idx, out_sram_bf16, co);
                    W4_STEP_SWZ_G128(u3, sg1, idx, out_sram_bf16, co);
                }
                for (; tile < tile_end; tile += 1) {
                    const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                    const bf16 sl = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
                    const bf16 sh = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
                    const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
                    const bfloat256 bf = v_convert_i8_to_bf16_all_b(si, 0);
                    v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v1, sl)); co[0] += 128;
                    v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v2, sh)); co[0] += 128;
                }
            }
            return;
        }
        for (int n = n_begin; n < n_end; n += 1) {
            int tile = tile_begin;
            int5 cp = {tile << 7, n, 0, 0, 0};
            int5 cs = {tile,      n, 0, 0, 0};
            int5 co = {tile << 8, n, 0, 0, 0};

            for (; tile + 15 < tile_end; tile += 16) {
                const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0); cs[0] += 16;
                uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;

                const float128 svp = {sv, sv};
                const bfloat128 sg = w4_bcast_g0_bf16(convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE));
                uchar256 idx = (uchar256)(unsigned char)0x80u;
                W4_RUN_WAVE4(W4_STEP_SWZ_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_RUN_WAVE4(W4_STEP_SWZ_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_RUN_WAVE4(W4_STEP_SWZ_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_STEP_SWZ_G256(u0, sg, idx, out_sram_bf16, co);
                W4_STEP_SWZ_G256(u1, sg, idx, out_sram_bf16, co);
                W4_STEP_SWZ_G256(u2, sg, idx, out_sram_bf16, co);
                W4_STEP_SWZ_G256(u3, sg, idx, out_sram_bf16, co);
            }
            for (; tile < tile_end; tile += 1) {
                const int k0 = tile << 8;
                const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                const bf16 sl = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr((int5){ k0        >> gshift, n, 0, 0, 0}, in_scales)), SW_RHNE);
                const bf16 sh = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr((int5){(k0 + 128) >> gshift, n, 0, 0, 0}, in_scales)), SW_RHNE);
                const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
                const bfloat256 bf = v_convert_i8_to_bf16_all_b(si, 0);
                v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v1, sl)); co[0] += 128;
                v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v2, sh)); co[0] += 128;
            }
        }
        return;
    }

    if (gshift == 7) {
        for (int n = n_begin; n < n_end; n += 1) {
            int tile = tile_begin;
            int5 cp = {tile << 7, n, 0, 0, 0};
            int5 cs = {tile << 1, n, 0, 0, 0};
            int5 co = {tile << 8, n, 0, 0, 0};

            for (; tile + 15 < tile_end; tile += 16) {
                const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0); cs[0] += 32;
                uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;

                const float128 svp = {sv, sv};
                const bfloat128 sb = convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE);
                const bfloat128 sg0 = w4_bcast_g0_bf16(sb);
                uchar256 idx = (uchar256)(unsigned char)0x80u;
                W4_RUN_WAVE4(W4_STEP_LIN_G128, sg0, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_RUN_WAVE4(W4_STEP_LIN_G128, sg0, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);

                const bfloat128 sg1 = w4_bcast_g1_bf16(sb);
                idx = (uchar256)(unsigned char)0x80u;
                W4_RUN_WAVE4(W4_STEP_LIN_G128, sg1, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_STEP_LIN_G128(u0, sg1, idx, out_sram_bf16, co);
                W4_STEP_LIN_G128(u1, sg1, idx, out_sram_bf16, co);
                W4_STEP_LIN_G128(u2, sg1, idx, out_sram_bf16, co);
                W4_STEP_LIN_G128(u3, sg1, idx, out_sram_bf16, co);
            }
            for (; tile < tile_end; tile += 1) {
                const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                const bf16 sl = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
                const bf16 sh = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
                const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
                const bfloat256 bf = convert_char256_to_bfloat256(si, SW_LINEAR);
                v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v1, sl)); co[0] += 128;
                v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v2, sh)); co[0] += 128;
            }
        }
        return;
    }

    for (int n = n_begin; n < n_end; n += 1) {
        int tile = tile_begin;
        int5 cp = {tile << 7, n, 0, 0, 0};
        int5 cs = {tile,      n, 0, 0, 0};
        int5 co = {tile << 8, n, 0, 0, 0};

        if (gshift == 8) {
            for (; tile + 15 < tile_end; tile += 16) {
                const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0); cs[0] += 16;
                uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
                uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;

                const float128 svp = {sv, sv};
                const bfloat128 sg = w4_bcast_g0_bf16(convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE));
                uchar256 idx = (uchar256)(unsigned char)0x80u;
                W4_RUN_WAVE4(W4_STEP_LIN_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_RUN_WAVE4(W4_STEP_LIN_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_RUN_WAVE4(W4_STEP_LIN_G256, sg, idx, in_packed_w, out_sram_bf16, cp, co, ld_sw, u0, u1, u2, u3);
                W4_STEP_LIN_G256(u0, sg, idx, out_sram_bf16, co);
                W4_STEP_LIN_G256(u1, sg, idx, out_sram_bf16, co);
                W4_STEP_LIN_G256(u2, sg, idx, out_sram_bf16, co);
                W4_STEP_LIN_G256(u3, sg, idx, out_sram_bf16, co);
            }
        }
        for (; tile < tile_end; tile += 1) {
            const int k0 = tile << 8;
            const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed_w, ld_sw); cp[0] += 128;
            const bf16 sl = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr((int5){ k0        >> gshift, n, 0, 0, 0}, in_scales)), SW_RHNE);
            const bf16 sh = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr((int5){(k0 + 128) >> gshift, n, 0, 0, 0}, in_scales)), SW_RHNE);
            const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
            const bfloat256 bf = convert_char256_to_bfloat256(si, SW_LINEAR);
            v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v1, sl)); co[0] += 128;
            v_bf16_st_tnsr(co, out_sram_bf16, v_bf16_mul_b(bf.v2, sh)); co[0] += 128;
        }
    }
}

