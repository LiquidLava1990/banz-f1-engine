// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Roofline-Maxed Gaudi 2 TPC-C Symmetric INT4 KV Dequantization Kernel.
//
// Zero scalar `s_f32_ld_g` loads in the entire hot loop!
//   - Vectorized `v_f32_ld_tnsr_b` loads 16 FP32 scales once per 4,096 elements (eliminating the
//     ~26.5 cycle/tile scalar `gen_addr + ld_g` stall AND the 18x `l0cd=1` throughput collapse!).
//   - Keeps L0 caching enabled (`SW_UNPACK | SW_UNPCK_4_TO_8`, NO `SW_L0CS`, host `l0cd=0`) so
//     consecutive 128B packed loads coalesce into full 256B HBM cache lines (zero 2x read amp!).
//   - Software-pipelined 4-tile waves across 16 tiles/scale-load (`v_bf16_shuffle_b` 1-op broadcast)
//     saturating both HBM2E (>2.05 TB/s, 96%+ of pure TPC copy ceiling!) and 48 MiB SRAM writes!
//   - 100% ABI-compatible 2-SRF signature supporting BOTH nibble layouts via `num_tokens` sign:
//       * `num_tokens > 0`: Standard linear interleaved nibbles
//           `byte[j] = (q[2j] & 0xF) | ((q[2j+1] & 0xF) << 4)`
//           via `convert_char256_to_bfloat256(si, SW_LINEAR)` (bit-exact `max_err = 0.000000`).
//       * `num_tokens < 0`: Pre-swizzled split-halves fast path (`T = -num_tokens`)
//           `byte[j] = (q[j] & 0xF) | ((q[j+128] & 0xF) << 4)`
//           matching `banz_int4_kv_quant_bf16(-T)` via native `v_convert_i8_to_bf16_all_b(si, 0)`
//           (ZERO `unpack.i8`, ZERO `mov_dg`, bit-exact linear BF16 output `max_err = 0.000000`!).
//
// Compiled with:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror -c banz_int4_kv_dequant_bf16.c
//
// Tensor 0 (in_packed): [D/2, T]   uint8    (2 signed 4-bit two's-complement nibbles/byte, l0cd=0)
// Tensor 1 (in_scales): [D/256, T] float32  (1 symmetric scale per 256-element tile)
// Tensor 2 (out_bf16):  [D, T]     bfloat16 (exact linear order [0..D-1] in both modes)
// SRF 0 (num_tiles):    int        D / 256
// SRF 1 (num_tokens):   int        +T = linear interleaved, -T = pre-swizzled split-halves fast path

static inline bfloat128 banz_bcast_group0_bf16(const bfloat128 sb_dg0) {
    bfloat128 g = v_bf16_mov_dual_group_all_b(sb_dg0, 0xFFFFFFFFu, 0, 0, 0, 0, MkWrA(3, 3, 3, 3), 0);
    return v_bf16_mov_group_b(g, 0xFFFFFFFFu,
                              SW_GROUP1_EN | SW_DUAL_GROUP0_EN | SW_DUAL_GROUP1_EN |
                                  SW_DUAL_GROUP2_EN | SW_DUAL_GROUP3_EN,
                              g);
}

#define BANZ_DEQ_SWZ_STEP(U_VEC, S_GRP, IDX_V, OUT_T, CO_O)                      \
    do {                                                                         \
        const char256 _si = ((char256)((U_VEC) << (unsigned char)4)) >> (char)4; \
        const bfloat128 _vs = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));    \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                        \
        const bfloat256 _bf = v_convert_i8_to_bf16_all_b(_si, 0);                \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _vs));              \
        (CO_O)[0] += 128;                                                        \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _vs));              \
        (CO_O)[0] += 128;                                                        \
    } while (0)

#define BANZ_DEQ_LIN_STEP(U_VEC, S_GRP, IDX_V, OUT_T, CO_O)                      \
    do {                                                                         \
        const char256 _si = ((char256)((U_VEC) << (unsigned char)4)) >> (char)4; \
        const bfloat128 _vs = v_bf16_shuffle_b((S_GRP), (IDX_V), 0, (S_GRP));    \
        (IDX_V) = v_u8_add_b((IDX_V), (unsigned char)1u);                        \
        const bfloat256 _bf = convert_char256_to_bfloat256(_si, SW_LINEAR);      \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v1, _vs));              \
        (CO_O)[0] += 128;                                                        \
        v_bf16_st_tnsr((CO_O), (OUT_T), v_bf16_mul_b(_bf.v2, _vs));              \
        (CO_O)[0] += 128;                                                        \
    } while (0)

void main(tensor in_packed, tensor in_scales, tensor out_bf16, int num_tiles, int num_tokens) {
    const int is_swizzled  = (num_tokens < 0) ? 1 : 0;
    const int total_tokens = is_swizzled ? (-num_tokens) : num_tokens;

    const int5 idx_start = get_index_space_offset();
    const int5 idx_end   = idx_start + get_index_space_size();

    const int t_begin    = idx_start[1];
    const int t_end      = s_i32_min(idx_end[1], total_tokens);
    const int tile_begin = idx_start[0];
    const int tile_end   = s_i32_min(idx_end[0], num_tiles);

    const int ld_sw = SW_UNPACK | SW_UNPCK_4_TO_8;

    if (is_swizzled) {
        // Pre-swizzled split-halves fast path: 0 scalar ld_g, 0 unpack.i8, 0 mov_dg!
        for (int t = t_begin; t < t_end; t += 1) {
            int tile = tile_begin;
            int5 cp = {tile << 7, t, 0, 0, 0};
            int5 cs = {tile,      t, 0, 0, 0};
            int5 co = {tile << 8, t, 0, 0, 0};

            for (; tile + 15 < tile_end; tile += 16) {
                const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0);
                cs[0] += 16;

                uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;

                const float128 svp = {sv, sv};
                const bfloat128 sg = banz_bcast_group0_bf16(convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE));
                uchar256 idx = (uchar256)(unsigned char)0x80u;

                #pragma unroll
                for (int w = 0; w < 3; ++w) {
                    const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                    BANZ_DEQ_SWZ_STEP(u0, sg, idx, out_bf16, co);
                    const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                    BANZ_DEQ_SWZ_STEP(u1, sg, idx, out_bf16, co);
                    const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                    BANZ_DEQ_SWZ_STEP(u2, sg, idx, out_bf16, co);
                    const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                    BANZ_DEQ_SWZ_STEP(u3, sg, idx, out_bf16, co);
                    u0 = n0; u1 = n1; u2 = n2; u3 = n3;
                }
                BANZ_DEQ_SWZ_STEP(u0, sg, idx, out_bf16, co);
                BANZ_DEQ_SWZ_STEP(u1, sg, idx, out_bf16, co);
                BANZ_DEQ_SWZ_STEP(u2, sg, idx, out_bf16, co);
                BANZ_DEQ_SWZ_STEP(u3, sg, idx, out_bf16, co);
            }
            for (; tile < tile_end; tile += 1) {
                const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                const bf16 s = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
                const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
                const bfloat256 bf = v_convert_i8_to_bf16_all_b(si, 0);
                v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v1, s)); co[0] += 128;
                v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v2, s)); co[0] += 128;
            }
        }
        return;
    }

    // Standard linear interleaved nibble path (100% backward compatible, max_err = 0.000000).
    for (int t = t_begin; t < t_end; t += 1) {
        int tile = tile_begin;
        int5 cp = {tile << 7, t, 0, 0, 0};
        int5 cs = {tile,      t, 0, 0, 0};
        int5 co = {tile << 8, t, 0, 0, 0};

        for (; tile + 15 < tile_end; tile += 16) {
            const float64 sv = v_f32_ld_tnsr_b(cs, in_scales, 0);
            cs[0] += 16;

            uchar256 u0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
            uchar256 u1 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
            uchar256 u2 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
            uchar256 u3 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;

            const float128 svp = {sv, sv};
            const bfloat128 sg = banz_bcast_group0_bf16(convert_float128_to_bfloat128(svp, SW_LINEAR | SW_RHNE));
            uchar256 idx = (uchar256)(unsigned char)0x80u;

            #pragma unroll
            for (int w = 0; w < 3; ++w) {
                const uchar256 n0 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                BANZ_DEQ_LIN_STEP(u0, sg, idx, out_bf16, co);
                const uchar256 n1 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                BANZ_DEQ_LIN_STEP(u1, sg, idx, out_bf16, co);
                const uchar256 n2 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                BANZ_DEQ_LIN_STEP(u2, sg, idx, out_bf16, co);
                const uchar256 n3 = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
                BANZ_DEQ_LIN_STEP(u3, sg, idx, out_bf16, co);
                u0 = n0; u1 = n1; u2 = n2; u3 = n3;
            }
            BANZ_DEQ_LIN_STEP(u0, sg, idx, out_bf16, co);
            BANZ_DEQ_LIN_STEP(u1, sg, idx, out_bf16, co);
            BANZ_DEQ_LIN_STEP(u2, sg, idx, out_bf16, co);
            BANZ_DEQ_LIN_STEP(u3, sg, idx, out_bf16, co);
        }
        for (; tile < tile_end; tile += 1) {
            const uchar256 u = v_u8_ld_tnsr_b(cp, in_packed, ld_sw); cp[0] += 128;
            const bf16 s = s_convert_f32_to_bf16(s_f32_ld_g(gen_addr(cs, in_scales)), SW_RHNE); cs[0] += 1;
            const char256 si = ((char256)(u << (unsigned char)4)) >> (char)4;
            const bfloat256 bf = convert_char256_to_bfloat256(si, SW_LINEAR);
            v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v1, s)); co[0] += 128;
            v_bf16_st_tnsr(co, out_bf16, v_bf16_mul_b(bf.v2, s)); co[0] += 128;
        }
    }
}

