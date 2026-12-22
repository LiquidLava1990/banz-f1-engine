// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek-V4.1 MXFP4 VMoE "A2" 3-VPU-Op Split Two-ELF Integration + Boot Repack + CPU Reference
// (`tools/banz_dsv41_vmoe_a2.hpp`).
//
// Targets 1-user low-batch decode/verify (`rows <= 16`, opt-in via `BANZ_DSV41_DD_VMOE_A2=1`):
//   - Boot-time in-place weight repack (`banz_dsv4_mxfp4_repack_a2.o`, 0 extra weight HBM):
//       * W13 (`K = 5120`): Segment 0 (`L = 16`, 128 scale blocks) + Segment 1 (`L = 4`, 32 blocks)
//       * W2  (`K = 2304`): Segment 0 (`L = 8`,   64 scale blocks) + Segment 1 (`L = 1`,  8 blocks)
//       * Inside every segment `(base, L)`, byte lane `l in [0..255]` of tile `t in [0..L-1]` holds
//         weight index `k = base + L*l + t`, so each lane stays inside ONE 32-weight scale block!
//   - Split Mode 0 (`banz_dsv4_mxfp4_vmoe_a2_m0.o`, < 48 KiB) + Mode 1
//     (`banz_dsv4_mxfp4_vmoe_a2_m1.o`, < 44 KiB):
//       * Eliminates `prep_scales16` (~300 VPU ops / 16 rows).
//       * 3-VPU-op inner loop per 256 weights (`| 0x80`, signed E4M3 LUT `shuffle`, `v_f8_mac_acc32_b`).
//       * Exact post-segment FP32 block scaling `2^(bs - 127)` (zero subnormal mantissa loss).
//       * Exact SwiGLU via `TPC_EXP_NEG_F32_PAIR` + 3-step NR (`<= 8.86e-8` rel error).
//       * Zero non-atomic hot-counter stores, zero host route reads, zero Host-ECB TPC writes.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41 {

inline constexpr uint32_t kDdVmoeA2MaxRows   = 16u;
inline constexpr uint32_t kDdVmoeA2W13K      = 5120u;
inline constexpr uint32_t kDdVmoeA2W13Seg0L  = 16u;
inline constexpr uint32_t kDdVmoeA2W13Seg1L  = 4u;
inline constexpr uint32_t kDdVmoeA2W2K       = 2304u;
inline constexpr uint32_t kDdVmoeA2W2Seg0L   = 8u;
inline constexpr uint32_t kDdVmoeA2W2Seg1L   = 1u;

struct VmoeA2KernelNames {
    static constexpr const char* kActivePlan     = "banz_dsv4_moe_active_plan_i32";
    static constexpr const char* kRepackA2       = "banz_dsv4_mxfp4_repack_a2";
    static constexpr const char* kUnpackSramF8A2 = "banz_dsv4_mxfp4_unpack_sram_f8_a2";
    static constexpr const char* kVmoeA2M0       = "banz_dsv4_mxfp4_vmoe_a2_m0";
    static constexpr const char* kVmoeA2M1       = "banz_dsv4_mxfp4_vmoe_a2_m1";
};

// Kernel flag bits matching `kernels/common/banz_dsv4_vmoe_a2_common.h`.
inline constexpr uint32_t kDdVmoeA2FlagAccumY     = 1u << 1u;
inline constexpr uint32_t kDdVmoeA2FlagQ32Act     = 1u << 2u;
inline constexpr uint32_t kDdVmoeA2FlagMulWInMid  = 1u << 3u;
inline constexpr uint32_t kDdVmoeA2FlagBalancedN  = 1u << 4u;
inline constexpr uint32_t kDdVmoeA2FlagM1SplitRem = 1u << 5u;
inline constexpr uint32_t kDdVmoeA2WorkerShift    = 8u;

static_assert(kDdVmoeA2FlagAccumY == detail_dag::kDdVmoeFlagAccumY &&
                  kDdVmoeA2FlagQ32Act == detail_dag::kDdVmoeFlagQ32Act &&
                  kDdVmoeA2FlagMulWInMid == detail_dag::kDdVmoeFlagMulWInMid &&
                  kDdVmoeA2FlagBalancedN == detail_dag::kDdVmoeFlagBalancedN &&
                  kDdVmoeA2FlagM1SplitRem == detail_dag::kDdVmoeFlagM1SplitRem &&
                  kDdVmoeA2WorkerShift == detail_dag::kDdVmoeWorkerShift,
              "VMoE A2 kernel flags must match common VMoE flag layout");

struct DirectDecodeVmoeA2Binding {
    DirectDecodeKernelEntry                   active_plan;    // banz_dsv4_moe_active_plan_i32
    DirectDecodeKernelEntry                   repack_a2;      // banz_dsv4_mxfp4_repack_a2 (boot in-place)
    DirectDecodeKernelEntry                   unpack_sram_a2; // banz_dsv4_mxfp4_unpack_sram_f8_a2 (CompactMoE companion)
    DirectDecodeKernelEntry                   vmoe_a2_m0;     // banz_dsv4_mxfp4_vmoe_a2_m0 (< 48 KiB)
    DirectDecodeKernelEntry                   vmoe_a2_m1;     // banz_dsv4_mxfp4_vmoe_a2_m1 (< 44 KiB)
    uint64_t                                  scratch_va        = 0ULL;
    uint64_t                                  scratch_bytes     = 0ULL;
    bool                                      repacked_in_place = false;
    std::vector<DirectDecodeVmoeLayerWeights> layers; // [num_layers] 4D-strided EP4 windows

    bool kernels_loaded() const noexcept {
        return active_plan.valid() && vmoe_a2_m0.valid() && vmoe_a2_m1.valid();
    }
};

namespace detail_dag {

// Boot-time in-place MXFP4 -> A2 weight repack launch (1 tensor, 1 SRF; 24 TPCs).
inline ::ge::TpcLaunchParams make_vmoe_a2_repack_launch(const DirectDecodeKernelEntry& repack_kern,
                                                        const ::ge::BlockTpcTensor& w_tensor,
                                                        bool src_is_swz,
                                                        uint32_t n_tpc = kDirectDecodeDefaultTpcCores) {
    ::ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = repack_kern.hbm_va;
    p.code_hash          = repack_kern.code_hash;
    p.small_vlm          = repack_kern.small_vlm;
    p.tensors            = {w_tensor};
    p.srfs               = {src_is_swz ? 1u : 0u};
    const uint32_t g0    = std::max(1u, std::min(n_tpc, 24u));
    p.grid_size[0]       = g0;
    p.box_size[0]        = 1u;
    return p;
}

inline ::ge::ChainOpSpec make_vmoe_a2_plan_op(const DirectDecodeVmoeA2Binding& b,
                                              const DirectDecodeDims& d,
                                              const DirectDecodeWorkspaceVas& ws,
                                              const DdVmoeGroupTensors& gt,
                                              uint32_t rows,
                                              uint32_t rank) {
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(ws.topk_idx_va, ::ge::kTpcDtInt32, d.topk, rows),
        dd_make_tpc_tensor_2d(ws.topk_w_va, ::ge::kTpcDtFp32, d.topk, rows),
        gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta,
    };
    return make_tpc_op(b.active_plan, std::move(t),
                       {rows, d.topk, d.local_experts, rank, d.world_size},
                       1u, 1u, tpc_sob_bit(kFfnT2_Topk), kDdVmoeT6_Plan, /*pin_tpc0=*/true);
}

// `banz_dsv4_mxfp4_vmoe_a2_m0` (9T, 3 SRF): W13 3-VPU-op A2 GEMV + exact SwiGLU + Q32 into `mid`.
inline ::ge::ChainOpSpec make_vmoe_a2_m0_op(const DirectDecodeVmoeA2Binding& b,
                                            const DirectDecodeDims& d,
                                            const DdVmoeGroupTensors& gt,
                                            const ::ge::BlockTpcTensor& up_w,
                                            const ::ge::BlockTpcTensor& up_sc,
                                            uint64_t x_q32_va,
                                            uint32_t rows,
                                            uint32_t n_tpc) {
    const uint32_t workers = std::max(1u, std::min(n_tpc, 24u));
    std::vector<::ge::BlockTpcTensor> t = {
        dd_make_tpc_tensor_2d(x_q32_va, ::ge::kTpcDtBf16, d.hidden_size, rows),
        up_w, up_sc, gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta, gt.mid,
    };
    const uint32_t flags = kDdVmoeA2FlagQ32Act | kDdVmoeA2FlagMulWInMid |
                           kDdVmoeA2FlagBalancedN | (workers << kDdVmoeA2WorkerShift);
    return make_tpc_op_3d(b.vmoe_a2_m0, std::move(t),
                          {rows, flags, dd_f32_bits(d.swiglu_limit)},
                          workers, 1u, 1u, 1u, 1u, 1u,
                          tpc_sob_bit(kDdVmoeT6_Plan) | tpc_sob_bit(kFfnT0_Norm), kDdVmoeT7_Up);
}

// `banz_dsv4_mxfp4_vmoe_a2_m1` (9T, 2 SRF): W2 3-VPU-op A2 GEMV -> FP32 `y`.
inline ::ge::ChainOpSpec make_vmoe_a2_m1_op(const DirectDecodeVmoeA2Binding& b,
                                            const DirectDecodeDims& d,
                                            const DdVmoeGroupTensors& gt,
                                            const ::ge::BlockTpcTensor& dn_w,
                                            const ::ge::BlockTpcTensor& dn_sc,
                                            uint64_t y_va,
                                            uint32_t rows,
                                            uint32_t n_tpc,
                                            bool accumulate = false) {
    const uint32_t workers = std::max(1u, std::min(n_tpc, 24u));
    std::vector<::ge::BlockTpcTensor> t = {
        gt.mid, dn_w, dn_sc, gt.active_e, gt.active_cnt, gt.active_tok, gt.active_w, gt.meta,
        dd_make_tpc_tensor_2d(y_va, ::ge::kTpcDtFp32, d.hidden_size, rows),
    };
    const uint32_t flags = kDdVmoeA2FlagMulWInMid | kDdVmoeA2FlagBalancedN |
                           (workers << kDdVmoeA2WorkerShift) |
                           ((rows >= 2u) ? kDdVmoeA2FlagM1SplitRem : 0u) |
                           (accumulate ? kDdVmoeA2FlagAccumY : 0u);
    const uint32_t wait  = tpc_sob_bit(kDdVmoeT7_Up) | (accumulate ? tpc_sob_bit(kDdVmoeT8_Down) : 0u);
    return make_tpc_op_3d(b.vmoe_a2_m1, std::move(t),
                          {rows, flags},
                          workers, 1u, 1u, 1u, 1u, 1u,
                          wait, kDdVmoeT8_Down);
}

// Builds ONE unbroken FFN chain using VMoE A2 split two-ELF kernels:
//   `[ffn stage without route] -> active_plan -> vmoe_a2_m0 -> vmoe_a2_m1 -> Mode 2 epilogue`.
inline std::vector<::ge::ChainOpSpec> build_ffn_vmoe_a2_chain_ops(uint32_t rows,
                                                                  uint32_t rank,
                                                                  const DirectDecodeDims& d,
                                                                  const DirectDecodeConfig& cfg,
                                                                  const DirectDecodeAttnSramLayout& S,
                                                                  const DirectDecodeRmwSramLayout& rmw_sram,
                                                                  const DirectDecodeKernelBank& kb,
                                                                  const DirectDecodeMmeBank& mb,
                                                                  const DirectDecodeLayerWeights& lw,
                                                                  const DirectDecodeWorkspaceVas& ws,
                                                                  const DirectDecodeVmoeA2Binding& b,
                                                                  const DirectDecodeVmoeLayerWeights& vw,
                                                                  uint64_t comm_rx_va,
                                                                  uint64_t comm_tx_va,
                                                                  bool with_shared_expert,
                                                                  bool add_shared_in_epilogue,
                                                                  uint32_t n_tpc) {
    if (d.moe_tp_sharded || d.hidden_size != kDdVmoeA2W13K || d.rank_moe_inter() != kDdVmoeA2W2K ||
        rows == 0u || rows > kDdVmoeA2MaxRows) {
        return {};
    }
    if (S.ffn_x_q32 == 0ULL || !ffn_stage_supports_q32(kb, ws, d, rows, with_shared_expert)) return {};
    if (!b.kernels_loaded() || !vw.valid()) return {};

    FfnStageOptions o{};
    o.with_shared_expert = with_shared_expert;
    o.emit_route         = false;
    o.x_q32_va           = S.ffn_x_q32;
    std::vector<::ge::ChainOpSpec> ops = build_ffn_stage_ops(rows, rank, d, cfg, S, kb, mb, lw, ws, comm_rx_va, o);

    const DdVmoeScratchLayout sl = DdVmoeScratchLayout::compute(rows, d.topk, d.local_experts, d.moe_inter);
    const DdVmoeGroupTensors  gt = dd_vmoe_group_tensors(b.scratch_va, sl, d.local_experts, d.moe_inter);
    ops.push_back(make_vmoe_a2_plan_op(b, d, ws, gt, rows, rank));
    ops.push_back(make_vmoe_a2_m0_op(b, d, gt, vw.up_w, vw.up_sc, S.ffn_x_q32, rows, n_tpc));
    ops.push_back(make_vmoe_a2_m1_op(b, d, gt, vw.dn_w, vw.dn_sc, ws.comm_acc_f32_va, rows, n_tpc, false));

    const uint32_t wait_shared = (with_shared_expert && add_shared_in_epilogue) ? mme_sob_bit(kFfnM3_SharedDn) : 0u;
    ops.push_back(make_shared_epilogue_op(rows, d, rmw_sram, kb, ws, add_shared_in_epilogue, lw.shared_down_s_va,
                                          comm_tx_va, tpc_sob_bit(kDdVmoeT8_Down) | wait_shared));
    return ops;
}

} // namespace detail_dag

// ============================================================================
// Pure CPU Reference Helpers (Bit-Exact Verification of Boot Repack & A2 Math)
// ============================================================================

namespace vmoe_a2_ref {

// Signed 16-entry OCP MXFP4 E2M1 -> exact FP8_143 (bias 7) LUT matching `vmoe_a2_build_signed_e4m3_lut`.
inline constexpr std::array<uint8_t, 16> kE2m1ToFp8_143 = {
    0x00u, 0x30u, 0x38u, 0x3Cu, 0x40u, 0x44u, 0x48u, 0x4Cu,
    0x80u, 0xB0u, 0xB8u, 0xBCu, 0xC0u, 0xC4u, 0xC8u, 0xCCu,
};

inline constexpr std::array<float, 16> kE2m1ToF32 = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline float ue8m0_to_f32(uint8_t bs) noexcept {
    uint32_t bits = static_cast<uint32_t>(bs) << 23u;
    if (bs == 0u) bits = 0x00400000u;      // subnormal 2^-127
    else if (bs == 255u) bits = 0x7FC00000u; // qNaN
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// IEEE/Gaudi 2 FP8_143 (bias 7, max normal 240.0, 0x78..0x7F = NaN) decode to FP32.
inline float fp8_143_to_f32(uint8_t c) noexcept {
    const uint32_t s = (c >> 7u) & 1u;
    const uint32_t e = (c >> 3u) & 0xFu;
    const uint32_t m = c & 0x7u;
    if (e == 15u) {
        uint32_t nan_bits = 0x7FC00000u;
        float out = 0.0f;
        std::memcpy(&out, &nan_bits, sizeof(out));
        return out;
    }
    if (e == 0u) {
        if (m == 0u) return s ? -0.0f : 0.0f;
        const float mag = std::ldexp(static_cast<float>(m), -9);
        return s ? -mag : mag;
    }
    const float mag = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    return s ? -mag : mag;
}

// Round FP32 to Gaudi 2 FP8_143 (bias 7, RHNE, clip to [-240, 240]).
inline uint8_t f32_to_fp8_143_rhne(float x) noexcept {
    if (!std::isfinite(x)) return 0u;
    const uint8_t s = (x < 0.0f || std::signbit(x)) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax > 240.0f) ax = 240.0f;
    if (ax == 0.0f) return s;
    uint8_t best_c = 0u;
    float best_err = ax;
    for (uint32_t code = 1u; code <= 0x77u; ++code) {
        const float v = fp8_143_to_f32(static_cast<uint8_t>(code));
        const float err = std::fabs(ax - v);
        if (err < best_err || (err == best_err && ((code & 1u) == 0u))) {
            best_err = err;
            best_c   = static_cast<uint8_t>(code);
        }
    }
    return static_cast<uint8_t>(s | best_c);
}

inline uint16_t f32_to_bf16_rhne(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    const uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16u;
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

// Unpacks one row (`K` weights, multiple of 256) of linear or SWZ-0x100 MXFP4 nibbles -> `K` codes in [0..15].
inline void unpack_mxfp4_row_codes(const uint8_t* src, uint32_t K, bool is_swz, uint8_t* out_codes) noexcept {
    const uint32_t n_tiles = K / 256u;
    for (uint32_t t = 0u; t < n_tiles; ++t) {
        const uint8_t* tile = src + size_t(t) * 128u;
        uint8_t*       dst  = out_codes + size_t(t) * 256u;
        if (is_swz) {
            for (uint32_t i = 0u; i < 128u; ++i) {
                dst[i]        = static_cast<uint8_t>(tile[i] & 0x0Fu);
                dst[i + 128u] = static_cast<uint8_t>((tile[i] >> 4u) & 0x0Fu);
            }
        } else {
            for (uint32_t m = 0u; m < 128u; ++m) {
                dst[2u * m]      = static_cast<uint8_t>(tile[m] & 0x0Fu);
                dst[2u * m + 1u] = static_cast<uint8_t>((tile[m] >> 4u) & 0x0Fu);
            }
        }
    }
}

// Packs one segment `(base, seg_len)` of linear 4-bit codes into A2 nibble layout:
//   tile `t` byte `m` = `code(base + seg_len*(2*m) + t) | (code(base + seg_len*(2*m+1) + t) << 4)`.
inline void pack_a2_segment(const uint8_t* codes, uint32_t base, uint32_t seg_len, uint8_t* dst) noexcept {
    for (uint32_t t = 0u; t < seg_len; ++t) {
        uint8_t* tile = dst + size_t(t) * 128u;
        for (uint32_t m = 0u; m < 128u; ++m) {
            const uint8_t lo = codes[base + seg_len * (2u * m) + t] & 0x0Fu;
            const uint8_t hi = codes[base + seg_len * (2u * m + 1u) + t] & 0x0Fu;
            tile[m] = static_cast<uint8_t>(lo | (hi << 4u));
        }
    }
}

// Repacks one MXFP4 row (`K = 5120` [16+4] or `K = 2304` [8+1]) from SWZ-0x100 or linear into A2 layout.
inline bool repack_mxfp4_row_to_a2(const uint8_t* src, uint32_t K, bool src_is_swz, uint8_t* dst) noexcept {
    if (K != kDdVmoeA2W13K && K != kDdVmoeA2W2K) return false;
    std::vector<uint8_t> codes(K);
    unpack_mxfp4_row_codes(src, K, src_is_swz, codes.data());
    const uint32_t seg0_l = (K == kDdVmoeA2W13K) ? kDdVmoeA2W13Seg0L : kDdVmoeA2W2Seg0L;
    const uint32_t seg1_l = (K == kDdVmoeA2W13K) ? kDdVmoeA2W13Seg1L : kDdVmoeA2W2Seg1L;
    pack_a2_segment(codes.data(), 0u, seg0_l, dst);
    pack_a2_segment(codes.data(), seg0_l * 256u, seg1_l, dst + size_t(seg0_l) * 128u);
    return true;
}

// Exact bit-for-bit simulation of `vmoe_a2_permute_segment_vlm` (recursive 4-op `deinterleave_pair`).
inline void permute_segment_deinterleave(std::vector<uint8_t>& buf, uint32_t base_tile, uint32_t seg_len) {
    if (seg_len <= 1u) return;
    std::vector<uint8_t> tmp(size_t(seg_len) * 256u);
    uint8_t* src = buf.data() + size_t(base_tile) * 256u;
    uint8_t* dst = tmp.data();
    const uint32_t half_n = seg_len >> 1u;
    uint32_t rem = seg_len;
    while (rem > 1u) {
        for (uint32_t i = 0u; i < half_n; ++i) {
            const uint8_t* a  = src + size_t(2u * i) * 256u;
            const uint8_t* b  = src + size_t(2u * i + 1u) * 256u;
            uint8_t*       ev = dst + size_t(i) * 256u;
            uint8_t*       od = dst + size_t(half_n + i) * 256u;
            for (uint32_t m = 0u; m < 128u; ++m) {
                ev[m]        = a[2u * m];
                ev[128u + m] = b[2u * m];
                od[m]        = a[2u * m + 1u];
                od[128u + m] = b[2u * m + 1u];
            }
        }
        std::swap(src, dst);
        rem >>= 1u;
    }
    if (src != buf.data() + size_t(base_tile) * 256u) {
        std::memcpy(buf.data() + size_t(base_tile) * 256u, src, size_t(seg_len) * 256u);
    }
}

// Exact bit-for-bit simulation of `vmoe_a2_unpermute_segment_vlm` (inverse 4-op `interleave_pair`).
inline void unpermute_segment_interleave(std::vector<uint8_t>& buf, uint32_t base_tile, uint32_t seg_len) {
    if (seg_len <= 1u) return;
    std::vector<uint8_t> tmp(size_t(seg_len) * 256u);
    uint8_t* src = buf.data() + size_t(base_tile) * 256u;
    uint8_t* dst = tmp.data();
    const uint32_t half_n = seg_len >> 1u;
    uint32_t rem = seg_len;
    while (rem > 1u) {
        for (uint32_t i = 0u; i < half_n; ++i) {
            const uint8_t* ev = src + size_t(i) * 256u;
            const uint8_t* od = src + size_t(half_n + i) * 256u;
            uint8_t*       a  = dst + size_t(2u * i) * 256u;
            uint8_t*       b  = dst + size_t(2u * i + 1u) * 256u;
            for (uint32_t m = 0u; m < 128u; ++m) {
                a[2u * m]      = ev[m];
                a[2u * m + 1u] = od[m];
                b[2u * m]      = ev[128u + m];
                b[2u * m + 1u] = od[128u + m];
            }
        }
        std::swap(src, dst);
        rem >>= 1u;
    }
    if (src != buf.data() + size_t(base_tile) * 256u) {
        std::memcpy(buf.data() + size_t(base_tile) * 256u, src, size_t(seg_len) * 256u);
    }
}

// Exact hardware-matching VMoE A2 dot product of one BF16 activation row `x[K]` with one A2-repacked
// weight row `w_a2[K/2]` and original UE8M0 block scales `bs[K/32]` (`K == 5120` or `K == 2304`).
inline float eval_a2_row_dot(const uint16_t* x_bf16, const uint8_t* w_a2, const uint8_t* bs, uint32_t K) {
    // 1. Exact PoT row-scale quantization to FP8_143 matching `a2m0_cache_tok` / `a2m1_cache_mid`.
    float amax = 1.0e-30f;
    std::vector<float> xf(K);
    for (uint32_t k = 0u; k < K; ++k) {
        const uint16_t raw = x_bf16[k];
        const float v = ((raw & 0x7FFFu) < 0x7F80u) ? bf16_to_f32(raw) : 0.0f;
        xf[k] = v;
        amax = std::max(amax, std::fabs(v));
    }
    uint32_t amax_u = 0u;
    std::memcpy(&amax_u, &amax, sizeof(amax_u));
    const uint32_t sc_bits  = (amax_u - 0x03700001u) & 0x7F800000u;
    const uint32_t inv_bits = 0x7F000000u - sc_bits;
    float x_scale = 0.0f, inv_scale = 0.0f;
    std::memcpy(&x_scale, &sc_bits, sizeof(x_scale));
    std::memcpy(&inv_scale, &inv_bits, sizeof(inv_scale));
    const float inv_bf = bf16_to_f32(f32_to_bf16_rhne(inv_scale));

    std::vector<uint8_t> x_perm(K);
    for (uint32_t k = 0u; k < K; ++k) {
        const float prod = bf16_to_f32(f32_to_bf16_rhne(xf[k] * inv_bf));
        x_perm[k] = f32_to_fp8_143_rhne(prod);
    }
    const uint32_t seg0_l = (K == kDdVmoeA2W13K) ? kDdVmoeA2W13Seg0L : kDdVmoeA2W2Seg0L;
    const uint32_t seg1_l = (K == kDdVmoeA2W13K) ? kDdVmoeA2W13Seg1L : kDdVmoeA2W2Seg1L;
    permute_segment_deinterleave(x_perm, 0u, seg0_l);
    permute_segment_deinterleave(x_perm, seg0_l, seg1_l);

    auto run_seg = [&](uint32_t t_beg, uint32_t seg_len) {
        std::array<float, 64> v1{}, v2{}, v3{}, v4{};
        for (uint32_t t = 0u; t < seg_len; ++t) {
            const uint8_t* w_tile = w_a2 + size_t(t_beg + t) * 128u;
            const uint8_t* x_tile = x_perm.data() + size_t(t_beg + t) * 256u;
            for (uint32_t q = 0u; q < 64u; ++q) {
                const uint8_t b0 = w_tile[2u * q];
                const uint8_t b1 = w_tile[2u * q + 1u];
                const uint8_t c0 = kE2m1ToFp8_143[b0 & 0x0Fu];
                const uint8_t c1 = kE2m1ToFp8_143[(b0 >> 4u) & 0x0Fu];
                const uint8_t c2 = kE2m1ToFp8_143[b1 & 0x0Fu];
                const uint8_t c3 = kE2m1ToFp8_143[(b1 >> 4u) & 0x0Fu];
                v1[q] += fp8_143_to_f32(x_tile[4u * q + 0u]) * fp8_143_to_f32(c0);
                v2[q] += fp8_143_to_f32(x_tile[4u * q + 1u]) * fp8_143_to_f32(c1);
                v3[q] += fp8_143_to_f32(x_tile[4u * q + 2u]) * fp8_143_to_f32(c2);
                v4[q] += fp8_143_to_f32(x_tile[4u * q + 3u]) * fp8_143_to_f32(c3);
            }
        }
        return std::array<std::array<float, 64>, 4>{v1, v2, v3, v4};
    };

    const auto a0 = run_seg(0u, seg0_l);
    const auto a1 = run_seg(seg0_l, seg1_l);
    std::array<float, 64> lane_tot{};
    if (K == kDdVmoeA2W13K) {
        for (uint32_t q = 0u; q < 64u; ++q) {
            const float s_ev = ue8m0_to_f32(bs[2u * q]);
            const float s_od = ue8m0_to_f32(bs[2u * q + 1u]);
            const float s1   = ue8m0_to_f32(bs[128u + (q >> 1u)]);
            const float t0   = (a0[0][q] + a0[1][q]) * s_ev + (a0[2][q] + a0[3][q]) * s_od;
            lane_tot[q]      = t0 + ((a1[0][q] + a1[1][q]) + (a1[2][q] + a1[3][q])) * s1;
        }
    } else {
        for (uint32_t q = 0u; q < 64u; ++q) {
            const float s0 = ue8m0_to_f32(bs[q]);
            const float s1 = ue8m0_to_f32(bs[64u + (q >> 3u)]);
            const float t0 = ((a0[0][q] + a0[1][q]) + (a0[2][q] + a0[3][q])) * s0;
            lane_tot[q]    = t0 + ((a1[0][q] + a1[1][q]) + (a1[2][q] + a1[3][q])) * s1;
        }
    }
    float sum = 0.0f;
    for (float v : lane_tot) sum += v;
    return sum * x_scale;
}

// Reference FP32 `fp4_gemm` dot product over original MXFP4 weights & UE8M0 scales.
inline float eval_fp4_ref_dot(const uint16_t* x_bf16, const uint8_t* w_src, const uint8_t* bs,
                              uint32_t K, bool src_is_swz) {
    std::vector<uint8_t> codes(K);
    unpack_mxfp4_row_codes(w_src, K, src_is_swz, codes.data());
    double acc = 0.0;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint16_t raw = x_bf16[k];
        const double xv = ((raw & 0x7FFFu) < 0x7F80u) ? static_cast<double>(bf16_to_f32(raw)) : 0.0;
        const double wv = static_cast<double>(kE2m1ToF32[codes[k]]) * static_cast<double>(ue8m0_to_f32(bs[k >> 5u]));
        acc += xv * wv;
    }
    return static_cast<float>(acc);
}

} // namespace vmoe_a2_ref

} // namespace banz::dsv41
