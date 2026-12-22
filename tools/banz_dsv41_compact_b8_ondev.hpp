// SPDX-License-Identifier: Apache-2.0
#pragma once
// On-Device Zero-Host-Sync CompactMoE Wave Builder for DeepSeek V4.1 Multi-User Decode (`b = 16..128`)
// (`tools/banz_dsv41_compact_b8_ondev.hpp`).
// Controlled by BANZ_DSV41_COMPACT_B8_ONDEV=1 (default off).
//
// Eliminates all 39 per-layer host D2H -> CPU bucketing -> H2D -> temp-chain ECB compile trips
// on 8-user (`b = 48`) decode by combining:
//   1. `banz_dsv4_compact_b8_route_i32.o`: 1-TPC on-device lossless ascending route bucketing
//      (ZERO host PCIe stores, ZERO host mailbox; splits any `cnt > cap` expert cleanly across
//      consecutive wave slots; pads unused slots with `wave_eid[s] = -1`).
//   2. `banz_patch_mme_ecb.o`: 24-TPC in-place HBM MME Static ECB patcher activating used wave
//      slots (`active_ctrl_dw`, `NULL_DESC = 0`) and asserting hardware `NULL_DESC` (`0x83FF`)
//      on all empty slots (`wave_eid[s] < 0`) in ~10 ns with zero host sync.
//   3. `banz_dsv4_compact_b8_moe_f8.o`: 24-TPC double-buffered 4-op SRAM wave loop featuring:
//        - 12-op linear MXFP4 -> FP8_143 unpack (`SW_UNPACK | SW_UNPCK_4_TO_8`, 6 VPU/tile)
//          or 15-op SWZ 0x100 fast unpack (for zero-repack compatibility on SWZ packs),
//          with automatic per-column fail-closed fallback when `c_code >= 254` or unverified NaN.
//        - 24-TPC channel-split Gather (256B cache-line-disjoint chunks; 20 TPCs active even at cnt=1).
//        - 24-TPC channel-split SwiGLU + FP8 quant (256-elem chunks -> 100% 256B-disjoint stores).
//        - Single-pass 24-TPC epilogue writing BF16 to HBM `moe_out` (ZERO host PCIe stores).

#include "banz_dsv41_arc_wave.hpp"
#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace banz::dsv41 {

inline constexpr const char* kCompactB8RouteFile    = "banz_dsv4_compact_b8_route_i32.o";
inline constexpr const char* kCompactB8MoeFile      = "banz_dsv4_compact_b8_moe_f8.o";
inline constexpr const char* kCompactB8PatchEcbFile = "banz_patch_mme_ecb.o";

inline constexpr uint32_t kCb8RouteFlagCheckPos     = 1u << 0;
inline constexpr uint32_t kCb8RouteFlagStrided      = 1u << 1;
inline constexpr uint32_t kCb8RouteFlagWriteSlotRow = 1u << 2;
inline constexpr int32_t  kCb8RouteAbiMagic         = 0x43423831;

inline constexpr uint32_t kCb8ModeExpandW13         = 0u;
inline constexpr uint32_t kCb8ModeSwigluCh          = 1u;
inline constexpr uint32_t kCb8ModeQuantW2           = 2u;
inline constexpr uint32_t kCb8ModeEpilogue          = 3u;

inline constexpr uint32_t kCb8FlagDoGather          = 1u << 0;
inline constexpr uint32_t kCb8FlagDirectExp         = 1u << 1;
inline constexpr uint32_t kCb8FlagWInSwiglu         = 1u << 2;
inline constexpr uint32_t kCb8FlagApplyQ32          = 1u << 3;
inline constexpr uint32_t kCb8FlagSkipShared        = 1u << 4;
inline constexpr uint32_t kCb8FlagShRescale         = 1u << 5;
inline constexpr uint32_t kCb8FlagZeroAcc           = 1u << 6;
inline constexpr uint32_t kCb8FlagLinearW           = 1u << 7;
inline constexpr uint32_t kCb8FlagNoNan             = 1u << 8;
inline constexpr uint32_t kCb8FlagRoutStore         = 1u << 9;

inline constexpr uint32_t kCb8PatchSkipOff       = 0xFFFFFFFFu;
inline constexpr uint64_t kCb8MaxSramBytes       = 47ULL << 20u;

inline bool compact_b8_ondev_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_B8_ONDEV");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

inline uint32_t compact_b8_min_rows() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        if (const char* s = std::getenv("BANZ_DSV41_COMPACT_B8_MIN_ROWS"); s != nullptr && s[0] != '\0') {
            const unsigned long p = std::strtoul(s, nullptr, 10);
            if (p >= 6ul && p <= 128ul) return static_cast<uint32_t>(p);
        }
        return 16u;
    }();
    return v;
}

inline uint32_t compact_b8_max_rows() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        if (const char* s = std::getenv("BANZ_DSV41_COMPACT_B8_MAX_ROWS"); s != nullptr && s[0] != '\0') {
            const unsigned long p = std::strtoul(s, nullptr, 10);
            if (p >= 16ul && p <= 128ul) return static_cast<uint32_t>(p);
        }
        return 128u;
    }();
    return v;
}

inline bool compact_b8_linear_w_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_COMPACT_B8_LINEAR_W");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

// Optional wave-slot capacity override (`BANZ_DSV41_COMPACT_B8_CAP` in {4, 8, 16, 32}; 0 = auto).
inline uint32_t compact_b8_cap_override() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        if (const char* s = std::getenv("BANZ_DSV41_COMPACT_B8_CAP"); s != nullptr && s[0] != '\0') {
            const unsigned long p = std::strtoul(s, nullptr, 10);
            if (p == 4ul || p == 8ul || p == 16ul || p == 32ul) return static_cast<uint32_t>(p);
        }
        return 0u;
    }();
    return v;
}

// Optional wave-slot ceiling (`BANZ_DSV41_COMPACT_B8_SLOTS` in [4, 256]; default 96).
inline uint32_t compact_b8_max_slots() noexcept {
    static const uint32_t v = []() noexcept -> uint32_t {
        if (const char* s = std::getenv("BANZ_DSV41_COMPACT_B8_SLOTS"); s != nullptr && s[0] != '\0') {
            const unsigned long p = std::strtoul(s, nullptr, 10);
            if (p >= 4ul && p <= 256ul) return static_cast<uint32_t>(p & ~1ul);
        }
        return 96u;
    }();
    return v;
}

// Boot-time scale table verification: returns true iff zero OCP MX NaN (`0xFF`) scales exist.
// Only when this passes may the host enable `kCb8FlagNoNan` for the 12-op / 15-op unpack fast path.
inline bool verify_no_nan_ue8m0_scales(const uint8_t* scales, size_t n_bytes) noexcept {
    if (scales == nullptr || n_bytes == 0u) return false;
    for (size_t i = 0u; i < n_bytes; ++i) {
        if (scales[i] == 0xFFu) return false;
    }
    return true;
}

// ============================================================================
// 1. Pure-CPU 256B-Aligned SRAM Layout Planner (EP4 I=2304 & TP4 I=576)
// ============================================================================

struct CompactB8Geometry {
    uint32_t hidden        = 5120u;
    uint32_t inter         = 2304u; // 2304 (EP4) or 576 (TP4)
    uint32_t local_experts = 96u;   // 96 (EP4) or 384 (TP4)
    uint32_t cap           = 8u;    // Rows per wave slot (8 or 16)
    uint32_t num_slots     = 96u;   // Pre-compiled static wave slots
    float    swiglu_limit  = 10.0f;

    constexpr uint32_t n_ch256() const noexcept { return (inter + 255u) >> 8u; }
    constexpr uint64_t w1_fp8_bytes() const noexcept { return uint64_t(inter) * hidden; }
    constexpr uint64_t w13_fp8_bytes() const noexcept { return 2ULL * w1_fp8_bytes(); }
    constexpr bool     valid() const noexcept {
        return hidden >= 256u && (hidden % 256u) == 0u &&
               inter >= 64u && (inter % 64u) == 0u &&
               local_experts > 0u && local_experts <= 384u &&
               cap >= 1u && cap <= 64u && num_slots >= 2u;
    }
};

struct CompactB8SramRegion {
    const char* name  = "";
    uint64_t    addr  = 0ULL;
    uint64_t    bytes = 0ULL;
};

struct CompactB8SramLayout {
    bool     ready           = false;
    bool     w2_overlays_w13 = false;
    uint64_t base            = 0ULL;
    uint64_t total_bytes     = 0ULL;

    uint64_t w13_bank[2]  = {0ULL, 0ULL}; // [H, 2*I] FP8_143
    uint64_t w2_bank[2]   = {0ULL, 0ULL}; // [I, H] FP8_143 (aliases w13_bank[b] on EP4)
    uint64_t x_tile[2]    = {0ULL, 0ULL}; // [H, cap] FP8_143
    uint64_t xs_tile[2]   = {0ULL, 0ULL}; // [cap] FP32
    uint64_t gu_sram[2]   = {0ULL, 0ULL}; // [2*I, cap] BF16
    uint64_t h_sram[2]    = {0ULL, 0ULL}; // [I, cap] BF16 (24-TPC channel-split SwiGLU output)
    uint64_t amax_sram[2] = {0ULL, 0ULL}; // [64, n_ch256, cap] FP32 (256B-disjoint per-chunk max)
    uint64_t act_f8[2]    = {0ULL, 0ULL}; // [I, cap] FP8_143
    uint64_t act_scale[2] = {0ULL, 0ULL}; // [cap] FP32
    uint64_t out_sram[2]  = {0ULL, 0ULL}; // [H, cap] BF16
    uint64_t dummy_va     = 0ULL;

    std::vector<CompactB8SramRegion> regions;

    static uint64_t align256(uint64_t x) noexcept { return (x + 255ULL) & ~255ULL; }

    static bool build(uint64_t sram_base,
                      uint64_t sram_bytes,
                      const CompactB8Geometry& g,
                      CompactB8SramLayout& out,
                      std::string* err = nullptr,
                      uint64_t sram_cap = kCb8MaxSramBytes) {
        out = CompactB8SramLayout{};
        if (!g.valid() || sram_base == 0ULL || sram_bytes == 0ULL) {
            if (err != nullptr) *err = "compact_b8: invalid geometry or SRAM window";
            return false;
        }
        const uint64_t base_a  = align256(sram_base);
        const uint64_t win_end = sram_base + sram_bytes;
        if (base_a >= win_end) {
            if (err != nullptr) *err = "compact_b8: aligned SRAM base past window";
            return false;
        }
        const uint64_t cap_end = std::min(win_end, base_a + sram_cap);

        const uint64_t c       = g.cap;
        const uint64_t x_b     = align256(c * g.hidden);
        const uint64_t xs_b    = align256(c * 4ULL);
        const uint64_t gu_b    = align256(c * 2ULL * g.inter * 2ULL);
        const uint64_t h_b     = align256(c * g.inter * 2ULL);
        const uint64_t amax_b  = align256(c * uint64_t(g.n_ch256()) * 256ULL);
        const uint64_t act_b   = align256(c * g.inter);
        const uint64_t as_b    = align256(c * 4ULL);
        const uint64_t out_b   = align256(c * g.hidden * 2ULL);
        const uint64_t tiles_2 = 2ULL * (x_b + xs_b + gu_b + h_b + amax_b + act_b + as_b + out_b) + 256ULL;
        const uint64_t w13_b   = align256(g.w13_fp8_bytes());
        const uint64_t w2_b    = align256(g.w1_fp8_bytes());

        const bool overlay_w2 = (base_a + 2ULL * w13_b + 2ULL * w2_b + tiles_2 > cap_end);
        uint64_t cur = base_a;
        CompactB8SramLayout s{};
        s.base            = base_a;
        s.w2_overlays_w13 = overlay_w2;

        auto alloc = [&](const char* name, uint64_t bytes) -> uint64_t {
            const uint64_t a = cur;
            const uint64_t b = align256(bytes);
            cur += b;
            s.regions.push_back({name, a, b});
            return a;
        };

        s.w13_bank[0] = alloc("w13_bank_0", w13_b);
        s.w13_bank[1] = alloc("w13_bank_1", w13_b);
        if (overlay_w2) {
            s.w2_bank[0] = s.w13_bank[0];
            s.w2_bank[1] = s.w13_bank[1];
        } else {
            s.w2_bank[0] = alloc("w2_bank_0", w2_b);
            s.w2_bank[1] = alloc("w2_bank_1", w2_b);
        }
        for (uint32_t b = 0u; b < 2u; ++b) {
            s.x_tile[b]    = alloc(b == 0u ? "x_tile_0"    : "x_tile_1",    x_b);
            s.xs_tile[b]   = alloc(b == 0u ? "xs_tile_0"   : "xs_tile_1",   xs_b);
            s.gu_sram[b]   = alloc(b == 0u ? "gu_sram_0"   : "gu_sram_1",   gu_b);
            s.h_sram[b]    = alloc(b == 0u ? "h_sram_0"    : "h_sram_1",    h_b);
            s.amax_sram[b] = alloc(b == 0u ? "amax_sram_0" : "amax_sram_1", amax_b);
            s.act_f8[b]    = alloc(b == 0u ? "act_f8_0"    : "act_f8_1",    act_b);
            s.act_scale[b] = alloc(b == 0u ? "act_scale_0" : "act_scale_1", as_b);
            s.out_sram[b]  = alloc(b == 0u ? "out_sram_0"  : "out_sram_1",  out_b);
        }
        s.dummy_va = alloc("dummy", 256ULL);

        if (cur > cap_end) {
            if (err != nullptr) {
                *err = "compact_b8: SRAM overflow (" + std::to_string(cur - base_a) + " > " +
                       std::to_string(cap_end - base_a) + ")";
            }
            return false;
        }
        s.total_bytes = cur - base_a;
        s.ready       = true;
        out           = std::move(s);
        return true;
    }

    bool validate(uint64_t sram_cap = kCb8MaxSramBytes) const noexcept {
        if (!ready || total_bytes > sram_cap) return false;
        for (size_t i = 0u; i < regions.size(); ++i) {
            if ((regions[i].addr & 255ULL) != 0ULL || regions[i].bytes == 0ULL) return false;
            if (regions[i].addr < base || regions[i].addr + regions[i].bytes > base + total_bytes) return false;
            for (size_t j = i + 1u; j < regions.size(); ++j) {
                const uint64_t a0 = regions[i].addr, a1 = a0 + regions[i].bytes;
                const uint64_t b0 = regions[j].addr, b1 = b0 + regions[j].bytes;
                if (a0 < b1 && b0 < a1) return false;
            }
        }
        return true;
    }
};

// ============================================================================
// 2. On-Device Static Wave-Loop Chain Builder + `banz_patch_mme_ecb` Binding
// ============================================================================

struct CompactB8LayerVas {
    uint64_t pk13              = 0ULL; // U8  [H/2, 2I, E]
    uint64_t st13              = 0ULL; // U8  [H/32, 2I, E]
    uint64_t cc13              = 0ULL; // U8  [2I, E]
    uint64_t cs13              = 0ULL; // F32 [2I, E]
    uint64_t pk2               = 0ULL; // U8  [I/2, H, E]
    uint64_t st2               = 0ULL; // U8  [I/32, H, E]
    uint64_t cc2               = 0ULL; // U8  [H, E]
    uint64_t cs2               = 0ULL; // F32 [H, E]
    // Optional live 4D-strided W13 layout (`[H/2, I, 2, E]` where dim_2 selects W1 vs W3 across
    // interleaved `.bnzw` packs where `w2` sits between `w1` and `w3`).
    bool     w13_is_4d         = false;
    uint64_t pk13_part_stride  = 0ULL; // dim_2_stride of U8 [H/2, I, 2, E] (`w3(0) - w1(0)`)
    uint64_t st13_part_stride  = 0ULL; // dim_2_stride of U8 [H/32, I, 2, E] (`s3(0) - s1(0)`)
    // Optional explicit expert-dimension strides in elements (0 = tight contiguous default).
    uint64_t pk13_stride_elems = 0ULL; // dim_2_stride (3D) or dim_3_stride (4D) of U8
    uint64_t st13_stride_elems = 0ULL; // dim_2_stride (3D) or dim_3_stride (4D) of U8
    uint64_t cc13_stride_elems = 0ULL; // dim_1_stride of U8 [2I, E]
    uint64_t cs13_stride_elems = 0ULL; // dim_1_stride of F32 [2I, E]
    uint64_t pk2_stride_elems  = 0ULL; // dim_2_stride of U8 [I/2, H, E]
    uint64_t st2_stride_elems  = 0ULL; // dim_2_stride of U8 [I/32, H, E]
    uint64_t cc2_stride_elems  = 0ULL; // dim_1_stride of U8 [H, E]
    uint64_t cs2_stride_elems  = 0ULL; // dim_1_stride of F32 [H, E]
    uint64_t topk_ids          = 0ULL; // I32 [top_k, R]
    uint64_t topk_w            = 0ULL; // F32 [top_k, R]
    uint64_t positions         = 0ULL; // I32 [R]
    uint64_t x_hbm_f8          = 0ULL; // F8  [H, R]
    uint64_t xs_hbm_f32        = 0ULL; // F32 [R]
    uint64_t shared_out        = 0ULL; // BF16 [H, R]
    uint64_t shared_col_scale  = 0ULL; // F32 [H]
    uint64_t shared_row_scale  = 0ULL; // F32 [R]
    uint64_t comm_acc_f32      = 0ULL; // F32 [H, R]
    uint64_t moe_out_bf16      = 0ULL; // BF16 [H, R] (strictly HBM, NEVER host PCIe!)
    // Live CompactMoe ABI outputs (used when `write_slot_row` / `rout_store_mode` are true):
    uint64_t slot_row_va       = 0ULL; // I32 [top_k, R] -> row index into `moe_rout_va` (-1 if skipped)
    uint64_t moe_rout_va       = 0ULL; // BF16 [H, num_slots * cap] (direct per-slot output for moe_combine)
    // On-device route workspace (strictly HBM, reused across all 39 layers):
    uint64_t wave_eid_va       = 0ULL; // I32 [num_slots]
    uint64_t wave_cnt_va       = 0ULL; // I32 [num_slots]
    uint64_t slot_tok_va       = 0ULL; // I32 [cap, num_slots]
    uint64_t slot_w_va         = 0ULL; // F32 [cap, num_slots]
    uint64_t wave_meta_va      = 0ULL; // I32 [64]
    uint64_t dummy_addr_tbl_va = 0ULL; // U32 [2, E] HBM placeholder for `banz_patch_mme_ecb` Tensor 1
};

struct CompactB8KernelVas {
    uint64_t route_va = 0ULL, route_hash = 0ULL;
    bool     route_sv = true;
    uint64_t moe_va   = 0ULL, moe_hash   = 0ULL;
    bool     moe_sv   = true;
    uint64_t patch_va = 0ULL, patch_hash = 0ULL;
    bool     patch_sv = true;
};

struct CompactB8WaveBuildArgs {
    CompactB8Geometry                   geom{};
    const CompactB8SramLayout*          sram      = nullptr;
    const ::ge::MmeDescriptorTemplate*  tmpl_w13  = nullptr; // [cap, H] x [2I, H]^T FP8_143 -> BF16
    const ::ge::MmeDescriptorTemplate*  tmpl_w2   = nullptr; // [cap, I] x [H,  I]^T FP8_143 -> BF16
    CompactB8KernelVas                  kernels{};
    CompactB8LayerVas                   vas{};
    uint32_t                            rows      = 48u;
    uint32_t                            top_k     = 6u;
    uint32_t                            rank      = 0u;
    uint32_t                            world     = 4u;
    bool                                strided   = true;
    bool                                check_pos = true;
    bool                                linear_w  = false;
    bool                                no_nan    = false;
    bool                                apply_q32       = true;
    bool                                w_in_sw         = false;
    bool                                add_shared      = true;
    bool                                zero_acc        = true;
    bool                                write_slot_row  = false;
    bool                                rout_store_mode = false;
};

struct CompactB8MmeSlotBinding {
    uint32_t op_index = 0u; // Index into `wave_ops`
    uint32_t slot_idx = 0u; // Wave slot index in [0, num_slots)
    bool     is_w2    = false;
};

struct CompactB8BuiltWave {
    std::vector<::ge::ChainOpSpec>      route_and_patch_ops; // Stage 1: on-device route (+ optional patch_mme_ecb)
    std::vector<::ge::ChainOpSpec>      wave_ops;            // Stage 2: pre-compiled static double-buffered wave
    std::vector<CompactB8MmeSlotBinding> mme_bindings;       // Exact mapping of every MME op to its wave slot
};

// Resolves BOTH contiguous 3D `w1||w3` packs AND live 4D-strided EP4 `.bnzw` packs
// (where `w2` sits between `w1` and `w3` per expert) into `CompactB8LayerVas` weight fields.
// Fails closed if any VA is zero, descending, overlapping, or has non-uniform part/expert stride.
inline bool resolve_compact_b8_expert_layout(uint32_t hidden,
                                             uint32_t inter,
                                             uint32_t n_local,
                                             const uint64_t* w1_pk,
                                             const uint64_t* w1_st,
                                             const uint64_t* w3_pk,
                                             const uint64_t* w3_st,
                                             const uint64_t* w2_pk,
                                             const uint64_t* w2_st,
                                             const uint64_t* cc13,
                                             const uint64_t* cs13,
                                             const uint64_t* cc2,
                                             const uint64_t* cs2,
                                             CompactB8LayerVas& out_vas,
                                             std::string* err = nullptr) {
    if (n_local == 0u || hidden == 0u || (hidden % 32u) != 0u || inter == 0u || (inter % 32u) != 0u ||
        w1_pk == nullptr || w1_st == nullptr || w3_pk == nullptr || w3_st == nullptr ||
        w2_pk == nullptr || w2_st == nullptr || cc13 == nullptr || cs13 == nullptr ||
        cc2 == nullptr || cs2 == nullptr) {
        if (err != nullptr) *err = "compact_b8: null or invalid expert layout inputs";
        return false;
    }
    for (uint32_t e = 0u; e < n_local; ++e) {
        if (w1_pk[e] == 0ULL || w1_st[e] == 0ULL || w3_pk[e] == 0ULL || w3_st[e] == 0ULL ||
            w2_pk[e] == 0ULL || w2_st[e] == 0ULL || cc13[e] == 0ULL || cs13[e] == 0ULL ||
            cc2[e] == 0ULL || cs2[e] == 0ULL) {
            if (err != nullptr) *err = "compact_b8: zero per-expert weight/scale/code VA";
            return false;
        }
    }

    const uint64_t w1_bytes = uint64_t(hidden / 2u) * uint64_t(inter);
    const uint64_t s1_bytes = uint64_t(hidden / 32u) * uint64_t(inter);
    const uint64_t w2_bytes = uint64_t(inter / 2u) * uint64_t(hidden);
    const uint64_t s2_bytes = uint64_t(inter / 32u) * uint64_t(hidden);

    auto verify_uniform = [&](const uint64_t* arr, uint64_t min_stride, uint64_t& out_stride,
                              const char* tag) -> bool {
        const uint64_t b0 = arr[0];
        if (n_local == 1u) {
            out_stride = min_stride;
            return true;
        }
        if (arr[1] < b0 || (arr[1] - b0) < min_stride) {
            if (err != nullptr) *err = std::string("non-monotonic or overlapping expert stride for ") + tag;
            return false;
        }
        const uint64_t st = arr[1] - b0;
        for (uint32_t e = 2u; e < n_local; ++e) {
            if (arr[e] != b0 + uint64_t(e) * st) {
                if (err != nullptr) *err = std::string("non-uniform expert stride for ") + tag;
                return false;
            }
        }
        out_stride = st;
        return true;
    };

    auto verify_w13_pair = [&](const uint64_t* a1, const uint64_t* a3, uint64_t part_bytes,
                               uint64_t& out_part_stride, uint64_t& out_exp_stride,
                               bool& out_is_contig, const char* tag) -> bool {
        if (a3[0] < a1[0] || (a3[0] - a1[0]) < part_bytes) {
            if (err != nullptr) *err = std::string("w3 precedes or overlaps w1 for ") + tag;
            return false;
        }
        const uint64_t p_st = a3[0] - a1[0];
        uint64_t e_st = 0ULL;
        if (n_local == 1u) {
            e_st = p_st + part_bytes;
        } else {
            if (a1[1] < a1[0] || (a1[1] - a1[0]) < part_bytes) {
                if (err != nullptr) *err = std::string("non-monotonic w1 expert stride for ") + tag;
                return false;
            }
            e_st = a1[1] - a1[0];
        }
        for (uint32_t e = 0u; e < n_local; ++e) {
            if (a1[e] != a1[0] + uint64_t(e) * e_st ||
                a3[e] != a1[0] + p_st + uint64_t(e) * e_st) {
                if (err != nullptr) *err = std::string("non-uniform 4D w1/w3 stride for ") + tag;
                return false;
            }
        }
        out_part_stride = p_st;
        out_exp_stride  = e_st;
        out_is_contig   = (p_st == part_bytes) && (n_local == 1u || e_st >= 2ULL * part_bytes);
        return true;
    };

    uint64_t pk13_p = 0ULL, pk13_e = 0ULL, st13_p = 0ULL, st13_e = 0ULL;
    bool pk13_contig = false, st13_contig = false;
    uint64_t s_cc13 = 0ULL, s_cs13 = 0ULL, s_pk2 = 0ULL, s_st2 = 0ULL, s_cc2 = 0ULL, s_cs2 = 0ULL;

    if (!verify_w13_pair(w1_pk, w3_pk, w1_bytes, pk13_p, pk13_e, pk13_contig, "pk13") ||
        !verify_w13_pair(w1_st, w3_st, s1_bytes, st13_p, st13_e, st13_contig, "st13") ||
        !verify_uniform(cc13, uint64_t(2u * inter), s_cc13, "cc13") ||
        !verify_uniform(cs13, uint64_t(2u * inter) * sizeof(float), s_cs13, "cs13") ||
        !verify_uniform(w2_pk, w2_bytes, s_pk2, "pk2") ||
        !verify_uniform(w2_st, s2_bytes, s_st2, "st2") ||
        !verify_uniform(cc2, uint64_t(hidden), s_cc2, "cc2") ||
        !verify_uniform(cs2, uint64_t(hidden) * sizeof(float), s_cs2, "cs2")) {
        return false;
    }
    if ((s_cs13 & 3ULL) != 0ULL || (s_cs2 & 3ULL) != 0ULL) {
        if (err != nullptr) *err = "compact_b8: unaligned FP32 c_scale expert stride";
        return false;
    }

    const bool use_4d = !(pk13_contig && st13_contig);
    out_vas.pk13              = w1_pk[0];
    out_vas.st13              = w1_st[0];
    out_vas.cc13              = cc13[0];
    out_vas.cs13              = cs13[0];
    out_vas.pk2               = w2_pk[0];
    out_vas.st2               = w2_st[0];
    out_vas.cc2               = cc2[0];
    out_vas.cs2               = cs2[0];
    out_vas.w13_is_4d         = use_4d;
    out_vas.pk13_part_stride  = use_4d ? pk13_p : 0ULL;
    out_vas.st13_part_stride  = use_4d ? st13_p : 0ULL;
    out_vas.pk13_stride_elems = pk13_e;
    out_vas.st13_stride_elems = st13_e;
    out_vas.cc13_stride_elems = s_cc13;
    out_vas.cs13_stride_elems = s_cs13 / sizeof(float);
    out_vas.pk2_stride_elems  = s_pk2;
    out_vas.st2_stride_elems  = s_st2;
    out_vas.cc2_stride_elems  = s_cc2;
    out_vas.cs2_stride_elems  = s_cs2 / sizeof(float);
    return true;
}

// Compiles and validates native Gaudi 2 FP8_143->BF16 MME templates for W13 & W2 SRAM tiles.
inline bool compile_compact_b8_mme_templates(const CompactB8Geometry& g,
                                             ::ge::MmeDescriptorTemplate& tmpl_w13,
                                             ::ge::MmeDescriptorTemplate& tmpl_w2,
                                             std::string* err = nullptr) {
    auto compile_one = [&](uint32_t m, uint32_t k, uint32_t n, ::ge::MmeDescriptorTemplate& dst) -> bool {
        ::ge::MmeShapeKey key{};
        key.m         = m;
        key.k         = k;
        key.n         = n;
        key.dtype     = ::ge::MmeDType::FP8_143;
        key.trans_a   = 0u;
        key.trans_b   = 1u;
        key.out_dtype = ::ge::MmeDType::BF16;
        key.batch     = 1u;

        ::ge::NativeMmeOptions opts{};
        opts.mem_a           = ::ge::MmeMemorySpace::SRAM;
        opts.mem_b           = ::ge::MmeMemorySpace::SRAM;
        opts.mem_c           = ::ge::MmeMemorySpace::SRAM;
        opts.enable_sb_reuse = true;
        opts.fp8_bias_a      = 7u;
        opts.fp8_bias_b      = 7u;
        opts.fp8_bias_out    = 0u;

        auto cr = ::ge::compile_gaudi2_mme_descriptor(key, opts);
        if (!cr.ok || cr.tmpl.descs.empty()) {
            if (err != nullptr) *err = "compact_b8: MME compile failed: " + cr.error;
            return false;
        }
        std::string verr;
        if (!::ge::validate_gaudi2_mme_desc(cr.tmpl, &verr, false)) {
            if (err != nullptr) *err = "compact_b8: MME validate failed: " + verr;
            return false;
        }
        dst = std::move(cr.tmpl);
        return true;
    };
    return compile_one(g.cap, g.hidden, 2u * g.inter, tmpl_w13) &&
           compile_one(g.cap, g.inter,  g.hidden,     tmpl_w2);
}

// Builds the complete zero-host-sync on-device CompactMoE wave chain for `b = 16..128`:
//   - Route op (`banz_dsv4_compact_b8_route_i32`, 0 host PCIe stores)
//   - Double-buffered paired 4-op wave loop (`U0, U1, A0, A1, S1_0, S2_0, B0, S1_1, S2_1, B1, ...`)
//     with exact explicit SOB barriers and `mme_bindings` so `banz_patch_mme_ecb.o` patches every
//     MME descriptor's `MME_CTRL_LO_CMD` in-place in HBM (active vs hardware `NULL_DESC = 0x83FF`).
inline bool build_compact_b8_ondev_wave(const CompactB8WaveBuildArgs& a,
                                        CompactB8BuiltWave& out,
                                        std::string* err = nullptr) {
    out = CompactB8BuiltWave{};
    if (!a.geom.valid() || a.sram == nullptr || !a.sram->ready ||
        a.tmpl_w13 == nullptr || a.tmpl_w2 == nullptr) {
        if (err != nullptr) *err = "compact_b8: invalid geometry, SRAM layout, or MME templates";
        return false;
    }
    if (a.kernels.route_va == 0ULL || a.kernels.moe_va == 0ULL) {
        if (err != nullptr) *err = "compact_b8: missing route or moe kernel VA";
        return false;
    }
    if (a.rows == 0u || a.rows > 128u || a.top_k == 0u || a.world == 0u || a.rank >= a.world) {
        if (err != nullptr) *err = "compact_b8: invalid rows/top_k/rank/world";
        return false;
    }

    const auto& g = a.geom;
    const auto& S = *a.sram;
    const auto& V = a.vas;

    // ---- Stage 1: On-device Route Bucketing (1 TPC, 0 host PCIe stores) ----
    {
        ::ge::ChainOpSpec rop{};
        rop.engine_group = ::ge::kScalGroupTpc;
        rop.wait_before  = ::ge::ChainBarrierMode::kNone;
        rop.signal_after = true;
        ::ge::TpcLaunchParams& p = rop.tpc;
        p.kernel_text_hbm_va      = a.kernels.route_va;
        p.code_hash               = a.kernels.route_hash;
        p.small_vlm               = a.kernels.route_sv;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        p.grid_size[0]            = 1u;
        p.box_size[0]             = 1u;
        const uint64_t pos_va = (V.positions != 0ULL) ? V.positions : S.dummy_va;
        const uint64_t sr_va  = (a.write_slot_row && V.slot_row_va != 0ULL) ? V.slot_row_va : S.dummy_va;
        const uint32_t sr_d0  = (a.write_slot_row && V.slot_row_va != 0ULL) ? a.top_k : 1u;
        const uint32_t sr_d1  = (a.write_slot_row && V.slot_row_va != 0ULL) ? a.rows  : 1u;
        p.tensors = {
            ::ge::make_tpc_tensor_2d(V.topk_ids,     ::ge::kTpcDtInt32, a.top_k, a.rows),
            ::ge::make_tpc_tensor_2d(V.topk_w,       ::ge::kTpcDtFp32,  a.top_k, a.rows),
            ::ge::make_tpc_tensor_2d(pos_va,         ::ge::kTpcDtInt32, a.check_pos ? a.rows : 1u, 1u),
            ::ge::make_tpc_tensor_2d(V.wave_eid_va,  ::ge::kTpcDtInt32, g.num_slots, 1u),
            ::ge::make_tpc_tensor_2d(V.wave_cnt_va,  ::ge::kTpcDtInt32, g.num_slots, 1u),
            ::ge::make_tpc_tensor_2d(V.slot_tok_va,  ::ge::kTpcDtInt32, g.cap, g.num_slots),
            ::ge::make_tpc_tensor_2d(V.slot_w_va,    ::ge::kTpcDtFp32,  g.cap, g.num_slots),
            ::ge::make_tpc_tensor_2d(V.wave_meta_va, ::ge::kTpcDtInt32, 64u, 1u),
            ::ge::make_tpc_tensor_2d(sr_va,          ::ge::kTpcDtInt32, sr_d0, sr_d1),
        };
        const uint32_t rflags = (a.check_pos ? kCb8RouteFlagCheckPos : 0u) |
                                (a.strided   ? kCb8RouteFlagStrided  : 0u) |
                                ((a.write_slot_row && V.slot_row_va != 0ULL) ? kCb8RouteFlagWriteSlotRow : 0u);
        p.srfs = {a.rows, a.top_k, g.local_experts, g.cap, a.rank, a.world, rflags};
        out.route_and_patch_ops.push_back(std::move(rop));
    }

    // ---- Stage 2: Pre-Compiled Static Paired Double-Buffered Wave Loop ----
    auto make_2d_strided = [](uint64_t va, ::ge::TpcTensorDataType dt,
                              uint32_t d0, uint32_t d1, uint64_t s1_elems) noexcept {
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, d0, d1);
        if (s1_elems != 0ULL) {
            t.dim_1_stride           = static_cast<uint32_t>(s1_elems & 0xFFFFFFFFULL);
            t.dim_1_size_stride_high = static_cast<uint32_t>((s1_elems >> 32u) << 16u);
        }
        return t;
    };
    auto make_3d = [](uint64_t va, ::ge::TpcTensorDataType dt,
                      uint32_t d0, uint32_t d1, uint32_t d2, uint64_t s2_elems = 0ULL) noexcept {
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, d0, d1);
        t.dim_2_size           = d2;
        const uint64_t s2      = (s2_elems != 0ULL) ? s2_elems : (uint64_t(d0) * uint64_t(d1));
        t.dim_2_stride         = static_cast<uint32_t>(s2 & 0xFFFFFFFFULL);
        t.dim_2_size_stride_high = static_cast<uint32_t>((s2 >> 32u) << 16u);
        t.tensor_config        = (t.tensor_config & ~(7u << 16u)) | (2u << 16u);
        return t;
    };
    auto make_4d = [](uint64_t va, ::ge::TpcTensorDataType dt,
                      uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
                      uint64_t s2_elems, uint64_t s3_elems) noexcept {
        ::ge::BlockTpcTensor t = ::ge::make_tpc_tensor_2d(va, dt, d0, d1);
        t.dim_2_size             = d2;
        t.dim_2_stride           = static_cast<uint32_t>(s2_elems & 0xFFFFFFFFULL);
        t.dim_2_size_stride_high = static_cast<uint32_t>((s2_elems >> 32u) << 16u);
        t.dim_3_size             = d3;
        t.dim_3_stride           = static_cast<uint32_t>(s3_elems & 0xFFFFFFFFULL);
        t.dim_3_size_stride_high = static_cast<uint32_t>((s3_elems >> 32u) << 16u);
        t.tensor_config          = (t.tensor_config & ~(7u << 16u)) | (3u << 16u);
        return t;
    };

    const auto t_pk13   = V.w13_is_4d
                              ? make_4d(V.pk13, ::ge::kTpcDtUint8, g.hidden / 2u, g.inter, 2u, g.local_experts,
                                        V.pk13_part_stride, V.pk13_stride_elems)
                              : make_3d(V.pk13, ::ge::kTpcDtUint8, g.hidden / 2u, 2u * g.inter, g.local_experts,
                                        V.pk13_stride_elems);
    const auto t_st13   = V.w13_is_4d
                              ? make_4d(V.st13, ::ge::kTpcDtUint8, g.hidden / 32u, g.inter, 2u, g.local_experts,
                                        V.st13_part_stride, V.st13_stride_elems)
                              : make_3d(V.st13, ::ge::kTpcDtUint8, g.hidden / 32u, 2u * g.inter, g.local_experts,
                                        V.st13_stride_elems);
    const auto t_cc13   = make_2d_strided(V.cc13, ::ge::kTpcDtUint8, 2u * g.inter, g.local_experts, V.cc13_stride_elems);
    const auto t_cs13   = make_2d_strided(V.cs13, ::ge::kTpcDtFp32,  2u * g.inter, g.local_experts, V.cs13_stride_elems);
    const auto t_pk2    = make_3d(V.pk2,  ::ge::kTpcDtUint8, g.inter / 2u, g.hidden, g.local_experts, V.pk2_stride_elems);
    const auto t_st2    = make_3d(V.st2,  ::ge::kTpcDtUint8, g.inter / 32u, g.hidden, g.local_experts, V.st2_stride_elems);
    const auto t_cc2    = make_2d_strided(V.cc2,  ::ge::kTpcDtUint8, g.hidden, g.local_experts, V.cc2_stride_elems);
    const auto t_cs2    = make_2d_strided(V.cs2,  ::ge::kTpcDtFp32,  g.hidden, g.local_experts, V.cs2_stride_elems);
    const auto t_eid    = ::ge::make_tpc_tensor_2d(V.wave_eid_va,  ::ge::kTpcDtInt32, g.num_slots, 1u);
    const auto t_tok    = ::ge::make_tpc_tensor_2d(V.slot_tok_va,  ::ge::kTpcDtInt32, g.cap, g.num_slots);
    const auto t_sw     = ::ge::make_tpc_tensor_2d(V.slot_w_va,    ::ge::kTpcDtFp32,  g.cap, g.num_slots);
    const auto t_xhbm   = ::ge::make_tpc_tensor_2d(V.x_hbm_f8,     ::ge::kTpcDtUint8, g.hidden, a.rows);
    const auto t_xshbm  = ::ge::make_tpc_tensor_2d(V.xs_hbm_f32,   ::ge::kTpcDtFp32,  a.rows, 1u);
    const auto t_comm   = a.rout_store_mode
                              ? ::ge::make_tpc_tensor_2d(V.moe_rout_va,  ::ge::kTpcDtBf16, g.hidden, g.num_slots * g.cap)
                              : ::ge::make_tpc_tensor_2d(V.comm_acc_f32, ::ge::kTpcDtFp32, g.hidden, a.rows);
    const auto t_sh     = ::ge::make_tpc_tensor_2d(V.shared_out != 0ULL ? V.shared_out : S.dummy_va, ::ge::kTpcDtBf16, g.hidden, a.rows);
    const auto t_sh_cs  = ::ge::make_tpc_tensor_2d(V.shared_col_scale != 0ULL ? V.shared_col_scale : S.dummy_va, ::ge::kTpcDtFp32, g.hidden, 1u);
    const auto t_sh_rs  = ::ge::make_tpc_tensor_2d(V.shared_row_scale != 0ULL ? V.shared_row_scale : S.dummy_va, ::ge::kTpcDtFp32, a.rows, 1u);
    const auto t_mout   = ::ge::make_tpc_tensor_2d(V.moe_out_bf16 != 0ULL ? V.moe_out_bf16 : S.dummy_va, ::ge::kTpcDtBf16, g.hidden, a.rows);
    const auto t_dum    = ::ge::make_tpc_tensor_2d(S.dummy_va,     ::ge::kTpcDtFp32,  1u, 1u);

    uint32_t lim_bits = 0u;
    std::memcpy(&lim_bits, &g.swiglu_limit, sizeof(lim_bits));

    const uint32_t base_flags = (a.linear_w        ? kCb8FlagLinearW   : 0u) |
                                (a.no_nan          ? kCb8FlagNoNan     : 0u) |
                                (a.apply_q32       ? kCb8FlagApplyQ32  : 0u) |
                                (a.w_in_sw         ? kCb8FlagWInSwiglu : 0u) |
                                (a.rout_store_mode ? kCb8FlagRoutStore : 0u);
    const uint32_t cap_rows_srf = (a.rows << 16u) | (g.cap & 0xFFFFu);

    auto tpc_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << s; };
    auto mme_bit = [](uint8_t s) noexcept -> uint32_t { return 1u << (::ge::ChainSyncConfig::kNumTpcSobs + s); };

    // Explicit SOB slots per bank b in {0, 1}:
    //   TPC SOB 0..1: U(b) w13+gather ready   | MME SOB 0..1: A(b) w13 MME done
    //   TPC SOB 2..3: S1(b) 24-TPC SwiGLU done| MME SOB 2..3: B(b) w2  MME done
    //   TPC SOB 4..5: S2(b) quant+w2 ready
    auto make_tpc_op = [&](uint8_t sig_slot, uint32_t wait_mask,
                           std::vector<::ge::BlockTpcTensor> tensors,
                           std::vector<uint32_t> srfs) {
        ::ge::ChainOpSpec op{};
        op.engine_group    = ::ge::kScalGroupTpc;
        op.wait_before     = ::ge::ChainBarrierMode::kNone;
        op.flags           = ::ge::kChainOpExplicitSobSlots;
        op.signal_sob_slot = sig_slot;
        op.wait_sob_mask   = wait_mask;
        ::ge::TpcLaunchParams& p = op.tpc;
        p.kernel_text_hbm_va      = a.kernels.moe_va;
        p.code_hash               = a.kernels.moe_hash;
        p.small_vlm               = a.kernels.moe_sv;
        p.wr_rate_limit_rst_token = ::ge::kTpcDefaultWrRateLimitRstToken;
        p.rd_rate_limit_rst_token = ::ge::kTpcDefaultRdRateLimitRstToken;
        p.grid_size[0]            = 24u;
        p.box_size[0]             = 1u;
        p.tensors                 = std::move(tensors);
        p.srfs                    = std::move(srfs);
        out.wave_ops.push_back(std::move(op));
    };

    auto make_mme_op = [&](uint8_t sig_slot, uint32_t wait_mask,
                           const ::ge::MmeDescriptorTemplate* tmpl,
                           uint64_t addr_a, uint64_t addr_b, uint64_t addr_c,
                           uint32_t slot_idx, bool is_w2) {
        ::ge::ChainOpSpec op{};
        op.engine_group    = ::ge::kScalGroupMme;
        op.wait_before     = ::ge::ChainBarrierMode::kNone;
        op.flags           = ::ge::kChainOpExplicitSobSlots;
        op.signal_sob_slot = sig_slot;
        op.wait_sob_mask   = wait_mask;
        op.mme_tmpl        = tmpl;
        op.mme_addr_a      = addr_a;
        op.mme_addr_b      = addr_b;
        op.mme_addr_c      = addr_c;
        out.mme_bindings.push_back({static_cast<uint32_t>(out.wave_ops.size()), slot_idx, is_w2});
        out.wave_ops.push_back(std::move(op));
    };

    // Emit paired double-buffered wave slots: for pair (k0 = 2p, k1 = 2p + 1):
    //   U(k0) [sc=k0-2], U(k1) [sc=k1-2], A(k0), A(k1),
    //   S1(k0), S2(k0), B(k0), S1(k1), S2(k1), B(k1).
    int32_t pending_sc[2] = {-1, -1};
    bool    mme_b_done[2] = {false, false};

    for (uint32_t k0 = 0u; k0 < g.num_slots; k0 += 2u) {
        const uint32_t k1 = (k0 + 1u < g.num_slots) ? (k0 + 1u) : UINT32_MAX;

        // U(k0) on bank 0 (+ ScatterAdd of prior bank 0 if pending).
        {
            const int32_t sc = pending_sc[0];
            const uint32_t wmask = mme_b_done[0] ? mme_bit(2u) : 0u;
            make_tpc_op(
                0u, wmask,
                {t_pk13, t_st13, t_cc13,
                 ::ge::make_tpc_tensor_2d(S.w13_bank[0], ::ge::kTpcDtUint8, g.hidden, 2u * g.inter),
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 t_xhbm, t_xshbm,
                 ::ge::make_tpc_tensor_2d(S.x_tile[0],   ::ge::kTpcDtUint8, g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.xs_tile[0],  ::ge::kTpcDtFp32,  g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.out_sram[0], ::ge::kTpcDtBf16,  g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[0],::ge::kTpcDtFp32,  g.cap, 1u),
                 t_comm},
                {kCb8ModeExpandW13, static_cast<uint32_t>(-1), static_cast<uint32_t>(sc), k0,
                 cap_rows_srf, lim_bits, base_flags | kCb8FlagDoGather});
            pending_sc[0] = -1;
            mme_b_done[0] = false;
        }

        // U(k1) on bank 1 (+ ScatterAdd of prior bank 1 if pending).
        if (k1 != UINT32_MAX) {
            const int32_t sc = pending_sc[1];
            const uint32_t wmask = mme_b_done[1] ? mme_bit(3u) : 0u;
            make_tpc_op(
                1u, wmask,
                {t_pk13, t_st13, t_cc13,
                 ::ge::make_tpc_tensor_2d(S.w13_bank[1], ::ge::kTpcDtUint8, g.hidden, 2u * g.inter),
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 t_xhbm, t_xshbm,
                 ::ge::make_tpc_tensor_2d(S.x_tile[1],   ::ge::kTpcDtUint8, g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.xs_tile[1],  ::ge::kTpcDtFp32,  g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.out_sram[1], ::ge::kTpcDtBf16,  g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[1],::ge::kTpcDtFp32,  g.cap, 1u),
                 t_comm},
                {kCb8ModeExpandW13, static_cast<uint32_t>(-1), static_cast<uint32_t>(sc), k1,
                 cap_rows_srf, lim_bits, base_flags | kCb8FlagDoGather});
            pending_sc[1] = -1;
            mme_b_done[1] = false;
        }

        // A(k0) MME W13 on bank 0 (overlaps with U(k1) on bank 1!).
        make_mme_op(0u, tpc_bit(0u), a.tmpl_w13, S.x_tile[0], S.w13_bank[0], S.gu_sram[0], k0, false);

        // A(k1) MME W13 on bank 1.
        if (k1 != UINT32_MAX) {
            make_mme_op(1u, tpc_bit(1u), a.tmpl_w13, S.x_tile[1], S.w13_bank[1], S.gu_sram[1], k1, false);
        }

        // Bank 0: S1(k0) 24-TPC channel-split SwiGLU -> S2(k0) 24-TPC Quant + 12-op W2 unpack -> B(k0) MME W2.
        {
            make_tpc_op(
                2u, mme_bit(0u),
                {t_dum, t_dum, t_dum, t_dum,
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 ::ge::make_tpc_tensor_2d(S.gu_sram[0],   ::ge::kTpcDtBf16, 2u * g.inter, g.cap),
                 ::ge::make_tpc_tensor_2d(S.xs_tile[0],   ::ge::kTpcDtFp32, g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.h_sram[0],    ::ge::kTpcDtBf16, g.inter, g.cap),
                 make_3d(S.amax_sram[0], ::ge::kTpcDtFp32, 64u, g.n_ch256(), g.cap),
                 t_dum, t_dum, t_comm},
                {kCb8ModeSwigluCh, k0, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1),
                 cap_rows_srf, lim_bits, base_flags});

            make_tpc_op(
                4u, tpc_bit(2u),
                {t_pk2, t_st2, t_cc2,
                 ::ge::make_tpc_tensor_2d(S.w2_bank[0],   ::ge::kTpcDtUint8, g.inter, g.hidden),
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 ::ge::make_tpc_tensor_2d(S.act_f8[0],    ::ge::kTpcDtUint8, g.inter, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[0], ::ge::kTpcDtFp32,  g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.h_sram[0],    ::ge::kTpcDtBf16,  g.inter, g.cap),
                 make_3d(S.amax_sram[0], ::ge::kTpcDtFp32,  64u, g.n_ch256(), g.cap),
                 t_dum, t_dum, t_comm},
                {kCb8ModeQuantW2, k0, static_cast<uint32_t>(-1), k0,
                 cap_rows_srf, lim_bits, base_flags});

            make_mme_op(2u, tpc_bit(4u), a.tmpl_w2, S.act_f8[0], S.w2_bank[0], S.out_sram[0], k0, true);
            pending_sc[0] = static_cast<int32_t>(k0);
            mme_b_done[0] = true;
        }

        // Bank 1: S1(k1) -> S2(k1) -> B(k1).
        if (k1 != UINT32_MAX) {
            make_tpc_op(
                3u, mme_bit(1u),
                {t_dum, t_dum, t_dum, t_dum,
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 ::ge::make_tpc_tensor_2d(S.gu_sram[1],   ::ge::kTpcDtBf16, 2u * g.inter, g.cap),
                 ::ge::make_tpc_tensor_2d(S.xs_tile[1],   ::ge::kTpcDtFp32, g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.h_sram[1],    ::ge::kTpcDtBf16, g.inter, g.cap),
                 make_3d(S.amax_sram[1], ::ge::kTpcDtFp32, 64u, g.n_ch256(), g.cap),
                 t_dum, t_dum, t_comm},
                {kCb8ModeSwigluCh, k1, static_cast<uint32_t>(-1), static_cast<uint32_t>(-1),
                 cap_rows_srf, lim_bits, base_flags});

            make_tpc_op(
                5u, tpc_bit(3u),
                {t_pk2, t_st2, t_cc2,
                 ::ge::make_tpc_tensor_2d(S.w2_bank[1],   ::ge::kTpcDtUint8, g.inter, g.hidden),
                 t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 ::ge::make_tpc_tensor_2d(S.act_f8[1],    ::ge::kTpcDtUint8, g.inter, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[1], ::ge::kTpcDtFp32,  g.cap, 1u),
                 ::ge::make_tpc_tensor_2d(S.h_sram[1],    ::ge::kTpcDtBf16,  g.inter, g.cap),
                 make_3d(S.amax_sram[1], ::ge::kTpcDtFp32,  64u, g.n_ch256(), g.cap),
                 t_dum, t_dum, t_comm},
                {kCb8ModeQuantW2, k1, static_cast<uint32_t>(-1), k1,
                 cap_rows_srf, lim_bits, base_flags});

            make_mme_op(3u, tpc_bit(5u), a.tmpl_w2, S.act_f8[1], S.w2_bank[1], S.out_sram[1], k1, true);
            pending_sc[1] = static_cast<int32_t>(k1);
            mme_b_done[1] = true;
        }
    }

    // Drain any remaining bank 0 / bank 1 scatter.
    if (a.rout_store_mode) {
        if (pending_sc[0] >= 0) {
            make_tpc_op(
                6u, mme_bit(2u),
                {t_dum, t_dum, t_dum, t_dum, t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 t_dum, t_dum, t_dum, t_dum,
                 ::ge::make_tpc_tensor_2d(S.out_sram[0], ::ge::kTpcDtBf16, g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[0],::ge::kTpcDtFp32, g.cap, 1u),
                 t_comm},
                {kCb8ModeExpandW13, static_cast<uint32_t>(-1), static_cast<uint32_t>(pending_sc[0]),
                 static_cast<uint32_t>(-1), cap_rows_srf, lim_bits, base_flags});
        }
        if (pending_sc[1] >= 0) {
            const uint32_t w1 = mme_bit(3u) | (pending_sc[0] >= 0 ? tpc_bit(6u) : 0u);
            make_tpc_op(
                7u, w1,
                {t_dum, t_dum, t_dum, t_dum, t_eid, t_tok, t_sw, t_cs13, t_cs2,
                 t_dum, t_dum, t_dum, t_dum,
                 ::ge::make_tpc_tensor_2d(S.out_sram[1], ::ge::kTpcDtBf16, g.hidden, g.cap),
                 ::ge::make_tpc_tensor_2d(S.act_scale[1],::ge::kTpcDtFp32, g.cap, 1u),
                 t_comm},
                {kCb8ModeExpandW13, static_cast<uint32_t>(-1), static_cast<uint32_t>(pending_sc[1]),
                 static_cast<uint32_t>(-1), cap_rows_srf, lim_bits, base_flags});
        }
        return true;
    }

    int32_t epilogue_sc_slot = -1;
    uint32_t epilogue_bank   = 0u;
    uint32_t epilogue_wait   = 0u;

    if (pending_sc[0] >= 0 && pending_sc[1] >= 0) {
        make_tpc_op(
            6u, mme_bit(2u),
            {t_dum, t_dum, t_dum, t_dum, t_eid, t_tok, t_sw, t_cs13, t_cs2,
             t_dum, t_dum, t_dum, t_dum,
             ::ge::make_tpc_tensor_2d(S.out_sram[0], ::ge::kTpcDtBf16, g.hidden, g.cap),
             ::ge::make_tpc_tensor_2d(S.act_scale[0],::ge::kTpcDtFp32, g.cap, 1u),
             t_comm},
            {kCb8ModeExpandW13, static_cast<uint32_t>(-1), static_cast<uint32_t>(pending_sc[0]),
             static_cast<uint32_t>(-1), cap_rows_srf, lim_bits, base_flags});
        epilogue_sc_slot = pending_sc[1];
        epilogue_bank    = 1u;
        epilogue_wait    = mme_bit(3u) | tpc_bit(6u);
    } else if (pending_sc[0] >= 0) {
        epilogue_sc_slot = pending_sc[0];
        epilogue_bank    = 0u;
        epilogue_wait    = mme_bit(2u);
    } else if (pending_sc[1] >= 0) {
        epilogue_sc_slot = pending_sc[1];
        epilogue_bank    = 1u;
        epilogue_wait    = mme_bit(3u);
    }

    // Final Epilogue: ScatterAdd final slot + optional shared_out + F32->BF16 store to HBM moe_out.
    uint32_t epi_flags = base_flags;
    if (!a.add_shared) epi_flags |= kCb8FlagSkipShared;
    if (a.zero_acc)    epi_flags |= kCb8FlagZeroAcc;
    make_tpc_op(
        7u, epilogue_wait,
        {t_dum, t_dum, t_dum, t_dum,
         t_eid, t_tok, t_sw, t_sh_cs, t_cs2,
         t_sh, t_sh_rs, t_mout, t_dum,
         ::ge::make_tpc_tensor_2d(S.out_sram[epilogue_bank], ::ge::kTpcDtBf16, g.hidden, g.cap),
         ::ge::make_tpc_tensor_2d(S.act_scale[epilogue_bank],::ge::kTpcDtFp32, g.cap, 1u),
         t_comm},
        {kCb8ModeEpilogue, static_cast<uint32_t>(-1), static_cast<uint32_t>(epilogue_sc_slot),
         static_cast<uint32_t>(-1), cap_rows_srf, lim_bits, epi_flags});

    return true;
}

// Scans a compiled Gaudi 2 MME Static ECB image across EVERY MME engine (`e in [0, num_mme)`)
// and emits one `CompactMoeOnChipPatchRecord` per MME `MME_CTRL_LO_CMD` (0xB004) commit dword,
// bound to the owning wave `slot_idx`. Fails closed if any engine commit count mismatches.
inline bool scan_compact_b8_mme_patch_records(const std::vector<uint8_t>& mme_img,
                                              uint32_t mme_stat_chunks,
                                              uint32_t mme_eng_off_chunks,
                                              uint32_t num_mme,
                                              const std::vector<::ge::ChainOpSpec>& wave_ops,
                                              const std::vector<CompactB8MmeSlotBinding>& mme_bindings,
                                              std::vector<CompactMoeOnChipPatchRecord>& out_recs,
                                              std::string* err = nullptr) {
    out_recs.clear();
    if (mme_img.empty() || (mme_img.size() & 3u) != 0u || num_mme == 0u || num_mme > 2u) {
        if (err != nullptr) *err = "compact_b8: invalid compiled MME ECB image or num_mme";
        return false;
    }

    // Build expected wave slot index per MME activation on each engine in exact execution order.
    std::array<std::vector<uint32_t>, 2u> eng_slots;
    for (const auto& b : mme_bindings) {
        if (b.op_index >= wave_ops.size()) {
            if (err != nullptr) *err = "compact_b8: mme_binding op_index out of range";
            return false;
        }
        const auto& op = wave_ops[b.op_index];
        if (op.engine_group != ::ge::kScalGroupMme || op.mme_tmpl == nullptr) {
            if (err != nullptr) *err = "compact_b8: mme_binding does not reference an MME op";
            return false;
        }
        const auto& tmpl = *op.mme_tmpl;
        if (!tmpl.descs.empty()) {
            for (const auto& ed : tmpl.descs) {
                if (ed.engine_id < num_mme) {
                    eng_slots[ed.engine_id].push_back(b.slot_idx);
                }
            }
        } else {
            for (uint32_t e = 0u; e < num_mme; ++e) {
                eng_slots[e].push_back(b.slot_idx);
            }
        }
    }

    const size_t total_expected = eng_slots[0].size() + eng_slots[1].size();
    if (total_expected == 0u) {
        if (err != nullptr) *err = "compact_b8: zero expected MME activations";
        return false;
    }
    out_recs.reserve(total_expected);

    std::vector<arc_wave_detail::ScannedStaticSpan> spans;
    for (uint32_t e = 0u; e < num_mme; ++e) {
        if (eng_slots[e].empty()) continue;
        spans.clear();
        if (!arc_wave_detail::extract_engine_static_spans(mme_img, mme_stat_chunks, mme_eng_off_chunks,
                                                          e, spans, err)) {
            out_recs.clear();
            return false;
        }
        size_t cur_ord = 0u;
        for (const auto& sp : spans) {
            size_t p = 0u;
            while (p < sp.payload_len) {
                uint32_t qop = 0u, qlen = 0u;
                if (!arc_wave_detail::decode_qman_pkt_len(mme_img.data() + sp.payload_off + p,
                                                          sp.payload_len - p, qop, qlen)) {
                    if (err != nullptr) *err = "compact_b8: invalid QMAN packet in compiled MME ECB";
                    out_recs.clear();
                    return false;
                }
                const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                if (qop == ::ge::kQmanWreg32 && pkt_off + 8u <= mme_img.size()) {
                    const uint32_t w0  = arc_wave_detail::read_u32_le(mme_img.data() + pkt_off);
                    const uint32_t w1  = arc_wave_detail::read_u32_le(mme_img.data() + pkt_off + 4u);
                    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                    if (reg == arc_wave_detail::kRegMmeCtrlLoCmd) {
                        if (cur_ord >= eng_slots[e].size() || (pkt_off & 3u) != 0u) {
                            if (err != nullptr) *err = "compact_b8: unexpected extra MME_CTRL_LO_CMD commit";
                            out_recs.clear();
                            return false;
                        }
                        const uint32_t active_dw = w0 & ~arc_wave_detail::kMmeCommitNullBit;
                        CompactMoeOnChipPatchRecord rec{};
                        rec.slot_idx       = eng_slots[e][cur_ord];
                        rec.off_b_lo_dw    = kCb8PatchSkipOff;
                        rec.off_b_hi_dw    = kCb8PatchSkipOff;
                        rec.off_ctrl_dw    = pkt_off / 4u;
                        rec.active_ctrl_dw = active_dw;
                        rec.null_ctrl_dw   = active_dw | arc_wave_detail::kMmeCommitNullBit;
                        out_recs.push_back(rec);
                        ++cur_ord;
                    }
                }
                p += qlen;
            }
        }
        if (cur_ord != eng_slots[e].size()) {
            if (err != nullptr) {
                *err = "compact_b8: MME engine " + std::to_string(e) + " commit count mismatch (" +
                       std::to_string(cur_ord) + " vs " + std::to_string(eng_slots[e].size()) + ")";
            }
            out_recs.clear();
            return false;
        }
    }
    return true;
}

// ============================================================================
// 3. On-Device `banz_patch_mme_ecb.c` Patch Record Builder & CPU Simulator
// ============================================================================

// Builds `banz_patch_mme_ecb.c` Tensor 2 records from scanned MME `off_cmd_val` offsets.
// Leaves `off_b_lo_dw = off_b_hi_dw = 0xFFFFFFFFu` (SRAM banks are static) and patches ONLY
// `MME_CTRL_LO_CMD` (`active_ctrl_dw` vs hardware `NULL_DESC = 0x83FF`) in-place in HBM!
inline std::vector<CompactMoeOnChipPatchRecord> build_compact_b8_patch_records(
    const std::vector<CompactB8MmeSlotBinding>& bindings,
    const std::vector<uint32_t>& mme_cmd_dw_offsets,
    uint32_t active_ctrl_dw = ::ge::kMmeCommitAllMask,
    uint32_t null_ctrl_dw   = ::ge::kMmeCommitAllMask | arc_wave_detail::kMmeCommitNullBit) {
    std::vector<CompactMoeOnChipPatchRecord> recs;
    const size_t n = std::min(bindings.size(), mme_cmd_dw_offsets.size());
    recs.reserve(n);
    for (size_t i = 0u; i < n; ++i) {
        CompactMoeOnChipPatchRecord r{};
        r.slot_idx       = bindings[i].slot_idx;
        r.off_b_lo_dw    = kCb8PatchSkipOff;
        r.off_b_hi_dw    = kCb8PatchSkipOff;
        r.off_ctrl_dw    = mme_cmd_dw_offsets[i];
        r.active_ctrl_dw = active_ctrl_dw;
        r.null_ctrl_dw   = null_ctrl_dw;
        r.delta_b_lo     = 0u;
        r.delta_b_hi     = 0u;
        recs.push_back(r);
    }
    return recs;
}

// Exact CPU model of `tpc_kernels/banz_patch_mme_ecb.c` for unit testing.
inline void simulate_banz_patch_mme_ecb(const int32_t* expert_ids,
                                        uint32_t num_slots,
                                        uint32_t num_experts,
                                        const CompactMoeOnChipPatchRecord* recs,
                                        uint32_t num_patches,
                                        uint32_t* ecb_dwords,
                                        uint32_t ecb_num_dwords,
                                        const uint64_t* expert_addr_tbl = nullptr) {
    for (uint32_t p = 0u; p < num_patches; ++p) {
        const auto& r = recs[p];
        int32_t eid = -1;
        if (r.slot_idx < num_slots) eid = expert_ids[r.slot_idx];
        if (eid >= 0 && static_cast<uint32_t>(eid) < num_experts) {
            if (r.off_b_lo_dw < ecb_num_dwords && r.off_b_hi_dw < ecb_num_dwords && expert_addr_tbl != nullptr) {
                const uint64_t base  = expert_addr_tbl[static_cast<uint32_t>(eid)];
                const uint64_t delta = uint64_t(r.delta_b_lo) | (uint64_t(r.delta_b_hi) << 32u);
                const uint64_t eff   = base + delta;
                ecb_dwords[r.off_b_lo_dw] = static_cast<uint32_t>(eff & 0xFFFFFFFFULL);
                ecb_dwords[r.off_b_hi_dw] = static_cast<uint32_t>(eff >> 32u);
            }
            if (r.off_ctrl_dw < ecb_num_dwords) {
                ecb_dwords[r.off_ctrl_dw] = r.active_ctrl_dw;
            }
        } else {
            if (r.off_ctrl_dw < ecb_num_dwords) {
                ecb_dwords[r.off_ctrl_dw] = r.null_ctrl_dw;
            }
        }
    }
}

// ============================================================================
// 4. Pure-CPU Reference Models (Route Bucketing, 12-Op Unpack, 24-TPC SwiGLU)
// ============================================================================

namespace compact_b8_ref {

struct RouteCpuResult {
    std::vector<int32_t> wave_eid;
    std::vector<int32_t> wave_cnt;
    std::vector<int32_t> slot_tok; // [max_slots * cap]
    std::vector<float>   slot_w;   // [max_slots * cap]
    std::vector<int32_t> slot_row; // [rows * top_k] -> moe_rout row (cur_s * cap + pos) or -1
    int32_t              n_used       = 0;
    int32_t              total_routed = 0;
    int32_t              overflow     = 0;
};

// Exact CPU model of `banz_dsv4_compact_b8_route_i32.c`.
inline RouteCpuResult route_cpu_ref(const int32_t* topk_ids,
                                    const float*   topk_w,
                                    const int32_t* positions,
                                    uint32_t rows, uint32_t top_k, uint32_t n_local,
                                    uint32_t cap, uint32_t max_slots,
                                    uint32_t rank, uint32_t world,
                                    bool check_pos, bool strided) {
    RouteCpuResult res{};
    res.wave_eid.assign(max_slots, -1);
    res.wave_cnt.assign(max_slots, 0);
    res.slot_tok.assign(size_t(max_slots) * cap, -1);
    res.slot_w.assign(size_t(max_slots) * cap, 0.0f);
    res.slot_row.assign(size_t(rows) * top_k, -1);

    auto map_local = [&](int32_t eid) -> int32_t {
        if (eid < 0) return -1;
        int32_t l = -1;
        if (!strided) {
            l = eid - static_cast<int32_t>(rank * n_local);
        } else {
            if (static_cast<uint32_t>(eid) % world != rank) return -1;
            l = static_cast<int32_t>(static_cast<uint32_t>(eid) / world);
        }
        return (l >= 0 && static_cast<uint32_t>(l) < n_local) ? l : -1;
    };
    auto valid_w = [](float w) -> bool {
        uint32_t wu = 0u;
        std::memcpy(&wu, &w, sizeof(wu));
        return (wu - 1u) < 0x7F800000u;
    };

    std::vector<int32_t> cnt(n_local, 0), cur_slot(n_local, -1), cur_pos(n_local, 0);
    for (uint32_t r = 0u; r < rows; ++r) {
        if (check_pos && positions != nullptr && positions[r] < 0) continue;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t l = map_local(topk_ids[r * top_k + k]);
            if (l >= 0 && valid_w(topk_w[r * top_k + k])) ++cnt[static_cast<size_t>(l)];
        }
    }

    for (uint32_t l = 0u; l < n_local; ++l) {
        int32_t rem = cnt[l];
        if (rem <= 0) continue;
        cur_slot[l] = res.n_used;
        cur_pos[l]  = 0;
        while (rem > 0) {
            if (static_cast<uint32_t>(res.n_used) >= max_slots) {
                res.overflow = 1;
                break;
            }
            const int32_t take = std::min<int32_t>(rem, static_cast<int32_t>(cap));
            res.wave_eid[static_cast<size_t>(res.n_used)] = static_cast<int32_t>(l);
            res.wave_cnt[static_cast<size_t>(res.n_used)] = take;
            res.total_routed += take;
            rem -= take;
            ++res.n_used;
        }
    }

    for (uint32_t r = 0u; r < rows; ++r) {
        if (check_pos && positions != nullptr && positions[r] < 0) continue;
        for (uint32_t k = 0u; k < top_k; ++k) {
            const int32_t l = map_local(topk_ids[r * top_k + k]);
            const float   w = topk_w[r * top_k + k];
            if (l < 0 || !valid_w(w)) continue;
            const int32_t s = cur_slot[static_cast<size_t>(l)];
            if (s < 0 || s >= res.n_used) continue;
            const int32_t p = cur_pos[static_cast<size_t>(l)];
            res.slot_tok[static_cast<size_t>(s) * cap + static_cast<size_t>(p)] = static_cast<int32_t>(r);
            res.slot_w[static_cast<size_t>(s) * cap + static_cast<size_t>(p)]   = w;
            res.slot_row[size_t(r) * top_k + k] = s * static_cast<int32_t>(cap) + p;
            if (p + 1 >= static_cast<int32_t>(cap)) {
                cur_slot[static_cast<size_t>(l)] = s + 1;
                cur_pos[static_cast<size_t>(l)]  = 0;
            } else {
                cur_pos[static_cast<size_t>(l)] = p + 1;
            }
        }
    }
    return res;
}

// Exact bit-level model of 12-op linear / 15-op SWZ fast FP4->FP8_143 unpack vs safe clamped unpack.
inline uint8_t unpack_e2m1_byte(uint8_t nibble, uint8_t bs, uint8_t c_code, bool fast_no_nan) noexcept {
    static constexpr uint8_t kTopMag[8] = {0x00u, 0x60u, 0x68u, 0x6Cu, 0x70u, 0x74u, 0x78u, 0x7Cu};
    const uint8_t mag = kTopMag[nibble & 7u];
    const uint8_t sgn = (nibble & 8u) ? 0x80u : 0x00u;
    if (!fast_no_nan && bs == 255u) return 0x7Fu;
    const uint8_t diff = (c_code > bs) ? static_cast<uint8_t>(c_code - bs) : 0u;
    const uint8_t sh   = static_cast<uint8_t>(std::min<uint8_t>(diff, 16u) << 3u);
    uint8_t ms         = (mag > sh) ? static_cast<uint8_t>(mag - sh) : 0u;
    if (!fast_no_nan || c_code >= 254u) {
        if (ms > 0x77u) ms = 0x77u;
    }
    return static_cast<uint8_t>(ms | sgn);
}

// Exact CPU model comparing 24-TPC 256-chunk SwiGLU+Quant (`banz_dsv4_compact_b8_moe_f8.c`)
// against single-TPC row SwiGLU+Quant (`banz_dsv4_dec_rmw_2op_f8.c`).
inline void swiglu_quant_ch24_vs_row_ref(const float* gu_f32, // [cap, 2*I]
                                         const float* cscale, // [2*I]
                                         const float* xs,     // [cap]
                                         const float* tok_w,  // [cap]
                                         uint32_t cnt, uint32_t inter, float limit,
                                         bool w_in_sw,
                                         std::vector<float>& act_scale_1tpc,
                                         std::vector<float>& act_scale_24tpc,
                                         std::vector<float>& h_1tpc,
                                         std::vector<float>& h_24tpc) {
    auto bf16_r = [](float x) noexcept -> float {
        uint32_t u = 0u;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t ab = u & 0x7FFFFFFFu;
        if (ab >= 0x7F800000u) return 0.0f;
        const uint32_t r = (u + 0x7FFFu + ((u >> 16u) & 1u)) & 0xFFFF0000u;
        float f = 0.0f;
        std::memcpy(&f, &r, sizeof(f));
        return f;
    };
    const uint32_t n_ch256 = (inter + 255u) >> 8u;
    act_scale_1tpc.assign(cnt, 0.0f);
    act_scale_24tpc.assign(cnt, 0.0f);
    h_1tpc.assign(size_t(cnt) * inter, 0.0f);
    h_24tpc.assign(size_t(cnt) * inter, 0.0f);

    std::vector<float> amax_sram(size_t(cnt) * n_ch256, 0.0f);

    for (uint32_t m = 0u; m < cnt; ++m) {
        float row_max_1 = 0.0f;
        for (uint32_t c = 0u; c < inter; ++c) {
            float g = bf16_r((gu_f32[size_t(m) * 2u * inter + c] * cscale[c]) * xs[m]);
            float u = bf16_r((gu_f32[size_t(m) * 2u * inter + inter + c] * cscale[inter + c]) * xs[m]);
            if (limit > 0.0f) {
                if (g > limit) g = limit;
                if (u > limit) u = limit;
                if (u < -limit) u = -limit;
            }
            const float sig = 1.0f / (1.0f + std::exp(-g));
            float h = (g * sig) * u;
            if (w_in_sw) h *= tok_w[m];
            const float hb = bf16_r(h);
            h_1tpc[size_t(m) * inter + c]  = hb;
            h_24tpc[size_t(m) * inter + c] = hb;
            const float av = std::fabs(hb);
            if (av > row_max_1) row_max_1 = av;
            const uint32_t ci = c >> 8u;
            if (av > amax_sram[size_t(m) * n_ch256 + ci]) amax_sram[size_t(m) * n_ch256 + ci] = av;
        }
        act_scale_1tpc[m] = std::max(row_max_1, 1.0e-30f) / 240.0f;

        float row_max_24 = 0.0f;
        for (uint32_t ci = 0u; ci < n_ch256; ++ci) {
            row_max_24 = std::max(row_max_24, amax_sram[size_t(m) * n_ch256 + ci]);
        }
        act_scale_24tpc[m] = std::max(row_max_24, 1.0e-30f) / 240.0f;
    }
}

} // namespace compact_b8_ref

} // namespace banz::dsv41
