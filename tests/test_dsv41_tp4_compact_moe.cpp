// SPDX-License-Identifier: Apache-2.0
// CPU unit test for DeepSeek V4.1 TP4-sharded (`n_local=384, inter=576, hidden=5120`)
// CompactMoE Dual-MME, Quad-SRAM fused/pair unpack, scale-table, and Hot-Expert FP8 cache invariants.

#include "banz_dsv41_compact_moe.hpp"
#include "banz_dsv41_fp8_mme.hpp"
#include "banz/native_mme_desc.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

void check(bool cond, const std::string& msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

constexpr uint32_t kHidden     = 5120u;
constexpr uint32_t kInterTp4   = 576u;
constexpr uint32_t kInterEp4   = 2304u;
constexpr uint32_t kLocalTp4   = 384u;
constexpr uint32_t kLayers     = 40u;

void test_dual_mme_eligibility_and_compilation() {
    using namespace banz::dsv41;

    constexpr uint32_t kMs[] = {4u, 8u, 16u, 32u, 48u, 64u, 128u, 256u};
    const ::ge::MmeShapeKey base{};

    for (const uint32_t m : kMs) {
        const ::ge::MmeShapeKey uk = compact_moe_up_key(base, m, kHidden, kInterTp4);
        const ::ge::MmeShapeKey dk = compact_moe_down_key(base, m, kHidden, kInterTp4);
        const std::string tag = "M=" + std::to_string(m);

        check(dual_mme_shape_eligible(uk), tag + ": up_key(N=576, pitch=1152) is Dual-MME eligible");
        check(dual_mme_shape_eligible(dk), tag + ": dn_key(N=5120, K=576) is Dual-MME eligible");

        for (const ::ge::MmeMemorySpace mem_b : {::ge::MmeMemorySpace::SRAM, ::ge::MmeMemorySpace::HBM}) {
            const std::string mtag = tag + (mem_b == ::ge::MmeMemorySpace::SRAM ? " SRAM" : " HBM");
            std::string err;

            // Up GEMM: [M, 5120] x [5120, 576] -> [M, 576] with C row pitch 1152.
            auto up_comb = compile_fp8_mme_template(uk, /*single_engine_independent=*/true, mem_b, &err);
            check(up_comb.has_value(), mtag + " up dual compile: " + err);
            if (up_comb.has_value()) {
                ::ge::MmeDescriptorTemplate e0{}, e1{};
                check(split_dual_mme_template(*up_comb, e0, e1), mtag + " up dual split");
                check(!e0.descs.empty() && e0.descs.size() == e1.descs.size(),
                      mtag + " up dual e0/e1 descriptor symmetry");
                std::string ve0, ve1;
                check(::ge::validate_gaudi2_mme_desc(e0, &ve0, true), mtag + " up e0 validate: " + ve0);
                check(::ge::validate_gaudi2_mme_desc(e1, &ve1, true), mtag + " up e1 validate: " + ve1);
                const ::ge::DecodedMmeDesc d0 = ::ge::decode_gaudi2_mme_desc(e0.descs.front().dwords);
                const ::ge::DecodedMmeDesc d1 = ::ge::decode_gaudi2_mme_desc(e1.descs.front().dwords);
                check(e0.descs.front().engine_id == 0u && e1.descs.front().engine_id == 1u,
                      mtag + " up engine IDs 0 and 1");
                check(d0.tensor_c.valid_elements[0] == kInterTp4 && d1.tensor_c.valid_elements[0] == kInterTp4,
                      mtag + " up C valid_elements[0] == 576");
                check(d0.tensor_b.valid_elements[1] == kInterTp4 * kHidden &&
                          d1.tensor_b.valid_elements[1] == kInterTp4 * kHidden,
                      mtag + " up B valid_elements[1] == 576 * 5120");
                check(d0.tensor_c.spatial_strides[0] == static_cast<int32_t>(2u * kInterTp4) &&
                          d1.tensor_c.spatial_strides[0] == static_cast<int32_t>(2u * kInterTp4),
                      mtag + " up C row pitch == 1152");
                check(d0.conv_size_m1[0] == 1u && d1.conv_size_m1[0] == 1u,
                      mtag + " up Wide4x1 single-engine uses 2 N-steps (512 + 64 tail)");
            }

            // Down GEMM: [M, 576] x [576, 5120] -> [M, 5120].
            err.clear();
            auto dn_comb = compile_fp8_mme_template(dk, /*single_engine_independent=*/true, mem_b, &err);
            check(dn_comb.has_value(), mtag + " down dual compile: " + err);
            if (dn_comb.has_value()) {
                ::ge::MmeDescriptorTemplate e0{}, e1{};
                check(split_dual_mme_template(*dn_comb, e0, e1), mtag + " down dual split");
                check(!e0.descs.empty() && e0.descs.size() == e1.descs.size(),
                      mtag + " down dual e0/e1 descriptor symmetry");
                std::string ve0, ve1;
                check(::ge::validate_gaudi2_mme_desc(e0, &ve0, true), mtag + " down e0 validate: " + ve0);
                check(::ge::validate_gaudi2_mme_desc(e1, &ve1, true), mtag + " down e1 validate: " + ve1);
                const ::ge::DecodedMmeDesc d0 = ::ge::decode_gaudi2_mme_desc(e0.descs.front().dwords);
                check(d0.tensor_b.valid_elements[0] == kInterTp4 && d0.tensor_c.valid_elements[0] == kHidden,
                      mtag + " down B K=576 and C N=5120");
            }
        }
    }

    // Fail-closed checks on ineligible shapes.
    ::ge::MmeShapeKey bad = compact_moe_up_key(base, 16u, kHidden, kInterTp4);
    bad.batch = 2u;
    check(!dual_mme_shape_eligible(bad), "batch > 1 rejected");
    bad.batch = 1u;
    bad.n = 0u;
    check(!dual_mme_shape_eligible(bad), "N=0 rejected");
    bad.n = 32u;
    check(!dual_mme_shape_eligible(bad), "N=32 (<64) rejected");
    bad.n = 577u;
    check(!dual_mme_shape_eligible(bad), "N=577 (not multiple of 64) rejected");

    // EP4 remains eligible.
    const ::ge::MmeShapeKey ep_uk = compact_moe_up_key(base, 16u, kHidden, kInterEp4);
    check(dual_mme_shape_eligible(ep_uk), "EP4 N=2304 remains eligible");
}

void test_sram_quad_and_unpack_geometry() {
    using namespace banz::dsv41;

    const uint64_t fp8_tile_bytes = detail::align_up_256(uint64_t(kHidden) * uint64_t(kInterTp4));
    check(fp8_tile_bytes == uint64_t(kHidden) * uint64_t(kInterTp4),
          "5120 * 576 = 2,949,120 B is exact 256B aligned (no padding gap for pair_up)");
    check((fp8_tile_bytes % 256ULL) == 0ULL && fp8_tile_bytes == 2949120ULL,
          "up/down FP8 tile size == 2.8125 MiB");
    check((8ULL * kInterTp4 * 2ULL) % 256ULL == 0ULL, "8 * 576 * 2 B = 9,216 B is 256B aligned");
    check(4ULL * fp8_tile_bytes == 11796480ULL, "4-slot Quad-SRAM fits in 11.25 MiB");

    // Mode-3 fused w1+w3 unpack (single expert, K=5120, N=576).
    const ::ge::TpcLaunchParams fused_w13 = make_fp8_unpack_sram_dual_w13_params(
        0x1000ULL, 0x2000ULL, true,
        0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
        0x60000ULL, 0x70000ULL, 0x80000ULL, 0x90000ULL,
        kHidden, kInterTp4);
    check(fused_w13.tensors.size() == 9u && fused_w13.srfs.size() == 3u &&
              fused_w13.srfs[0] == 20u && fused_w13.srfs[1] == kInterTp4 && fused_w13.srfs[2] == 3u &&
              fused_w13.grid_size[0] == 20u && fused_w13.grid_size[1] == 2u * kInterTp4 &&
              fused_w13.box_size[0] == 20u && fused_w13.box_size[1] == 48u,
          "fused w1+w3 unpack splits 1152 cols cleanly across 24 TPCs (48 cols/TPC, 12+12)");

    // Mode-3 2-expert pair_up unpack (K=5120, N=2*576=1152 per expert).
    const ::ge::TpcLaunchParams pair_up = make_fp8_unpack_sram_dual_w13_params(
        0x1000ULL, 0x2000ULL, true,
        0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
        0x60000ULL, 0x70000ULL, 0x80000ULL, 0x90000ULL,
        kHidden, 2u * kInterTp4);
    check(pair_up.tensors.size() == 9u && pair_up.srfs[0] == 20u && pair_up.srfs[1] == 2u * kInterTp4 &&
              pair_up.grid_size[0] == 20u && pair_up.grid_size[1] == 4u * kInterTp4 &&
              pair_up.box_size[0] == 20u && pair_up.box_size[1] == 96u,
          "2-expert pair_up unpack splits 2304 cols cleanly across 24 TPCs (96 cols/TPC, 12+12)");

    // Mode-3 2-expert pair_dn unpack (K=576 with 64-elem tail, N=5120).
    const ::ge::TpcLaunchParams pair_dn = make_fp8_unpack_sram_dual_w13_params(
        0x1000ULL, 0x2000ULL, true,
        0x10000ULL, 0x20000ULL, 0x30000ULL, 0x40000ULL, 0x50000ULL,
        0x60000ULL, 0x70000ULL, 0x80000ULL, 0x90000ULL,
        kInterTp4, kHidden);
    check(pair_dn.tensors.size() == 9u && pair_dn.srfs[0] == 2u && pair_dn.srfs[1] == kHidden &&
              pair_dn.srfs[2] == 3u &&
              pair_dn.tensors[0].dim_0_size == 288u && pair_dn.tensors[1].dim_0_size == 18u &&
              pair_dn.tensors[2].dim_0_size == kInterTp4 &&
              pair_dn.tensors[5].dim_0_size == 288u && pair_dn.tensors[6].dim_0_size == 18u &&
              pair_dn.tensors[7].dim_0_size == kInterTp4,
          "2-expert pair_dn unpack encodes K=576 tail64 (dim0=288=2*128+32, scales=18) on both matrices");

    // MoeChanScaleTable geometry for TP4 (384 local experts, inter=576).
    MoeChanScaleTable tbl{};
    tbl.set_geometry(kLocalTp4, kHidden, kInterTp4, kLayers);
    tbl.code_base_va  = 0x100000000ULL;
    tbl.scale_base_va = 0x200000000ULL;
    tbl.layer_slot[0] = 0;
    tbl.ready         = true;
    check(tbl.w_up_code_stride == kInterTp4 && tbl.w2_k_blocks == 18u &&
              (tbl.up_scale_stride % 256ULL) == 0ULL && tbl.up_scale_stride == 4608ULL &&
              (tbl.dn_scale_stride % 256ULL) == 0ULL && tbl.dn_scale_stride == 20480ULL,
          "MoeChanScaleTable TP4 strides match inter=576 with contiguous w1/w3 c_code");
    for (const uint32_t e : {0u, 1u, 191u, 383u}) {
        check(tbl.w3_code_va(0, e) == tbl.w1_code_va(0, e) + kInterTp4,
              "w3_code_va immediately follows w1_code_va (required by pair_up)");
    }

    // Mode 6 vs Mode 2 alignment gates: Mode 6 stays fail-closed for inter=576, Mode 2 stays open.
    check((kInterTp4 & 255u) != 0u, "inter=576 stays gated OFF for Mode-6 fused_mid/RMW3OP (requires width%256==0)");
    check(((2u * kInterTp4) & 127u) == 0u, "2*inter=1152 satisfies Mode-2 batched rescale (n_dim%128==0)");
}

void test_hot_fp8_cache_tp4() {
    using namespace banz::dsv41;

    const uint64_t mat_bytes = detail::align_up_256(uint64_t(kHidden) * uint64_t(kInterTp4));
    const uint64_t exp_bytes = mat_bytes * 3ULL;
    check(exp_bytes == 8847360ULL, "TP4 hot_fp8 expert footprint == 8.4375 MiB (3 * 5120 * 576)");

    // Top-K replacement selection across 384 local experts (k=64).
    constexpr uint32_t kSlots = 64u;
    std::vector<uint64_t> counts(kLocalTp4, 1ULL);
    for (uint32_t i = 0u; i < kSlots; ++i) {
        counts[kLocalTp4 - 1u - i] = 1000ULL + uint64_t(i);
    }
    std::vector<HotFp8ExpertSlot> slots(kSlots);
    std::vector<std::pair<uint32_t, uint32_t>> updates;
    select_hot_fp8_replacements(kLocalTp4, kSlots, counts.data(), slots, /*force_fill_empty=*/false, updates);
    check(updates.size() == kSlots, "select_hot_fp8_replacements fills all 64 slots on n_local=384");
    for (const auto& [sidx, eid] : updates) {
        check(sidx < kSlots && eid >= kLocalTp4 - kSlots && eid < kLocalTp4,
              "selected hot expert IDs are in the top-64 of 384");
        slots[sidx].local_e = static_cast<int32_t>(eid);
    }

    // Hysteresis: a candidate with 1.1x traffic does not evict; 1.5x traffic does.
    counts[0] = 1100ULL;
    select_hot_fp8_replacements(kLocalTp4, kSlots, counts.data(), slots, false, updates);
    check(updates.empty(), "1.1x count stays below 1.25x hysteresis threshold");
    counts[0] = 1500ULL;
    select_hot_fp8_replacements(kLocalTp4, kSlots, counts.data(), slots, false, updates);
    check(updates.size() == 1u && updates[0].second == 0u,
          "1.5x count cleanly evicts coldest slot on n_local=384");

    // Coverage helper for auto cap: 64/384 == 16.67% >= 12% default min_pct.
    check(compact_moe_hot_coverage_ok(64u, kLocalTp4, kCompactMoeHotDefaultMinPct),
          "64/384 (16.7%) passes default 12% coverage gate");
    check(!compact_moe_hot_coverage_ok(16u, kLocalTp4, kCompactMoeHotDefaultMinPct),
          "16/384 (4.2%) would have failed default 12% gate without proportional k_max");
}

} // namespace

int main() {
    test_dual_mme_eligibility_and_compilation();
    test_sram_quad_and_unpack_geometry();
    test_hot_fp8_cache_tp4();

    if (g_fails != 0) {
        std::fprintf(stderr, "test_dsv41_tp4_compact_moe: %d/%d checks FAILED\n", g_fails, g_checks);
        return 1;
    }
    std::printf("test_dsv41_tp4_compact_moe: ALL %d checks PASSED\n", g_checks);
    return 0;
}
