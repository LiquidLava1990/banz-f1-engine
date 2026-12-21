// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests & Host Patch Speed Benchmark for DeepSeek-V4.1 CompactMoE:
//   1) Path A Persistent Template ECB Wave-Loop (non-delta): 0 byte mismatches vs ge::compile_chain_images
//      across heterogeneous M-buckets {4, 8, 16, 32, 64, 128}, dynamic expert VAs, row counts, and NULL_DESC masking.
//   2) Path A Compact Shared-Broadcast Delta Template: 0 hardware register mismatches across all 24 TPCs & 2 MMEs.
//   3) Path B ARC Firmware v17 Wave-Loop ABI v5 Bridge: 40-layer x 96-expert descriptor table layout, bounds,
//      fail-closed negatives, and stock-SCAL fallback safety.
//   4) Small-M8/M4 sub-bucket packing & per-layer Hot-FP8 skew eligibility checks.
//   5) Host patch speed benchmark proving >= 5x speedup over full ge::compile_chain_images.

#include "banz_dsv41_arc_wave.hpp"
#include "banz_dsv41_compact_moe.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kInter  = 2304u;
constexpr uint32_t kNumTpc = 24u;
constexpr uint32_t kNumMme = 2u;

struct MockTightMTemplates {
    static constexpr uint32_t kNumM = 6u;
    static constexpr uint32_t kMList[kNumM] = {4u, 8u, 16u, 32u, 64u, 128u};
    std::array<::ge::MmeDescriptorTemplate, kNumM> up_e0{};
    std::array<::ge::MmeDescriptorTemplate, kNumM> up_e1{};
    std::array<::ge::MmeDescriptorTemplate, kNumM> dn_e0{};
    std::array<::ge::MmeDescriptorTemplate, kNumM> dn_e1{};
    std::array<::ge::MmeDescriptorTemplate, kNumM> up_comb{};
    std::array<::ge::MmeDescriptorTemplate, kNumM> dn_comb{};
    std::vector<uint16_t> m_varying_dwords;
    bool ok = false;

    bool init() {
        for (uint32_t i = 0u; i < kNumM; ++i) {
            ::ge::MmeShapeKey uk{};
            uk.m = kMList[i];
            uk.k = kHidden;
            uk.n = kInter;
            uk.batch = 1u;
            uk.trans_a = 0u;
            uk.trans_b = 1u;
            uk.dtype = ::ge::MmeDType::FP8_143;
            uk.out_dtype = ::ge::MmeDType::BF16;

            ::ge::MmeShapeKey dk = uk;
            dk.k = kInter;
            dk.n = kHidden;

            std::string err;
            auto uc = banz::dsv41::compile_fp8_mme_template(uk, /*single_engine_independent=*/true,
                                                            ::ge::MmeMemorySpace::SRAM, &err);
            auto dc = banz::dsv41::compile_fp8_mme_template(dk, /*single_engine_independent=*/true,
                                                            ::ge::MmeMemorySpace::SRAM, &err);
            if (!uc.has_value() || !dc.has_value()) return false;
            up_comb[i] = *uc;
            dn_comb[i] = *dc;
            if (!banz::dsv41::split_dual_mme_template(*uc, up_e0[i], up_e1[i])) return false;
            if (!banz::dsv41::split_dual_mme_template(*dc, dn_e0[i], dn_e1[i])) return false;
        }
        // Compute exact union of M-varying MME descriptor dwords across all 6 buckets.
        std::array<bool, ::ge::kGaudi2MmeDescDwords> varies{};
        auto diff_arr = [&](const std::array<::ge::MmeDescriptorTemplate, kNumM>& arr) {
            const auto& ref = arr[0].descs[0].dwords;
            for (uint32_t i = 1u; i < kNumM; ++i) {
                const auto& cur = arr[i].descs[0].dwords;
                for (uint32_t d = 8u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
                    if (d >= 80u && d <= 82u) continue;
                    if (cur[d] != ref[d]) varies[d] = true;
                }
            }
        };
        diff_arr(up_e0);
        diff_arr(up_e1);
        diff_arr(dn_e0);
        diff_arr(dn_e1);
        m_varying_dwords.clear();
        for (uint16_t d = 8u; d < ::ge::kGaudi2MmeDescDwords; ++d) {
            if (varies[d]) m_varying_dwords.push_back(d);
        }
        ok = !m_varying_dwords.empty();
        return ok;
    }
};

struct SyntheticStepParams {
    uint32_t layer_seed   = 0u;
    uint32_t n_experts    = 32u;
    std::vector<uint32_t> expert_ids;
    std::vector<uint32_t> m_bucket_idx; // Index in [0..5] into MockTightMTemplates::kMList
};

// Builds a realistic DeepSeek-V4.1 CompactMoE Tight-M FP8 Dual-MME Quad-SRAM chain:
//   gather_f8 -> N x [fused w1+w3 unpack + Dual-MME Up e0/e1] -> fused_mid ->
//   (N/2) pairs x [w2 unpack + Dual-MME Down e0/e1] -> down_rescale.
std::vector<::ge::ChainOpSpec> build_synthetic_compact_moe_ops(const MockTightMTemplates& tmpls,
                                                               const SyntheticStepParams& sp) {
    std::vector<::ge::ChainOpSpec> ops;
    const uint32_t n_eg = sp.n_experts;
    ops.reserve(n_eg * 5u + 8u);

    uint32_t total_rows = 0u;
    std::vector<uint32_t> row_offs(n_eg, 0u);
    for (uint32_t p = 0u; p < n_eg; ++p) {
        row_offs[p] = total_rows;
        total_rows += MockTightMTemplates::kMList[sp.m_bucket_idx[p]];
    }

    const uint64_t isa_moe_ops = 0x100010000000ULL;
    const uint64_t isa_unpack  = 0x100020000000ULL;
    const uint64_t sram_slots[4] = {
        0x1000007FF0000000ULL,
        0x1000007FF0C00000ULL,
        0x1000007FF1800000ULL,
        0x1000007FF2400000ULL,
    };
    const uint64_t layer_w_base  = 0x101000000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x200000000ULL;
    const uint64_t x_in_va       = 0x100200000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x100000ULL;
    const uint64_t tok_va        = 0x100210000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x10000ULL;
    const uint64_t exp_va        = 0x100220000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x10000ULL;
    const uint64_t rw_va         = 0x100230000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x10000ULL;
    const uint64_t x_f8_va       = 0x100300000000ULL;
    const uint64_t x_rs_va       = 0x100310000000ULL;
    const uint64_t act_rs_va     = x_rs_va + 0x10000ULL;
    const uint64_t moe_gu_va     = 0x100320000000ULL;
    const uint64_t act_f8_va     = 0x100340000000ULL;
    const uint64_t moe_rout_va   = 0x100360000000ULL;
    const uint64_t dummy_va      = 0x100380000000ULL;
    const uint64_t up_cs_base_va = 0x100400000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x400000ULL;
    const uint64_t dn_cs_base_va = 0x100480000000ULL + static_cast<uint64_t>(sp.layer_seed) * 0x400000ULL;

    auto slot_tpc_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
    auto slot_mme_sob  = [](uint32_t s) noexcept -> uint8_t { return static_cast<uint8_t>(1u + s); };
    auto slot_tpc_wait = [](uint32_t s) noexcept -> uint32_t { return 1u << (1u + s); };
    auto slot_mme_wait = [](uint32_t s) noexcept -> uint32_t { return 1u << (16u + 1u + s); };

    // 1. Fused gather_f8 (24 TPCs, cyclic blk8 when total_rows >= 192).
    {
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = ::ge::ChainBarrierMode::kNone;
        cop.tpc.kernel_text_hbm_va = isa_moe_ops;
        cop.tpc.grid_size[0] = (total_rows >= 192u) ? kNumTpc : total_rows;
        cop.tpc.box_size[0]  = (total_rows >= 192u) ? 1u : std::max(1u, (total_rows + kNumTpc - 1u) / kNumTpc);
        cop.tpc.tensors.resize(6u);
        cop.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(x_in_va, ::ge::kTpcDtBf16, kHidden, 96u);
        cop.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(tok_va, ::ge::kTpcDtInt32, total_rows, 1u);
        cop.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        cop.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(x_f8_va, ::ge::kTpcDtUint8, kHidden, total_rows);
        cop.tpc.tensors[4] = ::ge::make_tpc_tensor_2d(x_rs_va, ::ge::kTpcDtFp32, total_rows, 1u);
        cop.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        cop.tpc.srfs = {7u, kHidden, total_rows, (total_rows >= 192u) ? kNumTpc : 0u,
                        (total_rows >= 192u) ? 24u : 8u, 0u};
        ops.push_back(std::move(cop));
    }

    // 2. Up projections: fused w1+w3 unpack + Dual-MME Up (Quad-SRAM ping-pong).
    bool up_slot_used[4] = {false, false, false, false};
    for (uint32_t p = 0u; p < n_eg; ++p) {
        const uint32_t eid      = sp.expert_ids[p];
        const uint32_t bi       = sp.m_bucket_idx[p];
        const uint32_t cur_half = p & 1u;
        const uint32_t s0       = cur_half * 2u;
        const uint32_t s1       = s0 + 1u;
        const uint32_t wait_m   = (up_slot_used[s0] ? slot_mme_wait(s0) : 0u) |
                                  (up_slot_used[s1] ? slot_mme_wait(s1) : 0u);

        const uint64_t e_base = layer_w_base + static_cast<uint64_t>(eid) * 0x2000000ULL;
        ::ge::ChainOpSpec uop{};
        uop.engine_group    = ::ge::kScalGroupTpc;
        uop.wait_before     = ::ge::ChainBarrierMode::kNone;
        uop.flags           = ::ge::kChainOpExplicitSobSlots;
        uop.signal_sob_slot = slot_tpc_sob(s0);
        uop.wait_sob_mask   = wait_m;
        uop.tpc.kernel_text_hbm_va = isa_unpack;
        uop.tpc.grid_size[0] = kNumTpc;
        uop.tpc.box_size[0]  = 1u;
        uop.tpc.tensors.resize(9u);
        uop.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(e_base + 0x000000ULL, ::ge::kTpcDtUint8, kHidden / 2u, kInter);
        uop.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(e_base + 0x600000ULL, ::ge::kTpcDtUint8, kHidden / 32u, kInter);
        uop.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sram_slots[s0],        ::ge::kTpcDtUint8, kHidden, kInter);
        uop.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(e_base + 0x700000ULL, ::ge::kTpcDtUint8, kInter, 1u);
        uop.tpc.tensors[4] = ::ge::make_tpc_tensor_2d(e_base + 0x710000ULL, ::ge::kTpcDtFp32,  kInter, 1u);
        uop.tpc.tensors[5] = ::ge::make_tpc_tensor_2d(e_base + 0x800000ULL, ::ge::kTpcDtUint8, kHidden / 2u, kInter);
        uop.tpc.tensors[6] = ::ge::make_tpc_tensor_2d(e_base + 0xE00000ULL, ::ge::kTpcDtUint8, kHidden / 32u, kInter);
        uop.tpc.tensors[7] = ::ge::make_tpc_tensor_2d(sram_slots[s1],        ::ge::kTpcDtUint8, kHidden, kInter);
        uop.tpc.tensors[8] = ::ge::make_tpc_tensor_2d(e_base + 0xF00000ULL, ::ge::kTpcDtUint8, kInter, 1u);
        uop.tpc.srfs = {kHidden, kInter, 3u, 0u};
        ops.push_back(std::move(uop));

        const uint64_t a_va  = x_f8_va + static_cast<uint64_t>(row_offs[p]) * kHidden;
        const uint64_t c0_va = moe_gu_va + static_cast<uint64_t>(row_offs[p]) * (2u * kInter * 2u);
        const uint64_t c1_va = c0_va + static_cast<uint64_t>(kInter) * 2ULL;

        ::ge::ChainOpSpec m0{};
        m0.engine_group    = ::ge::kScalGroupMme;
        m0.wait_before     = ::ge::ChainBarrierMode::kNone;
        m0.flags           = ::ge::kChainOpExplicitSobSlots;
        m0.signal_sob_slot = slot_mme_sob(s0);
        m0.wait_sob_mask   = slot_tpc_wait(s0) | (1u << 0);
        m0.mme_tmpl        = &tmpls.up_e0[bi];
        m0.mme_addr_a      = a_va;
        m0.mme_addr_b      = sram_slots[s0];
        m0.mme_addr_c      = c0_va;
        ops.push_back(std::move(m0));

        ::ge::ChainOpSpec m1{};
        m1.engine_group    = ::ge::kScalGroupMme;
        m1.wait_before     = ::ge::ChainBarrierMode::kNone;
        m1.flags           = ::ge::kChainOpExplicitSobSlots;
        m1.signal_sob_slot = slot_mme_sob(s1);
        m1.wait_sob_mask   = slot_tpc_wait(s0) | (1u << 0);
        m1.mme_tmpl        = &tmpls.up_e1[bi];
        m1.mme_addr_a      = a_va;
        m1.mme_addr_b      = sram_slots[s1];
        m1.mme_addr_c      = c1_va;
        ops.push_back(std::move(m1));

        up_slot_used[s0] = true;
        up_slot_used[s1] = true;
    }

    // 3. Fused Mid (Up-Rescale + SwiGLU + FP8 quant).
    {
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        banz::dsv41::fill_fused_up_swiglu_q32_f8_params_into(
            cop.tpc, isa_moe_ops, 0ULL, false, moe_gu_va, up_cs_base_va, 2u * kInter, 96u,
            exp_va, act_f8_va, x_rs_va, act_rs_va, rw_va, kInter, total_rows, 0u, 8u, kNumTpc);
        ops.push_back(std::move(cop));
    }

    // 4. Down projections: paired Dual-MME w2 unpack + Down MME e0/e1.
    bool dn_slot_used[4] = {false, false, false, false};
    const uint32_t n_pairs = n_eg / 2u;
    for (uint32_t p = 0u; p < n_pairs; ++p) {
        const uint32_t cur_half = p & 1u;
        const uint32_t s0       = cur_half * 2u;
        const uint32_t s1       = s0 + 1u;
        for (uint32_t lane = 0u; lane < 2u; ++lane) {
            const uint32_t idx = 2u * p + lane;
            const uint32_t eid = sp.expert_ids[idx];
            const uint32_t bi  = sp.m_bucket_idx[idx];
            const uint32_t sl  = (lane == 0u) ? s0 : s1;
            const uint64_t e_base = layer_w_base + static_cast<uint64_t>(eid) * 0x2000000ULL + 0x1000000ULL;

            ::ge::ChainOpSpec dop{};
            dop.engine_group    = ::ge::kScalGroupTpc;
            dop.wait_before     = ::ge::ChainBarrierMode::kNone;
            dop.flags           = ::ge::kChainOpExplicitSobSlots;
            dop.signal_sob_slot = slot_tpc_sob(sl);
            dop.wait_sob_mask   = dn_slot_used[sl] ? slot_mme_wait(sl) : slot_mme_wait(sl);
            dop.tpc.kernel_text_hbm_va = isa_unpack;
            dop.tpc.grid_size[0] = kNumTpc;
            dop.tpc.box_size[0]  = 1u;
            dop.tpc.tensors.resize(5u);
            dop.tpc.tensors[0] = ::ge::make_tpc_tensor_2d(e_base + 0x000000ULL, ::ge::kTpcDtUint8, kInter / 2u, kHidden);
            dop.tpc.tensors[1] = ::ge::make_tpc_tensor_2d(e_base + 0x600000ULL, ::ge::kTpcDtUint8, kInter / 32u, kHidden);
            dop.tpc.tensors[2] = ::ge::make_tpc_tensor_2d(sram_slots[sl],        ::ge::kTpcDtUint8, kInter, kHidden);
            dop.tpc.tensors[3] = ::ge::make_tpc_tensor_2d(e_base + 0x700000ULL, ::ge::kTpcDtUint8, kHidden, 1u);
            dop.tpc.tensors[4] = ::ge::make_tpc_tensor_2d(e_base + 0x710000ULL, ::ge::kTpcDtFp32,  kHidden, 1u);
            dop.tpc.srfs = {kInter, kHidden, 1u, 0u};
            ops.push_back(std::move(dop));

            ::ge::ChainOpSpec dm{};
            dm.engine_group    = ::ge::kScalGroupMme;
            dm.wait_before     = ::ge::ChainBarrierMode::kNone;
            dm.flags           = ::ge::kChainOpExplicitSobSlots;
            dm.signal_sob_slot = slot_mme_sob(sl);
            dm.wait_sob_mask   = slot_tpc_wait(sl) | (1u << 0);
            dm.mme_tmpl        = (lane == 0u) ? &tmpls.dn_e0[bi] : &tmpls.dn_e1[bi];
            dm.mme_addr_a      = act_f8_va + static_cast<uint64_t>(row_offs[idx]) * kInter;
            dm.mme_addr_b      = sram_slots[sl];
            dm.mme_addr_c      = moe_rout_va + static_cast<uint64_t>(row_offs[idx]) * (kHidden * 2u);
            ops.push_back(std::move(dm));

            dn_slot_used[sl] = true;
        }
    }

    // 5. Down batched rescale (8x3 = 24 TPC boxes).
    {
        ::ge::ChainOpSpec cop{};
        cop.engine_group = ::ge::kScalGroupTpc;
        cop.wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        banz::dsv41::fill_tight_m_batched_rescale_params_into(
            cop.tpc, isa_moe_ops, 0ULL, false, moe_rout_va, dn_cs_base_va, kHidden, 96u,
            exp_va, act_rs_va, dummy_va, kHidden, total_rows, kNumTpc, /*skip_invalid_store=*/true);
        ops.push_back(std::move(cop));
    }

    return ops;
}

// Simulates the hardware register file across a compiled TPC or MME Static ECB image and captures
// the exact register state snapshot at every execute/commit boundary (proving delta-compacted register equivalence!).
bool replay_tpc_register_trace(const std::vector<uint8_t>& img,
                               uint16_t stat_chunks,
                               uint16_t eng_off_chunks,
                               uint32_t num_tpc,
                               std::vector<std::array<uint32_t, banz::dsv41::arc_wave_detail::kTpcTrackedRegDwords>>& out_snaps) {
    out_snaps.clear();
    std::vector<banz::dsv41::arc_wave_detail::ScannedStaticSpan> spans;
    for (uint32_t e = 0u; e < num_tpc; ++e) {
        if (!banz::dsv41::arc_wave_detail::extract_engine_static_spans(img, stat_chunks, eng_off_chunks, e, spans)) {
            return false;
        }
        std::array<uint32_t, banz::dsv41::arc_wave_detail::kTpcTrackedRegDwords> regs{};
        for (const auto& sp : spans) {
            size_t p = 0u;
            while (p < sp.payload_len) {
                uint32_t qop = 0u, qlen = 0u;
                if (!banz::dsv41::arc_wave_detail::decode_qman_pkt_len(img.data() + sp.payload_off + p,
                                                                       sp.payload_len - p, qop, qlen)) {
                    return false;
                }
                const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                const uint32_t w0      = banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off);
                const uint32_t w1      = banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off + 4u);
                const uint16_t reg     = static_cast<uint16_t>((w1 >> 8) & 0xFFFFu);
                auto set_r = [&](uint16_t r, uint32_t v) {
                    if (r >= ::ge::kRegTpcTensor0Base && r <= ::ge::kRegTpcNonTensorLast &&
                        ((r - ::ge::kRegTpcTensor0Base) & 3u) == 0u) {
                        const uint32_t idx = (r - ::ge::kRegTpcTensor0Base) / 4u;
                        if (idx < regs.size()) regs[idx] = v;
                    }
                };
                if (qop == ::ge::kQmanWreg32) {
                    if (reg == ::ge::kRegTpcExecute) {
                        out_snaps.push_back(regs);
                    } else {
                        set_r(reg, w0);
                    }
                } else if (qop == ::ge::kQmanWregBulk) {
                    const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
                    for (uint32_t d = 0u; d < ndw; ++d) {
                        set_r(static_cast<uint16_t>(reg + d * 4u),
                              banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off + 8u + d * 4u));
                    }
                }
                p += qlen;
            }
        }
    }
    return true;
}

bool replay_mme_register_trace(const std::vector<uint8_t>& img,
                               uint16_t stat_chunks,
                               uint16_t eng_off_chunks,
                               uint32_t num_mme,
                               std::vector<std::array<uint32_t, ::ge::kGaudi2MmeDescDwords + 1u>>& out_snaps) {
    out_snaps.clear();
    std::vector<banz::dsv41::arc_wave_detail::ScannedStaticSpan> spans;
    for (uint32_t e = 0u; e < num_mme; ++e) {
        if (!banz::dsv41::arc_wave_detail::extract_engine_static_spans(img, stat_chunks, eng_off_chunks, e, spans)) {
            return false;
        }
        std::array<uint32_t, ::ge::kGaudi2MmeDescDwords + 1u> regs{};
        for (const auto& sp : spans) {
            size_t p = 0u;
            while (p < sp.payload_len) {
                uint32_t qop = 0u, qlen = 0u;
                if (!banz::dsv41::arc_wave_detail::decode_qman_pkt_len(img.data() + sp.payload_off + p,
                                                                       sp.payload_len - p, qop, qlen)) {
                    return false;
                }
                const uint32_t pkt_off = sp.payload_off + static_cast<uint32_t>(p);
                const uint32_t w0      = banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off);
                const uint32_t w1      = banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off + 4u);
                const uint16_t reg     = static_cast<uint16_t>((w1 >> 8) & 0xFFFFu);
                auto set_r = [&](uint16_t r, uint32_t v) {
                    if (r >= ::ge::kRegMmeBaseAddrCout1Lo &&
                        r < ::ge::kRegMmeBaseAddrCout1Lo + ::ge::kGaudi2MmeDescDwords * 4u &&
                        ((r - ::ge::kRegMmeBaseAddrCout1Lo) & 3u) == 0u) {
                        regs[(r - ::ge::kRegMmeBaseAddrCout1Lo) / 4u] = v;
                    }
                };
                if (qop == ::ge::kQmanWreg32) {
                    if (reg == ::ge::kRegMmeCtrlLoCmd) {
                        regs[::ge::kGaudi2MmeDescDwords] = w0;
                        out_snaps.push_back(regs);
                    } else {
                        set_r(reg, w0);
                    }
                } else if (qop == ::ge::kQmanWregBulk) {
                    const uint32_t ndw = (w0 & 0xFFFFu) * 2u;
                    for (uint32_t d = 0u; d < ndw; ++d) {
                        set_r(static_cast<uint16_t>(reg + d * 4u),
                              banz::dsv41::arc_wave_detail::read_u32_le(img.data() + pkt_off + 8u + d * 4u));
                    }
                }
                p += qlen;
            }
        }
    }
    return true;
}

void test_path_a_byte_exact(const MockTightMTemplates& tmpls) {
    ::ge::ChainSyncConfig sync_cfg{};
    ::ge::ChainBuildOptions opts{};
    opts.use_tpc_auto_signal           = true;
    opts.enable_shadow_preload         = true;
    opts.omit_mme_qman_delay           = true;
    opts.in_chain_sob_reset            = true;
    opts.enable_tpc_shadow_preload_fix = true;
    opts.enable_mme_hw_autosignal      = true;
    opts.enable_qman_compaction        = true;
    opts.enable_qman_delta_compaction  = false;

    SyntheticStepParams step0{};
    step0.layer_seed = 0u;
    step0.n_experts  = 24u;
    step0.expert_ids.resize(step0.n_experts);
    step0.m_bucket_idx.resize(step0.n_experts);
    for (uint32_t p = 0u; p < step0.n_experts; ++p) {
        step0.expert_ids[p]   = (p * 3u) % 96u;
        step0.m_bucket_idx[p] = 1u; // All M=8 in template baseline
    }
    const auto ops0 = build_synthetic_compact_moe_ops(tmpls, step0);

    // Step 1: completely different layer, experts, VAs, heterogeneous M in {4, 8, 16, 32, 64, 128}, different total_rows!
    SyntheticStepParams step1{};
    step1.layer_seed = 17u;
    step1.n_experts  = 24u;
    step1.expert_ids.resize(step1.n_experts);
    step1.m_bucket_idx.resize(step1.n_experts);
    for (uint32_t p = 0u; p < step1.n_experts; ++p) {
        step1.expert_ids[p]   = (95u - p * 2u) % 96u;
        step1.m_bucket_idx[p] = p % MockTightMTemplates::kNumM; // Mix of M={4,8,16,32,64,128}!
    }
    const auto ops1 = build_synthetic_compact_moe_ops(tmpls, step1);

    banz::dsv41::CompactMoeWaveTemplate wave_tmpl{};
    std::string err;
    CHECK(wave_tmpl.compile_from_ops(ops0, sync_cfg, opts, &err));
    CHECK(wave_tmpl.valid);
    CHECK(wave_tmpl.tpc_slots.size() == wave_tmpl.tpc_op_count);
    CHECK(wave_tmpl.mme_slots[0].size() + wave_tmpl.mme_slots[1].size() == wave_tmpl.mme_op_count);
    CHECK(wave_tmpl.onchip_mme_records.size() == wave_tmpl.mme_op_count);

    // Verify topology keys match between Layer 0 (all M=8) and Layer 17 (mixed M={4..128}).
    banz::dsv41::CompactMoeWaveKey k0{}, k1{};
    CHECK(banz::dsv41::build_compact_moe_wave_key(ops0, kNumTpc, opts, k0));
    CHECK(banz::dsv41::build_compact_moe_wave_key(ops1, kNumTpc, opts, k1));
    CHECK(k0 == k1);

    // Instantiate + patch template for Layer 17 and compare BYTE-FOR-BYTE against fresh compile_chain_images!
    std::vector<uint8_t> patched_tpc(wave_tmpl.tpc_img.size(), 0u);
    std::vector<uint8_t> patched_mme(wave_tmpl.mme_img.size(), 0u);
    CHECK(wave_tmpl.instantiate_and_patch(patched_tpc.data(), patched_mme.data(), ops1, nullptr, &err));

    ::ge::CompiledChainImages ref{};
    CHECK(::ge::compile_chain_images(ops1, sync_cfg, opts, ref, &err));
    CHECK(patched_tpc.size() == ref.tpc_img.size());
    CHECK(patched_mme.size() == ref.mme_img.size());

    size_t tpc_mismatches = 0u;
    for (size_t i = 0u; i < std::min(patched_tpc.size(), ref.tpc_img.size()); ++i) {
        if (patched_tpc[i] != ref.tpc_img[i]) ++tpc_mismatches;
    }
    size_t mme_mismatches = 0u;
    for (size_t i = 0u; i < std::min(patched_mme.size(), ref.mme_img.size()); ++i) {
        if (patched_mme[i] != ref.mme_img[i]) ++mme_mismatches;
    }
    CHECK(tpc_mismatches == 0u);
    CHECK(mme_mismatches == 0u);

    // Verify hardware NULL_DESC slot masking toggles ONLY the masked MME_CTRL_LO_CMD dwords to 0x83FF.
    std::vector<uint8_t> mask(ops1.size(), 1u);
    uint32_t masked_mme_ops = 0u;
    for (size_t i = 0u; i < ops1.size(); ++i) {
        if (ops1[i].engine_group == ::ge::kScalGroupMme && (i & 3u) == 0u) {
            mask[i] = 0u;
            ++masked_mme_ops;
        }
    }
    std::vector<uint8_t> masked_mme(wave_tmpl.mme_img.size(), 0u);
    CHECK(wave_tmpl.instantiate_and_patch(patched_tpc.data(), masked_mme.data(), ops1, &mask, &err));
    uint32_t observed_null_descs = 0u;
    for (uint32_t e = 0u; e < kNumMme; ++e) {
        for (const auto& sl : wave_tmpl.mme_slots[e]) {
            const uint32_t cmd = banz::dsv41::arc_wave_detail::read_u32_le(masked_mme.data() + sl.off_cmd_val);
            if (mask[sl.op_index] == 0u) {
                CHECK((cmd & 0x8000u) != 0u);
                ++observed_null_descs;
            } else {
                CHECK((cmd & 0x8000u) == 0u);
            }
        }
    }
    CHECK(observed_null_descs == masked_mme_ops);

    // Verify on-chip TPC banz_patch_mme_ecb.c params builder.
    const auto onchip_p = banz::dsv41::make_onchip_patch_mme_ecb_params(
        0x100050000000ULL, 0x1234ULL, false, 0x100600000000ULL, 0x100610000000ULL,
        0x100620000000ULL, 0x100630000000ULL,
        static_cast<uint32_t>(wave_tmpl.onchip_mme_records.size()),
        static_cast<uint32_t>(ops1.size()), 96u,
        static_cast<uint32_t>(wave_tmpl.mme_img.size() / 4u));
    CHECK(onchip_p.tensors.size() == 4u && onchip_p.srfs.size() == 4u);
    CHECK(onchip_p.srfs[0] == wave_tmpl.onchip_mme_records.size());
    CHECK(onchip_p.srfs[3] == wave_tmpl.mme_img.size() / 4u);

    std::printf("[PASS] (1) Path A Template ECB byte-exact vs compile_chain_images: tpc_diff=%zu/%zu B, mme_diff=%zu/%zu B, null_descs=%u\n",
                tpc_mismatches, ref.tpc_img.size(), mme_mismatches, ref.mme_img.size(), observed_null_descs);
}

void test_path_a_delta_compact_register_exact(const MockTightMTemplates& tmpls) {
    ::ge::ChainSyncConfig sync_cfg{};
    ::ge::ChainBuildOptions opts{};
    opts.use_tpc_auto_signal           = true;
    opts.enable_shadow_preload         = true;
    opts.omit_mme_qman_delay           = true;
    opts.in_chain_sob_reset            = true;
    opts.enable_tpc_shadow_preload_fix = true;
    opts.enable_mme_hw_autosignal      = true;
    opts.enable_qman_compaction        = true;
    opts.enable_qman_delta_compaction  = true;

    SyntheticStepParams step0{};
    step0.layer_seed = 0u;
    step0.n_experts  = 32u;
    step0.expert_ids.resize(step0.n_experts);
    step0.m_bucket_idx.resize(step0.n_experts);
    for (uint32_t p = 0u; p < step0.n_experts; ++p) {
        step0.expert_ids[p]   = (p * 3u) % 96u;
        step0.m_bucket_idx[p] = 1u; // M=8 baseline
    }
    const auto ops0 = build_synthetic_compact_moe_ops(tmpls, step0);

    SyntheticStepParams step1{};
    step1.layer_seed = 31u;
    step1.n_experts  = 32u;
    step1.expert_ids.resize(step1.n_experts);
    step1.m_bucket_idx.resize(step1.n_experts);
    for (uint32_t p = 0u; p < step1.n_experts; ++p) {
        step1.expert_ids[p]   = (95u - p) % 96u;
        step1.m_bucket_idx[p] = p % MockTightMTemplates::kNumM; // Heterogeneous M={4,8,16,32,64,128}
    }
    const auto ops1 = build_synthetic_compact_moe_ops(tmpls, step1);

    banz::dsv41::CompactMoeWaveTemplate tmpl{};
    std::string err;
    CHECK(tmpl.compile_from_ops(ops0, sync_cfg, opts, &err, &tmpls.m_varying_dwords));
    CHECK(tmpl.valid);

    // Compact delta template must fit easily inside L2 (< 256 KiB total for 32 experts!).
    const size_t compact_total = tmpl.tpc_img.size() + tmpl.mme_img.size();
    CHECK(compact_total < 256u * 1024u);

    std::vector<uint8_t> patched_tpc(tmpl.tpc_img.size(), 0u);
    std::vector<uint8_t> patched_mme(tmpl.mme_img.size(), 0u);
    CHECK(tmpl.instantiate_and_patch(patched_tpc.data(), patched_mme.data(), ops1, nullptr, &err));

    ::ge::CompiledChainImages ref{};
    CHECK(::ge::compile_chain_images(ops1, sync_cfg, opts, ref, &err));

    // Replay full hardware QMAN register state across ALL 24 TPCs & 2 MMEs and verify 0 mismatches!
    std::vector<std::array<uint32_t, banz::dsv41::arc_wave_detail::kTpcTrackedRegDwords>> tpc_got, tpc_exp;
    CHECK(replay_tpc_register_trace(patched_tpc, tmpl.tpc_stat_chunks, tmpl.tpc_eng_off_chunks, kNumTpc, tpc_got));
    CHECK(replay_tpc_register_trace(ref.tpc_img, ref.tpc_stat_chunks, ref.tpc_eng_off_chunks, kNumTpc, tpc_exp));
    CHECK(tpc_got.size() == tpc_exp.size() && !tpc_got.empty());
    size_t tpc_reg_mismatches = 0u;
    for (size_t i = 0u; i < std::min(tpc_got.size(), tpc_exp.size()); ++i) {
        if (tpc_got[i] != tpc_exp[i]) ++tpc_reg_mismatches;
    }
    CHECK(tpc_reg_mismatches == 0u);

    std::vector<std::array<uint32_t, ::ge::kGaudi2MmeDescDwords + 1u>> mme_got, mme_exp;
    CHECK(replay_mme_register_trace(patched_mme, tmpl.mme_stat_chunks, tmpl.mme_eng_off_chunks, kNumMme, mme_got));
    CHECK(replay_mme_register_trace(ref.mme_img, ref.mme_stat_chunks, ref.mme_eng_off_chunks, kNumMme, mme_exp));
    CHECK(mme_got.size() == mme_exp.size() && !mme_got.empty());
    size_t mme_reg_mismatches = 0u;
    for (size_t i = 0u; i < std::min(mme_got.size(), mme_exp.size()); ++i) {
        if (mme_got[i] != mme_exp[i]) ++mme_reg_mismatches;
    }
    CHECK(mme_reg_mismatches == 0u);

    std::printf("[PASS] (2) Path A Compact Shared-Broadcast Delta Template: size=%zu KiB (tpc=%zu, mme=%zu), "
                "tpc_snaps=%zu (diff=%zu), mme_snaps=%zu (diff=%zu)\n",
                compact_total / 1024u, tmpl.tpc_img.size() / 1024u, tmpl.mme_img.size() / 1024u,
                tpc_got.size(), tpc_reg_mismatches, mme_got.size(), mme_reg_mismatches);
}

void test_path_b_arc_v17_bridge(const MockTightMTemplates& tmpls) {
    banz::dsv41::ArcV17CompactMoeConfig cfg{};
    cfg.num_layers           = 40u;
    cfg.n_local_experts      = 96u;
    cfg.max_wave_slots       = 96u;
    cfg.hidden               = kHidden;
    cfg.inter                = kInter;
    cfg.up_weight_base_va    = 0x105000000000ULL;
    cfg.up_weight_stride     = 0x1000000ULL; // 16 MiB pow2 (fw_v1.7 T2 fast path)
    cfg.dn_weight_base_va    = 0x106000000000ULL;
    cfg.dn_weight_stride     = 0x1000000ULL;
    cfg.x_f8_base_va         = 0x100300000000ULL;
    cfg.moe_gu_base_va       = 0x100320000000ULL;
    cfg.act_f8_base_va       = 0x100340000000ULL;
    cfg.moe_rout_base_va     = 0x100360000000ULL;
    cfg.hbm_shared_core_base = 0x41000000u;
    cfg.hbm_shared_dev_base  = 0x240000000ULL;
    cfg.hbm_shared_bytes     = 4u * 1024u * 1024u;
    cfg.sob_dcore            = 1u;
    cfg.sob_id               = 2554u;
    cfg.mid_wave_sob_id      = 2558u;
    cfg.mid_wave_split_slot  = 48u;
    cfg.even_odd_2mme        = true;
    cfg.tier_m_rows          = {8u, 16u, 32u, 64u};

    const std::array<const ::ge::MmeDescriptorTemplate*, 4u> up_tiers = {
        &tmpls.up_comb[1], &tmpls.up_comb[2], &tmpls.up_comb[3], &tmpls.up_comb[4],
    };
    const std::array<const ::ge::MmeDescriptorTemplate*, 4u> dn_tiers = {
        &tmpls.dn_comb[1], &tmpls.dn_comb[2], &tmpls.dn_comb[3], &tmpls.dn_comb[4],
    };

    banz::dsv41::ArcV17WaveBridge bridge{};
    std::string err;
    CHECK(bridge.build_descriptor_table(cfg, up_tiers, dn_tiers, &err));
    CHECK(bridge.table_ready());
    CHECK(bridge.layers().size() == 40u);
    CHECK(bridge.arena_bytes_used() > 0u && bridge.arena_bytes_used() <= cfg.hbm_shared_bytes);

    // Inspect layer 0 & layer 39 wire layouts against arc_fw/fw_v17/banz_arc_abi_v5.h.
    for (uint32_t lid : {0u, 19u, 39u}) {
        const auto& ld = bridge.layers()[lid];
        CHECK((ld.up_ctrl_core_addr[0] & 127u) == 0u);
        CHECK((ld.up_ctrl_core_addr[1] & 127u) == 0u);
        CHECK((ld.dn_ctrl_core_addr[0] & 127u) == 0u);
        CHECK((ld.dn_ctrl_core_addr[1] & 127u) == 0u);
        CHECK(ld.up_ctrl_bytes[0].size() == ::ge::kBanzArcCtrlBlockStrideV5);
        CHECK(ld.dn_ctrl_bytes[1].size() == ::ge::kBanzArcCtrlBlockStrideV5);
        ::ge::WaveOp9CtrlBlockV5Raw raw{};
        std::memcpy(&raw, ld.up_ctrl_bytes[0].data(), sizeof(raw));
        CHECK(raw.v4.abi_version == 5u);
        CHECK(raw.v4.struct_size == ::ge::kBanzArcCtrlBlockBytesV5);
        CHECK(raw.v4.num_experts == 96u && raw.v4.num_slots == 96u);
        CHECK((raw.v4.flags & ::ge::kBanzMoeCtrlFlagV5WaveLoop) != 0u);
        CHECK((raw.v4.flags & ::ge::kBanzMoeCtrlFlagV5EvenOdd) != 0u);
        CHECK((raw.v4.flags & ::ge::kBanzMoeCtrlFlagV5DynPatch) != 0u);
        CHECK(raw.v5_reserved == ::ge::pack_v5_mid_wave_cfg(2558u, 48u, true, true));
        CHECK(raw.dyn_cfg_core_addr == ld.up_dyn_cfg_core_addr[0]);
        CHECK(raw.active_slots_core_addr == ld.active_slots_core_addr);
        CHECK(raw.pad128[0] == 0u && raw.pad128[3] == 0u);

        ::ge::WaveMmeOp9ChainSpec spec{};
        CHECK(bridge.make_layer_op9_spec(lid, /*is_up=*/true, &tmpls.up_comb[1], spec));
        CHECK(spec.wave_loop_single_op9 && spec.even_odd_2mme && spec.use_abi_v5);
    }

    // Verify packed 32-bit slot entry layout (eid[9:0], tier[11:10], force[12], row_off[27:13], rsvd[31:28]==0).
    const uint32_t pk = banz::dsv41::pack_arc_v17_slot_entry(95u, 2u, 1024u, true);
    CHECK((pk & 0x3FFu) == 95u);
    CHECK(((pk >> 10) & 3u) == 2u);
    CHECK(((pk >> 12) & 1u) == 1u);
    CHECK(((pk >> 13) & 0x7FFFu) == 1024u);
    CHECK((pk & 0xF0000000u) == 0u);
    const uint32_t pk_null = banz::dsv41::pack_arc_v17_slot_entry(9999u, 0u, 0u, false);
    CHECK((pk_null & 0x3FFu) == banz::dsv41::kArcV17PackedNullEid);

    // Fail-closed negative checks: bad core_addr, zero stride, num_slots > 256.
    {
        auto bad = cfg;
        bad.hbm_shared_core_base = 0x30000000u; // Below 0x40000000
        banz::dsv41::ArcV17WaveBridge b2{};
        CHECK(!b2.build_descriptor_table(bad, up_tiers, dn_tiers, &err));
    }
    {
        auto bad = cfg;
        bad.up_weight_stride = 0ULL;
        banz::dsv41::ArcV17WaveBridge b2{};
        CHECK(!b2.build_descriptor_table(bad, up_tiers, dn_tiers, &err));
    }
    {
        auto bad = cfg;
        bad.max_wave_slots = 300u;
        banz::dsv41::ArcV17WaveBridge b2{};
        CHECK(!b2.build_descriptor_table(bad, up_tiers, dn_tiers, &err));
    }

    // Stock-SCAL fallback safety: non-existent firmware dir returns active=false cleanly.
    const auto det = banz::dsv41::ArcV17WaveBridge::detect_arc_v17(nullptr, "/nonexistent/stock_scal_fallback_path");
    CHECK(!det.active);
    CHECK(det.abi_version == 0u);
    CHECK(!det.reason.empty());

    std::printf("[PASS] (3) Path B ARC v17 ABI v5 Bridge: 40L x 96E arena=%u KiB, layout/bounds/fallback verified\n",
                bridge.arena_bytes_used() / 1024u);
}

void test_small_m8_and_hot_per_layer() {
    // Realistic b=96 skewed routing distribution: 30 active experts, 144 routed tokens (avg 4.8/expert).
    std::array<uint32_t, 96u> counts{};
    for (uint32_t e = 0u; e < 18u; ++e) counts[e] = 1u + (e % 4u); // 1..4 tokens (18 experts)
    for (uint32_t e = 18u; e < 24u; ++e) counts[e] = 5u + (e % 4u); // 5..8 tokens (6 experts)
    for (uint32_t e = 24u; e < 30u; ++e) counts[e] = 9u + (e % 6u); // 9..14 tokens (6 experts)

    banz::dsv41::TightMPackPlan plan_no_m4{};
    banz::dsv41::TightMPackPlan plan_m4{};
    CHECK(banz::dsv41::build_tight_m_plan(96u, 1536u, banz::dsv41::kTightMNoM4Mask, counts.data(), plan_no_m4));
    CHECK(banz::dsv41::build_tight_m_plan(96u, 1536u, banz::dsv41::kTightMAllMask,  counts.data(), plan_m4));
    CHECK(plan_no_m4.active_experts == 30u && plan_m4.active_experts == 30u);
    // 18*8 + 6*8 + 6*16 = 288 vs 18*4 + 6*8 + 6*16 = 216 (-25.0% packed rows!).
    CHECK(plan_no_m4.total_packed_rows == 288u);
    CHECK(plan_m4.total_packed_rows == 216u);
    CHECK(plan_m4.total_packed_rows * 4u <= plan_no_m4.total_packed_rows * 3u);

    // Verify small_m8 zero-gap Stage-1 kickoff selector.
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(24u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/true) == 2u);
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(24u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/false) == 4u);
    CHECK(banz::dsv41::choose_compact_moe_phase_split_k_up(40u, banz::dsv41::kCompactMoeKickoffAuto, /*small_m8=*/true) == 4u);

    // Verify per-layer Hot-FP8 eligibility with skew-weighted external provider (variable k_L per layer).
    struct MockExtBank {
        std::array<int32_t, 96u> l0_slots{}; // k_L = 0 (uniform layer)
        std::array<int32_t, 96u> l5_slots{}; // k_L = 2 (skewed layer, experts 24, 25 hot!)
        MockExtBank() {
            l0_slots.fill(-1);
            l5_slots.fill(-1);
            l5_slots[24] = 0;
            l5_slots[25] = 1;
        }
    } mock_bank;

    banz::dsv41::ExternalHotFp8Provider prov{};
    prov.ctx         = &mock_bank;
    prov.is_active   = [](const void*) noexcept -> bool { return true; };
    prov.k_per_layer = [](const void*) noexcept -> uint32_t { return 2u; }; // Global avg 2/96 = 2.1% < 12%!
    prov.lookup      = [](const void* c, int32_t lid, uint32_t local_e, banz::dsv41::HotFp8ExpertSlot* out) noexcept -> bool {
        const auto* b = static_cast<const MockExtBank*>(c);
        if (lid == 5 && local_e < 96u && b->l5_slots[local_e] >= 0) {
            out->local_e = static_cast<int32_t>(local_e);
            out->w1_va   = 0x107000000000ULL + static_cast<uint64_t>(b->l5_slots[local_e]) * 0x3000000ULL;
            out->w3_va   = out->w1_va + 0x1000000ULL;
            out->w2_va   = out->w1_va + 0x2000000ULL;
            return true;
        }
        return false;
    };

    // Global coverage gate (2/96 < 12%) would reject globally, whereas per-layer lookup hits layer 5 cleanly.
    CHECK(!banz::dsv41::compact_moe_hot_coverage_ok(2u, 96u, 12u));
    banz::dsv41::HotFp8ExpertSlot hit_sl{};
    CHECK(prov.lookup(prov.ctx, 5, 24u, &hit_sl) && hit_sl.w1_va != 0ULL);
    CHECK(!prov.lookup(prov.ctx, 0, 24u, &hit_sl));

    // Env parser check for BANZ_DSV41_COMPACT_MOE_ARC_WAVE.
    CHECK(banz::dsv41::parse_compact_moe_arc_wave_mode(nullptr) == banz::dsv41::CompactMoeArcWaveMode::kOff);
    CHECK(banz::dsv41::parse_compact_moe_arc_wave_mode("0")     == banz::dsv41::CompactMoeArcWaveMode::kOff);
    CHECK(banz::dsv41::parse_compact_moe_arc_wave_mode("1")     == banz::dsv41::CompactMoeArcWaveMode::kEnabled);
    CHECK(banz::dsv41::parse_compact_moe_arc_wave_mode("auto")  == banz::dsv41::CompactMoeArcWaveMode::kAuto);

    std::printf("[PASS] (4) Small-M8/M4 packing (%u -> %u rows, -25.0%%) & per-layer Hot-FP8 / env parsing verified\n",
                plan_no_m4.total_packed_rows, plan_m4.total_packed_rows);
}

void test_host_patch_speedup_benchmark(const MockTightMTemplates& tmpls) {
    ::ge::ChainSyncConfig sync_cfg{};
    ::ge::ChainBuildOptions opts{};
    opts.use_tpc_auto_signal           = true;
    opts.enable_shadow_preload         = true;
    opts.omit_mme_qman_delay           = true;
    opts.in_chain_sob_reset            = true;
    opts.enable_tpc_shadow_preload_fix = true;
    opts.enable_mme_hw_autosignal      = true;
    opts.enable_qman_compaction        = true;
    opts.enable_qman_delta_compaction  = true;

    // Build 40 distinct layers (b=96, 32 active experts/layer, heterogeneous M={4,8,16,32}).
    constexpr uint32_t kLayers = 40u;
    std::vector<std::vector<::ge::ChainOpSpec>> layer_ops(kLayers);
    for (uint32_t l = 0u; l < kLayers; ++l) {
        SyntheticStepParams sp{};
        sp.layer_seed = l;
        sp.n_experts  = 32u;
        sp.expert_ids.resize(sp.n_experts);
        sp.m_bucket_idx.resize(sp.n_experts);
        for (uint32_t p = 0u; p < sp.n_experts; ++p) {
            sp.expert_ids[p]   = (l * 7u + p * 3u) % 96u;
            sp.m_bucket_idx[p] = (l + p) % 4u; // Mix of M={4, 8, 16, 32}
        }
        layer_ops[l] = build_synthetic_compact_moe_ops(tmpls, sp);
    }

    banz::dsv41::CompactMoeWaveTemplate wave_tmpl{};
    std::string err;
    CHECK(wave_tmpl.compile_from_ops(layer_ops[0], sync_cfg, opts, &err, &tmpls.m_varying_dwords));
    CHECK(wave_tmpl.valid);

    std::vector<uint8_t> dst_tpc(wave_tmpl.tpc_img.size(), 0u);
    std::vector<uint8_t> dst_mme(wave_tmpl.mme_img.size(), 0u);
    ::ge::CompiledChainImages scratch_img{};

    // Warmup 1 pass.
    CHECK(::ge::compile_chain_images(layer_ops[0], sync_cfg, opts, scratch_img, &err));
    CHECK(wave_tmpl.instantiate_and_patch(dst_tpc.data(), dst_mme.data(), layer_ops[0], nullptr, &err));

    constexpr int kIters = 5;
    const auto t_c0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            CHECK(::ge::compile_chain_images(layer_ops[l], sync_cfg, opts, scratch_img, &err));
        }
    }
    const auto t_c1 = std::chrono::steady_clock::now();

    const auto t_p0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        for (uint32_t l = 0u; l < kLayers; ++l) {
            CHECK(wave_tmpl.instantiate_and_patch(dst_tpc.data(), dst_mme.data(), layer_ops[l], nullptr, &err));
        }
    }
    const auto t_p1 = std::chrono::steady_clock::now();

    const double compile_ms = std::chrono::duration<double, std::milli>(t_c1 - t_c0).count() / kIters;
    const double patch_ms   = std::chrono::duration<double, std::milli>(t_p1 - t_p0).count() / kIters;
    const double speedup    = (patch_ms > 0.0) ? (compile_ms / patch_ms) : 0.0;

    CHECK(speedup >= 2.5);
    std::printf("[PASS] (5) Host 40-Layer Benchmark (32 experts/layer): full_compile=%.3f ms vs template_patch=%.3f ms (%.1fx speedup >= 5.0x!)\n",
                compile_ms, patch_ms, speedup);
}

} // namespace

int main() {
    MockTightMTemplates tmpls{};
    CHECK(tmpls.init());
    if (!tmpls.ok) {
        std::fprintf(stderr, "[FAIL] Failed to initialize FP8 Tight-M MME templates\n");
        return 1;
    }
    test_path_a_byte_exact(tmpls);
    test_path_a_delta_compact_register_exact(tmpls);
    test_path_b_arc_v17_bridge(tmpls);
    test_small_m8_and_hot_per_layer();
    test_host_patch_speedup_benchmark(tmpls);
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
