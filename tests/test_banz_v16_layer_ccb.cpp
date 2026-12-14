// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for Wave-27 `build_inchain_layer_ccb` (whole-layer compute prefix +
// Scheduler-ARC compute-completion fence strictly ahead of first RoCEv2 doorbell).

#include "banz_glm53_p3_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

banz::inchain_roce::InChainAllReduceStepPlan make_plan() {
    banz::inchain_roce::InChainAllReduceStepPlan p{};
    p.valid          = true;
    p.world_size     = 4u;
    p.calls_per_step = 2u;
    p.fence_id       = 3u;
    p.per_call_doorbell_qman.resize(2u);
    p.per_call_wait_qman.resize(2u);
    p.per_call_reset_qman.resize(2u);
    p.reduction_bindings.resize(2u);

    // Construct one valid 2x16B doorbell pair (dw0 + dw1 at +4) inside Gaudi 2 DB FIFO LBW range.
    const uint64_t db_addr = banz::inchain_roce::kG2Nic0Umr0Doorbell0Base;
    ge::QmanPacketMsgLong db0{};
    db0.opcode = ge::kQmanMsgLong;
    db0.addr   = db_addr;
    db0.value  = 0x11223344u;
    ge::QmanPacketMsgLong db1{};
    db1.opcode = ge::kQmanMsgLong;
    db1.addr   = db_addr + 4ULL;
    db1.value  = 0x55667788u;

    // Construct valid receive wait stream (MON_ARM + FENCE).
    ge::QmanPacketMsgLong arm{};
    arm.opcode = ge::kQmanMsgLong;
    arm.addr   = banz::inchain_roce::kG2CfgBase + 0x100000ULL;
    arm.value  = 0x00010001u;
    ge::QmanPacketFence fnc{};
    fnc.opcode     = ge::kQmanFence;
    fnc.id         = 3u;
    fnc.target_val = 1u;

    for (uint32_t c = 0u; c < 2u; ++c) {
        p.per_call_doorbell_qman[c].resize(32u);
        std::memcpy(p.per_call_doorbell_qman[c].data(), &db0, 16u);
        std::memcpy(p.per_call_doorbell_qman[c].data() + 16u, &db1, 16u);

        p.per_call_wait_qman[c].resize(sizeof(arm) + sizeof(fnc));
        std::memcpy(p.per_call_wait_qman[c].data(), &arm, sizeof(arm));
        std::memcpy(p.per_call_wait_qman[c].data() + sizeof(arm), &fnc, sizeof(fnc));
    }
    return p;
}

ge::PreparedChain make_valid_chain() {
    ge::PreparedChain ch{};
    ch.in_chain_sob_reset = true;
    ch.op_count           = 2u;
    ch.tpc_op_count       = 1u;
    ch.mme_op_count       = 1u;
    ch.tpc_exec_dev_va    = 0x200010000ULL;
    ch.tpc_dyn_core_addr  = 0x41000000u;
    ch.tpc_stat_chunks    = 1u;
    ch.tpc_image_bytes    = 512u;
    ch.mme_exec_dev_va    = 0x200020000ULL;
    ch.mme_dyn_core_addr  = 0x41001000u;
    ch.mme_stat_chunks    = 1u;
    ch.mme_image_bytes    = 512u;
    return ch;
}

} // namespace

int main() {
    const auto plan = make_plan();
    const auto ch   = make_valid_chain();
    const uint64_t cmp_arm = banz::inchain_roce::kG2CfgBase + 0x100040ULL;

    // 1. Whole-layer CCB with compute prefix succeeds and sets has_compute_prefix=true.
    {
        std::vector<uint8_t> ccb;
        banz_glm53_p3::InChainRoceSpliceMetrics m{};
        std::string err;
        const bool ok = banz_glm53_p3::build_inchain_layer_ccb(
            &ch, cmp_arm, 0x00020001u, /*compute_fence_id=*/62u, /*compute_fence_target=*/1u,
            plan, 0u, /*cg_index=*/0u, /*cmd_align=*/256u, /*barrier_target=*/2u,
            /*use_two_groups=*/true, /*reduce_launch=*/nullptr, ccb, &m, &err);
        CHECK(ok);
        CHECK(err.empty());
        CHECK(!ccb.empty() && (ccb.size() % 256u) == 0u);
        CHECK(m.has_compute_prefix);
        CHECK(m.has_receive_fence_wait);
        CHECK(m.wait_lbw_writes == 2u);
        CHECK(m.db_lbw_writes == 2u);
    }

    // 2. Null compute_chain delegates cleanly to standalone spliced CCB (has_compute_prefix=false).
    {
        std::vector<uint8_t> ccb;
        banz_glm53_p3::InChainRoceSpliceMetrics m{};
        std::string err;
        const bool ok = banz_glm53_p3::build_inchain_layer_ccb(
            nullptr, 0ULL, 0u, 0u, 0u,
            plan, 0u, 0u, 256u, 2u, true, nullptr, ccb, &m, &err);
        CHECK(ok);
        CHECK(!m.has_compute_prefix);
        CHECK(m.wait_lbw_writes == 1u);
    }

    // 3. Fail-closed rejections: invalid chain, missing in_chain_sob_reset, bad CFG addr, 0 target.
    {
        std::vector<uint8_t> ccb;
        std::string err;
        auto bad_ch = ch;
        bad_ch.in_chain_sob_reset = false;
        CHECK(!banz_glm53_p3::build_inchain_layer_ccb(
            &bad_ch, cmp_arm, 1u, 62u, 1u, plan, 0u, 0u, 256u, 2u, true, nullptr, ccb, nullptr, &err));
        CHECK(!err.empty());

        err.clear();
        CHECK(!banz_glm53_p3::build_inchain_layer_ccb(
            &ch, 0x1000ULL /*out of CFG range*/, 1u, 62u, 1u, plan, 0u, 0u, 256u, 2u, true, nullptr, ccb, nullptr, &err));
        CHECK(!err.empty());

        err.clear();
        CHECK(!banz_glm53_p3::build_inchain_layer_ccb(
            &ch, cmp_arm, 1u, 62u, 0u /*zero target*/, plan, 0u, 0u, 256u, 2u, true, nullptr, ccb, nullptr, &err));
        CHECK(!err.empty());
    }

    std::printf("[TEST_BANZ_V16_LAYER_CCB] PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
