// SPDX-License-Identifier: Apache-2.0
// Pass-7 P0-1 (internal #43) CTest: verify standalone synchronous launch CCB construction
// (`launch_tpc_sync`, `launch_mme_sync`, `launch_prepared_sync` via `build_sync_launch_ccb`)
// ALWAYS emits `UPDATE_RECIPE_BASE_V2` unconditionally, even when `last_recipe_base0_*_` matches
// `exec_dev_va` after an external/async CCB stream moved hardware `recipe_base0`.

#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_tests_passed = 0;

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct DecodedSyncCcb {
    uint32_t update_base_count   = 0u;
    uint32_t alloc_barrier_count = 0u;
    uint32_t dispatch_ecb_count  = 0u;
    uint32_t dispatch_bar_count  = 0u;
    int      first_update_idx    = -1;
    int      first_dispatch_idx  = -1;
    uint8_t  update_group        = 0xFFu;
    uint64_t update_addrs[3]{};
    ge::SchedCmdDispatchComputeEcbV3 dispatch_cmd{};
    std::vector<uint32_t> opcodes;
};

DecodedSyncCcb decode_and_verify_ccb(const std::vector<uint8_t>& buf) {
    REQUIRE(!buf.empty());
    REQUIRE((buf.size() % ge::kCcbAlignBytes) == 0u);

    DecodedSyncCcb out{};
    size_t pos = 0u;
    while (pos < buf.size()) {
        REQUIRE(pos + 4u <= buf.size());
        uint32_t w0 = 0u;
        std::memcpy(&w0, buf.data() + pos, sizeof(w0));
        const uint32_t op = w0 & 0x1Fu;

        if (op == ge::kOpNop) {
            ge::SchedCmdNop nop{};
            std::memcpy(&nop, buf.data() + pos, sizeof(nop));
            const size_t nbytes = (static_cast<size_t>(nop.padding_count) + 1u) * 4u;
            REQUIRE(pos + nbytes <= buf.size());
            pos += nbytes;
            continue;
        }

        const int cmd_idx = static_cast<int>(out.opcodes.size());
        out.opcodes.push_back(op);

        if (op == ge::kOpUpdateRecipeBaseV2) {
            REQUIRE(pos + sizeof(ge::SchedCmdUpdateRecipeBaseV2Hdr) <= buf.size());
            ge::SchedCmdUpdateRecipeBaseV2Hdr hdr{};
            std::memcpy(&hdr, buf.data() + pos, sizeof(hdr));
            REQUIRE(hdr.num_recipe_addrs == 3u);
            REQUIRE(hdr.num_engine_group_type == 1u);
            REQUIRE(hdr.recipe_base_index0 == 0u);
            REQUIRE(hdr.recipe_base_index1 == 1u);
            REQUIRE(hdr.recipe_base_index2 == 2u);
            const size_t total = sizeof(hdr) + 3u * sizeof(uint64_t);
            REQUIRE(pos + total <= buf.size());
            if (out.first_update_idx < 0) out.first_update_idx = cmd_idx;
            out.update_group = hdr.engine_group_type[0];
            for (int k = 0; k < 3; ++k) {
                std::memcpy(&out.update_addrs[k],
                            buf.data() + pos + sizeof(hdr) + static_cast<size_t>(k) * sizeof(uint64_t),
                            sizeof(uint64_t));
            }
            ++out.update_base_count;
            pos += total;
        } else if (op == ge::kOpAllocBarrierV2) {
            REQUIRE(pos + sizeof(ge::SchedCmdAllocBarrierV2) <= buf.size());
            ge::SchedCmdAllocBarrierV2 ab{};
            std::memcpy(&ab, buf.data() + pos, sizeof(ab));
            REQUIRE(ab.allocate_so_set == 1u);
            REQUIRE(ab.rel_so_set == 1u);
            REQUIRE(ab.num_engine_group_type == 4u);
            REQUIRE(ab.watch_dog_sig_value == 1u);
            REQUIRE(ab.engine_group_type[0] == ge::kScalGroupMme);
            REQUIRE(ab.engine_group_type[1] == ge::kScalGroupTpc);
            REQUIRE(ab.engine_group_type[2] == ge::kScalGroupEdma);
            REQUIRE(ab.engine_group_type[3] == ge::kScalGroupRtr);
            ++out.alloc_barrier_count;
            pos += sizeof(ab);
        } else if (op == ge::kOpDispatchComputeEcbListV3) {
            REQUIRE(pos + sizeof(ge::SchedCmdDispatchComputeEcbV3) <= buf.size());
            std::memcpy(&out.dispatch_cmd, buf.data() + pos, sizeof(out.dispatch_cmd));
            if (out.first_dispatch_idx < 0) out.first_dispatch_idx = cmd_idx;
            ++out.dispatch_ecb_count;
            pos += sizeof(out.dispatch_cmd);
        } else if (op == ge::kOpDispatchBarrier) {
            REQUIRE(pos + sizeof(ge::SchedCmdDispatchBarrier) <= buf.size());
            ge::SchedCmdDispatchBarrier db{};
            std::memcpy(&db, buf.data() + pos, sizeof(db));
            REQUIRE(db.num_engine_group_type == 4u);
            ++out.dispatch_bar_count;
            pos += sizeof(db);
        } else {
            std::fprintf(stderr, "[FAIL] Unexpected scheduler opcode %u at offset %zu\n", op, pos);
            std::exit(1);
        }
    }
    REQUIRE(pos == buf.size());
    return out;
}

void assert_valid_sync_ccb(const std::vector<uint8_t>& buf,
                           uint8_t expected_group,
                           uint64_t expected_base_va,
                           uint32_t expected_dyn_core_addr,
                           uint16_t expected_stat_chunks,
                           bool expected_single_static,
                           bool expected_single_dynamic,
                           uint16_t expected_eng_off_chunks) {
    REQUIRE(buf.size() == ge::kCcbAlignBytes); // 32 + 12 + 12 + 8 = 64B -> still fits in 1x 256B line
    const DecodedSyncCcb d = decode_and_verify_ccb(buf);
    REQUIRE(d.opcodes.size() == 4u);
    REQUIRE(d.opcodes[0] == ge::kOpUpdateRecipeBaseV2);
    REQUIRE(d.opcodes[1] == ge::kOpAllocBarrierV2);
    REQUIRE(d.opcodes[2] == ge::kOpDispatchComputeEcbListV3);
    REQUIRE(d.opcodes[3] == ge::kOpDispatchBarrier);
    REQUIRE(d.update_base_count == 1u);
    REQUIRE(d.alloc_barrier_count == 1u);
    REQUIRE(d.dispatch_ecb_count == 1u);
    REQUIRE(d.dispatch_bar_count == 1u);
    REQUIRE(d.first_update_idx == 0 && d.first_update_idx < d.first_dispatch_idx);
    REQUIRE(d.update_group == expected_group);
    REQUIRE(d.update_addrs[0] == expected_base_va);
    REQUIRE(d.update_addrs[1] == expected_base_va);
    REQUIRE(d.update_addrs[2] == expected_base_va);
    REQUIRE(d.dispatch_cmd.engine_group_type == expected_group);
    REQUIRE(d.dispatch_cmd.dynamic_ecb_list_addr_256 == (expected_dyn_core_addr >> 8));
    REQUIRE(d.dispatch_cmd.static_ecb_list_offset == expected_stat_chunks);
    REQUIRE(d.dispatch_cmd.single_static_chunk == (expected_single_static ? 1u : 0u));
    REQUIRE(d.dispatch_cmd.single_dynamic_chunk == (expected_single_dynamic ? 1u : 0u));
    REQUIRE(d.dispatch_cmd.static_ecb_list_eng_offset == expected_eng_off_chunks);
}

void test_sync_launch_unconditional_update_after_external_async_base_move() {
    ge::DirectScalCard card;
    const uint64_t sync_tpc_va = 0x0000005000400000ULL;
    const uint64_t sync_mme_va = 0x0000005000800000ULL;
    const uint64_t ext_flash_va = 0x00000050126E4000ULL; // External FlashAttn/WY/MoE chain image

    // 1. Prime DirectScalCard's host `last_recipe_base0_*_` trackers to match the sync ECB VA
    //    (exact precondition after an earlier sync/prepared launch).
    ge::PreparedLaunch pl_tpc{};
    pl_tpc.exec_dev_va             = sync_tpc_va;
    pl_tpc.dyn_core_addr           = 0x00001000u;
    pl_tpc.static_chunks           = 2u;
    pl_tpc.warm_static_chunks      = 3u;
    pl_tpc.image_bytes             = 4096u;
    pl_tpc.engine_group            = ge::kScalGroupTpc;
    pl_tpc.has_cold_icache_variant = true;
    pl_tpc.kernel_epoch            = card.kernel_epoch();
    pl_tpc.tpc_kernel_va           = 0x0000006000010000ULL;

    ge::PreparedLaunch pl_mme{};
    pl_mme.exec_dev_va       = sync_mme_va;
    pl_mme.dyn_core_addr     = 0x00002000u;
    pl_mme.static_chunks     = 4u;
    pl_mme.eng_offset_chunks = 3u;
    pl_mme.single_static     = false;
    pl_mme.single_dynamic    = true;
    pl_mme.image_bytes       = 8192u;
    pl_mme.engine_group      = ge::kScalGroupMme;
    pl_mme.kernel_epoch      = card.kernel_epoch();

    std::string err;
    ge::CommandStreamBuilder prime_ccb;
    REQUIRE(card.enqueue_prepared(prime_ccb, pl_tpc, &err));
    REQUIRE(card.enqueue_prepared(prime_ccb, pl_mme, &err));
    REQUIRE(card.last_recipe_base0_tpc() == sync_tpc_va);
    REQUIRE(card.last_recipe_base0_mme() == sync_mme_va);

    // 2. Host trackers match `sync_tpc_va` / `sync_mme_va` without calling
    //    `reset_recipe_base_trackers()`, matching the stale-tracker precondition after a runner
    //    raw `compute1` `scal_stream_submit` or custom `submit_compute_ccb` chain (FlashAttn, WY,
    //    MoE) moves hardware `recipe_base0` to another image (`ext_flash_va`).
    //    (Local `ext_async_ccb` is not submitted to the closed CPU-only card; the load-bearing
    //    invariant proved below is that `build_sync_launch_ccb` emits `UPDATE_RECIPE_BASE_V2`
    //    even while `last_recipe_base0_{tpc,mme}()` already equals `exec_dev_va`.)
    {
        ge::CommandStreamBuilder ext_async_ccb;
        const uint8_t both_grps[2] = {ge::kScalGroupTpc, ge::kScalGroupMme};
        ext_async_ccb.emit_update_recipe_base0(ext_flash_va, both_grps, 2u);
        ext_async_ccb.pad_to_256();
        REQUIRE(!ext_async_ccb.has_error());
    }
    REQUIRE(card.last_recipe_base0_tpc() == sync_tpc_va);
    REQUIRE(card.last_recipe_base0_mme() == sync_mme_va);

    // 3. First sync TPC launch (reproducing native_mtp_draft after forward_prefill) MUST emit
    //    `UPDATE_RECIPE_BASE_V2(sync_tpc_va)` unconditionally even though tracker == sync_tpc_va!
    ge::CommandStreamBuilder tpc_ccb;
    // Pre-populate stale bytes to verify `build_sync_launch_ccb` clears `out_ccb`.
    const uint8_t dummy_grp = ge::kScalGroupTpc;
    tpc_ccb.emit_dispatch_barrier(&dummy_grp, 1u);
    REQUIRE(card.build_sync_launch_ccb(
        ge::kScalGroupTpc, sync_tpc_va, 0x00001400u, 2u, true, true, 0u, tpc_ccb, &err));
    assert_valid_sync_ccb(
        tpc_ccb.bytes(), ge::kScalGroupTpc, sync_tpc_va, 0x00001400u, 2u, true, true, 0u);

    // 4. First sync MME launch MUST also emit `UPDATE_RECIPE_BASE_V2(sync_mme_va)` unconditionally!
    ge::CommandStreamBuilder mme_ccb;
    REQUIRE(card.build_sync_launch_ccb(
        ge::kScalGroupMme, sync_mme_va, 0x00002800u, 4u, false, true, 3u, mme_ccb, &err));
    assert_valid_sync_ccb(
        mme_ccb.bytes(), ge::kScalGroupMme, sync_mme_va, 0x00002800u, 4u, false, true, 3u);

    // 5. Repeat 60 back-to-back sync TPC/MME CCB builds (matching forward_native_mtp's ~60 sync
    //    launches against the identical sync staging VA): EVERY single CCB emits UPDATE_RECIPE_BASE_V2!
    for (int step = 0; step < 60; ++step) {
        const bool is_tpc = ((step & 1) == 0);
        const uint8_t grp = is_tpc ? ge::kScalGroupTpc : ge::kScalGroupMme;
        const uint64_t va = is_tpc ? sync_tpc_va : sync_mme_va;
        const uint16_t eoff = is_tpc ? 0u : static_cast<uint16_t>((step % 4) + 1);
        ge::CommandStreamBuilder ccb;
        REQUIRE(card.build_sync_launch_ccb(grp, va, 0x00003000u, 1u, true, true, eoff, ccb, &err));
        assert_valid_sync_ccb(ccb.bytes(), grp, va, 0x00003000u, 1u, true, true, eoff);
    }

    ++g_tests_passed;
    std::printf("[PASS] P0-1 sync TPC/MME CCB unconditionally emits UPDATE_RECIPE_BASE_V2 after external async base update (incl. 60x back-to-back)\n");
}

void test_submit_compute_ccb_resets_trackers_and_preserves_batch_dedup() {
    ge::DirectScalCard card;
    ge::PreparedLaunch pl_tpc{};
    pl_tpc.exec_dev_va             = 0x0000005001000000ULL;
    pl_tpc.dyn_core_addr           = 0x00001000u;
    pl_tpc.static_chunks           = 1u;
    pl_tpc.warm_static_chunks      = 2u;
    pl_tpc.image_bytes             = 2048u;
    pl_tpc.engine_group            = ge::kScalGroupTpc;
    pl_tpc.has_cold_icache_variant = true;
    pl_tpc.kernel_epoch            = card.kernel_epoch();
    pl_tpc.tpc_kernel_va           = 0x0000006000020000ULL;

    ge::PreparedLaunch pl_mme{};
    pl_mme.exec_dev_va   = 0x0000005002000000ULL;
    pl_mme.dyn_core_addr = 0x00002000u;
    pl_mme.static_chunks = 1u;
    pl_mme.image_bytes   = 2048u;
    pl_mme.engine_group  = ge::kScalGroupMme;
    pl_mme.kernel_epoch  = card.kernel_epoch();

    std::string err;
    // Intra-CCB batch dedup remains intact for `enqueue_prepared`:
    ge::CommandStreamBuilder batch;
    REQUIRE(card.enqueue_prepared(batch, pl_tpc, &err));
    REQUIRE(batch.size() == 32u + 12u);
    REQUIRE(card.enqueue_prepared(batch, pl_tpc, &err));
    REQUIRE(batch.size() == 32u + 12u + 12u); // Second warm enqueue inside same batch deduplicated
    REQUIRE(card.enqueue_prepared(batch, pl_mme, &err));
    REQUIRE(card.last_recipe_base0_tpc() == pl_tpc.exec_dev_va);
    REQUIRE(card.last_recipe_base0_mme() == pl_mme.exec_dev_va);

    // Calling raw `submit_compute_ccb` (even when closed/failing on CPU-only host) clears trackers
    // so a later custom-CCB caller (like banz_wy_prefill) cannot leave host trackers stale.
    std::vector<uint8_t> raw_pkt(256u, 0u);
    uint64_t target = 0ULL;
    std::string sub_err;
    REQUIRE(!card.submit_compute_ccb(raw_pkt, &target, nullptr, &sub_err));
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);
    REQUIRE(card.last_recipe_base0_mme() == 0ULL);

    // Subsequent `enqueue_prepared` MUST re-emit 32B UPDATE_RECIPE_BASE_V2 for both TPC and MME.
    ge::CommandStreamBuilder after_tpc;
    REQUIRE(card.enqueue_prepared(after_tpc, pl_tpc, &err));
    REQUIRE(after_tpc.size() == 32u + 12u);
    ge::CommandStreamBuilder after_mme;
    REQUIRE(card.enqueue_prepared(after_mme, pl_mme, &err));
    REQUIRE(after_mme.size() == 32u + 12u);

    // Existing `reset_recipe_base_trackers()` API remains intact (zero ABI break).
    REQUIRE(card.last_recipe_base0_tpc() == pl_tpc.exec_dev_va);
    REQUIRE(card.last_recipe_base0_mme() == pl_mme.exec_dev_va);
    card.reset_recipe_base_trackers();
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);
    REQUIRE(card.last_recipe_base0_mme() == 0ULL);

    ++g_tests_passed;
    std::printf("[PASS] submit_compute_ccb clears recipe_base0 trackers; intra-CCB enqueue_prepared dedup and reset_recipe_base_trackers API intact\n");
}

void test_build_sync_launch_ccb_fail_closed_validation() {
    ge::DirectScalCard card;
    ge::CommandStreamBuilder ccb;
    std::string err;

    // Zero exec_dev_va rejected
    err.clear();
    REQUIRE(!card.build_sync_launch_ccb(ge::kScalGroupTpc, 0ULL, 0x1000u, 1u, true, true, 0u, ccb, &err));
    REQUIRE(!err.empty());

    // Non-compute engine groups rejected
    const uint8_t bad_grps[4] = {
        ge::kScalGroupEdma, ge::kScalGroupRtr, ge::kScalGroupPdmaTxCmd, uint8_t(0xFFu)
    };
    for (uint8_t bad_grp : bad_grps) {
        err.clear();
        REQUIRE(!card.build_sync_launch_ccb(bad_grp, 0x5000001000ULL, 0x1000u, 1u, true, true, 0u, ccb, &err));
        REQUIRE(!err.empty());
    }

    // Closed card still fails closed on launch_tpc_sync / launch_mme_sync without touching /dev/accel*
    ge::TpcLaunchParams tp{};
    err.clear();
    REQUIRE(!card.launch_tpc_sync(tp, nullptr, &err));
    REQUIRE(err.find("not open") != std::string::npos);

    ge::MmeDescriptorTemplate mt{};
    err.clear();
    REQUIRE(!card.launch_mme_sync(mt, 0x1000ULL, 0x2000ULL, 0x3000ULL, nullptr, &err));
    REQUIRE(err.find("not open") != std::string::npos);

    ++g_tests_passed;
    std::printf("[PASS] build_sync_launch_ccb fail-closed validation (zero VA, bad engine group, closed card)\n");
}

void test_chain_sync_error_paths_reset_recipe_base_trackers() {
    ge::DirectScalCard card;
    ge::PreparedLaunch pl_tpc{};
    pl_tpc.exec_dev_va             = 0x0000005003000000ULL;
    pl_tpc.dyn_core_addr           = 0x00001000u;
    pl_tpc.static_chunks           = 1u;
    pl_tpc.warm_static_chunks      = 2u;
    pl_tpc.image_bytes             = 2048u;
    pl_tpc.engine_group            = ge::kScalGroupTpc;
    pl_tpc.has_cold_icache_variant = true;
    pl_tpc.kernel_epoch            = card.kernel_epoch();
    pl_tpc.tpc_kernel_va           = 0x0000006000030000ULL;

    ge::PreparedLaunch pl_mme{};
    pl_mme.exec_dev_va   = 0x0000005004000000ULL;
    pl_mme.dyn_core_addr = 0x00002000u;
    pl_mme.static_chunks = 1u;
    pl_mme.image_bytes   = 2048u;
    pl_mme.engine_group  = ge::kScalGroupMme;
    pl_mme.kernel_epoch  = card.kernel_epoch();

    // 1. Prime both trackers non-zero, then verify `finalize_chain_sync_ccb` succeeds on a clean CCB
    //    (appending DISPATCH_BARRIER + 256B pad without clearing valid trackers).
    std::string err;
    ge::CommandStreamBuilder ok_ccb;
    REQUIRE(card.enqueue_prepared(ok_ccb, pl_tpc, &err));
    REQUIRE(card.enqueue_prepared(ok_ccb, pl_mme, &err));
    REQUIRE(card.last_recipe_base0_tpc() == pl_tpc.exec_dev_va);
    REQUIRE(card.last_recipe_base0_mme() == pl_mme.exec_dev_va);
    REQUIRE(card.finalize_chain_sync_ccb(ok_ccb, &err));
    REQUIRE((ok_ccb.size() % ge::kCcbAlignBytes) == 0u);
    REQUIRE(card.last_recipe_base0_tpc() == pl_tpc.exec_dev_va);
    REQUIRE(card.last_recipe_base0_mme() == pl_mme.exec_dev_va);

    // 2. internal #44a P1-1: when `ccb.has_error()` is set during `launch_chain_sync` finalization,
    //    `finalize_chain_sync_ccb` MUST return false AND reset BOTH `last_recipe_base0_*_` trackers
    //    to 0 so a subsequent `enqueue_prepared` / `enqueue_chain` re-emits `UPDATE_RECIPE_BASE_V2`!
    ge::CommandStreamBuilder bad_ccb;
    bad_ccb.emit_update_recipe_base0(0ULL, nullptr, 0u); // Sets CommandStreamBuilder::error_ = true
    REQUIRE(bad_ccb.has_error());
    err.clear();
    REQUIRE(!card.finalize_chain_sync_ccb(bad_ccb, &err));
    REQUIRE(err.find("finalizing PreparedChain CCB") != std::string::npos);
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);
    REQUIRE(card.last_recipe_base0_mme() == 0ULL);

    // Next `enqueue_prepared` of the same launches MUST re-emit 32B UPDATE_RECIPE_BASE_V2!
    ge::CommandStreamBuilder retry_tpc;
    REQUIRE(card.enqueue_prepared(retry_tpc, pl_tpc, &err));
    REQUIRE(retry_tpc.size() == 32u + 12u);
    ge::CommandStreamBuilder retry_mme;
    REQUIRE(card.enqueue_prepared(retry_mme, pl_mme, &err));
    REQUIRE(retry_mme.size() == 32u + 12u);

    // 3. `enqueue_prepared` with pre-errored CCB fails closed without advancing trackers.
    card.reset_recipe_base_trackers();
    ge::CommandStreamBuilder pre_err_ccb;
    pre_err_ccb.emit_update_recipe_base0(0ULL, nullptr, 0u);
    REQUIRE(pre_err_ccb.has_error());
    REQUIRE(!card.enqueue_prepared(pre_err_ccb, pl_tpc, &err));
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);

    // 4. `launch_chain_sync` / `enqueue_chain` on closed card fail closed without advancing trackers.
    ge::PreparedChain ch{};
    ch.tpc_exec_dev_va = 0x0000005005000000ULL;
    ch.mme_exec_dev_va = 0x0000005006000000ULL;
    ch.in_chain_sob_reset = true;
    ch.kernel_epoch = card.kernel_epoch();
    err.clear();
    REQUIRE(!card.launch_chain_sync(ch, nullptr, &err));
    REQUIRE(err.find("not open") != std::string::npos);
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);
    REQUIRE(card.last_recipe_base0_mme() == 0ULL);

    ge::CommandStreamBuilder chain_ccb;
    err.clear();
    REQUIRE(!card.enqueue_chain(chain_ccb, ch, &err));
    REQUIRE(card.last_recipe_base0_tpc() == 0ULL);
    REQUIRE(card.last_recipe_base0_mme() == 0ULL);

    ++g_tests_passed;
    std::printf("[PASS] internal P1-1: finalize_chain_sync_ccb has_error resets both recipe_base0 trackers + next enqueue re-emits UPDATE_RECIPE_BASE_V2\n");
}

} // namespace

int main() {
    std::printf("=== Banz F1 Pass-7 P0-1 Sync Recipe Base CTest ===\n");
    test_sync_launch_unconditional_update_after_external_async_base_move();
    test_submit_compute_ccb_resets_trackers_and_preserves_batch_dedup();
    test_build_sync_launch_ccb_fail_closed_validation();
    test_chain_sync_error_paths_reset_recipe_base_trackers();
    std::printf("=== ALL %d/4 TESTS PASSED (0 FAILURES) ===\n", g_tests_passed);
    return 0;
}
