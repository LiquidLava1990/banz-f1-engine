// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: DirectRoceNic Host-Path Optimization Tests & Safe Isolated
// 3-Probe Hardware Validation Harness for Gaudi 2 QMAN/ARC RoCEv2 Doorbells.
//
// Modes:
//   1. Default (no arguments, CPU-only CTest, ACCEL_CNT=0):
//      Never touches /dev/accel* or /dev/infiniband/uverbs*.
//      - Verifies DirectRoceNic host-side optimizations:
//          * ring_doorbell_batch (single _mm_sfence burst, dup-NIC credit check, timeout)
//          * poll_cq_spin / poll_cq_spin_checked / drain_cq_nonblocking batched *ci_reg
//            flush with release fence (on success, mid-loop >N/2, timeout, & mismatch)
//          * poll_cq_batch_spin / poll_cq_batch_spin_checked round-robin non-HoL polling
//          * det_chunk_direct_mesh 2-barrier count & scatter-gather 3-barrier count
//          * AtomicSpinBarrier lazy deadline timeout semantics
//          * Synthetic TP4 90-AR/token microbenchmark (single vs batched host path)
//      - Dry-runs QMAN/ARC RoCEv2 doorbell 3-probe builders & fail-closed guards:
//          * kQmanDoorbellSiliconValidated == false & kTouchesNetworkEdma0 == false
//          * Hard Node B refusal (modules 0..3, scale-out NICs, cross-node links)
//          * ARC SchedCmdLbwWrite (256B CCB) & TPC0 QMAN MSG_LONG (23/24-TPC ECB) builders
//          * Probe 1/2/3 plans, 64-entry wraparound, +1 HW CI lag credit guard (62 ok, 63 fail)
//          * Triple-gate CLI safety refusal checks
//
//   2. Explicit Opt-In Live Node A 2-Card Silicon Probe (NEVER run by CTest!):
//      Requires ALL THREE safety gates simultaneously:
//        (1) --live-node-a-probe
//        (2) --i-accept-reset-risk
//        (3) env BANZ_ENABLE_UNVALIDATED_QMAN_DB_PROBE=1
//      Strictly restricted to Node A modules {4, 5, 6, 7} (hard-refuses 0..3 even if
//      BANZ_ALLOW_NODE_B=1 is set). Runs with bounded timeout (default 250 ms, max 2000 ms):
//        - Probe 0: Control baseline (host MMIO ring_doorbell 64B plain RDMA WRITE)
//        - Probe 1: LBW range-register permissions / zero RAZWI-DECERR fault
//        - Probe 2: Strict 2x32-bit write ordering equivalence + p50/p99 latency
//        - Probe 3: Static credit invariant + 64-entry wraparound without mid-wave CI poll
//
// Clean-room Apache-2.0. Never touches network_edma_0 or live Node B.

#include "banz/direct_roce_nic.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz_qman_roce_doorbell.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace {

int g_passed = 0;

#define REQUIRE(cond)                                                                      \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond);\
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct ProbeCliConfig {
    bool     live_probe          = false;
    bool     accept_reset_risk   = false;
    bool     use_qman_msg_long   = false; // false = compute0 ARC LBW_WRITE, true = TPC0 MSG_LONG
    bool     full_credit_wave    = false; // false = 32 entries, true = full usable_credits (62)
    uint32_t mod_a               = 4u;    // Default to Node A Card 4 <-> Card 5 first for safety
    uint32_t mod_b               = 5u;
    uint32_t links               = 1u;    // 1 or 3
    uint32_t probe2_iters        = 32u;
    double   timeout_ms          = 250.0;
};

bool check_live_safety_gates(const ProbeCliConfig& cfg,
                             const char* env_flag,
                             std::string& reason) {
    if (!cfg.live_probe) {
        reason = "missing --live-node-a-probe";
        return false;
    }
    if (!cfg.accept_reset_risk) {
        reason = "missing --i-accept-reset-risk confirmation flag";
        return false;
    }
    if (!env_flag || std::strcmp(env_flag, "1") != 0) {
        reason = "missing env BANZ_ENABLE_UNVALIDATED_QMAN_DB_PROBE=1";
        return false;
    }
    // Hard Node A only check: intentionally ignores BANZ_ALLOW_NODE_B so Node B can NEVER run!
    if (!banz::qman_roce::is_node_a_module(cfg.mod_a) ||
        !banz::qman_roce::is_node_a_module(cfg.mod_b)) {
        reason = "refused non-Node-A module (only 4, 5, 6, 7 are allowed; Node B 0..3 forbidden)";
        return false;
    }
    if (cfg.mod_a == cfg.mod_b) {
        reason = "live probe requires 2 distinct Node A modules (e.g. --modules 6,7)";
        return false;
    }
    if (cfg.links < 1u || cfg.links > banz::kG2LinksPerPeer) {
        reason = "links must be in [1..3]";
        return false;
    }
    if (!(cfg.timeout_ms >= 10.0 && cfg.timeout_ms <= 2000.0) || !std::isfinite(cfg.timeout_ms)) {
        reason = "timeout_ms must be finite and clamped within [10, 2000] ms";
        return false;
    }
    if (cfg.probe2_iters == 0u || cfg.probe2_iters > 256u) {
        reason = "probe2_iters must be in [1..256]";
        return false;
    }
    reason = "ok";
    return true;
}

// Builds a standalone 256B-aligned compute0 CCB that executes one or more ARC `LBW_WRITE`
// doorbell pairs (`dw0` at +0, `dw1` at +4) framed by ALLOC_BARRIER_V2 / DISPATCH_BARRIER.
bool build_arc_doorbell_ccb(const banz::qman_roce::QmanRoceDoorbellPlan& plan,
                            uint8_t cg_index,
                            uint16_t barrier_target,
                            uint32_t cmd_align,
                            bool allow_unvalidated_probe,
                            std::vector<uint8_t>& out_ccb,
                            std::string* err_msg = nullptr) {
    out_ccb.clear();
    std::vector<uint8_t> raw_cmds;
    if (!plan.emit_sched_lbw_writes(raw_cmds, false, 0u, 0u, allow_unvalidated_probe, err_msg)) {
        return false;
    }
    if (raw_cmds.empty() || (raw_cmds.size() % sizeof(ge::SchedCmdLbwWrite)) != 0u) {
        if (err_msg) *err_msg = "Unexpected serialized SchedCmdLbwWrite byte size";
        return false;
    }
    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align > 0u ? cmd_align : ge::kCcbAlignBytes);
    const uint8_t all_grps[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
    };
    ccb.emit_alloc_barrier_v2(cg_index, barrier_target, all_grps, 4u,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true);
    const size_t n_cmds = raw_cmds.size() / sizeof(ge::SchedCmdLbwWrite);
    for (size_t i = 0u; i < n_cmds; ++i) {
        ge::SchedCmdLbwWrite cmd{};
        std::memcpy(&cmd, raw_cmds.data() + i * sizeof(cmd), sizeof(cmd));
        ccb.emit_lbw_write(cmd.dst_addr, cmd.src_data, cmd.fence != 0u,
                           static_cast<uint8_t>(cmd.fence_id),
                           static_cast<uint8_t>(cmd.target));
    }
    ccb.emit_dispatch_barrier(all_grps, 4u);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.size() == 0u || (ccb.size() % 256u) != 0u) {
        if (err_msg) *err_msg = "Failed to build 256B-aligned ARC doorbell CCB";
        return false;
    }
    out_ccb = ccb.bytes();
    return true;
}

// Builds a minimal multi-engine TPC Static + Dynamic ECB image matching `hw_direct_scal.cpp:2786`
// where TPC 0 executes the serialized 2x16B `MSG_LONG` doorbell pair(s) (strictly ordered,
// `weakly_ordered=0`, `msg_barrier=1`) + trailing `NOP(swtc=1)`, and TPC `1..num_tpc-1`
// execute a single `NOP(swtc=1)` so all 23 or 24 TPC LowerQMs finish the outer barrier cleanly.
struct QmanDoorbellEcbImage {
    std::vector<uint8_t> bytes;
    uint32_t             num_tpc        = 0u;
    uint16_t             stat_chunks    = 1u;
    uint16_t             eng_off_chunks = 1u;
    uint32_t             tpc0_pay_off   = 0u;
    uint32_t             tpc0_pay_bytes = 0u;
};

bool build_tpc0_qman_doorbell_ecb(const banz::qman_roce::QmanRoceDoorbellPlan& plan,
                                  uint32_t num_tpc,
                                  bool allow_unvalidated_probe,
                                  QmanDoorbellEcbImage& out,
                                  std::string* err_msg = nullptr) {
    out = QmanDoorbellEcbImage{};
    if (num_tpc == 0u || num_tpc > 24u) {
        if (err_msg) *err_msg = "num_tpc must be in [1..24]";
        return false;
    }
    std::vector<uint8_t> tpc0_stream;
    if (!plan.emit_qman_msg_long(tpc0_stream, allow_unvalidated_probe, err_msg)) {
        return false;
    }
    ge::append_qman_nop(tpc0_stream, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/true);
    if (tpc0_stream.size() > 8160u) {
        if (err_msg) *err_msg = "TPC0 probe QMAN stream exceeds single 8160B StaticDescV2 chunk";
        return false;
    }
    std::vector<uint8_t> idle_nop;
    ge::append_qman_nop(idle_nop, /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/true);

    auto align_up = [](uint32_t v, uint32_t a) -> uint32_t {
        return (v + a - 1u) & ~(a - 1u);
    };
    const uint32_t payload_base = ge::kEcbChunkBytes + num_tpc * ge::kEcbChunkBytes;
    const uint32_t tpc0_off     = payload_base;
    const uint32_t idle_off     = align_up(tpc0_off + static_cast<uint32_t>(tpc0_stream.size()), 64u);
    const uint32_t total_bytes  = align_up(idle_off + static_cast<uint32_t>(idle_nop.size()),
                                           ge::kEcbChunkBytes);

    out.bytes.assign(total_bytes, 0u);
    out.num_tpc        = num_tpc;
    out.stat_chunks    = 1u;
    out.eng_off_chunks = 1u;
    out.tpc0_pay_off   = tpc0_off;
    out.tpc0_pay_bytes = static_cast<uint32_t>(tpc0_stream.size());

    ge::EngineEcbBuilder dyn;
    dyn.begin(true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    if (dyn.has_error() || dyn.size() != ge::kEcbChunkBytes) {
        if (err_msg) *err_msg = "Failed to build TPC dynamic ECB chunk";
        return false;
    }
    std::memcpy(out.bytes.data(), dyn.bytes().data(), ge::kEcbChunkBytes);

    for (uint32_t e = 0u; e < num_tpc; ++e) {
        ge::EngineEcbBuilder sb;
        sb.begin(true);
        const uint32_t off = (e == 0u) ? tpc0_off : idle_off;
        const uint16_t len = static_cast<uint16_t>((e == 0u) ? tpc0_stream.size() : idle_nop.size());
        // Matches `hw_direct_scal.cpp:2843` (`addr_index=1u` loaded by `UPDATE_RECIPE_BASE_V2`).
        sb.emit_static_desc(static_cast<uint8_t>(e), /*addr_index=*/1u, off, len, /*yield=*/false);
        sb.pad_to_chunks(1u);
        if (sb.has_error() || sb.size() != ge::kEcbChunkBytes) {
            if (err_msg) *err_msg = "Failed to build TPC static ECB chunk";
            return false;
        }
        std::memcpy(out.bytes.data() + ge::kEcbChunkBytes + e * ge::kEcbChunkBytes,
                    sb.bytes().data(), ge::kEcbChunkBytes);
    }
    std::memcpy(out.bytes.data() + tpc0_off, tpc0_stream.data(), tpc0_stream.size());
    std::memcpy(out.bytes.data() + idle_off, idle_nop.data(), idle_nop.size());
    return true;
}

// Builds a standalone compute0 CCB dispatching a pre-staged `QmanDoorbellEcbImage`.
bool build_tpc0_qman_dispatch_ccb(uint64_t exec_dev_va,
                                  uint32_t dyn_core_addr,
                                  const QmanDoorbellEcbImage& img,
                                  uint8_t cg_index,
                                  uint16_t barrier_target,
                                  uint32_t cmd_align,
                                  std::vector<uint8_t>& out_ccb,
                                  std::string* err_msg = nullptr) {
    out_ccb.clear();
    if (exec_dev_va == 0ULL || dyn_core_addr == 0u || (dyn_core_addr & 0xFFu) != 0u) {
        if (err_msg) *err_msg = "Invalid exec_dev_va or unaligned dyn_core_addr";
        return false;
    }
    ge::CommandStreamBuilder ccb;
    ccb.set_command_alignment(cmd_align > 0u ? cmd_align : ge::kCcbAlignBytes);
    const uint8_t all_grps[4] = {
        ge::kScalGroupMme, ge::kScalGroupTpc, ge::kScalGroupEdma, ge::kScalGroupRtr
    };
    const uint8_t tpc_grp = ge::kScalGroupTpc;
    // Unconditional UPDATE_RECIPE_BASE_V2 (Pass-7 P0-1 contract).
    ccb.emit_update_recipe_base0(exec_dev_va, &tpc_grp, 1u);
    ccb.emit_alloc_barrier_v2(cg_index, barrier_target, all_grps, 4u,
                              /*alloc_so_set=*/true, /*rel_so_set=*/true);
    ccb.emit_dispatch_ecb_v3(tpc_grp, dyn_core_addr, img.stat_chunks,
                             /*single_static=*/true, /*single_dynamic=*/true,
                             img.eng_off_chunks);
    ccb.emit_dispatch_barrier(all_grps, 4u);
    ccb.pad_to_256();
    if (ccb.has_error() || ccb.size() == 0u || (ccb.size() % 256u) != 0u) {
        if (err_msg) *err_msg = "Failed to build TPC0 QMAN dispatch CCB";
        return false;
    }
    out_ccb = ccb.bytes();
    return true;
}

// ============================================================================
// CPU-Only Unit Tests (Default CTest Mode, ACCEL_CNT=0)
// ============================================================================

void test_direct_roce_batch_doorbell_and_cq_optimizations() {
    banz::DirectRoceCard card;
    const uint32_t nics[9] = {0u, 1u, 3u, 10u, 11u, 12u, 16u, 17u, 18u};
    int qps[9]{};
    std::vector<uint32_t> fired_nics;
    std::string err;

    auto on_db = [&](uint32_t /*mod*/, uint32_t hw_nic,
                     const banz::DirectRoceQpState& /*qp*/,
                     const banz::G2NicSqWqe& /*wqe*/) {
        fired_nics.push_back(hw_nic);
    };
    for (int i = 0; i < 9; ++i) {
        REQUIRE(card.init_synthetic_port_qp_for_test(
            4u, nics[i], 256u, 64u, 100u + static_cast<uint32_t>(i),
            200u + static_cast<uint32_t>(i), (i == 0) ? on_db : banz::DirectRoceCard::SyntheticDoorbellFn{},
            &qps[i], &err));
        REQUIRE(card.post_rdma_write(qps[i], 0x10000ULL + uint64_t(i) * 512ULL,
                                     0x20000ULL + uint64_t(i) * 512ULL, 512u,
                                     0u, banz::G2NicCmplMode::kCqUsr, 0u, 0u,
                                     0x01021000u | uint32_t(i), true, &err));
    }

    // 1. Single-sfence ring_doorbell_batch fires all 9 distinct QPs with atomic 64-bit store (internal P2-7).
    REQUIRE(card.ring_doorbell_batch(qps, 9u, 500.0, &err));
    REQUIRE(fired_nics.size() == 9u);
    for (int i = 0; i < 9; ++i) {
        REQUIRE(fired_nics[size_t(i)] == nics[i]);
        const auto* ps = card.port_state(nics[i]);
        REQUIRE(ps != nullptr && (reinterpret_cast<uintptr_t>(ps->fifo_regs_cpu) & 7u) == 0u);
        const uint64_t got_db64 = *reinterpret_cast<const volatile uint64_t*>(ps->fifo_regs_cpu);
        const uint32_t exp_dw0  = 1u; // wqe_pi after 1 post
        const uint32_t exp_dw1  = (nics[i] << 24) | (100u + static_cast<uint32_t>(i));
        const uint64_t exp_db64 = static_cast<uint64_t>(exp_dw0) |
                                  (static_cast<uint64_t>(exp_dw1) << 32);
        REQUIRE(got_db64 == exp_db64);
    }

    // Invalid qp_idx fails closed before ringing any doorbell.
    fired_nics.clear();
    const int bad_qps[2] = {qps[0], 99};
    REQUIRE(!card.ring_doorbell_batch(bad_qps, 2u, 500.0, &err));
    REQUIRE(fired_nics.empty());

    // 2. Round-robin non-HoL poll_cq_batch_spin_checked: push links 1..8 FIRST, delay link 0 LAST!
    banz::G2NicCqeCheckSpec specs[9]{};
    auto make_cqe = [](bool is_req, uint32_t qpn, uint32_t widx, uint32_t tag) {
        banz::G2NicCqeRaw c{};
        c.data[0] = (is_req ? (1u << 24) : 0u) | (qpn & 0x00FFFFFFu);
        c.data[1] = widx;
        c.data[2] = tag;
        c.data[3] = 512u;
        return c;
    };
    for (int i = 0; i < 9; ++i) {
        specs[i].expected_req_cqes = 1u;
        specs[i].expected_res_cqes = 1u;
        specs[i].check_qpn         = true;
        specs[i].expected_qpn      = 100u + static_cast<uint32_t>(i);
        specs[i].check_res_tag     = true;
        specs[i].expected_res_tag  = 0x01021000u | static_cast<uint32_t>(i);
        specs[i].res_tag_mask      = 0x7FFFFFFFu;
    }
    for (int i = 1; i < 9; ++i) {
        REQUIRE(card.push_synthetic_cqe_for_test(nics[i], make_cqe(true, 100u + uint32_t(i), 0u, 0u)));
        REQUIRE(card.push_synthetic_cqe_for_test(nics[i], make_cqe(false, 100u + uint32_t(i), 0u,
                                                                   0x01021000u | uint32_t(i))));
    }

    // Separate thread waits until link 8's *ci_reg is ALREADY flushed to ci=2 BEFORE pushing link 0!
    // This directly proves links 1..8 are harvested & flushed without head-of-line blocking on link 0!
    std::atomic<bool> saw_non_hol_flush{false};
    const auto* ps8 = card.port_state(nics[8]);
    REQUIRE(ps8 != nullptr && ps8->cq_regs_cpu != nullptr);
    std::thread delayed_link0([&]() {
        const auto* ci_reg8 = reinterpret_cast<const volatile uint64_t*>(ps8->cq_regs_cpu);
        const uint64_t expect8 = (2ULL << 32) | static_cast<uint64_t>(ps8->cq_num);
        const auto t0 = std::chrono::steady_clock::now();
        while (*ci_reg8 != expect8) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(500)) break;
            std::this_thread::yield();
        }
        saw_non_hol_flush.store(*ci_reg8 == expect8, std::memory_order_release);
        (void)card.push_synthetic_cqe_for_test(nics[0], make_cqe(true, 100u, 0u, 0u));
        (void)card.push_synthetic_cqe_for_test(nics[0], make_cqe(false, 100u, 0u, 0x01021000u));
    });
    REQUIRE(card.poll_cq_batch_spin_checked(nics, specs, 9u, 1000.0, &err));
    delayed_link0.join();
    REQUIRE(saw_non_hol_flush.load(std::memory_order_acquire));

    for (int i = 0; i < 9; ++i) {
        const auto* ps = card.port_state(nics[i]);
        REQUIRE(ps != nullptr && ps->cq_ci == 2u);
        const uint64_t reg = *reinterpret_cast<const volatile uint64_t*>(ps->cq_regs_cpu);
        REQUIRE(reg == ((2ULL << 32) | static_cast<uint64_t>(ps->cq_num)));
    }

    // 3. Duplicate hw_nic rejected fail-closed in both batch poll APIs.
    const uint32_t dup_nics[2] = {nics[0], nics[0]};
    const uint32_t dup_exp[2]  = {1u, 1u};
    REQUIRE(!card.poll_cq_batch_spin(dup_nics, dup_exp, 2u, 10.0, &err));
    REQUIRE(!card.poll_cq_batch_spin_checked(dup_nics, specs, 2u, 10.0, &err));

    // 4. Error-path *ci_reg flush proof: bad tag on link 1 still flushes link 0 + link 1 CI!
    REQUIRE(card.push_synthetic_cqe_for_test(nics[0], make_cqe(true, 100u, 1u, 0u)));
    REQUIRE(card.push_synthetic_cqe_for_test(nics[1], make_cqe(false, 101u, 1u, 0x0BADBEEFu)));
    REQUIRE(!card.poll_cq_batch_spin_checked(nics, specs, 2u, 100.0, &err));
    for (int i = 0; i < 2; ++i) {
        const auto* ps = card.port_state(nics[i]);
        REQUIRE(ps->cq_ci == 3u);
        const uint64_t reg = *reinterpret_cast<const volatile uint64_t*>(ps->cq_regs_cpu);
        REQUIRE(reg == ((3ULL << 32) | static_cast<uint64_t>(ps->cq_num)));
    }

    // 5. Large burst (> cq_entries/2 = 32) triggers mid-loop flush + drain_cq_nonblocking flush.
    for (uint32_t k = 0u; k < 48u; ++k) {
        REQUIRE(card.push_synthetic_cqe_for_test(nics[2], make_cqe(true, 102u, k, 0u)));
    }
    uint32_t got_req = 0u, got_res = 0u;
    REQUIRE(card.poll_cq_spin(nics[2], 40u, 100.0, &got_req, &got_res, &err));
    REQUIRE(got_req == 40u && got_res == 0u);
    REQUIRE(card.drain_cq_nonblocking(nics[2]) == 8u);
    {
        const auto* ps2 = card.port_state(nics[2]);
        REQUIRE(ps2->cq_ci == 50u);
        const uint64_t reg2 = *reinterpret_cast<const volatile uint64_t*>(ps2->cq_regs_cpu);
        REQUIRE(reg2 == ((50ULL << 32) | static_cast<uint64_t>(ps2->cq_num)));
    }

    // 6. Zero/immediate timeout fails cleanly in poll_cq_spin, poll_cq_spin_checked, and barrier.
    REQUIRE(!card.poll_cq_spin(nics[2], 1u, 0.0, nullptr, nullptr, &err));
    REQUIRE(!card.poll_cq_spin_checked(nics[2], specs[2], 0.0, nullptr, nullptr, &err));
    banz::AtomicSpinBarrier bar(2u);
    REQUIRE(!bar.arrive_and_wait_for(0.0));
    REQUIRE(bar.aborted());
    bar.reset(2u);
    REQUIRE(!bar.arrive_and_wait_for(1.5));
    REQUIRE(bar.aborted());
    // Explicit abort() wakes a peer waiting inside arrive_and_wait_for() without waiting for timeout.
    bar.reset(2u);
    std::atomic<bool> waiter_res{true};
    std::thread waiter([&]() { waiter_res.store(bar.arrive_and_wait_for(5000.0)); });
    while (bar.arrived_count() == 0u) std::this_thread::yield();
    const auto ta0 = std::chrono::steady_clock::now();
    bar.abort();
    waiter.join();
    const double abort_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - ta0).count();
    REQUIRE(!waiter_res.load() && bar.aborted() && abort_ms < 250.0);

    // 7. internal P2-a: mid-batch credit-spin WC flush on same-port back-to-back doorbells.
    {
        banz::DirectRoceCard wc_card;
        int wqp = -1;
        std::atomic<int> db_count{0};
        std::atomic<bool> hold_armed{false};
        const banz::DirectRocePortState* wps_ptr = nullptr;
        auto on_wc_db = [&](uint32_t, uint32_t, const banz::DirectRoceQpState&,
                            const banz::G2NicSqWqe&) {
            const int n = db_count.fetch_add(1, std::memory_order_acq_rel) + 1;
            if (n == 1 && wps_ptr && wps_ptr->fifo_ci_cpu) {
                // Force FIFO full (`used == 62`, leaving only sentinel + lag guard = 2) right
                // after doorbell #0 so doorbell #1 MUST enter the credit spin + WC flush path!
                const uint32_t max_e = wps_ptr->fifo_size / 8u; // 64
                const uint32_t full_ci = (wps_ptr->fifo_pi + 2u) & (max_e - 1u);
                *reinterpret_cast<volatile uint32_t*>(wps_ptr->fifo_ci_cpu) = full_ci;
                hold_armed.store(true, std::memory_order_release);
            }
        };
        REQUIRE(wc_card.init_synthetic_port_qp_for_test(4u, 10u, 256u, 64u, 555u, 666u, on_wc_db, &wqp, &err));
        wps_ptr = wc_card.port_state(10u);
        REQUIRE(wps_ptr != nullptr && wps_ptr->fifo_regs_cpu != nullptr);
        REQUIRE(wc_card.post_rdma_write(wqp, 0x1000ULL, 0x2000ULL, 64u, 0u,
                                        banz::G2NicCmplMode::kCqUsr, 0u, 0u, 1u, true, &err));
        REQUIRE(wc_card.post_rdma_write(wqp, 0x1040ULL, 0x2040ULL, 64u, 0u,
                                        banz::G2NicCmplMode::kCqUsr, 0u, 0u, 2u, true, &err));
        std::atomic<bool> saw_first_db{false};
        std::thread unblocker([&]() {
            while (!hold_armed.load(std::memory_order_acquire)) std::this_thread::yield();
            const uint64_t got0 = *reinterpret_cast<const volatile uint64_t*>(wps_ptr->fifo_regs_cpu);
            const uint64_t exp0 = 2ULL | (static_cast<uint64_t>((10u << 24) | 555u) << 32);
            saw_first_db.store(got0 == exp0, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            *reinterpret_cast<volatile uint32_t*>(wps_ptr->fifo_ci_cpu) = wps_ptr->fifo_pi;
        });
        const int pair_qps[2] = {wqp, wqp};
        REQUIRE(wc_card.ring_doorbell_batch(pair_qps, 2u, 500.0, &err));
        unblocker.join();
        REQUIRE(saw_first_db.load(std::memory_order_acquire) && db_count.load() == 2);
    }

    ++g_passed;
    std::printf("[PASS] DirectRoceCard ring_doorbell_batch (+WC flush), non-HoL poll_cq_batch, batched *ci_reg flush, barrier abort\n");
}

void test_synthetic_tp4_det_ar_barriers_and_microbench() {
    constexpr uint32_t kW = 4u;
    constexpr size_t   kNumel = 4096u; // GLM-5.3 B=1 hidden=4096 BF16 = 8192 B
    banz::RoceCollectiveConfig cfg{};
    cfg.roce_scratch_bytes       = 64u * 1024u;
    cfg.links_per_peer           = 3u;
    cfg.deterministic_fixed_order = true;
    cfg.deterministic_algo       = banz::DeterministicArAlgorithm::DirectFullMesh;

    banz::RoceOrShmCollective coll;
    std::mutex wire_mu;
    std::vector<uint8_t> seen_seq7;
    auto wire_fn = [&](uint32_t src_r, uint32_t dst_r, uint32_t /*lidx*/,
                       uint32_t src_nic, uint32_t dst_nic,
                       uint32_t src_qpn, uint32_t dst_qpn,
                       const banz::G2NicSqWqe& wqe) {
        const uint64_t lva = (static_cast<uint64_t>(wqe.local_address_hi) << 32) | wqe.local_address_lo;
        const uint64_t rva = (static_cast<uint64_t>(wqe.remote_address_hi) << 32) | wqe.remote_address_lo;
        std::memcpy(reinterpret_cast<void*>(rva), reinterpret_cast<const void*>(lva), wqe.size);
        banz::G2NicCqeRaw rcqe{}, tcqe{};
        rcqe.data[0] = (1u << 24) | (src_qpn & 0x00FFFFFFu);
        rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
        rcqe.data[3] = static_cast<uint32_t>(wqe.size);
        tcqe.data[0] = (dst_qpn & 0x00FFFFFFu);
        tcqe.data[2] = wqe.tag;
        tcqe.data[3] = static_cast<uint32_t>(wqe.size);
        if (src_r == 0u && dst_r == 1u) {
            std::lock_guard<std::mutex> lk(wire_mu);
            const uint8_t s7 = static_cast<uint8_t>((wqe.tag >> 24) & 0x7Fu);
            if (seen_seq7.empty() || seen_seq7.back() != s7) seen_seq7.push_back(s7);
        }
        (void)coll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
        (void)coll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
    };

    std::string err;
    REQUIRE(coll.init_synthetic_mesh_for_cpu_test(cfg, kW, wire_fn, nullptr, nullptr, &err));
    coll.set_deterministic_reduce_hook(
        [](const banz::DeterministicReduceDesc& d, std::string*) -> bool {
            const uint16_t* ptrs[ge::kMaxWorldSize]{};
            for (uint32_t r = 0u; r < d.world_size; ++r) {
                ptrs[r] = reinterpret_cast<const uint16_t*>(d.slot_hbm_vas[r]);
            }
            const auto* res = d.fuse_residual_add
                ? reinterpret_cast<const uint16_t*>(d.residual_hbm_va)
                : nullptr;
            banz::deterministic_reduce_bf16_canonical(
                ptrs, d.world_size, d.numel, reinterpret_cast<uint16_t*>(d.dst_hbm_va), res);
            return true;
        },
        {}, {}, /*hooks_are_synchronous=*/true);

    std::array<std::vector<uint16_t>, kW> in_bufs, out_bufs;
    std::array<uint64_t, kW> dst_vas{};
    const uint16_t* ref_ptrs[kW]{};
    for (uint32_t r = 0u; r < kW; ++r) {
        in_bufs[r].resize(kNumel);
        out_bufs[r].assign(kNumel, 0u);
        for (size_t i = 0u; i < kNumel; ++i) {
            const float v = static_cast<float>((int(r) - 1) * 0.25f) +
                            static_cast<float>((i % 17u) - 8) * 0.03125f;
            in_bufs[r][i] = ge::FastArShmReducer::f32_to_bf16_rne(v);
        }
        dst_vas[r] = reinterpret_cast<uint64_t>(out_bufs[r].data());
        ref_ptrs[r] = in_bufs[r].data();
    }
    std::vector<uint16_t> expected(kNumel, 0u);
    ge::FastArShmReducer::sum_bf16_n(ref_ptrs, kW, kNumel, expected.data());

    // Run 3 consecutive single-chunk DirectFullMesh ARs: verify exact bit parity AND that
    // seq7 advances by +2 per call (entry barrier + exit barrier; redundant fp_pre eliminated!).
    auto run_tp4_once = [&](banz::DeterministicArAlgorithm algo, size_t n_elems) {
        std::atomic<int> fails{0};
        std::vector<std::thread> ths;
        for (uint32_t r = 0u; r < kW; ++r) {
            ths.emplace_back([&, r]() {
                std::string lerr;
                const bool ok = coll.allreduce_device_bf16_deterministic_rank(
                    r, reinterpret_cast<uint64_t>(in_bufs[r].data()),
                    dst_vas[r], n_elems, 2000.0, &lerr, nullptr, dst_vas.data(), 0ULL, algo);
                if (!ok) {
                    std::fprintf(stderr, "[ERR] r=%u: %s\n", r, lerr.c_str());
                    ++fails;
                }
            });
        }
        for (auto& t : ths) t.join();
        REQUIRE(fails.load() == 0);
    };

    for (int it = 0; it < 3; ++it) {
        run_tp4_once(banz::DeterministicArAlgorithm::DirectFullMesh, kNumel);
        for (uint32_t r = 0u; r < kW; ++r) REQUIRE(out_bufs[r] == expected);
    }
    REQUIRE(seen_seq7.size() == 3u);
    REQUIRE(seen_seq7[0] == 1u && seen_seq7[1] == 3u && seen_seq7[2] == 5u);

    // Also verify FullMeshScatterGather advances by +3 per call (entry + mid + exit, NO fp_pre!).
    seen_seq7.clear();
    for (uint32_t r = 0u; r < kW; ++r) std::fill(out_bufs[r].begin(), out_bufs[r].end(), 0u);
    run_tp4_once(banz::DeterministicArAlgorithm::FullMeshScatterGather, kNumel);
    for (uint32_t r = 0u; r < kW; ++r) REQUIRE(out_bufs[r] == expected);
    // Phase 1 RS sees gen=7, Phase 3 AG sees gen=8, exit moves gen to 9.
    REQUIRE(seen_seq7.size() == 2u && seen_seq7[0] == 7u && seen_seq7[1] == 8u);

    // Also verify RecursiveDoublingStaged and RingStagedAllGather stay bit-exact without fp_pre.
    for (auto algo : {banz::DeterministicArAlgorithm::RecursiveDoublingStaged,
                      banz::DeterministicArAlgorithm::RingStagedAllGather}) {
        for (uint32_t r = 0u; r < kW; ++r) std::fill(out_bufs[r].begin(), out_bufs[r].end(), 0u);
        run_tp4_once(algo, kNumel);
        for (uint32_t r = 0u; r < kW; ++r) REQUIRE(out_bufs[r] == expected);
    }

    // internal P2-8: thread-safe per-rank drain_rank_cqs_nonblocking drains ONLY target rank
    // without touching sibling ranks' pending CQEs or resetting poison state.
    {
        const uint32_t r0_nic = coll.peer_hw_nic(0u, 1u, 0u);
        const uint32_t r1_nic = coll.peer_hw_nic(1u, 0u, 0u);
        banz::G2NicCqeRaw stale{};
        stale.data[0] = (1u << 24) | 123u;
        REQUIRE(coll.roce_card(0u)->push_synthetic_cqe_for_test(r0_nic, stale));
        REQUIRE(coll.roce_card(0u)->push_synthetic_cqe_for_test(r0_nic, stale));
        REQUIRE(coll.roce_card(1u)->push_synthetic_cqe_for_test(r1_nic, stale));
        REQUIRE(coll.drain_rank_cqs_nonblocking(0u) == 2u);
        REQUIRE(coll.drain_rank_cqs_nonblocking(0u) == 0u);
        REQUIRE(coll.drain_rank_cqs_nonblocking(1u) == 1u);
        REQUIRE(coll.drain_rank_cqs_nonblocking(99u) == 0u);
    }

    // Single-rank host-CPU microbenchmark: 90 ARs x 9 links (18 CQEs/AR = 1,620 CQEs/token)
    // comparing legacy per-link ring_doorbell + poll_cq_spin_checked vs batched batch APIs.
    banz::DirectRoceCard bench_card;
    const uint32_t bnics[9] = {0u, 1u, 3u, 10u, 11u, 12u, 16u, 17u, 18u};
    int bqps[9]{};
    banz::G2NicCqeCheckSpec bspecs[9]{};
    auto bench_db = [&](uint32_t /*mod*/, uint32_t nic,
                        const banz::DirectRoceQpState& qp,
                        const banz::G2NicSqWqe& wqe) {
        banz::G2NicCqeRaw req{}, res{};
        req.data[0] = (1u << 24) | (qp.qp_num & 0x00FFFFFFu);
        req.data[1] = static_cast<uint32_t>(wqe.wqe_index);
        res.data[0] = (qp.qp_num & 0x00FFFFFFu);
        res.data[2] = wqe.tag;
        (void)bench_card.push_synthetic_cqe_for_test(nic, req);
        (void)bench_card.push_synthetic_cqe_for_test(nic, res);
    };
    for (int i = 0; i < 9; ++i) {
        REQUIRE(bench_card.init_synthetic_port_qp_for_test(
            4u, bnics[i], 256u, 256u, 300u + uint32_t(i), 400u + uint32_t(i),
            (i == 0) ? bench_db : banz::DirectRoceCard::SyntheticDoorbellFn{}, &bqps[i], &err));
        bspecs[i].expected_req_cqes = 1u;
        bspecs[i].expected_res_cqes = 1u;
        bspecs[i].check_qpn         = true;
        bspecs[i].expected_qpn      = 300u + uint32_t(i);
        bspecs[i].check_res_tag     = true;
        bspecs[i].expected_res_tag  = 0x01011000u | uint32_t(i);
        bspecs[i].res_tag_mask      = 0x7FFFFFFFu;
    }

    constexpr int kRounds = 200; // Average over 200 synthetic tokens (18,000 ARs = 162,000 WQE/CQEs)
    auto t_seq0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRounds * 90; ++r) {
        for (int i = 0; i < 9; ++i) {
            REQUIRE(bench_card.post_rdma_write(bqps[i], 0x10000ULL, 0x20000ULL, 2816u,
                                               0u, banz::G2NicCmplMode::kCqUsr, 0u, 0u,
                                               0x01011000u | uint32_t(i), true));
            REQUIRE(bench_card.ring_doorbell(bqps[i], 2000.0));
        }
        for (int i = 0; i < 9; ++i) {
            REQUIRE(bench_card.poll_cq_spin_checked(bnics[i], bspecs[i], 2000.0));
        }
    }
    const double seq_us_per_tok = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t_seq0).count() / double(kRounds);

    auto t_bat0 = std::chrono::steady_clock::now();
    for (int r = 0; r < kRounds * 90; ++r) {
        for (int i = 0; i < 9; ++i) {
            REQUIRE(bench_card.post_rdma_write(bqps[i], 0x10000ULL, 0x20000ULL, 2816u,
                                               0u, banz::G2NicCmplMode::kCqUsr, 0u, 0u,
                                               0x01011000u | uint32_t(i), true));
        }
        REQUIRE(bench_card.ring_doorbell_batch(bqps, 9u, 2000.0));
        REQUIRE(bench_card.poll_cq_batch_spin_checked(bnics, bspecs, 9u, 2000.0));
    }
    const double bat_us_per_tok = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - t_bat0).count() / double(kRounds);

    std::printf("[BENCH] Synthetic 90-AR/tok TP4 host ring+poll (9 NICs, 1620 CQEs/tok): "
                "per_link=%.1f us/tok -> batched=%.1f us/tok (%.2fx, sfences 810->180 w/ WC flush, ci_mmio 1620->810, det_bars 270->180)\n",
                seq_us_per_tok, bat_us_per_tok, seq_us_per_tok / std::max(0.1, bat_us_per_tok));

    // internal P1: HW BF16 ADD failure abort test (no peer hang on Stage 1 or Stage 4!).
    {
        banz::RoceCollectiveConfig hcfg{};
        hcfg.roce_scratch_bytes        = 64u * 1024u;
        hcfg.links_per_peer            = 1u;
        hcfg.use_hw_bf16_add           = true;
        hcfg.deterministic_fixed_order = false;
        banz::RoceOrShmCollective hcoll;
        std::atomic<bool> drop_r0_cqe{true};
        auto hwire = [&](uint32_t src_r, uint32_t dst_r, uint32_t,
                         uint32_t src_nic, uint32_t dst_nic,
                         uint32_t src_qpn, uint32_t dst_qpn,
                         const banz::G2NicSqWqe& wqe) {
            banz::G2NicCqeRaw rcqe{}, tcqe{};
            rcqe.data[0] = (1u << 24) | (src_qpn & 0x00FFFFFFu);
            rcqe.data[1] = static_cast<uint32_t>(wqe.wqe_index);
            tcqe.data[0] = (dst_qpn & 0x00FFFFFFu);
            tcqe.data[2] = wqe.tag;
            // Drop requester CQE on rank 0 -> rank 0 times out in Stage 3 while ranks 1..3
            // already finished polling and entered Stage 4 exit barrier!
            if (!(drop_r0_cqe.load(std::memory_order_acquire) && src_r == 0u && dst_r == 1u)) {
                (void)hcoll.roce_card(src_r)->push_synthetic_cqe_for_test(src_nic, rcqe);
            }
            (void)hcoll.roce_card(dst_r)->push_synthetic_cqe_for_test(dst_nic, tcqe);
        };
        REQUIRE(hcoll.init_synthetic_mesh_for_cpu_test(hcfg, kW, hwire, nullptr, nullptr, &err));
        std::array<uint64_t, kW> hdst{};
        for (uint32_t r = 0u; r < kW; ++r) hdst[r] = reinterpret_cast<uint64_t>(out_bufs[r].data());

        // Case A: Stage 3 poll failure on rank 0 aborts Stage 4 -> all 4 ranks return false promptly!
        std::atomic<int> ok_cnt{0};
        const auto th0 = std::chrono::steady_clock::now();
        {
            std::vector<std::thread> ths;
            for (uint32_t r = 0u; r < kW; ++r) {
                ths.emplace_back([&, r]() {
                    std::string lerr;
                    if (hcoll.allreduce_device_bf16_rank(
                            r, reinterpret_cast<uint64_t>(in_bufs[r].data()),
                            128u, /*use_hw_bf16_add=*/true, /*timeout_ms=*/25.0, &lerr, hdst.data())) {
                        ++ok_cnt;
                    }
                });
            }
            for (auto& t : ths) t.join();
        }
        const double elapsed_a = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - th0).count();
        REQUIRE(ok_cnt.load() == 0 && hcoll.is_deterministic_poisoned() && elapsed_a < 500.0);

        // Reset poison & verify Stage 1 missing-rank entry barrier also times out without hang!
        (void)hcoll.drain_cqs_and_reset_poison(0.0);
        REQUIRE(!hcoll.is_deterministic_poisoned());
        ok_cnt.store(0);
        {
            std::vector<std::thread> ths;
            for (uint32_t r = 0u; r < kW - 1u; ++r) { // Rank 3 intentionally absent
                ths.emplace_back([&, r]() {
                    std::string lerr;
                    if (hcoll.allreduce_device_bf16_rank(
                            r, reinterpret_cast<uint64_t>(in_bufs[r].data()),
                            128u, /*use_hw_bf16_add=*/true, /*timeout_ms=*/20.0, &lerr, hdst.data())) {
                        ++ok_cnt;
                    }
                });
            }
            for (auto& t : ths) t.join();
        }
        REQUIRE(ok_cnt.load() == 0 && hcoll.is_deterministic_poisoned());

        // Reset poison & verify healthy 4-rank HW-ADD path succeeds after recovery!
        (void)hcoll.drain_cqs_and_reset_poison(0.0);
        drop_r0_cqe.store(false, std::memory_order_release);
        ok_cnt.store(0);
        {
            std::vector<std::thread> ths;
            for (uint32_t r = 0u; r < kW; ++r) {
                ths.emplace_back([&, r]() {
                    std::string lerr;
                    if (hcoll.allreduce_device_bf16_rank(
                            r, reinterpret_cast<uint64_t>(in_bufs[r].data()),
                            128u, /*use_hw_bf16_add=*/true, /*timeout_ms=*/200.0, &lerr, hdst.data())) {
                        ++ok_cnt;
                    }
                });
            }
            for (auto& t : ths) t.join();
        }
        REQUIRE(ok_cnt.load() == static_cast<int>(kW) && !hcoll.is_deterministic_poisoned());
    }

    ++g_passed;
    std::printf("[PASS] Synthetic TP4 bit-exact AR + 2-barrier DirectFullMesh / 3-barrier SG + HW-ADD abort (no hang)\n");
}

void test_qman_doorbell_3probe_builders_and_safety_gates() {
    using namespace banz::qman_roce;

    // 1. Verify fail-closed compile-time availability flags & P2-9 never-cache contract.
    static_assert(!QmanRoceDoorbellPlan::kCacheableAcrossCalls,
                  "QmanRoceDoorbellPlan captures live wqe_pi/fifo_pi and must never be cached");
    static_assert(!std::is_copy_constructible_v<QmanRoceDoorbellPlan>,
                  "QmanRoceDoorbellPlan must be non-copyable (single-shot)");
    static_assert(!std::is_copy_assignable_v<QmanRoceDoorbellPlan>,
                  "QmanRoceDoorbellPlan must be non-copy-assignable (single-shot)");
    constexpr auto rep = query_lbw_availability_report();
    REQUIRE(!rep.silicon_validated && !kQmanDoorbellSiliconValidated);
    REQUIRE(!rep.libhbl_exposes_lbw_addr);
    REQUIRE(!rep.libscal_g2_supports_db_fifo_api);
    REQUIRE(!rep.touches_network_edma0);

    // 2. Hard Node B & scale-out NIC refusal (even with allowed_peer_mask = 0xFF).
    std::string err;
    uint64_t lbw = 0ULL;
    uint32_t lbu = 0u;
    for (uint32_t m = 0u; m < 4u; ++m) {
        REQUIRE(!derive_nic_db_fifo_lbw_addr(m, 0u, 1u, 0x00u, lbw, lbu, 0xFFu, true, &err));
    }
    for (uint32_t so : {8u, 22u, 23u}) {
        REQUIRE(!derive_nic_db_fifo_lbw_addr(6u, so, 1u, 0x00u, lbw, lbu, 0xFFu, true, &err));
    }
    // Mod 6 NIC 2 connects to Node B mod 1 -> must fail even with 0xFF!
    REQUIRE(!derive_nic_db_fifo_lbw_addr(6u, 2u, 1u, 0x00u, lbw, lbu, 0xFFu, true, &err));
    // Mod 6 NIC 13 connects to Node A mod 7 -> must succeed and match gaudi2_blocks.h formula!
    REQUIRE(derive_nic_db_fifo_lbw_addr(6u, 13u, 1u, 0x00u, lbw, lbu, 0xFFu, true, &err));
    const uint64_t expect_lbw = kG2Nic0Umr0Doorbell0Base + 6ULL * kG2NicMacroCfgStride +
                                1ULL * kG2NicPortCfgStride;
    REQUIRE(lbw == expect_lbw);
    REQUIRE(lbu == kG2LbuWindowBase + static_cast<uint32_t>(expect_lbw - kG2CfgBase));

    // 3. Default fail-closed emission rejects when allow_unvalidated_probe == false.
    QmanRoceDoorbellPlan p1((1u << 6) | (1u << 7));
    DoorbellRequest r{};
    r.local_module          = 6u;
    r.hw_nic                = 13u;
    r.usr_fifo_num          = 1u;
    r.regs_offset           = 0x00u;
    r.fifo_size_bytes       = 512u; // 64 entries -> 62 usable credits
    r.fifo_pi               = 0u;
    r.fifo_ci               = 0u;
    r.qp_num                = 1u;
    r.wq_depth              = 256u;
    r.wqe_pi                = 1u;
    r.queried_macro_idx     = 6;
    r.queried_phys_port_idx = 1;
    REQUIRE(p1.add_doorbell(r, &err));
    std::vector<uint8_t> ccb;
    QmanDoorbellEcbImage ecb;
    REQUIRE(!build_arc_doorbell_ccb(p1, 0u, 35u, 256u, /*allow_unvalidated=*/false, ccb, &err));
    REQUIRE(!build_tpc0_qman_doorbell_ecb(p1, 24u, /*allow_unvalidated=*/false, ecb, &err));

    // 4. Opt-in probe packet serialization + P2-9 single-shot never-cache enforcement!
    REQUIRE(!p1.is_consumed());
    REQUIRE(build_arc_doorbell_ccb(p1, 0u, 35u, 256u, /*allow_unvalidated=*/true, ccb, &err));
    REQUIRE(!ccb.empty() && (ccb.size() % 256u) == 0u);
    REQUIRE(p1.is_consumed());
    // Re-emitting or appending onto a consumed plan MUST fail closed (internal P2-9)!
    std::vector<uint8_t> replay_ccb;
    REQUIRE(!build_arc_doorbell_ccb(p1, 0u, 35u, 256u, /*allow_unvalidated=*/true, replay_ccb, &err));
    REQUIRE(!build_tpc0_qman_doorbell_ecb(p1, 24u, /*allow_unvalidated=*/true, ecb, &err));
    REQUIRE(!p1.add_doorbell(r, &err));
    // Calling clear() resets consumed_ so a fresh snapshot can be built cleanly.
    p1.clear();
    REQUIRE(!p1.is_consumed());

    for (uint32_t ntpc : {24u, 23u}) {
        QmanRoceDoorbellPlan pq((1u << 6) | (1u << 7));
        REQUIRE(pq.add_doorbell(r, &err));
        REQUIRE(build_tpc0_qman_doorbell_ecb(pq, ntpc, /*allow_unvalidated=*/true, ecb, &err));
        REQUIRE(pq.is_consumed());
        QmanDoorbellEcbImage replay_ecb{};
        REQUIRE(!build_tpc0_qman_doorbell_ecb(pq, ntpc, /*allow_unvalidated=*/true, replay_ecb, &err));
        REQUIRE(ecb.num_tpc == ntpc && (ecb.bytes.size() % 256u) == 0u);
        REQUIRE(ecb.tpc0_pay_bytes == 2u * sizeof(ge::QmanPacketMsgLong) + sizeof(ge::QmanPacketNop));
        ge::QmanPacketMsgLong m0{}, m1{};
        ge::QmanPacketNop nop{};
        std::memcpy(&m0, ecb.bytes.data() + ecb.tpc0_pay_off, sizeof(m0));
        std::memcpy(&m1, ecb.bytes.data() + ecb.tpc0_pay_off + sizeof(m0), sizeof(m1));
        std::memcpy(&nop, ecb.bytes.data() + ecb.tpc0_pay_off + 2u * sizeof(m0), sizeof(nop));
        REQUIRE(m0.opcode == ge::kQmanMsgLong && m1.opcode == ge::kQmanMsgLong);
        REQUIRE(m0.weakly_ordered == 0u && m1.weakly_ordered == 0u);
        REQUIRE(m0.msg_barrier == 1u && m1.msg_barrier == 1u);
        REQUIRE(m0.eng_barrier == 1u && m1.eng_barrier == 0u);
        REQUIRE(m0.addr == expect_lbw && m1.addr == expect_lbw + 4ULL);
        REQUIRE(m0.value == 1u); // wqe_pi = 1
        REQUIRE(m1.value == ((13u << 24) | 1u)); // port=13, qpn=1
        REQUIRE(nop.opcode == ge::kQmanNop && nop.swtc == 1u && nop.msg_barrier == 1u);
        std::vector<uint8_t> qccb;
        REQUIRE(build_tpc0_qman_dispatch_ccb(0x1001600000000000ULL, 0x00100000u, ecb,
                                             0u, 35u, 256u, qccb, &err));
        REQUIRE((qccb.size() % 256u) == 0u);
    }

    // 5. Probe 3 static credit invariant + wraparound + +1 HW CI lag guard (62 ok, 63 rejected!).
    QmanRoceDoorbellPlan p3((1u << 6) | (1u << 7));
    DoorbellRequest rw = r;
    rw.fifo_pi = 50u;
    rw.fifo_ci = 50u; // empty across wraparound boundary 50 -> (50 + 62) % 64 = 48
    for (uint32_t k = 0u; k < 62u; ++k) {
        rw.wqe_pi = (k + 1u) & 255u;
        rw.eng_barrier_before = (k == 0u);
        REQUIRE(p3.add_doorbell(rw, &err));
    }
    REQUIRE(p3.entries().back().credits_after == 0u);
    rw.wqe_pi = 63u;
    REQUIRE(!p3.add_doorbell(rw, &err)); // 63rd entry MUST fail preserving sentinel + CI lag guard!

    // 6. Triple-gate CLI safety refusal proofs.
    ProbeCliConfig bad{};
    std::string reason;
    REQUIRE(!check_live_safety_gates(bad, nullptr, reason));
    bad.live_probe = true;
    REQUIRE(!check_live_safety_gates(bad, "1", reason)); // missing --i-accept-reset-risk
    bad.accept_reset_risk = true;
    REQUIRE(!check_live_safety_gates(bad, nullptr, reason)); // missing env
    REQUIRE(!check_live_safety_gates(bad, "0", reason));     // wrong env
    bad.mod_a = 0u; bad.mod_b = 1u;
    REQUIRE(!check_live_safety_gates(bad, "1", reason));     // Node B refused!
    bad.mod_a = 4u; bad.mod_b = 3u;
    REQUIRE(!check_live_safety_gates(bad, "1", reason));     // Cross-node refused!
    bad.mod_a = 6u; bad.mod_b = 7u; bad.timeout_ms = 5000.0;
    REQUIRE(!check_live_safety_gates(bad, "1", reason));     // Excessive timeout refused!
    bad.timeout_ms = 250.0;
    REQUIRE(check_live_safety_gates(bad, "1", reason));      // Valid Node A triple-gated config!

    ++g_passed;
    std::printf("[PASS] QMAN/ARC RoCE doorbell 3-probe builders (23/24-TPC), Node B refusal, credit guard (62/63), triple-gate CLI\n");
}

// ============================================================================
// Opt-In Isolated Live Node A 2-Card 3-Probe Hardware Harness
// (NEVER invoked during default CTest or without all 3 safety gates!)
// ============================================================================

struct HbmSharedEcbAlloc {
    banz::ScalNicApiTable api{};
    void*                 buf_handle = nullptr;
    uint64_t              dev_va     = 0ULL;
    uint32_t              core_addr  = 0u;
    size_t                bytes      = 0u;

    bool alloc(ge::DirectScalCard& card, size_t sz, std::string& err) {
        free();
        if (!banz::load_scal_nic_api(api, &err)) return false;
        using FnGetByName = int (*)(void*, const char*, void**);
        using FnAllocBuf  = int (*)(void*, uint64_t, void**);
        struct BufInfo { void* pool; uint32_t core_addr; void* host_addr; uint64_t dev_addr; };
        using FnBufInfo   = int (*)(void*, BufInfo*);
        auto f_pool  = reinterpret_cast<FnGetByName>(api.scal_get_pool_handle_by_name);
        auto f_alloc = reinterpret_cast<FnAllocBuf>(api.scal_allocate_buffer);
        auto f_info  = reinterpret_cast<FnBufInfo>(api.scal_buffer_get_info);
        if (!f_pool || !f_alloc || !f_info) {
            err = "Missing libscal hbm_shared pool symbols";
            free();
            return false;
        }
        void* pool = nullptr;
        if (f_pool(card.scal_handle(), "hbm_shared", &pool) != 0 || !pool) {
            err = "scal_get_pool_handle_by_name(hbm_shared) failed";
            free();
            return false;
        }
        const uint64_t asz = (sz + 255ULL) & ~255ULL;
        if (f_alloc(pool, asz, &buf_handle) != 0 || !buf_handle) {
            err = "scal_allocate_buffer(hbm_shared) failed";
            free();
            return false;
        }
        BufInfo bi{};
        if (f_info(buf_handle, &bi) != 0 || bi.dev_addr == 0ULL || bi.core_addr == 0u) {
            err = "scal_buffer_get_info failed";
            free();
            return false;
        }
        dev_va    = bi.dev_addr;
        core_addr = bi.core_addr;
        bytes     = static_cast<size_t>(asz);
        return true;
    }

    void free() noexcept {
        if (buf_handle && api.scal_free_buffer) {
            using FnFree = int (*)(void*);
            (void)reinterpret_cast<FnFree>(api.scal_free_buffer)(buf_handle);
        }
        buf_handle = nullptr;
        dev_va     = 0ULL;
        core_addr  = 0u;
        bytes      = 0u;
        banz::unload_scal_nic_api(api);
    }
    ~HbmSharedEcbAlloc() { free(); }
};

int run_live_node_a_3probes(const ProbeCliConfig& cfg) {
    std::string gate_reason;
    if (!check_live_safety_gates(cfg, std::getenv("BANZ_ENABLE_UNVALIDATED_QMAN_DB_PROBE"), gate_reason)) {
        std::fprintf(stderr, "[REFUSED] Live QMAN/ARC RoCE doorbell probe blocked: %s\n",
                     gate_reason.c_str());
        return 2;
    }
    const char* path_name = cfg.use_qman_msg_long ? "qman_msg_long" : "arc_lbw_write";
    std::printf("[LIVE PROBE] Starting isolated Node A 2-card doorbell validation "
                "(mod %u <-> mod %u, path=%s, links=%u, iters=%u, timeout=%.1f ms)\n",
                cfg.mod_a, cfg.mod_b, path_name, cfg.links, cfg.probe2_iters, cfg.timeout_ms);

    const auto links_ab = banz::hls2_scaleup_links(cfg.mod_a, cfg.mod_b);
    uint64_t mask_a = 0ULL, mask_b = 0ULL;
    for (uint32_t l = 0u; l < cfg.links; ++l) {
        if (!links_ab[l].valid()) {
            std::fprintf(stderr, "[ERROR] Missing HLS-2 link %u between mod %u and mod %u\n",
                         l, cfg.mod_a, cfg.mod_b);
            return 1;
        }
        mask_a |= (1ULL << links_ab[l].local_nic);
        mask_b |= (1ULL << links_ab[l].remote_nic);
    }

    ge::DirectScalCard card_a, card_b;
    banz::DirectRoceCard roce_a, roce_b;
    ge::HbmAlloc src_a{}, dst_b{};
    HbmSharedEcbAlloc qman_ecb_buf;
    bool ok_p0 = false, ok_p1 = false, ok_p2 = false, ok_p3 = false;
    double host_p50_us = 0.0, dev_p50_us = 0.0, dev_p99_us = 0.0;
    std::string err;

    auto cleanup = [&]() noexcept {
        // Strict teardown order: close DirectRoceCard BEFORE DirectScalCard::close().
        roce_a.close();
        roce_b.close();
        qman_ecb_buf.free();
        if (card_a.is_open()) {
            if (src_a.valid()) card_a.free_hbm(src_a);
            card_a.close();
        }
        if (card_b.is_open()) {
            if (dst_b.valid()) card_b.free_hbm(dst_b);
            card_b.close();
        }
    };

    if (!card_a.open(cfg.mod_a, &err) || !card_b.open(cfg.mod_b, &err)) {
        std::fprintf(stderr, "[ERROR] DirectScalCard::open failed: %s\n", err.c_str());
        cleanup();
        return 1;
    }
    if (!card_a.init_chain_sync(&err)) {
        std::fprintf(stderr, "[ERROR] init_chain_sync failed: %s\n", err.c_str());
        cleanup();
        return 1;
    }
    const uint32_t num_tpc = card_a.chain_num_tpc();
    if (!roce_a.open(card_a, mask_a, &err) || !roce_b.open(card_b, mask_b, &err)) {
        std::fprintf(stderr, "[ERROR] DirectRoceCard::open failed: %s\n", err.c_str());
        cleanup();
        return 1;
    }

    constexpr uint32_t kBufBytes = 64u * 1024u; // Holds up to 1024 x 64B probe slots
    src_a = card_a.alloc_hbm(kBufBytes, &err);
    dst_b = card_b.alloc_hbm(kBufBytes, &err);
    if (!src_a.valid() || !dst_b.valid()) {
        std::fprintf(stderr, "[ERROR] alloc_hbm failed: %s\n", err.c_str());
        cleanup();
        return 1;
    }

    int qp_a[banz::kG2LinksPerPeer]{-1, -1, -1};
    int qp_b[banz::kG2LinksPerPeer]{-1, -1, -1};
    banz::DirectRoceQpInfo info_a[banz::kG2LinksPerPeer]{};
    banz::DirectRoceQpInfo info_b[banz::kG2LinksPerPeer]{};
    for (uint32_t l = 0u; l < cfg.links; ++l) {
        const uint32_t na = links_ab[l].local_nic;
        const uint32_t nb = links_ab[l].remote_nic;
        if (!roce_a.setup_port(na, 8u, 256u, 256u, &err) ||
            !roce_b.setup_port(nb, 8u, 256u, 256u, &err)) {
            std::fprintf(stderr, "[ERROR] setup_port(%u/%u) failed: %s\n", na, nb, err.c_str());
            cleanup();
            return 1;
        }
        qp_a[l] = roce_a.create_write_qp(na, &info_a[l], false, &err);
        qp_b[l] = roce_b.create_write_qp(nb, &info_b[l], false, &err);
        if (qp_a[l] < 0 || qp_b[l] < 0 ||
            !roce_a.connect_qp(qp_a[l], info_b[l].qp_num, info_b[l].gid0, banz::kG2IbMtu4096, false, nullptr, &err) ||
            !roce_b.connect_qp(qp_b[l], info_a[l].qp_num, info_a[l].gid0, banz::kG2IbMtu4096, false, nullptr, &err)) {
            std::fprintf(stderr, "[ERROR] QP connect failed on link %u: %s\n", l, err.c_str());
            cleanup();
            return 1;
        }
    }

    auto h2d_slot = [&](ge::DirectScalCard& c, uint64_t va, const uint64_t pat[8]) -> bool {
        if (!c.scratch_host_ptr() || c.scratch_bytes() < 64u) return false;
        std::memcpy(c.scratch_host_ptr(), pat, 64u);
        return c.memcpy_h2d(va, c.scratch_dev_va(), 64u, nullptr, &err);
    };
    auto d2h_check = [&](ge::DirectScalCard& c, uint64_t va, const uint64_t exp[8]) -> bool {
        if (!c.scratch_host_ptr() || c.scratch_bytes() < 64u) return false;
        std::memset(c.scratch_host_ptr(), 0, 64u);
        if (!c.memcpy_d2h(c.scratch_dev_va(), va, 64u, nullptr, &err)) return false;
        return std::memcmp(c.scratch_host_ptr(), exp, 64u) == 0;
    };
    auto fill_pat = [](uint64_t seed, uint64_t out[8]) {
        for (int i = 0; i < 8; ++i) out[i] = seed ^ (0x9E3779B97F4A7C15ULL * uint64_t(i + 1));
    };

    const uint8_t peer_mask = static_cast<uint8_t>((1u << cfg.mod_a) | (1u << cfg.mod_b));
    auto submit_plan = [&](const banz::qman_roce::QmanRoceDoorbellPlan& plan,
                           double* out_us) -> bool {
        std::atomic_thread_fence(std::memory_order_release);
        std::vector<uint8_t> ccb;
        if (!cfg.use_qman_msg_long) {
            if (!build_arc_doorbell_ccb(plan, static_cast<uint8_t>(card_a.compute_cg_index()),
                                        card_a.compute_barrier_target_all(),
                                        card_a.compute_cmd_align(), true, ccb, &err)) {
                return false;
            }
        } else {
            QmanDoorbellEcbImage img{};
            if (!build_tpc0_qman_doorbell_ecb(plan, num_tpc, true, img, &err)) return false;
            if (qman_ecb_buf.bytes < img.bytes.size()) {
                if (!qman_ecb_buf.alloc(card_a, std::max<size_t>(img.bytes.size(), 16384u), err)) {
                    return false;
                }
            }
            if (card_a.scratch_bytes() < img.bytes.size()) {
                err = "card_a scratch buffer smaller than QMAN ECB image";
                return false;
            }
            std::memcpy(card_a.scratch_host_ptr(), img.bytes.data(), img.bytes.size());
            if (!card_a.memcpy_h2d(qman_ecb_buf.dev_va, card_a.scratch_dev_va(),
                                   img.bytes.size(), nullptr, &err)) {
                return false;
            }
            if (!build_tpc0_qman_dispatch_ccb(qman_ecb_buf.dev_va, qman_ecb_buf.core_addr, img,
                                              static_cast<uint8_t>(card_a.compute_cg_index()),
                                              card_a.compute_barrier_target_all(),
                                              card_a.compute_cmd_align(), ccb, &err)) {
                return false;
            }
        }
        const auto t0 = std::chrono::steady_clock::now();
        uint64_t tgt = 0ULL;
        if (!card_a.submit_compute_ccb(ccb, &tgt, nullptr, &err)) return false;
        if (!card_a.wait_compute_cg(tgt, cfg.timeout_ms, &err)) {
            card_a.mark_poisoned();
            return false;
        }
        if (out_us) {
            *out_us = std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    };

    // Track shadow fifo_pi per link since device-side writes bypass DirectRoceCard::ring_doorbell.
    uint32_t shadow_fpi[banz::kG2LinksPerPeer]{};
    const uint32_t nic_a0 = links_ab[0].local_nic;
    const uint32_t nic_b0 = links_ab[0].remote_nic;

    // ---- Probe 0: Control baseline (host MMIO ring_doorbell) ----
    {
        uint64_t pat[8]{}, zero[8]{};
        fill_pat(0xA55A0000ULL, pat);
        if (!h2d_slot(card_a, src_a.dev_va, pat) || !h2d_slot(card_b, dst_b.dev_va, zero) ||
            !roce_a.post_rdma_write(qp_a[0], src_a.dev_va, dst_b.dev_va, 64u, 0u,
                                    banz::G2NicCmplMode::kCqUsr, 0u, 0u, 0x50000001u, true, &err)) {
            std::fprintf(stderr, "[PROBE0] FAIL setup: %s\n", err.c_str());
            cleanup();
            return 1;
        }
        const auto t0 = std::chrono::steady_clock::now();
        if (!roce_a.ring_doorbell(qp_a[0], cfg.timeout_ms, &err) ||
            !roce_a.poll_cq_spin(nic_a0, 1u, cfg.timeout_ms, nullptr, nullptr, &err) ||
            !roce_b.poll_cq_spin(nic_b0, 1u, cfg.timeout_ms, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[PROBE0] FAIL host control RDMA: %s\n", err.c_str());
            cleanup();
            return 1;
        }
        host_p50_us = std::chrono::duration<double, std::micro>(
            std::chrono::steady_clock::now() - t0).count();
        ok_p0 = d2h_check(card_b, dst_b.dev_va, pat);
        shadow_fpi[0] = roce_a.port_state(nic_a0)->fifo_pi;
        std::printf("[PROBE0] %s (host MMIO control 64B WRITE = %.2f us)\n",
                    ok_p0 ? "PASS" : "FAIL", host_p50_us);
        if (!ok_p0) { cleanup(); return 1; }
    }

    // ---- Probe 1: Single device-side doorbell (LBW range-register permission / zero RAZWI) ----
    {
        const auto* psa = roce_a.port_state(nic_a0);
        const uint32_t ci_before = psa->fifo_ci_cpu
            ? *reinterpret_cast<const volatile uint32_t*>(psa->fifo_ci_cpu) : 0u;
        uint64_t pat[8]{}, zero[8]{};
        fill_pat(0xB16B00B5ULL, pat);
        const uint32_t tag1 = 0x51A00001u;
        if (!h2d_slot(card_a, src_a.dev_va + 64u, pat) ||
            !h2d_slot(card_b, dst_b.dev_va + 64u, zero) ||
            !roce_a.post_rdma_write(qp_a[0], src_a.dev_va + 64u, dst_b.dev_va + 64u, 64u, 0u,
                                    banz::G2NicCmplMode::kCqUsr, 0u, 0u, tag1, true, &err)) {
            std::fprintf(stderr, "[PROBE1] FAIL post: %s\n", err.c_str());
            cleanup();
            return 1;
        }
        banz::qman_roce::QmanRoceDoorbellPlan plan(peer_mask);
        banz::qman_roce::DoorbellRequest req{};
        const auto* qsa = roce_a.qp_state(qp_a[0]);
        req.local_module    = cfg.mod_a;
        req.hw_nic          = nic_a0;
        req.usr_fifo_num    = psa->fifo_num;
        req.regs_offset     = psa->fifo_regs_offset;
        req.fifo_size_bytes = psa->fifo_size;
        req.fifo_pi         = shadow_fpi[0];
        req.fifo_ci         = ci_before;
        req.qp_num          = qsa->qp_num;
        req.wq_depth        = qsa->wq_depth;
        req.wqe_pi          = qsa->pi;
        if (!plan.add_doorbell(req, &err) || !submit_plan(plan, nullptr)) {
            std::fprintf(stderr, "[PROBE1] FAIL submit (%s) - check dmesg for RAZWI/DECERR: %s\n",
                         path_name, err.c_str());
            cleanup();
            return 1;
        }
        banz::G2NicCqeCheckSpec req_sp{1u, 0u, true, info_a[0].qp_num, false, 0u, 0u};
        banz::G2NicCqeCheckSpec res_sp{0u, 1u, true, info_b[0].qp_num, true, tag1, 0x7FFFFFFFu};
        if (!roce_a.poll_cq_spin_checked(nic_a0, req_sp, cfg.timeout_ms, nullptr, nullptr, &err) ||
            !roce_b.poll_cq_spin_checked(nic_b0, res_sp, cfg.timeout_ms, nullptr, nullptr, &err)) {
            std::fprintf(stderr, "[PROBE1] FAIL CQE (%s) - write may be dropped by LBW prot: %s\n",
                         path_name, err.c_str());
            cleanup();
            return 1;
        }
        const uint32_t max_e = psa->fifo_size / 8u;
        shadow_fpi[0] = (shadow_fpi[0] + 1u) & (max_e - 1u);
        ok_p1 = d2h_check(card_b, dst_b.dev_va + 64u, pat);
        std::printf("[PROBE1] %s (LBW permission ok, lbw=0x%llx, lbu=0x%08x, tag=0x%08x)\n",
                    ok_p1 ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(plan.entries()[0].lbw_addr),
                    plan.entries()[0].lbu_addr, tag1);
        if (!ok_p1) { cleanup(); return 1; }
    }

    // ---- Probe 2: Strict 2x32-bit write ordering equivalence across N iterations ----
    {
        std::vector<double> lats;
        lats.reserve(cfg.probe2_iters);
        ok_p2 = true;
        for (uint32_t it = 0u; it < cfg.probe2_iters && ok_p2; ++it) {
            banz::qman_roce::QmanRoceDoorbellPlan plan(peer_mask);
            uint32_t tags[banz::kG2LinksPerPeer]{};
            uint64_t pat[8]{};
            fill_pat(0xC0FFEE00ULL + it, pat);
            for (uint32_t l = 0u; l < cfg.links; ++l) {
                const uint32_t na = links_ab[l].local_nic;
                const uint32_t off = (2u + l) * 64u;
                tags[l] = 0x52000000u | (l << 16) | it;
                if (!h2d_slot(card_a, src_a.dev_va + off, pat) ||
                    !roce_a.post_rdma_write(qp_a[l], src_a.dev_va + off, dst_b.dev_va + off,
                                            64u, 0u, banz::G2NicCmplMode::kCqUsr,
                                            0u, 0u, tags[l], true, &err)) {
                    ok_p2 = false;
                    break;
                }
                const auto* psa = roce_a.port_state(na);
                const auto* qsa = roce_a.qp_state(qp_a[l]);
                const uint32_t ci_now = psa->fifo_ci_cpu
                    ? *reinterpret_cast<const volatile uint32_t*>(psa->fifo_ci_cpu) : 0u;
                banz::qman_roce::DoorbellRequest req{};
                req.local_module       = cfg.mod_a;
                req.hw_nic             = na;
                req.usr_fifo_num       = psa->fifo_num;
                req.regs_offset        = psa->fifo_regs_offset;
                req.fifo_size_bytes    = psa->fifo_size;
                req.fifo_pi            = shadow_fpi[l];
                req.fifo_ci            = ci_now;
                req.qp_num             = qsa->qp_num;
                req.wq_depth           = qsa->wq_depth;
                req.wqe_pi             = qsa->pi;
                req.eng_barrier_before = (l == 0u);
                if (!plan.add_doorbell(req, &err)) { ok_p2 = false; break; }
            }
            const auto t0 = std::chrono::steady_clock::now();
            if (ok_p2 && !submit_plan(plan, nullptr)) ok_p2 = false;
            for (uint32_t l = 0u; l < cfg.links && ok_p2; ++l) {
                const uint32_t na = links_ab[l].local_nic;
                const uint32_t nb = links_ab[l].remote_nic;
                banz::G2NicCqeCheckSpec req_sp{1u, 0u, true, info_a[l].qp_num, false, 0u, 0u};
                banz::G2NicCqeCheckSpec res_sp{0u, 1u, true, info_b[l].qp_num, true, tags[l], 0x7FFFFFFFu};
                if (!roce_a.poll_cq_spin_checked(na, req_sp, cfg.timeout_ms, nullptr, nullptr, &err) ||
                    !roce_b.poll_cq_spin_checked(nb, res_sp, cfg.timeout_ms, nullptr, nullptr, &err)) {
                    ok_p2 = false;
                    break;
                }
                shadow_fpi[l] = (shadow_fpi[l] + 1u) & ((roce_a.port_state(na)->fifo_size / 8u) - 1u);
                if (!d2h_check(card_b, dst_b.dev_va + (2u + l) * 64u, pat)) {
                    err = "Payload mismatch in Probe 2 iter " + std::to_string(it);
                    ok_p2 = false;
                    break;
                }
            }
            lats.push_back(std::chrono::duration<double, std::micro>(
                std::chrono::steady_clock::now() - t0).count());
        }
        if (!lats.empty()) {
            std::sort(lats.begin(), lats.end());
            dev_p50_us = lats[lats.size() / 2u];
            dev_p99_us = lats[(lats.size() * 99u) / 100u];
        }
        std::printf("[PROBE2] %s (iters=%u, links=%u, dev_p50=%.2f us, dev_p99=%.2f us%s%s)\n",
                    ok_p2 ? "PASS" : "FAIL", cfg.probe2_iters, cfg.links, dev_p50_us, dev_p99_us,
                    ok_p2 ? "" : ", err=", ok_p2 ? "" : err.c_str());
        if (!ok_p2) { cleanup(); return 1; }
    }

    // ---- Probe 3: Static credit invariant + 64-entry wraparound (ZERO mid-wave CI poll) ----
    {
        const auto* psa = roce_a.port_state(nic_a0);
        uint32_t max_e = 0u, usable = 0u;
        if (!banz::qman_roce::validate_db_fifo_size(psa->fifo_size, max_e, usable)) {
            std::fprintf(stderr, "[PROBE3] FAIL invalid fifo_size=%u\n", psa->fifo_size);
            cleanup();
            return 1;
        }
        const uint32_t wave_k = cfg.full_credit_wave ? usable : std::min(usable, 32u);
        ok_p3 = true;
        // 2 consecutive waves of `wave_k` entries force >= 1 full 64-entry wraparound.
        for (uint32_t w = 0u; w < 2u && ok_p3; ++w) {
            const uint32_t ci_snap = psa->fifo_ci_cpu
                ? *reinterpret_cast<const volatile uint32_t*>(psa->fifo_ci_cpu) : 0u;
            banz::qman_roce::QmanRoceDoorbellPlan plan(peer_mask);
            const uint32_t tag_w = 0x53000000u | (w << 16);
            for (uint32_t k = 0u; k < wave_k; ++k) {
                uint64_t pat[8]{};
                fill_pat(0xD00D0000ULL | (uint64_t(w) << 16) | k, pat);
                const uint32_t off = (8u + k) * 64u;
                if (!h2d_slot(card_a, src_a.dev_va + off, pat) ||
                    !roce_a.post_rdma_write(qp_a[0], src_a.dev_va + off, dst_b.dev_va + off,
                                            64u, 0u, banz::G2NicCmplMode::kCqUsr,
                                            0u, 0u, tag_w | k, true, &err)) {
                    ok_p3 = false;
                    break;
                }
                const auto* qsa = roce_a.qp_state(qp_a[0]);
                banz::qman_roce::DoorbellRequest req{};
                req.local_module       = cfg.mod_a;
                req.hw_nic             = nic_a0;
                req.usr_fifo_num       = psa->fifo_num;
                req.regs_offset        = psa->fifo_regs_offset;
                req.fifo_size_bytes    = psa->fifo_size;
                req.fifo_pi            = shadow_fpi[0];
                req.fifo_ci            = ci_snap; // Frozen pre-wave snapshot (NO mid-wave CI poll!)
                req.qp_num             = qsa->qp_num;
                req.wq_depth           = qsa->wq_depth;
                req.wqe_pi             = qsa->pi;
                req.eng_barrier_before = (k == 0u);
                if (!plan.add_doorbell(req, &err)) { ok_p3 = false; break; }
            }
            if (ok_p3 && !submit_plan(plan, nullptr)) ok_p3 = false;
            for (uint32_t k = 0u; k < wave_k && ok_p3; ++k) {
                banz::G2NicCqeCheckSpec req_sp{1u, 0u, true, info_a[0].qp_num, false, 0u, 0u};
                banz::G2NicCqeCheckSpec res_sp{0u, 1u, true, info_b[0].qp_num, true, tag_w | k, 0x7FFFFFFFu};
                if (!roce_a.poll_cq_spin_checked(nic_a0, req_sp, cfg.timeout_ms, nullptr, nullptr, &err) ||
                    !roce_b.poll_cq_spin_checked(nic_b0, res_sp, cfg.timeout_ms, nullptr, nullptr, &err)) {
                    ok_p3 = false;
                    break;
                }
                uint64_t pat[8]{};
                fill_pat(0xD00D0000ULL | (uint64_t(w) << 16) | k, pat);
                if (!d2h_check(card_b, dst_b.dev_va + (8u + k) * 64u, pat)) {
                    err = "Payload mismatch in Probe 3 wave " + std::to_string(w) + " k=" + std::to_string(k);
                    ok_p3 = false;
                    break;
                }
            }
            shadow_fpi[0] = (shadow_fpi[0] + wave_k) & (max_e - 1u);
        }
        std::printf("[PROBE3] %s (2 waves x %u entries, fifo_entries=%u, usable=%u, end_pi=%u%s%s)\n",
                    ok_p3 ? "PASS" : "FAIL", wave_k, max_e, usable, shadow_fpi[0],
                    ok_p3 ? "" : ", err=", ok_p3 ? "" : err.c_str());
    }

    const bool all_ok = ok_p0 && ok_p1 && ok_p2 && ok_p3;
    std::printf("QMAN_DOORBELL_PROBE_JSON={\"path\":\"%s\",\"modules\":[%u,%u],\"links\":%u,"
                "\"probe0_ctrl\":%s,\"probe1_lbw_perm\":%s,\"probe2_ordering\":%s,"
                "\"probe3_static_credit\":%s,\"host_ctrl_us\":%.2f,\"dev_p50_us\":%.2f,"
                "\"dev_p99_us\":%.2f,\"verdict\":\"%s\"}\n",
                path_name, cfg.mod_a, cfg.mod_b, cfg.links,
                ok_p0 ? "true" : "false", ok_p1 ? "true" : "false",
                ok_p2 ? "true" : "false", ok_p3 ? "true" : "false",
                host_p50_us, dev_p50_us, dev_p99_us,
                all_ok ? "PASS_NODE_A_CHECK_DMESG" : "FAIL_KEEP_DISABLED");
    cleanup();
    return all_ok ? 0 : 1;
}

bool parse_cli(int argc, char** argv, ProbeCliConfig& cfg, bool& want_live) {
    want_live = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a(argv[i]);
        if (a == "--live-node-a-probe") {
            cfg.live_probe = true;
            want_live = true;
        } else if (a == "--i-accept-reset-risk") {
            cfg.accept_reset_risk = true;
        } else if (a == "--full-credit-wave") {
            cfg.full_credit_wave = true;
        } else if (a == "--path" && i + 1 < argc) {
            const std::string p(argv[++i]);
            if (p == "arc") cfg.use_qman_msg_long = false;
            else if (p == "qman") cfg.use_qman_msg_long = true;
            else return false;
        } else if (a == "--modules" && i + 1 < argc) {
            unsigned ma = 0u, mb = 0u;
            if (std::sscanf(argv[++i], "%u,%u", &ma, &mb) != 2) return false;
            cfg.mod_a = ma;
            cfg.mod_b = mb;
        } else if (a == "--links" && i + 1 < argc) {
            cfg.links = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--iters" && i + 1 < argc) {
            cfg.probe2_iters = static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 10));
        } else if (a == "--timeout-ms" && i + 1 < argc) {
            cfg.timeout_ms = std::strtod(argv[++i], nullptr);
        } else {
            return false;
        }
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    ProbeCliConfig cfg{};
    bool want_live = false;
    if (!parse_cli(argc, argv, cfg, want_live)) {
        std::fprintf(stderr,
                     "Usage: %s [--live-node-a-probe --i-accept-reset-risk --modules 6,7 "
                     "--path arc|qman --links 1|3 --iters 32 --timeout-ms 250 --full-credit-wave]\n",
                     argv[0]);
        return 2;
    }
    if (want_live) {
        return run_live_node_a_3probes(cfg);
    }

    std::printf("=== Banz F1 DirectRoceNic Optimization & QMAN Doorbell 3-Probe Suite (CPU-only) ===\n");
    test_direct_roce_batch_doorbell_and_cq_optimizations();
    test_synthetic_tp4_det_ar_barriers_and_microbench();
    test_qman_doorbell_3probe_builders_and_safety_gates();
    std::printf("=== ALL %d/3 TESTS PASSED (0 FAILURES) ===\n", g_passed);
    return 0;
}
