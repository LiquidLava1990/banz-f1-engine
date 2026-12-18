// SPDX-License-Identifier: Apache-2.0
// Offline CPU-Only Unit Tests for Zero-FW Single-Chain RoCEv2 Doorbell via
// kSob + QMAN MSG_LONG In-Chain Signaling (W20 Option B / W22 Item #3).
//
// Strictly CPU-only (ZERO /dev/accel*, ZERO /dev/infiniband/uverbs*, ZERO network).
// Compiled with `-Wall -Wextra -Wpedantic -Werror`.

#include "banz/roce_inchain_doorbell.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using namespace banz;
using namespace banz::inchain_roce;

int g_tests_passed = 0;

#define REQUIRE(cond)                                                                         \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond);   \
            std::exit(1);                                                                     \
        }                                                                                     \
    } while (0)

inline uint16_t fp32_to_bf16_bits(float v) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    const uint32_t lsb = (bits >> 16) & 1u;
    return static_cast<uint16_t>((bits + 0x7FFFu + lsb) >> 16);
}

// Builds a valid synthetic TP2 or TP4 Node A (4..7) or Node B (0..3) config.
InChainDoorbellConfig make_valid_config(
    uint32_t world_size,
    uint32_t self_rank,
    uint32_t payload_bytes,
    uint32_t calls_per_step,
    SobResetPolicy policy,
    bool use_node_b,
    uint32_t wq_depth,
    std::vector<std::vector<G2NicSqWqe>>* opt_swq_rings = nullptr,
    std::vector<std::vector<G2NicRqWqe>>* opt_rwq_rings = nullptr,
    uint32_t links_override = 0u) {
    InChainDoorbellConfig cfg{};
    cfg.enabled                 = true;
    cfg.allow_node_b            = use_node_b;
    cfg.allowed_peer_mask       = use_node_b ? kNodeBModuleMask : kNodeAModuleMask;
    cfg.world_size              = world_size;
    cfg.self_rank               = self_rank;
    cfg.calls_per_step          = calls_per_step;
    cfg.payload_bytes           = payload_bytes;
    cfg.rx_slot_bytes           = std::max<uint32_t>(payload_bytes, 1024u * 1024u);
    cfg.links_per_peer_override = links_override;
    cfg.sob_reset_policy        = policy;

    const uint32_t mod_base = use_node_b ? 0u : 4u;
    cfg.local_module = mod_base + self_rank;
    cfg.local_src_va = 0x100100000000ULL + static_cast<uint64_t>(self_rank) * 0x10000000ULL;

    for (uint32_t b = 0u; b < kNumPingPongBanks; ++b) {
        for (uint32_t r = 0u; r < world_size; ++r) {
            if (r == self_rank) continue;
            cfg.local_rx_scratch_va[b][r] =
                0x100200000000ULL +
                static_cast<uint64_t>(self_rank) * 0x10000000ULL +
                static_cast<uint64_t>(b) * 0x01000000ULL +
                static_cast<uint64_t>(r) * 0x00200000ULL;
        }
    }

    cfg.sync.sm_dcore                = 1u; // SM1
    cfg.sync.sob_rx[0]               = 2560u;
    cfg.sync.sob_rx[1]               = 2561u;
    cfg.sync.sob_tx[0]               = 2562u;
    cfg.sync.sob_tx[1]               = 2563u;
    cfg.sync.track_tx_sob            = false;
    cfg.sync.mon_id                  = 384u;
    cfg.sync.engine_fence_rdata_addr = gaudi2_tpc_fence3_rdata_lbw(0u);
    cfg.sync.fence_id                = kG2ChainQmanFenceId;
    cfg.sync.reserved_compute_sobs   = {2554u, 2555u, 2556u, 2557u, 2558u, 2559u};

    const uint32_t active_links = (links_override != 0u)
                                      ? links_override
                                      : select_adaptive_links_per_peer(payload_bytes);

    uint64_t dummy_lbw64 = 0ULL;
    uint32_t dummy_lbu32 = 0u;
    uint32_t peer_sob0_27 = 0u, peer_sob1_27 = 0u;
    REQUIRE(compute_sm_sob_addrs(1u, 2560u, dummy_lbw64, peer_sob0_27, dummy_lbu32));
    REQUIRE(compute_sm_sob_addrs(1u, 2561u, dummy_lbw64, peer_sob1_27, dummy_lbu32));

    const size_t total_eps = static_cast<size_t>(world_size - 1u) * active_links;
    if (opt_swq_rings) opt_swq_rings->assign(total_eps, std::vector<G2NicSqWqe>(wq_depth));
    if (opt_rwq_rings) opt_rwq_rings->assign(total_eps, std::vector<G2NicRqWqe>(wq_depth));

    size_t ep_idx = 0u;
    for (uint32_t p = 0u; p < world_size; ++p) {
        if (p == self_rank) continue;
        const uint32_t remote_mod = mod_base + p;
        const auto links = hls2_scaleup_links(cfg.local_module, remote_mod);
        for (uint32_t li = 0u; li < active_links; ++li) {
            REQUIRE(links[li].valid());
            InChainPeerLinkEndpoint ep{};
            ep.peer_rank       = p;
            ep.link_idx        = li;
            ep.hw_nic          = links[li].local_nic;
            ep.usr_fifo_num    = 1u + static_cast<uint32_t>(li % 2u); // 1 (off 0x00) or 2 (off 0x80)
            ep.regs_offset     = ((ep.usr_fifo_num - 1u) & 1u) == 0u
                                     ? kG2NicDoorbell0SubOffset
                                     : kG2NicDoorbell1SubOffset;
            ep.fifo_size_bytes = 512u; // 64 entries -> 62 usable credits
            ep.fifo_pi         = 0u;
            ep.fifo_ci         = 0u;
            ep.qp_handle       = 0xCAFE0000ULL + static_cast<uint64_t>(ep_idx + 1u);
            ep.qp_num          = 1000u + static_cast<uint32_t>(self_rank * 64u + ep_idx);
            ep.wq_depth        = wq_depth;
            ep.initial_wqe_pi  = 0u;
            ep.peer_rx_scratch_va[0] =
                0x100200000000ULL +
                static_cast<uint64_t>(p) * 0x10000000ULL +
                static_cast<uint64_t>(self_rank) * 0x00200000ULL;
            ep.peer_rx_scratch_va[1] = ep.peer_rx_scratch_va[0] + 0x01000000ULL;
            ep.peer_sob_rx_lbw27[0]  = peer_sob0_27;
            ep.peer_sob_rx_lbw27[1]  = peer_sob1_27;
            if (opt_swq_rings) ep.swq_ring = (*opt_swq_rings)[ep_idx].data();
            if (opt_rwq_rings) ep.rwq_ring = (*opt_rwq_rings)[ep_idx].data();
            cfg.endpoints.push_back(ep);
            ++ep_idx;
        }
    }
    return cfg;
}

// ============================================================================
// Test 1: Opt-In Lever Defaults & Adaptive 1L/3L Routing
// ============================================================================

void test_lever_and_adaptive_links() {
    static_assert(kDefaultLeverEnabled == false, "roce_inchain_doorbell must default OFF");
    InChainDoorbellConfig def_cfg{};
    REQUIRE(!def_cfg.enabled);
    REQUIRE(!def_cfg.allow_node_b);

    bool enabled = true;
    REQUIRE(parse_roce_inchain_doorbell_lever("off", enabled) && !enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("0", enabled) && !enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("FALSE", enabled) && !enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("no", enabled) && !enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("on", enabled) && enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("1", enabled) && enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("True", enabled) && enabled);
    REQUIRE(parse_roce_inchain_doorbell_lever("YES", enabled) && enabled);

    // Invalid inputs fail closed.
    enabled = true;
    REQUIRE(!parse_roce_inchain_doorbell_lever(nullptr, enabled) && !enabled);
    REQUIRE(!parse_roce_inchain_doorbell_lever("", enabled) && !enabled);
    REQUIRE(!parse_roce_inchain_doorbell_lever("maybe", enabled) && !enabled);
    REQUIRE(!parse_roce_inchain_doorbell_lever("2", enabled) && !enabled);

    REQUIRE(!read_roce_inchain_doorbell_env("0"));
    REQUIRE(!read_roce_inchain_doorbell_env("off"));
    REQUIRE(!read_roce_inchain_doorbell_env("garbage_value"));
    REQUIRE(read_roce_inchain_doorbell_env("1"));
    REQUIRE(read_roce_inchain_doorbell_env("on"));

    // Adaptive link policy (W20 Option B: <= 32 KiB -> 1L, >= 64 KiB -> 3L).
    REQUIRE(select_adaptive_links_per_peer(8192u) == 1u);   // B=1 K=0 (8 KiB)
    REQUIRE(select_adaptive_links_per_peer(32768u) == 1u);  // 32 KiB
    REQUIRE(select_adaptive_links_per_peer(65536u) == 3u);  // DF2 q=8 (64 KiB)
    REQUIRE(select_adaptive_links_per_peer(524288u) == 3u); // C=8 DF2 (512 KiB)
    REQUIRE(select_adaptive_links_per_peer(786432u) == 3u); // C=12 DF2 (768 KiB)
    REQUIRE(select_adaptive_links_per_peer(65536u, 2u) == 2u);

    ++g_tests_passed;
    std::printf("[PASS] test_lever_and_adaptive_links\n");
}

// ============================================================================
// Test 2: Exact MSG_LONG Doorbell Packet Dword Encoding & Alignment
// ============================================================================

void test_msg_long_doorbell_encoding_and_alignment() {
    // Verify NIC UMR LBW/LBU derivation against gaudi2_blocks.h ground truth.
    uint64_t lbw64 = 0ULL;
    uint32_t lbu32 = 0u;
    uint8_t peer = 0xFFu;
    InChainFallbackReason reason = InChainFallbackReason::kPlanBuildFailed;
    std::string err;

    // Module 4, NIC 0 -> Peer 7 (Node A), usr_fifo_num=1 (UMR0 DB0 @ +0x00).
    REQUIRE(derive_and_validate_db_fifo_lbw(4u, 0u, 1u, 0x00u, kNodeAModuleMask, false,
                                            0x1000007FFD400000ULL, lbw64, lbu32, peer,
                                            &reason, &err));
    REQUIRE(reason == InChainFallbackReason::kNone);
    REQUIRE(lbw64 == 0x1000007FFD400000ULL);
    REQUIRE(lbu32 == 0xFD400000u);
    REQUIRE(peer == 7u);

    // Module 4, NIC 11 (macro 5, port 1) -> Peer 5, usr_fifo_num=2 (UMR0 DB1 @ +0x80).
    const uint64_t expect_nic11_db1 =
        kG2Nic0Umr0Doorbell0Base + 5ULL * kG2NicMacroCfgStride +
        1ULL * kG2NicPortCfgStride + 0x80ULL;
    REQUIRE(derive_and_validate_db_fifo_lbw(4u, 11u, 2u, 0x80u, kNodeAModuleMask, false,
                                            expect_nic11_db1, lbw64, lbu32, peer,
                                            &reason, &err));
    REQUIRE(lbw64 == expect_nic11_db1);
    REQUIRE(lbu32 == (kG2LbuWindowBase + static_cast<uint32_t>(expect_nic11_db1 - kG2CfgBase)));
    REQUIRE(peer == 5u);

    // Verify exact 2x32-bit doorbell dword packing and 2x16B MSG_LONG pair encoding.
    DoorbellDwords dw{};
    REQUIRE(encode_doorbell_dwords(/*wqe_pi=*/0x123u, /*qp_num=*/0x000ABCDEu,
                                   /*hw_nic=*/11u, /*wq_depth=*/1024u, dw, &err));
    REQUIRE(dw.dw0 == 0x00000123u);
    REQUIRE(dw.dw1 == ((11u << 24) | 0x000ABCDEu));

    const auto pair = encode_doorbell_msg_long_pair(lbw64, dw, /*eng_barrier_before=*/true);
    static_assert(sizeof(pair) == 32u, "MSG_LONG doorbell pair must be 32 bytes");
    REQUIRE(pair[0].opcode == ge::kQmanMsgLong);
    REQUIRE(pair[0].weakly_ordered == 0u);
    REQUIRE(pair[0].no_snoop == 0u);
    REQUIRE(pair[0].op == 0u);
    REQUIRE(pair[0].eng_barrier == 1u);
    REQUIRE(pair[0].msg_barrier == 1u);
    REQUIRE(pair[0].swtc == 0u);
    REQUIRE(pair[0].addr == lbw64);
    REQUIRE(pair[0].value == dw.dw0);

    REQUIRE(pair[1].opcode == ge::kQmanMsgLong);
    REQUIRE(pair[1].weakly_ordered == 0u);
    REQUIRE(pair[1].no_snoop == 0u);
    REQUIRE(pair[1].op == 0u);
    REQUIRE(pair[1].eng_barrier == 0u);
    REQUIRE(pair[1].msg_barrier == 1u);
    REQUIRE(pair[1].swtc == 0u);
    REQUIRE(pair[1].addr == lbw64 + 4ULL);
    REQUIRE(pair[1].value == dw.dw1);

    // Verify raw little-endian wire layout (dw0 at byte offset 0, dw1 at byte offset 16).
    uint8_t wire[32]{};
    std::memcpy(wire, pair.data(), sizeof(wire));
    uint32_t raw_dw0 = 0u, raw_hdr0 = 0u, raw_dw1 = 0u, raw_hdr1 = 0u;
    uint64_t raw_addr0 = 0ULL, raw_addr1 = 0ULL;
    std::memcpy(&raw_dw0, wire + 0u, 4u);
    std::memcpy(&raw_hdr0, wire + 4u, 4u);
    std::memcpy(&raw_addr0, wire + 8u, 8u);
    std::memcpy(&raw_dw1, wire + 16u, 4u);
    std::memcpy(&raw_hdr1, wire + 20u, 4u);
    std::memcpy(&raw_addr1, wire + 24u, 8u);
    REQUIRE(raw_dw0 == dw.dw0);
    REQUIRE(raw_dw1 == dw.dw1);
    REQUIRE(raw_addr0 == lbw64);
    REQUIRE(raw_addr1 == lbw64 + 4ULL);
    // QmanPacketMsgLong word1: opcode[28:24]=3, eng_barrier[29], swtc[30]=0, msg_barrier[31]=1.
    REQUIRE(((raw_hdr0 >> 24) & 0xFFu) == ((1u << 7) | (1u << 5) | ge::kQmanMsgLong));
    REQUIRE(((raw_hdr1 >> 24) & 0xFFu) == ((1u << 7) | ge::kQmanMsgLong));
    REQUIRE((raw_hdr0 & 0x00FFFFFFu) == 0u);
    REQUIRE((raw_hdr1 & 0x00FFFFFFu) == 0u);

    ++g_tests_passed;
    std::printf("[PASS] test_msg_long_doorbell_encoding_and_alignment\n");
}

// ============================================================================
// Test 3: TP2 & TP4 SOB Monitor/Wait + Signal Sequence & Bit-Exact Reduction
// ============================================================================

void test_tp2_and_tp4_sob_monitor_wait_signal_sequence() {
    std::string err;

    // 3A. TP2 (8 KiB -> adaptive 1 link/peer, 90 calls/step, kCausalPerCall).
    {
        std::vector<std::vector<G2NicSqWqe>> swqs;
        std::vector<std::vector<G2NicRqWqe>> rwqs;
        auto cfg = make_valid_config(/*world_size=*/2u, /*self_rank=*/0u, /*payload_bytes=*/8192u,
                                     /*calls_per_step=*/90u, SobResetPolicy::kCausalPerCall,
                                     /*use_node_b=*/false, /*wq_depth=*/1024u, &swqs, &rwqs);
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));
        REQUIRE(plan.valid && !plan.should_fallback_to_host_roce());
        REQUIRE(plan.world_size == 2u);
        REQUIRE(plan.active_links_per_peer == 1u);
        REQUIRE(plan.expected_signals_per_call == 1u);
        REQUIRE(plan.calls_per_step == 90u);
        REQUIRE(plan.patch_sites.size() == 90u);
        REQUIRE(plan.max_sob_value_reached == 1u);
        REQUIRE(verify_inchain_doorbell_packets(plan, &err));

        // Verify init monitor QMAN stream = 6 x 16B MSG_LONG (2 SOB zeroes + 4 MON config regs).
        REQUIRE(plan.init_monitor_qman_stream.size() == 6u * sizeof(ge::QmanPacketMsgLong));
        SmMonitorRegAddrs mon{};
        REQUIRE(compute_sm_mon_addrs(1u, 384u, mon));
        ge::QmanPacketMsgLong init_pkts[6]{};
        std::memcpy(init_pkts, plan.init_monitor_qman_stream.data(), sizeof(init_pkts));
        REQUIRE(init_pkts[0].value == 0u && init_pkts[1].value == 0u);
        REQUIRE(init_pkts[2].addr == mon.pay_addrl);
        REQUIRE(init_pkts[3].addr == mon.pay_addrh);
        REQUIRE(init_pkts[4].addr == mon.pay_data && init_pkts[4].value == 1u);
        REQUIRE(init_pkts[5].addr == mon.config &&
                init_pkts[5].value == ge::make_g2_mon_config(2560u, 0u, false, false, false));

        // Verify pre-staged circular kSob SQ/RQ WQEs (even=bank 0, odd=bank 1, reduction_cfg==0).
        REQUIRE(swqs.size() == 1u && swqs[0].size() == 1024u);
        for (uint32_t s = 0u; s < 1024u; ++s) {
            const uint32_t b = s & 1u;
            const auto& w = swqs[0][s];
            REQUIRE(w.opcode == static_cast<uint64_t>(G2NicWqeOpcode::kLinear));
            REQUIRE(w.reduction_opcode == 0u); // Plain RDMA WRITE (zero HW BF16 ADD!)
            REQUIRE(w.completion_type == static_cast<uint32_t>(G2NicCmplMode::kSob));
            REQUIRE(w.size == 8192u);
            REQUIRE(w.tag == ((1u << 31) | 1u));
            REQUIRE(w.remote_sync_object == cfg.endpoints[0].peer_sob_rx_lbw27[b]);
            const uint64_t rva = static_cast<uint64_t>(w.remote_address_lo) |
                                 (static_cast<uint64_t>(w.remote_address_hi) << 32);
            REQUIRE(rva == cfg.endpoints[0].peer_rx_scratch_va[b]);

            const auto& rq = rwqs[0][s];
            REQUIRE(rq.completion_type == static_cast<uint32_t>(G2NicCmplMode::kNone));
            REQUIRE(rq.sob_command == 0u);
        }
    }

    // 3B. TP4 (64 KiB DF2 q=8 -> adaptive 3 links/peer = 9 signals/call, 90 calls/step,
    //     both kMonotonicStepTail AND Node B opt-in @ 768 KiB C=12).
    {
        auto cfg = make_valid_config(/*world_size=*/4u, /*self_rank=*/2u, /*payload_bytes=*/65536u,
                                     /*calls_per_step=*/90u, SobResetPolicy::kMonotonicStepTail,
                                     /*use_node_b=*/false, /*wq_depth=*/1024u);
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));
        REQUIRE(plan.valid);
        REQUIRE(plan.active_links_per_peer == 3u);
        REQUIRE(plan.expected_signals_per_call == 9u);
        REQUIRE(plan.endpoints.size() == 9u);
        REQUIRE(plan.patch_sites.size() == 90u * 9u);
        // 45 calls per bank x 9 signals/call = 405 max SOB value (<< 28000).
        REQUIRE(plan.max_sob_value_reached == 405u);
        REQUIRE(verify_inchain_doorbell_packets(plan, &err));

        // Verify per-call MON_ARM target progression and tail resets strictly at calls 88 & 89.
        SmMonitorRegAddrs mon{};
        REQUIRE(compute_sm_mon_addrs(1u, 384u, mon));
        for (uint32_t c = 0u; c < 90u; ++c) {
            const uint32_t b = c & 1u;
            const uint16_t expect_sob = (b == 0u) ? 2560u : 2561u;
            const uint16_t expect_tgt = static_cast<uint16_t>(((c / 2u) + 1u) * 9u);
            const auto& bind = plan.reduction_bindings[c];
            REQUIRE(bind.bank == b);
            REQUIRE(bind.wait_sob_id == expect_sob);
            REQUIRE(bind.wait_sob_target == expect_tgt);
            REQUIRE(bind.reset_sob_after_reduce == (c == 88u || c == 89u));

            // Canonical reduction slots MUST be strictly [0, 1, 2, 3], with self_rank=2 using local_src_va!
            for (uint32_t r = 0u; r < 4u; ++r) {
                REQUIRE(bind.canonical_rank_order[r] == r);
                if (r == 2u) {
                    REQUIRE(bind.canonical_slot_va[r] == cfg.local_src_va);
                } else {
                    REQUIRE(bind.canonical_slot_va[r] == cfg.local_rx_scratch_va[b][r]);
                }
            }

            // Decode MON_ARM + FENCE3 packets in per_call_wait_qman[c].
            REQUIRE(plan.per_call_wait_qman[c].size() ==
                    sizeof(ge::QmanPacketMsgLong) + sizeof(ge::QmanPacketFence));
            ge::QmanPacketMsgLong arm_pkt{};
            ge::QmanPacketFence fence_pkt{};
            std::memcpy(&arm_pkt, plan.per_call_wait_qman[c].data(), sizeof(arm_pkt));
            std::memcpy(&fence_pkt,
                        plan.per_call_wait_qman[c].data() + sizeof(arm_pkt),
                        sizeof(fence_pkt));
            REQUIRE(arm_pkt.opcode == ge::kQmanMsgLong);
            REQUIRE(arm_pkt.addr == mon.arm);
            REQUIRE(arm_pkt.value == ge::make_g2_mon_arm(expect_sob, expect_tgt, false));
            REQUIRE(fence_pkt.opcode == ge::kQmanFence);
            REQUIRE(fence_pkt.id == kG2ChainQmanFenceId);
            REQUIRE(fence_pkt.target_val == 1u && fence_pkt.dec_val == 1u);

            // Reset packet emitted ONLY on calls 88 (bank 0) and 89 (bank 1).
            if (c == 88u || c == 89u) {
                REQUIRE(plan.per_call_reset_qman[c].size() == sizeof(ge::QmanPacketMsgLong));
                ge::QmanPacketMsgLong rst_pkt{};
                std::memcpy(&rst_pkt, plan.per_call_reset_qman[c].data(), sizeof(rst_pkt));
                uint64_t sob_lbw = 0ULL;
                uint32_t sob27 = 0u, sob_lbu = 0u;
                REQUIRE(compute_sm_sob_addrs(1u, expect_sob, sob_lbw, sob27, sob_lbu));
                REQUIRE(rst_pkt.opcode == ge::kQmanMsgLong);
                REQUIRE(rst_pkt.addr == sob_lbw);
                REQUIRE(rst_pkt.value == 0u);
                REQUIRE(rst_pkt.eng_barrier == 1u && rst_pkt.msg_barrier == 1u);
            } else {
                REQUIRE(plan.per_call_reset_qman[c].empty());
            }
        }
    }

    // 3C. Node B TP4 (Cards 0..3 with explicit allow_node_b=true) at C=12 768 KiB.
    {
        auto cfg = make_valid_config(/*world_size=*/4u, /*self_rank=*/0u, /*payload_bytes=*/786432u,
                                     /*calls_per_step=*/90u, SobResetPolicy::kCausalPerCall,
                                     /*use_node_b=*/true, /*wq_depth=*/1024u);
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));
        REQUIRE(plan.valid && plan.active_links_per_peer == 3u && plan.endpoints.size() == 9u);
        for (const auto& ep : plan.endpoints) {
            REQUIRE(ep.remote_module <= 3u); // Strictly isolated within Node B 0..3!
        }
        REQUIRE(verify_inchain_doorbell_packets(plan, &err));
    }

    // 3C-W24. Wave 24 Bug #1 regression: TP4 3x100G full 9-endpoint provisioned topology works for BOTH
    // small 8 KiB payloads (1L adaptive subset -> 3 active endpoints, 3 signals/call) AND >=64 KiB
    // (3L full stripe -> 9 active endpoints, 9 signals/call), while odd counts (5 or 10) fail closed!
    {
        auto cfg9 = make_valid_config(/*world_size=*/4u, /*self_rank=*/0u, /*payload_bytes=*/65536u,
                                      /*calls_per_step=*/90u, SobResetPolicy::kCausalPerCall,
                                      /*use_node_b=*/true, /*wq_depth=*/1024u);
        REQUIRE(cfg9.endpoints.size() == 9u);

        // Adaptive 1L on 8 KiB payload with all 9 provisioned TP4 3x100G endpoints.
        cfg9.payload_bytes = 8192u;
        cfg9.links_per_peer_override = 0u;
        InChainAllReduceStepPlan plan_1l{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg9, plan_1l));
        REQUIRE(plan_1l.valid);
        REQUIRE(plan_1l.active_links_per_peer == 1u);
        REQUIRE(plan_1l.endpoints.size() == 3u);
        REQUIRE(plan_1l.expected_signals_per_call == 3u);
        for (const auto& ep : plan_1l.endpoints) {
            REQUIRE(ep.link_idx == 0u);
            REQUIRE(ep.stripe_offset == 0u);
            REQUIRE(ep.stripe_bytes == 8192u);
        }
        REQUIRE(verify_inchain_doorbell_packets(plan_1l, &err));

        // Explicit 3L override on 8 KiB payload uses all 9 provisioned endpoints cleanly.
        cfg9.links_per_peer_override = 3u;
        InChainAllReduceStepPlan plan_3l_ovr{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg9, plan_3l_ovr));
        REQUIRE(plan_3l_ovr.valid && plan_3l_ovr.active_links_per_peer == 3u);
        REQUIRE(plan_3l_ovr.endpoints.size() == 9u);
        REQUIRE(plan_3l_ovr.expected_signals_per_call == 9u);
        REQUIRE(verify_inchain_doorbell_packets(plan_3l_ovr, &err));

        // Adaptive 3L on 512 KiB payload uses all 9 provisioned endpoints.
        cfg9.payload_bytes = 524288u;
        cfg9.links_per_peer_override = 0u;
        InChainAllReduceStepPlan plan_3l{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg9, plan_3l));
        REQUIRE(plan_3l.valid && plan_3l.active_links_per_peer == 3u);
        REQUIRE(plan_3l.endpoints.size() == 9u);
        REQUIRE(plan_3l.expected_signals_per_call == 9u);
        REQUIRE(verify_inchain_doorbell_packets(plan_3l, &err));

        // Non-multiple / invalid counts (5 or 10 endpoints) MUST still fail closed!
        auto cfg_bad5 = cfg9;
        cfg_bad5.payload_bytes = 8192u;
        cfg_bad5.endpoints.resize(5u);
        InChainAllReduceStepPlan plan_bad{};
        REQUIRE(!build_inchain_allreduce_step_plan(cfg_bad5, plan_bad));
        REQUIRE(plan_bad.fallback_reason == InChainFallbackReason::kInvalidQpHandle);

        auto cfg_bad10 = cfg9;
        cfg_bad10.payload_bytes = 8192u;
        cfg_bad10.endpoints.push_back(cfg9.endpoints[0]);
        REQUIRE(!build_inchain_allreduce_step_plan(cfg_bad10, plan_bad));
        REQUIRE(plan_bad.fallback_reason == InChainFallbackReason::kInvalidQpHandle);
    }

    // 3D. Deterministic TP4 FP32 RNE BF16 reduction bit-exactness across arbitrary RDMA arrival order.
    {
        constexpr size_t kNumel = 64u;
        std::array<std::vector<uint16_t>, 4> rank_src;
        for (uint32_t r = 0u; r < 4u; ++r) rank_src[r].resize(kNumel);
        for (size_t i = 0u; i < kNumel; ++i) {
            // Adversarial non-associative cancellation values where unordered HW BF16-ADD drifts!
            rank_src[0][i] = fp32_to_bf16_bits(16384.0f + static_cast<float>(i));
            rank_src[1][i] = fp32_to_bf16_bits(-16384.0f);
            rank_src[2][i] = fp32_to_bf16_bits(0.125f * static_cast<float>((i % 7u) + 1u));
            rank_src[3][i] = fp32_to_bf16_bits(0.0625f * static_cast<float>((i % 5u) + 1u));
        }

        // Simulate 4 ranks receiving peers' stripes in DIFFERENT arrival permutations into
        // disjoint `rx_scratch[src_rank]` slots, then reducing in canonical order [0, 1, 2, 3].
        std::array<std::vector<uint16_t>, 4> rank_out;
        const uint32_t arrival_orders[4][3] = {
            {3u, 1u, 2u},
            {2u, 3u, 0u},
            {1u, 0u, 3u},
            {0u, 2u, 1u},
        };
        for (uint32_t self = 0u; self < 4u; ++self) {
            std::array<std::vector<uint16_t>, 4> rx_slots;
            for (uint32_t k = 0u; k < 3u; ++k) {
                const uint32_t src = arrival_orders[self][k];
                rx_slots[src] = rank_src[src]; // Plain RDMA WRITE into rx_slots[src]
            }
            const uint16_t* ptrs[4] = {};
            for (uint32_t r = 0u; r < 4u; ++r) {
                ptrs[r] = (r == self) ? rank_src[self].data() : rx_slots[r].data();
            }
            rank_out[self].resize(kNumel);
            reduce_bf16_canonical_fp32_rne(ptrs, 4u, kNumel, rank_out[self].data());
        }
        // All 4 ranks MUST match bit-for-bit identically!
        for (uint32_t r = 1u; r < 4u; ++r) {
            REQUIRE(rank_out[r] == rank_out[0]);
        }
    }

    ++g_tests_passed;
    std::printf("[PASS] test_tp2_and_tp4_sob_monitor_wait_signal_sequence\n");
}

// ============================================================================
// Test 4: 10,000-Step Wrap-Around & Multi-Step Counter Hygiene
// ============================================================================

void test_10000_step_wraparound_and_counter_hygiene() {
    std::string err;
    constexpr uint32_t kSteps    = 10000u;
    constexpr uint32_t kCalls    = 90u;
    constexpr uint32_t kWqDepth  = 256u; // Wraps 3,515+ full WQE ring cycles over 900,000 calls!

    for (SobResetPolicy policy : {SobResetPolicy::kCausalPerCall,
                                  SobResetPolicy::kMonotonicStepTail}) {
        auto cfg = make_valid_config(/*world_size=*/4u, /*self_rank=*/1u, /*payload_bytes=*/65536u,
                                     kCalls, policy, /*use_node_b=*/false, kWqDepth);
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));

        InChainStepCounterState state;
        REQUIRE(state.init(plan, &err));

        for (uint32_t step = 1u; step <= kSteps; ++step) {
            InChainFallbackReason r = InChainFallbackReason::kPlanBuildFailed;
            REQUIRE(state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/true, &r, &err));
            REQUIRE(r == InChainFallbackReason::kNone);

            // Spot-check full packet binary verification around WQE & FIFO wrap boundaries!
            if (step <= 4u || step == 255u || step == 256u || step == 257u ||
                step == 1000u || step == 5000u || step >= kSteps - 1u) {
                REQUIRE(verify_inchain_doorbell_packets(plan, &err));
                const uint32_t expect_pi =
                    static_cast<uint32_t>((static_cast<uint64_t>(step) * kCalls) & (kWqDepth - 1u));
                for (const auto& ep : state.endpoints()) {
                    REQUIRE(ep.wqe_pi == expect_pi);
                    REQUIRE(ep.fifo_pi == ep.fifo_ci); // Zero leaked FIFO entries
                }
            }
        }

        const auto& sum = state.summary();
        REQUIRE(sum.steps_completed == kSteps);
        REQUIRE(sum.total_ar_calls == static_cast<uint64_t>(kSteps) * kCalls);
        REQUIRE(sum.total_doorbells_patched == static_cast<uint64_t>(kSteps) * kCalls * 9ULL);
        REQUIRE(!sum.any_sob_overflow);
        REQUIRE(!sum.any_monotonicity_violation);
        REQUIRE(sum.current_sob_value[0] == 0u);
        REQUIRE(sum.current_sob_value[1] == 0u);
        REQUIRE(sum.peak_fifo_occupancy == 1u);
        if (policy == SobResetPolicy::kCausalPerCall) {
            REQUIRE(sum.peak_sob_value == 9u);
            REQUIRE(sum.total_sob_resets == static_cast<uint64_t>(kSteps) * kCalls);
        } else {
            REQUIRE(sum.peak_sob_value == 405u);
            REQUIRE(sum.total_sob_resets == static_cast<uint64_t>(kSteps) * 2ULL);
        }
    }

    // Verify DB FIFO +1 HW CI lag credit exhaustion guard when FIFO is NOT drained:
    // 512 B FIFO = 64 entries -> 62 usable credits -> 63rd doorbell MUST fail closed!
    {
        auto cfg = make_valid_config(/*world_size=*/2u, /*self_rank=*/0u, /*payload_bytes=*/8192u,
                                     /*calls_per_step=*/62u, SobResetPolicy::kCausalPerCall,
                                     /*use_node_b=*/false, /*wq_depth=*/256u);
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));
        InChainStepCounterState state;
        REQUIRE(state.init(plan, &err));

        InChainFallbackReason r = InChainFallbackReason::kNone;
        // First 62 entries succeed without drain.
        REQUIRE(state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/false, &r, &err));
        REQUIRE(r == InChainFallbackReason::kNone);
        // Next step needs entry #63 -> MUST fail closed preserving +1 HW CI lag!
        REQUIRE(!state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/false, &r, &err));
        REQUIRE(r == InChainFallbackReason::kFifoCreditExhausted);

        // Once hardware CI catches up, patching cleanly resumes.
        REQUIRE(state.update_endpoint_fifo_ci(0u, state.endpoints()[0].fifo_pi));
        REQUIRE(state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/false, &r, &err));
        REQUIRE(r == InChainFallbackReason::kNone);
    }

    ++g_tests_passed;
    std::printf("[PASS] test_10000_step_wraparound_and_counter_hygiene\n");
}

// ============================================================================
// Test 5: Exhaustive Fail-Closed Rejection & Fallback Checks
// ============================================================================

void test_fail_closed_rejections() {
    auto expect_fail = [](const InChainDoorbellConfig& cfg, InChainFallbackReason expected) {
        InChainAllReduceStepPlan plan{};
        REQUIRE(!build_inchain_allreduce_step_plan(cfg, plan));
        REQUIRE(!plan.valid);
        REQUIRE(plan.should_fallback_to_host_roce());
        REQUIRE(plan.fallback_reason == expected);
        REQUIRE(!plan.error_detail.empty());
    };

    // 1. Disabled lever (`roce_inchain_doorbell=off`, default).
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.enabled = false;
        expect_fail(cfg, InChainFallbackReason::kLeverDisabled);
    }

    // 2. Unsupported TP sizes (0, 1, 3, 5, 6, 16) + TP8 without allow_cross_node_tp8 opt-in.
    for (uint32_t bad_ws : {0u, 1u, 3u, 5u, 6u, 16u}) {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.world_size = bad_ws;
        expect_fail(cfg, InChainFallbackReason::kUnsupportedWorldSize);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.world_size = 8u;
        cfg.allow_cross_node_tp8 = false;
        expect_fail(cfg, InChainFallbackReason::kModuleDisallowed);
    }

    // 3. Invalid DB_FIFO LBW addresses (out of BAR window, unaligned, wrong UMR slot, scale-out NIC).
    REQUIRE(!validate_db_fifo_lbw_range(0ULL));
    REQUIRE(!validate_db_fifo_lbw_range(kG2CfgBase));                     // Not in NIC UMR window
    REQUIRE(!validate_db_fifo_lbw_range(kG2Nic0Umr0Doorbell0Base + 4ULL));// Unaligned (+4)
    REQUIRE(!validate_db_fifo_lbw_range(kG2Nic0Umr0Doorbell0Base + 0x10ULL)); // Invalid sub-offset
    REQUIRE(!validate_db_fifo_lbw_range(kG2NicUmrWindowEnd));             // Past end
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].explicit_db_fifo_lbw = 0x1000007FF0000000ULL;
        expect_fail(cfg, InChainFallbackReason::kInvalidDbFifoAddr);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].hw_nic = 8u; // Scale-out NIC forbidden
        expect_fail(cfg, InChainFallbackReason::kInvalidDbFifoAddr);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].usr_fifo_num = 0u; // Must be 1..30
        expect_fail(cfg, InChainFallbackReason::kInvalidDbFifoAddr);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].regs_offset = 0x80u; // Mismatches odd usr_fifo_num=1 (expects 0x00)
        expect_fail(cfg, InChainFallbackReason::kInvalidDbFifoAddr);
    }

    // 4. Node B default refusal & cross-node NIC refusal.
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, true, 1024u);
        cfg.allow_node_b = false; // Refused without explicit opt-in!
        expect_fail(cfg, InChainFallbackReason::kModuleDisallowed);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].hw_nic = 2u; // Module 4 NIC 2 -> Node B module 3 (cross-node forbidden!)
        expect_fail(cfg, InChainFallbackReason::kModuleDisallowed);
    }

    // 5. Zero QP handle, zero QPN, invalid wq_depth.
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].qp_handle = 0ULL;
        expect_fail(cfg, InChainFallbackReason::kInvalidQpHandle);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].qp_num = 0u;
        expect_fail(cfg, InChainFallbackReason::kInvalidQpHandle);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].wq_depth = 300u; // Not power of 2
        expect_fail(cfg, InChainFallbackReason::kInvalidQpHandle);
    }

    // 6. Invalid SOB mapping / collisions / zero fence address / invalid remote kSob LBW27.
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.sync.sob_rx[1] = cfg.sync.sob_rx[0];
        expect_fail(cfg, InChainFallbackReason::kInvalidSobMapping);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.sync.sob_rx[0] = 2554u; // Collides with reserved PreparedChain compute SOB!
        expect_fail(cfg, InChainFallbackReason::kInvalidSobMapping);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.sync.engine_fence_rdata_addr = 0ULL;
        expect_fail(cfg, InChainFallbackReason::kInvalidSobMapping);
    }
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].peer_sob_rx_lbw27[0] = 0x00001234u; // Outside DCORE0..3 SM range
        expect_fail(cfg, InChainFallbackReason::kInvalidSobMapping);
    }

    // 7. SOB 15-bit safe overflow, odd calls_per_step (both policies), odd initial_wqe_pi, & track_tx_sob.
    {
        auto cfg = make_valid_config(4u, 0u, 65536u, 89u, SobResetPolicy::kMonotonicStepTail, false, 1024u);
        expect_fail(cfg, InChainFallbackReason::kSobOverflowOrMonotonicity);
    }
    {
        // internal W22 P1-2: Odd calls_per_step must fail closed under kCausalPerCall too (bank parity!)
        auto cfg = make_valid_config(4u, 0u, 8192u, 91u, SobResetPolicy::kCausalPerCall, false, 1024u);
        expect_fail(cfg, InChainFallbackReason::kSobOverflowOrMonotonicity);
    }
    {
        // internal W22 P1-2: Odd initial_wqe_pi must fail closed (WQE slot 1 targets bank 1 while call 0 waits bank 0!)
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.endpoints[0].initial_wqe_pi = 1u;
        expect_fail(cfg, InChainFallbackReason::kInvalidQpHandle);
    }
    {
        // internal W22 P1-3: track_tx_sob=true must fail closed until TX SOB init/wait/reset is implemented!
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.sync.track_tx_sob = true;
        expect_fail(cfg, InChainFallbackReason::kInvalidSobMapping);
    }
    {
        // 7000 calls -> 3500/bank * 9 = 31500 > 28000 safe ceiling!
        auto cfg = make_valid_config(4u, 0u, 65536u, 7000u, SobResetPolicy::kMonotonicStepTail, false, 1024u);
        expect_fail(cfg, InChainFallbackReason::kSobOverflowOrMonotonicity);
    }

    // 8. Invalid payload spec (odd BF16 byte size, zero src VA).
    {
        auto cfg = make_valid_config(4u, 0u, 8192u, 90u, SobResetPolicy::kCausalPerCall, false, 1024u);
        cfg.payload_bytes = 8193u;
        expect_fail(cfg, InChainFallbackReason::kInvalidPayloadSpec);
    }

    ++g_tests_passed;
    std::printf("[PASS] test_fail_closed_rejections\n");
}

// ============================================================================
// Test 6: internal A1 P0 Transactional Snapshot/Rollback & Live FIFO CI Hygiene
// ============================================================================

void test_astra_p0_snapshot_rollback_and_live_ci() {
    std::string err;
    auto cfg = make_valid_config(/*world_size=*/4u, /*self_rank=*/0u, /*payload_bytes=*/8192u,
                                 /*calls_per_step=*/30u, SobResetPolicy::kMonotonicStepTail,
                                 /*use_node_b=*/true, /*wq_depth=*/1024u);
    InChainAllReduceStepPlan plan{};
    REQUIRE(build_inchain_allreduce_step_plan(cfg, plan));

    InChainStepCounterState state;
    REQUIRE(state.init(plan, &err));

    // 1. Transactional snapshot/rollback: failed collective submit must NOT leak WQE/FIFO indices!
    const auto snap0 = state.save_snapshot();
    REQUIRE(snap0.valid);
    InChainFallbackReason r = InChainFallbackReason::kPlanBuildFailed;
    REQUIRE(state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/false, &r, &err));
    REQUIRE(state.summary().steps_completed == 1ULL);
    REQUIRE(state.endpoints()[0].wqe_pi == 30u);
    REQUIRE(state.restore_snapshot(snap0));
    REQUIRE(state.summary().steps_completed == 0ULL);
    REQUIRE(state.endpoints()[0].wqe_pi == 0u);
    REQUIRE(state.endpoints()[0].fifo_pi == 0u);

    // 2. Live hardware `fifo_ci` sampling across 200 consecutive steps with simulate_causal_drain=false.
    for (uint32_t step = 0u; step < 200u; ++step) {
        for (size_t ei = 0u; ei < state.endpoints().size(); ++ei) {
            REQUIRE(state.update_endpoint_fifo_ci(ei, state.endpoints()[ei].fifo_pi));
        }
        REQUIRE(state.prepare_and_patch_step(plan, /*simulate_causal_drain=*/false, &r, &err));
        REQUIRE(r == InChainFallbackReason::kNone);
    }
    REQUIRE(state.summary().steps_completed == 200ULL);
    REQUIRE(!state.summary().any_sob_overflow);
    REQUIRE(!state.summary().any_monotonicity_violation);

    ++g_tests_passed;
    std::printf("[PASS] test_astra_p0_snapshot_rollback_and_live_ci\n");
}

} // namespace

int main() {
    test_lever_and_adaptive_links();
    test_msg_long_doorbell_encoding_and_alignment();
    test_tp2_and_tp4_sob_monitor_wait_signal_sequence();
    test_10000_step_wraparound_and_counter_hygiene();
    test_fail_closed_rejections();
    test_astra_p0_snapshot_rollback_and_live_ci();

    std::printf("ALL %d test_banz_roce_inchain_doorbell SUITES PASSED (CPU-ONLY, 0 CARDS TOUCHED)\n",
                g_tests_passed);
    return 0;
}
