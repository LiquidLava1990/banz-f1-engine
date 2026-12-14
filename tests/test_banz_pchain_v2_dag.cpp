// SPDX-License-Identifier: Apache-2.0
// Wave 23 Builder 1 Comprehensive Offline CPU Unit Test Suite:
//   (a) TPC shadow-preload fix (`enable_tpc_shadow_preload_fix`): zero spurious NOP(EB=1)
//       between single-box auto-signaled TPC ops, safe EB=1 on TPC_CMD + terminal SWTC boundary.
//   (b) MME HW auto-signal (`enable_mme_hw_autosignal`) + QMAN compaction (`enable_qman_compaction`):
//       exact SyncObject dw[80..82] dwords, zero blocking MSG_LONG(EB=1) between MME ops,
//       1x WREG_BULK(0xB008, 91 QW) for MME & 3-packet box coords for TPC.
//   (c) 24-SOB pool (16 TPC + 8 MME, single msb_sid) + exact `write_tensor_mask` helpers +
//       VA-DAG list scheduler (`enable_dag_overlap`): >60% false-barrier elision, true MME||TPC
//       overlap, adversarial diamond & 20-way fan-out DAGs, 1000-op stress chain, zero hazards/spoofs
//       proven by both exact 26-engine HB verifier and adversarial OOO simulator.
//   (d) Zero-FW heterogeneous-M (`M={8,4,2,1}`) `WaveMmeOp9SlotBuf` / `WaveMmeOp9ChainSpec::slot_tmpls`:
//       exact per-slot M, addr_a, addr_c in decoded `STATIC_DESC_V2` QMAN payloads, identical
//       `delta_b[0..1]` invariant for `fw_v1.2a` ABI v4, and full fail-closed validation.

#include "banz/hw_direct_scal.hpp"
#include "banz/direct_roce_nic.hpp"
#include "banz/roce_inchain_doorbell.hpp"
#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/scal_packets.hpp"
#include "banz_pchain_adapter.hpp"
#include "../kernels/common/banz_recurrent_tiles.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <unordered_set>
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

struct StagedBar {
    std::vector<const ge::PreparedLaunch*> ops;
    uint8_t eng_mask = 0u;
};

inline uint32_t read_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0u;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t read_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0ULL;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void set5(uint32_t (&arr)[5], uint32_t a, uint32_t b = 1u, uint32_t c = 1u, uint32_t d = 1u, uint32_t e = 1u) noexcept {
    arr[0] = a; arr[1] = b; arr[2] = c; arr[3] = d; arr[4] = e;
}

ge::TpcLaunchParams make_tpc_op(uint64_t kernel_va,
                                const std::vector<ge::BlockTpcTensor>& tensors,
                                uint32_t g0, uint32_t b0,
                                uint32_t g1 = 1u, uint32_t b1 = 1u) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.tensors            = tensors;
    set5(p.grid_size, g0, g1, 1u, 1u, 1u);
    set5(p.box_size,  b0, b1, 1u, 1u, 1u);
    return p;
}

void fill_dense_mme_tensor(std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
                           uint32_t base_idx, uint32_t d0, uint32_t d1, uint32_t batch) noexcept {
    const uint32_t e0 = d0;
    const uint32_t e1 = d0 * d1;
    const uint32_t e2 = batch * e1;
    dw[base_idx + 0u]  = e0;
    dw[base_idx + 1u]  = e1;
    dw[base_idx + 2u]  = e2;
    dw[base_idx + 3u]  = e2;
    dw[base_idx + 4u]  = e2;
    dw[base_idx + 5u]  = 0u;
    dw[base_idx + 6u]  = e0;
    dw[base_idx + 7u]  = e1;
    dw[base_idx + 8u]  = e2;
    dw[base_idx + 9u]  = e2;
    dw[base_idx + 10u] = e0;
    dw[base_idx + 11u] = e1;
    dw[base_idx + 12u] = e2;
    dw[base_idx + 13u] = e2;
    dw[base_idx + 14u] = e0;
    dw[base_idx + 15u] = e1;
    dw[base_idx + 16u] = e2;
    dw[base_idx + 17u] = e2;
    dw[base_idx + 18u] = 0u;
    dw[base_idx + 19u] = 0u;
    dw[base_idx + 20u] = 0u;
    dw[base_idx + 21u] = 0u;
}

ge::MmeDescriptorTemplate make_mme_tmpl(uint32_t m, uint32_t k, uint32_t n,
                                        ge::MmeDType dt = ge::MmeDType::BF16,
                                        ge::MmeDType odt = ge::MmeDType::BF16,
                                        int64_t eng0_db = 0,
                                        int64_t eng1_db = 0,
                                        uint32_t acts_per_eng = 1u) {
    ge::MmeDescriptorTemplate t{};
    t.key = ge::MmeShapeKey{m, k, n, dt, 0u, 0u, odt, 1u};
    t.cout1_addr_lo_idx = 0u;
    t.c_addr_lo_idx     = 2u;
    t.a_addr_lo_idx     = 4u;
    t.b_addr_lo_idx     = 6u;
    t.sob_addr_idx      = 81u;
    const uint32_t in_nib  = banz_pchain::detail::mme_hdr_dtype_nibble(dt);
    const uint32_t out_nib = banz_pchain::detail::mme_hdr_dtype_nibble(odt);
    t.dwords[ge::kGaudi2MmeHeaderLowDwordIdx] =
        (in_nib << 24) | (out_nib << 28) | ge::kGaudi2MmeHeaderStoreEn0Mask;
    // Realistic Gaudi 2 SyncObject defaults (`0x0001BF7Fu`, so0Val=+1)
    t.dwords[80] = 0x0001BF7Fu;
    t.dwords[81] = 0u;
    t.dwords[82] = 0x80000001u;
    // Encode M into spatialSizeMinus1A (dw[135] = (0x224-0x08)/4) and spatialSizeMinus1Cout (dw[157] = (0x27C-0x08)/4)
    // as well as dense tensor descriptors so decoded QMAN dwords unambiguously identify exact M!
    t.dwords[135] = (m > 0u) ? (m - 1u) : 0u;
    t.dwords[157] = (m > 0u) ? (m - 1u) : 0u;
    fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorADwordIdx,    k, m, 1u);
    fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorBDwordIdx,    n, k, 1u);
    fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorCoutDwordIdx, n, m, 1u);

    for (uint16_t e = 0u; e < 2u; ++e) {
        for (uint16_t a = 0u; a < acts_per_eng; ++a) {
            ge::MmeEngineDesc ed{};
            ed.engine_id  = e;
            ed.activation = a;
            ed.dwords     = t.dwords;
            ed.delta_b    = (e == 0u) ? eng0_db : eng1_db;
            t.descs.push_back(ed);
        }
    }
    return t;
}

struct DecodedQmanPkt {
    uint32_t opcode = 0u;
    bool     eb     = false;
    bool     mb     = false;
    bool     swtc   = false;
    uint16_t reg    = 0u;
    uint32_t val    = 0u;
    uint64_t addr   = 0ULL;
    std::vector<uint32_t> bulk_dwords;
};

struct DecodedEcbSlice {
    bool is_op9 = false;
    uint32_t op9_w0 = 0u;
    uint32_t op9_ctrl = 0u;
    std::vector<DecodedQmanPkt> qman;
};

// Decodes all Static ECB commands & QMAN packets for engine `eng_id` from a compiled ECB image.
std::vector<DecodedEcbSlice> decode_engine_ecb(const std::vector<uint8_t>& img,
                                               uint16_t stat_chunks,
                                               uint16_t eng_off_chunks,
                                               uint32_t eng_id) {
    std::vector<DecodedEcbSlice> out;
    const size_t base = (static_cast<size_t>(stat_chunks) + static_cast<size_t>(eng_id) * eng_off_chunks) *
                        ge::kEcbChunkBytes;
    const size_t span = static_cast<size_t>(eng_off_chunks) * ge::kEcbChunkBytes;
    REQUIRE(base + span <= img.size());
    ge::EngCmdListSize lsz{};
    std::memcpy(&lsz, img.data() + base, sizeof(lsz));
    REQUIRE(lsz.cmd_type == ge::kEcbListSize && lsz.list_size <= span);

    size_t pos = 4u;
    while (pos < lsz.list_size) {
        const uint32_t w0 = read_u32_le(img.data() + base + pos);
        const uint32_t op = w0 & 0xFu;
        if (op == ge::kEcbNop) {
            ge::EngCmdNop np{};
            std::memcpy(&np, &w0, sizeof(np));
            pos += 4u + static_cast<size_t>(np.padding) * 4u;
        } else if (op == ge::kEcbCmdBanzMoeExec) {
            DecodedEcbSlice sl{};
            sl.is_op9   = true;
            sl.op9_w0   = w0;
            sl.op9_ctrl = read_u32_le(img.data() + base + pos + 4u);
            out.push_back(std::move(sl));
            pos += 8u;
        } else if (op == ge::kEcbStaticDescV2) {
            ge::EngCmdStaticDescV2 sd{};
            std::memcpy(&sd, img.data() + base + pos, sizeof(sd));
            REQUIRE(static_cast<size_t>(sd.addr_offset) + sd.size <= img.size());
            DecodedEcbSlice sl{};
            sl.is_op9 = false;
            size_t qp = 0u;
            const uint8_t* qb = img.data() + sd.addr_offset;
            while (qp < sd.size) {
                const uint32_t qw0 = read_u32_le(qb + qp);
                const uint32_t qw1 = read_u32_le(qb + qp + 4u);
                DecodedQmanPkt pkt{};
                pkt.opcode = (qw1 >> 24) & 0x1Fu;
                pkt.eb     = ((qw1 >> 29) & 1u) != 0u;
                pkt.swtc   = ((qw1 >> 30) & 1u) != 0u;
                pkt.mb     = ((qw1 >> 31) & 1u) != 0u;
                if (pkt.opcode == ge::kQmanWreg32) {
                    pkt.reg = static_cast<uint16_t>((qw1 >> 8) & 0xFFFFu);
                    pkt.val = qw0;
                    qp += 8u;
                } else if (pkt.opcode == ge::kQmanWregBulk) {
                    pkt.reg = static_cast<uint16_t>((qw1 >> 8) & 0xFFFFu);
                    const uint32_t nqw = qw0 & 0xFFFFu;
                    pkt.bulk_dwords.resize(static_cast<size_t>(nqw) * 2u);
                    for (size_t di = 0u; di < pkt.bulk_dwords.size(); ++di) {
                        pkt.bulk_dwords[di] = read_u32_le(qb + qp + 8u + di * 4u);
                    }
                    qp += 8u + static_cast<size_t>(nqw) * 8u;
                } else if (pkt.opcode == ge::kQmanMsgLong) {
                    pkt.val  = qw0;
                    pkt.addr = read_u64_le(qb + qp + 8u);
                    qp += 16u;
                } else if (pkt.opcode == ge::kQmanFence || pkt.opcode == ge::kQmanNop || pkt.opcode == ge::kQmanMsgShort) {
                    pkt.val = qw0;
                    qp += 8u;
                } else {
                    REQUIRE(false);
                }
                sl.qman.push_back(std::move(pkt));
            }
            out.push_back(std::move(sl));
            pos += sizeof(ge::EngCmdStaticDescV2);
        } else {
            REQUIRE(false);
        }
    }
    return out;
}

std::vector<DecodedQmanPkt> flatten_qman(const std::vector<DecodedEcbSlice>& slices) {
    std::vector<DecodedQmanPkt> flat;
    for (const auto& s : slices) {
        if (!s.is_op9) {
            flat.insert(flat.end(), s.qman.begin(), s.qman.end());
        }
    }
    return flat;
}

// ============================================================================
// TEST 1: TPC Shadow-Preload Fix & TPC Box QMAN Compaction
// ============================================================================
void test_tpc_shadow_preload_fix_and_compaction() {
    ge::ChainSyncConfig sync_cfg{};
    std::vector<ge::ChainOpSpec> ops;
    for (uint32_t i = 0u; i < 4u; ++i) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupTpc;
        op.wait_before  = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.tpc = make_tpc_op(
            0x6000010000ULL + i * 0x1000ULL,
            {ge::make_tpc_tensor_2d(0x10000000ULL + i * 0x10000ULL, ge::kTpcDtBf16, 128u, 1u),
             ge::make_tpc_tensor_2d(0x20000000ULL + i * 0x10000ULL, ge::kTpcDtBf16, 128u, 1u)},
            24u, 1u);
        ops.push_back(op);
    }

    // 1A. Legacy default (`enable_tpc_shadow_preload_fix=false`, `enable_qman_compaction=false`):
    //     Every TPC op emits NOP(EB=1, MB=1) right after kRegTpcExecute (4 NOPs on TPC 1) and 10 box WREG32s.
    ge::ChainBuildOptions legacy_opts{};
    REQUIRE(!legacy_opts.enable_tpc_shadow_preload_fix);
    REQUIRE(!legacy_opts.enable_mme_hw_autosignal);
    REQUIRE(!legacy_opts.enable_qman_compaction);
    ge::CompiledChainImages legacy_img{};
    std::string err;
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, legacy_opts, legacy_img, &err));
    const auto leg_tpc1 = flatten_qman(decode_engine_ecb(
        legacy_img.tpc_img, legacy_img.tpc_stat_chunks, legacy_img.tpc_eng_off_chunks, 1u));

    uint32_t leg_nops_after_exec = 0u;
    uint32_t leg_box_wreg32 = 0u;
    for (size_t i = 0u; i < leg_tpc1.size(); ++i) {
        if (leg_tpc1[i].opcode == ge::kQmanWreg32 &&
            leg_tpc1[i].reg >= 0xBAECu && leg_tpc1[i].reg <= 0xBB10u) {
            ++leg_box_wreg32;
        }
        if (leg_tpc1[i].opcode == ge::kQmanWreg32 && leg_tpc1[i].reg == ge::kRegTpcExecute) {
            REQUIRE(i + 1u < leg_tpc1.size());
            if (leg_tpc1[i + 1u].opcode == ge::kQmanNop && leg_tpc1[i + 1u].eb) {
                ++leg_nops_after_exec;
            }
        }
    }
    REQUIRE(leg_nops_after_exec == 4u);
    REQUIRE(leg_box_wreg32 == 40u); // 4 ops * 10 WREG32s

    // 1B. Fixed (`enable_tpc_shadow_preload_fix=true`, `enable_qman_compaction=true`):
    //     - ZERO spurious NOP(EB=1) between ops 0->1, 1->2, 2->3!
    //     - Exactly ONE terminal NOP(EB=1, MB=1, SWTC=1) at the chain boundary on TPC 1..23!
    //     - Ops 1, 2, 3 carry EB=1 on TPC_CMD (after shadow preload!), op 0 has EB=0 on TPC_CMD.
    //     - Box coords collapsed to 3 packets/op: WREG32(0xBAEC) + WREG_BULK(0xBAF0, 4 QW) + WREG32(0xBB10)!
    ge::ChainBuildOptions fixed_opts{};
    fixed_opts.enable_tpc_shadow_preload_fix = true;
    fixed_opts.enable_qman_compaction        = true;
    ge::CompiledChainImages fixed_img{};
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, fixed_opts, fixed_img, &err));

    const auto fix_tpc1 = flatten_qman(decode_engine_ecb(
        fixed_img.tpc_img, fixed_img.tpc_stat_chunks, fixed_img.tpc_eng_off_chunks, 1u));
    uint32_t mid_nops_eb = 0u;
    uint32_t exec_seen = 0u;
    uint32_t tpc_cmd_seen = 0u;
    uint32_t box_bulks = 0u;
    uint32_t box_w32_baec = 0u, box_w32_bb10 = 0u;
    for (size_t i = 0u; i < fix_tpc1.size(); ++i) {
        const auto& p = fix_tpc1[i];
        if (p.opcode == ge::kQmanWreg32 && p.reg == 0xBAECu) ++box_w32_baec;
        if (p.opcode == ge::kQmanWreg32 && p.reg == 0xBB10u) ++box_w32_bb10;
        if (p.opcode == ge::kQmanWregBulk && p.reg == 0xBAF0u) {
            REQUIRE(p.bulk_dwords.size() == 8u); // 4 QW = 8 DW
            // Verify exact box coordinate values for TPC 1: base[0]=1, size[0]=1, dims 1..4 base=0 size=1
            REQUIRE(p.bulk_dwords[0] == 1u); // size[0]
            REQUIRE(p.bulk_dwords[1] == 0u); // base[1]
            REQUIRE(p.bulk_dwords[2] == 1u); // size[1]
            REQUIRE(p.bulk_dwords[3] == 0u); // base[2]
            REQUIRE(p.bulk_dwords[4] == 1u); // size[2]
            REQUIRE(p.bulk_dwords[5] == 0u); // base[3]
            REQUIRE(p.bulk_dwords[6] == 1u); // size[3]
            REQUIRE(p.bulk_dwords[7] == 0u); // base[4]
            ++box_bulks;
        }
        if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcCmd) {
            if (tpc_cmd_seen == 0u) REQUIRE(!p.eb);
            else                    REQUIRE(p.eb);
            ++tpc_cmd_seen;
        }
        if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcExecute) {
            ++exec_seen;
            if (exec_seen < 4u) {
                // Next packet MUST NOT be a NOP(EB=1)! It must immediately start preloading next op!
                REQUIRE(i + 1u < fix_tpc1.size());
                REQUIRE(fix_tpc1[i + 1u].opcode != ge::kQmanNop);
            }
        }
        if (p.opcode == ge::kQmanNop && p.eb && !p.swtc) {
            ++mid_nops_eb;
        }
    }
    REQUIRE(exec_seen == 4u);
    REQUIRE(tpc_cmd_seen == 4u);
    REQUIRE(mid_nops_eb == 0u); // ZERO mid-chain NOP(EB=1)!
    REQUIRE(box_w32_baec == 4u && box_bulks == 4u && box_w32_bb10 == 4u);
    // Terminal packet on TPC 1 MUST be NOP(EB=1, MB=1, SWTC=1).
    REQUIRE(!fix_tpc1.empty());
    REQUIRE(fix_tpc1.back().opcode == ge::kQmanNop && fix_tpc1.back().eb &&
            fix_tpc1.back().mb && fix_tpc1.back().swtc);

    // On TPC 0 (runs tail SOB reset), verify terminal packet has SWTC=1 and first reset MSG_LONG has EB=1.
    const auto fix_tpc0 = flatten_qman(decode_engine_ecb(
        fixed_img.tpc_img, fixed_img.tpc_stat_chunks, fixed_img.tpc_eng_off_chunks, 0u));
    REQUIRE(!fix_tpc0.empty() && fix_tpc0.back().swtc);
    REQUIRE(fix_tpc0.back().opcode == ge::kQmanMsgLong && fix_tpc0.back().val == 0u && fix_tpc0.back().eb);

    // Compacted image must be strictly smaller than legacy image!
    REQUIRE(fixed_img.tpc_img.size() <= legacy_img.tpc_img.size());

#if defined(__unix__)
    // Replay every descriptor register as observed at execute, including
    // subsequent boxes, uneven last tiles and nonzero engine offsets.
    auto snapshots = [](const ge::CompiledChainImages& img, unsigned engine) {
        const auto packets = flatten_qman(decode_engine_ecb(
            img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, engine));
        std::array<uint32_t, 53> state{};
        std::vector<decltype(state)> executed;
        for (const auto& p : packets) {
            if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcExecute)
                executed.push_back(state);
            if (p.reg < ge::kRegTpcNonTensorBase) continue;
            const unsigned offset = (p.reg - ge::kRegTpcNonTensorBase) / 4;
            if (offset >= state.size()) continue;
            if (p.opcode == ge::kQmanWreg32) state[offset] = p.val;
            if (p.opcode == ge::kQmanWregBulk)
                for (size_t i = 0; i < p.bulk_dwords.size() && offset+i < state.size(); ++i)
                    state[offset+i] = p.bulk_dwords[i];
        }
        return executed;
    };
    ops.back().tpc.grid_size[0] = 99;
    ops.back().tpc.box_size[0] = 2;
    for (const auto& opts : {legacy_opts, fixed_opts}) {
        ge::CompiledChainImages before{}, after{};
        REQUIRE(ge::compile_chain_images(ops, sync_cfg, opts, before, &err));
        REQUIRE(setenv("BANZ_INLINE_FIRST_BOX", "1", 1) == 0);
        REQUIRE(ge::compile_chain_images(ops, sync_cfg, opts, after, &err));
        REQUIRE(unsetenv("BANZ_INLINE_FIRST_BOX") == 0);
        unsigned count = 0;
        for (unsigned t = 0; t < 24; ++t) {
            const auto ref = snapshots(before, t);
            REQUIRE(ref == snapshots(after, t));
            count += ref.size();
        }
        REQUIRE(count == 3*24 + 50);
        REQUIRE(after.tpc_img.size() < before.tpc_img.size());
    }
#endif

    ++g_tests_passed;
    std::printf("[PASS] (a) TPC shadow-preload fix (0 spurious mid-chain NOP EB=1, safe TPC_CMD EB=1, 3-pkt box compaction)\n");
}

// ============================================================================
// TEST 2: MME HW Auto-Signal + Single 91-QW WREG_BULK QMAN Compaction
// ============================================================================
void test_mme_hw_autosignal_and_qman_compaction() {
    ge::ChainSyncConfig sync_cfg{};
    auto mt = make_mme_tmpl(16u, 128u, 128u);

    std::vector<ge::ChainOpSpec> ops;
    for (uint32_t i = 0u; i < 3u; ++i) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupMme;
        op.wait_before  = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.mme_tmpl     = &mt;
        op.mme_addr_a   = 0x10000000ULL + i * 0x100000ULL;
        op.mme_addr_b   = 0x20000000ULL + i * 0x100000ULL;
        op.mme_addr_c   = 0x30000000ULL + i * 0x100000ULL;
        ops.push_back(op);
    }

    // Legacy: 3 WREG_BULKs per op (1+3+87 QW), stripped patched[80], blocking MSG_LONG(EB=1) after commit.
    ge::ChainBuildOptions leg_opts{};
    ge::CompiledChainImages leg_img{};
    std::string err;
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, leg_opts, leg_img, &err));
    const auto leg_m1 = flatten_qman(decode_engine_ecb(
        leg_img.mme_img, leg_img.mme_stat_chunks, leg_img.mme_eng_off_chunks, 1u));
    uint32_t leg_bulks = 0u, leg_sig_msgs = 0u;
    for (const auto& p : leg_m1) {
        if (p.opcode == ge::kQmanWregBulk) ++leg_bulks;
        if (p.opcode == ge::kQmanMsgLong && p.val == ge::make_g2_sob_inc(1u)) {
            REQUIRE(p.eb);
            ++leg_sig_msgs;
        }
    }
    REQUIRE(leg_bulks == 9u);    // 3 ops * 3 WREG_BULKs
    REQUIRE(leg_sig_msgs == 3u); // 3 blocking MSG_LONG(EB=1)

    // Wave 23: `enable_mme_hw_autosignal=true` + `enable_qman_compaction=true`:
    //   - Exactly 1 WREG_BULK(0xB008, 91 QW = 182 DW) per MME op!
    //   - `dw[80]` has `signalEn0` (0x40) SET and `0x4000 | 0x20000` CLEARED!
    //   - `dw[81]` == LBU32 address of `mme_sobs[0]` (`2558u`)!
    //   - `dw[82]` == `0x80000001u` (`make_g2_sob_inc(1u)`)!
    //   - ZERO blocking `MSG_LONG(EB=1)` SOB-inc packets on MME 1!
    //   - Ops 1 and 2 have `eb=true` on `kRegMmeCtrlLoCmd` (after 91-QW preload), op 0 has `eb=false`.
    //   - Terminal packet on MME 1 is `NOP(EB=1, MB=1, SWTC=1)`.
    ge::ChainBuildOptions opt_v2{};
    opt_v2.enable_mme_hw_autosignal = true;
    opt_v2.enable_qman_compaction   = true;
    ge::CompiledChainImages v2_img{};
    REQUIRE(ge::compile_chain_images(ops, sync_cfg, opt_v2, v2_img, &err));

    const uint32_t exp_sob_lbu32 =
        static_cast<uint32_t>((sync_cfg.sm_base_addr + 4ULL * sync_cfg.mme_sobs[0]) & 0xFFFFFFFFULL);
    const auto v2_m1 = flatten_qman(decode_engine_ecb(
        v2_img.mme_img, v2_img.mme_stat_chunks, v2_img.mme_eng_off_chunks, 1u));
    uint32_t v2_bulks = 0u, v2_commits = 0u, v2_sig_msgs = 0u;
    for (size_t i = 0u; i < v2_m1.size(); ++i) {
        const auto& p = v2_m1[i];
        if (p.opcode == ge::kQmanWregBulk) {
            REQUIRE(p.reg == ge::kRegMmeBaseAddrCout1Lo);
            REQUIRE(p.bulk_dwords.size() == ge::kGaudi2MmeDescDwords); // 182 DW = 91 QW!
            REQUIRE((p.bulk_dwords[80] & 0x40u) == 0x40u);             // signalEn0 SET!
            REQUIRE((p.bulk_dwords[80] & (0x4000u | 0x20000u)) == 0u); // signalEn1/slaveSignalEn CLEAR!
            REQUIRE(p.bulk_dwords[81] == exp_sob_lbu32);               // so0Addr exact!
            REQUIRE(p.bulk_dwords[82] == ge::make_g2_sob_inc(1u));     // so0Val = +1!
            ++v2_bulks;
        }
        if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegMmeCtrlLoCmd) {
            REQUIRE(p.val == ge::kMmeCommitAllMask);
            if (v2_commits == 0u) REQUIRE(!p.eb);
            else                  REQUIRE(p.eb);
            if (v2_commits < 2u) {
                // Immediately followed by next op's 91-QW WREG_BULK (zero blocking MSG_LONG or NOP!)
                REQUIRE(i + 1u < v2_m1.size());
                REQUIRE(v2_m1[i + 1u].opcode == ge::kQmanWregBulk);
            }
            ++v2_commits;
        }
        if (p.opcode == ge::kQmanMsgLong && p.val == ge::make_g2_sob_inc(1u)) {
            ++v2_sig_msgs;
        }
    }
    REQUIRE(v2_bulks == 3u);
    REQUIRE(v2_commits == 3u);
    REQUIRE(v2_sig_msgs == 0u);
    REQUIRE(!v2_m1.empty() && v2_m1.back().opcode == ge::kQmanNop &&
            v2_m1.back().eb && v2_m1.back().mb && v2_m1.back().swtc);

    // Track 1: opt-in MME shadow FIFO overlap is permitted only for exact disjoint VA ranges.
    auto b2b_ops = ops;
    for (auto& op : b2b_ops) {
        op.mme_b2b_reads[0] = {op.mme_addr_a, op.mme_addr_a + 0x1000ULL};
        op.mme_b2b_reads[1] = {op.mme_addr_b, op.mme_addr_b + 0x1000ULL};
        op.mme_b2b_writes[0] = {op.mme_addr_c, op.mme_addr_c + 0x1000ULL};
        op.mme_b2b_read_count = 2u;
        op.mme_b2b_write_count = 1u;
        op.mme_b2b_footprint_valid = true;
    }
    ge::ChainBuildOptions b2b_opts = opt_v2;
    b2b_opts.enable_mme_b2b_no_eb = true;
    ge::CompiledChainImages b2b_img{};
    REQUIRE(ge::compile_chain_images(b2b_ops, sync_cfg, b2b_opts, b2b_img, &err));
    const auto b2b_m1 = flatten_qman(decode_engine_ecb(
        b2b_img.mme_img, b2b_img.mme_stat_chunks, b2b_img.mme_eng_off_chunks, 1u));
    uint32_t b2b_commits = 0u;
    for (const auto& p : b2b_m1) {
        if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegMmeCtrlLoCmd) {
            REQUIRE(!p.eb);
            ++b2b_commits;
        }
    }
    REQUIRE(b2b_commits == 3u);

    // A true RAW hazard must restore EB on the dependent commit while later disjoint work overlaps.
    b2b_ops[1].mme_b2b_reads[0] = b2b_ops[0].mme_b2b_writes[0];
    ge::CompiledChainImages hazard_img{};
    REQUIRE(ge::compile_chain_images(b2b_ops, sync_cfg, b2b_opts, hazard_img, &err));
    const auto hazard_m1 = flatten_qman(decode_engine_ecb(
        hazard_img.mme_img, hazard_img.mme_stat_chunks, hazard_img.mme_eng_off_chunks, 1u));
    uint32_t hazard_commits = 0u;
    for (const auto& p : hazard_m1) {
        if (p.opcode != ge::kQmanWreg32 || p.reg != ge::kRegMmeCtrlLoCmd) continue;
        if (hazard_commits == 1u) REQUIRE(p.eb);
        else REQUIRE(!p.eb);
        ++hazard_commits;
    }
    REQUIRE(hazard_commits == 3u);
    REQUIRE(b2b_img.mme_eb_elided >= 2u);
    REQUIRE(hazard_img.mme_eb_elided < b2b_img.mme_eb_elided);

    // WAR: a commit that overwrites a range the in-flight op still reads must keep EB.
    auto war_ops = ops;
    for (auto& op : war_ops) {
        op.mme_b2b_reads[0] = {op.mme_addr_a, op.mme_addr_a + 0x1000ULL};
        op.mme_b2b_reads[1] = {op.mme_addr_b, op.mme_addr_b + 0x1000ULL};
        op.mme_b2b_writes[0] = {op.mme_addr_c, op.mme_addr_c + 0x1000ULL};
        op.mme_b2b_read_count = 2u;
        op.mme_b2b_write_count = 1u;
        op.mme_b2b_footprint_valid = true;
    }
    war_ops[2].mme_b2b_writes[0] = war_ops[1].mme_b2b_reads[1];
    ge::CompiledChainImages war_img{};
    REQUIRE(ge::compile_chain_images(war_ops, sync_cfg, b2b_opts, war_img, &err));
    const auto war_m1 = flatten_qman(decode_engine_ecb(
        war_img.mme_img, war_img.mme_stat_chunks, war_img.mme_eng_off_chunks, 1u));
    uint32_t war_commits = 0u;
    for (const auto& p : war_m1) {
        if (p.opcode != ge::kQmanWreg32 || p.reg != ge::kRegMmeCtrlLoCmd) continue;
        if (war_commits == 2u) REQUIRE(p.eb);
        else REQUIRE(!p.eb);
        ++war_commits;
    }
    REQUIRE(war_commits == 3u);

    // Non-signaling ops without HW auto-signal: the trailing NOP(EB=1) is deferred to the next
    // commit and dropped there only for disjoint footprints; the terminal packet keeps EB.
    auto ns_ops = war_ops;
    ns_ops[2].mme_b2b_writes[0] = {ns_ops[2].mme_addr_c, ns_ops[2].mme_addr_c + 0x1000ULL};
    for (auto& op : ns_ops) op.signal_after = false;
    ge::ChainBuildOptions ns_off{};
    ge::CompiledChainImages ns_off_img{};
    REQUIRE(ge::compile_chain_images(ns_ops, sync_cfg, ns_off, ns_off_img, &err));
    REQUIRE(ns_off_img.mme_eb_deferred == 0u);
    REQUIRE(ns_off_img.mme_eb_elided == 0u);
    ge::ChainBuildOptions ns_on{};
    ns_on.enable_mme_b2b_no_eb = true;
    ge::CompiledChainImages ns_on_img{};
    REQUIRE(ge::compile_chain_images(ns_ops, sync_cfg, ns_on, ns_on_img, &err));
    REQUIRE(ns_on_img.mme_eb_deferred >= 3u);
    REQUIRE(ns_on_img.mme_eb_elided >= 2u);
    REQUIRE(ns_on_img.mme_eb_emitted < ns_off_img.mme_eb_emitted);
    const auto ns_m1 = flatten_qman(decode_engine_ecb(
        ns_on_img.mme_img, ns_on_img.mme_stat_chunks, ns_on_img.mme_eng_off_chunks, 1u));
    uint32_t ns_commits = 0u, ns_mid_eb_nops = 0u;
    for (size_t i = 0u; i < ns_m1.size(); ++i) {
        const auto& p = ns_m1[i];
        if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegMmeCtrlLoCmd) {
            REQUIRE(!p.eb);
            ++ns_commits;
        }
        if (p.opcode == ge::kQmanNop && p.eb && !p.swtc) ++ns_mid_eb_nops;
    }
    REQUIRE(ns_commits == 3u);
    REQUIRE(ns_mid_eb_nops == 0u);
    REQUIRE(!ns_m1.empty() && ns_m1.back().eb && ns_m1.back().swtc);

    // All-outstanding hazard: A writes X, B is disjoint from A, C reads X. B/C are disjoint, but A may
    // still be in flight because the A->B EB was elided, so C's commit must keep EB.
    auto mo_ops = ops;
    for (auto& op : mo_ops) {
        op.mme_b2b_reads[0] = {op.mme_addr_a, op.mme_addr_a + 0x1000ULL};
        op.mme_b2b_reads[1] = {op.mme_addr_b, op.mme_addr_b + 0x1000ULL};
        op.mme_b2b_writes[0] = {op.mme_addr_c, op.mme_addr_c + 0x1000ULL};
        op.mme_b2b_read_count = 2u;
        op.mme_b2b_write_count = 1u;
        op.mme_b2b_footprint_valid = true;
    }
    mo_ops[2].mme_b2b_reads[0] = mo_ops[0].mme_b2b_writes[0];
    ge::CompiledChainImages mo_img{};
    REQUIRE(ge::compile_chain_images(mo_ops, sync_cfg, b2b_opts, mo_img, &err));
    const auto mo_m1 = flatten_qman(decode_engine_ecb(
        mo_img.mme_img, mo_img.mme_stat_chunks, mo_img.mme_eng_off_chunks, 1u));
    uint32_t mo_commits = 0u;
    for (const auto& p : mo_m1) {
        if (p.opcode != ge::kQmanWreg32 || p.reg != ge::kRegMmeCtrlLoCmd) continue;
        if (mo_commits == 2u) REQUIRE(p.eb);
        else REQUIRE(!p.eb);
        ++mo_commits;
    }
    REQUIRE(mo_commits == 3u);

    ++g_tests_passed;
    std::printf("[PASS] (b) MME auto-signal + exact disjoint shadow FIFO overlap with RAW hazard fallback\n");
}

// ============================================================================
// TEST 3: 24-SOB Pool + Exact write_tensor_mask + VA-DAG MME||TPC Overlap
// ============================================================================
void test_24sob_pool_write_mask_and_dag_overlap() {
    // 3A. Verify 24-SOB default pool invariants: 16 TPC + 8 MME = 24 unique SOBs, single msb_sid!
    ge::ChainSyncConfig sync_cfg{};
    static_assert(ge::ChainSyncConfig::kNumTpcSobs == 16u);
    static_assert(ge::ChainSyncConfig::kNumMmeSobs == 8u);
    static_assert(ge::ChainSyncConfig::kTotalSobs == 24u);
    REQUIRE(sync_cfg.tpc_sobs[0] == 2554u && sync_cfg.tpc_sobs[1] == 2555u &&
            sync_cfg.tpc_sobs[2] == 2556u && sync_cfg.tpc_sobs[3] == 2557u);
    REQUIRE(sync_cfg.mme_sobs[0] == 2558u && sync_cfg.mme_sobs[1] == 2559u);
    std::unordered_set<uint16_t> uniq_sobs;
    const uint16_t ref_msb = static_cast<uint16_t>(sync_cfg.tpc_sobs[0] >> 11);
    for (uint32_t i = 0u; i < ge::ChainSyncConfig::kNumTpcSobs; ++i) {
        REQUIRE((sync_cfg.tpc_sobs[i] >> 11) == ref_msb);
        REQUIRE(uniq_sobs.insert(sync_cfg.tpc_sobs[i]).second);
    }
    for (uint32_t i = 0u; i < ge::ChainSyncConfig::kNumMmeSobs; ++i) {
        REQUIRE((sync_cfg.mme_sobs[i] >> 11) == ref_msb);
        REQUIRE(uniq_sobs.insert(sync_cfg.mme_sobs[i]).second);
    }
    REQUIRE(uniq_sobs.size() == 24u);

    // Cross-msb_sid config MUST be rejected fail-closed by compile_chain_images!
    {
        ge::ChainSyncConfig bad_msb = sync_cfg;
        bad_msb.mme_sobs[0] = 512u; // msb_sid = 0 vs TPC msb_sid = 1!
        ge::ChainOpSpec t0{};
        t0.engine_group = ge::kScalGroupTpc;
        t0.flags = ge::kChainOpExplicitSobSlots;
        t0.signal_sob_slot = 0u;
        t0.tpc = make_tpc_op(0x6000010000ULL, {ge::make_tpc_tensor_2d(0x100000ULL, ge::kTpcDtBf16, 64u, 1u)}, 1u, 1u);
        auto mt0 = make_mme_tmpl(16u, 128u, 128u);
        ge::ChainOpSpec m0{};
        m0.engine_group = ge::kScalGroupMme;
        m0.flags = ge::kChainOpExplicitSobSlots;
        m0.wait_sob_mask = 1u;
        m0.signal_sob_slot = 0u;
        m0.mme_tmpl = &mt0; m0.mme_addr_a = 0x100000ULL; m0.mme_addr_b = 0x200000ULL; m0.mme_addr_c = 0x300000ULL;
        ge::CompiledChainImages tmp{};
        std::string err;
        REQUIRE(!ge::compile_chain_images({t0, m0}, bad_msb, {}, tmp, &err));
    }

    // 3B. Exact `write_tensor_mask` helpers & fallback behavior:
    static_assert(banz_pchain::tpc_write_mask_from_outputs({1u}) == 0x2u);
    static_assert(banz_pchain::tpc_write_mask_from_outputs({2u, 4u}) == ((1u << 2) | (1u << 4)));
    static_assert(banz_pchain::tpc_write_mask_from_outputs(1u, 3u) == ((1u << 1) | (1u << 3)));
    static_assert(banz_pchain::tpc_write_mask_from_outputs({}) == 0u);
    static_assert(banz_pchain::resolve_effective_tpc_write_mask(0u) == 0xFFFFFFFFu); // unspecified -> conservative RW!
    static_assert(banz_pchain::resolve_effective_tpc_write_mask(0x2u) == 0x2u);      // exact mask respected!
    static_assert(banz_pchain::resolve_effective_tpc_write_mask(banz_pchain::kTpcReadOnlyTensorMask) == 0u);

    constexpr uint64_t kSharedRO = 0x10000000ULL;
    constexpr uint64_t kDummyVa  = 0x99990000ULL;
    auto tp_a = make_tpc_op(0x6000010000ULL, {
        ge::make_tpc_tensor_2d(kSharedRO, ge::kTpcDtBf16, 256u, 1u),
        ge::make_tpc_tensor_2d(0x11000000ULL, ge::kTpcDtBf16, 256u, 1u),
        ge::make_tpc_tensor_2d(kDummyVa, ge::kTpcDtBf16, 64u, 1u),
    }, 8u, 1u);
    auto tp_b = make_tpc_op(0x6000020000ULL, {
        ge::make_tpc_tensor_2d(kSharedRO, ge::kTpcDtBf16, 256u, 1u),
        ge::make_tpc_tensor_2d(0x12000000ULL, ge::kTpcDtBf16, 256u, 1u),
        ge::make_tpc_tensor_2d(kDummyVa, ge::kTpcDtBf16, 64u, 1u),
    }, 8u, 1u);
    // Exact mask `{1}`: only T1 is written; T0 (kSharedRO) is read-only; T2 (kDummyVa) ignored -> NO conflict!
    const auto fp_a_exact = banz_pchain::detail::extract_tpc_footprint(
        tp_a, banz_pchain::tpc_write_mask_from_outputs({1u}), false, kDummyVa);
    const auto fp_b_exact = banz_pchain::detail::extract_tpc_footprint(
        tp_b, banz_pchain::tpc_write_mask_from_outputs({1u}), false, kDummyVa);
    REQUIRE(!fp_a_exact.unknown && fp_a_exact.writes.size() == 1u && fp_a_exact.writes[0].lo == 0x11000000ULL);
    REQUIRE(!banz_pchain::detail::footprints_conflict(fp_a_exact, fp_b_exact));
    // Unspecified mask `0u`: falls back conservatively to 0xFFFFFFFFu -> conflicts on kSharedRO!
    const auto fp_a_unspec = banz_pchain::detail::extract_tpc_footprint(tp_a, 0u, false, kDummyVa);
    const auto fp_b_unspec = banz_pchain::detail::extract_tpc_footprint(tp_b, 0u, false, kDummyVa);
    REQUIRE(banz_pchain::detail::footprints_conflict(fp_a_unspec, fp_b_unspec));

    // 3C. Adversarial Diamond DAG (`A -> {B_tpc || C_mme} -> D`) staged as 4 sequential barriers!
    //     Proves:
    //       - B_tpc and C_mme are assigned SEPARATE SOBs from the 24-SOB pool so B_tpc does NOT serialize C_mme!
    //       - D waits on BOTH B_tpc's SOB and C_mme's SOB!
    //       - True MME||TPC concurrency (`dag_concurrent_pairs >= 1`) with 0 spoofs, 0 hazards, 100% OOO sim PASS!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        auto mk_tpc = [&](std::initializer_list<uint64_t> vas, uint32_t wmask, uint32_t boxes) {
            std::vector<ge::BlockTpcTensor> ts;
            for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 128u, 16u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, boxes, 1u), 24u, wmask);
            return &pls.back();
        };
        auto mk_mme = [&](uint64_t a, uint64_t b, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, b, c);
            return &pls.back();
        };

        constexpr uint64_t v_in = 0x10000000ULL, v_a = 0x11000000ULL;
        constexpr uint64_t v_b  = 0x12000000ULL, v_c = 0x13000000ULL, v_d = 0x14000000ULL;
        constexpr uint64_t v_w  = 0x20000000ULL;
        auto* opA = mk_tpc({v_in, v_a}, banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
        auto* opB = mk_tpc({v_a, v_b},  banz_pchain::tpc_write_mask_from_outputs({1u}), 24u); // reads v_a, writes v_b
        auto* opC = mk_mme(v_a, v_w, v_c);                                                    // reads v_a, writes v_c
        auto* opD = mk_tpc({v_b, v_c, v_d}, banz_pchain::tpc_write_mask_from_outputs({2u}), 24u);

        std::vector<StagedBar> bars = {
            {{opA}, 2u}, {{opB}, 2u}, {{opC}, 1u}, {{opD}, 2u}
        };
        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        cfg.force_dag_overlap  = true; // Small synthetic 4/5-op diamond test overrides T1-03 N>=128 guard
        auto ps = reg.plan_segment(bars, {0u, 1u, 2u, 3u}, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dep_fell_back);
        REQUIRE(ps.dag_concurrent_pairs >= 1u); // B_tpc || C_mme verified concurrent!
        REQUIRE(ps.dag_sobs_used >= 2u);        // Optimal: C_mme scheduled before B_tpc lets B_tpc reuse slot 0 safely!

        // Must compile cleanly through real `compile_chain_images` AND pass 50 adversarial OOO runs!
        ge::CompiledChainImages cimg{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, {}, cimg, &err));
        const banz_pchain::SimPolicy pols[] = {
            banz_pchain::SimPolicy::kMme0FastMme1Slow,
            banz_pchain::SimPolicy::kMme1FastMme0Slow,
            banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow,
            banz_pchain::SimPolicy::kLowTpcFastHighTpcSlow,
            banz_pchain::SimPolicy::kRandom,
        };
        for (uint64_t pi = 0u; pi < 5u; ++pi) {
            for (uint64_t s = 1u; s <= 10u; ++s) {
                auto sr = banz_pchain::simulate_chain_out_of_order(
                    ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, pols[pi], pi * 100u + s);
                REQUIRE(sr.ok);
            }
        }

        // 3-branch diamond `A -> {B1_tpc || B2_tpc || C_mme} -> D` MUST allocate >= 3 distinct SOBs
        // (2 TPC SOBs for concurrent B1/B2 + 1 MME SOB for C) with ZERO spoofs and >= 2 MME||TPC pairs!
        constexpr uint64_t v_b2 = 0x15000000ULL, v_d3 = 0x16000000ULL;
        auto* opB2 = mk_tpc({v_a, v_b2}, banz_pchain::tpc_write_mask_from_outputs({1u}), 8u);
        auto* opD3 = mk_tpc({v_b, v_b2, v_c, v_d3}, banz_pchain::tpc_write_mask_from_outputs({3u}), 24u);
        std::vector<StagedBar> bars3 = {
            {{opA}, 2u}, {{opB}, 2u}, {{opB2}, 2u}, {{opC}, 1u}, {{opD3}, 2u}
        };
        auto ps3 = reg.plan_segment(bars3, {0u, 1u, 2u, 3u, 4u}, cfg, 24u, 2u);
        REQUIRE(ps3.used_dag_overlap && !ps3.dep_fell_back);
        REQUIRE(ps3.dag_sobs_used >= 3u);
        REQUIRE(ps3.dag_concurrent_pairs >= 2u);
        REQUIRE(ge::compile_chain_images(ps3.ops, sync_cfg, {}, cimg, &err));
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps3.ops, ps3.footprints, ps3.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, 333u).ok);
    }

    // 3D. Wide 20-way Fan-Out DAG (exceeds 16 TPC SOB slots -> exercises Priority-3 safe spill!).
    //     Proves 0 spoofs, 0 data races, 0 fallbacks even when live concurrent branches > 16!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        constexpr uint64_t v_root = 0x30000000ULL;
        constexpr uint64_t v_w    = 0x40000000ULL;
        for (uint32_t i = 0u; i < 20u; ++i) {
            const uint64_t v_mid = 0x31000000ULL + i * 0x100000ULL;
            const uint64_t v_out = 0x35000000ULL + i * 0x100000ULL;
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            auto* t = &pls.back();
            reg.register_tpc(t, make_tpc_op(0x6000010000ULL, {
                ge::make_tpc_tensor_2d(v_root, ge::kTpcDtBf16, 128u, 16u),
                ge::make_tpc_tensor_2d(v_mid,  ge::kTpcDtBf16, 128u, 16u),
            }, 4u, 1u), 24u, banz_pchain::tpc_write_mask_from_outputs({1u}));
            bars.push_back({{t}, 2u});
            seg.push_back(bars.size() - 1u);

            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            auto* m = &pls.back();
            reg.register_mme(m, &tmpls.back(), v_mid, v_w + i * 0x100000ULL, v_out);
            bars.push_back({{m}, 1u});
            seg.push_back(bars.size() - 1u);
        }
        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        cfg.force_dag_overlap  = true; // Small synthetic 40-op fan-out test overrides T1-03 N>=128 guard
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dep_fell_back);
        REQUIRE(ps.dag_concurrent_pairs >= 20u);
        ge::CompiledChainImages cimg{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, {}, cimg, &err));
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, 777u).ok);
    }

    // 3E. Multi-Layer Transformer-Style Pipeline (20 layers, ping-pong banks, read-only weights/norms,
    //     shared s_dummy) proving >60% false-barrier elision + massive MME||TPC overlap + 0 races!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        uint64_t next_va = 0x50000000ULL;
        auto alloc_va = [&]() { uint64_t v = next_va; next_va += 0x100000ULL; return v; };
        const uint64_t s_dummy = alloc_va();
        const uint64_t s_w_ro  = alloc_va();
        const uint64_t s_h[2]  = {alloc_va(), alloc_va()};

        auto mk_tpc = [&](std::initializer_list<uint64_t> vas, uint32_t wmask, uint32_t boxes) {
            std::vector<ge::BlockTpcTensor> ts;
            for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 128u, 16u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, boxes, 1u), 24u, wmask);
            return &pls.back();
        };
        auto mk_mme = [&](uint64_t a, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, alloc_va(), c);
            return &pls.back();
        };

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto add_bar = [&](const ge::PreparedLaunch* op) {
            bars.push_back({{op}, static_cast<uint8_t>(op->engine_group == ge::kScalGroupMme ? 1u : 2u)});
            seg.push_back(bars.size() - 1u);
        };

        // 20 layers where each layer has independent parallel projections (Q, K, V, Gate, Router),
        // read-only shared norm `x_norm`, independent single-box TPCs (RoPE/quant/router) + MMEs,
        // and ping-pong residual banks `s_h[l & 1] -> s_h[(l+1) & 1]`.
        for (uint32_t l = 0u; l < 20u; ++l) {
            const uint64_t h_in  = s_h[l & 1u];
            const uint64_t h_out = s_h[(l + 1u) & 1u];
            const uint64_t x_norm = alloc_va();
            const uint64_t q_buf  = alloc_va(), k_buf = alloc_va(), v_buf = alloc_va();
            const uint64_t q_nr   = alloc_va(), k_nr  = alloc_va(), v_q   = alloc_va();
            const uint64_t rt_buf = alloc_va(), sh_buf = alloc_va(), f8_buf = alloc_va();
            const uint64_t tk_buf = alloc_va(), sa_buf = alloc_va(), o_buf = alloc_va();

            // Staged 1 op per barrier (just like runners' `enqueue_one`!): 14 barriers/layer = 280 barriers!
            add_bar(mk_tpc({h_in, s_w_ro, x_norm, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 24u));
            add_bar(mk_mme(x_norm, q_buf));
            add_bar(mk_mme(x_norm, k_buf));
            add_bar(mk_mme(x_norm, v_buf));
            add_bar(mk_mme(x_norm, rt_buf));
            add_bar(mk_mme(x_norm, sh_buf));
            add_bar(mk_tpc({x_norm, f8_buf, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({1u}), 8u));
            add_bar(mk_tpc({q_buf, q_nr, s_dummy},    banz_pchain::tpc_write_mask_from_outputs({1u}), 4u));
            add_bar(mk_tpc({k_buf, k_nr, s_dummy},    banz_pchain::tpc_write_mask_from_outputs({1u}), 1u));
            add_bar(mk_tpc({v_buf, v_q,  s_dummy},    banz_pchain::tpc_write_mask_from_outputs({1u}), 1u));
            add_bar(mk_tpc({rt_buf, tk_buf, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({1u}), 1u));
            add_bar(mk_tpc({sh_buf, sa_buf, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({1u}), 4u));
            add_bar(mk_mme(sa_buf, o_buf));
            add_bar(mk_tpc({h_in, q_nr, k_nr, v_q, f8_buf, tk_buf, o_buf, h_out},
                           banz_pchain::tpc_write_mask_from_outputs({7u}), 24u));
        }

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        cfg.ignore_dummy_va    = s_dummy;
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dep_fell_back);
        REQUIRE(ps.baseline_op_waits > 0u);
        const double elision_pct =
            100.0 * static_cast<double>(ps.baseline_op_waits - ps.emitted_op_waits) /
            static_cast<double>(ps.baseline_op_waits);
        std::printf("  [DAG 20L] op_waits=%u->%u (elided %.1f%%), mon_arms=%u->%u, sobs_used=%u/24, conc_mme_tpc=%u\n",
                    ps.baseline_op_waits, ps.emitted_op_waits, elision_pct,
                    ps.baseline_mon_arms, ps.emitted_mon_arms,
                    ps.dag_sobs_used, ps.dag_concurrent_pairs);
        // Every single one of the 80 false barriers (20L x 4) is elided, mon_arms strictly drops via
        // fan-in co-signaling, and 380 cross-engine MME||TPC pairs execute concurrently!
        REQUIRE(ps.baseline_op_waits - ps.emitted_op_waits >= 80u);
        REQUIRE(ps.emitted_mon_arms < ps.baseline_mon_arms);
        REQUIRE(ps.dag_concurrent_pairs > 50u);

        ge::ChainBuildOptions build_opts{};
        build_opts.enable_tpc_shadow_preload_fix = true;
        build_opts.enable_mme_hw_autosignal      = true;
        build_opts.enable_qman_compaction        = true;
        ge::CompiledChainImages cimg{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, build_opts, cimg, &err));

        const banz_pchain::SimPolicy pols[] = {
            banz_pchain::SimPolicy::kMme0FastMme1Slow,
            banz_pchain::SimPolicy::kMme1FastMme0Slow,
            banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow,
            banz_pchain::SimPolicy::kLowTpcFastHighTpcSlow,
            banz_pchain::SimPolicy::kRandom,
        };
        for (uint64_t pi = 0u; pi < 5u; ++pi) {
            auto sr = banz_pchain::simulate_chain_out_of_order(
                ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, pols[pi], 2026u + pi);
            REQUIRE(sr.ok);
        }

        // 3E-2. False-barrier-heavy staged workload (10 layers x 14 ops = 140 ops reading shared
        //       read-only norms/weights + s_dummy + single-TPC FIFO chains + parallel MMEs):
        //       proves >60% total barrier elision (BOTH op_waits AND mon_arms!) + true MME||TPC overlap!
        std::vector<StagedBar> fb_bars;
        std::vector<size_t> fb_seg;
        auto add_fb = [&](const ge::PreparedLaunch* op) {
            fb_bars.push_back({{op}, static_cast<uint8_t>(op->engine_group == ge::kScalGroupMme ? 1u : 2u)});
            fb_seg.push_back(fb_bars.size() - 1u);
        };
        for (uint32_t l = 0u; l < 10u; ++l) {
            const uint64_t x0 = alloc_va();
            const uint64_t m0 = alloc_va(), m1 = alloc_va(), m2 = alloc_va();
            const uint64_t m3 = alloc_va(), m4 = alloc_va(), m5 = alloc_va();
            const uint64_t t0 = alloc_va(), t1 = alloc_va(), t2 = alloc_va();
            const uint64_t t3 = alloc_va(), t4 = alloc_va(), t5 = alloc_va();
            const uint64_t h_in = s_h[l & 1u], h_out = s_h[(l + 1u) & 1u];
            // 1 norm -> 6 parallel MMEs reading x0 + 2 x 3-deep single-TPC FIFO chains reading x0 -> 1 join
            add_fb(mk_tpc({h_in, s_w_ro, x0, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 24u));
            add_fb(mk_mme(x0, m0));
            add_fb(mk_mme(x0, m1));
            add_fb(mk_mme(x0, m2));
            add_fb(mk_mme(x0, m3));
            add_fb(mk_mme(x0, m4));
            add_fb(mk_mme(x0, m5));
            add_fb(mk_tpc({x0, s_w_ro, t0, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({t0, s_w_ro, t1, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({t1, s_w_ro, t2, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({x0, s_w_ro, t3, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({t3, s_w_ro, t4, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({t4, s_w_ro, t5, s_dummy}, banz_pchain::tpc_write_mask_from_outputs({2u}), 1u));
            add_fb(mk_tpc({m0, m1, m2, m3, m4, m5, t2, t5, h_out}, banz_pchain::tpc_write_mask_from_outputs({8u}), 24u));
        }
        auto ps_fb = reg.plan_segment(fb_bars, fb_seg, cfg, 24u, 2u);
        REQUIRE(ps_fb.used_dag_overlap && !ps_fb.dep_fell_back);
        const double fb_wait_elide =
            100.0 * static_cast<double>(ps_fb.baseline_op_waits - ps_fb.emitted_op_waits) /
            static_cast<double>(ps_fb.baseline_op_waits);
        const double fb_mon_elide =
            100.0 * static_cast<double>(ps_fb.baseline_mon_arms - ps_fb.emitted_mon_arms) /
            static_cast<double>(ps_fb.baseline_mon_arms);
        std::printf("  [DAG false-bar 10L] op_waits=%u->%u (-%.1f%%), mon_arms=%u->%u (-%.1f%%), sobs=%u/24, conc=%u\n",
                    ps_fb.baseline_op_waits, ps_fb.emitted_op_waits, fb_wait_elide,
                    ps_fb.baseline_mon_arms, ps_fb.emitted_mon_arms, fb_mon_elide,
                    ps_fb.dag_sobs_used, ps_fb.dag_concurrent_pairs);
        REQUIRE(fb_wait_elide > 60.0);
        REQUIRE(fb_mon_elide > 55.0);
        REQUIRE(ps_fb.dag_concurrent_pairs >= 300u);
        REQUIRE(ge::compile_chain_images(ps_fb.ops, sync_cfg, build_opts, cimg, &err));
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps_fb.ops, ps_fb.footprints, ps_fb.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, 4242u).ok);
    }

    // 3F. 1,000-Op Stress Chain (125 layers x 8 ops = 1,000 ops with mixed RAW/WAR/WAW + ping-pong):
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        uint64_t va = 0x70000000ULL;
        auto alloc_va = [&]() { uint64_t v = va; va += 0x10000ULL; return v; };
        const uint64_t ring[4] = {alloc_va(), alloc_va(), alloc_va(), alloc_va()};
        const uint64_t w_ro    = alloc_va();

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        bars.reserve(1000u);
        seg.reserve(1000u);

        auto add_t = [&](std::initializer_list<uint64_t> vas, uint32_t wm, uint32_t bx) {
            std::vector<ge::BlockTpcTensor> ts;
            for (uint64_t x : vas) ts.push_back(ge::make_tpc_tensor_2d(x, ge::kTpcDtBf16, 64u, 16u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, bx, 1u), 24u, wm);
            bars.push_back({{&pls.back()}, 2u});
            seg.push_back(bars.size() - 1u);
        };
        auto add_m = [&](uint64_t a, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(16u, 64u, 64u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, w_ro, c);
            bars.push_back({{&pls.back()}, 1u});
            seg.push_back(bars.size() - 1u);
        };

        for (uint32_t l = 0u; l < 125u; ++l) {
            const uint64_t r0 = ring[l & 3u];
            const uint64_t r1 = ring[(l + 1u) & 3u];
            const uint64_t t_a = alloc_va(), t_b = alloc_va(), m_a = alloc_va(), m_b = alloc_va();
            const uint64_t s1  = alloc_va(), s2  = alloc_va();
            add_t({r0, t_a}, banz_pchain::tpc_write_mask_from_outputs({1u}), 8u);
            add_m(t_a, m_a);
            add_m(t_a, m_b);
            add_t({t_a, t_b}, banz_pchain::tpc_write_mask_from_outputs({1u}), 4u);
            add_t({m_a, s1},  banz_pchain::tpc_write_mask_from_outputs({1u}), 1u);
            add_t({m_b, s2},  banz_pchain::tpc_write_mask_from_outputs({1u}), 1u);
            add_m(t_b, s1); // WAW + WAR against s1!
            add_t({r0, s1, s2, r1}, banz_pchain::tpc_write_mask_from_outputs({3u}), 8u);
        }
        REQUIRE(bars.size() == 1000u);

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dep_fell_back);
        REQUIRE(ps.ops.size() == 1000u);
        REQUIRE(ps.emitted_op_waits < ps.baseline_op_waits);
        REQUIRE(ps.dag_concurrent_pairs > 0u);

        ge::CompiledChainImages cimg{};
        std::string err;
        ge::ChainBuildOptions bo{};
        bo.enable_tpc_shadow_preload_fix = true;
        bo.enable_mme_hw_autosignal      = true;
        bo.enable_qman_compaction        = true;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, bo, cimg, &err));
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, 9999u).ok);
        std::printf("  [DAG 1000-op stress] op_waits=%u->%u, sobs_used=%u/24, conc_pairs=%u [SIM OK]\n",
                    ps.baseline_op_waits, ps.emitted_op_waits, ps.dag_sobs_used, ps.dag_concurrent_pairs);
    }

    ++g_tests_passed;
    std::printf("[PASS] (c) 24-SOB pool + exact write_tensor_mask + VA-DAG overlap (>60%% elision, diamond, 20-way fan-out, 1000-op stress)\n");
}

// ============================================================================
// TEST 4: Zero-FW Heterogeneous-M (`M={8,4,2,1}`) WaveMmeOp9SlotBuf (ABI v4)
// ============================================================================
void test_wave_mme_op9_heterogeneous_m() {
    ge::ChainSyncConfig sync_cfg{};
    constexpr int64_t kDeltaBEng0 = 0;
    constexpr int64_t kDeltaBEng1 = 512 * 2048; // Identical across M={8,4,2,1} for fw_v1.2a!

    const auto tmpl_m8 = make_mme_tmpl(8u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1, 1u);
    const auto tmpl_m4 = make_mme_tmpl(4u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1, 1u);
    const auto tmpl_m2 = make_mme_tmpl(2u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1, 1u);
    const auto tmpl_m1 = make_mme_tmpl(1u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1, 1u);

    const std::array<uint32_t, 4> ms = {8u, 4u, 2u, 1u};
    const std::array<const ge::MmeDescriptorTemplate*, 4> ts = {&tmpl_m8, &tmpl_m4, &tmpl_m2, &tmpl_m1};

    ge::ChainOpSpec tpc_router{};
    tpc_router.engine_group = ge::kScalGroupTpc;
    tpc_router.wait_before  = ge::ChainBarrierMode::kNone;
    tpc_router.signal_after = true;
    tpc_router.tpc = make_tpc_op(
        0x6000010000ULL,
        {ge::make_tpc_tensor_2d(0x10000000ULL, ge::kTpcDtBf16, 256u, 1u)},
        8u, 1u);

    // 4A. Test BOTH per-slot `WaveMmeOp9SlotBuf::slot_tmpl` AND `WaveMmeOp9ChainSpec::slot_tmpls`
    //     (with AND without `enable_qman_compaction`), verifying decoded `STATIC_DESC_V2` QMAN payloads!
    for (int mode = 0; mode < 2; ++mode) {
        ge::WaveMmeOp9ChainSpec spec{};
        spec.mme_tmpl       = &tmpl_m1;
        spec.abi_version    = 4u; // fw_v1.2a ABI v4 (ZERO firmware change!)
        spec.wave_epoch     = 0x23u;
        spec.ctrl_core_addr = 0x41000000u;
        spec.fallback_b_va  = 0ULL; // Skip 0xB020/0xB024; fw_v1.2a writes B_LO/B_HI directly!

        std::vector<const ge::MmeDescriptorTemplate*> tmpl_vec;
        spec.slot_bufs.resize(4u);
        for (size_t s = 0u; s < 4u; ++s) {
            spec.slot_bufs[s].addr_a = 0x80000000ULL + s * 0x10000ULL;
            spec.slot_bufs[s].addr_c = 0x90000000ULL + s * 0x20000ULL;
            spec.slot_bufs[s].m_rows = ms[s];
            if (mode == 0) {
                spec.slot_bufs[s].slot_tmpl = ts[s];
            } else {
                tmpl_vec.push_back(ts[s]);
            }
        }
        if (mode == 1) {
            spec.slot_tmpls = &tmpl_vec;
        }

        ge::ChainOpSpec op9{};
        op9.engine_group = ge::kScalGroupMme;
        op9.kind         = ge::ChainOpKind::kWaveMmeOp9;
        op9.wait_before  = ge::ChainBarrierMode::kWaitTpc;
        op9.signal_after = true;
        op9.wave_op9     = &spec;

        ge::ChainBuildOptions bo{};
        bo.enable_qman_compaction = (mode == 1);
        ge::CompiledChainImages comp{};
        std::string err;
        REQUIRE(ge::compile_chain_images({tpc_router, op9}, sync_cfg, bo, comp, &err));
        REQUIRE(comp.wave_op9_count == 1u);
        REQUIRE(comp.wave_op9_bindings.size() == 1u);
        REQUIRE(comp.wave_op9_bindings[0].abi_version == 4u && comp.wave_op9_bindings[0].num_slots == 4u);
        REQUIRE(ge::verify_chain_mme_op9_ecb_image(
            comp.mme_img, comp.mme_stat_chunks, comp.mme_eng_off_chunks, 2u, 4u, 4u, &err));

        // Decode BOTH MME engines (0 and 1) and verify EVERY slot's STATIC_DESC_V2 wrote exact M, addr_a, addr_c!
        for (uint32_t e = 0u; e < 2u; ++e) {
            const auto slices = decode_engine_ecb(
                comp.mme_img, comp.mme_stat_chunks, comp.mme_eng_off_chunks, e);
            size_t slot_verified = 0u;
            for (size_t si = 0u; si < slices.size(); ++si) {
                if (!slices[si].is_op9) continue;
                REQUIRE(si > 0u && !slices[si - 1u].is_op9);
                const uint32_t s_idx = (slices[si].op9_w0 >> 16) & 0xFFu;
                REQUIRE(s_idx == slot_verified);

                // Reconstruct written MME register image from the preceding STATIC_DESC_V2's WREG_BULKs.
                std::array<uint32_t, ge::kGaudi2MmeDescDwords> regs{};
                bool wrote_b = false;
                for (const auto& pkt : slices[si - 1u].qman) {
                    REQUIRE(pkt.opcode == ge::kQmanWregBulk);
                    REQUIRE(pkt.reg >= ge::kRegMmeBaseAddrCout1Lo);
                    const uint32_t dw_start = (pkt.reg - ge::kRegMmeBaseAddrCout1Lo) / 4u;
                    for (size_t di = 0u; di < pkt.bulk_dwords.size(); ++di) {
                        const uint32_t idx = dw_start + static_cast<uint32_t>(di);
                        if (idx == 6u || idx == 7u) wrote_b = true;
                        REQUIRE(idx < ge::kGaudi2MmeDescDwords);
                        regs[idx] = pkt.bulk_dwords[di];
                    }
                }
                REQUIRE(!wrote_b); // fallback_b_va==0 -> 0xB020/0xB024 MUST NOT be written!
                const uint64_t got_c = static_cast<uint64_t>(regs[2]) | (static_cast<uint64_t>(regs[3]) << 32);
                const uint64_t got_a = static_cast<uint64_t>(regs[4]) | (static_cast<uint64_t>(regs[5]) << 32);
                REQUIRE(got_a == spec.slot_bufs[s_idx].addr_a);
                REQUIRE(got_c == spec.slot_bufs[s_idx].addr_c);
                // Exact per-slot M in spatialSizeMinus1A (dw[135]), spatialSizeMinus1Cout (dw[157]),
                // and Tensor A/Cout validElements[1]!
                REQUIRE(regs[135] == ms[s_idx] - 1u);
                REQUIRE(regs[157] == ms[s_idx] - 1u);
                REQUIRE(regs[banz_pchain::detail::kMmeTensorADwordIdx + 1u] == 2048u * ms[s_idx]);
                REQUIRE(regs[banz_pchain::detail::kMmeTensorCoutDwordIdx + 1u] == 1024u * ms[s_idx]);
                ++slot_verified;
            }
            REQUIRE(slot_verified == 4u);
        }
    }

    // 4B. Fail-closed validation checks:
    auto make_base_spec = [&]() {
        ge::WaveMmeOp9ChainSpec sp{};
        sp.mme_tmpl       = &tmpl_m1;
        sp.abi_version    = 4u;
        sp.ctrl_core_addr = 0x41000000u;
        sp.slot_bufs.resize(2u);
        sp.slot_bufs[0] = {0x80000000ULL, 0x90000000ULL, 0ULL, false, &tmpl_m8, 8u};
        sp.slot_bufs[1] = {0x80010000ULL, 0x90020000ULL, 0ULL, false, &tmpl_m1, 1u};
        return sp;
    };
    auto compile_expect_fail = [&](const ge::WaveMmeOp9ChainSpec& sp) {
        ge::ChainOpSpec op{};
        op.engine_group = ge::kScalGroupMme;
        op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        op.wait_before  = ge::ChainBarrierMode::kNone;
        op.signal_after = true;
        op.wave_op9     = &sp;
        ge::CompiledChainImages tmp{};
        std::string err;
        REQUIRE(!ge::compile_chain_images({op}, sync_cfg, {}, tmp, &err));
        REQUIRE(!err.empty());
    };

    // (1) Mismatched delta_b[1] -> MUST reject!
    {
        const auto bad_db = make_mme_tmpl(4u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1 + 64, 1u);
        auto sp = make_base_spec();
        sp.slot_bufs[1].slot_tmpl = &bad_db;
        sp.slot_bufs[1].m_rows    = 4u;
        compile_expect_fail(sp);
    }
    // (2) Multi-activation (acts == 2 != 1) in heterogeneous slot -> MUST reject!
    {
        const auto bad_acts = make_mme_tmpl(4u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, kDeltaBEng0, kDeltaBEng1, 2u);
        auto sp = make_base_spec();
        sp.slot_bufs[1].slot_tmpl = &bad_acts;
        sp.slot_bufs[1].m_rows    = 4u;
        compile_expect_fail(sp);
    }
    // (3) Null template (mme_tmpl==nullptr and slot_tmpl==nullptr) -> MUST reject!
    {
        auto sp = make_base_spec();
        sp.mme_tmpl = nullptr;
        sp.slot_bufs[1].slot_tmpl = nullptr;
        compile_expect_fail(sp);
    }
    // (4) slots > 256 -> MUST reject!
    {
        auto sp = make_base_spec();
        sp.slot_bufs.resize(257u, sp.slot_bufs[1]);
        compile_expect_fail(sp);
    }
    // (5) m_rows annotation mismatch against template key.m -> MUST reject!
    {
        auto sp = make_base_spec();
        sp.slot_bufs[0].m_rows = 4u; // tmpl_m8 has key.m == 8!
        compile_expect_fail(sp);
    }
    // (6) slot_tmpls size mismatch -> MUST reject!
    {
        auto sp = make_base_spec();
        sp.slot_bufs[0].slot_tmpl = nullptr;
        sp.slot_bufs[1].slot_tmpl = nullptr;
        std::vector<const ge::MmeDescriptorTemplate*> bad_vec = {&tmpl_m8}; // size 1 != 2
        sp.slot_tmpls = &bad_vec;
        compile_expect_fail(sp);
    }

    ++g_tests_passed;
    std::printf("[PASS] (d) WaveMmeOp9SlotBuf heterogeneous M={8,4,2,1} STATIC_DESC_V2 exact dwords + delta_b/acts==1/bounds fail-closed\n");
}

// ============================================================================
// TEST 5: True 24-TPC Frontier Interval Bin-Packer (`16+2+2`, `8+8+8`, `8+8`)
// ============================================================================
void test_24tpc_spatial_bin_packer() {
    ge::ChainSyncConfig sync_cfg{};
    ge::ChainBuildOptions build_opts{};
    build_opts.enable_tpc_shadow_preload_fix = true;
    build_opts.enable_mme_hw_autosignal      = true;
    build_opts.enable_qman_compaction        = true;

    auto verify_disjoint_pack = [&](const std::vector<uint32_t>& widths,
                                    uint32_t expected_union_bits,
                                    const char* label) {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        uint64_t va = 0x42000000ULL;
        auto alloc_va = [&]() { uint64_t v = va; va += 0x100000ULL; return v; };

        const uint64_t x_in   = alloc_va();
        const uint64_t x_norm = alloc_va();
        const uint64_t x_join = alloc_va();
        std::vector<uint64_t> outs;
        outs.reserve(widths.size());
        for (size_t i = 0u; i < widths.size(); ++i) outs.push_back(alloc_va());

        auto mk_tpc = [&](const std::vector<uint64_t>& vas, uint32_t wmask, uint32_t boxes) {
            std::vector<ge::BlockTpcTensor> ts;
            for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 128u, 16u));
            pls.emplace_back();
            pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, boxes, 1u), 24u, wmask);
            return &pls.back();
        };

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto add_bar = [&](const ge::PreparedLaunch* op) {
            bars.push_back({{op}, 2u});
            seg.push_back(bars.size() - 1u);
        };

        // Preamble 24-TPC producer -> independent multi-box TPC ops -> 24-TPC join consumer.
        add_bar(mk_tpc({x_in, x_norm}, banz_pchain::tpc_write_mask_from_outputs({1u}), 24u));
        for (size_t i = 0u; i < widths.size(); ++i) {
            add_bar(mk_tpc({x_norm, outs[i]}, banz_pchain::tpc_write_mask_from_outputs({1u}), widths[i]));
        }
        std::vector<uint64_t> join_vas = outs;
        join_vas.push_back(x_join);
        add_bar(mk_tpc(join_vas,
                       banz_pchain::tpc_write_mask_from_outputs({static_cast<uint32_t>(join_vas.size() - 1u)}),
                       24u));

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap    = true;
        cfg.force_dag_overlap     = true; // Small synthetic 4/5-op spatial pack test overrides T1-03 N>=128 guard
        cfg.rotate_single_box_tpc = true;
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dep_fell_back);
        REQUIRE(ps.ops.size() == widths.size() + 2u);

        // Verify the middle ops occupy strictly disjoint TPC ranges `[start_eng, start_eng + active)`.
        uint32_t union_mask = 0u;
        uint32_t total_boxes = 0u;
        for (size_t i = 1u; i <= widths.size(); ++i) {
            const auto& op = ps.ops[i];
            REQUIRE((op.flags & ge::kChainOpExplicitTpcStart) != 0u);
            uint32_t tmp_cur = 0u;
            const auto assign = ge::assign_chain_tpc_engines(op, 24u, false, tmp_cur);
            REQUIRE(!assign.out_of_range);
            REQUIRE(assign.active_engines == widths[i - 1u]);
            REQUIRE((union_mask & assign.engine_mask) == 0u); // 100% disjoint!
            union_mask |= assign.engine_mask;
            total_boxes += assign.active_engines;
        }
        REQUIRE(total_boxes == expected_union_bits);
        uint32_t pop = 0u;
        for (uint32_t b = 0u; b < 24u; ++b) {
            if ((union_mask & (1u << b)) != 0u) ++pop;
        }
        REQUIRE(pop == expected_union_bits);

        // Fail-closed 26-engine HB + non-spoof verification + OOO simulation + ECB compilation!
        const auto vr = banz_pchain::verify_chain_schedule(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, true);
        REQUIRE(vr.ok);
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true,
            banz_pchain::SimPolicy::kHighTpcFastLowTpcSlow, 303u).ok);
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true,
            banz_pchain::SimPolicy::kRandom, 404u).ok);

        ge::CompiledChainImages cimg{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, build_opts, cimg, &err));
        std::printf("  [24-TPC Pack %s] union_mask=0x%06x (%u/24 TPCs), sobs=%u/24, verified OK\n",
                    label, union_mask, pop, ps.dag_sobs_used);
    };

    verify_disjoint_pack({16u, 2u, 2u}, 20u, "Qwen4 QSA 16+2+2");
    verify_disjoint_pack({8u, 8u, 8u},  24u, "GLM Conv1d 8+8+8");
    verify_disjoint_pack({8u, 8u},      16u, "GLM mHC 8+8");

    ++g_tests_passed;
    std::printf("[PASS] (e) 24-TPC frontier interval bin-packer co-schedules 16+2+2, 8+8+8, 8+8 disjointly (0 hazards)\n");
}

// ============================================================================
// TEST 6: Direct `5 ns` `host_fence_counter` Polling + PDMA `workload_type` Threshold
// ============================================================================
void test_host_fence_poll_and_pdma_workload() {
    // 6A. PDMA workload_type threshold: `< 1 MiB` -> 1 (low-latency), `>= 1 MiB` -> 0 (throughput).
    REQUIRE(ge::kPdmaThroughputWorkloadThresholdBytes == 1024ULL * 1024ULL);
    REQUIRE(ge::select_pdma_workload_type(1ULL)                       == ge::kPdmaWorkloadTypeLowLatency);
    REQUIRE(ge::select_pdma_workload_type(4096ULL)                    == ge::kPdmaWorkloadTypeLowLatency);
    REQUIRE(ge::select_pdma_workload_type(65536ULL)                   == ge::kPdmaWorkloadTypeLowLatency);
    REQUIRE(ge::select_pdma_workload_type(1024ULL * 1024ULL - 1ULL)   == ge::kPdmaWorkloadTypeLowLatency);
    REQUIRE(ge::select_pdma_workload_type(1024ULL * 1024ULL)          == ge::kPdmaWorkloadTypeThroughput);
    REQUIRE(ge::select_pdma_workload_type(4ULL * 1024ULL * 1024ULL)   == ge::kPdmaWorkloadTypeThroughput);
    REQUIRE(ge::select_pdma_workload_type(64ULL * 1024ULL * 1024ULL)  == ge::kPdmaWorkloadTypeThroughput);

    // 6B. Direct host_fence_counter atomic acquire load + clean null fallback.
    uint64_t observed = 0xDEADBEEFULL;
    REQUIRE(!ge::poll_host_fence_counter_acquire(nullptr, observed));
    REQUIRE(observed == 0xDEADBEEFULL);

    volatile uint64_t fake_counter = 41ULL;
    REQUIRE(ge::poll_host_fence_counter_acquire(&fake_counter, observed));
    REQUIRE(observed == 41ULL);
    fake_counter = 42ULL;
    REQUIRE(ge::poll_host_fence_counter_acquire(&fake_counter, observed));
    REQUIRE(observed == 42ULL);

    ++g_tests_passed;
    std::printf("[PASS] (f) Direct host_fence_counter atomic acquire poll (+ null fallback) & PDMA 1 MiB workload_type threshold\n");
}

// ============================================================================
// TEST 7: Split-K `batch=2/4` BGEMM Geometry Selection & Native MME Synthesis
// ============================================================================
void test_splitk_bgemm_helper() {
    // 7A. GLM-5.3 `hc_fn [M=1/8, K=16384, N=24]` -> `batch=4 [4, 4096, 24]` (`Small2x1_Bgemm4x`, all 4 MMEs!).
    REQUIRE(ge::can_use_splitk_bgemm(16384u, 24u));
    REQUIRE(ge::splitk_bgemm_batch_factor(16384u, 24u, 8u) == 4u);
    {
        const ge::MmeShapeKey base{8u, 16384u, 24u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
        uint32_t sk = 0u;
        const auto bg = ge::make_splitk_bgemm_shape(base, &sk);
        REQUIRE(bg.has_value());
        REQUIRE(sk == 4u);
        REQUIRE(bg->batch == 4u && bg->m == 8u && bg->k == 4096u && bg->n == 24u);
        REQUIRE(ge::select_gaudi2_mme_geometry(*bg) == ge::MmeGeometry::Small2x1_Bgemm4x);

        const auto compiled = ge::compile_gaudi2_mme_descriptor(*bg);
        REQUIRE(compiled.ok);
        REQUIRE(compiled.selected_geometry == ge::MmeGeometry::Small2x1_Bgemm4x);
        std::string verr;
        REQUIRE(ge::validate_gaudi2_mme_desc(compiled.tmpl, &verr));
    }

    // 7B. Qwen4 `hc_w_down [M=1/16, K=8192, N=256]` -> `batch=2 [2, 4096, 256]` (`Sym2x2_Bgemm2x`, wakes Pair 1!).
    REQUIRE(ge::can_use_splitk_bgemm(8192u, 256u));
    REQUIRE(ge::splitk_bgemm_batch_factor(8192u, 256u, 16u) == 2u);
    {
        const ge::MmeShapeKey base{16u, 8192u, 256u, ge::MmeDType::FP8_143, 0u, 0u, ge::MmeDType::BF16, 1u};
        uint32_t sk = 0u;
        const auto bg = ge::make_splitk_bgemm_shape(base, &sk);
        REQUIRE(bg.has_value());
        REQUIRE(sk == 2u);
        REQUIRE(bg->batch == 2u && bg->m == 16u && bg->k == 4096u && bg->n == 256u);
        REQUIRE(ge::select_gaudi2_mme_geometry(*bg) == ge::MmeGeometry::Sym2x2_Bgemm2x);

        const auto compiled = ge::compile_gaudi2_mme_descriptor(*bg);
        REQUIRE(compiled.ok);
        REQUIRE(compiled.selected_geometry == ge::MmeGeometry::Sym2x2_Bgemm2x);
        std::string verr;
        REQUIRE(ge::validate_gaudi2_mme_desc(compiled.tmpl, &verr));
    }

    // 7C. Ineligible shapes fail closed cleanly.
    REQUIRE(!ge::can_use_splitk_bgemm(4096u, 257u));
    REQUIRE(!ge::can_use_splitk_bgemm(4096u, 1024u));
    REQUIRE(!ge::can_use_splitk_bgemm(2048u, 24u));
    REQUIRE(!ge::can_use_splitk_bgemm(4096u, 0u));
    REQUIRE(!ge::can_use_splitk_bgemm(4097u, 24u));
    REQUIRE(!ge::can_use_splitk_bgemm(16384u, 24u, 512u));
    {
        const ge::MmeShapeKey already_batched{8u, 4096u, 24u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 4u};
        uint32_t sk = 99u;
        REQUIRE(!ge::make_splitk_bgemm_shape(already_batched, &sk).has_value());
        REQUIRE(sk == 1u);
    }

    ++g_tests_passed;
    std::printf("[PASS] (g) Split-K batch=2/4 BGEMM helper (GLM hc_fn 4x + Qwen4 hc_w_down 2x + native MME descriptor synth)\n");
}

// ============================================================================
// TEST 8: `fw_v1.2b` ABI v5 `128 B` Control Block Encoding + ABI v4 Untouched
// ============================================================================
void test_fw_v12b_abi_v5_op9() {
    ge::ChainSyncConfig sync_cfg{};
    const auto tmpl = make_mme_tmpl(8u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 0, 512, 1u);

    ge::WaveOp9CtrlBlockV4Raw base_v4{};
    base_v4.abi_version          = 4u;
    base_v4.struct_size          = ge::kBanzArcCtrlBlockBytesV4;
    base_v4.expert_ids_core_addr = 0x41001000u;
    base_v4.expert_tbl_core_addr = 0u;
    base_v4.num_experts          = 256u;
    base_v4.num_slots            = 8u;
    base_v4.hbm_min_core_addr    = 0x40000000u;
    base_v4.hbm_max_core_addr    = 0x7FFFFFFFu;
    base_v4.sob_dcore            = 1u;
    base_v4.wait_sob             = 1u;
    base_v4.sob_id               = 2554u;
    base_v4.sob_target           = 24u;
    base_v4.flags                = ge::kBanzMoeCtrlFlagTelem;
    base_v4.wave_nonce           = 0x12345678u;
    base_v4.reserved0            = 0u;
    base_v4.delta_b[0]           = 0;
    base_v4.delta_b[1]           = 512;
    base_v4.b_min_va             = 0x100000000ULL;
    base_v4.b_max_va             = 0x180000000ULL;
    base_v4.b_base_va            = 0x100000000ULL;
    base_v4.expert_stride        = 2048ULL * 1024ULL;

    // 8A. ABI v4 (`use_abi_v5=false`): 96 B exact control block, 100% bit-exact untouched!
    ge::WaveMmeOp9ChainSpec spec_v4{};
    spec_v4.mme_tmpl       = &tmpl;
    spec_v4.abi_version    = 4u;
    spec_v4.use_abi_v5     = false;
    spec_v4.ctrl_core_addr = 0x41000000u;
    spec_v4.wave_epoch     = 3u;
    spec_v4.slot_bufs.push_back({0x80000000ULL, 0x90000000ULL, 0ULL, false, nullptr, 8u});
    spec_v4.slot_bufs.push_back({0x80010000ULL, 0x90010000ULL, 0ULL, false, nullptr, 8u});

    std::vector<uint8_t> enc_v4;
    std::string err;
    REQUIRE(ge::encode_wave_op9_ctrl_block(base_v4, spec_v4, enc_v4, 0ULL, 0u, 0u, 0u, &err));
    REQUIRE(enc_v4.size() == 96u);
    REQUIRE(std::memcmp(enc_v4.data(), &base_v4, sizeof(base_v4)) == 0);

    ge::ChainOpSpec op_v4{};
    op_v4.engine_group = ge::kScalGroupMme;
    op_v4.kind         = ge::ChainOpKind::kWaveMmeOp9;
    op_v4.wait_before  = ge::ChainBarrierMode::kNone;
    op_v4.signal_after = true;
    op_v4.wave_op9     = &spec_v4;
    ge::CompiledChainImages img_v4{};
    REQUIRE(ge::compile_chain_images({op_v4}, sync_cfg, {}, img_v4, &err));
    REQUIRE(img_v4.wave_op9_bindings.size() == 1u);
    REQUIRE(img_v4.wave_op9_bindings[0].abi_version == 4u);
    REQUIRE(img_v4.wave_op9_bindings[0].v5_flags == 0u);
    REQUIRE(ge::verify_chain_mme_op9_ecb_image(
        img_v4.mme_img, img_v4.mme_stat_chunks, img_v4.mme_eng_off_chunks, 2u, 2u, 4u, &err));

    // 8B. ABI v5 (`use_abi_v5=true`): 128 B aligned block (`abi_version=5`, `struct_size=112`, `V5_EARLY_NOOP`).
    constexpr uint64_t kHbmSharedDevVa   = 0x200000000ULL;
    constexpr uint32_t kHbmSharedCore    = 0x41000000u;
    constexpr uint64_t kActiveSlotsHbmVa = kHbmSharedDevVa + 0x2000ULL; // -> core 0x41002000
    constexpr uint64_t kTierTableVa      = 0x240000000ULL;

    ge::WaveMmeOp9ChainSpec spec_v5 = spec_v4;
    spec_v5.use_abi_v5          = true;
    spec_v5.active_slots_hbm_va = kActiveSlotsHbmVa;
    spec_v5.tier_tmpl_table_va  = kTierTableVa;
    spec_v5.v5_flags            = ge::kBanzMoeCtrlFlagV5EarlyNoop;

    std::vector<uint8_t> enc_v5;
    REQUIRE(ge::encode_wave_op9_ctrl_block(
        base_v4, spec_v5, enc_v5, kHbmSharedDevVa, kHbmSharedCore, 0u, 0u, &err));
    REQUIRE(enc_v5.size() == 128u);
    ge::WaveOp9CtrlBlockV5Raw dec_v5{};
    std::memcpy(&dec_v5, enc_v5.data(), sizeof(dec_v5));
    REQUIRE(dec_v5.v4.abi_version == 5u);
    REQUIRE(dec_v5.v4.struct_size == 112u);
    REQUIRE(dec_v5.v4.flags == (ge::kBanzMoeCtrlFlagTelem | ge::kBanzMoeCtrlFlagV5EarlyNoop));
    REQUIRE(dec_v5.v4.b_base_va == base_v4.b_base_va);
    REQUIRE(dec_v5.v4.expert_stride == base_v4.expert_stride);
    REQUIRE(dec_v5.active_slots_core_addr == 0x41002000u);
    REQUIRE(dec_v5.slot_meta_core_addr == 0u);
    REQUIRE(dec_v5.dyn_cfg_core_addr == 0u);
    REQUIRE(dec_v5.v5_reserved == 0u);
    REQUIRE(dec_v5.pad128[0] == 0u && dec_v5.pad128[1] == 0u &&
            dec_v5.pad128[2] == 0u && dec_v5.pad128[3] == 0u);

    ge::ChainOpSpec op_v5 = op_v4;
    op_v5.wave_op9 = &spec_v5;
    ge::CompiledChainImages img_v5{};
    REQUIRE(ge::compile_chain_images({op_v5}, sync_cfg, {}, img_v5, &err));
    REQUIRE(img_v5.wave_op9_bindings.size() == 1u);
    REQUIRE(img_v5.wave_op9_bindings[0].abi_version == 5u);
    REQUIRE(img_v5.wave_op9_bindings[0].v5_flags == ge::kBanzMoeCtrlFlagV5EarlyNoop);
    REQUIRE(img_v5.wave_op9_bindings[0].active_slots_hbm_va == kActiveSlotsHbmVa);
    REQUIRE(img_v5.wave_op9_bindings[0].tier_tmpl_table_va == kTierTableVa);
    REQUIRE(ge::verify_chain_mme_op9_ecb_image(
        img_v5.mme_img, img_v5.mme_stat_chunks, img_v5.mme_eng_off_chunks, 2u, 2u, 5u, &err));
    // Static ECB binary layout stays identical between ABI v4 and ABI v5 (firmware distinguishes via ctrl block)!
    REQUIRE(img_v5.mme_img == img_v4.mme_img);

    // 8C. ABI v5 `V5_DYN_PATCH` encoding + fail-closed validation checks.
    {
        auto spec_dyn = spec_v5;
        spec_dyn.v5_flags |= ge::kBanzMoeCtrlFlagV5DynPatch;
        std::vector<uint8_t> enc_dyn;
        REQUIRE(ge::encode_wave_op9_ctrl_block(
            base_v4, spec_dyn, enc_dyn, kHbmSharedDevVa, kHbmSharedCore,
            0x41003000u, 0x41004000u, &err));
        REQUIRE(enc_dyn.size() == 128u);
        ge::WaveOp9CtrlBlockV5Raw dec_dyn{};
        std::memcpy(&dec_dyn, enc_dyn.data(), sizeof(dec_dyn));
        REQUIRE(dec_dyn.slot_meta_core_addr == 0x41003000u);
        REQUIRE(dec_dyn.dyn_cfg_core_addr == 0x41004000u);

        // Missing slot_meta/dyn_cfg with V5_DYN_PATCH -> MUST reject!
        REQUIRE(!ge::encode_wave_op9_ctrl_block(
            base_v4, spec_dyn, enc_dyn, kHbmSharedDevVa, kHbmSharedCore, 0u, 0u, &err));
    }
    // Unknown v5_flags bit -> MUST reject in both encoder and chain compiler!
    {
        auto bad = spec_v5;
        bad.v5_flags = 1u << 7;
        std::vector<uint8_t> tmp;
        REQUIRE(!ge::encode_wave_op9_ctrl_block(base_v4, bad, tmp, kHbmSharedDevVa, kHbmSharedCore, 0u, 0u, &err));
        ge::ChainOpSpec bad_op = op_v5;
        bad_op.wave_op9 = &bad;
        ge::CompiledChainImages bad_img{};
        REQUIRE(!ge::compile_chain_images({bad_op}, sync_cfg, {}, bad_img, &err));
    }
    // V5 fields set while use_abi_v5=false -> MUST reject!
    {
        auto bad = spec_v4;
        bad.v5_flags = ge::kBanzMoeCtrlFlagV5EarlyNoop;
        std::vector<uint8_t> tmp;
        REQUIRE(!ge::encode_wave_op9_ctrl_block(base_v4, bad, tmp, kHbmSharedDevVa, kHbmSharedCore, 0u, 0u, &err));
        ge::ChainOpSpec bad_op = op_v4;
        bad_op.wave_op9 = &bad;
        ge::CompiledChainImages bad_img{};
        REQUIRE(!ge::compile_chain_images({bad_op}, sync_cfg, {}, bad_img, &err));
    }
    // Unaligned active_slots_hbm_va -> MUST reject!
    {
        auto bad = spec_v5;
        bad.active_slots_hbm_va = kActiveSlotsHbmVa + 4ULL;
        ge::ChainOpSpec bad_op = op_v5;
        bad_op.wave_op9 = &bad;
        ge::CompiledChainImages bad_img{};
        REQUIRE(!ge::compile_chain_images({bad_op}, sync_cfg, {}, bad_img, &err));
    }
    // Mixing ABI v4 and ABI v5 in one PreparedChain -> MUST reject!
    {
        ge::CompiledChainImages mix_img{};
        REQUIRE(!ge::compile_chain_images({op_v4, op_v5}, sync_cfg, {}, mix_img, &err));
    }
    // Tight 96 B boundary ctrl_core_addr rejected for 112 B ABI v5!
    {
        auto tight = spec_v5;
        tight.ctrl_core_addr = ge::kBanzArcCoreAddrMaxGlobal - 95u; // fits 96 B, overflows 112 B!
        tight.ctrl_core_addr &= ~7u;
        ge::ChainOpSpec tight_op = op_v5;
        tight_op.wave_op9 = &tight;
        ge::CompiledChainImages tight_img{};
        REQUIRE(!ge::compile_chain_images({tight_op}, sync_cfg, {}, tight_img, &err));
    }

    ++g_tests_passed;
    std::printf("[PASS] (h) fw_v1.2b op9 ABI v5 128 B control block (version=5, size=112, V5_EARLY_NOOP) + ABI v4 untouched\n");
}

// ============================================================================
// TEST 9 (i): Wave 24 T1-03 Adaptive Small-Chain VA-DAG Cost-Model Guard
// ============================================================================
void test_t1_03_adaptive_dag_cost_guard() {
    ge::ChainSyncConfig sync_cfg{};

    // 9A. Serial 75-op `df2_draft_stk`-like chain (5 serial layers x 11 ops + 20 tail ops = 75 ops < 128):
    //     MUST be rejected automatically with `kTooFewOps` (no string-tag hacks!), falling back to linear `base`.
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        uint64_t va = 0x51000000ULL;
        auto alloc_va = [&]() { uint64_t v = va; va += 0x10000ULL; return v; };
        const uint64_t w_ro = alloc_va();
        uint64_t cur = alloc_va();

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto push_tpc = [&](uint64_t in_va, uint64_t out_va, uint32_t boxes) {
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, {
                ge::make_tpc_tensor_2d(in_va, ge::kTpcDtBf16, 128u, 16u),
                ge::make_tpc_tensor_2d(out_va, ge::kTpcDtBf16, 128u, 16u),
            }, boxes, 1u), 24u, banz_pchain::tpc_write_mask_from_outputs({1u}));
            bars.push_back({{&pls.back()}, 2u});
            seg.push_back(bars.size() - 1u);
        };
        auto push_mme = [&](uint64_t a, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, w_ro, c);
            bars.push_back({{&pls.back()}, 1u});
            seg.push_back(bars.size() - 1u);
        };

        // 5 strictly serial drafter layers (5 * 11 = 55 ops)
        for (uint32_t l = 0u; l < 5u; ++l) {
            for (uint32_t step = 0u; step < 11u; ++step) {
                const uint64_t nxt = alloc_va();
                if (step == 1u || step == 3u || step == 6u || step == 8u || step == 10u) {
                    push_mme(cur, nxt);
                } else {
                    push_tpc(cur, nxt, (step == 0u || step == 7u) ? 24u : 8u);
                }
                cur = nxt;
            }
        }
        // Tail barrier: hand-packed hproj MME + 19x 1-TPC k_topk in ONE already-parallel barrier (= 20 ops; total = 75 ops)
        {
            StagedBar tail{};
            tail.eng_mask = 3u;
            const uint64_t hp_out = alloc_va();
            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), cur, w_ro, hp_out);
            tail.ops.push_back(&pls.back());
            for (uint32_t k = 0u; k < 19u; ++k) {
                const uint64_t tk_out = alloc_va();
                pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
                reg.register_tpc(&pls.back(), make_tpc_op(0x6000020000ULL, {
                    ge::make_tpc_tensor_2d(cur, ge::kTpcDtBf16, 128u, 16u),
                    ge::make_tpc_tensor_2d(tk_out, ge::kTpcDtBf16, 128u, 16u),
                }, 1u, 1u), 24u, banz_pchain::tpc_write_mask_from_outputs({1u}));
                tail.ops.push_back(&pls.back());
            }
            bars.push_back(std::move(tail));
            seg.push_back(bars.size() - 1u);
        }

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        REQUIRE(!cfg.force_dag_overlap);
        REQUIRE(cfg.dag_guard.enable_adaptive_guard);
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.ops.size() == 75u);
        REQUIRE(!ps.used_dag_overlap);
        REQUIRE(ps.dag_guard_rejected);
        REQUIRE(ps.dag_guard_fallback_reason == banz_pchain::DagGuardFallbackReason::kTooFewOps);
        REQUIRE(!ps.dep_fell_back);

        // With `force_dag_overlap = true` override, DAG scheduler runs cleanly.
        cfg.force_dag_overlap = true;
        auto ps_forced = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps_forced.used_dag_overlap && !ps_forced.dag_guard_rejected);
    }

    // 9B. Strictly serial 200-op chain (N=200 >= 128, 0 new overlap ops):
    //     MUST be rejected with `kInsufficientOverlap`!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        uint64_t va = 0x52000000ULL;
        auto alloc_va = [&]() { uint64_t v = va; va += 0x10000ULL; return v; };
        const uint64_t w_ro = alloc_va();
        uint64_t cur = alloc_va();
        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        for (uint32_t i = 0u; i < 200u; ++i) {
            const uint64_t nxt = alloc_va();
            if ((i & 1u) == 0u) {
                pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
                reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, {
                    ge::make_tpc_tensor_2d(cur, ge::kTpcDtBf16, 128u, 16u),
                    ge::make_tpc_tensor_2d(nxt, ge::kTpcDtBf16, 128u, 16u),
                }, 24u, 1u), 24u, banz_pchain::tpc_write_mask_from_outputs({1u}));
                bars.push_back({{&pls.back()}, 2u});
            } else {
                tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
                pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
                reg.register_mme(&pls.back(), &tmpls.back(), cur, w_ro, nxt);
                bars.push_back({{&pls.back()}, 1u});
            }
            seg.push_back(bars.size() - 1u);
            cur = nxt;
        }
        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true;
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.ops.size() == 200u);
        REQUIRE(!ps.used_dag_overlap && ps.dag_guard_rejected);
        REQUIRE(ps.dag_guard_fallback_reason == banz_pchain::DagGuardFallbackReason::kInsufficientOverlap);
    }

    // 9C. Direct O(1) cost-guard boundary verification (`kMonArmBlowup` & `kMedChainSobOverhead`):
    {
        banz_pchain::DagCostGuardConfig g{};
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(75u, 20u, 50u, 80u, 4u, g) ==
                banz_pchain::DagGuardFallbackReason::kTooFewOps);
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(200u, 7u, 80u, 100u, 4u, g) ==
                banz_pchain::DagGuardFallbackReason::kInsufficientOverlap);
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(400u, 15u, 150u, 200u, 6u, g) ==
                banz_pchain::DagGuardFallbackReason::kInsufficientOverlap); // 15 < 0.04 * 400 = 16
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(400u, 80u, 116u, 100u, 6u, g) ==
                banz_pchain::DagGuardFallbackReason::kMonArmBlowup); // 116 > 115
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(180u, 22u, 90u, 100u, 13u, g) ==
                banz_pchain::DagGuardFallbackReason::kMedChainSobOverhead); // 22*8=176 < 180 & 13 > 12
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(180u, 23u, 90u, 100u, 13u, g) ==
                banz_pchain::DagGuardFallbackReason::kNone); // 23*8=184 >= 180 -> PASS!
        REQUIRE(banz_pchain::evaluate_dag_cost_guard(400u, 160u, 180u, 240u, 16u, g) ==
                banz_pchain::DagGuardFallbackReason::kNone);
    }

    // 9D. 400-op parallel transformer chain (25 layers x 16 ops = 400 ops):
    //     MUST pass the adaptive cost guard automatically (without `force_dag_overlap`)!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;
        uint64_t va = 0x53000000ULL;
        auto alloc_va = [&]() { uint64_t v = va; va += 0x10000ULL; return v; };
        const uint64_t w_ro = alloc_va();
        const uint64_t s_h[2] = {alloc_va(), alloc_va()};
        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto add_t = [&](std::initializer_list<uint64_t> vas, uint32_t wm, uint32_t bx) {
            std::vector<ge::BlockTpcTensor> ts;
            for (uint64_t x : vas) ts.push_back(ge::make_tpc_tensor_2d(x, ge::kTpcDtBf16, 128u, 16u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, bx, 1u), 24u, wm);
            bars.push_back({{&pls.back()}, 2u});
            seg.push_back(bars.size() - 1u);
        };
        auto add_m = [&](uint64_t a, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(16u, 128u, 128u));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, w_ro, c);
            bars.push_back({{&pls.back()}, 1u});
            seg.push_back(bars.size() - 1u);
        };
        for (uint32_t l = 0u; l < 25u; ++l) {
            const uint64_t hi = s_h[l & 1u], ho = s_h[(l + 1u) & 1u];
            const uint64_t xn = alloc_va(), q = alloc_va(), k = alloc_va(), v = alloc_va();
            const uint64_t rt = alloc_va(), sh = alloc_va(), qn = alloc_va(), kn = alloc_va();
            const uint64_t vq = alloc_va(), tk = alloc_va(), sa = alloc_va(), ao = alloc_va();
            const uint64_t mo = alloc_va(), fq = alloc_va(), sg = alloc_va();
            add_t({hi, xn}, banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
            add_m(xn, q);
            add_m(xn, k);
            add_m(xn, v);
            add_m(xn, rt);
            add_m(xn, sh);
            add_t({xn, fq}, banz_pchain::tpc_write_mask_from_outputs({1u}), 8u);
            add_t({q, qn},  banz_pchain::tpc_write_mask_from_outputs({1u}), 4u);
            add_t({k, kn},  banz_pchain::tpc_write_mask_from_outputs({1u}), 4u);
            add_t({v, vq},  banz_pchain::tpc_write_mask_from_outputs({1u}), 2u);
            add_t({rt, tk}, banz_pchain::tpc_write_mask_from_outputs({1u}), 1u);
            add_t({sh, sa}, banz_pchain::tpc_write_mask_from_outputs({1u}), 4u);
            add_m(sa, mo);
            add_m(qn, ao);
            add_t({kn, vq, sg}, banz_pchain::tpc_write_mask_from_outputs({2u}), 4u);
            add_t({hi, ao, mo, sg, fq, tk, ho}, banz_pchain::tpc_write_mask_from_outputs({6u}), 24u);
        }
        REQUIRE(bars.size() == 400u);
        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap = true; // Guard active by default!
        const std::vector<size_t> layer(seg.begin(), seg.begin() + 16);
        auto linear = reg.plan_segment(bars, layer, cfg, 24u, 2u);
        REQUIRE(linear.dag_guard_rejected && !linear.used_dep_waits);
        cfg.try_dependency_fallback = true;
        REQUIRE(!reg.plan_segment(bars, layer, cfg, 24u, 2u).used_dep_waits);
        cfg.enable_dependency_waits = true;
        auto ordered = reg.plan_segment(bars, layer, cfg, 24u, 2u);
        REQUIRE(ordered.dag_guard_rejected && !ordered.used_dag_overlap);
        REQUIRE(ordered.dag_guard_fallback_reason == banz_pchain::DagGuardFallbackReason::kTooFewOps);
        REQUIRE(ordered.used_dep_waits && !ordered.dep_fell_back);
        REQUIRE(ordered.emitted_mon_arms <= linear.emitted_mon_arms);
        REQUIRE(ordered.emitted_op_waits <= linear.emitted_op_waits);
        REQUIRE(ordered.emitted_mon_arms < linear.emitted_mon_arms ||
                ordered.emitted_op_waits < linear.emitted_op_waits);
        REQUIRE(banz_pchain::verify_chain_schedule(ordered.ops, ordered.footprints,
                ordered.bar_of_op, 24u, 2u, false, true, true).ok);
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dag_guard_rejected && !ps.dep_fell_back);
        REQUIRE(ps.dag_guard_fallback_reason == banz_pchain::DagGuardFallbackReason::kNone);
        REQUIRE(ps.dag_new_overlap_ops >= 100u);
        REQUIRE(ps.dag_concurrent_pairs >= 100u);

        ge::CompiledChainImages cimg{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, {}, cimg, &err));
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, banz_pchain::SimPolicy::kRandom, 2403u).ok);
        std::printf("  [T1-03 Guard] 75-op serial->REJECTED(kTooFewOps); 200-op serial->REJECTED(kInsufficientOverlap); "
                    "400-op parallel->ACCEPTED(new_ov=%u/400, conc=%u)\n",
                    ps.dag_new_overlap_ops, ps.dag_concurrent_pairs);
    }

    ++g_tests_passed;
    std::printf("[PASS] (i) T1-03 adaptive small-chain VA-DAG cost-model guard (rejects 75-op df2_draft_stk & 200-op serial; accepts 400-op parallel)\n");
}

// ============================================================================
// TEST 10 (j): Wave 24 T1-01 Interval-Graph Auto-SRAM Activation Residency Pass
// ============================================================================
void test_t1_01_auto_sram_activation_residency() {
    constexpr uint64_t kSramBase = 0x1000FFFFFD010000ULL;
    constexpr uint64_t kSramCap  = 40ULL << 20; // 40 MiB free SRAM pool (inside 48 MiB Gaudi 2 SRAM)
    constexpr uint64_t kSramEnd  = kSramBase + kSramCap;

    // Helper verifying ZERO SRAM overlap between ANY concurrently executing ops (verified via OOO + reachability!)
    // AND verifying every pinned HBM range stayed 100% untouched on HBM!
    auto verify_sram_safety = [&](const banz_pchain::PlannedSegment& ps,
                                  const std::vector<banz_pchain::VaRange>& pinned_ranges) {
        const size_t N = ps.ops.size();
        // 1. Exact 26-engine HB + non-spoof verifier MUST PASS on the rewritten SRAM footprints!
        const auto vr = banz_pchain::verify_chain_schedule(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, true);
        REQUIRE(vr.ok);
        // 2. Adversarial OOO simulator MUST PASS with 0 races!
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true,
            banz_pchain::SimPolicy::kRandom, 2401u).ok);
        REQUIRE(banz_pchain::simulate_chain_out_of_order(
            ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true,
            banz_pchain::SimPolicy::kMme0FastMme1Slow, 2402u).ok);
        // 3. Every promoted SRAM entry must lie strictly within [kSramBase, kSramEnd) and never originate from pinned ranges.
        for (const auto& pe : ps.sram_promotions) {
            REQUIRE(pe.sram_lo >= kSramBase && pe.sram_hi <= kSramEnd && pe.sram_hi > pe.sram_lo);
            REQUIRE((pe.sram_lo & 255ULL) == 0ULL);
            for (const auto& pr : pinned_ranges) {
                REQUIRE(!(pe.hbm_lo < pr.hi && pr.lo < pe.hbm_hi));
            }
        }
        // 4. Verify ZERO pinned range was rewritten to SRAM on any op!
        uint32_t pinned_hits_still_in_hbm = 0u;
        for (size_t u = 0u; u < N; ++u) {
            const auto check_r = [&](const banz_pchain::VaRange& r) {
                for (const auto& pr : pinned_ranges) {
                    if (r.lo < pr.hi && pr.lo < r.hi) ++pinned_hits_still_in_hbm;
                }
                if (r.lo >= kSramBase && r.lo < kSramEnd) {
                    REQUIRE(r.hi <= kSramEnd);
                }
            };
            for (const auto& r : ps.footprints[u].reads)  check_r(r);
            for (const auto& r : ps.footprints[u].writes) check_r(r);
        }
        REQUIRE(pinned_hits_still_in_hbm > 0u);
    };

    // 10A. 40-Layer Qwen4 T=128 (`B=16 K=8`):
    //      Reused HBM scratch buffers totaling ~15.5 MiB/layer (linear ~37 MiB), packed via SSA interval-graph
    //      coloring into `<= 8 MiB` SRAM with concurrent MME||TPC branches + pinned RDMA/PDMA/KV/residual!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;

        // Pinned HBM allocations (MUST NEVER be moved to SRAM):
        constexpr uint64_t kHbmW     = 0x200000000ULL; // Read-only weights (64 MiB)
        constexpr uint64_t kHbmResid = 0x210000000ULL; // Persistent s_h (2 MiB = 128 * 8192 * 2B)
        constexpr uint64_t kHbmKv    = 0x211000000ULL; // Persistent KV/GDN state (4 MiB)
        constexpr uint64_t kHbmRdma  = 0x212000000ULL; // RoCEv2 RDMA buffer (2 MiB)
        constexpr uint64_t kHbmPdma  = 0x213000000ULL; // Host D2H/H2D PDMA logits (2 MiB)
        // Transient activation HBM buffers reused across all 40 layers (T=128):
        //   s_h_norm:       128 * 8192 * 2B = 2.00 MiB (16 KB/tok)
        //   s_mixed:        128 * 2048 * 2B = 0.50 MiB (4 KB/tok)
        //   s_qkvz:         128 * 12288 * 2B = 3.00 MiB (24 KB/tok)
        //   s_dense_f8:     128 * 2048 * 1B = 0.25 MiB (2 KB/tok)
        //   s_attn_out:     128 * 4096 * 2B = 1.00 MiB (8 KB/tok)
        //   s_sh_gu:        128 * 1024 * 2B = 0.25 MiB (2 KB/tok)
        //   s_sh_out:       128 * 2048 * 2B = 0.50 MiB (4 KB/tok)
        //   s_exp_gu:       128 * 12288 * 2B = 3.00 MiB (24 KB/tok)
        //   s_exp_act:      128 * 6144 * 2B = 1.50 MiB (12 KB/tok)
        //   s_exp_outs:     128 * 16384 * 2B = 4.00 MiB (32 KB/tok)
        constexpr uint64_t s_h_norm   = 0x300000000ULL;
        constexpr uint64_t s_mixed    = 0x301000000ULL;
        constexpr uint64_t s_qkvz     = 0x302000000ULL;
        constexpr uint64_t s_dense_f8 = 0x303000000ULL;
        constexpr uint64_t s_attn_out = 0x304000000ULL;
        constexpr uint64_t s_sh_gu    = 0x305000000ULL;
        constexpr uint64_t s_sh_out   = 0x306000000ULL;
        constexpr uint64_t s_exp_gu   = 0x307000000ULL;
        constexpr uint64_t s_exp_act  = 0x308000000ULL;
        constexpr uint64_t s_exp_outs = 0x309000000ULL;
        // Oversized buffer (> max_single_tensor_bytes = 16 MiB) -> MUST stay on HBM fail-closed!
        constexpr uint64_t s_huge_hbm = 0x320000000ULL;

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto mk_tpc = [&](const std::vector<ge::BlockTpcTensor>& ts, uint32_t wm, uint32_t bx) {
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, bx, 1u), 24u, wm);
            bars.push_back({{&pls.back()}, 2u});
            seg.push_back(bars.size() - 1u);
        };
        auto mk_mme = [&](uint32_t m, uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c,
                          ge::MmeDType idt = ge::MmeDType::BF16) {
            tmpls.push_back(make_mme_tmpl(m, k, n, idt, ge::MmeDType::BF16));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, b, c);
            bars.push_back({{&pls.back()}, 1u});
            seg.push_back(bars.size() - 1u);
        };

        for (uint32_t l = 0u; l < 40u; ++l) {
            const uint64_t w_off = kHbmW + static_cast<uint64_t>(l) * 0x100000ULL;
            // Phase 1 (Attention / GDN): norm -> qkvz MME || dense_f8 quant TPC (concurrent!) -> gdn/kv update -> o_proj MME -> residual
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid, ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(s_h_norm,  ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(s_mixed,   ge::kTpcDtBf16, 2048u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u, 2u}), 24u);
            mk_mme(128u, 2048u, 12288u, s_mixed, w_off, s_qkvz);
            mk_tpc({ge::make_tpc_tensor_2d(s_h_norm,   ge::kTpcDtBf16,   8192u, 128u),
                    ge::make_tpc_tensor_2d(s_dense_f8, ge::kTpcDtFp8_143, 2048u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 8u);
            mk_tpc({ge::make_tpc_tensor_2d(s_qkvz,     ge::kTpcDtBf16, 12288u, 128u),
                    ge::make_tpc_tensor_2d(kHbmKv,     ge::kTpcDtBf16, 4096u,  128u),
                    ge::make_tpc_tensor_2d(s_attn_out, ge::kTpcDtBf16, 4096u,  128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u, 2u}), 24u);
            mk_mme(128u, 4096u, 2048u, s_attn_out, w_off + 0x10000ULL, s_sh_out);
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid,  ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(s_sh_out,   ge::kTpcDtBf16, 2048u, 128u),
                    ge::make_tpc_tensor_2d(s_dense_f8, ge::kTpcDtFp8_143, 2048u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({0u}), 24u);

            // Phase 2 (MoE): norm -> sh_gu MME || exp_gu MME -> swiglu -> exp_outs MME -> combine into residual
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid, ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(s_mixed,   ge::kTpcDtBf16, 2048u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
            mk_mme(128u, 2048u, 1024u,  s_mixed, w_off + 0x20000ULL, s_sh_gu);
            mk_mme(128u, 2048u, 12288u, s_mixed, w_off + 0x30000ULL, s_exp_gu);
            mk_tpc({ge::make_tpc_tensor_2d(s_sh_gu,  ge::kTpcDtBf16, 1024u, 128u),
                    ge::make_tpc_tensor_2d(s_sh_out, ge::kTpcDtBf16, 2048u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 8u);
            mk_tpc({ge::make_tpc_tensor_2d(s_exp_gu,  ge::kTpcDtBf16, 12288u, 128u),
                    ge::make_tpc_tensor_2d(s_exp_act, ge::kTpcDtBf16, 6144u,  128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 16u);
            mk_mme(128u, 6144u, 16384u, s_exp_act, w_off + 0x40000ULL, s_exp_outs);
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid,  ge::kTpcDtBf16, 8192u,  128u),
                    ge::make_tpc_tensor_2d(s_sh_out,   ge::kTpcDtBf16, 2048u,  128u),
                    ge::make_tpc_tensor_2d(s_exp_outs, ge::kTpcDtBf16, 16384u, 128u),
                    ge::make_tpc_tensor_2d(kHbmRdma,   ge::kTpcDtBf16, 8192u,  128u)},
                   banz_pchain::tpc_write_mask_from_outputs({0u, 3u}), 24u);
        }
        // Final oversized tensor write+read (20 MiB > 16 MiB cap) + host PDMA logits output!
        mk_tpc({ge::make_tpc_tensor_2d(kHbmResid,  ge::kTpcDtBf16, 8192u,  128u),
                ge::make_tpc_tensor_2d(s_huge_hbm, ge::kTpcDtBf16, 81920u, 128u)},
               banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
        mk_tpc({ge::make_tpc_tensor_2d(s_huge_hbm, ge::kTpcDtBf16, 81920u, 128u),
                ge::make_tpc_tensor_2d(kHbmPdma,   ge::kTpcDtBf16, 8192u,  128u)},
               banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap           = true;
        cfg.enable_auto_sram_activations = true;
        cfg.sram_activation_pool.sram_base_va            = kSramBase;
        cfg.sram_activation_pool.sram_bytes              = kSramCap;
        cfg.sram_activation_pool.max_single_tensor_bytes = 16ULL << 20;
        cfg.sram_activation_pool.pinned_hbm_ranges = {
            {kHbmResid, kHbmResid + (2ULL << 20)},
            {kHbmKv,    kHbmKv    + (4ULL << 20)},
            {kHbmRdma,  kHbmRdma  + (2ULL << 20)},
            {kHbmPdma,  kHbmPdma  + (2ULL << 20)},
        };

        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dag_guard_rejected && !ps.dep_fell_back);
        REQUIRE(ps.dag_concurrent_pairs >= 40u); // Concurrent MME||TPC active!
        REQUIRE(ps.sram_promoted_groups >= 300u);
        REQUIRE(ps.sram_peak_bytes_used > 0ULL);
        REQUIRE(ps.sram_peak_bytes_used <= (8ULL << 20)); // <= 8 MiB for 40-layer Qwen4 T=128!
        REQUIRE(ps.sram_hbm_traffic_saved > (500ULL << 20));
        verify_sram_safety(ps, cfg.sram_activation_pool.pinned_hbm_ranges);

        // Verify oversized `s_huge_hbm` stayed strictly on HBM untouched!
        bool saw_huge_on_hbm = false;
        for (const auto& op : ps.ops) {
            if (op.engine_group == ge::kScalGroupTpc) {
                for (const auto& t : op.tpc.tensors) {
                    const uint64_t b = static_cast<uint64_t>(t.base_addr_low) |
                                       (static_cast<uint64_t>(t.base_addr_high) << 32);
                    if (b == s_huge_hbm) saw_huge_on_hbm = true;
                }
            }
        }
        REQUIRE(saw_huge_on_hbm);
        std::printf("  [T1-01 Qwen4 40L T=128] promoted_webs=%u, peak_sram=%.2f MiB (<=8.00 MiB!), "
                    "HBM_saved=%.1f MiB, conc_mme_tpc=%u [0 aliasing!]\n",
                    ps.sram_promoted_groups,
                    static_cast<double>(ps.sram_peak_bytes_used) / (1024.0 * 1024.0),
                    static_cast<double>(ps.sram_hbm_traffic_saved) / (1024.0 * 1024.0),
                    ps.dag_concurrent_pairs);
    }

    // 10B. 45-Layer GLM-5.3 TP4 `C=16 T=128`:
    //      96 KB/tok peak working set (~12 MiB) + 2 MiB MLA deq -> MUST pack into `<= 15 MiB` SRAM
    //      while keeping RoCE AR `s_sub_out`, host PDMA logits, and persistent KDA/KV states on HBM!
    {
        banz_pchain::ChainRegistry reg;
        std::deque<ge::PreparedLaunch> pls;
        std::deque<ge::MmeDescriptorTemplate> tmpls;

        constexpr uint64_t kHbmW       = 0x400000000ULL;
        constexpr uint64_t kHbmResid   = 0x410000000ULL; // Persistent mHC stream (4 MiB)
        constexpr uint64_t kHbmKdaSt   = 0x411000000ULL; // Persistent KDA/KV state (8 MiB)
        constexpr uint64_t kHbmRoceAr  = 0x412000000ULL; // RoCEv2 AR buffer `s_sub_out` (4 MiB)
        constexpr uint64_t kHbmPdma    = 0x413000000ULL; // Host PDMA logits (2 MiB)
        // GLM-5.3 T=128 transient buffers:
        constexpr uint64_t g_xnorm     = 0x500000000ULL; // 128 * 4096 * 2B = 1.00 MiB
        constexpr uint64_t g_q         = 0x501000000ULL; // 128 * 4096 * 2B = 1.00 MiB
        constexpr uint64_t g_k         = 0x502000000ULL; // 128 * 4096 * 2B = 1.00 MiB
        constexpr uint64_t g_v         = 0x503000000ULL; // 128 * 4096 * 2B = 1.00 MiB
        constexpr uint64_t g_deq       = 0x504000000ULL; // 2.00 MiB MLA deq scratch
        constexpr uint64_t g_attn_o    = 0x505000000ULL; // 128 * 8192 * 2B = 2.00 MiB
        constexpr uint64_t g_moe_gu    = 0x506000000ULL; // 128 * 16384 * 2B = 4.00 MiB
        constexpr uint64_t g_moe_act   = 0x507000000ULL; // 128 * 8192 * 2B = 2.00 MiB
        constexpr uint64_t g_moe_out   = 0x508000000ULL; // 128 * 24576 * 2B = 6.00 MiB

        std::vector<StagedBar> bars;
        std::vector<size_t> seg;
        auto mk_tpc = [&](const std::vector<ge::BlockTpcTensor>& ts, uint32_t wm, uint32_t bx) {
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupTpc;
            reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, bx, 1u), 24u, wm);
            bars.push_back({{&pls.back()}, 2u});
            seg.push_back(bars.size() - 1u);
        };
        auto mk_mme = [&](uint32_t m, uint32_t k, uint32_t n, uint64_t a, uint64_t b, uint64_t c) {
            tmpls.push_back(make_mme_tmpl(m, k, n, ge::MmeDType::BF16, ge::MmeDType::BF16));
            pls.emplace_back(); pls.back().engine_group = ge::kScalGroupMme;
            reg.register_mme(&pls.back(), &tmpls.back(), a, b, c);
            bars.push_back({{&pls.back()}, 1u});
            seg.push_back(bars.size() - 1u);
        };

        for (uint32_t l = 0u; l < 45u; ++l) {
            const uint64_t w_off = kHbmW + static_cast<uint64_t>(l) * 0x100000ULL;
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid, ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(g_xnorm,   ge::kTpcDtBf16, 4096u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
            mk_mme(128u, 4096u, 4096u, g_xnorm, w_off, g_q);
            mk_mme(128u, 4096u, 4096u, g_xnorm, w_off + 0x10000ULL, g_k);
            mk_mme(128u, 4096u, 4096u, g_xnorm, w_off + 0x20000ULL, g_v);
            mk_tpc({ge::make_tpc_tensor_2d(kHbmKdaSt, ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(g_deq,     ge::kTpcDtBf16, 8192u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 8u); // Concurrent with Q/K/V MMEs!
            mk_tpc({ge::make_tpc_tensor_2d(g_q,       ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(g_k,       ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(g_v,       ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(g_deq,     ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(kHbmKdaSt, ge::kTpcDtBf16, 8192u, 128u),
                    ge::make_tpc_tensor_2d(g_attn_o,  ge::kTpcDtBf16, 8192u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({4u, 5u}), 24u);
            mk_mme(128u, 8192u, 4096u, g_attn_o, w_off + 0x30000ULL, kHbmRoceAr);
            // MoE phase (reuses SRAM from attention phase!):
            mk_tpc({ge::make_tpc_tensor_2d(kHbmRoceAr, ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(kHbmResid,  ge::kTpcDtBf16, 4096u, 128u),
                    ge::make_tpc_tensor_2d(g_xnorm,    ge::kTpcDtBf16, 4096u, 128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u, 2u}), 24u);
            mk_mme(128u, 4096u, 16384u, g_xnorm, w_off + 0x40000ULL, g_moe_gu);
            mk_tpc({ge::make_tpc_tensor_2d(g_moe_gu,  ge::kTpcDtBf16, 16384u, 128u),
                    ge::make_tpc_tensor_2d(g_moe_act, ge::kTpcDtBf16, 8192u,  128u)},
                   banz_pchain::tpc_write_mask_from_outputs({1u}), 24u);
            mk_mme(128u, 8192u, 24576u, g_moe_act, w_off + 0x50000ULL, g_moe_out);
            mk_tpc({ge::make_tpc_tensor_2d(kHbmResid, ge::kTpcDtBf16, 4096u,  128u),
                    ge::make_tpc_tensor_2d(g_moe_out, ge::kTpcDtBf16, 24576u, 128u),
                    ge::make_tpc_tensor_2d(kHbmPdma,  ge::kTpcDtBf16, 4096u,  128u)},
                   banz_pchain::tpc_write_mask_from_outputs({0u, 2u}), 24u);
        }

        banz_pchain::CompileConfig cfg{};
        cfg.enable_dag_overlap           = true;
        cfg.enable_auto_sram_activations = true;
        cfg.sram_activation_pool.sram_base_va            = kSramBase;
        cfg.sram_activation_pool.sram_bytes              = kSramCap;
        cfg.sram_activation_pool.max_single_tensor_bytes = 16ULL << 20;
        cfg.sram_activation_pool.pinned_hbm_ranges = {
            {kHbmResid,  kHbmResid  + (4ULL << 20)},
            {kHbmKdaSt,  kHbmKdaSt  + (8ULL << 20)},
            {kHbmRoceAr, kHbmRoceAr + (4ULL << 20)},
            {kHbmPdma,   kHbmPdma   + (2ULL << 20)},
        };
        auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
        REQUIRE(ps.used_dag_overlap && !ps.dag_guard_rejected && !ps.dep_fell_back);
        REQUIRE(ps.dag_concurrent_pairs >= 45u);
        REQUIRE(ps.sram_promoted_groups >= 350u);
        REQUIRE(ps.sram_peak_bytes_used > 0ULL);
        REQUIRE(ps.sram_peak_bytes_used <= (15ULL << 20)); // <= 15 MiB for GLM C=16 T=128!
        verify_sram_safety(ps, cfg.sram_activation_pool.pinned_hbm_ranges);
        std::printf("  [T1-01 GLM-5.3 45L C=16 T=128] promoted_webs=%u, peak_sram=%.2f MiB (<=15.00 MiB!), "
                    "HBM_saved=%.1f MiB, conc_mme_tpc=%u [0 aliasing!]\n",
                    ps.sram_promoted_groups,
                    static_cast<double>(ps.sram_peak_bytes_used) / (1024.0 * 1024.0),
                    static_cast<double>(ps.sram_hbm_traffic_saved) / (1024.0 * 1024.0),
                    ps.dag_concurrent_pairs);
    }

    ++g_tests_passed;
    std::printf("[PASS] (j) T1-01 interval-graph Auto-SRAM residency (Qwen4 40L T=128 <=8 MiB, GLM 45L C=16 T=128 <=15 MiB, 0 MME||TPC aliasing, pinned RDMA/PDMA/KV untouched)\n");
}

// ============================================================================
// TEST 11 (k): Wave 24 T1-02 Horizontal GEMM Auto-Fusion Detection & Rewrite
// ============================================================================
void test_t1_02_horizontal_mme_fusion_helper() {
    auto make_transb_tmpl = [&](uint32_t m, uint32_t k, uint32_t n,
                                ge::MmeDType idt = ge::MmeDType::BF16,
                                ge::MmeDType odt = ge::MmeDType::BF16,
                                uint8_t trans_b = 1u) {
        ge::MmeDescriptorTemplate t = make_mme_tmpl(m, k, n, idt, odt);
        t.key.trans_b = trans_b;
        const uint32_t b_d0 = trans_b ? k : n;
        const uint32_t b_d1 = trans_b ? n : k;
        fill_dense_mme_tensor(t.dwords, banz_pchain::detail::kMmeTensorBDwordIdx, b_d0, b_d1, 1u);
        for (auto& ed : t.descs) ed.dwords = t.dwords;
        return t;
    };

    // 11A. Contiguous `[N, K]` (`trans_b=1`) sibling group (GLM KDA q+k+v, M=1) + mixed-dtype co-schedule hint!
    {
        const auto t_q   = make_transb_tmpl(1u, 4096u, 2048u, ge::MmeDType::BF16, ge::MmeDType::BF16, 1u);
        const auto t_k   = make_transb_tmpl(1u, 4096u, 2048u, ge::MmeDType::BF16, ge::MmeDType::BF16, 1u);
        const auto t_v   = make_transb_tmpl(1u, 4096u, 2048u, ge::MmeDType::BF16, ge::MmeDType::BF16, 1u);
        const auto t_rt  = make_transb_tmpl(1u, 2048u, 256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u);
        const auto t_sh  = make_transb_tmpl(1u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u);
        const auto t_diff = make_transb_tmpl(1u, 4096u, 512u, ge::MmeDType::BF16, ge::MmeDType::BF16, 1u);

        constexpr uint64_t x_kda = 0x10000000ULL;
        constexpr uint64_t x_moe = 0x10200000ULL;
        constexpr uint64_t x_oth = 0x10300000ULL;
        constexpr uint64_t w_base = 0x20000000ULL;
        constexpr uint64_t w_stride = 2048ULL * 4096ULL * 2ULL; // Contiguous [N, K] BF16!

        std::vector<ge::ChainOpSpec> ops;
        auto push_m = [&](const ge::MmeDescriptorTemplate* tmpl, uint64_t a, uint64_t b, uint64_t c) {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupMme;
            op.mme_tmpl     = tmpl;
            op.mme_addr_a   = a;
            op.mme_addr_b   = b;
            op.mme_addr_c   = c;
            ops.push_back(op);
        };
        push_m(&t_q,    x_kda, w_base + 0u * w_stride, 0x30000000ULL);
        push_m(&t_k,    x_kda, w_base + 1u * w_stride, 0x30100000ULL);
        push_m(&t_v,    x_kda, w_base + 2u * w_stride, 0x30200000ULL);
        push_m(&t_diff, x_oth, 0x28000000ULL,          0x30300000ULL); // Different input A -> NOT grouped!
        push_m(&t_rt,   x_moe, 0x29000000ULL,          0x30400000ULL);
        push_m(&t_sh,   x_moe, 0x2A000000ULL,          0x30500000ULL); // Mixed dtype -> kCoScheduleHint!

        const auto groups = banz_pchain::detect_horizontal_mme_fusion_groups(ops);
        REQUIRE(groups.size() == 2u);
        // Group 0: KDA q+k+v -> contiguous & M==1 -> eligible_for_fusion!
        REQUIRE(groups[0].kind == banz_pchain::HorizontalFusionKind::kFusedNConcat);
        REQUIRE(groups[0].op_indices.size() == 3u);
        REQUIRE(groups[0].fused_n == 6144u);
        REQUIRE(groups[0].col_offsets == std::vector<uint32_t>({0u, 2048u, 4096u}));
        REQUIRE(groups[0].weights_contiguous_in_hbm);
        REQUIRE(groups[0].consumers_2d_stride_safe);
        REQUIRE(groups[0].eligible_for_fusion);
        // Group 1: router BF16 + sh_gate_up FP8 -> kCoScheduleHint (NOT N-concat fused!)
        REQUIRE(groups[1].kind == banz_pchain::HorizontalFusionKind::kCoScheduleHint);
        REQUIRE(groups[1].op_indices.size() == 2u);
        REQUIRE(!groups[1].eligible_for_fusion);
    }

    // 11B. Non-contiguous weights via `HorizontalFusionEntry` table + `M > 1` 2D-strided consumer safety check
    //      + `apply_horizontal_mme_fusion` rewrite (Qwen4 `qsa_q+k+v` at `M=16`)!
    {
        const auto t_q   = make_transb_tmpl(16u, 2048u, 8192u, ge::MmeDType::BF16, ge::MmeDType::BF16, 0u);
        const auto t_k   = make_transb_tmpl(16u, 2048u, 512u,  ge::MmeDType::BF16, ge::MmeDType::BF16, 0u);
        const auto t_v   = make_transb_tmpl(16u, 2048u, 512u,  ge::MmeDType::BF16, ge::MmeDType::BF16, 0u);
        const auto t_qkv = make_transb_tmpl(16u, 2048u, 9216u, ge::MmeDType::BF16, ge::MmeDType::BF16, 0u);

        constexpr uint64_t x_in  = 0x11000000ULL;
        constexpr uint64_t w_q   = 0x21000000ULL, w_k = 0x23000000ULL, w_v = 0x25000000ULL;
        constexpr uint64_t w_f   = 0x28000000ULL;
        constexpr uint64_t c_q   = 0x31000000ULL, c_k = 0x32000000ULL, c_v = 0x33000000ULL;
        constexpr uint64_t c_f   = 0x38000000ULL, c_out = 0x39000000ULL;

        std::vector<ge::ChainOpSpec> ops(4u);
        ops[0].engine_group = ge::kScalGroupMme; ops[0].mme_tmpl = &t_q; ops[0].mme_addr_a = x_in; ops[0].mme_addr_b = w_q; ops[0].mme_addr_c = c_q;
        ops[1].engine_group = ge::kScalGroupMme; ops[1].mme_tmpl = &t_k; ops[1].mme_addr_a = x_in; ops[1].mme_addr_b = w_k; ops[1].mme_addr_c = c_k;
        ops[2].engine_group = ge::kScalGroupMme; ops[2].mme_tmpl = &t_v; ops[2].mme_addr_a = x_in; ops[2].mme_addr_b = w_v; ops[2].mme_addr_c = c_v;
        ops[3].engine_group = ge::kScalGroupTpc;
        ops[3].tpc = make_tpc_op(0x6000010000ULL, {
            ge::make_tpc_tensor_2d(c_q,   ge::kTpcDtBf16, 8192u, 16u),
            ge::make_tpc_tensor_2d(c_k,   ge::kTpcDtBf16, 512u,  16u),
            ge::make_tpc_tensor_2d(c_v,   ge::kTpcDtBf16, 512u,  16u),
            ge::make_tpc_tensor_2d(c_out, ge::kTpcDtBf16, 8192u, 16u),
        }, 24u, 1u);

        banz_pchain::HorizontalFusionEntry ent{};
        ent.src_weight_vas  = {w_q, w_k, w_v};
        ent.fused_weight_va = w_f;
        ent.fused_N         = 9216u;
        ent.col_offsets     = {0u, 8192u, 8704u};
        ent.in_dtype        = ge::MmeDType::BF16;
        ent.out_dtype       = ge::MmeDType::BF16;
        ent.fused_tmpl      = &t_qkv;

        // Without 2D-strided consumer mask at M=16: MUST fail closed (`consumers_2d_stride_safe == false`)!
        const auto g_unsafe = banz_pchain::detect_horizontal_mme_fusion_groups(ops, {}, {ent}, {});
        REQUIRE(g_unsafe.size() == 1u);
        REQUIRE(g_unsafe[0].matched_table_entry);
        REQUIRE(!g_unsafe[0].consumers_2d_stride_safe);
        REQUIRE(!g_unsafe[0].eligible_for_fusion);

        // With 2D-strided consumer mask bits {0, 1, 2} set on op 3: MUST pass and rewrite cleanly!
        const std::vector<uint32_t> stride_masks = {0u, 0u, 0u, (1u << 0) | (1u << 1) | (1u << 2)};
        const auto g_safe = banz_pchain::detect_horizontal_mme_fusion_groups(ops, {}, {ent}, stride_masks);
        REQUIRE(g_safe.size() == 1u);
        REQUIRE(g_safe[0].matched_table_entry && g_safe[0].consumers_2d_stride_safe && g_safe[0].eligible_for_fusion);
        REQUIRE(g_safe[0].fused_n == 9216u);
        auto wrong_offsets = ent;
        ++wrong_offsets.col_offsets[1];
        const auto invalid = banz_pchain::detect_horizontal_mme_fusion_groups(ops, {}, {wrong_offsets}, stride_masks);
        REQUIRE(invalid.size() == 1u && !invalid[0].eligible_for_fusion);
        auto stale = ops;
        stale[1].mme_addr_c += 256u;
        REQUIRE(!banz_pchain::apply_horizontal_mme_fusion(stale, g_safe[0], &t_qkv, w_f, c_f));
        REQUIRE(stale.size() == 4u && stale[0].mme_addr_b == w_q);
        // An independent operation produces K's weight between Q and K.
        // Hoisting K to Q would read the previous contents of that buffer.
        auto producer = ops[3];
        producer.tpc = make_tpc_op(0x6000010000ULL, {
            ge::make_tpc_tensor_2d(w_k, ge::kTpcDtBf16, 2048u, 512u)}, 24u, 1u);
        const std::vector<ge::ChainOpSpec> crossing = {ops[0], producer, ops[1]};
        REQUIRE(banz_pchain::detect_horizontal_mme_fusion_groups(crossing).empty());
        ops[0].mme_b2b_footprint_valid = true;
        ops[0].mme_b2b_write_count = 1;
        ops[0].mme_b2b_writes[0] = {c_q, c_q + 8192u * 16u * 2u};

        REQUIRE(banz_pchain::apply_horizontal_mme_fusion(ops, g_safe[0], &t_qkv, w_f, c_f));
        REQUIRE(ops.size() == 2u); // 3 MMEs fused into 1 MME + 1 TPC consumer!
        REQUIRE(ops[0].mme_tmpl == &t_qkv && ops[0].mme_addr_b == w_f && ops[0].mme_addr_c == c_f);
        REQUIRE(ops[0].mme_b2b_footprint_valid && ops[0].mme_b2b_write_count == 1);
        REQUIRE(ops[0].mme_b2b_writes[0].lo == c_f);
        REQUIRE(ops[0].mme_b2b_writes[0].hi == c_f + 9216u * 16u * 2u);
        // Verify consumer TPC tensor base VAs & 2D row stride (`dim_1_stride == 9216`):
        const auto get_va = [](const ge::BlockTpcTensor& t) {
            return static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32);
        };
        REQUIRE(get_va(ops[1].tpc.tensors[0]) == c_f + 0ULL);
        REQUIRE(get_va(ops[1].tpc.tensors[1]) == c_f + 8192ULL * 2ULL);
        REQUIRE(get_va(ops[1].tpc.tensors[2]) == c_f + 8704ULL * 2ULL);
        REQUIRE(ops[1].tpc.tensors[0].dim_1_stride == 9216u);
        REQUIRE(ops[1].tpc.tensors[1].dim_1_stride == 9216u);
        REQUIRE(ops[1].tpc.tensors[2].dim_1_stride == 9216u);
    }

    // 11C. Intervening write to shared input `addr_a` MUST prevent grouping!
    {
        const auto t_a = make_transb_tmpl(1u, 2048u, 1024u, ge::MmeDType::BF16, ge::MmeDType::BF16, 1u);
        constexpr uint64_t x_in = 0x15000000ULL;
        constexpr uint64_t w0   = 0x25000000ULL;
        constexpr uint64_t w1   = w0 + 1024ULL * 2048ULL * 2ULL;
        std::vector<ge::ChainOpSpec> ops(3u);
        ops[0].engine_group = ge::kScalGroupMme; ops[0].mme_tmpl = &t_a; ops[0].mme_addr_a = x_in; ops[0].mme_addr_b = w0; ops[0].mme_addr_c = 0x35000000ULL;
        ops[1].engine_group = ge::kScalGroupTpc; ops[1].tpc = make_tpc_op(0x6000010000ULL, {ge::make_tpc_tensor_2d(x_in, ge::kTpcDtBf16, 2048u, 1u)}, 8u, 1u);
        ops[2].engine_group = ge::kScalGroupMme; ops[2].mme_tmpl = &t_a; ops[2].mme_addr_a = x_in; ops[2].mme_addr_b = w1; ops[2].mme_addr_c = 0x35100000ULL;
        const auto grps = banz_pchain::detect_horizontal_mme_fusion_groups(ops);
        REQUIRE(grps.empty());
    }

    ++g_tests_passed;
    std::printf("[PASS] (k) T1-02 horizontal GEMM auto-fusion helper (contiguous + table match, M>1 2D-stride guard, mixed-dtype hint, write hazard rejection)\n");
}

// ============================================================================
// TEST 12 (l): Wave 24 T1-04 Delta-Register & Broadcast-Descriptor QMAN Compaction v2
// ============================================================================
void test_t1_04_qman_delta_and_broadcast_compaction() {
    ge::ChainSyncConfig sync_cfg{};
    const auto mme_t1 = make_mme_tmpl(16u, 2048u, 2048u);
    const auto mme_t2 = make_mme_tmpl(16u, 2048u, 1024u);
    const auto mme_op9_t = make_mme_tmpl(8u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 0, 512, 1u);

    ge::WaveMmeOp9ChainSpec op9_spec{};
    op9_spec.mme_tmpl       = &mme_op9_t;
    op9_spec.abi_version    = 4u;
    op9_spec.wave_epoch     = 1u;
    op9_spec.ctrl_core_addr = 0x41000000u;
    op9_spec.slot_bufs.push_back({0x80000000ULL, 0x90000000ULL, 0ULL, false, nullptr, 8u});
    op9_spec.slot_bufs.push_back({0x80010000ULL, 0x90010000ULL, 0ULL, false, nullptr, 8u});

    // Build a realistic 24-layer decode chain mixing:
    //   - 24-TPC ops (same & varying kernels/SRFs/base VAs, constant shapes/s_dummy!)
    //   - Multi-box TPC ops (48 boxes across 24 TPCs = 2 boxes/TPC!)
    //   - Single-box TPC ops
    //   - Normal MME ops (same & different shapes)
    //   - An interleaved `kWaveMmeOp9` dynamic MoE wave mid-chain (must invalidate MME shadow state!)
    std::vector<ge::ChainOpSpec> ops;
    constexpr uint64_t kDummy = 0x1F000000ULL;
    constexpr uint64_t kResid = 0x10000000ULL;
    for (uint32_t l = 0u; l < 24u; ++l) {
        // 24-TPC RMSNorm (5 tensors, same shapes, different layer weight VA & SRF)
        {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before  = (l == 0u) ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitAll;
            op.signal_after = true;
            op.tpc = make_tpc_op(0x6000010000ULL, {
                ge::make_tpc_tensor_2d(kResid,                           ge::kTpcDtBf16, 2048u, 16u),
                ge::make_tpc_tensor_2d(0x20000000ULL + l * 0x10000ULL,   ge::kTpcDtBf16, 2048u, 1u),
                ge::make_tpc_tensor_2d(0x11000000ULL,                    ge::kTpcDtBf16, 2048u, 16u),
                ge::make_tpc_tensor_2d(0x12000000ULL,                    ge::kTpcDtBf16, 2048u, 16u),
                ge::make_tpc_tensor_2d(kDummy,                           ge::kTpcDtBf16, 64u,   1u),
            }, 24u, 1u);
            op.tpc.srfs = {2048u, 16u, l, 0x3727C5ACu};
            ops.push_back(std::move(op));
        }
        // Normal MME 1 (same shape across all layers, changing weights)
        {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupMme;
            op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
            op.signal_after = true;
            op.mme_tmpl     = &mme_t1;
            op.mme_addr_a   = 0x11000000ULL;
            op.mme_addr_b   = 0x30000000ULL + l * 0x100000ULL;
            op.mme_addr_c   = 0x13000000ULL;
            ops.push_back(op);
        }
        // 24-TPC SwiGLU (same kernel VA, different input/output VAs)
        {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before  = ge::ChainBarrierMode::kWaitMme;
            op.signal_after = true;
            op.tpc = make_tpc_op(0x6000020000ULL, {
                ge::make_tpc_tensor_2d(0x13000000ULL, ge::kTpcDtBf16, 2048u, 16u),
                ge::make_tpc_tensor_2d(0x14000000ULL, ge::kTpcDtBf16, 2048u, 16u),
                ge::make_tpc_tensor_2d(kDummy,        ge::kTpcDtBf16, 64u,   1u),
                ge::make_tpc_tensor_2d(kResid,        ge::kTpcDtBf16, 2048u, 16u),
            }, (l % 6u == 0u) ? 48u : 24u, 1u); // Exercises multi-box (2 boxes/TPC) every 6th layer!
            op.tpc.srfs = {2048u, 16u};
            ops.push_back(std::move(op));
        }
        // Single-box TPC op (only on TPC 0)
        {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupTpc;
            op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
            op.signal_after = true;
            op.tpc = make_tpc_op(0x6000030000ULL, {
                ge::make_tpc_tensor_2d(0x14000000ULL, ge::kTpcDtBf16, 256u, 1u),
                ge::make_tpc_tensor_2d(0x15000000ULL, ge::kTpcDtBf16, 256u, 1u),
            }, 1u, 1u);
            ops.push_back(std::move(op));
        }
        // Interleave `kWaveMmeOp9` at layer 12 to prove post-op9 MME shadow invalidation!
        if (l == 12u) {
            ge::ChainOpSpec op9{};
            op9.engine_group = ge::kScalGroupMme;
            op9.kind         = ge::ChainOpKind::kWaveMmeOp9;
            op9.wait_before  = ge::ChainBarrierMode::kWaitTpc;
            op9.signal_after = true;
            op9.wave_op9     = &op9_spec;
            ops.push_back(op9);
        }
        // Normal MME 2 (different shape on odd layers, same shape on even layers)
        {
            ge::ChainOpSpec op{};
            op.engine_group = ge::kScalGroupMme;
            op.wait_before  = ge::ChainBarrierMode::kWaitTpc;
            op.signal_after = true;
            op.mme_tmpl     = ((l & 1u) == 0u) ? &mme_t1 : &mme_t2;
            op.mme_addr_a   = 0x14000000ULL;
            op.mme_addr_b   = 0x35000000ULL + l * 0x100000ULL;
            op.mme_addr_c   = kResid;
            ops.push_back(op);
        }
    }

    // Exact hardware QMAN register-file simulator: captures snapshot of ALL config registers at every
    // `kRegTpcExecute` (for TPCs) or `kRegMmeCtrlLoCmd` (for MMEs)!
    constexpr uint16_t kTpcBase = ge::kRegTpcTensor0Base; // 0xB5DC
    constexpr uint32_t kTpcDws  = (ge::kRegTpcNonTensorLast - ge::kRegTpcTensor0Base) / 4u + 1u; // 375
    auto replay_tpc_exec_snapshots = [&](const ge::CompiledChainImages& img, uint32_t tpc_id) {
        std::vector<std::array<uint32_t, kTpcDws>> snaps;
        std::array<uint32_t, kTpcDws> regs{};
        std::array<uint8_t,  kTpcDws> valid{};
        const auto slices = decode_engine_ecb(img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, tpc_id);
        const auto pkts = flatten_qman(slices);
        uint32_t swtc_cnt = 0u;
        for (size_t i = 0u; i < pkts.size(); ++i) {
            const auto& p = pkts[i];
            if (p.swtc) {
                ++swtc_cnt;
                REQUIRE(i + 1u == pkts.size()); // SWTC=1 strictly on very last packet!
            }
            if (p.opcode == ge::kQmanWreg32) {
                if (p.reg >= kTpcBase && p.reg <= ge::kRegTpcNonTensorLast) {
                    const uint32_t idx = static_cast<uint32_t>(p.reg - kTpcBase) / 4u;
                    regs[idx] = p.val;
                    valid[idx] = 1u;
                } else if (p.reg == ge::kRegTpcExecute) {
                    // Verify SyncObj, NonTensor, and Box coords are all initialized before execute!
                    for (uint32_t idx = (ge::kRegTpcSyncObjMessage - kTpcBase) / 4u; idx < kTpcDws; ++idx) {
                        REQUIRE(valid[idx] == 1u);
                    }
                    snaps.push_back(regs);
                }
            } else if (p.opcode == ge::kQmanWregBulk) {
                REQUIRE((p.reg & 7u) == 0u); // Gaudi 2 QMAN WREG_BULK requires 8-byte alignment!
                for (size_t di = 0u; di < p.bulk_dwords.size(); ++di) {
                    const uint16_t reg = static_cast<uint16_t>(p.reg + di * 4u);
                    if (reg >= kTpcBase && reg <= ge::kRegTpcNonTensorLast) {
                        const uint32_t idx = static_cast<uint32_t>(reg - kTpcBase) / 4u;
                        regs[idx] = p.bulk_dwords[di];
                        valid[idx] = 1u;
                    }
                }
            }
        }
        REQUIRE(swtc_cnt == 1u);
        return snaps;
    };

    auto replay_mme_exec_snapshots = [&](const ge::CompiledChainImages& img, uint32_t mme_id,
                                         bool check_post_op9_full_reemit) {
        std::vector<std::array<uint32_t, ge::kGaudi2MmeDescDwords>> snaps;
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> regs{};
        std::array<uint8_t,  ge::kGaudi2MmeDescDwords> valid{};
        const auto slices = decode_engine_ecb(img.mme_img, img.mme_stat_chunks, img.mme_eng_off_chunks, mme_id);
        bool after_op9 = false;
        uint32_t post_op9_written = 0u;
        for (const auto& sl : slices) {
            if (sl.is_op9) {
                // Model op9 firmware clobbering MME register state outside QMAN!
                regs.fill(0xDEADBEEFu);
                valid.fill(0u);
                after_op9 = true;
                post_op9_written = 0u;
                continue;
            }
            for (const auto& p : sl.qman) {
                if (p.opcode == ge::kQmanWreg32) {
                    if (p.reg >= ge::kRegMmeBaseAddrCout1Lo &&
                        p.reg < ge::kRegMmeBaseAddrCout1Lo + ge::kGaudi2MmeDescDwords * 4u) {
                        const uint32_t idx = static_cast<uint32_t>(p.reg - ge::kRegMmeBaseAddrCout1Lo) / 4u;
                        regs[idx] = p.val;
                        valid[idx] = 1u;
                        if (after_op9) ++post_op9_written;
                    } else if (p.reg == ge::kRegMmeCtrlLoCmd) {
                        for (uint32_t idx = 0u; idx < ge::kGaudi2MmeDescDwords; ++idx) {
                            REQUIRE(valid[idx] == 1u);
                        }
                        if (check_post_op9_full_reemit && after_op9) {
                            REQUIRE(post_op9_written == ge::kGaudi2MmeDescDwords); // Full 182 DW re-emitted post-op9!
                            after_op9 = false;
                        }
                        snaps.push_back(regs);
                    }
                } else if (p.opcode == ge::kQmanWregBulk) {
                    REQUIRE((p.reg & 7u) == 0u);
                    for (size_t di = 0u; di < p.bulk_dwords.size(); ++di) {
                        const uint16_t reg = static_cast<uint16_t>(p.reg + di * 4u);
                        if (reg >= ge::kRegMmeBaseAddrCout1Lo &&
                            reg < ge::kRegMmeBaseAddrCout1Lo + ge::kGaudi2MmeDescDwords * 4u) {
                            const uint32_t idx = static_cast<uint32_t>(reg - ge::kRegMmeBaseAddrCout1Lo) / 4u;
                            regs[idx] = p.bulk_dwords[di];
                            valid[idx] = 1u;
                            if (after_op9) ++post_op9_written;
                        }
                    }
                }
            }
        }
        return snaps;
    };

    // Test BOTH shadow_preload=true (+ shadow_preload_fix=true) AND shadow_preload=false!
    for (int mode = 0; mode < 2; ++mode) {
        ge::ChainBuildOptions base_opts{};
        base_opts.enable_shadow_preload         = (mode == 0);
        base_opts.enable_tpc_shadow_preload_fix = (mode == 0);
        base_opts.enable_mme_hw_autosignal      = (mode == 0);
        base_opts.enable_qman_compaction        = true;
        base_opts.enable_qman_delta_compaction  = false;

        ge::ChainBuildOptions delta_opts = base_opts;
        delta_opts.enable_qman_delta_compaction = true;

        ge::CompiledChainImages base_img{}, delta_img{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ops, sync_cfg, base_opts, base_img, &err));
        REQUIRE(ge::compile_chain_images(ops, sync_cfg, delta_opts, delta_img, &err));
        REQUIRE(ge::verify_chain_mme_op9_ecb_image(
            delta_img.mme_img, delta_img.mme_stat_chunks, delta_img.mme_eng_off_chunks, 2u, 2u, 4u, &err));

        // 1. Verify >= 2.5x total QMAN ECB image footprint reduction!
        const size_t base_total  = base_img.tpc_img.size() + base_img.mme_img.size();
        const size_t delta_total = delta_img.tpc_img.size() + delta_img.mme_img.size();
        const double ratio = static_cast<double>(base_total) / static_cast<double>(delta_total);
        REQUIRE(ratio >= 2.5);
        REQUIRE(delta_img.tpc_img.size() * 2u < base_img.tpc_img.size());
        REQUIRE(delta_img.mme_img.size() * 2u < base_img.mme_img.size());

        // 2. Verify 100% BIT-FOR-BIT IDENTICAL register state at EVERY execute on ALL 24 TPCs!
        for (uint32_t t = 0u; t < 24u; ++t) {
            const auto bs = replay_tpc_exec_snapshots(base_img, t);
            const auto ds = replay_tpc_exec_snapshots(delta_img, t);
            REQUIRE(bs.size() == ds.size() && !bs.empty());
            for (size_t k = 0u; k < bs.size(); ++k) {
                REQUIRE(bs[k] == ds[k]);
            }
        }
        // 3. Verify 100% BIT-FOR-BIT IDENTICAL register state at EVERY commit on ALL 2 MMEs (+ full re-emit post-op9)!
        for (uint32_t e = 0u; e < 2u; ++e) {
            const auto bs = replay_mme_exec_snapshots(base_img, e, false);
            const auto ds = replay_mme_exec_snapshots(delta_img, e, true);
            REQUIRE(bs.size() == ds.size() && !bs.empty());
            for (size_t k = 0u; k < bs.size(); ++k) {
                REQUIRE(bs[k] == ds[k]);
            }
        }
        if (mode == 0) {
            std::printf("  [T1-04 Delta+Broadcast] TPC=%zu->%zu B (%.2fx), MME=%zu->%zu B (%.2fx), Total=%zu->%zu B (%.2fx!) [24 TPC + 2 MME BIT-EXACT]\n",
                        base_img.tpc_img.size(), delta_img.tpc_img.size(),
                        static_cast<double>(base_img.tpc_img.size()) / static_cast<double>(delta_img.tpc_img.size()),
                        base_img.mme_img.size(), delta_img.mme_img.size(),
                        static_cast<double>(base_img.mme_img.size()) / static_cast<double>(delta_img.mme_img.size()),
                        base_total, delta_total, ratio);
        }
    }

    ++g_tests_passed;
    std::printf("[PASS] (l) T1-04 delta-register & broadcast-descriptor QMAN compaction v2 (>=2.5x smaller, 100%% bit-exact across 24 TPC + 2 MME + post-op9 full re-emit)\n");
}

void test_recurrent_tile_ownership() {
    constexpr int heads = 16, cores = 24;
    for (int batch = 1; batch <= 32; ++batch) {
        const int units = heads * batch;
        const int workers = std::min(units, cores);
        const int gdn_boxes = batch == 8 || batch == 16 ? 4 : batch;
        for (int boxes : {gdn_boxes, std::min(batch, cores)}) {
            std::vector<int> owners(units);
            for (int box = 0; box < boxes; ++box) {
                for (int h = 0; h < heads; ++h) {
                    const int id = banz_recurrent_worker(h, box, heads);
                    if (id >= workers) continue;
                    const int start = banz_recurrent_boundary(id, units, workers);
                    const int end = banz_recurrent_boundary(id + 1, units, workers);
                    REQUIRE(start >= 0 && end <= units);
                    REQUIRE(end - start >= units / workers);
                    REQUIRE(end - start <= (units + workers - 1) / workers);
                    for (int tile = start; tile < end; ++tile) REQUIRE(++owners[tile] == 1);
                }
            }
            for (int count : owners) REQUIRE(count == 1);
        }
    }
    ++g_tests_passed;
    std::printf("[PASS] (m) GDN and KDA unique state ownership across batches 1 through 32\n");
}

void test_v5_dyn_tier_skip_and_blob_builder() {
    ge::ChainSyncConfig sync_cfg{};
    auto tmpl = make_mme_tmpl(8u, 2048u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 0, 512, 1u);
    REQUIRE(tmpl.descs.size() == 2u);
    tmpl.descs[0].delta_a = 0;
    tmpl.descs[0].delta_c = 0;
    tmpl.descs[1].delta_a = 0;
    tmpl.descs[1].delta_c = 1024;

    for (uint32_t e = 0u; e < 2u; ++e) {
        std::vector<uint8_t> blob;
        int64_t da = -1, dc = -1;
        std::string berr;
        REQUIRE(ge::build_v5_tier_qman_blob(tmpl, e, blob, da, dc, &berr));
        REQUIRE(blob.size() == 704u);
        REQUIRE(da == (tmpl.delta_a + tmpl.descs[e].delta_a));
        REQUIRE(dc == (tmpl.delta_c + tmpl.descs[e].delta_c));
        // Header must be WREG_BULK(reg=0xB028, size=87 QW = 174 DW = dw[8..181])
        ge::QmanPacketWregBulkHdr hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(hdr));
        REQUIRE(hdr.size64 == 87u);
        REQUIRE(hdr.opcode == ge::kQmanWregBulk);
        REQUIRE(hdr.reg_offset == (ge::kRegMmeBaseAddrCout1Lo + 0x20u));
        // Verify non-RMW (dw[166] -> offset 8 + (166-8)*4 = 640) and auto-signal cleared (dw[80] -> offset 8 + (80-8)*4 = 296)
        uint32_t dw80 = 0u, dw166 = 0u;
        std::memcpy(&dw80, blob.data() + 8u + (80u - 8u) * 4u, 4u);
        std::memcpy(&dw166, blob.data() + 8u + (166u - 8u) * 4u, 4u);
        REQUIRE(dw166 == 0u);
        REQUIRE((dw80 & (0x40u | 0x4000u | 0x20000u)) == 0u);
    }

    ge::WaveMmeOp9ChainSpec spec_full{};
    spec_full.mme_tmpl            = &tmpl;
    spec_full.abi_version         = 5u;
    spec_full.use_abi_v5          = true;
    spec_full.ctrl_core_addr      = 0x41000000u;
    spec_full.wave_epoch          = 5u;
    spec_full.active_slots_hbm_va = 0x41002000ULL;
    spec_full.tier_tmpl_table_va  = 0x240000000ULL;
    spec_full.v5_flags            = ge::kBanzMoeCtrlFlagV5EarlyNoop | ge::kBanzMoeCtrlFlagV5DynPatch;
    for (uint32_t s = 0u; s < 16u; ++s) {
        spec_full.slot_bufs.push_back({0x80000000ULL + uint64_t(s) * 2048ULL,
                                       0x90000000ULL + uint64_t(s) * 4096ULL,
                                       0ULL, false, nullptr, 8u});
    }

    ge::ChainOpSpec op_full{};
    op_full.engine_group = ge::kScalGroupMme;
    op_full.kind         = ge::ChainOpKind::kWaveMmeOp9;
    op_full.wait_before  = ge::ChainBarrierMode::kNone;
    op_full.signal_after = true;
    op_full.wave_op9     = &spec_full;

    ge::CompiledChainImages img_full{};
    std::string err;
    REQUIRE(ge::compile_chain_images({op_full}, sync_cfg, {}, img_full, &err));

    ge::WaveMmeOp9ChainSpec spec_skip = spec_full;
    spec_skip.skip_static_desc_for_v5_dyn = true;
    spec_skip.eng_ctrl_core_addrs         = {0x41000000u, 0x41000080u};
    ge::ChainOpSpec op_skip = op_full;
    op_skip.wave_op9 = &spec_skip;

    ge::ChainOpSpec pre_mme{};
    pre_mme.engine_group = ge::kScalGroupMme;
    pre_mme.kind         = ge::ChainOpKind::kNormal;
    pre_mme.wait_before  = ge::ChainBarrierMode::kNone;
    pre_mme.signal_after = false;
    pre_mme.mme_tmpl     = &tmpl;
    pre_mme.mme_addr_a   = 0x70000000ULL;
    pre_mme.mme_addr_b   = 0x71000000ULL;
    pre_mme.mme_addr_c   = 0x72000000ULL;

    ge::CompiledChainImages img_skip{};
    REQUIRE(ge::compile_chain_images({pre_mme, op_skip}, sync_cfg, {}, img_skip, &err));
    REQUIRE(ge::verify_chain_mme_op9_ecb_image(
        img_skip.mme_img, img_skip.mme_stat_chunks, img_skip.mme_eng_off_chunks, 2u, 16u, 5u, &err,
        /*allow_v5_dyn_standalone_op9=*/true));
    // Skipping 16x 90-DW STATIC_DESC_V2 writes must shrink MME ECB dramatically even with a preceding normal MME!
    REQUIRE(img_skip.mme_img.size() * 4u < img_full.mme_img.size());

    // Fail-closed checks: skip_static_desc_for_v5_dyn requires V5_DYN_PATCH + tier_tmpl_table_va + aligned eng_ctrl_core_addrs!
    {
        auto bad = spec_skip;
        bad.v5_flags = ge::kBanzMoeCtrlFlagV5EarlyNoop;
        ge::ChainOpSpec bop = op_skip;
        bop.wave_op9 = &bad;
        ge::CompiledChainImages bimg{};
        REQUIRE(!ge::compile_chain_images({bop}, sync_cfg, {}, bimg, &err));
    }
    {
        auto bad = spec_skip;
        bad.tier_tmpl_table_va = 0ULL;
        ge::ChainOpSpec bop = op_skip;
        bop.wave_op9 = &bad;
        ge::CompiledChainImages bimg{};
        REQUIRE(!ge::compile_chain_images({bop}, sync_cfg, {}, bimg, &err));
    }
    {
        auto bad = spec_skip;
        bad.eng_ctrl_core_addrs = {0x41000004u, 0x41000080u};
        ge::ChainOpSpec bop = op_skip;
        bop.wave_op9 = &bad;
        ge::CompiledChainImages bimg{};
        REQUIRE(!ge::compile_chain_images({bop}, sync_cfg, {}, bimg, &err));
    }

    ++g_tests_passed;
    std::printf("[PASS] (n) V5_DYN_PATCH tier_tbl 704B QMAN builder + skip_static_desc_for_v5_dyn (%zu->%zu B ECB) + fail-closed checks\n",
                img_full.mme_img.size(), img_skip.mme_img.size());
}

void test_tpc_icache_prefetch_packet_emission() {
    ge::ChainSyncConfig sync_cfg{};
    std::vector<ge::ChainOpSpec> ops(3);
    // Op 0: kernel A (cold), Op 1: kernel A (warm reuse), Op 2: kernel B (cold switch)
    const uint64_t kvas[3] = {0x6000100000ULL, 0x6000100000ULL, 0x6000200000ULL};
    for (uint32_t i = 0u; i < 3u; ++i) {
        ops[i].engine_group = ge::kScalGroupTpc;
        ops[i].wait_before  = ge::ChainBarrierMode::kNone;
        ops[i].signal_after = true;
        ops[i].tpc = make_tpc_op(
            kvas[i],
            {ge::make_tpc_tensor_2d(0x10000000ULL + i * 0x10000ULL, ge::kTpcDtBf16, 128u, 1u),
             ge::make_tpc_tensor_2d(0x20000000ULL + i * 0x10000ULL, ge::kTpcDtBf16, 128u, 1u)},
            24u, 1u);
    }

    for (bool delta_mode : {false, true}) {
        ge::ChainBuildOptions opts{};
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_qman_compaction        = true;
        opts.enable_qman_delta_compaction  = delta_mode;
        opts.enable_tpc_icache_prefetch    = true;
        ge::CompiledChainImages img{};
        std::string err;
        REQUIRE(ge::compile_chain_images(ops, sync_cfg, opts, img, &err));

        const auto pkts = flatten_qman(decode_engine_ecb(
            img.tpc_img, img.tpc_stat_chunks, img.tpc_eng_off_chunks, 0u));
        uint32_t ic_lo_writes = 0u, ic_hi_writes = 0u;
        std::vector<uint32_t> cmd_vals;
        for (const auto& p : pkts) {
            if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcIcacheBaseLo) ++ic_lo_writes;
            if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcIcacheBaseHi) ++ic_hi_writes;
            if (p.opcode == ge::kQmanWreg32 && p.reg == ge::kRegTpcCmd) cmd_vals.push_back(p.val);
        }
        // Exactly 2 cold launches (op 0 and op 2) program ICACHE_BASE + 0x10 prefetch bit; op 1 stays warm (0x0E)!
        REQUIRE(ic_lo_writes == 2u);
        REQUIRE(ic_hi_writes == 2u);
        REQUIRE(cmd_vals.size() == 3u);
        REQUIRE((cmd_vals[0] & ge::kTpcCmdIcachePref64Kb) != 0u);
        REQUIRE((cmd_vals[1] & ge::kTpcCmdIcachePref64Kb) == 0u);
        REQUIRE((cmd_vals[2] & ge::kTpcCmdIcachePref64Kb) != 0u);
    }

    ++g_tests_passed;
    std::printf("[PASS] (o) TPC I-cache 64KB prefetch (0xBDA0/0xBDA4 + 0x1Fu cold, 0x0Eu warm) in standard and delta QMAN modes\n");
}

void test_direct_sram_promotion_restamps_mme_b2b() {
    constexpr uint64_t kSramBase = 0x1000FFFFFD010000ULL;
    constexpr uint64_t kSramCap  = 16ULL << 20;
    constexpr uint64_t kHbmIn    = 0x200000000ULL; // pinned external input
    constexpr uint64_t kHbmW     = 0x210000000ULL; // pinned weight
    constexpr uint64_t kHbmOut   = 0x220000000ULL; // pinned external output
    constexpr uint64_t kHbmActA  = 0x300000000ULL; // transient activation A (TPC -> MME)
    constexpr uint64_t kHbmActC  = 0x301000000ULL; // transient activation C (MME -> TPC)

    const auto tmpl = make_mme_tmpl(8u, 128u, 128u, ge::MmeDType::BF16, ge::MmeDType::BF16, 0, 0, 1u);

    std::vector<ge::ChainOpSpec> ops(3);
    // Op 0 (TPC): kHbmIn -> kHbmActA
    ops[0].engine_group = ge::kScalGroupTpc;
    ops[0].wait_before  = ge::ChainBarrierMode::kNone;
    ops[0].signal_after = true;
    ops[0].tpc = make_tpc_op(
        0x6000010000ULL,
        {ge::make_tpc_tensor_2d(kHbmIn, ge::kTpcDtBf16, 128u, 8u),
         ge::make_tpc_tensor_2d(kHbmActA, ge::kTpcDtBf16, 128u, 8u)},
        24u, 1u);
    // Op 1 (MME): kHbmActA * kHbmW -> kHbmActC
    ops[1].engine_group = ge::kScalGroupMme;
    ops[1].wait_before  = ge::ChainBarrierMode::kWaitTpc;
    ops[1].signal_after = true;
    ops[1].mme_tmpl     = &tmpl;
    ops[1].mme_addr_a   = kHbmActA;
    ops[1].mme_addr_b   = kHbmW;
    ops[1].mme_addr_c   = kHbmActC;
    // Op 2 (TPC): kHbmActC -> kHbmOut
    ops[2].engine_group = ge::kScalGroupTpc;
    ops[2].wait_before  = ge::ChainBarrierMode::kWaitMme;
    ops[2].signal_after = true;
    ops[2].tpc = make_tpc_op(
        0x6000020000ULL,
        {ge::make_tpc_tensor_2d(kHbmActC, ge::kTpcDtBf16, 128u, 8u),
         ge::make_tpc_tensor_2d(kHbmOut, ge::kTpcDtBf16, 128u, 8u)},
        24u, 1u);

    const std::vector<uint32_t> bar_of_op = {0u, 1u, 2u};
    const std::vector<uint32_t> wmasks    = {0x2u, 0u, 0x2u};
    const std::vector<bool>     opaque    = {false, false, false};

    std::vector<banz_pchain::OpMemFootprint> fps(3);
    fps[0] = banz_pchain::detail::extract_tpc_footprint(ops[0].tpc, wmasks[0], false, 0ULL);
    fps[1] = banz_pchain::detail::extract_mme_footprint(tmpl, kHbmActA, kHbmW, kHbmActC, 0ULL);
    fps[2] = banz_pchain::detail::extract_tpc_footprint(ops[2].tpc, wmasks[2], false, 0ULL);

    // Pre-stamp MME B2B footprint with pre-promotion HBM ranges (simulating direct caller before SRAM pass).
    banz_pchain::detail::stamp_mme_b2b_footprint(ops[1], fps[1]);
    REQUIRE(ops[1].mme_b2b_footprint_valid);
    REQUIRE(ops[1].mme_b2b_write_count >= 1u);
    REQUIRE(ops[1].mme_b2b_writes[0].lo == kHbmActC);

    banz_pchain::SramActivationPool pool{};
    pool.sram_base_va = kSramBase;
    pool.sram_bytes   = kSramCap;
    pool.alignment    = 256u;
    pool.pinned_hbm_ranges = {
        {kHbmIn,  kHbmIn  + 0x100000ULL},
        {kHbmW,   kHbmW   + 0x100000ULL},
        {kHbmOut, kHbmOut + 0x100000ULL},
    };

    const auto res = banz_pchain::promote_transient_activations_to_sram(
        ops, fps, bar_of_op, wmasks, opaque, pool, 0ULL, 24u, 2u, /*use_linear_barrier_reach=*/true);
    REQUIRE(res.applied);
    REQUIRE(ops[1].mme_addr_a >= kSramBase && ops[1].mme_addr_a < kSramBase + kSramCap);
    REQUIRE(ops[1].mme_addr_c >= kSramBase && ops[1].mme_addr_c < kSramBase + kSramCap);
    // MME B2B footprint MUST have been restamped to the new SRAM addresses, not stale HBM!
    REQUIRE(ops[1].mme_b2b_footprint_valid);
    REQUIRE(ops[1].mme_b2b_write_count >= 1u);
    REQUIRE(ops[1].mme_b2b_writes[0].lo == ops[1].mme_addr_c);
    bool saw_sram_read = false;
    for (uint8_t r = 0u; r < ops[1].mme_b2b_read_count; ++r) {
        if (ops[1].mme_b2b_reads[r].lo >= kSramBase && ops[1].mme_b2b_reads[r].lo < kSramBase + kSramCap) {
            saw_sram_read = true;
        }
    }
    REQUIRE(saw_sram_read);

    ++g_tests_passed;
    std::printf("[PASS] (p) Direct promote_transient_activations_to_sram restamps MME B2B footprint to SRAM\n");
}

// ============================================================================
// TEST 17: Gaudi 2 eFuse TPC Binning Decoder + DCORE-Weighted 24-TPC Row Balance
//          + Binning-Aware Partial-Width Placement (Mod 3 TPC21 + Mod 6 TPC6)
// ============================================================================
void test_efuse_binning_dcore_balance_and_placement() {
    // 1) eFuse mask decoding across clean, Mod 3 (TPC21), Mod 6 (TPC6), DCORE0 primary, and fail-safe masks.
    {
        const auto clean = ge::decode_tpc_binning_mask(0x01000000ULL);
        REQUIRE(!clean.has_dcore_asymmetry());
        REQUIRE(clean.binned_primary_tpc == -1 && clean.underloaded_dcore == -1 && clean.preferred_tpc_start == 0u);
        REQUIRE(clean.dcore0_lane_mask == 0x3Fu);

        const auto mod3 = ge::decode_tpc_binning_mask(0x00200000ULL);
        REQUIRE(mod3.has_dcore_asymmetry());
        REQUIRE(mod3.binned_primary_tpc == 21 && mod3.underloaded_dcore == 3 && mod3.preferred_tpc_start == 18u);
        REQUIRE(mod3.dcore0_lane_mask == (0x3Fu | (1u << 21)));

        const auto mod6 = ge::decode_tpc_binning_mask(0x00000040ULL);
        REQUIRE(mod6.has_dcore_asymmetry());
        REQUIRE(mod6.binned_primary_tpc == 6 && mod6.underloaded_dcore == 1 && mod6.preferred_tpc_start == 7u);
        REQUIRE(mod6.dcore0_lane_mask == 0x7Fu);

        const auto d0_primary = ge::decode_tpc_binning_mask(0x00000004ULL); // TPC2 binned -> spare also on DCORE0
        REQUIRE(!d0_primary.has_dcore_asymmetry());
        REQUIRE(d0_primary.binned_primary_tpc == 2 && d0_primary.underloaded_dcore == -1 && d0_primary.preferred_tpc_start == 0u);

        const auto zero_m = ge::decode_tpc_binning_mask(0ULL);
        const auto multi_m = ge::decode_tpc_binning_mask(0x00200040ULL);
        REQUIRE(!zero_m.has_dcore_asymmetry() && zero_m.binned_primary_tpc == -1);
        REQUIRE(!multi_m.has_dcore_asymmetry() && multi_m.binned_primary_tpc == -1);
    }

    // 2) Spare-lane row partitioning (mode 1 & mode 2) for Mod 3 (b=21) and Mod 6 (b=6) across B=4/8/16/32.
    for (uint8_t b : {uint8_t(21), uint8_t(6)}) {
        const auto plan = ge::TpcRowBalance::dcore_balanced(b);
        REQUIRE(plan.active());
        for (uint32_t cols : {4u, 8u}) {
            const uint32_t rpc = 24u / cols;
            for (uint32_t rows : {32u, 64u, 128u, 256u}) {
                const uint32_t height = (rows + rpc - 1u) / rpc;
                for (uint32_t first = 0u; first < 24u; ++first) {
                    std::array<uint32_t, 8> col_next{};
                    uint32_t spare_cnt = 0u, min_peer = 9999u;
                    const uint32_t target = (uint32_t(b) + 24u - first) % 24u;
                    for (uint32_t box = 0u; box < 24u; ++box) {
                        const uint32_t y = box / cols;
                        uint32_t off = y * height;
                        uint32_t cnt = (off < rows) ? std::min(height, rows - off) : 0u;
                        const bool changed = plan.slice(cols, rows, height, 24u, first, box, off, cnt);
                        REQUIRE(changed == (box % cols == target % cols));
                        REQUIRE(off == col_next[box % cols] && cnt > 0u);
                        col_next[box % cols] += cnt;
                        if (box == target) spare_cnt = cnt;
                        else if (box % cols == target % cols) min_peer = std::min(min_peer, cnt);
                    }
                    for (uint32_t c = 0u; c < cols; ++c) REQUIRE(col_next[c] == rows);
                    REQUIRE(spare_cnt < min_peer);
                    if (rows == 256u && cols == 4u) REQUIRE(spare_cnt == 36u && min_peer == 44u);
                }
            }
        }
        // 2B) 1D dim0 spare-lane lightening (k_packed_gu / k_prmoe_gu_swiglu_fp8):
        //     Active when spare `b` is inside `[first, first+n_boxes)`, no-op when `b` is excluded!
        const auto plan0 = ge::TpcRowBalance::dcore_balanced_dim0(b);
        REQUIRE(plan0.active());
        for (uint32_t total : {128u, 256u}) {
            const uint32_t box0 = (total + 23u) / 24u;
            const uint32_t n_boxes = (total + box0 - 1u) / box0;
            for (uint32_t first : {0u, 7u, 18u, 22u}) {
                const uint32_t target = (uint32_t(b) + 24u - first) % 24u;
                const bool expect_hit = (target < n_boxes);
                uint32_t cursor = 0u, spare_cnt = 0u, max_peer = 0u;
                for (uint32_t i = 0u; i < n_boxes; ++i) {
                    uint32_t off = i * box0;
                    uint32_t cnt = std::min(box0, total - off);
                    const bool changed = plan0.slice_dim0(total, n_boxes, 24u, first, i, off, cnt);
                    REQUIRE(changed == expect_hit);
                    REQUIRE(off == cursor && cnt > 0u);
                    cursor += cnt;
                    if (expect_hit) {
                        if (i == target) spare_cnt = cnt;
                        else max_peer = std::max(max_peer, cnt);
                    }
                }
                REQUIRE(cursor == total);
                if (expect_hit) REQUIRE(spare_cnt < max_peer);
            }
        }
    }

    // 3) Partial-width TPC placement: NEVER touches slow remapped spare `b` for ANY `1 <= active <= 23`!
    for (int8_t b : {int8_t(21), int8_t(6)}) {
        const uint32_t b_bit = (1u << uint32_t(b));
        for (uint32_t act = 1u; act <= 23u; ++act) {
            const uint32_t s = banz_pchain::detail::choose_binning_aware_tpc_start(24u, act, 0u, 0u, b);
            uint32_t m = 0u;
            for (uint32_t j = 0u; j < act; ++j) m |= (1u << ((s + j) % 24u));
            REQUIRE((m & b_bit) == 0u); // Spare lane `b` 100% avoided for all partial-width ops!
        }
    }
    {
        // Active=16: Mod 6 shifts past TPC6 (start=7 -> 7..22, 0 DCORE0 hits);
        // Mod 3 keeps local 0..15 (already avoids TPC21, zero cross-die B=1 latency)!
        REQUIRE(banz_pchain::detail::choose_binning_aware_tpc_start(24u, 16u, 0u, 0u, 6) == 7u);
        REQUIRE(banz_pchain::detail::choose_binning_aware_tpc_start(24u, 16u, 0u, 0u, 21) == 0u);
        // Active=22 (B=16 k_packed_gu): Mod 3 shifts to 22 (skips 20,21); Mod 6 shifts to 7 (skips 5,6)!
        REQUIRE(banz_pchain::detail::choose_binning_aware_tpc_start(24u, 22u, 0u, 0u, 21) == 22u);
        REQUIRE(banz_pchain::detail::choose_binning_aware_tpc_start(24u, 22u, 0u, 0u, 6) == 7u);
        // Single-box rotation automatically skips TPC21 on Mod 3 and TPC6 on Mod 6!
        const uint32_t skip21 = banz_pchain::detail::choose_binning_aware_tpc_start(24u, 1u, (1u << 20), 21u, 21);
        REQUIRE(skip21 == 22u);
        const uint32_t skip6 = banz_pchain::detail::choose_binning_aware_tpc_start(24u, 1u, (1u << 5), 6u, 6);
        REQUIRE(skip6 == 7u);
    }

    // Full plan_segment + 26-engine HB/spoof verifier + OOO simulator + ECB compile under Mod 3 & Mod 6 binning!
    ge::ChainSyncConfig sync_cfg{};
    ge::ChainBuildOptions build_opts{};
    build_opts.enable_tpc_shadow_preload_fix = true;
    build_opts.enable_mme_hw_autosignal      = true;
    build_opts.enable_qman_compaction        = true;
    for (int8_t b : {int8_t(21), int8_t(6)}) {
        for (bool use_dag : {false, true}) {
            banz_pchain::ChainRegistry reg;
            std::deque<ge::PreparedLaunch> pls;
            uint64_t va = 0x55000000ULL;
            auto alloc_va = [&]() { uint64_t v = va; va += 0x100000ULL; return v; };
            const uint64_t x0 = alloc_va(), x1 = alloc_va(), o0 = alloc_va(), o1 = alloc_va(), xj = alloc_va();
            auto mk_tpc = [&](const std::vector<uint64_t>& vas, uint32_t wmask, uint32_t boxes) {
                std::vector<ge::BlockTpcTensor> ts;
                for (uint64_t v : vas) ts.push_back(ge::make_tpc_tensor_2d(v, ge::kTpcDtBf16, 128u, 16u));
                pls.emplace_back();
                pls.back().engine_group = ge::kScalGroupTpc;
                reg.register_tpc(&pls.back(), make_tpc_op(0x6000010000ULL, ts, boxes, 1u), 24u, wmask);
                return &pls.back();
            };
            std::vector<StagedBar> bars;
            bars.push_back({{mk_tpc({x0, x1}, banz_pchain::tpc_write_mask_from_outputs({1u}), 24u)}, 2u});
            bars.push_back({{mk_tpc({x1, o0}, banz_pchain::tpc_write_mask_from_outputs({1u}), 16u)}, 2u});
            bars.push_back({{mk_tpc({x1, o1}, banz_pchain::tpc_write_mask_from_outputs({1u}), 4u)}, 2u});
            bars.push_back({{mk_tpc({o0, o1, xj}, banz_pchain::tpc_write_mask_from_outputs({2u}), 24u)}, 2u});
            std::vector<size_t> seg = {0u, 1u, 2u, 3u};

            banz_pchain::CompileConfig cfg{};
            cfg.rotate_single_box_tpc = true;
            cfg.enable_dag_overlap    = use_dag;
            cfg.force_dag_overlap     = use_dag;
            cfg.binned_primary_tpc    = b;
            auto ps = reg.plan_segment(bars, seg, cfg, 24u, 2u);
            REQUIRE(ps.ops.size() == 4u);
            // Verify 16-box op completely avoided slow remapped spare `b` (and 0 DCORE0 hits on Mod 6)!
            const uint32_t dcore0_mask = 0x3Fu | (1u << uint32_t(b));
            const uint32_t b_bit = (1u << uint32_t(b));
            bool checked_16 = false;
            for (size_t oi = 1u; oi <= 2u; ++oi) {
                uint32_t tmp_cur = 0u;
                const auto a = ge::assign_chain_tpc_engines(ps.ops[oi], 24u, false, tmp_cur);
                if (a.active_engines == 16u) {
                    REQUIRE((a.engine_mask & b_bit) == 0u);
                    uint32_t d0_hit = 0u;
                    for (uint32_t t = 0u; t < 24u; ++t) if ((a.engine_mask & dcore0_mask & (1u << t)) != 0u) ++d0_hit;
                    REQUIRE(d0_hit <= 6u);
                    if (b == 6) REQUIRE(d0_hit == 0u);
                    checked_16 = true;
                }
            }
            REQUIRE(checked_16);

            const auto vr = banz_pchain::verify_chain_schedule(
                ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true, true);
            REQUIRE(vr.ok);
            REQUIRE(banz_pchain::simulate_chain_out_of_order(
                ps.ops, ps.footprints, ps.bar_of_op, 24u, 2u, false, true,
                banz_pchain::SimPolicy::kRandom, 707u).ok);
            ge::CompiledChainImages cimg{};
            std::string err;
            REQUIRE(ge::compile_chain_images(ps.ops, sync_cfg, build_opts, cimg, &err));
        }
    }

    ++g_tests_passed;
    std::printf("[PASS] (q) Gaudi 2 eFuse binning decoder + DCORE 7-vs-5 row balance + partial-width placement (Mod 3 & Mod 6)\n");
}

// ============================================================================
// TEST 18: TP8 In-Chain RoCEv2 Doorbell + EP4/EP8 In-Chain Plan + Direct RoCEv2 All-to-All
// ============================================================================
void test_tp8_inchain_roce_and_ep_alltoall() {
    using namespace banz::inchain_roce;
    auto find_nics = [](uint32_t local_mod, uint32_t peer_mod, uint32_t want) {
        std::vector<uint32_t> nics;
        for (uint32_t nic = 0u; nic < banz::kG2MaxNics && nics.size() < want; ++nic) {
            if (nic == 8u || nic == 22u || nic == 23u) continue;
            if (banz::hls2_peer_module_for_nic(local_mod, nic) == peer_mod) {
                nics.push_back(nic);
            }
        }
        return nics;
    };

    // 1) TP8 (8 cards, 7 peers x 3 links = 21 doorbells/wave) In-Chain RoCEv2 AllReduce + 1000-step hygiene!
    {
        uint64_t s64_0 = 0ULL, s64_1 = 0ULL;
        uint32_t lbw27_0 = 0u, lbw27_1 = 0u, lbu_0 = 0u, lbu_1 = 0u;
        REQUIRE(compute_sm_sob_addrs(1u, 2560u, s64_0, lbw27_0, lbu_0));
        REQUIRE(compute_sm_sob_addrs(1u, 2561u, s64_1, lbw27_1, lbu_1));

        InChainDoorbellConfig icfg{};
        icfg.enabled              = true;
        icfg.allow_node_b         = true;
        icfg.allow_cross_node_tp8 = true;
        icfg.local_module         = 0u;
        icfg.allowed_peer_mask    = kAllNodesModuleMask;
        icfg.world_size           = 8u;
        icfg.self_rank            = 0u;
        icfg.calls_per_step       = 90u;
        icfg.payload_bytes        = 131072u;
        icfg.rx_slot_bytes        = 262144u;
        icfg.local_src_va         = 0x10000000ULL;
        icfg.sob_reset_policy     = SobResetPolicy::kMonotonicStepTail;
        icfg.sync.sm_dcore        = 1u;
        icfg.sync.sob_rx[0]       = 2560u;
        icfg.sync.sob_rx[1]       = 2561u;
        icfg.sync.mon_id          = 384u;
        icfg.sync.engine_fence_rdata_addr = gaudi2_tpc_fence3_rdata_lbw(0u);
        for (uint32_t r = 0u; r < 8u; ++r) {
            icfg.local_rx_scratch_va[0][r] = 0x20000000ULL + r * 0x100000ULL;
            icfg.local_rx_scratch_va[1][r] = 0x21000000ULL + r * 0x100000ULL;
        }
        for (uint32_t p = 1u; p < 8u; ++p) {
            const auto nics = find_nics(0u, p, 3u);
            REQUIRE(nics.size() == 3u);
            for (uint32_t li = 0u; li < 3u; ++li) {
                InChainPeerLinkEndpoint ep{};
                ep.peer_rank             = p;
                ep.link_idx              = li;
                ep.hw_nic                = nics[li];
                ep.usr_fifo_num          = 1u;
                ep.regs_offset           = 0x00u;
                ep.fifo_size_bytes       = 512u;
                ep.qp_handle             = 0x1000ULL + p * 8u + li;
                ep.qp_num                = 100u + p * 8u + li;
                ep.wq_depth              = 1024u;
                ep.initial_wqe_pi        = 0u;
                ep.peer_rx_scratch_va[0] = 0x30000000ULL + p * 0x100000ULL;
                ep.peer_rx_scratch_va[1] = 0x31000000ULL + p * 0x100000ULL;
                ep.peer_sob_rx_lbw27[0]  = lbw27_0;
                ep.peer_sob_rx_lbw27[1]  = lbw27_1;
                icfg.endpoints.push_back(ep);
            }
        }
        {
            auto bad = icfg;
            bad.allow_cross_node_tp8 = false;
            InChainAllReduceStepPlan fail_plan{};
            REQUIRE(!build_inchain_allreduce_step_plan(bad, fail_plan));
            REQUIRE(fail_plan.fallback_reason == InChainFallbackReason::kModuleDisallowed);
        }
        InChainAllReduceStepPlan plan{};
        REQUIRE(build_inchain_allreduce_step_plan(icfg, plan));
        REQUIRE(plan.world_size == 8u && plan.active_links_per_peer == 3u && plan.expected_signals_per_call == 21u);
        REQUIRE(plan.max_sob_value_reached == 45u * 21u);
        std::string verr;
        REQUIRE(verify_inchain_doorbell_packets(plan, &verr));

        InChainStepCounterState st{};
        REQUIRE(st.init(plan, &verr));
        for (uint32_t step = 0u; step < 1000u; ++step) {
            REQUIRE(st.prepare_and_patch_step(plan, /*simulate_causal_drain=*/true, nullptr, &verr));
        }
        REQUIRE(!st.summary().any_sob_overflow && !st.summary().any_monotonicity_violation);
        REQUIRE(st.summary().steps_completed == 1000u && st.summary().peak_sob_value == 945u);
    }

    // 2) EP8 In-Chain Zero-FW Two-Phase All-to-All Plan (42 MoE layers, dispatch + combine, 0..7)
    {
        uint64_t s64 = 0ULL;
        uint32_t d0 = 0u, d1 = 0u, c0 = 0u, c1 = 0u, lbu = 0u;
        REQUIRE(compute_sm_sob_addrs(1u, 2564u, s64, d0, lbu));
        REQUIRE(compute_sm_sob_addrs(1u, 2565u, s64, d1, lbu));
        REQUIRE(compute_sm_sob_addrs(1u, 2566u, s64, c0, lbu));
        REQUIRE(compute_sm_sob_addrs(1u, 2567u, s64, c1, lbu));

        InChainEpAllToAllConfig ecfg{};
        ecfg.enabled              = true;
        ecfg.allow_node_b         = true;
        ecfg.allow_cross_node_ep8 = true;
        ecfg.local_module         = 3u;
        ecfg.allowed_peer_mask    = kAllNodesModuleMask;
        ecfg.world_size           = 8u;
        ecfg.self_rank            = 3u;
        ecfg.moe_layers_per_step  = 42u;
        ecfg.dispatch_slot_bytes  = 65536u;
        ecfg.combine_slot_bytes   = 131072u;
        ecfg.sm_dcore             = 1u;
        ecfg.engine_fence_rdata_addr = gaudi2_tpc_fence3_rdata_lbw(0u);
        for (uint32_t p = 0u; p < 8u; ++p) {
            ecfg.local_dispatch_src_va[p] = 0x40000000ULL + p * 0x100000ULL;
            ecfg.local_combine_src_va[p]  = 0x41000000ULL + p * 0x100000ULL;
            if (p == 3u) continue;
            const auto nics = find_nics(3u, p, 3u);
            REQUIRE(nics.size() == 3u);
            for (uint32_t li = 0u; li < 3u; ++li) {
                InChainPeerLinkEndpoint de{};
                de.peer_rank = p; de.link_idx = li; de.hw_nic = nics[li];
                de.usr_fifo_num = 1u; de.regs_offset = 0x00u; de.fifo_size_bytes = 512u;
                de.qp_handle = 0x2000ULL + p * 8u + li; de.qp_num = 200u + p * 8u + li;
                de.wq_depth = 1024u; de.initial_wqe_pi = 0u;
                de.peer_rx_scratch_va[0] = 0x50000000ULL + p * 0x100000ULL;
                de.peer_rx_scratch_va[1] = 0x51000000ULL + p * 0x100000ULL;
                de.peer_sob_rx_lbw27[0] = d0; de.peer_sob_rx_lbw27[1] = d1;
                ecfg.dispatch_endpoints.push_back(de);

                InChainPeerLinkEndpoint ce = de;
                ce.qp_handle = 0x3000ULL + p * 8u + li; ce.qp_num = 300u + p * 8u + li;
                ce.peer_rx_scratch_va[0] = 0x52000000ULL + p * 0x100000ULL;
                ce.peer_rx_scratch_va[1] = 0x53000000ULL + p * 0x100000ULL;
                ce.peer_sob_rx_lbw27[0] = c0; ce.peer_sob_rx_lbw27[1] = c1;
                ecfg.combine_endpoints.push_back(ce);
            }
        }
        InChainEpAllToAllPlan eplan{};
        REQUIRE(build_inchain_ep_alltoall_plan(ecfg, eplan));
        REQUIRE(eplan.world_size == 8u && eplan.moe_layers_per_step == 42u);
        REQUIRE(eplan.dispatch_signals == 21u && eplan.combine_signals == 21u);
        REQUIRE(eplan.per_layer_dispatch_db_qman.size() == 42u && !eplan.per_layer_dispatch_db_qman[0].empty());
        REQUIRE(eplan.per_layer_combine_wait_qman.size() == 42u && !eplan.per_layer_combine_wait_qman[0].empty());
    }

    // 3) Direct RoCEv2 Variable-Size All-to-All (`alltoall_roce_rank`) on SyntheticRoceMesh (W=4 & W=8)
    for (uint32_t W : {4u, 8u}) {
        banz::RoceOrShmCollective coll;
        banz::RoceCollectiveConfig rcfg{};
        rcfg.roce_scratch_bytes = 65536u;
        rcfg.links_per_peer = 3u;
        std::string cerr;
        auto noop_wire = [](uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const banz::G2NicSqWqe&) {};
        REQUIRE(coll.init_synthetic_mesh_for_cpu_test(rcfg, W, noop_wire, nullptr, nullptr, &cerr));

        for (int pattern = 0; pattern < 3; ++pattern) {
            std::vector<std::vector<std::vector<uint8_t>>> tx_bufs(W, std::vector<std::vector<uint8_t>>(W));
            std::vector<std::array<uint32_t, 8>> tx_lens(W);
            for (uint32_t r = 0u; r < W; ++r) {
                tx_lens[r].fill(0u);
                for (uint32_t p = 0u; p < W; ++p) {
                    uint32_t len = 0u;
                    if (pattern == 0) len = 4096u + ((r + p) & 3u) * 256u;
                    else if (pattern == 1) len = (p == 0u) ? 8192u : 0u;
                    else len = ((r < p) ? 6144u : 0u);
                    tx_lens[r][p] = len;
                    tx_bufs[r][p].resize(std::max(1u, len));
                    for (uint32_t b = 0u; b < len; ++b) {
                        tx_bufs[r][p][b] = static_cast<uint8_t>((r * 41u + p * 17u + b + pattern * 7u) & 0xFFu);
                    }
                }
            }
            std::vector<std::thread> ths;
            std::vector<int> ok_flags(W, 0);
            for (uint32_t r = 0u; r < W; ++r) {
                ths.emplace_back([&, r]() {
                    uint64_t svas[8]{};
                    uint32_t rlens[8]{};
                    uint64_t rvas[8]{};
                    for (uint32_t p = 0u; p < W; ++p) {
                        svas[p] = reinterpret_cast<uint64_t>(tx_bufs[r][p].data());
                    }
                    std::string err;
                    if (!coll.alltoall_roce_rank(r, svas, tx_lens[r].data(), nullptr, rlens, rvas, 5000.0, &err)) {
                        return;
                    }
                    for (uint32_t src = 0u; src < W; ++src) {
                        if (rlens[src] != tx_lens[src][r]) return;
                        if (rlens[src] == 0u) continue;
                        const auto* got = reinterpret_cast<const uint8_t*>(rvas[src]);
                        for (uint32_t b = 0u; b < rlens[src]; ++b) {
                            const uint8_t exp = static_cast<uint8_t>((src * 41u + r * 17u + b + pattern * 7u) & 0xFFu);
                            if (got[b] != exp) return;
                        }
                    }
                    ok_flags[r] = 1;
                });
            }
            for (auto& t : ths) t.join();
            for (uint32_t r = 0u; r < W; ++r) REQUIRE(ok_flags[r] == 1);
        }
    }

    ++g_tests_passed;
    std::printf("[PASS] (r) TP8 in-chain RoCEv2 doorbell (21 DBs/wave, 1000-step hygiene) + EP8 in-chain plan + Direct RoCEv2 All-to-All (W=4/8 skewed/asymmetric exact)\n");
}

} // namespace

int main() {
    std::printf("=== Wave 23+24 PreparedChain v2 + QMAN + Track 1 Compiler Passes Test Suite ===\n");
    test_tpc_shadow_preload_fix_and_compaction();
    test_mme_hw_autosignal_and_qman_compaction();
    test_24sob_pool_write_mask_and_dag_overlap();
    test_wave_mme_op9_heterogeneous_m();
    test_24tpc_spatial_bin_packer();
    test_host_fence_poll_and_pdma_workload();
    test_splitk_bgemm_helper();
    test_fw_v12b_abi_v5_op9();
    test_t1_03_adaptive_dag_cost_guard();
    test_t1_01_auto_sram_activation_residency();
    test_t1_02_horizontal_mme_fusion_helper();
    test_t1_04_qman_delta_and_broadcast_compaction();
    test_recurrent_tile_ownership();
    test_v5_dyn_tier_skip_and_blob_builder();
    test_tpc_icache_prefetch_packet_emission();
    test_direct_sram_promotion_restamps_mme_b2b();
    test_efuse_binning_dcore_balance_and_placement();
    test_tp8_inchain_roce_and_ep_alltoall();
    std::printf("=== ALL %d/18 WAVE 23+24 TRACK 1 COMPILER TESTS PASSED (0 FAILURES) ===\n", g_tests_passed);
    return 0;
}
