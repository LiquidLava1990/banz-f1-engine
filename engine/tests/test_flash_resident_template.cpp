// SPDX-License-Identifier: Apache-2.0
// CPU-only unit test & 64K/128K host-CPU benchmark for Fable Wave 2 #14:
// Resident Reusable FlashAttention Template (`tools/banz_mme_prefill_flash_dispatch.hpp`).
//
// Verifies with ZERO GPU access (`ACCEL_CNT=0`):
//   1. Exact parity of O(1) `count_active_tiles` vs naive inner loop (10,000+ cases).
//   2. Canonical radix tile decomposition (`{64,32,16,8,4,3,2,1}`), default opt-in safety
//      (`use_resident_template == false`), and `ResidentTemplateKey` hashing/equality.
//   3. Byte-for-byte (`memcmp == 0`) parity between patched resident multi-chunk TPC Static
//      ECB images and freshly built reference images across 24-TPC full & 23-TPC binned cards,
//      `kStageQ`, `kEmptyTile`, `kKvLoop(n=1,2,3,4,8,16,32)`, Qwen4 GQA (`D=256, shared_kv=false`),
//      GLM-5.3 absorbed MLA (`D=512, shared_kv=true`), BF16, BF16+sm1p single-pass softmax, FP8,
//      strided BF16 KV, linear/paged INT4 (LIN & SWZ), `head_major`, `write_ml`, `causal`,
//      `window_size`, dirty-skip optimization, zero-byte repeat replay, MME SRAM invariance,
//      and fail-closed scanner rejection on corrupted images.
//   4. 4 KiB page-aligned host shadow buffer, memoized `pick_tile_cached` parity, and
//      fail-closed `execute_sync` on unopened card.
//   5. Realistic host CPU timing benchmark for full Qwen4-35B-A3B 64K prefill
//      (64 chunks x 10 QSA layers = 640 calls, `chunk=1024, bq=128, bk=2048`): BEFORE
//      (full per-call ChainOpSpec + 24-TPC Static ECB build) vs AFTER (resident template
//      engine-major dirty-skip patching + memoized tile picking).

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz_mme_prefill_flash_dispatch.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_passed = 0;

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s) failed\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

uint64_t xorshift64(uint64_t& s) noexcept {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

// Reference copy of the exact multi-chunk TPC Static ECB generator in
// `DirectScalCard::prepare_chain` (`engine/src/hw_direct_scal.cpp:2511-2857`),
// pure CPU with zero SCAL/driver access so we test `scan_tpc_chain_patch_table` and
// `patch_tpc_chain_in_place` byte-for-byte against the real hardware packet layout.
struct MockTpcEcbImage {
    std::vector<uint8_t> bytes;
    uint16_t             stat_chunks    = 0u;
    uint16_t             eng_off_chunks = 0u;
    bool                 single_static  = false;
};

void append_wreg32(std::vector<uint8_t>& s, uint16_t reg_off, uint32_t val, bool swtc = false) {
    ge::QmanPacketWreg32 p{};
    p.value       = val;
    p.reg_offset  = reg_off;
    p.opcode      = ge::kQmanWreg32;
    p.msg_barrier = 1u;
    p.swtc        = swtc ? 1u : 0u;
    const auto* bp = reinterpret_cast<const uint8_t*>(&p);
    s.insert(s.end(), bp, bp + sizeof(p));
}

void append_wreg_bulk(std::vector<uint8_t>& s, uint16_t reg_off, const uint32_t* words, uint16_t nqw) {
    ge::QmanPacketWregBulkHdr h{};
    h.size64      = nqw;
    h.reg_offset  = reg_off;
    h.opcode      = ge::kQmanWregBulk;
    h.msg_barrier = 1u;
    const auto* hp = reinterpret_cast<const uint8_t*>(&h);
    s.insert(s.end(), hp, hp + sizeof(h));
    const auto* dp = reinterpret_cast<const uint8_t*>(words);
    s.insert(s.end(), dp, dp + size_t(nqw) * 8u);
}

void append_msg_long(std::vector<uint8_t>& s, uint64_t addr, uint32_t val, bool eb) {
    ge::QmanPacketMsgLong p{};
    p.value       = val;
    p.opcode      = ge::kQmanMsgLong;
    p.eng_barrier = eb ? 1u : 0u;
    p.msg_barrier = 1u;
    p.addr        = addr;
    const auto* bp = reinterpret_cast<const uint8_t*>(&p);
    s.insert(s.end(), bp, bp + sizeof(p));
}

void append_fence(std::vector<uint8_t>& s, uint8_t id, uint8_t tgt, uint8_t dec) {
    ge::QmanPacketFence p{};
    p.dec_val     = dec;
    p.target_val  = tgt;
    p.id          = id;
    p.opcode      = ge::kQmanFence;
    p.msg_barrier = 1u;
    const auto* bp = reinterpret_cast<const uint8_t*>(&p);
    s.insert(s.end(), bp, bp + sizeof(p));
}

void append_nop(std::vector<uint8_t>& s, bool eb, bool swtc = false) {
    ge::QmanPacketNop p{};
    p.opcode      = ge::kQmanNop;
    p.eng_barrier = eb ? 1u : 0u;
    p.msg_barrier = 1u;
    p.swtc        = swtc ? 1u : 0u;
    const auto* bp = reinterpret_cast<const uint8_t*>(&p);
    s.insert(s.end(), bp, bp + sizeof(p));
}

MockTpcEcbImage build_mock_tpc_chain_image(const std::vector<ge::ChainOpSpec>& ops,
                                           uint32_t n_tpc,
                                           bool shadow_preload = true,
                                           bool use_auto_signal = true,
                                           bool initial_cold_icache = true) {
    constexpr uint64_t kSmBase = 0x100007F2000000ULL;
    constexpr uint32_t kSinkLbw = 0xF2000100u;
    constexpr uint16_t kTpcSob[4] = {100u, 101u, 102u, 103u};
    constexpr uint16_t kMmeSob[2] = {104u, 105u};
    constexpr uint16_t kMonTpcBase = 200u;
    constexpr uint16_t kMaxSob = 32700u;

    auto sob_id = [&](uint32_t sl) -> uint16_t { return sl < 4u ? kTpcSob[sl] : kMmeSob[sl - 4u]; };
    auto sob_a64 = [&](uint16_t sid) -> uint64_t { return kSmBase + 4ULL * sid; };
    auto sob_lbu = [&](uint16_t sid) -> uint32_t { return static_cast<uint32_t>(sob_a64(sid) & 0xFFFFFFFFULL); };
    auto mon_a64 = [&](uint16_t mid) -> uint64_t { return kSmBase + 0x0E000ULL + 4ULL * mid; };

    std::vector<std::vector<uint8_t>> streams(n_tpc);
    std::vector<std::vector<size_t>>  bounds(n_tpc);
    std::vector<size_t>               last_ctl(n_tpc, std::numeric_limits<size_t>::max());
    std::vector<uint64_t>             last_isa(n_tpc, 0ULL);
    std::vector<std::array<uint16_t, 6>> waited(n_tpc);
    for (auto& w : waited) w.fill(0u);
    std::array<uint16_t, 6> sob{};
    uint32_t cur_tpc_sl = 0u, cur_mme_sl = 4u;

    size_t last_tpc_idx = ops.size();
    uint32_t mme_cnt = 0u;
    for (size_t i = 0u; i < ops.size(); ++i) {
        if (ops[i].engine_group == ge::kScalGroupTpc) last_tpc_idx = i;
        else ++mme_cnt;
    }

    auto mark = [](std::vector<uint8_t>& s, std::vector<size_t>& b) {
        if (b.empty() || b.back() != s.size()) b.push_back(s.size());
    };
    auto emit_waits = [&](std::vector<uint8_t>& s, std::vector<size_t>& b, uint16_t mid,
                          std::array<uint16_t, 6>& w, bool wt, bool wm) {
        if (wt) {
            for (uint32_t sl = 0u; sl < 4u; ++sl) {
                if (sob[sl] > w[sl]) {
                    append_msg_long(s, mon_a64(mid), ge::make_g2_mon_arm(sob_id(sl), sob[sl], false), false);
                    append_fence(s, 3u, 1u, 1u);
                    mark(s, b);
                    w[sl] = sob[sl];
                }
            }
        }
        if (wm) {
            for (uint32_t sl = 4u; sl < 6u; ++sl) {
                if (sob[sl] > w[sl]) {
                    append_msg_long(s, mon_a64(mid), ge::make_g2_mon_arm(sob_id(sl), sob[sl], false), false);
                    append_fence(s, 3u, 1u, 1u);
                    mark(s, b);
                    w[sl] = sob[sl];
                }
            }
        }
    };

    for (size_t oi = 0u; oi < ops.size(); ++oi) {
        const auto& op = ops[oi];
        if (op.engine_group == ge::kScalGroupMme) {
            if (static_cast<uint32_t>(sob[cur_mme_sl]) + 2u > kMaxSob) ++cur_mme_sl;
            sob[cur_mme_sl] = static_cast<uint16_t>(sob[cur_mme_sl] + 2u);
            continue;
        }
        const auto& tp = op.tpc;
        const bool wt = (op.wait_before == ge::ChainBarrierMode::kWaitTpc ||
                         op.wait_before == ge::ChainBarrierMode::kWaitAll);
        const bool wm = (op.wait_before == ge::ChainBarrierMode::kWaitMme ||
                         op.wait_before == ge::ChainBarrierMode::kWaitAll);
        struct Box { uint32_t base[5]; uint32_t size[5]; };
        std::vector<std::vector<Box>> per(n_tpc);
        uint32_t gs[5], bs[5];
        for (int d = 0; d < 5; ++d) {
            gs[d] = std::max(1u, tp.grid_size[d]);
            bs[d] = std::max(1u, tp.box_size[d]);
        }
        uint32_t bi_all = 0u;
        for (uint32_t c4 = 0u; c4 < gs[4]; c4 += bs[4])
        for (uint32_t c3 = 0u; c3 < gs[3]; c3 += bs[3])
        for (uint32_t c2 = 0u; c2 < gs[2]; c2 += bs[2])
        for (uint32_t c1 = 0u; c1 < gs[1]; c1 += bs[1])
        for (uint32_t c0 = 0u; c0 < gs[0]; c0 += bs[0]) {
            Box bx{};
            bx.base[0] = tp.base_cord[0] + c0; bx.size[0] = std::min(bs[0], gs[0] - c0);
            bx.base[1] = tp.base_cord[1] + c1; bx.size[1] = std::min(bs[1], gs[1] - c1);
            bx.base[2] = tp.base_cord[2] + c2; bx.size[2] = std::min(bs[2], gs[2] - c2);
            bx.base[3] = tp.base_cord[3] + c3; bx.size[3] = std::min(bs[3], gs[3] - c3);
            bx.base[4] = tp.base_cord[4] + c4; bx.size[4] = std::min(bs[4], gs[4] - c4);
            per[bi_all % n_tpc].push_back(bx);
            ++bi_all;
        }
        uint32_t active = 0u;
        for (uint32_t t = 0u; t < n_tpc; ++t) if (!per[t].empty()) ++active;
        const bool any_prior = std::any_of(sob.begin(), sob.end(), [](uint16_t v) { return v > 0u; });
        const bool do_sig = (op.signal_after || (oi == last_tpc_idx && any_prior)) && active > 0u;
        if (do_sig && static_cast<uint32_t>(sob[cur_tpc_sl]) + active > kMaxSob) ++cur_tpc_sl;
        const uint16_t sig_sob = sob_id(cur_tpc_sl);
        const auto nt = ge::make_tpc_non_tensor_desc(
            tp.kernel_text_hbm_va, tp.srfs.empty() ? nullptr : tp.srfs.data(),
            static_cast<uint32_t>(tp.srfs.size()), tp.small_vlm,
            tp.wr_rate_limit_rst_token, tp.rd_rate_limit_rst_token);
        const auto* ntw = reinterpret_cast<const uint32_t*>(&nt);

        for (uint32_t t = 0u; t < n_tpc; ++t) {
            const auto& boxes = per[t];
            if (boxes.empty()) continue;
            auto& s = streams[t];
            auto& b = bounds[t];
            const bool cold_ic = (last_isa[t] == 0ULL) ? initial_cold_icache
                                                       : (last_isa[t] != tp.kernel_text_hbm_va);
            const bool sba = do_sig && use_auto_signal && (boxes.size() == 1u);
            auto emit_desc = [&]() {
                for (size_t ti = 0u; ti < tp.tensors.size(); ++ti) {
                    const uint16_t tb = static_cast<uint16_t>(ge::kRegTpcTensor0Base + ti * sizeof(ge::BlockTpcTensor));
                    const auto* tw = reinterpret_cast<const uint32_t*>(&tp.tensors[ti]);
                    append_wreg32(s, tb, tw[0]);
                    append_wreg_bulk(s, static_cast<uint16_t>(tb + 4u), tw + 1, 9u);
                    append_wreg32(s, static_cast<uint16_t>(tb + 76u), tw[19]);
                    mark(s, b);
                }
                append_wreg32(s, ge::kRegTpcSyncObjMessage, sba ? 0x80000001u : 0x80000000u);
                append_wreg32(s, ge::kRegTpcSyncObjAddr,    sba ? sob_lbu(sig_sob) : kSinkLbw);
                append_wreg32(s, ge::kRegTpcNonTensorBase,  ntw[0]);
                append_wreg_bulk(s, static_cast<uint16_t>(ge::kRegTpcNonTensorBase + 4u), ntw + 1, 26u);
                for (int d = 0; d < 5; ++d) {
                    append_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u),      boxes[0].base[d]);
                    append_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), boxes[0].size[d]);
                }
                mark(s, b);
            };
            auto emit_cmd = [&](bool eb) {
                ge::QmanPacketWreg32 cp{};
                cp.value       = cold_ic ? 0x0Fu : 0x0Eu;
                cp.reg_offset  = ge::kRegTpcCmd;
                cp.opcode      = ge::kQmanWreg32;
                cp.eng_barrier = eb ? 1u : 0u;
                cp.msg_barrier = 1u;
                const auto* p = reinterpret_cast<const uint8_t*>(&cp);
                s.insert(s.end(), p, p + sizeof(cp));
                mark(s, b);
            };
            if (shadow_preload) {
                emit_desc();
                emit_waits(s, b, static_cast<uint16_t>(kMonTpcBase + t), waited[t], wt, wm);
                emit_cmd(false);
            } else {
                emit_waits(s, b, static_cast<uint16_t>(kMonTpcBase + t), waited[t], wt, wm);
                emit_desc();
                emit_cmd(true);
            }
            append_wreg32(s, ge::kRegTpcExecute, 1u);
            if (boxes.size() == 1u && do_sig && !use_auto_signal) {
                last_ctl[t] = s.size() + 4u;
                append_msg_long(s, sob_a64(sig_sob), ge::make_g2_sob_inc(1u), true);
            } else {
                last_ctl[t] = s.size() + 4u;
                append_nop(s, true);
            }
            mark(s, b);
            for (size_t bi = 1u; bi < boxes.size(); ++bi) {
                const bool is_last = (bi + 1u == boxes.size());
                if (is_last && do_sig && use_auto_signal) {
                    append_wreg32(s, ge::kRegTpcSyncObjMessage, 0x80000001u);
                    append_wreg32(s, ge::kRegTpcSyncObjAddr,    sob_lbu(sig_sob));
                }
                for (int d = 0; d < 5; ++d) {
                    append_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u),      boxes[bi].base[d]);
                    append_wreg32(s, static_cast<uint16_t>(0xBAECu + d * 8u + 4u), boxes[bi].size[d]);
                }
                append_wreg32(s, ge::kRegTpcExecute, 1u);
                if (is_last && do_sig && !use_auto_signal) {
                    last_ctl[t] = s.size() + 4u;
                    append_msg_long(s, sob_a64(sig_sob), ge::make_g2_sob_inc(1u), true);
                } else {
                    last_ctl[t] = s.size() + 4u;
                    append_nop(s, true);
                }
                mark(s, b);
            }
            last_isa[t] = tp.kernel_text_hbm_va;
        }
        if (do_sig) sob[cur_tpc_sl] = static_cast<uint16_t>(sob[cur_tpc_sl] + active);
    }

    if (mme_cnt == 0u) {
        emit_waits(streams[0], bounds[0], kMonTpcBase, waited[0], true, false);
        for (uint32_t sl = 0u; sl < 6u; ++sl) {
            if (sob[sl] > 0u) {
                last_ctl[0] = streams[0].size() + 4u;
                append_msg_long(streams[0], sob_a64(sob_id(sl)), 0u, false);
                mark(streams[0], bounds[0]);
            }
        }
    }
    for (uint32_t e = 0u; e < n_tpc; ++e) {
        if (streams[e].empty() || last_ctl[e] == std::numeric_limits<size_t>::max()) {
            append_nop(streams[e], false, true);
            mark(streams[e], bounds[e]);
        } else {
            uint32_t ctl = 0u;
            std::memcpy(&ctl, streams[e].data() + last_ctl[e], 4u);
            ctl |= (1u << 30);
            std::memcpy(streams[e].data() + last_ctl[e], &ctl, 4u);
        }
    }

    constexpr size_t kMaxChunk = 8160u;
    struct Chunk { uint32_t rel_off; size_t src_off; size_t len; };
    std::vector<std::vector<Chunk>> chunks(n_tpc);
    uint64_t cur_rel = 0ULL;
    for (uint32_t e = 0u; e < n_tpc; ++e) {
        size_t pos = 0u;
        const auto& bd = bounds[e];
        for (size_t bi = 0u; bi < bd.size(); ) {
            size_t end_pos = pos;
            while (bi < bd.size() && (bd[bi] - pos) <= kMaxChunk) {
                end_pos = bd[bi];
                ++bi;
            }
            REQUIRE(end_pos > pos);
            chunks[e].push_back(Chunk{static_cast<uint32_t>(cur_rel), pos, end_pos - pos});
            cur_rel = banz_mme_flash::align_up(cur_rel + (end_pos - pos), 64ULL);
            pos = end_pos;
        }
        REQUIRE(pos == streams[e].size());
    }
    uint32_t max_ch = 1u;
    for (uint32_t e = 0u; e < n_tpc; ++e) {
        ge::EngineEcbBuilder pr;
        pr.begin(true);
        for (const auto& c : chunks[e]) {
            pr.emit_static_desc(static_cast<uint8_t>(e), 1u, 0u, static_cast<uint16_t>(c.len), false);
        }
        pr.finish_256();
        REQUIRE(!pr.has_error());
        max_ch = std::max(max_ch, pr.chunk_count());
    }
    const uint32_t per_eng = max_ch * ge::kEcbChunkBytes;
    const uint32_t pbase = ge::kEcbChunkBytes + n_tpc * per_eng;
    const size_t total = static_cast<size_t>(
        banz_mme_flash::align_up(uint64_t(pbase) + cur_rel, ge::kEcbChunkBytes));

    MockTpcEcbImage out{};
    out.bytes.assign(total, 0u);
    ge::EngineEcbBuilder dyn;
    dyn.begin(true);
    dyn.emit_nop(true, false);
    dyn.finish_256();
    REQUIRE(!dyn.has_error() && dyn.size() == ge::kEcbChunkBytes);
    std::memcpy(out.bytes.data(), dyn.bytes().data(), ge::kEcbChunkBytes);

    for (uint32_t e = 0u; e < n_tpc; ++e) {
        ge::EngineEcbBuilder sb;
        sb.begin(true);
        for (const auto& c : chunks[e]) {
            sb.emit_static_desc(static_cast<uint8_t>(e), 1u, pbase + c.rel_off,
                                static_cast<uint16_t>(c.len), false);
        }
        sb.pad_to_chunks(max_ch);
        REQUIRE(!sb.has_error() && sb.size() == per_eng);
        std::memcpy(out.bytes.data() + ge::kEcbChunkBytes + e * per_eng, sb.bytes().data(), per_eng);
        for (const auto& c : chunks[e]) {
            std::memcpy(out.bytes.data() + pbase + c.rel_off, streams[e].data() + c.src_off, c.len);
        }
    }
    out.stat_chunks    = 1u;
    out.eng_off_chunks = static_cast<uint16_t>(max_ch);
    out.single_static  = (max_ch == 1u);
    return out;
}

void test_count_active_tiles_o1_parity() {
    auto naive = [](uint32_t t_q, uint32_t t_kv, uint32_t q_offset, uint32_t win,
                    bool causal, uint32_t bq, uint32_t bk,
                    uint32_t& act, uint32_t& unm, uint32_t& tot) {
        const uint32_t n_bq = (t_q + bq - 1u) / bq;
        const uint32_t n_bk = (t_kv + bk - 1u) / bk;
        tot = n_bq * n_bk;
        act = unm = 0u;
        for (uint32_t qb = 0u; qb < n_bq; ++qb) {
            const uint32_t q0 = qb * bq;
            const uint32_t q1 = std::min(q0 + bq, t_q) - 1u;
            const bool full_q = (q0 + bq <= t_q);
            const uint32_t k_max = causal ? std::min(t_kv, q_offset + q1 + 1u) : t_kv;
            const uint32_t k_min = (win > 0u && (q_offset + q0 + 1u) > win)
                                       ? (q_offset + q0 + 1u - win)
                                       : 0u;
            if (k_min >= k_max) continue;
            const uint32_t lo = k_min / bk;
            const uint32_t hi = (k_max + bk - 1u) / bk;
            act += (hi - lo);
            for (uint32_t kb = lo; kb < hi; ++kb) {
                const uint32_t k0 = kb * bk;
                const uint32_t kl = k0 + bk - 1u;
                const bool full_k = (k0 + bk <= t_kv);
                const bool bd = !causal || (q_offset + q0 >= kl);
                const bool aw = (win == 0u) || (q_offset + q1 + 1u <= win) ||
                                (k0 >= (q_offset + q1 + 1u - win));
                if (full_q && full_k && bd && aw) ++unm;
            }
        }
    };

    // Zero edge guards
    {
        uint32_t a = 9u, u = 9u, t = 9u;
        banz_mme_flash::detail::count_active_tiles(0u, 128u, 0u, 0u, true, 16u, 128u, a, u, t);
        REQUIRE(a == 0u && u == 0u && t == 0u);
        banz_mme_flash::detail::count_active_tiles(128u, 128u, 0u, 0u, true, 0u, 128u, a, u, t);
        REQUIRE(a == 0u && u == 0u && t == 0u);
    }

    uint64_t rng = 0xCAFEBABE12345678ULL;
    const uint32_t bqs[] = {1u, 7u, 16u, 32u, 64u, 128u, 256u};
    const uint32_t bks[] = {1u, 3u, 16u, 128u, 256u, 512u, 1024u, 2048u};
    for (int iter = 0; iter < 12000; ++iter) {
        const uint32_t bq = bqs[xorshift64(rng) % 7u];
        const uint32_t bk = bks[xorshift64(rng) % 8u];
        const uint32_t t_q = 1u + static_cast<uint32_t>(xorshift64(rng) % 1025u);
        const uint32_t q_off = (iter % 4 == 0) ? 0u : static_cast<uint32_t>(xorshift64(rng) % 16385u);
        const uint32_t t_kv = 1u + static_cast<uint32_t>(xorshift64(rng) % 20000u);
        const uint32_t win = (iter % 3 == 0) ? 0u : (1u + static_cast<uint32_t>(xorshift64(rng) % 4096u));
        const bool causal = (xorshift64(rng) & 1u) != 0u;
        uint32_t a0 = 0u, u0 = 0u, t0 = 0u, a1 = 0u, u1 = 0u, t1 = 0u;
        naive(t_q, t_kv, q_off, win, causal, bq, bk, a0, u0, t0);
        banz_mme_flash::detail::count_active_tiles(t_q, t_kv, q_off, win, causal, bq, bk, a1, u1, t1);
        REQUIRE(a0 == a1 && u0 == u1 && t0 == t1);
    }
    ++g_passed;
    std::printf("[PASS] O(1) count_active_tiles exact parity (12,000 randomized + edge cases)\n");
}

void test_radix_decomposition_and_keys() {
    // Opt-in safety: default PrefillFlashConfig must NOT activate resident template implicitly.
    constexpr banz_mme_flash::PrefillFlashConfig def_cfg{};
    static_assert(!def_cfg.use_resident_template, "use_resident_template must default to false");
    static_assert(def_cfg.resident_max_template_tiles == 32u, "default resident_max_template_tiles == 32");
    static_assert(def_cfg.resident_double_buffer, "default resident_double_buffer == true");

    std::vector<uint32_t> parts;
    const uint32_t caps[] = {1u, 2u, 3u, 4u, 7u, 8u, 16u, 32u, 64u, 128u};
    for (uint32_t cap : caps) {
        const uint32_t eff_cap = std::min(cap, 64u);
        for (uint32_t n = 0u; n <= 300u; ++n) {
            banz_mme_flash::detail::decompose_flash_tile_count(n, cap, parts);
            uint32_t sum = 0u;
            for (uint32_t p : parts) {
                REQUIRE(p >= 1u && p <= eff_cap);
                REQUIRE(p == 1u || p == 2u || p == 3u || p == 4u ||
                        p == 8u || p == 16u || p == 32u || p == 64u);
                sum += p;
            }
            REQUIRE(sum == n);
        }
    }
    // n=3 stays single 3-stage overlapped segment; n=128 @ cap=32 -> 4x32.
    banz_mme_flash::detail::decompose_flash_tile_count(3u, 32u, parts);
    REQUIRE(parts.size() == 1u && parts[0] == 3u);
    banz_mme_flash::detail::decompose_flash_tile_count(128u, 32u, parts);
    REQUIRE(parts.size() == 4u && parts[0] == 32u && parts[3] == 32u);

    // Key equality / inequality & hash sanity
    banz_mme_flash::detail::ResidentTemplateKey k0{};
    k0.flash_kernel_va = 0x10000ULL; k0.sram_base_aligned = 0x20000ULL;
    k0.d_head = 256u; k0.h_q = 16u; k0.h_kv = 2u; k0.bq_tokens = 128u; k0.bk_tokens = 2048u;
    k0.num_tpc = 24u; k0.n_tiles = 32u;
    k0.kind = banz_mme_flash::detail::ResidentTemplateKind::kKvLoop;
    auto k1 = k0;
    REQUIRE(k0 == k1);
    banz_mme_flash::detail::ResidentTemplateKeyHash kh;
    REQUIRE(kh(k0) == kh(k1));
    k1.num_tpc = 23u; REQUIRE(!(k0 == k1));
    k1 = k0; k1.use_sm1p = true; k1.sm1p_kernel_va = 0x30000ULL; REQUIRE(!(k0 == k1));
    k1 = k0; k1.use_fp8_mme = true; REQUIRE(!(k0 == k1));
    k1 = k0; k1.shared_kv = true; REQUIRE(!(k0 == k1));
    k1 = k0; k1.n_tiles = 16u; REQUIRE(!(k0 == k1));

    ++g_passed;
    std::printf("[PASS] Radix decomposition (3,010 cases), default opt-in false, and ResidentTemplateKey\n");
}

void verify_bit_exact_template_family(uint32_t num_tpc,
                                      uint32_t d_head,
                                      uint32_t h_q,
                                      uint32_t h_kv,
                                      uint32_t bq,
                                      uint32_t bk,
                                      bool shared_kv,
                                      bool use_fp8,
                                      bool use_sm1p,
                                      bool shadow_preload) {
    constexpr uint64_t kSramBase   = 0x1001000000ULL;
    constexpr uint64_t kSramBudget = 44ULL << 20;
    constexpr uint64_t kFlashVa    = 0x6000100000ULL;
    constexpr uint64_t kSm1pVa     = 0x6000200000ULL;
    const uint32_t m_tile = bq * (h_q / h_kv);
    const auto sp = banz_mme_flash::FlashSramPlan::compute(
        kSramBase, kSramBudget, d_head, m_tile, bk, shared_kv, use_fp8);
    REQUIRE(sp.valid);

    ge::MmeDescriptorTemplate qk_t{}, pv_t{};

    // Build sentinel config/buffers (layer 0, linear BF16).
    banz_mme_flash::PrefillFlashConfig scfg{};
    scfg.d_head = d_head; scfg.h_q = h_q; scfg.h_kv = h_kv;
    scfg.t_q = bq * 2u; scfg.t_kv = bk * 4u; scfg.q_offset = 0u;
    scfg.shared_kv = shared_kv; scfg.use_fp8_mme = use_fp8;
    scfg.single_pass_softmax = use_sm1p; scfg.sm1p_kernel_va = use_sm1p ? kSm1pVa : 0ULL;
    scfg.kv_format = banz_mme_flash::PrefillKvFormat::kBf16Linear;
    scfg.bq_tokens = bq; scfg.bk_tokens = bk;
    banz_mme_flash::PrefillFlashBuffers sbuf{};
    sbuf.q_bf16_va = 0x200000000ULL; sbuf.k_va = 0x210000000ULL;
    sbuf.v_va = 0x220000000ULL; sbuf.out_bf16_va = 0x230000000ULL;
    const auto sdesc = banz_mme_flash::detail::FlashResolvedDescriptors::build(
        scfg, sbuf, kFlashVa, sp, bq, bk, scfg.t_kv);

    struct LiveCase {
        banz_mme_flash::PrefillKvFormat fmt;
        bool head_major;
        bool write_ml;
        bool causal;
        bool flat_scales;
        uint32_t t_q, t_kv, q_off, win;
        uint32_t k_st1; uint64_t k_st2;
        uint32_t kh, qb, sub_lo;
        bool rst, fin;
        float scale;
        uint64_t va_salt;
    };
    const std::vector<LiveCase> cases = {
        // Same-format different layer / chunk / head / tail / no finalize
        {banz_mme_flash::PrefillKvFormat::kBf16Linear, false, false, true, true,
         bq * 3u - 5u, bk * 40u + 17u, bk * 37u, 0u, 0u, 0ULL,
         0u, 0u, 0u, true, false, 0.0625f, 0x01000000ULL},
        // Same layer / SAME tensors (tests tensor dirty-skip!), next qb & sub_lo, finalize!
        {banz_mme_flash::PrefillKvFormat::kBf16Linear, false, false, true, true,
         bq * 3u - 5u, bk * 40u + 17u, bk * 37u, 0u, 0u, 0ULL,
         h_kv > 1u ? 1u : 0u, 2u, 4u, false, true, 0.0625f, 0x01000000ULL},
        // Exact repeat of previous case (tests ZERO dirty bytes -> 0 PDMA uploads!)
        {banz_mme_flash::PrefillKvFormat::kBf16Linear, false, false, true, true,
         bq * 3u - 5u, bk * 40u + 17u, bk * 37u, 0u, 0u, 0ULL,
         h_kv > 1u ? 1u : 0u, 2u, 4u, false, true, 0.0625f, 0x01000000ULL},
        // Strided linear BF16 KV (GLM-5.3 interleaved layout) + head_major + write_ml + sliding window
        {banz_mme_flash::PrefillKvFormat::kBf16Linear, true, true, true, true,
         bq * 2u, bk * 36u, bk * 34u, bk * 8u + 33u, d_head * 2u, uint64_t(d_head * 2u) * uint64_t(bk * 36u),
         0u, 1u, 2u, true, true, 0.04419417f, 0x05000000ULL},
        // Linear INT4 split-halves (Qwen4 SWZ) + non-causal + middle sub-segment (rst=0, fin=0)
        {banz_mme_flash::PrefillKvFormat::kInt4SwzLinear, false, false, false, true,
         bq * 4u, bk * 50u, 0u, 0u, 0u, 0ULL,
         0u, 1u, 10u, false, false, 0.0625f, 0x09000000ULL},
        // Paged INT4 linear + non-flat scales + write_ml + both rst & fin
        {banz_mme_flash::PrefillKvFormat::kInt4LinPaged, false, true, true, false,
         bq + 3u, bk * 40u, bk * 38u, 0u, 0u, 0ULL,
         h_kv > 1u ? 1u : 0u, 0u, 3u, true, true, 0.0625f, 0x0D000000ULL},
        // Paged INT4 SWZ + flat scales
        {banz_mme_flash::PrefillKvFormat::kInt4SwzPaged, false, false, true, true,
         bq * 2u, bk * 64u, bk * 62u, bk * 12u, 0u, 0ULL,
         0u, 0u, 12u, false, true, 0.0625f, 0x11000000ULL},
    };

    auto make_live = [&](const LiveCase& lc, banz_mme_flash::PrefillFlashConfig& cfg,
                         banz_mme_flash::PrefillFlashBuffers& buf) {
        cfg = scfg;
        cfg.kv_format = lc.fmt;
        cfg.head_major = lc.head_major;
        cfg.write_ml = lc.write_ml;
        cfg.causal = lc.causal;
        cfg.flat_scales = lc.flat_scales;
        cfg.t_q = lc.t_q; cfg.t_kv = lc.t_kv; cfg.q_offset = lc.q_off; cfg.window_size = lc.win;
        cfg.k_dim1_stride = lc.k_st1; cfg.k_dim2_stride = lc.k_st2;
        cfg.v_dim1_stride = shared_kv ? 0u : lc.k_st1;
        cfg.v_dim2_stride = shared_kv ? 0ULL : lc.k_st2;
        cfg.softmax_scale = lc.scale;
        cfg.block_tokens = 128u;
        cfg.num_blocks = (lc.t_kv + 127u) / 128u + 4u;
        cfg.max_blocks = cfg.num_blocks + 8u;
        buf.q_bf16_va      = 0x300000000ULL + lc.va_salt;
        buf.k_va           = 0x400000000ULL + lc.va_salt * 2ULL;
        buf.k_scales_va    = 0x500000000ULL + lc.va_salt * 3ULL;
        buf.v_va           = 0x600000000ULL + lc.va_salt * 4ULL;
        buf.v_scales_va    = 0x700000000ULL + lc.va_salt * 5ULL;
        buf.block_table_va = 0x800000000ULL + lc.va_salt * 6ULL;
        buf.out_bf16_va    = 0x900000000ULL + lc.va_salt * 7ULL;
        buf.out_ml_fp32_va = 0xA00000000ULL + lc.va_salt * 8ULL;
    };

    std::vector<std::array<uint32_t, banz_mme_flash::detail::kFlashTpcNumSrfs>> scratch_srfs;

    // A. StageQ & EmptyTile templates
    for (int kind = 0; kind < 2; ++kind) {
        std::vector<ge::ChainOpSpec> sops;
        std::vector<banz_mme_flash::detail::FlashTpcOpMeta> metas;
        if (kind == 0) {
            banz_mme_flash::detail::emit_flash_stage_q_op(sops, &metas, sdesc, scfg, 0u, 0u, ge::ChainBarrierMode::kNone);
        } else {
            banz_mme_flash::detail::emit_flash_empty_tile_ops(sops, &metas, sdesc, scfg, 0u, 0u, ge::ChainBarrierMode::kNone);
        }
        auto img = build_mock_tpc_chain_image(sops, num_tpc, shadow_preload);
        banz_mme_flash::detail::TpcChainPatchTable pt{};
        std::string serr;
        REQUIRE(banz_mme_flash::detail::scan_tpc_chain_patch_table(
            img.bytes.data(), img.bytes.size(), img.stat_chunks, img.eng_off_chunks,
            num_tpc, sops, metas, pt, &serr));
        banz_mme_flash::detail::TemplateDirtyState dirty{};
        for (size_t ci = 0u; ci < cases.size(); ++ci) {
            banz_mme_flash::PrefillFlashConfig cfg{};
            banz_mme_flash::PrefillFlashBuffers buf{};
            make_live(cases[ci], cfg, buf);
            const auto d = banz_mme_flash::detail::FlashResolvedDescriptors::build(cfg, buf, kFlashVa, sp, bq, bk, cfg.t_kv);
            const uint32_t q_start = cases[ci].qb * bq;
            const uint32_t q_last  = std::min(q_start + bq, cfg.t_q) - 1u;
            const bool full_q = (q_start + bq <= cfg.t_q);
            banz_mme_flash::detail::FlashPatchCallParams pp{&d, &cfg, cases[ci].kh, q_start, q_last, full_q, 0u, true, true};
            uint64_t mind = 0ULL, maxd = 0ULL;
            banz_mme_flash::ResidentReplayStats rs{};
            REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                img.bytes.data(), img.bytes.size(), pt, dirty, pp, scratch_srfs, mind, maxd, nullptr, nullptr, &rs));
            if (ci == 2u) {
                REQUIRE(mind > maxd); // Exact repeat -> 0 dirty bytes!
            }
            std::vector<ge::ChainOpSpec> rops;
            if (kind == 0) {
                banz_mme_flash::detail::emit_flash_stage_q_op(rops, nullptr, d, cfg, cases[ci].kh, q_start, ge::ChainBarrierMode::kNone);
            } else {
                banz_mme_flash::detail::emit_flash_empty_tile_ops(rops, nullptr, d, cfg, cases[ci].kh, q_start, ge::ChainBarrierMode::kNone);
            }
            auto ref = build_mock_tpc_chain_image(rops, num_tpc, shadow_preload);
            REQUIRE(ref.bytes.size() == img.bytes.size());
            REQUIRE(std::memcmp(ref.bytes.data(), img.bytes.data(), ref.bytes.size()) == 0);
        }
    }

    // B. K-loop templates for n in {1, 2, 3, 4, 8, 16} (plus 32 on primary Qwen4 config)
    const std::vector<uint32_t> ns = (num_tpc == 24u && d_head == 256u && !use_fp8 && !use_sm1p && shadow_preload)
                                         ? std::vector<uint32_t>{1u, 2u, 3u, 4u, 8u, 16u, 32u}
                                         : std::vector<uint32_t>{1u, 2u, 3u, 8u};
    for (uint32_t n : ns) {
        std::vector<ge::ChainOpSpec> sops;
        std::vector<banz_mme_flash::detail::FlashTpcOpMeta> metas;
        banz_mme_flash::detail::emit_flash_kv_loop_ops(
            sops, &metas, sdesc, scfg, &qk_t, &pv_t,
            0u, 0u, 0u, false, 0u, n,
            /*include_stage_q=*/false, /*rst=*/true, /*fin=*/true,
            ge::ChainBarrierMode::kNone, nullptr, nullptr);
        auto img = build_mock_tpc_chain_image(sops, num_tpc, shadow_preload);

        banz_mme_flash::detail::TpcChainPatchTable pt{};
        std::string serr;
        REQUIRE(banz_mme_flash::detail::scan_tpc_chain_patch_table(
            img.bytes.data(), img.bytes.size(), img.stat_chunks, img.eng_off_chunks,
            num_tpc, sops, metas, pt, &serr));

        // Capture sentinel MME op sequence to verify 100% SRAM address invariance across all live cases.
        std::vector<std::array<uint64_t, 4>> sent_mme;
        for (const auto& op : sops) {
            if (op.engine_group == ge::kScalGroupMme) {
                sent_mme.push_back({op.mme_addr_a, op.mme_addr_b, op.mme_addr_c,
                                    static_cast<uint64_t>(op.wait_before)});
            }
        }

        banz_mme_flash::detail::TemplateDirtyState dirty{};
        for (size_t ci = 0u; ci < cases.size(); ++ci) {
            banz_mme_flash::PrefillFlashConfig cfg{};
            banz_mme_flash::PrefillFlashBuffers buf{};
            make_live(cases[ci], cfg, buf);
            const auto d = banz_mme_flash::detail::FlashResolvedDescriptors::build(cfg, buf, kFlashVa, sp, bq, bk, cfg.t_kv);
            const uint32_t q_start = cases[ci].qb * bq;
            const uint32_t q_last  = std::min(q_start + bq, cfg.t_q) - 1u;
            const bool full_q = (q_start + bq <= cfg.t_q);
            banz_mme_flash::detail::FlashPatchCallParams pp{
                &d, &cfg, cases[ci].kh, q_start, q_last, full_q,
                cases[ci].sub_lo, cases[ci].rst, cases[ci].fin};
            uint64_t mind = 0ULL, maxd = 0ULL;
            uint32_t p_unm = 0u, p_sp = 0u;
            banz_mme_flash::ResidentReplayStats rs{};
            REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                img.bytes.data(), img.bytes.size(), pt, dirty, pp, scratch_srfs,
                mind, maxd, &p_unm, &p_sp, &rs));
            if (ci == 1u) {
                // Same layer KV buffers -> k_src/k_i4sc/v_src/v_i4sc/bt MUST be skipped!
                REQUIRE(rs.tensor_patches_skipped >= num_tpc * n * 3u);
            }
            if (ci == 2u) {
                // Exact repeat -> ZERO dirty bytes -> 0 PDMA uploads!
                REQUIRE(mind > maxd);
                REQUIRE(rs.tensor_patches_applied == 0u && rs.srf_patches_applied == 0u);
            }

            std::vector<ge::ChainOpSpec> rops;
            uint32_t r_unm = 0u, r_sp = 0u;
            banz_mme_flash::detail::emit_flash_kv_loop_ops(
                rops, nullptr, d, cfg, &qk_t, &pv_t,
                cases[ci].kh, q_start, q_last, full_q,
                cases[ci].sub_lo, n,
                /*include_stage_q=*/false, cases[ci].rst, cases[ci].fin,
                ge::ChainBarrierMode::kNone, &r_unm, &r_sp);
            REQUIRE(p_unm == r_unm && p_sp == r_sp);

            // Verify MME descriptor addresses are 100% invariant (pure SRAM)!
            size_t mi = 0u;
            for (const auto& op : rops) {
                if (op.engine_group == ge::kScalGroupMme) {
                    REQUIRE(mi < sent_mme.size());
                    REQUIRE(op.mme_addr_a == sent_mme[mi][0]);
                    REQUIRE(op.mme_addr_b == sent_mme[mi][1]);
                    REQUIRE(op.mme_addr_c == sent_mme[mi][2]);
                    REQUIRE(static_cast<uint64_t>(op.wait_before) == sent_mme[mi][3]);
                    ++mi;
                }
            }
            REQUIRE(mi == sent_mme.size());

            // Verify ENTIRE multi-megabyte TPC Static ECB image is 100.000% BIT-EXACT!
            auto ref = build_mock_tpc_chain_image(rops, num_tpc, shadow_preload);
            REQUIRE(ref.bytes.size() == img.bytes.size());
            REQUIRE(std::memcmp(ref.bytes.data(), img.bytes.data(), ref.bytes.size()) == 0);
        }
    }
}

void test_bit_exact_patching_and_fail_closed_scanner() {
    // 1. Qwen4 GQA BF16 (24-TPC full, shadow_preload=true, n=1..32)
    verify_bit_exact_template_family(24u, 256u, 16u, 2u, 128u, 2048u, false, false, false, true);
    // 2. Qwen4 GQA BF16 + single-pass softmax companion ELF (sm1p)
    verify_bit_exact_template_family(24u, 256u, 16u, 2u, 128u, 2048u, false, false, true, true);
    // 3. Qwen4 GQA FP8_143 (24-TPC full)
    verify_bit_exact_template_family(24u, 256u, 16u, 2u, 128u, 2048u, false, true, false, true);
    // 4. Binned 23-TPC card (exercises multi-box TPC 0 wrap on pick_box_all24!)
    verify_bit_exact_template_family(23u, 256u, 16u, 2u, 64u, 1024u, false, false, false, true);
    // 5. GLM-5.3 absorbed MLA shared_kv=true D=512 (24-TPC)
    verify_bit_exact_template_family(24u, 512u, 16u, 1u, 32u, 1024u, true, false, false, true);
    // 6. Non-shadow-preload packet ordering (wait BEFORE descriptor preload)
    verify_bit_exact_template_family(24u, 256u, 16u, 2u, 32u, 512u, false, false, false, false);

    // 7. Fail-closed scanner negative proofs
    const auto sp = banz_mme_flash::FlashSramPlan::compute(0x1001000000ULL, 44ULL << 20, 256u, 256u, 512u, false, false);
    banz_mme_flash::PrefillFlashConfig cfg{};
    cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u; cfg.t_q = 64u; cfg.t_kv = 512u;
    banz_mme_flash::PrefillFlashBuffers buf{};
    buf.q_bf16_va = 0x200000000ULL; buf.k_va = 0x210000000ULL;
    buf.v_va = 0x220000000ULL; buf.out_bf16_va = 0x230000000ULL;
    const auto desc = banz_mme_flash::detail::FlashResolvedDescriptors::build(cfg, buf, 0x6000100000ULL, sp, 32u, 512u, 512u);
    std::vector<ge::ChainOpSpec> sops;
    std::vector<banz_mme_flash::detail::FlashTpcOpMeta> metas;
    banz_mme_flash::detail::emit_flash_stage_q_op(sops, &metas, desc, cfg, 0u, 0u, ge::ChainBarrierMode::kNone);
    auto good = build_mock_tpc_chain_image(sops, 24u, true);
    banz_mme_flash::detail::TpcChainPatchTable pt{};
    REQUIRE(banz_mme_flash::detail::scan_tpc_chain_patch_table(
        good.bytes.data(), good.bytes.size(), good.stat_chunks, good.eng_off_chunks, 24u, sops, metas, pt));
    const uint32_t srf_off = pt.srf_patches[0].srf0_off;
    const uint32_t t0_off  = pt.tensor_patches[0].loc.dw0_off;

    // (a) Corrupt 1 byte inside sentinel SRF
    {
        auto bad = good.bytes;
        bad[srf_off] ^= 0x01u;
        banz_mme_flash::detail::TpcChainPatchTable bpt{};
        REQUIRE(!banz_mme_flash::detail::scan_tpc_chain_patch_table(
            bad.data(), bad.size(), good.stat_chunks, good.eng_off_chunks, 24u, sops, metas, bpt));
        REQUIRE(!bpt.valid);
    }
    // (b) Corrupt 1 byte inside sentinel tensor base_addr_low
    {
        auto bad = good.bytes;
        bad[t0_off] ^= 0x80u;
        banz_mme_flash::detail::TpcChainPatchTable bpt{};
        REQUIRE(!banz_mme_flash::detail::scan_tpc_chain_patch_table(
            bad.data(), bad.size(), good.stat_chunks, good.eng_off_chunks, 24u, sops, metas, bpt));
    }
    // (c) Truncated image
    {
        banz_mme_flash::detail::TpcChainPatchTable bpt{};
        REQUIRE(!banz_mme_flash::detail::scan_tpc_chain_patch_table(
            good.bytes.data(), good.bytes.size() / 2u, good.stat_chunks, good.eng_off_chunks, 24u, sops, metas, bpt));
    }
    // (d) Wrong engine count (23 vs 24)
    {
        banz_mme_flash::detail::TpcChainPatchTable bpt{};
        REQUIRE(!banz_mme_flash::detail::scan_tpc_chain_patch_table(
            good.bytes.data(), good.bytes.size(), good.stat_chunks, good.eng_off_chunks, 23u, sops, metas, bpt));
    }
    // (e) Mismatched cpu_index in StaticDescV2
    {
        auto bad = good.bytes;
        bad[ge::kEcbChunkBytes + 5u] ^= 0x01u; // flips cpu_index of engine 0 StaticDescV2
        banz_mme_flash::detail::TpcChainPatchTable bpt{};
        REQUIRE(!banz_mme_flash::detail::scan_tpc_chain_patch_table(
            bad.data(), bad.size(), good.stat_chunks, good.eng_off_chunks, 24u, sops, metas, bpt));
    }

    ++g_passed;
    std::printf("[PASS] Byte-for-byte TPC Static ECB parity (24/23-TPC, GQA/MLA, BF16/sm1p/FP8, strided/paged INT4, 5 negative proofs)\n");
}

void test_aligned_buf_memo_and_fail_closed_api() {
    banz_mme_flash::detail::PageAlignedHostBuffer hb;
    REQUIRE(hb.allocate(10000u));
    REQUIRE((reinterpret_cast<uintptr_t>(hb.data()) % 4096u) == 0u);
    REQUIRE(hb.size() == 10000u && hb.alloc_bytes() == 12288u);
    banz_mme_flash::detail::PageAlignedHostBuffer hb2 = std::move(hb);
    REQUIRE(hb.data() == nullptr && hb2.data() != nullptr);
    hb2.reset();
    REQUIRE(hb2.data() == nullptr && hb2.size() == 0u);

    // Populate a synthetic MME cache covering standard Qwen4 BF16/FP8 shapes.
    ge::MmeDescriptorCache mc;
    for (uint32_t m : {128u, 256u, 512u, 1024u, 2048u}) {
        for (uint32_t bk : {128u, 256u, 512u, 1024u, 2048u, 4096u}) {
            for (auto dt : {ge::MmeDType::BF16, ge::MmeDType::FP8_143}) {
                ge::MmeDescriptorTemplate t1{}, t2{};
                t1.key = ge::MmeShapeKey{m, 256u, bk, dt, 0u, 1u, ge::MmeDType::FP32, 1u};
                t2.key = ge::MmeShapeKey{m, bk, 256u, dt, 0u, 0u, ge::MmeDType::FP32, 1u};
                t1.descs.resize(4u);
                t2.descs.resize(4u);
                mc.insert(t1);
                mc.insert(t2);
            }
        }
    }
    // Declare `card` BEFORE `tc` so reverse destruction destroys the cache first (Opus 5.5 P2-1).
    ge::DirectScalCard card;
    banz_mme_flash::PrefillFlashTemplateCache tc(24ULL << 20);
    for (uint32_t q_off : {0u, 1024u, 16384u, 64512u, 130048u}) {
        for (bool fp8 : {false, true}) {
            banz_mme_flash::PrefillFlashConfig cfg{};
            cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u;
            cfg.t_q = 1024u; cfg.q_offset = q_off; cfg.t_kv = q_off + 1024u;
            cfg.use_fp8_mme = fp8;
            uint32_t bq0 = 0u, bk0 = 0u, bq1 = 0u, bk1 = 0u;
            const bool ok0 = banz_mme_flash::auto_pick_tile(mc, cfg, 0x1001000000ULL, 34ULL << 20, bq0, bk0);
            const bool ok1 = tc.pick_tile_cached(mc, cfg, 0x1001000000ULL, 34ULL << 20, bq1, bk1);
            REQUIRE(ok0 && ok1 && bq0 == bq1 && bk0 == bk1);
        }
    }

    // Fail-closed execution on unopened DirectScalCard (ACCEL_CNT=0 safe!).
    banz_mme_flash::PrefillFlashConfig cfg{};
    cfg.d_head = 256u; cfg.h_q = 16u; cfg.h_kv = 2u; cfg.t_q = 128u; cfg.t_kv = 2048u;
    cfg.bq_tokens = 128u; cfg.bk_tokens = 2048u; cfg.use_resident_template = true;
    banz_mme_flash::PrefillFlashBuffers buf{};
    buf.q_bf16_va = 0x200000000ULL; buf.k_va = 0x210000000ULL;
    buf.v_va = 0x220000000ULL; buf.out_bf16_va = 0x230000000ULL;
    std::string err;
    banz_mme_flash::ResidentReplayStats cs{};
    REQUIRE(!banz_mme_flash::execute_prefill_flash_resident(
        tc, card, mc, 0x6000100000ULL, cfg, buf, 0x1001000000ULL, 34ULL << 20, &cs, &err));
    REQUIRE(!err.empty() && cs.last_error == banz_mme_flash::FlashBuildError::kPrepareChainFailed);
    REQUIRE(tc.resident_hbm_bytes() == 0ULL && tc.entry_count() == 0u && !tc.has_quarantined());

    // Invalid config fails closed with typed kInvalidConfig BEFORE touching card.
    cfg.softmax_scale = -1.0f;
    REQUIRE(!banz_mme_flash::run_prefill_flash_sync(
        card, mc, 0x6000100000ULL, cfg, buf, 0x1001000000ULL, 34ULL << 20, &tc, &cs, &err));
    REQUIRE(cs.last_error == banz_mme_flash::FlashBuildError::kInvalidConfig);

    ++g_passed;
    std::printf("[PASS] 4 KiB PageAlignedHostBuffer, memoized pick_tile_cached parity, fail-closed API checks\n");
}

void test_opus_p1_context_guard_mme_hash_and_p2_fixes() {
    // 1. P1-1 (+ R2): Slot ownership context guard (`owner_scal` + non-zero `owner_instance_id`).
    int scal_tok_a = 1;
    int scal_tok_b = 2;
    const void* scal_a = &scal_tok_a;
    const void* scal_b = &scal_tok_b;
    REQUIRE(banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, scal_a, 7ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(nullptr, 0ULL, nullptr, 0ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(scal_a, 0ULL, scal_a, 0ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, nullptr, 7ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, scal_a, 0ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(nullptr, 7ULL, scal_a, 7ULL));
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, scal_b, 7ULL));
    // Reopened card where malloc reuses the exact same scal address: new `scal_instance_id`
    // blocks stale `unmap_host` and `free_prepared_chain`!
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, scal_a, 8ULL));

    // Normal ELF reload (`invalidate_tpc_icache()`) increments `kernel_epoch()` (triggering
    // `clear()` on next `execute_sync`) while leaving `scal_instance_id()` UNCHANGED so
    // `free_slot` still frees SCAL HBM and calls `unmap_host` with zero leak (Opus 5.5 R2).
    ge::DirectScalCard card;
    banz_mme_flash::PrefillFlashTemplateCache tc(24ULL << 20);
    const uint64_t e0 = card.kernel_epoch();
    const uint64_t id0 = card.scal_instance_id();
    REQUIRE(card.scal_handle() == nullptr && id0 == 0ULL);
    REQUIRE(!banz_mme_flash::detail::slot_matches_card_context(
        scal_a, 7ULL, card.scal_handle(), card.scal_instance_id()));
    card.invalidate_tpc_icache();
    REQUIRE(card.kernel_epoch() == e0 + 1ULL);
    REQUIRE(card.scal_instance_id() == id0); // Epoch-only bump does NOT alter SCAL instance id.
    const uint64_t live_id = 7ULL + (card.scal_instance_id() - id0);
    REQUIRE(banz_mme_flash::detail::slot_matches_card_context(scal_a, 7ULL, scal_a, live_id));
    tc.invalidate_mme_memo(&card);
    tc.invalidate_mme_memo();
    tc.clear(card);

    // 2. P1-2: In-place MME descriptor overwrite at identical cache address and `size()`.
    ge::MmeDescriptorCache mc;
    const ge::MmeShapeKey qk_key{1024u, 256u, 2048u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 1u};
    const ge::MmeShapeKey pv_key{1024u, 2048u, 256u, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, 1u};
    ge::MmeDescriptorTemplate qk_t{}, pv_t{};
    qk_t.key = qk_key;
    pv_t.key = pv_key;
    qk_t.descs.resize(2u);
    pv_t.descs.resize(2u);
    qk_t.dwords[17] = 0x11223344u;
    qk_t.descs[0].engine_id = 0u;
    qk_t.descs[0].dwords[42] = 0xAABBCCDDu;
    qk_t.descs[1].engine_id = 1u;
    pv_t.dwords[19] = 0x55667788u;
    pv_t.descs[0].dwords[11] = 0x0F1E2D3Cu;
    mc.insert(qk_t);
    mc.insert(pv_t);
    const size_t orig_size = mc.size();
    REQUIRE(orig_size == 2u);

    const uint64_t h_qk0 = banz_mme_flash::detail::hash_mme_descriptor_template(*mc.lookup(qk_key));
    const uint64_t h_pv0 = banz_mme_flash::detail::hash_mme_descriptor_template(*mc.lookup(pv_key));
    // Determinism check.
    REQUIRE(h_qk0 == banz_mme_flash::detail::hash_mme_descriptor_template(qk_t));
    REQUIRE(h_qk0 != h_pv0);

    auto check_mut_changes_hash = [&](auto mutator) {
        ge::MmeDescriptorTemplate mutated = qk_t;
        mutator(mutated);
        mc.insert(mutated);
        REQUIRE(mc.size() == orig_size); // Same cache address AND exact same size!
        auto got = mc.lookup(qk_key);
        REQUIRE(got.has_value());
        const uint64_t hm = banz_mme_flash::detail::hash_mme_descriptor_template(*got);
        REQUIRE(hm != h_qk0);
        return hm;
    };
    const uint64_t h_mut_dw   = check_mut_changes_hash([](auto& t) { t.dwords[17] ^= 1u; });
    const uint64_t h_mut_edw  = check_mut_changes_hash([](auto& t) { t.descs[0].dwords[42] ^= 0x80000000u; });
    const uint64_t h_mut_dc   = check_mut_changes_hash([](auto& t) { t.descs[0].delta_c = 4096; });
    const uint64_t h_mut_act  = check_mut_changes_hash([](auto& t) { t.descs[1].activation = 1u; });
    const uint64_t h_mut_eng  = check_mut_changes_hash([](auto& t) { t.descs[1].engine_id = 0u; });
    const uint64_t h_mut_da   = check_mut_changes_hash([](auto& t) { t.delta_a = -256; });
    const uint64_t h_mut_sob  = check_mut_changes_hash([](auto& t) { t.sob_addr_idx = 99u; });
    const uint64_t h_mut_cnt  = check_mut_changes_hash([](auto& t) { t.descs.resize(3u); });
    REQUIRE(h_mut_dw != h_mut_edw && h_mut_dc != h_mut_act && h_mut_eng != h_mut_da && h_mut_sob != h_mut_cnt);

    // Distinct `qk_desc_hash` / `pv_desc_hash` produce distinct `ResidentTemplateKey` map entries.
    banz_mme_flash::detail::ResidentTemplateKey k0{};
    k0.flash_kernel_va = 0x6000100000ULL;
    k0.sram_base_aligned = 0x1001000000ULL;
    k0.qk_desc_hash = h_qk0;
    k0.pv_desc_hash = h_pv0;
    k0.d_head = 256u; k0.h_q = 16u; k0.h_kv = 2u;
    k0.bq_tokens = 128u; k0.bk_tokens = 2048u; k0.num_tpc = 24u; k0.n_tiles = 8u;
    k0.kind = banz_mme_flash::detail::ResidentTemplateKind::kKvLoop;
    auto k_qk = k0; k_qk.qk_desc_hash = h_mut_dw;
    auto k_pv = k0; k_pv.pv_desc_hash = h_mut_edw;
    REQUIRE(!(k0 == k_qk) && !(k0 == k_pv) && !(k_qk == k_pv));
    std::unordered_map<banz_mme_flash::detail::ResidentTemplateKey, int,
                       banz_mme_flash::detail::ResidentTemplateKeyHash> kmap;
    kmap[k0] = 1; kmap[k_qk] = 2; kmap[k_pv] = 3;
    REQUIRE(kmap.size() == 3u && kmap[k0] == 1 && kmap[k_qk] == 2 && kmap[k_pv] == 3);

    // 3. P2-4: `count_active_tiles` saturates to UINT32_MAX without uint32 wrap.
    {
        uint32_t act = 0u, unm = 0u, tot = 0u;
        banz_mme_flash::detail::count_active_tiles(200000u, 200000u, 0u, 0u, false, 1u, 1u, act, unm, tot);
        const uint32_t umax = std::numeric_limits<uint32_t>::max();
        REQUIRE(tot == umax && act == umax && unm == umax);
        banz_mme_flash::detail::count_active_tiles(200000u, 200000u, 0u, 0u, true, 1u, 1u, act, unm, tot);
        REQUIRE(tot == umax && act == umax && unm == umax);
    }

    // 4. P2-5: `patch_tpc_chain_in_place` is NOT `noexcept` (it resizes scratch vectors).
    {
        banz_mme_flash::detail::TpcChainPatchTable pt{};
        banz_mme_flash::detail::TemplateDirtyState ds{};
        banz_mme_flash::detail::FlashPatchCallParams pp{};
        std::vector<std::array<uint32_t, banz_mme_flash::detail::kFlashTpcNumSrfs>> srfs;
        uint64_t mn = 0ULL, mx = 0ULL;
        static_assert(!noexcept(banz_mme_flash::detail::patch_tpc_chain_in_place(
                          nullptr, 0u, pt, ds, pp, srfs, mn, mx)),
                      "patch_tpc_chain_in_place allocates and must not be noexcept");
    }

    // 5. P2-7: `map_host_fallbacks` counter initialized to 0.
    banz_mme_flash::ResidentReplayStats st{};
    REQUIRE(st.map_host_fallbacks == 0ULL);

    ++g_passed;
    std::printf("[PASS] Opus 5.5 P1-1 (+R2) scal_instance_id guard, P1-2 MME FNV-1a key hash, P2-4/5/7 checks\n");
}

void bench_qwen4_64k_host_cpu() {
    // Realistic Qwen4-35B-A3B 64K prefill: T=65,536, chunk=1024 -> 64 chunks x 10 QSA layers = 640 calls.
    // Under 34 MiB BF16 SRAM budget: bq=128 (m_tile=1024), bk=2048 (32.6 MiB SRAM).
    constexpr uint32_t kSeqLen   = 65536u;
    constexpr uint32_t kChunk    = 1024u;
    constexpr uint32_t kLayers   = 10u;
    constexpr uint32_t kD        = 256u;
    constexpr uint32_t kHq       = 16u;
    constexpr uint32_t kHkv      = 2u;
    constexpr uint32_t kBq       = 128u;
    constexpr uint32_t kBk       = 2048u;
    constexpr uint32_t kNumTpc   = 24u;
    constexpr uint64_t kSramBase = 0x1001000000ULL;
    constexpr uint64_t kSramBudg = 34ULL << 20;
    constexpr uint64_t kFlashVa  = 0x6000100000ULL;
    const uint32_t n_chunks = kSeqLen / kChunk; // 64
    const uint32_t n_bq = kChunk / kBq;         // 8
    const auto sp = banz_mme_flash::FlashSramPlan::compute(
        kSramBase, kSramBudg, kD, kBq * (kHq / kHkv), kBk, false, false);
    REQUIRE(sp.valid);

    ge::MmeDescriptorTemplate qk_t{}, pv_t{};

    // Measure tile-pick speedup (640 calls): uncached vs memoized.
    ge::MmeDescriptorCache mc;
    for (uint32_t m : {128u, 256u, 512u, 1024u, 2048u}) {
        for (uint32_t bk : {128u, 256u, 512u, 1024u, 2048u, 4096u}) {
            ge::MmeDescriptorTemplate t1{}, t2{};
            t1.key = ge::MmeShapeKey{m, kD, bk, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 1u};
            t2.key = ge::MmeShapeKey{m, bk, kD, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, 1u};
            t1.descs.resize(6u);
            t2.descs.resize(6u);
            mc.insert(t1);
            mc.insert(t2);
        }
    }
    banz_mme_flash::PrefillFlashTemplateCache tc;
    uint32_t sink_bq = 0u, sink_bk = 0u;
    const auto tp0 = std::chrono::steady_clock::now();
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head = kD; cfg.h_q = kHq; cfg.h_kv = kHkv;
        cfg.t_q = kChunk; cfg.q_offset = ch * kChunk; cfg.t_kv = (ch + 1u) * kChunk;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            REQUIRE(banz_mme_flash::auto_pick_tile(mc, cfg, kSramBase, kSramBudg, sink_bq, sink_bk));
        }
    }
    const auto tp1 = std::chrono::steady_clock::now();
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head = kD; cfg.h_q = kHq; cfg.h_kv = kHkv;
        cfg.t_q = kChunk; cfg.q_offset = ch * kChunk; cfg.t_kv = (ch + 1u) * kChunk;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            REQUIRE(tc.pick_tile_cached(mc, cfg, kSramBase, kSramBudg, sink_bq, sink_bk));
        }
    }
    const auto tp2 = std::chrono::steady_clock::now();
    const double pick_uncached_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
    const double pick_cached_ms   = std::chrono::duration<double, std::milli>(tp2 - tp1).count();

    // Measure BEFORE: full legacy per-call ChainOpSpec + 24-TPC Static ECB build for 1 layer (x10 = 640 calls;
    // all 10 layers do identical CPU work, measuring 1 full 64K layer directly keeps CTest < 5 sec!).
    uint64_t legacy_bytes_1l = 0ULL;
    uint64_t total_tiles_1l = 0ULL;
    const auto tb0 = std::chrono::steady_clock::now();
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head = kD; cfg.h_q = kHq; cfg.h_kv = kHkv;
        cfg.t_q = kChunk; cfg.q_offset = ch * kChunk; cfg.t_kv = (ch + 1u) * kChunk;
        cfg.kv_format = banz_mme_flash::PrefillKvFormat::kInt4SwzLinear;
        cfg.bq_tokens = kBq; cfg.bk_tokens = kBk;
        banz_mme_flash::PrefillFlashBuffers buf{};
        buf.q_bf16_va = 0x300000000ULL; buf.k_va = 0x400000000ULL; buf.k_scales_va = 0x500000000ULL;
        buf.v_va = 0x600000000ULL; buf.v_scales_va = 0x700000000ULL; buf.out_bf16_va = 0x800000000ULL;
        const auto d = banz_mme_flash::detail::FlashResolvedDescriptors::build(cfg, buf, kFlashVa, sp, kBq, kBk, cfg.t_kv);

        std::vector<ge::ChainOpSpec> cur_ops;
        cur_ops.reserve(128u * 6u + 8u);
        uint32_t cur_tiles = 0u;
        for (uint32_t kh = 0u; kh < kHkv; ++kh) {
            for (uint32_t qb = 0u; qb < n_bq; ++qb) {
                const uint32_t qs = qb * kBq;
                const uint32_t ql = qs + kBq - 1u;
                const uint32_t bk_hi = (cfg.q_offset + ql + 1u + kBk - 1u) / kBk;
                if (cur_tiles > 0u && cur_tiles + bk_hi > 128u) {
                    auto img = build_mock_tpc_chain_image(cur_ops, kNumTpc, true);
                    legacy_bytes_1l += img.bytes.size();
                    cur_ops.clear();
                    cur_tiles = 0u;
                }
                banz_mme_flash::detail::emit_flash_kv_loop_ops(
                    cur_ops, nullptr, d, cfg, &qk_t, &pv_t,
                    kh, qs, ql, true, 0u, bk_hi, true, true, true,
                    cur_ops.empty() ? ge::ChainBarrierMode::kNone : ge::ChainBarrierMode::kWaitTpc,
                    nullptr, nullptr);
                cur_tiles += bk_hi;
                total_tiles_1l += bk_hi;
            }
        }
        if (!cur_ops.empty()) {
            auto img = build_mock_tpc_chain_image(cur_ops, kNumTpc, true);
            legacy_bytes_1l += img.bytes.size();
        }
    }
    const auto tb1 = std::chrono::steady_clock::now();
    const double legacy_64k_10l_ms =
        std::chrono::duration<double, std::milli>(tb1 - tb0).count() * double(kLayers);
    const double legacy_64k_10l_gib = double(legacy_bytes_1l * kLayers) / (1024.0 * 1024.0 * 1024.0);

    // Measure AFTER: one-time lazy build of canonical resident templates `{StageQ, 1, 2, 3, 4, 8, 16, 32}`
    // PLUS ALL 640 calls (64 chunks x ALL 10 QSA layers!) of real engine-major dirty-skip patching!
    struct SimSlot {
        MockTpcEcbImage                            img;
        banz_mme_flash::detail::TpcChainPatchTable pt;
        banz_mme_flash::detail::TemplateDirtyState dirty;
    };
    std::unordered_map<uint32_t, SimSlot> tmpls; // 0 = StageQ, n > 0 = kKvLoop(n)
    uint64_t resident_bytes = 0ULL;
    banz_mme_flash::ResidentReplayStats rstats{};
    std::vector<std::array<uint32_t, banz_mme_flash::detail::kFlashTpcNumSrfs>> scratch_srfs;
    std::vector<uint32_t> parts;

    const auto tr0 = std::chrono::steady_clock::now();
    uint64_t resident_tiles_10l = 0ULL;
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head = kD; cfg.h_q = kHq; cfg.h_kv = kHkv;
        cfg.t_q = kChunk; cfg.q_offset = ch * kChunk; cfg.t_kv = (ch + 1u) * kChunk;
        cfg.kv_format = banz_mme_flash::PrefillKvFormat::kInt4SwzLinear;
        cfg.bq_tokens = kBq; cfg.bk_tokens = kBk;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            banz_mme_flash::PrefillFlashBuffers buf{};
            buf.q_bf16_va   = 0x300000000ULL;
            buf.k_va        = 0x400000000ULL + uint64_t(l) * 0x04000000ULL;
            buf.k_scales_va = 0x500000000ULL + uint64_t(l) * 0x00400000ULL;
            buf.v_va        = 0x600000000ULL + uint64_t(l) * 0x04000000ULL;
            buf.v_scales_va = 0x700000000ULL + uint64_t(l) * 0x00400000ULL;
            buf.out_bf16_va = 0x800000000ULL;
            const auto d = banz_mme_flash::detail::FlashResolvedDescriptors::build(
                cfg, buf, kFlashVa, sp, kBq, kBk, cfg.t_kv);
            auto get_slot = [&](uint32_t n) -> SimSlot& {
                auto it = tmpls.find(n);
                if (it != tmpls.end()) {
                    ++rstats.template_hits;
                    return it->second;
                }
                SimSlot sl{};
                std::vector<ge::ChainOpSpec> sops;
                std::vector<banz_mme_flash::detail::FlashTpcOpMeta> metas;
                if (n == 0u) {
                    banz_mme_flash::detail::emit_flash_stage_q_op(
                        sops, &metas, d, cfg, 0u, 0u, ge::ChainBarrierMode::kNone);
                } else {
                    banz_mme_flash::detail::emit_flash_kv_loop_ops(
                        sops, &metas, d, cfg, &qk_t, &pv_t, 0u, 0u, 0u, false, 0u, n,
                        false, true, true, ge::ChainBarrierMode::kNone, nullptr, nullptr);
                }
                sl.img = build_mock_tpc_chain_image(sops, kNumTpc, true);
                REQUIRE(banz_mme_flash::detail::scan_tpc_chain_patch_table(
                    sl.img.bytes.data(), sl.img.bytes.size(),
                    sl.img.stat_chunks, sl.img.eng_off_chunks, kNumTpc, sops, metas, sl.pt));
                resident_bytes += sl.img.bytes.size();
                ++rstats.template_builds;
                return tmpls.emplace(n, std::move(sl)).first->second;
            };

            for (uint32_t kh = 0u; kh < kHkv; ++kh) {
                for (uint32_t qb = 0u; qb < n_bq; ++qb) {
                    const uint32_t qs = qb * kBq;
                    const uint32_t ql = qs + kBq - 1u;
                    const uint32_t n_act = (cfg.q_offset + ql + 1u + kBk - 1u) / kBk;
                    uint64_t mind = 0ULL, maxd = 0ULL;
                    {
                        auto& sq = get_slot(0u);
                        banz_mme_flash::detail::FlashPatchCallParams pp{&d, &cfg, kh, qs, ql, true, 0u, false, false};
                        REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                            sq.img.bytes.data(), sq.img.bytes.size(), sq.pt, sq.dirty,
                            pp, scratch_srfs, mind, maxd, nullptr, nullptr, &rstats));
                    }
                    banz_mme_flash::detail::decompose_flash_tile_count(n_act, 32u, parts);
                    uint32_t sub_lo = 0u;
                    for (size_t pi = 0u; pi < parts.size(); ++pi) {
                        const uint32_t n = parts[pi];
                        auto& sl = get_slot(n);
                        banz_mme_flash::detail::FlashPatchCallParams pp{
                            &d, &cfg, kh, qs, ql, true, sub_lo, (pi == 0u), (pi + 1u == parts.size())};
                        REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                            sl.img.bytes.data(), sl.img.bytes.size(), sl.pt, sl.dirty,
                            pp, scratch_srfs, mind, maxd, nullptr, nullptr, &rstats));
                        sub_lo += n;
                        resident_tiles_10l += n;
                    }
                }
            }
        }
    }
    const auto tr1 = std::chrono::steady_clock::now();
    const double resident_cold_ms = std::chrono::duration<double, std::milli>(tr1 - tr0).count();

    // Measure warm replay (templates already resident, prompt #2 at 64K!)
    const auto tw0 = std::chrono::steady_clock::now();
    for (uint32_t ch = 0u; ch < n_chunks; ++ch) {
        banz_mme_flash::PrefillFlashConfig cfg{};
        cfg.d_head = kD; cfg.h_q = kHq; cfg.h_kv = kHkv;
        cfg.t_q = kChunk; cfg.q_offset = ch * kChunk; cfg.t_kv = (ch + 1u) * kChunk;
        cfg.kv_format = banz_mme_flash::PrefillKvFormat::kInt4SwzLinear;
        cfg.bq_tokens = kBq; cfg.bk_tokens = kBk;
        for (uint32_t l = 0u; l < kLayers; ++l) {
            banz_mme_flash::PrefillFlashBuffers buf{};
            buf.q_bf16_va   = 0x300000000ULL;
            buf.k_va        = 0x400000000ULL + uint64_t(l) * 0x04000000ULL;
            buf.k_scales_va = 0x500000000ULL + uint64_t(l) * 0x00400000ULL;
            buf.v_va        = 0x600000000ULL + uint64_t(l) * 0x04000000ULL;
            buf.v_scales_va = 0x700000000ULL + uint64_t(l) * 0x00400000ULL;
            buf.out_bf16_va = 0x800000000ULL;
            const auto d = banz_mme_flash::detail::FlashResolvedDescriptors::build(
                cfg, buf, kFlashVa, sp, kBq, kBk, cfg.t_kv);
            for (uint32_t kh = 0u; kh < kHkv; ++kh) {
                for (uint32_t qb = 0u; qb < n_bq; ++qb) {
                    const uint32_t qs = qb * kBq;
                    const uint32_t ql = qs + kBq - 1u;
                    const uint32_t n_act = (cfg.q_offset + ql + 1u + kBk - 1u) / kBk;
                    uint64_t mind = 0ULL, maxd = 0ULL;
                    {
                        auto& sq = tmpls.at(0u);
                        banz_mme_flash::detail::FlashPatchCallParams pp{&d, &cfg, kh, qs, ql, true, 0u, false, false};
                        REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                            sq.img.bytes.data(), sq.img.bytes.size(), sq.pt, sq.dirty,
                            pp, scratch_srfs, mind, maxd));
                    }
                    banz_mme_flash::detail::decompose_flash_tile_count(n_act, 32u, parts);
                    uint32_t sub_lo = 0u;
                    for (size_t pi = 0u; pi < parts.size(); ++pi) {
                        const uint32_t n = parts[pi];
                        auto& sl = tmpls.at(n);
                        banz_mme_flash::detail::FlashPatchCallParams pp{
                            &d, &cfg, kh, qs, ql, true, sub_lo, (pi == 0u), (pi + 1u == parts.size())};
                        REQUIRE(banz_mme_flash::detail::patch_tpc_chain_in_place(
                            sl.img.bytes.data(), sl.img.bytes.size(), sl.pt, sl.dirty,
                            pp, scratch_srfs, mind, maxd));
                        sub_lo += n;
                    }
                }
            }
        }
    }
    const auto tw1 = std::chrono::steady_clock::now();
    const double resident_warm_ms = std::chrono::duration<double, std::milli>(tw1 - tw0).count();

    REQUIRE(resident_tiles_10l == total_tiles_1l * kLayers);
    REQUIRE(rstats.template_builds <= 8u); // StageQ + at most {1,2,3,4,8,16,32} = 8 templates total!
    const double res_mib = double(resident_bytes) / (1024.0 * 1024.0);
    const double speedup_cold = legacy_64k_10l_ms / std::max(0.001, resident_cold_ms);
    const double speedup_warm = legacy_64k_10l_ms / std::max(0.001, resident_warm_ms);
    const double skip_pct = 100.0 * double(rstats.tensor_patches_skipped) /
                            std::max(1.0, double(rstats.tensor_patches_applied + rstats.tensor_patches_skipped));
    REQUIRE(speedup_warm > 5.0);
    REQUIRE(res_mib < 10.0); // Single-slot total < 10 MiB (2x ping-pong < 20 MiB <= 24 MiB budget)!

    std::printf("[BENCH] Qwen4-64K (640 calls, %llu active tiles, bq=%u bk=%u):\n",
                static_cast<unsigned long long>(resident_tiles_10l), kBq, kBk);
    std::printf("[BENCH]   tile_pick 640x : uncached=%.2f ms -> cached=%.2f ms (%.1fx)\n",
                pick_uncached_ms, pick_cached_ms,
                pick_uncached_ms / std::max(0.001, pick_cached_ms));
    std::printf("[BENCH]   ECB alloc/gen  : legacy=%.2f GiB -> resident=%.2f MiB (1x, %.2f MiB 2x) across %llu templates (hits=%llu)\n",
                legacy_64k_10l_gib, res_mib, res_mib * 2.0,
                static_cast<unsigned long long>(rstats.template_builds),
                static_cast<unsigned long long>(rstats.template_hits));
    std::printf("[BENCH]   host CPU time  : legacy=%.1f ms -> resident_cold=%.1f ms (%.1fx) | resident_warm=%.1f ms (%.1fx)\n",
                legacy_64k_10l_ms, resident_cold_ms, speedup_cold, resident_warm_ms, speedup_warm);
    std::printf("[BENCH]   tensor dirty   : applied=%llu skipped=%llu (%.1f%% skipped) | srf_applied=%llu\n",
                static_cast<unsigned long long>(rstats.tensor_patches_applied),
                static_cast<unsigned long long>(rstats.tensor_patches_skipped),
                skip_pct,
                static_cast<unsigned long long>(rstats.srf_patches_applied));

    ++g_passed;
    std::printf("[PASS] Qwen4-64K host CPU benchmark (cold %.1fx, warm %.1fx, %.2f MiB resident HBM)\n",
                speedup_cold, speedup_warm, res_mib);
}

} // namespace

int main() {
    std::printf("=== Banz F1 Resident FlashAttention Template Test Suite (Fable W2 #14) ===\n");
    test_count_active_tiles_o1_parity();
    test_radix_decomposition_and_keys();
    test_bit_exact_patching_and_fail_closed_scanner();
    test_aligned_buf_memo_and_fail_closed_api();
    test_opus_p1_context_guard_mme_hash_and_p2_fixes();
    bench_qwen4_64k_host_cpu();
    std::printf("=== ALL %d/6 TESTS PASSED (0 FAILURES) ===\n", g_passed);
    return 0;
}
