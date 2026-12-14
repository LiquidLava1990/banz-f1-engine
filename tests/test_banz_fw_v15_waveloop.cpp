// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for fw_v1.5 single-op9 wave loop (`WaveMmeOp9ChainSpec::wave_loop_single_op9`):
//   1) fw_v1.5 ABI constants (WAVE_LOOP bit 4, EVEN_ODD bit 5, V15 mask) + placeholder SHA-256 stamps
//   2) wave_loop_single_op9=true (normal + even_odd_2mme) -> exactly 1 op9 per engine per wave,
//      ECB shrink vs the per-slot stream (U=16 and U=128), per-engine verifier, WAIT_SOB / shared SOB wiring
//   3) Fail-closed rejections (no ABI v5, no skip_static_desc_for_v5_dyn, flag mismatches, inter_eb_all_slots)
//   4) wave_loop_single_op9=false stays the exact fw_v1.4 per-slot stream (structure + determinism digest)
//   5) encode_wave_op9_ctrl_block accepts V15 flags only with wave_loop_single_op9=true

#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"

#include <array>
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

constexpr uint32_t kCtrlEng0      = 0x41000000u;
constexpr uint32_t kCtrlEng1      = 0x41000080u;
constexpr uint64_t kActiveSlotsVa = 0x41002000ULL;
constexpr uint64_t kTierTableVa   = 0x240000000ULL;
constexpr uint8_t  kWaveEpoch     = 7u;

struct ParsedOp9Stream {
    std::vector<uint32_t> slots;
    std::vector<uint32_t> word0s;
    std::vector<uint32_t> ctrl_addrs;
    uint32_t              static_desc_cnt = 0u;
    std::vector<uint64_t> msg_sob_addrs;
    uint32_t              wait_fences = 0u;
};

void parse_qman_payload(const std::vector<uint8_t>& img, const ge::EngCmdStaticDescV2& sd, ParsedOp9Stream& out) {
    size_t qp = 0u;
    while (qp + 8u <= sd.size) {
        uint32_t qw0 = 0u, qw1 = 0u;
        std::memcpy(&qw0, img.data() + sd.addr_offset + qp, 4u);
        std::memcpy(&qw1, img.data() + sd.addr_offset + qp + 4u, 4u);
        const uint32_t qop = (qw1 >> 24) & 0x1Fu;
        if (qop == ge::kQmanMsgLong && qp + 16u <= sd.size) {
            uint32_t lo = 0u, hi = 0u;
            std::memcpy(&lo, img.data() + sd.addr_offset + qp + 8u, 4u);
            std::memcpy(&hi, img.data() + sd.addr_offset + qp + 12u, 4u);
            if (qw0 == 0x80000001u) {
                out.msg_sob_addrs.push_back((static_cast<uint64_t>(hi) << 32) | lo);
            }
            qp += 16u;
        } else if (qop == ge::kQmanWregBulk) {
            qp += 8u + static_cast<size_t>(qw0 & 0xFFFFu) * 8u;
        } else {
            if (qop == ge::kQmanFence) ++out.wait_fences;
            qp += 8u;
        }
    }
}

ParsedOp9Stream parse_mme_engine_stream(const std::vector<uint8_t>& img,
                                        uint16_t stat_chunks,
                                        uint16_t eng_off_chunks,
                                        uint32_t eng) {
    ParsedOp9Stream out{};
    const size_t per_eng = static_cast<size_t>(eng_off_chunks) * ge::kEcbChunkBytes;
    const size_t base    = static_cast<size_t>(stat_chunks) * ge::kEcbChunkBytes +
                           static_cast<size_t>(eng) * per_eng;
    size_t pos = 4u;
    while (pos < per_eng) {
        uint32_t w0 = 0u;
        std::memcpy(&w0, img.data() + base + pos, 4u);
        const uint32_t op = w0 & 0xFu;
        if (op == ge::kEcbNop) {
            ge::EngCmdNop nop{};
            std::memcpy(&nop, img.data() + base + pos, sizeof(nop));
            pos += 4u + static_cast<size_t>(nop.padding) * 4u;
        } else if (op == ge::kEcbStaticDescV2) {
            ++out.static_desc_cnt;
            ge::EngCmdStaticDescV2 sd{};
            std::memcpy(&sd, img.data() + base + pos, sizeof(sd));
            parse_qman_payload(img, sd, out);
            pos += sizeof(sd);
        } else if (op == ge::kEcbCmdBanzMoeExec) {
            uint32_t w1 = 0u;
            std::memcpy(&w1, img.data() + base + pos + 4u, 4u);
            out.word0s.push_back(w0);
            out.slots.push_back((w0 >> 16) & 0xFFu);
            out.ctrl_addrs.push_back(w1);
            pos += 8u;
        } else {
            break;
        }
    }
    return out;
}

ge::TpcLaunchParams make_dummy_tpc() {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = 0x6000100000ULL;
    p.grid_size[0]       = 24u;
    p.box_size[0]        = 1u;
    p.tensors            = {
        ge::make_tpc_tensor_2d(0x10000000ULL, ge::kTpcDtBf16, 128u, 1u),
        ge::make_tpc_tensor_2d(0x20000000ULL, ge::kTpcDtBf16, 128u, 1u),
    };
    return p;
}

uint64_t fnv1a64(const std::vector<uint8_t>& b) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (uint8_t v : b) {
        h ^= v;
        h *= 0x100000001b3ULL;
    }
    return h;
}

// Builds the V5_DYN_PATCH tier-template op9 wave spec used by every case (fw_v1.4 Case C shape).
ge::WaveMmeOp9ChainSpec make_spec(const ge::MmeDescriptorTemplate& tmpl, uint32_t U,
                                  bool even_odd, bool wave_loop) {
    ge::WaveMmeOp9ChainSpec spec{};
    spec.mme_tmpl                    = &tmpl;
    spec.abi_version                 = 5u;
    spec.use_abi_v5                  = true;
    spec.ctrl_core_addr              = kCtrlEng0;
    spec.eng_ctrl_core_addrs         = {kCtrlEng0, kCtrlEng1};
    spec.wave_epoch                  = kWaveEpoch;
    spec.active_slots_hbm_va         = kActiveSlotsVa;
    spec.tier_tmpl_table_va          = kTierTableVa;
    spec.v5_flags                    = ge::kBanzMoeCtrlFlagTelem | ge::kBanzMoeCtrlFlagV5EarlyNoop |
                                       ge::kBanzMoeCtrlFlagV5DynPatch |
                                       (wave_loop ? ge::kBanzMoeCtrlFlagV5WaveLoop : 0u) |
                                       ((wave_loop && even_odd) ? ge::kBanzMoeCtrlFlagV5EvenOdd : 0u);
    spec.skip_static_desc_for_v5_dyn = true;
    spec.even_odd_2mme               = even_odd;
    spec.wave_loop_single_op9        = wave_loop;
    for (uint32_t s = 0u; s < U; ++s) {
        spec.slot_bufs.push_back({0x80000000ULL + s * 2048ULL, 0x90000000ULL + s * 4096ULL,
                                  0ULL, false, nullptr, 8u});
    }
    return spec;
}

// TPC -> op9 wave -> TPC chain (WAIT_SOB on the wave, MME SOB signal consumed by the trailing TPC).
bool compile_wave(const ge::WaveMmeOp9ChainSpec& spec, ge::CompiledChainImages& out, std::string& err) {
    ge::ChainOpSpec tpc_pre{};
    tpc_pre.engine_group = ge::kScalGroupTpc;
    tpc_pre.kind         = ge::ChainOpKind::kNormal;
    tpc_pre.wait_before  = ge::ChainBarrierMode::kNone;
    tpc_pre.signal_after = true;
    tpc_pre.tpc          = make_dummy_tpc();

    ge::ChainOpSpec op_mme{};
    op_mme.engine_group = ge::kScalGroupMme;
    op_mme.kind         = ge::ChainOpKind::kWaveMmeOp9;
    op_mme.wait_before  = ge::ChainBarrierMode::kWaitTpc;
    op_mme.signal_after = true;
    op_mme.wave_op9     = &spec;

    ge::ChainOpSpec tpc_post{};
    tpc_post.engine_group = ge::kScalGroupTpc;
    tpc_post.kind         = ge::ChainOpKind::kNormal;
    tpc_post.wait_before  = ge::ChainBarrierMode::kWaitMme;
    tpc_post.signal_after = true;
    tpc_post.tpc          = make_dummy_tpc();

    ge::ChainSyncConfig sync_cfg{};
    return ge::compile_chain_images({tpc_pre, op_mme, tpc_post}, sync_cfg, {}, out, &err);
}

bool compile_fails(const ge::WaveMmeOp9ChainSpec& spec, std::string& err) {
    ge::CompiledChainImages img{};
    err.clear();
    return !compile_wave(spec, img, err) && !err.empty();
}

ge::NativeMmeCompileResult make_tmpl() {
    ge::MmeShapeKey key{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
    ge::NativeMmeOptions mopts{};
    mopts.geometry                  = ge::MmeGeometry::Wide4x1;
    mopts.single_engine_independent = true;
    return ge::compile_gaudi2_mme_descriptor(key, mopts);
}

void test_fw_v15_constants() {
    CHECK(ge::kBanzMoeCtrlFlagV5WaveLoop == (1u << 4));
    CHECK(ge::kBanzMoeCtrlFlagV5EvenOdd == (1u << 5));
    CHECK((ge::kBanzMoeCtrlFlagsV5Mask & (ge::kBanzMoeCtrlFlagV5WaveLoop | ge::kBanzMoeCtrlFlagV5EvenOdd)) == 0u);
    CHECK(ge::kBanzMoeCtrlFlagsV15Mask ==
          (ge::kBanzMoeCtrlFlagsV5Mask | ge::kBanzMoeCtrlFlagV5WaveLoop | ge::kBanzMoeCtrlFlagV5EvenOdd));
    CHECK(std::strlen(ge::kFwV15Sha256) == 64u && std::strlen(ge::kFwV15CaveSha256) == 64u);
    CHECK(std::string(ge::kFwV15Sha256) != ge::kFwV14Sha256);
    CHECK(std::string(ge::kFwV15CaveSha256) != ge::kFwV14CaveSha256);
    const bool stamped = std::string(ge::kFwV15Sha256) != std::string(64u, '0');
    std::printf("[PASS] (1) fw_v1.5 flag bits 4/5 + V15 mask verified (SHA-256 %s)\n",
                stamped ? "stamped" : "PLACEHOLDER, Coordinator must stamp after build_fw_v15.sh");
}

void test_wave_loop_single_op9(const ge::MmeDescriptorTemplate& tmpl) {
    for (uint32_t U : {16u, 128u}) {
        std::string err;
        const auto per_slot = make_spec(tmpl, U, false, false);
        const auto looped   = make_spec(tmpl, U, false, true);
        ge::CompiledChainImages base{}, wl{};
        CHECK(compile_wave(per_slot, base, err));
        CHECK(compile_wave(looped, wl, err));

        const auto b0 = parse_mme_engine_stream(base.mme_img, base.mme_stat_chunks, base.mme_eng_off_chunks, 0u);
        const auto s0 = parse_mme_engine_stream(wl.mme_img, wl.mme_stat_chunks, wl.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(wl.mme_img, wl.mme_stat_chunks, wl.mme_eng_off_chunks, 1u);

        // ECB shrink: U op9 cmds/engine -> exactly 1 op9 cmd/engine, never a larger image.
        CHECK(b0.slots.size() == U);
        CHECK(s0.slots.size() == 1u && s1.slots.size() == 1u);
        CHECK(wl.mme_img.size() <= base.mme_img.size());
        CHECK(s0.static_desc_cnt == 2u && s1.static_desc_cnt == 2u); // pre + post only
        for (const auto* s : {&s0, &s1}) {
            const uint32_t w0 = s->word0s[0];
            CHECK(s->slots[0] == 0u);
            CHECK((w0 & 0xFu) == ge::kEcbCmdBanzMoeExec);
            CHECK((w0 & ge::kBanzMoeW0WaitSobBit) != 0u);  // fresh wave waits on the TPC SOB
            CHECK((w0 & ge::kBanzMoeW0InterEbBit) == 0u);
            CHECK((w0 & (ge::kBanzMoeW0SwtcBit | ge::kBanzMoeW0YieldBit)) == 0u);
            CHECK(((w0 >> 24) & 0xFFu) == kWaveEpoch);
        }
        CHECK(((s0.word0s[0] >> 8) & 0xFFu) == 0u && ((s1.word0s[0] >> 8) & 0xFFu) == 1u);
        CHECK(s0.ctrl_addrs[0] == kCtrlEng0 && s1.ctrl_addrs[0] == kCtrlEng1);

        // Shared wave-completion SOB (+1 from each engine) and WAIT_SOB binding carry the WAVE_LOOP flag.
        CHECK(s0.msg_sob_addrs.size() == 1u && s1.msg_sob_addrs.size() == 1u);
        CHECK(s0.msg_sob_addrs[0] == s1.msg_sob_addrs[0]);
        CHECK(wl.wave_op9_bindings.size() == 1u && wl.wave_op9_bindings[0].wait_sob);
        CHECK((wl.wave_op9_bindings[0].v5_flags & ge::kBanzMoeCtrlFlagV5WaveLoop) != 0u);
        CHECK(wl.wave_op9_bindings[0].num_slots == U);

        // Per-engine verifier: wave-loop image passes with {1,1}; per-slot image fails the wave-loop gate.
        CHECK(ge::verify_chain_mme_op9_ecb_image_per_eng(
            wl.mme_img, wl.mme_stat_chunks, wl.mme_eng_off_chunks, 2u, {1u, 1u}, 5u, &err,
            /*allow_v5_dyn_standalone_op9=*/true, /*even_odd_2mme=*/false, /*wave_loop_single_op9=*/true));
        CHECK(!ge::verify_chain_mme_op9_ecb_image_per_eng(
            base.mme_img, base.mme_stat_chunks, base.mme_eng_off_chunks, 2u, {U, U}, 5u, &err,
            true, false, /*wave_loop_single_op9=*/true));
        CHECK(!ge::verify_chain_mme_op9_ecb_image_per_eng(
            wl.mme_img, wl.mme_stat_chunks, wl.mme_eng_off_chunks, 2u, {U, U}, 5u, &err, true, false, true));
        std::printf("    U=%u: op9 cmds/eng %zu -> %zu, MME ECB image %zu B -> %zu B\n",
                    U, b0.slots.size(), s0.slots.size(), base.mme_img.size(), wl.mme_img.size());
    }
    std::printf("[PASS] (2a) wave_loop_single_op9 normal: 1 op9/engine/wave (U=16, U=128) verified\n");
}

void test_wave_loop_even_odd(const ge::MmeDescriptorTemplate& tmpl) {
    for (uint32_t U : {16u, 7u, 2u}) {
        std::string err;
        const auto spec = make_spec(tmpl, U, true, true);
        ge::CompiledChainImages eo{};
        CHECK(compile_wave(spec, eo, err));
        const auto s0 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 1u);
        CHECK(s0.slots.size() == 1u && s1.slots.size() == 1u);
        CHECK(s0.slots[0] == 0u && s1.slots[0] == 1u);
        CHECK((s0.word0s[0] & ge::kBanzMoeW0WaitSobBit) != 0u && (s1.word0s[0] & ge::kBanzMoeW0WaitSobBit) != 0u);
        CHECK(s0.msg_sob_addrs.size() == 1u && s1.msg_sob_addrs.size() == 1u);
        CHECK(s0.msg_sob_addrs[0] == s1.msg_sob_addrs[0]);
        CHECK((eo.wave_op9_bindings[0].v5_flags & ge::kBanzMoeCtrlFlagV5EvenOdd) != 0u);
        CHECK(ge::verify_chain_mme_op9_ecb_image_per_eng(
            eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 2u, {1u, 1u}, 5u, &err,
            true, /*even_odd_2mme=*/true, /*wave_loop_single_op9=*/true));
    }
    // U == 1: engine 1 has no slot, so it emits no op9 and waits through the QMAN fence (fw_v1.4 rule).
    {
        std::string err;
        const auto spec = make_spec(tmpl, 1u, true, true);
        ge::CompiledChainImages eo{};
        CHECK(compile_wave(spec, eo, err));
        const auto s0 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 1u);
        CHECK(s0.slots.size() == 1u && s1.slots.empty());
        CHECK(s1.wait_fences >= 1u);
        CHECK(ge::verify_chain_mme_op9_ecb_image_per_eng(
            eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 2u, {1u, 0u}, 5u, &err, true, true, true));
    }
    std::printf("[PASS] (2b) wave_loop_single_op9 + even_odd_2mme: eng0 slot 0, eng1 slot 1, 1 op9 each (U=16/7/2/1)\n");
}

void test_wave_loop_fail_closed(const ge::MmeDescriptorTemplate& tmpl) {
    std::string err;
    {   // No ABI v5 (v5 fields cleared so the dedicated wave-loop gate is the one that fires).
        auto s = make_spec(tmpl, 8u, false, true);
        s.use_abi_v5 = false;
        s.abi_version = 4u;
        s.v5_flags = 0u;
        s.active_slots_hbm_va = 0ULL;
        s.tier_tmpl_table_va = 0ULL;
        s.skip_static_desc_for_v5_dyn = false;
        CHECK(compile_fails(s, err));
        CHECK(err.find("wave_loop_single_op9") != std::string::npos);
    }
    {   // ABI v5 but no skip_static_desc_for_v5_dyn.
        auto s = make_spec(tmpl, 8u, false, true);
        s.skip_static_desc_for_v5_dyn = false;
        CHECK(compile_fails(s, err));
        CHECK(err.find("skip_static_desc_for_v5_dyn") != std::string::npos);
    }
    {   // wave_loop_single_op9 without the WAVE_LOOP ctrl flag.
        auto s = make_spec(tmpl, 8u, false, true);
        s.v5_flags &= ~ge::kBanzMoeCtrlFlagV5WaveLoop;
        CHECK(compile_fails(s, err));
    }
    {   // EVEN_ODD flag without even_odd_2mme, and even_odd_2mme without the EVEN_ODD flag.
        auto s = make_spec(tmpl, 8u, false, true);
        s.v5_flags |= ge::kBanzMoeCtrlFlagV5EvenOdd;
        CHECK(compile_fails(s, err));
        auto t = make_spec(tmpl, 8u, true, true);
        t.v5_flags &= ~ge::kBanzMoeCtrlFlagV5EvenOdd;
        CHECK(compile_fails(t, err));
    }
    {   // WAVE_LOOP ctrl flag while wave_loop_single_op9=false (per-slot op9s would each loop the wave).
        auto s = make_spec(tmpl, 8u, false, false);
        s.v5_flags |= ge::kBanzMoeCtrlFlagV5WaveLoop;
        CHECK(compile_fails(s, err));
    }
    {   // inter_eb_all_slots cannot be honoured by the firmware loop.
        auto s = make_spec(tmpl, 8u, false, true);
        s.inter_eb_all_slots = true;
        CHECK(compile_fails(s, err));
        CHECK(err.find("inter_eb_all_slots") != std::string::npos);
    }
    {   // Shared gate called directly.
        auto s = make_spec(tmpl, 8u, false, true);
        std::string why;
        CHECK(ge::validate_wave_loop_single_op9(s, s.v5_flags, &why));
        CHECK(!ge::validate_wave_loop_single_op9(s, s.v5_flags & ~ge::kBanzMoeCtrlFlagV5DynPatch, &why));
        CHECK(why.find("kBanzMoeCtrlFlagV5DynPatch") != std::string::npos);
    }
    std::printf("[PASS] (3) wave_loop_single_op9 fail-closed rejections verified\n");
}

void test_wave_loop_false_is_fw_v14(const ge::MmeDescriptorTemplate& tmpl) {
    for (bool even_odd : {false, true}) {
        std::string err;
        const auto spec_a = make_spec(tmpl, 16u, even_odd, false);
        ge::WaveMmeOp9ChainSpec spec_b = spec_a;
        spec_b.wave_loop_single_op9 = false; // explicit default
        ge::CompiledChainImages a{}, b{};
        CHECK(compile_wave(spec_a, a, err));
        CHECK(compile_wave(spec_b, b, err));
        CHECK(a.mme_img == b.mme_img && a.tpc_img == b.tpc_img);

        // Exact fw_v1.4 per-slot structure (test_banz_fw_v14_even_odd Case C).
        const auto s0 = parse_mme_engine_stream(a.mme_img, a.mme_stat_chunks, a.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(a.mme_img, a.mme_stat_chunks, a.mme_eng_off_chunks, 1u);
        const uint32_t per_eng = even_odd ? 8u : 16u;
        CHECK(s0.slots.size() == per_eng && s1.slots.size() == per_eng);
        CHECK(s0.static_desc_cnt == 2u && s1.static_desc_cnt == 2u);
        for (uint32_t i = 0u; i < per_eng; ++i) {
            CHECK(s0.slots[i] == (even_odd ? 2u * i : i));
            CHECK(s1.slots[i] == (even_odd ? 2u * i + 1u : i));
            CHECK(((s0.word0s[i] & ge::kBanzMoeW0WaitSobBit) != 0u) == (i == 0u));
            CHECK(((s1.word0s[i] & ge::kBanzMoeW0WaitSobBit) != 0u) == (i == 0u));
        }
        CHECK((a.wave_op9_bindings[0].v5_flags &
               (ge::kBanzMoeCtrlFlagV5WaveLoop | ge::kBanzMoeCtrlFlagV5EvenOdd)) == 0u);
        CHECK(ge::verify_chain_mme_op9_ecb_image_per_eng(
            a.mme_img, a.mme_stat_chunks, a.mme_eng_off_chunks, 2u, {per_eng, per_eng}, 5u, &err,
            true, even_odd));
        std::printf("    wave_loop=false even_odd=%d: MME_IMG_FNV1A64=0x%016llx (compare with a fw_v1.4-era build)\n",
                    even_odd ? 1 : 0, static_cast<unsigned long long>(fnv1a64(a.mme_img)));
    }
    std::printf("[PASS] (4) wave_loop_single_op9=false keeps the fw_v1.4 per-slot stream\n");
}

void test_encode_ctrl_block_flags(const ge::MmeDescriptorTemplate& tmpl) {
    ge::WaveOp9CtrlBlockV4Raw base{};
    base.num_experts = 256u;
    base.num_slots   = 16u;
    base.flags       = static_cast<uint16_t>(ge::kBanzMoeCtrlFlagTelem);
    constexpr uint32_t kDynCfgCore = 0x41003000u;

    std::vector<uint8_t> bytes;
    std::string err;
    const auto looped = make_spec(tmpl, 16u, true, true);
    CHECK(ge::encode_wave_op9_ctrl_block(base, looped, bytes, 0ULL, 0u, 0u, kDynCfgCore, &err));
    CHECK(bytes.size() == ge::kBanzArcCtrlBlockStrideV5);
    uint16_t flags = 0u;
    if (bytes.size() >= 0x28u) std::memcpy(&flags, bytes.data() + 0x26u, sizeof(flags));
    CHECK((flags & ge::kBanzMoeCtrlFlagV5WaveLoop) != 0u && (flags & ge::kBanzMoeCtrlFlagV5EvenOdd) != 0u);

    auto stray = make_spec(tmpl, 16u, false, false);
    stray.v5_flags |= ge::kBanzMoeCtrlFlagV5WaveLoop;
    CHECK(!ge::encode_wave_op9_ctrl_block(base, stray, bytes, 0ULL, 0u, 0u, kDynCfgCore, &err));

    auto no_flag = make_spec(tmpl, 16u, false, true);
    no_flag.v5_flags &= ~ge::kBanzMoeCtrlFlagV5WaveLoop;
    CHECK(!ge::encode_wave_op9_ctrl_block(base, no_flag, bytes, 0ULL, 0u, 0u, kDynCfgCore, &err));
    std::printf("[PASS] (5) encode_wave_op9_ctrl_block V15 flag gate verified\n");
}

} // namespace

int main() {
    test_fw_v15_constants();
    const auto mres = make_tmpl();
    CHECK(mres.ok);
    if (mres.ok) {
        test_wave_loop_single_op9(mres.tmpl);
        test_wave_loop_even_odd(mres.tmpl);
        test_wave_loop_fail_closed(mres.tmpl);
        test_wave_loop_false_is_fw_v14(mres.tmpl);
        test_encode_ctrl_block_flags(mres.tmpl);
    }
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
