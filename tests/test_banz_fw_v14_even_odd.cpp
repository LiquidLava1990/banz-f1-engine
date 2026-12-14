// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for Monster M1:
//   1) native_mme_desc single_engine_independent Wide4x1 (n_step=512, eng_col=0, a_reused=1)
//   2) validate_gaudi2_mme_desc(..., single_engine_independent=true/false)
//   3) compile_chain_images even_odd_2mme (Static ECB & V5_DYN_PATCH, U=1/7/8/16, shared SOB)
//   4) fw_v1.4 SHA-256 constants registered in engine/include/banz/hw_direct_scal.hpp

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

struct ParsedOp9Stream {
    std::vector<uint32_t> slots;
    std::vector<uint32_t> word0s;
    std::vector<uint32_t> ctrl_addrs;
    uint32_t              static_desc_cnt = 0u;
    std::vector<uint64_t> msg_sob_addrs;
    std::vector<uint32_t> msg_sob_vals;
    uint32_t              wait_fences = 0u;
};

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
                        out.msg_sob_vals.push_back(qw0);
                    }
                    qp += 16u;
                } else if (qop == ge::kQmanWregBulk) {
                    qp += 8u + static_cast<size_t>(qw0 & 0xFFFFu) * 8u;
                } else if (qop == ge::kQmanFence) {
                    ++out.wait_fences;
                    qp += 8u;
                } else {
                    qp += 8u;
                }
            }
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

void test_fw_sha_constants() {
    CHECK(std::string(ge::kFwV13Sha256) ==
          "c715d22ad5f3357c907acfa0c596a71ce3ce7f149fcc0a8390fa6c3e8366caf0");
    CHECK(std::string(ge::kFwV13CaveSha256) ==
          "1b501aa701a4ac6357929bf4543e3eccc2dbc04445a25328c0b50ea9c48cabad");
    CHECK(std::string(ge::kFwV14Sha256) ==
          "436c395c80aed8a3cf9b1b61518021da89aeab918ea2ed260f4f0421822c1506");
    CHECK(std::string(ge::kFwV14CaveSha256) ==
          "b5bab181f6aa9b76ca82a57e2beeb99160c163fe4d80ba424e8baabf1a70b9ef");
    std::printf("[PASS] (1) fw_v1.3 & fw_v1.4 SHA-256 auth constants verified\n");
}

void test_single_engine_independent_mme_desc() {
    struct ShapeCase {
        uint32_t    m, k, n;
        ge::MmeDType dt;
    };
    const std::array<ShapeCase, 5> cases = {{
        {8u, 2048u, 1024u, ge::MmeDType::FP8_143},
        {8u,  512u, 2048u, ge::MmeDType::FP8_143},
        {8u, 4096u, 1024u, ge::MmeDType::FP8_143},
        {8u,  512u, 4096u, ge::MmeDType::FP8_143},
        {8u,  512u, 2048u, ge::MmeDType::BF16},
    }};

    for (const auto& sc : cases) {
        ge::MmeShapeKey key{sc.m, sc.k, sc.n, sc.dt, 0u, 1u, ge::MmeDType::BF16, 1u};
        ge::NativeMmeOptions opts{};
        opts.geometry                  = ge::MmeGeometry::Auto;
        opts.single_engine_independent = true;

        const auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
        CHECK(res.ok);
        CHECK(res.selected_geometry == ge::MmeGeometry::Wide4x1);
        CHECK(res.num_activations == 1u);
        CHECK(res.tmpl.descs.size() == 2u);

        std::string verr;
        CHECK(ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/true));
        CHECK(ge::validate_gaudi2_mme_desc(res.tmpl, &verr, /*single_engine_independent=*/false));

        const uint32_t expected_steps = sc.n / 512u;
        for (size_t i = 0u; i < res.tmpl.descs.size(); ++i) {
            const auto& ed = res.tmpl.descs[i];
            const auto  d  = ge::decode_gaudi2_mme_desc(ed.dwords);
            CHECK(d.tensor_c.loop_stride[0] == 512);
            CHECK(d.tensor_b.loop_stride[1] == static_cast<int32_t>(512u * sc.k));
            CHECK(d.agu_out[0][0][0] == 0);   // eng_col == 0 for BOTH eng=0 and eng=1
            CHECK(d.agu_out[0][1][0] == 256); // Slave=256
            CHECK(d.agu_in[2][0][1] == 0);    // B port in2 Master col=0
            CHECK((d.brain_agu_a & 0x03u) == 1u); // a_reused = 1
            CHECK(d.conv_size_m1[0] == static_cast<uint8_t>(expected_steps - 1u));
            CHECK((d.sb_repeat & 0xFFu) == (expected_steps - 1u));
        }

        // Single-descriptor validation relaxation check: fails with false, passes with true!
        for (uint16_t e : {0u, 1u}) {
            ge::MmeDescriptorTemplate single_eng = res.tmpl;
            single_eng.descs = {res.tmpl.descs[e]};
            std::string rerr;
            CHECK(!ge::validate_gaudi2_mme_desc(single_eng, &rerr, false));
            CHECK(ge::validate_gaudi2_mme_desc(single_eng, &rerr, true));
        }
    }

    // Fail-closed checks: batch > 1 or non-Wide4x1 geometry rejected when single_engine_independent=true
    {
        ge::MmeShapeKey b2{8u, 512u, 1024u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 2u};
        ge::NativeMmeOptions o{};
        o.single_engine_independent = true;
        CHECK(!ge::compile_gaudi2_mme_descriptor(b2, o).ok);
    }
    {
        ge::MmeShapeKey k{8u, 512u, 1024u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
        ge::NativeMmeOptions o{};
        o.geometry                  = ge::MmeGeometry::Tall1x4;
        o.single_engine_independent = true;
        CHECK(!ge::compile_gaudi2_mme_descriptor(k, o).ok);
    }
    std::printf("[PASS] (2) native_mme_desc single_engine_independent [8,2048,1024]/[8,512,2048]/[8,4096,1024]/[8,512,4096] verified\n");
}

void test_even_odd_2mme_dispatch() {
    ge::MmeShapeKey key{8u, 2048u, 1024u, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
    ge::NativeMmeOptions mopts{};
    mopts.geometry                  = ge::MmeGeometry::Wide4x1;
    mopts.single_engine_independent = true;
    const auto mres = ge::compile_gaudi2_mme_descriptor(key, mopts);
    CHECK(mres.ok);

    ge::ChainSyncConfig sync_cfg{};

    // Case A: Baseline even_odd_2mme=false bit-identity check
    auto run_chain = [&](uint32_t U, bool even_odd, bool v5_dyn_skip,
                         ge::CompiledChainImages& out, std::string& err) -> bool {
        ge::ChainOpSpec tpc_pre{};
        tpc_pre.engine_group = ge::kScalGroupTpc;
        tpc_pre.kind         = ge::ChainOpKind::kNormal;
        tpc_pre.wait_before  = ge::ChainBarrierMode::kNone;
        tpc_pre.signal_after = true;
        tpc_pre.tpc          = make_dummy_tpc();

        ge::WaveMmeOp9ChainSpec spec{};
        spec.mme_tmpl            = &mres.tmpl;
        spec.abi_version         = 5u;
        spec.use_abi_v5          = true;
        spec.ctrl_core_addr      = 0x41000000u;
        spec.eng_ctrl_core_addrs = {0x41000000u, 0x41000080u};
        spec.wave_epoch          = 7u;
        spec.active_slots_hbm_va = 0x41002000ULL;
        spec.tier_tmpl_table_va  = v5_dyn_skip ? 0x240000000ULL : 0ULL;
        spec.v5_flags            = ge::kBanzMoeCtrlFlagTelem | ge::kBanzMoeCtrlFlagV5EarlyNoop |
                                   (v5_dyn_skip ? ge::kBanzMoeCtrlFlagV5DynPatch : 0u);
        spec.skip_static_desc_for_v5_dyn = v5_dyn_skip;
        spec.even_odd_2mme               = even_odd;
        for (uint32_t s = 0u; s < U; ++s) {
            spec.slot_bufs.push_back({0x80000000ULL + s * 2048ULL,
                                      0x90000000ULL + s * 4096ULL,
                                      0ULL, false, nullptr, 8u});
        }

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

        return ge::compile_chain_images({tpc_pre, op_mme, tpc_post}, sync_cfg, {}, out, &err);
    };

    std::string err;
    ge::CompiledChainImages base0{}, base1{};
    CHECK(run_chain(8u, false, false, base0, err));
    {
        // Confirm default-initialized spec matches even_odd_2mme=false bit-for-bit
        CHECK(run_chain(8u, false, false, base1, err));
        CHECK(base0.mme_img == base1.mme_img);
    }

    // Case B: even_odd_2mme=true with Static ECB (U=8, U=7, U=1)
    for (uint32_t U : {8u, 7u, 1u}) {
        ge::CompiledChainImages eo{};
        CHECK(run_chain(U, true, false, eo, err));
        const auto s0 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(eo.mme_img, eo.mme_stat_chunks, eo.mme_eng_off_chunks, 1u);

        CHECK(s0.slots.size() == (U + 1u) / 2u);
        CHECK(s1.slots.size() == U / 2u);
        CHECK(s0.static_desc_cnt == s0.slots.size() + 2u); // 1 pre + U_e0 setups + 1 post/reset
        CHECK(s1.static_desc_cnt == s1.slots.size() + ((U == 1u) ? 1u : 2u)); // U==1 merges pre+post into 1 step

        for (size_t i = 0u; i < s0.slots.size(); ++i) {
            CHECK(s0.slots[i] == static_cast<uint32_t>(i * 2u));
            const bool exp_wait = (i == 0u);
            CHECK(((s0.word0s[i] & ge::kBanzMoeW0WaitSobBit) != 0u) == exp_wait);
            CHECK(s0.ctrl_addrs[i] == 0x41000000u);
        }
        for (size_t i = 0u; i < s1.slots.size(); ++i) {
            CHECK(s1.slots[i] == static_cast<uint32_t>(i * 2u + 1u));
            const bool exp_wait = (i == 0u);
            CHECK(((s1.word0s[i] & ge::kBanzMoeW0WaitSobBit) != 0u) == exp_wait);
            CHECK(s1.ctrl_addrs[i] == 0x41000080u);
        }
        if (U == 1u) {
            CHECK(s1.wait_fences >= 1u); // Eng 1 waited via QMAN MON_ARM+FENCE3 when U==1!
        }

        // Both engines MUST signal the exact same wave completion SOB (+1 each)
        CHECK(s0.msg_sob_addrs.size() == 1u && s1.msg_sob_addrs.size() == 1u);
        CHECK(s0.msg_sob_addrs[0] == s1.msg_sob_addrs[0]);
        CHECK(s0.msg_sob_vals[0] == s1.msg_sob_vals[0]);
        CHECK(eo.wave_op9_bindings.size() == 1u && eo.wave_op9_bindings[0].wait_sob);
    }

    // Case C: even_odd_2mme=true with V5_DYN_PATCH + skip_static_desc_for_v5_dyn=true (U=16 -> 8 + 8!)
    {
        ge::CompiledChainImages dyn_eo{};
        CHECK(run_chain(16u, true, true, dyn_eo, err));
        const auto s0 = parse_mme_engine_stream(dyn_eo.mme_img, dyn_eo.mme_stat_chunks, dyn_eo.mme_eng_off_chunks, 0u);
        const auto s1 = parse_mme_engine_stream(dyn_eo.mme_img, dyn_eo.mme_stat_chunks, dyn_eo.mme_eng_off_chunks, 1u);
        CHECK(s0.slots.size() == 8u && s1.slots.size() == 8u);
        CHECK(s0.static_desc_cnt == 2u && s1.static_desc_cnt == 2u); // pre + post only (0 per-slot STATIC_DESC_V2!)
        for (uint32_t i = 0u; i < 8u; ++i) {
            CHECK(s0.slots[i] == i * 2u);
            CHECK(s1.slots[i] == i * 2u + 1u);
        }
        CHECK(ge::verify_chain_mme_op9_ecb_image_per_eng(
            dyn_eo.mme_img, dyn_eo.mme_stat_chunks, dyn_eo.mme_eng_off_chunks, 2u,
            {8u, 8u}, 5u, &err, /*allow_v5_dyn_standalone_op9=*/true, /*even_odd_2mme=*/true));
        // Parity verifier catches non-even/odd mismatch
        CHECK(!ge::verify_chain_mme_op9_ecb_image_per_eng(
            base0.mme_img, base0.mme_stat_chunks, base0.mme_eng_off_chunks, 2u,
            {8u, 8u}, 5u, &err, false, /*even_odd_2mme=*/true));
    }

    // Case D: Fail-closed checks for even_odd_2mme
    {
        ge::WaveMmeOp9ChainSpec bad_spec{};
        bad_spec.mme_tmpl      = &mres.tmpl;
        bad_spec.abi_version   = 4u;
        bad_spec.ctrl_core_addr = 0x41000000u;
        bad_spec.even_odd_2mme = true;
        bad_spec.slot_bufs     = {
            {0x80000000ULL, 0x90000000ULL, 0ULL, false, nullptr, 8u},
            {0x80001000ULL, 0x90001000ULL, 0ULL, true,  nullptr, 8u}, // slot 1 rmw_bf16_add=true invalid!
        };
        ge::ChainOpSpec bad_op{};
        bad_op.engine_group = ge::kScalGroupMme;
        bad_op.kind         = ge::ChainOpKind::kWaveMmeOp9;
        bad_op.wave_op9     = &bad_spec;
        ge::CompiledChainImages bad_img{};
        std::string berr;
        CHECK(!ge::compile_chain_images({bad_op}, sync_cfg, {}, bad_img, &berr));
    }

    std::printf("[PASS] (3) compile_chain_images even_odd_2mme (Static ECB U=1/7/8 + V5_DYN_PATCH U=16 + shared SOB) verified\n");
}

} // namespace

int main() {
    test_fw_sha_constants();
    test_single_engine_independent_mme_desc();
    test_even_odd_2mme_dispatch();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
