// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for the fw_v1.6 host side (arc_fw/fw_v16, `WaveMmeOp9ChainSpec::v5_mid_wave_cfg`):
//   1) fw_v1.6 constants (mid_wave_cfg bits 13/14, split [22:15], reserved [31:23]) + kFwV16 SHA-256 stamps
//   2) pack_v5_mid_wave_cfg bit layouts, round-trip sweep, disabled (0) and invalid sentinel cases
//   3) encode_wave_op9_ctrl_block writes a valid mid_wave_cfg into v5_reserved (+0x6c) ONLY for
//      ABI v5 + wave_loop_single_op9, and stays byte-identical to fw_v1.5 when v5_mid_wave_cfg == 0
//   4) Fail-closed rejections (no wave loop, ABI v4, reserved bits, no SIGNAL/WAIT, split 0, sentinel)

#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <initializer_list>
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
constexpr uint32_t kDynCfgCore    = 0x41003000u;
constexpr size_t   kMidCfgOff     = 0x6cu;

// Compile-time proof of the packed layout (sob 2047, split 6, SIGNAL + WAIT).
static_assert(ge::pack_v5_mid_wave_cfg(2047u, 6u, true, true) == 0x000367FFu, "pack layout");
static_assert(ge::pack_v5_mid_wave_cfg(2047u, 6u, false, false) == 0u, "disabled pack");

ge::WaveMmeOp9ChainSpec make_spec(bool even_odd, bool wave_loop, uint32_t mid_cfg) {
    ge::WaveMmeOp9ChainSpec spec{};
    spec.abi_version                 = 5u;
    spec.use_abi_v5                  = true;
    spec.ctrl_core_addr              = kCtrlEng0;
    spec.eng_ctrl_core_addrs         = {kCtrlEng0, kCtrlEng1};
    spec.wave_epoch                  = 9u;
    spec.active_slots_hbm_va         = kActiveSlotsVa;
    spec.tier_tmpl_table_va          = kTierTableVa;
    spec.v5_flags                    = ge::kBanzMoeCtrlFlagTelem | ge::kBanzMoeCtrlFlagV5EarlyNoop |
                                       ge::kBanzMoeCtrlFlagV5DynPatch |
                                       (wave_loop ? ge::kBanzMoeCtrlFlagV5WaveLoop : 0u) |
                                       ((wave_loop && even_odd) ? ge::kBanzMoeCtrlFlagV5EvenOdd : 0u);
    spec.skip_static_desc_for_v5_dyn = true;
    spec.even_odd_2mme               = even_odd;
    spec.wave_loop_single_op9        = wave_loop;
    spec.v5_mid_wave_cfg             = mid_cfg;
    return spec;
}

ge::WaveOp9CtrlBlockV4Raw make_base() {
    ge::WaveOp9CtrlBlockV4Raw base{};
    base.num_experts   = 256u;
    base.num_slots     = 16u;
    base.flags         = static_cast<uint16_t>(ge::kBanzMoeCtrlFlagTelem);
    base.b_base_va     = 0x105000000000ULL;
    base.expert_stride = 0x200000ULL;
    return base;
}

bool encode(const ge::WaveMmeOp9ChainSpec& spec, std::vector<uint8_t>& out, std::string& err) {
    err.clear();
    return ge::encode_wave_op9_ctrl_block(make_base(), spec, out, 0ULL, 0u, 0u, kDynCfgCore, &err);
}

uint32_t read_mid_cfg(const std::vector<uint8_t>& bytes) {
    uint32_t v = 0xDEADBEEFu;
    if (bytes.size() >= kMidCfgOff + 4u) std::memcpy(&v, bytes.data() + kMidCfgOff, sizeof(v));
    return v;
}

void test_fw_v16_constants() {
    CHECK(ge::kBanzV5MidCfgSignalBit == (1u << 13));
    CHECK(ge::kBanzV5MidCfgWaitBit == (1u << 14));
    CHECK(ge::kBanzV5MidCfgSobMask == 0x1FFFu && ge::kBanzV5MidCfgSobMask == ge::kBanzArcMaxSobIdV3);
    CHECK(ge::kBanzV5MidCfgSplitShift == 15u && ge::kBanzV5MidCfgSplitMask == 0xFFu);
    CHECK(ge::kBanzV5MidCfgRsvdMask == 0xFF800000u);
    CHECK((ge::kBanzV5MidCfgInvalid & ge::kBanzV5MidCfgRsvdMask) != 0u);
    CHECK(offsetof(ge::WaveOp9CtrlBlockV5Raw, v5_reserved) == kMidCfgOff);
    CHECK(std::strlen(ge::kFwV16Sha256) == 64u && std::strlen(ge::kFwV16CaveSha256) == 64u);
    CHECK(std::string(ge::kFwV16Sha256) != ge::kFwV15Sha256);
    CHECK(std::string(ge::kFwV16CaveSha256) != ge::kFwV15CaveSha256);
    const bool stamped = std::string(ge::kFwV16Sha256) != std::string(64u, '0');
    std::printf("[PASS] (1) fw_v1.6 mid_wave_cfg bits 13/14/[22:15]/[31:23] verified (SHA-256 %s)\n",
                stamped ? "stamped" : "PLACEHOLDER, Coordinator must stamp after build_fw_v16.sh");
}

void test_pack_layouts() {
    CHECK(ge::pack_v5_mid_wave_cfg(0u, 1u, true, false) == ((1u << 15) | ge::kBanzV5MidCfgSignalBit));
    CHECK(ge::pack_v5_mid_wave_cfg(0u, 1u, false, true) == ((1u << 15) | ge::kBanzV5MidCfgWaitBit));
    CHECK(ge::pack_v5_mid_wave_cfg(8191u, 255u, true, true) == 0x007FFFFFu);
    CHECK(ge::pack_v5_mid_wave_cfg(5u, 3u, false, false) == 0u);
    CHECK(ge::pack_v5_mid_wave_cfg(8192u, 3u, true, false) == ge::kBanzV5MidCfgInvalid);
    CHECK(ge::pack_v5_mid_wave_cfg(0xFFFFu, 3u, false, true) == ge::kBanzV5MidCfgInvalid);
    CHECK(ge::pack_v5_mid_wave_cfg(5u, 0u, true, false) == ge::kBanzV5MidCfgInvalid);
    CHECK(ge::pack_v5_mid_wave_cfg(5u, 0u, false, true) == ge::kBanzV5MidCfgInvalid);

    const uint16_t sobs[5]  = {0u, 1u, 1022u, 4095u, 8191u};
    const uint8_t  splits[4] = {1u, 2u, 127u, 255u};
    uint32_t n = 0u;
    for (uint16_t sob : sobs) {
        for (uint8_t split : splits) {
            for (uint32_t m = 1u; m < 4u; ++m) {
                const bool sig = (m & 1u) != 0u, wait = (m & 2u) != 0u;
                const uint32_t cfg = ge::pack_v5_mid_wave_cfg(sob, split, sig, wait);
                CHECK((cfg & ge::kBanzV5MidCfgRsvdMask) == 0u);
                CHECK((cfg & ge::kBanzV5MidCfgSobMask) == static_cast<uint32_t>(sob));
                CHECK(((cfg >> ge::kBanzV5MidCfgSplitShift) & ge::kBanzV5MidCfgSplitMask) ==
                      static_cast<uint32_t>(split));
                CHECK(((cfg & ge::kBanzV5MidCfgSignalBit) != 0u) == sig);
                CHECK(((cfg & ge::kBanzV5MidCfgWaitBit) != 0u) == wait);
                ++n;
            }
        }
    }
    CHECK(n == 60u);
    std::printf("[PASS] (2) pack_v5_mid_wave_cfg layouts + %u-case round-trip sweep verified\n", n);
}

void test_encode_positive() {
    std::vector<uint8_t> off_bytes, on_bytes, ref_bytes;
    std::string err;
    for (bool even_odd : {false, true}) {
        const uint32_t cfg = ge::pack_v5_mid_wave_cfg(2047u, 6u, true, true);
        CHECK(encode(make_spec(even_odd, true, 0u), off_bytes, err));
        CHECK(encode(make_spec(even_odd, true, cfg), on_bytes, err));
        CHECK(off_bytes.size() == ge::kBanzArcCtrlBlockStrideV5 && on_bytes.size() == off_bytes.size());
        CHECK(read_mid_cfg(off_bytes) == 0u);
        CHECK(read_mid_cfg(on_bytes) == cfg);
        std::vector<uint8_t> masked = on_bytes;
        if (masked.size() >= kMidCfgOff + 4u) std::memset(masked.data() + kMidCfgOff, 0, 4u);
        CHECK(masked == off_bytes);  // ONLY +0x6c differs
        ge::WaveOp9CtrlBlockV5Raw dec{};
        if (on_bytes.size() == sizeof(dec)) std::memcpy(&dec, on_bytes.data(), sizeof(dec));
        CHECK(dec.v5_reserved == cfg && dec.v4.abi_version == 5u &&
              dec.v4.struct_size == ge::kBanzArcCtrlBlockBytesV5);
        CHECK(dec.pad128[0] == 0u && dec.pad128[1] == 0u && dec.pad128[2] == 0u && dec.pad128[3] == 0u);
    }
    // Per-slot ABI v5 (no wave loop) with mid_wave_cfg == 0 stays exactly the fw_v1.5 encoding.
    CHECK(encode(make_spec(false, false, 0u), ref_bytes, err));
    CHECK(read_mid_cfg(ref_bytes) == 0u);
    for (uint32_t cfg : {ge::pack_v5_mid_wave_cfg(0u, 1u, true, false),
                         ge::pack_v5_mid_wave_cfg(8191u, 255u, false, true),
                         ge::pack_v5_mid_wave_cfg(8191u, 255u, true, true)}) {
        CHECK(encode(make_spec(false, true, cfg), on_bytes, err) && read_mid_cfg(on_bytes) == cfg);
    }
    std::printf("[PASS] (3) encode_wave_op9_ctrl_block writes mid_wave_cfg at +0x6c only (0 => fw_v1.5 bytes)\n");
}

bool encode_rejects(const ge::WaveMmeOp9ChainSpec& spec) {
    std::vector<uint8_t> out;
    std::string err;
    const bool ok = encode(spec, out, err);
    return !ok && err.find("v5_mid_wave_cfg") != std::string::npos;
}

void test_encode_negative() {
    const uint32_t good = ge::pack_v5_mid_wave_cfg(2047u, 6u, true, false);
    CHECK(encode_rejects(make_spec(false, false, good)));  // per-slot op9 stream: no wave loop

    auto v4 = make_spec(false, false, good);
    v4.use_abi_v5  = false;
    v4.abi_version = 4u;
    v4.v5_flags    = 0u;
    v4.active_slots_hbm_va = 0ULL;
    v4.tier_tmpl_table_va  = 0ULL;
    {
        std::vector<uint8_t> out;
        std::string err;
        CHECK(!ge::encode_wave_op9_ctrl_block(make_base(), v4, out, 0ULL, 0u, 0u, 0u, &err) &&
              err.find("v5_mid_wave_cfg") != std::string::npos);
    }
    CHECK(encode_rejects(make_spec(false, true, ge::kBanzV5MidCfgInvalid)));
    CHECK(encode_rejects(make_spec(false, true, good | (1u << 23))));
    CHECK(encode_rejects(make_spec(false, true, good | 0x80000000u)));
    CHECK(encode_rejects(make_spec(false, true, 2047u | (6u << ge::kBanzV5MidCfgSplitShift))));
    CHECK(encode_rejects(make_spec(false, true, 2047u | ge::kBanzV5MidCfgSignalBit)));
    CHECK(encode_rejects(make_spec(true, true, 2047u | ge::kBanzV5MidCfgWaitBit)));
    std::printf("[PASS] (4) encode_wave_op9_ctrl_block mid_wave_cfg fail-closed rejections verified\n");
}

} // namespace

int main() {
    test_fw_v16_constants();
    test_pack_layouts();
    test_encode_positive();
    test_encode_negative();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
