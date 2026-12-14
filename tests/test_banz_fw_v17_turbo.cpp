// SPDX-License-Identifier: Apache-2.0
// CPU-Only Unit Tests for the fw_v1.7 "ARC Turbo" host side (arc_fw/fw_v17):
//   1) kFwV17Sha256 / kFwV17CaveSha256: 64 lowercase hex chars, distinct from fw_v1.6 and fw_v1.5 stamps
//      (all-zero placeholder until the Coordinator stamps them from patch_fw_v17.py)
//   2) kBanzArcDccmCachedCiVaV17 (T1 cached CQ4 CI halfword) sits in the free DCCM gap after the fw_v1.6
//      wave_run / mid_waited / mid_pend flags and before the 8 x 64 B CQ4 ring
//   3) fw_v1.7 keeps the fw_v1.6 wire ABI: a wave-loop (step 1 and step 2) ctrl block with mid_wave_cfg
//      encodes to the exact 128 B layout (ABI 5, 112 B, merged flags @ +0x26, mid_wave_cfg @ +0x6c, zero pad)
//   4) The same encoder still fails closed on fw_v1.7 for wave-loop flag mismatches and bad mid_wave_cfg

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
constexpr size_t   kFlagsOff      = 0x26u;
constexpr size_t   kMidCfgOff     = 0x6cu;

// fw_v1.6 / fw_v1.7 DCCM free-gap bytes (arc_fw/fw_v17/banz_arc_abi_v5.h).
constexpr uint32_t kDccmMidPendVa = 0x80002322u;
constexpr uint32_t kDccmRingVa    = 0x80002400u;

static_assert(ge::kBanzArcDccmCachedCiVaV17 == 0x80002324u, "T1 cached CI halfword @ 0x80002324");
static_assert(ge::kBanzArcDccmCachedCiVaV17 > kDccmMidPendVa && (ge::kBanzArcDccmCachedCiVaV17 & 1u) == 0u &&
                  ge::kBanzArcDccmCachedCiVaV17 + 2u <= kDccmRingVa,
              "T1 halfword must be aligned, after mid_pend and before the CQ4 ring");

bool is_lower_hex64(const char* s) {
    if (s == nullptr || std::strlen(s) != 64u) return false;
    for (size_t i = 0u; i < 64u; ++i) {
        const char c = s[i];
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    }
    return true;
}

ge::WaveMmeOp9ChainSpec make_spec(bool even_odd, uint32_t mid_cfg, bool flags_match = true) {
    ge::WaveMmeOp9ChainSpec spec{};
    spec.abi_version                 = 5u;
    spec.use_abi_v5                  = true;
    spec.ctrl_core_addr              = kCtrlEng0;
    spec.eng_ctrl_core_addrs         = {kCtrlEng0, kCtrlEng1};
    spec.wave_epoch                  = 17u;
    spec.active_slots_hbm_va         = kActiveSlotsVa;
    spec.tier_tmpl_table_va          = kTierTableVa;
    spec.v5_flags                    = ge::kBanzMoeCtrlFlagTelem | ge::kBanzMoeCtrlFlagV5EarlyNoop |
                                       ge::kBanzMoeCtrlFlagV5DynPatch | ge::kBanzMoeCtrlFlagV5WaveLoop |
                                       ((even_odd == flags_match) ? ge::kBanzMoeCtrlFlagV5EvenOdd : 0u);
    spec.skip_static_desc_for_v5_dyn = true;
    spec.even_odd_2mme               = even_odd;
    spec.wave_loop_single_op9        = true;
    spec.v5_mid_wave_cfg             = mid_cfg;
    return spec;
}

ge::WaveOp9CtrlBlockV4Raw make_base() {
    ge::WaveOp9CtrlBlockV4Raw base{};
    base.num_experts   = 256u;
    base.num_slots     = 128u;
    base.flags         = static_cast<uint16_t>(ge::kBanzMoeCtrlFlagTelem);
    base.b_base_va     = 0x105000000000ULL;
    base.expert_stride = 0x200000ULL;  // pow2: the fw_v1.7 T2 fast path
    return base;
}

bool encode(const ge::WaveMmeOp9ChainSpec& spec, std::vector<uint8_t>& out, std::string& err) {
    err.clear();
    return ge::encode_wave_op9_ctrl_block(make_base(), spec, out, 0ULL, 0u, 0u, kDynCfgCore, &err);
}

template <typename T>
T read_at(const std::vector<uint8_t>& bytes, size_t off) {
    T v{};
    if (bytes.size() >= off + sizeof(T)) std::memcpy(&v, bytes.data() + off, sizeof(T));
    return v;
}

void test_fw_v17_constants() {
    CHECK(is_lower_hex64(ge::kFwV17Sha256));
    CHECK(is_lower_hex64(ge::kFwV17CaveSha256));
    CHECK(std::strlen(ge::kFwV17Sha256) == 64u && std::strlen(ge::kFwV17CaveSha256) == 64u);
    CHECK(std::string(ge::kFwV17Sha256) != ge::kFwV16Sha256);
    CHECK(std::string(ge::kFwV17Sha256) != ge::kFwV15Sha256);
    CHECK(std::string(ge::kFwV17CaveSha256) != ge::kFwV16CaveSha256);
    CHECK(std::string(ge::kFwV17CaveSha256) != ge::kFwV15CaveSha256);
    const bool stamped = std::string(ge::kFwV17Sha256) != std::string(64u, '0');
    // Stamping is all-or-nothing: either both are placeholders or both are real and distinct.
    CHECK(stamped == (std::string(ge::kFwV17CaveSha256) != std::string(64u, '0')));
    if (stamped) CHECK(std::string(ge::kFwV17Sha256) != ge::kFwV17CaveSha256);
    std::printf("[PASS] (1) kFwV17 SHA-256 constants are 64 hex chars and distinct from fw_v1.6 / fw_v1.5 (%s)\n",
                stamped ? "stamped" : "PLACEHOLDER, Coordinator must stamp after build_fw_v17.sh");
}

void test_t1_dccm_slot() {
    CHECK(ge::kBanzArcDccmCachedCiVaV17 == 0x80002324u);
    CHECK(ge::kBanzArcDccmCachedCiVaV17 + 1u == 0x80002325u);  // ci_valid byte
    CHECK(ge::kBanzArcDccmCachedCiVaV17 > kDccmMidPendVa && ge::kBanzArcDccmCachedCiVaV17 + 2u <= kDccmRingVa);
    std::printf("[PASS] (2) T1 cached CQ4 CI halfword 0x80002324..0x80002325 sits in the free DCCM gap\n");
}

void test_encode_wave_loop_mid() {
    std::string err;
    uint32_t n = 0u;
    for (bool even_odd : {false, true}) {
        for (uint32_t cfg : {0u, ge::pack_v5_mid_wave_cfg(2047u, 64u, true, true),
                             ge::pack_v5_mid_wave_cfg(0u, 1u, true, false),
                             ge::pack_v5_mid_wave_cfg(8191u, 255u, false, true)}) {
            const auto spec = make_spec(even_odd, cfg);
            std::vector<uint8_t> bytes;
            CHECK(encode(spec, bytes, err));
            CHECK(bytes.size() == ge::kBanzArcCtrlBlockStrideV5);
            ge::WaveOp9CtrlBlockV5Raw dec{};
            if (bytes.size() == sizeof(dec)) std::memcpy(&dec, bytes.data(), sizeof(dec));
            CHECK(dec.v4.abi_version == 5u && dec.v4.struct_size == ge::kBanzArcCtrlBlockBytesV5);
            CHECK(dec.v4.num_slots == 128u && dec.v4.expert_stride == 0x200000ULL);
            const uint16_t flags = read_at<uint16_t>(bytes, kFlagsOff);
            CHECK(flags == static_cast<uint16_t>(spec.v5_flags | ge::kBanzMoeCtrlFlagTelem));
            CHECK((flags & ge::kBanzMoeCtrlFlagV5WaveLoop) != 0u);
            CHECK(((flags & ge::kBanzMoeCtrlFlagV5EvenOdd) != 0u) == even_odd);
            CHECK(read_at<uint32_t>(bytes, kMidCfgOff) == cfg && dec.v5_reserved == cfg);
            CHECK(dec.dyn_cfg_core_addr == kDynCfgCore && dec.slot_meta_core_addr == 0u);
            CHECK(dec.pad128[0] == 0u && dec.pad128[1] == 0u && dec.pad128[2] == 0u && dec.pad128[3] == 0u);
            ++n;
        }
    }
    // mid_wave_cfg on/off differs ONLY at +0x6c (fw_v1.7 adds no wire field).
    std::vector<uint8_t> off_b, on_b;
    CHECK(encode(make_spec(true, 0u), off_b, err));
    CHECK(encode(make_spec(true, ge::pack_v5_mid_wave_cfg(1022u, 7u, true, true)), on_b, err));
    if (on_b.size() >= kMidCfgOff + 4u) std::memset(on_b.data() + kMidCfgOff, 0, 4u);
    CHECK(!off_b.empty() && on_b == off_b);
    CHECK(n == 8u);
    std::printf("[PASS] (3) fw_v1.7 wave-loop + mid-wave ctrl blocks encode to the fw_v1.6 128 B layout (%u cases)\n", n);
}

bool encode_rejects(const ge::WaveMmeOp9ChainSpec& spec, const char* needle) {
    std::vector<uint8_t> out;
    std::string err;
    const bool ok = encode(spec, out, err);
    return !ok && err.find(needle) != std::string::npos;
}

void test_encode_negative() {
    const uint32_t good = ge::pack_v5_mid_wave_cfg(2047u, 6u, true, false);
    CHECK(encode_rejects(make_spec(false, ge::kBanzV5MidCfgInvalid), "v5_mid_wave_cfg"));
    CHECK(encode_rejects(make_spec(false, good | (1u << 23)), "v5_mid_wave_cfg"));
    CHECK(encode_rejects(make_spec(true, 2047u | (6u << ge::kBanzV5MidCfgSplitShift)), "v5_mid_wave_cfg"));
    CHECK(encode_rejects(make_spec(true, 2047u | ge::kBanzV5MidCfgWaitBit), "v5_mid_wave_cfg"));
    // EVEN_ODD flag must agree with even_odd_2mme in both directions.
    CHECK(encode_rejects(make_spec(true, good, false), "encode_wave_op9_ctrl_block"));
    CHECK(encode_rejects(make_spec(false, good, false), "encode_wave_op9_ctrl_block"));
    std::printf("[PASS] (4) fw_v1.7 ctrl encoding fails closed on bad mid_wave_cfg and wave-loop flag mismatch\n");
}

} // namespace

int main() {
    test_fw_v17_constants();
    test_t1_dccm_slot();
    test_encode_wave_loop_mid();
    test_encode_negative();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
