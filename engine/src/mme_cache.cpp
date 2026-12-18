#include "banz/mme_cache.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <regex>

namespace ge {

namespace {
inline constexpr uint32_t kCacheMagic   = 0x31465A42u; // "BZF1"
inline constexpr uint32_t kCacheVersion = 3u;          // v3 adds out_dtype, batch, cout1_idx, per-activation deltas

// Legacy v1/v2 on-disk layout of MmeShapeKey (16 bytes with trailing pad byte).
struct LegacyMmeShapeKeyV2 {
    uint32_t m;
    uint32_t k;
    uint32_t n;
    uint8_t  dtype;
    uint8_t  trans_a;
    uint8_t  trans_b;
    uint8_t  pad;
};
static_assert(sizeof(LegacyMmeShapeKeyV2) == 16, "LegacyMmeShapeKeyV2 must match v1/v2 layout");

constexpr uint64_t apply_addr_delta(uint64_t base, int64_t d0, int64_t d1) noexcept {
    // Two's complement unsigned addition avoids signed-overflow UB for positive/negative offsets.
    return base + static_cast<uint64_t>(d0) + static_cast<uint64_t>(d1);
}
} // namespace

std::optional<std::array<uint32_t, kGaudi2MmeDescDwords>> parse_mme_desc_text(const std::string& text) {
    std::array<uint32_t, kGaudi2MmeDescDwords> words{};
    auto set = [&](uint32_t off, uint32_t val) {
        if (off >= 8u && ((off - 8u) / 4u) < kGaudi2MmeDescDwords) {
            words[(off - 8u) / 4u] = val;
        }
    };
    auto slice = [&](const char* start, const char* end, std::string& out) -> bool {
        const auto p0 = text.find(start);
        if (p0 == std::string::npos) return false;
        const auto s_off = p0 + std::strlen(start);
        const auto p1 = text.find(end, s_off);
        if (p1 == std::string::npos) return false;
        out = text.substr(s_off, p1 - s_off);
        return true;
    };

    const struct {
        const char* s;
        const char* e;
        uint32_t off;
        uint32_t cnt;
    } secs[] = {
        {"Brains:",            "Header:",            0x28, 2},
        {"Header:",            "Ctrl:",              0x30, 2},
        {"Ctrl:",              "Tensor: tensorA",    0x38, 2},
        {"Tensor: tensorA",    "Tensor: tensorB",    0x40, 22},
        {"Tensor: tensorB",    "Tensor: tensorCout", 0x98, 22},
        {"Tensor: tensorCout", "SyncObject:",        0xF0, 22},
        {"SyncObject:",        "AguIn:",             0x148, 5},
    };
    const std::regex dw_re(R"(dw\[(\d+)\]\s*:\s*0x([0-9a-fA-F]+))");
    for (const auto& sec : secs) {
        std::string blk;
        if (!slice(sec.s, sec.e, blk)) return std::nullopt;
        uint32_t got = 0;
        for (std::sregex_iterator it(blk.begin(), blk.end(), dw_re), end; it != end; ++it) {
            const uint32_t idx = static_cast<uint32_t>(std::stoul((*it)[1]));
            const uint32_t val = static_cast<uint32_t>(std::stoull((*it)[2], nullptr, 16));
            if (idx >= sec.cnt) return std::nullopt;
            set(sec.off + idx * 4u, val);
            ++got;
        }
        if (got != sec.cnt) return std::nullopt;
    }

    auto parse_agu = [&](const char* tag, uint32_t base, uint32_t cnt) -> bool {
        const std::regex agu_re(std::string(tag) + R"(\[(\d+)\]\[(MASTER|SLAVE)\]:\s*\[([^\]]+)\])");
        uint32_t got = 0;
        for (std::sregex_iterator it(text.begin(), text.end(), agu_re), end; it != end; ++it) {
            const uint32_t i = static_cast<uint32_t>(std::stoul((*it)[1]));
            const bool slave = ((*it)[2] == "SLAVE");
            const std::string arr = (*it)[3];
            uint32_t j = 0;
            size_t pos = 0;
            while (pos < arr.size() && j < 5u) {
                while (pos < arr.size() && (arr[pos] == ' ' || arr[pos] == ',')) ++pos;
                size_t next = arr.find(',', pos);
                if (next == std::string::npos) next = arr.size();
                const int64_t v = std::stoll(arr.substr(pos, next - pos));
                set(base + i * 40u + (slave ? 20u : 0u) + j * 4u, static_cast<uint32_t>(v));
                pos = next + 1;
                ++j;
            }
            if (j != 5u) return false;
            ++got;
        }
        return got == cnt * 2u;
    };
    if (!parse_agu("aguIn", 0x15C, 5)) return std::nullopt;
    if (!parse_agu("aguOut", 0x22C, 2)) return std::nullopt;

    auto find_hex = [&](const std::string& s, const char* pat, uint32_t& out_v) -> bool {
        std::smatch m;
        if (!std::regex_search(s, m, std::regex(pat))) return false;
        out_v = static_cast<uint32_t>(std::stoull(m[1], nullptr, 16));
        return true;
    };
    uint32_t v = 0;
    if (!find_hex(text, R"(spatialSizeMinus1A\s*:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x224, v);
    if (!find_hex(text, R"(spatialSizeMinus1B\s*:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x228, v);
    if (!find_hex(text, R"(spatialSizeMinus1Cout\s*:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x27C, v);

    std::string conv, outer, rep, bias;
    if (!slice("Conv:", "OuterLoop:", conv)) return std::nullopt;
    if (!find_hex(conv, R"(dw\[0\]:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x280, v);
    uint32_t h[4] = {};
    const std::regex w_re(R"(w\[([1-4])\]:\s*0x([0-9a-fA-F]+))");
    for (std::sregex_iterator it(conv.begin(), conv.end(), w_re), end; it != end; ++it) {
        h[std::stoul((*it)[1]) - 1] = static_cast<uint32_t>(std::stoull((*it)[2], nullptr, 16));
    }
    set(0x284, h[0] | (h[1] << 16));
    set(0x288, h[2] | (h[3] << 16));

    if (!slice("OuterLoop:", "numIterationsMinus1", outer)) return std::nullopt;
    if (!find_hex(outer, R"(dw:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x28C, v);
    if (!find_hex(text, R"(numIterationsMinus1\s*:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x290, v);

    if (!slice("SBRepeat:", "Fp8Bias:", rep)) return std::nullopt;
    if (!find_hex(rep, R"(dw:\s*0x([0-9a-fA-F]+))", v)) return std::nullopt;
    set(0x294, v);

    if (!slice("Fp8Bias:", "AxiUserData:", bias)) return std::nullopt;
    uint32_t ba = 0, bb = 0, bo = 0;
    if (!find_hex(bias, R"(a:\s*0x([0-9a-fA-F]+))", ba)) return std::nullopt;
    if (!find_hex(bias, R"(b:\s*0x([0-9a-fA-F]+))", bb)) return std::nullopt;
    if (!find_hex(bias, R"(out:\s*0x([0-9a-fA-F]+))", bo)) return std::nullopt;
    // Verified against Gaudi2_MmeDescriptorGenerator & Gaudi2DescriptorDumper:
    // fp8BiasIn (a) = bits [3:0] (4b), fp8BiasIn2 (b) = bits [7:4] (4b), fp8BiasOut (out) = bits [12:8] (5b).
    set(0x298, (ba & 0xFu) | ((bb & 0xFu) << 4) | ((bo & 0x1Fu) << 8));

    // Preserve dumped RateLimiter (reg 0x29C, desc+0x294, dword 165) by default (internal A P1-12).
    // Gaudi2DescriptorDumper::dumpRateLimits format:
    //   "RateLimiter:\n    aguA: 0x.. aguB: 0x.. aguOut: 0x.. [eu: 0x..]" (or "dw: 0x..").
    // Fall back to `kGaudi2MmeDefaultRateLimiter` (0x040404) ONLY when a non-verbose dump omits it.
    bool parsed_rl = false;
    const auto rl_pos = text.find("RateLimiter:");
    if (rl_pos != std::string::npos) {
        const auto rl_start = rl_pos + std::strlen("RateLimiter:");
        auto rl_end = text.find("PCU:", rl_start);
        if (rl_end == std::string::npos) rl_end = text.find("PowerLoops:", rl_start);
        if (rl_end == std::string::npos) rl_end = text.find("AxiUserData:", rl_start);
        if (rl_end == std::string::npos) rl_end = text.size();
        const std::string rl_blk = text.substr(rl_start, rl_end - rl_start);
        uint32_t agu_a = 0, agu_b = 0, agu_out = 0, eu = 0;
        if (find_hex(rl_blk, R"(aguA:\s*0x([0-9a-fA-F]+))", agu_a) &&
            find_hex(rl_blk, R"(aguB:\s*0x([0-9a-fA-F]+))", agu_b) &&
            find_hex(rl_blk, R"(aguOut:\s*0x([0-9a-fA-F]+))", agu_out)) {
            (void)find_hex(rl_blk, R"(eu:\s*0x([0-9a-fA-F]+))", eu);
            set(0x29C, (agu_a & 0xFFu) | ((agu_b & 0xFFu) << 8) |
                           ((agu_out & 0xFFu) << 16) | ((eu & 0xFFu) << 24));
            parsed_rl = true;
        } else if (find_hex(rl_blk, R"(dw:\s*0x([0-9a-fA-F]+))", v)) {
            set(0x29C, v);
            parsed_rl = true;
        }
    }
    if (!parsed_rl) {
        set(0x29C, kGaudi2MmeDefaultRateLimiter);
    }

    // Parse & preserve AxiUserData (reg 0x2A0, desc+0x298, dword 166):
    // first = bits [9:0] (10b), steady = bits [19:10] (10b), mask = bits [25:20] (6b).
    const auto ud_pos = text.find("AxiUserData:");
    if (ud_pos != std::string::npos) {
        const auto ud_start = ud_pos + std::strlen("AxiUserData:");
        auto ud_end = text.find("SlaveSyncObject", ud_start);
        if (ud_end == std::string::npos) ud_end = text.find("PerfEvt", ud_start);
        if (ud_end == std::string::npos) ud_end = text.size();
        const std::string ud_blk = text.substr(ud_start, ud_end - ud_start);
        uint32_t ud_first = 0, ud_steady = 0, ud_mask = 0;
        if (find_hex(ud_blk, R"(first:\s*0x([0-9a-fA-F]+))", ud_first) &&
            find_hex(ud_blk, R"(steady:\s*0x([0-9a-fA-F]+))", ud_steady) &&
            find_hex(ud_blk, R"(mask:\s*0x([0-9a-fA-F]+))", ud_mask)) {
            set(0x2A0, (ud_first & 0x3FFu) | ((ud_steady & 0x3FFu) << 10) | ((ud_mask & 0x3Fu) << 20));
        } else if (find_hex(ud_blk, R"(dw:\s*0x([0-9a-fA-F]+))", v)) {
            set(0x2A0, v);
        }
    }

    // Parse & preserve PCU (reg 0x2AC, desc+0x2A4, dword 169): rlSaturation = bits [23:0] (24b).
    const auto pcu_pos = text.find("PCU:");
    if (pcu_pos != std::string::npos) {
        const auto pcu_start = pcu_pos + std::strlen("PCU:");
        auto pcu_end = text.find("PowerLoops:", pcu_start);
        if (pcu_end == std::string::npos) pcu_end = text.size();
        const std::string pcu_blk = text.substr(pcu_start, pcu_end - pcu_start);
        uint32_t rl_sat = 0;
        if (find_hex(pcu_blk, R"(rlSaturation:\s*0x([0-9a-fA-F]+))", rl_sat)) {
            set(0x2AC, rl_sat & 0xFFFFFFu);
        } else if (find_hex(pcu_blk, R"(dw:\s*0x([0-9a-fA-F]+))", v)) {
            set(0x2AC, v);
        }
    }

    // Zero runtime-patched base addresses (A=0x08..0x10, B=0x10..0x18, Cout=0x18..0x24) & so0Addr (0x14C).
    for (uint32_t off : {0x08u, 0x0Cu, 0x10u, 0x14u, 0x18u, 0x1Cu, 0x20u, 0x24u, 0x14Cu}) set(off, 0u);
    return words;
}

void MmeDescriptorTemplate::enable_rmw_bf16_add(
    std::array<uint32_t, kGaudi2MmeDescDwords>& out) noexcept {
    out[kGaudi2MmeUserDataDwordIdx] = kGaudi2MmeUserDataRmwBf16Add;
}

void MmeDescriptorTemplate::set_rate_limiter(
    std::array<uint32_t, kGaudi2MmeDescDwords>& out,
    uint32_t rate_limiter) noexcept {
    out[kGaudi2MmeRateLimiterDwordIdx] = rate_limiter;
}

bool MmeDescriptorTemplate::patch_into(uint64_t addr_a,
                                       uint64_t addr_b,
                                       uint64_t addr_c,
                                       uint32_t sob_addr,
                                       std::array<uint32_t, kGaudi2MmeDescDwords>& out,
                                       uint64_t addr_cout1,
                                       int64_t  act_delta_a,
                                       int64_t  act_delta_b,
                                       int64_t  act_delta_c,
                                       int64_t  act_delta_cout1) const noexcept {
    // internal A P1-3: fail closed if dual output (`storeEn1 == 1`) is enabled without a Cout1 address.
    if (has_store_en1(dwords) && addr_cout1 == 0ULL) {
        return false;
    }
    out = dwords;
    const uint64_t eff_a = apply_addr_delta(addr_a, delta_a, act_delta_a);
    const uint64_t eff_b = apply_addr_delta(addr_b, delta_b, act_delta_b);
    const uint64_t eff_c = apply_addr_delta(addr_c, delta_c, act_delta_c);
    if (a_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out[a_addr_lo_idx]     = static_cast<uint32_t>(eff_a & 0xFFFFFFFFu);
        out[a_addr_lo_idx + 1] = static_cast<uint32_t>(eff_a >> 32);
    }
    if (b_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out[b_addr_lo_idx]     = static_cast<uint32_t>(eff_b & 0xFFFFFFFFu);
        out[b_addr_lo_idx + 1] = static_cast<uint32_t>(eff_b >> 32);
    }
    if (c_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        out[c_addr_lo_idx]     = static_cast<uint32_t>(eff_c & 0xFFFFFFFFu);
        out[c_addr_lo_idx + 1] = static_cast<uint32_t>(eff_c >> 32);
    }
    if (addr_cout1 != 0ULL && cout1_addr_lo_idx + 1u < kGaudi2MmeDescDwords) {
        const uint64_t eff_c1 = apply_addr_delta(addr_cout1, delta_cout1, act_delta_cout1);
        out[cout1_addr_lo_idx]     = static_cast<uint32_t>(eff_c1 & 0xFFFFFFFFu);
        out[cout1_addr_lo_idx + 1] = static_cast<uint32_t>(eff_c1 >> 32);
    }
    if (sob_addr_idx < kGaudi2MmeDescDwords && sob_addr != 0u) {
        out[sob_addr_idx] = sob_addr;
    }
    return true;
}

void MmeDescriptorCache::insert(const MmeDescriptorTemplate& tmpl) {
    map_[tmpl.key] = tmpl;
}

std::optional<MmeDescriptorTemplate> MmeDescriptorCache::lookup(const MmeShapeKey& key) const {
    auto it = map_.find(key);
    if (it == map_.end()) return std::nullopt;
    return it->second;
}

bool MmeDescriptorCache::save_binary(const std::string& path) const {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    const uint32_t magic = kCacheMagic;
    const uint32_t ver = kCacheVersion;
    const uint32_t count = static_cast<uint32_t>(map_.size());
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
    // Stable bytes across insertion orders and standard library hash policies.
    auto ordered = keys();
    std::sort(ordered.begin(), ordered.end());
    for (const auto& key : ordered) {
        const auto& t = map_.at(key);
        const uint8_t dt_u8  = static_cast<uint8_t>(t.key.dtype);
        const uint8_t odt_u8 = static_cast<uint8_t>(t.key.out_dtype);
        ofs.write(reinterpret_cast<const char*>(&t.key.m), sizeof(t.key.m));
        ofs.write(reinterpret_cast<const char*>(&t.key.k), sizeof(t.key.k));
        ofs.write(reinterpret_cast<const char*>(&t.key.n), sizeof(t.key.n));
        ofs.write(reinterpret_cast<const char*>(&dt_u8), sizeof(dt_u8));
        ofs.write(reinterpret_cast<const char*>(&t.key.trans_a), sizeof(t.key.trans_a));
        ofs.write(reinterpret_cast<const char*>(&t.key.trans_b), sizeof(t.key.trans_b));
        ofs.write(reinterpret_cast<const char*>(&odt_u8), sizeof(odt_u8));
        ofs.write(reinterpret_cast<const char*>(&t.key.batch), sizeof(t.key.batch));
        ofs.write(reinterpret_cast<const char*>(&t.a_addr_lo_idx), sizeof(t.a_addr_lo_idx));
        ofs.write(reinterpret_cast<const char*>(&t.b_addr_lo_idx), sizeof(t.b_addr_lo_idx));
        ofs.write(reinterpret_cast<const char*>(&t.c_addr_lo_idx), sizeof(t.c_addr_lo_idx));
        ofs.write(reinterpret_cast<const char*>(&t.sob_addr_idx), sizeof(t.sob_addr_idx));
        ofs.write(reinterpret_cast<const char*>(&t.cout1_addr_lo_idx), sizeof(t.cout1_addr_lo_idx));
        ofs.write(reinterpret_cast<const char*>(&t.delta_a), sizeof(t.delta_a));
        ofs.write(reinterpret_cast<const char*>(&t.delta_b), sizeof(t.delta_b));
        ofs.write(reinterpret_cast<const char*>(&t.delta_c), sizeof(t.delta_c));
        ofs.write(reinterpret_cast<const char*>(&t.delta_cout1), sizeof(t.delta_cout1));
        ofs.write(reinterpret_cast<const char*>(t.dwords.data()), sizeof(uint32_t) * kGaudi2MmeDescDwords);
        const uint32_t n_descs = static_cast<uint32_t>(t.descs.size());
        ofs.write(reinterpret_cast<const char*>(&n_descs), sizeof(n_descs));
        for (const auto& d : t.descs) {
            ofs.write(reinterpret_cast<const char*>(&d.activation), sizeof(d.activation));
            ofs.write(reinterpret_cast<const char*>(&d.engine_id), sizeof(d.engine_id));
            ofs.write(reinterpret_cast<const char*>(&d.delta_a), sizeof(d.delta_a));
            ofs.write(reinterpret_cast<const char*>(&d.delta_b), sizeof(d.delta_b));
            ofs.write(reinterpret_cast<const char*>(&d.delta_c), sizeof(d.delta_c));
            ofs.write(reinterpret_cast<const char*>(&d.delta_cout1), sizeof(d.delta_cout1));
            ofs.write(reinterpret_cast<const char*>(d.dwords.data()), sizeof(uint32_t) * kGaudi2MmeDescDwords);
        }
    }
    return ofs.good();
}

bool MmeDescriptorCache::load_binary(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0, ver = 0, count = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!ifs || magic != kCacheMagic || (ver < 1u || ver > kCacheVersion)) return false;
    map_.clear();
    for (uint32_t i = 0; i < count; ++i) {
        MmeDescriptorTemplate t{};
        if (ver <= 2u) {
            LegacyMmeShapeKeyV2 lk{};
            ifs.read(reinterpret_cast<char*>(&lk), sizeof(lk));
            t.key.m         = lk.m;
            t.key.k         = lk.k;
            t.key.n         = lk.n;
            t.key.dtype     = static_cast<MmeDType>(lk.dtype);
            t.key.trans_a   = lk.trans_a;
            t.key.trans_b   = lk.trans_b;
            t.key.out_dtype = MmeDType::BF16;
            t.key.batch     = 1u;
        } else {
            uint8_t dt_u8 = 0u;
            uint8_t odt_u8 = 0u;
            ifs.read(reinterpret_cast<char*>(&t.key.m), sizeof(t.key.m));
            ifs.read(reinterpret_cast<char*>(&t.key.k), sizeof(t.key.k));
            ifs.read(reinterpret_cast<char*>(&t.key.n), sizeof(t.key.n));
            ifs.read(reinterpret_cast<char*>(&dt_u8), sizeof(dt_u8));
            ifs.read(reinterpret_cast<char*>(&t.key.trans_a), sizeof(t.key.trans_a));
            ifs.read(reinterpret_cast<char*>(&t.key.trans_b), sizeof(t.key.trans_b));
            ifs.read(reinterpret_cast<char*>(&odt_u8), sizeof(odt_u8));
            ifs.read(reinterpret_cast<char*>(&t.key.batch), sizeof(t.key.batch));
            t.key.dtype     = static_cast<MmeDType>(dt_u8);
            t.key.out_dtype = static_cast<MmeDType>(odt_u8);
        }
        ifs.read(reinterpret_cast<char*>(&t.a_addr_lo_idx), sizeof(t.a_addr_lo_idx));
        ifs.read(reinterpret_cast<char*>(&t.b_addr_lo_idx), sizeof(t.b_addr_lo_idx));
        ifs.read(reinterpret_cast<char*>(&t.c_addr_lo_idx), sizeof(t.c_addr_lo_idx));
        ifs.read(reinterpret_cast<char*>(&t.sob_addr_idx), sizeof(t.sob_addr_idx));
        if (ver >= 3u) {
            ifs.read(reinterpret_cast<char*>(&t.cout1_addr_lo_idx), sizeof(t.cout1_addr_lo_idx));
            ifs.read(reinterpret_cast<char*>(&t.delta_a), sizeof(t.delta_a));
            ifs.read(reinterpret_cast<char*>(&t.delta_b), sizeof(t.delta_b));
            ifs.read(reinterpret_cast<char*>(&t.delta_c), sizeof(t.delta_c));
            ifs.read(reinterpret_cast<char*>(&t.delta_cout1), sizeof(t.delta_cout1));
        }
        ifs.read(reinterpret_cast<char*>(t.dwords.data()), sizeof(uint32_t) * kGaudi2MmeDescDwords);
        if (ver >= 2u) {
            uint32_t n_descs = 0;
            ifs.read(reinterpret_cast<char*>(&n_descs), sizeof(n_descs));
            t.descs.resize(n_descs);
            for (uint32_t j = 0; j < n_descs; ++j) {
                ifs.read(reinterpret_cast<char*>(&t.descs[j].activation), sizeof(uint16_t));
                ifs.read(reinterpret_cast<char*>(&t.descs[j].engine_id), sizeof(uint16_t));
                if (ver >= 3u) {
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_a), sizeof(int64_t));
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_b), sizeof(int64_t));
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_c), sizeof(int64_t));
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_cout1), sizeof(int64_t));
                }
                ifs.read(reinterpret_cast<char*>(t.descs[j].dwords.data()), sizeof(uint32_t) * kGaudi2MmeDescDwords);
            }
        }
        if (!ifs) return false;
        map_[t.key] = std::move(t);
    }
    return true;
}

} // namespace ge
