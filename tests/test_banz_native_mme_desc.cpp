// SPDX-License-Identifier: Apache-2.0
// Unit & Real-.bzf1 Parity Verification Suite for Clean-Room Native Gaudi 2 MME Compiler.

#include "banz/mme_cache.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/moe_k128_panel.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_failures = 0;

#define EXPECT_TRUE(cond)                                                                      \
    do {                                                                                       \
        if (!(cond)) {                                                                         \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);             \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

#define EXPECT_EQ(a, b)                                                                        \
    do {                                                                                       \
        const auto _va = (a);                                                                  \
        const auto _vb = (b);                                                                  \
        if (_va != _vb) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: %s (0x%llx) != %s (0x%llx)\n",                 \
                         __FILE__, __LINE__, #a,                                               \
                         static_cast<unsigned long long>(_va), #b,                             \
                         static_cast<unsigned long long>(_vb));                                \
            ++g_failures;                                                                      \
        }                                                                                      \
    } while (0)

struct Bzf1Entry {
    ge::MmeShapeKey key;
    ge::MmeDescriptorTemplate tmpl;
};

// Reads all entries from a BZF1 cache file in order (using our clean-room on-disk format).
bool load_all_bzf1_entries(const std::string& path, std::vector<Bzf1Entry>& out) {
    out.clear();
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    uint32_t magic = 0, ver = 0, count = 0;
    ifs.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    ifs.read(reinterpret_cast<char*>(&ver), sizeof(ver));
    ifs.read(reinterpret_cast<char*>(&count), sizeof(count));
    if (!ifs || magic != 0x31465A42u || ver < 1u || ver > 3u) return false;

    out.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        ge::MmeDescriptorTemplate t{};
        if (ver <= 2u) {
            uint8_t dt = 0, pad = 0;
            ifs.read(reinterpret_cast<char*>(&t.key.m), 4);
            ifs.read(reinterpret_cast<char*>(&t.key.k), 4);
            ifs.read(reinterpret_cast<char*>(&t.key.n), 4);
            ifs.read(reinterpret_cast<char*>(&dt), 1);
            ifs.read(reinterpret_cast<char*>(&t.key.trans_a), 1);
            ifs.read(reinterpret_cast<char*>(&t.key.trans_b), 1);
            ifs.read(reinterpret_cast<char*>(&pad), 1);
            t.key.dtype     = static_cast<ge::MmeDType>(dt);
            t.key.out_dtype = ge::MmeDType::BF16;
            t.key.batch     = 1u;
        } else {
            uint8_t dt = 0, odt = 0;
            ifs.read(reinterpret_cast<char*>(&t.key.m), 4);
            ifs.read(reinterpret_cast<char*>(&t.key.k), 4);
            ifs.read(reinterpret_cast<char*>(&t.key.n), 4);
            ifs.read(reinterpret_cast<char*>(&dt), 1);
            ifs.read(reinterpret_cast<char*>(&t.key.trans_a), 1);
            ifs.read(reinterpret_cast<char*>(&t.key.trans_b), 1);
            ifs.read(reinterpret_cast<char*>(&odt), 1);
            ifs.read(reinterpret_cast<char*>(&t.key.batch), 4);
            t.key.dtype     = static_cast<ge::MmeDType>(dt);
            t.key.out_dtype = static_cast<ge::MmeDType>(odt);
        }
        ifs.read(reinterpret_cast<char*>(&t.a_addr_lo_idx), 2);
        ifs.read(reinterpret_cast<char*>(&t.b_addr_lo_idx), 2);
        ifs.read(reinterpret_cast<char*>(&t.c_addr_lo_idx), 2);
        ifs.read(reinterpret_cast<char*>(&t.sob_addr_idx), 2);
        if (ver >= 3u) {
            ifs.read(reinterpret_cast<char*>(&t.cout1_addr_lo_idx), 2);
            ifs.read(reinterpret_cast<char*>(&t.delta_a), 8);
            ifs.read(reinterpret_cast<char*>(&t.delta_b), 8);
            ifs.read(reinterpret_cast<char*>(&t.delta_c), 8);
            ifs.read(reinterpret_cast<char*>(&t.delta_cout1), 8);
        }
        ifs.read(reinterpret_cast<char*>(t.dwords.data()), sizeof(uint32_t) * ge::kGaudi2MmeDescDwords);
        if (ver >= 2u) {
            uint32_t nd = 0;
            ifs.read(reinterpret_cast<char*>(&nd), 4);
            t.descs.resize(nd);
            for (uint32_t j = 0; j < nd; ++j) {
                ifs.read(reinterpret_cast<char*>(&t.descs[j].activation), 2);
                ifs.read(reinterpret_cast<char*>(&t.descs[j].engine_id), 2);
                if (ver >= 3u) {
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_a), 8);
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_b), 8);
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_c), 8);
                    ifs.read(reinterpret_cast<char*>(&t.descs[j].delta_cout1), 8);
                }
                ifs.read(reinterpret_cast<char*>(t.descs[j].dwords.data()),
                         sizeof(uint32_t) * ge::kGaudi2MmeDescDwords);
            }
        }
        if (!ifs) return false;
        out.push_back(Bzf1Entry{t.key, std::move(t)});
    }
    return true;
}

struct FieldMatchStats {
    size_t shapes_tested = 0;
    size_t shapes_valid  = 0;
    size_t shapes_exact_all_descs = 0;
    size_t descs_compared = 0;
    size_t descs_bit_exact = 0;

    // Per-field-group match counts across compared descriptor pairs (same act & engine_id).
    size_t match_brains    = 0; // dw[8..9]
    size_t match_header    = 0; // dw[10..11]
    size_t match_eu        = 0; // dw[12..13]
    size_t match_valid_abc = 0; // validElements[0..4] for A, B, C
    size_t match_tensor_a  = 0; // dw[14..35]
    size_t match_tensor_b  = 0; // dw[36..57]
    size_t match_tensor_c  = 0; // dw[58..79]
    size_t match_sync      = 0; // dw[80..84]
    size_t match_agu_in    = 0; // dw[85..134]
    size_t match_agu_out   = 0; // dw[137..156]
    size_t match_sp_m1     = 0; // dw[135,136,157]
    size_t match_loops     = 0; // dw[158..163]
    size_t match_tail_cfg  = 0; // dw[164..181]

    uint64_t total_dwords   = 0;
    uint64_t matched_dwords = 0;
};

bool range_eq(const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& a,
              const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& b,
              size_t lo, size_t hi_excl) {
    for (size_t i = lo; i < hi_excl; ++i) {
        if (a[i] != b[i]) return false;
    }
    return true;
}

void compare_entry(const Bzf1Entry& ref, FieldMatchStats& st, bool verbose_mismatch = false) {
    ++st.shapes_tested;
    auto comp = ge::compile_gaudi2_mme_descriptor(ref.key);
    EXPECT_TRUE(comp.ok);
    if (!comp.ok) return;

    std::string verr;
    const bool valid = ge::validate_gaudi2_mme_desc(comp.tmpl, &verr);
    if (!valid) {
        std::fprintf(stderr, "[FAIL] validate failed for M=%u K=%u N=%u B=%u: %s\n",
                     ref.key.m, ref.key.k, ref.key.n, ref.key.batch, verr.c_str());
        ++g_failures;
        return;
    }
    ++st.shapes_valid;

    const auto& rds = ref.tmpl.descs;
    const auto& sds = comp.tmpl.descs;
    const size_t n_cmp = std::min(rds.size(), sds.size());
    bool all_exact = (rds.size() == sds.size());

    for (size_t i = 0; i < n_cmp; ++i) {
        const auto& r = rds[i].dwords;
        const auto& s = sds[i].dwords;
        ++st.descs_compared;

        size_t dw_ok = 0;
        for (size_t k = 0; k < ge::kGaudi2MmeDescDwords; ++k) {
            if (r[k] == s[k]) ++dw_ok;
        }
        st.total_dwords   += ge::kGaudi2MmeDescDwords;
        st.matched_dwords += dw_ok;

        if (dw_ok == ge::kGaudi2MmeDescDwords &&
            rds[i].activation == sds[i].activation &&
            rds[i].engine_id == sds[i].engine_id) {
            ++st.descs_bit_exact;
        } else {
            all_exact = false;
            if (verbose_mismatch && i < 2u) {
                std::printf("  [DIFF] M=%u K=%u N=%u B=%u dt=%u->%u ta=%u tb=%u geo=%s act=%u eng=%u (ref_nd=%zu synth_nd=%zu, dw_match=%zu/182)\n",
                            ref.key.m, ref.key.k, ref.key.n, ref.key.batch,
                            static_cast<unsigned>(ref.key.dtype), static_cast<unsigned>(ref.key.out_dtype),
                            static_cast<unsigned>(ref.key.trans_a), static_cast<unsigned>(ref.key.trans_b),
                            ge::mme_geometry_name(comp.selected_geometry),
                            rds[i].activation, rds[i].engine_id, rds.size(), sds.size(), dw_ok);
                size_t shown = 0;
                for (size_t k = 0; k < ge::kGaudi2MmeDescDwords && shown < 10u; ++k) {
                    if (r[k] != s[k]) {
                        std::printf("         dw[%3zu]: ref=0x%08x synth=0x%08x\n", k, r[k], s[k]);
                        ++shown;
                    }
                }
            }
        }

        if (range_eq(r, s, 8, 10))   ++st.match_brains;
        if (range_eq(r, s, 10, 12))  ++st.match_header;
        if (range_eq(r, s, 12, 14))  ++st.match_eu;
        if (range_eq(r, s, 14, 19) && range_eq(r, s, 36, 41) && range_eq(r, s, 58, 63)) {
            ++st.match_valid_abc;
        }
        if (range_eq(r, s, 14, 36))  ++st.match_tensor_a;
        if (range_eq(r, s, 36, 58))  ++st.match_tensor_b;
        if (range_eq(r, s, 58, 80))  ++st.match_tensor_c;
        if (range_eq(r, s, 80, 85))  ++st.match_sync;
        if (range_eq(r, s, 85, 135)) ++st.match_agu_in;
        if (range_eq(r, s, 137, 157)) ++st.match_agu_out;
        if (r[135] == s[135] && r[136] == s[136] && r[157] == s[157]) ++st.match_sp_m1;
        if (range_eq(r, s, 158, 164)) ++st.match_loops;
        if (range_eq(r, s, 164, 182)) ++st.match_tail_cfg;
    }

    if (all_exact) {
        ++st.shapes_exact_all_descs;
    }
}

void print_stats(const char* label, const FieldMatchStats& st) {
    auto pct = [](size_t a, size_t b) -> double {
        return (b == 0u) ? 0.0 : (100.0 * static_cast<double>(a) / static_cast<double>(b));
    };
    const double dw_pct = (st.total_dwords == 0u)
                              ? 0.0
                              : (100.0 * static_cast<double>(st.matched_dwords) /
                                 static_cast<double>(st.total_dwords));
    std::printf(
        "\n[%s]\n"
        "  shapes_tested=%zu valid=%zu/%zu (%.2f%%) bit_exact_shapes=%zu (%.2f%%)\n"
        "  descs_compared=%zu bit_exact_descs=%zu (%.2f%%) dword_match=%llu/%llu (%.2f%%)\n"
        "  field_match: brains=%.1f%% header=%.1f%% eu=%.1f%% validABC=%.1f%% "
        "tenA=%.1f%% tenB=%.1f%% tenC=%.1f%%\n"
        "               sync=%.1f%% aguIn=%.1f%% aguOut=%.1f%% spM1=%.1f%% "
        "loops=%.1f%% tailCfg=%.1f%%\n",
        label,
        st.shapes_tested, st.shapes_valid, st.shapes_tested, pct(st.shapes_valid, st.shapes_tested),
        st.shapes_exact_all_descs, pct(st.shapes_exact_all_descs, st.shapes_tested),
        st.descs_compared, st.descs_bit_exact, pct(st.descs_bit_exact, st.descs_compared),
        static_cast<unsigned long long>(st.matched_dwords),
        static_cast<unsigned long long>(st.total_dwords),
        dw_pct,
        pct(st.match_brains, st.descs_compared),
        pct(st.match_header, st.descs_compared),
        pct(st.match_eu, st.descs_compared),
        pct(st.match_valid_abc, st.descs_compared),
        pct(st.match_tensor_a, st.descs_compared),
        pct(st.match_tensor_b, st.descs_compared),
        pct(st.match_tensor_c, st.descs_compared),
        pct(st.match_sync, st.descs_compared),
        pct(st.match_agu_in, st.descs_compared),
        pct(st.match_agu_out, st.descs_compared),
        pct(st.match_sp_m1, st.descs_compared),
        pct(st.match_loops, st.descs_compared),
        pct(st.match_tail_cfg, st.descs_compared));
}

void test_basic_contracts() {
    std::printf("=== Test 1: Basic Hardware Encodings, Options & Validation ===\n");
    EXPECT_EQ(ge::gaudi2_mme_hw_dtype(ge::MmeDType::FP16), 8u);
    EXPECT_EQ(ge::gaudi2_mme_hw_dtype(ge::MmeDType::BF16), 9u);
    EXPECT_EQ(ge::gaudi2_mme_hw_dtype(ge::MmeDType::FP32), 10u);
    EXPECT_EQ(ge::gaudi2_mme_hw_dtype(ge::MmeDType::FP8_143), 12u);
    EXPECT_EQ(ge::gaudi2_mme_hw_dtype(ge::MmeDType::FP8_152), 13u);

    // Invalid zero-dim shapes must fail closed.
    EXPECT_TRUE(!ge::compile_gaudi2_mme_descriptor(ge::MmeShapeKey{0, 128, 128}).ok);
    EXPECT_TRUE(!ge::compile_gaudi2_mme_descriptor(ge::MmeShapeKey{128, 0, 128}).ok);
    EXPECT_TRUE(!ge::compile_gaudi2_mme_descriptor(ge::MmeShapeKey{128, 128, 0}).ok);

    // Exercise all 7 explicit geometries + SRAM/HBM + RMW BF16 ADD + custom FP8 bias.
    const std::array<ge::MmeGeometry, 7> geos = {
        ge::MmeGeometry::Sym2x2_W,
        ge::MmeGeometry::Sym2x2_H,
        ge::MmeGeometry::Wide4x1,
        ge::MmeGeometry::Tall1x4,
        ge::MmeGeometry::Small2x1_Bgemm4x,
        ge::MmeGeometry::Sym2x2_Bgemm2x,
        ge::MmeGeometry::Tall1x2,
    };
    for (ge::MmeGeometry g : geos) {
        ge::NativeMmeOptions opts{};
        opts.geometry = g;
        opts.mem_a = ge::MmeMemorySpace::SRAM;
        opts.mem_b = ge::MmeMemorySpace::HBM;
        opts.mem_c = ge::MmeMemorySpace::SRAM;
        opts.enable_rmw_bf16_add = true;
        ge::MmeShapeKey k{64, 512, 256, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1};
        auto res = ge::compile_gaudi2_mme_descriptor(k, opts);
        EXPECT_TRUE(res.ok);
        std::string verr;
        EXPECT_TRUE(ge::validate_gaudi2_mme_desc(res.tmpl, &verr));
        auto dec = ge::decode_gaudi2_mme_desc(res.tmpl.dwords);
        EXPECT_EQ(dec.user_data, ge::kGaudi2MmeUserDataRmwBf16Add);
        EXPECT_EQ(dec.rate_limiter, ge::kGaudi2MmeDefaultRateLimiter);

        // Verify runtime patching works cleanly with 64-bit HBM + SRAM addresses.
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> patched{};
        const uint64_t va_a = 0x1000001000000ULL;
        const uint64_t va_b = 0x1000080000000ULL;
        const uint64_t va_c = 0x000007FF00000ULL; // Gaudi 2 SRAM VA range
        const uint32_t sob  = 0x04004000u;
        EXPECT_TRUE(res.tmpl.patch_into(va_a, va_b, va_c, sob, patched));
        auto pdec = ge::decode_gaudi2_mme_desc(patched);
        EXPECT_EQ(pdec.base_a, va_a);
        EXPECT_EQ(pdec.base_b, va_b);
        EXPECT_EQ(pdec.base_cout0, va_c);
        EXPECT_EQ(pdec.sync_obj[1], sob);
    }
    // [W12-Audit P0-3] Verify Small2x1_Bgemm4x covers full 65..128 rows without row skipping!
    {
        for (uint32_t m_test : {72u, 96u, 128u}) {
            ge::MmeShapeKey k{m_test, 512u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
            auto res = ge::compile_gaudi2_mme_descriptor(k);
            EXPECT_TRUE(res.ok);
            EXPECT_EQ(static_cast<uint32_t>(res.selected_geometry),
                      static_cast<uint32_t>(ge::MmeGeometry::Small2x1_Bgemm4x));
            EXPECT_EQ(res.num_activations, 1u);
            auto dec = ge::decode_gaudi2_mme_desc(res.tmpl.dwords);
            const uint32_t exp_sp = ((m_test + 1u) / 2u) - 1u;
            EXPECT_EQ(dec.spatial_m1_a, exp_sp);
            EXPECT_EQ(dec.spatial_m1_cout, exp_sp);
            EXPECT_EQ(dec.tensor_a.loop_stride[1], static_cast<int32_t>(128u * 512u));
            EXPECT_EQ(dec.tensor_c.loop_stride[1], static_cast<int32_t>(128u * 128u));
        }
        // Forced Small2x1_Bgemm4x with M=200 must step by 128 rows (2 activations: 128 + 72 rows).
        ge::NativeMmeOptions s21_opts{};
        s21_opts.geometry = ge::MmeGeometry::Small2x1_Bgemm4x;
        s21_opts.enable_sb_reuse = false;
        auto res200 = ge::compile_gaudi2_mme_descriptor(
            ge::MmeShapeKey{200u, 512u, 128u, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u}, s21_opts);
        EXPECT_TRUE(res200.ok);
        EXPECT_EQ(res200.num_activations, 2u);
        auto d0 = ge::decode_gaudi2_mme_desc(res200.tmpl.descs[0].dwords);
        auto d1 = ge::decode_gaudi2_mme_desc(res200.tmpl.descs[2].dwords);
        EXPECT_EQ(d0.spatial_m1_a, 63u);  // 128 rows [0..127]
        EXPECT_EQ(d1.spatial_m1_a, 35u);  // 72 rows [128..199]
        EXPECT_EQ(d1.tensor_a.start_offset[0], static_cast<int32_t>(128u * 512u));
        EXPECT_EQ(d1.tensor_c.start_offset[0], static_cast<int32_t>(128u * 128u));
    }

    // [W12-Audit P0-3] Explicit fail-closed guards for unverified transpose / FP8 interleave modes.
    {
        // 1. trans_a != 0 on Sym2x2_H and Tall1x4 must fail closed.
        ge::NativeMmeOptions o_h{}; o_h.geometry = ge::MmeGeometry::Sym2x2_H;
        auto r_ta_h = ge::compile_gaudi2_mme_descriptor(
            ge::MmeShapeKey{512u, 512u, 256u, ge::MmeDType::BF16, 1u, 1u, ge::MmeDType::BF16, 1u}, o_h);
        EXPECT_TRUE(!r_ta_h.ok && !r_ta_h.error.empty());

        ge::NativeMmeOptions o_t4{}; o_t4.geometry = ge::MmeGeometry::Tall1x4;
        auto r_ta_t4 = ge::compile_gaudi2_mme_descriptor(
            ge::MmeShapeKey{1024u, 512u, 128u, ge::MmeDType::BF16, 1u, 1u, ge::MmeDType::BF16, 1u}, o_t4);
        EXPECT_TRUE(!r_ta_t4.ok && !r_ta_t4.error.empty());

        // Auto-selected Sym2x2_H / Tall1x4 with trans_a=1 must also fail closed.
        auto r_ta_auto_t4 = ge::compile_gaudi2_mme_descriptor(
            ge::MmeShapeKey{1024u, 512u, 128u, ge::MmeDType::BF16, 1u, 1u, ge::MmeDType::BF16, 1u});
        EXPECT_TRUE(!r_ta_auto_t4.ok && !r_ta_auto_t4.error.empty());

        // 2. fp8_in && trans_a != 0 must fail closed across all geometries.
        for (ge::MmeDType fdt : {ge::MmeDType::FP8_143, ge::MmeDType::FP8_152}) {
            auto r_fp8_ta = ge::compile_gaudi2_mme_descriptor(
                ge::MmeShapeKey{128u, 512u, 512u, fdt, 1u, 1u, ge::MmeDType::BF16, 1u});
            EXPECT_TRUE(!r_fp8_ta.ok && !r_fp8_ta.error.empty());
        }

        // 3. fp8_in && Tall1x4 && trans_b == 0 must fail closed (both Auto and explicit).
        for (ge::MmeDType fdt : {ge::MmeDType::FP8_143, ge::MmeDType::FP8_152}) {
            auto r_fp8_t4_tb0 = ge::compile_gaudi2_mme_descriptor(
                ge::MmeShapeKey{1024u, 512u, 128u, fdt, 0u, 0u, ge::MmeDType::BF16, 1u}, o_t4);
            EXPECT_TRUE(!r_fp8_t4_tb0.ok && !r_fp8_t4_tb0.error.empty());

            // Whereas FP8 Tall1x4 with trans_b == 1 remains valid!
            auto r_fp8_t4_tb1 = ge::compile_gaudi2_mme_descriptor(
                ge::MmeShapeKey{1024u, 512u, 128u, fdt, 0u, 1u, ge::MmeDType::BF16, 1u}, o_t4);
            EXPECT_TRUE(r_fp8_t4_tb1.ok);
        }
    }
    std::printf("  [PASS] All 7 explicit geometries, Small2x1 65..128 coverage, fail-closed guards, SRAM/HBM patching & validation OK\n");
}

// Minimal FIPS 180-4 SHA-256 implementation for deterministic, zero-dependency
// bit-exact verification of 182-dword Gaudi 2 MME hardware descriptors on CPU-only CI.
class Sha256 {
public:
    void update(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_bits_ += static_cast<uint64_t>(len) * 8u;
        while (len > 0u) {
            const size_t take = std::min(len, size_t{64u} - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                compress(buf_);
                buf_len_ = 0u;
            }
        }
    }

    std::string final_hex() {
        const uint64_t bits = total_bits_;
        const uint8_t pad = 0x80u;
        update(&pad, 1u);
        const uint8_t zero = 0u;
        while (buf_len_ != 56u) {
            update(&zero, 1u);
        }
        uint8_t len_be[8]{};
        for (int i = 0; i < 8; ++i) {
            len_be[i] = static_cast<uint8_t>((bits >> (56 - i * 8)) & 0xFFu);
        }
        update(len_be, 8u);
        char out[65]{};
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9u, "%08x", h_[i]);
        }
        return std::string(out, 64u);
    }

private:
    static constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void compress(const uint8_t b[64]) {
        static constexpr std::array<uint32_t, 64> kRoundConst = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
        };
        uint32_t w[64]{};
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(b[i * 4u]) << 24u) |
                   (static_cast<uint32_t>(b[i * 4u + 1u]) << 16u) |
                   (static_cast<uint32_t>(b[i * 4u + 2u]) << 8u) |
                   static_cast<uint32_t>(b[i * 4u + 3u]);
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = rotr(w[i - 15u], 7u) ^ rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3u);
            const uint32_t s1 = rotr(w[i - 2u], 17u) ^ rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10u);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3];
        uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t s1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + s1 + ch + kRoundConst[i] + w[i];
            const uint32_t s0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj = (a & bb) ^ (a & c) ^ (bb & c);
            const uint32_t t2 = s0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = bb; bb = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += bb; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
    }

    uint32_t h_[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t buf_[64]{};
    size_t buf_len_ = 0u;
    uint64_t total_bits_ = 0u;
};

std::string sha256_mme_descriptors(const ge::MmeDescriptorTemplate& tmpl) {
    Sha256 sha;
    for (const auto& d : tmpl.descs) {
        const uint8_t hdr[4] = {
            static_cast<uint8_t>(d.activation & 0xFFu),
            static_cast<uint8_t>((d.activation >> 8u) & 0xFFu),
            static_cast<uint8_t>(d.engine_id & 0xFFu),
            static_cast<uint8_t>((d.engine_id >> 8u) & 0xFFu),
        };
        sha.update(hdr, sizeof(hdr));
        for (uint32_t w : d.dwords) {
            const uint8_t le[4] = {
                static_cast<uint8_t>(w & 0xFFu),
                static_cast<uint8_t>((w >> 8u) & 0xFFu),
                static_cast<uint8_t>((w >> 16u) & 0xFFu),
                static_cast<uint8_t>((w >> 24u) & 0xFFu),
            };
            sha.update(le, sizeof(le));
        }
    }
    return sha.final_hex();
}

struct GoldenHwShape {
    const char* source_cache;
    ge::MmeShapeKey key;
    ge::MmeGeometry geometry;
    uint32_t num_activations;
    size_t num_descs;
    std::array<uint32_t, 6> dw8_13; // brains[8..9], header[10..11], eu[12..13] of desc[0]
    const char* sha256_all_descs;   // SHA-256 over every (act, eng, 182 dwords) from real .bzf1
};

// 16 real hardware golden reference shapes extracted directly from Gaudi 2 .bzf1 caches
// (glm53_mme_tp4_p7.bzf1 & qwen4_mme_tp1_allfp8_p6.bzf1), spanning all 7 hardware geometries,
// BF16 / FP8_143 / FP32 dtypes, BF16 / FP32 outputs, trans_b={0,1}, Decode, Prefill, and BGEMM.
void test_embedded_golden_hardware_parity() {
    std::printf("\n=== Test 2: Embedded 16-Shape Real-Hardware 182-Dword Golden Parity (Zero-Skip CI) ===\n");

    // Verify FIPS 180-4 SHA-256 vector ("abc") so the digest primitive itself is self-checked.
    {
        Sha256 sanity;
        sanity.update("abc", 3u);
        EXPECT_TRUE(sanity.final_hex() ==
                    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    static const std::array<GoldenHwShape, 16> kGolden16 = {{
        {"glm53_mme_tp4_p7",
         {1, 2048, 8192, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Wide4x1, 2u, 4u,
         {0xc0c0c0c1u, 0x00c2c0c0u, 0x9c7e0803u, 0x01020000u, 0x10759c3fu, 0x10359cbfu},
         "59e9895e34d001478f20314ae02f91b5891d2fc7644ce1085dba352bd0593ab6"},
        {"glm53_mme_tp4_p7",
         {1, 2048, 12288, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Wide4x1, 3u, 6u,
         {0xc0c0c0c1u, 0x00c2c0c0u, 0x997e0803u, 0x01020000u, 0x10759c3fu, 0x10359cbfu},
         "1017ad322b5639a1961393c689bb6bf77d653f16203a8f30b14696b2b312ac35"},
        {"glm53_mme_tp4_p7",
         {18, 4096, 16384, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Wide4x1, 8u, 16u,
         {0x0000c0c1u, 0x00c2c0c0u, 0x993e0803u, 0x01020000u, 0x10759c3fu, 0x10359cbfu},
         "bf44e42a78a62534cc80e29170f2495eae01ee6319bd01b5ec72303ec129aadd"},
        {"glm53_mme_tp4_p7",
         {16, 16384, 512, ge::MmeDType::FP8_143, 0, 0, ge::MmeDType::FP32, 1},
         ge::MmeGeometry::Sym2x2_W, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0xac6c8801u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "7e4d123a93e34ebee6c9397bf9808f63c0ac1edb527d0088ff84dc2133d6a91c"},
        {"glm53_mme_tp4_p7",
         {2048, 4096, 512, ge::MmeDType::BF16, 0, 0, ge::MmeDType::FP32, 1},
         ge::MmeGeometry::Sym2x2_W, 4u, 8u,
         {0x0000c2c0u, 0x00c2c0c0u, 0xa92c8801u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "46a41825b03a22ebbabd07c980cc336ce3325b49d9fcf5e4012a095324a34155"},
        {"glm53_mme_tp4_p7",
         {4096, 4096, 256, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Sym2x2_H, 4u, 8u,
         {0x0000c2c0u, 0x00c2c0c0u, 0x992c8803u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "8b3e78bcd28990a472c621f3a7ec7a9a45579cc39134f23b129863e408440be5"},
        {"glm53_mme_tp4_p7",
         {2048, 512, 128, ge::MmeDType::BF16, 0, 1, ge::MmeDType::FP32, 1},
         ge::MmeGeometry::Tall1x4, 1u, 2u,
         {0xc0c0c2c0u, 0x00c6c0c0u, 0xa961f003u, 0x01020400u, 0x114a0e3fu, 0x110a0ebfu},
         "35dea9b7f496b6421406773f6616c03a8898e5680c4d68650905e0e5f1a36730"},
        {"glm53_mme_tp4_p7",
         {64, 64, 128, ge::MmeDType::BF16, 0, 0, ge::MmeDType::FP32, 1024},
         ge::MmeGeometry::Small2x1_Bgemm4x, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0xa96c8801u, 0x01020400u, 0x000d801du, 0x000d801du},
         "0cdfcf253b9bcdacf5ef2d303fb4453995c3e6736c6f22e57c4611f95bfd67f4"},
        {"glm53_mme_tp4_p7",
         {256, 512, 256, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 12},
         ge::MmeGeometry::Sym2x2_Bgemm2x, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0x996c8803u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "bd8423bd443225d13c3fd3dec9acdeb0cbf00b697f3f9d3a15b732422cb1c3bc"},
        {"glm53_mme_tp4_p7",
         {64, 256, 512, ge::MmeDType::BF16, 0, 0, ge::MmeDType::BF16, 12},
         ge::MmeGeometry::Wide4x1, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0x997e0801u, 0x01020000u, 0x10759c3fu, 0x10359cbfu},
         "130eb91149cecc285047aae8990ecbc88c2e22fb0b6a478fa338ef45fff61c67"},
        {"qwen4_mme_tp1_allfp8_p6",
         {1, 2048, 512, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Sym2x2_W, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0x996c8803u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "bff87631d901d3c51eabffe120295bfe6be8daecebbe2250a954cc0039ff8c45"},
        {"qwen4_mme_tp1_allfp8_p6",
         {1, 2048, 512, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Sym2x2_W, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0x9c6c8803u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "fb35f7c9ee2389028a45ccd7e567891e7f73c06bbcd794c4370beeab1627a023"},
        {"qwen4_mme_tp1_allfp8_p6",
         {1, 2048, 256, ge::MmeDType::FP32, 0, 1, ge::MmeDType::FP32, 1},
         ge::MmeGeometry::Sym2x2_Bgemm2x, 1u, 2u,
         {0xc0c0c0c0u, 0x00c2c0c0u, 0xaa6c8803u, 0x01020000u, 0x6f8d807du, 0x6b0fc07du},
         "cddfd2d38acfc1b0feb5ff22a4c3e43674ce27e6f0f3f0f25449cb380ff494f8"},
        {"qwen4_mme_tp1_allfp8_p6",
         {160, 2048, 1, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Tall1x2, 1u, 2u,
         {0xc0c0c0c0u, 0x00c6c0c0u, 0x9961f003u, 0x01020400u, 0x000a0e1fu, 0x000a0e1fu},
         "deb694d8aa310a1b545c326f4194ae5f6090b1c54814bcf7c05620bb605bdb15"},
        {"qwen4_mme_tp1_allfp8_p6",
         {1024, 2048, 640, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Tall1x4, 1u, 2u,
         {0xc0c0c0c1u, 0x00c6c0c0u, 0x9c61f003u, 0x01020400u, 0x114a0e3fu, 0x110a0ebfu},
         "ec2a118ef665c8f29690ab7c630ea2d180d9105e9a0fc0e0e56e0ed67ffb156b"},
        {"qwen4_mme_tp1_allfp8_p6",
         {72, 256, 8192, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
         ge::MmeGeometry::Wide4x1, 2u, 4u,
         {0xc0c0c0c1u, 0x00c2c0c0u, 0x9c7e0803u, 0x01020000u, 0x10759c3fu, 0x10359cbfu},
         "ee30f8a7a48341bd8d87c193e4db16765debe42adbeac79c1ae704bbfdd42074"},
    }};

    size_t matched_shapes = 0u;
    size_t total_descs_verified = 0u;
    for (const auto& g : kGolden16) {
        auto comp = ge::compile_gaudi2_mme_descriptor(g.key);
        EXPECT_TRUE(comp.ok);
        if (!comp.ok) continue;
        std::string verr;
        EXPECT_TRUE(ge::validate_gaudi2_mme_desc(comp.tmpl, &verr));
        EXPECT_EQ(static_cast<uint32_t>(comp.selected_geometry),
                  static_cast<uint32_t>(g.geometry));
        EXPECT_EQ(comp.num_activations, g.num_activations);
        EXPECT_EQ(comp.tmpl.descs.size(), g.num_descs);
        if (comp.tmpl.descs.empty()) continue;

        for (size_t reg = 0u; reg < g.dw8_13.size(); ++reg) {
            EXPECT_EQ(comp.tmpl.descs[0].dwords[8u + reg], g.dw8_13[reg]);
        }

        const std::string got_sha = sha256_mme_descriptors(comp.tmpl);
        if (got_sha != g.sha256_all_descs) {
            std::fprintf(
                stderr,
                "[FAIL] Golden 182-dword SHA-256 mismatch for %s M=%u K=%u N=%u B=%u dt=%u->%u tb=%u:\n"
                "       got=%s\n       exp=%s\n",
                g.source_cache, g.key.m, g.key.k, g.key.n, g.key.batch,
                static_cast<unsigned>(g.key.dtype), static_cast<unsigned>(g.key.out_dtype),
                static_cast<unsigned>(g.key.trans_b), got_sha.c_str(), g.sha256_all_descs);
            ++g_failures;
        } else {
            ++matched_shapes;
            total_descs_verified += comp.tmpl.descs.size();
        }
    }

    // Negative tamper check: flipping 1 bit in a synthesized 182-dword descriptor MUST break the SHA-256.
    {
        auto comp = ge::compile_gaudi2_mme_descriptor(kGolden16[0].key);
        EXPECT_TRUE(comp.ok && !comp.tmpl.descs.empty());
        if (comp.ok && !comp.tmpl.descs.empty()) {
            comp.tmpl.descs[0].dwords[10] ^= 1u;
            EXPECT_TRUE(sha256_mme_descriptors(comp.tmpl) != kGolden16[0].sha256_all_descs);
        }
    }

    EXPECT_EQ(matched_shapes, kGolden16.size());
    std::printf(
        "  [PASS] Embedded golden hardware parity: %zu/%zu shapes bit-exact (%zu x 182-dword descriptors, %zu total dwords verified via SHA-256)\n",
        matched_shapes, kGolden16.size(), total_descs_verified,
        total_descs_verified * ge::kGaudi2MmeDescDwords);
}

void test_bzf1_parity(const std::string& cache_path, const char* tag, bool dump_diffs = false) {
    if (!fs::exists(cache_path)) {
        std::fprintf(stderr, "[FAIL] Requested .bzf1 cache not found: %s\n", cache_path.c_str());
        ++g_failures;
        return;
    }

    std::vector<Bzf1Entry> entries;
    if (!load_all_bzf1_entries(cache_path, entries) || entries.empty()) {
        std::fprintf(stderr, "[FAIL] Failed to parse .bzf1 cache (or empty): %s\n", cache_path.c_str());
        ++g_failures;
        return;
    }
    std::printf("\n=== Test 4 (%s): Loaded %zu real shapes from %s ===\n",
                tag, entries.size(), cache_path.c_str());

    FieldMatchStats all_st{};
    FieldMatchStats decode_bf16{};
    FieldMatchStats decode_fp8{};
    FieldMatchStats prefill_bf16{};
    FieldMatchStats prefill_fp8{};
    FieldMatchStats bgemm_st{};

    size_t diffs_printed = 0u;
    for (const auto& e : entries) {
        const size_t prev_exact = all_st.shapes_exact_all_descs;
        const bool show = dump_diffs && (diffs_printed < 12u) && (e.key.batch == 1u) && (e.key.m <= 64u);
        compare_entry(e, all_st, show);
        if (show && all_st.shapes_exact_all_descs == prev_exact) ++diffs_printed;
        const bool is_bg = (e.key.batch > 1u);
        const bool is_dec = (!is_bg && e.key.m <= 64u);
        const bool is_pre = (!is_bg && e.key.m > 64u);
        const bool is_fp8 = (e.key.dtype == ge::MmeDType::FP8_143 || e.key.dtype == ge::MmeDType::FP8_152);
        const bool is_bf16 = (e.key.dtype == ge::MmeDType::BF16);

        if (is_bg) compare_entry(e, bgemm_st, false);
        else if (is_dec && is_bf16) compare_entry(e, decode_bf16, false);
        else if (is_dec && is_fp8)  compare_entry(e, decode_fp8, false);
        else if (is_pre && is_bf16) compare_entry(e, prefill_bf16, false);
        else if (is_pre && is_fp8)  compare_entry(e, prefill_fp8, false);
    }

    print_stats((std::string(tag) + " ALL").c_str(), all_st);
    print_stats((std::string(tag) + " DECODE BF16").c_str(), decode_bf16);
    print_stats((std::string(tag) + " DECODE FP8").c_str(), decode_fp8);
    print_stats((std::string(tag) + " PREFILL BF16").c_str(), prefill_bf16);
    print_stats((std::string(tag) + " PREFILL FP8").c_str(), prefill_fp8);
    print_stats((std::string(tag) + " BGEMM").c_str(), bgemm_st);

    // Every single synthesized descriptor across ALL loaded shapes must validate cleanly!
    EXPECT_EQ(all_st.shapes_valid, all_st.shapes_tested);

    // Check high-bar register parity on canonical decode & BGEMM benchmarks in this cache.
    const double overall_dw_pct = 100.0 * static_cast<double>(all_st.matched_dwords) /
                                  static_cast<double>(std::max<uint64_t>(all_st.total_dwords, 1u));
    const double decode_bf16_dw = 100.0 * static_cast<double>(decode_bf16.matched_dwords) /
                                  static_cast<double>(std::max<uint64_t>(decode_bf16.total_dwords, 1u));
    const double decode_fp8_dw  = 100.0 * static_cast<double>(decode_fp8.matched_dwords) /
                                  static_cast<double>(std::max<uint64_t>(decode_fp8.total_dwords, 1u));
    EXPECT_TRUE(overall_dw_pct >= 90.0);
    if (decode_bf16.total_dwords > 0u) EXPECT_TRUE(decode_bf16_dw >= 95.0);
    if (decode_fp8.total_dwords > 0u)  EXPECT_TRUE(decode_fp8_dw >= 95.0);

    // Verify canonical anchor shapes are 100% bit-exact (182/182 dwords on every activation & engine)!
    ge::MmeDescriptorCache cache;
    EXPECT_TRUE(cache.load_binary(cache_path));
    const std::vector<ge::MmeShapeKey> anchors = {
        {1, 2048, 512,  ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {1, 2048, 512,  ge::MmeDType::BF16,    0, 1, ge::MmeDType::BF16, 1},
        {1, 2048, 512,  ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
        {1, 128,  2048, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {1, 2048, 8192, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
        {1, 2048, 12288,ge::MmeDType::BF16,    0, 1, ge::MmeDType::BF16, 1},
        {2048, 4096, 512, ge::MmeDType::BF16,  0, 0, ge::MmeDType::FP32, 1},
        {2048, 512,  128, ge::MmeDType::BF16,  0, 1, ge::MmeDType::FP32, 1},
        {64,   64,   128, ge::MmeDType::BF16,  0, 0, ge::MmeDType::FP32, 1024},
        {16,   16,   128, ge::MmeDType::BF16,  0, 0, ge::MmeDType::BF16, 16},
        {256,  512,  256, ge::MmeDType::BF16,  0, 1, ge::MmeDType::BF16, 12},
        {64,   256,  512, ge::MmeDType::BF16,  0, 0, ge::MmeDType::BF16, 12},
    };
    size_t anchors_found = 0;
    size_t anchors_exact = 0;
    for (const auto& ak : anchors) {
        auto hit = cache.lookup(ak);
        if (!hit.has_value()) continue;
        ++anchors_found;
        Bzf1Entry be{ak, *hit};
        FieldMatchStats ast{};
        compare_entry(be, ast, true);
        if (ast.shapes_exact_all_descs == 1u) {
            ++anchors_exact;
        }
    }
    std::printf("  [%s ANCHORS] bit_exact=%zu/%zu\n", tag, anchors_exact, anchors_found);
    EXPECT_EQ(anchors_exact, anchors_found);
}

void test_novel_shapes_and_cache_fallback(const std::string& cache_path) {
    std::printf("\n=== Test 3: Novel Shapes NOT in .bzf1 & lookup_or_synthesize() ===\n");
    ge::MmeDescriptorCache cache;
    bool loaded = false;
    if (!cache_path.empty()) {
        loaded = cache.load_binary(cache_path);
        EXPECT_TRUE(loaded);
    }
    const size_t initial_size = cache.size();

    // Novel shapes guaranteed NOT in glm53_mme_tp4_p7.bzf1 (plus arbitrary M=48,96,384,768,1536 x K=4096 x N=4096
    // tested on-the-fly with zero libSynapse.so).
    const std::vector<ge::MmeShapeKey> novel_not_in_glm53 = {
        {48,   4096, 4096, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {48,   3584, 4096, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
        {96,   4096, 4096, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {96,   3584, 4096, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::FP32, 1},
        {384,  4096, 4096, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {384,  3584, 4096, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
        {768,  4096, 4096, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {768,  3584, 4096, ge::MmeDType::FP8_143, 0, 0, ge::MmeDType::BF16, 1},
        {1536, 4096, 4096, ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 1},
        {1536, 3584, 4096, ge::MmeDType::FP8_143, 0, 1, ge::MmeDType::BF16, 1},
        {33,   1536, 2560, ge::MmeDType::BF16,    0, 1, ge::MmeDType::BF16, 1},
        {48,   512,  192,  ge::MmeDType::BF16,    0, 0, ge::MmeDType::BF16, 24},
        {64,   256,  256,  ge::MmeDType::BF16,    1, 0, ge::MmeDType::BF16, 1},
        {64,   256,  256,  ge::MmeDType::BF16,    1, 1, ge::MmeDType::BF16, 1},
        {128,  1024, 2048, ge::MmeDType::FP8_152, 0, 1, ge::MmeDType::BF16, 1},
        {128,  1024, 2048, ge::MmeDType::FP16,    0, 1, ge::MmeDType::FP16, 1},
        {256,  512,  512,  ge::MmeDType::FP32,    0, 1, ge::MmeDType::FP32, 1},
    };

    for (const auto& nk : novel_not_in_glm53) {
        // 1. Existing lookup() MUST stay 100% unchanged and return nullopt on cache miss.
        EXPECT_TRUE(!cache.lookup(nk).has_value());

        // 2. Const lookup_or_synthesize() synthesizes on the fly without mutating cache.
        const auto& const_cache = cache;
        auto synth = const_cache.lookup_or_synthesize(nk);
        EXPECT_TRUE(synth.has_value());
        EXPECT_EQ(cache.size(), initial_size);
        if (synth.has_value()) {
            std::string verr;
            EXPECT_TRUE(ge::validate_gaudi2_mme_desc(*synth, &verr));
            std::array<uint32_t, ge::kGaudi2MmeDescDwords> patched{};
            EXPECT_TRUE(synth->patch_into(0x10000100000ULL, 0x10000200000ULL,
                                          0x10000300000ULL, 0x04008000u, patched));
            std::printf("  [NOVEL OK] M=%-4u K=%-4u N=%-4u B=%-2u dt=%u->%u ta=%u tb=%u descs=%-3zu geo=%s\n",
                        nk.m, nk.k, nk.n, nk.batch,
                        static_cast<unsigned>(nk.dtype), static_cast<unsigned>(nk.out_dtype),
                        static_cast<unsigned>(nk.trans_a), static_cast<unsigned>(nk.trans_b),
                        synth->descs.size(),
                        ge::mme_geometry_name(ge::select_gaudi2_mme_geometry(nk)));
        }
    }

    // Also verify zero-cache standalone synthesis for arbitrary M={48,96,384,768,1536} x K=4096 x N=4096 (tb=1).
    ge::MmeDescriptorCache empty_cache;
    for (uint32_t m_val : {48u, 96u, 384u, 768u, 1536u}) {
        for (ge::MmeDType dt : {ge::MmeDType::BF16, ge::MmeDType::FP8_143}) {
            const ge::MmeShapeKey k{m_val, 4096u, 4096u, dt, 0u, 1u, ge::MmeDType::BF16, 1u};
            EXPECT_TRUE(!empty_cache.lookup(k).has_value());
            auto synth = empty_cache.lookup_or_synthesize(k);
            EXPECT_TRUE(synth.has_value());
            if (synth.has_value()) {
                std::string verr;
                EXPECT_TRUE(ge::validate_gaudi2_mme_desc(*synth, &verr));
            }
        }
    }

    // 3. Opt-in caching overload inserts synthesized entry when cache_synthesized=true.
    const ge::MmeShapeKey cached_novel = novel_not_in_glm53.front();
    auto s_cached = cache.lookup_or_synthesize(cached_novel, /*cache_synthesized=*/true);
    EXPECT_TRUE(s_cached.has_value());
    EXPECT_EQ(cache.size(), initial_size + 1u);
    auto now_hit = cache.lookup(cached_novel);
    EXPECT_TRUE(now_hit.has_value());
    if (now_hit.has_value() && s_cached.has_value()) {
        EXPECT_TRUE(now_hit->dwords == s_cached->dwords);
    }

    // 4. When key IS in .bzf1, lookup_or_synthesize() MUST return bit-exact .bzf1 template!
    if (loaded) {
        const ge::MmeShapeKey existing{1, 2048, 512, ge::MmeDType::BF16, 0, 1, ge::MmeDType::BF16, 1};
        auto hit_exact = cache.lookup(existing);
        auto hit_fallback = cache.lookup_or_synthesize(existing);
        if (hit_exact.has_value() && hit_fallback.has_value()) {
            EXPECT_EQ(hit_exact->descs.size(), hit_fallback->descs.size());
            EXPECT_TRUE(hit_exact->dwords == hit_fallback->dwords);
            for (size_t i = 0; i < hit_exact->descs.size(); ++i) {
                EXPECT_TRUE(hit_exact->descs[i].dwords == hit_fallback->descs[i].dwords);
            }
            std::printf("  [PASS] Existing .bzf1 entry returned 100%% bit-exact via lookup_or_synthesize()\n");
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    for (unsigned n : {512u, 1024u, 2048u, 4096u}) {
        ge::MoeK128Panel layout(n);
        std::vector<uint8_t> block(layout.bytes()), scratch(layout.bytes());
        auto source = [](size_t k, size_t col) { return uint8_t(k * 53 + col * 17 + col / 256); };
        for (size_t k = 0; k < 128; ++k)
            for (unsigned col = 0; col < n; ++col) block[k*n + col] = source(k, col);
        try { layout.pack(block, block); EXPECT_TRUE(false); } catch (const std::invalid_argument&) {}
        layout.pack(block, scratch);
        for (unsigned col = 0; col < n; ++col) {
            const auto v = layout.column(block, col);
            for (unsigned k = 0; k < 128; ++k) EXPECT_EQ(v[k], source(k, col));
        }
        for (unsigned m : {1u, 8u, 16u, 32u}) {
            auto desc = ge::synthesize_gaudi2_mme_template(layout.shape(m));
            EXPECT_TRUE(desc.has_value());
            if (desc) {
                EXPECT_EQ(desc->key.trans_b, 1);
                std::string error;
                EXPECT_TRUE(ge::validate_gaudi2_mme_desc(*desc, &error));
            }
        }
    }
    bool verbose = false;
    std::vector<std::string> bzf1_paths;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verbose") {
            verbose = true;
        } else if (a == "--bzf1") {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[FAIL] --bzf1 requires a file path argument\n");
                return 1;
            }
            bzf1_paths.emplace_back(argv[++i]);
        } else if (a.rfind("--bzf1=", 0u) == 0u) {
            const std::string p = a.substr(7u);
            if (p.empty()) {
                std::fprintf(stderr, "[FAIL] --bzf1= requires a non-empty file path\n");
                return 1;
            }
            bzf1_paths.push_back(p);
        } else {
            bzf1_paths.push_back(a);
        }
    }

    test_basic_contracts();
    test_embedded_golden_hardware_parity();
    test_novel_shapes_and_cache_fallback(bzf1_paths.empty() ? std::string{} : bzf1_paths.front());

    for (size_t idx = 0u; idx < bzf1_paths.size(); ++idx) {
        const std::string tag = "BZF1_" + std::to_string(idx);
        test_bzf1_parity(bzf1_paths[idx], tag.c_str(), verbose);
    }

    if (g_failures != 0) {
        std::fprintf(stderr, "\n=== TEST_BANZ_NATIVE_MME_DESC FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("\n=== TEST_BANZ_NATIVE_MME_DESC PASSED (0 failures) ===\n");
    return 0;
}
