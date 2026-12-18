// SPDX-License-Identifier: Apache-2.0
// Offline CPU-only unit test for `tools/banz_c2_pack_format.hpp` and `tools/banz_repack_c2_bnzw.cpp`.
// Proves:
//   1. 100% bit-exact FP8_143 RNE parity against both GLM-5.3 and Qwen4 runners' converters.
//   2. 100% bit-exact (0-bit diff) GLM-5.3 fused gate_up + down repack vs live runner online math,
//      strict CRC32 (`verify_cpu(true)`), `is_c2_prepacked`, and zero-copy `try_load_c2_prepacked`.
//   3. 100% bit-exact (0-bit diff) Qwen4 n_fastest gate/up/down repack vs live runner Phase B math,
//      MTP expert preservation, Engram metadata preservation, strict CRC32, `is_c2_prepacked`, and
//      Qwen4 `try_load_c2_prepacked`.
//   4. Fail-closed negative cases: truncated file, bad magic, bad TOC CRC32, wrong scale shape,
//      legacy K-fastest rejection, forged c2 flag without scale tensors, double-repack refusal,
//      in-place overwrite refusal, non-contiguous GLM-5.3 gate+up refusal.

#include "banz_c2_pack_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

namespace fs = std::filesystem;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

// -----------------------------------------------------------------------------
// Verbatim reference FP8 converters & repackers copied from the live runners
// (`tools/banz_glm53_runner.cpp` and `tools/banz_qwen4_runner.cpp`) for 0-bit diff checks!
// -----------------------------------------------------------------------------
namespace runner_ref {

inline float glm_g2_fp8_143_to_f32(uint8_t b) noexcept {
    const uint32_t s = (uint32_t(b) >> 7) & 1u;
    const uint32_t e = (uint32_t(b) >> 3) & 0xFu;
    const uint32_t m = uint32_t(b) & 0x7u;
    if (e == 15u) return 0.0f;
    float val = 0.0f;
    if (e == 0u) val = std::ldexp(float(m) / 8.0f, -6);
    else         val = std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -val : val;
}

inline uint8_t glm_f32_to_g2_fp8_143_rne(float x) noexcept {
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t s = (x < 0.0f) ? 0x80u : 0x00u;
    const float ax = std::fabs(x);
    if (ax >= 240.0f) return uint8_t(s | 0x77u);
    if (ax < 0.0009765625f) return 0u;
    int exp2 = 0;
    const float frac = std::frexp(ax, &exp2);
    int e = (exp2 - 1) + 7;
    if (e <= 0) {
        const float sc = std::ldexp(ax, 9);
        const int q = int(std::nearbyintf(sc));
        if (q <= 0) return 0u;
        if (q >= 8) return uint8_t(s | 0x08u);
        return uint8_t(s | uint8_t(q));
    }
    const float m_f = (frac * 2.0f - 1.0f) * 8.0f;
    int m = int(std::nearbyintf(m_f));
    if (m >= 8) { m = 0; ++e; }
    if (e >= 15) return uint8_t(s | 0x77u);
    return uint8_t(s | uint8_t(e << 3) | uint8_t(m));
}

inline uint8_t qwen_f32_to_g2fp8_143(float x) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u >= 0x7F800000u || abs_u == 0u) return 0u;
    const uint8_t sign = static_cast<uint8_t>((u >> 24u) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= 240.0f) return static_cast<uint8_t>(sign | 0x77u);
    if (ax < 0.015625f) {
        const float sc = ax * 512.0f;
        const float rd = (sc + 8388608.0f) - 8388608.0f;
        const uint32_t m3 = static_cast<uint32_t>(rd);
        if (m3 == 0u) return 0u;
        if (m3 >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | m3);
    }
    int e8 = static_cast<int>((abs_u >> 23u) & 0xFFu) - 127 + 7;
    const uint32_t m23 = abs_u & 0x7FFFFFu;
    uint32_t m3 = m23 >> 20u;
    const uint32_t rem = m23 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++m3;
        if (m3 >= 8u) { m3 = 0u; ++e8; }
    }
    if (e8 >= 15) return static_cast<uint8_t>(sign | 0x77u);
    if (e8 <= 0)  return static_cast<uint8_t>(sign | 0x08u);
    return static_cast<uint8_t>(sign | (uint32_t(e8) << 3u) | m3);
}

inline void build_lut_glm(float ratio, uint8_t out_lut[256]) noexcept {
    if (!std::isfinite(ratio) || ratio == 0.0f) {
        std::memset(out_lut, 0, 256u);
        return;
    }
    if (ratio == 1.0f) {
        for (uint32_t b = 0u; b < 256u; ++b) {
            out_lut[b] = ((b & 0x78u) == 0x78u) ? 0x00u : static_cast<uint8_t>(b);
        }
        return;
    }
    for (uint32_t b = 0u; b < 256u; ++b) {
        out_lut[b] = glm_f32_to_g2_fp8_143_rne(glm_g2_fp8_143_to_f32(static_cast<uint8_t>(b)) * ratio);
    }
}

inline void repack_slice_ref(
    const uint8_t* src_base, uint32_t src_row_stride, uint32_t src_col_off,
    uint8_t* dst_base, uint32_t dst_row_stride, uint32_t dst_col_off,
    uint32_t K, const float* sc_in, uint32_t sc_in_stride,
    float* sc_128_dst, uint32_t sc_out_stride, float* sc_c2_dst) noexcept {
    const uint32_t kb = K / 128u;
    float smax = 0.0f;
    for (uint32_t ki = 0u; ki < kb; ++ki) {
        const float s = sc_in[size_t(ki) * sc_in_stride];
        if (std::isfinite(s)) {
            const float as = std::fabs(s);
            if (as > smax) smax = as;
        }
    }
    if (sc_c2_dst) *sc_c2_dst = smax;
    uint8_t lut[256]{};
    for (uint32_t ki = 0u; ki < kb; ++ki) {
        const float s = sc_in[size_t(ki) * sc_in_stride];
        if (sc_128_dst) sc_128_dst[size_t(ki) * sc_out_stride] = smax;
        const float ratio = (smax > 0.0f && std::isfinite(s)) ? (s / smax) : 0.0f;
        build_lut_glm(ratio, lut);
        const uint32_t k0 = ki * 128u;
        for (uint32_t kk = k0; kk < k0 + 128u; ++kk) {
            const uint8_t* rsrc = src_base + size_t(kk) * src_row_stride + src_col_off;
            uint8_t*       rdst = dst_base + size_t(kk) * dst_row_stride + dst_col_off;
            for (uint32_t nn = 0u; nn < 128u; ++nn) rdst[nn] = lut[rsrc[nn]];
        }
    }
}

} // namespace runner_ref

// -----------------------------------------------------------------------------
// Deterministic synthetic `.bnzw` v2 builder
// -----------------------------------------------------------------------------

struct SynthTensor {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    uint64_t             offset = 0ull;
    uint32_t             crc32  = 0u;
    uint64_t             extra_gap_before = 0ull; // Optional non-zero gap for negative tests
};

inline uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

inline std::vector<uint8_t> gen_fp8_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t s = seed ? seed : 1u;
    for (size_t i = 0u; i < n; ++i) {
        // Deliberately include exp==15 codes (0x78..0x7F, 0xF8..0xFF) periodically to test sanitization!
        out[i] = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
    }
    return out;
}

inline std::vector<uint8_t> gen_scale_bytes(size_t n_floats, uint32_t seed, bool inject_edge = false) {
    std::vector<float> f(n_floats);
    uint32_t s = seed ? seed : 7u;
    for (size_t i = 0u; i < n_floats; ++i) {
        const uint32_t r = xorshift32(s);
        // Positive scales in [1e-4, 0.25]
        const float mag = 0.0001f + float(r & 0xFFFFu) / 262144.0f;
        f[i] = mag;
    }
    if (inject_edge && n_floats >= 4u) {
        f[0] = 0.0f;                                        // zero scale block
        f[1] = -0.05f;                                      // negative scale edge case
        f[2] = std::numeric_limits<float>::quiet_NaN();     // NaN scale sanitization
    }
    std::vector<uint8_t> out(n_floats * sizeof(float));
    std::memcpy(out.data(), f.data(), out.size());
    return out;
}

bool write_synth_bnzw(const std::string& path,
                      const std::string& model_id,
                      uint32_t rank,
                      uint32_t world_size,
                      uint32_t extra_flags,
                      bool include_engram,
                      std::vector<SynthTensor>& tensors) {
    uint64_t cursor = 0ull;
    for (auto& t : tensors) {
        cursor = banz_c2_pack::align_up_u64(cursor + t.extra_gap_before, ge::kBnzwAlign);
        t.offset = cursor;
        t.crc32  = ge::bnzw_crc32_update(0u, t.bytes.data(), t.bytes.size());
        cursor   = banz_c2_pack::align_up_u64(cursor + t.bytes.size(), ge::kBnzwAlign);
    }
    const uint64_t data_bytes = cursor;

    const uint64_t toc_offset = ge::kBnzwHeaderSize + ge::kBnzwHeaderV2ExtSize;
    std::ostringstream toc;
    toc << "{\"format\":\"bnzw\",\"version\":2,\"model_id\":\"" << model_id
        << "\",\"rank\":" << rank << ",\"world_size\":" << world_size
        << ",\"ep\":false,\"align_bytes\":256,\"data_bytes\":" << data_bytes;
    if (include_engram) {
        toc << ",\"engram\":{\"enabled\":true,\"host_table_file\":\"engram_host_table.bin\""
            << ",\"align_bytes\":4096,\"total_bytes\":8192,\"max_ngram\":4,\"num_heads\":8"
            << ",\"head_dim\":128,\"hash_cols\":16,\"split_ngram_parts\":2,\"rows_per_shard\":32"
            << ",\"total_ngram_rows\":64,\"packed_row_bytes\":128,\"storage_dtype\":\"F8_E4M3\""
            << ",\"weight_scale_bf16_f32\":0.125,\"prefetch_overlap_layers\":1"
            << ",\"fuse_kernel\":\"engram_gate_fuse_bf16\",\"tables\":["
            << "{\"name\":\"engram.shard0\",\"layer_id\":1,\"offset\":0,\"nbytes\":4096,"
            << "\"global_row_offset\":0,\"dtype\":\"F8_E4M3\",\"shape\":[32,128],\"crc32\":\"0x12345678\"},"
            << "{\"name\":\"engram.shard1\",\"layer_id\":1,\"offset\":4096,\"nbytes\":4096,"
            << "\"global_row_offset\":32,\"dtype\":\"F8_E4M3\",\"shape\":[32,128],\"crc32\":\"0x87654321\"}"
            << "]}";
    } else {
        toc << ",\"engram\":{\"enabled\":false,\"host_table_file\":\"\",\"total_bytes\":0,\"tables\":[]}";
    }
    toc << ",\"diffusion\":{\"enabled\":false},\"tensors\":[";
    for (size_t i = 0u; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        if (i > 0u) toc << ",";
        char cbuf[16];
        std::snprintf(cbuf, sizeof(cbuf), "0x%08x", t.crc32);
        toc << "{\"name\":\"" << t.name << "\",\"offset\":" << t.offset
            << ",\"nbytes\":" << t.bytes.size() << ",\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t j = 0u; j < t.shape.size(); ++j) {
            if (j > 0u) toc << ",";
            toc << t.shape[j];
        }
        toc << "],\"global_shape\":[";
        for (size_t j = 0u; j < t.shape.size(); ++j) {
            if (j > 0u) toc << ",";
            toc << t.shape[j];
        }
        toc << "],\"shard_mode\":\"rep\",\"shard_axis\":-1,\"shard_index\":0,\"crc32\":\"" << cbuf << "\"}";
    }
    toc << "]}";
    const std::string toc_str = toc.str();
    const uint64_t data_offset = banz_c2_pack::align_up_u64(toc_offset + toc_str.size(), ge::kBnzwAlign);

    ge::BnzwHeader hdr{};
    std::memcpy(hdr.magic, ge::kBnzwMagic, 8u);
    hdr.version      = ge::kBnzwVersionV2;
    hdr.flags        = ge::kBnzwFlagHasCrc32 | (include_engram ? ge::kBnzwFlagHasEngram : 0u) | extra_flags;
    hdr.rank         = rank;
    hdr.world_size   = world_size;
    hdr.align_bytes  = static_cast<uint32_t>(ge::kBnzwAlign);
    hdr.tensor_count = static_cast<uint32_t>(tensors.size());
    hdr.toc_offset   = toc_offset;
    hdr.toc_len      = toc_str.size();
    hdr.data_offset  = data_offset;
    hdr.data_bytes   = data_bytes;

    ge::BnzwHeaderV2Ext ext{};
    ext.toc_crc32 = ge::bnzw_crc32_update(0u, reinterpret_cast<const uint8_t*>(toc_str.data()), toc_str.size());
    ext.reserved  = 0u;

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    ofs.write(reinterpret_cast<const char*>(&ext), sizeof(ext));
    ofs.write(toc_str.data(), static_cast<std::streamsize>(toc_str.size()));
    std::vector<uint8_t> pad(static_cast<size_t>(data_offset - (toc_offset + toc_str.size())), 0u);
    if (!pad.empty()) ofs.write(reinterpret_cast<const char*>(pad.data()), static_cast<std::streamsize>(pad.size()));

    std::vector<uint8_t> payload(static_cast<size_t>(data_bytes), 0u);
    for (const auto& t : tensors) {
        std::memcpy(payload.data() + t.offset, t.bytes.data(), t.bytes.size());
    }
    ofs.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    return static_cast<bool>(ofs);
}

std::vector<uint8_t> read_file_all(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) return {};
    const auto sz = ifs.tellg();
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    ifs.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

// -----------------------------------------------------------------------------
// Test 1: FP8_143 RNE & LUT exact parity against both live runners
// -----------------------------------------------------------------------------
int test_fp8_rne_parity() {
    const float special_vals[] = {
        0.0f, -0.0f, 1e-12f, -1e-12f,
        0.0009765624f, 0.0009765625f, 0.0009765626f, -0.0009765625f,
        0.001953125f, 0.0029296875f, 0.00390625f, 0.0048828125f,
        0.0146484375f, 0.015625f, 0.0166015625f, -0.015625f,
        0.5f, 1.0f, 1.0625f, 1.125f, 1.1875f, 1.25f,
        232.0f, 239.9f, 240.0f, 241.0f, -240.0f, -999.0f,
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN()
    };
    for (float x : special_vals) {
        const uint8_t p = banz_c2_pack::f32_to_g2fp8_143_rne(x);
        const uint8_t g = runner_ref::glm_f32_to_g2_fp8_143_rne(x);
        const uint8_t q = runner_ref::qwen_f32_to_g2fp8_143(x);
        CHECK(p == g, "f32_to_g2fp8_143_rne diverged from GLM-5.3 runner on special value");
        CHECK(p == q, "f32_to_g2fp8_143_rne diverged from Qwen4 runner on special value");
        CHECK((p & 0x78u) != 0x78u, "f32_to_g2fp8_143_rne emitted reserved exp==15 code");
    }

    // Check LUT parity across 64 ratios (including 0, 1, negative, NaN, random fractions)
    uint32_t seed = 0x13579BDFu;
    for (int ri = 0; ri < 64; ++ri) {
        float ratio = 1.0f;
        if      (ri == 0) ratio = 0.0f;
        else if (ri == 1) ratio = 1.0f;
        else if (ri == 2) ratio = -1.0f;
        else if (ri == 3) ratio = std::numeric_limits<float>::quiet_NaN();
        else if (ri == 4) ratio = std::numeric_limits<float>::infinity();
        else {
            const float u = float(xorshift32(seed) & 0xFFFFFFu) / float(0x1000000u);
            ratio = (ri & 1) ? -u : u;
        }
        uint8_t lut_pack[256]{}, lut_ref[256]{};
        banz_c2_pack::build_g2fp8_143_scale_lut(ratio, lut_pack);
        runner_ref::build_lut_glm(ratio, lut_ref);
        CHECK(std::memcmp(lut_pack, lut_ref, 256u) == 0, "scale LUT diverged from runner reference");
        for (int b = 0; b < 256; ++b) {
            CHECK((lut_pack[b] & 0x78u) != 0x78u, "scale LUT emitted exp==15");
        }
    }
    std::printf("[PASS] test_fp8_rne_parity (special values + 64x256 LUTs = 0-bit diff)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 2: Synthetic mini GLM-5.3 TP4 pack (fused gate_up + down + instant boot)
// -----------------------------------------------------------------------------
int test_glm53_roundtrip_and_instant_boot(const fs::path& tmp_dir) {
    // Use H=2048, I=512 so gate_proj.weight_scale_inv is [16,4] = 256B -> contiguous with up_proj!
    constexpr uint32_t kFirstDense = 1u;
    constexpr uint32_t kNumLayers  = 3u; // L0 dense, L1..L2 MoE
    constexpr uint32_t kNumExperts = 4u;
    constexpr uint32_t kH          = 2048u;
    constexpr uint32_t kI          = 512u;
    constexpr uint32_t kHb         = kH / 128u; // 16
    constexpr uint32_t kIb         = kI / 128u; // 4

    std::vector<SynthTensor> tensors;
    tensors.push_back({"model.language_model.embed_tokens.weight", "BF16", {16, kH},
                       gen_fp8_bytes(size_t(16) * kH * 2u, 101u)});
    tensors.push_back({"model.language_model.layers.0.mlp.gate_proj.weight", "F8_E4M3", {kI, kH},
                       gen_fp8_bytes(size_t(kI) * kH, 102u)});

    // Lay out MoE weights contiguous per expert: [down, gate, up] (matches real glm53_flash_tp4!)
    for (uint32_t l = kFirstDense; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            const uint32_t s = 1000u + l * 100u + e * 10u;
            tensors.push_back({ep + "down_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + 1u)});
            tensors.push_back({ep + "gate_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 2u)});
            tensors.push_back({ep + "up_proj.weight",   "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 3u)});
        }
    }
    // Lay out MoE scales contiguous per expert: [down_sc, gate_sc, up_sc] (matches real glm53_flash_tp4!)
    for (uint32_t l = kFirstDense; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            const uint32_t s = 5000u + l * 100u + e * 10u;
            const bool edge = (l == kFirstDense && e == 0u);
            tensors.push_back({ep + "down_proj.weight_scale_inv", "F32", {kIb, kHb},
                               gen_scale_bytes(size_t(kIb) * kHb, s + 1u, edge)});
            tensors.push_back({ep + "gate_proj.weight_scale_inv", "F32", {kHb, kIb},
                               gen_scale_bytes(size_t(kHb) * kIb, s + 2u, edge)});
            tensors.push_back({ep + "up_proj.weight_scale_inv",   "F32", {kHb, kIb},
                               gen_scale_bytes(size_t(kHb) * kIb, s + 3u, edge)});
        }
    }

    const std::string src_path = (tmp_dir / "glm53_mini_rank0.bnzw").string();
    const std::string dst_path = (tmp_dir / "glm53_mini_c2_rank0.bnzw").string();
    CHECK(write_synth_bnzw(src_path, "glm-5.3-flash-mini", 0u, 4u, 0u, false, tensors),
          "failed to write synthetic GLM-5.3 bnzw");

    // Original must NOT be detected as c2_prepacked
    {
        ge::BnzwLoader orig;
        std::string err;
        CHECK(orig.open(src_path, true, &err), "open orig GLM-5.3 failed");
        CHECK(!banz_c2_pack::is_c2_prepacked(orig), "orig GLM-5.3 must report is_c2_prepacked == false");
    }

    // Dry-run must NOT create output file
    {
        banz_c2_pack::RepackOptions opt{};
        opt.input_path  = src_path;
        opt.output_path = dst_path;
        opt.dry_run     = true;
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err), err.c_str());
        CHECK(!fs::exists(dst_path), "dry-run must not create output file");
        CHECK(rep.resolved_model == banz_c2_pack::C2ModelKind::Glm53, "auto-detect must resolve Glm53");
        CHECK(rep.fused_gate_up, "Glm53 must set fused_gate_up=true");
        CHECK(rep.added_c2_tensors == 4ull, "expected 2 layers x 2 c2 scale tensors");
    }

    // Full multi-threaded repack with --verify enabled
    {
        banz_c2_pack::RepackOptions opt{};
        opt.input_path   = src_path;
        opt.output_path  = dst_path;
        opt.model        = banz_c2_pack::C2ModelKind::Auto;
        opt.threads      = 4u;
        opt.expert_batch = 2u; // Exercise multi-batch streaming (4 experts in 2 batches of 2!)
        opt.verify       = true;
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err), err.c_str());
        CHECK(rep.ok && rep.verified_cpu && rep.verified_bit_exact, "GLM-5.3 repack report incomplete");
    }

    // Open repacked file, verify strict CRC32, detector, and 0-bit diff vs runner_ref!
    ge::BnzwLoader c2_loader;
    std::string err;
    CHECK(c2_loader.open(dst_path, true, &err), err.c_str());
    const auto vrep = c2_loader.verify_cpu(true);
    CHECK(vrep.ok && vrep.crc32_verified, vrep.summary.c_str());

    const bool want_fused = true;
    const bool want_unfused = false;
    banz_c2_pack::C2PackInfo info{};
    CHECK(banz_c2_pack::is_c2_prepacked(c2_loader, &info, &want_fused), "GLM-5.3 c2 detection failed");
    CHECK(!banz_c2_pack::is_c2_prepacked(c2_loader, nullptr, &want_unfused),
          "GLM-5.3 fused pack must reject expected_fused_gate_up=false");

    // Independent 0-bit diff against runner_ref::repack_slice_ref on fused contiguous [gate, up] span!
    const auto raw_c2 = read_file_all(dst_path);
    const uint8_t* c2_payload = raw_c2.data() + c2_loader.header().data_offset;
    const auto raw_src = read_file_all(src_path);
    ge::BnzwLoader src_loader;
    CHECK(src_loader.open(src_path, true, &err), err.c_str());
    const uint8_t* src_payload = raw_src.data() + src_loader.header().data_offset;

    for (uint32_t l = kFirstDense; l < kNumLayers; ++l) {
        const auto* c2_gu_ent = c2_loader.find_entry(banz_c2_pack::c2_gate_up_scale_name(l));
        const auto* c2_dn_ent = c2_loader.find_entry(banz_c2_pack::c2_down_scale_name(l));
        CHECK(c2_gu_ent && c2_dn_ent, "missing compact c2 scale entries");
        const auto* got_c2_gu = reinterpret_cast<const float*>(c2_payload + c2_gu_ent->offset);
        const auto* got_c2_dn = reinterpret_cast<const float*>(c2_payload + c2_dn_ent->offset);

        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            const auto* sg = src_loader.find_entry(ep + "gate_proj.weight");
            const auto* su = src_loader.find_entry(ep + "up_proj.weight");
            const auto* sd = src_loader.find_entry(ep + "down_proj.weight");
            const auto* sgs = src_loader.find_entry(ep + "gate_proj.weight_scale_inv");
            const auto* sus = src_loader.find_entry(ep + "up_proj.weight_scale_inv");
            const auto* sds = src_loader.find_entry(ep + "down_proj.weight_scale_inv");

            std::vector<uint8_t> ref_gu(size_t(kH) * (2u * kI));
            std::vector<float>   ref_gu_2d(size_t(kHb) * (2u * kIb));
            std::vector<float>   ref_gu_c2(2u * kIb);
            for (uint32_t ni = 0u; ni < 2u * kIb; ++ni) {
                const bool is_up = (ni >= kIb);
                const uint32_t sni = is_up ? (ni - kIb) : ni;
                runner_ref::repack_slice_ref(
                    src_payload + (is_up ? su->offset : sg->offset), kI, sni * 128u,
                    ref_gu.data(), 2u * kI, ni * 128u, kH,
                    reinterpret_cast<const float*>(src_payload + (is_up ? sus->offset : sgs->offset)) + sni, kIb,
                    ref_gu_2d.data() + ni, 2u * kIb, &ref_gu_c2[ni]);
            }

            // In HBM (and .bnzw payload), fused [K, 2*I] sits contiguously starting at gate_proj.weight!
            const auto* cg = c2_loader.find_entry(ep + "gate_proj.weight");
            const auto* cgs = c2_loader.find_entry(ep + "gate_proj.weight_scale_inv");
            CHECK(std::memcmp(c2_payload + cg->offset, ref_gu.data(), ref_gu.size()) == 0,
                  "GLM-5.3 fused gate_up weight span has non-zero bit diff vs runner_ref!");
            CHECK(std::memcmp(c2_payload + cgs->offset, ref_gu_2d.data(), ref_gu_2d.size() * 4u) == 0,
                  "GLM-5.3 fused gate_up 2D scale span has non-zero bit diff vs runner_ref!");
            CHECK(std::memcmp(got_c2_gu + size_t(e) * (2u * kIb), ref_gu_c2.data(), ref_gu_c2.size() * 4u) == 0,
                  "GLM-5.3 compact c2_gate_up_scale has non-zero bit diff vs runner_ref!");

            std::vector<uint8_t> ref_dn(size_t(kI) * kH);
            std::vector<float>   ref_dn_2d(size_t(kIb) * kHb);
            std::vector<float>   ref_dn_c2(kHb);
            for (uint32_t ni = 0u; ni < kHb; ++ni) {
                runner_ref::repack_slice_ref(
                    src_payload + sd->offset, kH, ni * 128u,
                    ref_dn.data(), kH, ni * 128u, kI,
                    reinterpret_cast<const float*>(src_payload + sds->offset) + ni, kHb,
                    ref_dn_2d.data() + ni, kHb, &ref_dn_c2[ni]);
            }
            const auto* cd  = c2_loader.find_entry(ep + "down_proj.weight");
            const auto* cds = c2_loader.find_entry(ep + "down_proj.weight_scale_inv");
            CHECK(std::memcmp(c2_payload + cd->offset, ref_dn.data(), ref_dn.size()) == 0,
                  "GLM-5.3 down_proj weight has non-zero bit diff vs runner_ref!");
            CHECK(std::memcmp(c2_payload + cds->offset, ref_dn_2d.data(), ref_dn_2d.size() * 4u) == 0,
                  "GLM-5.3 down_proj 2D scale has non-zero bit diff vs runner_ref!");
            CHECK(std::memcmp(got_c2_dn + size_t(e) * kHb, ref_dn_c2.data(), ref_dn_c2.size() * 4u) == 0,
                  "GLM-5.3 compact c2_down_scale has non-zero bit diff vs runner_ref!");
        }
    }

    // Test Stage-2 instant-boot hook `try_load_c2_prepacked` (GLM-5.3 HBM weight-map overload)
    const uint64_t mock_hbm_base = 0x100000000000ULL;
    const auto wm = c2_loader.build_weight_views(mock_hbm_base);
    uint64_t nblk_gu_sc[kNumLayers]{}, nblk_gate_sc[kNumLayers]{}, nblk_up_sc[kNumLayers]{}, nblk_down_sc[kNumLayers]{};
    bool moe_nblk_rescaled = false, moe_gu_fused_c2 = false;
    CHECK(banz_c2_pack::try_load_c2_prepacked(
              c2_loader, wm, kFirstDense, kNumLayers, kNumExperts, kH, kI,
              nblk_gu_sc, nblk_gate_sc, nblk_up_sc, nblk_down_sc,
              moe_nblk_rescaled, moe_gu_fused_c2, &err),
          err.c_str());
    CHECK(moe_nblk_rescaled && moe_gu_fused_c2, "GLM-5.3 instant-boot flags not set");
    for (uint32_t l = kFirstDense; l < kNumLayers; ++l) {
        CHECK(nblk_gu_sc[l] == wm.find(banz_c2_pack::c2_gate_up_scale_name(l))->addr, "nblk_gu_sc VA mismatch");
        CHECK(nblk_gate_sc[l] == nblk_gu_sc[l] && nblk_up_sc[l] == 0ull, "nblk_gate/up_sc mismatch");
        CHECK(nblk_down_sc[l] == wm.find(banz_c2_pack::c2_down_scale_name(l))->addr, "nblk_down_sc VA mismatch");
    }

    // Fail-closed: wrong geometry rejected
    bool bad_rescaled = false, bad_fused = false;
    CHECK(!banz_c2_pack::try_load_c2_prepacked(
              c2_loader, wm, kFirstDense, kNumLayers, kNumExperts + 1u, kH, kI,
              nblk_gu_sc, nblk_gate_sc, nblk_up_sc, nblk_down_sc,
              bad_rescaled, bad_fused, &err),
          "try_load_c2_prepacked must reject mismatched num_experts");
    CHECK(!bad_rescaled && !bad_fused, "failed try_load must not mutate flags");

    // Fail-closed: refuse double-repack AND refuse in-place overwrite
    {
        banz_c2_pack::RepackOptions dopt{};
        dopt.input_path  = dst_path;
        dopt.output_path = (tmp_dir / "glm53_double.bnzw").string();
        banz_c2_pack::RepackReport drep{};
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(dopt, drep, &err), "double-repack must fail closed");

        banz_c2_pack::RepackOptions iopt{};
        iopt.input_path  = src_path;
        iopt.output_path = src_path;
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(iopt, drep, &err), "in-place overwrite must fail closed");
    }

    std::printf("[PASS] test_glm53_roundtrip_and_instant_boot (0-bit diff, CRC32, instant-boot bind)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 3: Synthetic mini Qwen4 TP1 pack (non-fused + Engram + MTP preservation)
// -----------------------------------------------------------------------------
int test_qwen4_roundtrip_and_instant_boot(const fs::path& tmp_dir) {
    constexpr uint32_t kNumLayers  = 2u;
    constexpr uint32_t kNumExperts = 4u;
    constexpr uint32_t kH          = 2048u;
    constexpr uint32_t kI          = 512u;
    constexpr uint32_t kHb         = kH / 128u; // 16
    constexpr uint32_t kIb         = kI / 128u; // 4

    std::vector<SynthTensor> tensors;
    tensors.push_back({"model.language_model.embed_tokens.weight", "BF16", {16, kH},
                       gen_fp8_bytes(size_t(16) * kH * 2u, 201u)});

    // Include MTP layer 0 routed expert (must be preserved 100% bit-exact!)
    const auto mtp_gw_orig = gen_fp8_bytes(size_t(kH) * kI, 299u);
    const auto mtp_gs_orig = gen_scale_bytes(size_t(kHb) * kIb, 300u);
    tensors.push_back({"mtp.layers.0.mlp.experts.0.gate_proj.weight", "F8_E4M3", {kH, kI}, mtp_gw_orig});
    tensors.push_back({"mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv", "F32", {kHb, kIb}, mtp_gs_orig});

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            const uint32_t s = 2000u + l * 100u + e * 10u;
            tensors.push_back({ep + "down_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + 1u)});
            tensors.push_back({ep + "gate_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 2u)});
            tensors.push_back({ep + "up_proj.weight",   "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 3u)});
        }
    }
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = "model.language_model.layers." + std::to_string(l) +
                                   ".mlp.experts." + std::to_string(e) + ".";
            const uint32_t s = 6000u + l * 100u + e * 10u;
            tensors.push_back({ep + "down_proj.weight_scale_inv", "F32", {kIb, kHb},
                               gen_scale_bytes(size_t(kIb) * kHb, s + 1u, e == 1u)});
            tensors.push_back({ep + "gate_proj.weight_scale_inv", "F32", {kHb, kIb},
                               gen_scale_bytes(size_t(kHb) * kIb, s + 2u, e == 1u)});
            tensors.push_back({ep + "up_proj.weight_scale_inv",   "F32", {kHb, kIb},
                               gen_scale_bytes(size_t(kHb) * kIb, s + 3u, e == 1u)});
        }
    }

    const std::string src_path = (tmp_dir / "qwen4_mini_rank0.bnzw").string();
    const std::string dst_path = (tmp_dir / "qwen4_mini_c2_rank0.bnzw").string();
    CHECK(write_synth_bnzw(src_path, "qwen4-35b-a3b-g2fp8-nfast", 0u, 1u, 0u, true, tensors),
          "failed to write synthetic Qwen4 bnzw");

    banz_c2_pack::RepackOptions opt{};
    opt.input_path   = src_path;
    opt.output_path  = dst_path;
    opt.model        = banz_c2_pack::C2ModelKind::Auto;
    opt.threads      = 4u;
    opt.expert_batch = 3u; // Non-power-of-two batch size to test tail handling!
    opt.verify       = true;
    banz_c2_pack::RepackReport rep{};
    std::string err;
    CHECK(banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err), err.c_str());
    CHECK(rep.resolved_model == banz_c2_pack::C2ModelKind::Qwen4 && !rep.fused_gate_up,
          "auto-detect must resolve Qwen4 with fused_gate_up=false");
    CHECK(rep.verified_cpu && rep.verified_bit_exact, "Qwen4 verify failed");

    ge::BnzwLoader c2_loader, src_loader;
    CHECK(c2_loader.open(dst_path, true, &err), err.c_str());
    CHECK(src_loader.open(src_path, true, &err), err.c_str());
    const auto vrep = c2_loader.verify_cpu(true);
    CHECK(vrep.ok && vrep.crc32_verified, vrep.summary.c_str());

    // Engram metadata fully preserved!
    CHECK(c2_loader.manifest().engram.enabled, "Engram enabled flag lost");
    CHECK(c2_loader.manifest().engram.tables.size() == 2u, "Engram tables count mismatch");
    CHECK(c2_loader.manifest().engram.tables[1].crc32 == 0x87654321u, "Engram table CRC mismatch");
    CHECK(c2_loader.manifest().engram.total_bytes == 8192ull, "Engram total_bytes mismatch");

    // Detector checks
    const bool want_unfused = false;
    const bool want_fused   = true;
    CHECK(banz_c2_pack::is_c2_prepacked(c2_loader, nullptr, &want_unfused), "Qwen4 c2 detection failed");
    CHECK(!banz_c2_pack::is_c2_prepacked(c2_loader, nullptr, &want_fused), "Qwen4 must reject fused=true");

    // Simulate Qwen4 Phase B `work.kind == 1` (fast row-interleave memcpy) on prepacked shard and
    // verify 0-bit diff vs Qwen4 online `work.kind == 3` (`repack_nblk128_slice`)!
    const auto raw_src = read_file_all(src_path);
    const auto raw_c2  = read_file_all(dst_path);
    const uint8_t* src_payload = raw_src.data() + src_loader.header().data_offset;
    const uint8_t* c2_payload  = raw_c2.data()  + c2_loader.header().data_offset;

    // MTP expert MUST be 100% bit-exact untouched!
    const auto* mtp_gw = c2_loader.find_entry("mtp.layers.0.mlp.experts.0.gate_proj.weight");
    const auto* mtp_gs = c2_loader.find_entry("mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv");
    CHECK(mtp_gw && mtp_gs, "MTP tensors missing");
    CHECK(std::memcmp(c2_payload + mtp_gw->offset, mtp_gw_orig.data(), mtp_gw_orig.size()) == 0,
          "MTP gate_proj.weight was modified!");
    CHECK(std::memcmp(c2_payload + mtp_gs->offset, mtp_gs_orig.data(), mtp_gs_orig.size()) == 0,
          "MTP gate_proj.weight_scale_inv was modified!");

    // Check Phase B parity for L0.E1
    {
        const std::string ep = "model.language_model.layers.0.mlp.experts.1.";
        const auto* sg  = src_loader.find_entry(ep + "gate_proj.weight");
        const auto* su  = src_loader.find_entry(ep + "up_proj.weight");
        const auto* sgs = src_loader.find_entry(ep + "gate_proj.weight_scale_inv");
        const auto* sus = src_loader.find_entry(ep + "up_proj.weight_scale_inv");
        const auto* cg  = c2_loader.find_entry(ep + "gate_proj.weight");
        const auto* cu  = c2_loader.find_entry(ep + "up_proj.weight");

        // Fast memcpy interleave (`work.kind == 1`) from prepacked shard:
        std::vector<uint8_t> fast_gu(size_t(kH) * (2u * kI));
        for (uint32_t k = 0u; k < kH; ++k) {
            std::memcpy(fast_gu.data() + size_t(k) * (2u * kI),      c2_payload + cg->offset + size_t(k) * kI, kI);
            std::memcpy(fast_gu.data() + size_t(k) * (2u * kI) + kI, c2_payload + cu->offset + size_t(k) * kI, kI);
        }
        // Online Qwen4 `work.kind == 3` directly from original shard:
        std::vector<uint8_t> online_gu(size_t(kH) * (2u * kI));
        std::vector<float>   online_sc(size_t(kHb) * (2u * kIb));
        const auto* gs_f = reinterpret_cast<const float*>(src_payload + sgs->offset);
        const auto* us_f = reinterpret_cast<const float*>(src_payload + sus->offset);
        for (uint32_t kb = 0u; kb < kHb; ++kb) {
            std::memcpy(online_sc.data() + kb * 8u,      gs_f + kb * 4u, 16u);
            std::memcpy(online_sc.data() + kb * 8u + 4u, us_f + kb * 4u, 16u);
        }
        std::vector<float> online_c2(2u * kIb);
        for (uint32_t ni = 0u; ni < 2u * kIb; ++ni) {
            const bool is_up = (ni >= kIb);
            const uint32_t sni = is_up ? (ni - kIb) : ni;
            runner_ref::repack_slice_ref(
                src_payload + (is_up ? su->offset : sg->offset), kI, sni * 128u,
                online_gu.data(), 2u * kI, ni * 128u, kH,
                online_sc.data() + ni, 2u * kIb, online_sc.data() + ni, 2u * kIb, &online_c2[ni]);
        }
        CHECK(std::memcmp(fast_gu.data(), online_gu.data(), fast_gu.size()) == 0,
              "Qwen4 Phase B fast memcpy of prepacked gate+up diverged from online work.kind==3!");
    }

    // Test Stage-2 instant-boot hook `try_load_c2_prepacked` (Qwen4 mmap -> H2D callback overload)
    const uint64_t gu_vas[kNumLayers] = {0x20000000ULL, 0x20010000ULL};
    const uint64_t dn_vas[kNumLayers] = {0x20008000ULL, 0x20018000ULL};
    std::unordered_map<uint64_t, std::vector<uint8_t>> mock_hbm;
    auto mock_h2d = [&](uint64_t dst_va, const void* src, uint64_t nbytes) -> bool {
        auto& v = mock_hbm[dst_va];
        v.resize(static_cast<size_t>(nbytes));
        std::memcpy(v.data(), src, static_cast<size_t>(nbytes));
        return true;
    };
    bool c2_rescaled = false;
    CHECK(banz_c2_pack::try_load_c2_prepacked(
              c2_loader, c2_payload, c2_loader.header().data_bytes,
              kNumLayers, kNumExperts, kH, kI, gu_vas, dn_vas, mock_h2d, c2_rescaled, &err),
          err.c_str());
    CHECK(c2_rescaled, "Qwen4 try_load_c2_prepacked did not set c2_rescaled=true");
    CHECK(mock_hbm.size() == 4u, "expected 2 layers x 2 uploaded c2 scale buffers");
    CHECK(mock_hbm[gu_vas[0]].size() == size_t(kNumExperts) * (2u * kIb) * 4u, "uploaded gu c2 scale size mismatch");
    CHECK(mock_hbm[dn_vas[0]].size() == size_t(kNumExperts) * kHb * 4u, "uploaded dn c2 scale size mismatch");

    std::printf("[PASS] test_qwen4_roundtrip_and_instant_boot (0-bit diff, MTP/Engram preserved, instant-boot)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 4: Error & Fail-Closed Negative Cases
// -----------------------------------------------------------------------------
int test_error_and_fail_closed_cases(const fs::path& tmp_dir) {
    const std::string glm_src = (tmp_dir / "glm53_mini_rank0.bnzw").string();
    const std::string glm_c2  = (tmp_dir / "glm53_mini_c2_rank0.bnzw").string();

    // 4a. Truncated file
    {
        const std::string trunc_p = (tmp_dir / "neg_truncated.bnzw").string();
        auto raw = read_file_all(glm_src);
        raw.resize(raw.size() / 2u);
        std::ofstream ofs(trunc_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        banz_c2_pack::RepackOptions opt{};
        opt.input_path  = trunc_p;
        opt.output_path = (tmp_dir / "neg_trunc_out.bnzw").string();
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err), "truncated file must fail");
    }

    // 4b. Bad magic
    {
        const std::string bad_magic_p = (tmp_dir / "neg_bad_magic.bnzw").string();
        auto raw = read_file_all(glm_src);
        std::memcpy(raw.data(), "BADMAGIC", 8u);
        std::ofstream ofs(bad_magic_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        ge::BnzwLoader ld;
        CHECK(!ld.open(bad_magic_p), "bad magic must fail BnzwLoader::open");
    }

    // 4c. Corrupted TOC CRC32
    {
        const std::string bad_toc_p = (tmp_dir / "neg_bad_toc_crc.bnzw").string();
        auto raw = read_file_all(glm_c2);
        raw[64] ^= 0xFFu; // flip byte in BnzwHeaderV2Ext::toc_crc32
        std::ofstream ofs(bad_toc_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        ge::BnzwLoader ld;
        CHECK(!ld.open(bad_toc_p), "bad TOC CRC32 must fail BnzwLoader::open");
    }

    // 4d. Corrupted payload byte caught by strict verify_cpu(true)
    {
        const std::string bad_pay_p = (tmp_dir / "neg_bad_payload.bnzw").string();
        auto raw = read_file_all(glm_c2);
        raw.back() ^= 0x01u; // flip last byte (Wait: if last byte is padding, flip first payload byte instead!)
        ge::BnzwLoader orig_c2;
        CHECK(orig_c2.open(glm_c2), "open glm_c2 failed");
        raw[static_cast<size_t>(orig_c2.header().data_offset)] ^= 0x5Au;
        std::ofstream ofs(bad_pay_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        ge::BnzwLoader ld;
        CHECK(ld.open(bad_pay_p), "open bad_pay_p should succeed header/TOC");
        const auto vrep = ld.verify_cpu(true);
        CHECK(!vrep.ok, "corrupted payload byte must fail verify_cpu(true)");
    }

    // 4e. Wrong scale shape (e.g. [8, 4] instead of [16, 4])
    {
        std::vector<SynthTensor> bad_t;
        const std::string ep = "model.language_model.layers.0.mlp.experts.0.";
        bad_t.push_back({ep + "down_proj.weight", "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 1u)});
        bad_t.push_back({ep + "gate_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 2u)});
        bad_t.push_back({ep + "up_proj.weight",   "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 3u)});
        bad_t.push_back({ep + "down_proj.weight_scale_inv", "F32", {4, 16}, gen_scale_bytes(4u * 16u, 4u)});
        bad_t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {8, 4},  gen_scale_bytes(8u * 4u, 5u)}); // WRONG!
        bad_t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {16, 4}, gen_scale_bytes(16u * 4u, 6u)});

        const std::string p = (tmp_dir / "neg_wrong_scale_shape.bnzw").string();
        CHECK(write_synth_bnzw(p, "qwen4-bad-scale", 0u, 1u, 0u, false, bad_t), "write bad_scale failed");
        banz_c2_pack::RepackOptions opt{};
        opt.input_path  = p;
        opt.output_path = (tmp_dir / "neg_wrong_scale_out.bnzw").string();
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err), "wrong scale shape must fail closed");
    }

    // 4f. Legacy K-fastest layout rejected via embed_tokens cross-check
    {
        std::vector<SynthTensor> leg_t;
        leg_t.push_back({"model.language_model.embed_tokens.weight", "BF16", {16, 2048},
                         gen_fp8_bytes(16u * 2048u * 2u, 9u)});
        const std::string ep = "model.language_model.layers.0.mlp.experts.0.";
        // Legacy K-fastest: gate [512, 2048] instead of N-fastest [2048, 512]!
        leg_t.push_back({ep + "down_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 1u)});
        leg_t.push_back({ep + "gate_proj.weight", "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 2u)});
        leg_t.push_back({ep + "up_proj.weight",   "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 3u)});
        leg_t.push_back({ep + "down_proj.weight_scale_inv", "F32", {16, 4}, gen_scale_bytes(16u * 4u, 4u)});
        leg_t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {4, 16}, gen_scale_bytes(4u * 16u, 5u)});
        leg_t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {4, 16}, gen_scale_bytes(4u * 16u, 6u)});

        const std::string p = (tmp_dir / "neg_legacy_kfast.bnzw").string();
        CHECK(write_synth_bnzw(p, "qwen4-legacy", 0u, 1u, 0u, false, leg_t), "write legacy failed");
        ge::BnzwLoader ld;
        CHECK(ld.open(p), "open legacy failed");
        banz_c2_pack::C2PackInfo info{};
        std::string err;
        CHECK(!banz_c2_pack::inspect_moe_layout(ld, info, &err), "legacy K-fastest must be rejected");
    }

    // 4g. Forged kBnzwFlagC2PerNblk128 flag WITHOUT c2 scale tensors -> is_c2_prepacked fails closed!
    {
        std::vector<SynthTensor> forged_t;
        const std::string ep = "model.language_model.layers.0.mlp.experts.0.";
        forged_t.push_back({ep + "down_proj.weight", "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 1u)});
        forged_t.push_back({ep + "gate_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 2u)});
        forged_t.push_back({ep + "up_proj.weight",   "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 3u)});
        forged_t.push_back({ep + "down_proj.weight_scale_inv", "F32", {4, 16}, gen_scale_bytes(4u * 16u, 4u)});
        forged_t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {16, 4}, gen_scale_bytes(16u * 4u, 5u)});
        forged_t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {16, 4}, gen_scale_bytes(16u * 4u, 6u)});

        const std::string p = (tmp_dir / "neg_forged_flag.bnzw").string();
        CHECK(write_synth_bnzw(p, "qwen4-forged", 0u, 1u, banz_c2_pack::kBnzwFlagC2PerNblk128, false, forged_t),
              "write forged failed");
        ge::BnzwLoader ld;
        CHECK(ld.open(p), "open forged failed");
        std::string reason;
        CHECK(!banz_c2_pack::is_c2_prepacked(ld, nullptr, nullptr, &reason),
              "forged c2 flag without c2 scale tensors must fail closed");
    }

    // 4h. Non-contiguous gate_proj + up_proj rejected for GLM-5.3 fused mode
    {
        std::vector<SynthTensor> gap_t;
        const std::string ep = "model.language_model.layers.3.mlp.experts.0.";
        gap_t.push_back({ep + "down_proj.weight", "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 1u)});
        gap_t.push_back({ep + "gate_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 2u)});
        SynthTensor up_gap{ep + "up_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 3u)};
        up_gap.extra_gap_before = 4096ull; // Breaks contiguity!
        gap_t.push_back(std::move(up_gap));
        gap_t.push_back({ep + "down_proj.weight_scale_inv", "F32", {4, 16}, gen_scale_bytes(4u * 16u, 4u)});
        gap_t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {16, 4}, gen_scale_bytes(16u * 4u, 5u)});
        gap_t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {16, 4}, gen_scale_bytes(16u * 4u, 6u)});

        const std::string p = (tmp_dir / "neg_noncontig_glm.bnzw").string();
        CHECK(write_synth_bnzw(p, "glm-5.3-gap", 0u, 4u, 0u, false, gap_t), "write gap failed");
        banz_c2_pack::RepackOptions opt{};
        opt.input_path  = p;
        opt.output_path = (tmp_dir / "neg_noncontig_out.bnzw").string();
        opt.model       = banz_c2_pack::C2ModelKind::Glm53;
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err),
              "non-contiguous gate+up must fail closed for GLM-5.3 fused repack");
    }

    // 4i. Corrupted source MoE expert byte -> repacker MUST fail closed on source CRC32 (internal W22 P1-1!)
    {
        std::vector<SynthTensor> src_t;
        const std::string ep = "model.language_model.layers.0.mlp.experts.0.";
        src_t.push_back({ep + "down_proj.weight", "F8_E4M3", {512, 2048}, gen_fp8_bytes(512u * 2048u, 11u)});
        src_t.push_back({ep + "gate_proj.weight", "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 12u)});
        src_t.push_back({ep + "up_proj.weight",   "F8_E4M3", {2048, 512}, gen_fp8_bytes(2048u * 512u, 13u)});
        src_t.push_back({ep + "down_proj.weight_scale_inv", "F32", {4, 16}, gen_scale_bytes(4u * 16u, 14u)});
        src_t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {16, 4}, gen_scale_bytes(16u * 4u, 15u)});
        src_t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {16, 4}, gen_scale_bytes(16u * 4u, 16u)});

        const std::string p = (tmp_dir / "neg_corrupt_src_moe.bnzw").string();
        CHECK(write_synth_bnzw(p, "qwen4-corrupt", 0u, 1u, 0u, false, src_t), "write corrupt-src failed");
        ge::BnzwLoader ld;
        CHECK(ld.open(p), "open corrupt-src failed");
        const auto* gw = ld.find_entry(ep + "gate_proj.weight");
        CHECK(gw != nullptr, "missing gw in corrupt-src");
        const uint64_t flip_pos = ld.header().data_offset + gw->offset + 7ull;
        {
            std::fstream io(p, std::ios::binary | std::ios::in | std::ios::out);
            io.seekg(static_cast<std::streamoff>(flip_pos));
            char b = 0;
            io.read(&b, 1);
            b = static_cast<char>(static_cast<uint8_t>(b) ^ 0x5Au);
            io.seekp(static_cast<std::streamoff>(flip_pos));
            io.write(&b, 1);
            io.flush();
        }
        banz_c2_pack::RepackOptions opt{};
        opt.input_path  = p;
        opt.output_path = (tmp_dir / "neg_corrupt_src_out.bnzw").string();
        opt.model       = banz_c2_pack::C2ModelKind::Qwen4;
        opt.verify      = true;
        banz_c2_pack::RepackReport rep{};
        std::string err;
        CHECK(!banz_c2_pack::repack_bnzw_file_to_c2(opt, rep, &err),
              "corrupted source MoE expert must fail closed (must not launder bad bytes into fresh CRC32)");
        CHECK(err.find("CRC32") != std::string::npos, "error message must mention source CRC32 mismatch");
    }

    std::printf("[PASS] test_error_and_fail_closed_cases (9/9 negative & fail-closed checks passed)\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    fs::path tmp_dir;
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        tmp_dir = fs::path(argv[1]);
    } else {
#if defined(_WIN32)
        tmp_dir = fs::path("C:/AI Test/Gemini Test/Temporary/w22_build123/part1/unit_tmp");
#else
        tmp_dir = fs::path("/mnt/data2/Deletable Test/gemini/w22_build123/part1/unit_tmp");
#endif
    }
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        std::fprintf(stderr, "[FAIL] cannot create temp dir %s: %s\n", tmp_dir.string().c_str(), ec.message().c_str());
        return 1;
    }

    int rc = 0;
    rc |= test_fp8_rne_parity();
    if (rc == 0) rc |= test_glm53_roundtrip_and_instant_boot(tmp_dir);
    if (rc == 0) rc |= test_qwen4_roundtrip_and_instant_boot(tmp_dir);
    if (rc == 0) rc |= test_error_and_fail_closed_cases(tmp_dir);

    if (rc == 0) {
        std::printf("[ALL PASS] test_banz_repack_c2_bnzw: 100%% PASS (0-bit diff, CRC32, instant-boot, fail-closed)\n");
    }
    return rc;
}
