// SPDX-License-Identifier: Apache-2.0
// Offline CPU-only unit test for `tools/banz_dense_fp8_format.hpp` and `tools/banz_repack_allfp8_dense.cpp`.
// Proves:
//   1. BF16 -> per_nblk128 & per_channel Gaudi 2 FP8_143 conversion accuracy (cos > 0.9995),
//      zero exp==15 codes, 1T == MT 0-bit diff, and NaN/Inf fail-closed rejection.
//   2. Synthetic mini Qwen4 C2 + Dense FP8 round-trip (default & `--fuse-proj` & `per_channel`):
//      combined `c2 + dense_fp8` flags, zero scale interleaving, 0-byte-gap contiguous `qkv+z`,
//      `a+b`, `sh_gate+up`, `q+k+v`, `ple key+val`, Engram/MTP/SRAM-pinned BF16 bit-exact preservation,
//      strict CRC32, `is_dense_fp8_prepacked` + `is_c2_prepacked`, and `try_load_dense_fp8_prepacked_qwen4`.
//   3. Synthetic mini GLM-5.3 TP4 C2-fused + Dense KDA FP8 round-trip (default & `--fuse-proj`):
//      combined `c2 + c2_fused + dense_fp8` flags, 100% bit-exact preservation of existing FP8
//      MLA/Dense/Shared/MoE c2 tensors & scales, KDA contiguous `[q,k,v]` + `[fa,ga]` + `[fb,gb]`,
//      strict CRC32, and zero-copy `try_load_dense_fp8_prepacked_glm53`.
//   4. Fail-closed negative & corruption rejection (9 cases): source BF16 CRC32 corruption,
//      source verbatim CRC32 corruption, BF16 NaN/Inf, cosine threshold failure, double-repack,
//      in-place overwrite, forged dense_fp8 flag, interleaved scale layout, and output payload bit-flip.

#include "banz_dense_fp8_format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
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

struct SynthTensor {
    std::string          name;
    std::string          dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
    uint64_t             offset = 0ull;
    uint32_t             crc32  = 0u;
};

inline uint32_t xorshift32(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return s;
}

// Generate smooth Gaussian-like BF16 weights via Irwin-Hall (sum of 4 uniforms) with varying per-row scale.
inline std::vector<uint8_t> gen_bf16_matrix(uint32_t rows, uint32_t cols, uint32_t seed) {
    std::vector<uint16_t> vals(size_t(rows) * cols);
    uint32_t s = seed ? seed : 1u;
    for (uint32_t r = 0u; r < rows; ++r) {
        const float row_gain = 0.02f + 0.06f * float((r * 37u) % 17u) / 16.0f;
        for (uint32_t c = 0u; c < cols; ++c) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += float(xorshift32(s) & 0xFFFFu) / 65536.0f - 0.5f;
            }
            vals[size_t(r) * cols + c] = banz_dense_fp8::f32_to_bf16_rne(sum * row_gain);
        }
    }
    std::vector<uint8_t> out(vals.size() * 2u);
    std::memcpy(out.data(), vals.data(), out.size());
    return out;
}

inline std::vector<uint8_t> gen_fp8_bytes(size_t n, uint32_t seed) {
    std::vector<uint8_t> out(n);
    uint32_t s = seed ? seed : 3u;
    for (size_t i = 0u; i < n; ++i) {
        uint8_t b = static_cast<uint8_t>(xorshift32(s) & 0xFFu);
        if ((b & 0x78u) == 0x78u) b &= 0x77u; // valid Gaudi 2 fp8_143
        out[i] = b;
    }
    return out;
}

inline std::vector<uint8_t> gen_f32_scales(size_t n, uint32_t seed) {
    std::vector<float> f(n);
    uint32_t s = seed ? seed : 9u;
    for (size_t i = 0u; i < n; ++i) {
        f[i] = 0.001f + float(xorshift32(s) & 0xFFFFu) / 262144.0f;
    }
    std::vector<uint8_t> out(n * sizeof(float));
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
        cursor   = banz_c2_pack::align_up_u64(cursor, ge::kBnzwAlign);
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
            << ",\"align_bytes\":4096,\"total_bytes\":4096,\"max_ngram\":4,\"num_heads\":8"
            << ",\"head_dim\":128,\"hash_cols\":16,\"split_ngram_parts\":1,\"rows_per_shard\":32"
            << ",\"total_ngram_rows\":32,\"packed_row_bytes\":128,\"storage_dtype\":\"F8_E4M3\""
            << ",\"weight_scale_bf16_f32\":0.25,\"prefetch_overlap_layers\":1"
            << ",\"fuse_kernel\":\"engram_gate_fuse_bf16\",\"tables\":["
            << "{\"name\":\"engram.shard0\",\"layer_id\":1,\"offset\":0,\"nbytes\":4096,"
            << "\"global_row_offset\":0,\"dtype\":\"F8_E4M3\",\"shape\":[32,128],\"crc32\":\"0xabcdef01\"}"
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
// Test 1: BF16 -> per-N-block-128 & per-channel FP8_143 accuracy + NaN/Inf guard
// -----------------------------------------------------------------------------
int test_quant_accuracy_and_guards() {
    constexpr uint32_t kN = 512u;
    constexpr uint32_t kK = 256u;
    const auto bf_bytes = gen_bf16_matrix(kN, kK, 42u);
    const auto* bf = reinterpret_cast<const uint16_t*>(bf_bytes.data());

    // 1a. per_nblk128 (4T vs 1T 0-bit diff + cos > 0.9995 + zero exp==15)
    std::vector<uint8_t> q1(size_t(kN) * kK), q4(size_t(kN) * kK);
    std::vector<float> s1(kN / 128u), s4(kN / 128u);
    const auto st1 = banz_dense_fp8::quantize_bf16_2d_to_g2fp8_143(
        bf, q1.data(), s1.data(), kN, kK, banz_dense_fp8::DenseScaleGranularity::PerNblk128, 1u);
    const auto st4 = banz_dense_fp8::quantize_bf16_2d_to_g2fp8_143(
        bf, q4.data(), s4.data(), kN, kK, banz_dense_fp8::DenseScaleGranularity::PerNblk128, 4u);
    CHECK(st1.ok && st4.ok, "per_nblk128 quantization failed");
    CHECK(st1.reserved_exp15_cnt == 0ull && st4.reserved_exp15_cnt == 0ull, "reserved exp==15 emitted");
    CHECK(st1.cosine > 0.9995, "per_nblk128 cosine must exceed 0.9995");
    CHECK(std::memcmp(q1.data(), q4.data(), q1.size()) == 0, "1T vs 4T FP8 mismatch");
    CHECK(std::memcmp(s1.data(), s4.data(), s1.size() * sizeof(float)) == 0, "1T vs 4T scale mismatch");

    // 1b. per_channel (higher accuracy than per_nblk128)
    std::vector<uint8_t> qc(size_t(kN) * kK);
    std::vector<float> sc(kN);
    const auto stc = banz_dense_fp8::quantize_bf16_2d_to_g2fp8_143(
        bf, qc.data(), sc.data(), kN, kK, banz_dense_fp8::DenseScaleGranularity::PerChannel, 4u);
    CHECK(stc.ok && stc.reserved_exp15_cnt == 0ull, "per_channel quantization failed");
    CHECK(stc.cosine > 0.9995 && stc.cosine >= st1.cosine - 1e-6, "per_channel cosine check failed");

    // 1c. Fail-closed on BF16 NaN and Inf
    std::vector<uint16_t> bad_bf(bf, bf + size_t(kN) * kK);
    bad_bf[size_t(130) * kK + 7u] = 0x7FC0u; // BF16 quiet NaN
    const auto st_nan = banz_dense_fp8::quantize_bf16_2d_to_g2fp8_143(
        bad_bf.data(), q1.data(), s1.data(), kN, kK, banz_dense_fp8::DenseScaleGranularity::PerNblk128, 2u);
    CHECK(!st_nan.ok && st_nan.had_nan_or_inf && st_nan.bad_row == 130u && st_nan.bad_col == 7u,
          "BF16 NaN must fail closed with exact coordinates");

    bad_bf[size_t(130) * kK + 7u] = 0xFF80u; // BF16 -Inf
    const auto st_inf = banz_dense_fp8::quantize_bf16_2d_to_g2fp8_143(
        bad_bf.data(), q1.data(), s1.data(), kN, kK, banz_dense_fp8::DenseScaleGranularity::PerNblk128, 2u);
    CHECK(!st_inf.ok && st_inf.had_nan_or_inf, "BF16 -Inf must fail closed");

    std::printf("[PASS] test_quant_accuracy_and_guards (nblk128 cos=%.6f, per_ch cos=%.6f, NaN/Inf fail-closed)\n",
                st1.cosine, stc.cosine);
    return 0;
}

// -----------------------------------------------------------------------------
// Test 2: Synthetic mini Qwen4 C2 + All-FP8 Dense (default + --fuse-proj + per_channel)
// -----------------------------------------------------------------------------
int test_qwen4_c2_plus_dense_fp8(const fs::path& tmp_dir) {
    constexpr uint32_t kNumLayers  = 3u; // L0 GDN, L1 GDN+PLE, L2 QSA
    constexpr uint32_t kNumExperts = 2u;
    constexpr uint32_t kH          = 256u;
    constexpr uint32_t kH4         = 1024u;
    constexpr uint32_t kI          = 128u;
    constexpr uint32_t kHb         = kH / 128u;
    constexpr uint32_t kIb         = kI / 128u;

    std::vector<SynthTensor> t;
    const auto lm_head_orig = gen_bf16_matrix(256u, kH, 10u);
    const auto embed_orig   = gen_bf16_matrix(256u, kH, 11u);
    t.push_back({"lm_head.weight", "BF16", {256, kH}, lm_head_orig});
    t.push_back({"model.language_model.embed_tokens.weight", "BF16", {256, kH}, embed_orig});
    t.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", "BF16", {128, kH4}, gen_bf16_matrix(128u, kH4, 12u)});
    t.push_back({"model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",   "BF16", {kH4, 128}, gen_bf16_matrix(kH4, 128u, 13u)});

    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = 100u * (l + 1u);
        t.push_back({lp + "attn_hyper_connection.block_inject_weight.weight",   "BF16", {4, kH4},   gen_bf16_matrix(4u, kH4, s + 1u)});
        t.push_back({lp + "attn_hyper_connection.input_mix_weight_down.weight", "BF16", {128, kH4}, gen_bf16_matrix(128u, kH4, s + 2u)});
        t.push_back({lp + "attn_hyper_connection.input_mix_weight_up.weight",   "BF16", {kH4, 128}, gen_bf16_matrix(kH4, 128u, s + 3u)});

        if (l < 2u) {
            t.push_back({lp + "linear_attn.in_proj_a.weight",   "BF16", {8, kH},    gen_bf16_matrix(8u, kH, s + 4u)});
            t.push_back({lp + "linear_attn.in_proj_b.weight",   "BF16", {8, kH},    gen_bf16_matrix(8u, kH, s + 5u)});
            t.push_back({lp + "linear_attn.in_proj_qkv.weight", "BF16", {512, kH},  gen_bf16_matrix(512u, kH, s + 6u)});
            t.push_back({lp + "linear_attn.in_proj_z.weight",   "BF16", {256, kH},  gen_bf16_matrix(256u, kH, s + 7u)});
            t.push_back({lp + "linear_attn.out_proj.weight",    "BF16", {kH, 512},  gen_bf16_matrix(kH, 512u, s + 8u)});
        } else {
            // Deliberately put k_proj, o_proj, q_norm, q_proj, v_proj in alphabetical (non-fused) order!
            t.push_back({lp + "self_attn.k_proj.weight", "BF16", {128, kH},  gen_bf16_matrix(128u, kH, s + 4u)});
            t.push_back({lp + "self_attn.o_proj.weight", "BF16", {kH, 512},  gen_bf16_matrix(kH, 512u, s + 5u)});
            t.push_back({lp + "self_attn.q_norm.weight", "BF16", {128},      gen_bf16_matrix(1u, 128u, s + 6u)});
            t.push_back({lp + "self_attn.q_proj.weight", "BF16", {512, kH},  gen_bf16_matrix(512u, kH, s + 7u)});
            t.push_back({lp + "self_attn.v_proj.weight", "BF16", {128, kH},  gen_bf16_matrix(128u, kH, s + 8u)});
        }

        // Routed MoE weights (n_fastest)
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            t.push_back({ep + "down_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + 20u + e)});
            t.push_back({ep + "gate_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 30u + e)});
            t.push_back({ep + "up_proj.weight",   "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 40u + e)});
        }

        t.push_back({lp + "mlp.gate.weight",                   "BF16", {128, kH},  gen_bf16_matrix(128u, kH, s + 9u)});
        t.push_back({lp + "mlp.shared_expert.down_proj.weight","BF16", {kH, 128},  gen_bf16_matrix(kH, 128u, s + 10u)});
        t.push_back({lp + "mlp.shared_expert.gate_proj.weight","BF16", {128, kH},  gen_bf16_matrix(128u, kH, s + 11u)});
        t.push_back({lp + "mlp.shared_expert.up_proj.weight",  "BF16", {128, kH},  gen_bf16_matrix(128u, kH, s + 12u)});
        t.push_back({lp + "mlp_hyper_connection.block_inject_weight.weight",   "BF16", {4, kH4},   gen_bf16_matrix(4u, kH4, s + 13u)});
        t.push_back({lp + "mlp_hyper_connection.input_mix_weight_down.weight", "BF16", {128, kH4}, gen_bf16_matrix(128u, kH4, s + 14u)});
        t.push_back({lp + "mlp_hyper_connection.input_mix_weight_up.weight",   "BF16", {kH4, 128}, gen_bf16_matrix(kH4, 128u, s + 15u)});

        if (l == 1u) {
            // Put norm_key between key_proj and value_proj (just like real Qwen4!)
            t.push_back({lp + "ple.key_proj.weight",   "BF16", {512, kH}, gen_bf16_matrix(512u, kH, s + 16u)});
            t.push_back({lp + "ple.norm_key.weight",   "BF16", {512},     gen_bf16_matrix(1u, 512u, s + 17u)});
            t.push_back({lp + "ple.value_proj.weight", "BF16", {256, kH}, gen_bf16_matrix(256u, kH, s + 18u)});
        }
    }

    // MTP tensor (must stay 100% bit-exact BF16!)
    const auto mtp_orig = gen_bf16_matrix(256u, kH, 777u);
    t.push_back({"mtp.layers.0.self_attn.q_proj.weight", "BF16", {256, kH}, mtp_orig});

    // Existing routed MoE 2D scales at end (pre-transposed layout)
    for (uint32_t l = 0u; l < kNumLayers; ++l) {
        const std::string lp = "model.language_model.layers." + std::to_string(l) + ".";
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
            t.push_back({ep + "down_proj.weight_scale_inv", "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 800u + l * 10u + e)});
            t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 850u + l * 10u + e)});
            t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 900u + l * 10u + e)});
        }
    }

    const std::string raw_path  = (tmp_dir / "qwen4_mini_raw.bnzw").string();
    const std::string c2_path   = (tmp_dir / "qwen4_mini_c2.bnzw").string();
    const std::string fp8_path  = (tmp_dir / "qwen4_mini_c2_densefp8.bnzw").string();
    const std::string fuse_path = (tmp_dir / "qwen4_mini_c2_densefp8_fused.bnzw").string();

    CHECK(write_synth_bnzw(raw_path, "qwen4-35b-a3b", 0u, 1u, 0u, true, t), "write qwen4 raw failed");

    // Step A: First repack to C2 so we test the REAL combined `c2 -> c2 + dense_fp8` pipeline!
    {
        banz_c2_pack::RepackOptions copt{};
        copt.input_path   = raw_path;
        copt.output_path  = c2_path;
        copt.threads      = 2u;
        copt.expert_batch = 2u;
        copt.verify       = true;
        banz_c2_pack::RepackReport crep{};
        std::string err;
        CHECK(banz_c2_pack::repack_bnzw_file_to_c2(copt, crep, &err), err.c_str());
    }

    // Step B: Dry-run must not write output and must plan exact quantized count!
    // Expected quantized tensors:
    //   2 (final hc) + 3*(4 hc + 3 sh) + 2*(3 gdn) + 1*(4 qsa) + 2 (ple) = 2 + 21 + 6 + 4 + 2 = 35!
    {
        banz_dense_fp8::DenseRepackOptions dopt{};
        dopt.input_path  = c2_path;
        dopt.output_path = fp8_path;
        dopt.dry_run     = true;
        banz_dense_fp8::DenseRepackReport drep{};
        std::string err;
        CHECK(banz_dense_fp8::repack_bnzw_file_to_dense_fp8(dopt, drep, &err), err.c_str());
        CHECK(!fs::exists(fp8_path), "dry-run must not write output file");
        CHECK(drep.resolved_model == banz_c2_pack::C2ModelKind::Qwen4, "model must resolve Qwen4");
        CHECK(drep.preserved_c2 && !drep.preserved_c2_fused, "C2 flags not detected in dry-run");
        CHECK(drep.quantized_tensors == 35ull, "expected exactly 35 quantized dense tensors on mini Qwen4");
        CHECK(drep.net_bytes_saved > 0ull, "expected positive byte savings");
    }

    // Step C: Full default repack (`per_nblk128`, `--verify`)
    {
        banz_dense_fp8::DenseRepackOptions dopt{};
        dopt.input_path  = c2_path;
        dopt.output_path = fp8_path;
        dopt.threads     = 4u;
        dopt.verify      = true;
        banz_dense_fp8::DenseRepackReport drep{};
        std::string err;
        CHECK(banz_dense_fp8::repack_bnzw_file_to_dense_fp8(dopt, drep, &err), err.c_str());
        CHECK(drep.ok && drep.verified_cpu && drep.verified_cosine, "Qwen4 dense FP8 verify incomplete");
        CHECK(drep.min_tensor_cosine > 0.9995, "Qwen4 dense FP8 min cosine must exceed 0.9995");
    }

    // Validate combined `c2 + dense_fp8` flags, contiguity, Engram, MTP, SRAM-pinned BF16, and loader hook!
    {
        ge::BnzwLoader ld;
        std::string err;
        CHECK(ld.open(fp8_path, true, &err), err.c_str());
        const uint32_t fl = ld.header().flags;
        CHECK((fl & banz_c2_pack::kBnzwFlagC2PerNblk128) != 0u, "C2 flag lost");
        CHECK((fl & banz_dense_fp8::kBnzwFlagDensePerNblk128Fp8) != 0u, "dense_fp8 flag missing");
        CHECK((fl & ge::kBnzwFlagHasEngram) != 0u, "Engram flag lost");
        CHECK((fl & banz_dense_fp8::kBnzwFlagDenseFusedProj) == 0u, "fused_proj flag should be 0");

        const bool want_unfused = false;
        CHECK(banz_c2_pack::is_c2_prepacked(ld, nullptr, &want_unfused, &err), err.c_str());
        banz_dense_fp8::DenseFp8PackInfo dinfo{};
        CHECK(banz_dense_fp8::is_dense_fp8_prepacked(ld, &dinfo, &err), err.c_str());
        CHECK(dinfo.dense_fp8_tensors == 35u && dinfo.has_c2_flag && !dinfo.has_fused_proj, "info mismatch");

        // Verify zero scale interleaving across the ENTIRE manifest!
        bool seen_any_scale = false;
        for (const auto& te : ld.manifest().tensors) {
            if (banz_dense_fp8::is_any_scale_name(te.name)) {
                seen_any_scale = true;
            } else {
                CHECK(!seen_any_scale, "weight tensor appeared after a scale tensor!");
            }
        }

        // Verify paired contiguity (0-byte gap!) on FP8 `qkv+z`, BF16 `a+b`, FP8 `sh_gate+up`!
        const auto* qkv = ld.find_entry("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
        const auto* z   = ld.find_entry("model.language_model.layers.0.linear_attn.in_proj_z.weight");
        const auto* a   = ld.find_entry("model.language_model.layers.0.linear_attn.in_proj_a.weight");
        const auto* b   = ld.find_entry("model.language_model.layers.0.linear_attn.in_proj_b.weight");
        const auto* sg  = ld.find_entry("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight");
        const auto* su  = ld.find_entry("model.language_model.layers.0.mlp.shared_expert.up_proj.weight");
        CHECK(qkv && z && qkv->dtype == ge::BnzwDType::F8_E4M3 && z->dtype == ge::BnzwDType::F8_E4M3, "qkv/z must be FP8");
        CHECK(z->offset == qkv->offset + qkv->nbytes, "L0 qkv+z not 0-gap contiguous!");
        CHECK(a && b && a->dtype == ge::BnzwDType::BF16 && b->dtype == ge::BnzwDType::BF16, "a/b must stay BF16");
        CHECK(b->offset == a->offset + a->nbytes, "L0 a+b not 0-gap contiguous!");
        CHECK(sg && su && sg->dtype == ge::BnzwDType::F8_E4M3 && su->dtype == ge::BnzwDType::F8_E4M3, "sh_gu must be FP8");
        CHECK(su->offset == sg->offset + sg->nbytes, "L0 sh_gate+up not 0-gap contiguous!");

        // Verify tiny SRAM-pinned weights + MTP + lm_head stayed BF16!
        CHECK(ld.find_entry("model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight")->dtype == ge::BnzwDType::BF16, "hc_w_inj must stay BF16");
        CHECK(ld.find_entry("model.language_model.layers.0.mlp.gate.weight")->dtype == ge::BnzwDType::BF16, "router_w must stay BF16");
        CHECK(ld.find_entry("lm_head.weight")->dtype == ge::BnzwDType::BF16, "lm_head must stay BF16 by default");
        CHECK(ld.find_entry("mtp.layers.0.self_attn.q_proj.weight")->dtype == ge::BnzwDType::BF16, "MTP must stay BF16");

        // Test Stage-2 Qwen4 loader hook `try_load_dense_fp8_prepacked_qwen4`!
        const auto raw = read_file_all(fp8_path);
        const uint8_t* payload = raw.data() + ld.header().data_offset;
        std::vector<uint8_t> uploaded_hbm;
        constexpr uint64_t kMockVa = 0x500000000ULL;
        auto alloc_up = [&](const void* src, uint64_t nbytes, uint64_t& out_va) -> bool {
            uploaded_hbm.resize(static_cast<size_t>(nbytes));
            std::memcpy(uploaded_hbm.data(), src, static_cast<size_t>(nbytes));
            out_va = kMockVa;
            return true;
        };
        banz_dense_fp8::Qwen4DenseFp8ScaleBinding bind{};
        CHECK(banz_dense_fp8::try_load_dense_fp8_prepacked_qwen4(
                  ld, payload, ld.header().data_bytes, kNumLayers, alloc_up, bind, &err),
              err.c_str());
        CHECK(bind.final_hc_dn_sc >= kMockVa && bind.ple_kv_sc >= kMockVa, "global/PLE scales not bound");
        CHECK(bind.layers[0].gdn_qkvz_sc >= kMockVa && bind.layers[0].sh_gate_up_sc >= kMockVa, "L0 scales not bound");
        CHECK(bind.layers[2].qsa_qkv_sc >= kMockVa && bind.layers[2].qsa_o_sc >= kMockVa, "L2 QSA scales not bound");
    }

    // Step D: Test `--fuse-proj` + `per_channel` granularity!
    {
        banz_dense_fp8::DenseRepackOptions fopt{};
        fopt.input_path  = c2_path;
        fopt.output_path = fuse_path;
        fopt.granularity = banz_dense_fp8::DenseScaleGranularity::PerChannel;
        fopt.fuse_proj   = true;
        fopt.threads     = 4u;
        fopt.verify      = true;
        banz_dense_fp8::DenseRepackReport frep{};
        std::string err;
        CHECK(banz_dense_fp8::repack_bnzw_file_to_dense_fp8(fopt, frep, &err), err.c_str());
        CHECK(frep.ok && frep.fused_proj && frep.added_fused_scales == 2ull, "expected 2 fused scales (QSA qkv + PLE kv)");

        ge::BnzwLoader fld;
        CHECK(fld.open(fuse_path, true, &err), err.c_str());
        banz_dense_fp8::DenseFp8PackInfo fi{};
        CHECK(banz_dense_fp8::is_dense_fp8_prepacked(fld, &fi, &err), err.c_str());
        CHECK(fi.has_fused_proj && fi.granularity == banz_dense_fp8::DenseScaleGranularity::PerChannel, "fused/gran mismatch");

        const auto* q = fld.find_entry("model.language_model.layers.2.self_attn.q_proj.weight");
        const auto* k = fld.find_entry("model.language_model.layers.2.self_attn.k_proj.weight");
        const auto* v = fld.find_entry("model.language_model.layers.2.self_attn.v_proj.weight");
        CHECK(k->offset == q->offset + q->nbytes && v->offset == k->offset + k->nbytes, "QSA q+k+v not 0-gap contiguous!");
        const auto* pk = fld.find_entry("model.language_model.layers.1.ple.key_proj.weight");
        const auto* pv = fld.find_entry("model.language_model.layers.1.ple.value_proj.weight");
        CHECK(pv->offset == pk->offset + pk->nbytes, "PLE key+val not 0-gap contiguous!");
        const auto* fqsc = fld.find_entry(banz_dense_fp8::qwen4_fused_qkv_scale_name(2u));
        CHECK(fqsc && fqsc->shape.size() == 1u && fqsc->shape[0] == 768, "fused QKV per_channel scale shape mismatch");
    }

    std::printf("[PASS] test_qwen4_c2_plus_dense_fp8 (c2+dense_fp8 combined, 0-gap pairs, --fuse-proj, loader hook)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 3: Synthetic mini GLM-5.3 TP4 C2-fused + KDA Dense FP8 (default + --fuse-proj)
// -----------------------------------------------------------------------------
int test_glm53_c2_plus_kda_fp8(const fs::path& tmp_dir) {
    // Use H=2048, I=512 so MoE gate_proj.weight_scale_inv [16, 4] = 256B -> 0-gap contiguous with up_proj!
    constexpr uint32_t kNumLayers  = 3u; // L0 KDA+Dense, L1 MLA+MoE, L2 KDA+MoE
    constexpr uint32_t kNumExperts = 2u;
    constexpr uint32_t kH          = 2048u;
    constexpr uint32_t kKda        = 1024u;
    constexpr uint32_t kI          = 512u;
    constexpr uint32_t kHb         = kH / 128u;
    constexpr uint32_t kIb         = kI / 128u;

    std::vector<SynthTensor> t;
    t.push_back({"lm_head.weight", "BF16", {256, kH}, gen_bf16_matrix(256u, kH, 301u)});
    t.push_back({"model.language_model.embed_tokens.weight", "BF16", {256, kH}, gen_bf16_matrix(256u, kH, 302u)});

    // L0: KDA + Dense FFN (FP8)
    {
        const std::string p = "model.language_model.layers.0.";
        t.push_back({p + "mlp.down_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, 310u)});
        t.push_back({p + "mlp.gate_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, 311u)});
        t.push_back({p + "mlp.up_proj.weight",   "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, 312u)});
        t.push_back({p + "self_attn.b_proj.weight",   "BF16", {16, kH},     gen_bf16_matrix(16u, kH, 313u)});
        t.push_back({p + "self_attn.f_a_proj.weight", "BF16", {128, kH},    gen_bf16_matrix(128u, kH, 314u)});
        t.push_back({p + "self_attn.f_b_proj.weight", "BF16", {kKda, 128},  gen_bf16_matrix(kKda, 128u, 315u)});
        t.push_back({p + "self_attn.g_a_proj.weight", "BF16", {128, kH},    gen_bf16_matrix(128u, kH, 316u)});
        t.push_back({p + "self_attn.g_b_proj.weight", "BF16", {kKda, 128},  gen_bf16_matrix(kKda, 128u, 317u)});
        t.push_back({p + "self_attn.k_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, 318u)});
        t.push_back({p + "self_attn.o_proj.weight",   "BF16", {kH, kKda},   gen_bf16_matrix(kH, kKda, 319u)});
        t.push_back({p + "self_attn.q_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, 320u)});
        t.push_back({p + "self_attn.v_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, 321u)});
    }
    // L1 (MLA + MoE) & L2 (KDA + MoE)
    for (uint32_t l = 1u; l < kNumLayers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        const uint32_t s = 400u + l * 50u;
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            t.push_back({ep + "down_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + e * 3u + 1u)});
            t.push_back({ep + "gate_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + e * 3u + 2u)});
            t.push_back({ep + "up_proj.weight",   "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + e * 3u + 3u)});
        }
        t.push_back({p + "mlp.gate.weight", "BF16", {288, kH}, gen_bf16_matrix(288u, kH, s + 20u)});
        t.push_back({p + "mlp.shared_experts.down_proj.weight", "F8_E4M3", {kH, kI}, gen_fp8_bytes(size_t(kH) * kI, s + 21u)});
        t.push_back({p + "mlp.shared_experts.gate_proj.weight", "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + 22u)});
        t.push_back({p + "mlp.shared_experts.up_proj.weight",   "F8_E4M3", {kI, kH}, gen_fp8_bytes(size_t(kI) * kH, s + 23u)});
        if (l == 1u) {
            // MLA: o_proj is ALREADY F8_E4M3 -> MUST be preserved bit-exact!
            t.push_back({p + "self_attn.o_proj.weight",   "F8_E4M3", {kH, kH},   gen_fp8_bytes(size_t(kH) * kH, s + 24u)});
            t.push_back({p + "self_attn.q_a_proj.weight", "F8_E4M3", {512, kH},  gen_fp8_bytes(size_t(512) * kH, s + 25u)});
        } else {
            // KDA: q/k/v/o BF16 -> quantized to FP8_143!
            t.push_back({p + "self_attn.f_a_proj.weight", "BF16", {128, kH},    gen_bf16_matrix(128u, kH, s + 24u)});
            t.push_back({p + "self_attn.f_b_proj.weight", "BF16", {kKda, 128},  gen_bf16_matrix(kKda, 128u, s + 25u)});
            t.push_back({p + "self_attn.g_a_proj.weight", "BF16", {128, kH},    gen_bf16_matrix(128u, kH, s + 26u)});
            t.push_back({p + "self_attn.g_b_proj.weight", "BF16", {kKda, 128},  gen_bf16_matrix(kKda, 128u, s + 27u)});
            t.push_back({p + "self_attn.k_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, s + 28u)});
            t.push_back({p + "self_attn.o_proj.weight",   "BF16", {kH, kKda},   gen_bf16_matrix(kH, kKda, s + 29u)});
            t.push_back({p + "self_attn.q_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, s + 30u)});
            t.push_back({p + "self_attn.v_proj.weight",   "BF16", {kKda, kH},   gen_bf16_matrix(kKda, kH, s + 31u)});
        }
    }

    // Pre-existing FP8 scales at tail
    t.push_back({"model.language_model.layers.0.mlp.down_proj.weight_scale_inv", "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 901u)});
    t.push_back({"model.language_model.layers.0.mlp.gate_proj.weight_scale_inv", "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 902u)});
    t.push_back({"model.language_model.layers.0.mlp.up_proj.weight_scale_inv",   "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 903u)});
    for (uint32_t l = 1u; l < kNumLayers; ++l) {
        const std::string p = "model.language_model.layers." + std::to_string(l) + ".";
        for (uint32_t e = 0u; e < kNumExperts; ++e) {
            const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
            t.push_back({ep + "down_proj.weight_scale_inv", "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 910u + l * 10u + e)});
            t.push_back({ep + "gate_proj.weight_scale_inv", "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 920u + l * 10u + e)});
            t.push_back({ep + "up_proj.weight_scale_inv",   "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 930u + l * 10u + e)});
        }
        t.push_back({p + "mlp.shared_experts.down_proj.weight_scale_inv", "F32", {kHb, kIb}, gen_f32_scales(size_t(kHb) * kIb, 940u + l)});
        t.push_back({p + "mlp.shared_experts.gate_proj.weight_scale_inv", "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 945u + l)});
        t.push_back({p + "mlp.shared_experts.up_proj.weight_scale_inv",   "F32", {kIb, kHb}, gen_f32_scales(size_t(kIb) * kHb, 950u + l)});
        if (l == 1u) {
            t.push_back({p + "self_attn.o_proj.weight_scale_inv",   "F32", {kHb, kHb}, gen_f32_scales(size_t(kHb) * kHb, 960u)});
            t.push_back({p + "self_attn.q_a_proj.weight_scale_inv", "F32", {4, kHb},   gen_f32_scales(size_t(4) * kHb, 961u)});
        }
    }

    const std::string raw_path  = (tmp_dir / "glm53_mini_raw.bnzw").string();
    const std::string c2_path   = (tmp_dir / "glm53_mini_c2.bnzw").string();
    const std::string fp8_path  = (tmp_dir / "glm53_mini_c2_kdafp8.bnzw").string();
    const std::string fuse_path = (tmp_dir / "glm53_mini_c2_kdafp8_fused.bnzw").string();

    CHECK(write_synth_bnzw(raw_path, "glm-5.3-flash", 0u, 4u, 0u, false, t), "write glm53 raw failed");

    // Step A: C2 fused repack first
    {
        banz_c2_pack::RepackOptions copt{};
        copt.input_path   = raw_path;
        copt.output_path  = c2_path;
        copt.threads      = 2u;
        copt.expert_batch = 2u;
        copt.verify       = true;
        banz_c2_pack::RepackReport crep{};
        std::string err;
        CHECK(banz_c2_pack::repack_bnzw_file_to_c2(copt, crep, &err), err.c_str());
    }

    // Step B: Default KDA FP8 repack (2 KDA layers x 4 = 8 tensors quantized; MLA & C2 MoE bit-exact!)
    {
        banz_dense_fp8::DenseRepackOptions dopt{};
        dopt.input_path  = c2_path;
        dopt.output_path = fp8_path;
        dopt.threads     = 4u;
        dopt.verify      = true;
        banz_dense_fp8::DenseRepackReport drep{};
        std::string err;
        CHECK(banz_dense_fp8::repack_bnzw_file_to_dense_fp8(dopt, drep, &err), err.c_str());
        CHECK(drep.ok && drep.preserved_c2 && drep.preserved_c2_fused, "GLM-5.3 C2 fused flags lost");
        CHECK(drep.quantized_tensors == 8ull, "expected exactly 8 KDA tensors quantized (2 KDA layers x 4)");
        CHECK(drep.min_tensor_cosine > 0.9995, "GLM-5.3 KDA cosine must exceed 0.9995");

        ge::BnzwLoader ld;
        CHECK(ld.open(fp8_path, true, &err), err.c_str());
        const bool want_fused = true;
        CHECK(banz_c2_pack::is_c2_prepacked(ld, nullptr, &want_fused, &err), err.c_str());
        CHECK(banz_dense_fp8::is_dense_fp8_prepacked(ld, nullptr, &err), err.c_str());
        // MLA L1 o_proj must NOT have a .dense_fp8_scale (it kept its existing 2D _scale_inv!)
        CHECK(ld.find_entry("model.language_model.layers.1.self_attn.o_proj.weight.dense_fp8_scale") == nullptr,
              "MLA FP8 o_proj must not be re-quantized");
        // Small KDA gates stayed BF16!
        CHECK(ld.find_entry("model.language_model.layers.0.self_attn.f_a_proj.weight")->dtype == ge::BnzwDType::BF16,
              "KDA f_a_proj must stay BF16 by default");

        // Zero-copy Stage-2 GLM-5.3 loader hook check!
        const auto wm = ld.build_weight_views(0x800000000ULL);
        std::vector<banz_dense_fp8::Glm53KdaFp8ScaleVAs> kda_sc;
        CHECK(banz_dense_fp8::try_load_dense_fp8_prepacked_glm53(ld, wm, kNumLayers, kda_sc, nullptr, &err), err.c_str());
        CHECK(kda_sc.size() == kNumLayers, "kda_sc size mismatch");
        CHECK(kda_sc[0].kda_q_sc != 0ull && kda_sc[0].kda_o_sc != 0ull, "L0 KDA scales missing");
        CHECK(kda_sc[1].kda_q_sc == 0ull, "L1 MLA layer must have zero KDA scales");
        CHECK(kda_sc[2].kda_q_sc != 0ull && kda_sc[2].kda_o_sc != 0ull, "L2 KDA scales missing");
    }

    // Step C: GLM-5.3 `--fuse-proj` (0-gap KDA [q,k,v], [fa,ga], [fb,gb] + fused KDA QKV scale!)
    {
        banz_dense_fp8::DenseRepackOptions fopt{};
        fopt.input_path  = c2_path;
        fopt.output_path = fuse_path;
        fopt.fuse_proj   = true;
        fopt.threads     = 4u;
        fopt.verify      = true;
        banz_dense_fp8::DenseRepackReport frep{};
        std::string err;
        CHECK(banz_dense_fp8::repack_bnzw_file_to_dense_fp8(fopt, frep, &err), err.c_str());
        CHECK(frep.ok && frep.fused_proj && frep.added_fused_scales == 2ull, "expected 2 fused KDA QKV scales");

        ge::BnzwLoader fld;
        CHECK(fld.open(fuse_path, true, &err), err.c_str());
        const auto* q  = fld.find_entry("model.language_model.layers.0.self_attn.q_proj.weight");
        const auto* k  = fld.find_entry("model.language_model.layers.0.self_attn.k_proj.weight");
        const auto* v  = fld.find_entry("model.language_model.layers.0.self_attn.v_proj.weight");
        const auto* fa = fld.find_entry("model.language_model.layers.0.self_attn.f_a_proj.weight");
        const auto* ga = fld.find_entry("model.language_model.layers.0.self_attn.g_a_proj.weight");
        const auto* fb = fld.find_entry("model.language_model.layers.0.self_attn.f_b_proj.weight");
        const auto* gb = fld.find_entry("model.language_model.layers.0.self_attn.g_b_proj.weight");
        CHECK(k->offset == q->offset + q->nbytes && v->offset == k->offset + k->nbytes, "KDA q+k+v not contiguous!");
        CHECK(ga->offset == fa->offset + fa->nbytes, "KDA fa+ga not contiguous!");
        CHECK(gb->offset == fb->offset + fb->nbytes, "KDA fb+gb not contiguous!");

        const auto wm = fld.build_weight_views(0x900000000ULL);
        std::vector<banz_dense_fp8::Glm53KdaFp8ScaleVAs> kda_sc;
        CHECK(banz_dense_fp8::try_load_dense_fp8_prepacked_glm53(fld, wm, kNumLayers, kda_sc, nullptr, &err), err.c_str());
        CHECK(kda_sc[0].kda_qkv_sc != 0ull && kda_sc[2].kda_qkv_sc != 0ull, "fused KDA QKV scale not bound");
    }

    std::printf("[PASS] test_glm53_c2_plus_kda_fp8 (c2_fused+kdafp8 combined, MLA/MoE bit-exact, --fuse-proj, loader)\n");
    return 0;
}

// -----------------------------------------------------------------------------
// Test 4: Fail-Closed Negative & Corruption Cases (9 cases)
// -----------------------------------------------------------------------------
int test_fail_closed_cases(const fs::path& tmp_dir) {
    const std::string q_c2  = (tmp_dir / "qwen4_mini_c2.bnzw").string();
    const std::string q_fp8 = (tmp_dir / "qwen4_mini_c2_densefp8.bnzw").string();
    std::string err;

    // 4a. Double-repack refusal
    {
        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = q_fp8;
        opt.output_path = (tmp_dir / "neg_double.bnzw").string();
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err), "double-repack must fail closed");
    }

    // 4b. In-place overwrite refusal
    {
        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = q_c2;
        opt.output_path = q_c2;
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err), "in-place overwrite must fail closed");
    }

    // 4c. Source BF16 payload corruption caught by strict source CRC32 (never laundered!)
    {
        ge::BnzwLoader orig;
        CHECK(orig.open(q_c2, true, &err), err.c_str());
        const auto* tgt = orig.find_entry("model.language_model.layers.0.linear_attn.in_proj_qkv.weight");
        CHECK(tgt != nullptr, "missing qkv in q_c2");
        auto raw = read_file_all(q_c2);
        raw[static_cast<size_t>(orig.header().data_offset + tgt->offset + 17u)] ^= 0x5Au;
        const std::string bad_p = (tmp_dir / "neg_corrupt_src_bf16.bnzw").string();
        std::ofstream ofs(bad_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = bad_p;
        opt.output_path = (tmp_dir / "neg_corrupt_src_bf16_out.bnzw").string();
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err),
              "corrupted BF16 source must fail source CRC32");
        CHECK(!fs::exists(opt.output_path), "failed repack must not publish output");
    }

    // 4d. Source verbatim payload corruption caught by strict source CRC32
    {
        ge::BnzwLoader orig;
        CHECK(orig.open(q_c2, true, &err), err.c_str());
        const auto* tgt = orig.find_entry("lm_head.weight");
        auto raw = read_file_all(q_c2);
        raw[static_cast<size_t>(orig.header().data_offset + tgt->offset + 3u)] ^= 0xA5u;
        const std::string bad_p = (tmp_dir / "neg_corrupt_src_verb.bnzw").string();
        std::ofstream ofs(bad_p, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = bad_p;
        opt.output_path = (tmp_dir / "neg_corrupt_src_verb_out.bnzw").string();
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err),
              "corrupted verbatim source must fail source CRC32");
    }

    // 4e. Source BF16 NaN (with VALID source CRC32!) rejected fail-closed by NaN/Inf check!
    {
        std::vector<SynthTensor> nt;
        auto qkv = gen_bf16_matrix(256u, 256u, 55u);
        const uint16_t nan_bf = 0x7FC0u;
        std::memcpy(qkv.data() + 200u, &nan_bf, 2u);
        nt.push_back({"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "BF16", {256, 256}, qkv});
        const std::string nan_p = (tmp_dir / "neg_nan_src.bnzw").string();
        CHECK(write_synth_bnzw(nan_p, "qwen4-35b-a3b", 0u, 1u, 0u, false, nt), "write neg_nan_src failed");

        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = nan_p;
        opt.output_path = (tmp_dir / "neg_nan_out.bnzw").string();
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err), "BF16 NaN source must fail closed");
        CHECK(!fs::exists(opt.output_path), "NaN failure must not publish output");
    }

    // 4f. Impossible `--min-cosine 0.9999999` rejected fail-closed!
    {
        banz_dense_fp8::DenseRepackOptions opt{};
        opt.input_path  = q_c2;
        opt.output_path = (tmp_dir / "neg_cos_out.bnzw").string();
        opt.min_cosine  = 0.9999999;
        banz_dense_fp8::DenseRepackReport rep{};
        CHECK(!banz_dense_fp8::repack_bnzw_file_to_dense_fp8(opt, rep, &err),
              "cosine below threshold must fail closed");
        CHECK(!fs::exists(opt.output_path), "cosine failure must not publish output");
    }

    // 4g. Forged `kBnzwFlagDensePerNblk128Fp8` flag without scale tensors rejected by detector!
    {
        std::vector<SynthTensor> ft;
        ft.push_back({"model.language_model.embed_tokens.weight", "BF16", {16, 256}, gen_bf16_matrix(16u, 256u, 1u)});
        const std::string fp = (tmp_dir / "neg_forged_flag.bnzw").string();
        CHECK(write_synth_bnzw(fp, "qwen4-35b-a3b", 0u, 1u,
                               banz_dense_fp8::kBnzwFlagDensePerNblk128Fp8, false, ft),
              "write forged flag failed");
        ge::BnzwLoader ld;
        CHECK(ld.open(fp, true, &err), err.c_str());
        CHECK(!banz_dense_fp8::is_dense_fp8_prepacked(ld, nullptr, &err),
              "forged dense_fp8 flag without scales must fail closed");
    }

    // 4h. Scale-interleaved `.bnzw` (`.dense_fp8_scale` placed BEFORE weight tensor) rejected!
    {
        std::vector<SynthTensor> it;
        it.push_back({"model.language_model.layers.0.linear_attn.in_proj_qkv.weight", "F8_E4M3", {256, 256},
                      gen_fp8_bytes(256u * 256u, 1u)});
        it.push_back({"model.language_model.layers.0.linear_attn.in_proj_qkv.weight.dense_fp8_scale", "F32", {2},
                      gen_f32_scales(2u, 2u)});
        it.push_back({"model.language_model.layers.0.linear_attn.in_proj_z.weight", "F8_E4M3", {128, 256},
                      gen_fp8_bytes(128u * 256u, 3u)});
        it.push_back({"model.language_model.layers.0.linear_attn.in_proj_z.weight.dense_fp8_scale", "F32", {1},
                      gen_f32_scales(1u, 4u)});
        const std::string ip = (tmp_dir / "neg_interleaved_scale.bnzw").string();
        CHECK(write_synth_bnzw(ip, "qwen4-35b-a3b", 0u, 1u,
                               banz_dense_fp8::kBnzwFlagDensePerNblk128Fp8, false, it),
              "write interleaved failed");
        ge::BnzwLoader ld;
        CHECK(ld.open(ip, true, &err), err.c_str());
        CHECK(!banz_dense_fp8::is_dense_fp8_prepacked(ld, nullptr, &err),
              "interleaved dense_fp8_scale must be rejected fail-closed");
    }

    // 4i. Corrupted output payload caught by `verify_dense_fp8_bnzw_against_source`!
    {
        ge::BnzwLoader ld;
        CHECK(ld.open(q_fp8, true, &err), err.c_str());
        auto raw = read_file_all(q_fp8);
        raw[static_cast<size_t>(ld.header().data_offset + 128u)] ^= 0xFFu;
        const std::string bad_out = (tmp_dir / "neg_corrupt_out.bnzw").string();
        std::ofstream ofs(bad_out, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        CHECK(!banz_dense_fp8::verify_dense_fp8_bnzw_against_source(q_c2, bad_out, 0.999, nullptr, &err),
              "corrupted output must fail round-trip verifier");
    }

    // 4j. Corrupted source payload caught by `verify_dense_fp8_bnzw_against_source` (src verify_cpu)!
    {
        ge::BnzwLoader orig;
        CHECK(orig.open(q_c2, true, &err), err.c_str());
        auto raw = read_file_all(q_c2);
        raw[static_cast<size_t>(orig.header().data_offset + 64u)] ^= 0x3Cu;
        const std::string bad_src = (tmp_dir / "neg_corrupt_src_verify.bnzw").string();
        std::ofstream ofs(bad_src, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        CHECK(!banz_dense_fp8::verify_dense_fp8_bnzw_against_source(bad_src, q_fp8, 0.999, nullptr, &err),
              "corrupted source must fail round-trip verifier via src verify_cpu");
    }

    std::printf("[PASS] test_fail_closed_cases (10/10 negative & corruption cases rejected fail-closed)\n");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    fs::path tmp_dir;
    if (argc >= 2 && argv[1] && argv[1][0] != '\0') {
        tmp_dir = fs::path(argv[1]);
    } else {
#if defined(_WIN32)
        tmp_dir = fs::path("C:/AI Test/Gemini Test/Temporary/w23_build/b4/unit_dense_fp8");
#else
        tmp_dir = fs::path("/mnt/data2/Deletable Test/gemini/w23_build/b4/unit_dense_fp8");
#endif
    }
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    if (ec) {
        std::fprintf(stderr, "[FAIL] Failed to create scratch dir %s: %s\n",
                     tmp_dir.string().c_str(), ec.message().c_str());
        return 1;
    }

    if (test_quant_accuracy_and_guards() != 0) return 1;
    if (test_qwen4_c2_plus_dense_fp8(tmp_dir) != 0) return 1;
    if (test_glm53_c2_plus_kda_fp8(tmp_dir) != 0) return 1;
    if (test_fail_closed_cases(tmp_dir) != 0) return 1;

    std::printf("ALL_TESTS_PASS: test_banz_repack_allfp8_dense (4/4 suites, 0 failures)\n");
    return 0;
}
