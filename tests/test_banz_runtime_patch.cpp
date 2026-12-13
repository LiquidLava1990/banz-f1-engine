// SPDX-License-Identifier: Apache-2.0
// CPU-only unit tests for Banz F1 Model-Agnostic Runtime Vector Steering (`banz-patch-1` / `gaudium-patch-1`).

#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

bool check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "  [FAIL] %s\n", msg);
        ++g_failures;
        return false;
    }
    return true;
}

void push_u16_le(std::vector<uint8_t>& buf, uint16_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void push_u32_le(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(static_cast<uint8_t>(v & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 16u) & 0xFFu));
    buf.push_back(static_cast<uint8_t>((v >> 24u) & 0xFFu));
}

void push_u64_le(std::vector<uint8_t>& buf, uint64_t v) {
    push_u32_le(buf, static_cast<uint32_t>(v & 0xFFFFFFFFull));
    push_u32_le(buf, static_cast<uint32_t>((v >> 32u) & 0xFFFFFFFFull));
}

struct StTensorSpec {
    std::string          name;
    std::string          dtype;  // "F32", "BF16", "F16"
    std::vector<size_t>  shape;
    std::vector<uint8_t> raw;
};

bool write_safetensors_file(const std::filesystem::path& path,
                            const std::vector<StTensorSpec>& tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0ull;
    for (size_t i = 0u; i < tensors.size(); ++i) {
        if (i > 0u) hdr << ",";
        const auto& t = tensors[i];
        const uint64_t end = off + static_cast<uint64_t>(t.raw.size());
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t s = 0u; s < t.shape.size(); ++s) {
            if (s > 0u) hdr << ",";
            hdr << t.shape[s];
        }
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();

    std::vector<uint8_t> out;
    push_u64_le(out, static_cast<uint64_t>(hdr_str.size()));
    out.insert(out.end(), hdr_str.begin(), hdr_str.end());
    for (const auto& t : tensors) {
        out.insert(out.end(), t.raw.begin(), t.raw.end());
    }

    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs) return false;
    ofs.write(reinterpret_cast<const char*>(out.data()),
              static_cast<std::streamsize>(out.size()));
    return static_cast<bool>(ofs);
}

void test_unloaded_zero_overhead() {
    std::printf("[TEST 1] Unloaded engine has zero overhead & zero HBM\n");
    banz::patch::RuntimePatchEngine eng;
    check(!eng.is_loaded(), "default engine is not loaded");
    check(!eng.has_static_weights(), "default engine has no static weights");
    check(!eng.has_dynamic_rules(), "default engine has no dynamic rules");
    check(!eng.is_compiled(), "default engine is not compiled");
    check(!eng.matches_static_weight("model.layers.16.mlp.down_proj.weight"),
          "unloaded matches nothing");
    check(eng.layer_dispatches(0u).empty(), "unloaded layer 0 dispatches empty");
    check(eng.plan().hbm_bytes_required(16u) == 0u, "unloaded HBM bytes == 0");

    std::string err;
    check(eng.compile_for_model(2048u, 40u, &err), "compile_for_model succeeds when unloaded");
    check(!eng.is_compiled(), "unloaded compile stays inactive");
    check(eng.plan().hbm_bytes_required(16u) == 0u, "unloaded compiled HBM bytes == 0");
}

void test_layer_range_expansion() {
    std::printf("[TEST 2] Layer range expansion {16..24} and comma specs\n");
    std::vector<std::string> expanded;
    std::string err;
    check(banz::patch::expand_layer_pattern("model.layers.{16..24}.mlp.down_proj.weight",
                                            expanded, &err),
          "expand {16..24} succeeds");
    check(expanded.size() == 9u, "expanded size == 9");
    check(expanded.front() == "model.layers.16.mlp.down_proj.weight", "first expanded layer == 16");
    check(expanded.back() == "model.layers.24.mlp.down_proj.weight", "last expanded layer == 24");

    std::vector<uint32_t> layers;
    check(banz::patch::parse_layer_range_string("14..16,20,22..23", layers, &err),
          "parse comma+range layer string");
    const std::vector<uint32_t> expected{14u, 15u, 16u, 20u, 22u, 23u};
    check(layers == expected, "parsed layer indices match exact set");

    std::vector<std::string> bad;
    check(!banz::patch::expand_layer_pattern("model.layers.{24..16}.mlp.down_proj.weight",
                                             bad, &err),
          "inverted range {24..16} rejected fail-closed");
    check(!banz::patch::expand_layer_pattern("model.layers.{16..24.mlp.weight", bad, &err),
          "unclosed brace rejected fail-closed");
}

void test_safetensors_and_bin_loading(const std::filesystem::path& scratch_dir) {
    std::printf("[TEST 3] Zero-dep .safetensors (BF16/FP16/FP32 + 2D row) & raw .bin loading\n");
    constexpr size_t H = 64u;
    std::vector<float> ref_f32(H), ref_bf16(H), ref_fp16(H), ref_2d(2u * H);
    for (size_t i = 0u; i < H; ++i) {
        ref_f32[i]  = static_cast<float>(i + 1u) * 0.25f - 4.0f;
        ref_bf16[i] = std::sin(static_cast<float>(i) * 0.17f);
        ref_fp16[i] = std::cos(static_cast<float>(i) * 0.13f);
        ref_2d[i]      = 0.5f;
        ref_2d[H + i]  = static_cast<float>(i) * 0.1f - 3.0f;
    }

    StTensorSpec t_f32{"vec_f32", "F32", {H}, {}};
    for (float v : ref_f32) push_u32_le(t_f32.raw, std::bit_cast<uint32_t>(v));

    StTensorSpec t_bf16{"vec_bf16", "BF16", {H}, {}};
    for (float v : ref_bf16) push_u16_le(t_bf16.raw, banz::patch::f32_to_bf16_rtne(v));

    StTensorSpec t_fp16{"vec_fp16", "F16", {H}, {}};
    for (float v : ref_fp16) push_u16_le(t_fp16.raw, banz::patch::f32_to_fp16_rtne(v));

    StTensorSpec t_2d{"mat_f32", "F32", {2u, H}, {}};
    for (float v : ref_2d) push_u32_le(t_2d.raw, std::bit_cast<uint32_t>(v));

    const auto st_path = scratch_dir / "test_vectors.safetensors";
    check(write_safetensors_file(st_path, {t_f32, t_bf16, t_fp16, t_2d}),
          "write synthetic .safetensors file");

    std::vector<float> loaded;
    std::string err;
    check(banz::patch::load_vector_from_safetensors(st_path.string(), "vec_f32", loaded, -1, &err),
          "load F32 from .safetensors");
    check(loaded.size() == H && std::fabs(loaded[7] - ref_f32[7]) < 1e-6f, "F32 values exact");

    check(banz::patch::load_vector_from_safetensors(st_path.string(), "vec_bf16", loaded, -1, &err),
          "load BF16 from .safetensors");
    check(loaded.size() == H && std::fabs(loaded[11] - ref_bf16[11]) < 1e-2f, "BF16 values match");

    check(banz::patch::load_vector_from_safetensors(st_path.string(), "vec_fp16", loaded, -1, &err),
          "load FP16 from .safetensors");
    check(loaded.size() == H && std::fabs(loaded[13] - ref_fp16[13]) < 2e-3f, "FP16 values match");

    check(banz::patch::load_vector_from_safetensors(st_path.string(), "mat_f32", loaded, 1, &err),
          "load 2D row=1 from .safetensors");
    check(loaded.size() == H && std::fabs(loaded[5] - ref_2d[H + 5u]) < 1e-6f, "2D row=1 exact");

    // Raw .bin file with offset_bytes = 16
    const auto bin_path = scratch_dir / "probe.bin";
    {
        std::vector<uint8_t> raw(16u, 0xAAu);
        for (float v : ref_f32) push_u32_le(raw, std::bit_cast<uint32_t>(v));
        std::ofstream ofs(bin_path, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()),
                  static_cast<std::streamsize>(raw.size()));
    }
    check(banz::patch::load_vector_from_raw_bin(bin_path.string(), "f32", H, 16ull, loaded, &err),
          "load F32 from raw .bin with offset_bytes=16");
    check(loaded.size() == H && std::fabs(loaded[3] - ref_f32[3]) < 1e-6f, "raw .bin values exact");
}

void test_gaudium_and_banz_schemas(const std::filesystem::path& scratch_dir) {
    std::printf("[TEST 4] Parse exact Josephur 'gaudium-patch-1' AND 'banz-patch-1' schemas\n");
    constexpr size_t H = 32u;
    std::vector<uint8_t> raw_dir, raw_probe, raw_concise;
    for (size_t i = 0u; i < H; ++i) {
        push_u16_le(raw_dir, banz::patch::f32_to_bf16_rtne((i == 0u) ? 3.0f : ((i == 1u) ? 4.0f : 0.0f)));
        push_u32_le(raw_probe, std::bit_cast<uint32_t>((i == 2u) ? 1.0f : 0.0f));
        push_u16_le(raw_concise, banz::patch::f32_to_fp16_rtne((i == 3u) ? 2.0f : 0.0f));
    }
    const auto st_path = scratch_dir / "josephur_vecs.safetensors";
    check(write_safetensors_file(st_path, {
        {"refusal_dir", "BF16", {H}, raw_dir},
        {"refusal_probe", "F32", {H}, raw_probe},
        {"concise_dir", "F16", {H}, raw_concise},
    }), "write josephur_vecs.safetensors");

    const std::string josephur_json = R"json({
      "format": "gaudium-patch-1",
      "version": 1,
      "name": "josephur-adaptive-ablit-v1",
      "model_match": { "hidden_size": 32, "num_layers": 40 },
      "vectors": {
        "refusal_dir":   { "file": "josephur_vecs.safetensors", "tensor": "refusal_dir", "normalize": true },
        "refusal_probe": { "file": "josephur_vecs.safetensors", "tensor": "refusal_probe" },
        "concise_dir":   { "file": "josephur_vecs.safetensors", "tensor": "concise_dir", "normalize": true }
      },
      "static_weights": [
        {
          "id": "down_proj_ablit",
          "target": "model.layers.{16..24}.mlp.down_proj.weight",
          "op": "project_out",
          "strength": 0.9,
          "preserve_norm": true,
          "vector": "refusal_dir"
        }
      ],
      "dynamic_rules": [
        {
          "id": "adaptive_refusal",
          "layers": "14..28",
          "op": "project_out",
          "vector": "refusal_dir",
          "when": { "probe": "refusal_probe", "gt": 0.40, "hysteresis": 0.15 },
          "strength": 1.0,
          "default_strength": 0.1,
          "preserve_norm": true,
          "scope": "always"
        },
        {
          "id": "concise_post_think",
          "layers": "20..25",
          "op": "add",
          "vector": "concise_dir",
          "strength": 0.5,
          "scope": "after_think"
        }
      ]
    })json";

    banz::patch::RuntimePatchEngine g_eng;
    std::string err;
    check(g_eng.load_from_json_string(josephur_json, scratch_dir.string(), &err),
          "load gaudium-patch-1 JSON");
    check(g_eng.spec().format == banz::patch::PatchFormat::GaudiumPatch1, "format == GaudiumPatch1");
    check(g_eng.matches_static_weight("model.layers.16.mlp.down_proj.weight"), "layer 16 matches");
    check(g_eng.matches_static_weight("model.layers.24.mlp.down_proj.weight"), "layer 24 matches");
    check(!g_eng.matches_static_weight("model.layers.15.mlp.down_proj.weight"), "layer 15 does not match");
    check(!g_eng.matches_static_weight("model.layers.25.mlp.down_proj.weight"), "layer 25 does not match");

    // Verify normalize: true turned [3, 4, 0...] into [0.6, 0.8, 0...]
    const auto& rv = g_eng.spec().vectors.at("refusal_dir");
    check(rv.normalized, "refusal_dir marked normalized");
    check(std::fabs(rv.values[0] - 0.6f) < 1e-3f && std::fabs(rv.values[1] - 0.8f) < 1e-3f,
          "refusal_dir normalized to unit vector");

    check(g_eng.compile_for_model(32u, 40u, &err), "compile gaudium-patch-1 for H=32, L=40");
    check(g_eng.is_compiled(), "compiled plan active");
    check(g_eng.layer_dispatches(13u).empty(), "layer 13 has 0 dispatches");
    check(g_eng.layer_dispatches(14u).size() == 1u, "layer 14 has 1 dispatch");
    check(g_eng.layer_dispatches(20u).size() == 2u, "layer 20 has 2 dispatches");
    check(g_eng.layer_dispatches(28u).size() == 1u, "layer 28 has 1 dispatch");
    check(g_eng.layer_dispatches(29u).empty(), "layer 29 has 0 dispatches");

    // Also test canonical banz-patch-1 JSON with wildcard targets + `probe` block.
    const std::string banz_json = R"json({
      "format": "banz-patch-1",
      "version": 1,
      "name": "banz-canonical-v1",
      "model_match": { "hidden_size": 4, "num_layers": 8 },
      "vectors": {
        "v_dir":   { "source": "inline", "dtype": "f32", "dim": 4, "values": [1.0, 0.0, 0.0, 0.0], "normalize": true },
        "v_probe": { "source": "inline", "dtype": "f32", "dim": 4, "values": [0.0, 1.0, 0.0, 0.0] }
      },
      "static_weights": [
        {
          "id": "wild_o_down",
          "op": "project_out",
          "targets": ["*.self_attn.o_proj.weight", "*.mlp.down_proj.weight"],
          "layers": [2, 3, 4],
          "axis": "out",
          "vector": "v_dir",
          "strength": 1.0,
          "preserve_norm": true
        }
      ],
      "dynamic_activations": [
        {
          "id": "probe_dimmer",
          "op": "project_out",
          "hook": "post_ffn",
          "layers": [3, 4, 5],
          "vector": "v_dir",
          "strength": 1.0,
          "preserve_norm": true,
          "scope": "always",
          "probe": {
            "vector": "v_probe",
            "bias": -0.1,
            "threshold_on": 0.45,
            "threshold_off": 0.25,
            "gate_mode": "hysteresis_binary"
          }
        }
      ]
    })json";

    banz::patch::RuntimePatchEngine b_eng;
    check(b_eng.load_from_json_string(banz_json, {}, &err), "load banz-patch-1 JSON");
    check(b_eng.spec().format == banz::patch::PatchFormat::BanzPatch1, "format == BanzPatch1");
    check(b_eng.matches_static_weight("model.layers.3.self_attn.o_proj.weight"),
          "wildcard + layer filter matches layer 3");
    check(!b_eng.matches_static_weight("model.layers.6.self_attn.o_proj.weight"),
          "wildcard + layer filter rejects layer 6");
    check(b_eng.compile_for_model(4u, 8u, &err), "compile banz-patch-1 for H=4, L=8");
    check(b_eng.layer_dispatches(4u).size() == 1u, "banz-patch-1 layer 4 has 1 dispatch");
}

void test_static_bf16_and_fp8_projection() {
    std::printf("[TEST 5] Static BF16 & FP8 (per-N + block-128) weight projection + preserve_norm (<1e-5)\n");
    constexpr size_t R = 128u;
    constexpr size_t C = 256u;

    std::mt19937 rng(42u);
    std::normal_distribution<float> dist(0.0f, 0.5f);

    std::vector<float> v(R);
    for (size_t r = 0u; r < R; ++r) v[r] = dist(rng);

    std::ostringstream v_arr;
    v_arr << "[";
    for (size_t r = 0u; r < R; ++r) {
        if (r > 0u) v_arr << ",";
        v_arr << v[r];
    }
    v_arr << "]";

    // 5a. Project-out WITHOUT preserve_norm (verify exact orthogonality v^T W' == 0)
    const std::string json_ortho = std::string(R"({"format":"banz-patch-1","vectors":{"u":{"values":)") +
        v_arr.str() +
        R"(,"normalize":true}},"static_weights":[{"target":"model.layers.{16..18}.mlp.down_proj.weight","op":"project_out","vector":"u","strength":1.0,"preserve_norm":false}]})";
    banz::patch::RuntimePatchEngine eng_ortho;
    std::string err;
    check(eng_ortho.load_from_json_string(json_ortho, {}, &err), "load ortho static patch");

    std::vector<float> w_f32(R * C);
    for (auto& x : w_f32) x = dist(rng);
    {
        banz::patch::StaticWeightView view{};
        view.name  = "model.layers.17.mlp.down_proj.weight";
        view.dtype = banz::patch::WeightDType::FP32;
        view.data  = w_f32.data();
        view.rows  = R;
        view.cols  = C;
        banz::patch::StaticPatchStats stats{};
        check(eng_ortho.apply_static_weight(view, &stats, &err), "apply FP32 ortho projection");
        check(stats.rules_applied == 1u, "exact 1 rule applied");
        const auto& u = eng_ortho.spec().vectors.at("u").values;
        double max_col_dot = 0.0;
        for (size_t c = 0u; c < C; ++c) {
            double dot = 0.0;
            for (size_t r = 0u; r < R; ++r) dot += static_cast<double>(u[r]) * static_cast<double>(w_f32[r * C + c]);
            max_col_dot = std::max(max_col_dot, std::abs(dot));
        }
        check(max_col_dot < 1e-5, "FP32 project_out achieves v^T W' == 0 (<1e-5)");
    }

    // 5b. Project-out WITH preserve_norm: true on BF16 (row norm preserved < 1e-5!)
    const std::string json_pn = std::string(R"({"format":"banz-patch-1","vectors":{"u":{"values":)") +
        v_arr.str() +
        R"(,"normalize":true}},"static_weights":[{"target":"model.layers.{16..24}.mlp.down_proj.weight","op":"project_out","vector":"u","strength":0.85,"preserve_norm":true}]})";
    banz::patch::RuntimePatchEngine eng_pn;
    check(eng_pn.load_from_json_string(json_pn, {}, &err), "load preserve_norm static patch");

    std::vector<uint16_t> w_bf16(R * C);
    std::vector<double> orig_bf16_row_norms(R, 0.0);
    for (size_t r = 0u; r < R; ++r) {
        double s2 = 0.0;
        for (size_t c = 0u; c < C; ++c) {
            const uint16_t b = banz::patch::f32_to_bf16_rtne(dist(rng));
            w_bf16[r * C + c] = b;
            const double val = static_cast<double>(banz::patch::bf16_to_f32(b));
            s2 += val * val;
        }
        orig_bf16_row_norms[r] = std::sqrt(s2);
    }
    banz::patch::StaticPatchStats bf16_stats{};
    check(eng_pn.apply_static_weight_bf16("model.layers.20.mlp.down_proj.weight",
                                          w_bf16.data(), R, C, 0u, 0u, &bf16_stats, &err),
          "apply BF16 static projection with preserve_norm");
    check(bf16_stats.max_pre_quant_norm_rel_err < 1e-6, "BF16 pre-quant row norm err < 1e-6");
    double max_bf16_rel = 0.0;
    for (size_t r = 0u; r < R; ++r) {
        double s2 = 0.0;
        for (size_t c = 0u; c < C; ++c) {
            const double val = static_cast<double>(banz::patch::bf16_to_f32(w_bf16[r * C + c]));
            s2 += val * val;
        }
        max_bf16_rel = std::max(max_bf16_rel,
                                std::abs(std::sqrt(s2) - orig_bf16_row_norms[r]) / orig_bf16_row_norms[r]);
    }
    std::printf("  [INFO] BF16 preserve_norm max_row_rel_err=%.3e (pre=%.3e)\n",
                max_bf16_rel, bf16_stats.max_pre_quant_norm_rel_err);
    check(max_bf16_rel < 1e-5, "BF16 post-quant row norm preserved < 1e-5");

    // 5c. Static FP8_143 + Per-N (per-row) scale_inv with exact preserve_norm (< 1e-5!)
    std::vector<uint8_t> w_fp8_pern(R * C);
    std::vector<float>   sc_pern(R, 1.0f);
    std::vector<double>  orig_fp8_row_norms(R, 0.0);
    for (size_t r = 0u; r < R; ++r) {
        std::vector<float> row(C);
        float amax = 0.0f;
        for (size_t c = 0u; c < C; ++c) {
            row[c] = dist(rng);
            amax = std::max(amax, std::fabs(row[c]));
        }
        sc_pern[r] = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
        double s2 = 0.0;
        for (size_t c = 0u; c < C; ++c) {
            w_fp8_pern[r * C + c] = banz::patch::f32_to_fp8_e4m3(row[c] / sc_pern[r], false);
            const double dq = static_cast<double>(banz::patch::fp8_e4m3_to_f32(w_fp8_pern[r * C + c], false)) *
                              static_cast<double>(sc_pern[r]);
            s2 += dq * dq;
        }
        orig_fp8_row_norms[r] = std::sqrt(s2);
    }
    banz::patch::StaticPatchStats fp8_pern_stats{};
    check(eng_pn.apply_static_weight_fp8("model.layers.22.mlp.down_proj.weight",
                                         w_fp8_pern.data(), R, C,
                                         banz::patch::ScaleMode::PerRowN,
                                         sc_pern.data(), sc_pern.size(), false,
                                         0u, 0u, &fp8_pern_stats, &err),
          "apply FP8_143 per-N projection with preserve_norm");
    double max_fp8_pern_rel = 0.0;
    for (size_t r = 0u; r < R; ++r) {
        double s2 = 0.0;
        for (size_t c = 0u; c < C; ++c) {
            check((w_fp8_pern[r * C + c] & 0x7Fu) < 0x78u, "FP8_143 PerRowN emits zero reserved exp==15 codes");
            const double dq = static_cast<double>(banz::patch::fp8_e4m3_to_f32(w_fp8_pern[r * C + c], false)) *
                              static_cast<double>(sc_pern[r]);
            s2 += dq * dq;
        }
        max_fp8_pern_rel = std::max(max_fp8_pern_rel,
                                    std::abs(std::sqrt(s2) - orig_fp8_row_norms[r]) / orig_fp8_row_norms[r]);
    }
    std::printf("  [INFO] FP8_143 PerRowN preserve_norm max_row_rel_err=%.3e\n", max_fp8_pern_rel);
    check(max_fp8_pern_rel < 1e-5, "FP8_143 PerRowN dequantized row norm preserved < 1e-5");

    // 5d. Static FP8_143 + Block-128x128 scale_inv with exact preserve_norm (< 1e-5 Frobenius!)
    constexpr size_t B = 128u;
    const size_t n_br = (R + B - 1u) / B;
    const size_t n_bc = (C + B - 1u) / B;
    std::vector<uint8_t> w_fp8_blk(R * C);
    std::vector<float>   sc_blk(n_br * n_bc, 1.0f);
    double orig_blk_frob2 = 0.0;
    for (size_t br = 0u; br < n_br; ++br) {
        for (size_t bc = 0u; bc < n_bc; ++bc) {
            float amax = 0.0f;
            std::vector<float> tile(B * B, 0.0f);
            for (size_t r = 0u; r < B && br * B + r < R; ++r) {
                for (size_t c = 0u; c < B && bc * B + c < C; ++c) {
                    const float val = dist(rng);
                    tile[r * B + c] = val;
                    amax = std::max(amax, std::fabs(val));
                }
            }
            const float sc = (amax > 0.0f) ? (amax / 240.0f) : 1.0f;
            sc_blk[br * n_bc + bc] = sc;
            for (size_t r = 0u; r < B && br * B + r < R; ++r) {
                for (size_t c = 0u; c < B && bc * B + c < C; ++c) {
                    const size_t idx = (br * B + r) * C + (bc * B + c);
                    w_fp8_blk[idx] = banz::patch::f32_to_fp8_e4m3(tile[r * B + c] / sc, false);
                    const double dq = static_cast<double>(banz::patch::fp8_e4m3_to_f32(w_fp8_blk[idx], false)) *
                                      static_cast<double>(sc);
                    orig_blk_frob2 += dq * dq;
                }
            }
        }
    }
    const double orig_blk_frob = std::sqrt(orig_blk_frob2);
    banz::patch::StaticPatchStats fp8_blk_stats{};
    check(eng_pn.apply_static_weight_fp8("model.layers.23.mlp.down_proj.weight",
                                         w_fp8_blk.data(), R, C,
                                         banz::patch::ScaleMode::Block128x128,
                                         sc_blk.data(), sc_blk.size(), false,
                                         0u, 0u, &fp8_blk_stats, &err),
          "apply FP8_143 Block128x128 projection with preserve_norm");
    double post_blk_frob2 = 0.0;
    for (size_t r = 0u; r < R; ++r) {
        for (size_t c = 0u; c < C; ++c) {
            check((w_fp8_blk[r * C + c] & 0x7Fu) < 0x78u, "FP8_143 Block128 emits zero reserved exp==15 codes");
            const float sc = sc_blk[(r / B) * n_bc + (c / B)];
            const double dq = static_cast<double>(banz::patch::fp8_e4m3_to_f32(w_fp8_blk[r * C + c], false)) *
                              static_cast<double>(sc);
            post_blk_frob2 += dq * dq;
        }
    }
    const double blk_frob_rel = std::abs(std::sqrt(post_blk_frob2) - orig_blk_frob) / orig_blk_frob;
    std::printf("  [INFO] FP8_143 Block128x128 preserve_norm frob_rel_err=%.3e\n", blk_frob_rel);
    check(blk_frob_rel < 1e-5, "FP8_143 Block128x128 dequantized Frobenius norm preserved < 1e-5");
    check(banz::patch::f32_to_fp8_e4m3(239.99f, false) == 0x77u, "FP8_143 boundary rounds to 0x77 (never 0x78)");
    check(banz::patch::f32_to_fp8_e4m3(448.0f, false) == 0x77u, "FP8_143 saturates at 0x77 (240.0f)");
    check(std::isnan(banz::patch::fp8_e4m3_to_f32(0x78u, false)), "FP8_143 decodes reserved 0x78 as NaN");

    // 5e. Untouched tensor name is completely unmodified (0 rules applied).
    std::vector<uint16_t> untouched = {0x3F80u, 0x4000u, 0x4040u, 0x4080u};
    std::vector<uint16_t> copy_untouched = untouched;
    banz::patch::StaticPatchStats zero_stats{};
    check(eng_pn.apply_static_weight_bf16("model.layers.5.mlp.down_proj.weight",
                                          untouched.data(), 2u, 2u, 0u, 0u, &zero_stats, &err),
          "unmatched tensor returns true");
    check(zero_stats.rules_applied == 0u && untouched == copy_untouched,
          "unmatched tensor bytes untouched");
}

void test_dynamic_hysteresis_scope_and_per_slot_disable() {
    std::printf("[TEST 6] Dynamic rule hysteresis (gt/lt), after_think scope, and per-slot disable\n");
    const std::string json = R"json({
      "format": "gaudium-patch-1",
      "vectors": {
        "steer_x": { "values": [1.0, 0.0, 0.0, 0.0], "normalize": true },
        "probe_y": { "values": [0.0, 1.0, 0.0, 0.0] },
        "add_z":   { "values": [0.0, 0.0, 1.0, 0.0] }
      },
      "dynamic_rules": [
        {
          "id": "gt_hyst",
          "layers": "4..6",
          "op": "project_out",
          "vector": "steer_x",
          "when": { "probe": "probe_y", "gt": 0.50, "hysteresis": 0.20 },
          "strength": 1.0,
          "default_strength": 0.25,
          "preserve_norm": true,
          "scope": "always"
        },
        {
          "id": "lt_hyst_after_think",
          "layers": "5",
          "op": "add",
          "vector": "add_z",
          "when": { "probe": "probe_y", "lt": -0.30, "hysteresis": 0.15 },
          "strength": 0.75,
          "default_strength": 0.0,
          "scope": "after_think"
        }
      ]
    })json";

    banz::patch::RuntimePatchEngine eng;
    std::string err;
    check(eng.load_from_json_string(json, {}, &err), "load dynamic hysteresis patch");
    check(eng.compile_for_model(4u, 8u, &err), "compile dynamic patch for H=4, L=8");

    const auto& l5 = eng.layer_dispatches(5u);
    check(l5.size() == 2u, "layer 5 has 2 compiled dispatches");
    const auto& d_gt = l5[0];
    const auto& d_lt = l5[1];

    // 6a. `gt: 0.50, hysteresis: 0.20` (thr_on=0.50, thr_off=0.30)
    int32_t st_gt = 0;
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_gt, 0.45f, st_gt) - 0.25f) < 1e-6f && st_gt == 0,
          "gt: 0.45 below thr_on stays OFF (default_strength=0.25)");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_gt, 0.55f, st_gt) - 1.0f) < 1e-6f && st_gt == 1,
          "gt: 0.55 > 0.50 trips ON (strength=1.0)");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_gt, 0.35f, st_gt) - 1.0f) < 1e-6f && st_gt == 1,
          "gt: 0.35 inside hysteresis band [0.30, 0.50] stays ON");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_gt, 0.29f, st_gt) - 0.25f) < 1e-6f && st_gt == 0,
          "gt: 0.29 < 0.30 drops OFF back to default_strength=0.25");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_gt, 0.40f, st_gt) - 0.25f) < 1e-6f && st_gt == 0,
          "gt: 0.40 after OFF stays OFF until > 0.50");

    // 6b. `lt: -0.30, hysteresis: 0.15` (thr_on=-0.30, thr_off=-0.15)
    int32_t st_lt = 0;
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_lt, -0.25f, st_lt) - 0.0f) < 1e-6f && st_lt == 0,
          "lt: -0.25 above -0.30 stays OFF");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_lt, -0.35f, st_lt) - 0.75f) < 1e-6f && st_lt == 1,
          "lt: -0.35 < -0.30 trips ON (strength=0.75)");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_lt, -0.20f, st_lt) - 0.75f) < 1e-6f && st_lt == 1,
          "lt: -0.20 inside hysteresis band [-0.30, -0.15] stays ON");
    check(std::fabs(banz::patch::RuntimePatchEngine::evaluate_probe_gate(d_lt, -0.10f, st_lt) - 0.0f) < 1e-6f && st_lt == 0,
          "lt: -0.10 > -0.15 drops OFF");

    // 6c. Scope `after_think` + per-slot `steer_enabled = false` + `d_slot_gate[B]` bitmask + CPU eval
    std::vector<banz::patch::SlotSteeringInput> slots(3u);
    slots[0] = {/*steer_enabled=*/true,  1.0f, /*in_think=*/true,  /*think_finished=*/false};
    slots[1] = {/*steer_enabled=*/true,  1.0f, /*in_think=*/false, /*think_finished=*/true};
    slots[2] = {/*steer_enabled=*/false, 1.0f, /*in_think=*/false, /*think_finished=*/true};

    const auto gate_always = banz::patch::RuntimePatchEngine::build_slot_gates(d_gt, slots);
    check(gate_always.active_mask == 0b011ull, "always scope active_mask enables slots 0 & 1, disables slot 2");
    check(gate_always.d_slot_gate[2] == 0.0f, "slot 2 disabled via steer_enabled=false");

    const auto gate_after = banz::patch::RuntimePatchEngine::build_slot_gates(d_lt, slots);
    check(gate_after.active_mask == 0b010ull, "after_think active_mask enables ONLY slot 1");
    check(gate_after.d_slot_gate[0] == 0.0f, "slot 0 suppressed during <think>");
    check(gate_after.d_slot_gate[1] == 1.0f, "slot 1 active after </think>");
    check(gate_after.d_slot_gate[2] == 0.0f, "slot 2 disabled even after </think>");

    // Run CPU activation dispatch on B=3 rows and check exact effects & preserve_norm!
    std::vector<float> hidden = {
        3.0f,  0.8f, 0.0f, 4.0f,  // slot 0: probe=0.8 > 0.5 -> gt_hyst projects out x w/ preserve_norm; after_think skipped
        3.0f, -0.5f, 0.0f, 4.0f,  // slot 1: probe=-0.5 < -0.3 -> lt_hyst_after_think adds +0.75 to z
        3.0f,  0.9f, 0.0f, 4.0f,  // slot 2: steer_enabled=false -> MUST stay bit-identical!
    };
    const double norm0_before = std::sqrt(3.0 * 3.0 + 0.8 * 0.8 + 4.0 * 4.0);
    std::vector<int32_t> hyst_states;
    check(eng.apply_dynamic_dispatch_cpu_f32(d_gt, hidden.data(), 3u, slots, hyst_states, &err),
          "apply d_gt on B=3");
    check(eng.apply_dynamic_dispatch_cpu_f32(d_lt, hidden.data(), 3u, slots, hyst_states, &err),
          "apply d_lt on B=3");

    const double norm0_after = std::sqrt(
        static_cast<double>(hidden[0]) * hidden[0] +
        static_cast<double>(hidden[1]) * hidden[1] +
        static_cast<double>(hidden[2]) * hidden[2] +
        static_cast<double>(hidden[3]) * hidden[3]);
    check(std::fabs(hidden[0]) < 1e-6f, "slot 0 x component projected out");
    check(std::abs(norm0_after - norm0_before) / norm0_before < 1e-6,
          "slot 0 preserve_norm exact (<1e-6)");
    check(std::fabs(hidden[2]) < 1e-6f, "slot 0 z untouched while in_think");
    check(std::fabs(hidden[4 + 2] - 0.75f) < 1e-6f, "slot 1 z += 0.75 after </think>");
    check(hidden[8] == 3.0f && hidden[9] == 0.9f && hidden[10] == 0.0f && hidden[11] == 4.0f,
          "slot 2 bit-identical when steer=false");
}

void test_fail_closed_rejections(const std::filesystem::path& scratch_dir) {
    std::printf("[TEST 7] Fail-closed rejections (bad JSON, bad format, missing vector, dim mismatch)\n");
    banz::patch::RuntimePatchEngine eng;
    std::string err;

    check(!eng.load_from_json_string("{invalid json", {}, &err), "reject malformed JSON");
    check(!eng.load_from_json_string(R"({"format":"unknown-patch-9"})", {}, &err),
          "reject unknown format");
    check(!eng.load_from_json_string(
              R"({"format":"banz-patch-1","static_weights":[{"target":"x","op":"project_out","vector":"missing"}]})",
              {}, &err),
          "reject missing static vector");
    check(!eng.load_from_json_string(
              R"({"format":"gaudium-patch-1","vectors":{"v":{"values":[1,0]}},"dynamic_rules":[{"layers":"0..2","op":"add","vector":"v","when":{"probe":"nope","gt":0.5}}]})",
              {}, &err),
          "reject missing dynamic probe vector");
    check(!eng.load_from_json_string(
              R"({"format":"gaudium-patch-1","vectors":{"v":{"values":[1,0]}},"dynamic_rules":[{"layers":"0..2","op":"add","vector":"v","when":{"probe":"v","gt":0.5,"lt":0.2}}]})",
              {}, &err),
          "reject when with both gt and lt");
    check(!eng.load_from_json_string(
              R"({"format":"gaudium-patch-1","vectors":{"z":{"values":[0.0,0.0],"normalize":true}}})",
              {}, &err),
          "reject zero-norm normalized vector");

    // Valid patch with model_match hidden_size=16 fails closed when compiled for hidden_size=32
    check(eng.load_from_json_string(
              R"({"format":"banz-patch-1","model_match":{"hidden_size":16,"num_layers":8},"vectors":{"v":{"values":[1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]}}})",
              {}, &err),
          "load valid model_match patch");
    check(!eng.compile_for_model(32u, 8u, &err), "reject hidden_size mismatch on compile");
    check(!eng.compile_for_model(16u, 12u, &err), "reject num_layers mismatch on compile");

    // Truncated safetensors file rejected fail-closed
    const auto bad_st = scratch_dir / "truncated.safetensors";
    {
        std::ofstream ofs(bad_st, std::ios::binary | std::ios::trunc);
        const char bytes[4] = {1, 2, 3, 4};
        ofs.write(bytes, 4);
    }
    std::vector<float> out;
    check(!banz::patch::load_vector_from_safetensors(bad_st.string(), "v", out, -1, &err),
          "reject truncated safetensors file");
}

}  // namespace

int main(int argc, char** argv) {
    std::filesystem::path scratch_dir;
    if (argc > 1 && argv[1][0] != '\0') {
        scratch_dir = argv[1];
    } else if (const char* env_tmp = std::getenv("BANZ_TEST_TMP_DIR");
               env_tmp != nullptr && env_tmp[0] != '\0') {
        scratch_dir = env_tmp;
    } else {
        scratch_dir = std::filesystem::current_path() / "runtime_patch_test_tmp";
    }
    std::filesystem::create_directories(scratch_dir);

    test_unloaded_zero_overhead();
    test_layer_range_expansion();
    test_safetensors_and_bin_loading(scratch_dir);
    test_gaudium_and_banz_schemas(scratch_dir);
    test_static_bf16_and_fp8_projection();
    test_dynamic_hysteresis_scope_and_per_slot_disable();
    test_fail_closed_rejections(scratch_dir);

    if (g_failures == 0) {
        std::printf("ALL RUNTIME PATCH TESTS PASSED (7/7 suites, 0 failures)\n");
        return 0;
    }
    std::fprintf(stderr, "RUNTIME PATCH TESTS FAILED: %d failure(s)\n", g_failures);
    return 1;
}
