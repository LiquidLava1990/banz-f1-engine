// Host test of the DeepSeek V4.1 1214 CPU vision tower (tools/banz_dsv41_vision.hpp):
//   1. The DSV41VL1 stage file: the bytes server/src/dsv41_vision.rs::stage_bytes writes (golden taken from the Rust
//      function itself), the parser round trip and every refusal.
//   2. vit.cfg, the 2D rope table and the 3 x 3 unfold against the checkpoint's inference/vision.py math, and against
//      banz/vit_engine.hpp when the build has -Iengine/include.
//   3. The kernels (AVX-512 when the host has it, and the portable set) against plain double math.
//   4. A synthetic tower in the pack's own format (vit.cfg + manifest.tsv + weights.bf16) end to end against a scalar
//      FP64 reference: layers=2 dim=64 heads=4 inter=128 patch=14 merge=3 lm_dim=96, and one with odd sizes.
//   5. The span splice (START, IMAGE rows, NEWLINE, END), the image mask, the chunk helpers, the digest cache and
//      the wiring helpers (the stage path of a request line, image aware ids for KV prefix reuse).
//
// Build: g++ -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -pthread engine/tests/test_dsv41_vision.cpp
// Run:   BANZ_TEST_SCRATCH=<throwaway folder> ./a.out
// More:  BANZ_DSV41_VISION_DIR=<pack>/vision holds the real pack against the FP64 reference on a 4 x 5 patch image
//        and times a 39 x 39 one; BANZ_DSV41_VISION_FULL=1 does the same on a synthetic pack of the 1214's sizes.

#include "../../tools/banz_dsv41_vision.hpp"

#if __has_include("banz/vit_engine.hpp")
#include "banz/vit_engine.hpp"
#define BANZ_TEST_HAS_VIT_ENGINE 1
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace banz::dsv41::vision_cpu;
using Vec = std::vector<double>;

int g_passed = 0;
int g_failed = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failed;                                                                            \
            return;                                                                                \
        }                                                                                          \
    } while (0)

#define RUN_TEST(fn, ...)                                                                          \
    do {                                                                                           \
        const int before_fail = g_failed;                                                          \
        fn(__VA_ARGS__);                                                                           \
        if (g_failed == before_fail) {                                                             \
            ++g_passed;                                                                            \
            std::printf("PASS: %s\n", #fn);                                                        \
        }                                                                                          \
    } while (0)

const char* const kMiniCfg = "layers=2\ndim=64\nheads=4\ninter=128\npatch=14\nchannels=3\nmerge=3\nlm_dim=96\n"
                             "rope_theta=10000.0\neps=1e-06\nnorm=rms\nmlp=swiglu\n";
// Sizes that leave a tail everywhere: head 20 (padded to 32 lanes), 44 outputs (not a multiple of 8), inputs 28.
const char* const kOddCfg = "layers=2\ndim=40\nheads=2\ninter=28\npatch=14\nchannels=3\nmerge=3\nlm_dim=44\n"
                            "rope_theta=10000.0\neps=1e-06\nnorm=rms\nmlp=swiglu\n";
const char* const kFullCfg = "layers=32\ndim=1024\nheads=16\ninter=2816\npatch=14\nchannels=3\nmerge=3\nlm_dim=5120\n"
                             "rope_theta=10000.0\neps=1e-06\nnorm=rms\nmlp=swiglu\n";

struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float signed_unit() { return float(double(next() >> 11) * (2.0 / 9007199254740992.0) - 1.0); }
};

uint64_t fnv1a64(const std::vector<uint8_t>& bytes) {
    uint64_t h = 14695981039346656037ULL;
    for (const uint8_t b : bytes) h = (h ^ b) * 1099511628211ULL;
    return h;
}

void set_env(const char* name, const char* value) {  // an empty value removes the variable
#if defined(_WIN32)
    _putenv_s(name, value);
#else
    if (*value == '\0') unsetenv(name);
    else setenv(name, value, 1);
#endif
}

bool has(const std::string& text, const char* part) { return text.find(part) != std::string::npos; }

void write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f.write(static_cast<const char*>(data), std::streamsize(bytes));
}

// ======================= a pack in the sidecar's format =======================
struct TensorSpec {
    std::string         name;
    std::vector<size_t> shape;
    size_t              offset = 0u;  // in BF16 values
    size_t numel() const {
        size_t n = 1u;
        for (const size_t d : shape) n *= d;
        return n;
    }
};

struct RefTensor {  // rows x cols of BF16 values (a vector is rows x 1)
    const uint16_t* data = nullptr;
    size_t          rows = 0u, cols = 0u;
    double at(size_t i) const {
        const uint32_t u = uint32_t(data[i]) << 16;
        float          f = 0.0f;
        std::memcpy(&f, &u, sizeof(f));
        return double(f);
    }
};

struct Pack {
    Config                            cfg;
    std::string                       cfg_text;
    std::map<std::string, TensorSpec> tensors;  // by name, the order the sidecar lays them out in
    std::vector<uint16_t>             blob;

    RefTensor ref(const std::string& name) const {
        const TensorSpec& t = tensors.at(name);
        return RefTensor{blob.data() + t.offset, t.shape[0], t.shape.size() > 1u ? t.numel() / t.shape[0] : 1u};
    }
};

// The 10 top tensors and 8 a block of tools/dsv41_vision_sidecar.py, with the shapes the checkpoint stores.
std::map<std::string, TensorSpec> pack_specs(const Config& c) {
    const size_t d = c.dim, lm = c.lm_dim, inter = c.inter;
    std::vector<TensorSpec> list = {{"patch.w", {d, c.patch_in()}}, {"patch.b", {d}},  {"post.w", {d}},
                                    {"proj1.w", {lm, c.proj_in()}}, {"proj1.b", {lm}}, {"proj2.w", {lm, lm}},
                                    {"proj2.b", {lm}},              {"img.start", {lm}}, {"img.end", {lm}},
                                    {"img.newline", {lm}}};
    for (uint32_t l = 0u; l < c.layers; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        list.insert(list.end(), {{p + "n1.w", {d}},          {p + "n2.w", {d}},     {p + "qkv.w", {3u * d, d}},
                                 {p + "qkv.b", {3u * d}},    {p + "o.w", {d, d}},   {p + "o.b", {d}},
                                 {p + "fc1.w", {2u * inter, d}}, {p + "fc2.w", {d, inter}}});
    }
    std::map<std::string, TensorSpec> specs;
    for (TensorSpec& t : list) specs[t.name] = std::move(t);
    return specs;
}

// Random values a tower stays well conditioned on: matrices near unit gain, norm weights near 1, small biases.
void fill_tensor(const TensorSpec& t, SplitMix64& rng, uint16_t* dst) {
    const bool  matrix = t.shape.size() == 2u, bias = t.name.ends_with(".b"), image_row = t.name.starts_with("img.");
    const float gain   = matrix ? std::sqrt(3.0f / float(t.shape[1])) : (bias ? 0.1f : (image_row ? 1.0f : 0.25f));
    const float base   = matrix || bias || image_row ? 0.0f : 1.0f;
    for (size_t i = 0u; i < t.numel(); ++i) dst[i] = f32_to_bf16(base + gain * rng.signed_unit());
}

Pack make_pack(const char* cfg_text, uint64_t seed) {
    Pack        p;
    std::string err;
    p.cfg_text = cfg_text;
    if (!parse_config(cfg_text, &p.cfg, &err)) std::fprintf(stderr, "make_pack: %s\n", err.c_str());
    p.tensors     = pack_specs(p.cfg);
    size_t cursor = 0u;  // bytes, each tensor on a 256 byte boundary as the sidecar aligns them
    for (auto& [name, t] : p.tensors) {
        cursor   = (cursor + 255u) / 256u * 256u;
        t.offset = cursor / 2u;
        cursor += t.numel() * 2u;
    }
    p.blob.assign(cursor / 2u, 0u);
    SplitMix64 rng(seed);
    for (const auto& [name, t] : p.tensors) fill_tensor(t, rng, p.blob.data() + t.offset);
    return p;
}

std::string manifest_row(const TensorSpec& t) {
    std::string shape;
    for (const size_t d : t.shape) shape += (shape.empty() ? "" : ",") + std::to_string(d);
    return t.name + "\t" + std::to_string(t.offset) + "\t" + std::to_string(t.numel()) + "\t" + shape + "\n";
}

// manifest.tsv of the pack; `swap_name` names one tensor whose row is written as `swap_row` instead.
std::string manifest_text(const Pack& p, const std::string& swap_name = {}, const std::string& swap_row = {}) {
    std::string manifest;
    for (const auto& [name, t] : p.tensors) manifest += name == swap_name ? swap_row : manifest_row(t);
    return manifest;
}

void write_pack(const std::string& dir, const Pack& p) {
    fs::create_directories(dir);
    const std::string manifest = manifest_text(p);
    write_bytes(dir + "/vit.cfg", p.cfg_text.data(), p.cfg_text.size());
    write_bytes(dir + "/manifest.tsv", manifest.data(), manifest.size());
    write_bytes(dir + "/weights.bf16", p.blob.data(), p.blob.size() * 2u);
}

std::vector<uint16_t> random_patches(size_t patches, uint64_t seed) {
    SplitMix64            rng(seed);
    std::vector<uint16_t> out(patches * kStagePatchElems);
    for (uint16_t& v : out) v = f32_to_bf16(2.0f * rng.signed_unit());
    return out;
}

// ======================= the FP64 reference: inference/vision.py written out with plain loops =======================
Vec ref_linear(const Vec& x, size_t rows, const RefTensor& w, const RefTensor* bias) {
    Vec y(rows * w.rows);
    for (size_t r = 0u; r < rows; ++r) {
        for (size_t o = 0u; o < w.rows; ++o) {
            double acc = bias != nullptr ? bias->at(o) : 0.0;
            for (size_t k = 0u; k < w.cols; ++k) acc += x[r * w.cols + k] * w.at(o * w.cols + k);
            y[r * w.rows + o] = acc;
        }
    }
    return y;
}

Vec ref_rms(const Vec& x, size_t rows, const RefTensor& weight, double eps) {
    const size_t dim = weight.rows;
    Vec          y(x.size());
    for (size_t r = 0u; r < rows; ++r) {
        double sq = 0.0;
        for (size_t c = 0u; c < dim; ++c) sq += x[r * dim + c] * x[r * dim + c];
        const double rstd = 1.0 / std::sqrt(sq / double(dim) + eps);
        for (size_t c = 0u; c < dim; ++c) y[r * dim + c] = x[r * dim + c] * rstd * weight.at(c);
    }
    return y;
}

// apply_rotary over get_vision_cos_sin: the head's halves turn by row * f for the first quarter of its lanes and by
// col * f for the second, f = 1 / theta^(2 i / rope_dim) with rope_dim = head_dim / 2.
void ref_rotate(double* v, size_t head_dim, double row, double col, double theta) {
    const size_t rope_dim = head_dim / 2u, freqs = rope_dim / 2u;
    for (size_t j = 0u; j < rope_dim; ++j) {
        const double angle = (j < freqs ? row : col) / std::pow(theta, double(2u * (j % freqs)) / double(rope_dim));
        const double a = v[j], b = v[j + rope_dim];
        v[j]            = a * std::cos(angle) - b * std::sin(angle);
        v[j + rope_dim] = b * std::cos(angle) + a * std::sin(angle);
    }
}

// One query of one head against every key: softmax(q . k / sqrt(head_dim)) v.
void ref_attend_row(const Config& c, const Vec& qkv, size_t head, size_t query, double* out) {
    const size_t d = c.dim, hd = c.head_dim(), n = qkv.size() / (3u * d), at = head * hd;
    Vec          p(n);
    for (size_t j = 0u; j < n; ++j) {
        double s = 0.0;
        for (size_t e = 0u; e < hd; ++e) s += qkv[query * 3u * d + at + e] * qkv[j * 3u * d + d + at + e];
        p[j] = s / std::sqrt(double(hd));
    }
    const double top = *std::max_element(p.begin(), p.end());
    double       sum = 0.0;
    for (double& v : p) sum += (v = std::exp(v - top));
    for (size_t e = 0u; e < hd; ++e) {
        double acc = 0.0;
        for (size_t j = 0u; j < n; ++j) acc += p[j] / sum * qkv[j * 3u * d + 2u * d + at + e];
        out[e] = acc;
    }
}

Vec ref_attention(const Config& c, Vec qkv, size_t n_w) {
    const size_t d = c.dim, hd = c.head_dim(), n = qkv.size() / (3u * d);
    for (size_t t = 0u; t < n * c.heads; ++t) {
        const size_t token = t / c.heads, head = t % c.heads;
        double*      q     = &qkv[token * 3u * d + head * hd];
        ref_rotate(q, hd, double(token / n_w), double(token % n_w), double(c.rope_theta));
        ref_rotate(q + d, hd, double(token / n_w), double(token % n_w), double(c.rope_theta));
    }
    Vec out(n * d);
    for (size_t t = 0u; t < n * c.heads; ++t) {
        const size_t token = t / c.heads, head = t % c.heads;
        ref_attend_row(c, qkv, head, token, &out[token * d + head * hd]);
    }
    return out;
}

void ref_block(const Pack& p, uint32_t layer, size_t n_w, Vec* x) {
    const Config&     c = p.cfg;
    const std::string b = "blk." + std::to_string(layer) + ".";
    const size_t      n = x->size() / c.dim, inter = c.inter;
    const RefTensor   qkv_b = p.ref(b + "qkv.b"), o_b = p.ref(b + "o.b");
    const Vec qkv  = ref_linear(ref_rms(*x, n, p.ref(b + "n1.w"), double(c.eps)), n, p.ref(b + "qkv.w"), &qkv_b);
    const Vec attn = ref_linear(ref_attention(c, qkv, n_w), n, p.ref(b + "o.w"), &o_b);
    for (size_t i = 0u; i < x->size(); ++i) (*x)[i] += attn[i];
    const Vec fc1 = ref_linear(ref_rms(*x, n, p.ref(b + "n2.w"), double(c.eps)), n, p.ref(b + "fc1.w"), nullptr);
    Vec       act(n * inter);
    for (size_t i = 0u; i < act.size(); ++i) {
        const double* row  = &fc1[i / inter * 2u * inter];  // [gate[inter], up[inter]]
        const double  gate = row[i % inter], up = row[inter + i % inter];
        act[i] = gate / (1.0 + std::exp(-gate)) * up;
    }
    const Vec mlp = ref_linear(act, n, p.ref(b + "fc2.w"), nullptr);
    for (size_t i = 0u; i < x->size(); ++i) (*x)[i] += mlp[i];
}

// Aligner input: x.view(n_h, n_w, C).permute(2, 0, 1), F.pad right and bottom, F.unfold(r, stride=r), transpose.
Vec ref_unfold(const Config& c, const Vec& feat, size_t n_h, size_t n_w) {
    const size_t r = c.merge, d = c.dim, ph = (n_h + r - 1u) / r * r, pw = (n_w + r - 1u) / r * r;
    Vec          padded(d * ph * pw, 0.0);  // [C][ph][pw]
    for (size_t i = 0u; i < n_h * n_w * d; ++i) {
        const size_t token = i / d, ch = i % d;
        padded[(ch * ph + token / n_w) * pw + token % n_w] = feat[i];
    }
    const size_t out_w = pw / r, windows = ph / r * out_w, width = d * r * r;
    Vec          rows(windows * width);
    for (size_t i = 0u; i < rows.size(); ++i) {
        const size_t l = i / width, e = i % width, ch = e / (r * r), ki = e % (r * r) / r, kj = e % r;
        rows[i] = padded[(ch * ph + l / out_w * r + ki) * pw + l % out_w * r + kj];
    }
    return rows;
}

Vec ref_forward(const Pack& p, const std::vector<uint16_t>& patches, size_t n_h, size_t n_w) {
    const Config&   c = p.cfg;
    const size_t    n = n_h * n_w;
    const RefTensor in{patches.data(), n, c.patch_in()}, patch_b = p.ref("patch.b"), b1 = p.ref("proj1.b"),
        b2 = p.ref("proj2.b");
    Vec pixels(patches.size());
    for (size_t i = 0u; i < pixels.size(); ++i) pixels[i] = in.at(i);
    Vec x = ref_linear(pixels, n, p.ref("patch.w"), &patch_b);
    for (uint32_t l = 0u; l < c.layers; ++l) ref_block(p, l, n_w, &x);
    const Vec windows = ref_unfold(c, ref_rms(x, n, p.ref("post.w"), double(c.eps)), n_h, n_w);
    const size_t merged = windows.size() / c.proj_in();
    Vec hidden = ref_linear(windows, merged, p.ref("proj1.w"), &b1);
    for (double& v : hidden) v = 0.5 * v * (1.0 + std::erf(v / std::sqrt(2.0)));
    return ref_linear(hidden, merged, p.ref("proj2.w"), &b2);
}

struct Match {
    double cosine = 0.0, max_abs = 0.0, ref_absmax = 0.0;
    size_t non_finite = 0u;
    bool within(double min_cosine, double max_frac) const {
        return non_finite == 0u && cosine >= min_cosine && max_abs <= max_frac * ref_absmax;
    }
};

Match compare(const std::vector<float>& got, const Vec& ref) {
    Match  m;
    double dot = 0.0, gg = 0.0, rr = 0.0;
    for (size_t i = 0u; i < ref.size() && i < got.size(); ++i) {
        const double g = double(got[i]);
        m.non_finite += std::isfinite(g) ? 0u : 1u;
        dot += g * ref[i];
        gg += g * g;
        rr += ref[i] * ref[i];
        m.max_abs    = std::max(m.max_abs, std::fabs(g - ref[i]));
        m.ref_absmax = std::max(m.ref_absmax, std::fabs(ref[i]));
    }
    m.cosine = got.size() == ref.size() && gg > 0.0 && rr > 0.0 ? dot / std::sqrt(gg * rr) : 0.0;
    return m;
}

std::vector<float> widen(const std::vector<uint16_t>& rows) {
    std::vector<float> out(rows.size());
    std::transform(rows.begin(), rows.end(), out.begin(), bf16_to_f32);
    return out;
}

Dsv41VisionTower::Options options(size_t threads, bool simd, size_t cache_bytes = 64u << 20) {
    Dsv41VisionTower::Options opt;
    opt.threads     = threads;
    opt.simd        = simd;
    opt.cache_bytes = cache_bytes;
    return opt;
}

// ======================= 1. the stage file =======================
// The prompt the scratch Rust program fed stage_bytes: text, a 1 x 1 patch image, text, a 2 x 4 patch image, text.
Stage golden_stage() {
    Stage    st;
    uint32_t seed = 0u;
    st.token_types.push_back(kText);
    for (const auto& [n_h, n_w] : {std::pair<uint32_t, uint32_t>{1u, 1u}, {2u, 4u}}) {
        StageImage im;
        im.start   = uint32_t(st.token_types.size());
        im.n_vit_h = n_h;
        im.n_vit_w = n_w;
        im.patches.resize(size_t(n_h) * n_w * kStagePatchElems);
        for (size_t i = 0u; i < im.patches.size(); ++i) im.patches[i] = uint16_t((uint32_t(i) * 40503u + seed) >> 3);
        seed += 977u;
        st.token_types.push_back(kImageStart);
        for (uint32_t r = 0u; r < llm_side(n_h); ++r) {
            st.token_types.insert(st.token_types.end(), llm_side(n_w), kImage);
            st.token_types.push_back(kImageNewLine);
        }
        st.token_types.push_back(kImageEnd);
        st.token_types.push_back(kText);
        st.images.push_back(std::move(im));
    }
    return st;
}

void test_stage_bytes_match_rust() {
    // Printed by server/src/dsv41_vision.rs::stage_bytes (copied verbatim into a scratch program) for golden_stage().
    const uint8_t head[40] = {0x44, 0x53, 0x56, 0x34, 0x31, 0x56, 0x4C, 0x31, 0x0C, 0x00, 0x00, 0x00, 0x02, 0x00,
                              0x00, 0x00, 0xFF, 0x00, 0x01, 0x02, 0x03, 0xFF, 0x00, 0x01, 0x01, 0x02, 0x03, 0xFF,
                              0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00};
    const uint8_t tail[8]  = {0xB2, 0x17, 0x79, 0x2B, 0x40, 0x3F, 0x07, 0x53};
    const Stage                st    = golden_stage();
    const std::vector<uint8_t> bytes = stage_bytes(st);
    CHECK(bytes.size() == 10636u, "the Rust blob is 10,636 bytes");
    CHECK(std::memcmp(bytes.data(), head, sizeof(head)) == 0, "magic, counts, types and the first image header");
    CHECK(std::memcmp(bytes.data() + bytes.size() - sizeof(tail), tail, sizeof(tail)) == 0, "last patch values");
    CHECK(fnv1a64(bytes) == 0xE759B5E4E6379908ULL, "every byte equals the Rust blob (FNV-1a 64)");

    Stage       parsed;
    std::string err;
    CHECK(parse_stage_bytes(bytes.data(), bytes.size(), &parsed, &err), err.c_str());
    CHECK(parsed == st, "parse gives back the tokens types, starts, grids and patches");
    CHECK(stage_bytes(parsed) == bytes, "parse then write is byte for byte the input");
    CHECK(check_stage_layout(parsed, &err), err.c_str());
    CHECK(span_tokens(st.images[0]) == 4u && span_tokens(st.images[1]) == 5u, "spans of 1 x 1 and 2 x 4 patches");
}

void test_stage_file_round_trip(const std::string& dir) {
    const Stage                st    = golden_stage();
    const std::vector<uint8_t> bytes = stage_bytes(st);
    const std::string          path  = dir + "/golden.stage";
    write_bytes(path, bytes.data(), bytes.size());
    Stage       parsed;
    std::string err;
    CHECK(parse_stage_file(path, &parsed, &err), err.c_str());
    CHECK(parsed == st, "the file parses to the stage that wrote it");
    CHECK(!parse_stage_file(dir + "/missing.stage", &parsed, &err) && has(err, "cannot read the stage file"),
          "a missing file is named");
}

void test_stage_refuses_damage() {
    const std::vector<uint8_t> good = stage_bytes(golden_stage());
    Stage                      st;
    std::string                err;
    for (size_t cut = 0u; cut < good.size(); cut += 53u) {
        CHECK(!parse_stage_bytes(good.data(), cut, &st, &err), "every truncated file is refused");
    }
    std::vector<uint8_t> bad = good;
    bad[0]                   = 'X';
    CHECK(!parse_stage_bytes(bad.data(), bad.size(), &st, &err) && has(err, "DSV41VL1"), "wrong magic");
    bad = good;
    bad.push_back(0u);
    CHECK(!parse_stage_bytes(bad.data(), bad.size(), &st, &err) && has(err, "after its last image"), "trailing bytes");
    bad     = good;
    bad[17] = 4u;
    CHECK(!parse_stage_bytes(bad.data(), bad.size(), &st, &err) && has(err, "has type 4"), "a type above 3");
    bad     = good;
    bad[12] = 13u;
    CHECK(!parse_stage_bytes(bad.data(), bad.size(), &st, &err) && has(err, "13 images for 12 tokens"), "image count");
    bad     = good;
    bad[32] = 0u;
    CHECK(!parse_stage_bytes(bad.data(), bad.size(), &st, &err) && has(err, "grid of 0 x 1"), "an empty grid");
    // 200 tokens of text and a claim of 200 images with no byte behind it: refused before any image is sized.
    std::vector<uint8_t> hollow(std::begin(kStageMagic), std::end(kStageMagic));
    hollow.insert(hollow.end(), {200u, 0u, 0u, 0u, 200u, 0u, 0u, 0u});
    hollow.insert(hollow.end(), 200u, 0xFFu);
    CHECK(!parse_stage_bytes(hollow.data(), hollow.size(), &st, &err) && has(err, "200 images but only 0 bytes"),
          "an image count the file cannot hold");
}

void test_stage_layout_refusals() {
    std::string err;
    Stage       st = golden_stage();
    st.token_types[8] = kImageNewLine;  // image 1 row: IMAGE IMAGE NEWLINE, the second IMAGE broken
    CHECK(!check_stage_layout(st, &err) && has(err, "span position 8"), "a span that does not match its grid");
    st                = golden_stage();
    st.token_types[5] = kImage;
    CHECK(!check_stage_layout(st, &err) && has(err, "outside every image span"), "an image type between spans");
    st                 = golden_stage();
    st.token_types[11] = kImageEnd;
    CHECK(!check_stage_layout(st, &err) && has(err, "position 11"), "an image type after the last span");
    st                 = golden_stage();
    st.images[1].start = 3u;
    CHECK(!check_stage_layout(st, &err) && has(err, "does not fit after position 5"), "overlapping spans");
    st                   = golden_stage();
    st.images[1].n_vit_w = 10u;  // 4 LLM columns: the span would end at 13 in a 12 token prompt
    CHECK(!check_stage_layout(st, &err) && has(err, "12 token prompt"), "a span past the prompt end");
}

void test_stage_path_from_request() {
    std::string path, err;
    const char* with = R"({"cmd":"generate","id":7,"prompt_ids":[1,129264,2],"stop":["}"],)"
                       R"("vision_stage":"/mnt/s/stage_7.bin","token_types":[-1,0,-1]})";
    CHECK(stage_path_from_request(with, &path, &err) && path == "/mnt/s/stage_7.bin", "the top level key");
    CHECK(stage_path_from_request(R"({"id":1, "vision_stage" : "/a b/c.bin" })", &path, &err) && path == "/a b/c.bin",
          "blanks around the colon");
    CHECK(stage_path_from_request(R"({"cmd":"generate","prompt_ids":[1,2]})", &path, &err) && path.empty(),
          "a text request has no stage file");
    const char* quoted = R"({"stop":["\"vision_stage\":\"/etc/passwd\""],"prompt_ids":[1]})";
    CHECK(stage_path_from_request(quoted, &path, &err) && path.empty(), "text inside a stop string names no file");
    const char* nested = R"({"levers":{"vision_stage":"/x"},"patch":"vision_stage","prompt_ids":[1]})";
    CHECK(stage_path_from_request(nested, &path, &err) && path.empty(), "a nested key or a value of that name");
    CHECK(!stage_path_from_request(R"({"vision_stage":17})", &path, &err) && has(err, "not a string"), "a number");
    CHECK(!stage_path_from_request(R"({"vision_stage":"C:\\stage.bin"})", &path, &err) && has(err, "plain path"),
          "a path with escapes");
    CHECK(!stage_path_from_request(R"({"vision_stage":""})", &path, &err) && has(err, "plain path"), "an empty path");
    const char* torn = R"({"vision_stage":"/mnt/s)";
    CHECK(!stage_path_from_request(torn, &path, &err) && has(err, "inside a string"), "a torn line");
}

// ======================= 2. vit.cfg and the geometry =======================
void test_config() {
    Config      c;
    std::string err;
    CHECK(parse_config(kFullCfg, &c, &err), err.c_str());
    CHECK(c.layers == 32u && c.dim == 1024u && c.heads == 16u && c.inter == 2816u && c.lm_dim == 5120u, "1214 sizes");
    CHECK(c.head_dim() == 64u && c.patch_in() == 588u && c.proj_in() == 9216u && c.merge == 3u, "derived sizes");
    CHECK(c.rope_theta == 10000.0f && c.eps == 1e-6f, "rope_theta and eps");
    CHECK(parse_config(std::string(kFullCfg) + "order=raster\r\nproj=unfold\nhead_pad=256\n# note\n", &c, &err),
          "the shared plan's keys with this tower's values are fine");
    const std::string full = kFullCfg;
    CHECK(!parse_config(full + "depth=3\n", &c, &err) && has(err, "unknown key 'depth'"), "unknown key");
    CHECK(!parse_config(full + "norm=layer\n", &c, &err) && has(err, "norm=rms"), "LayerNorm tower");
    CHECK(!parse_config(full + "mlp=gelu\n", &c, &err) && has(err, "mlp=swiglu"), "GELU tower");
    CHECK(!parse_config(full + "heads=7\n", &c, &err) && has(err, "head size"), "heads not dividing dim");
    CHECK(!parse_config(full + "dim=abc\n", &c, &err) && has(err, "dim=abc"), "a size that is no number");
    CHECK(!parse_config("layers=2\ndim=64\nheads=4\n", &c, &err) && has(err, "needs inter"), "missing sizes");
    CHECK(!parse_config(full + "patch=65537\n", &c, &err) && has(err, "patch=65537"), "a patch beyond the size limit");
    CHECK(!parse_config(full + "merge=4096\n", &c, &err) && has(err, "merge=4096"), "a merge beyond the size limit");
}

void test_rope_table_is_the_checkpoint_formula() {
    const size_t       head_dim = 64u, n_h = 5u, n_w = 7u, half = head_dim / 2u, freqs = half / 2u;
    std::vector<float> cs, sn;
    rope_tables(10000.0f, head_dim, n_h, n_w, &cs, &sn);
    CHECK(cs.size() == n_h * n_w * half && sn.size() == cs.size(), "one row of head_dim / 2 lanes a patch");
    double worst = 0.0;
    for (size_t i = 0u; i < cs.size(); ++i) {
        const size_t token = i / half, lane = i % half;
        const double pos   = lane < freqs ? double(token / n_w) : double(token % n_w);
        const double angle = pos / std::pow(10000.0, double(2u * (lane % freqs)) / double(half));
        worst = std::max(worst, std::fabs(double(cs[i]) - std::cos(angle)));
        worst = std::max(worst, std::fabs(double(sn[i]) - std::sin(angle)));
    }
    CHECK(worst < 2e-6, "lanes [0, 16) turn by the row, [16, 32) by the column, f_i = 10000^(-2i / 32)");
    CHECK(cs[half] == 1.0f && sn[half + freqs] == std::sin(1.0f), "patch (0, 1): row lanes still, column lanes turn");
}

void test_unfold_is_pad_then_unfold() {
    Config      c;
    std::string err;
    CHECK(parse_config(kMiniCfg, &c, &err), err.c_str());
    const size_t n_h = 4u, n_w = 5u, d = c.dim, mm = size_t(c.merge) * c.merge;
    Vec          feat(n_h * n_w * d);
    for (size_t i = 0u; i < feat.size(); ++i) feat[i] = double(i + 1u);
    const Vec    want    = ref_unfold(c, feat, n_h, n_w);
    const size_t windows = want.size() / (d * mm);
    CHECK(windows == 4u, "4 x 5 patches merge to 2 x 2");
    size_t wrong = 0u, padded = 0u;
    for (size_t i = 0u; i < want.size(); ++i) {
        const size_t  e   = i % (d * mm);
        const int64_t src = unfold_source(c.merge, n_h, n_w, i / (d * mm), e % mm);
        padded += src < 0 ? 1u : 0u;
        wrong += (src < 0 ? 0.0 : feat[size_t(src) * d + e / mm]) != want[i] ? 1u : 0u;
    }
    CHECK(wrong == 0u, "window rows are channel major (c * 9 + ki * 3 + kj) over the right and bottom padded grid");
    CHECK(padded == (36u - 20u) * d, "the 16 padded patch slots are zeros");
}

#if defined(BANZ_TEST_HAS_VIT_ENGINE)
banz::vit::Config shared_plan_config() {
    banz::vit::Config c;
    c.layers = 32, c.dim = 1024, c.heads = 16, c.inter = 2816, c.patch = 14, c.merge = 3, c.lm_dim = 5120;
    return c;
}

void test_geometry_matches_vit_engine() {
    const banz::vit::Config vc = shared_plan_config();
    const banz::vit::Grid   grid{7, 11};
    std::vector<float>      cos64, sin64, cs, sn;
    banz::vit::rope_tables(vc, grid, cos64, sin64);
    rope_tables(vc.rope_theta, size_t(vc.head_dim()), 7u, 11u, &cs, &sn);
    size_t differ = 0u;
    for (size_t i = 0u; i < cs.size(); ++i) {
        differ += cs[i] != cos64[i / 32u * 64u + i % 32u] || sn[i] != sin64[i / 32u * 64u + i % 32u] ? 1u : 0u;
    }
    CHECK(differ == 0u, "the rope lanes are bit for bit vit_engine.hpp's");
    const std::vector<int32_t> idx = banz::vit::unfold_index(vc, grid);
    CHECK(idx.size() == size_t(banz::vit::merged_rows(vc, grid)) * 9u, "3 x 4 windows of 9 slots");
    for (size_t i = 0u; i < idx.size(); ++i) {
        CHECK(unfold_source(3u, 7u, 11u, i / 9u, i % 9u) == int64_t(idx[i]), "the window sources are vit_engine.hpp's");
    }
}

// vit_engine.hpp feeds proj1 row concat windows through permuted columns; this tower feeds channel major windows
// through the columns as shipped. Both must read every weight against the same feature.
void test_window_order_matches_vit_engine() {
    banz::vit::Config vc = shared_plan_config();
    vc.dim = 128, vc.heads = 2, vc.lm_dim = 4;
    const size_t       in = size_t(vc.proj_in()), d = size_t(vc.dim);
    std::vector<float> w(size_t(vc.lm_dim) * in), permuted(w.size());
    for (size_t i = 0u; i < w.size(); ++i) w[i] = float(i);
    banz::vit::permute_unfold_columns(vc, w.data(), permuted.data());
    size_t wrong = 0u;
    for (size_t i = 0u; i < w.size(); ++i) {
        const size_t o = i / in, ch = i % in / 9u, slot = i % 9u;
        wrong += permuted[o * in + slot * d + ch] != w[o * in + ch * 9u + slot] ? 1u : 0u;
    }
    CHECK(wrong == 0u, "column c * 9 + slot as shipped is the plan's column slot * dim + c");
}
#endif

// ======================= 3. the kernels =======================
void check_kernels(const detail::Kernels& kz) {
    SplitMix64         rng(11u);
    std::vector<float> x(4u * 100u), w(4u * 100u), probs(100u);
    for (float& v : x) v = rng.signed_unit();
    for (float& v : w) v = rng.signed_unit();
    for (const size_t len : {1u, 15u, 16u, 17u, 33u, 100u}) {
        float sums[16];
        kz.dot4x4(detail::DotArgs{{&x[0], &x[100], &x[200], &x[300]}, w.data(), 100u, len}, sums);
        for (size_t at = 0u; at < 16u; ++at) {
            double want = 0.0;
            for (size_t k = 0u; k < len; ++k) want += double(x[at / 4u * 100u + k]) * double(w[at % 4u * 100u + k]);
            CHECK(std::fabs(double(sums[at]) - want) < 1e-4, "dot4x4 over whole and partial vectors");
        }
        std::copy(x.begin(), x.begin() + std::ptrdiff_t(len), probs.begin());
        kz.softmax(probs.data(), len);
        double total = 0.0, top = -1e30, denom = 0.0;
        for (size_t k = 0u; k < len; ++k) top = std::max(top, double(x[k]));
        for (size_t k = 0u; k < len; ++k) denom += std::exp(double(x[k]) - top);
        for (size_t k = 0u; k < len; ++k) {
            total += double(probs[k]);
            CHECK(std::fabs(double(probs[k]) - std::exp(double(x[k]) - top) / denom) < 1e-6, "softmax values");
        }
        CHECK(std::fabs(total - 1.0) < 1e-5, "softmax sums to 1");
    }
}

void check_exp_and_widen(const detail::Kernels& kz) {
    std::vector<float> v(401u), e(401u);
    for (size_t i = 0u; i < v.size(); ++i) v[i] = e[i] = -80.0f + 0.4f * float(i);
    kz.exp(e.data(), e.size());
    for (size_t i = 0u; i < v.size(); ++i) {
        CHECK(std::fabs(double(e[i]) / std::exp(double(v[i])) - 1.0) < 2e-6, "exp within 2e-6 of libm over [-80, 80]");
    }
    float edge[4] = {-1000.0f, 1000.0f, 0.0f, std::nanf("")};
    kz.exp(edge, 4u);
    CHECK(edge[0] >= 0.0f && edge[0] < 1e-37f, "exp far below the range stays next to 0");
    CHECK(std::isfinite(edge[1]) && edge[1] > 1e38f, "exp far above the range stays finite");
    CHECK(edge[2] == 1.0f && std::isnan(edge[3]), "exp(0) is 1 and a NaN stays a NaN");
    std::vector<uint16_t> half(37u);
    std::vector<float>    wide(37u);
    for (size_t i = 0u; i < half.size(); ++i) half[i] = f32_to_bf16(float(i) * 0.37f - 5.0f);
    kz.widen(half.data(), wide.data(), half.size());
    for (size_t i = 0u; i < half.size(); ++i) CHECK(wide[i] == bf16_to_f32(half[i]), "BF16 widens exactly");
}

// A peaked row: weights far under the largest come out as exact zeros, never as subnormals.
void check_softmax_floor(const detail::Kernels& kz) {
    std::vector<float> row(40u);
    for (size_t i = 0u; i < row.size(); ++i) row[i] = -3.0f * float(i);  // 0 down to -117
    kz.softmax(row.data(), row.size());
    double total = 0.0;
    for (size_t i = 0u; i < row.size(); ++i) {
        total += double(row[i]);
        CHECK(std::fpclassify(row[i]) == FP_NORMAL || row[i] == 0.0f, "no subnormal weight");
        CHECK((row[i] == 0.0f) == (i > 23u), "weights under e^-70 of the largest are exact zeros");
        CHECK(i > 23u || std::fabs(double(row[i]) / (std::exp(-3.0 * double(i)) * (1.0 - std::exp(-3.0))) - 1.0) < 1e-5,
              "the kept weights are the softmax");
    }
    CHECK(std::fabs(total - 1.0) < 1e-6, "the row still sums to 1");
}

void check_axpy(const detail::Kernels& kz) {
    SplitMix64         rng(5u);
    std::vector<float> out(8u * 16u, 0.5f), a(8u * 9u), b(9u * 20u);
    for (float& v : a) v = rng.signed_unit();
    for (float& v : b) v = rng.signed_unit();
    detail::AxpyArgs g{};
    for (size_t i = 0u; i < 8u; ++i) {
        g.out[i] = out.data() + i * 16u;
        g.a[i]   = a.data() + i * 9u;
    }
    g.b = b.data(), g.b_stride = 20u, g.len = 9u;
    kz.axpy8(g);
    for (size_t i = 0u; i < out.size(); ++i) {
        double want = 0.5;
        for (size_t n = 0u; n < 9u; ++n) want += double(a[i / 16u * 9u + n]) * double(b[n * 20u + i % 16u]);
        CHECK(std::fabs(double(out[i]) - want) < 1e-5, "axpy8 adds a . b to each of the eight rows");
    }
}

void test_kernels() {
    for (const bool simd : {true, false}) {
        const detail::Kernels kz = detail::pick_kernels(simd);
        check_kernels(kz);
        check_exp_and_widen(kz);
        check_softmax_floor(kz);
        check_axpy(kz);
    }
    CHECK(std::string(detail::pick_kernels(false).name) == "portable", "simd off picks the portable kernels");
    const std::string best = detail::pick_kernels(true).name;
    std::printf("      kernels on this host: %s\n", best.c_str());
    if (best == "portable") std::printf("SKIP: AVX-512 kernels (none on this host or build, every run is portable)\n");
    CHECK(f32_to_bf16(1.0f) == 0x3F80u && f32_to_bf16(1.00390625f) == 0x3F80u && f32_to_bf16(1.01171875f) == 0x3F82u,
          "BF16 rounds to nearest, ties to even");
    CHECK(!bf16_finite(f32_to_bf16(std::nanf(""))) && !bf16_finite(0x7F80u) && bf16_finite(0x7F7Fu), "non finite BF16");
}

// ======================= 4. the tower against the FP64 reference =======================
struct Grid {
    uint32_t h, w;
};

void check_tower_on(const Pack& pack, Dsv41VisionTower& tower, Grid g, const char* label) {
    const std::vector<uint16_t> patches = random_patches(size_t(g.h) * g.w, 1000u + g.h * 100u + g.w);
    const Vec                   ref     = ref_forward(pack, patches, g.h, g.w);
    std::string                 err;
    std::vector<float>          wide;
    CHECK(tower.forward_f32(patches.data(), g.h, g.w, &wide, &err), err.c_str());
    const Match fp32 = compare(wide, ref);
    const auto  rows = tower.encode_image(patches.data(), g.h, g.w, &err);
    CHECK(rows != nullptr, err.c_str());
    const Match bf16 = compare(widen(*rows), ref);
    std::printf("      %s %s %2ux%-2u -> %3zu rows: fp32 cos %.10f maxdiff %.2e of %.2f | bf16 cos %.8f\n", label,
                tower.kernel_name().c_str(), g.h, g.w, rows->size() / pack.cfg.lm_dim, fp32.cosine, fp32.max_abs,
                fp32.ref_absmax, bf16.cosine);
    CHECK(rows->size() == size_t(llm_side(g.h)) * llm_side(g.w) * pack.cfg.lm_dim, "ceil(h / 3) * ceil(w / 3) rows");
    CHECK(std::all_of(rows->begin(), rows->end(), bf16_finite), "no NaN or Inf in the rows");
    CHECK(fp32.within(0.9999999, 2e-4), "the FP32 rows hold the FP64 reference");
    CHECK(bf16.within(0.99999, 4e-3), "the BF16 rows hold the FP64 reference at cosine >= 0.99999");
}

void check_tower(const std::string& dir, const char* cfg_text, const char* label) {
    const Pack pack = make_pack(cfg_text, 42u);
    write_pack(dir, pack);
    for (const bool simd : {true, false}) {
        Dsv41VisionTower tower;
        std::string      err;
        CHECK(tower.init(dir, options(4u, simd), &err), err.c_str());
        CHECK(tower.ready() && tower.threads() == 4u && tower.weight_bytes() == pack.blob.size() * 2u, "loaded");
        // 1 patch; exact and ragged merges; 77 and 144 patches span two and three key blocks and query tasks.
        for (const Grid g : {Grid{1u, 1u}, Grid{3u, 6u}, Grid{4u, 5u}, Grid{7u, 11u}, Grid{9u, 16u}}) {
            check_tower_on(pack, tower, g, label);
        }
    }
}

void test_mini_tower_matches_fp64(const std::string& dir) { check_tower(dir + "/mini", kMiniCfg, "mini"); }
void test_odd_sizes_match_fp64(const std::string& dir) { check_tower(dir + "/odd", kOddCfg, "odd "); }

void test_thread_counts_agree(const std::string& dir) {
    write_pack(dir + "/threads", make_pack(kMiniCfg, 7u));
    const std::vector<uint16_t>     patches = random_patches(9u * 16u, 3u);
    std::vector<std::vector<float>> runs;
    for (const size_t threads : {1u, 2u, 4u, 7u}) {
        Dsv41VisionTower tower;
        std::string      err;
        CHECK(tower.init(dir + "/threads", options(threads, true), &err), err.c_str());
        runs.emplace_back();
        for (int repeat = 0; repeat < 3; ++repeat) {
            std::vector<float> rows;
            CHECK(tower.forward_f32(patches.data(), 9u, 16u, &rows, &err), err.c_str());
            CHECK(runs.back().empty() || rows == runs.back(), "a repeat run is bit for bit the first");
            runs.back() = std::move(rows);
        }
    }
    for (const std::vector<float>& rows : runs) CHECK(rows == runs.front(), "1, 2, 4 and 7 threads give the same bits");
}

// ======================= 5. splice, mask and cache =======================
// text text [image A: 4 x 5 patches, 2 x 2 rows] text [image B: 3 x 6 patches, 1 x 2 rows] text
Stage two_image_stage(uint64_t seed_a, uint64_t seed_b) {
    Stage st;
    st.token_types = {kText, kText, kImageStart, kImage, kImage, kImageNewLine, kImage, kImage, kImageNewLine,
                      kImageEnd, kText, kImageStart, kImage, kImage, kImageNewLine, kImageEnd, kText};
    st.images.push_back(StageImage{2u, 4u, 5u, random_patches(20u, seed_a)});
    st.images.push_back(StageImage{11u, 3u, 6u, random_patches(18u, seed_b)});
    return st;
}

bool row_is(const OverrideRows& ov, size_t i, const uint16_t* want) {
    return std::memcmp(ov.row(i), want, ov.lm_dim * sizeof(uint16_t)) == 0;
}

void test_span_splice_and_mask(const std::string& dir) {
    const Pack pack = make_pack(kMiniCfg, 99u);
    write_pack(dir + "/splice", pack);
    const Stage                st    = two_image_stage(21u, 22u);
    const std::vector<uint8_t> bytes = stage_bytes(st);
    write_bytes(dir + "/splice/request.stage", bytes.data(), bytes.size());
    Dsv41VisionTower    tower;
    OverrideRows        ov;
    std::vector<int8_t> types;
    std::string         err;
    CHECK(tower.init(dir + "/splice", options(4u, true), &err), err.c_str());
    CHECK(tower.encode_stage_file(dir + "/splice/request.stage", &ov, &types, &err), err.c_str());
    CHECK(types == st.token_types && ov.n_tokens == 17u && ov.lm_dim == 96u, "types and sizes come back");
    CHECK(ov.positions == std::vector<uint32_t>({2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 11u, 12u, 13u, 14u, 15u}),
          "one row for every image span position, none for text");
    CHECK(ov.runs.size() == 2u && ov.runs[0].pos == 2u && ov.runs[0].count == 8u && ov.runs[0].row == 0u &&
              ov.runs[1].pos == 11u && ov.runs[1].count == 5u && ov.runs[1].row == 8u, "one run an image");
    const auto a = tower.encode_image(st.images[0].patches.data(), 4u, 5u, &err);
    const auto b = tower.encode_image(st.images[1].patches.data(), 3u, 6u, &err);
    CHECK(a != nullptr && b != nullptr && a->size() == 4u * 96u && b->size() == 2u * 96u, err.c_str());
    const uint16_t* start = pack.ref("img.start").data;
    const uint16_t* line  = pack.ref("img.newline").data;
    const uint16_t* end   = pack.ref("img.end").data;
    CHECK(row_is(ov, 0u, start) && row_is(ov, 7u, end), "image A opens with START and closes with END");
    CHECK(row_is(ov, 8u, start) && row_is(ov, 12u, end), "image B opens with START and closes with END");
    CHECK(row_is(ov, 3u, line) && row_is(ov, 6u, line) && row_is(ov, 11u, line), "a NEWLINE closes every LLM row");
    CHECK(row_is(ov, 1u, a->data()) && row_is(ov, 2u, a->data() + 96u) && row_is(ov, 4u, a->data() + 192u) &&
              row_is(ov, 5u, a->data() + 288u), "image A rows in raster order");
    CHECK(row_is(ov, 9u, b->data()) && row_is(ov, 10u, b->data() + 96u), "image B rows");
    const Match held = compare(widen(*a), ref_forward(pack, st.images[0].patches, 4u, 5u));
    CHECK(held.within(0.99999, 4e-3), "the spliced image rows are the reference's");
    for (uint32_t p = 0u; p < 17u; ++p) {
        const bool image = st.token_types[p] != kText;
        CHECK(ov.image_mask[p] == (image ? 1u : 0u), "the mask is every position that is not text");
        CHECK((ov.find(p) != nullptr) == image, "find gives a row on image positions only");
    }
    CHECK(ov.find(13u) == ov.row(10u) && ov.find(17u) == nullptr, "find by position");
}

// Walks the 17 token prompt in chunks and counts the rows for_chunk hands out at the position find gives them.
size_t rows_handed_out(const OverrideRows& ov, uint32_t chunk) {
    size_t seen = 0u;
    for (uint32_t p0 = 0u; p0 < 17u; p0 += chunk) {
        ov.for_chunk(p0, chunk, [&](uint32_t chunk_row, const uint16_t* src, uint32_t rows) {
            for (uint32_t r = 0u; r < rows; ++r) seen += ov.find(p0 + chunk_row + r) == src + size_t(r) * 96u ? 1u : 0u;
        });
    }
    return seen;
}

void test_chunk_helpers(const std::string& dir) {
    write_pack(dir + "/chunks", make_pack(kMiniCfg, 99u));
    Dsv41VisionTower tower;
    OverrideRows     ov;
    std::string      err;
    CHECK(tower.init(dir + "/chunks", options(2u, true), &err), err.c_str());
    CHECK(tower.encode_stage(two_image_stage(21u, 22u), &ov, &err), err.c_str());
    for (const uint32_t chunk : {1u, 4u, 5u, 17u, 64u}) {
        CHECK(rows_handed_out(ov, chunk) == 13u, "chunks of any size hand out every span row once, at its position");
    }
    CHECK(ov.is_image(8u, 6u) == std::vector<int32_t>({1, 1, 0, 1, 1, 1}), "step.is_image of a chunk");
    CHECK(ov.is_image(15u, 4u) == std::vector<int32_t>({1, 0, 0, 0}), "rows past the prompt are text");
    const std::vector<uint16_t> payload = hc_payload(ov.row(1u), 2u, 96u, 4u);
    CHECK(payload.size() == 2u * 4u * 96u, "[rows][hc_mult][lm_dim]");
    for (size_t i = 0u; i < payload.size(); ++i) {
        CHECK(payload[i] == ov.row(1u + i / (4u * 96u))[i % 96u], "each row repeats into the 4 embedding copies");
    }
}

void test_digest_cache(const std::string& dir) {
    write_pack(dir + "/cache", make_pack(kMiniCfg, 5u));
    Dsv41VisionTower tower;
    OverrideRows     first, again, twice;
    std::string      err;
    CHECK(tower.init(dir + "/cache", options(4u, true), &err), err.c_str());
    CHECK(tower.encode_stage(two_image_stage(1u, 2u), &first, &err), err.c_str());
    CHECK(first.cache_hits == 0u && tower.stats().forwards == 2u, "two tower runs");
    CHECK(tower.stats().cache_entries == 2u, "both images are held");
    CHECK(tower.encode_stage(two_image_stage(1u, 2u), &again, &err), err.c_str());
    CHECK(again.cache_hits == 2u && tower.stats().forwards == 2u, "the repeat prompt runs no tower");
    CHECK(again.rows == first.rows && again.positions == first.positions, "and gets the same rows");
    CHECK(tower.encode_stage(two_image_stage(1u, 3u), &twice, &err), err.c_str());
    CHECK(twice.cache_hits == 1u && tower.stats().forwards == 3u, "a new second image runs once, the first is served");
    Stage same = two_image_stage(8u, 9u);
    same.images[1] = StageImage{11u, 3u, 6u, same.images[0].patches};  // the 4 x 5 patches as a 3 x 6 image: 20 != 18
    same.images[1].patches.resize(18u * kStagePatchElems);
    CHECK(tower.encode_stage(same, &twice, &err), err.c_str());
    CHECK(twice.cache_hits == 0u && tower.stats().forwards == 5u, "other grids and other pixels are other images");
    CHECK(tower.stats().images == 8u && tower.stats().cache_hits == 3u, "8 images asked, 3 served from the cache");
}

// Every span position carries token 129264, so only match_ids can tell two prompts with different images apart.
void test_match_ids_tell_images_apart(const std::string& dir) {
    write_pack(dir + "/match", make_pack(kMiniCfg, 5u));
    Dsv41VisionTower tower;
    OverrideRows     first, same, other;
    std::string      err;
    CHECK(tower.init(dir + "/match", options(2u, true), &err), err.c_str());
    CHECK(tower.encode_stage(two_image_stage(1u, 2u), &first, &err), err.c_str());
    CHECK(tower.encode_stage(two_image_stage(1u, 2u), &same, &err), err.c_str());
    CHECK(tower.encode_stage(two_image_stage(1u, 3u), &other, &err), err.c_str());
    std::vector<int32_t> prompt(17u, kImageTokenId);
    for (const size_t text : {0u, 1u, 10u, 16u}) prompt[text] = 100 + int32_t(text);
    const std::vector<int32_t> a = first.match_ids(prompt), b = same.match_ids(prompt), c = other.match_ids(prompt);
    CHECK(a == b, "the same tokens and images give the same ids");
    for (size_t p = 0u; p < prompt.size(); ++p) {
        const bool image = first.image_mask[p] != 0u;
        CHECK(image ? a[p] < 0 : a[p] == prompt[p], "text keeps its id, a span position gets a negative one");
        CHECK((a[p] == c[p]) == (p < 11u || p == 16u), "the prompts differ at every position of the second image only");
    }
    CHECK(a[3] != a[4] && a[3] != a[6], "positions of one span differ from each other");
}

void test_cache_evicts_least_recent(const std::string& dir) {
    write_pack(dir + "/lru", make_pack(kMiniCfg, 5u));
    const size_t     one = 4u * 96u * sizeof(uint16_t);  // rows of one 4 x 5 patch image
    Dsv41VisionTower tower;
    std::string      err;
    CHECK(tower.init(dir + "/lru", options(2u, true, 2u * one), &err), err.c_str());
    const std::vector<uint16_t> a = random_patches(20u, 1u), b = random_patches(20u, 2u), c = random_patches(20u, 3u);
    const auto run = [&](Dsv41VisionTower& t, const std::vector<uint16_t>& img) {
        return t.encode_image(img.data(), 4u, 5u, &err) != nullptr;
    };
    CHECK(run(tower, a) && run(tower, b) && run(tower, a), err.c_str());
    CHECK(tower.stats().forwards == 2u, "A and B fit, A is served");
    CHECK(run(tower, c) && tower.stats().forwards == 3u, "C runs");
    CHECK(tower.stats().cache_bytes == 2u * one, "and pushes out B, the oldest use");
    CHECK(run(tower, a) && tower.stats().forwards == 3u, "A is still held");
    CHECK(run(tower, b) && tower.stats().forwards == 4u, "B runs again");
    Dsv41VisionTower none;
    CHECK(none.init(dir + "/lru", options(2u, true, 0u), &err), err.c_str());
    CHECK(run(none, a) && run(none, a), err.c_str());
    CHECK(none.stats().forwards == 2u && none.stats().cache_entries == 0u, "a zero budget caches nothing and serves");
}

// ======================= refusals =======================
void test_init_refusals(const std::string& dir) {
    const Pack       pack = make_pack(kMiniCfg, 5u);
    Dsv41VisionTower tower;
    std::string      err;
    const std::string bad = dir + "/bad";
    const auto        refused = [&](size_t threads) { return !tower.init(bad, options(threads, true), &err); };
    CHECK(!tower.init(dir + "/nowhere", options(2u, true), &err) && has(err, "vit.cfg"), "a folder with no vit.cfg");
    CHECK(!tower.ready(), "a failed init leaves no tower");
    write_pack(bad, pack);
    CHECK(refused(0u) && has(err, "threads must be 1 to 64"), "0 threads");
    write_bytes(bad + "/weights.bf16", pack.blob.data(), pack.blob.size());  // half the file
    CHECK(refused(2u) && has(err, "inside") && has(err, "weights.bf16"), "a cut weights file");
    write_pack(bad, pack);
    const std::string wide = std::string(kMiniCfg) + "inter=160\n";
    write_bytes(bad + "/vit.cfg", wide.data(), wide.size());
    CHECK(refused(2u) && has(err, "fc1.w") && has(err, "[320, 64]"), "a shape vit.cfg does not imply");
    write_pack(bad, pack);
    const std::string lacking = "patch.w\t0\t37632\t64,588\n";
    write_bytes(bad + "/manifest.tsv", lacking.data(), lacking.size());
    CHECK(refused(2u) && has(err, "manifest.tsv lacks patch.b"), "a missing tensor");
    const std::string torn = "patch.w\t0\t37632\t64,587\n";
    write_bytes(bad + "/manifest.tsv", torn.data(), torn.size());
    CHECK(refused(2u) && has(err, "line 1"), "a shape that does not multiply to the count");
}

// A manifest row must never point outside weights.bf16, however its numbers are chosen.
void test_manifest_bounds(const std::string& dir) {
    const Pack        pack = make_pack(kMiniCfg, 5u);
    const std::string bad  = dir + "/bounds";
    Dsv41VisionTower  tower;
    std::string       err;
    write_pack(bad, pack);
    const auto refused_with = [&](const std::string& row) {
        const std::string manifest = manifest_text(pack, "img.start", row);
        write_bytes(bad + "/manifest.tsv", manifest.data(), manifest.size());
        return !tower.init(bad, options(2u, true), &err);
    };
    CHECK(refused_with("img.start\t18446744073709551612\t96\t96\n") && has(err, "img.start"),
          "an offset that wraps past the end of the address space");
    CHECK(refused_with("img.start\t" + std::to_string(pack.blob.size() - 95u) + "\t96\t96\n") && has(err, "img.start"),
          "a tensor whose last value is one past the file");
    CHECK(refused_with("img.start\t" + std::to_string(pack.blob.size()) + "\t96\t96\n"), "an offset at the file end");
    // 9223372036854775856 * 2 is 96 modulo 2^64.
    CHECK(refused_with("img.start\t0\t96\t9223372036854775856,2\n") && has(err, "line"), "a shape product that wraps");
    CHECK(!refused_with(manifest_row(pack.tensors.at("img.start"))), err.c_str());
}

void test_before_init_is_safe() {
    Dsv41VisionTower tower;
    CHECK(!tower.ready() && tower.threads() == 0u && tower.weight_bytes() == 0u && !tower.weights_mapped(),
          "a tower that was never loaded reports nothing");
    CHECK(tower.kernel_name().empty() && tower.config().dim == 0u, "no kernels and an empty config");
    CHECK(tower.stats().forwards == 0u, "no runs");
}

void test_encode_refusals(const std::string& dir) {
    write_pack(dir + "/refuse", make_pack(kMiniCfg, 5u));
    Dsv41VisionTower            tower;
    OverrideRows                ov;
    std::vector<float>          wide;
    std::string                 err;
    const std::vector<uint16_t> patches = random_patches(20u, 1u);
    CHECK(tower.encode_image(patches.data(), 4u, 5u, &err) == nullptr && has(err, "not loaded"), "encode before init");
    CHECK(!tower.encode_stage(two_image_stage(1u, 2u), &ov, &err) && has(err, "not loaded"), "stage before init");
    Dsv41VisionTower::Options opt = options(2u, true);
    opt.max_patches               = 19u;
    CHECK(tower.init(dir + "/refuse", opt, &err), err.c_str());
    CHECK(tower.encode_image(patches.data(), 4u, 5u, &err) == nullptr && has(err, "outside 1 to 19"), "over the limit");
    CHECK(!tower.forward_f32(nullptr, 1u, 1u, &wide, &err), "no patches");
    CHECK(!tower.forward_f32(patches.data(), 0u, 5u, &wide, &err), "an empty grid");
    CHECK(tower.init(dir + "/refuse", options(2u, true), &err), err.c_str());
    Stage st = two_image_stage(1u, 2u);
    st.images[0].patches.pop_back();
    CHECK(!tower.encode_stage(st, &ov, &err) && has(err, "patch values"), "patches that do not fill the grid");
    st                = two_image_stage(1u, 2u);
    st.token_types[3] = kText;
    CHECK(!tower.encode_stage(st, &ov, &err) && has(err, "span position 3"), "types that do not match the grid");
    std::vector<int8_t> types;
    const std::string missing = dir + "/refuse/none.stage";
    CHECK(!tower.encode_stage_file(missing, &ov, &types, &err) && has(err, "cannot read"), "no stage file");
}

// One caller's turn: the image through encode_image and through a one image stage, with the accessors read between.
bool one_caller_round(Dsv41VisionTower& tower, const std::vector<uint16_t>& image, const std::vector<uint16_t>& want) {
    std::string err;
    Stage       st;
    st.token_types = {kImageStart, kImage, kImage, kImageNewLine, kImage, kImage, kImageNewLine, kImageEnd};
    st.images.push_back(StageImage{0u, 4u, 5u, image});
    OverrideRows ov;
    const auto   rows = tower.encode_image(image.data(), 4u, 5u, &err);
    const bool   seen = tower.ready() && tower.threads() == 3u && tower.config().lm_dim == 96u;
    const bool   staged = tower.encode_stage(st, &ov, &err);
    return seen && staged && rows != nullptr && *rows == want && tower.stats().forwards > 0u &&
           std::memcmp(ov.row(1u), want.data(), 96u * sizeof(uint16_t)) == 0;
}

// An image the host has no memory for comes back as a refusal, not as an exception.
void test_out_of_memory_is_a_refusal(const std::string& dir) {
    write_pack(dir + "/huge", make_pack(kMiniCfg, 5u));
    Dsv41VisionTower            tower;
    std::vector<float>          wide;
    std::string                 err;
    const std::vector<uint16_t> patches = random_patches(20u, 1u);
    Dsv41VisionTower::Options   opt     = options(2u, true);
    opt.max_patches                     = size_t(1) << 42;
    CHECK(tower.init(dir + "/huge", opt, &err), err.c_str());
    CHECK(!tower.forward_f32(patches.data(), 1u << 20, 1u << 20, &wide, &err) && has(err, "memory"),
          "a 2^40 patch image asks for more memory than the host has");
    CHECK(tower.forward_f32(patches.data(), 4u, 5u, &wide, &err) && wide.size() == 4u * 96u, "the tower still serves");
}

// The server writes 3 x 14 x 14 values a patch; a pack that reads another patch size cannot take its stage file.
void test_stage_needs_588_value_patches(const std::string& dir) {
    const std::string one_channel = std::string(kMiniCfg) + "channels=1\n";
    write_pack(dir + "/mono", make_pack(one_channel.c_str(), 5u));
    const std::vector<uint8_t> bytes = stage_bytes(two_image_stage(1u, 2u));
    write_bytes(dir + "/mono/request.stage", bytes.data(), bytes.size());
    Dsv41VisionTower    tower;
    OverrideRows        ov;
    std::vector<int8_t> types;
    std::string         err;
    CHECK(tower.init(dir + "/mono", options(2u, true), &err), err.c_str());
    CHECK(!tower.encode_stage_file(dir + "/mono/request.stage", &ov, &types, &err) && has(err, "588"),
          "a 196 value patch tower refuses the server's stage file");
}

// Callers on several threads share one tower: every result is the single thread result.
void test_concurrent_callers(const std::string& dir) {
    write_pack(dir + "/shared", make_pack(kMiniCfg, 5u));
    Dsv41VisionTower tower;
    std::string      err;
    CHECK(tower.init(dir + "/shared", options(3u, true, 0u), &err), err.c_str());  // no cache: every call runs
    std::vector<std::vector<uint16_t>> images, want;
    for (uint64_t seed = 0u; seed < 4u; ++seed) {
        images.push_back(random_patches(20u, 50u + seed));
        want.push_back(*tower.encode_image(images.back().data(), 4u, 5u, &err));
    }
    std::atomic<int>         wrong{0};
    std::vector<std::thread> callers;
    for (size_t id = 0u; id < 4u; ++id) {
        callers.emplace_back([&, id] {
            for (int round = 0; round < 6; ++round) wrong += one_caller_round(tower, images[id], want[id]) ? 0 : 1;
        });
    }
    for (std::thread& t : callers) t.join();
    CHECK(wrong.load() == 0, "four callers at once each get their own image's rows");
    CHECK(tower.stats().forwards == 4u + 4u * 6u * 2u, "every call ran the tower once");
}

void test_options_from_env() {
    const char* names[] = {"BANZ_DSV41_VISION", "BANZ_DSV41_VISION_THREADS", "BANZ_DSV41_VISION_CACHE_MB",
                           "BANZ_DSV41_VISION_MAX_PATCHES", "BANZ_DSV41_VISION_SIMD", "BANZ_DSV41_VISION_CPUS"};
    std::vector<std::string> before;  // what the caller set, put back at the end
    for (const char* name : names) {
        const char* value = std::getenv(name);
        before.emplace_back(value == nullptr ? "" : value);
        set_env(name, "");
    }
    Dsv41VisionTower::Options opt;
    std::string               err;
    CHECK(!enabled(), "BANZ_DSV41_VISION unset is off");
    CHECK(Dsv41VisionTower::Options::from_env(&opt, &err), err.c_str());
    CHECK(opt.threads >= 1u && opt.threads <= 16u && opt.cache_bytes == size_t(1024u) << 20 && opt.simd, "defaults");
    CHECK(opt.max_patches == 16384u && opt.cpus.empty(), "defaults");
    set_env("BANZ_DSV41_VISION", " 1 ");
    set_env("BANZ_DSV41_VISION_THREADS", "3");
    set_env("BANZ_DSV41_VISION_CACHE_MB", "64");
    set_env("BANZ_DSV41_VISION_MAX_PATCHES", "9216");
    set_env("BANZ_DSV41_VISION_SIMD", "0");
    set_env("BANZ_DSV41_VISION_CPUS", "96-98, 120");
    CHECK(enabled(), "BANZ_DSV41_VISION=1 is on");
    CHECK(Dsv41VisionTower::Options::from_env(&opt, &err), err.c_str());
    CHECK(opt.threads == 3u && opt.cache_bytes == size_t(64u) << 20, "threads and cache budget as set");
    CHECK(opt.max_patches == 9216u && !opt.simd, "patch limit and kernels as set");
    CHECK(opt.cpus == std::vector<int>({96, 97, 98, 120}), "the core list");
    set_env("BANZ_DSV41_VISION", "0");
    set_env("BANZ_DSV41_VISION_CPUS", "98-96");
    CHECK(!enabled() && !Dsv41VisionTower::Options::from_env(&opt, &err) && has(err, "core list"), "a bad core list");
    set_env("BANZ_DSV41_VISION_CPUS", "1500");
    CHECK(!Dsv41VisionTower::Options::from_env(&opt, &err) && has(err, "core list"), "a core the mask cannot hold");
    set_env("BANZ_DSV41_VISION_CPUS", "");
    set_env("BANZ_DSV41_VISION_CACHE_MB", "99999999999999");
    CHECK(Dsv41VisionTower::Options::from_env(&opt, &err) && opt.cache_bytes == size_t(1) << 40,
          "a cache budget beyond 1 TiB is held to 1 TiB, never wrapped");
    set_env("BANZ_DSV41_VISION_THREADS", "many");
    CHECK(!Dsv41VisionTower::Options::from_env(&opt, &err) && has(err, "THREADS=many"), "a bad count");
    for (size_t i = 0u; i < before.size(); ++i) set_env(names[i], before[i].c_str());
}

// ======================= a pack of the 1214's sizes (on request) =======================
bool load_pack(const std::string& dir, Pack* p) {
    std::string manifest, err;
    if (!detail::read_file(dir + "/vit.cfg", &p->cfg_text) || !parse_config(p->cfg_text, &p->cfg, &err)) return false;
    if (!detail::read_file(dir + "/manifest.tsv", &manifest)) return false;
    for (const std::string& line : detail::split(manifest, '\n')) {
        const std::vector<std::string> f = detail::split(detail::trimmed(line), '\t');
        if (f.size() != 4u) continue;
        TensorSpec t{f[0], {}, size_t(std::stoull(f[1]))};
        for (const std::string& d : detail::split(f[3], ',')) t.shape.push_back(size_t(std::stoull(d)));
        p->tensors[t.name] = std::move(t);
    }
    std::ifstream f(dir + "/weights.bf16", std::ios::binary | std::ios::ate);
    if (!f) return false;
    p->blob.resize(size_t(f.tellg()) / 2u);
    f.seekg(0);
    return bool(f.read(reinterpret_cast<char*>(p->blob.data()), std::streamsize(p->blob.size() * 2u)));
}

double timed_encode_ms(Dsv41VisionTower& tower, const std::vector<uint16_t>& patches, Grid g, std::string* err) {
    const auto t0 = std::chrono::steady_clock::now();
    if (tower.encode_image(patches.data(), g.h, g.w, err) == nullptr) return -1.0;
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void test_full_size_pack(const std::string& dir) {
    Pack pack;
    CHECK(load_pack(dir, &pack), "the pack folder needs vit.cfg, manifest.tsv and weights.bf16");
    Dsv41VisionTower tower;
    std::string      err;
    CHECK(tower.init(dir, &err), err.c_str());
    std::printf("      pack %s: %.1f MiB %s, %zu threads, %s kernels\n", dir.c_str(),
                double(tower.weight_bytes()) / 1048576.0, tower.weights_mapped() ? "mapped" : "read", tower.threads(),
                tower.kernel_name().c_str());
    check_tower_on(pack, tower, Grid{4u, 5u}, "full");
    for (const Grid g : {Grid{39u, 39u}, Grid{64u, 64u}}) {
        const std::vector<uint16_t> patches = random_patches(size_t(g.h) * g.w, 77u + g.h);
        const double                cold    = timed_encode_ms(tower, patches, g, &err);
        const double                warm    = timed_encode_ms(tower, patches, g, &err);
        CHECK(cold >= 0.0 && warm >= 0.0, err.c_str());
        std::printf("      %ux%u patches (%u LLM rows): tower %.0f ms, again from the digest cache %.2f ms\n", g.h, g.w,
                    llm_side(g.h) * llm_side(g.w), cold, warm);
    }
}

void run_full_size(const std::string& scratch) {
    const char* real = std::getenv("BANZ_DSV41_VISION_DIR");
    const char* full = std::getenv("BANZ_DSV41_VISION_FULL");
    if (real != nullptr && *real != '\0') RUN_TEST(test_full_size_pack, std::string(real));
    if (full == nullptr || std::string(full) != "1") return;
    write_pack(scratch + "/full", make_pack(kFullCfg, 1214u));
    RUN_TEST(test_full_size_pack, scratch + "/full");
}

} // namespace

int main() {
    // The test writes pack and stage files, so it needs a throwaway folder of its own.
    const char* scratch = std::getenv("BANZ_TEST_SCRATCH");
    if (scratch == nullptr || *scratch == '\0') {
        std::fprintf(stderr, "test_dsv41_vision: set BANZ_TEST_SCRATCH to a throwaway folder for its pack files\n");
        return 2;
    }
    const std::string dir = std::string(scratch) + "/dsv41_vision_tmp";
    fs::remove_all(dir);
    fs::create_directories(dir);
    RUN_TEST(test_stage_bytes_match_rust);
    RUN_TEST(test_stage_file_round_trip, dir);
    RUN_TEST(test_stage_refuses_damage);
    RUN_TEST(test_stage_layout_refusals);
    RUN_TEST(test_stage_path_from_request);
    RUN_TEST(test_config);
    RUN_TEST(test_rope_table_is_the_checkpoint_formula);
    RUN_TEST(test_unfold_is_pad_then_unfold);
#if defined(BANZ_TEST_HAS_VIT_ENGINE)
    RUN_TEST(test_geometry_matches_vit_engine);
    RUN_TEST(test_window_order_matches_vit_engine);
#else
    std::printf("SKIP: vit_engine.hpp checks (build with -Iengine/include)\n");
#endif
    RUN_TEST(test_kernels);
    RUN_TEST(test_mini_tower_matches_fp64, dir);
    RUN_TEST(test_odd_sizes_match_fp64, dir);
    RUN_TEST(test_thread_counts_agree, dir);
    RUN_TEST(test_span_splice_and_mask, dir);
    RUN_TEST(test_chunk_helpers, dir);
    RUN_TEST(test_digest_cache, dir);
    RUN_TEST(test_match_ids_tell_images_apart, dir);
    RUN_TEST(test_cache_evicts_least_recent, dir);
    RUN_TEST(test_init_refusals, dir);
    RUN_TEST(test_manifest_bounds, dir);
    RUN_TEST(test_before_init_is_safe);
    RUN_TEST(test_encode_refusals, dir);
    RUN_TEST(test_out_of_memory_is_a_refusal, dir);
    RUN_TEST(test_stage_needs_588_value_patches, dir);
    RUN_TEST(test_concurrent_callers, dir);
    RUN_TEST(test_options_from_env);
    run_full_size(dir);
    fs::remove_all(dir);
    std::printf("\n%d passed, %d failed\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
