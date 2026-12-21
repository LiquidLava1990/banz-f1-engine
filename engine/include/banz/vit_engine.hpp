// banz vit_engine: shared on-card ViT image encoder plan for the banz engine, config driven for the
// Qwen4 vision tower (27 blocks, dim 1152, 16 heads of 72, GELU tanh, patch 16, merge 2, LayerNorm,
// learned 48 x 48 pos embed, concat merger) and the DeepSeek V4.1 1214 tower (32 blocks, dim 1024,
// 16 heads of 64, swiglu, patch 14, downsample 3, RMSNorm, unfold aligner). Header only: the runner is
// one translation unit.
//
// Per image the plan is: patch GEMM -> residual_norm (bias + host bilinear pos rows -> norm1) ->
// N x [qkv GEMM -> attn_layout mode 0 (bias, host 2D rope table, zero pad to the flash D) ->
// non-causal MME flash (banz_mme_prefill_flash_bf16, causal = false, h_q = h_kv) -> attn_layout
// mode 1 (unpad) -> o GEMM -> residual_norm (norm2) -> fc1 GEMM -> gelu (tanh) or swiglu -> fc2 GEMM
// -> residual_norm (next norm1, post norm after the last block)] -> merger (Qwen: rows of each 2 x 2
// window are already contiguous; DeepSeek: attn_layout mode 2 gathers each 3 x 3 window) -> proj1
// GEMM -> gelu (erf) -> proj2 GEMM -> bias. The residual stream stays FP32. Every GEMM is an M tile
// from the baked .bzf1 set (weights as stored, [N, K], trans_b = 1); build_plan fails closed and
// names any shape the cache lacks. Executors implement Backend: the card backend (banz/qwen_vit_card.hpp)
// binds the MME cache and the TPC ELFs; the CPU simulator runs the same kernel sources for plan tests.
#pragma once

#include "banz/mme_cache.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <functional>
#include <initializer_list>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace banz::vit {

enum class Norm : uint8_t { Layer, Rms };
enum class Mlp : uint8_t { GeluTanh, GeluErf, SwiGlu };
enum class Order : uint8_t { Raster, MergeWindow };
enum class Proj : uint8_t { Unfold, Concat };

namespace detail {
[[noreturn]] inline void fail(const std::string& what) { throw std::invalid_argument("vit_engine: " + what); }
}  // namespace detail

struct Config {
    int layers = 0, dim = 0, heads = 0, inter = 0, patch = 0, channels = 3, temporal = 1, merge = 1;
    int lm_dim = 0, pos_grid = 0;
    float rope_theta = 10000.0f, eps = 1e-6f;
    Norm norm = Norm::Rms;
    Mlp mlp = Mlp::SwiGlu;
    Order order = Order::Raster;
    Proj proj = Proj::Unfold;
    int head_pad = 256;  // flash D; zero columns are exact
    std::vector<uint32_t> m_tiles = {256, 512, 1024, 2048, 4096};
    std::vector<uint32_t> merged_tiles = {64, 128, 256, 512, 1024};
    uint32_t max_tokens = 16384;  // patches per image; the server max_pixels must keep images under it
    int head_dim() const { return heads > 0 ? dim / heads : 0; }
    int patch_in() const { return channels * temporal * patch * patch; }
    int window() const { return merge * merge; }
    int fc1_out() const { return mlp == Mlp::SwiGlu ? 2 * inter : inter; }
    int proj_in() const { return dim * window(); }
    int proj_hidden() const { return proj == Proj::Concat ? proj_in() : lm_dim; }
    void validate() const;  // throws std::invalid_argument naming the field
};

struct Grid {
    int n_h = 0, n_w = 0;  // patch grid
    int tokens() const { return n_h * n_w; }
};

// ---- plan ----
enum class Buf : uint8_t { Patches, Pos, Cos, Sin, X, H, Qkv, Q, K, V, AttnPad, Attn, Y, Fc1, Act, MergeIn,
                           GatherIdx, M1, Out, Count };
struct BufSpec {
    Buf id = Buf::Count;
    uint64_t rows = 0, cols = 0;
    uint32_t elem = 0;  // bytes
    uint64_t bytes() const { return rows * cols * elem; }
};

enum class OpKind : uint8_t { Gemm, Tpc, Flash };
enum class Kernel : uint8_t { None, Gelu, AttnLayout, ResidualNorm, SwiGlu };
enum RnFlags : int { kRnRes = 1, kRnBias = 2, kRnPos = 4, kRnSkipNorm = 8 };

struct Op {
    OpKind kind = OpKind::Tpc;
    Kernel kernel = Kernel::None;
    std::string name;
    int layer = -1;
    Buf in = Buf::Count, out = Buf::Count, out2 = Buf::Count, out3 = Buf::Count;
    Buf aux = Buf::Count;                    // gather index (attn_layout mode 2)
    uint32_t row0 = 0, m = 0, k = 0, n = 0;  // GEMM tile: out[row0 .. row0 + m) = in[...] x W^T
    uint32_t rows = 0, cols = 0;             // TPC tensor extents (valid rows, row width)
    std::string weight, bias, gamma, beta;   // tensor-store names
    std::array<int32_t, 6> srf{};            // kernel SRFs in kernel order
    float eps = 0.0f;
    std::array<uint32_t, 2> index_space{};   // TPC index space dims 0 and 1
    ge::MmeShapeKey key{};                   // GEMM shape
    uint32_t heads = 0, d_head = 0;          // Flash: h_q = h_kv = heads, padded D
    float scale = 0.0f;                      // Flash softmax scale = head_dim ** -0.5
};

struct Plan {
    Config cfg;
    Grid grid;
    uint32_t tokens = 0, merged = 0, t_pad = 0, merged_pad = 0;
    std::vector<BufSpec> buffers;
    std::vector<Op> ops;
    std::vector<ge::MmeShapeKey> missing;  // shapes absent from the MME cache: plan must not run
    bool ok() const { return missing.empty(); }
    const BufSpec& buffer(Buf b) const;
    uint64_t workspace_bytes() const;
};

class Backend {
public:
    virtual ~Backend() = default;
    virtual void gemm(const Plan& plan, const Op& op) = 0;
    virtual void tpc(const Plan& plan, const Op& op) = 0;
    virtual void flash(const Plan& plan, const Op& op) = 0;
};

using HasTensor = std::function<bool(const std::string&)>;  // tensor-store probe (empty: all present)

// ---- projected-row cache keyed by the server's image digest ----
class EmbedCache {
public:
    using Rows = std::shared_ptr<const std::vector<uint16_t>>;  // BF16 [len, lm_dim]
    explicit EmbedCache(size_t capacity_bytes) : capacity_(capacity_bytes) {}
    Rows get(const std::string& digest);
    void put(const std::string& digest, Rows rows);
    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t bytes() const { return bytes_; }

private:
    using Order = std::list<std::string>;
    struct Slot {
        Rows rows;
        Order::iterator pos;
    };
    void evict_to_fit(size_t incoming);
    size_t capacity_, bytes_ = 0, hits_ = 0, misses_ = 0;
    Order order_;
    std::unordered_map<std::string, Slot> map_;
    std::mutex mu_;
};

// ======================= config =======================
namespace detail {

template <class E>
E pick(const std::string& key, const std::string& v, std::initializer_list<std::pair<const char*, E>> opts) {
    for (const auto& [name, e] : opts) {
        if (v == name) return e;
    }
    fail("unknown " + key + " '" + v + "'");
}

inline void set_int_field(Config& c, const std::string& k, const std::string& v) {
    int* const fields[] = {&c.layers, &c.dim, &c.heads, &c.inter, &c.patch, &c.channels, &c.temporal,
                           &c.merge, &c.lm_dim, &c.pos_grid, &c.head_pad};
    const char* names[] = {"layers", "dim", "heads", "inter", "patch", "channels", "temporal",
                           "merge", "lm_dim", "pos_grid", "head_pad"};
    for (size_t i = 0; i < std::size(names); ++i) {
        if (k == names[i]) {
            *fields[i] = std::stoi(v);
            return;
        }
    }
    fail("unknown key '" + k + "'");
}

inline void set_field(Config& c, const std::string& k, const std::string& v) {
    if (k == "norm") c.norm = pick<Norm>(k, v, {{"layer", Norm::Layer}, {"rms", Norm::Rms}});
    else if (k == "mlp") c.mlp = pick<Mlp>(k, v, {{"gelu_tanh", Mlp::GeluTanh}, {"gelu", Mlp::GeluErf}, {"swiglu", Mlp::SwiGlu}});
    else if (k == "order") c.order = pick<Order>(k, v, {{"raster", Order::Raster}, {"merge_window", Order::MergeWindow}});
    else if (k == "proj") c.proj = pick<Proj>(k, v, {{"unfold", Proj::Unfold}, {"concat", Proj::Concat}});
    else if (k == "rope_theta") c.rope_theta = std::stof(v);
    else if (k == "eps") c.eps = std::stof(v);
    else set_int_field(c, k, v);
}

inline std::vector<float> linspace_f32(float end, int n) {  // torch.linspace(0, end, n), fp32 two-ended
    std::vector<float> v(size_t(std::max(n, 1)), 0.0f);
    if (n <= 1) return v;
    const float step = end / float(n - 1);
    for (int i = 0; i < n; ++i) v[size_t(i)] = i < n / 2 ? float(i) * step : end - float(n - 1 - i) * step;
    return v;
}

}  // namespace detail

inline void Config::validate() const {
    const std::pair<int, const char*> positive[] = {{layers, "layers"}, {dim, "dim"}, {heads, "heads"},
                                                    {inter, "inter"}, {patch, "patch"}, {merge, "merge"},
                                                    {lm_dim, "lm_dim"}, {temporal, "temporal"}};
    for (const auto& [v, name] : positive) {
        if (v <= 0) detail::fail(std::string(name) + " must be positive");
    }
    if (dim % heads != 0) detail::fail("dim must divide by heads");
    if (head_dim() % 4 != 0 || head_dim() > 128) detail::fail("head_dim must divide by 4 and be <= 128 (2D rope halves)");
    if (dim % 128 != 0) detail::fail("dim must divide by 128 (residual_norm tiles)");
    if (head_pad < head_dim() || head_pad % 128 != 0) detail::fail("head_pad must be >= head_dim and divide by 128");
    if (m_tiles.empty() || merged_tiles.empty()) detail::fail("m_tiles and merged_tiles must not be empty");
    if (proj == Proj::Concat && order != Order::MergeWindow) detail::fail("concat merger needs merge_window token order");
}

inline Config parse_config(const std::string& text) {  // vit.cfg key=value lines
    Config c;
    std::istringstream in(text);
    std::string line;
    while (std::getline(in, line)) {
        const size_t eq = line.find('=');
        if (line.empty() || line[0] == '#' || eq == std::string::npos) continue;
        detail::set_field(c, line.substr(0, eq), line.substr(eq + 1));
    }
    c.validate();
    return c;
}

inline Config load_config(const std::string& path) {
    std::ifstream f(path);
    if (!f) detail::fail("cannot open config " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return parse_config(ss.str());
}

// ======================= host tables, computed per image =======================
inline int merged_rows(const Config& cfg, Grid g) {  // LM rows the image produces
    const int m = cfg.merge;
    return ((g.n_h + m - 1) / m) * ((g.n_w + m - 1) / m);
}

inline std::vector<int> token_hw(const Config& cfg, Grid g) {  // (row, col) per token, in token order
    std::vector<int> hw(size_t(g.tokens()) * 2);
    const int m = cfg.order == Order::MergeWindow ? cfg.merge : 1, wins_w = g.n_w / m;
    for (int p = 0; p < g.tokens(); ++p) {
        const int win = p / (m * m), in_win = p % (m * m);
        hw[2 * size_t(p)] = (win / wins_w) * m + in_win / m;
        hw[2 * size_t(p) + 1] = (win % wins_w) * m + in_win % m;
    }
    return hw;
}

// HF VisionRotaryEmbedding(head_dim / 2): [T, 64] FP32, lanes [0, nf) from the row, [nf, 2nf) from the
// column (nf = head_dim / 4), zero after; the attn_layout kernel reads lanes j < head_dim / 2.
inline void rope_tables(const Config& cfg, Grid g, std::vector<float>& cos64, std::vector<float>& sin64) {
    const int rope_dim = cfg.head_dim() / 2, nf = rope_dim / 2;
    std::vector<float> inv(static_cast<size_t>(nf));
    for (int i = 0; i < nf; ++i) inv[size_t(i)] = 1.0f / std::pow(cfg.rope_theta, float(2 * i) / float(rope_dim));
    const std::vector<int> hw = token_hw(cfg, g);
    cos64.assign(size_t(g.tokens()) * 64, 0.0f);
    sin64.assign(cos64.size(), 0.0f);
    for (int p = 0; p < g.tokens(); ++p) {
        for (int axis = 0; axis < 2; ++axis) {
            for (int i = 0; i < nf; ++i) {
                const float f = float(hw[2 * size_t(p) + size_t(axis)]) * inv[size_t(i)];
                cos64[size_t(p) * 64 + size_t(axis * nf + i)] = std::cos(f);
                sin64[size_t(p) * 64 + size_t(axis * nf + i)] = std::sin(f);
            }
        }
    }
}

// HF fast_pos_embed_interpolate (bilinear over the pos_grid x pos_grid table), [T, dim] FP32.
inline std::vector<float> pos_rows(const Config& cfg, Grid g, const float* pos_embed) {
    const int side = cfg.pos_grid, d = cfg.dim;
    if (side <= 0 || pos_embed == nullptr) detail::fail("pos_rows needs pos_grid > 0 and the pos table");
    const std::vector<float> hg = detail::linspace_f32(float(side - 1), g.n_h);
    const std::vector<float> wg = detail::linspace_f32(float(side - 1), g.n_w);
    const std::vector<int> hw = token_hw(cfg, g);
    std::vector<float> out(size_t(g.tokens()) * size_t(d), 0.0f);
    for (int p = 0; p < g.tokens(); ++p) {
        const float hv = hg[size_t(hw[2 * size_t(p)])], wv = wg[size_t(hw[2 * size_t(p) + 1])];
        const int h0 = int(hv), w0 = int(wv), h1 = std::min(h0 + 1, side - 1), w1 = std::min(w0 + 1, side - 1);
        const float hf = hv - float(h0), wf = wv - float(w0);
        const int idx[4] = {h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1};
        const float wt[4] = {(1 - hf) * (1 - wf), (1 - hf) * wf, hf * (1 - wf), hf * wf};
        float* row = out.data() + size_t(p) * size_t(d);
        for (int i = 0; i < d; ++i) {
            float acc = 0.0f;
            for (int c = 0; c < 4; ++c) acc += pos_embed[size_t(idx[c]) * size_t(d) + size_t(i)] * wt[c];
            row[i] = acc;
        }
    }
    return out;
}

// Proj::Unfold: source token row for each (window row, slot), -1 for padding, window rows raster.
inline std::vector<int32_t> unfold_index(const Config& cfg, Grid g) {
    const int m = cfg.merge, rh = (g.n_h + m - 1) / m, rw = (g.n_w + m - 1) / m;
    std::vector<int32_t> idx(size_t(rh) * size_t(rw) * size_t(m * m), -1);
    for (int t = 0; t < rh * rw; ++t) {
        for (int ki = 0; ki < m; ++ki) {
            for (int kj = 0; kj < m; ++kj) {
                const int r = (t / rw) * m + ki, c = (t % rw) * m + kj;
                if (r < g.n_h && c < g.n_w) idx[size_t(t) * size_t(m * m) + size_t(ki * m + kj)] = r * g.n_w + c;
            }
        }
    }
    return idx;
}

// Proj::Unfold: aligner proj1 columns from channel-major (c * m * m + slot) to row concat (slot * dim + c).
inline void permute_unfold_columns(const Config& cfg, const float* w_in, float* w_out) {
    const int mm = cfg.window(), d = cfg.dim, in = cfg.proj_in();
    for (int o = 0; o < cfg.proj_hidden(); ++o) {
        const float* src = w_in + size_t(o) * size_t(in);
        float* dst = w_out + size_t(o) * size_t(in);
        for (int c = 0; c < d; ++c) {
            for (int s = 0; s < mm; ++s) dst[size_t(s) * size_t(d) + size_t(c)] = src[size_t(c) * size_t(mm) + size_t(s)];
        }
    }
}

inline const char* buf_name(Buf b) {
    static const char* names[] = {"patches", "pos", "cos", "sin", "x", "h", "qkv", "q", "k", "v", "attn_pad",
                                  "attn", "y", "fc1", "act", "merge_in", "gather_idx", "m1", "out"};
    return b < Buf::Count ? names[size_t(b)] : "?";
}

inline const BufSpec& Plan::buffer(Buf b) const {
    for (const BufSpec& s : buffers) {
        if (s.id == b) return s;
    }
    detail::fail(std::string("plan has no buffer ") + buf_name(b));
}

inline uint64_t Plan::workspace_bytes() const {
    uint64_t total = 0;
    for (const BufSpec& s : buffers) total += (s.bytes() + 255u) & ~uint64_t(255u);
    return total;
}

inline std::vector<uint32_t> m_tiling(const std::vector<uint32_t>& tiles, uint32_t rows) {
    std::vector<uint32_t> sorted = tiles;
    std::sort(sorted.begin(), sorted.end());
    std::vector<uint32_t> out;
    uint32_t left = rows;
    while (left > 0 && !sorted.empty()) {
        auto it = std::upper_bound(sorted.begin(), sorted.end(), left);
        const uint32_t t = it == sorted.begin() ? sorted.front() : *(it - 1);
        out.push_back(t);
        left -= std::min(left, t);
    }
    return out;
}

inline ge::MmeShapeKey gemm_key(uint32_t m, uint32_t k, uint32_t n) {
    return ge::MmeShapeKey{m, k, n, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::BF16, 1u};
}

// ======================= plan builder =======================
namespace detail {

inline constexpr uint32_t kFlashMs[] = {128u, 256u, 512u, 1024u, 2048u};        // flash dispatch kMs
inline constexpr uint32_t kFlashBks[] = {128u, 256u, 512u, 1024u, 2048u, 4096u}; // flash dispatch kBks

inline ge::MmeShapeKey flash_qk(uint32_t m, uint32_t d, uint32_t bk) {
    return ge::MmeShapeKey{m, d, bk, ge::MmeDType::BF16, 0u, 1u, ge::MmeDType::FP32, 1u};
}
inline ge::MmeShapeKey flash_pv(uint32_t m, uint32_t d, uint32_t bk) {
    return ge::MmeShapeKey{m, bk, d, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::FP32, 1u};
}

inline std::string blk(int l, const char* leaf) { return "blk." + std::to_string(l) + "." + leaf; }

struct Builder {
    const Config& cfg;
    Plan& plan;
    const ge::MmeDescriptorCache* cache;
    const HasTensor& has;

    bool present(const std::string& name) const { return !has || has(name); }

    void need(const ge::MmeShapeKey& key) {
        if (cache == nullptr || cache->lookup(key).has_value()) return;
        if (std::find(plan.missing.begin(), plan.missing.end(), key) == plan.missing.end()) plan.missing.push_back(key);
    }

    void gemm(const char* name, int layer, Buf in, Buf out, uint32_t rows, uint32_t k, uint32_t n,
              const std::string& weight, const std::vector<uint32_t>& tiles) {
        uint32_t row0 = 0;
        for (uint32_t m : m_tiling(tiles, rows)) {
            Op op;
            op.kind = OpKind::Gemm;
            op.name = name;
            op.layer = layer;
            op.in = in;
            op.out = out;
            op.row0 = row0;
            op.m = m;
            op.k = k;
            op.n = n;
            op.rows = rows;
            op.weight = weight;
            op.key = gemm_key(m, k, n);
            need(op.key);
            plan.ops.push_back(op);
            row0 += m;
        }
    }

    void resnorm(const char* name, int layer, int flags, const std::string& bias, const std::string& norm_prefix) {
        Op op;
        op.kernel = Kernel::ResidualNorm;
        op.name = name;
        op.layer = layer;
        op.in = Buf::Y;
        op.out = Buf::X;
        op.out2 = Buf::H;
        op.rows = plan.tokens;
        op.cols = uint32_t(cfg.dim);
        op.bias = (flags & kRnBias) ? bias : std::string();
        op.gamma = norm_prefix + ".w";
        op.beta = cfg.norm == Norm::Layer ? norm_prefix + ".b" : std::string();
        op.srf = {flags, cfg.norm == Norm::Rms ? 1 : 0, 0, 0, 0, 0};
        op.eps = cfg.eps;
        op.index_space = {plan.tokens, 1u};
        plan.ops.push_back(op);
    }

    void gelu(const char* name, int layer, Buf buf, uint32_t rows, uint32_t cols, int act, const std::string& bias) {
        Op op;
        op.kernel = Kernel::Gelu;
        op.name = name;
        op.layer = layer;
        op.in = buf;
        op.out = buf;
        op.rows = rows;
        op.cols = cols;
        op.bias = present(bias) ? bias : std::string();
        op.srf = {act, op.bias.empty() ? 0 : 1, 0, 0, 0, 0};
        op.index_space = {(cols + 127u) / 128u, rows};
        plan.ops.push_back(op);
    }

    void layout(const char* name, int layer, int mode, Buf in, Buf out, const std::string& bias) {
        Op op;
        op.kernel = Kernel::AttnLayout;
        op.name = name;
        op.layer = layer;
        op.in = in;
        op.out = out;
        if (mode == 0) {
            op.out2 = Buf::K;
            op.out3 = Buf::V;
        }
        op.rows = plan.tokens;
        op.cols = uint32_t(mode == 0 ? 3 * cfg.dim : cfg.dim);
        op.bias = (mode == 0 && present(bias)) ? bias : std::string();
        op.srf = {mode, cfg.head_dim(), cfg.heads, op.bias.empty() ? 0 : 1, mode == 0 ? 1 : 0, 0};
        op.index_space = {uint32_t(cfg.heads), plan.tokens};
        plan.ops.push_back(op);
    }

    void flash(int layer) {
        Op op;
        op.kind = OpKind::Flash;
        op.name = "attn_flash";
        op.layer = layer;
        op.in = Buf::Q;
        op.out = Buf::AttnPad;
        op.rows = plan.tokens;
        op.heads = uint32_t(cfg.heads);
        op.d_head = uint32_t(cfg.head_pad);
        op.scale = 1.0f / std::sqrt(float(cfg.head_dim()));
        plan.ops.push_back(op);
    }

    void swiglu(int layer, uint32_t rows) {
        Op op;
        op.kernel = Kernel::SwiGlu;
        op.name = "swiglu";
        op.layer = layer;
        op.in = Buf::Fc1;
        op.out = Buf::Act;
        op.rows = rows;
        op.cols = uint32_t(cfg.inter);
        op.index_space = {(uint32_t(cfg.inter) + 127u) / 128u, rows};
        plan.ops.push_back(op);
    }

    void need_flash_pair() {
        if (cache == nullptr) return;
        const uint32_t d = uint32_t(cfg.head_pad);
        for (uint32_t m : kFlashMs) {
            for (uint32_t bk : kFlashBks) {
                if (cache->lookup(flash_qk(m, d, bk)) && cache->lookup(flash_pv(m, d, bk))) return;
            }
        }
        need(flash_qk(512u, d, 1024u));
        need(flash_pv(512u, d, 1024u));
    }
};

inline void add_buffers(const Config& c, Plan& p) {
    const uint64_t t = p.tokens, tp = p.t_pad, mp = p.merged_pad, mm = uint64_t(c.window());
    const uint64_t hp = uint64_t(c.heads) * uint64_t(c.head_pad);
    auto add = [&](Buf b, uint64_t rows, uint64_t cols, uint32_t elem) { p.buffers.push_back({b, rows, cols, elem}); };
    add(Buf::Patches, tp, uint64_t(c.patch_in()), 2);
    if (c.pos_grid > 0) add(Buf::Pos, t, uint64_t(c.dim), 4);
    add(Buf::Cos, t, 64, 4);
    add(Buf::Sin, t, 64, 4);
    add(Buf::X, std::max(tp, mp * mm), uint64_t(c.dim), 2);
    add(Buf::H, t, uint64_t(c.dim), 4);
    add(Buf::Qkv, tp, 3ull * uint64_t(c.dim), 2);
    for (Buf b : {Buf::Q, Buf::K, Buf::V, Buf::AttnPad}) add(b, t, hp, 2);
    add(Buf::Attn, tp, uint64_t(c.dim), 2);
    add(Buf::Y, tp, uint64_t(c.dim), 2);
    add(Buf::Fc1, tp, uint64_t(c.fc1_out()), 2);
    if (c.mlp == Mlp::SwiGlu) add(Buf::Act, tp, uint64_t(c.inter), 2);
    if (c.proj == Proj::Unfold) {
        add(Buf::MergeIn, mp, uint64_t(c.proj_in()), 2);
        add(Buf::GatherIdx, uint64_t(p.merged) * mm, 1, 4);
    }
    add(Buf::M1, mp, uint64_t(c.proj_hidden()), 2);
    add(Buf::Out, mp, uint64_t(c.lm_dim), 2);
}

inline void emit_block(Builder& b, int l) {
    const Config& c = b.cfg;
    const uint32_t t = b.plan.tokens, d = uint32_t(c.dim);
    b.gemm("qkv", l, Buf::X, Buf::Qkv, t, d, 3u * d, blk(l, "qkv.w"), c.m_tiles);
    b.layout("qkv_rope_pad", l, 0, Buf::Qkv, Buf::Q, blk(l, "qkv.b"));
    b.flash(l);
    b.layout("unpad", l, 1, Buf::AttnPad, Buf::Attn, "");
    b.gemm("attn_out", l, Buf::Attn, Buf::Y, t, d, d, blk(l, "o.w"), c.m_tiles);
    b.resnorm("attn_residual_norm2", l, kRnRes | (b.present(blk(l, "o.b")) ? kRnBias : 0), blk(l, "o.b"),
              blk(l, "n2"));
    b.gemm("fc1", l, Buf::X, Buf::Fc1, t, d, uint32_t(c.fc1_out()), blk(l, "fc1.w"), c.m_tiles);
    Buf act_out = Buf::Fc1;
    if (c.mlp == Mlp::SwiGlu) {
        if (b.present(blk(l, "fc1.b"))) b.gelu("fc1_bias", l, Buf::Fc1, t, uint32_t(c.fc1_out()), 0, blk(l, "fc1.b"));
        b.swiglu(l, t);
        act_out = Buf::Act;
    } else {
        b.gelu("fc1_gelu", l, Buf::Fc1, t, uint32_t(c.fc1_out()), c.mlp == Mlp::GeluTanh ? 1 : 2, blk(l, "fc1.b"));
    }
    b.gemm("fc2", l, act_out, Buf::Y, t, uint32_t(c.inter), d, blk(l, "fc2.w"), c.m_tiles);
    const std::string next = l + 1 < c.layers ? "blk." + std::to_string(l + 1) + ".n1" : std::string("post");
    b.resnorm("mlp_residual_norm1", l, kRnRes | (b.present(blk(l, "fc2.b")) ? kRnBias : 0), blk(l, "fc2.b"), next);
}

inline void emit_merger(Builder& b) {
    const Config& c = b.cfg;
    const uint32_t mr = b.plan.merged, in = uint32_t(c.proj_in()), hid = uint32_t(c.proj_hidden());
    Buf src = Buf::X;
    std::string w1 = "proj1.w";
    if (c.proj == Proj::Unfold) {
        Op op;
        op.kernel = Kernel::AttnLayout;
        op.name = "unfold_gather";
        op.in = Buf::X;
        op.out = Buf::MergeIn;
        op.aux = Buf::GatherIdx;
        op.rows = mr * uint32_t(c.window());
        op.cols = uint32_t(c.dim);
        op.srf = {2, 0, 0, 0, 0, 0};
        op.index_space = {(uint32_t(c.dim) + 127u) / 128u, op.rows};
        b.plan.ops.push_back(op);
        src = Buf::MergeIn;
        w1 = "proj1.w@unfold_rows";  // columns permuted once at load (permute_unfold_columns)
    }
    b.gemm("proj1", -1, src, Buf::M1, mr, in, hid, w1, c.merged_tiles);
    b.gelu("proj1_gelu", -1, Buf::M1, mr, hid, 2, "proj1.b");
    b.gemm("proj2", -1, Buf::M1, Buf::Out, mr, hid, uint32_t(c.lm_dim), "proj2.w", c.merged_tiles);
    b.gelu("proj2_bias", -1, Buf::Out, mr, uint32_t(c.lm_dim), 0, "proj2.b");
}

inline uint32_t tiled_rows(const std::vector<uint32_t>& tiles, uint32_t rows) {
    uint32_t s = 0;
    for (uint32_t t : m_tiling(tiles, rows)) s += t;
    return s;
}

}  // namespace detail

// Every dense GEMM tile and flash (m, bk) pair the plans can use: the --shapes-json list to bake.
inline std::vector<ge::MmeShapeKey> required_shapes(const Config& c) {
    std::vector<ge::MmeShapeKey> out;
    const uint32_t d = uint32_t(c.dim);
    const std::pair<uint32_t, uint32_t> dense[] = {{uint32_t(c.patch_in()), d}, {d, 3u * d}, {d, d},
                                                   {d, uint32_t(c.fc1_out())}, {uint32_t(c.inter), d}};
    for (uint32_t m : c.m_tiles) {
        for (const auto& [k, n] : dense) out.push_back(gemm_key(m, k, n));
    }
    for (uint32_t m : c.merged_tiles) {
        out.push_back(gemm_key(m, uint32_t(c.proj_in()), uint32_t(c.proj_hidden())));
        out.push_back(gemm_key(m, uint32_t(c.proj_hidden()), uint32_t(c.lm_dim)));
    }
    for (uint32_t m : detail::kFlashMs) {
        for (uint32_t bk : detail::kFlashBks) {
            out.push_back(detail::flash_qk(m, uint32_t(c.head_pad), bk));
            out.push_back(detail::flash_pv(m, uint32_t(c.head_pad), bk));
        }
    }
    return out;
}

inline Plan build_plan(const Config& cfg, Grid g, const ge::MmeDescriptorCache* cache, const HasTensor& has = {}) {
    cfg.validate();
    if (g.n_h <= 0 || g.n_w <= 0) throw std::invalid_argument("vit_engine: grid must be positive");
    if (cfg.order == Order::MergeWindow && (g.n_h % cfg.merge || g.n_w % cfg.merge))
        throw std::invalid_argument("vit_engine: merge_window grid must divide by merge");
    if (uint32_t(g.tokens()) > cfg.max_tokens)
        throw std::invalid_argument("vit_engine: " + std::to_string(g.tokens()) + " patches exceed max_tokens " +
                                    std::to_string(cfg.max_tokens) + " (lower the server max_pixels)");
    Plan p;
    p.cfg = cfg;
    p.grid = g;
    p.tokens = uint32_t(g.tokens());
    p.merged = uint32_t(merged_rows(cfg, g));
    p.t_pad = detail::tiled_rows(cfg.m_tiles, p.tokens);
    p.merged_pad = detail::tiled_rows(cfg.merged_tiles, p.merged);
    detail::add_buffers(cfg, p);
    detail::Builder b{cfg, p, cache, has};
    b.gemm("patch_embed", -1, Buf::Patches, Buf::Y, p.tokens, uint32_t(cfg.patch_in()), uint32_t(cfg.dim), "patch.w",
           cfg.m_tiles);
    b.resnorm("patch_bias_pos_norm1", -1, kRnBias | (cfg.pos_grid > 0 ? kRnPos : 0), "patch.b", "blk.0.n1");
    for (int l = 0; l < cfg.layers; ++l) detail::emit_block(b, l);
    detail::emit_merger(b);
    b.need_flash_pair();
    return p;
}

inline void run_plan(const Plan& plan, Backend& backend) {
    if (!plan.ok()) throw std::runtime_error("vit_engine: plan has missing MME shapes; refusing to run");
    for (const Op& op : plan.ops) {
        if (op.kind == OpKind::Gemm) backend.gemm(plan, op);
        else if (op.kind == OpKind::Flash) backend.flash(plan, op);
        else backend.tpc(plan, op);
    }
}

// ======================= digest cache =======================
inline EmbedCache::Rows EmbedCache::get(const std::string& digest) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = map_.find(digest);
    if (it == map_.end()) {
        ++misses_;
        return nullptr;
    }
    ++hits_;
    order_.splice(order_.begin(), order_, it->second.pos);
    return it->second.rows;
}

inline void EmbedCache::evict_to_fit(size_t incoming) {
    while (!order_.empty() && bytes_ + incoming > capacity_) {
        auto it = map_.find(order_.back());
        bytes_ -= it->second.rows->size() * sizeof(uint16_t);
        map_.erase(it);
        order_.pop_back();
    }
}

inline void EmbedCache::put(const std::string& digest, Rows rows) {
    if (!rows) return;
    const size_t sz = rows->size() * sizeof(uint16_t);
    std::lock_guard<std::mutex> lock(mu_);
    if (sz > capacity_ || map_.count(digest)) return;
    evict_to_fit(sz);
    order_.push_front(digest);
    map_.emplace(digest, Slot{std::move(rows), order_.begin()});
    bytes_ += sz;
}

}  // namespace banz::vit
