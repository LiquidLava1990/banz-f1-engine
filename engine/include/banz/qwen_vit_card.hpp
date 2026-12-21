// Qwen4 on-card ViT for banz_qwen4_runner (BANZ_VISION=1 only). Tower<Dev> loads the vision pack once (vit.cfg,
// manifest.tsv + weights.bf16, the ViT MME bake and the ViT TPC ELFs), runs banz::vit plans on the card through Dev,
// caches the projected rows by image digest, and SlotImages splices them into prefill embedding rows. Tensor layouts
// are those of the CPU simulator (b6b tests/vit_cpu_backend.cpp), which is the oracle for this backend.
//
// Dev is the runner adapter (a host fake in the tests):
//   bool alloc(uint64_t bytes, ge::HbmAlloc& out, std::string& err);  void release(ge::HbmAlloc& a);
//   bool h2d(uint64_t va, const void* src, uint64_t n);                 bool d2h(void* dst, uint64_t va, uint64_t n);
//   bool tpc(const ge::TpcLaunchParams& p, const char* tag);
//   bool mme(const ge::MmeDescriptorTemplate& t, uint64_t a, uint64_t b, uint64_t c);
//   bool flash(const ge::MmeDescriptorCache& bake, const FlashCall& f, std::string& err);
//   void icache_invalidate();
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/qwen_vision.hpp"
#include "banz/tpc_elf.hpp"
#include "banz/vit_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace banz::qvit {

inline constexpr const char* kBakeFile = "qwen4_vit_mme_tp1_v2.bzf1";
// Start of the error the server matches to forget what it thinks this card's digest cache holds.
inline constexpr const char* kNotCached = "qwen vision: rows not cached";
inline constexpr const char* kKernelNames[4] = {"banz_vit_gelu_bf16", "banz_vit_attn_layout_bf16",
                                                "banz_vit_residual_norm_bf16", "swiglu_bf16"};  // swiglu: DeepSeek only
inline constexpr uint64_t kAlign = 256u;
inline constexpr uint32_t kTargetBoxes = 24u;

// Non-causal flash over the padded heads: q, k, v and out are BF16 [d_head, heads, tokens].
struct FlashCall {
    uint64_t q = 0, k = 0, v = 0, out = 0;
    uint32_t tokens = 0, heads = 0, d_head = 0;
    float scale = 0.0f;
};

struct Kern {
    uint64_t va = 0, code_hash = 0;
};

using Offsets = std::array<uint64_t, size_t(vit::Buf::Count)>;  // device VA per plan buffer (0: absent)

inline uint64_t align_up(uint64_t v) { return (v + kAlign - 1u) & ~(kAlign - 1u); }

inline uint16_t f32_to_bf16(float f) {  // round to nearest even, quiet NaN
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x0040u);
    return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint64_t fnv1a(const uint8_t* p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ULL;
    return h;
}

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline bool file_exists(const std::string& path) { return std::ifstream(path, std::ios::binary).good(); }

inline size_t env_size(const char* name, size_t def) {
    const char* v = std::getenv(name);
    return (v != nullptr && v[0] != '\0') ? size_t(std::strtoull(v, nullptr, 10)) : def;
}

// Dense TPC tensor (dim 0 contiguous), the runner's make_tpc_4d encoding; dims beyond the list are 1.
inline ge::BlockTpcTensor tensor_nd(uint64_t va, ge::TpcTensorDataType dt, std::initializer_list<uint32_t> dims) {
    uint32_t sz[4] = {1u, 1u, 1u, 1u};
    size_t n = 0;
    for (uint32_t d : dims) sz[n++ & 3u] = std::max(1u, d);
    const uint64_t st2 = uint64_t(sz[0]) * sz[1], st3 = st2 * sz[2];
    const uint32_t last = sz[3] > 1u ? 3u : (sz[2] > 1u ? 2u : (sz[1] > 1u ? 1u : 0u));
    ge::BlockTpcTensor t{};
    t.base_addr_low = uint32_t(va & 0xFFFFFFFFULL);
    t.base_addr_high = uint32_t(va >> 32);
    t.tensor_config = (uint32_t(dt) & 0xFu) | (0x1Fu << 8) | (last << 16);
    t.dim_0_size = sz[0];
    t.dim_0_stride = 1u;
    t.dim_1_size = sz[1];
    t.dim_1_stride = sz[0];
    t.dim_2_size = sz[2];
    t.dim_2_stride = uint32_t(st2 & 0xFFFFFFFFULL);
    t.dim_2_size_stride_high = uint32_t((st2 >> 32) << 16);
    t.dim_3_size = sz[3];
    t.dim_3_stride = uint32_t(st3 & 0xFFFFFFFFULL);
    t.dim_3_size_stride_high = uint32_t((st3 >> 32) << 16);
    t.dim_4_size = 1u;
    t.dim_4_stride = 0u;
    return t;
}

// About kTargetBoxes boxes: split dim 1 when it is long, otherwise dim 0.
inline std::array<uint32_t, 2> pick_boxes(uint32_t s0, uint32_t s1) {
    s0 = std::max(1u, s0);
    s1 = std::max(1u, s1);
    if (s1 >= kTargetBoxes) return {s0, (s1 + kTargetBoxes - 1u) / kTargetBoxes};
    const uint32_t per = (kTargetBoxes + s1 - 1u) / s1;
    return {std::max(1u, (s0 + per - 1u) / per), 1u};
}

inline ge::TpcLaunchParams tpc_params(const Kern& k, std::vector<ge::BlockTpcTensor> tensors,
                                      std::vector<uint32_t> srfs, std::array<uint32_t, 2> space) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = k.va;
    p.code_hash = k.code_hash;
    p.small_vlm = false;
    p.tensors = std::move(tensors);
    p.srfs = std::move(srfs);
    const std::array<uint32_t, 2> box = pick_boxes(space[0], space[1]);
    for (int i = 0; i < 2; ++i) {
        p.grid_size[i] = std::max(1u, space[size_t(i)]);
        p.box_size[i] = box[size_t(i)];
    }
    return p;
}

// ======================= weights =======================
// The vision pack store: 2D tensors are GEMM weights kept BF16 [N, K]; 1D tensors (biases, norm weights) are FP32
// on card; pos.w stays on the host for the bilinear position rows. weights.bf16 (or weights.f32 for test stores).
class Weights {
public:
    template <class Dev>
    bool load(Dev& dev, const std::string& dir, const vit::Config& cfg, std::string& err);
    template <class Dev>
    void release(Dev& dev) {
        dev.release(arena_);
        refs_.clear();
    }
    uint64_t va(const std::string& name) const {
        auto it = refs_.find(name);
        return it == refs_.end() ? 0ULL : it->second;
    }
    bool has(const std::string& name) const { return refs_.count(name) != 0 || (name == "pos.w" && !pos_.empty()); }
    const std::vector<float>& pos() const { return pos_; }
    uint64_t zero_va() const { return zero_va_; }  // 256 zero bytes for unused kernel tensors
    uint64_t bytes() const { return arena_.bytes; }

private:
    struct Entry {
        std::string name;
        uint64_t off = 0, numel = 0;
        bool matrix = false;
    };
    static bool parse_manifest(const std::string& path, std::vector<Entry>& out, std::string& err);
    bool read_values(const Entry& e, std::vector<float>& vals, std::string& err);
    template <class Dev>
    bool upload(Dev& dev, const Entry& e, const vit::Config& cfg, uint64_t va, std::string& err);
    uint64_t device_bytes(const Entry& e) const { return align_up(e.numel * (e.matrix ? 2u : 4u)); }

    std::ifstream blob_;
    bool bf16_ = true;
    std::map<std::string, uint64_t> refs_;
    std::vector<float> pos_;
    ge::HbmAlloc arena_{};
    uint64_t zero_va_ = 0;
};

inline bool Weights::parse_manifest(const std::string& path, std::vector<Entry>& out, std::string& err) {
    std::ifstream man(path);
    if (!man) {
        err = "qwen vision: cannot open " + path;
        return false;
    }
    std::string line;
    while (std::getline(man, line)) {
        std::istringstream in(line);
        Entry e;
        std::string shape;
        if (!(in >> e.name >> e.off >> e.numel)) continue;
        in >> shape;
        std::istringstream dims(shape);
        std::string part;
        int big = 0;  // dims > 1: two make a GEMM weight [N, K]
        while (std::getline(dims, part, ',')) big += std::strtoull(part.c_str(), nullptr, 10) > 1u ? 1 : 0;
        e.matrix = big >= 2 && e.name != "pos.w";
        out.push_back(std::move(e));
    }
    if (out.empty()) err = "qwen vision: empty manifest " + path;
    return !out.empty();
}

inline bool Weights::read_values(const Entry& e, std::vector<float>& vals, std::string& err) {
    const uint64_t eb = bf16_ ? 2u : 4u;
    std::vector<char> raw(size_t(e.numel * eb));
    blob_.seekg(std::streamoff(e.off * eb));
    if (!blob_.read(raw.data(), std::streamsize(raw.size()))) {
        err = "qwen vision: short read of " + e.name + " (weights file truncated?)";
        return false;
    }
    vals.resize(size_t(e.numel));
    for (size_t i = 0; i < vals.size(); ++i) {
        if (bf16_) {
            uint16_t b = 0;
            std::memcpy(&b, raw.data() + 2 * i, 2);
            vals[i] = bf16_to_f32(b);
        } else {
            std::memcpy(&vals[i], raw.data() + 4 * i, 4);
        }
    }
    return true;
}

template <class Dev>
bool Weights::upload(Dev& dev, const Entry& e, const vit::Config& cfg, uint64_t va, std::string& err) {
    std::vector<float> vals;
    if (!read_values(e, vals, err)) return false;
    if (e.name == "pos.w") {
        pos_ = std::move(vals);
        return true;
    }
    if (!e.matrix) return dev.h2d(va, vals.data(), vals.size() * 4u);
    if (e.name == "proj1.w" && cfg.proj == vit::Proj::Unfold) {
        std::vector<float> perm(vals.size());
        vit::permute_unfold_columns(cfg, vals.data(), perm.data());
        vals.swap(perm);
    }
    std::vector<uint16_t> bf(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) bf[i] = f32_to_bf16(vals[i]);
    return dev.h2d(va, bf.data(), bf.size() * 2u);
}

template <class Dev>
bool Weights::load(Dev& dev, const std::string& dir, const vit::Config& cfg, std::string& err) {
    std::vector<Entry> entries;
    if (!parse_manifest(dir + "/manifest.tsv", entries, err)) return false;
    bf16_ = file_exists(dir + "/weights.bf16");
    blob_.open(dir + (bf16_ ? "/weights.bf16" : "/weights.f32"), std::ios::binary);
    if (!blob_) {
        err = "qwen vision: no weights.bf16 or weights.f32 in " + dir;
        return false;
    }
    uint64_t total = kAlign;  // zero page first
    for (const Entry& e : entries) total += e.name == "pos.w" ? 0u : device_bytes(e);
    if (!dev.alloc(total, arena_, err)) return false;
    const std::vector<uint8_t> zeros(kAlign, 0u);
    zero_va_ = arena_.dev_va;
    if (!dev.h2d(zero_va_, zeros.data(), zeros.size())) return false;
    uint64_t cur = arena_.dev_va + kAlign;
    for (const Entry& e : entries) {
        const uint64_t va = e.name == "pos.w" ? 0ULL : cur;
        if (!upload(dev, e, cfg, va, err)) return false;
        if (va == 0ULL) continue;
        const std::string key = (e.name == "proj1.w" && cfg.proj == vit::Proj::Unfold) ? "proj1.w@unfold_rows" : e.name;
        refs_[key] = va;
        cur += device_bytes(e);
    }
    blob_.close();
    if (cfg.pos_grid > 0 && pos_.size() != size_t(cfg.pos_grid) * size_t(cfg.pos_grid) * size_t(cfg.dim)) {
        err = "qwen vision: pos.w must be [pos_grid^2, dim]";
        return false;
    }
    return true;
}

// ======================= card backend =======================
template <class Dev>
class CardBackend final : public vit::Backend {
public:
    CardBackend(Dev& dev, const Weights& w, const std::array<Kern, 4>& kern, const Offsets& off,
                const ge::MmeDescriptorCache& bake, std::map<ge::MmeShapeKey, ge::MmeDescriptorTemplate>& tmpl)
        : dev_(dev), w_(w), kern_(kern), off_(off), bake_(bake), tmpl_(tmpl) {}

    void gemm(const vit::Plan&, const vit::Op& op) override {
        const ge::MmeDescriptorTemplate& t = templ(op.key);
        const uint64_t a = off_[size_t(op.in)] + uint64_t(op.row0) * op.k * 2u;
        const uint64_t c = off_[size_t(op.out)] + uint64_t(op.row0) * op.n * 2u;
        if (!dev_.mme(t, a, weight(op.weight), c)) throw std::runtime_error("qwen vision: MME " + op.name + " failed");
    }

    void flash(const vit::Plan&, const vit::Op& op) override {
        FlashCall f;
        f.q = off_[size_t(vit::Buf::Q)];
        f.k = off_[size_t(vit::Buf::K)];
        f.v = off_[size_t(vit::Buf::V)];
        f.out = off_[size_t(vit::Buf::AttnPad)];
        f.tokens = op.rows;
        f.heads = op.heads;
        f.d_head = op.d_head;
        f.scale = op.scale;
        std::string err;
        if (!dev_.flash(bake_, f, err)) throw std::runtime_error("qwen vision: flash layer " + std::to_string(op.layer) + ": " + err);
    }

    void tpc(const vit::Plan& plan, const vit::Op& op) override {
        const ge::TpcLaunchParams p = params(plan, op);
        if (!dev_.tpc(p, op.name.c_str())) throw std::runtime_error("qwen vision: TPC " + op.name + " failed");
    }

private:
    const ge::MmeDescriptorTemplate& templ(const ge::MmeShapeKey& key) {
        auto it = tmpl_.find(key);
        if (it != tmpl_.end()) return it->second;
        auto t = bake_.lookup(key);
        if (!t) throw std::runtime_error("qwen vision: bake lacks MME shape " + std::to_string(key.m) + "x" +
                                         std::to_string(key.k) + "x" + std::to_string(key.n));
        return tmpl_.emplace(key, *t).first->second;
    }
    uint64_t weight(const std::string& name) const {
        const uint64_t va = w_.va(name);
        if (va == 0ULL) throw std::runtime_error("qwen vision: missing weight " + name);
        return va;
    }
    ge::BlockTpcTensor vec(const std::string& name, uint32_t n) const {  // FP32 store vector or the zero page
        return name.empty() ? tensor_nd(w_.zero_va(), ge::kTpcDtFp32, {64u}) : tensor_nd(weight(name), ge::kTpcDtFp32, {n});
    }
    ge::BlockTpcTensor buf(vit::Buf b, ge::TpcTensorDataType dt, std::initializer_list<uint32_t> dims) const {
        return tensor_nd(off_[size_t(b)], dt, dims);
    }
    const Kern& kernel(vit::Kernel k) const {
        const Kern& kk = kern_[size_t(k) - 1u];
        if (kk.va == 0ULL) throw std::runtime_error("qwen vision: TPC kernel for this plan op is not loaded");
        return kk;
    }
    ge::TpcLaunchParams params(const vit::Plan& plan, const vit::Op& op) const;
    ge::TpcLaunchParams layout(const vit::Plan& plan, const vit::Op& op) const;
    ge::TpcLaunchParams resnorm(const vit::Plan& plan, const vit::Op& op) const;

    Dev& dev_;
    const Weights& w_;
    const std::array<Kern, 4>& kern_;
    const Offsets& off_;
    const ge::MmeDescriptorCache& bake_;
    std::map<ge::MmeShapeKey, ge::MmeDescriptorTemplate>& tmpl_;
};

template <class Dev>
ge::TpcLaunchParams CardBackend<Dev>::layout(const vit::Plan& plan, const vit::Op& op) const {
    const vit::Config& c = plan.cfg;
    const uint32_t t = plan.tokens, dp = uint32_t(c.head_pad), h = uint32_t(c.heads), d = uint32_t(c.dim);
    const int mode = op.srf[0];
    const ge::BlockTpcTensor zero = vec("", 1u);
    const ge::BlockTpcTensor cs = buf(vit::Buf::Cos, ge::kTpcDtFp32, {64u, t});
    const ge::BlockTpcTensor sn = buf(vit::Buf::Sin, ge::kTpcDtFp32, {64u, t});
    std::vector<ge::BlockTpcTensor> ts;
    if (mode == 0) {
        ts = {buf(vit::Buf::Qkv, ge::kTpcDtBf16, {3u * d, t}), vec(op.bias, 3u * d), cs, sn,
              buf(vit::Buf::Q, ge::kTpcDtBf16, {dp, h, t}), buf(vit::Buf::K, ge::kTpcDtBf16, {dp, h, t}),
              buf(vit::Buf::V, ge::kTpcDtBf16, {dp, h, t})};
    } else if (mode == 1) {
        ts = {buf(vit::Buf::AttnPad, ge::kTpcDtBf16, {dp, h, t}), zero, cs, sn, buf(vit::Buf::Attn, ge::kTpcDtBf16, {d, t}),
              zero, zero};
    } else {
        ts = {buf(vit::Buf::X, ge::kTpcDtBf16, {d, t}), buf(vit::Buf::GatherIdx, ge::kTpcDtInt32, {op.rows}), cs, sn,
              buf(vit::Buf::MergeIn, ge::kTpcDtBf16, {d, op.rows}), zero, zero};
    }
    std::vector<uint32_t> srfs;
    for (int i = 0; i < 5; ++i) srfs.push_back(uint32_t(op.srf[size_t(i)]));
    return tpc_params(kernel(vit::Kernel::AttnLayout), std::move(ts), std::move(srfs), op.index_space);
}

template <class Dev>
ge::TpcLaunchParams CardBackend<Dev>::resnorm(const vit::Plan& plan, const vit::Op& op) const {
    const vit::Config& c = plan.cfg;
    const uint32_t t = plan.tokens, d = uint32_t(c.dim);
    const ge::BlockTpcTensor pos = c.pos_grid > 0 ? buf(vit::Buf::Pos, ge::kTpcDtFp32, {d, t}) : vec("", 1u);
    std::vector<ge::BlockTpcTensor> ts = {buf(vit::Buf::H, ge::kTpcDtFp32, {d, t}), buf(vit::Buf::Y, ge::kTpcDtBf16, {d, t}),
                                          vec(op.bias, d), pos, vec(op.gamma, d), vec(op.beta, d),
                                          buf(vit::Buf::X, ge::kTpcDtBf16, {d, t})};
    std::vector<uint32_t> srfs = {uint32_t(op.srf[0]), uint32_t(op.srf[1]), f2u(op.eps)};
    return tpc_params(kernel(vit::Kernel::ResidualNorm), std::move(ts), std::move(srfs), op.index_space);
}

template <class Dev>
ge::TpcLaunchParams CardBackend<Dev>::params(const vit::Plan& plan, const vit::Op& op) const {
    if (op.kernel == vit::Kernel::AttnLayout) return layout(plan, op);
    if (op.kernel == vit::Kernel::ResidualNorm) return resnorm(plan, op);
    const uint32_t rows = op.rows, cols = op.cols;
    if (op.kernel == vit::Kernel::Gelu) {
        const ge::BlockTpcTensor x = buf(op.in, ge::kTpcDtBf16, {cols, rows});
        return tpc_params(kernel(vit::Kernel::Gelu), {x, vec(op.bias, cols), x},
                          {uint32_t(op.srf[0]), uint32_t(op.srf[1])}, op.index_space);
    }
    if (op.kernel == vit::Kernel::SwiGlu) {
        return tpc_params(kernel(vit::Kernel::SwiGlu),
                          {buf(op.in, ge::kTpcDtBf16, {2u * cols, rows}), buf(op.out, ge::kTpcDtBf16, {cols, rows})},
                          {f2u(1.0f), f2u(0.0f), f2u(0.0f), 0u}, op.index_space);
    }
    throw std::runtime_error("qwen vision: unknown kernel in op " + op.name);
}

// ======================= tower =======================
template <class Dev>
class Tower {
public:
    explicit Tower(Dev& dev, bool unlink_pixels = true)
        : dev_(dev), cache_(env_size("BANZ_VISION_CACHE_MB", 4096u) << 20), unlink_(unlink_pixels) {}
    ~Tower() = default;  // device memory goes with the card at teardown; release() frees it earlier
    Tower(const Tower&) = delete;
    Tower& operator=(const Tower&) = delete;

    bool load(const std::string& dir, std::string& err);
    void release();
    bool ready() const { return ready_; }
    const vit::Config& config() const { return cfg_; }
    uint64_t hbm_bytes() const { return weights_.bytes() + code_.bytes + ws_.bytes; }
    uint64_t kernel_va(vit::Kernel k) const { return kern_[size_t(k) - 1u].va; }
    size_t runs() const { return runs_; }
    vit::EmbedCache& cache() { return cache_; }
    // Projected rows of an image (digest cache, else the pixels file and one ViT run). The pixels file is
    // removed once the rows are known (the server writes it again for every request that needs it).
    vit::EmbedCache::Rows encode(const qvis::Image& im, std::string& err);
    // Startup oracle: runs the pack's oracle image (oracle.cfg "grid_h grid_w", oracle.patches.f32) and compares
    // the rows with the CPU fp32 reference (oracle.rows.f32). False when files are missing or the rows miss it.
    bool self_check(const std::string& dir, std::string& report);

private:
    bool load_kernels(const std::string& dir, std::string& err);
    bool ensure_workspace(uint64_t bytes, std::string& err);
    const vit::Plan* plan_for(vit::Grid g, std::string& err);
    Offsets layout(const vit::Plan& plan) const;
    bool read_patches(const qvis::Image& im, const vit::Plan& plan, std::vector<uint16_t>& out, std::string& err) const;
    bool upload_inputs(const vit::Plan& plan, const Offsets& off, const std::vector<uint16_t>& patches);
    vit::EmbedCache::Rows run(const vit::Plan& plan, const std::vector<uint16_t>& patches, std::string& err);

    Dev& dev_;
    vit::Config cfg_;
    ge::MmeDescriptorCache bake_;
    std::map<ge::MmeShapeKey, ge::MmeDescriptorTemplate> tmpl_;
    Weights weights_;
    ge::HbmAlloc code_{}, ws_{};
    std::array<Kern, 4> kern_{};
    std::map<std::pair<int, int>, vit::Plan> plans_;
    vit::EmbedCache cache_;
    bool unlink_ = true, ready_ = false;
    size_t runs_ = 0;
};

template <class Dev>
bool Tower<Dev>::load_kernels(const std::string& dir, std::string& err) {
    std::vector<std::pair<size_t, ge::TpcKernelImage>> imgs;
    uint64_t total = 0;
    for (size_t i = 0; i < 4u; ++i) {
        const std::string path = dir + "/" + kKernelNames[i] + ".o";
        if (i == 3u && !file_exists(path)) continue;  // swiglu is only for swiglu towers
        auto img = ge::load_tpc_elf_text(path, kKernelNames[i], /*reject_rodata=*/true);
        if (!img || img->raw_size >= 65536u || img->special_function_used != 0u) {
            err = "qwen vision: TPC ELF gate failed for " + path;
            return false;
        }
        total += align_up(img->text_bytes.size());
        imgs.emplace_back(i, std::move(*img));
    }
    std::vector<uint8_t> host(size_t(total), 0u);
    uint64_t off = 0;
    for (const auto& [i, img] : imgs) {
        std::memcpy(host.data() + off, img.text_bytes.data(), img.text_bytes.size());
        off += align_up(img.text_bytes.size());
    }
    if (!dev_.alloc(total, code_, err) || !dev_.h2d(code_.dev_va, host.data(), total)) return false;
    off = 0;
    for (const auto& [i, img] : imgs) {
        kern_[i] = Kern{code_.dev_va + off, fnv1a(img.text_bytes.data(), img.text_bytes.size())};
        off += align_up(img.text_bytes.size());
    }
    dev_.icache_invalidate();
    return true;
}

template <class Dev>
bool Tower<Dev>::ensure_workspace(uint64_t bytes, std::string& err) {
    if (ws_.valid() && ws_.bytes >= bytes) return true;
    dev_.release(ws_);
    return dev_.alloc(align_up(bytes), ws_, err);
}

template <class Dev>
bool Tower<Dev>::load(const std::string& dir, std::string& err) {
    try {
        cfg_ = vit::load_config(dir + "/vit.cfg");
        cfg_.max_tokens = uint32_t(env_size("BANZ_VISION_MAX_PATCHES", cfg_.max_tokens));
    } catch (const std::exception& e) {
        err = std::string("qwen vision: ") + e.what();
        return false;
    }
    if (!bake_.load_binary(dir + "/" + kBakeFile)) {
        err = "qwen vision: cannot load the ViT MME bake " + dir + "/" + kBakeFile;
        return false;
    }
    size_t lacking = 0;
    const std::vector<ge::MmeShapeKey> need = vit::required_shapes(cfg_);
    for (const ge::MmeShapeKey& k : need) lacking += bake_.lookup(k).has_value() ? 0u : 1u;
    if (lacking != 0u) {
        err = "qwen vision: the ViT bake lacks " + std::to_string(lacking) + " of " + std::to_string(need.size()) +
              " required shapes (rebake " + dir + "/" + kBakeFile + ")";
        return false;
    }
    if (!load_kernels(dir, err) || !weights_.load(dev_, dir, cfg_, err)) return false;
    const int m = std::max(1, cfg_.merge);
    const vit::Grid worst{m, int(cfg_.max_tokens) / m / m * m};
    try {
        const vit::Plan wp = vit::build_plan(cfg_, worst, &bake_, [&](const std::string& n) { return weights_.has(n); });
        if (!wp.ok()) {
            err = "qwen vision: the ViT bake lacks " + std::to_string(wp.missing.size()) + " shapes for " + dir;
            return false;
        }
        if (!ensure_workspace(wp.workspace_bytes(), err)) return false;
    } catch (const std::exception& e) {
        err = std::string("qwen vision: ") + e.what();
        return false;
    }
    ready_ = true;
    return true;
}

template <class Dev>
void Tower<Dev>::release() {
    weights_.release(dev_);
    dev_.release(code_);
    dev_.release(ws_);
    kern_ = {};
    plans_.clear();
    ready_ = false;
}

template <class Dev>
const vit::Plan* Tower<Dev>::plan_for(vit::Grid g, std::string& err) {
    const auto key = std::make_pair(g.n_h, g.n_w);
    auto it = plans_.find(key);
    if (it != plans_.end()) return &it->second;
    try {
        vit::Plan p = vit::build_plan(cfg_, g, &bake_, [&](const std::string& n) { return weights_.has(n); });
        if (!p.ok()) {
            err = "qwen vision: the ViT bake lacks shapes for grid " + std::to_string(g.n_h) + "x" + std::to_string(g.n_w);
            return nullptr;
        }
        if (!ensure_workspace(p.workspace_bytes(), err)) return nullptr;
        if (plans_.size() >= 64u) plans_.clear();
        return &plans_.emplace(key, std::move(p)).first->second;
    } catch (const std::exception& e) {
        err = std::string("qwen vision: ") + e.what();
        return nullptr;
    }
}

template <class Dev>
Offsets Tower<Dev>::layout(const vit::Plan& plan) const {
    Offsets off{};
    uint64_t cur = ws_.dev_va;
    for (const vit::BufSpec& s : plan.buffers) {
        off[size_t(s.id)] = cur;
        cur += align_up(s.bytes());
    }
    return off;
}

// Patch rows come as F32 (converted here) or as BF16 the server already rounded with the same RNE (.bf16),
// so both give the same ViT input. No file means the server counted on this card's digest cache.
template <class Dev>
bool Tower<Dev>::read_patches(const qvis::Image& im, const vit::Plan& plan, std::vector<uint16_t>& out,
                              std::string& err) const {
    if (im.pixels_path.empty()) {
        err = std::string(kNotCached) + " for image " + im.digest.substr(0, 12) +
              " and the request sent no pixels file (the server sends it again on the next request)";
        return false;
    }
    const bool bf16 = im.pixels_path.size() > 5u && im.pixels_path.compare(im.pixels_path.size() - 5u, 5u, ".bf16") == 0;
    const uint64_t n = uint64_t(plan.tokens) * uint64_t(cfg_.patch_in()), want = n * (bf16 ? 2u : 4u);
    std::ifstream f(im.pixels_path, std::ios::binary | std::ios::ate);
    if (!f) {
        err = "qwen vision: image rows file " + im.pixels_path + " is missing (resend the request)";
        return false;
    }
    if (uint64_t(f.tellg()) != want) {
        err = "qwen vision: " + im.pixels_path + " holds " + std::to_string(uint64_t(f.tellg())) + " bytes, want " +
              std::to_string(want) + " for grid " + std::to_string(im.grid_h) + "x" + std::to_string(im.grid_w);
        return false;
    }
    f.seekg(0);
    out.resize(size_t(n));
    std::vector<float> rows(bf16 ? 0u : static_cast<size_t>(n));
    char* dst = bf16 ? reinterpret_cast<char*>(out.data()) : reinterpret_cast<char*>(rows.data());
    if (!f.read(dst, std::streamsize(want))) {
        err = "qwen vision: short read of " + im.pixels_path;
        return false;
    }
    for (size_t i = 0; i < rows.size(); ++i) out[i] = f32_to_bf16(rows[i]);
    return true;
}

template <class Dev>
bool Tower<Dev>::upload_inputs(const vit::Plan& plan, const Offsets& off, const std::vector<uint16_t>& patches) {
    if (!dev_.h2d(off[size_t(vit::Buf::Patches)], patches.data(), patches.size() * 2u)) return false;
    if (cfg_.pos_grid > 0) {
        const std::vector<float> pos = vit::pos_rows(cfg_, plan.grid, weights_.pos().data());
        if (!dev_.h2d(off[size_t(vit::Buf::Pos)], pos.data(), pos.size() * 4u)) return false;
    }
    std::vector<float> cs, sn;
    vit::rope_tables(cfg_, plan.grid, cs, sn);
    if (!dev_.h2d(off[size_t(vit::Buf::Cos)], cs.data(), cs.size() * 4u)) return false;
    if (!dev_.h2d(off[size_t(vit::Buf::Sin)], sn.data(), sn.size() * 4u)) return false;
    if (cfg_.proj != vit::Proj::Unfold) return true;
    const std::vector<int32_t> idx = vit::unfold_index(cfg_, plan.grid);
    return dev_.h2d(off[size_t(vit::Buf::GatherIdx)], idx.data(), idx.size() * 4u);
}

template <class Dev>
vit::EmbedCache::Rows Tower<Dev>::run(const vit::Plan& plan, const std::vector<uint16_t>& patches, std::string& err) {
    const Offsets off = layout(plan);
    if (!upload_inputs(plan, off, patches)) {
        err = "qwen vision: input upload failed";
        return nullptr;
    }
    try {
        CardBackend<Dev> be(dev_, weights_, kern_, off, bake_, tmpl_);
        vit::run_plan(plan, be);
    } catch (const std::exception& e) {
        err = e.what();
        return nullptr;
    }
    auto rows = std::make_shared<std::vector<uint16_t>>(size_t(plan.merged) * size_t(cfg_.lm_dim));
    if (!dev_.d2h(rows->data(), off[size_t(vit::Buf::Out)], rows->size() * 2u)) {
        err = "qwen vision: output read failed";
        return nullptr;
    }
    ++runs_;
    return rows;
}

template <class Dev>
vit::EmbedCache::Rows Tower<Dev>::encode(const qvis::Image& im, std::string& err) {
    if (!ready_) {
        err = "qwen vision: the ViT tower is not loaded (see the runner log at start)";
        return nullptr;
    }
    vit::EmbedCache::Rows rows = cache_.get(im.digest);
    if (!rows) {
        const vit::Plan* plan = plan_for(vit::Grid{int(im.grid_h), int(im.grid_w)}, err);
        std::vector<uint16_t> patches;
        if (plan == nullptr || !read_patches(im, *plan, patches, err)) return nullptr;
        if (plan->merged != im.len) {
            err = "qwen vision: image span len " + std::to_string(im.len) + " != ViT rows " + std::to_string(plan->merged);
            return nullptr;
        }
        rows = run(*plan, patches, err);
        if (!rows) return nullptr;
        cache_.put(im.digest, rows);
    }
    if (unlink_) (void)qvis::ack_pixels(im.pixels_path);  // the server's read ack (a failed delete is logged)
    return rows;
}

// ======================= startup oracle =======================
inline constexpr double kOracleMinCosine = 0.999;
inline constexpr double kOracleMaxAbsFrac = 0.05;  // of the reference's largest magnitude

inline bool read_f32_file(const std::string& path, size_t n, std::vector<float>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f || uint64_t(f.tellg()) != uint64_t(n) * 4u) return false;
    f.seekg(0);
    out.resize(n);
    return bool(f.read(reinterpret_cast<char*>(out.data()), std::streamsize(n * 4u)));
}

struct OracleCompare {
    double cosine = 0.0, max_abs = 0.0, ref_absmax = 0.0;
    bool pass() const { return cosine >= kOracleMinCosine && max_abs <= kOracleMaxAbsFrac * ref_absmax; }
};

inline OracleCompare compare_rows(const std::vector<uint16_t>& got, const std::vector<float>& ref) {
    OracleCompare c;
    double dot = 0.0, gg = 0.0, rr = 0.0;
    for (size_t i = 0; i < ref.size() && i < got.size(); ++i) {
        const double g = bf16_to_f32(got[i]), r = ref[i], d = std::fabs(g - r);
        dot += g * r;
        gg += g * g;
        rr += r * r;
        c.max_abs = (d > c.max_abs || std::isnan(d)) ? d : c.max_abs;
        c.ref_absmax = std::max(c.ref_absmax, std::fabs(r));
    }
    c.cosine = (gg > 0.0 && rr > 0.0 && got.size() == ref.size()) ? dot / std::sqrt(gg * rr) : 0.0;
    return c;
}

template <class Dev>
bool Tower<Dev>::self_check(const std::string& dir, std::string& report) {
    std::ifstream cfg(dir + "/oracle.cfg");
    int gh = 0, gw = 0;
    if (!(cfg >> gh >> gw)) {
        report = "oracle.cfg missing or unreadable in " + dir + " (place the vision pack oracle files)";
        return false;
    }
    std::string err;
    const vit::Plan* plan = plan_for(vit::Grid{gh, gw}, err);
    std::vector<float> in, ref;
    if (plan == nullptr || !read_f32_file(dir + "/oracle.patches.f32", size_t(plan->tokens) * cfg_.patch_in(), in) ||
        !read_f32_file(dir + "/oracle.rows.f32", size_t(plan->merged) * cfg_.lm_dim, ref)) {
        report = "oracle files do not fit grid " + std::to_string(gh) + "x" + std::to_string(gw) + " " + err;
        return false;
    }
    std::vector<uint16_t> patches(in.size());
    for (size_t i = 0; i < in.size(); ++i) patches[i] = f32_to_bf16(in[i]);
    const vit::EmbedCache::Rows rows = run(*plan, patches, err);
    if (!rows) {
        report = "oracle run failed: " + err;
        return false;
    }
    const OracleCompare c = compare_rows(*rows, ref);
    char buf[200];
    std::snprintf(buf, sizeof(buf), "oracle %dx%d vs CPU fp32: cosine %.6f, max abs %.4g of %.4g, verdict=%s", gh, gw,
                  c.cosine, c.max_abs, c.ref_absmax, c.pass() ? "PASS" : "FAIL");
    report = buf;
    return c.pass();
}

// ======================= per-slot image rows and the prefill splice =======================
class SlotImages {
public:
    void init(uint32_t slots) { slots_.assign(slots, Slot{}); }
    // Keeps the rows of a slot's images; every image token must hold the same pad id (the server's image_pad).
    bool set(uint32_t slot, const std::vector<int32_t>& ids, const std::vector<qvis::Image>& imgs,
             std::vector<vit::EmbedCache::Rows> rows, uint32_t lm_dim, std::string& err);
    void clear(uint32_t slot) {
        if (slot < slots_.size()) slots_[slot] = Slot{};
    }
    // Copies the image rows of chunk [p0, p0 + T) of a slot into embed rows row_base.. (BF16 [rows, lm_dim]).
    // Rows whose tokens are not the pad id are left alone (the chunk is not this slot's image prompt).
    template <class H2d>
    bool splice(uint32_t slot, uint32_t p0, const int32_t* toks, uint32_t T, uint32_t row_base, uint64_t embed_va,
                H2d&& h2d) const;
    size_t skipped() const { return skipped_; }

private:
    struct Slot {
        std::vector<qvis::Image> imgs;
        std::vector<vit::EmbedCache::Rows> rows;
        int32_t pad = 0;
        uint32_t lm_dim = 0;
    };
    std::vector<Slot> slots_;
    mutable size_t skipped_ = 0;
};

inline bool SlotImages::set(uint32_t slot, const std::vector<int32_t>& ids, const std::vector<qvis::Image>& imgs,
                            std::vector<vit::EmbedCache::Rows> rows, uint32_t lm_dim, std::string& err) {
    if (slot >= slots_.size()) {
        err = "qwen vision: slot " + std::to_string(slot) + " out of range";
        return false;
    }
    slots_[slot] = Slot{};
    if (imgs.empty()) return true;
    if (rows.size() != imgs.size() || qvis::validate(imgs, ids.size()).size() != 0u) {
        err = "qwen vision: image spans and ViT rows do not match the prompt";
        return false;
    }
    const int32_t pad = ids[imgs.front().start];
    for (size_t i = 0; i < imgs.size(); ++i) {
        const qvis::Image& im = imgs[i];
        const bool sized = rows[i] && rows[i]->size() == size_t(im.len) * lm_dim;
        const auto first = ids.begin() + std::ptrdiff_t(im.start);
        if (!sized || std::any_of(first, first + std::ptrdiff_t(im.len), [&](int32_t t) { return t != pad; })) {
            err = "qwen vision: image " + std::to_string(i) + " span must hold only the image pad id and match its ViT rows";
            return false;
        }
    }
    slots_[slot] = Slot{imgs, std::move(rows), pad, lm_dim};
    return true;
}

template <class H2d>
bool SlotImages::splice(uint32_t slot, uint32_t p0, const int32_t* toks, uint32_t T, uint32_t row_base,
                        uint64_t embed_va, H2d&& h2d) const {
    if (slot >= slots_.size() || slots_[slot].imgs.empty()) return true;
    const Slot& s = slots_[slot];
    const uint64_t row_bytes = uint64_t(s.lm_dim) * 2u;
    for (const qvis::SpliceRun& r : qvis::splice_runs(s.imgs, p0, T)) {
        if (std::any_of(toks + r.chunk_row, toks + r.chunk_row + r.count, [&](int32_t t) { return t != s.pad; })) {
            ++skipped_;
            continue;
        }
        const uint16_t* src = s.rows[r.image]->data() + size_t(r.image_row) * s.lm_dim;
        if (!h2d(embed_va + uint64_t(row_base + r.chunk_row) * row_bytes, src, uint64_t(r.count) * row_bytes)) return false;
    }
    return true;
}

}  // namespace banz::qvit
