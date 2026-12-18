// banz::binders layer 2: tensor descriptors, named argument tables, the packer, the launch blob and
// the runners' index-space box choosers. See banz/kernel_binders.hpp.
#include "banz/kernel_binders.hpp"

#include <algorithm>
#include <climits>
#include <cstring>

namespace banz::binders {
namespace {

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

TensorArg make_nd(uint64_t va, ge::TpcTensorDataType dt, uint32_t last_dim, std::array<uint32_t, 5> size,
                  std::array<uint32_t, 5> stride, bool bypass_l0) noexcept {
    TensorArg t;
    t.va        = va;
    t.dtype     = dt;
    t.last_dim  = last_dim;
    t.size      = size;
    t.stride    = stride;
    t.bypass_l0 = bypass_l0;
    return t;
}

bool scalar_fits(ArgType want, ArgType have) noexcept {
    if (want == ArgType::Float || have == ArgType::Float) return want == have;
    return true; // int and unsigned int share the 32-bit SRF; runners pass both as uint32_t
}

struct PackState {
    const KernelArgLayout& layout;
    const ArgTable&        args;
    uint32_t               tensor_pos = 0u;
    uint32_t               scalar_pos = 0u;
    bool                   tensor_gap = false; // a tensor argument was left unset
    bool                   scalar_gap = false;
};

bool pack_tensor(PackState& st, const KernelArg& a, ge::TpcLaunchParams& out, std::string* err) {
    const uint32_t pos = st.tensor_pos++;
    const auto it      = st.args.tensors().find(a.name);
    const bool allowed = pos < st.args.tensor_limit();
    if (it == st.args.tensors().end()) {
        if (allowed) {
            return fail(err, st.layout.kernel + ": tensor argument '" + a.name + "' (#" + std::to_string(pos) +
                                 ") not set; set it or drop the tail with max_tensors()");
        }
        st.tensor_gap = true;
        return true;
    }
    if (!allowed || st.tensor_gap) {
        return fail(err, st.layout.kernel + ": tensor argument '" + a.name + "' is past max_tensors(" +
                             std::to_string(st.args.tensor_limit()) + ")");
    }
    if (it->second.va == 0ull) return fail(err, st.layout.kernel + ": tensor '" + a.name + "' has a null VA");
    out.tensors.push_back(to_block(it->second));
    return true;
}

bool pack_scalar(PackState& st, const KernelArg& a, ge::TpcLaunchParams& out, std::string* err) {
    const uint32_t pos = st.scalar_pos++;
    const auto it      = st.args.scalars().find(a.name);
    const bool allowed = pos < st.args.scalar_limit();
    if (it == st.args.scalars().end()) {
        if (allowed) {
            return fail(err, st.layout.kernel + ": scalar argument '" + a.name + "' (" + arg_type_name(a.type) +
                                 ", SRF " + std::to_string(pos) + ") not set");
        }
        st.scalar_gap = true;
        return true;
    }
    if (!allowed || st.scalar_gap) {
        return fail(err, st.layout.kernel + ": scalar argument '" + a.name + "' is past max_scalars(" +
                             std::to_string(st.args.scalar_limit()) + ")");
    }
    if (!scalar_fits(a.type, it->second.type)) {
        return fail(err, st.layout.kernel + ": scalar '" + a.name + "' is " + arg_type_name(a.type) +
                             " in the kernel but was set as " + arg_type_name(it->second.type));
    }
    out.srfs.push_back(it->second.bits);
    return true;
}

bool check_known_names(const KernelArgLayout& layout, const ArgTable& args, std::string* err) {
    auto has = [&](const std::string& n, bool tensor) {
        return std::any_of(layout.args.begin(), layout.args.end(), [&](const KernelArg& a) {
            return a.name == n && (a.type == ArgType::Tensor) == tensor;
        });
    };
    for (const auto& [n, t] : args.tensors()) {
        if (!has(n, true)) return fail(err, layout.kernel + " has no tensor argument '" + n + "' (" + layout.source + ")");
    }
    for (const auto& [n, s] : args.scalars()) {
        if (!has(n, false)) return fail(err, layout.kernel + " has no scalar argument '" + n + "' (" + layout.source + ")");
    }
    return true;
}

void copy_space(const IndexSpace& s, ge::TpcLaunchParams& out) noexcept {
    for (size_t d = 0; d < 5u; ++d) {
        out.grid_size[d] = std::max(1u, s.grid[d]);
        out.box_size[d]  = std::max(1u, s.box[d]);
    }
}

// Best single-wave tiling search shared by both Qwen choosers (bonus off = banz_wy::balance_grid_2d).
void best_single_wave(uint32_t g0, uint32_t g1, uint32_t cap, bool bonus_on, uint32_t& b0, uint32_t& b1) noexcept {
    auto is_pow2 = [](uint32_t v) noexcept { return v > 0u && (v & (v - 1u)) == 0u; };
    uint64_t best_work = UINT64_MAX;
    int best_bonus = -1;
    uint32_t best_used = 0u;
    const uint32_t max_d1 = std::min(g1, cap);
    for (uint32_t d1 = 1u; d1 <= max_d1; ++d1) {
        const uint32_t tb1 = (g1 + d1 - 1u) / d1;
        const uint32_t act1 = (g1 + tb1 - 1u) / tb1;
        const uint32_t max_d0 = std::min(g0, cap / act1);
        if (max_d0 == 0u) continue;
        const uint32_t tb0 = (g0 + max_d0 - 1u) / max_d0;
        const uint32_t used = ((g0 + tb0 - 1u) / tb0) * act1;
        if (used > cap) continue;
        const uint64_t work = static_cast<uint64_t>(tb0) * tb1;
        const int bonus = !bonus_on ? 0
                                    : ((g0 % tb0 == 0u) ? 4 : 0) + ((g1 % tb1 == 0u) ? 4 : 0) +
                                          (is_pow2(tb1) ? 2 : 0) + (is_pow2(tb0) ? 1 : 0);
        const bool better = work < best_work ||
                            (work == best_work && (bonus > best_bonus || (bonus == best_bonus && used > best_used)));
        if (!better) continue;
        best_work = work;
        best_bonus = bonus;
        best_used = used;
        b0 = tb0;
        b1 = tb1;
    }
}

void glm_doubling(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1, uint32_t target) noexcept {
    b0 = 1u;
    b1 = 1u;
    uint32_t total = g0 * g1;
    while (total > target * 2u) {
        if ((g1 / b1) >= (g0 / b0) && b1 < g1) b1 = std::min(g1, b1 * 2u);
        else if (b0 < g0) b0 = std::min(g0, b0 * 2u);
        else break;
        total = ((g0 + b0 - 1u) / b0) * ((g1 + b1 - 1u) / b1);
    }
}

// banz_qwen4_p3::choose_boxes_2d_fast: power-of-2 row-coalesced split when it fills >= 2/3 of the wave.
bool qwen_pow2_split(uint32_t g0, uint32_t g1, uint32_t cap, uint32_t& b0, uint32_t& b1) noexcept {
    uint32_t pb0 = 1u, pb1 = 1u;
    for (;;) {
        const uint32_t a0 = (g0 + pb0 - 1u) / pb0;
        const uint32_t a1 = (g1 + pb1 - 1u) / pb1;
        if (static_cast<uint64_t>(a0) * a1 <= cap) break;
        const bool can0 = pb0 < g0;
        const bool can1 = pb1 < g1;
        if (!can0 && !can1) break;
        if (can1 && (!can0 || a1 >= a0)) pb1 = std::min(g1, pb1 * 2u);
        else pb0 = std::min(g0, pb0 * 2u);
    }
    const uint32_t used = ((g0 + pb0 - 1u) / pb0) * ((g1 + pb1 - 1u) / pb1);
    b0 = pb0;
    b1 = pb1;
    return used <= cap && used * 3u >= cap * 2u;
}

void qwen_fast(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1, uint32_t target) noexcept {
    g0 = std::max(1u, g0);
    g1 = std::max(1u, g1);
    const uint32_t cap = std::max(1u, target);
    b0 = 1u;
    b1 = 1u;
    if (static_cast<uint64_t>(g0) * g1 <= cap) return;
    if (g1 >= 2u && g1 <= 128u) {
        if (qwen_pow2_split(g0, g1, cap, b0, b1)) return;
        best_single_wave(g0, g1, cap, true, b0, b1);
        return;
    }
    b0 = g0;
    b1 = g1;
    best_single_wave(g0, g1, cap, false, b0, b1);
}

} // namespace

TensorArg tensor_nd(uint64_t va, ge::TpcTensorDataType dt, uint32_t last_dim, std::array<uint32_t, 5> size,
                    std::array<uint32_t, 5> stride) noexcept {
    return make_nd(va, dt, last_dim, size, stride, false);
}
TensorArg tensor_1d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, bool bypass_l0) noexcept {
    return make_nd(va, dt, 0u, {d0, 1u, 1u, 1u, 1u}, {1u, d0, 0u, 0u, 0u}, bypass_l0);
}
TensorArg tensor_2d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1) noexcept {
    return make_nd(va, dt, d1 > 1u ? 1u : 0u, {d0, d1, 1u, 1u, 1u}, {1u, d0, 0u, 0u, 0u}, false);
}
TensorArg tensor_2d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t s1) noexcept {
    return make_nd(va, dt, d1 > 1u ? 1u : 0u, {d0, d1, 1u, 1u, 1u}, {1u, s1, 0u, 0u, 0u}, false);
}
TensorArg tensor_3d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2) noexcept {
    return make_nd(va, dt, 2u, {d0, d1, d2, 1u, 1u}, {1u, d0, d0 * d1, 0u, 0u}, false);
}
TensorArg tensor_3d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                            uint32_t s1, uint32_t s2) noexcept {
    return make_nd(va, dt, 2u, {d0, d1, d2, 1u, 1u}, {1u, s1, s2, 0u, 0u}, false);
}
TensorArg tensor_4d(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                    uint32_t d3) noexcept {
    return make_nd(va, dt, 3u, {d0, d1, d2, d3, 1u}, {1u, d0, d0 * d1, d0 * d1 * d2, 0u}, false);
}
TensorArg tensor_4d_strided(uint64_t va, ge::TpcTensorDataType dt, uint32_t d0, uint32_t d1, uint32_t d2,
                            uint32_t d3, uint32_t s1, uint32_t s2, uint32_t s3) noexcept {
    return make_nd(va, dt, 3u, {d0, d1, d2, d3, 1u}, {1u, s1, s2, s3, 0u}, false);
}

ge::BlockTpcTensor to_block(const TensorArg& t) noexcept {
    ge::BlockTpcTensor b{};
    b.base_addr_low  = static_cast<uint32_t>(t.va & 0xFFFFFFFFull);
    b.base_addr_high = static_cast<uint32_t>(t.va >> 32);
    b.tensor_config  = (static_cast<uint32_t>(t.dtype) & 0xFu) | (0x1Fu << 8) | ((t.last_dim & 0x7u) << 16) |
                      (t.bypass_l0 ? (1u << 25) : 0u);
    b.dim_0_size = t.size[0];
    b.dim_0_stride = t.stride[0];
    b.dim_1_size = t.size[1];
    b.dim_1_stride = t.stride[1];
    b.dim_2_size = t.size[2];
    b.dim_2_stride = t.stride[2];
    b.dim_3_size = t.size[3];
    b.dim_3_stride = t.stride[3];
    b.dim_4_size = t.size[4];
    b.dim_4_stride = t.stride[4];
    return b;
}

IndexSpace space3(std::array<uint32_t, 3> grid, std::array<uint32_t, 3> box) noexcept {
    IndexSpace s;
    for (size_t d = 0; d < 3u; ++d) {
        s.grid[d] = grid[d];
        s.box[d]  = box[d];
    }
    return s;
}

ArgTable& ArgTable::tensor(const std::string& name, const TensorArg& t) {
    tensors_[name] = t;
    return *this;
}
ArgTable& ArgTable::i32(const std::string& name, int32_t v) {
    scalars_[name] = ScalarArg{ArgType::Int, static_cast<uint32_t>(v)};
    return *this;
}
ArgTable& ArgTable::u32(const std::string& name, uint32_t v) {
    scalars_[name] = ScalarArg{ArgType::Uint, v};
    return *this;
}
ArgTable& ArgTable::f32(const std::string& name, float v) {
    scalars_[name] = ScalarArg{ArgType::Float, f2u(v)};
    return *this;
}
ArgTable& ArgTable::scalar(const std::string& name, const ScalarArg& s) {
    scalars_[name] = s;
    return *this;
}
ArgTable& ArgTable::space(const IndexSpace& s) {
    space_ = s;
    return *this;
}
ArgTable& ArgTable::max_tensors(uint32_t n) {
    tensor_limit_ = n;
    return *this;
}
ArgTable& ArgTable::max_scalars(uint32_t n) {
    scalar_limit_ = n;
    return *this;
}

bool pack_launch(const KernelArgLayout& layout, const ArgTable& args, const KernelImage& image,
                 ge::TpcLaunchParams& out, std::string* err) {
    if (image.text_va == 0ull) return fail(err, layout.kernel + ": kernel image has no text VA");
    if (!check_known_names(layout, args, err)) return false;
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = image.text_va;
    p.code_hash          = image.code_hash;
    p.small_vlm          = image.small_vlm;
    PackState st{layout, args};
    for (const auto& a : layout.args) {
        const bool ok = (a.type == ArgType::Tensor) ? pack_tensor(st, a, p, err) : pack_scalar(st, a, p, err);
        if (!ok) return false;
    }
    if (p.tensors.size() > kMaxTpcTensors || p.srfs.size() > kMaxTpcSrfs) {
        return fail(err, layout.kernel + ": more than 16 tensors or 32 SRFs");
    }
    copy_space(args.index_space(), p);
    out = std::move(p);
    return true;
}

bool bind_named(std::string_view kernel, const ArgTable& args, const KernelImage& image, ge::TpcLaunchParams& out,
                std::string* err, const LayoutRegistry* registry) {
    const LayoutRegistry& reg = registry ? *registry : LayoutRegistry::builtin();
    const KernelArgLayout* layout = reg.find(kernel);
    if (!layout) return fail(err, "no argument layout for kernel '" + std::string(kernel) + "' (no source parsed)");
    return pack_launch(*layout, args, image, out, err);
}

std::vector<uint8_t> packed_blob(const ge::TpcLaunchParams& p) {
    std::vector<uint8_t> blob;
    const auto put = [&blob](const void* src, size_t n) {
        const auto* b = static_cast<const uint8_t*>(src);
        blob.insert(blob.end(), b, b + n);
    };
    for (const auto& t : p.tensors) put(&t, sizeof(t));
    const auto nt = ge::make_tpc_non_tensor_desc(p.kernel_text_hbm_va, p.srfs.empty() ? nullptr : p.srfs.data(),
                                                 static_cast<uint32_t>(p.srfs.size()), p.small_vlm,
                                                 p.wr_rate_limit_rst_token, p.rd_rate_limit_rst_token);
    put(&nt, sizeof(nt));
    for (size_t d = 0; d < 5u; ++d) {
        const uint32_t v[3] = {p.base_cord[d], std::max(1u, p.grid_size[d]), std::max(1u, p.box_size[d])};
        put(v, sizeof(v));
    }
    return blob;
}

uint32_t f2u(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return b == 0u ? 0u : (a + b - 1u) / b;
}

void choose_boxes(BoxPolicy policy, uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,
                  uint32_t target_boxes) noexcept {
    if (policy == BoxPolicy::GlmDoubling) {
        glm_doubling(g0, g1, b0, b1, target_boxes);
    } else {
        qwen_fast(g0, g1, b0, b1, target_boxes);
    }
}

} // namespace banz::binders
