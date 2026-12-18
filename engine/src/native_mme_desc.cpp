// SPDX-License-Identifier: Apache-2.0
// Clean-Room Native Gaudi 2 MME Hardware Descriptor Compiler (`native_mme_desc.cpp`).
// Generates 182-dword (728-byte) Gaudi 2 MME descriptors across MME0..MME3 (2 Master/Slave
// pairs: engine_id 0..1) directly from mathematical GEMM/BGEMM shape parameters.

#include "banz/native_mme_desc.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ge {

namespace {

// Gaudi 2 MME descriptor dword layout indices: (reg_offset - 0x08) / 4.
inline constexpr uint32_t kDwBaseCout1Lo   = 0u;
inline constexpr uint32_t kDwBaseCout0Lo   = 2u;
inline constexpr uint32_t kDwBaseALo       = 4u;
inline constexpr uint32_t kDwBaseBLo       = 6u;
inline constexpr uint32_t kDwBrainsLo      = 8u;
inline constexpr uint32_t kDwBrainsHi      = 9u;
inline constexpr uint32_t kDwHeaderLo      = 10u;
inline constexpr uint32_t kDwHeaderHi      = 11u;
inline constexpr uint32_t kDwEusMaster     = 12u;
inline constexpr uint32_t kDwEusSlave      = 13u;
inline constexpr uint32_t kDwTensorA       = 14u;  // 22 dwords (14..35)
inline constexpr uint32_t kDwTensorB       = 36u;  // 22 dwords (36..57)
inline constexpr uint32_t kDwTensorC       = 58u;  // 22 dwords (58..79)
inline constexpr uint32_t kDwSyncObjBase   = 80u;  // 5 dwords (80..84)
inline constexpr uint32_t kDwSyncObjAddr0  = 81u;
inline constexpr uint32_t kDwAguInBase     = 85u;  // 5 ports x 2 (M/S) x 5 dims = 50 dwords (85..134)
inline constexpr uint32_t kDwSpatialM1A    = 135u;
inline constexpr uint32_t kDwSpatialM1B    = 136u;
inline constexpr uint32_t kDwAguOutBase    = 137u; // 2 ports x 2 (M/S) x 5 dims = 20 dwords (137..156)
inline constexpr uint32_t kDwSpatialM1Cout = 157u;
inline constexpr uint32_t kDwConvKernel    = 158u;
inline constexpr uint32_t kDwConvAssoc01   = 159u;
inline constexpr uint32_t kDwConvAssoc23   = 160u;
inline constexpr uint32_t kDwOuterLoop     = 161u;
inline constexpr uint32_t kDwNumIterM1     = 162u;
inline constexpr uint32_t kDwSbRepeat      = 163u;
inline constexpr uint32_t kDwFp8Bias       = 164u;
inline constexpr uint32_t kDwRateLimiter   = 165u;
inline constexpr uint32_t kDwUserData      = 166u;
inline constexpr uint32_t kDwPerfEvtIn     = 167u;
inline constexpr uint32_t kDwPerfEvtOut    = 168u;
inline constexpr uint32_t kDwPcu           = 169u;

// Verified Gaudi 2 EU routing control words per physical geometry.
inline constexpr uint32_t kEu2x2Master = 0x6f8d807du;
inline constexpr uint32_t kEu2x2Slave  = 0x6b0fc07du;
inline constexpr uint32_t kEu4xwMaster = 0x10759c3fu;
inline constexpr uint32_t kEu4xwSlave  = 0x10359cbfu;
inline constexpr uint32_t kEu4xhMaster = 0x114a0e3fu;
inline constexpr uint32_t kEu4xhSlave  = 0x110a0ebfu;
inline constexpr uint32_t kEu2x1Both   = 0x000d801du;
inline constexpr uint32_t kEu1x2Both   = 0x000a0e1fu;

// Verified Gaudi 2 SyncObject defaults (signalEn0 toggled on final K-split store).
inline constexpr uint32_t kSyncDw0Store    = 0x0001BF7Fu;
inline constexpr uint32_t kSyncDw0NoStore  = 0x0001BF3Fu;
inline constexpr uint32_t kSyncValIncOne   = 0x80000001u;

// Standard associated-dim encoding: (dimC << 6) | (dimB << 3) | dimA, with 5 = unused.
constexpr uint16_t pack_assoc(uint32_t da, uint32_t db, uint32_t dc) noexcept {
    return static_cast<uint16_t>(((dc & 7u) << 6) | ((db & 7u) << 3) | (da & 7u));
}

constexpr uint32_t div_ceil_u32(uint32_t a, uint32_t b) noexcept {
    return (b == 0u) ? 0u : ((a + b - 1u) / b);
}

constexpr uint32_t align_up_u32(uint32_t v, uint32_t align) noexcept {
    return (align == 0u) ? v : (((v + align - 1u) / align) * align);
}

// Builds balanced step counts summing to `total_steps` across `num_acts` activations
// (largest chunks first, matching Gaudi 2 recipe grid balancing).
std::vector<uint32_t> build_balanced_steps(uint32_t total_steps, uint32_t num_acts) {
    if (num_acts <= 1u || total_steps <= 1u) {
        return {std::max<uint32_t>(total_steps, 1u)};
    }
    const uint32_t acts = std::min<uint32_t>(num_acts, total_steps);
    const uint32_t base = total_steps / acts;
    const uint32_t rem  = total_steps % acts;
    std::vector<uint32_t> out;
    out.reserve(acts);
    for (uint32_t i = 0u; i < acts; ++i) {
        out.push_back(base + (i < rem ? 1u : 0u));
    }
    return out;
}

constexpr bool is_fp8_dtype(MmeDType dt) noexcept {
    return dt == MmeDType::FP8_143 || dt == MmeDType::FP8_152;
}

constexpr uint32_t input_port_elems(MmeDType dt) noexcept {
    // Gaudi 2 SB port width is 128 bytes: 128 elements for FP8, 64 elements for BF16/FP16/FP32.
    return is_fp8_dtype(dt) ? 128u : 64u;
}

constexpr uint32_t common_dim_align(MmeDType dt) noexcept {
    if (is_fp8_dtype(dt)) return 128u;
    if (dt == MmeDType::FP32) return 32u;
    return 64u;
}

constexpr uint32_t max_k_1d_sb_reuse(MmeDType dt) noexcept {
    // Gaudi 2 SB capacity per port supports up to 2752 BF16 elements (43 CLs x 64 rows),
    // scaling inversely with element byte width.
    if (is_fp8_dtype(dt)) return 5504u;
    if (dt == MmeDType::FP32) return 1376u;
    return 2752u;
}

constexpr uint8_t default_fp8_bias(MmeDType dt) noexcept {
    if (dt == MmeDType::FP8_143) return 7u;
    if (dt == MmeDType::FP8_152) return 15u;
    return 0u;
}

constexpr uint32_t u32_from_i32(int32_t v) noexcept {
    return static_cast<uint32_t>(v);
}

constexpr int32_t i32_from_u32(uint32_t v) noexcept {
    return static_cast<int32_t>(v);
}

void write_tensor(std::array<uint32_t, kGaudi2MmeDescDwords>& dw,
                  uint32_t base_dw,
                  const DecodedMmeTensor& t) noexcept {
    for (uint32_t i = 0; i < 5u; ++i) {
        dw[base_dw + i]      = t.valid_elements[i];
        dw[base_dw + 5u + i] = u32_from_i32(t.loop_stride[i]);
    }
    for (uint32_t i = 0; i < 4u; ++i) {
        dw[base_dw + 10u + i] = t.roi_size[i];
        dw[base_dw + 14u + i] = u32_from_i32(t.spatial_strides[i]);
        dw[base_dw + 18u + i] = u32_from_i32(t.start_offset[i]);
    }
}

DecodedMmeTensor read_tensor(const std::array<uint32_t, kGaudi2MmeDescDwords>& dw,
                             uint32_t base_dw) noexcept {
    DecodedMmeTensor t{};
    for (uint32_t i = 0; i < 5u; ++i) {
        t.valid_elements[i] = dw[base_dw + i];
        t.loop_stride[i]    = i32_from_u32(dw[base_dw + 5u + i]);
    }
    for (uint32_t i = 0; i < 4u; ++i) {
        t.roi_size[i]        = dw[base_dw + 10u + i];
        t.spatial_strides[i] = i32_from_u32(dw[base_dw + 14u + i]);
        t.start_offset[i]    = i32_from_u32(dw[base_dw + 18u + i]);
    }
    return t;
}

void set_agu_in(std::array<uint32_t, kGaudi2MmeDescDwords>& dw,
                uint32_t port,
                bool slave,
                int32_t d0, int32_t d1, int32_t d2, int32_t d3 = 0, int32_t d4 = 0) noexcept {
    const uint32_t base = kDwAguInBase + port * 10u + (slave ? 5u : 0u);
    dw[base + 0u] = u32_from_i32(d0);
    dw[base + 1u] = u32_from_i32(d1);
    dw[base + 2u] = u32_from_i32(d2);
    dw[base + 3u] = u32_from_i32(d3);
    dw[base + 4u] = u32_from_i32(d4);
}

void set_agu_out(std::array<uint32_t, kGaudi2MmeDescDwords>& dw,
                 uint32_t port,
                 bool slave,
                 int32_t d0, int32_t d1, int32_t d2, int32_t d3 = 0, int32_t d4 = 0) noexcept {
    const uint32_t base = kDwAguOutBase + port * 10u + (slave ? 5u : 0u);
    dw[base + 0u] = u32_from_i32(d0);
    dw[base + 1u] = u32_from_i32(d1);
    dw[base + 2u] = u32_from_i32(d2);
    dw[base + 3u] = u32_from_i32(d3);
    dw[base + 4u] = u32_from_i32(d4);
}

// Balanced K-split chunking matching Gaudi 2 common-dim alignment (64 BF16 / 128 FP8 / 32 FP32).
std::vector<uint32_t> build_k_chunks(uint32_t k, uint32_t max_k, uint32_t align) {
    if (k <= max_k || max_k == 0u) {
        return {k};
    }
    const uint32_t num_splits = div_ceil_u32(k, max_k);
    std::vector<uint32_t> chunks;
    chunks.reserve(num_splits);
    if (align > 0u && (k % align) == 0u) {
        const uint32_t total_units = k / align;
        const uint32_t base_units  = total_units / num_splits;
        const uint32_t rem_units   = total_units % num_splits;
        for (uint32_t i = 0; i < num_splits; ++i) {
            const uint32_t u = base_units + (i < rem_units ? 1u : 0u);
            chunks.push_back(u * align);
        }
    } else {
        const uint32_t base_k = k / num_splits;
        const uint32_t rem_k  = k % num_splits;
        for (uint32_t i = 0; i < num_splits; ++i) {
            chunks.push_back(base_k + (i < rem_k ? 1u : 0u));
        }
    }
    return chunks;
}

struct GeoProfile {
    MmeGeometry geo = MmeGeometry::Sym2x2_W;
    uint32_t m_step = 256u;
    uint32_t n_step = 512u;
    uint32_t b_step = 1u;
    bool     tiny_double_accum   = false; // Small2x1 with N<=64, M<=64, B==1
    bool     wide4x1_batch2x     = false; // Wide4x1 with B>1 and N<=512
    bool     wide4x1_single_pair = false; // Wide4x1 independent single engine (n_step=512, eng_col=0, B==1)
};

GeoProfile build_geo_profile(MmeGeometry geo, const MmeShapeKey& key, bool single_engine_independent = false) noexcept {
    GeoProfile p{};
    p.geo = geo;
    const uint32_t B = (key.batch == 0u) ? 1u : key.batch;
    switch (geo) {
        case MmeGeometry::Sym2x2_W:
            p.m_step = 256u;
            p.n_step = 512u;
            p.b_step = 1u;
            break;
        case MmeGeometry::Sym2x2_H:
            p.m_step = 512u;
            p.n_step = 256u;
            p.b_step = 1u;
            break;
        case MmeGeometry::Wide4x1:
            p.m_step = 128u;
            if (single_engine_independent && B == 1u) {
                p.n_step = 512u;
                p.b_step = 1u;
                p.wide4x1_single_pair = true;
            } else if (B > 1u && key.n <= 512u) {
                p.n_step = 512u;
                p.b_step = 2u;
                p.wide4x1_batch2x = true;
            } else {
                p.n_step = 1024u;
                p.b_step = 1u;
            }
            break;
        case MmeGeometry::Tall1x4:
            p.m_step = 1024u;
            p.n_step = 128u;
            p.b_step = 1u;
            break;
        case MmeGeometry::Small2x1_Bgemm4x:
            p.m_step = 128u;
            p.n_step = 128u;
            p.b_step = 4u;
            if (B == 1u && key.n <= 64u && key.m <= 64u) {
                p.tiny_double_accum = true;
                p.m_step = 64u;
                p.n_step = 64u;
                p.b_step = 8u;
            }
            break;
        case MmeGeometry::Sym2x2_Bgemm2x:
            p.m_step = 256u;
            p.n_step = 256u;
            p.b_step = 2u;
            break;
        case MmeGeometry::Tall1x2:
            p.m_step = 256u;
            p.n_step = 64u;
            p.b_step = 4u;
            break;
        case MmeGeometry::Auto:
            break;
    }
    return p;
}

// C row pitch (MmeShapeKey::c_row_stride). The compiler lays C out packed: element (row, col) at row * n + col, the
// B * m rows of a BGEMM stacked. A strided C keeps every column coordinate and moves each row to row * pitch, so an
// offset v = row * n + col becomes row * pitch + col. Dimension 0 (columns) of the C tensor and of each output AGU
// port stays as compiled; every outer field holds whole rows plus a column remainder and is remapped.
int64_t pitch_offset(int64_t v, uint32_t n, uint32_t pitch) noexcept {
    const int64_t mag = v < 0 ? -v : v;
    const int64_t out = (mag / n) * pitch + mag % n;
    return v < 0 ? -out : out;
}

template <typename T>
bool remap_pitch_field(T& field, uint32_t n, uint32_t pitch) noexcept {
    const int64_t out = pitch_offset(static_cast<int64_t>(field), n, pitch);
    if (out > std::numeric_limits<int32_t>::max() || out < std::numeric_limits<int32_t>::min()) return false;
    field = static_cast<T>(out);
    return true;
}

// The C tensor's row fields: valid elements and loop strides of dims 1..4, ROI of dims 1..3, spatial strides and
// start offsets (both name dims 1..4).
bool remap_c_tensor(std::array<uint32_t, kGaudi2MmeDescDwords>& dw, uint32_t n, uint32_t pitch) noexcept {
    DecodedMmeTensor t  = read_tensor(dw, kDwTensorC);
    bool             ok = true;
    for (uint32_t i = 1u; i < 5u; ++i) {
        ok = remap_pitch_field(t.valid_elements[i], n, pitch) && remap_pitch_field(t.loop_stride[i], n, pitch) && ok;
    }
    for (uint32_t i = 0u; i < 4u; ++i) {
        ok = remap_pitch_field(t.spatial_strides[i], n, pitch) && remap_pitch_field(t.start_offset[i], n, pitch) && ok;
        ok = (i == 0u || remap_pitch_field(t.roi_size[i], n, pitch)) && ok;
    }
    write_tensor(dw, kDwTensorC, t);
    return ok;
}

// Dims 1..4 of both output AGU ports, master and slave (dim 0 is the column offset).
bool remap_agu_out(std::array<uint32_t, kGaudi2MmeDescDwords>& dw, uint32_t n, uint32_t pitch) noexcept {
    bool ok = true;
    for (uint32_t slot = 0u; slot < 4u; ++slot) {
        for (uint32_t d = 1u; d < 5u; ++d) {
            uint32_t& word = dw[kDwAguOutBase + slot * 5u + d];
            int32_t   v    = i32_from_u32(word);
            ok             = remap_pitch_field(v, n, pitch) && ok;
            word           = u32_from_i32(v);
        }
    }
    return ok;
}

// Moves C rows to key.c_pitch() in every descriptor of `descs`; a packed or one row key is left exactly as compiled.
bool apply_c_row_pitch(const MmeShapeKey& key, std::vector<MmeEngineDesc>& descs, std::string& err) {
    if (!key.c_strided()) return true;
    for (MmeEngineDesc& d : descs) {
        if (!remap_c_tensor(d.dwords, key.n, key.c_pitch()) || !remap_agu_out(d.dwords, key.n, key.c_pitch())) {
            err = "C row pitch " + std::to_string(key.c_pitch()) + " overflows the 32-bit Gaudi 2 MME C coordinates";
            return false;
        }
    }
    return true;
}

} // namespace

uint8_t gaudi2_mme_hw_dtype(MmeDType dt) noexcept {
    switch (dt) {
        case MmeDType::FP16:    return 8u;
        case MmeDType::BF16:    return 9u;
        case MmeDType::FP32:    return 10u;
        case MmeDType::FP8_143: return 12u;
        case MmeDType::FP8_152: return 13u;
    }
    return 9u;
}

uint32_t gaudi2_mme_dtype_bytes(MmeDType dt) noexcept {
    switch (dt) {
        case MmeDType::FP8_143:
        case MmeDType::FP8_152:
            return 1u;
        case MmeDType::BF16:
        case MmeDType::FP16:
            return 2u;
        case MmeDType::FP32:
            return 4u;
    }
    return 2u;
}

const char* mme_geometry_name(MmeGeometry geo) noexcept {
    switch (geo) {
        case MmeGeometry::Auto:             return "Auto";
        case MmeGeometry::Sym2x2_W:         return "Sym2x2_W";
        case MmeGeometry::Sym2x2_H:         return "Sym2x2_H";
        case MmeGeometry::Wide4x1:          return "Wide4x1";
        case MmeGeometry::Tall1x4:          return "Tall1x4";
        case MmeGeometry::Small2x1_Bgemm4x: return "Small2x1_Bgemm4x";
        case MmeGeometry::Sym2x2_Bgemm2x:   return "Sym2x2_Bgemm2x";
        case MmeGeometry::Tall1x2:          return "Tall1x2";
    }
    return "Unknown";
}

MmeGeometry select_gaudi2_mme_geometry(const MmeShapeKey& key) noexcept {
    const uint32_t M = key.m;
    const uint32_t N = key.n;
    const uint32_t B = (key.batch == 0u) ? 1u : key.batch;

    if (B > 1u) {
        if (N <= 128u && M <= 128u) {
            return MmeGeometry::Small2x1_Bgemm4x;
        }
        if (N <= 256u && M <= 256u) {
            return MmeGeometry::Sym2x2_Bgemm2x;
        }
        if (M <= 128u && N >= 257u) {
            return MmeGeometry::Wide4x1;
        }
        if (N <= 128u && M > 256u) {
            return MmeGeometry::Tall1x4;
        }
        if (N <= 256u && M > 256u) {
            return MmeGeometry::Sym2x2_H;
        }
    } else {
        // 2D GEMM small-shape specialisations matching Gaudi 2 MME Brain.
        if (N <= 64u && M > 128u && M <= 512u) {
            return MmeGeometry::Tall1x2;
        }
        if (N <= 128u && M <= 128u) {
            return MmeGeometry::Small2x1_Bgemm4x;
        }
        if (N <= 256u && M <= 256u) {
            return MmeGeometry::Sym2x2_Bgemm2x;
        }
    }

    // Step-count minimisation across the 4 primary 4-core geometries:
    //   2xw (256x512), 2xh (512x256), 4xw (128x1024), 4xh (1024x128).
    const uint64_t steps_2xw = static_cast<uint64_t>(div_ceil_u32(M, 256u)) * div_ceil_u32(N, 512u);
    const uint64_t steps_2xh = static_cast<uint64_t>(div_ceil_u32(M, 512u)) * div_ceil_u32(N, 256u);
    const uint64_t steps_4xw = static_cast<uint64_t>(div_ceil_u32(M, 128u)) * div_ceil_u32(N, 1024u);
    const uint64_t steps_4xh = static_cast<uint64_t>(div_ceil_u32(M, 1024u)) * div_ceil_u32(N, 128u);

    // For decode / short-M wide shapes (M <= 128, N > 512), 4xw strictly dominates.
    if (M <= 128u && N > 512u) {
        return MmeGeometry::Wide4x1;
    }

    MmeGeometry best = MmeGeometry::Sym2x2_W;
    uint64_t best_steps = steps_2xw;

    // Tie-break preference: 2xh over 2xw when N <= 256 and M > 256.
    if (steps_2xh < best_steps || (steps_2xh == best_steps && N <= 256u && M > 256u)) {
        best = MmeGeometry::Sym2x2_H;
        best_steps = steps_2xh;
    }
    if (steps_4xw < best_steps) {
        best = MmeGeometry::Wide4x1;
        best_steps = steps_4xw;
    }
    if (steps_4xh < best_steps) {
        best = MmeGeometry::Tall1x4;
    }
    return best;
}

static NativeMmeCompileResult compile_mme_impl(
    const MmeShapeKey& key,
    const NativeMmeOptions& opts, bool compact_tail, bool coalesce_wide = false) {
    NativeMmeCompileResult res{};
    if (key.m == 0u || key.k == 0u || key.n == 0u) {
        res.error = "Invalid GEMM shape: M, K, and N must all be > 0";
        return res;
    }
    if (key.c_row_stride != 0u && key.c_row_stride < key.n) {
        res.error = "C row pitch " + std::to_string(key.c_row_stride) + " is narrower than N " + std::to_string(key.n);
        return res;
    }
    if (key.batch_interleaved && key.trans_a != 0u) {
        res.error = "batch_interleaved BGEMM requires trans_a == 0";
        return res;
    }
    if (key.batch_interleaved && key.c_row_stride != 0u) {
        res.error = "batch_interleaved BGEMM cannot be combined with c_row_stride";
        return res;
    }
    if (key.a_row_stride != 0u) {
        if (key.a_row_stride < key.k) {
            res.error = "A row pitch " + std::to_string(key.a_row_stride) + " is narrower than K " + std::to_string(key.k);
            return res;
        }
        if (key.trans_a != 0u) {
            res.error = "a_row_stride requires trans_a == 0";
            return res;
        }
        if (key.batch_interleaved) {
            res.error = "a_row_stride cannot be combined with batch_interleaved";
            return res;
        }
        if (key.batch > 1u) {
            res.error = "a_row_stride requires batch == 1";
            return res;
        }
    }
    const uint32_t M = key.m;
    const uint32_t K = key.k;
    const uint32_t N = key.n;
    const uint32_t B = (key.batch == 0u) ? 1u : key.batch;

    const uint64_t a_mat = static_cast<uint64_t>(M) * K;
    const uint64_t b_mat = static_cast<uint64_t>(K) * N;
    const uint64_t c_mat = static_cast<uint64_t>(M) * N;
    // Three 32-bit factors can wrap even a 64-bit product. Check before
    // multiplying by the batch count or allocating any activation vectors.
    const uint64_t max_matrix = static_cast<uint64_t>(std::numeric_limits<int32_t>::max()) / B;
    if (a_mat > max_matrix || b_mat > max_matrix || c_mat > max_matrix) {
        res.error = "Tensor element count exceeds 32-bit Gaudi 2 MME coordinate range";
        return res;
    }
    const bool interleaved = key.is_batch_interleaved();
    const bool a_strided   = key.a_strided();
    const uint64_t a_row_stride   = a_strided
                                        ? static_cast<uint64_t>(key.a_pitch())
                                        : (interleaved ? static_cast<uint64_t>(B) * K : static_cast<uint64_t>(K));
    const uint64_t a_batch_stride = a_strided
                                        ? static_cast<uint64_t>(M) * a_row_stride
                                        : (interleaved ? static_cast<uint64_t>(K) : a_mat);
    const uint64_t a_tot = a_strided ? a_batch_stride : (a_mat * B);
    const uint64_t b_tot = b_mat * B;
    const uint64_t c_tot = c_mat * B;
    const uint64_t c_row_stride   = interleaved ? static_cast<uint64_t>(B) * N : static_cast<uint64_t>(N);
    const uint64_t c_batch_stride = interleaved ? static_cast<uint64_t>(N) : c_mat;

    MmeGeometry chosen_geo = (opts.geometry == MmeGeometry::Auto)
                                 ? select_gaudi2_mme_geometry(key)
                                 : opts.geometry;
    if (opts.single_engine_independent) {
        if (B != 1u) {
            res.error = "single_engine_independent requires batch == 1";
            return res;
        }
        if (opts.geometry == MmeGeometry::Auto) {
            chosen_geo = MmeGeometry::Wide4x1;
        } else if (chosen_geo != MmeGeometry::Wide4x1) {
            res.error = "single_engine_independent requires Wide4x1 (or Auto) geometry";
            return res;
        }
    }
    const GeoProfile prof = build_geo_profile(chosen_geo, key, opts.single_engine_independent);
    res.selected_geometry = chosen_geo;
    if (interleaved) {
        const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        const uint64_t max_rows = std::max<uint64_t>(align_up_u32(M, 16u), prof.m_step);
        const uint64_t max_batches = static_cast<uint64_t>(std::max(B, prof.b_step));
        if (max_rows > max_i32 / a_row_stride || max_rows > max_i32 / c_row_stride ||
            max_batches > max_i32 / a_batch_stride || max_batches > max_i32 / c_batch_stride) {
            res.error = "Interleaved BGEMM strides exceed 32-bit Gaudi 2 MME coordinate range";
            return res;
        }
    }
    if (a_strided) {
        const uint64_t max_i32 = static_cast<uint64_t>(std::numeric_limits<int32_t>::max());
        const uint64_t max_rows = std::max<uint64_t>(align_up_u32(M, 16u), prof.m_step);
        const uint64_t max_batches = static_cast<uint64_t>(std::max(B, prof.b_step));
        if (max_rows > max_i32 / a_row_stride || max_batches > max_i32 / a_batch_stride) {
            res.error = "A row pitch " + std::to_string(key.a_pitch()) + " exceeds 32-bit Gaudi 2 MME coordinate range";
            return res;
        }
    }

    const bool trans_a_hw = (key.trans_a == 0u);
    const bool trans_b_hw = (key.trans_b != 0u);
    const bool fp8_in     = is_fp8_dtype(key.dtype);
    const uint32_t P      = input_port_elems(key.dtype);

    // [W12-Audit P0-3] Fail closed on unverified transpose / FP8 AGU interleave modes
    // until their exact hardware AGU/interleave tables are golden-verified.
    if (key.trans_a != 0u &&
        (chosen_geo == MmeGeometry::Sym2x2_H || chosen_geo == MmeGeometry::Tall1x4)) {
        res.error = "Unsupported unverified Gaudi 2 MME config: trans_a != 0 on Sym2x2_H/Tall1x4";
        return res;
    }
    if (fp8_in && key.trans_a != 0u) {
        res.error = "Unsupported unverified Gaudi 2 MME config: FP8 input with trans_a != 0";
        return res;
    }
    if (fp8_in && chosen_geo == MmeGeometry::Tall1x4 && key.trans_b == 0u) {
        res.error = "Unsupported unverified Gaudi 2 MME config: FP8 Tall1x4 with trans_b == 0";
        return res;
    }

    const uint32_t m_steps_total = div_ceil_u32(M, prof.m_step);
    const uint32_t n_steps_total = div_ceil_u32(N, prof.n_step);
    const uint32_t b_steps_total = div_ceil_u32(B, prof.b_step);

    // Determine per-activation tiling steps, SB reuse mode, and balanced K-split chunks.
    const bool allow_reuse = opts.enable_sb_reuse && (B == 1u);
    const bool reuse_n_1d  = allow_reuse && (n_steps_total > 1u) && (m_steps_total == 1u || n_steps_total >= m_steps_total);
    const bool reuse_m_1d  = allow_reuse && !reuse_n_1d && (m_steps_total > 1u);
    const bool any_reuse_possible = reuse_n_1d || reuse_m_1d;

    // Compact prefill schedules use both scratch buffers. Keep legacy selection
    // unchanged unless a plan explicitly requests the compact layout.
    const bool tiled = compact_tail && allow_reuse && key.dtype == MmeDType::BF16 &&
        trans_a_hw && trans_b_hw && (M == 1024u || M == 2048u);
    const bool reverse_split = tiled && chosen_geo == MmeGeometry::Sym2x2_W &&
        K == 4096u && N == 1536u;
    const bool dual_split = reverse_split || (tiled && K > 2752u &&
        m_steps_total % 2u == 0 && n_steps_total % 2u == 0 &&
        (chosen_geo == MmeGeometry::Sym2x2_W || chosen_geo == MmeGeometry::Sym2x2_H));
    const bool short_k = tiled && K == 128u && N == 2048u &&
        chosen_geo == (M == 1024u ? MmeGeometry::Sym2x2_W : MmeGeometry::Sym2x2_H);
    const bool reverse = reverse_split || (short_k && M == 1024u);
    const bool stripe = tiled && chosen_geo == MmeGeometry::Sym2x2_H &&
        N == 4096u && K <= 2048u;
    const uint32_t k_limit = dual_split ? 1024u : (any_reuse_possible ? max_k_1d_sb_reuse(key.dtype) : K);
    const std::vector<uint32_t> k_chunks = build_k_chunks(K, k_limit, common_dim_align(key.dtype));
    const uint32_t num_k_splits = static_cast<uint32_t>(k_chunks.size());
    res.k_splits = num_k_splits;

    // Build balanced per-activation step vectors for B, M, and N.
    const uint32_t max_b_steps_act = std::min<uint32_t>(b_steps_total, 256u);
    std::vector<uint32_t> b_act_steps;
    for (uint32_t rem = b_steps_total; rem > 0u; ) {
        const uint32_t chunk = std::min<uint32_t>(rem, max_b_steps_act);
        b_act_steps.push_back(chunk);
        rem -= chunk;
    }

    std::vector<uint32_t> n_act_steps;
    if (reuse_n_1d) {
        if (num_k_splits > 1u) {
            // Accumulator-ring cap: at most 4 reused steps per K-split activation (balanced).
            const uint32_t n_acts = div_ceil_u32(n_steps_total, 4u);
            n_act_steps = build_balanced_steps(n_steps_total, n_acts);
        } else {
            // No K-split: 1 activation up to 7 steps, 2 activations at 8 steps, 3 balanced
            // activations for >= 9 steps (capped at 256 steps per conv loop byte).
            uint32_t n_acts = 1u;
            // Reuse A through the entire output width, keeping K and each dot
            // product intact. Restrict to full tiles validated on the device.
            if (prof.wide4x1_single_pair && n_steps_total <= 256u) {
                n_acts = 1u;
            } else if (coalesce_wide && chosen_geo == MmeGeometry::Wide4x1 &&
                M <= 32u && B == 1u && K == 2048u && (N == 8192u || N == 12288u) &&
                key.dtype == MmeDType::BF16 && key.out_dtype == MmeDType::BF16 &&
                !key.trans_a && key.trans_b) {
                n_acts = 1u;
            } else if (n_steps_total == 8u) {
                n_acts = 2u;
            } else if (n_steps_total >= 9u) {
                n_acts = std::max<uint32_t>(3u, div_ceil_u32(n_steps_total, 256u));
            }
            n_act_steps = build_balanced_steps(n_steps_total, n_acts);
        }
    } else {
        n_act_steps.assign(n_steps_total, 1u);
    }

    std::vector<uint32_t> m_act_steps;
    if (reuse_m_1d) {
        const uint32_t m_acts = div_ceil_u32(m_steps_total, 4u);
        m_act_steps = build_balanced_steps(m_steps_total, m_acts);
    } else {
        m_act_steps.assign(m_steps_total, 1u);
    }

    if (dual_split) {
        m_act_steps.assign(m_steps_total / 2u, 2u);
        n_act_steps = reverse ? std::vector<uint32_t>{2, 1}
                              : std::vector<uint32_t>(n_steps_total / 2u, 2u);
    } else if (short_k) {
        m_act_steps = reverse ? std::vector<uint32_t>{4} : std::vector<uint32_t>{2, 1, 1};
        n_act_steps = reverse ? std::vector<uint32_t>{2, 1, 1} : std::vector<uint32_t>{8};
    } else if (stripe && M == 2048u) {
        n_act_steps = {16};
        m_act_steps = {2, 1, 1};
    } else if (stripe) {
        n_act_steps = {8, 8};
    }

    // Precompute FP8 bias register (dw[164]): a=[3:0], b=[7:4], out=[12:8].
    const uint8_t bias_a   = (opts.fp8_bias_a != 0u)   ? opts.fp8_bias_a   : default_fp8_bias(key.dtype);
    const uint8_t bias_b   = (opts.fp8_bias_b != 0u)   ? opts.fp8_bias_b   : default_fp8_bias(key.dtype);
    const uint8_t bias_out = (opts.fp8_bias_out != 0u) ? opts.fp8_bias_out : default_fp8_bias(key.out_dtype);
    const uint32_t fp8_bias_reg =
        (static_cast<uint32_t>(bias_a) & 0xFu) |
        ((static_cast<uint32_t>(bias_b) & 0xFu) << 4) |
        ((static_cast<uint32_t>(bias_out) & 0x1Fu) << 8);

    // Precompute geometry-invariant EU routing, header bitfields, and AP brain byte.
    uint32_t eus_master = kEu2x2Master;
    uint32_t eus_slave  = kEu2x2Slave;
    uint8_t  agu_reads_a = 0x11u; // in0, in4
    uint8_t  agu_reads_b = 0x0Cu; // in2, in3
    bool     hx2 = false;
    bool     double_accums_inv = true;
    uint8_t  roll_accums = 0u;
    uint8_t  ap_brain = 0xC2u;

    switch (chosen_geo) {
        case MmeGeometry::Sym2x2_W:
        case MmeGeometry::Sym2x2_H:
        case MmeGeometry::Sym2x2_Bgemm2x:
            eus_master = kEu2x2Master;
            eus_slave  = kEu2x2Slave;
            agu_reads_a = 0x11u;
            agu_reads_b = 0x0Cu;
            hx2 = false;
            ap_brain = trans_a_hw ? 0xC2u : 0xC0u;
            break;
        case MmeGeometry::Wide4x1:
            eus_master = kEu4xwMaster;
            eus_slave  = kEu4xwSlave;
            agu_reads_a = 0x01u; // in0
            agu_reads_b = 0x1Eu; // in1..in4
            hx2 = false;
            ap_brain = trans_a_hw ? 0xC2u : 0xC0u;
            break;
        case MmeGeometry::Tall1x4:
            eus_master = kEu4xhMaster;
            eus_slave  = kEu4xhSlave;
            agu_reads_a = 0x1Eu; // in1..in4
            agu_reads_b = 0x01u; // in0
            hx2 = true;
            ap_brain = 0xC6u;
            break;
        case MmeGeometry::Small2x1_Bgemm4x:
            eus_master = kEu2x1Both;
            eus_slave  = kEu2x1Both;
            agu_reads_a = 0x11u; // in0, in4
            agu_reads_b = 0x0Cu; // in2, in3
            hx2 = true;
            if (prof.tiny_double_accum) {
                double_accums_inv = false;
                roll_accums = 1u;
                ap_brain = 0xC8u;
            } else {
                ap_brain = trans_a_hw ? 0xC2u : 0xC0u;
            }
            break;
        case MmeGeometry::Tall1x2:
            eus_master = kEu1x2Both;
            eus_slave  = kEu1x2Both;
            agu_reads_a = 0x1Eu;
            agu_reads_b = 0x01u;
            hx2 = true;
            ap_brain = 0xC6u;
            break;
        case MmeGeometry::Auto:
            break;
    }

    const uint8_t dt_in_hw  = gaudi2_mme_hw_dtype(key.dtype);
    const uint8_t dt_out_hw = gaudi2_mme_hw_dtype(key.out_dtype);

    // Loop associated-dimension words:
    //   loop 0 (N): dimA=5, dimB=(tb?1:0), dimC=0
    //   loop 1 (M): dimA=(ta?0:1), dimB=5, dimC=1
    //   loop 2 (B): dimA=dimB=dimC=2 when batch>1, else dimA=5,dimB=5,dimC=2
    //   loop 3:     unused (5,5,3)
    //   outer:      unused (5,5,4)
    const uint16_t assoc0 = pack_assoc(5u, trans_b_hw ? 1u : 0u, 0u);
    const uint16_t assoc1 = pack_assoc(trans_a_hw ? 1u : 0u, 5u, 1u);
    const uint16_t assoc2 = (B > 1u) ? pack_assoc(2u, 2u, 2u) : pack_assoc(5u, 5u, 2u);
    const uint16_t assoc3 = pack_assoc(5u, 5u, 3u);
    const uint16_t assoc_outer = pack_assoc(5u, 5u, 4u);

    MmeDescriptorTemplate tmpl{};
    tmpl.key               = key;
    tmpl.cout1_addr_lo_idx = static_cast<uint16_t>(kDwBaseCout1Lo);
    tmpl.c_addr_lo_idx     = static_cast<uint16_t>(kDwBaseCout0Lo);
    tmpl.a_addr_lo_idx     = static_cast<uint16_t>(kDwBaseALo);
    tmpl.b_addr_lo_idx     = static_cast<uint16_t>(kDwBaseBLo);
    tmpl.sob_addr_idx      = static_cast<uint16_t>(kDwSyncObjAddr0);

    uint16_t act_idx = 0u;

    // Helper emitting both engine_id=0 and engine_id=1 descriptors for a single tile activation.
    auto emit_activation = [&](uint32_t m_off, uint32_t m_steps_act,
                               uint32_t n_off, uint32_t n_steps_act,
                               uint32_t b_off, uint32_t b_steps_act,
                               uint32_t k_off, uint32_t k_tile,
                               bool accum_en, bool store_en0) {
        const uint32_t m_rem_act = (m_off < M) ? (M - m_off) : 0u;
        const bool a_reused = n_steps_act > 1u || dual_split || short_k;
        const bool b_reused = (m_steps_act > 1u && !stripe) || dual_split || short_k;

        // Brains (dw[8..9]):
        //   dw[8]: byte0=aguA, byte1=aguB, byte2=aguOut0, byte3=aguOut1
        //   dw[9]: byte0=eu (0xC0), byte1=eu/ap_lo (0xC0), byte2=ap (0xC2/0xC6/0xC8/0xC0), byte3=0
        const uint8_t br_agu_a   = static_cast<uint8_t>(0xC0u | (a_reused ? (reverse ? 2u : 1u) : 0u));
        const uint8_t br_agu_b   = static_cast<uint8_t>(0xC0u | (b_reused ? (reverse ? 1u : 2u) : 0u));
        const uint8_t br_agu_out = store_en0 ? 0xC0u : 0x00u;
        const uint32_t brains_lo =
            static_cast<uint32_t>(br_agu_a) |
            (static_cast<uint32_t>(br_agu_b) << 8) |
            (static_cast<uint32_t>(br_agu_out) << 16) |
            (static_cast<uint32_t>(br_agu_out) << 24);
        const uint32_t brains_hi =
            0x0000C0C0u | (static_cast<uint32_t>(ap_brain) << 16);

        // Header (dw[10..11]).
        // During K-split accumulation with 2..3 reused tiles, Gaudi 2 advances the 8-bank
        // accumulator ring by 2 * (4 - reuse_steps) so the next K-slice lands on bank 0.
        uint8_t act_roll_accums = roll_accums;
        const uint32_t reuse_steps = n_steps_act * m_steps_act;
        if (num_k_splits > 1u && !prof.tiny_double_accum && reuse_steps >= 2u && reuse_steps <= 4u) {
            act_roll_accums = static_cast<uint8_t>(2u * (4u - reuse_steps));
            if (compact_tail && store_en0) act_roll_accums = 0;
        }

        uint32_t header_lo = 0u;
        header_lo |= (trans_a_hw ? 1u : 0u);
        header_lo |= (trans_b_hw ? 2u : 0u);
        header_lo |= (accum_en ? (1u << 7) : 0u);
        header_lo |= (static_cast<uint32_t>(act_roll_accums & 7u) << 8);
        header_lo |= (static_cast<uint32_t>(agu_reads_a & 0x1Fu) << 11);
        header_lo |= (static_cast<uint32_t>(agu_reads_b & 0x1Fu) << 16);
        header_lo |= (double_accums_inv ? (1u << 21) : 0u);
        header_lo |= (store_en0 ? (1u << 22) : 0u);
        header_lo |= (static_cast<uint32_t>(dt_in_hw & 0xFu) << 24);
        header_lo |= (static_cast<uint32_t>(dt_out_hw & 0xFu) << 28);

        uint32_t header_hi = reverse ? 0x02010000u : 0x01020000u;
        if (hx2) {
            header_hi |= (1u << 10);
        }

        // Conv loop counts & SB repeat.
        const uint32_t conv_kernel =
            (((reverse ? m_steps_act : n_steps_act) - 1u) & 0xFFu) |
            ((((reverse ? n_steps_act : m_steps_act) - 1u) & 0xFFu) << 8) |
            (((b_steps_act - 1u) & 0xFFu) << 16);
        const uint32_t sb_repeat =
            ((dual_split || short_k) ? (reverse ? 0x01030000u : 0x03010000u) : 0u) |
            (a_reused ? ((n_steps_act - 1u) & 0xFFu) : 0u) |
            (b_reused ? (((m_steps_act - 1u) & 0xFFu) << 8) : 0u);

        for (uint16_t eng = 0u; eng < 2u; ++eng) {
            std::array<uint32_t, kGaudi2MmeDescDwords> dw{};

            dw[kDwBrainsLo]  = brains_lo;
            dw[kDwBrainsHi]  = brains_hi;
            dw[kDwHeaderLo]  = header_lo;
            dw[kDwHeaderHi]  = header_hi;
            dw[kDwEusMaster] = eus_master;
            dw[kDwEusSlave]  = eus_slave;

            // SyncObject (dw[80..84]): so0Addr stays 0 in template for runtime patch_into().
            dw[kDwSyncObjBase + 0u] = store_en0 ? kSyncDw0Store : kSyncDw0NoStore;
            dw[kDwSyncObjBase + 1u] = 0u;
            dw[kDwSyncObjBase + 2u] = kSyncValIncOne;
            dw[kDwSyncObjBase + 3u] = 0u;
            dw[kDwSyncObjBase + 4u] = kSyncValIncOne;

            // Loop / SBRepeat / Tail registers.
            dw[kDwConvKernel]  = conv_kernel;
            dw[kDwConvAssoc01] = static_cast<uint32_t>(reverse ? assoc1 : assoc0) |
                (static_cast<uint32_t>(reverse ? assoc0 : assoc1) << 16);
            dw[kDwConvAssoc23] = static_cast<uint32_t>(assoc2) | (static_cast<uint32_t>(assoc3) << 16);
            dw[kDwOuterLoop]   = static_cast<uint32_t>(assoc_outer);
            dw[kDwNumIterM1]   = 0u;
            dw[kDwSbRepeat]    = sb_repeat;
            dw[kDwFp8Bias]     = fp8_bias_reg;
            dw[kDwRateLimiter] = opts.rate_limiter;
            dw[kDwUserData]    = opts.enable_rmw_bf16_add ? kGaudi2MmeUserDataRmwBf16Add : 0u;
            dw[kDwPerfEvtIn]   = 0u;
            dw[kDwPerfEvtOut]  = 0u;
            dw[kDwPcu]         = 0u;

            // Construct Tensor A, B, C descriptors + AGU offsets for this geometry and engine_id.
            DecodedMmeTensor ta{};
            DecodedMmeTensor tb{};
            DecodedMmeTensor tc{};

            // Valid element bounds (each dim d holds size[d] * stride[d], checked independently by MME AGU).
            const uint32_t a_tot32 = static_cast<uint32_t>(a_tot);
            const uint32_t a_v0 = trans_a_hw ? K : M;
            const uint32_t a_v1 = static_cast<uint32_t>(trans_a_hw ? static_cast<uint64_t>(M) * a_row_stride : a_mat);
            const uint32_t a_v2 = static_cast<uint32_t>(trans_a_hw ? static_cast<uint64_t>(B) * a_batch_stride : a_tot);
            ta.valid_elements = {a_v0, a_v1, a_v2, a_tot32, a_tot32};

            const uint32_t b_v0 = trans_b_hw ? K : N;
            const uint32_t b_v1 = static_cast<uint32_t>(b_mat);
            const uint32_t b_v2 = static_cast<uint32_t>(b_tot);
            tb.valid_elements = {b_v0, b_v1, b_v2, b_v2, b_v2};

            const uint32_t c_tot32 = static_cast<uint32_t>(c_tot);
            const uint32_t c_v0 = N;
            const uint32_t c_v1 = static_cast<uint32_t>(static_cast<uint64_t>(M) * c_row_stride);
            const uint32_t c_v2 = static_cast<uint32_t>(static_cast<uint64_t>(B) * c_batch_stride);
            tc.valid_elements = {c_v0, c_v1, c_v2, c_tot32, c_tot32};

            // Default upper-dim strides & ROIs equal to total tensor elements (dim 2 uses batch span for interleaved).
            ta.loop_stride     = {0, 0, static_cast<int32_t>(a_tot), static_cast<int32_t>(a_tot), static_cast<int32_t>(a_tot)};
            tb.loop_stride     = {0, 0, static_cast<int32_t>(b_tot), static_cast<int32_t>(b_tot), static_cast<int32_t>(b_tot)};
            tc.loop_stride     = {0, 0, static_cast<int32_t>(c_tot), static_cast<int32_t>(c_tot), static_cast<int32_t>(c_tot)};
            ta.roi_size        = {a_v0, a_v1, a_v2, a_tot32};
            tb.roi_size        = {b_v0, b_v1, b_v2, b_v2};
            tc.roi_size        = {c_v0, c_v1, c_v2, c_tot32};
            ta.spatial_strides = {static_cast<int32_t>(trans_a_hw ? a_row_stride : a_v0), static_cast<int32_t>(a_v1), static_cast<int32_t>(a_v2), static_cast<int32_t>(a_tot)};
            tb.spatial_strides = {static_cast<int32_t>(b_v0), static_cast<int32_t>(b_v1), static_cast<int32_t>(b_v2), static_cast<int32_t>(b_v2)};
            tc.spatial_strides = {static_cast<int32_t>(c_row_stride), static_cast<int32_t>(c_v1), static_cast<int32_t>(c_v2), static_cast<int32_t>(c_tot)};

            // Batch loop stride (dim 2) when batch > 1 or batch concurrency > 1.
            if (B > 1u || prof.b_step > 1u) {
                ta.loop_stride[2] = static_cast<int32_t>(prof.b_step * a_batch_stride);
                tb.loop_stride[2] = static_cast<int32_t>(prof.b_step * b_mat);
                tc.loop_stride[2] = static_cast<int32_t>(prof.b_step * c_batch_stride);
                if (B == 1u && prof.b_step > 1u) {
                    ta.roi_size[2] = static_cast<uint32_t>(prof.b_step * a_batch_stride);
                    tb.roi_size[2] = static_cast<uint32_t>(prof.b_step * b_mat);
                    tc.roi_size[2] = static_cast<uint32_t>(prof.b_step * c_batch_stride);
                }
            }

            // Common loop strides for M and N steps (always exact `prof.m_step`: zero row-skipping!).
            const uint32_t m_loop_stride_rows = prof.m_step;
            if (trans_a_hw) {
                ta.loop_stride[0] = 0;
                ta.loop_stride[1] = static_cast<int32_t>(m_loop_stride_rows * a_row_stride);
            } else {
                ta.loop_stride[0] = static_cast<int32_t>(m_loop_stride_rows);
                ta.loop_stride[1] = 0;
            }
            if (trans_b_hw) {
                tb.loop_stride[0] = 0;
                tb.loop_stride[1] = static_cast<int32_t>(prof.n_step * static_cast<uint64_t>(K));
            } else {
                tb.loop_stride[0] = static_cast<int32_t>(prof.n_step);
                tb.loop_stride[1] = 0;
            }
            tc.loop_stride[0] = static_cast<int32_t>(prof.n_step);
            tc.loop_stride[1] = static_cast<int32_t>(m_loop_stride_rows * c_row_stride);

            // For non-transposed input operands (spatial dim = K), ROI dim 1 matches k_tile * stride.
            if (!trans_a_hw) {
                ta.roi_size[1] = static_cast<uint32_t>(static_cast<uint64_t>(k_tile) * M);
            }
            if (!trans_b_hw) {
                tb.roi_size[1] = static_cast<uint32_t>(static_cast<uint64_t>(k_tile) * N);
            }

            // Base spatial offsets for multi-activation M/N/B tiling.
            const int32_t b_base_a = static_cast<int32_t>(b_off * a_batch_stride);
            const int32_t b_base_b = static_cast<int32_t>(b_off * b_mat);
            const int32_t b_base_c = static_cast<int32_t>(b_off * c_batch_stride);

            if (trans_a_hw && m_off > 0u) {
                ta.start_offset[0] = static_cast<int32_t>(static_cast<uint64_t>(m_off) * a_row_stride);
            }
            if (trans_b_hw && n_off > 0u) {
                tb.start_offset[0] = static_cast<int32_t>(static_cast<uint64_t>(n_off) * K);
            }
            if (m_off > 0u) {
                tc.start_offset[0] = static_cast<int32_t>(static_cast<uint64_t>(m_off) * c_row_stride);
            }

            // Spatial ROI and per-geometry port/AGU configuration.
            uint32_t sp_m1_a = 0u;
            uint32_t sp_m1_b = 0u;
            uint32_t sp_m1_c = 0u;

            // Helper for configuring B ports on a given port list & base column offset.
            auto config_b_4ports = [&](uint32_t col_base_m, uint32_t col_base_s,
                                       int32_t batch_m, int32_t batch_s) {
                // 4 B ports per core: sb indices {2, 3, 4, 1}.
                constexpr uint32_t kSbB4[4] = {2u, 3u, 4u, 1u};
                if (trans_b_hw) {
                    tb.roi_size[0]        = k_tile;
                    tb.spatial_strides[0] = static_cast<int32_t>(K);
                    sp_m1_b               = 63u;
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const int32_t ym = static_cast<int32_t>(static_cast<uint64_t>(col_base_m + p * 64u) * K);
                        const int32_t ys = static_cast<int32_t>(static_cast<uint64_t>(col_base_s + p * 64u) * K);
                        set_agu_in(dw, kSbB4[p], false, static_cast<int32_t>(k_off), ym, batch_m);
                        set_agu_in(dw, kSbB4[p], true,  static_cast<int32_t>(k_off), ys, batch_s);
                    }
                } else if (!fp8_in) {
                    tb.roi_size[0]        = P; // 64
                    tb.spatial_strides[0] = static_cast<int32_t>(N);
                    sp_m1_b               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                    const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                    for (uint32_t p = 0u; p < 4u; ++p) {
                        const int32_t xm = static_cast<int32_t>(n_off + col_base_m + p * 64u);
                        const int32_t xs = static_cast<int32_t>(n_off + col_base_s + p * 64u);
                        set_agu_in(dw, kSbB4[p], false, xm, yk, batch_m);
                        set_agu_in(dw, kSbB4[p], true,  xs, yk, batch_s);
                    }
                } else {
                    // FP8 non-transposed B: P=128 -> 2 FCD ports (0, 128) x 2 K-interleaved rows.
                    tb.roi_size[0]        = 128u;
                    tb.spatial_strides[0] = static_cast<int32_t>(2u * N);
                    sp_m1_b               = std::max<uint32_t>(div_ceil_u32(k_tile, 2u), 1u) - 1u;
                    const int32_t yk0     = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                    const int32_t yk1     = static_cast<int32_t>(static_cast<uint64_t>(k_off + 1u) * N);
                    // Ports {2, 3} -> col+0 (k+0, k+1); ports {4, 1} -> col+128 (k+0, k+1).
                    set_agu_in(dw, 2u, false, static_cast<int32_t>(n_off + col_base_m),        yk0, batch_m);
                    set_agu_in(dw, 2u, true,  static_cast<int32_t>(n_off + col_base_s),        yk0, batch_s);
                    set_agu_in(dw, 3u, false, static_cast<int32_t>(n_off + col_base_m),        yk1, batch_m);
                    set_agu_in(dw, 3u, true,  static_cast<int32_t>(n_off + col_base_s),        yk1, batch_s);
                    set_agu_in(dw, 4u, false, static_cast<int32_t>(n_off + col_base_m + 128u), yk0, batch_m);
                    set_agu_in(dw, 4u, true,  static_cast<int32_t>(n_off + col_base_s + 128u), yk0, batch_s);
                    set_agu_in(dw, 1u, false, static_cast<int32_t>(n_off + col_base_m + 128u), yk1, batch_m);
                    set_agu_in(dw, 1u, true,  static_cast<int32_t>(n_off + col_base_s + 128u), yk1, batch_s);
                }
            };

            auto config_b_2ports = [&](uint32_t col_base_m, uint32_t col_base_s,
                                       int32_t batch_m, int32_t batch_s) {
                // 2 B ports per core: sb indices {2, 3}.
                if (trans_b_hw) {
                    tb.roi_size[0]        = k_tile;
                    tb.spatial_strides[0] = static_cast<int32_t>(K);
                    sp_m1_b               = 63u;
                    const int32_t ym0 = static_cast<int32_t>(static_cast<uint64_t>(col_base_m) * K);
                    const int32_t ym1 = static_cast<int32_t>(static_cast<uint64_t>(col_base_m + 64u) * K);
                    const int32_t ys0 = static_cast<int32_t>(static_cast<uint64_t>(col_base_s) * K);
                    const int32_t ys1 = static_cast<int32_t>(static_cast<uint64_t>(col_base_s + 64u) * K);
                    set_agu_in(dw, 2u, false, static_cast<int32_t>(k_off), ym0, batch_m);
                    set_agu_in(dw, 2u, true,  static_cast<int32_t>(k_off), ys0, batch_s);
                    set_agu_in(dw, 3u, false, static_cast<int32_t>(k_off), ym1, batch_m);
                    set_agu_in(dw, 3u, true,  static_cast<int32_t>(k_off), ys1, batch_s);
                } else if (!fp8_in) {
                    tb.roi_size[0]        = 64u;
                    tb.spatial_strides[0] = static_cast<int32_t>(N);
                    sp_m1_b               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                    const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                    set_agu_in(dw, 2u, false, static_cast<int32_t>(n_off + col_base_m),       yk, batch_m);
                    set_agu_in(dw, 2u, true,  static_cast<int32_t>(n_off + col_base_s),       yk, batch_s);
                    set_agu_in(dw, 3u, false, static_cast<int32_t>(n_off + col_base_m + 64u), yk, batch_m);
                    set_agu_in(dw, 3u, true,  static_cast<int32_t>(n_off + col_base_s + 64u), yk, batch_s);
                } else {
                    // FP8 non-transposed B: P=128 -> in2 reads even K, in3 reads odd K.
                    tb.roi_size[0]        = 128u;
                    tb.spatial_strides[0] = static_cast<int32_t>(2u * N);
                    sp_m1_b               = std::max<uint32_t>(div_ceil_u32(k_tile, 2u), 1u) - 1u;
                    const int32_t yk0     = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                    const int32_t yk1     = static_cast<int32_t>(static_cast<uint64_t>(k_off + 1u) * N);
                    set_agu_in(dw, 2u, false, static_cast<int32_t>(n_off + col_base_m), yk0, batch_m);
                    set_agu_in(dw, 2u, true,  static_cast<int32_t>(n_off + col_base_s), yk0, batch_s);
                    set_agu_in(dw, 3u, false, static_cast<int32_t>(n_off + col_base_m), yk1, batch_m);
                    set_agu_in(dw, 3u, true,  static_cast<int32_t>(n_off + col_base_s), yk1, batch_s);
                }
            };

            switch (chosen_geo) {
                case MmeGeometry::Wide4x1: {
                    const int32_t ba = b_base_a + (prof.wide4x1_batch2x ? static_cast<int32_t>(eng * a_batch_stride) : 0);
                    const int32_t bb = b_base_b + (prof.wide4x1_batch2x ? static_cast<int32_t>(eng * b_mat) : 0);
                    const int32_t bc = b_base_c + (prof.wide4x1_batch2x ? static_cast<int32_t>(eng * c_batch_stride) : 0);
                    const uint32_t eng_col = (prof.wide4x1_batch2x || prof.wide4x1_single_pair) ? 0u : (eng * 512u);
                    const uint32_t m_pad2  = align_up_u32(M, 2u);

                    // A: 1 port (in0) shared across Master/Slave (interleaved by 2 rows).
                    if (trans_a_hw) {
                        ta.roi_size[0]        = k_tile;
                        ta.roi_size[1]        = static_cast<uint32_t>(static_cast<uint64_t>(m_pad2) * a_row_stride);
                        ta.spatial_strides[0] = static_cast<int32_t>(2u * a_row_stride);
                        sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 128u), 2u), 1u, 64u) - 1u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0, ba);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(a_row_stride), ba);
                    } else {
                        ta.roi_size[0]        = P;
                        ta.spatial_strides[0] = static_cast<int32_t>(M);
                        sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(m_off),       yk, ba);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(m_off + 64u), yk, ba);
                    }

                    // B: 4 ports per core (in2, in3, in4, in1).
                    config_b_4ports(eng_col, eng_col + 256u, bb, bb);

                    // C: 2 ports per core (out0, out1), Master=cols+0..255, Slave=cols+256..511.
                    tc.roi_size[0]        = 256u;
                    if (compact_tail && B == 1u && trans_b_hw) {
                        const uint32_t last_col = n_off + (n_steps_act - 1u) * prof.n_step + eng_col;
                        const uint32_t live = N > last_col ? N - last_col : 0u;
                        // An empty engine still needs a legal one-element descriptor.
                        tc.roi_size[0] = std::clamp(live, 1u, 256u);
                        if (live == 0u) sp_m1_b = 0u;
                    }
                    tc.roi_size[1]        = static_cast<uint32_t>(static_cast<uint64_t>(m_pad2) * c_row_stride);
                    tc.spatial_strides[0] = static_cast<int32_t>(c_row_stride);
                    const uint32_t m_rem_pad2 = align_up_u32(std::min<uint32_t>(m_rem_act, 128u), 2u);
                    sp_m1_c               = std::max<uint32_t>(m_rem_pad2, 2u) - 1u;
                    set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off + eng_col),        0, bc);
                    set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off + eng_col + 256u), 0, bc);
                    set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off + eng_col + 128u), 0, bc);
                    set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off + eng_col + 384u), 0, bc);
                    break;
                }

                case MmeGeometry::Sym2x2_W:
                case MmeGeometry::Sym2x2_Bgemm2x: {
                    const bool is_b2x = (chosen_geo == MmeGeometry::Sym2x2_Bgemm2x);
                    const int32_t ba = b_base_a + (is_b2x ? static_cast<int32_t>(eng * a_batch_stride) : 0);
                    const int32_t bb = b_base_b + (is_b2x ? static_cast<int32_t>(eng * b_mat) : 0);
                    const int32_t bc = b_base_c + (is_b2x ? static_cast<int32_t>(eng * c_batch_stride) : 0);
                    const uint32_t eng_col = is_b2x ? 0u : (eng * 256u);
                    const uint32_t m_pad4  = align_up_u32(M, 4u);

                    // A: 2 ports (in0, in4), 4-row interleave across Master/Slave.
                    if (trans_a_hw) {
                        ta.roi_size[0]        = k_tile;
                        ta.roi_size[1]        = static_cast<uint32_t>(static_cast<uint64_t>(m_pad4) * a_row_stride);
                        ta.spatial_strides[0] = static_cast<int32_t>(4u * a_row_stride);
                        sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 256u), 4u), 1u, 64u) - 1u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0,                                    ba);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(a_row_stride),   ba);
                        set_agu_in(dw, 4u, false, static_cast<int32_t>(k_off), static_cast<int32_t>(2*a_row_stride), ba);
                        set_agu_in(dw, 4u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(3*a_row_stride), ba);
                    } else {
                        ta.roi_size[0]        = P;
                        ta.spatial_strides[0] = static_cast<int32_t>(M);
                        sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(m_off),        yk, ba);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(m_off + 128u), yk, ba);
                        set_agu_in(dw, 4u, false, static_cast<int32_t>(m_off + 64u),  yk, ba);
                        set_agu_in(dw, 4u, true,  static_cast<int32_t>(m_off + 192u), yk, ba);
                    }

                    // B: 2 ports per core (in2, in3).
                    config_b_2ports(eng_col, eng_col + 128u, bb, bb);

                    // C: 2 ports (out0=cols+0, out1=cols+128), Master even rows, Slave odd rows.
                    tc.roi_size[0]        = 256u;
                    tc.roi_size[1]        = static_cast<uint32_t>(static_cast<uint64_t>(m_pad4) * c_row_stride);
                    tc.spatial_strides[0] = static_cast<int32_t>(2u * c_row_stride);
                    const uint32_t m_rem_pad4 = align_up_u32(std::min<uint32_t>(m_rem_act, 256u), 4u);
                    sp_m1_c               = std::max<uint32_t>(m_rem_pad4 / 2u, 2u) - 1u;
                    set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off + eng_col),        0,                                  bc);
                    set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off + eng_col),        static_cast<int32_t>(c_row_stride), bc);
                    set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off + eng_col + 128u), 0,                                  bc);
                    set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off + eng_col + 128u), static_cast<int32_t>(c_row_stride), bc);
                    break;
                }

                case MmeGeometry::Sym2x2_H: {
                    // Engines interleave M via start_offset[0] (+a_row_stride on A, +c_row_stride on C).
                    if (trans_a_hw) {
                        ta.start_offset[0]    += static_cast<int32_t>(eng * a_row_stride);
                        ta.roi_size[0]         = k_tile;
                        ta.roi_size[1]         = static_cast<uint32_t>(std::max<uint64_t>(M, 8u) * a_row_stride);
                        ta.spatial_strides[0]  = static_cast<int32_t>(8u * a_row_stride);
                        sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 512u), 8u), 1u, 64u) - 1u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0,                                    b_base_a);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(2*a_row_stride), b_base_a);
                        set_agu_in(dw, 4u, false, static_cast<int32_t>(k_off), static_cast<int32_t>(4*a_row_stride), b_base_a);
                        set_agu_in(dw, 4u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(6*a_row_stride), b_base_a);
                    } else {
                        ta.roi_size[0]        = P;
                        ta.spatial_strides[0] = static_cast<int32_t>(M);
                        sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                        const uint32_t em     = m_off + eng * 256u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(em),        yk, b_base_a);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(em + 128u), yk, b_base_a);
                        set_agu_in(dw, 4u, false, static_cast<int32_t>(em + 64u),  yk, b_base_a);
                        set_agu_in(dw, 4u, true,  static_cast<int32_t>(em + 192u), yk, b_base_a);
                    }

                    // B: shared across both engines (cols 0..255).
                    config_b_2ports(0u, 128u, b_base_b, b_base_b);

                    // C: 4-row interleave (eng0 = rows 0,2,4...; eng1 = rows 1,3,5...).
                    tc.start_offset[0]   += static_cast<int32_t>(eng * c_row_stride);
                    tc.roi_size[0]        = std::min<uint32_t>(N, 256u);
                    if (N > 256u) tc.roi_size[0] = 256u;
                    tc.roi_size[1]        = static_cast<uint32_t>(std::max<uint64_t>(M, 4u) * c_row_stride);
                    tc.spatial_strides[0] = static_cast<int32_t>(4u * c_row_stride);
                    sp_m1_c = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 512u), 4u), 1u, 128u) - 1u;
                    set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off),        0,                                    b_base_c);
                    set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off),        static_cast<int32_t>(2*c_row_stride), b_base_c);
                    set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off + 128u), 0,                                    b_base_c);
                    set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off + 128u), static_cast<int32_t>(2*c_row_stride), b_base_c);
                    break;
                }

                case MmeGeometry::Tall1x4: {
                    // A: 4 ports per core {in2, in4, in3, in1}, 16-row interleave across 2 engines.
                    constexpr uint32_t kSbA4[4] = {2u, 4u, 3u, 1u};
                    if (trans_a_hw) {
                        ta.start_offset[0]   += static_cast<int32_t>(eng * a_row_stride);
                        ta.roi_size[0]        = k_tile;
                        ta.roi_size[1]        = static_cast<uint32_t>(std::max<uint64_t>(M, 16u) * a_row_stride);
                        ta.spatial_strides[0] = static_cast<int32_t>(16u * a_row_stride);
                        sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 1024u), 16u), 1u, 64u) - 1u;
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            const int32_t ym = static_cast<int32_t>(static_cast<uint64_t>(p * 4u) * a_row_stride);
                            const int32_t ys = static_cast<int32_t>(static_cast<uint64_t>(p * 4u + 2u) * a_row_stride);
                            set_agu_in(dw, kSbA4[p], false, static_cast<int32_t>(k_off), ym, b_base_a);
                            set_agu_in(dw, kSbA4[p], true,  static_cast<int32_t>(k_off), ys, b_base_a);
                        }
                    } else {
                        ta.roi_size[0]        = P;
                        ta.spatial_strides[0] = static_cast<int32_t>(M);
                        sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                        const uint32_t em     = m_off + eng * 512u;
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            set_agu_in(dw, kSbA4[p], false, static_cast<int32_t>(em + p * 64u),        yk, b_base_a);
                            set_agu_in(dw, kSbA4[p], true,  static_cast<int32_t>(em + 256u + p * 64u), yk, b_base_a);
                        }
                    }

                    // B: 1 port (in0) shared across Master/Slave (64 cols each = 128 cols total).
                    if (trans_b_hw) {
                        tb.roi_size[0]        = k_tile;
                        tb.spatial_strides[0] = static_cast<int32_t>(K);
                        sp_m1_b               = 63u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0,                           b_base_b);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(64u*K), b_base_b);
                    } else {
                        tb.roi_size[0]        = P;
                        tb.spatial_strides[0] = static_cast<int32_t>(N);
                        sp_m1_b               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(n_off),       yk, b_base_b);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(n_off + 64u), yk, b_base_b);
                    }

                    // C: 128 cols, 8-row interleave across 2 engines x 2 cores x 2 out ports.
                    tc.start_offset[0]   += static_cast<int32_t>(eng * c_row_stride);
                    tc.roi_size[0]        = 128u;
                    tc.roi_size[1]        = static_cast<uint32_t>(std::max<uint64_t>(M, 8u) * c_row_stride);
                    tc.spatial_strides[0] = static_cast<int32_t>(8u * c_row_stride);
                    sp_m1_c = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 1024u), 8u), 1u, 128u) - 1u;
                    set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off), 0,                                    b_base_c);
                    set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off), static_cast<int32_t>(2*c_row_stride), b_base_c);
                    set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off), static_cast<int32_t>(4*c_row_stride), b_base_c);
                    set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off), static_cast<int32_t>(6*c_row_stride), b_base_c);
                    break;
                }

                case MmeGeometry::Small2x1_Bgemm4x: {
                    if (prof.tiny_double_accum) {
                        // Tiny N<=64, M<=64, B==1: 8-way virtual batch slots in dim 2 (slot 0 active).
                        const int32_t ba0 = static_cast<int32_t>((eng * 4u + 0u) * a_batch_stride);
                        const int32_t ba1 = static_cast<int32_t>((eng * 4u + 1u) * a_batch_stride);
                        const int32_t ba2 = static_cast<int32_t>((eng * 4u + 2u) * a_batch_stride);
                        const int32_t ba3 = static_cast<int32_t>((eng * 4u + 3u) * a_batch_stride);

                        const int32_t bb0 = static_cast<int32_t>((eng * 4u + 0u) * b_mat);
                        const int32_t bb1 = static_cast<int32_t>((eng * 4u + 1u) * b_mat);
                        const int32_t bb2 = static_cast<int32_t>((eng * 4u + 2u) * b_mat);
                        const int32_t bb3 = static_cast<int32_t>((eng * 4u + 3u) * b_mat);

                        const int32_t bc0 = static_cast<int32_t>((eng * 4u + 0u) * c_mat);
                        const int32_t bc1 = static_cast<int32_t>((eng * 4u + 1u) * c_mat);
                        const int32_t bc2 = static_cast<int32_t>((eng * 4u + 2u) * c_mat);
                        const int32_t bc3 = static_cast<int32_t>((eng * 4u + 3u) * c_mat);

                        if (trans_a_hw) {
                            ta.roi_size[0]        = k_tile;
                            ta.spatial_strides[0] = static_cast<int32_t>(a_row_stride);
                            sp_m1_a               = std::max<uint32_t>(std::min<uint32_t>(m_rem_act, 64u), 1u) - 1u;
                            set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0, ba0);
                            set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), 0, ba2);
                            set_agu_in(dw, 4u, false, static_cast<int32_t>(k_off), 0, ba1);
                            set_agu_in(dw, 4u, true,  static_cast<int32_t>(k_off), 0, ba3);
                        } else {
                            ta.roi_size[0]        = P;
                            ta.spatial_strides[0] = static_cast<int32_t>(M);
                            sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                            const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                            set_agu_in(dw, 0u, false, 0, yk, ba0);
                            set_agu_in(dw, 0u, true,  0, yk, ba2);
                            set_agu_in(dw, 4u, false, 0, yk, ba1);
                            set_agu_in(dw, 4u, true,  0, yk, ba3);
                        }

                        if (trans_b_hw) {
                            tb.roi_size[0]        = k_tile;
                            tb.spatial_strides[0] = static_cast<int32_t>(K);
                            sp_m1_b               = std::max<uint32_t>(std::min<uint32_t>(N, 64u), 1u) - 1u;
                            set_agu_in(dw, 2u, false, static_cast<int32_t>(k_off), 0, bb0);
                            set_agu_in(dw, 2u, true,  static_cast<int32_t>(k_off), 0, bb2);
                            set_agu_in(dw, 3u, false, static_cast<int32_t>(k_off), 0, bb1);
                            set_agu_in(dw, 3u, true,  static_cast<int32_t>(k_off), 0, bb3);
                        } else {
                            tb.roi_size[0]        = P;
                            tb.spatial_strides[0] = static_cast<int32_t>(N);
                            sp_m1_b               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                            const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                            set_agu_in(dw, 2u, false, 0, yk, bb0);
                            set_agu_in(dw, 2u, true,  0, yk, bb2);
                            set_agu_in(dw, 3u, false, 0, yk, bb1);
                            set_agu_in(dw, 3u, true,  0, yk, bb3);
                        }

                        tc.roi_size[0]        = N;
                        tc.spatial_strides[0] = static_cast<int32_t>(N);
                        sp_m1_c               = std::max<uint32_t>(std::min<uint32_t>(m_rem_act, 64u), 1u) - 1u;
                        set_agu_out(dw, 0u, false, 0, 0, bc0);
                        set_agu_out(dw, 0u, true,  0, 0, bc2);
                        set_agu_out(dw, 1u, false, 0, 0, bc1);
                        set_agu_out(dw, 1u, true,  0, 0, bc3);
                    } else {
                        // 4x batch concurrency across the 4 physical MME cores (eng0-M, eng0-S, eng1-M, eng1-S).
                        const int32_t bam = b_base_a + static_cast<int32_t>((eng * 2u + 0u) * a_batch_stride);
                        const int32_t bas = b_base_a + static_cast<int32_t>((eng * 2u + 1u) * a_batch_stride);
                        const int32_t bbm = b_base_b + static_cast<int32_t>((eng * 2u + 0u) * b_mat);
                        const int32_t bbs = b_base_b + static_cast<int32_t>((eng * 2u + 1u) * b_mat);
                        const int32_t bcm = b_base_c + static_cast<int32_t>((eng * 2u + 0u) * c_batch_stride);
                        const int32_t bcs = b_base_c + static_cast<int32_t>((eng * 2u + 1u) * c_batch_stride);

                        if (trans_a_hw) {
                            ta.roi_size[0]        = k_tile;
                            ta.spatial_strides[0] = static_cast<int32_t>(2u * a_row_stride);
                            sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 128u), 2u), 1u, 64u) - 1u;
                            set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0,                                  bam);
                            set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), 0,                                  bas);
                            set_agu_in(dw, 4u, false, static_cast<int32_t>(k_off), static_cast<int32_t>(a_row_stride), bam);
                            set_agu_in(dw, 4u, true,  static_cast<int32_t>(k_off), static_cast<int32_t>(a_row_stride), bas);
                        } else {
                            ta.roi_size[0]        = P;
                            ta.spatial_strides[0] = static_cast<int32_t>(M);
                            sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                            const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                            set_agu_in(dw, 0u, false, static_cast<int32_t>(m_off),       yk, bam);
                            set_agu_in(dw, 0u, true,  static_cast<int32_t>(m_off),       yk, bas);
                            set_agu_in(dw, 4u, false, static_cast<int32_t>(m_off + 64u), yk, bam);
                            set_agu_in(dw, 4u, true,  static_cast<int32_t>(m_off + 64u), yk, bas);
                        }

                        config_b_2ports(0u, 0u, bbm, bbs);

                        tc.roi_size[0]        = std::min<uint32_t>(N, 128u);
                        tc.spatial_strides[0] = static_cast<int32_t>(2u * c_row_stride);
                        sp_m1_c = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 128u), 2u), 1u, 64u) - 1u;
                        set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off), 0,                                  bcm);
                        set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off), 0,                                  bcs);
                        set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off), static_cast<int32_t>(c_row_stride), bcm);
                        set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off), static_cast<int32_t>(c_row_stride), bcs);
                    }
                    break;
                }

                case MmeGeometry::Tall1x2: {
                    // 4x batch concurrency on dim 2, each core computes 256M x 64N.
                    const int32_t bam = b_base_a + static_cast<int32_t>((eng * 2u + 0u) * a_batch_stride);
                    const int32_t bas = b_base_a + static_cast<int32_t>((eng * 2u + 1u) * a_batch_stride);
                    const int32_t bbm = b_base_b + static_cast<int32_t>((eng * 2u + 0u) * b_mat);
                    const int32_t bbs = b_base_b + static_cast<int32_t>((eng * 2u + 1u) * b_mat);
                    const int32_t bcm = b_base_c + static_cast<int32_t>((eng * 2u + 0u) * c_batch_stride);
                    const int32_t bcs = b_base_c + static_cast<int32_t>((eng * 2u + 1u) * c_batch_stride);

                    constexpr uint32_t kSbA4[4] = {2u, 4u, 3u, 1u};
                    if (trans_a_hw) {
                        ta.roi_size[0]        = k_tile;
                        ta.spatial_strides[0] = static_cast<int32_t>(4u * a_row_stride);
                        sp_m1_a = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 256u), 4u), 1u, 64u) - 1u;
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            const int32_t yp = static_cast<int32_t>(static_cast<uint64_t>(p) * a_row_stride);
                            set_agu_in(dw, kSbA4[p], false, static_cast<int32_t>(k_off), yp, bam);
                            set_agu_in(dw, kSbA4[p], true,  static_cast<int32_t>(k_off), yp, bas);
                        }
                    } else {
                        ta.roi_size[0]        = P;
                        ta.spatial_strides[0] = static_cast<int32_t>(M);
                        sp_m1_a               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * M);
                        for (uint32_t p = 0u; p < 4u; ++p) {
                            set_agu_in(dw, kSbA4[p], false, static_cast<int32_t>(m_off + p * 64u), yk, bam);
                            set_agu_in(dw, kSbA4[p], true,  static_cast<int32_t>(m_off + p * 64u), yk, bas);
                        }
                    }

                    if (trans_b_hw) {
                        tb.roi_size[0]        = k_tile;
                        tb.spatial_strides[0] = static_cast<int32_t>(K);
                        sp_m1_b               = std::max<uint32_t>(std::min<uint32_t>(N, 64u), 1u) - 1u;
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(k_off), 0, bbm);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(k_off), 0, bbs);
                    } else {
                        tb.roi_size[0]        = P;
                        tb.spatial_strides[0] = static_cast<int32_t>(N);
                        sp_m1_b               = (k_tile > 0u) ? (k_tile - 1u) : 0u;
                        const int32_t yk      = static_cast<int32_t>(static_cast<uint64_t>(k_off) * N);
                        set_agu_in(dw, 0u, false, static_cast<int32_t>(n_off), yk, bbm);
                        set_agu_in(dw, 0u, true,  static_cast<int32_t>(n_off), yk, bbs);
                    }

                    tc.roi_size[0]        = std::min<uint32_t>(N, 64u);
                    tc.spatial_strides[0] = static_cast<int32_t>(2u * c_row_stride);
                    sp_m1_c = std::clamp<uint32_t>(div_ceil_u32(std::min<uint32_t>(m_rem_act, 256u), 2u), 1u, 128u) - 1u;
                    set_agu_out(dw, 0u, false, static_cast<int32_t>(n_off), 0,                                  bcm);
                    set_agu_out(dw, 0u, true,  static_cast<int32_t>(n_off), 0,                                  bcs);
                    set_agu_out(dw, 1u, false, static_cast<int32_t>(n_off), static_cast<int32_t>(c_row_stride), bcm);
                    set_agu_out(dw, 1u, true,  static_cast<int32_t>(n_off), static_cast<int32_t>(c_row_stride), bcs);
                    break;
                }

                case MmeGeometry::Auto:
                    break;
            }

            if (compact_tail && B == 1u && trans_b_hw) {
                if (chosen_geo == MmeGeometry::Sym2x2_W || chosen_geo == MmeGeometry::Sym2x2_H ||
                    chosen_geo == MmeGeometry::Tall1x4) {
                    const uint32_t col = n_off + (n_steps_act - 1u) * prof.n_step +
                        (chosen_geo == MmeGeometry::Sym2x2_W ? eng * 256u : 0u);
                    const uint32_t live = N > col ? N - col : 1u;
                    tc.roi_size[0] = std::min(tc.roi_size[0], live);
                    sp_m1_b = std::min(sp_m1_b, live - 1u);
                }
                if (chosen_geo == MmeGeometry::Small2x1_Bgemm4x && !prof.tiny_double_accum && trans_a_hw) {
                    // The two interleaved rows share a full aligned ROI even at M=1.
                    ta.roi_size[1] = static_cast<uint32_t>(static_cast<uint64_t>(align_up_u32(M, 2u)) * a_row_stride);
                    tc.roi_size[1] = align_up_u32(M, 2u) * N;
                }
            }
            // Four independent batch lanes. Each engine owns two matrices,
            // with the master and slave addressing consecutive batch items.
            // C uses a singleton dimension before the row dimension so the
            // odd lane can start one element earlier in the interleaved ROI.
            if (!interleaved && compact_tail && chosen_geo == MmeGeometry::Wide4x1 &&
                B == 16u && M <= 32u && K == 512u && N == 256u && trans_a_hw && trans_b_hw &&
                key.dtype == MmeDType::BF16 && key.out_dtype == MmeDType::BF16) {
                ta.loop_stride[2] = 4 * a_mat;
                ta.roi_size[1] = a_mat;
                ta.spatial_strides[0] = K;
                tb.loop_stride[1] = b_mat;
                tb.loop_stride[2] = 4 * b_mat;
                tc.valid_elements = {N, 1u, c_v1, c_v2, c_v2};
                tc.loop_stride = {int32_t(N), 0, int32_t(prof.m_step*N), int32_t(4*c_mat), int32_t(c_tot)};
                tc.roi_size = {N, 2u, c_v1, c_v2};
                tc.spatial_strides = {1, int32_t(N), int32_t(c_mat), int32_t(c_tot)};
                const int32_t lane = 2 * eng;
                set_agu_in(dw, 0, false, 0, 0, lane*a_mat);
                set_agu_in(dw, 0, true, 0, 0, (lane+1)*a_mat);
                config_b_4ports(0, 0, lane*b_mat, (lane+1)*b_mat);
                for (uint32_t port = 0; port < 2; ++port) {
                    set_agu_out(dw, port, false, port*128, 0, 0, lane*c_mat);
                    set_agu_out(dw, port, true, port*128, -1, 0, (lane+1)*c_mat);
                }
                sp_m1_a = M - 1;
                sp_m1_c = 2*M - 1;
                dw[kDwConvKernel] = (B/4u - 1u) << 16;
                dw[kDwConvAssoc23] = pack_assoc(2,2,3) | (uint32_t(assoc_outer) << 16);
                dw[kDwOuterLoop] = 0;
            }
            write_tensor(dw, kDwTensorA, ta);
            write_tensor(dw, kDwTensorB, tb);
            write_tensor(dw, kDwTensorC, tc);
            dw[kDwSpatialM1A]    = sp_m1_a;
            dw[kDwSpatialM1B]    = sp_m1_b;
            dw[kDwSpatialM1Cout] = sp_m1_c;

            // Keep runtime-patched base address dwords zeroed in template.
            for (uint32_t z = 0u; z < 8u; ++z) {
                dw[z] = 0u;
            }
            dw[kDwSyncObjAddr0] = 0u;

            tmpl.descs.push_back(MmeEngineDesc{act_idx, eng, dw, 0, 0, 0, 0});
        }
        ++act_idx;
    };

    // Walk outer output tiles (batch -> M -> N) and inner K-split accumulation slices.
    uint32_t b_step_idx = 0u;
    for (const uint32_t b_steps_act : b_act_steps) {
        const uint32_t b_off = b_step_idx * prof.b_step;

        uint32_t outer = 0u;
        for (const uint32_t outer_steps : (reverse ? n_act_steps : m_act_steps)) {
            uint32_t inner = 0u;
            for (const uint32_t inner_steps : (reverse ? m_act_steps : n_act_steps)) {
                const uint32_t m_off = (reverse ? inner : outer) * prof.m_step;
                const uint32_t n_off = (reverse ? outer : inner) * prof.n_step;
                const uint32_t m_steps_act = reverse ? inner_steps : outer_steps;
                const uint32_t n_steps_act = reverse ? outer_steps : inner_steps;

                uint32_t k_off = 0u;
                for (size_t ks = 0u; ks < k_chunks.size(); ++ks) {
                    const uint32_t k_tile = k_chunks[ks];
                    const bool accum_en   = (ks > 0u);
                    const bool store_en0  = (ks + 1u == k_chunks.size());
                    emit_activation(m_off, m_steps_act,
                                    n_off, n_steps_act,
                                    b_off, b_steps_act,
                                    k_off, k_tile,
                                    accum_en, store_en0);
                    k_off += k_tile;
                }
                inner += inner_steps;
            }
            outer += outer_steps;
        }
        b_step_idx += b_steps_act;
    }

    if (tmpl.descs.empty()) {
        res.error = "Internal error: synthesized 0 descriptors";
        return res;
    }
    if (!apply_c_row_pitch(key, tmpl.descs, res.error)) {
        return res;
    }

    tmpl.dwords = tmpl.descs.front().dwords;
    res.num_activations = act_idx;
    res.tmpl = std::move(tmpl);
    res.ok = true;
    return res;
}

NativeMmeCompileResult compile_gaudi2_mme_descriptor(
    const MmeShapeKey& key, const NativeMmeOptions& opts) {
    return compile_mme_impl(key, opts, false);
}

NativeMmeCompileResult compile_gaudi2_mme_compact_tail(
    const MmeShapeKey& key, const NativeMmeOptions& opts) {
    return compile_mme_impl(key, opts, true);
}

NativeMmeCompileResult compile_gaudi2_mme_wide_decode(
    const MmeShapeKey& key, const NativeMmeOptions& opts, bool compact_tail) {
    return compile_mme_impl(key, opts, compact_tail, true);
}

std::optional<MmeDescriptorTemplate> synthesize_gaudi2_mme_template(
    const MmeShapeKey& key,
    const NativeMmeOptions& opts) {
    auto res = compile_gaudi2_mme_descriptor(key, opts);
    if (!res.ok) return std::nullopt;
    return std::move(res.tmpl);
}

DecodedMmeDesc decode_gaudi2_mme_desc(
    const std::array<uint32_t, kGaudi2MmeDescDwords>& dw) noexcept {
    DecodedMmeDesc d{};
    d.base_cout1 = static_cast<uint64_t>(dw[0]) | (static_cast<uint64_t>(dw[1]) << 32);
    d.base_cout0 = static_cast<uint64_t>(dw[2]) | (static_cast<uint64_t>(dw[3]) << 32);
    d.base_a     = static_cast<uint64_t>(dw[4]) | (static_cast<uint64_t>(dw[5]) << 32);
    d.base_b     = static_cast<uint64_t>(dw[6]) | (static_cast<uint64_t>(dw[7]) << 32);

    d.brains_lo      = dw[kDwBrainsLo];
    d.brains_hi      = dw[kDwBrainsHi];
    d.brain_agu_a    = static_cast<uint8_t>(d.brains_lo & 0xFFu);
    d.brain_agu_b    = static_cast<uint8_t>((d.brains_lo >> 8) & 0xFFu);
    d.brain_agu_out0 = static_cast<uint8_t>((d.brains_lo >> 16) & 0xFFu);
    d.brain_agu_out1 = static_cast<uint8_t>((d.brains_lo >> 24) & 0xFFu);
    d.brain_eu       = static_cast<uint8_t>(d.brains_hi & 0xFFu);
    d.brain_ap       = static_cast<uint8_t>((d.brains_hi >> 16) & 0xFFu);

    d.header_lo         = dw[kDwHeaderLo];
    d.header_hi         = dw[kDwHeaderHi];
    d.trans_a_hw        = (d.header_lo & 1u) != 0u;
    d.trans_b_hw        = (d.header_lo & 2u) != 0u;
    d.accum_en          = ((d.header_lo >> 7) & 1u) != 0u;
    d.roll_accums       = static_cast<uint8_t>((d.header_lo >> 8) & 7u);
    d.agu_reads_a       = static_cast<uint8_t>((d.header_lo >> 11) & 0x1Fu);
    d.agu_reads_b       = static_cast<uint8_t>((d.header_lo >> 16) & 0x1Fu);
    d.double_accums_inv = ((d.header_lo >> 21) & 1u) != 0u;
    d.store_en0         = ((d.header_lo >> 22) & 1u) != 0u;
    d.store_en1         = ((d.header_lo >> 23) & 1u) != 0u;
    d.dtype_in_hw       = static_cast<uint8_t>((d.header_lo >> 24) & 0xFu);
    d.dtype_out_hw      = static_cast<uint8_t>((d.header_lo >> 28) & 0xFu);
    d.hx2               = ((d.header_hi >> 10) & 1u) != 0u;
    d.partial_h_loop_a  = static_cast<uint8_t>((d.header_hi >> 16) & 0x3Fu);
    d.partial_h_loop_b  = static_cast<uint8_t>((d.header_hi >> 24) & 0x3Fu);

    d.eus_master = dw[kDwEusMaster];
    d.eus_slave  = dw[kDwEusSlave];

    d.tensor_a = read_tensor(dw, kDwTensorA);
    d.tensor_b = read_tensor(dw, kDwTensorB);
    d.tensor_c = read_tensor(dw, kDwTensorC);

    for (uint32_t i = 0; i < 5u; ++i) {
        d.sync_obj[i] = dw[kDwSyncObjBase + i];
    }

    for (uint32_t p = 0u; p < 5u; ++p) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t base = kDwAguInBase + p * 10u + s * 5u;
            for (uint32_t k = 0u; k < 5u; ++k) {
                d.agu_in[p][s][k] = i32_from_u32(dw[base + k]);
            }
        }
    }
    for (uint32_t p = 0u; p < 2u; ++p) {
        for (uint32_t s = 0u; s < 2u; ++s) {
            const uint32_t base = kDwAguOutBase + p * 10u + s * 5u;
            for (uint32_t k = 0u; k < 5u; ++k) {
                d.agu_out[p][s][k] = i32_from_u32(dw[base + k]);
            }
        }
    }

    d.spatial_m1_a    = dw[kDwSpatialM1A];
    d.spatial_m1_b    = dw[kDwSpatialM1B];
    d.spatial_m1_cout = dw[kDwSpatialM1Cout];

    const uint32_t ck = dw[kDwConvKernel];
    for (uint32_t i = 0u; i < 4u; ++i) {
        d.conv_size_m1[i] = static_cast<uint8_t>((ck >> (i * 8u)) & 0xFFu);
    }
    d.conv_assoc[0] = static_cast<uint16_t>(dw[kDwConvAssoc01] & 0xFFFFu);
    d.conv_assoc[1] = static_cast<uint16_t>((dw[kDwConvAssoc01] >> 16) & 0xFFFFu);
    d.conv_assoc[2] = static_cast<uint16_t>(dw[kDwConvAssoc23] & 0xFFFFu);
    d.conv_assoc[3] = static_cast<uint16_t>((dw[kDwConvAssoc23] >> 16) & 0xFFFFu);

    d.outer_assoc       = static_cast<uint16_t>(dw[kDwOuterLoop] & 0xFFFFu);
    d.outer_size_m1     = static_cast<uint8_t>((dw[kDwOuterLoop] >> 16) & 0xFFu);
    d.num_iterations_m1 = dw[kDwNumIterM1];
    d.sb_repeat         = dw[kDwSbRepeat];

    d.fp8_bias     = dw[kDwFp8Bias];
    d.rate_limiter = dw[kDwRateLimiter];
    d.user_data    = dw[kDwUserData];
    d.perf_evt_in  = dw[kDwPerfEvtIn];
    d.perf_evt_out = dw[kDwPerfEvtOut];
    d.pcu          = dw[kDwPcu];
    return d;
}

bool validate_gaudi2_mme_desc(
    const MmeDescriptorTemplate& tmpl,
    std::string* err_out,
    bool single_engine_independent) noexcept {
    auto fail = [&](const char* msg) -> bool {
        if (err_out) *err_out = msg;
        return false;
    };
    if (tmpl.key.m == 0u || tmpl.key.k == 0u || tmpl.key.n == 0u) {
        return fail("Shape key has zero dimension");
    }
    if (tmpl.a_addr_lo_idx != kDwBaseALo || tmpl.b_addr_lo_idx != kDwBaseBLo ||
        tmpl.c_addr_lo_idx != kDwBaseCout0Lo || tmpl.sob_addr_idx != kDwSyncObjAddr0 ||
        tmpl.cout1_addr_lo_idx != kDwBaseCout1Lo) {
        return fail("Unexpected base address / SOB dword indices");
    }
    if (tmpl.descs.empty() || (!single_engine_independent && (tmpl.descs.size() % 2u) != 0u)) {
        return fail("Template must contain paired descriptors for engine_id 0 and 1");
    }

    const uint8_t exp_in_dt  = gaudi2_mme_hw_dtype(tmpl.key.dtype);
    const uint8_t exp_out_dt = gaudi2_mme_hw_dtype(tmpl.key.out_dtype);
    const bool exp_ta_hw     = (tmpl.key.trans_a == 0u);
    const bool exp_tb_hw     = (tmpl.key.trans_b != 0u);

    size_t store_count_e0 = 0u;
    size_t store_count_e1 = 0u;
    for (size_t i = 0u; i < tmpl.descs.size(); ++i) {
        const auto& ed = tmpl.descs[i];
        if (ed.engine_id >= 2u) {
            return fail("engine_id out of Gaudi 2 range (0..1)");
        }
        const DecodedMmeDesc d = decode_gaudi2_mme_desc(ed.dwords);
        if (d.base_a != 0u || d.base_b != 0u || d.base_cout0 != 0u || d.base_cout1 != 0u) {
            return fail("Template descriptor has non-zero base address");
        }
        if (d.sync_obj[1] != 0u) {
            return fail("Template descriptor has non-zero so0Addr");
        }
        if (d.dtype_in_hw != exp_in_dt || d.dtype_out_hw != exp_out_dt) {
            return fail("Header dtype mismatch vs MmeShapeKey");
        }
        if (d.trans_a_hw != exp_ta_hw || d.trans_b_hw != exp_tb_hw) {
            return fail("Header transpose bit mismatch vs MmeShapeKey");
        }
        if (d.agu_reads_a == 0u || d.agu_reads_b == 0u || (d.agu_reads_a & d.agu_reads_b) != 0u) {
            return fail("Invalid or overlapping AGU input port masks");
        }
        if (d.store_en1) {
            return fail("Unexpected dual output storeEn1=1 in single-output GEMM");
        }
        if (d.store_en0 && ((d.brain_agu_out0 & 0xC0u) != 0xC0u || (d.brain_agu_out1 & 0xC0u) != 0xC0u)) {
            return fail("storeEn0=1 without master/slave aguOut brains enabled");
        }
        if (!d.store_en0 && (d.brain_agu_out0 != 0u || d.brain_agu_out1 != 0u)) {
            return fail("storeEn0=0 with aguOut brains unexpectedly enabled");
        }
        if (d.rate_limiter == 0u) {
            return fail("Zero rate_limiter");
        }
        if (d.tensor_a.valid_elements[0] == 0u || d.tensor_b.valid_elements[0] == 0u ||
            d.tensor_c.valid_elements[0] == 0u) {
            return fail("Zero validElements[0] in tensor descriptor");
        }
        for (uint32_t tail = 170u; tail < kGaudi2MmeDescDwords; ++tail) {
            if (ed.dwords[tail] != 0u) {
                return fail("Non-zero reserved tail dword (170..181)");
            }
        }
        if (ed.engine_id == 0u && d.store_en0) {
            ++store_count_e0;
        }
        if (ed.engine_id == 1u && d.store_en0) {
            ++store_count_e1;
        }
    }
    const size_t total_stores = single_engine_independent ? (store_count_e0 + store_count_e1) : store_count_e0;
    if (total_stores == 0u) {
        return fail("No activation stores output C (storeEn0 never set)");
    }
    return true;
}

// Opt-in MmeDescriptorCache fallback hooks declared in `banz/mme_cache.hpp`.
std::optional<MmeDescriptorTemplate> MmeDescriptorCache::lookup_or_synthesize(
    const MmeShapeKey& key) const {
    if (auto hit = lookup(key); hit.has_value()) {
        return hit;
    }
    return synthesize_gaudi2_mme_template(key);
}

std::optional<MmeDescriptorTemplate> MmeDescriptorCache::lookup_or_synthesize(
    const MmeShapeKey& key,
    bool cache_synthesized) {
    if (auto hit = lookup(key); hit.has_value()) {
        return hit;
    }
    auto synth = synthesize_gaudi2_mme_template(key);
    if (synth.has_value() && cache_synthesized) {
        insert(*synth);
    }
    return synth;
}

} // namespace ge
