#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace ge {

// Gaudi 2 MME hardware descriptor size is 182 dwords (728 bytes; matches libSynapseMme.so).
inline constexpr size_t kGaudi2MmeDescDwords = 182;

// Verified Gaudi 2 descriptor dword indices: (reg_offset - 0x08) / 4.
// Source: dcore0_mme_ctrl_lo_arch_non_tensor_{start,end}_regs.h + Gaudi2DescriptorDumper.
inline constexpr uint32_t kGaudi2MmeHeaderLowDwordIdx   = (0x30u  - 0x08u) / 4u; // 10
inline constexpr uint32_t kGaudi2MmeHeaderStoreEn0Mask  = 1u << 22;              // _MmeHeader::storeEn0
inline constexpr uint32_t kGaudi2MmeHeaderStoreEn1Mask  = 1u << 23;              // _MmeHeader::storeEn1 (dual Cout1)
inline constexpr uint32_t kGaudi2MmeFp8BiasDwordIdx     = (0x298u - 0x08u) / 4u; // 164
inline constexpr uint32_t kGaudi2MmeRateLimiterDwordIdx = (0x29Cu - 0x08u) / 4u; // 165
inline constexpr uint32_t kGaudi2MmeUserDataDwordIdx    = (0x2A0u - 0x08u) / 4u; // 166
inline constexpr uint32_t kGaudi2MmePcuDwordIdx         = (0x2ACu - 0x08u) / 4u; // 169
inline constexpr uint32_t kGaudi2MmeDefaultRateLimiter  = 0x00040404u;           // Fallback only when dump omits RateLimiter
inline constexpr uint32_t kGaudi2MmeUserDataRmwBf16Add  = 0x03F0340Du;           // BF16 ADD RNE (first=0xD, steady=0xD, mask=0x3F)

enum class MmeDType : uint8_t {
    BF16 = 0,
    FP8_143 = 1,
    FP8_152 = 2,
    FP16 = 3,
    FP32 = 4,
};

struct MmeShapeKey {
    uint32_t m = 0;
    uint32_t k = 0;
    uint32_t n = 0;
    MmeDType dtype = MmeDType::BF16;
    uint8_t  trans_a = 0;
    uint8_t  trans_b = 0;
    MmeDType out_dtype = MmeDType::BF16; // Underlying uint8_t (0=BF16); distinguishes FP8->BF16 vs FP8->FP32 (H1 Tier 2 #1)
    uint32_t batch = 1;                  // Batch count for BGEMM (default 1 for 2D GEMM)
    // Output C row pitch in elements: C row r starts at r * c_row_stride (the B * m rows of a BGEMM stacked). 0 means
    // packed (n). A pitch wider than n lets m > 1 rows write a column slice of a wider buffer row.
    uint32_t c_row_stride = 0;
    // Token-outer, batch-inner BGEMM layout: A is [m, batch, k] (row stride batch * k, batch stride k) and C is
    // [m, batch, n] (row stride batch * n, batch stride n); weight B stays [batch, n, k]. Requires trans_a == 0 and
    // c_row_stride == 0.
    bool batch_interleaved = false;
    // Input A row pitch in elements (trans_a == 0, batch == 1): A row r starts at r * a_row_stride. 0 means packed
    // (k). A pitch wider than k lets m > 1 rows read a column slice of a wider buffer row.
    uint32_t a_row_stride = 0;

    // The pitch the descriptor walks A rows with: k when packed.
    uint32_t a_pitch() const noexcept { return a_row_stride == 0u ? k : a_row_stride; }
    // True when A rows are not packed and more than one row is read (one row never reads the pitch).
    bool a_strided() const noexcept { return m > 1u && a_pitch() != k; }
    // The pitch the descriptor walks C rows with: n when packed.
    uint32_t c_pitch() const noexcept { return c_row_stride == 0u ? n : c_row_stride; }
    // True when C rows are not packed and more than one row is written (one row never reads the pitch).
    bool c_strided() const noexcept { return m > 1u && c_pitch() != n; }
    // True when interleaved BGEMM layout differs from packed [batch, m, ...] (m == 1 and batch == 1 are identical).
    bool is_batch_interleaved() const noexcept { return batch_interleaved && batch > 1u && m > 1u; }

    bool operator==(const MmeShapeKey& o) const noexcept {
        return m == o.m && k == o.k && n == o.n && dtype == o.dtype &&
               trans_a == o.trans_a && trans_b == o.trans_b &&
               out_dtype == o.out_dtype && batch == o.batch &&
               c_row_stride == o.c_row_stride && batch_interleaved == o.batch_interleaved &&
               a_row_stride == o.a_row_stride;
    }

    bool operator<(const MmeShapeKey& o) const noexcept {
        if (m != o.m) return m < o.m;
        if (k != o.k) return k < o.k;
        if (n != o.n) return n < o.n;
        if (dtype != o.dtype) return static_cast<uint8_t>(dtype) < static_cast<uint8_t>(o.dtype);
        if (trans_a != o.trans_a) return trans_a < o.trans_a;
        if (trans_b != o.trans_b) return trans_b < o.trans_b;
        if (out_dtype != o.out_dtype) return static_cast<uint8_t>(out_dtype) < static_cast<uint8_t>(o.out_dtype);
        if (batch != o.batch) return batch < o.batch;
        if (c_row_stride != o.c_row_stride) return c_row_stride < o.c_row_stride;
        if (batch_interleaved != o.batch_interleaved) {
            return static_cast<uint8_t>(batch_interleaved) < static_cast<uint8_t>(o.batch_interleaved);
        }
        return a_row_stride < o.a_row_stride;
    }
};

struct MmeShapeKeyHash {
    size_t operator()(const MmeShapeKey& s) const noexcept {
        auto mix = [](uint64_t x) noexcept -> uint64_t {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        };
        uint64_t h = mix((static_cast<uint64_t>(s.m) << 32) | static_cast<uint64_t>(s.k));
        h ^= mix((static_cast<uint64_t>(s.n) << 32) | static_cast<uint64_t>(s.batch));
        const uint64_t flags = static_cast<uint64_t>(s.dtype)
                             | (static_cast<uint64_t>(s.trans_a) << 8)
                             | (static_cast<uint64_t>(s.trans_b) << 16)
                             | (static_cast<uint64_t>(s.out_dtype) << 24);
        h ^= mix(flags);
        if (s.c_row_stride != 0u) h ^= mix(0x9e3779b97f4a7c15ULL ^ static_cast<uint64_t>(s.c_row_stride));
        if (s.batch_interleaved) h ^= mix(0xd1b54a32d192ed03ULL);
        if (s.a_row_stride != 0u) h ^= mix(0x94d049bb133111ebULL ^ static_cast<uint64_t>(s.a_row_stride));
        return static_cast<size_t>(h);
    }
};

// Single Gaudi 2 MME hardware descriptor (one activation on one MME engine 0..1).
// Optional signed base-address deltas preserve graph-compiler per-activation tensor offsets (internal A P1-3).
struct MmeEngineDesc {
    bool operator==(const MmeEngineDesc&) const = default;
    uint16_t activation = 0;
    uint16_t engine_id  = 0;
    std::array<uint32_t, kGaudi2MmeDescDwords> dwords{};
    int64_t  delta_a     = 0;
    int64_t  delta_b     = 0;
    int64_t  delta_c     = 0;
    int64_t  delta_cout1 = 0;
};

// Cached offline MME descriptor template + exact dword offsets for zero-DMA Host-ECB patching.
// Holds both the primary descriptor (`dwords`) and all multi-engine/multi-activation descriptors (`descs`).
struct MmeDescriptorTemplate {
    bool operator==(const MmeDescriptorTemplate&) const = default;
    MmeShapeKey key;
    std::array<uint32_t, kGaudi2MmeDescDwords> dwords{};
    std::vector<MmeEngineDesc> descs;
    uint16_t a_addr_lo_idx     = 0;
    uint16_t b_addr_lo_idx     = 0;
    uint16_t c_addr_lo_idx     = 0;
    uint16_t sob_addr_idx      = 0;
    uint16_t cout1_addr_lo_idx = 0; // Reg 0x08/0x0C (`baseAddrCOut1`) = dwords[0..1]
    int64_t  delta_a           = 0;
    int64_t  delta_b           = 0;
    int64_t  delta_c           = 0;
    int64_t  delta_cout1       = 0;

    static constexpr bool has_store_en1(
        const std::array<uint32_t, kGaudi2MmeDescDwords>& dw) noexcept {
        return (dw[kGaudi2MmeHeaderLowDwordIdx] & kGaudi2MmeHeaderStoreEn1Mask) != 0u;
    }

    // Patches A/B/C (and optional Cout1) 64-bit device/SRAM addresses + per-activation deltas
    // and SOB target directly into `out`.
    // Fails closed (returns false) if `storeEn1 == 1` in `dwords[10]` and `addr_cout1 == 0`
    // so dual-output descriptors can NEVER fault/write to VA 0 (internal A P1-3).
    bool patch_into(uint64_t addr_a,
                    uint64_t addr_b,
                    uint64_t addr_c,
                    uint32_t sob_addr,
                    std::array<uint32_t, kGaudi2MmeDescDwords>& out,
                    uint64_t addr_cout1 = 0ULL,
                    int64_t  act_delta_a = 0,
                    int64_t  act_delta_b = 0,
                    int64_t  act_delta_c = 0,
                    int64_t  act_delta_cout1 = 0) const noexcept;

    // Enables Gaudi 2 MME hardware AXI Write-Reduction (RMW) BF16 ADD (RNE) by setting
    // ARCH_NON_TENSOR_END_USER_DATA (reg 0x2A0, dword index 166) to 0x03F0340Du.
    static void enable_rmw_bf16_add(std::array<uint32_t, kGaudi2MmeDescDwords>& out) noexcept;

    // Explicit opt-in rate-limiter override for reg 0x29C (dword index 165).
    // `parse_mme_desc_text` preserves the dumped RATE_LIMITER by default (internal A P1-12).
    static void set_rate_limiter(std::array<uint32_t, kGaudi2MmeDescDwords>& out,
                                 uint32_t rate_limiter) noexcept;
};

// Parses a Synapse 1.24.2 `act_*_mme_descriptor_dump_*.txt` dump into 182 Gaudi 2 MME dwords
// (offsets 0x08..0x2DC; zeros base addresses 0x08..0x24 and so0Addr 0x14C for runtime patching).
std::optional<std::array<uint32_t, kGaudi2MmeDescDwords>> parse_mme_desc_text(const std::string& text);

// Persistent disk + in-memory cache of offline-dumped Gaudi 2 MME templates.
// Synapse is invoked ONLY offline/at cold startup to populate this cache; zero synLaunch at runtime.
class MmeDescriptorCache {
public:
    void insert(const MmeDescriptorTemplate& tmpl);
    std::optional<MmeDescriptorTemplate> lookup(const MmeShapeKey& key) const;
    // Opt-in native Gaudi 2 MME descriptor synthesis fallback (zero libSynapse.so).
    // Returns the exact cached `.bzf1` template whenever present; synthesizes on-the-fly
    // only on a cache miss (and optionally caches the synthesized entry when `cache_synthesized`).
    std::optional<MmeDescriptorTemplate> lookup_or_synthesize(const MmeShapeKey& key) const;
    std::optional<MmeDescriptorTemplate> lookup_or_synthesize(const MmeShapeKey& key,
                                                              bool cache_synthesized);
    size_t size() const noexcept { return map_.size(); }
    std::vector<MmeShapeKey> keys() const {
        std::vector<MmeShapeKey> result;
        result.reserve(map_.size());
        for (const auto& entry : map_) result.push_back(entry.first);
        return result;
    }

    bool save_binary(const std::string& path) const;
    bool load_binary(const std::string& path);

private:
    std::unordered_map<MmeShapeKey, MmeDescriptorTemplate, MmeShapeKeyHash> map_;
};

} // namespace ge
