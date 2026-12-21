// SPDX-License-Identifier: Apache-2.0
// Clean-room C++20 streaming `.bnzw` weight loader for Banz F1 Engine (Intel Gaudi 2).
// Streams compact 256B-aligned per-rank `.bnzw` shards directly into ONE contiguous HBM
// arena via 64 MiB double-buffered host staging + 4-thread `pread` pool overlapped with
// Direct-SCAL async PDMA H2D (zero Synapse runtime, zero extra copies).
// Also supports optional host-RAM `engram_host_table.bin` mmap and Block-Diffusion metadata.
#pragma once

#include "banz/hw_direct_scal.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace ge {

inline constexpr char     kBnzwMagic[8]         = {'B', 'N', 'Z', 'W', '0', '0', '0', '1'};
inline constexpr uint32_t kBnzwVersionV1        = 1u;
inline constexpr uint32_t kBnzwVersionV2        = 2u;
inline constexpr uint32_t kBnzwVersion          = kBnzwVersionV2;
inline constexpr uint64_t kBnzwHeaderSize       = 64ull;
inline constexpr uint64_t kBnzwHeaderV2ExtSize  = 8ull;
inline constexpr uint64_t kBnzwAlign            = 256ull;
inline constexpr uint32_t kBnzwFlagHasEngram    = 1u << 0;
inline constexpr uint32_t kBnzwFlagHasDiffusion = 1u << 1;
inline constexpr uint32_t kBnzwFlagHasCrc32     = 1u << 2;
inline constexpr size_t   kBnzwMaxJsonDepth     = 32u;
inline constexpr uint64_t kBnzwMaxTocBytes      = 512ull << 20;
inline constexpr double   kBnzwPdmaTimeoutBaseMs = 30000.0;
// Live Node A PDMA roofline (SILICON_ROOFLINE_TUNING_RECEIPT.md): 4 MiB reusable window hits
// 23.59 GB/s H2D (~100% PCIe Gen4 x16), avoiding the 16/64 MiB 4 KiB PMMU TLB cliff (9.25 GB/s).
inline constexpr size_t   kBnzwDefaultStageMiB  = 4u;
inline constexpr size_t   kBnzwDefaultPreadJobs = 4u;
inline constexpr size_t   kBnzwMaxPreadJobs     = 8u;

enum class BnzwDType : uint8_t {
    U8 = 0,
    I8,
    BOOL,
    F8_E4M3,
    F8_E4M3FNUZ,
    F8_E5M2,
    I16,
    U16,
    F16,
    BF16,
    I32,
    U32,
    F32,
    I64,
    U64,
    F64,
    F8_E8M0, // exponent-only block scales of FP4 (E2M1) experts, banz_pack.py "F8_E8M0"
};

uint32_t bnzw_dtype_bytes(BnzwDType dt) noexcept;
BnzwDType bnzw_parse_dtype(const std::string& s);
const char* bnzw_dtype_name(BnzwDType dt) noexcept;
uint32_t bnzw_crc32_update(uint32_t crc, const uint8_t* data, size_t len) noexcept;
// Bit-exact IEEE 802.3 CRC-32 concatenation using GF(2) matrix squaring:
// returns crc32(A || B) given crc1 = crc32(A), crc2 = crc32(B), len2 = |B|.
uint32_t bnzw_crc32_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) noexcept;
// Multi-threaded IEEE 802.3 CRC-32 update across up to `kBnzwMaxPreadJobs` threads.
uint32_t bnzw_crc32_parallel(uint32_t crc,
                             const uint8_t* data,
                             size_t len,
                             size_t num_threads = kBnzwDefaultPreadJobs) noexcept;

struct BnzwHeader {
    char     magic[8];
    uint32_t version;
    uint32_t flags;
    uint32_t rank;
    uint32_t world_size;
    uint32_t align_bytes;
    uint32_t tensor_count;
    uint64_t toc_offset;
    uint64_t toc_len;
    uint64_t data_offset;
    uint64_t data_bytes;
};
static_assert(sizeof(BnzwHeader) == 64, "BnzwHeader must be exactly 64 bytes");

// Present immediately after BnzwHeader at byte offset 64 when header.version == 2
// (`header.toc_offset == 72`). Preserves exact 64B v1 header compatibility.
struct BnzwHeaderV2Ext {
    uint32_t toc_crc32 = 0u;
    uint32_t reserved  = 0u;
};
static_assert(sizeof(BnzwHeaderV2Ext) == 8, "BnzwHeaderV2Ext must be exactly 8 bytes");

struct BnzwTensorEntry {
    std::string          name;
    std::string          dtype_str;
    BnzwDType            dtype       = BnzwDType::U8;
    std::vector<int64_t> shape;
    std::vector<int64_t> global_shape;
    uint64_t             offset      = 0;  // relative to header.data_offset, 256B aligned
    uint64_t             nbytes      = 0;
    std::string          shard_mode  = "rep";
    int32_t              shard_axis  = -1;
    uint32_t             shard_index = 0u;
    bool                 has_crc32   = false;
    uint32_t             crc32       = 0u;

    bool checked_numel(uint64_t& out) const noexcept {
        if (shape.empty()) {
            out = 1ull;
            return true;
        }
        uint64_t n = 1ull;
        for (int64_t d : shape) {
            if (d < 0) return false;
            const uint64_t du = static_cast<uint64_t>(d);
            if (du == 0ull) {
                out = 0ull;
                return true;
            }
            if (n > (std::numeric_limits<uint64_t>::max() / du)) return false;
            n *= du;
        }
        out = n;
        return true;
    }

    uint64_t numel() const noexcept {
        uint64_t n = 0ull;
        return checked_numel(n) ? n : 0ull;
    }
};

struct BnzwEngramTableEntry {
    std::string          name;
    int32_t              layer_id          = -1;
    uint64_t             offset            = 0;
    uint64_t             nbytes            = 0;
    int64_t              global_row_offset = -1;
    bool                 has_crc32         = false;
    uint32_t             crc32             = 0u;
    std::string          dtype_str;
    BnzwDType            dtype             = BnzwDType::U8;
    std::vector<int64_t> shape;
};

struct BnzwEngramMeta {
    bool                              enabled                 = false;
    std::string                       host_table_file;
    uint64_t                          align_bytes             = 4096ull;
    uint64_t                          total_bytes             = 0ull;
    uint32_t                          max_ngram               = 4u;
    uint32_t                          num_heads               = 8u;
    uint32_t                          head_dim                = 128u;
    uint32_t                          hash_cols               = 0u;
    uint32_t                          split_ngram_parts       = 0u;
    uint64_t                          rows_per_shard          = 0ull;
    uint64_t                          total_ngram_rows        = 0ull;
    uint32_t                          packed_row_bytes        = 0u;
    std::string                       storage_dtype;
    double                            weight_scale_bf16_f32   = 1.0;
    uint32_t                          prefetch_overlap_layers = 1u;
    std::string                       fuse_kernel             = "engram_gate_fuse_bf16";
    std::vector<BnzwEngramTableEntry> tables;
};

struct BnzwDiffusionMeta {
    bool        enabled                    = false;
    uint32_t    block_size                 = 32u;
    int32_t     mask_token_id              = 0;
    uint32_t    max_denoise_steps_per_block = 16u;
    float       confidence_threshold       = 0.90f;
    float       remask_threshold           = 0.0f;
    uint32_t    min_unmask_per_step        = 1u;
    std::string schedule                   = "confidence_threshold";
    std::string unmask_kernel              = "diffusion_unmask_step";
    bool        commit_kv_on_block_converge = true;
};

struct BnzwManifest {
    std::string                  format      = "bnzw";
    uint32_t                     version     = kBnzwVersion;
    std::string                  model_id;
    std::string                  model_spec;
    uint32_t                     rank        = 0u;
    uint32_t                     world_size  = 1u;
    bool                         ep          = false;
    std::string                  moe_layout;   // TOC "moe_layout" (banz/dsv41_moe_layout.hpp); empty when absent
    uint64_t                     align_bytes = kBnzwAlign;
    uint64_t                     data_offset   = 0ull;
    uint64_t                     data_bytes    = 0ull;
    bool                         has_toc_crc32 = false;
    uint32_t                     toc_crc32     = 0u;
    BnzwEngramMeta               engram;
    BnzwDiffusionMeta            diffusion;
    std::vector<BnzwTensorEntry> tensors;
};

struct BnzwTensorView {
    uint64_t             addr   = 0ull;  // HBM VA (or mock base + offset)
    uint64_t             nbytes = 0ull;
    BnzwDType            dtype  = BnzwDType::U8;
    std::vector<int64_t> shape;

    bool valid() const noexcept { return addr != 0ull && nbytes != 0ull; }
    int64_t dim(size_t i) const noexcept { return i < shape.size() ? shape[i] : 0; }
};

struct BnzwWeightMap {
    uint32_t rank       = 0u;
    uint32_t world_size = 1u;
    std::unordered_map<std::string, BnzwTensorView> by_name;

    const BnzwTensorView* find(const std::string& name) const noexcept {
        auto it = by_name.find(name);
        return it == by_name.end() ? nullptr : &it->second;
    }
};

struct BnzwVerifyReport {
    bool        ok             = false;
    bool        crc32_verified = false;
    uint32_t    toc_crc32      = 0u;
    uint64_t    file_size      = 0ull;
    uint64_t    data_bytes     = 0ull;
    size_t      tensor_count   = 0u;
    uint64_t    sample_fnv1a   = 0ull;
    std::string summary;
};

struct BnzwLoadStats {
    std::string path;
    uint32_t    rank           = 0u;
    uint32_t    world_size     = 1u;
    uint64_t    total_bytes    = 0ull;
    double      total_gib      = 0.0;
    double      elapsed_s      = 0.0;
    double      effective_gbps = 0.0;
    size_t      tensors_loaded = 0u;
    size_t      stage_mib      = kBnzwDefaultStageMiB;
    size_t      pread_threads  = kBnzwDefaultPreadJobs;
    bool        crc_verified   = false;
    bool        used_odirect   = false;
};

// Move-only RAII owner for a single contiguous HBM weight arena loaded via Direct-SCAL.
struct BnzwHbmResident {
    DirectScalCard* card = nullptr;
    HbmAlloc        hbm_arena{};
    BnzwWeightMap   weights{};
    BnzwLoadStats   stats{};

    BnzwHbmResident() = default;
    ~BnzwHbmResident();
    BnzwHbmResident(const BnzwHbmResident&) = delete;
    BnzwHbmResident& operator=(const BnzwHbmResident&) = delete;
    BnzwHbmResident(BnzwHbmResident&& other) noexcept;
    BnzwHbmResident& operator=(BnzwHbmResident&& other) noexcept;

    void release() noexcept;
};

// Read-only host-RAM mapping for optional `engram_host_table.bin` (0 bytes HBM).
class BnzwHostTableMmap {
public:
    BnzwHostTableMmap() = default;
    ~BnzwHostTableMmap();
    BnzwHostTableMmap(const BnzwHostTableMmap&) = delete;
    BnzwHostTableMmap& operator=(const BnzwHostTableMmap&) = delete;
    BnzwHostTableMmap(BnzwHostTableMmap&& other) noexcept;
    BnzwHostTableMmap& operator=(BnzwHostTableMmap&& other) noexcept;

    bool open(const std::string& path, bool prefault_willneed = false, std::string* err_msg = nullptr);
    void close() noexcept;

    bool           is_open() const noexcept { return base_ != nullptr && size_ > 0; }
    const uint8_t* data() const noexcept { return base_; }
    uint64_t       size() const noexcept { return size_; }
    const std::string& path() const noexcept { return path_; }

    const uint8_t* slice(uint64_t offset, uint64_t nbytes) const noexcept {
        if (!base_ || offset > size_ || nbytes > size_ - offset) return nullptr;
        return base_ + offset;
    }

private:
    std::string    path_;
    int            fd_   = -1;
    const uint8_t* base_ = nullptr;
    uint64_t       size_ = 0ull;
    std::vector<uint8_t> fallback_buf_;
};

class BnzwLoader {
public:
    BnzwLoader() = default;
    explicit BnzwLoader(const std::string& path, bool sequential_hint = true);
    ~BnzwLoader();

    BnzwLoader(const BnzwLoader&) = delete;
    BnzwLoader& operator=(const BnzwLoader&) = delete;

    bool open(const std::string& path, bool sequential_hint = true, std::string* err_msg = nullptr);
    void close() noexcept;
    bool is_open() const noexcept { return is_open_; }

    const std::string&  path() const noexcept { return path_; }
    const BnzwHeader&   header() const noexcept { return header_; }
    const BnzwManifest& manifest() const noexcept { return manifest_; }
    uint64_t            file_size() const noexcept { return file_size_; }

    bool has(const std::string& name) const noexcept;
    const BnzwTensorEntry* find_entry(const std::string& name) const noexcept;

    // 100% CPU-only integrity verification (header, 256B alignment, bounds, non-overlap, FNV-1a spot hash).
    BnzwVerifyReport verify_cpu(bool sample_payload_checksum = true) const;

    // Build typed tensor views mapped against `arena_base` (works with real HBM VA or mock base).
    BnzwWeightMap build_weight_views(uint64_t arena_base) const;
    BnzwWeightMap build_weight_views_from_map(const std::unordered_map<std::string, uint64_t>& addrs) const;

    // Open sibling `engram_host_table.bin` in host RAM (returns false cleanly if model has no Engram table).
    bool open_engram_host_table(BnzwHostTableMmap& out_table,
                                bool prefault_willneed = false,
                                std::string* err_msg = nullptr) const;

    // Stream entire `.bnzw` payload directly into ONE contiguous HBM arena via double-buffered
    // host staging + multi-thread `pread` & parallel GF(2)-combined CRC-32 overlapped with
    // Direct-SCAL async PDMA H2D (zero extra copies).
    // Env overrides:
    //   - `BANZ_SKIP_CRC=1`     skips inline CRC-32 (warm reload ~2.1s @ 18.9 GB/s on Qwen4 37 GiB)
    //   - `BANZ_LOAD_ODIRECT=1` uses 4 KiB-aligned O_DIRECT staging (auto-falls back to buffered)
    bool load_to_hbm(DirectScalCard& card,
                     BnzwHbmResident& out_resident,
                     size_t staging_chunk_mib = kBnzwDefaultStageMiB,
                     size_t pread_threads = kBnzwDefaultPreadJobs,
                     bool verbose = true,
                     std::string* err_msg = nullptr,
                     bool verify_crc = true) const;

    // Stream only tensors whose names start with any prefix in `prefixes` into a compact 256B-aligned
    // single HBM arena (fast 1-layer bring-up; verifies CRC-32 for every selected v2 tensor unless disabled).
    bool load_subset_to_hbm(DirectScalCard& card,
                            const std::vector<std::string>& prefixes,
                            BnzwHbmResident& out_resident,
                            size_t staging_chunk_mib = kBnzwDefaultStageMiB,
                            size_t pread_threads = kBnzwDefaultPreadJobs,
                            bool verbose = true,
                            std::string* err_msg = nullptr,
                            bool verify_crc = true) const;

    // CPU-testable streaming sink invoking the exact double-buffered `pread` + optional parallel CRC-32 pipeline.
    using ChunkSink = std::function<bool(const uint8_t* data, uint64_t dst_offset, uint64_t len, std::string* err)>;
    bool stream_payload_to_sink(const ChunkSink& sink,
                                size_t staging_chunk_mib = kBnzwDefaultStageMiB,
                                size_t pread_threads = kBnzwDefaultPreadJobs,
                                BnzwLoadStats* out_stats = nullptr,
                                std::string* err_msg = nullptr,
                                bool verify_crc = false) const;

    // CPU-only self-test helper: generates a spec-exact 256B-aligned `.bnzw` shard on disk.
    static bool write_synthetic_bnzw(const std::string& out_path,
                                     uint32_t rank = 0u,
                                     uint32_t world_size = 4u,
                                     bool include_engram_meta = true,
                                     bool include_diffusion_meta = true,
                                     std::string* err_msg = nullptr);

private:
    struct CopyRun {
        uint64_t src_off = 0ull;  // relative to header_.data_offset
        uint64_t dst_off = 0ull;  // relative to HBM arena base
        uint64_t len     = 0ull;
    };

    bool stream_runs_to_hbm(DirectScalCard& card,
                            const std::vector<CopyRun>& runs,
                            uint64_t total_bytes,
                            const std::unordered_map<std::string, uint64_t>* custom_rel_offs,
                            const std::vector<const BnzwTensorEntry*>* subset_tensors,
                            size_t loaded_tensors,
                            size_t staging_chunk_mib,
                            size_t pread_threads,
                            bool verbose,
                            bool verify_crc,
                            BnzwHbmResident& out_resident,
                            std::string* err_msg) const;

    bool read_exact_at(void* dst, uint64_t len, uint64_t file_offset, std::string* err_msg) const;

    std::string  path_;
    int          fd_        = -1;
    bool         is_open_   = false;
    uint64_t     file_size_ = 0ull;
    BnzwHeader   header_{};
    BnzwManifest manifest_{};
    std::unordered_map<std::string, size_t> index_;
};

}  // namespace ge
