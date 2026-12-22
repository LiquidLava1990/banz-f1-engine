// SPDX-License-Identifier: Apache-2.0
#pragma once
// Standalone TP4 deterministic FP32 Direct-RoCE reduction hook helper for DeepSeek V4.1 1214.
// Loads banz_fp32_sum4_ordered.o onto each rank's DirectScalCard, retains its HBM text allocation,
// and registers a synchronous FP32 reduce hook on the shared RoceOrShmCollective. The kernel sums
// slot_hbm_vas[0..3] strictly left-to-right as ((r0 + r1) + r2) + r3 with no reassociation and
// waits for HBM-visible completion via DirectScalCard::launch_tpc_sync before returning true.

#include "banz/direct_roce_nic.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

namespace banz::dsv41 {

inline constexpr uint32_t    kRoceFp32WorldSize    = 4u;
inline constexpr size_t      kRoceFp32ElemBytes    = sizeof(float);
inline constexpr uint32_t    kRoceFp32TileElems    = 64u;
inline constexpr uint32_t    kRoceFp32MaxTextBytes = 65536u;
inline constexpr const char* kRoceFp32KernelFile   = "banz_fp32_sum4_ordered.o";
inline constexpr const char* kRoceBf16KernelFile   = "banz_roce_reduce_bf16.o";

// Resident HBM copy of banz_fp32_sum4_ordered.o for one DirectScalCard.
struct RoceFp32Kernel {
    ::ge::HbmAlloc text_alloc{};
    uint64_t       code_hash = 0ULL;
    uint32_t       raw_size  = 0u;
    bool           small_vlm = false;

    bool     valid() const noexcept { return text_alloc.valid() && raw_size > 0u; }
    uint64_t dev_va() const noexcept { return text_alloc.dev_va; }
};

namespace detail {

inline uint64_t fnv1a64(const uint8_t* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline std::string join_elf_path(const std::string& dir, const char* file) {
    if (dir.empty()) return std::string(file);
    if (dir.back() == '/') return dir + file;
    return dir + "/" + file;
}

inline uint64_t align_up_256(uint64_t n) noexcept {
    return (n + 255ULL) & ~255ULL;
}

inline bool fp32_va_range_ok(uint64_t va, uint64_t total_bytes) noexcept {
    return va != 0ULL && (va % alignof(float)) == 0ULL && total_bytes > 0ULL &&
           va <= std::numeric_limits<uint64_t>::max() - (total_bytes - 1ULL);
}

struct Fp32PrepKey {
    uint64_t dst = 0u;
    size_t   numel = 0u;
    uint64_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
    bool operator==(const Fp32PrepKey& o) const noexcept {
        return dst == o.dst && numel == o.numel && s0 == o.s0 && s1 == o.s1 && s2 == o.s2 && s3 == o.s3;
    }
};
struct Fp32PrepKeyHash {
    size_t operator()(const Fp32PrepKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL;
        const uint64_t vs[6] = {k.dst, static_cast<uint64_t>(k.numel), k.s0, k.s1, k.s2, k.s3};
        for (uint64_t v : vs) { h ^= v; h *= 1099511628211ULL; }
        return static_cast<size_t>(h);
    }
};
struct Fp32RankSlot {
    ::ge::DirectScalCard* card = nullptr;
    RoceFp32Kernel        kernel{};
    RoceFp32Kernel        bf16_kernel{};
    std::atomic<bool>     ready{false};
    std::unordered_map<Fp32PrepKey, ::ge::PreparedLaunch, Fp32PrepKeyHash> prepared{};
    std::unordered_map<Fp32PrepKey, ::ge::PreparedLaunch, Fp32PrepKeyHash> bf16_prepared{};
};

// Shared dispatch table keyed by RoceOrShmCollective pointer so each rank thread
// executes launch_tpc_sync strictly on its own DirectScalCard without overwriting peers.
struct Fp32HookTable {
    std::mutex                                    mu;
    std::array<Fp32RankSlot, kRoceFp32WorldSize>  ranks{};
    bool                                          hook_installed      = false;
    bool                                          bf16_hook_installed = false;
    uint32_t                                      bf16_loaded_count   = 0u;
};

inline std::mutex& hook_registry_mutex() noexcept {
    static std::mutex mu;
    return mu;
}

inline std::unordered_map<const banz::RoceOrShmCollective*, std::shared_ptr<Fp32HookTable>>&
hook_registry() {
    static std::unordered_map<const banz::RoceOrShmCollective*, std::shared_ptr<Fp32HookTable>> reg;
    return reg;
}

inline std::shared_ptr<Fp32HookTable> get_or_create_hook_table(const banz::RoceOrShmCollective* roce) {
    std::lock_guard<std::mutex> lock(hook_registry_mutex());
    auto& reg = hook_registry();
    auto it = reg.find(roce);
    if (it != reg.end() && it->second != nullptr) return it->second;
    auto table = std::make_shared<Fp32HookTable>();
    reg[roce] = table;
    return table;
}

inline std::shared_ptr<Fp32HookTable> find_hook_table(const banz::RoceOrShmCollective* roce) {
    std::lock_guard<std::mutex> lock(hook_registry_mutex());
    auto& reg = hook_registry();
    auto it = reg.find(roce);
    return (it != reg.end()) ? it->second : nullptr;
}

inline void erase_hook_table_if_match(const banz::RoceOrShmCollective* roce,
                                      const std::shared_ptr<Fp32HookTable>& table) {
    std::lock_guard<std::mutex> lock(hook_registry_mutex());
    auto& reg = hook_registry();
    auto it = reg.find(roce);
    if (it != reg.end() && it->second == table) reg.erase(it);
}

} // namespace detail

// Per-rank handle for the resident banz_fp32_sum4_ordered.o kernel and shared collective.
// Call reset() on the card's owner thread before closing the card.
struct RoceFp32State {
    banz::RoceOrShmCollective*             roce = nullptr;
    ::ge::DirectScalCard*                  card = nullptr;
    uint32_t                               rank = 0u;
    RoceFp32Kernel                         kernel{};
    std::shared_ptr<detail::Fp32HookTable> table;

    bool ready() const noexcept {
        return roce != nullptr && card != nullptr && rank < kRoceFp32WorldSize && kernel.valid();
    }

    inline void reset() noexcept;
};

// Validates a TP4 FP32 DeterministicReduceDesc and builds TpcLaunchParams for banz_fp32_sum4_ordered.o.
// Tensors are bound strictly in order: slot_hbm_vas[0], [1], [2], [3], dst_hbm_va.
// Scalar SRF 0 holds int(numel). Index space is {ceil(numel / 64)}.
inline bool build_fp32_sum4_tpc_params(uint64_t kernel_text_hbm_va,
                                       uint64_t kernel_code_hash,
                                       bool small_vlm,
                                       const banz::DeterministicReduceDesc& desc,
                                       ::ge::TpcLaunchParams& out_params,
                                       std::string* err_msg = nullptr,
                                       uint32_t num_tpcs = banz::kG2DefaultTpcCores) {
    if (kernel_text_hbm_va == 0ULL) {
        if (err_msg) *err_msg = "FP32 sum4 kernel_text_hbm_va must be non-zero";
        return false;
    }
    if (desc.world_size != kRoceFp32WorldSize) {
        if (err_msg) {
            *err_msg = "FP32 sum4 hook requires world_size == 4 (got " +
                       std::to_string(desc.world_size) + ")";
        }
        return false;
    }
    if (desc.elem_bytes != kRoceFp32ElemBytes) {
        if (err_msg) {
            *err_msg = "FP32 sum4 hook requires elem_bytes == 4 (got " +
                       std::to_string(desc.elem_bytes) + ")";
        }
        return false;
    }
    if (desc.local_rank >= kRoceFp32WorldSize) {
        if (err_msg) {
            *err_msg = "FP32 sum4 hook local_rank out of range (" +
                       std::to_string(desc.local_rank) + ")";
        }
        return false;
    }
    if (desc.fuse_residual_add) {
        if (err_msg) *err_msg = "FP32 sum4 hook does not support fused residual add";
        return false;
    }

    constexpr size_t kMaxCoord = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (desc.numel == 0u || desc.numel > kMaxCoord) {
        if (err_msg) *err_msg = "FP32 sum4 hook numel must be in [1, INT32_MAX]";
        return false;
    }
    const uint64_t tiles64 = (static_cast<uint64_t>(desc.numel) + (kRoceFp32TileElems - 1u)) /
                             kRoceFp32TileElems;
    if (tiles64 * kRoceFp32TileElems > static_cast<uint64_t>(kMaxCoord)) {
        if (err_msg) *err_msg = "FP32 sum4 hook ceil(numel / 64) * 64 exceeds INT32_MAX";
        return false;
    }

    const uint32_t n32         = static_cast<uint32_t>(desc.numel);
    const uint64_t total_bytes = static_cast<uint64_t>(n32) * kRoceFp32ElemBytes;
    if (!detail::fp32_va_range_ok(desc.dst_hbm_va, total_bytes)) {
        if (err_msg) *err_msg = "FP32 sum4 hook dst_hbm_va is null, unaligned, or overflows";
        return false;
    }
    for (uint32_t r = 0u; r < kRoceFp32WorldSize; ++r) {
        const uint64_t va = desc.slot_hbm_vas[r];
        if (!detail::fp32_va_range_ok(va, total_bytes)) {
            if (err_msg) {
                *err_msg = "FP32 sum4 hook slot_hbm_vas[" + std::to_string(r) +
                           "] is null, unaligned, or overflows";
            }
            return false;
        }
        // Exact alias (va == dst_hbm_va) is safe because each 64-lane tile loads all four ranks before storing.
        if (va != desc.dst_hbm_va &&
            std::max(va, desc.dst_hbm_va) - std::min(va, desc.dst_hbm_va) < total_bytes) {
            if (err_msg) {
                *err_msg = "FP32 sum4 hook slot_hbm_vas[" + std::to_string(r) +
                           "] partially overlaps dst_hbm_va";
            }
            return false;
        }
    }

    const uint32_t tiles = static_cast<uint32_t>(tiles64);
    const uint32_t tpcs  = std::clamp(num_tpcs, 1u, banz::kG2DefaultTpcCores);
    const uint32_t box0  = std::max<uint32_t>(1u, (tiles + tpcs - 1u) / tpcs);

    out_params                    = ::ge::TpcLaunchParams{};
    out_params.kernel_text_hbm_va = kernel_text_hbm_va;
    out_params.code_hash          = kernel_code_hash;
    out_params.small_vlm          = small_vlm;
    out_params.grid_size[0]       = tiles;
    out_params.grid_size[1]       = 1u;
    out_params.box_size[0]        = box0;
    out_params.box_size[1]        = 1u;

    out_params.tensors.reserve(kRoceFp32WorldSize + 1u);
    for (uint32_t r = 0u; r < kRoceFp32WorldSize; ++r) {
        out_params.tensors.push_back(::ge::make_tpc_tensor_2d(
            desc.slot_hbm_vas[r], ::ge::kTpcDtFp32, n32, 1u, /*bypass_l0_cache=*/true));
    }
    // Never set L0 cache bypass on the output store descriptor.
    out_params.tensors.push_back(::ge::make_tpc_tensor_2d(
        desc.dst_hbm_va, ::ge::kTpcDtFp32, n32, 1u, /*bypass_l0_cache=*/false));
    out_params.srfs = {n32};
    return true;
}

// Loads banz_fp32_sum4_ordered.o from tpc_dir, validates ELF invariants, and uploads .text to HBM.
inline bool load_roce_kernel_file(::ge::DirectScalCard& card,
                                  const std::string& tpc_dir,
                                  const char* kernel_file,
                                  RoceFp32Kernel& out_kernel,
                                  std::string& err) {
    out_kernel = RoceFp32Kernel{};
    if (!card.is_open() || card.poisoned()) {
        err = "DirectScalCard is not open or is poisoned";
        return false;
    }
    const std::string path = detail::join_elf_path(tpc_dir, kernel_file);
    const auto img = ::ge::load_tpc_elf_text(path, kernel_file, /*reject_rodata=*/true);
    if (!img.has_value()) {
        err = "failed to load " + path;
        return false;
    }
    if (img->has_unsupported_rodata || img->small_vlm || img->raw_size == 0u ||
        img->raw_size >= kRoceFp32MaxTextBytes || img->text_bytes.empty()) {
        err = "invalid TPC ELF " + path + " (raw_size=" + std::to_string(img->raw_size) +
              ", meta4=" + std::to_string(static_cast<unsigned>(img->special_function_used)) +
              ", rodata=" + std::to_string(img->rodata_size) + ")";
        return false;
    }
    const uint64_t scratch_bytes = card.scratch_bytes();
    if (scratch_bytes == 0ULL || card.scratch_host_ptr() == nullptr || card.scratch_dev_va() == 0ULL) {
        err = "DirectScalCard scratch staging buffer is unavailable";
        return false;
    }

    const uint64_t text_len    = static_cast<uint64_t>(img->text_bytes.size());
    const uint64_t alloc_bytes = std::max<uint64_t>(detail::align_up_256(text_len), 4096ULL);
    ::ge::HbmAlloc alloc       = card.alloc_hbm(alloc_bytes, &err);
    if (!alloc.valid()) {
        if (err.empty()) err = "alloc_hbm failed for " + path;
        return false;
    }

    const uint8_t* src = img->text_bytes.data();
    for (uint64_t off = 0ULL; off < text_len; off += scratch_bytes) {
        const uint64_t chunk = std::min<uint64_t>(scratch_bytes, text_len - off);
        std::memcpy(card.scratch_host_ptr(), src + off, static_cast<size_t>(chunk));
        __atomic_thread_fence(__ATOMIC_RELEASE);
        if (!card.memcpy_h2d(alloc.dev_va + off, card.scratch_dev_va(), chunk, nullptr, &err)) {
            card.free_hbm(alloc);
            if (err.empty()) err = "memcpy_h2d failed for " + path;
            return false;
        }
    }

    card.invalidate_tpc_icache();
    out_kernel.text_alloc = alloc;
    out_kernel.code_hash  = detail::fnv1a64(src, img->text_bytes.size());
    out_kernel.raw_size   = img->raw_size;
    out_kernel.small_vlm  = img->small_vlm;
#ifdef BANZ_DEVICE_TIMELINE
    if (std::getenv("BANZ_DEVICE_PROBE") != nullptr) {
        std::fprintf(stderr, "DEVICE_SYMBOL,%u,TPC_%llx,%s\n", card.module_id(),
                     static_cast<unsigned long long>(alloc.dev_va), kernel_file);
    }
#endif
    return true;
}

inline bool load_roce_fp32_kernel(::ge::DirectScalCard& card, const std::string& tpc_dir,
                                  RoceFp32Kernel& out_kernel, std::string& err) {
    return load_roce_kernel_file(card, tpc_dir, kRoceFp32KernelFile, out_kernel, err);
}

// Releases one rank's resident kernel and hook slot; clears the collective hook once all ranks exit.
inline void shutdown_roce_fp32_hook(::ge::DirectScalCard& card,
                                    banz::RoceOrShmCollective& roce,
                                    uint32_t rank) noexcept {
    if (rank >= kRoceFp32WorldSize) return;
    auto table = detail::find_hook_table(&roce);
    if (table == nullptr) return;

    ::ge::HbmAlloc to_free{};
    ::ge::HbmAlloc to_free_bf16{};
    bool           clear_hook      = false;
    bool           clear_bf16_hook = false;
    {
        std::lock_guard<std::mutex> lock(table->mu);
        auto& slot = table->ranks[rank];
        if (slot.card == &card) {
            slot.ready.store(false, std::memory_order_release);
            to_free = slot.kernel.text_alloc;
            if (slot.bf16_kernel.valid()) {
                to_free_bf16 = slot.bf16_kernel.text_alloc;
                if (table->bf16_loaded_count > 0u) --table->bf16_loaded_count;
            }
            if (card.is_open()) {
                for (auto& kv : slot.prepared) card.free_prepared_launch(kv.second);
                for (auto& kv : slot.bf16_prepared) card.free_prepared_launch(kv.second);
            }
            slot.prepared.clear();
            slot.bf16_prepared.clear();
            slot.kernel      = RoceFp32Kernel{};
            slot.bf16_kernel = RoceFp32Kernel{};
            slot.card        = nullptr;
        }
        bool any_left = false;
        for (const auto& s : table->ranks) {
            if (s.ready.load(std::memory_order_acquire) || s.card != nullptr) {
                any_left = true;
                break;
            }
        }
        if (!any_left && table->hook_installed) {
            table->hook_installed = false;
            clear_hook            = true;
        }
        if (!any_left && table->bf16_hook_installed) {
            table->bf16_hook_installed = false;
            clear_bf16_hook            = true;
        }
    }
    if (to_free.valid() && card.is_open()) card.free_hbm(to_free);
    if (to_free_bf16.valid() && card.is_open()) card.free_hbm(to_free_bf16);
    if (clear_bf16_hook) {
        roce.set_deterministic_reduce_hook({}, {}, {}, false);
    }
    if (clear_hook) {
        roce.set_deterministic_reduce_fp32_hook({}, {}, false);
        detail::erase_hook_table_if_match(&roce, table);
    }
}

inline void RoceFp32State::reset() noexcept {
    if (card != nullptr && roce != nullptr) {
        shutdown_roce_fp32_hook(*card, *roce, rank);
    }
    roce   = nullptr;
    card   = nullptr;
    rank   = 0u;
    kernel = RoceFp32Kernel{};
    table.reset();
}

// Loads banz_fp32_sum4_ordered.o onto card, registers the shared synchronous FP32 hook on roce,
// and records the retained handle in state. Must be called from card's owner thread.
inline bool init_roce_fp32_hook(RoceFp32State& state,
                                ::ge::DirectScalCard& card,
                                const std::string& tpc_dir,
                                banz::RoceOrShmCollective& roce,
                                uint32_t rank,
                                std::string& err) {
    state.reset();
    if (rank >= kRoceFp32WorldSize) {
        err = "FP32 RoCE hook rank must be in 0..3 (got " + std::to_string(rank) + ")";
        return false;
    }

    RoceFp32Kernel kernel{};
    if (!load_roce_fp32_kernel(card, tpc_dir, kernel, err)) {
        return false;
    }
    RoceFp32Kernel bf16_kernel{};
    std::string    bf16_err;
    const char*    bf16_env = std::getenv("BANZ_DSV41_ROCE_BF16");
    const bool     want_bf16 = (bf16_env == nullptr || std::strcmp(bf16_env, "0") != 0);
    if (want_bf16) {
        (void)load_roce_kernel_file(card, tpc_dir, kRoceBf16KernelFile, bf16_kernel, bf16_err);
    }

    auto table = detail::get_or_create_hook_table(&roce);
    ::ge::HbmAlloc old_alloc{};
    ::ge::HbmAlloc old_bf16_alloc{};
    {
        std::lock_guard<std::mutex> lock(table->mu);
        auto& slot = table->ranks[rank];
        slot.ready.store(false, std::memory_order_release);
        if (slot.card == &card && slot.kernel.text_alloc.valid()) {
            old_alloc = slot.kernel.text_alloc;
        }
        if (slot.card == &card && slot.bf16_kernel.text_alloc.valid()) {
            old_bf16_alloc = slot.bf16_kernel.text_alloc;
            if (table->bf16_loaded_count > 0u) --table->bf16_loaded_count;
        }
        if (slot.card != nullptr && slot.card->is_open()) {
            for (auto& kv : slot.prepared) slot.card->free_prepared_launch(kv.second);
            for (auto& kv : slot.bf16_prepared) slot.card->free_prepared_launch(kv.second);
        }
        slot.prepared.clear();
        slot.bf16_prepared.clear();
        slot.card        = &card;
        slot.kernel      = kernel;
        slot.bf16_kernel = bf16_kernel;
        if (bf16_kernel.valid()) ++table->bf16_loaded_count;
        slot.ready.store(true, std::memory_order_release);

        if (!table->hook_installed) {
            roce.set_deterministic_reduce_fp32_hook(
                [table](const banz::DeterministicReduceDesc& desc, std::string* rerr) -> bool {
                    if (desc.world_size != kRoceFp32WorldSize) {
                        if (rerr) {
                            *rerr = "FP32 sum4 hook requires world_size == 4 (got " +
                                    std::to_string(desc.world_size) + ")";
                        }
                        return false;
                    }
                    if (desc.elem_bytes != kRoceFp32ElemBytes) {
                        if (rerr) {
                            *rerr = "FP32 sum4 hook requires elem_bytes == 4 (got " +
                                    std::to_string(desc.elem_bytes) + ")";
                        }
                        return false;
                    }
                    if (desc.local_rank >= kRoceFp32WorldSize) {
                        if (rerr) *rerr = "FP32 sum4 hook local_rank out of range";
                        return false;
                    }
                    auto& rk = table->ranks[desc.local_rank];
                    if (!rk.ready.load(std::memory_order_acquire) || rk.card == nullptr ||
                        !rk.kernel.valid()) {
                        if (rerr) {
                            *rerr = "FP32 sum4 kernel is not initialized for rank " +
                                    std::to_string(desc.local_rank);
                        }
                        return false;
                    }
                    const detail::Fp32PrepKey pkey{desc.dst_hbm_va, desc.numel, desc.slot_hbm_vas[0],
                                                   desc.slot_hbm_vas[1], desc.slot_hbm_vas[2], desc.slot_hbm_vas[3]};
                    auto pit = rk.prepared.find(pkey);
                    const uint64_t kepoch = rk.card->kernel_epoch();
                    if (pit == rk.prepared.end() || pit->second.kernel_epoch != kepoch) {
                        if (pit != rk.prepared.end()) {
                            rk.card->free_prepared_launch(pit->second);
                            rk.prepared.erase(pit);
                        }
                        ::ge::TpcLaunchParams params{};
                        if (!build_fp32_sum4_tpc_params(rk.kernel.dev_va(),
                                                        rk.kernel.code_hash,
                                                        rk.kernel.small_vlm,
                                                        desc,
                                                        params,
                                                        rerr)) {
                            return false;
                        }
                        std::string perr;
                        ::ge::PreparedLaunch pl{};
                        if (rk.prepared.size() >= 64u) {
                            for (auto& kv : rk.prepared) rk.card->free_prepared_launch(kv.second);
                            rk.prepared.clear();
                        }
                        if (rk.card->prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
                            pit = rk.prepared.emplace(pkey, std::move(pl)).first;
                        } else {
                            std::string lerr;
                            if (!rk.card->launch_tpc_sync(params, nullptr, &lerr)) {
                                if (rerr) *rerr = "FP32 sum4 launch_tpc_sync failed on rank " +
                                                  std::to_string(desc.local_rank) + ": " + lerr;
                                return false;
                            }
                            return true;
                        }
                    }
                    std::string lerr;
                    if (!rk.card->launch_prepared_sync(pit->second, nullptr, &lerr)) {
                        if (rerr) {
                            *rerr = "FP32 sum4 launch_prepared_sync failed on rank " +
                                    std::to_string(desc.local_rank) + ": " + lerr;
                        }
                        return false;
                    }
                    return true;
                },
                /*wait_fn=*/{},
                /*hooks_are_synchronous=*/true);
            table->hook_installed = true;
        }
        if (!table->bf16_hook_installed && table->bf16_loaded_count == kRoceFp32WorldSize) {
            roce.set_deterministic_reduce_hook(
                [table](const banz::DeterministicReduceDesc& desc, std::string* rerr) -> bool {
                    if (desc.local_rank >= kRoceFp32WorldSize) {
                        if (rerr) *rerr = "BF16 reduce hook local_rank out of range";
                        return false;
                    }
                    auto& rk = table->ranks[desc.local_rank];
                    if (!rk.ready.load(std::memory_order_acquire) || rk.card == nullptr ||
                        !rk.bf16_kernel.valid()) {
                        if (rerr) *rerr = "BF16 reduce kernel not initialized on rank";
                        return false;
                    }
                    const detail::Fp32PrepKey pkey{desc.dst_hbm_va, desc.numel, desc.slot_hbm_vas[0],
                                                   desc.slot_hbm_vas[1], desc.slot_hbm_vas[2], desc.slot_hbm_vas[3]};
                    auto pit = rk.bf16_prepared.find(pkey);
                    const uint64_t kepoch = rk.card->kernel_epoch();
                    if (pit == rk.bf16_prepared.end() || pit->second.kernel_epoch != kepoch) {
                        if (pit != rk.bf16_prepared.end()) {
                            rk.card->free_prepared_launch(pit->second);
                            rk.bf16_prepared.erase(pit);
                        }
                        ::ge::TpcLaunchParams params{};
                        if (!banz::build_roce_reduce_tpc_params(
                                banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                rk.bf16_kernel.dev_va(),
                                rk.bf16_kernel.code_hash,
                                desc,
                                params,
                                /*ones_fp32_hbm_va=*/0ULL,
                                banz::kG2DefaultTpcCores,
                                rerr)) {
                            return false;
                        }
                        params.small_vlm = rk.bf16_kernel.small_vlm;
                        std::string perr;
                        ::ge::PreparedLaunch pl{};
                        if (rk.bf16_prepared.size() >= 64u) {
                            for (auto& kv : rk.bf16_prepared) rk.card->free_prepared_launch(kv.second);
                            rk.bf16_prepared.clear();
                        }
                        if (rk.card->prepare_tpc_launch(params, pl, &perr, /*invalidate_icache=*/true)) {
                            pit = rk.bf16_prepared.emplace(pkey, std::move(pl)).first;
                        } else {
                            return rk.card->launch_tpc_sync(params, nullptr, rerr);
                        }
                    }
                    return rk.card->launch_prepared_sync(pit->second, nullptr, rerr);
                },
                /*self_copy_fn=*/{},
                /*wait_fn=*/{},
                /*hooks_are_synchronous=*/true);
            table->bf16_hook_installed = true;
        }
    }
    if (old_alloc.valid() && card.is_open()) card.free_hbm(old_alloc);
    if (old_bf16_alloc.valid() && card.is_open()) card.free_hbm(old_bf16_alloc);

    state.roce   = &roce;
    state.card   = &card;
    state.rank   = rank;
    state.kernel = kernel;
    state.table  = std::move(table);
    return true;
}

// Convenience overload matching the 5-argument Wave 9 contract; retains the kernel inside the
// shared hook table until shutdown_roce_fp32_hook(card, roce, rank) is called.
inline bool init_roce_fp32_hook(::ge::DirectScalCard& card,
                                const std::string& tpc_dir,
                                banz::RoceOrShmCollective& roce,
                                uint32_t rank,
                                std::string& err) {
    RoceFp32State state{};
    return init_roce_fp32_hook(state, card, tpc_dir, roce, rank, err);
}

} // namespace banz::dsv41
