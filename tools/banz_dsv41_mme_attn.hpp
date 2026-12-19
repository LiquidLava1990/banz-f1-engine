// SPDX-License-Identifier: Apache-2.0
#pragma once
// Opt-in MME FlashAttention for DeepSeek V4.1 1214 large-row prefill chunks.
// Controlled by BANZ_DSV41_MME_ATTN=1 (default off).
//
// Replaces the TPC sparse attention kernel (`mla_dsa_attn_decode_sink_bf16`, ~560 ms/chunk)
// on rows >= 256 by union-gathering each bq=64 query sub-chunk's unique (pb, sl) KV rows
// into 46 MiB on-die SRAM (d.slots()[0]) via `banz_dsv4_kv_gather_bf16.o`, then running
// tiled MME QK^T -> `banz_mme_dsa_softmax_bf16.o` -> MME PV -> `banz_mme_prefill_flash_sink_bf16.o`
// (Mode 3 with PF_FLAG_SINK). Zero transpose is needed because Q and O are already [512, 16, mb].

#include "banz_dsv41_compact_moe.hpp"

#include <algorithm>
#include <chrono>
#include <array>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace banz::dsv41 {

inline constexpr const char* kMmeAttnGatherFile  = "banz_dsv4_kv_gather_bf16.o";
inline constexpr const char* kMmeAttnSoftmaxFile = "banz_mme_dsa_softmax_bf16.o";
inline constexpr const char* kMmeAttnMergeFile   = "banz_mme_prefill_flash_sink_bf16.o";

inline constexpr uint32_t kMmeAttnBq     = 64u;
inline constexpr uint32_t kMmeAttnBk     = 1024u;
inline constexpr uint32_t kMmeAttnHq     = 16u;
inline constexpr uint32_t kMmeAttnDim    = 512u;
inline constexpr uint32_t kMmeAttnMTile  = kMmeAttnBq * kMmeAttnHq; // 1024
inline constexpr uint32_t kMmeAttnMaskW  = kMmeAttnBk / 32u;        // 32 uint32s/row
inline bool shared_mme_attn_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_SHARED_MME_ATTN");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

inline uint32_t mme_attn_max_ch() noexcept {
    static const uint32_t cap = []() noexcept -> uint32_t {
        if (const char* v = std::getenv("BANZ_DSV41_MME_ATTN_MAX_CH"); v != nullptr && v[0] != '\0') {
            const unsigned long parsed = std::strtoul(v, nullptr, 10);
            if (parsed >= 16ul && parsed <= 32768ul) return static_cast<uint32_t>(parsed);
        }
        return 256u;
    }();
    return cap;
}

inline constexpr uint32_t kPfFlagResetAcc = (1u << 10);
inline constexpr uint32_t kPfFlagFinalize = (1u << 11);
inline constexpr uint32_t kPfFlagSink     = (1u << 16);

inline bool mme_attn_on() noexcept {
    static const bool on = []() noexcept {
        const char* v = std::getenv("BANZ_DSV41_MME_ATTN");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    return on;
}

struct MmeAttnLayerPlan {
    int32_t  layer_idx        = -1;
    uint32_t rows             = 0u;
    uint32_t block_tokens     = 0u;
    uint32_t num_cache_blocks = 0u;
    uint32_t read_blocks      = 0u;
    uint32_t ring_rows        = 0u;
    uint32_t ring_slots       = 0u;
    uint32_t list_width       = 0u;
    uint32_t sliding_window   = 0u;
    uint32_t scale_log2e_bits = 0u;

    uint64_t q_va             = 0ULL;
    uint64_t bt_va            = 0ULL;
    uint64_t seq_meta_va      = 0ULL;
    uint64_t mask_va          = 0ULL;
    uint64_t row_slots_va     = 0ULL;

    ::ge::BlockTpcTensor k_cache_t{};
    ::ge::BlockTpcTensor win_cache_t{};
    ::ge::BlockTpcTensor out_t{};
    ::ge::BlockTpcTensor attn_sink_t{};
};

struct MmeAttnPlanIndex {
    bool                                          attempted = false;
    bool                                          usable    = false;
    uint32_t                                      rows      = 0u;
    uint64_t                                      epoch     = 0ULL;
    ::ge::MmeDescriptorTemplate                   tmpl_qk{};
    ::ge::MmeDescriptorTemplate                   tmpl_pv{};
    ::ge::MmeDescriptorTemplate                   tmpl_qk_256{};
    ::ge::MmeDescriptorTemplate                   tmpl_pv_256{};
    ::ge::MmeDescriptorTemplate                   tmpl_qk_512{};
    ::ge::MmeDescriptorTemplate                   tmpl_pv_512{};
    const ::ge::MmeDescriptorTemplate& qk_tmpl(uint32_t bk) const noexcept {
        return (bk == 256u) ? tmpl_qk_256 : ((bk == 512u) ? tmpl_qk_512 : tmpl_qk);
    }
    const ::ge::MmeDescriptorTemplate& pv_tmpl(uint32_t bk) const noexcept {
        return (bk == 256u) ? tmpl_pv_256 : ((bk == 512u) ? tmpl_pv_512 : tmpl_pv);
    }
    std::unordered_map<int32_t, MmeAttnLayerPlan> layers;
    std::array<uint8_t, 128>                      layer_mask{};
    std::array<uint8_t, 128>                      owner_rank{};
};

struct MmeAttnCache {
    RoceFp32Kernel k_gather{};
    RoceFp32Kernel k_softmax{};
    RoceFp32Kernel k_merge{};
    bool           gather_borrowed  = false;
    bool           softmax_borrowed = false;
    bool           merge_borrowed   = false;
    uint64_t       gather_va = 0ULL, gather_hash = 0ULL;
    uint64_t       softmax_va = 0ULL, softmax_hash = 0ULL;
    uint64_t       merge_va = 0ULL, merge_hash = 0ULL;
    bool           gather_sv = false, softmax_sv = false, merge_sv = false;
    bool           kernels_tried = false;
    bool           logged_active = false;

    // 12-bank per-q_chunk HBM staging: bank 0 (kind 0/1), bank 1 (kind 3), banks 2..11 (middle kinds 2,4..12);
    // when n_qchunks <= 32 (rows <= 2048), unused upper half-banks (q_chunk + 32) provide 12 additional middle banks
    // (kinds 13..24 -> up to 24 K-tiles/q_chunk = 24,576 unique keys with 0 collisions and 100% reader skip_h2d at 8K-16K).
    // 768 x 16 KiB + 16 KiB dummy (12.02 MiB, fits within 16 MiB dev.scratch_bytes()).
    static constexpr uint32_t kMaxQChunks   = 64u;
    static constexpr uint32_t kScrBanks     = 12u;
    static constexpr uint32_t kTotalSlots   = kMaxQChunks * kScrBanks;
    static constexpr uint64_t kSlotBytes    = 16384ULL;
    // Dual ping-pong HBM scratch banks (bank = owner_rank[lid] & 1): group g H2D overlaps group g-1 silicon compute!
    ::ge::HbmAlloc hbm_scr[2]{};
    uint64_t       u_pb_va = 0ULL, u_sl_va = 0ULL, mask_hbm_va = 0ULL, dummy_va = 0ULL;
    std::vector<uint32_t> h_batch_stage;
    std::vector<const ::ge::PreparedChain*> h_batch_ch;
    const void*     last_hbm_scr_metas[2] = {nullptr, nullptr};
    uint64_t        last_hbm_scr_tag[2]   = {0ULL, 0ULL};
    size_t          last_hbm_scr_cnt[2]   = {0u, 0u};
    uint64_t        hbm_scr_tgt[2]        = {0ULL, 0ULL};

    // SRAM tile layout inside d.slots()[0] (11.2 MiB total out of ~46 MiB free during attention).
    uint64_t sram_k_va = 0ULL, sram_s_va = 0ULL, sram_p_va = 0ULL;
    uint64_t sram_o_va = 0ULL, sram_oacc_va = 0ULL, sram_ml_va = 0ULL, sram_mlacc_va = 0ULL;

    std::unordered_map<uint64_t, MmeAttnPlanIndex> plans;

    // Cached 5-op PreparedChains keyed by (plan_ptr, layer_idx, q_chunk, tile_kind, epoch).
    struct ChainEntry {
        ::ge::PreparedChain ch{};
        uint64_t            last_use = 0ULL;
    };
    std::unordered_map<uint64_t, ChainEntry> chains;
    uint64_t                                 use_tick = 0ULL;

    // Per-step D2H cache (cleared via begin_step()).
    struct HostSeqMetaView {
        const int32_t* ptr  = nullptr;
        size_t         ints = 0u;
    };
    std::vector<int32_t>                             h_row_slots;
    bool                                             have_row_slots = false;
    std::unordered_map<uint64_t, HostSeqMetaView>    host_seq_meta;
    std::unordered_map<uint64_t, HostSeqMetaView>    host_mask_lists;
    std::unordered_map<uint64_t, std::vector<int32_t>> step_seq_meta;
    std::vector<int32_t>                               scratch_mask_buf;
    // Zero-copy PMMU-mapped THP host buffer for lp.mask_va D2H (eliminates 16 MiB split + 17.83 MiB CPU memcpy/layer).
    void*                                              mask_dma_host   = nullptr;
    uint64_t                                           mask_dma_dev_va = 0ULL;
    size_t                                             mask_dma_bytes  = 0u;
    bool                                               mask_dma_failed = false;
    // Keyed by (bt_va, slot): 1 row of block_tables per unique active slot.
    std::unordered_map<uint64_t, std::vector<int32_t>> step_bt_rows;

    // Reusable deduplication open-addressing hash table (65536 slots, epoch stamped, 0 allocs).
    static constexpr uint32_t kHtMask = 65535u;
    std::vector<uint64_t> ht_keys;
    std::vector<uint32_t> ht_vals;
    std::vector<uint32_t> ht_epoch;
    uint32_t              cur_ht_epoch = 1u;

    static constexpr uint32_t kTileWords = 4096u; // 16 KiB: upb[0..1023], usl[1024..2047], mask[2048..4095]
    struct TileMeta {
        uint32_t qc       = 0u;
        uint32_t kind     = 0u;
        uint32_t slab_idx = 0u;
        size_t   slab_off = 0u;
        uint32_t bk       = kMmeAttnBk;
    };
    struct BuildWorkerScratch {
        std::vector<uint32_t> ring_ep, ring_uid, comp_ep, comp_uid;
        uint32_t              flat_epoch = 1u;
        std::vector<uint64_t> ht_keys;
        std::vector<uint32_t> ht_vals;
        std::vector<uint32_t> ht_epoch;
        uint32_t              cur_ht_epoch = 1u;
        std::vector<TileMeta> metas;
        std::vector<uint32_t> slab;
        uint32_t              max_u = 0u;
        uint64_t              fast_cnt = 0u;
    };
    struct BuildThreadPool {
        std::mutex              mu;
        std::condition_variable cv_work;
        std::condition_variable cv_done;
        std::vector<std::thread> workers;
        std::function<void(uint32_t, uint32_t, uint32_t)> fn;
        uint64_t gen       = 0u;
        uint32_t n_qchunks = 0u;
        uint32_t n_thr     = 1u;
        uint32_t remaining = 0u;
        bool     stop      = false;

        explicit BuildThreadPool(uint32_t num_workers) {
            workers.reserve(num_workers);
            for (uint32_t t = 1u; t <= num_workers; ++t) {
                workers.emplace_back([this, t]() {
                    uint64_t seen = 0u;
                    for (;;) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_work.wait(lk, [&]() { return stop || gen != seen; });
                        if (stop) break;
                        seen = gen;
                        const uint32_t cur_n   = n_thr;
                        const uint32_t cur_nqc = n_qchunks;
                        auto           task    = fn;
                        lk.unlock();
                        if (t < cur_n && task) {
                            const uint32_t b = (cur_nqc * t) / cur_n;
                            const uint32_t e = (cur_nqc * (t + 1u)) / cur_n;
                            task(t, b, e);
                            lk.lock();
                            if (--remaining == 0u) cv_done.notify_one();
                        }
                    }
                });
            }
        }
        ~BuildThreadPool() {
            {
                const std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_work.notify_all();
            for (auto& th : workers) {
                if (th.joinable()) th.join();
            }
        }
        void run(uint32_t threads, uint32_t nqc, const std::function<void(uint32_t, uint32_t, uint32_t)>& task) {
            {
                const std::lock_guard<std::mutex> lk(mu);
                fn        = task;
                n_thr     = threads;
                n_qchunks = nqc;
                remaining = threads - 1u;
                ++gen;
            }
            cv_work.notify_all();
            task(0u, 0u, nqc / threads);
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return remaining == 0u; });
            fn = nullptr;
        }
    };
    std::unique_ptr<BuildThreadPool> build_pool;
    std::vector<BuildWorkerScratch> build_workers;
    static constexpr uint32_t kMaxBuildWorkers = 16u;
    struct SharedLayerTiles {
        std::vector<TileMeta>                               metas;
        std::array<std::vector<uint32_t>, kMaxBuildWorkers> slabs;
        std::array<size_t, kMaxBuildWorkers>                slab_used{};
        uint32_t                                            max_u     = 0u;
        uint64_t                                            built_tag = 0ULL;
    };
    struct SharedMmeAttnState {
        std::mutex                                               mu;
        std::condition_variable                                  cv;
        uint64_t                                                 last_cleared_gen = 0ULL;
        std::array<uint64_t, 128>                                layer_gen{};
        std::array<uint8_t, 128>                                 layer_failed{};
        std::array<std::shared_ptr<const SharedLayerTiles>, 128> layers{};

        void clear_stale_if_new_step(uint64_t gen) {
            const std::lock_guard<std::mutex> lk(mu);
            if (last_cleared_gen == gen) return;
            last_cleared_gen = gen;
            for (size_t i = 0u; i < 128u; ++i) {
                if (layer_gen[i] != gen) layers[i].reset();
            }
        }

        void fail_layer(int32_t lid, uint64_t gen) {
            if (lid < 0 || lid >= 128) return;
            {
                const std::lock_guard<std::mutex> lk(mu);
                layers[size_t(lid)].reset();
                layer_failed[size_t(lid)] = 1u;
                layer_gen[size_t(lid)]    = gen;
            }
            cv.notify_all();
        }

        static std::shared_ptr<SharedMmeAttnState> for_crew(const void* crew_key) {
            static std::mutex g_mu;
            static std::unordered_map<const void*, std::shared_ptr<SharedMmeAttnState>> g_map;
            const std::lock_guard<std::mutex> lk(g_mu);
            auto& sp = g_map[crew_key];
            if (!sp) sp = std::make_shared<SharedMmeAttnState>();
            return sp;
        }
    };
    struct CachedTiles {
        size_t                                  first     = 0u;
        size_t                                  count     = 0u;
        uint32_t                                max_u     = 0u;
        uint64_t                                built_tag = 0ULL;
        std::shared_ptr<const SharedLayerTiles> shared;
    };
    uint64_t step_gen = 0ULL;
    uint64_t next_built_tag = 1ULL;
    std::array<std::shared_ptr<SharedLayerTiles>, 128> reuse_shared{};
    std::vector<uint32_t>                     tile_slab;
    size_t                                    slab_used = 0u;
    std::vector<TileMeta>                     tile_metas;
    std::unordered_map<uint64_t, CachedTiles> step_packed_tiles;
    std::unordered_map<uint64_t, uint64_t>    step_mask_hash;
    // Flat L1/L2 epoch-stamped lookup tables for single-slot qchunks (no hashing, no division).
    std::vector<uint32_t>                     ring_ep, ring_uid;
    std::vector<uint32_t>                     comp_ep, comp_uid;
    uint32_t                                  flat_epoch = 1u;
    bool                                      pending_async_attn = false;

    static uint64_t mix(uint64_t h, uint64_t v) noexcept {
        return (h ^ v) * 1099511628211ULL;
    }

    static bool is_q_rope_op(const std::string& name) noexcept {
        return name == "attn_causal_paged/rope_tail_bf16" || name == "attn_mla_dsa_sparse/rope_tail_bf16";
    }

    static bool is_sink_attn_op(const std::string& name) noexcept {
        return name == "attn_causal_paged/mla_dsa_attn_decode_sink_bf16" ||
               name == "attn_mla_dsa_sparse/mla_dsa_attn_decode_sink_bf16";
    }

    static uint64_t tensor_va(const ::ge::BlockTpcTensor& t) noexcept {
        return uint64_t(t.base_addr_low) | (uint64_t(t.base_addr_high) << 32u);
    }

    void begin_step() {
        ++step_gen;
        have_row_slots = false;
        host_seq_meta.clear();
        host_mask_lists.clear();
        step_seq_meta.clear();
        step_bt_rows.clear();
        step_packed_tiles.clear();
        step_mask_hash.clear();
        tile_metas.clear();
        slab_used = 0u;
        for (uint32_t b = 0u; b < 2u; ++b) {
            last_hbm_scr_metas[b] = nullptr;
            last_hbm_scr_tag[b]   = 0ULL;
            last_hbm_scr_cnt[b]   = 0u;
            hbm_scr_tgt[b]        = 0ULL;
        }
    }

    void set_host_row_slots(const int32_t* ptr, size_t n) {
        if (ptr != nullptr && n > 0u) {
            h_row_slots.assign(ptr, ptr + n);
            have_row_slots = true;
        }
    }

    void set_host_seq_meta(uint64_t meta_va, const int32_t* ptr, size_t ints) {
        if (meta_va != 0ULL && ptr != nullptr && ints > 0u) {
            host_seq_meta[meta_va] = HostSeqMetaView{ptr, ints};
        }
    }

    void set_host_mask_list(uint64_t mask_va, const int32_t* ptr, size_t ints) {
        if (mask_va != 0ULL && ptr != nullptr && ints > 0u) {
            host_mask_lists[mask_va] = HostSeqMetaView{ptr, ints};
        }
    }

    void reset_ht() {
        if (ht_keys.size() != kHtMask + 1u) {
            ht_keys.assign(kHtMask + 1u, 0ULL);
            ht_vals.assign(kHtMask + 1u, 0u);
            ht_epoch.assign(kHtMask + 1u, 0u);
            cur_ht_epoch = 1u;
            return;
        }
        ++cur_ht_epoch;
        if (cur_ht_epoch == 0u) {
            ht_epoch.assign(kHtMask + 1u, 0u);
            cur_ht_epoch = 1u;
        }
    }

    bool ht_find_or_insert(uint64_t key, uint32_t new_val, uint32_t& out_val) noexcept {
        uint32_t idx = static_cast<uint32_t>((key ^ (key >> 33u)) * 0xff51afd7ed558ccdULL) & kHtMask;
        for (uint32_t probe = 0u; probe < 1024u; ++probe) {
            if (ht_epoch[idx] != cur_ht_epoch) {
                ht_epoch[idx] = cur_ht_epoch;
                ht_keys[idx]  = key;
                ht_vals[idx]  = new_val;
                out_val       = new_val;
                return true;
            }
            if (ht_keys[idx] == key) {
                out_val = ht_vals[idx];
                return false;
            }
            idx = (idx + 1u) & kHtMask;
        }
        return false; // table full (unreachable: <= 40,960 entries)
    }

    bool load_one(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, const char* name,
                  const char* file, RoceFp32Kernel& dst, bool& borrowed, uint64_t& va, uint64_t& hash, bool& sv,
                  std::string* err) {
        if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(name)) {
            borrowed = true;
            va       = slot->hbm_va;
            hash     = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            sv       = slot->image.small_vlm;
            return true;
        }
        std::string le;
        if (!load_roce_kernel_file(dev, elfs_dir, file, dst, le)) {
            if (err != nullptr) *err = std::string("mme_attn: ") + le;
            return false;
        }
        borrowed = false;
        va       = dst.dev_va();
        hash     = dst.code_hash;
        sv       = dst.small_vlm;
        return true;
    }

    bool ensure_resources(::ge::DirectScalCard& dev, RankDriver& d, const std::string& elfs_dir, std::string* err) {
        if (gather_va != 0ULL && hbm_scr[0].valid() && hbm_scr[1].valid() && sram_k_va != 0ULL) return true;
        if (kernels_tried) return false;
        kernels_tried = true;
        if (!load_one(dev, d, elfs_dir, "banz_dsv4_kv_gather_bf16", kMmeAttnGatherFile, k_gather, gather_borrowed,
                      gather_va, gather_hash, gather_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_mme_dsa_softmax_bf16", kMmeAttnSoftmaxFile, k_softmax, softmax_borrowed,
                      softmax_va, softmax_hash, softmax_sv, err) ||
            !load_one(dev, d, elfs_dir, "banz_mme_prefill_flash_sink_bf16", kMmeAttnMergeFile, k_merge, merge_borrowed,
                      merge_va, merge_hash, merge_sv, err)) {
            return false;
        }
        const uint64_t sram_base = d.slots()[0];
        const auto sram_win = dev.query_sram_window();
        if (sram_base == 0ULL || !sram_win.has_value() || sram_base < sram_win->base ||
            sram_base + (16ULL << 20u) > sram_win->base + sram_win->bytes) {
            if (err != nullptr) *err = "mme_attn: insufficient SRAM window";
            return false;
        }
        uint64_t cur = detail::align_up_256(sram_base);
        sram_k_va     = cur; cur += detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnBk * 2ULL);
        sram_s_va     = cur; cur += detail::align_up_256(uint64_t(kMmeAttnBk) * kMmeAttnMTile * 4ULL);
        sram_p_va     = cur; cur += detail::align_up_256(uint64_t(kMmeAttnBk) * kMmeAttnMTile * 2ULL);
        sram_o_va     = cur; cur += detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnMTile * 4ULL);
        sram_oacc_va  = cur; cur += detail::align_up_256(uint64_t(kMmeAttnDim) * kMmeAttnMTile * 4ULL);
        sram_ml_va    = cur; cur += detail::align_up_256(4ULL * kMmeAttnMTile * 4ULL);
        sram_mlacc_va = cur;

        hbm_scr[0] = dev.alloc_hbm(uint64_t(kTotalSlots) * kSlotBytes + 16384ULL, err);
        if (!hbm_scr[0].valid()) return false;
        hbm_scr[1] = dev.alloc_hbm(uint64_t(kTotalSlots) * kSlotBytes, err);
        if (!hbm_scr[1].valid()) {
            dev.free_hbm(hbm_scr[0]);
            hbm_scr[0] = {};
            return false;
        }
        u_pb_va     = hbm_scr[0].dev_va;
        u_sl_va     = hbm_scr[0].dev_va + 4096ULL;
        mask_hbm_va = hbm_scr[0].dev_va + 8192ULL;
        dummy_va    = hbm_scr[0].dev_va + uint64_t(kTotalSlots) * kSlotBytes;
        return true;
    }

    void clear_chains(::ge::DirectScalCard& dev) noexcept {
        if (dev.is_open()) {
            if (pending_async_attn) {
                std::string we;
                (void)dev.wait_chain(&we, 5000.0);
                pending_async_attn = false;
            }
            for (auto& kv : chains) {
                if (kv.second.ch.valid()) dev.free_prepared_chain(kv.second.ch);
            }
        }
        chains.clear();
    }

    void clear(::ge::DirectScalCard& dev) noexcept {
        clear_chains(dev);
        plans.clear();
        if (dev.is_open()) {
            if (mask_dma_dev_va != 0ULL) {
                dev.unmap_host(mask_dma_dev_va);
                mask_dma_dev_va = 0ULL;
            }
            if (hbm_scr[0].valid()) dev.free_hbm(hbm_scr[0]);
            if (hbm_scr[1].valid()) dev.free_hbm(hbm_scr[1]);
            if (!gather_borrowed && k_gather.text_alloc.valid()) dev.free_hbm(k_gather.text_alloc);
            if (!softmax_borrowed && k_softmax.text_alloc.valid()) dev.free_hbm(k_softmax.text_alloc);
            if (!merge_borrowed && k_merge.text_alloc.valid()) dev.free_hbm(k_merge.text_alloc);
        }
#if defined(__linux__)
        if (mask_dma_host != nullptr && mask_dma_bytes > 0u) {
            ::munmap(mask_dma_host, mask_dma_bytes);
            mask_dma_host  = nullptr;
            mask_dma_bytes = 0u;
        }
#endif
        mask_dma_failed = false;
        hbm_scr[0] = {};
        hbm_scr[1] = {};
        hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
        k_gather = k_softmax = k_merge = {};
        gather_va = softmax_va = merge_va = 0ULL;
        sram_k_va = 0ULL;
        kernels_tried = false;
    }

    MmeAttnPlanIndex* plan_for(::ge::DirectScalCard& dev, RankDriver& d, uint64_t arena, const LiveStepBuffers& bufs,
                               const std::string& elfs_dir, uint32_t rank) {
        if (!dev.is_open() || dev.scratch_host_ptr() == nullptr || dev.scratch_bytes() < 65536u ||
            !dev.has_qman_chain_sync() || !bufs.tpc_params_cb) {
            return nullptr;
        }
        uint32_t rows = 0u;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (is_sink_attn_op(op.op_name)) { rows = op.rows; break; }
        }
        if (rows < 256u || (rows % kMmeAttnBq) != 0u) return nullptr;

        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&d)));
        key = mix(key, arena);
        key = mix(key, static_cast<uint64_t>(rows));

        const uint64_t cur_epoch = dev.kernel_epoch();
        MmeAttnPlanIndex& pi = plans[key];
        if (pi.attempted && pi.epoch == cur_epoch) return pi.usable ? &pi : nullptr;
        if (pi.epoch != 0ULL && pi.epoch != cur_epoch) clear_chains(dev);
        pi.attempted = true;
        pi.usable    = false;
        pi.epoch     = cur_epoch;
        pi.rows      = rows;
        pi.layers.clear();
        pi.layer_mask.fill(0u);
        pi.owner_rank.fill(0u);

        std::string warn_err;
        if (!ensure_resources(dev, d, elfs_dir, &warn_err)) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] %s (falling back to TPC attention)\n", warn_err.c_str());
            return nullptr;
        }

        const ::ge::MmeShapeKey qk_key{kMmeAttnMTile, kMmeAttnDim, kMmeAttnBk, ::ge::MmeDType::BF16,
                                       0u, 1u, ::ge::MmeDType::FP32, 1u};
        const ::ge::MmeShapeKey pv_key{kMmeAttnMTile, kMmeAttnBk, kMmeAttnDim, ::ge::MmeDType::BF16,
                                       0u, 0u, ::ge::MmeDType::FP32, 1u};
        const ::ge::MmeShapeKey qk_key_256{kMmeAttnMTile, kMmeAttnDim, 256u, ::ge::MmeDType::BF16,
                                           0u, 1u, ::ge::MmeDType::FP32, 1u};
        const ::ge::MmeShapeKey pv_key_256{kMmeAttnMTile, 256u, kMmeAttnDim, ::ge::MmeDType::BF16,
                                           0u, 0u, ::ge::MmeDType::FP32, 1u};
        const ::ge::MmeShapeKey qk_key_512{kMmeAttnMTile, kMmeAttnDim, 512u, ::ge::MmeDType::BF16,
                                           0u, 1u, ::ge::MmeDType::FP32, 1u};
        const ::ge::MmeShapeKey pv_key_512{kMmeAttnMTile, 512u, kMmeAttnDim, ::ge::MmeDType::BF16,
                                           0u, 0u, ::ge::MmeDType::FP32, 1u};
        auto qk_opt     = ::ge::synthesize_gaudi2_mme_template(qk_key);
        auto pv_opt     = ::ge::synthesize_gaudi2_mme_template(pv_key);
        auto qk_256_opt = ::ge::synthesize_gaudi2_mme_template(qk_key_256);
        auto pv_256_opt = ::ge::synthesize_gaudi2_mme_template(pv_key_256);
        auto qk_512_opt = ::ge::synthesize_gaudi2_mme_template(qk_key_512);
        auto pv_512_opt = ::ge::synthesize_gaudi2_mme_template(pv_key_512);
        if (!qk_opt.has_value() || !pv_opt.has_value() || !qk_256_opt.has_value() || !pv_256_opt.has_value() ||
            !qk_512_opt.has_value() || !pv_512_opt.has_value()) {
            if (rank == 0u) std::fprintf(stderr, "[WARN] mme_attn: failed to synthesize QK/PV templates\n");
            return nullptr;
        }
        pi.tmpl_qk     = std::move(*qk_opt);
        pi.tmpl_pv     = std::move(*pv_opt);
        pi.tmpl_qk_256 = std::move(*qk_256_opt);
        pi.tmpl_pv_256 = std::move(*pv_256_opt);
        pi.tmpl_qk_512 = std::move(*qk_512_opt);
        pi.tmpl_pv_512 = std::move(*pv_512_opt);

        uint32_t dbg_seen = 0u, dbg_cb_fail = 0u, dbg_sz_fail = 0u, dbg_srf_fail = 0u, dbg_dim_fail = 0u, dbg_zero_fail = 0u;
        std::string dbg_first;
        for (const OpDispatchRecord& op : d.trace().ops) {
            if (op.layer_idx < 0 || static_cast<size_t>(op.layer_idx) >= pi.layer_mask.size()) continue;
            if (!is_sink_attn_op(op.op_name)) continue;
            ++dbg_seen;
            ::ge::TpcLaunchParams p{};
            if (const ::ge::TpcKernelSlot* slot = d.executor().tpc_registry().find(op.tpc_kernel_name)) {
                p.kernel_text_hbm_va = slot->hbm_va;
                p.small_vlm          = slot->image.small_vlm;
                p.code_hash          = slot->code_hash != 0ULL ? slot->code_hash : slot->fnv1a_hash;
            } else {
                p.kernel_text_hbm_va = gather_va; // op is skipped; non-zero satisfies bind check
            }
            if (!bufs.tpc_params_cb(op, p, &warn_err)) {
                ++dbg_cb_fail;
                if (dbg_first.empty()) dbg_first = "cb_fail:" + op.op_name + ":" + warn_err;
                continue;
            }
            if (p.tensors.size() < 11u || p.srfs.size() < 8u) {
                ++dbg_sz_fail;
                if (dbg_first.empty()) dbg_first = "sz_fail:t=" + std::to_string(p.tensors.size()) + ",s=" + std::to_string(p.srfs.size());
                continue;
            }
            if (p.srfs[1] != 3u || p.srfs[4] != 1u || p.srfs[5] != 0u) {
                ++dbg_srf_fail;
                if (dbg_first.empty()) dbg_first = "srf_fail:s1=" + std::to_string(p.srfs[1]) + ",s2=" + std::to_string(p.srfs[2]) + ",s4=" + std::to_string(p.srfs[4]) + ",s5=" + std::to_string(p.srfs[5]);
                continue;
            }
            if (p.tensors[0].dim_0_size != kMmeAttnDim || p.tensors[0].dim_1_size != kMmeAttnHq) {
                ++dbg_dim_fail;
                if (dbg_first.empty()) dbg_first = "dim_fail:d0=" + std::to_string(p.tensors[0].dim_0_size) + ",d1=" + std::to_string(p.tensors[0].dim_1_size);
                continue;
            }

            MmeAttnLayerPlan lp{};
            lp.layer_idx        = op.layer_idx;
            lp.rows             = rows;
            lp.block_tokens     = p.tensors[1].dim_1_size;
            lp.num_cache_blocks = p.tensors[1].dim_3_size;
            lp.read_blocks      = p.tensors[3].dim_0_size;
            lp.list_width       = p.tensors[5].dim_0_size;
            lp.ring_rows        = p.tensors[9].dim_1_size;
            lp.ring_slots       = p.tensors[9].dim_3_size;
            lp.sliding_window   = p.srfs[2];
            if (lp.block_tokens == 0u || lp.read_blocks == 0u || lp.list_width == 0u ||
                (lp.sliding_window > 0u && lp.ring_rows == 0u)) {
                ++dbg_zero_fail;
                if (dbg_first.empty()) dbg_first = "zero_fail:bt=" + std::to_string(lp.block_tokens) + ",rb=" + std::to_string(lp.read_blocks) + ",lw=" + std::to_string(lp.list_width) + ",sw=" + std::to_string(lp.sliding_window) + ",rr=" + std::to_string(lp.ring_rows);
                continue;
            }

            float scale = 0.0f;
            std::memcpy(&scale, &p.srfs[0], sizeof(scale));
            const float s_log2e = scale * 1.4426950408889634f;
            std::memcpy(&lp.scale_log2e_bits, &s_log2e, sizeof(s_log2e));

            lp.q_va         = tensor_va(p.tensors[0]);
            lp.bt_va        = tensor_va(p.tensors[3]);
            lp.seq_meta_va  = tensor_va(p.tensors[4]);
            lp.mask_va      = tensor_va(p.tensors[5]);
            lp.row_slots_va = tensor_va(p.tensors[10]);
            lp.k_cache_t    = p.tensors[1];
            lp.win_cache_t  = p.tensors[9];
            lp.out_t        = p.tensors[6];
            lp.attn_sink_t  = p.tensors[8];

            pi.layer_mask[static_cast<size_t>(op.layer_idx)] = 1u;
            pi.layers.emplace(op.layer_idx, lp);
        }

        // Deterministic source-group partitioning across ranks: layers sharing lp.mask_va stay on
        // the same owner rank so reader layers hit step_packed_tiles in O(1) without extra D2H.
        {
            std::unordered_map<uint64_t, uint8_t> mask_group;
            uint8_t next_group = 0u;
            for (int32_t lid = 0; lid < 128; ++lid) {
                if (pi.layer_mask[size_t(lid)] == 0u) continue;
                const uint64_t mva = pi.layers.at(lid).mask_va;
                auto it = mask_group.find(mva);
                if (it == mask_group.end()) {
                    it = mask_group.emplace(mva, next_group++).first;
                }
                pi.owner_rank[size_t(lid)] = it->second;
            }
        }
        pi.usable = !pi.layers.empty();
        if (pi.usable && rank == 0u && !logged_active) {
            logged_active = true;
            std::fprintf(stderr,
                         "[INFO] dsv41 mme_attn: enabled (rows=%u, bq=%u, bk=%u, layers=%zu, sram=11.2 MiB)\n",
                         rows, kMmeAttnBq, kMmeAttnBk, pi.layers.size());
        }
        if (!pi.usable && rank == 0u) {
            std::fprintf(stderr,
                         "[WARN] mme_attn: 0 layers matched (rows=%u seen=%u cb=%u sz=%u srf=%u dim=%u zero=%u first=%s)\n",
                         rows, dbg_seen, dbg_cb_fail, dbg_sz_fail, dbg_srf_fail, dbg_dim_fail, dbg_zero_fail,
                         dbg_first.c_str());
        }
        return pi.usable ? &pi : nullptr;
    }

    void build_tile_ops(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp, uint32_t q_chunk, uint32_t tile_kind,
                        uint32_t bk, std::vector<::ge::ChainOpSpec>& ops) const {
        const uint32_t q_start = q_chunk * kMmeAttnBq;
        const bool rst = (tile_kind == 0u || tile_kind == 1u);
        const bool fin = (tile_kind == 0u || tile_kind == 3u);
        const uint32_t mf = (rst ? kPfFlagResetAcc : 0u) | (fin ? (kPfFlagFinalize | kPfFlagSink) : 0u);
        const uint32_t tpcs = banz::kG2DefaultTpcCores;
        const auto dum = ::ge::make_tpc_tensor_2d(dummy_va, ::ge::kTpcDtFp32, 1u, 1u);
        const auto k_out_t = ::ge::make_tpc_tensor_2d(sram_k_va, ::ge::kTpcDtBf16, kMmeAttnDim, bk);
        const auto s_t     = ::ge::make_tpc_tensor_2d(sram_s_va, ::ge::kTpcDtFp32, bk, kMmeAttnMTile);
        const auto p_t     = ::ge::make_tpc_tensor_2d(sram_p_va, ::ge::kTpcDtBf16, bk, kMmeAttnMTile);
        const auto o_t     = ::ge::make_tpc_tensor_2d(sram_o_va, ::ge::kTpcDtFp32, kMmeAttnDim, kMmeAttnMTile);
        const auto oacc_t  = ::ge::make_tpc_tensor_2d(sram_oacc_va, ::ge::kTpcDtFp32, kMmeAttnDim, kMmeAttnMTile);
        const auto mlt_t   = ::ge::make_tpc_tensor_2d(sram_ml_va, ::ge::kTpcDtFp32, 4u, kMmeAttnMTile);
        const auto mla_t   = ::ge::make_tpc_tensor_2d(sram_mlacc_va, ::ge::kTpcDtFp32, 2u, kMmeAttnMTile);
        const uint32_t scr_bank = (lp.layer_idx >= 0 && lp.layer_idx < 128)
                                      ? (uint32_t(pi.owner_rank[size_t(lp.layer_idx)]) & 1u)
                                      : 0u;
        const uint32_t slot_idx = scr_slot(q_chunk, tile_kind, lp.rows);
        const uint64_t sbase    = hbm_scr[scr_bank].dev_va + uint64_t(slot_idx) * kSlotBytes;
        const auto upb_t   = ::ge::make_tpc_tensor_2d(sbase, ::ge::kTpcDtInt32, bk, 1u);
        const auto usl_t   = ::ge::make_tpc_tensor_2d(sbase + 4096ULL, ::ge::kTpcDtInt32, bk, 1u);
        const auto mask_t  = ::ge::make_tpc_tensor_2d(sbase + 8192ULL, ::ge::kTpcDtUint32, kMmeAttnMaskW, kMmeAttnBq);

        ops.assign(5u, ::ge::ChainOpSpec{});

        // 0. Gather K_tile [512, bk] into SRAM.
        ops[0].engine_group = ::ge::kScalGroupTpc;
        ops[0].wait_before  = ::ge::ChainBarrierMode::kNone;
        ops[0].tpc.kernel_text_hbm_va = gather_va;
        ops[0].tpc.code_hash          = gather_hash;
        ops[0].tpc.small_vlm          = gather_sv;
        ops[0].tpc.grid_size[0]       = bk;
        ops[0].tpc.grid_size[1]       = 1u;
        ops[0].tpc.box_size[0]        = (bk + tpcs - 1u) / tpcs;
        ops[0].tpc.box_size[1]        = 1u;
        ops[0].tpc.tensors            = {lp.k_cache_t, lp.win_cache_t, upb_t, usl_t, k_out_t};
        ops[0].tpc.srfs               = {bk};

        // 1. MME QK^T: [1024, 512] x [512, bk] -> FP32 S_tile [bk, 1024].
        ops[1].engine_group = ::ge::kScalGroupMme;
        ops[1].wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        ops[1].mme_tmpl     = &pi.qk_tmpl(bk);
        ops[1].mme_addr_a   = lp.q_va + uint64_t(q_start) * kMmeAttnHq * kMmeAttnDim * 2ULL;
        ops[1].mme_addr_b   = sram_k_va;
        ops[1].mme_addr_c   = sram_s_va;

        // 2. Bitmask sparse softmax: S_tile -> P_tile + ml_tile (causality baked in mask_u32, flags=0).
        ops[2].engine_group = ::ge::kScalGroupTpc;
        ops[2].wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        ops[2].tpc.kernel_text_hbm_va = softmax_va;
        ops[2].tpc.code_hash          = softmax_hash;
        ops[2].tpc.small_vlm          = softmax_sv;
        ops[2].tpc.grid_size[0]       = kMmeAttnMTile;
        ops[2].tpc.grid_size[1]       = 1u;
        ops[2].tpc.box_size[0]        = (kMmeAttnMTile + tpcs - 1u) / tpcs;
        ops[2].tpc.box_size[1]        = 1u;
        ops[2].tpc.tensors            = {s_t, mask_t, p_t, mlt_t};
        ops[2].tpc.srfs               = {bk, 0u, 0u, kMmeAttnBq, bk, 0u, kMmeAttnHq, 0u, lp.scale_log2e_bits};

        // 3. MME PV: [1024, bk] x [bk, 512] -> FP32 O_tile [512, 1024].
        ops[3].engine_group = ::ge::kScalGroupMme;
        ops[3].wait_before  = ::ge::ChainBarrierMode::kWaitTpc;
        ops[3].mme_tmpl     = &pi.pv_tmpl(bk);
        ops[3].mme_addr_a   = sram_p_va;
        ops[3].mme_addr_b   = sram_k_va;
        ops[3].mme_addr_c   = sram_o_va;

        // 4. Mode 3 online merge / finalize with PF_FLAG_SINK.
        ops[4].engine_group = ::ge::kScalGroupTpc;
        ops[4].wait_before  = ::ge::ChainBarrierMode::kWaitMme;
        ops[4].tpc.kernel_text_hbm_va = merge_va;
        ops[4].tpc.code_hash          = merge_hash;
        ops[4].tpc.small_vlm          = merge_sv;
        ops[4].tpc.grid_size[0]       = kMmeAttnMTile;
        ops[4].tpc.grid_size[1]       = 1u;
        ops[4].tpc.box_size[0]        = (kMmeAttnMTile + tpcs - 1u) / tpcs;
        ops[4].tpc.box_size[1]        = 1u;
        ops[4].tpc.tensors            = {o_t, mlt_t, oacc_t, mla_t, fin ? lp.out_t : dum, dum,
                                         fin ? lp.attn_sink_t : dum, dum};
        ops[4].tpc.srfs               = {3u, mf, 0u, 0u, kMmeAttnHq, q_start, 0u, lp.rows, 0u, 0u, 0u, 0u, 0u};
    }

    static uint32_t scr_slot(uint32_t q_chunk, uint32_t tile_kind, uint32_t rows = 2048u) noexcept {
        if (q_chunk >= kMaxQChunks) return 0u;
        if (rows <= 2048u && q_chunk < (kMaxQChunks / 2u)) {
            uint32_t bank = 0u;
            if (tile_kind == 3u) {
                bank = 1u;
            } else if (tile_kind == 2u) {
                bank = 2u;
            } else if (tile_kind >= 4u && tile_kind <= 24u) {
                bank = tile_kind - 1u;
            }
            return bank * (kMaxQChunks / 2u) + q_chunk;
        }
        if (tile_kind >= 13u && tile_kind <= 24u && q_chunk < (kMaxQChunks / 2u)) {
            return (tile_kind - 13u) * kMaxQChunks + (kMaxQChunks / 2u) + q_chunk;
        }
        uint32_t bank = 0u;
        if (tile_kind == 3u) {
            bank = 1u;
        } else if (tile_kind == 2u) {
            bank = 2u;
        } else if (tile_kind >= 4u && tile_kind <= 12u) {
            bank = tile_kind - 1u;
        }
        return bank * kMaxQChunks + q_chunk;
    }

    uint64_t chain_key(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp, uint32_t q_chunk,
                       uint32_t tile_kind, uint32_t bk) const noexcept {
        uint64_t key = 14695981039346656037ULL;
        key = mix(key, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(&pi)));
        key = mix(key, static_cast<uint64_t>(lp.layer_idx));
        key = mix(key, static_cast<uint64_t>(q_chunk));
        key = mix(key, static_cast<uint64_t>(tile_kind));
        key = mix(key, static_cast<uint64_t>(bk));
        key = mix(key, pi.epoch);
        return key;
    }

    // Lookup without evicting; returns nullptr on cache miss.
    const ::ge::PreparedChain* find_cached_tile(const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                                                uint32_t q_chunk, uint32_t tile_kind, uint32_t bk) {
        const uint64_t key = chain_key(pi, lp, q_chunk, tile_kind, bk);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid()) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        return nullptr;
    }

    // Prepare and cache (caller must have no in-flight async chains before eviction). Returns nullptr if slab full.
    const ::ge::PreparedChain* prepare_cached_tile(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi,
                                                   const MmeAttnLayerPlan& lp, uint32_t q_chunk, uint32_t tile_kind,
                                                   uint32_t bk) {
        const uint64_t key = chain_key(pi, lp, q_chunk, tile_kind, bk);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid()) {
            it->second.last_use = ++use_tick;
            return &it->second.ch;
        }
        if (chains.size() >= mme_attn_max_ch()) {
            auto victim = chains.begin();
            for (auto it = chains.begin(); it != chains.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
            if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
            chains.erase(victim);
        }
        std::vector<::ge::ChainOpSpec> ops;
        build_tile_ops(pi, lp, q_chunk, tile_kind, bk, ops);
        auto opts = CompactMoeCache::default_chain_opts();
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        ChainEntry ent{};
        ent.last_use = ++use_tick;
        std::string prep_err;
        while (!dev.prepare_chain(ops, ent.ch, opts, &prep_err)) {
            if (chains.empty()) return nullptr;
            auto victim = chains.begin();
            for (auto it = chains.begin(); it != chains.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
            if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
            chains.erase(victim);
        }
        auto ins = chains.insert_or_assign(key, std::move(ent)).first;
        return &ins->second.ch;
    }

    bool launch_tile(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi, const MmeAttnLayerPlan& lp,
                     uint32_t q_chunk, uint32_t tile_kind, uint32_t bk, std::string* err) {
        const uint64_t key = chain_key(pi, lp, q_chunk, tile_kind, bk);
        if (auto it = chains.find(key); it != chains.end() && it->second.ch.valid()) {
            it->second.last_use = ++use_tick;
            return dev.launch_chain_sync(it->second.ch, nullptr, err, 5000.0);
        }
        if (chains.size() >= mme_attn_max_ch()) {
            auto victim = chains.begin();
            for (auto it = chains.begin(); it != chains.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
            if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
            chains.erase(victim);
        }

        std::vector<::ge::ChainOpSpec> ops;
        build_tile_ops(pi, lp, q_chunk, tile_kind, bk, ops);

        auto opts = CompactMoeCache::default_chain_opts();
        opts.min_hbm_slab_free_bytes = 110ULL * 1024ULL * 1024ULL;
        ChainEntry ent{};
        ent.last_use = ++use_tick;
        std::string prep_err;
        while (!dev.prepare_chain(ops, ent.ch, opts, &prep_err)) {
            if (chains.empty()) {
                // Slab full (e.g. after long soak): fall back to allocation-free synchronous launches.
                for (const auto& op : ops) {
                    if (op.engine_group == ::ge::kScalGroupTpc) {
                        if (!dev.launch_tpc_sync(op.tpc, nullptr, err)) return false;
                    } else {
                        if (!dev.launch_mme_sync(*op.mme_tmpl, op.mme_addr_a, op.mme_addr_b, op.mme_addr_c, nullptr,
                                                 err)) {
                            return false;
                        }
                    }
                }
                return true;
            }
            auto victim = chains.begin();
            for (auto it = chains.begin(); it != chains.end(); ++it) {
                if (it->second.last_use < victim->second.last_use) victim = it;
            }
            if (victim->second.ch.valid()) dev.free_prepared_chain(victim->second.ch);
            chains.erase(victim);
        }
        auto ins = chains.insert_or_assign(key, std::move(ent)).first;
        return dev.launch_chain_sync(ins->second.ch, nullptr, err, 5000.0);
    }

    uint32_t* alloc_tile(uint32_t qc, size_t& out_off) {
        out_off = slab_used;
        const size_t need = slab_used + kTileWords;
        if (tile_slab.size() < need) {
            tile_slab.resize(std::max(need, tile_slab.size() * 2u + size_t(kTileWords) * 64u));
        }
        slab_used = need;
        uint32_t* b = tile_slab.data() + out_off;
        std::memset(b + 1024u, 0xFF, 4096u); // usl = -1 (4 KiB)
        std::memset(b + 2048u, 0x00, 8192u); // mask = 0 (8 KiB)
        tile_metas.push_back({qc, 0u, 0u, out_off});
        return b;
    }

    [[maybe_unused]] static uint64_t hash_bytes(const void* data, size_t nbytes) noexcept {
        // Fast FNV-1a over 64-bit words
        uint64_t h = 14695981039346656037ULL;
        const uint8_t* p = static_cast<const uint8_t*>(data);
        size_t i = 0u;
        for (; i + 8u <= nbytes; i += 8u) {
            uint64_t v = 0ULL;
            std::memcpy(&v, p + i, 8u);
            h = (h ^ v) * 1099511628211ULL;
        }
        for (; i < nbytes; ++i) h = (h ^ p[i]) * 1099511628211ULL;
        return h;
    }

    bool run_layer(::ge::DirectScalCard& dev, const MmeAttnPlanIndex& pi, int32_t lid, uint32_t active_rows,
                   std::string* err, const void* crew_key = nullptr, uint32_t rank = 0u, uint32_t world = 1u,
                   bool prior_async = false) {
        if (prior_async) pending_async_attn = true;
        static const bool prof_on = []() { const char* v = std::getenv("BANZ_DSV41_PROF_STEP"); return v && v[0] == '1'; }();
        static thread_local double ma_d2h = 0, ma_build = 0, ma_h2d = 0, ma_launch = 0;
        static thread_local uint64_t ma_ntiles = 0, ma_max_u = 0, ma_qchunks = 0, ma_hits = 0, ma_miss = 0, ma_fast = 0;
        if (prof_on && lid == 0) {
            ma_d2h = ma_build = ma_h2d = ma_launch = 0;
            ma_ntiles = ma_max_u = ma_qchunks = ma_hits = ma_miss = ma_fast = 0;
        }
        auto now = []() { return std::chrono::steady_clock::now(); };
        auto ms  = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };

        const MmeAttnLayerPlan& lp = pi.layers.at(lid);
        const uint32_t eff_rows = std::min(active_rows, lp.rows);
        if (eff_rows == 0u) return true;
        const uint32_t n_qchunks_all = (eff_rows + kMmeAttnBq - 1u) / kMmeAttnBq;
        const bool use_shared = shared_mme_attn_on() && crew_key != nullptr && world > 1u && lid >= 0 && lid < 128;
        const uint32_t owner_rank = use_shared ? (uint32_t(pi.owner_rank[size_t(lid)]) % world) : rank;

        auto t_d0 = prof_on ? now() : std::chrono::steady_clock::time_point{};
        const TileMeta*                                run_metas    = nullptr;
        size_t                                         run_cnt      = 0u;
        std::array<const uint32_t*, kMaxBuildWorkers>  run_slabs{};
        uint64_t                                       run_slab_tag = 0ULL;
        std::shared_ptr<const SharedLayerTiles> shared_sp;

        if (use_shared) {
            auto st = SharedMmeAttnState::for_crew(crew_key);
            st->clear_stale_if_new_step(step_gen);
            if (rank != owner_rank) {
                std::unique_lock<std::mutex> lk(st->mu);
                if (st->cv.wait_for(lk, std::chrono::seconds(10), [&] { return st->layer_gen[size_t(lid)] == step_gen; })) {
                    if (st->layer_failed[size_t(lid)] == 0u) {
                        shared_sp = st->layers[size_t(lid)];
                    }
                }
            }
        }
        if (shared_sp) {
            auto t_b1 = prof_on ? now() : t_d0;
            if (prof_on) {
                ma_build += ms(t_d0, t_b1);
                ma_qchunks += n_qchunks_all;
                ma_ntiles += shared_sp->metas.size();
                if (shared_sp->max_u > ma_max_u) ma_max_u = shared_sp->max_u;
                ++ma_hits;
            }
            run_metas    = shared_sp->metas.data();
            run_cnt      = shared_sp->metas.size();
            for (size_t s = 0u; s < kMaxBuildWorkers; ++s) run_slabs[s] = shared_sp->slabs[s].data();
            run_slab_tag = shared_sp->built_tag;
        } else {
        struct SharedFailGuard {
            std::shared_ptr<SharedMmeAttnState> st;
            int32_t                             lid = -1;
            uint64_t                            gen = 0ULL;
            bool                                armed = false;
            ~SharedFailGuard() {
                if (armed && st) st->fail_layer(lid, gen);
            }
        } fail_guard{use_shared && rank == owner_rank ? SharedMmeAttnState::for_crew(crew_key) : nullptr,
                     lid, step_gen, use_shared && rank == owner_rank};
        if (!have_row_slots) {
            h_row_slots.resize(lp.rows);
            if (!CompactMoeCache::copy_d2h(dev, lp.row_slots_va, h_row_slots.data(),
                                           lp.rows * sizeof(int32_t), err)) {
                return false;
            }
            have_row_slots = true;
        }
        const int32_t* seq_meta = nullptr;
        auto hm_it = host_seq_meta.find(lp.seq_meta_va);
        if (hm_it != host_seq_meta.end() && hm_it->second.ints >= size_t(eff_rows) * 4u) {
            seq_meta = hm_it->second.ptr;
        } else {
            auto sm_it = step_seq_meta.find(lp.seq_meta_va);
            if (sm_it == step_seq_meta.end()) {
                std::vector<int32_t> buf(size_t(eff_rows) * 4u);
                if (!CompactMoeCache::copy_d2h(dev, lp.seq_meta_va, buf.data(), buf.size() * sizeof(int32_t), err)) {
                    return false;
                }
                sm_it = step_seq_meta.emplace(lp.seq_meta_va, std::move(buf)).first;
            }
            seq_meta = sm_it->second.data();
        }
        const int32_t w = static_cast<int32_t>(lp.sliding_window);
        bool needs_bt = false;
        int32_t max_kv_len = 0;
        for (uint32_t q = 0u; q < eff_rows; ++q) {
            const int32_t kvl = seq_meta[size_t(q) * 4u + 0u];
            if (kvl > max_kv_len) max_kv_len = kvl;
            if (kvl > w) needs_bt = true;
        }
        // Key by (mask_va, k_cache_va, w, rr, rs, eff_rows) so reader layers reuse their index-source layer's
        // packed tiles (~31/40 cache hits, ~7-10 MiB total slab per step).
        const uint64_t k_src_va = tensor_va(lp.k_cache_t);
        uint64_t ckey = 14695981039346656037ULL;
        for (uint64_t v : {needs_bt ? lp.mask_va : uint64_t(0), needs_bt ? k_src_va : uint64_t(0),
                           uint64_t(lp.sliding_window), uint64_t(lp.ring_rows),
                           uint64_t(lp.ring_slots), uint64_t(eff_rows)}) {
            ckey = mix(ckey, v);
        }
        const uint32_t n_qchunks = (eff_rows + kMmeAttnBq - 1u) / kMmeAttnBq;
        auto cit = step_packed_tiles.find(ckey);
        const int32_t* mask_ptr = nullptr;
        auto read_mask_direct = [&](uint64_t src_va, size_t ints, const int32_t*& out_ptr) -> bool {
            if (pending_async_attn) {
                if (!dev.wait_chain(err, 5000.0)) return false;
                pending_async_attn = false;
            }
            const size_t nbytes = ints * sizeof(int32_t);
#if defined(__linux__)
            if (!mask_dma_failed && dev.is_open() && nbytes > 0u) {
                if (mask_dma_bytes < nbytes) {
                    if (mask_dma_dev_va != 0ULL) {
                        dev.unmap_host(mask_dma_dev_va);
                        mask_dma_dev_va = 0ULL;
                    }
                    if (mask_dma_host != nullptr && mask_dma_bytes > 0u) {
                        ::munmap(mask_dma_host, mask_dma_bytes);
                        mask_dma_host  = nullptr;
                        mask_dma_bytes = 0u;
                    }
                    constexpr size_t kMinMaskBytes = 20ULL << 20u;
                    const size_t alloc_b = (std::max(nbytes, kMinMaskBytes) + ((2ULL << 20u) - 1u)) & ~((2ULL << 20u) - 1u);
                    void* p = ::mmap(nullptr, alloc_b, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (p != MAP_FAILED) {
                        (void)::madvise(p, alloc_b, MADV_HUGEPAGE);
                        std::memset(p, 0, alloc_b);
                        std::string merr;
                        const uint64_t dva = dev.map_host(p, alloc_b, &merr);
                        if (dva != 0ULL) {
                            mask_dma_host   = p;
                            mask_dma_dev_va = dva;
                            mask_dma_bytes  = alloc_b;
                        } else {
                            ::munmap(p, alloc_b);
                            mask_dma_failed = true;
                        }
                    } else {
                        mask_dma_failed = true;
                    }
                }
                if (mask_dma_dev_va != 0ULL && mask_dma_bytes >= nbytes) {
                    if (!dev.memcpy_d2h(mask_dma_dev_va, src_va, nbytes, nullptr, err)) return false;
                    out_ptr = static_cast<const int32_t*>(mask_dma_host);
                    return true;
                }
            }
#endif
            if (scratch_mask_buf.size() < ints) scratch_mask_buf.resize(ints);
            if (!CompactMoeCache::copy_d2h(dev, src_va, scratch_mask_buf.data(), nbytes, err)) return false;
            out_ptr = scratch_mask_buf.data();
            return true;
        };
        if (cit == step_packed_tiles.end()) {
            const size_t need_ints = size_t(eff_rows) * lp.list_width;
            if (needs_bt) {
                if (!read_mask_direct(lp.mask_va, need_ints, mask_ptr)) return false;
            } else if (w == 0) {
                auto hml_it = host_mask_lists.find(lp.mask_va);
                if (hml_it != host_mask_lists.end() && hml_it->second.ints >= need_ints) {
                    mask_ptr = hml_it->second.ptr;
                } else {
                    if (!read_mask_direct(lp.mask_va, need_ints, mask_ptr)) return false;
                }
            }
        }
        auto t_d1 = prof_on ? now() : t_d0;
        if (prof_on) ma_d2h += ms(t_d0, t_d1);

        if (cit == step_packed_tiles.end()) {
            if (prof_on) ++ma_miss;
            const size_t first_meta = tile_metas.size();
            uint32_t layer_max_u = 0u;
            const int32_t rr = static_cast<int32_t>(lp.ring_rows);
            const int32_t rs = static_cast<int32_t>(lp.ring_slots);
            const int32_t bt_tok = static_cast<int32_t>(lp.block_tokens);
            const int32_t n_cb = static_cast<int32_t>(lp.num_cache_blocks);
            const int32_t rb = static_cast<int32_t>(lp.read_blocks);
            const bool w_pow2 = (w > 0) && ((w & (w - 1)) == 0);
            const int32_t w_mask = w - 1;
            const bool bt_pow2 = (bt_tok > 0) && ((bt_tok & (bt_tok - 1)) == 0);
            int32_t bt_shift = 0;
            if (bt_pow2) { while ((1 << bt_shift) < bt_tok) ++bt_shift; }
            const int32_t bt_mask = bt_tok - 1;

            auto get_bt_row = [&](int32_t slot, uint32_t q_any, const int32_t*& out_ptr) -> bool {
                const uint64_t bkey = mix(lp.bt_va, static_cast<uint64_t>(uint32_t(slot)));
                auto bit = step_bt_rows.find(bkey);
                if (bit == step_bt_rows.end()) {
                    std::vector<int32_t> rowbuf(lp.read_blocks);
                    if (!CompactMoeCache::copy_d2h(dev, lp.bt_va + uint64_t(q_any) * lp.read_blocks * 4ULL,
                                                   rowbuf.data(), rowbuf.size() * 4u, err)) {
                        return false;
                    }
                    bit = step_bt_rows.emplace(bkey, std::move(rowbuf)).first;
                }
                out_ptr = bit->second.data();
                return true;
            };

            // Pre-fetch block_tables rows for all unique active slots once on the owner thread so
            // parallel q-chunk builders never touch device PDMA or mutate step_bt_rows.
            if (needs_bt) {
                for (uint32_t q = 0u; q < eff_rows; ++q) {
                    if (seq_meta[size_t(q) * 4u + 1u] < 0) continue;
                    const int32_t sl = h_row_slots[q];
                    if (sl < 0) continue;
                    const int32_t* dummy_bt = nullptr;
                    if (!get_bt_row(sl, q, dummy_bt)) return false;
                }
            }

            const int32_t max_ci = std::max(0, max_kv_len - w);
            const uint32_t n_thr = (n_qchunks >= 4u && eff_rows >= 256u)
                                       ? std::min<uint32_t>(kMaxBuildWorkers, n_qchunks)
                                       : 1u;
            if (build_workers.size() < n_thr) build_workers.resize(n_thr);

            // When this rank owns the shared layer, workers write directly into persistent per-layer
            // SharedLayerTiles::slabs[tid] (eliminating ~80 MiB/step heap alloc, zero-fill, and single-thread memcpy).
            std::shared_ptr<SharedLayerTiles> target_sp;
            if (use_shared && rank == owner_rank) {
                auto& pool_slot = reuse_shared[size_t(lid)];
                if (!pool_slot || pool_slot.use_count() != 1) {
                    pool_slot = std::make_shared<SharedLayerTiles>();
                }
                target_sp = pool_slot;
                target_sp->metas.clear();
                target_sp->slab_used.fill(0u);
                target_sp->max_u     = 0u;
                target_sp->built_tag = ++next_built_tag;
            }

            struct QcSpan {
                uint32_t tid   = 0u;
                size_t   first = 0u;
                size_t   count = 0u;
            };
            std::vector<QcSpan>   qc_spans(n_qchunks);
            std::atomic<uint32_t> next_qc_idx{0u};

            auto run_worker = [&](uint32_t tid, uint32_t /*qc_beg*/, uint32_t /*qc_end*/) {
                BuildWorkerScratch& ws = build_workers[tid];
                ws.metas.clear();
                ws.max_u = 0u;
                ws.fast_cnt = 0u;
                std::vector<uint32_t>& dst_slab = target_sp ? target_sp->slabs[tid] : ws.slab;
                size_t                 local_used = 0u;
                size_t&                dst_used = target_sp ? target_sp->slab_used[tid] : local_used;
                if (!target_sp) ws.slab.clear();
                if (w > 0 && static_cast<int32_t>(ws.ring_ep.size()) < rr) {
                    ws.ring_ep.assign(size_t(rr), 0u);
                    ws.ring_uid.assign(size_t(rr), 0u);
                }
                if (needs_bt && max_ci <= 131072 && static_cast<int32_t>(ws.comp_ep.size()) < max_ci) {
                    ws.comp_ep.assign(size_t(max_ci), 0u);
                    ws.comp_uid.assign(size_t(max_ci), 0u);
                }
                auto w_alloc_tile = [&](uint32_t qc, size_t& out_off) {
                    out_off = dst_used;
                    const size_t need = out_off + kTileWords;
                    if (dst_slab.size() < need) {
                        dst_slab.resize(std::max(need, dst_slab.size() * 2u + size_t(kTileWords) * 32u));
                    }
                    dst_used = need;
                    uint32_t* base = dst_slab.data() + out_off;
                    std::fill_n(base, kMmeAttnBk, 0xFFFFFFFFu);
                    std::memset(base + 1024u, 0xFF, kMmeAttnBk * sizeof(uint32_t));
                    std::memset(base + 2048u, 0, kMmeAttnBq * kMmeAttnMaskW * sizeof(uint32_t));
                    ws.metas.push_back(TileMeta{qc, 0u, target_sp ? tid : 0u, out_off});
                };
                auto w_reset_ht = [&]() {
                    if (ws.ht_keys.size() != (kHtMask + 1u)) {
                        ws.ht_keys.assign(kHtMask + 1u, 0ULL);
                        ws.ht_vals.assign(kHtMask + 1u, 0u);
                        ws.ht_epoch.assign(kHtMask + 1u, 0u);
                        ws.cur_ht_epoch = 1u;
                    }
                    if (++ws.cur_ht_epoch == 0u) {
                        std::fill(ws.ht_epoch.begin(), ws.ht_epoch.end(), 0u);
                        ws.cur_ht_epoch = 1u;
                    }
                };
                auto w_ht_find_or_insert = [&](uint64_t key, uint32_t next_id, uint32_t& out_id) -> bool {
                    uint32_t idx = static_cast<uint32_t>(mix(key, 0x9e3779b97f4a7c15ULL)) & kHtMask;
                    while (true) {
                        if (ws.ht_epoch[idx] != ws.cur_ht_epoch) {
                            ws.ht_epoch[idx] = ws.cur_ht_epoch;
                            ws.ht_keys[idx]  = key;
                            ws.ht_vals[idx]  = next_id;
                            out_id           = next_id;
                            return true;
                        }
                        if (ws.ht_keys[idx] == key) {
                            out_id = ws.ht_vals[idx];
                            return false;
                        }
                        idx = (idx + 1u) & kHtMask;
                    }
                };
                auto w_lookup_bt = [&](int32_t slot) -> const int32_t* {
                    const uint64_t bkey = mix(lp.bt_va, static_cast<uint64_t>(uint32_t(slot)));
                    auto bit = step_bt_rows.find(bkey);
                    return (bit != step_bt_rows.end()) ? bit->second.data() : nullptr;
                };

                size_t qc_offs[128];
                while (true) {
                    const uint32_t steal = next_qc_idx.fetch_add(1u, std::memory_order_relaxed);
                    if (steal >= n_qchunks) break;
                    const uint32_t qc = n_qchunks - 1u - steal;
                    const uint32_t q0 = qc * kMmeAttnBq;
                    const uint32_t q1 = std::min(q0 + kMmeAttnBq, eff_rows);
                    const size_t base_meta = ws.metas.size();
                    uint32_t u_tot = 0u;
                    uint32_t n_qc_tiles = 0u;

                    int32_t common_slot = -2;
                    bool same_slot = (max_ci <= 131072);
                    for (uint32_t q = q0; q < q1; ++q) {
                        if (seq_meta[size_t(q) * 4u + 1u] < 0) continue;
                        const int32_t sl = h_row_slots[q];
                        if (common_slot == -2) { common_slot = sl; }
                        else if (sl != common_slot) { same_slot = false; break; }
                    }

                    if (same_slot && common_slot >= 0) {
                        ++ws.fast_cnt;
                        if (++ws.flat_epoch == 0u) {
                            std::fill(ws.ring_ep.begin(), ws.ring_ep.end(), 0u);
                            std::fill(ws.comp_ep.begin(), ws.comp_ep.end(), 0u);
                            ws.flat_epoch = 1u;
                        }
                        const uint32_t ep = ws.flat_epoch;
                        const int32_t rslot = (w > 0 && common_slot < rs) ? common_slot : -1;
                        const int32_t ring_pb = ~rslot;
                        const int32_t* bt_row = needs_bt ? w_lookup_bt(common_slot) : nullptr;
                        uint32_t* rep = ws.ring_ep.data();
                        uint32_t* ruid = ws.ring_uid.data();
                        uint32_t* cep = ws.comp_ep.data();
                        uint32_t* cuid = ws.comp_uid.data();

                        for (uint32_t q = q0; q < q1; ++q) {
                            const uint32_t ql = q - q0;
                            const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
                            const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
                            const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                                     static_cast<int32_t>(lp.list_width));
                            if (q_pos < 0 || sc <= 0 || kv_len <= 0) continue;
                            const int32_t qw = (w > 0) ? (w_pow2 ? (q_pos & w_mask) : (q_pos % w)) : 0;
                            const int32_t qr = (w > 0) ? (q_pos % rr) : 0;
                            const int32_t oldest = (w > 0) ? (qw + 1) : 0;
                            const int32_t* lst = mask_ptr ? (mask_ptr + size_t(q) * lp.list_width) : nullptr;
                            const uint32_t m_row_off = 2048u + ql * kMmeAttnMaskW;

                            // 1) Sliding window loop (s < w): zero s<w / e<w branches; fast consecutive walk when q_pos >= w-1.
                            const int32_t w_sc = (w > 0 && rslot >= 0) ? std::min<int32_t>(w, sc) : 0;
                            if (w_sc > 0) {
                                if (q_pos >= w - 1 && kv_len >= w) {
                                    int32_t row = qr - (w - 1);
                                    if (row < 0) row += rr;
                                    for (int32_t s = 0; s < w_sc; ++s) {
                                        uint32_t uid;
                                        if (rep[row] == ep) {
                                            uid = ruid[row];
                                        } else {
                                            uid = u_tot++;
                                            rep[row] = ep;
                                            ruid[row] = uid;
                                            const uint32_t ti = uid >> 10u;
                                            if (ti >= n_qc_tiles) {
                                                size_t off = 0u;
                                                while (n_qc_tiles <= ti) {
                                                    w_alloc_tile(qc, off);
                                                    qc_offs[n_qc_tiles++] = off;
                                                }
                                            }
                                            uint32_t* b = dst_slab.data() + qc_offs[ti];
                                            const uint32_t loc = uid & 1023u;
                                            b[loc] = static_cast<uint32_t>(ring_pb);
                                            b[1024u + loc] = static_cast<uint32_t>(row);
                                        }
                                        const uint32_t ti = uid >> 10u;
                                        const uint32_t loc = uid & 1023u;
                                        dst_slab[qc_offs[ti] + m_row_off + (loc >> 5u)] |= (1u << (loc & 31u));
                                        if (++row == rr) row = 0;
                                    }
                                } else {
                                    for (int32_t s = 0; s < w_sc; ++s) {
                                        int32_t cand = oldest + s;
                                        if (cand >= w) cand -= w;
                                        if (cand > q_pos || cand >= kv_len) continue;
                                        int32_t back = w_pow2 ? ((qw - cand) & w_mask) : (qw - cand + (qw < cand ? w : 0));
                                        int32_t row = qr - back;
                                        if (row < 0) row += rr;
                                        uint32_t uid;
                                        if (rep[row] == ep) {
                                            uid = ruid[row];
                                        } else {
                                            uid = u_tot++;
                                            rep[row] = ep;
                                            ruid[row] = uid;
                                            const uint32_t ti = uid >> 10u;
                                            if (ti >= n_qc_tiles) {
                                                size_t off = 0u;
                                                while (n_qc_tiles <= ti) {
                                                    w_alloc_tile(qc, off);
                                                    qc_offs[n_qc_tiles++] = off;
                                                }
                                            }
                                            uint32_t* b = dst_slab.data() + qc_offs[ti];
                                            const uint32_t loc = uid & 1023u;
                                            b[loc] = static_cast<uint32_t>(ring_pb);
                                            b[1024u + loc] = static_cast<uint32_t>(row);
                                        }
                                        const uint32_t ti = uid >> 10u;
                                        const uint32_t loc = uid & 1023u;
                                        dst_slab[qc_offs[ti] + m_row_off + (loc >> 5u)] |= (1u << (loc & 31u));
                                    }
                                }
                            }
                            // 2) Compressed KV loop (s >= w): branch-free hoisted bt_row path.
                            if (lst != nullptr && bt_row != nullptr && sc > w) {
                                for (int32_t s = w; s < sc; ++s) {
                                    const int32_t e = lst[s];
                                    if (e < w || e >= kv_len) continue;
                                    const int32_t ci = e - w;
                                    uint32_t uid;
                                    if (cep[ci] == ep) {
                                        uid = cuid[ci];
                                    } else {
                                        const int32_t lb = bt_pow2 ? (ci >> bt_shift) : (ci / bt_tok);
                                        if (lb >= rb) continue;
                                        const int32_t phys = bt_row[lb];
                                        if (phys < 0 || phys >= n_cb) continue;
                                        const int32_t sl = bt_pow2 ? (ci & bt_mask) : (ci % bt_tok);
                                        uid = u_tot++;
                                        cep[ci] = ep;
                                        cuid[ci] = uid;
                                        const uint32_t ti = uid >> 10u;
                                        if (ti >= n_qc_tiles) {
                                            size_t off = 0u;
                                            while (n_qc_tiles <= ti) {
                                                w_alloc_tile(qc, off);
                                                qc_offs[n_qc_tiles++] = off;
                                            }
                                        }
                                        uint32_t* b = dst_slab.data() + qc_offs[ti];
                                        const uint32_t loc = uid & 1023u;
                                        b[loc] = static_cast<uint32_t>(phys);
                                        b[1024u + loc] = static_cast<uint32_t>(sl);
                                    }
                                    const uint32_t ti = uid >> 10u;
                                    const uint32_t loc = uid & 1023u;
                                    dst_slab[qc_offs[ti] + m_row_off + (loc >> 5u)] |= (1u << (loc & 31u));
                                }
                            }
                        }
                    } else {
                        const bool bt_pow2 = bt_tok > 0 && (bt_tok & (bt_tok - 1)) == 0;
                        const int32_t bt_shift = bt_pow2 ? __builtin_ctz(static_cast<unsigned>(bt_tok)) : 0;
                        const int32_t bt_mask  = bt_tok - 1;
                        w_reset_ht();
                        for (uint32_t q = q0; q < q1; ++q) {
                            const uint32_t ql = q - q0;
                            const int32_t kv_len = seq_meta[size_t(q) * 4u + 0u];
                            const int32_t q_pos  = seq_meta[size_t(q) * 4u + 1u];
                            const int32_t sc     = std::min<int32_t>(seq_meta[size_t(q) * 4u + 3u],
                                                                     static_cast<int32_t>(lp.list_width));
                            const int32_t slot   = h_row_slots[q];
                            if (q_pos < 0 || sc <= 0 || kv_len <= 0) continue;
                            const int32_t qw = (w > 0) ? (q_pos % w) : 0;
                            const int32_t qr = (w > 0) ? (q_pos % rr) : 0;
                            const int32_t oldest = (w > 0) ? (qw + 1) : 0;
                            const int32_t rslot = (w > 0 && slot >= 0 && slot < rs) ? slot : -1;
                            const int32_t* bt_row = (needs_bt && slot >= 0) ? w_lookup_bt(slot) : nullptr;
                            const int32_t* lst = mask_ptr ? (mask_ptr + size_t(q) * lp.list_width) : nullptr;
                            const uint32_t m_row_off = 2048u + ql * kMmeAttnMaskW;

                            for (int32_t s = 0; s < sc; ++s) {
                                int32_t e = -1;
                                if (s < w) {
                                    int32_t cand = oldest + s;
                                    if (cand >= w) cand -= w;
                                    e = (cand > q_pos) ? -1 : cand;
                                } else if (lst != nullptr) {
                                    e = lst[s];
                                }
                                if (e < 0 || e >= kv_len) continue;
                                int32_t pb = 0, sl = -1;
                                if (e < w) {
                                    if (e <= q_pos && rslot >= 0) {
                                        int32_t back = qw - e;
                                        if (back < 0) back += w;
                                        int32_t row = qr - back;
                                        if (row < 0) row += rr;
                                        pb = ~rslot;
                                        sl = row;
                                    }
                                } else {
                                    const int32_t ci = e - w;
                                    const int32_t lb = bt_pow2 ? (ci >> bt_shift) : (ci / bt_tok);
                                    if (lb < rb && bt_row != nullptr) {
                                        const int32_t phys = bt_row[lb];
                                        if (phys >= 0 && phys < n_cb) { pb = phys; sl = bt_pow2 ? (ci & bt_mask) : (ci % bt_tok); }
                                    }
                                }
                                if (sl < 0) continue;
                                const uint64_t pkey = (static_cast<uint64_t>(static_cast<uint32_t>(pb)) << 32u) |
                                                      static_cast<uint64_t>(static_cast<uint32_t>(sl));
                                uint32_t uid = 0u;
                                const bool added = w_ht_find_or_insert(pkey, u_tot, uid);
                                const uint32_t ti = uid >> 10u;
                                const uint32_t loc = uid & 1023u;
                                while (n_qc_tiles <= ti) {
                                    size_t off = 0u;
                                    w_alloc_tile(qc, off);
                                    qc_offs[n_qc_tiles++] = off;
                                }
                                if (added) {
                                    ++u_tot;
                                    uint32_t* b = dst_slab.data() + qc_offs[ti];
                                    b[loc] = static_cast<uint32_t>(pb);
                                    b[1024u + loc] = static_cast<uint32_t>(sl);
                                }
                                dst_slab[qc_offs[ti] + m_row_off + (loc >> 5u)] |= (1u << (loc & 31u));
                            }
                        }
                    }
                    if (n_qc_tiles == 0u) {
                        size_t off = 0u;
                        w_alloc_tile(qc, off);
                        n_qc_tiles = 1u;
                    }
                    static constexpr uint32_t kMidKinds22[22] = {
                        2u,  4u,  5u,  6u,  7u,  8u,  9u,  10u, 11u, 12u, 13u,
                        14u, 15u, 16u, 17u, 18u, 19u, 20u, 21u, 22u, 23u, 24u};
                    const uint32_t max_ch     = mme_attn_max_ch();
                    const bool     rotate_mid = max_ch >= 8192u;
                    const uint32_t mid_mod    = (max_ch >= 16384u && n_qchunks <= (kMaxQChunks / 2u))
                                                    ? 22u
                                                    : (max_ch >= 12288u ? 10u : 4u);
                    for (uint32_t ti = 0u; ti < n_qc_tiles; ++ti) {
                        const uint32_t kind =
                            (n_qc_tiles == 1u)
                                ? 0u
                                : (ti == 0u ? 1u
                                            : (ti + 1u == n_qc_tiles ? 3u
                                                                     : (rotate_mid ? kMidKinds22[(ti - 1u) % mid_mod] : 2u)));
                        uint32_t bk = kMmeAttnBk;
                        if (kind == 0u || kind == 3u) {
                            const uint32_t u_tile = (u_tot > ti * kMmeAttnBk) ? (u_tot - ti * kMmeAttnBk) : 0u;
                            bk = (u_tile <= 256u) ? 256u : ((u_tile <= 512u) ? 512u : kMmeAttnBk);
                        }
                        ws.metas[base_meta + ti].kind = kind;
                        ws.metas[base_meta + ti].bk   = bk;
                    }
                    if (u_tot > ws.max_u) ws.max_u = u_tot;
                    qc_spans[qc] = QcSpan{tid, base_meta, n_qc_tiles};
                }
                if (!target_sp) ws.slab.resize(dst_used);
            };

            if (n_thr == 1u) {
                run_worker(0u, 0u, n_qchunks);
            } else {
                if (!build_pool) build_pool = std::make_unique<BuildThreadPool>(kMaxBuildWorkers - 1u);
                build_pool->run(n_thr, n_qchunks, run_worker);
            }

            if (target_sp) {
                size_t total_metas = 0u;
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    total_metas += build_workers[t].metas.size();
                    if (build_workers[t].max_u > layer_max_u) layer_max_u = build_workers[t].max_u;
                    if (prof_on) ma_fast += build_workers[t].fast_cnt;
                }
                target_sp->max_u = layer_max_u;
                target_sp->metas.reserve(total_metas);
                for (uint32_t qc = 0u; qc < n_qchunks; ++qc) {
                    const QcSpan& sp = qc_spans[qc];
                    const auto& wm = build_workers[sp.tid].metas;
                    target_sp->metas.insert(target_sp->metas.end(),
                                            wm.begin() + static_cast<std::ptrdiff_t>(sp.first),
                                            wm.begin() + static_cast<std::ptrdiff_t>(sp.first + sp.count));
                }
                const size_t   cnt_built = target_sp->metas.size();
                const uint32_t mu_built  = target_sp->max_u;
                const uint64_t tag_built = target_sp->built_tag;
                cit = step_packed_tiles
                          .emplace(ckey, CachedTiles{0u, cnt_built, mu_built, tag_built, std::move(target_sp)})
                          .first;
            } else {
                std::vector<size_t> slab_bases(n_thr, 0u);
                for (uint32_t t = 0u; t < n_thr; ++t) {
                    const BuildWorkerScratch& ws = build_workers[t];
                    slab_bases[t] = tile_slab.size();
                    tile_slab.insert(tile_slab.end(), ws.slab.begin(), ws.slab.end());
                    if (ws.max_u > layer_max_u) layer_max_u = ws.max_u;
                    if (prof_on) ma_fast += ws.fast_cnt;
                }
                for (uint32_t qc = 0u; qc < n_qchunks; ++qc) {
                    const QcSpan& sp = qc_spans[qc];
                    const auto& wm = build_workers[sp.tid].metas;
                    for (size_t j = 0u; j < sp.count; ++j) {
                        const TileMeta& m = wm[sp.first + j];
                        tile_metas.push_back(TileMeta{m.qc, m.kind, 0u, slab_bases[sp.tid] + m.slab_off, m.bk});
                    }
                }
                const uint64_t tag_built = ++next_built_tag;
                cit = step_packed_tiles
                          .emplace(ckey, CachedTiles{first_meta, tile_metas.size() - first_meta, layer_max_u, tag_built, {}})
                          .first;
            }
        } else if (prof_on) {
            ++ma_hits;
        }
        auto t_b1 = prof_on ? now() : t_d1;
        if (prof_on) {
            ma_build += ms(t_d1, t_b1);
            ma_qchunks += n_qchunks;
            ma_ntiles += cit->second.count;
            if (cit->second.max_u > ma_max_u) ma_max_u = cit->second.max_u;
        }

        if (use_shared && rank == owner_rank) {
            if (!cit->second.shared) {
                auto sp = std::make_shared<SharedLayerTiles>();
                const size_t f0 = cit->second.first;
                const size_t c0 = cit->second.count;
                sp->max_u     = cit->second.max_u;
                sp->built_tag = ++next_built_tag;
                sp->metas.resize(c0);
                sp->slabs[0].resize(c0 * kTileWords);
                sp->slab_used[0] = c0 * kTileWords;
                for (size_t i = 0u; i < c0; ++i) {
                    const TileMeta& src = tile_metas[f0 + i];
                    sp->metas[i] = {src.qc, src.kind, 0u, i * kTileWords, src.bk};
                    std::memcpy(sp->slabs[0].data() + i * kTileWords, tile_slab.data() + src.slab_off, kSlotBytes);
                }
                cit->second.shared = std::move(sp);
            }
            shared_sp = cit->second.shared;
            auto st = fail_guard.st;
            {
                const std::lock_guard<std::mutex> lk(st->mu);
                st->layers[size_t(lid)]       = shared_sp;
                st->layer_failed[size_t(lid)] = 0u;
                st->layer_gen[size_t(lid)]    = step_gen;
            }
            fail_guard.armed = false;
            st->cv.notify_all();
            run_metas    = shared_sp->metas.data();
            run_cnt      = shared_sp->metas.size();
            for (size_t s = 0u; s < kMaxBuildWorkers; ++s) run_slabs[s] = shared_sp->slabs[s].data();
            run_slab_tag = shared_sp->built_tag;
        } else {
            run_metas    = tile_metas.data() + cit->second.first;
            run_cnt      = cit->second.count;
            run_slabs[0] = tile_slab.data();
            run_slab_tag = cit->second.built_tag;
        }
        } // end else (!shared_sp)

        const uint32_t n_qchunks = n_qchunks_all;
        const uint32_t scr_bank  = (lid >= 0 && lid < 128) ? (uint32_t(pi.owner_rank[size_t(lid)]) & 1u) : 0u;
        const uint64_t scr_va    = hbm_scr[scr_bank].dev_va;
        const auto t_b1 = prof_on ? now() : t_d0;
        const size_t cnt = run_cnt;
        if (dev.has_async_chain() && n_qchunks <= kMaxQChunks && cnt > 1u) {
            std::array<uint8_t, kTotalSlots>         used{};
            std::array<const uint32_t*, kTotalSlots> slot_ptr{};
            std::vector<const ::ge::PreparedChain*>& batch_ch = h_batch_ch;
            batch_ch.clear();
            if (batch_ch.capacity() < cnt) batch_ch.reserve(cnt);
            uint32_t flushes_this_layer = 0u;
            bool used_single_fallback = false;
            auto flush_batch = [&](bool is_final) -> bool {
                if (batch_ch.empty()) return true;
                auto t_h0 = prof_on ? now() : t_b1;
                const bool can_reuse_hbm = is_final && flushes_this_layer == 0u && !used_single_fallback &&
                                           run_metas != nullptr && run_slab_tag != 0ULL;
                const bool skip_h2d = can_reuse_hbm &&
                                      last_hbm_scr_metas[scr_bank] == static_cast<const void*>(run_metas) &&
                                      last_hbm_scr_tag[scr_bank] == run_slab_tag &&
                                      last_hbm_scr_cnt[scr_bank] == cnt;
                if (!skip_h2d) {
                    // Only wait for prior compute on THIS scr_bank (group g-2, already finished!), never group g-1!
                    if (hbm_scr_tgt[scr_bank] != 0ULL) {
                        if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                        hbm_scr_tgt[scr_bank] = 0ULL;
                    }
                    // Coalesce contiguous used slots directly into pinned scratch_host_ptr() with async PDMA + 1 CG wait.
                    auto* sb = static_cast<uint8_t*>(dev.scratch_host_ptr());
                    const uint64_t s_dev = dev.scratch_dev_va();
                    const uint64_t s_cap = dev.scratch_bytes();
                    const bool can_async = (sb != nullptr && s_dev != 0ULL && uint64_t(kTotalSlots) * kSlotBytes <= s_cap);
                    uint64_t s_off = 0u;
                    uint64_t last_tgt = 0u;
                    bool pending_h2d = false;
                    uint32_t s = 0u;
                    while (s < kTotalSlots) {
                        if (!used[s]) { ++s; continue; }
                        uint32_t e = s + 1u;
                        while (e < kTotalSlots && used[e]) ++e;
                        const uint32_t run = e - s;
                        const uint64_t run_bytes = uint64_t(run) * kSlotBytes;
                        if (can_async) {
                            if (run >= 64u && build_pool) {
                                const uint32_t cp_thr = std::min<uint32_t>(kMaxBuildWorkers, std::max(1u, run / 16u));
                                build_pool->run(cp_thr, run, [&](uint32_t /*t*/, uint32_t k0, uint32_t k1) {
                                    for (uint32_t k = k0; k < k1; ++k) {
                                        std::memcpy(sb + s_off + uint64_t(k) * kSlotBytes, slot_ptr[s + k], kSlotBytes);
                                    }
                                });
                            } else {
                                for (uint32_t k = 0u; k < run; ++k) {
                                    std::memcpy(sb + s_off + uint64_t(k) * kSlotBytes, slot_ptr[s + k], kSlotBytes);
                                }
                            }
                            if (!dev.submit_pdma_async(::ge::kPdmaHost2Dev, scr_va + uint64_t(s) * kSlotBytes,
                                                       s_dev + s_off, run_bytes, &last_tgt, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                            s_off += run_bytes;
                            pending_h2d = true;
                        } else if (run == 1u) {
                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(s) * kSlotBytes,
                                                           slot_ptr[s], kSlotBytes, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                        } else {
                            h_batch_stage.resize(size_t(run) * kTileWords);
                            for (uint32_t k = 0u; k < run; ++k) {
                                std::memcpy(h_batch_stage.data() + size_t(k) * kTileWords,
                                            slot_ptr[s + k], kSlotBytes);
                            }
                            if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(s) * kSlotBytes,
                                                           h_batch_stage.data(), size_t(run) * kSlotBytes, err)) {
                                last_hbm_scr_metas[scr_bank] = nullptr;
                                last_hbm_scr_tag[scr_bank]   = 0ULL;
                                last_hbm_scr_cnt[scr_bank]   = 0u;
                                return false;
                            }
                        }
                        s = e;
                    }
                    if (pending_h2d && !dev.wait_pdma_cg(::ge::kPdmaHost2Dev, last_tgt, 5000.0, err)) {
                        last_hbm_scr_metas[scr_bank] = nullptr;
                        last_hbm_scr_tag[scr_bank]   = 0ULL;
                        last_hbm_scr_cnt[scr_bank]   = 0u;
                        return false;
                    }
                }
                if (can_reuse_hbm) {
                    last_hbm_scr_metas[scr_bank] = static_cast<const void*>(run_metas);
                    last_hbm_scr_tag[scr_bank]   = run_slab_tag;
                    last_hbm_scr_cnt[scr_bank]   = cnt;
                } else {
                    last_hbm_scr_metas[scr_bank] = nullptr;
                    last_hbm_scr_tag[scr_bank]   = 0ULL;
                    last_hbm_scr_cnt[scr_bank]   = 0u;
                }
                ++flushes_this_layer;
                auto t_h1 = prof_on ? now() : t_b1;
                if (prof_on) ma_h2d += ms(t_h0, t_h1);
                if (!dev.launch_chains_batch_async(batch_ch.data(), batch_ch.size(), err)) return false;
                hbm_scr_tgt[scr_bank] = dev.last_async_chain_target();
                if (is_final) {
                    pending_async_attn = true;
                } else {
                    if (!dev.wait_chain(err, 5000.0)) return false;
                    pending_async_attn = false;
                    hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                }
                if (prof_on) ma_launch += ms(t_h1, now());
                batch_ch.clear();
                used.fill(0u);
                return true;
            };
            for (size_t i = 0u; i < cnt; ++i) {
                const TileMeta& tm = run_metas[i];
                const uint32_t slot = scr_slot(tm.qc, tm.kind, lp.rows);
                if (used[slot] || batch_ch.size() >= kTotalSlots) {
                    if (!flush_batch(false)) return false;
                }
                const ::ge::PreparedChain* ch = find_cached_tile(pi, lp, tm.qc, tm.kind, tm.bk);
                if (ch == nullptr) {
                    // Flush & drain any async attention before prepare_cached_tile can LRU-evict an active chain.
                    if (!batch_ch.empty()) {
                        if (!flush_batch(false)) return false;
                    }
                    if (pending_async_attn) {
                        if (!dev.wait_chain(err, 5000.0)) return false;
                        pending_async_attn = false;
                        hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                    }
                    ch = prepare_cached_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk);
                    if (ch == nullptr) {
                        if (!flush_batch(false)) return false;
                        if (pending_async_attn) {
                            if (!dev.wait_chain(err, 5000.0)) return false;
                            pending_async_attn = false;
                            hbm_scr_tgt[0] = hbm_scr_tgt[1] = 0ULL;
                        }
                        used_single_fallback = true;
                        last_hbm_scr_metas[scr_bank] = nullptr;
                        last_hbm_scr_tag[scr_bank]   = 0ULL;
                        last_hbm_scr_cnt[scr_bank]   = 0u;
                        auto t_h0 = prof_on ? now() : t_b1;
                        if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(slot) * kSlotBytes,
                                                       run_slabs[tm.slab_idx] + tm.slab_off, kSlotBytes, err)) return false;
                        auto t_h1 = prof_on ? now() : t_b1;
                        if (prof_on) ma_h2d += ms(t_h0, t_h1);
                        if (!launch_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk, err)) return false;
                        if (prof_on) ma_launch += ms(t_h1, now());
                        continue;
                    }
                }
                used[slot] = 1u;
                slot_ptr[slot] = run_slabs[tm.slab_idx] + tm.slab_off;
                batch_ch.push_back(ch);
            }
            if (!flush_batch(true)) return false;
        } else {
            if (hbm_scr_tgt[scr_bank] != 0ULL) {
                if (!dev.wait_compute_cg(hbm_scr_tgt[scr_bank], 5000.0, err)) return false;
                hbm_scr_tgt[scr_bank] = 0ULL;
            }
            last_hbm_scr_metas[scr_bank] = nullptr;
            last_hbm_scr_tag[scr_bank]   = 0ULL;
            last_hbm_scr_cnt[scr_bank]   = 0u;
            for (size_t i = 0u; i < cnt; ++i) {
                const TileMeta& tm = run_metas[i];
                const uint32_t slot = scr_slot(tm.qc, tm.kind, lp.rows);
                auto t_h0 = prof_on ? now() : t_b1;
                if (!CompactMoeCache::copy_h2d(dev, scr_va + uint64_t(slot) * kSlotBytes,
                                               run_slabs[tm.slab_idx] + tm.slab_off, kSlotBytes, err)) return false;
                auto t_h1 = prof_on ? now() : t_b1;
                if (prof_on) ma_h2d += ms(t_h0, t_h1);
                if (!launch_tile(dev, pi, lp, tm.qc, tm.kind, tm.bk, err)) return false;
                if (prof_on) ma_launch += ms(t_h1, now());
            }
        }
        if (prof_on && lid == 39) {
            std::fprintf(stderr,
                         "[PROF_MA] rows=%u eff=%u qchunks=%llu tiles=%llu max_u=%llu hit=%llu miss=%llu fast=%llu "
                         "d2h=%.1f build=%.1f h2d=%.1f launch=%.1f tot=%.1f ms\n",
                         lp.rows, eff_rows, static_cast<unsigned long long>(ma_qchunks),
                         static_cast<unsigned long long>(ma_ntiles), static_cast<unsigned long long>(ma_max_u),
                         static_cast<unsigned long long>(ma_hits), static_cast<unsigned long long>(ma_miss),
                         static_cast<unsigned long long>(ma_fast),
                         ma_d2h, ma_build, ma_h2d, ma_launch, ma_d2h + ma_build + ma_h2d + ma_launch);
        }
        return true;
    }
};

} // namespace banz::dsv41

