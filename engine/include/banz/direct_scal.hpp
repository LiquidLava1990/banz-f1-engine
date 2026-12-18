// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz/abort_coordinator.hpp"
#include "banz/bnzw_loader.hpp"
#include "banz/c_abi.h"
#include "banz/contracts.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kv_int4.hpp"
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"
#include "banz/sram_arena.hpp"
#include "banz/step_executor.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>

namespace ge {

// The module of `rank` in BANZ_ALLOWED_MODULES (default DirectScalCard::kDefaultAllowedModules), fail-closed: an
// empty or unparsable list, or a rank past its end, is refused with the reason in `err`.
bool resolve_module_id_for_rank(uint32_t rank, uint32_t& out_module_id, std::string& err);
// Uploads every loaded canonical kernel of `reg` into one HBM arena of `card`, registers each image at its VA and
// invalidates the TPC I-cache; `out_arena` owns the text (free_hbm when done).
bool upload_tpc_registry_to_hbm(DirectScalCard& card, TpcKernelRegistry& reg, HbmAlloc& out_arena,
                                std::string* err_msg);

inline constexpr uint64_t kDefaultWaitFlightTimeoutMs = 5000ull;

// Double-buffered Depth-2 Async flight slot holding Host-ECB patch slabs and userspace spin fence.
struct AsyncFlightSlot {
    uint64_t              submitted_step_id = 0;
    uint64_t              target_fence = 0;
    std::atomic<uint64_t> host_completed_fence{0}; // Polled via <1us _mm_pause() spin_wait
    uint32_t              recipe_base_index0 = kRecipeBaseIndex0;
    uint32_t              patched_descriptors = 0;
};

// Clean-room Direct-SCAL C++20 runtime (zero synLaunch on hot path).
// Dynamically resolves `scal_*` symbols from libscal.so (matching Intel Apache-2.0 HCL/scal.h)
// when `dry_run_cpu_only == 0`, or operates cleanly in CPU-only contract mode for host CI.
class DirectScalRuntime {
public:
    explicit DirectScalRuntime(const GeEngineConfig& cfg);
    ~DirectScalRuntime();

    DirectScalRuntime(const DirectScalRuntime&) = delete;
    DirectScalRuntime& operator=(const DirectScalRuntime&) = delete;

    GeStatus init();
    void     shutdown() noexcept;
    GeStatus load_model(const char* bnzw_dir,
                        const char* mme_cache_path,
                        const char* spec_json_path);
    GeStatus submit_step(const GeStepBatch& batch, GeStepResult& out_res);
    GeStatus submit_step_v2(const GeStepBatch& batch,
                            const GeTokenIo& io,
                            GeStepResult& out_res);
    GeStatus wait_flight(uint32_t flight_slot);

    uint32_t select_draft_k(uint32_t active_decode_seqs) const noexcept;
    bool     scal_loaded() const noexcept { return live_card_ != nullptr && live_card_->is_open(); }
    bool     model_loaded() const noexcept { return model_loaded_; }
    uint64_t sram_base_addr() const noexcept { return sram_base_addr_; }
    uint64_t sram_size_bytes() const noexcept { return sram_size_bytes_; }

    void     set_sram_base_addr(uint64_t base_addr);
    void     set_sram_window(uint64_t base_addr, uint64_t size_bytes);
    void     set_live_step_buffers(const banz::LiveStepBuffers& bufs) { live_bufs_ = bufs; }
    void     set_wait_timeout_ms(uint64_t timeout_ms) noexcept { wait_timeout_ms_ = timeout_ms; }
    uint64_t wait_timeout_ms() const noexcept { return wait_timeout_ms_; }

    const std::string&    last_error() const noexcept { return last_error_; }
    void                  clear_error() noexcept { last_error_.clear(); }

    const GeEngineConfig&      config() const noexcept { return cfg_; }
    SramArena&                 sram() noexcept { return sram_; }
    PagedInt4KvPool&           kv_pool() noexcept { return kv_pool_; }
    const BnzwLoader&          bnzw_loader() const noexcept { return loader_; }
    const LayerGraph&          layer_graph() const noexcept { return graph_; }
    const MmeDescriptorCache&  mme_cache() const noexcept { return mme_cache_; }
    const TpcKernelRegistry&   tpc_registry() const noexcept { return tpc_reg_; }
    const DirectScalCard*      live_card() const noexcept { return live_card_.get(); }
    const AbortCoordinator*    abort_coordinator() const noexcept { return abort_coord_.get(); }
    const banz::StepExecutor*  step_executor() const noexcept { return step_exec_.get(); }

private:
    GeStatus fail(GeStatus st, const std::string& msg);
    GeStatus validate_batch(const GeStepBatch& batch, uint32_t& out_total_rows);

    GeEngineConfig                      cfg_;
    uint64_t                            sram_base_addr_  = 0ull;
    uint64_t                            sram_size_bytes_ = 0ull;
    SramArena                           sram_;
    PagedInt4KvPool                     kv_pool_;
    AsyncFlightSlot                     flights_[kAsyncFlightDepth];
    uint64_t                            next_fence_      = 1ull;
    uint64_t                            wait_timeout_ms_ = kDefaultWaitFlightTimeoutMs;
    bool                                model_loaded_    = false;

    std::unique_ptr<DirectScalCard>     live_card_;
    std::unique_ptr<AbortCoordinator>   abort_coord_;
    uint64_t                            abort_epoch_     = 0ull;
    std::thread                         bg_work_thread_;
    std::atomic<bool>                   bg_stop_{false};

    BnzwLoader                          loader_{};
    BnzwHbmResident                     live_weights_{};
    HbmAlloc                            live_tpc_text_arena_{};
    TpcKernelRegistry                   tpc_reg_{};
    LayerGraph                          graph_{};
    MmeDescriptorCache                  mme_cache_{};
    banz::LiveStepBuffers               live_bufs_{};
    std::unique_ptr<banz::StepExecutor> step_exec_;
    std::string                         last_error_;
};

} // namespace ge
