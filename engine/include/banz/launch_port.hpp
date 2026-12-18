// Banz F1 Engine: the card calls of one live step, behind one interface.
//
// StepExecutor::execute_live_step reaches the card only through LaunchPort, so the same dispatch runs against a
// recording port on CPU (engine/tests/test_launch_port.cpp) and against a DirectScalCard on hardware. The methods
// carry the card's own names and arguments; DirectScalLaunchPort forwards each one unchanged and lets the card's
// defaults stand where the executor never passes them (chain timeout, Cout1 address).
#pragma once

#include "banz/abort_coordinator.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace banz {

class LaunchPort {
public:
    virtual ~LaunchPort() = default;

    // State the dispatch reads before and between launches.
    virtual bool                 is_open() const noexcept                                          = 0;
    virtual bool                 poisoned() const noexcept                                         = 0;
    virtual void                 set_abort(::ge::AbortCoordinator* coord, uint64_t epoch) noexcept = 0;
    virtual uint64_t             kernel_epoch() const noexcept                                     = 0;
    virtual bool                 has_qman_chain_sync() const noexcept                              = 0;
    virtual ::ge::TpcBinningInfo tpc_binning() const noexcept                                      = 0;
    virtual uint32_t             chain_num_tpc() const noexcept                                    = 0;

    // Multi-op chains.
    virtual bool prepare_chain(const std::vector<::ge::ChainOpSpec>& ops, ::ge::PreparedChain& out,
                               const ::ge::ChainBuildOptions& opts, std::string* err)                = 0;
    virtual bool launch_chain_sync(const ::ge::PreparedChain& chain, ::ge::LaunchTimingUs* timing,
                                   std::string* err)                                                  = 0;
    virtual void free_prepared_chain(::ge::PreparedChain& chain) noexcept                            = 0;
    // Async chains (one CCB a chain, no host wait) and the one wait that drains them all.
    virtual bool has_async_chain() const noexcept                                                     = 0;
    virtual bool launch_chain_async(const ::ge::PreparedChain& chain, std::string* err)               = 0;
    virtual bool launch_chains_batch_async(const ::ge::PreparedChain* const* chains, size_t count, std::string* err) {
        for (size_t i = 0u; i < count; ++i) {
            if (!launch_chain_async(*chains[i], err)) return false;
        }
        return true;
    }
    virtual bool wait_chain(std::string* err)                                                          = 0;

    // Single launches, prepared once and relaunched, or staged per call.
    virtual bool prepare_tpc_launch(const ::ge::TpcLaunchParams& params, ::ge::PreparedLaunch& out,
                                    std::string* err, bool invalidate_icache)                         = 0;
    virtual bool prepare_mme_launch(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t addr_a, uint64_t addr_b,
                                    uint64_t addr_c, ::ge::PreparedLaunch& out, std::string* err)    = 0;
    virtual bool launch_prepared_sync(const ::ge::PreparedLaunch& launch, ::ge::LaunchTimingUs* timing,
                                      std::string* err, uint64_t expected_code_hash)                  = 0;
    virtual void free_prepared_launch(::ge::PreparedLaunch& launch) noexcept                         = 0;
    virtual bool launch_tpc_sync(const ::ge::TpcLaunchParams& params, ::ge::LaunchTimingUs* timing,
                                 std::string* err)                                                    = 0;
    virtual bool launch_mme_sync(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t addr_a, uint64_t addr_b,
                                 uint64_t addr_c, ::ge::LaunchTimingUs* timing, std::string* err)    = 0;

    // Host to device copy (engram rows).
    virtual bool memcpy_h2d(uint64_t dst_hbm_va, uint64_t src_host_dev_va, uint64_t bytes, double* elapsed_us,
                            std::string* err)                                                         = 0;
};

// The hardware port: every call goes to one DirectScalCard with the same arguments. Callers check card() first.
class DirectScalLaunchPort final : public LaunchPort {
public:
    explicit DirectScalLaunchPort(::ge::DirectScalCard* card = nullptr) noexcept : card_(card) {}

    void                  reset(::ge::DirectScalCard* card) noexcept { card_ = card; }
    ::ge::DirectScalCard* card() const noexcept { return card_; }

    bool is_open() const noexcept override { return card_->is_open(); }
    bool poisoned() const noexcept override { return card_->poisoned(); }
    void set_abort(::ge::AbortCoordinator* coord, uint64_t epoch) noexcept override { card_->set_abort(coord, epoch); }
    uint64_t kernel_epoch() const noexcept override { return card_->kernel_epoch(); }
    bool has_qman_chain_sync() const noexcept override { return card_->has_qman_chain_sync(); }
    ::ge::TpcBinningInfo tpc_binning() const noexcept override { return card_->tpc_binning(); }
    uint32_t chain_num_tpc() const noexcept override { return card_->chain_num_tpc(); }

    bool prepare_chain(const std::vector<::ge::ChainOpSpec>& ops, ::ge::PreparedChain& out,
                       const ::ge::ChainBuildOptions& opts, std::string* err) override {
        return card_->prepare_chain(ops, out, opts, err);
    }
    bool launch_chain_sync(const ::ge::PreparedChain& chain, ::ge::LaunchTimingUs* timing,
                           std::string* err) override {
        return card_->launch_chain_sync(chain, timing, err);
    }
    void free_prepared_chain(::ge::PreparedChain& chain) noexcept override { card_->free_prepared_chain(chain); }
    bool has_async_chain() const noexcept override { return card_->has_async_chain(); }
    bool launch_chain_async(const ::ge::PreparedChain& chain, std::string* err) override {
        return card_->launch_chain_async(chain, err);
    }
    bool launch_chains_batch_async(const ::ge::PreparedChain* const* chains, size_t count,
                                   std::string* err) override {
        return card_->launch_chains_batch_async(chains, count, err);
    }
    bool wait_chain(std::string* err) override { return card_->wait_chain(err); }

    bool prepare_tpc_launch(const ::ge::TpcLaunchParams& params, ::ge::PreparedLaunch& out, std::string* err,
                            bool invalidate_icache) override {
        return card_->prepare_tpc_launch(params, out, err, invalidate_icache);
    }
    bool prepare_mme_launch(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t addr_a, uint64_t addr_b,
                            uint64_t addr_c, ::ge::PreparedLaunch& out, std::string* err) override {
        return card_->prepare_mme_launch(tmpl, addr_a, addr_b, addr_c, out, err);
    }
    bool launch_prepared_sync(const ::ge::PreparedLaunch& launch, ::ge::LaunchTimingUs* timing, std::string* err,
                              uint64_t expected_code_hash) override {
        return card_->launch_prepared_sync(launch, timing, err, expected_code_hash);
    }
    void free_prepared_launch(::ge::PreparedLaunch& launch) noexcept override {
        card_->free_prepared_launch(launch);
    }
    bool launch_tpc_sync(const ::ge::TpcLaunchParams& params, ::ge::LaunchTimingUs* timing,
                         std::string* err) override {
        return card_->launch_tpc_sync(params, timing, err);
    }
    bool launch_mme_sync(const ::ge::MmeDescriptorTemplate& tmpl, uint64_t addr_a, uint64_t addr_b, uint64_t addr_c,
                         ::ge::LaunchTimingUs* timing, std::string* err) override {
        return card_->launch_mme_sync(tmpl, addr_a, addr_b, addr_c, timing, err);
    }

    bool memcpy_h2d(uint64_t dst_hbm_va, uint64_t src_host_dev_va, uint64_t bytes, double* elapsed_us,
                    std::string* err) override {
        return card_->memcpy_h2d(dst_hbm_va, src_host_dev_va, bytes, elapsed_us, err);
    }

private:
    ::ge::DirectScalCard* card_ = nullptr;
};

} // namespace banz
