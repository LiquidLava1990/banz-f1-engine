// SPDX-License-Identifier: Apache-2.0
#pragma once

// The recording LaunchPort of the CPU dispatch tests (moved from test_launch_port.cpp so the 1214 driver test
// runs the same port): every card call becomes a tagged byte log; TPC grids and MME addresses are kept too.
#include "banz/launch_port.hpp"
#include "banz/step_executor.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <type_traits>
#include <vector>

namespace banz::testing {

// Byte log of the port calls: a tag per call, then its arguments field by field (no padding, no host pointers).
class CallLog {
public:
    void tag(const char* name) {
        bytes_.append(name);
        bytes_.push_back('\0');
        names_.emplace_back(name);
    }
    template <typename T>
    void pod(const T& v) {
        static_assert(std::is_trivially_copyable_v<T>, "pod() takes plain values");
        bytes_.append(reinterpret_cast<const char*>(&v), sizeof(T));
    }
    void text(const std::string& s) {
        pod(s.size());
        bytes_.append(s);
    }
    const std::string&              bytes() const noexcept { return bytes_; }
    const std::vector<std::string>& names() const noexcept { return names_; }

private:
    std::string              bytes_;
    std::vector<std::string> names_;
};

inline size_t count_calls(const std::vector<std::string>& names, size_t begin, size_t end, const std::string& prefix) {
    size_t n = 0u;
    for (size_t i = begin; i < end && i < names.size(); ++i) {
        n += (names[i].rfind(prefix, 0) == 0u) ? 1u : 0u;
    }
    return n;
}

inline void put_params(CallLog& log, const ge::TpcLaunchParams& p) {
    log.pod(p.kernel_text_hbm_va);
    log.pod(p.tensors.size());
    for (const auto& t : p.tensors) {
        log.pod(t);
    }
    log.pod(p.srfs.size());
    for (const uint32_t s : p.srfs) {
        log.pod(s);
    }
    log.pod(p.base_cord);
    log.pod(p.grid_size);
    log.pod(p.box_size);
    log.pod(p.small_vlm);
    log.pod(p.wr_rate_limit_rst_token);
    log.pod(p.rd_rate_limit_rst_token);
    log.pod(p.code_hash);
}

inline void put_tmpl(CallLog& log, const ge::MmeDescriptorTemplate& t) {
    log.pod(t.key.m);
    log.pod(t.key.k);
    log.pod(t.key.n);
    log.pod(t.key.dtype);
    log.pod(t.key.trans_a);
    log.pod(t.key.trans_b);
    log.pod(t.key.out_dtype);
    log.pod(t.key.batch);
    log.pod(t.dwords);
    log.pod(t.descs.size());
    for (const auto& d : t.descs) {
        log.pod(d.activation);
        log.pod(d.engine_id);
        log.pod(d.dwords);
        log.pod(d.delta_a);
        log.pod(d.delta_b);
        log.pod(d.delta_c);
        log.pod(d.delta_cout1);
    }
    log.pod(t.a_addr_lo_idx);
    log.pod(t.b_addr_lo_idx);
    log.pod(t.c_addr_lo_idx);
    log.pod(t.sob_addr_idx);
    log.pod(t.cout1_addr_lo_idx);
    log.pod(t.delta_a);
    log.pod(t.delta_b);
    log.pod(t.delta_c);
    log.pod(t.delta_cout1);
}

inline void put_chain_op(CallLog& log, const ge::ChainOpSpec& op) {
    log.pod(op.engine_group);
    log.pod(op.wait_before);
    log.pod(op.signal_after);
    log.pod(op.tpc_start_engine);
    log.pod(op.flags);
    log.pod(op.kind);
    log.pod(op.signal_sob_slot);
    put_params(log, op.tpc);
    log.pod(op.mme_tmpl != nullptr);
    if (op.mme_tmpl != nullptr) {
        put_tmpl(log, *op.mme_tmpl);
    }
    log.pod(op.mme_addr_a);
    log.pod(op.mme_addr_b);
    log.pod(op.mme_addr_c);
    log.pod(op.mme_addr_cout1);
    log.pod(op.wave_op9 != nullptr);
    log.pod(op.wait_sob_mask);
    log.pod(op.mme_b2b_reads);
    log.pod(op.mme_b2b_writes);
    log.pod(op.mme_b2b_read_count);
    log.pod(op.mme_b2b_write_count);
    log.pod(op.mme_b2b_footprint_valid);
    log.pod(op.row_balance.lane);
    log.pod(op.row_balance.peer_rows);
    log.pod(op.row_balance.mode);
}

// A card that runs nothing: it records each call and hands out deterministic launch images. `fail_name` makes the
// `fail_nth` call of that name fail; `before_call` runs before every recorded call (abort injection).
class RecordingPort final : public banz::LaunchPort {
public:
    CallLog                  log;
    uint64_t                 epoch      = 7u;
    bool                     chain_sync = false;
    std::string              fail_name;
    int                      fail_nth   = 0;
    std::function<void(int)> before_call;
    std::vector<uint32_t>    tpc_grids;          // grid x of every TPC launch the port saw
    std::vector<size_t>      tpc_tensor_counts;  // tensor count of every TPC launch the port saw
    std::vector<std::array<uint64_t, 3>> mme_abc; // A, B and C of every MME launch the port saw, chained ones too
    size_t                   fail_index = static_cast<size_t>(-1);  // log index of the call that failed
    bool                     async_chain     = false;  // has_async_chain
    size_t                   in_flight       = 0u;     // async chains launched since the last wait_chain
    size_t                   max_in_flight   = 0u;     // the most async chains in flight at once
    size_t                   freed_in_flight = 0u;     // chains freed while still in flight (must stay 0)
    std::set<uint64_t>       in_flight_vas;            // images of the async chains in flight

    bool is_open() const noexcept override { return true; }
    bool poisoned() const noexcept override { return false; }
    void set_abort(ge::AbortCoordinator* coord, uint64_t e) noexcept override {
        begin("set_abort");
        log.pod(coord != nullptr);
        log.pod(e);
    }
    uint64_t           kernel_epoch() const noexcept override { return epoch; }
    bool               has_qman_chain_sync() const noexcept override { return chain_sync; }
    ge::TpcBinningInfo tpc_binning() const noexcept override { return ge::TpcBinningInfo{}; }
    uint32_t           chain_num_tpc() const noexcept override { return 24u; }

    bool prepare_chain(const std::vector<ge::ChainOpSpec>& ops, ge::PreparedChain& out,
                       const ge::ChainBuildOptions& opts, std::string* err) override {
        const bool fail = begin("prepare_chain");
        log.pod(ops.size());
        for (const auto& op : ops) {
            put_chain_op(log, op);
            note_chain_tpc(op);
            if (op.engine_group == ge::kScalGroupMme) mme_abc.push_back({op.mme_addr_a, op.mme_addr_b, op.mme_addr_c});
        }
        log.pod(opts);
        if (failed(fail, err)) {
            return false;
        }
        out                 = ge::PreparedChain{};
        out.tpc_exec_dev_va = next_image();
        out.tpc_image_bytes = 256u;
        out.op_count        = static_cast<uint32_t>(ops.size());
        out.kernel_epoch    = epoch;
        return true;
    }
    bool launch_chain_sync(const ge::PreparedChain& chain, ge::LaunchTimingUs* timing, std::string* err) override {
        const bool fail = begin("launch_chain");
        log.pod(chain.tpc_exec_dev_va);
        log.pod(chain.op_count);
        log.pod(timing != nullptr);
        return !failed(fail, err) && timed(timing, 6.0);
    }
    void free_prepared_chain(ge::PreparedChain& chain) noexcept override {
        begin("free_chain");
        log.pod(chain.tpc_exec_dev_va);
        freed_in_flight += in_flight_vas.count(chain.tpc_exec_dev_va);
        chain = ge::PreparedChain{};
    }
    bool has_async_chain() const noexcept override { return async_chain; }
    bool launch_chain_async(const ge::PreparedChain& chain, std::string* err) override {
        const bool fail = begin("launch_chain_async");
        log.pod(chain.tpc_exec_dev_va);
        log.pod(chain.op_count);
        if (failed(fail, err)) {
            return false;
        }
        in_flight_vas.insert(chain.tpc_exec_dev_va);
        max_in_flight = std::max(max_in_flight, ++in_flight);
        return true;
    }
    bool wait_chain(std::string* err) override {
        const bool fail = begin("wait_chain");
        log.pod(in_flight);
        if (failed(fail, err)) {
            return false;
        }
        in_flight = 0u;
        in_flight_vas.clear();
        return true;
    }

    bool prepare_tpc_launch(const ge::TpcLaunchParams& params, ge::PreparedLaunch& out, std::string* err,
                            bool invalidate_icache) override {
        const bool fail = begin("prepare_tpc");
        put_params(log, params);
        log.pod(invalidate_icache);
        note_tpc(params);
        if (failed(fail, err)) {
            return false;
        }
        out = image(ge::kScalGroupTpc, params.code_hash);
        return true;
    }
    bool prepare_mme_launch(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                            ge::PreparedLaunch& out, std::string* err) override {
        const bool fail = begin("prepare_mme");
        put_tmpl(log, tmpl);
        log.pod(a);
        log.pod(b);
        log.pod(c);
        mme_abc.push_back({a, b, c});
        if (failed(fail, err)) {
            return false;
        }
        out = image(ge::kScalGroupMme, 0x55u);
        return true;
    }
    bool launch_prepared_sync(const ge::PreparedLaunch& launch, ge::LaunchTimingUs* timing, std::string* err,
                              uint64_t expected_code_hash) override {
        const bool fail = begin("launch_prepared");
        log.pod(launch.exec_dev_va);
        log.pod(timing != nullptr);
        log.pod(expected_code_hash);
        return !failed(fail, err) && timed(timing, 2.0);
    }
    void free_prepared_launch(ge::PreparedLaunch& launch) noexcept override {
        begin("free_launch");
        log.pod(launch.exec_dev_va);
        launch = ge::PreparedLaunch{};
    }
    bool launch_tpc_sync(const ge::TpcLaunchParams& params, ge::LaunchTimingUs* timing, std::string* err) override {
        const bool fail = begin("launch_tpc");
        put_params(log, params);
        log.pod(timing != nullptr);
        note_tpc(params);
        return !failed(fail, err) && timed(timing, 3.0);
    }
    bool launch_mme_sync(const ge::MmeDescriptorTemplate& tmpl, uint64_t a, uint64_t b, uint64_t c,
                         ge::LaunchTimingUs* timing, std::string* err) override {
        const bool fail = begin("launch_mme");
        put_tmpl(log, tmpl);
        log.pod(a);
        log.pod(b);
        log.pod(c);
        mme_abc.push_back({a, b, c});
        log.pod(timing != nullptr);
        return !failed(fail, err) && timed(timing, 4.0);
    }
    bool memcpy_h2d(uint64_t dst, uint64_t src, uint64_t bytes, double* elapsed_us, std::string* err) override {
        const bool fail = begin("memcpy_h2d");
        log.pod(dst);
        log.pod(src);
        log.pod(bytes);
        log.pod(elapsed_us != nullptr);
        if (failed(fail, err)) {
            return false;
        }
        if (elapsed_us != nullptr) {
            *elapsed_us = 5.0;
        }
        return true;
    }

    // LiveStepBuffers::collective_cb records here too, in call order.
    bool collective(const banz::OpDispatchRecord& op, uint64_t act_va, std::string* err) {
        const bool fail = begin("collective");
        log.text(op.op_name);
        log.pod(op.op_kind);
        log.pod(act_va);
        return !failed(fail, err);
    }

private:
    // Records the call and says whether it is the one set to fail.
    bool begin(const char* name) {
        log.tag(name);
        if (before_call) {
            before_call(calls_);
        }
        ++calls_;
        const bool named = !fail_name.empty() && fail_name == name;
        const bool fail  = named && (seen_[name]++ == fail_nth);
        if (fail) {
            fail_index = log.names().size() - 1u;
        }
        return fail;
    }
    static bool failed(bool fail, std::string* err) {
        if (fail && err != nullptr) {
            *err = "injected failure";
        }
        return fail;
    }
    static bool timed(ge::LaunchTimingUs* timing, double us) {
        if (timing != nullptr) {
            timing->total_us = us;
        }
        return true;
    }
    ge::PreparedLaunch image(uint8_t group, uint64_t hash) {
        ge::PreparedLaunch pl{};
        pl.exec_dev_va  = next_image();
        pl.image_bytes  = 256u;
        pl.engine_group = group;
        pl.kernel_epoch = epoch;
        pl.code_hash    = hash;
        return pl;
    }
    uint64_t next_image() {
        next_va_ += 0x1000u;
        return next_va_;
    }
    void note_tpc(const ge::TpcLaunchParams& p) {
        tpc_grids.push_back(p.grid_size[0]);
        tpc_tensor_counts.push_back(p.tensors.size());
    }
    void note_chain_tpc(const ge::ChainOpSpec& op) {
        if (op.engine_group == ge::kScalGroupTpc) {
            note_tpc(op.tpc);
        }
    }

    int                        calls_   = 0;
    uint64_t                   next_va_ = 0x0000007000000000ull;
    std::map<std::string, int> seen_;
};

} // namespace banz::testing
