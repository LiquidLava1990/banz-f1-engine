// Persistent gather workers for the DeepSeek V4.1 Flash 1214 engram (lane P10). One decode step gathers both engram
// layers' rows (lanes x 2 layers x 24 rows of 264 B, dequantized into BF16); on one thread that is 1.43 us a row from
// the resident table (8 lanes 0.55 ms, 32 lanes 2.28 ms). The pool splits the step's (layer, position) work over
// `workers` threads, the caller being one of them, with no thread spawn per step (EngramHost::gather spawns threads
// per call, and only for 64 positions or more). EngramHost::gather is const and writes only its own output rows, so
// disjoint position ranges run at once; the result is bit equal to EngramHost::gather.
#pragma once
#include "banz/dsv41_engram.hpp"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace banz::dsv41 {

class EngramGatherPool {
public:
    EngramGatherPool(const EngramHost& host, uint32_t workers) : host_(host), workers_(std::max(1u, workers)) {
        errs_.resize(workers_);
        for (uint32_t w = 1u; w < workers_; ++w) threads_.emplace_back([this, w] { loop(w); });
    }
    ~EngramGatherPool() {
        {
            std::lock_guard<std::mutex> g(mu_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& t : threads_) t.join();
    }
    EngramGatherPool(const EngramGatherPool&)            = delete;
    EngramGatherPool& operator=(const EngramGatherPool&) = delete;

    uint32_t workers() const noexcept { return workers_; }

    // Every engram layer of `n` positions: outs[li] receives [n][width] for li in [0, layers), from ids
    // [n][layers][cols] (engram_hash). `world` is the TP degree (EngramHost::gather's zero rule). One caller at a
    // time. Refuses (false, err) exactly where EngramHost::gather would, e.g. a row outside its layer's table.
    bool gather(const int64_t* ids, size_t n, uint32_t world, uint16_t* const* outs, std::string* err) {
        if (ids == nullptr || outs == nullptr || world == 0u) {
            return fail(err, "engram pool: ids or outs is null, or world is 0");
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            job_     = Job{ids, n, world, outs};
            pending_ = workers_ - 1u;
            ++gen_;
        }
        start_.notify_all();
        run_part(0u);
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [this] { return pending_ == 0u; });
        return collect(err);
    }

private:
    struct Job {
        const int64_t*   ids   = nullptr;
        size_t           n     = 0u;
        uint32_t         world = 1u;
        uint16_t* const* outs  = nullptr;
    };

    static bool fail(std::string* err, const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    }

    void loop(uint32_t w) {
        uint64_t seen = 0u;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mu_);
                start_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
            }
            run_part(w);
            std::lock_guard<std::mutex> g(mu_);
            if (--pending_ == 0u) done_.notify_one();
        }
    }

    // Worker w's share of the flattened (layer, position) items: at most one EngramHost::gather call per layer.
    void run_part(uint32_t w) {
        const auto&  t      = host_.tables();
        const size_t n      = job_.n;
        const size_t total  = size_t(t.layers()) * n;
        const size_t stride = size_t(t.layers()) * t.cols();
        const size_t e      = total * (w + 1u) / workers_;
        errs_[w].clear();
        for (size_t i = total * w / workers_; i < e;) {
            const uint32_t li  = uint32_t(i / n);
            const size_t   pos = i % n;
            const size_t   cnt = std::min(e - i, n - pos);
            if (!host_.gather(li, job_.ids + pos * stride, cnt, job_.world, 1u, job_.outs[li] + pos * t.width(),
                              &errs_[w])) {
                return;
            }
            i += cnt;
        }
    }

    bool collect(std::string* err) const {
        for (const auto& e : errs_) {
            if (!e.empty()) return fail(err, e);
        }
        return true;
    }

    const EngramHost&        host_;
    const uint32_t           workers_;
    std::vector<std::thread> threads_;
    std::vector<std::string> errs_;
    std::mutex               mu_;
    std::condition_variable  start_, done_;
    Job                      job_;
    uint64_t                 gen_     = 0u;
    uint32_t                 pending_ = 0u;
    bool                     stop_    = false;
};

}  // namespace banz::dsv41
