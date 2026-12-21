// Persistent gather workers for the DeepSeek V4.1 Flash 1214 engram (lane P10). One decode step gathers both engram
// layers' rows (lanes x 2 layers x 24 rows of 264 B, dequantized into BF16); on one thread that is 1.43 us a row from
// the resident table (8 lanes 0.55 ms, 32 lanes 2.28 ms). The pool splits the step's (layer, position) work over
// `workers` threads, the caller being one of them, with no thread spawn per step (EngramHost::gather spawns threads
// per call, and only for 64 positions or more). EngramHost::gather is const and writes only its own output rows, so
// disjoint position ranges run at once; the result is bit equal to EngramHost::gather.
#pragma once
#include "banz/dsv41_engram.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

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
        if (n == 0u || host_.tables().layers() == 0u) return true;
        const size_t   total  = size_t(host_.tables().layers()) * n;
        const uint32_t active = static_cast<uint32_t>(std::min<size_t>(workers_, total));
        const bool     steal  = (active > 1u && total >= kStealMinItems);
        if (active <= 1u) {
            job_ = Job{ids, n, world, outs, nullptr, -1, false};
            run_part(0u, 1u);
            return collect(err, 1u);
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            job_     = Job{ids, n, world, outs, nullptr, -1, steal};
            active_  = active;
            pending_.store(active - 1u, std::memory_order_release);
            next_idx_.store(0u, std::memory_order_relaxed);
            failed_.store(false, std::memory_order_relaxed);
            ++gen_;
        }
        start_.notify_all();
        run_part(0u, active);
        wait_workers();
        return collect(err, active);
    }

    // Gather a single engram layer `single_li` across up to `workers_` threads (allows overlapping L1/L14 with L0..L13).
    bool gather_layer(uint32_t single_li, const int64_t* ids, size_t n, uint32_t world, uint16_t* out,
                      std::string* err) {
        if (ids == nullptr || out == nullptr || world == 0u || single_li >= host_.tables().layers()) {
            return fail(err, "engram pool: invalid gather_layer args");
        }
        if (n == 0u) return true;
        const uint32_t active = static_cast<uint32_t>(std::min<size_t>(workers_, n));
        const bool     steal  = (active > 1u && n >= kStealMinItems);
        if (active <= 1u) {
            job_ = Job{ids, n, world, nullptr, out, static_cast<int32_t>(single_li), false};
            run_part(0u, 1u);
            return collect(err, 1u);
        }
        {
            std::lock_guard<std::mutex> g(mu_);
            job_     = Job{ids, n, world, nullptr, out, static_cast<int32_t>(single_li), steal};
            active_  = active;
            pending_.store(active - 1u, std::memory_order_release);
            next_idx_.store(0u, std::memory_order_relaxed);
            failed_.store(false, std::memory_order_relaxed);
            ++gen_;
        }
        start_.notify_all();
        run_part(0u, active);
        wait_workers();
        return collect(err, active);
    }

private:
    static constexpr size_t kStealMinItems = 128u;
    static constexpr size_t kStealChunk    = 16u;

    struct Job {
        const int64_t*   ids        = nullptr;
        size_t           n          = 0u;
        uint32_t         world      = 1u;
        uint16_t* const* outs       = nullptr;
        uint16_t*        single_out = nullptr;
        int32_t          single_li  = -1;
        bool             steal      = false;
    };

    static bool fail(std::string* err, const std::string& msg) {
        if (err != nullptr) *err = msg;
        return false;
    }

    void loop(uint32_t w) {
        uint64_t seen = 0u;
        for (;;) {
            uint32_t active = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                start_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen   = gen_;
                active = active_;
            }
            if (w < active) {
                run_part(w, active);
                if (pending_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> g(mu_);
                    done_.notify_one();
                }
            }
        }
    }

    // Worker w's share of the flattened (layer, position) items: dynamic work-stealing for large prefill chunks
    // (eliminates NUMA/OS straggler tails across 24 workers), static partitioning for small decode batches.
    void run_part(uint32_t w, uint32_t active) {
        const auto&  t      = host_.tables();
        const size_t n      = job_.n;
        const size_t stride = size_t(t.layers()) * t.cols();
        errs_[w].clear();
        if (job_.single_li >= 0) {
            const uint32_t li = static_cast<uint32_t>(job_.single_li);
            if (job_.steal) {
                for (;;) {
                    if (failed_.load(std::memory_order_relaxed)) return;
                    const size_t pos = next_idx_.fetch_add(kStealChunk, std::memory_order_relaxed);
                    if (pos >= n) return;
                    const size_t cnt = std::min(kStealChunk, n - pos);
                    if (!host_.gather(li, job_.ids + pos * stride, cnt, job_.world, 1u,
                                      job_.single_out + pos * t.width(), &errs_[w])) {
                        failed_.store(true, std::memory_order_relaxed);
                        return;
                    }
                }
            }
            const size_t pos = n * w / active;
            const size_t e   = n * (w + 1u) / active;
            if (pos < e) {
                (void)host_.gather(li, job_.ids + pos * stride, e - pos, job_.world, 1u,
                                   job_.single_out + pos * t.width(), &errs_[w]);
            }
            return;
        }
        const size_t total = size_t(t.layers()) * n;
        if (job_.steal) {
            for (;;) {
                if (failed_.load(std::memory_order_relaxed)) return;
                const size_t b = next_idx_.fetch_add(kStealChunk, std::memory_order_relaxed);
                if (b >= total) return;
                const size_t e = std::min(total, b + kStealChunk);
                for (size_t i = b; i < e;) {
                    const uint32_t li  = uint32_t(i / n);
                    const size_t   pos = i % n;
                    const size_t   cnt = std::min(e - i, n - pos);
                    if (!host_.gather(li, job_.ids + pos * stride, cnt, job_.world, 1u,
                                      job_.outs[li] + pos * t.width(), &errs_[w])) {
                        failed_.store(true, std::memory_order_relaxed);
                        return;
                    }
                    i += cnt;
                }
            }
        }
        const size_t e = total * (w + 1u) / active;
        for (size_t i = total * w / active; i < e;) {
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

    void wait_workers() {
        for (uint32_t spin = 0u; spin < 200u; ++spin) {
            if (pending_.load(std::memory_order_acquire) == 0u) return;
#if defined(__x86_64__) || defined(_M_X64)
            _mm_pause();
#endif
        }
        if (pending_.load(std::memory_order_acquire) == 0u) return;
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, [this] { return pending_.load(std::memory_order_acquire) == 0u; });
    }

    bool collect(std::string* err, uint32_t active) const {
        for (uint32_t w = 0u; w < active; ++w) {
            if (!errs_[w].empty()) return fail(err, errs_[w]);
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
    std::atomic<size_t>      next_idx_{0u};
    std::atomic<bool>        failed_{false};
    uint64_t                 gen_     = 0u;
    uint32_t                 active_  = 0u;
    std::atomic<uint32_t>    pending_{0u};
    bool                     stop_    = false;
};

}  // namespace banz::dsv41
