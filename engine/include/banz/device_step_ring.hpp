// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Lock-Free SPSC Async Emit Queue & Multi-Step Decode Ring
//
// Shared header usable by both Qwen4 and GLM-5.3 runners (CPU-only, zero device dependencies):
//   1. AsyncEmitQueue<T, Capacity>:
//      Lock-free single-producer / single-consumer (SPSC) ring buffer with dedicated background
//      emitter thread. Overlaps step N token detok/JSONL/SSE formatting & stdout write/flush
//      with step N+1 device launch. Zero mutex acquisitions on the hot active-decode path,
//      strict FIFO ordering, Dekker-fenced wakeup & flush barriers, and clean cancel/error sync.
//   2. MultiStepRingState:
//      Bounded on-device multi-step decode ring bookkeeping (1..kMaxRingSteps consecutive steps)
//      with fail-closed eligibility gating, EOS/cancel rollback tracking, and telemetry counters.

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace banz {

// ============================================================================
// 1. Lock-Free SPSC Async Emit Queue (Item #10: Async Host-Device Pipelining)
// ============================================================================

template <typename T, size_t Capacity = 1024u>
class AsyncEmitQueue {
    static_assert(Capacity >= 4u && ((Capacity & (Capacity - 1u)) == 0u),
                  "AsyncEmitQueue Capacity must be a power of 2 >= 4");

public:
    using SinkFn = std::function<bool(const T&)>;

    struct Stats {
        uint64_t enqueued        = 0ULL;
        uint64_t emitted         = 0ULL;
        uint64_t errors          = 0ULL;
        uint64_t ring_full_spins = 0ULL;
        uint64_t flushes         = 0ULL;
        uint64_t max_depth       = 0ULL;
    };

    AsyncEmitQueue() = default;
    AsyncEmitQueue(const AsyncEmitQueue&) = delete;
    AsyncEmitQueue& operator=(const AsyncEmitQueue&) = delete;

    ~AsyncEmitQueue() {
        flush_and_stop();
    }

    static constexpr size_t capacity() noexcept { return Capacity; }

    // Starts the background consumer thread with `sink`. Returns false if already running or empty sink.
    bool start(SinkFn sink) {
        if (!sink || running_.load(std::memory_order_acquire)) return false;
        sink_ = std::move(sink);
        tail_.store(0ULL, std::memory_order_relaxed);
        head_.store(0ULL, std::memory_order_relaxed);
        emitted_seq_.store(0ULL, std::memory_order_relaxed);
        stop_requested_.store(false, std::memory_order_relaxed);
        consumer_sleeping_.store(false, std::memory_order_relaxed);
        flush_waiters_.store(0u, std::memory_order_relaxed);
        error_count_.store(0ULL, std::memory_order_relaxed);
        ring_full_spins_.store(0ULL, std::memory_order_relaxed);
        flush_count_.store(0ULL, std::memory_order_relaxed);
        max_depth_.store(0ULL, std::memory_order_relaxed);
        running_.store(true, std::memory_order_release);
        worker_ = std::thread([this]() { consumer_loop(); });
        return true;
    }

    bool is_running() const noexcept {
        return running_.load(std::memory_order_acquire);
    }

    // Non-blocking lock-free SPSC push (returns false if ring is currently full or not running).
    // Producer thread ONLY.
    bool try_enqueue(T item) noexcept(std::is_nothrow_move_assignable_v<T>) {
        if (!running_.load(std::memory_order_acquire)) return false;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        const uint64_t h = head_.load(std::memory_order_acquire);
        if ((t - h) >= static_cast<uint64_t>(Capacity)) {
            return false;
        }
        slots_[static_cast<size_t>(t & kMask)] = std::move(item);
        tail_.store(t + 1ULL, std::memory_order_release);
        const uint64_t depth = (t + 1ULL) - h;
        uint64_t prev_max = max_depth_.load(std::memory_order_relaxed);
        if (depth > prev_max) max_depth_.store(depth, std::memory_order_relaxed);
        wake_consumer_if_sleeping();
        return true;
    }

    // Backpressure-safe lock-free SPSC push (never drops a frame while running).
    // Producer thread ONLY.
    bool enqueue(T item) {
        if (!running_.load(std::memory_order_acquire)) return false;
        const uint64_t t = tail_.load(std::memory_order_relaxed);
        uint32_t spins = 0u;
        for (;;) {
            const uint64_t h = head_.load(std::memory_order_acquire);
            if ((t - h) < static_cast<uint64_t>(Capacity)) {
                slots_[static_cast<size_t>(t & kMask)] = std::move(item);
                tail_.store(t + 1ULL, std::memory_order_release);
                const uint64_t depth = (t + 1ULL) - h;
                const uint64_t prev_max = max_depth_.load(std::memory_order_relaxed);
                if (depth > prev_max) max_depth_.store(depth, std::memory_order_relaxed);
                wake_consumer_if_sleeping();
                return true;
            }
            if (!running_.load(std::memory_order_acquire) ||
                stop_requested_.load(std::memory_order_acquire)) {
                return false;
            }
            ring_full_spins_.fetch_add(1ULL, std::memory_order_relaxed);
            wake_consumer_if_sleeping();
            if (++spins < 32u) {
                std::this_thread::yield();
            } else {
                // Brief condition wait until consumer advances `emitted_seq_` / frees slots.
                wait_until_emitted(h + 1ULL);
                spins = 0u;
            }
        }
    }

    // Synchronous FIFO ordering barrier: blocks until EVERY previously enqueued item has
    // finished executing `sink_(item)`. Must be called before emitting terminal `done`,
    // `cancelled`, `error`, or `slot_evicted` frames so zero reordering can occur.
    // Producer thread ONLY.
    void flush() {
        if (!running_.load(std::memory_order_acquire)) return;
        flush_count_.fetch_add(1ULL, std::memory_order_relaxed);
        const uint64_t target = tail_.load(std::memory_order_acquire);
        if (emitted_seq_.load(std::memory_order_acquire) >= target) return;
        wake_consumer_if_sleeping();
        wait_until_emitted(target);
    }

    // Clean cancel/error synchronization barrier: drains all already-queued frames in exact FIFO
    // order before the caller emits a cancel/error frame.
    void sync_cancel() {
        flush();
    }

    // Drains all queued items, signals stop, and joins the consumer thread cleanly.
    void flush_and_stop() {
        if (!running_.load(std::memory_order_acquire)) {
            if (worker_.joinable()) worker_.join();
            return;
        }
        flush();
        stop_requested_.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            wake_cv_.notify_all();
        }
        if (worker_.joinable()) {
            worker_.join();
        }
        running_.store(false, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(flush_mtx_);
            flush_cv_.notify_all();
        }
    }

    bool has_error() const noexcept {
        return error_count_.load(std::memory_order_acquire) > 0ULL;
    }

    uint64_t error_count() const noexcept {
        return error_count_.load(std::memory_order_acquire);
    }

    uint64_t pending_approx() const noexcept {
        const uint64_t t = tail_.load(std::memory_order_acquire);
        const uint64_t e = emitted_seq_.load(std::memory_order_acquire);
        return (t > e) ? (t - e) : 0ULL;
    }

    Stats stats() const noexcept {
        Stats s{};
        s.enqueued        = tail_.load(std::memory_order_acquire);
        s.emitted         = emitted_seq_.load(std::memory_order_acquire);
        s.errors          = error_count_.load(std::memory_order_acquire);
        s.ring_full_spins = ring_full_spins_.load(std::memory_order_relaxed);
        s.flushes         = flush_count_.load(std::memory_order_relaxed);
        s.max_depth       = max_depth_.load(std::memory_order_relaxed);
        return s;
    }

private:
    static constexpr uint64_t kMask = static_cast<uint64_t>(Capacity - 1u);
    static constexpr uint32_t kConsumerHotSpins = 64u;

    void wake_consumer_if_sleeping() noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (consumer_sleeping_.load(std::memory_order_relaxed)) {
            std::lock_guard<std::mutex> lk(wake_mtx_);
            wake_cv_.notify_one();
        }
    }

    void wait_until_emitted(uint64_t target_seq) {
        if (emitted_seq_.load(std::memory_order_acquire) >= target_seq) return;
        flush_waiters_.fetch_add(1u, std::memory_order_seq_cst);
        {
            std::unique_lock<std::mutex> lk(flush_mtx_);
            flush_cv_.wait(lk, [&]() {
                return emitted_seq_.load(std::memory_order_acquire) >= target_seq ||
                       !running_.load(std::memory_order_acquire);
            });
        }
        flush_waiters_.fetch_sub(1u, std::memory_order_release);
    }

    void notify_flush_waiters_if_any() noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (flush_waiters_.load(std::memory_order_relaxed) > 0u) {
            std::lock_guard<std::mutex> lk(flush_mtx_);
            flush_cv_.notify_all();
        }
    }

    void consumer_loop() {
        uint32_t idle_spins = 0u;
        for (;;) {
            uint64_t h = head_.load(std::memory_order_relaxed);
            const uint64_t t = tail_.load(std::memory_order_acquire);
            if (h < t) {
                idle_spins = 0u;
                while (h < t) {
                    T item = std::move(slots_[static_cast<size_t>(h & kMask)]);
                    head_.store(h + 1ULL, std::memory_order_release);
                    bool ok = false;
                    try {
                        ok = sink_(item);
                    } catch (const std::exception&) {
                        ok = false;
                    }
                    if (!ok) {
                        error_count_.fetch_add(1ULL, std::memory_order_release);
                    }
                    ++h;
                    emitted_seq_.store(h, std::memory_order_release);
                }
                notify_flush_waiters_if_any();
                continue;
            }
            if (stop_requested_.load(std::memory_order_acquire)) {
                // Re-check tail after observing stop_requested_ so no final item is missed.
                if (tail_.load(std::memory_order_acquire) == h) {
                    notify_flush_waiters_if_any();
                    break;
                }
                continue;
            }
            if (++idle_spins <= kConsumerHotSpins) {
                std::this_thread::yield();
                continue;
            }
            std::unique_lock<std::mutex> lk(wake_mtx_);
            consumer_sleeping_.store(true, std::memory_order_seq_cst);
            if (tail_.load(std::memory_order_acquire) == h &&
                !stop_requested_.load(std::memory_order_acquire)) {
                wake_cv_.wait(lk, [&]() {
                    return tail_.load(std::memory_order_acquire) != head_.load(std::memory_order_relaxed) ||
                           stop_requested_.load(std::memory_order_acquire);
                });
            }
            consumer_sleeping_.store(false, std::memory_order_relaxed);
            idle_spins = 0u;
        }
    }

    std::array<T, Capacity> slots_{};
    SinkFn                  sink_{};
    std::thread             worker_{};

    alignas(64) std::atomic<uint64_t> tail_{0ULL};
    alignas(64) std::atomic<uint64_t> head_{0ULL};
    alignas(64) std::atomic<uint64_t> emitted_seq_{0ULL};
    alignas(64) std::atomic<bool>     running_{false};
    std::atomic<bool>                 stop_requested_{false};
    std::atomic<bool>                 consumer_sleeping_{false};
    std::atomic<uint32_t>             flush_waiters_{0u};
    std::atomic<uint64_t>             error_count_{0ULL};
    std::atomic<uint64_t>             ring_full_spins_{0ULL};
    std::atomic<uint64_t>             flush_count_{0ULL};
    std::atomic<uint64_t>             max_depth_{0ULL};

    std::mutex              wake_mtx_{};
    std::condition_variable wake_cv_{};
    std::mutex              flush_mtx_{};
    std::condition_variable flush_cv_{};
};

// ============================================================================
// 2. Bounded On-Device Multi-Step Ring Bookkeeping (Item #13: Async Step Ring)
// ============================================================================

struct MultiStepRingEntry {
    static constexpr uint32_t kMaxSlots = 32u;

    uint64_t step_seq       = 0ULL;
    uint64_t fence_target   = 0ULL;
    uint32_t batch_size     = 0u;
    bool     committed      = false;
    bool     stop_triggered = false;
    std::array<uint32_t, kMaxSlots> slot_ids{};
    std::array<uint32_t, kMaxSlots> seq_pos{};
    std::array<int32_t,  kMaxSlots> out_tokens{};
};

class MultiStepRingState {
public:
    static constexpr uint32_t kMaxRingSteps     = 8u;
    static constexpr uint32_t kDefaultRingDepth = 4u;
    static constexpr uint32_t kMaxSlots         = MultiStepRingEntry::kMaxSlots;

    explicit MultiStepRingState(uint32_t depth = kDefaultRingDepth) noexcept {
        set_depth(depth);
    }

    void set_depth(uint32_t depth) noexcept {
        depth_ = std::max(1u, std::min(depth, kMaxRingSteps));
    }

    uint32_t depth() const noexcept { return depth_; }
    uint32_t size() const noexcept { return count_; }
    bool empty() const noexcept { return count_ == 0u; }
    bool full() const noexcept { return count_ >= depth_; }

    void reset() noexcept {
        head_ = 0u;
        tail_ = 0u;
        count_ = 0u;
        next_seq_ = 1ULL;
    }

    // Fail-closed eligibility gate for consecutive multi-step decode bursts.
    // Guarantees zero starvation of waiting prefills, zero interference with host sampling
    // (which needs full-vocab logits D2H per step) or speculative verify blocks (already multi-token).
    static constexpr bool can_launch_multi_step(bool lever_on,
                                                uint32_t batch_size,
                                                bool any_host_sample,
                                                bool any_spec_active,
                                                bool has_pending_prefill,
                                                uint32_t min_remaining_budget) noexcept {
        if (!lever_on) return false;
        if (batch_size == 0u || batch_size > kMaxSlots) return false;
        if (any_host_sample || any_spec_active || has_pending_prefill) return false;
        return min_remaining_budget >= 2u;
    }

    static constexpr uint32_t choose_burst_steps(uint32_t min_remaining_budget,
                                                 uint32_t configured_depth = kDefaultRingDepth) noexcept {
        if (min_remaining_budget <= 1u) return (min_remaining_budget == 0u) ? 0u : 1u;
        const uint32_t cap = (configured_depth < 1u)
                                 ? 1u
                                 : ((configured_depth > kMaxRingSteps) ? kMaxRingSteps : configured_depth);
        return (min_remaining_budget < cap) ? min_remaining_budget : cap;
    }

    // Pushes one step entry into the bounded ring. Returns false if ring is full or batch_size invalid.
    bool push_step(MultiStepRingEntry entry) noexcept {
        if (count_ >= depth_ || entry.batch_size == 0u || entry.batch_size > kMaxSlots) {
            return false;
        }
        if (entry.step_seq == 0ULL) entry.step_seq = next_seq_++;
        ring_[tail_] = entry;
        tail_ = (tail_ + 1u) % kMaxRingSteps;
        ++count_;
        ++total_steps_ringed_;
        if (count_ > max_inflight_) max_inflight_ = count_;
        return true;
    }

    const MultiStepRingEntry* peek_oldest() const noexcept {
        if (count_ == 0u) return nullptr;
        return &ring_[head_];
    }

    MultiStepRingEntry* peek_oldest_mut() noexcept {
        if (count_ == 0u) return nullptr;
        return &ring_[head_];
    }

    bool pop_oldest(MultiStepRingEntry& out) noexcept {
        if (count_ == 0u) return false;
        out = ring_[head_];
        head_ = (head_ + 1u) % kMaxRingSteps;
        --count_;
        return true;
    }

    // Records a multi-step burst completion (count >= 2).
    void record_burst(uint32_t steps_executed) noexcept {
        if (steps_executed >= 2u) ++total_bursts_;
    }

    // Marks stop/EOS/cancel on `slot_idx` and discards any speculative queued entries
    // AFTER the oldest entry (returning the number of speculative entries discarded).
    uint32_t handle_stop_or_cancel(uint32_t slot_idx) noexcept {
        (void)slot_idx;
        if (count_ == 0u) {
            ++stop_rollbacks_;
            return 0u;
        }
        ring_[head_].stop_triggered = true;
        const uint32_t discarded = (count_ > 1u) ? (count_ - 1u) : 0u;
        if (discarded > 0u) {
            tail_ = (head_ + 1u) % kMaxRingSteps;
            count_ = 1u;
        }
        ++stop_rollbacks_;
        return discarded;
    }

    uint64_t total_steps_ringed() const noexcept { return total_steps_ringed_; }
    uint64_t total_bursts() const noexcept { return total_bursts_; }
    uint64_t stop_rollbacks() const noexcept { return stop_rollbacks_; }
    uint32_t max_inflight() const noexcept { return max_inflight_; }

private:
    std::array<MultiStepRingEntry, kMaxRingSteps> ring_{};
    uint32_t depth_              = kDefaultRingDepth;
    uint32_t head_               = 0u;
    uint32_t tail_               = 0u;
    uint32_t count_              = 0u;
    uint64_t next_seq_           = 1ULL;
    uint64_t total_steps_ringed_ = 0ULL;
    uint64_t total_bursts_       = 0ULL;
    uint64_t stop_rollbacks_     = 0ULL;
    uint32_t max_inflight_       = 0u;
};

} // namespace banz
