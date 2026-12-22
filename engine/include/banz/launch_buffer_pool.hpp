// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <exception>
#include <mutex>
#include <unordered_map>
#include <vector>

namespace ge {

// Keeps freed launch buffers for the next launch of the same size.
// SCAL finds free memory by walking its whole list of holes, and the engine prepares and frees thousands of small
// launch images per prompt slice, so that walk was most of the launch cost. Buffers stay valid SCAL buffers: the
// owner hands them back with `drain` before SCAL is closed or when SCAL runs out of memory.
class LaunchBufferPool {
public:
    static constexpr uint64_t kClassBytes = 256ULL;

    explicit LaunchBufferPool(uint64_t max_bytes = 0ULL) noexcept : max_bytes_(max_bytes) {}

    // Size every pooled allocation must ask SCAL for, so any buffer of a class fits any request of that class.
    static constexpr uint64_t class_bytes(uint64_t bytes) noexcept {
        return (bytes + kClassBytes - 1ULL) & ~(kClassBytes - 1ULL);
    }

    void set_limit(uint64_t max_bytes) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        max_bytes_ = max_bytes;
    }

    // Returns a kept buffer that holds `bytes`, or nullptr when the caller has to ask SCAL.
    void* take(uint64_t bytes) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        const auto it = free_.find(class_bytes(bytes));
        if (it == free_.end() || it->second.empty()) return nullptr;
        void* buf = it->second.back();
        it->second.pop_back();
        held_bytes_ -= it->first;
        return buf;
    }

    // Keeps `buf`. Returns false when the pool is full, and the caller must free it through SCAL.
    bool put(void* buf, uint64_t bytes) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        const uint64_t size = class_bytes(bytes);
        if (buf == nullptr || size == 0ULL || held_bytes_ + size > max_bytes_) return false;
        try {
            free_[size].push_back(buf);
        } catch (const std::exception&) {
            return false;
        }
        held_bytes_ += size;
        return true;
    }

    // Hands every kept buffer to `free_one` and returns how many bytes that released.
    template <typename FreeOne>
    uint64_t drain(FreeOne&& free_one) noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        for (const auto& entry : free_) {
            for (void* buf : entry.second) free_one(buf);
        }
        free_.clear();
        const uint64_t released = held_bytes_;
        held_bytes_ = 0ULL;
        return released;
    }

    uint64_t held_bytes() const noexcept {
        const std::lock_guard<std::mutex> lock(mu_);
        return held_bytes_;
    }

private:
    mutable std::mutex                             mu_;
    std::unordered_map<uint64_t, std::vector<void*>> free_;
    uint64_t                                       held_bytes_ = 0ULL;
    uint64_t                                       max_bytes_  = 0ULL;
};

}  // namespace ge
