// SPDX-License-Identifier: Apache-2.0
#pragma once

// The rank order all-reduce of the DeepSeek 1214 parity runs (e2 HANDOFF C3): P2's TP4 golden sums every rank's
// tensor left to right in rank order in the tensor's own dtype, rounding after each add (p2golden/tp_sim.py), so the
// engine's collectives do the same on the host while one thread per rank drives its card in one process. Any world.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace banz {

enum class ReduceDtype : uint8_t {
    Bf16 = 0u, // each add in FP32, rounded to BF16 (nearest even), as torch adds two BF16 tensors
    Fp32,      // each add in FP32
};

// parts[0] + parts[1] + ... in that order, `count` values each, rounded to `dtype` after each add, into `out`.
void rank_order_sum(const std::vector<const void*>& parts, void* out, size_t count, ReduceDtype dtype);

// One collective shared by the rank threads of a world. Every rank calls all_reduce with its own host buffer; all
// ranks meet at a zero-allocation atomic spin barrier, sum disjoint slices in parallel in strict left-to-right rank
// order directly into every rank's buffer, then synchronize and return. A call with a rank outside the world, a rank
// arriving twice, or a size or dtype the others disagree with fails every rank of that collective; abort() releases
// every waiter with a failure and fails every later call.
class RankOrderReduce {
public:
    explicit RankOrderReduce(uint32_t world);
    ~RankOrderReduce();
    bool     all_reduce(uint32_t rank, void* data, size_t bytes, ReduceDtype dtype, std::string* err);
    void     abort();
    uint32_t world() const noexcept { return world_; }

private:
    struct alignas(64) Slot {
        std::atomic<uint64_t> seen_gen{0u};
        void*                 data  = nullptr;
        size_t                bytes = 0u;
        ReduceDtype           dtype = ReduceDtype::Fp32;
    };

    uint32_t                   world_;
    std::unique_ptr<Slot[]>    slots_;
    alignas(64) std::atomic<uint32_t> arrived_{0u};
    alignas(64) std::atomic<uint32_t> done_{0u};
    alignas(64) std::atomic<uint64_t> gen_{0u};
    alignas(64) std::atomic<bool>     aborted_{false};
};

} // namespace banz
