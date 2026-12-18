// SPDX-License-Identifier: Apache-2.0

#include "banz/hybrid_allreduce.hpp"
#include "banz_dsv41_meta_batch.hpp"

#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

struct HcclCall {
    size_t count  = 0u;
    int    dtype  = -1;
    int    result = 0;
} g_call;

int mock_allreduce(const void*, void*, size_t count, int dtype, int, void*, void*) {
    g_call.count = count;
    g_call.dtype = dtype;
    return g_call.result;
}

std::span<const uint8_t> bytes(std::span<const int32_t> values) {
    return {reinterpret_cast<const uint8_t*>(values.data()), values.size_bytes()};
}

void test_meta_slab() {
    using namespace banz::dsv41::meta;
    const std::array layouts{LayerBytes{3, 16u, 20u}, LayerBytes{9, 16u, 28u}};
    MetaSlab slab(layouts);
    assert(reinterpret_cast<uintptr_t>(slab.data()) % kMetaAlignment == 0u);
    assert(slab.size() % kMetaAlignment == 0u);
    for (size_t i = 0; i < slab.layers(); ++i) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(slab.data());
        assert((base + slab.slice(i).seq_meta_offset) % kMetaAlignment == 0u);
        assert((base + slab.slice(i).mask_offset) % kMetaAlignment == 0u);
    }

    const std::array<int32_t, 4> meta0{1, 2, 3, 4};
    const std::array<int32_t, 5> mask0{5, 6, 7, 8, 9};
    const std::array<int32_t, 4> meta1{10, 11, 12, 13};
    const std::array<int32_t, 7> mask1{14, 15, 16, 17, 18, 19, 20};
    const uint8_t* const initial = slab.data();
    for (int step = 0; step < 100; ++step) {
        slab.clear();
        assert(slab.pack(0u, bytes(meta0), bytes(mask0)));
        assert(slab.pack(1u, bytes(meta1), bytes(mask1)));
        assert(slab.data() == initial);
    }
    std::vector<uint8_t> expected(slab.size(), 0u);
    std::memcpy(expected.data() + slab.slice(0).seq_meta_offset, meta0.data(), sizeof(meta0));
    std::memcpy(expected.data() + slab.slice(0).mask_offset, mask0.data(), sizeof(mask0));
    std::memcpy(expected.data() + slab.slice(1).seq_meta_offset, meta1.data(), sizeof(meta1));
    std::memcpy(expected.data() + slab.slice(1).mask_offset, mask1.data(), sizeof(mask1));
    assert(std::memcmp(slab.data(), expected.data(), slab.size()) == 0);
}

void test_fp32_hccl() {
    assert(banz::kHcclDtypeFloat32 == 7);
    banz::HybridAllReduce reduce;
    std::string error;
    assert(reduce.execute_live_nic_fp32(0u, 0u, 0u, nullptr, &error));
    assert(!reduce.execute_live_nic_fp32(1u, 2u, 4u, nullptr, &error));
    assert(error.find("not attached") != std::string::npos);

    banz::HcclApi api{};
    api.resolved_count = banz::HcclApi::kTotalSymbols;
    reduce.attach_hccl_api(&api, nullptr);
    assert(!reduce.execute_live_nic_fp32(1u, 2u, 4u, nullptr, &error));
    assert(error.find("not attached") != std::string::npos);

    int comm = 0;
    reduce.attach_hccl_api(&api, &comm);
    assert(!reduce.execute_live_nic_fp32(0u, 2u, 4u, nullptr, &error));
    assert(error.find("invalid send/recv") != std::string::npos);
    assert(!reduce.execute_live_nic_fp32(1u, 2u, 4u, nullptr, &error));
    assert(error.find("symbol missing") != std::string::npos);

    auto fn = &mock_allreduce;
    static_assert(sizeof(fn) == sizeof(api.hcclAllReduce));
    std::memcpy(&api.hcclAllReduce, &fn, sizeof(fn));
    assert(reduce.execute_live_nic_fp32(1u, 2u, 23u, nullptr, &error));
    assert(g_call.count == 23u && g_call.dtype == banz::kHcclDtypeFloat32);
    g_call.result = 5;
    assert(!reduce.execute_live_nic_fp32(1u, 2u, 23u, nullptr, &error));
    assert(error.find("rc=5") != std::string::npos);
}

} // namespace

int main() {
    test_meta_slab();
    test_fp32_hccl();
    return 0;
}
