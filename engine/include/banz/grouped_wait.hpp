// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "banz/scal_packets.hpp"
#include <array>
#include <cstddef>
#include <cstdint>

namespace ge {
// A short monitor selects one physical octet and one threshold. Its mask
// is active low. Never infer physical adjacency from logical slot numbers.
template <std::size_t N, class PhysicalId>
inline uint32_t consume_wait_group(std::size_t first, uint32_t requested,
                                   const std::array<uint16_t, N>& target,
                                   std::array<uint16_t, N>& waited,
                                   PhysicalId physical_id, uint32_t& merged) {
    static_assert(N <= 32);
    const auto id = physical_id(first);
    const auto value = target[first];
    auto arm = make_g2_mon_arm(id, value, false);
    waited[first] = value;
    for (auto i = first + 1; i < N; ++i) {
        if (!(requested & (1u << i)) || target[i] != value || waited[i] >= value)
            continue;
        const auto other = physical_id(i);
        if ((other >> 3) != (id >> 3)) continue;
        arm &= ~(1u << (8u + (other & 7u)));
        waited[i] = value;
        ++merged;
    }
    return arm;
}
} // namespace ge
