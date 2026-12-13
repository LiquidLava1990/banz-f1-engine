// SPDX-License-Identifier: Apache-2.0
#include "banz/grouped_wait.hpp"
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(442);
    constexpr std::array<uint16_t, 24> ids = {
        7,0,2,5,1,3,4,6,8,9,10,11,12,13,14,15,
        2048,2049,2050,2051,2052,2053,2054,2055
    };
    uint32_t total = 0;
    for (unsigned round = 0; round < 100000; ++round) {
        const uint32_t mask = round ? rng() & 0xffffffu : 0xffffffu;
        std::array<uint16_t, 24> target{}, waited{};
        for (unsigned i = 0; i < ids.size(); ++i) {
            target[i] = round ? rng() % 6 : 32700;
            waited[i] = round ? rng() % 4 : 0;
        }
        auto expected = waited;
        unsigned pending = 0, emitted = 0, merged = 0;
        for (unsigned i = 0; i < ids.size(); ++i) {
            if ((mask & (1u << i)) && target[i] > waited[i]) {
                expected[i] = target[i];
                ++pending;
            }
        }
        auto decoded = waited;
        for (unsigned i = 0; i < ids.size(); ++i) {
            if (!(mask & (1u << i)) || target[i] <= waited[i]) continue;
            auto arm = ge::consume_wait_group(i, mask, target, waited,
                [&](unsigned slot) { return ids[slot]; }, merged);
            ++emitted;
            if (arm & (1u << 16)) return 1;
            const unsigned base = (ids[i] & ~2047u) | ((arm & 255u) << 3);
            for (unsigned j = 0; j < ids.size(); ++j) {
                if ((ids[j] & ~7u) != base || (arm & (256u << (ids[j] & 7u)))) continue;
                if (decoded[j] >= (arm >> 17)) return 2;
                decoded[j] = arm >> 17;
            }
        }
        if (expected != waited || decoded != expected || pending != emitted + merged) return 3;
        if (!round && emitted != 3) return 4;
        total += merged;
    }
    std::printf("PASS 100000 masks, %u merged, full octets 24 -> 3\n", total);
}
