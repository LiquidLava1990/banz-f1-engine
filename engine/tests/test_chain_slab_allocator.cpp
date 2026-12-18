// Host test for ge::ChainSlabAllocator: placement, best fit, merging, refusals, two slabs, and a random
// alloc/release run checked against a byte map. No card needed.
#include "banz/chain_slab_allocator.hpp"

#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using ge::ChainSlabAllocator;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

int  g_fake_buf[4];
void* fake_buf(int i) { return &g_fake_buf[i]; }

ChainSlabAllocator::Slab make_slab(int i, uint64_t dev, uint32_t core, uint64_t bytes) {
    return ChainSlabAllocator::Slab{fake_buf(i), dev, core, bytes};
}

void test_refuses_bad_slabs() {
    ChainSlabAllocator a;
    check(!a.add_slab(ChainSlabAllocator::Slab{nullptr, 0x1000ULL, 0x52000000u, 4096ULL}), "null buffer refused");
    check(!a.add_slab(make_slab(0, 0ULL, 0x52000000u, 4096ULL)), "zero device address refused");
    check(!a.add_slab(make_slab(0, 0x1040ULL, 0x52000000u, 4096ULL)), "unaligned device address refused");
    check(!a.add_slab(make_slab(0, 0x1000ULL, 0x52000000u, 64ULL)), "slab smaller than one block refused");
    check(!a.add_slab(make_slab(0, 0x1000ULL, 0xFFFFF000u, 8192ULL)), "slab past the 32-bit core space refused");
    check(a.stats().slabs == 0u, "no slab kept after refusals");
}

void test_addresses_and_rounding() {
    ChainSlabAllocator a;
    check(a.add_slab(make_slab(0, 0x10000000ULL, 0x52000000u, 1ULL << 20)), "slab added");
    const auto b1 = a.allocate(100ULL);
    const auto b2 = a.allocate(129ULL);
    check(b1.valid() && b1.offset == 0ULL && b1.bytes == 128ULL, "first block at 0, rounded to 128");
    check(b2.valid() && b2.offset == 128ULL && b2.bytes == 256ULL, "second block follows, rounded to 256");
    check(a.dev_va(b2) == 0x10000000ULL + 128ULL, "device address is slab base plus offset");
    check(a.core_addr(b2) == 0x52000000u + 128u, "core address is slab core base plus offset");
    check(!a.allocate(0ULL).valid(), "zero byte request refused");
    check(a.stats().used_bytes == 384ULL && a.stats().blocks == 2u, "used bytes and block count tracked");
}

void test_best_fit_and_merge() {
    ChainSlabAllocator a;
    check(a.add_slab(make_slab(0, 0x10000000ULL, 0x52000000u, 64ULL * 1024ULL)), "slab added");
    const auto big1  = a.allocate(4096ULL);
    const auto small = a.allocate(1024ULL);
    const auto mid   = a.allocate(1024ULL);
    const auto big2  = a.allocate(4096ULL);
    const auto gap   = a.allocate(1024ULL);
    check(a.release(small) && a.release(big2), "two separate holes made (1 KiB and 4 KiB)");
    const auto fit = a.allocate(1024ULL);
    check(fit.valid() && fit.offset == small.offset, "1 KiB request takes the 1 KiB hole, not the 4 KiB one");
    check(!a.release(ChainSlabAllocator::Block{0u, big2.offset, big2.bytes}), "double release refused");
    check(!a.release(ChainSlabAllocator::Block{0u, big2.offset + 1024ULL, 1024ULL}), "release inside a hole refused");
    check(!a.release(ChainSlabAllocator::Block{0u, 1ULL << 20, 128ULL}), "out of range block refused");
    check(!a.release(ChainSlabAllocator::Block{3u, 0ULL, 128ULL}), "unknown slab refused");
    check(a.release(fit) && a.release(big1) && a.release(mid) && a.release(gap), "all blocks released");
    const auto s = a.stats();
    check(s.used_bytes == 0ULL && s.blocks == 0u, "nothing used after full release");
    check(s.largest_free == 64ULL * 1024ULL, "free ranges merged back into one");
}

void test_two_slabs_and_exhaustion() {
    ChainSlabAllocator a;
    check(a.add_slab(make_slab(0, 0x10000000ULL, 0x52000000u, 8192ULL)), "slab 0 added");
    check(a.add_slab(make_slab(1, 0x20000000ULL, 0x60000000u, 32768ULL)), "slab 1 added");
    const auto wide = a.allocate(16384ULL);
    check(wide.valid() && wide.slab == 1u, "request too big for slab 0 lands in slab 1");
    check(a.core_addr(wide) == 0x60000000u, "slab 1 block uses slab 1 core base");
    std::vector<ChainSlabAllocator::Block> held;
    for (auto b = a.allocate(4096ULL); b.valid(); b = a.allocate(4096ULL)) held.push_back(b);
    check(held.size() == 6u, "remaining 24 KiB gives six 4 KiB blocks");
    check(a.stats().misses == 1u, "the failed request is counted");
    for (const auto& b : held) check(a.release(b), "held block released");
    check(a.release(wide), "wide block released");
    check(a.stats().largest_free == 32768ULL, "slab 1 whole again");
    const auto bufs = a.take_slabs();
    check(bufs.size() == 2u && bufs[0] == fake_buf(0) && bufs[1] == fake_buf(1), "take_slabs returns both buffers");
    check(a.stats().slabs == 0u && !a.allocate(128ULL).valid(), "allocator empty after take_slabs");
}

bool overlaps(const std::vector<uint8_t>& map, const ChainSlabAllocator::Block& b) {
    for (uint64_t i = b.offset / 128ULL; i < (b.offset + b.bytes) / 128ULL; ++i) {
        if (map[i] != 0u) return true;
    }
    return false;
}

void mark(std::vector<uint8_t>& map, const ChainSlabAllocator::Block& b, uint8_t value) {
    for (uint64_t i = b.offset / 128ULL; i < (b.offset + b.bytes) / 128ULL; ++i) map[i] = value;
}

void test_random_against_byte_map() {
    constexpr uint64_t kBytes = 4ULL << 20;
    ChainSlabAllocator a;
    check(a.add_slab(make_slab(0, 0x10000000ULL, 0x52000000u, kBytes)), "slab added");
    std::vector<uint8_t> used(kBytes / 128ULL, 0u);
    std::vector<ChainSlabAllocator::Block> live;
    std::mt19937_64 rng(20261216ULL);
    bool clean = true;
    for (int step = 0; step < 20000 && clean; ++step) {
        if (!live.empty() && (rng() % 3ULL == 0ULL || a.stats().largest_free < 64ULL * 1024ULL)) {
            const size_t pick = static_cast<size_t>(rng() % live.size());
            clean = a.release(live[pick]);
            mark(used, live[pick], 0u);
            live[pick] = live.back();
            live.pop_back();
            continue;
        }
        const auto b = a.allocate(1ULL + rng() % (48ULL * 1024ULL));
        if (!b.valid()) continue;
        clean = !overlaps(used, b);
        mark(used, b, 1u);
        live.push_back(b);
    }
    check(clean, "random run: no overlapping blocks and every release accepted");
    for (const auto& b : live) check(a.release(b), "random run: final release");
    check(a.stats().largest_free == kBytes && a.stats().used_bytes == 0ULL, "random run: slab whole at the end");
}

}  // namespace

int main() {
    test_refuses_bad_slabs();
    test_addresses_and_rounding();
    test_best_fit_and_merge();
    test_two_slabs_and_exhaustion();
    test_random_against_byte_map();
    if (g_failures != 0) {
        std::printf("[FAIL] chain slab allocator: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] chain slab allocator\n");
    return 0;
}
