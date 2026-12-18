// SHM all-reduce at 2 to 8 ranks (TP4 now, TP8 when card 6 is free): the per rank share of the host reduce.
#include "banz/fast_ar_shm.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what, uint32_t world, size_t count) {
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s (world %u, count %zu)\n", what, world, count);
}

// Every element is summed by exactly one rank, shares start on a 64 byte line, small sums stay on rank 0.
void check_shares(uint32_t world, size_t count) {
    std::vector<uint8_t> hits(count, 0u);
    for (uint32_t r = 0u; r < world; ++r) {
        const ge::FastArShmReducer::Share s = ge::FastArShmReducer::share(r, world, count);
        check(s.begin <= s.end && s.end <= count, "a share stays inside the buffer", world, count);
        check(s.begin % 32u == 0u || s.begin == s.end, "a share starts on a 64 byte line", world, count);
        for (size_t i = s.begin; i < s.end; ++i) ++hits[i];
        if (count <= ge::FastArShmReducer::kSingleRankElems && r > 0u) {
            check(s.begin == s.end, "a small sum stays on rank 0", world, count);
        }
    }
    size_t wrong = 0u;
    for (uint8_t h : hits) wrong += (h != 1u);
    check(wrong == 0u, "every element is summed exactly once", world, count);
}

void test_shares_cover_every_world() {
    const size_t counts[] = {1u, 31u, 2048u, 2049u, 4096u, 4096u * 8u, 4096u * 32u, 5120u * 32u, 5120u * 128u, 99991u};
    for (uint32_t world = 1u; world <= 8u; ++world) {
        for (size_t count : counts) check_shares(world, count);
    }
}

void test_shares_balance_at_tp8() {
    const size_t count = 5120u * 32u;  // DeepSeek V4.1 hidden at 32 rows
    const ge::FastArShmReducer::Share first = ge::FastArShmReducer::share(0u, 8u, count);
    const ge::FastArShmReducer::Share last = ge::FastArShmReducer::share(7u, 8u, count);
    check(first.end - first.begin == count / 8u, "8 ranks split 32 rows evenly", 8u, count);
    check(last.end == count, "the last rank ends the buffer", 8u, count);
}

void test_out_of_range_rank_gets_nothing() {
    const ge::FastArShmReducer::Share s = ge::FastArShmReducer::share(8u, 8u, 4096u * 32u);
    check(s.begin == s.end, "a rank past the world sums nothing", 8u, 4096u * 32u);
    const ge::FastArShmReducer::Share z = ge::FastArShmReducer::share(0u, 0u, 4096u);
    check(z.begin == z.end, "an empty world sums nothing", 0u, 4096u);
}

}  // namespace

int main() {
    test_shares_cover_every_world();
    test_shares_balance_at_tp8();
    test_out_of_range_rank_gets_nothing();
    if (g_failures != 0) {
        std::printf("test_banz_ar_world: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("test_banz_ar_world: PASS\n");
    return 0;
}
