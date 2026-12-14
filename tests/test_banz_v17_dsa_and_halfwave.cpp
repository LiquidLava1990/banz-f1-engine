// SPDX-License-Identifier: Apache-2.0
// CPU-only regression tests for fw_v1.7 sharded DSA union and half-wave rows.

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

constexpr int kShardCount = 24;
int g_tests_passed = 0;

#define REQUIRE(cond)                                                                       \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "[FAIL] %s:%d: REQUIRE(%s)\n", __FILE__, __LINE__, #cond); \
            std::exit(1);                                                                   \
        }                                                                                   \
    } while (0)

struct UnionCase {
    int t_kv;
    int kpool_size;
    int q_offset;
    bool causal;
    bool always_tail;
    int max_union_pools;
    std::vector<std::vector<int>> topk;
};

struct UnionResult {
    std::vector<int> pools;
    std::vector<int> tokens;
    bool overflow;
};

void mark_query(const UnionCase& tc, int row, int p_lo, int p_hi,
                std::vector<bool>& selected) {
    const int sl = tc.causal ? std::min(tc.t_kv, tc.q_offset + row + 1) : tc.t_kv;
    if (sl <= 0) return;
    const int n_full = sl / tc.kpool_size;
    const bool has_tail = (sl % tc.kpool_size) != 0;
    const int p_lim = n_full + (has_tail ? 1 : 0);
    const int k_pools = static_cast<int>(tc.topk[static_cast<std::size_t>(row)].size());

    if (n_full <= k_pools) {
        const int lo = std::max(p_lo, 0);
        const int hi = std::min(p_hi, p_lim);
        for (int p = lo; p < hi; ++p) {
            selected[static_cast<std::size_t>(p - p_lo)] = true;
        }
        return;
    }

    for (const int p : tc.topk[static_cast<std::size_t>(row)]) {
        if (p >= p_lo && p < p_hi && p < n_full) {
            selected[static_cast<std::size_t>(p - p_lo)] = true;
        }
    }
    if (tc.always_tail && has_tail && n_full >= p_lo && n_full < p_hi) {
        selected[static_cast<std::size_t>(n_full - p_lo)] = true;
    }
}

UnionResult emit_result(const UnionCase& tc, const std::vector<int>& sorted_pools) {
    UnionResult result;
    const int take = std::min(static_cast<int>(sorted_pools.size()), tc.max_union_pools);
    result.overflow = static_cast<int>(sorted_pools.size()) > tc.max_union_pools;
    result.pools.assign(sorted_pools.begin(), sorted_pools.begin() + take);
    for (const int p : result.pools) {
        const int t0 = p * tc.kpool_size;
        const int t1 = std::min(tc.t_kv, t0 + tc.kpool_size);
        for (int t = t0; t < t1; ++t) result.tokens.push_back(t);
    }
    return result;
}

UnionResult mode0_reference(const UnionCase& tc) {
    const int n_pools = (tc.t_kv + tc.kpool_size - 1) / tc.kpool_size;
    std::vector<bool> selected(static_cast<std::size_t>(n_pools), false);
    for (int row = 0; row < static_cast<int>(tc.topk.size()); ++row) {
        mark_query(tc, row, 0, n_pools, selected);
    }

    std::vector<int> pools;
    for (int p = 0; p < n_pools; ++p) {
        if (selected[static_cast<std::size_t>(p)]) pools.push_back(p);
    }
    return emit_result(tc, pools);
}

UnionResult mode4_mode5_reference(const UnionCase& tc) {
    const int n_pools = (tc.t_kv + tc.kpool_size - 1) / tc.kpool_size;
    const int shard_span = (n_pools + kShardCount - 1) / kShardCount;
    std::array<std::vector<int>, kShardCount> local_pools;
    std::array<int, kShardCount> local_counts{};

    for (int shard = 0; shard < kShardCount; ++shard) {
        const int p_lo = std::min(shard * shard_span, n_pools);
        const int p_hi = std::min(p_lo + shard_span, n_pools);
        std::vector<bool> selected(static_cast<std::size_t>(p_hi - p_lo), false);
        for (int row = 0; row < static_cast<int>(tc.topk.size()); ++row) {
            mark_query(tc, row, p_lo, p_hi, selected);
        }
        for (int local = 0; local < p_hi - p_lo; ++local) {
            if (selected[static_cast<std::size_t>(local)]) {
                local_pools[static_cast<std::size_t>(shard)].push_back(p_lo + local);
            }
        }
        local_counts[static_cast<std::size_t>(shard)] =
            static_cast<int>(local_pools[static_cast<std::size_t>(shard)].size());
    }

    std::vector<int> merged;
    for (int shard = 0; shard < kShardCount; ++shard) {
        int prefix = 0;
        for (int prior = 0; prior < shard; ++prior) {
            prefix += local_counts[static_cast<std::size_t>(prior)];
        }
        const int base = std::min(prefix, tc.max_union_pools);
        const int take = std::min(local_counts[static_cast<std::size_t>(shard)],
                                  std::max(tc.max_union_pools - base, 0));
        const auto& local = local_pools[static_cast<std::size_t>(shard)];
        merged.insert(merged.end(), local.begin(), local.begin() + take);
    }

    int total = 0;
    for (const int count : local_counts) total += count;
    UnionResult result = emit_result(tc, merged);
    result.overflow = total > tc.max_union_pools;
    return result;
}

void require_parity(const UnionCase& tc) {
    const UnionResult expected = mode0_reference(tc);
    const UnionResult actual = mode4_mode5_reference(tc);
    REQUIRE(actual.pools == expected.pools);
    REQUIRE(actual.tokens == expected.tokens);
    REQUIRE(actual.overflow == expected.overflow);
    REQUIRE(std::is_sorted(actual.pools.begin(), actual.pools.end()));
}

void test_sharded_union_parity() {
    require_parity(UnionCase{128, 4, 0, false, false, 32,
                             {{-1}, {-1}, {-1}}});

    require_parity(UnionCase{256, 4, 0, false, false, 64,
                             {{7, 7, 7, 9, 9, 7},
                              {9, 7, 9, 7, 9, 7},
                              {7, 9, 7, 9, 7, 9}}});

    require_parity(UnionCase{9600, 4, 0, false, false, 64,
                             {{503, 505, 503, 509},
                              {509, 507, 505, 503},
                              {507, 507, 505, 503}}});

    require_parity(UnionCase{70, 4, 50, true, true, 32,
                             {{0, 2, 8}, {1, 3, 9}, {2, 4, 10}, {3, 5, 11}}});

    require_parity(UnionCase{512, 4, 0, false, false, 5,
                             {{1, 3, 5, 7, 9, 11, 13, 15},
                              {2, 4, 6, 8, 10, 12, 14, 16}}});
    ++g_tests_passed;
}

void test_half_wave_partition() {
    constexpr std::array<int, 7> totals{{1, 2, 7, 8, 16, 128, 256}};
    for (const int m_tot : totals) {
        const int split = (m_tot + 1) / 2;
        const int box_rows = (m_tot + kShardCount - 1) / kShardCount;
        std::vector<int> visits(static_cast<std::size_t>(m_tot), 0);
        for (int core = 0; core < kShardCount; ++core) {
            const int core_begin = core * box_rows;
            const int core_end = std::min(core_begin + box_rows, m_tot);
            for (int row = std::max(core_begin, 0); row < std::min(core_end, split); ++row) {
                ++visits[static_cast<std::size_t>(row)];
            }
            for (int row = std::max(core_begin, split); row < std::min(core_end, m_tot); ++row) {
                ++visits[static_cast<std::size_t>(row)];
            }
        }
        for (const int count : visits) REQUIRE(count == 1);
    }
    ++g_tests_passed;
}

} // namespace

int main() {
    test_sharded_union_parity();
    test_half_wave_partition();
    std::printf("[PASS] %d fw_v1.7 CPU-only test groups\n", g_tests_passed);
    return 0;
}
