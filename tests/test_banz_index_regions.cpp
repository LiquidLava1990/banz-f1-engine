// Tiered index regions (plan glm-v111-speed.md section 14, option C): region math, class parsing and slot picks.
#include "banz_glm53_index_regions.hpp"

#include <algorithm>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace ir = banz_glm53_index_regions;

static int g_failures = 0;

static void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("FAIL: %s\n", what);
    }
}

static void test_pools_for_tokens() {
    check(ir::pools_for_tokens(1u) == 2048u, "a tiny region is one whole score tile");
    check(ir::pools_for_tokens(524288u) == 131072u, "524,288 tokens are 131,072 pools, today's slot");
    check(ir::pools_for_tokens(262144u) == 65536u, "262,144 tokens are 65,536 pools");
    check(ir::pools_for_tokens(262145u) == 67584u, "one token more takes one more tile");
}

static void test_uniform_matches_today() {
    const auto t = ir::IndexRegionTable::uniform(10u, 131072u);
    check(t.slots() == 10u && t.total() == 1310720u && t.max_pools() == 131072u, "uniform layout sizes");
    bool same = true;
    for (uint32_t l = 0u; l < 11u; ++l) {
        for (uint32_t s = 0u; s < 10u; ++s) {
            same = same && t.pool_index(l, s, 77u) == (uint64_t(l) * 10u + s) * 131072u + 77u;
        }
    }
    check(same, "uniform regions sit where today's (layer x slots + slot) x pools math puts them");
    check(t.is_uniform(), "one class is uniform");
}

static void test_tiered_regions_never_overlap() {
    const auto t = ir::IndexRegionTable::from_classes({{2u, 131072u}, {8u, 65536u}});
    check(t.slots() == 10u && t.total() == 2u * 131072u + 8u * 65536u, "tiered total is the sum of the regions");
    check(t.max_pools() == 131072u && !t.is_uniform(), "tiered layout keeps the big class as the widest region");
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    for (uint32_t l = 0u; l < 11u; ++l) {
        for (uint32_t s = 0u; s < t.slots(); ++s) {
            spans.push_back({t.pool_index(l, s, 0u), t.pool_index(l, s, 0u) + t.pools(s)});
        }
    }
    std::sort(spans.begin(), spans.end());
    bool apart = spans.front().first == 0u;
    for (size_t i = 1u; i < spans.size(); ++i) apart = apart && spans[i - 1u].second == spans[i].first;
    check(apart, "every (layer, slot) region starts where the previous one ends: no overlap, no gap");
    check(spans.back().second == 11u * t.total(), "the regions fill the arena exactly");
    const uint64_t today = 11ULL * 10u * 131072u * 256u;
    const uint64_t tiered = 11ULL * t.total() * 256u;
    check(today - tiered == 11ULL * 8u * 65536u * 256u, "2 big plus 8 half slots free 1.375 GiB per card");
}

static void test_parse_classes() {
    std::string err;
    const auto c = ir::parse_classes("2:524288,8:262144", 10u, 524288u, err);
    check(c.size() == 2u && c[0].slots == 2u && c[0].pools == 131072u && c[1].slots == 8u && c[1].pools == 65536u,
          "classes are read in slot order");
    const char* bad[] = {"", "2:524288", "2:524288,8:", "x:1", "2:524288,8:262144,", "2:524288;8:262144", "0:5,10:5",
                         "2:1048576,8:262144"};
    for (const char* spec : bad) {
        err.clear();
        check(ir::parse_classes(spec, 10u, 524288u, err).empty() && !err.empty(), spec);
    }
}

static void test_pick() {
    const auto t = ir::IndexRegionTable::from_classes({{2u, 131072u}, {8u, 65536u}});
    std::vector<bool> free(10u, true);
    check(t.pick(free, 132000u, -1) == 2u, "a 132K chat takes the first small slot, not a big one");
    check(t.pick(free, 300000u, -1) == 0u, "a 300K chat takes a big slot");
    check(t.pick(free, 132000u, 1) == 1u, "a free preferred slot that fits wins (cached prefix)");
    check(t.pick(free, 300000u, 5) == 0u, "a preferred slot too small for the chat is passed over");
    for (uint32_t s = 2u; s < 10u; ++s) free[s] = false;
    check(t.pick(free, 132000u, -1) == 0u, "with the small slots busy a small chat takes a big slot");
    free[0] = free[1] = false;
    free[4] = true;
    check(t.pick(free, 300000u, -1) == 10u, "a big chat waits while only small slots are free");
    check(t.pick(free, 600000u, -1) == 10u, "no slot holds a chat past the biggest class");
    check(!t.fits(3u, 262145u) && t.fits(3u, 262144u), "a slot holds exactly its region");
}

int main() {
    test_pools_for_tokens();
    test_uniform_matches_today();
    test_tiered_regions_never_overlap();
    test_parse_classes();
    test_pick();
    if (g_failures != 0) {
        std::printf("FAIL test_banz_index_regions (%d failures)\n", g_failures);
        return 1;
    }
    std::printf("PASS test_banz_index_regions\n");
    return 0;
}
