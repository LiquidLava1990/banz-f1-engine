// test_dsv41_engram_pool TABLES: the persistent engram gather pool (P10) equals EngramHost::gather bit for bit, for
// every layer, position count, TP zero rule and worker count, over many back to back steps, and refuses a row
// outside its table with EngramHost's own message. TABLES is engram_hash_tables.bin next to the host table.
#include "banz_dsv41_engram_pool.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace banz::dsv41;

struct Counts {
    int checks = 0, failed = 0;
    void expect(bool ok, const std::string& what) {
        ++checks;
        if (!ok) {
            ++failed;
            std::printf("FAIL %s\n", what.c_str());
        }
    }
};

std::vector<int64_t> random_ids(const EngramTables& t, size_t n, uint32_t seed) {
    std::mt19937_64      rng(seed);
    std::vector<int64_t> ids(n * t.layers() * t.cols());
    for (size_t i = 0; i < ids.size(); ++i) {
        const uint32_t li = uint32_t((i / t.cols()) % t.layers());
        ids[i]            = int64_t(rng() % t.tables[li].rows);
    }
    return ids;
}

// The reference: EngramHost::gather on one thread, layer by layer.
std::vector<std::vector<uint16_t>> reference(const EngramHost& h, const std::vector<int64_t>& ids, size_t n,
                                             uint32_t world) {
    const auto&                        t = h.tables();
    std::vector<std::vector<uint16_t>> out(t.layers(), std::vector<uint16_t>(n * t.width(), 0xFFFFu));
    std::string                        err;
    for (uint32_t li = 0; li < t.layers(); ++li) h.gather(li, ids.data(), n, world, 1u, out[li].data(), &err);
    return out;
}

bool pool_equals(const EngramHost& h, EngramGatherPool& pool, size_t n, uint32_t world, uint32_t seed) {
    const auto&                        t   = h.tables();
    const auto                         ids = random_ids(t, n, seed);
    const auto                         ref = reference(h, ids, n, world);
    std::vector<std::vector<uint16_t>> got(t.layers(), std::vector<uint16_t>(n * t.width(), 0xFFFFu));
    std::vector<uint16_t*>             outs;
    for (auto& g : got) outs.push_back(g.data());
    std::string err;
    if (!pool.gather(ids.data(), n, world, outs.data(), &err)) return false;
    for (uint32_t li = 0; li < t.layers(); ++li) {
        if (std::memcmp(got[li].data(), ref[li].data(), ref[li].size() * 2u) != 0) return false;
    }
    return true;
}

void exact_cases(const EngramHost& h, Counts& c) {
    for (uint32_t workers : {1u, 2u, 3u, 4u, 8u}) {
        EngramGatherPool pool(h, workers);
        for (size_t n : {size_t(1), size_t(3), size_t(8), size_t(24), size_t(32), size_t(129)}) {
            for (uint32_t world : {1u, 4u}) {
                c.expect(pool_equals(h, pool, n, world, uint32_t(n * 131u + world + workers)),
                         "workers " + std::to_string(workers) + " n " + std::to_string(n) + " world " +
                             std::to_string(world));
            }
        }
    }
}

void stress_and_refusal(const EngramHost& h, Counts& c) {
    EngramGatherPool pool(h, 4u);
    bool             all = true;
    for (uint32_t s = 0; s < 300u; ++s) all = all && pool_equals(h, pool, 8u, 4u, 9000u + s);
    c.expect(all, "300 back to back 8 lane steps on 4 workers");
    const auto&            t   = h.tables();
    auto                   ids = random_ids(t, 8u, 5u);
    ids[5u * t.layers() * t.cols() + t.cols() + 3u] = int64_t(t.tables[1].rows);  // layer 14, position 5
    std::vector<uint16_t>  a(8u * t.width()), b(8u * t.width());
    std::vector<uint16_t*> outs{a.data(), b.data()};
    std::string            err;
    c.expect(!pool.gather(ids.data(), 8u, 4u, outs.data(), &err) && err.find("outside") != std::string::npos,
             "refuses a row past layer 14's table: [" + err + "]");
    c.expect(pool.gather(ids.data(), 0u, 4u, outs.data(), &err), "zero positions is a no op");
    c.expect(pool_equals(h, pool, 8u, 1u, 77u), "the pool still works after a refusal");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: test_dsv41_engram_pool TABLES\n"), 2;
    EngramHost  h;
    std::string err;
    if (!h.open(argv[1], &err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 2;
    Counts c;
    exact_cases(h, c);
    stress_and_refusal(h, c);
    std::printf("test_dsv41_engram_pool: %d checks, %d failed\n", c.checks, c.failed);
    return c.failed == 0 ? 0 : 1;
}
