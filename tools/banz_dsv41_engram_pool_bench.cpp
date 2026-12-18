// banz_dsv41_engram_pool_bench TABLES [steps]: one decode step's engram gather (both layers) from the resident host
// table at 1, 8, 16, 24 and 32 lanes, on one thread (EngramHost::gather, as the runner calls it today) and on the
// persistent pool (P10) with 2, 4 and 8 workers. Fresh random rows every step (hash ids are spread over the table),
// the same rows for every variant of a step, outputs in pinned staging. Run it where the table is resident.
#include "banz_dsv41_engram_pool.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {

using namespace banz::dsv41;
using Clock = std::chrono::steady_clock;

constexpr uint32_t kPoolSizes[] = {2u, 4u, 8u};

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[std::min(v.size() - 1u, size_t(p * double(v.size())))];
}

struct Step {
    std::vector<int64_t>  ids;
    std::vector<uint16_t> l1, l14;
    uint16_t*             outs[2] = {nullptr, nullptr};
    Step(const EngramTables& t, size_t lanes)
        : ids(lanes * t.layers() * t.cols()), l1(lanes * t.width()), l14(lanes * t.width()) {
        mlock(l1.data(), l1.size() * 2u);
        mlock(l14.data(), l14.size() * 2u);
        outs[0] = l1.data();
        outs[1] = l14.data();
    }
    void fill(const EngramTables& t, std::mt19937_64& rng) {
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = int64_t(rng() % t.tables[(i / t.cols()) % t.layers()].rows);
    }
};

double time_one(const EngramHost& h, Step& s, size_t lanes, EngramGatherPool* pool) {
    std::string err;
    const auto  t0 = Clock::now();
    bool        ok = true;
    if (pool != nullptr) {
        ok = pool->gather(s.ids.data(), lanes, 4u, s.outs, &err);
    } else {
        ok = h.gather(0u, s.ids.data(), lanes, 4u, 1u, s.outs[0], &err) &&
             h.gather(1u, s.ids.data(), lanes, 4u, 1u, s.outs[1], &err);
    }
    if (!ok) std::fprintf(stderr, "gather: %s\n", err.c_str()), std::exit(1);
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

void run_lanes(const EngramHost& h, std::vector<std::unique_ptr<EngramGatherPool>>& pools, size_t lanes,
               size_t steps) {
    std::mt19937_64                  rng(lanes * 1000003u);
    Step                             s(h.tables(), lanes);
    std::vector<std::vector<double>> t(pools.size() + 1u);
    for (size_t k = 0; k < steps; ++k) {
        s.fill(h.tables(), rng);
        t[0].push_back(time_one(h, s, lanes, nullptr));
        for (size_t p = 0; p < pools.size(); ++p) {
            s.fill(h.tables(), rng);
            t[p + 1u].push_back(time_one(h, s, lanes, pools[p].get()));
        }
    }
    const double rows = double(lanes * h.tables().layers() * h.tables().cols());
    std::printf("decode lanes %2zu: 1 thread p50 %7.1f us p99 %7.1f (%.2f us a row)", lanes, pct(t[0], 0.5),
                pct(t[0], 0.99), pct(t[0], 0.5) / rows);
    for (size_t p = 0; p < pools.size(); ++p) {
        std::printf(" | pool %u p50 %6.1f p99 %6.1f", pools[p]->workers(), pct(t[p + 1u], 0.5), pct(t[p + 1u], 0.99));
    }
    std::printf("\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) return std::fprintf(stderr, "usage: banz_dsv41_engram_pool_bench TABLES [steps]\n"), 2;
    EngramHost  h;
    std::string err;
    if (!h.open(argv[1], &err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    const auto t0 = Clock::now();
    if (!h.warm(8u, &err)) return std::fprintf(stderr, "warm: %s\n", err.c_str()), 1;
    std::printf("warm (page tables of this mapping, table already resident): %.1f s\n",
                std::chrono::duration<double>(Clock::now() - t0).count());
    const size_t steps = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 300u;
    std::vector<std::unique_ptr<EngramGatherPool>> pools;
    for (uint32_t w : kPoolSizes) pools.push_back(std::make_unique<EngramGatherPool>(h, w));
    for (size_t lanes : {size_t(1), size_t(8), size_t(16), size_t(24), size_t(32)}) run_lanes(h, pools, lanes, steps);
    return 0;
}
