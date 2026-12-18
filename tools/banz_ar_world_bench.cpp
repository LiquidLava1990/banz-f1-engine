// Host side of the SHM all-reduce at 4 and 8 simulated ranks (V11-04: TP4 first, TP8 ready for when card 6 is
// free). One thread per rank on its own core rewrites its BF16 partial, then: input barrier, its share of the
// canonical sum (FastArShmReducer::share, as the runner splits it), output barrier. Prints the per call host time
// for GLM (hidden 4096) and DeepSeek V4.1 (hidden 5120) rows, a curve line the autotune cache can read, and the
// largest row count whose host side stays under each given RoCE all-reduce cost. The PCIe legs and the RoCE leg
// are measured on the cards later. Use: banz_ar_world_bench [iters] [roce_us,roce_us,...]
#include "banz/direct_roce_nic.hpp"
#include "banz/fast_ar_shm.hpp"

#include <pthread.h>
#include <sched.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using RowTimes = std::vector<std::pair<uint32_t, double>>;

struct Case {
    uint32_t world;
    uint32_t hidden;
    uint32_t rows;
};

struct Timing {
    double p50_us = 0.0;
    double p99_us = 0.0;
};

// One BF16 slot per rank plus the sum slot, 4 KiB aligned like the runner's arena.
class Arena {
public:
    Arena(uint32_t world, size_t bytes) : stride_((bytes + 4095u) & ~size_t(4095u)), size_(stride_ * (world + 1u)) {
        base_ = static_cast<uint8_t*>(std::aligned_alloc(4096u, size_));
        if (base_ == nullptr) {
            std::fprintf(stderr, "arena: allocating %zu bytes failed, lower the row count\n", size_);
            std::exit(2);
        }
        std::memset(base_, 0, size_);
    }
    ~Arena() { std::free(base_); }
    Arena(const Arena&) = delete;
    Arena& operator=(const Arena&) = delete;
    uint16_t* slot(uint32_t r) const { return reinterpret_cast<uint16_t*>(base_ + stride_ * r); }

private:
    size_t stride_ = 0u;
    size_t size_ = 0u;
    uint8_t* base_ = nullptr;
};

struct RankRun {
    Case c;
    const Arena* arena;
    banz::AtomicSpinBarrier* bar;
    const std::vector<std::vector<uint16_t>>* partials;  // two per rank, alternated so every call sees new lines
    uint32_t iters;
    bool reduce;                                         // false times the two barriers alone
};

std::vector<int> allowed_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    std::vector<int> cpus;
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &set)) cpus.push_back(c);
    }
    return cpus;
}

void pin_to(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = std::min(v.size() - 1u, size_t(q * double(v.size())));
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(k), v.end());
    return v[k];
}

std::vector<std::vector<uint16_t>> random_partials(uint32_t world, size_t count) {
    std::mt19937 rng(1234u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<std::vector<uint16_t>> out(2u * world, std::vector<uint16_t>(count));
    for (auto& v : out) {
        for (auto& x : v) x = ge::FastArShmReducer::f32_to_bf16_rne(dist(rng));
    }
    return out;
}

// Rank r: rewrite its partial, line up with the others, then (timed) input barrier, its share, output barrier.
void run_rank(const RankRun& x, uint32_t r, int cpu, std::vector<double>* times_us) {
    pin_to(cpu);
    const size_t count = size_t(x.c.rows) * x.c.hidden;
    const ge::FastArShmReducer::Share s = ge::FastArShmReducer::share(r, x.c.world, count);
    std::vector<const uint16_t*> ranks(x.c.world);
    for (uint32_t i = 0u; i < x.c.world; ++i) ranks[i] = x.arena->slot(i) + s.begin;
    uint16_t* sum = x.arena->slot(x.c.world) + s.begin;
    for (uint32_t it = 0u; it < x.iters; ++it) {
        std::memcpy(x.arena->slot(r), (*x.partials)[2u * r + (it & 1u)].data(), count * sizeof(uint16_t));
        x.bar->arrive_and_wait();
        const auto t0 = Clock::now();
        x.bar->arrive_and_wait();
        if (x.reduce && s.end > s.begin) ge::FastArShmReducer::sum_bf16_n(ranks.data(), x.c.world, s.end - s.begin, sum);
        x.bar->arrive_and_wait();
        if (times_us != nullptr) times_us->push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
}

Timing time_case(const Case& c, uint32_t iters, bool reduce, const std::vector<int>& cpus) {
    const size_t count = size_t(c.rows) * c.hidden;
    const Arena arena(c.world, count * sizeof(uint16_t));
    const std::vector<std::vector<uint16_t>> partials = random_partials(c.world, count);
    banz::AtomicSpinBarrier bar(c.world);
    const RankRun x{c, &arena, &bar, &partials, iters, reduce};
    std::vector<double> times;
    times.reserve(iters);
    std::vector<std::thread> threads;
    for (uint32_t r = 1u; r < c.world; ++r) {
        threads.emplace_back(run_rank, std::cref(x), r, cpus[r % cpus.size()], nullptr);
    }
    run_rank(x, 0u, cpus[0], &times);
    for (auto& t : threads) t.join();
    times.erase(times.begin(), times.begin() + std::ptrdiff_t(iters / 10u));
    return {percentile(times, 0.5), percentile(times, 0.99)};
}

std::vector<double> parse_list(const char* text) {
    std::vector<double> out;
    const char* p = text;
    while (p != nullptr && *p != '\0') {
        char* end = nullptr;
        const double v = std::strtod(p, &end);
        if (end == p) break;
        if (v > 0.0) out.push_back(v);
        p = (*end == ',') ? end + 1 : end;
    }
    return out;
}

void print_crossover(const Case& c, const RowTimes& p50s, double roce_us) {
    uint32_t fits = 0u;
    for (const auto& [rows, us] : p50s) {
        if (us < roce_us) fits = rows;
    }
    std::printf("  world %u hidden %u: host side under a %.0f us RoCE all-reduce up to %u rows (PCIe legs not included)\n",
                c.world, c.hidden, roce_us, fits);
}

void report_world(uint32_t world, uint32_t hidden, uint32_t iters, const std::vector<int>& cpus,
                  const std::vector<double>& roce_refs) {
    RowTimes p50s;
    std::string curve;
    for (uint32_t rows : {1u, 2u, 4u, 8u, 16u, 32u, 64u, 128u}) {
        const Case c{world, hidden, rows};
        const Timing bars = time_case(c, iters, false, cpus);
        const Timing ar = time_case(c, iters, true, cpus);
        const double rank_bytes = double(rows) * hidden * 2.0;
        const double read_gbps = ar.p50_us > 0.0 ? double(world) * rank_bytes / (ar.p50_us * 1000.0) : 0.0;
        std::printf("%5u %6u %4u %8.0f %10.2f %9.2f %9.2f %9.1f\n", world, hidden, rows, rank_bytes / 1024.0,
                    bars.p50_us, ar.p50_us, ar.p99_us, read_gbps);
        p50s.emplace_back(rows, ar.p50_us);
        char point[48];
        std::snprintf(point, sizeof(point), "%s%u:%.2f", curve.empty() ? "" : ",", rows, ar.p50_us);
        curve += point;
    }
    std::printf("[AR-HOST] world=%u hidden=%u rows:us=%s\n", world, hidden, curve.c_str());
    for (double roce : roce_refs) print_crossover(Case{world, hidden, 0u}, p50s, roce);
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t iters = argc > 1 ? uint32_t(std::strtoul(argv[1], nullptr, 10)) : 2000u;
    const std::vector<double> roce_refs = parse_list(argc > 2 ? argv[2] : "20,35,60,100");
    const std::vector<int> cpus = allowed_cpus();
    if (iters < 20u || cpus.size() < 8u) {
        std::fprintf(stderr, "need 20 or more iterations and 8 or more allowed cpus (got %u and %zu): "
                             "run under taskset or docker --cpuset-cpus with 8 or more cores\n", iters, cpus.size());
        return 2;
    }
#if defined(__AVX512F__)
    const char* simd = "AVX-512";
#else
    const char* simd = "scalar";
#endif
    std::printf("cpus %zu (first %d), iters %u, reduce %s\n", cpus.size(), cpus[0], iters, simd);
    std::printf("world hidden rows KiB/rank barriers_us ar_us_p50 ar_us_p99 read_GB/s\n");
    for (uint32_t world : {4u, 8u}) {
        for (uint32_t hidden : {4096u, 5120u}) report_world(world, hidden, iters, cpus, roce_refs);
    }
    return 0;
}
