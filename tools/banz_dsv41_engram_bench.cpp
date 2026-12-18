// banz_dsv41_engram_bench TABLES HASH_CASES [steps] [--warm]: host cost of the 1214 engram per step, no card.
// Decode: 1, 8, 16, 24 and 32 lanes, one token a lane a step; per step the hash of every lane, then the gather of
// layers 1 and 14 into pinned staging (mlock). Prefill: chunks of 128, 512 and 2048 tokens on 1 and 8 threads.
// Every run reads P2's long2k prompt with its own stride, so its n-grams (and table rows) are its own: pass "cold"
// reads rows no earlier run touched (page cache misses go to the NVMe), pass "warm" replays the same ids.
// --warm first reads the whole table into the page cache (timed; it only stays if the cgroup can hold 189 GiB).
#include "banz/dsv41_engram.hpp"
#include "dsv41_engram_cases.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {

using namespace banz::dsv41;
using Clock = std::chrono::steady_clock;

constexpr size_t kStrides[] = {7u, 11u, 13u, 17u, 19u, 23u, 29u, 31u, 37u, 41u, 43u, 47u};

double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[std::min(v.size() - 1u, size_t(p * double(v.size())))];
}

struct Pinned {
    uint16_t* p      = nullptr;
    size_t    bytes  = 0u;
    bool      locked = false;
    explicit Pinned(size_t b) : bytes((b + 4095u) / 4096u * 4096u) {
        if (posix_memalign(reinterpret_cast<void**>(&p), 4096u, bytes) != 0) std::abort();
        std::memset(p, 0, bytes);
        locked = mlock(p, bytes) == 0;
    }
    ~Pinned() {
        if (locked) munlock(p, bytes);
        std::free(p);
    }
};

// One run's token streams: lane k's token at step s is the prompt read with this run's stride.
struct Streams {
    const std::vector<int64_t>* toks   = nullptr;
    size_t                      stride = 7u;
    int64_t at(size_t lane, size_t step) const { return (*toks)[(step * stride + lane * 131u) % toks->size()]; }
};

struct Times {
    std::vector<double> hash, gather;
};

// Hash every lane's token of `step`, then gather both engram layers of all lanes into the staging (untimed steps
// only advance the hash state).
bool decode_step(const EngramHost& host, std::vector<NgramState>& st, const Streams& s, size_t step, Pinned& stage,
                 Times* tm) {
    const EngramTables&  t = host.tables();
    const size_t         lanes = st.size(), per = size_t(t.layers()) * t.cols();
    std::vector<int64_t> ids(lanes * per);
    std::string          err;
    auto                 t0 = Clock::now();
    for (size_t k = 0; k < lanes; ++k) {
        const int64_t tok = s.at(k, step);
        if (!engram_hash(t, st[k], &tok, nullptr, 1u, ids.data() + k * per, &err)) return false;
    }
    const double hash_us = us_since(t0);
    t0                   = Clock::now();
    for (uint32_t li = 0; li < t.layers() && tm != nullptr; ++li) {
        if (!host.gather(li, ids.data(), lanes, 4u, 1u, stage.p + li * lanes * t.width(), &err)) return false;
    }
    if (tm != nullptr) tm->hash.push_back(hash_us), tm->gather.push_back(us_since(t0));
    return true;
}

bool decode_bench(const EngramHost& host, const Streams& s, size_t lanes, size_t steps) {
    const EngramTables& t = host.tables();
    Pinned              stage(size_t(t.layers()) * lanes * t.width() * 2u);
    const double        rows = double(lanes) * t.layers() * t.cols();
    for (const char* pass : {"cold", "warm"}) {
        std::vector<NgramState> st(lanes);
        Times                   tm;
        for (size_t i = 0; i < t.max_ngram - 1u; ++i) {
            if (!decode_step(host, st, s, i, stage, nullptr)) return false;
        }
        for (size_t i = t.max_ngram - 1u; i < steps + t.max_ngram - 1u; ++i) {
            if (!decode_step(host, st, s, i, stage, &tm)) return false;
        }
        std::printf("decode lanes %2zu %s: hash p50 %6.1f us | gather 2 layers p50 %8.1f us p99 %8.1f us (%.2f us a "
                    "row) | staging %5.1f KiB pinned %s\n",
                    lanes, pass, pct(tm.hash, 0.5), pct(tm.gather, 0.5), pct(tm.gather, 0.99),
                    pct(tm.gather, 0.5) / rows, double(stage.bytes) / 1024.0, stage.locked ? "yes" : "no");
    }
    return true;
}

bool prefill_bench(const EngramHost& host, const Streams& s, size_t chunk, uint32_t threads) {
    const EngramTables&  t   = host.tables();
    const size_t         per = size_t(t.layers()) * t.cols();
    std::vector<int64_t> ids(chunk * per), in(chunk);
    for (size_t i = 0; i < chunk; ++i) in[i] = s.at(0u, i);
    Pinned      stage(size_t(t.layers()) * chunk * t.width() * 2u);
    NgramState  st;
    std::string err;
    auto        t0 = Clock::now();
    if (!engram_hash(t, st, in.data(), nullptr, chunk, ids.data(), &err)) return false;
    const double hash_us = us_since(t0);
    for (const char* pass : {"cold", "warm"}) {
        t0 = Clock::now();
        for (uint32_t li = 0; li < t.layers(); ++li) {
            if (!host.gather(li, ids.data(), chunk, 4u, threads, stage.p + li * chunk * t.width(), &err)) return false;
        }
        const double us = us_since(t0);
        std::printf("prefill chunk %4zu threads %u %s: hash %6.1f us | gather 2 layers %9.1f us (%.2f us a token) | "
                    "staging %.1f MiB\n",
                    chunk, threads, pass, hash_us, us, us / double(chunk), double(stage.bytes) / 1048576.0);
    }
    return true;
}

bool run_all(const EngramHost& host, const std::vector<int64_t>& toks, size_t steps) {
    size_t run = 0u;
    for (size_t lanes : {1u, 8u, 16u, 24u, 32u}) {
        if (!decode_bench(host, Streams{&toks, kStrides[run++]}, lanes, steps)) return false;
    }
    for (size_t chunk : {128u, 512u, 2048u}) {
        for (uint32_t th : {1u, 8u}) {
            if (!prefill_bench(host, Streams{&toks, kStrides[run++]}, chunk, th)) return false;
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: banz_dsv41_engram_bench TABLES HASH_CASES [steps] [--warm]\n");
        return 2;
    }
    EngramHost  host;
    std::string err;
    if (!host.open(argv[1], &err)) return std::fprintf(stderr, "open: %s\n", err.c_str()), 1;
    std::vector<engram_cases::HashCall> calls;
    const size_t per = size_t(host.tables().layers()) * host.tables().cols();
    if (!engram_cases::read_hash_cases(argv[2], per, calls) || calls.size() < 6u) return 1;
    const size_t steps = argc > 3 ? std::strtoul(argv[3], nullptr, 10) : 200u;
    if (argc > 4 && std::string(argv[4]) == "--warm") {
        const auto t0 = Clock::now();
        if (!host.warm(16u, &err)) return std::fprintf(stderr, "warm: %s\n", err.c_str()), 1;
        std::printf("warm: %.1f s (page cache plus page tables, 16 threads)\n", us_since(t0) / 1e6);
    }
    return run_all(host, calls[5].tokens, steps) ? 0 : 1;  // calls[5]: long2k's prefill
}
