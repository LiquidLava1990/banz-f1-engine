// banz_dsv41_engram_h2d [REPS]: the 1214 engram rows' host to card copy on rank 0's module (BANZ_ALLOWED_MODULES),
// one card, no kernels. Per step both engram layers' rows (2 x 12,288 B a token, BF16 [tokens, 6144] each) go from a
// pinned host staging buffer (map_host) to HBM, for 1, 8, 16, 24 and 32 decode lanes and prefill chunks of 128, 512
// and 2,048 tokens: the synchronous PDMA (DirectScalCard::memcpy_h2d) and the async submit plus wait the runner can
// overlap with the layers before. The device is closed at exit.
#include "banz/direct_scal.hpp"
#include "banz/hw_direct_scal.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;

constexpr uint64_t kTokenBytes = 2u * 12288u;  // layers 1 and 14, 24 x 256 BF16 each
constexpr uint64_t kMaxBytes   = 2048u * kTokenBytes;

double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[std::min(v.size() - 1u, size_t(p * double(v.size())))];
}

// The card, its HBM target and the mapped staging; everything is released before the device closes.
struct Rig {
    ge::DirectScalCard card;
    ge::HbmAlloc       hbm;
    void*              host     = nullptr;
    uint64_t           host_va  = 0u;
    ~Rig() {
        if (host_va != 0u) card.unmap_host(host_va);
        if (hbm.valid()) card.free_hbm(hbm);
        card.close();
        std::free(host);
    }
    bool open(std::string& err) {
        uint32_t module = 0u;
        if (!ge::resolve_module_id_for_rank(0u, module, err) || !card.open(module, &err)) return false;
        std::printf("module %u open\n", module);
        hbm = card.alloc_hbm(kMaxBytes, &err);
        if (!hbm.valid() || posix_memalign(&host, 4096u, kMaxBytes) != 0) return false;
        std::memset(host, 0x3C, kMaxBytes);
        host_va = card.map_host(host, kMaxBytes, &err);
        return host_va != 0u;
    }
};

// REPS copies of `bytes`: the synchronous PDMA's wall time, then the async submit's host time and its wait.
bool time_size(Rig& r, const char* what, size_t tokens, uint32_t reps) {
    const uint64_t      bytes = tokens * kTokenBytes;
    std::vector<double> sync, submit, wait;
    std::string         err;
    for (uint32_t i = 0; i < reps; ++i) {
        auto t0 = Clock::now();
        if (!r.card.memcpy_h2d(r.hbm.dev_va, r.host_va, bytes, nullptr, &err)) return std::printf("h2d: %s\n", err.c_str()), false;
        sync.push_back(us_since(t0));
        uint64_t target = 0u;
        t0              = Clock::now();
        if (!r.card.submit_pdma_async(ge::kPdmaHost2Dev, r.hbm.dev_va, r.host_va, bytes, &target, &err)) return false;
        submit.push_back(us_since(t0));
        t0 = Clock::now();
        if (!r.card.wait_pdma_cg(ge::kPdmaHost2Dev, target, 5000.0, &err)) return std::printf("wait: %s\n", err.c_str()), false;
        wait.push_back(us_since(t0));
    }
    const double p50 = pct(sync, 0.5);
    std::printf("%s %5zu tokens %9llu B: sync p50 %8.1f us p99 %8.1f us (%.2f GB/s) | async submit p50 %6.1f us, "
                "wait p50 %8.1f us\n",
                what, tokens, static_cast<unsigned long long>(bytes), p50, pct(sync, 0.99), double(bytes) / p50 / 1e3,
                pct(submit, 0.5), pct(wait, 0.5));
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const uint32_t reps = argc > 1 ? static_cast<uint32_t>(std::strtoul(argv[1], nullptr, 10)) : 50u;
    Rig            r;
    std::string    err;
    if (!r.open(err)) return std::printf("[FAIL] open: %s\n", err.c_str()), 1;
    for (size_t lanes : {1u, 8u, 16u, 24u, 32u}) {
        if (!time_size(r, "decode ", lanes, reps)) return 1;
    }
    for (size_t chunk : {128u, 512u, 2048u}) {
        if (!time_size(r, "prefill", chunk, reps)) return 1;
    }
    std::printf("[DONE]\n");
    return 0;
}
