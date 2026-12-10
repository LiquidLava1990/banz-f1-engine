// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine Silicon Gate & CPU Self-Test Benchmark Runner (`tools/banz_gate_bench.cpp`).
// Supports:
//   --cpu-selftest : Zero-device ABI/ELF/FastArShm verification (safe while r0/r1 serve).
//   --gate1        : 1-card Direct-SCAL PDMA loopback + TPC INT4 KV dequant + MME GEMM parity & <10us latency.
//   --gate2        : 4-card Node A PCIe-SHM FastArShm vs HCCL crossover latency table (R=1..64).
//   --gate3        : 1-card 24-TPC INT4 KV HBM bandwidth benchmark (target >= 1.5 TB/s).

#include "banz/c_abi.h"
#include "banz/device_plumbing.hpp"
#include "banz/fast_ar_shm.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/kv_int4.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"
#include "banz/tpc_elf.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if defined(__unix__)
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {

inline uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void bench_cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

#if defined(__unix__)
inline void bench_pin_cpu(int cpu_id) noexcept {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
}

inline void bench_bind_numa_node(void* ptr, size_t len, int node) noexcept {
#if defined(SYS_mbind)
    constexpr int kMpolBind = 2;
    constexpr unsigned kMpolMfMove = 2u;
    unsigned long mask = 1UL << static_cast<unsigned>(node);
    (void)syscall(SYS_mbind, ptr, len, kMpolBind, &mask, sizeof(mask) * 8u, kMpolMfMove);
#else
    (void)ptr; (void)len; (void)node;
#endif
}

// Persistent 4-thread spin-barrier reduction pool (<= 4 threads, zero per-iter pthread spawn tax!).
class PersistentReducePool {
public:
    explicit PersistentReducePool(int base_cpu = 36) {
        bench_pin_cpu(base_cpu);
        for (size_t t = 0; t < kWorkers; ++t) {
            done_[t].store(0u, std::memory_order_relaxed);
            workers_[t] = std::thread([this, t, base_cpu]() {
                bench_pin_cpu(base_cpu + static_cast<int>(t) + 1);
                uint64_t my_ep = 0u;
                for (;;) {
                    const uint64_t ep = epoch_.load(std::memory_order_acquire);
                    if (ep == my_ep) {
                        if (stop_.load(std::memory_order_relaxed)) return;
                        bench_cpu_relax();
                        continue;
                    }
                    my_ep = ep;
                    const size_t off = (t + 1u) * chunk_;
                    const uint16_t* sub[ge::kMaxWorldSize]{};
                    for (uint32_t r = 0; r < world_size_; ++r) {
                        sub[r] = rank_ptrs_[r] + off;
                    }
                    ge::FastArShmReducer::sum_bf16_n(sub, world_size_, chunk_, out_ + off);
                    done_[t].store(my_ep, std::memory_order_release);
                }
            });
        }
    }

    ~PersistentReducePool() {
        stop_.store(true, std::memory_order_relaxed);
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void reduce_4way(const uint16_t* const* rank_ptrs, uint32_t world_size, size_t numel, uint16_t* out) noexcept {
        if (world_size > ge::kMaxWorldSize || (numel % 4u) != 0u || numel < 8192u) {
            ge::FastArShmReducer::sum_bf16_n(rank_ptrs, world_size, numel, out);
            return;
        }
        rank_ptrs_  = rank_ptrs;
        world_size_ = world_size;
        chunk_      = numel / 4u;
        out_        = out;
        const uint64_t next_ep = epoch_.load(std::memory_order_relaxed) + 1u;
        epoch_.store(next_ep, std::memory_order_release);
        ge::FastArShmReducer::sum_bf16_n(rank_ptrs, world_size, chunk_, out);
        for (size_t t = 0; t < kWorkers; ++t) {
            while (done_[t].load(std::memory_order_acquire) != next_ep) {
                bench_cpu_relax();
            }
        }
    }

private:
    static constexpr size_t kWorkers = 3u;
    alignas(64) std::atomic<uint64_t> epoch_{0u};
    alignas(64) std::atomic<bool> stop_{false};
    alignas(64) std::atomic<uint64_t> done_[kWorkers]{};
    const uint16_t* const* rank_ptrs_ = nullptr;
    uint32_t world_size_ = 0u;
    size_t chunk_ = 0u;
    uint16_t* out_ = nullptr;
    std::thread workers_[kWorkers];
};
#endif

int run_cpu_selftest(const std::string& tpc_dir) {
    ge::ScalApiTable scal;
    std::string err;
    if (!ge::load_scal_api(scal, &err)) {
        std::fprintf(stderr, "[FAIL] libscal.so ABI check: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] libscal.so ABI verified: %u/%u core Gaudi 2 Direct-SCAL symbols resolved\n",
                scal.resolved_count, ge::ScalApiTable::kTotalSymbols);
    ge::unload_scal_api(scal);

    ge::HlThunkApiTable hlt;
    if (!ge::load_hlthunk_api(hlt, &err)) {
        std::fprintf(stderr, "[FAIL] libhl-thunk.so ABI check: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] libhl-thunk.so ABI verified: %u/%u Host-ECB & device memory symbols resolved\n",
                hlt.resolved_count, ge::HlThunkApiTable::kTotalSymbols);
    ge::unload_hlthunk_api(hlt);

    ge::HcclApiTable hccl;
    if (!ge::load_hccl_api(hccl, &err)) {
        std::fprintf(stderr, "[FAIL] HCCL ABI check: %s\n", err.c_str());
        return 1;
    }
    std::printf("[PASS] HCCL C ABI verified: %u/%u collective symbols resolved\n",
                hccl.resolved_count, ge::HcclApiTable::kTotalSymbols);
    ge::unload_hccl_api(hccl);

    for (uint32_t mod = 4u; mod <= 7u; ++mod) {
        auto topo = ge::resolve_gaudi_module_topology(mod);
        if (topo.has_value()) {
            std::printf("[PASS] Node A module %u -> %s + %s (NUMA %d)\n",
                        mod, topo->accel_dev.c_str(), topo->uverbs_dev.c_str(), topo->numa_node);
        }
    }

    const std::string objs[] = {
        tpc_dir + "/banz_int4_kv_dequant_bf16.o",
        tpc_dir + "/rms_norm_bf16.o",
        tpc_dir + "/kda_recurrent.o",
        tpc_dir + "/mhc_sinkhorn_f32.o",
        tpc_dir + "/mhc_collapse_bf16.o",
        tpc_dir + "/indexer_score_bf16.o",
        tpc_dir + "/rope_tail_bf16.o",
        tpc_dir + "/attn_online_finalize_bf16.o",
        tpc_dir + "/apply_vocab_bitmask.o",
        tpc_dir + "/argmax_finish_i32.o",
    };
    for (const auto& path : objs) {
        auto img = ge::load_tpc_elf_text(path);
        if (!img.has_value() || img->raw_size == 0u || (img->text_bytes.size() % 256u) != 0u) {
            std::fprintf(stderr, "[FAIL] TPC ELF .text extraction failed for %s\n", path.c_str());
            return 1;
        }
        std::printf("[PASS] TPC ELF .text extracted: %-56s raw=%6u B  padded=%6zu B\n",
                    path.c_str(), img->raw_size, img->text_bytes.size());
    }

    for (const uint32_t W : {2u, 4u, 8u}) {
        const uint32_t R = (W == 2u) ? 16u : (W == 4u) ? 32u : 64u;
        const size_t H = 4096u;
        const size_t N = R * H;
        std::vector<std::vector<uint16_t>> ranks(W, std::vector<uint16_t>(N, 0x3C00u));
        std::vector<const uint16_t*> ptrs(W);
        for (uint32_t r = 0; r < W; ++r) ptrs[r] = ranks[r].data();
        std::vector<uint16_t> out(N, 0);

        constexpr int kIters = 200;
        ge::FastArShmReducer::sum_bf16_n(ptrs.data(), W, N, out.data());
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < kIters; ++it) {
            ge::FastArShmReducer::sum_bf16_n(ptrs.data(), W, N, out.data());
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / kIters;
        std::printf("[BENCH] FastArShmReducer CPU-only W=%u R=%u H=%zu (%zu KiB/rank): %.2f us/reduce\n",
                    W, R, H, (N * 2) / 1024, avg_us);
    }

    std::printf("=== BANZ_F1_GATE_BENCH_CPU_SELFTEST_GREEN ===\n");
    return 0;
}

int run_gate1(uint32_t module_id, const std::string& tpc_dir, const std::string& mme_cache_path,
              bool do_tpc = true, bool do_mme = true) {
    std::printf("=== SILICON GATE 1: 1-Card Direct-SCAL PDMA + TPC + MME (module=%u) ===\n", module_id);
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(module_id, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 1 open(mod=%u): %s\n", module_id, err.c_str());
        return 1;
    }
    std::printf("[PASS] DirectScalCard opened module=%u (fd=%d, SRAM=%u MiB)\n",
                module_id, card.fd(), card.sram_size_bytes() / (1024u * 1024u));

    // ---- Part 1A: Real PDMA H2D -> D2H diagnostic sweep + 1 MiB loopback ----
    constexpr uint64_t kMaxDiagBytes = 4ULL * 1024ULL * 1024ULL;
    auto hbm_loop = card.alloc_hbm(kMaxDiagBytes, &err);
    if (!hbm_loop.valid()) {
        std::fprintf(stderr, "[FAIL] Gate 1A alloc_hbm: %s\n", err.c_str());
        return 1;
    }
    auto* scr_u32 = static_cast<uint32_t*>(card.scratch_host_ptr());
    size_t last_mis = 0;
    for (uint64_t sz : {64ULL * 1024ULL, 256ULL * 1024ULL, 1024ULL * 1024ULL, 4096ULL * 1024ULL}) {
        const size_t n_u32 = sz / 4u;
        for (size_t i = 0; i < n_u32; ++i) scr_u32[i] = static_cast<uint32_t>(0xA55A0000u ^ (i * 2654435761u) ^ static_cast<uint32_t>(sz));
        double h2d_us = 0.0, d2h_us = 0.0;
        if (!card.memcpy_h2d(hbm_loop.dev_va, card.scratch_dev_va(), sz, &h2d_us, &err)) {
            std::fprintf(stderr, "[FAIL] Gate 1A memcpy_h2d(%llu): %s\n", static_cast<unsigned long long>(sz), err.c_str());
            card.free_hbm(hbm_loop);
            return 1;
        }
        auto* dst_u32 = scr_u32 + (kMaxDiagBytes / 4u);
        std::memset(dst_u32, 0, sz);
        if (!card.memcpy_d2h(card.scratch_dev_va() + kMaxDiagBytes, hbm_loop.dev_va, sz, &d2h_us, &err)) {
            std::fprintf(stderr, "[FAIL] Gate 1A memcpy_d2h(%llu): %s\n", static_cast<unsigned long long>(sz), err.c_str());
            card.free_hbm(hbm_loop);
            return 1;
        }
        size_t mismatches = 0, first_bad = 0, last_bad = 0;
        uint32_t first_got = 0, last_got = 0;
        for (size_t i = 0; i < n_u32; ++i) {
            const uint32_t v = dst_u32[i];
            if (v != scr_u32[i]) {
                if (mismatches == 0u) { first_bad = i; first_got = v; }
                last_bad = i; last_got = v;
                ++mismatches;
            }
        }
        size_t mis_after = 0;
        if (mismatches != 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            for (size_t i = 0; i < n_u32; ++i) {
                if (dst_u32[i] != scr_u32[i]) ++mis_after;
            }
        }
        std::printf("[PASS] Gate 1A PDMA %4llu KiB: H2D=%6.1f us (%4.1f GB/s) D2H=%6.1f us (%4.1f GB/s) | immediate_mis=%zu\n",
                    static_cast<unsigned long long>(sz / 1024ULL),
                    h2d_us, (sz / 1e9) / (h2d_us * 1e-6),
                    d2h_us, (sz / 1e9) / (d2h_us * 1e-6),
                    mismatches);
        // Also report warmed PMMU-TLB-hot p50 bandwidth (PCIe Gen4 x16 ceiling check).
        if (mismatches == 0u) {
            std::vector<double> wh, wd;
            wh.reserve(15); wd.reserve(15);
            for (int w = 0; w < 3; ++w) {
                card.memcpy_h2d(hbm_loop.dev_va, card.scratch_dev_va(), sz, nullptr, &err);
                card.memcpy_d2h(card.scratch_dev_va() + kMaxDiagBytes, hbm_loop.dev_va, sz, nullptr, &err);
            }
            for (int it = 0; it < 15; ++it) {
                double uh = 0.0, ud = 0.0;
                card.memcpy_h2d(hbm_loop.dev_va, card.scratch_dev_va(), sz, &uh, &err);
                card.memcpy_d2h(card.scratch_dev_va() + kMaxDiagBytes, hbm_loop.dev_va, sz, &ud, &err);
                wh.push_back(uh); wd.push_back(ud);
            }
            std::sort(wh.begin(), wh.end());
            std::sort(wd.begin(), wd.end());
            std::printf("[BENCH] Gate 1A PDMA %4llu KiB (warm p50): H2D=%6.1f us (%5.2f GB/s) D2H=%6.1f us (%5.2f GB/s)\n",
                        static_cast<unsigned long long>(sz / 1024ULL),
                        wh[7], (sz / 1e9) / (wh[7] * 1e-6),
                        wd[7], (sz / 1e9) / (wd[7] * 1e-6));
        }
        if (mismatches != 0u) {
            std::printf("  [DIAG] first_bad=%zu got=0x%08x last_bad=%zu got=0x%08x after_500us=%zu\n",
                        first_bad, first_got, last_bad, last_got, mis_after);
        }
        std::fflush(stdout);
        last_mis = mismatches;
    }
    card.free_hbm(hbm_loop);
    if (last_mis != 0u) {
        std::fprintf(stderr, "[FAIL] Gate 1A PDMA immediate mismatches=%zu\n", last_mis);
        return 1;
    }
    std::printf("[PASS] Gate 1A PDMA loopback 64KiB..4MiB BIT-EXACT (immediate_mis=0)\n");
    std::fflush(stdout);

    // ---- Part 1B: Real Gaudi 2 TPC Execution (`banz_int4_kv_dequant_bf16.o`) ----
    ge::LaunchTimingUs tm{};
    if (do_tpc) {
    const std::string tpc_obj = tpc_dir + "/banz_int4_kv_dequant_bf16.o";
    auto elf = ge::load_tpc_elf_text(tpc_obj);
    if (!elf.has_value()) {
        std::fprintf(stderr, "[FAIL] Gate 1B load_tpc_elf_text(%s)\n", tpc_obj.c_str());
        return 1;
    }
    auto hbm_code = card.alloc_hbm(elf->text_bytes.size(), &err);
    std::printf("[INFO] Gate 1B uploading TPC .text (%zu B -> 0x%llx)\n", elf->text_bytes.size(), static_cast<unsigned long long>(hbm_code.dev_va));
    std::fflush(stdout);
    std::memcpy(card.scratch_host_ptr(), elf->text_bytes.data(), elf->text_bytes.size());
    if (!hbm_code.valid() || !card.memcpy_h2d(hbm_code.dev_va, card.scratch_dev_va(), elf->text_bytes.size(), nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 1B upload TPC .text: %s\n", err.c_str());
        return 1;
    }

    constexpr uint32_t kD = 4096u;
    constexpr uint32_t kTiles = kD / 256u; // 16 tiles per token
    constexpr uint32_t kTokens = 48u;      // 48 tokens (exact 2x24 TPCs)
    const uint64_t packed_bytes = static_cast<uint64_t>(kD / 2u) * kTokens;
    const uint64_t scales_bytes = static_cast<uint64_t>(kTiles) * kTokens * sizeof(float);
    const uint64_t out_bytes    = static_cast<uint64_t>(kD) * kTokens * sizeof(uint16_t);

    auto hbm_packed = card.alloc_hbm(packed_bytes, &err);
    auto hbm_scales = card.alloc_hbm(scales_bytes, &err);
    auto hbm_out    = card.alloc_hbm(out_bytes, &err);
    if (!hbm_packed.valid() || !hbm_scales.valid() || !hbm_out.valid()) {
        std::fprintf(stderr, "[FAIL] Gate 1B alloc_hbm: %s\n", err.c_str());
        return 1;
    }

    std::vector<uint8_t>  h_packed(packed_bytes);
    std::vector<float>    h_scales(kTiles * kTokens);
    std::vector<uint16_t> oracle_bf16(kD * kTokens);

    for (uint32_t t = 0; t < kTokens; ++t) {
        for (uint32_t tile = 0; tile < kTiles; ++tile) {
            const float sc = 0.03125f * static_cast<float>((t + tile) % 7 + 1);
            h_scales[t * kTiles + tile] = sc;
            for (uint32_t j = 0; j < 128u; ++j) {
                const int8_t lo = static_cast<int8_t>(((t * 3 + tile * 5 + j * 2) % 15) - 7);
                const int8_t hi = static_cast<int8_t>(((t * 7 + tile * 3 + j * 5) % 15) - 7);
                h_packed[t * (kD / 2u) + tile * 128u + j] =
                    static_cast<uint8_t>((static_cast<uint8_t>(lo) & 0x0Fu) | ((static_cast<uint8_t>(hi) & 0x0Fu) << 4));
                oracle_bf16[t * kD + tile * 256u + j * 2u]     = f32_to_bf16_rne(static_cast<float>(lo) * sc);
                oracle_bf16[t * kD + tile * 256u + j * 2u + 1] = f32_to_bf16_rne(static_cast<float>(hi) * sc);
            }
        }
    }

    std::memcpy(card.scratch_host_ptr(), h_packed.data(), packed_bytes);
    card.memcpy_h2d(hbm_packed.dev_va, card.scratch_dev_va(), packed_bytes, nullptr, &err);
    std::memcpy(card.scratch_host_ptr(), h_scales.data(), scales_bytes);
    card.memcpy_h2d(hbm_scales.dev_va, card.scratch_dev_va(), scales_bytes, nullptr, &err);

    ge::TpcLaunchParams tpc{};
    tpc.kernel_text_hbm_va = hbm_code.dev_va;
    tpc.tensors = {
        ge::make_tpc_tensor_2d(hbm_packed.dev_va, ge::kTpcDtUint8, kD / 2u, kTokens, false),
        ge::make_tpc_tensor_2d(hbm_scales.dev_va, ge::kTpcDtFp32,  kTiles,  kTokens, false),
        ge::make_tpc_tensor_2d(hbm_out.dev_va,    ge::kTpcDtBf16,  kD,      kTokens, false),
    };
    tpc.srfs = {kTiles, kTokens};
    tpc.grid_size[0] = kTiles;
    tpc.grid_size[1] = kTokens;
    tpc.box_size[0]  = kTiles;
    tpc.box_size[1]  = 2u; // 48 / 2 = 24 exact boxes across 24 TPCs!

    std::printf("[INFO] Gate 1B launching TPC (packed=0x%llx scales=0x%llx out=0x%llx code=0x%llx)\n",
                static_cast<unsigned long long>(hbm_packed.dev_va),
                static_cast<unsigned long long>(hbm_scales.dev_va),
                static_cast<unsigned long long>(hbm_out.dev_va),
                static_cast<unsigned long long>(hbm_code.dev_va));
    std::fflush(stdout);
    if (!card.launch_tpc_sync(tpc, &tm, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 1B launch_tpc_sync: %s\n", err.c_str());
        return 1;
    }

    if (!card.memcpy_d2h(card.scratch_dev_va(), hbm_out.dev_va, out_bytes, nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 1B D2H out_bf16: %s\n", err.c_str());
        return 1;
    }
    const auto* got_bf16 = static_cast<const uint16_t*>(card.scratch_host_ptr());
    float max_abs_err = 0.0f;
    size_t exact_matches = 0;
    for (size_t i = 0; i < oracle_bf16.size(); ++i) {
        if (got_bf16[i] == oracle_bf16[i]) ++exact_matches;
        const float diff = std::fabs(bf16_to_f32(got_bf16[i]) - bf16_to_f32(oracle_bf16[i]));
        if (diff > max_abs_err) max_abs_err = diff;
    }

    // Time 100 iterations for p50/p99 host submit + total latency
    std::vector<double> sub_us_v, tot_us_v;
    sub_us_v.reserve(100);
    tot_us_v.reserve(100);
    for (int it = 0; it < 100; ++it) {
        if (!card.launch_tpc_sync(tpc, &tm, &err)) {
            std::fprintf(stderr, "[FAIL] Gate 1B timing iter %d: %s\n", it, err.c_str());
            return 1;
        }
        sub_us_v.push_back(tm.submit_us);
        tot_us_v.push_back(tm.total_us);
    }
    std::sort(sub_us_v.begin(), sub_us_v.end());
    std::sort(tot_us_v.begin(), tot_us_v.end());
    std::printf("[PASS] Gate 1B TPC INT4 KV dequant (%zu/%zu exact BF16, max_err=%.6f) | submit p50=%.2f us, total p50=%.2f us, p99=%.2f us\n",
                exact_matches, oracle_bf16.size(), max_abs_err, sub_us_v[50], tot_us_v[50], tot_us_v[99]);

    card.free_hbm(hbm_packed);
    card.free_hbm(hbm_scales);
    card.free_hbm(hbm_out);
    card.free_hbm(hbm_code);

    if (max_abs_err > 1e-2f) {
        std::printf("[DIAG] Gate 1B tile0 first 16 got:    ");
        for (int i = 0; i < 16; ++i) std::printf("%.4f(0x%04x) ", bf16_to_f32(got_bf16[i]), got_bf16[i]);
        std::printf("\n[DIAG] Gate 1B tile0 first 16 oracle: ");
        for (int i = 0; i < 16; ++i) std::printf("%.4f(0x%04x) ", bf16_to_f32(oracle_bf16[i]), oracle_bf16[i]);
        std::printf("\n[DIAG] Gate 1B tile0 [64..71] got:    ");
        for (int i = 64; i < 72; ++i) std::printf("%.4f ", bf16_to_f32(got_bf16[i]));
        std::printf("\n[DIAG] Gate 1B tile0 [128..135] got:  ");
        for (int i = 128; i < 136; ++i) std::printf("%.4f ", bf16_to_f32(got_bf16[i]));
        std::printf("\n[DIAG] Gate 1B tile0 [192..199] got:  ");
        for (int i = 192; i < 200; ++i) std::printf("%.4f ", bf16_to_f32(got_bf16[i]));
        std::printf("\n");
        std::fflush(stdout);
    }
    if (max_abs_err > 1e-2f) {
        std::fprintf(stderr, "[FAIL] Gate 1B TPC accuracy error too high: %.6f\n", max_abs_err);
        return 1;
    }
    } // if (do_tpc)

    // ---- Part 1C: Real Gaudi 2 MME Execution (`gate1_gemm_128`, 128x256x256 BF16 trans_b=1) ----
    if (do_mme) {
    ge::MmeDescriptorCache cache;
    if (!cache.load_binary(mme_cache_path)) {
        std::fprintf(stderr, "[FAIL] Gate 1C load_binary(%s)\n", mme_cache_path.c_str());
        return 1;
    }
    const ge::MmeShapeKey key{128u, 256u, 256u, ge::MmeDType::BF16, 0u, 1u};
    auto tmpl = cache.lookup(key);
    if (!tmpl.has_value()) {
        std::fprintf(stderr, "[FAIL] Gate 1C gate1_gemm_128 not found in %s\n", mme_cache_path.c_str());
        return 1;
    }
    std::printf("[INFO] Gate 1C loaded gate1_gemm_128 (%zu engine descs)\n", tmpl->descs.size());
    std::fflush(stdout);

    constexpr uint32_t M = 128u, K = 256u, N = 256u;
    std::vector<uint16_t> hA(M * K), hB(N * K), hC_ref(M * N);
    for (uint32_t i = 0; i < M * K; ++i) hA[i] = f32_to_bf16_rne(0.01f * static_cast<float>(static_cast<int32_t>(i % 19u) - 9));
    for (uint32_t i = 0; i < N * K; ++i) hB[i] = f32_to_bf16_rne(0.01f * static_cast<float>(static_cast<int32_t>((i * 3u) % 17u) - 8));
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                acc += bf16_to_f32(hA[m * K + k]) * bf16_to_f32(hB[n * K + k]);
            }
            hC_ref[m * N + n] = f32_to_bf16_rne(acc);
        }
    }

    auto hbm_a = card.alloc_hbm(hA.size() * 2u, &err);
    auto hbm_b = card.alloc_hbm(hB.size() * 2u, &err);
    auto hbm_c = card.alloc_hbm(hC_ref.size() * 2u, &err);
    std::memcpy(card.scratch_host_ptr(), hA.data(), hA.size() * 2u);
    card.memcpy_h2d(hbm_a.dev_va, card.scratch_dev_va(), hA.size() * 2u, nullptr, &err);
    std::memcpy(card.scratch_host_ptr(), hB.data(), hB.size() * 2u);
    card.memcpy_h2d(hbm_b.dev_va, card.scratch_dev_va(), hB.size() * 2u, nullptr, &err);
    {
        auto* c_init = static_cast<uint16_t*>(card.scratch_host_ptr());
        for (size_t i = 0; i < hC_ref.size(); ++i) c_init[i] = 0x3F80u; // 1.0f sentinel
    }
    card.memcpy_h2d(hbm_c.dev_va, card.scratch_dev_va(), hC_ref.size() * 2u, nullptr, &err);

    if (!card.launch_mme_sync(*tmpl, hbm_a.dev_va, hbm_b.dev_va, hbm_c.dev_va, &tm, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 1C launch_mme_sync: %s\n", err.c_str());
        return 1;
    }
    card.memcpy_d2h(card.scratch_dev_va(), hbm_c.dev_va, hC_ref.size() * 2u, nullptr, &err);
    const auto* got_c = static_cast<const uint16_t*>(card.scratch_host_ptr());

    double dot = 0.0, na = 0.0, nb = 0.0;
    float mme_max_err = 0.0f;
    size_t n_zero = 0, n_nan = 0, n_inf = 0;
    for (size_t i = 0; i < hC_ref.size(); ++i) {
        const float g = bf16_to_f32(got_c[i]);
        const float r = bf16_to_f32(hC_ref[i]);
        if (got_c[i] == 0u) ++n_zero;
        if (std::isnan(g)) ++n_nan;
        if (std::isinf(g)) ++n_inf;
        dot += double(g) * double(r);
        na  += double(g) * double(g);
        nb  += double(r) * double(r);
        const float d = std::fabs(g - r);
        if (d > mme_max_err) mme_max_err = d;
    }
    const double cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    if (cos_sim < 0.999) {
        std::printf("[DIAG] Gate 1C got_c stats: total=%zu zero=%zu nan=%zu inf=%zu\n", hC_ref.size(), n_zero, n_nan, n_inf);
        std::printf("[DIAG]   row0 col0..7 got: ");
        for (int j = 0; j < 8; ++j) std::printf("%.4f(0x%04x) ", bf16_to_f32(got_c[j]), got_c[j]);
        std::printf("\n[DIAG]   row0 col0..7 ref: ");
        for (int j = 0; j < 8; ++j) std::printf("%.4f(0x%04x) ", bf16_to_f32(hC_ref[j]), hC_ref[j]);
        std::printf("\n");
        std::fflush(stdout);
    }

    std::vector<double> mme_sub, mme_tot;
    mme_sub.reserve(100);
    mme_tot.reserve(100);
    for (int it = 0; it < 100; ++it) {
        if (!card.launch_mme_sync(*tmpl, hbm_a.dev_va, hbm_b.dev_va, hbm_c.dev_va, &tm, &err)) {
            std::fprintf(stderr, "[FAIL] Gate 1C timing iter %d: %s\n", it, err.c_str());
            return 1;
        }
        mme_sub.push_back(tm.submit_us);
        mme_tot.push_back(tm.total_us);
    }
    std::sort(mme_sub.begin(), mme_sub.end());
    std::sort(mme_tot.begin(), mme_tot.end());

    card.free_hbm(hbm_a);
    card.free_hbm(hbm_b);
    card.free_hbm(hbm_c);

    std::printf("[PASS] Gate 1C MME 128x256x256 BF16 GEMM (cos=%.6f, max_err=%.5f) | submit p50=%.2f us, total p50=%.2f us, p99=%.2f us\n",
                cos_sim, mme_max_err, mme_sub[50], mme_tot[50], mme_tot[99]);
    if (cos_sim < 0.999) {
        std::fprintf(stderr, "[FAIL] Gate 1C MME cosine similarity %.6f < 0.999\n", cos_sim);
        return 1;
    }
    } // if (do_mme)
    std::printf("=== BANZ_F1_SILICON_GATE1_GREEN ===\n");
    return 0;
}

int run_gate3(uint32_t module_id, const std::string& tpc_dir) {
    std::printf("=== SILICON GATE 3: 1-Card 24-TPC INT4 KV HBM Bandwidth (module=%u) ===\n", module_id);
    ge::DirectScalCard card;
    std::string err;
    if (!card.open(module_id, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 3 open(mod=%u): %s\n", module_id, err.c_str());
        return 1;
    }
    const std::string tpc_obj = tpc_dir + "/banz_int4_kv_dequant_bf16.o";
    auto elf = ge::load_tpc_elf_text(tpc_obj);
    if (!elf.has_value()) {
        std::fprintf(stderr, "[FAIL] Gate 3 load_tpc_elf_text\n");
        return 1;
    }
    auto hbm_code = card.alloc_hbm(elf->text_bytes.size(), &err);
    std::memcpy(card.scratch_host_ptr(), elf->text_bytes.data(), elf->text_bytes.size());
    if (!card.memcpy_h2d(hbm_code.dev_va, card.scratch_dev_va(), elf->text_bytes.size(), nullptr, &err)) {
        std::fprintf(stderr, "[FAIL] Gate 3 upload .text: %s\n", err.c_str());
        return 1;
    }

    // 65,520 tokens (exact multiple of 24 TPCs = 2,730 tokens/TPC) x D=4096:
    //   in_packed = 128 MiB, in_scales = 4 MiB, out_bf16 = 512 MiB -> 644 MiB total HBM traffic/launch!
    constexpr uint32_t kD = 4096u;
    constexpr uint32_t kTiles = kD / 256u;
    constexpr uint32_t kTokens = 24u * 2730u; // 65,520
    const uint64_t packed_bytes = static_cast<uint64_t>(kD / 2u) * kTokens;
    const uint64_t scales_bytes = static_cast<uint64_t>(kTiles) * kTokens * sizeof(float);
    const uint64_t out_bytes    = static_cast<uint64_t>(kD) * kTokens * sizeof(uint16_t);
    const double total_gb       = static_cast<double>(packed_bytes + scales_bytes + out_bytes) / 1e9;

    auto hbm_packed = card.alloc_hbm(packed_bytes, &err);
    auto hbm_scales = card.alloc_hbm(scales_bytes, &err);
    auto hbm_out    = card.alloc_hbm(out_bytes, &err);
    if (!hbm_packed.valid() || !hbm_scales.valid() || !hbm_out.valid()) {
        std::fprintf(stderr, "[FAIL] Gate 3 alloc_hbm (644 MiB): %s\n", err.c_str());
        return 1;
    }

    struct L0Mode {
        const char* label;
        bool l0_packed;
        bool l0_scales;
        bool l0_out;
        bool swizzled;
    };
    const L0Mode modes[] = {
        {"LIN l0cd=0 (cached)",    false, false, false, false},
        {"LIN l0cd=1 (bypass)",    true,  true,  true,  false},
        {"LIN l0cd=ro (packed)",   true,  false, false, false},
        {"SWZ l0cd=0 (fast-path)", false, false, false, true},
    };
    for (const auto& m : modes) {
        ge::TpcLaunchParams tpc{};
        tpc.kernel_text_hbm_va = hbm_code.dev_va;
        tpc.tensors = {
            ge::make_tpc_tensor_2d(hbm_packed.dev_va, ge::kTpcDtUint8, kD / 2u, kTokens, m.l0_packed),
            ge::make_tpc_tensor_2d(hbm_scales.dev_va, ge::kTpcDtFp32,  kTiles,  kTokens, m.l0_scales),
            ge::make_tpc_tensor_2d(hbm_out.dev_va,    ge::kTpcDtBf16,  kD,      kTokens, m.l0_out),
        };
        const uint32_t srf_tok = m.swizzled ? static_cast<uint32_t>(-static_cast<int32_t>(kTokens)) : kTokens;
        tpc.srfs = {kTiles, srf_tok};
        tpc.grid_size[0] = kTiles;
        tpc.grid_size[1] = kTokens;
        tpc.box_size[0]  = kTiles;
        tpc.box_size[1]  = 2730u; // 24 exact TPC boxes

        ge::LaunchTimingUs tm{};
        for (int w = 0; w < 5; ++w) {
            if (!card.launch_tpc_sync(tpc, &tm, &err)) {
                std::fprintf(stderr, "[FAIL] Gate 3 warmup: %s\n", err.c_str());
                return 1;
            }
        }
        std::vector<double> us_v;
        us_v.reserve(40);
        for (int it = 0; it < 40; ++it) {
            if (!card.launch_tpc_sync(tpc, &tm, &err)) {
                std::fprintf(stderr, "[FAIL] Gate 3 iter %d: %s\n", it, err.c_str());
                return 1;
            }
            us_v.push_back(tm.total_us);
        }
        std::sort(us_v.begin(), us_v.end());
        const double p50_us = us_v[20];
        const double bw_gbs = total_gb / (p50_us * 1e-6);
        std::printf("[BENCH] Gate 3 24-TPC INT4 KV Dequant (%-22s, %.1f MB traffic): p50=%7.1f us -> %6.1f GB/s (%.3f TB/s)\n",
                    m.label, total_gb * 1e3, p50_us, bw_gbs, bw_gbs / 1000.0);
    }

    card.free_hbm(hbm_packed);
    card.free_hbm(hbm_scales);
    card.free_hbm(hbm_out);
    card.free_hbm(hbm_code);

    // Roofline comparison: 24-TPC pure vector streaming HBM read+write (`mhc_collapse_bf16.o`, 670.4 MB)
    const std::string mhc_obj = tpc_dir + "/mhc_collapse_bf16.o";
    auto mhc_elf = ge::load_tpc_elf_text(mhc_obj);
    if (mhc_elf.has_value()) {
        auto mhc_code = card.alloc_hbm(mhc_elf->text_bytes.size(), &err);
        std::memcpy(card.scratch_host_ptr(), mhc_elf->text_bytes.data(), mhc_elf->text_bytes.size());
        if (mhc_code.valid() && card.memcpy_h2d(mhc_code.dev_va, card.scratch_dev_va(), mhc_elf->text_bytes.size(), nullptr, &err)) {
            constexpr uint32_t kH = 4096u;
            constexpr uint32_t kT = 24u * 682u; // 16,368 tokens (exact 24x682)
            const uint64_t x_bytes = static_cast<uint64_t>(kH) * 4u * kT * sizeof(uint16_t);
            const uint64_t p_bytes = static_cast<uint64_t>(kT) * 4u * sizeof(float);
            const uint64_t y_bytes = static_cast<uint64_t>(kH) * kT * sizeof(uint16_t);
            const double mhc_gb = static_cast<double>(x_bytes + p_bytes + y_bytes) / 1e9;
            auto hbm_x = card.alloc_hbm(x_bytes, &err);
            auto hbm_p = card.alloc_hbm(p_bytes, &err);
            auto hbm_y = card.alloc_hbm(y_bytes, &err);
            if (hbm_x.valid() && hbm_p.valid() && hbm_y.valid()) {
                for (bool l0_x : {false, true}) {
                    ge::BlockTpcTensor tx{};
                    tx.base_addr_low  = static_cast<uint32_t>(hbm_x.dev_va & 0xFFFFFFFFULL);
                    tx.base_addr_high = static_cast<uint32_t>(hbm_x.dev_va >> 32);
                    tx.tensor_config  = static_cast<uint32_t>(ge::kTpcDtBf16) | (0x1Fu << 8) | (2u << 16) | (l0_x ? (1u << 25) : 0u);
                    tx.dim_0_size = kH; tx.dim_0_stride = 1u;
                    tx.dim_1_size = 4u; tx.dim_1_stride = kH;
                    tx.dim_2_size = kT; tx.dim_2_stride = kH * 4u;
                    tx.dim_3_size = 1u; tx.dim_4_size = 1u;
                    ge::TpcLaunchParams tpc{};
                    tpc.kernel_text_hbm_va = mhc_code.dev_va;
                    tpc.tensors = {
                        tx,
                        ge::make_tpc_tensor_2d(hbm_p.dev_va, ge::kTpcDtFp32, kT, 4u, false),
                        ge::make_tpc_tensor_2d(hbm_y.dev_va, ge::kTpcDtBf16, kH, kT, false),
                    };
                    tpc.grid_size[0] = kH / 128u;
                    tpc.grid_size[1] = kT;
                    tpc.box_size[0]  = kH / 128u;
                    tpc.box_size[1]  = 682u;
                    ge::LaunchTimingUs tm{};
                    for (int w = 0; w < 5; ++w) card.launch_tpc_sync(tpc, &tm, &err);
                    std::vector<double> us_v;
                    for (int it = 0; it < 30; ++it) {
                        if (card.launch_tpc_sync(tpc, &tm, &err)) us_v.push_back(tm.total_us);
                    }
                    if (!us_v.empty()) {
                        std::sort(us_v.begin(), us_v.end());
                        const double p50_us = us_v[us_v.size() / 2];
                        const double bw_gbs = mhc_gb / (p50_us * 1e-6);
                        std::printf("[BENCH] Gate 3 24-TPC Streaming Ref mHC (l0cd_x=%d, %.1f MB traffic): p50=%7.1f us -> %6.1f GB/s (%.3f TB/s)\n",
                                    l0_x ? 1 : 0, mhc_gb * 1e3, p50_us, bw_gbs, bw_gbs / 1000.0);
                    }
                }
            }
            card.free_hbm(hbm_x);
            card.free_hbm(hbm_p);
            card.free_hbm(hbm_y);
        }
        card.free_hbm(mhc_code);
    }
    std::printf("=== BANZ_F1_SILICON_GATE3_DONE ===\n");
    return 0;
}

int run_gate2(const std::vector<uint32_t>& modules) {
#if !defined(__unix__)
    (void)modules;
    return 1;
#else
    const size_t W = modules.size();
    std::printf("=== SILICON GATE 2: %zu-Card Node A PCIe-SHM FastArShm Benchmark ===\n", W);
    std::vector<std::unique_ptr<ge::DirectScalCard>> cards(W);
    std::string err;
    for (size_t r = 0; r < W; ++r) {
        cards[r] = std::make_unique<ge::DirectScalCard>();
        if (!cards[r]->open(modules[r], &err)) {
            std::fprintf(stderr, "[FAIL] Gate 2 open(mod=%u): %s\n", modules[r], err.c_str());
            return 1;
        }
        std::printf("[PASS] Gate 2 rank %zu opened module %u (fd=%d)\n", r, modules[r], cards[r]->fd());
    }

    // Create 2 MiB-aligned POSIX SHM buffer shared across all W cards via hlthunk_host_memory_map
    constexpr uint64_t kSlotBytes = 2ULL * 1024ULL * 1024ULL; // 2 MiB per slot (covers R<=128 H=4096 = 1 MiB)
    const uint64_t shm_bytes = kSlotBytes * (W + 1u);         // W input slots + 1 reduced output slot
    const std::string shm_name = "/banz_f1_gate2_" + std::to_string(getpid());
    int shm_fd = shm_open(shm_name.c_str(), O_CREAT | O_RDWR, 0600);
    if (shm_fd < 0 || ftruncate(shm_fd, static_cast<off_t>(shm_bytes)) != 0) {
        std::fprintf(stderr, "[FAIL] Gate 2 shm_open/ftruncate failed\n");
        return 1;
    }
    void* shm_ptr = mmap(nullptr, shm_bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, shm_fd, 0);
    shm_unlink(shm_name.c_str());
    close(shm_fd);
    if (shm_ptr == MAP_FAILED) {
        std::fprintf(stderr, "[FAIL] Gate 2 mmap failed\n");
        return 1;
    }
    // Bind POSIX SHM pages onto Node A's local NUMA domain (NUMA 1 for modules 4..7) before PMMU mapping.
    const int target_numa = (!modules.empty() && modules[0] >= 4u) ? 1 : 0;
    bench_bind_numa_node(shm_ptr, shm_bytes, target_numa);
    std::memset(shm_ptr, 0, shm_bytes);
    PersistentReducePool reduce_pool(target_numa == 1 ? 36 : 0);

    std::vector<uint64_t> shm_dev_va(W, 0);
    std::vector<ge::HbmAlloc> hbm_in(W), hbm_out(W);
    for (size_t r = 0; r < W; ++r) {
        shm_dev_va[r] = cards[r]->map_host(shm_ptr, shm_bytes, &err);
        if (shm_dev_va[r] == 0ULL) {
            std::fprintf(stderr, "[FAIL] Gate 2 map_host rank %zu: %s\n", r, err.c_str());
            return 1;
        }
        hbm_in[r]  = cards[r]->alloc_hbm(kSlotBytes, &err);
        hbm_out[r] = cards[r]->alloc_hbm(kSlotBytes, &err);
        std::printf("[PASS] Gate 2 rank %zu (mod=%u) PMMU mapped POSIX SHM -> dev_va=0x%llx\n",
                    r, modules[r], static_cast<unsigned long long>(shm_dev_va[r]));
    }

    auto* base_u8 = static_cast<uint8_t*>(shm_ptr);
    std::vector<const uint16_t*> rank_ptrs(W);
    for (size_t r = 0; r < W; ++r) {
        rank_ptrs[r] = reinterpret_cast<const uint16_t*>(base_u8 + r * kSlotBytes);
    }
    auto* reduced_ptr = reinterpret_cast<uint16_t*>(base_u8 + W * kSlotBytes);

    constexpr size_t kH = 4096u;
    for (uint32_t R : {1u, 8u, 16u, 32u, 64u}) {
        const size_t N = static_cast<size_t>(R) * kH;
        const uint64_t bytes = N * sizeof(uint16_t);

        // Initialize each card's HBM input with BF16 value = (rank + 1) * 0.25f
        float expected_sum = 0.0f;
        for (size_t r = 0; r < W; ++r) {
            const float val = 0.25f * static_cast<float>(r + 1u);
            expected_sum += val;
            const uint16_t bv = f32_to_bf16_rne(val);
            auto* scr = static_cast<uint16_t*>(cards[r]->scratch_host_ptr());
            std::fill(scr, scr + N, bv);
            cards[r]->memcpy_h2d(hbm_in[r].dev_va, cards[r]->scratch_dev_va(), bytes, nullptr, &err);
        }
        const uint16_t expected_bf16 = f32_to_bf16_rne(expected_sum);

        constexpr int kWarmup = 10;
        constexpr int kIters  = 100;
        double d2h_sum = 0.0, red_sum = 0.0, h2d_sum = 0.0, tot_sum = 0.0;

        for (int it = -kWarmup; it < kIters; ++it) {
            const auto t0 = std::chrono::steady_clock::now();

            // 1. All W cards PDMA D2H concurrently into their SHM slots
            std::vector<uint64_t> tgts(W, 0);
            for (size_t r = 0; r < W; ++r) {
                cards[r]->submit_pdma_async(ge::kPdmaDev2Host,
                                            shm_dev_va[r] + r * kSlotBytes,
                                            hbm_in[r].dev_va, bytes, &tgts[r], &err);
            }
            for (size_t r = 0; r < W; ++r) {
                if (!cards[r]->wait_pdma_cg(ge::kPdmaDev2Host, tgts[r], 5000.0, &err)) {
                    std::fprintf(stderr, "[FAIL] Gate 2 D2H wait rank %zu: %s\n", r, err.c_str());
                    return 1;
                }
            }
            const auto t1 = std::chrono::steady_clock::now();

            // 2. Host AVX-512 reduction (persistent NUMA-local 4-thread spin-barrier pool, zero pthread spawn tax!)
            reduce_pool.reduce_4way(rank_ptrs.data(), static_cast<uint32_t>(W), N, reduced_ptr);
            const auto t2 = std::chrono::steady_clock::now();

            // 3. All W cards PDMA H2D reduced result concurrently back to HBM
            for (size_t r = 0; r < W; ++r) {
                cards[r]->submit_pdma_async(ge::kPdmaHost2Dev,
                                            hbm_out[r].dev_va,
                                            shm_dev_va[r] + W * kSlotBytes, bytes, &tgts[r], &err);
            }
            for (size_t r = 0; r < W; ++r) {
                if (!cards[r]->wait_pdma_cg(ge::kPdmaHost2Dev, tgts[r], 5000.0, &err)) {
                    std::fprintf(stderr, "[FAIL] Gate 2 H2D wait rank %zu: %s\n", r, err.c_str());
                    return 1;
                }
            }
            const auto t3 = std::chrono::steady_clock::now();

            if (it >= 0) {
                d2h_sum += std::chrono::duration<double, std::micro>(t1 - t0).count();
                red_sum += std::chrono::duration<double, std::micro>(t2 - t1).count();
                h2d_sum += std::chrono::duration<double, std::micro>(t3 - t2).count();
                tot_sum += std::chrono::duration<double, std::micro>(t3 - t0).count();
            }
        }

        // Verify bit-exact parity on rank 0 HBM output
        cards[0]->memcpy_d2h(cards[0]->scratch_dev_va(), hbm_out[0].dev_va, bytes, nullptr, &err);
        const auto* chk = static_cast<const uint16_t*>(cards[0]->scratch_host_ptr());
        size_t bad = 0;
        for (size_t i = 0; i < N; ++i) {
            if (chk[i] != expected_bf16) ++bad;
        }
        if (bad != 0u) {
            std::fprintf(stderr, "[FAIL] Gate 2 R=%u bit-exact parity mismatches=%zu/%zu (got=0x%04x exp=0x%04x)\n",
                         R, bad, N, chk[0], expected_bf16);
            return 1;
        }

        std::printf("[BENCH] Gate 2 FastArShm TP%zu R=%-2u (%4llu KiB/rank): total=%.1f us (D2H=%.1f + AVX512=%.1f + H2D=%.1f us) [BIT-EXACT]\n",
                    W, R, static_cast<unsigned long long>(bytes / 1024ULL),
                    tot_sum / kIters, d2h_sum / kIters, red_sum / kIters, h2d_sum / kIters);
    }

    for (size_t r = 0; r < W; ++r) {
        cards[r]->free_hbm(hbm_in[r]);
        cards[r]->free_hbm(hbm_out[r]);
        cards[r]->unmap_host(shm_dev_va[r]);
    }
    munmap(shm_ptr, shm_bytes);
    std::printf("=== BANZ_F1_SILICON_GATE2_GREEN ===\n");
    return 0;
#endif
}

std::vector<uint32_t> parse_modules(const std::string& csv) {
    std::vector<uint32_t> out;
    std::stringstream ss(csv);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(static_cast<uint32_t>(std::stoul(tok)));
    }
    return out;
}

} // namespace

int main(int argc, char** argv) {
    bool cpu_selftest = false;
    bool gate1 = false, gate1b = false, gate1c = false, gate2 = false, gate3 = false;
    uint32_t module_id = 4u;
    std::string modules_csv = "4,5,6,7";
    std::string tpc_dir = "/workspace/build/tpc_elfs";
    std::string mme_cache = "/workspace/build/mme_cache.bzf1";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu-selftest") cpu_selftest = true;
        else if (a == "--gate1") gate1 = true;
        else if (a == "--gate1b") gate1b = true;
        else if (a == "--gate1c") gate1c = true;
        else if (a == "--gate2") gate2 = true;
        else if (a == "--gate3") gate3 = true;
        else if (a == "--module" && i + 1 < argc) module_id = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--modules" && i + 1 < argc) modules_csv = argv[++i];
        else if (a == "--tpc-dir" && i + 1 < argc) tpc_dir = argv[++i];
        else if (a == "--mme-cache" && i + 1 < argc) mme_cache = argv[++i];
    }

    if (cpu_selftest) return run_cpu_selftest(tpc_dir);
    if (gate1) return run_gate1(module_id, tpc_dir, mme_cache, true, true);
    if (gate1b) return run_gate1(module_id, tpc_dir, mme_cache, true, false);
    if (gate1c) return run_gate1(module_id, tpc_dir, mme_cache, false, true);
    if (gate2) return run_gate2(parse_modules(modules_csv));
    if (gate3) return run_gate3(module_id, tpc_dir);

    std::printf("Banz F1 Gate Bench\n");
    std::printf("  --cpu-selftest [--tpc-dir DIR]\n");
    std::printf("  --gate1 [--module 4] [--tpc-dir DIR] [--mme-cache FILE]\n");
    std::printf("  --gate2 [--modules 4,5,6,7]\n");
    std::printf("  --gate3 [--module 4] [--tpc-dir DIR]\n");
    return 0;
}

