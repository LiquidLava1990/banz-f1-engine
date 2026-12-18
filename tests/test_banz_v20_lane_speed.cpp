// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: CPU unit test for the lane traffic helpers (verify rows on the decode chain, one plan per
// prompt slice, overlapped tails, shortest prompt first). Returns 0 on PASS.

#include "banz/launch_buffer_pool.hpp"
#include "banz_glm53_p3_helpers.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <cstdlib>
#include <vector>

namespace p3 = banz_glm53_p3;

static int g_failed = 0;

static void check(bool ok, const char* what) {
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "FAIL: %s\n", what);
}

static void test_expand_rows() {
    const auto r = p3::expand_decode_rows({7u, 2u}, {3u, 1u}, {100u, 40u}, 64u);
    check(r.seq_ids == std::vector<uint32_t>({7u, 7u, 7u, 2u}), "each verify token keeps its sequence");
    check(r.start_pos == std::vector<uint32_t>({100u, 101u, 102u, 40u}), "each verify token keeps its position");
    check(r.seq_lens == std::vector<uint32_t>({1u, 1u, 1u, 1u}), "every row is one token");
    const auto plain = p3::expand_decode_rows({4u, 5u}, {1u, 1u}, {9u, 8u}, 64u);
    check(plain.seq_ids == std::vector<uint32_t>({4u, 5u}) && plain.start_pos == std::vector<uint32_t>({9u, 8u}),
          "plain decode rows are unchanged");
    check(p3::expand_decode_rows({1u}, {65u}, {0u}, 64u).seq_ids.empty(), "too many rows is refused");
    check(p3::expand_decode_rows({1u, 2u}, {1u}, {0u, 0u}, 64u).seq_ids.empty(), "mismatched inputs are refused");
}

// Walks the prompt passes exactly like the engine loop and counts how often each row is produced.
static void check_passes(uint32_t qlen) {
    std::vector<uint32_t> seen(qlen, 0u);
    uint32_t first_mb = 256u;
    while (first_mb > qlen) first_mb >>= 1u;
    uint32_t qi = p3::pick_dsa_single_plan_rows(qlen, 256u);
    for (uint32_t r = 0u; r < qi; ++r) ++seen[r];
    uint32_t passes = (qi > 0u) ? 1u : 0u;
    while (qi < qlen) {
        qi = p3::overlap_tail_start(qi, qlen, first_mb);
        if (qi + first_mb > qlen) { check(false, "a pass ran past the slice"); return; }
        for (uint32_t r = 0u; r < first_mb; ++r) ++seen[qi + r];
        qi += first_mb;
        ++passes;
    }
    for (uint32_t r = 0u; r < qlen; ++r) {
        if (seen[r] == 0u) { check(false, "a row was never produced"); return; }
    }
    check(passes <= 2u, "a slice needs at most two passes");
}

static void test_passes() {
    for (uint32_t qlen = 64u; qlen <= 2048u; ++qlen) check_passes(qlen);
    check(p3::pick_dsa_single_plan_rows(1024u, 256u) == 1024u, "a full slice is one plan");
    check(p3::pick_dsa_single_plan_rows(300u, 256u) == 0u, "a short slice has no single plan");
}

static void test_slices() {
    check(p3::pick_prefill_slice_len(900u, 1024u, 256u) == 900u, "the last slice takes what is left");
    check(p3::pick_prefill_slice_len(1030u, 1024u, 256u) == 768u, "no tiny last slice");
    check(p3::pick_prefill_slice_len(5000u, 1024u, 256u) == 1024u, "a normal slice is full");
    check(p3::pick_prefill_slice_len(260u, 256u, 256u) == 256u, "a small slice size is respected");
    for (size_t n = 1u; n < 6000u; ++n) {
        size_t left = n;
        while (left > 0u) {
            const size_t s = p3::pick_prefill_slice_len(left, 1024u, 256u);
            if (s == 0u || s > left || s > 1024u) { check(false, "a slice made no progress"); return; }
            left -= s;
        }
    }
}

static void test_waiters() {
    check(p3::pick_prefill_waiter({}, 4u) == 0u, "nothing waiting");
    check(p3::pick_prefill_waiter({{0u, 900u, 0u}, {3u, 50u, 0u}}, 4u) == 1u, "the shortest prompt goes first");
    check(p3::pick_prefill_waiter({{0u, 900u, 4u}, {3u, 50u, 0u}}, 4u) == 0u, "a skipped prompt gets its turn");
    check(p3::pick_prefill_waiter({{0u, 900u, 5u}, {3u, 50u, 9u}}, 4u) == 1u, "the longest skipped goes first");
}

static void test_limits() {
    ::unsetenv("BANZ_TEST_MIB");
    check(p3::read_mib_env_limit("BANZ_TEST_MIB", 52u, 16u, 1024u) == (52ULL << 20), "unset keeps the default");
    ::setenv("BANZ_TEST_MIB", "300", 1);
    check(p3::read_mib_env_limit("BANZ_TEST_MIB", 52u, 16u, 1024u) == (300ULL << 20), "a value is used");
    ::setenv("BANZ_TEST_MIB", "9999", 1);
    check(p3::read_mib_env_limit("BANZ_TEST_MIB", 52u, 16u, 1024u) == (1024ULL << 20), "a large value is clamped");
    ::setenv("BANZ_TEST_MIB", "lots", 1);
    check(p3::read_mib_env_limit("BANZ_TEST_MIB", 52u, 16u, 1024u) == (52ULL << 20), "a bad value keeps the default");
}

static void test_attention_kernel_pick() {
    const std::string dir = "./v20_kernel_pick";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const auto picked = [&] { return std::string(p3::pick_splitkv_attn_elf(dir)); };
    ::setenv("BANZ_GLM_SKV_TURBO", "on", 1);
    check(picked() == p3::kSplitkvAttnElf, "a missing fast kernel keeps the shared one");
    std::ofstream(dir + "/" + p3::kSplitkvAttnFastElf) << "x";
    check(picked() == p3::kSplitkvAttnFastElf, "the fast kernel is used when asked for");
    ::setenv("BANZ_GLM_SKV_TURBO", "off", 1);
    check(picked() == p3::kSplitkvAttnElf, "off keeps the shared kernel");
    ::unsetenv("BANZ_GLM_SKV_TURBO");
    check(picked() == p3::kSplitkvAttnElf, "unset keeps the shared kernel");
    std::filesystem::remove_all(dir);
}

static void test_launch_buffer_pool() {
    ge::LaunchBufferPool pool(1024u);
    int a = 0, b = 0, c = 0;
    check(pool.take(100u) == nullptr, "an empty pool has nothing to give");
    check(pool.put(&a, 100u) && pool.held_bytes() == 256u, "a freed buffer is kept at its class size");
    check(pool.take(300u) == nullptr, "a small buffer is never given to a larger launch");
    check(pool.take(256u) == &a && pool.held_bytes() == 0u, "the same class gets the kept buffer back");
    check(pool.take(256u) == nullptr, "a buffer is given out once");
    check(pool.put(&a, 512u) && pool.put(&b, 512u) && !pool.put(&c, 1u), "a full pool refuses, so the caller frees it");
    check(!pool.put(nullptr, 8u) && !pool.put(&c, 0u), "nothing empty is kept");
    std::vector<void*> freed;
    check(pool.drain([&](void* p) { freed.push_back(p); }) == 1024u && freed.size() == 2u, "drain returns every buffer");
    check(pool.held_bytes() == 0u && pool.take(512u) == nullptr, "a drained pool is empty");
    pool.set_limit(0u);
    check(!pool.put(&a, 1u), "limit zero turns the pool off");
}

static banz_mme_flash::PrefillFlashConfig long_prompt_config() {
    auto cfg = p3::make_glm53_abs_flash_config(16u, 256u, 4096u, 3840u, false, true, true, 128u, 256u, 32u);
    cfg.use_dsa_bitmask       = true;
    cfg.dsa_softmax_kernel_va = 0x9000ULL;
    cfg.stage_i4_kernel_va    = 0xA000ULL;
    cfg.bq_tokens             = 32u;
    cfg.bk_tokens             = 2048u;
    return cfg;
}

static uint64_t stage_kernel_of(const banz_mme_flash::PrefillFlashConfig& cfg) {
    const auto sp = banz_mme_flash::FlashSramPlan::compute(0x1000000ULL, 1ULL << 40, cfg.d_head, 512u, 2048u, true, false);
    return banz_mme_flash::detail::FlashResolvedDescriptors::build(cfg, {}, 0x8000ULL, sp, 32u, 2048u, 4096u).stage_kva;
}

static void test_stage_kernel_pick() {
    const auto good = long_prompt_config();
    check(stage_kernel_of(good) == 0xA000ULL, "long prompts use the fast stage kernel");
    auto cfg = good;
    cfg.stage_i4_kernel_va = 0ULL;
    check(stage_kernel_of(cfg) == 0x8000ULL, "a missing fast kernel keeps the main one");
    check(p3::make_flash_plan_cache_key(good, {}, 1u, 2u, 3u, 4u) != p3::make_flash_plan_cache_key(cfg, {}, 1u, 2u, 3u, 4u),
          "plans of the two stage kernels never share a cache slot");
    cfg = good; cfg.use_fp8_mme = true;
    check(stage_kernel_of(cfg) == 0x8000ULL, "FP8 tiles keep the main kernel");
    cfg = good; cfg.kv_format = banz_mme_flash::PrefillKvFormat::kBf16Linear;
    check(stage_kernel_of(cfg) == 0x8000ULL, "unpacked chats keep the main kernel");
    cfg = good; cfg.block_tokens = 96u;
    check(stage_kernel_of(cfg) == 0x8000ULL, "odd block sizes keep the main kernel");
    cfg = good; cfg.use_resident_template = true;
    check(stage_kernel_of(cfg) == 0x8000ULL, "resident templates keep the main kernel");
}

static bool accepts_tile(uint32_t keys) {
    auto cfg = long_prompt_config();
    cfg.bk_tokens = keys;
    banz_mme_flash::PrefillFlashBuffers buf{};
    buf.q_bf16_va = buf.k_va = buf.k_scales_va = buf.block_table_va = buf.out_bf16_va = buf.dsa_mask_u32_va = 0x100000ULL;
    buf.dsa_mask_stride_u32 = 1024u;
    uint32_t t_kv = 0u;
    std::string err;
    return banz_mme_flash::detail::validate_flash_request(0x8000ULL, cfg, buf, t_kv, &err) ==
           banz_mme_flash::FlashBuildError::kNone;
}

static void test_masked_tile_limit() {
    check(accepts_tile(4096u) && accepts_tile(8192u), "tiles the masked kernel can hold are accepted");
    check(!accepts_tile(16384u), "a tile the masked kernel would skip is refused");
}

int main() {
    test_expand_rows();
    test_passes();
    test_slices();
    test_waiters();
    test_limits();
    test_attention_kernel_pick();
    test_launch_buffer_pool();
    test_stage_kernel_pick();
    test_masked_tile_limit();
    std::printf("%s test_banz_v20_lane_speed\n", g_failed == 0 ? "PASS" : "FAIL");
    return g_failed == 0 ? 0 : 1;
}
