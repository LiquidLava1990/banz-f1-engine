// Host test for banz::autotune Tier 0: cache key per model copy (DeepSeek V4.1 Flash as two TP4 copies on cards 0
// to 3 and 4 to 7), slots and context per slot from free HBM (Qwen on one card with its measured state numbers,
// DeepSeek at TP8 with 64 GB of weights per 96 GB card, DeepSeek TP4 copy), and the command pool size from the
// chain plan count (Qwen WY plans). No card needed.
#include "banz/autotune_tier0.hpp"

#include <cstdio>
#include <string>

namespace {

using namespace banz::autotune;

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        ++g_failures;
        std::printf("[FAIL] %s\n", what);
    }
}

CopyKeyParts deepseek_copy(std::vector<uint32_t> cards, std::vector<std::string> sigs) {
    return CopyKeyParts{"deepseek_v41_flash_1214", "bnzw:9f1c", "tp4", std::move(cards), std::move(sigs),
                        "fw_v1.7:aa01", "engine:77e2", "elf:d6f6", "1.24.2"};
}

void test_copy_keys() {
    const auto a = deepseek_copy({0, 1, 2, 3}, {"s0", "s1", "s2", "s3"});
    const auto b = deepseek_copy({4, 5, 6, 7}, {"s4", "s5", "s6", "s7"});
    const auto a_shuffled = deepseek_copy({2, 0, 3, 1}, {"s2", "s0", "s3", "s1"});
    auto a_rebinned = a;
    a_rebinned.card_signatures[2] = "s2-new";
    check(key_hex(a).size() == 16u, "key is 16 hex digits");
    check(key_hex(a) != key_hex(b), "the two TP4 copies have their own cache keys");
    check(key_hex(a) == key_hex(a_shuffled), "card order does not change a copy's key");
    check(key_hex(a) != key_hex(a_rebinned), "a card with another binning signature invalidates the copy's cache");
    check(cache_path("/mnt/fastmodels/banz-f1/autotune", b) ==
              "/mnt/fastmodels/banz-f1/autotune/deepseek_v41_flash_1214/" + key_hex(b) + ".json",
          "cache file sits under the model id");
    auto bad = a;
    bad.model_id = "../etc";
    check(cache_path("/root", bad).empty(), "a model id with a path separator gets no cache path");
}

void expect_tier(const KvPlan& p, size_t i, uint64_t ctx, uint32_t slots, const char* what) {
    check(i < p.tiers.size() && p.tiers[i].context_tokens == ctx && p.tiers[i].slots == slots, what);
}

void test_qwen_card() {
    // Measured on m4 (12-16): weights 35.27 GiB, about 45.4 GB left for chat state; KV 8,313 B per token per slot
    // (State line 34,716.88 MiB for 8 x 524,288 less GDN state and copy-on-write), 180 MiB state per slot.
    const HbmBudget b{96000000000ULL, 37870000000ULL, 0u, 234881024ULL, 10345118976ULL, 2150000000ULL};
    const KvPlan p = plan_kv_tiers(b, 8313u, 188743680ULL, TierPolicy{524288u, 131072u, 65536u, 128u, 32u});
    check(p.refusal.empty() && p.free_bytes == 45400000000ULL, "Qwen free HBM for chat state");
    expect_tier(p, 0u, 524288u, 1u, "Qwen keeps one 524K slot");
    expect_tier(p, 1u, 131072u, 1u, "Qwen middle slot at 128K");
    expect_tier(p, 2u, 131072u, 30u, "Qwen base slots rise from 64K to 128K");
    check(p.slots() == 32u && p.used_bytes == 44175851520ULL && p.used_bytes <= p.free_bytes,
          "Qwen: 32 slots instead of 8 x 524K");
}

void test_deepseek_tp8() {
    // Owner sizes: 768 GB over 8 cards, about 64 GB of weights per card; BF16 latent plus index keys 3,204 B per
    // token (0.42 GB per 128K chat), replicated on every rank.
    const HbmBudget b{96000000000ULL, 64000000000ULL, 0u, 234881024ULL, 6442450944ULL, 2150000000ULL};
    const KvPlan p = plan_kv_tiers(b, 3204u, 0u, TierPolicy{1048576u, 131072u, 65536u, 128u, 32u});
    expect_tier(p, 0u, 1048576u, 1u, "TP8 keeps one 1M slot");
    expect_tier(p, 2u, 131072u, 30u, "TP8 base slots reach 128K");
    check(p.slots() == 32u && p.used_bytes <= p.free_bytes, "TP8: 32 slots fit");
}

void test_deepseek_tp4_copy() {
    // One of the two TP4 copies: 74.1 GiB packed weights plus 5.7 GiB replicated attention per rank (dsv41).
    const HbmBudget b{96000000000ULL, 79564996608ULL, 6120328397ULL, 234881024ULL, 6442450944ULL, 2150000000ULL};
    const KvPlan bf16 = plan_kv_tiers(b, 3204u, 0u, TierPolicy{1048576u, 131072u, 65536u, 128u, 32u});
    check(bf16.free_bytes == 1487343027ULL, "TP4 copy leaves about 1.5 GB for chats");
    expect_tier(bf16, 0u, 131072u, 1u, "TP4 BF16: no 1M slot fits, the middle one does");
    expect_tier(bf16, 1u, 66560u, 5u, "TP4 BF16: five base slots");
    const KvPlan int4 = plan_kv_tiers(b, 915u, 0u, TierPolicy{1048576u, 131072u, 65536u, 128u, 32u});
    expect_tier(int4, 0u, 1048576u, 1u, "TP4 INT4 keeps the 1M slot");
    check(int4.slots() == 8u, "TP4 INT4: 8 slots per copy");
}

void test_refusals() {
    const HbmBudget tiny{1000u, 900u, 0u, 0u, 0u, 50u};
    const KvPlan none = plan_kv_tiers(tiny, 100u, 0u, TierPolicy{4096u, 2048u, 1024u, 128u, 8u});
    check(!none.refusal.empty() && none.slots() == 0u, "no slot fits: refusal names it");
    const KvPlan bad = plan_kv_tiers(tiny, 100u, 0u, TierPolicy{1024u, 2048u, 4096u, 128u, 8u});
    check(!bad.refusal.empty(), "base above middle is refused");
    const HbmBudget over{100u, 200u, 0u, 0u, 0u, 0u};
    check(free_hbm_bytes(over) == 0u, "weights above the card leave nothing, never wrap");
}

void test_pool_size() {
    const uint64_t window = 224ULL << 20;
    const PoolSize one = pool_bytes_for(30u, 2878720u, 1u, 1.25, window);
    check(one.bytes == 103ULL << 20 && !one.over_window, "Qwen WY plans of one shape class: 103 MiB");
    const PoolSize three = pool_bytes_for(30u, 2878720u, 3u, 1.25, window);
    check(three.bytes == window && three.over_window, "three shape classes overflow the 224 MiB window");
}

}  // namespace

int main() {
    test_copy_keys();
    test_qwen_card();
    test_deepseek_tp8();
    test_deepseek_tp4_copy();
    test_refusals();
    test_pool_size();
    if (g_failures != 0) {
        std::printf("[FAIL] autotune tier 0: %d checks failed\n", g_failures);
        return 1;
    }
    std::printf("[PASS] autotune tier 0\n");
    return 0;
}
