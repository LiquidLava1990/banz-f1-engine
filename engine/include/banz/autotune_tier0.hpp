#pragma once
// Autotune Tier 0 (analytic, at load, no card work): the cache key of one model copy, slots and context per slot
// from free HBM in tiers, and the command pool size from the chain plan count. Shared engine part for every model
// and topology (Qwen on one card, GLM TP4, DeepSeek V4.1 Flash as two TP4 copies or one TP8 copy); every number
// comes from the caller (model spec, `models/schema.json`, measured weights), none from a model here.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace banz::autotune {

// ---- Cache key of one copy: two copies of one model on different cards never share calibration.
struct CopyKeyParts {
    std::string              model_id;
    std::string              weights_hash;
    std::string              topology;         // e.g. "tp1", "tp4", "tp8"
    std::vector<uint32_t>    cards;            // the copy's cards, e.g. {4, 5, 6, 7}
    std::vector<std::string> card_signatures;  // eFuse binning signature per card, same order as `cards`
    std::string              firmware_hash;
    std::string              engine_build_hash;
    std::string              kernel_elf_hash;
    std::string              synapse_version;
};

// Every part in a fixed order, cards sorted with their signatures; the cache file stores it and a load whose text
// differs is a miss, so a hash collision can never hand one copy another's numbers.
inline std::string canonical_key_text(const CopyKeyParts& k) {
    std::vector<std::pair<uint32_t, std::string>> cards;
    for (size_t i = 0u; i < k.cards.size(); ++i) {
        cards.emplace_back(k.cards[i], i < k.card_signatures.size() ? k.card_signatures[i] : std::string("?"));
    }
    std::sort(cards.begin(), cards.end());
    std::string t = "model=" + k.model_id + ";weights=" + k.weights_hash + ";topology=" + k.topology + ";cards=";
    for (size_t i = 0u; i < cards.size(); ++i) {
        t += (i ? "," : "") + std::to_string(cards[i].first) + ":" + cards[i].second;
    }
    return t + ";fw=" + k.firmware_hash + ";engine=" + k.engine_build_hash + ";elf=" + k.kernel_elf_hash +
           ";synapse=" + k.synapse_version;
}

inline std::string key_hex(const CopyKeyParts& k) {
    uint64_t h = 1469598103934665603ULL;
    for (const unsigned char c : canonical_key_text(k)) h = (h ^ c) * 1099511628211ULL;
    char out[17] = {0};
    std::snprintf(out, sizeof(out), "%016llx", static_cast<unsigned long long>(h));
    return out;
}

// `<root>/<model_id>/<key>.json`; empty when the model id is empty or holds a path separator.
inline std::string cache_path(const std::string& root, const CopyKeyParts& k) {
    if (k.model_id.empty() || k.model_id.find_first_of("/\\") != std::string::npos) return {};
    return root + "/" + k.model_id + "/" + key_hex(k) + ".json";
}

// ---- Slots and context per slot from free HBM, in tiers: one long slot, one middle slot, the rest at the base
// context rising toward the middle one while HBM lasts (dsv41 style), at most `max_slots`.
struct HbmBudget {
    uint64_t card_bytes      = 0u;
    uint64_t weights_bytes   = 0u;  // this card's share of the weights
    uint64_t replica_bytes   = 0u;  // replicated parts beyond the share (for example CP prefill attention)
    uint64_t pool_bytes      = 0u;  // command pool
    uint64_t workspace_bytes = 0u;  // scratch, chains, drafter
    uint64_t floor_bytes     = 0u;  // never allocated
};

struct TierPolicy {
    uint64_t long_tokens  = 0u;  // context of the one long slot (the model's advertised context)
    uint64_t mid_tokens   = 0u;  // context of the one middle slot, and the ceiling the base slots rise to
    uint64_t base_tokens  = 0u;  // starting context of every other slot
    uint64_t block_tokens = 128u;
    uint32_t max_slots    = 32u;
};

struct SlotTier {
    uint64_t context_tokens = 0u;
    uint32_t slots          = 0u;
};

struct KvPlan {
    uint64_t              free_bytes = 0u;
    uint64_t              used_bytes = 0u;
    std::vector<SlotTier> tiers;
    std::string           refusal;  // empty when the plan holds at least one slot
    uint32_t slots() const noexcept {
        uint32_t n = 0u;
        for (const SlotTier& t : tiers) n += t.slots;
        return n;
    }
};

inline uint64_t free_hbm_bytes(const HbmBudget& b) noexcept {
    const uint64_t taken = b.weights_bytes + b.replica_bytes + b.pool_bytes + b.workspace_bytes + b.floor_bytes;
    return b.card_bytes > taken ? b.card_bytes - taken : 0u;
}

// Bytes of one slot holding `tokens` of context (rounded up to whole blocks) plus its fixed per slot state.
inline uint64_t slot_bytes(uint64_t tokens, uint64_t kv_bytes_per_token, uint64_t state_bytes, uint64_t block) noexcept {
    const uint64_t blk = std::max<uint64_t>(block, 1u);
    return ((tokens + blk - 1u) / blk) * blk * kv_bytes_per_token + state_bytes;
}

// Base slots that fit beside the long and middle ones, then their context raised in whole blocks while HBM lasts.
inline void add_base_tier(KvPlan& plan, const TierPolicy& p, uint64_t kv_per_token, uint64_t state_bytes) {
    const uint64_t left = plan.free_bytes - plan.used_bytes;
    const uint64_t one = slot_bytes(p.base_tokens, kv_per_token, state_bytes, p.block_tokens);
    const uint32_t room = p.max_slots > plan.slots() ? p.max_slots - plan.slots() : 0u;
    const auto n = static_cast<uint32_t>(std::min<uint64_t>(one ? left / one : 0u, room));
    if (n == 0u) return;
    const uint64_t blk = std::max<uint64_t>(p.block_tokens, 1u);
    const uint64_t spare = left - uint64_t(n) * one;
    const uint64_t extra_blocks = kv_per_token ? spare / (uint64_t(n) * blk * kv_per_token) : 0u;
    const uint64_t ctx = std::min(p.mid_tokens, p.base_tokens + extra_blocks * blk);
    plan.tiers.push_back({ctx, n});
    plan.used_bytes += uint64_t(n) * slot_bytes(ctx, kv_per_token, state_bytes, p.block_tokens);
}

inline KvPlan plan_kv_tiers(const HbmBudget& b, uint64_t kv_bytes_per_token, uint64_t state_bytes_per_slot,
                            const TierPolicy& p) {
    KvPlan plan;
    plan.free_bytes = free_hbm_bytes(b);
    if (kv_bytes_per_token == 0u || p.base_tokens == 0u || p.max_slots == 0u ||
        p.base_tokens > p.mid_tokens || p.mid_tokens > p.long_tokens) {
        plan.refusal = "tier policy needs 0 < base <= mid <= long tokens, kv bytes per token and slots";
        return plan;
    }
    for (const uint64_t ctx : {p.long_tokens, p.mid_tokens}) {
        const uint64_t need = slot_bytes(ctx, kv_bytes_per_token, state_bytes_per_slot, p.block_tokens);
        if (plan.slots() < p.max_slots && plan.used_bytes + need <= plan.free_bytes) {
            plan.tiers.push_back({ctx, 1u});
            plan.used_bytes += need;
        }
    }
    add_base_tier(plan, p, kv_bytes_per_token, state_bytes_per_slot);
    if (plan.slots() == 0u) plan.refusal = "no slot fits in the free HBM";
    return plan;
}

// ---- Command pool size from the chain plan count: chains x mean bytes x shape classes x margin, rounded up to
// 1 MiB and never above the ARC window; `over_window` says the plans need more than the window holds.
struct PoolSize {
    uint64_t bytes       = 0u;
    bool     over_window = false;
};

inline PoolSize pool_bytes_for(uint64_t chains_per_class, uint64_t mean_chain_bytes, uint64_t shape_classes,
                               double margin, uint64_t window_bytes) {
    const double want = double(chains_per_class) * double(mean_chain_bytes) * double(shape_classes) *
                        std::max(1.0, margin);
    const uint64_t mib = 1ULL << 20;
    const uint64_t rounded = ((static_cast<uint64_t>(want) + mib - 1u) / mib) * mib;
    return {std::min(rounded, window_bytes), rounded > window_bytes};
}

}  // namespace banz::autotune
