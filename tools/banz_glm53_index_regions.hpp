// Tiered index regions for the GLM DSA index keys (plan glm-v111-speed.md section 14, option C). Every slot used to
// hold index space for the longest chat (131,072 pools of 4 tokens = 524,288 tokens, 352 MiB per slot over the 11 DSA
// layers): 3.44 GiB per card at 10 slots, 5.50 GiB at 16. Here slots come in classes (for example 2 slots of 524,288
// tokens and 8 of 262,144), each slot's keys live at a fixed region of each layer's run, and admission puts a chat in
// the smallest free slot whose region holds its prompt plus its token budget. The kernels and bytes do not change:
// only the host side address of a (layer, slot) region does.
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

namespace banz_glm53_index_regions {

inline constexpr uint32_t kPoolTokens = 4u;    // tokens per index pool
inline constexpr uint32_t kPoolAlign = 2048u;  // regions hold whole 2,048 pool score tiles
inline constexpr uint32_t kMaxClasses = 8u;

// Pools a region needs to hold `tokens` tokens, in whole score tiles (at least one tile).
inline uint32_t pools_for_tokens(uint64_t tokens) noexcept {
    const uint64_t pools = (tokens + kPoolTokens - 1u) / kPoolTokens;
    const uint64_t padded = std::max<uint64_t>(kPoolAlign, (pools + kPoolAlign - 1u) / kPoolAlign * kPoolAlign);
    return padded > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(padded);
}

struct SlotClass {
    uint32_t slots = 0u;
    uint32_t pools = 0u;
};

// Slot s holds pools [offset(s), offset(s) + pools(s)) of every layer's run; a layer's run is total() pools long and
// the runs follow each other, so pool p of slot s in layer l is index (l * total() + offset(s) + p).
class IndexRegionTable {
public:
    IndexRegionTable() = default;

    static IndexRegionTable uniform(uint32_t slots, uint32_t pools) {
        return from_classes({SlotClass{slots, pools}});
    }

    static IndexRegionTable from_classes(const std::vector<SlotClass>& classes) {
        IndexRegionTable t;
        for (const SlotClass& c : classes) {
            for (uint32_t i = 0u; i < c.slots; ++i) t.add_slot(c.pools);
        }
        return t;
    }

    uint32_t slots() const noexcept { return static_cast<uint32_t>(pools_.size()); }
    uint32_t pools(uint32_t slot) const noexcept { return slot < slots() ? pools_[slot] : 0u; }
    uint64_t offset(uint32_t slot) const noexcept { return slot < slots() ? offsets_[slot] : 0u; }
    uint64_t total() const noexcept { return total_; }
    uint32_t max_pools() const noexcept { return max_pools_; }
    bool is_uniform() const noexcept {
        return std::all_of(pools_.begin(), pools_.end(), [&](uint32_t p) { return p == max_pools_; });
    }
    uint64_t tokens(uint32_t slot) const noexcept { return uint64_t(pools(slot)) * kPoolTokens; }
    uint64_t pool_index(uint32_t layer, uint32_t slot, uint32_t pool) const noexcept {
        return uint64_t(layer) * total_ + offset(slot) + pool;
    }
    // Whether slot `slot` holds a chat of `need_tokens` tokens (prompt, token budget and the guess rows past it).
    bool fits(uint32_t slot, uint64_t need_tokens) const noexcept {
        return slot < slots() && need_tokens <= tokens(slot);
    }

    // The slot a new chat takes: `preferred` (its cached prefix's slot) when free and big enough, else the free slot
    // with the smallest region that holds it (lowest index on ties); slots() when no free slot holds it.
    uint32_t pick(const std::vector<bool>& is_free, uint64_t need_tokens, int64_t preferred) const noexcept {
        if (preferred >= 0 && uint64_t(preferred) < slots() && uint64_t(preferred) < is_free.size() &&
            is_free[size_t(preferred)] && fits(uint32_t(preferred), need_tokens)) {
            return uint32_t(preferred);
        }
        uint32_t best = slots();
        for (uint32_t s = 0u; s < slots() && s < is_free.size(); ++s) {
            if (!is_free[s] || !fits(s, need_tokens)) continue;
            if (best == slots() || pools_[s] < pools_[best]) best = s;
        }
        return best;
    }

private:
    void add_slot(uint32_t pools) {
        pools_.push_back(pools);
        offsets_.push_back(total_);
        total_ += pools;
        max_pools_ = std::max(max_pools_, pools);
    }

    std::vector<uint32_t> pools_;
    std::vector<uint64_t> offsets_;
    uint64_t total_ = 0u;
    uint32_t max_pools_ = 0u;
};

// Reads "2:524288,8:262144" (slots:tokens per class, in slot order). The slot counts must add up to `slots` and no
// class may hold more than `max_tokens`; on any error `err` says what to fix and the result is empty.
inline std::vector<SlotClass> parse_classes(const std::string& spec, uint32_t slots, uint64_t max_tokens,
                                            std::string& err) {
    std::vector<SlotClass> out;
    uint32_t total_slots = 0u;
    for (size_t pos = 0u, comma = 0u; comma < spec.size(); pos = comma + 1u) {
        comma = std::min(spec.find(',', pos), spec.size());
        const std::string item = spec.substr(pos, comma - pos);
        const size_t colon = item.find(':');
        char* end_a = nullptr;
        char* end_b = nullptr;
        const unsigned long long n = colon == std::string::npos ? 0ULL : std::strtoull(item.c_str(), &end_a, 10);
        const unsigned long long toks =
            colon == std::string::npos ? 0ULL : std::strtoull(item.c_str() + colon + 1u, &end_b, 10);
        if (colon == std::string::npos || end_a != item.c_str() + colon || end_b == nullptr || *end_b != '\0' ||
            n == 0ULL || toks == 0ULL || n > slots || out.size() >= kMaxClasses) {
            err = "bad index class '" + item + "' in '" + spec + "': write slots:tokens, for example 2:524288,8:262144";
            return {};
        }
        if (toks > max_tokens) {
            err = "index class '" + item + "' holds more than " + std::to_string(max_tokens) + " tokens";
            return {};
        }
        out.push_back(SlotClass{uint32_t(n), pools_for_tokens(toks)});
        total_slots += uint32_t(n);
    }
    if (out.empty() || total_slots != slots) {
        err = "index classes '" + spec + "' give " + std::to_string(total_slots) + " slots, the engine runs " +
              std::to_string(slots);
        return {};
    }
    return out;
}

} // namespace banz_glm53_index_regions
