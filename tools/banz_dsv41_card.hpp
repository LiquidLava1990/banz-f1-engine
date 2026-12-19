// SPDX-License-Identifier: Apache-2.0
#pragma once
// Card side pieces the DeepSeek V4.1 1214 card tools share (banz_dsv41_probe, banz_dsv41_chain; e2 HANDOFF C3e7b): a
// rank's card owned by the thread that opened it, raw golden files, BF16 and raw byte images, the step inputs of a
// planned arena, the host copy a collective uses, and the RoPE tables and compressor tails a step's views name.
#include "banz/activation_plan.hpp"
#include "banz/direct_scal.hpp"
#include "banz/dsv41_driver.hpp"
#include "banz/dsv41_views.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/rope_table.hpp"
#include "banz/runtime_patch.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <vector>

namespace banz::dsv41::cardtool {

using Bytes  = std::vector<uint8_t>;
using Inputs = std::map<std::string, Bytes>;

// The rank's card, opened on its module; every allocation it holds is freed before the device closes.
class Card {
public:
    Card()                       = default;
    Card(const Card&)            = delete;
    Card& operator=(const Card&) = delete;
    ~Card() { shut(); }
    // Frees every allocation and closes the device; the card accepts calls only from the thread that opened it.
    void shut() {
        for (ge::HbmAlloc& a : held_) card_.free_hbm(a);
        held_.clear();
        card_.close();
    }
    bool open(uint32_t rank, std::string& err) {
        uint32_t module = 0u;
        if (!ge::resolve_module_id_for_rank(rank, module, err) || !card_.open(module, &err)) return false;
        std::printf("[INFO] rank %u on module %u\n", rank, module);
        return true;
    }
    ge::DirectScalCard&        dev() noexcept { return card_; }
    std::vector<ge::HbmAlloc>& held() noexcept { return held_; }
    // A device buffer of at least `bytes` (4 KiB minimum), held until the card closes; 0 on failure.
    uint64_t alloc(uint64_t bytes, std::string& err) {
        held_.push_back(card_.alloc_hbm(std::max<uint64_t>(bytes, 4096u), &err));
        return held_.back().dev_va;
    }
    // Host to device and back through the card's staging buffer.
    bool put(uint64_t va, const void* src, uint64_t bytes, std::string& err) {
        for (uint64_t off = 0u; off < bytes; off += card_.scratch_bytes()) {
            const uint64_t n = std::min<uint64_t>(card_.scratch_bytes(), bytes - off);
            std::memcpy(card_.scratch_host_ptr(), static_cast<const char*>(src) + off, n);
            if (!card_.memcpy_h2d(va + off, card_.scratch_dev_va(), n, nullptr, &err)) return false;
        }
        return true;
    }
    // Batched async H2D through the card's 16 MiB pinned staging buffer (packs multiple small/medium
    // transfers into 64B-aligned slices and issues 1 single PDMA CG wait per scratch fill).
    struct PutSlice {
        uint64_t    dst_va     = 0u;
        const void* src        = nullptr; // nullptr => zero-fill `bytes` (ignored when src_dev_va != 0)
        uint64_t    bytes      = 0u;
        uint64_t    src_dev_va = 0ULL;    // optional already-mapped host dev VA for direct zero-copy PDMA
    };
    bool put_batch(const std::vector<PutSlice>& slices, std::string& err) {
        if (slices.empty()) return true;
        auto* host_base = static_cast<uint8_t*>(card_.scratch_host_ptr());
        const uint64_t dev_base = card_.scratch_dev_va();
        const uint64_t cap      = card_.scratch_bytes();
        if (host_base == nullptr || dev_base == 0ULL || cap == 0ULL) {
            Bytes zeros;
            for (const PutSlice& s : slices) {
                if (s.bytes == 0u) continue;
                const void* p = s.src;
                if (p == nullptr) {
                    zeros.assign(size_t(s.bytes), 0u);
                    p = zeros.data();
                }
                if (!put(s.dst_va, p, s.bytes, err)) return false;
            }
            return true;
        }
        uint64_t off         = 0u;
        uint64_t last_target = 0u;
        bool     pending     = false;
        auto flush = [&]() -> bool {
            if (!pending) return true;
            if (!card_.wait_pdma_cg(ge::kPdmaHost2Dev, last_target, 5000.0, &err)) return false;
            pending = false;
            off     = 0u;
            return true;
        };
        for (const PutSlice& s : slices) {
            if (s.bytes == 0u) continue;
            if (s.src_dev_va != 0ULL) {
                if (!card_.submit_pdma_async(ge::kPdmaHost2Dev, s.dst_va, s.src_dev_va, s.bytes,
                                             &last_target, &err)) {
                    return false;
                }
                pending = true;
                continue;
            }
            if (s.bytes > cap) {
                if (!flush()) return false;
                if (s.src != nullptr) {
                    if (!put(s.dst_va, s.src, s.bytes, err)) return false;
                } else {
                    for (uint64_t z = 0u; z < s.bytes; z += cap) {
                        const uint64_t n = std::min<uint64_t>(cap, s.bytes - z);
                        std::memset(host_base, 0, size_t(n));
                        if (!card_.memcpy_h2d(s.dst_va + z, dev_base, n, nullptr, &err)) return false;
                    }
                }
                continue;
            }
            const uint64_t aligned = (off + 63u) & ~uint64_t(63u);
            if (aligned + s.bytes > cap) {
                if (!flush()) return false;
            }
            const uint64_t cur = pending ? ((off + 63u) & ~uint64_t(63u)) : 0u;
            if (s.src != nullptr) {
                std::memcpy(host_base + cur, s.src, size_t(s.bytes));
            } else {
                std::memset(host_base + cur, 0, size_t(s.bytes));
            }
            if (!card_.submit_pdma_async(ge::kPdmaHost2Dev, s.dst_va, dev_base + cur, s.bytes,
                                         &last_target, &err)) {
                return false;
            }
            off     = cur + s.bytes;
            pending = true;
        }
        return flush();
    }
    bool get(uint64_t va, void* dst, uint64_t bytes, std::string& err) {
        for (uint64_t off = 0u; off < bytes; off += card_.scratch_bytes()) {
            const uint64_t n = std::min<uint64_t>(card_.scratch_bytes(), bytes - off);
            if (!card_.memcpy_d2h(card_.scratch_dev_va(), va + off, n, nullptr, &err)) return false;
            std::memcpy(static_cast<char*>(dst) + off, card_.scratch_host_ptr(), n);
        }
        return true;
    }

private:
    ge::DirectScalCard        card_;
    std::vector<ge::HbmAlloc> held_;
};

// A raw little-endian file of T values (FP32 or I32 golden entries).
template <typename T>
bool read_raw(const std::string& path, std::vector<T>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return (err = "cannot read " + path, false);
    out.resize(static_cast<size_t>(f.tellg()) / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size() * sizeof(T)));
    return static_cast<bool>(f) || (err = "short read " + path, false);
}

inline Bytes bf16_bytes(const std::vector<float>& v) {
    Bytes out(v.size() * 2u);
    for (size_t i = 0; i < v.size(); ++i) {
        const uint16_t b = banz::patch::f32_to_bf16_rtne(v[i]);
        std::memcpy(out.data() + 2u * i, &b, 2u);
    }
    return out;
}

template <typename T>
Bytes raw_bytes(const std::vector<T>& v) {
    Bytes out(v.size() * sizeof(T));
    std::memcpy(out.data(), v.data(), out.size());
    return out;
}

inline std::vector<int32_t> iota_positions(uint32_t first, uint32_t count) {
    std::vector<int32_t> p(count);
    for (uint32_t i = 0; i < count; ++i) p[i] = static_cast<int32_t>(first + i);
    return p;
}

// Every StepIn buffer of the plan from `in`, byte counts checked (an empty entry is zeros of the planned size); a
// StepIn without an entry is refused by name. Batches all StepIn H2D PDMAs into 1 CG wait via scratch_host_ptr().
inline bool fill_inputs(Card& card, const act::ActivationPlan& plan, uint64_t arena, const Inputs& in, std::string& err,
                        const std::unordered_map<std::string, uint64_t>* dev_va_overrides = nullptr) {
    std::vector<Card::PutSlice> slices;
    slices.reserve(24u);
    for (const act::PlannedBuffer& b : plan.buffers) {
        if (b.kind != act::Role::StepIn) continue;
        if (dev_va_overrides != nullptr) {
            if (const auto oit = dev_va_overrides->find(b.name); oit != dev_va_overrides->end() && oit->second != 0ULL) {
                if (oit->second == ~0ULL) continue;
                slices.push_back(Card::PutSlice{arena + b.offset, nullptr, b.bytes, oit->second});
                continue;
            }
        }
        const auto it = in.find(b.name);
        if (it == in.end()) return (err = "no host bytes for step input " + b.name, false);
        if (!it->second.empty() && it->second.size() != b.bytes) {
            return (err = b.name + ": host " + std::to_string(it->second.size()) + " B, plan " +
                              std::to_string(b.bytes) + " B",
                    false);
        }
        slices.push_back(Card::PutSlice{arena + b.offset, it->second.empty() ? nullptr : it->second.data(), b.bytes, 0ULL});
    }
    return card.put_batch(slices, err);
}

// True when a buffer first written after `b`'s last use shares its arena bytes (its values are gone at the end).
inline bool overwritten(const act::ActivationPlan& plan, const act::PlannedBuffer& b) {
    for (const act::PlannedBuffer& c : plan.buffers) {
        const bool after = c.first > b.last && c.kind == act::Role::Out;
        if (after && c.offset < b.offset + b.bytes && b.offset < c.offset + c.bytes) return true;
    }
    return false;
}

// The bytes of planned buffer `name` at `arena`, refused when the plan lacks it.
inline bool read_buffer(Card& card, const act::ActivationPlan& plan, uint64_t arena, const std::string& name, Bytes& out,
                        std::string& err) {
    const act::PlannedBuffer* b = plan.find(name);
    if (b == nullptr) return (err = name + " is not planned", false);
    out.resize(b->bytes);
    return card.get(arena + b->offset, out.data(), out.size(), err) || (err = name + " read back: " + err, false);
}

// A new device buffer holding `bytes`, held until the card closes; 0 on failure.
inline uint64_t put_new(Card& card, const Bytes& bytes, std::string& err) {
    const uint64_t va = card.alloc(bytes.size(), err);
    return va != 0u && card.put(va, bytes.data(), bytes.size(), err) ? va : 0u;
}

inline HostCopy host_copy(Card& card) {
    return [&card](uint64_t va, void* host, uint64_t bytes, bool to_device, std::string* err) {
        std::string why;
        const bool  ok = to_device ? card.put(va, host, bytes, why) : card.get(va, host, bytes, why);
        if (!ok && err != nullptr) *err = why;
        return ok;
    };
}

// The RoPE table of every rope class of the graph, positions 0 to `positions` - 1, on the card.
inline bool upload_rope(Card& card, const ge::LayerGraph& graph, uint32_t positions, std::vector<RopeTableVa>& out,
                        std::string& err) {
    for (const ge::RopeTableKey& key : rope_keys(graph)) {
        banz::rope::Table t;
        if (!banz::rope::build_table(key, positions, t, &err)) return false;
        const uint64_t va = put_new(card, raw_bytes(t.values), err);
        if (va == 0u) return false;
        out.push_back({key, t.width, t.positions, va});
    }
    return true;
}

// Every compressor tail to a sequence's start (model.py:453-455): kv_state zeros, score_state -inf.
inline bool reset_tails(Card& card, const std::vector<CompressorTailsVa>& tails, std::string& err) {
    for (const CompressorTailsVa& t : tails) {
        const size_t             n = size_t(t.width) * t.ring * t.slots;
        const std::vector<float> kv(n, 0.0f), score(n, -std::numeric_limits<float>::infinity());
        if (!card.put(t.kv_state_va, kv.data(), n * 4u, err) || !card.put(t.score_state_va, score.data(), n * 4u, err)) {
            return (err = "compressor tails of layer " + std::to_string(t.layer) + ": " + err, false);
        }
    }
    return true;
}

// The tails of every pooling compressor of the graph (`ring` rows, one chat slot), at a sequence's start.
inline bool alloc_tails(Card& card, const ge::LayerGraph& graph, uint32_t ring, std::vector<CompressorTailsVa>& out,
                        std::string& err) {
    for (CompressorTailsVa t : compressor_layers(graph)) {
        t.ring               = ring;
        t.slots              = 1u;
        const uint64_t bytes = uint64_t(t.width) * t.ring * t.slots * 4u;
        t.kv_state_va        = card.alloc(bytes, err);
        t.score_state_va     = card.alloc(bytes, err);
        if (t.kv_state_va == 0u || t.score_state_va == 0u) return (err = "compressor tails: " + err, false);
        out.push_back(t);
    }
    return reset_tails(card, out, err);
}

} // namespace banz::dsv41::cardtool
