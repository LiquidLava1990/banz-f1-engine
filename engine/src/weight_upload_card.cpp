// CardDma: the weight upload DMA backend on a Gaudi 2 card (DirectScalCard). Staging buffers are 4 KiB
// aligned host memory mapped once with map_host; H2D runs on PDMA through submit_pdma_async and
// wait_pdma_cg; read-back goes through one mapped bounce buffer with memcpy_d2h. A region or staging slot a
// copy may still touch is never freed, unmapped or refilled before a wait confirms that copy.
#include "banz/weight_upload.hpp"

#include "banz/hw_direct_scal.hpp"
#include "weight_upload_detail.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>

namespace banz::weights {

namespace {
constexpr double kPdmaWaitMs = 60000.0; // a 64 MiB chunk takes milliseconds; a minute means the card is stuck
} // namespace

struct CardDma::State {
    ge::DirectScalCard&               card;
    uint64_t                          chunk = 0u;
    std::vector<uint8_t*>             host;        // slots, then the read-back bounce buffer
    std::vector<uint64_t>             host_va;     // map_host device VAs, same order
    std::vector<uint64_t>             slot_ticket; // last H2D ticket that reads each staging slot
    std::map<uint64_t, ge::HbmAlloc>  allocs;      // weights regions not yet taken
    std::map<uint64_t, uint64_t>      held;        // region va -> H2D ticket a failed upload may still write it at
    uint64_t                          submitted = 0u; // highest H2D ticket handed out
    uint64_t                          completed = 0u; // every H2D ticket <= completed is confirmed done
    std::string                       init_err;

    State(ge::DirectScalCard& c, uint64_t chunk_bytes) : card(c), chunk(detail::align_up(chunk_bytes, 4096u)) {}

    bool map_buffers(uint32_t count) {
        for (uint32_t i = 0; i < count; ++i) {
            auto* p = static_cast<uint8_t*>(std::aligned_alloc(4096u, static_cast<size_t>(chunk)));
            if (p == nullptr) return detail::fail(&init_err, "cannot allocate a staging buffer");
            host.push_back(p);
            const uint64_t va = card.map_host(p, chunk, &init_err);
            if (va == 0u) return detail::fail(&init_err, "map_host of a staging buffer failed: " + init_err);
            host_va.push_back(va);
        }
        return true;
    }

    bool alloc(uint64_t bytes, uint64_t& va, std::string* err) {
        ge::HbmAlloc a = card.alloc_hbm(bytes, err);
        if (!a.valid()) return detail::fail(err, "alloc_hbm of " + std::to_string(bytes) + " bytes failed");
        va = a.dev_va;
        allocs.emplace(va, a);
        return true;
    }

    void release(uint64_t va) {
        const auto it = allocs.find(va);
        if (it == allocs.end()) return;
        card.free_hbm(it->second);
        allocs.erase(it);
    }

    bool read_back(uint64_t src, uint8_t* dst, uint64_t bytes, std::string* err) {
        if (bytes > chunk || host.empty()) return detail::fail(err, "read-back larger than the bounce buffer");
        if (!card.memcpy_d2h(host_va.back(), src, bytes, nullptr, err)) return false;
        std::memcpy(dst, host.back(), static_cast<size_t>(bytes));
        return true;
    }

    bool submit(uint32_t slot, uint64_t dst, uint64_t bytes, uint64_t& t, std::string* err) {
        if (slot >= slot_ticket.size() || slot + 1u >= host_va.size()) {
            return detail::fail(err, "no staging slot " + std::to_string(slot));
        }
        if (!card.submit_pdma_async(ge::kPdmaHost2Dev, dst, host_va[slot], bytes, &t, err)) return false;
        slot_ticket[slot] = t;
        submitted         = std::max(submitted, t);
        return true;
    }

    // A wait that returns true confirms every H2D copy up to `t`; regions held for those copies are freed then.
    // After a timeout the card is poisoned and later waits fail, so held regions wait for the card's close.
    bool wait(uint64_t t, std::string* err) {
        if (!card.wait_pdma_cg(ge::kPdmaHost2Dev, t, kPdmaWaitMs, err)) return false;
        completed = std::max(completed, t);
        free_settled();
        return true;
    }

    void release_after(uint64_t va, uint64_t t) {
        held[va] = t;
        free_settled();
    }

    void free_settled() {
        for (auto it = held.begin(); it != held.end();) {
            if (it->second > completed) {
                ++it;
                continue;
            }
            release(it->first);
            it = held.erase(it);
        }
    }

    // nullptr while a copy that reads the slot is unconfirmed (a later upload must not refill it).
    uint8_t* staging(uint32_t slot) const {
        return slot < slot_ticket.size() && slot + 1u < host.size() && slot_ticket[slot] <= completed ? host[slot] : nullptr;
    }

    bool in_flight() const { return submitted > completed; }

    // An unconfirmed copy may still read the staging buffers or write a held region while the card is open: free
    // only the regions no copy targets and leave the rest mapped; closing the card tears them down.
    void leave_unconfirmed() {
        for (auto it = allocs.begin(); it != allocs.end();) {
            if (held.count(it->first) != 0u) {
                ++it;
                continue;
            }
            card.free_hbm(it->second);
            it = allocs.erase(it);
        }
        std::fprintf(stderr, "CardDma: PDMA ticket %llu is unconfirmed (confirmed up to %llu); leaving %zu weight regions "
                             "and %zu staging buffers mapped until the card is closed\n",
                     static_cast<unsigned long long>(submitted), static_cast<unsigned long long>(completed), held.size(),
                     host.size());
    }
};

CardDma::CardDma(ge::DirectScalCard& card, uint64_t chunk_bytes, uint32_t slots)
    : s_(std::make_unique<State>(card, chunk_bytes)) {
    if (slots == 0u || chunk_bytes == 0u) {
        s_->init_err = "CardDma needs at least one slot and a chunk size";
        return;
    }
    s_->slot_ticket.assign(slots, 0u);
    (void)s_->map_buffers(slots + 1u);
}

CardDma::~CardDma() {
    if (s_->in_flight() && s_->card.is_open()) {
        s_->leave_unconfirmed();
        return;
    }
    for (auto& [va, a] : s_->allocs) s_->card.free_hbm(a);
    for (const uint64_t va : s_->host_va) s_->card.unmap_host(va);
    for (uint8_t* p : s_->host) std::free(p);
}

bool CardDma::ready(std::string* err) const {
    return s_->init_err.empty() || detail::fail(err, s_->init_err);
}

DmaOps CardDma::ops() {
    State* s = s_.get();
    DmaOps d;
    d.alloc      = [s](uint64_t bytes, uint64_t& va, std::string* err) { return s->alloc(bytes, va, err); };
    d.release    = [s](uint64_t va) { s->release(va); };
    d.staging    = [s](uint32_t slot) { return s->staging(slot); };
    d.submit_h2d = [s](uint32_t slot, uint64_t dst, uint64_t bytes, uint64_t& t, std::string* err) {
        return s->submit(slot, dst, bytes, t, err);
    };
    d.wait        = [s](uint64_t t, std::string* err) { return s->wait(t, err); };
    d.read_back   = [s](uint64_t src, uint8_t* dst, uint64_t bytes, std::string* err) { return s->read_back(src, dst, bytes, err); };
    d.abort       = [](uint64_t, std::string* err) {
        return detail::fail(err, "the card path has no PDMA abort, and a PDMA wait timeout poisons the card: close and "
                                 "reopen it to reclaim the held region and staging buffers");
    };
    d.release_after = [s](uint64_t va, uint64_t t) { s->release_after(va, t); };
    d.slots       = s->init_err.empty() && s->host_va.size() > 1u ? static_cast<uint32_t>(s->host_va.size() - 1u) : 0u;
    d.chunk_bytes = s->chunk;
    return d;
}

ge::HbmAlloc CardDma::take(uint64_t region_va) {
    const auto it = s_->allocs.find(region_va);
    if (it == s_->allocs.end()) return ge::HbmAlloc{};
    ge::HbmAlloc a = it->second;
    s_->allocs.erase(it);
    return a;
}

} // namespace banz::weights
