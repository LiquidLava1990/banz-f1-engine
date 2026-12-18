// SimulatedHbm: the CPU stand-in for a card used by the weight upload tests. Copies land at wait(), like
// PDMA reading the staging buffer after submit returns. Allocation is first fit, so a freed range is handed
// out again; fault hooks time out waits, land queued copies late and confirm aborts.
#include "banz/weight_upload.hpp"

#include "weight_upload_detail.hpp"

#include <algorithm>
#include <cstring>
#include <deque>
#include <map>
#include <optional>

namespace banz::weights {

struct SimulatedHbm::State {
    struct Copy {
        uint64_t ticket = 0u;
        uint32_t slot   = 0u;
        uint64_t dst    = 0u;
        uint64_t bytes  = 0u;
    };
    struct Held {
        uint64_t va     = 0u;
        uint64_t ticket = 0u;
    };

    uint64_t                                 base      = 0u;
    uint64_t                                 capacity  = 0u;
    uint64_t                                 chunk     = 0u;
    uint64_t                                 ticket    = 0u;
    uint64_t                                 done      = 0u; // every ticket <= done landed or was aborted
    uint32_t                                 made      = 0u;
    uint32_t                                 stray     = 0u;
    uint32_t                                 timeouts  = 0u;
    bool                                     can_abort = false;
    std::map<uint64_t, std::vector<uint8_t>> mem;
    std::vector<std::vector<uint8_t>>        staging;
    std::vector<uint64_t>                    slot_ticket; // last ticket that reads each staging slot
    std::deque<Copy>                         queue;
    std::vector<Held>                        held;
    std::optional<uint64_t>                  corrupt;

    const uint8_t* find(uint64_t va, uint64_t bytes) const {
        auto it = mem.upper_bound(va);
        if (it == mem.begin()) return nullptr;
        --it;
        const uint64_t rel = va - it->first;
        return rel <= it->second.size() && bytes <= it->second.size() - rel ? it->second.data() + rel : nullptr;
    }
    uint8_t* find_mut(uint64_t va, uint64_t bytes) { return const_cast<uint8_t*>(find(va, bytes)); }

    // Lowest gap of [base, base + capacity) that fits `span` bytes; false when none does.
    bool first_fit(uint64_t span, uint64_t& at) const {
        at = base;
        for (const auto& [va, m] : mem) {
            if (va - at >= span) break;
            at = va + detail::align_up(m.size(), 4096u);
        }
        return at - base <= capacity && span <= capacity - (at - base);
    }

    bool alloc(uint64_t bytes, uint64_t& va, std::string* err) {
        const uint64_t span = detail::align_up(bytes, 4096u);
        if (bytes == 0u || span < bytes || !first_fit(span, va)) {
            return detail::fail(err, "simulated HBM cannot fit " + std::to_string(bytes) + " bytes");
        }
        mem.emplace(va, std::vector<uint8_t>(static_cast<size_t>(bytes), 0u));
        ++made;
        return true;
    }

    bool submit(uint32_t slot, uint64_t dst, uint64_t bytes, uint64_t& out, std::string* err) {
        if (slot >= staging.size() || bytes > chunk || find(dst, bytes) == nullptr) {
            return detail::fail(err, "simulated DMA outside a staging slot or an allocation");
        }
        out               = ++ticket;
        slot_ticket[slot] = out;
        queue.push_back({out, slot, dst, bytes});
        return true;
    }

    void land(const Copy& c) {
        uint8_t* d = find_mut(c.dst, c.bytes);
        if (d == nullptr) {
            ++stray; // a late copy into freed HBM: the hazard release_after exists for
            return;
        }
        std::memcpy(d, staging[c.slot].data(), static_cast<size_t>(c.bytes));
        if (corrupt && *corrupt >= c.dst && *corrupt < c.dst + c.bytes) {
            d[*corrupt - c.dst] ^= 0x5Au;
            corrupt.reset();
        }
    }

    // Every copy up to `upto` is finished (landed, or dropped by an abort): free the regions held for them.
    void settle(uint64_t upto) {
        done = std::max(done, std::min(upto, ticket));
        const auto ready = [this](const Held& h) { return h.ticket <= done; };
        for (const Held& h : held) {
            if (ready(h)) mem.erase(h.va);
        }
        held.erase(std::remove_if(held.begin(), held.end(), ready), held.end());
    }

    bool wait(uint64_t upto, std::string* err) {
        if (timeouts > 0u) {
            --timeouts;
            return detail::fail(err, "simulated PDMA wait timed out at ticket " + std::to_string(upto));
        }
        land_upto(upto);
        return true;
    }

    void land_upto(uint64_t upto) {
        while (!queue.empty() && queue.front().ticket <= upto) {
            land(queue.front());
            queue.pop_front();
        }
        settle(upto);
    }

    bool abort(uint64_t upto, std::string* err) {
        if (!can_abort) return detail::fail(err, "simulated PDMA abort not confirmed");
        while (!queue.empty() && queue.front().ticket <= upto) queue.pop_front();
        settle(upto);
        return true;
    }

    void release_after(uint64_t va, uint64_t t) {
        if (t <= done) {
            mem.erase(va);
            return;
        }
        held.push_back({va, t});
    }

    uint8_t* slot_buffer(uint32_t slot) {
        return slot < staging.size() && slot_ticket[slot] <= done ? staging[slot].data() : nullptr;
    }

    bool read_back(uint64_t src, uint8_t* dst, uint64_t bytes, std::string* err) {
        const uint8_t* s = find(src, bytes);
        if (s == nullptr) return detail::fail(err, "simulated read-back outside an allocation");
        std::memcpy(dst, s, static_cast<size_t>(bytes));
        return true;
    }
};

SimulatedHbm::SimulatedHbm(uint64_t base_va, uint64_t capacity_bytes, uint64_t chunk_bytes, uint32_t slots)
    : s_(std::make_unique<State>()) {
    s_->base     = base_va;
    s_->capacity = capacity_bytes;
    s_->chunk    = chunk_bytes;
    s_->staging.assign(slots, std::vector<uint8_t>(static_cast<size_t>(chunk_bytes), 0u));
    s_->slot_ticket.assign(slots, 0u);
}

SimulatedHbm::~SimulatedHbm() = default;

DmaOps SimulatedHbm::ops() {
    State* s = s_.get();
    DmaOps d;
    d.alloc      = [s](uint64_t bytes, uint64_t& va, std::string* err) { return s->alloc(bytes, va, err); };
    d.release    = [s](uint64_t va) { s->mem.erase(va); };
    d.staging    = [s](uint32_t slot) { return s->slot_buffer(slot); };
    d.submit_h2d = [s](uint32_t slot, uint64_t dst, uint64_t bytes, uint64_t& t, std::string* err) {
        return s->submit(slot, dst, bytes, t, err);
    };
    d.wait          = [s](uint64_t ticket, std::string* err) { return s->wait(ticket, err); };
    d.read_back     = [s](uint64_t src, uint8_t* dst, uint64_t bytes, std::string* err) { return s->read_back(src, dst, bytes, err); };
    d.abort         = [s](uint64_t ticket, std::string* err) { return s->abort(ticket, err); };
    d.release_after = [s](uint64_t va, uint64_t ticket) { s->release_after(va, ticket); };
    d.slots         = static_cast<uint32_t>(s->staging.size());
    d.chunk_bytes   = s->chunk;
    return d;
}

const uint8_t* SimulatedHbm::at(uint64_t va, uint64_t bytes) const {
    return s_->find(va, bytes);
}

uint32_t SimulatedHbm::allocations() const noexcept {
    return s_->made;
}

uint32_t SimulatedHbm::live_allocations() const noexcept {
    return static_cast<uint32_t>(s_->mem.size());
}

uint32_t SimulatedHbm::stray_copies() const noexcept {
    return s_->stray;
}

void SimulatedHbm::corrupt_after_copy(uint64_t va) {
    s_->corrupt = va;
}

void SimulatedHbm::time_out_waits(uint32_t count) {
    s_->timeouts = count;
}

void SimulatedHbm::complete_in_flight() {
    s_->land_upto(s_->ticket);
}

void SimulatedHbm::confirm_aborts(bool confirm) {
    s_->can_abort = confirm;
}

} // namespace banz::weights
