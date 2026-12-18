// Weight upload streaming: spans through rotating DMA staging slots, one CRC32 pass per byte (combined into
// each pack tensor and each span), device read-back, device views, and op_weight_vas.
#include "banz/weight_upload.hpp"

#include "banz/layer_graph.hpp"
#include "weight_upload_detail.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <fcntl.h>
#include <optional>
#include <unistd.h>

namespace banz::weights {
namespace {

using detail::crc_update;
using detail::fail;
using detail::hex32;

class PackFile {
public:
    explicit PackFile(const std::string& path) : fd_(::open(path.c_str(), O_RDONLY | O_CLOEXEC)) {
        if (fd_ >= 0) (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_SEQUENTIAL);
    }
    ~PackFile() {
        if (fd_ >= 0) ::close(fd_);
    }
    PackFile(const PackFile&)            = delete;
    PackFile& operator=(const PackFile&) = delete;

    bool ok() const { return fd_ >= 0; }
    bool read_at(uint8_t* dst, uint64_t n, uint64_t off) const {
        while (n > 0u) {
            const ssize_t r = ::pread(fd_, dst, n, static_cast<off_t>(off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) return false;
            dst += r;
            n -= static_cast<uint64_t>(r);
            off += static_cast<uint64_t>(r);
        }
        return true;
    }

private:
    int fd_ = -1;
};

// Walks the CRC-carrying (pack) tensors in region order. Each streamed chunk is cut into segments (gaps and
// tensor parts); every segment is CRC'd once and combined into its tensor and its span.
class CrcWalk {
public:
    explicit CrcWalk(const PlacementPlan& plan) {
        for (const auto& t : plan.tensors) {
            if (t.has_crc32) t_.push_back(&t);
        }
    }

    bool feed(uint64_t off, const uint8_t* data, uint64_t n, uint32_t& span_crc, std::string* err) {
        for (uint64_t pos = off; pos < off + n;) {
            if (!settle_empty(err)) return false;
            const TensorPlacement* t   = k_ < t_.size() ? t_[k_] : nullptr;
            const bool             in  = t != nullptr && t->hbm_offset <= pos;
            const uint64_t         lim = t == nullptr ? off + n : (in ? t->hbm_offset + t->bytes : t->hbm_offset);
            if (lim <= pos) return fail(err, "tensor " + t->name + " was skipped by the upload spans");
            const uint64_t         len = std::min(lim, off + n) - pos;
            const uint32_t         c   = crc_update(0u, data + (pos - off), len);
            span_crc                   = ge::bnzw_crc32_combine(span_crc, c, len);
            pos += len;
            if (in && !add_to_tensor(c, len, err)) return false;
        }
        return true;
    }

    bool all_done(std::string* err) {
        if (!settle_empty(err)) return false;
        return k_ == t_.size() || fail(err, "tensor " + t_[k_]->name + " was not fully streamed (plan and spans disagree)");
    }
    uint32_t verified() const { return verified_; }

private:
    bool add_to_tensor(uint32_t c, uint64_t len, std::string* err) {
        crc_ = ge::bnzw_crc32_combine(crc_, c, len);
        seen_ += len;
        return seen_ < t_[k_]->bytes || finish(err);
    }
    bool settle_empty(std::string* err) {
        while (k_ < t_.size() && t_[k_]->bytes == 0u) {
            if (!finish(err)) return false;
        }
        return true;
    }
    bool finish(std::string* err) {
        const TensorPlacement& t = *t_[k_];
        if (crc_ != t.crc32) {
            return fail(err, "CRC32 mismatch in " + t.name + " (TOC " + hex32(t.crc32) + ", file bytes " + hex32(crc_) +
                                 "): the pack file is damaged; recopy or repack it");
        }
        ++verified_;
        ++k_;
        crc_  = 0u;
        seen_ = 0u;
        return true;
    }

    std::vector<const TensorPlacement*> t_;
    size_t                              k_        = 0u;
    uint32_t                            crc_      = 0u;
    uint64_t                            seen_     = 0u;
    uint32_t                            verified_ = 0u;
};

std::string hex64(uint64_t v) {
    char buf[24];
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(v));
    return buf;
}

class Streamer {
public:
    Streamer(const PlacementPlan& plan, const DmaOps& dma, UploadReport& rep)
        : plan_(plan), dma_(dma), rep_(rep), pending_(dma.slots), span_crc_(plan.spans.size(), 0u), crc_(plan) {}

    // On failure the copies already submitted may still be in flight: upload_rank settles them before it frees.
    bool run(bool verify_read_back, std::string* err) {
        for (size_t s = 0; s < plan_.spans.size(); ++s) {
            if (!stream_span(s, err)) return false;
        }
        if (!drain(err) || !crc_.all_done(err)) return false;
        rep_.crc_verified = crc_.verified();
        for (size_t s = 0; verify_read_back && s < plan_.spans.size(); ++s) {
            if (!read_back_span(s, err)) return false;
        }
        return true;
    }

    // True once no submitted copy can still read a staging slot or write the region: every one confirmed by a
    // wait, or aborted. A wait that already timed out is not retried (on a card the timeout poisons the stream).
    bool settle(std::string* why) {
        const std::optional<uint64_t> last = last_pending();
        if (!last) return true;
        const bool done = (!stalled_ && dma_.wait(*last, why)) || dma_.abort(*last, why);
        if (done) clear_pending();
        return done;
    }

    uint64_t last_ticket() const { return last_pending().value_or(0u); }

    void publish_views() {
        rep_.weights.rank       = plan_.rank;
        rep_.weights.world_size = plan_.world_size;
        rep_.weights.by_name.reserve(plan_.tensors.size());
        for (const auto& t : plan_.tensors) {
            ge::BnzwTensorView v;
            v.addr   = rep_.region_va + t.hbm_offset;
            v.nbytes = t.bytes;
            v.dtype  = t.dtype;
            v.shape  = t.shape;
            rep_.weights.by_name.emplace(t.name, std::move(v));
        }
    }

private:
    std::optional<uint64_t> last_pending() const {
        std::optional<uint64_t> last;
        for (const auto& p : pending_) {
            if (p && (!last || *p > *last)) last = p;
        }
        return last;
    }

    void clear_pending() {
        for (auto& p : pending_) p.reset();
    }

    // Waits for every copy up to `ticket`; a failed wait marks the stream stalled (its copies stay pending).
    bool wait_for(uint64_t ticket, std::string* err) {
        if (dma_.wait(ticket, err)) return true;
        stalled_ = true;
        return false;
    }

    bool free_slot(uint32_t slot, std::string* err) {
        if (!pending_[slot]) return true;
        if (!wait_for(*pending_[slot], err)) return false;
        pending_[slot].reset();
        return true;
    }

    bool drain(std::string* err) {
        const std::optional<uint64_t> last = last_pending();
        if (last && !wait_for(*last, err)) return false;
        clear_pending();
        return true;
    }

    // The staging buffer of `slot` filled with the next n file bytes; nullptr (err set) when it cannot be.
    uint8_t* stage(const PackFile& f, const UploadSpan& sp, uint64_t done, uint64_t n, uint32_t slot, std::string* err) {
        if (!free_slot(slot, err)) return nullptr;
        uint8_t* buf = dma_.staging(slot);
        if (buf == nullptr) {
            (void)fail(err, "staging slot " + std::to_string(slot) + " is held by an unconfirmed DMA of an earlier "
                            "upload; close and reopen the card (or let that DMA complete) before uploading again");
            return nullptr;
        }
        if (!f.read_at(buf, n, sp.file_offset + done)) {
            (void)fail(err, "short read of " + sp.file + " at byte " + std::to_string(sp.file_offset + done));
            return nullptr;
        }
        return buf;
    }

    bool stream_span(size_t s, std::string* err) {
        const UploadSpan& sp = plan_.spans[s];
        const PackFile    f(sp.file);
        if (!f.ok()) return fail(err, "cannot open " + sp.file);
        for (uint64_t done = 0u; done < sp.bytes;) {
            const uint64_t n    = std::min(dma_.chunk_bytes, sp.bytes - done);
            const uint32_t slot = rep_.chunks % dma_.slots;
            uint64_t       tick = 0u;
            uint8_t*       buf  = stage(f, sp, done, n, slot, err);
            if (buf == nullptr || !crc_.feed(sp.hbm_offset + done, buf, n, span_crc_[s], err)) return false;
            if (!dma_.submit_h2d(slot, rep_.region_va + sp.hbm_offset + done, n, tick, err)) return false;
            pending_[slot] = tick;
            ++rep_.chunks;
            rep_.bytes_copied += n;
            done += n;
        }
        return true;
    }

    bool read_back_span(size_t s, std::string* err) {
        const UploadSpan&    sp = plan_.spans[s];
        std::vector<uint8_t> buf(static_cast<size_t>(std::min(dma_.chunk_bytes, sp.bytes)));
        uint32_t             c = 0u;
        for (uint64_t done = 0u; done < sp.bytes;) {
            const uint64_t n = std::min(dma_.chunk_bytes, sp.bytes - done);
            if (!dma_.read_back(rep_.region_va + sp.hbm_offset + done, buf.data(), n, err)) return false;
            c = crc_update(c, buf.data(), n);
            done += n;
        }
        if (c != span_crc_[s]) {
            return fail(err, "read-back CRC32 mismatch in span " + std::to_string(s) + " of " + sp.file + " (file " +
                                 hex32(span_crc_[s]) + ", device " + hex32(c) + "): DMA or HBM fault; reload this rank");
        }
        ++rep_.read_back_verified;
        return true;
    }

    const PlacementPlan&                 plan_;
    const DmaOps&                        dma_;
    UploadReport&                        rep_;
    std::vector<std::optional<uint64_t>> pending_;
    std::vector<uint32_t>                span_crc_;
    CrcWalk                              crc_;
    bool                                 stalled_ = false; // a wait failed: its copies may still be in flight
};

bool dma_ready(const DmaOps& d, std::string* err) {
    const bool hooks = d.alloc && d.release && d.staging && d.submit_h2d && d.wait && d.read_back && d.abort &&
                       d.release_after;
    if (!hooks) {
        return fail(err, "DmaOps is missing a hook (alloc, release, staging, submit_h2d, wait, read_back, abort, "
                         "release_after)");
    }
    if (d.slots == 0u || d.chunk_bytes == 0u) return fail(err, "DmaOps needs at least one staging slot and a chunk size");
    return true;
}

// A failed upload frees its region only once no copy can still write it. Otherwise the backend holds the region
// (and the staging buffers stay unavailable) until the copies are confirmed or aborted; the report names it.
bool release_failed(Streamer& st, const DmaOps& dma, UploadReport& out, std::string* err) {
    std::string why;
    if (st.settle(&why)) {
        dma.release(out.region_va);
    } else {
        dma.release_after(out.region_va, st.last_ticket());
        out.held_va = out.region_va;
        if (err != nullptr) {
            *err += "; region " + hex64(out.region_va) + " and the staging buffers stay held until DMA ticket " +
                    std::to_string(st.last_ticket()) + " is confirmed or aborted (" + why + ")";
        }
    }
    out.region_va = 0u;
    return false;
}

} // namespace

bool upload_rank(const PlacementPlan& plan, const DmaOps& dma, bool verify_read_back, UploadReport& out,
                 std::string* err) {
    out = UploadReport{};
    if (!plan.fits) return fail(err, "refused before allocating: " + format_budget(plan));
    if (!dma_ready(dma, err) || !validate_plan(plan, err)) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (!dma.alloc(plan.weights_bytes, out.region_va, err)) return false;
    Streamer st(plan, dma, out);
    if (!st.run(verify_read_back, err)) return release_failed(st, dma, out, err);
    st.publish_views();
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

std::unordered_map<std::string, uint64_t> op_weight_vas(const ge::WeightBindingTable& table) {
    std::unordered_map<std::string, uint64_t> out;
    const auto key = [](const ge::WeightSlotBinding& b) {
        return (b.layer_id >= 0 ? "L" + std::to_string(b.layer_id) + "." : std::string()) + b.op_name;
    };
    for (const auto& b : table.bindings) {
        if (b.slot_role == "weight" && b.view.valid()) out[key(b)] = b.view.addr;
    }
    for (const auto& b : table.bindings) {
        if (b.view.valid()) out.emplace(key(b), b.view.addr);
    }
    return out;
}

} // namespace banz::weights
