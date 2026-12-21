// Cross-chat suffix drafts; see engine/include/banz/suffix_draft.hpp.
#include "banz/suffix_draft.hpp"

#include <algorithm>

namespace banz::spec {

namespace {

// Index of the largest share (lowest id on ties); `d` is not empty.
size_t top_share(const SparseDist& d) noexcept {
    size_t best = 0u;
    for (size_t i = 1u; i < d.ids.size(); ++i) {
        const bool more = d.probs[i] > d.probs[best];
        if (more || (d.probs[i] == d.probs[best] && d.ids[i] < d.ids[best])) best = i;
    }
    return best;
}

} // namespace

SuffixDrafter::SuffixDrafter(SuffixConfig cfg) : cfg_(cfg) {
    cfg_.max_depth = std::max(cfg_.max_depth, 2u);
    cfg_.max_nodes = std::max(cfg_.max_nodes, cfg_.max_depth + 2u);
    reset();
}

void SuffixDrafter::reset() {
    nodes_.assign(1u, Node{});
    open_.clear();
}

uint32_t SuffixDrafter::child(uint32_t node, int32_t tok) const noexcept {
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) {
        if (nodes_[c].tok == tok) return c;
    }
    return 0u;
}

uint32_t SuffixDrafter::child_or_add(uint32_t node, int32_t tok) {
    const uint32_t found = child(node, tok);
    if (found != 0u) return found;
    Node n;
    n.tok = tok;
    n.next = nodes_[node].first_child;
    n.depth = nodes_[node].depth + 1u;
    nodes_.push_back(n);
    const auto id = static_cast<uint32_t>(nodes_.size() - 1u);
    nodes_[node].first_child = id;
    return id;
}

void SuffixDrafter::observe(uint64_t chat, std::span<const int32_t> tokens) {
    std::vector<uint32_t> grown;
    for (int32_t tok : tokens) {
        if (nodes_.size() + cfg_.max_depth + 1u > cfg_.max_nodes) reset();
        std::vector<uint32_t>& open = open_[chat];
        open.push_back(0u); // the suffix that starts at this token
        grown.clear();
        for (uint32_t n : open) {
            if (nodes_[n].depth >= cfg_.max_depth) continue;
            const uint32_t c = child_or_add(n, tok);
            ++nodes_[c].count;
            grown.push_back(c);
        }
        open.swap(grown);
    }
}

void SuffixDrafter::forget(uint64_t chat) { open_.erase(chat); }

uint32_t SuffixDrafter::match_tail(std::span<const int32_t> tail) const noexcept {
    const size_t longest = std::min<size_t>(tail.size(), cfg_.max_depth - 1u);
    for (size_t m = longest; m >= std::max<size_t>(cfg_.min_match, 1u); --m) {
        uint32_t node = 0u;
        for (size_t i = tail.size() - m; i < tail.size(); ++i) {
            node = child(node, tail[i]);
            if (node == 0u) break;
        }
        if (node != 0u && nodes_[node].first_child != 0u) return node;
    }
    return 0u;
}

void SuffixDrafter::child_shares(uint32_t node, SparseDist& out) const {
    out.clear();
    double total = 0.0;
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) total += nodes_[c].count;
    if (!(total > 0.0)) return;
    for (uint32_t c = nodes_[node].first_child; c != 0u; c = nodes_[c].next) {
        out.ids.push_back(nodes_[c].tok);
        out.probs.push_back(nodes_[c].count / total);
    }
}

// Whether to guess at a node is decided from the path so far and the node's largest share, never from the drawn
// token, so a sampled guess keeps exactly the law of its q row.
SuffixProposal SuffixDrafter::propose(std::span<const int32_t> tail, const DrawKey* key, uint64_t position) const {
    SuffixProposal out;
    uint32_t node = match_tail(tail);
    double score = 1.0;
    SparseDist q;
    for (uint32_t j = 0u; node != 0u && j < cfg_.max_draft && nodes_[node].depth < cfg_.max_depth; ++j) {
        child_shares(node, q);
        if (q.ids.empty() || score * q.probs[top_share(q)] < cfg_.min_score) break;
        const int32_t tok = key ? draw_from(q, lane_uniforms(*key, position + j, DrawStream::kDraft).a)
                                : q.ids[top_share(q)];
        score *= q.prob_of(tok);
        out.drafts.push_back(tok);
        out.expected_kept += score;
        if (key) out.q_rows.push_back(q);
        node = child(node, tok);
    }
    return out;
}

} // namespace banz::spec
