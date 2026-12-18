// Unit tests for the standalone 3-stage DSpark / MTP (nextn=5) draft graph contract and hidden-state tap.
// Pure CPU; skips the live rank0.bnzw TOC check gracefully when the pack file is absent.

#include "banz/bnzw_loader.hpp"
#include "banz/dsv41_mtp_graph.hpp"
#include "banz/dsv41_upload.hpp"
#include "banz/dsv41_weights.hpp"

#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

namespace {

namespace mtp = banz::dsv41::mtp;
using DT      = ge::BnzwDType;
using Mode    = mtp::SharedExpertInventoryMode;

constexpr const char* kPackDir = "/mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4";
constexpr uint64_t    kOneGiB  = 1ull << 30;

int g_checks   = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (ok) return;
    ++g_failures;
    std::printf("FAIL: %s\n", what.c_str());
}

const mtp::MtpTensorSpec* find_tensor(const std::vector<mtp::MtpTensorSpec>& list, const std::string& name) {
    for (const mtp::MtpTensorSpec& t : list) {
        if (t.name == name) return &t;
    }
    return nullptr;
}

void test_stage_specs() {
    std::string err;
    size_t      total = 0u;
    const size_t kExpectedPerStage[3] = {224u, 221u, 225u};

    for (uint32_t s = 0u; s < 3u; ++s) {
        mtp::MtpStageSpec st{};
        check(mtp::MtpStageSpec::make(s, st, &err), "MtpStageSpec::make stage " + std::to_string(s) + ": " + err);
        check(st.stage == s, "stage index matches");
        check(st.tp == 4u && st.rank == 0u, "default tp=4 rank=0");
        check(st.n_routed_experts == 128u && st.top_k == 3u && st.local_experts == 32u, "expert counts");
        check(st.sliding_window == 128u && st.ring_size == 160u && st.block_size == 5u, "window/ring/block");
        check(st.noise_token_id == 128799, "noise token id");
        check(st.hidden == 5120u && st.concat_hidden == 15360u, "hidden/concat_hidden");
        check(st.markov_rank == 256u && st.vocab == 129280u, "markov_rank/vocab");
        check(st.hc_mult == 4u && st.local_heads == 16u && st.head_dim == 512u, "hc/heads/head_dim");
        check(st.has_main_proj == (s == 0u), "has_main_proj only on stage 0");
        check(st.has_output_heads == (s == 2u), "has_output_heads only on stage 2");
        check(st.prefix == "mtp." + std::to_string(s) + ".", "stage prefix");
        check(st.tensors.size() == kExpectedPerStage[s],
              "stage " + std::to_string(s) + " tensor count == " + std::to_string(kExpectedPerStage[s]));
        check(st.local_expert_ids.size() == 32u && st.local_expert_ids.front() == 0u &&
                  st.local_expert_ids.back() == 124u,
              "rank 0 expert ids 0, 4, ..., 124");
        total += st.tensors.size();

        const std::string pfx = st.prefix;
        const auto*       wkv = find_tensor(st.tensors, pfx + "attn.wkv.weight");
        check(wkv != nullptr && wkv->dtype == DT::F8_E4M3 && wkv->shape == std::vector<int64_t>({512, 5120}),
              pfx + "attn.wkv.weight shape");
        const auto* wqb = find_tensor(st.tensors, pfx + "attn.wq_b.weight");
        check(wqb != nullptr && wqb->dtype == DT::F8_E4M3 && wqb->shape == std::vector<int64_t>({8192, 1280}),
              pfx + "attn.wq_b.weight shape");
        const auto* woa = find_tensor(st.tensors, pfx + "attn.wo_a.weight");
        check(woa != nullptr && woa->dtype == DT::BF16 && woa->shape == std::vector<int64_t>({2048, 4096}),
              pfx + "attn.wo_a.weight shape");
        const auto* sh1 = find_tensor(st.tensors, pfx + "ffn.shared_experts.w1.weight");
        check(sh1 != nullptr && sh1->dtype == DT::F8_E4M3 && sh1->shape == std::vector<int64_t>({576, 5120}),
              pfx + "shared_experts.w1.weight shape");
        const auto* e0w1 = find_tensor(st.tensors, pfx + "ffn.experts.0.w1.weight");
        check(e0w1 != nullptr && e0w1->dtype == DT::I8 && e0w1->shape == std::vector<int64_t>({2304, 2560}),
              pfx + "experts.0.w1.weight shape");
        const auto* e0s1 = find_tensor(st.tensors, pfx + "ffn.experts.0.w1.scale");
        check(e0s1 != nullptr && e0s1->dtype == DT::F8_E8M0 && e0s1->shape == std::vector<int64_t>({2304, 160}),
              pfx + "experts.0.w1.scale shape");

        const auto* mp = find_tensor(st.tensors, pfx + "main_proj.weight");
        const auto* mn = find_tensor(st.tensors, pfx + "main_norm.weight");
        const auto* ch = find_tensor(st.tensors, pfx + "confidence_head.proj.weight");
        const auto* me = find_tensor(st.tensors, pfx + "markov_head.embed.weight");
        const auto* mh = find_tensor(st.tensors, pfx + "markov_head.head.weight");
        const auto* fn = find_tensor(st.tensors, pfx + "norm.weight");
        if (s == 0u) {
            check(mp != nullptr && mp->dtype == DT::F8_E4M3 && mp->shape == std::vector<int64_t>({5120, 15360}),
                  "mtp.0.main_proj.weight shape");
            check(mn != nullptr && mn->dtype == DT::BF16 && mn->shape == std::vector<int64_t>({5120}),
                  "mtp.0.main_norm.weight shape");
            check(ch == nullptr && me == nullptr && mh == nullptr && fn == nullptr, "stage 0 has no output heads");
        } else if (s == 1u) {
            check(mp == nullptr && mn == nullptr && ch == nullptr && me == nullptr && mh == nullptr && fn == nullptr,
                  "stage 1 has neither main_proj nor output heads");
        } else {
            check(mp == nullptr && mn == nullptr, "stage 2 has no main_proj");
            check(ch != nullptr && ch->dtype == DT::BF16 && ch->shape == std::vector<int64_t>({1, 5376}),
                  "mtp.2.confidence_head.proj.weight shape");
            check(me != nullptr && me->dtype == DT::BF16 && me->shape == std::vector<int64_t>({129280, 256}),
                  "mtp.2.markov_head.embed.weight shape");
            check(mh != nullptr && mh->dtype == DT::BF16 && mh->shape == std::vector<int64_t>({129280, 256}),
                  "mtp.2.markov_head.head.weight shape");
            check(fn != nullptr && fn->dtype == DT::BF16 && fn->shape == std::vector<int64_t>({5120}),
                  "mtp.2.norm.weight shape");
        }
    }
    check(total == 670u, "total own-rank mtp tensors == 670");

    // Non-zero rank & TP8 sharding checks.
    mtp::MtpStageSpec r1{};
    check(mtp::MtpStageSpec::make(0u, r1, &err, 4u, 1u), "TP4 rank 1 stage 0");
    check(r1.local_expert_ids.front() == 1u && r1.local_expert_ids.back() == 125u, "rank 1 expert ids 1..125");
    check(find_tensor(r1.tensors, "mtp.0.ffn.experts.1.w2.weight") != nullptr, "rank 1 owns expert 1");
    check(find_tensor(r1.tensors, "mtp.0.ffn.experts.0.w2.weight") == nullptr, "rank 1 does not own expert 0");

    mtp::MtpStageSpec tp8{};
    check(mtp::MtpStageSpec::make(2u, tp8, &err, 8u, 5u), "TP8 rank 5 stage 2");
    check(tp8.local_experts == 16u && tp8.local_heads == 8u && tp8.o_lora_local == 1024u && tp8.shared_local == 288u,
          "TP8 sharded dims");

    // Invalid stage / rank rejections.
    mtp::MtpStageSpec bad{};
    check(!mtp::MtpStageSpec::make(3u, bad, &err), "rejects stage 3");
    check(!mtp::MtpStageSpec::make(0u, bad, &err, 4u, 4u), "rejects rank == tp");
    check(!mtp::MtpStageSpec::make(0u, bad, &err, 0u, 0u), "rejects tp == 0");
}

void test_hidden_tap_spec() {
    mtp::HiddenTapSpec tap{};
    std::string        err;
    check(tap.validate(40u, &err), "default HiddenTapSpec valid: " + err);
    check(tap.bytes_per_layer_row() == 10240ull, "bytes_per_layer_row == 5120 * 2");
    check(tap.bytes_per_concat_row() == 30720ull, "bytes_per_concat_row == 15360 * 2");
    check(tap.tap_buffer_bytes(6u) == 184320ull, "tap_buffer_bytes(6) == 6 * 30720");
    check(!tap.is_tap_layer(36u) && tap.tap_slot_index(36u) == -1, "layer 36 is not a tap layer");
    check(tap.is_tap_layer(37u) && tap.tap_slot_index(37u) == 0 && tap.concat_col_offset(37u) == 0u, "layer 37 offset 0");
    check(tap.is_tap_layer(38u) && tap.tap_slot_index(38u) == 1 && tap.concat_col_offset(38u) == 5120u,
          "layer 38 offset 5120");
    check(tap.is_tap_layer(39u) && tap.tap_slot_index(39u) == 2 && tap.concat_col_offset(39u) == 10240u,
          "layer 39 offset 10240");

    mtp::HiddenTapSpec bad = tap;
    bad.target_layer_ids   = {37u, 39u, 38u};
    check(!bad.validate(40u, &err), "rejects unsorted target_layer_ids");
    bad                  = tap;
    bad.target_layer_ids = {37u, 38u, 40u};
    check(!bad.validate(40u, &err), "rejects out-of-range target layer");
    bad       = tap;
    bad.dtype = DT::F32;
    check(!bad.validate(40u, &err), "rejects non-BF16 tap dtype");
}

void test_draft_attn_mask() {
    constexpr uint32_t kWindow = 128u;
    constexpr uint32_t kRing   = 160u;
    const uint32_t     kCommittedCases[] = {0u, 10u, 128u, 158u, 160u, 2048u};
    const uint32_t     kDepthCases[]     = {1u, 3u, 5u};

    for (uint32_t committed : kCommittedCases) {
        for (uint32_t depth : kDepthCases) {
            const mtp::DraftAttnMask m = mtp::build_draft_attn_mask(committed, depth, kWindow, kRing);
            const std::string tag      = "mask(c=" + std::to_string(committed) + ", d=" + std::to_string(depth) + ")";
            const uint32_t    win_len  = committed < kWindow ? committed : kWindow;
            const uint32_t    win_beg  = committed - win_len;

            check(m.valid, tag + " valid: " + m.error);
            check(m.queries == depth && m.keys == kRing, tag + " shape");
            check(m.window_len == win_len, tag + " window_len");
            check(m.total_active_keys == win_len + depth, tag + " total_active_keys");
            check(m.allow.size() == static_cast<size_t>(depth) * kRing, tag + " allow buffer size");
            check(m.draft_ring_rows.size() == depth, tag + " draft_ring_rows size");
            check(m.active_ring_rows.size() == win_len + depth, tag + " active_ring_rows size");

            std::set<uint32_t>    expected_set;
            std::vector<uint32_t> expected_active;
            std::vector<uint32_t> expected_draft;
            for (uint32_t i = 0u; i < win_len; ++i) {
                const uint32_t r = (win_beg + i) % kRing;
                expected_set.insert(r);
                expected_active.push_back(r);
            }
            for (uint32_t d = 0u; d < depth; ++d) {
                const uint32_t r = (committed + d) % kRing;
                expected_set.insert(r);
                expected_active.push_back(r);
                expected_draft.push_back(r);
            }
            check(expected_set.size() == win_len + depth, tag + " window and draft rows disjoint");
            check(m.active_ring_rows == expected_active, tag + " active_ring_rows logical order");
            check(m.draft_ring_rows == expected_draft, tag + " draft_ring_rows");

            bool exact_bits = true;
            for (uint32_t q = 0u; q < depth && exact_bits; ++q) {
                for (uint32_t k = 0u; k < kRing; ++k) {
                    const bool want = expected_set.count(k) > 0u;
                    if (m.at(q, k) != want) {
                        exact_bits = false;
                        break;
                    }
                }
            }
            check(exact_bits, tag + " bidirectional bit pattern exact");
        }
    }

    // Invalid mask inputs.
    check(!mtp::build_draft_attn_mask(10u, 0u, kWindow, kRing).valid, "rejects draft_depth == 0");
    check(!mtp::build_draft_attn_mask(10u, 5u, kWindow, 132u).valid, "rejects ring_size < window + draft_depth");
    check(!mtp::build_draft_attn_mask(10u, 5u, kWindow, 0u).valid, "rejects ring_size == 0");
}

void test_kv_rollback_plan() {
    mtp::HiddenTapSpec tap{};

    // 0/5 accepted at committed=10 (no wrap).
    {
        const mtp::KvRollbackPlan p = tap.kv_rollback_plan(10u, 0u, 5u);
        check(p.valid && p.stages.size() == 3u, "rollback 0/5 valid across 3 stages");
        check(p.new_committed_len == 10u && p.truncated_count == 5u, "rollback 0/5 lengths");
        const std::vector<uint32_t> want_trunc{10u, 11u, 12u, 13u, 14u};
        for (uint32_t s = 0u; s < 3u; ++s) {
            const auto& st = p.stages[s];
            check(st.stage == s && st.write_ring_row == 10u && st.retained_window_len == 10u &&
                      st.window_start_ring_row == 0u && !st.wrapped && st.truncated_ring_rows == want_trunc,
                  "rollback 0/5 stage " + std::to_string(s));
        }
    }

    // 2/5 accepted at committed=10 (no wrap).
    {
        const mtp::KvRollbackPlan p = tap.kv_rollback_plan(10u, 2u, 5u);
        check(p.valid && p.new_committed_len == 12u && p.truncated_count == 3u, "rollback 2/5 lengths");
        const std::vector<uint32_t> want_trunc{12u, 13u, 14u};
        check(p.stages[0].write_ring_row == 12u && p.stages[0].truncated_ring_rows == want_trunc,
              "rollback 2/5 ring rows");
    }

    // 5/5 accepted at committed=10 (no truncation).
    {
        const mtp::KvRollbackPlan p = tap.kv_rollback_plan(10u, 5u, 5u);
        check(p.valid && p.new_committed_len == 15u && p.truncated_count == 0u, "rollback 5/5 lengths");
        check(p.stages[0].write_ring_row == 15u && p.stages[0].truncated_ring_rows.empty(), "rollback 5/5 empty trunc");
    }

    // Wrap-around case: committed=158, accepted=2/5, ring=160 -> write_ring_row=0, trunc={0,1,2}.
    {
        const mtp::KvRollbackPlan p = tap.kv_rollback_plan(158u, 2u, 5u);
        check(p.valid && p.new_committed_len == 160u && p.truncated_count == 3u, "rollback wrap 2/5 lengths");
        const std::vector<uint32_t> want_trunc{0u, 1u, 2u};
        check(p.stages[2].write_ring_row == 0u && p.stages[2].window_start_pos == 32u &&
                  p.stages[2].window_start_ring_row == 32u && p.stages[2].retained_window_len == 128u &&
                  p.stages[2].truncated_ring_rows == want_trunc,
              "rollback wrap 2/5 stage 2");
    }

    // Wrap-around case: committed=158, accepted=0/5, ring=160 -> trunc={158,159,0,1,2}.
    {
        const mtp::KvRollbackPlan   p = tap.kv_rollback_plan(158u, 0u, 5u);
        const std::vector<uint32_t> want_trunc{158u, 159u, 0u, 1u, 2u};
        check(p.valid && p.stages[1].write_ring_row == 158u && p.stages[1].truncated_ring_rows == want_trunc,
              "rollback wrap 0/5 trunc crosses ring boundary");
    }

    // Large committed length with active wrap inside retained window: committed=190, accepted=5/5 -> [67, 195),
    // ring start = 67, 67 + 128 = 195 > 160 -> wrapped == true.
    {
        const mtp::KvRollbackPlan p = tap.kv_rollback_plan(190u, 5u, 5u);
        check(p.valid && p.stages[0].write_ring_row == 35u && p.stages[0].window_start_ring_row == 67u &&
                  p.stages[0].wrapped,
              "rollback wrapped window flag");
    }

    // Invalid rollback inputs.
    check(!tap.kv_rollback_plan(10u, 6u, 5u).valid, "rejects accepted > draft_depth");
    check(!mtp::compute_kv_rollback_plan(10u, 0u, 5u, 128u, 130u, 3u).valid, "rejects small ring_size");
    check(!mtp::compute_kv_rollback_plan(10u, 0u, 5u, 128u, 160u, 0u).valid, "rejects zero stages");
}

void test_memory_footprint_and_plan() {
    std::string       err;
    mtp::MtpGraphPlan bad{};
    check(!mtp::MtpGraphPlan::build(0u, bad, &err), "rejects max_slots == 0");
    check(!mtp::MtpGraphPlan::build(25u, bad, &err), "rejects max_slots == 25");

    const uint32_t kSlotCases[] = {1u, 8u, 24u};
    for (uint32_t slots : kSlotCases) {
        mtp::MtpGraphPlan plan{};
        check(mtp::MtpGraphPlan::build(slots, plan, &err),
              "MtpGraphPlan::build(slots=" + std::to_string(slots) + "): " + err);
        const uint64_t want_stage = static_cast<uint64_t>(slots) * 160ull * 512ull * 2ull;
        const uint64_t want_total = want_stage * 3ull;
        check(plan.kv_rings.size() == 3u, "3 KV ring layouts");
        check(plan.total_kv_ring_bytes == want_total,
              "total_kv_ring_bytes for slots=" + std::to_string(slots) + " == " + std::to_string(want_total));
        check(plan.total_kv_ring_bytes < kOneGiB, "KV rings << 1 GiB");
        for (uint32_t s = 0u; s < 3u; ++s) {
            const auto& r = plan.kv_rings[s];
            check(r.stage == s && r.max_slots == slots && r.ring_rows == 160u && r.kv_row_elems == 512u &&
                      r.elem_bytes == 2u && r.bytes_per_row == 1024ull && r.bytes_per_slot == 163840ull &&
                      r.total_stage_bytes == want_stage && r.stage_offset_bytes == want_stage * s &&
                      (r.stage_offset_bytes % 256ull) == 0ull,
                  "stage " + std::to_string(s) + " KV ring layout aligned");
        }
        const mtp::MtpMemoryFootprint fp = plan.memory_footprint();
        check(fp.total_kv_ring_bytes == want_total && fp.kv_bytes_per_slot_all == 491520ull &&
                  fp.total_bytes < kOneGiB,
              "memory_footprint consistent and << 1 GiB");
    }

    // Synthetic inventory validation & refusal checks.
    mtp::MtpGraphPlan plan{};
    check(mtp::MtpGraphPlan::build(24u, plan, &err), "build plan for inventory test");
    check(plan.expected_tensor_count(Mode::OwnRankOnly) == 670u, "expected OwnRankOnly == 670");
    check(plan.expected_tensor_count(Mode::WithPeerPieces) == 724u, "expected WithPeerPieces == 670 + 3*6*3 = 724");
    check(plan.expected_tensor_count(Mode::MergedCardMap) == 742u, "expected MergedCardMap == 670 + 3*6*4 = 742");

    mtp::TensorInventory inv;
    for (const mtp::MtpTensorSpec& t : plan.required_tensors(Mode::MergedCardMap)) {
        inv.emplace(t.name, mtp::MtpTensorMeta{t.dtype, t.shape});
    }
    check(plan.validate_inventory(inv, Mode::OwnRankOnly).ok, "synthetic OwnRankOnly passes");
    check(plan.validate_inventory(inv, Mode::WithPeerPieces).ok, "synthetic WithPeerPieces passes");
    check(plan.validate_inventory(inv, Mode::MergedCardMap).ok, "synthetic MergedCardMap passes");

    // Remove one peer shared piece -> OwnRankOnly still passes, WithPeerPieces fails.
    inv.erase("mtp.1.ffn.shared_experts.w2.weight@r3");
    check(plan.validate_inventory(inv, Mode::OwnRankOnly).ok, "missing peer piece does not break OwnRankOnly");
    const mtp::MtpValidationReport miss_rep = plan.validate_inventory(inv, Mode::WithPeerPieces);
    check(!miss_rep.ok && miss_rep.missing.size() == 1u &&
              miss_rep.missing[0] == "mtp.1.ffn.shared_experts.w2.weight@r3",
          "WithPeerPieces reports missing peer shared piece");

    // Restore and corrupt a tensor shape + dtype.
    inv.emplace("mtp.1.ffn.shared_experts.w2.weight@r3", mtp::MtpTensorMeta{DT::F8_E4M3, {5120, 576}});
    inv["mtp.0.main_proj.weight"].shape = {5120, 10240};
    inv["mtp.2.norm.weight"].dtype      = DT::F32;
    const mtp::MtpValidationReport bad_rep = plan.validate_inventory(inv, Mode::MergedCardMap);
    check(!bad_rep.ok && bad_rep.missing.empty() && bad_rep.mismatched.size() == 2u,
          "MergedCardMap reports exact 2 mismatches");
}

void test_real_rank0_bnzw_toc() {
    const std::filesystem::path rank0 = std::filesystem::path(kPackDir) / "rank0.bnzw";
    if (!std::filesystem::exists(rank0)) {
        std::printf("SKIP: real pack not found at %s\n", rank0.c_str());
        return;
    }

    ge::BnzwLoader loader;
    std::string    err;
    check(loader.open(rank0.string(), true, &err), "open rank0.bnzw TOC: " + err);
    if (!loader.is_open()) return;

    mtp::MtpGraphPlan plan{};
    check(mtp::MtpGraphPlan::build(24u, plan, &err, 4u, 0u), "build TP4 rank 0 plan");

    const mtp::TensorInventory own_inv = mtp::inventory_from_manifest(loader.manifest(), "mtp.");
    check(own_inv.size() == 670u, "rank0.bnzw contains exactly 670 mtp.* tensors (got " +
                                      std::to_string(own_inv.size()) + ")");
    const mtp::MtpValidationReport own_rep = plan.validate_inventory(own_inv, Mode::OwnRankOnly);
    check(own_rep.ok && own_rep.matched_count == 670u, "rank0.bnzw matches all 670 mtp.* specs: " + own_rep.error);

    // If sibling rank1..3.bnzw shards are present, also validate the full 670 + 3*6*3 peer shared-expert set.
    mtp::TensorInventory merged_inv = own_inv;
    for (const auto& [name, meta] : own_inv) {
        if (name.find(".ffn.shared_experts.") != std::string::npos) {
            merged_inv.emplace(banz::dsv41::piece_name(name, 0u), meta);
        }
    }
    bool all_peers_present = true;
    for (uint32_t r = 1u; r < 4u; ++r) {
        const std::filesystem::path rp = std::filesystem::path(kPackDir) / ("rank" + std::to_string(r) + ".bnzw");
        if (!std::filesystem::exists(rp)) {
            all_peers_present = false;
            break;
        }
        ge::BnzwLoader peer;
        check(peer.open(rp.string(), true, &err), "open rank" + std::to_string(r) + ".bnzw TOC: " + err);
        if (!peer.is_open()) {
            all_peers_present = false;
            break;
        }
        for (const ge::BnzwTensorEntry& e : peer.manifest().tensors) {
            if (e.name.rfind("mtp.", 0u) == 0u && e.name.find(".ffn.shared_experts.") != std::string::npos) {
                merged_inv.emplace(banz::dsv41::piece_name(e.name, r), mtp::MtpTensorMeta{e.dtype, e.shape});
            }
        }
    }
    if (all_peers_present) {
        check(merged_inv.size() == 742u, "merged rank0..3 mtp inventory has 742 entries");
        const mtp::MtpValidationReport peer_rep = plan.validate_inventory(merged_inv, Mode::WithPeerPieces);
        check(peer_rep.ok && peer_rep.matched_count == 724u,
              "real rank0..3 matches all 724 WithPeerPieces specs: " + peer_rep.error);
        const mtp::MtpValidationReport full_rep = plan.validate_inventory(merged_inv, Mode::MergedCardMap);
        check(full_rep.ok && full_rep.matched_count == 742u,
              "real rank0..3 matches all 742 MergedCardMap specs: " + full_rep.error);
    }
}

} // namespace

int main() {
    test_stage_specs();
    test_hidden_tap_spec();
    test_draft_attn_mask();
    test_kv_rollback_plan();
    test_memory_footprint_and_plan();
    test_real_rank0_bnzw_toc();
    std::printf("test_dsv41_mtp_graph: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
