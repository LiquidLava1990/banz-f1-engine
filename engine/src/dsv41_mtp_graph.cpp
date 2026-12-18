// Standalone 3-stage DSpark / MTP (nextn=5) draft graph contract and hidden-state tap implementation.

#include "banz/dsv41_mtp_graph.hpp"

#include "banz/dsv41_upload.hpp"

#include <algorithm>
#include <limits>
#include <sstream>
#include <utility>

namespace banz::dsv41::mtp {
namespace {

using DT = ge::BnzwDType;

constexpr uint64_t kKvArenaAlign = 256ull;
constexpr int64_t  kHcScaleCount = 3;

bool fail(std::string* err, const std::string& msg) {
    if (err != nullptr) *err = "dsv41 mtp graph: " + msg;
    return false;
}

uint64_t align_up(uint64_t value, uint64_t align) noexcept {
    if (align == 0ull) return value;
    const uint64_t rem = value % align;
    return rem == 0ull ? value : value + (align - rem);
}

bool starts_with(const std::string& s, const std::string& prefix) noexcept {
    return prefix.empty() || (s.size() >= prefix.size() && s.compare(0u, prefix.size(), prefix) == 0);
}

std::string format_shape(const std::vector<int64_t>& shape) {
    std::ostringstream oss;
    oss << '[';
    for (size_t i = 0u; i < shape.size(); ++i) {
        if (i > 0u) oss << ", ";
        oss << shape[i];
    }
    oss << ']';
    return oss.str();
}

bool validate_dims(const MtpModelDims& d, std::string* err) {
    if (d.num_stages == 0u) return fail(err, "num_stages must be > 0");
    if (d.tp == 0u) return fail(err, "tp must be > 0");
    if (d.rank >= d.tp) return fail(err, "rank must be < tp");
    if (d.n_routed_experts == 0u || d.n_routed_experts % d.tp != 0u) {
        return fail(err, "n_routed_experts must be a positive multiple of tp");
    }
    if (d.top_k == 0u || d.top_k > d.n_routed_experts) {
        return fail(err, "top_k must be in [1, n_routed_experts]");
    }
    if (d.block_size == 0u) return fail(err, "block_size must be > 0");
    if (d.sliding_window == 0u) return fail(err, "sliding_window must be > 0");
    if (d.ring_size < d.sliding_window + d.block_size) {
        return fail(err, "ring_size must be >= sliding_window + block_size");
    }
    if (d.scale_block == 0u) return fail(err, "scale_block must be > 0");
    if (d.hidden == 0u || d.hidden % d.scale_block != 0u || d.hidden % 2u != 0u) {
        return fail(err, "hidden must be positive and divisible by scale_block and 2");
    }
    if (d.tap_count == 0u) return fail(err, "tap_count must be > 0");
    if (d.markov_rank == 0u) return fail(err, "markov_rank must be > 0");
    if (d.vocab == 0u) return fail(err, "vocab must be > 0");
    if (d.hc_mult == 0u) return fail(err, "hc_mult must be > 0");
    if (d.num_heads == 0u || d.num_heads % d.tp != 0u) {
        return fail(err, "num_heads must be a positive multiple of tp");
    }
    if (d.num_kv_heads == 0u) return fail(err, "num_kv_heads must be > 0");
    if (d.head_dim == 0u) return fail(err, "head_dim must be > 0");
    const uint32_t local_heads = d.num_heads / d.tp;
    if ((local_heads * d.head_dim) % d.scale_block != 0u) {
        return fail(err, "local_heads * head_dim must be divisible by scale_block");
    }
    if (d.q_lora_rank == 0u || d.q_lora_rank % d.scale_block != 0u) {
        return fail(err, "q_lora_rank must be a positive multiple of scale_block");
    }
    if (d.kv_lora_rank == 0u || d.kv_lora_rank % d.scale_block != 0u) {
        return fail(err, "kv_lora_rank must be a positive multiple of scale_block");
    }
    if (d.o_groups == 0u || d.num_heads % d.o_groups != 0u) {
        return fail(err, "num_heads must be a positive multiple of o_groups");
    }
    const uint32_t o_lora_total = d.o_groups * d.o_lora_rank;
    if (o_lora_total == 0u || o_lora_total % d.tp != 0u || (o_lora_total / d.tp) % d.scale_block != 0u) {
        return fail(err, "o_groups * o_lora_rank must divide cleanly by tp and scale_block");
    }
    if (d.moe_intermediate == 0u || d.moe_intermediate % d.scale_block != 0u || d.moe_intermediate % 2u != 0u) {
        return fail(err, "moe_intermediate must be positive and divisible by scale_block and 2");
    }
    if (d.shared_inter == 0u || d.shared_inter % d.tp != 0u || (d.shared_inter / d.tp) % d.scale_block != 0u) {
        return fail(err, "shared_inter must divide cleanly by tp and scale_block");
    }
    return true;
}

void add_tensor(std::vector<MtpTensorSpec>& dst, std::string name, std::string slot_key, DT dt,
                std::vector<int64_t> shape, SlotUse use) {
    dst.push_back(MtpTensorSpec{std::move(name), std::move(slot_key), dt, std::move(shape), use});
}

void add_fp8_source(std::vector<MtpTensorSpec>& dst, const std::string& stem, int64_t rows, int64_t cols,
                    int64_t blk) {
    const std::string w = stem + ".weight";
    const std::string s = stem + ".scale";
    add_tensor(dst, s, s, DT::F8_E8M0, {rows / blk, cols / blk}, SlotUse::Source);
    add_tensor(dst, w, w, DT::F8_E4M3, {rows, cols}, SlotUse::Source);
}

void add_fp4_source(std::vector<MtpTensorSpec>& dst, const std::string& stem, int64_t rows, int64_t cols,
                    int64_t blk) {
    const std::string w = stem + ".weight";
    const std::string s = stem + ".scale";
    add_tensor(dst, s, s, DT::F8_E8M0, {rows, cols / blk}, SlotUse::Source);
    add_tensor(dst, w, w, DT::I8, {rows, cols / 2}, SlotUse::Source);
}

MtpMemoryFootprint build_memory_footprint(const MtpModelDims& dims, uint32_t max_slots) {
    MtpMemoryFootprint fp{};
    fp.max_slots  = max_slots;
    fp.num_stages = dims.num_stages;
    fp.ring_rows  = dims.ring_size;
    fp.stages.reserve(dims.num_stages);

    const uint32_t elem_bytes    = ge::bnzw_dtype_bytes(DT::BF16);
    const uint64_t bytes_per_row = static_cast<uint64_t>(dims.kv_lora_rank) * static_cast<uint64_t>(dims.num_kv_heads) *
                                   static_cast<uint64_t>(elem_bytes);
    const uint64_t bytes_per_slot    = static_cast<uint64_t>(dims.ring_size) * bytes_per_row;
    const uint64_t total_stage_bytes = static_cast<uint64_t>(max_slots) * bytes_per_slot;

    uint64_t offset = 0ull;
    for (uint32_t s = 0u; s < dims.num_stages; ++s) {
        offset = align_up(offset, kKvArenaAlign);
        MtpKvRingLayout layout{};
        layout.stage              = s;
        layout.max_slots          = max_slots;
        layout.ring_rows          = dims.ring_size;
        layout.kv_row_elems       = dims.kv_lora_rank * dims.num_kv_heads;
        layout.elem_bytes         = elem_bytes;
        layout.bytes_per_row      = bytes_per_row;
        layout.bytes_per_slot     = bytes_per_slot;
        layout.total_stage_bytes  = total_stage_bytes;
        layout.stage_offset_bytes = offset;
        fp.stages.push_back(layout);
        offset += total_stage_bytes;
    }

    fp.kv_bytes_per_slot_all = bytes_per_slot * static_cast<uint64_t>(dims.num_stages);
    fp.total_kv_ring_bytes   = align_up(offset, kKvArenaAlign);

    // Scratch buffer for tapped backbone hidden states: up to (block_size + 1) rows per slot (verify window).
    const uint64_t concat_hidden = static_cast<uint64_t>(dims.hidden) * static_cast<uint64_t>(dims.tap_count);
    const uint64_t tap_row_bytes = concat_hidden * static_cast<uint64_t>(elem_bytes);
    const uint64_t raw_tap_bytes =
        static_cast<uint64_t>(max_slots) * static_cast<uint64_t>(dims.block_size + 1u) * tap_row_bytes;
    fp.tap_scratch_bytes = align_up(raw_tap_bytes, kKvArenaAlign);
    fp.total_bytes       = fp.total_kv_ring_bytes + fp.tap_scratch_bytes;
    return fp;
}

} // namespace

TensorInventory inventory_from_manifest(const ge::BnzwManifest& manifest, const std::string& prefix) {
    TensorInventory inv;
    for (const ge::BnzwTensorEntry& e : manifest.tensors) {
        if (!starts_with(e.name, prefix)) continue;
        inv.emplace(e.name, MtpTensorMeta{e.dtype, e.shape});
    }
    return inv;
}

TensorInventory inventory_from_weight_map(const ge::BnzwWeightMap& weights, const std::string& prefix) {
    TensorInventory inv;
    for (const auto& [name, view] : weights.by_name) {
        if (!starts_with(name, prefix)) continue;
        inv.emplace(name, MtpTensorMeta{view.dtype, view.shape});
    }
    return inv;
}

bool MtpStageSpec::make(const MtpModelDims& dims, uint32_t stage, MtpStageSpec& out, std::string* err) {
    out = MtpStageSpec{};
    if (!validate_dims(dims, err)) return false;
    if (stage >= dims.num_stages) return fail(err, "stage must be < num_stages");

    out.stage            = stage;
    out.num_stages       = dims.num_stages;
    out.tp               = dims.tp;
    out.rank             = dims.rank;
    out.n_routed_experts = dims.n_routed_experts;
    out.top_k            = dims.top_k;
    out.local_experts    = dims.n_routed_experts / dims.tp;
    out.sliding_window   = dims.sliding_window;
    out.ring_size        = dims.ring_size;
    out.block_size       = dims.block_size;
    out.noise_token_id   = dims.noise_token_id;
    out.hidden           = dims.hidden;
    out.concat_hidden    = dims.hidden * dims.tap_count;
    out.markov_rank      = dims.markov_rank;
    out.vocab            = dims.vocab;
    out.hc_mult          = dims.hc_mult;
    out.local_heads      = dims.num_heads / dims.tp;
    out.head_dim         = dims.head_dim;
    out.q_lora_rank      = dims.q_lora_rank;
    out.kv_lora_rank     = dims.kv_lora_rank;
    out.o_lora_local     = (dims.o_groups * dims.o_lora_rank) / dims.tp;
    out.o_group_dim      = (dims.num_heads / dims.o_groups) * dims.head_dim;
    out.moe_intermediate = dims.moe_intermediate;
    out.shared_inter     = dims.shared_inter;
    out.shared_local     = dims.shared_inter / dims.tp;
    out.scale_block      = dims.scale_block;
    out.has_main_proj    = (stage == 0u);
    out.has_output_heads = (stage + 1u == dims.num_stages);

    const std::string pfx = "mtp." + std::to_string(stage) + ".";
    out.prefix            = pfx;
    out.shared_prefix     = pfx + "ffn.shared_experts.";

    out.local_expert_ids.reserve(out.local_experts);
    for (uint32_t l = 0u; l < out.local_experts; ++l) {
        out.local_expert_ids.push_back(dims.tp * l + dims.rank);
    }

    // Op sequence mirroring engine/src/layer_graph.cpp dsv41 window layer lowering.
    if (out.has_main_proj) {
        out.op_names.push_back("mtp_main_proj");
        out.op_names.push_back("mtp_main_norm");
    }
    const char* const kCommonOps[] = {
        "mhc_pre_attn_collapse",
        "mla_qkv_a_proj",
        "mla_q_norm",
        "mla_kv_norm",
        "mla_q_b_proj",
        "kv_win_write",
        "attn_causal_paged",
        "attn_o_a_proj",
        "attn_o_b_proj",
        "mhc_post_attn",
        "mhc_pre_ffn_collapse",
        "dsv4_moe_gate",
        "moe_route",
        "dsv4_moe_up",
        "moe_act",
        "dsv4_moe_down",
        "moe_combine",
        "dsv4_shared_up",
        "moe_shared_act",
        "dsv4_shared_down",
        "moe_combine_shared",
        "mhc_post_ffn",
    };
    for (const char* op : kCommonOps) out.op_names.emplace_back(op);
    if (out.has_output_heads) {
        out.op_names.push_back("mtp_final_norm");
        out.op_names.push_back("mtp_confidence_head");
        out.op_names.push_back("mtp_markov_head");
    }

    const int64_t H       = static_cast<int64_t>(out.hidden);
    const int64_t CH      = static_cast<int64_t>(out.concat_hidden);
    const int64_t QL      = static_cast<int64_t>(out.q_lora_rank);
    const int64_t KVL     = static_cast<int64_t>(out.kv_lora_rank);
    const int64_t LH      = static_cast<int64_t>(out.local_heads);
    const int64_t HD      = static_cast<int64_t>(out.head_dim);
    const int64_t OLL     = static_cast<int64_t>(out.o_lora_local);
    const int64_t OGD     = static_cast<int64_t>(out.o_group_dim);
    const int64_t E       = static_cast<int64_t>(out.n_routed_experts);
    const int64_t MI      = static_cast<int64_t>(out.moe_intermediate);
    const int64_t SL      = static_cast<int64_t>(out.shared_local);
    const int64_t HC      = static_cast<int64_t>(out.hc_mult);
    const int64_t MIXES   = (2 + HC) * HC;
    const int64_t STREAMS = HC * H;
    const int64_t BLK     = static_cast<int64_t>(out.scale_block);
    const int64_t MR      = static_cast<int64_t>(out.markov_rank);
    const int64_t V       = static_cast<int64_t>(out.vocab);

    out.tensors.reserve(36u + static_cast<size_t>(out.local_experts) * 6u);

    // Attention tensors (12).
    add_tensor(out.tensors, pfx + "attn.attn_sink", pfx + "attn_causal_paged|attn_sink", DT::F32, {LH}, SlotUse::Param);
    add_tensor(out.tensors, pfx + "attn.kv_norm.weight", pfx + "mla_kv_norm|weight", DT::BF16, {KVL}, SlotUse::Param);
    add_tensor(out.tensors, pfx + "attn.q_norm.weight", pfx + "mla_q_norm|weight", DT::BF16, {QL}, SlotUse::Param);
    add_fp8_source(out.tensors, pfx + "attn.wkv", KVL, H, BLK);
    add_tensor(out.tensors, pfx + "attn.wo_a.weight", pfx + "attn_o_a_proj", DT::BF16, {OLL, OGD}, SlotUse::GemmB);
    add_fp8_source(out.tensors, pfx + "attn.wo_b", H, OLL, BLK);
    add_fp8_source(out.tensors, pfx + "attn.wq_a", QL, H, BLK);
    add_fp8_source(out.tensors, pfx + "attn.wq_b", LH * HD, QL, BLK);
    add_tensor(out.tensors, pfx + "attn_norm.weight", pfx + "mhc_pre_attn_collapse|weight", DT::BF16, {H},
               SlotUse::Param);

    // Stage-0 backbone tap projection and norm (3).
    if (out.has_main_proj) {
        add_tensor(out.tensors, pfx + "main_norm.weight", pfx + "mtp_main_norm|weight", DT::BF16, {H}, SlotUse::Param);
        add_fp8_source(out.tensors, pfx + "main_proj", H, CH, BLK);
    }

    // FFN router gate (3).
    add_tensor(out.tensors, pfx + "ffn.gate.bias", pfx + "moe_route|bias", DT::F32, {E}, SlotUse::Param);
    add_tensor(out.tensors, pfx + "ffn.gate.bias_vl", pfx + "moe_route|bias_vl", DT::F32, {E}, SlotUse::Param);
    add_tensor(out.tensors, pfx + "ffn.gate.weight", pfx + "dsv4_moe_gate", DT::BF16, {E, H}, SlotUse::GemmB);

    // Shared expert base tensors (6).
    out.shared_base.reserve(kSharedExpertPieceCount);
    add_fp8_source(out.shared_base, out.shared_prefix + "w1", SL, H, BLK);
    add_fp8_source(out.shared_base, out.shared_prefix + "w2", H, SL, BLK);
    add_fp8_source(out.shared_base, out.shared_prefix + "w3", SL, H, BLK);
    for (const MtpTensorSpec& t : out.shared_base) out.tensors.push_back(t);

    // FFN norm + mHC weights (7).
    add_tensor(out.tensors, pfx + "ffn_norm.weight", pfx + "mhc_pre_ffn_collapse|weight", DT::BF16, {H},
               SlotUse::Param);
    for (const char* sub : {"attn", "ffn"}) {
        const std::string op = pfx + "mhc_pre_" + sub + "_collapse";
        const std::string hc = pfx + "hc_" + sub + "_";
        add_tensor(out.tensors, hc + "base", op + "|base", DT::F32, {MIXES}, SlotUse::Param);
        add_tensor(out.tensors, hc + "fn", op + "|fn", DT::F32, {MIXES, STREAMS}, SlotUse::Param);
        add_tensor(out.tensors, hc + "scale", op + "|scale", DT::F32, {kHcScaleCount}, SlotUse::Param);
    }

    // Final stage output norm, confidence head, and low-rank Markov head (4).
    if (out.has_output_heads) {
        add_tensor(out.tensors, pfx + "confidence_head.proj.weight", pfx + "mtp_confidence_head", DT::BF16, {1, H + MR},
                   SlotUse::GemmB);
        add_tensor(out.tensors, pfx + "markov_head.embed.weight", pfx + "mtp_markov_head|embed", DT::BF16, {V, MR},
                   SlotUse::Param);
        add_tensor(out.tensors, pfx + "markov_head.head.weight", pfx + "mtp_markov_head|head", DT::BF16, {V, MR},
                   SlotUse::Param);
        add_tensor(out.tensors, pfx + "norm.weight", pfx + "mtp_final_norm|weight", DT::BF16, {H}, SlotUse::Param);
    }

    // EP-local routed experts (local_experts * 6).
    for (uint32_t eid : out.local_expert_ids) {
        const std::string epfx = pfx + "ffn.experts." + std::to_string(eid) + ".";
        add_fp4_source(out.tensors, epfx + "w1", MI, H, BLK);
        add_fp4_source(out.tensors, epfx + "w2", H, MI, BLK);
        add_fp4_source(out.tensors, epfx + "w3", MI, H, BLK);
    }

    // Sort canonically by tensor name for deterministic iteration and diffing.
    std::sort(out.tensors.begin(), out.tensors.end(),
              [](const MtpTensorSpec& a, const MtpTensorSpec& b) { return a.name < b.name; });
    std::sort(out.shared_base.begin(), out.shared_base.end(),
              [](const MtpTensorSpec& a, const MtpTensorSpec& b) { return a.name < b.name; });

    return out.validate(err);
}

bool MtpStageSpec::make(uint32_t stage, MtpStageSpec& out, std::string* err, uint32_t tp, uint32_t rank) {
    MtpModelDims dims{};
    dims.tp   = tp;
    dims.rank = rank;
    return make(dims, stage, out, err);
}

bool MtpStageSpec::validate(std::string* err) const {
    if (stage >= num_stages) return fail(err, "stage >= num_stages");
    if (tp == 0u || rank >= tp) return fail(err, "invalid tp/rank");
    if (local_experts * tp != n_routed_experts) return fail(err, "local_experts * tp != n_routed_experts");
    if (local_expert_ids.size() != local_experts) return fail(err, "local_expert_ids size mismatch");
    if (shared_base.size() != kSharedExpertPieceCount) return fail(err, "shared_base must hold 6 tensors");
    const size_t expected = 29u + static_cast<size_t>(local_experts) * 6u + (has_main_proj ? 3u : 0u) +
                            (has_output_heads ? 4u : 0u);
    if (tensors.size() != expected) {
        return fail(err, "stage " + std::to_string(stage) + " tensor count mismatch: got " +
                             std::to_string(tensors.size()) + ", expected " + std::to_string(expected));
    }
    for (size_t i = 1u; i < tensors.size(); ++i) {
        if (tensors[i].name <= tensors[i - 1u].name) {
            return fail(err, "duplicate or unsorted tensor name: " + tensors[i].name);
        }
    }
    return true;
}

KvRollbackPlan compute_kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth,
                                        uint32_t sliding_window, uint32_t ring_size, uint32_t num_stages) {
    KvRollbackPlan plan{};
    plan.prior_committed = committed_len;
    plan.accepted        = accepted;
    plan.draft_depth     = draft_depth;
    plan.sliding_window  = sliding_window;
    plan.ring_size       = ring_size;

    if (num_stages == 0u) {
        plan.error = "dsv41 mtp graph: num_stages must be > 0";
        return plan;
    }
    if (ring_size == 0u) {
        plan.error = "dsv41 mtp graph: ring_size must be > 0";
        return plan;
    }
    if (accepted > draft_depth) {
        plan.error = "dsv41 mtp graph: accepted exceeds draft_depth";
        return plan;
    }
    if (static_cast<uint64_t>(ring_size) <
        static_cast<uint64_t>(sliding_window) + static_cast<uint64_t>(draft_depth)) {
        plan.error = "dsv41 mtp graph: ring_size must be >= sliding_window + draft_depth";
        return plan;
    }
    if (committed_len > std::numeric_limits<uint32_t>::max() - draft_depth) {
        plan.error = "dsv41 mtp graph: committed_len + draft_depth overflow";
        return plan;
    }

    const uint32_t prior_written = committed_len + draft_depth;
    const uint32_t new_committed = committed_len + accepted;
    const uint32_t truncated     = draft_depth - accepted;
    const uint32_t retained      = std::min(new_committed, sliding_window);
    const uint32_t win_start     = new_committed - retained;
    const uint32_t win_start_row = win_start % ring_size;
    const uint32_t write_row     = new_committed % ring_size;
    const bool     wrapped       = (retained > 0u) && (static_cast<uint64_t>(win_start_row) + retained > ring_size);

    std::vector<uint32_t> trunc_rows;
    trunc_rows.reserve(truncated);
    for (uint32_t i = 0u; i < truncated; ++i) {
        trunc_rows.push_back((new_committed + i) % ring_size);
    }

    plan.truncated_count   = truncated;
    plan.new_committed_len = new_committed;
    plan.stages.reserve(num_stages);
    for (uint32_t s = 0u; s < num_stages; ++s) {
        StageKvRollback st{};
        st.stage                 = s;
        st.prior_committed_len   = committed_len;
        st.prior_written_len     = prior_written;
        st.new_committed_len     = new_committed;
        st.retained_window_len   = retained;
        st.window_start_pos      = win_start;
        st.window_start_ring_row = win_start_row;
        st.write_ring_row        = write_row;
        st.truncated_count       = truncated;
        st.wrapped               = wrapped;
        st.truncated_ring_rows   = trunc_rows;
        plan.stages.push_back(std::move(st));
    }
    plan.valid = true;
    return plan;
}

uint64_t HiddenTapSpec::bytes_per_layer_row() const noexcept {
    return static_cast<uint64_t>(hidden_per_layer) * static_cast<uint64_t>(ge::bnzw_dtype_bytes(dtype));
}

uint64_t HiddenTapSpec::bytes_per_concat_row() const noexcept {
    return static_cast<uint64_t>(concat_hidden) * static_cast<uint64_t>(ge::bnzw_dtype_bytes(dtype));
}

uint64_t HiddenTapSpec::tap_buffer_bytes(uint32_t num_tokens) const noexcept {
    return static_cast<uint64_t>(num_tokens) * bytes_per_concat_row();
}

bool HiddenTapSpec::is_tap_layer(uint32_t layer_id) const noexcept {
    return tap_slot_index(layer_id) >= 0;
}

int32_t HiddenTapSpec::tap_slot_index(uint32_t layer_id) const noexcept {
    for (size_t i = 0u; i < target_layer_ids.size(); ++i) {
        if (target_layer_ids[i] == layer_id) return static_cast<int32_t>(i);
    }
    return -1;
}

uint32_t HiddenTapSpec::concat_col_offset(uint32_t layer_id) const noexcept {
    const int32_t idx = tap_slot_index(layer_id);
    return idx < 0 ? 0u : static_cast<uint32_t>(idx) * hidden_per_layer;
}

bool HiddenTapSpec::validate(uint32_t backbone_num_layers, std::string* err) const {
    if (dtype != DT::BF16) return fail(err, "hidden tap dtype must be BF16");
    if (hidden_per_layer == 0u) return fail(err, "hidden_per_layer must be > 0");
    if (concat_hidden != hidden_per_layer * static_cast<uint32_t>(target_layer_ids.size())) {
        return fail(err, "concat_hidden must equal hidden_per_layer * target_layer_ids.size()");
    }
    if (num_stages == 0u) return fail(err, "num_stages must be > 0");
    if (ring_size < sliding_window) return fail(err, "ring_size must be >= sliding_window");
    for (size_t i = 0u; i < target_layer_ids.size(); ++i) {
        if (target_layer_ids[i] >= backbone_num_layers) {
            return fail(err, "target layer id " + std::to_string(target_layer_ids[i]) + " out of backbone range");
        }
        if (i > 0u && target_layer_ids[i] <= target_layer_ids[i - 1u]) {
            return fail(err, "target_layer_ids must be strictly ascending");
        }
    }
    return true;
}

KvRollbackPlan HiddenTapSpec::kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth) const {
    return compute_kv_rollback_plan(committed_len, accepted, draft_depth, sliding_window, ring_size, num_stages);
}

DraftAttnMask build_draft_attn_mask(uint32_t committed_len, uint32_t draft_depth, uint32_t sliding_window,
                                    uint32_t ring_size) {
    DraftAttnMask mask{};
    mask.queries        = draft_depth;
    mask.keys           = ring_size;
    mask.committed_len  = committed_len;
    mask.sliding_window = sliding_window;

    if (draft_depth == 0u) {
        mask.error = "dsv41 mtp graph: draft_depth must be > 0";
        return mask;
    }
    if (ring_size == 0u) {
        mask.error = "dsv41 mtp graph: ring_size must be > 0";
        return mask;
    }
    if (static_cast<uint64_t>(ring_size) <
        static_cast<uint64_t>(sliding_window) + static_cast<uint64_t>(draft_depth)) {
        mask.error = "dsv41 mtp graph: ring_size must be >= sliding_window + draft_depth";
        return mask;
    }
    if (committed_len > std::numeric_limits<uint32_t>::max() - draft_depth) {
        mask.error = "dsv41 mtp graph: committed_len + draft_depth overflow";
        return mask;
    }

    const uint32_t win_len   = std::min(committed_len, sliding_window);
    const uint32_t win_start = committed_len - win_len;
    mask.window_len          = win_len;
    mask.total_active_keys   = win_len + draft_depth;
    mask.active_ring_rows.reserve(mask.total_active_keys);
    mask.draft_ring_rows.reserve(draft_depth);

    std::vector<uint8_t> row_bits(ring_size, 0u);
    for (uint32_t i = 0u; i < win_len; ++i) {
        const uint32_t r = (win_start + i) % ring_size;
        row_bits[r]      = 1u;
        mask.active_ring_rows.push_back(r);
    }
    for (uint32_t d = 0u; d < draft_depth; ++d) {
        const uint32_t r = (committed_len + d) % ring_size;
        row_bits[r]      = 1u;
        mask.active_ring_rows.push_back(r);
        mask.draft_ring_rows.push_back(r);
    }

    // Bidirectional draft block: every draft query attends to the same window + draft key set.
    mask.allow.resize(static_cast<size_t>(draft_depth) * static_cast<size_t>(ring_size), 0u);
    for (uint32_t q = 0u; q < draft_depth; ++q) {
        std::copy(row_bits.begin(), row_bits.end(),
                  mask.allow.begin() + static_cast<ptrdiff_t>(static_cast<size_t>(q) * ring_size));
    }
    mask.valid = true;
    return mask;
}

bool MtpGraphPlan::build(const MtpModelDims& dims, uint32_t max_slots, MtpGraphPlan& out, std::string* err) {
    out = MtpGraphPlan{};
    if (max_slots == 0u || max_slots > kDefaultMtpMaxSlots) {
        return fail(err, "max_slots must be in [1, " + std::to_string(kDefaultMtpMaxSlots) + "]");
    }
    if (!validate_dims(dims, err)) return false;

    out.tp              = dims.tp;
    out.rank            = dims.rank;
    out.max_slots       = max_slots;
    out.sliding_window  = dims.sliding_window;
    out.ring_size       = dims.ring_size;
    out.max_draft_depth = dims.block_size;
    out.dims            = dims;

    out.stages.reserve(dims.num_stages);
    for (uint32_t s = 0u; s < dims.num_stages; ++s) {
        MtpStageSpec st{};
        if (!MtpStageSpec::make(dims, s, st, err)) return false;
        out.stages.push_back(std::move(st));
    }

    out.tap                  = HiddenTapSpec{};
    out.tap.hidden_per_layer = dims.hidden;
    out.tap.concat_hidden    = dims.hidden * dims.tap_count;
    out.tap.num_stages       = dims.num_stages;
    out.tap.sliding_window   = dims.sliding_window;
    out.tap.ring_size        = dims.ring_size;
    out.tap.dtype            = DT::BF16;
    if (!out.tap.validate(kDefaultBackboneLayers, err)) return false;

    const MtpMemoryFootprint fp = build_memory_footprint(dims, max_slots);
    out.kv_rings                = fp.stages;
    out.total_kv_ring_bytes     = fp.total_kv_ring_bytes;
    out.tap_scratch_bytes       = fp.tap_scratch_bytes;
    return true;
}

bool MtpGraphPlan::build(uint32_t max_slots, MtpGraphPlan& out, std::string* err, uint32_t tp, uint32_t rank,
                         uint32_t sliding_window, uint32_t ring_size) {
    MtpModelDims dims{};
    dims.tp             = tp;
    dims.rank           = rank;
    dims.sliding_window = sliding_window;
    dims.ring_size      = ring_size;
    return build(dims, max_slots, out, err);
}

size_t MtpGraphPlan::expected_tensor_count(SharedExpertInventoryMode mode) const noexcept {
    size_t total = 0u;
    for (const MtpStageSpec& st : stages) total += st.tensors.size();
    const size_t shared_per_rank = stages.size() * static_cast<size_t>(kSharedExpertPieceCount);
    if (mode == SharedExpertInventoryMode::WithPeerPieces) {
        total += shared_per_rank * static_cast<size_t>(tp > 0u ? tp - 1u : 0u);
    } else if (mode == SharedExpertInventoryMode::MergedCardMap) {
        total += shared_per_rank * static_cast<size_t>(tp);
    }
    return total;
}

std::vector<MtpTensorSpec> MtpGraphPlan::required_tensors(SharedExpertInventoryMode mode) const {
    std::vector<MtpTensorSpec> req;
    req.reserve(expected_tensor_count(mode));
    for (const MtpStageSpec& st : stages) {
        req.insert(req.end(), st.tensors.begin(), st.tensors.end());
        if (mode == SharedExpertInventoryMode::OwnRankOnly) continue;
        for (uint32_t r = 0u; r < tp; ++r) {
            if (mode == SharedExpertInventoryMode::WithPeerPieces && r == rank) continue;
            for (const MtpTensorSpec& base : st.shared_base) {
                const std::string alias = piece_name(base.name, r);
                req.push_back(MtpTensorSpec{alias, alias, base.dtype, base.shape, SlotUse::Source});
            }
        }
    }
    return req;
}

MtpValidationReport MtpGraphPlan::validate_inventory(const TensorInventory& inv, SharedExpertInventoryMode mode) const {
    MtpValidationReport rep{};
    const std::vector<MtpTensorSpec> req = required_tensors(mode);
    rep.expected_count                   = req.size();
    for (const MtpTensorSpec& want : req) {
        const auto it = inv.find(want.name);
        if (it == inv.end()) {
            rep.missing.push_back(want.name);
            continue;
        }
        const MtpTensorMeta& got = it->second;
        if (got.dtype != want.dtype || got.shape != want.shape) {
            std::ostringstream oss;
            oss << want.name << ": expected " << ge::bnzw_dtype_name(want.dtype) << ' ' << format_shape(want.shape)
                << ", got " << ge::bnzw_dtype_name(got.dtype) << ' ' << format_shape(got.shape);
            rep.mismatched.push_back(oss.str());
            continue;
        }
        ++rep.matched_count;
    }
    rep.ok = rep.missing.empty() && rep.mismatched.empty();
    if (!rep.ok) {
        std::ostringstream oss;
        oss << "dsv41 mtp graph: inventory validation failed (" << rep.missing.size() << " missing, "
            << rep.mismatched.size() << " mismatched of " << rep.expected_count << ")";
        if (!rep.missing.empty()) oss << "; first missing: " << rep.missing.front();
        if (!rep.mismatched.empty()) oss << "; first mismatch: " << rep.mismatched.front();
        rep.error = oss.str();
    }
    return rep;
}

MtpValidationReport MtpGraphPlan::validate_weight_map(const ge::BnzwWeightMap& weights,
                                                      SharedExpertInventoryMode mode) const {
    return validate_inventory(inventory_from_weight_map(weights, "mtp."), mode);
}

DraftAttnMask MtpGraphPlan::build_draft_attn_mask(uint32_t committed_len, uint32_t draft_depth) const {
    return mtp::build_draft_attn_mask(committed_len, draft_depth, sliding_window, ring_size);
}

KvRollbackPlan MtpGraphPlan::kv_rollback_plan(uint32_t committed_len, uint32_t accepted, uint32_t draft_depth) const {
    return compute_kv_rollback_plan(committed_len, accepted, draft_depth, sliding_window, ring_size,
                                    dims.num_stages);
}

MtpMemoryFootprint MtpGraphPlan::memory_footprint() const {
    return build_memory_footprint(dims, max_slots);
}

MtpMemoryFootprint MtpGraphPlan::memory_footprint_for_slots(uint32_t slots) const {
    return build_memory_footprint(dims, slots);
}

} // namespace banz::dsv41::mtp
