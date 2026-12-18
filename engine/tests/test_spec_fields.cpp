// F-2 spec fields (docs/plans/dsv41-tp4.md): every key is read, lowered into the compiled layer, or refused by its
// name. Item 1: the grouped low-rank attention output (o_groups, o_lora_rank, o_act_quant). Item 2: the attention
// sink (attn_sink). Item 3: the latent KV row (latent_kv, kv_act_quant). Item 4: the inverse RoPE of the output
// (rope.output_inverse). Item 5: rope per layer class (rope.sparse_layers, YaRN). Takes the models folder.
#include "banz/layer_graph.hpp"
#include "banz/mme_cache.hpp"
#include "banz/step_executor.hpp"
#include "spec_text_util.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <string>
#include <variant>
#include <vector>

namespace {

using namespace spec_text;

const char* const kFakeQuant  = "fp8_fake_quant_b32_bf16";
const char* const kRopeTail   = "rope_tail_bf16";
const char* const kDecode     = "mla_dsa_attn_decode_bf16";
const char* const kDecodeSink = "mla_dsa_attn_decode_sink_bf16";
const char* const kAttention  = "\"attention\": {";
const char* const kRope       = "\"rope\": {";
const std::string kQuant      = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 32, \"scale_fmt\": \"ue8m0\"}";

std::string grouped_keys(uint32_t groups, uint32_t rank, const std::string& quant) {
    std::string out = "\"o_groups\": " + std::to_string(groups) + ", \"o_lora_rank\": " + std::to_string(rank) + ", ";
    if (!quant.empty()) out += "\"o_act_quant\": " + quant + ", ";
    return out;
}

struct Compiled {
    bool                          parsed = false;
    bool                          ok     = false;
    ge::ModelGraphSpec            spec{};
    ge::LayerGraph                graph{};
    ge::CompileVerificationReport rep{};
};

void compile_spec(const ge::ModelGraphSpec& spec, uint32_t tp, Compiled& c) {
    c.parsed = true;
    c.spec   = spec;
    c.ok     = ge::LayerGraph::compile(c.spec, ge::CompileOptions::for_cpu_dry_run(tp, 0u), c.graph, &c.rep);
}

void compile_into(const std::string& text, uint32_t tp, Compiled& c) {
    std::string        err;
    ge::ModelGraphSpec spec{};
    if (!ge::ModelGraphSpec::parse_json(text, spec, &err)) {
        std::printf("  parse failed: %s\n", err.c_str());
        return;
    }
    compile_spec(spec, tp, c);
}

const ge::OpMmeGemmPayload* gemm_with_role(const ge::LayerOpNode& op, const std::string& role) {
    const auto* mp = std::get_if<ge::OpMmeGemmPayload>(&op.payload);
    return (mp != nullptr && mp->role == role) ? mp : nullptr;
}

size_t count_role(const ge::LayerGraph& g, const std::string& role) {
    size_t n = 0u;
    for (const auto& lp : g.layers()) {
        for (const auto& op : lp.ops) n += (gemm_with_role(op, role) != nullptr) ? 1u : 0u;
    }
    return n;
}

// The MME dtype of the first GEMM with `role` (BF16 when there is none).
ge::MmeDType role_dtype(const ge::LayerGraph& g, const std::string& role) {
    for (const auto& lp : g.layers()) {
        for (const auto& op : lp.ops) {
            if (const auto* mp = gemm_with_role(op, role)) return mp->shape.dtype;
        }
    }
    return ge::MmeDType::BF16;
}

// Bytes per dense weight parameter the estimate charges: FP8_143 carries its block scales.
double dense_bytes_per_param(ge::MmeDType dt) {
    return dt == ge::MmeDType::FP8_143 ? 1.015625 : 2.0;
}

size_t attention_layer_count(const Compiled& c) {
    size_t n = 0u;
    for (const auto& lp : c.graph.layers()) n += c.spec.is_attention_layer(lp.logical_layer_id) ? 1u : 0u;
    return n;
}

uint32_t v_head_dim(const ge::AttentionSpec& a) {
    return a.v_head_dim > 0u ? a.v_head_dim : (a.qk_nope_head_dim + a.qk_rope_head_dim);
}

// Index of the first op of `lp` named `name` (-1 when there is none).
long op_index(const ge::LayerPlan& lp, const std::string& name) {
    for (size_t i = 0u; i < lp.ops.size(); ++i) {
        if (lp.ops[i].name == name) return static_cast<long>(i);
    }
    return -1;
}

bool strictly_increasing(const std::vector<long>& at) {
    for (size_t i = 0u; i < at.size(); ++i) {
        if (at[i] < 0 || (i > 0u && at[i] <= at[i - 1u])) return false;
    }
    return !at.empty();
}

// True when every named op of `lp` exists and they come in this order.
bool in_order(const ge::LayerPlan& lp, std::initializer_list<const char*> names) {
    std::vector<long> at;
    for (const char* name : names) at.push_back(op_index(lp, name));
    return strictly_increasing(at);
}

// Index of the attention op of `lp` (-1 when there is none).
long attention_index(const ge::LayerPlan& lp) {
    for (size_t i = 0u; i < lp.ops.size(); ++i) {
        if (std::holds_alternative<ge::OpAttentionPayload>(lp.ops[i].payload)) return static_cast<long>(i);
    }
    return -1;
}

// The payload of the op named `name` when it has type P (nullptr otherwise).
template <typename P>
const P* payload_named(const ge::LayerPlan* lp, const std::string& name) {
    const long i = lp != nullptr ? op_index(*lp, name) : -1;
    return i < 0 ? nullptr : std::get_if<P>(&lp->ops[static_cast<size_t>(i)].payload);
}

const ge::LayerPlan* layer_plan(const ge::LayerGraph& g, uint32_t layer) {
    for (const auto& lp : g.layers()) {
        if (lp.logical_layer_id == layer) return &lp;
    }
    return nullptr;
}

// model.py's steps on o right after the attention, each present one directly after the one before: inverse RoPE,
// FP8 block fake quant, wo_a, the fake quant of wo_a's output (wo_b's FP8 input on the 1214's BF16 GEMMs), wo_b.
bool output_steps_follow(const ge::LayerPlan& lp, long attn) {
    long last = attn;
    for (const char* name :
         {"attn_o_rope_inverse", "attn_o_act_quant", "attn_o_a_proj", "attn_oa_act_quant", "attn_o_b_proj"}) {
        const long i = op_index(lp, name);
        if (i < 0) continue;
        if (i != last + 1) return false;
        last = i;
    }
    return attn >= 0 && last > attn;
}

// The output path of the first attention layer, found by op name.
struct OutputPath {
    const ge::OpAttentionPayload* attn    = nullptr;
    const ge::OpRopePayload*      inverse = nullptr;
    const ge::OpActQuantPayload*  o_quant = nullptr;
    const ge::OpMmeGemmPayload*   wo_a    = nullptr;
    const ge::OpMmeGemmPayload*   wo_b    = nullptr;
    bool                          follows = false;  // output_steps_follow
};

OutputPath first_output_path(const ge::LayerGraph& g) {
    OutputPath p{};
    for (const auto& lp : g.layers()) {
        const long a = attention_index(lp);
        if (a < 0) continue;
        p.attn    = std::get_if<ge::OpAttentionPayload>(&lp.ops[static_cast<size_t>(a)].payload);
        p.inverse = payload_named<ge::OpRopePayload>(&lp, "attn_o_rope_inverse");
        p.o_quant = payload_named<ge::OpActQuantPayload>(&lp, "attn_o_act_quant");
        p.wo_a    = payload_named<ge::OpMmeGemmPayload>(&lp, "attn_o_a_proj");
        p.wo_b    = payload_named<ge::OpMmeGemmPayload>(&lp, "attn_o_b_proj");
        p.follows = output_steps_follow(lp, a);
        return p;
    }
    return p;
}

bool any_unread_key(const ge::ModelGraphSpec& spec, const std::string& prefix) {
    for (const auto& k : spec.unhandled_keys) {
        if (k.rfind(prefix, 0) == 0) return true;
    }
    return false;
}

bool chain_has(const ge::OpAttentionPayload* ap, const char* kernel) {
    return ap != nullptr && has(ap->kernels, kernel);
}

// The attention payload of one logical layer (nullptr when the layer has none).
const ge::OpAttentionPayload* attention_of_layer(const ge::LayerGraph& g, uint32_t layer) {
    for (const auto& lp : g.layers()) {
        if (lp.logical_layer_id != layer) continue;
        for (const auto& op : lp.ops) {
            if (const auto* ap = std::get_if<ge::OpAttentionPayload>(&op.payload)) return ap;
        }
    }
    return nullptr;
}

bool sink_flag(const ge::OpAttentionPayload* ap) { return ap != nullptr && ap->has_attn_sink; }

struct RopeView {
    double   theta      = -1.0;
    uint32_t rotary_dim = 0u;
    double   factor     = -1.0;
    uint32_t original   = 0u;
    double   beta_fast  = -1.0;
    double   beta_slow  = -1.0;
};

RopeView rope_of(const ge::OpAttentionPayload* ap) {
    if (ap == nullptr) return RopeView{};
    const ge::RopeTableKey& k = ap->rope_table;
    return RopeView{k.theta, k.rotary_dim, k.yarn.factor, k.yarn.original_seq_len, k.yarn.beta_fast,
                    k.yarn.beta_slow};
}

bool is_bf16_bgemm(const ge::MmeShapeKey& s, uint32_t k, uint32_t n, uint32_t batch) {
    return s.k == k && s.n == n && s.dtype == ge::MmeDType::BF16 && s.out_dtype == ge::MmeDType::BF16 &&
           s.trans_a == 0u && s.trans_b == 1u && s.batch == batch;
}

void check_grouped_path(const Compiled& c, uint32_t tp, const std::string& label) {
    const ge::AttentionSpec& a = c.spec.attention;
    const uint32_t groups_local = 8u / tp;
    const OutputPath p = first_output_path(c.graph);
    check(c.ok && c.rep.missing_kernels.empty(), label + ": compiles with no missing kernel");
    check(!any_unread_key(c.spec, "dimensions.attention.o_"),
          label + ": the parser reads o_groups, o_lora_rank and o_act_quant");
    check(ge::is_canonical_tpc_kernel(kFakeQuant) && !has(c.rep.pending_optional_kernels, kFakeQuant),
          label + ": the fake quant kernel is canonical (B9 source and binder), not pending");
    const uint32_t group_k = a.num_attention_heads / 8u * v_head_dim(a);
    check(p.o_quant != nullptr && p.o_quant->kernel_name == kFakeQuant && p.o_quant->block == 32u &&
              p.o_quant->width == group_k && p.o_quant->rows_per_token == groups_local && !chain_has(p.attn, kFakeQuant),
          label + ": the FP8 block fake quant of o is its own node (block 32 along each group's K, groups / TP rows)");
    check(p.follows, label + ": model.py order right after the attention: [inverse RoPE], fake quant, wo_a, wo_b");
    check(p.wo_a != nullptr && is_bf16_bgemm(p.wo_a->shape, a.num_attention_heads / 8u * v_head_dim(a), 1024u,
                                             groups_local),
          label + ": wo_a is a BF16 BGEMM, K heads / groups x v_head_dim, N rank, batch groups / TP");
    check(p.wo_b != nullptr && p.wo_b->shape.k == groups_local * 1024u && p.wo_b->shape.n == c.spec.hidden_size &&
              p.wo_b->shape.batch == 1u && p.wo_a->shape.m == p.wo_b->shape.m &&
              p.wo_b->shape.dtype == role_dtype(c.graph, "mla_qkv_a_proj"),
          label + ": wo_b is a row GEMM in the dense dtype, K groups / TP x rank, N hidden");
    check(count_role(c.graph, "attn_o_proj") == 0u &&
              count_role(c.graph, "attn_o_a_proj") == attention_layer_count(c) &&
              count_role(c.graph, "attn_o_b_proj") == attention_layer_count(c),
          label + ": every attention layer has the grouped pair and no o_proj");
}

void test_plain_output_unchanged(const std::string& base) {
    Compiled c{};
    compile_into(base, 4u, c);
    const OutputPath p = first_output_path(c.graph);
    check(c.ok, "plain MLA spec compiles at TP4");
    check(count_role(c.graph, "attn_o_proj") == attention_layer_count(c), "plain: one attn_o_proj per attention layer");
    check(count_role(c.graph, "attn_o_a_proj") == 0u && p.o_quant == nullptr && p.inverse == nullptr &&
              !chain_has(p.attn, kFakeQuant),
          "plain: no grouped output ops, no output passes");
}

void test_grouped_output_lowers(const std::string& base) {
    Compiled c{};
    compile_into(insert_after_brace(base, kAttention, grouped_keys(8u, 1024u, kQuant)), 4u, c);
    check_grouped_path(c, 4u, "grouped keys on the plain spec, TP4");
}

void expect_refused_in(const std::string& text, const char* anchor, const std::string& keys, const std::string& names) {
    Compiled c{};
    compile_into(insert_after_brace(text, anchor, keys), 4u, c);
    check(c.parsed && !c.ok && any_error_names(c.rep.errors, names), "refused by name: " + names);
}

void expect_refused(const std::string& base, const std::string& keys, const std::string& names) {
    expect_refused_in(base, kAttention, keys, names);
}

// The CPU step plan of rank 0 at `world` ranks for `rows` decode rows.
banz::StepExecTrace step_plan(const Compiled& c, uint32_t world, uint32_t rows) {
    ge::MmeDescriptorCache mme_cache;
    ge::TpcKernelRegistry  tpc_reg;
    ge::SramArena          sram(0x0000001000000000ULL);
    banz::StepExecConfig   cfg{};
    cfg.world_size = world;
    banz::StepExecutor exec(c.graph, mme_cache, tpc_reg, sram, cfg);
    banz::StepRequest  req{};
    req.decode_rows = rows;
    return exec.compile_step_plan(req);
}

// The first TPC record of `kernel` in the TP4 step plan (an empty record when there is none).
banz::OpDispatchRecord decode_record(const Compiled& c, const char* kernel) {
    const banz::StepExecTrace tr = step_plan(c, 4u, 1u);
    for (const auto& op : tr.ops) {
        if (op.tpc_kernel_name == kernel) return op;
    }
    return banz::OpDispatchRecord{};
}

void test_grouped_output_refusals(const std::string& base) {
    const std::string bad_dtype = "{\"dtype\": \"int8\", \"block_size\": 32, \"scale_fmt\": \"ue8m0\"}";
    const std::string bad_block = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 0, \"scale_fmt\": \"ue8m0\"}";
    const std::string bad_scale = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 32, \"scale_fmt\": \"e5m2\"}";
    expect_refused(base, grouped_keys(5u, 1024u, kQuant), "o_groups 5 must divide num_attention_heads");
    expect_refused(base, grouped_keys(2u, 1024u, kQuant), "o_groups 2 must be a multiple of TP 4");
    expect_refused(base, grouped_keys(8u, 1024u, bad_dtype), "o_act_quant.dtype \"int8\"");
    expect_refused(base, grouped_keys(8u, 1024u, bad_block), "o_act_quant.block_size 0");
    expect_refused(base, grouped_keys(8u, 1024u, bad_scale), "o_act_quant.scale_fmt \"e5m2\"");
    expect_refused(base, grouped_keys(8u, 1024u, "\"fp8\""), "o_act_quant.dtype \"(not an object)\"");
    expect_refused(base, "\"o_act_quant\": " + kQuant + ", ", "o_act_quant applies before the grouped wo_a");
    expect_refused(base, "\"o_groups\": 8, ", "o_groups 8 needs o_lora_rank");
}

// The fake quant kernel (fp8_fake_quant_b32_bf16) does block 32 with ue8m0 scales only; other values are refused.
void test_fake_quant_kernel_limits(const std::string& base) {
    const std::string block_64   = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 64, \"scale_fmt\": \"ue8m0\"}";
    const std::string scale_fp32 = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 32, \"scale_fmt\": \"fp32\"}";
    expect_refused(base, grouped_keys(8u, 1024u, block_64), "o_act_quant.block_size 64 has no kernel");
    expect_refused(base, grouped_keys(8u, 1024u, scale_fp32), "o_act_quant.scale_fmt \"fp32\" has no kernel");
}

// Item 2: attn_sink decodes with the sink variant of the decode kernel on every attention layer (model.py:640, :781).
void test_attn_sink_lowers(const std::string& base) {
    Compiled plain{};
    Compiled sink{};
    compile_into(base, 4u, plain);
    compile_into(insert_after_brace(base, kAttention, "\"attn_sink\": true, "), 4u, sink);
    const auto* p0 = attention_of_layer(plain.graph, plain.spec.layer_schedule.attention_layers.front());
    const auto* p1 = attention_of_layer(sink.graph, sink.spec.layer_schedule.attention_layers.front());
    check(plain.ok && chain_has(p0, kDecode) && !chain_has(p0, kDecodeSink) && !sink_flag(p0),
          "plain: the base decode kernel, no sink");
    check(sink.ok && chain_has(p1, kDecodeSink) && !chain_has(p1, kDecode) && sink_flag(p1),
          "attn_sink: the decode kernel is the sink variant");
    check(!any_unread_key(sink.spec, "dimensions.attention.attn_sink") && ge::is_canonical_tpc_kernel(kDecodeSink),
          "attn_sink is read and its kernel is canonical (B9 source and binder)");
}

// The sink variant is costed as the main attention: the same bytes and FLOPs as the base decode record.
void test_sink_decode_cost(const std::string& base) {
    Compiled plain{};
    Compiled sink{};
    compile_into(base, 4u, plain);
    compile_into(insert_after_brace(base, kAttention, "\"attn_sink\": true, "), 4u, sink);
    const banz::OpDispatchRecord r0 = decode_record(plain, kDecode);
    const banz::OpDispatchRecord r1 = decode_record(sink, kDecodeSink);
    std::printf("  decode record bytes %llu vs %llu, flops %.0f vs %.0f\n",
                static_cast<unsigned long long>(r0.est_hbm_bytes), static_cast<unsigned long long>(r1.est_hbm_bytes),
                r0.est_flops, r1.est_flops);
    check(r0.est_flops > 0.0 && r1.est_hbm_bytes == r0.est_hbm_bytes && r1.est_flops == r0.est_flops,
          "step plan: the sink decode carries the attention bytes and FLOPs of the base decode");
}

bool rope_matches(const RopeView& r, double theta, uint32_t original, double factor) {
    return r.theta == theta && r.rotary_dim == 64u && r.original == original && r.factor == factor;
}

// Item 5, F-1a: window layers 0 and 1 rotate with rope_theta 10000 and no YaRN, compressed layers 2 to 39 with
// compress_rope_theta 160000 and YaRN factor 16 over 65536, beta 32 and 1 (model.py:681-688, config rope_scaling).
void test_dsv41_1214_rope_by_layer(const std::string& models_dir) {
    Compiled c{};
    compile_into(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u, c);
    check(c.ok && !any_unread_key(c.spec, "dimensions.attention.rope"), "1214: the parser reads every rope key");
    for (uint32_t layer : {0u, 1u}) {
        check(rope_matches(rope_of(attention_of_layer(c.graph, layer)), 10000.0, 0u, 1.0),
              "1214 layer " + std::to_string(layer) + ": window layer, theta 10000, no YaRN");
    }
    for (uint32_t layer : {2u, 20u, 39u}) {
        const RopeView r = rope_of(attention_of_layer(c.graph, layer));
        check(rope_matches(r, 160000.0, 65536u, 16.0) && r.beta_fast == 32.0 && r.beta_slow == 1.0,
              "1214 layer " + std::to_string(layer) + ": compressed layer, theta 160000, YaRN 16 over 65536");
    }
}

// layer_schedule.kv_source_layers (e2 HANDOFF C3e3) and compress_ratios (C3e4): the 1214's four compressor owners
// and its 40 ratios parse (0 on the window layers 0 and 1, 2 on 2 to 19, 1 on 20 to 39); a source that is not a sparse
// attention layer, a source without a ratio of 1 to 8 and a ratio list of another length are refused by name.
void test_kv_source_layers(const std::string& models_dir) {
    Compiled c{};
    compile_into(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u, c);
    check(c.parsed && c.ok && c.spec.layer_schedule.kv_source_layers == std::vector<uint32_t>{2u, 8u, 14u, 20u} &&
              c.spec.is_kv_source_layer(8u) && !c.spec.is_kv_source_layer(3u),
          "1214 kv source layers 2, 8, 14 and 20");
    const ge::ModelGraphSpec& s = c.spec;
    check(s.layer_schedule.compress_ratios.size() == 40u && s.compress_ratio(0u) == 0u && s.compress_ratio(2u) == 2u &&
              s.compress_ratio(19u) == 2u && s.compress_ratio(20u) == 1u && s.compress_ratio(39u) == 1u &&
              s.compress_ratio(40u) == 0u,
          "1214 compress ratios: 0 on layers 0 and 1, 2 on 2 to 19, 1 on 20 to 39, 0 past the last layer");
    const std::string mimo = read_text(models_dir + "/mimo_v26_flash.json");  // no sparse attention layers
    expect_refused_in(mimo, "\"layer_schedule\": {", "\"kv_source_layers\": [3], ",
                      "layer 3 is not in layer_schedule.sparse_attention_layers");
    expect_refused_in(mimo, "\"layer_schedule\": {", "\"kv_source_layers\": [3], ",
                      "layer 3 needs a compress ratio of 1 to 8 (layer_schedule.compress_ratios), not 0");
    expect_refused_in(mimo, "\"layer_schedule\": {", "\"compress_ratios\": [1, 2], ",
                      "layer_schedule.compress_ratios: 2 ratios for");
}

// rope.sparse_layers values that build no valid table, or that no layer would use, are refused by key.
void test_sparse_rope_refusals(const std::string& models_dir) {
    const std::string yarn = "\"yarn\": {\"factor\": 16.0, \"original_seq_len\": 65536, \"beta_fast\": 32.0, ";
    const std::string mimo = read_text(models_dir + "/mimo_v26_flash.json");  // no sparse attention layers
    expect_refused_in(mimo, kRope, "\"sparse_layers\": {\"theta\": 160000.0}, ", "needs sparse attention layers");
    const std::string dsv41 = read_text(models_dir + "/deepseek_v4_1_flash_1214.json");
    expect_refused_in(dsv41, kRope, "\"sparse_layers\": 5, ", "rope.sparse_layers (and its yarn) must be objects");
    expect_refused_in(dsv41, kRope, "\"sparse_layers\": {" + yarn + "\"beta_slow\": 40.0}}, ",
                      "yarn.beta_fast 32 must be greater than beta_slow 40");
    expect_refused_in(dsv41, kRope,
                      "\"sparse_layers\": {\"yarn\": {\"factor\": 0.5, \"original_seq_len\": 65536}}, ",
                      "yarn.factor 0.5 must be >= 1");
}

// HBM: per attention layer the weight estimate trades the ungrouped o_proj for wo_b (dense dtype) plus wo_a (BF16).
void test_grouped_weight_estimate(const std::string& base) {
    Compiled plain{};
    Compiled grouped{};
    compile_into(base, 4u, plain);
    compile_into(insert_after_brace(base, kAttention, grouped_keys(8u, 1024u, kQuant)), 4u, grouped);
    const double heads = plain.spec.attention.num_attention_heads;
    const double v_hd  = v_head_dim(plain.spec.attention);
    const double H     = plain.spec.hidden_size;
    const double bpp   = dense_bytes_per_param(role_dtype(plain.graph, "attn_o_proj"));
    const double per_layer = (8.0 * 1024.0 * H * bpp + heads * v_hd * 1024.0 * 2.0 - heads * v_hd * H * bpp) / 4.0;
    const double n     = static_cast<double>(attention_layer_count(plain));
    const double delta = static_cast<double>(grouped.rep.hbm.weights_bytes) -
                         static_cast<double>(plain.rep.hbm.weights_bytes);
    std::printf("  weights delta %.0f B, expected %.0f B over %.0f attention layers\n", delta, n * per_layer, n);
    check(plain.ok && grouped.ok && std::fabs(delta - n * per_layer) <= 256.0 * n,
          "weight estimate moves by wo_a + wo_b - o_proj per attention layer");
}

// F-1a, output path: the repo 1214 spec lowers model.py's Attention output (fake quant of o, block-diagonal wo_a over
// 8 groups of rank 1024 in BF16, row-parallel wo_b to hidden 5120) at TP4 and TP8.
void test_dsv41_1214_output_path(const std::string& models_dir) {
    const std::string text = read_text(models_dir + "/deepseek_v4_1_flash_1214.json");
    for (uint32_t tp : {4u, 8u}) {
        Compiled c{};
        compile_into(text, tp, c);
        const std::string label = "1214 at TP" + std::to_string(tp);
        check_grouped_path(c, tp, label);
        const OutputPath p = first_output_path(c.graph);
        check(p.wo_a != nullptr && p.wo_a->shape.k == 4096u && c.spec.hidden_size == 5120u,
              label + ": model.py sizes (wo_a K 4096 per group, hidden 5120)");
    }
}

// Position of the first record of `layer` named `name`, or of an attention kernel record "<node>/<name>" (-1: none).
long record_index(const banz::StepExecTrace& tr, int32_t layer, const std::string& name) {
    const std::string tail = "/" + name;
    for (size_t i = 0u; i < tr.ops.size(); ++i) {
        const std::string& op_name = tr.ops[i].op_name;
        if (tr.ops[i].layer_idx != layer) continue;
        const bool kernel_record =
            op_name.size() > tail.size() && op_name.compare(op_name.size() - tail.size(), tail.size(), tail) == 0;
        if (op_name == name || kernel_record) return static_cast<long>(i);
    }
    return -1;
}

long all_reduce_after(const banz::StepExecTrace& tr, int32_t layer, long from) {
    for (size_t i = static_cast<size_t>(std::max(0L, from)); i < tr.ops.size(); ++i) {
        const auto& op = tr.ops[i];
        const bool is_ar =
            op.op_kind == banz::StepOpKind::ALLREDUCE_SHM || op.op_kind == banz::StepOpKind::ALLREDUCE_NIC;
        if (op.layer_idx == layer && is_ar) return static_cast<long>(i);
    }
    return -1;
}

// The step plan keeps model.py's order on rank 0 of TP4, layer 0: the KV row's RoPE and fake quant before wq_b, the
// q RoPE and the sink decode, then o's inverse RoPE and fake quant, wo_a, wo_b and the all-reduce.
void test_step_plan_attention_order(const std::string& models_dir) {
    Compiled c{};
    compile_into(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u, c);
    if (!c.ok || c.graph.layers().empty()) {
        check(false, "1214 compiles at TP4 for the step plan");
        return;
    }
    const auto    tr = step_plan(c, 4u, 1u);
    const int32_t L  = static_cast<int32_t>(c.graph.layers().front().logical_layer_id);
    std::vector<long> at;
    for (const char* name : {"mla_kv_rope", "mla_kv_act_quant", "mla_q_b_proj", "rope_tail_bf16", kDecodeSink,
                             "attn_o_rope_inverse", "attn_o_act_quant", "attn_o_a_proj", "attn_o_b_proj"}) {
        at.push_back(record_index(tr, L, name));
    }
    at.push_back(all_reduce_after(tr, L, at.back()));
    std::printf("  layer 0 positions:");
    for (long i : at) std::printf(" %ld", i);
    std::printf("\n");
    check(tr.ok && strictly_increasing(at), "step plan order: KV RoPE, KV fake quant, wq_b, q RoPE, sink decode, "
                                            "inverse RoPE, o fake quant, wo_a, wo_b, all-reduce");
    const auto kernel_at = [&](size_t k) {
        return at[k] < 0 ? std::string() : tr.ops[static_cast<size_t>(at[k])].tpc_kernel_name;
    };
    check(kernel_at(0u) == kRopeTail && kernel_at(1u) == kFakeQuant && kernel_at(5u) == kRopeTail &&
              kernel_at(6u) == kFakeQuant,
          "step plan: the RoPE and fake quant records launch rope_tail_bf16 and fp8_fake_quant_b32_bf16");
    check(at[7] >= 0 && tr.ops[static_cast<size_t>(at[7])].mme_shape.batch == 2u,
          "step plan keeps the wo_a batch of 2 groups per rank");
}

uint32_t norm_width(const ge::LayerPlan* lp, const char* name) {
    const auto* np = payload_named<ge::OpNormPayload>(lp, name);
    return np != nullptr ? np->hidden_size : 0u;
}

// Item 3, F-1a: the repo 1214 spec lowers model.py's latent KV at TP4 (Attention :641-645, _window_kv :704-708): wq_a
// and wkv as one GEMM of N q_lora + head_dim, q_norm and kv_norm as their own norms, the KV row's RoPE and FP8 block
// fake quant before the cache write, and one 512-value row per token as K and V (no kv_b).
void test_dsv41_1214_latent_kv(const std::string& models_dir) {
    Compiled c{};
    compile_into(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u, c);
    const ge::LayerPlan* lp = layer_plan(c.graph, 0u);
    check(c.ok && !any_unread_key(c.spec, "dimensions.attention.latent_kv") &&
              !any_unread_key(c.spec, "dimensions.attention.kv_act_quant"),
          "1214: latent_kv and kv_act_quant are read");
    const auto* qkv = payload_named<ge::OpMmeGemmPayload>(lp, "mla_qkv_a_proj");
    check(qkv != nullptr && qkv->shape.k == 5120u && qkv->shape.n == 1280u + 512u,
          "1214 layer 0: wq_a and wkv are one GEMM, K 5120, N 1280 + 512");
    check(lp != nullptr && norm_width(lp, "mla_q_norm") == 1280u && norm_width(lp, "mla_kv_norm") == 512u &&
              op_index(*lp, "mla_latent_norm") < 0,
          "1214 layer 0: q_norm over 1280 and kv_norm over 512, no joint latent norm");
    const auto* rope = payload_named<ge::OpRopePayload>(lp, "mla_kv_rope");
    check(rope != nullptr && rope->kernel_name == kRopeTail && rope->heads_local == 1u && rope->head_dim == 512u &&
              rope->rope_dim == 64u && !rope->inverse && rope->table.theta == 10000.0 &&
              rope->table.yarn.original_seq_len == 0u,
          "1214 layer 0: RoPE of the KV row (1 row of 512, last 64, forward, the window table)");
    const auto* quant = payload_named<ge::OpActQuantPayload>(lp, "mla_kv_act_quant");
    check(quant != nullptr && quant->kernel_name == kFakeQuant && quant->width == 512u &&
              quant->rows_per_token == 1u && quant->block == 32u,
          "1214 layer 0: FP8 block 32 fake quant of the KV row");
    const auto* ap = attention_of_layer(c.graph, 0u);
    check(ap != nullptr && ap->latent_kv && ap->kv_row_elems == 512u && ap->head_dim == 512u,
          "1214 layer 0: the attention reads one 512-value row per token as K and V");
    check(lp != nullptr &&
              in_order(*lp, {"mla_qkv_a_proj", "mla_q_norm", "mla_kv_norm", "mla_kv_rope", "mla_kv_act_quant",
                             "mla_q_b_proj"}) &&
              op_index(*lp, "mla_q_b_proj") < attention_index(*lp),
          "1214 layer 0: wq_a+wkv, q_norm, kv_norm, KV RoPE, KV fake quant, wq_b, then the attention");
}

// The 1214 spec read as classic MLA: the same dims with latent_kv, kv_act_quant and rope.output_inverse off.
ge::ModelGraphSpec classic_mla(const ge::ModelGraphSpec& latent) {
    ge::ModelGraphSpec s            = latent;
    s.attention.latent_kv           = false;
    s.attention.kv_act_quant        = ge::ActQuantSpec{};
    s.attention.rope.output_inverse = false;
    return s;
}

// Costs: latent_kv has no kv_b and no separate rope columns in wkv, so per attention layer the weights shrink by
// H x rope (replicated) plus kv_lora x heads x (q head + v head) / TP (kv_b), in the dense dtype; K = V is one row
// of 512 values where classic MLA keeps kv_lora + rope = 576, so the KV budget and the decode's KV bytes scale 512/576.
void test_latent_kv_costs(const std::string& models_dir) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    const bool parsed = ge::ModelGraphSpec::parse_json(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), spec,
                                                       &err);
    Compiled latent{};
    Compiled classic{};
    compile_spec(spec, 4u, latent);
    compile_spec(classic_mla(spec), 4u, classic);
    const ge::AttentionSpec& a = spec.attention;
    // The 1214 keeps its dense weights FP8 in HBM; its GEMMs run BF16 on the FP8 grid (D1), so not the GEMM dtype.
    const double bpp   = dense_bytes_per_param(ge::MmeDType::FP8_143);
    const double qk_hd = static_cast<double>(a.qk_nope_head_dim + a.qk_rope_head_dim);
    const double kv_b  = static_cast<double>(a.kv_lora_rank) * a.num_attention_heads * (qk_hd + v_head_dim(a)) / 4.0;
    const double per_layer = (static_cast<double>(spec.hidden_size) * a.qk_rope_head_dim + kv_b) * bpp;
    const double n     = static_cast<double>(attention_layer_count(latent));
    const double delta = static_cast<double>(classic.rep.hbm.weights_bytes) -
                         static_cast<double>(latent.rep.hbm.weights_bytes);
    std::printf("  weights delta %.0f B, expected %.0f B over %.0f attention layers\n", delta, n * per_layer, n);
    check(parsed && latent.ok && classic.ok && std::fabs(delta - n * per_layer) <= 256.0 * n,
          "weight estimate: latent_kv drops kv_b and the separate rope columns of wkv");
    const double kv_l = static_cast<double>(latent.rep.hbm.kv_cache_bytes);
    const double kv_c = static_cast<double>(classic.rep.hbm.kv_cache_bytes);
    check(kv_l > 0.0 && std::fabs(kv_c * 512.0 - kv_l * 576.0) <= 576.0 * 256.0,
          "KV budget: 512 values per token per layer (classic MLA: 576)");
    const double act = static_cast<double>(spec.hidden_size) * 2.0;  // one decode row of BF16 hidden
    const double k_l = static_cast<double>(decode_record(latent, kDecodeSink).est_hbm_bytes) - act;
    const double k_c = static_cast<double>(decode_record(classic, kDecodeSink).est_hbm_bytes) - act;
    std::printf("  decode KV bytes %.0f (latent) vs %.0f (classic)\n", k_l, k_c);
    check(k_l > 0.0 && std::fabs(k_c * 512.0 - k_l * 576.0) <= 576.0 * 8.0,
          "step plan: the decode reads one 512-value row per cached token");
}

bool missing_has(const std::vector<std::string>& missing, const std::string& part) {
    return std::any_of(missing.begin(), missing.end(),
                       [&](const std::string& name) { return name.find(part) != std::string::npos; });
}

// Weight binding: latent_kv asks for no kv_b_proj (an empty weight map lists every required tensor as missing);
// classic MLA still requires it.
void test_latent_kv_binds_no_kv_b(const std::string& models_dir) {
    ge::ModelGraphSpec spec{};
    std::string        err;
    const bool parsed = ge::ModelGraphSpec::parse_json(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), spec,
                                                       &err);
    Compiled latent{};
    Compiled classic{};
    compile_spec(spec, 4u, latent);
    compile_spec(classic_mla(spec), 4u, classic);
    std::vector<std::string> latent_missing;
    std::vector<std::string> classic_missing;
    latent.graph.bind_weights(ge::BnzwWeightMap{}, &latent_missing);
    classic.graph.bind_weights(ge::BnzwWeightMap{}, &classic_missing);
    check(parsed && latent.ok && classic.ok && !latent_missing.empty() && !missing_has(latent_missing, "kv_b_proj"),
          "bind_weights: latent_kv requires no kv_b_proj");
    check(missing_has(classic_missing, "model.layers.0.self_attn.kv_b_proj.weight"),
          "bind_weights: classic MLA still requires kv_b_proj");
}

// latent_kv where K, V or the KV heads are not one row of kv_lora_rank, and the keys that act on that row without it,
// are refused by name (on the classic MLA deepseek_v4_engram spec and on the 1214 spec).
void test_latent_kv_refusals(const std::string& models_dir) {
    const std::string engram = read_text(models_dir + "/deepseek_v4_engram.json");
    expect_refused(engram, "\"latent_kv\": true, ",
                   "latent_kv: qk_nope_head_dim + qk_rope_head_dim 192 must equal kv_lora_rank 512");
    expect_refused(engram, "\"kv_act_quant\": " + kQuant + ", ", "kv_act_quant needs latent_kv");
    expect_refused_in(engram, kRope, "\"output_inverse\": true, ", "rope.output_inverse needs latent_kv");
    const std::string dsv41    = read_text(models_dir + "/deepseek_v4_1_flash_1214.json");
    const std::string block_64 = "{\"dtype\": \"fp8_e4m3\", \"block_size\": 64, \"scale_fmt\": \"ue8m0\"}";
    expect_refused(dsv41, "\"num_key_value_heads\": 2, ", "latent_kv needs num_key_value_heads 1");
    expect_refused(dsv41, "\"v_head_dim\": 256, ", "latent_kv: v_head_dim 256 must equal kv_lora_rank 512");
    expect_refused(dsv41, "\"kv_act_quant\": " + block_64 + ", ", "kv_act_quant.block_size 64 has no kernel");
    expect_refused(dsv41, "\"latent_kv\": false, ", "kv_act_quant needs latent_kv");
}

bool same_table(const ge::RopeTableKey& a, const ge::RopeTableKey& b) {
    return a.theta == b.theta && a.rotary_dim == b.rotary_dim && a.yarn.factor == b.yarn.factor &&
           a.yarn.original_seq_len == b.yarn.original_seq_len && a.yarn.beta_fast == b.yarn.beta_fast &&
           a.yarn.beta_slow == b.yarn.beta_slow;
}

// Item 4, F-1a: rope.output_inverse rotates the last 64 values of every local head of o back with the layer's own
// table (model.py:782, the query's rotation) as its own node right after the attention, before o's fake quant.
void test_dsv41_1214_output_inverse(const std::string& models_dir) {
    Compiled c{};
    compile_into(read_text(models_dir + "/deepseek_v4_1_flash_1214.json"), 4u, c);
    check(c.ok && !any_unread_key(c.spec, "dimensions.attention.rope.output_inverse"),
          "1214: rope.output_inverse is read");
    for (uint32_t layer : {0u, 2u}) {
        const ge::LayerPlan* lp    = layer_plan(c.graph, layer);
        const auto*          inv   = payload_named<ge::OpRopePayload>(lp, "attn_o_rope_inverse");
        const auto*          ap    = attention_of_layer(c.graph, layer);
        const std::string    label = "1214 layer " + std::to_string(layer);
        check(inv != nullptr && ap != nullptr && inv->inverse && inv->heads_local == 16u && inv->head_dim == 512u &&
                  inv->rope_dim == 64u && same_table(inv->table, ap->rope_table),
              label + ": inverse RoPE of o (16 heads of 512, last 64) with the attention's own table");
        check(lp != nullptr && op_index(*lp, "attn_o_rope_inverse") == attention_index(*lp) + 1 &&
                  output_steps_follow(*lp, attention_index(*lp)),
              label + ": the inverse RoPE runs right after the attention, then the fake quant, wo_a, wo_b");
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test_banz_spec_fields <models dir>\n");
        return 2;
    }
    const std::string models_dir = argv[1];
    const std::string base = read_text(models_dir + "/glm53_flash.json");
    if (base.find(kAttention) == std::string::npos) {
        std::fprintf(stderr, "glm53_flash.json has no %s block to edit\n", kAttention);
        return 2;
    }
    test_plain_output_unchanged(base);
    test_grouped_output_lowers(base);
    test_grouped_output_refusals(base);
    test_grouped_weight_estimate(base);
    test_dsv41_1214_output_path(models_dir);
    test_step_plan_attention_order(models_dir);
    test_fake_quant_kernel_limits(base);
    test_attn_sink_lowers(base);
    test_sink_decode_cost(base);
    test_dsv41_1214_rope_by_layer(models_dir);
    test_sparse_rope_refusals(models_dir);
    test_kv_source_layers(models_dir);
    test_dsv41_1214_latent_kv(models_dir);
    test_latent_kv_costs(models_dir);
    test_latent_kv_binds_no_kv_b(models_dir);
    test_latent_kv_refusals(models_dir);
    test_dsv41_1214_output_inverse(models_dir);
    std::printf("%s: %d failed\n", g_failed == 0 ? "ALL PASS" : "FAILED", g_failed);
    return g_failed == 0 ? 0 : 1;
}
