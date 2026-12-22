// Offline CPU verification suite for Qwen4 Hardware Roofline Wave 1 (Q1 Dense-FP8,
// Q2 Op-Diet Rows 1..5 + Row 6, Q3 reg2_t8 + MME B2B footprint stamping, and Fused Spec).

#include <algorithm>
#include <array>
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

#include "banz_qwen4_direct_decode.hpp"

using namespace banz::qwen4;

namespace {

static ::ge::MmeDescriptorTemplate make_dummy_mme(uint32_t m, uint32_t k, uint32_t n,
                                                  ::ge::MmeDType dt = ::ge::MmeDType::BF16) {
    ::ge::MmeDescriptorTemplate t{};
    t.key.m        = m;
    t.key.k        = k;
    t.key.n        = n;
    t.key.dtype    = dt;
    t.key.out_dtype = ::ge::MmeDType::BF16;
    t.dwords[0]    = 0x10000001u;
    t.dwords[10]   = (dt == ::ge::MmeDType::FP8_143) ? 0xF8000001u : 0xBF160001u;
    return t;
}

static Qwen4KernelEntry make_ke(uint64_t va, uint64_t h) {
    return Qwen4KernelEntry{va, h, false};
}

static Qwen4KernelBank make_full_kb() {
    Qwen4KernelBank kb{};
    uint64_t va = 0x100000000ULL;
    auto nxt = [&](uint64_t tag) {
        va += 0x10000ULL;
        return make_ke(va, 0x9000000000000000ULL | tag);
    };
    kb.embedding_lookup       = nxt(1);
    kb.hc_ops                 = nxt(2);
    kb.mega_post_f8           = nxt(3);
    kb.gdn_mega_24tpc         = nxt(4);
    kb.megafused_norm_rope_f8 = nxt(5);
    kb.kv_quant_idx           = nxt(6);
    kb.splitkv_int4           = nxt(7);
    kb.sigmoid_mul            = nxt(8);
    kb.ple_gate               = nxt(9);
    kb.ple_conv1d_d3          = nxt(10);
    kb.router_topk_fast       = nxt(11);
    kb.slim_swiglu_f8         = nxt(12);
    kb.swiglu_bf16            = nxt(13);
    kb.prmoe_gu_swiglu_fp8    = nxt(14);
    kb.prmoe_f8mac_fast       = nxt(15);
    kb.hc_pre_mix_t1_fp8      = nxt(16);
    kb.hc_pre_mix_t8          = nxt(17);
    kb.paired_down            = nxt(18);
    kb.dedup_t8               = nxt(19);
    kb.hc_post_norm           = nxt(20);
    kb.moe_epilogue           = nxt(21);
    kb.hc_act                 = nxt(22);
    kb.hc_mean                = nxt(23);
    kb.qsa_sparse_idx         = nxt(24);
    kb.prmoe_gu_grp_c2        = nxt(25);
    kb.prmoe_gu_grp2_c2       = nxt(26);
    kb.prmoe_dn_grp_c2        = nxt(27);
    kb.gdn_tile4_cow          = nxt(28);
    kb.spec_accept_i32        = nxt(29);
    kb.ple_commit_bf16        = nxt(30);
    kb.moe_mme_ops            = nxt(31);
    kb.hc_silu_f8             = nxt(32);
    kb.hc_gmean_f8sc          = nxt(33);
    kb.swiglu_f8quant_full    = nxt(34);
    kb.embed_rep4_norm        = nxt(35);
    kb.qsa_prep_kv            = nxt(36);
    kb.splitkv_int4_gated     = nxt(37);
    kb.moe_prep               = nxt(38);
    kb.ple_fuse               = nxt(39);
    kb.reg2_t8                = nxt(40);
    kb.hc_mean_tap            = nxt(41);
    kb.gdn_tile4_cow_w2       = nxt(42);
    kb.hc_pre_fused           = nxt(43);
    kb.prmoe_gu_htdedup       = nxt(44);
    kb.prmoe_dn_htdedup       = nxt(45);
    return kb;
}

static Qwen4MmeBank make_full_mb(uint32_t r, const Qwen4DirectDims& d) {
    Qwen4MmeBank mb{};
    mb.hc_w_down     = make_dummy_mme(r, d.hidden4, d.hc_lowrank);
    mb.hc_w_up       = make_dummy_mme(r, d.hc_lowrank, d.hidden4);
    mb.hc_w_inj      = make_dummy_mme(r, d.hidden4, d.hc_mult);
    mb.ple_key       = make_dummy_mme(r, d.hidden_size, d.hidden4);
    mb.ple_val       = make_dummy_mme(r, d.hidden_size, d.hidden_size);
    mb.ple_kv        = make_dummy_mme(r, d.hidden_size, d.hidden4 + d.hidden_size);
    mb.gdn_qkvz      = make_dummy_mme(r, d.hidden_size, d.gdn_qkvz_dim);
    mb.gdn_ab        = make_dummy_mme(r, d.hidden_size, d.gdn_ab_dim);
    mb.gdn_out       = make_dummy_mme(r, d.gdn_out_dim, d.hidden_size);
    mb.qsa_q         = make_dummy_mme(r, d.hidden_size, d.qsa_qg_dim);
    mb.qsa_kv        = make_dummy_mme(r, d.hidden_size, d.qsa_kv_dim);
    mb.qsa_o         = make_dummy_mme(r, d.qsa_q_dim, d.hidden_size);
    mb.qsa_qkv_fused = make_dummy_mme(r, d.hidden_size, d.qsa_qg_dim + 2u * d.qsa_kv_dim);
    mb.qsa_idx_qk    = make_dummy_mme(r, d.hidden_size, d.qsa_idx_qk_dim);
    mb.router        = make_dummy_mme(r, d.hidden_size, d.moe_num_experts);
    mb.sh_gate_up    = make_dummy_mme(r, d.hidden_size, 2u * d.shared_inter);
    mb.sh_down       = make_dummy_mme(r, d.shared_inter, d.hidden_size);
    mb.gdn_qkvz_ab   = make_dummy_mme(r, d.hidden_size, d.gdn_qkvz_dim + d.gdn_ab_dim);
    mb.router_shared = make_dummy_mme(r, d.hidden_size, d.moe_num_experts + 2u * d.shared_inter);
    mb.hc_down_inj   = make_dummy_mme(r, d.hidden4, d.hc_lowrank + d.hc_mult);
    mb.tap_projection = make_dummy_mme(r, 5u * d.hidden_size, d.hidden_size);
    mb.lm_head       = make_dummy_mme(r, d.hidden_size, d.vocab_size);
    mb.lm_head_f8    = make_dummy_mme(r, d.hidden_size, d.vocab_size, ::ge::MmeDType::FP8_143);
    // Q1 FP8 dense templates
    mb.hc_w_down_f8  = make_dummy_mme(r, d.hidden4, d.hc_lowrank, ::ge::MmeDType::FP8_143);
    mb.hc_w_up_f8    = make_dummy_mme(r, d.hc_lowrank, d.hidden4, ::ge::MmeDType::FP8_143);
    mb.ple_key_f8    = make_dummy_mme(r, d.hidden_size, d.hidden4, ::ge::MmeDType::FP8_143);
    mb.ple_val_f8    = make_dummy_mme(r, d.hidden_size, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.ple_kv_f8     = make_dummy_mme(r, d.hidden_size, d.hidden4 + d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.gdn_qkvz_f8   = make_dummy_mme(r, d.hidden_size, d.gdn_qkvz_dim, ::ge::MmeDType::FP8_143);
    mb.gdn_out_f8    = make_dummy_mme(r, d.gdn_out_dim, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.qsa_q_f8      = make_dummy_mme(r, d.hidden_size, d.qsa_qg_dim, ::ge::MmeDType::FP8_143);
    mb.qsa_kv_f8     = make_dummy_mme(r, d.hidden_size, d.qsa_kv_dim, ::ge::MmeDType::FP8_143);
    mb.qsa_qkv_f8    = make_dummy_mme(r, d.hidden_size, d.qsa_qg_dim + 2u * d.qsa_kv_dim, ::ge::MmeDType::FP8_143);
    mb.qsa_o_f8      = make_dummy_mme(r, d.qsa_q_dim, d.hidden_size, ::ge::MmeDType::FP8_143);
    mb.sh_gate_up_f8 = make_dummy_mme(r, d.hidden_size, 2u * d.shared_inter, ::ge::MmeDType::FP8_143);
    mb.sh_down_f8    = make_dummy_mme(r, d.shared_inter, d.hidden_size, ::ge::MmeDType::FP8_143);
    return mb;
}

static void build_fixture(bool dense_fp8,
                          Qwen4DirectDims& dims,
                          std::vector<Qwen4LayerWeights>& layers,
                          Qwen4WorkspaceVas& ws,
                          const Qwen4KernelBank& kb) {
    dims = Qwen4DirectDims{};
    dims.max_batch            = 8u;
    dims.max_seq              = 4096u;
    dims.gdn_ssm_total_slots  = 64u;
    dims.gdn_conv_total_slots = 64u;
    dims.conv_cow_slots       = 64u;
    dims.cow_stride           = 16u;

    uint64_t va = 0x200000000ULL;
    auto alloc = [&](uint64_t bytes) {
        uint64_t r = va;
        va += q4_align_up(std::max<uint64_t>(bytes, 256ULL), 256ULL);
        return r;
    };

    auto make_hc = [&]() {
        Qwen4HcWeights h{};
        h.hc_norm   = alloc(8192ULL * 2ULL);
        h.w_down    = alloc(256ULL * 8192ULL * (dense_fp8 ? 1ULL : 2ULL));
        h.w_inj     = alloc(4ULL * 8192ULL * 2ULL);
        h.w_up      = alloc(8192ULL * 256ULL * (dense_fp8 ? 1ULL : 2ULL));
        h.w_up_t    = dense_fp8 ? 0ULL : alloc(256ULL * 8192ULL * 2ULL);
        if (dense_fp8) {
            h.w_down_sc = alloc(2ULL * 4ULL);
            h.w_up_sc   = alloc(64ULL * 4ULL);
        }
        return h;
    };

    layers.assign(dims.num_layers, Qwen4LayerWeights{});
    for (uint32_t l = 0u; l < dims.num_layers; ++l) {
        auto& lw = layers[l];
        lw.is_qsa  = Qwen4Topology::is_qsa_layer(l);
        lw.attn_hc = make_hc();
        lw.mlp_hc  = make_hc();
        if (!lw.is_qsa) {
            lw.gdn_qkvz_va         = alloc(12288ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.gdn_ab_va           = alloc(64ULL * 2048ULL * 2ULL);
            lw.gdn_qkvz_ab_va      = dense_fp8 ? 0ULL : lw.gdn_qkvz_va;
            lw.gdn_conv_w_va       = alloc(8192ULL * 4ULL * 2ULL);
            lw.gdn_a_log_va        = alloc(32ULL * 4ULL);
            lw.gdn_dt_bias_va      = alloc(32ULL * 4ULL);
            lw.gdn_norm_va         = alloc(128ULL * 2ULL);
            lw.gdn_out_va          = alloc(2048ULL * 4096ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.gdn_conv_state_a_va = alloc(8192ULL * 3ULL * 64ULL * 2ULL);
            lw.conv_cow_va         = alloc(8192ULL * 3ULL * 64ULL * 2ULL);
            lw.gdn_ssm_state_va    = alloc(dims.gdn_state_slot_bytes() * 8ULL);
            if (dense_fp8) {
                lw.gdn_qkvz_sc = alloc(96ULL * 4ULL);
                lw.gdn_out_sc  = alloc(16ULL * 4ULL);
            }
        } else {
            lw.qsa_q_va         = alloc(8192ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.qsa_k_va         = alloc(512ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.qsa_v_va         = alloc(512ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.qsa_qkv_fused_va = lw.qsa_q_va;
            lw.qsa_q_norm_va    = alloc(256ULL * 2ULL);
            lw.qsa_k_norm_va    = alloc(256ULL * 2ULL);
            lw.qsa_o_va         = alloc(2048ULL * 4096ULL * (dense_fp8 ? 1ULL : 2ULL));
            lw.qsa_k_int4_va    = alloc(256ULL * 4096ULL);
            lw.qsa_k_scale_va   = alloc(2ULL * 4096ULL * 4ULL);
            lw.qsa_v_int4_va    = alloc(256ULL * 4096ULL);
            lw.qsa_v_scale_va   = alloc(2ULL * 4096ULL * 4ULL);
            if (dense_fp8) {
                lw.qsa_q_sc   = alloc(64ULL * 4ULL);
                lw.qsa_k_sc   = alloc(4ULL * 4ULL);
                lw.qsa_v_sc   = alloc(4ULL * 4ULL);
                lw.qsa_qkv_sc = alloc(72ULL * 4ULL);
                lw.qsa_o_sc   = alloc(16ULL * 4ULL);
            }
        }
        lw.router_w_va       = alloc(256ULL * 2048ULL * 2ULL);
        lw.sh_gate_up_va     = alloc(1024ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
        lw.sh_down_va        = alloc(2048ULL * 512ULL * (dense_fp8 ? 1ULL : 2ULL));
        lw.sh_expert_gate_va = alloc(2048ULL * 2ULL);
        lw.w_gate_up_f8_va   = alloc(4096ULL);
        lw.s_gate_up_f32_va  = alloc(4096ULL);
        lw.w_down_f8_va      = alloc(4096ULL);
        lw.s_down_f32_va     = alloc(4096ULL);
        if (dense_fp8) {
            lw.sh_gate_up_sc = alloc(8ULL * 4ULL);
            lw.sh_down_sc    = alloc(16ULL * 4ULL);
        }
    }

    ws = Qwen4WorkspaceVas{};
    ws.embed_tokens_va      = alloc(4096ULL);
    ws.lm_head_w_va         = alloc(4096ULL);
    ws.lm_head_w_f8_va      = alloc(4096ULL);
    ws.lm_head_x_sc_va      = alloc(256ULL);
    ws.final_hc             = make_hc();
    ws.ple_w.key_proj       = alloc(8192ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
    ws.ple_w.value_proj     = alloc(2048ULL * 2048ULL * (dense_fp8 ? 1ULL : 2ULL));
    ws.ple_w.kv_fused       = ws.ple_w.key_proj;
    ws.ple_w.norm_key       = alloc(8192ULL * 2ULL);
    ws.ple_w.norm_query     = alloc(8192ULL * 2ULL);
    ws.ple_w.norm_conv      = alloc(8192ULL * 2ULL);
    ws.ple_w.conv_t         = alloc(8192ULL * 4ULL * 2ULL);
    if (dense_fp8) {
        ws.ple_w.key_sc = alloc(64ULL * 4ULL);
        ws.ple_w.val_sc = alloc(16ULL * 4ULL);
        ws.ple_w.kv_sc  = alloc(80ULL * 4ULL);
    }
    ws.rope_table_va        = alloc(4096ULL);
    ws.ple_conv_state_va    = alloc(8192ULL * 9ULL * 8ULL * 2ULL);
    ws.token_ids_va         = alloc(256ULL);
    ws.ple_emb_va           = alloc(8ULL * 2048ULL * 2ULL);
    ws.positions_va         = alloc(256ULL);
    ws.seq_lens_va          = alloc(256ULL);
    ws.slot_ids_va          = alloc(256ULL);
    ws.gdn_query_start_va   = alloc(256ULL);
    ws.gdn_cache_idx_va     = alloc(256ULL);
    ws.gdn_has_init_va      = alloc(256ULL);
    ws.gdn_cow_dummy_va     = alloc(256ULL);
    ws.route_tok_const_va   = alloc(256ULL);
    ws.logits_dst_va        = alloc(4096ULL);
    ws.dummy_va             = alloc(256ULL);
    ws.zero_i32_va          = alloc(256ULL);
    ws.ple_save_va          = alloc(8192ULL * 8ULL * 2ULL);
    ws.tap_va               = alloc(5ULL * 2048ULL * 8ULL * 2ULL);
    ws.tap_weight           = alloc(4096ULL);
    ws.tap_projected        = alloc(2048ULL * 8ULL * 2ULL);
    ws.tap_normalized       = alloc(2048ULL * 8ULL * 2ULL);
    ws.conv_table_va        = alloc(256ULL);
    ws.ssm_table_va         = alloc(256ULL);
    ws.samp_tok_va          = alloc(256ULL);
    ws.fused_spec_ctrl_va   = alloc(256ULL);
    ws.fused_spec_out_va    = alloc(256ULL);
    ws.fused_spec_cow_out_va = alloc(256ULL);
    ws.df2_meta_va          = alloc(256ULL);
    ws.df2_blk_pos_va       = alloc(256ULL);
    ws.df2_blk_ids_va       = alloc(256ULL);
    ws.df2_bonus_va         = alloc(256ULL);
    ws.df2_cur_pos_va       = alloc(256ULL);
    ws.df2_next_ids_va      = alloc(256ULL);

    for (uint32_t i = 0u; i < 5u; ++i) {
        ws.context[i] = {alloc(256ULL * 2048ULL * 2ULL), alloc(256ULL * 2048ULL * 2ULL),
                         alloc(256ULL * 8ULL * 2ULL), alloc(256ULL * 8ULL * 2ULL),
                         alloc(512ULL * 2048ULL * 2ULL), alloc(512ULL * 8ULL * 2ULL)};
    }
    auto set_gb = [](::ge::TpcLaunchParams& p, uint32_t g0, uint32_t g1) {
        p.grid_size[0] = g0; p.grid_size[1] = g1; p.grid_size[2] = 1u; p.grid_size[3] = 1u; p.grid_size[4] = 1u;
        p.box_size[0]  = 1u; p.box_size[1]  = 1u; p.box_size[2]  = 1u; p.box_size[3]  = 1u; p.box_size[4]  = 1u;
    };
    ws.context_norm = [kb, ws, set_gb](uint32_t rows) {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kb.hc_ops.hbm_va;
        p.tensors = {q4_make_tpc_tensor_2d(ws.tap_projected, ::ge::kTpcDtBf16, 2048u, rows)};
        p.srfs    = {0u};
        set_gb(p, rows, 1u);
        return p;
    };
    ws.context_store = [kb, ws, set_gb](uint32_t i, uint32_t rows, bool) {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kb.hc_ops.hbm_va;
        p.tensors = {q4_make_tpc_tensor_2d(ws.context[i].key_out, ::ge::kTpcDtBf16, 256u, rows)};
        p.srfs    = {0u};
        set_gb(p, 4u, rows);
        return std::vector<::ge::TpcLaunchParams>{p};
    };
    ws.context_store_ex = [kb, ws, set_gb](uint32_t i, uint32_t rows, bool, bool packed_kv) {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kb.hc_ops.hbm_va;
        p.tensors = {q4_make_tpc_tensor_3d_strided(
            packed_kv ? ws.context[i].kv_out : ws.context[i].key_out,
            ::ge::kTpcDtBf16, 128u, 2u, rows, 128u, packed_kv ? 512u : 256u)};
        p.srfs    = {0u};
        set_gb(p, 4u, rows);
        return std::vector<::ge::TpcLaunchParams>{p};
    };
    ws.greedy_sampler = [kb, ws, set_gb](uint32_t rows) {
        ::ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = kb.hc_ops.hbm_va;
        p.tensors = {q4_make_tpc_tensor_1d(ws.samp_tok_va, ::ge::kTpcDtInt32, rows)};
        p.srfs.assign(11u, 0u);
        set_gb(p, rows, 1u);
        return p;
    };
    ws.fused_df2_draft_emitter = [kb, ws, set_gb](std::vector<::ge::ChainOpSpec>& ops,
                                                  Qwen4SobTracker& sob,
                                                  uint32_t wait_acc,
                                                  uint32_t wait_ple,
                                                  uint32_t blk) -> bool {
        // Minimal 2-op synthetic DF2 draft stub verifying shared SOB continuity + accept/ple consumption
        const int32_t t0 = sob.alloc_tpc();
        ::ge::ChainOpSpec op0{};
        op0.engine_group    = ::ge::kScalGroupTpc;
        op0.flags           = ::ge::kChainOpExplicitSobSlots;
        op0.wait_sob_mask   = wait_acc | wait_ple;
        op0.signal_after    = true;
        op0.signal_sob_slot = static_cast<uint8_t>(t0);
        op0.tpc.kernel_text_hbm_va = kb.embedding_lookup.hbm_va;
        op0.tpc.tensors     = {q4_make_tpc_tensor_1d(ws.df2_blk_ids_va, ::ge::kTpcDtInt32, blk)};
        set_gb(op0.tpc, blk, 1u);
        ops.push_back(std::move(op0));

        const int32_t t1 = sob.alloc_tpc();
        ::ge::ChainOpSpec op1{};
        op1.engine_group    = ::ge::kScalGroupTpc;
        op1.flags           = ::ge::kChainOpExplicitSobSlots;
        op1.wait_sob_mask   = Qwen4SobTracker::tpc_bit(t0);
        op1.signal_after    = true;
        op1.signal_sob_slot = static_cast<uint8_t>(t1);
        op1.tpc.kernel_text_hbm_va = kb.hc_ops.hbm_va;
        op1.tpc.tensors     = {q4_make_tpc_tensor_1d(ws.df2_next_ids_va, ::ge::kTpcDtInt32, blk)};
        set_gb(op1.tpc, 1u, 1u);
        ops.push_back(std::move(op1));
        return true;
    };
}

// Verify strict SOB validity and zero wrap-before-consume across an entire op vector.
static void verify_sob_chain(const char* label, const std::vector<::ge::ChainOpSpec>& ops) {
    assert(!ops.empty());
    std::array<int32_t, 16> tpc_prod{};
    std::array<int32_t, 8>  mme_prod{};
    tpc_prod.fill(-1);
    mme_prod.fill(-1);
    for (size_t i = 0u; i < ops.size(); ++i) {
        const auto& op = ops[i];
        assert((op.flags & ::ge::kChainOpExplicitSobSlots) != 0u);
        for (uint32_t b = 0u; b < 16u; ++b) {
            if ((op.wait_sob_mask & (1u << b)) != 0u) {
                if (tpc_prod[b] < 0) {
                    std::fprintf(stderr, "[FAIL] %s op[%zu] waits on unproduced TPC SOB %u\n", label, i, b);
                    assert(false);
                }
            }
        }
        for (uint32_t b = 0u; b < 8u; ++b) {
            if ((op.wait_sob_mask & (1u << (16u + b))) != 0u) {
                if (mme_prod[b] < 0) {
                    std::fprintf(stderr, "[FAIL] %s op[%zu] waits on unproduced MME SOB %u\n", label, i, b);
                    assert(false);
                }
            }
        }
        if (op.signal_after) {
            if (op.engine_group == ::ge::kScalGroupTpc) {
                assert(op.signal_sob_slot < 16u);
                tpc_prod[op.signal_sob_slot] = static_cast<int32_t>(i);
            } else {
                assert(op.engine_group == ::ge::kScalGroupMme);
                assert(op.signal_sob_slot < 8u);
                mme_prod[op.signal_sob_slot] = static_cast<int32_t>(i);
            }
        }
    }
}

static Qwen4StepRequest make_verify_req(uint32_t rows, bool fused_spec, const Qwen4WorkspaceVas& ws) {
    Qwen4StepRequest req{};
    req.bucket_rows         = rows;
    req.active_rows         = rows;
    req.tokens_per_sequence = rows;
    req.first_slot          = 0u;
    req.kv_pos              = 64u;
    req.seq_len             = 64u + rows;
    req.ring_offset         = 4096u;
    req.has_initial_state   = true;
    req.is_spec_verify      = true;
    req.greedy              = true;
    req.capture_taps        = true;
    req.ingest_taps         = true;
    req.unified_conv        = true;
    req.fused_spec          = fused_spec;
    req.token_ids_va        = ws.token_ids_va;
    req.ple_emb_va          = ws.ple_emb_va;
    req.positions_va        = ws.positions_va;
    req.seq_lens_va         = ws.seq_lens_va;
    req.slot_ids_va         = ws.slot_ids_va;
    req.gdn_cache_idx_va    = ws.gdn_cache_idx_va;
    req.gdn_has_init_va     = ws.gdn_has_init_va;
    req.logits_dst_va       = ws.logits_dst_va;
    return req;
}

static size_t count_ops(const Qwen4DirectConfig& cfg,
                        const Qwen4DirectDims& dims,
                        const Qwen4KernelBank& kb,
                        const Qwen4MmeBank& mb,
                        const std::vector<Qwen4LayerWeights>& layers,
                        const Qwen4WorkspaceVas& ws,
                        const Qwen4StepRequest& req,
                        const char* label,
                        size_t* out_tpc = nullptr,
                        size_t* out_mme = nullptr,
                        std::vector<::ge::ChainOpSpec>* out_ops = nullptr) {
    Qwen4DirectSramLayout sram{};
    std::string err;
    const bool sok = Qwen4DirectSramLayout::build(
        0x10000000ULL, kQwen4DirectG2TotalSramBytes, req.bucket_rows, dims, sram, &err, 0ULL, false);
    if (!sok) {
        std::fprintf(stderr, "[FAIL] SRAM build for %s: %s\n", label, err.c_str());
        assert(false);
    }
    Qwen4ChainSectionCounts sec{};
    auto ops = detail_dag::build_full_decode_chain_ops(
        req.active_rows, dims, cfg, sram, kb, mb, layers, ws, req, &sec);
    verify_sob_chain(label, ops);
    size_t ntpc = 0u, nmme = 0u;
    for (const auto& op : ops) {
        if (op.engine_group == ::ge::kScalGroupTpc) ++ntpc;
        else if (op.engine_group == ::ge::kScalGroupMme) ++nmme;
    }
    if (out_tpc) *out_tpc = ntpc;
    if (out_mme) *out_mme = nmme;
    if (out_ops) *out_ops = std::move(ops);
    return ntpc + nmme;
}

} // namespace

int main() {
    const Qwen4KernelBank kb = make_full_kb();
    Qwen4DirectDims dims{};
    std::vector<Qwen4LayerWeights> layers_bf16, layers_fp8;
    Qwen4WorkspaceVas ws_bf16{}, ws_fp8{};
    build_fixture(false, dims, layers_bf16, ws_bf16, kb);
    build_fixture(true,  dims, layers_fp8,  ws_fp8,  kb);

    const Qwen4MmeBank mb8 = make_full_mb(8u, dims);
    const Qwen4MmeBank mb1 = make_full_mb(1u, dims);
    assert(mb8.core_ready(false));
    assert(mb8.core_ready(true));
    // Verify core_ready(true) succeeds with zero BF16 dense/lm_head templates (matching allfp8 .bzf1)
    {
        Qwen4MmeBank fp8_only = mb8;
        fp8_only.hc_w_down = {}; fp8_only.hc_w_up = {}; fp8_only.ple_key = {}; fp8_only.ple_val = {};
        fp8_only.gdn_qkvz = {}; fp8_only.gdn_out = {}; fp8_only.qsa_q = {}; fp8_only.qsa_o = {};
        fp8_only.sh_gate_up = {}; fp8_only.sh_down = {}; fp8_only.lm_head = {};
        assert(!fp8_only.core_ready(false));
        assert(fp8_only.core_ready(true));
    }

    const Qwen4StepRequest req8 = make_verify_req(8u, false, ws_bf16);

    // ------------------------------------------------------------------
    // 1. Exact Op-Diet Rows 1..5 & Row 6 Delta Verification (R=8 Verify)
    // ------------------------------------------------------------------
    Qwen4DirectConfig base_cfg{};
    base_cfg.enabled           = true;
    base_cfg.use_hc_pre_mix_t8 = false;
    base_cfg.p3_gdn_tile4_cow  = true;

    size_t base_tpc = 0, base_mme = 0;
    const size_t n_base = count_ops(base_cfg, dims, kb, mb8, layers_bf16, ws_bf16, req8,
                                    "bf16_base", &base_tpc, &base_mme);

    auto run_row = [&](int row_id, const char* name, int expect_delta) {
        Qwen4DirectConfig c = base_cfg;
        if (row_id == 1) c.op_diet_row1 = true;
        if (row_id == 2) c.op_diet_row2 = true;
        if (row_id == 3) c.op_diet_row3 = true;
        if (row_id == 4) c.op_diet_row4 = true;
        if (row_id == 5) c.op_diet_row5 = true;
        if (row_id == 6) c.use_hc_pre_mix_t8 = true;
        size_t nt = 0, nm = 0;
        const size_t n = count_ops(c, dims, kb, mb8, layers_bf16, ws_bf16, req8, name, &nt, &nm);
        const int delta = static_cast<int>(n) - static_cast<int>(n_base);
        std::printf("[TEST] %-22s ops=%zu (tpc=%zu mme=%zu) delta=%+d (expect %+d)\n",
                    name, n, nt, nm, delta, expect_delta);
        assert(delta == expect_delta);
        return n;
    };

    std::printf("[TEST] %-22s ops=%zu (tpc=%zu mme=%zu)\n", "bf16_baseline_R8", n_base, base_tpc, base_mme);
    run_row(1, "row1_embed_rep4_norm", -2);
    run_row(2, "row2_qsa_prep_gated",  -40);
    run_row(3, "row3_moe_prep",        -80);
    run_row(4, "row4_df2_packed_kv",   -5);
    run_row(5, "row5_ple_kv_fuse",     -3);

    Qwen4DirectConfig r15_cfg = base_cfg;
    r15_cfg.op_diet_row1 = true;
    r15_cfg.op_diet_row2 = true;
    r15_cfg.op_diet_row3 = true;
    r15_cfg.op_diet_row4 = true;
    r15_cfg.op_diet_row5 = true;
    size_t r15_tpc = 0, r15_mme = 0;
    std::vector<::ge::ChainOpSpec> r15_ops;
    const size_t n_r15 = count_ops(r15_cfg, dims, kb, mb8, layers_bf16, ws_bf16, req8,
                                   "bf16_rows1_to_5", &r15_tpc, &r15_mme, &r15_ops);
    const int d_r15 = static_cast<int>(n_r15) - static_cast<int>(n_base);
    std::printf("[TEST] %-22s ops=%zu (tpc=%zu mme=%zu) delta=%+d (expect -130)\n",
                "bf16_rows1_to_5", n_r15, r15_tpc, r15_mme, d_r15);
    assert(d_r15 == -130);

    // Check small_vlm=false on large-VLM Row 2/3 kernels
    for (const auto& op : r15_ops) {
        if (op.engine_group == ::ge::kScalGroupTpc) {
            if (op.tpc.kernel_text_hbm_va == kb.moe_prep.hbm_va ||
                op.tpc.kernel_text_hbm_va == kb.qsa_prep_kv.hbm_va ||
                op.tpc.kernel_text_hbm_va == kb.splitkv_int4_gated.hbm_va ||
                op.tpc.kernel_text_hbm_va == kb.prmoe_gu_swiglu_fp8.hbm_va) {
                assert(op.tpc.small_vlm == false);
            }
        }
    }

    // Row 6 combined with Rows 1-5
    Qwen4DirectConfig r16_cfg = r15_cfg;
    r16_cfg.use_hc_pre_mix_t8 = true;
    size_t r16_tpc = 0, r16_mme = 0;
    const size_t n_r16 = count_ops(r16_cfg, dims, kb, mb8, layers_bf16, ws_bf16, req8,
                                   "bf16_rows1_to_6", &r16_tpc, &r16_mme);
    const int d_r6 = static_cast<int>(n_r16) - static_cast<int>(n_r15);
    std::printf("[TEST] %-22s ops=%zu (tpc=%zu mme=%zu) delta_vs_r15=%+d total_delta=%+d\n",
                "bf16_rows1_to_6", n_r16, r16_tpc, r16_mme, d_r6,
                static_cast<int>(n_r16) - static_cast<int>(n_base));
    // 81 HC blocks: each drops (hc_down_inj/w_down+w_up+hc_act+hc_mean) -> 1 premix_t8 + w_inj
    assert(d_r6 < -100);

    // ------------------------------------------------------------------
    // 2. Q1 All-FP8 Dense MME + Rows 1..5 Verification
    // ------------------------------------------------------------------
    Qwen4DirectConfig q1_cfg = r15_cfg;
    q1_cfg.dense_fp8_mme = true;
    const Qwen4StepRequest req8_fp8 = make_verify_req(8u, false, ws_fp8);
    size_t q1_tpc = 0, q1_mme = 0;
    std::vector<::ge::ChainOpSpec> q1_ops;
    const size_t n_q1 = count_ops(q1_cfg, dims, kb, mb8, layers_fp8, ws_fp8, req8_fp8,
                                  "q1_dense_fp8_r15", &q1_tpc, &q1_mme, &q1_ops);
    size_t fp8_mme_cnt = 0, bf16_mme_cnt = 0, full_quant_cnt = 0, gmean_f8_cnt = 0, silu_f8_cnt = 0;
    for (const auto& op : q1_ops) {
        if (op.engine_group == ::ge::kScalGroupMme) {
            if (op.mme_tmpl->key.dtype == ::ge::MmeDType::FP8_143) ++fp8_mme_cnt;
            else ++bf16_mme_cnt;
            // Verify MME footprint stamping: non-sentinel ops have exact bounds, sentinel LM head fails closed
            const bool is_sent = (op.mme_addr_c >= kQ4EcbSentinelVaBase);
            if (is_sent) {
                assert(!op.mme_b2b_footprint_valid);
            } else {
                assert(op.mme_b2b_footprint_valid);
                assert(op.mme_b2b_read_count == 2u);
                assert(op.mme_b2b_write_count == 1u);
                assert(op.mme_b2b_reads[0].hi > op.mme_b2b_reads[0].lo);
                assert(op.mme_b2b_reads[1].hi > op.mme_b2b_reads[1].lo);
                assert(op.mme_b2b_writes[0].hi > op.mme_b2b_writes[0].lo);
            }
        } else {
            if (op.tpc.kernel_text_hbm_va == kb.swiglu_f8quant_full.hbm_va) ++full_quant_cnt;
            if (op.tpc.kernel_text_hbm_va == kb.hc_gmean_f8sc.hbm_va) ++gmean_f8_cnt;
            if (op.tpc.kernel_text_hbm_va == kb.hc_silu_f8.hbm_va) ++silu_f8_cnt;
            // Ensure slim_swiglu_f8 is NEVER called with dim0 > 4096!
            if (op.tpc.kernel_text_hbm_va == kb.slim_swiglu_f8.hbm_va) {
                assert(op.tpc.tensors[0].dim_0_size <= 4096u);
            }
        }
    }
    std::printf("[TEST] %-22s ops=%zu (tpc=%zu mme=%zu: fp8_mme=%zu bf16_mme=%zu) "
                "full_q8192=%zu hc_silu_f8=%zu hc_gmean_f8sc=%zu\n",
                "q1_dense_fp8_r15", n_q1, q1_tpc, q1_mme, fp8_mme_cnt, bf16_mme_cnt,
                full_quant_cnt, silu_f8_cnt, gmean_f8_cnt);
    // 81*2 HC + 1 PLE KV + 30*2 GDN + 10*2 QSA + 40*2 ShMoE + 1 LM head = 324 FP8 MMEs!
    assert(fp8_mme_cnt == 324u);
    assert(silu_f8_cnt == 81u);
    assert(gmean_f8_cnt == 81u);
    assert(full_quant_cnt == 81u);

    // ------------------------------------------------------------------
    // 3. Q3 reg2_t8 Down + MME B2B EB=0 Config Verification
    // ------------------------------------------------------------------
    Qwen4DirectConfig q3_cfg = q1_cfg;
    q3_cfg.reg2_down     = true;
    q3_cfg.mme_b2b_no_eb = true;
    std::vector<::ge::ChainOpSpec> q3_ops;
    (void)count_ops(q3_cfg, dims, kb, mb8, layers_fp8, ws_fp8, req8_fp8, "q3_reg2_b2b", nullptr, nullptr, &q3_ops);
    size_t reg2_cnt = 0;
    for (const auto& op : q3_ops) {
        if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.reg2_t8.hbm_va) {
            ++reg2_cnt;
            assert(op.tpc.grid_size[0] == 8u && op.tpc.grid_size[1] == 3u && op.tpc.grid_size[2] == 1u);
            assert(op.tpc.srfs.size() >= 6u && op.tpc.srfs[5] == 0x320u);
            assert(op.tpc.small_vlm == false);
        }
    }
    std::printf("[TEST] %-22s reg2_t8_launches=%zu (expect 40)\n", "q3_reg2_down", reg2_cnt);
    assert(reg2_cnt == 40u);

    // ------------------------------------------------------------------
    // 4. End-to-End Engine Host-ECB Patching + Fused Spec (BF16 & Q1 FP8)
    // ------------------------------------------------------------------
    auto test_engine_e2e = [&](const char* tag, bool dense_fp8, bool fused_spec, bool row6) {
        Qwen4DirectConfig cfg = r15_cfg;
        cfg.dense_fp8_mme     = dense_fp8;
        cfg.fused_spec        = fused_spec;
        cfg.use_hc_pre_mix_t8 = row6 && !dense_fp8;
        cfg.reg2_down         = true;
        cfg.mme_b2b_no_eb     = true;
        cfg.async_d2          = false;

        Qwen4DirectBackend backend{};
        backend.sram_base         = 0x10000000ULL;
        backend.sram_bytes        = kQwen4DirectG2TotalSramBytes;
        backend.num_tpc           = 24u;
        backend.num_mme           = 4u;
        backend.use_scal_host_ecb = false;
        backend.compile_fn        = [](const std::vector<::ge::ChainOpSpec>& ops,
                                       const ::ge::ChainBuildOptions& opts,
                                       ::ge::CompiledChainImages& out,
                                       std::string* err) {
            assert(opts.enable_mme_b2b_no_eb == true);
            return detail_ecb::build_synthetic_chain_ecb(ops, out, err);
        };
        backend.launch_sync_fn = [](const ::ge::PreparedChain&, double, std::string*) { return true; };

        std::unordered_map<uint32_t, Qwen4MmeBank> banks;
        banks.emplace(1u, mb1);
        banks.emplace(8u, mb8);

        Qwen4DirectDecodeEngine eng;
        std::string err;
        const auto& layers = dense_fp8 ? layers_fp8 : layers_bf16;
        const auto& ws     = dense_fp8 ? ws_fp8     : ws_bf16;
        const bool ok = eng.init(cfg, dims, backend, kb, banks, layers, ws, {1u, 8u}, &err);
        if (!ok) {
            std::fprintf(stderr, "[FAIL] engine.init(%s): %s\n", tag, err.c_str());
            assert(false);
        }
        assert(eng.uses_dense_fp8() == dense_fp8);
        assert(eng.uses_reg2_down() == true);
        assert(eng.uses_mme_b2b_no_eb() == true);
        assert(eng.op_diet_mask() == 0x1Fu);
        if (fused_spec) assert(eng.supports_fused_spec(8u));

        // Step 1: verify R=8 (fused or unfused)
        Qwen4StepRequest s1 = make_verify_req(8u, fused_spec, ws);
        Qwen4StepStats st1{};
        if (!eng.try_step(s1, &st1, &err)) {
            std::fprintf(stderr, "[FAIL] try_step1(%s): %s\n", tag, err.c_str());
            assert(false);
        }
        assert(st1.total_patches > 0u);
        assert(st1.fused_spec == fused_spec);
        if (fused_spec) {
            assert(st1.accept_commit_op_count == 2u);
            assert(st1.draft_op_count == 2u);
            assert(st1.op_count == st1.verify_op_count + 4u);
        }

        // Step 2: flip has_initial_state (0 vs 1), verify delta-only Host-ECB re-patching
        Qwen4StepRequest s2 = s1;
        s2.kv_pos  = 0u;
        s2.seq_len = 8u;
        s2.has_initial_state = false;
        Qwen4StepStats st2{};
        if (!eng.try_step(s2, &st2, &err)) {
            std::fprintf(stderr, "[FAIL] try_step2(%s): %s\n", tag, err.c_str());
            assert(false);
        }
        assert(st2.total_patches > 0u && st2.total_patches < st1.total_patches);
        // Step 3: steady-state fused_spec step (identical VAs/SRFs) -> 0 WC PCIe writes!
        Qwen4StepRequest s3 = s1;
        s3.kv_pos  = 72u;
        s3.seq_len = 80u;
        Qwen4StepStats st3{};
        if (!eng.try_step(s3, &st3, &err)) {
            std::fprintf(stderr, "[FAIL] try_step3(%s): %s\n", tag, err.c_str());
            assert(false);
        }
        Qwen4StepRequest s4 = s3;
        s4.kv_pos  = 79u;
        s4.seq_len = 87u;
        Qwen4StepStats st4{};
        if (!eng.try_step(s4, &st4, &err)) {
            std::fprintf(stderr, "[FAIL] try_step4(%s): %s\n", tag, err.c_str());
            assert(false);
        }
        assert(st4.total_patches == 0u);
        std::printf("[TEST] %-22s init+delta_patch PASS (ops=%u tpc=%u mme=%u p1=%zu p2=%zu p4=%zu ecb=%.2f MiB)\n",
                    tag, st1.op_count, st1.tpc_op_count, st1.mme_op_count,
                    st1.total_patches, st2.total_patches, st4.total_patches,
                    double(eng.host_ecb_used_bytes()) / (1024.0 * 1024.0));
    };

    test_engine_e2e("e2e_bf16_r15_fspec",  false, true,  false);
    test_engine_e2e("e2e_bf16_r16_fspec",  false, true,  true);
    test_engine_e2e("e2e_q1_fp8_r15_fspec", true, true,  false);

    // ------------------------------------------------------------------
    // 5. Wave-2A Tests: HC Tap (-5), Short-Ctx 1-Pass QSA (-20), GDN W2 & SPLIT_V2, Hex OP_DIET
    // ------------------------------------------------------------------
    {
        // 5a: HC Mean Tap (-5 ops vs baseline)
        Qwen4DirectConfig c_tap = base_cfg;
        c_tap.op_diet_hc_tap = true;
        std::vector<::ge::ChainOpSpec> tap_ops;
        const size_t n_tap = count_ops(c_tap, dims, kb, mb8, layers_bf16, ws_bf16, req8, "w2a_hc_tap", nullptr, nullptr, &tap_ops);
        size_t tap_kern_cnt = 0;
        for (const auto& op : tap_ops) {
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.hc_mean_tap.hbm_va) {
                ++tap_kern_cnt;
                assert(op.tpc.srfs.size() >= 1u && op.tpc.srfs[0] == 9u);
            }
        }
        std::printf("[TEST] %-22s ops=%zu delta=%+zd (expect -5) tap_launches=%zu\n",
                    "w2a_hc_tap", n_tap, static_cast<ssize_t>(n_tap) - static_cast<ssize_t>(n_base), tap_kern_cnt);
        assert(n_tap + 5u == n_base && tap_kern_cnt == 5u);

        // 5b: Short-Ctx 1-Pass Gated QSA (-20 ops: -10 Mode-1 LSE + -10 sigmoid_mul!)
        Qwen4DirectConfig c_sq = base_cfg;
        c_sq.op_diet_short_qsa = true;
        Qwen4StepRequest req8_sq = req8;
        req8_sq.short_qsa = true;
        const size_t n_sq = count_ops(c_sq, dims, kb, mb8, layers_bf16, ws_bf16, req8_sq, "w2a_short_qsa");
        std::printf("[TEST] %-22s ops=%zu delta=%+zd (expect -20)\n",
                    "w2a_short_qsa", n_sq, static_cast<ssize_t>(n_sq) - static_cast<ssize_t>(n_base));
        assert(n_sq + 20u == n_base);

        // 5c: Combined Wave-2A on top of clean 0x0 baseline (hc_tap + short_qsa = -25 verify ops + gdn_w2!)
        Qwen4DirectConfig c_w2a = base_cfg;
        c_w2a.op_diet_short_qsa = true;
        c_w2a.op_diet_hc_tap    = true;
        c_w2a.p3_gdn_tile4_cow  = true;
        c_w2a.gdn_tile4_w2      = true;
        std::vector<::ge::ChainOpSpec> w2a_ops;
        const size_t n_w2a = count_ops(c_w2a, dims, kb, mb8, layers_bf16, ws_bf16, req8_sq, "w2a_clean_0xe0", nullptr, nullptr, &w2a_ops);
        size_t gdn_w2_cnt = 0;
        for (const auto& op : w2a_ops) {
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.gdn_tile4_cow_w2.hbm_va) {
                ++gdn_w2_cnt;
                assert(op.tpc.grid_size[0] == 1u && op.tpc.grid_size[1] == 32u);
            }
        }
        std::printf("[TEST] %-22s ops=%zu delta=%+zd (expect -25) gdn_w2=%zu\n",
                    "w2a_clean_0xe0", n_w2a, static_cast<ssize_t>(n_w2a) - static_cast<ssize_t>(n_base), gdn_w2_cnt);
        assert(n_w2a + 25u == n_base && gdn_w2_cnt == 30u);

        // 5d: GDN SPLIT_V2 (grid={2,32,1}, flags=27, + 30 hc_pre_fused normsig)
        Qwen4DirectConfig c_sv2 = c_w2a;
        c_sv2.gdn_split_v2 = true;
        std::vector<::ge::ChainOpSpec> sv2_ops;
        const size_t n_sv2 = count_ops(c_sv2, dims, kb, mb8, layers_bf16, ws_bf16, req8_sq, "w2a_gdn_split_v2", nullptr, nullptr, &sv2_ops);
        size_t sv2_gdn_cnt = 0, sv2_ns_cnt = 0;
        for (const auto& op : sv2_ops) {
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.gdn_tile4_cow_w2.hbm_va) {
                ++sv2_gdn_cnt;
                assert(op.tpc.grid_size[0] == 2u && op.tpc.grid_size[1] == 32u);
                assert(op.tpc.srfs.size() >= 11u && op.tpc.srfs[10] == 27u);
            }
            if (op.engine_group == ::ge::kScalGroupTpc && op.tpc.kernel_text_hbm_va == kb.hc_pre_fused.hbm_va) {
                ++sv2_ns_cnt;
                assert(op.tpc.srfs.size() >= 1u && op.tpc.srfs[0] == 1u);
            }
        }
        std::printf("[TEST] %-22s ops=%zu gdn_sv2=%zu normsig=%zu (expect 30/30)\n",
                    "w2a_gdn_split_v2", n_sv2, sv2_gdn_cnt, sv2_ns_cnt);
        assert(sv2_gdn_cnt == 30u && sv2_ns_cnt == 30u && n_sv2 == n_w2a + 30u);

        // 5e: Engine auto-selects short_qsa for seq_len <= 1024 and long split-KV for seq_len > 1024!
        Qwen4DirectBackend b_w2{};
        b_w2.sram_base = 0x10000000ULL;
        b_w2.sram_bytes = kQwen4DirectG2TotalSramBytes;
        b_w2.num_tpc = 24u;
        b_w2.num_mme = 4u;
        b_w2.use_scal_host_ecb = false;
        b_w2.compile_fn = [](const std::vector<::ge::ChainOpSpec>& ops, const ::ge::ChainBuildOptions&,
                             ::ge::CompiledChainImages& out, std::string* err) {
            return detail_ecb::build_synthetic_chain_ecb(ops, out, err);
        };
        b_w2.launch_sync_fn = [](const ::ge::PreparedChain&, double, std::string*) { return true; };
        std::unordered_map<uint32_t, Qwen4MmeBank> b_map;
        b_map.emplace(8u, mb8);
        Qwen4DirectDecodeEngine eng_w2;
        std::string w2_err;
        c_w2a.fused_spec = true;
        c_w2a.async_d2   = false;
        c_w2a.op_diet_df2_w2 = true;
        assert(eng_w2.init(c_w2a, dims, b_w2, kb, b_map, layers_bf16, ws_bf16, {8u}, &w2_err));
        assert(eng_w2.op_diet_mask() == 0xE0u);
        assert(eng_w2.uses_gdn_tile4_w2());
        Qwen4StepRequest rs_short = make_verify_req(8u, true, ws_bf16);
        rs_short.seq_len = 256u;
        Qwen4StepStats st_short{};
        assert(eng_w2.try_step(rs_short, &st_short, &w2_err));
        Qwen4StepRequest rs_long = rs_short;
        rs_long.kv_pos  = 2040u;
        rs_long.seq_len = 2048u;
        Qwen4StepStats st_long{};
        assert(eng_w2.try_step(rs_long, &st_long, &w2_err));
        std::printf("[TEST] %-22s short_ops=%u long_ops=%u (delta=%+d expect -10)\n",
                    "w2a_short_vs_long", st_short.op_count, st_long.op_count,
                    int(st_short.op_count) - int(st_long.op_count));
        assert(st_short.op_count + 10u == st_long.op_count);
    }

    // ------------------------------------------------------------------------
    // Test 6: Wave-2B Rescaled-FP8 2-MME MoE (`kWaveMmeOp9`) inside DirectDecode
    //         Verifies: R=1 stays TPC, R=8 emits 80 op9 waves, <=1 TPC SOB/op9,
    //         strict SOB DAG, 80 patch_ctrl_sob calls, 1 upload_after_compile,
    //         Host-ECB kEcbCmdBanzMoeExec scan, and clean op9_owner teardown!
    // ------------------------------------------------------------------------
    {
        struct MockOp9Owner {
            std::atomic<int>* alive_cnt = nullptr;
            std::array<::ge::WaveMmeOp9ChainSpec, kQwen4DirectNumLayers> gu_specs{};
            std::array<::ge::WaveMmeOp9ChainSpec, kQwen4DirectNumLayers> dn_specs{};
            uint32_t patched_sobs = 0u;
            uint32_t uploaded     = 0u;
            explicit MockOp9Owner(std::atomic<int>* c) : alive_cnt(c) { ++(*alive_cnt); }
            ~MockOp9Owner() { --(*alive_cnt); }
        };

        std::atomic<int> alive_owners{0};
        uint32_t created_rows_sum = 0u;
        uint32_t total_patched    = 0u;
        uint32_t total_uploads    = 0u;

        bool mock_fused_epi = false;
        Qwen4WorkspaceVas ws_op9 = ws_bf16;
        ws_op9.create_op9_session = [&](uint32_t rows, Qwen4DirectOp9Session& out, std::string*) -> bool {
            created_rows_sum += rows;
            auto st = std::make_shared<MockOp9Owner>(&alive_owners);
            MockOp9Owner* raw = st.get();
            for (uint32_t l = 0u; l < kQwen4DirectNumLayers; ++l) {
                st->gu_specs[l].ctrl_core_addr = 0x41000000u + l * 256u;
                st->gu_specs[l].patch_ctrl_sob = [raw, &total_patched](uint8_t, uint16_t, uint16_t, bool wait_sob) {
                    assert(wait_sob);
                    ++raw->patched_sobs;
                    ++total_patched;
                    return true;
                };
                st->dn_specs[l].ctrl_core_addr = 0x41008000u + l * 256u;
                st->dn_specs[l].patch_ctrl_sob = [raw, &total_patched](uint8_t, uint16_t, uint16_t, bool wait_sob) {
                    assert(wait_sob);
                    ++raw->patched_sobs;
                    ++total_patched;
                    return true;
                };
            }
            const bool f_epi = mock_fused_epi;
            out.is_dedup = true;
            out.fused_epilogue = f_epi;
            out.layer_topk_ids_va = [](uint32_t l) { return 0x100180000000ULL + uint64_t(l) * 4096ULL; };
            out.owner = st;
            out.emit_layer = [st, kb, rows, f_epi](uint32_t li,
                                            std::vector<::ge::ChainOpSpec>& ops,
                                            Qwen4SobTracker& sob,
                                            uint32_t wait_routed_in,
                                            const Qwen4DirectSramLayout& S,
                                            const Qwen4DirectOp9EpilogueInfo& epi) -> uint32_t {
                auto mk_tpc = [&](uint32_t wait_m, int32_t sig_s, uint64_t dst_va) {
                    ::ge::ChainOpSpec op{};
                    op.engine_group    = ::ge::kScalGroupTpc;
                    op.kind            = ::ge::ChainOpKind::kNormal;
                    op.flags           = ::ge::kChainOpExplicitSobSlots;
                    op.wait_sob_mask   = wait_m;
                    op.signal_after    = true;
                    op.signal_sob_slot = static_cast<uint8_t>(sig_s);
                    op.tpc.kernel_text_hbm_va = kb.moe_mme_ops.hbm_va;
                    op.tpc.tensors     = {q4_make_tpc_tensor_2d(dst_va, ::ge::kTpcDtBf16, 2048u, rows)};
                    op.tpc.grid_size[0] = rows; op.tpc.box_size[0] = 1u;
                    ops.push_back(std::move(op));
                };
                const int32_t t_dp = sob.alloc_tpc();
                mk_tpc(wait_routed_in, t_dp, S.mixed_f8);

                const int32_t m_gu = sob.alloc_mme();
                {
                    ::ge::ChainOpSpec gu{};
                    gu.engine_group    = ::ge::kScalGroupMme;
                    gu.kind            = ::ge::ChainOpKind::kWaveMmeOp9;
                    gu.flags           = ::ge::kChainOpExplicitSobSlots;
                    gu.wait_sob_mask   = Qwen4SobTracker::tpc_bit(t_dp);
                    gu.signal_after    = true;
                    gu.signal_sob_slot = static_cast<uint8_t>(m_gu);
                    gu.wave_op9        = &st->gu_specs[li];
                    ops.push_back(std::move(gu));
                }

                const int32_t t_sw = sob.alloc_tpc();
                mk_tpc(Qwen4SobTracker::mme_bit(m_gu), t_sw, S.routed_mid_f8[0]);

                const int32_t m_dn = sob.alloc_mme();
                {
                    ::ge::ChainOpSpec dn{};
                    dn.engine_group    = ::ge::kScalGroupMme;
                    dn.kind            = ::ge::ChainOpKind::kWaveMmeOp9;
                    dn.flags           = ::ge::kChainOpExplicitSobSlots;
                    dn.wait_sob_mask   = Qwen4SobTracker::tpc_bit(t_sw);
                    dn.signal_after    = true;
                    dn.signal_sob_slot = static_cast<uint8_t>(m_dn);
                    dn.wave_op9        = &st->dn_specs[li];
                    ops.push_back(std::move(dn));
                }

                const int32_t t_sc = sob.alloc_tpc();
                const uint32_t epi_wait = f_epi
                    ? (Qwen4SobTracker::mme_bit(m_dn) | epi.wait_sh_done | epi.wait_mlp_inj)
                    : Qwen4SobTracker::mme_bit(m_dn);
                mk_tpc(epi_wait, t_sc, f_epi ? S.h_norm : S.sub_out);
                return Qwen4SobTracker::tpc_bit(t_sc);
            };
            out.upload_after_compile = [st, &total_uploads](std::string*) -> bool {
                assert(st->patched_sobs == 2u * kQwen4DirectNumLayers);
                ++st->uploaded;
                ++total_uploads;
                return true;
            };
            return true;
        };

        Qwen4DirectConfig c_op9 = base_cfg;
        assert(c_op9.op9_moe_min_rows == 16u); // Production default: TPC MoE for R<=8, 2-MME op9 for R>=16
        c_op9.fused_spec       = true;
        c_op9.async_d2         = false;
        c_op9.op9_moe          = true;

        // 6a: Verify default `op9_moe_min_rows == 16` keeps R=8 on TPC and routes R=16 to 2-MME op9!
        {
            const Qwen4MmeBank mb16 = make_full_mb(16u, dims);
            std::unordered_map<uint32_t, Qwen4MmeBank> banks_def;
            banks_def.emplace(8u, mb8);
            banks_def.emplace(16u, mb16);
            Qwen4DirectBackend b_def = Qwen4DirectBackend::make_cpu_mock();
            b_def.sram_base = 0x10000000ULL;
            b_def.sram_bytes = kQwen4DirectG2TotalSramBytes;
            Qwen4DirectDecodeEngine eng_def;
            std::string def_err;
            created_rows_sum = 0u;
            total_patched = 0u;
            total_uploads = 0u;
            assert(eng_def.init(c_op9, dims, b_def, kb, banks_def, layers_bf16, ws_op9, {8u, 16u}, &def_err));
            assert(created_rows_sum == 16u); // R=8 skipped (<16), R=16 armed op9!
            assert(total_patched == 80u && total_uploads == 1u);
            assert(!eng_def.bucket_state(8u)->uses_op9_moe);
            assert(eng_def.bucket_state(16u)->uses_op9_moe);
            eng_def.clear();
            assert(alive_owners.load() == 0);
        }

        // 6b: Explicit override `op9_moe_min_rows = 2` (enables R=8 A/B while keeping R=1 on TPC)
        c_op9.op9_moe_min_rows = 2u;

        // 6a: Direct op DAG check for R=8 + op9_moe
        Qwen4DirectOp9Session sess_chk{};
        std::string sess_err;
        assert(ws_op9.create_op9_session(8u, sess_chk, &sess_err));
        Qwen4DirectSramLayout S8{};
        assert(Qwen4DirectSramLayout::build(0x10000000ULL, kQwen4DirectG2TotalSramBytes, 8u, dims, S8, nullptr, 0ULL, false));
        Qwen4StepRequest req8_op9 = make_verify_req(8u, true, ws_op9);
        const auto op9_ops = detail_dag::build_full_decode_chain_ops(
            8u, dims, c_op9, S8, kb, mb8, layers_bf16, ws_op9, req8_op9, nullptr, &sess_chk);
        assert(!op9_ops.empty());
        verify_sob_chain("w2b_op9_dag", op9_ops);
        size_t n_op9_waves = 0u;
        for (const auto& op : op9_ops) {
            if (op.kind == ::ge::ChainOpKind::kWaveMmeOp9) {
                ++n_op9_waves;
                const uint32_t tpc_mask = op.wait_sob_mask & 0xFFFFu;
                uint32_t bits = 0u;
                for (uint32_t b = 0u; b < 16u; ++b) bits += (tpc_mask >> b) & 1u;
                assert(bits == 1u); // STRICT: <= 1 unwaited TPC SOB slot per op9!
            }
        }
        assert(n_op9_waves == 80u);
        sess_chk = Qwen4DirectOp9Session{}; // Drop temporary session

        // 6b: Full Engine test with R=1 (TPC) + R=8 (op9_moe + fused_spec)
        created_rows_sum = 0u;
        total_patched    = 0u;
        total_uploads    = 0u;
        std::unordered_map<uint32_t, Qwen4MmeBank> banks_op9;
        banks_op9.emplace(1u, mb1);
        banks_op9.emplace(8u, mb8);
        uint32_t launched_op9_waves = 0u;
        Qwen4DirectBackend b_op9 = Qwen4DirectBackend::make_cpu_mock(
            [&](const ::ge::PreparedChain& ch, double, std::string*) {
                launched_op9_waves = ch.wave_op9_count;
                return true;
            });
        b_op9.sram_base = 0x10000000ULL;
        b_op9.sram_bytes = kQwen4DirectG2TotalSramBytes;

        Qwen4DirectDecodeEngine eng_op9;
        std::string op9_err;
        assert(eng_op9.init(c_op9, dims, b_op9, kb, banks_op9, layers_bf16, ws_op9, {1u}, &op9_err));
        assert(eng_op9.uses_op9_moe());
        // R=1 pre-compiled during init MUST NOT invoke op9 (1 < op9_moe_min_rows=2)!
        assert(created_rows_sum == 0u);
        assert(alive_owners.load() == 0);

        Qwen4StepStats st_op9{};
        assert(eng_op9.try_step(req8_op9, &st_op9, &op9_err));
        std::printf("[TEST] %-22s ops=%u tpc=%u mme=%u op9_waves=%u patched=%u uploads=%u alive=%d\n",
                    "w2b_op9_fused_spec", st_op9.op_count, st_op9.tpc_op_count, st_op9.mme_op_count,
                    st_op9.wave_op9_count, total_patched, total_uploads, alive_owners.load());
        assert(created_rows_sum == 8u);
        assert(st_op9.wave_op9_count == 80u);
        assert(launched_op9_waves == 80u);
        assert(total_patched == 80u);
        assert(total_uploads == 1u);
        assert(alive_owners.load() == 1);

        eng_op9.clear();
        assert(alive_owners.load() == 0);

        // ------------------------------------------------------------------------
        // Test 7: Wave-3 Fused `op9_epilogue` (-79 TPC ops) + Wide-K `fused_spec` (blk=12 & blk=16)
        // ------------------------------------------------------------------------
        mock_fused_epi = true;
        Qwen4DirectOp9Session sess_epi{};
        assert(ws_op9.create_op9_session(8u, sess_epi, &sess_err));
        assert(sess_epi.fused_epilogue);
        const auto epi_ops = detail_dag::build_full_decode_chain_ops(
            8u, dims, c_op9, S8, kb, mb8, layers_bf16, ws_op9, req8_op9, nullptr, &sess_epi);
        verify_sob_chain("w3_op9_epi_dag", epi_ops);
        std::printf("[TEST] %-22s op9_base=%zu op9_epi=%zu delta=%+zd (expect -79)\n",
                    "w3_op9_fused_epi", op9_ops.size(), epi_ops.size(),
                    static_cast<ssize_t>(epi_ops.size()) - static_cast<ssize_t>(op9_ops.size()));
        assert(epi_ops.size() + 79u == op9_ops.size());
        sess_epi = Qwen4DirectOp9Session{};
        assert(alive_owners.load() == 0);

        // Verify wide-K `fused_spec=1` at blk=12 and blk=16 with op9_moe + fused_epilogue + ctrl_words=44!
        for (uint32_t wblk : {12u, 16u}) {
            const Qwen4MmeBank mbw = make_full_mb(wblk, dims);
            std::unordered_map<uint32_t, Qwen4MmeBank> wbanks;
            wbanks.emplace(wblk, mbw);
            Qwen4DirectBackend bw = Qwen4DirectBackend::make_cpu_mock();
            bw.sram_base = 0x10000000ULL;
            bw.sram_bytes = kQwen4DirectG2TotalSramBytes;
            Qwen4DirectConfig cw = c_op9;
            cw.p3_gdn_tile4_cow = true;
            cw.gdn_tile4_w2 = true;
            cw.op9_moe_min_rows = 12u;
            Qwen4DirectDecodeEngine eng_w;
            std::string werr;
            created_rows_sum = 0u;
            total_patched = 0u;
            total_uploads = 0u;
            assert(eng_w.init(cw, dims, bw, kb, wbanks, layers_bf16, ws_op9, {wblk}, &werr));
            assert(eng_w.supports_fused_spec(wblk));
            Qwen4StepRequest rw = make_verify_req(wblk, true, ws_op9);
            // Direct op check: verify spec_accept ctrl_in dim0 == 44 and GDN uses CHUNK=16 tile4_cow (NOT w2)!
            Qwen4DirectOp9Session sw{};
            assert(ws_op9.create_op9_session(wblk, sw, &werr));
            Qwen4DirectSramLayout Sw{};
            assert(Qwen4DirectSramLayout::build(0x10000000ULL, kQwen4DirectG2TotalSramBytes, wblk, dims, Sw, nullptr, 0ULL, false));
            const auto wops = detail_dag::build_full_decode_chain_ops(
                wblk, dims, cw, Sw, kb, mbw, layers_bf16, ws_op9, rw, nullptr, &sw);
            verify_sob_chain(wblk == 12u ? "w3_fused_spec_12" : "w3_fused_spec_16", wops);
            bool saw_ctrl44 = false;
            size_t gdn_c16 = 0u, gdn_w2_bad = 0u;
            for (const auto& op : wops) {
                if (op.engine_group == ::ge::kScalGroupTpc) {
                    if (op.tpc.kernel_text_hbm_va == kb.spec_accept_i32.hbm_va) {
                        assert(op.tpc.tensors.size() >= 3u && op.tpc.tensors[2].dim_0_size == 44u);
                        saw_ctrl44 = true;
                    }
                    if (op.tpc.kernel_text_hbm_va == kb.gdn_tile4_cow.hbm_va) ++gdn_c16;
                    if (op.tpc.kernel_text_hbm_va == kb.gdn_tile4_cow_w2.hbm_va) ++gdn_w2_bad;
                }
            }
            assert(saw_ctrl44 && gdn_c16 == 30u && gdn_w2_bad == 0u);
            sw = Qwen4DirectOp9Session{};

            Qwen4StepStats stw{};
            assert(eng_w.try_step(rw, &stw, &werr));
            std::printf("[TEST] w3_fused_spec_blk=%-2u   ops=%u tpc=%u mme=%u op9_waves=%u ctrl44=1 gdn_c16=%zu\n",
                        wblk, stw.op_count, stw.tpc_op_count, stw.mme_op_count, stw.wave_op9_count, gdn_c16);
            assert(stw.wave_op9_count == 80u && stw.fused_spec);
            eng_w.clear();
            assert(alive_owners.load() == 0);
        }
    }

    // ------------------------------------------------------------------------
    // Test 8: Wave-4 Half-Tile Deduped MoE + Delta-Only Host-ECB + 0-ULP Parity
    // ------------------------------------------------------------------------
    {
        Qwen4DirectConfig c_base{};
        c_base.enabled = true;
        c_base.p3_gdn_tile4_cow = true;
        c_base.gdn_tile4_w2 = true;
        c_base.mme_b2b_no_eb = true;
        c_base.fused_spec = true;
        c_base.async_d2 = false;

        Qwen4DirectConfig c_ht = c_base;
        c_ht.moe_halftile_dedup = true;

        Qwen4StepRequest req8_w4 = make_verify_req(8u, true, ws_bf16);
        std::vector<::ge::ChainOpSpec> base_ops, ht_ops;
        const size_t n_base = count_ops(c_base, dims, kb, mb8, layers_bf16, ws_bf16, req8_w4,
                                        "w4_base_r8", nullptr, nullptr, &base_ops);
        const size_t n_ht   = count_ops(c_ht, dims, kb, mb8, layers_bf16, ws_bf16, req8_w4,
                                        "w4_htdedup_r8", nullptr, nullptr, &ht_ops);
        assert(n_ht == n_base); // STRICT: 0 extra ops vs baseline!
        size_t ht_gu = 0u, ht_dn = 0u;
        for (const auto& op : ht_ops) {
            if (op.engine_group == ::ge::kScalGroupTpc) {
                if (op.tpc.kernel_text_hbm_va == kb.prmoe_gu_htdedup.hbm_va) {
                    ++ht_gu;
                    assert(op.tpc.small_vlm == false);
                    assert(op.tpc.grid_size[0] == 24u && op.tpc.grid_size[1] == 1u);
                    assert(op.tpc.tensors.size() == 8u);
                    assert(op.tpc.tensors[6].dim_0_size == 512u && op.tpc.tensors[6].dim_1_size == 64u);
                    assert(op.tpc.tensors[7].dim_0_size == 2u   && op.tpc.tensors[7].dim_1_size == 64u);
                    assert(op.tpc.srfs.size() == 5u && op.tpc.srfs[1] == 0x1801u);
                }
                if (op.tpc.kernel_text_hbm_va == kb.prmoe_dn_htdedup.hbm_va) {
                    ++ht_dn;
                    assert(op.tpc.small_vlm == false);
                    assert(op.tpc.grid_size[0] == 24u && op.tpc.grid_size[1] == 1u);
                    assert(op.tpc.tensors.size() == 7u);
                    assert(op.tpc.tensors[0].dim_0_size == 512u && op.tpc.tensors[0].dim_1_size == 64u);
                    assert(op.tpc.tensors[1].dim_0_size == 2u   && op.tpc.tensors[1].dim_1_size == 64u);
                    assert(op.tpc.tensors[6].dim_0_size == 2048u && op.tpc.tensors[6].dim_1_size == 64u);
                    assert(op.tpc.srfs.size() == 3u && op.tpc.srfs[2] == 0x1801u);
                }
            }
        }
        assert(ht_gu == 40u && ht_dn == 40u);

        // Verify delta-only Host-ECB patching produces bit-exact identical ECB bytes to full patch!
        Qwen4DirectSramLayout S8_w4{};
        assert(Qwen4DirectSramLayout::build(0x10000000ULL, kQwen4DirectG2TotalSramBytes, 8u, dims, S8_w4, nullptr, 0ULL, true));
        assert(S8_w4.validate());
        ::ge::CompiledChainImages img_delta{}, img_full{};
        assert(detail_ecb::build_synthetic_chain_ecb(ht_ops, img_delta));
        assert(detail_ecb::build_synthetic_chain_ecb(ht_ops, img_full));
        Qwen4PatchTable pt{};
        assert(detail_ecb::scan_ecb_image_for_patches(img_delta.tpc_img, img_delta.tpc_stat_chunks,
                                                      img_delta.tpc_eng_off_chunks, 24u,
                                                      img_delta.tpc_single_static, false, pt.tpc_sites));
        assert(detail_ecb::scan_ecb_image_for_patches(img_delta.mme_img, img_delta.mme_stat_chunks,
                                                      img_delta.mme_eng_off_chunks, 4u,
                                                      img_delta.mme_single_static, true, pt.mme_sites));
        assert(pt.total_sites() > 0u);

        Qwen4DirectDecodeEngine eng_ht;
        std::unordered_map<uint32_t, Qwen4MmeBank> b_ht;
        b_ht.emplace(8u, mb8);
        Qwen4DirectBackend bk_ht = Qwen4DirectBackend::make_cpu_mock();
        bk_ht.sram_base = 0x10000000ULL;
        bk_ht.sram_bytes = kQwen4DirectG2TotalSramBytes;
        std::string herr;
        assert(eng_ht.init(c_ht, dims, bk_ht, kb, b_ht, layers_bf16, ws_bf16, {8u}, &herr));
        assert(eng_ht.uses_moe_halftile_dedup());

        PatchedHostEcbChain ch_delta{};
        ch_delta.tpc_host_ptr = img_delta.tpc_img.data();
        ch_delta.mme_host_ptr = img_delta.mme_img.data();
        ch_delta.prepared.tpc_image_bytes = img_delta.tpc_img.size();
        ch_delta.prepared.mme_image_bytes = img_delta.mme_img.size();
        ch_delta.patches = pt;
        ch_delta.valid = true;

        std::vector<size_t> delta_counts;
        for (uint32_t step = 0u; step < 3u; ++step) {
            Qwen4StepRequest rs = req8_w4;
            rs.kv_pos = (step == 0u) ? 0u : (64u + step * 7u);
            rs.seq_len = (step == 0u) ? 8u : (72u + step * 7u);
            rs.has_initial_state = (step > 0u);
            const Qwen4PatchValues pv = eng_ht.build_step_patch_values(rs);
            size_t cnt_d = 0u, cnt_f = 0u;
            assert(ch_delta.patch(pv, &cnt_d));
            assert(pt.apply(img_full.tpc_img.data(), img_full.tpc_img.size(),
                            img_full.mme_img.data(), img_full.mme_img.size(), pv, &cnt_f, nullptr));
            assert(img_delta.tpc_img == img_full.tpc_img);
            assert(img_delta.mme_img == img_full.mme_img);
            delta_counts.push_back(cnt_d);
        }
        assert(delta_counts[0] == pt.total_sites());
        assert(delta_counts[1] > 0u && delta_counts[1] < delta_counts[0]);
        assert(delta_counts[2] == 0u);

        // 0-ULP Bit-Exact CPU Numerical Parity Test: Half-Tile Deduped GU + Inline VLM Quant Down vs Baseline!
        constexpr int R_NUM = 64;
        constexpr int N_INT = 512;
        constexpr int N_OUT = 2048;
        constexpr int NUM_W = 24;
        constexpr int NUM_E = 256;
        // Construct realistic R=64 route list with U=44 unique experts (m1, m2, m3, m4, m5) + 2 invalid routes.
        std::array<int, R_NUM> rexp{};
        std::array<int, R_NUM> rtok{};
        for (int r = 0; r < R_NUM; ++r) rtok[r] = r >> 3;
        int cur = 0;
        for (int i = 0; i < 5; ++i) rexp[cur++] = 7;   // m5 (tests >4 chunking!)
        for (int i = 0; i < 4; ++i) rexp[cur++] = 42;  // m4
        for (int i = 0; i < 3; ++i) rexp[cur++] = 99;  // m3
        for (int i = 0; i < 3; ++i) rexp[cur++] = 131; // m3
        for (int k = 0; k < 9; ++k) { rexp[cur++] = 10 + k * 5; rexp[cur++] = 10 + k * 5; } // 9x m2
        for (int k = 0; k < 29; ++k) rexp[cur++] = 150 + k; // 29x m1
        rexp[cur++] = -1;  // invalid expert
        rexp[cur++] = 300; // out-of-range expert
        assert(cur == R_NUM);

        auto to_bf16_rhne = [](float v) -> uint16_t {
            uint32_t u = 0u;
            std::memcpy(&u, &v, 4u);
            const uint32_t lsb = (u >> 16u) & 1u;
            u += 0x7FFFu + lsb;
            return static_cast<uint16_t>(u >> 16u);
        };
        auto bf16_to_f32 = [](uint16_t b) -> float {
            const uint32_t u = static_cast<uint32_t>(b) << 16u;
            float f = 0.0f;
            std::memcpy(&f, &u, 4u);
            return f;
        };
        // Exact deterministic FP32 SwiGLU test rows with outliers, negatives, and small values.
        std::vector<float> swiglu_f32(R_NUM * N_INT, 0.0f);
        uint32_t rng = 0x13579BDFu;
        auto next_f = [&]() -> float {
            rng = rng * 1664525u + 1013904223u;
            const float u = static_cast<float>(static_cast<int32_t>(rng)) * (1.0f / 2147483648.0f);
            return (rng & 31u) == 0u ? (u * 350.0f) : (u * 4.0f);
        };
        for (int r = 0; r < R_NUM; ++r) {
            if (rexp[r] < 0 || rexp[r] >= NUM_E) continue;
            for (int c = 0; c < N_INT; ++c) swiglu_f32[r * N_INT + c] = next_f();
        }

        // Baseline: full-row absmax -> sc -> isc -> quantize -> down
        std::vector<uint16_t> base_q(R_NUM * N_INT, 0u);
        std::vector<float>    base_sc(R_NUM, 1.0e-12f);
        for (int r = 0; r < R_NUM; ++r) {
            if (rexp[r] < 0 || rexp[r] >= NUM_E) continue;
            float rmax = 0.0f;
            for (int c = 0; c < N_INT; ++c) rmax = std::max(rmax, std::fabs(swiglu_f32[r * N_INT + c]));
            const float sc = std::max(rmax * (1.0f / 240.0f), 1.0e-12f);
            const float isc = 1.0f / sc;
            base_sc[r] = sc;
            for (int c = 0; c < N_INT; ++c) {
                const float cl = std::min(std::max(swiglu_f32[r * N_INT + c] * isc, -240.0f), 240.0f);
                base_q[r * N_INT + c] = to_bf16_rhne(cl);
            }
        }

        // Wave-4 Half-Tile Deduped simulation (exact worker LPT schedule + write-once check!)
        std::vector<float>    ht_mid(R_NUM * N_INT, -999.0f);
        std::vector<float>    ht_hmax(R_NUM * 2, -999.0f);
        std::vector<int>      gu_writes(R_NUM * 2, 0);
        std::vector<uint16_t> ht_dn_q(R_NUM * N_INT, 0u);
        std::vector<float>    ht_dn_sc(R_NUM, 0.0f);
        std::vector<int>      dn_writes(R_NUM * 4, 0);

        for (int w = 0; w < NUM_W; ++w) {
            std::array<int, NUM_E> eidx{}; eidx.fill(-1);
            std::array<int, R_NUM> uexp{}, ucnt{}, uhead{}, utail{}, rnext{};
            int num_u = 0, inv_rem = 0;
            for (int r = 0; r < R_NUM; ++r) {
                const int e = rexp[r];
                if (e < 0 || e >= NUM_E) {
                    rnext[r] = -1;
                    if (inv_rem == w) {
                        for (int nt = 0; nt < 2; ++nt) {
                            for (int c = 0; c < 256; ++c) ht_mid[r * N_INT + nt * 256 + c] = 0.0f;
                            ht_hmax[r * 2 + nt] = 0.0f;
                            gu_writes[r * 2 + nt]++;
                        }
                    }
                    inv_rem = (inv_rem + 1) % NUM_W;
                    continue;
                }
                const int f = eidx[e];
                rnext[r] = -1;
                if (f >= 0) { rnext[utail[f]] = r; utail[f] = r; ucnt[f]++; }
                else { uexp[num_u] = e; ucnt[num_u] = 1; uhead[num_u] = utail[num_u] = r; eidx[e] = num_u++; }
            }
            int out_i = 0;
            for (int bkt = 0; bkt < 3; ++bkt) {
                for (int u = 0; u < num_u; ++u) {
                    const int c = ucnt[u];
                    const bool take = (bkt == 0) ? (c >= 4) : ((bkt == 1) ? (c >= 2 && c <= 3) : (c == 1));
                    if (take) utail[out_i++] = u;
                }
            }
            // GU phase: (u, nt in 0..1)
            int rem = 0;
            for (int ui = 0; ui < out_i; ++ui) {
                const int u = utail[ui];
                for (int nt = 0; nt < 2; ++nt) {
                    if (rem == w) {
                        int cr = uhead[u];
                        while (cr >= 0) {
                            float hm = 0.0f;
                            for (int c = 0; c < 256; ++c) {
                                const float y = swiglu_f32[cr * N_INT + nt * 256 + c];
                                ht_mid[cr * N_INT + nt * 256 + c] = y;
                                hm = std::max(hm, std::fabs(y));
                            }
                            ht_hmax[cr * 2 + nt] = hm;
                            gu_writes[cr * 2 + nt]++;
                            cr = rnext[cr];
                        }
                    }
                    rem = (rem + 1) % NUM_W;
                }
            }
        }
        // Verify GU wrote EVERY (route, half_tile) EXACTLY ONCE!
        for (int i = 0; i < R_NUM * 2; ++i) assert(gu_writes[i] == 1);

        // Down phase: (u, ct in 0..3)
        int max_dn_items = 0;
        for (int w = 0; w < NUM_W; ++w) {
            std::array<int, NUM_E> eidx{}; eidx.fill(-1);
            std::array<int, R_NUM> uexp{}, ucnt{}, uhead{}, utail{}, rnext{};
            int num_u = 0, inv_rem = 0;
            for (int r = 0; r < R_NUM; ++r) {
                const int e = rexp[r];
                if (e < 0 || e >= NUM_E) {
                    rnext[r] = -1;
                    if (inv_rem == w) {
                        for (int ct = 0; ct < 4; ++ct) dn_writes[r * 4 + ct]++;
                        ht_dn_sc[r] = 1.0e-12f;
                    }
                    inv_rem = (inv_rem + 1) % NUM_W;
                    continue;
                }
                const int f = eidx[e];
                rnext[r] = -1;
                if (f >= 0) { rnext[utail[f]] = r; utail[f] = r; ucnt[f]++; }
                else { uexp[num_u] = e; ucnt[num_u] = 1; uhead[num_u] = utail[num_u] = r; eidx[e] = num_u++; }
            }
            int out_i = 0;
            for (int bkt = 0; bkt < 3; ++bkt) {
                for (int u = 0; u < num_u; ++u) {
                    const int c = ucnt[u];
                    const bool take = (bkt == 0) ? (c >= 4) : ((bkt == 1) ? (c >= 2 && c <= 3) : (c == 1));
                    if (take) utail[out_i++] = u;
                }
            }
            int rem = 0, my_items = 0;
            for (int ui = 0; ui < out_i; ++ui) {
                const int u = utail[ui];
                for (int ct = 0; ct < 4; ++ct) {
                    if (rem == w) {
                        ++my_items;
                        int cr = uhead[u];
                        while (cr >= 0) {
                            const float rmax = std::max(ht_hmax[cr * 2 + 0], ht_hmax[cr * 2 + 1]);
                            const float sc = std::max(rmax * (1.0f / 240.0f), 1.0e-12f);
                            const float isc = 1.0f / sc;
                            if (ct == 0) {
                                ht_dn_sc[cr] = sc;
                                for (int c = 0; c < N_INT; ++c) {
                                    const float cl = std::min(std::max(ht_mid[cr * N_INT + c] * isc, -240.0f), 240.0f);
                                    ht_dn_q[cr * N_INT + c] = to_bf16_rhne(cl);
                                }
                            }
                            dn_writes[cr * 4 + ct]++;
                            cr = rnext[cr];
                        }
                    }
                    rem = (rem + 1) % NUM_W;
                }
            }
            max_dn_items = std::max(max_dn_items, my_items);
        }
        for (int i = 0; i < R_NUM * 4; ++i) assert(dn_writes[i] == 1);
        size_t ulp_diffs = 0u;
        for (int r = 0; r < R_NUM; ++r) {
            if (ht_dn_sc[r] != base_sc[r]) ++ulp_diffs;
            for (int c = 0; c < N_INT; ++c) {
                if (ht_dn_q[r * N_INT + c] != base_q[r * N_INT + c]) ++ulp_diffs;
            }
        }
        (void)bf16_to_f32;
        (void)N_OUT;
        assert(ulp_diffs == 0u);
        assert(max_dn_items <= 8); // At U=44, max_dn_items = ceil(176/24) = 8 (2.0 MiB/TPC vs 2.75 MiB!)
        std::printf("[TEST] %-22s PASS (ops=%zu==%zu, gu=%zu dn=%zu, delta_patch=%zu->%zu, max_dn_items=%d, 0-ULP diffs=%zu)\n",
                    "w4_htdedup_parity", n_ht, n_base, ht_gu, ht_dn, delta_counts[0], delta_counts[1],
                    max_dn_items, ulp_diffs);
    }

    std::printf("[PASS] ALL QWEN4 ROOF W1+W2A+W2B+W3+W4 CPU TESTS PASSED (100%%)!\n");
    std::fflush(stdout);
    return 0;
}
