// SPDX-License-Identifier: Apache-2.0
#include "../tools/banz_qwen4_direct_decode.hpp"
#include <cassert>
#include <iostream>

using namespace banz::qwen4;

static Qwen4MmeBank bank(uint32_t rows) {
    Qwen4MmeBank m{};
    for (auto* t : {&m.hc_w_down, &m.hc_w_up, &m.hc_w_inj, &m.ple_key, &m.ple_val,
                    &m.gdn_qkvz, &m.gdn_ab, &m.gdn_out, &m.qsa_q, &m.qsa_kv, &m.qsa_o,
                    &m.router, &m.sh_gate_up, &m.sh_down, &m.lm_head}) {
        t->key.m = rows;
        t->key.k = t->key.n = 128;
        t->dwords[0] = 1;
    }
    return m;
}

int main() {
    constexpr uint64_t va = 0x10000000ULL;
    Qwen4KernelBank k{};
    uint64_t address = va;
    for (auto* e : {&k.embedding_lookup, &k.hc_ops, &k.mega_post_f8, &k.gdn_mega_24tpc,
                    &k.megafused_norm_rope_f8, &k.kv_quant_idx, &k.splitkv_int4, &k.sigmoid_mul,
                    &k.ple_gate, &k.ple_conv1d_d3, &k.router_topk_fast, &k.slim_swiglu_f8,
                    &k.swiglu_bf16, &k.prmoe_gu_swiglu_fp8, &k.prmoe_f8mac_fast})
        e->hbm_va = (address += 4096);

    Qwen4WorkspaceVas w{};
    w.final_hc = {va, va, va, va};
    w.ple_w = {va, va, va, va, va, va};
    w.embed_tokens_va = w.lm_head_w_va = w.rope_table_va = w.ple_conv_state_va = va;
    w.token_ids_va = w.ple_emb_va = w.positions_va = w.seq_lens_va = w.slot_ids_va = va;
    w.gdn_query_start_va = w.gdn_cache_idx_va = w.gdn_has_init_va = w.gdn_cow_dummy_va = va;
    w.route_tok_const_va = w.logits_dst_va = w.dummy_va = va;
    w.ple_save_va = w.tap_va = w.conv_table_va = w.ssm_table_va = va;
    Qwen4DirectDims d{};
    d.max_batch = 8;
    d.cow_stride = 16;
    d.conv_cow_slots = 128;
    std::vector<Qwen4LayerWeights> layers(d.num_layers);
    for (uint32_t i = 0; i < layers.size(); ++i) {
        auto& l = layers[i];
        l.attn_hc = l.mlp_hc = w.final_hc;
        l.is_qsa = Qwen4Topology::is_qsa_layer(i);
        l.qsa_q_va = l.qsa_k_va = l.qsa_v_va = l.qsa_q_norm_va = l.qsa_k_norm_va = l.qsa_o_va = va;
        l.qsa_k_int4_va = l.qsa_v_int4_va = l.qsa_k_scale_va = l.qsa_v_scale_va = va;
        l.gdn_qkvz_va = l.gdn_ab_va = l.gdn_conv_w_va = l.gdn_a_log_va = l.gdn_dt_bias_va = va;
        l.gdn_norm_va = l.gdn_out_va = l.gdn_conv_state_a_va = l.gdn_ssm_state_va = l.conv_cow_va = va;
        l.router_w_va = l.sh_gate_up_va = l.sh_down_va = l.sh_expert_gate_va = va;
        l.w_gate_up_f8_va = l.s_gate_up_f32_va = l.w_down_f8_va = l.s_down_f32_va = va;
    }
    unsigned launches = 0, expected = 0, checked = 0;
    auto backend = Qwen4DirectBackend::make_cpu_mock(
        [&](const auto&, double, auto*) { ++launches; return true; });
    auto compile = backend.compile_fn;
    backend.compile_fn = [&](const auto& ops, const auto& opts, auto& out, auto* err) {
        if (expected) {
            unsigned state_ops = 0;
            for (const auto& op : ops) {
                const auto& t = op.tpc;
                if (t.kernel_text_hbm_va == k.gdn_mega_24tpc.hbm_va) {
                    assert(t.grid_size[2] == expected && t.tensors[2].dim_2_size == expected);
                    ++state_ops;
                } else if (t.kernel_text_hbm_va == k.kv_quant_idx.hbm_va) {
                    assert(t.tensors[1].dim_0_size == expected);
                    ++state_ops;
                } else if (t.kernel_text_hbm_va == k.ple_conv1d_d3.hbm_va) {
                    assert(t.grid_size[1] == expected && t.tensors[2].dim_2_size == expected);
                    ++state_ops;
                }
                if (op.mme_tmpl) assert(op.mme_tmpl->key.m == 8);
            }
            assert(state_ops == 30 + 2 * 10 + 1);
            ++checked;
        }
        return compile(ops, opts, out, err);
    };
    Qwen4DirectConfig cfg{};
    cfg.enabled = cfg.use_qsa_sparse_idx = true;
    Qwen4DirectDecodeEngine engine;
    std::string error;
    if (!engine.init(cfg, d, backend, k, {{8, bank(8)}}, layers, w, {8}, &error)) {
        std::cerr << error << '\n';
        return 1;
    }
    Qwen4StepRequest r{};
    r.bucket_rows = r.active_rows = r.tokens_per_sequence = 8;
    r.capture_taps = r.is_spec_verify = true;
    r.slot_ids_va = va;
    Qwen4StepStats stats{};
    for (unsigned end : {8u, 2048u, 2049u}) {
        r.seq_len = end;
        r.kv_pos = end - 1;
        r.requires_host_sparse = verify_needs_sparse_index(cfg.use_qsa_sparse_idx, end, d.qsa_idx_topk);
        assert(engine.try_step(r, &stats, &error) == (end <= 2048));
        assert(error.empty());
    }
    assert(launches == 2 && stats.chains_submitted == 1 && stats.host_breaks == 0);
    assert(!verify_needs_sparse_index(false, 2049, 2048));
    constexpr float stale_scale = 0.03125f;
    for (bool direct : {true, false, true}) {
        const float scale = read_fp8_scales(true, direct) ? stale_scale : 1.0f;
        assert(16.0f * scale == (direct ? 16.0f : 0.5f));
        assert(!read_fp8_scales(false, direct));
    }
    r = {};
    r.seq_len = 2;
    r.kv_pos = 1;
    for (unsigned live : {3u, 5u, 6u, 7u}) {
        expected = live;
        r.bucket_rows = engine.decode_bucket(live);
        r.dummy_slot_mask = (1ULL << 8) - (1ULL << live);
        r.active_rows = live_prefix_rows(8, r.dummy_slot_mask);
        assert(r.active_rows == live && engine.try_step(r, &stats, &error));
    }
    assert(checked == 4 && launches == 6);
    for (uint64_t mask : {0x04ULL, 0xffULL, 0x100ULL, 0xc0ULL}) {
        r.dummy_slot_mask = mask;
        assert(!engine.try_step(r, &stats, &error) && error.empty());
    }
    assert(launches == 6);
    assert(serial_prefill_tail(true, 12, 0, 256));
    assert(serial_prefill_tail(true, 1037, 1024, 256));
    assert(!serial_prefill_tail(false, 12, 0, 256));
    assert(!serial_prefill_tail(true, 1300, 1024, 256));
    assert(!serial_prefill_tail(true, 12, 12, 256));
    assert(!serial_prefill_tail(true, 12, 13, 256));

    for (auto* e : {&k.hc_act, &k.hc_mean, &k.hc_post_norm, &k.moe_epilogue,
                    &k.paired_down, &k.dedup_t8, &k.hc_pre_mix_t8})
        e->hbm_va = (address += 4096);
    w.greedy_sampler = [](uint32_t) {
        ge::TpcLaunchParams p{};
        p.kernel_text_hbm_va = 0x20000000;
        p.srfs.resize(11);
        return p;
    };
    w.final_hc.w_up_t = va;
    for (auto& l : layers) {
        l.attn_hc.w_up_t = l.mlp_hc.w_up_t = va;
        l.attn_hc.w_inj = l.mlp_hc.w_inj = va + 2ULL * d.hidden4 * d.hc_lowrank;
        l.qsa_qkv_fused_va = l.gdn_qkvz_ab_va = va;
        l.qsa_k_va = l.qsa_q_va + 2ULL * d.qsa_qg_dim * d.hidden_size;
        l.qsa_v_va = l.qsa_k_va + 2ULL * d.qsa_kv_dim * d.hidden_size;
        l.sh_gate_up_va = va + 2ULL * d.hidden_size * d.moe_num_experts;
    }
    const auto packed_bank = [&](unsigned n) {
        auto m = bank(n);
        const auto join = [&](auto& tmpl, unsigned width, unsigned out) {
            tmpl = m.router;
            tmpl.key.k = width;
            tmpl.key.n = out;
        };
        join(m.gdn_qkvz_ab, d.hidden_size, d.gdn_qkvz_dim + d.gdn_ab_dim);
        join(m.qsa_qkv_fused, d.hidden_size, d.qsa_qg_dim + 2 * d.qsa_kv_dim);
        join(m.router_shared, d.hidden_size, d.moe_num_experts + 2 * d.shared_inter);
        join(m.hc_down_inj, d.hidden4, d.hc_lowrank + d.hc_mult);
        join(m.tap_projection, 5 * d.hidden_size, d.hidden_size);
        return m;
    };
    auto addr = [](const auto& z) { return (uint64_t(z.base_addr_high) << 32) | z.base_addr_low; };
    assert(!cfg.use_hc_pre_mix_t8 && cfg.dedup_moe && cfg.async_d2);
    const auto set_modes = [](const char* tiled, const char* dedup, const char* async) {
        ::setenv("BANZ_QWEN4_DD_PREMIX_T8", tiled, 1);
        ::setenv("BANZ_QWEN4_DD_DEDUP_MOE", dedup, 1);
        ::setenv("BANZ_QWEN4_DD_ASYNC_D2", async, 1);
        return Qwen4DirectConfig::from_env();
    };
    auto toggled = set_modes("1", "0", "0");
    assert(toggled.use_hc_pre_mix_t8 && !toggled.dedup_moe && !toggled.async_d2);
    toggled = set_modes("0", "1", "1");
    assert(!toggled.use_hc_pre_mix_t8 && toggled.dedup_moe && toggled.async_d2);
    for (unsigned n : {1u, 2u, 8u, 16u, 24u, 32u}) {
        Qwen4StepRequest req{};
        req.bucket_rows = req.active_rows = req.seq_len = n;
        req.kv_pos = n - 1;
        req.greedy = true;
        req.is_spec_verify = req.capture_taps = n != 1;
        req.tokens_per_sequence = n > 16 ? 4 : n;
        req.slot_ids_va = va;
        Qwen4DirectSramLayout layout{};
        assert(Qwen4DirectSramLayout::build(0x1000FFFFFD000000ULL, kQwen4DirectG2TotalSramBytes,
                                             n, d, layout, nullptr, 0, false));
        auto mb = packed_bank(n);
        auto mode = cfg;
        auto kernels = k;
        auto build = [&] {
            return detail_dag::build_full_decode_chain_ops(n, d, mode, layout, kernels, mb, layers, w, req);
        };
        auto count = [](const auto& ops, const auto& kernel) {
            return std::count_if(ops.begin(), ops.end(), [&](const auto& op) {
                return op.tpc.kernel_text_hbm_va == kernel.hbm_va;
            });
        };
        auto ops = build();
        assert(count(ops, k.prmoe_gu_swiglu_fp8) == 40 && count(ops, k.router_topk_fast) == 40);
        assert(count(ops, k.hc_post_norm) == 40 && count(ops, k.hc_mean) == 81);
        assert(count(ops, k.paired_down) == (n >= 2 && n < 16 ? 40 : 0));
        assert(count(ops, k.dedup_t8) == (n >= 16 ? 40 * ((n + 15) / 16) : 0));
        assert(count(ops, k.moe_epilogue) == (n > 1 ? 40 : 0));
        unsigned slices = 0, mask = 0;
        uint64_t mid = 0;
        for (const auto& op : ops) {
            const auto& p = op.tpc;
            auto is = [&](auto& e) { return p.kernel_text_hbm_va == e.hbm_va; };
            if (is(k.prmoe_gu_swiglu_fp8)) {
                assert(!p.small_vlm && p.srfs[0] == n * 8 && p.srfs[3] == 1);
                assert(p.tensors[2].dim_2_size == d.moe_num_experts);
                mid = addr(p.tensors[6]);
            } else if (is(k.paired_down)) {
                assert(!p.small_vlm && p.grid_size[0] == 4 && p.grid_size[1] == 8 * n && !p.srfs[5]);
                assert(p.box_size[1] == (8 * n + 5) / 6);
                assert(p.srfs[7] == 1 && addr(p.tensors[0]) == mid);
            } else if (is(k.dedup_t8)) {
                unsigned start = slices++ * 128;
                assert(p.srfs[0] == std::min(128u, n * 8 - start) && p.srfs[5] == 0x320);
                assert(p.grid_size[0] == 8 && p.grid_size[1] == 3 && !p.small_vlm);
                assert(addr(p.tensors[0]) == mid + start * 512);
                assert(addr(p.tensors[3]) == layout.topk_ids + start * 4);
                assert(addr(p.tensors[6]) == layout.routed_dn_out + start * 4096);
                mask |= 1u << op.signal_sob_slot;
            } else if (is(k.moe_epilogue)) {
                assert((op.wait_sob_mask & mask) == mask && p.tensors[6].dim_1_stride == 260);
                slices = mask = 0;
            } else if (is(k.gdn_mega_24tpc)) {
                assert(p.tensors[0].dim_1_stride == 12352 && p.tensors[5].dim_1_stride == 12352);
                assert(addr(p.tensors[5]) == addr(p.tensors[0]) + 24576);
            } else if (is(k.sigmoid_mul)) {
                assert(p.tensors[1].dim_1_stride == 9216);
            } else if (is(k.kv_quant_idx)) {
                assert(addr(p.tensors[0]) == layout.qsa_k || p.tensors[0].dim_1_stride == 9216);
            } else if (is(k.router_topk_fast)) {
                assert(p.tensors[0].dim_1_stride == 1280 && p.srfs.size() == 8);
            }
        }
        const auto mme = std::count_if(ops.begin(), ops.end(), [](auto& op) { return op.mme_tmpl; });
        if (n == 8) assert(ops.size() < 1050);
        mode.use_hc_pre_mix_t8 = true;
        auto tiled = build();
        assert(count(tiled, k.hc_pre_mix_t8) == (n > 1 ? 81 : 0));
        unsigned taps = 0;
        for (auto& op : tiled) {
            auto& p = op.tpc;
            if (p.kernel_text_hbm_va != k.hc_pre_mix_t8.hbm_va || !p.srfs[3]) continue;
            assert(p.tensors[4].dim_1_stride == 10240 && addr(p.tensors[4]) == va + 4096 * taps);
            ++taps;
        }
        assert(taps == (n > 1 ? 5 : 0));
        if (n == 1 || n == 8 || n == 32)
            std::cout << n << " rows " << ops.size() << " ops " << mme << " mme "
                      << ops.size() - mme << " tpc, optional tiled " << tiled.size() << std::endl;
        mode = cfg;
        mode.dedup_moe = false;
        auto paired = build();
        assert(count(paired, k.paired_down) == (n > 1 ? 40 : 0));
        kernels.paired_down = kernels.dedup_t8 = kernels.hc_pre_mix_t8 = {};
        mode.dedup_moe = mode.use_hc_pre_mix_t8 = true;
        mb = bank(n);
        auto fallback = build();
        assert(count(fallback, k.prmoe_f8mac_fast) == 40 && count(fallback, k.hc_mean) == 81);
        if (n != 8 && n != 32) continue;
        assert(fallback.size() > ops.size());
        kernels = k;
        mode = cfg;
        mb = packed_bank(n);
        w.tap_weight = w.tap_projected = w.tap_normalized = va;
        for (auto& c : w.context) c = {va, va, va, va};
        w.context_norm = w.greedy_sampler;
        const auto key = req.chain_key();
        req.ingest_taps = true;
        assert(req.chain_key() != key);
        for (unsigned stores : {1u, 4u}) {
            w.context_store = [&, stores, n](unsigned i, unsigned rows, bool single) {
                assert(i < 5 && rows == n && single == (n == 8));
                return std::vector<ge::TpcLaunchParams>(stores, w.greedy_sampler(rows));
            };
            const auto in_chain = build();
            assert(in_chain.size() == ops.size() + 12 + 5 * stores);
            for (auto& op : in_chain) {
                assert(op.wait_before == ge::ChainBarrierMode::kNone);
                assert((op.wait_sob_mask >> 24) == 0);
                if (op.signal_after) assert(op.signal_sob_slot < (op.mme_tmpl ? 8 : 16));
            }
            Qwen4DirectDecodeEngine verify;
            auto cpu = Qwen4DirectBackend::make_cpu_mock();
            assert(verify.init(mode, d, cpu, kernels, {{1, packed_bank(1)}, {n, mb}}, layers, w, {1}, &error));
            assert(verify.supports_ingest(n) && verify.try_step(req, &stats, &error));
            assert(stats.op_count == in_chain.size() && stats.chains_submitted == 1 && !stats.host_breaks);
            std::cout << n << " rows, " << stores << " stores/layer, context included "
                      << in_chain.size() << " ops" << std::endl;
        }
    }
    unsigned waits = 0, sync = 0;
    std::vector<uint64_t> images;
    auto queue = Qwen4DirectBackend::make_cpu_mock([&](auto&, double, auto*) { ++sync; return true; });
    queue.ordered_async = true;
    queue.launch_async_fn = [&](const auto& chain, auto*) {
        images.push_back(chain.tpc_exec_dev_va);
        return true;
    };
    bool complete = true;
    queue.wait_chain_fn = [&](double, auto*) { ++waits; return complete; };
    Qwen4DirectDecodeEngine queued;
    assert(queued.init(cfg, d, queue, k, {{1, packed_bank(1)}}, layers, w, {1}, &error));
    r = {};
    r.bucket_rows = r.active_rows = r.seq_len = 1;
    assert(queued.enqueue_step(r, &stats, &error));
    r.logits_dst_va = r.token_ids_va = va + 4096;
    assert(queued.enqueue_step(r, &stats, &error));
    assert(images.size() == 2 && images[0] != images[1] && !waits);
    assert(!queued.enqueue_step(r, &stats, &error) && !error.empty());
    assert(queued.wait_steps(&error) && waits == 1);
    assert(queued.try_step(r, &stats, &error));
    ++r.seq_len;
    ++r.kv_pos;
    assert(queued.try_step(r, &stats, &error) && stats.total_patches == 0);
    r.logits_dst_va += 4096;
    assert(queued.try_step(r, &stats, &error) && stats.total_patches > 0);
    complete = false;
    assert(!queued.try_step(r, &stats, &error) && !error.empty());
    assert(!queued.try_step(r, &stats, &error) && images.size() == 6 && !sync);
    complete = true;
    cfg.async_d2 = false;
    assert(queued.init(cfg, d, queue, k, {{1, packed_bank(1)}}, layers, w, {1}, &error));
    assert(queued.try_step(r, &stats, &error) && sync == 1 && images.size() == 6);
    std::cout << "PASS: paired, tiled taps, dedup slices, fused projections, ingest, depth 2, short tails\n";
    std::cout << "PASS: verify 8/2048/2049, BF16/FP8 transitions, padded 3/5/6/7, invalid masks\n";
}
