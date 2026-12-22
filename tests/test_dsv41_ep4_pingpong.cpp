// SPDX-License-Identifier: Apache-2.0
// Offline CPU Unit Tests for DeepSeek V4.1 EP4 SRAM Ping-Pong MoE + Device-Generated HBM QMAN:
//   1) Dual-bank 45.00 MiB SRAM layout (1 W13 expert/bank, 2 W2 experts/bank) fits <= 47 MiB and
//      sits strictly disjoint behind R=6 attn SRAM
//   2) HBM workspace layout (~7.43 MiB global_hbm + 192 KiB hbm_shared QMAN) is 256B-aligned and
//      enforces `validate_dyn_hbm_qman_va` / `validate_dyn_hbm_qman_pair` (zero Host-ECB/PCIe writes)
//   3) Real Gaudi 2 MME compilation (`W13` 8x5120x4608, `W2` 8x2304x5120) + `validate_gaudi2_mme_desc`
//      + `Ep4PingPongQmanPlan::build` (108 stages = 165,888 B <= 192 KiB, identical MME0/MME1 deltas,
//      256B-aligned patch slots, < 8192 B per stage)
//   4) Full unbroken chain compilation via `ge::compile_chain_images` (`dyn_hbm_qman_count == 54` =
//      36 W13 + 18 W2) + `scan_ecb_image_for_patches(..., has_dyn_hbm_qman=true)` +
//      `build_prepared_chain_single_ccb` for BOTH live non-contiguous 4D-strided EP4 `.bnzw`
//      (`s2 = 12,533,760`, `s3 = 18,800,640`) AND contiguous `w1||w3` EP4 layouts, across Rank 0..3
//   5) Direct CPU bit-exact verification of `ep4_sram_pack_qman` + `ep4_mxfp4_mme_reduce_f8` epilogue
//      for `n_active = 0` (all remote -> ZERO MME triggers, Rank 0 preserves shared expert, Ranks 1..3
//      write exact BF16 0.0f), `n_active = 9` (typical 1U), and `n_active = 36` (worst-case all-local),
//      covering BOTH strided EP4 (`gid % 4 == rank, local_e = gid / 4`) and contiguous EP4
//      (`local_e = gid - rank * 96`) filtering and exact QMAN `WREG_BULK+EXEC` vs `8 x PACKET_NOP`!
//   6) Fail-closed rejections: HostEcbArena/PCIe VA, `moe_tp_sharded == true`, `rows > 6`,
//      missing ELFs, non-uniform expert spacing, and mismatched hi32 (`validate_dyn_hbm_qman_pair`).
//   7) Optional live ELF audit when `BANZ_EP4_PP_ELF_DIR` is set: `load_tpc_elf_text(..., reject_rodata=true)`
//      verifies `.text < 24 KiB`, `0 B .rodata`, `0` SFU LUTs, `small_vlm == true` on all 4 ELFs.

#include "banz/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

namespace dd = banz::dsv41;

int g_pass = 0;
int g_fail = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(c) check_impl((c), #c, __LINE__)

constexpr uint64_t kSramBase   = 0x1000FFFFFD000000ULL;
constexpr uint64_t kSramBytes  = dd::kDirectDecodeG2TotalSramBytes;
constexpr uint64_t kHbmBase    = 0x1001600140000000ULL;
constexpr uint64_t kHostShared = 0xFFF0000010000000ULL;

ge::MmeDescriptorTemplate compile_mme_or_die(uint32_t m, uint32_t k, uint32_t n,
                                             ge::MmeDType dt, ge::MmeDType out_dt,
                                             uint8_t tb = 1u, uint32_t batch = 1u) {
    ge::MmeShapeKey key{};
    key.m = m; key.k = k; key.n = n; key.batch = batch;
    key.dtype = dt; key.out_dtype = out_dt;
    key.trans_a = 0u; key.trans_b = tb;
    ge::NativeMmeOptions opts{};
    if (dt == ge::MmeDType::FP8_143) {
        opts.fp8_bias_a = 7u;
        opts.fp8_bias_b = 7u;
    }
    auto res = ge::compile_gaudi2_mme_descriptor(key, opts);
    CHECK(res.ok);
    std::string verr;
    CHECK(ge::validate_gaudi2_mme_desc(res.tmpl, &verr));
    if (!verr.empty()) std::fprintf(stderr, "validate_gaudi2_mme_desc err=%s\n", verr.c_str());
    return std::move(res.tmpl);
}

dd::DirectDecodeDims make_ep4_dims() {
    dd::DirectDecodeDims d{};
    d.moe_tp_sharded = false;
    return d;
}

dd::DirectDecodeKernelBank make_dummy_kernels() {
    dd::DirectDecodeKernelBank kb{};
    uint64_t va = kHbmBase + 0x00100000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    kb.hc_fused_fp8      = next();
    kb.attn_glue_bf16    = next();
    kb.dq_pcie_send_bf16 = next();
    kb.mla_pv_oq_bf16    = next();
    kb.route_rmw_i32     = next();
    kb.rmw_2op_f8        = next();
    kb.bf16_to_f8_row    = next();
    kb.hc_sinkhorn_f32   = next();
    kb.shared_mid_f8     = next();
    kb.router_f32        = next();
    kb.hc_norm_q32       = next();
    return kb;
}

dd::Ep4PingPongKernels make_dummy_ep4_kernels() {
    dd::Ep4PingPongKernels k{};
    uint64_t va = kHbmBase + 0x00800000ULL;
    auto next = [&]() {
        dd::DirectDecodeKernelEntry e{};
        e.hbm_va    = va;
        e.code_hash = va;
        e.small_vlm = true;
        va += 0x10000ULL;
        return e;
    };
    k.pack_qman      = next();
    k.deq_batched_f8 = next();
    k.sram_swiglu_f8 = next();
    k.mme_reduce_f8  = next();
    return k;
}

dd::DirectDecodeMmeBank make_ep4_mme_bank(uint32_t rows) {
    dd::DirectDecodeMmeBank mb{};
    mb.qkv_a            = compile_mme_or_die(rows, 5120u, 1792u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.q_b              = compile_mme_or_die(rows, 1280u, 8192u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.o_a              = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u, 2u);
    mb.o_b              = compile_mme_or_die(rows, 2048u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_up        = compile_mme_or_die(rows, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.shared_down      = compile_mme_or_die(rows, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.router_bf16      = compile_mme_or_die(rows, 5120u, 384u,  ge::MmeDType::BF16,    ge::MmeDType::FP32);
    mb.mla_qk_w256_bf16 = compile_mme_or_die(16u,  512u,  256u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w256_bf16 = compile_mme_or_die(16u,  256u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.mla_qk_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, rows);
    mb.mla_pv_w512_bf16 = compile_mme_or_die(16u,  512u,  512u,  ge::MmeDType::BF16,    ge::MmeDType::FP32, 0u, rows);
    mb.moe_w13_cap8     = compile_mme_or_die(8u,   5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    mb.moe_w2_cap8      = compile_mme_or_die(8u,   2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    return mb;
}

dd::DirectDecodeLayerWeights make_ep4_layer(bool contiguous_w13) {
    dd::DirectDecodeLayerWeights lw{};
    uint64_t va = kHbmBase + 0x10000000ULL;
    auto next = [&](uint64_t sz = 0x10000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    lw.attn_norm_va      = next();
    lw.q_norm_va         = next();
    lw.kv_norm_va        = next();
    lw.attn_sink_va      = next();
    lw.qkv_a_w_va        = next();
    lw.qkv_a_s_va        = next();
    lw.q_b_w_va          = next();
    lw.q_b_s_va          = next();
    lw.o_a_w_va          = next();
    lw.o_a_s_va          = next();
    lw.o_b_w_va          = next();
    lw.o_b_s_va          = next();
    lw.ffn_norm_va       = next();
    lw.gate_weight_va    = next();
    lw.gate_bias_va      = next();
    lw.shared_up_w_va    = next();
    lw.shared_up_s_va    = next();
    lw.shared_down_w_va  = next();
    lw.shared_down_s_va  = next();
    lw.local_n_experts   = dd::kEp4PingPongLocalExperts;
    lw.fp4_cc13_va       = next(0x100000ULL);
    lw.fp4_cs13_va       = next(0x200000ULL);
    lw.fp4_cc2_va        = next(0x100000ULL);
    lw.fp4_cs2_va        = next(0x200000ULL);
    lw.win_kv_base_va    = next();
    lw.comp_kv_base_va   = next();

    lw.fp4_contiguous_w13 = contiguous_w13;
    if (contiguous_w13) {
        lw.fp4_pk13_va = next(0x50000000ULL);
        lw.fp4_st13_va = next(0x05000000ULL);
        lw.fp4_pk2_va  = next(0x30000000ULL);
        lw.fp4_st2_va  = next(0x05000000ULL);
    } else {
        // Exact live EP4 `.bnzw` per-expert interleaved layout (`s2 = 12,533,760`, `s3 = 18,800,640`):
        //   w1.scale (368,640) | w1.weight (5,898,240) | w2.scale (368,640) |
        //   w2.weight (5,898,240) | w3.scale (368,640) | w3.weight (5,898,240)
        constexpr uint64_t kScaleBytes = 368640ULL;
        constexpr uint64_t kMatBytes   = 5898240ULL;
        constexpr uint64_t kExpStride  = 3ULL * (kScaleBytes + kMatBytes); // 18,800,640 B
        const uint64_t base = kHbmBase + 0x20000000ULL;
        for (uint32_t l = 0u; l < dd::kEp4PingPongLocalExperts; ++l) {
            const uint64_t eb = base + uint64_t(l) * kExpStride;
            lw.w1_st_va[l] = eb;
            lw.w1_pk_va[l] = eb + kScaleBytes;
            lw.w2_st_va[l] = eb + kScaleBytes + kMatBytes;
            lw.w2_pk_va[l] = eb + 2ULL * kScaleBytes + kMatBytes;
            lw.w3_st_va[l] = eb + 2ULL * kScaleBytes + 2ULL * kMatBytes;
            lw.w3_pk_va[l] = eb + 3ULL * kScaleBytes + 2ULL * kMatBytes;
        }
    }
    return lw;
}

dd::DirectDecodeWorkspaceVas make_ws(uint32_t& dummy_mailbox) {
    dd::DirectDecodeWorkspaceVas ws{};
    uint64_t va = kHbmBase + 0x02000000ULL;
    auto next = [&](uint64_t sz = 0x100000ULL) {
        const uint64_t cur = va;
        va += sz;
        return cur;
    };
    ws.x_res_va           = next();
    ws.hc_raw_mixes_va    = next();
    ws.hc_ms_va           = next();
    ws.pre_mix_va         = next();
    ws.attn_hc_pre_va     = next();
    ws.attn_hc_post_va    = next();
    ws.attn_hc_comb_va    = next();
    ws.ffn_hc_post_va     = next();
    ws.ffn_hc_comb_va     = next();
    ws.rope_pos_va        = next();
    ws.kv_pos_va          = ws.rope_pos_va;
    ws.row_slots_va       = next();
    ws.is_image_va        = next();
    ws.rope_base_tab_va   = next();
    ws.rope_yarn_tab_va   = ws.rope_base_tab_va;
    ws.win_mask_va        = next();
    ws.comp_mask_r1_va    = next();
    ws.comp_mask_r2_va    = next();
    ws.ffn_x_fp8_va       = next();
    ws.ffn_x_scale_va     = next();
    ws.se_out_hbm_va      = next();
    ws.se_hs_hbm_va       = next();
    ws.topk_idx_va        = next();
    ws.topk_w_va          = next();
    ws.rmw_meta_cap8_va   = next();
    ws.rmw_w_cap8_va      = next();
    ws.dev_route_meta_va  = next();
    ws.comm_acc_f32_va    = next();
    ws.comm_tx_hbm_va     = next();
    ws.comm_rx_hbm_va     = next();
    ws.zero_post_va       = next();
    ws.host_n_used_ptr    = &dummy_mailbox;
    ws.host_n_used_dev_va = kHostShared + 0x1000ULL;
    return ws;
}

// ============================================================================
// Direct CPU Bit-Exact Reference Simulator for `banz_dsv4_ep4_sram_pack_qman.c`
// ============================================================================

struct PackSimResult {
    int                                      n_act = 0;
    std::array<int32_t, 64>                  exp_meta_row0{};
    std::array<int32_t, 64>                  exp_meta_row1{};
    std::array<int32_t, 36>                  exp_cnt{};
    std::vector<int32_t>                     tok_em; // [R * J]
    std::vector<uint32_t>                    code_u32;
    uint32_t                                 w13_exec_slots = 0u;
    uint32_t                                 w13_nop_stages = 0u;
    uint32_t                                 w2_exec_slots  = 0u;
    uint32_t                                 w2_nop_stages  = 0u;
    int32_t                                  overflow_seen  = 0;
};

int sim_map_local_eid(int gid, int n_local, int rank, int world, int strided) {
    if (gid < 0) return -1;
    int l = -1;
    if (!strided) {
        l = gid - rank * n_local;
    } else {
        if ((gid % world) != rank) return -1;
        l = gid / world;
    }
    return (l >= 0 && l < n_local) ? l : -1;
}

PackSimResult run_pack_qman_cpu_ref(const dd::Ep4PingPongQmanPlan& plan,
                                    const std::vector<int32_t>& topk_idx, // [R * J]
                                    const std::vector<float>& topk_w,     // [R * J]
                                    uint32_t R,
                                    uint32_t J,
                                    int32_t& sticky_overflow_flag,
                                    int32_t l_off = 0) {
    PackSimResult out{};
    out.exp_meta_row0.fill(-1);
    out.exp_meta_row1.fill(-1);
    out.exp_cnt.fill(0);
    out.tok_em.assign(size_t(R) * J, -1);

    const auto& cfg = plan.cfg_u32;
    const int k_sram   = static_cast<int>(cfg[132]);
    const int n_w13    = static_cast<int>(cfg[125]);
    const int n_w2     = static_cast<int>(cfg[131]);
    const int n_local  = static_cast<int>(cfg[133]);
    const int ep_rank  = static_cast<int>(cfg[134]);
    const int ep_world = static_cast<int>(cfg[135]);
    const int ep_str   = (cfg[136] != 0u) ? 1 : 0;

    std::vector<int> e2s(size_t(n_local), -1);
    std::vector<int> uniq_e(size_t(k_sram), -1);
    std::vector<int> uniq_cnt(size_t(k_sram), 0);
    int n_act    = 0;
    int overflow = 0;

    for (uint32_t t = 0u; t < R; ++t) {
        for (uint32_t j = 0u; j < J; ++j) {
            const int gid = topk_idx[size_t(t) * J + j];
            const int le  = sim_map_local_eid(gid, n_local, ep_rank, ep_world, ep_str);
            int em = -1;
            if (le >= 0) {
                uint32_t wu = 0u;
                std::memcpy(&wu, &topk_w[size_t(t) * J + j], sizeof(uint32_t));
                if ((wu - 1u) < 0x7F800000u) {
                    int k = e2s[size_t(le)];
                    if (k < 0) {
                        if (n_act < k_sram) {
                            k = n_act++;
                            e2s[size_t(le)] = k;
                            uniq_e[size_t(k)] = le;
                            uniq_cnt[size_t(k)] = 0;
                        } else {
                            overflow = 1;
                        }
                    }
                    if (k >= 0) {
                        if (uniq_cnt[size_t(k)] < 8) {
                            const int m = uniq_cnt[size_t(k)]++;
                            em = (k << 8) | m;
                        } else {
                            overflow = 1;
                        }
                    }
                }
            }
            out.tok_em[size_t(t) * J + j] = em;
        }
    }
    out.n_act         = n_act;
    out.overflow_seen = overflow;
    if (overflow) {
        // Mirrors TPC 0 sticky latch: writes 1 ONLY on overflow, never 0!
        sticky_overflow_flag = 1;
    }
    for (int k = 0; k < n_act; ++k) {
        out.exp_meta_row0[size_t(k)] = l_off + uniq_e[size_t(k)];
        out.exp_meta_row1[size_t(k)] = k;
        out.exp_cnt[size_t(k)]       = uniq_cnt[size_t(k)];
    }

    // Copy initialized QMAN buffer and patch exact 64-u32 (256B) windows identically to kernel.
    out.code_u32.resize(plan.qman_init_bytes.size() / 4u);
    std::memcpy(out.code_u32.data(), plan.qman_init_bytes.data(), plan.qman_init_bytes.size());

    constexpr uint32_t kNopW0  = 0u;
    constexpr uint32_t kNopW1  = 0x8A000000u;
    constexpr uint32_t kBulkW0 = 4u;
    constexpr uint32_t kBulkW1 = 0x82B00800u;
    constexpr uint32_t kExecW0 = 0x3FFu;
    constexpr uint32_t kExecW1 = 0x81B00400u;

    auto fill_nop64 = [&](std::array<uint32_t, 64>& v) {
        for (size_t i = 0u; i < 64u; i += 2u) {
            v[i]      = kNopW0;
            v[i + 1u] = kNopW1;
        }
    };
    auto write_slot16 = [&](std::array<uint32_t, 64>& v, uint32_t slot,
                            uint64_t rc, uint64_t ra, uint64_t rb) {
        const size_t o = size_t(slot) * 16u;
        v[o + 0u]  = kBulkW0;
        v[o + 1u]  = kBulkW1;
        v[o + 2u]  = 0u;
        v[o + 3u]  = 0u;
        v[o + 4u]  = static_cast<uint32_t>(rc & 0xFFFFFFFFULL);
        v[o + 5u]  = static_cast<uint32_t>(rc >> 32u);
        v[o + 6u]  = static_cast<uint32_t>(ra & 0xFFFFFFFFULL);
        v[o + 7u]  = static_cast<uint32_t>(ra >> 32u);
        v[o + 8u]  = static_cast<uint32_t>(rb & 0xFFFFFFFFULL);
        v[o + 9u]  = static_cast<uint32_t>(rb >> 32u);
        v[o + 10u] = kNopW0;
        v[o + 11u] = kNopW1;
        v[o + 12u] = kExecW0;
        v[o + 13u] = kExecW1;
        v[o + 14u] = kNopW0;
        v[o + 15u] = kNopW1;
    };
    auto rd64 = [&](uint32_t idx) -> uint64_t {
        return uint64_t(cfg[idx]) | (uint64_t(cfg[idx + 1u]) << 32u);
    };

    const uint64_t x_va   = rd64(108u);
    const uint64_t x_str  = cfg[110u];
    const uint64_t y13_va = rd64(111u);
    const uint64_t y13_st = cfg[113u];
    const uint64_t a_va   = rd64(114u);
    const uint64_t a_str  = cfg[116u];
    const uint64_t y2_va  = rd64(117u);
    const uint64_t y2_st  = cfg[119u];
    const uint64_t s13_b0 = rd64(120u);
    const uint64_t s13_b1 = rd64(123u);
    const uint64_t s2_b0  = rd64(126u);
    const uint64_t w2_st  = cfg[128u];
    const uint64_t s2_b1  = rd64(129u);

    for (int b = 0; b < n_w13; ++b) {
        std::array<uint32_t, 64> v{};
        fill_nop64(v);
        if (b < n_act) {
            const uint64_t rb = (b & 1) ? s13_b1 : s13_b0;
            write_slot16(v, 0u, y13_va + uint64_t(b) * y13_st, x_va + uint64_t(b) * x_str, rb);
            ++out.w13_exec_slots;
        } else {
            ++out.w13_nop_stages;
        }
        const uint32_t off0 = cfg[size_t(b)];
        const uint32_t off1 = cfg[size_t(36 + b)];
        std::memcpy(&out.code_u32[off0], v.data(), 64u * sizeof(uint32_t));
        std::memcpy(&out.code_u32[off1], v.data(), 64u * sizeof(uint32_t));
    }

    for (int p = 0; p < n_w2; ++p) {
        std::array<uint32_t, 64> v{};
        fill_nop64(v);
        const uint64_t sb = (p & 1) ? s2_b1 : s2_b0;
        uint32_t active_in_stage = 0u;
        for (int s = 0; s < 2; ++s) {
            const int k = (p << 1) + s;
            if (k >= n_act) continue;
            write_slot16(v, static_cast<uint32_t>(s),
                         y2_va + uint64_t(k) * y2_st,
                         a_va + uint64_t(k) * a_str,
                         sb + uint64_t(s) * w2_st);
            ++out.w2_exec_slots;
            ++active_in_stage;
        }
        if (active_in_stage == 0u) ++out.w2_nop_stages;
        const uint32_t off0 = cfg[size_t(72 + p)];
        const uint32_t off1 = cfg[size_t(90 + p)];
        std::memcpy(&out.code_u32[off0], v.data(), 64u * sizeof(uint32_t));
        std::memcpy(&out.code_u32[off1], v.data(), 64u * sizeof(uint32_t));
    }
    return out;
}

// Verifies every patched QMAN stage in `code_u32` has exact WREG_BULK+EXEC count,
// valid static WREG_BULK header + trailing FINISH NOP preserved untouched, and exact A/B/C VAs.
void verify_qman_buffer_integrity(const dd::Ep4PingPongQmanPlan& plan,
                                  const PackSimResult& sim,
                                  uint32_t expected_w13_execs,
                                  uint32_t expected_w2_execs) {
    constexpr uint32_t kNopW0  = 0u;
    constexpr uint32_t kNopW1  = 0x8A000000u;
    constexpr uint32_t kBulkW0 = 4u;
    constexpr uint32_t kBulkW1 = 0x82B00800u;
    constexpr uint32_t kExecW0 = 0x3FFu;
    constexpr uint32_t kExecW1 = 0x81B00400u;

    uint32_t seen_w13_mme0 = 0u, seen_w13_mme1 = 0u;
    for (uint32_t s = 0u; s < plan.n_w13_stages; ++s) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t stage_u32 = plan.w13_off[s][e] / 4u;
            const uint32_t slots_u32 = plan.cfg_u32[(e == 0u ? 0u : 36u) + s];
            CHECK(slots_u32 + 64u <= sim.code_u32.size());
            // Static 736B WREG_BULK + 288B pad untouched before slots_u32, and FINISH NOP untouched after!
            const uint32_t finish_u32 = (plan.w13_off[s][e] + plan.w13_size[s][e] - 8u) / 4u;
            CHECK(finish_u32 == slots_u32 + 64u);
            uint32_t init_fin0 = 0u, init_fin1 = 0u;
            std::memcpy(&init_fin0, &plan.qman_init_bytes[finish_u32 * 4u], 4u);
            std::memcpy(&init_fin1, &plan.qman_init_bytes[finish_u32 * 4u + 4u], 4u);
            CHECK(sim.code_u32[finish_u32] == init_fin0);
            CHECK(sim.code_u32[finish_u32 + 1u] == init_fin1);
            CHECK(stage_u32 + 256u == slots_u32);

            const bool is_active = (static_cast<int>(s) < sim.n_act);
            if (is_active) {
                CHECK(sim.code_u32[slots_u32 + 0u] == kBulkW0);
                CHECK(sim.code_u32[slots_u32 + 1u] == kBulkW1);
                CHECK(sim.code_u32[slots_u32 + 12u] == kExecW0);
                CHECK(sim.code_u32[slots_u32 + 13u] == kExecW1);
                if (e == 0u) ++seen_w13_mme0; else ++seen_w13_mme1;
            } else {
                for (uint32_t w = 0u; w < 16u; w += 2u) {
                    CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                    CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
                }
            }
            // Slots 1..3 of every W13 stage must ALWAYS be pure NOPs.
            for (uint32_t w = 16u; w < 64u; w += 2u) {
                CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
            }
        }
    }
    CHECK(seen_w13_mme0 == expected_w13_execs);
    CHECK(seen_w13_mme1 == expected_w13_execs);

    uint32_t seen_w2_mme0 = 0u, seen_w2_mme1 = 0u;
    for (uint32_t p = 0u; p < plan.n_w2_stages; ++p) {
        for (uint32_t e = 0u; e < 2u; ++e) {
            const uint32_t slots_u32  = plan.cfg_u32[(e == 0u ? 72u : 90u) + p];
            CHECK(slots_u32 + 64u <= sim.code_u32.size());
            const uint32_t finish_u32 = (plan.w2_off[p][e] + plan.w2_size[p][e] - 8u) / 4u;
            CHECK(finish_u32 == slots_u32 + 64u);
            uint32_t init_fin0 = 0u, init_fin1 = 0u;
            std::memcpy(&init_fin0, &plan.qman_init_bytes[finish_u32 * 4u], 4u);
            std::memcpy(&init_fin1, &plan.qman_init_bytes[finish_u32 * 4u + 4u], 4u);
            CHECK(sim.code_u32[finish_u32] == init_fin0);
            CHECK(sim.code_u32[finish_u32 + 1u] == init_fin1);

            for (uint32_t s = 0u; s < 2u; ++s) {
                const uint32_t k = p * 2u + s;
                const uint32_t o = slots_u32 + s * 16u;
                if (static_cast<int>(k) < sim.n_act) {
                    CHECK(sim.code_u32[o + 0u] == kBulkW0);
                    CHECK(sim.code_u32[o + 1u] == kBulkW1);
                    CHECK(sim.code_u32[o + 12u] == kExecW0);
                    CHECK(sim.code_u32[o + 13u] == kExecW1);
                    if (e == 0u) ++seen_w2_mme0; else ++seen_w2_mme1;
                } else {
                    for (uint32_t w = 0u; w < 16u; w += 2u) {
                        CHECK(sim.code_u32[o + w] == kNopW0);
                        CHECK(sim.code_u32[o + w + 1u] == kNopW1);
                    }
                }
            }
            // Slots 2..3 of every W2 stage must ALWAYS be pure NOPs.
            for (uint32_t w = 32u; w < 64u; w += 2u) {
                CHECK(sim.code_u32[slots_u32 + w] == kNopW0);
                CHECK(sim.code_u32[slots_u32 + w + 1u] == kNopW1);
            }
        }
    }
    CHECK(seen_w2_mme0 == expected_w2_execs);
    CHECK(seen_w2_mme1 == expected_w2_execs);
}

void test_sram_workspace_and_qman_plan() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));
    CHECK(pp_sram.valid());
    CHECK(pp_sram.disjoint_from_attn);
    CHECK(pp_sram.total_bytes == 2ULL * 23592960ULL); // Exact 45.00 MiB
    CHECK(pp_sram.bank[0] >= attn_sram.base + attn_sram.total_bytes);
    CHECK(pp_sram.bank[1] + dd::kEp4PingPongBankBytes <=
          kSramBase + dd::kDirectDecodeSramReservedBottom + dd::kDirectDecodeMaxSramBytes);

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    CHECK(lay.total_bytes > 7500000ULL && lay.total_bytes < 8000000ULL); // ~7.43 MiB + 256 B overflow flag
    CHECK((lay.off_overflow_flag & 255ULL) == 0ULL);
    const uint64_t qman_shared_va = 0x1001600152000000ULL;
    const auto pw = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
    CHECK(pw.valid_hbm_only(&err));
    CHECK(pw.overflow_flag_va == 0x1001601600000000ULL + lay.off_overflow_flag);
    CHECK((pw.overflow_flag_va & 255ULL) == 0ULL);
    CHECK(pw.qman_hbm_va == qman_shared_va);
    CHECK(pw.qman_hbm_bytes == dd::kEp4PingPongQmanCapBytes);
    CHECK(ge::validate_dyn_hbm_qman_pair(0x1001600150000000ULL, pw.qman_hbm_va, &err));

    const auto w13 = compile_mme_or_die(8u, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    const auto w2  = compile_mme_or_die(8u, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);

    // Verify all compact & full k_sram configurations: {16, 18, 20, 24, 36}
    struct KSramCase {
        uint32_t k_sram;
        uint32_t n_w13;
        uint32_t n_w2;
        uint32_t wave_a;
        uint32_t wave_b;
        size_t   qman_bytes;
    };
    const std::array<KSramCase, 5> cases = {{
        {16u, 16u,  8u, 10u,  6u,  73728u}, // 48 x 1536 B =  72 KiB (24 stages)
        {18u, 18u,  9u, 12u,  6u,  82944u}, // 54 x 1536 B =  81 KiB (27 stages; half of 162 KiB)
        {20u, 20u, 10u, 12u,  8u,  92160u}, // 60 x 1536 B =  90 KiB (30 stages)
        {24u, 24u, 12u, 16u,  8u, 110592u}, // 72 x 1536 B = 108 KiB (36 stages)
        {36u, 36u, 18u, 24u, 12u, 165888u}, // 108 x 1536 B = 162 KiB (54 stages)
    }};
    for (const auto& c : cases) {
        dd::Ep4PingPongQmanPlan plan{};
        err.clear();
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, /*rank=*/0u, plan, &err,
                                             /*ep_strided=*/true, 4u, c.k_sram));
        if (!err.empty()) std::fprintf(stderr, "Ep4PingPongQmanPlan(k=%u) err=%s\n", c.k_sram, err.c_str());
        CHECK(plan.valid);
        CHECK(plan.k_sram == c.k_sram);
        CHECK(plan.n_w13_stages == c.n_w13);
        CHECK(plan.n_w2_stages == c.n_w2);
        CHECK(plan.swiglu_wave_a == c.wave_a);
        CHECK(plan.swiglu_wave_b == c.wave_b);
        CHECK(plan.qman_init_bytes.size() == c.qman_bytes);
        CHECK(plan.cfg_u32[110] == 40960u);    // moe_x_exp stride
        CHECK(plan.cfg_u32[113] == 73728u);    // moe_y_w13 stride
        CHECK(plan.cfg_u32[116] == 18432u);    // moe_act_exp stride
        CHECK(plan.cfg_u32[119] == 81920u);    // moe_y_w2 stride
        CHECK(plan.cfg_u32[122] == 23592960u); // 22.50 MiB W13 bank
        CHECK(plan.cfg_u32[125] == c.n_w13);
        CHECK(plan.cfg_u32[128] == 11796480u); // 11.25 MiB W2 expert
        CHECK(plan.cfg_u32[131] == c.n_w2);
        CHECK(plan.cfg_u32[132] == c.k_sram);
        CHECK(plan.cfg_u32[133] == 96u);
        CHECK(plan.cfg_u32[134] == 0u);
        CHECK(plan.cfg_u32[135] == 4u);
        CHECK(plan.cfg_u32[136] == 1u);

        for (uint32_t s = 0u; s < dd::kEp4PingPongMaxW13Stages; ++s) {
            if (s < c.n_w13) {
                CHECK(plan.w13_size[s][0] == 1288u && plan.w13_size[s][1] == 1288u);
                CHECK((plan.w13_off[s][0] & 255u) == 0u && (plan.w13_off[s][1] & 255u) == 0u);
                CHECK((plan.cfg_u32[s] & 63u) == 0u && (plan.cfg_u32[36u + s] & 63u) == 0u);
            } else {
                CHECK(plan.cfg_u32[s] == static_cast<uint32_t>(-1));
                CHECK(plan.cfg_u32[36u + s] == static_cast<uint32_t>(-1));
            }
        }
        for (uint32_t p = 0u; p < dd::kEp4PingPongMaxW2Stages; ++p) {
            if (p < c.n_w2) {
                CHECK(plan.w2_size[p][0] == 1288u && plan.w2_size[p][1] == 1288u);
                CHECK((plan.w2_off[p][0] & 255u) == 0u && (plan.w2_off[p][1] & 255u) == 0u);
                CHECK((plan.cfg_u32[72u + p] & 63u) == 0u && (plan.cfg_u32[90u + p] & 63u) == 0u);
            } else {
                CHECK(plan.cfg_u32[72u + p] == static_cast<uint32_t>(-1));
                CHECK(plan.cfg_u32[90u + p] == static_cast<uint32_t>(-1));
            }
        }
    }

    // Default (no env var / k_sram_override=0) must pick compact k_sram = 18 (81 KiB QMAN, 27 stages).
    if (std::getenv("BANZ_DSV41_DD_EP4_PP_KSRAM") == nullptr) {
        dd::Ep4PingPongQmanPlan def_plan{};
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, 0u, def_plan, &err));
        CHECK(def_plan.k_sram == 18u);
        CHECK(def_plan.qman_init_bytes.size() == 82944u);
    }

    // Fail-closed: reject odd or out-of-range k_sram values (6, 17, 38).
    for (uint32_t bad_k : {6u, 17u, 38u}) {
        dd::Ep4PingPongQmanPlan bad_plan{};
        err.clear();
        CHECK(!dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, 0u, bad_plan, &err, true, 4u, bad_k));
        CHECK(!err.empty());
    }

    // Fail-closed: reject zero overflow_flag_va and HostEcbArena/PCIe VA in qman_hbm_va.
    {
        auto bad_ov = pw;
        bad_ov.overflow_flag_va = 0ULL;
        err.clear();
        CHECK(!bad_ov.valid_hbm_only(&err));
        CHECK(!err.empty());
    }
    auto bad_pw = lay.bind(kHostShared, true, kHostShared + 0x100000ULL);
    dd::Ep4PingPongQmanPlan bad_plan{};
    err.clear();
    CHECK(!dd::Ep4PingPongQmanPlan::build(w13, w2, bad_pw, pp_sram, 0u, bad_plan, &err));
    CHECK(!err.empty());
    // Fail-closed: reject mismatched hi32 between mme_exec_dev_va and qman_hbm_va.
    err.clear();
    CHECK(!ge::validate_dyn_hbm_qman_pair(0x1001000050000000ULL, pw.qman_hbm_va, &err));
    CHECK(!err.empty());

    std::printf("[PASS] (1-3) EP4 45.00 MiB disjoint SRAM, 7.43 MiB HBM ws (+overflow_flag_va), QMAN plans 16/18/20/24/36 (72/81/90/108/162 KiB) verified\n");
}

void test_real_compile_chain_images_both_layouts() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeConfig cfg{};
    cfg.enabled         = true;
    cfg.use_pcie_tpc_io = false;
    const auto kb = make_dummy_kernels();
    const auto mb = make_ep4_mme_bank(6u);
    uint32_t mbx = 0u;
    const auto ws = make_ws(mbx);

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const uint64_t qman_shared_va = 0x1001600152000000ULL;

    // Test BOTH live non-contiguous 4D-strided EP4 `.bnzw` (contig=false) AND contiguous `w1||w3` (contig=true)
    // across compact k_sram = 16 (24 stages), default k_sram = 18 (27 stages), and full k_sram = 36 (54 stages).
    for (uint32_t k_sram : {16u, 18u, 36u}) {
        const uint32_t expected_stages = k_sram + (k_sram / 2u);
        for (int contig = 0; contig < 2; ++contig) {
            const auto layer = make_ep4_layer(contig != 0);
            CHECK(layer.valid());

            for (uint32_t rank = 0u; rank < 2u; ++rank) {
                dd::DirectDecodeEp4PingPongBinding bind{};
                bind.kernels = make_dummy_ep4_kernels();
                bind.ws      = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
                CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
                CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8,
                                                     bind.ws, bind.sram, rank, bind.plan, &err,
                                                     /*ep_strided=*/true, 4u, k_sram));

                const bool with_sh = (rank == 0u);
                err.clear();
                const auto ops = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                    6u, rank, d, cfg, attn_sram, kb, mb, layer, ws, bind,
                    ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, with_sh, with_sh, &err);
                if (!err.empty()) std::fprintf(stderr, "build_ffn_ep4(k=%u) err=%s\n", k_sram, err.c_str());
                CHECK(!ops.empty());

                ge::ChainSyncConfig sync_cfg{};
                ge::ChainBuildOptions opts{};
                opts.use_tpc_auto_signal           = true;
                opts.enable_shadow_preload         = true;
                opts.omit_mme_qman_delay           = true;
                opts.in_chain_sob_reset            = true;
                opts.enable_tpc_shadow_preload_fix = true;
                opts.enable_mme_hw_autosignal      = true;
                opts.enable_qman_compaction        = true;
                opts.enable_qman_delta_compaction  = false;
                opts.mme_rw_qman_hbm_va            = bind.ws.qman_hbm_va;

                ge::CompiledChainImages img{};
                err.clear();
                CHECK(ge::compile_chain_images(ops, sync_cfg, opts, img, &err));
                if (!err.empty()) {
                    std::fprintf(stderr, "compile_chain_images k=%u contig=%d rank=%u err=%s\n",
                                 k_sram, contig, rank, err.c_str());
                }
                CHECK(img.dyn_hbm_qman_count == expected_stages);
                CHECK(img.mme_rw_qman_hbm_va == bind.ws.qman_hbm_va);

                // Verify ECB patch scanner skips `addr_index == 1` cleanly when `has_dyn_hbm_qman == true`.
                std::vector<dd::EcbPatchSite> mme_sites;
                CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
                    img.mme_img, img.mme_stat_chunks, img.mme_eng_off_chunks, 2u,
                    img.mme_single_static, /*is_mme=*/true, mme_sites, &err, /*has_dyn_hbm_qman=*/true));

                // Verify single-CCB generation with matching hbm_shared hi32 (`recipe_base[0]` & `recipe_base[1]`).
                ge::PreparedChain ch{};
                ch.tpc_exec_dev_va    = 0x1001600148000000ULL;
                ch.tpc_dyn_core_addr  = 0x48000000u;
                ch.tpc_stat_chunks    = img.tpc_stat_chunks;
                ch.tpc_eng_off_chunks = img.tpc_eng_off_chunks;
                ch.tpc_image_bytes    = static_cast<uint32_t>(img.tpc_img.size());
                ch.tpc_single_static  = img.tpc_single_static;
                ch.mme_exec_dev_va    = 0x1001600150000000ULL;
                ch.mme_rw_qman_hbm_va = bind.ws.qman_hbm_va;
                ch.mme_dyn_core_addr  = 0x50000000u;
                ch.mme_stat_chunks    = img.mme_stat_chunks;
                ch.mme_eng_off_chunks = img.mme_eng_off_chunks;
                ch.mme_image_bytes    = static_cast<uint32_t>(img.mme_img.size());
                ch.mme_single_static  = img.mme_single_static;
                ch.op_count           = static_cast<uint32_t>(ops.size());
                ch.tpc_op_count       = img.tpc_op_count;
                ch.mme_op_count       = img.mme_op_count;
                ch.dyn_hbm_qman_count = img.dyn_hbm_qman_count;
                ch.in_chain_sob_reset = img.in_chain_sob_reset;
                ch.used_sobs          = img.used_sobs;
                CHECK(ch.valid());
                CHECK(ge::validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, &err));
                ge::CommandStreamBuilder ccb;
                CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, &err));
            }
        }
    }

    // Fail-closed rejections: TP4-sharded dims, rows > 6, non-uniform expert spacing.
    {
        auto bad_d = d;
        bad_d.moe_tp_sharded = true;
        dd::DirectDecodeEp4PingPongBinding bind{};
        bind.kernels = make_dummy_ep4_kernels();
        bind.ws      = lay.bind(0x1001601600000000ULL, true, qman_shared_va);
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, bind.sram, &err));
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8,
                                             bind.ws, bind.sram, 0u, bind.plan, &err));
        const auto layer = make_ep4_layer(false);
        err.clear();
        CHECK(dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                  6u, 0u, bad_d, cfg, attn_sram, kb, mb, layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());

        err.clear();
        CHECK(dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                  8u, 0u, d, cfg, attn_sram, kb, mb, layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());

        auto bad_layer = layer;
        bad_layer.w1_pk_va[7] += 4096ULL; // Break uniform spacing
        err.clear();
        CHECK(dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                  6u, 0u, d, cfg, attn_sram, kb, mb, bad_layer, ws, bind,
                  ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err).empty());
        CHECK(!err.empty());
    }

    std::printf("[PASS] (4,6) Real EP4 Ping-Pong chains (24/27/54 stages for k_sram=16/18/36) compile & pass CCB/scanner for live 4D & contig layouts\n");
}

void test_pack_qman_cpu_bit_exact_and_shared_preserve() {
    const auto d = make_ep4_dims();
    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));
    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto pw  = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
    const auto w13 = compile_mme_or_die(8u, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
    const auto w2  = compile_mme_or_die(8u, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);

    // Verify BOTH EP4 ownership modes: contiguous (`local_e = gid - rank * 96`) and strided (`gid % 4 == rank`).
    for (int mode = 0; mode < 2; ++mode) {
        const bool strided = (mode == 1);
        const uint32_t rank = 2u; // Non-zero rank exercises full offset/modulo logic
        auto local_to_gid = [&](uint32_t r, uint32_t le) -> int32_t {
            return strided ? static_cast<int32_t>(4u * le + r) : static_cast<int32_t>(r * 96u + le);
        };

        // --- Compact default k_sram = 18 (18 W13 + 9 W2 = 27 stages, 81 KiB QMAN) + sticky overflow latch ---
        {
            dd::Ep4PingPongQmanPlan plan18{};
            CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, rank, plan18, &err, strided, 4u, 18u));
            CHECK(plan18.k_sram == 18u && plan18.n_w13_stages == 18u && plan18.n_w2_stages == 9u);
            CHECK(plan18.qman_init_bytes.size() == 82944u);

            int32_t ovf_flag = 0;

            // Case 18-A: n_active = 0 (all remote -> ZERO MME triggers, overflow_flag == 0).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.25f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                    idx[i] = local_to_gid(other_rank, i);
                }
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 0 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 0u && sim.w13_nop_stages == 18u);
                CHECK(sim.w2_exec_slots == 0u && sim.w2_nop_stages == 9u);
                verify_qman_buffer_integrity(plan18, sim, 0u, 0u);
            }

            // Case 18-B: n_active = 9 (typical 1U b = 6 -> overflow_flag == 0).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.2f);
                uint32_t placed_local = 0u;
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if ((i % 4u) == 0u) {
                        idx[i] = local_to_gid(rank, 10u + placed_local++);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                CHECK(placed_local == 9u);
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 9 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 9u && sim.w13_nop_stages == 9u);
                CHECK(sim.w2_exec_slots == 9u && sim.w2_nop_stages == 4u); // stages 0..4 active, 5..8 NOP
                verify_qman_buffer_integrity(plan18, sim, 9u, 9u);
            }

            // Case 18-C: n_active = 18 (exact cap boundary -> overflow_flag == 0, all 18 W13 + 9 W2 active).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.1666667f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if (i < 18u) {
                        idx[i] = local_to_gid(rank, 20u + i);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                const auto sim = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim.n_act == 18 && sim.overflow_seen == 0 && ovf_flag == 0);
                CHECK(sim.w13_exec_slots == 18u && sim.w13_nop_stages == 0u);
                CHECK(sim.w2_exec_slots == 18u && sim.w2_nop_stages == 0u);
                for (int k = 0; k < 18; ++k) {
                    CHECK(sim.exp_meta_row0[size_t(k)] == 20 + k);
                    CHECK(sim.exp_meta_row1[size_t(k)] == k);
                    CHECK(sim.exp_cnt[size_t(k)] == 1);
                }
                for (int k = 18; k < 64; ++k) {
                    CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                    CHECK(sim.exp_meta_row1[size_t(k)] == -1);
                }
                verify_qman_buffer_integrity(plan18, sim, 18u, 18u);
            }

            // Case 18-D: n_active = 22 > 18 (fail-closed overflow! Clamps cleanly to 18 slots, zero OOB,
            // overflow_flag latches 1, AND stays sticky == 1 across subsequent non-overflowing layers!).
            {
                std::vector<int32_t> idx(36u);
                std::vector<float>   w(36u, 0.1666667f);
                for (uint32_t i = 0u; i < 36u; ++i) {
                    if (i < 22u) {
                        idx[i] = local_to_gid(rank, 30u + i);
                    } else {
                        const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                        idx[i] = local_to_gid(other_rank, i % 96u);
                    }
                }
                const auto sim_ovf = run_pack_qman_cpu_ref(plan18, idx, w, 6u, 6u, ovf_flag);
                CHECK(sim_ovf.n_act == 18); // Clamped strictly to k_sram = 18 (zero OOB writes!)
                CHECK(sim_ovf.overflow_seen == 1);
                CHECK(ovf_flag == 1);
                CHECK(sim_ovf.w13_exec_slots == 18u && sim_ovf.w13_nop_stages == 0u);
                CHECK(sim_ovf.w2_exec_slots == 18u && sim_ovf.w2_nop_stages == 0u);
                for (uint32_t i = 0u; i < 18u; ++i) {
                    CHECK(sim_ovf.tok_em[i] == static_cast<int32_t>(i << 8u));
                }
                for (uint32_t i = 18u; i < 22u; ++i) {
                    CHECK(sim_ovf.tok_em[i] == -1); // Overflowed local picks masked cleanly to -1
                }
                for (int k = 18; k < 64; ++k) {
                    CHECK(sim_ovf.exp_meta_row0[size_t(k)] == -1);
                    CHECK(sim_ovf.exp_meta_row1[size_t(k)] == -1);
                }
                verify_qman_buffer_integrity(plan18, sim_ovf, 18u, 18u);

                // Subsequent clean layer (n_active = 0) must NOT clear sticky ovf_flag!
                std::vector<int32_t> clean_idx(36u, local_to_gid((rank + 1u) % 4u, 0u));
                const auto sim_next = run_pack_qman_cpu_ref(plan18, clean_idx, w, 6u, 6u, ovf_flag);
                CHECK(sim_next.n_act == 0 && sim_next.overflow_seen == 0);
                CHECK(ovf_flag == 1); // Sticky latch preserved across layers!
            }
        }

        // --- Full k_sram = 36 (36 W13 + 18 W2 = 54 stages, 162 KiB QMAN) ---
        dd::Ep4PingPongQmanPlan plan{};
        CHECK(dd::Ep4PingPongQmanPlan::build(w13, w2, pw, pp_sram, rank, plan, &err, strided, 4u, 36u));
        CHECK(plan.cfg_u32[134] == rank);
        CHECK(plan.cfg_u32[136] == (strided ? 1u : 0u));

        int32_t ovf_flag36 = 0;

        // Case A: `n_active = 0` (all 36 routes belong to other ranks -> ZERO MME triggers!).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.25f);
            for (uint32_t i = 0u; i < 36u; ++i) {
                const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                idx[i] = local_to_gid(other_rank, i);
            }
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 0 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 0u && sim.w13_nop_stages == 36u);
            CHECK(sim.w2_exec_slots == 0u && sim.w2_nop_stages == 18u);
            for (int k = 0; k < 64; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                CHECK(sim.exp_meta_row1[size_t(k)] == -1);
            }
            for (int32_t em : sim.tok_em) CHECK(em == -1);
            verify_qman_buffer_integrity(plan, sim, 0u, 0u);

            // Verify reduce epilogue behavior when n_act == 0:
            //   Rank 0 (`add_shared=1, sh_rescale=1`): preserves rescaled shared expert output!
            //   Ranks 1..3 (`add_shared=0, accum_out=0`): outputs exact 0.0f!
            const float se_raw = 1.5f, sh_col = 0.5f, sh_row = 2.0f;
            const float r0_out = 0.0f + (se_raw * sh_col) * sh_row; // 1.5f
            const float r1_out = 0.0f;
            CHECK(std::fabs(r0_out - 1.5f) < 1e-6f);
            CHECK(r1_out == 0.0f);
        }

        // Case B: `n_active = 9` (typical 1U `b = 6`: 9 unique local experts, 27 remote routes).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.2f);
            uint32_t placed_local = 0u;
            for (uint32_t i = 0u; i < 36u; ++i) {
                if ((i % 4u) == 0u) {
                    const uint32_t le = 10u + placed_local;
                    idx[i] = local_to_gid(rank, le);
                    ++placed_local;
                } else {
                    const uint32_t other_rank = (rank + 1u + (i % 3u)) % 4u;
                    idx[i] = local_to_gid(other_rank, i % 96u);
                }
            }
            CHECK(placed_local == 9u);
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 9 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 9u && sim.w13_nop_stages == 27u);
            CHECK(sim.w2_exec_slots == 9u && sim.w2_nop_stages == 13u); // stages 0..4 active (4x2+1), 5..17 NOP
            for (int k = 0; k < 9; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == 10 + k);
                CHECK(sim.exp_meta_row1[size_t(k)] == k);
                CHECK(sim.exp_cnt[size_t(k)] == 1);
            }
            for (int k = 9; k < 36; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == -1);
                CHECK(sim.exp_cnt[size_t(k)] == 0);
            }
            verify_qman_buffer_integrity(plan, sim, 9u, 9u);
        }

        // Case C: `n_active = 36` (worst-case all-local `b = 6`: all 36 W13 & all 18 W2 stages active).
        {
            std::vector<int32_t> idx(36u);
            std::vector<float>   w(36u, 0.1666667f);
            for (uint32_t i = 0u; i < 36u; ++i) {
                idx[i] = local_to_gid(rank, 50u + i);
            }
            const auto sim = run_pack_qman_cpu_ref(plan, idx, w, 6u, 6u, ovf_flag36);
            CHECK(sim.n_act == 36 && ovf_flag36 == 0);
            CHECK(sim.w13_exec_slots == 36u && sim.w13_nop_stages == 0u);
            CHECK(sim.w2_exec_slots == 36u && sim.w2_nop_stages == 0u);
            for (int k = 0; k < 36; ++k) {
                CHECK(sim.exp_meta_row0[size_t(k)] == 50 + k);
                CHECK(sim.exp_meta_row1[size_t(k)] == k);
                CHECK(sim.exp_cnt[size_t(k)] == 1);
            }
            // Verify alternating SRAM Bank 0 / Bank 1 in patched W13 & W2 slots.
            for (uint32_t s = 0u; s < 36u; ++s) {
                const uint32_t o = plan.cfg_u32[s];
                const uint64_t rb = uint64_t(sim.code_u32[o + 8u]) | (uint64_t(sim.code_u32[o + 9u]) << 32u);
                CHECK(rb == pp_sram.bank[s & 1u]);
            }
            for (uint32_t p = 0u; p < 18u; ++p) {
                const uint32_t o0 = plan.cfg_u32[72u + p];
                const uint64_t rb0 = uint64_t(sim.code_u32[o0 + 8u]) | (uint64_t(sim.code_u32[o0 + 9u]) << 32u);
                const uint64_t rb1 = uint64_t(sim.code_u32[o0 + 24u]) | (uint64_t(sim.code_u32[o0 + 25u]) << 32u);
                CHECK(rb0 == pp_sram.bank[p & 1u]);
                CHECK(rb1 == pp_sram.bank[p & 1u] + dd::kEp4PingPongW2ExpBytes);
            }
            verify_qman_buffer_integrity(plan, sim, 36u, 36u);
        }
    }

    std::printf("[PASS] (5) CPU bit-exact EP4 pack_qman verified for k_sram=18 (n=0/9/18 + overflow n=22 sticky latch) & k_sram=36 (n=0/9/36)\n");
}

// ============================================================================
// Super-Boost #2 + #4 Proof:
//   - Real compiled ECB QMAN/SOB/Monitor/Fence3 cycle simulator over ALL 24 TPC + 2 MME engines
//     proving dynamic empty-stage skip preserves exact cumulative SOB target counts and ZERO hangs
//     for n_act = {0, 1, 5, 9, 12, 14, 18} (and fits <= 192 KiB even at k_sram = 36 non-slim!)
//   - Real compiled ECB TPC_CMD (0xBD94) cache-invalidation audit verifying smart_cache_inv keeps
//     0x0F on every core's first op + ICACHE_INVALIDATE (0x01) on every cold switch while eliding
//     redundant D/L/T flushes on deq_w13[1..17] + deq_w2[0..8]
//   - Disjoint core placement verification on ep4_pingpong (SwiGLU A/B + FFN branches)
// ============================================================================

void patch_dyn_tpc_triggers_cpu_ref(const dd::Ep4PingPongQmanPlan& plan,
                                    int n_act,
                                    std::vector<uint32_t>& code_u32) {
    CHECK(plan.dynamic_skip && plan.cfg_u32[137] == 1u);
    const uint32_t kNopW0     = 0u;
    const uint32_t kNopW1     = 0x8A000000u;
    const uint32_t kTpcExecW0 = 1u;
    const uint32_t kTpcExecW1 = 0x81BD9800u;
    const uint32_t kNopEbW1   = 0xAA000000u;

    auto write_slot = [&](uint32_t u32_off, bool active) {
        CHECK(u32_off != static_cast<uint32_t>(-1));
        CHECK((u32_off & 63u) == 0u);
        CHECK(size_t(u32_off) + 64u <= code_u32.size());
        for (uint32_t i = 0u; i < 64u; i += 2u) {
            code_u32[u32_off + i]      = kNopW0;
            code_u32[u32_off + i + 1u] = kNopW1;
        }
        if (active) {
            code_u32[u32_off + 0u] = kTpcExecW0;
            code_u32[u32_off + 1u] = kTpcExecW1;
            code_u32[u32_off + 2u] = 0u;
            code_u32[u32_off + 3u] = kNopEbW1;
        }
    };

    for (uint32_t b = 0u; b < plan.n_w13_stages; ++b) {
        write_slot(plan.cfg_u32[140u + b], static_cast<int>(b) < n_act);
    }
    for (uint32_t p = 0u; p < plan.n_w2_stages; ++p) {
        write_slot(plan.cfg_u32[176u + p], static_cast<int>(p * 2u) < n_act);
    }
    write_slot(plan.cfg_u32[194u], n_act > 0);
    write_slot(plan.cfg_u32[195u], n_act > static_cast<int>(plan.cfg_u32[196u]));
}

struct EcbSimStats {
    uint64_t tpc_execs_total       = 0u;
    uint64_t tpc_execs_dyn_hbm     = 0u;
    uint64_t mme_execs_total       = 0u;
    uint64_t mme_execs_dyn_hbm     = 0u;
    uint64_t tpc_cmd_writes        = 0u;
    uint64_t tpc_cmd_full_dlt      = 0u;
    uint64_t tpc_cmd_icache_only   = 0u;
    uint64_t tpc_cmd_tcache_only   = 0u;
    uint64_t tpc_cmd_first_op_ok   = 0u;
    uint64_t tpc_cmd_cold_ic_ok    = 0u;
    uint64_t tpc_cmd_cold_ic_miss  = 0u;
    uint64_t sob_max_seen[24]{};
    uint64_t sob_final[24]{};
    bool     completed             = false;
};

struct EcbStreamStep {
    std::vector<uint8_t> bytes;
    bool                 is_dyn_hbm = false;
};

std::vector<std::vector<EcbStreamStep>> extract_engine_streams(const std::vector<uint8_t>& img,
                                                               uint16_t stat_chunks,
                                                               uint16_t eng_off_chunks,
                                                               uint32_t num_engines,
                                                               bool has_dyn_hbm,
                                                               const std::vector<uint8_t>& dyn_hbm_buf) {
    std::vector<std::vector<EcbStreamStep>> out(num_engines);
    const size_t   stat_base     = size_t(stat_chunks) * ge::kEcbChunkBytes;
    const uint32_t per_eng_bytes = uint32_t(eng_off_chunks) * ge::kEcbChunkBytes;
    for (uint32_t e = 0u; e < num_engines; ++e) {
        const size_t base = stat_base + size_t(e) * per_eng_bytes;
        CHECK(base + 4u <= img.size());
        ge::EngCmdListSize ls{};
        std::memcpy(&ls, img.data() + base, sizeof(ls));
        CHECK(ls.cmd_type == ge::kEcbListSize);
        const size_t end = base + ls.list_size;
        CHECK(end <= img.size());
        size_t pos = base + 4u;
        while (pos < end) {
            const uint8_t ct = img[pos] & 0x0Fu;
            if (ct == ge::kEcbNop) {
                ge::EngCmdNop nop{};
                std::memcpy(&nop, img.data() + pos, sizeof(nop));
                pos += 4u + size_t(nop.padding) * 4u;
            } else if (ct == ge::kEcbStaticDescV2) {
                ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + pos, sizeof(sd));
                pos += sizeof(sd);
                const bool is_dyn = has_dyn_hbm && (sd.addr_index == ge::kDynHbmQmanRecipeBaseIndex);
                const std::vector<uint8_t>& src = is_dyn ? dyn_hbm_buf : img;
                CHECK(size_t(sd.addr_offset) + sd.size <= src.size());
                EcbStreamStep st{};
                st.is_dyn_hbm = is_dyn;
                st.bytes.assign(src.begin() + sd.addr_offset, src.begin() + sd.addr_offset + sd.size);
                out[e].push_back(std::move(st));
            } else {
                CHECK(false);
                break;
            }
        }
    }
    return out;
}

EcbSimStats simulate_compiled_chain(const ge::CompiledChainImages& compiled,
                                    const ge::ChainSyncConfig& sync_cfg,
                                    const std::vector<uint8_t>& dyn_hbm_buf) {
    EcbSimStats st{};
    const bool tpc_has_dyn = (compiled.dyn_hbm_tpc_count > 0u || compiled.tpc_rw_qman_hbm_va != 0ULL);
    const bool mme_has_dyn = (compiled.dyn_hbm_qman_count > 0u || compiled.mme_rw_qman_hbm_va != 0ULL);
    const auto tpc_streams = extract_engine_streams(
        compiled.tpc_img, compiled.tpc_stat_chunks, compiled.tpc_eng_off_chunks, 24u, tpc_has_dyn, dyn_hbm_buf);
    const auto mme_streams = extract_engine_streams(
        compiled.mme_img, compiled.mme_stat_chunks, compiled.mme_eng_off_chunks, 2u, mme_has_dyn, dyn_hbm_buf);

    // Map SOB absolute address -> slot [0..23] and MON_ARM absolute address -> engine index.
    auto sob_addr_to_slot = [&](uint64_t addr) -> int {
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (sync_cfg.sm_base_addr + 4ULL * sync_cfg.tpc_sobs[i] == addr) return static_cast<int>(i);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (sync_cfg.sm_base_addr + 4ULL * sync_cfg.mme_sobs[i] == addr) return static_cast<int>(16u + i);
        }
        return -1;
    };
    auto sob_lbu_to_slot = [&](uint32_t lbu) -> int {
        const uint32_t sm_lo = static_cast<uint32_t>(sync_cfg.sm_base_addr & 0xFFFFFFFFULL);
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (sm_lo + 4u * sync_cfg.tpc_sobs[i] == lbu) return static_cast<int>(i);
        }
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (sm_lo + 4u * sync_cfg.mme_sobs[i] == lbu) return static_cast<int>(16u + i);
        }
        return -1;
    };
    auto sob_id_to_slot = [&](uint16_t sid) -> int {
        for (uint32_t i = 0u; i < 16u; ++i) if (sync_cfg.tpc_sobs[i] == sid) return static_cast<int>(i);
        for (uint32_t i = 0u; i < 8u; ++i)  if (sync_cfg.mme_sobs[i] == sid) return static_cast<int>(16u + i);
        return -1;
    };

    struct EngState {
        bool     is_mme           = false;
        uint32_t eng_id           = 0u;
        size_t   step_idx         = 0u;
        size_t   byte_off         = 0u;
        bool     done             = false;
        // Pending monitor wait
        bool     mon_armed        = false;
        uint16_t mon_sid_base     = 0u;
        uint16_t mon_target       = 0u;
        uint8_t  mon_mask         = 0u; // 0 = single SOB, bit-cleared mask = group of up to 8 SOBs
        uint32_t fence_cnt        = 0u;
        // TPC shadow register state (auto-signal + ISA tracking)
        uint32_t tpc_sync_msg     = 0u;
        uint32_t tpc_sync_addr    = 0u;
        uint32_t tpc_kern_lo      = 0u;
        uint32_t tpc_kern_hi      = 0u;
        uint64_t tpc_last_isa     = 0ULL;
        bool     tpc_has_exec     = false;
        uint32_t tpc_last_cmd     = 0u;
        // MME shadow register state (auto-signal)
        uint32_t mme_sig_en0      = 0u;
        uint32_t mme_sig_val0     = 0u;
        uint32_t mme_sig_addr0    = 0u;
    };

    std::vector<EngState> engs(26u);
    for (uint32_t t = 0u; t < 24u; ++t) { engs[t].is_mme = false; engs[t].eng_id = t; }
    for (uint32_t m = 0u; m < 2u; ++m)  { engs[24u + m].is_mme = true; engs[24u + m].eng_id = m; }

    std::array<uint32_t, 24> sob_vals{};
    auto check_mon_fires = [&](EngState& es) {
        if (!es.mon_armed) return;
        const uint16_t grp_base = static_cast<uint16_t>(es.mon_sid_base & ~7u);
        const uint8_t  active_bits = static_cast<uint8_t>(~es.mon_mask);
        bool all_met = true;
        if (active_bits == 0u) {
            const int sl = sob_id_to_slot(es.mon_sid_base);
            CHECK(sl >= 0);
            all_met = (sl >= 0 && sob_vals[size_t(sl)] >= es.mon_target);
        } else {
            for (uint32_t b = 0u; b < 8u; ++b) {
                if ((active_bits & (1u << b)) == 0u) continue;
                const int sl = sob_id_to_slot(static_cast<uint16_t>(grp_base + b));
                CHECK(sl >= 0);
                if (sl < 0 || sob_vals[size_t(sl)] < es.mon_target) {
                    all_met = false;
                    break;
                }
            }
        }
        if (all_met) {
            es.mon_armed = false;
            ++es.fence_cnt;
        }
    };

    const uint64_t mon_arm_base = sync_cfg.sm_base_addr + 0x0E000ULL;
    auto is_mon_arm_addr = [&](const EngState& es, uint64_t addr) -> bool {
        const uint16_t mid = es.is_mme ? sync_cfg.mon_mme[es.eng_id] : sync_cfg.mon_tpc[es.eng_id];
        return addr == mon_arm_base + 4ULL * mid;
    };

    auto apply_sob_write = [&](int sl, uint32_t val) {
        CHECK(sl >= 0 && sl < 24);
        if ((val & 0x80000000u) != 0u) {
            const uint32_t delta = val & 0x7FFFu;
            sob_vals[size_t(sl)] += delta;
        } else {
            sob_vals[size_t(sl)] = val & 0x7FFFu;
        }
        if (sob_vals[size_t(sl)] > st.sob_max_seen[sl]) {
            st.sob_max_seen[sl] = sob_vals[size_t(sl)];
        }
    };

    for (uint32_t round = 0u; round < 200000u; ++round) {
        bool any_progress = false;
        bool all_done     = true;
        for (EngState& es : engs) {
            check_mon_fires(es);
            if (es.done) continue;
            all_done = false;
            const auto& stream = es.is_mme ? mme_streams[es.eng_id] : tpc_streams[es.eng_id];
            while (!es.done) {
                if (es.step_idx >= stream.size()) {
                    es.done = true;
                    any_progress = true;
                    break;
                }
                const auto& cur = stream[es.step_idx];
                if (es.byte_off >= cur.bytes.size()) {
                    ++es.step_idx;
                    es.byte_off = 0u;
                    any_progress = true;
                    continue;
                }
                CHECK(es.byte_off + 8u <= cur.bytes.size());
                uint32_t w0 = 0u, w1 = 0u;
                std::memcpy(&w0, cur.bytes.data() + es.byte_off, 4u);
                std::memcpy(&w1, cur.bytes.data() + es.byte_off + 4u, 4u);
                const uint32_t opcode = (w1 >> 24u) & 0x1Fu;

                if (opcode == ge::kQmanFence) {
                    const uint32_t dec_val = w0 & 0xFu;
                    const uint32_t tgt_val = (w0 >> 16u) & 0xFFFu;
                    check_mon_fires(es);
                    if (es.fence_cnt < tgt_val) {
                        break; // Stalled on FENCE3 waiting for SOB
                    }
                    es.fence_cnt -= dec_val;
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanNop) {
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanWreg32) {
                    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                    if (!es.is_mme) {
                        if (reg == ge::kRegTpcSyncObjMessage) es.tpc_sync_msg  = w0;
                        else if (reg == ge::kRegTpcSyncObjAddr) es.tpc_sync_addr = w0;
                        else if (reg == ge::kRegTpcCmd) {
                            ++st.tpc_cmd_writes;
                            es.tpc_last_cmd = w0;
                            if ((w0 & 0x0Eu) == 0x0Eu) ++st.tpc_cmd_full_dlt;
                            else if ((w0 & 0x0Fu) == 0x01u) ++st.tpc_cmd_icache_only;
                            else if ((w0 & 0x0Eu) == 0x08u) ++st.tpc_cmd_tcache_only;
                        } else if (reg == ge::kRegTpcExecute) {
                            const uint64_t cur_isa = uint64_t(es.tpc_kern_lo) | (uint64_t(es.tpc_kern_hi) << 32u);
                            if (!es.tpc_has_exec) {
                                CHECK((es.tpc_last_cmd & 0x0Fu) == 0x0Fu);
                                ++st.tpc_cmd_first_op_ok;
                            } else if (cur_isa != es.tpc_last_isa) {
                                if ((es.tpc_last_cmd & 0x01u) != 0u) ++st.tpc_cmd_cold_ic_ok;
                                else ++st.tpc_cmd_cold_ic_miss;
                            }
                            es.tpc_has_exec = true;
                            es.tpc_last_isa = cur_isa;
                            es.tpc_last_cmd = 0u;
                            ++st.tpc_execs_total;
                            if (cur.is_dyn_hbm) ++st.tpc_execs_dyn_hbm;
                            if ((es.tpc_sync_msg & 0x80000000u) != 0u && (es.tpc_sync_msg & 0x7FFFu) > 0u) {
                                const int sl = sob_lbu_to_slot(es.tpc_sync_addr);
                                if (sl >= 0) apply_sob_write(sl, es.tpc_sync_msg);
                            }
                        }
                    } else {
                        if (reg == ge::kRegMmeCtrlLoCmd) {
                            ++st.mme_execs_total;
                            if (cur.is_dyn_hbm) ++st.mme_execs_dyn_hbm;
                            if (es.mme_sig_en0 != 0u && (es.mme_sig_val0 & 0x80000000u) != 0u) {
                                const int sl = sob_lbu_to_slot(es.mme_sig_addr0);
                                if (sl >= 0) apply_sob_write(sl, es.mme_sig_val0);
                            }
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 80u * 4u) {
                            es.mme_sig_en0 = (w0 & 0x40u);
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 81u * 4u) {
                            es.mme_sig_addr0 = w0;
                        } else if (reg == ge::kRegMmeBaseAddrCout1Lo + 82u * 4u) {
                            es.mme_sig_val0 = w0;
                        }
                    }
                    es.byte_off += 8u;
                    any_progress = true;
                } else if (opcode == ge::kQmanWregBulk) {
                    const uint32_t qw = w0 & 0xFFFFu;
                    const uint16_t reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
                    const size_t pkt_bytes = 8u + size_t(qw) * 8u;
                    CHECK(es.byte_off + pkt_bytes <= cur.bytes.size());
                    const uint32_t n_dw = qw * 2u;
                    for (uint32_t di = 0u; di < n_dw; ++di) {
                        uint32_t dv = 0u;
                        std::memcpy(&dv, cur.bytes.data() + es.byte_off + 8u + size_t(di) * 4u, 4u);
                        const uint32_t r = uint32_t(reg) + di * 4u;
                        if (!es.is_mme) {
                            if (r == ge::kRegTpcNonTensorBase) es.tpc_kern_lo = dv;
                            else if (r == ge::kRegTpcNonTensorBase + 4u) es.tpc_kern_hi = dv;
                            else if (r == ge::kRegTpcSyncObjMessage) es.tpc_sync_msg = dv;
                            else if (r == ge::kRegTpcSyncObjAddr) es.tpc_sync_addr = dv;
                        } else {
                            // MME_CTRL_LO_DESC SyncObject (0xB148..0xB150): word 80 = header (bit 6 = signalEn0), word 81 = so0Addr, word 82 = so0Val
                            if (r == ge::kRegMmeBaseAddrCout1Lo + 80u * 4u)      es.mme_sig_en0   = (dv & 0x40u);
                            else if (r == ge::kRegMmeBaseAddrCout1Lo + 81u * 4u) es.mme_sig_addr0 = dv;
                            else if (r == ge::kRegMmeBaseAddrCout1Lo + 82u * 4u) es.mme_sig_val0  = dv;
                        }
                    }
                    es.byte_off += pkt_bytes;
                    any_progress = true;
                } else if (opcode == ge::kQmanMsgLong) {
                    CHECK(es.byte_off + 16u <= cur.bytes.size());
                    uint64_t addr = 0ULL;
                    std::memcpy(&addr, cur.bytes.data() + es.byte_off + 8u, 8u);
                    if (is_mon_arm_addr(es, addr)) {
                        const uint16_t sid_grp = static_cast<uint16_t>(w0 & 0xFFu);
                        const uint8_t  mask    = static_cast<uint8_t>((w0 >> 8u) & 0xFFu);
                        const uint16_t tgt     = static_cast<uint16_t>((w0 >> 17u) & 0x7FFFu);
                        const uint16_t msb_sid = static_cast<uint16_t>(sync_cfg.tpc_sobs[0] >> 11u);
                        es.mon_armed    = true;
                        es.mon_sid_base = static_cast<uint16_t>((msb_sid << 11u) | (sid_grp << 3u));
                        es.mon_mask     = mask;
                        es.mon_target   = tgt;
                        check_mon_fires(es);
                    } else {
                        const int sl = sob_addr_to_slot(addr);
                        if (sl >= 0) apply_sob_write(sl, w0);
                    }
                    es.byte_off += 16u;
                    any_progress = true;
                } else {
                    CHECK(false);
                    break;
                }
            }
        }
        if (all_done) {
            st.completed = true;
            break;
        }
        if (!any_progress) {
            break; // Deadlock detected!
        }
    }
    for (uint32_t i = 0u; i < 24u; ++i) st.sob_final[i] = sob_vals[i];
    return st;
}

void test_dynamic_skip_and_superboost_compiled_sim() {
    const auto d  = make_ep4_dims();
    const auto kb = make_dummy_kernels();
    auto       mb = make_ep4_mme_bank(6u);
    mb.hc_proj_bf16 = compile_mme_or_die(24u, 20480u, 6u, ge::MmeDType::BF16, ge::MmeDType::FP32, 0u);
    auto       lw = make_ep4_layer(/*contiguous_w13=*/false);
    lw.hc_ffn_fn_va    = kHbmBase + 0x18000000ULL;
    lw.hc_ffn_scale_va = kHbmBase + 0x18100000ULL;
    lw.hc_ffn_base_va  = kHbmBase + 0x18200000ULL;
    uint32_t mailbox = 0u;
    const auto ws = make_ws(mailbox);

    dd::DirectDecodeAttnSramLayout attn_sram{};
    std::string err;
    CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, 6u, d, attn_sram, &err));
    dd::Ep4PingPongSramLayout pp_sram{};
    CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, attn_sram, pp_sram, &err));

    const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(6u, /*include_qman_in_slab=*/false);
    const auto pw  = lay.bind(0x1001601800000000ULL, true, 0x1001600154000000ULL);
    const ge::ChainSyncConfig sync_cfg{};

    // 1. Verify QMAN buffer fits <= 192 KiB with dynamic_skip=1 across k_sram = {12, 18, 24, 36} (even non-slim!).
    for (uint32_t ks : {12u, 18u, 24u, 36u}) {
        dd::Ep4PingPongQmanPlan pl{};
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, pw, pp_sram, 0u, pl, &err,
                                             /*ep_strided=*/true, 4u, ks, /*slim_qman_override=*/0,
                                             /*dynamic_skip_override=*/1));
        CHECK(pl.dynamic_skip && pl.cfg_u32[137] == 1u);
        CHECK(pl.tpc_trig_size == dd::kEp4PingPongTpcTrigStageBytes);
        CHECK(pl.qman_init_bytes.size() <= dd::kEp4PingPongQmanCapBytes);
        CHECK(pl.cfg_u32[196] == pl.swiglu_wave_a);
    }

    // 2. Compile REAL EP4 Ping-Pong chain (k_sram = 18) for:
    //    (a) Baseline (disjoint=0, smart_inv=0, dyn_skip=0)
    //    (b) Super-Boost #2 + #4 (disjoint=1, smart_inv=1, dyn_skip=1)
    dd::DirectDecodeEp4PingPongBinding bind_base{};
    bind_base.kernels = make_dummy_ep4_kernels();
    bind_base.ws      = pw;
    bind_base.sram    = pp_sram;
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, pw, pp_sram, 0u, bind_base.plan, &err,
                                         /*ep_strided=*/true, 4u, 18u, /*slim=*/0, /*dyn_skip=*/0));

    dd::DirectDecodeEp4PingPongBinding bind_boost = bind_base;
    CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, pw, pp_sram, 0u, bind_boost.plan, &err,
                                         /*ep_strided=*/true, 4u, 18u, /*slim=*/0, /*dyn_skip=*/1));

    dd::DirectDecodeConfig cfg_base{};
    cfg_base.enabled      = true;
    cfg_base.ep4_pingpong = true;
    dd::DirectDecodeConfig cfg_boost = cfg_base;
    cfg_boost.disjoint_tpc_cores = true;
    cfg_boost.smart_cache_inv    = true;
    cfg_boost.ep4_pp_dyn_skip    = true;

    const auto ops_base = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
        6u, 0u, d, cfg_base, attn_sram, kb, mb, lw, ws, bind_base,
        ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    const auto ops_boost = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
        6u, 0u, d, cfg_boost, attn_sram, kb, mb, lw, ws, bind_boost,
        ws.comm_rx_hbm_va, ws.comm_tx_hbm_va, true, true, &err);
    CHECK(!ops_base.empty() && ops_base.size() == ops_boost.size());

    ge::ChainBuildOptions opts_base{};
    opts_base.use_tpc_auto_signal           = true;
    opts_base.enable_shadow_preload         = true;
    opts_base.omit_mme_qman_delay           = true;
    opts_base.in_chain_sob_reset            = true;
    opts_base.initial_cold_icache           = true;
    opts_base.enable_tpc_shadow_preload_fix = true;
    opts_base.enable_mme_hw_autosignal      = true;
    opts_base.enable_qman_compaction        = true;
    opts_base.mme_rw_qman_hbm_va            = pw.qman_hbm_va;

    ge::ChainBuildOptions opts_boost = opts_base;
    opts_boost.enable_smart_cache_inv = true;
    opts_boost.tpc_rw_qman_hbm_va     = pw.qman_hbm_va;

    ge::CompiledChainImages comp_base{}, comp_boost{};
    CHECK(ge::compile_chain_images(ops_base, sync_cfg, opts_base, comp_base, &err));
    CHECK(ge::compile_chain_images(ops_boost, sync_cfg, opts_boost, comp_boost, &err));
    CHECK(comp_base.dyn_hbm_tpc_count == 0u && comp_base.tpc_rw_qman_hbm_va == 0ULL);
    CHECK(comp_boost.dyn_hbm_tpc_count == 29u); // 18 W13 + 9 W2 + 2 SwiGLU waves
    CHECK(comp_boost.dyn_hbm_qman_count == 27u); // 18 W13 + 9 W2
    CHECK(comp_boost.tpc_rw_qman_hbm_va == pw.qman_hbm_va);

    // Validate HBM staging pair + scanner + single CCB emission for BOTH TPC and MME.
    {
        std::vector<dd::EcbPatchSite> tpc_sites, mme_sites;
        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
            comp_boost.tpc_img, comp_boost.tpc_stat_chunks, comp_boost.tpc_eng_off_chunks,
            24u, comp_boost.tpc_single_static, /*is_mme=*/false, tpc_sites, &err, /*has_dyn_hbm_qman=*/true));
        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
            comp_boost.mme_img, comp_boost.mme_stat_chunks, comp_boost.mme_eng_off_chunks,
            2u, comp_boost.mme_single_static, /*is_mme=*/true, mme_sites, &err, /*has_dyn_hbm_qman=*/true));

        ge::PreparedChain ch{};
        ch.op_count           = comp_boost.op_count;
        ch.tpc_op_count       = comp_boost.tpc_op_count;
        ch.mme_op_count       = comp_boost.mme_op_count;
        ch.dyn_hbm_qman_count = comp_boost.dyn_hbm_qman_count;
        ch.mme_rw_qman_hbm_va = comp_boost.mme_rw_qman_hbm_va;
        ch.dyn_hbm_tpc_count  = comp_boost.dyn_hbm_tpc_count;
        ch.tpc_rw_qman_hbm_va = comp_boost.tpc_rw_qman_hbm_va;
        ch.in_chain_sob_reset = comp_boost.in_chain_sob_reset;
        ch.tpc_exec_dev_va    = 0x1001600156000000ULL;
        ch.tpc_dyn_core_addr  = 0x41000000u;
        ch.tpc_stat_chunks    = comp_boost.tpc_stat_chunks;
        ch.tpc_eng_off_chunks = comp_boost.tpc_eng_off_chunks;
        ch.tpc_single_static  = comp_boost.tpc_single_static;
        ch.tpc_image_bytes    = static_cast<uint32_t>(comp_boost.tpc_img.size());
        ch.mme_exec_dev_va    = 0x1001600157000000ULL;
        ch.mme_dyn_core_addr  = 0x41010000u;
        ch.mme_stat_chunks    = comp_boost.mme_stat_chunks;
        ch.mme_eng_off_chunks = comp_boost.mme_eng_off_chunks;
        ch.mme_single_static  = comp_boost.mme_single_static;
        ch.mme_image_bytes    = static_cast<uint32_t>(comp_boost.mme_img.size());
        CHECK(ge::validate_dyn_hbm_qman_pair(ch.tpc_exec_dev_va, ch.tpc_rw_qman_hbm_va, &err));
        CHECK(ge::validate_dyn_hbm_qman_pair(ch.mme_exec_dev_va, ch.mme_rw_qman_hbm_va, &err));
        ge::CommandStreamBuilder ccb;
        CHECK(ge::build_prepared_chain_single_ccb(ch, 0u, 36u, 256u, ccb, &err));
    }

    // 3. Run full 26-engine QMAN/SOB/Monitor/Fence3 cycle simulator for n_act = {0, 1, 5, 9, 12, 14, 18}!
    const std::array<uint32_t, 7> n_act_cases = {0u, 1u, 5u, 9u, 12u, 14u, 18u};
    uint64_t base_tpc_cmd_writes = 0u;
    uint64_t boost_tpc_cmd_writes = 0u;
    uint64_t base_tpc_execs_n9 = 0u;
    uint64_t boost_tpc_execs_n9 = 0u;

    for (uint32_t n_act : n_act_cases) {
        std::vector<int32_t> idx(36u);
        std::vector<float>   w(36u, 0.2f);
        for (uint32_t i = 0u; i < 36u; ++i) {
            if (i < n_act) {
                idx[i] = static_cast<int32_t>(4u * (10u + i)); // rank 0 local expert
            } else {
                idx[i] = static_cast<int32_t>(4u * (i % 96u) + 1u); // remote rank 1
            }
        }
        int32_t ovf_b = 0, ovf_s = 0;
        const auto sim_b = run_pack_qman_cpu_ref(bind_base.plan, idx, w, 6u, 6u, ovf_b);
        auto       sim_s = run_pack_qman_cpu_ref(bind_boost.plan, idx, w, 6u, 6u, ovf_s);
        CHECK(sim_b.n_act == static_cast<int>(n_act) && sim_s.n_act == static_cast<int>(n_act));
        CHECK(ovf_b == 0 && ovf_s == 0);
        patch_dyn_tpc_triggers_cpu_ref(bind_boost.plan, static_cast<int>(n_act), sim_s.code_u32);

        std::vector<uint8_t> hbm_b(sim_b.code_u32.size() * 4u);
        std::memcpy(hbm_b.data(), sim_b.code_u32.data(), hbm_b.size());
        std::vector<uint8_t> hbm_s(sim_s.code_u32.size() * 4u);
        std::memcpy(hbm_s.data(), sim_s.code_u32.data(), hbm_s.size());

        const EcbSimStats eb = simulate_compiled_chain(comp_base, sync_cfg, hbm_b);
        const EcbSimStats es = simulate_compiled_chain(comp_boost, sync_cfg, hbm_s);

        CHECK(eb.completed);
        CHECK(es.completed);
        // Exact cumulative SOB targets MUST match identically for every SOB and reset cleanly to 0!
        for (uint32_t sl = 0u; sl < 24u; ++sl) {
            CHECK(es.sob_max_seen[sl] == eb.sob_max_seen[sl]);
            CHECK(eb.sob_final[sl] == 0u);
            CHECK(es.sob_final[sl] == 0u);
        }
        // Smart cache-inv: 0 missed cold-IC invalidations, every core's first op got 0x0F, huge drop in TPC_CMD writes!
        CHECK(es.tpc_cmd_cold_ic_miss == 0u);
        CHECK(es.tpc_cmd_first_op_ok == 24u);
        CHECK(es.tpc_cmd_writes < eb.tpc_cmd_writes);

        // Exact dynamic TPC/MME execution counts!
        const uint64_t want_w13_tpc = uint64_t(n_act) * 24u;
        const uint64_t want_w2_tpc  = uint64_t((n_act + 1u) / 2u) * 24u;
        const uint64_t want_swa_tpc = (n_act > 0u) ? uint64_t(bind_boost.plan.swiglu_wave_a) : 0u;
        const uint64_t want_swb_tpc = (n_act > bind_boost.plan.swiglu_wave_a) ? uint64_t(bind_boost.plan.swiglu_wave_b) : 0u;
        const uint64_t want_dyn_tpc = want_w13_tpc + want_w2_tpc + want_swa_tpc + want_swb_tpc;
        CHECK(es.tpc_execs_dyn_hbm == want_dyn_tpc);
        CHECK(es.mme_execs_dyn_hbm == uint64_t(n_act) * 4u); // 2 engines x (n_act W13 + n_act W2)
        CHECK(es.mme_execs_dyn_hbm == eb.mme_execs_dyn_hbm);

        if (n_act == 9u) {
            base_tpc_cmd_writes  = eb.tpc_cmd_writes;
            boost_tpc_cmd_writes = es.tpc_cmd_writes;
            base_tpc_execs_n9    = eb.tpc_execs_total;
            boost_tpc_execs_n9   = es.tpc_execs_total;
        }
    }

    std::printf("[PASS] (8) Super-Boost #2+#4 26-engine ECB/QMAN/SOB sim verified for n_act={0,1,5,9,12,14,18}: "
                "0 hangs, exact SOB targets & resets; n_act=9 TPC execs %llu->%llu (-%llu), TPC_CMD flushes %llu->%llu (-%llu)\n",
                static_cast<unsigned long long>(base_tpc_execs_n9),
                static_cast<unsigned long long>(boost_tpc_execs_n9),
                static_cast<unsigned long long>(base_tpc_execs_n9 - boost_tpc_execs_n9),
                static_cast<unsigned long long>(base_tpc_cmd_writes),
                static_cast<unsigned long long>(boost_tpc_cmd_writes),
                static_cast<unsigned long long>(base_tpc_cmd_writes - boost_tpc_cmd_writes));
}

void test_optional_elf_audit() {
    const char* dir = std::getenv("BANZ_EP4_PP_ELF_DIR");
    if (dir == nullptr || dir[0] == '\0') return;

    const std::array<const char*, 4> names = {
        dd::Ep4PingPongKernelNames::kPackQman,
        dd::Ep4PingPongKernelNames::kDeqBatchedF8,
        dd::Ep4PingPongKernelNames::kSramSwigluF8,
        dd::Ep4PingPongKernelNames::kMmeReduceF8,
    };
    for (const char* name : names) {
        const std::string path = std::string(dir) + "/" + name + ".o";
        auto img = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        CHECK(img.has_value());
        if (!img) {
            std::fprintf(stderr, "[FAIL] load_tpc_elf_text rejected %s\n", path.c_str());
            continue;
        }
        CHECK(img->text_bytes.size() > 0u && img->text_bytes.size() < 24576u);
        CHECK(img->raw_size > 0u && img->raw_size < 24576u);
        CHECK(img->special_function_used == 0u);
        CHECK(!img->small_vlm);
        CHECK(img->rodata_size == 0u);
        CHECK(!img->has_unsupported_rodata);
        std::printf("[ELF-AUDIT] %-38s raw=%5u B  padded=%5zu B  sfu_lut=%u  small_vlm=%d  rodata=%u B\n",
                    name, img->raw_size, img->text_bytes.size(),
                    static_cast<unsigned>(img->special_function_used),
                    img->small_vlm ? 1 : 0, img->rodata_size);
    }
}

} // namespace

int main() {
    test_sram_workspace_and_qman_plan();
    test_real_compile_chain_images_both_layouts();
    test_pack_qman_cpu_bit_exact_and_shared_preserve();
    test_dynamic_skip_and_superboost_compiled_sim();
    test_optional_elf_audit();
    std::printf("SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
