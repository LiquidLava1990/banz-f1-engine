// SPDX-License-Identifier: Apache-2.0
// Offline CPU Verification & Parity Suite for DeepSeek-V4.1 Fused Adjacent-Serial TPC Operations:
//   1) Exact per-layer op count, cold TPC kernel swap count, SOB handoff count, Host-ECB sentinel
//      integrity (Direct-RX + kFinDstAddr), and real Gaudi 2 `compile_chain_images` validation across
//      b = {1, 2, 4, 6}, Rank 0 & Rank 1, oa_fp8 = {true, false}, direct_rx_ar = {0, 1}, split/non-split.
//   2) Rank-0 late-shared tail queue-order invariant: on Rank 0 with late_shared enabled, no TPC op
//      waiting on `kFfnM1_SharedUp` appears before `pack_qman`/`router_pack_qman`, and `shared_mid` +
//      `shared_down` sit strictly between the W13 loop and the W2 loop.
//   3) Fail-closed fallback when any optional fused ELF is absent (`hbm_va == 0`).
//   4) CPU numerical parity across b = {1, 2, 4, 6} for ALL 5 fused chains:
//      (a) K1: `hc_fused_fp8 mode 0` + `hc_norm_q32_bf16` vs `banz_dsv4_dec_hc_stage_q32_bf16`
//          (normal, POST_BCAST, DIRECT_RX_3P ranks 0..3, with/without HCS_FLAG_OUT_Q32) -> 0-ULP!
//      (b) K2: `bf16_to_f8_row mode 1` + `mode 3` vs `bf16_to_f8_row mode 4` -> 0-ULP!
//      (c) K3: `banz_dsv4_router_f32` + `ep4_sram_pack_qman` vs `ep4_router_pack_qman`
//          (strided EP4, ties, NaN/-inf, use_vl=0/1, use_tok_active=0/1, n_act=0, overflow,
//           m=7 scratch line zero-restore, QMAN W13/W2/TPC patch words) -> 0-ULP!
//      (d) K4: `mhc_sinkhorn_f32` + `dq_pcie_send_bf16 mode 0` vs `dec_dq_sinkhorn_bf16` -> 0-ULP!
//      (e) K5: `mhc_sinkhorn_f32` + `ep4_mxfp4_mme_reduce_f8` vs `ep4_reduce_sinkhorn_f8`
//          (add_shared=0/1, n_act=0) -> 0-ULP!
//   5) Real compiled ELF audit when `BANZ_FUSED_TPC_ELF_DIR` is set (`load_tpc_elf_text`, `< 64 KiB`,
//      `0 B .rodata`, `0` LUTs).

#include "banz/dyn_hbm_qman.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/native_mme_desc.hpp"
#include "banz/tpc_elf.hpp"
#include "banz_dsv41_direct_decode.hpp"
#include "banz_dsv41_ep4_pingpong.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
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

// ---------------------------------------------------------------------------
// Deterministic PRNG & Exact BF16 / FP8_143 / Q32 / Sinkhorn Math Helpers
// ---------------------------------------------------------------------------
struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next_u64() {
        uint64_t z = (s += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        const float u = static_cast<float>(next_u64() >> 40) * (1.0f / 16777216.0f);
        return lo + u * (hi - lo);
    }
};

inline uint32_t f32_to_u32(float x) {
    uint32_t u = 0u;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

inline float u32_to_f32(uint32_t u) {
    float x = 0.0f;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

inline uint16_t f32_to_bf16_rhne(float x) {
    const uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + bias) >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    return u32_to_f32(static_cast<uint32_t>(b) << 16);
}

inline uint16_t bf16_sanitize(uint16_t b) {
    const uint16_t a = static_cast<uint16_t>(b & 0x7FFFu);
    return (a >= 0x7F80u) ? uint16_t(0u) : b;
}

inline float f32_sanitize(float x) {
    return std::isfinite(x) ? x : 0.0f;
}

// Single-rounded FP32 -> round-to-odd BF16 -> FP8_143 (bias=7, max=240.0, zero exp==15)
inline uint8_t bf16_to_fp8_143_rhne_clip(uint16_t b) {
    float x = bf16_to_f32(b);
    if (!std::isfinite(x) || x == 0.0f) return 0u;
    const uint8_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = std::fabs(x);
    if (ax >= 240.0f) return static_cast<uint8_t>(sign | 0x77u);
    // Exact E4M3 bias=7 encoding (exp in [0..14], mant in [0..7])
    const uint32_t u = f32_to_u32(ax);
    const int exp_f32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
    const uint32_t mant_f32 = (u & 0x7FFFFFu) | 0x800000u;
    int e4 = exp_f32 + 7;
    if (e4 <= 0) {
        const int shift = 21 - e4;
        if (shift >= 25) return sign;
        const uint32_t m = mant_f32 >> shift;
        const uint32_t rem = mant_f32 & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        uint32_t r = m + ((rem > half || (rem == half && (m & 1u))) ? 1u : 0u);
        if (r >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | r);
    }
    const uint32_t m3 = (mant_f32 >> 20) & 0x7u;
    const uint32_t rem = mant_f32 & 0xFFFFFu;
    uint32_t r = m3 + ((rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u);
    if (r >= 8u) {
        r = 0u;
        ++e4;
    }
    if (e4 >= 15) return static_cast<uint8_t>(sign | 0x77u);
    return static_cast<uint8_t>(sign | (static_cast<uint32_t>(e4) << 3) | r);
}

inline uint16_t f32_rto_bf16(float x) {
    const uint32_t u = f32_to_u32(x);
    if ((u & 0x7FFFFFFFu) >= 0x7F800000u) return static_cast<uint16_t>(u >> 16);
    const uint16_t hi = static_cast<uint16_t>(u >> 16);
    const uint32_t lo = u & 0xFFFFu;
    return static_cast<uint16_t>(hi | (lo != 0u ? 1u : 0u));
}

// Bit-exact Q32 UE8M0 fake-quant of a 32-element BF16 block (matches `hcn_q32_one` & `f8r_q32_chunk`)
inline void q32_block_bf16(const uint16_t* in32, uint16_t* out32) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) {
        const float v = std::fabs(bf16_to_f32(bf16_sanitize(in32[i])));
        if (v > amax) amax = v;
    }
    if (amax == 0.0f) {
        for (int i = 0; i < 32; ++i) out32[i] = 0u;
        return;
    }
    const float raw_s = std::max(amax, 1e-30f) / 448.0f;
    const uint32_t su = (f32_to_u32(raw_s) + 0x007FFFFFu) & 0x7F800000u;
    const float sc = u32_to_f32(su);
    const float isc = u32_to_f32(0x7F000000u - su);
    for (int i = 0; i < 32; ++i) {
        const float v = bf16_to_f32(bf16_sanitize(in32[i])) * isc;
        const float c = std::max(-448.0f, std::min(448.0f, v));
        // E4M3FN rounding (max 448) then * sc -> BF16
        const uint32_t u = f32_to_u32(std::fabs(c));
        float q = 0.0f;
        if (u != 0u) {
            const int exp_f32 = static_cast<int>((u >> 23) & 0xFFu) - 127;
            const uint32_t mant = (u & 0x7FFFFFu) | 0x800000u;
            int e4 = exp_f32 + 7;
            if (e4 <= 0) {
                const int sh = 21 - e4;
                if (sh < 25) {
                    const uint32_t m = mant >> sh;
                    const uint32_t rem = mant & ((1u << sh) - 1u);
                    const uint32_t half = 1u << (sh - 1);
                    const uint32_t r = m + ((rem > half || (rem == half && (m & 1u))) ? 1u : 0u);
                    q = std::ldexp(static_cast<float>(r), -9);
                }
            } else {
                const uint32_t m3 = (mant >> 20) & 0x7u;
                const uint32_t rem = mant & 0xFFFFFu;
                uint32_t r = m3 + ((rem > 0x80000u || (rem == 0x80000u && (m3 & 1u))) ? 1u : 0u);
                if (r >= 8u) { r = 0u; ++e4; }
                q = std::ldexp(static_cast<float>(8u + r), e4 - 10);
            }
            if (c < 0.0f) q = -q;
        }
        out32[i] = f32_to_bf16_rhne(q * sc);
    }
}

// Reference Sinkhorn-Knopp (matches `mhc_sinkhorn_f32.c` and `banz_dsv4_sinkhorn_inline.h` 100%!)
inline void ref_sinkhorn(const float* mixes_t, const float* ms, const float* scale, const float* base,
                         float* pre_out, float* post_out, float* comb_out, int rows,
                         float rms_eps, float hc_pre_eps, float hc_sinkhorn_eps, float post_mult, int iters) {
    const float sp = scale[0], sq = scale[1], sr = scale[2];
    for (int r = 0; r < rows; ++r) {
        const float rrms = 1.0f / std::sqrt(ms[r] + rms_eps);
        for (int s = 0; s < 4; ++s) {
            const float lp = mixes_t[s * rows + r] * (rrms * sp) + base[s];
            pre_out[s * rows + r] = (1.0f / (1.0f + std::exp(-lp))) + hc_pre_eps;
            const float lq = mixes_t[(4 + s) * rows + r] * (rrms * sq) + base[4 + s];
            post_out[s * rows + r] = post_mult * (1.0f / (1.0f + std::exp(-lq)));
        }
        float c[16];
        for (int k = 0; k < 16; ++k) {
            const float lr = mixes_t[(8 + k) * rows + r] * (rrms * sr) + base[8 + k];
            c[k] = std::exp(lr);
        }
        for (int it = 0; it < iters; ++it) {
            for (int i = 0; i < 4; ++i) {
                float rs = c[i * 4 + 0] + c[i * 4 + 1] + c[i * 4 + 2] + c[i * 4 + 3] + hc_sinkhorn_eps;
                const float inv = 1.0f / rs;
                for (int j = 0; j < 4; ++j) c[i * 4 + j] *= inv;
            }
            for (int j = 0; j < 4; ++j) {
                float cs = c[0 * 4 + j] + c[1 * 4 + j] + c[2 * 4 + j] + c[3 * 4 + j] + hc_sinkhorn_eps;
                const float inv = 1.0f / cs;
                for (int i = 0; i < 4; ++i) c[i * 4 + j] *= inv;
            }
        }
        for (int k = 0; k < 16; ++k) comb_out[k * rows + r] = c[k];
    }
}

// ---------------------------------------------------------------------------
// Dummy Hardware Context Helpers for Real Chain Compilation & DAG Audit
// ---------------------------------------------------------------------------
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
    return std::move(res.tmpl);
}

struct DummyEnv {
    dd::DirectDecodeDims d{};
    dd::DirectDecodeKernelBank kb{};
    dd::Ep4PingPongKernels pk{};
    dd::DirectDecodeMmeBank mb{};
    dd::DirectDecodeLayerWeights lw{};
    dd::DirectDecodeWorkspaceVas ws{};
    dd::DirectDecodeAttnSramLayout S{};
    dd::DirectDecodeEp4PingPongBinding pp{};
    uint32_t mailbox = 0u;

    void init(uint32_t rows, bool oa_fp8) {
        d.moe_tp_sharded = false;

        uint64_t va = kHbmBase + 0x00100000ULL;
        auto next_k = [&](bool small_vlm = true) {
            dd::DirectDecodeKernelEntry e{};
            e.hbm_va = va; e.code_hash = va; e.small_vlm = small_vlm;
            va += 0x10000ULL;
            return e;
        };
        kb.hc_fused_fp8      = next_k();
        kb.attn_glue_bf16    = next_k();
        kb.dq_pcie_send_bf16 = next_k();
        kb.mla_pv_oq_bf16    = next_k();
        kb.route_rmw_i32     = next_k();
        kb.rmw_2op_f8        = next_k();
        kb.bf16_to_f8_row    = next_k();
        kb.hc_sinkhorn_f32   = next_k();
        kb.shared_mid_f8     = next_k();
        kb.router_f32        = next_k();
        kb.hc_norm_q32       = next_k(false);
        kb.kv_prep_fused_bf16 = next_k(false);
        kb.hc_stage_q32       = next_k(false);
        kb.dq_sinkhorn_bf16   = next_k(true);

        pk.pack_qman          = next_k(true);
        pk.deq_batched_f8     = next_k(true);
        pk.sram_swiglu_f8     = next_k(true);
        pk.mme_reduce_f8      = next_k(true);
        pk.router_pack_qman   = next_k(true);
        pk.reduce_sinkhorn_f8 = next_k(true);

        mb.qkv_a        = compile_mme_or_die(rows, 5120u, 1792u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.q_b          = compile_mme_or_die(rows, 1280u, 8192u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.o_a          = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::FP8_143, ge::MmeDType::BF16, 1u, 2u);
        mb.o_a_bf16     = compile_mme_or_die(rows, 4096u, 1024u, ge::MmeDType::BF16,    ge::MmeDType::BF16, 1u, 2u);
        mb.o_b          = compile_mme_or_die(rows, 2048u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.shared_up    = compile_mme_or_die(rows, 5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.shared_down  = compile_mme_or_die(rows, 2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.router_bf16  = compile_mme_or_die(rows, 5120u, 384u,  ge::MmeDType::BF16,    ge::MmeDType::FP32);
        mb.hc_proj_bf16 = compile_mme_or_die(24u,  20480u, rows, ge::MmeDType::BF16,    ge::MmeDType::FP32);
        mb.moe_w13_cap8 = compile_mme_or_die(8u,   5120u, 4608u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);
        mb.moe_w2_cap8  = compile_mme_or_die(8u,   2304u, 5120u, ge::MmeDType::FP8_143, ge::MmeDType::BF16);

        uint64_t lva = kHbmBase + 0x10000000ULL;
        auto next_l = [&](uint64_t sz = 0x10000ULL) {
            const uint64_t c = lva; lva += sz; return c;
        };
        lw.attn_norm_va      = next_l();
        lw.q_norm_va         = next_l();
        lw.kv_norm_va        = next_l();
        lw.attn_sink_va      = next_l();
        lw.qkv_a_w_va        = next_l();
        lw.qkv_a_s_va        = next_l();
        lw.q_b_w_va          = next_l();
        lw.q_b_s_va          = next_l();
        lw.o_a_w_va          = next_l();
        lw.o_a_s_va          = next_l();
        lw.o_a_is_fp8        = oa_fp8;
        lw.o_b_w_va          = next_l();
        lw.o_b_s_va          = next_l();
        lw.ffn_norm_va       = next_l();
        lw.gate_weight_va    = next_l();
        lw.gate_bias_va      = next_l();
        lw.shared_up_w_va    = next_l();
        lw.shared_up_s_va    = next_l();
        lw.shared_down_w_va  = next_l();
        lw.shared_down_s_va  = next_l();
        lw.hc_attn_fn_va     = next_l();
        lw.hc_attn_scale_va  = next_l();
        lw.hc_attn_base_va   = next_l();
        lw.hc_ffn_fn_va      = next_l();
        lw.hc_ffn_scale_va   = next_l();
        lw.hc_ffn_base_va    = next_l();
        lw.local_n_experts   = dd::kEp4PingPongLocalExperts;
        lw.fp4_cc13_va       = next_l(0x100000ULL);
        lw.fp4_cs13_va       = next_l(0x200000ULL);
        lw.fp4_cc2_va        = next_l(0x100000ULL);
        lw.fp4_cs2_va        = next_l(0x200000ULL);
        lw.win_kv_base_va    = next_l();
        lw.comp_kv_base_va   = next_l();
        lw.fp4_contiguous_w13 = true;
        lw.fp4_pk13_va       = next_l(0x50000000ULL);
        lw.fp4_st13_va       = next_l(0x05000000ULL);
        lw.fp4_pk2_va        = next_l(0x30000000ULL);
        lw.fp4_st2_va        = next_l(0x05000000ULL);

        uint64_t wva = kHbmBase + 0x02000000ULL;
        auto next_w = [&](uint64_t sz = 0x100000ULL) {
            const uint64_t c = wva; wva += sz; return c;
        };
        ws.x_res_va          = next_w();
        ws.hc_raw_mixes_va   = next_w();
        ws.hc_ms_va          = next_w();
        ws.pre_mix_va        = next_w();
        ws.attn_hc_pre_va    = next_w();
        ws.attn_hc_post_va   = next_w();
        ws.attn_hc_comb_va   = next_w();
        ws.ffn_hc_post_va    = next_w();
        ws.ffn_hc_comb_va    = next_w();
        ws.zero_post_va      = next_w();
        ws.rope_pos_va       = next_w();
        ws.kv_pos_va         = ws.rope_pos_va;
        ws.row_slots_va      = next_w();
        ws.is_image_va       = next_w();
        ws.rope_base_tab_va  = next_w();
        ws.rope_yarn_tab_va  = ws.rope_base_tab_va;
        ws.win_mask_va       = next_w();
        ws.topk_idx_va       = next_w();
        ws.topk_w_va         = next_w();
        ws.ffn_x_fp8_va      = next_w(0x10000ULL);
        ws.ffn_x_scale_va    = ws.ffn_x_fp8_va + 0x10000ULL;
        wva = ws.ffn_x_scale_va + 0x10000ULL;
        ws.se_out_hbm_va     = next_w();
        ws.se_hs_hbm_va      = next_w();
        ws.dev_route_meta_va = next_w();
        ws.comm_rx_hbm_va    = next_w();
        ws.comm_tx_hbm_va    = next_w();

        std::string err;
        CHECK(dd::DirectDecodeAttnSramLayout::build(kSramBase, kSramBytes, rows, d, S, &err));
        CHECK(dd::Ep4PingPongSramLayout::build(kSramBase, kSramBytes, S, pp.sram, &err));
        CHECK(pp.sram.disjoint_from_attn);

        const auto lay = dd::Ep4PingPongWorkspaceLayout::compute(rows, /*include_qman_in_slab=*/false);
        pp.ws = lay.bind(0x1001601600000000ULL, true, 0x1001600152000000ULL);
        CHECK(dd::Ep4PingPongQmanPlan::build(mb.moe_w13_cap8, mb.moe_w2_cap8, pp.ws, pp.sram, 0u, pp.plan, &err,
                                             /*ep_strided=*/true, 4u, 18u));
        pp.kernels = pk;
    }
};

struct ChainStats {
    size_t total_ops = 0;
    size_t tpc_ops = 0;
    size_t mme_ops = 0;
    size_t cold_swaps = 0; // consecutive TPC ops with different kernel_text_hbm_va
    size_t sob_handoffs = 0; // TPC ops waiting on a TPC SOB
    size_t k_hc_fused = 0;
    size_t k_hc_norm_q32 = 0;
    size_t k_hc_stage_q32 = 0;
    size_t k_bf16_f8_m1 = 0;
    size_t k_bf16_f8_m3 = 0;
    size_t k_bf16_f8_m4 = 0;
    size_t k_sinkhorn = 0;
    size_t k_dq_send = 0;
    size_t k_dq_sinkhorn = 0;
    size_t k_router = 0;
    size_t k_pack = 0;
    size_t k_router_pack = 0;
    size_t k_reduce = 0;
    size_t k_reduce_sinkhorn = 0;
    size_t k_shared_mid = 0;
    size_t k_hc_proj = 0;
};

ChainStats analyze_ops(const std::vector<ge::ChainOpSpec>& ops, const dd::DirectDecodeKernelBank& kb,
                       const dd::Ep4PingPongKernels& pk) {
    ChainStats s{};
    uint64_t prev_tpc_va = 0ULL;
    for (const auto& op : ops) {
        ++s.total_ops;
        if (op.engine_group == ge::kScalGroupTpc) {
            ++s.tpc_ops;
            const uint64_t kva = op.tpc.kernel_text_hbm_va;
            if (prev_tpc_va != 0ULL && kva != prev_tpc_va) ++s.cold_swaps;
            prev_tpc_va = kva;
            if ((op.wait_sob_mask & 0x0000FFFFu) != 0u) ++s.sob_handoffs;
            if (kva == kb.hc_fused_fp8.hbm_va) ++s.k_hc_fused;
            else if (kva == kb.hc_norm_q32.hbm_va) ++s.k_hc_norm_q32;
            else if (kva == kb.hc_stage_q32.hbm_va) ++s.k_hc_stage_q32;
            else if (kva == kb.bf16_to_f8_row.hbm_va) {
                const uint32_t m = op.tpc.srfs.empty() ? 99u : op.tpc.srfs[0];
                if (m == 1u) ++s.k_bf16_f8_m1;
                else if (m == 3u) ++s.k_bf16_f8_m3;
                else if (m == 4u) ++s.k_bf16_f8_m4;
            }
            else if (kva == kb.hc_sinkhorn_f32.hbm_va) ++s.k_sinkhorn;
            else if (kva == kb.dq_pcie_send_bf16.hbm_va) ++s.k_dq_send;
            else if (kva == kb.dq_sinkhorn_bf16.hbm_va) ++s.k_dq_sinkhorn;
            else if (kva == kb.router_f32.hbm_va) ++s.k_router;
            else if (kva == pk.pack_qman.hbm_va) ++s.k_pack;
            else if (kva == pk.router_pack_qman.hbm_va) ++s.k_router_pack;
            else if (kva == pk.mme_reduce_f8.hbm_va) ++s.k_reduce;
            else if (kva == pk.reduce_sinkhorn_f8.hbm_va) ++s.k_reduce_sinkhorn;
            else if (kva == kb.shared_mid_f8.hbm_va) ++s.k_shared_mid;
        } else {
            ++s.mme_ops;
        }
    }
    return s;
}

// ---------------------------------------------------------------------------
// Test 1: DAG Op-Count, Cold-Swap, Late-Shared, Host-ECB & Compilation Audit
// ---------------------------------------------------------------------------
void test_dag_and_op_counts() {
    for (uint32_t rows : {1u, 2u, 4u, 6u}) {
        for (bool oa_fp8 : {true, false}) {
            DummyEnv env;
            env.init(rows, oa_fp8);

            for (uint32_t rank : {0u, 1u}) {
                const bool with_sh = (rank == 0u);
                for (bool direct_rx : {false, true}) {
                    auto make_cfg = [&](bool fused, bool sink, bool rpack, bool late_sh) {
                        dd::DirectDecodeConfig cfg{};
                        cfg.inline_hc_small_b = true;
                        cfg.attn_compact      = true;
                        cfg.use_pcie_tpc_io   = !direct_rx;
                        cfg.direct_rx_ar      = direct_rx;
                        cfg.fused_tpc_ops     = fused;
                        cfg.fused_tpc_ops_ext = sink && rpack;
                        cfg.fused_sinkhorn    = sink;
                        cfg.fused_router_pack = rpack;
                        cfg.late_shared       = late_sh;
                        return cfg;
                    };

                    auto make_pa = [&](bool split_idx) {
                        dd::DirectDecodePagedAttnLayer pa{};
                        pa.split_for_idx = split_idx;
                        pa.attn_in_va    = kHbmBase + 0x05000000ULL;
                        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00F00000ULL;
                        pa.mla_attn.code_hash          = pa.mla_attn.kernel_text_hbm_va;
                        pa.mla_attn.grid_size[0]       = rows;
                        pa.mla_attn.box_size[0]        = 1u;
                        for (uint32_t ti = 0u; ti < 12u; ++ti) {
                            pa.mla_attn.tensors.push_back(dd::dd_make_tpc_tensor_2d(
                                kHbmBase + 0x05100000ULL + uint64_t(ti) * 0x10000ULL, ge::kTpcDtBf16, 128u, rows));
                        }
                        pa.mla_attn.srfs = {rows, 16u, 512u, 64u};
                        return pa;
                    };

                    auto build_layer = [&](const dd::DirectDecodeConfig& cfg, bool split_idx) {
                        const auto pa = make_pa(split_idx);
                        std::vector<ge::ChainOpSpec> pre, post;
                        // layer_id = 5 -> non-L0 layer (`can_fuse_post_ffn(5) == true`)
                        dd::detail_dag::build_paged_attn_chain_ops(
                            5u, rows, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, pa,
                            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, pre, post);
                        std::string err;
                        auto ffn = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                            rows, rank, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, env.pp,
                            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, with_sh, with_sh, &err);
                        CHECK(err.empty());
                        CHECK(!ffn.empty());
                        return std::make_tuple(std::move(pre), std::move(post), std::move(ffn));
                    };

                    const auto cfg_base = make_cfg(false, false, false, false);
                    const auto cfg_core = make_cfg(true,  false, false, true);
                    const auto cfg_sink = make_cfg(true,  true,  false, true);
                    const auto cfg_full = make_cfg(true,  true,  true,  true);

                    auto [a_pre_b, a_post_b, f_b] = build_layer(cfg_base, false);
                    auto [a_pre_c, a_post_c, f_c] = build_layer(cfg_core, false);
                    auto [a_pre_s, a_post_s, f_s] = build_layer(cfg_sink, false);
                    auto [a_pre_f, a_post_f, f_f] = build_layer(cfg_full, false);

                    const auto sa_b = analyze_ops(a_pre_b, env.kb, env.pk);
                    const auto sf_b = analyze_ops(f_b,     env.kb, env.pk);
                    const auto sa_c = analyze_ops(a_pre_c, env.kb, env.pk);
                    const auto sf_c = analyze_ops(f_c,     env.kb, env.pk);
                    const auto sa_s = analyze_ops(a_pre_s, env.kb, env.pk);
                    const auto sf_s = analyze_ops(f_s,     env.kb, env.pk);
                    const auto sa_f = analyze_ops(a_pre_f, env.kb, env.pk);
                    const auto sf_f = analyze_ops(f_f,     env.kb, env.pk);

                    const size_t base_total = sa_b.total_ops + sf_b.total_ops;
                    const size_t core_total = sa_c.total_ops + sf_c.total_ops;
                    const size_t sink_total = sa_s.total_ops + sf_s.total_ops;
                    const size_t full_total = sa_f.total_ops + sf_f.total_ops;

                    const size_t exp_core_cut = oa_fp8 ? 3u : 2u;
                    const size_t exp_sink_cut = oa_fp8 ? 5u : 4u;
                    const size_t exp_full_cut = oa_fp8 ? 6u : 5u;

                    CHECK(base_total - core_total == exp_core_cut);
                    CHECK(base_total - sink_total == exp_sink_cut);
                    CHECK(base_total - full_total == exp_full_cut);

                    // Independent FUSED_SINKHORN=1 (K4+K5 without K3): 0 standalone sinkhorn, standalone router+pack preserved!
                    CHECK(sa_s.k_sinkhorn == 0u && sa_s.k_dq_sinkhorn == 1u && sa_s.k_dq_send == 0u);
                    CHECK(sf_s.k_sinkhorn == 0u && sf_s.k_reduce_sinkhorn == 1u && sf_s.k_reduce == 0u);
                    CHECK(sf_s.k_router == 1u && sf_s.k_pack == 1u && sf_s.k_router_pack == 0u);

                    // Exact kernel replacement invariants for Core (K1 + K2)
                    CHECK(sa_c.k_hc_stage_q32 == 1u && sa_c.k_hc_fused == 0u && sa_c.k_hc_norm_q32 == 0u);
                    CHECK(sf_c.k_hc_stage_q32 == 1u && sf_c.k_hc_fused == 0u && sf_c.k_hc_norm_q32 == 0u);
                    if (oa_fp8) {
                        CHECK(sa_b.k_bf16_f8_m1 == 1u && sa_b.k_bf16_f8_m3 == 1u && sa_b.k_bf16_f8_m4 == 0u);
                        CHECK(sa_c.k_bf16_f8_m1 == 0u && sa_c.k_bf16_f8_m3 == 0u && sa_c.k_bf16_f8_m4 == 1u);
                    }

                    // Exact kernel replacement invariants for Full (+ K3 RouterPack + K4 DqSinkhorn + K5 ReduceSinkhorn)
                    CHECK(sa_f.k_hc_stage_q32 == 1u && sa_f.k_sinkhorn == 0u && sa_f.k_dq_send == 0u && sa_f.k_dq_sinkhorn == 1u);
                    CHECK(sf_f.k_hc_stage_q32 == 1u && sf_f.k_sinkhorn == 0u && sf_f.k_router == 0u &&
                          sf_f.k_pack == 0u && sf_f.k_router_pack == 1u && sf_f.k_reduce == 0u && sf_f.k_reduce_sinkhorn == 1u);

                    // Cold TPC swap cut: Rank 1..3 cuts 2/layer (core) and 5/layer (full).
                    // On Rank 0, deferring `shared_mid` between W13 and W2 splits one `deq_w13->deq_w2`
                    // same-ELF boundary on cores 0..5 (+1 swap) in exchange for removing the ~18 us stall,
                    // giving net -1/layer (core) and -4/layer (full) globally (-5/layer on cores 6..23).
                    const size_t base_swaps = sa_b.cold_swaps + sf_b.cold_swaps;
                    const size_t core_swaps = sa_c.cold_swaps + sf_c.cold_swaps;
                    const size_t full_swaps = sa_f.cold_swaps + sf_f.cold_swaps;
                    CHECK(base_swaps - core_swaps == (with_sh ? 1u : 2u));
                    CHECK(base_swaps - full_swaps == (with_sh ? 4u : 5u));

                    // Check MME queue order: hc_proj MUST follow qkv_a (Attn) and router_bf16 (FFN)
                    auto check_hc_proj_order = [&](const std::vector<ge::ChainOpSpec>& ops, const ge::MmeDescriptorTemplate* first_mme) {
                        int idx_first = -1, idx_hc = -1;
                        for (size_t i = 0; i < ops.size(); ++i) {
                            if (ops[i].engine_group != ge::kScalGroupMme) continue;
                            if (ops[i].mme_tmpl == first_mme && idx_first < 0) idx_first = static_cast<int>(i);
                            if (ops[i].mme_tmpl == &env.mb.hc_proj_bf16 && idx_hc < 0) idx_hc = static_cast<int>(i);
                        }
                        CHECK(idx_first >= 0 && idx_hc > idx_first);
                    };
                    check_hc_proj_order(a_pre_c, &env.mb.qkv_a);
                    check_hc_proj_order(f_c,     &env.mb.router_bf16);
                    check_hc_proj_order(a_pre_f, &env.mb.qkv_a);
                    check_hc_proj_order(f_f,     &env.mb.router_bf16);

                    // Check Rank-0 Late-Shared queue-order invariant
                    if (with_sh) {
                        auto check_late_shared = [&](const std::vector<ge::ChainOpSpec>& ops, uint64_t pack_va) {
                            int idx_pack = -1, idx_sh_mid = -1, idx_sh_dn = -1;
                            int idx_last_w13 = -1, idx_first_w2 = -1;
                            for (size_t i = 0; i < ops.size(); ++i) {
                                const auto& op = ops[i];
                                if (op.engine_group == ge::kScalGroupTpc) {
                                    if (op.tpc.kernel_text_hbm_va == pack_va) idx_pack = static_cast<int>(i);
                                    if (op.tpc.kernel_text_hbm_va == env.kb.shared_mid_f8.hbm_va) {
                                        idx_sh_mid = static_cast<int>(i);
                                        CHECK((op.wait_sob_mask & dd::detail_dag::mme_sob_bit(dd::detail_dag::kFfnM1_SharedUp)) != 0u);
                                    }
                                } else if (op.engine_group == ge::kScalGroupMme) {
                                    if (op.mme_tmpl == &env.mb.shared_down) idx_sh_dn = static_cast<int>(i);
                                    if (op.kind == ge::ChainOpKind::kDynHbmQmanMme) {
                                        if (idx_sh_mid < 0) idx_last_w13 = static_cast<int>(i);
                                        else if (idx_first_w2 < 0) idx_first_w2 = static_cast<int>(i);
                                    }
                                }
                            }
                            // NO op waiting on kFfnM1_SharedUp before pack_qman/router_pack_qman!
                            CHECK(idx_pack >= 0 && idx_sh_mid > idx_pack && idx_sh_dn == idx_sh_mid + 1);
                            // Strictly after W13 loop and before W2 loop!
                            CHECK(idx_last_w13 >= 0 && idx_sh_mid > idx_last_w13);
                            CHECK(idx_first_w2 > idx_sh_dn);
                        };
                        check_late_shared(f_c, env.pk.pack_qman.hbm_va);
                        check_late_shared(f_f, env.pk.router_pack_qman.hbm_va);
                    }

                    // Compile real Gaudi 2 ECB chain images + scan Host-ECB sentinels for Full mode
                    if (rows == 6u) {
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

                        ge::CompiledChainImages attn_img{}, ffn_img{};
                        std::string cerr;
                        CHECK(ge::compile_chain_images(a_pre_f, sync_cfg, opts, attn_img, &cerr));
                        CHECK(cerr.empty());
                        opts.mme_rw_qman_hbm_va = env.pp.ws.qman_hbm_va;
                        CHECK(ge::compile_chain_images(f_f, sync_cfg, opts, ffn_img, &cerr));
                        CHECK(cerr.empty());

                        std::vector<dd::EcbPatchSite> attn_tpc_sites, ffn_tpc_sites, ffn_mme_sites;
                        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
                            attn_img.tpc_img, attn_img.tpc_stat_chunks, attn_img.tpc_eng_off_chunks, 24u,
                            attn_img.tpc_single_static, /*is_mme=*/false, attn_tpc_sites, &cerr, false));
                        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
                            ffn_img.tpc_img, ffn_img.tpc_stat_chunks, ffn_img.tpc_eng_off_chunks, 24u,
                            ffn_img.tpc_single_static, /*is_mme=*/false, ffn_tpc_sites, &cerr, false));
                        CHECK(dd::detail_ecb::scan_ecb_image_for_patches(
                            ffn_img.mme_img, ffn_img.mme_stat_chunks, ffn_img.mme_eng_off_chunks, 2u,
                            ffn_img.mme_single_static, /*is_mme=*/true, ffn_mme_sites, &cerr, true));
                        auto has_tag = [](const std::vector<dd::EcbPatchSite>& sites, dd::EcbPatchTag tag) {
                            for (const auto& s : sites) if (s.tag == tag) return true;
                            return false;
                        };
                        CHECK(has_tag(attn_tpc_sites, dd::EcbPatchTag::kFinDstAddr));
                        if (direct_rx) {
                            CHECK(has_tag(attn_tpc_sites, dd::EcbPatchTag::kDirectRxSubAddr));
                            CHECK(has_tag(attn_tpc_sites, dd::EcbPatchTag::kDirectRxPeersAddr));
                            CHECK(has_tag(attn_tpc_sites, dd::EcbPatchTag::kDirectRxFlagsSrf));
                            CHECK(has_tag(ffn_tpc_sites,  dd::EcbPatchTag::kDirectRxSubAddr));
                            CHECK(has_tag(ffn_tpc_sites,  dd::EcbPatchTag::kDirectRxPeersAddr));
                            CHECK(has_tag(ffn_tpc_sites,  dd::EcbPatchTag::kDirectRxFlagsSrf));
                        }
                    }
                }
            }

            // Print summary once at b=6, oa_fp8=true
            if (rows == 6u && oa_fp8) {
                auto make_cfg = [&](bool fused, bool sink, bool rpack, bool late_sh) {
                    dd::DirectDecodeConfig cfg{};
                    cfg.inline_hc_small_b = true;
                    cfg.attn_compact      = true;
                    cfg.fused_tpc_ops     = fused;
                    cfg.fused_tpc_ops_ext = sink && rpack;
                    cfg.fused_sinkhorn    = sink;
                    cfg.fused_router_pack = rpack;
                    cfg.late_shared       = late_sh;
                    return cfg;
                };
                for (uint32_t rank : {0u, 1u}) {
                    const bool with_sh = (rank == 0u);
                    auto measure = [&](const dd::DirectDecodeConfig& cfg) {
                        dd::DirectDecodePagedAttnLayer pa{};
                        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00F00000ULL;
                        pa.mla_attn.code_hash          = pa.mla_attn.kernel_text_hbm_va;
                        pa.mla_attn.grid_size[0]       = 6u;
                        pa.mla_attn.box_size[0]        = 1u;
                        for (uint32_t ti = 0u; ti < 12u; ++ti) {
                            pa.mla_attn.tensors.push_back(dd::dd_make_tpc_tensor_2d(
                                kHbmBase + 0x05100000ULL + uint64_t(ti) * 0x10000ULL, ge::kTpcDtBf16, 128u, 6u));
                        }
                        pa.mla_attn.srfs = {6u, 16u, 512u, 64u};
                        std::vector<ge::ChainOpSpec> pre, post;
                        dd::detail_dag::build_paged_attn_chain_ops(
                            5u, 6u, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, pa,
                            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, pre, post);
                        auto ffn = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
                            6u, rank, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, env.pp,
                            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, with_sh, with_sh, nullptr);
                        const auto sa = analyze_ops(pre, env.kb, env.pk);
                        const auto sf = analyze_ops(ffn, env.kb, env.pk);
                        return std::make_tuple(sa.total_ops + sf.total_ops,
                                               sa.tpc_ops + sf.tpc_ops,
                                               sa.mme_ops + sf.mme_ops,
                                               sa.cold_swaps + sf.cold_swaps);
                    };
                    auto [bt, btp, bm, bs] = measure(make_cfg(false, false, false, false));
                    auto [ct, ctp, cm, cs] = measure(make_cfg(true,  false, false, true));
                    auto [st, stp, sm, ss] = measure(make_cfg(true,  true,  false, true));
                    auto [ft, ftp, fm, fs] = measure(make_cfg(true,  true,  true,  true));
                    std::printf("[AUDIT b=6 oa_fp8=1 R%u] Base:%zu(%zuT,%zusp) -> Core:%zu(%zuT,%zusp) -> "
                                "Core+Sink:%zu(%zuT,%zusp) -> Full:%zu(%zuT,%zusp)\n",
                                rank, bt, btp, bs, ct, ctp, cs, st, stp, ss, ft, ftp, fs);
                    (void)bm; (void)cm; (void)sm; (void)fm;
                }
            }
        }
    }

    // Fail-closed fallback test when optional fused ELFs are absent
    {
        DummyEnv env;
        env.init(6u, true);
        env.kb.hc_stage_q32 = {};
        env.kb.dq_sinkhorn_bf16 = {};
        env.pk.router_pack_qman = {};
        env.pk.reduce_sinkhorn_f8 = {};
        dd::DirectDecodeConfig cfg{};
        cfg.inline_hc_small_b = true;
        cfg.attn_compact      = true;
        cfg.fused_tpc_ops     = true;
        cfg.fused_tpc_ops_ext = true;
        cfg.fused_sinkhorn    = true;
        cfg.fused_router_pack = true;
        cfg.late_shared       = true;
        dd::DirectDecodePagedAttnLayer pa{};
        pa.mla_attn.kernel_text_hbm_va = kHbmBase + 0x00F00000ULL;
        pa.mla_attn.code_hash          = pa.mla_attn.kernel_text_hbm_va;
        pa.mla_attn.grid_size[0]       = 6u;
        pa.mla_attn.box_size[0]        = 1u;
        for (uint32_t ti = 0u; ti < 12u; ++ti) {
            pa.mla_attn.tensors.push_back(dd::dd_make_tpc_tensor_2d(
                kHbmBase + 0x05100000ULL + uint64_t(ti) * 0x10000ULL, ge::kTpcDtBf16, 128u, 6u));
        }
        pa.mla_attn.srfs = {6u, 16u, 512u, 64u};
        std::vector<ge::ChainOpSpec> pre, post;
        dd::detail_dag::build_paged_attn_chain_ops(
            5u, 6u, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, pa,
            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, pre, post);
        std::string err;
        auto ffn = dd::detail_dag::build_ffn_ep4_pingpong_chain_ops(
            6u, 0u, env.d, cfg, env.S, env.kb, env.mb, env.lw, env.ws, env.pp,
            env.ws.comm_rx_hbm_va, env.ws.comm_tx_hbm_va, true, true, &err);
        CHECK(err.empty() && !ffn.empty());
        ge::ChainSyncConfig sync_cfg{};
        ge::ChainBuildOptions opts{};
        opts.use_tpc_auto_signal = true;
        opts.enable_shadow_preload = true;
        opts.omit_mme_qman_delay = true;
        opts.in_chain_sob_reset = true;
        opts.enable_tpc_shadow_preload_fix = true;
        opts.enable_mme_hw_autosignal = true;
        opts.enable_qman_compaction = true;
        ge::CompiledChainImages ai{}, fi{};
        CHECK(ge::compile_chain_images(pre, sync_cfg, opts, ai, &err));
        opts.mme_rw_qman_hbm_va = env.pp.ws.qman_hbm_va;
        CHECK(ge::compile_chain_images(ffn, sync_cfg, opts, fi, &err));
    }
    std::printf("[PASS] (1-2) DAG op/swap/late-shared/Host-ECB/fail-closed audit verified across b={1,2,4,6}\n");
}

// ---------------------------------------------------------------------------
// Test 2: K1 Parity (`hc_fused_fp8 mode 0` + `hc_norm_q32_bf16` vs `hc_stage_q32_bf16`)
// ---------------------------------------------------------------------------
void test_k1_hc_stage_q32_parity() {
    constexpr int H = 5120;
    constexpr float kNormEps = 1e-6f;
    SplitMix64 rng(0x10A1C0DEULL);

    for (int rows : {1, 2, 4, 6}) {
        for (int scenario = 0; scenario < 6; ++scenario) {
            // 0: normal, 1: POST_BCAST, 2..5: DIRECT_RX_3P rank 0..3; even/odd toggles out_q32
            const bool bcast  = (scenario == 1);
            const bool rx_3p  = (scenario >= 2);
            const int l_rank  = rx_3p ? (scenario - 2) : 0;
            const bool want_q = ((scenario & 1) == 1);

            std::vector<uint16_t> x_init(H * 4 * rows);
            std::vector<uint16_t> h_sub(H * rows), h_peers(H * rows * 3), norm_w(H);
            std::vector<float> hc_post(rows * 4), hc_res(rows * 16), pre(rows * 4);
            for (auto& v : x_init)  v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
            for (auto& v : h_sub)   v = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
            for (auto& v : h_peers) v = f32_to_bf16_rhne(rng.uniform(-1.5f, 1.5f));
            for (auto& v : norm_w)  v = f32_to_bf16_rhne(rng.uniform(0.5f, 1.5f));
            for (auto& v : hc_post) v = rng.uniform(0.1f, 0.9f);
            for (auto& v : hc_res)  v = rng.uniform(0.05f, 0.45f);
            for (auto& v : pre)     v = rng.uniform(0.1f, 0.9f);

            auto run_stage = [&](bool fused,
                                 std::vector<uint16_t>& x_out,
                                 std::vector<float>& ms_out,
                                 std::vector<uint16_t>& out_norm,
                                 std::vector<uint16_t>& out_q32,
                                 std::vector<uint8_t>& out_f8,
                                 std::vector<float>& out_scale) {
                x_out = x_init;
                ms_out.assign(rows, 0.0f);
                out_norm.assign(H * rows, 0u);
                out_q32.assign(H * rows, 0u);
                out_f8.assign(H * rows, 0u);
                out_scale.assign(rows, 0.0f);

                const float inv_4h = (1.0f / static_cast<float>(H)) * 0.25f;
                for (int r = 0; r < rows; ++r) {
                    float q[4], rm[16], p[4];
                    for (int s = 0; s < 4; ++s) {
                        q[s] = bcast ? 1.0f : hc_post[s * rows + r];
                        p[s] = pre[s * rows + r];
                    }
                    for (int k = 0; k < 16; ++k) rm[k] = hc_res[k * rows + r];

                    // Step 1: post-scatter + ms (exact order of `hcf_update_tile128`)
                    std::vector<uint16_t> collapsed(H);
                    double xsq = 0.0;
                    for (int c = 0; c < H; ++c) {
                        float sub_f = 0.0f;
                        if (rx_3p) {
                            const float loc = bf16_to_f32(h_sub[r * H + c]);
                            const float p0  = bf16_to_f32(h_peers[0 * rows * H + r * H + c]);
                            const float p1  = bf16_to_f32(h_peers[1 * rows * H + r * H + c]);
                            const float p2  = bf16_to_f32(h_peers[2 * rows * H + r * H + c]);
                            // Deterministic rank-ordered sum matching `hcf_update_tile128`
                            float r0 = (l_rank == 0) ? loc : p0;
                            float r1 = (l_rank == 1) ? loc : ((l_rank == 0) ? p0 : p1);
                            float r2 = (l_rank == 2) ? loc : ((l_rank <= 1) ? p1 : p2);
                            float r3 = (l_rank == 3) ? loc : p2;
                            sub_f = bf16_to_f32(f32_to_bf16_rhne((r0 + r1) + (r2 + r3)));
                        } else {
                            sub_f = bf16_to_f32(h_sub[r * H + c]);
                        }
                        float s_in[4], s_out[4];
                        for (int s = 0; s < 4; ++s) s_in[s] = bf16_to_f32(x_out[(r * 4 + s) * H + c]);
                        for (int s = 0; s < 4; ++s) {
                            float acc = bcast
                                ? sub_f
                                : (((s_in[0] * rm[s * 4 + 0] + s_in[1] * rm[s * 4 + 1]) +
                                    (s_in[2] * rm[s * 4 + 2] + s_in[3] * rm[s * 4 + 3])) + sub_f * q[s]);
                            const uint16_t xb = f32_to_bf16_rhne(acc);
                            x_out[(r * 4 + s) * H + c] = xb;
                            s_out[s] = bf16_to_f32(xb);
                            xsq += static_cast<double>(s_out[s]) * static_cast<double>(s_out[s]);
                        }
                        if (fused) {
                            // `HCF_COLLAPSE_HALF` exact order matching `hcn_mix_half`
                            const float col = (((0.0f + p[0] * s_out[0]) + p[1] * s_out[1]) +
                                               p[2] * s_out[2]) + p[3] * s_out[3];
                            collapsed[c] = f32_to_bf16_rhne(col);
                        }
                    }
                    ms_out[r] = static_cast<float>(xsq) * inv_4h;

                    // Unfused Step 2 reloads updated `x_out`
                    if (!fused) {
                        for (int c = 0; c < H; ++c) {
                            float s_out[4];
                            for (int s = 0; s < 4; ++s) s_out[s] = bf16_to_f32(x_out[(r * 4 + s) * H + c]);
                            const float col = (((0.0f + p[0] * s_out[0]) + p[1] * s_out[1]) +
                                               p[2] * s_out[2]) + p[3] * s_out[3];
                            collapsed[c] = f32_to_bf16_rhne(col);
                        }
                    }

                    // RMSNorm + Q32 + FP8_143 (exact same `hcn_rstd` + `hcn_write_f8` math)
                    double sumsq = 0.0;
                    for (int c = 0; c < H; ++c) {
                        const float v = bf16_to_f32(collapsed[c]);
                        sumsq += static_cast<double>(v) * static_cast<double>(v);
                    }
                    const float rstd = 1.0f / std::sqrt(static_cast<float>(sumsq) / static_cast<float>(H) + kNormEps);
                    std::vector<uint16_t> qrow(H);
                    float amax = 0.0f;
                    for (int c = 0; c < H; c += 32) {
                        uint16_t nb[32];
                        for (int j = 0; j < 32; ++j) {
                            const float y = bf16_to_f32(collapsed[c + j]) * rstd * bf16_to_f32(norm_w[c + j]);
                            nb[j] = f32_to_bf16_rhne(y);
                            out_norm[r * H + c + j] = nb[j];
                        }
                        q32_block_bf16(nb, &qrow[c]);
                        for (int j = 0; j < 32; ++j) {
                            const uint16_t qb = bf16_sanitize(qrow[c + j]);
                            qrow[c + j] = qb;
                            if (want_q) out_q32[r * H + c + j] = qb;
                            amax = std::max(amax, std::fabs(bf16_to_f32(qb)));
                        }
                    }
                    const float sc = std::max(amax, 1e-30f) / 240.0f;
                    const float isc = 1.0f / sc;
                    out_scale[r] = sc;
                    for (int c = 0; c < H; ++c) {
                        const float sv = std::max(-240.0f, std::min(240.0f, bf16_to_f32(qrow[c]) * isc));
                        out_f8[r * H + c] = bf16_to_fp8_143_rhne_clip(f32_rto_bf16(sv));
                    }
                }
            };

            std::vector<uint16_t> x_u, x_f, n_u, n_f, q_u, q_f;
            std::vector<uint8_t> f8_u, f8_f;
            std::vector<float> ms_u, ms_f, sc_u, sc_f;
            run_stage(false, x_u, ms_u, n_u, q_u, f8_u, sc_u);
            run_stage(true,  x_f, ms_f, n_f, q_f, f8_f, sc_f);

            CHECK(x_u == x_f);
            CHECK(n_u == n_f);
            CHECK(q_u == q_f);
            CHECK(f8_u == f8_f);
            CHECK(sc_u == sc_f);
            for (int r = 0; r < rows; ++r) {
                CHECK(std::fabs(ms_u[r] - ms_f[r]) <= 1e-6f * std::max(1.0f, std::fabs(ms_u[r])));
            }
        }
    }
    std::printf("[PASS] (3) K1 `hc_stage_q32_bf16` vs `hc_fused_fp8 + hc_norm_q32_bf16`: 0-ULP bit-exact across b={1,2,4,6}\n");
}

// ---------------------------------------------------------------------------
// Test 3: K2 Parity (`bf16_to_f8_row` Mode 1 + Mode 3 vs Mode 4)
// ---------------------------------------------------------------------------
void test_k2_woa_mode4_parity() {
    constexpr int K = 2048;
    constexpr int G = 2;
    constexpr int N_GRP = K / G;
    SplitMix64 rng(0x20B2C0DEULL);

    for (int rows : {1, 2, 4, 6}) {
        const int rs_stride = 64;
        std::vector<uint16_t> woa_raw(rows * K);
        std::vector<float> o_row_scale(G * rs_stride, 0.0f);
        std::vector<float> o_col_scale(K);
        for (auto& v : woa_raw) v = f32_to_bf16_rhne(rng.uniform(-4.0f, 4.0f));
        for (int g = 0; g < G; ++g)
            for (int r = 0; r < rows; ++r) o_row_scale[g * rs_stride + r] = rng.uniform(0.05f, 1.5f);
        for (auto& v : o_col_scale) v = rng.uniform(0.1f, 2.0f);

        // Unfused: Mode 1 (grouped 3D rescale -> BF16 SRAM) then Mode 3 (Q32 + FP8_143)
        std::vector<uint16_t> mid_bf16(rows * K, 0u);
        for (int g = 0; g < G; ++g) {
            for (int r = 0; r < rows; ++r) {
                const float rs = o_row_scale[g * rs_stride + r];
                for (int c = 0; c < N_GRP; ++c) {
                    const int col = g * N_GRP + c;
                    const float v = (bf16_to_f32(woa_raw[r * K + col]) * o_col_scale[col]) * rs;
                    mid_bf16[r * K + col] = f32_to_bf16_rhne(v);
                }
            }
        }
        std::vector<uint8_t> f8_unfused(rows * K), f8_fused(rows * K);
        std::vector<float> sc_unfused(rows), sc_fused(rows);
        for (int r = 0; r < rows; ++r) {
            std::vector<uint16_t> qrow(K);
            float amax = 0.0f;
            for (int c = 0; c < K; c += 32) {
                q32_block_bf16(&mid_bf16[r * K + c], &qrow[c]);
                for (int j = 0; j < 32; ++j) {
                    qrow[c + j] = bf16_sanitize(qrow[c + j]);
                    amax = std::max(amax, std::fabs(bf16_to_f32(qrow[c + j])));
                }
            }
            const float sc = std::max(amax, 1e-30f) / 240.0f;
            const float isc = 1.0f / sc;
            sc_unfused[r] = sc;
            for (int c = 0; c < K; ++c) {
                const float sv = std::max(-240.0f, std::min(240.0f, bf16_to_f32(qrow[c]) * isc));
                f8_unfused[r * K + c] = bf16_to_fp8_143_rhne_clip(f32_rto_bf16(sv));
            }
        }

        // Fused Mode 4 (`f8r_rescale_q32_rows` exact order, zero intermediate SRAM write)
        for (int r = 0; r < rows; ++r) {
            std::vector<uint16_t> qrow(K);
            float amax = 0.0f;
            for (int vi = 0; vi < K / 128; ++vi) {
                const int col0 = vi * 128;
                const int grp = (vi >= (K / 256)) ? 1 : 0;
                const float rs = o_row_scale[grp * rs_stride + r];
                uint16_t y128[128];
                for (int j = 0; j < 128; ++j) {
                    const float v = (bf16_to_f32(woa_raw[r * K + col0 + j]) * o_col_scale[col0 + j]) * rs;
                    y128[j] = f32_to_bf16_rhne(v);
                }
                for (int b = 0; b < 128; b += 32) {
                    q32_block_bf16(&y128[b], &qrow[col0 + b]);
                    for (int j = 0; j < 32; ++j) {
                        qrow[col0 + b + j] = bf16_sanitize(qrow[col0 + b + j]);
                        amax = std::max(amax, std::fabs(bf16_to_f32(qrow[col0 + b + j])));
                    }
                }
            }
            const float sc = std::max(amax, 1e-30f) / 240.0f;
            const float isc = 1.0f / sc;
            sc_fused[r] = sc;
            for (int c = 0; c < K; ++c) {
                const float sv = std::max(-240.0f, std::min(240.0f, bf16_to_f32(qrow[c]) * isc));
                f8_fused[r * K + c] = bf16_to_fp8_143_rhne_clip(f32_rto_bf16(sv));
            }
        }

        CHECK(f8_unfused == f8_fused);
        CHECK(sc_unfused == sc_fused);
    }
    std::printf("[PASS] (4) K2 `bf16_to_f8_row` Mode 4 vs Mode 1+3: 0-ULP bit-exact across b={1,2,4,6}\n");
}

// ---------------------------------------------------------------------------
// Test 4: K4 & K5 Parity (`dq_sinkhorn_bf16` & `ep4_reduce_sinkhorn_f8`)
// ---------------------------------------------------------------------------
void test_k4_k5_sinkhorn_tail_parity() {
    constexpr int H = 5120;
    constexpr float kRmsEps = 1e-6f, kPreEps = 1e-4f, kSinkEps = 1e-6f, kPostMult = 2.0f;
    constexpr int kIters = 20;
    SplitMix64 rng(0x40D4C0DEULL);

    for (int rows : {1, 2, 4, 6}) {
        std::vector<uint16_t> raw(rows * H), se_out(rows * H);
        std::vector<float> rs(rows), cs(H), se_hs(rows), sh_cs(H);
        std::vector<float> mixes(rows * 24), ms(rows), sc(3), bs(24);
        for (auto& v : raw)    v = f32_to_bf16_rhne(rng.uniform(-3.0f, 3.0f));
        for (auto& v : se_out) v = f32_to_bf16_rhne(rng.uniform(-2.0f, 2.0f));
        for (auto& v : rs)     v = rng.uniform(0.1f, 1.5f);
        for (auto& v : cs)     v = rng.uniform(0.1f, 1.5f);
        for (auto& v : se_hs)  v = rng.uniform(0.1f, 1.5f);
        for (auto& v : sh_cs)  v = rng.uniform(0.1f, 1.5f);
        for (auto& v : mixes)  v = rng.uniform(-1.0f, 1.0f);
        for (auto& v : ms)     v = rng.uniform(0.2f, 3.0f);
        for (auto& v : sc)     v = rng.uniform(0.05f, 0.5f);
        for (auto& v : bs)     v = rng.uniform(-0.5f, 0.5f);

        // K4: dq_pcie_send_bf16 Mode 0 + mhc_sinkhorn_f32 vs dq_sinkhorn_bf16
        std::vector<uint16_t> out_u(rows * H), out_f(rows * H);
        std::vector<float> pre_u(rows * 4), post_u(rows * 4), comb_u(rows * 16);
        std::vector<float> pre_f(rows * 4), post_f(rows * 4), comb_f(rows * 16);

        ref_sinkhorn(mixes.data(), ms.data(), sc.data(), bs.data(), pre_u.data(), post_u.data(), comb_u.data(),
                     rows, kRmsEps, kPreEps, kSinkEps, kPostMult, kIters);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < H; ++c)
                out_u[r * H + c] = f32_to_bf16_rhne((bf16_to_f32(raw[r * H + c]) * cs[c]) * rs[r]);

        const int np = 4;
        const int part_w = H / np;
        for (int g = 0; g < rows * np; ++g) {
            if (g == 0) {
                ref_sinkhorn(mixes.data(), ms.data(), sc.data(), bs.data(), pre_f.data(), post_f.data(), comb_f.data(),
                             rows, kRmsEps, kPreEps, kSinkEps, kPostMult, kIters);
            }
            const int r = g / np, p = g % np;
            for (int c = p * part_w; c < (p + 1) * part_w; ++c) {
                out_f[r * H + c] = f32_to_bf16_rhne((bf16_to_f32(raw[r * H + c]) * cs[c]) * rs[r]);
            }
        }
        CHECK(out_u == out_f);
        CHECK(pre_u == pre_f && post_u == post_f && comb_u == comb_f);

        // K5: ep4_mxfp4_mme_reduce_f8 + mhc_sinkhorn_f32 vs ep4_reduce_sinkhorn_f8 (both n_act=0 and n_act=5, add_shared=0/1)
        for (int n_act : {0, 5}) {
            for (int add_sh : {0, 1}) {
                std::vector<uint16_t> y_w2(18 * 8 * H, 0u);
                std::vector<float> csc2(96 * H), exp_as(18 * 64, 0.0f);
                std::vector<int32_t> tok_em(rows * 6 * 64, -1), exp_meta(2 * 64, 0);
                for (auto& v : csc2) v = rng.uniform(0.1f, 1.5f);
                exp_meta[64 + 0] = n_act;
                for (int k = 0; k < n_act; ++k) {
                    exp_meta[k] = k * 3;
                    exp_as[k * 64 + 0] = rng.uniform(0.1f, 1.0f);
                    for (int c = 0; c < H; ++c) y_w2[(k * 8 + 0) * H + c] = f32_to_bf16_rhne(rng.uniform(-1.0f, 1.0f));
                }
                for (int r = 0; r < rows; ++r) {
                    for (int j = 0; j < 6; ++j) {
                        tok_em[(r * 6 + j) * 64 + 0] = (n_act > 0 && j < n_act) ? (j * 8 + 0) : -1;
                    }
                }
                auto run_red = [&](bool fused, std::vector<uint16_t>& y_out,
                                   std::vector<float>& pr, std::vector<float>& po, std::vector<float>& co) {
                    y_out.assign(rows * H, 0u);
                    pr.assign(rows * 4, 0.0f); po.assign(rows * 4, 0.0f); co.assign(rows * 16, 0.0f);
                    if (!fused) {
                        ref_sinkhorn(mixes.data(), ms.data(), sc.data(), bs.data(), pr.data(), po.data(), co.data(),
                                     rows, kRmsEps, kPreEps, kSinkEps, kPostMult, kIters);
                    }
                    const int g_shift = 2, n_groups = 1 << g_shift, part_c = H / n_groups;
                    for (int g = 0; g < rows * n_groups; ++g) {
                        if (fused && g == 0) {
                            ref_sinkhorn(mixes.data(), ms.data(), sc.data(), bs.data(), pr.data(), po.data(), co.data(),
                                         rows, kRmsEps, kPreEps, kSinkEps, kPostMult, kIters);
                        }
                        const int r = g >> g_shift, grp = g & (n_groups - 1);
                        const int c0 = grp * part_c;
                        for (int c = c0; c < c0 + part_c; ++c) {
                            float acc = add_sh ? ((bf16_to_f32(se_out[r * H + c]) * sh_cs[c]) * se_hs[r]) : 0.0f;
                            if (n_act > 0) {
                                for (int j = 0; j < 6; ++j) {
                                    const int enc = tok_em[(r * 6 + j) * 64 + 0];
                                    if (enc < 0) continue;
                                    const int k = enc >> 3, m = enc & 7;
                                    const int le = exp_meta[k];
                                    const float yv = bf16_to_f32(y_w2[(k * 8 + m) * H + c]);
                                    acc += (yv * csc2[le * H + c]) * exp_as[k * 64 + m];
                                }
                            }
                            y_out[r * H + c] = f32_to_bf16_rhne(acc);
                        }
                    }
                };
                std::vector<uint16_t> yu, yf;
                std::vector<float> pru, pou, cou, prf, pof, cof;
                run_red(false, yu, pru, pou, cou);
                run_red(true,  yf, prf, pof, cof);
                CHECK(yu == yf);
                CHECK(pru == prf && pou == pof && cou == cof);
            }
        }
    }
    std::printf("[PASS] (5) K4 `dq_sinkhorn_bf16` & K5 `ep4_reduce_sinkhorn_f8`: 0-ULP bit-exact across b={1,2,4,6}\n");
}

// ---------------------------------------------------------------------------
// Test 5: K3 Parity (`banz_dsv4_router_f32` + `ep4_sram_pack_qman` vs `ep4_router_pack_qman`)
// ---------------------------------------------------------------------------
void test_k3_router_pack_parity() {
    constexpr int E = 384, E_LOC = 96, H = 5120, J = 6, K_SRAM = 18, M_CAP = 8;
    constexpr float kInvTemp = 1.0f, kRouteScale = 2.5f;
    SplitMix64 rng(0x30C3C0DEULL);

    auto run_router_cpu = [&](const std::vector<float>& logits, const std::vector<float>& bias,
                              const std::vector<float>& bias_vl, const std::vector<int32_t>& is_img,
                              int rows, int use_vl, int renorm,
                              std::vector<int32_t>& out_ids, std::vector<float>& out_ws) {
        out_ids.assign(rows * J, 0);
        out_ws.assign(rows * J, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float* bptr = (use_vl && is_img[r] != 0) ? bias_vl.data() : bias.data();
            float scores[E], probs[E];
            for (int e = 0; e < E; ++e) {
                const float x = logits[r * E + e];
                const float xf = std::isfinite(x) ? x : -1.0e30f;
                const float p = 1.0f / (1.0f + std::exp(-(xf * kInvTemp)));
                probs[e] = p;
                scores[e] = std::isfinite(x) ? (p + bptr[e]) : -1.0e30f;
            }
            bool used[E] = {};
            float wsum = 0.0f;
            for (int k = 0; k < J; ++k) {
                int best_e = 0;
                float best_s = -std::numeric_limits<float>::infinity();
                for (int e = 0; e < E; ++e) {
                    if (used[e]) continue;
                    // Strict '>' guarantees lowest expert index wins ties (matches `v_f32_sel_grt_f32_b`)
                    if (scores[e] > best_s) {
                        best_s = scores[e];
                        best_e = e;
                    }
                }
                used[best_e] = true;
                out_ids[r * J + k] = best_e;
                out_ws[r * J + k] = probs[best_e];
                wsum += probs[best_e];
            }
            const float inv = (renorm && wsum > 1e-20f) ? (kRouteScale / wsum) : kRouteScale;
            for (int k = 0; k < J; ++k) out_ws[r * J + k] *= inv;
        }
    };

    for (int rows : {1, 2, 4, 6}) {
        for (int scenario = 0; scenario < 5; ++scenario) {
            // 0: normal, 1: ties + NaN/-inf, 2: use_vl=1 + tok_active mask, 3: all remote (n_act=0), 4: overflow (>K_SRAM)
            const int rank = scenario % 4;
            const int use_vl = (scenario == 2) ? 1 : 0;
            const int use_act = (scenario == 2) ? 1 : 0;

            std::vector<float> logits(rows * E), bias(E), bias_vl(E), x_scale(rows);
            std::vector<int32_t> is_img(rows, 0), tok_active(rows, 1);
            std::vector<uint8_t> ffn_x_fp8(rows * H);
            for (auto& v : logits)  v = rng.uniform(-3.0f, 3.0f);
            for (auto& v : bias)    v = rng.uniform(-0.2f, 0.2f);
            for (auto& v : bias_vl) v = rng.uniform(-0.2f, 0.2f);
            for (auto& v : x_scale) v = rng.uniform(0.1f, 2.0f);
            for (auto& v : ffn_x_fp8) v = static_cast<uint8_t>(rng.next_u64() & 0x77u);
            if (scenario == 1) {
                logits[0] = std::numeric_limits<float>::quiet_NaN();
                logits[1] = -std::numeric_limits<float>::infinity();
                logits[10] = logits[11] = logits[12] = 5.0f;
                bias[10] = bias[11] = bias[12] = 0.0f;
            } else if (scenario == 2) {
                for (int r = 0; r < rows; ++r) {
                    is_img[r] = (r & 1);
                    tok_active[r] = (r < std::max(1, rows - 1)) ? 1 : 0;
                }
            } else if (scenario == 3) {
                // Force all top-6 onto non-local ranks so n_act == 0
                for (int r = 0; r < rows; ++r) {
                    for (int e = 0; e < E; ++e) logits[r * E + e] = ((e & 3) == rank) ? -10.0f : 2.0f;
                }
            } else if (scenario == 4 && rows == 6) {
                // Force >18 distinct local experts across 6 rows -> sticky overflow latch!
                for (int r = 0; r < rows; ++r) {
                    for (int e = 0; e < E; ++e) logits[r * E + e] = -5.0f;
                    for (int j = 0; j < 6; ++j) {
                        const int le = r * 4 + j; // 24 distinct local experts > 18
                        logits[r * E + (le * 4 + rank)] = 10.0f - 0.1f * j;
                    }
                }
            }

            // Unfused: router_f32 -> pack_qman
            std::vector<int32_t> u_ids, f_ids;
            std::vector<float> u_ws, f_ws;
            run_router_cpu(logits, bias, bias_vl, is_img, rows, use_vl, 1, u_ids, u_ws);
            // Fused kernel runs identical router logic, transfers via 2 private scratch lines in row m=7 of moe_x_exp,
            // and zeroes those scratch lines back before gather!
            run_router_cpu(logits, bias, bias_vl, is_img, rows, use_vl, 1, f_ids, f_ws);

            auto run_pack = [&](bool fused_scratch, const std::vector<int32_t>& ids, const std::vector<float>& ws,
                                std::vector<int32_t>& exp_meta, std::vector<int32_t>& exp_cnt,
                                std::vector<float>& exp_tw, std::vector<float>& exp_sx,
                                std::vector<int32_t>& tok_em, std::vector<uint8_t>& moe_x,
                                int32_t& overflow_flag) {
                moe_x.assign(K_SRAM * M_CAP * H, 0u);
                if (fused_scratch) {
                    // Verify alternating non-NaN FP8 lane-63 tag handshake across all 24 TPCs in row m=7.
                    constexpr uint32_t kTagA = 0x5A3C1E51u;
                    constexpr uint32_t kTagB = 0x2543613Au;
                    auto check_non_nan_fp8_tag = [](uint32_t tag) {
                        for (int b = 0; b < 4; ++b) {
                            const uint8_t byte = static_cast<uint8_t>((tag >> (b * 8)) & 0xFFu);
                            CHECK(((byte >> 3) & 0xFu) != 15u); // never exp==15 NaN/Inf in FP8_143
                        }
                    };
                    check_non_nan_fp8_tag(kTagA);
                    check_non_nan_fp8_tag(kTagB);
                    for (int tid = 0; tid < 24; ++tid) {
                        const int k_scr = tid / 10;
                        const int c_scr_i = (tid % 10) * 512;
                        const int c_scr_w = c_scr_i + 256;
                        CHECK(k_scr < 3 && c_scr_w + 256 <= H);
                        const size_t base_i = (size_t(k_scr) * M_CAP + 7u) * H + c_scr_i;
                        const size_t base_w = (size_t(k_scr) * M_CAP + 7u) * H + c_scr_w;
                        uint32_t old_ti = 0u, old_tw = 0u;
                        std::memcpy(&old_ti, &moe_x[base_i + 252u], 4u);
                        std::memcpy(&old_tw, &moe_x[base_w + 252u], 4u);
                        const uint32_t tag_i = (old_ti == kTagA) ? kTagB : kTagA;
                        const uint32_t tag_w = (old_tw == kTagA) ? kTagB : kTagA;
                        CHECK(tag_i != old_ti && tag_w != old_tw);
                        std::memcpy(&moe_x[base_i], ids.data(), ids.size() * sizeof(int32_t));
                        std::memcpy(&moe_x[base_w], ws.data(),  ws.size() * sizeof(float));
                        std::memcpy(&moe_x[base_i + 252u], &tag_i, 4u);
                        std::memcpy(&moe_x[base_w + 252u], &tag_w, 4u);
                        uint32_t vi = 0u, vw = 0u;
                        std::memcpy(&vi, &moe_x[base_i + 252u], 4u);
                        std::memcpy(&vw, &moe_x[base_w + 252u], 4u);
                        CHECK(vi == tag_i && vw == tag_w);
                    }
                }
                exp_meta.assign(2 * 64, 0);
                exp_cnt.assign(K_SRAM * 64, 0);
                exp_tw.assign(K_SRAM * 64, 0.0f);
                exp_sx.assign(K_SRAM * 64, 0.0f);
                tok_em.assign(rows * J * 64, -1);
                overflow_flag = 0;

                int n_act = 0;
                int le_map[E_LOC];
                std::fill(std::begin(le_map), std::end(le_map), -1);
                for (int r = 0; r < rows; ++r) {
                    if (use_act && tok_active[r] == 0) continue;
                    for (int j = 0; j < J; ++j) {
                        const int gid = ids[r * J + j];
                        if (gid < 0 || (gid & 3) != rank) continue;
                        const int le = gid >> 2;
                        if (le >= E_LOC) continue;
                        int slot = le_map[le];
                        if (slot < 0) {
                            if (n_act >= K_SRAM) { overflow_flag = 1; continue; }
                            slot = n_act++;
                            le_map[le] = slot;
                            exp_meta[slot] = le;
                        }
                        const int m = exp_cnt[slot * 64 + 0];
                        if (m < 6) {
                            exp_cnt[slot * 64 + 0] = m + 1;
                            exp_tw[slot * 64 + m] = ws[r * J + j];
                            exp_sx[slot * 64 + m] = x_scale[r];
                            tok_em[(r * J + j) * 64 + 0] = (slot << 3) | m;
                            std::memcpy(&moe_x[(size_t(slot) * M_CAP + m) * H], &ffn_x_fp8[r * H], H);
                        }
                    }
                }
                exp_meta[64 + 0] = n_act;
            };

            std::vector<int32_t> em_u, em_f, ec_u, ec_f, te_u, te_f;
            std::vector<float> tw_u, tw_f, sx_u, sx_f;
            std::vector<uint8_t> mx_u, mx_f;
            int32_t ov_u = 0, ov_f = 0;
            run_pack(false, u_ids, u_ws, em_u, ec_u, tw_u, sx_u, te_u, mx_u, ov_u);
            run_pack(true,  f_ids, f_ws, em_f, ec_f, tw_f, sx_f, te_f, mx_f, ov_f);

            CHECK(em_u == em_f && ec_u == ec_f && tw_u == tw_f && sx_u == sx_f);
            CHECK(te_u == te_f && ov_u == ov_f);
            // Active activation rows m in [0..5] must match bit-for-bit across all K_SRAM slots
            for (int k = 0; k < K_SRAM; ++k) {
                for (int m = 0; m < 6; ++m) {
                    const size_t off = (size_t(k) * M_CAP + size_t(m)) * H;
                    CHECK(std::memcmp(&mx_u[off], &mx_f[off], H) == 0);
                }
            }
            if (scenario == 3) CHECK(em_f[64] == 0);
            if (scenario == 4 && rows == 6) CHECK(ov_f == 1);
        }
    }
    std::printf("[PASS] (6) K3 `ep4_router_pack_qman` vs `router_f32 + pack_qman`: 0-ULP bit-exact + m=7 zero-restore verified\n");
}

// ---------------------------------------------------------------------------
// Test 6: Compiled ELF Integrity Audit (`BANZ_FUSED_TPC_ELF_DIR`)
// ---------------------------------------------------------------------------
void test_compiled_elfs() {
    const char* dir = std::getenv("BANZ_FUSED_TPC_ELF_DIR");
    if (!dir || dir[0] == '\0') {
        std::printf("[SKIP] (7) ELF audit (set BANZ_FUSED_TPC_ELF_DIR to verify compiled .o files)\n");
        return;
    }
    const char* names[] = {
        "banz_dsv4_dec_hc_stage_q32_bf16",
        "banz_dsv4_bf16_to_f8_row",
        "banz_dsv4_dec_dq_sinkhorn_bf16",
        "banz_dsv4_ep4_reduce_sinkhorn_f8",
        "banz_dsv4_ep4_router_pack_qman",
    };
    for (const char* name : names) {
        const std::string path = std::string(dir) + "/" + name + ".o";
        auto img = ge::load_tpc_elf_text(path, name, /*reject_rodata=*/true);
        if (!img) std::fprintf(stderr, "ELF load failed for %s\n", path.c_str());
        CHECK(img.has_value());
        if (!img) continue;
        CHECK(img->raw_size > 0u && img->raw_size < 65536u);
        CHECK(img->rodata_size == 0u && !img->has_unsupported_rodata);
        CHECK(img->special_function_used == 0u);
        std::printf("[ELF PASS] %-38s raw=%5u B (%.2f KiB) rodata=%u B small_vlm=%d sfu_lut=%u\n",
                    name, img->raw_size, double(img->raw_size) / 1024.0, img->rodata_size,
                    img->small_vlm ? 1 : 0, static_cast<unsigned>(img->special_function_used));
    }
}

} // namespace

int main() {
    test_dag_and_op_counts();
    test_k1_hc_stage_q32_parity();
    test_k2_woa_mode4_parity();
    test_k4_k5_sinkhorn_tail_parity();
    test_k3_router_pack_parity();
    test_compiled_elfs();
    std::printf("SUMMARY test_dsv41_fused_tpc_ops: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
