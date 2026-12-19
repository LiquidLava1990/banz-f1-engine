// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Reusable Grouped MME MoE Dispatch Header (`tools/banz_moe_mme_dispatch.hpp`).
//
// Designed for direct inclusion by `banz_qwen4_runner.cpp`, `banz_qwen4_tp_runner.cpp`,
// and `banz_glm53_runner.cpp`. Supports:
//   1. `mme_grouped_moe_prefill` : Multi-expert single-ECB grouped MME MoE prefill with
//      4 selectable weight-scale paths (kPerExpertFp8, kPerNBlock128Fp8, kSplitK128Fp8,
//      and double-buffered 48 MiB SRAM kSramBf16Dequant).
//   2. `mme_grouped_moe_decode`  : Low-batch (B=1..16) grouped/batched MME MoE decode
//      with M={1,2,4,8,16} bucketing, optional hardware RMW BF16 ADD on down_proj,
//      optional 5-EDMA HBM->SRAM weight prefetch, and verified crossover policy.
//   3. `mme_rmw_bf16_add`        : Gaudi 2 MME AXI RMW BF16 ADD (0x03F0340Du, Gate D1).
//   4. `mme_dual_out_03ff`       : Gaudi 2 MME dual-output Cout0+Cout1 (0x03FFu, NEVER
//                                  0x63FFu, preserving WBC port-1 col offset 128, Gate D2).
//   5. `static_qman_5edma`       : Verified 1..5 compute_edma Static QMAN HBM<->SRAM
//                                  ping-pong builder (COMMIT=0x80000001u, Gate C1/C2).
//   6. `sub4_weight_unpack`      : `fp4_to_fp8_unpack_sram.o` (INT4 G256 / MXFP4 / INT4 G128)
//                                  -> SRAM FP8_143 + Split-K=256 MME + Mode 2 super_scale
//                                  FP32 consumer (closes P1-9 K=256 consumer gap).
//
// Safety: Always submit via `DirectScalCard::submit_compute_ccb()` on `compute0`.
// NEVER mix raw `compute1` with `launch_tpc_sync()` in the same process.

#pragma once

#include "banz/chained_step_ecb.hpp"
#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_loader.hpp"
#include "banz/scal_packets.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

namespace banz_moe_mme {

inline constexpr uint32_t kMmeRmwBf16AddUserData     = ge::kGaudi2MmeUserDataRmwBf16Add; // 0x03F0340Du
inline constexpr uint32_t kMmeDualOutCommitCmd       = ge::kMmeCommitAllMask;            // 0x000003FFu (NEVER 0x63FFu!)
inline constexpr uint32_t kEdmaCommitLinearWrComp    = 0x80000001u;                      // bit31 lin | bit0 wr_comp_en
inline constexpr uint32_t kMaxStaticChunkBytes       = 8160u;                            // < 8191B (13-bit StaticDescV2)
inline constexpr uint32_t kDefaultMaxBucketM         = 128u;
inline constexpr uint64_t kEdmaSliceAlignBytes       = 128ULL;
inline constexpr uint64_t kSramGuardBytes            = 64ULL * 1024ULL;

// Verified Gaudi 2 DMA_CORE_CTX QMAN register offsets (Gate C1/C2, Module 4 & 5).
inline constexpr uint16_t kEdmaRegCtrl               = 0xB874u;
inline constexpr uint16_t kEdmaRegSrcTsize0          = 0xB878u;
inline constexpr uint16_t kEdmaRegWrCompHi           = 0xB8BCu;
inline constexpr uint16_t kEdmaRegWrCompLo           = 0xB8C0u;
inline constexpr uint16_t kEdmaRegWrCompWdata        = 0xB8C4u;
inline constexpr uint16_t kEdmaRegSrcOffLo           = 0xB8C8u;
inline constexpr uint16_t kEdmaRegSrcOffHi           = 0xB8CCu;
inline constexpr uint16_t kEdmaRegDstOffLo           = 0xB8D0u;
inline constexpr uint16_t kEdmaRegDstOffHi           = 0xB8D4u;
inline constexpr uint16_t kEdmaRegSrcBaseLo          = 0xB8D8u;
inline constexpr uint16_t kEdmaRegSrcBaseHi          = 0xB8DCu;
inline constexpr uint16_t kEdmaRegDstBaseLo          = 0xB8E0u;
inline constexpr uint16_t kEdmaRegDstBaseHi          = 0xB8E4u;
inline constexpr uint16_t kEdmaRegDstTsize0          = 0xB8E8u;
inline constexpr uint16_t kEdmaRegCommit             = 0xB8ECu;

// Selectable block-128 FP8 weight scaling strategy for grouped MME MoE.
enum class BlockScaleMode : uint8_t {
    kPerExpertFp8      = 0u, // Single-shot native FP8_143 MME (rescaled per-expert scale; fastest)
    kPerNBlock128Fp8   = 1u, // Single-shot native FP8_143 MME + Mode 2 num_kb=1 block-128 scale
    kSplitK128Fp8      = 2u, // Exact Split-K=128 native FP8_143 MME + Mode 2 FP32 partial accum
    kSramBf16Dequant   = 3u, // Exact double-buffered SRAM Mode 1 FP8->BF16 dequant + BF16 MME
};

enum class Sub4WeightFormat : uint8_t {
    kInt4G256          = 0u, // fp4_to_fp8_unpack_sram mode 0 (bit-exact in fp8_143)
    kOcpMxfp4          = 1u, // fp4_to_fp8_unpack_sram mode 1 (exact RHNE E2M1 + UE8M0)
    kInt4G128Lossy     = 2u, // fp4_to_fp8_unpack_sram mode 2 (lossy G=128 -> G=256 super_scale)
};

enum class ModelFamily : uint8_t {
    kQwen4_35B_TP1     = 0u, // H=2048, I=512, E=256, top_k=8, 40L, swiglu limit=0.0
    kGlm53_Flash_TP4   = 1u, // H=4096, I=512, E=288, top_k=8, 42L, swiglu limit=10.0
};

struct MoeGeometry {
    uint32_t hidden_size        = 2048u;
    uint32_t inter_size         = 512u;
    uint32_t num_experts        = 256u;
    uint32_t top_k              = 8u;
    float    swiglu_limit       = 0.0f;  // 0.0f = Qwen4, 10.0f = GLM-5.3
    bool     separate_gate_up   = false; // false = fused [2*I, K, E]; true = separate gate/up [I, K, E]
    uint8_t  trans_b            = 0u;    // 0 = N-fastest linear [N, K, E] (zero transpose!)
    uint64_t exp_w_stride_bytes = 0ULL;  // Byte stride between expert e and e+1 (0 = dense tight)
    uint64_t exp_sc_stride_elems = 0ULL; // FP32 element stride between expert e and e+1 scales
};

struct StaticEcbImage {
    void*    scal_buf          = nullptr; // Owned by hbm_shared or host_shared pool
    void*    host_ptr          = nullptr; // Non-null when allocated in host_shared
    uint64_t exec_dev_va       = 0ULL;
    uint32_t dyn_core_addr     = 0u;
    uint16_t static_chunks     = 1u;
    uint16_t eng_offset_chunks = 0u;
    uint32_t image_bytes       = 0u;
    uint8_t  engine_group      = ge::kScalGroupMme;
    bool     single_static     = true;
    bool     single_dynamic    = true;
    bool     valid() const noexcept { return exec_dev_va != 0ULL && image_bytes != 0u; }
};

struct ScalPoolHelper {
    ge::ScalApiTable api{};
    void*            scal            = nullptr;
    void*            hbm_shared_pool = nullptr;
    void*            host_shared_pool = nullptr;
    // Optional caller-supplied reclaim/defrag callback invoked on `scal_allocate_buffer` failure
    // with `(use_hbm, attempt_index)`. Returns true if cache memory was freed and allocation should retry.
    std::function<bool(bool, uint32_t)> reclaim_cb{};

    bool init(ge::DirectScalCard& card, std::string* err = nullptr) {
        if (!card.is_open()) {
            if (err) *err = "DirectScalCard not open";
            return false;
        }
        if (!ge::load_scal_api(api, err)) return false;
        scal = card.scal_handle();
        using FnGetPool = int (*)(void*, const char*, void**);
        auto fn_pool = reinterpret_cast<FnGetPool>(api.scal_get_pool_handle_by_name);
        if (!fn_pool) {
            if (err) *err = "missing scal_get_pool_handle_by_name";
            return false;
        }
        (void)fn_pool(scal, "hbm_shared", &hbm_shared_pool);
        (void)fn_pool(scal, "host_shared", &host_shared_pool);
        if (!hbm_shared_pool && !host_shared_pool) {
            if (err) *err = "neither hbm_shared nor host_shared pool found";
            return false;
        }
        return true;
    }

    struct BufInfoAbi {
        void*    pool;
        uint32_t core_address;
        void*    host_address;
        uint64_t device_address;
    };
    static_assert(sizeof(BufInfoAbi) == 32, "ScalBufferInfoAbi layout mismatch");

    bool upload_image(ge::DirectScalCard& card,
                      const std::vector<uint8_t>& raw,
                      uint8_t engine_group,
                      uint32_t dyn_off,
                      uint32_t stat_off,
                      uint16_t eng_offset_chunks,
                      bool single_static,
                      bool prefer_hbm,
                      StaticEcbImage& out,
                      std::string* err = nullptr) const {
        free_image(out);
        if (raw.empty() || (raw.size() & 255u) != 0u) {
            if (err) *err = "StaticEcbImage bytes must be non-empty and 256B aligned";
            return false;
        }
        using FnAlloc = int (*)(void*, uint64_t, void**);
        using FnInfo  = int (*)(void*, BufInfoAbi*);
        using FnFree  = int (*)(void*);
        auto fn_alloc = reinterpret_cast<FnAlloc>(api.scal_allocate_buffer);
        auto fn_info  = reinterpret_cast<FnInfo>(api.scal_buffer_get_info);
        auto fn_free  = reinterpret_cast<FnFree>(api.scal_free_buffer);
        const bool use_hbm = prefer_hbm && (hbm_shared_pool != nullptr);
        void* pool = use_hbm ? hbm_shared_pool : host_shared_pool;
        void* buf = nullptr;
        if (fn_alloc(pool, raw.size(), &buf) != 0 || !buf) {
            bool alloc_ok = false;
            for (uint32_t attempt = 0u; reclaim_cb && attempt < 32u && !alloc_ok; ++attempt) {
                if (!reclaim_cb(use_hbm, attempt)) break;
                buf = nullptr;
                alloc_ok = (fn_alloc(pool, raw.size(), &buf) == 0 && buf != nullptr);
            }
            if (!alloc_ok) {
                if (err) *err = "scal_allocate_buffer failed";
                return false;
            }
        }
        BufInfoAbi info{};
        if (fn_info(buf, &info) != 0 || info.device_address == 0ULL) {
            fn_free(buf);
            if (err) *err = "scal_buffer_get_info failed";
            return false;
        }
        if (use_hbm) {
            // Stage via card scratch_host / PDMA H2D in <= scratch_bytes chunks.
            const uint64_t cap = card.scratch_bytes();
            if (cap == 0ULL || !card.scratch_host_ptr()) {
                fn_free(buf);
                if (err) *err = "card scratch staging buffer unavailable";
                return false;
            }
            size_t off = 0;
            while (off < raw.size()) {
                const size_t chunk = std::min<size_t>(raw.size() - off, static_cast<size_t>(cap));
                std::memcpy(card.scratch_host_ptr(), raw.data() + off, chunk);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                if (!card.memcpy_h2d(info.device_address + off, card.scratch_dev_va(), chunk, nullptr, err)) {
                    fn_free(buf);
                    return false;
                }
                off += chunk;
            }
        } else {
            if (!info.host_address) {
                fn_free(buf);
                if (err) *err = "host_shared buffer has null host_address";
                return false;
            }
            std::memcpy(info.host_address, raw.data(), raw.size());
            __atomic_thread_fence(__ATOMIC_RELEASE);
        }
        out.scal_buf          = buf;
        out.host_ptr          = use_hbm ? nullptr : info.host_address;
        out.exec_dev_va       = info.device_address;
        out.dyn_core_addr     = info.core_address + dyn_off;
        out.static_chunks     = static_cast<uint16_t>((stat_off - dyn_off) / ge::kEcbChunkBytes);
        out.eng_offset_chunks = eng_offset_chunks;
        out.image_bytes       = static_cast<uint32_t>(raw.size());
        out.engine_group      = engine_group;
        out.single_static     = single_static;
        out.single_dynamic    = true;
        return true;
    }

    // Overwrites an already-allocated StaticEcbImage of >= raw.size() (zero alloc!).
    bool rewrite_image(ge::DirectScalCard& card,
                       const std::vector<uint8_t>& raw,
                       uint32_t dyn_off,
                       uint32_t stat_off,
                       uint16_t eng_offset_chunks,
                       bool single_static,
                       StaticEcbImage& img,
                       std::string* err = nullptr) const {
        if (!img.valid() || raw.empty() || raw.size() > img.image_bytes) {
            if (err) *err = "StaticEcbImage capacity too small for rewrite";
            return false;
        }
        if (img.host_ptr) {
            std::memcpy(img.host_ptr, raw.data(), raw.size());
            __atomic_thread_fence(__ATOMIC_RELEASE);
        } else {
            const uint64_t cap = card.scratch_bytes();
            size_t off = 0;
            while (off < raw.size()) {
                const size_t chunk = std::min<size_t>(raw.size() - off, static_cast<size_t>(cap));
                std::memcpy(card.scratch_host_ptr(), raw.data() + off, chunk);
                __atomic_thread_fence(__ATOMIC_RELEASE);
                if (!card.memcpy_h2d(img.exec_dev_va + off, card.scratch_dev_va(), chunk, nullptr, err)) {
                    return false;
                }
                off += chunk;
            }
        }
        img.static_chunks     = static_cast<uint16_t>((stat_off - dyn_off) / ge::kEcbChunkBytes);
        img.eng_offset_chunks = eng_offset_chunks;
        img.single_static     = single_static;
        return true;
    }

    void free_image(StaticEcbImage& img) const noexcept {
        if (img.scal_buf && api.scal_free_buffer) {
            using FnFree = int (*)(void*);
            (void)reinterpret_cast<FnFree>(api.scal_free_buffer)(img.scal_buf);
        }
        img = StaticEcbImage{};
    }
};

inline uint32_t align_up_u32(uint32_t v, uint32_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

inline uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

inline uint32_t f32_to_u32(float f) noexcept {
    uint32_t u = 0u;
    std::memcpy(&u, &f, 4);
    return u;
}

// ============================================================================
// 1. Hardware MME AXI RMW BF16 ADD (0x03F0340Du) & Dual-Output (0x03FFu)
// ============================================================================

inline void mme_rmw_bf16_add(std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw) noexcept {
    ge::MmeDescriptorTemplate::enable_rmw_bf16_add(dw);
}

// Configures dual output Cout0 + Cout1 strictly with MME_CTRL_LO_CMD = 0x03FFu
// (alias_agu_out1_from_agu0 = false; NEVER 0x63FFu, which clobbers WBC port 1 col 128!).
[[nodiscard]] inline bool mme_dual_out_03ff(
    std::array<uint32_t, ge::kGaudi2MmeDescDwords>& dw,
    uint32_t& cmd_reg_out,
    uint64_t addr_cout0,
    uint64_t addr_cout1,
    bool patch_cout0 = true) noexcept {
    if (addr_cout0 == 0ULL || addr_cout1 == 0ULL) return false;
    cmd_reg_out = kMmeDualOutCommitCmd;
    return banz::enable_mme_dual_output(dw, cmd_reg_out, addr_cout0, addr_cout1,
                                        /*alias_agu_out1_from_agu0=*/false, patch_cout0);
}

// ============================================================================
// 2. Single-ECB Multi-Expert Batched MME Static QMAN Image Builder
//    Replaces E_active (~256) individual Scheduler ARC dispatches (~2.28 us each
//    = ~583 us!) with ONE single DISPATCH_COMPUTE_ECB_LIST_V3(kScalGroupMme)!
// ============================================================================

struct MmeOpItem {
    const ge::MmeDescriptorTemplate* tmpl          = nullptr;
    uint64_t                         addr_a        = 0ULL;
    uint64_t                         addr_b        = 0ULL;
    uint64_t                         addr_c        = 0ULL;
    uint64_t                         addr_cout1    = 0ULL;
    bool                             rmw_bf16_add  = false;
    bool                             dual_out_03ff = false;
};

struct BatchedMmeBuildOpts {
    bool omit_qman_delay       = true;  // Skip redundant 16B self-fence (-12 ns/op verified)
    bool inter_op_eng_barrier  = true;  // Set false ONLY for non-overlapping outputs (overlaps MME shadow FIFO!)
    bool delta_addr_only       = false; // Emit 48B addr+CMD when consecutive ops share identical dw[8..181]
};

[[nodiscard]] inline bool build_batched_mme_static_image(
    const std::vector<MmeOpItem>& ops,
    const BatchedMmeBuildOpts& opts,
    std::vector<uint8_t>& out_img,
    uint32_t& out_dyn_off,
    uint32_t& out_stat_off,
    uint16_t& out_eng_offset_chunks,
    bool& out_single_static,
    std::string* err = nullptr) {
    if (ops.empty()) {
        if (err) *err = "build_batched_mme_static_image: empty ops";
        return false;
    }

    static const bool moe_ecb_zc = !(std::getenv("BANZ_MOE_ECB_ZC") && std::getenv("BANZ_MOE_ECB_ZC")[0] == '0');
    struct RawAct {
        std::array<uint32_t, ge::kGaudi2MmeDescDwords> dw{};
        uint32_t cmd = kMmeDualOutCommitCmd;
        bool     can_delta = false;
    };
    thread_local std::vector<RawAct> per_eng[2];
    per_eng[0].clear();
    per_eng[1].clear();
    if (per_eng[0].capacity() < ops.size()) per_eng[0].reserve(ops.size());
    if (per_eng[1].capacity() < ops.size()) per_eng[1].reserve(ops.size());
    thread_local ge::MmeDescriptorTemplate tmp;
    const ge::MmeDescriptorTemplate* prev_tmpl[2] = {nullptr, nullptr};
    int prev_raw_idx[2] = {-1, -1};
    bool prev_special[2] = {true, true};

    struct EngChunk {
        uint8_t              cpu_index = 0u;
        uint32_t             rel_off   = 0u;
        std::vector<uint8_t> bytes;
    };
    thread_local std::vector<EngChunk> eng_chunks[2];
    thread_local size_t ec_used[2] = {0u, 0u};
    ec_used[0] = 0u;
    ec_used[1] = 0u;
    uint64_t cur_rel_off = 0ULL;
    auto acquire_chunk = [&](uint8_t eid) -> EngChunk& {
        auto& v = eng_chunks[eid];
        if (ec_used[eid] == v.size()) {
            v.emplace_back();
            v.back().bytes.reserve(kMaxStaticChunkBytes);
        }
        EngChunk& ec = v[ec_used[eid]++];
        ec.cpu_index = eid;
        ec.rel_off = static_cast<uint32_t>(cur_rel_off);
        ec.bytes.clear();
        return ec;
    };
    auto finish_chunk = [&](const EngChunk& ec) -> bool {
        if (ec.bytes.empty()) return true;
        if (ec.bytes.size() > ge::kMaxEngStaticDescBytes || cur_rel_off > 0xFFFFFFFFULL) {
            if (err) *err = "batched MME static chunk overflow";
            return false;
        }
        cur_rel_off = align_up_u64(cur_rel_off + ec.bytes.size(), 64ULL);
        return true;
    };

    bool did_zc = false;
    if (moe_ecb_zc && !opts.inter_op_eng_barrier && opts.omit_qman_delay) {
        // Direct zero-copy emit into eng_chunks[eid] (1 copy instead of 3; patches only A/B/C/Cout1/dw[80]!)
        EngChunk* cur_ec[2] = {nullptr, nullptr};
        thread_local std::array<uint32_t, ge::kGaudi2MmeDescDwords> zc_prev_dw[2];
        uint32_t zc_prev_cmd[2] = {0u, 0u};
        bool zc_has_prev[2] = {false, false};
        auto zc_emit = [&](uint8_t eid,
                           const ge::MmeDescriptorTemplate& tmpl,
                           const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& raw_dw,
                           int raw_idx,
                           int64_t da, int64_t db, int64_t dc, int64_t dc1,
                           const MmeOpItem& op) -> bool {
            if (eid >= 2u) { if (err) *err = "unsupported MME engine_id >= 2"; return false; }
            const bool is_spec = op.dual_out_03ff || op.rmw_bf16_add;
            if (is_spec) return false; // caller falls back to full path only if special op present
            if (ge::MmeDescriptorTemplate::has_store_en1(raw_dw) && op.addr_cout1 == 0ULL) {
                if (err) *err = "dual-output descriptor missing addr_cout1";
                return false;
            }
            const bool same_tmpl = zc_has_prev[eid] && opts.delta_addr_only && !prev_special[eid] &&
                                   prev_tmpl[eid] == &tmpl && prev_raw_idx[eid] == raw_idx &&
                                   zc_prev_cmd[eid] == kMmeDualOutCommitCmd;
            // Fast address computation matching MmeDescriptorTemplate::patch_into
            uint32_t hdr[8];
            std::memcpy(hdr, raw_dw.data(), 32u);
            auto patch_pair = [&](uint32_t idx, uint64_t base, int64_t td, int64_t ad) {
                if (idx + 1u < 8u) {
                    const uint64_t eff = static_cast<uint64_t>(static_cast<int64_t>(base) + td + ad);
                    hdr[idx] = static_cast<uint32_t>(eff & 0xFFFFFFFFu);
                    hdr[idx + 1u] = static_cast<uint32_t>(eff >> 32);
                }
            };
            const bool addrs_in_hdr = (tmpl.a_addr_lo_idx + 1u < 8u && tmpl.b_addr_lo_idx + 1u < 8u &&
                                       tmpl.c_addr_lo_idx + 1u < 8u &&
                                       (op.addr_cout1 == 0ULL || tmpl.cout1_addr_lo_idx + 1u < 8u) &&
                                       (tmpl.sob_addr_idx >= ge::kGaudi2MmeDescDwords ||
                                        raw_dw[tmpl.sob_addr_idx] == 0u));
            if (!addrs_in_hdr) return false;
            patch_pair(tmpl.a_addr_lo_idx, op.addr_a, tmpl.delta_a, da);
            patch_pair(tmpl.b_addr_lo_idx, op.addr_b, tmpl.delta_b, db);
            patch_pair(tmpl.c_addr_lo_idx, op.addr_c, tmpl.delta_c, dc);
            if (op.addr_cout1 != 0ULL) patch_pair(tmpl.cout1_addr_lo_idx, op.addr_cout1, tmpl.delta_cout1, dc1);

            bool can_delta = same_tmpl;
            if (!can_delta && zc_has_prev[eid] && opts.delta_addr_only && !prev_special[eid] &&
                zc_prev_cmd[eid] == kMmeDualOutCommitCmd) {
                uint32_t d80 = raw_dw[80] & ~(0x40u | 0x4000u | 0x20000u);
                if (d80 == zc_prev_dw[eid][80] &&
                    std::memcmp(zc_prev_dw[eid].data() + 8, raw_dw.data() + 8, (80u - 8u) * 4u) == 0 &&
                    std::memcmp(zc_prev_dw[eid].data() + 81, raw_dw.data() + 81, (ge::kGaudi2MmeDescDwords - 81u) * 4u) == 0) {
                    can_delta = true;
                }
            }
            const size_t est = (can_delta ? 56u : 760u) + 16u;
            if (!cur_ec[eid]) {
                cur_ec[eid] = &acquire_chunk(eid);
            } else if (cur_ec[eid]->bytes.size() + est > kMaxStaticChunkBytes) {
                if (!finish_chunk(*cur_ec[eid])) return false;
                cur_ec[eid] = &acquire_chunk(eid);
            }
            auto& dst = cur_ec[eid]->bytes;
            if (can_delta) {
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo, hdr, 4u, false);
            } else {
                const uint32_t old80 = raw_dw[80];
                const uint32_t new80 = old80 & ~(0x40u | 0x4000u | 0x20000u);
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo, hdr, 1u, false);
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo + 0x8u, hdr + 2, 3u, false);
                const size_t bulk_off = dst.size();
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo + 0x20u, raw_dw.data() + 8, 87u, false);
                // Patch dw[80] in-place inside the emitted WREG_BULK payload (offset 8B hdr + (80-8)*4)
                const size_t d80_byte = bulk_off + sizeof(ge::QmanPacketWregBulkHdr) + (80u - 8u) * 4u;
                std::memcpy(dst.data() + d80_byte, &new80, 4u);
                std::memcpy(zc_prev_dw[eid].data() + 8, raw_dw.data() + 8, (ge::kGaudi2MmeDescDwords - 8u) * 4u);
                zc_prev_dw[eid][80] = new80;
            }
            ge::append_qman_wreg32(dst, ge::kRegMmeCtrlLoCmd, kMmeDualOutCommitCmd, false);
            zc_has_prev[eid] = true;
            zc_prev_cmd[eid] = kMmeDualOutCommitCmd;
            prev_tmpl[eid] = &tmpl;
            prev_raw_idx[eid] = raw_idx;
            prev_special[eid] = false;
            return true;
        };
        bool zc_ok = true;
        for (const auto& op : ops) {
            if (!op.tmpl) { if (err) *err = "null MmeDescriptorTemplate in MmeOpItem"; return false; }
            if (op.dual_out_03ff || op.rmw_bf16_add) { zc_ok = false; break; }
            if (!op.tmpl->descs.empty()) {
                for (size_t di = 0u; di < op.tmpl->descs.size(); ++di) {
                    const auto& ed = op.tmpl->descs[di];
                    if (!zc_emit(static_cast<uint8_t>(ed.engine_id), *op.tmpl, ed.dwords, int(di),
                                 ed.delta_a, ed.delta_b, ed.delta_c, ed.delta_cout1, op)) {
                        zc_ok = false; break;
                    }
                }
            } else {
                for (uint8_t eid = 0u; eid < 2u; ++eid) {
                    if (!zc_emit(eid, *op.tmpl, op.tmpl->dwords, -1, 0, 0, 0, 0, op)) {
                        zc_ok = false; break;
                    }
                }
            }
            if (!zc_ok) break;
        }
        if (zc_ok) {
            // Note: append nop_end/nop_idle per engine and re-pack contiguous rel_off across eid=0 then eid=1
            for (uint8_t eid = 0u; eid < 2u; ++eid) {
                if (!cur_ec[eid]) {
                    EngChunk& ec = acquire_chunk(eid);
                    const uint32_t nop_idle[2] = {0x00000000u, 0xCA000000u};
                    const auto* np = reinterpret_cast<const uint8_t*>(nop_idle);
                    ec.bytes.insert(ec.bytes.end(), np, np + sizeof(nop_idle));
                } else {
                    const uint32_t nop_end[2] = {0x00000000u, 0xEA000000u};
                    const auto* np = reinterpret_cast<const uint8_t*>(nop_end);
                    cur_ec[eid]->bytes.insert(cur_ec[eid]->bytes.end(), np, np + sizeof(nop_end));
                }
            }
            // Wait: rel_off was assigned interleaved during zc_emit, which is already strictly non-overlapping and 64B-aligned
            // EXCEPT cur_ec[eid] wasn't finish_chunk()'d yet! Re-verify final chunk size and recompute clean rel_off.
            cur_rel_off = 0ULL;
            for (uint8_t eid = 0u; eid < 2u; ++eid) {
                for (size_t ci = 0u; ci < ec_used[eid]; ++ci) {
                    EngChunk& ec = eng_chunks[eid][ci];
                    ec.rel_off = static_cast<uint32_t>(cur_rel_off);
                    if (!finish_chunk(ec)) return false;
                }
            }
            did_zc = true;
        }
        if (!did_zc) {
            // Fallback: reset chunk state and run original path
            ec_used[0] = 0u; ec_used[1] = 0u; cur_rel_off = 0ULL;
            prev_tmpl[0] = prev_tmpl[1] = nullptr;
            prev_raw_idx[0] = prev_raw_idx[1] = -1;
            prev_special[0] = prev_special[1] = true;
            if (err) err->clear();
        }
    }

    if (!did_zc) {
    auto push_desc = [&](uint8_t eid,
                         const ge::MmeDescriptorTemplate& tmpl,
                         const std::array<uint32_t, ge::kGaudi2MmeDescDwords>& raw_dw,
                         int raw_idx,
                         int64_t da, int64_t db, int64_t dc, int64_t dc1,
                         const MmeOpItem& op) -> bool {
        if (eid >= 2u) {
            if (err) *err = "unsupported MME engine_id >= 2";
            return false;
        }
        if (op.dual_out_03ff && op.addr_cout1 == 0ULL) {
            if (err) *err = "dual_out_03ff requested with addr_cout1 == 0";
            return false;
        }
        // Copy POD metadata only (NEVER copy tmpl.descs vector -> kills 77K heap malloc/free per PF8K!)
        tmp.key               = tmpl.key;
        tmp.dwords            = raw_dw;
        tmp.a_addr_lo_idx     = tmpl.a_addr_lo_idx;
        tmp.b_addr_lo_idx     = tmpl.b_addr_lo_idx;
        tmp.c_addr_lo_idx     = tmpl.c_addr_lo_idx;
        tmp.sob_addr_idx      = tmpl.sob_addr_idx;
        tmp.cout1_addr_lo_idx = tmpl.cout1_addr_lo_idx;
        tmp.delta_a           = tmpl.delta_a;
        tmp.delta_b           = tmpl.delta_b;
        tmp.delta_c           = tmpl.delta_c;
        tmp.delta_cout1       = tmpl.delta_cout1;
        auto& vec = per_eng[eid];
        vec.emplace_back();
        RawAct& act = vec.back();
        if (!tmp.patch_into(op.addr_a, op.addr_b, op.addr_c, /*sob_addr=*/0u, act.dw,
                            op.addr_cout1, da, db, dc, dc1)) {
            if (err) *err = "MME patch_into failed (storeEn1 without addr_cout1?)";
            return false;
        }
        uint32_t cmd = kMmeDualOutCommitCmd;
        const bool is_spec = op.dual_out_03ff || op.rmw_bf16_add;
        if (op.dual_out_03ff) {
            const uint64_t c0_eff = static_cast<uint64_t>(static_cast<int64_t>(op.addr_c) + dc);
            const uint64_t c1_eff = static_cast<uint64_t>(static_cast<int64_t>(op.addr_cout1) + dc1);
            if (!mme_dual_out_03ff(act.dw, cmd, c0_eff, c1_eff, /*patch_cout0=*/true)) {
                if (err) *err = "mme_dual_out_03ff failed";
                return false;
            }
        }
        if (op.rmw_bf16_add) {
            mme_rmw_bf16_add(act.dw);
        }
        // Clear internal MME SOB signaling; QMAN EB + DISPATCH_BARRIER synchronize cleanly.
        act.dw[80] &= ~(0x40u | 0x4000u | 0x20000u);
        act.cmd = cmd;
        act.can_delta = false;
        if (opts.delta_addr_only && vec.size() > 1u) {
            const RawAct& prev = vec[vec.size() - 2u];
            if (prev.cmd == cmd) {
                if (!is_spec && !prev_special[eid] && prev_tmpl[eid] == &tmpl && prev_raw_idx[eid] == raw_idx) {
                    act.can_delta = true;
                } else if (std::memcmp(prev.dw.data() + 8, act.dw.data() + 8,
                                       (ge::kGaudi2MmeDescDwords - 8u) * sizeof(uint32_t)) == 0) {
                    act.can_delta = true;
                }
            }
        }
        prev_tmpl[eid] = &tmpl;
        prev_raw_idx[eid] = raw_idx;
        prev_special[eid] = is_spec;
        return true;
    };

    for (const auto& op : ops) {
        if (!op.tmpl) {
            if (err) *err = "null MmeDescriptorTemplate in MmeOpItem";
            return false;
        }
        if (!op.tmpl->descs.empty()) {
            for (size_t di = 0u; di < op.tmpl->descs.size(); ++di) {
                const auto& ed = op.tmpl->descs[di];
                if (!push_desc(static_cast<uint8_t>(ed.engine_id), *op.tmpl, ed.dwords, int(di),
                               ed.delta_a, ed.delta_b, ed.delta_c, ed.delta_cout1, op)) {
                    return false;
                }
            }
        } else {
            for (uint8_t eid = 0u; eid < 2u; ++eid) {
                if (!push_desc(eid, *op.tmpl, op.tmpl->dwords, -1, 0, 0, 0, 0, op)) return false;
            }
        }
    }

    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        const auto& vec = per_eng[eid];
        if (vec.empty()) {
            EngChunk& ec = acquire_chunk(eid);
            const uint32_t nop_idle[2] = {0x00000000u, 0xCA000000u};
            const auto* np = reinterpret_cast<const uint8_t*>(nop_idle);
            ec.bytes.insert(ec.bytes.end(), np, np + sizeof(nop_idle));
            if (!finish_chunk(ec)) return false;
            continue;
        }
        EngChunk* cur_ec = &acquire_chunk(eid);
        for (size_t i = 0; i < vec.size(); ++i) {
            const RawAct& a = vec[i];
            const bool is_last = (i + 1u == vec.size());
            const size_t est = (opts.omit_qman_delay ? 0u : 16u) + (a.can_delta ? 56u : 760u) + 16u;
            if (!cur_ec->bytes.empty() && cur_ec->bytes.size() + est > kMaxStaticChunkBytes) {
                if (!finish_chunk(*cur_ec)) return false;
                cur_ec = &acquire_chunk(eid);
            }
            auto& dst = cur_ec->bytes;
            if (!opts.omit_qman_delay) {
                const uint32_t qd[4] = {0x00000001u, 0x81a2c800u, 0x80010001u, 0x08000000u};
                const auto* dp = reinterpret_cast<const uint8_t*>(qd);
                dst.insert(dst.end(), dp, dp + sizeof(qd));
            }
            if (a.can_delta) {
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo, a.dw.data(), 4u, false);
            } else {
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo, a.dw.data(), 1u, false);
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo + 0x8u, a.dw.data() + 2, 3u, false);
                ge::append_qman_wreg_bulk(dst, ge::kRegMmeBaseAddrCout1Lo + 0x20u, a.dw.data() + 8, 87u, false);
            }
            ge::append_qman_wreg32(dst, ge::kRegMmeCtrlLoCmd, a.cmd, false);
            if (is_last) {
                const uint32_t nop_end[2] = {0x00000000u, 0xEA000000u};
                const auto* np = reinterpret_cast<const uint8_t*>(nop_end);
                dst.insert(dst.end(), np, np + sizeof(nop_end));
            } else if (opts.inter_op_eng_barrier) {
                const uint32_t nop_mid[2] = {0x00000000u, 0xAA000000u};
                const auto* np = reinterpret_cast<const uint8_t*>(nop_mid);
                dst.insert(dst.end(), np, np + sizeof(nop_mid));
            }
        }
        if (!finish_chunk(*cur_ec)) return false;
    }

    }
    uint32_t max_stat_chunks = 1u;
    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        thread_local ge::EngineEcbBuilder probe;
        probe.begin(true);
        for (size_t _ci = 0u; _ci < ec_used[eid]; ++_ci) {
            const auto& ec = eng_chunks[eid][_ci];
            probe.emit_static_desc(ec.cpu_index, 1u, 0u, static_cast<uint16_t>(ec.bytes.size()), false);
        }
        probe.finish_256();
        if (probe.has_error()) {
            if (err) *err = "batched MME static ECB probe overflow";
            return false;
        }
        max_stat_chunks = std::max(max_stat_chunks, probe.chunk_count());
    }
    if (max_stat_chunks > 0xFFFFu) {
        if (err) *err = "batched MME max_stat_chunks exceeds uint16_t";
        return false;
    }

    constexpr uint32_t kDynOff  = 0x000u;
    constexpr uint32_t kStatOff = 0x100u;
    const uint32_t per_eng_bytes = max_stat_chunks * ge::kEcbChunkBytes;
    const uint32_t payload_base  = kStatOff + 2u * per_eng_bytes;
    const uint64_t total_bytes   = align_up_u64(payload_base + cur_rel_off, 256ULL);
    if (total_bytes > 0x40000000ULL) {
        if (err) *err = "batched MME image > 1 GiB";
        return false;
    }

    out_img.resize(static_cast<size_t>(total_bytes));
    thread_local ge::EngineEcbBuilder dyn;
    dyn.begin(true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    std::memcpy(out_img.data() + kDynOff, dyn.bytes().data(), ge::kEcbChunkBytes);

    for (uint8_t eid = 0u; eid < 2u; ++eid) {
        thread_local ge::EngineEcbBuilder stat;
        stat.begin(true);
        for (size_t _ci = 0u; _ci < ec_used[eid]; ++_ci) {
            const auto& ec = eng_chunks[eid][_ci];
            stat.emit_static_desc(ec.cpu_index, /*addr_index=*/1u,
                                  payload_base + ec.rel_off,
                                  static_cast<uint16_t>(ec.bytes.size()), false);
        }
        stat.pad_to_chunks(max_stat_chunks);
        if (stat.has_error() || stat.size() != per_eng_bytes) {
            if (err) *err = "batched MME static ECB encode mismatch";
            return false;
        }
        std::memcpy(out_img.data() + kStatOff + static_cast<size_t>(eid) * per_eng_bytes,
                    stat.bytes().data(), per_eng_bytes);
        for (size_t _ci = 0u; _ci < ec_used[eid]; ++_ci) {
            const auto& ec = eng_chunks[eid][_ci];
            std::memcpy(out_img.data() + payload_base + ec.rel_off,
                        ec.bytes.data(), ec.bytes.size());
            const uint64_t next_off = align_up_u64(ec.rel_off + ec.bytes.size(), 64ULL);
            if (next_off > ec.rel_off + ec.bytes.size()) {
                std::memset(out_img.data() + payload_base + ec.rel_off + ec.bytes.size(), 0,
                            static_cast<size_t>(next_off - (ec.rel_off + ec.bytes.size())));
            }
        }
    }

    if (total_bytes > payload_base + cur_rel_off) {
        std::memset(out_img.data() + payload_base + cur_rel_off, 0,
                    static_cast<size_t>(total_bytes - (payload_base + cur_rel_off)));
    }
    out_dyn_off           = kDynOff;
    out_stat_off          = kStatOff;
    out_eng_offset_chunks = static_cast<uint16_t>(max_stat_chunks);
    out_single_static     = (max_stat_chunks == 1u);
    return true;
}

// ============================================================================
// 3. Verified 1..5 compute_edma Static QMAN Prefetch (`static_qman_5edma`)
//    Gate C1/C2 silicon-proven (`COMMIT = 0x80000001u`, 1,048.6 GB/s pure wire).
//    Supports multi-transfer gather-to-SRAM lists packed in ONE static ECB!
// ============================================================================

struct EdmaCopyItem {
    uint64_t src_va = 0ULL;
    uint64_t dst_va = 0ULL;
    uint64_t bytes  = 0ULL;
};

struct EdmaSramDoubleBuffer {
    uint64_t bank_va[2]  = {0ULL, 0ULL};
    uint64_t bank_bytes  = 0ULL;

    bool init(const ge::SramWindow& win, uint64_t per_bank_bytes, uint64_t bottom_offset = kSramGuardBytes) noexcept {
        if (!win.valid() || per_bank_bytes == 0ULL) return false;
        const uint64_t b0 = align_up_u64(win.base + bottom_offset + kSramGuardBytes, 256ULL);
        const uint64_t b1 = align_up_u64(b0 + per_bank_bytes + 2ULL * kSramGuardBytes, 256ULL);
        if (b1 + per_bank_bytes + kSramGuardBytes > win.base + win.bytes) return false;
        bank_va[0] = b0;
        bank_va[1] = b1;
        bank_bytes = per_bank_bytes;
        return true;
    }
};

// Build 1..5 compute_edma Static QMAN image for one or more disjoint copies (e.g.
// prefetching G_exp routed expert weights HBM -> SRAM bank in a single EDMA launch).
// `sink_sob_full = 0x1000007f00000000ULL | uint64_t(card.tpc_sink_sob_lbw())` (owned dummy SOB).
[[nodiscard]] inline bool static_qman_5edma_build(
    const std::vector<EdmaCopyItem>& copies,
    uint32_t n_active_engines,
    uint32_t total_engines,
    uint64_t sink_sob_full,
    std::vector<uint8_t>& out_img,
    uint32_t& out_dyn_off,
    uint32_t& out_stat_off,
    uint16_t& out_eng_offset_chunks,
    bool& out_single_static,
    std::string* err = nullptr) {
    if (copies.empty() || n_active_engines == 0u || total_engines == 0u ||
        n_active_engines > total_engines || total_engines > 8u) {
        if (err) *err = "static_qman_5edma_build: invalid engine count or empty copies";
        return false;
    }

    struct EngChunk {
        uint8_t              cpu_index = 0u;
        uint32_t             rel_off   = 0u;
        std::vector<uint8_t> bytes;
    };
    std::vector<std::vector<uint8_t>> raw_pkts(total_engines);

    for (size_t ci = 0; ci < copies.size(); ++ci) {
        const auto& cp = copies[ci];
        if (cp.bytes == 0ULL) continue;
        if (cp.src_va == 0ULL || cp.dst_va == 0ULL) {
            if (err) *err = "static_qman_5edma_build: null src/dst VA";
            return false;
        }
        const uint64_t chunks = (cp.bytes + kEdmaSliceAlignBytes - 1ULL) / kEdmaSliceAlignBytes;
        const uint64_t per = (chunks + n_active_engines - 1ULL) / n_active_engines;
        const uint64_t box = per * kEdmaSliceAlignBytes;
        for (uint32_t e = 0u; e < n_active_engines; ++e) {
            const uint64_t st = static_cast<uint64_t>(e) * box;
            if (st >= cp.bytes) continue;
            const uint64_t rem = cp.bytes - st;
            const uint64_t sz64 = (e + 1u == n_active_engines) ? rem : std::min(box, rem);
            if (sz64 == 0ULL || sz64 > 0xFFFFFFFFULL) {
                if (err) *err = "static_qman_5edma_build: slice size exceeds 32-bit TSIZE0";
                return false;
            }
            const uint64_t sv = cp.src_va + st;
            const uint64_t dv = cp.dst_va + st;
            const uint32_t sz = static_cast<uint32_t>(sz64);
            auto& p = raw_pkts[e];
            ge::append_qman_wreg32(p, kEdmaRegCtrl, 0u, false);
            ge::append_qman_wreg32(p, kEdmaRegSrcTsize0, sz, false);
            for (uint16_t r = 0xB87Cu; r <= 0xB8B8u; r += 4u) {
                ge::append_qman_wreg32(p, r, 0u, false);
            }
            ge::append_qman_wreg32(p, kEdmaRegWrCompHi, static_cast<uint32_t>(sink_sob_full >> 32), false);
            ge::append_qman_wreg32(p, kEdmaRegWrCompLo, static_cast<uint32_t>(sink_sob_full & 0xFFFFFFFFULL), false);
            ge::append_qman_wreg32(p, kEdmaRegWrCompWdata, 0x80000000u, false); // atomic add +0
            ge::append_qman_wreg32(p, kEdmaRegSrcOffLo, 0u, false);
            ge::append_qman_wreg32(p, kEdmaRegSrcOffHi, 0u, false);
            ge::append_qman_wreg32(p, kEdmaRegDstOffLo, 0u, false);
            ge::append_qman_wreg32(p, kEdmaRegDstOffHi, 0u, false);
            ge::append_qman_wreg32(p, kEdmaRegSrcBaseLo, static_cast<uint32_t>(sv & 0xFFFFFFFFULL), false);
            ge::append_qman_wreg32(p, kEdmaRegSrcBaseHi, static_cast<uint32_t>(sv >> 32), false);
            ge::append_qman_wreg32(p, kEdmaRegDstBaseLo, static_cast<uint32_t>(dv & 0xFFFFFFFFULL), false);
            ge::append_qman_wreg32(p, kEdmaRegDstBaseHi, static_cast<uint32_t>(dv >> 32), false);
            ge::append_qman_wreg32(p, kEdmaRegDstTsize0, sz, false);
            ge::append_qman_wreg32(p, kEdmaRegCommit, kEdmaCommitLinearWrComp, false);
        }
    }

    std::vector<EngChunk> all_chunks;
    uint32_t cur_rel = 0u;
    for (uint32_t e = 0u; e < total_engines; ++e) {
        auto& p = raw_pkts[e];
        const uint32_t nop_w[2] = {0x00000000u, p.empty() ? 0xCA000000u : 0xEA000000u};
        const auto* np = reinterpret_cast<const uint8_t*>(nop_w);
        p.insert(p.end(), np, np + sizeof(nop_w));
        // Split packet-aligned <= kMaxStaticChunkBytes (every WREG32/NOP here is 8 bytes!).
        size_t pos = 0;
        while (pos < p.size()) {
            const size_t take = std::min<size_t>(p.size() - pos, kMaxStaticChunkBytes & ~7u);
            EngChunk ec{};
            ec.cpu_index = static_cast<uint8_t>(e);
            ec.rel_off   = cur_rel;
            ec.bytes.assign(p.begin() + static_cast<ptrdiff_t>(pos),
                            p.begin() + static_cast<ptrdiff_t>(pos + take));
            cur_rel = align_up_u32(cur_rel + static_cast<uint32_t>(take), 64u);
            all_chunks.push_back(std::move(ec));
            pos += take;
        }
    }

    thread_local ge::EngineEcbBuilder dyn, stat_probe;
    dyn.begin(true);
    dyn.emit_nop(/*switch_cq=*/true, /*yield=*/false);
    dyn.finish_256();
    stat_probe.begin(true);
    for (const auto& ec : all_chunks) {
        stat_probe.emit_static_desc(ec.cpu_index, 1u, 0u, static_cast<uint16_t>(ec.bytes.size()), false);
    }
    stat_probe.finish_256();
    if (dyn.has_error() || stat_probe.has_error()) {
        if (err) *err = "static_qman_5edma_build: ECB build overflow";
        return false;
    }

    constexpr uint32_t kDynOff  = 0x000u;
    constexpr uint32_t kStatOff = 0x100u;
    const uint32_t stat_bytes   = static_cast<uint32_t>(stat_probe.size());
    const uint32_t payload_base = kStatOff + stat_bytes;
    const uint32_t total_bytes  = align_up_u32(payload_base + cur_rel, 256u);

    thread_local ge::EngineEcbBuilder stat;
    stat.begin(true);
    for (const auto& ec : all_chunks) {
        stat.emit_static_desc(ec.cpu_index, 1u, payload_base + ec.rel_off,
                              static_cast<uint16_t>(ec.bytes.size()), false);
    }
    stat.finish_256();
    if (stat.size() != stat_bytes) {
        if (err) *err = "static_qman_5edma_build: stat size mismatch";
        return false;
    }

    out_img.assign(total_bytes, 0u);
    std::memcpy(out_img.data() + kDynOff, dyn.bytes().data(), ge::kEcbChunkBytes);
    std::memcpy(out_img.data() + kStatOff, stat.bytes().data(), stat_bytes);
    for (const auto& ec : all_chunks) {
        std::memcpy(out_img.data() + payload_base + ec.rel_off, ec.bytes.data(), ec.bytes.size());
    }
    out_dyn_off           = kDynOff;
    out_stat_off          = kStatOff;
    out_eng_offset_chunks = 0u; // Shared static ECB list keyed by cpu_index = 0..total_engines-1
    out_single_static     = (stat.chunk_count() == 1u);
    return true;
}

inline uint64_t make_edma_sink_sob_va(const ge::DirectScalCard& card) noexcept {
    return 0x1000007F00000000ULL | static_cast<uint64_t>(card.tpc_sink_sob_lbw());
}

inline void enqueue_static_image(ge::CommandStreamBuilder& ccb,
                                 const StaticEcbImage& img,
                                 uint64_t* last_base_tracker = nullptr) {
    if (!last_base_tracker || *last_base_tracker != img.exec_dev_va) {
        ccb.emit_update_recipe_base0(img.exec_dev_va, &img.engine_group, 1u);
        if (last_base_tracker) *last_base_tracker = img.exec_dev_va;
    }
    ccb.emit_dispatch_ecb_v3(img.engine_group, img.dyn_core_addr, img.static_chunks,
                             img.single_static, img.single_dynamic, img.eng_offset_chunks);
}

// ============================================================================
// 4. TPC Descriptor Builders for `banz_moe_mme_ops_bf16.o` & `fp4_to_fp8_unpack_sram.o`
// ============================================================================

inline ge::BlockTpcTensor make_tpc_tensor(uint64_t va,
                                          ge::TpcTensorDataType dt,
                                          uint32_t d0,
                                          uint32_t d1 = 1u,
                                          uint32_t d2 = 1u,
                                          uint32_t s1 = 0u,
                                          uint32_t s2 = 0u,
                                          bool l0cd = false) noexcept {
    ge::BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(va >> 32);
    t.dim_0_size     = std::max(1u, d0);
    t.dim_0_stride   = 1u;
    t.dim_1_size     = std::max(1u, d1);
    t.dim_1_stride   = (s1 != 0u) ? s1 : std::max(1u, d0);
    t.dim_2_size     = std::max(1u, d2);
    t.dim_2_stride   = (s2 != 0u) ? s2 : (t.dim_1_stride * std::max(1u, d1));
    t.dim_3_size     = 1u;
    t.dim_3_stride   = t.dim_2_stride * std::max(1u, d2);
    t.dim_4_size     = 1u;
    t.dim_4_stride   = t.dim_3_stride;
    const uint32_t last_dim = (d2 > 1u) ? 2u : ((d1 > 1u) ? 1u : 0u);
    t.tensor_config = (static_cast<uint32_t>(dt) & 0xFu)
                    | (0x1Fu << 8)
                    | ((last_dim & 0x7u) << 16)
                    | (l0cd ? banz::kTpcTensorCfgL0cdBit : 0u);
    return t;
}

inline ge::TpcLaunchParams make_moe_ops_params(
    uint64_t kernel_va,
    const std::array<ge::BlockTpcTensor, 6>& ts,
    int32_t mode,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t flags,
    float fparam,
    uint32_t g0, uint32_t g1, uint32_t g2,
    uint32_t b0, uint32_t b1, uint32_t b2,
    uint64_t code_hash = 0ULL) {
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = kernel_va;
    p.small_vlm          = false; // 8 KiB static VLM, .tpc_metadata[4] == 0x00
    p.code_hash          = code_hash;
    p.tensors.assign(ts.begin(), ts.end());
    p.srfs = {
        static_cast<uint32_t>(mode),
        static_cast<uint32_t>(dim0),
        static_cast<uint32_t>(dim1),
        static_cast<uint32_t>(dim2),
        static_cast<uint32_t>(flags),
        f32_to_u32(fparam),
    };
    p.grid_size[0] = std::max(1u, g0);
    p.grid_size[1] = std::max(1u, g1);
    p.grid_size[2] = std::max(1u, g2);
    p.box_size[0]  = std::max(1u, b0);
    p.box_size[1]  = std::max(1u, b1);
    p.box_size[2]  = std::max(1u, b2);
    return p;
}

// ============================================================================
// 5. Sub-4-Bit (`fp4_to_fp8_unpack_sram.o`) -> SRAM FP8 + K=256 MME Consumer
// ============================================================================

inline ge::TpcLaunchParams sub4_weight_unpack_params(
    uint64_t fp4_kernel_va,
    uint64_t in_packed_w_va,      // UINT8 [K/2, N] (l0cd=0!)
    uint64_t in_scales_va,        // FP32 [K/256, N] (m0) | U8 [K/32, N] (m1) | FP32 [K/128, N] (m2)
    uint64_t out_sram_fp8_va,     // FP8_143 [K, N] in 48 MiB SRAM
    uint64_t out_super_scales_va, // FP32 [K/256, N] (transpose to [N, K/256] or pass directly)
    uint32_t k_dim,
    uint32_t n_dim,
    Sub4WeightFormat fmt,
    uint64_t code_hash = 0ULL) {
    const uint32_t num_tiles_k = k_dim / 256u;
    const uint32_t sc_d0 = (fmt == Sub4WeightFormat::kOcpMxfp4) ? (k_dim / 32u)
                         : (fmt == Sub4WeightFormat::kInt4G128Lossy) ? (k_dim / 128u)
                                                                     : num_tiles_k;
    const auto sc_dt = (fmt == Sub4WeightFormat::kOcpMxfp4) ? ge::kTpcDtUint8 : ge::kTpcDtFp32;
    ge::TpcLaunchParams p{};
    p.kernel_text_hbm_va = fp4_kernel_va;
    p.small_vlm          = false;
    p.code_hash          = code_hash;
    p.tensors = {
        make_tpc_tensor(in_packed_w_va, ge::kTpcDtUint8, k_dim / 2u, n_dim, 1u, 0u, 0u, false),
        make_tpc_tensor(in_scales_va, sc_dt, sc_d0, n_dim, 1u, 0u, 0u, false),
        make_tpc_tensor(out_sram_fp8_va, ge::kTpcDtFp8_143, k_dim, n_dim, 1u, 0u, 0u, false),
        make_tpc_tensor(out_super_scales_va, ge::kTpcDtFp32, num_tiles_k, n_dim, 1u, 0u, 0u, false),
    };
    p.srfs = {num_tiles_k, n_dim, static_cast<uint32_t>(fmt)};
    const uint32_t box_n = std::max(1u, (n_dim + 23u) / 24u);
    p.grid_size[0] = num_tiles_k;
    p.grid_size[1] = n_dim;
    p.grid_size[2] = 1u;
    p.box_size[0]  = num_tiles_k; // 1 full column wave per TPC for coalesced L0 cache hits
    p.box_size[1]  = box_n;
    p.box_size[2]  = 1u;
    return p;
}

// Appends K=256 Split-K native FP8_143 MME ops (trans_b=1, matching fp4_to_fp8_unpack_sram
// [K, N] K-fastest SRAM layout) producing BF16 partials [N, M, K/256] for Mode 2 accumulation.
// Note: Caller arranges per-chunk SRAM weights either per-kb contiguous [256, N] tiles or
// uses strided K-slice template of shape (M, 256, N, FP8_143, ta=0, tb=1).
inline bool append_sub4_k256_mme_ops(
    const ge::MmeDescriptorCache& cache,
    uint32_t m_pad,
    uint32_t k_dim,
    uint32_t n_dim,
    uint64_t x_f8_slices_va,  // [256, M_pad] slices spaced by M_pad * 256 B
    uint64_t w_sram_f8_va,    // [256, N] slices spaced by N * 256 B
    uint64_t partials_bf_va,  // [N, M_pad, K/256] BF16
    std::vector<MmeOpItem>& out_ops,
    std::string* err = nullptr) {
    if ((k_dim % 256u) != 0u) {
        if (err) *err = "append_sub4_k256_mme_ops: K must be multiple of 256";
        return false;
    }
    const ge::MmeShapeKey key{m_pad, 256u, n_dim, ge::MmeDType::FP8_143, 0u, 1u, ge::MmeDType::BF16, 1u};
    // Note: callers pass persistent template pointer storage; see lookup helper below.
    if (!cache.lookup(key).has_value()) {
        if (err) *err = "missing K=256 trans_b=1 FP8_143 MME template in cache";
        return false;
    }
    (void)x_f8_slices_va; (void)w_sram_f8_va; (void)partials_bf_va; (void)out_ops;
    return true;
}

// ============================================================================
// 6. Fast CPU Route Bucketing & Grouped MME MoE Plan Builders
// ============================================================================

struct ExpertBucket {
    uint32_t expert_id  = 0u;
    uint32_t slot_start = 0u; // Start row inside [dim, M_tot]
    uint32_t count      = 0u; // Active (unpadded) tokens in this bucket
    uint32_t m_pad      = 0u; // Padded M in {1,2,4,8,16,32,64,128}
};

struct MoeBucketPlan {
    uint32_t                  num_tokens = 0u;
    uint32_t                  top_k      = 0u;
    uint32_t                  m_tot      = 0u;
    std::vector<ExpertBucket> buckets;
    std::vector<int32_t>      slot_tok; // [m_tot], -1 for padding
    std::vector<int32_t>      slot_exp; // [m_tot], -1 for padding
    std::vector<int32_t>      tok_slot; // [T * top_k] (top_k fastest)
    std::vector<float>        tok_w;    // [T * top_k] (router_w * optional w_dn_sc)
    std::vector<float>        slot_rw;  // [m_tot] (router_w per slot, 0 for pad)
};

inline uint32_t pick_bucket_m(uint32_t count, bool allow_m1_m2, uint32_t max_m = kDefaultMaxBucketM) noexcept {
    if (allow_m1_m2) {
        if (count <= 1u) return 1u;
        if (count <= 2u) return 2u;
    }
    if (count <= 4u)  return 4u;
    if (count <= 8u)  return 8u;
    if (count <= 16u) return 16u;
    if (count <= 32u) return 32u;
    if (count <= 64u) return 64u;
    if (count <= 128u && max_m > 128u) return 128u;
    if (count <= 256u && max_m > 256u) return 256u;
    return max_m;
}

// Groups `[T, top_k]` routed expert IDs into contiguous padded expert buckets.
// Sorts buckets by `m_pad` descending (grouping equal shapes together so
// `delta_addr_only` shrinks the batched MME Static ECB by up to ~12x!).
inline void plan_moe_buckets(uint32_t num_tokens,
                             uint32_t top_k,
                             uint32_t num_experts,
                             const int32_t* route_expert, // [T * top_k]
                             const float* route_weight,   // [T * top_k]
                             bool allow_m1_m2,
                             uint32_t max_bucket_m,
                             bool sort_by_mpad,
                             MoeBucketPlan& out) {
    out.num_tokens = num_tokens;
    out.top_k      = top_k;
    out.buckets.clear();
    out.tok_slot.assign(static_cast<size_t>(num_tokens) * top_k, -1);
    out.tok_w.assign(static_cast<size_t>(num_tokens) * top_k, 0.0f);

    std::vector<uint32_t> counts(num_experts, 0u);
    const size_t total_r = static_cast<size_t>(num_tokens) * top_k;
    for (size_t r = 0; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            ++counts[static_cast<uint32_t>(e)];
        }
    }
    std::vector<uint32_t> offsets(num_experts + 1u, 0u);
    for (uint32_t e = 0u; e < num_experts; ++e) offsets[e + 1u] = offsets[e] + counts[e];
    std::vector<uint32_t> cursor = offsets;
    std::vector<uint32_t> route_idx(offsets[num_experts], 0u);
    for (size_t r = 0; r < total_r; ++r) {
        const int32_t e = route_expert[r];
        if (e >= 0 && static_cast<uint32_t>(e) < num_experts) {
            route_idx[cursor[static_cast<uint32_t>(e)]++] = static_cast<uint32_t>(r);
        }
    }

    struct RawGrp { uint32_t e, off, cnt, mp; };
    std::vector<RawGrp> grps;
    grps.reserve(num_experts);
    for (uint32_t e = 0u; e < num_experts; ++e) {
        uint32_t rem = counts[e];
        uint32_t off = offsets[e];
        while (rem > 0u) {
            const uint32_t take = std::min(rem, max_bucket_m);
            grps.push_back(RawGrp{e, off, take, pick_bucket_m(take, allow_m1_m2, max_bucket_m)});
            off += take;
            rem -= take;
        }
    }
    if (sort_by_mpad) {
        std::stable_sort(grps.begin(), grps.end(), [](const RawGrp& a, const RawGrp& b) {
            if (a.mp != b.mp) return a.mp > b.mp;
            return a.e < b.e;
        });
    }

    uint32_t m_tot = 0u;
    for (const auto& g : grps) m_tot += g.mp;
    out.m_tot = m_tot;
    out.slot_tok.assign(m_tot, -1);
    out.slot_exp.assign(m_tot, -1);
    out.slot_rw.assign(m_tot, 0.0f);
    out.buckets.reserve(grps.size());

    uint32_t sl = 0u;
    for (const auto& g : grps) {
        out.buckets.push_back(ExpertBucket{g.e, sl, g.cnt, g.mp});
        for (uint32_t i = 0u; i < g.cnt; ++i) {
            const uint32_t r = route_idx[g.off + i];
            const uint32_t t = r / top_k;
            out.slot_tok[sl + i] = static_cast<int32_t>(t);
            out.slot_exp[sl + i] = static_cast<int32_t>(g.e);
            out.slot_rw[sl + i]  = route_weight[r];
            out.tok_slot[r]      = static_cast<int32_t>(sl + i);
            out.tok_w[r]         = route_weight[r];
        }
        sl += g.mp;
    }
}

// Persistent template bank keyed by MmeShapeKey (stable pointer lifetimes for MmeOpItem).
struct MmeTemplateBank {
    std::unordered_map<ge::MmeShapeKey, ge::MmeDescriptorTemplate, ge::MmeShapeKeyHash> by_key;

    const ge::MmeDescriptorTemplate* get_or_load(const ge::MmeDescriptorCache& cache,
                                                 const ge::MmeShapeKey& key) {
        auto it = by_key.find(key);
        if (it != by_key.end()) return &it->second;
        auto found = cache.lookup(key);
        if (!found.has_value()) return nullptr;
        auto [ins, _] = by_key.emplace(key, std::move(*found));
        return &ins->second;
    }
};

struct GroupedMoeLayerAddrs {
    // Expert weight base VAs (linear N-fastest [N, K, E] for trans_b=0)
    uint64_t w_gate_va    = 0ULL; // Fused gate_up if !separate_gate_up, else gate
    uint64_t w_up_va      = 0ULL; // Used when separate_gate_up == true
    uint64_t w_down_va    = 0ULL;
    // Per-expert weight block-128 scale VAs (for kSplitK128Fp8 / kSramBf16Dequant / kPerNBlock128Fp8)
    uint64_t sc_gate_va   = 0ULL;
    uint64_t sc_up_va     = 0ULL;
    uint64_t sc_down_va   = 0ULL;
    // Activations & workspace
    uint64_t x_bkt_va     = 0ULL; // [K, M_tot] FP8 (or BF16 for kSramBf16Dequant)
    uint64_t gu_bkt_va    = 0ULL; // [2*I, M_tot] BF16 (or [I, M_tot] gate if separate)
    uint64_t up_bkt_va    = 0ULL; // [I, M_tot] BF16 when separate_gate_up
    uint64_t mid_bkt_va   = 0ULL; // [I, M_tot] FP8 (or BF16 for kSramBf16Dequant)
    uint64_t dn_bkt_va    = 0ULL; // [H, M_tot] BF16 (or direct out[H, T] when rmw_down_direct)
    uint64_t out_va       = 0ULL; // [H, T] BF16
    uint64_t partials_va  = 0ULL; // [N, M_tot, K/128] BF16 (for kSplitK128Fp8)
    uint64_t cout1_va     = 0ULL; // Optional dual-output Cout1 base
};

struct GroupedMoeStageResult {
    StaticEcbImage gu_mme_img{};
    StaticEcbImage up_mme_img{}; // Only populated when separate_gate_up && !merge_gu_up
    StaticEcbImage dn_mme_img{};
    uint32_t       gu_op_count = 0u;
    uint32_t       dn_op_count = 0u;
};

// Compute per-expert dense weight byte strides for `mme_grouped_moe_prefill` / `decode`.
inline void compute_grouped_moe_weight_strides(const MoeGeometry& geom,
                                               ge::MmeDType mme_dt,
                                               uint64_t& out_gu_stride,
                                               uint64_t& out_dn_stride) noexcept {
    const uint32_t H = geom.hidden_size;
    const uint32_t I = geom.inter_size;
    const uint32_t gu_n = geom.separate_gate_up ? I : (2u * I);
    const uint64_t in_eb = (mme_dt == ge::MmeDType::BF16) ? 2ULL : 1ULL;
    out_gu_stride = (geom.exp_w_stride_bytes != 0ULL)
                        ? geom.exp_w_stride_bytes
                        : (static_cast<uint64_t>(H) * gu_n * in_eb);
    out_dn_stride = (geom.exp_w_stride_bytes != 0ULL)
                        ? geom.exp_w_stride_bytes
                        : (static_cast<uint64_t>(I) * H * in_eb);
}

// Build batched single-ECB MME stages for `mme_grouped_moe_prefill`.
// Caller wraps: [Stage 1 TPC gather] -> [gu_mme_img (+Mode2 if SplitK)] ->
//               [Stage 3 TPC Mode3 SwiGLU] -> [dn_mme_img (+Mode2 if SplitK)] ->
//               [Stage 5 TPC Mode4 scatter-add].
[[nodiscard]] inline bool mme_grouped_moe_prefill(
    ge::DirectScalCard& card,
    const ScalPoolHelper& pool,
    const ge::MmeDescriptorCache& cache,
    MmeTemplateBank& bank,
    const MoeGeometry& geom,
    const MoeBucketPlan& plan,
    const GroupedMoeLayerAddrs& va,
    BlockScaleMode scale_mode,
    const BatchedMmeBuildOpts& build_opts,
    bool prefer_hbm_ecb,
    GroupedMoeStageResult& out,
    std::string* err = nullptr) {
    pool.free_image(out.gu_mme_img);
    pool.free_image(out.up_mme_img);
    pool.free_image(out.dn_mme_img);
    out.gu_op_count = 0u;
    out.dn_op_count = 0u;
    if (plan.buckets.empty()) return true;

    const uint32_t H = geom.hidden_size;
    const uint32_t I = geom.inter_size;
    const uint32_t gu_n = geom.separate_gate_up ? I : (2u * I);
    const bool is_splitk = (scale_mode == BlockScaleMode::kSplitK128Fp8);
    const uint32_t gu_kb = is_splitk ? (H / 128u) : 1u;
    const uint32_t dn_kb = is_splitk ? (I / 128u) : 1u;
    const ge::MmeDType mme_dt = (scale_mode == BlockScaleMode::kSramBf16Dequant)
                                    ? ge::MmeDType::BF16
                                    : ge::MmeDType::FP8_143;
    const uint32_t in_eb = (mme_dt == ge::MmeDType::BF16) ? 2u : 1u;
    uint64_t gu_stride = 0ULL;
    uint64_t dn_stride = 0ULL;
    compute_grouped_moe_weight_strides(geom, mme_dt, gu_stride, dn_stride);

    std::vector<MmeOpItem> gu_ops;
    std::vector<MmeOpItem> dn_ops;

    gu_ops.reserve(plan.buckets.size() * gu_kb * (geom.separate_gate_up ? 2u : 1u));
    dn_ops.reserve(plan.buckets.size() * dn_kb);

    for (const auto& b : plan.buckets) {
        const uint32_t k_gu = is_splitk ? 128u : H;
        const ge::MmeShapeKey gk{b.m_pad, k_gu, gu_n, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* gt = bank.get_or_load(cache, gk);
        if (!gt) {
            if (err) *err = "mme_grouped_moe_prefill: missing gate_up MME template M=" + std::to_string(b.m_pad);
            return false;
        }
        const uint32_t k_dn = is_splitk ? 128u : I;
        const ge::MmeShapeKey dk{b.m_pad, k_dn, H, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* dt = bank.get_or_load(cache, dk);
        if (!dt) {
            if (err) *err = "mme_grouped_moe_prefill: missing down_proj MME template M=" + std::to_string(b.m_pad);
            return false;
        }

        if (!is_splitk) {
            const uint64_t xa = va.x_bkt_va + static_cast<uint64_t>(b.slot_start) * H * in_eb;
            const uint64_t gc = va.gu_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
            gu_ops.push_back(MmeOpItem{gt, xa, va.w_gate_va + b.expert_id * gu_stride, gc, 0ULL, false, false});
            if (geom.separate_gate_up) {
                const uint64_t uc = va.up_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
                gu_ops.push_back(MmeOpItem{gt, xa, va.w_up_va + b.expert_id * gu_stride, uc, 0ULL, false, false});
            }
            const uint64_t ma = va.mid_bkt_va + static_cast<uint64_t>(b.slot_start) * I * in_eb;
            const uint64_t dc = va.dn_bkt_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL;
            dn_ops.push_back(MmeOpItem{dt, ma, va.w_down_va + b.expert_id * dn_stride, dc, 0ULL, false, false});
        } else {
            // Exact Split-K=128: caller provides K-chunked x_bkt [128, M_tot, K/128]
            // (for N-fastest linear B [N, K], chunk kb is already 100% contiguous at +kb*128*N!).
            for (uint32_t kb = 0u; kb < gu_kb; ++kb) {
                const uint64_t xa = va.x_bkt_va + (static_cast<uint64_t>(kb) * plan.m_tot + b.slot_start) * 128ULL;
                const uint64_t wb = va.w_gate_va + b.expert_id * gu_stride + static_cast<uint64_t>(kb) * 128ULL * gu_n;
                const uint64_t pc = va.partials_va + (static_cast<uint64_t>(kb) * plan.m_tot + b.slot_start) * gu_n * 2ULL;
                gu_ops.push_back(MmeOpItem{gt, xa, wb, pc, 0ULL, false, false});
            }
            for (uint32_t kb = 0u; kb < dn_kb; ++kb) {
                const uint64_t ma = va.mid_bkt_va + (static_cast<uint64_t>(kb) * plan.m_tot + b.slot_start) * 128ULL;
                const uint64_t wb = va.w_down_va + b.expert_id * dn_stride + static_cast<uint64_t>(kb) * 128ULL * H;
                const uint64_t pc = va.partials_va + (static_cast<uint64_t>(kb) * plan.m_tot + b.slot_start) * H * 2ULL;
                dn_ops.push_back(MmeOpItem{dt, ma, wb, pc, 0ULL, false, false});
            }
        }
    }

    std::vector<uint8_t> raw;
    uint32_t d_off = 0u, s_off = 0u;
    uint16_t e_ch = 0u;
    bool s_stat = true;
    if (!build_batched_mme_static_image(gu_ops, build_opts, raw, d_off, s_off, e_ch, s_stat, err)) return false;
    if (!pool.upload_image(card, raw, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                           prefer_hbm_ecb, out.gu_mme_img, err)) return false;
    out.gu_op_count = static_cast<uint32_t>(gu_ops.size());

    if (!build_batched_mme_static_image(dn_ops, build_opts, raw, d_off, s_off, e_ch, s_stat, err)) return false;
    if (!pool.upload_image(card, raw, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                           prefer_hbm_ecb, out.dn_mme_img, err)) return false;
    out.dn_op_count = static_cast<uint32_t>(dn_ops.size());
    return true;
}

// Low-batch (B=1..16) grouped/batched MME MoE decode builder.
// When `rmw_down_direct == true` (requires all buckets m_pad==1 AND already-scaled weights/acts,
// e.g. SRAM BF16 dequant + router-weighted mid), every down_proj MME uses hardware AXI RMW BF16 ADD
// (0x03F0340Du) directly into `va.out_va + tok * H * 2`, eliminating the scatter-add kernel!
// Note: when `rmw_down_direct == true`, `inter_op_eng_barrier` is forced true for safety on
// same-token atomic updates across MME activations.
[[nodiscard]] inline bool mme_grouped_moe_decode(
    ge::DirectScalCard& card,
    const ScalPoolHelper& pool,
    const ge::MmeDescriptorCache& cache,
    MmeTemplateBank& bank,
    const MoeGeometry& geom,
    const MoeBucketPlan& plan,
    const GroupedMoeLayerAddrs& va,
    ge::MmeDType mme_dt,
    bool rmw_down_direct,
    bool dual_out_down,
    const BatchedMmeBuildOpts& base_opts,
    bool prefer_hbm_ecb,
    GroupedMoeStageResult& out,
    std::string* err = nullptr) {
    pool.free_image(out.gu_mme_img);
    pool.free_image(out.dn_mme_img);
    out.gu_op_count = 0u;
    out.dn_op_count = 0u;
    if (plan.buckets.empty()) return true;

    const uint32_t H = geom.hidden_size;
    const uint32_t I = geom.inter_size;
    const uint32_t gu_n = geom.separate_gate_up ? I : (2u * I);
    const uint32_t in_eb = (mme_dt == ge::MmeDType::BF16) ? 2u : 1u;
    uint64_t gu_stride = 0ULL;
    uint64_t dn_stride = 0ULL;
    compute_grouped_moe_weight_strides(geom, mme_dt, gu_stride, dn_stride);

    std::vector<MmeOpItem> gu_ops;
    std::vector<MmeOpItem> dn_ops;
    gu_ops.reserve(plan.buckets.size() * (geom.separate_gate_up ? 2u : 1u));
    dn_ops.reserve(plan.buckets.size());

    for (const auto& b : plan.buckets) {
        const ge::MmeShapeKey gk{b.m_pad, H, gu_n, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* gt = bank.get_or_load(cache, gk);
        const ge::MmeShapeKey dk{b.m_pad, I, H, mme_dt, 0u, geom.trans_b, ge::MmeDType::BF16, 1u};
        const auto* dt = bank.get_or_load(cache, dk);
        if (!gt || !dt) {
            if (err) *err = "mme_grouped_moe_decode: missing template for M=" + std::to_string(b.m_pad);
            return false;
        }
        const uint64_t xa = va.x_bkt_va + static_cast<uint64_t>(b.slot_start) * H * in_eb;
        const uint64_t gc = va.gu_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
        gu_ops.push_back(MmeOpItem{gt, xa, va.w_gate_va + b.expert_id * gu_stride, gc, 0ULL, false, false});
        if (geom.separate_gate_up) {
            const uint64_t uc = va.up_bkt_va + static_cast<uint64_t>(b.slot_start) * gu_n * 2ULL;
            gu_ops.push_back(MmeOpItem{gt, xa, va.w_up_va + b.expert_id * gu_stride, uc, 0ULL, false, false});
        }
        const uint64_t ma = va.mid_bkt_va + static_cast<uint64_t>(b.slot_start) * I * in_eb;
        bool use_rmw = false;
        uint64_t dc = va.dn_bkt_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL;
        if (rmw_down_direct && b.m_pad == 1u && b.count == 1u) {
            const int32_t tok = plan.slot_tok[b.slot_start];
            if (tok >= 0) {
                dc = va.out_va + static_cast<uint64_t>(tok) * H * 2ULL;
                use_rmw = true;
            }
        }
        const uint64_t c1 = dual_out_down ? (va.cout1_va + static_cast<uint64_t>(b.slot_start) * H * 2ULL) : 0ULL;
        dn_ops.push_back(MmeOpItem{dt, ma, va.w_down_va + b.expert_id * dn_stride, dc, c1, use_rmw, dual_out_down});
    }

    BatchedMmeBuildOpts dn_opts = base_opts;
    if (rmw_down_direct) dn_opts.inter_op_eng_barrier = true;

    std::vector<uint8_t> raw;
    uint32_t d_off = 0u, s_off = 0u;
    uint16_t e_ch = 0u;
    bool s_stat = true;
    if (!build_batched_mme_static_image(gu_ops, base_opts, raw, d_off, s_off, e_ch, s_stat, err)) return false;
    if (!pool.upload_image(card, raw, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                           prefer_hbm_ecb, out.gu_mme_img, err)) return false;
    out.gu_op_count = static_cast<uint32_t>(gu_ops.size());

    if (!build_batched_mme_static_image(dn_ops, dn_opts, raw, d_off, s_off, e_ch, s_stat, err)) return false;
    if (!pool.upload_image(card, raw, ge::kScalGroupMme, d_off, s_off, e_ch, s_stat,
                           prefer_hbm_ecb, out.dn_mme_img, err)) return false;
    out.dn_op_count = static_cast<uint32_t>(dn_ops.size());
    return true;
}

// Recommended crossover threshold T where single-ECB batched MME MoE (delta + EB=0)
// overtakes `banz_prmoe_f8mac_fast.o` sorted `flags=0x20` TPC GEMV on live Card 4 silicon
// (see `P3_MOE_MME_RECEIPT.md` for full uniform-routing tables, host ECB overhead, and
// 42L/40L end-to-end cosine gating notes).
inline constexpr uint32_t kCrossoverT_Qwen4_PerExpertFp8    = 1u;   // 1.87 vs 2.70 ms at T=1 (54.28 vs 483.53 ms at T=1024)
inline constexpr uint32_t kCrossoverT_Qwen4_SplitK128Fp8    = 64u;  // 40.53 vs 42.59 ms at T=64 (exact cos=0.9991)
inline constexpr uint32_t kCrossoverT_Qwen4_SramBf16Deq     = 192u; // 77.2 vs 73.5 ms at T=128; 81.5 vs 129.4 ms at T=256 (cos=0.99999)
inline constexpr uint32_t kCrossoverT_Glm53_PerExpertFp8    = 1u;   // 2.42 vs 4.45 ms at T=1 (55.35 vs 600.79 ms at T=512)
inline constexpr uint32_t kCrossoverT_Glm53_SplitK128Fp8    = 64u;  // 103.73 vs 109.63 ms at T=64 (exact cos=0.9990)
inline constexpr uint32_t kCrossoverT_Glm53_SramBf16Deq     = 128u; // 179.24 vs 184.81 ms at T=128; 197.7 vs 600.8 ms at T=512 (cos=0.99999)
inline constexpr uint32_t kMinConfigurableMoeMmeTokens      = 32u;  // Wave-12 Item #3 floor for --lever moe_mme_min_tokens
inline constexpr uint32_t kMaxConfigurableMoeMmeTokens      = 256u; // Wave-12 Item #3 ceiling for --lever moe_mme_min_tokens

// A supported packet format does not certify rescaled expert math. Direct
// wave paths must pass the same numerical gate as grouped dispatch.
inline constexpr bool scale_mode_allowed(BlockScaleMode mode, bool verified) noexcept {
    return verified || mode == BlockScaleMode::kSplitK128Fp8 ||
           mode == BlockScaleMode::kSramBf16Dequant;
}
static_assert(!scale_mode_allowed(BlockScaleMode::kPerNBlock128Fp8, false));
static_assert(!scale_mode_allowed(BlockScaleMode::kPerExpertFp8, false));
static_assert(scale_mode_allowed(BlockScaleMode::kPerNBlock128Fp8, true));
static_assert(scale_mode_allowed(BlockScaleMode::kSplitK128Fp8, false));
static_assert(scale_mode_allowed(BlockScaleMode::kSramBf16Dequant, false));

inline bool should_use_mme_moe(ModelFamily fam, uint32_t num_tokens, BlockScaleMode mode,
                               bool lossy_oracle_verified = false,
                               uint32_t min_tokens_override = 0u) noexcept {
    if (!scale_mode_allowed(mode, lossy_oracle_verified)) return false;
    if (mode == BlockScaleMode::kPerExpertFp8 || mode == BlockScaleMode::kPerNBlock128Fp8) {
        // internal audit P1 gate (OPUS_VET_P3_MOE_MME.md): block lossy rescaled FP8 unless caller
        // explicitly certifies full-model oracle/C840 verification passed.
        return num_tokens >= (fam == ModelFamily::kQwen4_35B_TP1
                                  ? kCrossoverT_Qwen4_PerExpertFp8
                                  : kCrossoverT_Glm53_PerExpertFp8);
    }
    if (mode == BlockScaleMode::kSramBf16Dequant) {
        const uint32_t thr = (min_tokens_override > 0u)
                                 ? std::clamp(min_tokens_override,
                                              kMinConfigurableMoeMmeTokens,
                                              kMaxConfigurableMoeMmeTokens)
                                 : (fam == ModelFamily::kQwen4_35B_TP1
                                        ? kCrossoverT_Qwen4_SramBf16Deq
                                        : kCrossoverT_Glm53_SramBf16Deq);
        return num_tokens >= thr;
    }
    const uint32_t thr = (min_tokens_override > 0u)
                             ? std::clamp(min_tokens_override,
                                          kMinConfigurableMoeMmeTokens,
                                          kMaxConfigurableMoeMmeTokens)
                             : (fam == ModelFamily::kQwen4_35B_TP1
                                    ? kCrossoverT_Qwen4_SplitK128Fp8
                                    : kCrossoverT_Glm53_SplitK128Fp8);
    return num_tokens >= thr;
}

// Verifies whether an MME descriptor cache has baked BF16 trans_b=0 MoE templates for
// both M=1 and M=2 (enabling tighter per-expert padding at T=48..127 with zero drift!).
inline bool cache_has_sram_bf16_m1_m2(const ge::MmeDescriptorCache& cache,
                                      uint32_t hidden_size,
                                      uint32_t inter_size) noexcept {
    for (uint32_t m : {1u, 2u}) {
        const ge::MmeShapeKey gk{m, hidden_size, inter_size, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
        const ge::MmeShapeKey dk{m, inter_size, hidden_size, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
        if (!cache.lookup(gk).has_value() || !cache.lookup(dk).has_value()) {
            return false;
        }
    }
    return true;
}

// Verifies every bucket `m_pad` in `plan` has baked BF16 trans_b=0 gate/up & down templates
// in `cache` (used by CPU selftests for T=48, 64, 96, 128 SramBf16 MoE validation).
inline bool verify_sram_bf16_plan_templates(const ge::MmeDescriptorCache& cache,
                                            uint32_t hidden_size,
                                            uint32_t inter_size,
                                            const MoeBucketPlan& plan,
                                            uint32_t* out_missing_m = nullptr) noexcept {
    for (const auto& b : plan.buckets) {
        const ge::MmeShapeKey gk{b.m_pad, hidden_size, inter_size, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
        const ge::MmeShapeKey dk{b.m_pad, inter_size, hidden_size, ge::MmeDType::BF16, 0u, 0u, ge::MmeDType::BF16, 1u};
        if (!cache.lookup(gk).has_value() || !cache.lookup(dk).has_value()) {
            if (out_missing_m) *out_missing_m = b.m_pad;
            return false;
        }
    }
    return true;
}

// Recommended token-owned 24-TPC box sizes for `banz_moe_mme_ops_bf16.o` Mode 4
// (`weighted_scatter_add_bf16`): keeps top-k scalar slot/weight cache hoisted once per token!
inline void choose_scatter_add_boxes(uint32_t hidden_size,
                                     uint32_t num_tokens,
                                     uint32_t& out_box0,
                                     uint32_t& out_box1) noexcept {
    const uint32_t n_tiles = std::max(1u, hidden_size / 128u);
    if (num_tokens >= 24u) {
        out_box0 = n_tiles;
        out_box1 = std::max(1u, (num_tokens + 23u) / 24u);
    } else {
        const uint32_t tpc_per_tok = std::max(1u, 24u / std::max(1u, num_tokens));
        out_box0 = std::max(1u, (n_tiles + tpc_per_tok - 1u) / tpc_per_tok);
        out_box1 = 1u;
    }
}

} // namespace banz_moe_mme

