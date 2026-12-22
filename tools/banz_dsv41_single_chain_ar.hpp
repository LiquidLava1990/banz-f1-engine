// SPDX-License-Identifier: Apache-2.0
#pragma once
// DeepSeek V4.1 Single-Chain In-Chain RoCEv2 AllReduce Mega-Chain Builder & Patcher
// (`tools/banz_dsv41_single_chain_ar.hpp`).
//
// Opt-in via `BANZ_DSV41_DD_SINGLE_CHAIN_AR=1` (default `0`).
// Collapses per-layer Attention + RoCEv2 AllReduce + EP4 Ping-Pong FFN + RoCEv2 AllReduce
// across contiguous hook-free layer spans into minimal unbroken `PreparedChain` mega-chains:
//   - Zero mid-step hook boundaries (e.g. non-hook decode): 1 mega-chain (40 layers, 80 ARs)
//     or `ceil(40 / BANZ_DSV41_DD_SINGLE_CHAIN_MAX_LAYERS)` chains (e.g. 1..4 chains).
//   - Live serving with Engram (L1/L14) + 8 KV-source hooks: 10..11 mega-chains with ALL 80
//     RoCEv2 AllReduces executed in-chain (0 separate RoCE CCBs, 0 Attn->FFN chain exits).
//
// Every in-chain AllReduce runs on TPC engine 0 via `ge::ChainOpKind::kRoceInChainAr`:
//   1. Waits on the preceding sublayer's completion SOBs via `mon_tpc[0]` + QMAN FENCE(3).
//   2. Emits strictly ordered 2x32-bit QMAN MSG_LONG NIC UMR doorbells (`dw0` at +0, `dw1` at +4).
//   3. Arms `mon_tpc[0]` on SM1 `small_ring128` SOB `small_sob_id[bank]` and stalls on FENCE(3).
//   4. Resets `small_sob_id[bank] = 0` strictly after FENCE(3) unblocks.
//   5. Signals `kDdScTpcDoneSob` (Direct-RX) or `kDdScTpcArWaitSob` (in-chain `banz_roce_reduce_bf16`)
//      to wake all 24 TPC + 2 MME engines for the next sublayer inside the SAME `PreparedChain`.

#include "banz/hw_direct_scal.hpp"
#include "banz/roce_inchain_doorbell.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace banz::dsv41 {

// ============================================================================
// Constants & Dedicated Multi-Layer / Per-AR Sentinel Spaces
// ============================================================================

inline constexpr uint32_t kDdSingleChainMaxRows        = 6u;     // b <= 6 (<= 61,440 B <= 64 KiB small_ring128)
inline constexpr uint32_t kDdSingleChainMaxArsPerStep  = 80u;    // 40 layers x 2 ARs/layer
inline constexpr uint32_t kDdSingleChainSmallRingBanks = 128u;   // SMALL_RING128 depth (> 80 => 0 intra-step wraps)
inline constexpr uint32_t kDdSingleChainMaxDoorbells   = ::ge::RoceInChainArOpSpec::kMaxDoorbells;

// Dedicated TPC compute SOB slots strictly disjoint from:
//   - build_attn_chain_ops (TPC 0..7)
//   - build_paged_attn_chain_ops (TPC 0..9)
//   - build_ffn_stage_ops + build_ffn_ep4_pingpong_chain_ops (TPC 0..10)
inline constexpr int32_t  kDdScTpcArWaitSob = 13; // kRoceInChainAr -> in-chain banz_roce_reduce_bf16 (non-Direct-RX)
inline constexpr int32_t  kDdScTpcDoneSob   = 14; // AR complete -> wakes next sublayer (FFN or next layer Attn)
inline constexpr int32_t  kDdScTpcProdSob   = 15; // Sublayer terminal ops -> wakes kRoceInChainAr on TPC0

// Non-overlapping 64-bit sentinel address spaces (strictly above kEcbPerExpertSentinelBase 0xD578...):
//   - [0x0000D580_00000000 .. +64 * 16 MiB): per-layer WinKv VA on TPC ops (layer_id in 0..63)
//   - [0x0000D584_00000000 .. +64 * 16 MiB): per-layer CompKv VA on TPC ops (layer_id in 0..63)
//   - [0x0000D588_00000000 .. +128 * 16 MiB): per-AR Direct-RX 3-peer base VA (ar_slot in 0..127; 127 = cross-seg)
//   - [0x0000D590_00000000 .. +512 * 16 MiB): per-AR in-chain reduce slot VA ((ar_slot * 4 + rank) in 0..511)
inline constexpr uint64_t kScSentinelStrideBytes    = 0x0000000001000000ULL; // 16 MiB spacing
inline constexpr uint64_t kScSentinelMaxDeltaBytes  = 0x0000000000400000ULL; // 4 MiB addend window
inline constexpr uint64_t kScWinKvSentinelBase      = 0x0000D58000000000ULL;
inline constexpr uint64_t kScCompKvSentinelBase     = 0x0000D58400000000ULL;
inline constexpr uint64_t kScArPeersSentinelBase    = 0x0000D58800000000ULL;
inline constexpr uint64_t kScArReduceSentinelBase   = 0x0000D59000000000ULL;
inline constexpr uint32_t kScCrossSegIncomingArSlot = 127u;

inline constexpr uint64_t make_sc_win_kv_sentinel(uint32_t layer_id) noexcept {
    return kScWinKvSentinelBase + static_cast<uint64_t>(layer_id) * kScSentinelStrideBytes;
}

inline constexpr uint64_t make_sc_comp_kv_sentinel(uint32_t layer_id) noexcept {
    return kScCompKvSentinelBase + static_cast<uint64_t>(layer_id) * kScSentinelStrideBytes;
}

inline constexpr uint64_t make_sc_ar_peers_sentinel(uint32_t ar_slot) noexcept {
    return kScArPeersSentinelBase + static_cast<uint64_t>(ar_slot) * kScSentinelStrideBytes;
}

inline constexpr uint64_t make_sc_ar_reduce_sentinel(uint32_t ar_slot, uint32_t peer_rank) noexcept {
    const uint64_t idx = static_cast<uint64_t>(ar_slot) * 4ULL + static_cast<uint64_t>(peer_rank & 3u);
    return kScArReduceSentinelBase + idx * kScSentinelStrideBytes;
}

// ============================================================================
// Runtime Hardware & Callback Binding (Decoupled for Live Silicon & CPU Tests)
// ============================================================================

struct SingleChainArSlotPatch {
    uint32_t bank          = 0u;
    uint16_t rx_sob_id     = 0u;
    uint16_t wait_target   = 0u;
    uint64_t rx_sob_lbw64  = 0ULL;
    uint32_t num_doorbells = 0u;
    std::array<uint32_t, kDdSingleChainMaxDoorbells> dw0{};
    std::array<uint64_t, 4>                          rank_rx_va{};
    uint64_t peers_base_va = 0ULL;
};

struct DirectDecodeSingleChainArBinding {
    uint32_t rank                       = 0u;
    uint32_t world_size                 = 4u;
    uint32_t sm_dcore                   = 1u;
    uint32_t provisioned_links          = 0u;
    uint32_t single_link_bytes          = 65536u;
    bool     small_ring128_ready        = false;
    bool     tx_sync_cfg                = true;
    bool     has_rwq                    = false;
    uint32_t num_endpoints              = 0u;
    uint32_t min_fifo_usable_credits    = 0u; // If >0, auto-caps each mega-chain to <= min_fifo_usable_credits ARs
    std::array<uint64_t, kDdSingleChainMaxDoorbells> ep_db_fifo_lbw64{};
    std::array<uint32_t, kDdSingleChainMaxDoorbells> ep_db_dw1{};
    std::array<uint16_t, kDdSingleChainSmallRingBanks> small_sob_id{};
    std::array<uint64_t, kDdSingleChainSmallRingBanks> small_sob_lbw64{};
    uint64_t small_rx_peer_stride_bytes = 65536ULL;

    // Optional resident `banz_roce_reduce_bf16.o` for non-Direct-RX mode (direct_rx_ar == false).
    DirectDecodeKernelEntry bf16_reduce_kernel{};

    // Hook boundary profile that the pre-compiled mega-chains must match at step time.
    // Set all false for pure unbroken 1-chain (or `ceil(40/max_layers)`) decode;
    // set `has_engram=true, has_kv_sources=true` for full live serving with hooks.
    bool     has_engram          = false;
    bool     has_kv_sources      = false;
    bool     has_index_sources   = false;
    bool     has_target_taps     = false;
    uint32_t max_layers_per_chain = 40u;

    // Callback pre-staging SQ/RQ WQEs for `num_ars` in-chain ARs and returning dynamic patches.
    using PrepareBatchFn = std::function<bool(const uint64_t* src_vas,
                                              const uint64_t* dst_vas,
                                              uint32_t num_ars,
                                              size_t elems_bf16,
                                              bool direct_rx_mode,
                                              std::vector<SingleChainArSlotPatch>& out_patches,
                                              std::string* err)>;
    // Optional callback recording the submitted compute0 CG target for retired bank tracking.
    using CommitTargetFn = std::function<void(const std::vector<SingleChainArSlotPatch>& patches)>;
    // Optional callback notifying peer ranks immediately if a pre-launch or launch error occurs.
    using AbortCollectiveFn = std::function<void(const std::string& reason)>;

    PrepareBatchFn    prepare_batch_fn;
    CommitTargetFn    commit_target_fn;
    AbortCollectiveFn abort_collective_fn;

    bool valid(std::string* err = nullptr) const noexcept {
        if (!small_ring128_ready) {
            if (err != nullptr) *err = "single_chain_ar requires small_ring128_ready";
            return false;
        }
        if (world_size != 4u || rank >= 4u) {
            if (err != nullptr) *err = "single_chain_ar requires world_size == 4 and rank in [0..3]";
            return false;
        }
        if (provisioned_links == 0u || num_endpoints < 3u || num_endpoints > kDdSingleChainMaxDoorbells) {
            if (err != nullptr) *err = "single_chain_ar invalid provisioned_links or num_endpoints";
            return false;
        }
        if (!prepare_batch_fn) {
            if (err != nullptr) *err = "single_chain_ar missing prepare_batch_fn callback";
            return false;
        }
        for (uint32_t i = 0u; i < 3u; ++i) {
            if (ep_db_fifo_lbw64[i] == 0ULL || ep_db_dw1[i] == 0u) {
                if (err != nullptr) *err = "single_chain_ar missing endpoint LBW doorbell or dw1";
                return false;
            }
        }
        return true;
    }
};

// ============================================================================
// Multi-Layer / Per-AR Host-ECB Patch Table & Segment Plan Structures
// ============================================================================

enum class SingleChainPatchKind : uint8_t {
    kWinKv      = 0u, // Per-layer TPC window KV VA (`index = layer_id`)
    kCompKv     = 1u, // Per-layer TPC comp KV VA (`index = layer_id`)
    kArPeers    = 2u, // Per-AR Direct-RX 3-peer base VA (`index = ar_slot` or `kScCrossSegIncomingArSlot`)
    kArReduce   = 3u, // Per-AR in-chain banz_roce_reduce_bf16 slot VA (`index = ar_slot`, `sub = rank`)
};

struct SingleChainVaPatchSite {
    SingleChainPatchKind kind      = SingleChainPatchKind::kWinKv;
    uint32_t             offset_lo = kDirectDecodeInvalidOffset;
    uint32_t             offset_hi = kDirectDecodeInvalidOffset;
    int64_t              addend    = 0LL;
    uint16_t             index     = 0u; // layer_id or ar_slot
    uint8_t              sub       = 0u; // peer_rank [0..3] for kArReduce
};

// Logical sub-step inside a planned segment.
enum class SingleChainStepKind : uint8_t {
    kAttnFull    = 0u, // Unsplit attention for layer `layer_id`
    kAttnPre     = 1u, // Split paged attention pre-hook half for `layer_id`
    kAttnPost    = 2u, // Split paged attention post-hook half for `layer_id`
    kAttnAr      = 3u, // In-chain RoCE AR after attention of `layer_id`
    kFfnEp4Pp    = 4u, // EP4 Ping-Pong FFN for `layer_id`
    kFfnAr       = 5u, // In-chain RoCE AR after FFN of `layer_id`
    kPostScatter = 6u, // In-chain Direct-RX post-FFN scatter (before Engram / after L39)
};

struct SingleChainStepEntry {
    SingleChainStepKind kind     = SingleChainStepKind::kAttnFull;
    uint32_t            layer_id = 0u;
    uint32_t            ar_slot  = 0u; // Valid for kAttnAr / kFfnAr (segment-local 0..M-1)
};

// Hook event executed between consecutive mega-chain segments.
enum class SingleChainHookKind : uint8_t {
    kNone      = 0u,
    kEngram    = 1u, // Run `engram_layer_fn(layer_id)` before segment starts
    kKvSource  = 2u, // Run `kv_source_layer_fn(layer_id)` before segment starts
    kTargetTap = 3u, // Run `target_tap_fn(layer_id)` before segment starts
};

struct SingleChainHookEvent {
    SingleChainHookKind kind     = SingleChainHookKind::kNone;
    uint32_t            layer_id = 0u;
};

struct SingleChainCompiledSegment {
    std::vector<SingleChainHookEvent>              pre_hooks;       // Hooks run strictly before launching this segment
    std::vector<SingleChainStepEntry>              steps;           // Sublayers + ARs compiled into this mega-chain
    std::vector<uint64_t>                          ar_src_vas;      // [num_ars] producer HBM VA per in-chain AR
    std::vector<uint64_t>                          ar_dst_vas;      // [num_ars] destination HBM VA per in-chain AR
    std::vector<::ge::CompiledRoceInChainArBinding> ar_bindings;    // [num_ars] exact TPC image offsets for dw0/MON/RST
    std::vector<SingleChainVaPatchSite>            va_sites;        // Per-layer WinKv/CompKv + per-AR peer/reduce VAs
    PatchedHostEcbChain                            chain{};         // Staged PreparedChain (TPC Host-ECB, MME hbm_shared)
    uint32_t                                       attn_count       = 0u;
    uint32_t                                       ffn_count        = 0u;
    uint32_t                                       layers_completed = 0u;
    bool                                           direct_rx_mode   = false;
    bool                                           consumes_prev_ar = false; // First op reads previous segment's last AR
    bool                                           ends_with_scatter = false; // Applied post-FFN scatter at tail
    bool                                           mme_uses_baked_kv = false; // Non-paged MME baked lw.win_kv/comp_kv
};

struct SingleChainBucketPlan {
    uint32_t                                rows                 = 0u;
    bool                                    direct_rx_mode       = false;
    bool                                    has_engram           = false;
    bool                                    has_kv_sources       = false;
    bool                                    has_index_sources    = false;
    bool                                    has_target_taps      = false;
    bool                                    paged_attn_mode      = false;
    uint32_t                                max_layers_per_chain = 40u;
    uint32_t                                total_inchain_ars    = 0u;
    size_t                                  total_mme_hbm_bytes  = 0u;
    size_t                                  total_tpc_host_bytes = 0u;
    std::vector<SingleChainCompiledSegment> segments;
    DirectDecodeSingleChainArBinding::PrepareBatchFn    prepare_batch_fn;
    DirectDecodeSingleChainArBinding::CommitTargetFn    commit_target_fn;
    DirectDecodeSingleChainArBinding::AbortCollectiveFn abort_collective_fn;

    bool valid() const noexcept {
        return rows > 0u && rows <= kDdSingleChainMaxRows && !segments.empty() &&
               total_inchain_ars == kDdSingleChainMaxArsPerStep && static_cast<bool>(prepare_batch_fn);
    }
};

namespace detail_single_chain {

inline bool match_sc_va_sentinel(uint64_t va,
                                 SingleChainPatchKind& out_kind,
                                 uint16_t& out_index,
                                 uint8_t& out_sub,
                                 int64_t& out_addend) noexcept {
    auto try_band = [&](uint64_t base, uint32_t count, SingleChainPatchKind k, bool has_sub4) -> bool {
        if (va < base) return false;
        const uint64_t rel = va - base;
        const uint64_t idx = rel / kScSentinelStrideBytes;
        const uint64_t rem = rel % kScSentinelStrideBytes;
        if (idx >= count || rem > kScSentinelMaxDeltaBytes) return false;
        out_kind   = k;
        out_addend = static_cast<int64_t>(rem);
        if (has_sub4) {
            out_index = static_cast<uint16_t>(idx / 4ULL);
            out_sub   = static_cast<uint8_t>(idx & 3ULL);
        } else {
            out_index = static_cast<uint16_t>(idx);
            out_sub   = 0u;
        }
        return true;
    };
    if (try_band(kScWinKvSentinelBase, 64u, SingleChainPatchKind::kWinKv, false)) return true;
    if (try_band(kScCompKvSentinelBase, 64u, SingleChainPatchKind::kCompKv, false)) return true;
    if (try_band(kScArPeersSentinelBase, 128u, SingleChainPatchKind::kArPeers, false)) return true;
    if (try_band(kScArReduceSentinelBase, 512u, SingleChainPatchKind::kArReduce, true)) return true;
    return false;
}

inline bool scan_sc_qman_block(const uint8_t* img,
                               size_t img_size,
                               uint32_t block_off,
                               uint32_t block_bytes,
                               std::vector<SingleChainVaPatchSite>& out_sites,
                               std::string* err) {
    if (static_cast<size_t>(block_off) + static_cast<size_t>(block_bytes) > img_size) {
        if (err != nullptr) *err = "single_chain_ar: QMAN payload block out of bounds";
        return false;
    }
    const uint8_t* p = img + block_off;
    uint32_t pos = 0u;
    uint32_t pending_lo_off = kDirectDecodeInvalidOffset;
    uint32_t pending_lo_val = 0u;
    uint16_t pending_lo_reg = 0u;

    while (pos + 8u <= block_bytes) {
        uint32_t w0 = 0u, w1 = 0u;
        std::memcpy(&w0, p + pos, 4u);
        std::memcpy(&w1, p + pos + 4u, 4u);
        const uint8_t opcode = static_cast<uint8_t>((w1 >> 24u) & 0x1Fu);

        if (opcode == ::ge::kQmanWreg32) {
            const uint16_t reg_off = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            if (detail_ecb::is_tpc_tensor_lo_reg(reg_off)) {
                pending_lo_off = block_off + pos;
                pending_lo_val = w0;
                pending_lo_reg = reg_off;
            } else if (pending_lo_off != kDirectDecodeInvalidOffset &&
                       reg_off == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(w0) << 32u);
                SingleChainPatchKind k{};
                uint16_t idx = 0u;
                uint8_t  sub = 0u;
                int64_t  add = 0LL;
                if (match_sc_va_sentinel(va, k, idx, sub, add)) {
                    out_sites.push_back(SingleChainVaPatchSite{k, pending_lo_off, block_off + pos, add, idx, sub});
                }
                pending_lo_off = kDirectDecodeInvalidOffset;
            } else {
                pending_lo_off = kDirectDecodeInvalidOffset;
            }
            pos += 8u;
        } else if (opcode == ::ge::kQmanWregBulk) {
            const uint32_t size64    = w0 & 0xFFFFu;
            const uint16_t start_reg = static_cast<uint16_t>((w1 >> 8u) & 0xFFFFu);
            const uint32_t pkt_bytes = 8u + size64 * 8u;
            if (pos + pkt_bytes > block_bytes) {
                if (err != nullptr) *err = "single_chain_ar: WREG_BULK overflows QMAN payload block";
                return false;
            }
            const uint32_t data_abs = block_off + pos + 8u;
            const uint32_t n_dw     = size64 * 2u;
            // Handle split low(WREG32) + high(first DW of WREG_BULK) pattern used by DirectScalCard!
            if (pending_lo_off != kDirectDecodeInvalidOffset && n_dw >= 1u &&
                start_reg == static_cast<uint16_t>(pending_lo_reg + 4u)) {
                uint32_t hi = 0u;
                std::memcpy(&hi, img + data_abs, 4u);
                const uint64_t va = static_cast<uint64_t>(pending_lo_val) | (static_cast<uint64_t>(hi) << 32u);
                SingleChainPatchKind k{};
                uint16_t idx = 0u;
                uint8_t  sub = 0u;
                int64_t  add = 0LL;
                if (match_sc_va_sentinel(va, k, idx, sub, add)) {
                    out_sites.push_back(SingleChainVaPatchSite{k, pending_lo_off, data_abs, add, idx, sub});
                }
            }
            pending_lo_off = kDirectDecodeInvalidOffset;
            for (uint32_t d = 0u; d + 1u < n_dw; ++d) {
                const uint16_t reg = static_cast<uint16_t>(start_reg + d * 4u);
                if (!detail_ecb::is_tpc_tensor_lo_reg(reg)) continue;
                const uint32_t off = data_abs + d * 4u;
                uint32_t lo = 0u, hi = 0u;
                std::memcpy(&lo, img + off, 4u);
                std::memcpy(&hi, img + off + 4u, 4u);
                const uint64_t va = static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u);
                SingleChainPatchKind k{};
                uint16_t idx = 0u;
                uint8_t  sub = 0u;
                int64_t  add = 0LL;
                if (match_sc_va_sentinel(va, k, idx, sub, add)) {
                    out_sites.push_back(SingleChainVaPatchSite{k, off, off + 4u, add, idx, sub});
                }
            }
            pos += pkt_bytes;
        } else if (opcode == ::ge::kQmanMsgLong) {
            pending_lo_off = kDirectDecodeInvalidOffset;
            if (pos + 16u > block_bytes) break;
            pos += 16u;
        } else if (opcode == ::ge::kQmanMsgShort || opcode == ::ge::kQmanFence || opcode == ::ge::kQmanNop) {
            pending_lo_off = kDirectDecodeInvalidOffset;
            pos += 8u;
        } else {
            break;
        }
    }
    return true;
}

inline bool scan_sc_tpc_image_va_sites(const std::vector<uint8_t>& img,
                                       uint16_t stat_chunks,
                                       uint16_t eng_off_chunks,
                                       uint32_t num_engines,
                                       std::vector<SingleChainVaPatchSite>& out_sites,
                                       std::string* err = nullptr) {
    out_sites.clear();
    if (img.empty()) return true;
    const uint32_t stat_base = static_cast<uint32_t>(stat_chunks) * ::ge::kEcbChunkBytes;
    if (stat_base >= img.size()) {
        if (err != nullptr) *err = "single_chain_ar: Static ECB base exceeds image size";
        return false;
    }
    std::vector<std::pair<uint32_t, uint32_t>> seen_spans;
    const uint32_t n_lists = std::max(1u, num_engines);
    for (uint32_t e = 0u; e < n_lists; ++e) {
        const uint32_t list_off = stat_base + e * static_cast<uint32_t>(eng_off_chunks) * ::ge::kEcbChunkBytes;
        if (list_off + sizeof(::ge::EngCmdListSize) > img.size()) continue;
        ::ge::EngCmdListSize hdr{};
        std::memcpy(&hdr, img.data() + list_off, sizeof(hdr));
        if (hdr.cmd_type != ::ge::kEcbListSize || hdr.list_size < 4u ||
            static_cast<size_t>(list_off) + hdr.list_size > img.size()) {
            if (err != nullptr) *err = "single_chain_ar: malformed EngCmdListSize in TPC Static ECB";
            return false;
        }
        uint32_t p = list_off + 4u;
        const uint32_t end = list_off + hdr.list_size;
        while (p + 4u <= end) {
            uint32_t dw = 0u;
            std::memcpy(&dw, img.data() + p, 4u);
            const uint32_t cmd_type = dw & 0xFu;
            if (cmd_type == ::ge::kEcbStaticDescV2) {
                if (p + sizeof(::ge::EngCmdStaticDescV2) > end) break;
                ::ge::EngCmdStaticDescV2 sd{};
                std::memcpy(&sd, img.data() + p, sizeof(sd));
                p += sizeof(::ge::EngCmdStaticDescV2);
                const std::pair<uint32_t, uint32_t> span{sd.addr_offset, static_cast<uint32_t>(sd.size)};
                if (sd.size >= 8u &&
                    std::find(seen_spans.begin(), seen_spans.end(), span) == seen_spans.end()) {
                    seen_spans.push_back(span);
                    if (!scan_sc_qman_block(img.data(), img.size(), sd.addr_offset, sd.size, out_sites, err)) {
                        return false;
                    }
                }
            } else if (cmd_type == ::ge::kEcbNop) {
                ::ge::EngCmdNop np{};
                std::memcpy(&np, img.data() + p, sizeof(np));
                p += 4u + np.padding * 4u;
            } else {
                p += 4u;
            }
        }
    }
    return true;
}

// Rewrites single-layer sentinels inside a sublayer's `ChainOpSpec`s into multi-layer / per-AR
// sentinels (or concrete addresses for immutable MME ops) before appending to a mega-chain.
inline void rewrite_sublayer_sentinels(std::vector<::ge::ChainOpSpec>& sub_ops,
                                       uint32_t layer_id,
                                       uint32_t rank,
                                       const DirectDecodeLayerWeights& lw,
                                       uint64_t attn_tx_va,
                                       bool bake_mme_kv,
                                       bool has_incoming_direct_rx,
                                       uint32_t incoming_ar_slot,
                                       uint64_t incoming_self_va) noexcept {
    const uint64_t s_win   = make_ecb_sentinel_va(EcbPatchTag::kWinKvAddr);
    const uint64_t s_comp  = make_ecb_sentinel_va(EcbPatchTag::kCompKvAddr);
    const uint64_t s_fin   = make_ecb_sentinel_va(EcbPatchTag::kFinDstAddr);
    const uint64_t s_sub   = make_ecb_sentinel_va(EcbPatchTag::kDirectRxSubAddr);
    const uint64_t s_peers = make_ecb_sentinel_va(EcbPatchTag::kDirectRxPeersAddr);

    auto replace_va = [&](uint64_t& va, bool is_mme) noexcept {
        if (va == s_win) {
            va = is_mme ? (bake_mme_kv ? lw.win_kv_base_va : make_sc_win_kv_sentinel(layer_id))
                        : make_sc_win_kv_sentinel(layer_id);
        } else if (va == s_comp) {
            va = is_mme ? (bake_mme_kv ? lw.comp_kv_base_va : make_sc_comp_kv_sentinel(layer_id))
                        : make_sc_comp_kv_sentinel(layer_id);
        } else if (va == s_fin) {
            va = attn_tx_va;
        } else if (va == s_sub) {
            va = incoming_self_va;
        } else if (va == s_peers) {
            va = has_incoming_direct_rx ? make_sc_ar_peers_sentinel(incoming_ar_slot) : incoming_self_va;
        }
    };

    for (auto& op : sub_ops) {
        if (op.kind == ::ge::ChainOpKind::kNormal && op.engine_group == ::ge::kScalGroupTpc) {
            for (auto& t : op.tpc.tensors) {
                uint64_t va = static_cast<uint64_t>(t.base_addr_low) | (static_cast<uint64_t>(t.base_addr_high) << 32u);
                replace_va(va, /*is_mme=*/false);
                t.base_addr_low  = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
                t.base_addr_high = static_cast<uint32_t>(va >> 32u);
            }
            for (auto& srf : op.tpc.srfs) {
                if ((srf & 0xFFFF0000u) == kEcbDirectRxFlagsSentinelPrefix) {
                    const uint32_t base_flags = srf & 0x3Fu;
                    if (has_incoming_direct_rx) {
                        srf = base_flags | kHcfFlagDirectRx3p | ((rank & 3u) << kHcfFlagLocalRankShift);
                    } else {
                        srf = base_flags;
                    }
                }
            }
        } else if (op.kind == ::ge::ChainOpKind::kNormal && op.engine_group == ::ge::kScalGroupMme) {
            replace_va(op.mme_addr_a, /*is_mme=*/true);
            replace_va(op.mme_addr_b, /*is_mme=*/true);
            replace_va(op.mme_addr_c, /*is_mme=*/true);
            replace_va(op.mme_addr_cout1, /*is_mme=*/true);
        }
    }
}

// Stitches `sub_ops` into `dst_ops` inside a multi-sublayer mega-chain:
//   - If `wait_prior_ar` is true, every entry op in `sub_ops` with `wait_sob_mask == 0` waits on `kDdScTpcDoneSob`.
//   - If `signal_for_ar` is true, every non-signaling terminal op in `sub_ops` signals `kDdScTpcProdSob` (TPC)
//     and we return the exact union SOB mask of all terminal outputs that `kRoceInChainAr` must wait on.
inline uint32_t stitch_sublayer_into_mega_chain(std::vector<::ge::ChainOpSpec>& dst_ops,
                                                std::vector<::ge::ChainOpSpec>& sub_ops,
                                                bool wait_prior_ar,
                                                bool signal_for_ar) noexcept {
    const uint32_t done_bit = 1u << static_cast<uint32_t>(kDdScTpcDoneSob);
    const uint32_t prod_bit = 1u << static_cast<uint32_t>(kDdScTpcProdSob);
    uint32_t produced_mask  = 0u;
    uint32_t consumed_mask  = 0u;

    for (auto& op : sub_ops) {
        op.flags |= ::ge::kChainOpExplicitSobSlots;
        if (wait_prior_ar && op.wait_sob_mask == 0u) {
            op.wait_sob_mask |= done_bit;
        }
        consumed_mask |= op.wait_sob_mask;
        if (signal_for_ar && !op.signal_after) {
            if (op.engine_group == ::ge::kScalGroupTpc) {
                op.signal_after    = true;
                op.signal_sob_slot = static_cast<uint8_t>(kDdScTpcProdSob);
            }
        }
        if (op.signal_after) {
            const uint32_t bit = (op.engine_group == ::ge::kScalGroupMme)
                                     ? (1u << (16u + static_cast<uint32_t>(op.signal_sob_slot)))
                                     : (1u << static_cast<uint32_t>(op.signal_sob_slot));
            produced_mask |= bit;
        }
        dst_ops.push_back(std::move(op));
    }

    // Any SOB signaled inside this sublayer that was NOT consumed by a later op in the same sublayer
    // (plus `kDdScTpcProdSob`) is a terminal side-effect (e.g. `mhc_sinkhorn_f32` `kT4_Sink`/`kT8_Sink`
    // or final `dq_pcie_send`/`mme_reduce_f8` `kDdScTpcProdSob`). Wait on all of them before AR!
    const uint32_t unconsumed = produced_mask & ~consumed_mask;
    return (unconsumed != 0u) ? (unconsumed | (produced_mask & prod_bit)) : (produced_mask & prod_bit);
}

// Appends one `ChainOpKind::kRoceInChainAr` op (+ optional in-chain `banz_roce_reduce_bf16` TPC op
// when `direct_rx_mode == false`) to `dst_ops`.
inline bool append_inchain_ar_op(std::vector<::ge::ChainOpSpec>& dst_ops,
                                 std::vector<::ge::RoceInChainArOpSpec>& spec_storage,
                                 const DirectDecodeSingleChainArBinding& bind,
                                 uint32_t ar_slot,
                                 uint32_t ar_elems_bf16,
                                 uint64_t src_va,
                                 uint64_t dst_va,
                                 uint32_t prod_wait_mask,
                                 bool direct_rx_mode,
                                 uint32_t num_tpc,
                                 std::string* err) {
    const uint64_t wire_bytes64 = static_cast<uint64_t>(ar_elems_bf16) * sizeof(uint16_t);
    if (wire_bytes64 == 0ULL || wire_bytes64 > 65536ULL) {
        if (err != nullptr) *err = "single_chain_ar: BF16 AR payload exceeds 64 KiB small_ring128 ceiling";
        return false;
    }
    const uint32_t active_links = banz::inchain_roce::select_adaptive_links_per_peer(
        static_cast<uint32_t>(wire_bytes64), bind.provisioned_links, bind.single_link_bytes);
    const uint32_t n_eps = (bind.world_size - 1u) * active_links;
    if (n_eps == 0u || n_eps > bind.num_endpoints || n_eps > kDdSingleChainMaxDoorbells) {
        if (err != nullptr) *err = "single_chain_ar: active endpoint count exceeds binding";
        return false;
    }

    bool eff_tx_sync = false;
    if (!direct_rx_mode) {
        if (!banz::inchain_roce::resolve_ksob_effective_tx_sync(
                bind.tx_sync_cfg, bind.has_rwq, src_va, dst_va, wire_bytes64, eff_tx_sync, err)) {
            return false;
        }
        if (!bind.bf16_reduce_kernel.valid()) {
            if (err != nullptr) *err = "single_chain_ar: non-Direct-RX mode requires bf16_reduce_kernel";
            return false;
        }
    }

    const uint32_t init_bank = ar_slot % kDdSingleChainSmallRingBanks;
    ::ge::RoceInChainArOpSpec rs{};
    rs.ar_index      = ar_slot;
    rs.num_doorbells = n_eps;
    rs.sm_dcore      = bind.sm_dcore;
    rs.rx_sob_id     = bind.small_sob_id[init_bank];
    rs.wait_target   = static_cast<uint16_t>((!direct_rx_mode && eff_tx_sync) ? (2u * n_eps) : n_eps);
    rs.dw0_sentinel  = ::ge::RoceInChainArOpSpec::kDefaultDw0Sentinel;
    for (uint32_t di = 0u; di < n_eps; ++di) {
        rs.db_fifo_lbw64[di] = bind.ep_db_fifo_lbw64[di];
        rs.db_dw1[di]        = bind.ep_db_dw1[di];
    }
    spec_storage.push_back(rs);

    ::ge::ChainOpSpec ar_op{};
    ar_op.engine_group    = ::ge::kScalGroupTpc;
    ar_op.kind            = ::ge::ChainOpKind::kRoceInChainAr;
    ar_op.wait_before     = ::ge::ChainBarrierMode::kNone;
    ar_op.flags           = ::ge::kChainOpExplicitSobSlots;
    ar_op.wait_sob_mask   = prod_wait_mask;
    ar_op.signal_after    = true;
    ar_op.signal_sob_slot = static_cast<uint8_t>(direct_rx_mode ? kDdScTpcDoneSob : kDdScTpcArWaitSob);
    ar_op.roce_inchain_ar = &spec_storage.back();
    dst_ops.push_back(ar_op);

    if (!direct_rx_mode) {
        // Canonical rank-order `(((r0 + r1) + r2) + r3)` FP32 RNE BF16 reduction right inside the same chain!
        banz::DeterministicReduceDesc desc{};
        desc.world_size = bind.world_size;
        desc.local_rank = bind.rank;
        desc.numel      = ar_elems_bf16;
        desc.elem_bytes = sizeof(uint16_t);
        desc.dst_hbm_va = dst_va;
        desc.algorithm  = banz::DeterministicArAlgorithm::DirectFullMesh;
        for (uint32_t r = 0u; r < bind.world_size; ++r) {
            desc.slot_hbm_vas[r] = (r == bind.rank) ? src_va : make_sc_ar_reduce_sentinel(ar_slot, r);
        }
        ::ge::TpcLaunchParams tp{};
        if (!banz::build_roce_reduce_tpc_params(banz::RoceReduceKernelKind::BanzRoceReduceBf16,
                                                bind.bf16_reduce_kernel.hbm_va,
                                                bind.bf16_reduce_kernel.code_hash,
                                                desc, tp, 0ULL, num_tpc, err)) {
            return false;
        }
        tp.small_vlm = bind.bf16_reduce_kernel.small_vlm;

        ::ge::ChainOpSpec red_op{};
        red_op.engine_group    = ::ge::kScalGroupTpc;
        red_op.kind            = ::ge::ChainOpKind::kNormal;
        red_op.wait_before     = ::ge::ChainBarrierMode::kNone;
        red_op.flags           = ::ge::kChainOpExplicitSobSlots;
        red_op.wait_sob_mask   = 1u << static_cast<uint32_t>(kDdScTpcArWaitSob);
        red_op.signal_after    = true;
        red_op.signal_sob_slot = static_cast<uint8_t>(kDdScTpcDoneSob);
        red_op.tpc             = std::move(tp);
        dst_ops.push_back(std::move(red_op));
    }
    return true;
}

// Plans the minimal list of unbroken mega-chain segments across `0..num_layers-1` given the active
// hook boundaries and `max_layers_per_chain`.
struct PlannedSegmentSpec {
    std::vector<SingleChainHookEvent> pre_hooks;
    std::vector<SingleChainStepEntry> steps;
    bool                              consumes_prev_ar  = false;
    bool                              ends_with_scatter = false;
};

inline std::vector<PlannedSegmentSpec> plan_single_chain_segments(
    uint32_t num_layers,
    bool has_engram,
    bool has_kv_sources,
    bool has_index_sources,
    bool has_target_taps,
    bool paged_attn_mode,
    const std::vector<bool>& split_for_idx_mask,
    bool direct_rx_mode,
    uint32_t max_layers_per_chain) {
    const uint32_t layer_cap = std::max(1u, std::min(num_layers, max_layers_per_chain));
    std::vector<PlannedSegmentSpec> segs;
    PlannedSegmentSpec cur{};
    uint32_t cur_layers = 0u;
    uint32_t cur_ar     = 0u;
    bool     prev_seg_left_deferred_ffn = false;

    auto flush_seg = [&]() {
        if (cur.steps.empty()) return;
        segs.push_back(std::move(cur));
        cur        = PlannedSegmentSpec{};
        cur_layers = 0u;
        cur_ar     = 0u;
    };

    for (uint32_t li = 0u; li < num_layers; ++li) {
        const bool is_engram = has_engram && DirectDecodeTopology::is_engram_layer(li);
        if (is_engram) {
            flush_seg();
            prev_seg_left_deferred_ffn = false; // Prior segment ran post-FFN scatter before Engram
            cur.pre_hooks.push_back(SingleChainHookEvent{SingleChainHookKind::kEngram, li});
        } else if (cur_layers >= layer_cap && !cur.steps.empty()) {
            flush_seg();
            if (prev_seg_left_deferred_ffn) {
                cur.consumes_prev_ar = true;
            }
        }

        const bool is_split = paged_attn_mode && (li < split_for_idx_mask.size()) && split_for_idx_mask[li];
        const bool want_kv_hook =
            has_kv_sources && (is_split || DirectDecodeTopology::is_kv_source(li) ||
                               (has_index_sources && DirectDecodeTopology::is_index_source(li)));

        if (is_split) {
            cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kAttnPre, li, 0u});
            flush_seg();
            prev_seg_left_deferred_ffn = false;
            if (want_kv_hook) {
                cur.pre_hooks.push_back(SingleChainHookEvent{SingleChainHookKind::kKvSource, li});
            }
            cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kAttnPost, li, 0u});
        } else {
            cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kAttnFull, li, 0u});
            if (want_kv_hook) {
                flush_seg();
                prev_seg_left_deferred_ffn = false;
                cur.pre_hooks.push_back(SingleChainHookEvent{SingleChainHookKind::kKvSource, li});
            }
        }

        // Attention AllReduce — always in-chain inside the current segment!
        cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kAttnAr, li, cur_ar++});

        // Optional MTP target hidden-state tap (L37..L39) between Attn AR and FFN.
        if (has_target_taps && DirectDecodeTopology::is_target_tap_layer(li)) {
            flush_seg();
            cur.consumes_prev_ar = direct_rx_mode;
            cur.pre_hooks.push_back(SingleChainHookEvent{SingleChainHookKind::kTargetTap, li});
        }

        // FFN EP4 Ping-Pong + FFN AllReduce — always in-chain inside the current segment!
        cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kFfnEp4Pp, li, 0u});
        cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kFfnAr, li, cur_ar++});

        const bool next_is_engram = has_engram && (li + 1u < num_layers) &&
                                    DirectDecodeTopology::is_engram_layer(li + 1u);
        const bool is_last_layer  = (li + 1u == num_layers);
        if (direct_rx_mode && (next_is_engram || is_last_layer)) {
            cur.steps.push_back(SingleChainStepEntry{SingleChainStepKind::kPostScatter, li, 0u});
            cur.ends_with_scatter      = true;
            prev_seg_left_deferred_ffn = false;
        } else {
            prev_seg_left_deferred_ffn = direct_rx_mode;
        }
        ++cur_layers;
    }
    flush_seg();
    return segs;
}

// Applies all per-step Host-ECB patches to one compiled mega-chain segment in O(1) CPU time:
//   - Per-AR NIC doorbell `dw0` (`wqe_pi`), `MON_ARM(rx_sob_id[bank], wait_target)`, `SOB_RESET(rx_sob_lbw64[bank])`
//   - Per-AR Direct-RX 3-peer VA or in-chain `banz_roce_reduce_bf16` peer slot VAs
//   - Per-layer TPC `win_kv` / `comp_kv` VAs
inline bool patch_single_chain_segment(SingleChainCompiledSegment& seg,
                                       const std::vector<DirectDecodeLayerWeights>& layers,
                                       const DirectDecodeStepRequest& req,
                                       const std::vector<SingleChainArSlotPatch>& ar_patches,
                                       const SingleChainArSlotPatch* incoming_prev_ar,
                                       std::string* err = nullptr) noexcept {
    uint8_t* tpc_ptr = seg.chain.tpc_mutable_ptr();
    if (tpc_ptr == nullptr) {
        if (err != nullptr) *err = "single_chain_ar: mega-chain TPC image is not CPU-writable Host-ECB";
        return false;
    }
    const size_t tpc_bytes = seg.chain.prepared.tpc_image_bytes;
    if (ar_patches.size() != seg.ar_bindings.size()) {
        if (err != nullptr) *err = "single_chain_ar: patch count mismatch vs compiled AR bindings";
        return false;
    }
    if (seg.consumes_prev_ar && incoming_prev_ar == nullptr) {
        if (err != nullptr) *err = "single_chain_ar: missing cross-segment incoming AR patch";
        return false;
    }

    // 1. Patch every in-chain `kRoceInChainAr` op (`dw0`, `MON_ARM`, `SOB_RESET`).
    for (size_t ai = 0u; ai < seg.ar_bindings.size(); ++ai) {
        const auto& b = seg.ar_bindings[ai];
        const auto& p = ar_patches[ai];
        if (p.num_doorbells != b.num_doorbells || p.wait_target != b.wait_target ||
            p.rx_sob_lbw64 == 0ULL) {
            if (err != nullptr) *err = "single_chain_ar: AR binding geometry/wait_target mismatch";
            return false;
        }
        for (uint32_t di = 0u; di < b.num_doorbells; ++di) {
            const uint32_t off = b.dw0_value_offsets[di];
            if (static_cast<size_t>(off) + sizeof(uint32_t) > tpc_bytes) {
                if (err != nullptr) *err = "single_chain_ar: dw0 patch offset out of bounds";
                return false;
            }
            std::memcpy(tpc_ptr + off, &p.dw0[di], sizeof(uint32_t));
        }
        const uint32_t arm_val = ::ge::make_g2_mon_arm(p.rx_sob_id, p.wait_target, /*equal=*/false);
        if (static_cast<size_t>(b.mon_arm_value_offset) + sizeof(uint32_t) > tpc_bytes ||
            static_cast<size_t>(b.sob_reset_addr_offset) + sizeof(uint64_t) > tpc_bytes) {
            if (err != nullptr) *err = "single_chain_ar: MON_ARM or SOB_RESET patch offset out of bounds";
            return false;
        }
        std::memcpy(tpc_ptr + b.mon_arm_value_offset, &arm_val, sizeof(uint32_t));
        std::memcpy(tpc_ptr + b.sob_reset_addr_offset, &p.rx_sob_lbw64, sizeof(uint64_t));
    }

    // 2. Patch per-layer KV VAs and per-AR Direct-RX / reduce peer VAs.
    for (const SingleChainVaPatchSite& s : seg.va_sites) {
        uint64_t base_va = 0ULL;
        switch (s.kind) {
            case SingleChainPatchKind::kWinKv: {
                const uint32_t li = s.index;
                if (li >= layers.size()) return false;
                base_va = (li < req.layer_win_kv_va.size() && req.layer_win_kv_va[li] != 0ULL)
                              ? req.layer_win_kv_va[li]
                              : layers[li].win_kv_base_va;
                break;
            }
            case SingleChainPatchKind::kCompKv: {
                const uint32_t li = s.index;
                if (li >= layers.size()) return false;
                base_va = (li < req.layer_comp_kv_va.size() && req.layer_comp_kv_va[li] != 0ULL)
                              ? req.layer_comp_kv_va[li]
                              : layers[li].comp_kv_base_va;
                break;
            }
            case SingleChainPatchKind::kArPeers: {
                const SingleChainArSlotPatch* pp =
                    (s.index == kScCrossSegIncomingArSlot)
                        ? incoming_prev_ar
                        : ((s.index < ar_patches.size()) ? &ar_patches[s.index] : nullptr);
                if (pp == nullptr || pp->peers_base_va == 0ULL) {
                    if (err != nullptr) *err = "single_chain_ar: missing Direct-RX peers_base_va";
                    return false;
                }
                base_va = pp->peers_base_va;
                break;
            }
            case SingleChainPatchKind::kArReduce: {
                if (s.index >= ar_patches.size() || s.sub >= 4u) return false;
                base_va = ar_patches[s.index].rank_rx_va[s.sub];
                if (base_va == 0ULL) {
                    if (err != nullptr) *err = "single_chain_ar: missing in-chain reduce peer VA";
                    return false;
                }
                break;
            }
        }
        const uint64_t va = static_cast<uint64_t>(static_cast<int64_t>(base_va) + s.addend);
        const uint32_t lo = static_cast<uint32_t>(va & 0xFFFFFFFFULL);
        const uint32_t hi = static_cast<uint32_t>(va >> 32u);
        if (static_cast<size_t>(s.offset_lo) + 4u > tpc_bytes ||
            static_cast<size_t>(s.offset_hi) + 4u > tpc_bytes) {
            if (err != nullptr) *err = "single_chain_ar: VA patch offset out of bounds";
            return false;
        }
        std::memcpy(tpc_ptr + s.offset_lo, &lo, 4u);
        std::memcpy(tpc_ptr + s.offset_hi, &hi, 4u);
    }

#if defined(__GNUC__) || defined(__clang__)
    __atomic_thread_fence(__ATOMIC_RELEASE);
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
    return true;
}

} // namespace detail_single_chain

} // namespace banz::dsv41
