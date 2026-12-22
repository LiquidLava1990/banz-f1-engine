// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "banz/hw_direct_scal.hpp"
#include "banz/mme_cache.hpp"
#include "banz/scal_packets.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace ge {

// Reusable builder for device-generated HBM MME QMAN stage templates dispatched via
// `ChainOpKind::kDynHbmQmanMme` (`EngCmdStaticDescV2` with `addr_index = 1`, `recipe_base[1]`).
//
// Layout emitted into device HBM:
//   [optional PACKET_FENCE(id=3, target=1, dec=1)]  (8 B)
//   [WREG_BULK static MME descriptor 0xB008, 91 QW] (736 B; signalEn0 cleared)
//   [>= 256 B PACKET_NOP prefetch guard pad]        (padded to 64 B slot alignment)
//   [N x 64 B PACKET_NOP patchable slots]           (TPC patches active slots in HBM only)
//   [optional PACKET_MSG_LONG(eb=1, mb=1)]          (16 B)
//   [FINISH: PACKET_NOP(eb, mb=1, swtc)]            (8 B)
//
// The 256+ B NOP pad plus 736 B static WREG_BULK separates QMAN's fetch FIFO from the patchable
// slots so TPC writes in device HBM are never prefetched before synchronization releases.

inline constexpr uint32_t kDynHbmQmanSlotBytes        = 64u;
inline constexpr uint32_t kDynHbmQmanPrefetchPadBytes = 256u;
inline constexpr uint8_t  kDynHbmQmanFenceId          = 3u;

struct DynHbmQmanStageConfig {
    const MmeDescriptorTemplate* mme_tmpl            = nullptr; // Required: single-activation MME template
    uint32_t                     engine_id           = 0u;      // MME logical engine index (0 or 1)
    uint32_t                     num_patch_slots     = 0u;      // Number of 64B PACKET_NOP slots (> 0)
    uint64_t                     default_addr_a      = kG2HbmVaSpaceStart; // Fallback HBM VA for static init
    uint64_t                     default_addr_b      = kG2HbmVaSpaceStart;
    uint64_t                     default_addr_c      = kG2HbmVaSpaceStart;
    uint64_t                     default_addr_cout1  = 0ULL;
    bool                         include_entry_fence = true;    // Emit PACKET_FENCE(id=3, target=1, dec=1) at offset 0
    uint64_t                     msg_long_addr       = 0ULL;    // Optional trailing PACKET_MSG_LONG target (0 = omit)
    uint32_t                     msg_long_value      = 0u;      // Payload value for trailing PACKET_MSG_LONG
    bool                         finish_eng_barrier    = true;    // Trailing FINISH NOP eng_barrier bit
    bool                         finish_swtc           = false;   // Trailing FINISH NOP swtc bit (false inside PreparedChain)
    bool                         omit_static_wreg_bulk = false;   // Skip redundant 736B static WREG_BULK on identical-desc follow-on stages
};

struct DynHbmQmanStageTemplate {
    std::vector<uint8_t>  bytes;
    uint32_t              entry_fence_offset = std::numeric_limits<uint32_t>::max();
    uint32_t              wreg_bulk_offset   = std::numeric_limits<uint32_t>::max();
    uint32_t              pad_offset         = std::numeric_limits<uint32_t>::max();
    uint32_t              pad_bytes          = 0u;
    uint32_t              slots_base_offset  = std::numeric_limits<uint32_t>::max();
    uint32_t              slot_stride_bytes  = kDynHbmQmanSlotBytes;
    std::vector<uint32_t> slot_offsets;
    uint32_t              msg_long_offset    = std::numeric_limits<uint32_t>::max();
    uint32_t              finish_offset      = std::numeric_limits<uint32_t>::max();
    int64_t               eff_delta_a        = 0;
    int64_t               eff_delta_b        = 0;
    int64_t               eff_delta_c        = 0;
    int64_t               eff_delta_cout1    = 0;

    uint32_t size_bytes() const noexcept { return static_cast<uint32_t>(bytes.size()); }
    bool valid() const noexcept {
        return !bytes.empty() &&
               bytes.size() <= kDynHbmQmanMaxStageBytes &&
               (bytes.size() & 7u) == 0u &&
               !slot_offsets.empty() &&
               finish_offset != std::numeric_limits<uint32_t>::max();
    }
};

inline bool build_dyn_hbm_qman_stage_template(const DynHbmQmanStageConfig& cfg,
                                              DynHbmQmanStageTemplate& out,
                                              std::string* err_msg = nullptr) {
    out = DynHbmQmanStageTemplate{};
    if (cfg.mme_tmpl == nullptr) {
        if (err_msg) *err_msg = "build_dyn_hbm_qman_stage_template: null mme_tmpl";
        return false;
    }
    if (cfg.engine_id >= 2u) {
        if (err_msg) *err_msg = "build_dyn_hbm_qman_stage_template: engine_id must be 0 or 1";
        return false;
    }
    if (cfg.num_patch_slots == 0u) {
        if (err_msg) *err_msg = "build_dyn_hbm_qman_stage_template: num_patch_slots must be > 0";
        return false;
    }

    MmeEngineDesc fallback{};
    const MmeEngineDesc* ed = nullptr;
    if (!cfg.mme_tmpl->descs.empty()) {
        uint32_t found = 0u;
        for (const auto& d : cfg.mme_tmpl->descs) {
            if (d.engine_id == cfg.engine_id) {
                ed = &d;
                ++found;
            }
        }
        if (found != 1u || ed == nullptr) {
            if (err_msg) {
                *err_msg = "build_dyn_hbm_qman_stage_template: requires acts==1 for engine " +
                           std::to_string(cfg.engine_id) + " (found " + std::to_string(found) + ")";
            }
            return false;
        }
    } else {
        fallback.dwords = cfg.mme_tmpl->dwords;
        ed = &fallback;
    }

    MmeDescriptorTemplate tmp = *cfg.mme_tmpl;
    tmp.dwords = ed->dwords;
    std::array<uint32_t, kGaudi2MmeDescDwords> patched{};
    if (!tmp.patch_into(cfg.default_addr_a, cfg.default_addr_b, cfg.default_addr_c,
                        /*sob_addr=*/0u, patched, cfg.default_addr_cout1,
                        ed->delta_a, ed->delta_b, ed->delta_c, ed->delta_cout1)) {
        if (err_msg) *err_msg = "build_dyn_hbm_qman_stage_template: MME descriptor patch_into failed";
        return false;
    }
    patched[166] = 0u;                                 // Non-RMW default in static header
    patched[80] &= ~(0x40u | 0x4000u | 0x20000u);      // Disable MME HW auto-signal bits

    out.eff_delta_a     = cfg.mme_tmpl->delta_a + ed->delta_a;
    out.eff_delta_b     = cfg.mme_tmpl->delta_b + ed->delta_b;
    out.eff_delta_c     = cfg.mme_tmpl->delta_c + ed->delta_c;
    out.eff_delta_cout1 = cfg.mme_tmpl->delta_cout1 + ed->delta_cout1;

    // 1. Optional entry PACKET_FENCE(id=3, target=1, dec=1).
    if (cfg.include_entry_fence) {
        out.entry_fence_offset = static_cast<uint32_t>(out.bytes.size());
        append_qman_fence(out.bytes, kDynHbmQmanFenceId, /*target_val=*/1u, /*dec_val=*/1u,
                          /*eng_barrier=*/false, /*msg_barrier=*/true, /*swtc=*/false);
    }

    // 2. Static MME descriptor WREG_BULK (0xB008, 91 QW = 736 B), omitted on identical-descriptor
    //    follow-on stages when `omit_static_wreg_bulk == true` (MME registers retain stage 0's config).
    if (!cfg.omit_static_wreg_bulk) {
        out.wreg_bulk_offset = static_cast<uint32_t>(out.bytes.size());
        append_qman_wreg_bulk(out.bytes, kRegMmeBaseAddrCout1Lo, patched.data(), 91u, /*swtc=*/false);
    }

    // 3. >= 256 B QMAN NOP prefetch guard pad, rounded up so slot 0 starts on a 64 B boundary.
    out.pad_offset = static_cast<uint32_t>(out.bytes.size());
    const size_t min_slots_base = out.bytes.size() + kDynHbmQmanPrefetchPadBytes;
    const size_t aligned_slots_base =
        (min_slots_base + (kDynHbmQmanSlotBytes - 1u)) & ~static_cast<size_t>(kDynHbmQmanSlotBytes - 1u);
    const size_t pad_len = aligned_slots_base - out.bytes.size();
    const size_t pad_nops = pad_len / sizeof(QmanPacketNop);
    for (size_t i = 0u; i < pad_nops; ++i) {
        append_qman_nop(out.bytes, /*eng_barrier=*/false, /*msg_barrier=*/false, /*swtc=*/false);
    }
    out.pad_bytes = static_cast<uint32_t>(pad_len);

    // Pre-check hardware EngCmdStaticDescV2::size limit (< 8192 B) before allocating slots.
    const size_t slots_total_bytes = static_cast<size_t>(cfg.num_patch_slots) * kDynHbmQmanSlotBytes;
    const size_t tail_bytes = (cfg.msg_long_addr != 0ULL ? sizeof(QmanPacketMsgLong) : 0u) +
                              sizeof(QmanPacketNop);
    const size_t final_bytes = out.bytes.size() + slots_total_bytes + tail_bytes;
    if (final_bytes > kDynHbmQmanMaxStageBytes) {
        if (err_msg) {
            *err_msg = "build_dyn_hbm_qman_stage_template: stage size " + std::to_string(final_bytes) +
                       " B exceeds hardware limit " + std::to_string(kDynHbmQmanMaxStageBytes) + " B (< 8192)";
        }
        out = DynHbmQmanStageTemplate{};
        return false;
    }

    // 4. N x 64 B PACKET_NOP patchable slots with exact offset recording for TPC patching.
    out.slots_base_offset = static_cast<uint32_t>(out.bytes.size());
    out.slot_offsets.reserve(cfg.num_patch_slots);
    constexpr size_t kNopsPerSlot = kDynHbmQmanSlotBytes / sizeof(QmanPacketNop);
    for (uint32_t s = 0u; s < cfg.num_patch_slots; ++s) {
        out.slot_offsets.push_back(static_cast<uint32_t>(out.bytes.size()));
        for (size_t k = 0u; k < kNopsPerSlot; ++k) {
            append_qman_nop(out.bytes, /*eng_barrier=*/false, /*msg_barrier=*/false, /*swtc=*/false);
        }
    }

    // 5. Optional trailing PACKET_MSG_LONG (e.g. SOB increment or device sync write).
    if (cfg.msg_long_addr != 0ULL) {
        out.msg_long_offset = static_cast<uint32_t>(out.bytes.size());
        append_qman_msg_long(out.bytes, cfg.msg_long_addr, cfg.msg_long_value,
                             /*eng_barrier=*/true, /*msg_barrier=*/true, /*swtc=*/false);
    }

    // 6. FINISH packet (trailing barrier NOP; swtc=false when embedded inside PreparedChain).
    out.finish_offset = static_cast<uint32_t>(out.bytes.size());
    append_qman_nop(out.bytes, cfg.finish_eng_barrier, /*msg_barrier=*/true, cfg.finish_swtc);

    if (!out.valid()) {
        if (err_msg) *err_msg = "build_dyn_hbm_qman_stage_template: internal stage invariant check failed";
        out = DynHbmQmanStageTemplate{};
        return false;
    }
    return true;
}

} // namespace ge
