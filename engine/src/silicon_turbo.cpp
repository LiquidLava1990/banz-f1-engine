// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Gaudi 2 Silicon-Only Turbo Primitives Implementation.

#include "banz/silicon_turbo.hpp"

#include <algorithm>
#include <cassert>
#include <cstring>

namespace ge {

namespace {

constexpr uint64_t align_up_u64(uint64_t v, uint64_t a) noexcept {
    return (a <= 1u) ? v : ((v + a - 1u) & ~(a - 1u));
}

} // namespace

// ============================================================================
// #5 Hardware ARC `conditional_activation` + `expert_mapping_ctxt` MoE Dispatch
// ============================================================================

ExpertMappingTable MoeArcDispatchBuilder::make_cold_table() noexcept {
    ExpertMappingTable tbl{};
    for (uint32_t i = 0; i < kExpertMappingEntryCount; ++i) {
        tbl.entries[i] = kInvalidExpertMappingEntry;
    }
    return tbl;
}

ExpertMappingTable MoeArcDispatchBuilder::make_table_from_pairs(const ExpertSlotMapping* mappings,
                                                                size_t count) noexcept {
    ExpertMappingTable tbl = make_cold_table();
    if (!mappings) return tbl;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t slot = mappings[i].slot;
        if (slot < kExpertMappingEntryCount) {
            tbl.entries[slot] = mappings[i].physical_expert_id;
        }
    }
    return tbl;
}

ExpertMappingTable MoeArcDispatchBuilder::make_table_from_active(const uint16_t* active_slot_ids,
                                                                 const uint16_t* physical_expert_ids,
                                                                 size_t count) noexcept {
    ExpertMappingTable tbl = make_cold_table();
    if (!active_slot_ids || !physical_expert_ids) return tbl;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t slot = active_slot_ids[i];
        if (slot < kExpertMappingEntryCount) {
            tbl.entries[slot] = physical_expert_ids[i];
        }
    }
    return tbl;
}

ExpertMappingTable MoeArcDispatchBuilder::make_table_from_active(const uint16_t* active_slot_ids,
                                                                 size_t count) noexcept {
    // Legacy identity slot->slot mapping; prefer `make_table_from_pairs` for real
    // physical expert IDs (internal A P1-5).
    ExpertMappingTable tbl = make_cold_table();
    if (!active_slot_ids) return tbl;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t slot = active_slot_ids[i];
        if (slot < kExpertMappingEntryCount) {
            tbl.entries[slot] = slot;
        }
    }
    return tbl;
}

MmeWdCtxt MoeArcDispatchBuilder::make_router_wait_mme_wd_ctxt(uint8_t  tpc_sob_offset,
                                                              uint16_t tpc_threshold_div32) noexcept {
    MmeWdCtxt ctxt{};
    // Null MME commit (no compute fired): waits strictly on router TPC virtual SOB before
    // the subsequent `SCHED_DMA_V2(DMA_EXPERT_MAPPING_TABLE)` pulls the expert table.
    ctxt.mme_commit_reg        = 0u;
    ctxt.switch_bit            = 0u;
    ctxt.sig_inc_value         = 0u;
    ctxt.virtual_sob_bitmap    = kVirtSobBitTpc;
    ctxt.virt_sob_ids.tpc_raw  = pack_tpc_virt_sob(tpc_sob_offset, tpc_threshold_div32);
    return ctxt;
}

uint32_t MoeArcDispatchBuilder::count_active_experts(const ExpertMappingTable& tbl) noexcept {
    uint32_t active = 0u;
    for (uint32_t i = 0; i < kExpertMappingEntryCount; ++i) {
        if (tbl.entries[i] != kInvalidExpertMappingEntry) {
            ++active;
        }
    }
    return active;
}

void MoeArcDispatchBuilder::append_raw(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + len);
}

void MoeArcDispatchBuilder::emit_nop_dwords(uint32_t total_dwords, bool switch_cq, bool yield) {
    if (total_dwords == 0u) return;
    EngCmdNop cmd{};
    cmd.cmd_type = kEcbNop;
    cmd.yield = yield ? 1u : 0u;
    cmd.switch_cq = switch_cq ? 1u : 0u;
    cmd.padding = (total_dwords - 1u) & 0x007FFFFFu;
    append_raw(&cmd, sizeof(cmd));
    if (total_dwords > 1u) {
        buf_.insert(buf_.end(), static_cast<size_t>(total_dwords - 1u) * 4u, 0u);
    }
}

void MoeArcDispatchBuilder::ensure_chunk_fit(size_t cmd_bytes) {
    const size_t offset_in_chunk = buf_.size() % kEcbChunkBytes;
    if (offset_in_chunk == 0u) return;
    const size_t rem_in_chunk = kEcbChunkBytes - offset_in_chunk;
    if (cmd_bytes > rem_in_chunk) {
        emit_nop_dwords(static_cast<uint32_t>(rem_in_chunk / 4u), false, false);
    }
}

void MoeArcDispatchBuilder::begin(bool topology_start) {
    buf_.clear();
    cond_exec_count_ = 0u;
    router_barrier_emitted_ = false;
    EngCmdListSize hdr{};
    hdr.cmd_type = kEcbListSize;
    hdr.topology_start = topology_start ? 1u : 0u;
    hdr.list_size = 0u; // Patched in finish_256()
    append_raw(&hdr, sizeof(hdr));
}

void MoeArcDispatchBuilder::emit_router_vsob_wait(uint8_t barrier_wd_ctxt_id,
                                                  uint8_t dma_completion,
                                                  bool    yield) {
    ensure_chunk_fit(sizeof(EngCmdWdFenceAndExec));
    EngCmdWdFenceAndExec cmd{};
    cmd.cmd_type               = kEcbWdFenceAndExec;
    cmd.yield                  = yield ? 1u : 0u;
    cmd.dma_completion         = dma_completion & 0x07u;
    cmd.wd_ctxt_id             = barrier_wd_ctxt_id & 0x07u;
    cmd.conditional_activation = 0u; // Unconditional virtual-SOB barrier on kVirtSobBitTpc
    append_raw(&cmd, sizeof(cmd));
    router_barrier_emitted_ = true;
}

void MoeArcDispatchBuilder::emit_load_expert_mapping_table(uint8_t  addr_index,
                                                           uint32_t table_addr_offset,
                                                           uint8_t  bank_index,
                                                           bool     wait_for_eng,
                                                           uint8_t  dma_completion,
                                                           uint8_t  wd_ctxt_id,
                                                           bool     yield,
                                                           uint8_t  size_bytes) {
    ensure_chunk_fit(sizeof(EngCmdSchedDmaV2));
    EngCmdSchedDmaV2 cmd{};
    cmd.cmd_type = kEcbSchedDmaV2;
    cmd.yield = yield ? 1u : 0u;
    cmd.dma_completion = dma_completion & 0x07u;
    cmd.addr_index = addr_index & 0x07u;
    cmd.size = size_bytes;
    cmd.dma_type = kSchedDmaExpertMappingTable;
    cmd.wait_for_eng = wait_for_eng ? 1u : 0u;
    cmd.expert_mapping_idx = static_cast<uint32_t>((bank_index & 1u) * kExpertMappingEntryCount) & 0x3Fu;
    cmd.wd_ctxt_id = wd_ctxt_id & 0x07u;
    cmd.addr_offset = table_addr_offset;
    append_raw(&cmd, sizeof(cmd));
}

void MoeArcDispatchBuilder::emit_load_hbm_tensor_addr(uint8_t  addr_index,
                                                      uint32_t addr_offset,
                                                      uint8_t  wd_ctxt_id,
                                                      uint8_t  expert_mapping_idx,
                                                      bool     wait_for_eng,
                                                      uint8_t  dma_completion,
                                                      bool     yield,
                                                      uint8_t  size_bytes) {
    ensure_chunk_fit(sizeof(EngCmdSchedDmaV2));
    EngCmdSchedDmaV2 cmd{};
    cmd.cmd_type = kEcbSchedDmaV2;
    cmd.yield = yield ? 1u : 0u;
    cmd.dma_completion = dma_completion & 0x07u;
    cmd.addr_index = addr_index & 0x07u;
    cmd.size = size_bytes;
    cmd.dma_type = kSchedDmaHbmTensorAddr;
    cmd.wait_for_eng = wait_for_eng ? 1u : 0u;
    cmd.expert_mapping_idx = expert_mapping_idx & 0x3Fu;
    cmd.wd_ctxt_id = wd_ctxt_id & 0x07u;
    cmd.addr_offset = addr_offset;
    append_raw(&cmd, sizeof(cmd));
}

void MoeArcDispatchBuilder::emit_sched_dma_wd_ctxt(uint8_t  addr_index,
                                                   uint32_t addr_offset,
                                                   uint16_t size_bytes,
                                                   uint16_t gc_ctxt_offset,
                                                   bool     yield) {
    ensure_chunk_fit(sizeof(EngCmdSchedDma));
    EngCmdSchedDma cmd{};
    cmd.cmd_type = kEcbSchedDma;
    cmd.yield = yield ? 1u : 0u;
    cmd.addr_index = addr_index & 0x07u;
    cmd.size = size_bytes & 0x03FFu;
    cmd.gc_ctxt_offset = gc_ctxt_offset & 0x3FFFu;
    cmd.addr_offset = addr_offset;
    append_raw(&cmd, sizeof(cmd));
}

void MoeArcDispatchBuilder::emit_conditional_exec(uint8_t wd_ctxt_id,
                                                  uint8_t expert_mapping_idx,
                                                  uint8_t dma_completion,
                                                  uint8_t dma2_completion,
                                                  uint8_t wd_ctxt2_id,
                                                  bool    patch_address,
                                                  bool    patch_address2,
                                                  bool    signal_arc,
                                                  bool    yield) {
    ensure_chunk_fit(sizeof(EngCmdWdFenceAndExec));
    EngCmdWdFenceAndExec cmd{};
    cmd.cmd_type = kEcbWdFenceAndExec;
    cmd.yield = yield ? 1u : 0u;
    cmd.dma_completion = dma_completion & 0x07u;
    cmd.dma2_completion = dma2_completion & 0x07u;
    cmd.wd_ctxt_id = wd_ctxt_id & 0x07u;
    cmd.wd_ctxt2_id = wd_ctxt2_id & 0x07u;
    cmd.patch_address = patch_address ? 1u : 0u;
    cmd.signal_arc = signal_arc ? 1u : 0u;
    cmd.expert_mapping_idx = expert_mapping_idx & 0x3Fu;
    cmd.conditional_activation = 1u;
    cmd.patch_address2 = patch_address2 ? 1u : 0u;
    append_raw(&cmd, sizeof(cmd));
    ++cond_exec_count_;
}

void MoeArcDispatchBuilder::emit_moe_layer_dispatch(uint8_t  addr_index,
                                                    uint32_t mapping_table_offset,
                                                    uint8_t  bank_index,
                                                    const MoeDispatchExpertOp* ops,
                                                    size_t   num_ops,
                                                    bool     wait_for_router_eng,
                                                    uint8_t  router_wait_wd_ctxt_id) {
    const uint8_t bank_base = static_cast<uint8_t>((bank_index & 1u) * kExpertMappingEntryCount);

    // Step 0 (internal A P1-5 race guard): emit an explicit preceding `WD_FENCE_AND_EXE`
    // referencing a pre-loaded router-wait WD context (`virtual_sob_bitmap = kVirtSobBitTpc`)
    // before the mapping-table DMA so it CANNOT race the router TPC even if `wait_for_eng`
    // only waits for local engine idle.
    if (wait_for_router_eng) {
        emit_router_vsob_wait(router_wait_wd_ctxt_id, /*dma_completion=*/0u, /*yield=*/false);
    }

    // Step 1: DMA the 32-entry uint16_t expert_mapping_ctxt into engine ARC DCCM.
    emit_load_expert_mapping_table(addr_index,
                                   mapping_table_offset,
                                   bank_index,
                                   wait_for_router_eng,
                                   0u,
                                   0u,
                                   false,
                                   static_cast<uint8_t>(sizeof(ExpertMappingTable)));

    if (!ops || num_ops == 0u) return;

    // Step 2: Emit conditional WD_FENCE_AND_EXE for each logical expert slot.
    // Cold entries (0xFFFF) are skipped in ~20 ns directly by ARC firmware.
    for (size_t i = 0; i < num_ops; ++i) {
        const MoeDispatchExpertOp& op = ops[i];
        const uint8_t mapping_idx = static_cast<uint8_t>(bank_base + (op.slot_index & 0x1Fu));

        bool table_dma_pending = (i == 0u);
        uint8_t dma_wait = 0u;
        if (op.wd_ctxt_size_bytes > 0u) {
            emit_sched_dma_wd_ctxt(addr_index,
                                   op.wd_ctxt_src_off,
                                   op.wd_ctxt_size_bytes,
                                   op.wd_ctxt_dccm_off,
                                   false);
            ++dma_wait;
        }

        uint8_t dma2_wait = 0u;
        if (op.patch_address) {
            // For the first expert, wait for the mapping table DMA before indexing
            // expert_mapping_ctxt[mapping_idx]; clear table_dma_pending so conditional_exec
            // does not double-wait on the mapping table DMA.
            const uint8_t hbm_addr_dma_wait = table_dma_pending ? 1u : 0u;
            table_dma_pending = false;
            // H1 Tier 2 #2: preserve full 12-byte MmeWdPatchCtxt (8B addr + 4B fp8_bias_value)
            // by default (caller sets op.patch_addr_bytes = 8u for TPC/EDMA patch contexts).
            const uint8_t patch_sz = (op.patch_addr_bytes != 0u)
                                         ? op.patch_addr_bytes
                                         : static_cast<uint8_t>(sizeof(MmeWdPatchCtxt));
            emit_load_hbm_tensor_addr(addr_index,
                                      op.weight_addr_off,
                                      op.wd_ctxt2_id,
                                      mapping_idx,
                                      false,
                                      hbm_addr_dma_wait,
                                      false,
                                      patch_sz);
            dma2_wait = 1u;
        }

        if (table_dma_pending) {
            ++dma_wait;
        }

        emit_conditional_exec(op.wd_ctxt_id,
                              mapping_idx,
                              std::min<uint8_t>(dma_wait, 7u),
                              dma2_wait,
                              op.wd_ctxt2_id,
                              op.patch_address,
                              false,
                              false,
                              op.yield);
    }
}

void MoeArcDispatchBuilder::finish_256() {
    if (buf_.size() < sizeof(EngCmdListSize)) return;
    const size_t rem = buf_.size() % kEcbChunkBytes;
    if (rem != 0u) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        emit_nop_dwords(static_cast<uint32_t>(pad_bytes / 4u), false, false);
    }
    EngCmdListSize hdr{};
    std::memcpy(&hdr, buf_.data(), sizeof(hdr));
    hdr.list_size = static_cast<uint32_t>(buf_.size()) & 0x00FFFFFFu;
    std::memcpy(buf_.data(), &hdr, sizeof(hdr));
}

// ============================================================================
// #6 Split-Half MME + AVX-512 `FastArShm` Overlapped Micro-Pipeline Planner
// ============================================================================

bool SplitHalfAllReducePlan::build(const SplitHalfConfig& cfg,
                                   SplitHalfAllReducePlan& out_plan,
                                   const SplitHalfHardwareModel& hw) noexcept {
    out_plan = SplitHalfAllReducePlan{};

    if (!is_valid_world_size(cfg.world_size) || cfg.world_size < 2u) return false;
    if (cfg.rows == 0u || cfg.rows > kFastArMaxRows) return false;
    if (cfg.elem_bytes == 0u || (kSramAlignBytes % cfg.elem_bytes) != 0u) return false;
    if ((cfg.dev_base_addr % kSramAlignBytes) != 0u) return false;
    if ((cfg.host_shm_base % kSramAlignBytes) != 0u) return false;

    const uint32_t align_elems = static_cast<uint32_t>(kSramAlignBytes / cfg.elem_bytes);
    if (cfg.hidden_dim < 2u * align_elems) return false;

    const uint32_t half0_cols = ((cfg.hidden_dim / 2u) / align_elems) * align_elems;
    const uint32_t half1_cols = cfg.hidden_dim - half0_cols;
    if (half0_cols == 0u || half1_cols == 0u) return false;

    const uint64_t half0_bytes = static_cast<uint64_t>(cfg.rows) * half0_cols * cfg.elem_bytes;
    const uint64_t half1_bytes = static_cast<uint64_t>(cfg.rows) * half1_cols * cfg.elem_bytes;
    if ((half0_bytes % kSramAlignBytes) != 0u || (half1_bytes % kSramAlignBytes) != 0u) return false;

    const uint64_t total_bytes = half0_bytes + half1_bytes;
    if (total_bytes > kFastArMaxBytesPerRank) return false;

    out_plan.world_size_ = cfg.world_size;

    out_plan.half0_.col_offset    = 0u;
    out_plan.half0_.cols          = half0_cols;
    out_plan.half0_.rows          = cfg.rows;
    out_plan.half0_.elem_bytes    = cfg.elem_bytes;
    out_plan.half0_.bytes         = half0_bytes;
    out_plan.half0_.dev_addr      = cfg.dev_base_addr;
    out_plan.half0_.host_shm_addr = cfg.host_shm_base;

    out_plan.half1_.col_offset    = half0_cols;
    out_plan.half1_.cols          = half1_cols;
    out_plan.half1_.rows          = cfg.rows;
    out_plan.half1_.elem_bytes    = cfg.elem_bytes;
    out_plan.half1_.bytes         = half1_bytes;
    out_plan.half1_.dev_addr      = cfg.dev_base_addr + half0_bytes;
    out_plan.half1_.host_shm_addr = cfg.host_shm_base + half0_bytes;

    // Estimate MME compute duration (roofline over MME TFLOPS and HBM2E weight BW).
    double mme_total_us = cfg.mme_override_us;
    if (mme_total_us <= 0.0) {
        const double flops = 2.0 * static_cast<double>(cfg.rows) *
                             static_cast<double>(cfg.gemm_k) *
                             static_cast<double>(cfg.hidden_dim);
        const double compute_us = (flops / (hw.mme_effective_tflops * 1e12)) * 1e6;
        const double weight_bytes =
            (static_cast<double>(cfg.gemm_k) * static_cast<double>(cfg.hidden_dim) +
             static_cast<double>(cfg.rows) *
                 (static_cast<double>(cfg.gemm_k) + static_cast<double>(cfg.hidden_dim))) *
            static_cast<double>(cfg.elem_bytes);
        const double hbm_us = (weight_bytes / (hw.hbm_effective_gbps * 1e9)) * 1e6;
        mme_total_us = std::max(compute_us, hbm_us) + hw.mme_half_launch_us;
    }

    const double barrier_us = hw.shm_barrier_base_us +
                              hw.shm_barrier_per_rank_us * static_cast<double>(cfg.world_size);

    auto d2h_us_for = [&](uint64_t bytes) noexcept -> double {
        return hw.pdma_launch_us + (static_cast<double>(bytes) / (hw.pcie_d2h_gbps * 1e9)) * 1e6;
    };
    auto red_us_for = [&](uint64_t bytes) noexcept -> double {
        const double touched = static_cast<double>(bytes) * static_cast<double>(cfg.world_size + 1u);
        return barrier_us + (touched / (hw.cpu_reduce_gbps * 1e9)) * 1e6;
    };
    auto h2d_us_for = [&](uint64_t bytes) noexcept -> double {
        return hw.pdma_launch_us + (static_cast<double>(bytes) / (hw.pcie_h2d_gbps * 1e9)) * 1e6;
    };

    const double serial_d2h_us    = d2h_us_for(total_bytes);
    const double serial_reduce_us = red_us_for(total_bytes);
    const double serial_h2d_us    = h2d_us_for(total_bytes);
    const double serial_ar_us     = serial_d2h_us + serial_reduce_us + serial_h2d_us;
    const double serial_total_us  = mme_total_us + serial_ar_us;

    const double frac0 = static_cast<double>(half0_cols) / static_cast<double>(cfg.hidden_dim);
    const double frac1 = static_cast<double>(half1_cols) / static_cast<double>(cfg.hidden_dim);

    const double mme0_dur = mme_total_us * frac0;
    const double mme1_dur = mme_total_us * frac1 + hw.mme_half_launch_us;
    const double d2h0_dur = d2h_us_for(half0_bytes);
    const double red0_dur = red_us_for(half0_bytes);
    const double h2d0_dur = h2d_us_for(half0_bytes);
    const double d2h1_dur = d2h_us_for(half1_bytes);
    const double red1_dur = red_us_for(half1_bytes);
    const double h2d1_dur = h2d_us_for(half1_bytes);

    // Build exact critical-path timeline across the 5 concurrent hardware units:
    //   MME | SOB | PDMA_RX (D2H) | CPU AVX-512 FastArShm | PDMA_TX (H2D, full-duplex)
    out_plan.timeline_.clear();
    out_plan.timeline_.reserve(11u);

    auto push_stage = [&](PipelineOpKind kind,
                          PipelineEngine eng,
                          uint8_t half_id,
                          uint32_t dep0,
                          uint32_t dep1,
                          uint64_t bytes,
                          double dur_us,
                          const char* label) -> uint32_t {
        double start = 0.0;
        if (dep0 != PipelineStageOp::kNoDep) {
            start = std::max(start, out_plan.timeline_[dep0].end_us);
        }
        if (dep1 != PipelineStageOp::kNoDep) {
            start = std::max(start, out_plan.timeline_[dep1].end_us);
        }
        const uint32_t id = static_cast<uint32_t>(out_plan.timeline_.size());
        PipelineStageOp op{};
        op.stage_id = id;
        op.kind     = kind;
        op.engine   = eng;
        op.half_id  = half_id;
        op.dep0     = dep0;
        op.dep1     = dep1;
        op.bytes    = bytes;
        op.start_us = start;
        op.end_us   = start + dur_us;
        op.label    = label;
        out_plan.timeline_.push_back(op);
        return id;
    };

    const uint32_t s_mme0 = push_stage(PipelineOpKind::kMmeHalf0, PipelineEngine::kMme, 0u,
                                       PipelineStageOp::kNoDep, PipelineStageOp::kNoDep,
                                       half0_bytes, mme0_dur, "MME_HALF0 [R, H/2]");
    const uint32_t s_sob0 = push_stage(PipelineOpKind::kSobSignalHalf0, PipelineEngine::kSobSync, 0u,
                                       s_mme0, PipelineStageOp::kNoDep,
                                       0u, hw.sob_signal_us, "SOB_SIGNAL_HALF0");
    const uint32_t s_mme1 = push_stage(PipelineOpKind::kMmeHalf1, PipelineEngine::kMme, 1u,
                                       s_mme0, PipelineStageOp::kNoDep,
                                       half1_bytes, mme1_dur, "MME_HALF1 [R, H/2]");
    const uint32_t s_d2h0 = push_stage(PipelineOpKind::kPdmaD2hHalf0, PipelineEngine::kPdmaRxD2H, 0u,
                                       s_sob0, PipelineStageOp::kNoDep,
                                       half0_bytes, d2h0_dur, "PDMA_RX0_D2H_HALF0");
    const uint32_t s_sob1 = push_stage(PipelineOpKind::kSobSignalHalf1, PipelineEngine::kSobSync, 1u,
                                       s_mme1, PipelineStageOp::kNoDep,
                                       0u, hw.sob_signal_us, "SOB_SIGNAL_HALF1");
    const uint32_t s_red0 = push_stage(PipelineOpKind::kCpuReduceHalf0, PipelineEngine::kCpuFastAr, 0u,
                                       s_d2h0, PipelineStageOp::kNoDep,
                                       half0_bytes, red0_dur, "AVX512_FASTAR_SHM_HALF0");
    const uint32_t s_d2h1 = push_stage(PipelineOpKind::kPdmaD2hHalf1, PipelineEngine::kPdmaRxD2H, 1u,
                                       s_sob1, s_d2h0,
                                       half1_bytes, d2h1_dur, "PDMA_RX0_D2H_HALF1");
    const uint32_t s_h2d0 = push_stage(PipelineOpKind::kPdmaH2dHalf0, PipelineEngine::kPdmaTxH2D, 0u,
                                       s_red0, PipelineStageOp::kNoDep,
                                       half0_bytes, h2d0_dur, "PDMA_TX0_H2D_HALF0");
    const uint32_t s_red1 = push_stage(PipelineOpKind::kCpuReduceHalf1, PipelineEngine::kCpuFastAr, 1u,
                                       s_d2h1, s_red0,
                                       half1_bytes, red1_dur, "AVX512_FASTAR_SHM_HALF1");
    const uint32_t s_h2d1 = push_stage(PipelineOpKind::kPdmaH2dHalf1, PipelineEngine::kPdmaTxH2D, 1u,
                                       s_red1, s_h2d0,
                                       half1_bytes, h2d1_dur, "PDMA_TX0_H2D_HALF1");
    const uint32_t s_done = push_stage(PipelineOpKind::kSobSignalAllReduceDone, PipelineEngine::kSobSync, 1u,
                                       s_h2d1, s_h2d0,
                                       0u, hw.sob_signal_us, "SOB_ALLREDUCE_DONE");

    const double pipelined_total_us = out_plan.timeline_[s_done].end_us;
    const double hidden_ar_us       = serial_total_us - pipelined_total_us;

    out_plan.estimate_.mme_total_us       = mme_total_us;
    out_plan.estimate_.serial_d2h_us      = serial_d2h_us;
    out_plan.estimate_.serial_reduce_us   = serial_reduce_us;
    out_plan.estimate_.serial_h2d_us      = serial_h2d_us;
    out_plan.estimate_.serial_ar_us       = serial_ar_us;
    out_plan.estimate_.serial_total_us    = serial_total_us;
    out_plan.estimate_.pipelined_total_us = pipelined_total_us;
    out_plan.estimate_.hidden_ar_us       = hidden_ar_us;
    out_plan.estimate_.ar_hidden_fraction = (serial_ar_us > 0.0) ? (hidden_ar_us / serial_ar_us) : 0.0;

    out_plan.valid_ = true;
    return true;
}

bool SplitHalfAllReducePlan::emit_pdma_d2h_half(CommandStreamBuilder& ccb,
                                                uint8_t half_id,
                                                bool signal_to_cg,
                                                uint32_t pay_addr_or_cg,
                                                uint32_t pay_data,
                                                bool wait_mme_fence,
                                                uint8_t fence_id) const {
    if (!valid_ || half_id > 1u) return false;
    const SplitHalfSlice& slice = (half_id == 0u) ? half0_ : half1_;
    if (wait_mme_fence) {
        ccb.emit_fence_wait(fence_id, 1u);
    }
    SchedPdmaTransferParams xfer{};
    xfer.transfer_size = static_cast<uint32_t>(slice.bytes);
    xfer.src_addr      = slice.dev_addr;
    xfer.dst_addr      = slice.host_shm_addr;
    ccb.emit_pdma_batch(kScalGroupPdmaRx,
                        kPdmaDev2Host,
                        &xfer,
                        1u,
                        signal_to_cg,
                        pay_addr_or_cg,
                        pay_data,
                        1u);
    return true;
}

bool SplitHalfAllReducePlan::emit_pdma_h2d_half(CommandStreamBuilder& ccb,
                                                uint8_t half_id,
                                                bool signal_to_cg,
                                                uint32_t pay_addr_or_cg,
                                                uint32_t pay_data,
                                                uint8_t engine_group,
                                                PdmaReductionOpt reduction) const {
    if (!valid_ || half_id > 1u) return false;
    const SplitHalfSlice& slice = (half_id == 0u) ? half0_ : half1_;
    SchedPdmaTransferParams xfer{};
    xfer.transfer_size = static_cast<uint32_t>(slice.bytes);
    xfer.src_addr      = slice.host_shm_addr;
    xfer.dst_addr      = slice.dev_addr;
    ccb.emit_pdma_batch(engine_group,
                        kPdmaHost2Dev,
                        &xfer,
                        1u,
                        signal_to_cg,
                        pay_addr_or_cg,
                        pay_data,
                        1u,
                        reduction);
    return !ccb.has_error();
}

// ============================================================================
// #7 5-EDMA (`SCAL_EDMA_COMPUTE_GROUP`) HBM -> 48 MiB SRAM Ping-Pong Builder
// ============================================================================

bool EdmaSramPingPong::init(SramArena& arena, uint64_t bank_bytes) noexcept {
    valid_ = false;
    bank_bytes_ = 0u;
    bank_addrs_[0] = 0u;
    bank_addrs_[1] = 0u;
    active_bank_ = 0u;

    if (bank_bytes == 0u || (bank_bytes % kSramAlignBytes) != 0u) return false;

    const uint64_t mark = arena.checkpoint();
    const auto bank_a = arena.alloc(bank_bytes, kSramAlignBytes);
    if (!bank_a.has_value()) {
        arena.rewind(mark);
        return false;
    }
    const auto bank_b = arena.alloc(bank_bytes, kSramAlignBytes);
    if (!bank_b.has_value()) {
        arena.rewind(mark);
        return false;
    }

    // Verify strict SRAM invariants: above bottom 64 KiB guard, non-overlapping,
    // 128-byte aligned, and completely within the 48 MiB SRAM arena.
    if (*bank_a < arena.usable_base() ||
        (*bank_a % kSramAlignBytes) != 0u ||
        (*bank_b % kSramAlignBytes) != 0u ||
        *bank_b < *bank_a + bank_bytes ||
        *bank_b + bank_bytes > arena.end_addr()) {
        arena.rewind(mark);
        return false;
    }

    bank_bytes_    = bank_bytes;
    bank_addrs_[0] = *bank_a;
    bank_addrs_[1] = *bank_b;
    active_bank_   = 0u;
    valid_         = true;
    return true;
}

bool EdmaSramPingPong::build_linear_prefetch_ctxt(const EdmaPingPongPrefetchSpec& spec,
                                                  EdmaWdCtxt& out_ctxt,
                                                  EdmaLinearSlicePlan* out_slices) const noexcept {
    if (!valid_) return false;
    if (spec.hbm_src_va == 0u || spec.bytes == 0u || spec.bytes > bank_bytes_) return false;
    if ((spec.bytes % kSramAlignBytes) != 0u) return false;
    if (spec.bytes > 0xFFFFFFFFULL) return false;
    if (spec.wd_ctxt_id >= kWdCtxtCount) return false;
    if (spec.shuffle_index >= kEdmaComputeEngines) return false;

    out_ctxt = EdmaWdCtxt{};
    out_ctxt.dma_commit_reg     = kEdmaCommitLinearWrCompEn; // 0x80000001u (bit 31 lin | bit 0 wr_comp_en)
    out_ctxt.dma_op             = kEdmaOpMemcpyLinear;
    out_ctxt.switch_bit         = spec.switch_bit ? 1u : 0u;
    out_ctxt.shuffle_index      = spec.shuffle_index & 0x07u;
    out_ctxt.use_alternate_addr = 0u;
    out_ctxt.dma_operand        = kEdmaOperandSrc;
    out_ctxt.sig_inc_value      = spec.sig_inc_value;

    // Partition linear transfer across all 5 compute EDMAs in 128B-aligned byte slices.
    // internal A P1-6 overrun fix:
    //   For 18 MiB (18,874,368 B = 147,456 x 128B chunks), ceil(147456/5)*128 = 3,774,976 B.
    //   Previously EDMA4 started at 4 * 3,774,976 = 15,099,904 and ran 3,774,976 B to
    //   18,874,880 (+512 B past Bank A into live Bank B!).
    //   1. `EdmaLinearSlicePlan` records the exact disjoint tail `last_box = spec.bytes - 4 * box_bytes`
    //      (3,774,464 B for 18 MiB), so `offset[4] + size[4] == spec.bytes` strictly.
    //   2. Inside hardware `EdmaTensor` (which carries a single `box_size[0]` scalar), clamp
    //      `box_offset[e]` to `spec.bytes - eff_box` whenever `e * box_bytes + eff_box > spec.bytes`
    //      so even unclipped EDMA firmware finishes at EXACTLY `spec.bytes` with ZERO bytes
    //      overwritten into Bank B (overlap is 128B-aligned idempotent copy inside Bank A).
    //
    // FEATURE FLAG NOTE: Keep 5-EDMA ping-pong disabled in Phase 1 serving until a 2-engine
    // live silicon gate validates `edma_tensor_t::box_offset` units (DIM0 bytes vs DIM1 blocks).
    const uint64_t total_chunks_128 = spec.bytes / kSramAlignBytes;
    const uint64_t chunks_per_edma  = (total_chunks_128 + kEdmaComputeEngines - 1u) / kEdmaComputeEngines;
    const uint64_t box_bytes        = chunks_per_edma * kSramAlignBytes;
    const uint64_t eff_box          = std::min<uint64_t>(box_bytes, spec.bytes);

    if (out_slices) {
        *out_slices = EdmaLinearSlicePlan{};
        out_slices->total_bytes = spec.bytes;
        for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
            const uint64_t start = static_cast<uint64_t>(e) * box_bytes;
            if (start >= spec.bytes) {
                out_slices->offset[e] = spec.bytes;
                out_slices->size[e]   = 0u;
            } else {
                const uint64_t rem = spec.bytes - start;
                out_slices->offset[e] = start;
                out_slices->size[e]   = (e + 1u == kEdmaComputeEngines) ? rem : std::min<uint64_t>(box_bytes, rem);
            }
            assert(out_slices->offset[e] + out_slices->size[e] <= spec.bytes);
            assert((out_slices->offset[e] % kSramAlignBytes) == 0u);
            assert((out_slices->size[e] % kSramAlignBytes) == 0u);
        }
        out_slices->last_box_bytes = out_slices->size[kEdmaComputeEngines - 1u];
    }

    auto fill_linear_tensor = [&](EdmaTensor& t, uint64_t base_va) noexcept {
        t.grid_size[0] = static_cast<uint32_t>(spec.bytes); // DIM0 unit = bytes
        t.grid_size[1] = 1u;
        t.grid_size[2] = 1u;
        t.grid_size[3] = 1u;
        t.grid_size[4] = 1u;

        t.box_size[0] = static_cast<uint32_t>(eff_box);     // DIM0 unit = bytes
        t.box_size[1] = 1u;
        t.box_size[2] = 1u;
        t.box_size[3] = 1u;
        t.box_size[4] = 1u;

        t.addr_offset = base_va;
        for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
            const uint64_t raw_off = static_cast<uint64_t>(e) * box_bytes;
            const uint64_t safe_off = (raw_off + eff_box <= spec.bytes)
                                          ? raw_off
                                          : (spec.bytes - eff_box);
            assert((safe_off % kSramAlignBytes) == 0u);
            assert(safe_off + eff_box <= spec.bytes);
            t.box_offset[e] = static_cast<uint32_t>(safe_off); // Unit matches DIM0 (bytes)
        }
    };

    fill_linear_tensor(out_ctxt.src_tensor, spec.hbm_src_va);
    fill_linear_tensor(out_ctxt.dst_tensor, bank_addr(spec.bank_idx));

    // Sync scheme: optionally wait for MME to finish consuming the target SRAM bank
    // before the 5 EDMAs stream Layer L+1 into it; Bank A/B map to EDMA sub-SO-set 0/1.
    uint8_t vsob_map = 0u;
    if (spec.wait_mme_threshold > 0u) {
        vsob_map |= kVirtSobBitMme;
        out_ctxt.virt_sob_ids.mme_raw = pack_mme_virt_sob(spec.wait_mme_threshold, spec.wait_mme_sob_pair);
    }
    out_ctxt.virt_sob_ids.edma_raw = pack_edma_virt_sob(spec.sig_inc_value, spec.bank_idx & 1u);
    out_ctxt.virtual_sob_bitmap    = vsob_map & 0x7Fu;

    for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
        assert(static_cast<uint64_t>(out_ctxt.src_tensor.box_offset[e]) + out_ctxt.src_tensor.box_size[0] <= spec.bytes);
        assert(static_cast<uint64_t>(out_ctxt.dst_tensor.box_offset[e]) + out_ctxt.dst_tensor.box_size[0] <= spec.bytes);
        out_ctxt.weight_offset[e] = spec.hbm_src_va + out_ctxt.src_tensor.box_offset[e];
    }
    return true;
}

bool EdmaSramPingPong::build_paged_kv_prefetch_ctxt(const EdmaPagedKvSpec& spec,
                                                    EdmaWdCtxt& out_ctxt) const noexcept {
    if (!valid_) return false;
    if (spec.hbm_kv_base_va == 0u || spec.block_row_bytes == 0u || spec.num_blocks == 0u) return false;
    if ((spec.block_row_bytes % kSramAlignBytes) != 0u) return false;
    if (spec.wd_ctxt_id >= kWdCtxtCount) return false;

    const uint64_t total_bytes = static_cast<uint64_t>(spec.block_row_bytes) * spec.num_blocks;
    if (total_bytes > bank_bytes_) return false;

    out_ctxt = EdmaWdCtxt{};
    out_ctxt.dma_commit_reg     = kEdmaCommitTensorWrCompEn;
    out_ctxt.dma_op             = kEdmaOpMemcpyTensor;
    out_ctxt.switch_bit         = 1u;
    out_ctxt.shuffle_index      = 0u;
    out_ctxt.use_alternate_addr = 0u;
    out_ctxt.dma_operand        = kEdmaOperandSrc;
    out_ctxt.sig_inc_value      = spec.sig_inc_value;

    // Split paged INT4 KV blocks along DIM1 across all 5 compute EDMAs.
    const uint32_t blocks_per_edma = (spec.num_blocks + kEdmaComputeEngines - 1u) / kEdmaComputeEngines;

    auto fill_kv_tensor = [&](EdmaTensor& t, uint64_t base_va) noexcept {
        t.grid_size[0] = spec.block_row_bytes; // DIM0 in bytes
        t.grid_size[1] = spec.num_blocks;      // DIM1 in KV blocks
        t.grid_size[2] = 1u;
        t.grid_size[3] = 1u;
        t.grid_size[4] = 1u;

        t.box_size[0] = spec.block_row_bytes;
        const uint32_t eff_blocks = std::min<uint32_t>(blocks_per_edma, spec.num_blocks);
        t.box_size[1] = eff_blocks;
        t.box_size[2] = 1u;
        t.box_size[3] = 1u;
        t.box_size[4] = 1u;

        t.addr_offset = base_va;
        // Clamp per-engine DIM1 block offset so `box_offset[e] + box_size[1] <= num_blocks`
        // (zero overrun past target SRAM bank). NOTE: verify on silicon whether FW expects
        // `box_offset` in split-dim elements (blocks) or linear bytes before enabling!
        for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
            const uint64_t raw_blk = static_cast<uint64_t>(e) * blocks_per_edma;
            const uint32_t safe_blk = (raw_blk + eff_blocks <= spec.num_blocks)
                                          ? static_cast<uint32_t>(raw_blk)
                                          : (spec.num_blocks - eff_blocks);
            assert(static_cast<uint64_t>(safe_blk) + eff_blocks <= spec.num_blocks);
            t.box_offset[e] = safe_blk;
        }
    };

    fill_kv_tensor(out_ctxt.src_tensor, spec.hbm_kv_base_va);
    fill_kv_tensor(out_ctxt.dst_tensor, bank_addr(spec.bank_idx));

    uint8_t vsob_map = 0u;
    if (spec.wait_mme_threshold > 0u) {
        vsob_map |= kVirtSobBitMme;
        out_ctxt.virt_sob_ids.mme_raw = pack_mme_virt_sob(spec.wait_mme_threshold, spec.wait_mme_sob_pair);
    }
    out_ctxt.virt_sob_ids.edma_raw = pack_edma_virt_sob(spec.sig_inc_value, spec.bank_idx & 1u);
    out_ctxt.virtual_sob_bitmap    = vsob_map & 0x7Fu;

    for (uint32_t e = 0u; e < kEdmaComputeEngines; ++e) {
        out_ctxt.weight_offset[e] =
            spec.hbm_kv_base_va +
            static_cast<uint64_t>(out_ctxt.src_tensor.box_offset[e]) * spec.block_row_bytes;
    }
    return true;
}

std::vector<uint8_t> EdmaSramPingPong::build_prefetch_ecb(uint8_t  addr_index,
                                                          uint32_t edma_wd_ctxt_src_offset,
                                                          uint8_t  wd_ctxt_id,
                                                          bool     topology_start,
                                                          bool     yield) {
    EngineEcbBuilder ecb;
    ecb.begin(topology_start);
    const uint16_t dccm_offset = static_cast<uint16_t>(
        offsetof(EdmaWdCtxts, edma_ctxt) +
        static_cast<size_t>(wd_ctxt_id & 0x07u) * sizeof(EdmaWdCtxt));
    ecb.emit_sched_dma(addr_index,
                       edma_wd_ctxt_src_offset,
                       static_cast<uint16_t>(sizeof(EdmaWdCtxt)),
                       dccm_offset,
                       false);
    ecb.emit_wd_fence_and_exec(wd_ctxt_id & 0x07u, 1u, yield);
    ecb.finish_256();
    return ecb.bytes();
}

void EdmaSramPingPong::emit_layer_overlap_dispatch(CommandStreamBuilder& ccb,
                                                   uint32_t edma_dyn_ecb_core_addr,
                                                   uint16_t edma_static_ecb_chunks,
                                                   uint32_t mme_dyn_ecb_core_addr,
                                                   uint16_t mme_static_ecb_chunks,
                                                   uint32_t edma_dyn_ecb_bytes,
                                                   uint32_t mme_dyn_ecb_bytes) {
    // Dispatch 5-EDMA prefetch (Layer L+1 -> Prefetch Bank) and MME compute
    // (Layer L <- Active Bank) back-to-back into the Compute Scheduler CCB so
    // both engine groups execute concurrently on-chip.
    // internal A P1-5: set `single_dynamic_chunk = true` ONLY when list <= 256 B;
    // multi-chunk MoE lists MUST dispatch with `single_dynamic_chunk = false`!
    assert(edma_dyn_ecb_bytes > 0u && (edma_dyn_ecb_bytes % kEcbChunkBytes) == 0u);
    assert(mme_dyn_ecb_bytes  > 0u && (mme_dyn_ecb_bytes  % kEcbChunkBytes) == 0u);
    const bool edma_single_dyn = (edma_dyn_ecb_bytes <= kEcbChunkBytes);
    const bool mme_single_dyn  = (mme_dyn_ecb_bytes  <= kEcbChunkBytes);
    ccb.emit_dispatch_ecb_v3(kScalGroupEdma,
                             edma_dyn_ecb_core_addr,
                             edma_static_ecb_chunks,
                             /*single_static=*/true,
                             edma_single_dyn);
    ccb.emit_dispatch_ecb_v3(kScalGroupMme,
                             mme_dyn_ecb_core_addr,
                             mme_static_ecb_chunks,
                             /*single_static=*/true,
                             mme_single_dyn);
}

// ============================================================================
// #8 On-the-Fly INT4 Weight Unpack (24 TPCs -> 48 MiB SRAM -> MME) Host Helper
// ============================================================================

bool build_int4_weight_unpack_sram_plan(const Int4WeightUnpackSramParams& params,
                                        Int4WeightUnpackPlan& out_plan) noexcept {
    if (params.hbm_packed_w_va == 0u || params.hbm_scales_va == 0u || params.sram_out_bf16_va == 0u) {
        return false;
    }
    if ((params.sram_out_bf16_va % kSramAlignBytes) != 0u) return false;
    if (params.k_dim == 0u || (params.k_dim % 256u) != 0u || params.n_dim == 0u) return false;
    if (params.group_size != 128u && params.group_size != 256u) return false;

    const uint32_t num_tiles_k = params.k_dim / 256u;
    const uint32_t num_groups  = params.k_dim / params.group_size;
    const uint32_t group_shift = (params.group_size == 128u) ? 7u : 8u;

    // Tensor 0 (HBM packed INT4): l0cd = 1 (bypass L0 cache for max streaming HBM BW).
    out_plan.in_packed_desc = make_tpc_tensor_2d(params.hbm_packed_w_va,
                                                 kTpcDtUint8,
                                                 params.k_dim / 2u,
                                                 params.n_dim,
                                                 true);
    // Tensor 1 (HBM FP32 group scales): small, keep L0 caching enabled for reuse.
    out_plan.in_scales_desc = make_tpc_tensor_2d(params.hbm_scales_va,
                                                 kTpcDtFp32,
                                                 num_groups,
                                                 params.n_dim,
                                                 false);
    // Tensor 2 (SRAM BF16 output tile): keep L0 cache enabled (internal A S10: l0cd=1 on
    // outputs caused 18x regression in Gate 3 receipt).
    out_plan.out_sram_desc  = make_tpc_tensor_2d(params.sram_out_bf16_va,
                                                 kTpcDtBf16,
                                                 params.k_dim,
                                                 params.n_dim,
                                                 false);

    out_plan.srfs = {num_tiles_k, params.n_dim, group_shift};

    // Distribute N rows evenly across all 24 Gaudi 2 TPCs while each TPC streams full K tiles
    // using 2x unrolled 4->8 bit hardware unpack loads.
    const uint32_t rows_per_tpc = static_cast<uint32_t>(
        align_up_u64((params.n_dim + kTpcComputeEngines - 1u) / kTpcComputeEngines, 1u));
    out_plan.grid_size[0] = num_tiles_k;
    out_plan.grid_size[1] = params.n_dim;
    out_plan.grid_size[2] = 1u;
    out_plan.grid_size[3] = 1u;
    out_plan.grid_size[4] = 1u;

    out_plan.box_size[0] = num_tiles_k;
    out_plan.box_size[1] = std::min<uint32_t>(rows_per_tpc, params.n_dim);
    out_plan.box_size[2] = 1u;
    out_plan.box_size[3] = 1u;
    out_plan.box_size[4] = 1u;

    return true;
}

} // namespace ge
