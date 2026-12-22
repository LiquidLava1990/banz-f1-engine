// SPDX-License-Identifier: Apache-2.0
#include "banz/scal_packets.hpp"
#include <algorithm>
#include <cstring>

namespace ge {

BlockTpcTensor make_tpc_tensor_2d(uint64_t dev_va,
                                  TpcTensorDataType dt,
                                  uint32_t dim0_size,
                                  uint32_t dim1_size,
                                  bool bypass_l0_cache) noexcept {
    BlockTpcTensor t{};
    t.base_addr_low  = static_cast<uint32_t>(dev_va & 0xFFFFFFFFULL);
    t.base_addr_high = static_cast<uint32_t>(dev_va >> 32);
    // reg_tensor_config:
    //   [3:0]   data_type
    //   [12:8]  valid_dim_mask (0x1F = dims 0..4 valid, standard Gaudi 2 5D descriptor)
    //   [18:16] last_dim (1 for 2D tensor [dim0, dim1], 0 for 1D)
    //   [25]    l0cd (bypass L0 cache for streaming HBM BW)
    //   [26]    t_pref_dis (0 = prefetch enabled)
    const uint32_t last_dim = (dim1_size > 1u) ? 1u : 0u;
    uint32_t cfg = (static_cast<uint32_t>(dt) & 0xFu)
                 | (0x1Fu << 8)
                 | (last_dim << 16)
                 | (bypass_l0_cache ? (1u << 25) : 0u);
    t.tensor_config = cfg;
    t.dim_0_size   = dim0_size;
    t.dim_0_stride = 1u;
    t.dim_1_size   = dim1_size;
    t.dim_1_stride = dim0_size;
    t.dim_2_size   = 1u;
    t.dim_2_stride = 0u;
    t.dim_3_size   = 1u;
    t.dim_3_stride = 0u;
    t.dim_4_size   = 1u;
    t.dim_4_stride = 0u;
    return t;
}

BlockTpcNonTensorDesc make_tpc_non_tensor_desc(uint64_t kernel_text_va,
                                               const uint32_t* srfs,
                                               uint32_t num_srfs,
                                               bool small_vlm,
                                               uint8_t wr_rate_limit_rst_token,
                                               uint8_t rd_rate_limit_rst_token) noexcept {
    BlockTpcNonTensorDesc d{};
    d.kernel_base_address_low  = static_cast<uint32_t>(kernel_text_va & 0xFFFFFFFFULL);
    d.kernel_base_address_high = static_cast<uint32_t>(kernel_text_va >> 32);
    const uint32_t n = std::min<uint32_t>(num_srfs, 32u);
    // Gaudi 2 QM_KERNEL_CONFIG (TPC_IO_REG_SPACE_GEN6.h:4492-4503):
    //   [0]     small_vlm (0=80 KiB VLM, 1=16 KiB VLM when .tpc_metadata[4] != 0)
    //   [1]     aso_evict_l0 = 1
    //   [7:2]   num_valid_srfs
    //   [15:8]  rd_rate_limit_rst_token (default 0x20; 0x00 deadlocks TPC - guard!)
    //   [23:16] wr_rate_limit_rst_token (default 0x20; 0x00 deadlocks TPC - guard!)
    //   [24]    irf_32bit_compatibility = 1
    const uint8_t safe_rd_rl = (rd_rate_limit_rst_token == 0u) ? uint8_t{0x20u} : rd_rate_limit_rst_token;
    const uint8_t safe_wr_rl = (wr_rate_limit_rst_token == 0u) ? uint8_t{0x20u} : wr_rate_limit_rst_token;
    d.kernel_config = (small_vlm ? 1u : 0u)
                    | (1u << 1)
                    | ((n & 0x3Fu) << 2)
                    | (static_cast<uint32_t>(safe_rd_rl) << 8)
                    | (static_cast<uint32_t>(safe_wr_rl) << 16)
                    | (1u << 24);
    if (srfs) {
        for (uint32_t i = 0; i < n; ++i) {
            d.srf[i] = srfs[i];
        }
    }
    return d;
}

void CommandStreamBuilder::emit_nop_padding_bytes(size_t pad_bytes) {
    if (pad_bytes == 0u) return;
    if ((pad_bytes % sizeof(SchedCmdNop)) != 0u) {
        error_ = true;
        return;
    }
    const uint32_t pad_dwords = static_cast<uint32_t>(pad_bytes / 4u);
    SchedCmdNop nop{};
    nop.opcode = kOpNop;
    nop.padding_count = (pad_dwords > 0u) ? (pad_dwords - 1u) : 0u;
    const auto* np = reinterpret_cast<const uint8_t*>(&nop);
    buf_.insert(buf_.end(), np, np + sizeof(nop));
    if (pad_bytes > sizeof(nop)) {
        buf_.insert(buf_.end(), pad_bytes - sizeof(nop), 0u);
    }
}

void CommandStreamBuilder::append_raw(const void* data, size_t len) {
    if (len == 0u) return;
    // Enforce SCAL `command_alignment` rule (P1-1): no scheduler command may
    // straddle a `cmd_align_` FW buffer boundary. Pad with SCHED NOP first if needed.
    if (cmd_align_ >= sizeof(SchedCmdNop) && len <= cmd_align_) {
        const size_t rem = buf_.size() % cmd_align_;
        if (rem != 0u && rem + len > cmd_align_) {
            emit_nop_padding_bytes(cmd_align_ - rem);
        }
    }
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + len);
}

void CommandStreamBuilder::emit_update_recipe_base0(uint64_t base_addr,
                                                    const uint8_t* eng_groups,
                                                    uint8_t num_groups) {
    emit_update_recipe_base_pair(base_addr, base_addr, eng_groups, num_groups);
}

void CommandStreamBuilder::emit_update_recipe_base_pair(uint64_t base0,
                                                        uint64_t base1,
                                                        const uint8_t* eng_groups,
                                                        uint8_t num_groups) {
    if (!eng_groups || num_groups == 0u || num_groups > 4u) {
        error_ = true;
        return;
    }
    SchedCmdUpdateRecipeBaseV2Hdr hdr{};
    hdr.opcode = kOpUpdateRecipeBaseV2;
    hdr.num_recipe_addrs = 3u;
    hdr.num_engine_group_type = num_groups;
    hdr.recipe_base_index0 = 0u;
    hdr.recipe_base_index1 = 1u;
    hdr.recipe_base_index2 = 2u;
    for (uint8_t i = 0; i < num_groups; ++i) {
        hdr.engine_group_type[i] = eng_groups[i];
    }
    // Assemble entire 32B command contiguously so `append_raw` enforces cmd_align atomically.
    // Slot 0 and slot 2 carry `base0` (static ECB + QMAN payload), slot 1 carries `base1` (dynamic HBM QMAN).
    // When base1 == base0, emit_update_recipe_base0 stays bit-identical [base0, base0, base0].
    uint8_t raw[sizeof(hdr) + 3u * sizeof(uint64_t)];
    std::memcpy(raw, &hdr, sizeof(hdr));
    std::memcpy(raw + sizeof(hdr) + 0u * sizeof(uint64_t), &base0, sizeof(base0));
    std::memcpy(raw + sizeof(hdr) + 1u * sizeof(uint64_t), &base1, sizeof(base1));
    std::memcpy(raw + sizeof(hdr) + 2u * sizeof(uint64_t), &base0, sizeof(base0));
    append_raw(raw, sizeof(raw));
}

void CommandStreamBuilder::emit_alloc_barrier_v2(uint8_t cg_index,
                                                 uint16_t target_value,
                                                 const uint8_t* eng_groups,
                                                 uint8_t num_groups,
                                                 bool alloc_so_set,
                                                 bool rel_so_set,
                                                 uint16_t watch_dog_sig_value,
                                                 bool b2b_exec_with_no_fence) {
    if (!eng_groups || num_groups == 0u || num_groups > 4u ||
        target_value > 0x3FFFu || watch_dog_sig_value > 0x7FFFu) {
        error_ = true;
        return;
    }
    SchedCmdAllocBarrierV2 cmd{};
    cmd.opcode = kOpAllocBarrierV2;
    cmd.comp_group_index = cg_index & 0x0Fu;
    cmd.target_value = target_value;
    cmd.allocate_so_set = alloc_so_set ? 1u : 0u;
    cmd.rel_so_set = rel_so_set ? 1u : 0u;
    cmd.b2b_exec_with_no_fence = b2b_exec_with_no_fence ? 1u : 0u;
    cmd.num_engine_group_type = num_groups;
    for (uint8_t i = 0; i < num_groups; ++i) {
        cmd.engine_group_type[i] = eng_groups[i];
    }
    cmd.watch_dog_sig_value = watch_dog_sig_value;
    append_raw(&cmd, sizeof(cmd));
}

void CommandStreamBuilder::emit_dispatch_ecb_v3(uint8_t engine_group_type,
                                                uint32_t dynamic_ecb_core_addr,
                                                uint16_t static_ecb_offset_chunks,
                                                bool single_static,
                                                bool single_dynamic,
                                                uint16_t static_ecb_eng_offset_chunks) {
    SchedCmdDispatchComputeEcbV3 cmd{};
    cmd.opcode = kOpDispatchComputeEcbListV3;
    cmd.engine_group_type = engine_group_type & 0x0Fu;
    cmd.single_static_chunk = single_static ? 1u : 0u;
    cmd.single_dynamic_chunk = single_dynamic ? 1u : 0u;
    cmd.static_ecb_list_offset = static_ecb_offset_chunks;
    cmd.static_ecb_list_eng_offset = static_ecb_eng_offset_chunks;
    cmd.dynamic_ecb_list_addr_256 = (dynamic_ecb_core_addr >> 8) & 0x00FFFFFFu;
    append_raw(&cmd, sizeof(cmd));
}

void CommandStreamBuilder::emit_dispatch_barrier(const uint8_t* eng_groups, uint8_t num_groups) {
    if (!eng_groups || num_groups == 0u || num_groups > 4u) {
        error_ = true;
        return;
    }
    SchedCmdDispatchBarrier cmd{};
    cmd.opcode = kOpDispatchBarrier;
    cmd.num_engine_group_type = num_groups;
    for (uint8_t i = 0; i < num_groups; ++i) {
        cmd.engine_group_type[i] = eng_groups[i];
    }
    append_raw(&cmd, sizeof(cmd));
}

void CommandStreamBuilder::emit_pdma_batch(uint8_t engine_group_type,
                                           SchedPdmaDir dir,
                                           const SchedPdmaTransferParams* xfers,
                                           uint8_t count,
                                           bool signal_to_cg,
                                           uint32_t pay_addr_or_cg,
                                           uint32_t pay_data,
                                           uint8_t workload_type,
                                           PdmaReductionOpt reduction) {
    if (!xfers || count == 0u || count > 4u) {
        error_ = true;
        return;
    }
    if (reduction.enabled && dir != kPdmaHost2Dev) {
        // Hardware constraint (Win #13): PDMA in-flight reduction is valid for H2D only.
        error_ = true;
        return;
    }
    SchedCmdPdmaBatchTransferHdr hdr{};
    hdr.opcode = kOpPdmaBatchTransfer;
    hdr.engine_group_type = engine_group_type & 0x0Fu;
    hdr.signal_to_cg = signal_to_cg ? 1u : 0u;
    hdr.workload_type = workload_type & 0x0Fu; // 0 = WITH_FRAGMENTATION, 1 = NO_FRAGMENTATION
    hdr.stream_ctxt_id = static_cast<uint32_t>(dir) & 0x03u;
    // Intel HCL invariant (hcl_packets.cpp:659): has_payload and signal_to_cg are mutually exclusive!
    hdr.has_payload = (!signal_to_cg && pay_addr_or_cg != 0u) ? 1u : 0u;
    hdr.batch_count = count & 0x07u;
    if (reduction.enabled) {
        hdr.reduction_ind   = 1u;
        hdr.reduction_op    = reduction.reduction_op & 0x03u;
        hdr.reduction_dtype = reduction.reduction_dtype & 0x0Fu;
    }
    hdr.pay_data = signal_to_cg ? 0u : pay_data;
    hdr.pay_addr = pay_addr_or_cg;
    // Assemble header + transfer params contiguously so `append_raw` never splits a batch
    // across a `cmd_align_` boundary (max 16 + 4*20 = 96 bytes).
    uint8_t raw[sizeof(hdr) + 4u * sizeof(SchedPdmaTransferParams)];
    const size_t total_bytes = sizeof(hdr) + static_cast<size_t>(count) * sizeof(SchedPdmaTransferParams);
    std::memcpy(raw, &hdr, sizeof(hdr));
    std::memcpy(raw + sizeof(hdr), xfers, static_cast<size_t>(count) * sizeof(SchedPdmaTransferParams));
    append_raw(raw, total_bytes);
}

void CommandStreamBuilder::emit_fence_wait(uint8_t fence_id, uint8_t target) {
    SchedCmdFenceWait cmd{};
    cmd.opcode = kOpFenceWait;
    cmd.fence_id = fence_id & 0x3Fu;
    cmd.target = target & 0x3Fu;
    append_raw(&cmd, sizeof(cmd));
}

void CommandStreamBuilder::emit_lbw_write(uint32_t dst_lbu_addr,
                                          uint32_t src_data,
                                          bool wait_fence,
                                          uint8_t fence_id,
                                          uint8_t target) {
    if ((dst_lbu_addr & 0xF0000000u) != 0xF0000000u) {
        error_ = true;
        return;
    }
    SchedCmdLbwWrite cmd{};
    cmd.opcode   = kOpLbwWrite;
    cmd.fence    = wait_fence ? 1u : 0u;
    cmd.fence_id = fence_id & 0x3Fu;
    cmd.target   = target & 0x3Fu;
    cmd.dst_addr = dst_lbu_addr;
    cmd.src_data = src_data;
    append_raw(&cmd, sizeof(cmd));
}

void CommandStreamBuilder::pad_to_256() {
    const size_t rem = buf_.size() % kCcbAlignBytes;
    if (rem == 0u) return;
    emit_nop_padding_bytes(kCcbAlignBytes - rem);
}

void EngineEcbBuilder::append_raw(const void* data, size_t len) {
    const auto* p = static_cast<const uint8_t*>(data);
    buf_.insert(buf_.end(), p, p + len);
}

void EngineEcbBuilder::emit_nop_raw(bool switch_cq, bool yield, uint32_t extra_dwords) {
    if (extra_dwords > 0x007FFFFFu) {
        error_ = true;
        return;
    }
    EngCmdNop cmd{};
    cmd.cmd_type = kEcbNop;
    cmd.yield = yield ? 1u : 0u;
    cmd.switch_cq = switch_cq ? 1u : 0u;
    cmd.padding = extra_dwords & 0x007FFFFFu;
    append_raw(&cmd, sizeof(cmd));
    if (extra_dwords > 0u) {
        buf_.insert(buf_.end(), static_cast<size_t>(extra_dwords) * 4u, 0u);
    }
}

void EngineEcbBuilder::ensure_chunk_fit(size_t cmd_bytes) {
    if (cmd_bytes == 0u || (cmd_bytes % 4u) != 0u || (buf_.size() % 4u) != 0u || cmd_bytes > kEcbChunkBytes) {
        error_ = true;
        return;
    }
    const size_t off_in_chunk = buf_.size() % kEcbChunkBytes;
    if (off_in_chunk == 0u) return;
    const size_t rem = kEcbChunkBytes - off_in_chunk;
    if (cmd_bytes > rem) {
        const uint32_t pad_dwords = static_cast<uint32_t>(rem / 4u);
        emit_nop_raw(false, false, (pad_dwords > 0u) ? (pad_dwords - 1u) : 0u);
    }
}

void EngineEcbBuilder::begin(bool topology_start) {
    buf_.clear();
    error_ = false;
    EngCmdListSize hdr{};
    hdr.cmd_type = kEcbListSize;
    hdr.topology_start = topology_start ? 1u : 0u;
    hdr.list_size = 0u; // patched in finish_256()
    append_raw(&hdr, sizeof(hdr));
}

void EngineEcbBuilder::emit_static_desc(uint8_t cpu_index,
                                        uint8_t addr_index,
                                        uint32_t addr_offset,
                                        uint16_t size_bytes,
                                        bool yield) {
    if (size_bytes == 0u || size_bytes > kMaxEngStaticDescBytes || addr_index > 7u) {
        error_ = true;
        return;
    }
    ensure_chunk_fit(sizeof(EngCmdStaticDescV2));
    if (error_) return;
    EngCmdStaticDescV2 cmd{};
    cmd.cmd_type = kEcbStaticDescV2;
    cmd.yield = yield ? 1u : 0u;
    cmd.reserved = yield ? 1u : 0u; // Matches Gaudi 2 1.24.2 Synapse static ECB encoding (0x35 on yield=1)
    cmd.cpu_index = cpu_index;
    cmd.size = size_bytes & 0x1FFFu;
    cmd.addr_index = addr_index & 0x07u;
    cmd.addr_offset = addr_offset;
    append_raw(&cmd, sizeof(cmd));
}

void EngineEcbBuilder::emit_sched_dma(uint8_t addr_index,
                                      uint32_t addr_offset,
                                      uint16_t size_bytes,
                                      uint16_t gc_ctxt_offset,
                                      bool yield) {
    if (size_bytes == 0u || size_bytes > 0x03FFu || gc_ctxt_offset > 0x3FFFu || addr_index > 7u) {
        error_ = true;
        return;
    }
    ensure_chunk_fit(sizeof(EngCmdSchedDma));
    if (error_) return;
    EngCmdSchedDma cmd{};
    cmd.cmd_type = kEcbSchedDma;
    cmd.yield = yield ? 1u : 0u;
    cmd.addr_index = addr_index & 0x07u;
    cmd.size = size_bytes & 0x03FFu;
    cmd.gc_ctxt_offset = gc_ctxt_offset & 0x3FFFu;
    cmd.addr_offset = addr_offset;
    append_raw(&cmd, sizeof(cmd));
}

void EngineEcbBuilder::emit_wd_fence_and_exec(uint8_t wd_ctxt_id, uint8_t dma_completion, bool yield) {
    ensure_chunk_fit(sizeof(EngCmdWdFenceAndExec));
    if (error_) return;
    EngCmdWdFenceAndExec cmd{};
    cmd.cmd_type = kEcbWdFenceAndExec;
    cmd.yield = yield ? 1u : 0u;
    cmd.dma_completion = dma_completion & 0x07u;
    cmd.wd_ctxt_id = wd_ctxt_id & 0x07u;
    append_raw(&cmd, sizeof(cmd));
}

void EngineEcbBuilder::emit_sfg(uint16_t sob_inc_value, bool switch_cq, bool yield) {
    if (sob_inc_value > 0x7FFFu) {
        error_ = true;
        return;
    }
    ensure_chunk_fit(sizeof(EngCmdSfg));
    if (error_) return;
    EngCmdSfg cmd{};
    cmd.cmd_type = kEcbSfg;
    cmd.yield = yield ? 1u : 0u;
    cmd.switch_cq = switch_cq ? 1u : 0u;
    cmd.sob_inc_value = sob_inc_value & 0x7FFFu;
    append_raw(&cmd, sizeof(cmd));
}

void EngineEcbBuilder::emit_nop(bool switch_cq, bool yield, uint32_t extra_dwords) {
    // Gaudi 2 Engine ARC commands cannot cross a 256 B DCCM chunk boundary.
    constexpr uint32_t kMaxExtraDwords =
        static_cast<uint32_t>((kEcbChunkBytes - sizeof(EngCmdNop)) / sizeof(uint32_t));
    if (extra_dwords > kMaxExtraDwords) {
        error_ = true;
        return;
    }
    const size_t total_bytes = sizeof(EngCmdNop) + static_cast<size_t>(extra_dwords) * 4u;
    ensure_chunk_fit(total_bytes);
    if (error_) return;
    emit_nop_raw(switch_cq, yield, extra_dwords);
}

void EngineEcbBuilder::finish_256() {
    if (buf_.size() < sizeof(EngCmdListSize) || (buf_.size() % 4u) != 0u) {
        error_ = true;
        return;
    }
    const size_t rem = buf_.size() % kEcbChunkBytes;
    if (rem != 0u) {
        const size_t pad_bytes = kEcbChunkBytes - rem;
        const uint32_t pad_dwords = static_cast<uint32_t>(pad_bytes / 4u);
        emit_nop_raw(false, false, (pad_dwords > 0u) ? (pad_dwords - 1u) : 0u);
    }
    if (buf_.size() > kMaxEngEcbListBytes) {
        error_ = true;
        return;
    }
    EngCmdListSize hdr{};
    std::memcpy(&hdr, buf_.data(), sizeof(hdr));
    hdr.list_size = static_cast<uint32_t>(buf_.size()) & 0x00FFFFFFu;
    std::memcpy(buf_.data(), &hdr, sizeof(hdr));
}

void EngineEcbBuilder::pad_to_chunks(uint32_t target_chunks) {
    finish_256();
    if (error_) return;
    const size_t target_bytes = static_cast<size_t>(target_chunks) * kEcbChunkBytes;
    if (target_bytes > kMaxEngEcbListBytes) {
        error_ = true;
        return;
    }
    while (buf_.size() < target_bytes && !error_) {
        emit_nop_raw(false, false, (kEcbChunkBytes / 4u) - 1u);
    }
    if (!error_) {
        EngCmdListSize hdr{};
        std::memcpy(&hdr, buf_.data(), sizeof(hdr));
        hdr.list_size = static_cast<uint32_t>(buf_.size()) & 0x00FFFFFFu;
        std::memcpy(buf_.data(), &hdr, sizeof(hdr));
    }
}

void append_qman_wreg_bulk(std::vector<uint8_t>& out,
                           uint16_t reg_offset,
                           const void* data,
                           uint16_t num_qwords,
                           bool swtc) {
    QmanPacketWregBulkHdr hdr{};
    hdr.size64 = num_qwords;
    hdr.reg_offset = reg_offset;
    hdr.opcode = kQmanWregBulk;
    hdr.swtc = swtc ? 1u : 0u;
    hdr.msg_barrier = 1u;
    const auto* hp = reinterpret_cast<const uint8_t*>(&hdr);
    out.insert(out.end(), hp, hp + sizeof(hdr));
    const auto* dp = static_cast<const uint8_t*>(data);
    out.insert(out.end(), dp, dp + static_cast<size_t>(num_qwords) * 8u);
}

void append_qman_wreg32(std::vector<uint8_t>& out,
                        uint16_t reg_offset,
                        uint32_t value,
                        bool swtc) {
    QmanPacketWreg32 pkt{};
    pkt.value = value;
    pkt.reg_offset = reg_offset;
    pkt.opcode = kQmanWreg32;
    pkt.swtc = swtc ? 1u : 0u;
    pkt.msg_barrier = 1u;
    const auto* pp = reinterpret_cast<const uint8_t*>(&pkt);
    out.insert(out.end(), pp, pp + sizeof(pkt));
}

void append_qman_msg_long(std::vector<uint8_t>& out,
                          uint64_t addr,
                          uint32_t value,
                          bool eng_barrier,
                          bool msg_barrier,
                          bool swtc) {
    QmanPacketMsgLong pkt{};
    pkt.value = value;
    pkt.opcode = kQmanMsgLong;
    pkt.eng_barrier = eng_barrier ? 1u : 0u;
    pkt.swtc = swtc ? 1u : 0u;
    pkt.msg_barrier = msg_barrier ? 1u : 0u;
    pkt.addr = addr;
    const auto* pp = reinterpret_cast<const uint8_t*>(&pkt);
    out.insert(out.end(), pp, pp + sizeof(pkt));
}

void append_qman_fence(std::vector<uint8_t>& out,
                       uint8_t fence_id,
                       uint8_t target_val,
                       uint8_t dec_val,
                       bool eng_barrier,
                       bool msg_barrier,
                       bool swtc) {
    QmanPacketFence pkt{};
    pkt.dec_val = dec_val & 0x0Fu;
    pkt.target_val = target_val;
    pkt.id = fence_id & 0x03u;
    pkt.opcode = kQmanFence;
    pkt.eng_barrier = eng_barrier ? 1u : 0u;
    pkt.swtc = swtc ? 1u : 0u;
    pkt.msg_barrier = msg_barrier ? 1u : 0u;
    const auto* pp = reinterpret_cast<const uint8_t*>(&pkt);
    out.insert(out.end(), pp, pp + sizeof(pkt));
}

void append_qman_nop(std::vector<uint8_t>& out,
                     bool eng_barrier,
                     bool msg_barrier,
                     bool swtc) {
    QmanPacketNop pkt{};
    pkt.opcode = kQmanNop;
    pkt.eng_barrier = eng_barrier ? 1u : 0u;
    pkt.swtc = swtc ? 1u : 0u;
    pkt.msg_barrier = msg_barrier ? 1u : 0u;
    const auto* pp = reinterpret_cast<const uint8_t*>(&pkt);
    out.insert(out.end(), pp, pp + sizeof(pkt));
}

} // namespace ge
