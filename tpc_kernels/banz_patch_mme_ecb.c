// SPDX-License-Identifier: Apache-2.0
// Banz F1 Engine: Clean-Room Gaudi 2 TPC-C On-Card Dynamic Wave MME ECB Patcher (Item #16).
//
// Patches a compiled Gaudi 2 MME Static ECB image in HBM IN-PLACE before the hardware SOB
// fence releases MME QMAN: ZERO host round-trip, ZERO custom ARC firmware, works for Qwen4
// (E=256), GLM-5.3 (E=288), and any future Unified Runner MoE model.
//
// For each MME descriptor patch record `p in [0, num_patches)`:
//   - Reads `slot_idx = patch_records[0, p]`, `eid = expert_ids[slot_idx]`.
//   - Active slot (`slot_idx < num_slots` AND `0 <= eid < num_experts`):
//       1) Loads startup-pinned 64-bit expert base VA `{lo, hi}` from `expert_addr_tbl[0..1, eid]`.
//       2) Adds optional 64-bit per-activation byte delta `{delta_b_lo, delta_b_hi}` with carry.
//       3) Writes `baseAddrLowB` (reg 0xB020) and `baseAddrHighB` (reg 0xB024) directly to HBM
//          via uncached `s_u32_st_g(..., SW_L0CS)` when `off_b_lo_dw` and `off_b_hi_dw` are in bounds.
//       4) Restores `active_ctrl_dw` (e.g. `MME_CTRL_LO_CMD = 0x000003FFu`, `NULL_DESC = 0`) into
//          `ecb_buf[off_ctrl_dw]` so any slot skipped on a prior token re-activates cleanly.
//   - Skipped/empty slot (`eid < 0`) OR fail-closed out-of-bounds (`slot_idx >= num_slots` OR
//     `eid >= num_experts`):
//       - Writes hardware `NULL_DESC` (`null_ctrl_dw`, e.g. `0x000083FFu` = bit 15 of
//         `MME_CTRL_LO_CMD`, reg 0xB004) into `ecb_buf[off_ctrl_dw]` so Gaudi 2 MME skips all
//         AGU/EU/WBC work cleanly in hardware without stalling the graph.
//       - NEVER reads out-of-bounds from `expert_ids` or `expert_addr_tbl` and NEVER writes
//         unvalidated addresses into `ecb_buf`.
//
// Special sentinel `0xFFFFFFFFu` (`BANZ_PATCH_SKIP_OFF`):
//   - If `off_b_lo_dw >= ecb_num_dwords` or `off_b_hi_dw >= ecb_num_dwords`: skips B-addr write.
//   - If `off_ctrl_dw >= ecb_num_dwords`: skips ctrl/NULL_DESC write (supports pure 64-bit pointer
//     patching for per-expert FP8 block-scale address tables or TPC ECB tensor descriptors).
//
// ELF invariants (verified via readelf + objdump):
//   - `.tpc_metadata[4] == 0x00` (0 SFU LUTs; full VLM unlocked; Direct-SCAL safe)
//   - `.rodata == 0` bytes
//   - `.text < 64 KiB`
//   - `VRF_SPILLS = 0`, `SLM_SPILLS = 0`, `LUT_OPS = 0`
//
// Tensor ABI (4 tensors):
//   Tensor 0 (`expert_ids`):      INT32  [num_slots]      chosen expert ID per wave slot (-1 = skip)
//   Tensor 1 (`expert_addr_tbl`): UINT32 [2, num_experts] row e = {va_lo, va_hi}
//   Tensor 2 (`patch_records`):   UINT32 [8, num_patches] row p = {slot_idx, off_b_lo_dw,
//                                                         off_b_hi_dw, off_ctrl_dw, active_ctrl_dw,
//                                                         null_ctrl_dw, delta_b_lo, delta_b_hi}
//   Tensor 3 (`ecb_buf`):         UINT32 [ecb_num_dwords] raw HBM MME ECB image patched in-place
//
// SRF ABI (4 scalar arguments):
//   SRF 0 (`num_patches`):    int  total patch records (>= 1)
//   SRF 1 (`num_slots`):      int  total wave slots in `expert_ids` (>= 1)
//   SRF 2 (`num_experts`):    int  total pinned experts in `expert_addr_tbl` (>= 1)
//   SRF 3 (`ecb_num_dwords`): int  dword capacity of `ecb_buf` (>= 1; strict bounds check)
//
// Index space:
//   dim 0 = patch record index `p` in `[0, num_patches)` (1 TPC for small waves or up to 24 TPCs).
//
// Compile:
//   /opt/habanalabs/bin/tpc-clang -march=gaudi2 -O2 -Wall -Wextra -Werror \
//       -c banz_patch_mme_ecb.c -o banz_patch_mme_ecb.o

void main(tensor expert_ids,
          tensor expert_addr_tbl,
          tensor patch_records,
          tensor ecb_buf,
          int num_patches,
          int num_slots,
          int num_experts,
          int ecb_num_dwords) {
  // Fail-closed scalar & tensor dimension checks.
  if (num_patches <= 0 || num_slots <= 0 || num_experts <= 0 || ecb_num_dwords <= 0) {
    return;
  }

  const unsigned int u_patches    = (unsigned int)num_patches;
  const unsigned int u_slots      = (unsigned int)num_slots;
  const unsigned int u_experts    = (unsigned int)num_experts;
  const unsigned int u_ecb_dwords = (unsigned int)ecb_num_dwords;

  if (get_dim_size(expert_ids, 0) < u_slots ||
      get_dim_size(expert_addr_tbl, 0) < 2u ||
      get_dim_size(expert_addr_tbl, 1) < u_experts ||
      get_dim_size(patch_records, 0) < 8u ||
      get_dim_size(patch_records, 1) < u_patches ||
      get_dim_size(ecb_buf, 0) < u_ecb_dwords) {
    return;
  }

  const int5 beg = get_index_space_offset();
  const int5 end = beg + get_index_space_size();
  const int p_begin = s_i32_max(beg[0], 0);
  const int p_end   = s_i32_min(end[0], num_patches);
  if (p_begin >= p_end) {
    return;
  }

  #pragma clang loop unroll(disable)
  for (int p = p_begin; p < p_end; ++p) {
    // Load read-only patch record row `p` via L0-cached global loads (1 cache line per 32B record).
    const unsigned int slot_idx =
        s_u32_ld_g(gen_addr((int5){0, p, 0, 0, 0}, patch_records), 0);
    const unsigned int off_b_lo =
        s_u32_ld_g(gen_addr((int5){1, p, 0, 0, 0}, patch_records), 0);
    const unsigned int off_b_hi =
        s_u32_ld_g(gen_addr((int5){2, p, 0, 0, 0}, patch_records), 0);
    const unsigned int off_ctrl =
        s_u32_ld_g(gen_addr((int5){3, p, 0, 0, 0}, patch_records), 0);
    const unsigned int active_ctrl =
        s_u32_ld_g(gen_addr((int5){4, p, 0, 0, 0}, patch_records), 0);
    const unsigned int null_ctrl =
        s_u32_ld_g(gen_addr((int5){5, p, 0, 0, 0}, patch_records), 0);

    int eid = -1;
    if (slot_idx < u_slots) {
      eid = s_i32_ld_g(gen_addr((int5){(int)slot_idx, 0, 0, 0, 0}, expert_ids), 0);
    }

    if (eid >= 0 && (unsigned int)eid < u_experts) {
      // Active wave slot: patch 64-bit BASE_ADDR_B (plus optional per-activation delta)
      // and restore active MME_CTRL_LO_CMD (NULL_DESC = 0).
      if (off_b_lo < u_ecb_dwords && off_b_hi < u_ecb_dwords) {
        const unsigned int base_lo =
            s_u32_ld_g(gen_addr((int5){0, eid, 0, 0, 0}, expert_addr_tbl), 0);
        const unsigned int base_hi =
            s_u32_ld_g(gen_addr((int5){1, eid, 0, 0, 0}, expert_addr_tbl), 0);
        const unsigned int delta_lo =
            s_u32_ld_g(gen_addr((int5){6, p, 0, 0, 0}, patch_records), 0);
        const unsigned int delta_hi =
            s_u32_ld_g(gen_addr((int5){7, p, 0, 0, 0}, patch_records), 0);

        const unsigned int eff_lo = base_lo + delta_lo;
        const unsigned int carry  = (eff_lo < base_lo) ? 1u : 0u;
        const unsigned int eff_hi = base_hi + delta_hi + carry;

        s_u32_st_g(gen_addr((int5){(int)off_b_lo, 0, 0, 0, 0}, ecb_buf), eff_lo, SW_L0CS);
        s_u32_st_g(gen_addr((int5){(int)off_b_hi, 0, 0, 0, 0}, ecb_buf), eff_hi, SW_L0CS);
      }

      if (off_ctrl < u_ecb_dwords) {
        s_u32_st_g(gen_addr((int5){(int)off_ctrl, 0, 0, 0, 0}, ecb_buf), active_ctrl, SW_L0CS);
      }
    } else {
      // Skipped/empty slot (eid < 0) OR fail-closed OOB (eid >= num_experts / slot_idx >= num_slots):
      // assert hardware NULL_DESC in MME_CTRL_LO_CMD so MME skips math cleanly without stalling.
      if (off_ctrl < u_ecb_dwords) {
        s_u32_st_g(gen_addr((int5){(int)off_ctrl, 0, 0, 0, 0}, ecb_buf), null_ctrl, SW_L0CS);
      }
    }
  }
}
