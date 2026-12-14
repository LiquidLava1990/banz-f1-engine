/* SPDX-License-Identifier: Apache-2.0
 * Shared Host <-> Gaudi 2 MME Engine ARC Path B ABI (v5, fw_v1.7 "ARC Turbo" = fw_v1.6 v5-only + mid-wave sync).
 * fw_v1.7 keeps the fw_v1.6 wire ABI byte-for-byte; its only additions are 2 private DCCM bytes for
 * the T1 cached CQ4 consumer index (BANZ_ARC_DCCM_CACHED_CI_VA / BANZ_ARC_DCCM_CI_VALID_VA).
 * fw_v1.6 accepts ONLY ABI v5 (112 B, 0x70 B) with V5_DYN_PATCH and stride mode; ABI v4 (96 B) and
 * v3 (80 B) layouts stay defined for host tooling and fail-closed tests only.
 * fw_v1.6 repurposes BanzMoeCtrlBlockV5 +0x6c (v5_reserved) as mid_wave_cfg (0 = fw_v1.5 behavior):
 *   [12:0] mid_sob_id, [13] MID_SIGNAL, [14] MID_WAIT, [22:15] mid_split_slot (1..255), [31:23] MUST be 0.
 * fw_v1.5 adds two opt-in ctrl flag bits (WAVE_LOOP, EVEN_ODD; unknown to fw_v1.4, which rejects
 * them fail-closed) so ONE 8-byte op9 per engine per wave loops over every slot in firmware, plus
 * a hoisted banz_validate_ctrl() that runs only on a ctrl cache miss.
 * Carried over from fw_v1.4:
 *   1) Expanded 8-entry DCCM CQ4 staging ring (8 x 64 B = 512 B @ 0x80002400..0x800025ff, CQ4 cap = 8).
 *   2) DCCM-cached 32-byte tier_tbl[4] (4 x 8 B @ 0x80002300..0x8000231f) fetched once per wave
 *      instead of synchronous HBM Aux-DMA ch3 on every m_tier transition.
 *   3) Fast pow2 / 3*pow2 / ctz-accelerated 64-bit stride address math (zero forbidden DSP insns).
 *   4) Fast trailing empty-slot jump across current 256B DCCM Static ECB chunk in V5_EARLY_NOOP mode.
 *   5) Even/Odd 2-MME independent wave cache support (Engine 1 starting at slot 1).
 */
#ifndef BANZ_ARC_ABI_V5_H
#define BANZ_ARC_ABI_V5_H

#include <stddef.h>
#include <stdint.h>

#define BANZ_ARC_ABI_VERSION          5u
#define BANZ_ARC_ABI_VERSION_V4       4u
#define BANZ_ARC_ABI_VERSION_V3       3u
#define BANZ_ARC_CTRL_SIZE_V5         112u
#define BANZ_ARC_CTRL_SIZE_V4         96u
#define BANZ_ARC_CTRL_SIZE_V3         80u

/* Verified free DCCM memory regions inside [0x80002200..0x80002600) (stock .bss ends < 0x800020ec). */
#define BANZ_ARC_CAVE_VA              0x40006000u
#define BANZ_ARC_DCCM_TELEM_VA        0x80002200u  /* 52 B BanzArcTelem (0x2200..0x2233) */
#define BANZ_ARC_DCCM_CACHE_META_VA   0x80002234u  /* 12 B ctrl+burst cache meta + dma_fatal@0x223c (0x2234..0x223f) */
#define BANZ_ARC_DCCM_CTRL_CACHE_VA   0x80002240u  /* 112 B cached BanzMoeCtrlBlockV5 (0x2240..0x22af) */
#define BANZ_ARC_DCCM_EID_BURST_VA    0x800022b0u  /* 64 B eid_burst[16] (v3/v4/v5-early), OR in v5-dyn: 32B eid[8] */
#define BANZ_ARC_DCCM_META_BURST_VA   0x800022c0u  /* Legacy v1.2b alias (0x22c0..0x22cf) */
#define BANZ_ARC_DCCM_DYN_CFG_VA      0x800022d0u  /* 32 B v5-dyn cached BanzV5DynBase (0x22d0..0x22ef) */
#define BANZ_ARC_DCCM_TBL_SCRATCH_VA  0x800022f0u  /* 8 B sync DMA scratch (legacy tbl / active_slots) */
#define BANZ_ARC_DCCM_V5_STATE_VA     0x800022f8u  /* 8 B BanzV5WaveState (0x22f8..0x22ff) */
#define BANZ_ARC_DCCM_TIER_TBL_VA     0x80002300u  /* 32 B cached BanzV5TierEntry[4] (0x2300..0x231f) */
#define BANZ_ARC_DCCM_TIER_TBL_OFF    0x00002300u
/* fw_v1.5: 1 B wave-loop "in progress" flag in the free gap 0x80002320..0x800023ff. Needed because a
 * 256-slot wave can yield AT slot 255, which collides with the cur_slot idle sentinel 0xFF. */
#define BANZ_ARC_DCCM_WAVE_RUN_VA     0x80002320u
/* fw_v1.6: 1 B "MID_WAIT already polled this wave" flag (cleared with WAVE_RUN by one 16-bit store)
 * and 1 B "MME SyncObject DW0 restore pending" flag (survives cache invalidation on purpose so the
 * very next CQ4 packet of ANY path writes DW0 = BANZ_MME_SO_DW0_IDLE). */
#define BANZ_ARC_DCCM_MID_WAITED_VA   0x80002321u
#define BANZ_ARC_DCCM_MID_PEND_VA     0x80002322u
/* fw_v1.7 T1: cached lagging CQ4 consumer index (low 4 bits) + its valid flag, read and written as ONE
 * 16-bit halfword (valid lives in the high byte). Cleared on op9 entry and by banz_invalidate_caches(). */
#define BANZ_ARC_DCCM_CACHED_CI_VA    0x80002324u
#define BANZ_ARC_DCCM_CI_VALID_VA     0x80002325u
#define BANZ_ARC_DCCM_PKT_RING_VA     0x80002400u  /* 512 B (8 x 64 B) Static CQ4 QMAN packet ring (0x2400..0x25ff) */
#define BANZ_ARC_DCCM_PKT_RING_OFF    0x00002400u
#define BANZ_ARC_DCCM_PKT_RING_SLOTS  8u
#define BANZ_ARC_DCCM_CQ4_CAP         8u
#define BANZ_ARC_DCCM_GUARD_LO        0x80002200u
#define BANZ_ARC_DCCM_GUARD_HI        0x80002600u  /* exclusive upper bound of our DCCM slice */
#define BANZ_ARC_EID_BURST_SLOTS      16u
#define BANZ_ARC_V5_DYN_BURST_SLOTS   4u
#define BANZ_ARC_V5_PACKED_BURST_SLOTS 8u

#define BANZ_ARC_HBM_TELEM_VA         0x4003c000u
#define BANZ_ARC_HBM_TELEM_OFF        0x0003c000u

#define BANZ_ARC_V0_MAGIC             0xB4125001u
#define BANZ_ARC_V1_MAGIC             0xB4125002u

/* Unused Gaudi 2 Static ECB opcode (stock uses 0, 1, 5, 8; 9..15 are free). */
#define ECB_CMD_BANZ_MOE_EXEC         9u

/* Bit positions inside BanzEngCmdMoeExec word0. */
#define BANZ_MOE_W0_YIELD_BIT         (1u << 4)
#define BANZ_MOE_W0_SWTC_BIT          (1u << 5)
#define BANZ_MOE_W0_INTER_EB_BIT      (1u << 6)
#define BANZ_MOE_W0_WAIT_SOB_BIT      (1u << 7)

/* Allowed BanzMoeCtrlBlock.flags bits (unknown bits rejected fail-closed). */
#define BANZ_MOE_CTRL_FLAG_TELEM          (1u << 0)  /* V3/V4/V5: write telemetry to HBM 0x4003c000 */
#define BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP  (1u << 1)  /* V5 only: skip NULL_DESC 0x83FF on slot >= active_slots */
#define BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH   (1u << 2)  /* V5 only: enable per-slot m_tier + dynamic A/C patching */
#define BANZ_MOE_CTRL_FLAG_V5_DYN_PACKED  (1u << 3)  /* fw_v1.3+: 8-slot single-DMA packed (eid:10,tier:2,force:1,row:15) */
#define BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP   (1u << 4)  /* fw_v1.5: ONE op9 per engine loops over all wave slots */
#define BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD    (1u << 5)  /* fw_v1.5: wave loop step 2 (eng 0 even, eng 1 odd); needs WAVE_LOOP */
#define BANZ_MOE_CTRL_FLAGS_V5_MASK       (BANZ_MOE_CTRL_FLAG_TELEM | \
                                           BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP | \
                                           BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH | \
                                           BANZ_MOE_CTRL_FLAG_V5_DYN_PACKED | \
                                           BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP | \
                                           BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD)

/* fw_v1.6 mid_wave_cfg (BanzMoeCtrlBlockV5 +0x6c) bit layout. Nonzero requires V5_WAVE_LOOP, at least
 * one of SIGNAL / WAIT, mid_split_slot >= 1, and bits [31:23] == 0 (all fail-closed on ctrl miss).
 * The 13-bit mid_sob_id field cannot exceed BANZ_ARC_MAX_SOB_ID (8191) by construction. */
#define BANZ_V5_MID_CFG_SOB_MASK      0x00001FFFu
#define BANZ_V5_MID_CFG_SIGNAL_BIT    (1u << 13)
#define BANZ_V5_MID_CFG_WAIT_BIT      (1u << 14)
#define BANZ_V5_MID_CFG_SPLIT_SHIFT   15u
#define BANZ_V5_MID_CFG_SPLIT_MASK    0xFFu
#define BANZ_V5_MID_CFG_RSVD_MASK     0xFF800000u
#define BANZ_V5_PACK_MID_CFG(sob_id, split, sig, wait) \
    (((uint32_t)(sob_id) & BANZ_V5_MID_CFG_SOB_MASK) | \
     (((uint32_t)(split) & BANZ_V5_MID_CFG_SPLIT_MASK) << BANZ_V5_MID_CFG_SPLIT_SHIFT) | \
     ((sig) ? BANZ_V5_MID_CFG_SIGNAL_BIT : 0u) | ((wait) ? BANZ_V5_MID_CFG_WAIT_BIT : 0u))

/* Gaudi 2 MME descriptor SyncObject registers (desc dw[80], dw[81] at 0xB008 + 4*idx, see
 * engine/src/native_mme_desc.cpp kDwSyncObjBase/kSyncDw0Store and hw_direct_scal.cpp patched[80..82]). */
#define BANZ_MME_SO_DW0_REG           0xB148u
#define BANZ_MME_SO_ADDR0_REG         0xB14Cu
#define BANZ_MME_SO_DW0_SIGNAL        0x0001BF7Fu  /* signalEn0 = 1 */
#define BANZ_MME_SO_DW0_IDLE          0x0001BF3Fu  /* signalEn0 = 0 */

/* fw_v1.5 wave-loop resume cursor (BanzV5WaveState.cur_slot @ 0x800022ff): idle / unstarted sentinel. */
#define BANZ_V5_CUR_SLOT_IDLE             0xFFu

/* Per-slot metadata bit layout (legacy ABI v5 uncompressed format). */
#define BANZ_V5_SLOT_META_TIER_MASK   0x00000003u
#define BANZ_V5_SLOT_META_RSVD_MASK   0xFE0000FCu
#define BANZ_V5_SLOT_FLAG_FORCE_TMPL  (1u << 24)
#define BANZ_V5_PACK_SLOT_META(tier, row_off, flags) \
    (((uint32_t)(tier) & 3u) | (((uint32_t)(row_off) & 0xFFFFu) << 8) | ((uint32_t)(flags) & BANZ_V5_SLOT_FLAG_FORCE_TMPL))

/* fw_v1.3+ packed 32-bit slot entry (expert_ids_core_addr when V5_DYN_PATCH is set, slot_meta_core_addr==0):
 *   [9:0]   = expert_id (0..1021; 0x3FF = NULL_DESC sentinel)
 *   [11:10] = m_tier (0..3)
 *   [12]    = force_tmpl (1 bit)
 *   [27:13] = row_off (0..32767)
 *   [31:28] = reserved (MUST be 0)
 */
#define BANZ_V5_PACKED_EID_MASK       0x000003FFu
#define BANZ_V5_PACKED_NULL_EID       0x000003FFu
#define BANZ_V5_PACKED_MAX_EXPERTS    1022u
#define BANZ_V5_PACKED_FORCE_BIT      (1u << 12)
#define BANZ_V5_PACKED_RSVD_MASK      0xF0000000u
#define BANZ_V5_PACK_SLOT_PACKED(eid, tier, row_off, force_tmpl) \
    (((uint32_t)(eid) & 0x3FFu) | (((uint32_t)(tier) & 3u) << 10) | \
     (((uint32_t)(force_tmpl) & 1u) << 12) | (((uint32_t)(row_off) & 0x7FFFu) << 13))
#define BANZ_V5_MAX_TIERS             4u
#define BANZ_V5_MAX_TIER_QMAN_BYTES   2048u
#define BANZ_V5_MAX_ROW_STRIDE        0x01000000u  /* 16 MiB max per-row stride */

/* Hard firmware validation bounds (Audit P0-4, P0-5, P0-6). */
#define BANZ_ARC_MAX_EXPERTS          1024u
#define BANZ_ARC_MAX_SLOTS            256u
#define BANZ_ARC_MAX_SOB_DCORE        3u
#define BANZ_ARC_MAX_SOB_ID           8191u  /* Gaudi 2: 8192 SOBs/DCORE (max offset 0x7FFC < 0x200000) */
#define BANZ_ARC_MAX_SOB_TARGET       32767u
#define BANZ_ARC_CORE_ADDR_MIN_GLOBAL 0x40000000u
#define BANZ_ARC_CORE_ADDR_MAX_GLOBAL 0x7FFFFFFFu

/* Hardcoded Gaudi 2 MME_CTRL_LO_CMD commit words (NEVER host-overridable). */
#define BANZ_MME_CMD_ACTIVE_HARDCODED 0x000003FFu
#define BANZ_MME_CMD_NULL_HARDCODED   0x000083FFu

/* Gaudi 2 ARC direct LBW Sync Manager SOB base (verified against HBM[0x3a3dc] table). */
#define BANZ_GAUDI2_SM_SOB_BASE       0xF4100000u
/* Same SOB as seen by an MME SyncObject so0Addr (low 32 bits of the global CFG address, the form
 * hw_direct_scal.cpp sob_lbu32() stamps): ARC LBW 0xF0000000 + off == global 0x1000007FF8000000 + off,
 * so the low 32 bits are BANZ_GAUDI2_SM_SOB_BASE + 0x08000000 (DCORE1 0xF4300000 <-> 0xFC300000). */
#define BANZ_GAUDI2_SM_SOB_LBU32_BASE 0xFC100000u

/* Finite cycle-counter & iteration deadlines (well under 1500 ms host watchdog). */
#define BANZ_DMA_TIMEOUT_ITERS        2000000u
#define BANZ_DMA_TIMEOUT_CYCLES       200000000u  /* ~200 ms @ 1 GHz */
#define BANZ_SOB_TIMEOUT_ITERS        4000000u
#define BANZ_SOB_TIMEOUT_CYCLES       400000000u  /* ~400 ms @ 1 GHz */

/* Error codes recorded in BanzArcTelem.err_code. */
#define BANZ_ERR_OK                   0u
#define BANZ_ERR_DMA_TIMEOUT          1u
#define BANZ_ERR_INVALID_INPUT        2u
#define BANZ_ERR_SOB_TIMEOUT          3u
#define BANZ_ERR_WEIGHT_VA_OOB        4u

/* 8-byte Static ECB command (same size as EngCmdStaticDescV2; never straddles 256B chunk). */
typedef struct BanzEngCmdMoeExec {
    uint32_t word0;           /* [3:0]=9, [4]=yield, [5]=swtc, [6]=inter_eb, [7]=wait_sob, [15:8]=cpu_index, [23:16]=slot_idx, [31:24]=wave_epoch */
    uint32_t ctrl_core_addr;  /* 8B-aligned 32-bit ARC core_address inside [hbm_min_core_addr..hbm_max_core_addr] */
} BanzEngCmdMoeExec;

/* Exact 96-byte (0x60) ABI v4 control block (100% compatible with fw_v1.2a). */
typedef struct BanzMoeCtrlBlockV4 {
    uint32_t abi_version;          /* +0x00: 4 (v4) or 3 (v3) */
    uint32_t struct_size;          /* +0x04: 96 (0x60) for v4, 80 (0x50) for v3 */
    uint32_t expert_ids_core_addr; /* +0x08: 8B-aligned core_address of int32_t/uint32_t expert_ids[num_slots] */
    uint32_t expert_tbl_core_addr; /* +0x0c: 8B-aligned core_address of uint64_t expert_addr_tbl[num_experts] (when expert_stride==0) */
    uint32_t num_experts;          /* +0x10: 1..1024; 0xFFFFFFFF -> NULL_DESC, >= num_experts -> NULL_DESC (err_code=2) */
    uint32_t num_slots;            /* +0x14: 1..256; slot_idx >= num_slots fails closed (err_code=2) */
    uint32_t hbm_min_core_addr;    /* +0x18: inclusive lower bound of allowed hbm_shared core window (>= 0x40000000) */
    uint32_t hbm_max_core_addr;    /* +0x1c: inclusive upper bound of allowed hbm_shared core window (<= 0x7FFFFFFF) */
    uint8_t  sob_dcore;            /* +0x20: 0..3 (DCORE SM index) */
    uint8_t  wait_sob;             /* +0x21: 0 or 1 (MUST be 1 when ECB W0_WAIT_SOB_BIT is set) */
    uint16_t sob_id;               /* +0x22: 0..8191 */
    uint16_t sob_target;           /* +0x24: 0..32767 (15-bit wrap-safe target) */
    uint16_t flags;                /* +0x26: BANZ_MOE_CTRL_FLAG_TELEM (unknown bits rejected) */
    uint32_t wave_nonce;           /* +0x28: host-supplied wave nonce (echoed to telemetry) */
    uint32_t reserved0;            /* +0x2c: MUST be 0 */
    int64_t  delta_b[2];           /* +0x30..0x3f: signed per-engine byte offset for cpu_id 0 and 1 */
    uint64_t b_min_va;             /* +0x40..0x47: optional inclusive lower bound for eff_b (0 with b_max_va==0 disables) */
    uint64_t b_max_va;             /* +0x48..0x4f: optional inclusive upper bound for eff_b (0 with b_min_va==0 disables) */
    uint64_t b_base_va;            /* +0x50..0x57: base HBM VA of contiguous expert weight tensor (required when expert_stride!=0) */
    uint64_t expert_stride;        /* +0x58..0x5f: byte stride between experts (0 = legacy table DMA mode; !=0 = zero-DMA stride math) */
} BanzMoeCtrlBlockV4;

/* Exact 112-byte (0x70) ABI v5 control block in hbm_shared (+0x00..+0x5f bit-identical to V4). */
typedef struct BanzMoeCtrlBlockV5 {
    uint32_t abi_version;            /* +0x00: 5 (v5), 4 (v4), or 3 (v3) */
    uint32_t struct_size;            /* +0x04: 112 (0x70) for v5, 96 (0x60) for v4, 80 (0x50) for v3 */
    uint32_t expert_ids_core_addr;   /* +0x08: 8B-aligned core_address of int32_t/uint32_t expert_ids[num_slots] */
    uint32_t expert_tbl_core_addr;   /* +0x0c: 8B-aligned core_address of uint64_t expert_addr_tbl[num_experts] (when expert_stride==0) */
    uint32_t num_experts;            /* +0x10: 1..1024 */
    uint32_t num_slots;              /* +0x14: 1..256 */
    uint32_t hbm_min_core_addr;      /* +0x18: inclusive lower bound (>= 0x40000000) */
    uint32_t hbm_max_core_addr;      /* +0x1c: inclusive upper bound (<= 0x7FFFFFFF) */
    uint8_t  sob_dcore;              /* +0x20: 0..3 */
    uint8_t  wait_sob;               /* +0x21: 0 or 1 */
    uint16_t sob_id;                 /* +0x22: 0..8191 */
    uint16_t sob_target;             /* +0x24: 0..32767 */
    uint16_t flags;                  /* +0x26: TELEM | V5_EARLY_NOOP | V5_DYN_PATCH | V5_DYN_PACKED */
    uint32_t wave_nonce;             /* +0x28: host-supplied wave nonce */
    uint32_t reserved0;              /* +0x2c: MUST be 0 */
    int64_t  delta_b[2];             /* +0x30..0x3f: signed per-engine byte offset for cpu_id 0 and 1 */
    uint64_t b_min_va;               /* +0x40..0x47: optional inclusive lower bound for eff_b */
    uint64_t b_max_va;               /* +0x48..0x4f: optional inclusive upper bound for eff_b */
    uint64_t b_base_va;              /* +0x50..0x57: base HBM VA of contiguous expert weight tensor */
    uint64_t expert_stride;          /* +0x58..0x5f: byte stride between experts */
    /* ABI v5 extension (+0x60..+0x6f, 16 bytes; zeroed in DCCM when abi_version <= 4): */
    uint32_t active_slots_core_addr; /* +0x60: 0 = disabled; else 8B-aligned core_addr of uint32_t active_slots (clamped [0..num_slots]) */
    uint32_t slot_meta_core_addr;    /* +0x64: 0 = disabled; else 8B-aligned core_addr of uint32_t slot_meta[num_slots] */
    uint32_t dyn_cfg_core_addr;      /* +0x68: 0 = disabled; else 8B-aligned core_addr of 32B BanzV5DynBase (requires V5_DYN_PATCH) */
    union {
        uint32_t mid_wave_cfg;       /* +0x6c: fw_v1.6 mid-wave MME signal / wait config (0 = disabled) */
        uint32_t v5_reserved;        /* +0x6c: fw_v1.5 name (MUST be 0 for fw_v1.5) */
    };
} BanzMoeCtrlBlockV5;

typedef BanzMoeCtrlBlockV5 BanzMoeCtrlBlock;

/* 32-byte (0x20) V5 dynamic A/C + tier template descriptor config cached in DCCM 0x800022d0..0x800022ef. */
typedef struct BanzV5DynBase {
    uint64_t a_base_va;          /* +0x00: 8B-aligned base VA of A activation buffer (0 = disable A/C patch) */
    uint64_t c_base_va;          /* +0x08: 8B-aligned base VA of C output buffer (Cout0 & Cout1; must be non-zero iff a_base_va!=0) */
    uint32_t a_row_stride;       /* +0x10: 8B-aligned bytes per row of A (<= 16 MiB) */
    uint32_t c_row_stride;       /* +0x14: 8B-aligned bytes per row of C (<= 16 MiB) */
    uint32_t tier_tbl_core_addr; /* +0x18: 0 = disable tier template push; else 8B-aligned core_addr of BanzV5TierEntry[4] (32 B) */
    uint32_t tier_va_hi;         /* +0x1c: upper 32 bits of pre-baked HBM tier template QMAN buffers */
} BanzV5DynBase;

/* 8-byte pre-baked HBM QMAN template entry for m_tier in {0..3} (M={1,2,4,8}). */
typedef struct BanzV5TierEntry {
    uint32_t qman_va_lo;         /* +0x00: 8B-aligned low 32 bits of HBM QMAN template VA (combined with tier_va_hi) */
    uint32_t qman_bytes;         /* +0x04: 8B-aligned byte length in [8..2048] (ZERO writes to 0xB004!) */
} BanzV5TierEntry;

/* 32-byte Variant 0 trampoline telemetry block @ DCCM 0x80002200 & uncached HBM 0x4003c000. */
typedef struct BanzArcV0Telem {
    uint32_t magic;                /* +0x00: 0xB4125001 */
    uint32_t total_calls;          /* +0x04: ACP Cmd 2 dispatch count */
    uint32_t cpu_id;               /* +0x08: engine cpu_id (0 or 1) */
    uint32_t stock_va;             /* +0x0c: 0x4000480c */
    uint32_t stat_ecb_dccm_base;   /* +0x10: runtime [0x4003a278] (512 B double-buf) */
    uint32_t dyn_ecb_dccm_base;    /* +0x14: runtime [0x4003a294] (512 B double-buf) */
    uint32_t acp_queue_dccm_base;  /* +0x18: runtime [0x4003a360] */
    uint32_t acp_queue_size;       /* +0x1c: runtime [0x4003a364] */
} BanzArcV0Telem;

/* 52-byte Variant 1.4 telemetry block @ DCCM 0x80002200 & uncached HBM 0x4003c000 (bit-identical layout to fw_v1.2a/v1.3). */
typedef struct BanzArcTelem {
    uint32_t magic;                /* +0x00: 0xB4125002 */
    uint32_t total_calls;          /* +0x04: total op9 commands handled for this cpu_id */
    uint32_t active_swaps;         /* +0x08: active expert MME commits (0x000003FF) */
    uint32_t null_descs;           /* +0x0c: NULL_DESC commits or V5 early-stop skips */
    uint32_t sob_waits;            /* +0x10: completed bounded SOB waits */
    uint32_t last_eid;             /* +0x14: last observed expert_id */
    uint32_t cpu_id;               /* +0x18: engine cpu_id (0 or 1) */
    uint32_t err_code;             /* +0x1c: 0=OK, 1=DMA_TIMEOUT, 2=INVALID_INPUT, 3=SOB_TIMEOUT, 4=WEIGHT_VA_OOB */
    uint32_t wave_nonce;           /* +0x20: last validated BanzMoeCtrlBlock.wave_nonce */
    uint32_t cache_hits;           /* +0x24: DCCM ctrl-block cache hits */
    uint32_t stat_ecb_dccm_base;   /* +0x28: runtime [0x4003a278] */
    uint32_t acp_queue_dccm_base;  /* +0x2c: runtime [0x4003a360] */
    uint32_t dma_reads;            /* +0x30: cumulative Aux DMA ch3 reads triggered by op9 */
} BanzArcTelem;

#ifdef __cplusplus
static_assert(sizeof(BanzEngCmdMoeExec)  == 8,   "BanzEngCmdMoeExec must be 8 B");
static_assert(sizeof(BanzMoeCtrlBlockV4) == 96,  "BanzMoeCtrlBlockV4 must be 96 B");
static_assert(sizeof(BanzMoeCtrlBlockV5) == 112, "BanzMoeCtrlBlockV5 must be 112 B");
static_assert(sizeof(BanzV5DynBase)      == 32,  "BanzV5DynBase must be 32 B");
static_assert(sizeof(BanzV5TierEntry)    == 8,   "BanzV5TierEntry must be 8 B");
static_assert(offsetof(BanzMoeCtrlBlockV5, b_base_va)              == 0x50, "b_base_va offset must be 0x50");
static_assert(offsetof(BanzMoeCtrlBlockV5, expert_stride)          == 0x58, "expert_stride offset must be 0x58");
static_assert(offsetof(BanzMoeCtrlBlockV5, active_slots_core_addr) == 0x60, "active_slots_core_addr offset must be 0x60");
static_assert(offsetof(BanzMoeCtrlBlockV5, slot_meta_core_addr)    == 0x64, "slot_meta_core_addr offset must be 0x64");
static_assert(offsetof(BanzMoeCtrlBlockV5, dyn_cfg_core_addr)      == 0x68, "dyn_cfg_core_addr offset must be 0x68");
static_assert(offsetof(BanzMoeCtrlBlockV5, v5_reserved)            == 0x6c, "v5_reserved offset must be 0x6c");
static_assert(sizeof(BanzArcV0Telem)     == 32,  "BanzArcV0Telem must be 32 B");
static_assert(sizeof(BanzArcTelem)       == 52,  "BanzArcTelem must be 52 B");
static_assert(BANZ_ARC_DCCM_TELEM_VA + sizeof(BanzArcTelem) <= BANZ_ARC_DCCM_CACHE_META_VA, "DCCM telem/meta overlap");
static_assert(BANZ_ARC_DCCM_CTRL_CACHE_VA + sizeof(BanzMoeCtrlBlockV5) <= BANZ_ARC_DCCM_EID_BURST_VA, "DCCM ctrl/burst overlap");
static_assert(BANZ_ARC_DCCM_EID_BURST_VA + (BANZ_ARC_EID_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_TBL_SCRATCH_VA, "DCCM burst/tbl overlap");
static_assert(BANZ_ARC_DCCM_EID_BURST_VA + (BANZ_ARC_V5_DYN_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_META_BURST_VA, "DCCM dyn eid/meta overlap");
static_assert(BANZ_ARC_DCCM_META_BURST_VA + (BANZ_ARC_V5_DYN_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_DYN_CFG_VA, "DCCM dyn meta/cfg overlap");
static_assert(BANZ_ARC_DCCM_DYN_CFG_VA + sizeof(BanzV5DynBase) <= BANZ_ARC_DCCM_TBL_SCRATCH_VA, "DCCM dyn cfg/tbl overlap");
static_assert(BANZ_ARC_DCCM_TBL_SCRATCH_VA + 8u <= BANZ_ARC_DCCM_V5_STATE_VA, "DCCM tbl/v5state overlap");
static_assert(BANZ_ARC_DCCM_V5_STATE_VA + 8u <= BANZ_ARC_DCCM_TIER_TBL_VA, "DCCM v5state/tier_tbl overlap");
static_assert(BANZ_ARC_DCCM_TIER_TBL_VA + (BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry)) <= BANZ_ARC_DCCM_PKT_RING_VA, "DCCM tier_tbl/ring overlap");
static_assert(BANZ_ARC_DCCM_TIER_TBL_VA + (BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry)) <= BANZ_ARC_DCCM_WAVE_RUN_VA &&
              BANZ_ARC_DCCM_WAVE_RUN_VA + 1u <= BANZ_ARC_DCCM_PKT_RING_VA, "DCCM wave_run overlaps tier_tbl/ring");
static_assert(BANZ_ARC_DCCM_PKT_RING_VA + (BANZ_ARC_DCCM_PKT_RING_SLOTS * 64u) <= BANZ_ARC_DCCM_GUARD_HI, "DCCM ring/guard overlap");
#else
_Static_assert(sizeof(BanzEngCmdMoeExec)  == 8,   "BanzEngCmdMoeExec must be 8 B");
_Static_assert(sizeof(BanzMoeCtrlBlockV4) == 96,  "BanzMoeCtrlBlockV4 must be 96 B");
_Static_assert(sizeof(BanzMoeCtrlBlockV5) == 112, "BanzMoeCtrlBlockV5 must be 112 B");
_Static_assert(sizeof(BanzV5DynBase)      == 32,  "BanzV5DynBase must be 32 B");
_Static_assert(sizeof(BanzV5TierEntry)    == 8,   "BanzV5TierEntry must be 8 B");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, b_base_va)              == 0x50, "b_base_va offset must be 0x50");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, expert_stride)          == 0x58, "expert_stride offset must be 0x58");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, active_slots_core_addr) == 0x60, "active_slots_core_addr offset must be 0x60");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, slot_meta_core_addr)    == 0x64, "slot_meta_core_addr offset must be 0x64");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, dyn_cfg_core_addr)      == 0x68, "dyn_cfg_core_addr offset must be 0x68");
_Static_assert(offsetof(BanzMoeCtrlBlockV5, v5_reserved)            == 0x6c, "v5_reserved offset must be 0x6c");
_Static_assert(sizeof(BanzArcV0Telem)     == 32,  "BanzArcV0Telem must be 32 B");
_Static_assert(sizeof(BanzArcTelem)       == 52,  "BanzArcTelem must be 52 B");
_Static_assert(BANZ_ARC_DCCM_TELEM_VA + sizeof(BanzArcTelem) <= BANZ_ARC_DCCM_CACHE_META_VA, "DCCM telem/meta overlap");
_Static_assert(BANZ_ARC_DCCM_CTRL_CACHE_VA + sizeof(BanzMoeCtrlBlockV5) <= BANZ_ARC_DCCM_EID_BURST_VA, "DCCM ctrl/burst overlap");
_Static_assert(BANZ_ARC_DCCM_EID_BURST_VA + (BANZ_ARC_EID_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_TBL_SCRATCH_VA, "DCCM burst/tbl overlap");
_Static_assert(BANZ_ARC_DCCM_EID_BURST_VA + (BANZ_ARC_V5_DYN_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_META_BURST_VA, "DCCM dyn eid/meta overlap");
_Static_assert(BANZ_ARC_DCCM_META_BURST_VA + (BANZ_ARC_V5_DYN_BURST_SLOTS * 4u) <= BANZ_ARC_DCCM_DYN_CFG_VA, "DCCM dyn meta/cfg overlap");
_Static_assert(BANZ_ARC_DCCM_DYN_CFG_VA + sizeof(BanzV5DynBase) <= BANZ_ARC_DCCM_TBL_SCRATCH_VA, "DCCM dyn cfg/tbl overlap");
_Static_assert(BANZ_ARC_DCCM_TBL_SCRATCH_VA + 8u <= BANZ_ARC_DCCM_V5_STATE_VA, "DCCM tbl/v5state overlap");
_Static_assert(BANZ_ARC_DCCM_V5_STATE_VA + 8u <= BANZ_ARC_DCCM_TIER_TBL_VA, "DCCM v5state/tier_tbl overlap");
_Static_assert(BANZ_ARC_DCCM_TIER_TBL_VA + (BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry)) <= BANZ_ARC_DCCM_PKT_RING_VA, "DCCM tier_tbl/ring overlap");
_Static_assert(BANZ_ARC_DCCM_TIER_TBL_VA + (BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry)) <= BANZ_ARC_DCCM_WAVE_RUN_VA &&
               BANZ_ARC_DCCM_WAVE_RUN_VA + 1u <= BANZ_ARC_DCCM_PKT_RING_VA, "DCCM wave_run overlaps tier_tbl/ring");
_Static_assert(BANZ_ARC_DCCM_PKT_RING_VA + (BANZ_ARC_DCCM_PKT_RING_SLOTS * 64u) <= BANZ_ARC_DCCM_GUARD_HI, "DCCM ring/guard overlap");
_Static_assert(BANZ_ARC_DCCM_MID_WAITED_VA == BANZ_ARC_DCCM_WAVE_RUN_VA + 1u &&
               BANZ_ARC_DCCM_MID_PEND_VA + 1u <= BANZ_ARC_DCCM_PKT_RING_VA, "DCCM mid-wave flags overlap");
_Static_assert(BANZ_ARC_DCCM_CACHED_CI_VA > BANZ_ARC_DCCM_MID_PEND_VA &&
               (BANZ_ARC_DCCM_CACHED_CI_VA & 1u) == 0u &&
               BANZ_ARC_DCCM_CI_VALID_VA == BANZ_ARC_DCCM_CACHED_CI_VA + 1u &&
               BANZ_ARC_DCCM_CI_VALID_VA + 1u <= BANZ_ARC_DCCM_PKT_RING_VA,
               "fw_v1.7 T1 cached CI halfword must be aligned, after mid_pend and before the ring");
_Static_assert(BANZ_ARC_DCCM_CQ4_CAP < 16u, "T1 mod-16 lagging-CI math needs CQ4 cap < 16");
_Static_assert(BANZ_V5_MID_CFG_SOB_MASK == BANZ_ARC_MAX_SOB_ID, "13-bit mid_sob_id must cover exactly 0..8191");
_Static_assert((BANZ_V5_MID_CFG_SOB_MASK | BANZ_V5_MID_CFG_SIGNAL_BIT | BANZ_V5_MID_CFG_WAIT_BIT |
                (BANZ_V5_MID_CFG_SPLIT_MASK << BANZ_V5_MID_CFG_SPLIT_SHIFT)) == ~BANZ_V5_MID_CFG_RSVD_MASK,
               "mid_wave_cfg fields must tile bits [22:0] exactly");
#endif

#endif /* BANZ_ARC_ABI_V5_H */
