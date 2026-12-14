/* SPDX-License-Identifier: Apache-2.0
 * Variant 1.7 (fw_v1.7 "ARC Turbo", ABI v5): Gaudi 2 MME Engine ARC On-Card MoE Pointer-Swap + NULL_DESC 0x83FF.
 * Keeps ALL of fw_v1.6 (F5 v5-only slim, F1 pre-SOB prologue, F4 mid-wave signal / wait) and adds three
 * per-slot ARC cycle cuts that leave every CQ4 push, yield and telemetry word bit-exact vs fw_v1.6:
 *   T1) Zero-LBW-poll CQ4 space check: a lagging CQ4 consumer index is cached in DCCM 0x80002324 (valid
 *       flag 0x80002325). While the cached ring still shows room, banz_cq4_has_space() does ZERO LBW
 *       reads; only when it looks full does it read BOTH IFIFO_CI (cons[1]) and CQ_CTL_CI_4 and cache
 *       the more lagging one. Both CIs only advance toward prod, so the cache never overestimates space.
 *       The cache is dropped on every op9 entry (stock code may push CQ4 between invocations) and by
 *       banz_invalidate_caches().
 *   T2) Power-of-2 stride fast path in banz_add_scaled_u64(): 5-step binary-search shift, ZERO mpy /
 *       mac / ffs / fls, ZERO libgcc; exact overflow-safe shift-add fallback for every other stride.
 *   T3) The CQ4 producer index lives in a register across the whole wave loop (ONE ctx[13] load per
 *       op9 invocation); banz_push_static_cq_raw() still writes ctx[13] on every push and returns it.
 * Size trim (fail-closed, same pushes and telemetry): a main WAIT_SOB timeout now reuses
 * banz_fail_inval_tail(), so it also drops the DCCM caches exactly like a MID_WAIT timeout.
 */
#include "banz_arc_abi_v5.h"

/* Stock Gaudi 2 eng_mme_cmpt.bin fixed runtime context addresses (verified in DISASM_MAP.md). */
#define STOCK_CPU_ID_ADDR           0x4003a005u
#define STOCK_ENG_CTX_BASE          0x4003a018u  /* r20 */
#define STOCK_CH3_PENDING_CNT_ADDR  0x4003a0e8u  /* [r20 + 208] uint8_t stock pending ch3 DMA count */
#define STOCK_STAT_ECB_BASE_ADDR    0x4003a278u  /* [r20 + 152*4] */
#define STOCK_ACP_QUEUE_BASE_ADDR   0x4003a360u  /* [r22 + 164] */
#define STOCK_CH3_TAG_RING_ADDR     0x4003a304u  /* [r22 + 72] uint32_t[16] stock pending ch3 tag bits */
#define STOCK_CH3_RING_CONS_ADDR    0x4003a344u  /* [r22 + 136] uint32_t stock ch3 ring consumer idx */
#define STOCK_CQ_CONS_BASE          0x80000428u  /* r17 */
#define STOCK_CQ4_CTL_CI_ADDR       0xF4A0A888u  /* Gaudi 2 local-QMAN LBW mmMME_QM_CQ_CTL_CI_4 (offset 0x888) */
#define STOCK_DMA_STATE_BASE        0x800020a0u  /* r23 / gp */

/* QMAN WREG_32 / WREG_BULK / NOP packet upper-word encodings (opcode in [28:24], reg in [23:8]). */
#define QMAN_WREG_BULK_COUT1_MB0    0x02B00800u  /* WREG_BULK @ MME_BASE_ADDR_COUT1_LO (0xB008), MB=0 */
#define QMAN_WREG32_B_LO            0x01B02000u  /* MME_BASE_ADDR_B_LO (0xB020), MB=0 */
#define QMAN_WREG32_B_HI            0x01B02400u  /* MME_BASE_ADDR_B_HI (0xB024), MB=0 */
#define QMAN_WREG32_SO_DW0          (0x01000000u | (BANZ_MME_SO_DW0_REG << 8))   /* 0x01B14800, MB=0 */
#define QMAN_WREG32_SO_ADDR0        (0x01000000u | (BANZ_MME_SO_ADDR0_REG << 8)) /* 0x01B14C00, MB=0 */
#define QMAN_WREG32_CMD_MB          0x81B00400u  /* MME_CTRL_LO_CMD    (0xB004), MB=1 */
#define QMAN_NOP_EB_MB              0xAA000000u  /* NOP(EB=1, MB=1) */
#define QMAN_NOP_EB_SWTC_MB         0xEA000000u  /* NOP(EB=1, SWTC=1, MB=1) */

#define BANZ_DMA_OK                 0u
#define BANZ_DMA_BUSY               1u
#define BANZ_DMA_TIMEOUT            2u

/* Packed telemetry flags passed to banz_record_telem. */
#define TELEM_BIT_ACTIVE            (1u << 0)
#define TELEM_BIT_NULL              (1u << 1)
#define TELEM_BIT_SOB_WAIT          (1u << 2)
#define TELEM_BIT_CACHE_HIT         (1u << 3)

/* Packed fail-tail flags for 2-arg tail-callable banz_fail_inval_tail (tbits telemetry lives in [3:0]). */
#define FAIL_FLAG_CTRL_NONCE        (1u << 12)
#define FAIL_FLAG_SCRATCH_EID       (1u << 13)
#define FAIL_PACK(err, tb, flg)     (((err) & 0xFu) | (((tb) & 0xFu) << 4) | (flg))

/* banz_emit_cmd() fourth argument (all values fit in 6-bit ARC u6 immediates 0..63 -> ZERO limm words!):
 * [1:0] command kind (0=none, 1=ACTIVE 0x03FF, 2=NULL 0x83FF), [4]=SIG, [5]=LAST (shared with tbits[5:4]). */
#define EMIT_CMD_ACTIVE             1u
#define EMIT_CMD_NULL               2u
#define EMIT_MODE_SIG               (1u << 4)  /* 16: this slot carries the mid-wave SyncObject signal */
#define EMIT_MODE_LAST              (1u << 5)  /* 32: this slot may carry the terminal SWTC / INTER_EB NOP */
#define EMIT_MODE_MASK              (EMIT_MODE_SIG | EMIT_MODE_LAST)

/* T1 cached-CI halfword: bits [3:0] lagging CQ4 consumer index, bit 8 (byte 0x80002325) valid. */
#define CI_CACHE_VALID              0x100u

typedef struct BanzCtrlCacheMeta {
    uint8_t  valid;           /* +0x00 (0x80002234): 1 iff cached ctrl block is valid */
    uint8_t  burst_valid;     /* +0x01 (0x80002235): 1 iff eid8 burst is valid for current ctrl/epoch */
    uint8_t  burst_base_slot; /* +0x02 (0x80002236): base slot index cached in eid8 */
    uint8_t  cached_epoch;    /* +0x03 (0x80002237): cached op9 word0[31:24] wave_epoch (P2-1) */
    uint32_t ctrl_core_addr;  /* +0x04 (0x80002238): cached BanzMoeCtrlBlock core_address */
    uint32_t dma_fatal;       /* +0x08 (0x8000223c): sticky fatal flag on Aux DMA timeout (P2-2) */
} BanzCtrlCacheMeta;

typedef struct BanzV5WaveState {
    uint16_t active_slots;    /* +0x00 (0x800022f8): clamped [0..num_slots] active slot limit */
    uint8_t  active_valid;    /* +0x02 (0x800022fa): 1 iff active_slots is cached for current wave/SOB */
    uint8_t  last_tier;       /* +0x03 (0x800022fb): 0..3 last pushed m_tier, 0xFF = none */
    uint8_t  dyn_valid;       /* +0x04 (0x800022fc): 1 iff BanzV5DynBase is cached for current wave */
    uint8_t  tier_valid;      /* +0x05 (0x800022fd): 1 iff tier_tbl[4] is cached in DCCM 0x80002300 */
    uint8_t  last_slot;       /* +0x06 (0x800022fe): last completed slot index in wave (0xFF = none) */
    uint8_t  cur_slot;        /* +0x07 (0x800022ff): wave-loop resume slot, 0xFF = idle */
} BanzV5WaveState;

/* Unified 256-byte DCCM control/cache slice @ 0x80002200..0x800022ff (layout identical to fw_v1.6). */
typedef struct BanzDccmSlice {
    BanzArcTelem      telem;        /* +0x00..+0x33 (0x80002200..0x80002233) */
    BanzCtrlCacheMeta cmeta;        /* +0x34..+0x3f (0x80002234..0x8000223f, dma_fatal@+0x3c) */
    BanzMoeCtrlBlock  ctrl;         /* +0x40..+0xaf (0x80002240..0x800022af) */
    uint32_t          eid8[8];      /* +0xb0..+0xcf (8-slot packed eid burst) */
    BanzV5DynBase     dyn;          /* +0xd0..+0xef (32 B base/tier cfg) */
    uint32_t          scratch8[2];  /* +0xf0..+0xf7 (0x800022f0..0x800022f7) */
    BanzV5WaveState   v5s;          /* +0xf8..+0xff (0x800022f8..0x800022ff) */
} BanzDccmSlice;

_Static_assert(sizeof(BanzDccmSlice) == 256, "BanzDccmSlice must be exactly 256 B");
_Static_assert(offsetof(BanzDccmSlice, cmeta) == 0x34, "cmeta @ 0x80002234");
_Static_assert(offsetof(BanzDccmSlice, cmeta) + offsetof(BanzCtrlCacheMeta, dma_fatal) == 0x3c,
               "cmeta.dma_fatal @ 0x8000223c");
_Static_assert(offsetof(BanzDccmSlice, ctrl) == 0x40, "ctrl @ 0x80002240");
_Static_assert(offsetof(BanzDccmSlice, eid8) == 0xb0, "eid_burst @ 0x800022b0");
_Static_assert(offsetof(BanzDccmSlice, dyn) == 0xd0, "dyn_cfg @ 0x800022d0");
_Static_assert(offsetof(BanzDccmSlice, scratch8) == 0xf0, "scratch8 @ 0x800022f0");
_Static_assert(offsetof(BanzDccmSlice, v5s) == 0xf8, "v5s @ 0x800022f8");
_Static_assert(BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD == (1u << 5), "wave loop step math assumes EVEN_ODD == bit 5");
_Static_assert(BANZ_ARC_DCCM_CI_VALID_VA == BANZ_ARC_DCCM_CACHED_CI_VA + 1u && CI_CACHE_VALID == 0x100u,
               "T1 valid flag is the high byte of the little-endian cached-CI halfword");

#define BANZ_DCCM_U8(dc, va)  (*((volatile uint8_t *)(dc) + ((va) - BANZ_ARC_DCCM_TELEM_VA)))
#define BANZ_DCCM_U16(dc, va) \
    (*(volatile uint16_t *)(volatile void *)((volatile uint8_t *)(dc) + ((va) - BANZ_ARC_DCCM_TELEM_VA)))
/* wave_run @ 0x80002320 (1 = a yielded wave resumes at v5s.cur_slot), mid_waited @ 0x80002321. */
#define BANZ_WAVE_RUN(dc)     BANZ_DCCM_U8(dc, BANZ_ARC_DCCM_WAVE_RUN_VA)
#define BANZ_WAVE_RUN16(dc)   BANZ_DCCM_U16(dc, BANZ_ARC_DCCM_WAVE_RUN_VA)
#define BANZ_MID_WAITED(dc)   BANZ_DCCM_U8(dc, BANZ_ARC_DCCM_MID_WAITED_VA)
#define BANZ_MID_PEND(dc)     BANZ_DCCM_U8(dc, BANZ_ARC_DCCM_MID_PEND_VA)
/* T1 cached_ci @ 0x80002324 + ci_valid @ 0x80002325 as one halfword. */
#define BANZ_CI16(dc)         BANZ_DCCM_U16(dc, BANZ_ARC_DCCM_CACHED_CI_VA)

#ifdef BANZ_HOST_SIM
#include "banz_host_sim_hooks.h"
#else
#define BANZ_MEM_PTR(type, addr) ((volatile type *)(addr))
#define BANZ_SIM_POW2_HIT()      ((void)0)

static inline uint32_t arc_ld_di(uint32_t addr) {
    uint32_t val;
    __asm__ volatile ("ld.di %0, [%1]" : "=r"(val) : "r"(addr) : "memory");
    return val;
}

static inline void arc_st_di(uint32_t addr, uint32_t val) {
    __asm__ volatile ("st.di %0, [%1]" :: "r"(val), "r"(addr) : "memory");
}

static inline uint32_t arc_lr_count0(void) {
    uint32_t val;
    __asm__ volatile ("lr %0, [0x21]" : "=r"(val));
    return val;
}

static inline uint32_t arc_lr_dma_status(void) {
    uint32_t val;
    __asm__ volatile ("lr %0, [0xd20]" : "=r"(val));
    return val;
}

static inline void arc_sr_dma_clear(uint32_t bits) {
    __asm__ volatile ("sr %0, [0xd40]" :: "r"(bits) : "memory");
}

static inline __attribute__((always_inline)) void banz_trigger_aux_dma_ch3(uint32_t src_core_addr,
                                            uint32_t dst_dccm_addr,
                                            uint32_t bytes) {
    uint32_t ch = 3u;
    __asm__ volatile (
        "sr %0, [0xd01]\n\t"
        "sr %1, [0xd02]\n\t"
        "sr %2, [0xd04]\n\t"
        "sr %3, [0xd07]\n\t"
        :
        : "r"(ch), "r"(src_core_addr), "r"(dst_dccm_addr), "r"(bytes)
        : "memory"
    );
}
#endif

#define BANZ_DC()        BANZ_MEM_PTR(BanzDccmSlice, BANZ_ARC_DCCM_TELEM_VA)
/* Stock CQ4 producer index ctx[13] (HBM 0x4003a04c). */
#define BANZ_CTX_PROD()  (BANZ_MEM_PTR(uint32_t, STOCK_ENG_CTX_BASE)[13])

/* Overflow-free 64-bit base + stride * factor (ZERO mpy / mac / ffs / fls, ZERO libgcc).
 * T2: a power-of-2 stride below 4 GiB takes a 5-step binary-search shift; all others shift-add. */
static __attribute__((noinline, optimize("Os"))) uint64_t banz_add_scaled_u64(uint64_t base,
                                                              uint64_t stride,
                                                              uint32_t factor) {
    if (stride == 0ULL) {
        return base;
    }
    uint32_t s32 = (uint32_t)stride;
    if ((stride >> 32) == 0ULL && (s32 & (s32 - 1u)) == 0u) {
        BANZ_SIM_POW2_HIT();
        uint32_t sh = 0u;
        for (uint32_t w = 16u; w != 0u; w >>= 1) {
            if ((s32 >> w) != 0u) {
                s32 >>= w;
                sh  += w;
            }
        }
        /* factor << sh as 64 bits without a variable 64-bit shift: hi = factor >> (32 - sh), sh in 0..31. */
        uint64_t off = ((uint64_t)((factor >> 1) >> (31u - sh)) << 32) | (uint64_t)(factor << sh);
        uint64_t r   = base + off;
        return (r < base) ? 0ULL : r;
    }
    uint64_t acc = base;
    uint64_t cur = stride;
    uint32_t f   = factor;
    while (f != 0u) {
        if ((f & 1u) != 0u) {
            uint64_t nxt = acc + cur;
            if (nxt < acc) {
                return 0ULL;
            }
            acc = nxt;
        }
        f >>= 1;
        if (f != 0u) {
            if ((cur >> 63) != 0ULL) {
                return 0ULL;
            }
            cur <<= 1;
        }
    }
    return acc;
}

#ifdef BANZ_HOST_SIM
uint64_t banz_sim_add_scaled_u64(uint64_t base, uint64_t stride, uint32_t factor) {
    return banz_add_scaled_u64(base, stride, factor);
}
#endif

/* Overflow-free check that 8B-aligned [addr, addr + len - 1] lies inside [lo, hi] (0-stack leaf). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_aligned_range_ok(uint32_t addr,
                                                                uint32_t len,
                                                                uint32_t lo,
                                                                uint32_t hi) {
    if ((addr & 7u) != 0u || len == 0u || lo > hi || addr < lo || addr > hi) {
        return 0u;
    }
    return ((len - 1u) <= (hi - addr)) ? 1u : 0u;
}

/* Shorthand range check against validated ctrl [hbm_min_core_addr, hbm_max_core_addr] (0-stack tail). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_ctrl_range_ok(uint32_t addr, uint32_t len) {
    volatile const BanzDccmSlice *dc = BANZ_DC();
    return banz_aligned_range_ok(addr, len, dc->ctrl.hbm_min_core_addr, dc->ctrl.hbm_max_core_addr);
}

/* Clears ctrl/burst/wave caches and wave_run + mid_waited (mid_pend survives; T1 CI cleared on op9 entry & wave end). */
static __attribute__((noinline, optimize("Os"))) void banz_invalidate_caches(volatile BanzDccmSlice *dc) {
    *(volatile uint16_t *)(volatile void *)&dc->cmeta.valid = 0u;
    volatile uint32_t *v5w = (volatile uint32_t *)(volatile void *)&dc->v5s;
    v5w[0] = 0xFF000000u; /* active_slots=0, active_valid=0, last_tier=0xFF */
    v5w[1] = 0xFFFF0000u; /* dyn_valid=0, tier_valid=0, last_slot=0xFF, cur_slot=0xFF */
    BANZ_WAVE_RUN16(dc) = 0u;
}

/* Record telemetry to DCCM 0x80002200 and mirror 13 dwords to uncached HBM 0x4003c000 (leaf, returns 0 for tail-call). */
static __attribute__((noinline, noipa, optimize("Os"))) uint32_t banz_record_telem(uint32_t tbits,
                                                            uint32_t eid_u32,
                                                            uint32_t err_code,
                                                            uint32_t wave_nonce) {
    volatile BanzArcTelem *td = &BANZ_DC()->telem;
    if ((tbits & TELEM_BIT_CACHE_HIT) != 0u && err_code == BANZ_ERR_OK && td->err_code != BANZ_ERR_OK) {
        err_code = td->err_code;
    }
    td->magic               = BANZ_ARC_V1_MAGIC;
    td->total_calls        += 1u;
    td->active_swaps       += (tbits & 1u);
    td->null_descs         += ((tbits >> 1) & 1u);
    td->sob_waits          += ((tbits >> 2) & 1u);
    td->last_eid            = eid_u32;
    td->cpu_id              = *BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR);
    td->err_code            = err_code;
    td->wave_nonce          = wave_nonce;
    td->cache_hits         += ((tbits >> 3) & 1u);
    td->stat_ecb_dccm_base  = *BANZ_MEM_PTR(uint32_t, STOCK_STAT_ECB_BASE_ADDR);
    td->acp_queue_dccm_base = *BANZ_MEM_PTR(uint32_t, STOCK_ACP_QUEUE_BASE_ADDR);

    volatile uint32_t *tw = (volatile uint32_t *)td;
    uint32_t hp = BANZ_ARC_HBM_TELEM_VA;
    uint32_t rem = sizeof(BanzArcTelem) >> 2;
    do {
        arc_st_di(hp, *tw++);
        hp += 4u;
    } while (--rem != 0u);
    return 0u;
}

/* T1 Static CQ4 space check for `need` entries at producer `prod` (0-stack leaf).
 * Fast path: the DCCM-cached lagging CI still shows room -> 1 with ZERO LBW reads.
 * Slow path: read BOTH IFIFO_CI (cons[1]) and CQ_CTL_CI_4, cache the MORE lagging one (largest used
 * count), and answer exactly the fw_v1.6 predicate max(used_sw, used_hw) <= CAP - need. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_cq4_has_space(uint32_t prod, uint32_t need) {
    volatile uint16_t *ci16 = &BANZ_CI16(BANZ_DC());
    uint32_t lim = BANZ_ARC_DCCM_CQ4_CAP - need;
    uint32_t cc  = *ci16;
    if (cc >= CI_CACHE_VALID && ((prod - cc) & 0xFu) <= lim) {
        return 1u;
    }
    uint32_t used    = (prod - BANZ_MEM_PTR(uint32_t, STOCK_CQ_CONS_BASE)[1]) & 0xFu;
    uint32_t used_hw = (prod - arc_ld_di(STOCK_CQ4_CTL_CI_ADDR)) & 0xFu;
    if (used_hw > used) {
        used = used_hw;
    }
    *ci16 = (uint16_t)(((prod - used) & 0xFu) | CI_CACHE_VALID);
    return (used <= lim) ? 1u : 0u;
}

/* Push any 64-bit QMAN buffer (DCCM or HBM) onto Static CQ4; returns the new producer (0-stack leaf). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_push_static_cq_raw(uint32_t prod,
                                                                  uint32_t ptr_hi,
                                                                  uint32_t ptr_lo,
                                                                  uint32_t bytes) {
    volatile uint32_t *ctx = BANZ_MEM_PTR(uint32_t, STOCK_ENG_CTX_BASE);
    uint32_t cq_ptr_hi = ctx[5];

    arc_st_di(cq_ptr_hi, ptr_hi);
    arc_st_di(ctx[4],    ptr_lo);
    arc_st_di(ctx[6],    bytes);
    arc_st_di(ctx[7],    0u);
    arc_st_di(cq_ptr_hi, ctx[23]);
    prod = (prod + 1u) & 0xFu;
    ctx[13] = prod;
    return prod;
}

static inline uint32_t banz_ring_off(uint32_t p) {
    return BANZ_ARC_DCCM_PKT_RING_OFF + ((p & (BANZ_ARC_DCCM_PKT_RING_SLOTS - 1u)) << 6);
}

/* Single CQ4 packet builder for EVERY path: appends to the ring slot of producer `prod`, after the n
 * dwords already pre-filled there, [SO_ADDR0 + SO_DW0(SIGNAL) | SO_DW0(IDLE) restore] [CMD]
 * [NOP(EB[,SWTC])] and pushes it. A SIGNAL slot never carries the NOP; when it is also the LAST slot
 * a second 8/16 B packet [SO_DW0(IDLE)] [NOP] follows at the next producer (CQ4 space pre-checked).
 * Returns the producer after all pushes (T3). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_emit_cmd(uint32_t prod, uint32_t w0,
                                                        uint32_t n, uint32_t cm) {
    for (;;) {
        volatile BanzDccmSlice *dc = BANZ_DC();
        uint32_t ring_off = banz_ring_off(prod);
        volatile uint32_t *pkt = BANZ_MEM_PTR(uint32_t, 0x80000000u + ring_off);
        if ((cm & EMIT_MODE_SIG) != 0u) {
            pkt[n]     = BANZ_GAUDI2_SM_SOB_LBU32_BASE + ((uint32_t)dc->ctrl.sob_dcore << 21) +
                         ((dc->ctrl.mid_wave_cfg & BANZ_V5_MID_CFG_SOB_MASK) << 2);
            pkt[n + 1] = QMAN_WREG32_SO_ADDR0;
            n += 2u;
            BANZ_MID_PEND(dc) = 1u;
            goto emit_so_dw0;
        } else if (BANZ_MID_PEND(dc) != 0u) {
            BANZ_MID_PEND(dc) = 0u;
        emit_so_dw0:
            pkt[n]     = BANZ_MID_PEND(dc) ? BANZ_MME_SO_DW0_SIGNAL : BANZ_MME_SO_DW0_IDLE;
            pkt[n + 1] = QMAN_WREG32_SO_DW0;
            n += 2u;
        }
        uint32_t ckind = cm & 3u;
        if (ckind != 0u) {
            pkt[n]     = (ckind == EMIT_CMD_ACTIVE) ? BANZ_MME_CMD_ACTIVE_HARDCODED : BANZ_MME_CMD_NULL_HARDCODED;
            pkt[n + 1] = QMAN_WREG32_CMD_MB;
            n += 2u;
        }
        if ((cm & EMIT_MODE_MASK) == EMIT_MODE_LAST &&
            (w0 & (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT)) != 0u) {
            pkt[n]     = 0u;
            pkt[n + 1] = ((w0 & BANZ_MOE_W0_SWTC_BIT) != 0u) ? QMAN_NOP_EB_SWTC_MB : QMAN_NOP_EB_MB;
            n += 2u;
        }
        if (n == 0u) {
            return prod;
        }
        volatile uint32_t *ctx = BANZ_MEM_PTR(uint32_t, STOCK_ENG_CTX_BASE);
        if ((cm & EMIT_MODE_MASK) != EMIT_MODE_MASK) {
            return banz_push_static_cq_raw(prod, ctx[1], ctx[0] + ring_off, n << 2);
        }
        prod = banz_push_static_cq_raw(prod, ctx[1], ctx[0] + ring_off, n << 2);
        cm = EMIT_MODE_LAST;
        n  = 0u;
    }
}

/* 2-arg tail-callable fail-closed invalidation + NULL_DESC + telemetry helper (keeps stack < 100 B!). */
static __attribute__((noinline, noipa, optimize("Os"))) uint32_t banz_fail_inval_tail(uint32_t w0,
                                                               uint32_t packed) {
    volatile BanzDccmSlice *dc = BANZ_DC();
    uint32_t err_code   = packed & 0xFu;
    uint32_t tbits      = (packed >> 4) & 0xFFu;
    uint32_t wave_nonce = ((packed & FAIL_FLAG_CTRL_NONCE) != 0u) ? dc->ctrl.wave_nonce : 0u;
    uint32_t eid_u32    = ((packed & FAIL_FLAG_SCRATCH_EID) != 0u) ? dc->scratch8[0] : 0xFFFFFFFFu;
    if (err_code == BANZ_ERR_DMA_TIMEOUT) {
        dc->cmeta.dma_fatal |= 1u;
    }
    banz_invalidate_caches(dc);
    banz_emit_cmd(BANZ_CTX_PROD(), w0, 0u, EMIT_CMD_NULL | EMIT_MODE_LAST);
    return banz_record_telem(tbits | TELEM_BIT_NULL, eid_u32, err_code, wave_nonce);
}

/* Coexistent, bounded synchronous ARC Aux DMA read (ch3: tags 24..31; dst_off relative to 0x80002200). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_aux_dma_read_sync(uint32_t src_core_addr,
                                                                 uint32_t dst_dccm_off,
                                                                 uint32_t bytes) {
    volatile uint32_t *dma_state = BANZ_MEM_PTR(uint32_t, STOCK_DMA_STATE_BASE);
    volatile BanzDccmSlice *dc   = BANZ_DC();
    uint32_t cached = dma_state[0];
    uint32_t wait_mask     = 0u;
    uint32_t phase         = 0u;
    uint32_t stock_pending = *BANZ_MEM_PTR(uint8_t, STOCK_CH3_PENDING_CNT_ADDR);
    if (stock_pending != 0u) {
        uint32_t cons  = *BANZ_MEM_PTR(uint32_t, STOCK_CH3_RING_CONS_ADDR);
        volatile uint32_t *ring = BANZ_MEM_PTR(uint32_t, STOCK_CH3_TAG_RING_ADDR);
        uint32_t count = (stock_pending > 16u) ? 16u : stock_pending;
        for (uint32_t k = 0u; k < count; ++k) {
            wait_mask |= (1u << (ring[(cons + k) & 15u] & 31u));
        }
        goto poll_mask;
    }

trigger_our_dma:
    {
        uint32_t hw0 = arc_lr_dma_status();
        if (hw0 != 0u) {
            arc_sr_dma_clear(hw0);
            cached |= hw0;
            dma_state[0] = cached;
        }
        uint32_t next_idx = (dma_state[4] + 1u) & 7u;
        wait_mask         = 1u << (next_idx + 24u);
        if ((cached & wait_mask) != 0u) {
            return BANZ_DMA_BUSY;
        }
        dma_state[4] = next_idx;
        dc->telem.dma_reads += 1u;
        banz_trigger_aux_dma_ch3(src_core_addr, BANZ_ARC_DCCM_TELEM_VA + dst_dccm_off, bytes);
        phase = 1u;
    }

poll_mask:
    {
        uint32_t t0   = arc_lr_count0();
        uint32_t iter = 0u;
        for (;;) {
            uint32_t hw = arc_lr_dma_status();
            if (hw != 0u) {
                arc_sr_dma_clear(hw);
                cached |= hw;
            }
            if ((cached & wait_mask) == wait_mask) {
                break;
            }
            if (iter >= BANZ_DMA_TIMEOUT_ITERS ||
                (arc_lr_count0() - t0) >= BANZ_DMA_TIMEOUT_CYCLES) {
                dma_state[0] = cached;
                dc->cmeta.dma_fatal = 1u;
                return BANZ_DMA_TIMEOUT;
            }
            ++iter;
        }
        if (phase == 0u) {
            dma_state[0] = cached;
            goto trigger_our_dma;
        }
        dma_state[0] = cached & ~wait_mask;
        return BANZ_DMA_OK;
    }
}

/* Bounded wrap-safe 15-bit poll of SOB (ctrl.sob_dcore, sob_id) to ctrl.sob_target; 1 = reached. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_sob_wait(uint32_t sob_id) {
    volatile const BanzDccmSlice *dc = BANZ_DC();
    uint32_t sob_addr = BANZ_GAUDI2_SM_SOB_BASE + ((uint32_t)dc->ctrl.sob_dcore << 21) + (sob_id << 2);
    uint32_t target   = (uint32_t)dc->ctrl.sob_target & 0x7FFFu;
    uint32_t t0       = arc_lr_count0();
    for (uint32_t spin = 0u; spin < BANZ_SOB_TIMEOUT_ITERS; ++spin) {
        if ((((arc_ld_di(sob_addr) & 0x7FFFu) - target) & 0x7FFFu) < 0x4000u) {
            return 1u;
        }
        if ((arc_lr_count0() - t0) >= BANZ_SOB_TIMEOUT_CYCLES) {
            break;
        }
    }
    return 0u;
}

/* fw_v1.5 hoisted cache-hit check: ONLY the word0-dependent predicates of banz_validate_ctrl()
 * (slot_idx < num_slots, and WAIT_SOB bit requires ctrl.wait_sob != 0). 0-stack leaf. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_w0_preds_ok(volatile const BanzDccmSlice *dc,
                                                           uint32_t w0) {
    if (((w0 >> 16) & 0xFFu) >= dc->ctrl.num_slots ||
        ((w0 & BANZ_MOE_W0_WAIT_SOB_BIT) != 0u && dc->ctrl.wait_sob == 0u)) {
        return 0u;
    }
    return 1u;
}

/* Validate every field of the 112 B BanzMoeCtrlBlockV5 (v5-only, DYN_PATCH + stride mode); cache miss ONLY. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_validate_ctrl(volatile BanzDccmSlice *dc,
                                                             uint32_t ctrl_core_addr,
                                                             uint32_t w0) {
    if (!banz_w0_preds_ok(dc, w0)) {
        return 0u;
    }
    const volatile BanzMoeCtrlBlockV5 *c = &dc->ctrl;
    uint32_t flg = c->flags;
    uint32_t ns  = c->num_slots;
    uint32_t ne  = c->num_experts;
    uint32_t mid = c->mid_wave_cfg;
    if (c->abi_version != BANZ_ARC_ABI_VERSION ||
        c->struct_size != BANZ_ARC_CTRL_SIZE_V5 ||
        c->reserved0 != 0u ||
        (flg & ~BANZ_MOE_CTRL_FLAGS_V5_MASK) != 0u ||
        (flg & BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH) == 0u ||
        (flg & (BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP | BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD)) ==
            BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD ||
        (ns - 1u) >= BANZ_ARC_MAX_SLOTS ||
        (ne - 1u) >= BANZ_V5_PACKED_MAX_EXPERTS ||
        c->sob_dcore > BANZ_ARC_MAX_SOB_DCORE ||
        c->sob_id > BANZ_ARC_MAX_SOB_ID ||
        c->sob_target > BANZ_ARC_MAX_SOB_TARGET ||
        c->wait_sob > 1u ||
        c->b_min_va > c->b_max_va ||
        c->hbm_min_core_addr < BANZ_ARC_CORE_ADDR_MIN_GLOBAL ||
        c->hbm_max_core_addr > BANZ_ARC_CORE_ADDR_MAX_GLOBAL ||
        c->slot_meta_core_addr != 0u ||
        c->expert_stride == 0ULL ||
        c->b_base_va == 0ULL ||
        (mid != 0u &&
         ((mid & BANZ_V5_MID_CFG_RSVD_MASK) != 0u ||
          (mid & (BANZ_V5_MID_CFG_SIGNAL_BIT | BANZ_V5_MID_CFG_WAIT_BIT)) == 0u ||
          (mid & (BANZ_V5_MID_CFG_SPLIT_MASK << BANZ_V5_MID_CFG_SPLIT_SHIFT)) == 0u ||
          (flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) == 0u))) {
        return 0u;
    }
    if (!banz_ctrl_range_ok(ctrl_core_addr, BANZ_ARC_CTRL_SIZE_V5) ||
        !banz_ctrl_range_ok(c->expert_ids_core_addr, ((c->num_slots + 1u) & ~1u) << 2) ||
        !banz_ctrl_range_ok(c->dyn_cfg_core_addr, sizeof(BanzV5DynBase)) ||
        (c->active_slots_core_addr != 0u && !banz_ctrl_range_ok(c->active_slots_core_addr, 8u))) {
        return 0u;
    }
    return (banz_add_scaled_u64(c->b_base_va, c->expert_stride, c->num_experts - 1u) != 0ULL) ? 1u : 0u;
}

/* Validate cached BanzV5DynBase after Aux DMA into DCCM 0x800022d0. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_validate_v5_dyn(volatile const BanzDccmSlice *dc) {
    const BanzV5DynBase *d = (const BanzV5DynBase *)(const void *)&dc->dyn;
    uint64_t a_base = d->a_base_va;
    uint64_t c_base = d->c_base_va;
    uint32_t a_str  = d->a_row_stride;
    uint32_t c_str  = d->c_row_stride;
    if ((a_base == 0ULL) != (c_base == 0ULL) ||
        (a_base != 0ULL &&
         ((((uint32_t)a_base | (uint32_t)c_base | a_str | c_str) & 7u) != 0u ||
          a_str > BANZ_V5_MAX_ROW_STRIDE || c_str > BANZ_V5_MAX_ROW_STRIDE))) {
        return 0u;
    }
    uint32_t ttbl = d->tier_tbl_core_addr;
    return (ttbl == 0u || banz_ctrl_range_ok(ttbl, BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry))) ? 1u : 0u;
}

/* Step 2B early-stop (handles BOTH per-slot op9 AND wave-loop 0-active-slot); single call site in op9. */
static inline __attribute__((always_inline)) uint32_t banz_handle_early_stop(
    volatile BanzDccmSlice *dc,
    uint32_t tbits,
    uint32_t w0) {
    uint32_t flg = dc->ctrl.flags;
    banz_emit_cmd(BANZ_CTX_PROD(), w0, 0u,
                  (((flg & BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP) != 0u) ? 0u : EMIT_CMD_NULL) |
                      EMIT_MODE_LAST);
    if ((flg & BANZ_MOE_CTRL_FLAG_TELEM) != 0u) {
        banz_record_telem(tbits | TELEM_BIT_NULL, 0xFFFFFFFFu, BANZ_ERR_OK, dc->ctrl.wave_nonce);
    }
    if ((flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) != 0u) {
        banz_invalidate_caches(dc);
        BANZ_CI16(dc) = 0u;
    } else {
        dc->v5s.last_slot = (uint8_t)(w0 >> 16);
    }
    return 0u;
}

/* Step 3..6 executor: handles BOTH single-slot op9 AND the single-op9 wave loop directly inside ONE
 * tail-called function (keeps MAX_STACK < 100 B and fits the 4 KiB cave!). T3: `prod` is loaded
 * from ctx[13] ONCE per invocation and carried in a register across every slot of the wave. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_moe_dispatch_slot(volatile BanzDccmSlice *dc,
                                                                 uint32_t w0,
                                                                 uint32_t tbits,
                                                                 uint32_t eff_num_slots) {
    uint32_t flg  = dc->ctrl.flags;
    uint32_t slot = (w0 >> 16) & 0xFFu;
    uint32_t prod = BANZ_CTX_PROD();
    if ((flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) != 0u) {
        if (BANZ_WAVE_RUN(dc) != 0u) {
            slot = dc->v5s.cur_slot;
        } else {
            BANZ_WAVE_RUN16(dc) = 1u; /* wave_run = 1, mid_waited = 0 */
        }
    }

next_slot:
    {
        uint32_t sm = EMIT_MODE_LAST;
        if ((flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) != 0u) {
            dc->v5s.cur_slot = (uint8_t)slot;
            /* Compute slot emit mode ONCE per slot (hoisted into tbits[5:4], 0 extra stack regs) and
             * keep cfg/split dead across banz_cq4_has_space so frame stays <= 48 B. */
            uint32_t nxt = slot + 1u + ((flg >> 5) & 1u);
            sm = (nxt >= eff_num_slots) ? EMIT_MODE_LAST : 0u;
            uint32_t cfg = dc->ctrl.mid_wave_cfg;
            if ((cfg & BANZ_V5_MID_CFG_SIGNAL_BIT) != 0u) {
                uint32_t split = (cfg >> BANZ_V5_MID_CFG_SPLIT_SHIFT) & BANZ_V5_MID_CFG_SPLIT_MASK;
                if (slot < split && (nxt >= split || sm != 0u)) {
                    sm |= EMIT_MODE_SIG;
                }
            }
            /* CQ4 space FIRST (2 entries when this slot is a final MID_SIGNAL slot), so a MID_WAIT
             * timeout below always has room for its fail-closed NULL_DESC packet. */
            if (!banz_cq4_has_space(prod, 1u + (sm == EMIT_MODE_MASK))) {
                return 1u;
            }
            cfg = dc->ctrl.mid_wave_cfg;
            if ((cfg & BANZ_V5_MID_CFG_WAIT_BIT) != 0u && BANZ_MID_WAITED(dc) == 0u &&
                slot >= ((cfg >> BANZ_V5_MID_CFG_SPLIT_SHIFT) & BANZ_V5_MID_CFG_SPLIT_MASK)) {
                if (!banz_sob_wait(cfg & BANZ_V5_MID_CFG_SOB_MASK)) {
                    return banz_fail_inval_tail(w0, FAIL_PACK(BANZ_ERR_SOB_TIMEOUT, tbits, FAIL_FLAG_CTRL_NONCE));
                }
                BANZ_MID_WAITED(dc) = 1u;
                tbits |= TELEM_BIT_SOB_WAIT;
            }
        }
        tbits |= sm;
    }

    w0 = (w0 & 0xFF00FFFFu) | (slot << 16);

    /* 3. Burst-DMA the 8 packed expert_ids covering `slot`. */
    {
        uint32_t bbase = slot & ~(BANZ_ARC_V5_PACKED_BURST_SLOTS - 1u);
        if (dc->cmeta.burst_valid != 1u || dc->cmeta.burst_base_slot != (uint8_t)bbase) {
            dc->cmeta.burst_valid = 0u;
            uint32_t rem  = eff_num_slots - bbase;
            uint32_t take = (rem > BANZ_ARC_V5_PACKED_BURST_SLOTS) ? BANZ_ARC_V5_PACKED_BURST_SLOTS : rem;
            uint32_t drc  = banz_aux_dma_read_sync(dc->ctrl.expert_ids_core_addr + (bbase << 2),
                                                   offsetof(BanzDccmSlice, eid8),
                                                   ((take + 1u) & ~1u) << 2);
            if (drc == BANZ_DMA_BUSY) {
                goto disp_dma_busy;
            }
            if (drc != BANZ_DMA_OK) {
                goto disp_dma_timeout;
            }
            dc->cmeta.burst_base_slot = (uint8_t)bbase;
            dc->cmeta.burst_valid     = 1u;
        }
    }

    /* 4A. Unpack packed entry (eid:10, tier:2, force:1, row_off:15, rsvd:4) BEFORE any math. */
    uint32_t packed = dc->eid8[slot & (BANZ_ARC_V5_PACKED_BURST_SLOTS - 1u)];
    uint32_t eid    = 0xFFFFFFFFu;
    if ((packed & BANZ_V5_PACKED_RSVD_MASK) != 0u) {
        goto emit_inval;
    }
    if ((packed & BANZ_V5_PACKED_EID_MASK) == BANZ_V5_PACKED_NULL_EID) {
        goto emit_null_ok;
    }
    eid = packed & BANZ_V5_PACKED_EID_MASK;
    if (eid >= dc->ctrl.num_experts) {
        goto emit_inval;
    }

    /* 4B. Stride-mode eff_b + P2-10 [b_min_va, b_max_va] & wrap check. */
    uint64_t base_b = banz_add_scaled_u64(dc->ctrl.b_base_va, dc->ctrl.expert_stride, eid);
    if (base_b == 0ULL) {
        goto emit_oob;
    }
    int64_t  delta_s = dc->ctrl.delta_b[*BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR) & 1u];
    uint64_t eff_b   = base_b + (uint64_t)delta_s;
    uint64_t b_max   = dc->ctrl.b_max_va;
    if ((delta_s >= 0 ? (eff_b < base_b) : (eff_b > base_b)) ||
        (b_max != 0ULL && (eff_b < dc->ctrl.b_min_va || eff_b > b_max))) {
        goto emit_oob;
    }
    /* Stash validated eff_b in DCCM scratch8 so 2 callee-saved regs stay free across 4C/4D. */
    dc->scratch8[0] = (uint32_t)eff_b;
    dc->scratch8[1] = (uint32_t)(eff_b >> 32);

    /* 4C. DCCM-cached tier entry + atomic CQ4 check BEFORE A/C scaling. */
    uint32_t push_tier = 0u; /* 0 = none, 1..4 = m_tier + 1 */
    {
        const BanzV5DynBase *dyn = (const BanzV5DynBase *)(const void *)&dc->dyn;
        uint32_t m_tier = (packed >> 10) & 3u;
        if (dyn->tier_tbl_core_addr != 0u &&
            (((packed >> 12) & 1u) != 0u || m_tier != (uint32_t)dc->v5s.last_tier)) {
            const BanzV5TierEntry *te = &((const BanzV5TierEntry *)(const void *)(dc + 1))[m_tier];
            uint32_t tlo = te->qman_va_lo;
            uint32_t tsz = te->qman_bytes;
            if (((tlo | tsz) & 7u) != 0u ||
                (tsz - 1u) >= BANZ_V5_MAX_TIER_QMAN_BYTES ||
                (dyn->tier_va_hi == 0u && tlo == 0u)) {
                goto emit_inval;
            }
            if (!banz_cq4_has_space(prod, 2u + ((tbits & EMIT_MODE_MASK) == EMIT_MODE_MASK))) {
                return 1u;
            }
            push_tier = m_tier + 1u;
        }
    }

    /* 4D. A/C scaling written straight into the A/C/B (40 B) or B (16 B) head of the ring slot (no 64-bit
     * ea/ec kept live across calls); banz_emit_cmd appends the rest. */
    {
        const BanzV5DynBase *dyn = (const BanzV5DynBase *)(const void *)&dc->dyn;
        volatile uint32_t *pkt = BANZ_MEM_PTR(uint32_t, 0x80000000u + banz_ring_off(prod + (push_tier != 0u)));
        uint32_t n_dw = 4u;
        if (dyn->a_base_va != 0ULL) {
            uint32_t row_off = (packed >> 13) & 0x7FFFu;
            uint64_t ea = banz_add_scaled_u64(dyn->a_base_va, (uint64_t)dyn->a_row_stride, row_off);
            if (ea == 0ULL) {
                goto emit_oob;
            }
            pkt[6] = (uint32_t)ea;
            pkt[7] = (uint32_t)(ea >> 32);
            uint64_t ec = banz_add_scaled_u64(dyn->c_base_va, (uint64_t)dyn->c_row_stride, row_off);
            if (ec == 0ULL) {
                goto emit_oob;
            }
            uint32_t ec_lo = (uint32_t)ec;
            uint32_t ec_hi = (uint32_t)(ec >> 32);
            pkt[0] = 4u;
            pkt[1] = QMAN_WREG_BULK_COUT1_MB0;
            pkt[2] = ec_lo;
            pkt[3] = ec_hi;
            pkt[4] = ec_lo;
            pkt[5] = ec_hi;
            pkt[8] = dc->scratch8[0];
            pkt[9] = dc->scratch8[1];
            n_dw   = 10u;
        } else {
            pkt[0] = dc->scratch8[0];
            pkt[1] = QMAN_WREG32_B_LO;
            pkt[2] = dc->scratch8[1];
            pkt[3] = QMAN_WREG32_B_HI;
        }
        if (push_tier != 0u) {
            const BanzV5TierEntry *te = &((const BanzV5TierEntry *)(const void *)(dc + 1))[push_tier - 1u];
            prod = banz_push_static_cq_raw(prod, dc->dyn.tier_va_hi, te->qman_va_lo, te->qman_bytes);
            dc->v5s.last_tier = (uint8_t)(push_tier - 1u);
        }
        prod = banz_emit_cmd(prod, w0, n_dw, EMIT_CMD_ACTIVE | (tbits & EMIT_MODE_MASK));
    }
    tbits |= TELEM_BIT_ACTIVE;
    uint32_t slot_err = BANZ_ERR_OK;
    goto finish_telem;

emit_inval:
    slot_err = BANZ_ERR_INVALID_INPUT;
    goto emit_null;
emit_oob:
    slot_err = BANZ_ERR_WEIGHT_VA_OOB;
    goto emit_null;
emit_null_ok:
    slot_err = BANZ_ERR_OK;
emit_null:
    prod = banz_emit_cmd(prod, w0, 0u, EMIT_CMD_NULL | (tbits & EMIT_MODE_MASK));
    tbits |= TELEM_BIT_NULL;

finish_telem:
    dc->v5s.last_slot = (uint8_t)slot;
    if ((flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) != 0u) {
        slot += 1u + ((flg >> 5) & 1u);
        if (slot < eff_num_slots) {
            if ((flg & BANZ_MOE_CTRL_FLAG_TELEM) != 0u || slot_err != BANZ_ERR_OK) {
                banz_record_telem(tbits, eid, slot_err, dc->ctrl.wave_nonce);
            }
            tbits = TELEM_BIT_CACHE_HIT;
            goto next_slot;
        }
        banz_invalidate_caches(dc);
        BANZ_CI16(dc) = 0u;
    }
    if ((flg & BANZ_MOE_CTRL_FLAG_TELEM) != 0u || slot_err != BANZ_ERR_OK) {
        return banz_record_telem(tbits, eid, slot_err, dc->ctrl.wave_nonce);
    }
    return 0u;

disp_dma_busy:
    if ((flg & BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP) == 0u) {
        banz_invalidate_caches(dc);
    }
    return 1u;

disp_dma_timeout:
    dc->scratch8[0] = 0xFFFFFFFFu;
    return banz_fail_inval_tail(w0,
                                FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, tbits,
                                          FAIL_FLAG_CTRL_NONCE | FAIL_FLAG_SCRATCH_EID));
}

/* Returns 0 on completion (r12 += 8) or 1 to yield (r12 unchanged). */
__attribute__((optimize("Os"))) uint32_t banz_moe_handle_op9(uint32_t *cmd_ptr) {
    uint32_t w0             = cmd_ptr[0];
    uint32_t ctrl_core_addr = cmd_ptr[1];

    uint32_t cpu_index = (w0 >> 8) & 0xFFu;
    if (cpu_index != 0xFEu && cpu_index != *BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR)) {
        cmd_ptr[0] = w0 & ~BANZ_MOE_W0_YIELD_BIT;
        return 0u;
    }

    volatile BanzDccmSlice *dc = BANZ_DC();

    /* T1: stock code may push CQ4 between invocations, so the cached CI is dropped on EVERY entry and
     * this check always refreshes it from BOTH IFIFO_CI (cons[1]) and CQ_CTL_CI_4 (0xF4A0A888). */
    BANZ_CI16(dc) = 0u;
    if (!banz_cq4_has_space(BANZ_CTX_PROD(), 1u)) {
        return 1u;
    }

    uint32_t tbits       = 0u;
    uint32_t fail_packed = FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, 0u, 0u);

    /* P2-2: Sticky DCCM fatal flag check BEFORE touching Aux DMA ch3! */
    if (dc->cmeta.dma_fatal != 0u) {
        goto op9_fail;
    }

    /* 0. Pre-DMA validation of word0 opcode/flags & the full 112 B ctrl window. */
    if ((w0 & 0xFu) != ECB_CMD_BANZ_MOE_EXEC ||
        (w0 & (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT)) ==
            (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT) ||
        !banz_aligned_range_ok(ctrl_core_addr, BANZ_ARC_CTRL_SIZE_V5,
                               BANZ_ARC_CORE_ADDR_MIN_GLOBAL, BANZ_ARC_CORE_ADDR_MAX_GLOBAL)) {
        fail_packed = FAIL_PACK(BANZ_ERR_INVALID_INPUT, 0u, 0u);
        goto op9_fail;
    }

    /* 1. Fetch (ONE 112 B Aux DMA) or reuse the cached ctrl block; a hit re-checks only w0 predicates. */
    uint32_t slot = (w0 >> 16) & 0xFFu;
    uint32_t drc  = BANZ_DMA_OK;
    if (dc->cmeta.valid == 1u &&
        dc->cmeta.ctrl_core_addr == ctrl_core_addr &&
        dc->cmeta.cached_epoch == (uint8_t)(w0 >> 24) &&
        (BANZ_WAVE_RUN(dc) != 0u ||
         dc->v5s.last_slot == 0xFFu || slot > (uint32_t)dc->v5s.last_slot)) {
        tbits = TELEM_BIT_CACHE_HIT;
        if (!banz_w0_preds_ok(dc, w0)) {
            goto op9_fail_invalid;
        }
    } else {
        banz_invalidate_caches(dc);
        drc = banz_aux_dma_read_sync(ctrl_core_addr, offsetof(BanzDccmSlice, ctrl), BANZ_ARC_CTRL_SIZE_V5);
        if (drc != BANZ_DMA_OK) {
            goto op9_dma_common;
        }
        if (!banz_validate_ctrl(dc, ctrl_core_addr, w0)) {
            goto op9_fail_invalid;
        }
        dc->cmeta.ctrl_core_addr = ctrl_core_addr;
        dc->cmeta.cached_epoch   = (uint8_t)(w0 >> 24);
        dc->cmeta.valid          = 1u;
    }

    /* 1B. F1 prologue: static per-wave BanzV5DynBase + tier_tbl[4] fetched BEFORE the SOB spin. */
    fail_packed = FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, tbits, FAIL_FLAG_CTRL_NONCE);
    if (dc->v5s.dyn_valid != 1u) {
        drc = banz_aux_dma_read_sync(dc->ctrl.dyn_cfg_core_addr, offsetof(BanzDccmSlice, dyn),
                                     sizeof(BanzV5DynBase));
        if (drc != BANZ_DMA_OK) {
            goto op9_dma_common;
        }
        if (!banz_validate_v5_dyn(dc)) {
            goto op9_fail_invalid;
        }
        dc->v5s.dyn_valid = 1u;
    }
    if (dc->v5s.tier_valid != 1u && dc->dyn.tier_tbl_core_addr != 0u) {
        drc = banz_aux_dma_read_sync(dc->dyn.tier_tbl_core_addr,
                                     BANZ_ARC_DCCM_TIER_TBL_VA - BANZ_ARC_DCCM_TELEM_VA,
                                     BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry));
        if (drc != BANZ_DMA_OK) {
            goto op9_dma_common;
        }
        dc->v5s.tier_valid = 1u;
    }

    /* 2. Validated (sob_dcore, sob_id) wrap-safe bounded SOB poll (skipped on wave-loop resume).
     * A timeout reuses the fail-closed tail: NULL_DESC + terminal NOP, err_code 3, caches dropped. */
    if ((w0 & BANZ_MOE_W0_WAIT_SOB_BIT) != 0u && BANZ_WAVE_RUN(dc) == 0u) {
        dc->cmeta.burst_valid = 0u;
        dc->v5s.active_valid  = 0u;
        dc->v5s.last_tier     = 0xFFu;
        if (!banz_sob_wait(dc->ctrl.sob_id)) {
            fail_packed = (fail_packed & ~0xFu) | BANZ_ERR_SOB_TIMEOUT;
            goto op9_fail;
        }
        tbits |= TELEM_BIT_SOB_WAIT;
        fail_packed |= (TELEM_BIT_SOB_WAIT << 4);
    }

    /* 2B. active_slots fetch + early-stop (critical path after the SOB: this + the first eid burst). */
    uint32_t eff_num_slots = dc->ctrl.num_slots;
    if (dc->ctrl.active_slots_core_addr != 0u) {
        if (dc->v5s.active_valid != 1u) {
            drc = banz_aux_dma_read_sync(dc->ctrl.active_slots_core_addr,
                                         offsetof(BanzDccmSlice, scratch8), 8u);
            if (drc != BANZ_DMA_OK) {
                goto op9_dma_common;
            }
            uint32_t raw_act = dc->scratch8[0];
            if (raw_act > eff_num_slots) {
                raw_act = eff_num_slots;
            }
            dc->v5s.active_slots = (uint16_t)raw_act;
            dc->v5s.active_valid = 1u;
        }
        eff_num_slots = (uint32_t)dc->v5s.active_slots;
    }
    if (slot >= eff_num_slots && BANZ_WAVE_RUN(dc) == 0u) {
        return banz_handle_early_stop(dc, tbits, w0);
    }

    /* Tail-call unified Step 3..6 executor (single-slot op9 and wave loop). */
    return banz_moe_dispatch_slot(dc, w0, tbits, eff_num_slots);

op9_dma_common:
    if (drc == BANZ_DMA_BUSY) {
        banz_invalidate_caches(dc);
        return 1u;
    }
    goto op9_fail;

op9_fail_invalid:
    fail_packed = FAIL_PACK(BANZ_ERR_INVALID_INPUT, tbits, FAIL_FLAG_CTRL_NONCE);
op9_fail:
    return banz_fail_inval_tail(w0, fail_packed);
}
