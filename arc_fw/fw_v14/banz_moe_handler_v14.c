/* SPDX-License-Identifier: Apache-2.0
 * Variant 1.4 (fw_v1.4, Anti-Starvation ABI v5):
 * Gaudi 2 MME Engine ARC On-Card MoE Pointer-Swap + NULL_DESC 0x83FF.
 * Upgrades fw_v1.3 (single-DMA 8-slot packed + single 48B CQ4 packet) with:
 *   1) Expanded 8-entry DCCM CQ4 staging ring (8 x 64 B @ 0x80002400..0x800025ff, cap = 8).
 *   2) DCCM-cached 32-byte tier_tbl[4] (@ 0x80002300..0x8000231f) fetched once per wave
 *      instead of synchronous Aux-DMA ch3 on every m_tier transition.
 *   3) Fast pow2 / 3*pow2 / ctz-accelerated 64-bit banz_add_scaled_u64 (zero DSP insns).
 *   4) Fast trailing empty-slot jump across remaining op9 cmds in current 256B DCCM ECB chunk.
 *   5) Wave start slot tracking supporting even/odd 2-MME Engine 1 starting at slot 1.
 */
#include "banz_arc_abi_v5.h"

/* Stock Gaudi 2 eng_mme_cmpt.bin fixed runtime context addresses (verified in DISASM_MAP.md). */
#define STOCK_CPU_ID_ADDR           0x4003a005u
#define STOCK_ENG_CTX_BASE          0x4003a018u  /* r20 */
#define STOCK_CH3_PENDING_CNT_ADDR  0x4003a0e8u  /* [r20 + 208] uint8_t stock pending ch3 DMA count */
#define STOCK_STAT_ECB_BASE_ADDR    0x4003a278u  /* [r20 + 152*4] */
#define STOCK_STAT_ECB_END_ADDR     0x4003a280u  /* [r20 + 154*4] */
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
#define TELEM_BIT_PRESERVE_ERR      (1u << 4)

/* Packed fail-tail flags for 4-arg tail-callable banz_fail_inval_tail. */
#define FAIL_FLAG_CTRL_NONCE        (1u << 12)
#define FAIL_FLAG_SCRATCH_EID       (1u << 13)
#define FAIL_PACK(err, tb, flg)     (((err) & 0xFu) | (((tb) & 0xFFu) << 4) | (flg))

typedef struct BanzCtrlCacheMeta {
    uint8_t  valid;           /* +0x00 (0x80002234): 1 iff cached ctrl block is valid */
    uint8_t  burst_valid;     /* +0x01 (0x80002235): 1 iff eid_burst is valid for current ctrl/epoch */
    uint8_t  burst_base_slot; /* +0x02 (0x80002236): base slot index cached in eid_burst */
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
    uint8_t  pad;             /* +0x07 (0x800022ff): reserved */
} BanzV5WaveState;

/* Unified 256-byte DCCM control/cache slice @ 0x80002200..0x800022ff (all fields within [base, +255]). */
typedef struct BanzDccmSlice {
    BanzArcTelem      telem;        /* +0x00..+0x33 (0x80002200..0x80002233) */
    BanzCtrlCacheMeta cmeta;        /* +0x34..+0x3f (0x80002234..0x8000223f, dma_fatal@+0x3c) */
    BanzMoeCtrlBlock  ctrl;         /* +0x40..+0xaf (0x80002240..0x800022af) */
    union {
        uint32_t eid16[16];         /* +0xb0..+0xef (V3/V4/V5-early 16-slot burst) */
        struct {
            uint32_t      eid4[4];  /* +0xb0..+0xbf (V5-dyn 4-slot eid burst) */
            uint32_t      meta4[4]; /* +0xc0..+0xcf (V5-dyn upper half of 8-slot packed burst) */
            BanzV5DynBase dyn;      /* +0xd0..+0xef (V5-dyn 32B base/tier cfg) */
        } v5;
    } u;
    uint32_t          scratch8[2];  /* +0xf0..+0xf7 (0x800022f0..0x800022f7) */
    BanzV5WaveState   v5s;          /* +0xf8..+0xff (0x800022f8..0x800022ff) */
} BanzDccmSlice;

_Static_assert(sizeof(BanzDccmSlice) == 256, "BanzDccmSlice must be exactly 256 B");
_Static_assert(offsetof(BanzDccmSlice, telem) == 0x00, "telem @ 0x80002200");
_Static_assert(offsetof(BanzDccmSlice, cmeta) == 0x34, "cmeta @ 0x80002234");
_Static_assert(offsetof(BanzDccmSlice, cmeta) + offsetof(BanzCtrlCacheMeta, dma_fatal) == 0x3c,
               "cmeta.dma_fatal @ 0x8000223c");
_Static_assert(offsetof(BanzDccmSlice, ctrl) == 0x40, "ctrl @ 0x80002240");
_Static_assert(offsetof(BanzDccmSlice, u.eid16) == 0xb0, "eid_burst @ 0x800022b0");
_Static_assert(offsetof(BanzDccmSlice, u.v5.meta4) == 0xc0, "meta_burst @ 0x800022c0");
_Static_assert(offsetof(BanzDccmSlice, u.v5.dyn) == 0xd0, "dyn_cfg @ 0x800022d0");
_Static_assert(offsetof(BanzDccmSlice, scratch8) == 0xf0, "scratch8 @ 0x800022f0");
_Static_assert(offsetof(BanzDccmSlice, v5s) == 0xf8, "v5s @ 0x800022f8");

#ifdef BANZ_HOST_SIM
#include "banz_host_sim_hooks.h"
#else
#define BANZ_MEM_PTR(type, addr) ((volatile type *)(addr))

static inline uint32_t banz_ptr_to_arc_va(const void *ptr) {
    return (uint32_t)(uintptr_t)ptr;
}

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

/* Overflow-free 64-bit base + stride * factor (O(1) pow2 / 3*pow2 fast path + shift-add; ZERO mpy, ZERO libgcc). */
static __attribute__((noinline, optimize("Os"))) uint64_t banz_add_scaled_u64(uint64_t base,
                                                              uint64_t stride,
                                                              uint32_t factor) {
    if (factor == 0u || stride == 0ULL) {
        return base;
    }
    uint32_t s_lo = (uint32_t)stride;
    if ((uint32_t)(stride >> 32) == 0u && s_lo != 0u) {
        uint32_t tz  = (uint32_t)__builtin_ctz(s_lo);
        uint32_t odd = s_lo >> tz;
        if (odd == 1u || odd == 3u) {
            uint64_t mult = (uint64_t)factor;
            if (odd == 3u) {
                mult += (mult << 1);
            }
            uint32_t m_lo = (uint32_t)mult;
            uint32_t m_hi = (uint32_t)(mult >> 32);
            if (tz != 0u) {
                if ((m_hi >> (32u - tz)) != 0u) {
                    return 0ULL;
                }
                m_hi = (m_hi << tz) | (m_lo >> (32u - tz));
                m_lo <<= tz;
            }
            uint64_t res = base + (((uint64_t)m_hi << 32) | (uint64_t)m_lo);
            return (res < base) ? 0ULL : res;
        }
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
static __attribute__((noinline, optimize("Os"))) uint32_t banz_ctrl_range_ok(volatile const BanzDccmSlice *dc,
                                                             uint32_t addr,
                                                             uint32_t len) {
    return banz_aligned_range_ok(addr, len, dc->ctrl.hbm_min_core_addr, dc->ctrl.hbm_max_core_addr);
}

static __attribute__((noinline, optimize("Os"))) void banz_invalidate_caches(volatile BanzDccmSlice *dc) {
    dc->cmeta.valid       = 0u;
    dc->cmeta.burst_valid = 0u;
    dc->v5s.active_valid  = 0u;
    dc->v5s.dyn_valid     = 0u;
    dc->v5s.tier_valid    = 0u;
    dc->v5s.last_tier     = 0xFFu;
    dc->v5s.last_slot     = 0xFFu;
}

/* Record telemetry to DCCM 0x80002200 and mirror 13 dwords to uncached HBM 0x4003c000 (leaf, returns 0 for tail-call). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_record_telem(volatile BanzDccmSlice *dc,
                                                            uint32_t tbits,
                                                            uint32_t eid_u32,
                                                            uint32_t err_code,
                                                            uint32_t wave_nonce) {
    volatile BanzArcTelem *td = &dc->telem;
    uint32_t out_err = err_code;
    if ((tbits & TELEM_BIT_CACHE_HIT) != 0u && out_err == BANZ_ERR_OK && td->err_code != BANZ_ERR_OK) {
        out_err = td->err_code;
    }

    td->magic               = BANZ_ARC_V1_MAGIC;
    td->total_calls         = td->total_calls + 1u;
    td->active_swaps        = td->active_swaps + (tbits & 1u);
    td->null_descs          = td->null_descs + ((tbits >> 1) & 1u);
    td->sob_waits           = td->sob_waits + ((tbits >> 2) & 1u);
    td->last_eid            = eid_u32;
    td->cpu_id              = *BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR);
    td->err_code            = out_err;
    td->wave_nonce          = wave_nonce;
    td->cache_hits          = td->cache_hits + ((tbits >> 3) & 1u);
    td->stat_ecb_dccm_base  = *BANZ_MEM_PTR(uint32_t, STOCK_STAT_ECB_BASE_ADDR);
    td->acp_queue_dccm_base = *BANZ_MEM_PTR(uint32_t, STOCK_ACP_QUEUE_BASE_ADDR);

    volatile uint32_t *tw = (volatile uint32_t *)td;
    uint32_t hbm_p = BANZ_ARC_HBM_TELEM_VA;
    uint32_t rem   = sizeof(BanzArcTelem) >> 2;
    do {
        arc_st_di(hbm_p, *tw++);
        hbm_p += 4u;
    } while (--rem != 0u);
    return 0u;
}

/* Push any 64-bit QMAN buffer (DCCM or HBM) onto Static CQ4 (0-stack leaf). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_cq4_has_space(uint32_t prod, uint32_t need) {
    if (((prod - BANZ_MEM_PTR(uint32_t, STOCK_CQ_CONS_BASE)[1]) & 0xFu) > (BANZ_ARC_DCCM_CQ4_CAP - need) ||
        ((prod - (arc_ld_di(STOCK_CQ4_CTL_CI_ADDR) & 0xFu)) & 0xFu) > (BANZ_ARC_DCCM_CQ4_CAP - need)) {
        return 0u;
    }
    return 1u;
}

static __attribute__((noinline, optimize("Os"))) void banz_push_static_cq_raw(uint32_t prod,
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
    ctx[13] = (prod + 1u) & 0xFu;
}

static __attribute__((noinline, optimize("Os"))) void banz_push_static_cq_dccm_off(uint32_t prod,
                                                                   uint32_t ring_off,
                                                                   uint32_t n_dw) {
    volatile uint32_t *ctx = BANZ_MEM_PTR(uint32_t, STOCK_ENG_CTX_BASE);
    banz_push_static_cq_raw(prod, ctx[1], ctx[0] + ring_off, n_dw << 2);
}

static inline uint32_t banz_ring_off(uint32_t p) {
    return BANZ_ARC_DCCM_PKT_RING_OFF + ((p & (BANZ_ARC_DCCM_PKT_RING_SLOTS - 1u)) << 6);
}

/* Assemble & push a fail-closed NULL_DESC (0x000083FF) or V5 early-stop NOP-only packet. */
static __attribute__((noinline, optimize("Os"))) void banz_emit_null_or_nop(uint32_t prod,
                                                            uint32_t w0,
                                                            uint32_t noop_only) {
    uint32_t has_nop = w0 & (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT);
    if (noop_only != 0u && has_nop == 0u) {
        return;
    }
    uint32_t ring_off = banz_ring_off(prod);
    volatile uint32_t *pkt = BANZ_MEM_PTR(uint32_t, 0x80000000u + ring_off);
    volatile uint32_t *wp  = pkt;
    if (noop_only == 0u) {
        *wp++ = BANZ_MME_CMD_NULL_HARDCODED;
        *wp++ = QMAN_WREG32_CMD_MB;
    }
    if (has_nop != 0u) {
        *wp++ = 0u;
        *wp++ = ((w0 & BANZ_MOE_W0_SWTC_BIT) != 0u) ? QMAN_NOP_EB_SWTC_MB : QMAN_NOP_EB_MB;
    }
    banz_push_static_cq_dccm_off(prod, ring_off, (uint32_t)(wp - pkt));
}

/* 4-arg tail-callable fail-closed invalidation + NULL_DESC + telemetry helper (keeps stack < 100 B!). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_fail_inval_tail(volatile BanzDccmSlice *dc,
                                                               uint32_t prod,
                                                               uint32_t w0,
                                                               uint32_t packed) {
    uint32_t err_code   = packed & 0xFu;
    uint32_t tbits      = (packed >> 4) & 0xFFu;
    uint32_t wave_nonce = ((packed & FAIL_FLAG_CTRL_NONCE) != 0u) ? dc->ctrl.wave_nonce : 0u;
    uint32_t eid_u32    = ((packed & FAIL_FLAG_SCRATCH_EID) != 0u) ? dc->scratch8[0] : 0xFFFFFFFFu;
    if (err_code == BANZ_ERR_DMA_TIMEOUT) {
        dc->cmeta.dma_fatal = 1u;
    }
    banz_invalidate_caches(dc);
    banz_emit_null_or_nop(prod, w0, 0u);
    return banz_record_telem(dc, tbits | TELEM_BIT_NULL, eid_u32, err_code, wave_nonce);
}

/* Coexistent, bounded synchronous ARC Aux DMA read (ch3: tags 24..31; dst_off relative to 0x80002200). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_aux_dma_read_sync(uint32_t src_core_addr,
                                                                 uint32_t dst_dccm_off,
                                                                 uint32_t bytes) {
    volatile uint32_t *dma_state = BANZ_MEM_PTR(uint32_t, STOCK_DMA_STATE_BASE);
    volatile BanzDccmSlice *dc   = BANZ_MEM_PTR(BanzDccmSlice, BANZ_ARC_DCCM_TELEM_VA);
    uint32_t cached = dma_state[0];
    uint32_t hw0 = arc_lr_dma_status();
    if (hw0 != 0u) {
        arc_sr_dma_clear(hw0);
        cached |= hw0;
        dma_state[0] = cached;
    }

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
        while ((cached & wait_mask) != wait_mask) {
            if (iter >= BANZ_DMA_TIMEOUT_ITERS ||
                (arc_lr_count0() - t0) >= BANZ_DMA_TIMEOUT_CYCLES) {
                dma_state[0] = cached;
                dc->cmeta.dma_fatal = 1u;
                return BANZ_DMA_TIMEOUT;
            }
            uint32_t hw = arc_lr_dma_status();
            if (hw != 0u) {
                arc_sr_dma_clear(hw);
                cached |= hw;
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

/* Validate every field of BanzMoeCtrlBlockV5 (ABI v5 112 B, v4 96 B, or v3 80 B). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_validate_ctrl(volatile BanzDccmSlice *dc,
                                                             uint32_t ctrl_core_addr,
                                                             uint32_t w0) {
    const BanzMoeCtrlBlockV5 *c = (const BanzMoeCtrlBlockV5 *)(const void *)&dc->ctrl;
    uint32_t ver      = c->abi_version;
    uint32_t sz       = c->struct_size;
    uint32_t ctrl_len = BANZ_ARC_CTRL_SIZE_V4;
    uint16_t allowed  = BANZ_MOE_CTRL_FLAG_TELEM;

    if ((ver - BANZ_ARC_ABI_VERSION_V3) > (BANZ_ARC_ABI_VERSION - BANZ_ARC_ABI_VERSION_V3) ||
        sz != ((ver + 2u) << 4)) {
        return 0u;
    }
    if (ver == BANZ_ARC_ABI_VERSION) {
        if (c->v5_reserved != 0u || c->slot_meta_core_addr != 0u) {
            return 0u;
        }
        ctrl_len = BANZ_ARC_CTRL_SIZE_V5;
        allowed  = BANZ_MOE_CTRL_FLAGS_V5_MASK;
    } else if (ver == BANZ_ARC_ABI_VERSION_V3) {
        dc->ctrl.b_base_va     = 0ULL;
        dc->ctrl.expert_stride = 0ULL;
    }

    uint16_t flg = c->flags;
    uint32_t ns  = c->num_slots;
    uint32_t ne  = c->num_experts;
    if (c->reserved0 != 0u || (flg & (uint16_t)(~allowed)) != 0u ||
        (ns - 1u) >= BANZ_ARC_MAX_SLOTS ||
        ((w0 >> 16) & 0xFFu) >= ns ||
        (ne - 1u) >= BANZ_ARC_MAX_EXPERTS) {
        return 0u;
    }

    if (c->sob_dcore > BANZ_ARC_MAX_SOB_DCORE ||
        c->sob_id > BANZ_ARC_MAX_SOB_ID ||
        c->sob_target > BANZ_ARC_MAX_SOB_TARGET ||
        c->wait_sob > 1u ||
        ((w0 & BANZ_MOE_W0_WAIT_SOB_BIT) != 0u && c->wait_sob == 0u)) {
        return 0u;
    }

    if (c->b_min_va > c->b_max_va) {
        return 0u;
    }

    if (c->hbm_min_core_addr < BANZ_ARC_CORE_ADDR_MIN_GLOBAL ||
        c->hbm_max_core_addr > BANZ_ARC_CORE_ADDR_MAX_GLOBAL ||
        !banz_ctrl_range_ok(dc, ctrl_core_addr, ctrl_len) ||
        !banz_ctrl_range_ok(dc, c->expert_ids_core_addr,
                            ((ns + 1u) & ~1u) << 2)) {
        return 0u;
    }

    if (ver == BANZ_ARC_ABI_VERSION) {
        if (c->active_slots_core_addr != 0u &&
            !banz_ctrl_range_ok(dc, c->active_slots_core_addr, 8u)) {
            return 0u;
        }
        if ((flg & BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH) != 0u) {
            if (ne > BANZ_V5_PACKED_MAX_EXPERTS ||
                !banz_ctrl_range_ok(dc, c->dyn_cfg_core_addr, sizeof(BanzV5DynBase))) {
                return 0u;
            }
        } else if (c->dyn_cfg_core_addr != 0u) {
            return 0u;
        }
    }

    if (c->expert_stride != 0ULL) {
        if (c->b_base_va == 0ULL) {
            return 0u;
        }
        return (banz_add_scaled_u64(c->b_base_va, c->expert_stride, ne - 1u) != 0ULL) ? 1u : 0u;
    }
    if (c->b_base_va != 0ULL ||
        !banz_ctrl_range_ok(dc, c->expert_tbl_core_addr, ne << 3)) {
        return 0u;
    }
    return 1u;
}

/* Validate cached BanzV5DynBase after Aux DMA into DCCM 0x800022d0. */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_validate_v5_dyn(volatile const BanzDccmSlice *dc) {
    uint64_t a_base = dc->u.v5.dyn.a_base_va;
    uint64_t c_base = dc->u.v5.dyn.c_base_va;
    uint32_t a_str  = dc->u.v5.dyn.a_row_stride;
    uint32_t c_str  = dc->u.v5.dyn.c_row_stride;
    if ((a_base == 0ULL) != (c_base == 0ULL)) {
        return 0u;
    }
    if (a_base != 0ULL &&
        ((((uint32_t)a_base | (uint32_t)c_base | a_str | c_str) & 7u) != 0u ||
         a_str > BANZ_V5_MAX_ROW_STRIDE || c_str > BANZ_V5_MAX_ROW_STRIDE)) {
        return 0u;
    }
    uint32_t ttbl = dc->u.v5.dyn.tier_tbl_core_addr;
    if (ttbl != 0u && !banz_ctrl_range_ok(dc, ttbl, BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry))) {
        return 0u;
    }
    return 1u;
}

/* Step 2B early-stop + trailing empty-slot jump across current 256B DCCM ECB chunk (4 args fit r0..r3). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_handle_early_stop(
    volatile BanzDccmSlice *dc,
    uint32_t prod,
    uint32_t tbits,
    const uint32_t *cmd_ptr) {
    uint32_t flg      = dc->ctrl.flags;
    uint32_t w0       = cmd_ptr[0];
    uint32_t skip_cnt = 0u;
    dc->v5s.last_slot = (uint8_t)(w0 >> 16);
    banz_emit_null_or_nop(prod, w0, (flg & BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP));
    if ((flg & BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP) != 0u &&
        (w0 & (BANZ_MOE_W0_YIELD_BIT | BANZ_MOE_W0_SWTC_BIT)) == 0u) {
        uint32_t stat_base = *BANZ_MEM_PTR(uint32_t, STOCK_STAT_ECB_BASE_ADDR);
        uint32_t cur_va    = banz_ptr_to_arc_va(cmd_ptr);
        uint32_t cur_off   = cur_va - stat_base;
        if (cur_va != 0u && cur_off < 512u) {
            uint32_t chunk_end      = (cur_off & ~0xFFu) + 256u;
            uint32_t end_off        = *BANZ_MEM_PTR(uint32_t, STOCK_STAT_ECB_END_ADDR);
            uint32_t limit_off      = (end_off > cur_off && end_off < chunk_end) ? end_off : chunk_end;
            uint32_t ctrl_core_addr = cmd_ptr[1];
            uint32_t expect_w0      = w0 & 0xFF00FF0Fu;
            uint32_t eff_slots      = (uint32_t)dc->v5s.active_slots;
            uint32_t tail_span      = dc->ctrl.num_slots - eff_slots;
            const uint32_t *np      = cmd_ptr + 2;
            uint32_t scan_off       = cur_off + 8u;
            limit_off -= 8u;
            while (scan_off <= limit_off) {
                uint32_t nw0 = np[0];
                if (np[1] != ctrl_core_addr ||
                    (nw0 & 0xFF00FFFFu) != expect_w0 ||
                    ((nw0 >> 16) & 0xFFu) - eff_slots >= tail_span) {
                    break;
                }
                ++skip_cnt;
                np += 2;
                scan_off += 8u;
            }
        }
    }
    if ((flg & BANZ_MOE_CTRL_FLAG_TELEM) != 0u) {
        dc->telem.total_calls += skip_cnt;
        dc->telem.null_descs  += skip_cnt;
        banz_record_telem(dc, tbits | TELEM_BIT_NULL, 0xFFFFFFFFu, BANZ_ERR_OK, dc->ctrl.wave_nonce);
    }
    return (skip_cnt != 0u) ? ((1u + skip_cnt) << 3) : 0u;
}

/* Tail-called Step 4..6 active/NULL slot dispatcher (keeps max stack depth < 100 B!). */
static __attribute__((noinline, optimize("Os"))) uint32_t banz_moe_dispatch_slot(volatile BanzDccmSlice *dc,
                                                                 uint32_t prod,
                                                                 uint32_t w0,
                                                                 uint32_t tbits) {
    uint32_t dyn_on   = (dc->ctrl.flags & BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH) != 0u ? 1u : 0u;
    uint32_t eid      = dc->u.eid16[((w0 >> 16) & 0xFFu) & (dyn_on != 0u ? 7u : 15u)];
    uint32_t slot_err = BANZ_ERR_OK;

    /* 4A. Unpack fw_v1.3+ 8-slot packed entry (eid:10, tier:2, force:1, row_off:15, rsvd:4) BEFORE any DMA. */
    if (dyn_on != 0u) {
        if ((eid & BANZ_V5_PACKED_RSVD_MASK) != 0u) {
            eid = 0xFFFFFFFFu;
            goto emit_inval;
        }
        eid &= BANZ_V5_PACKED_EID_MASK;
        if (eid == BANZ_V5_PACKED_NULL_EID) {
            eid = 0xFFFFFFFFu;
            goto emit_null;
        }
    } else if (eid == 0xFFFFFFFFu) {
        goto emit_null;
    }

    if (eid >= dc->ctrl.num_experts) {
        goto emit_inval;
    }

    /* 4B. Resolve eff_b (stride or legacy table DMA) + P2-10 [b_min_va, b_max_va] & wrap check. */
    uint64_t base_b = 0ULL;
    if (dc->ctrl.expert_stride != 0ULL) {
        base_b = banz_add_scaled_u64(dc->ctrl.b_base_va, dc->ctrl.expert_stride, eid);
        if (base_b == 0ULL) {
            goto emit_oob;
        }
    } else {
        uint32_t tbl_dma_rc = banz_aux_dma_read_sync(dc->ctrl.expert_tbl_core_addr + (eid << 3),
                                                     offsetof(BanzDccmSlice, scratch8), 8u);
        if (tbl_dma_rc == BANZ_DMA_BUSY) {
            goto disp_dma_busy;
        }
        if (tbl_dma_rc != BANZ_DMA_OK) {
            goto disp_dma_timeout;
        }
        base_b = ((uint64_t)dc->scratch8[1] << 32) | (uint64_t)dc->scratch8[0];
    }

    int64_t  delta_s = dc->ctrl.delta_b[*BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR) & 1u];
    uint64_t eff_b   = base_b + (uint64_t)delta_s;
    uint32_t wrapped = (delta_s >= 0) ? (eff_b < base_b ? 1u : 0u)
                                      : (eff_b > base_b ? 1u : 0u);
    uint64_t b_max   = dc->ctrl.b_max_va;
    if (wrapped != 0u || (b_max != 0ULL && (eff_b < dc->ctrl.b_min_va || eff_b > b_max))) {
        goto emit_oob;
    }

    /* 4C/4D. DCCM-cached V5 tier entry + A/C scaling, atomic 8-slot CQ4 check, then emit packet(s)! */
    uint32_t push_tier = 0u; /* 0 = none, 1..4 = m_tier + 1 */
    uint64_t ea        = 0ULL;
    uint64_t ec        = 0ULL;
    if ((dc->ctrl.flags & BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH) != 0u) {
        uint32_t packed = dc->u.eid16[(w0 >> 16) & 7u];
        uint32_t m_tier = (packed >> 10) & 3u;
        if (dc->u.v5.dyn.tier_tbl_core_addr != 0u &&
            (((packed >> 12) & 1u) != 0u || m_tier != (uint32_t)dc->v5s.last_tier)) {
            volatile const BanzV5TierEntry *te = &((volatile const BanzV5TierEntry *)(dc + 1))[m_tier];
            uint32_t tlo = te->qman_va_lo;
            uint32_t tsz = te->qman_bytes;
            if (((tlo | tsz) & 7u) != 0u ||
                (tsz - 1u) >= BANZ_V5_MAX_TIER_QMAN_BYTES ||
                (dc->u.v5.dyn.tier_va_hi == 0u && tlo == 0u)) {
                goto emit_inval;
            }
            push_tier = m_tier + 1u;
        }
        if (dc->u.v5.dyn.a_base_va != 0ULL) {
            uint32_t row_off = (packed >> 13) & 0x7FFFu;
            ea = banz_add_scaled_u64(dc->u.v5.dyn.a_base_va, (uint64_t)dc->u.v5.dyn.a_row_stride, row_off);
            ec = banz_add_scaled_u64(dc->u.v5.dyn.c_base_va, (uint64_t)dc->u.v5.dyn.c_row_stride, row_off);
            if (ea == 0ULL || ec == 0ULL) {
                goto emit_oob;
            }
        }
    }

    uint32_t rc = 0u;
    if (push_tier != 0u && !banz_cq4_has_space(prod, 2u)) {
        rc = 1u;
        goto disp_ret;
    }

    /* Pre-fill single DCCM ring slot (8x64B ring: 48/56 B combined A/C/B/CMD or 24/32 B legacy). */
    uint32_t need_tier = (push_tier != 0u) ? 1u : 0u;
    uint32_t ring_off  = banz_ring_off((prod + need_tier) & 0xFu);
    volatile uint32_t *pkt = BANZ_MEM_PTR(uint32_t, 0x80000000u + ring_off);
    volatile uint32_t *wp  = pkt;
    uint32_t eb_lo = (uint32_t)(eff_b & 0xFFFFFFFFu);
    uint32_t eb_hi = (uint32_t)(eff_b >> 32);
    if (ea != 0ULL) {
        uint32_t ec_lo = (uint32_t)(ec & 0xFFFFFFFFu);
        uint32_t ec_hi = (uint32_t)(ec >> 32);
        *wp++ = 4u;
        *wp++ = QMAN_WREG_BULK_COUT1_MB0;
        *wp++ = ec_lo;
        *wp++ = ec_hi;
        *wp++ = ec_lo;
        *wp++ = ec_hi;
        *wp++ = (uint32_t)(ea & 0xFFFFFFFFu);
        *wp++ = (uint32_t)(ea >> 32);
        *wp++ = eb_lo;
        *wp++ = eb_hi;
    } else {
        *wp++ = eb_lo;
        *wp++ = QMAN_WREG32_B_LO;
        *wp++ = eb_hi;
        *wp++ = QMAN_WREG32_B_HI;
    }
    *wp++ = BANZ_MME_CMD_ACTIVE_HARDCODED;
    *wp++ = QMAN_WREG32_CMD_MB;
    if ((w0 & (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT)) != 0u) {
        *wp++ = 0u;
        *wp++ = ((w0 & BANZ_MOE_W0_SWTC_BIT) != 0u) ? QMAN_NOP_EB_SWTC_MB : QMAN_NOP_EB_MB;
    }
    uint32_t n_dw = (uint32_t)(wp - pkt);
    if (push_tier != 0u) {
        uint32_t mt = push_tier - 1u;
        volatile const BanzV5TierEntry *te = &((volatile const BanzV5TierEntry *)(dc + 1))[mt];
        banz_push_static_cq_raw(prod, dc->u.v5.dyn.tier_va_hi, te->qman_va_lo, te->qman_bytes);
        prod = (prod + 1u) & 0xFu;
        dc->v5s.last_tier = (uint8_t)mt;
    }
    banz_push_static_cq_dccm_off(prod, ring_off, n_dw);
    tbits |= TELEM_BIT_ACTIVE;
    goto finish_telem;

emit_inval:
    slot_err = BANZ_ERR_INVALID_INPUT;
    goto emit_null;
emit_oob:
    slot_err = BANZ_ERR_WEIGHT_VA_OOB;
emit_null:
    banz_emit_null_or_nop(prod, w0, 0u);
    tbits |= TELEM_BIT_NULL;

finish_telem:
    dc->v5s.last_slot = (uint8_t)(w0 >> 16);
    if ((dc->ctrl.flags & BANZ_MOE_CTRL_FLAG_TELEM) != 0u || slot_err != BANZ_ERR_OK) {
        rc = banz_record_telem(dc, tbits, eid, slot_err, dc->ctrl.wave_nonce);
    }
    goto disp_ret;

disp_dma_busy:
    banz_invalidate_caches(dc);
    rc = 1u;
disp_ret:
    return rc;

disp_dma_timeout:
    dc->scratch8[0] = eid;
    return banz_fail_inval_tail(dc, prod, w0,
                                FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, tbits,
                                          FAIL_FLAG_CTRL_NONCE | FAIL_FLAG_SCRATCH_EID));
}

/* Returns 0 on completion (r12 += 8), 1 to yield, or >= 8 even byte delta for trailing empty-slot jump. */
__attribute__((optimize("Os"))) uint32_t banz_moe_handle_op9(uint32_t *cmd_ptr) {
    uint32_t w0             = cmd_ptr[0];
    uint32_t ctrl_core_addr = cmd_ptr[1];
    uint32_t rc             = 0u;

    uint32_t cpu_index = (w0 >> 8) & 0xFFu;
    if (cpu_index != 0xFEu && cpu_index != *BANZ_MEM_PTR(uint8_t, STOCK_CPU_ID_ADDR)) {
        cmd_ptr[0] = w0 & ~BANZ_MOE_W0_YIELD_BIT;
        goto op9_ret;
    }

    volatile BanzDccmSlice *dc = BANZ_MEM_PTR(BanzDccmSlice, BANZ_ARC_DCCM_TELEM_VA);

    /* Check Static CQ space against BOTH IFIFO_CI (cons[1]) and CQ_CTL_CI_4 (0xF4A0A888) for 8x64B ring (cap = 8). */
    uint32_t prod = BANZ_MEM_PTR(uint32_t, STOCK_ENG_CTX_BASE)[13];
    if (!banz_cq4_has_space(prod, 1u)) {
        rc = 1u;
        goto op9_ret;
    }

    uint32_t tbits       = 0u;
    uint32_t fail_packed = 0u;

    /* P2-2: Sticky DCCM fatal flag check BEFORE touching Aux DMA ch3! */
    if (dc->cmeta.dma_fatal != 0u) {
        fail_packed = FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, 0u, 0u);
        goto op9_fail;
    }

    /* 0. Pre-DMA validation of word0 opcode/flags & ctrl_core_addr alignment/window (96 B minimum). */
    if ((w0 & 0xFu) != ECB_CMD_BANZ_MOE_EXEC ||
        (w0 & (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT)) ==
            (BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT) ||
        !banz_aligned_range_ok(ctrl_core_addr, BANZ_ARC_CTRL_SIZE_V4,
                               BANZ_ARC_CORE_ADDR_MIN_GLOBAL, BANZ_ARC_CORE_ADDR_MAX_GLOBAL)) {
        fail_packed = FAIL_PACK(BANZ_ERR_INVALID_INPUT, 0u, 0u);
        goto op9_fail;
    }

    /* 1. Fetch or reuse cached BanzMoeCtrlBlock (96 B first; +16 B V5 extension ONLY when abi_version == 5).
     *    Monotonic slot check (last_slot == 0xFF || slot > last_slot) supports both normal (slot 0)
     *    and even/odd 2-MME Engine 1 (starting at slot 1) consecutive waves! */
    uint32_t slot = (w0 >> 16) & 0xFFu;
    uint32_t drc = BANZ_DMA_OK;
    if (dc->cmeta.valid == 1u &&
        dc->cmeta.ctrl_core_addr == ctrl_core_addr &&
        dc->cmeta.cached_epoch == (uint8_t)(w0 >> 24) &&
        (dc->v5s.last_slot == 0xFFu || slot > (uint32_t)dc->v5s.last_slot)) {
        tbits = TELEM_BIT_CACHE_HIT;
    } else {
        banz_invalidate_caches(dc);
        drc = banz_aux_dma_read_sync(ctrl_core_addr,
                                     offsetof(BanzDccmSlice, ctrl),
                                     BANZ_ARC_CTRL_SIZE_V4);
        if (drc != BANZ_DMA_OK) {
            goto op9_ctrl_dma_err;
        }
        if (dc->ctrl.abi_version == BANZ_ARC_ABI_VERSION) {
            if (dc->ctrl.struct_size != BANZ_ARC_CTRL_SIZE_V5 ||
                ctrl_core_addr > (BANZ_ARC_CORE_ADDR_MAX_GLOBAL - (BANZ_ARC_CTRL_SIZE_V5 - 1u))) {
                goto op9_fail_invalid;
            }
            drc = banz_aux_dma_read_sync(ctrl_core_addr + BANZ_ARC_CTRL_SIZE_V4,
                                         offsetof(BanzDccmSlice, ctrl) + BANZ_ARC_CTRL_SIZE_V4,
                                         BANZ_ARC_CTRL_SIZE_V5 - BANZ_ARC_CTRL_SIZE_V4);
            if (drc != BANZ_DMA_OK) {
                goto op9_ctrl_dma_err;
            }
        }
    }

    if (!banz_validate_ctrl(dc, ctrl_core_addr, w0)) {
        goto op9_fail_invalid;
    }

    if ((tbits & TELEM_BIT_CACHE_HIT) == 0u) {
        dc->cmeta.ctrl_core_addr = ctrl_core_addr;
        dc->cmeta.cached_epoch   = (uint8_t)(w0 >> 24);
        dc->cmeta.valid          = 1u;
    }

    /* 2. Validated (sob_dcore, sob_id) wrap-safe bounded SOB poll. */
    if ((w0 & BANZ_MOE_W0_WAIT_SOB_BIT) != 0u) {
        dc->cmeta.burst_valid = 0u;
        dc->v5s.active_valid  = 0u;
        dc->v5s.last_tier     = 0xFFu;
        uint32_t sob_addr = BANZ_GAUDI2_SM_SOB_BASE
                          + ((uint32_t)dc->ctrl.sob_dcore << 21)
                          + ((uint32_t)dc->ctrl.sob_id << 2);
        uint32_t target   = (uint32_t)dc->ctrl.sob_target & 0x7FFFu;
        uint32_t t0       = arc_lr_count0();
        uint32_t reached  = 0u;

        for (uint32_t spin = 0u; spin < BANZ_SOB_TIMEOUT_ITERS; ++spin) {
            uint32_t val = arc_ld_di(sob_addr) & 0x7FFFu;
            if (((val - target) & 0x7FFFu) < 0x4000u) {
                reached = 1u;
                break;
            }
            if ((arc_lr_count0() - t0) >= BANZ_SOB_TIMEOUT_CYCLES) {
                break;
            }
        }
        if (!reached) {
            banz_emit_null_or_nop(prod, w0, 0u);
            tbits |= TELEM_BIT_NULL;
            fail_packed = BANZ_ERR_SOB_TIMEOUT;
            goto op9_telem;
        }
        tbits |= TELEM_BIT_SOB_WAIT;
    }

    /* 2B. ABI v5 active_slots fetch + fast trailing empty-slot chunk jump in V5_EARLY_NOOP mode! */
    uint32_t dyn_on = (dc->ctrl.flags & BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH) != 0u ? 1u : 0u;
    uint32_t eff_num_slots = dc->ctrl.num_slots;
    if (dc->ctrl.abi_version == BANZ_ARC_ABI_VERSION && dc->ctrl.active_slots_core_addr != 0u) {
        if (dc->v5s.active_valid != 1u) {
            drc = banz_aux_dma_read_sync(dc->ctrl.active_slots_core_addr,
                                         offsetof(BanzDccmSlice, scratch8), 8u);
            if (drc != BANZ_DMA_OK) {
                goto op9_dma_err;
            }
            uint32_t raw_act = dc->scratch8[0];
            if (raw_act > eff_num_slots) {
                raw_act = eff_num_slots;
            }
            dc->v5s.active_slots = (uint16_t)raw_act;
            dc->v5s.active_valid = 1u;
        }
        eff_num_slots = (uint32_t)dc->v5s.active_slots;
        if (slot >= eff_num_slots) {
            rc = banz_handle_early_stop(dc, prod, tbits, cmd_ptr);
            goto op9_ret;
        }
    }

    /* 2C. ABI v5 dynamic config + tier_tbl[4] (32 B) cached once per wave in DCCM when V5_DYN_PATCH set! */
    if (dyn_on != 0u) {
        if (dc->v5s.dyn_valid != 1u) {
            drc = banz_aux_dma_read_sync(dc->ctrl.dyn_cfg_core_addr,
                                         offsetof(BanzDccmSlice, u.v5.dyn),
                                         sizeof(BanzV5DynBase));
            if (drc != BANZ_DMA_OK) {
                goto op9_dma_err;
            }
            if (!banz_validate_v5_dyn(dc)) {
                goto op9_fail_invalid;
            }
            dc->v5s.dyn_valid = 1u;
        }
        if (dc->v5s.tier_valid != 1u && dc->u.v5.dyn.tier_tbl_core_addr != 0u) {
            drc = banz_aux_dma_read_sync(dc->u.v5.dyn.tier_tbl_core_addr,
                                         BANZ_ARC_DCCM_TIER_TBL_VA - BANZ_ARC_DCCM_TELEM_VA,
                                         BANZ_V5_MAX_TIERS * sizeof(BanzV5TierEntry));
            if (drc != BANZ_DMA_OK) {
                goto op9_dma_err;
            }
            dc->v5s.tier_valid = 1u;
        }
    }

    /* 3. Burst-DMA expert_ids (16 slots V3/V4/V5-early, 8 packed slots in V5-dyn: 1 single Aux DMA!). */
    uint32_t burst_slots = (dyn_on != 0u) ? BANZ_ARC_V5_PACKED_BURST_SLOTS : BANZ_ARC_EID_BURST_SLOTS;
    uint32_t burst_base  = slot & ~(burst_slots - 1u);
    if (dc->cmeta.burst_valid != 1u || dc->cmeta.burst_base_slot != (uint8_t)burst_base) {
        dc->cmeta.burst_valid = 0u;
        uint32_t rem         = eff_num_slots - burst_base;
        uint32_t take        = (rem > burst_slots) ? burst_slots : rem;
        uint32_t burst_bytes = ((take + 1u) & ~1u) << 2;
        drc = banz_aux_dma_read_sync(dc->ctrl.expert_ids_core_addr + (burst_base << 2),
                                     offsetof(BanzDccmSlice, u.eid16), burst_bytes);
        if (drc != BANZ_DMA_OK) {
            goto op9_dma_err;
        }
        dc->cmeta.burst_base_slot = (uint8_t)burst_base;
        dc->cmeta.burst_valid     = 1u;
    }

    /* Sibling tail-call frees op9 stack frame completely before Step 4..6 slot dispatch! */
    return banz_moe_dispatch_slot(dc, prod, w0, tbits);

op9_ctrl_dma_err:
    if (drc == BANZ_DMA_BUSY) {
        rc = 1u;
        goto op9_ret;
    }
    fail_packed = FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, 0u, 0u);
    goto op9_fail;

op9_dma_err:
    if (drc == BANZ_DMA_BUSY) {
        banz_invalidate_caches(dc);
        rc = 1u;
        goto op9_ret;
    }
    fail_packed = FAIL_PACK(BANZ_ERR_DMA_TIMEOUT, tbits, FAIL_FLAG_CTRL_NONCE);
    goto op9_fail;

op9_fail_invalid:
    fail_packed = FAIL_PACK(BANZ_ERR_INVALID_INPUT, tbits, FAIL_FLAG_CTRL_NONCE);
op9_fail:
    rc = banz_fail_inval_tail(dc, prod, w0, fail_packed);
    goto op9_ret;

op9_telem:
    rc = banz_record_telem(dc, tbits, 0xFFFFFFFFu, fail_packed, dc->ctrl.wave_nonce);

op9_ret:
    return rc;
}
