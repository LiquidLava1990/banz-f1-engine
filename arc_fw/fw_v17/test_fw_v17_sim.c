/* SPDX-License-Identifier: Apache-2.0
 * CPU-Only Behavioral Unit & Stress Tests for fw_v1.7 "ARC Turbo" `banz_moe_handler_v17.c` (compiled
 * with -DBANZ_HOST_SIM). The EXACT production C handler runs against simulated ARC DCCM, HBM, Aux DMA
 * ch3, Timer0, Static CQ4 (IFIFO_CI + live LBW CQ_CTL_CI_4 @ 0xF4A0A888) and two independent SOBs.
 * fw_v1.6 `banz_moe_handler_v16.c` is linked alongside (renamed banz_moe_handle_op9_v16) as the
 * bit-exact reference: T1 / T2 / T3 must not change a single CQ4 push, yield or telemetry word.
 *   SIM 1: F5 v5-only slimming (ONE 112 B ctrl DMA; v3 / v4 / size / stride==0 / no DYN_PATCH /
 *          mid_wave_cfg negatives fail closed; pre-DMA 112 B window)
 *   SIM 2: F1 prologue (ctrl + dyn + tier DMAs strictly BEFORE the first SOB poll; DMA BUSY yield and
 *          DMA timeout fail-closed BEFORE the SOB with zero polls)
 *   SIM 3: F4 MID_SIGNAL (signal slot, next-slot restore, early-end signal + tail packet, even/odd,
 *          NULL signal slot, B-only packet, split 1, INTER_EB tail, 0 active slots)
 *   SIM 4: F4 MID_WAIT (poll before the first slot >= split, once per wave, timeout fail-closed)
 *   SIM 5: F4 yield / resume across the split (CQ4 full, 2-entry final signal, pending restore,
 *          burst DMA BUSY after the wait, DRAIN_ONE backpressure)
 *   SIM 6: fw_v1.6 differential: 256 waves (mid-wave on, 4 consumer models) bit-exact vs fw_v1.6
 *   SIM 7: 147K wave-loop stress, every wave differential vs fw_v1.6
 *   SIM 8: T1 cached CQ4 CI (>= 6x fewer CQ_CTL_CI_4 reads, lagging-CI choice, stale-cache drop)
 *   SIM 9: T2 pow2 stride fast path (pow2 / non-pow2 / overflow vs 128-bit reference, live hits)
 *   SIM 10: T3 local producer (CQ4 wrap starts 0/7/13/15, ctx[13] in sync) + main SOB timeout trim
 */
#include "banz_arc_abi_v5.h"
#include "banz_host_sim_hooks.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t banz_moe_handle_op9(uint32_t *cmd_ptr);
uint32_t banz_moe_handle_op9_v16(uint32_t *cmd_ptr);

typedef uint32_t (*OpFn)(uint32_t *cmd_ptr);
static OpFn g_op = banz_moe_handle_op9;

#define SIM_DCCM_BASE       0x80000000u
#define SIM_DCCM_SIZE       0x8000u
#define SIM_HBM_BASE        0x40000000u
#define SIM_HBM_SIZE        0x40000u
#define SIM_SHM_BASE        0x50000000u
#define SIM_SHM_SIZE        0x10000u

#define SIM_CQ_LO_REG       0xF0001000u
#define SIM_CQ_HI_REG       0xF0001004u
#define SIM_CQ_TS_REG       0xF0001008u
#define SIM_CQ_CT_REG       0xF000100Cu
#define SIM_CQ4_CTL_CI_REG  0xF4A0A888u

#define SIM_MAX_PUSHES      512u
#define SIM_NONE            0xFFFFFFFFu

#define DW_CMD_MB           0x81B00400u
#define DW_SO_DW0           0x01B14800u
#define DW_SO_ADDR0         0x01B14C00u
#define DW_NOP_SWTC         0xEA000000u
#define DW_NOP_EB           0xAA000000u

typedef struct SimCqPush {
    uint32_t ptr_hi;
    uint32_t ptr_lo;
    uint32_t ring_off;
    uint32_t bytes;
    uint32_t is_dccm;
    uint32_t dwords[16];
} SimCqPush;

typedef struct SimSob {
    uint32_t addr;
    uint32_t val;
    uint32_t signal_after_polls;
    uint32_t signal_val;
    uint32_t polls;
} SimSob;

typedef struct SimState {
    uint8_t   dccm[SIM_DCCM_SIZE];
    uint8_t   hbm[SIM_HBM_SIZE];
    uint8_t   shm[SIM_SHM_SIZE];

    uint32_t  count0;
    uint32_t  count0_step;
    uint32_t  dma_status;
    uint32_t  dma_trigger_count;
    uint32_t  dma_force_timeout;
    uint32_t  dma_fail_on_trigger;
    uint32_t  dma_next_hw_tag;
    uint32_t  dma_log_bytes[64];
    uint32_t  dma_log_dst[64];
    uint32_t  dma_log_count;
    uint32_t  dma_at_first_sob_poll;
    uint32_t  pushes_at_first_sob2_poll;

    SimSob    sob;   /* main WAIT_SOB */
    SimSob    sob2;  /* MID_WAIT SOB */

    uint32_t  cq_hi;
    uint32_t  cq_lo;
    uint32_t  cq_ts;
    uint32_t  cq4_ctl_ci;
    uint32_t  cq4_ctl_ci_reads;  /* LBW ld.di reads of CQ_CTL_CI_4 (T1 metric) */
    uint32_t  auto_consume;      /* 1 = the QMAN consumes every push instantly (live HW model) */
    uint32_t  pow2_hits;         /* T2 pow2 fast-path hits */
    uint32_t  cq_pushes;
    uint32_t  cq_ring_collisions;
    uint8_t   ring_in_flight[8];
    uint8_t   cq_slot_mask[16];
    SimCqPush pushes[SIM_MAX_PUSHES];
} SimState;

static SimState g_sim;
static int g_pass = 0;
static int g_fail = 0;

static void sim_check(int cond, const char *msg) {
    if (cond) {
        ++g_pass;
        printf("  [PASS] %s\n", msg);
    } else {
        ++g_fail;
        printf("  [FAIL] %s\n", msg);
    }
}

void *banz_sim_translate(uint32_t arc_addr) {
    if (arc_addr >= SIM_DCCM_BASE && arc_addr < SIM_DCCM_BASE + SIM_DCCM_SIZE) {
        return g_sim.dccm + (arc_addr - SIM_DCCM_BASE);
    }
    if (arc_addr >= SIM_HBM_BASE && arc_addr < SIM_HBM_BASE + SIM_HBM_SIZE) {
        return g_sim.hbm + (arc_addr - SIM_HBM_BASE);
    }
    if (arc_addr >= SIM_SHM_BASE && arc_addr < SIM_SHM_BASE + SIM_SHM_SIZE) {
        return g_sim.shm + (arc_addr - SIM_SHM_BASE);
    }
    fprintf(stderr, "[SIM FATAL] Invalid ARC address translation 0x%08X\n", arc_addr);
    abort();
}

uint32_t banz_sim_ptr_to_arc_va(const void *ptr) {
    const uint8_t *p = (const uint8_t *)ptr;
    if (p >= g_sim.dccm && p < g_sim.dccm + SIM_DCCM_SIZE) {
        return SIM_DCCM_BASE + (uint32_t)(p - g_sim.dccm);
    }
    return 0u;
}

static uint32_t sim_sob_poll(SimSob *s) {
    ++s->polls;
    if (s->signal_after_polls != 0u && s->polls >= s->signal_after_polls) {
        s->val = s->signal_val;
    }
    return s->val;
}

uint32_t banz_sim_ld_di(uint32_t addr) {
    if (addr == SIM_CQ4_CTL_CI_REG) {
        ++g_sim.cq4_ctl_ci_reads;
        return g_sim.cq4_ctl_ci;
    }
    if (g_sim.sob.addr != 0u && addr == g_sim.sob.addr) {
        if (g_sim.dma_at_first_sob_poll == SIM_NONE) {
            g_sim.dma_at_first_sob_poll = g_sim.dma_trigger_count;
        }
        return sim_sob_poll(&g_sim.sob);
    }
    if (g_sim.sob2.addr != 0u && addr == g_sim.sob2.addr) {
        if (g_sim.pushes_at_first_sob2_poll == SIM_NONE) {
            g_sim.pushes_at_first_sob2_poll = g_sim.cq_pushes;
        }
        return sim_sob_poll(&g_sim.sob2);
    }
    uint32_t v = 0u;
    memcpy(&v, banz_sim_translate(addr), 4u);
    return v;
}

void banz_sim_pow2_hit(void) {
    ++g_sim.pow2_hits;
}

static void sim_drain_cq_to(uint32_t target_ci);

static void sim_record_push(void) {
    uint32_t idx = g_sim.cq_pushes++;
    uint32_t is_dccm = (g_sim.cq_hi == 0u && g_sim.cq_lo >= 0x00100000u && g_sim.cq_lo < 0x00108000u) ? 1u : 0u;
    uint32_t ring_off = is_dccm ? (g_sim.cq_lo - 0x00100000u) : 0u;
    uint32_t cq_prod = ((uint32_t *)(g_sim.hbm + 0x3a018u))[13] & 0xFu;
    g_sim.cq_slot_mask[cq_prod] = 0u;
    if (is_dccm && ring_off >= BANZ_ARC_DCCM_PKT_RING_OFF &&
        ring_off < BANZ_ARC_DCCM_PKT_RING_OFF + (BANZ_ARC_DCCM_PKT_RING_SLOTS * 64u)) {
        uint32_t r0 = (ring_off - BANZ_ARC_DCCM_PKT_RING_OFF) >> 6;
        if (g_sim.cq_ts > 64u || g_sim.cq_ts == 0u || (g_sim.cq_ts & 7u) != 0u) {
            fprintf(stderr, "[SIM FATAL] Ring packet size: off=0x%x bytes=%u\n", ring_off, g_sim.cq_ts);
            abort();
        }
        if (g_sim.ring_in_flight[r0] != 0u) {
            ++g_sim.cq_ring_collisions;
        }
        g_sim.ring_in_flight[r0] = 1u;
        g_sim.cq_slot_mask[cq_prod] |= (uint8_t)(1u << r0);
    }
    if (idx < SIM_MAX_PUSHES) {
        SimCqPush *p = &g_sim.pushes[idx];
        p->ptr_hi   = g_sim.cq_hi;
        p->ptr_lo   = g_sim.cq_lo;
        p->ring_off = ring_off;
        p->bytes    = g_sim.cq_ts;
        p->is_dccm  = is_dccm;
        memset(p->dwords, 0, sizeof(p->dwords));
        if (is_dccm && p->bytes <= sizeof(p->dwords)) {
            memcpy(p->dwords, g_sim.dccm + ring_off, p->bytes);
        }
    }
    if (g_sim.auto_consume != 0u) {
        sim_drain_cq_to(cq_prod + 1u); /* live QMAN: this entry is consumed before the next ARC check */
    }
}

void banz_sim_st_di(uint32_t addr, uint32_t val) {
    if (addr == SIM_CQ_HI_REG) { g_sim.cq_hi = val; return; }
    if (addr == SIM_CQ_LO_REG) { g_sim.cq_lo = val; return; }
    if (addr == SIM_CQ_TS_REG) { g_sim.cq_ts = val; return; }
    if (addr == SIM_CQ_CT_REG) { sim_record_push(); return; }
    memcpy(banz_sim_translate(addr), &val, 4u);
}

uint32_t banz_sim_lr_count0(void) {
    g_sim.count0 += g_sim.count0_step;
    return g_sim.count0;
}

uint32_t banz_sim_lr_dma_status(void) {
    return g_sim.dma_status;
}

void banz_sim_sr_dma_clear(uint32_t bits) {
    g_sim.dma_status &= ~bits;
}

void banz_sim_trigger_aux_dma_ch3(uint32_t src_core_addr, uint32_t dst_dccm_addr, uint32_t bytes) {
    if (bytes == 0u || (bytes & 7u) != 0u || (src_core_addr & 7u) != 0u || (dst_dccm_addr & 7u) != 0u ||
        dst_dccm_addr < BANZ_ARC_DCCM_TELEM_VA || dst_dccm_addr + bytes > BANZ_ARC_DCCM_WAVE_RUN_VA) {
        fprintf(stderr, "[SIM FATAL] Bad Aux DMA ch3: src=0x%08X dst=0x%08X bytes=%u\n",
                src_core_addr, dst_dccm_addr, bytes);
        abort();
    }
    ++g_sim.dma_trigger_count;
    if (g_sim.dma_log_count < 64u) {
        g_sim.dma_log_bytes[g_sim.dma_log_count] = bytes;
        g_sim.dma_log_dst[g_sim.dma_log_count++] = dst_dccm_addr;
    }
    uint32_t tag = (g_sim.dma_next_hw_tag + 1u) & 7u;
    g_sim.dma_next_hw_tag = tag;
    if (g_sim.dma_force_timeout ||
        (g_sim.dma_fail_on_trigger != 0u && g_sim.dma_trigger_count == g_sim.dma_fail_on_trigger)) {
        return;
    }
    (void)banz_sim_translate(src_core_addr + bytes - 1u);
    memcpy(banz_sim_translate(dst_dccm_addr), banz_sim_translate(src_core_addr), bytes);
    g_sim.dma_status |= (1u << (tag + 24u));
}

static uint32_t *sim_ctx(void)  { return (uint32_t *)(g_sim.hbm + 0x3a018u); }
static uint32_t *sim_cons(void) { return (uint32_t *)(g_sim.dccm + 0x0428u); }
static uint32_t *sim_dma_st(void) { return (uint32_t *)(g_sim.dccm + 0x20a0u); }
static uint8_t   sim_dccm_u8(uint32_t va) { return g_sim.dccm[va - SIM_DCCM_BASE]; }

static void sim_reset(uint8_t cpu_id) {
    memset(&g_sim, 0, sizeof(g_sim));
    g_sim.count0_step = 1000u;
    g_sim.dma_at_first_sob_poll = SIM_NONE;
    g_sim.pushes_at_first_sob2_poll = SIM_NONE;
    g_sim.hbm[0x3a005u] = cpu_id;
    uint32_t stat_b = 0x80001248u, acp_b = 0x80001848u;
    memcpy(g_sim.hbm + 0x3a278u, &stat_b, 4u);
    memcpy(g_sim.hbm + 0x3a360u, &acp_b, 4u);
    uint32_t *ctx = sim_ctx();
    ctx[0]  = 0x00100000u;
    ctx[4]  = SIM_CQ_LO_REG;
    ctx[5]  = SIM_CQ_HI_REG;
    ctx[6]  = SIM_CQ_TS_REG;
    ctx[7]  = SIM_CQ_CT_REG;
    ctx[23] = 0x000000FFu;
}

static void sim_drain_cq_to(uint32_t target_ci) {
    uint32_t cur = g_sim.cq4_ctl_ci & 0xFu;
    while (cur != (target_ci & 0xFu)) {
        uint8_t m = g_sim.cq_slot_mask[cur];
        for (uint32_t k = 0u; k < 8u; ++k) {
            if ((m & (1u << k)) != 0u) g_sim.ring_in_flight[k] = 0u;
        }
        g_sim.cq_slot_mask[cur] = 0u;
        cur = (cur + 1u) & 0xFu;
    }
    sim_cons()[1] = target_ci & 0xFu;
    g_sim.cq4_ctl_ci = target_ci & 0xFu;
}

static void sim_advance_cq_cons(void) {
    sim_drain_cq_to(sim_ctx()[13]);
}

static uint32_t make_w0(uint8_t cpu, uint8_t slot, uint8_t epoch, uint32_t flags) {
    return (uint32_t)ECB_CMD_BANZ_MOE_EXEC | flags | ((uint32_t)cpu << 8) |
           ((uint32_t)slot << 16) | ((uint32_t)epoch << 24);
}

static const BanzArcTelem *sim_hbm_telem(void) {
    return (const BanzArcTelem *)(g_sim.hbm + BANZ_ARC_HBM_TELEM_OFF);
}

/* ======================== Wave harness ======================== */
#define WL_CTRL_ADDR    (SIM_SHM_BASE + 0x0100u)
#define WL_ACTIVE_ADDR  (SIM_SHM_BASE + 0x0180u)
#define WL_DYN_ADDR     (SIM_SHM_BASE + 0x0200u)
#define WL_TIER_ADDR    (SIM_SHM_BASE + 0x0240u)
#define WL_EIDS_ADDR    (SIM_SHM_BASE + 0x0400u)
#define WL_B_BASE       0x105000000000ULL
#define WL_B_STRIDE     0x200000ULL
#define WL_SOB_ID       1022u
#define WL_MID_SOB_ID   2047u
#define WL_SOB_TARGET   5u
#define WL_DRAIN_FULL   0u
#define WL_DRAIN_ONE    1u   /* on yield: CQ_CTL_CI_4 +1, IFIFO_CI caught up (HW CI lags) */
#define WL_DRAIN_AUTO   2u   /* live consumer: every push retired instantly */
#define WL_DRAIN_ONE_SW 3u   /* on yield: CQ_CTL_CI_4 caught up, IFIFO_CI +1 (SW CI lags) */
#define WL_MAX_YIELDS   4096u
#define WL_EXP_LBU      (BANZ_GAUDI2_SM_SOB_LBU32_BASE + (WL_MID_SOB_ID << 2))

typedef struct WlCase {
    uint32_t num_slots;   /* ctrl.num_slots (1..256) */
    uint32_t raw_active;  /* raw active_slots word (clamped by firmware) */
    uint32_t use_active;  /* 1 = active_slots_core_addr set */
    uint32_t tiers;       /* 1 = tier_tbl[4] template pushes */
    uint32_t even_odd;    /* 1 = step 2, engine start slot == cpu_id */
    uint32_t early_noop;  /* 1 = V5_EARLY_NOOP */
    uint32_t wait_sob;    /* 1 = WAIT_SOB on the wave's first command */
    uint32_t term_bits;   /* SWTC, INTER_EB or 0 on the wave's final command */
    uint32_t null_mod;    /* slot s carries a NULL expert when s % null_mod == null_mod - 1 (0 = never) */
    uint32_t no_ac;       /* 1 = dyn a_base_va = c_base_va = 0 (16 B B-only head) */
    uint32_t mid_cfg;     /* ctrl.mid_wave_cfg (wave loop only) */
    uint32_t prod0;       /* starting CQ4 producer == both CIs (0..15, exercises the mod-16 wrap) */
} WlCase;

typedef struct WlResult {
    uint32_t rc_ok;
    uint32_t yields;
    uint32_t n_push;
    uint32_t dmas;
    uint32_t sob_polls;
    uint32_t sob2_polls;
    uint32_t swaps;
    uint32_t nulls;
    uint32_t err;
    uint32_t term_cnt;
    uint32_t term_last;
    uint32_t collisions;
    uint32_t cur_slot_after;
    uint32_t mid_pend_after;
    uint32_t ci_reads;
    uint32_t prod_after;
    uint32_t ci16_after;
} WlResult;

typedef struct MidScan {
    uint32_t sig;
    uint32_t rst;
    uint32_t sig_slot;
    uint32_t sig_push;
    uint32_t rst_push;
    uint32_t bad;
    uint32_t cmd_cnt;
} MidScan;

static SimCqPush g_ref_pushes[SIM_MAX_PUSHES];
static BanzArcTelem g_ref_telem;

static uint32_t wl_eff(const WlCase *wc) {
    if (wc->use_active == 0u) return wc->num_slots;
    return (wc->raw_active > wc->num_slots) ? wc->num_slots : wc->raw_active;
}
static uint32_t wl_start(const WlCase *wc, uint8_t cpu) { return (wc->even_odd != 0u) ? (uint32_t)cpu : 0u; }
static uint32_t wl_step(const WlCase *wc) { return (wc->even_odd != 0u) ? 2u : 1u; }
static uint32_t wl_split(const WlCase *wc) {
    return (wc->mid_cfg >> BANZ_V5_MID_CFG_SPLIT_SHIFT) & BANZ_V5_MID_CFG_SPLIT_MASK;
}

static uint32_t wl_live(const WlCase *wc, uint32_t s) {
    uint32_t is_null = (wc->null_mod != 0u && (s % wc->null_mod) == wc->null_mod - 1u) ? 1u : 0u;
    return (s < wl_eff(wc) && is_null == 0u) ? 1u : 0u;
}

static uint32_t wl_expected_swaps(const WlCase *wc, uint8_t cpu) {
    uint32_t n = 0u;
    for (uint32_t s = wl_start(wc, cpu); s < wl_eff(wc); s += wl_step(wc)) n += wl_live(wc, s);
    return n;
}

/* fw_v1.6: ONE 112 B ctrl + dyn + [tier] + [active] + one 8-slot burst per distinct base touched. */
static uint32_t wl_expected_dmas(const WlCase *wc, uint8_t cpu) {
    const uint32_t start = wl_start(wc, cpu);
    const uint32_t eff   = wl_eff(wc);
    uint32_t n = 2u + wc->tiers + wc->use_active;
    uint32_t last_base = SIM_NONE;
    for (uint32_t s = start; s < eff; s += wl_step(wc)) {
        if ((s & ~7u) != last_base) {
            ++n;
            last_base = s & ~7u;
        }
    }
    return n;
}

/* The ONE slot per engine per wave that carries MID_SIGNAL (SIM_NONE if none). */
static uint32_t wl_exp_sig_slot(const WlCase *wc, uint8_t cpu) {
    if ((wc->mid_cfg & BANZ_V5_MID_CFG_SIGNAL_BIT) == 0u) return SIM_NONE;
    const uint32_t eff = wl_eff(wc), step = wl_step(wc), split = wl_split(wc);
    for (uint32_t s = wl_start(wc, cpu); s < eff; s += step) {
        if (s < split && (s + step >= split || s + step >= eff)) return s;
    }
    return SIM_NONE;
}

/* 1 iff the engine dispatches some slot >= split, i.e. exactly one MID_WAIT poll sequence runs. */
static uint32_t wl_exp_mid_wait(const WlCase *wc, uint8_t cpu) {
    if ((wc->mid_cfg & BANZ_V5_MID_CFG_WAIT_BIT) == 0u) return 0u;
    for (uint32_t s = wl_start(wc, cpu); s < wl_eff(wc); s += wl_step(wc)) {
        if (s >= wl_split(wc)) return 1u;
    }
    return 0u;
}

static void wl_write_dyn(const WlCase *wc) {
    BanzV5TierEntry tiers[4] = {
        {0x30001000u, 96u}, {0x30002000u, 104u}, {0x30003000u, 112u}, {0x30004000u, 120u}
    };
    memcpy(banz_sim_translate(WL_TIER_ADDR), tiers, sizeof(tiers));
    BanzV5DynBase dyn = {(wc->no_ac != 0u) ? 0ULL : 0x106000000000ULL,
                         (wc->no_ac != 0u) ? 0ULL : 0x107000000000ULL, 2048u, 4096u,
                         (wc->tiers != 0u) ? WL_TIER_ADDR : 0u, 0x1080u};
    memcpy(banz_sim_translate(WL_DYN_ADDR), &dyn, sizeof(dyn));
}

static BanzMoeCtrlBlockV5 wl_make_ctrl(const WlCase *wc, uint32_t loop) {
    BanzMoeCtrlBlockV5 c;
    memset(&c, 0, sizeof(c));
    c.abi_version            = BANZ_ARC_ABI_VERSION;
    c.struct_size            = sizeof(BanzMoeCtrlBlockV5);
    c.expert_ids_core_addr   = WL_EIDS_ADDR;
    c.num_experts            = 256u;
    c.num_slots              = wc->num_slots;
    c.hbm_min_core_addr      = SIM_SHM_BASE;
    c.hbm_max_core_addr      = SIM_SHM_BASE + SIM_SHM_SIZE - 1u;
    c.wait_sob               = (wc->wait_sob != 0u) ? 1u : 0u;
    c.sob_id                 = WL_SOB_ID;
    c.sob_target             = WL_SOB_TARGET;
    c.wave_nonce             = 0x16160000u | wc->num_slots;
    c.delta_b[1]             = 0x1000;
    c.b_min_va               = WL_B_BASE;
    c.b_max_va               = WL_B_BASE + 256ULL * WL_B_STRIDE;
    c.b_base_va              = WL_B_BASE;
    c.expert_stride          = WL_B_STRIDE;
    c.active_slots_core_addr = (wc->use_active != 0u) ? WL_ACTIVE_ADDR : 0u;
    c.dyn_cfg_core_addr      = WL_DYN_ADDR;
    uint32_t flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
    flags |= (wc->early_noop != 0u) ? BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP : 0u;
    if (loop != 0u) {
        flags |= BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP;
        flags |= (wc->even_odd != 0u) ? BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD : 0u;
        c.mid_wave_cfg = wc->mid_cfg;
    }
    c.flags = (uint16_t)flags;
    return c;
}

static void wl_write_inputs(const WlCase *wc, uint32_t loop) {
    uint32_t eids[258];
    memset(eids, 0, sizeof(eids));
    for (uint32_t s = 0u; s < wc->num_slots; ++s) {
        uint32_t eid = (s * 7u + 3u) & 0xFFu;
        eids[s] = wl_live(wc, s) ? BANZ_V5_PACK_SLOT_PACKED(eid, (s >> 2) & 3u, s, 0u)
                                 : BANZ_V5_PACK_SLOT_PACKED(BANZ_V5_PACKED_NULL_EID, 0u, 0u, 0u);
    }
    memcpy(banz_sim_translate(WL_EIDS_ADDR), eids, ((wc->num_slots + 1u) & ~1u) * 4u);
    uint32_t act_pair[2] = {wc->raw_active, 0u};
    memcpy(banz_sim_translate(WL_ACTIVE_ADDR), act_pair, 8u);
    wl_write_dyn(wc);
    BanzMoeCtrlBlockV5 c = wl_make_ctrl(wc, loop);
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c, sizeof(c));
    g_sim.sob.addr  = BANZ_GAUDI2_SM_SOB_BASE + (WL_SOB_ID << 2);
    g_sim.sob.val   = WL_SOB_TARGET;
    g_sim.sob2.addr = BANZ_GAUDI2_SM_SOB_BASE + (WL_MID_SOB_ID << 2);
    g_sim.sob2.val  = WL_SOB_TARGET;
}

/* Retire exactly ONE CQ4 entry (aggressive CQ_CTL_CI_4 backpressure). */
static void wl_retire_one(void) {
    uint32_t ci = g_sim.cq4_ctl_ci & 0xFu;
    if (ci != (sim_ctx()[13] & 0xFu)) {
        sim_drain_cq_to(ci + 1u);
    }
    sim_cons()[1] = sim_ctx()[13];
}

/* Retire exactly ONE IFIFO_CI entry while CQ_CTL_CI_4 catches up (the SW CI is the lagging one). */
static void wl_retire_one_sw(void) {
    const uint32_t prod = sim_ctx()[13] & 0xFu;
    uint32_t sw = sim_cons()[1] & 0xFu;
    if (sw != prod) sw = (sw + 1u) & 0xFu;
    sim_drain_cq_to(prod);
    sim_cons()[1] = sw;
}

static void wl_retire(uint32_t drain_mode) {
    if (drain_mode == WL_DRAIN_ONE) {
        wl_retire_one();
    } else if (drain_mode == WL_DRAIN_ONE_SW) {
        wl_retire_one_sw();
    } else {
        sim_advance_cq_cons();
    }
}

static uint32_t sim_ci16(void) {
    return (uint32_t)sim_dccm_u8(BANZ_ARC_DCCM_CACHED_CI_VA) |
           ((uint32_t)sim_dccm_u8(BANZ_ARC_DCCM_CI_VALID_VA) << 8);
}

/* Re-run the SAME op9 command (as the stock ECB loop does with r12 unchanged) until it completes. */
static uint32_t wl_call(uint32_t *cmd, uint32_t drain_mode, WlResult *r) {
    uint32_t rc;
    uint32_t guard = 0u;
    while ((rc = g_op(cmd)) == 1u) {
        ++r->yields;
        if (++guard > WL_MAX_YIELDS) {
            r->rc_ok = 0u;
            return rc;
        }
        wl_retire(drain_mode);
    }
    if (rc != 0u) r->rc_ok = 0u;
    return rc;
}

static void wl_collect(WlResult *r) {
    const BanzArcTelem *t = sim_hbm_telem();
    r->n_push         = g_sim.cq_pushes;
    r->dmas           = g_sim.dma_trigger_count;
    r->sob_polls      = g_sim.sob.polls;
    r->sob2_polls     = g_sim.sob2.polls;
    r->swaps          = t->active_swaps;
    r->nulls          = t->null_descs;
    r->err            = t->err_code;
    r->collisions     = g_sim.cq_ring_collisions;
    r->cur_slot_after = sim_dccm_u8(BANZ_ARC_DCCM_V5_STATE_VA + 7u);
    r->mid_pend_after = sim_dccm_u8(BANZ_ARC_DCCM_MID_PEND_VA);
    r->ci_reads       = g_sim.cq4_ctl_ci_reads;
    r->prod_after     = sim_ctx()[13];
    r->ci16_after     = sim_ci16();
    uint32_t n =(r->n_push < SIM_MAX_PUSHES) ? r->n_push : SIM_MAX_PUSHES;
    for (uint32_t i = 0u; i < n; ++i) {
        const SimCqPush *p = &g_sim.pushes[i];
        if (p->is_dccm == 0u || p->bytes < 8u) continue;
        uint32_t last = p->dwords[(p->bytes >> 2) - 1u];
        if (last == DW_NOP_SWTC || last == DW_NOP_EB) {
            ++r->term_cnt;
            if (i + 1u == n) r->term_last = 1u;
        }
    }
}

/* loop == 0: per-slot op9 stream; loop == 1: ONE wave-loop op9. Pre-hook may perturb the sim. */
static WlResult wl_run(const WlCase *wc, uint8_t cpu, uint32_t loop, uint8_t epoch, uint32_t drain_mode) {
    WlResult r;
    memset(&r, 0, sizeof(r));
    r.rc_ok = 1u;
    sim_reset(cpu);
    g_sim.auto_consume = (drain_mode == WL_DRAIN_AUTO) ? 1u : 0u;
    wl_write_inputs(wc, loop);
    sim_ctx()[13] = wc->prod0 & 0xFu;
    sim_cons()[1] = wc->prod0 & 0xFu;
    g_sim.cq4_ctl_ci = wc->prod0 & 0xFu;
    const uint32_t start = wl_start(wc, cpu);
    const uint32_t step  = wl_step(wc);
    const uint32_t eff   = wl_eff(wc);
    const uint32_t wait  = (wc->wait_sob != 0u) ? BANZ_MOE_W0_WAIT_SOB_BIT : 0u;
    if (loop != 0u || eff <= start) {
        uint32_t cmd[2] = {make_w0(cpu, (uint8_t)start, epoch, wait | wc->term_bits), WL_CTRL_ADDR};
        wl_call(cmd, drain_mode, &r);
    } else {
        for (uint32_t s = start; s < eff; s += step) {
            uint32_t fl = ((s == start) ? wait : 0u) | ((s + step >= eff) ? wc->term_bits : 0u);
            uint32_t cmd[2] = {make_w0(cpu, (uint8_t)s, epoch, fl), WL_CTRL_ADDR};
            wl_call(cmd, drain_mode, &r);
            wl_retire(drain_mode);
        }
    }
    sim_advance_cq_cons();
    wl_collect(&r);
    return r;
}

/* Scan every recorded DCCM push for SyncObject writes: each SIG must be [lbu, ADDR0, BF7F, DW0]
 * immediately followed by the slot CMD that ends the packet, and the very next DCCM push must
 * carry exactly one DW0 = BF3F restore. Any other SO write is flagged bad. */
static MidScan mid_scan(uint32_t start, uint32_t step) {
    MidScan m = {0u, 0u, SIM_NONE, SIM_NONE, SIM_NONE, 0u, 0u};
    uint32_t pending = 0u;
    uint32_t n = (g_sim.cq_pushes < SIM_MAX_PUSHES) ? g_sim.cq_pushes : SIM_MAX_PUSHES;
    for (uint32_t i = 0u; i < n; ++i) {
        const SimCqPush *p = &g_sim.pushes[i];
        if (p->is_dccm == 0u) continue;
        const uint32_t nd = p->bytes >> 2;
        const uint32_t was_pending = pending;
        for (uint32_t k = 0u; k + 1u < nd; k += 2u) {
            const uint32_t val = p->dwords[k], hdr = p->dwords[k + 1u];
            if (hdr == 0x02B00800u) {          /* WREG_BULK(0xB008, val QW): skip the payload */
                k += 2u * val;
            } else if (hdr == DW_SO_ADDR0) {
                if (val != WL_EXP_LBU || k + 6u != nd || p->dwords[k + 2u] != BANZ_MME_SO_DW0_SIGNAL ||
                    p->dwords[k + 3u] != DW_SO_DW0 || p->dwords[k + 5u] != DW_CMD_MB || was_pending) {
                    ++m.bad;
                }
                ++m.sig;
                m.sig_slot = start + step * m.cmd_cnt;
                m.sig_push = i;
                pending = 1u;
                k += 2u;
            } else if (hdr == DW_SO_DW0) {
                if (val != BANZ_MME_SO_DW0_IDLE || !was_pending) ++m.bad;
                ++m.rst;
                m.rst_push = i;
                pending = 0u;
            } else if (hdr == DW_CMD_MB) {
                ++m.cmd_cnt;
            }
        }
        if (was_pending && pending) ++m.bad; /* restore missing from the very next DCCM packet */
    }
    if (pending) ++m.bad;
    return m;
}

/* Full mid-wave expectation check for one completed wave-loop run (mid SOB reached immediately). */
static int wl_mid_ok(const WlCase *wc, uint8_t cpu, const WlResult *r, const MidScan *m) {
    const uint32_t exp_sig = wl_exp_sig_slot(wc, cpu);
    const int sig_ok = (exp_sig == SIM_NONE) ? (m->sig == 0u && m->rst == 0u)
                                             : (m->sig == 1u && m->rst == 1u && m->sig_slot == exp_sig &&
                                                m->rst_push > m->sig_push);
    return sig_ok && m->bad == 0u && r->mid_pend_after == 0u &&
           r->sob2_polls == wl_exp_mid_wait(wc, cpu);
}

static uint32_t mid_cfg(uint32_t split, uint32_t sig, uint32_t wait) {
    return BANZ_V5_PACK_MID_CFG(WL_MID_SOB_ID, split, sig, wait);
}

/* ======================== SIM 1: F5 v5-only slimming ======================== */
typedef void (*CtrlMut)(BanzMoeCtrlBlockV5 *c);
static void mut_none(BanzMoeCtrlBlockV5 *c)      { (void)c; }
static void mut_abi_v3(BanzMoeCtrlBlockV5 *c)    { c->abi_version = 3u; c->struct_size = 80u; }
static void mut_abi_v4(BanzMoeCtrlBlockV5 *c)    { c->abi_version = 4u; c->struct_size = 96u; }
static void mut_size_96(BanzMoeCtrlBlockV5 *c)   { c->struct_size = 96u; }
static void mut_legacy_tbl(BanzMoeCtrlBlockV5 *c) {
    c->expert_stride = 0ULL; c->b_base_va = 0ULL; c->expert_tbl_core_addr = SIM_SHM_BASE + 0x1000u;
}
static void mut_stride_only(BanzMoeCtrlBlockV5 *c) { c->expert_stride = 0ULL; }
static void mut_no_dyn(BanzMoeCtrlBlockV5 *c)    { c->flags &= (uint16_t)~BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH; }
static void mut_no_base(BanzMoeCtrlBlockV5 *c)   { c->b_base_va = 0ULL; }
static void mut_slot_meta(BanzMoeCtrlBlockV5 *c) { c->slot_meta_core_addr = SIM_SHM_BASE + 0x800u; }
static void mut_ne_1023(BanzMoeCtrlBlockV5 *c)   { c->num_experts = 1023u; }
static void mut_mid_rsvd(BanzMoeCtrlBlockV5 *c)  { c->mid_wave_cfg = mid_cfg(4u, 1u, 0u) | (1u << 23); }
static void mut_mid_nobits(BanzMoeCtrlBlockV5 *c) { c->mid_wave_cfg = mid_cfg(4u, 0u, 0u); }
static void mut_mid_split0(BanzMoeCtrlBlockV5 *c) { c->mid_wave_cfg = mid_cfg(0u, 1u, 1u); }
static void mut_mid_noloop(BanzMoeCtrlBlockV5 *c) {
    c->mid_wave_cfg = mid_cfg(4u, 1u, 0u);
    c->flags &= (uint16_t)~(BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP | BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD);
}
static void mut_mid_max(BanzMoeCtrlBlockV5 *c)   { c->mid_wave_cfg = BANZ_V5_PACK_MID_CFG(8191u, 255u, 1, 1); }

/* Runs ONE wave-loop op9 (SWTC terminal) against the mutated ctrl; returns 1 iff the outcome matches. */
static int f5_case(CtrlMut mut, uint32_t expect_ok, uint32_t ctrl_addr, uint32_t exp_dmas) {
    WlCase wc = {.num_slots = 8u, .raw_active = 8u, .use_active = 1u, .tiers = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT};
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    BanzMoeCtrlBlockV5 c = wl_make_ctrl(&wc, 1u);
    mut(&c);
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c, sizeof(c));
    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT), ctrl_addr};
    if (expect_ok) {
        WlResult r;
        memset(&r, 0, sizeof(r));
        r.rc_ok = 1u;
        wl_call(cmd, WL_DRAIN_FULL, &r);
        sim_advance_cq_cons();
        return r.rc_ok && sim_hbm_telem()->err_code == BANZ_ERR_OK && sim_hbm_telem()->active_swaps == 8u &&
               g_sim.dma_log_bytes[0] == BANZ_ARC_CTRL_SIZE_V5 &&
               g_sim.dma_log_dst[0] == BANZ_ARC_DCCM_CTRL_CACHE_VA &&
               g_sim.dma_trigger_count == wl_expected_dmas(&wc, 0u);
    }
    uint32_t rc = g_op(cmd);
    if (rc != 0u) return 0;
    return sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT && g_sim.dma_trigger_count == exp_dmas &&
           (exp_dmas == 0u || g_sim.dma_log_bytes[0] == BANZ_ARC_CTRL_SIZE_V5) &&
           g_sim.cq_pushes == 1u && g_sim.pushes[0].bytes == 16u &&
           g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
           g_sim.pushes[0].dwords[3] == DW_NOP_SWTC;
}

static void test_f5_v5_only(void) {
    printf("=== SIM 1: F5 v5-only Slimming (ONE 112 B ctrl DMA, Legacy ABI / Mode Fail-Closed) ===\n");
    sim_check(f5_case(mut_none, 1u, WL_CTRL_ADDR, 0u),
              "F5: valid v5 ctrl fetched with ONE 112 B Aux DMA into 0x80002240 (5 DMAs total, 8 swaps)");
    sim_check(f5_case(mut_abi_v3, 0u, WL_CTRL_ADDR, 1u), "F5: ABI v3 (80 B) rejected after 1 ctrl DMA");
    sim_check(f5_case(mut_abi_v4, 0u, WL_CTRL_ADDR, 1u), "F5: ABI v4 (96 B) rejected after 1 ctrl DMA");
    sim_check(f5_case(mut_size_96, 0u, WL_CTRL_ADDR, 1u), "F5: ABI v5 with struct_size 96 rejected");
    sim_check(f5_case(mut_legacy_tbl, 0u, WL_CTRL_ADDR, 1u),
              "F5: legacy expert_tbl mode (expert_stride == 0) rejected");
    sim_check(f5_case(mut_stride_only, 0u, WL_CTRL_ADDR, 1u), "F5: expert_stride == 0 with b_base_va rejected");
    sim_check(f5_case(mut_no_dyn, 0u, WL_CTRL_ADDR, 1u), "F5: flags without V5_DYN_PATCH rejected");
    sim_check(f5_case(mut_no_base, 0u, WL_CTRL_ADDR, 1u), "F5: b_base_va == 0 rejected");
    sim_check(f5_case(mut_slot_meta, 0u, WL_CTRL_ADDR, 1u), "F5: slot_meta_core_addr != 0 rejected");
    sim_check(f5_case(mut_ne_1023, 0u, WL_CTRL_ADDR, 1u), "F5: num_experts 1023 > packed max 1022 rejected");
    sim_check(f5_case(mut_none, 0u, 0x7FFFFF98u, 0u),
              "F5: ctrl at 0x7FFFFF98 (112 B crosses 0x7FFFFFFF) rejected pre-DMA with 0 DMAs");
    sim_check(f5_case(mut_mid_rsvd, 0u, WL_CTRL_ADDR, 1u), "F4-Neg: mid_wave_cfg bit 23 set rejected");
    sim_check(f5_case(mut_mid_nobits, 0u, WL_CTRL_ADDR, 1u), "F4-Neg: mid_wave_cfg without SIGNAL/WAIT rejected");
    sim_check(f5_case(mut_mid_split0, 0u, WL_CTRL_ADDR, 1u), "F4-Neg: mid_wave_cfg split 0 rejected");
    sim_check(f5_case(mut_mid_noloop, 0u, WL_CTRL_ADDR, 1u), "F4-Neg: mid_wave_cfg without WAVE_LOOP rejected");
    sim_check(f5_case(mut_mid_max, 1u, WL_CTRL_ADDR, 0u),
              "F4: mid_wave_cfg sob 8191 / split 255 / SIGNAL+WAIT accepted");
}

/* ======================== SIM 2: F1 prologue reorder ======================== */
static void test_f1_prologue(void) {
    printf("=== SIM 2: F1 Wave Prologue (dyn + tier BEFORE WAIT_SOB, BUSY / Timeout pre-SOB) ===\n");
    WlCase wc = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT};
    uint32_t cmd[2] = {make_w0(0u, 0u, 3u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};

    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    g_sim.sob.val = 0u;
    g_sim.sob.signal_after_polls = 3u;
    g_sim.sob.signal_val = WL_SOB_TARGET;
    WlResult r;
    memset(&r, 0, sizeof(r));
    r.rc_ok = 1u;
    wl_call(cmd, WL_DRAIN_FULL, &r);
    const uint32_t *d = g_sim.dma_log_dst, *b = g_sim.dma_log_bytes;
    sim_check(r.rc_ok && g_sim.dma_at_first_sob_poll == 3u && g_sim.sob.polls == 3u &&
              d[0] == BANZ_ARC_DCCM_CTRL_CACHE_VA && b[0] == 112u &&
              d[1] == BANZ_ARC_DCCM_DYN_CFG_VA && b[1] == 32u &&
              d[2] == BANZ_ARC_DCCM_TIER_TBL_VA && b[2] == 32u &&
              d[3] == BANZ_ARC_DCCM_TBL_SCRATCH_VA && b[3] == 8u &&
              d[4] == BANZ_ARC_DCCM_EID_BURST_VA && b[4] == 32u &&
              g_sim.dma_trigger_count == 6u && sim_hbm_telem()->active_swaps == 16u,
              "F1: ctrl(112) -> dyn(32) -> tier(32) all BEFORE the 1st SOB poll; only active(8) + burst(32) after");

    /* Aux DMA BUSY on the dyn fetch: yield BEFORE the SOB (0 polls, 0 pushes, ctrl cache dropped). */
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    sim_dma_st()[0] = 1u << (2u + 24u);
    uint32_t rc_busy = g_op(cmd);
    uint32_t valid_after = sim_dccm_u8(BANZ_ARC_DCCM_CACHE_META_VA);
    uint32_t polls_busy = g_sim.sob.polls, push_busy = g_sim.cq_pushes;
    sim_dma_st()[0] = 0u;
    memset(&r, 0, sizeof(r));
    r.rc_ok = 1u;
    wl_call(cmd, WL_DRAIN_FULL, &r);
    sim_check(rc_busy == 1u && polls_busy == 0u && push_busy == 0u && valid_after == 0u &&
              r.rc_ok && g_sim.dma_trigger_count == 1u + 6u && sim_hbm_telem()->err_code == BANZ_ERR_OK &&
              sim_hbm_telem()->active_swaps == 16u,
              "F1: dyn DMA BUSY yields pre-SOB (0 polls, 0 pushes, caches invalidated) and retries cleanly");

    /* Aux DMA timeout on the tier fetch: fail closed BEFORE the SOB, sticky dma_fatal. */
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    g_sim.count0_step = 50000000u;
    g_sim.dma_fail_on_trigger = 3u;
    uint32_t rc_to = g_op(cmd);
    sim_check(rc_to == 0u && g_sim.sob.polls == 0u && g_sim.cq_pushes == 1u &&
              g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[0].dwords[3] == DW_NOP_SWTC &&
              sim_dccm_u8(BANZ_ARC_DCCM_CACHE_META_VA + 8u) == 1u &&
              sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT,
              "F1: tier DMA timeout fails closed pre-SOB (NULL_DESC + SWTC, dma_fatal latched, 0 polls)");
}

/* ======================== SIM 3: F4 MID_SIGNAL ======================== */
static int mid_sig_case(const WlCase *wc, uint8_t cpu, uint32_t exp_sig_bytes, const char *tag) {
    WlResult r = wl_run(wc, cpu, 1u, 7u, WL_DRAIN_FULL);
    MidScan m = mid_scan(wl_start(wc, cpu), wl_step(wc));
    int ok = r.rc_ok && r.err == BANZ_ERR_OK && r.collisions == 0u && r.swaps == wl_expected_swaps(wc, cpu) &&
             r.term_cnt == (wc->term_bits != 0u ? 1u : 0u) && (wc->term_bits == 0u || r.term_last == 1u) &&
             r.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE && wl_mid_ok(wc, cpu, &r, &m) &&
             (exp_sig_bytes == 0u || g_sim.pushes[m.sig_push].bytes == exp_sig_bytes);
    if (!ok) {
        printf("  [DIAG] %s: sig=%u rst=%u slot=%u exp=%u bad=%u bytes=%u term=%u/%u pend=%u err=%u\n",
               tag, m.sig, m.rst, m.sig_slot, wl_exp_sig_slot(wc, cpu), m.bad,
               (m.sig_push != SIM_NONE) ? g_sim.pushes[m.sig_push].bytes : 0u,
               r.term_cnt, r.term_last, r.mid_pend_after, r.err);
    }
    return ok;
}

static void test_f4_mid_signal(void) {
    printf("=== SIM 3: F4 MID_SIGNAL (SyncObject signal + restore, early end, even/odd, NULL, B-only) ===\n");
    WlCase a = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                .term_bits = BANZ_MOE_W0_SWTC_BIT, .mid_cfg = mid_cfg(6u, 1u, 0u)};
    sim_check(mid_sig_case(&a, 0u, 64u, "sig@5"),
              "F4-Sig: split 6 -> [ACB 40][SO_ADDR0+DW0 16][CMD 8] = 64 B on slot 5, DW0 restore on slot 6");

    WlCase b = a;
    b.raw_active = 4u;
    b.mid_cfg = mid_cfg(10u, 1u, 0u);
    int ok_b = mid_sig_case(&b, 0u, 64u, "early");
    uint32_t last = g_sim.cq_pushes - 1u;
    ok_b = ok_b && g_sim.pushes[last].bytes == 16u &&
           g_sim.pushes[last].dwords[0] == BANZ_MME_SO_DW0_IDLE && g_sim.pushes[last].dwords[1] == DW_SO_DW0 &&
           g_sim.pushes[last].dwords[3] == DW_NOP_SWTC;
    sim_check(ok_b, "F4-Sig: early end (active 4 < split 10) signals on slot 3; tail [DW0 restore][NOP SWTC] is last");

    WlCase c = b;
    c.term_bits = 0u;
    int ok_c = mid_sig_case(&c, 0u, 64u, "early-noterm");
    last = g_sim.cq_pushes - 1u;
    sim_check(ok_c && g_sim.pushes[last].bytes == 8u && g_sim.pushes[last].dwords[0] == BANZ_MME_SO_DW0_IDLE,
              "F4-Sig: early end without terminal bits pushes an 8 B [DW0 restore] tail");

    WlCase d = a;
    d.even_odd = 1u;
    sim_check(mid_sig_case(&d, 0u, 64u, "eo0") && mid_sig_case(&d, 1u, 64u, "eo1"),
              "F4-Sig: even/odd split 6 -> Eng 0 signals on slot 4, Eng 1 on slot 5");

    WlCase e = a;
    e.null_mod = 6u; /* slot 5 is NULL */
    sim_check(mid_sig_case(&e, 0u, 24u, "null"),
              "F4-Sig: NULL slot 5 carries [SO_ADDR0+DW0][NULL_DESC 0x83FF] (24 B)");

    WlCase f = a;
    f.no_ac = 1u;
    sim_check(mid_sig_case(&f, 0u, 40u, "bonly"), "F4-Sig: B-only head [B 16][SO 16][CMD 8] = 40 B");

    WlCase g = a;
    g.mid_cfg = mid_cfg(1u, 1u, 0u);
    sim_check(mid_sig_case(&g, 0u, 64u, "split1"), "F4-Sig: split 1 signals on the very first slot 0");

    WlCase h = b;
    h.term_bits = BANZ_MOE_W0_INTER_EB_BIT;
    h.raw_active = 1u;
    h.mid_cfg = mid_cfg(255u, 1u, 0u);
    int ok_h = mid_sig_case(&h, 0u, 64u, "single");
    last = g_sim.cq_pushes - 1u;
    sim_check(ok_h && g_sim.pushes[last].dwords[3] == DW_NOP_EB,
              "F4-Sig: single active slot + split 255 signals on slot 0, INTER_EB tail");

    WlCase z = a;
    z.raw_active = 0u;
    sim_check(mid_sig_case(&z, 0u, 0u, "zero"), "F4-Sig: 0 active slots emits no signal and no restore");

    WlCase off = a;
    off.mid_cfg = 0u;
    sim_check(mid_sig_case(&off, 0u, 0u, "off"), "F4-Sig: mid_wave_cfg == 0 emits zero SyncObject writes");
}

/* ======================== SIM 4: F4 MID_WAIT ======================== */
static void test_f4_mid_wait(void) {
    printf("=== SIM 4: F4 MID_WAIT (poll before slot >= split, once per wave, timeout fail-closed) ===\n");
    WlCase wc = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .tiers = 0u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .mid_cfg = mid_cfg(8u, 0u, 1u)};
    uint32_t cmd[2] = {make_w0(0u, 0u, 4u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};

    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    g_sim.sob2.val = 0u;
    g_sim.sob2.signal_after_polls = 3u;
    g_sim.sob2.signal_val = WL_SOB_TARGET;
    WlResult r;
    memset(&r, 0, sizeof(r));
    r.rc_ok = 1u;
    wl_call(cmd, WL_DRAIN_FULL, &r);
    sim_advance_cq_cons();
    wl_collect(&r);
    sim_check(r.rc_ok && g_sim.sob2.polls == 3u && g_sim.pushes_at_first_sob2_poll == 8u &&
              r.swaps == 16u && sim_hbm_telem()->sob_waits == 2u && r.err == BANZ_ERR_OK && r.term_last == 1u,
              "F4-Wait: split 8 polled the mid SOB after exactly 8 slot pushes, 3 polls, sob_waits == 2");

    WlCase sw = wc;
    sw.mid_cfg = mid_cfg(8u, 1u, 1u);
    WlResult r2 = wl_run(&sw, 0u, 1u, 5u, WL_DRAIN_FULL);
    MidScan m2 = mid_scan(0u, 1u);
    sim_check(r2.rc_ok && wl_mid_ok(&sw, 0u, &r2, &m2) && m2.sig_slot == 7u &&
              g_sim.pushes_at_first_sob2_poll == m2.sig_push + 1u,
              "F4-Wait: SIGNAL+WAIT split 8 signals on slot 7, then waits, then restores on slot 8");

    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    g_sim.sob2.val = 0u;
    g_sim.count0_step = 50000000u;
    WlResult rt;
    memset(&rt, 0, sizeof(rt));
    rt.rc_ok = 1u;
    wl_call(cmd, WL_DRAIN_FULL, &rt); /* yields once at slot 8 (CQ4 full) BEFORE polling, then times out */
    uint32_t last = g_sim.cq_pushes - 1u;
    sim_check(rt.rc_ok && rt.yields == 1u && g_sim.cq_pushes == 9u && g_sim.cq_ring_collisions == 0u &&
              g_sim.pushes[last].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[last].dwords[3] == DW_NOP_SWTC &&
              sim_hbm_telem()->err_code == BANZ_ERR_SOB_TIMEOUT &&
              sim_dccm_u8(BANZ_ARC_DCCM_WAVE_RUN_VA) == 0u &&
              sim_dccm_u8(BANZ_ARC_DCCM_V5_STATE_VA + 7u) == BANZ_V5_CUR_SLOT_IDLE &&
              sim_dccm_u8(BANZ_ARC_DCCM_CACHE_META_VA) == 0u,
              "F4-Wait: mid SOB timeout -> 8 slots + NULL_DESC + SWTC, err_code==3, wave ended + caches dropped");

    WlCase nw = wc;
    nw.raw_active = 5u;
    WlResult r3 = wl_run(&nw, 0u, 1u, 6u, WL_DRAIN_FULL);
    sim_check(r3.rc_ok && r3.sob2_polls == 0u && r3.swaps == 5u,
              "F4-Wait: active 5 < split 8 never polls the mid SOB");

    WlCase eo = wc;
    eo.even_odd = 1u;
    WlResult r4 = wl_run(&eo, 1u, 1u, 8u, WL_DRAIN_FULL);
    sim_check(r4.rc_ok && r4.sob2_polls == 1u && g_sim.pushes_at_first_sob2_poll == 4u && r4.swaps == 8u,
              "F4-Wait: even/odd Eng 1 waits once before slot 9 (after odd slots 1,3,5,7)");
}

/* ======================== SIM 5: F4 yield / resume across the split ======================== */
static void test_f4_yield_resume(void) {
    printf("=== SIM 5: F4 Yield/Resume Across the Split ===\n");
    WlCase wc = {.num_slots = 64u, .raw_active = 64u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 9u, .mid_cfg = mid_cfg(21u, 1u, 1u)};
    WlResult r = wl_run(&wc, 0u, 1u, 9u, WL_DRAIN_ONE);
    MidScan m = mid_scan(0u, 1u);
    sim_check(r.rc_ok && r.yields > 50u && wl_mid_ok(&wc, 0u, &r, &m) && r.swaps == wl_expected_swaps(&wc, 0u) &&
              r.collisions == 0u && r.term_last == 1u && r.sob_polls == 1u,
              "F4-Resume: 64-slot SIGNAL+WAIT wave under 1-entry backpressure: 1 signal, 1 restore, 1 mid poll");

    /* Final-slot signal needs 2 CQ4 entries: inflight 7 -> atomic yield with no push, then complete. */
    WlCase f = {.num_slots = 8u, .raw_active = 1u, .use_active = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT,
                .mid_cfg = mid_cfg(10u, 1u, 0u)};
    sim_reset(0u);
    wl_write_inputs(&f, 1u);
    sim_ctx()[13] = 7u; sim_cons()[1] = 7u; g_sim.cq4_ctl_ci = 0u;
    uint32_t cmd[2] = {make_w0(0u, 0u, 2u, BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc0 = g_op(cmd);
    uint32_t p0 = g_sim.cq_pushes, pend0 = sim_dccm_u8(BANZ_ARC_DCCM_MID_PEND_VA);
    sim_drain_cq_to(7u);
    uint32_t rc1 = g_op(cmd);
    sim_check(rc0 == 1u && p0 == 0u && pend0 == 0u && rc1 == 0u && g_sim.cq_pushes == 2u &&
              g_sim.pushes[0].bytes == 64u && g_sim.pushes[0].dwords[11] == DW_SO_ADDR0 &&
              g_sim.pushes[0].dwords[12] == BANZ_MME_SO_DW0_SIGNAL && g_sim.pushes[1].bytes == 16u &&
              g_sim.pushes[1].dwords[0] == BANZ_MME_SO_DW0_IDLE && g_sim.pushes[1].dwords[3] == DW_NOP_SWTC,
              "F4-Resume: final-slot signal at inflight 7 yields atomically, then emits main + tail together");

    /* Yield between the signal slot and its restore slot: restore stays pending in DCCM, then lands. */
    WlCase y = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT,
                .mid_cfg = mid_cfg(6u, 1u, 0u)};
    sim_reset(0u);
    wl_write_inputs(&y, 1u);
    sim_ctx()[13] = 2u; sim_cons()[1] = 2u; g_sim.cq4_ctl_ci = 0u;
    uint32_t cy[2] = {make_w0(0u, 0u, 3u, BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rcy = g_op(cy);
    uint32_t pend_y = sim_dccm_u8(BANZ_ARC_DCCM_MID_PEND_VA), cur_y = sim_dccm_u8(BANZ_ARC_DCCM_V5_STATE_VA + 7u);
    sim_advance_cq_cons();
    WlResult ry;
    memset(&ry, 0, sizeof(ry));
    ry.rc_ok = 1u;
    wl_call(cy, WL_DRAIN_FULL, &ry);
    sim_advance_cq_cons();
    wl_collect(&ry);
    MidScan my = mid_scan(0u, 1u);
    sim_check(rcy == 1u && pend_y == 1u && cur_y == 6u && ry.rc_ok && wl_mid_ok(&y, 0u, &ry, &my) &&
              my.rst_push == my.sig_push + 1u,
              "F4-Resume: CQ4 full right after the signal slot keeps the restore pending and lands it on slot 6");

    /* CQ4 full at slot 8 (no poll yet), then burst DMA BUSY at slot 8 right AFTER the mid wait:
     * the mid poll is NOT repeated on resume. */
    WlCase bz = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .tiers = 0u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .mid_cfg = mid_cfg(8u, 0u, 1u)};
    sim_reset(0u);
    wl_write_inputs(&bz, 1u);
    uint32_t busy = 1u << (5u + 24u); /* ctrl 1, dyn 2, active 3, burst0 4, burst8 5 */
    sim_dma_st()[0] = busy;
    uint32_t cb[2] = {make_w0(0u, 0u, 4u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rca = 1u, polls_a = 0u;
    for (uint32_t k = 0u; k < 4u && rca == 1u && sim_dccm_u8(BANZ_ARC_DCCM_V5_STATE_VA + 7u) != 8u; ++k) {
        rca = g_op(cb);
        sim_advance_cq_cons();
    }
    polls_a = g_sim.sob2.polls;
    uint32_t rcb = g_op(cb);
    uint32_t polls_b = g_sim.sob2.polls, cur_b = sim_dccm_u8(BANZ_ARC_DCCM_V5_STATE_VA + 7u);
    sim_dma_st()[0] &= ~busy;
    sim_advance_cq_cons();
    WlResult rb;
    memset(&rb, 0, sizeof(rb));
    rb.rc_ok = 1u;
    wl_call(cb, WL_DRAIN_FULL, &rb);
    sim_advance_cq_cons();
    wl_collect(&rb);
    sim_check(rca == 1u && polls_a == 0u && rcb == 1u && polls_b == 1u && cur_b == 8u &&
              rb.rc_ok && rb.sob2_polls == 1u &&
              rb.swaps == 16u && rb.err == BANZ_ERR_OK && rb.term_last == 1u,
              "F4-Resume: burst DMA BUSY at slot 8 after the mid wait resumes without a second mid poll");
}


/* ======================== SIM 6: fw_v1.6 differential ======================== */
/* Runs the wave on fw_v1.6, then on fw_v1.7. 1 iff CQ4 pushes, yields, the full 52 B telemetry, SOB
 * polls, resume cursor, mid_pend and the final CQ4 producer are identical, with 0 ring collisions and
 * the T1 cache dropped at wave-loop end. Both results are returned through ref_out / got_out. */
static int diff_run(const WlCase *wc, uint8_t cpu, uint32_t loop, uint8_t epoch, uint32_t drain,
                    WlResult *ref_out, WlResult *got_out) {
    g_op = banz_moe_handle_op9_v16;
    WlResult ref = wl_run(wc, cpu, loop, epoch, drain);
    uint32_t nref = (ref.n_push < SIM_MAX_PUSHES) ? ref.n_push : SIM_MAX_PUSHES;
    memcpy(g_ref_pushes, g_sim.pushes, nref * sizeof(SimCqPush));
    memcpy(&g_ref_telem, sim_hbm_telem(), sizeof(g_ref_telem));
    g_op = banz_moe_handle_op9;
    WlResult got = wl_run(wc, cpu, loop, epoch, drain);
    *ref_out = ref;
    *got_out = got;
    int ok = ref.rc_ok && got.rc_ok && got.n_push == ref.n_push && got.yields == ref.yields &&
             memcmp(g_ref_pushes, g_sim.pushes, nref * sizeof(SimCqPush)) == 0 &&
             memcmp(&g_ref_telem, sim_hbm_telem(), sizeof(g_ref_telem)) == 0 &&
             got.sob_polls == ref.sob_polls && got.sob2_polls == ref.sob2_polls &&
             got.cur_slot_after == ref.cur_slot_after && got.mid_pend_after == ref.mid_pend_after &&
             got.prod_after == ref.prod_after && got.collisions == 0u && ref.collisions == 0u &&
             (loop == 0u || got.ci16_after == 0u);
    if (!ok) {
        printf("  [DIAG] diff ns=%u act=%u tiers=%u eo=%u noop=%u mid=0x%x p0=%u cpu=%u loop=%u drain=%u: "
               "push %u/%u yields %u/%u polls %u/%u mid %u/%u prod %u/%u coll %u/%u ci16 0x%x\n",
               wc->num_slots, wc->raw_active, wc->tiers, wc->even_odd, wc->early_noop, wc->mid_cfg, wc->prod0,
               cpu, loop, drain, got.n_push, ref.n_push, got.yields, ref.yields, got.sob_polls, ref.sob_polls,
               got.sob2_polls, ref.sob2_polls, got.prod_after, ref.prod_after, got.collisions, ref.collisions,
               got.ci16_after);
    }
    return ok;
}

static const uint32_t k_drains[4] = {WL_DRAIN_FULL, WL_DRAIN_ONE, WL_DRAIN_AUTO, WL_DRAIN_ONE_SW};

static void test_v16_differential(void) {
    printf("=== SIM 6: fw_v1.6 Differential (mid-wave on/off, CQ4 wrap, 4 consumer models => bit-exact) ===\n");
    const uint32_t ns_cases[4]  = {8u, 16u, 64u, 256u};
    const uint32_t act_cases[8] = {0u, 1u, 5u, 8u, 13u, 64u, 255u, 300u};
    uint32_t n_cases = 0u, n_ok = 0u;
    unsigned long long reads_ref = 0ULL, reads_got = 0ULL;
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        for (uint32_t ai = 0u; ai < 8u; ++ai) {
            for (uint32_t mode = 0u; mode < 8u; ++mode) {
                const uint32_t split = 1u + (((ni * 8u + ai) * 29u + mode * 7u) % 120u);
                const uint32_t mid   = ((ni + ai) & 1u) ? mid_cfg(split, (ai % 3u) != 2u, (ai % 3u) != 0u) : 0u;
                WlCase wc = {.num_slots = ns_cases[ni], .raw_active = act_cases[ai], .use_active = 1u,
                             .tiers = mode & 1u, .even_odd = (mode >> 1) & 1u, .early_noop = (mode >> 2) & 1u,
                             .wait_sob = 1u, .null_mod = 11u, .no_ac = (ai == 3u) ? 1u : 0u,
                             .term_bits = (mode & 1u) ? BANZ_MOE_W0_SWTC_BIT : BANZ_MOE_W0_INTER_EB_BIT,
                             .mid_cfg = mid, .prod0 = (ni * 5u + ai * 3u + mode) & 0xFu};
                const uint8_t cpu = (uint8_t)((wc.even_odd != 0u) ? (ai & 1u) : 0u);
                const uint32_t loop = (mode < 6u) ? 1u : (mode & 1u);
                WlResult ref, got;
                ++n_cases;
                n_ok += (uint32_t)diff_run(&wc, cpu, loop, (uint8_t)(n_cases & 0xFFu),
                                           k_drains[(ni + ai + mode) & 3u], &ref, &got);
                reads_ref += ref.ci_reads;
                reads_got += got.ci_reads;
            }
        }
    }
    char msg[512];
    snprintf(msg, sizeof(msg), "V17-Diff: %u/%u waves bit-exact vs fw_v1.6 (mid-wave on/off, step 1/2, tiers, noop, "
             "B-only, CQ4 wrap, 4 consumer models; CQ_CTL_CI_4 reads %llu -> %llu)",
             n_ok, n_cases, reads_ref, reads_got);
    sim_check(n_ok == n_cases && n_cases == 256u && reads_got < reads_ref, msg);

    WlCase as = {.num_slots = 40u, .raw_active = 0u, .use_active = 0u, .tiers = 1u, .wait_sob = 0u,
                 .term_bits = 0u, .null_mod = 4u};
    WlResult r0, r1;
    sim_check(diff_run(&as, 0u, 1u, 0x51u, WL_DRAIN_ONE, &r0, &r1) &&
              diff_run(&as, 0u, 0u, 0x52u, WL_DRAIN_FULL, &r0, &r1),
              "V17-Diff: active_slots disabled, no WAIT_SOB, no terminal bits bit-exact vs fw_v1.6");
}

/* ======================== SIM 7: 147K stress (differential) ======================== */
static void test_stress_147k(void) {
    printf("=== SIM 7: fw_v1.7 147K Wave Loop Stress (every wave differential vs fw_v1.6) ===\n");
    const uint32_t slot_cases[8] = {64u, 64u, 64u, 64u, 128u, 256u, 256u, 256u};
    const uint32_t act_cases[8]  = {0u, 1u, 3u, 8u, 41u, 104u, 256u, 300u};
    unsigned long long total_slots = 0ULL, total_active = 0ULL, total_yields = 0ULL;
    unsigned long long reads_ref = 0ULL, reads_got = 0ULL;
    uint32_t errors = 0u, sigs = 0u, waits = 0u, exact = 0u;
    for (uint32_t wave = 0u; wave < 1024u; ++wave) {
        const uint32_t ci = wave & 7u;
        const uint32_t split = 1u + ((wave * 37u) % 200u);
        const uint32_t sig = ((wave % 3u) != 2u) ? 1u : 0u;
        const uint32_t wait = ((wave % 3u) != 0u) ? 1u : 0u;
        WlCase wc = {.num_slots = slot_cases[ci], .raw_active = act_cases[ci], .use_active = 1u,
                     .tiers = (wave >> 2) & 1u, .even_odd = (wave >> 3) & 1u, .early_noop = wave & 1u,
                     .wait_sob = 1u, .null_mod = 7u + (wave % 5u), .no_ac = ((wave % 13u) == 4u) ? 1u : 0u,
                     .term_bits = ((wave % 5u) == 0u) ? BANZ_MOE_W0_INTER_EB_BIT : BANZ_MOE_W0_SWTC_BIT,
                     .mid_cfg = mid_cfg(split, sig, wait), .prod0 = (wave * 11u) & 0xFu};
        const uint8_t cpu = (uint8_t)((wc.even_odd != 0u) ? ((wave >> 4) & 1u) : 0u);
        const uint32_t drain = ((wave % 7u) == 3u) ? WL_DRAIN_ONE_SW : WL_DRAIN_ONE;
        WlResult ref, r;
        const int same = diff_run(&wc, cpu, 1u, (uint8_t)((wave * 3u + 1u) & 0xFFu), drain, &ref, &r);
        MidScan m = mid_scan(wl_start(&wc, cpu), wl_step(&wc));
        const uint32_t exp_sw = wl_expected_swaps(&wc, cpu);
        total_slots  += wc.num_slots;
        total_active += exp_sw;
        total_yields += r.yields;
        reads_ref    += ref.ci_reads;
        reads_got    += r.ci_reads;
        sigs  += m.sig;
        waits += r.sob2_polls;
        exact += (uint32_t)same;
        if (!same || !r.rc_ok || r.err != BANZ_ERR_OK || r.swaps != exp_sw ||
            r.dmas != wl_expected_dmas(&wc, cpu) || r.collisions != 0u || r.term_cnt != 1u ||
            r.term_last != 1u || r.sob_polls != 1u || r.cur_slot_after != BANZ_V5_CUR_SLOT_IDLE ||
            !wl_mid_ok(&wc, cpu, &r, &m)) {
            ++errors;
        }
    }
    char msg[512];
    snprintf(msg, sizeof(msg),
             "V17-Stress: 1024 single-op9 waves (%llu wave slots, %llu active, %llu yields, %u signals, "
             "%u mid waits, %u/1024 bit-exact vs fw_v1.6, CQ_CTL_CI_4 reads %llu -> %llu, errs=%u)",
             total_slots, total_active, total_yields, sigs, waits, exact, reads_ref, reads_got, errors);
    sim_check(total_slots == 147456ULL && errors == 0u && exact == 1024u && total_yields > 20000ULL &&
              sigs > 300u && waits > 100u && reads_got < reads_ref, msg);
}

/* ======================== SIM 8: T1 cached CQ4 CI ======================== */
static void test_t1_cached_ci(void) {
    printf("=== SIM 8: T1 Zero-LBW-Poll Cached CQ4 CI (DCCM 0x80002324 / 0x80002325) ===\n");
    char msg[512];
    WlResult ref, got;

    WlCase wc = {.num_slots = 128u, .raw_active = 128u, .use_active = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT};
    int exact = diff_run(&wc, 0u, 1u, 0x71u, WL_DRAIN_AUTO, &ref, &got);
    snprintf(msg, sizeof(msg), "T1: 128-slot wave, live consumer: CQ_CTL_CI_4 LBW reads %u -> %u (%.2fx fewer, "
             "need >= 6x), 0 ring collisions, pushes bit-exact, cache cleared at wave end",
             ref.ci_reads, got.ci_reads, (got.ci_reads != 0u) ? (double)ref.ci_reads / (double)got.ci_reads : 0.0);
    sim_check(exact && got.swaps == 128u && got.yields == 0u && got.collisions == 0u && got.ci_reads != 0u &&
              got.ci_reads * 6u <= ref.ci_reads && got.ci16_after == 0u, msg);

    WlCase wt = wc;
    wt.tiers   = 1u;
    wt.mid_cfg = mid_cfg(64u, 1u, 1u);
    exact = diff_run(&wt, 0u, 1u, 0x72u, WL_DRAIN_AUTO, &ref, &got);
    snprintf(msg, sizeof(msg), "T1: 128-slot wave + tier pushes + mid signal/wait: CQ_CTL_CI_4 reads %u -> %u "
             "(need >= 5x), bit-exact", ref.ci_reads, got.ci_reads);
    sim_check(exact && got.ci_reads != 0u && got.ci_reads * 5u <= ref.ci_reads, msg);

    WlCase bp = {.num_slots = 64u, .raw_active = 64u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 9u, .mid_cfg = mid_cfg(21u, 1u, 1u),
                 .prod0 = 11u};
    const int hw_lag = diff_run(&bp, 0u, 1u, 0x73u, WL_DRAIN_ONE, &ref, &got);
    const uint32_t y_hw = got.yields;
    const int sw_lag = diff_run(&bp, 0u, 1u, 0x74u, WL_DRAIN_ONE_SW, &ref, &got);
    snprintf(msg, sizeof(msg), "T1: 1-entry backpressure with HW CI lagging (%u yields) AND SW CI lagging (%u yields): "
             "every yield / resume bit-exact vs fw_v1.6, 0 ring collisions", y_hw, got.yields);
    sim_check(hw_lag && sw_lag && y_hw > 50u && got.yields > 50u, msg);

    /* Stale cache: op9 #1 (per-slot) leaves the cache valid; stock then pushes 17 CQ4 entries (prod +1 mod 16)
     * and the QMAN leaves 8 in flight. Without the op9-entry drop the stale CI would claim 6 free entries. */
    WlCase ps = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u};
    sim_reset(0u);
    wl_write_inputs(&ps, 0u);
    uint32_t c0[2] = {make_w0(0u, 0u, 5u, 0u), WL_CTRL_ADDR};
    const uint32_t rc0 = g_op(c0);
    const uint32_t ci_after0 = sim_ci16();
    sim_ctx()[13] = (sim_ctx()[13] + 17u) & 0xFu;
    const uint32_t full_ci = (sim_ctx()[13] - 8u) & 0xFu;
    sim_cons()[1]    = full_ci;
    g_sim.cq4_ctl_ci = full_ci;
    const uint32_t pushes0 = g_sim.cq_pushes;
    uint32_t c1[2] = {make_w0(0u, 1u, 5u, 0u), WL_CTRL_ADDR};
    const uint32_t rc1 = g_op(c1);
    sim_check(rc0 == 0u && ci_after0 == 0x100u && rc1 == 1u && g_sim.cq_pushes == pushes0 &&
              sim_ci16() == (0x100u | full_ci),
              "T1: a cache left valid by op9 #1 is dropped on op9 #2 entry after a 17-entry stock CQ4 burst "
              "(full CQ4 -> yield, 0 pushes, lagging CI re-cached)");
}

/* ======================== SIM 9: T2 pow2 stride fast path ======================== */
__extension__ typedef unsigned __int128 sim_u128;

static uint64_t ref_add_scaled(uint64_t base, uint64_t stride, uint32_t factor) {
    const sim_u128 r = (sim_u128)base + (sim_u128)stride * (sim_u128)factor;
    return ((r >> 64) != 0u) ? 0ULL : (uint64_t)r;
}

static void test_t2_pow2_stride(void) {
    printf("=== SIM 9: T2 Power-of-2 Stride Fast Path (banz_add_scaled_u64) ===\n");
    const uint64_t strides[] = {0ULL, 1ULL, 2ULL, 8ULL, 512ULL, 2048ULL, 4096ULL, 8192ULL, 0x200000ULL,
                                0x80000000ULL, 0x100000000ULL, 0x8000000000000000ULL, 3ULL, 0x600ULL,
                                0x3000ULL, 0x1000001ULL, 0xFFFFFFFFULL, 0x123456789ULL};
    const uint32_t factors[] = {0u, 1u, 2u, 7u, 1021u, 32767u, 0x10000u, 0x7FFFFFFFu, 0xFFFFFFFFu};
    const uint64_t bases[]   = {0ULL, 0x105000000000ULL, 0x7FFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFF000ULL,
                                0xFFFFFFFFFFFFFFFFULL};
    uint32_t n = 0u, ok = 0u, exp_hits = 0u;
    g_sim.pow2_hits = 0u;
    for (size_t si = 0u; si < sizeof(strides) / sizeof(strides[0]); ++si) {
        const uint64_t s = strides[si];
        const uint32_t is_pow2 = (s != 0ULL && (s >> 32) == 0ULL && (s & (s - 1ULL)) == 0ULL) ? 1u : 0u;
        for (size_t fi = 0u; fi < sizeof(factors) / sizeof(factors[0]); ++fi) {
            for (size_t bi = 0u; bi < sizeof(bases) / sizeof(bases[0]); ++bi) {
                ++n;
                exp_hits += is_pow2;
                ok += (banz_sim_add_scaled_u64(bases[bi], s, factors[fi]) ==
                       ref_add_scaled(bases[bi], s, factors[fi])) ? 1u : 0u;
            }
        }
    }
    char msg[512];
    snprintf(msg, sizeof(msg), "T2: %u/%u add_scaled_u64 cases exact vs 128-bit reference (pow2 / non-pow2 / "
             "> 4 GiB / zero / overflow), %u/%u pow2 fast-path hits", ok, n, g_sim.pow2_hits, exp_hits);
    sim_check(ok == n && exp_hits > 0u && g_sim.pow2_hits == exp_hits, msg);

    const uint64_t row_strides[4] = {512ULL, 2048ULL, 4096ULL, 8192ULL};
    uint32_t rows_ok = 1u;
    for (uint32_t k = 0u; k < 4u; ++k) {
        for (uint32_t row = 0u; row <= 0x7FFFu; ++row) {
            if (banz_sim_add_scaled_u64(0x106000000000ULL, row_strides[k], row) !=
                0x106000000000ULL + row_strides[k] * row) {
                rows_ok = 0u;
            }
        }
    }
    sim_check(rows_ok != 0u,
              "T2: Qwen4 / GLM-5.3 row strides 512 / 2048 / 4096 / 8192 x row_off 0..32767 exact on the pow2 path");

    const uint64_t edge = 0x8000000080000000ULL; /* 2^64 - 2^31 * 0xFFFFFFFF */
    sim_check(banz_sim_add_scaled_u64(edge, 0x80000000ULL, 0xFFFFFFFFu) == 0ULL &&
              banz_sim_add_scaled_u64(edge - 1ULL, 0x80000000ULL, 0xFFFFFFFFu) == 0xFFFFFFFFFFFFFFFFULL &&
              banz_sim_add_scaled_u64(0xFFFFFFFFFFFFF000ULL, 4096ULL, 1u) == 0ULL &&
              banz_sim_add_scaled_u64(0xFFFFFFFFFFFFF000ULL, 4096ULL, 0u) == 0xFFFFFFFFFFFFF000ULL &&
              banz_sim_add_scaled_u64(0ULL, 0x30000000000ULL, 0x800000u) == 0ULL &&
              banz_sim_add_scaled_u64(0ULL, 0x30000000000ULL, 0x200000u) == 0x6000000000000000ULL,
              "T2: overflow at exactly 2^64 returns 0 on the pow2 path (2^31 x 0xFFFFFFFF) and the shift-add "
              "path (3*2^40 x 2^23); 2^64 - 1 stays exact");

    WlCase wc = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT};
    g_op = banz_moe_handle_op9;
    WlResult r = wl_run(&wc, 0u, 1u, 0x29u, WL_DRAIN_FULL);
    snprintf(msg, sizeof(msg), "T2: live 16-slot A/C wave takes the pow2 path for every B / A / C address "
             "(%u hits == 3 x %u swaps + 1 ctrl check)", g_sim.pow2_hits, r.swaps);
    sim_check(r.rc_ok && r.swaps == 16u && g_sim.pow2_hits == 3u * r.swaps + 1u, msg);
}

/* ======================== SIM 10: T3 local producer + SOB timeout trim ======================== */
static void test_t3_local_prod(void) {
    printf("=== SIM 10: T3 Register-Resident CQ4 Producer + Main SOB Timeout Trim ===\n");
    const uint32_t starts[4] = {0u, 7u, 13u, 15u};
    uint32_t n = 0u, ok = 0u;
    for (uint32_t i = 0u; i < 4u; ++i) {
        for (uint32_t d = 0u; d < 2u; ++d) {
            WlCase wc = {.num_slots = 64u, .raw_active = 61u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                         .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 10u, .mid_cfg = mid_cfg(30u, 1u, 1u),
                         .prod0 = starts[i]};
            WlResult ref, got;
            const int e = diff_run(&wc, 0u, 1u, (uint8_t)(0x80u + n), (d == 0u) ? WL_DRAIN_FULL : WL_DRAIN_ONE,
                                   &ref, &got);
            ++n;
            ok += (e && got.prod_after == ((starts[i] + got.n_push) & 0xFu)) ? 1u : 0u;
        }
    }
    char msg[512];
    snprintf(msg, sizeof(msg), "T3: %u/%u waves starting at CQ4 producer 0 / 7 / 13 / 15 bit-exact vs fw_v1.6 "
             "with ctx[13] == (start + pushes) mod 16", ok, n);
    sim_check(ok == n && n == 8u, msg);

    WlCase sc = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .tiers = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT};
    uint32_t rc[2], valid[2], npush[2];
    SimCqPush p0[2];
    BanzArcTelem tel[2];
    for (uint32_t k = 0u; k < 2u; ++k) {
        g_op = (k == 0u) ? banz_moe_handle_op9_v16 : banz_moe_handle_op9;
        sim_reset(0u);
        wl_write_inputs(&sc, 1u);
        g_sim.sob.val     = 0u;
        g_sim.count0_step = 50000000u;
        uint32_t cmd[2] = {make_w0(0u, 0u, 3u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
        rc[k]    = g_op(cmd);
        valid[k] = sim_dccm_u8(BANZ_ARC_DCCM_CACHE_META_VA);
        npush[k] = g_sim.cq_pushes;
        p0[k]    = g_sim.pushes[0];
        tel[k]   = *sim_hbm_telem();
    }
    g_op = banz_moe_handle_op9;
    sim_check(rc[0] == 0u && rc[1] == 0u && npush[0] == 1u && npush[1] == 1u &&
              memcmp(&p0[0], &p0[1], sizeof(SimCqPush)) == 0 && memcmp(&tel[0], &tel[1], sizeof(BanzArcTelem)) == 0 &&
              p0[1].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED && p0[1].dwords[3] == DW_NOP_SWTC &&
              tel[1].err_code == BANZ_ERR_SOB_TIMEOUT && valid[0] == 1u && valid[1] == 0u &&
              sim_dccm_u8(BANZ_ARC_DCCM_CACHE_META_VA + 8u) == 0u,
              "SOB-Trim: main WAIT_SOB timeout -> NULL_DESC + SWTC + telemetry bit-exact vs fw_v1.6, "
              "ctrl cache now dropped (fail closed, dma_fatal clear)");
}

int main(void) {
    test_f5_v5_only();
    test_f1_prologue();
    test_f4_mid_signal();
    test_f4_mid_wait();
    test_f4_yield_resume();
    test_v16_differential();
    test_stress_147k();
    test_t1_cached_ci();
    test_t2_pow2_stride();
    test_t3_local_prod();
    printf("SIM_SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
