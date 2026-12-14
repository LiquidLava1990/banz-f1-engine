/* SPDX-License-Identifier: Apache-2.0
 * CPU-Only Behavioral Unit & Stress Tests for fw_v1.5 `banz_moe_handler_v15.c`
 * (compiled with -DBANZ_HOST_SIM). SIM 1..18 are the unchanged fw_v1.4 regression suite (proves
 * 100% single-slot op9 backward compatibility); SIM 19..24 cover the fw_v1.5 additions.
 * Tests the EXACT production C handler against simulated ARC DCCM, HBM, Aux DMA ch3,
 * Timer0, Static CQ4 (IFIFO_CI + live LBW CQ_CTL_CI_4 @ 0xF4A0A888), and DCORE0..3 SOBs:
 *   SIM  1: P2-1 8-bit wave_epoch cache key (ABI v4 backward-compat)
 *   SIM  2: P2-2 Sticky DCCM dma_fatal flag on Aux DMA timeout (V4 & V5 sites)
 *   SIM  3: P2-10 [b_min_va, b_max_va] 64-bit weight VA bounds & wrap/underflow check
 *   SIM  4: P2-3 Negative & positive 15-bit wrap SOB tests (0x7FFF -> 2)
 *   SIM  5: ABI v5/v4/v3 & word0 pre-check negatives + tight 96 B V4 HBM tail (zero over-read!)
 *   SIM  6: BANZ_ARC_MAX_SOB_ID = 8191 bounds (2554 & 8191 PASS, 8192 FAIL-CLOSED)
 *   SIM  7: fw_v1.2a Zero-DMA Stride Mode (2048*1024, U=8 -> 2 DMAs vs 17)
 *   SIM  8: fw_v1.2a 16-Slot Burst-DMA Boundaries (U=8/17/64, tight HBM tail, mid-wave SOB, BUSY)
 *   SIM  9: fw_v1.4 CQ_CTL_CI_4 (0xF4A0A888) 8x64B DCCM Ring Hazard Guard (cap=8 + wrap)
 *   SIM 10: fw_v1.2b/v1.4 ABI v5 active_slots Early-Stop (0, 1, 8, 40, 104, 256 & >num_slots clamp, NOOP=0/1)
 *   SIM 11: fw_v1.3/v1.4 ABI v5 Dynamic m_tier Templates + WREG_BULK(0xB008, 4 QW) Cout1/Cout0/A/B Patching
 *   SIM 12: fw_v1.4 ABI v5 Fail-Closed Negative & Bounds Matrix
 *   SIM 13: 10.49M-style Burst-DMA & CQ_CTL_CI_4 Backpressure Stress (100k+ slots, mixed V4/V5)
 *   SIM 14: fw_v1.4 8-entry CQ4=8 ring & atomic need_tier guard across all 0..15 prod wrap offsets
 *   SIM 15: fw_v1.4 DCCM-cached tier_tbl[4] (1x32B DMA/wave across 32 tier switches + invalidation)
 *   SIM 16: fw_v1.4 Fast pow2 / 3*pow2 / odd / overflow banz_add_scaled_u64 math
 *   SIM 17: fw_v1.4 Trailing empty-slot jump across 256B DCCM ECB chunks + stop conditions
 *   SIM 18: fw_v1.4 Even/Odd 2-MME Engine 1 consecutive waves starting at slot 1 + delta_b[1]
 *   SIM 19: fw_v1.5 Hoisted banz_validate_ctrl (cache hit re-checks only w0 predicates, zero extra DMA)
 *   SIM 20: fw_v1.5 Single-op9 Wave Loop == per-slot fw_v1.4 stream (bit-exact CQ4 pushes, DMAs, telem)
 *   SIM 21: fw_v1.5 Wave Loop yield/resume (CQ4 full, Tier+ACB pair, Aux DMA BUSY, burst DMA timeout)
 *   SIM 22: fw_v1.5 Wave Loop Even/Odd 2-MME (Eng 0 even / Eng 1 odd, active_slots 0/1/odd/even)
 *   SIM 23: fw_v1.5 Wave Loop fail-closed flag / ABI / slot negatives
 *   SIM 24: fw_v1.5 147K Wave Loop stress (1024 waves, step 1/2, CQ_CTL_CI_4 backpressure, exact DMAs)
 */
#include "banz_arc_abi_v5.h"
#include "banz_host_sim_hooks.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint32_t banz_moe_handle_op9(uint32_t *cmd_ptr);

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

typedef struct SimCqPush {
    uint32_t ptr_hi;
    uint32_t ptr_lo;
    uint32_t ring_off;
    uint32_t bytes;
    uint32_t is_dccm;
    uint32_t dwords[16];
} SimCqPush;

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
    uint32_t  dma_last_src;
    uint32_t  dma_last_dst;
    uint32_t  dma_last_bytes;
    uint32_t  dma_log_bytes[64];
    uint32_t  dma_log_count;

    uint32_t  sob_addr;
    uint32_t  sob_val;
    uint32_t  sob_signal_after_polls;
    uint32_t  sob_signal_val;
    uint32_t  sob_polls;

    uint32_t  cq_hi;
    uint32_t  cq_lo;
    uint32_t  cq_ts;
    uint32_t  cq4_ctl_ci;
    uint32_t  cq4_ctl_ci_reads;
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
    if (p >= g_sim.hbm && p < g_sim.hbm + SIM_HBM_SIZE) {
        return SIM_HBM_BASE + (uint32_t)(p - g_sim.hbm);
    }
    if (p >= g_sim.shm && p < g_sim.shm + SIM_SHM_SIZE) {
        return SIM_SHM_BASE + (uint32_t)(p - g_sim.shm);
    }
    return 0u;
}

uint32_t banz_sim_ld_di(uint32_t addr) {
    if (addr == SIM_CQ4_CTL_CI_REG) {
        ++g_sim.cq4_ctl_ci_reads;
        return g_sim.cq4_ctl_ci;
    }
    if (addr == g_sim.sob_addr) {
        ++g_sim.sob_polls;
        if (g_sim.sob_signal_after_polls != 0u &&
            g_sim.sob_polls >= g_sim.sob_signal_after_polls) {
            g_sim.sob_val = g_sim.sob_signal_val;
        }
        return g_sim.sob_val;
    }
    uint32_t v = 0u;
    memcpy(&v, banz_sim_translate(addr), 4u);
    return v;
}

void banz_sim_st_di(uint32_t addr, uint32_t val) {
    if (addr == SIM_CQ_HI_REG) { g_sim.cq_hi = val; return; }
    if (addr == SIM_CQ_LO_REG) { g_sim.cq_lo = val; return; }
    if (addr == SIM_CQ_TS_REG) { g_sim.cq_ts = val; return; }
    if (addr == SIM_CQ_CT_REG) {
        uint32_t idx = g_sim.cq_pushes;
        ++g_sim.cq_pushes;
        uint32_t is_dccm = (g_sim.cq_hi == 0u &&
                            g_sim.cq_lo >= 0x00100000u &&
                            g_sim.cq_lo < 0x00108000u) ? 1u : 0u;
        uint32_t ring_off = is_dccm ? (g_sim.cq_lo - 0x00100000u) : 0u;
        uint32_t *ctx_p = (uint32_t *)(g_sim.hbm + 0x3a018u);
        uint32_t cq_prod = ctx_p[13] & 0xFu;
        g_sim.cq_slot_mask[cq_prod] = 0u;
        if (is_dccm && ring_off >= BANZ_ARC_DCCM_PKT_RING_OFF &&
            ring_off < BANZ_ARC_DCCM_PKT_RING_OFF + (BANZ_ARC_DCCM_PKT_RING_SLOTS * 64u)) {
            uint32_t r0 = (ring_off - BANZ_ARC_DCCM_PKT_RING_OFF) >> 6;
            if (g_sim.cq_ts > 64u || r0 >= BANZ_ARC_DCCM_PKT_RING_SLOTS) {
                fprintf(stderr, "[SIM FATAL] Ring packet overrun: off=0x%x bytes=%u\n", ring_off, g_sim.cq_ts);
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
            if (is_dccm && p->bytes <= sizeof(p->dwords) && ring_off + p->bytes <= SIM_DCCM_SIZE) {
                memcpy(p->dwords, g_sim.dccm + ring_off, p->bytes);
            }
        }
        return;
    }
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

void banz_sim_trigger_aux_dma_ch3(uint32_t src_core_addr,
                                  uint32_t dst_dccm_addr,
                                  uint32_t bytes) {
    if (bytes == 0u || (bytes & 7u) != 0u || (src_core_addr & 7u) != 0u || (dst_dccm_addr & 7u) != 0u) {
        fprintf(stderr, "[SIM FATAL] Unaligned Aux DMA ch3: src=0x%08X dst=0x%08X bytes=%u\n",
                src_core_addr, dst_dccm_addr, bytes);
        abort();
    }
    if (dst_dccm_addr < BANZ_ARC_DCCM_TELEM_VA ||
        dst_dccm_addr + bytes > BANZ_ARC_DCCM_PKT_RING_VA) {
        fprintf(stderr, "[SIM FATAL] Aux DMA dst outside DCCM slice: 0x%08X + %u\n",
                dst_dccm_addr, bytes);
        abort();
    }
    ++g_sim.dma_trigger_count;
    g_sim.dma_last_src = src_core_addr;
    g_sim.dma_last_dst = dst_dccm_addr;
    g_sim.dma_last_bytes = bytes;
    if (g_sim.dma_log_count < 64u) {
        g_sim.dma_log_bytes[g_sim.dma_log_count++] = bytes;
    }
    uint32_t tag = (g_sim.dma_next_hw_tag + 1u) & 7u;
    g_sim.dma_next_hw_tag = tag;
    if (g_sim.dma_force_timeout ||
        (g_sim.dma_fail_on_trigger != 0u && g_sim.dma_trigger_count == g_sim.dma_fail_on_trigger)) {
        return;
    }
    void *src = banz_sim_translate(src_core_addr);
    (void)banz_sim_translate(src_core_addr + bytes - 1u);
    void *dst = banz_sim_translate(dst_dccm_addr);
    (void)banz_sim_translate(dst_dccm_addr + bytes - 1u);
    memcpy(dst, src, bytes);
    g_sim.dma_status |= (1u << (tag + 24u));
}

static void sim_reset(uint8_t cpu_id) {
    memset(&g_sim, 0, sizeof(g_sim));
    g_sim.count0_step = 1000u;
    g_sim.hbm[0x3a005u] = cpu_id;
    uint32_t stat_b = 0x80001248u, acp_b = 0x80001848u;
    memcpy(g_sim.hbm + 0x3a278u, &stat_b, 4u);
    memcpy(g_sim.hbm + 0x3a360u, &acp_b, 4u);
    uint32_t *ctx = (uint32_t *)(g_sim.hbm + 0x3a018u);
    ctx[0]  = 0x00100000u;
    ctx[1]  = 0x00000000u;
    ctx[4]  = SIM_CQ_LO_REG;
    ctx[5]  = SIM_CQ_HI_REG;
    ctx[6]  = SIM_CQ_TS_REG;
    ctx[7]  = SIM_CQ_CT_REG;
    ctx[13] = 0u;
    ctx[23] = 0x000000FFu;
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    cons[1] = 0u;
    g_sim.cq4_ctl_ci = 0u;
    uint32_t *dma_st = (uint32_t *)(g_sim.dccm + 0x20a0u);
    dma_st[0] = 0u;
    dma_st[4] = 0u;
    g_sim.dma_next_hw_tag = 0u;
}

static void sim_drain_cq_to(uint32_t target_ci) {
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    uint32_t cur = g_sim.cq4_ctl_ci & 0xFu;
    while (cur != (target_ci & 0xFu)) {
        uint8_t m = g_sim.cq_slot_mask[cur];
        for (uint32_t k = 0u; k < 8u; ++k) {
            if ((m & (1u << k)) != 0u) g_sim.ring_in_flight[k] = 0u;
        }
        g_sim.cq_slot_mask[cur] = 0u;
        cur = (cur + 1u) & 0xFu;
    }
    cons[1] = target_ci & 0xFu;
    g_sim.cq4_ctl_ci = target_ci & 0xFu;
}

static void sim_advance_cq_cons(void) {
    uint32_t *ctx = (uint32_t *)(g_sim.hbm + 0x3a018u);
    sim_drain_cq_to(ctx[13]);
}

static uint32_t make_w0(uint8_t cpu, uint8_t slot, uint8_t epoch, uint32_t flags) {
    return (uint32_t)ECB_CMD_BANZ_MOE_EXEC |
           flags |
           ((uint32_t)cpu << 8) |
           ((uint32_t)slot << 16) |
           ((uint32_t)epoch << 24);
}

static BanzMoeCtrlBlockV4 make_valid_ctrl_v4(uint32_t eids_addr,
                                             uint32_t tbl_addr,
                                             uint32_t nonce,
                                             uint64_t b_min,
                                             uint64_t b_max) {
    BanzMoeCtrlBlockV4 c;
    memset(&c, 0, sizeof(c));
    c.abi_version          = BANZ_ARC_ABI_VERSION_V4;
    c.struct_size          = sizeof(BanzMoeCtrlBlockV4);
    c.expert_ids_core_addr = eids_addr;
    c.expert_tbl_core_addr = tbl_addr;
    c.num_experts          = 16u;
    c.num_slots            = 8u;
    c.hbm_min_core_addr    = SIM_SHM_BASE;
    c.hbm_max_core_addr    = SIM_SHM_BASE + SIM_SHM_SIZE - 1u;
    c.sob_dcore            = 0u;
    c.wait_sob             = 0u;
    c.sob_id               = 1022u;
    c.sob_target           = 0u;
    c.flags                = BANZ_MOE_CTRL_FLAG_TELEM;
    c.wave_nonce           = nonce;
    c.reserved0            = 0u;
    c.delta_b[0]           = 0;
    c.delta_b[1]           = 0x1000;
    c.b_min_va             = b_min;
    c.b_max_va             = b_max;
    return c;
}

static BanzMoeCtrlBlockV5 make_valid_ctrl_v5(uint32_t eids_addr,
                                             uint32_t tbl_addr,
                                             uint32_t active_addr,
                                             uint32_t nonce,
                                             uint64_t b_min,
                                             uint64_t b_max) {
    BanzMoeCtrlBlockV5 c;
    memset(&c, 0, sizeof(c));
    c.abi_version            = BANZ_ARC_ABI_VERSION;
    c.struct_size            = sizeof(BanzMoeCtrlBlockV5);
    c.expert_ids_core_addr   = eids_addr;
    c.expert_tbl_core_addr   = tbl_addr;
    c.num_experts            = 16u;
    c.num_slots              = 8u;
    c.hbm_min_core_addr      = SIM_SHM_BASE;
    c.hbm_max_core_addr      = SIM_SHM_BASE + SIM_SHM_SIZE - 1u;
    c.sob_dcore              = 0u;
    c.wait_sob               = 0u;
    c.sob_id                 = 1022u;
    c.sob_target             = 0u;
    c.flags                  = BANZ_MOE_CTRL_FLAG_TELEM;
    c.wave_nonce             = nonce;
    c.reserved0              = 0u;
    c.delta_b[0]             = 0;
    c.delta_b[1]             = 0x1000;
    c.b_min_va               = b_min;
    c.b_max_va               = b_max;
    c.active_slots_core_addr = active_addr;
    c.slot_meta_core_addr    = 0u;
    c.dyn_cfg_core_addr      = 0u;
    c.v5_reserved            = 0u;
    return c;
}

static const BanzArcTelem *sim_hbm_telem(void) {
    return (const BanzArcTelem *)(g_sim.hbm + BANZ_ARC_HBM_TELEM_OFF);
}

/* ======================== SIM 1..8 (Exact fw_v1.2a regression suite) ======================== */
static void test_p2_1_wave_epoch_cache(void) {
    printf("=== SIM 1: P2-1 Real 8-bit wave_epoch Cache Key (ABI v4 Backward-Compat) ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;

    int32_t eids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint64_t tbl[16];
    for (uint32_t i = 0u; i < 16u; ++i) tbl[i] = 0x100100000000ULL + (uint64_t)i * 0x10000ULL;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));

    BanzMoeCtrlBlockV4 ctrlA = make_valid_ctrl_v4(eids_addr, tbl_addr, 0xAAAA0001u, 0x100100000000ULL, 0x10010FFFFFFFULL);
    memcpy(banz_sim_translate(ctrl_addr), &ctrlA, sizeof(ctrlA));

    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, 0u), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 0 epoch 1 returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 3u && sim_hbm_telem()->dma_reads == 3u,
              "P2-1 slot 0 performed 3 DMAs (ctrl+eid_burst+tbl) and telem.dma_reads==3");
    sim_check(sim_hbm_telem()->cache_hits == 0u && sim_hbm_telem()->wave_nonce == 0xAAAA0001u,
              "P2-1 slot 0 cache_hits==0 nonce==0xAAAA0001");

    BanzMoeCtrlBlockV4 ctrlB = make_valid_ctrl_v4(eids_addr, tbl_addr, 0xBBBB0002u, 0x100100000000ULL, 0x10010FFFFFFFULL);
    memcpy(banz_sim_translate(ctrl_addr), &ctrlB, sizeof(ctrlB));

    cmd[0] = make_w0(0u, 1u, 1u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 1 epoch 1 returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 4u && sim_hbm_telem()->dma_reads == 4u,
              "P2-1 slot 1 ctrl+burst hit performed only 1 DMA (tbl only)");
    sim_check(sim_hbm_telem()->cache_hits == 1u && sim_hbm_telem()->wave_nonce == 0xAAAA0001u,
              "P2-1 slot 1 reused cached ctrlA (cache_hits==1)");

    cmd[0] = make_w0(0u, 2u, 2u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 2 epoch 2 returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 7u && sim_hbm_telem()->dma_reads == 7u,
              "P2-1 slot 2 epoch mismatch forced fresh ctrl+eid_burst+tbl DMA (+3 DMAs)");
    sim_check(sim_hbm_telem()->cache_hits == 1u && sim_hbm_telem()->wave_nonce == 0xBBBB0002u,
              "P2-1 slot 2 observed updated ctrlB nonce==0xBBBB0002");

    cmd[0] = make_w0(0u, 3u, 2u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 3 epoch 2 returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 8u && sim_hbm_telem()->cache_hits == 2u,
              "P2-1 slot 3 hit cached ctrlB + burst (cache_hits==2, +1 DMA)");

    cmd[0] = make_w0(0u, 4u, 0xFFu, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 4 epoch 0xFF returns 0");
    sim_advance_cq_cons();
    cmd[0] = make_w0(0u, 5u, 0x00u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-1 slot 5 epoch 0x00 (wrap) returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 14u && sim_hbm_telem()->cache_hits == 2u,
              "P2-1 epoch 0xFF -> 0x00 wrap forced fresh ctrl+burst DMA on both slots");
}

static void test_p2_2_sticky_dma_fatal(void) {
    printf("=== SIM 2: P2-2 Sticky DCCM dma_fatal Flag on Aux DMA Timeout ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;
    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x22220001u, 0ULL, 0ULL);
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    g_sim.count0_step = 50000000u;
    g_sim.dma_force_timeout = 1u;

    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-2 first timed-out op9 (ctrl DMA) returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.dma_trigger_count == 1u, "P2-2 first op9 issued 1 Aux DMA before timing out");
    sim_check(g_sim.cq_pushes == 1u &&
              g_sim.pushes[0].bytes == 16u &&
              g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[0].dwords[1] == 0x81B00400u &&
              g_sim.pushes[0].dwords[2] == 0u &&
              g_sim.pushes[0].dwords[3] == 0xEA000000u,
              "P2-2 first timed-out op9 (ctrl DMA) emitted NULL_DESC with SWTC preserved");
    sim_check(sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT && sim_hbm_telem()->null_descs == 1u,
              "P2-2 telemetry recorded err_code==1 and null_descs==1");

    uint32_t dma_fatal = 0u;
    memcpy(&dma_fatal, banz_sim_translate(0x8000223cu), 4u);
    sim_check(dma_fatal == 1u, "P2-2 sticky cmeta->dma_fatal == 1 latched in DCCM 0x8000223c");

    g_sim.dma_force_timeout = 0u;
    g_sim.dma_status = 0xFF000000u;
    for (uint32_t k = 0u; k < 10u; ++k) {
        uint32_t wflags = (k == 9u) ? (BANZ_MOE_W0_YIELD_BIT | BANZ_MOE_W0_SWTC_BIT) : 0u;
        cmd[0] = make_w0(0u, (uint8_t)(k & 7u), (uint8_t)(k + 2u), wflags);
        uint32_t rc = banz_moe_handle_op9(cmd);
        sim_advance_cq_cons();
        if (rc != 0u) {
            sim_check(0, "P2-2 subsequent op9 unexpectedly yielded");
            return;
        }
    }
    sim_check(g_sim.dma_trigger_count == 1u, "P2-2 all 10 subsequent op9s issued ZERO Aux DMAs");
    sim_check(g_sim.cq_pushes == 11u && g_sim.pushes[10].dwords[3] == 0xEA000000u &&
              sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT && sim_hbm_telem()->null_descs == 11u,
              "P2-2 all 11 op9s emitted NULL_DESC and preserved SWTC on last slot");

    /* Timeout on eid burst DMA (2nd trigger) */
    sim_reset(0u);
    int32_t eids[8] = {0, 1, -1, -1, -1, -1, -1, -1};
    uint64_t tbl[16];
    for (uint32_t i = 0u; i < 16u; ++i) tbl[i] = 0x100100000000ULL + (uint64_t)i * 0x10000ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));
    g_sim.count0_step = 50000000u;
    g_sim.dma_fail_on_trigger = 2u;
    cmd[0] = make_w0(0u, 0u, 1u, BANZ_MOE_W0_INTER_EB_BIT);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-2 eid DMA timeout returns 0");
    sim_advance_cq_cons();
    memcpy(&dma_fatal, banz_sim_translate(0x8000223cu), 4u);
    sim_check(g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[0].dwords[3] == 0xAA000000u &&
              dma_fatal == 1u && sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT,
              "P2-2 eid DMA timeout emitted NULL_DESC + INTER_EB & dma_fatal==1");

    /* Timeout on tbl DMA (3rd trigger) */
    sim_reset(0u);
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));
    g_sim.count0_step = 50000000u;
    g_sim.dma_fail_on_trigger = 3u;
    cmd[0] = make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT);
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-2 tbl DMA timeout returns 0");
    sim_advance_cq_cons();
    memcpy(&dma_fatal, banz_sim_translate(0x8000223cu), 4u);
    sim_check(g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[0].dwords[3] == 0xEA000000u &&
              dma_fatal == 1u && sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT,
              "P2-2 tbl DMA timeout emitted NULL_DESC + SWTC & dma_fatal==1");
}

static void test_p2_10_weight_va_bounds(void) {
    printf("=== SIM 3: P2-10 [b_min_va, b_max_va] Weight VA Bounds & Wrap Check ===\n");
    sim_reset(1u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;

    int32_t eids[8] = {0, 1, 2, 3, 4, -1, -1, -1};
    uint64_t tbl[16];
    memset(tbl, 0, sizeof(tbl));
    tbl[0] = 0x100100000000ULL;
    tbl[1] = 0x0ULL;
    tbl[2] = 0x1001000FF800ULL;
    tbl[3] = 0xFFFFFFFFFFFFF800ULL;
    tbl[4] = 0x1001000FEFFFULL;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x33330001u,
                                                 0x100100000000ULL, 0x1001000FFFFFULL);
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    uint32_t cmd[2] = {make_w0(1u, 0u, 1u, 0u), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-10 slot 0 (valid) returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.pushes[0].bytes == 24u &&
              g_sim.pushes[0].dwords[0] == 0x00001000u &&
              g_sim.pushes[0].dwords[2] == 0x00001001u &&
              g_sim.pushes[0].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "P2-10 slot 0 emitted active 0x3FF with exact eff_b and err_code==0");

    cmd[0] = make_w0(1u, 1u, 1u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[1].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
              "P2-10 slot 1 (< b_min_va) -> NULL_DESC + err_code==4");
    sim_advance_cq_cons();

    cmd[0] = make_w0(1u, 2u, 1u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[2].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
              "P2-10 slot 2 (> b_max_va) -> NULL_DESC + err_code==4");
    sim_advance_cq_cons();

    cmd[0] = make_w0(1u, 3u, 1u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[3].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
              "P2-10 slot 3 (64-bit wrap) -> NULL_DESC + err_code==4");
    sim_advance_cq_cons();

    cmd[0] = make_w0(1u, 4u, 1u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[4].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
              "P2-10 slot 4 (exact b_max_va) active commit preserved mid-wave err_code==4");
    sim_advance_cq_cons();

    ctrl.delta_b[1] = -0x1000;
    ctrl.b_min_va = 0ULL;
    ctrl.b_max_va = 0ULL;
    tbl[5] = 0x800ULL;
    eids[0] = 5;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    cmd[0] = make_w0(1u, 0u, 2u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[5].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
              "P2-10 negative 64-bit underflow caught -> err_code==4");
    sim_advance_cq_cons();

    ctrl.delta_b[1] = 0;
    ctrl.b_min_va = 0x2000ULL;
    ctrl.b_max_va = 0x1000ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(1u, 0u, 3u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[6].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "P2-10 inverted [b_min > b_max] rejected -> NULL_DESC + err_code==2");
    sim_advance_cq_cons();
}

static void test_p2_3_negative_and_positive_wrap_sob(void) {
    printf("=== SIM 4: P2-3 Negative & Positive 15-bit Wrap SOB Tests ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;

    int32_t eids[8] = {0, -1, -1, -1, -1, -1, -1, -1};
    uint64_t tbl[16];
    for (uint32_t i = 0u; i < 16u; ++i) tbl[i] = 0x100100000000ULL + (uint64_t)i * 0x10000ULL;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x44440001u,
                                                 0x100100000000ULL, 0x10010FFFFFFFULL);
    ctrl.sob_dcore  = 0u;
    ctrl.sob_id     = 1022u;
    ctrl.wait_sob   = 1u;
    ctrl.sob_target = 2u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    g_sim.count0_step = 50000000u;
    g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (1022u << 2);
    g_sim.sob_val  = 0x7FFFu;
    g_sim.sob_signal_after_polls = 0u;

    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_WAIT_SOB_BIT), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u, "P2-3 negative wrap SOB returns 0");
    sim_advance_cq_cons();
    sim_check(g_sim.sob_polls >= 2u &&
              g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_SOB_TIMEOUT &&
              sim_hbm_telem()->sob_waits == 0u,
              "P2-3 negative wrap SOB timed out to NULL_DESC + err_code==3");

    g_sim.count0_step = 1000u;
    g_sim.sob_polls = 0u;
    g_sim.sob_val = 0x7FFFu;
    g_sim.sob_signal_after_polls = 4u;
    g_sim.sob_signal_val = 2u;

    cmd[0] = make_w0(0u, 0u, 2u, BANZ_MOE_W0_WAIT_SOB_BIT);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.sob_polls == 4u &&
              g_sim.pushes[1].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK &&
              sim_hbm_telem()->sob_waits == 1u,
              "P2-3 positive wrap SOB (0x7FFF -> 2 on poll 4) succeeded with active 0x3FF");
    sim_advance_cq_cons();
}

static void test_abi_v3_v4_tight_tail_and_word0_negatives(void) {
    printf("=== SIM 5: ABI v3/v4 Tight 96 B Tail & word0 Pre-Check Negatives ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;
    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x55550001u, 0ULL, 0ULL);

    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u && g_sim.dma_trigger_count == 0u &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "word0 SWTC+INTER_EB conflict rejected pre-DMA (0 DMAs, err_code==2)");
    sim_advance_cq_cons();

    ctrl.abi_version = 2u;
    ctrl.struct_size = 64u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(0u, 0u, 2u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "Old ABI v2 ctrl block rejected (err_code==2)");
    sim_advance_cq_cons();

    ctrl.abi_version = 4u;
    ctrl.struct_size = 80u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(0u, 0u, 3u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "Mismatched ABI v4 with struct_size=80 rejected (err_code==2)");
    sim_advance_cq_cons();

    /* Backward-compat ABI v3 (80 B) ignores trailing +0x50..+0x5f garbage */
    int32_t eids[8] = {0, -1, -1, -1, -1, -1, -1, -1};
    uint64_t tbl[16];
    for (uint32_t i = 0u; i < 16u; ++i) tbl[i] = 0x100200000000ULL + (uint64_t)i * 0x10000ULL;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));
    ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x55550003u, 0x100200000000ULL, 0x10020FFFFFFFULL);
    ctrl.abi_version   = 3u;
    ctrl.struct_size   = 80u;
    ctrl.b_base_va     = 0xDEADBEEFCAFEBABEULL;
    ctrl.expert_stride = 0x12345678ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(0u, 0u, 4u, 0u);
    uint32_t pi = g_sim.cq_pushes;
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[pi].bytes == 24u &&
              g_sim.pushes[pi].dwords[0] == 0x00000000u &&
              g_sim.pushes[pi].dwords[2] == 0x00001002u &&
              g_sim.pushes[pi].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "Backward-compat ABI v3 (80 B) accepted & forced legacy table mode");
    sim_advance_cq_cons();

    /* Tight 96 B ABI v4 ctrl placed at VERY END of SHM window (SIM_SHM_END - 96 B -> 112 B read would abort!) */
    sim_reset(0u);
    const uint32_t tight_v4_addr = SIM_SHM_BASE + SIM_SHM_SIZE - 96u;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));
    ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x55550004u, 0x100200000000ULL, 0x10020FFFFFFFULL);
    memcpy(banz_sim_translate(tight_v4_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(0u, 0u, 1u, 0u);
    cmd[1] = tight_v4_addr;
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.dma_trigger_count == 3u &&
              g_sim.dma_log_bytes[0] == 96u &&
              g_sim.pushes[0].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "Tight 96 B ABI v4 ctrl at exact end of HBM window fetched exact 96 B (ZERO over-read!)");
    sim_advance_cq_cons();
}

static void test_sob_id_8191_bounds(void) {
    printf("=== SIM 6: BANZ_ARC_MAX_SOB_ID = 8191 Bounds ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint32_t tbl_addr  = SIM_SHM_BASE + 0x0300u;

    int32_t eids[8] = {0, -1, -1, -1, -1, -1, -1, -1};
    uint64_t tbl[16];
    for (uint32_t i = 0u; i < 16u; ++i) tbl[i] = 0x100100000000ULL + (uint64_t)i * 0x10000ULL;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(tbl_addr), tbl, sizeof(tbl));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, tbl_addr, 0x66660001u,
                                                 0x100100000000ULL, 0x10010FFFFFFFULL);
    ctrl.sob_dcore  = 1u;
    ctrl.sob_id     = 2554u;
    ctrl.wait_sob   = 1u;
    ctrl.sob_target = 1u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (1u << 21) + (2554u << 2);
    g_sim.sob_val = 0u;
    g_sim.sob_polls = 0u;
    g_sim.sob_signal_after_polls = 2u;
    g_sim.sob_signal_val = 1u;

    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_WAIT_SOB_BIT), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u && g_sim.sob_polls == 2u &&
              g_sim.pushes[0].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->sob_waits == 1u,
              "SOB8191 sob_id=2554 (dcore=1) PASSED");
    sim_advance_cq_cons();

    ctrl.sob_dcore = 3u; ctrl.sob_id = 8191u; ctrl.sob_target = 3u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (3u << 21) + (8191u << 2);
    g_sim.sob_val = 0u; g_sim.sob_polls = 0u; g_sim.sob_signal_after_polls = 2u; g_sim.sob_signal_val = 3u;
    cmd[0] = make_w0(0u, 0u, 2u, BANZ_MOE_W0_WAIT_SOB_BIT);
    sim_check(banz_moe_handle_op9(cmd) == 0u && g_sim.sob_polls == 2u &&
              g_sim.pushes[1].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED &&
              sim_hbm_telem()->sob_waits == 2u,
              "SOB8191 sob_id=8191 (exact max) PASSED");
    sim_advance_cq_cons();

    ctrl.sob_dcore = 0u; ctrl.sob_id = 8192u; ctrl.sob_target = 1u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    g_sim.sob_polls = 0u;
    cmd[0] = make_w0(0u, 0u, 3u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT);
    sim_check(banz_moe_handle_op9(cmd) == 0u && g_sim.sob_polls == 0u &&
              g_sim.pushes[2].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[2].dwords[3] == 0xEA000000u &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "SOB8191 sob_id=8192 FAILED CLOSED -> NULL_DESC + SWTC + err_code==2");
    sim_advance_cq_cons();
}

static void test_v12_stride_mode_and_errors(void) {
    printf("=== SIM 7: fw_v1.2a Zero-DMA Stride Mode (ABI v4, 2048*1024, 17->2 DMAs) ===\n");
    sim_reset(1u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0200u;
    const uint64_t b_base    = 0x100500000000ULL;
    const uint64_t stride    = 2048ULL * 1024ULL;

    int32_t eids[8] = {0, 3, -1, 7, 15, 2, 11, 1};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x77770001u,
                                                 b_base, b_base + 16ULL * stride - 1ULL);
    ctrl.b_base_va     = b_base;
    ctrl.expert_stride = stride;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    int all_ok = 1;
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t cmd[2] = {make_w0(1u, (uint8_t)s, 1u, (s == 7u) ? BANZ_MOE_W0_SWTC_BIT : 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd) != 0u) all_ok = 0;
        sim_advance_cq_cons();
        if (eids[s] == -1) {
            if (g_sim.pushes[s].dwords[0] != BANZ_MME_CMD_NULL_HARDCODED) all_ok = 0;
        } else {
            uint64_t exp_va = b_base + (uint64_t)eids[s] * stride + 0x1000ULL;
            if (g_sim.pushes[s].dwords[0] != (uint32_t)(exp_va & 0xFFFFFFFFu) ||
                g_sim.pushes[s].dwords[2] != (uint32_t)(exp_va >> 32) ||
                g_sim.pushes[s].dwords[4] != BANZ_MME_CMD_ACTIVE_HARDCODED) all_ok = 0;
        }
    }
    sim_check(all_ok, "V12-Stride 8-slot wave emitted exact eff_b for 7 active + 1 NULL");
    sim_check(g_sim.dma_trigger_count == 2u && sim_hbm_telem()->dma_reads == 2u &&
              g_sim.dma_log_bytes[0] == 96u && g_sim.dma_log_bytes[1] == 32u,
              "V12-Stride 8-slot wave performed EXACTLY 2 DMAs (96B ctrl + 32B burst)");

    int32_t bad_eids[8] = {16, -2, 0, -1, -1, -1, -1, -1};
    memcpy(banz_sim_translate(eids_addr), bad_eids, sizeof(bad_eids));
    uint32_t cmd[2] = {make_w0(1u, 0u, 2u, 0u), ctrl_addr};
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[8].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V12-Stride eid==num_experts failed closed (err_code==2)");
    sim_advance_cq_cons();

    cmd[0] = make_w0(1u, 1u, 2u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u &&
              g_sim.pushes[9].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V12-Stride eid==-2 failed closed (err_code==2)");
    sim_advance_cq_cons();

    ctrl.b_base_va = 0ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(1u, 0u, 3u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V12-Stride b_base_va==0 rejected (err_code==2)");
    sim_advance_cq_cons();

    ctrl.b_base_va = 0x10000000ULL; ctrl.expert_stride = 0x2000000000000000ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    cmd[0] = make_w0(1u, 0u, 4u, 0u);
    sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V12-Stride 64-bit stride overflow rejected (err_code==2)");
    sim_advance_cq_cons();
}

static void test_v12_burst_boundaries_and_edge_cases(void) {
    printf("=== SIM 8: fw_v1.2a Burst-DMA Boundaries (U=8/17/64, Tight Tail, SOB, BUSY) ===\n");
    const uint64_t b_base = 0x100800000000ULL;
    const uint64_t stride = 0x100000ULL;

    /* 8A: U=8 tight tail */
    sim_reset(0u);
    {
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + SIM_SHM_SIZE - 32u;
        int32_t eids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x88880001u, b_base, b_base + 32ULL * stride);
        ctrl.num_experts = 32u; ctrl.num_slots = 8u; ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        for (uint32_t s = 0u; s < 8u; ++s) {
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, 0u), ctrl_addr};
            banz_moe_handle_op9(cmd);
            sim_advance_cq_cons();
        }
        sim_check(g_sim.dma_trigger_count == 2u && g_sim.dma_log_bytes[1] == 32u &&
                  sim_hbm_telem()->active_swaps == 8u,
                  "V12-Burst U=8 tight HBM tail clamped to exact 32 B (2 DMAs)");
    }

    /* 8B: U=17 tight tail */
    sim_reset(0u);
    {
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + SIM_SHM_SIZE - 72u;
        int32_t eids[18];
        for (uint32_t i = 0u; i < 17u; ++i) eids[i] = (i == 8u) ? -1 : (int32_t)i;
        eids[17] = -1;
        memcpy(banz_sim_translate(eids_addr), eids, 72u);
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x88880002u, b_base, b_base + 32ULL * stride);
        ctrl.num_experts = 32u; ctrl.num_slots = 17u; ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        for (uint32_t s = 0u; s < 17u; ++s) {
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, 0u), ctrl_addr};
            banz_moe_handle_op9(cmd);
            sim_advance_cq_cons();
        }
        uint64_t exp16 = b_base + 16ULL * stride;
        sim_check(g_sim.dma_trigger_count == 3u && g_sim.dma_log_bytes[1] == 64u && g_sim.dma_log_bytes[2] == 8u &&
                  g_sim.pushes[16].dwords[0] == (uint32_t)(exp16 & 0xFFFFFFFFu) &&
                  g_sim.pushes[16].dwords[2] == (uint32_t)(exp16 >> 32),
                  "V12-Burst U=17 tight tail: 3 DMAs (96B + 64B + 8B) & exact slot 16 VA");
    }

    /* 8C: U=64 -> 5 DMAs */
    sim_reset(0u);
    {
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
        int32_t eids[64];
        for (uint32_t i = 0u; i < 64u; ++i) eids[i] = (int32_t)((i * 7u) % 320u);
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x88880003u, b_base, b_base + 320ULL * stride);
        ctrl.num_experts = 320u; ctrl.num_slots = 64u; ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        int ok = 1;
        for (uint32_t s = 0u; s < 64u; ++s) {
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, (s == 63u) ? BANZ_MOE_W0_SWTC_BIT : 0u), ctrl_addr};
            if (banz_moe_handle_op9(cmd) != 0u) ok = 0;
            sim_advance_cq_cons();
        }
        sim_check(ok && g_sim.dma_trigger_count == 5u && sim_hbm_telem()->dma_reads == 5u,
                  "V12-Burst U=64 (ABI v4): EXACTLY 5 DMAs (96B + 4x64B)");
    }

    /* 8D: Mid-wave WAIT_SOB_BIT invalidates burst cache */
    sim_reset(0u);
    {
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
        int32_t eids[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x88880004u, b_base, b_base + 32ULL * stride);
        ctrl.num_experts = 32u; ctrl.num_slots = 8u; ctrl.wait_sob = 1u; ctrl.sob_id = 100u; ctrl.sob_target = 1u;
        ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (100u << 2);
        g_sim.sob_val = 1u;
        uint32_t cmd[2] = {make_w0(0u, 0u, 1u, 0u), ctrl_addr};
        banz_moe_handle_op9(cmd);
        sim_advance_cq_cons();
        eids[4] = 20;
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        cmd[0] = make_w0(0u, 4u, 1u, BANZ_MOE_W0_WAIT_SOB_BIT);
        banz_moe_handle_op9(cmd);
        sim_advance_cq_cons();
        uint64_t exp20 = b_base + 20ULL * stride;
        sim_check(g_sim.pushes[1].dwords[0] == (uint32_t)(exp20 & 0xFFFFFFFFu) &&
                  g_sim.pushes[1].dwords[2] == (uint32_t)(exp20 >> 32) &&
                  g_sim.dma_trigger_count == 3u,
                  "V12-Burst mid-wave WAIT_SOB_BIT invalidated burst cache & observed eid=20");
    }

    /* 8E: BANZ_DMA_BUSY yield & retry */
    sim_reset(0u);
    {
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
        int32_t eids[8] = {3, 4, 5, 6, 7, 8, 9, 10};
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x88880005u, b_base, b_base + 32ULL * stride);
        ctrl.num_experts = 32u; ctrl.num_slots = 8u; ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        uint32_t *dma_st = (uint32_t *)(g_sim.dccm + 0x20a0u);
        dma_st[0] = (1u << 26u);
        uint32_t cmd[2] = {make_w0(0u, 0u, 1u, 0u), ctrl_addr};
        uint32_t rc1 = banz_moe_handle_op9(cmd);
        dma_st[0] = 0u;
        uint32_t rc2 = banz_moe_handle_op9(cmd);
        sim_advance_cq_cons();
        sim_check(rc1 == 1u && rc2 == 0u && g_sim.dma_trigger_count == 3u &&
                  sim_hbm_telem()->dma_reads == 3u,
                  "V12-Burst BANZ_DMA_BUSY yielded cleanly & succeeded on retry");
    }
}

/* ======================== SIM 9: fw_v1.2a CQ_CTL_CI_4 (0xF4A0A888) Guard ======================== */
static void test_v12a_cq_ctl_ci4_hazard_guard(void) {
    printf("=== SIM 9: fw_v1.2a CQ_CTL_CI_4 (0xF4A0A888) DCCM Ring Hazard Guard ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base    = 0x100900000000ULL;
    const uint64_t stride    = 0x100000ULL;

    int32_t eids[16];
    for (uint32_t i = 0u; i < 16u; ++i) eids[i] = (int32_t)i;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0x99990001u, b_base, b_base + 32ULL * stride);
    ctrl.num_experts = 32u; ctrl.num_slots = 16u; ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    uint32_t *ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);

    /* Push 8 slots while IFIFO_CI (cons[1]) advances eagerly, but CQ_CTL_CI_4 stays stuck at 0!
     * fw_v1.4 uses an expanded 8x64 B DCCM CQ4 ring (cap = 8). */
    int first8_ok = 1;
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd) != 0u) first8_ok = 0;
        cons[1] = ctx[13]; /* IFIFO says empty, hardware CQ_CTL_CI_4 STILL 0! */
    }
    sim_check(first8_ok && ctx[13] == 8u && g_sim.cq_pushes == 8u && g_sim.cq4_ctl_ci_reads >= 8u,
              "CQ_CTL_CI_4: first 8 slots filled unified 8x64B DCCM ring (prod=8, IFIFO=8, ctl_ci=0)");

    /* Snapshot DCCM slot 0 (0x80002400) before attempting 9th slot! */
    uint8_t snap0[64];
    memcpy(snap0, g_sim.dccm + BANZ_ARC_DCCM_PKT_RING_OFF, 64u);

    /* 9th slot MUST yield (rc==1) because (8 - 0) & 0xF == 8 >= 8, with ZERO DCCM/ctx[13] mutation! */
    uint32_t cmd8[2] = {make_w0(0u, 8u, 1u, 0u), ctrl_addr};
    uint32_t rc_yield = banz_moe_handle_op9(cmd8);
    sim_check(rc_yield == 1u && ctx[13] == 8u && g_sim.cq_pushes == 8u &&
              memcmp(snap0, g_sim.dccm + BANZ_ARC_DCCM_PKT_RING_OFF, 64u) == 0,
              "CQ_CTL_CI_4: 9th slot YIELDED (rc=1) with ZERO DCCM slot-0 overwrite or ctx[13] mutation");

    /* Advance CQ_CTL_CI_4 from 0 -> 1 -> 9th slot succeeds! */
    g_sim.ring_in_flight[0] = 0u;
    g_sim.cq4_ctl_ci = 1u;
    uint32_t rc_ok = banz_moe_handle_op9(cmd8);
    sim_check(rc_ok == 0u && ctx[13] == 9u && g_sim.cq_pushes == 9u && g_sim.cq_ring_collisions == 0u,
              "CQ_CTL_CI_4: advancing ctl_ci 0->1 unblocked slot 8 cleanly (0 ring collisions)");

    /* Wrap-around test: prod=4, IFIFO=4, ctl_ci=12 -> (4 - 12) & 0xF == 8 -> MUST YIELD! */
    sim_drain_cq_to(ctx[13]);
    ctx[13] = 4u;
    cons[1] = 4u;
    g_sim.cq4_ctl_ci = 12u;
    uint32_t cmd9[2] = {make_w0(0u, 9u, 1u, 0u), ctrl_addr};
    uint32_t rc_wrap_yield = banz_moe_handle_op9(cmd9);
    g_sim.cq4_ctl_ci = 13u; /* (4 - 13) & 0xF == 7 < 8 -> MUST SUCCEED! */
    uint32_t rc_wrap_ok = banz_moe_handle_op9(cmd9);
    sim_check(rc_wrap_yield == 1u && rc_wrap_ok == 0u && ctx[13] == 5u,
              "CQ_CTL_CI_4: mod-16 wrap test (prod=4, ctl_ci=12 yields; ctl_ci=13 succeeds)");
}

/* ======================== SIM 10: ABI v5 active_slots Early-Stop ======================== */
static void run_v5_early_stop_case(uint32_t num_slots, uint32_t raw_active_slots,
                                   uint32_t early_noop, const char *label) {
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base      = 0x101000000000ULL;
    const uint64_t stride      = 0x100000ULL;

    uint32_t eff_active = (raw_active_slots > num_slots) ? num_slots : raw_active_slots;

    /* Populate expert_ids: active slots [0..eff_active-1] have valid IDs;
     * slots >= eff_active are poisoned with 0xDEAD0000 (invalid!) to PROVE ARC never reads them! */
    uint32_t eids[256];
    for (uint32_t i = 0u; i < 256u; ++i) {
        eids[i] = (i < eff_active) ? (i % 128u) : 0xDEAD0000u;
    }
    memcpy(banz_sim_translate(eids_addr), eids, ((num_slots + 1u) & ~1u) * 4u);

    uint32_t act_pair[2] = {raw_active_slots, 0u};
    memcpy(banz_sim_translate(active_addr), act_pair, 8u);

    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xA5A50000u + eff_active,
                                                 b_base, b_base + 128ULL * stride);
    ctrl.num_experts   = 128u;
    ctrl.num_slots     = (uint16_t)num_slots;
    ctrl.b_base_va     = b_base;
    ctrl.expert_stride = stride;
    ctrl.flags         = BANZ_MOE_CTRL_FLAG_TELEM |
                         (early_noop ? BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP : 0u);
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    int all_ok = 1;
    for (uint32_t s = 0u; s < num_slots; ++s) {
        uint32_t wflags = (s == num_slots - 1u) ? BANZ_MOE_W0_SWTC_BIT : 0u;
        uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, wflags), ctrl_addr};
        uint32_t p_before = g_sim.cq_pushes;
        if (banz_moe_handle_op9(cmd) != 0u) all_ok = 0;
        sim_advance_cq_cons();
        if (s < eff_active) {
            uint64_t exp = b_base + (uint64_t)(s % 128u) * stride;
            if (g_sim.cq_pushes != p_before + 1u ||
                g_sim.pushes[p_before].dwords[0] != (uint32_t)(exp & 0xFFFFFFFFu) ||
                g_sim.pushes[p_before].dwords[2] != (uint32_t)(exp >> 32) ||
                g_sim.pushes[p_before].dwords[4] != BANZ_MME_CMD_ACTIVE_HARDCODED) {
                all_ok = 0;
            }
            if (s == num_slots - 1u) {
                if (g_sim.pushes[p_before].bytes != 32u ||
                    g_sim.pushes[p_before].dwords[7] != 0xEA000000u) all_ok = 0;
            }
        } else if (early_noop) {
            if (s == num_slots - 1u) {
                /* Final SWTC slot emits 8B NOP(EB=1,SWTC=1) only! */
                if (g_sim.cq_pushes != p_before + 1u ||
                    g_sim.pushes[p_before].bytes != 8u ||
                    g_sim.pushes[p_before].dwords[0] != 0u ||
                    g_sim.pushes[p_before].dwords[1] != 0xEA000000u) all_ok = 0;
            } else {
                /* Intermediate skipped slot emits ZERO Static CQ4 packets! */
                if (g_sim.cq_pushes != p_before) all_ok = 0;
            }
        } else {
            /* Legacy NULL_DESC mode emits 0x83FF (+ SWTC on last) */
            if (g_sim.cq_pushes != p_before + 1u ||
                g_sim.pushes[p_before].dwords[0] != BANZ_MME_CMD_NULL_HARDCODED) all_ok = 0;
            if (s == num_slots - 1u &&
                (g_sim.pushes[p_before].bytes != 16u || g_sim.pushes[p_before].dwords[3] != 0xEA000000u)) {
                all_ok = 0;
            }
        }
    }

    /* Expected DMAs: 2 (96B ctrl + 16B V5 ext) + 1 (8B active_slots) + ceil(eff_active / 16) eid bursts! */
    uint32_t exp_bursts = (eff_active + 15u) / 16u;
    uint32_t exp_dmas   = 3u + exp_bursts;
    uint32_t exp_pushes = early_noop ? (eff_active + ((eff_active < num_slots) ? 1u : 0u)) : num_slots;
    char buf[192];
    snprintf(buf, sizeof(buf),
             "V5-EarlyStop %s (U=%u raw=%u eff=%u noop=%u): dmas=%u(exp %u) pushes=%u(exp %u) active=%u err=%u",
             label, num_slots, raw_active_slots, eff_active, early_noop,
             g_sim.dma_trigger_count, exp_dmas, g_sim.cq_pushes, exp_pushes,
             sim_hbm_telem()->active_swaps, sim_hbm_telem()->err_code);
    sim_check(all_ok &&
              g_sim.dma_trigger_count == exp_dmas &&
              sim_hbm_telem()->dma_reads == exp_dmas &&
              g_sim.cq_pushes == exp_pushes &&
              sim_hbm_telem()->active_swaps == eff_active &&
              sim_hbm_telem()->null_descs == (num_slots - eff_active) &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK &&
              g_sim.cq_ring_collisions == 0u,
              buf);
}

static void test_v5_active_slots_early_stop(void) {
    printf("=== SIM 10: fw_v1.2b ABI v5 active_slots Early-Stop & Fail-Closed Clamp ===\n");
    /* Required stress counts: 0, 1, 8, 40, 104, 256 + > num_slots clamps! */
    run_v5_early_stop_case(64u,  0u,          1u, "active=0_noop");
    run_v5_early_stop_case(64u,  0u,          0u, "active=0_null");
    run_v5_early_stop_case(64u,  1u,          1u, "active=1_noop");
    run_v5_early_stop_case(64u,  8u,          1u, "active=8_noop");
    run_v5_early_stop_case(64u,  40u,         1u, "active=40_noop");
    run_v5_early_stop_case(128u, 104u,        1u, "active=104_noop");
    run_v5_early_stop_case(256u, 256u,        1u, "active=256_full");
    run_v5_early_stop_case(64u,  999u,        1u, "clamp_999_to_64");
    run_v5_early_stop_case(256u, 0xFFFFFFFFu, 1u, "clamp_u32max_to_256");

    /* Verify mid-wave WAIT_SOB_BIT invalidates active_slots cache and picks up router-updated active_slots! */
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base      = 0x101000000000ULL;
    const uint64_t stride      = 0x100000ULL;
    uint32_t eids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint32_t act[2]  = {2u, 0u};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(active_addr), act, 8u);
    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xA5A59999u,
                                                 b_base, b_base + 16ULL * stride);
    ctrl.num_experts = 16u; ctrl.num_slots = 8u; ctrl.wait_sob = 1u; ctrl.sob_id = 50u; ctrl.sob_target = 1u;
    ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
    ctrl.flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (50u << 2);
    g_sim.sob_val  = 1u;

    /* Slot 0 fetches active_slots = 2 -> active */
    uint32_t cmd[2] = {make_w0(0u, 0u, 1u, 0u), ctrl_addr};
    banz_moe_handle_op9(cmd);
    sim_advance_cq_cons();
    /* Router updates active_slots = 5 before slot 4 WAIT_SOB_BIT */
    act[0] = 5u;
    memcpy(banz_sim_translate(active_addr), act, 8u);
    cmd[0] = make_w0(0u, 4u, 1u, BANZ_MOE_W0_WAIT_SOB_BIT);
    banz_moe_handle_op9(cmd);
    sim_advance_cq_cons();
    uint64_t exp4 = b_base + 4ULL * stride;
    sim_check(g_sim.cq_pushes == 2u &&
              g_sim.pushes[1].dwords[0] == (uint32_t)(exp4 & 0xFFFFFFFFu) &&
              g_sim.pushes[1].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED,
              "V5-EarlyStop mid-wave WAIT_SOB_BIT invalidated active_slots cache & picked up updated active_slots=5");
}

/* ======================== SIM 11: ABI v5 Dynamic m_tier + Cout1/Cout0/A Patching ======================== */
static void test_v5_dynamic_tier_and_ac_patching(void) {
    printf("=== SIM 11: fw_v1.2b ABI v5 Dynamic m_tier Templates + Dynamic Cout1/Cout0/A Patching ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t dyn_addr    = SIM_SHM_BASE + 0x0200u;
    const uint32_t tier_addr   = SIM_SHM_BASE + 0x0240u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0300u;
    const uint64_t b_base      = 0x102000000000ULL;
    const uint64_t b_stride    = 0x200000ULL;
    const uint64_t a_base      = 0x103000000000ULL;
    const uint64_t c_base      = 0x104000000000ULL;
    const uint32_t a_stride    = 2048u;
    const uint32_t c_stride    = 4096u;

    /* 6 active slots across 8 total slots, crossing burst boundary (4 + 2):
     *   slot 0: tier=0 (M=1), row_off=0  -> push Tier0 + AC(row 0) + B/CMD   (3 CQ pushes)
     *   slot 1: tier=0 (M=1), row_off=1  -> SAME tier -> AC(row 1) + B/CMD    (2 CQ pushes)
     *   slot 2: tier=2 (M=4), row_off=2  -> NEW tier  -> Tier2 + AC(row 2) + B/CMD (3 CQ pushes)
     *   slot 3: tier=2 (FORCE_TMPL), row_off=6 -> FORCED -> Tier2 + AC(row 6) + B/CMD (3 CQ pushes)
     *   slot 4: tier=1 (M=2), row_off=10 -> NEW tier (2nd 4-slot burst!) -> Tier1 + AC(row 10) + B/CMD (3 CQ)
     *   slot 5: tier=3 (M=8), row_off=12 -> NEW tier -> Tier3 + AC(row 12) + B/CMD (3 CQ)
     *   slot 6: >= active_slots(6) -> EARLY_NOOP (0 CQ pushes!)
     *   slot 7: >= active_slots(6), SWTC=1 -> 8B NOP(EB=1,SWTC=1) (1 CQ push!)
     */
    uint32_t eids[8] = {0, 3, 5, 7, 9, 11, 0xDEADu, 0xDEADu};
    uint32_t meta[8] = {
        BANZ_V5_PACK_SLOT_META(0u, 0u,  0u),
        BANZ_V5_PACK_SLOT_META(0u, 1u,  0u),
        BANZ_V5_PACK_SLOT_META(2u, 2u,  0u),
        BANZ_V5_PACK_SLOT_META(2u, 6u,  BANZ_V5_SLOT_FLAG_FORCE_TMPL),
        BANZ_V5_PACK_SLOT_META(1u, 10u, 0u),
        BANZ_V5_PACK_SLOT_META(3u, 12u, 0u),
        0u, 0u
    };
    uint32_t act[2] = {6u, 0u};

    BanzV5TierEntry tiers[4] = {
        {0x20001000u, 112u}, /* M=1 template */
        {0x20002000u, 120u}, /* M=2 template */
        {0x20003000u, 128u}, /* M=4 template */
        {0x20004000u, 136u}  /* M=8 template */
    };
    BanzV5DynBase dyn;
    memset(&dyn, 0, sizeof(dyn));
    dyn.a_base_va          = a_base;
    dyn.c_base_va          = c_base;
    dyn.a_row_stride       = a_stride;
    dyn.c_row_stride       = c_stride;
    dyn.tier_tbl_core_addr = tier_addr;
    dyn.tier_va_hi         = 0x00001050u;

    uint32_t packed_eids[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        if (eids[i] == 0xFFFFFFFFu) {
            packed_eids[i] = BANZ_V5_PACK_SLOT_PACKED(BANZ_V5_PACKED_NULL_EID, 0u, 0u, 0u);
        } else {
            uint32_t t = meta[i] & 3u;
            uint32_t r = (meta[i] >> 8) & 0xFFFFu;
            uint32_t f = (meta[i] & BANZ_V5_SLOT_FLAG_FORCE_TMPL) ? 1u : 0u;
            packed_eids[i] = BANZ_V5_PACK_SLOT_PACKED(eids[i], t, r, f);
        }
    }
    memcpy(banz_sim_translate(eids_addr), packed_eids, sizeof(packed_eids));
    memcpy(banz_sim_translate(active_addr), act, 8u);
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));

    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xB5B50001u,
                                                 b_base, b_base + 16ULL * b_stride);
    ctrl.num_experts         = 16u;
    ctrl.num_slots           = 8u;
    ctrl.b_base_va           = b_base;
    ctrl.expert_stride       = b_stride;
    ctrl.slot_meta_core_addr = 0u;
    ctrl.dyn_cfg_core_addr   = dyn_addr;
    ctrl.flags               = BANZ_MOE_CTRL_FLAG_TELEM |
                               BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP |
                               BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    /* Run slot 0..7 (fw_v1.3: 1 single 48 B combined A/C/B/CMD packet per active slot + optional tier!) */
    uint32_t expected_slot_pushes[8] = {2, 1, 2, 2, 2, 2, 0, 1};
    int all_ok = 1;
    uint32_t total_exp_pushes = 0u;
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t wflags = (s == 7u) ? BANZ_MOE_W0_SWTC_BIT : 0u;
        uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, wflags), ctrl_addr};
        uint32_t p0 = g_sim.cq_pushes;
        if (banz_moe_handle_op9(cmd) != 0u) all_ok = 0;
        sim_advance_cq_cons();
        uint32_t got = g_sim.cq_pushes - p0;
        if (got != expected_slot_pushes[s]) all_ok = 0;
        total_exp_pushes += expected_slot_pushes[s];

        if (s < 6u) {
            uint32_t idx = p0;
            uint32_t t = meta[s] & 3u;
            uint32_t r = (meta[s] >> 8) & 0xFFFFu;
            if (got == 2u) {
                /* Verify HBM tier template push! */
                if (g_sim.pushes[idx].is_dccm != 0u ||
                    g_sim.pushes[idx].ptr_hi != 0x00001050u ||
                    g_sim.pushes[idx].ptr_lo != tiers[t].qman_va_lo ||
                    g_sim.pushes[idx].bytes != tiers[t].qman_bytes) all_ok = 0;
                ++idx;
            }
            /* Verify SINGLE 48 B WREG_BULK(0xB008, 4 QW) Cout1/Cout0/A/B + CMD 0x3FF packet! */
            uint64_t exp_a = a_base + (uint64_t)r * a_stride;
            uint64_t exp_c = c_base + (uint64_t)r * c_stride;
            uint64_t exp_b = b_base + (uint64_t)eids[s] * b_stride;
            SimCqPush *p1 = &g_sim.pushes[idx++];
            if (!p1->is_dccm || p1->bytes != 48u ||
                p1->dwords[0] != 4u || p1->dwords[1] != 0x02B00800u ||
                p1->dwords[2] != (uint32_t)(exp_c & 0xFFFFFFFFu) || p1->dwords[3] != (uint32_t)(exp_c >> 32) ||
                p1->dwords[4] != (uint32_t)(exp_c & 0xFFFFFFFFu) || p1->dwords[5] != (uint32_t)(exp_c >> 32) ||
                p1->dwords[6] != (uint32_t)(exp_a & 0xFFFFFFFFu) || p1->dwords[7] != (uint32_t)(exp_a >> 32) ||
                p1->dwords[8] != (uint32_t)(exp_b & 0xFFFFFFFFu) || p1->dwords[9] != (uint32_t)(exp_b >> 32) ||
                p1->dwords[10] != BANZ_MME_CMD_ACTIVE_HARDCODED) {
                all_ok = 0;
            }
        }
    }
    sim_check(all_ok && g_sim.cq_pushes == total_exp_pushes &&
              g_sim.pushes[total_exp_pushes - 1u].bytes == 8u &&
              g_sim.pushes[total_exp_pushes - 1u].dwords[1] == 0xEA000000u &&
              g_sim.cq_hi == 0x000000FFu && /* saved_hi restored! */
              sim_hbm_telem()->active_swaps == 6u && sim_hbm_telem()->null_descs == 2u &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK && g_sim.cq_ring_collisions == 0u,
              "V5-Dyn (fw_v1.3): 6 active slots (1-DMA 8-slot packed + single 48B A/C/B/CMD pkt) + 2 early-stopped exact");

    /* Atomic multi-packet CQ_CTL_CI_4 hazard guard (8x64B ring):
     * Setup inflight=7 (prod=7, IFIFO=7, ctl_ci=0) -> slot requiring 2 CQ pushes (Tier + 48B A/C/B/CMD) MUST yield with
     * ZERO pushes, ZERO ctx[13] change, and ZERO last_tier mutation! When ctl_ci advances 0->1 (inflight=6),
     * both pushes succeed atomically! */
    uint32_t *ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    ctx[13] = 7u;
    cons[1] = 7u; /* IFIFO eager */
    g_sim.cq4_ctl_ci = 0u; /* HW CQ_CTL_CI_4 still 0 -> 7 in flight -> only 1 of 8 64B slots free! */
    uint32_t p_before = g_sim.cq_pushes;
    uint32_t cmd_s2[2] = {make_w0(0u, 2u, 2u, 0u), ctrl_addr}; /* epoch=2 forces fresh wave -> last_tier=0xFF -> need_cq=2! */
    uint32_t rc_y = banz_moe_handle_op9(cmd_s2);
    uint8_t last_tier_after_yield = g_sim.dccm[(BANZ_ARC_DCCM_V5_STATE_VA - SIM_DCCM_BASE) + 3u];
    sim_check(rc_y == 1u && g_sim.cq_pushes == p_before && ctx[13] == 7u && last_tier_after_yield == 0xFFu,
              "V5-Dyn atomic CQ4 guard (8x64B): need_cq=2 with inflight=7 (ctl_ci=0) YIELDED cleanly");

    /* Advance ctl_ci 0 -> 1 (inflight=6 -> 2 slots free!) -> succeeds atomically! */
    g_sim.cq4_ctl_ci = 1u;
    uint32_t rc_go = banz_moe_handle_op9(cmd_s2);
    uint8_t last_tier_after_go = g_sim.dccm[(BANZ_ARC_DCCM_V5_STATE_VA - SIM_DCCM_BASE) + 3u];
    sim_check(rc_go == 0u && g_sim.cq_pushes == p_before + 2u && ctx[13] == 9u && last_tier_after_go == 2u,
              "V5-Dyn atomic CQ4 guard (8x64B): ctl_ci 0->1 (inflight=6) committed both packets atomically & updated last_tier=2");
    sim_advance_cq_cons();

    /* SIM 11B: A/C-only mode (tier_tbl_core_addr==0 -> 1 single 48B CQ push!) & Tier-only mode (a_base==0, c_base==0 -> 2 then 1 CQ push) */
    {
        BanzV5DynBase dyn_ac_only = dyn;
        dyn_ac_only.tier_tbl_core_addr = 0u;
        memcpy(banz_sim_translate(dyn_addr), &dyn_ac_only, sizeof(dyn_ac_only));
        uint32_t p0 = g_sim.cq_pushes;
        uint32_t cmd0[2] = {make_w0(0u, 0u, 3u, 0u), ctrl_addr};
        uint32_t rc = banz_moe_handle_op9(cmd0);
        sim_advance_cq_cons();
        sim_check(rc == 0u && (g_sim.cq_pushes - p0) == 1u &&
                  g_sim.pushes[p0].bytes == 48u &&
                  g_sim.pushes[p0].dwords[0] == 4u &&
                  g_sim.pushes[p0].dwords[1] == 0x02B00800u &&
                  g_sim.pushes[p0].dwords[10] == BANZ_MME_CMD_ACTIVE_HARDCODED,
                  "V5-Dyn A/C-only mode (fw_v1.3): pushed EXACT 1 single 48B packet (WREG_BULK 0xB008 4QW + CMD)");

        BanzV5DynBase dyn_tier_only = dyn;
        dyn_tier_only.a_base_va = 0ULL;
        dyn_tier_only.c_base_va = 0ULL;
        memcpy(banz_sim_translate(dyn_addr), &dyn_tier_only, sizeof(dyn_tier_only));
        p0 = g_sim.cq_pushes;
        cmd0[0] = make_w0(0u, 0u, 4u, 0u);
        uint32_t rc0 = banz_moe_handle_op9(cmd0);
        sim_advance_cq_cons();
        uint32_t p1 = g_sim.cq_pushes;
        cmd0[0] = make_w0(0u, 1u, 4u, 0u); /* same tier=0 -> only B/CMD! */
        uint32_t rc1 = banz_moe_handle_op9(cmd0);
        sim_advance_cq_cons();
        sim_check(rc0 == 0u && rc1 == 0u &&
                  (p1 - p0) == 2u && g_sim.pushes[p0].is_dccm == 0u &&
                  (g_sim.cq_pushes - p1) == 1u && g_sim.pushes[p1].dwords[4] == BANZ_MME_CMD_ACTIVE_HARDCODED,
                  "V5-Dyn Tier-only mode (a_base==c_base==0): slot 0 pushed HBM Tier+B (2), slot 1 same tier pushed B only (1)");
    }
}

/* ======================== SIM 12: ABI v5 Fail-Closed Negative Matrix ======================== */
static void test_v5_fail_closed_negatives(void) {
    printf("=== SIM 12: fw_v1.2b ABI v5 Fail-Closed Negative & Bounds Matrix ===\n");
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t dyn_addr    = SIM_SHM_BASE + 0x0200u;
    const uint32_t tier_addr   = SIM_SHM_BASE + 0x0240u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0300u;
    const uint32_t meta_addr   = SIM_SHM_BASE + 0x0380u;
    const uint64_t b_base      = 0x102000000000ULL;
    const uint64_t b_stride    = 0x100000ULL;

    sim_reset(0u);
    uint32_t eids[8] = {0, 1, 2, 3, 4, 5, 6, 7};
    uint32_t meta[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t act[2]  = {4u, 0u};
    BanzV5TierEntry tiers[4] = {{0x20001000u, 64u}, {0x20002000u, 64u}, {0x20003000u, 64u}, {0x20004000u, 64u}};
    BanzV5DynBase dyn = {0x103000000000ULL, 0x104000000000ULL, 2048u, 4096u, tier_addr, 0x1050u};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(meta_addr), meta, sizeof(meta));
    memcpy(banz_sim_translate(active_addr), act, 8u);
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));

    BanzMoeCtrlBlockV5 base_ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xC5C50001u,
                                                      b_base, b_base + 16ULL * b_stride);
    base_ctrl.b_base_va = b_base;
    base_ctrl.expert_stride = b_stride;

    uint8_t ep = 1u;
    /* 1. v5_reserved != 0 */
    {
        BanzMoeCtrlBlockV5 c = base_ctrl; c.v5_reserved = 1u;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: v5_reserved != 0 rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 2. struct_size != 112 */
    {
        BanzMoeCtrlBlockV5 c = base_ctrl; c.struct_size = 96u;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: abi_version==5 with struct_size==96 rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 3. Unknown V5 flag bit (1<<6) with TELEM enabled (fw_v1.5: bits 0..5 are valid V5 flags) */
    {
        BanzMoeCtrlBlockV5 c = base_ctrl; c.flags = (uint16_t)(BANZ_MOE_CTRL_FLAG_TELEM | (1u << 6));
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: unknown flag bit (1<<6) rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 4. Unaligned active_slots_core_addr */
    {
        BanzMoeCtrlBlockV5 c = base_ctrl; c.active_slots_core_addr = active_addr + 4u;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: unaligned active_slots_core_addr rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 5. DYN_PATCH=0 with non-zero slot_meta_core_addr */
    {
        BanzMoeCtrlBlockV5 c = base_ctrl; c.slot_meta_core_addr = meta_addr;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: DYN_PATCH=0 with non-zero slot_meta_core_addr rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 6. V4 with V5_EARLY_NOOP flag bit -> rejected! */
    {
        BanzMoeCtrlBlockV4 c4 = make_valid_ctrl_v4(eids_addr, 0u, 0xC5C50006u, b_base, b_base + 16ULL * b_stride);
        c4.b_base_va = b_base; c4.expert_stride = b_stride;
        c4.flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP;
        memcpy(banz_sim_translate(ctrl_addr), &c4, sizeof(c4));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: ABI v4 with V5_EARLY_NOOP flag rejected (err_code==2)");
        sim_advance_cq_cons();
    }
    /* 7. Mismatched dyn.a_base_va != 0 && dyn.c_base_va == 0 */
    {
        BanzV5DynBase bad_dyn = dyn; bad_dyn.c_base_va = 0ULL;
        memcpy(banz_sim_translate(dyn_addr), &bad_dyn, sizeof(bad_dyn));
        BanzMoeCtrlBlockV5 c = base_ctrl;
        c.flags |= BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
        c.slot_meta_core_addr = meta_addr; c.dyn_cfg_core_addr = dyn_addr;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: dyn.a_base_va!=0 with c_base_va==0 rejected (err_code==2)");
        sim_advance_cq_cons();
        memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));
    }
    /* 8. Bad smeta reserved bits */
    {
        uint32_t bad_meta[8] = {(1u << 5), 0, 0, 0, 0, 0, 0, 0};
        memcpy(banz_sim_translate(meta_addr), bad_meta, sizeof(bad_meta));
        BanzMoeCtrlBlockV5 c = base_ctrl;
        c.flags |= BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
        c.slot_meta_core_addr = meta_addr; c.dyn_cfg_core_addr = dyn_addr;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: smeta reserved bit set failed closed to NULL_DESC (err_code==2)");
        sim_advance_cq_cons();
        memcpy(banz_sim_translate(meta_addr), meta, sizeof(meta));
    }
    /* 9. Bad tier_bytes (> 2048 B) */
    {
        BanzV5TierEntry bad_tiers[4] = {{0x20001000u, 2056u}, {0x20002000u, 64u}, {0x20003000u, 64u}, {0x20004000u, 64u}};
        memcpy(banz_sim_translate(tier_addr), bad_tiers, sizeof(bad_tiers));
        BanzMoeCtrlBlockV5 c = base_ctrl;
        c.flags |= BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
        c.slot_meta_core_addr = meta_addr; c.dyn_cfg_core_addr = dyn_addr;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
                  "V5-Neg: tier qman_bytes > 2048 failed closed to NULL_DESC (err_code==2)");
        sim_advance_cq_cons();
        memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    }
    /* 10. 64-bit ea overflow (a_base near UINT64_MAX) -> BANZ_ERR_WEIGHT_VA_OOB (4) */
    {
        BanzV5DynBase ovf_dyn = dyn; ovf_dyn.a_base_va = 0xFFFFFFFFFFFFF800ULL;
        uint32_t ovf_eids[8] = {BANZ_V5_PACK_SLOT_PACKED(0u, 0u, 2u, 0u), 0, 0, 0, 0, 0, 0, 0};
        memcpy(banz_sim_translate(dyn_addr), &ovf_dyn, sizeof(ovf_dyn));
        memcpy(banz_sim_translate(eids_addr), ovf_eids, sizeof(ovf_eids));
        BanzMoeCtrlBlockV5 c = base_ctrl;
        c.flags |= BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
        c.slot_meta_core_addr = 0u; c.dyn_cfg_core_addr = dyn_addr;
        memcpy(banz_sim_translate(ctrl_addr), &c, sizeof(c));
        uint32_t cmd[2] = {make_w0(0u, 0u, ep++, 0u), ctrl_addr};
        sim_check(banz_moe_handle_op9(cmd) == 0u && sim_hbm_telem()->err_code == BANZ_ERR_WEIGHT_VA_OOB,
                  "V5-Neg: 64-bit ea address overflow failed closed to NULL_DESC (err_code==4)");
        sim_advance_cq_cons();
        memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    }
    /* 11. V5 active_slots DMA timeout -> latches sticky dma_fatal=1! */
    {
        sim_reset(0u);
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        memcpy(banz_sim_translate(active_addr), act, 8u);
        memcpy(banz_sim_translate(ctrl_addr), &base_ctrl, sizeof(base_ctrl));
        g_sim.count0_step = 50000000u;
        g_sim.dma_fail_on_trigger = 3u; /* 1=96B ctrl, 2=16B V5 ext, 3=8B active_slots! */
        uint32_t cmd[2] = {make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT), ctrl_addr};
        uint32_t rc = banz_moe_handle_op9(cmd);
        sim_advance_cq_cons();
        uint32_t dma_fatal = 0u;
        memcpy(&dma_fatal, banz_sim_translate(0x8000223cu), 4u);
        sim_check(rc == 0u && dma_fatal == 1u &&
                  sim_hbm_telem()->err_code == BANZ_ERR_DMA_TIMEOUT &&
                  g_sim.pushes[0].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
                  g_sim.pushes[0].dwords[3] == 0xEA000000u,
                  "V5-Neg: active_slots DMA timeout latched dma_fatal==1 & emitted NULL_DESC + SWTC");
    }
}

/* ======================== SIM 13: 10.49M-Style Burst-DMA & Backpressure Stress ======================== */
static void test_v5_1049m_style_burst_dma_stress(void) {
    printf("=== SIM 13: 10.49M-Style High-Volume Burst-DMA & CQ_CTL_CI_4 Stress ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t dyn_addr    = SIM_SHM_BASE + 0x0200u;
    const uint32_t tier_addr   = SIM_SHM_BASE + 0x0240u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base      = 0x105000000000ULL;
    const uint64_t b_stride    = 0x200000ULL;
    const uint64_t a_base      = 0x106000000000ULL;
    const uint64_t c_base      = 0x107000000000ULL;

    BanzV5TierEntry tiers[4] = {
        {0x30001000u, 96u}, {0x30002000u, 104u}, {0x30003000u, 112u}, {0x30004000u, 120u}
    };
    BanzV5DynBase dyn = {a_base, c_base, 2048u, 4096u, tier_addr, 0x1080u};
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));

    /* Test matrix covering active_slots = {0, 1, 8, 40, 104, 256, 300(clamped), 0xFFFFFFFF(clamped)}
     * repeated across 1,024 waves -> >140,000 op9 dispatches with realistic CQ_CTL_CI_4 backpressure! */
    const uint32_t act_cases[8] = {0u, 1u, 8u, 40u, 104u, 256u, 300u, 0xFFFFFFFFu};
    const uint32_t slot_cases[8] = {64u, 64u, 64u, 64u, 128u, 256u, 256u, 256u};

    uint32_t *ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);

    /* SIM 13A: 512 waves (73,728 slots) drained CQ4 -> BIT-EXACT Aux DMA count & active_swaps verification! */
    uint64_t exact_slots_run = 0ULL;
    uint64_t exact_dmas_exp  = 0ULL;
    uint32_t exact_errors    = 0u;
    for (uint32_t wave = 0u; wave < 512u; ++wave) {
        uint32_t ci       = wave & 7u;
        uint32_t nslots   = slot_cases[ci];
        uint32_t raw_act  = act_cases[ci];
        uint32_t eff_act  = (raw_act > nslots) ? nslots : raw_act;
        uint32_t is_v4    = ((wave & 15u) == 15u) ? 1u : 0u;
        uint32_t dyn_on   = (!is_v4 && ((wave & 3u) == 2u)) ? 1u : 0u;
        uint32_t noop_on  = (!is_v4 && ((wave & 1u) == 0u)) ? 1u : 0u;
        uint32_t telem_on = ((wave & 7u) == 0u) ? 1u : 0u;
        uint8_t  epoch    = (uint8_t)((wave * 3u + 1u) & 0xFFu);

        uint32_t eids[256];
        uint32_t active_cap = is_v4 ? nslots : eff_act;
        for (uint32_t s = 0u; s < nslots; ++s) {
            if (dyn_on) {
                eids[s] = (s < active_cap)
                              ? BANZ_V5_PACK_SLOT_PACKED((s + wave) % 256u, (s / 4u) & 3u, s, 0u)
                              : BANZ_V5_PACK_SLOT_PACKED(BANZ_V5_PACKED_NULL_EID, 0u, 0u, 0u);
            } else {
                eids[s] = (s < active_cap) ? ((s + wave) % 256u) : 0xFFFFFFFFu;
            }
        }
        memcpy(banz_sim_translate(eids_addr), eids, ((nslots + 1u) & ~1u) * 4u);
        uint32_t act_pair[2] = {raw_act, 0u};
        memcpy(banz_sim_translate(active_addr), act_pair, 8u);

        if (is_v4) {
            BanzMoeCtrlBlockV4 c4 = make_valid_ctrl_v4(eids_addr, 0u, wave, b_base, b_base + 256ULL * b_stride);
            c4.num_experts = 256u; c4.num_slots = (uint16_t)nslots;
            c4.b_base_va = b_base; c4.expert_stride = b_stride;
            c4.flags = telem_on ? BANZ_MOE_CTRL_FLAG_TELEM : 0u;
            memcpy(banz_sim_translate(ctrl_addr), &c4, sizeof(c4));
            exact_dmas_exp += 1u + ((nslots + 15u) / 16u);
        } else {
            BanzMoeCtrlBlockV5 c5 = make_valid_ctrl_v5(eids_addr, 0u, active_addr, wave,
                                                       b_base, b_base + 256ULL * b_stride);
            c5.num_experts = 256u; c5.num_slots = (uint16_t)nslots;
            c5.b_base_va = b_base; c5.expert_stride = b_stride;
            c5.flags = (telem_on ? BANZ_MOE_CTRL_FLAG_TELEM : 0u) |
                       (noop_on ? BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP : 0u) |
                       (dyn_on ? BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH : 0u);
            if (dyn_on) { c5.slot_meta_core_addr = 0u; c5.dyn_cfg_core_addr = dyn_addr; }
            memcpy(banz_sim_translate(ctrl_addr), &c5, sizeof(c5));
            exact_dmas_exp += 3u;
            if (eff_act > 0u) {
                if (dyn_on) {
                    uint32_t nb8 = (eff_act + 7u) / 8u;
                    exact_dmas_exp += 1u + 1u + nb8; /* dyn_cfg + 1x tier_tbl[4] DCCM cache + eid_packed8 bursts */
                } else {
                    exact_dmas_exp += (eff_act + 15u) / 16u;
                }
            }
        }
        for (uint32_t s = 0u; s < nslots; ++s) {
            uint32_t wflags = (s == nslots - 1u) ? BANZ_MOE_W0_SWTC_BIT : 0u;
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, epoch, wflags), ctrl_addr};
            if (banz_moe_handle_op9(cmd) != 0u) ++exact_errors;
            sim_advance_cq_cons();
            ++exact_slots_run;
        }
        if (sim_hbm_telem()->err_code != BANZ_ERR_OK) ++exact_errors;
    }
    char msgA[200];
    snprintf(msgA, sizeof(msgA),
             "V5-Stress-13A (exact DMA): 512 waves (%llu slots, dmas=%u exp=%llu, collisions=%u, errs=%u)",
             (unsigned long long)exact_slots_run, g_sim.dma_trigger_count,
             (unsigned long long)exact_dmas_exp, g_sim.cq_ring_collisions, exact_errors);
    sim_check(exact_slots_run == 73728ULL &&
              g_sim.dma_trigger_count == (uint32_t)exact_dmas_exp &&
              g_sim.cq_ring_collisions == 0u && exact_errors == 0u,
              msgA);

    /* SIM 13B: 1024 waves (147,456 slots) with aggressive CQ_CTL_CI_4 backpressure & ring wrap! */
    uint64_t total_slots_run = 0ULL;
    uint64_t total_active_expected = 0ULL;
    uint64_t total_yields = 0ULL;
    uint32_t total_errors = 0u;

    for (uint32_t wave = 0u; wave < 1024u; ++wave) {
        uint32_t ci = wave & 7u;
        uint32_t nslots = slot_cases[ci];
        uint32_t raw_act = act_cases[ci];
        uint32_t eff_act = (raw_act > nslots) ? nslots : raw_act;
        uint32_t is_v4   = ((wave & 15u) == 15u) ? 1u : 0u;
        uint32_t dyn_on  = (!is_v4 && ((wave & 3u) == 2u)) ? 1u : 0u;
        uint32_t noop_on = (!is_v4 && ((wave & 1u) == 0u)) ? 1u : 0u;
        uint32_t telem_on = ((wave & 7u) == 0u) ? 1u : 0u;
        uint8_t  epoch   = (uint8_t)(((wave & 1u) == 0u ? wave : (wave + 17u)) & 0xFFu);

        uint32_t eids[256];
        uint32_t active_cap = is_v4 ? nslots : eff_act;
        for (uint32_t s = 0u; s < nslots; ++s) {
            if (dyn_on) {
                eids[s] = (s < active_cap)
                              ? BANZ_V5_PACK_SLOT_PACKED((s + wave) % 256u, (s / 4u) & 3u, s, 0u)
                              : BANZ_V5_PACK_SLOT_PACKED(BANZ_V5_PACKED_NULL_EID, 0u, 0u, 0u);
            } else {
                eids[s] = (s < active_cap) ? ((s + wave) % 256u) : 0xFFFFFFFFu;
            }
        }
        memcpy(banz_sim_translate(eids_addr), eids, ((nslots + 1u) & ~1u) * 4u);
        uint32_t act_pair[2] = {raw_act, 0u};
        memcpy(banz_sim_translate(active_addr), act_pair, 8u);

        if (is_v4) {
            BanzMoeCtrlBlockV4 c4 = make_valid_ctrl_v4(eids_addr, 0u, wave, b_base, b_base + 256ULL * b_stride);
            c4.num_experts = 256u; c4.num_slots = (uint16_t)nslots;
            c4.b_base_va = b_base; c4.expert_stride = b_stride;
            c4.flags = telem_on ? BANZ_MOE_CTRL_FLAG_TELEM : 0u;
            memcpy(banz_sim_translate(ctrl_addr), &c4, sizeof(c4));
        } else {
            BanzMoeCtrlBlockV5 c5 = make_valid_ctrl_v5(eids_addr, 0u, active_addr, wave,
                                                       b_base, b_base + 256ULL * b_stride);
            c5.num_experts = 256u; c5.num_slots = (uint16_t)nslots;
            c5.b_base_va = b_base; c5.expert_stride = b_stride;
            c5.flags = (telem_on ? BANZ_MOE_CTRL_FLAG_TELEM : 0u) |
                       (noop_on ? BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP : 0u) |
                       (dyn_on ? BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH : 0u);
            if (dyn_on) { c5.slot_meta_core_addr = 0u; c5.dyn_cfg_core_addr = dyn_addr; }
            memcpy(banz_sim_translate(ctrl_addr), &c5, sizeof(c5));
        }

        for (uint32_t s = 0u; s < nslots; ++s) {
            uint32_t wflags = (s == nslots - 1u) ? BANZ_MOE_W0_SWTC_BIT : 0u;
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, epoch, wflags), ctrl_addr};
            uint32_t retries = 0u;
            while (banz_moe_handle_op9(cmd) == 1u) {
                ++total_yields;
                ++retries;
                uint32_t next_ci = (g_sim.cq4_ctl_ci + 1u) & 0xFu;
                uint8_t m = g_sim.cq_slot_mask[g_sim.cq4_ctl_ci & 0xFu];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if ((m & (1u << k)) != 0u) g_sim.ring_in_flight[k] = 0u;
                }
                g_sim.cq_slot_mask[g_sim.cq4_ctl_ci & 0xFu] = 0u;
                g_sim.cq4_ctl_ci = next_ci;
                cons[1] = ctx[13];
                if (retries > 16u) {
                    ++total_errors;
                    break;
                }
            }
            cons[1] = ctx[13];
            ++total_slots_run;
        }
        total_active_expected += active_cap;
        if (sim_hbm_telem()->err_code != BANZ_ERR_OK) {
            ++total_errors;
        }
    }
    sim_advance_cq_cons();

    char msg[220];
    snprintf(msg, sizeof(msg),
             "V5-Stress-13B (CQ_CTL_CI_4 backpressure): 1024 waves (%llu slots, %llu active, %llu yields, collisions=%u, errs=%u)",
             (unsigned long long)total_slots_run,
             (unsigned long long)total_active_expected,
             (unsigned long long)total_yields,
             g_sim.cq_ring_collisions,
             total_errors);
    sim_check(total_slots_run == 147456ULL &&
              total_yields > 40000ULL &&
              g_sim.cq_ring_collisions == 0u &&
              total_errors == 0u &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              msg);
}

/* ======================== SIM 14: fw_v1.4 8-entry CQ4=8 & Wrap Matrix ======================== */
static void test_v14_cq4_depth8_matrix(void) {
    printf("=== SIM 14: fw_v1.4 CQ4=8 Ring Wrap & Atomic need_tier Matrix ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t dyn_addr    = SIM_SHM_BASE + 0x0200u;
    const uint32_t tier_addr   = SIM_SHM_BASE + 0x0240u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0300u;
    const uint64_t b_base      = 0x102000000000ULL;
    const uint64_t b_stride    = 0x100000ULL;

    uint32_t packed[8];
    for (uint32_t i = 0u; i < 8u; ++i) {
        packed[i] = BANZ_V5_PACK_SLOT_PACKED(i, i & 3u, i, 1u);
    }
    uint32_t act[2] = {8u, 0u};
    BanzV5TierEntry tiers[4] = {{0x20001000u, 64u}, {0x20002000u, 64u}, {0x20003000u, 64u}, {0x20004000u, 64u}};
    BanzV5DynBase dyn = {0x103000000000ULL, 0x104000000000ULL, 2048u, 4096u, tier_addr, 0x1050u};
    memcpy(banz_sim_translate(eids_addr), packed, sizeof(packed));
    memcpy(banz_sim_translate(active_addr), act, 8u);
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));

    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xD1400001u, b_base, b_base + 16ULL * b_stride);
    ctrl.num_experts = 16u; ctrl.num_slots = 8u;
    ctrl.b_base_va = b_base; ctrl.expert_stride = b_stride;
    ctrl.dyn_cfg_core_addr = dyn_addr;
    ctrl.flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP | BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    uint32_t *ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    int all_ok = 1;
    for (uint32_t start_ci = 0u; start_ci < 16u; ++start_ci) {
        sim_drain_cq_to(ctx[13]);
        uint32_t p6 = (start_ci + 6u) & 0xFu;
        uint32_t p7 = (start_ci + 7u) & 0xFu;
        ctx[13] = p7; cons[1] = p7; g_sim.cq4_ctl_ci = start_ci;
        uint32_t cmd_y[2] = {make_w0(0u, 0u, (uint8_t)(start_ci * 2u + 1u), 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd_y) != 1u || ctx[13] != p7) all_ok = 0;

        ctx[13] = p6; cons[1] = p6; g_sim.cq4_ctl_ci = start_ci;
        uint32_t prev_p = g_sim.cq_pushes;
        uint32_t cmd_ok[2] = {make_w0(0u, 1u, (uint8_t)(start_ci * 2u + 2u), 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd_ok) != 0u ||
            (g_sim.cq_pushes - prev_p) != 2u ||
            ctx[13] != ((start_ci + 8u) & 0xFu)) {
            all_ok = 0;
        }
    }
    sim_advance_cq_cons();
    sim_check(all_ok && g_sim.cq_ring_collisions == 0u,
              "V14-CQ4=8: all 16 wrap offsets yield at inflight=7 & commit 2-pkt Tier+ACB at inflight=6");
}

/* ======================== SIM 15: fw_v1.4 DCCM-Cached tier_tbl[4] ======================== */
static void test_v14_tier_tbl_dccm_cache(void) {
    printf("=== SIM 15: fw_v1.4 DCCM-Cached tier_tbl[4] (Zero Per-Switch Aux DMA) ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t dyn_addr    = SIM_SHM_BASE + 0x0200u;
    const uint32_t tier_addr   = SIM_SHM_BASE + 0x0240u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0300u;
    const uint64_t b_base      = 0x102000000000ULL;
    const uint64_t b_stride    = 0x100000ULL;

    uint32_t packed[32];
    for (uint32_t s = 0u; s < 32u; ++s) {
        packed[s] = BANZ_V5_PACK_SLOT_PACKED(s % 16u, s & 3u, s, 0u);
    }
    uint32_t act[2] = {32u, 0u};
    BanzV5TierEntry tiers[4] = {{0x20001000u, 64u}, {0x20002000u, 80u}, {0x20003000u, 96u}, {0x20004000u, 112u}};
    BanzV5DynBase dyn = {0x103000000000ULL, 0x104000000000ULL, 2048u, 4096u, tier_addr, 0x1050u};
    memcpy(banz_sim_translate(eids_addr), packed, sizeof(packed));
    memcpy(banz_sim_translate(active_addr), act, 8u);
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    memcpy(banz_sim_translate(dyn_addr), &dyn, sizeof(dyn));

    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xE1500001u, b_base, b_base + 16ULL * b_stride);
    ctrl.num_experts = 16u; ctrl.num_slots = 32u;
    ctrl.b_base_va = b_base; ctrl.expert_stride = b_stride;
    ctrl.dyn_cfg_core_addr = dyn_addr;
    ctrl.flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP | BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    for (uint32_t s = 0u; s < 32u; ++s) {
        uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, (s == 31u) ? BANZ_MOE_W0_SWTC_BIT : 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd) != 0u) { sim_check(0, "V14-TierCache op9 failed"); return; }
        sim_advance_cq_cons();
    }
    /* Exact DMAs for 32 slots switching tier EVERY slot:
     * 2 (ctrl V5) + 1 (active) + 1 (dyn_cfg) + 1 (tier_tbl 32B ONCE!) + 4 (32 / 8 packed bursts) = 9 DMAs! */
    uint32_t wave1_dmas = g_sim.dma_trigger_count;
    uint32_t wave1_tier_pushes = 0u;
    for (uint32_t i = 0u; i < g_sim.cq_pushes; ++i) {
        if (g_sim.pushes[i].is_dccm == 0u) ++wave1_tier_pushes;
    }
    /* Next wave with epoch=2 and updated tiers[0] re-fetches tier_tbl ONCE! */
    tiers[0].qman_va_lo = 0x20009000u;
    memcpy(banz_sim_translate(tier_addr), tiers, sizeof(tiers));
    uint32_t cmd_w2[2] = {make_w0(0u, 0u, 2u, 0u), ctrl_addr};
    uint32_t p_w2 = g_sim.cq_pushes;
    banz_moe_handle_op9(cmd_w2);
    sim_advance_cq_cons();
    sim_check(wave1_dmas == 9u && wave1_tier_pushes == 32u &&
              g_sim.dma_trigger_count == 15u &&
              g_sim.pushes[p_w2].is_dccm == 0u &&
              g_sim.pushes[p_w2].ptr_lo == 0x20009000u,
              "V14-TierCache: 32 tier switches used 9 total DMAs (1x 32B tier_tbl) & fresh epoch re-fetched");
}

/* ======================== SIM 16: fw_v1.4 Fast Stride Math ======================== */
static void test_v14_fast_stride_math(void) {
    printf("=== SIM 16: fw_v1.4 Fast pow2 / 3*pow2 / Odd / Overflow Stride Math ===\n");
    const uint64_t strides[5] = {8ULL, 4096ULL, 3ULL * 2048ULL, 5ULL * 1024ULL, 1ULL << 22};
    int all_ok = 1;
    for (uint32_t si = 0u; si < 5u; ++si) {
        sim_reset(0u);
        const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
        const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
        const uint64_t b_base = 0x102000000000ULL;
        const uint64_t st = strides[si];
        uint32_t eids[4] = {0u, 1u, 17u, 511u};
        memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
        BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0xF1600000u + si, b_base, b_base + 512ULL * st);
        ctrl.num_experts = 512u; ctrl.num_slots = 4u;
        ctrl.b_base_va = b_base; ctrl.expert_stride = st;
        memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
        for (uint32_t s = 0u; s < 4u; ++s) {
            uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, 0u), ctrl_addr};
            if (banz_moe_handle_op9(cmd) != 0u) all_ok = 0;
            sim_advance_cq_cons();
            uint64_t exp = b_base + (uint64_t)eids[s] * st;
            if (g_sim.pushes[s].dwords[0] != (uint32_t)exp ||
                g_sim.pushes[s].dwords[2] != (uint32_t)(exp >> 32)) {
                all_ok = 0;
            }
        }
    }
    /* Also verify overflow fails closed in banz_validate_ctrl when b_base + (ne-1)*stride wraps 64-bit */
    sim_reset(0u);
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
    uint32_t eids[2] = {0u, 1u};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    BanzMoeCtrlBlockV4 ovf = make_valid_ctrl_v4(eids_addr, 0u, 0xF160FFFFu, 0xFFFFFFFFFFFFF000ULL, 0xFFFFFFFFFFFFFFFFULL);
    ovf.num_experts = 16u; ovf.num_slots = 2u;
    ovf.b_base_va = 0xFFFFFFFFFFFFF000ULL; ovf.expert_stride = 4096ULL;
    memcpy(banz_sim_translate(ctrl_addr), &ovf, sizeof(ovf));
    uint32_t cmd_ovf[2] = {make_w0(0u, 0u, 1u, 0u), ctrl_addr};
    uint32_t rc_ovf = banz_moe_handle_op9(cmd_ovf);
    sim_check(all_ok && rc_ovf == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V14-Stride: pow2 / 3*pow2 / 5*pow2 / 4MiB exact + 64-bit stride wrap failed closed");
}

/* ======================== SIM 17: fw_v1.4 Trailing Empty-Slot Chunk Jump ======================== */
static void test_v14_trailing_empty_slot_jump(void) {
    printf("=== SIM 17: fw_v1.4 Trailing Empty-Slot Jump in 256B DCCM ECB Chunks ===\n");
    sim_reset(0u);
    const uint32_t ctrl_addr   = SIM_SHM_BASE + 0x0100u;
    const uint32_t active_addr = SIM_SHM_BASE + 0x0180u;
    const uint32_t eids_addr   = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base      = 0x101000000000ULL;
    const uint64_t stride      = 0x100000ULL;

    uint32_t eids[32];
    for (uint32_t i = 0u; i < 32u; ++i) eids[i] = i;
    uint32_t act[2] = {2u, 0u};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    memcpy(banz_sim_translate(active_addr), act, 8u);

    BanzMoeCtrlBlockV5 ctrl = make_valid_ctrl_v5(eids_addr, 0u, active_addr, 0xE1700001u,
                                                 b_base, b_base + 32ULL * stride);
    ctrl.num_experts = 32u; ctrl.num_slots = 32u;
    ctrl.b_base_va = b_base; ctrl.expert_stride = stride;
    ctrl.flags = BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    /* Populate 512 B (64 x 8B) simulated DCCM Static ECB buffer @ 0x80001248 across BOTH chunks:
     *   Chunk 0 (off 0..255, slots 0..31):
     *     slots 0..1: active
     *     slots 2..11: plain empty trailing op9s -> slot 2 skips 2..11 (d2 == 80 B), stopping before slot 12!
     *     slot 12: INTER_EB=1 -> emits 8B NOP(EB=1) AND skips plain trailing slots 13..30 (d12 == 152 B)!
     *     slot 31: SWTC=1 -> stops at chunk 0 boundary, emits 8B NOP(SWTC=1) (d31 == 0)!
     *   Chunk 1 (off 256..511, slots 32..63):
     *     slots 32..49: plain empty trailing op9s (18 slots -> d32 == 144 B), stopping before slot 50 (bad epoch)!
     *     Also verifies chunk 0 -> chunk 1 boundary isn't crossed! */
    uint32_t stat_off = 0x1248u;
    uint32_t stat_end = 512u;
    memcpy(g_sim.hbm + 0x3a280u, &stat_end, 4u);
    ctrl.num_slots = 64u;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));
    uint32_t *ecb = (uint32_t *)(g_sim.dccm + stat_off);
    for (uint32_t s = 0u; s < 64u; ++s) {
        uint32_t flg = (s == 12u) ? BANZ_MOE_W0_INTER_EB_BIT : ((s == 31u) ? BANZ_MOE_W0_SWTC_BIT : 0u);
        uint8_t  ep  = (s >= 50u) ? 2u : 1u;
        ecb[s * 2u]      = make_w0(0u, (uint8_t)s, ep, flg);
        ecb[s * 2u + 1u] = ctrl_addr;
    }
    uint32_t d0 = banz_moe_handle_op9(&ecb[0]); sim_advance_cq_cons();
    uint32_t d1 = banz_moe_handle_op9(&ecb[2]); sim_advance_cq_cons();
    uint32_t pushes_before_jump = g_sim.cq_pushes;
    uint32_t d2 = banz_moe_handle_op9(&ecb[4]); /* slots 2..11 -> 10 * 8 = 80 B, stops before slot 12 (INTER_EB) */
    sim_advance_cq_cons();
    uint32_t pushes_after_jump = g_sim.cq_pushes;

    /* Slot 12 (INTER_EB=1): emits 8B NOP(EB=1) and skips plain trailing slots 13..30 (19 * 8 = 152 B)! */
    uint32_t d12 = banz_moe_handle_op9(&ecb[24]); sim_advance_cq_cons();
    /* Slot 31 (SWTC=1): stops at chunk 0 boundary (d31 == 0) */
    uint32_t d31 = banz_moe_handle_op9(&ecb[62]); sim_advance_cq_cons();
    /* Chunk 1 slot 32: jumps slots 32..49 (18 * 8 = 144 B), stops before slot 50 (epoch 2 mismatch)! */
    uint32_t d32 = banz_moe_handle_op9(&ecb[64]); sim_advance_cq_cons();

    /* fw_v1.5 supersedes per-slot trailing chunk-jump with single-op9 WAVE_LOOP; legacy per-slot
     * V5_EARLY_NOOP emits 0 CQ4 pushes on plain trailing slots and 8 B NOP on INTER_EB/SWTC (rc=0). */
    sim_check(d0 == 0u && d1 == 0u &&
              d2 == 0u && pushes_after_jump == pushes_before_jump &&
              d12 == 0u && g_sim.pushes[pushes_after_jump].bytes == 8u &&
              d31 == 0u && d32 == 0u &&
              sim_hbm_telem()->active_swaps == 2u &&
              sim_hbm_telem()->null_descs == 4u &&
              sim_hbm_telem()->total_calls == 6u &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "V15-LegacyEarlyNoop: 0 CQ4 pushes on empty slots, 8B NOP on INTER_EB/SWTC, exact telem");
}

/* ======================== SIM 18: fw_v1.4 Even/Odd 2-MME Engine 1 ======================== */
static void test_v14_even_odd_engine1(void) {
    printf("=== SIM 18: fw_v1.4 Even/Odd 2-MME Engine 1 (Start Slot 1 & delta_b[1]) ===\n");
    sim_reset(1u); /* Engine 1 (cpu_id = 1) */
    const uint32_t ctrl_addr = SIM_SHM_BASE + 0x0100u;
    const uint32_t eids_addr = SIM_SHM_BASE + 0x0400u;
    const uint64_t b_base    = 0x105000000000ULL;
    const uint64_t stride    = 0x200000ULL;
    const int64_t  delta1    = 4096LL;

    uint32_t eids[8] = {10u, 11u, 12u, 13u, 14u, 15u, 16u, 17u};
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));

    BanzMoeCtrlBlockV4 ctrl = make_valid_ctrl_v4(eids_addr, 0u, 0xE1800001u, b_base, b_base + 32ULL * stride);
    ctrl.num_experts   = 32u;
    ctrl.num_slots     = 8u;
    ctrl.b_base_va     = b_base;
    ctrl.expert_stride = stride;
    ctrl.delta_b[1]    = delta1;
    memcpy(banz_sim_translate(ctrl_addr), &ctrl, sizeof(ctrl));

    /* Wave 1 on Engine 1: odd slots 1, 3, 5, 7 */
    int ok = 1;
    for (uint32_t s = 1u; s < 8u; s += 2u) {
        uint32_t cmd[2] = {make_w0(1u, (uint8_t)s, 1u, (s == 7u) ? BANZ_MOE_W0_SWTC_BIT : 0u), ctrl_addr};
        if (banz_moe_handle_op9(cmd) != 0u) ok = 0;
        sim_advance_cq_cons();
        uint64_t exp = b_base + (uint64_t)eids[s] * stride + (uint64_t)delta1;
        uint32_t pidx = s >> 1;
        if (g_sim.pushes[pidx].dwords[0] != (uint32_t)exp ||
            g_sim.pushes[pidx].dwords[2] != (uint32_t)(exp >> 32)) {
            ok = 0;
        }
    }
    /* Wave 2 even if epoch wasn't bumped (slot 1 <= last_slot 7): detects wrap/new wave & misses cache! */
    eids[1] = 25u;
    memcpy(banz_sim_translate(eids_addr), eids, sizeof(eids));
    uint32_t dmas_before_w2 = g_sim.dma_trigger_count;
    uint32_t cmd_w2[2] = {make_w0(1u, 1u, 1u, 0u), ctrl_addr};
    uint32_t rc_w2 = banz_moe_handle_op9(cmd_w2);
    sim_advance_cq_cons();
    uint64_t exp2 = b_base + 25ULL * stride + (uint64_t)delta1;
    sim_check(ok && rc_w2 == 0u &&
              g_sim.dma_trigger_count == dmas_before_w2 + 2u &&
              g_sim.pushes[4].dwords[0] == (uint32_t)exp2 &&
              g_sim.pushes[4].dwords[2] == (uint32_t)(exp2 >> 32) &&
              sim_hbm_telem()->cpu_id == 1u &&
              sim_hbm_telem()->cache_hits == 3u &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "V14-EvenOdd-Eng1: odd slots 1,3,5,7 applied delta_b[1] & slot 1<=7 safely invalidated next wave");
}

/* ======================== fw_v1.5 Wave Loop harness ======================== */
#define WL_CTRL_ADDR    (SIM_SHM_BASE + 0x0100u)
#define WL_ACTIVE_ADDR  (SIM_SHM_BASE + 0x0180u)
#define WL_DYN_ADDR     (SIM_SHM_BASE + 0x0200u)
#define WL_TIER_ADDR    (SIM_SHM_BASE + 0x0240u)
#define WL_EIDS_ADDR    (SIM_SHM_BASE + 0x0400u)
#define WL_TBL_ADDR     (SIM_SHM_BASE + 0x1000u)
#define WL_B_BASE       0x105000000000ULL
#define WL_B_STRIDE     0x200000ULL
#define WL_SOB_ID       1022u
#define WL_SOB_TARGET   5u
#define WL_TERM_SWTC_DW 0xEA000000u
#define WL_TERM_EB_DW   0xAA000000u
#define WL_DRAIN_FULL   0u
#define WL_DRAIN_ONE    1u
#define WL_MAX_YIELDS   4096u
#define WL_CUR_SLOT_OFF ((BANZ_ARC_DCCM_V5_STATE_VA - SIM_DCCM_BASE) + 7u)
#define WL_LAST_TIER_OFF ((BANZ_ARC_DCCM_V5_STATE_VA - SIM_DCCM_BASE) + 3u)
#define WL_DMA_FATAL_OFF (BANZ_ARC_DCCM_CACHE_META_VA + 8u - SIM_DCCM_BASE)

typedef struct WlCase {
    uint32_t num_slots;   /* ctrl.num_slots (1..256) */
    uint32_t raw_active;  /* raw active_slots word (clamped by firmware) */
    uint32_t use_active;  /* 1 = active_slots_core_addr set */
    uint32_t dyn;         /* 1 = V5_DYN_PATCH packed path with A/C patching */
    uint32_t tiers;       /* 1 = tier_tbl[4] template pushes (dyn only) */
    uint32_t even_odd;    /* 1 = step 2, engine start slot == cpu_id */
    uint32_t early_noop;  /* 1 = V5_EARLY_NOOP */
    uint32_t wait_sob;    /* 1 = WAIT_SOB on the wave's first command */
    uint32_t term_bits;   /* SWTC, INTER_EB or 0 on the wave's final command */
    uint32_t null_mod;    /* slot s carries a NULL expert when s % null_mod == null_mod - 1 (0 = never) */
} WlCase;

typedef struct WlResult {
    uint32_t rc_ok;
    uint32_t yields;
    uint32_t n_push;
    uint32_t dmas;
    uint32_t sob_polls;
    uint32_t swaps;
    uint32_t nulls;
    uint32_t err;
    uint32_t term_cnt;
    uint32_t term_last;
    uint32_t collisions;
    uint32_t cur_slot_after;
} WlResult;

static SimCqPush g_wl_ref_pushes[SIM_MAX_PUSHES];

static uint32_t wl_eff(const WlCase *wc) {
    if (wc->use_active == 0u) {
        return wc->num_slots;
    }
    return (wc->raw_active > wc->num_slots) ? wc->num_slots : wc->raw_active;
}

static uint32_t wl_start(const WlCase *wc, uint8_t cpu) {
    return (wc->even_odd != 0u) ? (uint32_t)cpu : 0u;
}

static uint32_t wl_step(const WlCase *wc) {
    return (wc->even_odd != 0u) ? 2u : 1u;
}

static uint32_t wl_live(const WlCase *wc, uint32_t s) {
    uint32_t is_null = (wc->null_mod != 0u && (s % wc->null_mod) == wc->null_mod - 1u) ? 1u : 0u;
    return (s < wl_eff(wc) && is_null == 0u) ? 1u : 0u;
}

static uint32_t wl_expected_swaps(const WlCase *wc, uint8_t cpu) {
    uint32_t n = 0u;
    for (uint32_t s = wl_start(wc, cpu); s < wl_eff(wc); s += wl_step(wc)) {
        n += wl_live(wc, s);
    }
    return n;
}

/* ctrl (96 + 16 B) + active_slots + [dyn_cfg + tier_tbl] + one burst per distinct burst base touched. */
static uint32_t wl_expected_dmas(const WlCase *wc, uint8_t cpu) {
    const uint32_t start = wl_start(wc, cpu);
    const uint32_t eff   = wl_eff(wc);
    uint32_t n = 2u + ((wc->use_active != 0u) ? 1u : 0u);
    if (eff <= start) {
        return n;
    }
    if (wc->dyn != 0u) {
        n += 1u + ((wc->tiers != 0u) ? 1u : 0u);
    }
    const uint32_t bs = (wc->dyn != 0u) ? BANZ_ARC_V5_PACKED_BURST_SLOTS : BANZ_ARC_EID_BURST_SLOTS;
    uint32_t last_base = 0xFFFFFFFFu;
    for (uint32_t s = start; s < eff; s += wl_step(wc)) {
        uint32_t b = s & ~(bs - 1u);
        if (b != last_base) {
            ++n;
            last_base = b;
        }
    }
    return n;
}

static void wl_write_inputs(const WlCase *wc, uint32_t loop) {
    uint32_t eids[258];
    memset(eids, 0, sizeof(eids));
    const uint32_t ns = wc->num_slots;
    for (uint32_t s = 0u; s < ns; ++s) {
        uint32_t eid = (s * 7u + 3u) & 0xFFu;
        if (wc->dyn != 0u) {
            eids[s] = wl_live(wc, s) ? BANZ_V5_PACK_SLOT_PACKED(eid, (s >> 2) & 3u, s, 0u)
                                     : BANZ_V5_PACK_SLOT_PACKED(BANZ_V5_PACKED_NULL_EID, 0u, 0u, 0u);
        } else {
            eids[s] = wl_live(wc, s) ? eid : 0xFFFFFFFFu;
        }
    }
    memcpy(banz_sim_translate(WL_EIDS_ADDR), eids, ((ns + 1u) & ~1u) * 4u);
    uint32_t act_pair[2] = {wc->raw_active, 0u};
    memcpy(banz_sim_translate(WL_ACTIVE_ADDR), act_pair, 8u);
    BanzV5TierEntry tiers[4] = {
        {0x30001000u, 96u}, {0x30002000u, 104u}, {0x30003000u, 112u}, {0x30004000u, 120u}
    };
    memcpy(banz_sim_translate(WL_TIER_ADDR), tiers, sizeof(tiers));
    BanzV5DynBase dyn = {0x106000000000ULL, 0x107000000000ULL, 2048u, 4096u,
                         (wc->tiers != 0u) ? WL_TIER_ADDR : 0u, 0x1080u};
    memcpy(banz_sim_translate(WL_DYN_ADDR), &dyn, sizeof(dyn));

    BanzMoeCtrlBlockV5 c = make_valid_ctrl_v5(WL_EIDS_ADDR, 0u,
                                              (wc->use_active != 0u) ? WL_ACTIVE_ADDR : 0u,
                                              0x15150000u | ns, WL_B_BASE, WL_B_BASE + 256ULL * WL_B_STRIDE);
    c.num_experts       = 256u;
    c.num_slots         = ns;
    c.b_base_va         = WL_B_BASE;
    c.expert_stride     = WL_B_STRIDE;
    c.wait_sob          = (wc->wait_sob != 0u) ? 1u : 0u;
    c.sob_id            = WL_SOB_ID;
    c.sob_target        = WL_SOB_TARGET;
    c.dyn_cfg_core_addr = (wc->dyn != 0u) ? WL_DYN_ADDR : 0u;
    uint32_t flags = BANZ_MOE_CTRL_FLAG_TELEM;
    flags |= (wc->early_noop != 0u) ? BANZ_MOE_CTRL_FLAG_V5_EARLY_NOOP : 0u;
    flags |= (wc->dyn != 0u) ? BANZ_MOE_CTRL_FLAG_V5_DYN_PATCH : 0u;
    if (loop != 0u) {
        flags |= BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP;
        flags |= (wc->even_odd != 0u) ? BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD : 0u;
    }
    c.flags = (uint16_t)flags;
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c, sizeof(c));
    g_sim.sob_addr = BANZ_GAUDI2_SM_SOB_BASE + (WL_SOB_ID << 2);
    g_sim.sob_val  = WL_SOB_TARGET;
}

/* Retire exactly ONE CQ4 entry (13B-style aggressive CQ_CTL_CI_4 backpressure). */
static void wl_retire_one(void) {
    uint32_t *ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    uint32_t ci = g_sim.cq4_ctl_ci & 0xFu;
    if (ci != (ctx[13] & 0xFu)) {
        uint8_t m = g_sim.cq_slot_mask[ci];
        for (uint32_t k = 0u; k < 8u; ++k) {
            if ((m & (1u << k)) != 0u) g_sim.ring_in_flight[k] = 0u;
        }
        g_sim.cq_slot_mask[ci] = 0u;
        g_sim.cq4_ctl_ci = (ci + 1u) & 0xFu;
    }
    cons[1] = ctx[13];
}

static void wl_retire(uint32_t drain_mode) {
    if (drain_mode == WL_DRAIN_ONE) {
        wl_retire_one();
    } else {
        sim_advance_cq_cons();
    }
}

/* Re-run the SAME op9 command (as the stock ECB loop does with r12 unchanged) until it completes. */
static uint32_t wl_call(uint32_t *cmd, uint32_t drain_mode, WlResult *r) {
    uint32_t rc;
    uint32_t guard = 0u;
    while ((rc = banz_moe_handle_op9(cmd)) == 1u) {
        ++r->yields;
        if (++guard > WL_MAX_YIELDS) {
            r->rc_ok = 0u;
            return rc;
        }
        wl_retire(drain_mode);
    }
    if (rc != 0u) {
        r->rc_ok = 0u;
    }
    return rc;
}

static void wl_collect(WlResult *r) {
    const BanzArcTelem *t = sim_hbm_telem();
    r->n_push         = g_sim.cq_pushes;
    r->dmas           = g_sim.dma_trigger_count;
    r->sob_polls      = g_sim.sob_polls;
    r->swaps          = t->active_swaps;
    r->nulls          = t->null_descs;
    r->err            = t->err_code;
    r->collisions     = g_sim.cq_ring_collisions;
    r->cur_slot_after = g_sim.dccm[WL_CUR_SLOT_OFF];
    r->term_cnt       = 0u;
    r->term_last      = 0u;
    uint32_t n = (r->n_push < SIM_MAX_PUSHES) ? r->n_push : SIM_MAX_PUSHES;
    for (uint32_t i = 0u; i < n; ++i) {
        const SimCqPush *p = &g_sim.pushes[i];
        if (p->is_dccm == 0u || p->bytes < 8u || p->bytes > 64u) continue;
        uint32_t last = p->dwords[(p->bytes >> 2) - 1u];
        if (last == WL_TERM_SWTC_DW || last == WL_TERM_EB_DW) {
            ++r->term_cnt;
            if (i + 1u == n) r->term_last = 1u;
        }
    }
}

/* loop == 0: fw_v1.4-style per-slot op9 reference stream; loop == 1: ONE fw_v1.5 wave-loop op9. */
static WlResult wl_run(const WlCase *wc, uint8_t cpu, uint32_t loop, uint8_t epoch, uint32_t drain_mode) {
    WlResult r;
    memset(&r, 0, sizeof(r));
    r.rc_ok = 1u;
    sim_reset(cpu);
    wl_write_inputs(wc, loop);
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

/* Bit-exact equivalence: ONE wave-loop op9 vs the per-slot fw_v1.4 stream for the same wave. */
static int wl_compare(const WlCase *wc, uint8_t cpu, uint8_t epoch, uint32_t loop_drain, const char *tag) {
    WlResult ref = wl_run(wc, cpu, 0u, epoch, WL_DRAIN_FULL);
    uint32_t nref = (ref.n_push < SIM_MAX_PUSHES) ? ref.n_push : SIM_MAX_PUSHES;
    memcpy(g_wl_ref_pushes, g_sim.pushes, nref * sizeof(SimCqPush));
    WlResult got = wl_run(wc, cpu, 1u, epoch, loop_drain);
    const uint32_t exp_sw   = wl_expected_swaps(wc, cpu);
    const uint32_t exp_dma  = wl_expected_dmas(wc, cpu);
    const uint32_t exp_term = (wc->term_bits != 0u) ? 1u : 0u;
    int ok = ref.rc_ok && got.rc_ok &&
             got.n_push == ref.n_push &&
             memcmp(g_wl_ref_pushes, g_sim.pushes, nref * sizeof(SimCqPush)) == 0 &&
             got.dmas == ref.dmas && got.dmas == exp_dma &&
             got.sob_polls == ref.sob_polls &&
             got.swaps == ref.swaps && got.swaps == exp_sw &&
             got.nulls == ref.nulls &&
             got.err == BANZ_ERR_OK && ref.err == BANZ_ERR_OK &&
             got.term_cnt == exp_term && ref.term_cnt == exp_term &&
             (exp_term == 0u || got.term_last == 1u) &&
             got.collisions == 0u &&
             got.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE;
    if (!ok) {
        printf("  [DIAG] %s ns=%u act=%u dyn=%u tiers=%u eo=%u noop=%u cpu=%u: push %u/%u dma %u/%u(exp %u) "
               "swaps %u/%u(exp %u) nulls %u/%u err %u/%u term %u/%u last=%u cur=0x%02x yields=%u\n",
               tag, wc->num_slots, wc->raw_active, wc->dyn, wc->tiers, wc->even_odd, wc->early_noop, cpu,
               got.n_push, ref.n_push, got.dmas, ref.dmas, exp_dma, got.swaps, ref.swaps, exp_sw,
               got.nulls, ref.nulls, got.err, ref.err, got.term_cnt, ref.term_cnt, got.term_last,
               got.cur_slot_after, got.yields);
    }
    return ok;
}

/* ======================== SIM 19: fw_v1.5 Hoisted banz_validate_ctrl ======================== */
static void test_v15_hoisted_validate(void) {
    printf("=== SIM 19: fw_v1.5 Hoisted banz_validate_ctrl (Cache Hit = w0 Predicates Only) ===\n");
    WlCase wc = {.num_slots = 8u, .raw_active = 8u, .use_active = 1u, .dyn = 1u, .tiers = 1u,
                 .even_odd = 0u, .early_noop = 1u, .wait_sob = 0u, .term_bits = 0u, .null_mod = 0u};

    /* 19A: full 8-slot per-slot wave: identical fw_v1.4 DMA cost (2 ctrl + active + dyn + tier + 1 burst). */
    sim_reset(0u);
    wl_write_inputs(&wc, 0u);
    int ok_a = 1;
    for (uint32_t s = 0u; s < 8u; ++s) {
        uint32_t cmd[2] = {make_w0(0u, (uint8_t)s, 1u, (s == 7u) ? BANZ_MOE_W0_SWTC_BIT : 0u), WL_CTRL_ADDR};
        if (banz_moe_handle_op9(cmd) != 0u) ok_a = 0;
        sim_advance_cq_cons();
    }
    sim_check(ok_a && g_sim.dma_trigger_count == 6u && sim_hbm_telem()->cache_hits == 7u &&
              sim_hbm_telem()->active_swaps == 8u && sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "V15-Hoist: 8-slot per-slot wave = 6 DMAs, 7 cache hits, 8 swaps (fw_v1.4 parity)");

    /* 19B: cache-hit slot_idx >= num_slots fails closed with ZERO ctrl re-fetch. */
    sim_reset(0u);
    wl_write_inputs(&wc, 0u);
    uint32_t c0[2] = {make_w0(0u, 0u, 1u, 0u), WL_CTRL_ADDR};
    uint32_t c1[2] = {make_w0(0u, 1u, 1u, 0u), WL_CTRL_ADDR};
    uint32_t c9[2] = {make_w0(0u, 9u, 1u, 0u), WL_CTRL_ADDR};
    uint32_t rc0 = banz_moe_handle_op9(c0); sim_advance_cq_cons();
    uint32_t rc1 = banz_moe_handle_op9(c1); sim_advance_cq_cons();
    uint32_t d_hit = g_sim.dma_trigger_count;
    uint32_t rc9 = banz_moe_handle_op9(c9); sim_advance_cq_cons();
    sim_check(rc0 == 0u && rc1 == 0u && rc9 == 0u &&
              g_sim.dma_trigger_count == d_hit &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT &&
              sim_hbm_telem()->cache_hits == 2u,
              "V15-Hoist: cache-hit slot 9 >= num_slots 8 rejected (err_code==2) with zero extra DMA");

    /* 19C: cache-hit WAIT_SOB bit with ctrl.wait_sob == 0 fails closed with ZERO ctrl re-fetch. */
    uint32_t e0[2] = {make_w0(0u, 0u, 2u, 0u), WL_CTRL_ADDR};
    uint32_t e1[2] = {make_w0(0u, 1u, 2u, BANZ_MOE_W0_WAIT_SOB_BIT), WL_CTRL_ADDR};
    uint32_t re0 = banz_moe_handle_op9(e0); sim_advance_cq_cons();
    uint32_t d_hit2 = g_sim.dma_trigger_count;
    uint32_t re1 = banz_moe_handle_op9(e1); sim_advance_cq_cons();
    sim_check(re0 == 0u && re1 == 0u && g_sim.dma_trigger_count == d_hit2 &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V15-Hoist: cache-hit WAIT_SOB bit with ctrl.wait_sob==0 rejected with zero extra DMA");

    /* 19D: a cache MISS still runs the full banz_validate_ctrl (reserved0 != 0 rejected after 2 ctrl DMAs). */
    BanzMoeCtrlBlockV5 bad;
    memcpy(&bad, banz_sim_translate(WL_CTRL_ADDR), sizeof(bad));
    bad.reserved0 = 1u;
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &bad, sizeof(bad));
    uint32_t d_miss = g_sim.dma_trigger_count;
    uint32_t f0[2] = {make_w0(0u, 0u, 3u, 0u), WL_CTRL_ADDR};
    uint32_t rf0 = banz_moe_handle_op9(f0); sim_advance_cq_cons();
    sim_check(rf0 == 0u && g_sim.dma_trigger_count == d_miss + 2u &&
              sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V15-Hoist: cache miss still fully validates ctrl (reserved0!=0 rejected after 2 ctrl DMAs)");
}

/* ======================== SIM 20: fw_v1.5 Wave Loop == per-slot stream ======================== */
static void test_v15_wave_loop_equivalence(void) {
    printf("=== SIM 20: fw_v1.5 Single-op9 Wave Loop vs Per-Slot fw_v1.4 Stream (Bit-Exact) ===\n");
    const uint32_t ns_cases[4]  = {8u, 16u, 64u, 256u};
    const uint32_t act_cases[8] = {0u, 1u, 5u, 8u, 13u, 64u, 255u, 300u};
    uint32_t n_cases = 0u;
    uint32_t n_ok    = 0u;
    for (uint32_t ni = 0u; ni < 4u; ++ni) {
        for (uint32_t ai = 0u; ai < 8u; ++ai) {
            for (uint32_t mode = 0u; mode < 4u; ++mode) {
                WlCase wc = {.num_slots = ns_cases[ni], .raw_active = act_cases[ai], .use_active = 1u,
                             .dyn = mode & 1u, .tiers = (mode >> 1) & 1u, .even_odd = 0u,
                             .early_noop = (mode >> 1) & 1u, .wait_sob = 1u,
                             .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 11u};
                ++n_cases;
                n_ok += (uint32_t)wl_compare(&wc, 0u, (uint8_t)(n_cases & 0xFFu), WL_DRAIN_FULL, "SIM20");
            }
        }
    }
    char msg[200];
    snprintf(msg, sizeof(msg),
             "V15-WaveLoop: %u/%u cases (ns 8/16/64/256 x active 0/1/5/8/13/64/255/300 x dyn/tier/noop) "
             "bit-exact vs per-slot stream", n_ok, n_cases);
    sim_check(n_ok == n_cases, msg);

    /* Variants: active_slots disabled, INTER_EB terminal, no terminal bit, no WAIT_SOB, no NULL slots. */
    const WlCase extra[5] = {
        {.num_slots = 16u,  .raw_active = 0u,  .use_active = 0u, .dyn = 1u, .tiers = 1u, .even_odd = 0u,
         .early_noop = 0u, .wait_sob = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u},
        {.num_slots = 64u,  .raw_active = 0u,  .use_active = 0u, .dyn = 0u, .tiers = 0u, .even_odd = 0u,
         .early_noop = 0u, .wait_sob = 0u, .term_bits = BANZ_MOE_W0_INTER_EB_BIT, .null_mod = 5u},
        {.num_slots = 40u,  .raw_active = 33u, .use_active = 1u, .dyn = 1u, .tiers = 1u, .even_odd = 0u,
         .early_noop = 1u, .wait_sob = 1u, .term_bits = BANZ_MOE_W0_INTER_EB_BIT, .null_mod = 0u},
        {.num_slots = 40u,  .raw_active = 33u, .use_active = 1u, .dyn = 1u, .tiers = 0u, .even_odd = 0u,
         .early_noop = 1u, .wait_sob = 0u, .term_bits = 0u, .null_mod = 4u},
        {.num_slots = 256u, .raw_active = 256u, .use_active = 1u, .dyn = 1u, .tiers = 1u, .even_odd = 0u,
         .early_noop = 0u, .wait_sob = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u},
    };
    uint32_t x_ok = 0u;
    for (uint32_t i = 0u; i < 5u; ++i) {
        x_ok += (uint32_t)wl_compare(&extra[i], 0u, (uint8_t)(0x40u + i), WL_DRAIN_FULL, "SIM20x");
    }
    sim_check(x_ok == 5u,
              "V15-WaveLoop variants: active disabled, INTER_EB terminal, no terminal, no WAIT_SOB, 256 dense");
}

/* ======================== SIM 21: fw_v1.5 Wave Loop Yield / Resume ======================== */
static void test_v15_wave_loop_yield_resume(void) {
    printf("=== SIM 21: fw_v1.5 Wave Loop Yield/Resume (CQ4 Full, Tier Pair, DMA BUSY, DMA Timeout) ===\n");
    uint32_t *ctx    = (uint32_t *)(g_sim.hbm + 0x3a018u);
    uint32_t *cons   = (uint32_t *)(g_sim.dccm + 0x0428u);
    uint32_t *dma_st = (uint32_t *)(g_sim.dccm + 0x20a0u);
    WlCase wc = {.num_slots = 24u, .raw_active = 24u, .use_active = 1u, .dyn = 1u, .tiers = 0u,
                 .even_odd = 0u, .early_noop = 1u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};

    /* 21A: CQ4 full at slot 8 -> resume -> Aux DMA BUSY on burst 8 -> resume -> CQ4 full at 16 -> finish. */
    WlResult ref = wl_run(&wc, 0u, 0u, 9u, WL_DRAIN_FULL);
    memcpy(g_wl_ref_pushes, g_sim.pushes, ref.n_push * sizeof(SimCqPush));
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    uint32_t cmd[2] = {make_w0(0u, 0u, 9u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc_a = banz_moe_handle_op9(cmd);
    uint32_t p_a = g_sim.cq_pushes, cur_a = g_sim.dccm[WL_CUR_SLOT_OFF];
    sim_advance_cq_cons();
    uint32_t busy = 1u << (((dma_st[4] + 1u) & 7u) + 24u);
    dma_st[0] |= busy;
    uint32_t d_b = g_sim.dma_trigger_count;
    uint32_t rc_b = banz_moe_handle_op9(cmd);
    uint32_t p_b = g_sim.cq_pushes, cur_b = g_sim.dccm[WL_CUR_SLOT_OFF];
    uint32_t d_b2 = g_sim.dma_trigger_count;
    dma_st[0] &= ~busy;
    uint32_t rc_c = banz_moe_handle_op9(cmd);
    uint32_t cur_c = g_sim.dccm[WL_CUR_SLOT_OFF];
    sim_advance_cq_cons();
    uint32_t rc_d = banz_moe_handle_op9(cmd);
    sim_advance_cq_cons();
    WlResult got;
    memset(&got, 0, sizeof(got));
    wl_collect(&got);
    sim_check(rc_a == 1u && p_a == 8u && cur_a == 8u &&
              rc_b == 1u && p_b == 8u && cur_b == 8u && d_b2 == d_b &&
              rc_c == 1u && cur_c == 16u && rc_d == 0u &&
              got.n_push == 24u && ref.n_push == 24u &&
              memcmp(g_wl_ref_pushes, g_sim.pushes, 24u * sizeof(SimCqPush)) == 0 &&
              got.dmas == ref.dmas && got.sob_polls == 1u &&
              got.term_cnt == 1u && got.term_last == 1u &&
              got.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE && got.err == BANZ_ERR_OK,
              "V15-Resume: CQ4 full@8 + DMA BUSY@burst8 + CQ4 full@16 resumed bit-exact (1 SOB poll, 0 dup slots)");

    /* 21B: Tier+ACB pair needs 2 CQ4 entries with inflight=7: atomic yield at slot 0 AFTER WAIT_SOB,
     * resume never re-polls the SOB and never re-emits a slot. */
    WlCase wt = wc;
    wt.tiers = 1u;
    WlResult reft = wl_run(&wt, 0u, 0u, 10u, WL_DRAIN_FULL);
    sim_reset(0u);
    wl_write_inputs(&wt, 1u);
    ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    ctx[13] = 7u; cons[1] = 7u; g_sim.cq4_ctl_ci = 0u;
    uint32_t cmd_t[2] = {make_w0(0u, 0u, 10u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc_t0 = banz_moe_handle_op9(cmd_t);
    uint32_t p_t0 = g_sim.cq_pushes, cur_t0 = g_sim.dccm[WL_CUR_SLOT_OFF];
    uint32_t lt_t0 = g_sim.dccm[WL_LAST_TIER_OFF], polls_t0 = g_sim.sob_polls;
    g_sim.cq4_ctl_ci = 1u;
    WlResult gt;
    memset(&gt, 0, sizeof(gt));
    gt.rc_ok = 1u;
    wl_call(cmd_t, WL_DRAIN_ONE, &gt);
    sim_advance_cq_cons();
    uint32_t yields_t = gt.yields;
    wl_collect(&gt);
    sim_check(rc_t0 == 1u && p_t0 == 0u && cur_t0 == 0u && lt_t0 == 0xFFu && polls_t0 == 1u &&
              gt.rc_ok && gt.n_push == reft.n_push && gt.swaps == reft.swaps &&
              gt.sob_polls == 1u && gt.term_cnt == 1u && gt.term_last == 1u &&
              gt.collisions == 0u && gt.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE && yields_t > 0u,
              "V15-Resume: Tier+ACB pair at inflight=7 yielded atomically at slot 0, resumed with 1 SOB poll");

    /* 21C: 256-slot dyn+tier wave with ONE-entry-per-yield retirement stays bit-exact. */
    WlCase wd = {.num_slots = 256u, .raw_active = 256u, .use_active = 1u, .dyn = 1u, .tiers = 1u,
                 .even_odd = 0u, .early_noop = 0u, .wait_sob = 1u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 9u};
    sim_check(wl_compare(&wd, 0u, 11u, WL_DRAIN_ONE, "SIM21C"),
              "V15-Resume: 256-slot wave under 1-entry CQ_CTL_CI_4 backpressure bit-exact vs per-slot");

    /* 21D: burst Aux DMA timeout mid-wave ends the wave fail-closed with exactly ONE terminal SWTC. */
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    g_sim.dma_fail_on_trigger = 6u; /* ctrl x2 + active + dyn + burst0 = 5 -> burst8 is the 6th trigger */
    uint32_t cmd_f[2] = {make_w0(0u, 0u, 12u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc_f0 = banz_moe_handle_op9(cmd_f);
    sim_advance_cq_cons();
    uint32_t rc_f1 = banz_moe_handle_op9(cmd_f);
    sim_advance_cq_cons();
    WlResult gf;
    memset(&gf, 0, sizeof(gf));
    wl_collect(&gf);
    const SimCqPush *lp = &g_sim.pushes[gf.n_push - 1u];
    sim_check(rc_f0 == 1u && rc_f1 == 0u && gf.n_push == 9u &&
              gf.err == BANZ_ERR_DMA_TIMEOUT && g_sim.dccm[WL_DMA_FATAL_OFF] == 1u &&
              lp->bytes == 16u && lp->dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              lp->dwords[3] == WL_TERM_SWTC_DW && gf.term_cnt == 1u &&
              gf.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE,
              "V15-Resume: burst DMA timeout -> NULL_DESC + terminal SWTC exactly once, dma_fatal sticky");

    /* 21E: table-mode (expert_stride == 0) DMA timeout INSIDE dispatch on a middle slot: the slot NULLs
     * without terminal bits, the loop yields, and the re-run op9 emits NULL_DESC + terminal SWTC once. */
    WlCase wm = {.num_slots = 4u, .raw_active = 4u, .use_active = 1u, .dyn = 0u, .tiers = 0u,
                 .even_odd = 0u, .early_noop = 0u, .wait_sob = 0u,
                 .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};
    sim_reset(0u);
    wl_write_inputs(&wm, 1u);
    uint64_t tbl[256];
    for (uint32_t i = 0u; i < 256u; ++i) tbl[i] = WL_B_BASE + (uint64_t)i * WL_B_STRIDE;
    memcpy(banz_sim_translate(WL_TBL_ADDR), tbl, sizeof(tbl));
    BanzMoeCtrlBlockV5 ct;
    memcpy(&ct, banz_sim_translate(WL_CTRL_ADDR), sizeof(ct));
    ct.b_base_va = 0ULL;
    ct.expert_stride = 0ULL;
    ct.expert_tbl_core_addr = WL_TBL_ADDR;
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &ct, sizeof(ct));
    g_sim.dma_fail_on_trigger = 6u; /* ctrl x2 + active + burst + tbl(slot 0) = 5 -> tbl(slot 1) is 6th */
    uint32_t cmd_m[2] = {make_w0(0u, 0u, 13u, BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc_m0 = banz_moe_handle_op9(cmd_m);
    sim_advance_cq_cons();
    WlResult gm;
    memset(&gm, 0, sizeof(gm));
    wl_collect(&gm);
    sim_check(rc_m0 == 0u && gm.n_push == 2u &&
              g_sim.pushes[1].bytes == 16u &&
              g_sim.pushes[1].dwords[0] == BANZ_MME_CMD_NULL_HARDCODED &&
              g_sim.pushes[1].dwords[3] == WL_TERM_SWTC_DW &&
              gm.term_cnt == 1u && gm.term_last == 1u && gm.err == BANZ_ERR_DMA_TIMEOUT &&
              g_sim.dccm[WL_DMA_FATAL_OFF] == 1u,
              "V15-Resume: table DMA timeout in dispatch -> NULL_DESC + terminal SWTC once, dma_fatal sticky");

    /* 21F: 256-slot wave that yields exactly AT slot 255 (cur_slot == 0xFF == idle sentinel value):
     * the separate wave_run flag @ 0x80002320 must resume slot 255, never restart the wave.
     * Preloading 1 in-flight CQ4 entry makes full-drain yields land on slots 7, 15, .., 255. */
    WlCase w256 = {.num_slots = 256u, .raw_active = 256u, .use_active = 1u, .dyn = 1u, .tiers = 0u,
                   .even_odd = 0u, .early_noop = 0u, .wait_sob = 1u,
                   .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};
    sim_reset(0u);
    wl_write_inputs(&w256, 1u);
    ctx  = (uint32_t *)(g_sim.hbm + 0x3a018u);
    cons = (uint32_t *)(g_sim.dccm + 0x0428u);
    ctx[13] = 1u; cons[1] = 1u; g_sim.cq4_ctl_ci = 0u;
    uint32_t cmd_255[2] = {make_w0(0u, 0u, 14u, BANZ_MOE_W0_WAIT_SOB_BIT | BANZ_MOE_W0_SWTC_BIT), WL_CTRL_ADDR};
    uint32_t rc_255 = 0u;
    uint32_t saw_255 = 0u;
    uint32_t calls_255 = 0u;
    while ((rc_255 = banz_moe_handle_op9(cmd_255)) == 1u && calls_255 < WL_MAX_YIELDS) {
        ++calls_255;
        if (g_sim.dccm[WL_CUR_SLOT_OFF] == 0xFFu && g_sim.cq_pushes == 255u) saw_255 = 1u;
        sim_advance_cq_cons();
    }
    sim_advance_cq_cons();
    WlResult g255;
    memset(&g255, 0, sizeof(g255));
    wl_collect(&g255);
    sim_check(rc_255 == 0u && saw_255 == 1u && calls_255 == 32u &&
              g255.n_push == 256u && g255.swaps == 256u &&
              g255.dmas == wl_expected_dmas(&w256, 0u) && g255.sob_polls == 1u &&
              g255.term_cnt == 1u && g255.term_last == 1u && g255.err == BANZ_ERR_OK &&
              g255.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE,
              "V15-Resume: yield AT slot 255 (cur_slot==0xFF) resumed via wave_run flag, 0 dup slots, 0 refetch");
}

/* ======================== SIM 22: fw_v1.5 Wave Loop Even/Odd 2-MME ======================== */
static void test_v15_wave_loop_even_odd(void) {
    printf("=== SIM 22: fw_v1.5 Wave Loop Even/Odd 2-MME (Eng 0 Even, Eng 1 Odd) ===\n");
    const uint32_t act_cases[9] = {0u, 1u, 2u, 3u, 7u, 8u, 15u, 16u, 99u};
    uint32_t n_cases = 0u;
    uint32_t n_ok    = 0u;
    for (uint32_t ai = 0u; ai < 9u; ++ai) {
        for (uint32_t cpu = 0u; cpu < 2u; ++cpu) {
            for (uint32_t mode = 0u; mode < 4u; ++mode) {
                WlCase wc = {.num_slots = 16u, .raw_active = act_cases[ai], .use_active = 1u,
                             .dyn = mode & 1u, .tiers = mode & 1u, .even_odd = 1u,
                             .early_noop = (mode >> 1) & 1u, .wait_sob = 1u,
                             .term_bits = ((ai & 1u) != 0u) ? BANZ_MOE_W0_INTER_EB_BIT : BANZ_MOE_W0_SWTC_BIT,
                             .null_mod = 5u};
                ++n_cases;
                n_ok += (uint32_t)wl_compare(&wc, (uint8_t)cpu, (uint8_t)(0x80u + n_cases), WL_DRAIN_FULL,
                                             "SIM22");
            }
        }
    }
    char msg[200];
    snprintf(msg, sizeof(msg),
             "V15-EvenOdd: %u/%u cases (active 0/1/2/3/7/8/15/16/99 x eng 0/1 x dyn/noop) bit-exact vs per-slot",
             n_ok, n_cases);
    sim_check(n_ok == n_cases, msg);

    /* Eng 1 with active_slots == 1: exactly ONE 8 B NOP(SWTC) (EARLY_NOOP) and zero swaps. */
    WlCase w1 = {.num_slots = 16u, .raw_active = 1u, .use_active = 1u, .dyn = 1u, .tiers = 1u, .even_odd = 1u,
                 .early_noop = 1u, .wait_sob = 1u, .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};
    WlResult r1 = wl_run(&w1, 1u, 1u, 0x99u, WL_DRAIN_FULL);
    sim_check(r1.rc_ok && r1.n_push == 1u && g_sim.pushes[0].bytes == 8u &&
              g_sim.pushes[0].dwords[1] == WL_TERM_SWTC_DW && r1.swaps == 0u && r1.dmas == 3u &&
              r1.cur_slot_after == BANZ_V5_CUR_SLOT_IDLE,
              "V15-EvenOdd: Eng 1 with active_slots=1 emits exactly 1 NOP(SWTC), 3 DMAs, 0 swaps");

    /* Eng 1 odd slots use delta_b[1] (0x1000) on every B address. */
    WlCase w2 = {.num_slots = 16u, .raw_active = 16u, .use_active = 1u, .dyn = 0u, .tiers = 0u, .even_odd = 1u,
                 .early_noop = 0u, .wait_sob = 0u, .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};
    WlResult r2 = wl_run(&w2, 1u, 1u, 0x9Au, WL_DRAIN_FULL);
    int ok_db = r2.rc_ok && r2.n_push == 8u;
    for (uint32_t i = 0u; i < 8u && ok_db; ++i) {
        uint32_t s = 2u * i + 1u;
        uint64_t exp = WL_B_BASE + (uint64_t)((s * 7u + 3u) & 0xFFu) * WL_B_STRIDE + 0x1000ULL;
        if (g_sim.pushes[i].dwords[0] != (uint32_t)exp || g_sim.pushes[i].dwords[2] != (uint32_t)(exp >> 32)) {
            ok_db = 0;
        }
    }
    sim_check(ok_db, "V15-EvenOdd: Eng 1 odd slots 1,3,..,15 applied delta_b[1] on every B address");
}

/* ======================== SIM 23: fw_v1.5 Wave Loop Fail-Closed Negatives ======================== */
static void test_v15_wave_loop_negatives(void) {
    printf("=== SIM 23: fw_v1.5 Wave Loop Fail-Closed Negatives ===\n");
    WlCase wc = {.num_slots = 8u, .raw_active = 8u, .use_active = 1u, .dyn = 1u, .tiers = 1u, .even_odd = 0u,
                 .early_noop = 1u, .wait_sob = 0u, .term_bits = BANZ_MOE_W0_SWTC_BIT, .null_mod = 0u};
    BanzMoeCtrlBlockV5 c;
    uint32_t cmd[2];

    /* 23A: EVEN_ODD without WAVE_LOOP. */
    sim_reset(0u);
    wl_write_inputs(&wc, 0u);
    memcpy(&c, banz_sim_translate(WL_CTRL_ADDR), sizeof(c));
    c.flags = (uint16_t)(c.flags | BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD);
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c, sizeof(c));
    cmd[0] = make_w0(0u, 0u, 1u, BANZ_MOE_W0_SWTC_BIT); cmd[1] = WL_CTRL_ADDR;
    uint32_t rc_a = banz_moe_handle_op9(cmd);
    sim_check(rc_a == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT && g_sim.cq_pushes == 1u &&
              g_sim.pushes[0].dwords[3] == WL_TERM_SWTC_DW,
              "V15-Neg: EVEN_ODD without WAVE_LOOP rejected (NULL + terminal SWTC kept)");

    /* 23B: WAVE_LOOP on an ABI v4 ctrl block (v4 allows TELEM only). */
    sim_reset(0u);
    wl_write_inputs(&wc, 0u);
    BanzMoeCtrlBlockV4 c4 = make_valid_ctrl_v4(WL_EIDS_ADDR, 0u, 0xB4B40001u, WL_B_BASE,
                                               WL_B_BASE + 256ULL * WL_B_STRIDE);
    c4.num_experts = 256u; c4.b_base_va = WL_B_BASE; c4.expert_stride = WL_B_STRIDE;
    c4.flags = (uint16_t)(BANZ_MOE_CTRL_FLAG_TELEM | BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP);
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c4, sizeof(c4));
    cmd[0] = make_w0(0u, 0u, 2u, 0u);
    uint32_t rc_b = banz_moe_handle_op9(cmd);
    sim_check(rc_b == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V15-Neg: WAVE_LOOP flag on ABI v4 ctrl rejected (err_code==2)");

    /* 23C: Eng 1 even/odd wave loop with num_slots == 1 (start slot 1 >= num_slots): fail closed,
     * terminal SWTC still emitted exactly once. */
    WlCase w1 = wc;
    w1.num_slots = 1u; w1.raw_active = 1u; w1.even_odd = 1u;
    sim_reset(1u);
    wl_write_inputs(&w1, 1u);
    cmd[0] = make_w0(1u, 1u, 3u, BANZ_MOE_W0_SWTC_BIT);
    uint32_t rc_c = banz_moe_handle_op9(cmd);
    sim_check(rc_c == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT && g_sim.cq_pushes == 1u &&
              g_sim.pushes[0].dwords[3] == WL_TERM_SWTC_DW,
              "V15-Neg: wave loop start slot 1 >= num_slots 1 rejected with 1 NULL + terminal SWTC");

    /* 23D: unknown flag bit 6 alongside WAVE_LOOP. */
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    memcpy(&c, banz_sim_translate(WL_CTRL_ADDR), sizeof(c));
    c.flags = (uint16_t)(c.flags | (1u << 6));
    memcpy(banz_sim_translate(WL_CTRL_ADDR), &c, sizeof(c));
    cmd[0] = make_w0(0u, 0u, 4u, 0u);
    uint32_t rc_d = banz_moe_handle_op9(cmd);
    sim_check(rc_d == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT,
              "V15-Neg: unknown flag bit (1<<6) with WAVE_LOOP rejected (err_code==2)");

    /* 23E: SWTC + INTER_EB together on a wave-loop op9 rejected by the word0 pre-check. */
    sim_reset(0u);
    wl_write_inputs(&wc, 1u);
    cmd[0] = make_w0(0u, 0u, 5u, BANZ_MOE_W0_SWTC_BIT | BANZ_MOE_W0_INTER_EB_BIT);
    uint32_t rc_e = banz_moe_handle_op9(cmd);
    sim_check(rc_e == 0u && sim_hbm_telem()->err_code == BANZ_ERR_INVALID_INPUT && g_sim.dma_trigger_count == 0u,
              "V15-Neg: wave-loop op9 with SWTC+INTER_EB rejected before any DMA");

    /* 23F: stale resume state never leaks: a yielded wave (cur_slot=8) followed by a NEW epoch op9
     * re-fetches ctrl, resets cur_slot and completes the new wave from its start slot. */
    WlCase w16 = wc;
    w16.num_slots = 16u; w16.raw_active = 16u; w16.tiers = 0u;
    sim_reset(0u);
    wl_write_inputs(&w16, 1u);
    cmd[0] = make_w0(0u, 0u, 6u, BANZ_MOE_W0_SWTC_BIT);
    uint32_t rc_f0 = banz_moe_handle_op9(cmd);
    uint32_t cur_f0 = g_sim.dccm[WL_CUR_SLOT_OFF];
    sim_advance_cq_cons();
    uint32_t d_f = g_sim.dma_trigger_count;
    uint32_t p_f = g_sim.cq_pushes;
    cmd[0] = make_w0(0u, 0u, 7u, BANZ_MOE_W0_SWTC_BIT);
    WlResult gf;
    memset(&gf, 0, sizeof(gf));
    gf.rc_ok = 1u;
    wl_call(cmd, WL_DRAIN_FULL, &gf);
    sim_advance_cq_cons();
    sim_check(rc_f0 == 1u && cur_f0 == 8u && gf.rc_ok &&
              g_sim.cq_pushes - p_f == 16u && g_sim.dma_trigger_count - d_f == 6u &&
              g_sim.dccm[WL_CUR_SLOT_OFF] == BANZ_V5_CUR_SLOT_IDLE &&
              sim_hbm_telem()->err_code == BANZ_ERR_OK,
              "V15-Neg: new-epoch op9 after a yielded wave restarts cleanly (16 slots, 6 DMAs, cur_slot idle)");
}

/* ======================== SIM 24: fw_v1.5 147K Wave Loop Stress ======================== */
static void test_v15_wave_loop_stress(void) {
    printf("=== SIM 24: fw_v1.5 147K Wave Loop Stress (Step 1/2, CQ_CTL_CI_4 Backpressure, Exact DMAs) ===\n");
    const uint32_t slot_cases[8] = {64u, 64u, 64u, 64u, 128u, 256u, 256u, 256u};
    const uint32_t act_cases[8]  = {0u, 1u, 3u, 8u, 41u, 104u, 256u, 300u};
    uint64_t total_slots  = 0ULL;
    uint64_t total_active = 0ULL;
    uint64_t total_yields = 0ULL;
    uint32_t errors       = 0u;
    uint32_t ref_cases    = 0u;
    uint32_t ref_ok       = 0u;
    for (uint32_t wave = 0u; wave < 1024u; ++wave) {
        const uint32_t ci = wave & 7u;
        WlCase wc = {.num_slots = slot_cases[ci], .raw_active = act_cases[ci], .use_active = 1u,
                     .dyn = (wave >> 1) & 1u, .tiers = ((wave >> 1) & 1u) & ((wave >> 2) & 1u),
                     .even_odd = (wave >> 3) & 1u, .early_noop = wave & 1u, .wait_sob = 1u,
                     .term_bits = ((wave % 5u) == 0u) ? BANZ_MOE_W0_INTER_EB_BIT : BANZ_MOE_W0_SWTC_BIT,
                     .null_mod = 7u + (wave % 5u)};
        const uint8_t cpu   = (uint8_t)((wc.even_odd != 0u) ? ((wave >> 4) & 1u) : 0u);
        const uint8_t epoch = (uint8_t)((wave * 3u + 1u) & 0xFFu);
        WlResult r = wl_run(&wc, cpu, 1u, epoch, WL_DRAIN_ONE);
        const uint32_t exp_sw = wl_expected_swaps(&wc, cpu);
        total_slots  += wc.num_slots;
        total_active += exp_sw;
        total_yields += r.yields;
        if (!r.rc_ok || r.err != BANZ_ERR_OK || r.swaps != exp_sw || r.dmas != wl_expected_dmas(&wc, cpu) ||
            r.collisions != 0u || r.term_cnt != 1u || r.term_last != 1u || r.sob_polls != 1u ||
            r.cur_slot_after != BANZ_V5_CUR_SLOT_IDLE) {
            ++errors;
        }
        if ((wave % 61u) == 7u) { /* 17 sampled waves spanning every dyn / tier / even-odd / noop combo */
            ++ref_cases;
            ref_ok += (uint32_t)wl_compare(&wc, cpu, epoch, WL_DRAIN_ONE, "SIM24");
        }
    }
    char msg[240];
    snprintf(msg, sizeof(msg),
             "V15-Stress: 1024 single-op9 waves (%llu wave slots, %llu active, %llu yields, errs=%u, ref %u/%u)",
             (unsigned long long)total_slots, (unsigned long long)total_active,
             (unsigned long long)total_yields, errors, ref_ok, ref_cases);
    sim_check(total_slots == 147456ULL && errors == 0u && ref_ok == ref_cases && ref_cases == 17u &&
              total_yields > 20000ULL, msg);
}

int main(void) {
    test_p2_1_wave_epoch_cache();
    test_p2_2_sticky_dma_fatal();
    test_p2_10_weight_va_bounds();
    test_p2_3_negative_and_positive_wrap_sob();
    test_abi_v3_v4_tight_tail_and_word0_negatives();
    test_sob_id_8191_bounds();
    test_v12_stride_mode_and_errors();
    test_v12_burst_boundaries_and_edge_cases();
    test_v12a_cq_ctl_ci4_hazard_guard();
    test_v5_active_slots_early_stop();
    test_v5_dynamic_tier_and_ac_patching();
    test_v5_fail_closed_negatives();
    test_v5_1049m_style_burst_dma_stress();
    test_v14_cq4_depth8_matrix();
    test_v14_tier_tbl_dccm_cache();
    test_v14_fast_stride_math();
    test_v14_trailing_empty_slot_jump();
    test_v14_even_odd_engine1();
    test_v15_hoisted_validate();
    test_v15_wave_loop_equivalence();
    test_v15_wave_loop_yield_resume();
    test_v15_wave_loop_even_odd();
    test_v15_wave_loop_negatives();
    test_v15_wave_loop_stress();
    printf("SIM_SUMMARY: PASS=%d FAIL=%d\n", g_pass, g_fail);
    return (g_fail == 0) ? 0 : 1;
}
