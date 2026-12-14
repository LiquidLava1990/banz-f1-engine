/* SPDX-License-Identifier: Apache-2.0
 * Host-only mock ARC HS38 hardware hooks for CPU unit-testing the exact production
 * `banz_moe_handler_v15.c` C logic (compiled ONLY with `-DBANZ_HOST_SIM`; never used in ARC build).
 */
#ifndef BANZ_HOST_SIM_HOOKS_H
#define BANZ_HOST_SIM_HOOKS_H

#include <stdint.h>

void    *banz_sim_translate(uint32_t arc_addr);
uint32_t banz_sim_ptr_to_arc_va(const void *ptr);
uint32_t banz_sim_ld_di(uint32_t addr);
void     banz_sim_st_di(uint32_t addr, uint32_t val);
uint32_t banz_sim_lr_count0(void);
uint32_t banz_sim_lr_dma_status(void);
void     banz_sim_sr_dma_clear(uint32_t bits);
void     banz_sim_trigger_aux_dma_ch3(uint32_t src_core_addr,
                                      uint32_t dst_dccm_addr,
                                      uint32_t bytes);

#define BANZ_MEM_PTR(type, addr) ((volatile type *)banz_sim_translate((addr)))

static inline uint32_t banz_ptr_to_arc_va(const void *ptr) {
    return banz_sim_ptr_to_arc_va(ptr);
}
static inline uint32_t arc_ld_di(uint32_t addr) { return banz_sim_ld_di(addr); }
static inline void     arc_st_di(uint32_t addr, uint32_t val) { banz_sim_st_di(addr, val); }
static inline uint32_t arc_lr_count0(void) { return banz_sim_lr_count0(); }
static inline uint32_t arc_lr_dma_status(void) { return banz_sim_lr_dma_status(); }
static inline void     arc_sr_dma_clear(uint32_t bits) { banz_sim_sr_dma_clear(bits); }
static inline void     banz_trigger_aux_dma_ch3(uint32_t src_core_addr,
                                                uint32_t dst_dccm_addr,
                                                uint32_t bytes) {
    banz_sim_trigger_aux_dma_ch3(src_core_addr, dst_dccm_addr, bytes);
}

#endif /* BANZ_HOST_SIM_HOOKS_H */
