/* SPDX-License-Identifier: Apache-2.0
 * Variant 1.6 Entry Bridge at ARC VA 0x40006000 (bit-identical bridge to fw_v1.4/v1.5; a wave-loop
 * op9 that yields returns r0 == 1 and is re-executed with r12 unchanged, resuming at cur_slot).
 * Reached from HBM 0x4000588a (Static ECB dispatch, right after cmd_type==1 check).
 * Live regs on entry:
 *   r0 = word0 of Static ECB cmd, r1 = cmd_type (0..15), r15 = ptr to Static ECB cmd in DCCM,
 *   r12 = stat_ecb_off, r14 = 0, r30 = completion mask, r6 = 0x80000001,
 *   r17..r25, gp, fp, sp = main_loop persistent state.
 */
    .section .text.entry, "ax", @progbits
    .align 4
    .global _banz_arc_entry
    .extern banz_moe_handle_op9

_banz_arc_entry:
    /* Fast path: stock ECB_CMD_STATIC_DESC_V2 (cmd_type == 5) */
    cmp     r1, 5
    bne     .Lcheck_op9
    j       0x40005892

.Lcheck_op9:
    cmp     r1, 9
    beq     .Lhandle_op9
    cmp     r1, 8
    bne     .Lunknown_op
    j       0x400058f0

.Lunknown_op:
    j       0x400059f4

.Lhandle_op9:
    /* Preserve all live caller-saved registers across C call (r13..r25, gp, fp, sp are callee-saved). */
    st.aw   r6,  [sp, -20]
    st      r12, [sp, 4]
    st      r30, [sp, 8]
    st      blink, [sp, 12]
    mov     r1, lp_count
    st      r1,  [sp, 16]

    /* Call C handler: uint32_t banz_moe_handle_op9(uint32_t *cmd_ptr) */
    mov     r0, r15
    bl      banz_moe_handle_op9

    /* Restore live caller-saved registers (keep return code in r0). */
    ld      r1,  [sp, 16]
    mov     lp_count, r1
    ld      blink, [sp, 12]
    ld      r30, [sp, 8]
    ld      r12, [sp, 4]
    ld.ab   r6,  [sp, 20]

    /* r0 == 1 -> Static CQ full or DMA busy (leave r12 unchanged, yield via 0x400058e4)
     * r0 == 0 -> done 1 op9 command (advance r12 += 8, r14 = 0, jump to 0x400059f4)
     * r0 >= 8 -> fast trailing empty-slot jump (advance r12 += r0, r14 = 0, jump to 0x400059f4) */
    cmp     r0, 1
    beq     .Lcq_full_yield
    max     r0, r0, 8
    add     r12, r12, r0
    mov     r14, 0
    j       0x400059f4

.Lcq_full_yield:
    j       0x400058e4
