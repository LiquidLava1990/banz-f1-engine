/* SPDX-License-Identifier: Apache-2.0
 * Variant 0 Trampoline at ARC VA 0x40006000 (bit-exact to silicon-verified fw_v0).
 */
    .section .text.entry, "ax", @progbits
    .align 4
    .global _banz_arc_entry

_banz_arc_entry:
    st.aw   r1, [sp, -12]
    st      r2, [sp, 4]
    st      r3, [sp, 8]

    mov     r1, 0x80002200
    mov     r2, 0xb4125001
    ld      r3, [r1, 4]
    add     r3, r3, 1
    st      r2, [r1]
    st      r3, [r1, 4]

    mov     r1, 0x4003c000
    st.di   r2, [r1]
    st.di   r3, [r1, 4]

    ldb     r2, [0x4003a005]
    mov     r3, 0x4000480c
    st.di   r2, [r1, 8]
    st.di   r3, [r1, 12]

    ld      r2, [0x4003a278]
    ld      r3, [0x4003a294]
    st.di   r2, [r1, 16]
    st.di   r3, [r1, 20]

    ld      r2, [0x4003a360]
    ld      r3, [0x4003a364]
    st.di   r2, [r1, 24]
    st.di   r3, [r1, 28]

    mov     r1, 0x80002200
    ldb     r2, [0x4003a005]
    mov     r3, 0x4000480c
    st      r2, [r1, 8]
    st      r3, [r1, 12]

    ld      r3, [sp, 8]
    ld      r2, [sp, 4]
    ld.ab   r1, [sp, 12]
    j       0x4000480c
