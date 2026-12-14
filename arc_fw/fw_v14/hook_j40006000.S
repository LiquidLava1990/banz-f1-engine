/* SPDX-License-Identifier: Apache-2.0
 * 8-byte hook at HBM 0x4000588a jumping directly to code cave 0x40006000.
 */
    .section .text, "ax", @progbits
    j       0x40006000
