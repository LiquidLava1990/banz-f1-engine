#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CPU-Only Builder for Gaudi 2 MME Engine ARC Firmware fw_v1.7 "ARC Turbo" (fw_v1.6 F5 + F1 + F4, plus
# T1 cached CQ4 CI, T2 pow2 stride fast path, T3 register-resident CQ4 producer).
# NEVER touches /dev/accel* or /mnt/fastmodels/banz-f1/build!
# BUILD holds a flat copy of arc_fw/fw_v17/*; BUILD/v16ref holds arc_fw/fw_v16/{banz_moe_handler_v16.c,
# banz_arc_abi_v5.h,banz_host_sim_hooks.h} (fw_v1.6 bit-exact reference linked into the simulator).
set -euo pipefail

BUILD="${BANZ_V17_BUILD:-/mnt/data2/Deletable Test/gemini/fw_v17_build}"
STAGE="${BANZ_V17_STAGE:-/mnt/data2/Deletable Test/gemini/fw_v17_stage}"
V16REF="${BANZ_V16_REF_DIR:-$BUILD/v16ref}"
TC="${BANZ_ARC_TC:-/mnt/data2/Deletable Test/gemini/w23_r2/fw_v12b/toolchain/arc-multilib-elf32/bin}"
HOST_CC="${BANZ_HOST_CC:-gcc}"
CC="$TC/arc-elf32-gcc"
LD="$TC/arc-elf32-ld"
OBJCOPY="$TC/arc-elf32-objcopy"
OBJDUMP="$TC/arc-elf32-objdump"
NM="$TC/arc-elf32-nm"
CAVE_MAX=4096

OPT_FLAG="${BANZ_ARC_OPT:--O2 -msize-level=2 -foptimize-sibling-calls -fcrossjumping -fpeephole2}"
CFLAGS="-mcpu=archs -mlittle-endian -mno-ll64 -fno-delayed-branch -fno-branch-count-reg -fno-ipa-cp -fno-ipa-cp-clone -fno-align-functions -fno-align-jumps -fno-align-loops -fno-align-labels ${OPT_FLAG} -ffreestanding -nostdlib -mno-sdata -Wall -Wextra -Wpedantic -Werror"

cd "$BUILD"
for f in "$V16REF/banz_moe_handler_v16.c" "$V16REF/banz_arc_abi_v5.h" "$V16REF/banz_host_sim_hooks.h"; do
    if [ ! -f "$f" ]; then
        echo "[ERROR] missing fw_v1.6 reference file $f: copy arc_fw/fw_v16/$(basename "$f") into $V16REF" >&2
        exit 1
    fi
done

echo "=== 1. Assemble Variant 0 (trampoline.S) ==="
"$CC" $CFLAGS -c trampoline.S -o trampoline.o
"$LD" -EL -T cave_40006000.ld -Map=trampoline.map trampoline.o -o trampoline.elf
"$OBJCOPY" -O binary trampoline.elf trampoline.bin
"$OBJDUMP" -d -M cpu=archs trampoline.elf > trampoline.asm

echo "=== 2. Assemble & Compile Variant 1.7 (banz_moe_entry.S + banz_moe_handler_v17.c) ==="
"$CC" $CFLAGS -c hook_j40006000.S -o hook_j40006000.o
"$OBJCOPY" -O binary hook_j40006000.o hook_j40006000.bin

"$CC" $CFLAGS -c banz_moe_entry.S -o banz_moe_entry.o
"$CC" $CFLAGS -c banz_moe_handler_v17.c -o banz_moe_handler_v17.o
"$LD" -EL -T cave_40006000.ld -Map=banz_moe.map banz_moe_entry.o banz_moe_handler_v17.o -o banz_moe.elf
"$OBJCOPY" -O binary banz_moe.elf banz_moe.bin
"$OBJDUMP" -d -M cpu=archs banz_moe.elf > banz_moe.asm

echo "=== 3. Undefined Symbols, Strict 4 KiB Cave Size & Forbidden Instructions ==="
UNDEF=$("$NM" -u banz_moe.elf || true)
if [ -n "$UNDEF" ]; then
    echo "[ERROR] Undefined symbols in banz_moe.elf:" >&2
    echo "$UNDEF" >&2
    exit 1
fi
MOE_SZ=$(stat -c%s banz_moe.bin)
if [ "$MOE_SZ" -gt "$CAVE_MAX" ]; then
    echo "[ERROR] banz_moe.bin = ${MOE_SZ} B exceeds the ${CAVE_MAX} B code cave" >&2
    exit 1
fi
# fw_v1.7 T2 promise: the pow2 fast path uses ZERO ffs / fls / mac on top of the fw_v1.6 forbidden set.
FORBIDDEN=$(grep -E "\b(ldd|std|std\.aw|ldd\.ab|enter_s|leave_s|lp|lpne|mpy|mpyu|mpyw|mpym|mpymu|mac|macu|ffs|fls|vadd2|vsub2)\b" banz_moe.asm || true)
if [ -n "$FORBIDDEN" ]; then
    echo "[ERROR] Forbidden DSP / enter_s / loop / ffs / fls instructions in banz_moe.asm:" >&2
    echo "$FORBIDDEN" >&2
    exit 1
fi
echo "[PASS] 0 undefined symbols, 0 forbidden ops (banz_moe.bin = ${MOE_SZ} B, slack = $((CAVE_MAX - MOE_SZ)) B)"

echo "=== 4. Build Host Behavioral Simulator (exact production C + fw_v1.6 reference, -DBANZ_HOST_SIM) ==="
HOST_FLAGS="-O2 -std=gnu11 -DBANZ_HOST_SIM -Wall -Wextra -Wpedantic -Werror"
"$HOST_CC" $HOST_FLAGS -I"$V16REF" -Dbanz_moe_handle_op9=banz_moe_handle_op9_v16 \
    -c "$V16REF/banz_moe_handler_v16.c" -o banz_moe_handler_v16_ref.o
"$HOST_CC" $HOST_FLAGS -I. -c banz_moe_handler_v17.c -o banz_moe_handler_v17_host.o
"$HOST_CC" $HOST_FLAGS -I. -c test_fw_v17_sim.c -o test_fw_v17_sim.o
"$HOST_CC" test_fw_v17_sim.o banz_moe_handler_v17_host.o banz_moe_handler_v16_ref.o -o test_fw_v17_sim
./test_fw_v17_sim | tail -n 3

echo "=== 5. Patch Stock Firmware -> fw_v0 & fw_v17 ==="
python3 "$BUILD/patch_fw_v17.py" --build "$BUILD" --stage "$STAGE"

echo "=== 6. Disassembly & Stack Frame Summary ==="
wc -l banz_moe.asm
echo "--- Stack adjustments ---"
grep -E "sub\s+sp,|add\s+sp,|st\.aw.*sp,|ld\.ab.*sp,|push_s|pop_s" banz_moe.asm || true
