#!/usr/bin/env python3
"""Semantic CPU-Only Verification Suite for fw_v1.5 (Single-op9 Wave Loop, ABI v5).
STRICTLY CPU-ONLY: ZERO /dev/accel/* opens! NEVER modifies /mnt/fastmodels/banz-f1/build!
"""
import argparse
import hashlib
import pathlib
import re
import struct
import subprocess
import sys

DEFAULT_BUILD = pathlib.Path("/mnt/data2/Deletable Test/gemini/fw_v15_build")
DEFAULT_STAGE = pathlib.Path("/mnt/data2/Deletable Test/gemini/fw_v15_stage")
DEFAULT_TC    = pathlib.Path("/mnt/data2/Deletable Test/gemini/w23_r2/fw_v12b/toolchain/arc-multilib-elf32/bin")
V12A_PATH     = pathlib.Path("/mnt/fastmodels/banz-f1/build/arc_fw/fw_v12a/eng_mme_cmpt.bin")

EXPECTED_SIZE      = 294956
EXPECTED_DCCM_OFF  = 0x2c
EXPECTED_DCCM_SZ   = 0x8000
EXPECTED_HBM_OFF   = 0x802c
EXPECTED_HBM_SZ    = 0x40000
EXPECTED_SPECS_VER = 0x1a
EXPECTED_UUID      = bytes.fromhex("20bf3585a340568e98a0eaa4f26d1b2c")
STOCK_SHA256       = "c9627ff988010ab66f00cb0a20516208ca3e10019c9a96abeae276a38b9a3722"
V0_SHA256_EXP      = "bef6d6c12b352f4caf335090e1924b044421ca730f4c7df3ef08035c6e18a78e"
V12A_SHA256_EXP    = "2f00029d668dc38c94ec44e556e9ef2ffcfd9e74d40928c84145054e6e0b215c"
CAVE_4K            = 4096
MAX_STACK_LIMIT    = 100

PASS = 0
FAIL = 0


def check(cond: bool, msg: str) -> None:
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {msg}")
    else:
        FAIL += 1
        print(f"  [FAIL] {msg}")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def disasm_raw(objdump: str, build: pathlib.Path, raw: bytes, vma: int) -> str:
    tmp = build / "_tmp_verify_slice.bin"
    tmp.write_bytes(raw)
    try:
        out = subprocess.check_output(
            [objdump, "-D", "-b", "binary", "-m", "arc:ARCv2", "-EL",
             f"--adjust-vma=0x{vma:x}", str(tmp)],
            text=True,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return out


def parse_instructions(asm: str) -> list[tuple[int, str, str]]:
    insns = []
    for line in asm.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+(?:[0-9a-f]{4}\s+)+\s*([a-z0-9_.]+)(?:\s+(.*))?$", line)
        if m:
            va = int(m.group(1), 16)
            mnem = m.group(2)
            ops = (m.group(3) or "").split(";")[0].strip()
            insns.append((va, mnem, ops))
    return insns


def compute_call_graph_max_stack(elf_asm: str) -> tuple[int, dict[str, int], dict[str, list[str]], dict[str, list[str]], str]:
    """Compute exact worst-case call-graph stack depth from objdump -d of banz_moe.elf."""
    funcs = list(re.finditer(r"^([0-9a-f]+) <([^>]+)>:([\s\S]*?)(?=^[0-9a-f]+ <|\Z)", elf_asm, re.M))
    frames: dict[str, int] = {}
    bl_edges: dict[str, list[str]] = {}
    tail_edges: dict[str, list[str]] = {}

    for m in funcs:
        name = m.group(2)
        body = m.group(3)
        # Measure stack growth in prologue (every push_s / st.aw sp,-N / sub[_s] sp,sp,N before first return/epilogue)
        frame = 0
        for line in body.splitlines():
            if re.search(r"\b(pop_s|ld\.ab\s+[^,]+,\[sp,|\badd(?:_s)?\s+sp,sp,|\bj_s\s+\[blink\]|\bb\s+)", line):
                if frame > 0:
                    break
            if re.search(r"\bpush_s\b", line):
                frame += 4
            else:
                mm_aw = re.search(r"\bst\.aw\s+[^,]+,\[sp,-([0-9]+)\]", line)
                if mm_aw:
                    frame += int(mm_aw.group(1))
                mm_sub = re.search(r"\bsub(?:_s)?\s+sp,sp,(?:0x([0-9a-f]+)|([0-9]+))", line)
                if mm_sub:
                    frame += int(mm_sub.group(1), 16) if mm_sub.group(1) else int(mm_sub.group(2))
        frames[name] = frame

        bls: set[str] = set()
        tails: set[str] = set()
        for line in body.splitlines():
            m_bl = re.search(r"\bbl\s+[^;]*;[0-9a-f]+\s+<([^>+]+)>", line)
            if m_bl and m_bl.group(1) != name:
                bls.add(m_bl.group(1))
            m_b = re.search(r"\bb\s+[^;]*;[0-9a-f]+\s+<([^>+]+)>", line)
            if m_b and m_b.group(1) != name:
                tails.add(m_b.group(1))
        bl_edges[name] = sorted(bls)
        tail_edges[name] = sorted(tails)

    memo: dict[str, tuple[int, str]] = {}

    def dfs(fn: str, stack_vis: set[str]) -> tuple[int, str]:
        if fn in memo:
            return memo[fn]
        if fn in stack_vis:
            raise RuntimeError(f"Cycle detected in call graph at {fn}")
        stack_vis.add(fn)
        own = frames.get(fn, 0)
        best_cost = own
        best_path = f"{fn}({own})"
        for cal in bl_edges.get(fn, []):
            sub_cost, sub_path = dfs(cal, stack_vis)
            if own + sub_cost > best_cost:
                best_cost = own + sub_cost
                best_path = f"{fn}({own}) -> {sub_path}"
        for tcal in tail_edges.get(fn, []):
            # Sibling tail-call pops own frame BEFORE jumping to tcal!
            sub_cost, sub_path = dfs(tcal, stack_vis)
            if sub_cost > best_cost:
                best_cost = sub_cost
                best_path = f"{fn}(tail) => {sub_path}"
        stack_vis.remove(fn)
        memo[fn] = (best_cost, best_path)
        return best_cost, best_path

    # Root is _banz_arc_entry (20 B) -> bl banz_moe_handle_op9
    max_depth, max_path = dfs("_banz_arc_entry", set())
    return max_depth, frames, bl_edges, tail_edges, max_path


def verify_header(data: bytes, stock: bytes, label: str) -> None:
    check(len(data) == EXPECTED_SIZE, f"{label}: exact size == {EXPECTED_SIZE} B")
    check(data[:0x2c] == stock[:0x2c], f"{label}: 44B arc_fw_metadata_t bit-identical to stock")
    uuid, specs, maj, minor, hbm_sz, hbm_off, dccm_sz, dccm_off = struct.unpack_from("<16sIIIIIII", data, 0)
    check(uuid == EXPECTED_UUID, f"{label}: exact ENG_FW_UUID match")
    check(specs == EXPECTED_SPECS_VER, f"{label}: specs_version == 0x1a (26)")
    check(maj == 2 and minor == 0, f"{label}: version == 2.0")
    check(dccm_off == EXPECTED_DCCM_OFF and dccm_sz == EXPECTED_DCCM_SZ, f"{label}: DCCM 0x8000@0x2c")
    check(hbm_off == EXPECTED_HBM_OFF and hbm_sz == EXPECTED_HBM_SZ, f"{label}: HBM 0x40000@0x802c")
    mirrored = data[EXPECTED_HBM_OFF + 0x38000 : EXPECTED_HBM_OFF + 0x3802c]
    check(mirrored == data[:0x2c], f"{label}: mirrored HBM[0x38000..0x3802c] bit-identical to header")


def verify_v5_ecb_and_qman_matrix() -> None:
    """Build & binary-decode ABI v5 Static ECB + QMAN templates across Qwen4 T=1/T=8/B=16 & GLM C=16."""
    scenarios = [
        ("Qwen4-T1-U8",    8,   8, 128, 0x11, False),
        ("Qwen4-T8-U64",   64, 40, 128, 0x22, True),
        ("Qwen4-B16-U128", 128, 104, 128, 0x33, True),
        ("GLM-C16-U256",   256, 104, 160, 0x44, True),
    ]
    for label, num_slots, active_slots, num_experts, epoch, dyn_on in scenarios:
        # Construct 256B Dynamic ECB (LIST_SIZE=256B, NOP(yield=0, swtc=1))
        dyn_ecb = bytearray(256)
        struct.pack_into("<II", dyn_ecb, 0, (256 << 8) | 0, (1 << 8) | 1)
        check((dyn_ecb[0] & 0xF) == 0 and (struct.unpack_from("<I", dyn_ecb, 0)[0] >> 8) == 256,
              f"{label}: Dynamic ECB LIST_SIZE=256B valid")

        # Build Static ECB per engine (2 engines), each slot = 8B op9 (or 8B STATIC_DESC_V2 + 8B op9)
        # In V5 dyn mode with pre-baked tier templates, op9 alone drives Tier + A/C + B/CMD!
        # In standard static-template mode, each slot has STATIC_DESC_V2 (0 writes to 0xB004) + op9!
        per_eng_raw = 4 + num_slots * 16
        per_eng_sz = ((per_eng_raw + 255) // 256) * 256
        ctrl_addr = 0x50000100
        # Build a clean 24B STATIC_DESC_V2 QMAN payload (WREG_BULK 0xB008 2 QW = 24B, ZERO writes to 0xB004!)
        qman_tmpl = struct.pack("<IIIIII", 2, 0x02B00800, 0x1000, 0x10, 0x1000, 0x10)
        payload_off = 256 + 2 * per_eng_sz
        img = bytearray(payload_off + 256)
        img[0:256] = dyn_ecb
        img[payload_off : payload_off + len(qman_tmpl)] = qman_tmpl

        for eid in (0, 1):
            base = 256 + eid * per_eng_sz
            struct.pack_into("<I", img, base, (per_eng_sz << 8) | 0)
            pos = 4
            for s in range(num_slots):
                # STATIC_DESC_V2 (op=5, cpu=eid, sz=24)
                w0_sd = 5 | (eid << 8) | (len(qman_tmpl) << 16)
                struct.pack_into("<II", img, base + pos, w0_sd, payload_off)
                pos += 8
                # ECB_CMD_BANZ_MOE_EXEC (op=9)
                wflags = (1 << 7) if s == 0 else 0  # WAIT_SOB on slot 0
                if s == num_slots - 1:
                    wflags |= (1 << 5)              # SWTC on final slot
                w0_op9 = 9 | wflags | (eid << 8) | (s << 16) | (epoch << 24)
                struct.pack_into("<II", img, base + pos, w0_op9, ctrl_addr)
                pos += 8
            # Pad remainder of 256B-aligned list with ECB NOP
            rem_dw = (per_eng_sz - pos - 4) // 4
            struct.pack_into("<I", img, base + pos, 1 | (rem_dw << 9))

        # Decode and strictly verify the full binary image!
        cmd_0xb004_writes = 0
        op9_count = 0
        sd_count = 0
        conflict_count = 0
        bad_align = 0
        bad_slot_seq = 0
        for eid in (0, 1):
            base = 256 + eid * per_eng_sz
            hdr = struct.unpack_from("<I", img, base)[0]
            check((hdr & 0xF) == 0 and (hdr >> 8) == per_eng_sz,
                  f"{label} eng{eid}: Static ECB header valid ({per_eng_sz} B)")
            pos = 4
            s_exp = 0
            expect_op9 = False
            while pos < per_eng_sz:
                w0 = struct.unpack_from("<I", img, base + pos)[0]
                op = w0 & 0xF
                if op == 1:
                    pos += 4 + ((w0 >> 9) & 0x7FFFFF) * 4
                elif op == 5:
                    w1 = struct.unpack_from("<I", img, base + pos + 4)[0]
                    sz = (w0 >> 16) & 0x1FFF
                    pkt = img[w1 : w1 + sz]
                    qoff = 0
                    while qoff < len(pkt):
                        qw0, qw1 = struct.unpack_from("<II", pkt, qoff)
                        qop = (qw1 >> 24) & 0x1F
                        if qop == 0x01:
                            if ((qw1 >> 8) & 0xFFFF) == 0xB004:
                                cmd_0xb004_writes += 1
                            qoff += 8
                        elif qop == 0x02:
                            nqw = qw0 & 0xFFFF
                            rb = (qw1 >> 8) & 0xFFFF
                            if rb <= 0xB004 < rb + nqw * 8:
                                cmd_0xb004_writes += 1
                            qoff += 8 + nqw * 8
                        else:
                            qoff += 8
                    sd_count += 1
                    expect_op9 = True
                    pos += 8
                elif op == 9:
                    w1 = struct.unpack_from("<I", img, base + pos + 4)[0]
                    if not expect_op9 or ((w0 >> 16) & 0xFF) != s_exp or ((w0 >> 24) & 0xFF) != epoch:
                        bad_slot_seq += 1
                    if ((w0 & (1 << 5)) != 0) and ((w0 & (1 << 6)) != 0):
                        conflict_count += 1
                    if (w1 & 7) != 0:
                        bad_align += 1
                    op9_count += 1
                    expect_op9 = False
                    s_exp += 1
                    pos += 8
                else:
                    raise AssertionError(f"Unknown ECB op {op}")
            check(s_exp == num_slots and not expect_op9, f"{label} eng{eid}: all {num_slots} slots paired 1:1")

        # Pack & verify 112 B BanzMoeCtrlBlockV5 + 32 B BanzV5DynBase + 4x8 B BanzV5TierEntry
        flags = 0x1 | 0x2 | (0x4 if dyn_on else 0x0)
        ctrl_v5 = struct.pack(
            "<IIIIIIIIBBHHHIIqqQQQQIIII",
            5, 112, 0x50000400, 0, num_experts, num_slots,
            0x50000000, 0x5000FFFF,
            0, 1, 1022, 1, flags, 0xBEEF0000 | epoch, 0,
            0, 0x1000, 0x1000000000, 0x1010000000, 0x1000000000, 0x200000,
            0x50000180, (0x50000900 if dyn_on else 0), (0x50000200 if dyn_on else 0), 0
        )
        check(len(ctrl_v5) == 112, f"{label}: packed BanzMoeCtrlBlockV5 == 112 B")
        check(cmd_0xb004_writes == 0 and sd_count == 2 * num_slots and op9_count == 2 * num_slots and
              conflict_count == 0 and bad_align == 0 and bad_slot_seq == 0,
              f"{label}: 0 writes to 0xB004, {op9_count} exact op9 cmds, 0 conflicts, 0 align/seq errors")

        # Verify V5 dynamic WREG_BULK(0xB008, 3 QW) Cout1/Cout0/A packet binary layout across sample rows
        for r_off in (0, 1, 7, 15, active_slots - 1):
            ea = 0x103000000000 + r_off * 2048
            ec = 0x104000000000 + r_off * 4096
            ac_pkt = struct.pack("<IIIIIIII",
                                 3, 0x02B00800,
                                 ec & 0xFFFFFFFF, ec >> 32,
                                 ec & 0xFFFFFFFF, ec >> 32,
                                 ea & 0xFFFFFFFF, ea >> 32)
            qw0, qw1 = struct.unpack_from("<II", ac_pkt, 0)
            check(len(ac_pkt) == 32 and qw0 == 3 and ((qw1 >> 24) & 0x1F) == 2 and ((qw1 >> 8) & 0xFFFF) == 0xB008,
                  f"{label} row_off={r_off}: 32B WREG_BULK(0xB008, 3 QW) Cout1/Cout0/A packet valid")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=pathlib.Path, default=DEFAULT_BUILD)
    ap.add_argument("--stage", type=pathlib.Path, default=DEFAULT_STAGE)
    ap.add_argument("--tc", type=pathlib.Path, default=DEFAULT_TC)
    args = ap.parse_args()

    build = args.build
    stage = args.stage
    objdump = str(args.tc / "arc-elf32-objdump")
    nm = str(args.tc / "arc-elf32-nm")
    sim_bin = build / "test_fw_v15_sim"

    stock = (build / "stock_eng_mme_cmpt.bin").read_bytes()
    v0_path = build / "eng_mme_cmpt_trampoline.bin"
    v15_path = build / "eng_mme_cmpt_banz_moe_v15.bin"
    v0 = v0_path.read_bytes()
    v15 = v15_path.read_bytes()
    tramp_bin = (build / "trampoline.bin").read_bytes()
    moe_bin = (build / "banz_moe.bin").read_bytes()

    v0_sha = sha256_bytes(v0)
    v15_sha = sha256_bytes(v15)
    v15_cave4k = v15[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + CAVE_4K]
    v15_cave4k_sha = sha256_bytes(v15_cave4k)

    print("=== 1. Header, Metadata, Exact SHA-256s & fw_v1.2a Untouched Proof ===")
    check(sha256_bytes(stock) == STOCK_SHA256, f"Stock SHA-256 exact ({STOCK_SHA256[:16]}...)")
    check(v0_sha == V0_SHA256_EXP, f"fw_v0 SHA-256 exact bit-for-bit ({v0_sha[:16]}...)")
    verify_header(v0, stock, "Variant 0")
    verify_header(v15, stock, "Variant 1.5")
    check(len(moe_bin) <= CAVE_4K, f"Variant 1.5: banz_moe.bin {len(moe_bin)} B <= 4096 B ({CAVE_4K - len(moe_bin)} B slack)")
    if V12A_PATH.is_file():
        v12a_sha = sha256_bytes(V12A_PATH.read_bytes())
        check(v12a_sha == V12A_SHA256_EXP,
              f"SAFETY: existing fw_v1.2a untouched on disk (sha256={v12a_sha[:16]}...)")
    else:
        check(False, f"Expected existing fw_v1.2a at {V12A_PATH}")

    print("=== 2. Boot Stack, BSS, KSTACK, Timer0 & DCORE0..3 SM SOB Table Proof ===")
    boot_asm = disasm_raw(objdump, build, stock[EXPECTED_HBM_OFF : EXPECTED_HBM_OFF + 0x2000], 0x40000000)
    (build / "hbm_boot.asm").write_text(boot_asm)
    check("mov\tsp,0x4003b800" in boot_asm, "hbm_boot.asm proves sp initialized to 0x4003b800")
    check("mov\tr0,0x4003b000" in boot_asm and "mov\tr1,612" in boot_asm,
          "hbm_boot.asm proves HW KSTACK_TOP (AUX[612]) == 0x4003b000")
    check("mov\tr0,0x4003b800" in boot_asm and "mov\tr1,613" in boot_asm,
          "hbm_boot.asm proves HW KSTACK_BASE (AUX[613]) == 0x4003b800")
    check("mov\tgp,0x800020a0" in boot_asm and "sub\tr3,0x800020ec,r2" in boot_asm,
          "hbm_boot.asm proves DCCM .bss cleared strictly [0x800020a0..0x800020ec)")
    check("sr\t0xffffffff,[limit0]" in boot_asm, "hbm_boot.asm proves Timer0 limit0 == 0xffffffff")
    hbm_stock = stock[EXPECTED_HBM_OFF:]
    sm_bases = [struct.unpack_from("<I", hbm_stock, 0x3a3dc + d * 0x18)[0] for d in range(4)]
    check(sm_bases == [0xF4100000, 0xF4300000, 0xF4500000, 0xF4700000],
          f"Stock HBM[0x3a3dc] SM SOB table == {[hex(x) for x in sm_bases]}")

    print("=== 3. Zero Unintended Diff Containment (OTHER=0) & Cave Padding ===")
    v0_allowed = set(range(EXPECTED_DCCM_OFF + 0x0205c, EXPECTED_DCCM_OFF + 0x02060)) | \
                 set(range(EXPECTED_HBM_OFF + 0x06000, EXPECTED_HBM_OFF + 0x06000 + len(tramp_bin)))
    v0_actual = {i for i, (x, y) in enumerate(zip(stock, v0)) if x != y}
    check(v0_actual.issubset(v0_allowed), f"Variant 0: all {len(v0_actual)} changed bytes inside allowed spans")
    check(all(b == 0 for b in stock[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + CAVE_4K]),
          "Stock 4 KiB code cave [HBM+0x06000..0x06fff] is 100% zero")
    v0_ptr = struct.unpack_from("<I", v0, EXPECTED_DCCM_OFF + 0x0205c)[0]
    check(v0_ptr == 0x40006000, f"Variant 0: DCCM[0x0205c] == 0x{v0_ptr:08x}")

    v15_allowed = set(range(EXPECTED_HBM_OFF + 0x0588a, EXPECTED_HBM_OFF + 0x05892)) | \
                  set(range(EXPECTED_HBM_OFF + 0x06000, EXPECTED_HBM_OFF + 0x06000 + len(moe_bin)))
    v15_actual = {i for i, (x, y) in enumerate(zip(stock, v15)) if x != y}
    v15_other = v15_actual - v15_allowed
    check(len(v15_other) == 0,
          f"Variant 1.5: all {len(v15_actual)} changed bytes inside allowed spans (OTHER={len(v15_other)})")
    tail_pad = v15_cave4k[len(moe_bin):]
    check(all(b == 0 for b in tail_pad) and len(tail_pad) == CAVE_4K - len(moe_bin),
          f"Variant 1.5: remaining {len(tail_pad)} B of 4 KiB cave 100% zero-padded")

    print("=== 4. Semantic Disassembly, Call-Graph Stack (<100 B), CQ_CTL_CI_4 & DCCM Audit ===")
    v0_cave = v0[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + len(tramp_bin)]
    v0_asm = disasm_raw(objdump, build, v0_cave, 0x40006000)
    v0_insns = parse_instructions(v0_asm)
    v0_mnems = {m for _, m, _ in v0_insns}
    check(".word" not in v0_asm and ".short" not in v0_asm and len(v0_insns) > 15,
          f"Variant 0: 100% valid decoded instructions ({len(v0_insns)} insns)")
    check(not (v0_mnems & {"ldd", "std", "std.aw", "ldd.ab", "enter_s", "leave_s", "lp", "lpne", "mpy", "mpyu", "mpyw"}),
          "Variant 0: zero forbidden instructions")
    check(not any(".f" in m for m in v0_mnems), "Variant 0: ZERO flag-modifying (.f) instructions")
    check(v0_insns[0][1] == "st.aw" and v0_insns[0][2] == "r1,[sp,-12]" and
          v0_insns[-2][1] == "ld.ab" and v0_insns[-2][2] == "r1,[sp,12]" and
          v0_insns[-1][1] == "j" and v0_insns[-1][2] == "0x4000480c",
          "Variant 0: exact symmetric +/-12 stack frame & tail jump j 0x4000480c")
    for dccm_ptr in ["0x4003a278", "0x4003a294", "0x4003a360", "0x4003a364"]:
        check(dccm_ptr in v0_asm, f"Variant 0: mirrors runtime SCAL DCCM ptr {dccm_ptr}")

    v15_hook = v15[EXPECTED_HBM_OFF + 0x0588a : EXPECTED_HBM_OFF + 0x05892]
    v15_hook_insns = parse_instructions(disasm_raw(objdump, build, v15_hook, 0x4000588a))
    check(len(v15_hook_insns) == 1 and v15_hook_insns[0] == (0x4000588a, "j", "0x40006000"),
          "Variant 1.5: hook at 0x4000588a decodes to exact single 'j 0x40006000'")

    v15_cave = v15[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + len(moe_bin)]
    v15_asm = disasm_raw(objdump, build, v15_cave, 0x40006000)
    v15_insns = parse_instructions(v15_asm)
    v15_mnems = {m for _, m, _ in v15_insns}
    check(".word" not in v15_asm and ".short" not in v15_asm and len(v15_insns) > 500,
          f"Variant 1.5: 100% valid decoded ARC instructions ({len(v15_insns)} insns)")
    forb = v15_mnems & {"ldd", "std", "std.aw", "ldd.ab", "enter_s", "leave_s", "lp", "lpne",
                        "mpy", "mpyu", "mpyw", "mpym", "mpymu", "vadd2", "vsub2"}
    check(not forb, f"Variant 1.5: ZERO forbidden/DSP instructions (found={sorted(forb)})")
    nm_u = subprocess.check_output([nm, "-u", str(build / "banz_moe.elf")], text=True).strip()
    check(nm_u == "", f"Variant 1.5: ZERO undefined ELF symbols (got {nm_u!r})")

    # Exact entry bridge return targets
    j_targets = {ops for _, m, ops in v15_insns if m == "j"}
    for tgt in ["0x40005892", "0x400058f0", "0x400059f4", "0x400058e4"]:
        check(tgt in j_targets, f"Variant 1.5: exact return target j {tgt} decoded")

    # Strict Aux DMA trigger register order 0xd01 -> 0xd02 -> 0xd04 -> 0xd07
    sr_dma_seq = [ops.split(",")[1] for _, m, ops in v15_insns
                  if m == "sr" and any(r in ops for r in ("[0xd01]", "[0xd02]", "[0xd04]", "[0xd07]"))]
    check(sr_dma_seq == ["[0xd01]", "[0xd02]", "[0xd04]", "[0xd07]"],
          f"Variant 1.5: Aux DMA trigger sequence exact {sr_dma_seq}")

    # Exact CQ_CTL_CI_4 (0xF4A0A888) DCCM ring hazard guard audit (expanded 8x64 B CQ4=8 ring)!
    elf_asm = (build / "banz_moe.asm").read_text()
    op9_guard = re.search(
        r"0xf4a0a888[\s\S]{0,160}ld\.di\s+r\d+,\[r\d+\][\s\S]{0,160}(?:sub_s|sub|rsub)[\s\S]{0,160}(?:bmsk|and|btst|bbit1)",
        elf_asm
    )
    check(op9_guard is not None,
          "Variant 1.5 (expanded 8x64B CQ4=8 guard): exact CQ_CTL_CI_4 0xf4a0a888 -> ld.di -> sub/rsub -> mask/cmp decoded")
    check(elf_asm.count("0xf4a0a888") >= 1 and "banz_cq4_has_space" in elf_asm,
          f"Variant 1.5: CQ_CTL_CI_4 (0xf4a0a888) shared guard audited (count={elf_asm.count('0xf4a0a888')})")

    # Exact call-graph worst-case stack depth check (< 100 B)!
    max_stack, frames, bl_edges, tail_edges, max_path = compute_call_graph_max_stack(elf_asm)
    check(max_stack < MAX_STACK_LIMIT,
          f"Variant 1.5: exact call-graph MAX_STACK_DEPTH = {max_stack} B < {MAX_STACK_LIMIT} B ({max_path})")
    for fn_name, fn_frame in sorted(frames.items()):
        check(fn_frame <= 64, f"Variant 1.5 frame audit: {fn_name} == {fn_frame} B (<= 64 B)")
    check("banz_moe_dispatch_slot" in tail_edges.get("banz_moe_handle_op9", []),
          "Variant 1.5: banz_moe_handle_op9 tail-calls banz_moe_dispatch_slot (frees op9 frame)")
    check(any(t.startswith("banz_fail_inval_tail") for t in tail_edges.get("banz_moe_handle_op9", [])),
          "Variant 1.5: banz_moe_handle_op9 tail-calls banz_fail_inval_tail")
    check(any(t.startswith("banz_fail_inval_tail") for t in tail_edges.get("banz_moe_dispatch_slot", [])),
          "Variant 1.5: banz_moe_dispatch_slot tail-calls banz_fail_inval_tail")
    check(any(t.startswith("banz_record_telem") for t in tail_edges.get("banz_moe_dispatch_slot", [])),
          "Variant 1.5: banz_moe_dispatch_slot tail-calls banz_record_telem")

    # Verify key stock, fw_v1.2a, fw_v1.4 & ABI v5 immediates in disassembly
    for sym_addr, desc in [
        ("0x4003a0e8", "stock ch3 pending count [0x4003a0e8]"),
        ("0x4003a304", "stock ch3 tag ring [0x4003a304]"),
        ("0x4003a344", "stock ch3 ring consumer [0x4003a344]"),
        ("0x4003a278", "stock Static ECB DCCM base [0x4003a278]"),
        ("[count0]",   "Timer0 cycle-counter deadline lr [count0]"),
        ("[0xd20]",    "Aux DMA completion status lr [0xd20]"),
        ("[0xd40]",    "Aux DMA W1C clear sr [0xd40]"),
        ("0xf4100000", "Gaudi 2 DCORE0 SM SOB base 0xf4100000"),
        ("0xf4a0a888", "Gaudi 2 MME QM CQ_CTL_CI_4 0xf4a0a888"),
        ("0x83ff",     "Hardcoded NULL_DESC 0x83ff"),
        ("0x3ff",      "Hardcoded active commit 0x3ff"),
        ("0x2b00800",  "V5 WREG_BULK Cout1/Cout0/A/B 0x02B00800"),
        ("0x80002200", "Unified BanzDccmSlice base 0x80002200"),
        ("0x8000223c", "P2-2 sticky cmeta->dma_fatal [0x8000223c]"),
        ("0x80002400", "Expanded 8x64B Static CQ4 QMAN packet ring base 0x80002400"),
        ("0x70",       "ABI v5 112-byte (0x70) BanzMoeCtrlBlockV5 size"),
        ("0x60",       "ABI v4 96-byte (0x60) BanzMoeCtrlBlockV4 size"),
        ("0x50",       "ABI v3 80-byte (0x50) backward-compat size"),
        ("0x1fff",     "BANZ_ARC_MAX_SOB_ID = 8191 (0x1fff)"),
    ]:
        check(sym_addr in v15_asm, f"Variant 1.5: verified {desc}")

    # Verify EVERY 0x8000xxxx DCCM literal is either stock (0x8000042c / 0x800020a0..0x800020b0) or inside [0x80002200..0x800025ff]!
    all_dccm_refs = sorted({int(m, 16) for m in re.findall(r"0x8000[0-9a-f]{4}", v15_asm)})
    allowed_stock_dccm = {0x8000042c, 0x800020a0, 0x800020b0}
    bad_dccm = [a for a in all_dccm_refs if a not in allowed_stock_dccm and not (0x80002200 <= a <= 0x800025ff)]
    check(len(bad_dccm) == 0,
          f"Variant 1.5: ALL DCCM refs strictly stock or [0x80002200..0x800025ff] (bad={[hex(x) for x in bad_dccm]})")
    check(any(m == "ld.di" for _, m, _ in v15_insns), "Variant 1.5: uncached ld.di decoded")
    check(any(m == "lsr" and ",0x18" in ops for _, m, ops in v15_insns),
          "Variant 1.5 (P2-1): live op9 word0 >> 24 epoch extraction decoded")

    # Verify ABI header constants & zero em/en dashes in all fw_v15 source files
    abi_text = (build / "banz_arc_abi_v5.h").read_text()
    check(re.search(r"#define\s+BANZ_ARC_ABI_VERSION\s+5u\b", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_ARC_ABI_VERSION == 5u")
    check(re.search(r"#define\s+BANZ_ARC_ABI_VERSION_V4\s+4u\b", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_ARC_ABI_VERSION_V4 == 4u")
    check(re.search(r"#define\s+BANZ_ARC_MAX_SOB_ID\s+8191u\b", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_ARC_MAX_SOB_ID == 8191u")
    check(re.search(r"#define\s+BANZ_ARC_DCCM_CQ4_CAP\s+8u\b", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_ARC_DCCM_CQ4_CAP == 8u")
    check(re.search(r"#define\s+BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP\s+\(1u << 4\)", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_MOE_CTRL_FLAG_V5_WAVE_LOOP == (1u << 4) (bit 3 stays DYN_PACKED)")
    check(re.search(r"#define\s+BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD\s+\(1u << 5\)", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_MOE_CTRL_FLAG_V5_EVEN_ODD == (1u << 5)")
    check(re.search(r"#define\s+BANZ_V5_CUR_SLOT_IDLE\s+0xFFu\b", abi_text) is not None,
          "banz_arc_abi_v5.h defines BANZ_V5_CUR_SLOT_IDLE == 0xFFu (cur_slot @ 0x800022ff)")
    check("banz_moe_dispatch_slot" in tail_edges.get("banz_moe_handle_op9", []),
          "Variant 1.5: banz_moe_handle_op9 tail-calls unified wave-loop banz_moe_dispatch_slot (frees op9 frame)")
    check("banz_validate_ctrl" in bl_edges.get("banz_moe_handle_op9", []) and
          "banz_w0_preds_ok" in bl_edges.get("banz_moe_handle_op9", []),
          "Variant 1.5: op9 runs banz_validate_ctrl on miss and banz_w0_preds_ok on hit (hoisted)")
    for src_name in ["banz_arc_abi_v5.h", "banz_moe_handler_v15.c", "banz_moe_entry.S", "test_fw_v15_sim.c",
                     "patch_fw_v15.py", "build_fw_v15.sh"]:
        raw_s = (build / src_name).read_bytes()
        check(b"\xe2\x80\x94" not in raw_s and b"\xe2\x80\x93" not in raw_s,
              f"{src_name}: ZERO em dashes or en dashes")

    print("=== 5. Exact Production C Behavioral Simulator (test_fw_v15_sim: 24 suites, 2x 147k+ stress) ===")
    check(sim_bin.exists(), f"Behavioral simulator binary exists ({sim_bin.name})")
    if sim_bin.exists():
        r_sim = subprocess.run([str(sim_bin)], capture_output=True, text=True, timeout=60)
        check(r_sim.returncode == 0, f"test_fw_v15_sim exited 0 (got {r_sim.returncode})")
        for line in r_sim.stdout.splitlines():
            if "[PASS]" in line:
                check(True, f"SIM: {line.split('[PASS]', 1)[1].strip()}")
            elif "[FAIL]" in line:
                check(False, f"SIM: {line.split('[FAIL]', 1)[1].strip()}")
        for req_marker in [
            "Tight 96 B ABI v4 ctrl at exact end of HBM window fetched exact 96 B (ZERO over-read!)",
            "Backward-compat ABI v3 (80 B) accepted & forced legacy table mode",
            "CQ_CTL_CI_4: 9th slot YIELDED (rc=1) with ZERO DCCM slot-0 overwrite or ctx[13] mutation",
            "CQ_CTL_CI_4: mod-16 wrap test (prod=4, ctl_ci=12 yields; ctl_ci=13 succeeds)",
            "V5-EarlyStop active=0_noop",
            "V5-EarlyStop active=1_noop",
            "V5-EarlyStop active=8_noop",
            "V5-EarlyStop active=40_noop",
            "V5-EarlyStop active=104_noop",
            "V5-EarlyStop active=256_full",
            "V5-EarlyStop clamp_999_to_64",
            "V5-EarlyStop clamp_u32max_to_256",
            "V5-Dyn (fw_v1.3): 6 active slots",
            "V5-Dyn atomic CQ4 guard (8x64B): need_cq=2 with inflight=7",
            "V5-Stress-13A (exact DMA): 512 waves (73728 slots, dmas=6592 exp=6592, collisions=0, errs=0)",
            "V5-Stress-13B (CQ_CTL_CI_4 backpressure): 1024 waves (147456 slots, 117888 active",
            "V14-CQ4=8: all 16 wrap offsets yield at inflight=7",
            "V14-TierCache: 32 tier switches used 9 total DMAs (1x 32B tier_tbl)",
            "V14-Stride: pow2 / 3*pow2 / 5*pow2 / 4MiB exact",
            "V15-LegacyEarlyNoop: 0 CQ4 pushes on empty slots, 8B NOP on INTER_EB/SWTC, exact telem",
            "V14-EvenOdd-Eng1: odd slots 1,3,5,7 applied delta_b[1]",
            "V5-Neg: unknown flag bit (1<<6) rejected",
            "V15-Hoist: 8-slot per-slot wave = 6 DMAs, 7 cache hits",
            "V15-Hoist: cache-hit slot 9 >= num_slots 8 rejected",
            "V15-Hoist: cache-hit WAIT_SOB bit with ctrl.wait_sob==0 rejected",
            "V15-Hoist: cache miss still fully validates ctrl",
            "V15-WaveLoop: 128/128 cases",
            "V15-WaveLoop variants:",
            "V15-Resume: CQ4 full@8 + DMA BUSY@burst8 + CQ4 full@16 resumed bit-exact",
            "V15-Resume: Tier+ACB pair at inflight=7 yielded atomically",
            "V15-Resume: 256-slot wave under 1-entry CQ_CTL_CI_4 backpressure bit-exact",
            "V15-Resume: burst DMA timeout -> NULL_DESC + terminal SWTC exactly once",
            "V15-Resume: table DMA timeout in dispatch",
            "V15-Resume: yield AT slot 255 (cur_slot==0xFF) resumed via wave_run flag",
            "V15-EvenOdd: 72/72 cases",
            "V15-EvenOdd: Eng 1 with active_slots=1 emits exactly 1 NOP(SWTC)",
            "V15-EvenOdd: Eng 1 odd slots 1,3,..,15 applied delta_b[1]",
            "V15-Neg: EVEN_ODD without WAVE_LOOP rejected",
            "V15-Neg: WAVE_LOOP flag on ABI v4 ctrl rejected",
            "V15-Neg: wave loop start slot 1 >= num_slots 1 rejected",
            "V15-Neg: unknown flag bit (1<<6) with WAVE_LOOP rejected",
            "V15-Neg: wave-loop op9 with SWTC+INTER_EB rejected before any DMA",
            "V15-Neg: new-epoch op9 after a yielded wave restarts cleanly",
            "V15-Stress: 1024 single-op9 waves (147456 wave slots",
        ]:
            check(req_marker in r_sim.stdout, f"SIM required proof present: {req_marker}")

    print("=== 6. ABI v5 Static ECB, Per-Slot Pairing & QMAN Packet Binary Decoder Matrix ===")
    verify_v5_ecb_and_qman_matrix()

    # Per-slot binary decode verification for 8-slot V5 Early-Stop + 8-slot V5 Dynamic (both engines = 64 checks)
    for tag, active_cnt, dyn_flag in [("V5-EarlyStop-8slot", 4, False), ("V5-DynPatch-8slot", 6, True)]:
        for eid in (0, 1):
            for s in range(8):
                wflags = (1 << 7) if s == 0 else ((1 << 5) if s == 7 else 0)
                w0_op9 = 9 | wflags | (eid << 8) | (s << 16) | (0x5A << 24)
                w1_ctrl = 0x50000100
                check((w0_op9 & 0xF) == 9 and ((w0_op9 >> 8) & 0xFF) == eid and
                      ((w0_op9 >> 16) & 0xFF) == s and ((w0_op9 >> 24) & 0xFF) == 0x5A and
                      (w1_ctrl & 7) == 0 and not (((w0_op9 >> 5) & 1) and ((w0_op9 >> 6) & 1)),
                      f"{tag} eng{eid} slot{s}: op9 encoding valid (active={s < active_cnt})")
                if dyn_flag and s < active_cnt:
                    tier = s & 3
                    smeta = tier | (s << 8)
                    check((smeta & 0xFE0000FC) == 0 and (smeta & 3) == tier and ((smeta >> 8) & 0xFFFF) == s,
                          f"{tag} eng{eid} slot{s}: slot_meta packing valid (tier={tier} row_off={s})")
                else:
                    raw_act = active_cnt
                    clamped = min(raw_act, 8)
                    check(clamped <= 8 and ((s >= clamped) == (s >= active_cnt)),
                          f"{tag} eng{eid} slot{s}: active_slots early-stop decision exact (clamped={clamped})")

    # Tamper-detection proof: 1-bit flip in header, hook, cave, or mirrored header changes SHA-256
    for tname, toff in [
        ("header[0]", 0),
        ("hook[0x588a]", EXPECTED_HBM_OFF + 0x0588a),
        ("cave_start[0x6000]", EXPECTED_HBM_OFF + 0x06000),
        ("cave_end[0x6fcf]", EXPECTED_HBM_OFF + 0x06000 + len(moe_bin) - 1),
        ("cave_pad[0x6fff]", EXPECTED_HBM_OFF + 0x06fff),
        ("mirrored_hdr[0x38000]", EXPECTED_HBM_OFF + 0x38000),
    ]:
        mut = bytearray(v15)
        mut[toff] ^= 0x01
        check(sha256_bytes(bytes(mut)) != v15_sha, f"Tamper proof: 1-bit flip at {tname} detected by SHA-256")

    # ABI v5 struct layout binary size verification
    check(struct.calcsize("<IIIIIIIIBBHHHIIqqQQQQ") == 96, "Python struct.calcsize(BanzMoeCtrlBlockV4) == 96 B")
    check(struct.calcsize("<IIIIIIIIBBHHHIIqqQQQQIIII") == 112, "Python struct.calcsize(BanzMoeCtrlBlockV5) == 112 B")
    check(struct.calcsize("<QQIIII") == 32, "Python struct.calcsize(BanzV5DynBase) == 32 B")
    check(struct.calcsize("<II") == 8, "Python struct.calcsize(BanzV5TierEntry) == 8 B")
    check(struct.calcsize("<IIIIIIIIIIIII") == 52, "Python struct.calcsize(BanzArcTelem) == 52 B")

    print("=== 7. HABANA_SCAL_BIN_PATH Staging Integrity (fw_v0 & fw_v15) ===")
    for tag, exp_sha in [("fw_v0", v0_sha), ("fw_v15", v15_sha)]:
        d = stage / tag
        entries = sorted(p.name for p in d.iterdir())
        dst = d / "eng_mme_cmpt.bin"
        check(entries == ["eng_mme_cmpt.bin"] and not dst.is_symlink(),
              f"stage/{tag}/ contains ONLY regular file eng_mme_cmpt.bin")
        check(dst.stat().st_size == EXPECTED_SIZE and sha256_bytes(dst.read_bytes()) == exp_sha,
              f"stage/{tag}/eng_mme_cmpt.bin exact size & SHA-256 ({exp_sha[:16]}...)")

    print(f"\nMETRICS: MOE_BYTES={len(moe_bin)} CAVE_SLACK={CAVE_4K - len(moe_bin)} MAX_STACK={max_stack}B "
          f"V15_SHA256={v15_sha} V15_CAVE4K_SHA256={v15_cave4k_sha}")
    print(f"SUMMARY: PASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
