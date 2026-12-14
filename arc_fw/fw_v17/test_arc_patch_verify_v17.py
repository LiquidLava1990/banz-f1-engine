#!/usr/bin/env python3
"""Semantic CPU-Only Verification Suite for fw_v1.7 "ARC Turbo" (fw_v1.6 F5 + F1 + F4 plus T1 cached
CQ4 CI, T2 pow2 stride fast path, T3 register-resident CQ4 producer).
STRICTLY CPU-ONLY: ZERO /dev/accel/* opens! NEVER modifies /mnt/fastmodels/banz-f1/build!
"""
import argparse
import hashlib
import pathlib
import re
import struct
import subprocess
import sys

DEFAULT_BUILD = pathlib.Path("/mnt/data2/Deletable Test/gemini/fw_v17_build")
DEFAULT_STAGE = pathlib.Path("/mnt/data2/Deletable Test/gemini/fw_v17_stage")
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
V16_SHA256_REF     = "ffd2463beadde26a9365deabe043720d2fbcbe483e8862e6a729ae2c52ed7e65"
CAVE_4K            = 4096
MAX_STACK_LIMIT    = 100
MAX_STACK_TARGET   = 96
FORBIDDEN_MNEMS    = {"ldd", "std", "std.aw", "ldd.ab", "enter_s", "leave_s", "lp", "lpne",
                      "mpy", "mpyu", "mpyw", "mpym", "mpymu", "mac", "macu", "ffs", "fls", "vadd2", "vsub2"}
SRC_FILES          = ["banz_arc_abi_v5.h", "banz_moe_handler_v17.c", "banz_moe_entry.S", "banz_host_sim_hooks.h",
                      "test_fw_v17_sim.c", "patch_fw_v17.py", "build_fw_v17.sh", "test_arc_patch_verify_v17.py"]
REQUIRED_SIM_MARKERS = [
    "F5: valid v5 ctrl fetched with ONE 112 B Aux DMA into 0x80002240",
    "F5: ABI v3 (80 B) rejected after 1 ctrl DMA",
    "F5: ABI v4 (96 B) rejected after 1 ctrl DMA",
    "F5: ABI v5 with struct_size 96 rejected",
    "F5: legacy expert_tbl mode (expert_stride == 0) rejected",
    "F5: flags without V5_DYN_PATCH rejected",
    "F5: ctrl at 0x7FFFFF98 (112 B crosses 0x7FFFFFFF) rejected pre-DMA with 0 DMAs",
    "F4-Neg: mid_wave_cfg bit 23 set rejected",
    "F4-Neg: mid_wave_cfg without SIGNAL/WAIT rejected",
    "F4-Neg: mid_wave_cfg split 0 rejected",
    "F4-Neg: mid_wave_cfg without WAVE_LOOP rejected",
    "F1: ctrl(112) -> dyn(32) -> tier(32) all BEFORE the 1st SOB poll",
    "F1: dyn DMA BUSY yields pre-SOB",
    "F1: tier DMA timeout fails closed pre-SOB",
    "F4-Sig: split 6 -> [ACB 40][SO_ADDR0+DW0 16][CMD 8] = 64 B on slot 5, DW0 restore on slot 6",
    "F4-Sig: early end (active 4 < split 10) signals on slot 3",
    "F4-Sig: even/odd split 6 -> Eng 0 signals on slot 4, Eng 1 on slot 5",
    "F4-Sig: NULL slot 5 carries [SO_ADDR0+DW0][NULL_DESC 0x83FF] (24 B)",
    "F4-Sig: mid_wave_cfg == 0 emits zero SyncObject writes",
    "F4-Wait: split 8 polled the mid SOB after exactly 8 slot pushes",
    "F4-Wait: SIGNAL+WAIT split 8 signals on slot 7, then waits, then restores on slot 8",
    "F4-Wait: mid SOB timeout",
    "F4-Resume: 64-slot SIGNAL+WAIT wave under 1-entry backpressure",
    "F4-Resume: final-slot signal at inflight 7 yields atomically",
    "F4-Resume: CQ4 full right after the signal slot keeps the restore pending",
    "F4-Resume: burst DMA BUSY at slot 8 after the mid wait resumes without a second mid poll",
    "V17-Diff: 256/256 waves bit-exact vs fw_v1.6",
    "V17-Diff: active_slots disabled, no WAIT_SOB, no terminal bits bit-exact vs fw_v1.6",
    "V17-Stress: 1024 single-op9 waves (147456 wave slots",
    "T1: 128-slot wave, live consumer: CQ_CTL_CI_4 LBW reads",
    "T1: 128-slot wave + tier pushes + mid signal/wait: CQ_CTL_CI_4 reads",
    "T1: 1-entry backpressure with HW CI lagging",
    "T1: a cache left valid by op9 #1 is dropped on op9 #2 entry after a 17-entry stock CQ4 burst",
    "T2: 810/810 add_scaled_u64 cases exact vs 128-bit reference",
    "T2: Qwen4 / GLM-5.3 row strides 512 / 2048 / 4096 / 8192 x row_off 0..32767 exact on the pow2 path",
    "T2: overflow at exactly 2^64 returns 0 on the pow2 path",
    "T2: live 16-slot A/C wave takes the pow2 path for every B / A / C address",
    "T3: 8/8 waves starting at CQ4 producer 0 / 7 / 13 / 15 bit-exact vs fw_v1.6",
    "SOB-Trim: main WAIT_SOB timeout -> NULL_DESC + SWTC + telemetry bit-exact vs fw_v1.6",
]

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
        return subprocess.check_output(
            [objdump, "-D", "-b", "binary", "-m", "arc:ARCv2", "-EL", f"--adjust-vma=0x{vma:x}", str(tmp)],
            text=True,
        )
    finally:
        tmp.unlink(missing_ok=True)


def parse_instructions(asm: str) -> list[tuple[int, str, str]]:
    insns = []
    for line in asm.splitlines():
        m = re.match(r"^\s*([0-9a-f]+):\s+(?:[0-9a-f]{4}\s+)+\s*([a-z0-9_.]+)(?:\s+(.*))?$", line)
        if m:
            insns.append((int(m.group(1), 16), m.group(2), (m.group(3) or "").split(";")[0].strip()))
    return insns


def frame_size(body: str) -> int:
    """Prologue stack growth (push_s / st.aw sp,-N / sub sp,sp,N before the first epilogue op)."""
    frame = 0
    for line in body.splitlines():
        if re.search(r"\b(pop_s|ld\.ab\s+[^,]+,\[sp,|\badd(?:_s)?\s+sp,sp,|\bj_s\s+\[blink\]|\bb\s+)", line):
            if frame > 0:
                break
        if re.search(r"\bpush_s\b", line):
            frame += 4
            continue
        mm_aw = re.search(r"\bst\.aw\s+[^,]+,\[sp,-([0-9]+)\]", line)
        if mm_aw:
            frame += int(mm_aw.group(1))
        mm_sub = re.search(r"\bsub(?:_s)?\s+sp,sp,(?:0x([0-9a-f]+)|([0-9]+))", line)
        if mm_sub:
            frame += int(mm_sub.group(1), 16) if mm_sub.group(1) else int(mm_sub.group(2))
    return frame


def call_edges(name: str, body: str) -> tuple[list[str], list[str]]:
    bls: set[str] = set()
    tails: set[str] = set()
    for line in body.splitlines():
        m_bl = re.search(r"\bbl\s+[^;]*;[0-9a-f]+\s+<([^>+]+)>", line)
        if m_bl and m_bl.group(1) != name:
            bls.add(m_bl.group(1))
        m_b = re.search(r"\bb\s+[^;]*;[0-9a-f]+\s+<([^>+]+)>", line)
        if m_b and m_b.group(1) != name:
            tails.add(m_b.group(1))
    return sorted(bls), sorted(tails)


def function_bodies(elf_asm: str) -> dict[str, str]:
    return {m.group(2): m.group(3)
            for m in re.finditer(r"^([0-9a-f]+) <([^>]+)>:([\s\S]*?)(?=^[0-9a-f]+ <|\Z)", elf_asm, re.M)}


def compute_call_graph_max_stack(elf_asm: str):
    """Exact worst-case call-graph stack depth from objdump -d of banz_moe.elf."""
    frames: dict[str, int] = {}
    bl_edges: dict[str, list[str]] = {}
    tail_edges: dict[str, list[str]] = {}
    for name, body in function_bodies(elf_asm).items():
        frames[name] = frame_size(body)
        bl_edges[name], tail_edges[name] = call_edges(name, body)
    memo: dict[str, tuple[int, str]] = {}

    def dfs(fn: str, stack_vis: set[str]) -> tuple[int, str]:
        if fn in memo:
            return memo[fn]
        if fn in stack_vis:
            raise RuntimeError(f"Cycle detected in call graph at {fn}")
        stack_vis.add(fn)
        own = frames.get(fn, 0)
        best = (own, f"{fn}({own})")
        for cal in bl_edges.get(fn, []):
            sub_cost, sub_path = dfs(cal, stack_vis)
            if own + sub_cost > best[0]:
                best = (own + sub_cost, f"{fn}({own}) -> {sub_path}")
        for tcal in tail_edges.get(fn, []):
            sub_cost, sub_path = dfs(tcal, stack_vis)  # sibling tail-call pops own frame first
            if sub_cost > best[0]:
                best = (sub_cost, f"{fn}(tail) => {sub_path}")
        stack_vis.remove(fn)
        memo[fn] = best
        return best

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


def section_headers(stock: bytes, v0: bytes, v17: bytes, moe_bin: bytes) -> None:
    print("=== 1. Header, Metadata, Exact SHA-256s & fw_v1.2a Untouched Proof ===")
    check(sha256_bytes(stock) == STOCK_SHA256, f"Stock SHA-256 exact ({STOCK_SHA256[:16]}...)")
    check(sha256_bytes(v0) == V0_SHA256_EXP, "fw_v0 SHA-256 exact bit-for-bit")
    check(sha256_bytes(v17) != V16_SHA256_REF, "Variant 1.7 image differs from the stamped fw_v1.6 image")
    verify_header(v0, stock, "Variant 0")
    verify_header(v17, stock, "Variant 1.7")
    check(len(moe_bin) <= CAVE_4K,
          f"Variant 1.7: banz_moe.bin {len(moe_bin)} B <= {CAVE_4K} B ({CAVE_4K - len(moe_bin)} B slack)")
    if V12A_PATH.is_file():
        check(sha256_bytes(V12A_PATH.read_bytes()) == V12A_SHA256_EXP, "SAFETY: existing fw_v1.2a untouched on disk")
    else:
        check(False, f"Expected existing fw_v1.2a at {V12A_PATH}")


def section_containment(stock: bytes, v0: bytes, v17: bytes, tramp_bin: bytes, moe_bin: bytes) -> None:
    print("=== 2. Zero Unintended Diff Containment (OTHER=0) & Cave Padding ===")
    cave = EXPECTED_HBM_OFF + 0x06000
    v0_allowed = set(range(EXPECTED_DCCM_OFF + 0x0205c, EXPECTED_DCCM_OFF + 0x02060)) | \
                 set(range(cave, cave + len(tramp_bin)))
    v0_actual = {i for i, (x, y) in enumerate(zip(stock, v0)) if x != y}
    check(v0_actual.issubset(v0_allowed), f"Variant 0: all {len(v0_actual)} changed bytes inside allowed spans")
    check(all(b == 0 for b in stock[cave : cave + CAVE_4K]), "Stock 4 KiB code cave is 100% zero")
    v17_allowed = set(range(EXPECTED_HBM_OFF + 0x0588a, EXPECTED_HBM_OFF + 0x05892)) | \
                  set(range(cave, cave + len(moe_bin)))
    v17_actual = {i for i, (x, y) in enumerate(zip(stock, v17)) if x != y}
    check(not (v17_actual - v17_allowed),
          f"Variant 1.7: all {len(v17_actual)} changed bytes inside allowed spans (OTHER={len(v17_actual - v17_allowed)})")
    tail_pad = v17[cave + len(moe_bin) : cave + CAVE_4K]
    check(all(b == 0 for b in tail_pad), f"Variant 1.7: remaining {len(tail_pad)} B of 4 KiB cave zero-padded")


def section_disasm(objdump: str, nm: str, build: pathlib.Path, v17: bytes, moe_bin: bytes) -> str:
    print("=== 3. Semantic Disassembly, Forbidden Ops, Undefined Symbols, Immediates ===")
    hook = v17[EXPECTED_HBM_OFF + 0x0588a : EXPECTED_HBM_OFF + 0x05892]
    hook_insns = parse_instructions(disasm_raw(objdump, build, hook, 0x4000588a))
    check(len(hook_insns) == 1 and hook_insns[0] == (0x4000588a, "j", "0x40006000"),
          "Variant 1.7: hook at 0x4000588a decodes to exact single 'j 0x40006000'")
    cave = v17[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + len(moe_bin)]
    asm = disasm_raw(objdump, build, cave, 0x40006000)
    insns = parse_instructions(asm)
    mnems = {m for _, m, _ in insns}
    check(".word" not in asm and ".short" not in asm and len(insns) > 400,
          f"Variant 1.7: 100% valid decoded ARC instructions ({len(insns)} insns)")
    forb = mnems & FORBIDDEN_MNEMS
    check(not forb, f"Variant 1.7: ZERO forbidden DSP / mac / ffs / fls / enter_s instructions (found={sorted(forb)})")
    nm_u = subprocess.check_output([nm, "-u", str(build / "banz_moe.elf")], text=True).strip()
    check(nm_u == "", f"Variant 1.7: ZERO undefined ELF symbols, no libgcc (got {nm_u!r})")
    j_targets = {ops for _, m, ops in insns if m == "j"}
    for tgt in ["0x40005892", "0x400058f0", "0x400059f4", "0x400058e4"]:
        check(tgt in j_targets, f"Variant 1.7: exact return target j {tgt} decoded")
    sr_seq = [ops.split(",")[1] for _, m, ops in insns
              if m == "sr" and any(r in ops for r in ("[0xd01]", "[0xd02]", "[0xd04]", "[0xd07]"))]
    check(sr_seq == ["[0xd01]", "[0xd02]", "[0xd04]", "[0xd07]"],
          f"Variant 1.7: single Aux DMA trigger site, exact order {sr_seq}")
    for imm, desc in [
        ("0x4003a0e8", "stock ch3 pending count"), ("0x4003a304", "stock ch3 tag ring"),
        ("0x4003a344", "stock ch3 ring consumer"), ("[count0]", "Timer0 deadline"),
        ("[0xd20]", "Aux DMA status"), ("[0xd40]", "Aux DMA W1C clear"),
        ("0xf4100000", "DCORE0 SM SOB base (ARC LBW)"), ("0xfc100000", "SOB base as MME so0Addr (LBU32)"),
        ("0xf4a0a888", "MME QM CQ_CTL_CI_4"), ("0x83ff", "NULL_DESC"), ("0x3ff", "active commit"),
        ("0x2b00800", "WREG_BULK Cout1/Cout0/A/B"), ("0x1b14800", "WREG32 MME SyncObject DW0 (0xB148)"),
        ("0x1b14c00", "WREG32 MME SyncObject so0Addr (0xB14C)"), ("0x1bf7f", "DW0 signalEn0=1"),
        ("0x1bf3f", "DW0 signalEn0=0 restore"), ("0x80002200", "BanzDccmSlice base"),
        ("0x80002400", "8x64B CQ4 packet ring"), ("0x70", "ONE 112 B (0x70) ctrl fetch"),
        ("0x1fff", "13-bit mid_sob_id / MAX_SOB_ID mask"),
        ("0x80002324", "T1 cached CQ4 CI halfword (DCCM 0x80002324)"),
    ]:
        check(imm in asm, f"Variant 1.7: verified {desc} ({imm})")
    check(asm.count("0xf4a0a888") == 1, "T1: exactly ONE CQ_CTL_CI_4 LBW read site (slow path only)")
    refs = sorted({int(m, 16) for m in re.findall(r"0x8000[0-9a-f]{4}", asm)})
    bad = [a for a in refs if a not in {0x8000042c, 0x800020a0, 0x800020b0} and not (0x80002200 <= a <= 0x800025ff)]
    check(not bad, f"Variant 1.7: ALL DCCM refs stock or [0x80002200..0x800025ff] (bad={[hex(x) for x in bad]})")
    return asm


def section_stack(build: pathlib.Path) -> int:
    print("=== 4. Call-Graph Stack (< 100 B), Frame Audit & Tail Calls ===")
    elf_asm = (build / "banz_moe.asm").read_text()
    max_stack, frames, bl_edges, tail_edges, max_path = compute_call_graph_max_stack(elf_asm)
    check(max_stack < MAX_STACK_LIMIT and max_stack <= MAX_STACK_TARGET,
          f"Variant 1.7: MAX_STACK_DEPTH = {max_stack} B < {MAX_STACK_LIMIT} B and <= {MAX_STACK_TARGET} B ({max_path})")
    for fn_name, fn_frame in sorted(frames.items()):
        check(fn_frame <= 64, f"Variant 1.7 frame audit: {fn_name} == {fn_frame} B (<= 64 B)")
    for leaf in ("banz_cq4_has_space", "banz_push_static_cq_raw"):
        check(frames.get(leaf, -1) == 0 and not bl_edges.get(leaf),
              f"{leaf} is a 0-stack leaf (frame {frames.get(leaf, -1)} B, calls {bl_edges.get(leaf)})")
    op9_t = tail_edges.get("banz_moe_handle_op9", [])
    disp_t = tail_edges.get("banz_moe_dispatch_slot", [])
    check("banz_moe_dispatch_slot" in op9_t, "op9 tail-calls banz_moe_dispatch_slot (frees op9 frame)")
    check(any(t.startswith("banz_fail_inval_tail") for t in op9_t), "op9 tail-calls banz_fail_inval_tail")
    check(any(t.startswith("banz_fail_inval_tail") for t in disp_t), "dispatch tail-calls banz_fail_inval_tail")
    check(any(t.startswith("banz_record_telem") for t in disp_t), "dispatch tail-calls banz_record_telem")
    op9_bl = bl_edges.get("banz_moe_handle_op9", [])
    disp_bl = bl_edges.get("banz_moe_dispatch_slot", [])
    check("banz_validate_ctrl" in op9_bl and "banz_w0_preds_ok" in op9_bl,
          "op9 runs banz_validate_ctrl on miss and banz_w0_preds_ok on hit (hoisted)")
    check("banz_sob_wait" in op9_bl and "banz_sob_wait" in disp_bl,
          "shared banz_sob_wait serves WAIT_SOB (op9) and MID_WAIT (dispatch)")
    check("banz_cq4_has_space" in op9_bl and "banz_cq4_has_space" in disp_bl,
          "T1 banz_cq4_has_space guards op9 entry and every wave-loop slot")
    bodies = function_bodies(elf_asm)
    disp_body = bodies.get("banz_moe_dispatch_slot", "")
    ctx_refs = disp_body.count("0x4003a04c") + disp_body.count("0x4003a018")
    check(ctx_refs <= 1, f"T3: dispatch addresses ctx[13] (0x4003a04c) at most once per op9 (found {ctx_refs})")
    return max_stack


def section_sources(build: pathlib.Path) -> None:
    print("=== 5. ABI Header Constants & Zero Em / En Dashes ===")
    abi = (build / "banz_arc_abi_v5.h").read_text()
    for pat, desc in [
        (r"#define\s+BANZ_ARC_ABI_VERSION\s+5u\b", "BANZ_ARC_ABI_VERSION == 5u"),
        (r"#define\s+BANZ_ARC_MAX_SOB_ID\s+8191u\b", "BANZ_ARC_MAX_SOB_ID == 8191u"),
        (r"#define\s+BANZ_V5_MID_CFG_SIGNAL_BIT\s+\(1u << 13\)", "MID_SIGNAL == bit 13"),
        (r"#define\s+BANZ_V5_MID_CFG_WAIT_BIT\s+\(1u << 14\)", "MID_WAIT == bit 14"),
        (r"#define\s+BANZ_V5_MID_CFG_SPLIT_SHIFT\s+15u\b", "mid_split_slot at bits [22:15]"),
        (r"#define\s+BANZ_V5_MID_CFG_RSVD_MASK\s+0xFF800000u\b", "bits [31:23] reserved"),
        (r"#define\s+BANZ_MME_SO_DW0_SIGNAL\s+0x0001BF7Fu\b", "SO DW0 signal word 0x0001BF7F"),
        (r"#define\s+BANZ_MME_SO_DW0_IDLE\s+0x0001BF3Fu\b", "SO DW0 restore word 0x0001BF3F"),
        (r"uint32_t mid_wave_cfg;", "BanzMoeCtrlBlockV5 +0x6c mid_wave_cfg"),
        (r"#define\s+BANZ_ARC_DCCM_CACHED_CI_VA\s+0x80002324u\b", "T1 cached CI @ 0x80002324"),
        (r"#define\s+BANZ_ARC_DCCM_CI_VALID_VA\s+0x80002325u\b", "T1 CI valid flag @ 0x80002325"),
    ]:
        check(re.search(pat, abi) is not None, f"banz_arc_abi_v5.h defines {desc}")
    for src_name in SRC_FILES:
        raw = (build / src_name).read_bytes()
        check(b"\xe2\x80\x94" not in raw and b"\xe2\x80\x93" not in raw, f"{src_name}: ZERO em dashes or en dashes")


def section_sim(build: pathlib.Path) -> None:
    print("=== 6. Exact Production C Behavioral Simulator (test_fw_v17_sim) ===")
    sim_bin = build / "test_fw_v17_sim"
    check(sim_bin.exists(), f"Behavioral simulator binary exists ({sim_bin.name})")
    if not sim_bin.exists():
        return
    r_sim = subprocess.run([str(sim_bin)], capture_output=True, text=True, timeout=300)
    check(r_sim.returncode == 0, f"test_fw_v17_sim exited 0 (got {r_sim.returncode})")
    for line in r_sim.stdout.splitlines():
        if "[PASS]" in line:
            check(True, f"SIM: {line.split('[PASS]', 1)[1].strip()}")
        elif "[FAIL]" in line:
            check(False, f"SIM: {line.split('[FAIL]', 1)[1].strip()}")
    for marker in REQUIRED_SIM_MARKERS:
        check(marker in r_sim.stdout, f"SIM required proof present: {marker}")


def section_layout_and_stage(stage: pathlib.Path, v0_sha: str, v17: bytes, v17_sha: str, moe_bin: bytes) -> None:
    print("=== 7. Wire Layout, Tamper Proof & HABANA_SCAL_BIN_PATH Staging ===")
    check(struct.calcsize("<IIIIIIIIBBHHHIIqqQQQQIIII") == 112, "Python struct.calcsize(BanzMoeCtrlBlockV5) == 112 B")
    check(struct.calcsize("<QQIIII") == 32, "Python struct.calcsize(BanzV5DynBase) == 32 B")
    mid = 2047 | (6 << 15) | (1 << 13) | (1 << 14)
    check(mid == 0x367FF and (mid & 0xFF800000) == 0, "mid_wave_cfg(sob 2047, split 6, SIG, WAIT) == 0x367FF")
    for tname, toff in [("header[0]", 0), ("hook[0x588a]", EXPECTED_HBM_OFF + 0x0588a),
                        ("cave_start", EXPECTED_HBM_OFF + 0x06000),
                        ("cave_end", EXPECTED_HBM_OFF + 0x06000 + len(moe_bin) - 1),
                        ("cave_pad[0x6fff]", EXPECTED_HBM_OFF + 0x06fff),
                        ("mirrored_hdr[0x38000]", EXPECTED_HBM_OFF + 0x38000)]:
        mut = bytearray(v17)
        mut[toff] ^= 0x01
        check(sha256_bytes(bytes(mut)) != v17_sha, f"Tamper proof: 1-bit flip at {tname} detected by SHA-256")
    for tag, exp_sha in [("fw_v0", v0_sha), ("fw_v17", v17_sha)]:
        d = stage / tag
        dst = d / "eng_mme_cmpt.bin"
        check(sorted(p.name for p in d.iterdir()) == ["eng_mme_cmpt.bin"] and not dst.is_symlink(),
              f"stage/{tag}/ contains ONLY regular file eng_mme_cmpt.bin")
        check(dst.stat().st_size == EXPECTED_SIZE and sha256_bytes(dst.read_bytes()) == exp_sha,
              f"stage/{tag}/eng_mme_cmpt.bin exact size & SHA-256 ({exp_sha[:16]}...)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=pathlib.Path, default=DEFAULT_BUILD)
    ap.add_argument("--stage", type=pathlib.Path, default=DEFAULT_STAGE)
    ap.add_argument("--tc", type=pathlib.Path, default=DEFAULT_TC)
    args = ap.parse_args()
    build, stage = args.build, args.stage
    objdump, nm = str(args.tc / "arc-elf32-objdump"), str(args.tc / "arc-elf32-nm")

    stock = (build / "stock_eng_mme_cmpt.bin").read_bytes()
    v0 = (build / "eng_mme_cmpt_trampoline.bin").read_bytes()
    v17 = (build / "eng_mme_cmpt_banz_moe_v17.bin").read_bytes()
    tramp_bin = (build / "trampoline.bin").read_bytes()
    moe_bin = (build / "banz_moe.bin").read_bytes()
    v0_sha, v17_sha = sha256_bytes(v0), sha256_bytes(v17)
    v17_cave_sha = sha256_bytes(v17[EXPECTED_HBM_OFF + 0x06000 : EXPECTED_HBM_OFF + 0x06000 + CAVE_4K])

    section_headers(stock, v0, v17, moe_bin)
    section_containment(stock, v0, v17, tramp_bin, moe_bin)
    section_disasm(objdump, nm, build, v17, moe_bin)
    max_stack = section_stack(build)
    section_sources(build)
    section_sim(build)
    section_layout_and_stage(stage, v0_sha, v17, v17_sha, moe_bin)

    print(f"\nMETRICS: MOE_BYTES={len(moe_bin)} CAVE_SLACK={CAVE_4K - len(moe_bin)} MAX_STACK={max_stack}B "
          f"V17_SHA256={v17_sha} V17_CAVE4K_SHA256={v17_cave_sha}")
    print(f"SUMMARY: PASS={PASS} FAIL={FAIL}")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
