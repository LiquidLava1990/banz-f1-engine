#!/usr/bin/env python3
"""Deterministic binary patcher for fw_v1.7 "ARC Turbo" MME Engine ARC FW (fw_v1.6 F5 + F1 + F4 plus
T1 cached CQ4 CI, T2 pow2 stride fast path, T3 register-resident CQ4 producer).
Strictly CPU-only: NEVER overwrites production /mnt/fastmodels/banz-f1/build!
"""
import argparse
import hashlib
import pathlib
import shutil
import struct
import sys

EXPECTED_SIZE = 294956
DCCM_OFF = 0x2c
HBM_OFF  = 0x802c
CAVE_OFF = 0x06000
CAVE_4K  = 0x01000  # Strict 4 KiB code cave digest budget (0x06000..0x07000)

# Exact stock bytes at HBM[0x0588a..0x05892]:
#   4000588a: 0969 0210  breq.nt r1,0x8,0x400058f0
#   4000588e: 7534       cmp_s r1,5
#   40005890: f4b2       bne_s 0x400059f4
STOCK_V1_HOOK_ORIG = bytes.fromhex("690910023475b2f4")
STOCK_V0_PTR_ORIG  = 0x4000480c
STOCK_SHA256       = "c9627ff988010ab66f00cb0a20516208ca3e10019c9a96abeae276a38b9a3722"
CAVE_VA            = 0x40006000


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_inputs(build: pathlib.Path, stock_path: pathlib.Path) -> tuple[bytes, bytes, bytes, bytes]:
    stock = stock_path.read_bytes()
    if len(stock) != EXPECTED_SIZE:
        raise RuntimeError(f"Unexpected stock size {len(stock)} != {EXPECTED_SIZE} ({stock_path})")
    stock_sha = sha256_bytes(stock)
    if stock_sha != STOCK_SHA256:
        raise RuntimeError(f"Unexpected stock SHA-256 {stock_sha} != {STOCK_SHA256} ({stock_path})")
    tramp_bin = (build / "trampoline.bin").read_bytes()
    moe_bin   = (build / "banz_moe.bin").read_bytes()
    hook_bin  = (build / "hook_j40006000.bin").read_bytes()
    if len(hook_bin) != 8:
        raise RuntimeError(f"Expected 8B hook_j40006000.bin, got {len(hook_bin)}")
    if len(tramp_bin) == 0 or len(tramp_bin) > CAVE_4K:
        raise RuntimeError(f"Invalid trampoline.bin size {len(tramp_bin)}")
    if len(moe_bin) == 0 or len(moe_bin) > CAVE_4K:
        raise RuntimeError(f"Invalid banz_moe.bin size {len(moe_bin)} (must be <= {CAVE_4K} B!)")
    if any(b != 0 for b in stock[HBM_OFF + CAVE_OFF : HBM_OFF + CAVE_OFF + CAVE_4K]):
        raise RuntimeError("Stock 4 KiB code cave is not zero-padded!")
    return stock, tramp_bin, moe_bin, hook_bin


def build_variants(stock: bytes, tramp_bin: bytes, moe_bin: bytes, hook_bin: bytes) -> tuple[bytes, bytes]:
    # Variant 0: patch DCCM[0x0205c] -> 0x40006000 + copy trampoline.bin to HBM+0x06000.
    orig_v0_ptr = struct.unpack_from("<I", stock, DCCM_OFF + 0x0205c)[0]
    if orig_v0_ptr != STOCK_V0_PTR_ORIG:
        raise RuntimeError(f"Stock DCCM[0x0205c] = 0x{orig_v0_ptr:08x} != 0x{STOCK_V0_PTR_ORIG:08x}")
    v0 = bytearray(stock)
    struct.pack_into("<I", v0, DCCM_OFF + 0x0205c, CAVE_VA)
    v0[HBM_OFF + CAVE_OFF : HBM_OFF + CAVE_OFF + len(tramp_bin)] = tramp_bin

    # Variant 1.7: patch HBM[0x0588a..0x05892] -> j 0x40006000 + copy banz_moe.bin to HBM+0x06000.
    orig_v1_hook = stock[HBM_OFF + 0x0588a : HBM_OFF + 0x05892]
    if orig_v1_hook != STOCK_V1_HOOK_ORIG:
        raise RuntimeError(f"Stock HBM[0x0588a..0x05892] mismatch: {orig_v1_hook.hex()}")
    v1 = bytearray(stock)
    v1[HBM_OFF + 0x0588a : HBM_OFF + 0x05892] = hook_bin
    v1[HBM_OFF + CAVE_OFF : HBM_OFF + CAVE_OFF + len(moe_bin)] = moe_bin
    return bytes(v0), bytes(v1)


def stage_variants(build: pathlib.Path, stage: pathlib.Path, v0_bytes: bytes, v1_bytes: bytes) -> None:
    (build / "eng_mme_cmpt_trampoline.bin").write_bytes(v0_bytes)
    (build / "eng_mme_cmpt_banz_moe_v17.bin").write_bytes(v1_bytes)
    for root in (build, stage):
        for tag, data in [("fw_v0", v0_bytes), ("fw_v17", v1_bytes)]:
            d = root / tag
            d.mkdir(parents=True, exist_ok=True)
            for p in list(d.iterdir()):
                if p.name != "eng_mme_cmpt.bin":
                    if p.is_dir() and not p.is_symlink():
                        shutil.rmtree(p)
                    else:
                        p.unlink()
            (d / "eng_mme_cmpt.bin").write_bytes(data)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default="/mnt/data2/Deletable Test/gemini/fw_v17_build")
    ap.add_argument("--stage", default="/mnt/data2/Deletable Test/gemini/fw_v17_stage")
    ap.add_argument("--stock", default="")
    args = ap.parse_args()

    build = pathlib.Path(args.build)
    stage = pathlib.Path(args.stage)
    stock_path = pathlib.Path(args.stock) if args.stock else (build / "stock_eng_mme_cmpt.bin")

    stock, tramp_bin, moe_bin, hook_bin = load_inputs(build, stock_path)
    v0_bytes, v1_bytes = build_variants(stock, tramp_bin, moe_bin, hook_bin)
    stage_variants(build, stage, v0_bytes, v1_bytes)

    v1_cave4k = v1_bytes[HBM_OFF + CAVE_OFF : HBM_OFF + CAVE_OFF + CAVE_4K]
    print(f"STOCK_SHA256={sha256_bytes(stock)}")
    print(f"V0_SHA256={sha256_bytes(v0_bytes)}")
    print(f"V17_SHA256={sha256_bytes(v1_bytes)}")
    print(f"V17_CAVE4K_SHA256={sha256_bytes(v1_cave4k)}")
    print(f"BANZ_MOE_BIN_SHA256={sha256_bytes(moe_bin)}")
    print(f"TRAMP_BYTES={len(tramp_bin)} MOE_BYTES={len(moe_bin)}")
    print(f"V17_CAVE_FP16={moe_bin[:16].hex()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
