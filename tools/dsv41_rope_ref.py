"""Reference RoPE values of the DeepSeek V4.1 1214 from model.py, for engine/tests/test_rope_table.cpp.

Use: python3 -I tools/dsv41_rope_ref.py MODEL_PY > engine/tests/rope_1214_ref.txt
MODEL_PY is the 1214's inference/model.py. Only its precompute_freqs_cis runs (found by name; nothing else of
model.py is imported), at the inference config's values: the window class (rope_theta 10,000, no YaRN) and the
compressed class (compress_rope_theta 160,000, YaRN rope_factor 16 over original_seq_len 65,536, beta 32 and 1),
64 rotary dims, 1,048,576 positions. stdout: one line per class with the 32 FP32 frequencies, then the cos and
sin of every pair at each sampled position, all as FP32 bit patterns.
"""
import ast
import functools
import math
import struct
import sys

import torch

SEQLEN = 1048576
ROTARY_DIM = 64
FACTOR, BETA_FAST, BETA_SLOW = 16.0, 32, 1
CLASSES = (("window", 0, 10000.0), ("compressed", 65536, 160000.0))
POSITIONS = (0, 1, 2, 7, 100, 4095, 65535, 65536, SEQLEN - 1)


def load_reference(path: str):
    """model.py's precompute_freqs_cis alone, compiled from its source."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "precompute_freqs_cis"), None)
    if node is None:
        raise SystemExit(f"{path}: no precompute_freqs_cis; pass the 1214's inference/model.py")
    namespace = {"torch": torch, "math": math, "lru_cache": functools.lru_cache}
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), namespace)
    return namespace["precompute_freqs_cis"]


def hex_bits(values) -> str:
    return " ".join(f"0x{struct.unpack('<I', struct.pack('<f', v))[0]:08x}" for v in values)


def emit_class(fn, name: str, original_seq_len: int, base: float) -> None:
    """The frequencies are row 1 of the angles model.py hands to torch.polar (position 1 times each frequency)."""
    angles = []
    polar = torch.polar
    torch.polar = lambda a, f: (angles.append(f), polar(a, f))[1]
    try:
        cis = fn(ROTARY_DIM, SEQLEN, original_seq_len, base, FACTOR, BETA_FAST, BETA_SLOW)
    finally:
        torch.polar = polar
    print(f"{name} freqs {hex_bits(angles[0][1].tolist())}")
    for p in POSITIONS:
        print(f"{name} pos {p} cos {hex_bits(cis[p].real.tolist())}")
        print(f"{name} pos {p} sin {hex_bits(cis[p].imag.tolist())}")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    fn = load_reference(sys.argv[1])
    for name, original_seq_len, base in CLASSES:
        emit_class(fn, name, original_seq_len, base)
    return 0


if __name__ == "__main__":
    sys.exit(main())
