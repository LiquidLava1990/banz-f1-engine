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
import importlib.abc
import importlib.util
import math
import os
import struct
import sys

import torch

SEQLEN = 1048576
ROTARY_DIM = 64
FACTOR, BETA_FAST, BETA_SLOW = 16.0, 32, 1
CLASSES = (("window", 0, 10000.0), ("compressed", 65536, 160000.0))
POSITIONS = (0, 1, 2, 7, 100, 4095, 65535, 65536, SEQLEN - 1)
_DISALLOWED_CALLS = frozenset(
    {"eval", "exec", "compile", "__import__", "open", "input", "getattr", "setattr", "delattr", "globals", "locals", "vars"}
)


class _IsolatedFunctionLoader(importlib.abc.SourceLoader):
    """In-memory SourceLoader that imports only the validated function snippet."""

    def __init__(self, filename: str, source_text: str) -> None:
        self._filename = filename
        self._data = source_text.encode("utf-8")

    def get_filename(self, fullname: str) -> str:
        return self._filename

    def get_data(self, path: str) -> bytes:
        return self._data


def _validate_pure_rope_ast(func_node: ast.FunctionDef, path: str) -> None:
    """Reject imports or dynamic-execution calls inside the extracted RoPE helper."""
    for sub in ast.walk(func_node):
        if isinstance(sub, (ast.Import, ast.ImportFrom)):
            raise SystemExit(f"{path}: unexpected import inside precompute_freqs_cis")
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in _DISALLOWED_CALLS:
            raise SystemExit(f"{path}: disallowed call '{sub.func.id}' inside precompute_freqs_cis")


def load_reference(path: str):
    """model.py's precompute_freqs_cis alone, loaded as an isolated in-memory module."""
    resolved = os.path.realpath(path)
    with open(resolved, encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source, filename=resolved)
    node = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "precompute_freqs_cis"), None)
    if node is None:
        raise SystemExit(f"{resolved}: no precompute_freqs_cis; pass the 1214's inference/model.py")
    _validate_pure_rope_ast(node, resolved)
    segment = ast.get_source_segment(source, node)
    if not segment:
        lines = source.splitlines(keepends=True)
        segment = "".join(lines[node.lineno - 1 : node.end_lineno])
    mod_source = "import functools\nimport math\nimport torch\nlru_cache = functools.lru_cache\n\n" + segment + "\n"
    loader = _IsolatedFunctionLoader(resolved, mod_source)
    spec = importlib.util.spec_from_loader("_dsv41_rope_ref_isolated", loader)
    if spec is None or spec.loader is None:
        raise SystemExit(f"{resolved}: failed to construct module spec")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.precompute_freqs_cis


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
