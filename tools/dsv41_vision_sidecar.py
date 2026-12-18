"""DeepSeek V4.1 Flash 1214 vision encoder as the pack's vision/ sidecar: an own module behind the thin
`sidecar_for_spec` hook in banz_pack.py.

banz_pack excludes the 266 vision, aligner and image tensors from the rank files (spec `sharding.rules.exclude_patterns`,
counted in manifest.json) and hands them here. The sidecar is the format B8's weight_upload streams
(`sidecar_dirs = {pack + "/vision"}`) and B6 shipped for Qwen: weights.bf16 holds the checkpoint bytes unchanged, each
tensor 256 B aligned, and manifest.tsv rows `name<TAB>offset_elements<TAB>numel<TAB>d0,d1,...` use the names B5's C++
encoder binds (b5_vision/ref/ds_ref.py generic_name). source_names.tsv maps them back to the checkpoint names, vit.cfg
carries B5's encoder keys, SHA256SUMS covers the other four files. One copy serves every rank; the 43 MoE gate bias_vl
tensors stay in the rank files.
Use: dsv41_vision_sidecar.py verify --pack PACK --model MODEL_DIR --spec SPEC"""
from __future__ import annotations

import hashlib
import math
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from banz_forge_layouts import SIDECAR_DIR  # the folder name the spec's vision block and B8's sidecar_dirs use

DATA, MANIFEST, NAMES, CONFIG, SUMS = "weights.bf16", "manifest.tsv", "source_names.tsv", "vit.cfg", "SHA256SUMS"
ALIGN = 256
_TOP = {"vision.patch_embed.proj.weight": "patch.w", "vision.patch_embed.proj.bias": "patch.b",
        "vision.norm.weight": "post.w", "aligner.w1.weight": "proj1.w", "aligner.w1.bias": "proj1.b",
        "aligner.w2.weight": "proj2.w", "aligner.w2.bias": "proj2.b", "image_start": "img.start",
        "image_end": "img.end", "image_newline": "img.newline"}
_BLOCK = {"norm1.weight": "n1.w", "norm2.weight": "n2.w", "attn.wqkv.weight": "qkv.w", "attn.wqkv.bias": "qkv.b",
          "attn.wo.weight": "o.w", "attn.wo.bias": "o.b", "mlp.w1.weight": "fc1.w", "mlp.w2.weight": "fc2.w"}
# DeepSeek ViT constants B5's encoder config carries beside the checkpoint's vision_config (ds_ref.py deepseek_cfg).
VIT_FIXED = {"channels": 3, "eps": 1e-06, "norm": "rms", "mlp": "swiglu"}
VIT_KEYS = ("layers", "dim", "heads", "inter", "patch", "channels", "merge", "lm_dim", "rope_theta", "eps", "norm", "mlp")


def vit_name(name: str) -> str:
    """The name B5's encoder binds for a checkpoint vision, aligner or image tensor."""
    if name in _TOP:
        return _TOP[name]
    parts = name.split(".")
    sub = _BLOCK.get(".".join(parts[3:])) if parts[:2] == ["vision", "blocks"] and len(parts) > 3 else None
    if sub is None or not parts[2].isdigit():
        raise ValueError(f"{name} is not a vision encoder tensor B5's encoder binds, so it cannot go to the vision/ "
                         "sidecar; fix the spec's sharding.rules.exclude_patterns")
    return f"blk.{parts[2]}.{sub}"


def vit_cfg(spec: dict[str, Any]) -> dict[str, Any]:
    """vit.cfg in B5's keys and order, from the spec's vision block."""
    merged = {**spec["vision"], **VIT_FIXED}
    return {key: merged[key] for key in VIT_KEYS}


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def _layout(tensors: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Rows sorted by encoder name, each at a 256 B aligned element offset; refuses non BF16 and duplicate names."""
    bad = [t["name"] for t in tensors if t["dtype"] != "BF16" or math.prod(t["shape"]) * 2 != int(t["src_nbytes"])]
    if bad:
        raise ValueError(f"the vision/ sidecar holds BF16 tensors only (weights.bf16); not BF16 or wrong size: {bad[:3]}")
    named = sorted(((vit_name(t["name"]), t) for t in tensors), key=lambda pair: pair[0])
    if len({name for name, _ in named}) != len(named):
        raise ValueError("two checkpoint tensors map to one encoder name in the vision/ sidecar")
    rows, cursor = [], 0
    for name, src in named:
        cursor = _align(cursor)
        rows.append({"name": name, "src": src, "offset": cursor // 2})
        cursor += int(src["src_nbytes"])
    return rows


def _source_bytes(t: dict[str, Any]) -> bytes:
    with open(t["file"], "rb") as f:
        f.seek(int(t["src_offset"]))
        data = f.read(int(t["src_nbytes"]))
    if len(data) != int(t["src_nbytes"]):
        raise OSError(f"{t['file']} ends inside {t['name']}")
    return data


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def _write_files(side: Path, rows: list[dict[str, Any]], spec: dict[str, Any]) -> int:
    """weights.bf16, manifest.tsv, source_names.tsv, vit.cfg, then SHA256SUMS over those four; returns data bytes."""
    with (side / DATA).open("wb") as out:
        for r in rows:
            out.seek(r["offset"] * 2)
            out.write(_source_bytes(r["src"]))
        size = out.tell()
    shapes = [",".join(str(d) for d in r["src"]["shape"]) for r in rows]
    (side / MANIFEST).write_text("".join(f"{r['name']}\t{r['offset']}\t{int(r['src']['src_nbytes']) // 2}\t{s}\n"
                                         for r, s in zip(rows, shapes)), encoding="utf-8")
    (side / NAMES).write_text("".join(f"{r['name']}\t{r['src']['name']}\n" for r in rows), encoding="utf-8")
    (side / CONFIG).write_text("".join(f"{k}={v}\n" for k, v in vit_cfg(spec).items()), encoding="utf-8")
    (side / SUMS).write_text("".join(f"{_sha256(side / f)}  {f}\n" for f in (DATA, MANIFEST, NAMES, CONFIG)),
                             encoding="utf-8")
    return size


def write_vision_sidecar(out_dir: Path, dropped: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, int]:
    """Write `out_dir`/vision from the tensors banz_pack excluded. Anything that is not a BF16 encoder tensor is
    refused before a byte is written, so nothing excluded is lost; the folder appears whole or not at all."""
    if not dropped:
        return {"tensors": 0, "payload_bytes": 0, "file_bytes": 0}
    rows = _layout(dropped)
    final = Path(out_dir) / SIDECAR_DIR
    tmp = final.with_name(SIDECAR_DIR + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    size = _write_files(tmp, rows, spec)
    shutil.rmtree(final, ignore_errors=True)
    os.replace(tmp, final)
    return {"tensors": len(rows), "payload_bytes": sum(int(r["src"]["src_nbytes"]) for r in rows), "file_bytes": size}


def read_sidecar(pack_dir: Path) -> dict[str, tuple[int, int, list[int]]]:
    """{checkpoint name: (byte offset in weights.bf16, bytes, shape)}; empty when the pack has no sidecar."""
    side = Path(pack_dir) / SIDECAR_DIR
    if not (side / MANIFEST).is_file():
        return {}
    source = dict(ln.split("\t") for ln in (side / NAMES).read_text(encoding="utf-8").splitlines() if ln)
    out: dict[str, tuple[int, int, list[int]]] = {}
    for line in (side / MANIFEST).read_text(encoding="utf-8").splitlines():
        if line:
            name, off, numel, shape = line.split("\t")
            out[source[name]] = (int(off) * 2, int(numel) * 2, [int(d) for d in shape.split(",")])
    return out


def sidecar_bytes(pack_dir: Path, side: dict[str, tuple[int, int, list[int]]], name: str) -> bytes:
    off, nbytes, _ = side[name]
    with (Path(pack_dir) / SIDECAR_DIR / DATA).open("rb") as f:
        f.seek(off)
        return f.read(nbytes)


def _check_sums(side: Path) -> None:
    for line in (side / SUMS).read_text(encoding="utf-8").splitlines():
        digest, fname = line.split("  ", 1)
        if _sha256(side / fname) != digest:
            raise ValueError(f"SHA256 mismatch for {side / fname}")


def verify_vision_sidecar(pack_dir: Path, tensors: list[dict[str, Any]], spec: dict[str, Any]) -> int:
    """The sidecar holds exactly the sidecar-rule tensors of `tensors`, byte for byte, and its SHA256SUMS hold;
    returns how many tensors were compared."""
    import banz_dsv41_pack as pk

    _check_sums(Path(pack_dir) / SIDECAR_DIR)
    rules, held = pk.compile_rules(spec), read_sidecar(pack_dir)
    want = {t["name"]: t for t in tensors if pk.classify(t["name"], rules) == "sidecar"}
    missing, extra = sorted(set(want) - set(held)), sorted(set(held) - set(want))
    if missing or extra:
        raise ValueError(f"vision/ sidecar of {pack_dir} lacks {missing[:5]} and holds extra {extra[:5]}")
    for name, t in want.items():
        if held[name][2] != list(t["shape"]) or sidecar_bytes(pack_dir, held, name) != _source_bytes(t):
            raise ValueError(f"{name} in the vision/ sidecar differs from the checkpoint")
    return len(want)


def main(argv: list[str] | None = None) -> int:
    """verify --pack PACK --model MODEL_DIR --spec SPEC: the pack's vision/ sidecar against the checkpoint."""
    import argparse

    import banz_forge_layouts
    import banz_pack

    ap = argparse.ArgumentParser(description="DeepSeek V4.1 vision/ sidecar check")
    p = ap.add_subparsers(dest="cmd", required=True).add_parser("verify")
    for flag in ("--pack", "--model", "--spec"):
        p.add_argument(flag, required=True)
    a = ap.parse_args(argv)
    spec = banz_forge_layouts.load_spec(Path(a.spec))
    try:
        count = verify_vision_sidecar(Path(a.pack), banz_pack.scan_model(Path(a.model))[1], spec)
    except ValueError as exc:
        print(f"VISION_SIDECAR_FAIL {exc}")
        return 1
    print(f"VISION_SIDECAR_OK {count} tensors in {Path(a.pack) / SIDECAR_DIR} equal {a.model} byte for byte")
    return 0


if __name__ == "__main__":
    sys.exit(main())
