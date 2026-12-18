"""Pack-time n-gram hash tables of the DeepSeek V4.1 Flash 1214 engram (layers 1 and 14).

  python3 banz_dsv41_engram_tables.py --model MODEL_DIR --out DIR [--tokenizers-path DIR]

Writes DIR/engram_hash_tables.bin (read by banz/dsv41_engram.hpp) and DIR/engram_hash_tables.json (a summary).
The tables go next to engram_meta.json of the pack's engram folder.

- token_map: u32 per tokenizer id, the compressed id of the token's normalized text (first seen order), so tokens
  that normalize alike hash alike. Its size (the compressed vocab) must equal engram_compressed_vocab_size.
- multipliers: i64 [layers][max_ngram], odd, from numpy's default_rng seeded 10007 x layer id, bounded so a
  compressed id times a multiplier stays inside int64.
- primes: i64 [layers][max_ngram - 1][heads], each the next prime above engram_vocab_size - 1 not yet handed out.
- offsets: i64 [layers][(max_ngram - 1) x heads], each layer's running sum of its primes (its bucket ranges).
- pad: the compressed id of engram_pad_id.

The host python has no `tokenizers`; pass the vendored copy's parent folder with --tokenizers-path.
Binary layout (little endian): "BZEG0001", u32 version 1, layers, max_ngram, heads, vocab, compressed vocab,
i64 pad, u32 layer_ids[layers], u32 token_map[vocab], i64 multipliers, i64 primes, i64 offsets, then the host table
layout from engram_meta.json (u32 row_bytes, head_dim, name length, the file name, u64 offset and rows per layer),
then u32 crc32 of all bytes before it.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import zlib
from pathlib import Path

import numpy as np

SENTINEL = ""  # private use: a token that is exactly one space survives Strip
REPLACEMENT = "�"


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    f = 3
    while f * f <= n:
        if n % f == 0:
            return False
        f += 2
    return True


def bucket_primes(layers: int, ngram: int, heads: int, start: int) -> list[list[list[int]]]:
    """Per layer, per n-gram size, per head: the next unused prime above start - 1 (each search restarts there)."""
    seen: set[int] = set()
    out = []
    for _ in range(layers):
        per_size = []
        for _ in range(ngram - 1):
            sizes, cur = [], start - 1
            for _ in range(heads):
                cur += 1
                while not is_prime(cur) or cur in seen:
                    cur += 1
                seen.add(cur)
                sizes.append(cur)
            per_size.append(sizes)
        out.append(per_size)
    return out


def hash_multipliers(layer_ids: list[int], ngram: int, compressed_vocab: int) -> np.ndarray:
    bound = max(1, (np.iinfo(np.int64).max // compressed_vocab) // 2)
    rows = [np.random.default_rng(10007 * lid).integers(0, bound, size=(ngram,), dtype=np.int64) * 2 + 1
            for lid in layer_ids]
    return np.stack(rows)


def make_normalizer():
    from tokenizers import Regex, normalizers

    return normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), SENTINEL),
        normalizers.Strip(), normalizers.Replace(SENTINEL, " "),
    ])


def compressed_token_map(tokenizer_json: Path) -> tuple[list[int], int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_json))
    norm = make_normalizer()
    keys: dict[str, int] = {}
    lookup = []
    for tid in range(tok.get_vocab_size(with_added_tokens=True)):
        text = tok.decode([tid], skip_special_tokens=False)
        if REPLACEMENT in text:
            key = tok.id_to_token(tid)  # a partial UTF-8 byte token keys by its raw form
        else:
            key = norm.normalize_str(text) or text
        lookup.append(keys.setdefault(key, len(keys)))
    return lookup, len(keys)


def build(model_dir: Path) -> dict:
    cfg = json.loads((model_dir / "inference" / "config.json").read_text())
    layer_ids, ngram, heads = list(cfg["engram_layer_ids"]), cfg["engram_max_ngram_size"], cfg["engram_n_heads"]
    token_map, cvocab = compressed_token_map(model_dir / "tokenizer.json")
    if cvocab != cfg["engram_compressed_vocab_size"]:
        raise SystemExit(f"compressed vocab {cvocab} != config {cfg['engram_compressed_vocab_size']}: the tokenizer "
                         "or normalizer differs from training, every multiplier would change")
    primes = bucket_primes(len(layer_ids), ngram, heads, cfg["engram_vocab_size"])
    flat = [[p for size in layer for p in size] for layer in primes]
    offsets = [np.cumsum([0, *f[:-1]]).tolist() for f in flat]
    rows = [sum(f) for f in flat]
    if rows != list(cfg["engram_num_embeddings"]):
        raise SystemExit(f"bucket rows {rows} != config engram_num_embeddings {cfg['engram_num_embeddings']}")
    return {"layer_ids": layer_ids, "ngram": ngram, "heads": heads, "token_map": token_map, "cvocab": cvocab,
            "pad": token_map[cfg["engram_pad_id"]], "mult": hash_multipliers(layer_ids, ngram, cvocab),
            "primes": np.asarray(flat, dtype=np.int64), "offsets": np.asarray(offsets, dtype=np.int64),
            "rows": rows}


def table_layout(meta_path: Path, t: dict) -> dict:
    """The host table's file name, row bytes and per layer offset and rows, checked against the bucket rows."""
    meta = json.loads(meta_path.read_text())
    by_layer = {e["layer_id"]: e for e in meta["tables"]}
    layers = []
    for lid, rows in zip(t["layer_ids"], t["rows"]):
        e = by_layer.get(lid)
        if e is None or e["shape"] != [rows, meta["packed_row_bytes"]]:
            raise SystemExit(f"{meta_path}: layer {lid} table {e and e['shape']} != [{rows}, {meta['packed_row_bytes']}]")
        layers.append((e["offset"], rows))
    if meta["head_dim"] * (1 + 1 / 32) != meta["packed_row_bytes"]:
        raise SystemExit(f"{meta_path}: packed_row_bytes {meta['packed_row_bytes']} != head_dim x 33 / 32")
    return {"file": meta["host_table_file"], "row_bytes": meta["packed_row_bytes"], "head_dim": meta["head_dim"],
            "layers": layers}


def serialize(t: dict, layout: dict) -> bytes:
    head = b"BZEG0001" + struct.pack("<6Iq", 1, len(t["layer_ids"]), t["ngram"], t["heads"], len(t["token_map"]),
                                     t["cvocab"], t["pad"])
    name = layout["file"].encode()
    body = b"".join([np.asarray(t["layer_ids"], dtype="<u4").tobytes(), np.asarray(t["token_map"], dtype="<u4").tobytes(),
                     t["mult"].astype("<i8").tobytes(), t["primes"].astype("<i8").tobytes(),
                     t["offsets"].astype("<i8").tobytes(),
                     struct.pack("<3I", layout["row_bytes"], layout["head_dim"], len(name)), name,
                     b"".join(struct.pack("<2Q", off, rows) for off, rows in layout["layers"])])
    blob = head + body
    return blob + struct.pack("<I", zlib.crc32(blob) & 0xFFFFFFFF)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True, help="the pack's engram_meta.json (host table layout)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizers-path", type=Path, help="folder holding a vendored tokenizers package")
    a = ap.parse_args()
    if a.tokenizers_path:
        sys.path.insert(0, str(a.tokenizers_path))
    t = build(a.model)
    blob = serialize(t, table_layout(a.meta, t))
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "engram_hash_tables.bin").write_bytes(blob)
    summary = {"layer_ids": t["layer_ids"], "max_ngram": t["ngram"], "heads": t["heads"], "vocab": len(t["token_map"]),
               "compressed_vocab": t["cvocab"], "pad": t["pad"], "rows_per_layer": t["rows"],
               "multipliers": t["mult"].tolist(), "bytes": len(blob), "crc32": f"0x{zlib.crc32(blob[:-4]):08x}"}
    (a.out / "engram_hash_tables.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
