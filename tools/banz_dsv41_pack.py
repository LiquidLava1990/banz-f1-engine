"""DeepSeek V4.1 Flash 1214 load plan for banz_pack: an own module behind thin guarded hooks in banz_pack.py.

Rules are anchored regexes over full checkpoint names, kept in the spec's `deepseek_v41.sharding` block (the forge,
tools/banz_forge_layouts.py, copies DEFAULT_RULES from here). Every tensor must match exactly one rule; an unknown
name is an error, never a silent replicate or drop. Modes are banz_pack's own: rep, shard (axis 0 column / axis 1
row), ep_expert (owner = expert id % world, banz_pack's strided EP) and host_ram. Scales (`.scale`, F8_E8M0) split
with their weight and must stay whole 32 blocks per rank. The vision encoder (vision.*, aligner.*, image_*) is the
`sidecar` category: banz_pack excludes it from the rank files (spec sharding.rules.exclude_patterns) and the
sidecar_for_spec hook writes it byte for byte to the pack's vision/ sidecar (tools/dsv41_vision_sidecar.py), one copy
B8's weight_upload streams to a card only when the ViT runs there. Every MoE gate's bias_vl stays replicated. When the
engine runs the grouped output (dimensions.attention.o_lora_rank > 0: wo_a is a BF16 batched GEMM, plan F-2 item 1,
as model.py builds it in bfloat16) every wo_a is written BF16, convert.py's exact dequant (tools/dsv41_fp8.py), and
its scale leaves the rank files."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterable

ALIGN = 256  # banz_pack ALIGN: per tensor payload alignment inside a rank file
BLOCK = 32
EXPERT_STORAGES = ("fp4_e2m1", "fp8_e4m3_expanded", "native")
EXPAND_MODE = "dsv41_fp4_to_e4m3"
DEQUANT_MODE = "dsv41_fp8_block_to_bf16"
_DOUBLING = (EXPAND_MODE, DEQUANT_MODE)  # one E4M3 byte per FP4 value; two BF16 bytes per E4M3 value
_L = r"(?:layers|mtp)\.\d+"
_V = r"vision\.blocks\.\d+"
DEFAULT_RULES: dict[str, list[str]] = {
    "host_ram": [r"layers\.\d+\.engram\.embed\.(?:weight|scale)"],
    "ep_expert": [rf"{_L}\.ffn\.experts\.\d+\.w[123]\.(?:weight|scale)"],
    "column": [
        rf"{_L}\.attn\.(?:wq_b|wo_a|indexer\.wq_b)\.(?:weight|scale)", rf"{_L}\.attn\.attn_sink",
        r"layers\.\d+\.attn\.indexer\.weights_proj\.weight", rf"{_L}\.ffn\.shared_experts\.w[13]\.(?:weight|scale)",
        r"head\.weight",
    ],
    "row": [rf"{_L}\.attn\.wo_b\.(?:weight|scale)", rf"{_L}\.ffn\.shared_experts\.w2\.(?:weight|scale)"],
    "replicated": [
        r"embed\.weight", r"norm\.weight", rf"{_L}\.(?:attn_norm|ffn_norm)\.weight",
        rf"{_L}\.attn\.(?:wq_a|wkv)\.(?:weight|scale)", rf"{_L}\.attn\.(?:q_norm|kv_norm)\.weight",
        r"layers\.\d+\.attn\.compressor\.(?:wkv|wgate|norm)\.weight", r"layers\.\d+\.attn\.indexer\.(?:wk|k_norm)\.weight",
        rf"{_L}\.ffn\.gate\.(?:weight|bias|bias_vl)", rf"{_L}\.hc_(?:attn|ffn)_(?:fn|base|scale)",
        r"layers\.\d+\.engram\.(?:wkv\.(?:weight|scale)|q_weight|k_weight)",
        r"mtp\.\d+\.(?:main_proj\.(?:weight|scale)|main_norm\.weight|norm\.weight|markov_head\.(?:embed|head)\.weight"
        r"|confidence_head\.proj\.weight)",
    ],
    "sidecar": [  # the vision encoder: excluded from the rank files, written to the pack's vision/ sidecar
        rf"{_V}\.(?:norm[12]\.weight|attn\.(?:wqkv|wo)\.(?:weight|bias)|mlp\.w[12]\.weight)",
        r"vision\.(?:norm\.weight|patch_embed\.proj\.(?:weight|bias))", r"aligner\.w[12]\.(?:weight|bias)",
        r"image_(?:start|end|newline)",
    ],
}
_EXPERT = re.compile(rf"({_L})\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)")
_WO_A = re.compile(rf"{_L}\.attn\.wo_a\.(weight|scale)")
_MODES = {"column": ("shard", 0), "row": ("shard", 1), "replicated": ("rep", -1)}


def is_dsv41_spec(spec: Any) -> bool:
    return isinstance(spec, dict) and isinstance(spec.get("deepseek_v41"), dict)


def compile_rules(spec: dict[str, Any]) -> dict[str, list[re.Pattern[str]]]:
    rules = spec.get("deepseek_v41", {}).get("sharding", {}).get("rules")
    if not isinstance(rules, dict) or set(rules) != set(DEFAULT_RULES):
        raise ValueError("spec deepseek_v41.sharding.rules must list exactly: " + ", ".join(DEFAULT_RULES))
    return {cat: [re.compile(p) for p in pats] for cat, pats in rules.items()}


def classify(name: str, rules: dict[str, list[re.Pattern[str]]]) -> str:
    hits = [cat for cat, pats in rules.items() if any(p.fullmatch(name) for p in pats)]
    if len(hits) != 1:
        raise KeyError(f"1214 tensor {name!r} matches {hits or 'no rule'}; fix deepseek_v41.sharding.rules in the spec")
    return hits[0]


def expert_id(name: str) -> int | None:
    m = _EXPERT.fullmatch(name)
    return int(m.group(2)) if m else None


def wo_a_in_bf16(spec: dict[str, Any]) -> bool:
    """True when the engine runs the grouped output (dimensions.attention.o_lora_rank > 0): its wo_a is a BF16
    batched GEMM (plan F-2 item 1), model.py builds wo_a in bfloat16 and convert.py dequantizes it."""
    att = (spec.get("dimensions") or {}).get("attention") or {}
    return int(att.get("o_lora_rank", 0) or 0) > 0


def expert_storage(spec: dict[str, Any]) -> str:
    storage = str(spec["deepseek_v41"].get("experts", {}).get("storage", "fp4_e2m1"))
    if storage not in EXPERT_STORAGES:
        raise ValueError(f"deepseek_v41.experts.storage {storage!r} is not one of {EXPERT_STORAGES}")
    return storage


def _mode_axis(cat: str, name: str, ep: bool) -> tuple[str, int]:
    if cat == "ep_expert":
        if ep:
            return "ep_expert", int(expert_id(name))  # banz_pack keeps the expert id in `axis`
        return ("shard", 1) if _EXPERT.fullmatch(name).group(3) == "w2" else ("shard", 0)
    return _MODES[cat]


def _sibling(name: str) -> str:
    return name[: -len("weight")] + "scale" if name.endswith(".weight") else name[: -len("scale")] + "weight"


def _check_split(item: dict[str, Any], by_name: dict[str, dict[str, Any]], world: int) -> None:
    """A split must be even and keep whole 32 blocks per rank for every quantized weight and its scale."""
    name, axis, shape = item["name"], item["axis"], item["shape"]
    if shape[axis] % world:
        raise ValueError(f"{name}: dim {axis} = {shape[axis]} does not split over {world} ranks")
    weight = item if not name.endswith(".scale") else by_name.get(_sibling(name))
    if weight is None or weight["dtype"] not in ("F8_E4M3", "I8") or _sibling(weight["name"]) not in by_name:
        return
    per_rank = weight["shape"][axis] // world * (2 if weight["dtype"] == "I8" and axis == 1 else 1)
    blocked = weight["dtype"] == "F8_E4M3" or axis == 1  # FP4 scales are per row, blocked only along K
    if blocked and per_rank % BLOCK:
        raise ValueError(f"{name}: {per_rank} values per rank along dim {axis} is not whole {BLOCK} blocks at TP{world}")


def _check_experts(tensors: list[dict[str, Any]], spec: dict[str, Any], world: int, ep: bool) -> None:
    """Expert ids stay inside the spec's routed counts, and EP needs whole experts per rank (strided owner)."""
    routed = spec["deepseek_v41"]["experts"]["routed"]
    for kind, count in routed.items():
        if ep and count % world:
            raise ValueError(f"{count} {kind} experts do not split over {world} EP ranks")
    for t in tensors:
        m = _EXPERT.fullmatch(t["name"])
        if m and int(m.group(2)) >= routed[m.group(1).split(".")[0]]:
            raise ValueError(f"{t['name']}: expert id beyond deepseek_v41.experts.routed")


def classify_all(tensors: list[dict[str, Any]], spec: dict[str, Any]) -> list[str]:
    """One rule category per tensor, input order kept (world independent, so measured() classifies once)."""
    rules = compile_rules(spec)
    return [classify(t["name"], rules) for t in tensors]


def _place(t: dict[str, Any], cat: str, by_name: dict[str, dict[str, Any]], world: int, ep: bool,
           storage: str) -> dict[str, Any]:
    item = dict(t)
    item["mode"], item["axis"] = _mode_axis(cat, t["name"], ep)
    if item["mode"] == "shard":
        _check_split(item, by_name, world)
    if storage == "fp8_e4m3_expanded" and cat == "ep_expert" and t["dtype"] == "I8":
        item["out_dtype"], item["transpose_mode"] = "F8_E4M3", EXPAND_MODE
    return item


def place_plan(tensors: list[dict[str, Any]], cats: list[str], spec: dict[str, Any], world_size: int, ep: bool):
    """(hbm_plan, host_tensors) for already classified tensors; nothing is dropped."""
    storage = expert_storage(spec)
    by_name = {t["name"]: t for t in tensors}
    _check_experts(tensors, spec, world_size, ep)
    plan: list[dict[str, Any]] = []
    host: list[dict[str, Any]] = []
    for t, cat in zip(tensors, cats):
        if cat == "sidecar":
            raise ValueError(f"{t['name']} belongs in the pack's vision/ sidecar, never a rank file: the spec's "
                             "sharding.rules.exclude_patterns must exclude it (rerun forge/run_forge.sh)")
        if cat == "host_ram":
            host.append(t)
        else:
            plan.append(_place(t, cat, by_name, world_size, ep, storage))
    return (fold_wo_a_scales(plan) if wo_a_in_bf16(spec) else plan), host


def _is_wo_a(item: dict[str, Any], part: str) -> bool:
    m = _WO_A.fullmatch(item["name"])
    return bool(m) and m.group(1) == part


def _dequant_item(item: dict[str, Any], scales: dict[str, dict[str, Any]]) -> dict[str, Any]:
    scale = scales.get(_sibling(item["name"]))
    if scale is None or item["dtype"] != "F8_E4M3" or (scale["mode"], scale["axis"]) != (item["mode"], item["axis"]):
        raise ValueError(f"{item['name']}: a BF16 wo_a needs its F8_E4M3 weight and its F8_E8M0 scale, split alike")
    return dict(item, out_dtype="BF16", transpose_mode=DEQUANT_MODE, dsv41_scale=scale)


def fold_wo_a_scales(plan: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Each wo_a weight carries its placed scale and is written BF16 (dequant_local); the scale leaves the rank
    files. A scale whose weight is not in the plan, or a weight without its scale, is refused, never dropped."""
    scales = {it["name"]: it for it in plan if _is_wo_a(it, "scale")}
    out: list[dict[str, Any]] = []
    for it in plan:
        if _is_wo_a(it, "weight"):
            out.append(_dequant_item(it, scales))
        elif it["name"] not in scales:
            out.append(it)
    orphans = sorted(set(scales) - {it["dsv41_scale"]["name"] for it in out if "dsv41_scale" in it})
    if orphans:
        raise ValueError(f"wo_a scales without their weight in the plan: {orphans[:3]}")
    return out


def dequant_local(open_files: dict[Path, Any], item: dict[str, Any], raw_shape: list[int], raw_nbytes: int,
                  rank: int, world_size: int) -> Any:
    """banz_pack writer hook: this rank's slice of a wo_a weight as BF16 bits, dequantized with the same rows of its
    scale (both column shards of whole 32-row blocks; tools/dsv41_fp8.py refuses anything inexact)."""
    import numpy as np

    import banz_pack  # here, not at import: banz_pack imports this module through its hooks
    import dsv41_fp8

    scale = item["dsv41_scale"]
    local = banz_pack._local_raw_shape_and_bytes(scale, rank, world_size)
    if local is None:
        raise ValueError(f"{scale['name']}: rank {rank} holds no slice of the scale {item['name']} needs")
    w = np.frombuffer(banz_pack._read_local_slice_bytes(open_files, item, raw_nbytes, rank, world_size), np.uint8)
    s = np.frombuffer(banz_pack._read_local_slice_bytes(open_files, scale, local[1], rank, world_size), np.uint8)
    return dsv41_fp8.dequant_blocks_bf16(w.reshape(raw_shape), s.reshape(local[0]))


def build_dsv41_plan(tensors: list[dict[str, Any]], spec: dict[str, Any], world_size: int, ep: bool):
    """(hbm_plan, host_tensors) in banz_pack's item format, input order kept."""
    return place_plan(tensors, classify_all(tensors, spec), spec, world_size, ep)


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def item_bytes(it: dict[str, Any], world: int) -> tuple[int | None, int]:
    """(owner rank, or None when every rank holds a part, and the 256 B aligned bytes each holder stores) of one
    plan item in banz_pack's rank file layout."""
    nbytes = it["src_nbytes"] * (2 if it.get("transpose_mode") in _DOUBLING else 1)
    if it["mode"] == "ep_expert":
        return it["axis"] % world, _align(nbytes)
    return None, _align(nbytes // world if it["mode"] == "shard" else nbytes)


def rank_totals(plan: list[dict[str, Any]], world: int) -> list[int]:
    """HBM payload bytes of every rank file in one pass (banz_pack layout: every tensor 256 B aligned)."""
    owned, common = [0] * world, 0
    for it in plan:
        owner, nbytes = item_bytes(it, world)
        if owner is None:
            common += nbytes
        else:
            owned[owner] += nbytes
    return [own + common for own in owned]


def rank_bytes(plan: list[dict[str, Any]], rank: int, world: int) -> int:
    """HBM bytes of one rank file's payload."""
    return rank_totals(plan, world)[rank]


def measured_pack(model_dir: Path, spec: dict[str, Any], worlds: Iterable[int], ep: bool = True) -> dict[str, Any]:
    """A real pack of `model_dir` from shard headers only (no tensor bytes read): `rank_totals` {world: per rank HBM
    bytes, None for a world the plan cannot split evenly} and `sidecar_bytes` (the excluded vision encoder)."""
    import banz_pack  # here, not at import: banz_pack imports this module through its hooks

    _, tensors = banz_pack.scan_model(Path(model_dir))
    tensors, dropped = banz_pack.filter_excluded_tensors(tensors, banz_pack.resolve_exclude_patterns(spec))
    cats = classify_all(tensors, spec)
    out: dict[int, list[int] | None] = {}
    for world in worlds:
        try:
            plan, _ = place_plan(tensors, cats, spec, world, ep)
        except ValueError:
            out[world] = None
            continue
        out[world] = rank_totals(plan, world)
    return {"rank_totals": out, "sidecar_bytes": sum(int(t["src_nbytes"]) for t in dropped)}


def measured_rank_totals(model_dir: Path, spec: dict[str, Any], worlds: Iterable[int], ep: bool = True):
    """{world: per rank HBM bytes} of a real pack of `model_dir` (see measured_pack)."""
    return measured_pack(model_dir, spec, worlds, ep)["rank_totals"]


def refuse_foreign_transforms(spec: Any, **flags: bool) -> None:
    """banz_pack's OCP shift, MoE pre-transpose, dense quant and GDN upcast assume other checkpoints' formats."""
    if not is_dsv41_spec(spec):
        return None
    on = [name for name, value in flags.items() if value]
    if on:
        raise ValueError(f"DeepSeek V4.1 packs refuse {', '.join(on)}: those transforms assume F32 128-block scales")
    return None


def link_shared_engram(out_dir: Path, host_tensors: list[dict[str, Any]], spec: dict[str, Any]) -> dict[str, Any]:
    """Point the pack at the host's one shared engram table (tools/dsv41_engram.py build) instead of copying it."""
    if not host_tensors:
        return {"enabled": False, "host_table_file": "", "total_bytes": 0, "tables": []}
    cfg = spec["deepseek_v41"]["engram"]["host_table"]
    shared = Path(cfg["dir"])
    table, meta_path = shared / cfg["file"], shared / "engram_meta.json"
    if not table.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"no shared engram table in {shared}; run tools/dsv41_engram.py build --out {shared} first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    want = sorted((t["name"], t["dtype"], list(t["shape"])) for t in host_tensors)
    if sorted(map(tuple, meta["sources"])) != [tuple(w) for w in want] or table.stat().st_size != meta["total_bytes"]:
        raise ValueError(f"{table} does not match this checkpoint's engram tensors; rebuild it with dsv41_engram.py build")
    link = Path(out_dir) / meta["host_table_file"]
    if link.is_symlink() or link.exists():
        link.unlink()
    link.symlink_to(table.resolve())
    return meta
