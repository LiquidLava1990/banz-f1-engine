"""Forge layouts: what the V1 forge (tools/banz_forge.py) misreads on checkpoints like DeepSeek V4.1 Flash 1214,
each detected from config.json keys and the safetensors index, never from a model name.

1. FP4 experts beside FP8 dense weights (`quantization_config.expert_dtype`).
2. The compressed latent KV layout: per layer `compress_ratios`, KV and index source layers, one latent KV head,
   window-only layers, the candidate source and its readers, the YOCO ladder (inference/model.py:496-503, 614-662).
3. A vision encoder (`vision_config`): the dims a runner needs; the pack writes every encoder tensor to its vision/
   sidecar (excluded from the rank files, nothing dropped).
4. Device accounting: host tables (engram) never count against HBM; per rank bytes come from the shard headers.
5. Deploy layouts that keep card 6 (the trading card) out unless the owner frees it.

Own module behind thin guarded hooks in banz_forge.py (banz_forge_layouts.patch); BANZ_FORGE_LAYOUTS=0 gives the
V1 output back unchanged."""
from __future__ import annotations

import copy
import json
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

GIB = 1024**3
HBM_FIT_GIB = 82.0  # the V1 forge fit line per Gaudi 2 rank: 96 GiB card with KV and workspace beside the weights
TP_DEGREES = (1, 2, 4, 8)
FP4_TOKENS = ("fp4", "mxfp4", "nvfp4", "e2m1")
ROUTER_SCORE_FUNCS = ("sqrtsoftplus",)
MULTIMODAL_PREFIXES = ("vision.", "visual.", "vision_tower.", "vision_model.", "aligner.", "mm_projector.",
                       "multi_modal_projector.", "image_")
# /mnt/data2 cannot hold the TP4 pack (294 GiB) and the engram table (189 GiB) above its 10% floor once the
# abliteration bake lands there (12-16 14:10 ET: 953 GiB free of 3,667); /mnt/data1 had 2,406 GiB free.
PACKS_ROOT = "/mnt/data1/banz-packs"
V1_PACKS_ROOT = "/mnt/fastmodels/banz-packs"  # where the V1 wrapper (banz_forge._unified_runner_cmd_args) reads packs
SIDECAR_DIR = "vision"  # <pack>/vision: the encoder sidecar B8's weight_upload streams (sidecar_dirs)
TRADING_MODULE = 6
OWNER_GATES = (("OWNER_FREED_CARD6", "yes"), ("BANZ_ALLOW_MODULE_6", "1"))
CARD_GROUPS = {4: [[0, 1, 2, 3], [4, 5, 6, 7]], 8: [[0, 1, 2, 3, 4, 5, 6, 7]]}
GUARD_V1 = '[ "${BANZ_ALLOW_MODULE_6:-0}" != "1" ]'
GUARD_V2 = '{ [ "${BANZ_ALLOW_MODULE_6:-0}" != "1" ] || [ "${OWNER_FREED_CARD6:-no}" != "yes" ]; }'
_OWNER = "OWNER_FREED_CARD6=yes and BANZ_ALLOW_MODULE_6=1"
WRAPPER_TEXT_V1_V2 = (  # V1 wrapper wording that says one variable frees card 6; V2 needs the owner gate too
    ("set BANZ_ALLOW_MODULE_6=1 to override.", f"only the owner frees it ({_OWNER})."),
    ("(or set BANZ_ALLOW_MODULE_6=1)", f"(or the owner sets {_OWNER})"),
    ("unless BANZ_ALLOW_MODULE_6=1.", f"unless the owner sets {_OWNER}."),
)
# Owner 12-16 11:40: KV is 4-bit only. Values are always 4 bits; formats differ in scale group and scale type.
FOUR_BIT_FORMATS = ["fp4_e2m1_e4m3_16", "fp4_e2m1_ue8m0_32", "fp4_e2m1_ue8m0_16", "int4_symmetric_group32",
                    "int4_symmetric_group16"]
FP4_TILE_EXACT_SPREAD = 13
# Substring summary for the schema's generic rules; banz_dsv41_pack.DEFAULT_RULES (regex) is what packs execute.
SUMMARY_RULES: Dict[str, List[str]] = {
    "column_parallel": ["attn.wq_b", "attn.wo_a", "indexer.wq_b", "attn_sink", "indexer.weights_proj",
                        "shared_experts.w1", "shared_experts.w3", "head.weight"],
    "row_parallel": ["attn.wo_b", "shared_experts.w2"],
    "replicated": ["embed.weight", "norm", "attn.wq_a", "attn.wkv", "compressor.", "indexer.wk", "ffn.gate.", "hc_",
                   "engram.wkv", "engram.q_weight", "engram.k_weight", "main_proj", "markov_head", "confidence_head"],
}
_LAYER = re.compile(r"^(?:model\.)?layers\.(\d+)\.")
_BLOCK_INDEX = re.compile(r"\.\d+\.")


def enabled() -> bool:
    return os.environ.get("BANZ_FORGE_LAYOUTS", "1") != "0"


def router_score_funcs() -> Tuple[str, ...]:
    """Router score functions V1 coerces to softmax; kept as written in config.json."""
    return ROUTER_SCORE_FUNCS if enabled() else ()


def expert_dtype_overlay(root: Mapping[str, Any], text: Mapping[str, Any], base: Tuple[str, str]) -> Tuple[str, str]:
    """FP4 experts beside FP8 dense weights, from `quantization_config.expert_dtype` (V1 reads only quant_method)."""
    if not enabled() or base[1] == "FP4_E2M1":
        return base
    qcfg = root.get("quantization_config") or text.get("quantization_config") or {}
    edt = str(qcfg.get("expert_dtype") or qcfg.get("experts_dtype") or "").lower()
    if not any(tok in edt for tok in FP4_TOKENS):
        return base
    scale = str(qcfg.get("scale_fmt") or "").lower()
    return f"{base[0]}_experts_fp4_e2m1" + (f"_{scale}" if scale else ""), "FP4_E2M1"


def is_compressed_latent(text: Mapping[str, Any]) -> bool:
    """Per layer compress ratios, KV source layers and one latent KV head (head_dim wider than its RoPE part)."""
    ratios, n = text.get("compress_ratios"), int(text.get("num_hidden_layers", 0) or 0)
    return (isinstance(ratios, list) and n > 0 and len(ratios) >= n and bool(text.get("kv_source_layer_ids"))
            and int(text.get("num_key_value_heads", 0) or 0) == 1
            and int(text.get("head_dim", 0) or 0) > int(text.get("qk_rope_head_dim", 0) or 0) > 0)


def apply(spec: Dict[str, Any], root: Mapping[str, Any], text: Mapping[str, Any],
          weight_index: Optional[Mapping[str, Any]], hf_dir: str,
          topology: Optional[Callable[[int], Dict[str, Any]]] = None) -> Dict[str, Any]:
    """The V1 spec with every detected layout applied; unchanged when nothing is detected or the flag is 0."""
    if not enabled():
        return spec
    out = copy.deepcopy(spec)
    names = list(((weight_index or {}).get("weight_map") or {}).keys())
    if isinstance(root.get("vision_config"), dict):
        out["vision"] = vision_block(root, text, names)
        out["hf_reference"]["multimodal_vision"] = True
    if is_compressed_latent(text):
        _apply_compressed_latent(out, root, text, names)
        apply_device_accounting(out, text, weight_index, hf_dir, topology)
    return out


def lever_inputs(spec: Mapping[str, Any], is_mla: bool) -> Tuple[bool, List[int], int]:
    """The locals build_model_spec feeds the lever profile, re-read after apply() (V1 values when the flag is 0)."""
    sh = spec["sharding"]
    tps, default_tp = [int(t) for t in sh["supported_tp"]], int(sh["default_tp"])
    if not enabled():
        return is_mla, tps, default_tp
    return bool(is_mla or spec["dimensions"]["attention"].get("kind") in ("MLA", "MLA_DSA")), tps, default_tp


# --- vision -------------------------------------------------------------------------------------------------------


def _present_prefixes(names: Sequence[str]) -> List[str]:
    heads = {n.split(".", 1)[0] + "." for n in names} | {n[: n.find("_") + 1] for n in names if "_" in n}
    return [p for p in MULTIMODAL_PREFIXES if p in heads]


def vision_block(root: Mapping[str, Any], text: Mapping[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """Encoder dims in the B5 runner's keys (b5_vision/hooks/INTEGRATION.patch) plus what the pack must keep."""
    vc = root["vision_config"]
    prefixes = _present_prefixes(names)
    out: Dict[str, Any] = {
        "model_type": str(vc.get("model_type", "")),
        "layers": int(vc.get("num_hidden_layers", vc.get("depth", 0)) or 0),
        "dim": int(vc.get("hidden_size", vc.get("embed_dim", 0)) or 0),
        "heads": int(vc.get("num_attention_heads", vc.get("num_heads", 0)) or 0),
        "inter": int(vc.get("intermediate_size", 0) or 0),
        "patch": int(vc.get("patch_size", 0) or 0),
        "merge": int(vc.get("downsample_ratio", vc.get("spatial_merge_size", 1)) or 1),
        "rope_theta": float(vc.get("rope_theta", 10000.0)),
        "lm_dim": int(text.get("hidden_size", 0) or 0),
        "tensor_prefixes": prefixes,
        "tensor_count": sum(1 for n in names if n.startswith(tuple(prefixes))) if prefixes else 0,
        "vl_routing_bias_tensors": sum(1 for n in names if n.endswith(".bias_vl")),
        "sidecar_dir": SIDECAR_DIR,  # one whole copy per card, uploaded only when the ViT runs on card
    }
    for key in ("max_image_tokens", "min_pixels", "max_pixels"):
        if vc.get(key) is not None:
            out[key] = int(vc[key])
    token = root.get("image_token_id", text.get("image_token_id"))
    if isinstance(token, int):
        out["image_token_id"] = token
    return out


# --- compressed latent KV layout ----------------------------------------------------------------------------------


def _owners(layers: Sequence[int], sources: Sequence[int], ratios: Sequence[int]) -> Dict[str, int]:
    """Each layer reads the cache (or top-k) of the latest source at or before it (model.py shared_attn)."""
    out: Dict[str, int] = {}
    for i in layers:
        prior = [s for s in sources if s <= i]
        if not prior:
            raise ValueError(f"layer {i} has compress ratio {ratios[i]} but no source layer at or before it; "
                             "check kv_source_layer_ids / index_source_layer_ids in config.json")
        out[str(i)] = prior[-1]
    return out


def layer_roles(text: Mapping[str, Any]) -> Dict[str, Any]:
    """Per layer roles (model.py:654-662, :500): only KV sources own a compressed cache and the index keys; a layer
    with a ratio reads the latest source before it; index sources pick top-k for the layers up to the next one; the
    index sources after the candidate source read its candidate blocks (model.py:503)."""
    ratios = [int(r) for r in text["compress_ratios"]]
    n = int(text["num_hidden_layers"])
    kv_src = sorted(int(i) for i in text["kv_source_layer_ids"])
    idx_src = sorted(int(i) for i in (text.get("index_source_layer_ids") or kv_src))
    cand = int(text.get("candidate_source_layer_id", -1))
    compressed = [i for i in range(n) if ratios[i] > 0]
    return {
        "n_layers": n, "n_mtp_layers": len(ratios) - n, "compress_ratios": ratios,
        "kv_source_layers": kv_src, "index_source_layers": idx_src,
        "window_only_attention_layers": [i for i, r in enumerate(ratios) if r == 0],
        "window_only_cache_layers": [i for i in range(len(ratios)) if i not in kv_src],
        "kv_owner": _owners(compressed, kv_src, ratios), "index_owner": _owners(compressed, idx_src, ratios),
        "candidate_source_layer": cand,
        "candidate_topk_blocks": int(text.get("candidate_topk_blocks", 0) or 0),
        "candidate_block_size": int(text.get("candidate_block_size", 0) or 0),
        "candidate_reader_layers": [i for i in idx_src if 0 <= cand < i],
    }


def _ladder(roles: Mapping[str, Any], window: int) -> Dict[str, Any]:
    """Prompt rows a layer after the candidate source still needs for an exact last token; off until proven."""
    n, cand = int(roles["n_layers"]), int(roles["candidate_source_layer"])
    rows = {str(j): window + (window - 1) * (n - 1 - j) for j in range(cand + 1, n)} if cand >= 0 else {}
    return {"enabled": False, "full_rows_through_layer": cand, "exact_rows": rows}


def _pool_bytes(text: Mapping[str, Any]) -> Tuple[int, int, int]:
    latent, index = int(text["head_dim"]), int(text.get("index_head_dim") or 128)
    window = latent // 2 + latent // 32 * 2  # stored 4-bit: INT4 plus one bf16 scale per 32 (owner: KV 4-bit only)
    compressed = latent // 2 + latent // 16  # model.py:761 fp4_act_quant(latent, 16), E4M3 scales
    keys = index // 2 + index // 32  # model.py:546 fp4_act_quant(k, fp4_block_size=32), E8M0 scales
    return window, compressed, keys


def _kv_pools(text: Mapping[str, Any], roles: Mapping[str, Any]) -> Dict[str, Any]:
    window, latent, keys = _pool_bytes(text)
    ratios, sources = roles["compress_ratios"], roles["kv_source_layers"]
    per_token = sum(1.0 / ratios[i] for i in sources)
    return {
        "value_bits": 4,
        "window": {"layers": len(ratios), "slots_per_sequence": int(text["sliding_window"]),
                   "native": "fp8_e4m3_ue8m0_32", "bytes_per_slot": window, "default": "int4_symmetric_group32",
                   "options": ["int4_symmetric_group32", "fp4_e2m1_e4m3_16"], "lossless": False,
                   "note": f"the only lossy KV step: the {int(text['sliding_window'])} newest tokens per layer, FP8 in "
                           "model.py, stored 4-bit"},
        "compressed": {"layers": list(sources), "entries_per_token": per_token, "native": "fp4_e2m1_e4m3_16",
                       "bytes_per_entry": latent, "default": "fp4_e2m1_e4m3_16", "lossless": True},
        "index_keys": {"layers": list(sources), "entries_per_token": per_token, "native": "fp4_e2m1_ue8m0_32",
                       "bytes_per_entry": keys, "default": "fp4_e2m1_ue8m0_32", "lossless": True},
        "replicated_cp_attention_copy": False,
        "sequence_sharding": "b2_exact_sequence_sharded_kv",
    }


def has_attn_sink(names: Sequence[str]) -> bool:
    """model.py Attention.attn_sink: the checkpoint carries one FP32 sink logit per head in each attention layer."""
    return any(n.endswith(".attn.attn_sink") for n in names)


def sparse_layer_rope(text: Mapping[str, Any]) -> Dict[str, Any]:
    """model.py rope of the compressed (sparse) layers: compress_rope_theta, with YaRN when rope_scaling names an
    original length; the window layers keep rope_theta without YaRN. Empty when the config sets neither."""
    scaling = text.get("rope_scaling") or {}
    if "compress_rope_theta" not in text and not scaling:
        return {}
    kind = str(scaling.get("rope_type", scaling.get("type", "yarn"))).lower()
    if kind != "yarn":
        raise ValueError(f"rope_scaling type {kind} has no engine field (dimensions.attention.rope.sparse_layers "
                         "takes yarn only)")
    out: Dict[str, Any] = {"theta": float(text.get("compress_rope_theta", text.get("rope_theta", 10000.0)))}
    original = int(scaling.get("original_max_position_embeddings", 0) or 0)
    if original > 0:
        out["yarn"] = {"factor": float(scaling.get("factor", 1.0)), "original_seq_len": original,
                       "beta_fast": float(scaling.get("beta_fast", 32)), "beta_slow": float(scaling.get("beta_slow", 1))}
    return out


def _engram_block(text: Mapping[str, Any], model_id: str, eng: Mapping[str, Any]) -> Dict[str, Any]:
    slug = re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")
    head = int(eng.get("head_dim", 256))
    return {
        "layers": [int(i) for i in text["engram_layer_ids"]],
        "num_embeddings": [int(n) for n in text.get("engram_num_embeddings") or []],
        "vocab_size": int(text.get("engram_vocab_size", 0) or 0),
        "compressed_vocab_size": int(text.get("engram_compressed_vocab_size", 0) or 0),
        "pad_id": int(text.get("engram_pad_token_id", 0) or 0),
        "host_table": {"dir": f"{PACKS_ROOT}/{slug}_engram", "file": str(eng.get("host_table_file", "engram_host_table.bin")),
                       "row_bytes": int(eng.get("packed_row_bytes", head + head // 32)),
                       "row_layout": f"{head} x F8_E4M3 then {head // 32} x F8_E8M0", "shared_per_host": True},
    }


def _dspark_block(text: Mapping[str, Any]) -> Dict[str, Any]:
    return {"block_size": int(text["dspark_block_size"]),
            "target_layers": [int(i) for i in text.get("dspark_target_layer_ids") or []],
            "markov_rank": int(text.get("dspark_markov_rank", 0) or 0),
            "n_routed_experts": int(text.get("dspark_n_routed_experts", 0) or 0),
            "n_activated_experts": int(text.get("dspark_num_experts_per_tok", 0) or 0),
            "noise_token_id": int(text.get("dspark_noise_token_id", 0) or 0)}


def _mtp_experts(text: Mapping[str, Any], moe: Mapping[str, Any]) -> int:
    return int(text.get("dspark_n_routed_experts") or moe["n_routed_experts"])


def _experts_block(text: Mapping[str, Any], moe: Mapping[str, Any]) -> Dict[str, Any]:
    fp4 = moe.get("expert_weight_dtype") == "FP4_E2M1"
    block: Dict[str, Any] = {"storage": "fp4_e2m1" if fp4 else "native",
                             "routed": {"layers": int(moe["n_routed_experts"]), "mtp": _mtp_experts(text, moe)}}
    if fp4:
        block["test_only_storage"] = ["fp8_e4m3_expanded"]
    return block


def _ep_layouts(routed: int, mtp: int) -> Dict[str, Any]:
    return {f"ep{w}": {"world": w, "owner": "expert_id % world", "backbone_local": routed // w, "mtp_local": mtp // w}
            for w in (4, 8) if routed % w == 0 and mtp % w == 0}


def layout_block(spec: Mapping[str, Any], text: Mapping[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """The typed `deepseek_v41` block: everything the generic schema has no field for."""
    import banz_dsv41_pack as pk  # the pack owns the placement rules it executes

    roles = layer_roles(text)
    moe = spec["dimensions"]["ffn"]["moe"]
    block: Dict[str, Any] = {
        "layers": roles,
        "yoco_ladder": _ladder(roles, int(text["sliding_window"])),
        "mhc": {"hc_mult": int(text.get("hc_mult", 1) or 1), "sinkhorn_iters": int(text.get("hc_sinkhorn_iters", 0) or 0),
                "eps": float(text.get("hc_eps", 1e-6))},
        "experts": _experts_block(text, moe),
        "ep_layouts": _ep_layouts(int(moe["n_routed_experts"]), _mtp_experts(text, moe)),
        "kv_pools": _kv_pools(text, roles),
        "shared_expert_split": {"w1_w3": "column", "w2": "row", "reduce": "separate_fp32_then_bf16"},
        "sharding": {"rules": copy.deepcopy(pk.DEFAULT_RULES)},
    }
    eng = spec["dimensions"].get("engram_host_prefetch") or {}
    if eng.get("enabled") and text.get("engram_layer_ids"):
        block["engram"] = _engram_block(text, str(spec["model_id"]), eng)
    if text.get("dspark_block_size") is not None:
        block["dspark"] = _dspark_block(text)
    return block


def fp8_act_quant(quant: Mapping[str, Any]) -> Dict[str, Any]:
    """model.py's FP8 block fake quant of an activation (act_quant) for an FP8 checkpoint: the checkpoint's block
    along the last dim and its scale format. `quant` is the checkpoint's quantization_config. Empty for any other
    quant_method."""
    if str(quant.get("quant_method", "")).lower() != "fp8":
        return {}
    block = quant.get("weight_block_size") or [128, 128]
    return {"dtype": "fp8_e4m3", "block_size": int(block[-1]), "scale_fmt": str(quant.get("scale_fmt") or "fp32")}


def grouped_output(text: Mapping[str, Any], quant: Mapping[str, Any]) -> Dict[str, Any]:
    """model.py's grouped low-rank output: wo_a per head group (o_groups x o_lora_rank) after an FP8 block fake quant
    of o with the checkpoint's block and scale format. `quant` is the checkpoint's quantization_config (the root
    config of a multimodal checkpoint). Empty when the config has no o_lora_rank."""
    rank = int(text.get("o_lora_rank", 0) or 0)
    if rank <= 0:
        return {}
    out: Dict[str, Any] = {"o_groups": int(text.get("o_groups", 1) or 1), "o_lora_rank": rank}
    act_quant = fp8_act_quant(quant)
    if act_quant:
        out["o_act_quant"] = act_quant
    return out


def _attention_dims(spec: Dict[str, Any], root: Mapping[str, Any], text: Mapping[str, Any],
                    names: Sequence[str]) -> None:
    """One latent KV head (model.py Attention): wkv makes one head_dim row per token that is K and V (latent_kv, no
    kv_b), RoPE on its last qk_rope_head_dim and an FP8 fake quant before the cache (kv_act_quant); the output's rope
    dims rotate back before wo_a (rope.output_inverse)."""
    head, rope = int(text["head_dim"]), int(text["qk_rope_head_dim"])
    att = spec["dimensions"]["attention"]
    sparse = att["sparse_indexer"].get("enabled", False)
    quant = root.get("quantization_config") or text.get("quantization_config") or {}
    att.update({"kind": "MLA_DSA" if sparse else "MLA", "q_lora_rank": int(text.get("q_lora_rank") or 0),
                "kv_lora_rank": head, "qk_nope_head_dim": head - rope, "qk_rope_head_dim": rope, "v_head_dim": head,
                "mla_use_nope": False, "attn_sink": has_attn_sink(names), "latent_kv": True})
    att.update(grouped_output(text, quant))
    kv_act_quant = fp8_act_quant(quant)
    if kv_act_quant:
        att["kv_act_quant"] = kv_act_quant
    att["rope"] = {"enabled": True, "rotary_dim": rope, "interleaved": True, "theta": float(text.get("rope_theta", 10000.0)),
                   "output_inverse": True}
    if sparse:
        att["sparse_indexer"]["kpool"] = max(int(r) for r in text["compress_ratios"])
        sparse_rope = sparse_layer_rope(text)
        if sparse_rope:
            att["rope"]["sparse_layers"] = sparse_rope
    spec["dimensions"]["norm"].update({"qk_norm": False, "qk_norm_type": "none"})  # q_norm is the q latent's norm


def _schedule(spec: Dict[str, Any], text: Mapping[str, Any]) -> None:
    ratios, n = [int(r) for r in text["compress_ratios"]], int(text["num_hidden_layers"])
    sched = spec["layer_schedule"]
    sched["sliding_attention_layers"] = [i for i in range(n) if ratios[i] == 0]
    sched["sparse_attention_layers"] = [i for i in range(n) if ratios[i] > 0]
    if text.get("kv_source_layer_ids") is not None:  # the engine reads both (layer_graph.cpp parse_layer_schedule)
        sched["kv_source_layers"] = layer_roles(text)["kv_source_layers"]
        sched["compress_ratios"] = ratios[:n]  # one per backbone layer (the MTP layers' stay in deepseek_v41.layers)
    mixers = ["Attention(MLA)"] + (["Attention(Sliding)"] if sched["sliding_attention_layers"] else [])
    spec["primitives"]["token_mixer"] = mixers + (["Attention(DSA)"] if sched["sparse_attention_layers"] else [])


def _speculation(spec: Dict[str, Any], text: Mapping[str, Any]) -> None:
    sp = (spec.get("decode_loop") or {}).get("speculation")
    if sp is None or text.get("dspark_block_size") is None:
        return
    if "dspark" not in sp["supported_drafters"]:
        sp["supported_drafters"].append("dspark")
    sp["drafter_block_sizes"] = {"dspark": int(text["dspark_block_size"])}
    sp["draft_vocab_size"] = int(text.get("vocab_size", 0) or 0)


def _engram_dims(spec: Dict[str, Any], text: Mapping[str, Any]) -> None:
    """Engram geometry from the engram_* keys (V1 falls back to defaults that match only by chance)."""
    eng = spec["dimensions"].get("engram_host_prefetch") or {}
    if not eng.get("enabled") or text.get("engram_head_dim") is None:
        return
    head, heads = int(text["engram_head_dim"]), int(text.get("engram_n_heads", eng.get("num_heads", 8)))
    ngram = int(text.get("engram_max_ngram_size", eng.get("max_ngram", 4)))
    eng.update({"layers": [int(i) for i in text.get("engram_layer_ids") or eng.get("layers", [])],
                "max_ngram": ngram, "num_heads": heads, "head_dim": head, "hash_cols": (ngram - 1) * heads})
    if eng.get("storage_dtype") == "F8_E4M3_E8M0":
        eng["packed_row_bytes"] = head + head // 32
    spec["layer_schedule"]["engram_layers"] = list(eng["layers"])


def _family(family: str, fp4: bool) -> str:
    parts = family.split("_")
    if "mla" not in parts:
        family = re.sub(r"(?:sparse_)?gqa", "mla", family, count=1)
    if fp4 and "fp4" not in parts:
        family = re.sub(r"(^|_)moe(?=$|_)", r"\1fp4_moe", family, count=1)
    return family


def _summary_rules(spec: Mapping[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    rules: Dict[str, Any] = copy.deepcopy(SUMMARY_RULES)
    rules["host_ram_only"] = list(spec["sharding"]["rules"].get("host_ram_only") or [])
    present = _present_prefixes(names)
    if present:
        rules["exclude_patterns"] = present  # out of the rank files into the pack's vision/ sidecar, never dropped
    return rules


def _apply_compressed_latent(spec: Dict[str, Any], root: Mapping[str, Any], text: Mapping[str, Any],
                             names: Sequence[str]) -> None:
    _attention_dims(spec, root, text, names)
    _schedule(spec, text)
    _speculation(spec, text)
    _engram_dims(spec, text)
    ffn, sh = spec["dimensions"]["ffn"], spec["sharding"]
    moe = ffn.get("moe") or {}
    if not spec["layer_schedule"]["ffn_dense_layers"] and moe.get("enabled"):
        ffn["dense_intermediate_size"] = int(moe["shared_intermediate_size"])
    spec["family"] = _family(str(spec["family"]), moe.get("expert_weight_dtype") == "FP4_E2M1")
    spec["context_regimes"]["long"].pop("cp_degrees", None)  # no replicated CP attention copy (owner 12-16 11:25)
    bos = root.get("bos_token_id", text.get("bos_token_id"))
    if isinstance(bos, int):
        spec["architecture"]["bos_token_id"] = bos
    sh["ep_mode"], sh["rules"] = "ep_local_experts", _summary_rules(spec, names)
    spec["deepseek_v41"] = layout_block(spec, text, names)


# --- device accounting --------------------------------------------------------------------------------------------


def host_table_bytes(text: Mapping[str, Any], engram: Mapping[str, Any]) -> int:
    """Bytes of the host-only engram tables: engram_num_embeddings rows times the packed row bytes."""
    if not engram.get("enabled"):
        return 0
    return sum(int(n) for n in text.get("engram_num_embeddings") or []) * int(engram.get("packed_row_bytes") or 0)


def estimate_rank_bytes(total: int, host: int, text: Mapping[str, Any], tp: int) -> int:
    """Config-only estimate when shard headers are not local: device bytes split over TP except the embedding."""
    device = max(0, int(total) - int(host))
    embed = min(device, int(text.get("vocab_size", 0) or 0) * int(text.get("hidden_size", 0) or 0) * 2)
    return (device - embed) // int(tp) + embed


def _measured(spec: Dict[str, Any], hf_dir: str) -> Optional[Dict[int, Optional[int]]]:
    model_dir = Path(str(hf_dir)) if hf_dir else None
    if model_dir is None or not model_dir.is_dir() or not any(model_dir.glob("*.safetensors")):
        return None
    try:
        import banz_dsv41_pack as pk

        measured = pk.measured_pack(model_dir, spec, TP_DEGREES)
    except (ImportError, KeyError, ValueError, OSError) as exc:  # e.g. a tensor no pack rule places
        spec["sharding"]["weights_note"] = f"shard header measure skipped ({type(exc).__name__}: {exc}); estimate used"
        return None
    if isinstance(spec.get("vision"), dict):
        spec["vision"]["sidecar_gib"] = round(measured["sidecar_bytes"] / GIB, 2)
    return {w: (max(v) if v else None) for w, v in measured["rank_totals"].items()}


def _estimated(spec: Mapping[str, Any], text: Mapping[str, Any],
               weight_index: Optional[Mapping[str, Any]]) -> Optional[Dict[int, Optional[int]]]:
    total = int(((weight_index or {}).get("metadata") or {}).get("total_size") or 0)
    if total <= 0:
        return None
    host = host_table_bytes(text, spec["dimensions"].get("engram_host_prefetch") or {})
    return {tp: estimate_rank_bytes(total, host, text, tp) for tp in TP_DEGREES}


def _default_tp(fits: Sequence[int], per_rank: Mapping[int, Optional[int]]) -> int:
    """The V1 rule on measured bytes: the smallest fitting degree from 4 up, else TP4 for models over 48 GiB."""
    if fits[0] >= 4:
        return int(fits[0])
    return 4 if 4 in fits and (per_rank.get(1) or 0) / GIB > 48 else int(fits[0])


def deploy_layouts(supported: Sequence[int]) -> List[Dict[str, Any]]:
    """Every DP x TP card layout of this 8 card host the model fits; layouts with card 6 need the owner gate."""
    out: List[Dict[str, Any]] = []
    for tp in sorted(t for t in supported if t in CARD_GROUPS):
        for dp in range(1, len(CARD_GROUPS[tp]) + 1):
            mods = copy.deepcopy(CARD_GROUPS[tp][:dp])
            out.append({"name": f"tp{tp}" if dp == 1 else f"dp{dp}_tp{tp}", "dp": dp, "tp": tp, "modules": mods,
                        "needs_owner_card6": any(TRADING_MODULE in group for group in mods)})
    return out


def apply_device_accounting(spec: Dict[str, Any], text: Mapping[str, Any], weight_index: Optional[Mapping[str, Any]],
                            hf_dir: str, topology: Optional[Callable[[int], Dict[str, Any]]] = None) -> None:
    """Supported TP from per rank HBM bytes (shard headers when local, else index total minus host tables)."""
    per_rank, source = _measured(spec, hf_dir), "shard_headers"
    if per_rank is None:
        per_rank, source = _estimated(spec, text, weight_index), "index_total_minus_host_tables"
    if not per_rank:
        return
    sh = spec["sharding"]
    sh["weights_source"] = source
    sh["hbm_per_rank_gib"] = {str(tp): round(b / GIB, 2) for tp, b in sorted(per_rank.items()) if b is not None}
    fits = [tp for tp in TP_DEGREES if per_rank.get(tp) is not None and per_rank[tp] / GIB <= HBM_FIT_GIB]
    if not fits:
        return
    sh["supported_tp"], sh["default_tp"], sh["deploy_layouts"] = fits, _default_tp(fits, per_rank), deploy_layouts(fits)
    sh.pop("topology", None)
    if sh["default_tp"] == 8 and topology is not None:
        sh["topology"] = topology(8)


# --- card 6 guard and deploy -----------------------------------------------------------------------------------------


def _owner_freed(env: Mapping[str, str]) -> bool:
    return all(env.get(key) == want for key, want in OWNER_GATES)


def check_modules(modules: Sequence[int], env: Mapping[str, str]) -> None:
    """Refuse card 6 (the trading card) unless the owner freed it: OWNER_FREED_CARD6=yes and BANZ_ALLOW_MODULE_6=1."""
    if TRADING_MODULE in modules and not _owner_freed(env):
        raise ValueError(f"module 6 is the trading card and modules {list(modules)} include it; it needs "
                         "OWNER_FREED_CARD6=yes and BANZ_ALLOW_MODULE_6=1 from the owner")


def default_modules(spec: Mapping[str, Any], tp: int, env: Optional[Mapping[str, str]] = None) -> str:
    """Wrapper default modules from the spec's deploy layout; empty (explicit list required) when that layout
    needs card 6 and the owner has not freed it, or when the spec has no layout for this TP."""
    if not enabled():
        return ""
    env = os.environ if env is None else env
    for lay in (spec.get("sharding") or {}).get("deploy_layouts") or []:
        if lay["dp"] == 1 and lay["tp"] == tp:
            mods = lay["modules"][0]
            return "" if TRADING_MODULE in mods and not _owner_freed(env) else ",".join(str(m) for m in mods)
    return ""


def harden_wrapper(text: str) -> str:
    """Every card 6 guard in a rendered wrapper also needs OWNER_FREED_CARD6=yes. Idempotent."""
    if not enabled():
        return text
    out = text.replace(GUARD_V2, "\0").replace(GUARD_V1, GUARD_V2).replace("\0", GUARD_V2)
    for old, new in WRAPPER_TEXT_V1_V2:
        out = out.replace(old, new)
    if out.count(GUARD_V1) != out.count(GUARD_V2):
        raise ValueError("a card 6 guard in the wrapper is not owner gated; update banz_forge_layouts.GUARD_V1")
    return out


def finish_wrapper(text: str, spec: Mapping[str, Any]) -> str:
    """The rendered wrapper, hardened, reading the pack of a model this module lays out from PACKS_ROOT, where its
    packs and engram table are written. The server never hands its --weights to the runner, so the wrapper's
    --pack-dir is the pack that runs. Other models keep the V1 root. Idempotent."""
    out = harden_wrapper(text)
    if not enabled() or not isinstance(spec.get("deepseek_v41"), dict):
        return out
    old, new = f"--pack-dir {V1_PACKS_ROOT}/", f"--pack-dir {PACKS_ROOT}/"
    named = out.count(old) + out.count(new)
    if named != 1:
        raise ValueError(f"the wrapper names --pack-dir under {V1_PACKS_ROOT} or {PACKS_ROOT} {named} times, not once; "
                         "update banz_forge_layouts.finish_wrapper to what banz_forge._unified_runner_cmd_args renders")
    return out.replace(old, new)


# --- turbo plan -----------------------------------------------------------------------------------------------------


def _roles(spec: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    block = spec.get("deepseek_v41")
    return block.get("layers") if enabled() and isinstance(block, dict) else None


def representative_layers(spec: Mapping[str, Any]) -> Optional[Tuple[List[int], List[str]]]:
    """Tier 1 pair for the compressed layout: the first KV source and the first layer reading its cache."""
    roles = _roles(spec)
    if not roles:
        return None
    src = int(roles["kv_source_layers"][0])
    readers = sorted(int(k) for k, v in roles["kv_owner"].items() if v == src and int(k) > src)
    if not readers:
        return None
    return [src, readers[0]], [f"L{src} (KV source: compressor, indexer, window)", f"L{readers[0]} (reads L{src} KV)"]


def _tier2_names(wmap: Mapping[str, str], layers: set, host_pats: Sequence[str]):
    want: List[str] = []
    host: List[str] = []
    counts = {"embed_and_head": 0, **{f"layer_{i}": 0 for i in sorted(layers)}}
    for name in wmap:
        m = _LAYER.match(name)
        if m is None:
            if not _BLOCK_INDEX.search(name) and not name.startswith(MULTIMODAL_PREFIXES):
                want.append(name)
                counts["embed_and_head"] += 1
            continue
        lid = int(m.group(1))
        if lid in layers and any(p in name for p in host_pats):
            host.append(name)
        elif lid in layers:
            want.append(name)
            counts[f"layer_{lid}"] += 1
    return want, host, counts


def tier2_shards(spec: Mapping[str, Any], weight_index: Optional[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    """Tier 2 parity set for the compressed layout: layer 0 through the first KV reader (window-only, engram, KV
    source and reader), top-level embed, final norm and head; host tables listed, never loaded to HBM."""
    roles, wmap = _roles(spec), (weight_index or {}).get("weight_map")
    if not roles or not isinstance(wmap, dict):
        return None
    pair = representative_layers(spec)
    layers = list(range((pair[0][1] if pair else min(1, int(roles["n_layers"]) - 1)) + 1))
    host_pats = list((spec["dimensions"].get("engram_host_prefetch") or {}).get("host_tensor_patterns") or [])
    want, host, counts = _tier2_names(wmap, set(layers), host_pats)
    shards, total = sorted({wmap[n] for n in want}), len(set(wmap.values()))
    return {"index_available": True, "layers_loaded": layers, "required_shards": shards,
            "required_shard_count": len(shards), "total_shards": total,
            "shard_reduction_ratio": round(total / max(1, len(shards)), 2),
            "estimated_subset_gib": None,  # shards are uneven and hold host tables: a shard share would mislead
            "host_tables": sorted(host), "matched_tensor_counts": counts,
            "note": "host tables come from the one shared host mmap (tools/dsv41_engram.py), never from HBM"}


def rank_gib(spec: Mapping[str, Any], tp: int) -> Optional[float]:
    if not enabled():
        return None
    return ((spec.get("sharding") or {}).get("hbm_per_rank_gib") or {}).get(str(tp))


def tier3_target(spec: Mapping[str, Any], tp: int) -> str:
    """Where Tier 3 re-runs parity: the spec's layout when it leaves card 6 free, else the run-time module list."""
    if not enabled():
        return ""
    for lay in (spec.get("sharding") or {}).get("deploy_layouts") or []:
        if lay["dp"] == 1 and lay["tp"] == tp and not lay["needs_owner_card6"]:
            return "modules " + ",".join(str(m) for m in lay["modules"][0])
    return (f"the TP{tp} modules named in BANZ_<MODEL>_MODULES (never module 6, the trading card, unless the owner "
            "sets OWNER_FREED_CARD6=yes and BANZ_ALLOW_MODULE_6=1)")


# --- engine spec and layouts doc --------------------------------------------------------------------------------------

LAYOUTS_DIR = "layouts"
# What this module adds that the engine spec parser (engine/src/layer_graph.cpp ModelGraphSpec::parse_json) does not
# read yet: written to <spec dir>/layouts/<spec name> so `banz_unified_runner --engine-compile-json` lists no
# unhandled key. The pack, the start scripts and lever-plan / turbo-plan read both files (load_spec). A path leaves
# this list the day the parser reads it (dsv41-tp4 plan F-2).
LAYOUT_PATHS = ("deepseek_v41", "vision", "sharding.deploy_layouts", "sharding.hbm_per_rank_gib",
                "sharding.weights_source", "sharding.weights_note", "sharding.rules.exclude_patterns",
                "decode_loop.speculation.drafter_block_sizes", "architecture.bos_token_id")
# V1 forge keys the parser does not read either; moved too for these layouts, which only the spec runner serves.
# (adaptive_k_targets left this list at 13:14 on 12-16: the parser reads iterated maps with read_members().)
V1_UNREAD_PATHS = ("runner_levers", "tp1_runner_levers", "sharding.topology",
                   "decode_loop.speculation.cow_state_slots_formula")
ENGINE_GAP_NOTE = ("keys the engine spec parser does not read yet (dsv41-tp4 F-2); each moves into the spec when "
                   "the parser reads it")


def _parent(doc: Dict[str, Any], dotted: str, create: bool) -> Tuple[Optional[Dict[str, Any]], str]:
    *parents, leaf = dotted.split(".")
    node = doc
    for key in parents:
        nxt = node.setdefault(key, {}) if create else node.get(key)
        if not isinstance(nxt, dict):
            return None, leaf
        node = nxt
    return node, leaf


def _move(src: Dict[str, Any], dst: Dict[str, Any], paths: Sequence[str]) -> None:
    for path in paths:
        node, leaf = _parent(src, path, create=False)
        if node is not None and leaf in node:
            target, _ = _parent(dst, path, create=True)
            target[leaf] = node.pop(leaf)


def split_spec(spec: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(engine spec, layouts doc): the engine spec holds only keys the engine parser reads."""
    engine = copy.deepcopy(dict(spec))
    if not enabled() or not any(key in spec for key in ("deepseek_v41", "vision")):
        return engine, {}
    layouts: Dict[str, Any] = {"engine_gap_note": ENGINE_GAP_NOTE}
    _move(engine, layouts, LAYOUT_PATHS + (V1_UNREAD_PATHS if "deepseek_v41" in spec else ()))
    return engine, layouts


def merge_layouts(engine: Mapping[str, Any], layouts: Mapping[str, Any]) -> Dict[str, Any]:
    """The inverse of split_spec: the forge's full view of the model."""
    full = copy.deepcopy(dict(engine))
    _move(copy.deepcopy(dict(layouts)), full, LAYOUT_PATHS + V1_UNREAD_PATHS)
    return full


def layouts_path(spec_path: Path) -> Path:
    """Beside the spec in a subfolder, so `models/*.json` globs (shipped spec lists, compile sweeps) never see it."""
    return Path(spec_path).parent / LAYOUTS_DIR / Path(spec_path).name


def split_to_layouts_file(spec: Mapping[str, Any], spec_out: Path) -> Dict[str, Any]:
    """Write the layouts doc for `spec_out` (or remove a stale one) and return the engine spec to write there."""
    engine, layouts = split_spec(spec)
    side = layouts_path(spec_out)
    if layouts:
        side.parent.mkdir(parents=True, exist_ok=True)
        with side.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(layouts, indent=2) + "\n")
    elif side.is_file():
        side.unlink()
    return engine


def load_spec(spec_path: Path) -> Dict[str, Any]:
    """A spec file plus its layouts doc when there is one (lever-plan, turbo-plan, the pack, the start scripts)."""
    engine = json.loads(Path(spec_path).read_text(encoding="utf-8"))
    side = layouts_path(spec_path)
    if not enabled() or not side.is_file():
        return engine
    return merge_layouts(engine, json.loads(side.read_text(encoding="utf-8")))


# --- FP4 unpack exactness ---------------------------------------------------------------------------------------------


def fp4_tile_unpack_exact(spread: int) -> bool:
    """Is the FP8-143 SRAM unpack of an MXFP4 tile exact for a 32 block whose UE8M0 exponent sits `spread` below the
    tile maximum? The tile shares e_max - 5 (fp4_to_fp8_unpack_sram.c), so E2M1's smallest step 0.5 lands at fp8_143
    exponent 11 - spread; exponents down to -1 are exact and -2 only at mantissa 0, which 0.5 has. The BF16 unpack
    (banz_mxfp4_weight_unpack_sram.c) is exact at any spread."""
    return 0 <= int(spread) <= FP4_TILE_EXACT_SPREAD
