#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Zero-Download Synthetic Model Lab (`tools/banz_synth_model_lab.py`).

Exercises `banz_forge` end-to-end across all 6 Wave-11 frontier architecture
families (10 distinct models including sibling variants) using tiny deterministic
safetensors fixtures stored strictly under an R47 scratch folder. Zero network
imports, zero weight downloads, and zero accelerator (`/dev/accel*`) access.

Subcommands:
  - `list [--json]`
  - `run [--families all|a,b] --root <r47_dir> [--seed 1234] [--json]`
  - `clean --root <r47_dir>`
"""

from __future__ import annotations

import argparse
import contextlib
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_forge as bf  # noqa: E402
import banz_pack as bp  # noqa: E402

PRESETS_DIR = TOOLS_DIR / "synth_presets"
_PATH_SPLIT_RE = re.compile(r"[\\/]+")
DEFAULT_KERNELS_DIR = REPO_ROOT / "kernels" / "src"
DEFAULT_ABI_PATH = TOOLS_DIR / "kernel_abi.json"
DEFAULT_SEQ_LEN = 8
DEFAULT_CHUNK_SIZE = 4
FP64_REC_CHUNK_TOL = 1e-10
BF16_COS_MIN = 0.9999
# Sibling-staged Wave-11 ELF tracked transparently until kernels/src copy lands.
STAGED_PENDING_ALLOWLIST = frozenset({"banz_lightning_attn_bf16.c"})
RUNNER_ACCEPTED_MAP = {
    "banz_qwen4_runner": bf.ACCEPTED_LEVERS_QWEN4_TP1,
    "banz_qwen4_tp_runner": bf.ACCEPTED_LEVERS_QWEN4_TP,
    "banz_glm53_runner": bf.ACCEPTED_LEVERS_GLM53,
    "banz_unified_runner": bf.ACCEPTED_LEVERS_QWEN4_TP1 | bf.ACCEPTED_LEVERS_QWEN4_TP | bf.ACCEPTED_LEVERS_GLM53,
    "banz_dsv41_runner": bf.ACCEPTED_LEVERS_QWEN4_TP1 | bf.ACCEPTED_LEVERS_QWEN4_TP | bf.ACCEPTED_LEVERS_GLM53,
}
PRESET_ORDER: Tuple[str, ...] = (
    "ernie_5_5_flash",
    "ling_3_2_step_3_5",
    "kimi_linear_mistral_large_4",
    "minimax_m3_1_flash",
    "deepseek_v4_1_flash",
    "gemma_mistral_llama4",
)


@dataclass(frozen=True)
class FamilyPreset:
    """Typed synthetic architecture fixture definition."""

    preset_id: str
    display_name: str
    description: str
    weight_total_size_bytes: int
    quant_mode: str
    config: Dict[str, Any]
    expected: Dict[str, Any]
    variants: Tuple["FamilyPreset", ...] = ()


def _default_r47_root() -> Path:
    if os.name == "nt":
        return Path("C:/AI Test/Gemini Test/Temporary/w11_synth_lab")
    return Path("/mnt/data2/Deletable Test/gemini/w11_synth_lab")


def assert_r47_root(root: Path, *, posix_override: Optional[bool] = None) -> Path:
    """Enforce R47 scratch-folder isolation; reject traversal, /tmp, and repo paths."""
    raw = str(root).strip()
    if not raw:
        raise ValueError("Refusing empty --root path; supply a subdirectory under the R47 Temporary folder.")
    raw_parts = [p for p in _PATH_SPLIT_RE.split(raw) if p]
    if ".." in raw_parts:
        raise ValueError(f"Refusing --root with parent traversal ('..'): {root}")
    is_posix = (os.name != "nt") if posix_override is None else posix_override
    if is_posix:
        if not raw.startswith("/"):
            raise ValueError(f"Refusing relative POSIX --root: {root}")
        resolved = Path(raw).resolve(strict=False) if os.name != "nt" else None
        parts = resolved.parts if resolved is not None else ("/", *raw_parts)
        ok = (
            len(parts) >= 5
            and parts[0] == "/"
            and parts[1] == "mnt"
            and parts[2] == "data2"
            and parts[3] == "Deletable Test"
            and bool(parts[4].strip())
        )
        if not ok:
            raise ValueError(
                f"R47 violation: --root '{root}' must be a subdirectory under '/mnt/data2/Deletable Test/<lane>'."
            )
        return resolved if resolved is not None else Path(raw)

    resolved = root.resolve(strict=False)
    parts = [p.lower() for p in resolved.parts]
    ok = (
        len(parts) >= 5
        and parts[0] in ("c:\\", "c:/")
        and parts[1] == "ai test"
        and parts[2].endswith(" test")
        and parts[3] == "temporary"
        and bool(parts[4].strip())
    )
    if not ok:
        raise ValueError(
            f"R47 violation: --root '{root}' must be a subdirectory under 'C:/AI Test/<Harness> Test/Temporary/<name>'."
        )
    return resolved


def _parse_preset_dict(doc: Dict[str, Any], parent_quant: str = "bf16") -> FamilyPreset:
    variants = tuple(
        _parse_preset_dict(v, parent_quant=str(doc.get("quant_mode", parent_quant)))
        for v in (doc.get("variants") or [])
    )
    return FamilyPreset(
        preset_id=str(doc["preset_id"]),
        display_name=str(doc["display_name"]),
        description=str(doc.get("description", "")),
        weight_total_size_bytes=int(doc["weight_total_size_bytes"]),
        quant_mode=str(doc.get("quant_mode", parent_quant)),
        config=dict(doc["config"]),
        expected=dict(doc.get("expected", {})),
        variants=variants,
    )


def load_presets(presets_dir: Path = PRESETS_DIR) -> List[FamilyPreset]:
    """Load all synthetic model presets in canonical order."""
    by_id: Dict[str, FamilyPreset] = {}
    for path in sorted(presets_dir.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        preset = _parse_preset_dict(doc)
        by_id[preset.preset_id] = preset
    ordered = [by_id[pid] for pid in PRESET_ORDER if pid in by_id]
    for pid in sorted(by_id):
        if pid not in PRESET_ORDER:
            ordered.append(by_id[pid])
    return ordered


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_json_lf(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def _f64_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    f32 = np.asarray(arr, dtype=np.float32)
    bits = f32.view(np.uint32)
    lsb = (bits >> np.uint32(16)) & np.uint32(1)
    rounded = bits + np.uint32(0x7FFF) + lsb
    return (rounded >> np.uint32(16)).astype(np.uint16)


def _bf16_u16_to_f64(u16: np.ndarray) -> np.ndarray:
    bits = u16.astype(np.uint32) << np.uint32(16)
    return bits.view(np.float32).astype(np.float64)


def _q_bf16(arr: np.ndarray, enabled: bool) -> np.ndarray:
    return _bf16_u16_to_f64(_f64_to_bf16_u16(arr)) if enabled else arr


def _f64_to_fp8_e4m3_block(arr: np.ndarray, block: int = 128) -> Tuple[np.ndarray, np.ndarray]:
    """Quantize 2D tensor into safe E4M3FN uint8 bytes (exp<=14) and F32 block scale_inv."""
    rows, cols = arr.shape
    rb, cb = rows // block, cols // block
    tiles = arr.reshape(rb, block, cb, block).transpose(0, 2, 1, 3)
    amax = np.max(np.abs(tiles), axis=(2, 3))
    scale_inv = np.maximum(amax, 1e-12) / 240.0
    scaled = np.clip(tiles / scale_inv[:, :, None, None], -240.0, 240.0)
    sign = (scaled < 0).astype(np.uint8) << np.uint8(7)
    ax = np.abs(scaled)
    out = np.zeros(ax.shape, dtype=np.uint8)
    sub_mask = ax < (2.0 ** -6)
    out[sub_mask] = np.clip(np.rint(ax[sub_mask] * (2.0 ** 9)), 0, 7).astype(np.uint8)
    norm_mask = ~sub_mask
    if np.any(norm_mask):
        mant, exp = np.frexp(ax[norm_mask])
        e_biased = exp + 6
        q_m = np.rint((mant * 2.0 - 1.0) * 8.0).astype(np.int32)
        carry = q_m >= 8
        q_m[carry] = 0
        e_biased[carry] += 1
        e_clamped = np.clip(e_biased, 1, 14).astype(np.uint8)
        out[norm_mask] = (e_clamped << np.uint8(3)) | (q_m.astype(np.uint8) & np.uint8(7))
    packed = (sign | out).transpose(0, 2, 1, 3).reshape(rows, cols)
    return packed, scale_inv.astype(np.float32)


def make_config(preset: FamilyPreset, seed: int) -> Dict[str, Any]:
    """Return a clean deep copy of the preset HF config preserving all structural fields."""
    _ = seed
    return json.loads(json.dumps(preset.config))


def _layer_kind(cfg: Dict[str, Any], idx: int) -> str:
    lin = cfg.get("linear_attn_config") or {}
    if idx in (lin.get("kda_layers") or []):
        return "kda"
    ltypes = cfg.get("layer_types") or []
    if idx < len(ltypes):
        lt = str(ltypes[idx]).lower()
        if "lightning" in lt or ("linear" in lt and "minimax" in str(cfg.get("model_type", "")).lower()):
            return "lightning"
        if "kda" in lt:
            return "kda"
        if "linear" in lt or "deltanet" in lt or "gdn" in lt:
            return "gdn"
        if "sliding" in lt:
            return "sliding"
    if int(cfg.get("kv_lora_rank", 0) or 0) > 0:
        return "mla"
    return "gqa"


def _alibi_slopes(num_heads: int) -> np.ndarray:
    exps = np.arange(1, num_heads + 1, dtype=np.float64)
    return np.power(2.0, -8.0 * exps / float(num_heads))


def _add_tensor(
    raw_map: Dict[str, Tuple[str, List[int], bytes]],
    f64_map: Dict[str, np.ndarray],
    name: str,
    arr: np.ndarray,
    *,
    dtype_mode: str = "bf16",
) -> None:
    arr64 = np.asarray(arr, dtype=np.float64)
    f64_map[name] = arr64
    if dtype_mode == "f32":
        f32 = np.ascontiguousarray(arr64, dtype=np.float32)
        raw_map[name] = ("F32", list(f32.shape), f32.tobytes())
    elif dtype_mode == "fp8_block" and arr64.ndim == 2 and arr64.shape[0] % 128 == 0 and arr64.shape[1] % 128 == 0:
        q8, sinv = _f64_to_fp8_e4m3_block(arr64)
        raw_map[name] = ("F8_E4M3", list(q8.shape), np.ascontiguousarray(q8).tobytes())
        raw_map[f"{name}_scale_inv"] = ("F32", list(sinv.shape), np.ascontiguousarray(sinv).tobytes())
    else:
        u16 = np.ascontiguousarray(_f64_to_bf16_u16(arr64))
        raw_map[name] = ("BF16", list(u16.shape), u16.tobytes())


def _rand_w(rng: np.random.Generator, out_d: int, in_d: int, gain: float = 1.0) -> np.ndarray:
    return rng.normal(0.0, gain / math.sqrt(max(1, in_d)), size=(out_d, in_d))


def _populate_mixer_weights(
    cfg: Dict[str, Any],
    idx: int,
    rng: np.random.Generator,
    raw_map: Dict[str, Tuple[str, List[int], bytes]],
    f64_map: Dict[str, np.ndarray],
) -> None:
    h = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    out_gain = 1.0 / math.sqrt(2.0 * n_layers)
    kind = _layer_kind(cfg, idx)
    p = f"model.layers.{idx}"
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg.get("num_key_value_heads", hq))
    hd = int(cfg.get("head_dim", h // hq))
    if kind in ("gqa", "sliding", "lightning"):
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.q_proj.weight", _rand_w(rng, hq * hd, h))
        kh = hq if kind == "lightning" else hkv
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.k_proj.weight", _rand_w(rng, kh * hd, h))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.v_proj.weight", _rand_w(rng, kh * hd, h))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.o_proj.weight", _rand_w(rng, h, hq * hd, out_gain))
        if kind == "lightning":
            slopes = np.asarray(cfg.get("lightning_slopes") or _alibi_slopes(hq), dtype=np.float64)
            _add_tensor(raw_map, f64_map, f"{p}.self_attn.slope_rate", slopes, dtype_mode="f32")
    elif kind == "mla":
        ql = int(cfg["q_lora_rank"])
        kvl = int(cfg["kv_lora_rank"])
        qkn = int(cfg["qk_nope_head_dim"])
        qkr = int(cfg["qk_rope_head_dim"])
        vd = int(cfg["v_head_dim"])
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.q_a_proj.weight", _rand_w(rng, ql, h))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.q_b_proj.weight", _rand_w(rng, hq * (qkn + qkr), ql))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.kv_a_proj_with_mqa.weight", _rand_w(rng, kvl + qkr, h))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.kv_b_proj.weight", _rand_w(rng, hq * (qkn + vd), kvl))
        _add_tensor(raw_map, f64_map, f"{p}.self_attn.o_proj.weight", _rand_w(rng, h, hq * vd, out_gain))
        if cfg.get("index_n_heads") is not None:
            ih = int(cfg["index_n_heads"])
            ihd = int(cfg.get("index_head_dim", 32))
            _add_tensor(raw_map, f64_map, f"{p}.self_attn.indexer.wq_b.weight", _rand_w(rng, ih * ihd, ql))
    else:
        lcfg = cfg.get("linear_attn_config") or {}
        lh = int(lcfg.get("num_heads", hq))
        lhd = int(lcfg.get("head_dim", hd))
        d = lh * lhd
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.q_proj.weight", _rand_w(rng, d, h))
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.k_proj.weight", _rand_w(rng, d, h))
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.v_proj.weight", _rand_w(rng, d, h))
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.a_proj.weight", _rand_w(rng, d if kind == "kda" else lh, h))
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.b_proj.weight", _rand_w(rng, lh, h))
        _add_tensor(raw_map, f64_map, f"{p}.linear_attn.o_proj.weight", _rand_w(rng, h, d, out_gain))


def _populate_ffn_weights(
    cfg: Dict[str, Any],
    idx: int,
    rng: np.random.Generator,
    quant_mode: str,
    raw_map: Dict[str, Tuple[str, List[int], bytes]],
    f64_map: Dict[str, np.ndarray],
) -> None:
    h = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    out_gain = 1.0 / math.sqrt(2.0 * n_layers)
    p = f"model.layers.{idx}.mlp"
    n_exp = int(cfg.get("n_routed_experts", 0) or 0)
    if n_exp > 0:
        mi = int(cfg.get("moe_intermediate_size", cfg["intermediate_size"]))
        latent = int(cfg.get("moe_latent_size", 0) or 0)
        eh = latent if latent > 0 else h
        _add_tensor(raw_map, f64_map, f"{p}.gate.weight", _rand_w(rng, n_exp, h, gain=2.0), dtype_mode="f32")
        if cfg.get("use_routing_bias", False):
            bias = np.linspace(-0.35, 0.35, n_exp, dtype=np.float64)
            _add_tensor(raw_map, f64_map, f"{p}.gate.e_score_correction_bias", bias, dtype_mode="f32")
        if latent > 0:
            _add_tensor(raw_map, f64_map, f"{p}.latent_down.weight", _rand_w(rng, latent, h))
            _add_tensor(raw_map, f64_map, f"{p}.latent_up.weight", _rand_w(rng, h, latent))
        wmode = "fp8_block" if quant_mode == "fp8_block" else "bf16"
        for e in range(n_exp):
            ep = f"{p}.experts.{e}"
            _add_tensor(raw_map, f64_map, f"{ep}.gate_proj.weight", _rand_w(rng, mi, eh), dtype_mode=wmode)
            _add_tensor(raw_map, f64_map, f"{ep}.up_proj.weight", _rand_w(rng, mi, eh), dtype_mode=wmode)
            _add_tensor(raw_map, f64_map, f"{ep}.down_proj.weight", _rand_w(rng, eh, mi, out_gain), dtype_mode=wmode)
        if int(cfg.get("n_shared_experts", 0) or 0) > 0:
            si = int(cfg.get("shared_expert_intermediate_size", mi))
            sp = f"{p}.shared_experts"
            _add_tensor(raw_map, f64_map, f"{sp}.gate_proj.weight", _rand_w(rng, si, h))
            _add_tensor(raw_map, f64_map, f"{sp}.up_proj.weight", _rand_w(rng, si, h))
            _add_tensor(raw_map, f64_map, f"{sp}.down_proj.weight", _rand_w(rng, h, si, out_gain))
        return
    inter = int(cfg["intermediate_size"])
    _add_tensor(raw_map, f64_map, f"{p}.gate_proj.weight", _rand_w(rng, inter, h))
    _add_tensor(raw_map, f64_map, f"{p}.up_proj.weight", _rand_w(rng, inter, h))
    _add_tensor(raw_map, f64_map, f"{p}.down_proj.weight", _rand_w(rng, h, inter, out_gain))


def make_weights(
    cfg: Dict[str, Any],
    hf_dir: Path,
    seed: int,
    *,
    quant_mode: str,
    total_size_bytes: int,
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Emit deterministic config.json, model.safetensors, and index JSON."""
    hf_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    h, v, n_layers = int(cfg["hidden_size"]), int(cfg["vocab_size"]), int(cfg["num_hidden_layers"])
    is_gemma = bool(cfg.get("use_gemma_norm", False))
    raw_map: Dict[str, Tuple[str, List[int], bytes]] = {}
    f64_map: Dict[str, np.ndarray] = {}
    _add_tensor(raw_map, f64_map, "model.embed_tokens.weight", rng.normal(0.0, 0.5, size=(v, h)))
    for i in range(n_layers):
        base = 0.0 if is_gemma else 1.0
        _add_tensor(raw_map, f64_map, f"model.layers.{i}.input_layernorm.weight", base + rng.normal(0.0, 0.02, h))
        _add_tensor(raw_map, f64_map, f"model.layers.{i}.post_attention_layernorm.weight", base + rng.normal(0.0, 0.02, h))
        _populate_mixer_weights(cfg, i, rng, raw_map, f64_map)
        _populate_ffn_weights(cfg, i, rng, quant_mode, raw_map, f64_map)
    _add_tensor(raw_map, f64_map, "model.norm.weight", (0.0 if is_gemma else 1.0) + rng.normal(0.0, 0.02, h))
    if not bool(cfg.get("tie_word_embeddings", False)):
        _add_tensor(raw_map, f64_map, "lm_head.weight", _rand_w(rng, v, h))
    ordered = {k: raw_map[k] for k in sorted(raw_map)}
    cfg_path = hf_dir / "config.json"
    st_path = hf_dir / "model.safetensors"
    idx_path = hf_dir / "model.safetensors.index.json"
    _write_json_lf(cfg_path, cfg)
    bp.write_synthetic_safetensors(st_path, ordered)
    _write_json_lf(idx_path, {"metadata": {"total_size": int(total_size_bytes)}, "weight_map": {k: "model.safetensors" for k in ordered}})
    shas = {
        "config.json": _sha256_file(cfg_path),
        "model.safetensors": _sha256_file(st_path),
        "model.safetensors.index.json": _sha256_file(idx_path),
    }
    return f64_map, shas


def _invoke_forge(argv: Sequence[str]) -> Tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out_buf), contextlib.redirect_stderr(err_buf):
        rc = int(bf.main(list(argv)))
    return rc, out_buf.getvalue(), err_buf.getvalue()


def run_forge(hf_dir: Path, work_dir: Path, *, kernels_dir: Path = DEFAULT_KERNELS_DIR) -> Dict[str, Any]:
    """Run banz_forge inspect, lever-plan (TP1/4/8), mme-plan --p7, and bake-mme --dry-run."""
    work_dir.mkdir(parents=True, exist_ok=True)
    spec_path = work_dir / "spec.json"
    rc_ins, out_ins, err_ins = _invoke_forge([
        "--kernels-dir", str(kernels_dir),
        "inspect", str(hf_dir), "--out", str(spec_path), "--json",
    ])
    if rc_ins != 0:
        raise RuntimeError(f"banz_forge inspect failed (rc={rc_ins}): {err_ins or out_ins}")
    ins_doc = json.loads(out_ins)
    spec = ins_doc["spec"]
    plans: Dict[int, Dict[str, Any]] = {}
    for tp in (1, 4, 8):
        wrap_path = work_dir / f"wrap_tp{tp}.sh"
        rc_lp, out_lp, err_lp = _invoke_forge([
            "--kernels-dir", str(kernels_dir),
            "lever-plan", str(spec_path), "--tp", str(tp), "--emit-wrapper", str(wrap_path), "--json",
        ])
        if rc_lp != 0:
            raise RuntimeError(f"banz_forge lever-plan --tp {tp} failed (rc={rc_lp}): {err_lp or out_lp}")
        plans[tp] = json.loads(out_lp)
    mme_path = work_dir / "mme_p7.json"
    rc_mme, out_mme, err_mme = _invoke_forge([
        "mme-plan", str(spec_path), "--p7", "--tp", "1,4,8", "--out", str(mme_path),
    ])
    if rc_mme != 0:
        raise RuntimeError(f"banz_forge mme-plan --p7 failed (rc={rc_mme}): {err_mme or out_mme}")
    mme_plan = json.loads(mme_path.read_text(encoding="utf-8"))
    default_tp = int(spec["sharding"]["default_tp"])
    rc_bk, out_bk, err_bk = _invoke_forge([
        "bake-mme", str(hf_dir), "--tp", str(default_tp),
        "--out-dir", str(work_dir / "bake"), "--dry-run", "--json",
    ])
    if rc_bk != 0:
        raise RuntimeError(f"banz_forge bake-mme --dry-run failed (rc={rc_bk}): {err_bk or out_bk}")
    return {
        "arch_family": ins_doc["arch_family"],
        "spec": spec,
        "plans": plans,
        "mme_plan": mme_plan,
        "bake_plan": json.loads(out_bk),
    }


def _check_expected(spec: Dict[str, Any], arch_family: str, expected: Dict[str, Any]) -> List[str]:
    errs: List[str] = []
    dims = spec["dimensions"]
    rec = dims["recurrent"]
    moe = dims["ffn"]["moe"]
    actuals: Dict[str, Any] = {
        "arch_family": arch_family,
        "attention_kind": dims["attention"]["kind"],
        "recurrent_kind": rec.get("kind") if rec.get("enabled") else None,
        "default_tp": spec["sharding"]["default_tp"],
        "moe_enabled": bool(moe.get("enabled", False)),
        "scoring_func": moe.get("scoring_func"),
        "n_group": moe.get("n_group"),
        "topk_group": moe.get("topk_group"),
        "recurrent_layers": spec["layer_schedule"].get("recurrent_layers"),
        "attention_layers": spec["layer_schedule"].get("attention_layers"),
        "moe_latent_size": moe.get("moe_latent_size"),
        "max_position_embeddings": spec["architecture"]["max_position_embeddings"],
        "prefill_num_experts_per_tok": moe.get("prefill_num_experts_per_tok"),
        "decode_num_experts_per_tok": moe.get("decode_num_experts_per_tok"),
        "kv_cache_dtype": spec["kv_cache"]["dtype"],
        "norm_type": dims["norm"]["type"],
        "attn_logit_softcap": dims["attention"].get("attn_logit_softcap"),
        "final_logit_softcap": spec["architecture"].get("final_logit_softcap"),
    }
    for key, want in expected.items():
        if actuals.get(key) != want:
            errs.append(f"expected {key}={want!r}, got {actuals.get(key)!r}")
    return errs


def _check_kernel_entries(
    req_ops: Sequence[str],
    kernels_dir: Path,
    abi_path: Path,
) -> Tuple[List[str], List[str], List[str], str]:
    unknown_ops: List[str] = []
    staged_pending: List[str] = []
    errors: List[str] = []
    abi_names: Optional[set[str]] = None
    abi_source = "kernels_src_scan"
    if abi_path.is_file():
        abi_doc = json.loads(abi_path.read_text(encoding="utf-8"))
        entries = abi_doc.get("kernels", abi_doc) if isinstance(abi_doc, dict) else {}
        abi_names = set(entries.keys()) if isinstance(entries, dict) else {str(e.get("file", "")) for e in entries}
        abi_source = "kernel_abi.json"
    for op in req_ops:
        if op not in bf.OP_TO_KERNEL:
            unknown_ops.append(op)
            continue
        kfile = bf.OP_TO_KERNEL[op][0]
        kpath = kernels_dir / kfile
        if kpath.is_file():
            if abi_names is not None and kfile not in abi_names:
                errors.append(f"kernel missing from kernel_abi.json: {kfile}")
            elif abi_names is None and not re.search(r"\bvoid\s+main\s*\(", kpath.read_text(encoding="utf-8", errors="replace")):
                errors.append(f"kernel missing TPC void main(...) entrypoint: {kfile}")
        elif kfile in STAGED_PENDING_ALLOWLIST:
            staged_pending.append(kfile)
        else:
            errors.append(f"required kernel missing on disk: {kfile} (op={op})")
    return unknown_ops, staged_pending, errors, abi_source


def validate_abi(
    forge_out: Dict[str, Any],
    expected: Dict[str, Any],
    *,
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
    abi_path: Path = DEFAULT_ABI_PATH,
) -> Dict[str, Any]:
    """Validate ModelSpec schema, required ops, kernel ABIs, topology, bake-mme, and wrappers."""
    spec = forge_out["spec"]
    schema_errs = bf.validate_spec_against_schema(spec)
    req_ops = bf.required_ops_for_spec(spec)
    unknown_ops, staged_pending, errors, abi_source = _check_kernel_entries(req_ops, kernels_dir, abi_path)
    errors.extend(_check_expected(spec, forge_out["arch_family"], expected))
    if int(spec["architecture"]["hidden_size"]) % 128 != 0:
        errors.append("hidden_size must be a multiple of 128 for Gaudi 2 TPC vectorization")
    for tp, plan in forge_out["plans"].items():
        if "topology" not in plan or int(plan["topology"]["ranks"]) != tp:
            errors.append(f"lever-plan tp={tp} missing matching topology block")
        runner_name = Path(str(plan["runner_binary_hint"])).name
        accepted = RUNNER_ACCEPTED_MAP.get(runner_name)
        if accepted is None:
            errors.append(f"unrecognized runner binary hint: {runner_name}")
            continue
        for key in re.findall(r"--lever\s+([a-zA-Z0-9_]+)=", str(plan["deploy_wrapper_sh"])):
            if key not in accepted:
                errors.append(f"tp={tp} wrapper emits unaccepted lever '{key}' for {runner_name}")
    default_tp = int(spec["sharding"]["default_tp"])
    if default_tp == 8:
        topo = spec["sharding"].get("topology") or {}
        if topo.get("hbm_total_gib") != 768 or len(topo.get("roce_pairs") or []) != 28:
            errors.append("TP8 spec missing 768 GiB topology with 28 RoCE pairs")
    bake = forge_out["bake_plan"]
    hint_name = Path(str(forge_out["plans"][default_tp]["mme_plan_hint"])).name
    if bake.get("mme_plan_hint_filename") != hint_name or not Path(str(bake.get("shapes_json", ""))).is_file():
        errors.append(f"bake-mme dry-run mismatch: expected {hint_name}, got {bake.get('mme_plan_hint_filename')}")
    pf_k, dc_k = bf.get_phase_moe_topk(spec["dimensions"]["ffn"]["moe"])
    if spec["dimensions"]["ffn"]["moe"].get("enabled") and pf_k != dc_k:
        mme_plan = forge_out["mme_plan"]
        roles = {r for s in mme_plan["shapes"] for r in s["roles"]}
        need = {
            "moe_expert_w13_gate_up_prefill",
            "moe_expert_w2_down_prefill",
            "moe_expert_w13_gate_up_decode",
            "moe_expert_w2_down_decode",
        }
        if "moe_phase_m_buckets" not in mme_plan or not need.issubset(roles):
            errors.append("asymmetric MoE missing per-phase MME buckets or roles")
    return {
        "schema_error_count": len(schema_errs),
        "unknown_op_count": len(unknown_ops),
        "required_op_count": len(req_ops),
        "abi_source": abi_source,
        "staged_pending_elfs": sorted(set(staged_pending)),
        "errors": [*schema_errs, *(f"unknown op: {u}" for u in unknown_ops), *errors],
    }


def _rms_norm(x: np.ndarray, w: np.ndarray, eps: float, gemma: bool, bf16: bool) -> np.ndarray:
    xq = _q_bf16(x, bf16)
    wq = _q_bf16(w, bf16)
    scale = (1.0 + wq) if gemma else wq
    inv = 1.0 / np.sqrt(np.mean(xq * xq, axis=-1, keepdims=True) + eps)
    return _q_bf16(xq * inv * scale, bf16)


def _linear(x: np.ndarray, w: np.ndarray, bf16: bool) -> np.ndarray:
    return _q_bf16(_q_bf16(x, bf16) @ _q_bf16(w, bf16).T, bf16)


def _apply_rope(x: np.ndarray, theta: float) -> np.ndarray:
    t, _, d = x.shape
    half = d // 2
    freqs = 1.0 / np.power(theta, (2.0 * np.arange(half, dtype=np.float64)) / max(1, d))
    ang = np.arange(t, dtype=np.float64)[:, None] * freqs[None, :]
    c, s = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x0, x1 = x[..., :half], x[..., half:2 * half]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


def _sdpa_causal(q: np.ndarray, k: np.ndarray, v: np.ndarray, window: int, softcap: float, bf16: bool) -> np.ndarray:
    t, hq, d = q.shape
    hkv = k.shape[1]
    rep = hq // hkv
    k_exp = np.repeat(k, rep, axis=1)
    v_exp = np.repeat(v, rep, axis=1)
    scores = np.einsum("thd,shd->hts", q, k_exp) / math.sqrt(max(1, d))
    if softcap > 0.0:
        scores = softcap * np.tanh(scores / softcap)
    i_idx = np.arange(t)[:, None]
    j_idx = np.arange(t)[None, :]
    mask = j_idx > i_idx
    if window > 0:
        mask = mask | ((i_idx - j_idx) >= window)
    scores = np.where(mask[None, :, :], -1e30, scores)
    scores = scores - np.max(scores, axis=-1, keepdims=True)
    probs = _q_bf16(np.exp(scores), bf16)
    probs = probs / np.sum(probs, axis=-1, keepdims=True)
    return _q_bf16(np.einsum("hts,shd->thd", probs, v_exp), bf16)


def _lightning_recurrent(q: np.ndarray, k: np.ndarray, v: np.ndarray, slopes: np.ndarray) -> np.ndarray:
    t, h, d = q.shape
    state = np.zeros((h, d, d), dtype=np.float64)
    decay = np.exp(-slopes)[:, None, None]
    out = np.zeros((t, h, d), dtype=np.float64)
    for step in range(t):
        state = decay * state + np.einsum("hd,he->hde", k[step], v[step])
        out[step] = np.einsum("hd,hde->he", q[step], state)
    return out


def _lightning_chunked(q: np.ndarray, k: np.ndarray, v: np.ndarray, slopes: np.ndarray, chunk: int) -> np.ndarray:
    t, h, d = q.shape
    state = np.zeros((h, d, d), dtype=np.float64)
    out = np.zeros((t, h, d), dtype=np.float64)
    for start in range(0, t, chunk):
        end = min(t, start + chunk)
        c = end - start
        qc, kc, vc = q[start:end], k[start:end], v[start:end]
        pos = np.arange(c, dtype=np.float64)
        diff = pos[:, None] - pos[None, :]
        tri = np.where(diff >= 0, np.exp(-slopes[:, None, None] * np.maximum(diff, 0.0)[None, :, :]), 0.0)
        qk = np.einsum("ihd,jhd->hij", qc, kc) * tri
        o_intra = np.einsum("hij,jhe->ihe", qk, vc)
        gamma = np.exp(-slopes[None, :] * (pos[:, None] + 1.0))
        o_inter = np.einsum("ihd,hde->ihe", qc * gamma[:, :, None], state)
        out[start:end] = o_intra + o_inter
        k_decay = np.exp(-slopes[None, :] * (c - 1.0 - pos[:, None]))
        state = np.exp(-slopes * c)[:, None, None] * state + np.einsum("ihd,ihe->hde", kc * k_decay[:, :, None], vc)
    return out


def _delta_recurrent(q: np.ndarray, k: np.ndarray, v: np.ndarray, alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    t, h, d = q.shape
    state = np.zeros((h, d, d), dtype=np.float64)
    out = np.zeros((t, h, d), dtype=np.float64)
    for step in range(t):
        dec = state * alpha[step, :, :, None]
        pred = np.einsum("hd,hde->he", k[step], dec)
        state = dec + np.einsum("h,hd,he->hde", beta[step], k[step], v[step] - pred)
        out[step] = np.einsum("hd,hde->he", q[step], state)
    return out


def _delta_chunked(q: np.ndarray, k: np.ndarray, v: np.ndarray, alpha: np.ndarray, beta: np.ndarray, chunk: int) -> np.ndarray:
    t, h, d = q.shape
    state = np.zeros((h, d, d), dtype=np.float64)
    out = np.zeros((t, h, d), dtype=np.float64)
    for start in range(0, t, chunk):
        end = min(t, start + chunk)
        c = end - start
        eye = np.eye(c, dtype=np.float64)
        for hi in range(h):
            qc, kc, vc = q[start:end, hi], k[start:end, hi], v[start:end, hi]
            gc = np.cumsum(np.log(alpha[start:end, hi]), axis=0)
            bc = beta[start:end, hi]
            lower = np.zeros((c, c), dtype=np.float64)
            qk = np.zeros((c, c), dtype=np.float64)
            for i in range(c):
                for j in range(i + 1):
                    dec_ij = np.exp(gc[i] - gc[j])
                    qk[i, j] = np.dot(qc[i] * dec_ij, kc[j])
                    if j < i:
                        lower[i, j] = bc[i] * np.dot(kc[i] * dec_ij, kc[j])
            u = np.linalg.solve(eye + lower, bc[:, None] * vc)
            w = np.linalg.solve(eye + lower, bc[:, None] * (kc * np.exp(gc)))
            v_new = u - w @ state[hi]
            out[start:end, hi] = (qc * np.exp(gc)) @ state[hi] + qk @ v_new
            g_end = gc[-1]
            state[hi] = np.exp(g_end)[:, None] * state[hi] + (kc * np.exp(g_end[None, :] - gc)).T @ v_new
    return out


def _run_mixer(
    cfg: Dict[str, Any],
    idx: int,
    x: np.ndarray,
    w: Dict[str, np.ndarray],
    mode: str,
    bf16: bool,
) -> np.ndarray:
    t = x.shape[0]
    p = f"model.layers.{idx}"
    kind = _layer_kind(cfg, idx)
    hq = int(cfg["num_attention_heads"])
    hkv = int(cfg.get("num_key_value_heads", hq))
    hd = int(cfg.get("head_dim", int(cfg["hidden_size"]) // hq))
    theta = float(cfg.get("rope_theta", 10000.0))
    softcap = float(cfg.get("attn_logit_softcapping") or cfg.get("attn_logit_softcap") or 0.0)
    if kind in ("gqa", "sliding"):
        q = _apply_rope(_linear(x, w[f"{p}.self_attn.q_proj.weight"], bf16).reshape(t, hq, hd), theta)
        k = _apply_rope(_linear(x, w[f"{p}.self_attn.k_proj.weight"], bf16).reshape(t, hkv, hd), theta)
        v = _linear(x, w[f"{p}.self_attn.v_proj.weight"], bf16).reshape(t, hkv, hd)
        win = int(cfg.get("sliding_window", 0) or 0) if kind == "sliding" else 0
        attn = _sdpa_causal(q, k, v, win, softcap, bf16).reshape(t, hq * hd)
        return _linear(attn, w[f"{p}.self_attn.o_proj.weight"], bf16)
    if kind == "mla":
        qkn, qkr, vd = int(cfg["qk_nope_head_dim"]), int(cfg["qk_rope_head_dim"]), int(cfg["v_head_dim"])
        kvl = int(cfg["kv_lora_rank"])
        q_lat = _linear(x, w[f"{p}.self_attn.q_a_proj.weight"], bf16)
        q_full = _linear(q_lat, w[f"{p}.self_attn.q_b_proj.weight"], bf16).reshape(t, hq, qkn + qkr)
        kv_a = _linear(x, w[f"{p}.self_attn.kv_a_proj_with_mqa.weight"], bf16)
        kv_b = _linear(kv_a[:, :kvl], w[f"{p}.self_attn.kv_b_proj.weight"], bf16).reshape(t, hq, qkn + vd)
        k_rope = np.repeat(_apply_rope(kv_a[:, kvl:].reshape(t, 1, qkr), theta), hq, axis=1)
        q = np.concatenate([q_full[..., :qkn], _apply_rope(q_full[..., qkn:], theta)], axis=-1)
        k = np.concatenate([kv_b[..., :qkn], k_rope], axis=-1)
        attn = _sdpa_causal(q, k, kv_b[..., qkn:], 0, softcap, bf16).reshape(t, hq * vd)
        return _linear(attn, w[f"{p}.self_attn.o_proj.weight"], bf16)
    if kind == "lightning":
        q = _linear(x, w[f"{p}.self_attn.q_proj.weight"], bf16).reshape(t, hq, hd)
        k = _linear(x, w[f"{p}.self_attn.k_proj.weight"], bf16).reshape(t, hq, hd)
        v = _linear(x, w[f"{p}.self_attn.v_proj.weight"], bf16).reshape(t, hq, hd)
        slopes = w[f"{p}.self_attn.slope_rate"]
        fn = _lightning_chunked if mode == "chunked" else _lightning_recurrent
        out = fn(q, k, v, slopes, DEFAULT_CHUNK_SIZE) if mode == "chunked" else fn(q, k, v, slopes)
        return _linear(_q_bf16(out.reshape(t, hq * hd), bf16), w[f"{p}.self_attn.o_proj.weight"], bf16)
    lcfg = cfg.get("linear_attn_config") or {}
    lh, lhd = int(lcfg.get("num_heads", hq)), int(lcfg.get("head_dim", hd))
    q = _linear(x, w[f"{p}.linear_attn.q_proj.weight"], bf16).reshape(t, lh, lhd)
    k = _linear(x, w[f"{p}.linear_attn.k_proj.weight"], bf16).reshape(t, lh, lhd)
    k = k / (np.linalg.norm(k, axis=-1, keepdims=True) + 1e-6)
    v = _linear(x, w[f"{p}.linear_attn.v_proj.weight"], bf16).reshape(t, lh, lhd)
    a_raw = _linear(x, w[f"{p}.linear_attn.a_proj.weight"], bf16)
    alpha = 0.5 + 0.45 / (1.0 + np.exp(-a_raw))
    alpha = alpha.reshape(t, lh, lhd) if kind == "kda" else np.broadcast_to(alpha.reshape(t, lh, 1), (t, lh, lhd))
    beta = 0.5 / (1.0 + np.exp(-_linear(x, w[f"{p}.linear_attn.b_proj.weight"], bf16))).reshape(t, lh)
    out = _delta_chunked(q, k, v, alpha, beta, DEFAULT_CHUNK_SIZE) if mode == "chunked" else _delta_recurrent(q, k, v, alpha, beta)
    return _linear(_q_bf16(out.reshape(t, lh * lhd), bf16), w[f"{p}.linear_attn.o_proj.weight"], bf16)


def _act_gated(gate: np.ndarray, up: np.ndarray, act: str, bf16: bool) -> np.ndarray:
    if act in ("geglu", "gelu", "gelu_pytorch_tanh"):
        c = math.sqrt(2.0 / math.pi)
        g = 0.5 * gate * (1.0 + np.tanh(c * (gate + 0.044715 * gate * gate * gate)))
    else:
        g = gate / (1.0 + np.exp(-gate))
    return _q_bf16(g * up, bf16)


def _select_moe_topk(scores: np.ndarray, k: int, n_group: int, topk_group: int) -> np.ndarray:
    t, e = scores.shape
    if n_group > 1 and topk_group > 0 and e % n_group == 0:
        gs = e // n_group
        gmax = scores.reshape(t, n_group, gs).max(axis=-1)
        keep_g = np.argsort(-gmax, axis=-1)[:, :topk_group]
        masked = np.full_like(scores, -1e30)
        for ti in range(t):
            for gi in keep_g[ti]:
                masked[ti, gi * gs:(gi + 1) * gs] = scores[ti, gi * gs:(gi + 1) * gs]
        return np.argsort(-masked, axis=-1)[:, :k]
    return np.argsort(-scores, axis=-1)[:, :k]


def _run_ffn(
    cfg: Dict[str, Any],
    idx: int,
    x: np.ndarray,
    w: Dict[str, np.ndarray],
    *,
    phase: str,
    bf16: bool,
) -> Tuple[np.ndarray, int]:
    p = f"model.layers.{idx}.mlp"
    act = str(cfg.get("hidden_act", "silu")).lower()
    n_exp = int(cfg.get("n_routed_experts", 0) or 0)
    if n_exp <= 0:
        hid = _act_gated(_linear(x, w[f"{p}.gate_proj.weight"], bf16), _linear(x, w[f"{p}.up_proj.weight"], bf16), act, bf16)
        return _linear(hid, w[f"{p}.down_proj.weight"], bf16), 0
    base_k = int(cfg.get("num_experts_per_tok", 2))
    k = int(cfg.get(f"{phase}_num_experts_per_tok") or base_k)
    logits = _linear(x, w[f"{p}.gate.weight"], False)
    if str(cfg.get("scoring_func", "softmax")).lower() == "sigmoid":
        probs = 1.0 / (1.0 + np.exp(-logits))
        sel_scores = probs + w[f"{p}.gate.e_score_correction_bias"][None, :] if f"{p}.gate.e_score_correction_bias" in w else probs
    else:
        shifted = logits - np.max(logits, axis=-1, keepdims=True)
        ex = np.exp(shifted)
        probs = ex / np.sum(ex, axis=-1, keepdims=True)
        sel_scores = probs
    topk = _select_moe_topk(sel_scores, k, int(cfg.get("n_group", 0) or 0), int(cfg.get("topk_group", 0) or 0))
    tw = np.take_along_axis(probs, topk, axis=-1)
    if bool(cfg.get("norm_topk_prob", True)):
        tw = tw / np.maximum(np.sum(tw, axis=-1, keepdims=True), 1e-12)
    latent = int(cfg.get("moe_latent_size", 0) or 0)
    xin = _linear(x, w[f"{p}.latent_down.weight"], bf16) if latent > 0 else x
    acc = np.zeros_like(xin)
    for ti in range(x.shape[0]):
        row = xin[ti:ti + 1]
        for slot in range(k):
            ei = int(topk[ti, slot])
            ep = f"{p}.experts.{ei}"
            hid = _act_gated(_linear(row, w[f"{ep}.gate_proj.weight"], bf16), _linear(row, w[f"{ep}.up_proj.weight"], bf16), act, bf16)
            acc[ti] += tw[ti, slot] * _linear(hid, w[f"{ep}.down_proj.weight"], bf16)[0]
    out = _linear(acc, w[f"{p}.latent_up.weight"], bf16) if latent > 0 else acc
    if int(cfg.get("n_shared_experts", 0) or 0) > 0:
        sp = f"{p}.shared_experts"
        sh = _act_gated(_linear(x, w[f"{sp}.gate_proj.weight"], bf16), _linear(x, w[f"{sp}.up_proj.weight"], bf16), act, bf16)
        out = out + _linear(sh, w[f"{sp}.down_proj.weight"], bf16)
    return _q_bf16(out, bf16), k


def fp64_reference(
    cfg: Dict[str, Any],
    weights_f64: Dict[str, np.ndarray],
    toks: Sequence[int],
    mode: str = "recurrent",
    *,
    phase: str = "prefill",
    bf16: bool = False,
) -> Tuple[np.ndarray, int]:
    """Run vectorized FP64 (or IEEE-RNE BF16-emulated) 2..4 layer transformer reference."""
    eps = float(cfg.get("rms_norm_eps", 1e-6))
    gemma = bool(cfg.get("use_gemma_norm", False))
    h = _q_bf16(weights_f64["model.embed_tokens.weight"][np.asarray(toks, dtype=np.int64)], bf16)
    active_k = 0
    for i in range(int(cfg["num_hidden_layers"])):
        n1 = _rms_norm(h, weights_f64[f"model.layers.{i}.input_layernorm.weight"], eps, gemma, bf16)
        h = _q_bf16(h + _run_mixer(cfg, i, n1, weights_f64, mode, bf16), bf16)
        n2 = _rms_norm(h, weights_f64[f"model.layers.{i}.post_attention_layernorm.weight"], eps, gemma, bf16)
        ffn_out, active_k = _run_ffn(cfg, i, n2, weights_f64, phase=phase, bf16=bf16)
        h = _q_bf16(h + ffn_out, bf16)
    hf = _rms_norm(h, weights_f64["model.norm.weight"], eps, gemma, bf16)
    lm_w = weights_f64["model.embed_tokens.weight"] if bool(cfg.get("tie_word_embeddings", False)) else weights_f64["lm_head.weight"]
    logits = _linear(hf, lm_w, bf16)
    fcap = float(cfg.get("final_logit_softcapping") or cfg.get("final_logit_softcap") or 0.0)
    if fcap > 0.0:
        logits = fcap * np.tanh(logits / fcap)
    return logits, active_k


def parity_check(cfg: Dict[str, Any], weights_f64: Dict[str, np.ndarray], seed: int) -> Dict[str, Any]:
    """Verify FP64 recurrent-vs-chunked (<1e-10) and BF16-vs-FP64 cosine (>=0.9999)."""
    rng = np.random.default_rng(seed + 7919)
    toks = [int(x) for x in rng.integers(0, int(cfg["vocab_size"]), size=DEFAULT_SEQ_LEN)]
    has_rec = any(_layer_kind(cfg, i) in ("kda", "gdn", "lightning") for i in range(int(cfg["num_hidden_layers"])))
    y_rec, pf_k = fp64_reference(cfg, weights_f64, toks, mode="recurrent", phase="prefill", bf16=False)
    y_chk, _ = fp64_reference(cfg, weights_f64, toks, mode="chunked", phase="prefill", bf16=False)
    y_bf16, _ = fp64_reference(cfg, weights_f64, toks, mode="recurrent", phase="prefill", bf16=True)
    _, dc_k = fp64_reference(cfg, weights_f64, toks[:1], mode="recurrent", phase="decode", bf16=False)
    rec_diff = float(np.max(np.abs(y_rec - y_chk)))
    a, b = y_rec.ravel(), y_bf16.ravel()
    cos = float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))
    bf16_max_abs = float(np.max(np.abs(a - b)))
    errors: List[str] = []
    if not np.all(np.isfinite(y_rec)):
        errors.append("non-finite values in FP64 reference logits")
    if rec_diff >= FP64_REC_CHUNK_TOL:
        errors.append(f"recurrent vs chunked max_abs={rec_diff:.3e} >= {FP64_REC_CHUNK_TOL:.1e}")
    if cos < BF16_COS_MIN:
        errors.append(f"BF16 vs FP64 cosine={cos:.6f} < {BF16_COS_MIN:.4f}")
    if cfg.get("prefill_num_experts_per_tok") is not None and pf_k != int(cfg["prefill_num_experts_per_tok"]):
        errors.append(f"prefill active_k={pf_k} != {cfg['prefill_num_experts_per_tok']}")
    if cfg.get("decode_num_experts_per_tok") is not None and dc_k != int(cfg["decode_num_experts_per_tok"]):
        errors.append(f"decode active_k={dc_k} != {cfg['decode_num_experts_per_tok']}")
    return {
        "has_recurrent_layer": has_rec,
        "rec_vs_chunk_max_abs": rec_diff,
        "bf16_cosine": cos,
        "bf16_max_abs": bf16_max_abs,
        "prefill_active_k": pf_k,
        "decode_active_k": dc_k,
        "errors": errors,
    }


def _run_single_preset(
    preset: FamilyPreset,
    base_dir: Path,
    seed: int,
    *,
    kernels_dir: Path,
    abi_path: Path,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    cfg = make_config(preset, seed)
    hf_dir = base_dir / preset.preset_id / "hf"
    work_dir = base_dir / preset.preset_id / "forge"
    weights_f64, shas = make_weights(
        cfg,
        hf_dir,
        seed,
        quant_mode=preset.quant_mode,
        total_size_bytes=preset.weight_total_size_bytes,
    )
    forge_out = run_forge(hf_dir, work_dir, kernels_dir=kernels_dir)
    abi = validate_abi(forge_out, preset.expected, kernels_dir=kernels_dir, abi_path=abi_path)
    parity = parity_check(cfg, weights_f64, seed)
    all_errors = [*abi["errors"], *parity["errors"]]
    return {
        "preset_id": preset.preset_id,
        "display_name": preset.display_name,
        "status": "PASS" if not all_errors else "FAIL",
        "arch_family": forge_out["arch_family"],
        "default_tp": int(forge_out["spec"]["sharding"]["default_tp"]),
        "mme_p7_shapes": int(forge_out["mme_plan"]["unique_shape_count"]),
        "bake_dry_run_ok": bool(forge_out["bake_plan"]["dry_run"] and forge_out["bake_plan"]["returncode"] == 0),
        "artifact_sha256": shas,
        "abi": abi,
        "parity": parity,
        "errors": all_errors,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def run_lab(
    family_ids: Sequence[str],
    root: Path,
    seed: int = 1234,
    *,
    presets_dir: Path = PRESETS_DIR,
    kernels_dir: Path = DEFAULT_KERNELS_DIR,
    abi_path: Path = DEFAULT_ABI_PATH,
) -> Dict[str, Any]:
    """Execute the synthetic model lab for requested presets and write lab_report.json."""
    safe_root = assert_r47_root(root)
    all_presets = load_presets(presets_dir)
    if len(family_ids) == 1 and family_ids[0].lower() == "all":
        selected = all_presets
    else:
        wanted = [f.strip() for f in family_ids if f.strip()]
        by_id = {p.preset_id: p for p in all_presets}
        missing = [w for w in wanted if w not in by_id]
        if missing:
            raise ValueError(f"Unknown family preset(s): {', '.join(missing)}. Available: {', '.join(by_id)}")
        selected = [by_id[w] for w in wanted]

    safe_root.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    families: List[Dict[str, Any]] = []
    for preset in selected:
        entry = _run_single_preset(preset, safe_root, seed, kernels_dir=kernels_dir, abi_path=abi_path)
        var_results = [
            _run_single_preset(var, safe_root / preset.preset_id / "variants", seed + 100 + vi, kernels_dir=kernels_dir, abi_path=abi_path)
            for vi, var in enumerate(preset.variants)
        ]
        entry["variants"] = var_results
        if any(v["status"] != "PASS" for v in var_results):
            entry["status"] = "FAIL"
            for v in var_results:
                if v["errors"]:
                    entry["errors"].append(f"variant {v['preset_id']}: {v['errors'][0]}")
        families.append(entry)

    elapsed_sec = round(time.perf_counter() - t_start, 3)
    passed = sum(1 for f in families if f["status"] == "PASS")
    variant_total = sum(len(f["variants"]) for f in families)
    variant_passed = sum(1 for f in families for v in f["variants"] if v["status"] == "PASS")
    staged = sorted({
        elf
        for f in families
        for item in (f, *f["variants"])
        for elf in item["abi"]["staged_pending_elfs"]
    })
    rep = {
        "schema_version": 1,
        "format": "banz_synth_model_lab_report",
        "seed": int(seed),
        "root": str(safe_root),
        "status": "PASS" if passed == len(families) else "FAIL",
        "families_passed": passed,
        "families_total": len(families),
        "variants_passed": variant_passed,
        "variants_total": variant_total,
        "models_passed": passed + variant_passed,
        "models_total": len(families) + variant_total,
        "elapsed_seconds": elapsed_sec,
        "staged_pending_elfs": staged,
        "families": families,
    }
    _write_json_lf(safe_root / "lab_report.json", rep)
    return rep


def render_summary(rep: Dict[str, Any]) -> str:
    """Format a compact Unicode PASS/FAIL chart with zero em/en dashes."""
    lines = [
        f"Banz F1 Synthetic Model Lab: {rep['families_passed']}/{rep['families_total']} families "
        f"({rep['models_passed']}/{rep['models_total']} total models) {rep['status']} in {rep['elapsed_seconds']:.3f}s",
    ]
    for fam in rep["families"]:
        par = fam["parity"]
        mark = "[PASS]" if fam["status"] == "PASS" else "[FAIL]"
        rec_s = f"{par['rec_vs_chunk_max_abs']:.1e}" if par["has_recurrent_layer"] else "n/a"
        bar = "########" if fam["status"] == "PASS" else "XXXX...."
        lines.append(
            f"  {mark} {bar} {fam['display_name']:<52} TP{fam['default_tp']} "
            f"rec={rec_s:<7} cos={par['bf16_cosine']:.6f} ({fam['elapsed_ms']:.0f}ms)"
        )
        if fam["errors"]:
            lines.append(f"         first error: {fam['errors'][0]}")
    if rep["staged_pending_elfs"]:
        lines.append(f"  Staged pending ELFs (tracked, not yet in kernels/src): {', '.join(rep['staged_pending_elfs'])}")
    lines.append(f"  Report: {Path(rep['root']) / 'lab_report.json'}")
    return "\n".join(lines)


def clean_lab_root(root: Path) -> bool:
    """Remove an R47-validated synthetic model lab scratch directory."""
    safe_root = assert_r47_root(root)
    if safe_root.exists():
        shutil.rmtree(safe_root)
        return True
    return False


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Banz F1 Zero-Download Synthetic Model Lab (CPU-only, R47 isolated).")
    sub = parser.add_subparsers(dest="command")

    p_list = sub.add_parser("list", help="List available synthetic architecture family presets")
    p_list.add_argument("--json", action="store_true", help="Emit preset catalog as JSON")

    p_run = sub.add_parser("run", help="Generate synthetic checkpoints, run banz_forge, check ABI and FP64/BF16 parity")
    p_run.add_argument("--families", default="all", help="Comma-separated preset IDs or 'all' (default: all)")
    p_run.add_argument("--root", type=Path, default=_default_r47_root(), help="Scratch output root under R47 Temporary folder")
    p_run.add_argument("--seed", type=int, default=1234, help="Deterministic RNG seed (default: 1234)")
    p_run.add_argument("--json", action="store_true", help="Emit full lab_report JSON to stdout")

    p_clean = sub.add_parser("clean", help="Delete an R47 synthetic model lab scratch directory")
    p_clean.add_argument("--root", type=Path, required=True, help="Scratch directory under R47 Temporary folder")

    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            presets = load_presets()
            items = [
                {
                    "preset_id": p.preset_id,
                    "display_name": p.display_name,
                    "quant_mode": p.quant_mode,
                    "variants": [v.preset_id for v in p.variants],
                }
                for p in presets
            ]
            if args.json:
                print(json.dumps(items, indent=2))
            else:
                for it in items:
                    vs = f" (+ {', '.join(it['variants'])})" if it["variants"] else ""
                    print(f"  - {it['preset_id']}: {it['display_name']}{vs}")
            return 0
        if args.command == "run":
            fams = [x.strip() for x in str(args.families).split(",") if x.strip()]
            rep = run_lab(fams, args.root, seed=int(args.seed))
            print(json.dumps(rep, indent=2) if args.json else render_summary(rep))
            return 0 if rep["status"] == "PASS" else 1
        if args.command == "clean":
            removed = clean_lab_root(args.root)
            print(f"{'Removed' if removed else 'Already absent'}: {args.root}")
            return 0
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
