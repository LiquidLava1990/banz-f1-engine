# SPDX-License-Identifier: Apache-2.0
"""Honest per-model card gap (B7, port plan V11-18): what a model spec still needs before it runs on cards.

The forge's coarse kernel check only asks whether a kernel source file exists for each op family, so it says
"0 missing" for every model. This module asks the questions that decide whether a model runs:

  1. Is there a card runner for this spec and TP? Only the dedicated GLM and Qwen runners drive cards today.
     A dedicated runner is selected by model identity (hidden size, layers, vocab) and its TP range, and the
     report labels that selection as such (`card_basis`): it says nothing about the spec path. The spec runner
     (`banz_unified_runner`) parses and plans but never calls `StepExecutor::execute_live_step`.
  2. What does the engine's own compile report say? The E2 report (`banz_unified_runner --engine-compile-json`,
     `banz::build_compile_report`) lists `errors`, `missing_kernels` and `unhandled_spec_keys` (spec keys the
     parser never reads: the compile lowers unknown features silently, so a missing-kernel count of 0 proves
     nothing). Read from an E2 document or from test_plan_compile_all_specs output, which embeds one per TP.
  3. Is every kernel the compiled plan references built (ELF) and argument-bound? Bound means the binder
     inventory registers a typed rule for it: a `t["kernel"] = rule_fn;` line inside a `register_*_rules`
     function of engine/src/tpc_arg_bind*.cpp that `rule_table()` (engine/src/kernel_binders_ops.cpp) calls.
     A kernel name in a comment or any other string literal does not count.
  4. Which executor features are still missing (weights upload, paged KV, collectives, decode loop, ...)?

Size estimates say how they were made: `measured` (from kernel signatures or source lines on disk) or
`judgement` (a stated rule of thumb). Pure CPU and read only.
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNEL_SRC_DIRS: Tuple[Path, ...] = (REPO_ROOT / "kernels" / "src", REPO_ROOT / "tpc_kernels")
LIVE_ELF_DIR = Path("/mnt/fastmodels/banz-f1/build/tpc_elfs")
E2_SCHEMA = "banz.engine_compile.v1"
NO_REPORT_NOTE = ("no engine compile report: run test_plan_compile_all_specs (--plan-json) or "
                  "banz_unified_runner --engine-compile-json (--compile-json)")
# What a checkpoint key the spec does not carry asks of the engine (DeepSeek V4.1 keys first seen 12-16).
# (need, size in lines, basis).
HF_KEY_NEEDS: Dict[str, Tuple[str, int, str]] = {
    "compress_ratios": ("compressed KV attention: ratio 2 and 4 KV pools plus the compressor op", 520,
                        "judgement: 2x dsa_kpool_softmax_bf16.c size (compressor) plus plan wiring"),
    "compress_rope_theta": ("compressed KV attention: separate RoPE base for compressed keys", 20,
                            "judgement: one more rope table"),
    "kv_source_layer_ids": ("cross-layer KV reuse in the plan (layers read another layer's KV)", 150,
                            "judgement: layer_graph KV alias + pool sharing"),
    "index_source_layer_ids": ("cross-layer sparse-indexer reuse in the plan", 100,
                               "judgement: layer_graph indexer alias"),
    "o_lora_rank": ("grouped low-rank output projection (o_groups x o_lora_rank MME pair)", 80,
                    "judgement: two MME ops per layer, no new kernel"),
    "q_lora_rank": ("MLA q low-rank pair (q_a, q_norm, q_b) in the plan", 60, "judgement: spec field + plan"),
    "rope_scaling": ("YaRN RoPE tables (factor, beta_fast, beta_slow)", 60,
                     "judgement: host tables; rope_tail_bf16 exists"),
    "rope_theta": ("RoPE base from the checkpoint", 5, "judgement: spec field"),
    "dspark_target_layer_ids": ("DSpark drafter (target layers, Markov head, drafter MoE)", 500,
                                "judgement: drafter graph + verify"),
    "dspark_noise_token_id": ("DSpark drafter noise token", 5, "judgement: spec field"),
    "engram_num_embeddings": ("engram table sizing from the checkpoint", 40, "judgement: spec fields + pack"),
    "engram_vocab_size": ("engram table sizing from the checkpoint", 40, "judgement: spec fields + pack"),
    "engram_compressed_vocab_size": ("engram table sizing from the checkpoint", 40,
                                     "judgement: spec fields + pack"),
}

@dataclass
class CompileFacts:
    """The engine's compile verdict for one spec at one TP, from an E2 document (schema banz.engine_compile.v1)."""
    ok: bool
    errors: List[str]
    unhandled_spec_keys: List[str]
    referenced_kernels: List[str]
    missing_kernels: List[str]
    hbm_fits: Optional[bool]
    hbm_bytes: Dict[str, int]   # per rank: weights_bytes, kv_cache_bytes, ..., total_bytes, budget_bytes

    def to_dict(self) -> Dict[str, Any]:
        return vars(self).copy()


def compile_facts_from_e2(doc: Dict[str, Any]) -> CompileFacts:
    """Reads an E2 compile report; a document of another schema is refused."""
    if doc.get("schema") != E2_SCHEMA:
        raise ValueError(f"not an engine compile report (schema {doc.get('schema')!r}, want {E2_SCHEMA})")
    hbm = doc.get("hbm") if isinstance(doc.get("hbm"), dict) else {}
    return CompileFacts(ok=bool(doc.get("ok")), errors=list(doc.get("errors") or []),
                        unhandled_spec_keys=list(doc.get("unhandled_spec_keys") or []),
                        referenced_kernels=list(doc.get("referenced_kernels") or []),
                        missing_kernels=list(doc.get("missing_kernels") or []),
                        hbm_fits=hbm.get("fits") if "fits" in hbm else None,
                        hbm_bytes={k: int(v) for k, v in hbm.items() if k.endswith("_bytes")})


def compile_facts_from_receipt(receipt: Path, model_id: str, tp: int) -> Optional[CompileFacts]:
    """The E2 report test_plan_compile_all_specs embedded for this model and TP (None when absent)."""
    if not receipt.is_file():
        return None
    for entry in json.loads(receipt.read_text(encoding="utf-8")):
        report = ((entry.get("engine_compile") or {}).get(str(tp)) or {}).get("report")
        if entry.get("model_id") == model_id and report:
            return compile_facts_from_e2(report)
    return None


# HF config keys that never change the math (initialisation, caching, bookkeeping).
HF_NON_MATH_KEYS: FrozenSet[str] = frozenset({
    "architectures", "auto_map", "attention_dropout", "initializer_range", "model_type", "torch_dtype", "dtype",
    "transformers_version", "use_cache", "_name_or_path", "bos_token_id", "eos_token_id", "pad_token_id",
    "output_attentions", "output_hidden_states", "return_dict",
})


def _spec_keys_and_values(node: Any, keys: Set[str], values: Set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            keys.add(str(key))
            _spec_keys_and_values(value, keys, values)
        return
    values.add(json.dumps(node, sort_keys=True))
    for item in node if isinstance(node, list) else ():
        _spec_keys_and_values(item, keys, values)


def hf_keys_not_in_spec(hf_config: Dict[str, Any], spec: Dict[str, Any]) -> List[str]:
    """HF text-config keys whose name and value both never appear in the spec: a lower bound of what the forge
    did not carry over (a renamed key with a common value such as 8 can hide; nothing is over-reported)."""
    text_cfg = hf_config.get("text_config") if isinstance(hf_config.get("text_config"), dict) else hf_config
    keys: Set[str] = set()
    values: Set[str] = set()
    _spec_keys_and_values(spec, keys, values)
    absent = [k for k, v in text_cfg.items()
              if k not in HF_NON_MATH_KEYS and k not in keys and json.dumps(v, sort_keys=True) not in values]
    return sorted(absent)


_MAIN_SIG = re.compile(r"void\s+main\s*\(([^)]*)\)", re.S)


def kernel_arg_count(source_text: str) -> int:
    """Tensors plus scalars in a TPC kernel's main() signature (0 when there is none)."""
    match = _MAIN_SIG.search(source_text)
    if not match or not match.group(1).strip():
        return 0
    return len([a for a in match.group(1).split(",") if a.strip()])


@dataclass
class KernelStatus:
    name: str
    source: str        # repo-relative path, or "" when no source is on disk
    elf: bool          # built ELF present in the ELF directory
    args: int          # tensors and scalars the binder must fill
    bound: bool        # the binder inventory registers a typed rule for this kernel on the spec path
    binder: str = ""   # the engine/src file whose register_*_rules registers it ("" when unbound)

    def ready(self) -> bool:
        return bool(self.source) and self.elf and self.bound


BINDER_TABLE_FILE = "kernel_binders_ops.cpp"   # rule_table(): the register_*_rules functions it calls
_CODE_TOKEN = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|//[^\n]*|/\*.*?\*/", re.S)
_REGISTER_DEF = re.compile(r"\bvoid\s+(register_\w+_rules)\s*\([^)]*\)\s*\{")
_REGISTER_CALL = re.compile(r"\b(register_\w+_rules)\s*\(\s*\w+\s*\)\s*;")
_REGISTRATION = re.compile(r'\[\s*"([^"\\]+)"\s*\]\s*=(?!=)\s*\w+\s*;')


def _strip_comments(text: str) -> Tuple[str, str]:
    """(code, blank): comments become spaces in both; `blank` also blanks string and char literal insides.
    Offsets are kept, so a brace found in `blank` indexes the same text in `code`."""
    def keep_literal(m: re.Match) -> str:
        tok = m.group(0)
        return re.sub(r"[^\n]", " ", tok) if tok.startswith("/") else tok

    def blank_literal(m: re.Match) -> str:
        tok = m.group(0)
        return re.sub(r"[^\n]", " ", tok) if tok.startswith("/") else tok[0] + " " * (len(tok) - 2) + tok[-1]
    return _CODE_TOKEN.sub(keep_literal, text), _CODE_TOKEN.sub(blank_literal, text)


def _body_end(blank: str, open_at: int) -> int:
    """Offset just past the brace that closes the one at blank[open_at] (len(blank) when unbalanced)."""
    depth = 0
    for i in range(open_at, len(blank)):
        depth += {"{": 1, "}": -1}.get(blank[i], 0)
        if depth == 0:
            return i + 1
    return len(blank)


def _registered_rules(engine_src: Path) -> Optional[Set[str]]:
    """The register_*_rules functions rule_table() calls; None when the table file is absent (all count)."""
    table = engine_src / BINDER_TABLE_FILE
    if not table.is_file():
        return None
    code, _ = _strip_comments(table.read_text(encoding="utf-8", errors="replace"))
    return set(_REGISTER_CALL.findall(code))


def binder_inventory(engine_src: Path) -> Dict[str, str]:
    """Kernel name -> binder file, from the `t["kernel"] = rule_fn;` registrations inside the register_*_rules
    functions of engine/src/tpc_arg_bind*.cpp that rule_table() calls. Comments and other literals never count."""
    called = _registered_rules(engine_src)
    inventory: Dict[str, str] = {}
    for path in sorted(engine_src.glob("tpc_arg_bind*.cpp")):
        code, blank = _strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        for match in _REGISTER_DEF.finditer(blank):
            if called is not None and match.group(1) not in called:
                continue
            body = code[match.end() - 1:_body_end(blank, match.end() - 1)]
            for name in _REGISTRATION.findall(body):
                inventory.setdefault(name, path.name)
    return inventory


def kernel_status(names: Sequence[str], elf_dir: Path, src_dirs: Sequence[Path] = KERNEL_SRC_DIRS,
                  engine_src: Path = REPO_ROOT / "engine" / "src") -> List[KernelStatus]:
    inventory = binder_inventory(engine_src) if engine_src.is_dir() else {}
    out = []
    for name in sorted(set(names)):
        src = next((d / f"{name}.c" for d in src_dirs if (d / f"{name}.c").is_file()), None)
        text = src.read_text(encoding="utf-8", errors="replace") if src else ""
        rel = str(src.relative_to(src.parents[1])) if src else ""
        binder = inventory.get(name, "")
        out.append(KernelStatus(name, rel, (elf_dir / f"{name}.o").is_file(), kernel_arg_count(text),
                                bool(binder), binder))
    return out


@dataclass(frozen=True)
class Feature:
    """One executor feature a model needs on the spec path before it runs on cards."""
    key: str
    need: str
    evidence: str
    owner: str
    loc: int
    basis: str   # "judgement: <rule>" or "measured: <what>"
    landed_in: Tuple[str, str] = ("", "")  # (repo file, regex): once the file holds it, the feature is built


def feature_landed(feature: Feature, root: Path = REPO_ROOT) -> bool:
    """True once the repo holds the code that builds the feature (its landed_in probe matches)."""
    rel, pattern = feature.landed_in
    path = root / rel
    if not rel or not path.is_file():
        return False
    return re.search(pattern, path.read_text(encoding="utf-8", errors="replace")) is not None


SHARED_FEATURES: Tuple[Feature, ...] = (
    Feature("live_step_driver", "spec runner never drives cards: wire StepExecutor::execute_live_step behind "
            "--tier2-parity (2 real layers on the allowed cards)", "tools/banz_unified_runner.cpp: no "
            "execute_live_step call; engine/src/step_executor.cpp:1944", "GLM build agent (F-1)", 400,
            "judgement: dsv41-tp4.md F-1 scope (runner flag, buffers, parity dump)"),
    Feature("weight_upload", "load the pack into HBM and fill LiveStepBuffers::op_weight_vas per op",
            "engine/src/step_executor.cpp resolve_weight_va reads op_weight_vas", "B8 (landed 12-16)", 300,
            "judgement: pack reader + VA map + per-rank shard offsets",
            ("engine/include/banz/weight_upload.hpp", r"\bbool\s+upload_rank\s*\(")),
    Feature("paged_kv", "paged KV pool, block tables and seq_meta for mla_dsa_attn_decode_bf16 "
            "(8 tensors, 8 scalars)", "kernels/src/mla_dsa_attn_decode_bf16.c:1237 main() signature",
            "GLM build agent (dsv41-tp4.md 4b item 3)", 250, "judgement: pool + block table + per-step meta upload"),
    Feature("decode_loop", "serving loop: sampler, stop rules, OpenAI front for the spec runner",
            "dsv41-tp4.md F-4", "GLM build agent (F-4)", 600, "judgement: F-4 scope"),
)


def _rec_kind(spec: Dict[str, Any]) -> str:
    rec = (spec.get("dimensions") or {}).get("recurrent") or {}
    return str(rec.get("kind", "")).upper() if rec.get("enabled") else ""


def _moe(spec: Dict[str, Any]) -> Dict[str, Any]:
    return ((spec.get("dimensions") or {}).get("ffn") or {}).get("moe") or {}


def _loop_kind(spec: Dict[str, Any]) -> str:
    return str((spec.get("decode_loop") or {}).get("kind", "")).lower()


def _has_engram(spec: Dict[str, Any]) -> bool:
    return bool(((spec.get("dimensions") or {}).get("engram_host_prefetch") or {}).get("enabled"))


CONDITIONAL_FEATURES: Tuple[Tuple[Callable[[Dict[str, Any], int], bool], Feature], ...] = (
    (lambda s, tp: tp >= 2, Feature(
        "collective_binding", "bind every OpCollective to the in-chain all-reduce (or pass collective_cb)",
        "engine/src/step_executor.cpp:1932 refuses a live step without collective_cb or live HCCL",
        "GLM build agent (F-1)", 120, "judgement: hybrid_ar_ execute_live_nic_bf16 exists, needs buffers")),
    (lambda s, tp: bool(_rec_kind(s)), Feature(
        "recurrent_state", "recurrent state pool with (1 + K) copy-on-write slots for GDN or KDA layers",
        "engine/src/layer_graph.cpp:1782 OpRecurrentPayload cow_slots", "unowned", 150,
        "judgement: state alloc + slot rotation")),
    (lambda s, tp: "diffusion" in _loop_kind(s), Feature(
        "block_diffusion_loop", "denoise iterations per block with remask (diffusion_unmask_step exists)",
        "spec decode_loop.block_diffusion", "unowned", 250, "judgement: loop + mask state + stop rules")),
    (lambda s, tp: "spec" in _loop_kind(s) or "mtp" in _loop_kind(s), Feature(
        "draft_verify_loop", "draft heads and exact verify on the spec path",
        "spec decode_loop.speculation", "unowned", 400, "judgement: draft graph + verify + KV rollback")),
    (lambda s, tp: _has_engram(s), Feature(
        "engram_host_prefetch", "host n-gram hash and EDMA prefetch of engram rows into the step",
        "engine/src/step_executor.cpp:1200 OpEngramPrefetchAndFuse lowering", "unowned", 200,
        "judgement: host hash + pinned staging + EDMA descriptors")),
    (lambda s, tp: "FP4" in str(_moe(s).get("expert_weight_dtype", "")).upper(), Feature(
        "fp4_expert_pack", "FP4 expert pack layout and unpack-to-SRAM schedule per expert",
        "kernels/src/banz_mxfp4_weight_unpack_sram.c (kernel exists)", "B4 (forge FP4) + unowned", 200,
        "judgement: pack writer + scale tensors + unpack scheduling")),
    (lambda s, tp: "FNUZ" in str(_moe(s).get("expert_weight_dtype", "")).upper(), Feature(
        "fp8_fnuz_rebias", "re-bias F8_E4M3FNUZ weights to Gaudi 2 fp8_143 at pack time",
        "spec dimensions.ffn.moe.expert_weight_dtype", "unowned", 60, "judgement: pack-time convert + test")),
)


def features_for(spec: Dict[str, Any], tp: int, root: Path = REPO_ROOT) -> List[Feature]:
    """The executor features the model still needs: its shared and conditional ones minus those already built."""
    wanted = list(SHARED_FEATURES) + [f for pred, f in CONDITIONAL_FEATURES if pred(spec, tp)]
    return [f for f in wanted if not feature_landed(f, root)]


def binder_loc(kernels: Sequence[KernelStatus]) -> int:
    """Rule: 12 lines per kernel (shapes, grid) plus 4 per argument; arguments counted from main()."""
    return sum(12 + 4 * k.args for k in kernels if not k.bound)


@dataclass
class CardGap:
    model_id: str
    tp: int
    runner: str
    card_ready: bool
    compile: Optional[CompileFacts]   # the engine's own report at this TP; None when no report was given
    hf_keys_missing: List[str]
    kernels: List[KernelStatus]
    features: List[Feature]
    card_basis: str = ""   # how card_ready was decided (dedicated_basis or SPEC_PATH_BASIS)

    def hf_needs(self) -> List[Dict[str, Any]]:
        """What the checkpoint keys the spec lacks ask of the engine, one entry per need."""
        needs: Dict[str, Dict[str, Any]] = {}
        for key in self.hf_keys_missing:
            need, loc, basis = HF_KEY_NEEDS.get(key, (f"spec field and engine support for {key}", 0, "unknown"))
            entry = needs.setdefault(need, {"need": need, "keys": [], "loc": loc, "basis": basis})
            entry["keys"].append(key)
        return list(needs.values())

    def loc_total(self) -> int:
        if self.card_ready:
            return 0
        return binder_loc(self.kernels) + sum(f.loc for f in self.features) + sum(n["loc"] for n in self.hf_needs())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_id": self.model_id, "tp": self.tp, "runner": self.runner, "card_ready": self.card_ready,
            "card_basis": self.card_basis or SPEC_PATH_BASIS,
            "compile": self.compile.to_dict() if self.compile else {"ok": None, "note": NO_REPORT_NOTE},
            "hf_keys_missing": self.hf_keys_missing,
            "kernels": [vars(k) | {"ready": k.ready()} for k in self.kernels],
            "kernels_unbound": sum(1 for k in self.kernels if not k.bound),
            "kernels_without_elf": [k.name for k in self.kernels if not k.elf],
            "features": [vars(f) for f in self.features], "hf_needs": self.hf_needs(),
            "binder_loc": 0 if self.card_ready else binder_loc(self.kernels), "loc_total": self.loc_total(),
        }


SPEC_PATH_BASIS = ("spec path (banz_unified_runner): card ready only once the features, binders and kernels "
                   "listed here are in")


def dedicated_basis(runner: str) -> str:
    """The card_basis of a dedicated runner pick: an identity match, not a check of the spec path."""
    return (f"dedicated runner {runner}, selected by model identity (hidden, layers, vocab) and its TP range; "
            "the spec path, its binders and the engine compile report do not decide this")


def dedicated_runner(spec: Dict[str, Any], tp: int, forge: ModuleType) -> str:
    """Dedicated card runner built for this exact model (hidden, layers, vocab) at this TP, or ""."""
    ident = forge._spec_identity(spec)
    for name, ref_file, _family, lowest, highest in forge.DEDICATED_RUNNERS:
        if lowest <= tp <= highest and ident == forge._reference_identity(ref_file):
            return name
    return ""


def coarse_kernels(spec: Dict[str, Any], forge: ModuleType) -> List[str]:
    """Fallback kernel list without a compile report: the forge's op family kernels."""
    return sorted({forge.OP_TO_KERNEL[op][0][:-2] for op in forge.required_ops_for_spec(spec)})


@dataclass
class GapInputs:
    elf_dir: Path = LIVE_ELF_DIR
    plan_receipt: Optional[Path] = None   # test_plan_compile_all_specs output (E2 report per TP embedded)
    compile_json: Optional[Path] = None   # one `banz_unified_runner --engine-compile-json` document
    hf_config: Optional[Dict[str, Any]] = None


def load_compile_facts(model_id: str, tp: int, inputs: GapInputs) -> Optional[CompileFacts]:
    """An explicit E2 document wins over the receipt; the document must be for this model and TP."""
    if inputs.compile_json:
        doc = json.loads(inputs.compile_json.read_text(encoding="utf-8"))
        if doc.get("model_id") not in (None, model_id) or int(doc.get("tp", tp)) != tp:
            raise ValueError(f"{inputs.compile_json} reports {doc.get('model_id')} TP{doc.get('tp')}, "
                             f"not {model_id} TP{tp}")
        return compile_facts_from_e2(doc)
    return compile_facts_from_receipt(inputs.plan_receipt, model_id, tp) if inputs.plan_receipt else None


def card_gap(spec: Dict[str, Any], tp: int, forge: ModuleType, inputs: Optional[GapInputs] = None) -> CardGap:
    inputs = inputs or GapInputs()
    runner = dedicated_runner(spec, tp, forge)
    ready = bool(runner)
    model_id = str(spec.get("model_id", ""))
    facts = load_compile_facts(model_id, tp, inputs)
    names = facts.referenced_kernels if facts and facts.referenced_kernels else coarse_kernels(spec, forge)
    return CardGap(
        model_id=model_id, tp=tp, runner=runner or forge.UNIFIED_RUNNER_NAME, card_ready=ready, compile=facts,
        hf_keys_missing=hf_keys_not_in_spec(inputs.hf_config, spec) if inputs.hf_config else [],
        kernels=kernel_status(names, inputs.elf_dir), features=[] if ready else features_for(spec, tp),
        card_basis=dedicated_basis(runner) if ready else SPEC_PATH_BASIS)


def card_gap_summary(spec: Dict[str, Any], forge: ModuleType) -> Dict[str, Any]:
    """Thin forge hook: the honest card answer at the spec's default TP; never raises."""
    tp = int((spec.get("sharding") or {}).get("default_tp", 1) or 1)
    try:
        return card_gap(spec, tp, forge).to_dict()
    except (OSError, ValueError, KeyError) as exc:
        return {"card_ready": False, "tp": tp, "error": f"card gap not computed: {exc}"}


def _compile_lines(comp: Dict[str, Any]) -> List[str]:
    """The engine compile report's gap: errors, missing kernels, spec keys the parser never reads."""
    if comp.get("ok") is None:
        return [f"  [NO COMPILE REPORT] {comp.get('note', NO_REPORT_NOTE)}"]
    lines = [f"  [COMPILE ERROR] {e}" for e in comp.get("errors", [])]
    lines += [f"  [KERNEL MISSING] {k}" for k in comp.get("missing_kernels", [])]
    lines += [f"  [SPEC KEY NOT READ] {k} (engine compile report)" for k in comp.get("unhandled_spec_keys", [])]
    if comp.get("hbm_fits") is False:
        lines.append("  [HBM] the plan does not fit the card at this TP (engine compile report)")
    return lines


def format_card_gap(gap: Dict[str, Any]) -> List[str]:
    """Plain text card gap: the answer first, then what is missing and how big it is."""
    verdict = "CARD READY" if gap.get("card_ready") else "NOT CARD READY"
    lines = [f"--- Card Gap ({gap.get('model_id', '?')}, TP{gap.get('tp', '?')}): {verdict} "
             f"via {gap.get('runner', '?')} ---"]
    if "error" in gap:
        return lines + [f"  [UNKNOWN] {gap['error']}"]
    lines.append(f"  [BASIS] {gap.get('card_basis') or SPEC_PATH_BASIS}")
    lines.extend(_compile_lines(gap.get("compile") or {}))
    for need in gap.get("hf_needs", []):
        size = f"about {need['loc']} lines" if need["loc"] else "size unknown"
        lines.append(f"  [HF NOT IN SPEC] {', '.join(need['keys'])}: {need['need']} ({size})")
    for name in gap.get("kernels_without_elf", []):
        lines.append(f"  [NO ELF] {name}")
    if gap.get("kernels_unbound") and not gap.get("card_ready"):
        lines.append(f"  [NO BINDER] {gap['kernels_unbound']} of {len(gap['kernels'])} plan kernels have no "
                     f"per-kernel argument binder (about {gap['binder_loc']} lines, measured args x rule)")
    for feat in gap.get("features", []):
        lines.append(f"  [MISSING] {feat['key']}: {feat['need']} (about {feat['loc']} lines, {feat['owner']})")
    if not gap.get("card_ready"):
        lines.append(f"  Size to first card run: about {gap['loc_total']} lines")
    return lines


def add_card_gap_parser(sub: Any) -> None:
    """Registers `card-gap` on the forge's sub-parsers."""
    p = sub.add_parser("card-gap", help="Honest per-model card gap: runner, engine compile report, kernels, executor")
    p.add_argument("spec_json", type=Path, nargs="+", help="Model spec JSON file(s)")
    p.add_argument("--tp", type=int, default=0, help="TP degree (default: each spec's default_tp)")
    p.add_argument("--plan-json", type=Path, default=None, help="test_plan_compile_all_specs output JSON")
    p.add_argument("--compile-json", type=Path, default=None,
                   help="One banz_unified_runner --engine-compile-json document (one spec only)")
    p.add_argument("--elf-dir", type=Path, default=LIVE_ELF_DIR, help="Built TPC ELF directory")
    p.add_argument("--hf-config", type=Path, default=None, help="HF config.json of the checkpoint (optional)")
    p.add_argument("--json", action="store_true", help="Print JSON instead of text")


def run_card_gap_cli(args: Any, forge: ModuleType) -> int:
    hf = json.loads(args.hf_config.read_text(encoding="utf-8")) if args.hf_config else None
    if args.compile_json and len(args.spec_json) != 1:
        print("card-gap: --compile-json describes one spec; pass exactly one spec_json", file=sys.stderr)
        return 2
    inputs = GapInputs(elf_dir=args.elf_dir, plan_receipt=args.plan_json, compile_json=args.compile_json,
                       hf_config=hf)
    gaps = []
    for path in args.spec_json:
        spec = json.loads(path.read_text(encoding="utf-8"))
        tp = args.tp or int((spec.get("sharding") or {}).get("default_tp", 1) or 1)
        gaps.append(card_gap(spec, tp, forge, inputs).to_dict())
    if args.json:
        print(json.dumps(gaps, indent=2))
        return 0
    for gap in gaps:
        print("\n".join(format_card_gap(gap)))
    return 0
