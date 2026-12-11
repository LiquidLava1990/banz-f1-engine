#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Pass-6 Gate E: Native model-feature parity & dead-flag checker.

Clean-room pure-stdlib Python tool auditing:
  (a) Native config features (sparse_indexer, mtp / layers.45,
      index_share_for_mtp_iteration, model.visual.*, engram, mHC, recurrent)
      with statuses: WIRED | PARTIAL | UNWIRED | EXCLUDED_OPT_OUT.
  (b) Schema mismatches between models/*.json, runner compile-time caps, and
      optional --hf-dir / --pack-dir (.bnzw v1/v2 TOC + manifest.json).
  (c) Runner comments/code silently skipping packed weights.
  (d) Speed lever flags defined in the registry or runner EngineLevers struct
      that have 0 runtime behavioral references inside the runner(s).
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

STATUS_WIRED = "WIRED"
STATUS_PARTIAL = "PARTIAL"
STATUS_UNWIRED = "UNWIRED"
STATUS_EXCLUDED_OPT_OUT = "EXCLUDED_OPT_OUT"
_CPP_STR_LIT_RE = re.compile(r'"(?:\\.|[^"\\])*"')

BNZW_MAGIC = b"BNZW0001"
BNZW_HEADER_FMT = "<8sIIIIIIQQQQ"
BNZW_HEADER_SIZE = 64
BNZW_V2_EXT_FMT = "<II"
BNZW_V2_EXT_SIZE = 8
BNZW_MAX_TOC_BYTES = 512 << 20

MODEL_CONFIGS: dict[str, dict[str, object]] = {
    "glm53_flash": {
        "spec": "models/glm53_flash.json",
        "runners": ["tools/banz_glm53_runner.cpp"],
        "helpers": ["tools/banz_glm53_p3_helpers.hpp"],
        "aliases": ("glm-5.3-flash", "glm53_flash", "glm53"),
    },
    "qwen4_35b_a3b": {
        "spec": "models/qwen4_35b_a3b.json",
        "runners": [
            "tools/banz_qwen4_runner.cpp",
            "tools/banz_qwen4_tp_runner.cpp",
        ],
        "helpers": ["tools/banz_qwen4_p3_helpers.hpp"],
        "aliases": ("qwen4-35b-a3b", "qwen4_35b_a3b", "qwen4"),
    },
}

# Canonical registry lever name -> legacy runner EngineLevers mirror identifiers.
LEVER_RUNNER_ALIASES: dict[str, tuple[str, ...]] = {
    "async_cached_ccb": ("cached_ccb",),
    "warm_tpc_icache": ("warm_icache",),
    "depth2_enqueue_ahead": ("depth2_enqueue",),
    "prmoe_swz_f8": ("swz_f8", "prmoe_f8mac"),
    "prmoe_fp8_act": ("prmoe_fp8_act", "prmoe_f8mac", "fp8_hw"),
    "ple_host_pdma_overlap": ("ple_overlap",),
    "lm_head_fp8_143": ("lm_head_fp8",),
    "sram_arena_persist": ("sram_scratch",),
    "sram_hot_expert_pin": ("sram_hot_pin",),
    "split_half_mme_ar": ("split_half_ar",),
    "skip_load_crc": ("skip_crc",),
    "splitkv_int4_inline": ("splitkv_int4",),
    "qo_side_fwht": ("qo_fwht",),
    "prmoe_grp8_decode": ("prmoe_f8mac_grp",),
    "slim_decode_swiglu_elf": ("slim_swiglu",),
    "slim_decode_splitkv_short": ("slim_splitkv_short",),
}

# Patterns that signal silently skipped weights in C++ runner loaders.
SKIP_MARKER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "unused_indexer_comment",
        re.compile(r"//[^\n]*\b(?:skip|unused|ignore)\b[^\n]*\bindexer\b", re.I),
    ),
    (
        "skip_mtp_comment",
        re.compile(r"//[^\n]*\b(?:skip|unused|ignore|drop)\b[^\n]*\bmtp\b", re.I),
    ),
    (
        "skip_mtp_code",
        re.compile(
            r'if\s*\([^;\n]*"(?:mtp\.|model\.language_model\.layers\.45\.)"[^;\n]*\)\s*(?:\{[^}\n]*)?\bcontinue\s*;',
        ),
    ),
    (
        "skip_mtp_status",
        re.compile(r'skipped_at_load|mtp\.\*\s+tensors\s+skipped', re.I),
    ),
    (
        "skip_indexer_code",
        re.compile(
            r'if\s*\([^;\n]*"[^"]*indexer[^"]*"[^;\n]*\)\s*(?:\{[^}\n]*)?\bcontinue\s*;',
        ),
    ),
    (
        "skip_visual_code",
        re.compile(
            r'if\s*\([^;\n]*"[^"]*visual[^"]*"[^;\n]*\)\s*(?:\{[^}\n]*)?\bcontinue\s*;',
        ),
    ),
)

CATALOG_ENTRY_RE = re.compile(
    r'\{\s*LeverId::([A-Za-z0-9_]+)\s*,\s*"([^"]+)"\s*,\s*"(BANZ_LEVER_[^"]+)"\s*,\s*'
    r'LeverCategory::([A-Za-z0-9_]+)\s*,\s*LeverType::([A-Za-z0-9_]+)\s*,\s*'
    r'LeverSafety::([A-Za-z0-9_]+)\s*,\s*"([^"]+)"\s*,\s*"([^"]+)"',
    re.S,
)

SERIALIZE_OR_LOG_LINE_RE = re.compile(
    r'^\s*(?:<<\s*",\\"|std::f?printf\s*\(|printf\s*\(|fprintf\s*\(|"|mix_[bs]\s*\(|//)'
)


@dataclass(frozen=True)
class FeatureFinding:
    model: str
    feature: str
    status: str
    required: bool
    evidence: str
    detail: str
    hf_tensors: int | None = None
    pack_tensors: int | None = None


@dataclass(frozen=True)
class SchemaMismatch:
    model: str
    field: str
    spec_value: str
    observed_value: str
    verified_from: str
    detail: str


@dataclass(frozen=True)
class SkipMarker:
    model: str
    file: str
    line: int
    kind: str
    snippet: str


@dataclass(frozen=True)
class DeadLeverFinding:
    model: str
    runner: str
    lever: str
    safety: str
    classification: str
    spec_value: object
    declared_in_runner: bool
    behavioral_hits: int


def normalize_model_key(raw: str) -> str:
    key = raw.strip().lower().replace("-", "_")
    for canon, info in MODEL_CONFIGS.items():
        if key == canon or raw.strip().lower() in info["aliases"]:
            return canon
    return key


def parse_speed_lever_catalog(
    cpp_path: Path | None = None,
    registry_json: Path | None = None,
) -> list[dict[str, str]]:
    """Parse canonical speed lever metadata from --registry-json or speed_levers.cpp."""
    if registry_json is not None:
        payload = json.loads(registry_json.read_text(encoding="utf-8"))
        levers = payload.get("levers", [])
        return [
            {
                "name": str(item["name"]),
                "env_var": str(item.get("env_var", "")),
                "category": str(item.get("category", "")).lower(),
                "type": str(item.get("type", "")).lower(),
                "safety": str(item.get("safety", "")).lower(),
                "default": str(item.get("default", "")).lower(),
                "allowed_values": ",".join(item.get("allowed_values", [])),
            }
            for item in levers
        ]
    if cpp_path is None or not cpp_path.is_file():
        return []
    src = cpp_path.read_text(encoding="utf-8", errors="replace")
    safety_map = {
        "Safe": "safe",
        "Experimental": "experimental",
        "HwFaultGated": "hw_fault_gated",
    }
    out: list[dict[str, str]] = []
    for m in CATALOG_ENTRY_RE.finditer(src):
        out.append(
            {
                "id": m.group(1),
                "name": m.group(2),
                "env_var": m.group(3),
                "category": m.group(4).lower(),
                "type": m.group(5).lower(),
                "safety": safety_map.get(m.group(6), m.group(6).lower()),
                "default": m.group(7),
                "allowed_values": m.group(8),
            }
        )
    return out


def read_bnzw_toc_tensors(
    bnzw_path: Path, verify_crc: bool = True
) -> tuple[dict[str, object], list[dict[str, object]]]:
    """Read header and JSON TOC entries from a .bnzw v1 or v2 binary shard."""
    size = bnzw_path.stat().st_size
    if size < BNZW_HEADER_SIZE:
        raise ValueError(f"{bnzw_path}: file smaller than 64-byte header ({size} B)")
    with bnzw_path.open("rb") as fh:
        raw_hdr = fh.read(BNZW_HEADER_SIZE)
        (
            magic,
            version,
            flags,
            rank,
            world_size,
            align_bytes,
            tensor_count,
            toc_offset,
            toc_len,
            data_offset,
            data_bytes,
        ) = struct.unpack(BNZW_HEADER_FMT, raw_hdr)
        if magic != BNZW_MAGIC:
            raise ValueError(f"{bnzw_path}: bad magic {magic!r} (expected {BNZW_MAGIC!r})")
        if version not in (1, 2):
            raise ValueError(f"{bnzw_path}: unsupported .bnzw version {version}")
        toc_crc_expected: int | None = None
        if version == 2:
            if size < BNZW_HEADER_SIZE + BNZW_V2_EXT_SIZE:
                raise ValueError(f"{bnzw_path}: truncated v2 header extension")
            raw_ext = fh.read(BNZW_V2_EXT_SIZE)
            toc_crc_expected, _reserved = struct.unpack(BNZW_V2_EXT_FMT, raw_ext)
        if toc_len > BNZW_MAX_TOC_BYTES or toc_offset + toc_len > size:
            raise ValueError(
                f"{bnzw_path}: TOC range [{toc_offset}, {toc_offset + toc_len}) out of bounds ({size})"
            )
        fh.seek(toc_offset)
        toc_bytes = fh.read(toc_len)

    if verify_crc and toc_crc_expected is not None and toc_crc_expected != 0:
        got_crc = zlib.crc32(toc_bytes) & 0xFFFFFFFF
        if got_crc != toc_crc_expected:
            raise ValueError(
                f"{bnzw_path}: v2 TOC CRC32 mismatch got=0x{got_crc:08x} exp=0x{toc_crc_expected:08x}"
            )

    toc_obj = json.loads(toc_bytes.decode("utf-8"))
    if isinstance(toc_obj, dict):
        tensors = list(toc_obj.get("tensors", []))
    elif isinstance(toc_obj, list):
        tensors = list(toc_obj)
    else:
        raise ValueError(f"{bnzw_path}: unexpected TOC JSON type {type(toc_obj).__name__}")

    header_info: dict[str, object] = {
        "file": str(bnzw_path),
        "version": version,
        "flags": flags,
        "rank": rank,
        "world_size": world_size,
        "align_bytes": align_bytes,
        "tensor_count": tensor_count,
        "toc_len": toc_len,
        "data_offset": data_offset,
        "data_bytes": data_bytes,
        "toc_crc32": toc_crc_expected,
    }
    return header_info, tensors


def read_pack_inventory(pack_dir: Path) -> dict[str, object]:
    """Read manifest.json and rank0.bnzw (or first *.bnzw) TOC tensor names."""
    inv: dict[str, object] = {
        "pack_dir": str(pack_dir),
        "manifest": None,
        "header": None,
        "tensor_names": [],
        "exclude_patterns": [],
        "excluded_tensors": 0,
        "errors": [],
    }
    manifest_path = pack_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        inv["manifest"] = manifest
        inv["exclude_patterns"] = list(manifest.get("exclude_patterns", []))
        inv["excluded_tensors"] = int(manifest.get("excluded_tensors", 0))
        if isinstance(manifest.get("tensors"), list) and manifest["tensors"]:
            inv["tensor_names"] = [
                str(t["name"] if isinstance(t, dict) else t) for t in manifest["tensors"]
            ]

    bnzw_files = sorted(pack_dir.glob("*.bnzw"))
    target = pack_dir / "rank0.bnzw"
    if not target.is_file() and bnzw_files:
        target = bnzw_files[0]
    if target.is_file():
        try:
            hdr, tensors = read_bnzw_toc_tensors(target)
            inv["header"] = hdr
            inv["tensor_names"] = [str(t["name"]) for t in tensors if isinstance(t, dict) and "name" in t]
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            inv["errors"].append(str(exc))
    return inv


def _read_safetensors_header_keys(st_path: Path) -> list[str]:
    with st_path.open("rb") as fh:
        raw_len = fh.read(8)
        if len(raw_len) < 8:
            return []
        (hdr_len,) = struct.unpack("<Q", raw_len)
        if hdr_len == 0 or hdr_len > (128 << 20):
            return []
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
    return [k for k in hdr if k != "__metadata__"]


def read_hf_inventory(hf_dir: Path) -> dict[str, object]:
    """Read HF config.json and safetensors tensor key inventory without loading weights."""
    config_path = hf_dir / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    tensor_names: list[str] = []
    index_path = hf_dir / "model.safetensors.index.json"
    if index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        wm = idx.get("weight_map", {})
        if isinstance(wm, dict):
            tensor_names = sorted(str(k) for k in wm)
    else:
        for st_file in sorted(hf_dir.glob("*.safetensors")):
            tensor_names.extend(_read_safetensors_header_keys(st_file))
        tensor_names = sorted(set(tensor_names))
    return {
        "hf_dir": str(hf_dir),
        "config": config,
        "tensor_names": tensor_names,
    }


def strip_cpp_comments(source: str) -> str:
    """Replace C/C++ comments with spaces while preserving line count and string literals."""
    out: list[str] = []
    n = len(source)
    i = 0
    in_str = False
    in_chr = False
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        if in_str:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == '"':
                in_str = False
            i += 1
        elif in_chr:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
                continue
            if ch == "'":
                in_chr = False
            i += 1
        elif ch == '"':
            in_str = True
            out.append(ch)
            i += 1
        elif ch == "'":
            if i > 0 and (source[i - 1].isalnum() or source[i - 1] == "_") and (nxt.isalnum() or nxt == "_"):
                out.append(ch)
                i += 1
                continue
            in_chr = True
            out.append(ch)
            i += 1
        elif ch == "/" and nxt == "/":
            out.append("  ")
            i += 2
            while i < n and source[i] != "\n":
                out.append(" ")
                i += 1
        elif ch == "/" and nxt == "*":
            out.append("  ")
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
            if i + 1 < n:
                out.append("  ")
                i += 2
            elif i < n:
                out.append("\n" if source[i] == "\n" else " ")
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def extract_cpp_struct_span(source: str, struct_name: str = "EngineLevers") -> tuple[int, int, str]:
    """Return (start_char, end_char, body_text) for `struct <struct_name> { ... };`."""
    clean = strip_cpp_comments(source)
    m = re.search(rf"\bstruct\s+{re.escape(struct_name)}\s*\{{", clean)
    if not m:
        return (-1, -1, "")
    brace_open = m.end() - 1
    depth = 0
    in_str = False
    in_chr = False
    i = brace_open
    n = len(clean)
    while i < n:
        ch = clean[i]
        if in_str:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_str = False
        elif in_chr:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'":
                in_chr = False
        elif ch == '"':
            in_str = True
        elif ch == "'":
            nxt = clean[i + 1] if i + 1 < n else ""
            if i > 0 and (clean[i - 1].isalnum() or clean[i - 1] == "_") and (nxt.isalnum() or nxt == "_"):
                i += 1
                continue
            in_chr = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return (m.start(), i + 1, source[brace_open + 1 : i])
        i += 1
    return (-1, -1, "")


def _strip_string_literals(text: str) -> str:
    return _CPP_STR_LIT_RE.sub('""', text)


def scan_skip_markers(model_key: str, runner_path: Path, repo_root: Path) -> list[SkipMarker]:
    """Scan a C++ runner file for comments or loader branches skipping packed weights."""
    if not runner_path.is_file():
        return []
    src = runner_path.read_text(encoding="utf-8", errors="replace")
    rel = _rel_path(runner_path, repo_root)
    findings: list[SkipMarker] = []
    seen: set[tuple[int, str]] = set()
    for line_no, line in enumerate(src.splitlines(), start=1):
        for kind, pat in SKIP_MARKER_PATTERNS:
            if pat.search(line):
                key = (line_no, kind)
                if key not in seen:
                    seen.add(key)
                    findings.append(
                        SkipMarker(
                            model=model_key,
                            file=rel,
                            line=line_no,
                            kind=kind,
                            snippet=line.strip()[:180],
                        )
                    )
    return findings


def _rel_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _extract_declared_lever_fields(struct_body: str) -> set[str]:
    fields: set[str] = set()
    for line in strip_cpp_comments(struct_body).splitlines():
        m = re.match(
            r"^\s*(?:bool|uint32_t|int32_t|uint64_t|float|double|std::string|"
            r"banz::[A-Za-z0-9_]+|banz_[a-z0-9_]+::[A-Za-z0-9_]+)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=",
            line,
        )
        if m:
            fields.add(m.group(1))
    return fields


def _strip_usage_and_json_lines(code: str) -> str:
    kept: list[str] = []
    for line in code.splitlines():
        if SERIALIZE_OR_LOG_LINE_RE.match(line):
            kept.append("")
            continue
        # Remove quoted string literals so help text / JSON key names never count as reads.
        kept.append(_strip_string_literals(line))
    return "\n".join(kept)


def _count_behavioral_hits(
    names: tuple[str, ...],
    code_outside_struct: str,
    helper_code: str,
) -> int:
    total = 0
    for nm in names:
        pat = re.compile(rf"\b{re.escape(nm)}\b")
        total += len(pat.findall(code_outside_struct))
        if helper_code:
            total += len(pat.findall(helper_code))
    return total


def detect_dead_levers(
    model_key: str,
    spec: dict[str, object],
    catalog: list[dict[str, str]],
    runner_path: Path,
    helper_paths: list[Path],
    repo_root: Path,
) -> list[DeadLeverFinding]:
    """Identify speed levers declared in the runner or enabled in model JSON with 0 runtime uses."""
    if not runner_path.is_file():
        return []
    src = runner_path.read_text(encoding="utf-8", errors="replace")
    s_start, s_end, s_body = extract_cpp_struct_span(src, "EngineLevers")
    outside = src[:s_start] + "\n" + src[s_end:] if s_start >= 0 else src
    clean_outside = _strip_usage_and_json_lines(strip_cpp_comments(outside))
    declared_fields = _extract_declared_lever_fields(s_body)

    helper_chunks: list[str] = []
    for hp in helper_paths:
        if hp.is_file():
            hsrc = hp.read_text(encoding="utf-8", errors="replace")
            helper_chunks.append(_strip_usage_and_json_lines(strip_cpp_comments(hsrc)))
    helper_code = "\n".join(helper_chunks)

    spec_levers = spec.get("levers", {})
    if not isinstance(spec_levers, dict):
        spec_levers = {}

    rel = _rel_path(runner_path, repo_root)
    dead: list[DeadLeverFinding] = []
    for entry in catalog:
        name = entry["name"]
        safety = entry["safety"]
        if safety == "hw_fault_gated":
            continue
        aliases = (name,) + LEVER_RUNNER_ALIASES.get(name, ())
        declared = any(a in declared_fields for a in aliases)
        spec_val = spec_levers.get(name)
        spec_active = (spec_val is True) or (
            isinstance(spec_val, str) and spec_val.strip().lower() not in ("off", "none", "false", "")
        )
        # Only count as a runner-level dead flag if the runner explicitly declares the field
        # OR models/<model>.json activates it. Unrelated cross-model levers are ignored.
        if not declared and not spec_active:
            continue
        hits = _count_behavioral_hits(aliases, clean_outside, helper_code)
        if hits == 0:
            classification = (
                "DEAD_ENABLED_IN_SPEC" if spec_active else "DEAD_DECLARED_IN_RUNNER"
            )
            dead.append(
                DeadLeverFinding(
                    model=model_key,
                    runner=rel,
                    lever=name,
                    safety=safety,
                    classification=classification,
                    spec_value=spec_val,
                    declared_in_runner=declared,
                    behavioral_hits=0,
                )
            )
    return dead


def _count_matching(names: list[str], pred) -> int:
    return sum(1 for n in names if pred(n))


def _extract_runner_u32_const(src: str, const_name: str) -> int | None:
    clean = strip_cpp_comments(src)
    m = re.search(rf"\bconstexpr\s+uint32_t\s+{re.escape(const_name)}\s*=\s*(\d+)u?\s*;", clean)
    return int(m.group(1)) if m else None


def audit_model_features(
    model_key: str,
    spec: dict[str, object],
    runner_paths: list[Path],
    repo_root: Path,
    *,
    hf_inv: dict[str, object] | None = None,
    pack_inv: dict[str, object] | None = None,
    require_vision: bool = False,
    opt_out_mtp: bool = False,
) -> tuple[list[FeatureFinding], list[SchemaMismatch]]:
    """Audit native config features and schema parity for a single model."""
    features: list[FeatureFinding] = []
    mismatches: list[SchemaMismatch] = []

    raw_sources: dict[str, str] = {}
    outside_sources: dict[str, str] = {}
    for rp in runner_paths:
        if rp.is_file():
            text = rp.read_text(encoding="utf-8", errors="replace")
            raw_sources[rp.name] = text
            s0, s1, _ = extract_cpp_struct_span(text, "EngineLevers")
            out = text[:s0] + "\n" + text[s1:] if s0 >= 0 else text
            outside_sources[rp.name] = _strip_usage_and_json_lines(strip_cpp_comments(out))
    combined_outside = "\n".join(outside_sources.values())
    combined_raw = "\n".join(raw_sources.values())

    hf_cfg: dict[str, object] = {}
    hf_text_cfg: dict[str, object] = {}
    hf_names: list[str] = []
    if hf_inv is not None:
        raw_cfg = hf_inv.get("config", {})
        if isinstance(raw_cfg, dict):
            hf_cfg = raw_cfg
            tc = raw_cfg.get("text_config")
            hf_text_cfg = tc if isinstance(tc, dict) else raw_cfg
        hf_names = list(hf_inv.get("tensor_names", []))

    pack_names: list[str] = list(pack_inv.get("tensor_names", [])) if pack_inv else []
    pack_excludes: list[str] = list(pack_inv.get("exclude_patterns", [])) if pack_inv else []
    if pack_inv and pack_inv.get("errors"):
        for err in pack_inv["errors"]:
            mismatches.append(
                SchemaMismatch(
                    model=model_key,
                    field="pack.bnzw_toc",
                    spec_value="valid_bnzw_toc",
                    observed_value="error",
                    verified_from="pack",
                    detail=str(err),
                )
            )

    dims = spec.get("dimensions", {}) if isinstance(spec.get("dimensions"), dict) else {}
    attn = dims.get("attention", {}) if isinstance(dims.get("attention"), dict) else {}
    indexer = attn.get("sparse_indexer", {}) if isinstance(attn.get("sparse_indexer"), dict) else {}
    sharding = spec.get("sharding", {}) if isinstance(spec.get("sharding"), dict) else {}
    rules = sharding.get("rules", {}) if isinstance(sharding.get("rules"), dict) else {}
    spec_excludes = [str(p) for p in rules.get("optional_text_only_excludes", [])]
    decode_loop = spec.get("decode_loop", {}) if isinstance(spec.get("decode_loop"), dict) else {}
    spec_cfg = decode_loop.get("speculation", {}) if isinstance(decode_loop.get("speculation"), dict) else {}
    hf_ref = spec.get("hf_reference", {}) if isinstance(spec.get("hf_reference"), dict) else {}
    arch = spec.get("architecture", {}) if isinstance(spec.get("architecture"), dict) else {}

    # --- (1) sparse_indexer ---
    idx_enabled = bool(indexer.get("enabled", False))
    if idx_enabled:
        hf_idx_cnt = _count_matching(hf_names, lambda n: ".indexer." in n) if hf_names else None
        pk_idx_cnt = _count_matching(pack_names, lambda n: ".indexer." in n) if pack_names else None
        if model_key == "qwen4_35b_a3b":
            has_qsa_idx_call = bool(
                re.search(
                    r"\b(?:run_qsa_indexer|qsa_sparse_indexer|run_live_qsa_sparse|index_qk_proj)\b",
                    combined_outside,
                )
            )
            status = STATUS_WIRED if has_qsa_idx_call else STATUS_UNWIRED
            detail = (
                "Qwen4 QSA 4Q:1KV indexer active in runner."
                if has_qsa_idx_call
                else "sparse_indexer.enabled=true in models/qwen4_35b_a3b.json, "
                     "but runners have 0 sparse indexer dispatch calls."
            )
            features.append(
                FeatureFinding(
                    model=model_key,
                    feature="sparse_indexer",
                    status=status,
                    required=True,
                    evidence="models/qwen4_35b_a3b.json:dimensions.attention.sparse_indexer",
                    detail=detail,
                    hf_tensors=hf_idx_cnt,
                    pack_tensors=pk_idx_cnt,
                )
            )
        else:
            has_live_dsa = bool(re.search(r"\brun_live_dsa_sparse_mla_layer\b", combined_outside))
            has_c5_dsa = bool(re.search(r"\bc5_dsa_can\b", combined_outside))
            uses_slow_d2h = has_live_dsa and bool(
                re.search(
                    r"run_live_dsa_sparse_mla_layer[\s\S]{0,8000}\b(?:memcpy_d2h|d2h_bytes|build_dsa_sparse_token_indices)\b",
                    combined_raw,
                )
            )
            if has_live_dsa and has_c5_dsa and not uses_slow_d2h:
                st = STATUS_WIRED
                det = "Live gen and long_ctx both invoke fast Card-5 MME DSA indexer."
            elif has_live_dsa or has_c5_dsa:
                st = STATUS_PARTIAL
                det = (
                    "long_ctx uses Card-5 FP8 MME DSA, while live gen run_live_dsa_sparse_mla_layer "
                    "still uses slow N=2048 BF16 tiles / CPU D2H round-trips."
                )
            else:
                st = STATUS_UNWIRED
                det = "sparse_indexer.enabled=true but no DSA indexer calls found in runner."
            features.append(
                FeatureFinding(
                    model=model_key,
                    feature="sparse_indexer",
                    status=st,
                    required=True,
                    evidence=f"models/{model_key}.json:dimensions.attention.sparse_indexer",
                    detail=det,
                    hf_tensors=hf_idx_cnt,
                    pack_tensors=pk_idx_cnt,
                )
            )

        # Schema mismatch check for sparse_indexer.kind
        idx_kind = str(indexer.get("kind", ""))
        inv_names = pack_names or hf_names
        if inv_names:
            has_qk_proj = any("indexer.index_qk_proj" in n for n in inv_names)
            has_glm_weights_proj = any("indexer.weights_proj" in n for n in inv_names)
            has_glm_compress_gate = any("index_kpool_compress_gate" in n for n in inv_names)
            if idx_kind == "dsa_lightning" and has_qk_proj and not (
                has_glm_weights_proj or has_glm_compress_gate
            ):
                mismatches.append(
                    SchemaMismatch(
                        model=model_key,
                        field="dimensions.attention.sparse_indexer.kind",
                        spec_value="dsa_lightning",
                        observed_value="qsa_3tensor_index_qk_proj",
                        verified_from="pack" if pack_names else "hf",
                        detail=(
                            "Found 3-tensor indexer (index_qk_proj + q/k_layernorm) without "
                            "GLM-5.3 weights_proj / index_kpool_compress_gate tensors."
                        ),
                    )
                )
        elif idx_kind == "dsa_lightning":
            # Static model-spec mismatch check when neither --hf-dir nor --pack-dir is supplied.
            num_kv_h = indexer.get("num_kv_heads")
            has_glm_fields = all(
                k in indexer for k in ("kpool_mode", "k_norm_type", "hadamard_dim")
            )
            if num_kv_h == 1 and not has_glm_fields:
                mismatches.append(
                    SchemaMismatch(
                        model=model_key,
                        field="dimensions.attention.sparse_indexer.kind",
                        spec_value="dsa_lightning",
                        observed_value="qsa_grouped_4q1kv_no_weights_proj_fields",
                        verified_from="static_model_spec",
                        detail=(
                            "Spec tags sparse_indexer.kind='dsa_lightning' but declares grouped "
                            "num_kv_heads=1 without dsa_lightning kpool_mode/k_norm_type/hadamard_dim "
                            "(Qwen4 uses a 3-tensor index_qk_proj schema; verify with --hf-dir/--pack-dir)."
                        ),
                    )
                )

    # --- (2) Native MTP (mtp.layers.0.* / layers.45.*) ---
    mtp_layers = int(spec_cfg.get("native_mtp_layers", 0) or 0)
    hf_mtp_layers = int(
        hf_text_cfg.get("mtp_num_hidden_layers", hf_text_cfg.get("num_nextn_predict_layers", 0))
        or 0
    )
    if mtp_layers > 0 or hf_mtp_layers > 0:
        if model_key == "glm53_flash":
            mtp_label = "mtp (layers.45)"
            hf_mtp_cnt = _count_matching(hf_names, lambda n: ".layers.45." in n) if hf_names else None
            pk_mtp_cnt = _count_matching(pack_names, lambda n: ".layers.45." in n) if pack_names else None
            has_mtp_exec = bool(
                re.search(
                    r"\b(?:load_mtp_layer45|forward_mtp_layer45|mtp_l45_draft|native_mtp_propose)\b",
                    combined_outside,
                )
            )
            is_excluded = any("layers.45" in p for p in spec_excludes + pack_excludes)
            if has_mtp_exec:
                st = STATUS_WIRED
                det = "Native 1-layer MTP (layers.45) loader and drafter wired."
            elif opt_out_mtp and is_excluded:
                st = STATUS_EXCLUDED_OPT_OUT
                det = "layers.45 excluded via optional_text_only_excludes (--opt-out-mtp)."
            else:
                st = STATUS_UNWIRED
                det = (
                    "native_mtp_layers=1 declared, but layers.45.* is excluded from main pack "
                    "and no sidecar MTP loader/drafter exists in banz_glm53_runner.cpp."
                )
        else:
            mtp_label = "mtp (mtp.layers.0)"
            hf_mtp_cnt = _count_matching(hf_names, lambda n: n.startswith("mtp.")) if hf_names else None
            pk_mtp_cnt = _count_matching(pack_names, lambda n: n.startswith("mtp.")) if pack_names else None
            has_mtp_exec = bool(
                re.search(
                    r"\b(?:load_native_mtp|forward_native_mtp|native_mtp_propose|mtp_draft_step)\b",
                    combined_outside,
                )
            )
            skips_mtp = bool(re.search(r'rfind\("mtp\.",\s*0\)\s*==\s*0', combined_raw))
            if has_mtp_exec:
                st = STATUS_WIRED
                det = "Native 1-layer MTP (mtp.layers.0) loader and drafter wired."
            elif opt_out_mtp:
                st = STATUS_EXCLUDED_OPT_OUT
                det = "mtp.layers.0 explicitly opted out (--opt-out-mtp)."
            else:
                st = STATUS_UNWIRED
                det = (
                    "native_mtp_layers=1 declared and mtp.* tensors are packed, "
                    "but runner skips them at load via continue."
                    if skips_mtp
                    else "native_mtp_layers=1 declared, but no native MTP forward path found."
                )
        features.append(
            FeatureFinding(
                model=model_key,
                feature=mtp_label,
                status=st,
                required=not opt_out_mtp,
                evidence=f"models/{model_key}.json:decode_loop.speculation.native_mtp_layers",
                detail=det,
                hf_tensors=hf_mtp_cnt,
                pack_tensors=pk_mtp_cnt,
            )
        )

    # --- (3) index_share_for_mtp_iteration ---
    spec_idx_share = bool(indexer.get("index_share_for_mtp_iteration", False))
    hf_idx_share = bool(hf_text_cfg.get("index_share_for_mtp_iteration", False))
    if spec_idx_share or hf_idx_share:
        has_idx_share = bool(
            re.search(r"\bindex_share(?:_for_mtp_iteration)?\b", combined_outside)
        )
        features.append(
            FeatureFinding(
                model=model_key,
                feature="index_share_for_mtp_iteration",
                status=STATUS_WIRED if has_idx_share else STATUS_UNWIRED,
                required=True,
                evidence=f"models/{model_key}.json:dimensions.attention.sparse_indexer.index_share_for_mtp_iteration",
                detail=(
                    "Indexer top-k sharing wired for MTP / verify iterations."
                    if has_idx_share
                    else "index_share_for_mtp_iteration=true, but 0 behavioral references in runner "
                         "(re-runs full indexer for every draft/verify token)."
                ),
            )
        )
    if (
        hf_inv is not None
        and ("index_share_for_mtp_iteration" in hf_text_cfg)
        and (bool(hf_text_cfg["index_share_for_mtp_iteration"]) != spec_idx_share)
    ):
        mismatches.append(
            SchemaMismatch(
                model=model_key,
                field="index_share_for_mtp_iteration",
                spec_value=str(spec_idx_share).lower(),
                observed_value=str(bool(hf_text_cfg["index_share_for_mtp_iteration"])).lower(),
                verified_from="hf",
                detail="HF config.json index_share_for_mtp_iteration disagrees with model spec.",
            )
        )

    # --- (4) model.visual.* (vision tower) ---
    has_vision = bool(hf_ref.get("multimodal_vision", False)) or ("vision_config" in hf_cfg)
    if has_vision:
        hf_vis_cnt = _count_matching(hf_names, lambda n: n.startswith("model.visual.")) if hf_names else None
        pk_vis_cnt = _count_matching(pack_names, lambda n: n.startswith("model.visual.")) if pack_names else None
        has_vis_exec = bool(re.search(r"\b(?:forward_vision|vision_encoder|patch_embed)\b", combined_outside))
        in_excludes = any("visual" in p for p in spec_excludes + pack_excludes)
        if has_vis_exec:
            st = STATUS_WIRED
            det = "Vision tower wired in runner."
        elif require_vision:
            st = STATUS_UNWIRED
            det = "multimodal_vision=true and --require-vision set, but no vision encoder wired."
        else:
            st = STATUS_EXCLUDED_OPT_OUT
            det = (
                "Text-only engine opt-out (model.visual.* listed in exclude patterns)."
                if in_excludes
                else "Text-only engine opt-out (note: model.visual.* not yet listed in "
                     "spec optional_text_only_excludes)."
            )
        features.append(
            FeatureFinding(
                model=model_key,
                feature="model.visual.*",
                status=st,
                required=require_vision,
                evidence=f"models/{model_key}.json:hf_reference.multimodal_vision",
                detail=det,
                hf_tensors=hf_vis_cnt,
                pack_tensors=pk_vis_cnt,
            )
        )

    # --- (5) Compile-time runner cap vs model spec mismatches ---
    supported_tp = sharding.get("supported_tp", [])
    if isinstance(supported_tp, list) and supported_tp:
        max_spec_tp = max(int(x) for x in supported_tp)
        for rp_name, raw_src in raw_sources.items():
            max_runner_tp = _extract_runner_u32_const(raw_src, "kMaxTp")
            if max_runner_tp is not None and max_spec_tp > max_runner_tp:
                mismatches.append(
                    SchemaMismatch(
                        model=model_key,
                        field="sharding.supported_tp",
                        spec_value=str(supported_tp),
                        observed_value=f"{rp_name}:kMaxTp={max_runner_tp}",
                        verified_from="runner_source",
                        detail=(
                            f"Model spec advertises TP={max_spec_tp}, but {rp_name} caps "
                            f"kMaxTp={max_runner_tp}."
                        ),
                    )
                )

    max_pos = int(arch.get("max_position_embeddings", 0) or 0)
    kv_block = int((spec.get("kv_cache") or {}).get("block_tokens", 128) or 128)
    if max_pos > 0:
        for rp_name, raw_src in raw_sources.items():
            max_skv = _extract_runner_u32_const(raw_src, "kMaxSkvBlks")
            if max_skv is not None and max_skv * kv_block < max_pos:
                mismatches.append(
                    SchemaMismatch(
                        model=model_key,
                        field="architecture.max_position_embeddings",
                        spec_value=str(max_pos),
                        observed_value=f"{rp_name}:kMaxSkvBlks*{kv_block}={max_skv * kv_block}",
                        verified_from="runner_source",
                        detail=(
                            f"Model supports {max_pos} positions, but {rp_name} kMaxSkvBlks={max_skv} "
                            f"caps sequences at {max_skv * kv_block} tokens."
                        ),
                    )
                )

    # --- (6) HF config.json core dimension checks when --hf-dir provided ---
    if hf_text_cfg:
        for key in ("hidden_size", "num_hidden_layers", "vocab_size"):
            if key in hf_text_cfg and key in arch and int(hf_text_cfg[key]) != int(arch[key]):
                mismatches.append(
                    SchemaMismatch(
                        model=model_key,
                        field=f"architecture.{key}",
                        spec_value=str(arch[key]),
                        observed_value=str(hf_text_cfg[key]),
                        verified_from="hf",
                        detail=f"HF config.json {key} disagrees with model spec JSON.",
                    )
                )

    return features, mismatches


def run_parity_audit(
    repo_root: Path,
    models: list[str],
    *,
    hf_dirs: dict[str, Path] | None = None,
    pack_dirs: dict[str, Path] | None = None,
    registry_json: Path | None = None,
    require_vision: bool = False,
    opt_out_mtp: bool = False,
) -> dict[str, object]:
    """Run full Gate E parity audit across requested models and return structured dict."""
    hf_dirs = hf_dirs or {}
    pack_dirs = pack_dirs or {}
    cpp_catalog_path = repo_root / "engine" / "src" / "speed_levers.cpp"
    catalog = parse_speed_lever_catalog(cpp_path=cpp_catalog_path, registry_json=registry_json)

    all_features: list[FeatureFinding] = []
    all_mismatches: list[SchemaMismatch] = []
    all_skips: list[SkipMarker] = []
    all_dead: list[DeadLeverFinding] = []
    per_model_inventories: dict[str, dict[str, object]] = {}

    for raw_m in models:
        mkey = normalize_model_key(raw_m)
        if mkey not in MODEL_CONFIGS:
            raise ValueError(f"unknown model key {raw_m!r}; known: {sorted(MODEL_CONFIGS)}")
        mcfg = MODEL_CONFIGS[mkey]
        spec_path = repo_root / str(mcfg["spec"])
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        runner_paths = [repo_root / str(p) for p in mcfg["runners"]]
        helper_paths = [repo_root / str(p) for p in mcfg["helpers"]]

        hf_inv = read_hf_inventory(hf_dirs[mkey]) if mkey in hf_dirs else None
        pack_inv = read_pack_inventory(pack_dirs[mkey]) if mkey in pack_dirs else None
        per_model_inventories[mkey] = {
            "spec": str(mcfg["spec"]),
            "runners": [str(p) for p in mcfg["runners"]],
            "hf_inspected": hf_inv is not None,
            "hf_tensor_count": len(hf_inv["tensor_names"]) if hf_inv else None,
            "pack_inspected": pack_inv is not None,
            "pack_tensor_count": len(pack_inv["tensor_names"]) if pack_inv else None,
            "pack_excluded_tensors": pack_inv["excluded_tensors"] if pack_inv else None,
        }

        feats, mms = audit_model_features(
            mkey,
            spec,
            runner_paths,
            repo_root,
            hf_inv=hf_inv,
            pack_inv=pack_inv,
            require_vision=require_vision,
            opt_out_mtp=opt_out_mtp,
        )
        all_features.extend(feats)
        all_mismatches.extend(mms)

        for rp in runner_paths:
            all_skips.extend(scan_skip_markers(mkey, rp, repo_root))
            all_dead.extend(
                detect_dead_levers(mkey, spec, catalog, rp, helper_paths, repo_root)
            )

    unwired_required = [
        f for f in all_features if f.status == STATUS_UNWIRED and f.required
    ]
    partial_features = [f for f in all_features if f.status == STATUS_PARTIAL]
    dead_spec_enabled = [d for d in all_dead if d.classification == "DEAD_ENABLED_IN_SPEC"]

    strict_pass = (
        len(unwired_required) == 0
        and len(all_mismatches) == 0
        and len(all_dead) == 0
    )
    return {
        "gate": "E_model_parity",
        "schema_version": 1,
        "registry_lever_count": len(catalog),
        "models": per_model_inventories,
        "summary": {
            "strict_pass": strict_pass,
            "features_total": len(all_features),
            "wired": sum(1 for f in all_features if f.status == STATUS_WIRED),
            "partial": len(partial_features),
            "unwired_required": len(unwired_required),
            "excluded_opt_out": sum(
                1 for f in all_features if f.status == STATUS_EXCLUDED_OPT_OUT
            ),
            "schema_mismatches": len(all_mismatches),
            "skip_markers": len(all_skips),
            "dead_levers_total": len(all_dead),
            "dead_levers_enabled_in_spec": len(dead_spec_enabled),
        },
        "features": [asdict(f) for f in all_features],
        "schema_mismatches": [asdict(m) for m in all_mismatches],
        "skip_markers": [asdict(s) for s in all_skips],
        "dead_levers": [asdict(d) for d in all_dead],
    }


def render_markdown(report: dict[str, object]) -> str:
    s = report["summary"]
    lines = [
        "# Pass-6 Gate E: Native Model-Feature Parity Report",
        "",
        f"- **Strict Verdict:** {'PASS' if s['strict_pass'] else 'FAIL'}",
        f"- **Registry Levers Parsed:** {report['registry_lever_count']}",
        f"- **Features:** total={s['features_total']} | wired={s['wired']} | partial={s['partial']} "
        f"| unwired_required={s['unwired_required']} | excluded_opt_out={s['excluded_opt_out']}",
        f"- **Schema Mismatches:** {s['schema_mismatches']} | **Skip Markers:** {s['skip_markers']} "
        f"| **Dead Levers:** {s['dead_levers_total']} (enabled_in_spec={s['dead_levers_enabled_in_spec']})",
        "",
        "## Native Features",
        "| Model | Feature | Status | Required | HF Tensors | Pack Tensors | Detail |",
        "|---|---|---|---|---:|---:|---|",
    ]
    for f in report["features"]:
        hft = "-" if f["hf_tensors"] is None else str(f["hf_tensors"])
        pkt = "-" if f["pack_tensors"] is None else str(f["pack_tensors"])
        lines.append(
            f"| `{f['model']}` | `{f['feature']}` | **{f['status']}** | {f['required']} "
            f"| {hft} | {pkt} | {f['detail']} |"
        )
    if report["schema_mismatches"]:
        lines.extend(
            [
                "",
                "## Schema & Cap Mismatches",
                "| Model | Field | Spec | Observed | Source | Detail |",
                "|---|---|---|---|---|---|",
            ]
        )
        for m in report["schema_mismatches"]:
            lines.append(
                f"| `{m['model']}` | `{m['field']}` | `{m['spec_value']}` "
                f"| `{m['observed_value']}` | `{m['verified_from']}` | {m['detail']} |"
            )
    if report["skip_markers"]:
        lines.extend(
            [
                "",
                "## Silent Weight-Skip Markers",
                "| Model | File:Line | Kind | Snippet |",
                "|---|---|---|---|",
            ]
        )
        for sk in report["skip_markers"]:
            snip = str(sk["snippet"]).replace("|", "\\|")
            lines.append(
                f"| `{sk['model']}` | `{sk['file']}:{sk['line']}` | `{sk['kind']}` | `{snip}` |"
            )
    if report["dead_levers"]:
        lines.extend(
            [
                "",
                "## Dead Speed Lever Flags (0 Runtime Behavioral Uses)",
                "| Model | Runner | Lever | Safety | Class | Spec Value |",
                "|---|---|---|---|---|---|",
            ]
        )
        for d in report["dead_levers"]:
            sv = "unset" if d["spec_value"] is None else str(d["spec_value"])
            lines.append(
                f"| `{d['model']}` | `{d['runner']}` | `{d['lever']}` | `{d['safety']}` "
                f"| `{d['classification']}` | `{sv}` |"
            )
    return "\n".join(lines) + "\n"


def _parse_model_dir_args(raw_list: list[str], models: list[str], flag: str) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for item in raw_list:
        if "=" in item:
            m, p = item.split("=", 1)
            out[normalize_model_key(m)] = Path(p)
        elif len(models) == 1:
            out[normalize_model_key(models[0])] = Path(item)
        else:
            raise ValueError(
                f"{flag} {item!r} must use model=path syntax when auditing multiple models"
            )
    return out


def main(argv: list[str]) -> int:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", type=Path, default=default_root)
    ap.add_argument(
        "--models",
        default="glm53_flash,qwen4_35b_a3b",
        help="Comma-separated model keys (default: glm53_flash,qwen4_35b_a3b)",
    )
    ap.add_argument(
        "--hf-dir",
        action="append",
        default=[],
        help="Optional HF checkpoint dir (model=path or plain path for single model)",
    )
    ap.add_argument(
        "--pack-dir",
        action="append",
        default=[],
        help="Optional .bnzw pack dir (model=path or plain path for single model)",
    )
    ap.add_argument("--registry-json", type=Path, help="Optional --list-levers JSON file")
    ap.add_argument("--out-json", type=Path, help="Write structured JSON report here")
    ap.add_argument("--out-md", type=Path, help="Write markdown summary here")
    ap.add_argument("--format", choices=("both", "json", "markdown"), default="both")
    ap.add_argument("--require-vision", action="store_true")
    ap.add_argument("--opt-out-mtp", action="store_true")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Always exit 0")
    mode.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on any UNWIRED required feature, schema mismatch, or dead lever flag",
    )
    args = ap.parse_args(argv)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    try:
        hf_dirs = _parse_model_dir_args(args.hf_dir, models, "--hf-dir")
        pack_dirs = _parse_model_dir_args(args.pack_dir, models, "--pack-dir")
        report = run_parity_audit(
            args.repo_root,
            models,
            hf_dirs=hf_dirs,
            pack_dirs=pack_dirs,
            registry_json=args.registry_json,
            require_vision=args.require_vision,
            opt_out_mtp=args.opt_out_mtp,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    json_text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    md_text = render_markdown(report)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json_text, encoding="utf-8", newline="\n")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md_text, encoding="utf-8", newline="\n")

    if args.format in ("markdown", "both"):
        print(md_text, end="")
    if args.format in ("json", "both"):
        print(json_text, end="")

    if args.strict and not report["summary"]["strict_pass"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
