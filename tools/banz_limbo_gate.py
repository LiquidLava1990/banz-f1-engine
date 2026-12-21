#!/usr/bin/env python3
"""Anti-Limbo and Wiring Audit Gate for banz-f1.

Audits four wiring surfaces across the repository using Python 3 standard
library only (fast enough for CI in < 2s):

1. TPC Kernels (kernels/src/*.c):
   Checks build registration (CMakeLists.txt / tools/banz_forge.py),
   layout registration (engine/src/kernel_arg_layouts.inc), and live C++
   caller references (engine/src/, tools/banz_*).
   Statuses: WIRED_LIVE, REGISTERED_ONLY, ORPHAN_LIMBO.

2. Rust Server Modules (server/src/*.rs):
   Checks module declaration in server/src/lib.rs or server/src/main.rs AND
   production (non-cfg(test)) reference in http_server.rs, main.rs, or
   runner_bridge.rs (not merely re-exported in lib.rs).
   Statuses: WIRED_LIVE, LIB_ONLY_LIMBO, ORPHAN_LIMBO.

3. C++ Runner Driver Headers (tools/banz_*_*.hpp):
   Checks direct or transitive #include reachability from at least one live
   runner root (banz_dsv41_runner.cpp, banz_dsv41_session.hpp,
   banz_dsv41_serve.hpp, banz_qwen4_runner.cpp, banz_glm53_runner.cpp).
   Statuses: WIRED_LIVE, ORPHAN_LIMBO.

4. Opt-In BANZ_* Env Levers:
   Scans std::getenv("BANZ_...") and runner env-reader helpers across tools/
   and engine/, cross-checking against deploy/*/best_config.env and
   tools/banz_forge.py.
   Statuses: LIVE_ON, FORGE_TRACKED_OPT_IN, UNTRACKED_LIMBO.

5. Dated Quarantine Allowlist (tools/limbo_quarantine.json, optional):
   Supports entries with {path, reason, expires (YYYY-MM-DD)}. Under --strict,
   exits 1 if any un-quarantined limbo item exists, or if any quarantine entry
   is expired or malformed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import re
import sys
import time
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

# ---------------------------------------------------------------------------
# Constants & precompiled linear-time regexes
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1

LIVE_RUNNER_ROOTS: Tuple[str, ...] = (
    "banz_dsv41_runner.cpp",
    "banz_dsv41_session.hpp",
    "banz_dsv41_serve.hpp",
    "banz_qwen4_runner.cpp",
    "banz_glm53_runner.cpp",
)

RUST_ENTRYPOINT_FILES: Tuple[str, ...] = (
    "http_server.rs",
    "main.rs",
    "runner_bridge.rs",
)

CPP_EXTENSIONS: Set[str] = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
CPP_ENV_EXTENSIONS: Set[str] = CPP_EXTENSIONS | {".inc"}

# Linear-time C/C++ string & comment matcher (no nested quantifier backtracking).
_CPP_STR_OR_COMMENT_RE = re.compile(
    r'"(?:[^"\\]|\\.)*"'
    r"|'(?:[^'\\]|\\.)*'"
    r"|//[^\n]*"
    r"|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/"
)

# Linear-time Rust string & comment matcher (avoids treating 'a lifetimes as chars).
_RUST_STR_OR_COMMENT_RE = re.compile(
    r'"(?:[^"\\]|\\.)*"'
    r"|//[^\n]*"
    r"|/\*[^*]*\*+(?:[^/*][^*]*\*+)*/"
)

_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_QUOTED_STR_RE = re.compile(r'"([^"\\\n]+)"')
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*["<]([^">\n]+)[">]', re.MULTILINE)
_CMAKE_VARIANT_RE = re.compile(
    r"\bbanz_decode_variant\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+([A-Za-z_][A-Za-z0-9_]*)\b"
)
_CMAKE_FOREACH_STAGE_RE = re.compile(
    r"foreach\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+IN\s+ITEMS\s+([^)]+)\)(.*?)endforeach\s*\(",
    re.DOTALL,
)
_RUST_MOD_DECL_RE = re.compile(
    r"(?P<attrs>(?:#\[[^\]]*\]\s*)*)"
    r"(?:pub(?:\s*\([^)]*\))?\s+)?mod\s+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*;"
)
_RUST_MOD_STRIP_RE = re.compile(
    r"(?:\bpub(?:\s*\([^)]*\))?\s+)?\bmod\s+[A-Za-z_][A-Za-z0-9_]*\s*;"
)
_RUST_CFG_TEST_MOD_RE = re.compile(r"#\[cfg\s*\(\s*test\s*\)\]\s*mod\s+tests\b")
_RUST_PUB_USE_RE = re.compile(
    r"\bpub\s+use\s+(?:crate::|self::)?(?P<mod>[A-Za-z_][A-Za-z0-9_]*)::(?P<items>\{[^}]*\}|[A-Za-z_][A-Za-z0-9_]*)\s*;",
    re.DOTALL,
)

# Env lever extractors: raw getenv + known banz-f1 env-reader wrappers.
_GETENV_BANZ_RE = re.compile(
    r'\b(?:std::)?getenv\s*\(\s*"(BANZ_[A-Z0-9_]+)"\s*\)'
)
_HELPER_BANZ_RE = re.compile(
    r"\b(?:[A-Za-z_][A-Za-z0-9_]*::)*"
    r"(?:read_(?:bool|u32|i32|int|mib|str|string|float)_env(?:_flag|_limit)?"
    r"|env_(?:is|eq|flag(?:_enabled)?|bool|int|u32|str)"
    r"|apply_legacy_bool(?:_env)?)"
    r'\s*\(\s*"(BANZ_[A-Z0-9_]+)"'
)
_DEPLOY_ENV_ASSIGN_RE = re.compile(
    r"^\s*(?:export\s+)?(BANZ_[A-Z0-9_]+)\s*=(.*)$"
)
_BANZ_TOKEN_RE = re.compile(r"\bBANZ_[A-Z0-9_]+\b")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _rel_posix(path: Path, repo: Path) -> str:
    return path.relative_to(repo).as_posix()


def strip_cpp_comments(text: str) -> str:
    """Remove // and /* */ comments while preserving string/char literals."""
    return _CPP_STR_OR_COMMENT_RE.sub(
        lambda m: m.group(0) if m.group(0)[0] in ('"', "'") else " ",
        text,
    )


def strip_rust_comments(text: str) -> str:
    """Remove // and /* */ comments while preserving string literals."""
    return _RUST_STR_OR_COMMENT_RE.sub(
        lambda m: m.group(0) if m.group(0)[0] == '"' else " ",
        text,
    )


def strip_cmake_comments(text: str) -> str:
    """Remove # line comments from CMakeLists.txt."""
    out: List[str] = []
    for line in text.splitlines():
        idx = line.find("#")
        out.append(line[:idx] if idx >= 0 else line)
    return "\n".join(out)


def _iter_dir_files(root_dir: Path, extensions: Set[str]) -> Iterable[Path]:
    for dp, _, fns in os.walk(root_dir):
        base = Path(dp)
        for fn in sorted(fns):
            p = base / fn
            if p.suffix in extensions:
                yield p


def _iter_repo_files(
    repo: Path, subdirs: Sequence[str], extensions: Set[str]
) -> Iterable[Path]:
    """Yield files under repo subdirectories matching extensions, sorted per directory."""
    for sub in subdirs:
        sub_dir = repo / sub
        if sub_dir.is_dir():
            yield from _iter_dir_files(sub_dir, extensions)


def _extract_banz_tokens_fallback(text: str) -> Set[str]:
    found: Set[str] = set()
    for line in text.splitlines():
        code = line.split("#", 1)[0]
        if "BANZ_" in code:
            found.update(_BANZ_TOKEN_RE.findall(code))
    return found


def extract_python_banz_tokens(text: str) -> Set[str]:
    """Extract BANZ_* identifiers from Python code & string literals (ignoring # comments)."""
    found: Set[str] = set()
    try:
        reader = io.StringIO(text).readline
        for tok in tokenize.generate_tokens(reader):
            if tok.type != tokenize.COMMENT and "BANZ_" in tok.string:
                found.update(_BANZ_TOKEN_RE.findall(tok.string))
    except (tokenize.TokenError, IndentationError):
        # Fallback if a snippet is syntactically incomplete.
        found.update(_extract_banz_tokens_fallback(text))
    return found


def strip_rust_test_block(text: str) -> str:
    """Truncate trailing `#[cfg(test)] mod tests` block so test-only refs do not count as live."""
    m = _RUST_CFG_TEST_MOD_RE.search(text)
    return text[: m.start()] if m else text


def parse_iso_date(value: str) -> Optional[dt.date]:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value.strip()):
        return None
    try:
        return dt.date.fromisoformat(value.strip())
    except ValueError:
        return None


def normalize_quarantine_key(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    if cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


# ---------------------------------------------------------------------------
# Quarantine handling
# ---------------------------------------------------------------------------


@dataclass
class QuarantineEntry:
    path: str
    reason: str
    expires: str
    expires_date: dt.date
    expired: bool = False
    matched: bool = False


@dataclass
class QuarantineState:
    loaded: bool = False
    file_path: Optional[str] = None
    entries: Dict[str, QuarantineEntry] = field(default_factory=dict)
    expired_entries: List[Dict[str, Any]] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    def lookup(self, item_id: str, alt_keys: Sequence[str] = ()) -> Optional[QuarantineEntry]:
        for key in (item_id, *alt_keys):
            entry = self.entries.get(key)
            if entry is not None:
                entry.matched = True
                if not entry.expired:
                    return entry
                return None
        return None


def _resolve_quarantine_relpath(quarantine_path: Path, repo: Path) -> str:
    try:
        return _rel_posix(quarantine_path, repo)
    except ValueError:
        return quarantine_path.as_posix()


def _read_quarantine_entries(
    quarantine_path: Path, state: QuarantineState
) -> Optional[List[Any]]:
    try:
        raw = json.loads(_read_text(quarantine_path))
    except json.JSONDecodeError as exc:
        state.errors.append(f"Invalid JSON in quarantine file: {exc}")
        return None

    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
        return raw["entries"]
    state.errors.append(
        "Quarantine JSON must be a list or an object containing an 'entries' list."
    )
    return None


def _parse_quarantine_entry(
    idx: int,
    item: Any,
    state: QuarantineState,
    today: dt.date,
) -> Optional[QuarantineEntry]:
    if not isinstance(item, dict):
        state.errors.append(f"Entry #{idx}: expected JSON object.")
        return None

    raw_path = item.get("path")
    reason = item.get("reason")
    expires = item.get("expires")

    if not isinstance(raw_path, str) or not raw_path.strip():
        state.errors.append(f"Entry #{idx}: missing or empty 'path'.")
        return None
    if not isinstance(reason, str) or not reason.strip():
        state.errors.append(f"Entry #{idx} ({raw_path}): missing or empty 'reason'.")
        return None
    exp_date = parse_iso_date(expires) if isinstance(expires, str) else None
    if exp_date is None:
        state.errors.append(
            f"Entry #{idx} ({raw_path}): invalid 'expires' date {expires!r} (expected YYYY-MM-DD)."
        )
        return None

    norm_key = normalize_quarantine_key(raw_path)
    if norm_key in state.entries:
        state.errors.append(f"Entry #{idx}: duplicate quarantine path {norm_key!r}.")
        return None

    return QuarantineEntry(
        path=norm_key,
        reason=reason.strip(),
        expires=exp_date.isoformat(),
        expires_date=exp_date,
        expired=today > exp_date,
    )


def _register_quarantine_entry(
    entry: QuarantineEntry, state: QuarantineState, today: dt.date
) -> None:
    state.entries[entry.path] = entry
    if entry.expired:
        state.expired_entries.append(
            {
                "path": entry.path,
                "reason": entry.reason,
                "expires": entry.expires,
                "days_overdue": (today - entry.expires_date).days,
            }
        )


def load_quarantine(
    quarantine_path: Optional[Path],
    repo: Path,
    today: dt.date,
) -> QuarantineState:
    state = QuarantineState()
    if quarantine_path is None or not quarantine_path.exists():
        return state

    state.loaded = True
    state.file_path = _resolve_quarantine_relpath(quarantine_path, repo)
    raw_entries = _read_quarantine_entries(quarantine_path, state)
    if raw_entries is None:
        return state

    for idx, item in enumerate(raw_entries):
        entry = _parse_quarantine_entry(idx, item, state, today)
        if entry is not None:
            _register_quarantine_entry(entry, state, today)

    return state


# ---------------------------------------------------------------------------
# Audit 1: TPC Kernels (kernels/src/*.c)
# ---------------------------------------------------------------------------


def _extract_cmake_tokens_and_variants(cmake_text: str) -> Tuple[Set[str], Dict[str, Set[str]]]:
    clean = strip_cmake_comments(cmake_text)
    tokens = set(_IDENT_RE.findall(clean))

    # Expand simple `foreach(var IN ITEMS a b c) ... prefix_${var} ... endforeach()` patterns.
    for m in _CMAKE_FOREACH_STAGE_RE.finditer(clean):
        var_name = m.group(1)
        items = m.group(2).split()
        body = m.group(3)
        placeholder = "${" + var_name + "}"
        if placeholder in body:
            for item in items:
                expanded = body.replace(placeholder, item)
                tokens.update(_IDENT_RE.findall(expanded))

    variants_by_src: Dict[str, Set[str]] = {}
    for alias, src in _CMAKE_VARIANT_RE.findall(clean):
        if alias.startswith("$") or src.startswith("$"):
            continue
        variants_by_src.setdefault(src, set()).add(alias)

    return tokens, variants_by_src


def _get_clean_cpp(path: Path, cache: Optional[Dict[Path, str]]) -> str:
    if cache is None:
        return strip_cpp_comments(_read_text(path))
    rp = path.resolve()
    cached = cache.get(rp)
    if cached is None:
        cached = strip_cpp_comments(_read_text(rp))
        cache[rp] = cached
    return cached


@dataclass
class _TpcKernelIndex:
    cmake_tokens: Set[str]
    variants_by_src: Dict[str, Set[str]]
    forge_tokens: Set[str]
    layout_quoted: Set[str]
    layout_text: str
    token_to_files: Dict[str, List[str]]


def _collect_kernel_cpp_candidates(repo: Path) -> List[Path]:
    candidates: List[Path] = []
    engine_src = repo / "engine" / "src"
    if engine_src.is_dir():
        candidates.extend(
            p for p in sorted(engine_src.iterdir()) if p.is_file() and p.suffix in CPP_EXTENSIONS
        )
    tools_dir = repo / "tools"
    if tools_dir.is_dir():
        candidates.extend(
            p
            for p in sorted(tools_dir.glob("banz_*"))
            if p.is_file() and p.suffix in CPP_EXTENSIONS and p.name != "banz_gen_kernel_layouts.cpp"
        )
    return candidates


def _build_cpp_token_index(
    repo: Path, cpp_cache: Optional[Dict[Path, str]]
) -> Dict[str, List[str]]:
    token_to_files: Dict[str, List[str]] = {}
    for p in _collect_kernel_cpp_candidates(repo):
        rel = _rel_posix(p, repo)
        clean = _get_clean_cpp(p, cpp_cache)
        for tok in set(_IDENT_RE.findall(clean)):
            token_to_files.setdefault(tok, []).append(rel)
    return token_to_files


def _load_tpc_kernel_index(
    repo: Path, cpp_cache: Optional[Dict[Path, str]]
) -> _TpcKernelIndex:
    cmake_path = repo / "CMakeLists.txt"
    cmake_tokens: Set[str] = set()
    variants_by_src: Dict[str, Set[str]] = {}
    if cmake_path.is_file():
        cmake_tokens, variants_by_src = _extract_cmake_tokens_and_variants(_read_text(cmake_path))

    forge_path = repo / "tools" / "banz_forge.py"
    forge_tokens = set(_IDENT_RE.findall(_read_text(forge_path))) if forge_path.is_file() else set()

    layouts_path = repo / "engine" / "src" / "kernel_arg_layouts.inc"
    layout_text = _read_text(layouts_path) if layouts_path.is_file() else ""
    layout_quoted = set(_QUOTED_STR_RE.findall(layout_text)) if layout_text else set()

    return _TpcKernelIndex(
        cmake_tokens=cmake_tokens,
        variants_by_src=variants_by_src,
        forge_tokens=forge_tokens,
        layout_quoted=layout_quoted,
        layout_text=layout_text,
        token_to_files=_build_cpp_token_index(repo, cpp_cache),
    )


def _resolve_kernel_cpp_refs(
    stem: str,
    aliases: Sequence[str],
    token_to_files: Dict[str, List[str]],
) -> Tuple[List[str], List[str]]:
    cpp_refs_set: Set[str] = set(token_to_files.get(stem, ()))
    matched_aliases: List[str] = []
    for alias in aliases:
        alias_refs = token_to_files.get(alias, ())
        if alias_refs:
            cpp_refs_set.update(alias_refs)
            matched_aliases.append(alias)
    return sorted(cpp_refs_set), matched_aliases


def _classify_tpc_kernel(kf: Path, repo: Path, index: _TpcKernelIndex) -> Dict[str, Any]:
    stem = kf.stem
    rel = _rel_posix(kf, repo)
    in_cmake = stem in index.cmake_tokens
    in_forge = stem in index.forge_tokens
    in_build = in_cmake or in_forge
    in_layouts = (stem in index.layout_quoted) or (f"kernels/src/{stem}.c" in index.layout_text)

    aliases = sorted(index.variants_by_src.get(stem, set()))
    cpp_refs, matched_aliases = _resolve_kernel_cpp_refs(stem, aliases, index.token_to_files)
    in_cpp = bool(cpp_refs)

    missing: List[str] = []
    if not in_build:
        missing.append("build(CMakeLists.txt|banz_forge.py)")
    if not in_layouts:
        missing.append("kernel_arg_layouts.inc")
    if not in_cpp:
        missing.append("live_cpp_caller")

    if in_build and in_layouts and in_cpp:
        status = "WIRED_LIVE"
    elif in_build or in_layouts or in_cpp:
        status = "REGISTERED_ONLY"
    else:
        status = "ORPHAN_LIMBO"

    return {
        "id": rel,
        "name": stem,
        "path": rel,
        "status": status,
        "is_limbo": status != "WIRED_LIVE",
        "in_cmake": in_cmake,
        "in_forge": in_forge,
        "in_layouts": in_layouts,
        "in_cpp": in_cpp,
        "cpp_refs_count": len(cpp_refs),
        "cpp_refs_sample": cpp_refs[:5],
        "variant_aliases": aliases,
        "matched_aliases": matched_aliases,
        "missing": missing,
    }


def audit_tpc_kernels(
    repo: Path, cpp_cache: Optional[Dict[Path, str]] = None
) -> List[Dict[str, Any]]:
    kernels_dir = repo / "kernels" / "src"
    if not kernels_dir.is_dir():
        return []

    kernel_files = sorted(kernels_dir.glob("*.c"))
    if not kernel_files:
        return []

    index = _load_tpc_kernel_index(repo, cpp_cache)
    return [_classify_tpc_kernel(kf, repo, index) for kf in kernel_files]


# ---------------------------------------------------------------------------
# Audit 2: Rust Server Modules (server/src/*.rs)
# ---------------------------------------------------------------------------


def _parse_rust_declarations(text: str) -> Dict[str, bool]:
    """Return {module_name: is_cfg_test} for `mod foo;` declarations."""
    clean = strip_rust_comments(text)
    decls: Dict[str, bool] = {}
    for m in _RUST_MOD_DECL_RE.finditer(clean):
        attrs = m.group("attrs") or ""
        name = m.group("name")
        is_cfg_test = bool(re.search(r"#\[cfg\s*\(\s*test\s*\)\]", attrs))
        # If declared anywhere without cfg(test), treat as non-test.
        if name in decls:
            decls[name] = decls[name] and is_cfg_test
        else:
            decls[name] = is_cfg_test
    return decls


def _extract_reexport_symbols(items_raw: str) -> Set[str]:
    stripped = items_raw.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        stripped = stripped[1:-1]
    syms: Set[str] = set()
    for raw_piece in stripped.split(","):
        piece = raw_piece.strip()
        if not piece or piece == "*":
            continue
        sym = (
            piece.split(" as ", 1)[1].strip()
            if " as " in piece
            else piece.split("::")[-1].strip()
        )
        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", sym) and sym != "self":
            syms.add(sym)
    return syms


def _parse_rust_reexports(lib_text: str) -> Dict[str, Set[str]]:
    """Return {module_name: {reexported_symbols}} from `pub use mod::{...};` in lib.rs."""
    clean = strip_rust_comments(strip_rust_test_block(lib_text))
    reexports: Dict[str, Set[str]] = {}
    for m in _RUST_PUB_USE_RE.finditer(clean):
        syms = _extract_reexport_symbols(m.group("items"))
        if syms:
            reexports.setdefault(m.group("mod"), set()).update(syms)
    return reexports


@dataclass
class _RustAuditContext:
    lib_decls: Dict[str, bool]
    main_decls: Dict[str, bool]
    lib_reexports: Dict[str, Set[str]]
    entrypoint_tokens: Dict[str, Set[str]]


def _load_rust_entrypoint_tokens(server_src: Path) -> Dict[str, Set[str]]:
    entrypoint_tokens: Dict[str, Set[str]] = {}
    for ep_name in RUST_ENTRYPOINT_FILES:
        ep_path = server_src / ep_name
        if not ep_path.is_file():
            continue
        prod = strip_rust_comments(strip_rust_test_block(_read_text(ep_path)))
        # Remove `mod foo;` declarations so declaring a module in main.rs does not count as using it.
        prod_no_mod = _RUST_MOD_STRIP_RE.sub(" ", prod)
        entrypoint_tokens[ep_name] = set(_IDENT_RE.findall(prod_no_mod))
    return entrypoint_tokens


def _find_rust_entrypoint_refs(
    rf_name: str,
    stem: str,
    reexported_syms: Set[str],
    entrypoint_tokens: Dict[str, Set[str]],
) -> Tuple[List[str], List[str]]:
    ep_refs: List[str] = []
    reexport_refs: List[str] = []
    for ep_name, toks in entrypoint_tokens.items():
        if ep_name == rf_name:
            continue
        if stem in toks:
            ep_refs.append(ep_name)
        elif reexported_syms and (reexported_syms & toks):
            reexport_refs.append(ep_name)
    return ep_refs, reexport_refs


def _rust_module_status(
    is_declared: bool, is_cfg_test: bool, referenced_live: bool
) -> Tuple[str, str]:
    if not is_declared:
        return "ORPHAN_LIMBO", "orphan"
    if is_cfg_test:
        return "WIRED_LIVE", "cfg_test_module"
    if referenced_live:
        return "WIRED_LIVE", "live_module"
    return "LIB_ONLY_LIMBO", "lib_only"


def _classify_rust_module(
    rf: Path, repo: Path, ctx: _RustAuditContext
) -> Dict[str, Any]:
    stem = rf.stem
    rel = _rel_posix(rf, repo)

    if stem in ("lib", "main"):
        return {
            "id": rel,
            "name": stem,
            "path": rel,
            "status": "WIRED_LIVE",
            "is_limbo": False,
            "role": "crate_root",
            "declared_in": [rf.name],
            "is_cfg_test": False,
            "entrypoint_refs": [],
            "reexport_refs": [],
        }

    declared_in: List[str] = []
    cfg_test_flags: List[bool] = []
    if stem in ctx.lib_decls:
        declared_in.append("lib.rs")
        cfg_test_flags.append(ctx.lib_decls[stem])
    if stem in ctx.main_decls:
        declared_in.append("main.rs")
        cfg_test_flags.append(ctx.main_decls[stem])

    is_declared = bool(declared_in)
    is_cfg_test = is_declared and all(cfg_test_flags)
    reexported_syms = ctx.lib_reexports.get(stem, set())
    ep_refs, reexport_refs = _find_rust_entrypoint_refs(
        rf.name, stem, reexported_syms, ctx.entrypoint_tokens
    )
    status, role = _rust_module_status(
        is_declared, is_cfg_test, bool(ep_refs or reexport_refs)
    )

    return {
        "id": rel,
        "name": stem,
        "path": rel,
        "status": status,
        "is_limbo": status != "WIRED_LIVE",
        "role": role,
        "declared_in": declared_in,
        "is_cfg_test": is_cfg_test,
        "entrypoint_refs": ep_refs,
        "reexport_refs": reexport_refs,
    }


def audit_rust_modules(repo: Path) -> List[Dict[str, Any]]:
    server_src = repo / "server" / "src"
    if not server_src.is_dir():
        return []

    rs_files = sorted(server_src.glob("*.rs"))
    if not rs_files:
        return []

    lib_path = server_src / "lib.rs"
    main_path = server_src / "main.rs"
    lib_text = _read_text(lib_path) if lib_path.is_file() else ""
    main_text = _read_text(main_path) if main_path.is_file() else ""

    ctx = _RustAuditContext(
        lib_decls=_parse_rust_declarations(lib_text),
        main_decls=_parse_rust_declarations(main_text),
        lib_reexports=_parse_rust_reexports(lib_text),
        entrypoint_tokens=_load_rust_entrypoint_tokens(server_src),
    )
    return [_classify_rust_module(rf, repo, ctx) for rf in rs_files]


# ---------------------------------------------------------------------------
# Audit 3: C++ Runner Driver Headers (tools/banz_*_*.hpp)
# ---------------------------------------------------------------------------


def _extract_includes(path: Path, cpp_cache: Optional[Dict[Path, str]] = None) -> List[str]:
    clean = _get_clean_cpp(path, cpp_cache)
    return _INCLUDE_RE.findall(clean)


def _resolve_include(inc: str, current_file: Path, tools_dir: Path, repo: Path) -> Optional[Path]:
    candidates = [
        current_file.parent / inc,
        tools_dir / inc,
        tools_dir / os.path.basename(inc),
        repo / "engine" / "include" / inc,
    ]
    for cand in candidates:
        if cand.is_file():
            try:
                return cand.resolve()
            except OSError:
                return cand
    return None


@dataclass
class _IncludeGraphContext:
    repo: Path
    tools_dir: Path
    cpp_cache: Optional[Dict[Path, str]]
    include_cache: Dict[Path, List[str]] = field(default_factory=dict)

    def get_includes(self, path: Path) -> List[str]:
        rp = path.resolve()
        if rp not in self.include_cache:
            self.include_cache[rp] = _extract_includes(rp, self.cpp_cache)
        return self.include_cache[rp]


def _bfs_runner_includes(root_path: Path, ctx: _IncludeGraphContext) -> Dict[Path, int]:
    root_res = root_path.resolve()
    queue: List[Tuple[Path, int]] = [(root_res, 0)]
    seen: Dict[Path, int] = {root_res: 0}

    while queue:
        cur, depth = queue.pop(0)
        next_depth = depth + 1
        for inc in ctx.get_includes(cur):
            resolved = _resolve_include(inc, cur, ctx.tools_dir, ctx.repo)
            if resolved is None:
                continue
            if resolved not in seen or next_depth < seen[resolved]:
                seen[resolved] = next_depth
                queue.append((resolved, next_depth))
    return seen


def _collect_runner_reachability(
    ctx: _IncludeGraphContext,
) -> Tuple[Dict[Path, Set[str]], Dict[Path, int]]:
    reachable_from: Dict[Path, Set[str]] = {}
    min_depth: Dict[Path, int] = {}

    for root_name in LIVE_RUNNER_ROOTS:
        root_path = ctx.tools_dir / root_name
        if not root_path.is_file():
            continue
        for hdr_path, depth in _bfs_runner_includes(root_path, ctx).items():
            reachable_from.setdefault(hdr_path, set()).add(root_name)
            if hdr_path not in min_depth or depth < min_depth[hdr_path]:
                min_depth[hdr_path] = depth

    return reachable_from, min_depth


def _collect_unwired_header_refs(
    repo: Path,
    unwired_names: Set[str],
    cpp_cache: Optional[Dict[Path, str]],
) -> Dict[str, List[str]]:
    aux_refs: Dict[str, List[str]] = {name: [] for name in unwired_names}
    if not unwired_names:
        return aux_refs

    for p in _iter_repo_files(repo, ("tools", "engine", "tests"), CPP_EXTENSIONS):
        if p.name in unwired_names:
            continue
        incs = {os.path.basename(i) for i in _extract_includes(p, cpp_cache)}
        hits = incs & unwired_names
        if hits:
            rel_ref = _rel_posix(p, repo)
            for h_name in hits:
                aux_refs[h_name].append(rel_ref)
    return aux_refs


def audit_cpp_driver_headers(
    repo: Path, cpp_cache: Optional[Dict[Path, str]] = None
) -> List[Dict[str, Any]]:
    tools_dir = repo / "tools"
    if not tools_dir.is_dir():
        return []

    target_headers = sorted(tools_dir.glob("banz_*_*.hpp"))
    if not target_headers:
        return []

    ctx = _IncludeGraphContext(repo=repo, tools_dir=tools_dir, cpp_cache=cpp_cache)
    reachable_from, min_depth = _collect_runner_reachability(ctx)
    unwired_names = {
        h.name for h in target_headers if h.resolve() not in reachable_from
    }
    aux_refs = _collect_unwired_header_refs(repo, unwired_names, cpp_cache)

    results: List[Dict[str, Any]] = []
    for h in target_headers:
        rel = _rel_posix(h, repo)
        h_res = h.resolve()
        runners = sorted(reachable_from.get(h_res, set()))
        wired = bool(runners)
        results.append(
            {
                "id": rel,
                "name": h.name,
                "path": rel,
                "status": "WIRED_LIVE" if wired else "ORPHAN_LIMBO",
                "is_limbo": not wired,
                "include_depth": min_depth.get(h_res),
                "live_runners": runners,
                "auxiliary_refs": sorted(aux_refs.get(h.name, ())),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Audit 4: Opt-In BANZ_* Env Levers
# ---------------------------------------------------------------------------


def _parse_deploy_env_file(
    env_file: Path,
    rel_env: str,
    deploy_live: Dict[str, Dict[str, Any]],
) -> None:
    for line in _read_text(env_file).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _DEPLOY_ENV_ASSIGN_RE.match(stripped)
        if not m:
            continue
        var, val = m.group(1), m.group(2).strip()
        info = deploy_live.setdefault(var, {"files": [], "values": []})
        if rel_env not in info["files"]:
            info["files"].append(rel_env)
        info["values"].append(val)


def _collect_deploy_env_vars(repo: Path) -> Dict[str, Dict[str, Any]]:
    deploy_live: Dict[str, Dict[str, Any]] = {}
    deploy_dir = repo / "deploy"
    if not deploy_dir.is_dir():
        return deploy_live
    for env_file in sorted(deploy_dir.glob("*/best_config.env")):
        _parse_deploy_env_file(env_file, _rel_posix(env_file, repo), deploy_live)
    return deploy_live


@dataclass
class _EnvScanAccumulator:
    lever_files: Dict[str, Set[str]] = field(default_factory=dict)
    via_getenv: Set[str] = field(default_factory=set)
    via_helper: Set[str] = field(default_factory=set)

    def record_file(self, clean: str, rel: str, getenv_only: bool) -> None:
        for var in _GETENV_BANZ_RE.findall(clean):
            self.lever_files.setdefault(var, set()).add(rel)
            self.via_getenv.add(var)
        if not getenv_only:
            for var in _HELPER_BANZ_RE.findall(clean):
                self.lever_files.setdefault(var, set()).add(rel)
                self.via_helper.add(var)


def _scan_cpp_env_levers(
    repo: Path,
    getenv_only: bool,
    cpp_cache: Optional[Dict[Path, str]],
) -> _EnvScanAccumulator:
    acc = _EnvScanAccumulator()
    for p in _iter_repo_files(repo, ("tools", "engine"), CPP_ENV_EXTENSIONS):
        clean = _get_clean_cpp(p, cpp_cache)
        if "BANZ_" in clean:
            acc.record_file(clean, _rel_posix(p, repo), getenv_only)
    return acc


def _build_env_lever_record(
    var: str,
    deploy_live: Dict[str, Dict[str, Any]],
    forge_vars: Set[str],
    acc: _EnvScanAccumulator,
) -> Dict[str, Any]:
    in_deploy = var in deploy_live
    in_forge = var in forge_vars
    if in_deploy:
        status = "LIVE_ON"
    elif in_forge:
        status = "FORGE_TRACKED_OPT_IN"
    else:
        status = "UNTRACKED_LIMBO"

    files = sorted(acc.lever_files[var])
    return {
        "id": f"env:{var}",
        "name": var,
        "path": files[0] if files else None,
        "status": status,
        "is_limbo": status == "UNTRACKED_LIMBO",
        "via_getenv": var in acc.via_getenv,
        "via_helper": var in acc.via_helper,
        "deploy_files": deploy_live[var]["files"] if in_deploy else [],
        "in_forge": in_forge,
        "source_files_count": len(files),
        "source_files_sample": files[:5],
    }


def audit_env_levers(
    repo: Path,
    getenv_only: bool = False,
    cpp_cache: Optional[Dict[Path, str]] = None,
) -> List[Dict[str, Any]]:
    deploy_live = _collect_deploy_env_vars(repo)
    forge_path = repo / "tools" / "banz_forge.py"
    forge_vars = extract_python_banz_tokens(_read_text(forge_path)) if forge_path.is_file() else set()
    acc = _scan_cpp_env_levers(repo, getenv_only, cpp_cache)
    return [
        _build_env_lever_record(var, deploy_live, forge_vars, acc)
        for var in sorted(acc.lever_files)
    ]


# ---------------------------------------------------------------------------
# Full audit runner + Quarantine application
# ---------------------------------------------------------------------------


@dataclass
class _QuarantineTracker:
    state: QuarantineState
    active: List[Dict[str, Any]] = field(default_factory=list)
    stale: List[Dict[str, Any]] = field(default_factory=list)

    def apply_item(self, cat_name: str, item: Dict[str, Any]) -> Tuple[int, int, int]:
        alt_keys: Tuple[str, ...] = (item["name"],) if cat_name == "env_levers" else ()
        q_entry = self.state.lookup(item["id"], alt_keys=alt_keys)
        item["quarantined"] = False
        item["quarantine_reason"] = None
        item["quarantine_expires"] = None

        if not item["is_limbo"]:
            if q_entry is not None:
                self.stale.append(
                    {
                        "path": q_entry.path,
                        "item_id": item["id"],
                        "category": cat_name,
                        "status": item["status"],
                        "reason": "Item is no longer in limbo; quarantine entry can be removed.",
                    }
                )
            return 0, 0, 0

        if q_entry is None:
            return 1, 0, 1

        item["quarantined"] = True
        item["quarantine_reason"] = q_entry.reason
        item["quarantine_expires"] = q_entry.expires
        self.active.append(
            {
                "path": q_entry.path,
                "item_id": item["id"],
                "category": cat_name,
                "reason": q_entry.reason,
                "expires": q_entry.expires,
            }
        )
        return 1, 1, 0

    def collect_unmatched_stale(self) -> None:
        # Any non-expired quarantine entry that never matched any scanned item is stale.
        for entry in self.state.entries.values():
            if not entry.expired and not entry.matched:
                self.stale.append(
                    {
                        "path": entry.path,
                        "item_id": None,
                        "category": None,
                        "status": "NOT_FOUND",
                        "reason": "Quarantine path does not match any current repository item.",
                    }
                )


def _build_category_summary(
    cat_name: str,
    items: List[Dict[str, Any]],
    status_counts: Dict[str, int],
    limbo_counts: Tuple[int, int, int],
) -> Dict[str, int]:
    cat_limbo, cat_quarantined, cat_unexempted = limbo_counts
    base = {
        "total": len(items),
        "limbo_total": cat_limbo,
        "quarantined": cat_quarantined,
        "unexempted_limbo": cat_unexempted,
    }
    if cat_name == "tpc_kernels":
        return {
            "total": base["total"],
            "wired_live": status_counts.get("WIRED_LIVE", 0),
            "registered_only": status_counts.get("REGISTERED_ONLY", 0),
            "orphan_limbo": status_counts.get("ORPHAN_LIMBO", 0),
            "in_cmake": sum(1 for i in items if i["in_cmake"]),
            "in_forge": sum(1 for i in items if i["in_forge"]),
            "limbo_total": cat_limbo,
            "quarantined": cat_quarantined,
            "unexempted_limbo": cat_unexempted,
        }
    if cat_name == "rust_modules":
        return {
            "total": base["total"],
            "wired_live": status_counts.get("WIRED_LIVE", 0),
            "lib_only_limbo": status_counts.get("LIB_ONLY_LIMBO", 0),
            "orphan_limbo": status_counts.get("ORPHAN_LIMBO", 0),
            "limbo_total": cat_limbo,
            "quarantined": cat_quarantined,
            "unexempted_limbo": cat_unexempted,
        }
    if cat_name == "cpp_driver_headers":
        return {
            "total": base["total"],
            "wired_live": status_counts.get("WIRED_LIVE", 0),
            "orphan_limbo": status_counts.get("ORPHAN_LIMBO", 0),
            "limbo_total": cat_limbo,
            "quarantined": cat_quarantined,
            "unexempted_limbo": cat_unexempted,
        }
    return {
        "total": base["total"],
        "live_on": status_counts.get("LIVE_ON", 0),
        "forge_tracked_opt_in": status_counts.get("FORGE_TRACKED_OPT_IN", 0),
        "untracked_limbo": status_counts.get("UNTRACKED_LIMBO", 0),
        "limbo_total": cat_limbo,
        "quarantined": cat_quarantined,
        "unexempted_limbo": cat_unexempted,
    }


def _summarize_category(
    cat_name: str,
    items: List[Dict[str, Any]],
    tracker: _QuarantineTracker,
) -> Tuple[Dict[str, int], Tuple[int, int, int]]:
    status_counts: Dict[str, int] = {}
    cat_limbo = 0
    cat_quarantined = 0
    cat_unexempted = 0

    for item in items:
        st = item["status"]
        status_counts[st] = status_counts.get(st, 0) + 1
        d_limbo, d_quarantined, d_unexempted = tracker.apply_item(cat_name, item)
        cat_limbo += d_limbo
        cat_quarantined += d_quarantined
        cat_unexempted += d_unexempted

    limbo_counts = (cat_limbo, cat_quarantined, cat_unexempted)
    return _build_category_summary(cat_name, items, status_counts, limbo_counts), limbo_counts


def run_audit(
    repo: Path,
    quarantine_path: Optional[Path] = None,
    use_quarantine: bool = True,
    today: Optional[dt.date] = None,
    getenv_only: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    repo = repo.resolve()
    today_date = today or dt.date.today()

    if use_quarantine:
        q_path = quarantine_path if quarantine_path is not None else (repo / "tools" / "limbo_quarantine.json")
        q_state = load_quarantine(q_path, repo, today_date)
    else:
        q_state = QuarantineState()

    cpp_cache: Dict[Path, str] = {}
    categories = {
        "tpc_kernels": audit_tpc_kernels(repo, cpp_cache=cpp_cache),
        "rust_modules": audit_rust_modules(repo),
        "cpp_driver_headers": audit_cpp_driver_headers(repo, cpp_cache=cpp_cache),
        "env_levers": audit_env_levers(repo, getenv_only=getenv_only, cpp_cache=cpp_cache),
    }

    tracker = _QuarantineTracker(state=q_state)
    summary: Dict[str, Dict[str, int]] = {}
    total_limbo = 0
    total_quarantined = 0
    total_unexempted = 0

    for cat_name, items in categories.items():
        cat_summary, (cat_limbo, cat_quarantined, cat_unexempted) = _summarize_category(
            cat_name, items, tracker
        )
        summary[cat_name] = cat_summary
        total_limbo += cat_limbo
        total_quarantined += cat_quarantined
        total_unexempted += cat_unexempted

    tracker.collect_unmatched_stale()
    summary["totals"] = {
        "limbo_total": total_limbo,
        "quarantined": total_quarantined,
        "unexempted_limbo": total_unexempted,
        "expired_quarantine": len(q_state.expired_entries),
        "quarantine_errors": len(q_state.errors),
    }

    passed_strict = (
        total_unexempted == 0
        and len(q_state.expired_entries) == 0
        and len(q_state.errors) == 0
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "schema_version": SCHEMA_VERSION,
        "repo": repo.as_posix(),
        "today": today_date.isoformat(),
        "quarantine_file": q_state.file_path,
        "elapsed_ms": elapsed_ms,
        "passed_strict": passed_strict,
        "summary": summary,
        "quarantine": {
            "loaded": q_state.loaded,
            "entries_total": len(q_state.entries),
            "active": tracker.active,
            "expired": q_state.expired_entries,
            "stale": tracker.stale,
            "errors": q_state.errors,
        },
        "categories": categories,
    }


# ---------------------------------------------------------------------------
# CLI formatting
# ---------------------------------------------------------------------------


_LIMBO_SECTION_TITLES: Tuple[Tuple[str, str], ...] = (
    ("tpc_kernels", "Unexempted TPC Kernel Limbo"),
    ("rust_modules", "Unexempted Rust Module Limbo"),
    ("cpp_driver_headers", "Unexempted C++ Driver Header Limbo"),
    ("env_levers", "Unexempted BANZ_* Env Lever Limbo"),
)


def _format_summary_lines(report: Dict[str, Any]) -> List[str]:
    s = report["summary"]
    tot = s["totals"]
    verdict = "PASS" if report["passed_strict"] else "FAIL (strict)"
    tk = s["tpc_kernels"]
    rm = s["rust_modules"]
    ch = s["cpp_driver_headers"]
    el = s["env_levers"]
    return [
        f"banz_limbo_gate | {verdict} | repo={report['repo']} | "
        f"date={report['today']} | {report['elapsed_ms']:.1f} ms",
        "-" * 78,
        f"1. TPC Kernels        : total={tk['total']:3d}  "
        f"WIRED_LIVE={tk['wired_live']:3d}  REGISTERED_ONLY={tk['registered_only']:3d}  "
        f"ORPHAN_LIMBO={tk['orphan_limbo']:3d}  unexempted={tk['unexempted_limbo']:3d}",
        f"2. Rust Server Mods   : total={rm['total']:3d}  "
        f"WIRED_LIVE={rm['wired_live']:3d}  LIB_ONLY_LIMBO={rm['lib_only_limbo']:3d}  "
        f"ORPHAN_LIMBO={rm['orphan_limbo']:3d}  unexempted={rm['unexempted_limbo']:3d}",
        f"3. C++ Driver Headers : total={ch['total']:3d}  "
        f"WIRED_LIVE={ch['wired_live']:3d}  ORPHAN_LIMBO={ch['orphan_limbo']:3d}  "
        f"unexempted={ch['unexempted_limbo']:3d}",
        f"4. BANZ_* Env Levers  : total={el['total']:3d}  "
        f"LIVE_ON={el['live_on']:3d}  FORGE_OPT_IN={el['forge_tracked_opt_in']:3d}  "
        f"UNTRACKED_LIMBO={el['untracked_limbo']:3d}  unexempted={el['unexempted_limbo']:3d}",
        "-" * 78,
        f"Totals                : limbo={tot['limbo_total']}  "
        f"quarantined={tot['quarantined']}  unexempted={tot['unexempted_limbo']}  "
        f"expired_quarantine={tot['expired_quarantine']}  quarantine_errors={tot['quarantine_errors']}",
    ]


def _format_quarantine_issues(q: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    if q["errors"]:
        lines.extend(["", "Quarantine errors:"])
        lines.extend(f"  [ERROR] {err}" for err in q["errors"])
    if q["expired"]:
        lines.extend(["", "Expired quarantine entries:"])
        lines.extend(
            f"  [EXPIRED] {exp['path']} (expired {exp['expires']}, "
            f"{exp['days_overdue']}d overdue): {exp['reason']}"
            for exp in q["expired"]
        )
    return lines


def _format_limbo_item_extra(cat_key: str, item: Dict[str, Any]) -> str:
    if cat_key == "tpc_kernels":
        return f" [missing: {', '.join(item['missing'])}]"
    if cat_key == "cpp_driver_headers" and item["auxiliary_refs"]:
        return f" [aux refs: {', '.join(item['auxiliary_refs'][:3])}]"
    if cat_key == "env_levers" and item["source_files_sample"]:
        return f" [in: {', '.join(item['source_files_sample'][:2])}]"
    return ""


def _format_unexempted_section(
    cat_key: str,
    title: str,
    items: List[Dict[str, Any]],
    verbose: bool,
    max_items: int,
) -> List[str]:
    unexempted = [i for i in items if i["is_limbo"] and not i["quarantined"]]
    if not unexempted:
        return []
    lines = ["", f"{title} ({len(unexempted)}):"]
    shown = unexempted if verbose else unexempted[:max_items]
    for item in shown:
        extra = _format_limbo_item_extra(cat_key, item)
        lines.append(f"  [{item['status']}] {item['id']}{extra}")
    if not verbose and len(unexempted) > max_items:
        lines.append(
            f"  ... and {len(unexempted) - max_items} more (pass --verbose or --json to list all)"
        )
    return lines


def format_cli_report(report: Dict[str, Any], verbose: bool = False, max_items: int = 20) -> str:
    lines = _format_summary_lines(report)
    lines.extend(_format_quarantine_issues(report["quarantine"]))
    for cat_key, title in _LIMBO_SECTION_TITLES:
        lines.extend(
            _format_unexempted_section(
                cat_key, title, report["categories"][cat_key], verbose, max_items
            )
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    default_repo = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Anti-Limbo and Wiring Audit Gate for banz-f1."
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=default_repo,
        help="Path to the banz-f1 repository root.",
    )
    parser.add_argument(
        "--quarantine",
        type=Path,
        default=None,
        help="Path to optional quarantine JSON (default: <repo>/tools/limbo_quarantine.json).",
    )
    parser.add_argument(
        "--no-quarantine",
        action="store_true",
        help="Ignore tools/limbo_quarantine.json even if present.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print full JSON report to stdout instead of CLI summary.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Write full JSON report to the specified file path.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if any un-quarantined limbo item or expired/invalid quarantine entry exists.",
    )
    parser.add_argument(
        "--today",
        type=str,
        default=None,
        help="Override current date (YYYY-MM-DD) for deterministic quarantine expiry evaluation.",
    )
    parser.add_argument(
        "--getenv-only",
        action="store_true",
        help="Scan only direct std::getenv/getenv(\"BANZ_...\") calls (skip wrapper helpers).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show all unexempted limbo items without truncation in CLI output.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    today_date: Optional[dt.date] = None
    if args.today is not None:
        today_date = parse_iso_date(args.today)
        if today_date is None:
            parser.error(f"--today must be YYYY-MM-DD, got {args.today!r}")

    report = run_audit(
        repo=args.repo,
        quarantine_path=args.quarantine,
        use_quarantine=not args.no_quarantine,
        today=today_date,
        getenv_only=args.getenv_only,
    )

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(format_cli_report(report, verbose=args.verbose))

    if args.strict and not report["passed_strict"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
