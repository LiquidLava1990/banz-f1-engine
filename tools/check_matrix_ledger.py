#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Pass-6 Gates B, C, D: Matrix coverage ledger, regression diff & roofline audit.

Reads one or more `bench_results/pass*_matrix_ledger.jsonl` files, checks the
canonical decode + prefill grid (incl. odd prompt lengths), computes exact %
and ms deltas against a previous ledger (`--diff`), emits the best verified
auto-profile lookup table (`--emit-lookup`, compatible with banz_autotune.py),
ranks `< 40%`-of-roof sub-ops by `ms_wasted`, and enforces `--strict` gating
against U/B cells, > 1.5% un-gated regressions, and any non-zero ECC.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

DECODE_USERS: tuple[int, ...] = (1, 2, 4, 6, 8, 9, 12, 16, 24, 32)
DECODE_CTXS: tuple[str, ...] = (
    "short",
    "4K",
    "16K",
    "32K",
    "64K",
    "128K",
    "256K",
    "512K",
    "1M",
)
ODD_PREFILL_LENS: tuple[int, ...] = (68, 77, 93, 111, 517, 1029)
STD_PREFILL_LENS: tuple[int, ...] = (
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
    65536,
    131072,
    262144,
)
ALL_PREFILL_LENS: tuple[int, ...] = STD_PREFILL_LENS + ODD_PREFILL_LENS
PREFILL_CHUNKS: tuple[int, ...] = (1024, 2048, 4096)
PREFILL_CACHE_MODES: tuple[str, ...] = ("cold", "warm")
PREFILL_USERS: tuple[int, ...] = (1, 2, 3, 4, 5, 6, 7, 8)

VALID_STATUSES = frozenset({"M", "P", "U", "B", "H"})
VALID_KINDS = frozenset({"decode", "prefill", "http"})
KIND_ALIASES: dict[str, str] = {
    "long_ctx": "decode",
    "longctx": "decode",
    "http_sse": "http",
}
AUXILIARY_KINDS = frozenset({"needle", "prefix_cache", "quality"})
DRAFT_MODE_ALIASES: dict[str, str] = {
    "": "off",
    "none": "off",
    "k0": "off",
    "off": "off",
}
MAX_LOOKUP_DRAFT_K = 16
MIN_LOOKUP_CHUNK = 256
MAX_LOOKUP_CHUNK = 8192
DEFAULT_LOOKUP_CHUNK = 2048

# Midpoint boundaries matching server/src/concurrency_turbo.rs::ctx_tokens_to_bucket().
CTX_INT_MAP: tuple[tuple[int, str], ...] = (
    (2048, "short"),
    (8192, "4K"),
    (24576, "16K"),
    (49152, "32K"),
    (98304, "64K"),
    (196608, "128K"),
    (393216, "256K"),
    (786432, "512K"),
)


@dataclass(frozen=True)
class SubOpEntry:
    model: str
    topology: str
    cell_label: str
    name: str
    measured_ms: float
    floor_ms: float
    pct_roof: float
    ms_wasted: float
    metric: str = ""
    note: str = ""


@dataclass(frozen=True)
class LedgerRow:
    model: str
    topology: str
    cards: int
    kind: str
    users: int
    ctx: str
    prefill_len: int | None
    chunk: int | None
    cache_mode: str
    odd: bool
    draft_mode: str
    k: int
    tok_s_total: float | None
    tok_s_per_user: float | None
    ttft_ms: float | None
    step_ms: float | None
    hbm_free_gib: float | None
    pct_roof: float | None
    status: str
    ecc_uncorr: int
    ecc_corr: int
    regression_gated: bool
    levers: dict[str, object]
    sub_ops: list[dict[str, object]]
    source: str
    line: int
    accept_len: float | None = None
    exact: bool = True
    raw_kind: str = ""

    def diff_key(self) -> tuple[object, ...]:
        return (
            self.model,
            self.topology,
            self.cards,
            self.kind,
            self.users,
            self.ctx,
            self.prefill_len,
            self.chunk,
            self.cache_mode,
            self.draft_mode,
            self.k,
        )

    def cell_label(self) -> str:
        if self.kind == "prefill":
            return (
                f"{self.model}/{self.topology} C={self.users} T={self.prefill_len} "
                f"ch={self.chunk} {self.cache_mode}"
            )
        return (
            f"{self.model}/{self.topology} {self.kind} C={self.users} ctx={self.ctx} "
            f"{self.draft_mode}:K={self.k}"
        )


def normalize_model_name(raw: object) -> str:
    s = str(raw or "").strip().lower().replace("-", "_")
    if s in ("glm_5.3_flash", "glm5.3_flash", "glm53"):
        return "glm53_flash"
    if s in ("qwen4_35b_a3b", "qwen4"):
        return "qwen4_35b_a3b"
    return s


def normalize_ctx(raw: object) -> str:
    if raw is None:
        return "short"
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        n = int(raw)
        for limit, tag in CTX_INT_MAP:
            if n <= limit:
                return tag
        return "1M"
    s = str(raw).strip()
    if not s:
        return "short"
    low = s.lower()
    if low == "short":
        return "short"
    if low.isdigit():
        return normalize_ctx(int(low))
    if low.endswith("k") and low[:-1].isdigit():
        return f"{int(low[:-1])}K"
    if low.endswith("m") and low[:-1].isdigit():
        return f"{int(low[:-1])}M"
    return s


def _infer_cards(raw_cards: object, topology: str) -> int:
    if isinstance(raw_cards, list):
        return len(raw_cards)
    if isinstance(raw_cards, int) and not isinstance(raw_cards, bool) and raw_cards > 0:
        return raw_cards
    if isinstance(raw_cards, str) and raw_cards.strip():
        s = raw_cards.strip()
        if s.isdigit():
            return int(s)
        if "," in s:
            return len([p for p in s.split(",") if p.strip()])
    top = topology.upper()
    if "2XTP2" in top or "DP4" in top or "TP4" in top:
        return 4
    if "TP8" in top or "DP8" in top or "2XTP4" in top:
        return 8
    if "TP2" in top or "DP2" in top:
        return 2
    return 1


def _opt_float(raw: object) -> float | None:
    if raw is None or raw == "":
        return None
    v = float(raw)
    if not math.isfinite(v):
        return None
    return v


def _opt_int(raw: object) -> int | None:
    if raw is None or raw == "":
        return None
    return int(raw)


def normalize_ledger_row(raw: dict[str, object], source: str, line: int) -> LedgerRow:
    """Normalize a flexible matrix ledger JSON object into a canonical LedgerRow."""
    model = normalize_model_name(raw.get("model"))
    if not model:
        raise ValueError(f"{source}:{line}: missing required 'model' field")
    topology = str(raw.get("topology") or "TP4").strip()
    cards = _infer_cards(raw.get("cards"), topology)

    raw_kind = str(raw.get("kind") or "decode").strip().lower()
    kind = KIND_ALIASES.get(raw_kind, raw_kind)
    if kind not in VALID_KINDS:
        raise ValueError(
            f"{source}:{line}: invalid kind {raw_kind!r}; expected {sorted(VALID_KINDS)} "
            f"(aliases: {sorted(KIND_ALIASES)}, auxiliary: {sorted(AUXILIARY_KINDS)})"
        )

    raw_users = None
    for uk in ("users", "batch", "c", "B", "concurrency"):
        if uk in raw and raw[uk] is not None:
            raw_users = raw[uk]
            break
    users = int(raw_users) if raw_users is not None else 1

    raw_ctx = raw.get("ctx", raw.get("context_len", raw.get("ctx_len")))
    ctx = normalize_ctx(raw_ctx)

    raw_pfl = None
    for pk in ("prefill_len", "prompt_len", "t_len", "T"):
        if pk in raw and raw[pk] is not None:
            raw_pfl = raw[pk]
            break
    prefill_len = _opt_int(raw_pfl)

    raw_chunk = raw.get("chunk", raw.get("prefill_chunk", raw.get("chunk_size")))
    chunk = _opt_int(raw_chunk)
    if chunk is not None and chunk <= 0:
        chunk = None

    if "cache_mode" in raw and raw["cache_mode"] is not None:
        cache_mode = str(raw["cache_mode"]).strip().lower()
    elif "warm" in raw and raw["warm"] is not None:
        cache_mode = "warm" if bool(raw["warm"]) else "cold"
    else:
        cache_mode = "cold"
    if cache_mode not in ("cold", "warm"):
        raise ValueError(f"{source}:{line}: invalid cache_mode {cache_mode!r}")

    if "odd" in raw and raw["odd"] is not None:
        odd = bool(raw["odd"])
    elif prefill_len is not None:
        odd = (prefill_len in ODD_PREFILL_LENS) or (prefill_len % 16 != 0)
    else:
        odd = False

    raw_draft_mode = str(raw.get("draft_mode") or "off").strip().lower()
    draft_mode = DRAFT_MODE_ALIASES.get(raw_draft_mode, raw_draft_mode)
    if draft_mode == "off":
        k = 0
    elif raw.get("k") is not None and raw.get("k") != "":
        k = max(0, min(MAX_LOOKUP_DRAFT_K, int(raw["k"])))
    elif raw.get("draft_b") is not None and raw.get("draft_b") != "":
        db = int(raw["draft_b"])
        k = 0 if db <= 1 else min(MAX_LOOKUP_DRAFT_K, db - 1)
    else:
        k = 0

    tok_s_total = _opt_float(raw.get("tok_s_total", raw.get("agg_tok_s")))
    tok_s_per_user = _opt_float(raw.get("tok_s_per_user"))
    if tok_s_per_user is None and tok_s_total is not None and users > 0:
        tok_s_per_user = tok_s_total / float(users)
    if tok_s_total is None and tok_s_per_user is not None and users > 0:
        tok_s_total = tok_s_per_user * float(users)

    raw_status = raw.get("status")
    if raw_status is None or str(raw_status).strip() == "":
        status = "M" if (tok_s_total is not None and tok_s_total > 0.0) else "U"
    else:
        status = str(raw_status).strip().upper()
    if status not in VALID_STATUSES:
        raise ValueError(
            f"{source}:{line}: invalid status {status!r}; expected one of M, P, U, B, H"
        )

    ecc_uncorr = int(raw.get("ecc_uncorr") or 0)
    ecc_corr = int(raw.get("ecc_corr") or 0)
    regression_gated = bool(raw.get("regression_gated", raw.get("waived", False)))
    levers = raw.get("levers") if isinstance(raw.get("levers"), dict) else {}
    sub_ops = raw.get("sub_ops") if isinstance(raw.get("sub_ops"), list) else []
    phases_ms = raw.get("phases_ms") if isinstance(raw.get("phases_ms"), dict) else {}

    ttft_ms = _opt_float(raw.get("ttft_ms"))
    if ttft_ms is None and "ttft_ms" in phases_ms:
        ttft_ms = _opt_float(phases_ms.get("ttft_ms"))
    if ttft_ms is None and kind == "prefill":
        wm = _opt_float(raw.get("wall_ms"))
        if wm is not None and wm > 0.0:
            ttft_ms = wm

    hbm_free_gib = _opt_float(raw.get("hbm_free_gib", raw.get("free_hbm_gib")))

    pct_roof = _opt_float(raw.get("pct_roof"))
    if pct_roof is None:
        pct_hbm = _opt_float(raw.get("pct_hbm_roof"))
        pct_mme = _opt_float(raw.get("pct_mme_roof"))
        if kind == "decode" and pct_hbm is not None and pct_hbm > 0.0:
            pct_roof = pct_hbm
        else:
            cands = [v for v in (pct_hbm, pct_mme) if v is not None]
            if cands:
                pct_roof = max(cands)

    accept_len = _opt_float(raw.get("accept_len"))
    exact = True if raw.get("exact") is None else bool(raw.get("exact"))

    return LedgerRow(
        model=model,
        topology=topology,
        cards=cards,
        kind=kind,
        users=users,
        ctx=ctx,
        prefill_len=prefill_len,
        chunk=chunk,
        cache_mode=cache_mode,
        odd=odd,
        draft_mode=draft_mode,
        k=k,
        tok_s_total=tok_s_total,
        tok_s_per_user=tok_s_per_user,
        ttft_ms=ttft_ms,
        step_ms=_opt_float(raw.get("step_ms")),
        hbm_free_gib=hbm_free_gib,
        pct_roof=pct_roof,
        status=status,
        ecc_uncorr=ecc_uncorr,
        ecc_corr=ecc_corr,
        regression_gated=regression_gated,
        levers=dict(levers),
        sub_ops=[s for s in sub_ops if isinstance(s, dict)],
        source=source,
        line=line,
        accept_len=accept_len,
        exact=exact,
        raw_kind=raw_kind,
    )


def load_ledger_files(
    paths: list[Path],
    aux_counts: dict[str, int] | None = None,
) -> tuple[list[LedgerRow], list[str]]:
    """Load JSONL matrix ledger rows from one or more files, collecting parse errors."""
    rows: list[LedgerRow] = []
    errors: list[str] = []
    for path in paths:
        if not path.is_file():
            errors.append(f"ledger file not found: {path}")
            continue
        for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            s = raw_line.strip()
            if not s or s.startswith("#"):
                continue
            try:
                obj = json.loads(s)
                if not isinstance(obj, dict):
                    raise ValueError("JSONL line is not an object")
                raw_kind = str(obj.get("kind") or "decode").strip().lower()
                if raw_kind in AUXILIARY_KINDS:
                    if aux_counts is not None:
                        aux_counts[raw_kind] = aux_counts.get(raw_kind, 0) + 1
                    continue
                rows.append(normalize_ledger_row(obj, str(path), line_no))
            except (ValueError, json.JSONDecodeError, TypeError) as exc:
                errors.append(f"{path}:{line_no}: {exc}")
    return rows, errors


def check_grid_coverage(
    rows: list[LedgerRow],
    scope: str = "all",
    expected_pairs: list[tuple[str, str]] | None = None,
) -> dict[str, object]:
    """Audit canonical decode and prefill grid coverage across (model, topology) pairs."""
    pairs = sorted(
        set(expected_pairs)
        if expected_pairs
        else {(r.model, r.topology) for r in rows}
    )
    status_rank = {"M": 5, "H": 4, "P": 3, "B": 2, "U": 1}

    decode_best: dict[tuple[str, str, int, str], str] = {}
    prefill_best: dict[tuple[str, str, int, int, int, str], str] = {}
    for r in rows:
        if r.kind == "decode":
            dk = (r.model, r.topology, r.users, r.ctx)
            prev = decode_best.get(dk)
            if prev is None or status_rank[r.status] > status_rank[prev]:
                decode_best[dk] = r.status
        elif r.kind == "prefill" and r.prefill_len is not None and r.chunk is not None:
            pk = (r.model, r.topology, r.users, r.prefill_len, r.chunk, r.cache_mode)
            prev = prefill_best.get(pk)
            if prev is None or status_rank[r.status] > status_rank[prev]:
                prefill_best[pk] = r.status

    missing_decode: list[dict[str, object]] = []
    missing_prefill_std: list[dict[str, object]] = []
    missing_prefill_odd: list[dict[str, object]] = []
    blocked_cells: list[dict[str, object]] = []
    projected_cells: list[dict[str, object]] = []
    counts = {"M": 0, "P": 0, "U": 0, "B": 0, "H": 0}

    if scope == "recorded":
        for r in rows:
            counts[r.status] += 1
            if r.status == "B":
                blocked_cells.append({"cell": r.cell_label(), "status": "B"})
            elif r.status == "P":
                projected_cells.append({"cell": r.cell_label(), "status": "P"})
    else:
        for model, topo in pairs:
            if scope in ("all", "decode"):
                for u in DECODE_USERS:
                    for ctx in DECODE_CTXS:
                        st = decode_best.get((model, topo, u, ctx), "U")
                        counts[st] += 1
                        if st == "U":
                            missing_decode.append(
                                {"model": model, "topology": topo, "users": u, "ctx": ctx}
                            )
                        elif st == "B":
                            blocked_cells.append(
                                {"model": model, "topology": topo, "kind": "decode", "users": u, "ctx": ctx}
                            )
                        elif st == "P":
                            projected_cells.append(
                                {"model": model, "topology": topo, "kind": "decode", "users": u, "ctx": ctx}
                            )
            if scope in ("all", "prefill"):
                for u in PREFILL_USERS:
                    for plen in ALL_PREFILL_LENS:
                        is_odd = plen in ODD_PREFILL_LENS
                        for ch in PREFILL_CHUNKS:
                            for cm in PREFILL_CACHE_MODES:
                                st = prefill_best.get((model, topo, u, plen, ch, cm), "U")
                                counts[st] += 1
                                cell = {
                                    "model": model,
                                    "topology": topo,
                                    "users": u,
                                    "prefill_len": plen,
                                    "chunk": ch,
                                    "cache_mode": cm,
                                    "odd": is_odd,
                                }
                                if st == "U":
                                    if is_odd:
                                        missing_prefill_odd.append(cell)
                                    else:
                                        missing_prefill_std.append(cell)
                                elif st == "B":
                                    blocked_cells.append({"kind": "prefill", **cell})
                                elif st == "P":
                                    projected_cells.append({"kind": "prefill", **cell})

    # Always track explicit U/B statuses on recorded rows too (e.g. HTTP or custom lens).
    explicit_u = sum(1 for r in rows if r.status == "U")
    explicit_b = sum(1 for r in rows if r.status == "B")

    return {
        "scope": scope,
        "model_topology_pairs": [list(p) for p in pairs],
        "expected_decode_per_pair": len(DECODE_USERS) * len(DECODE_CTXS),
        "expected_prefill_per_pair": (
            len(ALL_PREFILL_LENS) * len(PREFILL_CHUNKS) * len(PREFILL_CACHE_MODES) * len(PREFILL_USERS)
        ),
        "status_counts": counts,
        "explicit_recorded_u": explicit_u,
        "explicit_recorded_b": explicit_b,
        "missing_decode_count": len(missing_decode),
        "missing_prefill_std_count": len(missing_prefill_std),
        "missing_prefill_odd_count": len(missing_prefill_odd),
        "blocked_count": len(blocked_cells),
        "projected_count": len(projected_cells),
        "missing_decode_sample": missing_decode[:50],
        "missing_prefill_odd_sample": missing_prefill_odd[:50],
        "missing_prefill_std_sample": missing_prefill_std[:50],
        "blocked_cells": blocked_cells[:50],
    }


def _index_measured_rows(rows: list[LedgerRow]) -> dict[tuple[object, ...], LedgerRow]:
    indexed: dict[tuple[object, ...], LedgerRow] = {}
    for r in rows:
        if r.status != "M":
            continue
        indexed[r.diff_key()] = r
    return indexed


def compute_ledger_diff(
    prev_rows: list[LedgerRow],
    cur_rows: list[LedgerRow],
    max_regression_pct: float = 1.5,
) -> dict[str, object]:
    """Compute exact % and ms deltas on every shared measured cell and flag regressions."""
    prev_idx = _index_measured_rows(prev_rows)
    cur_idx = _index_measured_rows(cur_rows)
    shared = sorted(set(prev_idx.keys()) & set(cur_idx.keys()), key=str)

    deltas: list[dict[str, object]] = []
    regressions: list[dict[str, object]] = []
    waived_regressions: list[dict[str, object]] = []

    for key in shared:
        p = prev_idx[key]
        c = cur_idx[key]
        tps_d = tps_pct = None
        if p.tok_s_total and c.tok_s_total and p.tok_s_total > 0:
            tps_d = round(c.tok_s_total - p.tok_s_total, 4)
            tps_pct = round(((c.tok_s_total / p.tok_s_total) - 1.0) * 100.0, 4)
        step_d = step_pct = None
        if p.step_ms and c.step_ms and p.step_ms > 0:
            step_d = round(c.step_ms - p.step_ms, 4)
            step_pct = round(((c.step_ms / p.step_ms) - 1.0) * 100.0, 4)
        ttft_d = ttft_pct = None
        if p.ttft_ms and c.ttft_ms and p.ttft_ms > 0:
            ttft_d = round(c.ttft_ms - p.ttft_ms, 4)
            ttft_pct = round(((c.ttft_ms / p.ttft_ms) - 1.0) * 100.0, 4)

        is_reg = False
        if tps_pct is not None and tps_pct < -max_regression_pct:
            is_reg = True
        elif tps_pct is None and step_pct is not None and step_pct > max_regression_pct:
            is_reg = True
        elif tps_pct is None and step_pct is None and ttft_pct is not None and ttft_pct > max_regression_pct:
            is_reg = True

        item: dict[str, object] = {
            "cell": c.cell_label(),
            "model": c.model,
            "topology": c.topology,
            "cards": c.cards,
            "kind": c.kind,
            "users": c.users,
            "ctx": c.ctx,
            "prefill_len": c.prefill_len,
            "chunk": c.chunk,
            "cache_mode": c.cache_mode,
            "draft_mode": c.draft_mode,
            "k": c.k,
            "prev_tok_s_total": p.tok_s_total,
            "cur_tok_s_total": c.tok_s_total,
            "tok_s_delta": tps_d,
            "tok_s_delta_pct": tps_pct,
            "prev_step_ms": p.step_ms,
            "cur_step_ms": c.step_ms,
            "step_ms_delta": step_d,
            "step_ms_delta_pct": step_pct,
            "prev_ttft_ms": p.ttft_ms,
            "cur_ttft_ms": c.ttft_ms,
            "ttft_ms_delta": ttft_d,
            "ttft_ms_delta_pct": ttft_pct,
            "regressed": is_reg,
            "regression_gated": c.regression_gated,
        }
        deltas.append(item)
        if is_reg:
            if c.regression_gated:
                waived_regressions.append(item)
            else:
                regressions.append(item)

    return {
        "max_regression_pct": max_regression_pct,
        "shared_cells": len(shared),
        "new_cells": len(set(cur_idx.keys()) - set(prev_idx.keys())),
        "dropped_cells": len(set(prev_idx.keys()) - set(cur_idx.keys())),
        "regression_count": len(regressions),
        "waived_regression_count": len(waived_regressions),
        "regressions": regressions,
        "waived_regressions": waived_regressions,
        "deltas": deltas,
    }


def build_auto_profile_lookup(rows: list[LedgerRow]) -> dict[str, object]:
    """Emit best verified (M, 0 ECC) winner per decode & prefill cell (banz_autotune compatible)."""
    decode_winners: dict[tuple[str, str, int, int, str], LedgerRow] = {}
    prefill_winners: dict[tuple[str, str, int, int, int, str], LedgerRow] = {}

    for r in rows:
        if r.status != "M" or r.ecc_uncorr > 0 or r.ecc_corr > 0:
            continue
        if r.tok_s_total is None or r.tok_s_total <= 0.0:
            continue
        if r.kind == "decode":
            key = (r.model, r.topology, r.cards, r.users, r.ctx)
            cur = decode_winners.get(key)
            if cur is None or (r.exact, r.tok_s_total) > (cur.exact, cur.tok_s_total or 0.0):
                decode_winners[key] = r
        elif r.kind == "prefill" and r.prefill_len is not None and r.prefill_len > 0:
            key_p = (r.model, r.topology, r.cards, r.users, r.prefill_len, r.cache_mode)
            cur_p = prefill_winners.get(key_p)
            if cur_p is None or (r.exact, r.tok_s_total) > (cur_p.exact, cur_p.tok_s_total or 0.0):
                prefill_winners[key_p] = r

    def _entry(r: LedgerRow) -> dict[str, object]:
        safe_levers = dict(r.levers)
        safe_levers.pop("dynamic_edma_wd_ctxt", None)
        safe_levers.setdefault("enforce_4bit_kv_policy", True)
        safe_k = 0 if r.draft_mode == "off" else max(0, min(MAX_LOOKUP_DRAFT_K, int(r.k)))
        if r.chunk is not None and r.chunk > 0:
            safe_chunk = max(MIN_LOOKUP_CHUNK, min(MAX_LOOKUP_CHUNK, int(r.chunk)))
        else:
            safe_chunk = DEFAULT_LOOKUP_CHUNK
        return {
            "model": r.model,
            "topology": r.topology,
            "cards": r.cards,
            "users": r.users,
            "ctx": r.ctx,
            "prefill_len": r.prefill_len,
            "cache_mode": r.cache_mode,
            "draft_mode": r.draft_mode,
            "k": safe_k,
            "chunk": safe_chunk,
            "levers": safe_levers,
            "tok_s_total": r.tok_s_total,
            "tok_s_per_user": r.tok_s_per_user,
            "step_ms": r.step_ms,
            "ttft_ms": r.ttft_ms,
            "hbm_free_gib": r.hbm_free_gib,
            "pct_roof": r.pct_roof,
        }

    decode_map = {
        f"{m}|{t}|{c}|C={u}|{ctx}": _entry(r)
        for (m, t, c, u, ctx), r in sorted(decode_winners.items())
    }
    prefill_map = {
        f"{m}|{t}|{c}|C={u}|T={pl}|{cm}": _entry(r)
        for (m, t, c, u, pl, cm), r in sorted(prefill_winners.items())
    }

    # Include top-level default 'levers' dict (from best decode C=1 if present) so file can also
    # be passed directly to tools/banz_autotune.py --model-json when convenient.
    top_levers: dict[str, object] = {"enforce_4bit_kv_policy": True}
    for (_m, _t, _c, u, _ctx), r in sorted(decode_winners.items()):
        if u == 1 and r.levers:
            top_levers = dict(_entry(r)["levers"])
            break

    return {
        "schema_version": 1,
        "format": "banz_auto_profile_lookup",
        "levers": top_levers,
        "decode_count": len(decode_map),
        "prefill_count": len(prefill_map),
        "decode": decode_map,
        "prefill": prefill_map,
    }


def rank_low_roof_sub_ops(
    rows: list[LedgerRow], roof_threshold_pct: float = 40.0
) -> list[SubOpEntry]:
    """Collect and rank all sub-ops below roof_threshold_pct descending by ms_wasted."""
    ranked: list[SubOpEntry] = []
    for r in rows:
        for so in r.sub_ops:
            name = str(so.get("name") or so.get("op") or "unknown")
            pct = _opt_float(so.get("pct_roof"))
            meas = _opt_float(so.get("measured_ms", so.get("ms")))
            floor = _opt_float(so.get("floor_ms"))
            wasted = _opt_float(so.get("ms_wasted"))
            if pct is None or meas is None or pct >= roof_threshold_pct:
                continue
            if floor is None:
                floor = meas * max(0.0, min(1.0, pct / 100.0))
            if wasted is None:
                wasted = max(0.0, meas - floor)
            ranked.append(
                SubOpEntry(
                    model=r.model,
                    topology=r.topology,
                    cell_label=r.cell_label(),
                    name=name,
                    measured_ms=round(meas, 4),
                    floor_ms=round(floor, 4),
                    pct_roof=round(pct, 2),
                    ms_wasted=round(wasted, 4),
                    metric=str(so.get("metric") or ""),
                    note=str(so.get("note") or ""),
                )
            )
    ranked.sort(key=lambda e: (-e.ms_wasted, e.pct_roof, e.name))
    return ranked


def analyze_ledgers(
    ledger_paths: list[Path],
    *,
    prev_paths: list[Path] | None = None,
    check_grid: str = "all",
    max_regression_pct: float = 1.5,
    roof_threshold_pct: float = 40.0,
) -> dict[str, object]:
    """Run Gates B (coverage), C (regression diff), and D (sub-op roofline) analysis."""
    aux_counts: dict[str, int] = {}
    rows, errors = load_ledger_files(ledger_paths, aux_counts=aux_counts)
    prev_errors: list[str] = []
    diff_report: dict[str, object] | None = None
    if prev_paths:
        prev_rows, prev_errors = load_ledger_files(prev_paths, aux_counts={})
        errors.extend(prev_errors)
        diff_report = compute_ledger_diff(
            prev_rows, rows, max_regression_pct=max_regression_pct
        )

    coverage = check_grid_coverage(rows, scope=check_grid)
    low_roof = rank_low_roof_sub_ops(rows, roof_threshold_pct=roof_threshold_pct)
    lookup = build_auto_profile_lookup(rows)

    ecc_uncorr_total = sum(r.ecc_uncorr for r in rows)
    ecc_corr_total = sum(r.ecc_corr for r in rows)
    ecc_rows = [
        {"cell": r.cell_label(), "ecc_uncorr": r.ecc_uncorr, "ecc_corr": r.ecc_corr}
        for r in rows
        if r.ecc_uncorr > 0 or r.ecc_corr > 0
    ]

    sc = coverage["status_counts"]
    unmeasured_or_blocked = sc["U"] + sc["B"] + (
        0 if check_grid == "recorded" else (coverage["explicit_recorded_u"] + coverage["explicit_recorded_b"])
    )
    # Avoid double-counting explicit U/B already counted inside sc when checking boolean pass.
    has_u_or_b = (
        sc["U"] > 0
        or sc["B"] > 0
        or coverage["explicit_recorded_u"] > 0
        or coverage["explicit_recorded_b"] > 0
    )
    has_reg = bool(diff_report and diff_report["regression_count"] > 0)
    has_ecc = (ecc_uncorr_total > 0) or (ecc_corr_total > 0)
    has_rows = len(rows) > 0
    strict_pass = has_rows and not errors and not has_u_or_b and not has_reg and not has_ecc

    return {
        "gate": "BCD_matrix_ledger",
        "schema_version": 1,
        "inputs": [str(p) for p in ledger_paths],
        "summary": {
            "strict_pass": strict_pass,
            "rows_loaded": len(rows),
            "auxiliary_rows_skipped": sum(aux_counts.values()),
            "auxiliary_kind_counts": dict(sorted(aux_counts.items())),
            "parse_errors": len(errors),
            "grid_scope": check_grid,
            "grid_u_count": sc["U"],
            "grid_b_count": sc["B"],
            "grid_m_count": sc["M"],
            "grid_p_count": sc["P"],
            "grid_h_count": sc["H"],
            "explicit_u_or_b_count": coverage["explicit_recorded_u"] + coverage["explicit_recorded_b"],
            "unmeasured_or_blocked_total": unmeasured_or_blocked,
            "regression_count": diff_report["regression_count"] if diff_report else 0,
            "waived_regression_count": diff_report["waived_regression_count"] if diff_report else 0,
            "ecc_uncorr_total": ecc_uncorr_total,
            "ecc_corr_total": ecc_corr_total,
            "low_roof_sub_ops_count": len(low_roof),
            "lookup_decode_winners": lookup["decode_count"],
            "lookup_prefill_winners": lookup["prefill_count"],
        },
        "errors": errors,
        "coverage": coverage,
        "ecc_events": ecc_rows,
        "diff": diff_report,
        "low_roof_sub_ops": [asdict(x) for x in low_roof],
        "lookup_preview": {
            "decode_count": lookup["decode_count"],
            "prefill_count": lookup["prefill_count"],
        },
        "_lookup": lookup,
    }


def render_markdown(report: dict[str, object], top_sub_ops: int = 25) -> str:
    s = report["summary"]
    lines = [
        "# Pass-6 Gates B/C/D: Matrix Coverage, Regression Diff & Roofline Report",
        "",
        f"- **Strict Verdict:** {'PASS' if s['strict_pass'] else 'FAIL'}",
        f"- **Rows Loaded:** {s['rows_loaded']} | **Auxiliary Rows Skipped:** {s['auxiliary_rows_skipped']} "
        f"| **Parse Errors:** {s['parse_errors']} | **Grid Scope:** `{s['grid_scope']}`",
        f"- **Grid Status Counts:** M={s['grid_m_count']} | P={s['grid_p_count']} "
        f"| U={s['grid_u_count']} | B={s['grid_b_count']} | H={s['grid_h_count']}",
        f"- **Regressions (> threshold):** {s['regression_count']} (waived={s['waived_regression_count']})",
        f"- **ECC Totals:** uncorrected={s['ecc_uncorr_total']} | corrected={s['ecc_corr_total']}",
        f"- **Lookup Winners:** decode={s['lookup_decode_winners']} | prefill={s['lookup_prefill_winners']}",
    ]
    if report["errors"]:
        lines.extend(["", "## Errors"])
        for err in report["errors"][:30]:
            lines.append(f"- `{err}`")
    if report["diff"] is not None:
        df = report["diff"]
        lines.extend(
            [
                "",
                f"## Regression Diff (shared={df['shared_cells']}, threshold={df['max_regression_pct']}%)",
                "| Cell | Prev tok/s | Cur tok/s | Delta % | Step d(ms) | Status |",
                "|---|---:|---:|---:|---:|---|",
            ]
        )
        for d in df["deltas"][:40]:
            pt = "-" if d["prev_tok_s_total"] is None else f"{d['prev_tok_s_total']:.2f}"
            ct = "-" if d["cur_tok_s_total"] is None else f"{d['cur_tok_s_total']:.2f}"
            dp = "-" if d["tok_s_delta_pct"] is None else f"{d['tok_s_delta_pct']:+.2f}%"
            sm = "-" if d["step_ms_delta"] is None else f"{d['step_ms_delta']:+.3f}"
            st = (
                "WAIVED"
                if (d["regressed"] and d["regression_gated"])
                else ("**REGRESSION**" if d["regressed"] else "OK")
            )
            lines.append(f"| `{d['cell']}` | {pt} | {ct} | {dp} | {sm} | {st} |")
    if report["low_roof_sub_ops"]:
        lines.extend(
            [
                "",
                "## Ranked `< 40%`-of-Roof Sub-Ops (Sorted by `ms_wasted`)",
                "| Rank | Cell | Sub-Op | Measured (ms) | Floor (ms) | % Roof | ms Wasted |",
                "|---:|---|---|---:|---:|---:|---:|",
            ]
        )
        for rank, so in enumerate(report["low_roof_sub_ops"][:top_sub_ops], start=1):
            lines.append(
                f"| {rank} | `{so['cell_label']}` | `{so['name']}` | {so['measured_ms']:.3f} "
                f"| {so['floor_ms']:.3f} | {so['pct_roof']:.1f}% | {so['ms_wasted']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    default_root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ledgers", nargs="*", type=Path, help="Matrix ledger JSONL file(s)")
    ap.add_argument("--ledger", action="append", default=[], type=Path, help="Additional ledger JSONL")
    ap.add_argument(
        "--check-grid",
        choices=("all", "decode", "prefill", "recorded"),
        default="all",
        help="Coverage check scope (default: all)",
    )
    ap.add_argument("--diff", action="append", default=[], type=Path, help="Previous ledger JSONL(s)")
    ap.add_argument("--out-diff", type=Path, help="Write structured regression diff JSON here")
    ap.add_argument("--emit-lookup", type=Path, help="Write auto_profile_lookup.json here")
    ap.add_argument("--max-regression-pct", type=float, default=1.5)
    ap.add_argument("--roof-threshold-pct", type=float, default=40.0)
    ap.add_argument("--out-json", type=Path)
    ap.add_argument("--out-md", type=Path)
    ap.add_argument("--format", choices=("both", "json", "markdown"), default="markdown")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--report-only", action="store_true", help="Always exit 0")
    mode.add_argument(
        "--strict",
        action="store_true",
        help="Exit 1 on any U/B cell, > 1.5%% un-gated regression, non-zero ECC, or parse error",
    )
    args = ap.parse_args(argv)

    paths = list(args.ledgers) + list(args.ledger)
    if not paths:
        paths = sorted((default_root / "bench_results").glob("pass*_matrix_ledger.jsonl"))

    report = analyze_ledgers(
        paths,
        prev_paths=list(args.diff) if args.diff else None,
        check_grid=args.check_grid,
        max_regression_pct=args.max_regression_pct,
        roof_threshold_pct=args.roof_threshold_pct,
    )
    lookup = report.pop("_lookup")

    if args.out_diff and report["diff"] is not None:
        args.out_diff.parent.mkdir(parents=True, exist_ok=True)
        args.out_diff.write_text(
            json.dumps(report["diff"], indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
    if args.emit_lookup:
        args.emit_lookup.parent.mkdir(parents=True, exist_ok=True)
        args.emit_lookup.write_text(
            json.dumps(lookup, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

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
