# SPDX-License-Identifier: Apache-2.0
"""`banz_forge.py run`: one command from a forged spec to a tuned profile (B7; port plan V11-01, dsv41-tp4.md 4a).

Stages, in order, each PASS, FAIL, BLOCKED (a gate or a missing entry point stops it) or STUB (the orchestration
ran, the card half is not built yet):

  compile    E2 engine compile report (`--engine-compile-json`): errors, missing kernels, unread spec keys; an
             unparsable E2 document or one whose ok contradicts its exit code fails the stage
  card_gap   tools/banz_card_gap.py: runner, binders, executor features, size to first card run
  tier2      2-layer real-weight parity: E3 `--tier2-parity` on the allowed cards when the runner has it (exit 0,
             ok true and one per_layer entry {"rank", "layer", "cosine"} for every rank of the selected TP and
             every layer of the reference manifest, each cosine a finite number in [0.9999, 1 + 1e-6]), else the
             CPU comparator under the same rule over candidate dumps, one rank<r>/ directory per TP rank (a flat
             directory is rank 0 at TP1 only), exact dump lengths and no NaN, against the CPU reference
  tier1      E4 `--tier1-speed` per lane count, else the analytic floor from the compile report's HBM bytes
  autotune   gated candidates from the spec's autotune block, the newest matching cache entry, tuned lever args
  lanes      gated lane matrix: speed per lane count only after tier2 and tier1 passed

Card guard: `--cards` and `--allow-modules` are required, every card must be allowed, module 6 is always refused,
and nothing runs a card without `--execute` inside the owner's `--card-window START/END`, checked again right before
every card call. E3 runs only after the compile stage passed; every E4 call also needs a tier2 PASS from this
runner's own E3 at the selected TP (CPU parity does not bind to the runner build, so it never licenses E4). The
runner binary is scanned for its entry points,
never executed to find them. One report per model: <out>/<model_id>/run_report.{json,md}, where model_id must be one
plain path component. Stdlib only.
"""
from __future__ import annotations

import json
import math
import re
import struct
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import banz_card_gap

REPO_ROOT = Path(__file__).resolve().parent.parent
AUTOTUNE_HEADER = REPO_ROOT / "engine" / "include" / "banz" / "autotune_cache.hpp"
DEFAULT_AUTOTUNE_ROOT = Path("/mnt/fastmodels/banz-f1/autotune")
FORBIDDEN_MODULE = 6
COSINE_GATE = 0.9999
COSINE_ROUNDING = 1e-6  # double-precision slack above 1.0; a larger value is not a cosine
HBM_BYTES_PER_S = 2.45e12  # Gaudi 2 HBM2E peak
ENTRY_FLAGS: Dict[str, str] = {"e2": "--engine-compile-json", "e3": "--tier2-parity", "e4": "--tier1-speed",
                               "e5": "--knobs"}
RUN_TIMEOUT_S = 1800
MODEL_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")  # one path component, never "." or ".."
DUMP_VALUE_BYTES: Dict[str, int] = {"f32": 4, "bf16": 2}
TAIL_CHARS = 2000


class GuardError(ValueError):
    """The card guard refused the run (exit 2)."""


def parse_modules(text: str) -> List[int]:
    mods = [int(t) for t in text.split(",") if t.strip()]
    if not mods or len(set(mods)) != len(mods) or any(m < 0 or m > 7 for m in mods):
        raise GuardError(f"module list {text!r} must name distinct modules 0..7")
    return mods


def guard_cards(cards: Sequence[int], allow: Sequence[int], tp: int) -> None:
    """Module 6 is never used; every card must be in the explicit allow list; one card per TP rank."""
    if FORBIDDEN_MODULE in cards or FORBIDDEN_MODULE in allow:
        raise GuardError("module 6 is always refused")
    outside = sorted(set(cards) - set(allow))
    if outside:
        raise GuardError(f"cards {outside} are outside the allow list {sorted(allow)}")
    if len(cards) != tp:
        raise GuardError(f"TP{tp} needs {tp} cards, got {len(cards)}")


def safe_report_dir(out_dir: Path, model_id: str) -> Path:
    """<out_dir>/<model_id>, refused unless model_id is one plain path component that resolves under out_dir."""
    if not MODEL_ID_RE.fullmatch(model_id):
        raise GuardError(f"model_id {model_id!r} must be one path component: letters, digits, '.', '_' or '-' "
                         "(at most 128, not starting with '.')")
    base = out_dir.resolve()
    report = (base / model_id).resolve()
    if report.parent != base:
        raise GuardError(f"report dir {report} for model_id {model_id!r} escapes --out-dir {base} (a symlink?)")
    return report


def card_window_problem(window: Optional[str], now: datetime) -> str:
    """Empty when `now` is inside the owner-authorized card window START/END (ISO 8601, both with a UTC offset)."""
    if not window:
        return "no --card-window: a card run needs the owner's authorized window START/END (ISO 8601 with offset)"
    try:
        start, end = (datetime.fromisoformat(part.strip()) for part in window.split("/", 1))
    except ValueError as exc:
        return f"--card-window {window!r} is not START/END in ISO 8601: {exc}"
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        return f"--card-window {window!r} needs a UTC offset on both ends and END after START"
    if not start <= now <= end:
        return f"outside the card window {window} (now {now.isoformat(timespec='minutes')})"
    return ""


@dataclass
class Stage:
    name: str
    status: str  # PASS | FAIL | BLOCKED | STUB
    detail: str
    data: Dict[str, Any] = field(default_factory=dict)


def runner_entry_points(runner: Path) -> Dict[str, bool]:
    """Which E-entry points the runner binary carries (byte scan of the file; the binary is never run)."""
    blob = runner.read_bytes() if runner.is_file() else b""
    return {key: flag.encode() in blob for key, flag in ENTRY_FLAGS.items()}


# ---- Knob registry mirror of engine/include/banz/autotune_cache.hpp kKnobRegistry.
_KNOB_ROW = re.compile(r'\{"(\w+)",\s*"(\w+)",\s*KnobClass::(\w+),\s*(-?\d+),\s*(-?\d+),\s*(-?\d+),')


@dataclass(frozen=True)
class Knob:
    name: str
    lever: str
    cls: str
    default: int
    lo: int
    hi: int


def load_knob_registry(header: Path = AUTOTUNE_HEADER) -> Dict[str, Knob]:
    text = header.read_text(encoding="utf-8")
    body = text[text.find("kKnobRegistry[]"):]
    rows = _KNOB_ROW.findall(body[:body.find("};")])
    if not rows:
        raise ValueError(f"kKnobRegistry not found in {header}")
    return {r[0]: Knob(r[0], r[1], r[2], int(r[3]), int(r[4]), int(r[5])) for r in rows}


def gated_candidate_lines(spec: Dict[str, Any], registry: Dict[str, Knob]) -> List[str]:
    """`knob=a,b` lines for the runner (C++ parse_gated_candidates) from the spec's autotune block."""
    lines = []
    for name, knob_spec in sorted(((spec.get("autotune") or {}).get("knobs") or {}).items()):
        knob = registry.get(name)
        cands = [int(v) for v in (knob_spec or {}).get("gated_candidates") or []]
        if knob is None:
            raise ValueError(f"autotune knob {name!r} is not in the registry (answers could change)")
        if any(v < knob.lo or v > knob.hi for v in cands):
            raise ValueError(f"autotune knob {name!r} has a gated candidate outside {knob.lo}..{knob.hi}")
        if cands:
            lines.append(f"{name}={','.join(str(v) for v in cands)}")
    return lines


def tuned_args(values: Dict[str, int], registry: Dict[str, Knob]) -> List[str]:
    """Mirror of C++ lever_args over changed knobs: `VAR=v` for wrapper variables, `--lever k=v` for levers."""
    args = []
    for name, value in sorted(values.items()):
        knob = registry.get(name)
        if knob is None or value == knob.default:
            continue
        args.append(f"{knob.lever}={value}" if knob.lever.isupper() else f"--lever {knob.lever}={value}")
    return args


def _key_fields(key_text: str) -> Dict[str, str]:
    return dict(part.split("=", 1) for part in key_text.split(";") if "=" in part)


def find_cache(root: Path, model_id: str, tp: int, cards: Sequence[int]) -> Optional[Dict[str, Any]]:
    """Newest cache entry for this model, topology and card set (the runner checks the full key on load)."""
    want_cards = sorted(cards)
    best: Optional[Dict[str, Any]] = None
    if not MODEL_ID_RE.fullmatch(model_id):
        return None
    for path in sorted((root / model_id).glob("*.json")) if (root / model_id).is_dir() else []:
        doc = json.loads(path.read_text(encoding="utf-8"))
        key = _key_fields(str(doc.get("key_text", "")))
        ids = sorted(int(c.split(":")[0]) for c in key.get("cards", "").split(",") if c)
        if key.get("topology") == f"tp{tp}" and ids == want_cards:
            if best is None or doc.get("created_unix", 0) > best.get("created_unix", 0):
                best = doc | {"path": str(path)}
    return best


# ---- CPU parity comparator (stdlib only): manifest.json {"layers": N, "dtype": "f32"|"bf16"} + layer_<i>.bin.
def read_dump(path: Path, dtype: str) -> List[float]:
    """Values of one dump; ValueError for a dtype other than f32 or bf16, or a file that is not whole values."""
    size = DUMP_VALUE_BYTES.get(dtype)
    if size is None:
        raise ValueError(f"unsupported dump dtype {dtype!r} (f32 or bf16)")
    raw = path.read_bytes()
    if len(raw) % size:
        raise ValueError(f"{path.name} has {len(raw)} bytes, not a whole number of {size}-byte {dtype} values")
    if dtype == "f32":
        return list(struct.unpack(f"<{len(raw) // 4}f", raw))
    return [struct.unpack("<f", struct.pack("<I", h << 16))[0] for h in struct.unpack(f"<{len(raw) // 2}H", raw)]


def layer_metrics(ref: List[float], cand: List[float]) -> Dict[str, Any]:
    if len(ref) != len(cand) or not ref:
        return {"ok": False, "why": f"length {len(cand)} vs reference {len(ref)}"}
    nan = any(math.isnan(v) or math.isinf(v) for v in cand)
    dot = sum(a * b for a, b in zip(ref, cand))
    nr, nc = math.sqrt(sum(a * a for a in ref)), math.sqrt(sum(b * b for b in cand))
    diff = [a - b for a, b in zip(ref, cand)]
    cosine = dot / (nr * nc) if nr > 0 and nc > 0 else 0.0
    rel_l2 = math.sqrt(sum(d * d for d in diff)) / nr if nr > 0 else math.inf
    max_abs = max(abs(d) for d in diff)
    return {"ok": not nan and cosine >= COSINE_GATE, "cosine": cosine, "rel_l2": rel_l2, "max_abs": max_abs,
            "nan": nan}


def reference_layers(ref_dir: Path) -> Tuple[int, str]:
    """(layers, dtype) of a reference manifest.json; ValueError when it is missing or names no layers."""
    try:
        manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
        layers = int(manifest["layers"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"{ref_dir}/manifest.json does not give the reference layers: {exc}") from exc
    if layers <= 0:
        raise ValueError(f"{ref_dir}/manifest.json names {layers} layers")
    return layers, str(manifest.get("dtype", "f32"))


def _compare_layer(ref: Path, cand: Path, dtype: str) -> Dict[str, Any]:
    if not cand.is_file():
        return {"ok": False, "why": f"no dump {cand}"}
    try:
        return layer_metrics(read_dump(ref, dtype), read_dump(cand, dtype))
    except (OSError, ValueError) as exc:
        return {"ok": False, "why": str(exc)}


def compare_dumps(ref_dir: Path, cand_dir: Path) -> List[Dict[str, Any]]:
    layers, dtype = reference_layers(ref_dir)
    return [{"layer": i} | _compare_layer(ref_dir / f"layer_{i}.bin", cand_dir / f"layer_{i}.bin", dtype)
            for i in range(layers)]


def rank_dump_dir(cand_dir: Path, rank: int, tp: int) -> Path:
    """Where one rank's dumps live: <cand>/rank<r>/; a flat <cand>/ with no rank0/ is rank 0 at TP1 only."""
    ranked = cand_dir / f"rank{rank}"
    return cand_dir if tp == 1 and not ranked.is_dir() else ranked


def compare_rank_dumps(ref_dir: Path, cand_dir: Path, tp: int) -> Tuple[int, List[Dict[str, Any]]]:
    """(layers, a row per rank and layer): each rank's dump of every layer output against the one CPU reference."""
    layers, _ = reference_layers(ref_dir)
    rows = [{"rank": r} | row for r in range(tp) for row in compare_dumps(ref_dir, rank_dump_dir(cand_dir, r, tp))]
    return layers, rows


def _row_key(row: Any) -> Optional[Tuple[int, int]]:
    """(rank, layer) of one per_layer entry; None unless both are plain integers."""
    if not isinstance(row, dict):
        return None
    rank, layer = row.get("rank"), row.get("layer")
    if any(not isinstance(v, int) or isinstance(v, bool) for v in (rank, layer)):
        return None
    return rank, layer


def _as_float(value: Any) -> Optional[float]:
    """A JSON number as a float; None for a non-number, a bool or an integer beyond float range."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def cosine_problem(row: Dict[str, Any]) -> str:
    """Why one entry's cosine fails: a comparator error, no float, NaN or Inf, above 1 + COSINE_ROUNDING, under
    COSINE_GATE; empty when it passes."""
    if row.get("why"):
        return str(row["why"])
    cosine = _as_float(row.get("cosine"))
    if cosine is None:
        return f"cosine {str(row.get('cosine'))[:40]} is not a number in float range"
    if not math.isfinite(cosine) or row.get("nan"):
        return f"cosine {cosine} with NaN or Inf values"
    if cosine > 1.0 + COSINE_ROUNDING:
        return f"cosine {cosine} is above 1 + {COSINE_ROUNDING}, so it is not a cosine"
    if cosine < COSINE_GATE:
        return f"cosine {cosine} is under the gate {COSINE_GATE}"
    return ""


def _entry_problem(row: Any, key: Optional[Tuple[int, int]], seen: set[Tuple[int, int]],
                   want: set[Tuple[int, int]]) -> str:
    if key is None:
        return f"malformed per_layer entry {repr(row)[:200]} (needs integer rank and layer)"
    if key in seen or key not in want:
        return f"unexpected or repeated result for rank {key[0]} layer {key[1]}"
    why = cosine_problem(row)
    return f"rank {key[0]} layer {key[1]}: {why}" if why else ""


def parity_problems(rows: Any, ranks: int, layers: int) -> List[str]:
    """Why per_layer is not one passing result per (rank, layer) of the selected TP; empty when it is."""
    if not isinstance(rows, list) or not rows:
        return ["no per-layer results"]
    want = {(r, lay) for r in range(ranks) for lay in range(layers)}
    seen: set[Tuple[int, int]] = set()
    problems: List[str] = []
    for row in rows:
        key = _row_key(row)
        problem = _entry_problem(row, key, seen, want)
        if problem:
            problems.append(problem)
        if key is not None:
            seen.add(key)
    missing = sorted(want - seen)
    if missing:
        problems.append(f"{len(missing)} rank/layer results missing, first {missing[:4]}")
    return problems


# ---- Stages.
@dataclass
class RunContext:
    spec_path: Path
    spec: Dict[str, Any]
    tp: int
    cards: List[int]
    runner: Path
    entry: Dict[str, bool]
    execute: bool
    report_dir: Path
    forge: ModuleType
    run_cmd: Callable[[List[str]], Dict[str, Any]]
    plan_json: Optional[Path] = None
    compile_json: Optional[Path] = None
    pack_dir: Optional[Path] = None
    ref_dir: Optional[Path] = None
    candidate_dir: Optional[Path] = None
    lanes: str = "1,8,16"
    autotune_root: Path = DEFAULT_AUTOTUNE_ROOT
    card_window: Optional[str] = None
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    facts: Optional[banz_card_gap.CompileFacts] = None
    stages: Dict[str, Stage] = field(default_factory=dict)

    @property
    def model_id(self) -> str:
        return str(self.spec.get("model_id", self.spec_path.stem))

    def card_args(self) -> List[str]:
        return ["--model-spec", str(self.spec_path), "--modules", ",".join(str(c) for c in self.cards)]

    def passed(self, stage: str) -> bool:
        done = self.stages.get(stage)
        return done is not None and done.status == "PASS"


def parse_runner_stdout(stdout: str) -> Dict[str, Any]:
    """{"doc": the JSON object on stdout or None, "parse_error": why there is none, "stdout_tail": for the report}."""
    if not stdout.strip():
        return {"doc": None, "parse_error": "no JSON document on stdout", "stdout_tail": ""}
    try:
        doc = json.loads(stdout)
    except ValueError as exc:
        return {"doc": None, "parse_error": f"stdout is not JSON: {exc}", "stdout_tail": stdout[-TAIL_CHARS:]}
    if not isinstance(doc, dict):
        return {"doc": None, "parse_error": f"stdout JSON is a {type(doc).__name__}, not an object",
                "stdout_tail": stdout[-TAIL_CHARS:]}
    return {"doc": doc, "parse_error": "", "stdout_tail": ""}


def run_runner(cmd: List[str]) -> Dict[str, Any]:
    """Runs one runner entry point: exit 0 pass, 1 gate fail (JSON still printed), 2 refused, 3 card error."""
    if not cmd:
        raise ValueError("runner command must not be empty")
    proc = subprocess.run(
        [cmd[0], *cmd[1:]], capture_output=True, text=True, timeout=RUN_TIMEOUT_S, check=False
    )
    return {"exit": proc.returncode, "stderr_tail": proc.stderr[-TAIL_CHARS:], "cmd": cmd} | parse_runner_stdout(
        proc.stdout)


def runner_data(res: Dict[str, Any]) -> Dict[str, Any]:
    """One runner call for the report: exit code, JSON document and the diagnostics when there is none."""
    keys = ("exit", "doc", "parse_error", "stderr_tail", "stdout_tail", "cmd")
    return {k: res[k] for k in keys if res.get(k) not in (None, "")} | {"exit": res.get("exit")}


def e4_parity_blocker(ctx: RunContext) -> str:
    """Why tier2 does not license an E4 call: it must be a PASS from this runner's own E3 at the selected TP."""
    tier2 = ctx.stages.get("tier2")
    if tier2 is None or tier2.status != "PASS":
        return "gated: tier2 parity must PASS before any E4 call"
    parity = tier2.data.get("parity") or {}
    if parity.get("source") != "e3" or parity.get("tp") != ctx.tp:
        return (f"gated: E4 needs the runner's own E3 parity for every rank and layer at TP{ctx.tp}; tier2 passed "
                f"on {parity.get('source')} evidence, which does not bind to this runner build")
    return ""


def card_run_blocker(ctx: RunContext, stage: str) -> str:
    """Why a card entry point (E3 for tier2, E4 for tier1 and lanes) must not run now; empty when it may. Called
    right before every card call, so a window that closes mid-run stops the next call."""
    if not ctx.execute:
        return f"pass --execute to run it on modules {ctx.cards}"
    window = card_window_problem(ctx.card_window, ctx.now())
    if window:
        return window
    if not ctx.passed("compile"):
        return "gated: the compile stage must PASS before any card run"
    if stage == "tier2":
        return ""
    parity = e4_parity_blocker(ctx)
    if parity:
        return parity
    if stage == "lanes" and not ctx.passed("tier1"):
        return "gated: tier1 must PASS before the lane matrix"
    return ""


def _runner_compile(ctx: RunContext) -> Optional[Stage]:
    """E2 through the runner; a FAIL stage when its document is unusable or contradicts its exit code."""
    res = ctx.run_cmd([str(ctx.runner), ENTRY_FLAGS["e2"], "--model-spec", str(ctx.spec_path), "--tp", str(ctx.tp)])
    doc = res.get("doc")
    if doc is None:
        why = res.get("parse_error") or "no JSON document"
        return Stage("compile", "FAIL", f"E2 exit {res.get('exit')}: {why}", runner_data(res))
    if (res.get("exit") == 0) != (doc.get("ok") is True):
        return Stage("compile", "FAIL", f"E2 exit {res.get('exit')} contradicts its ok={doc.get('ok')!r}",
                     runner_data(res))
    ctx.compile_json = ctx.report_dir / f"engine_compile_tp{ctx.tp}.json"
    ctx.compile_json.write_text(json.dumps(doc, indent=2), encoding="utf-8")
    return None


def stage_compile(ctx: RunContext) -> Stage:
    if not (ctx.plan_json or ctx.compile_json) and ctx.entry["e2"] and ctx.execute:
        failed = _runner_compile(ctx)
        if failed is not None:
            return failed
    inputs = banz_card_gap.GapInputs(plan_receipt=ctx.plan_json, compile_json=ctx.compile_json)
    ctx.facts = banz_card_gap.load_compile_facts(ctx.model_id, ctx.tp, inputs)
    if ctx.facts is None:
        return Stage("compile", "BLOCKED", banz_card_gap.NO_REPORT_NOTE + " (the runner path needs --execute)")
    f = ctx.facts
    status = "PASS" if f.ok and not f.missing_kernels else "FAIL"
    detail = (f"{len(f.errors)} errors, {len(f.missing_kernels)} missing kernels, "
              f"{len(f.unhandled_spec_keys)} spec keys the engine does not read")
    return Stage("compile", status, detail, f.to_dict())


def stage_card_gap(ctx: RunContext) -> Stage:
    inputs = banz_card_gap.GapInputs(plan_receipt=ctx.plan_json, compile_json=ctx.compile_json)
    gap = banz_card_gap.card_gap(ctx.spec, ctx.tp, ctx.forge, inputs).to_dict()
    missing = ", ".join(f["key"] for f in gap["features"]) or "none"
    detail = (f"runner {gap['runner']} ({gap['card_basis']}); about {gap['loc_total']} lines to a first card run; "
              f"missing: {missing}")
    return Stage("card_gap", "PASS" if gap["card_ready"] else "BLOCKED", detail, gap)


def _tier2_on_cards(ctx: RunContext) -> Stage:
    blocked = card_run_blocker(ctx, "tier2")
    if blocked:
        return Stage("tier2", "BLOCKED", f"E3 not run: {blocked}")
    if not (ctx.pack_dir and ctx.ref_dir):
        return Stage("tier2", "BLOCKED", "E3 needs --pack-dir and --ref-dir")
    try:
        layers, _ = reference_layers(ctx.ref_dir)
    except ValueError as exc:
        return Stage("tier2", "BLOCKED", f"E3 not run: {exc}")
    res = ctx.run_cmd([str(ctx.runner), ENTRY_FLAGS["e3"], *ctx.card_args(), "--pack-dir", str(ctx.pack_dir),
                       "--ref", str(ctx.ref_dir)])
    doc = res.get("doc") or {}
    problems = parity_problems(doc.get("per_layer"), ctx.tp, layers)
    if res.get("exit") != 0 or doc.get("ok") is not True:
        problems.insert(0, f"E3 exit {res.get('exit')}, ok={doc.get('ok')!r} {res.get('parse_error', '')}".rstrip())
    return parity_stage(ctx, ("e3", f"E3 exit {res.get('exit')}"), layers, problems, runner_data(res))


def parity_stage(ctx: RunContext, source: Tuple[str, str], layers: int, problems: List[str],
                 data: Dict[str, Any]) -> Stage:
    """The tier2 stage of one parity check; a PASS records its evidence (source, TP, layers) for the E4 gate."""
    key, label = source
    what = f"{label}: {ctx.tp} ranks x {layers} layers "
    if problems:
        return Stage("tier2", "FAIL", what + f"FAILED: {'; '.join(problems[:3])}", data | {"problems": problems})
    evidence = {"source": key, "tp": ctx.tp, "layers": layers}
    return Stage("tier2", "PASS", what + f"all at cosine >= {COSINE_GATE}, no NaN",
                 data | {"problems": [], "parity": evidence})


def _tier2_cpu(ctx: RunContext) -> Stage:
    if not (ctx.ref_dir and ctx.candidate_dir):
        return Stage("tier2", "STUB", "E3 (F-1) is not in the runner yet; the CPU comparator is ready: pass "
                     "--ref-dir (CPU reference) and --candidate-dir (executor dumps, rank<r>/ per rank at TP > 1)")
    try:
        layers, rows = compare_rank_dumps(ctx.ref_dir, ctx.candidate_dir, ctx.tp)
    except ValueError as exc:
        return Stage("tier2", "FAIL", f"CPU comparator: {exc}")
    problems = parity_problems(rows, ctx.tp, layers)
    return parity_stage(ctx, ("cpu", "CPU comparator"), layers, problems, {"per_layer": rows})


def stage_tier2(ctx: RunContext) -> Stage:
    return _tier2_on_cards(ctx) if ctx.entry["e3"] else _tier2_cpu(ctx)


def full_weight_stream_ms(facts: Optional[banz_card_gap.CompileFacts]) -> Optional[float]:
    """Time to stream every rank weight byte and the KV once at HBM peak (decode at large batch touches all)."""
    if not facts or not facts.hbm_bytes:
        return None
    nbytes = int(facts.hbm_bytes.get("weights_bytes", 0)) + int(facts.hbm_bytes.get("kv_cache_bytes", 0))
    return round(nbytes / HBM_BYTES_PER_S * 1000.0, 3)


def stage_tier1(ctx: RunContext) -> Stage:
    stream = full_weight_stream_ms(ctx.facts)
    floor = f"full weight stream per step at HBM peak: {stream} ms"
    if not ctx.entry["e4"]:
        return Stage("tier1", "STUB", f"E4 (F-3) is not in the runner yet; {floor}", {"full_weight_stream_ms": stream})
    blocked = card_run_blocker(ctx, "tier1")
    if blocked:
        return Stage("tier1", "BLOCKED", f"E4 not run: {blocked}; {floor}", {"full_weight_stream_ms": stream})
    res = ctx.run_cmd([str(ctx.runner), ENTRY_FLAGS["e4"], *ctx.card_args(), "--lanes", ctx.lanes])
    return Stage("tier1", "PASS" if res.get("exit") == 0 else "FAIL", f"E4 exit {res.get('exit')}", runner_data(res))


def _write_gated(ctx: RunContext, lines: List[str]) -> Path:
    path = ctx.report_dir / "gated_candidates.txt"
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return path


def stage_autotune(ctx: RunContext) -> Stage:
    registry = load_knob_registry()
    try:
        lines = gated_candidate_lines(ctx.spec, registry)
    except ValueError as exc:
        return Stage("autotune", "FAIL", str(exc))
    data: Dict[str, Any] = {"gated_candidates": lines, "gated_file": str(_write_gated(ctx, lines))}
    if (ctx.spec.get("autotune") or {}).get("mode") == "fixed":
        return Stage("autotune", "PASS", "spec autotune.mode is fixed: every knob stays pinned", data)
    cache = find_cache(ctx.autotune_root, ctx.model_id, ctx.tp, ctx.cards)
    if cache:
        values = {k[5:]: int(v) for k, v in cache.items() if k.startswith("knob.")}
        data |= {"cache": cache["path"], "values": values, "tuned_args": tuned_args(values, registry)}
        return Stage("autotune", "PASS", f"cache {cache['path']}: {len(data['tuned_args'])} knobs off default", data)
    ready = ctx.entry["e4"] and ctx.entry["e5"]
    why = ("no cache entry for this copy; the runner measures on load with BANZ_AUTOTUNE=calibrate"
           if ready else "no cache entry; calibration needs E4 and E5 (--knobs) in the runner")
    return Stage("autotune", "BLOCKED" if ready else "STUB", why, data)


def _lane_configs(ctx: RunContext) -> Dict[str, List[str]]:
    """The default lane config, plus the tuned one when autotune found a cache and the runner has E5."""
    configs: Dict[str, List[str]] = {"default": []}
    cache = (ctx.stages.get("autotune") or Stage("", "", "")).data.get("cache")
    if cache and ctx.entry["e5"]:
        configs["tuned"] = [ENTRY_FLAGS["e5"], cache]
    return configs


def _lanes_stage(ctx: RunContext, rows: Dict[str, Dict[str, Any]], skipped: Dict[str, str]) -> Stage:
    data: Dict[str, Any] = {k: runner_data(r) for k, r in rows.items()}
    if skipped:
        data["skipped"] = skipped
    if any(r.get("exit") != 0 for r in rows.values()):
        return Stage("lanes", "FAIL", f"{len(rows)} configs x lanes {ctx.lanes}: an E4 call failed", data)
    if skipped:
        return Stage("lanes", "BLOCKED", f"E4 not run for {', '.join(skipped)}: {next(iter(skipped.values()))}", data)
    return Stage("lanes", "PASS", f"{len(rows)} configs x lanes {ctx.lanes}", data)


def stage_lanes(ctx: RunContext) -> Stage:
    if not ctx.entry["e4"]:
        return Stage("lanes", "BLOCKED", "the lane matrix needs E4 in the runner")
    rows: Dict[str, Dict[str, Any]] = {}
    skipped: Dict[str, str] = {}
    for name, extra in _lane_configs(ctx).items():
        blocked = card_run_blocker(ctx, "lanes")  # again right before each E4 call: the window can close mid-run
        if blocked:
            skipped[name] = blocked
            continue
        rows[name] = ctx.run_cmd([str(ctx.runner), ENTRY_FLAGS["e4"], *ctx.card_args(), "--lanes", ctx.lanes, *extra])
    return _lanes_stage(ctx, rows, skipped)


STAGES: Sequence[Callable[[RunContext], Stage]] = (stage_compile, stage_card_gap, stage_tier2, stage_tier1,
                                                   stage_autotune, stage_lanes)


def run_stages(ctx: RunContext) -> List[Stage]:
    for fn in STAGES:
        stage = fn(ctx)
        ctx.stages[stage.name] = stage
    return list(ctx.stages.values())


# ---- Report and CLI.
def _now_et() -> str:
    from datetime import datetime
    from zoneinfo import ZoneInfo

    return datetime.now(ZoneInfo("America/New_York")).strftime("%Y-%m-%d %H:%M %Z")


def verdict(stages: Sequence[Stage]) -> str:
    if any(s.status == "FAIL" for s in stages):
        return "FAIL"
    return "TUNED" if all(s.status == "PASS" for s in stages) else "INCOMPLETE"


def write_report(ctx: RunContext) -> Path:
    stages = list(ctx.stages.values())
    doc = {"schema": "banz.forge_run.v1", "model_id": ctx.model_id, "spec": str(ctx.spec_path), "tp": ctx.tp,
           "cards": ctx.cards, "runner": str(ctx.runner), "entry_points": ctx.entry, "execute": ctx.execute,
           "time_et": _now_et(), "verdict": verdict(stages), "stages": [asdict(s) for s in stages]}
    (ctx.report_dir / "run_report.json").write_text(json.dumps(doc, indent=2), encoding="utf-8")
    rows = [f"| {s.name} | {s.status} | {s.detail.replace('|', '/')} |" for s in stages]
    md = [f"# Forge run: {ctx.model_id} TP{ctx.tp} on modules {ctx.cards}", "",
          f"Verdict: **{doc['verdict']}** ({doc['time_et']}, execute={ctx.execute})", "",
          "| Stage | Status | Detail |", "|---|---|---|", *rows, ""]
    (ctx.report_dir / "run_report.md").write_text("\n".join(md), encoding="utf-8")
    return ctx.report_dir / "run_report.json"


def add_run_parser(sub: Any) -> None:
    """Registers `run` on the forge's sub-parsers."""
    p = sub.add_parser("run", help="Forged spec to tuned profile: compile, card gap, tier2, tier1, autotune, lanes")
    p.add_argument("spec_json", type=Path, help="Model spec JSON")
    p.add_argument("--cards", required=True, help="Modules for this copy, e.g. 0,1,2,3 (module 6 is refused)")
    p.add_argument("--allow-modules", required=True, help="Explicit allow list; every card must be in it")
    p.add_argument("--tp", type=int, default=0, help="TP degree (default: number of cards)")
    p.add_argument("--runner", type=Path, default=None, help="Spec runner binary (default: the forge's)")
    p.add_argument("--execute", action="store_true", help="Allow runner entry points to run (cards for E3/E4)")
    p.add_argument("--plan-json", type=Path, default=None, help="test_plan_compile_all_specs output")
    p.add_argument("--compile-json", type=Path, default=None, help="An --engine-compile-json document")
    p.add_argument("--pack-dir", type=Path, default=None, help="Weight pack for E3/E4")
    p.add_argument("--ref-dir", type=Path, default=None, help="CPU reference dumps (manifest.json + layer_<i>.bin)")
    p.add_argument("--candidate-dir", type=Path, default=None, help="Executor dumps for the CPU comparator")
    p.add_argument("--lanes", default="1,8,16", help="Lane counts for tier1 and the lane matrix")
    p.add_argument("--autotune-root", type=Path, default=DEFAULT_AUTOTUNE_ROOT, help="Autotune cache root")
    p.add_argument("--card-window", default=None,
                   help="Owner-authorized card window START/END, ISO 8601 with offsets, e.g. "
                        "2026-12-16T20:00-05:00/2026-12-16T21:00-05:00; E3 and E4 run only inside it")
    p.add_argument("--out-dir", type=Path, required=True, help="Reports go to <out-dir>/<model_id>/")


def _context(args: Any, forge: ModuleType, spec: Dict[str, Any], cards: List[int], tp: int,
             report_dir: Path) -> RunContext:
    runner = args.runner or Path(forge.RUNNER_BIN_DIR) / forge.UNIFIED_RUNNER_NAME
    return RunContext(spec_path=args.spec_json, spec=spec, tp=tp, cards=cards, runner=runner,
                      entry=runner_entry_points(runner), execute=args.execute, report_dir=report_dir, forge=forge,
                      run_cmd=run_runner, plan_json=args.plan_json, compile_json=args.compile_json,
                      pack_dir=args.pack_dir, ref_dir=args.ref_dir, candidate_dir=args.candidate_dir,
                      lanes=args.lanes, autotune_root=args.autotune_root, card_window=args.card_window)


def _checked_inputs(args: Any) -> Tuple[List[int], int, Dict[str, Any], Path]:
    """Cards, TP, spec and report dir, or GuardError / ValueError / OSError before anything is written."""
    cards, allow = parse_modules(args.cards), parse_modules(args.allow_modules)
    tp = args.tp or len(cards)
    guard_cards(cards, allow, tp)
    spec = json.loads(args.spec_json.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError(f"{args.spec_json} is not a JSON object")
    model_id = str(spec.get("model_id", args.spec_json.stem))
    return cards, tp, spec, safe_report_dir(args.out_dir, model_id)


def run_cli(args: Any, forge: ModuleType) -> int:
    try:
        cards, tp, spec, report_dir = _checked_inputs(args)
    except (GuardError, ValueError, OSError) as exc:
        print(f"run: refused: {exc}", file=sys.stderr)
        return 2
    report_dir.mkdir(parents=True, exist_ok=True)
    ctx = _context(args, forge, spec, cards, tp, report_dir)
    stages = run_stages(ctx)
    path = write_report(ctx)
    for s in stages:
        print(f"  [{s.status:7s}] {s.name:9s} {s.detail}")
    print(f"run: {verdict(stages)}; report {path}")
    return 1 if verdict(stages) == "FAIL" else 0
