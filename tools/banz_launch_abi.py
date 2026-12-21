"""Launch ABI check for a runner translation unit (the GLM and the Qwen runner).

The engine binds TPC tensor descriptors by position (`engine/src/hw_direct_scal.cpp:1506`) and the scalar
arguments (SRFs) by position too, so a literal `make_tpc(k_x, {t0, t1, ...}, {s0, ...}, ...)` or
`make_tpc_params(k_x, {...}, {...}, ...)` launch must list exactly the tensors the kernel's `void main(...)`
declares, in its order, and no more scalars than it declares. One extra descriptor in the middle of the list moves
every later one into the wrong parameter. Kernels that read some tensors only in some modes (a mode SRF) are held
to the count of the literal mode a launch passes (MODE_TENSORS). Kernel variables come from the runner's load
table: GLM `{&k_x, "stem.o"}`, Qwen `{&k_x, tpc_dir + "/stem.o", ...}`, `add_opt(&k_x, dir + "/stem.o", ...)` and
`add_opt_multi(&k_x, override, "stem.o", ...)`.
Launches whose tensor list is built elsewhere (a variable, a helper) are not literal and are counted as skipped.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

KERNEL_LOAD_RE = re.compile(r'&(k_\w+)\s*,\s*(?:(?:"[^"]*"|[\w.:>\-]+)\s*,\s*)?(?:[\w.:>\-]+\s*\+\s*)?"/?([\w.\-]+)\.o"')
KERNEL_MAIN_RE = re.compile(r"\bvoid\s+main\s*\(([^)]*)\)")
LAUNCH_RE = re.compile(r"\bmake_tpc(?:_params)?\(")
KERNEL_VAR_RE = re.compile(r"k_\w+")
INT_LITERAL_RE = re.compile(r"\(?\s*(?:u?int\w*\s*\)\s*)?(\d+)[uUlL]*\s*\)?")
COMMENT_OR_LITERAL_RE = re.compile(r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'", re.S)
CLOSERS = {"(": ")", "{": "}", "[": "]"}


@dataclass(frozen=True)
class ModeRule:
    """Tensor count by the literal value of one mode SRF; `other` for a mode that is not a literal."""
    srf: int
    by_mode: dict[int, tuple[int, int]]
    other: tuple[int, int]


# Kernels whose tensor count depends on a mode SRF (kernels/src/<stem>.c header comments).
MODE_TENSORS: dict[str, ModeRule] = {
    # tensor 5 (ms_out) is read only in mode 3; mode 4 super-kernel adds T9..T13: kernels/src/mhc_ms_post_bf16.c
    "mhc_ms_post_bf16": ModeRule(0, {0: (5, 6), 1: (5, 6), 2: (5, 6), 3: (6, 6), 4: (13, 14)}, (5, 14)),
}


@dataclass(frozen=True)
class Signature:
    stem: str
    tensors: int
    scalars: int


@dataclass(frozen=True)
class Launch:
    line: int
    kernel_var: str
    tensors: int
    srfs: Optional[tuple[str, ...]]  # the SRF items when the list is written out, else None


@dataclass(frozen=True)
class Coverage:
    """What one scan saw: literal launches of a loaded kernel checked, and launches it could not check."""
    checked: int
    skipped_not_literal: int
    skipped_unknown_kernel: int


def blank_comments_and_literals(src: str) -> str:
    """Spaces over comments and the insides of string and char literals; newlines and offsets are kept."""
    def blank(match: re.Match) -> str:
        text = match.group(0)
        if text.startswith("/"):
            return re.sub(r"[^\n]", " ", text)
        return text[0] + " " * (len(text) - 2) + text[-1]
    return COMMENT_OR_LITERAL_RE.sub(blank, src)


def top_level_items(text: str, open_at: int) -> list[str]:
    """Comma-separated top-level items of the bracket group that opens at text[open_at]."""
    if text[open_at] not in CLOSERS:
        raise ValueError(f"no bracket at offset {open_at}")
    stack: list[str] = []
    items: list[str] = []
    item_start = open_at + 1
    for i in range(open_at, len(text)):
        ch = text[i]
        if ch in CLOSERS:
            stack.append(CLOSERS[ch])
            continue
        if stack and ch == stack[-1]:
            stack.pop()
            if stack:
                continue
        elif ch != "," or len(stack) != 1:
            continue
        items.append(text[item_start:i].strip())  # a top-level comma, or the group's own closer
        item_start = i + 1
        if not stack:
            return [item for item in items if item]
    raise ValueError(f"unbalanced bracket group opening at offset {open_at}")


def base_build_params(params: str) -> Optional[str]:
    """main()'s parameter text as the runners' base build sees it (no -D defines): an #ifdef body drops, an #ifndef
    body stays, #else flips its branch. None for any other directive (#if, #elif), which the scan does not evaluate."""
    keep: list[bool] = []
    lines: list[str] = []
    for line in params.split("\n"):
        words = line.split()
        directive = words[0] if words and words[0].startswith("#") else ""
        if directive in ("#ifdef", "#ifndef"):
            keep.append(directive == "#ifndef")
        elif directive == "#else" and keep:
            keep[-1] = not keep[-1]
        elif directive == "#endif" and keep:
            keep.pop()
        elif directive:
            return None
        elif all(keep):
            lines.append(line)
    return "\n".join(lines)


def kernel_signature(stem: str, kernel_dirs: Sequence[Path]) -> Optional[Signature]:
    """Tensor and scalar parameter counts of the first <dir>/<stem>.c main() as the base build declares it, or None
    when there is none or its parameters hold a directive the scan does not evaluate."""
    for kdir in kernel_dirs:
        path = kdir / f"{stem}.c"
        if not path.is_file():
            continue
        match = KERNEL_MAIN_RE.search(blank_comments_and_literals(path.read_text(encoding="utf-8", errors="replace")))
        text = base_build_params(match.group(1)) if match else None
        if text is not None:
            params = [p.split() for p in text.split(",") if p.strip()]
            tensors = sum(p[0] == "tensor" for p in params)
            return Signature(stem, tensors, len(params) - tensors)
    return None


def kernel_signatures(runner_src: str, kernel_dirs: Sequence[Path]) -> dict[str, Signature]:
    """Kernel variable -> main() signature, from the runner's load table. A variable loaded from kernels with
    different signatures is left out (no single signature to hold it to)."""
    found: dict[str, set[Signature]] = {}
    for var, stem in KERNEL_LOAD_RE.findall(runner_src):
        sig = kernel_signature(stem, kernel_dirs)
        if sig is not None:
            found.setdefault(var, set()).add(sig)
    return {var: next(iter(sigs)) for var, sigs in found.items()
            if len({(s.tensors, s.scalars) for s in sigs}) == 1}


def all_launches(blank_src: str) -> list[tuple[Launch, bool]]:
    """Every make_tpc / make_tpc_params call: (launch, whether its tensor list is written out at the call)."""
    line_starts = [m.end() for m in re.finditer("\n", blank_src)]
    launches = []
    for match in LAUNCH_RE.finditer(blank_src):
        args = top_level_items(blank_src, match.end() - 1)
        if not args:
            continue
        line = bisect.bisect_right(line_starts, match.start()) + 1
        literal = len(args) >= 2 and KERNEL_VAR_RE.fullmatch(args[0]) is not None and args[1].startswith("{")
        tensors = len(top_level_items(args[1], 0)) if literal else 0
        srfs = tuple(top_level_items(args[2], 0)) if literal and len(args) >= 3 and args[2].startswith("{") else None
        launches.append((Launch(line, args[0], tensors, srfs), literal))
    return launches


def literal_launches(blank_src: str) -> list[Launch]:
    """Every launch whose kernel variable and tensor list are written out at the call site."""
    return [launch for launch, literal in all_launches(blank_src) if literal]


def literal_int(item: str) -> Optional[int]:
    """The value of an integer literal SRF item such as `3`, `3u` or `(uint32_t)3`; None for anything else."""
    match = INT_LITERAL_RE.fullmatch(item.strip())
    return int(match.group(1)) if match else None


def allowed_tensors(launch: Launch, sig: Signature) -> tuple[int, int, str]:
    """(fewest, most, why) tensors this launch may pass: main()'s count, or its mode's count for MODE_TENSORS."""
    rule = MODE_TENSORS.get(sig.stem)
    if rule is None:
        return sig.tensors, sig.tensors, f"main() takes {sig.tensors}"
    mode = literal_int(launch.srfs[rule.srf]) if launch.srfs and rule.srf < len(launch.srfs) else None
    lo, hi = rule.by_mode.get(mode, rule.other) if mode is not None else rule.other
    what = f"mode {mode}" if mode is not None else "a non-literal mode"
    return lo, hi, f"{what} takes {lo if lo == hi else f'{lo} to {hi}'}"


def launch_problems(launch: Launch, sig: Signature) -> list[str]:
    """Count problems of one literal launch against its kernel's main()."""
    where = f"line {launch.line}: {launch.kernel_var} (kernels {sig.stem}.c)"
    problems = []
    lo, hi, why = allowed_tensors(launch, sig)
    if not lo <= launch.tensors <= hi:
        problems.append(f"{where} passes {launch.tensors} tensors, {why}; descriptors bind by position, so the list "
                        "must follow main() in count and order")
    if launch.srfs is not None and len(launch.srfs) > sig.scalars:
        problems.append(f"{where} passes {len(launch.srfs)} scalars, main() takes {sig.scalars}")
    return problems


def launch_abi_scan(runner: Path, kernel_dirs: Sequence[Path]) -> tuple[list[str], Coverage]:
    """(problems, coverage) for one runner source file."""
    raw = runner.read_text(encoding="utf-8", errors="replace")
    sigs = kernel_signatures(raw, kernel_dirs)
    findings: list[str] = []
    checked = not_literal = unknown = 0
    for launch, literal in all_launches(blank_comments_and_literals(raw)):
        if not literal:
            not_literal += 1
            continue
        sig = sigs.get(launch.kernel_var)
        if sig is None:
            unknown += 1
            continue
        checked += 1
        findings.extend(launch_problems(launch, sig))
    return findings, Coverage(checked, not_literal, unknown)


def launch_abi_findings(runner: Path, kernels_dir: Path) -> tuple[list[str], int]:
    """(problems, number of launches checked) for one runner source file and one kernels folder."""
    findings, coverage = launch_abi_scan(runner, [kernels_dir])
    return findings, coverage.checked
