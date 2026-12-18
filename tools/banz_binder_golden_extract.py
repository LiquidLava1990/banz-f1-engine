#!/usr/bin/env python3
"""Copies the hand-written TPC launch call sites of the GLM and Qwen runners, verbatim, into a C++ include
for engine/tests/test_kernel_binder_golden.cpp, so the binders are checked against the runners' own code.

Each case in the cases file names a runner, a start anchor (regex), the kernel handle of the call, the
environment (C++ member declarations standing in for the runner's locals) and, for typed cases, the binder
expression. The snippet is the prelude from the anchor to the last ';' before the call, plus the balanced
make_tpc(...) / make_tpc_params(...) expression. The runners' own helpers (f2u, make_tpc_*d, choose_boxes_2d,
LoadedKernel, make_tpc / make_tpc_params) and the k* constants a snippet uses are copied verbatim too.
Any anchor that no longer matches fails the build with the case named.

Use: banz_binder_golden_extract.py --root TREE --cases FILE --out FILE.inc
Exit: 0 written, 1 a case or helper did not extract (named on stderr), 2 usage.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

RUNNERS = {
    "glm": {
        "file": "tools/banz_glm53_runner.cpp",
        "ns": "glm_shim",
        "free": [r"inline uint32_t f2u\(float f\) noexcept",
                 r"ge::BlockTpcTensor make_tpc_tensor_nd\(uint64_t dev_va,",
                 r"inline ge::BlockTpcTensor make_tpc_1d\(",
                 r"inline ge::BlockTpcTensor make_tpc_2d\(",
                 r"inline ge::BlockTpcTensor make_tpc_2d_strided\(",
                 r"inline ge::BlockTpcTensor make_tpc_3d\(",
                 r"inline ge::BlockTpcTensor make_tpc_3d_strided\(",
                 r"inline ge::BlockTpcTensor make_tpc_4d\(",
                 r"inline ge::BlockTpcTensor make_tpc_4d_strided\(",
                 r"inline void choose_boxes_2d\("],
        "struct": r"struct LoadedKernel \{",
        "member": r"ge::TpcLaunchParams make_tpc\(const LoadedKernel& lk,",
        "va_field": "dev_va",
        "size_field": "raw_bytes",
        "extra": ["    const LoadedKernel& active_router_kernel() const noexcept { return k_router; }"],
    },
    "qwen": {
        "file": "tools/banz_qwen4_runner.cpp",
        "ns": "qwen_shim",
        "free": [r"inline uint32_t f2u\(float f\) noexcept",
                 r"ge::BlockTpcTensor make_tpc_tensor_nd\(uint64_t dev_va,",
                 r"inline ge::BlockTpcTensor make_tpc_1d\(",
                 r"inline ge::BlockTpcTensor make_tpc_2d_strided\(",
                 r"inline ge::BlockTpcTensor make_tpc_3d\(",
                 r"inline ge::BlockTpcTensor make_tpc_3d_strided\(",
                 r"inline ge::BlockTpcTensor make_tpc_4d\(",
                 r"void choose_boxes_2d\(uint32_t g0, uint32_t g1, uint32_t& b0, uint32_t& b1,"],
        "struct": r"struct LoadedKernel \{",
        "member": r"static ge::TpcLaunchParams make_tpc_params\(const LoadedKernel& kern,",
        "va_field": "va",
        "size_field": "raw_size",
        "extra": [],
    },
}

CALL_RX = r"(?:self\.)?make_tpc(?:_params)?\(\s*(?:self\.)?"


class ExtractError(Exception):
    pass


def balanced(text: str, open_idx: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(open_idx, len(text)):
        if text[i] == open_ch:
            depth += 1
        elif text[i] == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
    raise ExtractError(f"unbalanced {open_ch}{close_ch} from offset {open_idx}")


def line_of(text: str, idx: int) -> int:
    return text.count("\n", 0, idx) + 1


def find_one(text: str, pattern: str, what: str) -> re.Match[str]:
    m = re.search(pattern, text, re.M)
    if not m:
        raise ExtractError(f"{what}: anchor /{pattern}/ not found")
    return m


def body_open(text: str, start: int) -> int:
    """Index of the '{' opening a definition's body (skips a parameter list with brace defaults)."""
    paren, brace = text.find("(", start), text.index("{", start)
    if 0 <= paren < brace:
        return text.index("{", balanced(text, paren, "(", ")"))
    return brace


def extract_braced(text: str, pattern: str, what: str, semicolon: bool = False) -> str:
    m = find_one(text, pattern, what)
    start = text.rfind("\n", 0, m.start()) + 1
    end = balanced(text, body_open(text, m.start()), "{", "}")
    if semicolon:
        end = text.index(";", end) + 1
    return text[start:end]


def constants_used(snippets: list[str], text: str) -> list[str]:
    """Verbatim constexpr definitions of every k* constant used, dependencies first (DFS post-order)."""
    defs: dict[str, str] = {}
    out: list[str] = []

    def visit(name: str) -> None:
        if name in defs:
            return
        m = re.search(rf"^\s*(?:static\s+)?(?:inline\s+)?constexpr[^;=\n]*\b{name}\s*(?:=|\{{)[^;]*;", text, re.M)
        defs[name] = m.group(0).strip() if m else ""
        if not m:
            return
        for dep in re.findall(r"\bk[A-Z]\w*", defs[name]):
            if dep != name:
                visit(dep)
        out.append(defs[name])

    for n in sorted({n for s in snippets for n in re.findall(r"\bk[A-Z]\w*", s)}):
        visit(n)
    return out


def parse_cases(path: Path) -> list[dict[str, str]]:
    cases: list[dict[str, str]] = []
    cur: dict[str, str] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            cur = {"id": line[1:-1]}
            cases.append(cur)
            continue
        if cur is None or "=" not in line:
            raise ExtractError(f"cases file: stray line {raw!r}")
        key, val = (s.strip() for s in line.split("=", 1))
        cur[key] = (cur[key] + "\n" + val) if key in cur else val
    return cases


def snippet_for(case: dict[str, str], text: str) -> tuple[str, str, int]:
    """(prelude, call, line) for one case."""
    anchor = find_one(text, case["start"], case["id"])
    if anchor.group(0).rstrip().endswith("{"):
        begin = anchor.end()  # anchored on a block header: the snippet is the block body
    else:
        begin = text.rfind("\n", 0, anchor.start()) + 1
    tail = r"\b" if re.search(r"\w$", case["call"]) else ""
    call_rx = re.compile(CALL_RX + re.escape(case["call"]) + tail)
    m = call_rx.search(text, begin)
    if not m or line_of(text, m.start()) - line_of(text, begin) > int(case.get("max_lines", "40")):
        raise ExtractError(f"{case['id']}: call make_tpc*({case['call']} ...) not found near the anchor")
    end = balanced(text, text.index("(", m.start()), "(", ")")
    pre = text[begin:m.start()]
    cut = pre.rfind(";")
    prelude = pre[: cut + 1] if cut >= 0 else ""
    if prelude.count("{") != prelude.count("}"):
        raise ExtractError(f"{case['id']}: prelude has unbalanced braces; move the start anchor")
    return prelude, text[m.start():end], line_of(text, m.start())


def handles_in(snips: list[str]) -> list[str]:
    return sorted({h for s in snips for h in re.findall(r"\bk_[a-z0-9_]+\b", s)})


def render_shim(runner: str, text: str, snips: list[str]) -> str:
    cfg = RUNNERS[runner]
    parts = [f"namespace {cfg['ns']} {{"]
    for c in constants_used(snips, text):
        parts.append(c)
    for pat in cfg["free"]:
        parts.append(extract_braced(text, pat, f"{runner} helper"))
    parts.append(extract_braced(text, cfg["struct"], f"{runner} LoadedKernel", semicolon=True))
    parts.append("struct Shim {")
    parts.append("    Shim& self = *this;")
    for h in handles_in(snips):
        parts.append(f"    LoadedKernel {h}{{}};")
    parts.append(extract_braced(text, cfg["member"], f"{runner} make_tpc"))
    parts.extend(cfg["extra"])
    parts.append("    static uint32_t box0(uint32_t g0, uint32_t g1) { uint32_t b0 = 1u, b1 = 1u;"
                 " choose_boxes_2d(g0, g1, b0, b1, 24u); return b0; }")
    parts.append("    static uint32_t box1(uint32_t g0, uint32_t g1) { uint32_t b0 = 1u, b1 = 1u;"
                 " choose_boxes_2d(g0, g1, b0, b1, 24u); return b1; }")
    parts.append("    void init_kernels() {")
    for i, h in enumerate(handles_in(snips)):
        parts.append(f"        {h}.name = \"{h}\"; {h}.{cfg['va_field']} = 0x100000000ull + {i}ull * 0x20000ull;")
        parts.append(f"        {h}.{cfg['size_field']} = 4096u; {h}.code_hash = 0x9e3779b97f4a7c15ull * {i + 1}ull;")
        parts.append(f"        {h}.small_vlm = ({i} % 3) == 0;")
    parts.append("    }")
    parts.append("    static banz::binders::KernelImage img(const LoadedKernel& k) {")
    parts.append(f"        return banz::binders::KernelImage{{k.{cfg['va_field']}, k.code_hash, k.small_vlm}};")
    parts.append("    }")
    parts.append("};")
    parts.append(f"}} // namespace {cfg['ns']}")
    return "\n".join(parts)


def render_case(case: dict[str, str], prelude: str, call: str, line: int, runner: str) -> str:
    cfg = RUNNERS[runner]
    digest = hashlib.sha256((prelude + call).encode()).hexdigest()[:16]
    env = "\n".join("    " + e.strip() for e in case.get("env", "").split("\n") if e.strip())
    mode = case.get("mode", "typed")
    binder = case.get("binder", "false")
    return f"""namespace {cfg['ns']} {{
// {case['id']}: {cfg['file']}:{line} kernel {case['kernel']} ({mode}), verbatim text sha256 {digest}
struct Case_{case['id']} : Shim {{
{env}
    ge::TpcLaunchParams runner() {{
{prelude}
        return {call};
    }}
    bool binder(ge::TpcLaunchParams& res_, std::string* err_) {{
        return {binder};
    }}
}};
}} // namespace {cfg['ns']}
"""


def render_table(cases: list[dict[str, str]], lines: dict[str, int]) -> str:
    rows = []
    for c in cases:
        ns = RUNNERS[c["runner"]]["ns"]
        typed = "true" if c.get("mode", "typed") == "typed" else "false"
        rows.append(f'    {{"{c["id"]}", "{c["kernel"]}", "{RUNNERS[c["runner"]]["file"]}:{lines[c["id"]]}", {typed}, '
                    f"&run_case<{ns}::Case_{c['id']}>}},")
    return "static const GoldenCase kGoldenCases[] = {\n" + "\n".join(rows) + "\n};\n"


# ---------------------------------------------------------------------------------------------------------
# Arity report: every make_tpc / make_tpc_params call site of both runners against the generated layouts.
# ---------------------------------------------------------------------------------------------------------
TABLE_RX = re.compile(r'&(k_\w+)\s*,\s*(?:"",\s*)?(?:\w+\s*\+\s*)?"/?(\w+)\.o"')
SITE_RX = re.compile(r"\bmake_tpc(?:_params)?\(\s*(?:self\.)?(k_\w+|active_router_kernel\(\))")
LAYOUT_RX = re.compile(r'\{"(\w+)", "[^"]*", "[^"]*",\s*"([^"]*)"\}')


def strip_comments(text: str) -> str:
    """Blank out comments and string bodies, keeping offsets and newlines."""
    def blank(m: re.Match[str]) -> str:
        return re.sub(r"[^\n]", " ", m.group(0))
    return re.sub(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\\n])*"', blank, text, flags=re.S)


def top_items(body: str) -> list[str]:
    items, depth, cur = [], 0, []
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            items.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    return items + ([tail] if tail else [])


def list_len(arg: str) -> int | None:
    arg = arg.strip()
    if not (arg.startswith("{") and arg.endswith("}")):
        return None
    return len(top_items(arg[1:-1]))


def layout_counts(inc_path: Path) -> dict[str, tuple[int, int]]:
    out: dict[str, tuple[int, int]] = {}
    for kernel, args in LAYOUT_RX.findall(inc_path.read_text(encoding="utf-8")):
        kinds = [a.split(":", 1)[0] for a in args.split(",") if a]
        out[kernel] = (kinds.count("T"), len(kinds) - kinds.count("T"))
    return out


def verdict(n_t: int | None, n_s: int | None, lay: tuple[int, int] | None) -> str:
    if lay is None:
        return "NO-LAYOUT"
    if n_t is None or n_s is None:
        return "UNCOUNTED"
    if n_t > lay[0] or n_s > lay[1]:
        return "OVER"
    return "EXACT" if (n_t, n_s) == lay else "TAIL"


def arity_rows(runner: str, raw: str, layouts: dict[str, tuple[int, int]]) -> list[list[str]]:
    text = strip_comments(raw)
    kernels = {h: k for h, k in reversed(TABLE_RX.findall(raw))}
    kernels.setdefault("active_router_kernel()", kernels.get("k_router", ""))
    rows = []
    for m in SITE_RX.finditer(text):
        open_idx = text.index("(", m.start())
        args = top_items(text[open_idx + 1: balanced(text, open_idx, "(", ")") - 1])
        n_t = list_len(args[1]) if len(args) > 1 else None
        n_s = list_len(args[2]) if len(args) > 2 else None
        kernel = kernels.get(m.group(1), "")
        lay = layouts.get(kernel)
        rows.append([runner, str(line_of(text, m.start())), m.group(1), kernel or "?",
                     "" if n_t is None else str(n_t), "" if lay is None else str(lay[0]),
                     "" if n_s is None else str(n_s), "" if lay is None else str(lay[1]), verdict(n_t, n_s, lay)])
    return rows


def write_arity(root: Path, out_path: Path) -> int:
    layouts = layout_counts(root / "engine/src/kernel_arg_layouts.inc")
    rows: list[list[str]] = []
    for r, cfg in RUNNERS.items():
        rows += arity_rows(r, (root / cfg["file"]).read_text(encoding="utf-8", errors="replace"), layouts)
    head = ["runner", "line", "handle", "kernel", "tensors", "layout_tensors", "srfs", "layout_srfs", "verdict"]
    out_path.write_text("\n".join("\t".join(r) for r in [head] + rows) + "\n", encoding="utf-8")
    tally: dict[str, int] = {}
    for r in rows:
        tally[r[-1]] = tally.get(r[-1], 0) + 1
    print(f"arity: {len(rows)} runner launch sites, " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
    for r in rows:
        if r[-1] == "OVER":
            print(f"  FINDING {r[0]} runner line {r[1]}: {r[2]} ({r[3]}) passes {r[4]} tensors / {r[6]} SRFs, "
                  f"the kernel source has {r[5]} / {r[7]}; the binders refuse this form")
    return tally.get("OVER", 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arity", help="also write the per-call-site arity report (TSV) here")
    args = ap.parse_args()
    root = Path(args.root)
    if args.arity:
        write_arity(root, Path(args.arity))  # findings are reported, the runners are not ours to fix
    try:
        cases = parse_cases(Path(args.cases))
        texts = {r: (root / cfg["file"]).read_text(encoding="utf-8", errors="replace") for r, cfg in RUNNERS.items()}
        out: list[str] = ["// Generated by tools/banz_binder_golden_extract.py. Do not edit.\n"]
        bodies: list[str] = []
        snips: dict[str, list[str]] = {r: [] for r in RUNNERS}
        lines: dict[str, int] = {}
        for c in cases:
            prelude, call, line = snippet_for(c, texts[c["runner"]])
            lines[c["id"]] = line
            snips[c["runner"]].append(prelude + call + c.get("env", "") + c.get("binder", ""))
            bodies.append(render_case(c, prelude, call, line, c["runner"]))
        for r in RUNNERS:
            out.append(render_shim(r, texts[r], snips[r]))
        out.extend(bodies)
        out.append(render_table(cases, lines))
    except (ExtractError, KeyError, OSError) as exc:
        print(f"golden extract failed: {exc}", file=sys.stderr)
        return 1
    Path(args.out).write_text("\n".join(out), encoding="utf-8")
    print(f"golden extract: {len(cases)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
