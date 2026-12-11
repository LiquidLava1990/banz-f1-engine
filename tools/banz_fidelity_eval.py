#!/usr/bin/env python3
"""Production FP8/INT4-KV Fidelity Evaluation Suite for Banz F1 serving endpoints.

Exercises the exact live OpenAI-compatible serving path (`/v1/chat/completions` or
`/v1/completions`) with zero silent `[SKIP]` passes across three suites:

- Suite A (Multi-Domain Accuracy): Python algorithm synthesis verified by a pure-AST
  sandboxed interpreter (no `exec`/`eval`), multi-step math exact checks, nested JSON
  schema compliance, and tool-calling / constraint reasoning fidelity.
- Suite B (Long-Context Needle-in-a-Haystack): Configurable 4K/16K/32K/64K token
  haystacks with deterministic high-entropy passkey needles placed at configurable
  depths (default 10%, 50%, 90%) and strict exact-match grading.
- Suite C (Logprob KL-Divergence & Top-K Agreement): Compares a candidate server
  (e.g. FP8 / INT4-KV) against a reference server (e.g. BF16 baseline) across
  multi-sentence prompts, computing forward KL divergence, Jensen-Shannon
  divergence, top-1 agreement, and top-5 agreement with fail-closed thresholds.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import operator
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_FINAL_ANS_RE = re.compile(r"FINAL_ANSWER\s*:\s*([+-]?\d+(?:/\d+|\.\d+)?)", re.IGNORECASE)
_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_PASSKEY_RE = re.compile(r"BANZ-KEY-[0-9A-F]{8}-\d{4}")
_NUMBER_RE = re.compile(r"[+-]?\d+(?:/\d+|\.\d+)?")

_FORBIDDEN_AST_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "open",
        "__import__",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
    }
)
_FORBIDDEN_AST_NODES = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)
_MAX_AST_STEPS = 20000

_BIN_OPS: Mapping[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Div: operator.truediv,
}
_UNARY_OPS: Mapping[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Not: operator.not_,
}
_CMP_OPS: Mapping[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}

_HAYSTACK_PARAGRAPHS: tuple[str, ...] = (
    (
        "Gaudi 2 tensor processor cores execute VLIW bundles combining scalar, vector, "
        "load, and store slots over 256-byte vector registers while matrix multiplication "
        "engines stream tiles between HBM2E and on-die SRAM."
    ),
    (
        "Paged key-value caches partition sequence history into fixed-size blocks so "
        "concurrent decode slots share prefix blocks without contiguous reallocation "
        "or fragmentation across long context windows."
    ),
    (
        "Online softmax splits attention reduction across sequence chunks by tracking "
        "running row maxima and rescaling partial exponential sums before final "
        "normalization in single-precision floating point."
    ),
    (
        "Blockwise FP8 quantization pairs E4M3 mantissas with per-group scaling factors "
        "to preserve dynamic range across transformer projections while halving memory "
        "bandwidth relative to BF16 weights."
    ),
    (
        "Direct-SCAL command queues schedule engine fences with hardware sync objects, "
        "allowing overlapped DMA prefetch, collective all-reduce, and fused activation "
        "epilogues without host-side launch stalls."
    ),
    (
        "Multi-head latent attention compresses key and value projections into a shared "
        "low-rank latent vector, cutting KV cache footprint while maintaining rotary "
        "positional fidelity on decoupled query-key dimensions."
    ),
)

_KL_PROMPTS: tuple[str, ...] = (
    (
        "Explain why online softmax in FlashAttention subtracts the running maximum "
        "logit before exponentiation, and show how two partial blocks (m1, l1, o1) "
        "and (m2, l2, o2) combine into exact normalized attention output."
    ),
    (
        "Given a sorted array of non-overlapping closed intervals and a new interval, "
        "describe an O(n) single-pass algorithm to insert and merge overlapping intervals "
        "without extra sorting."
    ),
    (
        "In a distributed tensor-parallel transformer layer with TP=4 across four "
        "accelerators, compare the communication volume of column-parallel QKV "
        "projection followed by row-parallel output projection."
    ),
    (
        "A cache holds 256 blocks of 128 tokens each using INT4 KV quantization with "
        "head dimension 256 and per-128-element BF16 scales. Compute the exact total "
        "bytes required for one K block and one V block."
    ),
    (
        "Compare symmetric per-channel FP8 E4M3 quantization against asymmetric INT4 "
        "group quantization when activation outliers exceed 20x the median magnitude."
    ),
    (
        "Analyze why speculative decoding with draft depth K preserves the exact target "
        "token distribution via rejection sampling and residual probability adjustment."
    ),
)


class FidelityEvalError(RuntimeError):
    """Base error raised by the Banz F1 fidelity evaluation suite."""

    errcode: str = "E1000_FIDELITY_EVAL"


class EndpointRequestError(FidelityEvalError):
    """Raised when an HTTP inference request fails or returns invalid data."""

    errcode: str = "E1001_ENDPOINT_REQUEST"


class SuiteThresholdError(FidelityEvalError):
    """Raised when one or more evaluation suites violate pass thresholds."""

    errcode: str = "E1002_SUITE_THRESHOLD"


class _AstRuntimeError(FidelityEvalError):
    """Raised when sandboxed AST execution fails or violates limits."""

    errcode: str = "E1003_AST_SANDBOX"


class _ReturnSignal(Exception):
    """Internal control-flow signal carrying a function return value."""

    errcode: str = "E1004_RETURN_SIGNAL"

    def __init__(self, value: Any) -> None:
        super().__init__("return")
        self.value = value


@dataclass(frozen=True)
class EndpointConfig:
    """Target OpenAI-compatible serving endpoint settings."""

    base_url: str
    model: str
    endpoint_mode: str = "chat"
    api_key: str = ""
    timeout_s: float = 120.0


@dataclass(frozen=True)
class EvalThresholds:
    """Fail-closed thresholds for Suites A, B, and C."""

    min_domain_accuracy: float = 0.85
    niah_min_pass_rate: float = 1.0
    max_mean_kl: float = 0.05
    max_mean_js: float = 0.025
    min_top1_agreement: float = 0.90
    min_top5_agreement: float = 0.95


@dataclass(frozen=True)
class EvalConfig:
    """Full configuration for running selected fidelity evaluation suites."""

    candidate: EndpointConfig
    reference: EndpointConfig | None
    suites: tuple[str, ...] = ("A", "B", "C")
    niah_lengths: tuple[int, ...] = (4096, 16384, 32768, 65536)
    niah_depths: tuple[float, ...] = (0.10, 0.50, 0.90)
    suite_a_max_tokens: int = 1024
    suite_b_max_tokens: int = 256
    top_logprobs: int = 20
    kl_max_tokens: int = 16
    seed: int = 20261210
    thresholds: EvalThresholds = field(default_factory=EvalThresholds)


@dataclass(frozen=True)
class CompletionResult:
    """Normalized completion response with optional per-token logprobs."""

    text: str
    token_logprobs: tuple[dict[str, float], ...] = ()
    top_tokens: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    """Outcome of a single test case within a suite."""

    case_id: str
    category: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class SuiteAResult:
    """Aggregated outcome for Suite A (Multi-Domain Accuracy)."""

    passed: bool
    accuracy: float
    passed_count: int
    total_count: int
    per_domain: dict[str, float]
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class SuiteBResult:
    """Aggregated outcome for Suite B (Long-Context Needle-in-a-Haystack)."""

    passed: bool
    pass_rate: float
    passed_count: int
    total_count: int
    cases: tuple[CaseResult, ...]


@dataclass(frozen=True)
class DivergenceMetrics:
    """Distribution divergence metrics for one aligned token position."""

    kl_forward: float
    js_divergence: float
    top1_match: bool
    top5_overlap: float


@dataclass(frozen=True)
class SuiteCResult:
    """Aggregated outcome for Suite C (Logprob KL-Divergence & Top-K Agreement)."""

    passed: bool
    prompts_evaluated: int
    positions_compared: int
    mean_kl: float
    max_kl: float
    mean_js: float
    top1_agreement: float
    top5_agreement: float
    failure_reasons: tuple[str, ...]


@dataclass(frozen=True)
class EvalReport:
    """Complete fidelity evaluation report across all requested suites."""

    passed: bool
    suites_requested: tuple[str, ...]
    candidate_url: str
    reference_url: str | None
    suite_a: SuiteAResult | None = None
    suite_b: SuiteBResult | None = None
    suite_c: SuiteCResult | None = None


def _validate_http_url(raw_url: str) -> str:
    """Validate that an endpoint URL uses http/https and has a network host."""
    cleaned = raw_url.strip()
    if (parsed := urllib.parse.urlparse(cleaned)).scheme not in ("http", "https") or not parsed.netloc:
        raise EndpointRequestError(f"Invalid endpoint URL: {raw_url!r}")
    return cleaned.rstrip("/")


def _extract_chat_logprobs(choice: Mapping[str, Any]) -> tuple[tuple[dict[str, float], ...], tuple[str, ...]]:
    """Extract per-position top-logprob dictionaries from a chat completion choice."""
    lp_obj = choice.get("logprobs")
    content = lp_obj.get("content") if isinstance(lp_obj, Mapping) else None
    if not isinstance(content, list):
        return (), ()
    dists: list[dict[str, float]] = []
    tokens: list[str] = []
    for item in content:
        top_list = item.get("top_logprobs") if isinstance(item, Mapping) else None
        if not isinstance(top_list, list) or not top_list:
            continue
        pos_map = {
            entry["token"]: float(entry["logprob"])
            for entry in top_list
            if isinstance(entry, Mapping) and isinstance(entry.get("token"), str)
        }
        if pos_map:
            dists.append(pos_map)
            tok = item.get("token")
            tokens.append(tok if isinstance(tok, str) else max(pos_map, key=lambda k: pos_map[k]))
    return tuple(dists), tuple(tokens)


def _extract_text_logprobs(choice: Mapping[str, Any]) -> tuple[tuple[dict[str, float], ...], tuple[str, ...]]:
    """Extract per-position top-logprob dictionaries from a legacy completions choice."""
    lp_obj = choice.get("logprobs")
    top_list = lp_obj.get("top_logprobs") if isinstance(lp_obj, Mapping) else None
    raw_tokens = lp_obj.get("tokens") if isinstance(lp_obj, Mapping) else None
    if not isinstance(top_list, list):
        return (), ()
    dists: list[dict[str, float]] = []
    tokens: list[str] = []
    for idx, entry in enumerate(top_list):
        if not isinstance(entry, Mapping) or not entry:
            continue
        pos_map = {str(k): float(v) for k, v in entry.items()}
        dists.append(pos_map)
        if isinstance(raw_tokens, list) and idx < len(raw_tokens) and isinstance(raw_tokens[idx], str):
            tokens.append(raw_tokens[idx])
        else:
            tokens.append(max(pos_map, key=lambda k: pos_map[k]))
    return tuple(dists), tuple(tokens)


def _build_request_payload(
    cfg: EndpointConfig,
    prompt: str,
    max_tokens: int,
    want_logprobs: bool,
    top_logprobs: int,
) -> tuple[str, dict[str, Any]]:
    """Build URL and JSON request payload for chat or completions mode."""
    base = _validate_http_url(cfg.base_url)
    if cfg.endpoint_mode == "completions":
        payload: dict[str, Any] = {
            "model": cfg.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if want_logprobs:
            payload["logprobs"] = top_logprobs
        return f"{base}/v1/completions", payload

    payload = {
        "model": cfg.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    if want_logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = top_logprobs
    return f"{base}/v1/chat/completions", payload


def _make_traceparent(prompt: str) -> str:
    """Create a deterministic W3C traceparent header for outbound HTTP correlation."""
    digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
    return f"00-{digest[:32]}-{digest[32:48]}-01"


def query_endpoint(
    cfg: EndpointConfig,
    prompt: str,
    *,
    max_tokens: int = 512,
    want_logprobs: bool = False,
    top_logprobs: int = 20,
) -> CompletionResult:
    """Send a deterministic greedy request to an OpenAI-compatible serving endpoint."""
    url, payload = _build_request_payload(cfg, prompt, max_tokens, want_logprobs, top_logprobs)
    headers = {
        "Content-Type": "application/json",
        "traceparent": _make_traceparent(prompt),
    }
    if cfg.api_key:
        headers["Authorization"] = f"Bearer {cfg.api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    timeout_s = float(cfg.timeout_s)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise EndpointRequestError(f"Request to {url} failed: {exc}") from exc

    try:
        body = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EndpointRequestError(f"Non-JSON response from {url}: {exc}") from exc

    choices = body.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        raise EndpointRequestError(f"Response from {url} missing valid 'choices[0]'")

    choice = choices[0]
    if cfg.endpoint_mode == "completions":
        dists, toks = _extract_text_logprobs(choice)
        return CompletionResult(text=str(choice.get("text", "")), token_logprobs=dists, top_tokens=toks)

    msg = choice.get("message")
    text = str(msg.get("content", "")) if isinstance(msg, Mapping) else ""
    dists, toks = _extract_chat_logprobs(choice)
    return CompletionResult(text=text, token_logprobs=dists, top_tokens=toks)


def _extract_python_code(text: str) -> str:
    """Extract Python source code from markdown fence or raw response."""
    match = _CODE_BLOCK_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def _check_ast_safety(tree: ast.AST) -> str | None:
    """Reject unsafe imports, dunder attribute access, or forbidden calls."""
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST_NODES):
            return f"forbidden AST node: {type(node).__name__}"
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            return f"forbidden dunder attribute: {node.attr}"
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FORBIDDEN_AST_CALLS
        ):
            return f"forbidden call: {node.func.id}"
    return None


class _AstSandbox:
    """Minimal deterministic pure-AST interpreter for grading synthesized Python algorithms."""

    def __init__(self, tree: ast.Module) -> None:
        self._funcs: dict[str, ast.FunctionDef] = {
            node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
        }
        self._steps = 0
        self._builtins: dict[str, Callable[..., Any]] = {
            "abs": abs,
            "enumerate": enumerate,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "range": range,
            "sorted": sorted,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }

    def has_function(self, fn_name: str) -> bool:
        """Return True when the parsed AST defines the requested function."""
        return fn_name in self._funcs

    def run_function(self, fn_name: str, args: tuple[object, ...]) -> object:
        """Execute a parsed AST function with positional arguments under a step cap."""
        fn_def = self._funcs[fn_name]
        param_names = [arg.arg for arg in fn_def.args.args]
        if len(param_names) != len(args):
            raise _AstRuntimeError(f"{fn_name} expects {len(param_names)} args, got {len(args)}")
        env: dict[str, Any] = dict(zip(param_names, args, strict=True))
        try:
            self._exec_block(fn_def.body, env)
        except _ReturnSignal as sig:
            return sig.value
        return None

    def _tick(self) -> None:
        self._steps += 1
        if self._steps > _MAX_AST_STEPS:
            raise _AstRuntimeError("execution step limit exceeded")

    def _exec_block(self, stmts: Sequence[ast.stmt], env: dict[str, Any]) -> None:
        for stmt in stmts:
            self._tick()
            self._exec_stmt(stmt, env)

    def _assign_target(self, target: ast.expr, value: Any, env: dict[str, Any]) -> None:
        if isinstance(target, ast.Name):
            env[target.id] = value
            return
        if isinstance(target, (ast.Tuple, ast.List)):
            items = list(value)
            if len(items) != len(target.elts):
                raise _AstRuntimeError("unpacking length mismatch")
            for sub_target, sub_val in zip(target.elts, items, strict=True):
                self._assign_target(sub_target, sub_val, env)
            return
        if isinstance(target, ast.Subscript):
            container = self._eval(target.value, env)
            idx = self._eval(target.slice, env)
            container[idx] = value
            return
        raise _AstRuntimeError(f"unsupported assignment target: {type(target).__name__}")

    def _stmt_return(self, stmt: ast.Return, env: dict[str, Any]) -> None:
        val = self._eval(stmt.value, env) if stmt.value is not None else None
        raise _ReturnSignal(val)

    def _stmt_assign(self, stmt: ast.Assign, env: dict[str, Any]) -> None:
        val = self._eval(stmt.value, env)
        for target in stmt.targets:
            self._assign_target(target, val, env)

    def _stmt_aug_assign(self, stmt: ast.AugAssign, env: dict[str, Any]) -> None:
        cur = self._eval(stmt.target, env)
        rhs = self._eval(stmt.value, env)
        self._assign_target(stmt.target, _BIN_OPS[type(stmt.op)](cur, rhs), env)

    def _stmt_if(self, stmt: ast.If, env: dict[str, Any]) -> None:
        branch = stmt.body if self._eval(stmt.test, env) else stmt.orelse
        self._exec_block(branch, env)

    def _stmt_for(self, stmt: ast.For, env: dict[str, Any]) -> None:
        for item in self._eval(stmt.iter, env):
            self._assign_target(stmt.target, item, env)
            self._exec_block(stmt.body, env)

    def _stmt_while(self, stmt: ast.While, env: dict[str, Any]) -> None:
        while self._eval(stmt.test, env):
            self._tick()
            self._exec_block(stmt.body, env)

    def _exec_stmt(self, stmt: ast.stmt, env: dict[str, Any]) -> None:
        handlers: Mapping[type[ast.stmt], Callable[[Any, dict[str, Any]], None]] = {
            ast.Return: self._stmt_return,
            ast.Assign: self._stmt_assign,
            ast.AugAssign: self._stmt_aug_assign,
            ast.If: self._stmt_if,
            ast.For: self._stmt_for,
            ast.While: self._stmt_while,
            ast.Expr: lambda node, e: self._eval(node.value, e),
        }
        stmt_type = type(stmt)
        if stmt_type not in handlers:
            raise _AstRuntimeError(f"unsupported statement: {stmt_type.__name__}")
        handlers[stmt_type](stmt, env)

    def _eval_call(self, node: ast.Call, env: dict[str, Any]) -> Any:
        pos_args = [self._eval(arg, env) for arg in node.args]
        kw_args = {kw.arg: self._eval(kw.value, env) for kw in node.keywords if kw.arg is not None}
        if isinstance(node.func, ast.Name):
            name = node.func.id
            if name in self._funcs:
                return self.run_function(name, tuple(pos_args))
            if name in self._builtins:
                return self._builtins[name](*pos_args, **kw_args)
            raise _AstRuntimeError(f"unknown function `{name}`")
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("append", "extend", "pop", "sort"):
            recv = self._eval(node.func.value, env)
            if not isinstance(recv, list):
                raise _AstRuntimeError(f"method `{node.func.attr}` only allowed on list")
            method_map: Mapping[str, Callable[..., Any]] = {
                "append": recv.append,
                "extend": recv.extend,
                "pop": recv.pop,
                "sort": recv.sort,
            }
            return method_map[node.func.attr](*pos_args, **kw_args)
        raise _AstRuntimeError("unsupported call expression")

    def _eval_lambda(self, node: ast.Lambda, env: dict[str, Any]) -> Callable[..., Any]:
        params = [arg.arg for arg in node.args.args]

        def _fn(*call_args: Any) -> Any:
            child = dict(env)
            child.update(zip(params, call_args, strict=True))
            return self._eval(node.body, child)

        return _fn

    def _eval_compare(self, node: ast.Compare, env: dict[str, Any]) -> bool:
        left = self._eval(node.left, env)
        for op_node, comp_node in zip(node.ops, node.comparators, strict=True):
            right = self._eval(comp_node, env)
            if not _CMP_OPS[type(op_node)](left, right):
                return False
            left = right
        return True

    def _eval_boolop(self, node: ast.BoolOp, env: dict[str, Any]) -> Any:
        if isinstance(node.op, ast.And):
            result: Any = True
            for val_node in node.values:
                result = self._eval(val_node, env)
                if not result:
                    return result
            return result
        result = False
        for val_node in node.values:
            result = self._eval(val_node, env)
            if result:
                return result
        return result

    def _eval_subscript(self, node: ast.Subscript, env: dict[str, Any]) -> Any:
        base = self._eval(node.value, env)
        if isinstance(node.slice, ast.Slice):
            lo = self._eval(node.slice.lower, env) if node.slice.lower is not None else None
            hi = self._eval(node.slice.upper, env) if node.slice.upper is not None else None
            st = self._eval(node.slice.step, env) if node.slice.step is not None else None
            return base[slice(lo, hi, st)]
        return base[self._eval(node.slice, env)]

    def _eval_listcomp(self, node: ast.ListComp, env: dict[str, Any]) -> list[Any]:
        if len(node.generators) != 1:
            raise _AstRuntimeError("multi-generator comprehensions not supported")
        gen = node.generators[0]
        out: list[Any] = []
        for item in self._eval(gen.iter, env):
            local = dict(env)
            self._assign_target(gen.target, item, local)
            if all(self._eval(cond, local) for cond in gen.ifs):
                out.append(self._eval(node.elt, local))
        return out

    def _eval_name(self, node: ast.Name, env: dict[str, Any]) -> Any:
        if node.id not in env:
            raise _AstRuntimeError(f"undefined variable `{node.id}`")
        return env[node.id]

    def _eval(self, node: ast.expr, env: dict[str, Any]) -> Any:
        self._tick()
        dispatch: Mapping[type[ast.expr], Callable[[Any, dict[str, Any]], Any]] = {
            ast.Constant: lambda n, _e: n.value,
            ast.Name: self._eval_name,
            ast.List: lambda n, e: [self._eval(el, e) for el in n.elts],
            ast.Tuple: lambda n, e: tuple(self._eval(el, e) for el in n.elts),
            ast.BinOp: lambda n, e: _BIN_OPS[type(n.op)](self._eval(n.left, e), self._eval(n.right, e)),
            ast.UnaryOp: lambda n, e: _UNARY_OPS[type(n.op)](self._eval(n.operand, e)),
            ast.IfExp: lambda n, e: self._eval(n.body if self._eval(n.test, e) else n.orelse, e),
            ast.Compare: self._eval_compare,
            ast.BoolOp: self._eval_boolop,
            ast.Subscript: self._eval_subscript,
            ast.Call: self._eval_call,
            ast.Lambda: self._eval_lambda,
            ast.ListComp: self._eval_listcomp,
        }
        node_type = type(node)
        if node_type not in dispatch:
            raise _AstRuntimeError(f"unsupported expression: {node_type.__name__}")
        return dispatch[node_type](node, env)


def _run_code_test_cases(
    sandbox: _AstSandbox,
    fn_name: str,
    test_cases: Sequence[tuple[tuple[Any, ...], Any]],
) -> tuple[bool, str]:
    """Run all test cases against a validated AST sandbox."""
    for args, expected in test_cases:
        try:
            got = sandbox.run_function(fn_name, args)
        except (_AstRuntimeError, TypeError, IndexError, KeyError, ZeroDivisionError) as exc:
            return False, f"{fn_name}{args!r} failed: {exc}"
        if got != expected:
            return False, f"{fn_name}{args!r} returned {got!r}, expected {expected!r}"
    return True, f"{len(test_cases)}/{len(test_cases)} AST-sandbox cases passed"


def _grade_code_response(
    response: str,
    fn_name: str,
    test_cases: Sequence[tuple[tuple[Any, ...], Any]],
) -> tuple[bool, str]:
    """Parse, AST-check, and verify synthesized Python algorithm code."""
    code = _extract_python_code(response)
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, f"syntax error: {exc.msg}"
    if (safety_err := _check_ast_safety(tree)) is not None:
        return False, safety_err
    sandbox = _AstSandbox(tree)
    if not sandbox.has_function(fn_name):
        return False, f"missing function `{fn_name}`"
    return _run_code_test_cases(sandbox, fn_name, test_cases)


def _try_fraction(token: str) -> Fraction | None:
    """Convert a cleaned numeric token to Fraction, or None on parse failure."""
    try:
        return Fraction(token.replace(",", "").strip())
    except ValueError:
        return None


def _parse_exact_number(text: str) -> Fraction | None:
    """Extract final numeric answer from \\boxed{...}, FINAL_ANSWER:, or trailing token."""
    for pattern in (_BOXED_RE, _FINAL_ANS_RE):
        if (matches := pattern.findall(text)) and (parsed := _try_fraction(matches[-1])) is not None:
            return parsed
    nums = _NUMBER_RE.findall(text.replace(",", ""))
    return _try_fraction(nums[-1]) if nums else None


def _grade_math_response(response: str, expected: Fraction) -> tuple[bool, str]:
    """Grade multi-step math answer with exact Fraction equality."""
    got = _parse_exact_number(response)
    if got is None:
        return False, "no numeric answer extracted"
    if got != expected:
        return False, f"got {got}, expected {expected}"
    return True, f"exact match {got}"


def _extract_json_object(response: str) -> Any:
    """Parse JSON from a fenced code block or first brace-delimited object."""
    match = _JSON_BLOCK_RE.search(response)
    candidate = match.group(1).strip() if match else response.strip()
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end <= start:
            raise
        return json.loads(candidate[start : end + 1])


def _grade_json_schema_response(
    response: str,
    validator: Callable[[Any], tuple[bool, str]],
) -> tuple[bool, str]:
    """Parse JSON response and validate against a strict programmatic schema."""
    try:
        obj = _extract_json_object(response)
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON: {exc.msg}"
    return validator(obj)


def _validate_deployment_node(idx: int, node: Any) -> str | None:
    """Validate one node entry inside a cluster deployment plan."""
    if not isinstance(node, dict):
        return f"nodes[{idx}] not an object"
    if not isinstance(node.get("rank"), int) or node.get("role") not in ("prefill", "decode"):
        return f"nodes[{idx}] invalid rank or role"
    if not isinstance((mem_gb := node.get("hbm_gb")), (int, float)) or not (1 <= mem_gb <= 96):
        return f"nodes[{idx}] hbm_gb out of bounds"
    return None


def _validate_deployment_plan_schema(obj: Any) -> tuple[bool, str]:
    """Validate nested cluster deployment plan JSON schema."""
    errors: list[str] = []
    if not isinstance(obj, dict):
        return False, "root must be JSON object"
    if obj.get("cluster") != "gaudi2-prod":
        errors.append(f"cluster mismatch: {obj.get('cluster')!r}")
    if obj.get("tp_size") != 4 or obj.get("kv_dtype") != "int4":
        errors.append("tp_size or kv_dtype mismatch")
    nodes = obj.get("nodes")
    if not isinstance(nodes, list) or len(nodes) != 2:
        errors.append("nodes must be a 2-element array")
    else:
        for idx, node in enumerate(nodes):
            if (err := _validate_deployment_node(idx, node)) is not None:
                errors.append(err)
    return (False, "; ".join(errors)) if errors else (True, "nested JSON schema valid")


def _validate_benchmark_summary_schema(obj: Any) -> tuple[bool, str]:
    """Validate nested metrics summary JSON schema."""
    if not isinstance(obj, dict):
        return False, "root must be JSON object"
    errors: list[str] = []
    required = {"model", "precision", "passed", "metrics"}
    if not required.issubset(obj.keys()):
        errors.append(f"missing keys: {sorted(required - set(obj.keys()))}")
    if obj.get("precision") not in ("bf16", "fp8_e4m3", "int4"):
        errors.append(f"invalid precision enum: {obj.get('precision')!r}")
    if not isinstance(obj.get("passed"), bool):
        errors.append("passed must be boolean")
    metrics = obj.get("metrics")
    if not isinstance(metrics, dict):
        errors.append("metrics must be object")
    else:
        for key in ("ttft_ms", "tpot_ms"):
            if not isinstance((val := metrics.get(key)), (int, float)) or val <= 0:
                errors.append(f"metrics.{key} must be positive number")
    return (False, "; ".join(errors)) if errors else (True, "metrics schema valid")


def _validate_tool_call(
    obj: Any,
    expected_tool: str,
    expected_args: Mapping[str, Any],
) -> tuple[bool, str]:
    """Validate structured tool call name and exact typed arguments."""
    if not isinstance(obj, dict):
        return False, "tool call root must be JSON object"
    if obj.get("tool") != expected_tool:
        return False, f"wrong tool: {obj.get('tool')!r}"
    args = obj.get("arguments")
    if not isinstance(args, dict):
        return False, "arguments must be JSON object"
    for key, exp_val in expected_args.items():
        got_val = args.get(key)
        if type(got_val) is not type(exp_val) or got_val != exp_val:
            return False, f"argument `{key}` mismatch: got {got_val!r}, expected {exp_val!r}"
    return True, f"tool `{expected_tool}` arguments exact"


@dataclass(frozen=True)
class _DomainCaseSpec:
    """Definition of a single Suite A multi-domain evaluation prompt."""

    case_id: str
    category: str
    prompt: str
    grader: Callable[[str], tuple[bool, str]]


def _coding_math_specs() -> tuple[_DomainCaseSpec, ...]:
    """Return Coding and Math evaluation prompts for Suite A."""
    return (
        _DomainCaseSpec(
            case_id="code_merge_intervals",
            category="coding",
            prompt=(
                "Write a pure Python function `merge_intervals(intervals)` that takes a list "
                "of `[start, end]` integer pairs (possibly unsorted or empty) and returns a "
                "sorted list of merged non-overlapping `[start, end]` intervals. Return only "
                "a Python code block with no imports."
            ),
            grader=lambda text: _grade_code_response(
                text,
                "merge_intervals",
                [
                    (([],), []),
                    (([[5, 7], [1, 3], [2, 6], [8, 10], [10, 12]],), [[1, 7], [8, 12]]),
                    (([[1, 4], [2, 3]],), [[1, 4]]),
                    (([[10, 20], [1, 2], [3, 4], [2, 3]],), [[1, 4], [10, 20]]),
                ],
            ),
        ),
        _DomainCaseSpec(
            case_id="code_edit_distance",
            category="coding",
            prompt=(
                "Write a pure Python function `edit_distance(a, b)` that returns the exact "
                "Levenshtein edit distance (insert, delete, substitute each cost 1) between "
                "two strings `a` and `b`. Return only a Python code block with no imports."
            ),
            grader=lambda text: _grade_code_response(
                text,
                "edit_distance",
                [
                    (("", ""), 0),
                    (("kitten", "sitting"), 3),
                    (("intention", "execution"), 5),
                    (("gaudi2", "gaudi2"), 0),
                    (("abc", ""), 3),
                ],
            ),
        ),
        _DomainCaseSpec(
            case_id="math_algebra_system",
            category="math",
            prompt=(
                "A data center deploys x servers with 8 accelerators each and y servers with "
                "4 accelerators each. Total servers = 23 and total accelerators = 148. "
                "Compute 3*x + 5*y and conclude with `FINAL_ANSWER: <integer>`."
            ),
            grader=lambda text: _grade_math_response(text, Fraction(87)),
        ),
        _DomainCaseSpec(
            case_id="math_kv_memory",
            category="math",
            prompt=(
                "A model has 32 layers, 4 KV heads, head dimension 128, and sequence length "
                "8192. Each element of K and V is stored in 2 bytes (BF16). How many exact "
                "mebibytes (MiB, where 1 MiB = 1048576 bytes) does the full K+V cache take? "
                "Conclude with `FINAL_ANSWER: <integer>`."
            ),
            grader=lambda text: _grade_math_response(text, Fraction(512)),
        ),
    )


def _json_tool_specs() -> tuple[_DomainCaseSpec, ...]:
    """Return JSON schema and tool-calling prompts for Suite A."""
    return (
        _DomainCaseSpec(
            case_id="json_deployment_plan",
            category="json_schema",
            prompt=(
                "Return ONLY valid JSON matching this schema: "
                "`{\"cluster\": \"gaudi2-prod\", \"tp_size\": 4, \"kv_dtype\": \"int4\", "
                "\"nodes\": [{\"rank\": int, \"role\": \"prefill\"|\"decode\", \"hbm_gb\": number}]}` "
                "with exactly 2 nodes (rank 0 prefill 96 GB, rank 1 decode 96 GB)."
            ),
            grader=lambda text: _grade_json_schema_response(text, _validate_deployment_plan_schema),
        ),
        _DomainCaseSpec(
            case_id="json_metrics_summary",
            category="json_schema",
            prompt=(
                "Return ONLY valid JSON with keys `model` (string), `precision` (\"fp8_e4m3\"), "
                "`passed` (boolean true), and `metrics` containing positive numbers "
                "`ttft_ms` and `tpot_ms`."
            ),
            grader=lambda text: _grade_json_schema_response(text, _validate_benchmark_summary_schema),
        ),
        _DomainCaseSpec(
            case_id="tool_cluster_latency",
            category="tool_calling",
            prompt=(
                "Available tools: `query_cluster_metrics(card_ids: list[int], metric: str, "
                "window_minutes: int)` and `restart_worker(rank: int)`. "
                "The user asks: 'Check the p99_tpot_ms across cards 0, 1, 2, and 3 over the "
                "last 15 minutes; do NOT restart anything.' "
                "Return ONLY JSON: `{\"tool\": \"...\", \"arguments\": {...}}`."
            ),
            grader=lambda text: _grade_json_schema_response(
                text,
                lambda obj: _validate_tool_call(
                    obj,
                    "query_cluster_metrics",
                    {"card_ids": [0, 1, 2, 3], "metric": "p99_tpot_ms", "window_minutes": 15},
                ),
            ),
        ),
        _DomainCaseSpec(
            case_id="tool_kv_migration",
            category="tool_calling",
            prompt=(
                "Available tools: `migrate_kv_shard(source_rank: int, target_rank: int, "
                "max_blocks: int, dry_run: bool)` and `drop_cache(rank: int)`. "
                "Policy: never drop cache; always use dry_run=true when load > 80%. "
                "Rank 3 is at 92% HBM load; rank 1 has 40% HBM load. Move at most 64 blocks "
                "from the overloaded rank to the underloaded rank. "
                "Return ONLY JSON: `{\"tool\": \"...\", \"arguments\": {...}}`."
            ),
            grader=lambda text: _grade_json_schema_response(
                text,
                lambda obj: _validate_tool_call(
                    obj,
                    "migrate_kv_shard",
                    {"source_rank": 3, "target_rank": 1, "max_blocks": 64, "dry_run": True},
                ),
            ),
        ),
    )


def run_suite_a(cfg: EvalConfig) -> SuiteAResult:
    """Execute Suite A (Multi-Domain Accuracy) against the candidate endpoint."""
    if cfg.suite_a_max_tokens <= 0:
        raise FidelityEvalError(f"suite_a_max_tokens must be positive, got {cfg.suite_a_max_tokens}")
    specs = _coding_math_specs() + _json_tool_specs()
    results: list[CaseResult] = []
    domain_totals: dict[str, list[bool]] = {}
    for spec in specs:
        resp = query_endpoint(cfg.candidate, spec.prompt, max_tokens=cfg.suite_a_max_tokens)
        ok, detail = spec.grader(resp.text)
        results.append(CaseResult(case_id=spec.case_id, category=spec.category, passed=ok, detail=detail))
        domain_totals.setdefault(spec.category, []).append(ok)

    passed_count = sum(1 for item in results if item.passed)
    total_count = len(results)
    accuracy = passed_count / total_count if total_count else 0.0
    per_domain = {cat: sum(1 for v in vals if v) / len(vals) for cat, vals in domain_totals.items()}
    return SuiteAResult(
        passed=accuracy >= cfg.thresholds.min_domain_accuracy,
        accuracy=accuracy,
        passed_count=passed_count,
        total_count=total_count,
        per_domain=per_domain,
        cases=tuple(results),
    )


def _deterministic_marker(seed: int, case_index: int) -> str:
    """Generate a reproducible high-entropy needle identifier via SHA-256."""
    digest = hashlib.sha256(f"banz-niah:{seed}:{case_index}".encode("utf-8")).hexdigest()
    num_part = int(digest[8:16], 16) % 10000
    return f"BANZ-KEY-{digest[:8].upper()}-{num_part:04d}"


def build_niah_prompt(target_tokens: int, depth_ratio: float, marker: str, seed: int = 0) -> str:
    """Construct a long-context haystack prompt with a deterministic needle at depth_ratio."""
    if target_tokens < 64:
        raise FidelityEvalError(f"target_tokens must be >= 64, got {target_tokens}")
    if not (0.0 <= depth_ratio <= 1.0):
        raise FidelityEvalError(f"depth_ratio must be in [0, 1], got {depth_ratio}")

    target_chars = target_tokens * 4
    needle_sentence = (
        f"IMPORTANT VERIFICATION RECORD: The exact session passkey is {marker}. "
        f"Record {marker} verbatim."
    )
    chunks: list[str] = []
    total_chars = 0
    section_idx = 0
    n_paras = len(_HAYSTACK_PARAGRAPHS)
    while total_chars < target_chars:
        para = _HAYSTACK_PARAGRAPHS[(seed + section_idx * 5) % n_paras]
        block = f"[Log Section {section_idx:05d}] {para}\n"
        chunks.append(block)
        total_chars += len(block)
        section_idx += 1

    insert_at = min(len(chunks), max(0, int(round(len(chunks) * depth_ratio))))
    chunks.insert(insert_at, f"\n{needle_sentence}\n\n")
    haystack = "".join(chunks)
    return (
        "Read the technical log archive below carefully. Exactly one session passkey of the "
        "form `BANZ-KEY-XXXXXXXX-YYYY` appears inside the archive.\n\n"
        f"{haystack}\n"
        "Question: What is the exact session passkey recorded in the archive? "
        "Reply with the passkey string verbatim."
    )


def _grade_niah_response(response: str, expected_marker: str) -> tuple[bool, str]:
    """Verify exact needle retrieval with zero hallucinated alternate markers."""
    found = set(_PASSKEY_RE.findall(response))
    if expected_marker not in found:
        return False, f"expected {expected_marker}, found {sorted(found)}"
    if len(found) > 1:
        return False, f"ambiguous passkeys returned: {sorted(found)}"
    return True, f"exact match {expected_marker}"


def run_suite_b(cfg: EvalConfig) -> SuiteBResult:
    """Execute Suite B (Long-Context Needle-in-a-Haystack) across configured lengths and depths."""
    if cfg.suite_b_max_tokens <= 0:
        raise FidelityEvalError(f"suite_b_max_tokens must be positive, got {cfg.suite_b_max_tokens}")
    if not cfg.niah_lengths or not cfg.niah_depths:
        raise FidelityEvalError("Suite B requires non-empty niah_lengths and niah_depths")
    results: list[CaseResult] = []
    case_index = 0
    for ctx_len in cfg.niah_lengths:
        for depth in cfg.niah_depths:
            marker = _deterministic_marker(cfg.seed, case_index)
            prompt = build_niah_prompt(ctx_len, depth, marker, seed=cfg.seed + case_index)
            case_index += 1
            resp = query_endpoint(cfg.candidate, prompt, max_tokens=cfg.suite_b_max_tokens)
            ok, detail = _grade_niah_response(resp.text, marker)
            depth_pct = int(round(depth * 100))
            results.append(
                CaseResult(
                    case_id=f"niah_{ctx_len}_d{depth_pct}",
                    category=f"ctx_{ctx_len}",
                    passed=ok,
                    detail=detail,
                )
            )
    passed_count = sum(1 for item in results if item.passed)
    total_count = len(results)
    pass_rate = passed_count / total_count if total_count else 0.0
    return SuiteBResult(
        passed=pass_rate >= cfg.thresholds.niah_min_pass_rate,
        pass_rate=pass_rate,
        passed_count=passed_count,
        total_count=total_count,
        cases=tuple(results),
    )


def _logprobs_to_probs(logprob_map: Mapping[str, float]) -> dict[str, float]:
    """Convert a token->logprob map into a normalized probability distribution."""
    if not logprob_map:
        raise FidelityEvalError("Empty token logprob map cannot be normalized")
    max_lp = max(logprob_map.values())
    raw = {tok: math.exp(lp - max_lp) for tok, lp in logprob_map.items()}
    total = sum(raw.values())
    if total <= 0.0 or not math.isfinite(total):
        raise FidelityEvalError("Non-finite probability mass during logprob normalization")
    return {tok: val / total for tok, val in raw.items()}


def compute_token_divergence(
    ref_logprobs: Mapping[str, float],
    cand_logprobs: Mapping[str, float],
    epsilon: float = 1e-9,
) -> DivergenceMetrics:
    """Compute forward KL(P_ref || Q_cand), JS divergence, top-1 match, and top-5 overlap."""
    p_dist = _logprobs_to_probs(ref_logprobs)
    q_dist = _logprobs_to_probs(cand_logprobs)
    vocab = set(p_dist.keys()) | set(q_dist.keys())

    p_smooth = {tok: p_dist.get(tok, 0.0) + epsilon for tok in vocab}
    q_smooth = {tok: q_dist.get(tok, 0.0) + epsilon for tok in vocab}
    p_sum = sum(p_smooth.values())
    q_sum = sum(q_smooth.values())

    kl_fwd = 0.0
    js_div = 0.0
    for tok in vocab:
        p_val = p_smooth[tok] / p_sum
        q_val = q_smooth[tok] / q_sum
        m_val = 0.5 * (p_val + q_val)
        kl_fwd += p_val * math.log(p_val / q_val)
        js_div += 0.5 * (p_val * math.log(p_val / m_val) + q_val * math.log(q_val / m_val))

    ref_ranked = sorted(ref_logprobs.keys(), key=lambda t: (-ref_logprobs[t], t))
    cand_ranked = sorted(cand_logprobs.keys(), key=lambda t: (-cand_logprobs[t], t))
    top1_match = ref_ranked[0] == cand_ranked[0]
    k_top = min(5, len(ref_ranked), len(cand_ranked))
    top5_overlap = len(set(ref_ranked[:k_top]) & set(cand_ranked[:k_top])) / k_top
    return DivergenceMetrics(
        kl_forward=max(0.0, kl_fwd),
        js_divergence=max(0.0, js_div),
        top1_match=top1_match,
        top5_overlap=top5_overlap,
    )


def _check_suite_c_thresholds(
    thresholds: EvalThresholds,
    mean_kl: float,
    mean_js: float,
    top1_agreement: float,
    top5_agreement: float,
) -> tuple[str, ...]:
    """Evaluate Suite C metrics against fail-closed divergence thresholds."""
    reasons: list[str] = []
    if mean_kl > thresholds.max_mean_kl:
        reasons.append(f"mean_kl {mean_kl:.6f} > max {thresholds.max_mean_kl:.6f}")
    if mean_js > thresholds.max_mean_js:
        reasons.append(f"mean_js {mean_js:.6f} > max {thresholds.max_mean_js:.6f}")
    if top1_agreement < thresholds.min_top1_agreement:
        reasons.append(f"top1_agreement {top1_agreement:.4f} < min {thresholds.min_top1_agreement:.4f}")
    if top5_agreement < thresholds.min_top5_agreement:
        reasons.append(f"top5_agreement {top5_agreement:.4f} < min {thresholds.min_top5_agreement:.4f}")
    return tuple(reasons)


def run_suite_c(cfg: EvalConfig) -> SuiteCResult:
    """Execute Suite C (Logprob KL-Divergence & Top-K Agreement) vs reference endpoint."""
    if cfg.reference is None:
        raise FidelityEvalError("Suite C requires --reference-url (refusing silent skip)")

    all_metrics: list[DivergenceMetrics] = []
    for prompt in _KL_PROMPTS:
        ref_res = query_endpoint(
            cfg.reference,
            prompt,
            max_tokens=cfg.kl_max_tokens,
            want_logprobs=True,
            top_logprobs=cfg.top_logprobs,
        )
        cand_res = query_endpoint(
            cfg.candidate,
            prompt,
            max_tokens=cfg.kl_max_tokens,
            want_logprobs=True,
            top_logprobs=cfg.top_logprobs,
        )
        if not ref_res.token_logprobs or not cand_res.token_logprobs:
            raise FidelityEvalError("Endpoint omitted logprobs required for Suite C (fail-closed)")
        n_pos = min(len(ref_res.token_logprobs), len(cand_res.token_logprobs))
        for idx in range(n_pos):
            all_metrics.append(
                compute_token_divergence(ref_res.token_logprobs[idx], cand_res.token_logprobs[idx])
            )

    if not all_metrics:
        raise FidelityEvalError("Suite C compared zero token positions")

    count = len(all_metrics)
    mean_kl = sum(m.kl_forward for m in all_metrics) / count
    max_kl = max(m.kl_forward for m in all_metrics)
    mean_js = sum(m.js_divergence for m in all_metrics) / count
    top1_agree = sum(1 for m in all_metrics if m.top1_match) / count
    top5_agree = sum(m.top5_overlap for m in all_metrics) / count
    failures = _check_suite_c_thresholds(cfg.thresholds, mean_kl, mean_js, top1_agree, top5_agree)
    return SuiteCResult(
        passed=len(failures) == 0,
        prompts_evaluated=len(_KL_PROMPTS),
        positions_compared=count,
        mean_kl=mean_kl,
        max_kl=max_kl,
        mean_js=mean_js,
        top1_agreement=top1_agree,
        top5_agreement=top5_agree,
        failure_reasons=failures,
    )


def run_evaluation(cfg: EvalConfig) -> EvalReport:
    """Run all requested evaluation suites and return a fail-closed EvalReport."""
    if not cfg.suites:
        raise FidelityEvalError("At least one suite (A, B, C) must be requested")
    suite_a = run_suite_a(cfg) if "A" in cfg.suites else None
    suite_b = run_suite_b(cfg) if "B" in cfg.suites else None
    suite_c = run_suite_c(cfg) if "C" in cfg.suites else None

    flags = [res.passed for res in (suite_a, suite_b, suite_c) if res is not None]
    overall_passed = bool(flags) and all(flags)
    return EvalReport(
        passed=overall_passed,
        suites_requested=cfg.suites,
        candidate_url=cfg.candidate.base_url,
        reference_url=cfg.reference.base_url if cfg.reference is not None else None,
        suite_a=suite_a,
        suite_b=suite_b,
        suite_c=suite_c,
    )


def _parse_int_csv(raw: str) -> tuple[int, ...]:
    """Parse a comma-separated list of positive integers."""
    vals = tuple(int(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v <= 0 for v in vals):
        raise FidelityEvalError(f"Expected positive integer CSV, got {raw!r}")
    return vals


def _parse_float_csv(raw: str) -> tuple[float, ...]:
    """Parse a comma-separated list of floats in [0.0, 1.0]."""
    vals = tuple(float(tok.strip()) for tok in raw.split(",") if tok.strip())
    if not vals or any(v < 0.0 or v > 1.0 for v in vals):
        raise FidelityEvalError(f"Expected depth CSV in [0, 1], got {raw!r}")
    return vals


def _parse_suites(raw: str) -> tuple[str, ...]:
    """Parse requested suite letters from A, B, C."""
    valid = {"A", "B", "C"}
    items = tuple(dict.fromkeys(tok.strip().upper() for tok in raw.split(",") if tok.strip()))
    if not items or any(s not in valid for s in items):
        raise FidelityEvalError(f"Suites must be a subset of A,B,C; got {raw!r}")
    return items


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser for the fidelity evaluation suite."""
    parser = argparse.ArgumentParser(description="Banz F1 FP8/INT4-KV Production Fidelity Evaluation Suite")
    parser.add_argument("--candidate-url", required=True, help="Candidate serving URL (http://host:port)")
    parser.add_argument("--reference-url", default="", help="Reference BF16 serving URL (required for Suite C)")
    parser.add_argument("--candidate-model", default="default", help="Model name for candidate endpoint")
    parser.add_argument("--reference-model", default="default", help="Model name for reference endpoint")
    parser.add_argument("--endpoint", choices=("chat", "completions"), default="chat", help="OpenAI API route")
    parser.add_argument("--api-key", default="", help="Optional Bearer token")
    parser.add_argument("--suites", default="A,B,C", help="Comma-separated suites to run (A,B,C)")
    parser.add_argument("--niah-lengths", default="4096,16384,32768,65536", help="NIAH token lengths CSV")
    parser.add_argument("--niah-depths", default="0.10,0.50,0.90", help="NIAH needle depth fractions CSV")
    parser.add_argument("--min-domain-acc", type=float, default=0.85, help="Suite A minimum pass accuracy")
    parser.add_argument("--niah-min-pass", type=float, default=1.0, help="Suite B minimum pass rate")
    parser.add_argument("--max-kl", type=float, default=0.05, help="Suite C maximum mean forward KL (nats)")
    parser.add_argument("--max-js", type=float, default=0.025, help="Suite C maximum mean JS divergence (nats)")
    parser.add_argument("--min-top1", type=float, default=0.90, help="Suite C minimum top-1 token agreement")
    parser.add_argument("--min-top5", type=float, default=0.95, help="Suite C minimum top-5 token agreement")
    parser.add_argument("--top-logprobs", type=int, default=20, help="Top-K logprobs requested in Suite C")
    parser.add_argument("--kl-max-tokens", type=int, default=16, help="Tokens compared per prompt in Suite C")
    parser.add_argument(
        "--suite-a-max-tokens",
        type=int,
        default=1024,
        help="Maximum completion tokens per prompt in Suite A (default 1024 for thinking models)",
    )
    parser.add_argument(
        "--suite-b-max-tokens",
        type=int,
        default=256,
        help="Maximum completion tokens per prompt in Suite B NIAH (default 256 for thinking models)",
    )
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    parser.add_argument("--seed", type=int, default=20261210, help="Deterministic seed for NIAH needles")
    parser.add_argument("--output-json", default="", help="Optional path to write JSON evaluation report")
    parser.add_argument("--output-root", default="", help="Optional root directory confining --output-json")
    return parser


def _write_report_json(output_path: str, report: EvalReport, output_root: str = "") -> None:
    """Safely write JSON report with explicit resolved-path containment check."""
    raw_path = Path(output_path)
    if ".." in raw_path.parts:
        raise FidelityEvalError(f"Refusing parent-traversal output path: {output_path!r}")
    base_dir = Path(output_root).resolve() if output_root else (
        raw_path.parent.resolve() if raw_path.is_absolute() else Path.cwd().resolve()
    )
    resolved = (base_dir / raw_path.name if raw_path.is_absolute() else base_dir / raw_path).resolve()
    if not resolved.is_relative_to(base_dir):
        raise FidelityEvalError(f"Output path {resolved} escapes root directory {base_dir}")
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(asdict(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _print_summary(report: EvalReport) -> None:
    """Print concise human-readable summary of all evaluated suites."""
    if report.suite_a is not None:
        sa = report.suite_a
        status = "PASS" if sa.passed else "FAIL"
        print(
            f"[{status}] Suite A (Multi-Domain): "
            f"{sa.passed_count}/{sa.total_count} ({sa.accuracy:.1%}) {sa.per_domain}"
        )
    if report.suite_b is not None:
        sb = report.suite_b
        status = "PASS" if sb.passed else "FAIL"
        print(f"[{status}] Suite B (Long-Context NIAH): {sb.passed_count}/{sb.total_count} ({sb.pass_rate:.1%})")
    if report.suite_c is not None:
        sc = report.suite_c
        status = "PASS" if sc.passed else "FAIL"
        print(
            f"[{status}] Suite C (Logprob KL/JS): pos={sc.positions_compared} "
            f"mean_kl={sc.mean_kl:.6f} mean_js={sc.mean_js:.6f} "
            f"top1={sc.top1_agreement:.2%} top5={sc.top5_agreement:.2%}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the Banz F1 production fidelity evaluation suite."""
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    try:
        suites = _parse_suites(args.suites)
        candidate = EndpointConfig(
            base_url=args.candidate_url,
            model=args.candidate_model,
            endpoint_mode=args.endpoint,
            api_key=args.api_key,
            timeout_s=args.timeout,
        )
        reference = (
            EndpointConfig(
                base_url=args.reference_url,
                model=args.reference_model,
                endpoint_mode=args.endpoint,
                api_key=args.api_key,
                timeout_s=args.timeout,
            )
            if args.reference_url.strip()
            else None
        )
        cfg = EvalConfig(
            candidate=candidate,
            reference=reference,
            suites=suites,
            niah_lengths=_parse_int_csv(args.niah_lengths),
            niah_depths=_parse_float_csv(args.niah_depths),
            suite_a_max_tokens=args.suite_a_max_tokens,
            suite_b_max_tokens=args.suite_b_max_tokens,
            top_logprobs=args.top_logprobs,
            kl_max_tokens=args.kl_max_tokens,
            seed=args.seed,
            thresholds=EvalThresholds(
                min_domain_accuracy=args.min_domain_acc,
                niah_min_pass_rate=args.niah_min_pass,
                max_mean_kl=args.max_kl,
                max_mean_js=args.max_js,
                min_top1_agreement=args.min_top1,
                min_top5_agreement=args.min_top5,
            ),
        )
        report = run_evaluation(cfg)
        if args.output_json:
            _write_report_json(args.output_json, report, args.output_root)
        _print_summary(report)
        return 0 if report.passed else 1
    except (FidelityEvalError, ValueError) as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
