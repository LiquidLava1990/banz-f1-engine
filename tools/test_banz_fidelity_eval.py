#!/usr/bin/env python3
"""Unit and mock-HTTP integration tests for tools/banz_fidelity_eval.py."""

from __future__ import annotations

import json
import math
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

import banz_fidelity_eval as bfe

_PASSKEY_FIND_RE = re.compile(r"BANZ-KEY-[0-9A-F]{8}-\d{4}")

_GOOD_MERGE_INTERVALS = """```python
def merge_intervals(intervals):
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start <= merged[-1][1]:
            if end > merged[-1][1]:
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged
```"""

_GOOD_EDIT_DISTANCE = """```python
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, 1):
        curr = [i]
        for j, ch_b in enumerate(b, 1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]
```"""


def _extract_prompt(payload: dict[str, Any]) -> str:
    """Pull prompt string from either chat or completions request body."""
    if "prompt" in payload:
        return str(payload["prompt"])
    messages = payload.get("messages") or []
    return str(messages[-1].get("content", "")) if messages else ""


def _good_domain_reply(prompt: str) -> str:
    """Return a deterministic correct answer for every Suite A and Suite B prompt."""
    if "merge_intervals" in prompt:
        return _GOOD_MERGE_INTERVALS
    if "edit_distance" in prompt:
        return _GOOD_EDIT_DISTANCE
    if "3*x + 5*y" in prompt:
        return "Solving x + y = 23 and 8x + 4y = 148 gives x = 14, y = 9. FINAL_ANSWER: 87"
    if "mebibytes" in prompt:
        return "2 * 32 * 4 * 128 * 8192 * 2 / 1048576 = 512. FINAL_ANSWER: 512"
    if "gaudi2-prod" in prompt:
        return json.dumps(
            {
                "cluster": "gaudi2-prod",
                "tp_size": 4,
                "kv_dtype": "int4",
                "nodes": [
                    {"rank": 0, "role": "prefill", "hbm_gb": 96},
                    {"rank": 1, "role": "decode", "hbm_gb": 96},
                ],
            }
        )
    if "ttft_ms" in prompt:
        return json.dumps(
            {
                "model": "qwen4-fp8",
                "precision": "fp8_e4m3",
                "passed": True,
                "metrics": {"ttft_ms": 14.2, "tpot_ms": 2.4},
            }
        )
    if "query_cluster_metrics" in prompt:
        return json.dumps(
            {
                "tool": "query_cluster_metrics",
                "arguments": {"card_ids": [0, 1, 2, 3], "metric": "p99_tpot_ms", "window_minutes": 15},
            }
        )
    if "migrate_kv_shard" in prompt:
        return json.dumps(
            {
                "tool": "migrate_kv_shard",
                "arguments": {"source_rank": 3, "target_rank": 1, "max_blocks": 64, "dry_run": True},
            }
        )
    keys = _PASSKEY_FIND_RE.findall(prompt)
    if keys:
        return f"The exact secret passkey is {keys[0]}."
    return "Generic verified response."


def _chat_logprobs_payload(positions: list[dict[str, float]]) -> dict[str, Any]:
    """Build OpenAI `/v1/chat/completions` logprobs block from token distributions."""
    content = []
    for dist in positions:
        ranked = sorted(dist.items(), key=lambda kv: (-kv[1], kv[0]))
        content.append(
            {
                "token": ranked[0][0],
                "logprob": ranked[0][1],
                "top_logprobs": [{"token": tok, "logprob": lp} for tok, lp in ranked],
            }
        )
    return {"content": content}


def _completions_logprobs_payload(positions: list[dict[str, float]]) -> dict[str, Any]:
    """Build OpenAI `/v1/completions` logprobs block from token distributions."""
    tokens = [max(dist, key=lambda k: dist[k]) for dist in positions]
    return {"tokens": tokens, "top_logprobs": positions}


def _make_mock_server(
    handler_fn: Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]],
) -> tuple[ThreadingHTTPServer, str]:
    """Start a localhost ThreadingHTTPServer backed by handler_fn."""

    class _Handler(BaseHTTPRequestHandler):
        def _handle_post(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            status, body = handler_fn(self.path, payload)
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return None

    setattr(_Handler, "do_POST", _Handler._handle_post)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}"


def _build_healthy_handler(
    *,
    logprob_shift: float = 0.0,
    omit_logprobs: bool = False,
    corrupt_niah: bool = False,
    corrupt_code: bool = False,
) -> Callable[[str, dict[str, Any]], tuple[int, dict[str, Any]]]:
    """Create a configurable mock OpenAI endpoint handler for testing pass/fail paths."""
    base_positions = [
        {"Online": -0.08, "Flash": -2.7, "The": -3.8, "Soft": -4.2, "Max": -4.9},
        {" softmax": -0.05, " attention": -3.3, " scaling": -4.1, " reduction": -4.6, " kernel": -5.2},
    ]

    def _handle(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = _extract_prompt(payload)
        text = _good_domain_reply(prompt)
        if corrupt_code and "merge_intervals" in prompt:
            text = "```python\nimport os\ndef merge_intervals(x): return x\n```"
        if corrupt_niah and _PASSKEY_FIND_RE.search(prompt):
            text = "BANZ-KEY-00000000-0000"

        shifted = [
            {
                tok: (lp - logprob_shift if idx == 0 else lp + 0.5 * logprob_shift)
                for idx, (tok, lp) in enumerate(pos.items())
            }
            for pos in base_positions
        ]
        if path == "/v1/completions":
            choice: dict[str, Any] = {"text": text}
            if payload.get("logprobs") and not omit_logprobs:
                choice["logprobs"] = _completions_logprobs_payload(shifted)
            return 200, {"choices": [choice]}

        choice = {"message": {"role": "assistant", "content": text}}
        if payload.get("logprobs") and not omit_logprobs:
            choice["logprobs"] = _chat_logprobs_payload(shifted)
        return 200, {"choices": [choice]}

    return _handle


def test_full_pass_all_three_suites_chat_and_completions(tmp_path: Path) -> None:
    """All three suites pass cleanly over both /v1/chat/completions and /v1/completions."""
    ref_srv, ref_url = _make_mock_server(_build_healthy_handler(logprob_shift=0.0))
    cand_srv, cand_url = _make_mock_server(_build_healthy_handler(logprob_shift=0.01))
    try:
        for mode in ("chat", "completions"):
            out_json = tmp_path / f"report_{mode}.json"
            rc = bfe.main(
                [
                    "--candidate-url",
                    cand_url,
                    "--reference-url",
                    ref_url,
                    "--endpoint",
                    mode,
                    "--suites",
                    "A,B,C",
                    "--niah-lengths",
                    "256,512",
                    "--niah-depths",
                    "0.10,0.50,0.90",
                    "--output-json",
                    str(out_json),
                ]
            )
            assert rc == 0
            report = json.loads(out_json.read_text(encoding="utf-8"))
            assert report["passed"] is True
            assert report["suite_a"]["passed_count"] == 8
            assert report["suite_b"]["passed_count"] == 6
            assert report["suite_c"]["passed"] is True
            assert report["suite_c"]["mean_kl"] < 0.005
            assert math.isclose(report["suite_c"]["top1_agreement"], 1.0, rel_tol=1e-9)
    finally:
        ref_srv.shutdown()
        cand_srv.shutdown()


def test_suite_a_blocks_unsafe_ast_and_wrong_code() -> None:
    """Suite A rejects forbidden imports (AST safety) and wrong answers fail-closed."""
    cand_srv, cand_url = _make_mock_server(_build_healthy_handler(corrupt_code=True))
    try:
        cfg = bfe.EvalConfig(
            candidate=bfe.EndpointConfig(base_url=cand_url, model="fp8"),
            reference=None,
            suites=("A",),
            thresholds=bfe.EvalThresholds(min_domain_accuracy=0.95),
        )
        res = bfe.run_suite_a(cfg)
        assert res.passed is False
        assert res.passed_count == 7
        bad = [c for c in res.cases if c.case_id == "code_merge_intervals"][0]
        assert bad.passed is False
        assert "forbidden AST node" in bad.detail
    finally:
        cand_srv.shutdown()


def test_suite_b_fails_closed_on_wrong_needle_and_scales_to_64k() -> None:
    """Suite B builds real 64K-token prompts and fails closed on wrong passkey."""
    rng_prompt = bfe.build_niah_prompt(4096, 0.5, "BANZ-KEY-ABCD1234-9999", seed=7)
    assert len(rng_prompt) >= 4096 * 4
    assert "BANZ-KEY-ABCD1234-9999" in rng_prompt

    cand_srv, cand_url = _make_mock_server(_build_healthy_handler(corrupt_niah=True))
    try:
        cfg = bfe.EvalConfig(
            candidate=bfe.EndpointConfig(base_url=cand_url, model="fp8"),
            reference=None,
            suites=("B",),
            niah_lengths=(256,),
            niah_depths=(0.10, 0.90),
        )
        res = bfe.run_suite_b(cfg)
        assert res.passed is False
        assert res.passed_count == 0
    finally:
        cand_srv.shutdown()


def test_suite_c_fails_closed_without_reference_or_logprobs() -> None:
    """Suite C refuses silent skip when reference URL or server logprobs are missing."""
    cand_srv, cand_url = _make_mock_server(_build_healthy_handler(omit_logprobs=True))
    ref_srv, ref_url = _make_mock_server(_build_healthy_handler())
    try:
        rc_no_ref = bfe.main(["--candidate-url", cand_url, "--suites", "C"])
        assert rc_no_ref == 1

        rc_no_lp = bfe.main(["--candidate-url", cand_url, "--reference-url", ref_url, "--suites", "C"])
        assert rc_no_lp == 1
    finally:
        cand_srv.shutdown()
        ref_srv.shutdown()


def test_suite_c_detects_high_kl_and_top1_drift() -> None:
    """Suite C fails closed when candidate distribution diverges from reference."""
    ref_srv, ref_url = _make_mock_server(_build_healthy_handler(logprob_shift=0.0))
    cand_srv, cand_url = _make_mock_server(_build_healthy_handler(logprob_shift=3.5))
    try:
        cfg = bfe.EvalConfig(
            candidate=bfe.EndpointConfig(base_url=cand_url, model="broken-fp8"),
            reference=bfe.EndpointConfig(base_url=ref_url, model="bf16"),
            suites=("C",),
        )
        res = bfe.run_suite_c(cfg)
        assert res.passed is False
        assert res.mean_kl > 0.05
        assert res.top1_agreement < 0.90
        assert len(res.failure_reasons) >= 2
    finally:
        ref_srv.shutdown()
        cand_srv.shutdown()


def test_divergence_math_exact_properties() -> None:
    """Verify KL=0 and JS=0 for identical distributions and symmetry of JS."""
    dist_a = {"a": -0.2, "b": -1.8, "c": -3.1, "d": -4.0, "e": -5.0}
    dist_b = {"a": -1.5, "b": -0.4, "c": -2.2, "d": -3.5, "e": -4.8}
    same = bfe.compute_token_divergence(dist_a, dist_a)
    assert math.isclose(same.kl_forward, 0.0, abs_tol=1e-12)
    assert math.isclose(same.js_divergence, 0.0, abs_tol=1e-12)
    assert same.top1_match is True
    assert math.isclose(same.top5_overlap, 1.0, rel_tol=1e-9)

    ab = bfe.compute_token_divergence(dist_a, dist_b)
    ba = bfe.compute_token_divergence(dist_b, dist_a)
    assert ab.kl_forward > 0.0
    assert math.isclose(ab.js_divergence, ba.js_divergence, rel_tol=1e-9)
    assert ab.top1_match is False


def test_cli_rejects_parent_traversal_output_path() -> None:
    """CLI refuses parent-traversal paths when writing JSON reports."""
    cand_srv, cand_url = _make_mock_server(_build_healthy_handler())
    try:
        rc = bfe.main(
            [
                "--candidate-url",
                cand_url,
                "--suites",
                "A",
                "--output-json",
                "../escape_report.json",
            ]
        )
        assert rc == 1
    finally:
        cand_srv.shutdown()


def test_cli_suite_max_tokens_defaults_and_overrides(tmp_path: Path) -> None:
    """Suite A/B max_tokens default to 1024/256, honor CLI overrides, reject <=0, and grade content only."""
    seen_max_tokens: list[int] = []
    base_handler = _build_healthy_handler()

    def _recording_handler(path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        seen_max_tokens.append(int(payload.get("max_tokens", -1)))
        status, body = base_handler(path, payload)
        # Attach reasoning_content alongside final content to verify grading uses message.content ONLY.
        choices = body.get("choices") or []
        if choices and isinstance(choices[0].get("message"), dict):
            choices[0]["message"]["reasoning_content"] = "internal scratchpad BANZ-KEY-DEADBEEF-9999"
        return status, body

    cand_srv, cand_url = _make_mock_server(_recording_handler)
    try:
        # 1) Default CLI flags: Suite A = 1024, Suite B = 256
        out_def = tmp_path / "defaults.json"
        rc_def = bfe.main(
            [
                "--candidate-url",
                cand_url,
                "--suites",
                "A,B",
                "--niah-lengths",
                "256",
                "--niah-depths",
                "0.50",
                "--output-json",
                str(out_def),
            ]
        )
        assert rc_def == 0
        assert seen_max_tokens[:8] == [1024] * 8
        assert seen_max_tokens[8:] == [256]

        # 2) Explicit CLI overrides propagate cleanly
        seen_max_tokens.clear()
        rc_ov = bfe.main(
            [
                "--candidate-url",
                cand_url,
                "--suites",
                "A,B",
                "--niah-lengths",
                "256",
                "--niah-depths",
                "0.50",
                "--suite-a-max-tokens",
                "2048",
                "--suite-b-max-tokens",
                "512",
            ]
        )
        assert rc_ov == 0
        assert seen_max_tokens[:8] == [2048] * 8
        assert seen_max_tokens[8:] == [512]

        # 3) Non-positive max_tokens fail closed
        assert bfe.main(["--candidate-url", cand_url, "--suites", "A", "--suite-a-max-tokens", "0"]) == 1
        assert bfe.main(["--candidate-url", cand_url, "--suites", "B", "--suite-b-max-tokens", "-5"]) == 1
    finally:
        cand_srv.shutdown()


def test_suite_b_ignores_reasoning_content_when_content_empty() -> None:
    """Strict grading must fail if the passkey appears ONLY in reasoning_content and not message.content."""

    def _reasoning_only_handler(_path: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        prompt = payload["messages"][0]["content"]
        match = _PASSKEY_FIND_RE.search(prompt)
        key = match.group(0) if match else ""
        return 200, {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": f"The passkey is {key}",
                    }
                }
            ]
        }

    cand_srv, cand_url = _make_mock_server(_reasoning_only_handler)
    try:
        cfg = bfe.EvalConfig(
            candidate=bfe.EndpointConfig(base_url=cand_url, model="thinking"),
            reference=None,
            suites=("B",),
            niah_lengths=(256,),
            niah_depths=(0.50,),
            suite_b_max_tokens=256,
        )
        res = bfe.run_suite_b(cfg)
        assert res.passed is False
        assert res.passed_count == 0
    finally:
        cand_srv.shutdown()
