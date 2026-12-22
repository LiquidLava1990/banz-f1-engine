#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive unit & live localhost multi-backend SSE tests for `banz_dp4_router.py`
plus live subprocess `--binary` verification tests for `check_default_profile.py` (P0-2).

Run with R47 scratch basetemp, e.g.:
  pytest tools/test_dp4_router.py --basetemp="C:/AI Test/Gemini Test/Temporary/p7_dp4_test"
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import socket
import stat
import sys
import time
from pathlib import Path
from typing import Any

import pytest

TOOLS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

import banz_dp4_router as dp4
import check_default_profile as cdp


# ---------------------------------------------------------------------------
# Pure unit tests: prefix hashing, URL validation, LRU/TTL, sticky vs spill
# ---------------------------------------------------------------------------


def test_prefix_hash_openai_and_anthropic_multiturn_stability():
    # OpenAI Turn 1 vs Turn 2 share the exact same prefix key (system + tools + first user turn).
    t1_oai = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "messages": [
                {"role": "system", "content": "You are a helpful   Gaudi engineer."},
                {"role": "user", "content": "Explain mHC residual streams."},
            ],
        }
    ).encode("utf-8")
    t2_oai = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "tools": [{"type": "function", "function": {"name": "Bash"}}],
            "messages": [
                {"role": "system", "content": "You are a helpful Gaudi engineer."},
                {"role": "user", "content": "Explain mHC residual streams."},
                {"role": "assistant", "content": "mHC expands residual width by 4x..."},
                {"role": "user", "content": "Now write a kernel."},
            ],
        }
    ).encode("utf-8")
    t_diff_oai = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": "Different prompt."},
                {"role": "user", "content": "Explain mHC residual streams."},
            ],
        }
    ).encode("utf-8")
    h1 = dp4.extract_prefix_hash(t1_oai, 4096)
    h2 = dp4.extract_prefix_hash(t2_oai, 4096)
    hd = dp4.extract_prefix_hash(t_diff_oai, 4096)
    assert h1 is not None and h1 == h2 and h1 != hd

    # Anthropic block-list system & content match normalized string form across turns.
    t1_anth = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": [{"type": "text", "text": "Always think carefully."}],
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "Compute 17 * 6."}]}
            ],
        }
    ).encode("utf-8")
    t2_anth = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": "Always think carefully.",
            "messages": [
                {"role": "user", "content": "Compute 17 * 6."},
                {"role": "assistant", "content": "102"},
                {"role": "user", "content": "Multiply by 2."},
            ],
        }
    ).encode("utf-8")
    assert dp4.extract_prefix_hash(t1_anth, 4096) == dp4.extract_prefix_hash(t2_anth, 4096)

    # Empty / non-JSON / promptless / overly nested bodies return None cleanly (P2-8).
    assert dp4.extract_prefix_hash(b"", 4096) is None
    assert dp4.extract_prefix_hash(b"not-json", 4096) is None
    assert dp4.extract_prefix_hash(b'{"model":"x"}', 4096) is None
    deep_json = (b"[" * 2500) + (b"]" * 2500)
    assert dp4.extract_prefix_hash(deep_json, 4096) is None


def test_p1_1_large_20kb_claude_code_system_prompt_distinct_sessions_and_affinity():
    """Opus #44d P1-1: 20 KB identical system prompt + different first user turns MUST NOT collide."""
    sys_20k = ("You are Claude Code running on Banz F1 Gaudi 2. " * 450)[:20480]
    assert len(sys_20k) == 20480
    tools = [{"name": "Bash"}, {"name": "Read"}, {"name": "Edit"}, {"name": "Grep"}]

    sess_a_t1 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": sys_20k,
            "tools": tools,
            "messages": [{"role": "user", "content": "Refactor the WY prefill kernel."}],
        }
    ).encode("utf-8")
    sess_a_t2 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": sys_20k,
            "tools": tools,
            "messages": [
                {"role": "user", "content": "Refactor the WY prefill kernel."},
                {"role": "assistant", "content": "Checking chunk size 16..."},
                {"role": "user", "content": "Now run the selftest."},
            ],
        }
    ).encode("utf-8")
    sess_b_t1 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": sys_20k,
            "tools": tools,
            "messages": [{"role": "user", "content": "Write Prometheus alerts for DP4 router."}],
        }
    ).encode("utf-8")
    sys_20k_tail_diff = sys_20k[:-16] + "TAIL_DIFFERENT!!"
    sess_c_t1 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "system": sys_20k_tail_diff,
            "tools": tools,
            "messages": [{"role": "user", "content": "Refactor the WY prefill kernel."}],
        }
    ).encode("utf-8")

    # Even with max_prefix_bytes=4096, each section has its own independent cap.
    ha1 = dp4.extract_prefix_hash(sess_a_t1, 4096)
    ha2 = dp4.extract_prefix_hash(sess_a_t2, 4096)
    hb1 = dp4.extract_prefix_hash(sess_b_t1, 4096)
    hc1 = dp4.extract_prefix_hash(sess_c_t1, 4096)
    assert ha1 is not None
    assert ha1 == ha2, "multi-turn follow-up of session A must preserve prefix key"
    assert ha1 != hb1, "20 KB system prompt must NOT collapse different first user turns!"
    assert ha1 != hc1, "20 KB system prompt differing near byte 20480 must produce distinct key!"

    # Verify independent card affinity in Dp4RouterState.
    st = dp4.Dp4RouterState(
        dp4.RouterConfig(
            backends=(
                "http://127.0.0.1:18284",
                "http://127.0.0.1:18285",
                "http://127.0.0.1:18286",
                "http://127.0.0.1:18287",
            ),
            initial_healthy=True,
        )
    )
    ba, hit_a1 = st.acquire_backend(ha1)
    assert not hit_a1
    st.record_prefix(ha1, ba.index)
    st.release_backend(ba)

    bb, hit_b1 = st.acquire_backend(hb1)
    assert not hit_b1 and bb.index != ba.index, "session B must land on an independent card"
    st.record_prefix(hb1, bb.index)
    st.release_backend(bb)

    ba2, hit_a2 = st.acquire_backend(ha2)
    bb2, hit_b2 = st.acquire_backend(hb1)
    assert hit_a2 and ba2.index == ba.index
    assert hit_b2 and bb2.index == bb.index
    st.release_backend(ba2)
    st.release_backend(bb2)


def test_p1_3_claude_code_20kb_system_reminder_block_in_first_user_turn():
    """Opus #44d-2 P1-3: 20 KB `<system-reminder>` block 0 in first user turn MUST NOT collide."""
    sys_20k = ("You are Claude Code on Intel Gaudi 2 Banz F1. " * 460)[:20480]
    reminder_20k = (
        "<system-reminder>\n"
        + ("CLAUDE.md + MEMORY.md + skills shared project context line.\n" * 350)
        + "</system-reminder>"
    )
    assert len(reminder_20k.encode("utf-8")) > 20000
    tools = [{"name": "Bash"}, {"name": "Read"}, {"name": "Edit"}, {"name": "Grep"}]

    def _make_req(prompt_text: str, extra_turns: list[dict] | None = None) -> bytes:
        msgs: list[dict] = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": reminder_20k},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        if extra_turns:
            msgs.extend(extra_turns)
        return json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "system": [{"type": "text", "text": sys_20k}],
                "tools": tools,
                "messages": msgs,
            }
        ).encode("utf-8")

    sess_a_t1 = _make_req("Optimize Qwen4 MoE FP8 MAC fusion on TPC.")
    sess_a_t3 = _make_req(
        "Optimize Qwen4 MoE FP8 MAC fusion on TPC.",
        extra_turns=[
            {"role": "assistant", "content": "Inspecting prmoe_f8mac..."},
            {"role": "user", "content": "Benchmark C=16 now."},
            {"role": "assistant", "content": "Running harness..."},
            {"role": "user", "content": "Report decode tok/s."},
        ],
    )
    sess_b_t1 = _make_req("Audit DP4 router chunked deadline and Prometheus metrics.")
    sess_b_t2 = _make_req(
        "Audit DP4 router chunked deadline and Prometheus metrics.",
        extra_turns=[
            {"role": "assistant", "content": "Reading tools/banz_dp4_router.py..."},
            {"role": "user", "content": "Add unit tests for 408 and 431."},
        ],
    )

    # Default 1 MiB cap hashes the full multi-block first user turn.
    ha1 = dp4.extract_prefix_hash(sess_a_t1)
    ha3 = dp4.extract_prefix_hash(sess_a_t3)
    hb1 = dp4.extract_prefix_hash(sess_b_t1)
    hb2 = dp4.extract_prefix_hash(sess_b_t2)
    assert ha1 is not None and hb1 is not None
    assert ha1 != hb1, "20 KB <system-reminder> block 0 must NOT collapse distinct prompts!"
    assert ha1 == ha3, "session A turn-3 must preserve its prefix key"
    assert hb1 == hb2, "session B turn-2 must preserve its prefix key"

    # Even with a tiny explicit 4096 B cap, the 4 KiB rolling tail hash still separates them!
    ha_small = dp4.extract_prefix_hash(sess_a_t1, 4096)
    hb_small = dp4.extract_prefix_hash(sess_b_t1, 4096)
    assert ha_small is not None and hb_small is not None and ha_small != hb_small

    # Independent card affinity + true stickiness on Turn-N (checked twice so RR cannot fake it).
    st = dp4.Dp4RouterState(
        dp4.RouterConfig(
            backends=(
                "http://127.0.0.1:18284",
                "http://127.0.0.1:18285",
                "http://127.0.0.1:18286",
                "http://127.0.0.1:18287",
            ),
            initial_healthy=True,
        )
    )
    ba, hit_a1 = st.acquire_backend(ha1)
    assert not hit_a1
    st.record_prefix(ha1, ba.index)
    st.release_backend(ba)

    bb, hit_b1 = st.acquire_backend(hb1)
    assert not hit_b1 and bb.index != ba.index
    st.record_prefix(hb1, bb.index)
    st.release_backend(bb)

    for _ in range(3):
        b_check_a, hit_a = st.acquire_backend(ha3)
        st.release_backend(b_check_a)
        b_check_b, hit_b = st.acquire_backend(hb2)
        st.release_backend(b_check_b)
        assert hit_a and b_check_a.index == ba.index
        assert hit_b and b_check_b.index == bb.index

    # > 1 MiB first user turn differing ONLY in the last 64 bytes -> separated via rolling tail!
    huge_prefix = "x" * (1_048_576 + 16_384)
    big_a_t1 = json.dumps(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": huge_prefix}, {"type": "text", "text": "tail-alpha-001"}]}]}
    ).encode("utf-8")
    big_a_t2 = json.dumps(
        {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": huge_prefix}, {"type": "text", "text": "tail-alpha-001"}]},
                {"role": "assistant", "content": "ok"},
                {"role": "user", "content": "follow-up"},
            ]
        }
    ).encode("utf-8")
    big_b_t1 = json.dumps(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": huge_prefix}, {"type": "text", "text": "tail-beta--002"}]}]}
    ).encode("utf-8")
    h_big_a1 = dp4.extract_prefix_hash(big_a_t1)
    h_big_a2 = dp4.extract_prefix_hash(big_a_t2)
    h_big_b1 = dp4.extract_prefix_hash(big_b_t1)
    assert h_big_a1 is not None and h_big_a1 == h_big_a2
    assert h_big_a1 != h_big_b1, "> 1 MiB first user turn tail difference must produce distinct key!"

    # NIT 8: UTF-8 byte-cap accuracy & chunk-boundary whitespace normalization parity.
    boundary_str = ("a" * 65534) + "   \n\t  " + ("b" * 100)
    h_stream = dp4._NormalizedSectionHasher(200_000)
    h_stream.feed_text(boundary_str)
    expected = hashlib.sha256(" ".join(boundary_str.strip().split()).encode("utf-8")).digest()
    assert h_stream.digest() == expected

    # Multi-byte UTF-8 truncation respects exact byte budget (3-byte CJK chars).
    h_mb = dp4._NormalizedSectionHasher(6, tail_bytes=0)
    h_mb.feed_text("漢字漢")  # 9 UTF-8 bytes
    assert h_mb._head_used == 6 and h_mb._truncated is True


def test_p1_4_and_p2_n6_responses_api_and_multi_user_leading_turn():
    """Opus #44d-3 P1-4 + P2-N6: `/v1/responses` (`instructions` + `input`) and multi-message leading turns."""
    instr_20k = ("You are Codex CLI running on Intel Gaudi 2 Banz F1. " * 430)[:20480]
    assert len(instr_20k) == 20480
    env_ctx = (
        "<environment_context>\n"
        + ("cwd=/mnt/fastmodels/banz-f1 shell=bash shared_repo_state=true\n" * 200)
        + "</environment_context>"
    )
    tools = [
        {"type": "function", "name": "shell_command", "parameters": {}},
        {"type": "function", "name": "apply_patch", "parameters": {}},
    ]

    # 1) `/v1/responses` list form: identical 20 KB instructions + tools + [boilerplate user msg 0, real user msg 1]
    def _resp_list(prompt: str, extra_items: list[dict] | None = None) -> bytes:
        items: list[dict] = [
            {
                "type": "message",
                "role": "developer",
                "content": [{"type": "input_text", "text": "Follow Apache-2.0 clean-room rules."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": env_ctx}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": prompt}],
            },
        ]
        if extra_items:
            items.extend(extra_items)
        return json.dumps(
            {
                "model": "qwen4-35b-a3b",
                "instructions": instr_20k,
                "tools": tools,
                "input": items,
            }
        ).encode("utf-8")

    ra_t1 = _resp_list("Implement DP4 Responses API prefix hashing.")
    ra_t2_msg = _resp_list(
        "Implement DP4 Responses API prefix hashing.",
        extra_items=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Updating extract_prefix_hash..."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Now run pytest on Gaudi."}],
            },
        ],
    )
    # Turn 2 after tool-call loop (reasoning + function_call without prose assistant message).
    ra_t2_tool = _resp_list(
        "Implement DP4 Responses API prefix hashing.",
        extra_items=[
            {"type": "reasoning", "summary": [{"type": "summary_text", "text": "Checking file."}]},
            {"type": "function_call", "call_id": "c1", "name": "shell_command", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "ok"},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Continue with step 2."}],
            },
        ],
    )
    rb_t1 = _resp_list("Profile Qwen4-35B-A3B decode throughput at C=16.")
    rb_t2 = _resp_list(
        "Profile Qwen4-35B-A3B decode throughput at C=16.",
        extra_items=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Measuring tok/s..."}],
            },
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Compare against TP2."}],
            },
        ],
    )
    # Changing instructions alone must also change the key.
    rc_diff_instr = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "instructions": instr_20k[:-12] + "DIFF_INSTR!!",
            "tools": tools,
            "input": json.loads(ra_t1)["input"],
        }
    ).encode("utf-8")

    ha1 = dp4.extract_prefix_hash(ra_t1)
    ha2 = dp4.extract_prefix_hash(ra_t2_msg)
    ha2_tool = dp4.extract_prefix_hash(ra_t2_tool)
    hb1 = dp4.extract_prefix_hash(rb_t1)
    hb2 = dp4.extract_prefix_hash(rb_t2)
    hc1 = dp4.extract_prefix_hash(rc_diff_instr)
    assert ha1 is not None and hb1 is not None
    assert ha1 != hb1, "/v1/responses sessions with different prompts MUST get distinct keys!"
    assert ha1 != hc1, "/v1/responses instructions delta MUST produce distinct key!"
    assert ha1 == ha2, "/v1/responses Turn-N (assistant msg) must keep identical prefix key"
    assert ha1 == ha2_tool, "/v1/responses Turn-N (reasoning/function_call) must keep identical key"
    assert hb1 == hb2

    # 2) `/v1/responses` string `input` Turn 1 matches list `input` Turn 2!
    r_str_t1 = json.dumps(
        {"model": "qwen4-35b-a3b", "instructions": instr_20k, "tools": tools, "input": "Solve 6 * 7."}
    ).encode("utf-8")
    r_str_t2 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "instructions": instr_20k,
            "tools": tools,
            "input": [
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve 6 * 7."}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "42"}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Add 8."}]},
            ],
        }
    ).encode("utf-8")
    r_str_other = json.dumps(
        {"model": "qwen4-35b-a3b", "instructions": instr_20k, "tools": tools, "input": "Solve 9 * 9."}
    ).encode("utf-8")
    hs1 = dp4.extract_prefix_hash(r_str_t1)
    hs2 = dp4.extract_prefix_hash(r_str_t2)
    hso = dp4.extract_prefix_hash(r_str_other)
    assert hs1 is not None and hs1 == hs2 and hs1 != hso

    # Independent card affinity verified 3x on 4 backends so RR cannot fake stickiness.
    st = dp4.Dp4RouterState(
        dp4.RouterConfig(
            backends=(
                "http://127.0.0.1:18284",
                "http://127.0.0.1:18285",
                "http://127.0.0.1:18286",
                "http://127.0.0.1:18287",
            ),
            initial_healthy=True,
        )
    )
    ba, hit_a = st.acquire_backend(ha1)
    st.record_prefix(ha1, ba.index)
    st.release_backend(ba)
    bb, hit_b = st.acquire_backend(hb1)
    assert not hit_a and not hit_b and bb.index != ba.index
    st.record_prefix(hb1, bb.index)
    st.release_backend(bb)
    for _ in range(3):
        ca, h_a = st.acquire_backend(ha2)
        st.release_backend(ca)
        cb, h_b = st.acquire_backend(hb2)
        st.release_backend(cb)
        assert h_a and ca.index == ba.index
        assert h_b and cb.index == bb.index

    # 3) P2-N6 on `/v1/chat/completions`: two leading `user` messages before first `assistant`.
    chat_a_t1 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": instr_20k},
                {"role": "user", "content": env_ctx},
                {"role": "user", "content": "Refactor KV cache allocator."},
            ],
        }
    ).encode("utf-8")
    chat_a_t2 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": instr_20k},
                {"role": "user", "content": env_ctx},
                {"role": "user", "content": "Refactor KV cache allocator."},
                {"role": "assistant", "content": "Opening engine/kv.hpp..."},
                {"role": "user", "content": "Add bounds checks."},
            ],
        }
    ).encode("utf-8")
    chat_b_t1 = json.dumps(
        {
            "model": "qwen4-35b-a3b",
            "messages": [
                {"role": "system", "content": instr_20k},
                {"role": "user", "content": env_ctx},
                {"role": "user", "content": "Tune RoCE deterministic threshold."},
            ],
        }
    ).encode("utf-8")
    hca1 = dp4.extract_prefix_hash(chat_a_t1)
    hca2 = dp4.extract_prefix_hash(chat_a_t2)
    hcb1 = dp4.extract_prefix_hash(chat_b_t1)
    assert hca1 is not None and hca1 == hca2 and hca1 != hcb1

    # NIT 2: max_prefix_bytes=0 disables all prefix hashing cleanly.
    assert dp4.extract_prefix_hash(ra_t1, 0) is None


def test_parse_backend_url_validation():
    b = dp4.parse_backend_url("http://127.0.0.1:18284/", 0)
    assert (b.host, b.port, b.url, b.base_path) == ("127.0.0.1", 18284, "http://127.0.0.1:18284", "")
    with pytest.raises(ValueError):
        dp4.parse_backend_url("https://127.0.0.1:18284", 0)
    with pytest.raises(ValueError):
        dp4.parse_backend_url("http://127.0.0.1:18284?bad=1", 0)
    with pytest.raises(ValueError):
        dp4.parse_backend_url("", 0)


def test_scheduler_prefix_sticky_slack_least_busy_rr_and_lru_ttl():
    now = [100.0]
    cfg = dp4.RouterConfig(
        backends=(
            "http://127.0.0.1:18284",
            "http://127.0.0.1:18285",
            "http://127.0.0.1:18286",
            "http://127.0.0.1:18287",
        ),
        sticky_slack=1,
        prefix_max_entries=2,
        prefix_ttl_s=60.0,
        initial_healthy=True,
    )
    st = dp4.Dp4RouterState(cfg, clock=lambda: now[0])

    # Round-robin across 4 tied idle backends when prefix is unseen.
    picks = []
    for k in ("k0", "k1", "k2", "k3"):
        b, hit = st.acquire_backend(k)
        assert not hit
        picks.append(b.index)
        st.release_backend(b)
    assert picks == [0, 1, 2, 3]

    # Record prefix "alpha" on backend 2:
    # 1) Warm card idle (inflight=0) -> sticks to backend 2!
    st.record_prefix("alpha", 2)
    b_a1, hit1 = st.acquire_backend("alpha")
    assert b_a1.index == 2 and hit1 is True  # inflight[2]=1, others=0

    # 2) Fable Q4 fix + Opus P2-1 / P2-8: warm card busy (inflight=1) while idle healthy cards
    #    exist (min_inflight=0) -> MUST spill to idle cards so every concurrent burst keeps B=1
    #    DFlash2 speed, AND calling `record_prefix(..., preserve_existing_healthy=q4_spill)` on
    #    2xx completion MUST NOT overwrite the original live warm card (backend 2)!
    b_a2, hit2 = st.acquire_backend("alpha")
    assert b_a2.index != 2 and hit2 is False and st.last_acquire_q4_spill is True
    assert st.record_prefix("alpha", b_a2.index, preserve_existing_healthy=st.last_acquire_q4_spill) is False
    assert st.prefix_lru["alpha"][0] == 2
    b_a3, hit3 = st.acquire_backend("alpha")
    assert b_a3.index not in (2, b_a2.index) and hit3 is False and st.last_acquire_q4_spill is True
    assert st.record_prefix("alpha", b_a3.index, preserve_existing_healthy=st.last_acquire_q4_spill) is False
    assert st.prefix_lru["alpha"][0] == 2
    b_a4, hit4 = st.acquire_backend("alpha")
    assert b_a4.index not in (2, b_a2.index, b_a3.index) and hit4 is False and st.last_acquire_q4_spill is True
    assert st.record_prefix("alpha", b_a4.index, preserve_existing_healthy=st.last_acquire_q4_spill) is False
    assert st.prefix_lru["alpha"][0] == 2

    # 3) Now ALL 4 healthy cards are busy (min_inflight=1 > 0) -> sticky wins on ORIGINAL warm card 2!
    b_a5, hit5 = st.acquire_backend("alpha")
    assert b_a5.index == 2 and hit5 is True and st.last_acquire_q4_spill is False
    b_a6, hit6 = st.acquire_backend("alpha")
    assert b_a6.index == 2 and hit6 is True and st.last_acquire_q4_spill is False
    # Now inflight[2]=3 > min(1)+1=2 -> MUST spill to least-busy backend (not 2)!
    b_a7, hit7 = st.acquire_backend("alpha")
    assert b_a7.index != 2 and hit7 is False and st.last_acquire_q4_spill is False
    for bx in (b_a1, b_a2, b_a3, b_a4, b_a5, b_a6, b_a7):
        st.release_backend(bx)
    assert all(b.inflight == 0 for b in st.backends)

    # Bounded LRU cap (max_entries=2): inserting "beta" and "gamma" evicts "alpha".
    st.record_prefix("beta", 1)
    st.record_prefix("gamma", 3)
    assert "alpha" not in st.prefix_lru and len(st.prefix_lru) == 2

    # TTL expiry evicts stale entries cleanly.
    now[0] += 120.0
    _b, hit_exp = st.acquire_backend("beta")
    assert hit_exp is False
    st.release_backend(_b)
    assert len(st.prefix_lru) == 0


def test_q4_sticky_does_not_colocate_over_idle_unless_overridden():
    """Fable Wave 1 Q4: explicit override flag & single-healthy-card saturation edge cases."""
    backends = (
        "http://127.0.0.1:18284",
        "http://127.0.0.1:18285",
        "http://127.0.0.1:18286",
        "http://127.0.0.1:18287",
    )
    # CLI default is False; --sticky-allow-colocate-over-idle flips it to True.
    ap = dp4.build_arg_parser()
    assert ap.parse_args([]).sticky_allow_colocate_over_idle is False
    assert ap.parse_args(["--sticky-allow-colocate-over-idle"]).sticky_allow_colocate_over_idle is True

    # Default policy: warm card busy + 1 idle card -> routes to idle card.
    st_def = dp4.Dp4RouterState(
        dp4.RouterConfig(backends=backends, sticky_slack=2, initial_healthy=True)
    )
    assert st_def.status_payload()["sticky_allow_colocate_over_idle"] is False
    st_def.record_prefix("sess", 1)
    r1, h1 = st_def.acquire_backend("sess")
    assert r1.index == 1 and h1 is True
    # Mark cards 0 and 2 busy; card 3 is STILL idle (inflight=0).
    st_def.backends[0].inflight = 2
    st_def.backends[2].inflight = 3
    r2, h2 = st_def.acquire_backend("sess")
    assert r2.index == 3 and h2 is False, "must prefer lone idle card over busy warm card"
    # Once card 3 is also busy (min_inflight=1), sticky wins within slack=2 (1 <= 1 + 2).
    r3, h3 = st_def.acquire_backend("sess")
    assert r3.index == 1 and h3 is True
    st_def.release_backend(r1)
    st_def.release_backend(r2)
    st_def.release_backend(r3)
    st_def.backends[0].inflight = 0
    st_def.backends[2].inflight = 0

    # Single healthy card edge case: unhealthy idle cards do NOT block stickiness on the lone healthy card.
    for i in (0, 2, 3):
        st_def.backends[i].healthy = False
    s1, sh1 = st_def.acquire_backend("sess")
    s2, sh2 = st_def.acquire_backend("sess")
    assert s1.index == 1 and sh1 is True
    assert s2.index == 1 and sh2 is True  # min_inflight among healthy is 1 > 0
    st_def.release_backend(s1)
    st_def.release_backend(s2)

    # Explicit override: --sticky-allow-colocate-over-idle restores legacy co-location over idle cards.
    st_ovr = dp4.Dp4RouterState(
        dp4.RouterConfig(
            backends=backends,
            sticky_slack=1,
            sticky_allow_colocate_over_idle=True,
            initial_healthy=True,
        )
    )
    assert st_ovr.status_payload()["sticky_allow_colocate_over_idle"] is True
    st_ovr.record_prefix("sess", 2)
    o1, oh1 = st_ovr.acquire_backend("sess")
    o2, oh2 = st_ovr.acquire_backend("sess")
    o3, oh3 = st_ovr.acquire_backend("sess")
    assert (o1.index, oh1) == (2, True)
    assert (o2.index, oh2) == (2, True)  # override allows 1 <= 0 + 1 over idle cards
    assert o3.index != 2 and oh3 is False  # still respects sticky_slack=1 ceiling (2 > 0 + 1)
    for ox in (o1, o2, o3):
        st_ovr.release_backend(ox)

    # Opus P2-1 failover check: if original warm card becomes unhealthy before the Q4 spill
    # responds 2xx, `preserve_existing_healthy=True` MUST remap to the new healthy card!
    st_fo = dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))
    st_fo.record_prefix("long_sess", 2)
    f1, fh1 = st_fo.acquire_backend("long_sess")
    f2, fh2 = st_fo.acquire_backend("long_sess")
    assert f1.index == 2 and fh1 is True
    assert f2.index != 2 and fh2 is False and st_fo.last_acquire_q4_spill is True
    # While card 2 is healthy, spill 2xx keeps mapping on card 2.
    assert st_fo.record_prefix("long_sess", f2.index, preserve_existing_healthy=True) is False
    assert st_fo.prefix_lru["long_sess"][0] == 2
    # Once card 2 turns unhealthy, spill 2xx remaps to f2.
    st_fo.backends[2].healthy = False
    assert st_fo.record_prefix("long_sess", f2.index, preserve_existing_healthy=True) is True
    assert st_fo.prefix_lru["long_sess"][0] == f2.index
    st_fo.release_backend(f1)
    st_fo.release_backend(f2)

    # Live HTTP/SSE end-to-end P2-1 + P2-8 check: a short concurrent side request with the exact
    # same prefix spills to an idle card AND leaves the warm card mapping intact for Turn 2!
    async def _run_live_q4_spill() -> None:
        mbs = [MockBackend(f"q4c{i}", ready=True) for i in range(3)]
        for mb in mbs:
            await mb.start()
        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=tuple(mb.url for mb in mbs),
                sticky_slack=1,
                initial_healthy=True,
                health_interval_s=30.0,
            )
        )
        try:
            await rtr.start(run_initial_probe=False)
            shared_msg = [{"role": "user", "content": "long coding session shared prefix"}]
            # Seed Turn 1 to establish warm card.
            st1, hdr1, _ = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"messages": shared_msg}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st1 == 200 and hdr1["x-banz-prefix-hit"] == "0"
            warm_url = hdr1["x-banz-backend"]
            warm_mb = next(mb for mb in mbs if mb.url == warm_url)

            # Start gated SSE Turn 2 on warm card (holds inflight=1 on warm card).
            t2_task = asyncio.create_task(
                _raw_http_request(
                    rtr.bound_port,
                    "POST",
                    "/v1/chat/completions",
                    json.dumps({"stream": True, "gate_chunk2": True, "messages": shared_msg}).encode(),
                    headers={"Content-Type": "application/json"},
                )
            )
            await asyncio.wait_for(warm_mb.chunk1_sent.wait(), timeout=3.0)

            # Fire short concurrent same-prefix request -> spills to an IDLE card & finishes 200!
            st_sp, hdr_sp, _ = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"messages": shared_msg}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st_sp == 200
            assert hdr_sp["x-banz-prefix-hit"] == "0"
            assert hdr_sp["x-banz-backend"] != warm_url

            # Release gated Turn 2.
            warm_mb.release_chunk2.set()
            st2, hdr2, _ = await asyncio.wait_for(t2_task, timeout=3.0)
            assert st2 == 200 and hdr2["x-banz-backend"] == warm_url and hdr2["x-banz-prefix-hit"] == "1"

            # Wait briefly so warm card inflight returns to 0, then send Turn 3 -> MUST STILL stick to warm_url!
            for _ in range(50):
                if all(b.inflight == 0 for b in rtr.state.backends):
                    break
                await asyncio.sleep(0.01)
            st3, hdr3, _ = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"messages": shared_msg}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st3 == 200
            assert hdr3["x-banz-prefix-hit"] == "1"
            assert hdr3["x-banz-backend"] == warm_url, "Q4 spill must NOT steal warm-card affinity!"
        finally:
            await rtr.stop()
            for mb in mbs:
                await mb.stop()

    asyncio.run(_run_live_q4_spill())


# ---------------------------------------------------------------------------
# Live asyncio mock HTTP/1.1 + SSE multi-backend integration harness
# ---------------------------------------------------------------------------


class MockBackend:
    """Minimal asyncio HTTP/1.1 backend supporting /ready, /v1/models, JSON, and gated chunked SSE."""

    def __init__(self, name: str, *, ready: bool = True) -> None:
        self.name = name
        self.ready = ready
        self.server: asyncio.AbstractServer | None = None
        self.port: int = 0
        self.seen_requests: list[dict[str, Any]] = []
        self.release_chunk2 = asyncio.Event()
        self.chunk1_sent = asyncio.Event()
        self.client_disconnected = asyncio.Event()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    async def start(self) -> None:
        self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def stop(self) -> None:
        if self.server is not None:
            self.server.close()
            with contextlib.suppress(Exception):
                await self.server.wait_closed()
            self.server = None

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            start = await reader.readline()
            if not start:
                return
            parts = start.decode("latin-1").strip().split(" ")
            method, target = parts[0], parts[1]
            hdrs: dict[str, str] = {}
            while True:
                line = await reader.readline()
                if line in (b"", b"\r\n", b"\n"):
                    break
                k, v = line.decode("latin-1").rstrip("\r\n").split(":", 1)
                hdrs[k.strip().lower()] = v.strip()
            clen = int(hdrs.get("content-length", "0"))
            body = await reader.readexactly(clen) if clen > 0 else b""

            if target == "/ready":
                code = 200 if self.ready else 503
                raw = json.dumps({"status": "ready" if self.ready else "loading"}).encode("utf-8")
                await dp4._write_simple_response(writer, code, raw)
                return

            if target == "/v1/models":
                self.seen_requests.append({"method": method, "target": target, "headers": hdrs})
                raw = json.dumps({"object": "list", "data": [{"id": "qwen4-35b-a3b", "card": self.name}]}).encode("utf-8")
                await dp4._write_simple_response(writer, 200, raw)
                return

            doc = json.loads(body.decode("utf-8")) if body else {}
            self.seen_requests.append({"method": method, "target": target, "headers": hdrs, "body": doc})

            if doc.get("return_503"):
                await dp4._write_simple_response(
                    writer, 503, b'{"error":{"message":"busy"}}'
                )
                return

            if doc.get("send_100_interim"):
                writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                await writer.drain()

            if doc.get("dual_te_cl"):
                chunk = b'{"ok":true}'
                raw_resp = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(chunk)}\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                    f"{len(chunk):x}\r\n"
                ).encode("latin-1") + chunk + b"\r\n0\r\n\r\n"
                writer.write(raw_resp)
                await writer.drain()
                return

            if doc.get("stream") is True:
                head = (
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                writer.write(head)
                await writer.drain()

                async def _send_chunk(text: str) -> None:
                    b = text.encode("utf-8")
                    writer.write(f"{len(b):x}\r\n".encode("ascii") + b + b"\r\n")
                    await writer.drain()

                if target.startswith("/v1/messages"):
                    await _send_chunk(
                        f'event: content_block_delta\ndata: {{"card":"{self.name}","delta":"first"}}\n\n'
                    )
                else:
                    await _send_chunk(
                        f'data: {{"card":"{self.name}","choices":[{{"delta":{{"content":"first"}}}}]}}\n\n'
                    )
                self.chunk1_sent.set()

                if doc.get("hold_for_abort"):
                    # Wait until router closes our socket upon client disconnect.
                    eof_task = asyncio.create_task(reader.read(1))
                    try:
                        await asyncio.wait_for(eof_task, timeout=5.0)
                        self.client_disconnected.set()
                    except asyncio.TimeoutError:
                        eof_task.cancel()
                    return

                if doc.get("gate_chunk2"):
                    await asyncio.wait_for(self.release_chunk2.wait(), timeout=5.0)

                if target.startswith("/v1/messages"):
                    await _send_chunk(
                        f'event: message_stop\ndata: {{"card":"{self.name}","delta":"second"}}\n\n'
                    )
                else:
                    await _send_chunk(
                        f'data: {{"card":"{self.name}","choices":[{{"delta":{{"content":"second"}}}}]}}\n\n'
                    )
                    await _send_chunk("data: [DONE]\n\n")
                writer.write(b"0\r\n\r\n")
                await writer.drain()
                return

            delay_s = float(doc.get("delay_s", 0.0))
            if delay_s > 0:
                await asyncio.sleep(delay_s)
            resp_obj = {
                "card": self.name,
                "path": target,
                "auth": hdrs.get("authorization", ""),
                "api_key": hdrs.get("x-api-key", ""),
                "anthropic_version": hdrs.get("anthropic-version", ""),
            }
            await dp4._write_simple_response(writer, 200, json.dumps(resp_obj).encode("utf-8"))
        except (ConnectionError, OSError, asyncio.IncompleteReadError):
            self.client_disconnected.set()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()


async def _raw_http_request(
    port: int,
    method: str,
    target: str,
    body: bytes = b"",
    headers: dict[str, str] | None = None,
    *,
    chunked_req: bool = False,
) -> tuple[int, dict[str, str], bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    try:
        lines = [f"{method} {target} HTTP/1.1", f"Host: 127.0.0.1:{port}", "Connection: close"]
        if headers:
            for k, v in headers.items():
                lines.append(f"{k}: {v}")
        if chunked_req:
            lines.append("Transfer-Encoding: chunked")
        elif body or method == "POST":
            lines.append(f"Content-Length: {len(body)}")
        writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
        if chunked_req:
            half = max(1, len(body) // 2)
            for seg in (body[:half], body[half:]):
                if seg:
                    writer.write(f"{len(seg):x}\r\n".encode("ascii") + seg + b"\r\n")
            writer.write(b"0\r\n\r\n")
        elif body:
            writer.write(body)
        await writer.drain()

        sline = (await reader.readline()).decode("latin-1").strip()
        status = int(sline.split(" ", 2)[1])
        rhdrs: dict[str, str] = {}
        while True:
            ln = await reader.readline()
            if ln in (b"", b"\r\n", b"\n"):
                break
            k, v = ln.decode("latin-1").rstrip("\r\n").split(":", 1)
            rhdrs[k.strip().lower()] = v.strip()
        raw = await reader.read()
        if "chunked" in rhdrs.get("transfer-encoding", "").lower():
            # Decode chunked response body for assertions.
            out = bytearray()
            pos = 0
            while pos < len(raw):
                eol = raw.index(b"\r\n", pos)
                sz = int(raw[pos:eol].split(b";", 1)[0].strip(), 16)
                pos = eol + 2
                if sz == 0:
                    break
                out.extend(raw[pos : pos + sz])
                pos += sz + 2
            raw = bytes(out)
        return status, rhdrs, raw
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


def test_live_dp4_router_sse_sticky_failover_abort_and_metrics():
    async def _run() -> None:
        backends = [MockBackend(f"card{i}", ready=(i != 3)) for i in range(4)]
        for b in backends:
            await b.start()
        cfg = dp4.RouterConfig(
            host="127.0.0.1",
            port=0,
            backends=tuple(b.url for b in backends),
            health_interval_s=0.15,
            health_timeout_s=1.0,
            max_body_bytes=64 * 1024,
            sticky_slack=1,
            max_retries=2,
        )
        router = dp4.BanzDp4Router(cfg)
        await router.start(run_initial_probe=True)
        try:
            # 1) /health & /ready report 3/4 healthy (card3 loading -> 503).
            st_h, _, raw_h = await _raw_http_request(router.bound_port, "GET", "/health")
            assert st_h == 200
            hj = json.loads(raw_h)
            assert hj["healthy_backends"] == 3 and hj["total_backends"] == 4

            # 2) GET /v1/models forwards cleanly.
            st_m, _, raw_m = await _raw_http_request(router.bound_port, "GET", "/v1/models")
            assert st_m == 200
            assert json.loads(raw_m)["data"][0]["id"] == "qwen4-35b-a3b"

            # 3) Prefix-aware sticky routing across multi-turn OpenAI & header preservation.
            t1_body = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [
                        {"role": "system", "content": "System instructions for repo X."},
                        {"role": "user", "content": "Inspect dp4 router."},
                    ],
                }
            ).encode("utf-8")
            st1, hdr1, raw1 = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                t1_body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer secret-1"},
            )
            assert st1 == 200
            j1 = json.loads(raw1)
            assert j1["auth"] == "Bearer secret-1"
            assert hdr1["x-banz-prefix-hit"] == "0"
            sticky_card = j1["card"]

            t2_body = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "messages": [
                        {"role": "system", "content": "System instructions for repo X."},
                        {"role": "user", "content": "Inspect dp4 router."},
                        {"role": "assistant", "content": "Looks clean."},
                        {"role": "user", "content": "Add Prometheus metrics."},
                    ],
                }
            ).encode("utf-8")
            st2, hdr2, raw2 = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                t2_body,
                headers={"Content-Type": "application/json"},
                chunked_req=True,
            )
            assert st2 == 200
            assert json.loads(raw2)["card"] == sticky_card
            assert hdr2["x-banz-prefix-hit"] == "1"

            # 4) True zero-buffering SSE: chunk 1 arrives BEFORE backend releases chunk 2!
            target_idx = int(sticky_card.replace("card", ""))
            tb = backends[target_idx]
            tb.chunk1_sent.clear()
            tb.release_chunk2.clear()
            sse_payload = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "stream": True,
                    "gate_chunk2": True,
                    "messages": [
                        {"role": "system", "content": "System instructions for repo X."},
                        {"role": "user", "content": "Inspect dp4 router."},
                    ],
                }
            ).encode("utf-8")
            sr, sw = await asyncio.open_connection("127.0.0.1", router.bound_port)
            try:
                sw.write(
                    (
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{router.bound_port}\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(sse_payload)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("latin-1")
                    + sse_payload
                )
                await sw.drain()
                # Read response headers + first SSE chunk while chunk 2 is still blocked!
                received = bytearray()
                while b'"first"' not in received:
                    got = await asyncio.wait_for(sr.read(512), timeout=3.0)
                    assert got, f"stream closed before chunk 1: {received!r}"
                    received.extend(got)
                assert b"x-accel-buffering: no" in received.lower()
                assert b'"second"' not in received
                # Now unblock chunk 2 and finish stream.
                tb.release_chunk2.set()
                tail = await asyncio.wait_for(sr.read(), timeout=3.0)
                received.extend(tail)
                assert b'"second"' in received and b"[DONE]" in received
            finally:
                sw.close()
                with contextlib.suppress(Exception):
                    await sw.wait_closed()

            # 5) Anthropic /v1/messages SSE streaming + header forwarding.
            anth_payload = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "stream": True,
                    "system": "Anthropic sys",
                    "messages": [{"role": "user", "content": "Hi Anthropic"}],
                }
            ).encode("utf-8")
            st_a, _, raw_a = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/messages",
                anth_payload,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": "anth-key",
                    "anthropic-version": "2023-06-01",
                },
            )
            assert st_a == 200
            assert b"event: content_block_delta" in raw_a and b"event: message_stop" in raw_a

            # 6) Active client-abort propagation mid-SSE stream closes upstream socket promptly.
            tb.chunk1_sent.clear()
            tb.client_disconnected.clear()
            abort_payload = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "stream": True,
                    "hold_for_abort": True,
                    "messages": [
                        {"role": "system", "content": "System instructions for repo X."},
                        {"role": "user", "content": "Inspect dp4 router."},
                    ],
                }
            ).encode("utf-8")
            ar, aw = await asyncio.open_connection("127.0.0.1", router.bound_port)
            aw.write(
                (
                    "POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{router.bound_port}\r\n"
                    "Content-Type: application/json\r\n"
                    f"Content-Length: {len(abort_payload)}\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("latin-1")
                + abort_payload
            )
            await aw.drain()
            buf_ab = bytearray()
            while b'"first"' not in buf_ab:
                buf_ab.extend(await asyncio.wait_for(ar.read(512), timeout=3.0))
            aw.close()
            with contextlib.suppress(Exception):
                await aw.wait_closed()
            await asyncio.wait_for(tb.client_disconnected.wait(), timeout=3.0)
            for _ in range(30):
                if all(b.inflight == 0 for b in router.state.backends):
                    break
                await asyncio.sleep(0.02)
            assert all(b.inflight == 0 for b in router.state.backends)
            assert router.state.client_aborts_total >= 1

            # 7) Pre-first-byte automatic failover when sticky backend crashes right before request.
            await tb.stop()
            st_fo, _, raw_fo = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                t1_body,
                headers={"Content-Type": "application/json"},
            )
            assert st_fo == 200
            assert json.loads(raw_fo)["card"] != sticky_card
            assert router.state.failovers_total >= 1

            # 8) Guardrails: 413 oversized body and 400 dual CL+TE smuggling check.
            st_big, _, _ = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                b"x" * (65 * 1024),
                headers={"Content-Type": "application/json"},
            )
            assert st_big == 413

            sm_r, sm_w = await asyncio.open_connection("127.0.0.1", router.bound_port)
            sm_w.write(
                (
                    "POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{router.bound_port}\r\n"
                    "Content-Length: 2\r\n"
                    "Transfer-Encoding: chunked\r\n"
                    "Connection: close\r\n\r\n{}"
                ).encode("latin-1")
            )
            await sm_w.drain()
            sm_line = (await sm_r.readline()).decode("latin-1")
            assert " 400 " in sm_line
            sm_w.close()
            with contextlib.suppress(Exception):
                await sm_w.wait_closed()

            # 9) Card3 comes online -> background prober marks it healthy automatically.
            backends[3].ready = True
            for _ in range(30):
                if router.state.backends[3].healthy:
                    break
                await asyncio.sleep(0.05)
            assert router.state.backends[3].healthy is True

            # 10) Prometheus /metrics contains all per-card and router series grouped by family (P2-13).
            st_pm, hdr_pm, raw_pm = await _raw_http_request(router.bound_port, "GET", "/metrics")
            assert st_pm == 200 and "text/plain" in hdr_pm["content-type"]
            pm_txt = raw_pm.decode("utf-8")
            for metric_name in (
                "banz_dp4_router_healthy_backends",
                "banz_dp4_router_requests_total",
                "banz_dp4_router_prefix_hits_total",
                "banz_dp4_router_failovers_total",
                "banz_dp4_router_client_aborts_total",
                "banz_dp4_backend_inflight",
                "banz_dp4_backend_requests_total",
                "banz_dp4_backend_prefix_hits_total",
            ):
                assert metric_name in pm_txt, f"missing {metric_name}"
            seen_families: set[str] = set()
            current_family: str | None = None
            for line in pm_txt.splitlines():
                if line.startswith("# HELP "):
                    fname = line.split(" ", 3)[2]
                    assert fname not in seen_families, f"interleaved metric family {fname}"
                    seen_families.add(fname)
                    current_family = fname
                elif line.startswith("# TYPE "):
                    assert line.split(" ", 3)[2] == current_family
                elif line and not line.startswith("#"):
                    sname = line.split("{", 1)[0].split(" ", 1)[0]
                    assert sname == current_family, f"sample {sname} under family {current_family}"

            # 10b) Opus #44d P2-12: admin /v1/engine/* blocked with 403, unknown routes 404.
            st_adm, _, _ = await _raw_http_request(router.bound_port, "GET", "/v1/engine/levers")
            assert st_adm == 403
            st_adm2, _, _ = await _raw_http_request(router.bound_port, "GET", "/v1/engine/status")
            assert st_adm2 == 403
            st_unk, _, _ = await _raw_http_request(router.bound_port, "GET", "/secret/admin")
            assert st_unk == 404

            # 10c) Opus #44d P2-8 & P2-15: Latin-1 superscript CL, whitespace before ':', non-final TE.
            for bad_raw in (
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: \xb2\r\n\r\n",
                b"GET /v1/models HTTP/1.1\r\nHost: x\r\nX-Bad : 1\r\n\r\n",
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nTransfer-Encoding: chunked, gzip\r\n\r\n0\r\n\r\n",
            ):
                br, bw = await asyncio.open_connection("127.0.0.1", router.bound_port)
                bw.write(bad_raw)
                await bw.drain()
                bline = (await br.readline()).decode("latin-1")
                assert " 400 " in bline, f"expected 400 for {bad_raw!r}, got {bline!r}"
                bw.close()
                with contextlib.suppress(Exception):
                    await bw.wait_closed()

            # 10d) Opus #44d P2-10: Expect: 100-continue stripped upstream + interim 1xx skipped!
            exp_body = json.dumps(
                {
                    "model": "qwen4-35b-a3b",
                    "send_100_interim": True,
                    "messages": [{"role": "user", "content": "expect test"}],
                }
            ).encode("utf-8")
            er, ew = await asyncio.open_connection("127.0.0.1", router.bound_port)
            try:
                ew.write(
                    (
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{router.bound_port}\r\n"
                        "Content-Type: application/json\r\n"
                        "Expect: 100-continue\r\n"
                        f"Content-Length: {len(exp_body)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("latin-1")
                )
                await ew.drain()
                cont_line = (await asyncio.wait_for(er.readline(), timeout=2.0)).decode("latin-1")
                assert "100 Continue" in cont_line
                assert await asyncio.wait_for(er.readline(), timeout=2.0) == b"\r\n"
                ew.write(exp_body)
                await ew.drain()
                final_line = (await asyncio.wait_for(er.readline(), timeout=2.0)).decode("latin-1")
                assert " 200 " in final_line, f"expected 200 after 1xx skip, got {final_line!r}"
                _rest = await asyncio.wait_for(er.read(), timeout=2.0)
                # Confirm no backend saw the `expect` header.
                for b in backends:
                    for sr_rec in b.seen_requests:
                        assert "expect" not in sr_rec["headers"]
            finally:
                ew.close()
                with contextlib.suppress(Exception):
                    await ew.wait_closed()

            # 10e) Opus #44d P2-15: upstream dual TE+CL strips Content-Length before forwarding.
            st_d, hdr_d, raw_d = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"dual_te_cl": True, "messages": [{"role": "user", "content": "d"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st_d == 200 and "content-length" not in hdr_d and json.loads(raw_d) == {"ok": True}

            # 10f) Opus #44d P2-16: pre-first-byte retry on backend 503 when sibling card is healthy.
            fo_before = router.state.failovers_total
            st_503_retry, _, _ = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"return_503": True, "messages": [{"role": "user", "content": "busy"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st_503_retry == 503
            # max_retries=2 with 3 healthy backends -> retries twice (not 3 times!).
            assert router.state.failovers_total == fo_before + 2

            # 11) All backends unhealthy -> 503 with protocol-appropriate JSON envelope.
            # Audit P1-3: hysteresis requires unhealthy_threshold (default 3) consecutive failed probes
            # (step-by-step threshold assertions live in test_deep_audit_dp4_router_fixes with polling paused).
            for b in backends:
                b.ready = False
            for _ in range(cfg.unhealthy_threshold):
                await router.probe_all_once()
            st_503_a, _, raw_503_a = await _raw_http_request(
                router.bound_port, "POST", "/v1/messages", b'{"messages":[]}'
            )
            assert st_503_a == 503
            assert json.loads(raw_503_a)["type"] == "error"
            st_503_o, _, raw_503_o = await _raw_http_request(
                router.bound_port, "POST", "/v1/chat/completions", b'{"messages":[]}'
            )
            assert st_503_o == 503
            assert "error" in json.loads(raw_503_o)
            st_rdy, _, _ = await _raw_http_request(router.bound_port, "GET", "/ready")
            assert st_rdy == 503
        finally:
            await router.stop()
            for b in backends:
                await b.stop()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# P0-2 check_default_profile.py --binary subprocess verification tests
# ---------------------------------------------------------------------------


def _write_fake_runner_exe(tmp_path: Path, name: str, py_body: str) -> Path:
    py_file = tmp_path / f"{name}.py"
    py_file.write_text(py_body, encoding="utf-8", newline="\n")
    if os.name == "nt":
        wrapper = tmp_path / f"{name}.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_file}" %*\r\n',
            encoding="utf-8",
        )
        return wrapper
    wrapper = tmp_path / name
    wrapper.write_text(
        f'#!/bin/sh\nexec "{sys.executable}" "{py_file}" "$@"\n',
        encoding="utf-8",
        newline="\n",
    )
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
    return wrapper


def test_check_default_profile_binary_verification_and_p0_2_catch(tmp_path: Path):
    spec_path = REPO_ROOT / "models" / "qwen4_35b_a3b.json"

    # Verify updated qwen4_35b_a3b.json has P0-2 & Wave 2 #8 keys cleanly set.
    doc = json.loads(spec_path.read_text(encoding="utf-8"))
    assert doc["levers"]["prmoe_swz_f8"] is False
    assert doc["runner_levers"]["swz_f8"] is False
    assert doc["runner_levers"]["prmoe_f8mac"] is True
    assert doc["runner_levers"]["prepared_chain"] is True
    assert doc["runner_levers"]["mme_prefill_flash_attn"] is True
    assert doc["runner_levers"]["roce_deterministic"] is True

    # 1) Good TP runner binary matching print_all_levers table + extensions passes 100%.
    good_exe = _write_fake_runner_exe(
        tmp_path,
        "banz_qwen4_tp_runner_good",
        """
import json, sys
assert "--list-levers" in sys.argv and "--model-spec" in sys.argv
sp = sys.argv[sys.argv.index("--model-spec") + 1]
doc = json.load(open(sp, encoding="utf-8"))
assert doc["levers"]["prmoe_swz_f8"] is False
print("=== banz_qwen4_tp_runner: 76 Canonical Speed Levers (ABI v1) ===")
print("ID  NAME                         CATEGORY     DEFAULT    VALUE      SOURCE      SAFETY")
print("2   chained_step_ecb             runtime      false      true       model_spec  experimental")
print("8   prmoe_swz_f8                 kernels      true       false      model_spec  safe")
print("10  prmoe_fp8_act                kernels      true       true       model_spec  safe")
print("11  fused_hc_post_norm           kernels      true       true       model_spec  safe")
print("18  dynamic_edma_wd_ctxt         memory       false      false      model_spec  hw_fault_gated")
print("22  enforce_4bit_kv_policy       kv           true       true       model_spec  safe")
print("23  sub4_weight_unpack           mme          off        off        model_spec  experimental")
print("24  fp6_weight_unpack            mme          off        off        model_spec  experimental")
print("30  preserve_thinking            runtime      true       true       model_spec  safe")
print("31  reasoning_effort             runtime      high       high       model_spec  safe")
print("40  splitkv_int4_inline          kernels      true       true       model_spec  safe")
print("41  qo_side_fwht                 kernels      true       true       model_spec  safe")
print("45  decode_compact_elfs          kernels      true       true       model_spec  safe")
print("60  adaptive_spec_depth          speculation  true       true       model_spec  safe")
print("61  prompt_lookup_spec           speculation  true       true       model_spec  safe")
print("64  mme_prefill_flash_attn       mme          false      true       model_spec  experimental")
print("70  slim_decode_swiglu_elf       kernels      true       true       model_spec  safe")
print("71  slim_decode_splitkv_short    kernels      true       true       model_spec  safe")
print("")
print("Qwen4 TP Pass-3 extensions: prmoe_f8mac=on enable_epoch_snapshot=on roce_deterministic=on")
""",
    )
    good_checks = cdp.verify_runner_binary_levers(
        good_exe, spec_path, "qwen4_35b_a3b", cdp.QWEN4_EXPECTED_LEVERS
    )
    assert good_checks and all(c.ok for c in good_checks), [c for c in good_checks if not c.ok]

    # 2) Unfixed P0-2 binary (ignores runner_levers -> chained_step_ecb=false, flash=false, swz=true, f8mac=off) FAILS!
    bad_exe = _write_fake_runner_exe(
        tmp_path,
        "banz_qwen4_runner_buggy",
        """
print("=== banz_qwen4_runner: 76 Canonical Speed Levers (ABI v1) ===")
print("2   chained_step_ecb             runtime      false      false      default     experimental")
print("8   prmoe_swz_f8                 kernels      true       true       default     safe")
print("64  mme_prefill_flash_attn       mme          false      false      default     experimental")
print("Qwen4 TP1 Pass-3 extensions: prmoe_f8mac=off enable_epoch_snapshot=off")
""",
    )
    bad_checks = cdp.verify_runner_binary_levers(
        bad_exe, spec_path, "qwen4_35b_a3b", cdp.QWEN4_EXPECTED_LEVERS
    )
    bad_names = {c.lever for c in bad_checks if not c.ok}
    assert {"prepared_chain", "prmoe_swz_f8", "prmoe_f8mac", "mme_prefill_flash_attn"} <= bad_names
    # TP1 binary skips TP-only roce_deterministic when absent.
    roce_chk = next(c for c in bad_checks if c.lever == "roce_deterministic")
    assert roce_chk.ok is True and roce_chk.observed == "skipped_tp1_only"

    # 3) Crashing binary (rc=139, Opus #43 P0-2 segfault) fails closed!
    crash_exe = _write_fake_runner_exe(
        tmp_path, "banz_qwen4_runner_crash", "import sys; sys.stderr.write('[FATAL] bad\\n'); sys.exit(139)\n"
    )
    crash_checks = cdp.verify_runner_binary_levers(
        crash_exe, spec_path, "qwen4_35b_a3b", cdp.QWEN4_EXPECTED_LEVERS
    )
    assert len(crash_checks) == 1 and not crash_checks[0].ok and crash_checks[0].observed == 139

    # 4) JSON parsing & Opus #44d P2-6 table-row priority over stray k=v log lines!
    assert cdp.parse_list_levers_output('{"levers":{"prmoe_swz_f8":false},"runner_levers":{"prmoe_f8mac":true}}')[0] == {
        "prmoe_swz_f8": False,
        "prmoe_f8mac": True,
    }
    spoofed_out = "\n".join(
        [
            "=== banz_qwen4_runner: 76 Canonical Speed Levers (ABI v1) ===",
            "8   prmoe_swz_f8                 kernels      true       true       model_spec  safe",
            "[INFO] debug note prmoe_swz_f8=false prmoe_f8mac=on",
            "[WARN] fake extensions: prmoe_f8mac=on roce_deterministic=on",
            "unbracketed stray stdout line prmoe_f8mac=on roce_deterministic=on",
            "Qwen4 TP1 Pass-3 prmoe_f8mac=on extensions: prmoe_swz_f8=off enable_epoch_snapshot=on",
        ]
    )
    pv, ps = cdp.parse_list_levers_output(spoofed_out)
    assert pv["prmoe_swz_f8"] is True and ps["prmoe_swz_f8"] == "model_spec"
    assert "prmoe_f8mac" not in pv, "stray log / pre-extensions text must not spoof prmoe_f8mac"
    assert "roce_deterministic" not in pv, "stray log must not spoof roce_deterministic"
    assert pv["enable_epoch_snapshot"] is True

    # 5) Opus #44d P2-5: unknown or unselected --binary model key MUST fail closed (rc=2 / ValueError)!
    with pytest.raises(ValueError, match="not in selected"):
        cdp._parse_binary_cli_specs(["qwen=/tmp/fake"], ["qwen4_35b_a3b"])
    with pytest.raises(ValueError, match="not in selected"):
        cdp._parse_binary_cli_specs(["glm53_flash=/tmp/fake"], ["qwen4_35b_a3b"])
    rc_bad_bin = cdp.main(
        [
            "--repo-root",
            str(REPO_ROOT),
            "--models",
            "qwen4_35b_a3b",
            "--binary",
            f"bogus_model={good_exe}",
            "--strict",
            "--format",
            "json",
        ]
    )
    assert rc_bad_bin == 2


def test_p2_n3_and_p2_n5_hardening_coverage():
    """Opus #44d-2 P2-N3 + P2-N5 + NITs 1-6: full regression coverage for edge paths."""
    # CLI numeric validation (NIT 4) and help text accuracy (NIT 1, NIT 2).
    assert dp4.main(["--max-connections", "0"]) == 2
    assert dp4.main(["--client-drain-timeout", "0"]) == 2
    assert dp4.main(["--client-drain-timeout", "-1"]) == 2
    assert dp4.main(["--client-drain-timeout", "nan"]) == 2
    assert dp4.main(["--prefix-system-bytes", "-1"]) == 2
    assert dp4.main(["--prefix-tools-bytes", "-2"]) == 2
    assert dp4.main(["--body-timeout", "0"]) == 2
    assert dp4.main(["--header-timeout", "inf"]) == 2
    help_text = dp4.build_arg_parser().format_help()
    assert "default 4096 B" not in help_text
    assert "1048576" in help_text
    assert "503" in help_text and "timeout" in help_text
    assert dp4._classify_proxy_path("/v1/models/../engine/status") == 404
    assert dp4._classify_proxy_path("/v1/models/%2e%2e/engine/status") == 404
    assert dp4._classify_proxy_path("/v1/models/foo%2fbar") == 404
    assert dp4._classify_proxy_path("/v1/models/foo\\bar") == 404

    class _FakeTransport:
        def __init__(self) -> None:
            self.aborted = False

        def abort(self) -> None:
            self.aborted = True

    class _FakeClientWriter:
        def __init__(self, *, fail_write: bool = False, stall_drain: bool = False, fail_after_writes: int = 0) -> None:
            self.fail_write = fail_write
            self.stall_drain = stall_drain
            self.fail_after_writes = fail_after_writes
            self.writes = 0
            self.transport = _FakeTransport()
            self.closed = False

        def get_extra_info(self, name: str, default=None):
            return ("127.0.0.1", 55555) if name == "peername" else default

        def write(self, data: bytes) -> None:
            self.writes += 1
            if self.fail_write and self.writes > self.fail_after_writes:
                raise BrokenPipeError("simulated client disconnect during write")

        async def drain(self) -> None:
            if self.stall_drain and self.writes > self.fail_after_writes:
                await asyncio.sleep(30.0)

        def close(self) -> None:
            self.closed = True

        async def wait_closed(self) -> None:
            pass

    async def _run() -> None:
        # 1) Direct oversized readline -> 431 (P2-N5 / P2-8).
        tiny_reader = asyncio.StreamReader(limit=128)
        tiny_reader.feed_data(b"GET /" + b"a" * 512 + b" HTTP/1.1\r\n\r\n")
        tiny_reader.feed_eof()
        res_start_431 = await dp4._read_headers_block(tiny_reader, timeout_s=1.0)
        assert isinstance(res_start_431[0], int) and res_start_431[0] == 431

        tiny_reader2 = asyncio.StreamReader(limit=128)
        tiny_reader2.feed_data(b"GET /health HTTP/1.1\r\nX-Big: " + b"b" * 512 + b"\r\n\r\n")
        tiny_reader2.feed_eof()
        res_hdr_431 = await dp4._read_headers_block(tiny_reader2, timeout_s=1.0)
        assert isinstance(res_hdr_431[0], int) and res_hdr_431[0] == 431

        # 1b) Opus #44d-3 NIT 6: > 256 chunk trailer lines without blank line returns 400!
        trailer_reader = asyncio.StreamReader()
        trailer_reader.feed_data(b"0\r\n" + (b"X-T: 1\r\n" * (dp4.MAX_HEADER_LINES + 4)))
        trailer_reader.feed_eof()
        res_tr_400 = await dp4._read_chunked_request_body(trailer_reader, max_bytes=1024, timeout_s=1.0)
        assert isinstance(res_tr_400, tuple) and res_tr_400[0] == 400

        # 2) Direct & live P2-N3 slow-drip chunked body hits ONE total deadline -> 408!
        backend = MockBackend("card0", ready=True)
        unhealthy_backend = MockBackend("card1", ready=False)
        await backend.start()
        await unhealthy_backend.start()
        # Raw malformed-hex chunked upstream server (P2-N5).
        async def _bad_chunk_handler(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            try:
                await dp4._read_headers_block(r, timeout_s=2.0, strict_names=False)
                w.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                    b"ZZZ\r\nhello\r\n0\r\n\r\n"
                )
                await w.drain()
            except (OSError, asyncio.TimeoutError):
                pass
            finally:
                w.close()
                with contextlib.suppress(Exception):
                    await w.wait_closed()

        bad_srv = await asyncio.start_server(_bad_chunk_handler, "127.0.0.1", 0)
        bad_port = int(bad_srv.sockets[0].getsockname()[1])

        router = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                # 2 backends (1 healthy, 1 unhealthy) so max_attempts=2 exercises has_eligible_backend!
                backends=(backend.url, unhealthy_backend.url),
                header_timeout_s=0.20,
                body_timeout_s=0.20,
                client_drain_timeout_s=0.12,
                shutdown_grace_s=0.25,
                max_connections=4,
                max_retries=2,
                health_interval_s=30.0,
            )
        )
        # Dedicated router with long header_timeout_s=5.0 so max_connections=1 test never flakes (NIT 5).
        cap_router = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(backend.url,),
                header_timeout_s=5.0,
                shutdown_grace_s=0.25,
                max_connections=1,
                initial_healthy=True,
                health_interval_s=30.0,
            )
        )
        bad_router = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(f"http://127.0.0.1:{bad_port}",),
                initial_healthy=True,
                health_interval_s=30.0,
            )
        )
        idle_writer = None
        try:
            await router.start(run_initial_probe=True)
            await cap_router.start(run_initial_probe=False)
            await bad_router.start(run_initial_probe=False)
            assert router.state.healthy_count() == 1 and len(router.state.backends) == 2

            async def _wait_idle() -> None:
                for _ in range(50):
                    if router._active_connections == 0:
                        return
                    await asyncio.sleep(0.01)

            # 2a) P2-N3 unit: slow-drip chunked StreamReader hits ONE total deadline -> 408!
            slow_reader = asyncio.StreamReader()

            async def _drip_chunks() -> None:
                for _ in range(8):
                    await asyncio.sleep(0.06)
                    slow_reader.feed_data(b"1\r\na\r\n")
                slow_reader.feed_data(b"0\r\n\r\n")
                slow_reader.feed_eof()

            drip_task = asyncio.create_task(_drip_chunks())
            try:
                t0 = time.monotonic()
                res_slow = await dp4._read_chunked_request_body(
                    slow_reader, max_bytes=4096, timeout_s=0.18
                )
                assert (time.monotonic() - t0) < 0.8
                assert isinstance(res_slow, tuple) and res_slow[0] == 408
            finally:
                drip_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await drip_task

            # 2b) P2-N3 live TCP: slow-drip chunked request body gets 408 after ~0.20s total.
            t0 = time.monotonic()
            r_ch, w_ch = await asyncio.open_connection("127.0.0.1", router.bound_port)
            try:
                read_ch_task = asyncio.create_task(r_ch.read())
                w_ch.write(
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{router.bound_port}\r\n"
                    f"Transfer-Encoding: chunked\r\n\r\n".encode("latin-1")
                )
                await w_ch.drain()
                for _ in range(10):
                    await asyncio.sleep(0.06)
                    if read_ch_task.done():
                        break
                    try:
                        w_ch.write(b"1\r\na\r\n")
                        await w_ch.drain()
                    except (ConnectionError, OSError):
                        break
                try:
                    resp_ch = await asyncio.wait_for(read_ch_task, timeout=1.5)
                except (ConnectionError, OSError):
                    resp_ch = b""
            finally:
                w_ch.close()
                try:
                    await asyncio.wait_for(w_ch.wait_closed(), timeout=0.25)
                except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError, asyncio.CancelledError):
                    pass
            dt_ch = time.monotonic() - t0
            assert dt_ch < 1.5, f"slow-drip chunked body took too long: {dt_ch:.2f}s"
            assert resp_ch.startswith(b"HTTP/1.1 408 ")
            await _wait_idle()

            # 3) Header slowloris deadline closes promptly.
            t0 = time.monotonic()
            r_sl, w_sl = await asyncio.open_connection("127.0.0.1", router.bound_port)
            try:
                read_sl_task = asyncio.create_task(r_sl.read())
                w_sl.write(b"GET /health HTTP/1.1\r\n")
                await w_sl.drain()
                for i in range(10):
                    await asyncio.sleep(0.06)
                    if read_sl_task.done():
                        break
                    try:
                        w_sl.write(f"X-Slow-{i}: v\r\n".encode("latin-1"))
                        await w_sl.drain()
                    except (ConnectionError, OSError):
                        break
                try:
                    eof_bytes = await asyncio.wait_for(read_sl_task, timeout=1.5)
                except (ConnectionError, OSError):
                    eof_bytes = b""
                assert eof_bytes == b""
            finally:
                w_sl.close()
                try:
                    await asyncio.wait_for(w_sl.wait_closed(), timeout=0.25)
                except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError, asyncio.CancelledError):
                    pass
            assert (time.monotonic() - t0) < 1.5
            await _wait_idle()

            # 4) Oversized header (> 64 KiB) over live TCP returns 431.
            r_431, w_431 = await asyncio.open_connection("127.0.0.1", router.bound_port)
            try:
                big_hdr = (
                    b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Pad: "
                    + (b"z" * (70 * 1024))
                    + b"\r\n\r\n"
                )
                with contextlib.suppress(ConnectionError, OSError):
                    w_431.write(big_hdr)
                    await w_431.drain()
                raw_431 = await asyncio.wait_for(r_431.read(), timeout=2.0)
                assert raw_431.startswith(b"HTTP/1.1 431 ")
            finally:
                w_431.close()
                try:
                    await asyncio.wait_for(w_431.wait_closed(), timeout=0.25)
                except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError, asyncio.CancelledError):
                    pass
            await _wait_idle()

            # 5) 405 (with JSON code=405, NIT 3), 400 on invalid method/target, and traversal (NIT 5).
            st_405, _, raw_405 = await _raw_http_request(router.bound_port, "TRACE", "/v1/models")
            assert st_405 == 405 and json.loads(raw_405)["error"]["code"] == 405
            await _wait_idle()
            st_badm, _, raw_badm = await _raw_http_request(router.bound_port, "B@D", "/v1/models")
            assert st_badm == 400 and json.loads(raw_badm)["error"]["code"] == 400
            await _wait_idle()
            st_abs, _, _ = await _raw_http_request(
                router.bound_port, "GET", "http://evil.example/v1/models"
            )
            assert st_abs == 400
            await _wait_idle()
            for trav in (
                "/v1/models/../engine/status",
                "/v1/models/%2e%2e/engine/status",
                "/v1/models/%2E%2E/engine/status",
                "/v1/models/foo%2fbar",
                "/v1/models/foo%2Fbar",
                "/v1/models/foo\\bar",
            ):
                st_tr, _, _ = await _raw_http_request(router.bound_port, "GET", trav)
                assert st_tr == 400, f"expected 400 for traversal target {trav!r}, got {st_tr}"
                await _wait_idle()

            # 6) 503 retry with NO remaining eligible candidate keeps failovers_total at +0!
            fo_before = router.state.failovers_total
            st_503, _, _ = await _raw_http_request(
                router.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"return_503": True, "messages": [{"role": "user", "content": "solo"}]}).encode(),
                headers={"Content-Type": "application/json"},
            )
            assert st_503 == 503
            assert router.state.failovers_total == fo_before, "no candidate left -> failovers must be +0"

            # 7) P2-9: client disconnect during header write leaves backend healthy=True & failovers +0!
            b_state = router.state.backends[0]
            errs_before = b_state.errors_total
            aborts_before = router.state.client_aborts_total
            fo_before = router.state.failovers_total
            dummy_reader = asyncio.StreamReader()
            fail_hdr_writer = _FakeClientWriter(fail_write=True)
            await router._proxy_request(
                method="POST",
                target="/v1/chat/completions",
                path_only="/v1/chat/completions",
                req_headers=[("Content-Type", "application/json")],
                connection_tokens=set(),
                body=b'{"messages":[{"role":"user","content":"hdr-drop"}]}',
                client_reader=dummy_reader,
                client_writer=fail_hdr_writer,  # type: ignore[arg-type]
            )
            assert b_state.healthy is True
            assert b_state.inflight == 0
            assert b_state.errors_total == errs_before
            assert router.state.failovers_total == fo_before
            assert router.state.client_aborts_total == aborts_before + 1

            # 8) P2-11 + NIT 6: stalled client drain times out, aborts transport, frees inflight!
            stalled_reader = asyncio.StreamReader()
            stalled_writer = _FakeClientWriter(stall_drain=True, fail_after_writes=1)
            t0 = time.monotonic()
            await router._proxy_request(
                method="POST",
                target="/v1/chat/completions",
                path_only="/v1/chat/completions",
                req_headers=[("Content-Type", "application/json")],
                connection_tokens=set(),
                body=b'{"stream":true,"messages":[{"role":"user","content":"stall"}]}',
                client_reader=stalled_reader,
                client_writer=stalled_writer,  # type: ignore[arg-type]
            )
            assert (time.monotonic() - t0) < 1.5
            assert b_state.healthy is True
            assert b_state.inflight == 0
            assert stalled_writer.transport.aborted is True
            assert router.state.client_aborts_total == aborts_before + 2

            # 9) Malformed hex in upstream chunk size handled cleanly without crash.
            r_bad, w_bad = await asyncio.open_connection("127.0.0.1", bad_router.bound_port)
            try:
                w_bad.write(
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{bad_router.bound_port}\r\n"
                    f"Content-Length: 2\r\n\r\n{{}}".encode("latin-1")
                )
                await w_bad.drain()
                raw_bad = await asyncio.wait_for(r_bad.read(), timeout=2.0)
                assert raw_bad.startswith(b"HTTP/1.1 200 ")
            finally:
                w_bad.close()
                with contextlib.suppress(Exception):
                    await w_bad.wait_closed()
            await asyncio.sleep(0.05)
            bad_b = bad_router.state.backends[0]
            assert bad_b.inflight == 0
            assert bad_b.errors_total >= 1
            assert bad_b.healthy is True

            # 10) --max-connections=1 (header_timeout_s=5.0, flake-free) returns 503 on 2nd socket!
            _r_hold, w_hold = await asyncio.open_connection("127.0.0.1", cap_router.bound_port)
            try:
                for _ in range(50):
                    if cap_router._active_connections >= 1:
                        break
                    await asyncio.sleep(0.01)
                assert cap_router._active_connections == 1
                r_cap, w_cap = await asyncio.open_connection("127.0.0.1", cap_router.bound_port)
                try:
                    cap_head = await asyncio.wait_for(r_cap.readuntil(b"\r\n\r\n"), timeout=1.5)
                    cap_body = b""
                    try:
                        cap_body = await asyncio.wait_for(r_cap.read(), timeout=1.5)
                    except (ConnectionError, OSError):
                        pass
                finally:
                    w_cap.close()
                    try:
                        await asyncio.wait_for(w_cap.wait_closed(), timeout=0.25)
                    except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError, asyncio.CancelledError):
                        pass
                assert cap_head.startswith(b"HTTP/1.1 503 ")
                assert b"connection limit" in cap_body
            finally:
                w_hold.close()
                try:
                    await asyncio.wait_for(w_hold.wait_closed(), timeout=0.25)
                except (asyncio.TimeoutError, ConnectionError, OSError, RuntimeError, asyncio.CancelledError):
                    pass
            for _ in range(50):
                if cap_router._active_connections == 0:
                    break
                await asyncio.sleep(0.01)
            st_ok, _, _ = await _raw_http_request(cap_router.bound_port, "GET", "/health")
            assert st_ok == 200

            # 11) P2-14: bounded stop() returns promptly even with an open idle client socket!
            _r_idle, idle_writer = await asyncio.open_connection("127.0.0.1", cap_router.bound_port)
            t_stop = time.monotonic()
            await cap_router.stop()
            assert (time.monotonic() - t_stop) < 1.5
        finally:
            if idle_writer is not None:
                idle_writer.close()
                with contextlib.suppress(Exception):
                    await idle_writer.wait_closed()
            await router.stop()
            await cap_router.stop()
            await bad_router.stop()
            bad_srv.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(bad_srv.wait_closed(), timeout=0.5)
            await backend.stop()
            await unhealthy_backend.stop()

    asyncio.run(_run())


def test_p0_2_api_key_auth_bearer_x_api_key_probes_and_bind_warning(monkeypatch):
    """Opus Deep Audit #1 P0-2: optional constant-time API key auth + non-loopback warning."""
    secret = "banz-audit1-secret-token-99"

    # 1) Env / CLI resolution & control-char fail-closed validation.
    monkeypatch.delenv("BANZ_API_KEY", raising=False)
    assert dp4.resolve_api_key(None) == ""
    monkeypatch.setenv("BANZ_API_KEY", f"  {secret}  ")
    assert dp4.resolve_api_key(None) == secret
    assert dp4.resolve_api_key("cli-override") == "cli-override"
    assert dp4.resolve_api_key("") == ""
    assert dp4.main(["--api-key", "bad\nkey"]) == 2
    assert dp4.main(["--api-key", "bad\x00key"]) == 2

    # 2) Secret must never appear in RouterConfig repr.
    cfg_repr = repr(dp4.RouterConfig(api_key=secret))
    assert secret not in cfg_repr

    # 3) Non-loopback unauthenticated bind warning.
    for lo in ("127.0.0.1", "127.0.0.2", "::1", "[::1]", "localhost"):
        assert dp4.format_unauthenticated_bind_warning(lo, 18274) is None
    for pub in ("0.0.0.0", "::", "198.51.100.1"):
        w = dp4.format_unauthenticated_bind_warning(pub, 18274)
        assert w is not None and "WARNING" in w and "BANZ_API_KEY" in w

    # 4) Constant-time header parser edge cases (case-insensitive Bearer, anti-duplicate smuggling).
    assert dp4.is_request_authorized([], "") is True
    assert dp4.is_request_authorized([], secret) is False
    assert dp4.is_request_authorized([("Authorization", f"Bearer {secret}")], secret) is True
    assert dp4.is_request_authorized([("authorization", f"bEaReR  {secret} ")], secret) is True
    assert dp4.is_request_authorized([("X-API-Key", secret)], secret) is True
    assert dp4.is_request_authorized([("x-api-key", f" {secret} ")], secret) is True
    assert dp4.is_request_authorized([("Authorization", secret)], secret) is False
    assert dp4.is_request_authorized([("Authorization", f"Basic {secret}")], secret) is False
    assert dp4.is_request_authorized([("Authorization", "Bearer ")], secret) is False
    assert dp4.is_request_authorized([("Authorization", f"Bearer {secret[:-1]}")], secret) is False
    assert dp4.is_request_authorized([("x-api-key", secret + "x")], secret) is False
    # Stale x-api-key paired with valid Bearer matches banz-f1-server semantics.
    assert (
        dp4.is_request_authorized(
            [("x-api-key", "stale-wrong"), ("Authorization", f"Bearer {secret}")],
            secret,
        )
        is True
    )
    # Duplicate same-name auth headers rejected (anti-smuggling).
    assert (
        dp4.is_request_authorized(
            [("Authorization", "Bearer wrong"), ("Authorization", f"Bearer {secret}")],
            secret,
        )
        is False
    )
    assert (
        dp4.is_request_authorized(
            [("x-api-key", "wrong"), ("x-api-key", secret)],
            secret,
        )
        is False
    )

    async def _run() -> None:
        mb = MockBackend("authcard0", ready=True)
        await mb.start()
        open_rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(mb.url,),
                initial_healthy=True,
                health_interval_s=30.0,
                api_key="",
            )
        )
        auth_rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(mb.url,),
                initial_healthy=True,
                health_interval_s=30.0,
                api_key=secret,
            )
        )
        strict_rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(mb.url,),
                initial_healthy=True,
                health_interval_s=30.0,
                api_key=secret,
                auth_protect_health=True,
            )
        )
        try:
            await open_rtr.start(run_initial_probe=False)
            await auth_rtr.start(run_initial_probe=False)
            await strict_rtr.start(run_initial_probe=False)

            payload = json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode()

            # Auth disabled -> open behavior preserved.
            st_o, _, raw_o = await _raw_http_request(
                open_rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                payload,
                headers={"Content-Type": "application/json"},
            )
            assert st_o == 200 and json.loads(raw_o)["card"] == "authcard0"
            st_oh, _, raw_oh = await _raw_http_request(open_rtr.bound_port, "GET", "/health")
            assert st_oh == 200 and json.loads(raw_oh)["auth_enabled"] is False

            # Auth enabled -> /health and /ready remain accessible without credentials.
            for probe_path in ("/health", "/ready"):
                st_p, _, raw_p = await _raw_http_request(auth_rtr.bound_port, "GET", probe_path)
                assert st_p == 200
                assert secret.encode() not in raw_p
                assert json.loads(raw_p)["auth_enabled"] is True

            # Missing credentials -> 401 on /v1/*, /api/*, /metrics, and /v1/engine/*.
            for method, path in (
                ("POST", "/v1/chat/completions"),
                ("POST", "/v1/messages"),
                ("GET", "/v1/models"),
                ("GET", "/api/tags"),
                ("GET", "/metrics"),
                ("GET", "/v1/engine/status"),
            ):
                body = payload if method == "POST" else b""
                st_u, hdr_u, raw_u = await _raw_http_request(auth_rtr.bound_port, method, path, body)
                assert st_u == 401, f"expected 401 for {method} {path}, got {st_u}"
                assert hdr_u.get("www-authenticate") == "Bearer"
                assert secret.encode() not in raw_u
                doc_u = json.loads(raw_u)
                assert doc_u["error"]["type"] == "authentication_error"
                if path.startswith("/v1/messages"):
                    assert doc_u["type"] == "error"
                else:
                    assert doc_u["error"]["code"] == 401

            # Wrong credentials -> 401 for both Bearer and x-api-key.
            for bad_hdrs in (
                {"Authorization": "Bearer wrong-token"},
                {"x-api-key": "wrong-token"},
            ):
                st_w, _, _ = await _raw_http_request(
                    auth_rtr.bound_port, "POST", "/v1/chat/completions", payload, headers=bad_hdrs
                )
                assert st_w == 401

            # Expect: 100-continue without auth gets immediate 401 (never 100 Continue).
            r_exp, w_exp = await asyncio.open_connection("127.0.0.1", auth_rtr.bound_port)
            try:
                w_exp.write(
                    f"POST /v1/chat/completions HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{auth_rtr.bound_port}\r\n"
                    f"Content-Length: 100\r\n"
                    f"Expect: 100-continue\r\n\r\n".encode("latin-1")
                )
                await w_exp.drain()
                raw_exp = await asyncio.wait_for(r_exp.read(), timeout=1.5)
                assert raw_exp.startswith(b"HTTP/1.1 401 ") and b"100 Continue" not in raw_exp
            finally:
                w_exp.close()
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(w_exp.wait_closed(), timeout=0.25)

            # Valid Authorization: Bearer (and lowercase bearer) -> 200 on inference & /metrics, 403 on admin.
            st_b1, _, _ = await _raw_http_request(
                auth_rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                payload,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {secret}"},
            )
            assert st_b1 == 200
            st_b2, _, _ = await _raw_http_request(
                auth_rtr.bound_port,
                "GET",
                "/v1/models",
                headers={"Authorization": f"bearer {secret}"},
            )
            assert st_b2 == 200
            st_adm, _, _ = await _raw_http_request(
                auth_rtr.bound_port,
                "GET",
                "/v1/engine/status",
                headers={"Authorization": f"Bearer {secret}"},
            )
            assert st_adm == 403

            # Valid x-api-key -> 200 on Anthropic /v1/messages & OpenAI /v1/chat/completions.
            st_x1, _, _ = await _raw_http_request(
                auth_rtr.bound_port,
                "POST",
                "/v1/messages",
                payload,
                headers={"Content-Type": "application/json", "x-api-key": secret},
            )
            assert st_x1 == 200
            st_m, _, raw_m = await _raw_http_request(
                auth_rtr.bound_port, "GET", "/metrics", headers={"x-api-key": secret}
            )
            assert st_m == 200
            assert secret.encode() not in raw_m
            assert b"banz_dp4_router_auth_rejections_total 9" in raw_m

            # Optional --auth-protect-health locks down /health and /ready too.
            st_sh0, _, _ = await _raw_http_request(strict_rtr.bound_port, "GET", "/health")
            assert st_sh0 == 401
            st_sr0, _, _ = await _raw_http_request(strict_rtr.bound_port, "GET", "/ready")
            assert st_sr0 == 401
            st_sh1, _, _ = await _raw_http_request(
                strict_rtr.bound_port, "GET", "/health", headers={"x-api-key": secret}
            )
            assert st_sh1 == 200
        finally:
            await open_rtr.stop()
            await auth_rtr.stop()
            await strict_rtr.stop()
            await mb.stop()

    asyncio.run(_run())


def test_deep_audit_dp4_router_fixes(monkeypatch: pytest.MonkeyPatch):
    """Covers OPUS_DEEP_AUDIT_ROUTERS findings for banz_dp4_router.py:
    P0-1 billing header skip in system prefix hashing
    P0-2 spill-max-body-bytes keeping long-context turns on warm card
    P1-3 health hysteresis (3 down / 2 up) + no penalty on pre-header EOF
    P2-4 skip prefix hashing/LRU recording on /v1/messages/count_tokens
    P2-5 zero per-chunk asyncio.wait task creation during streaming
    P2-6 dedicated --first-byte-timeout with zero retry after timeout
    """
    # --- P0-1: billing header with rotating cch= produces identical prefix hash ---
    sys_body = "You are Claude Code, an interactive coding assistant. " * 400
    u_turn = [{"role": "user", "content": "Inspect the router prefix hash behavior."}]

    # (a) list-of-text-blocks system (Claude Code format)
    b_list_1 = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli; cch=AAAA1111"},
            {"type": "text", "text": sys_body, "cache_control": {"type": "ephemeral"}},
        ],
        "messages": u_turn,
    }).encode("utf-8")
    b_list_2 = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cc_entrypoint=cli; cch=BBBB2222"},
            {"type": "text", "text": sys_body, "cache_control": {"type": "ephemeral"}},
        ],
        "messages": u_turn,
    }).encode("utf-8")
    b_list_no_hdr = json.dumps({
        "system": [{"type": "text", "text": sys_body, "cache_control": {"type": "ephemeral"}}],
        "messages": u_turn,
    }).encode("utf-8")
    k1 = dp4.extract_prefix_hash(b_list_1)
    k2 = dp4.extract_prefix_hash(b_list_2)
    k0 = dp4.extract_prefix_hash(b_list_no_hdr)
    assert k1 is not None and k1 == k2 == k0

    # (b) multi-line text block and plain string system
    b_str_1 = json.dumps({
        "system": f"X-Anthropic-Billing-Header: cch=1111\n{sys_body}",
        "messages": u_turn,
    }).encode("utf-8")
    b_str_2 = json.dumps({
        "system": f"x-anthropic-billing-header: cch=9999\r\n{sys_body}",
        "messages": u_turn,
    }).encode("utf-8")
    assert dp4.extract_prefix_hash(b_str_1) == dp4.extract_prefix_hash(b_str_2) == k0

    # Distinct user prompt still yields a distinct prefix key
    b_other = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cch=AAAA1111"},
            {"type": "text", "text": sys_body},
        ],
        "messages": [{"role": "user", "content": "A completely different prompt."}],
    }).encode("utf-8")
    assert dp4.extract_prefix_hash(b_other) != k1

    # --- P0-2: spill_max_body_bytes keeps long prompts on warm card while small prompts spill ---
    cfg_p02 = dp4.RouterConfig(
        backends=(
            "http://127.0.0.1:18100",
            "http://127.0.0.1:18101",
            "http://127.0.0.1:18102",
            "http://127.0.0.1:18103",
        ),
        sticky_slack=1,
        spill_max_body_bytes=32 * 1024,
        initial_healthy=True,
    )
    st_p02 = dp4.Dp4RouterState(cfg_p02)
    st_p02.record_prefix("sess-key", 1)
    # Warm card 1 has inflight=1, cards 0/2/3 are idle (inflight=0).
    st_p02.backends[1].inflight = 1

    # Small body (< 32 KiB) spills to an idle card (Q4 preserved).
    small_pick = st_p02.acquire_backend("sess-key", body_bytes=4096)
    assert small_pick is not None
    small_b, small_hit = small_pick
    assert small_b.index != 1 and not small_hit and st_p02.last_acquire_q4_spill is True
    st_p02.release_backend(small_b)

    # Large body (>= 32 KiB) stays on warm card 1 within sticky_slack=1 (P0-2).
    large_pick = st_p02.acquire_backend("sess-key", body_bytes=32 * 1024)
    assert large_pick is not None
    large_b, large_hit = large_pick
    assert large_b.index == 1 and large_hit is True and st_p02.last_acquire_q4_spill is False
    st_p02.release_backend(large_b)

    # spill_max_body_bytes=0 disables spilling even for tiny bodies.
    cfg_nospill = dp4.RouterConfig(
        backends=("http://127.0.0.1:18100", "http://127.0.0.1:18101"),
        sticky_slack=1,
        spill_max_body_bytes=0,
        initial_healthy=True,
    )
    st_ns = dp4.Dp4RouterState(cfg_nospill)
    st_ns.record_prefix("tiny-key", 1)
    st_ns.backends[1].inflight = 1
    ns_pick = st_ns.acquire_backend("tiny-key", body_bytes=64)
    assert ns_pick is not None and ns_pick[0].index == 1 and ns_pick[1] is True
    st_ns.release_backend(ns_pick[0])

    # CLI validation for new P0-2, P1-3, P2-6 flags.
    for bad_args in (
        ["--spill-max-body-bytes", "-1"],
        ["--unhealthy-threshold", "0"],
        ["--recovery-threshold", "0"],
        ["--first-byte-timeout", "0"],
        ["--first-byte-timeout", "nan"],
    ):
        assert dp4.main(bad_args) == 2

    parsed_ok = dp4.build_arg_parser().parse_args([
        "--spill-max-body-bytes", "65536",
        "--unhealthy-threshold", "4",
        "--recovery-threshold", "3",
        "--first-byte-timeout", "12.5",
    ])
    assert parsed_ok.spill_max_body_bytes == 65536
    assert parsed_ok.unhealthy_threshold == 4
    assert parsed_ok.recovery_threshold == 3
    assert parsed_ok.first_byte_timeout == 12.5

    # --- Live async checks: P0-1 sticky, P1-3 hysteresis + EOF, P2-4 count_tokens, P2-5 wait(), P2-6 timeout ---
    async def _run() -> None:
        # Custom minimal backend supporting pre-header EOF and multi-chunk SSE.
        eof_once = {"armed": False}
        attempt_log: list[str] = []

        class AuditBackend:
            def __init__(self, name: str) -> None:
                self.name = name
                self.ready = True
                self.delay_s = 0.0
                self.server: asyncio.AbstractServer | None = None
                self.port = 0

            @property
            def url(self) -> str:
                return f"http://127.0.0.1:{self.port}"

            async def start(self) -> None:
                self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
                self.port = self.server.sockets[0].getsockname()[1]

            async def stop(self) -> None:
                if self.server is not None:
                    self.server.close()
                    await self.server.wait_closed()

            async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    head = await dp4._read_headers_block(reader, 5.0)
                    if isinstance(head[0], int):
                        return
                    sline, hdrs = head
                    parts = sline.decode("latin-1").strip().split(" ")
                    target = parts[1].split("?", 1)[0]
                    cl = 0
                    for hk, hv in hdrs:
                        if hk.lower() == "content-length":
                            cl = int(hv)
                    raw_body = await reader.readexactly(cl) if cl > 0 else b""
                    if target in ("/ready", "/health"):
                        code = 200 if self.ready else 503
                        await dp4._write_simple_response(writer, code, b'{"ready":true}' if self.ready else b'{"ready":false}')
                        return
                    attempt_log.append(f"{self.name}:{target}")
                    if eof_once["armed"] and self.name == "b0":
                        eof_once["armed"] = False
                        writer.close()
                        await writer.wait_closed()
                        return
                    doc = json.loads(raw_body) if raw_body else {}
                    if self.delay_s > 0:
                        await asyncio.sleep(self.delay_s)
                    if doc.get("many_chunks"):
                        writer.write(
                            b"HTTP/1.1 200 OK\r\n"
                            b"Content-Type: text/event-stream\r\n"
                            b"Transfer-Encoding: chunked\r\n"
                            b"Connection: close\r\n\r\n"
                        )
                        await writer.drain()
                        for idx in range(20):
                            ev = f'data: {{"i":{idx}}}\n\n'.encode("utf-8")
                            writer.write(f"{len(ev):x}\r\n".encode("ascii") + ev + b"\r\n")
                            await writer.drain()
                        writer.write(b"0\r\n\r\n")
                        await writer.drain()
                        return
                    out = json.dumps({"card": self.name, "path": target, "input_tokens": 42}).encode("utf-8")
                    await dp4._write_simple_response(writer, 200, out)
                except (ConnectionError, OSError, asyncio.IncompleteReadError):
                    pass
                finally:
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()

        b0 = AuditBackend("b0")
        b1 = AuditBackend("b1")
        await b0.start()
        await b1.start()
        cfg = dp4.RouterConfig(
            host="127.0.0.1",
            port=0,
            backends=(b0.url, b1.url),
            health_interval_s=3600.0,
            health_timeout_s=1.0,
            read_timeout_s=5.0,
            first_byte_timeout_s=0.18,
            unhealthy_threshold=3,
            recovery_threshold=2,
            max_retries=1,
            sticky_slack=1,
        )
        rtr = dp4.BanzDp4Router(cfg)
        await rtr.start(run_initial_probe=True)
        try:
            # Initial probe marks both healthy immediately on 1 success.
            assert rtr.state.backends[0].healthy is True
            assert rtr.state.backends[1].healthy is True

            # P2-4: /v1/messages/count_tokens proxies 200 without hashing or populating prefix_lru.
            st_ct, hdr_ct, raw_ct = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages/count_tokens",
                b_list_1,
                headers={"Content-Type": "application/json"},
            )
            assert st_ct == 200 and json.loads(raw_ct)["input_tokens"] == 42
            assert hdr_ct.get("x-banz-prefix-hit") == "0"
            assert len(rtr.state.prefix_lru) == 0
            assert rtr.state.prefix_hits_total == 0 and rtr.state.prefix_misses_total == 0

            # P0-1 live sticky: two /v1/messages turns with different cch= hit same card.
            st_m1, hdr_m1, raw_m1 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                b_list_1,
                headers={"Content-Type": "application/json"},
            )
            assert st_m1 == 200 and hdr_m1.get("x-banz-prefix-hit") == "0"
            first_card = json.loads(raw_m1)["card"]
            st_m2, hdr_m2, raw_m2 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                b_list_2,
                headers={"Content-Type": "application/json"},
            )
            assert st_m2 == 200 and hdr_m2.get("x-banz-prefix-hit") == "1"
            assert json.loads(raw_m2)["card"] == first_card

            # P1-3 probe hysteresis: 2 failures keep b1 healthy; 3rd drops it; 1 success keeps it down; 2nd recovers.
            b1.ready = False
            await rtr.probe_all_once()
            assert rtr.state.backends[1].healthy is True and rtr.state.backends[1].consecutive_failures == 1
            await rtr.probe_all_once()
            assert rtr.state.backends[1].healthy is True and rtr.state.backends[1].consecutive_failures == 2
            await rtr.probe_all_once()
            assert rtr.state.backends[1].healthy is False and rtr.state.backends[1].consecutive_failures == 3
            b1.ready = True
            await rtr.probe_all_once()
            assert rtr.state.backends[1].healthy is False and rtr.state.backends[1].consecutive_successes == 1
            await rtr.probe_all_once()
            assert rtr.state.backends[1].healthy is True and rtr.state.backends[1].consecutive_successes == 2

            # P1-3 pre-header EOF does NOT mark b0 unhealthy or bump consecutive_failures.
            rtr.state.backends[0].consecutive_failures = 0
            rtr.state.record_prefix("eof-key", 0)
            eof_body = json.dumps({"messages": [{"role": "user", "content": "eof-probe-msg"}]}).encode("utf-8")
            eof_hash = dp4.extract_prefix_hash(eof_body)
            assert eof_hash is not None
            rtr.state.record_prefix(eof_hash, 0)
            eof_once["armed"] = True
            st_eof, _, raw_eof = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                eof_body,
                headers={"Content-Type": "application/json"},
            )
            assert st_eof == 200 and json.loads(raw_eof)["card"] == "b1"
            assert rtr.state.backends[0].healthy is True
            assert rtr.state.backends[0].consecutive_failures == 0

            # P2-5: 20-chunk SSE stream does NOT call asyncio.wait per chunk (only connect/drain).
            wait_calls = 0
            real_wait = asyncio.wait

            async def _counting_wait(*args, **kwargs):
                nonlocal wait_calls
                wait_calls += 1
                return await real_wait(*args, **kwargs)

            monkeypatch.setattr(asyncio, "wait", _counting_wait)
            st_sse, _, raw_sse = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"many_chunks": True, "messages": [{"role": "user", "content": "stream"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            monkeypatch.undo()
            assert st_sse == 200 and b'"i":19' in raw_sse
            assert wait_calls <= 2, f"expected <=2 asyncio.wait calls for 20-chunk stream, got {wait_calls}"

            # P2-6: first_byte_timeout_s fires 504 with ZERO failover retries even when sibling is healthy.
            b0.delay_s = 0.55
            b1.delay_s = 0.55
            attempt_log.clear()
            fo_before = rtr.state.failovers_total
            t0 = time.monotonic()
            st_to, _, raw_to = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                json.dumps({"messages": [{"role": "user", "content": "slow-prefill"}]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            dt = time.monotonic() - t0
            assert st_to == 504, f"expected 504, got {st_to}: {raw_to!r}"
            assert len(attempt_log) == 1, f"expected 1 backend attempt (no retry after timeout), got {attempt_log}"
            assert rtr.state.failovers_total == fo_before
            assert dt < 1.5, f"first_byte_timeout should abort quickly (<1.5s), took {dt:.2f}s"
        finally:
            await rtr.stop()
            await b0.stop()
            await b1.stop()

    asyncio.run(_run())


def test_w7_system_prefix_affinity():
    """Wave-7 secondary system+tools prefix affinity (extract_prefix_hashes + 2-tier acquire)."""
    # 1) Short system+tools (< 512 normalized UTF-8 bytes) -> system_hash is None, full_hash populated.
    short_body = json.dumps({
        "system": "You are a concise assistant.",
        "messages": [{"role": "user", "content": "Hello"}],
    }).encode("utf-8")
    fh_short, sh_short = dp4.extract_prefix_hashes(short_body)
    assert fh_short is not None and sh_short is None
    assert dp4.extract_prefix_hash(short_body) == fh_short

    # 2) --prefix-bytes 0 disables both hashes.
    assert dp4.extract_prefix_hashes(short_body, max_prefix_bytes=0) == (None, None)

    # 3) Long system+tools (>= 512 B) with rotating billing header and DIFFERENT user turns:
    #    full_hash differs, system_hash is IDENTICAL across both turns AND across cch= rotation.
    big_sys = "You are Claude Code running on Intel Gaudi 2 with deterministic FP8 weights. " * 20
    assert len(big_sys.encode("utf-8")) > 512
    tools = [{"name": "Bash"}, {"name": "Read"}, {"name": "Edit"}]
    sess_a = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=AAAA1111"},
            {"type": "text", "text": big_sys, "cache_control": {"type": "ephemeral"}},
        ],
        "tools": tools,
        "messages": [{"role": "user", "content": "Session A prompt: inspect scheduler."}],
    }).encode("utf-8")
    sess_b = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=BBBB2222"},
            {"type": "text", "text": big_sys, "cache_control": {"type": "ephemeral"}},
        ],
        "tools": tools,
        "messages": [{"role": "user", "content": "Subagent B prompt: run unit tests."}],
    }).encode("utf-8")
    sess_diff_tools = json.dumps({
        "system": [{"type": "text", "text": big_sys}],
        "tools": [{"name": "Bash"}],
        "messages": [{"role": "user", "content": "Subagent C prompt: grep code."}],
    }).encode("utf-8")
    fh_a, sh_a = dp4.extract_prefix_hashes(sess_a)
    fh_b, sh_b = dp4.extract_prefix_hashes(sess_b)
    fh_c, sh_c = dp4.extract_prefix_hashes(sess_diff_tools)
    assert fh_a is not None and fh_b is not None and fh_a != fh_b
    assert sh_a is not None and sh_a == sh_b
    assert sh_c is not None and sh_c != sh_a
    assert fh_a != sh_a  # distinct domain separator

    # 4) Priority 1 (full_hash) vs Priority 2 (system_hash) + multi-card least-busy warm fan-out.
    cfg = dp4.RouterConfig(
        backends=(
            "http://127.0.0.1:18284",
            "http://127.0.0.1:18285",
            "http://127.0.0.1:18286",
            "http://127.0.0.1:18287",
        ),
        sticky_slack=1,
        spill_max_body_bytes=32 * 1024,
        initial_healthy=True,
    )
    st = dp4.Dp4RouterState(cfg)
    st.record_prefix(fh_a, 2)
    st.record_system_prefix(sh_a, 1)
    st.record_system_prefix(sh_a, 2)

    # Priority 1 hits card 2 even though card 1 also holds system_hash.
    p1 = st.acquire_backend(fh_a, system_key=sh_a, body_bytes=40 * 1024)
    assert p1 is not None and p1[0].index == 2 and p1[1] is True
    assert st.last_acquire_hit_kind == "full" and st.system_prefix_hits_total == 0

    # Priority 2 (new subagent fh_b misses full_hash, hits system_hash): card 2 has inflight=1,
    # warm card 1 is idle (inflight=0) -> picks least-busy warm card 1!
    p2 = st.acquire_backend(fh_b, system_key=sh_a, body_bytes=40 * 1024)
    assert p2 is not None and p2[0].index == 1 and p2[1] is True
    assert st.last_acquire_hit_kind == "system" and st.system_prefix_hits_total == 1

    # When both warm cards (1 and 2) have inflight=1 and cards 0/3 are idle (inflight=0):
    # - v1.10: a new chat shares only the system prompt with the warm cards and reads its own text anyway, so even
    #   a large prompt (>= 32 KiB) goes to an idle card instead of waiting on a busy one.
    p3 = st.acquire_backend("fh-large-sub", system_key=sh_a, body_bytes=40 * 1024)
    assert p3 is not None and p3[0].index in (0, 3) and p3[1] is False
    assert st.last_acquire_hit_kind == "miss" and st.system_prefix_hits_total == 1
    st.rollback_provisional_affinity(st.last_provisional_affinity)
    st.release_backend(p3[0])

    # - Small prompt (< 32 KiB) spills to an idle cold card (0 or 3) to preserve B=1 DFlash2!
    p4 = st.acquire_backend("fh-small-sub", system_key=sh_a, body_bytes=2048)
    assert p4 is not None and p4[0].index in (0, 3) and p4[1] is False
    assert st.last_acquire_hit_kind == "miss"
    st.release_backend(p4[0])

    # When ALL warm cards exceed min_inflight + sticky_slack (inflight=2 vs idle 0), spreads to cold card!
    st.backends[1].inflight = 2
    st.backends[2].inflight = 2
    p5 = st.acquire_backend("fh-overflow", system_key=sh_a, body_bytes=40 * 1024)
    assert p5 is not None and p5[0].index in (0, 3) and p5[1] is False
    assert st.last_acquire_hit_kind == "miss"
    st.release_backend(p5[0])
    st.backends[1].inflight = 0
    st.backends[2].inflight = 0

    # 5) Live HTTP verification: /health, /metrics, X-Banz-Prefix-Hit-Kind, and /v1/messages/count_tokens skip.
    async def _run_live() -> None:
        backends = [MockBackend(f"card{i}", ready=True) for i in range(4)]
        for b in backends:
            await b.start()
        lcfg = dp4.RouterConfig(
            host="127.0.0.1",
            port=0,
            backends=tuple(b.url for b in backends),
            health_interval_s=3600.0,
            sticky_slack=1,
        )
        rtr = dp4.BanzDp4Router(lcfg)
        await rtr.start(run_initial_probe=True)
        try:
            # count_tokens must NOT populate system_prefix_lru or increment counters.
            st_ct, _, _ = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages/count_tokens",
                sess_a,
                headers={"Content-Type": "application/json"},
            )
            assert st_ct == 200
            assert len(rtr.state.prefix_lru) == 0 and len(rtr.state.system_prefix_lru) == 0
            assert rtr.state.system_prefix_hits_total == 0

            # Turn 1 (Session A): cold miss warms card X for both full_hash and system_hash.
            st1, hdr1, raw1 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                sess_a,
                headers={"Content-Type": "application/json"},
            )
            assert st1 == 200
            assert hdr1.get("x-banz-prefix-hit") == "0"
            assert hdr1.get("x-banz-prefix-hit-kind") == "miss"
            warm_card = json.loads(raw1)["card"]

            # Turn 2 (brand-new Subagent B, same system+tools, rotated cch=, NEW user prompt):
            # hits the exact same warm card via secondary system_hash!
            st2, hdr2, raw2 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                sess_b,
                headers={"Content-Type": "application/json"},
            )
            assert st2 == 200
            assert json.loads(raw2)["card"] == warm_card
            assert hdr2.get("x-banz-prefix-hit") == "1"
            assert hdr2.get("x-banz-prefix-hit-kind") == "system"

            # Turn 3 (Session A continuation): hits warm_card via full_hash (not system_hash).
            st3, hdr3, raw3 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                sess_a,
                headers={"Content-Type": "application/json"},
            )
            assert st3 == 200
            assert json.loads(raw3)["card"] == warm_card
            assert hdr3.get("x-banz-prefix-hit") == "1"
            assert hdr3.get("x-banz-prefix-hit-kind") == "full"

            # Verify /health and /metrics expose system_prefix_hits_total == 1.
            st_h, _, raw_h = await _raw_http_request(rtr.bound_port, "GET", "/health")
            assert st_h == 200
            hj = json.loads(raw_h)
            assert hj["system_prefix_hits_total"] == 1
            assert hj["system_prefix_cache_entries"] == 1
            assert hj["prefix_hits_total"] == 2
            st_m, _, raw_m = await _raw_http_request(rtr.bound_port, "GET", "/metrics")
            assert st_m == 200
            assert b"banz_dp4_router_system_prefix_hits_total 1" in raw_m
            assert b"banz_dp4_router_system_prefix_cache_entries 1" in raw_m
        finally:
            await rtr.stop()
            for b in backends:
                await b.stop()

    asyncio.run(_run_live())


def test_w23_r3_cold_spill_defaults_and_full_hit_colocate():
    """W23-R3 Fix 1: 8 KiB spill default, sticky_slack=2 default, and full-hit colocate opt-in."""
    backends = (
        "http://127.0.0.1:18284",
        "http://127.0.0.1:18285",
        "http://127.0.0.1:18286",
        "http://127.0.0.1:18287",
    )
    # 1) Verify updated defaults on constants, RouterConfig, and CLI parser.
    assert dp4.DEFAULT_SPILL_MAX_BODY_BYTES == 8192
    assert dp4.DEFAULT_STICKY_SLACK == 2
    assert dp4.DEFAULT_PREFIX_LEADING_SYSTEM_BYTES == 8192
    default_cfg = dp4.RouterConfig(backends=backends, initial_healthy=True)
    assert default_cfg.spill_max_body_bytes == 8192
    assert default_cfg.sticky_slack == 2
    assert default_cfg.sticky_allow_colocate_over_idle is False
    assert default_cfg.sticky_allow_colocate_over_idle_for_full_hit is False

    ap = dp4.build_arg_parser()
    parsed_def = ap.parse_args([])
    assert parsed_def.spill_max_body_bytes == 8192
    assert parsed_def.sticky_slack == 2
    assert parsed_def.prefix_leading_system_bytes == 8192
    assert parsed_def.sticky_allow_colocate_over_idle_for_full_hit is False
    parsed_opt = ap.parse_args([
        "--spill-max-body-bytes", "4096",
        "--sticky-slack", "3",
        "--prefix-leading-system-bytes", "4096",
        "--sticky-allow-colocate-over-idle-for-full-hit",
    ])
    assert parsed_opt.spill_max_body_bytes == 4096
    assert parsed_opt.sticky_slack == 3
    assert parsed_opt.prefix_leading_system_bytes == 4096
    assert parsed_opt.sticky_allow_colocate_over_idle_for_full_hit is True
    assert dp4.main(["--prefix-leading-system-bytes", "-1"]) == 2

    # 2) Warm <8K-token Auto-Team turn (~12 KiB - 24 KiB, previously spilled under 32 KiB threshold)
    #    NOW sticks to warm card over idle backends up to sticky_slack=2 (inflight 0, 1, 2)!
    st = dp4.Dp4RouterState(default_cfg)
    assert st.status_payload()["spill_max_body_bytes"] == 8192
    assert st.status_payload()["sticky_slack"] == 2
    assert st.status_payload()["sticky_allow_colocate_over_idle_for_full_hit"] is False
    st.record_prefix("autoteam-4k-turn", 2)

    # Turn 1 (warm idle): hits card 2 (inflight=1, cards 0/1/3 idle).
    p1 = st.acquire_backend("autoteam-4k-turn", body_bytes=12 * 1024)
    assert p1 is not None and p1[0].index == 2 and p1[1] is True
    # Turn 2 (16 KiB < 32 KiB, warm card inflight=1, idle cards exist): STICKS to card 2!
    p2 = st.acquire_backend("autoteam-4k-turn", body_bytes=16 * 1024)
    assert p2 is not None and p2[0].index == 2 and p2[1] is True
    assert st.last_acquire_q4_spill is False and st.last_acquire_hit_kind == "full"
    # Turn 3 (12 KiB, warm card inflight=2 <= min_inflight(0) + sticky_slack(2)): STICKS to card 2!
    p3 = st.acquire_backend("autoteam-4k-turn", body_bytes=12 * 1024)
    assert p3 is not None and p3[0].index == 2 and p3[1] is True
    # Turn 4 (warm card inflight=3 > 0 + 2): cleanly overflows to an idle card.
    p4 = st.acquire_backend("autoteam-4k-turn", body_bytes=12 * 1024)
    assert p4 is not None and p4[0].index != 2 and p4[1] is False
    for px in (p1, p2, p3, p4):
        st.release_backend(px[0])

    # 3) Opt-in sticky_allow_colocate_over_idle_for_full_hit=True lets even tiny (<8 KiB) full_hash
    #    turns colocate over idle cards while tiny secondary system_hash turns still spill.
    st_fh = dp4.Dp4RouterState(
        dp4.RouterConfig(
            backends=backends,
            sticky_slack=2,
            spill_max_body_bytes=8192,
            sticky_allow_colocate_over_idle_for_full_hit=True,
            initial_healthy=True,
        )
    )
    assert st_fh.status_payload()["sticky_allow_colocate_over_idle_for_full_hit"] is True
    st_fh.record_prefix("tiny-full", 1)
    st_fh.record_system_prefix("tiny-sys", 1)
    st_fh.backends[1].inflight = 1  # cards 0/2/3 idle

    fh_pick = st_fh.acquire_backend("tiny-full", system_key="tiny-sys", body_bytes=512)
    assert fh_pick is not None and fh_pick[0].index == 1 and fh_pick[1] is True
    assert st_fh.last_acquire_hit_kind == "full"
    st_fh.release_backend(fh_pick[0])

    # New subagent (misses full_hash, matches system_hash) with tiny 512 B body still spills to idle!
    sys_spill = st_fh.acquire_backend("other-full", system_key="tiny-sys", body_bytes=512)
    assert sys_spill is not None and sys_spill[0].index != 1 and sys_spill[1] is False
    st_fh.release_backend(sys_spill[0])
    st_fh.backends[1].inflight = 0


def test_w23_r3_provisional_affinity_pre_ttft_and_failure_rollback():
    """W23-R3 Fix 2: Pre-TTFT provisional affinity coalesces concurrent bursts & rolls back on failure."""
    backends = (
        "http://127.0.0.1:18284",
        "http://127.0.0.1:18285",
        "http://127.0.0.1:18286",
        "http://127.0.0.1:18287",
    )
    # 1) Pure state-machine test: concurrent bursts hit provisional affinity across all 3 tiers.
    st = dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))
    # Burst #1 arrives (cold miss) -> lands on card 0, registers provisional (F1, S1, L1).
    b1, h1 = st.acquire_backend(
        "F1", system_key="S1", leading_system_key="L1", body_bytes=16 * 1024
    )
    res1 = st.last_provisional_affinity
    assert b1.index == 0 and h1 is False and res1 is not None and res1.active is True
    assert len(st.prefix_lru) == 0 and len(st.system_prefix_lru) == 0

    # Burst #2 (same full_hash) arrives BEFORE Burst #1 returns 200 -> hits provisional card 0!
    b2, h2 = st.acquire_backend(
        "F1", system_key="S1", leading_system_key="L1", body_bytes=16 * 1024
    )
    res2 = st.last_provisional_affinity
    assert b2.index == 0 and h2 is True
    assert st.last_acquire_hit_kind == "full" and st.last_acquire_was_provisional is True

    # v1.10: with cards 1 to 3 idle, a new chat that shares only the system prompt goes to an idle card.
    b_idle, h_idle = st.acquire_backend(
        "F2_IDLE", system_key="S1", leading_system_key="L1", body_bytes=16 * 1024
    )
    assert b_idle.index != 0 and h_idle is False and st.last_acquire_hit_kind == "miss"
    st.rollback_provisional_affinity(st.last_provisional_affinity)
    st.release_backend(b_idle)
    for busy in st.backends[1:]:
        busy.inflight = 1  # every other card busy from here on, so the system prefix tiers may colocate

    # Burst #3 (different user turn F2, same system S1) arrives pre-TTFT -> hits provisional card 0!
    b3, h3 = st.acquire_backend(
        "F2", system_key="S1", leading_system_key="L1", body_bytes=16 * 1024
    )
    res3 = st.last_provisional_affinity
    assert b3.index == 0 and h3 is True
    assert st.last_acquire_hit_kind == "system" and st.last_acquire_was_provisional is True
    assert st.provisional_affinity_hits_total == 2

    # Release Burst #3 so card 0 has inflight=2 (<= 0 + sticky_slack=2), then test tertiary provisional!
    st.rollback_provisional_affinity(res3)
    st.release_backend(b3)
    b4, h4 = st.acquire_backend(
        "F3", system_key="S_OTHER", leading_system_key="L1", body_bytes=16 * 1024
    )
    res4 = st.last_provisional_affinity
    assert b4.index == 0 and h4 is True
    assert st.last_acquire_hit_kind == "leading_system" and st.last_acquire_was_provisional is True
    assert st.provisional_affinity_hits_total == 3
    for busy in st.backends[1:]:
        busy.inflight = 0

    # Rolling back Burst #1 while Burst #2 is still active keeps card 0 provisionally registered!
    assert st.rollback_provisional_affinity(res1) is True
    assert res1.active is False
    assert "F1" in st._provisional_prefix and 0 in st._provisional_prefix["F1"]

    # Confirming Burst #2 promotes into confirmed LRU; rolling back Burst #4 cleans up cleanly.
    st.confirm_provisional_affinity(res2, preserve_existing_healthy=False)
    st.rollback_provisional_affinity(res4)
    st.release_backend(b1)
    st.release_backend(b2)
    st.release_backend(b4)
    assert st.prefix_lru["F1"][0] == 0
    assert 0 in st.system_prefix_lru["S1"]
    assert 0 in st.leading_system_prefix_lru["L1"]
    assert not st._provisional_prefix and not st._provisional_system_prefix

    # 2) Pure failure rollback: single burst fails before 200 -> ZERO affinity left on failed card!
    st_fail = dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))
    bf1, hf1 = st_fail.acquire_backend(
        "FAIL_F", system_key="FAIL_S", leading_system_key="FAIL_L", body_bytes=16 * 1024
    )
    res_f1 = st_fail.last_provisional_affinity
    assert bf1.index == 0 and hf1 is False and res_f1 is not None
    # Upstream fails pre-200 -> rollback + release!
    assert st_fail.rollback_provisional_affinity(res_f1) is True
    st_fail.release_backend(bf1)
    assert st_fail.provisional_affinity_rollbacks_total == 1
    assert not st_fail.prefix_lru and not st_fail.system_prefix_lru and not st_fail.leading_system_prefix_lru
    assert not st_fail._provisional_prefix and not st_fail._provisional_system_prefix
    # Next request MUST NOT stick to failed card 0 (routes cold RR to card 1!).
    bf2, hf2 = st_fail.acquire_backend(
        "FAIL_F", system_key="FAIL_S", leading_system_key="FAIL_L", body_bytes=16 * 1024
    )
    assert bf2.index == 1 and hf2 is False
    st_fail.release_backend(bf2)

    # 3) Live async HTTP test: pre-TTFT coalescing + pre-200 HTTP 500/503 rollback!
    async def _run_live_provisional() -> None:
        class GatedPrefillBackend:
            def __init__(self, name: str) -> None:
                self.name = name
                self.server: asyncio.AbstractServer | None = None
                self.port = 0
                self.gate_prefill_req_seen = asyncio.Event()
                self.release_prefill = asyncio.Event()
                self.seen_count = 0

            @property
            def url(self) -> str:
                return f"http://127.0.0.1:{self.port}"

            async def start(self) -> None:
                self.server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
                self.port = int(self.server.sockets[0].getsockname()[1])

            async def stop(self) -> None:
                if self.server is not None:
                    self.server.close()
                    with contextlib.suppress(Exception):
                        await self.server.wait_closed()

            async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
                try:
                    head = await dp4._read_headers_block(reader, 5.0)
                    if isinstance(head[0], int):
                        return
                    sline, hdrs = head
                    target = sline.decode("latin-1").strip().split(" ")[1].split("?", 1)[0]
                    cl = 0
                    for hk, hv in hdrs:
                        if hk.lower() == "content-length":
                            cl = int(hv)
                    raw_body = await reader.readexactly(cl) if cl > 0 else b""
                    if target in ("/ready", "/health"):
                        await dp4._write_simple_response(writer, 200, b'{"status":"ready"}')
                        return
                    self.seen_count += 1
                    doc = json.loads(raw_body) if raw_body else {}
                    if doc.get("gate_before_headers"):
                        self.gate_prefill_req_seen.set()
                        await asyncio.wait_for(self.release_prefill.wait(), timeout=5.0)
                    if doc.get("fail_status"):
                        code = int(doc["fail_status"])
                        await dp4._write_simple_response(
                            writer, code, json.dumps({"card": self.name, "error": "boom"}).encode()
                        )
                        return
                    out = json.dumps({"card": self.name}).encode("utf-8")
                    await dp4._write_simple_response(writer, 200, out)
                except (ConnectionError, OSError, asyncio.IncompleteReadError, asyncio.TimeoutError):
                    pass
                finally:
                    writer.close()
                    with contextlib.suppress(Exception):
                        await writer.wait_closed()

        mbs = [GatedPrefillBackend(f"pcard{i}") for i in range(4)]
        for mb in mbs:
            await mb.start()
        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=tuple(mb.url for mb in mbs),
                health_interval_s=3600.0,
                initial_healthy=True,
                max_retries=1,
            )
        )
        await rtr.start(run_initial_probe=False)
        try:
            shared_sys = ("You are an Auto-Team worker on Gaudi 2 Banz F1. " * 250)  # > 11 KiB
            tools = [{"name": "Bash"}, {"name": "Read"}, {"name": "Edit"}]
            burst1_body = json.dumps({
                "gate_before_headers": True,
                "system": shared_sys,
                "tools": tools,
                "messages": [{"role": "user", "content": "Subagent 1: audit router."}],
            }).encode("utf-8")
            burst2_body = json.dumps({
                "system": shared_sys,
                "tools": tools,
                "messages": [{"role": "user", "content": "Subagent 2: write unit tests."}],
            }).encode("utf-8")
            assert len(burst1_body) >= 8192 and len(burst2_body) >= 8192

            # Launch Burst #1 -> arrives on pcard0 and blocks BEFORE HTTP 200!
            t1 = asyncio.create_task(
                _raw_http_request(
                    rtr.bound_port,
                    "POST",
                    "/v1/messages",
                    burst1_body,
                    headers={"Content-Type": "application/json"},
                )
            )
            await asyncio.wait_for(mbs[0].gate_prefill_req_seen.wait(), timeout=3.0)
            # Confirm pcard0 has NOT been confirmed in system_prefix_lru yet!
            assert len(rtr.state.system_prefix_lru) == 0

            # v1.10: a new chat joins the busy warm card only while no card is idle, so the other cards are
            # marked busy for this burst.
            for busy in rtr.state.backends[1:]:
                busy.inflight += 1
            # Launch Burst #2 WHILE Burst #1 is still prefilling -> MUST hit pcard0 provisionally!
            st2, hdr2, raw2 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                burst2_body,
                headers={"Content-Type": "application/json"},
            )
            for busy in rtr.state.backends[1:]:
                busy.inflight -= 1
            assert st2 == 200
            assert json.loads(raw2)["card"] == "pcard0"
            assert hdr2.get("x-banz-prefix-hit") == "1"
            assert hdr2.get("x-banz-prefix-hit-kind") == "system"
            assert rtr.state.provisional_affinity_hits_total == 1

            # Release Burst #1 and confirm 200.
            mbs[0].release_prefill.set()
            st1, hdr1, raw1 = await asyncio.wait_for(t1, timeout=3.0)
            assert st1 == 200 and json.loads(raw1)["card"] == "pcard0"
            assert hdr1.get("x-banz-prefix-hit") == "0"

            # Now test pre-200 HTTP 500 failure rollback: fresh system prompt fails on assigned card!
            fail_sys = ("Distinct failing workflow system prompt for rollback check. " * 200)
            fail_body = json.dumps({
                "fail_status": 500,
                "system": fail_sys,
                "messages": [{"role": "user", "content": "Trigger upstream 500."}],
            }).encode("utf-8")
            ok_body = json.dumps({
                "system": fail_sys,
                "messages": [{"role": "user", "content": "Follow-up after failed turn."}],
            }).encode("utf-8")
            rb_before = rtr.state.provisional_affinity_rollbacks_total
            st_f, _, raw_f = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                fail_body,
                headers={"Content-Type": "application/json"},
            )
            assert st_f == 500
            failed_card = json.loads(raw_f)["card"]
            assert rtr.state.provisional_affinity_rollbacks_total == rb_before + 1
            assert not rtr.state._provisional_prefix
            assert not rtr.state._provisional_system_prefix
            assert not rtr.state._provisional_leading_system_prefix

            # Follow-up must NOT hit failed_card as a prefix hit (rolled back cleanly)!
            st_ok, hdr_ok, raw_ok = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                ok_body,
                headers={"Content-Type": "application/json"},
            )
            assert st_ok == 200
            assert hdr_ok.get("x-banz-prefix-hit") == "0"
            assert json.loads(raw_ok)["card"] != failed_card
        finally:
            await rtr.stop()
            for mb in mbs:
                await mb.stop()

    asyncio.run(_run_live_provisional())


def test_w23_r3_tertiary_leading_system_prefix_volatile_stripping():
    """W23-R3 Fix 3: Stable leading-system-prefix tertiary hash strips <system-reminder> & timestamps."""
    base_sys = (
        "You are an expert Banz F1 Gaudi 2 systems engineer working in an Auto-Team swarm. "
        "Always preserve clean-room Apache-2.0 hygiene and deterministic FP8 precision. "
    ) * 60  # ~9.7 KiB (> 8 KiB cap)
    assert len(base_sys.encode("utf-8")) > 8192

    # 1) Anthropic /v1/messages: identical base system prompt + volatile <system-reminder>,
    #    rotating billing header, ISO timestamps, prose dates, and different >8 KiB dynamic trailers!
    req_a = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=AAAA1111"},
            {
                "type": "text",
                "text": (
                    "Session started at 2026-12-11T16:04:28Z (Friday, December 11, 2026 16:04:28 UTC).\n"
                    "<system-reminder>\nAgent ID: worker-1\nGit branch: feat/alpha\n</system-reminder>\n"
                    + base_sys
                    + "\nDynamic git status trailer for worker-1: modified foo.py\n"
                ),
            },
            {
                "type": "text",
                "text": "<system-reminder>\nToday's date is 2026-12-11. Task #101.\n</system-reminder>",
            },
        ],
        "tools": [{"name": "Bash"}, {"name": "Read"}, {"name": "Edit"}],
        "messages": [{"role": "user", "content": "Worker 1: inspect kernel."}],
    }).encode("utf-8")

    req_b = json.dumps({
        "system": [
            {"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1; cch=BBBB2222"},
            {
                "type": "text",
                "text": (
                    "Session started at 2026-12-12T09:31:44.512-05:00 (Saturday, December 12, 2026 09:31:44 EST).\n"
                    "<SYSTEM-REMINDER type='turn'>\nAgent ID: worker-2\nGit branch: feat/beta\n</SYSTEM-REMINDER>\n"
                    + base_sys
                    + "\nCompletely different >8KiB trailer for worker-2: untracked bar.rs and baz.hpp\n"
                ),
            },
            {
                "type": "text",
                "text": "<system-reminder>\nUnclosed trailing volatile block for worker-2 2026-12-12",
            },
        ],
        "tools": [{"name": "Read"}, {"name": "Grep"}],  # different tool subset too!
        "messages": [{"role": "user", "content": "Worker 2: profile throughput."}],
    }).encode("utf-8")

    # Different base system prompt MUST NOT collide!
    other_sys = ("Completely unrelated marketing copywriter persona prompt. " * 180)
    req_other = json.dumps({
        "system": other_sys,
        "messages": [{"role": "user", "content": "Write ad copy."}],
    }).encode("utf-8")

    fh_a, sh_a, lh_a = dp4.extract_all_prefix_hashes(req_a)
    fh_b, sh_b, lh_b = dp4.extract_all_prefix_hashes(req_b)
    fh_o, sh_o, lh_o = dp4.extract_all_prefix_hashes(req_other)

    assert fh_a is not None and fh_b is not None and fh_a != fh_b
    assert sh_a is not None and sh_b is not None and sh_a != sh_b
    assert lh_a is not None and lh_b is not None and lh_a == lh_b, (
        "Volatile <system-reminder>, timestamps, dates, and >8KiB trailers must yield identical leading_system_hash!"
    )
    assert lh_o is not None and lh_o != lh_a
    assert len({fh_a, sh_a, lh_a}) == 3  # distinct domain separators

    # Backwards-compatible 2-tuple wrapper still returns exact (full_hash, system_hash).
    assert dp4.extract_prefix_hashes(req_a) == (fh_a, sh_a)
    assert dp4.extract_prefix_hash(req_a) == fh_a
    assert dp4.extract_all_prefix_hashes(req_a, max_prefix_bytes=0) == (None, None, None)
    assert dp4.extract_all_prefix_hashes(req_a, max_leading_system_bytes=0)[2] is None

    # OpenAI /v1/chat/completions & Responses /v1/responses produce the exact same leading_system_hash!
    req_oai = json.dumps({
        "messages": [
            {
                "role": "system",
                "content": (
                    "Session started at 2026-12-15 22:00:00 UTC (15 Dec 2026 22:00:00Z).\n"
                    + base_sys
                ),
            },
            {"role": "user", "content": "OpenAI turn."},
        ]
    }).encode("utf-8")
    req_resp = json.dumps({
        "instructions": "Session started at 2026-12-19 (Dec 19, 2026).\n" + base_sys,
        "input": "Responses turn.",
    }).encode("utf-8")
    _, _, lh_oai = dp4.extract_all_prefix_hashes(req_oai)
    _, _, lh_resp = dp4.extract_all_prefix_hashes(req_resp)
    assert lh_oai == lh_a and lh_resp == lh_a

    # Short prompt whose only bulk is a <system-reminder> MUST NOT emit leading_system_hash (< 512 B real text).
    req_short_rem = json.dumps({
        "system": "Short base.\n<system-reminder>\n" + ("volatile filler " * 100) + "\n</system-reminder>",
        "messages": [{"role": "user", "content": "Hi"}],
    }).encode("utf-8")
    assert dp4.extract_all_prefix_hashes(req_short_rem)[2] is None

    # 2) Live HTTP end-to-end verification: Agent 2 misses full_hash & system_hash,
    #    hits Agent 1's warm card via tertiary `leading_system` affinity + exposes /health & /metrics!
    async def _run_live_tertiary() -> None:
        mbs = [MockBackend(f"tcard{i}", ready=True) for i in range(4)]
        for mb in mbs:
            await mb.start()
        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=tuple(mb.url for mb in mbs),
                health_interval_s=3600.0,
                initial_healthy=True,
            )
        )
        await rtr.start(run_initial_probe=False)
        try:
            st1, hdr1, raw1 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                req_a,
                headers={"Content-Type": "application/json"},
            )
            assert st1 == 200
            assert hdr1.get("x-banz-prefix-hit") == "0"
            assert hdr1.get("x-banz-prefix-hit-kind") == "miss"
            warm_card = json.loads(raw1)["card"]

            # Agent 2 with different <system-reminder>, timestamp, tools, and user turn -> tertiary HIT!
            st2, hdr2, raw2 = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/messages",
                req_b,
                headers={"Content-Type": "application/json"},
            )
            assert st2 == 200
            assert json.loads(raw2)["card"] == warm_card
            assert hdr2.get("x-banz-prefix-hit") == "1"
            assert hdr2.get("x-banz-prefix-hit-kind") == "leading_system"

            # Verify /health and /metrics expose tertiary metrics cleanly.
            st_h, _, raw_h = await _raw_http_request(rtr.bound_port, "GET", "/health")
            assert st_h == 200
            hj = json.loads(raw_h)
            assert hj["leading_system_prefix_hits_total"] == 1
            assert hj["leading_system_prefix_cache_entries"] == 1
            assert hj["prefix_hits_total"] == 1

            st_m, _, raw_m = await _raw_http_request(rtr.bound_port, "GET", "/metrics")
            assert st_m == 200
            pm_txt = raw_m.decode("utf-8")
            assert "banz_dp4_router_leading_system_prefix_hits_total 1" in pm_txt
            assert "banz_dp4_router_leading_system_prefix_cache_entries 1" in pm_txt
            assert "banz_dp4_router_provisional_affinity_hits_total" in pm_txt
            assert "banz_dp4_router_provisional_affinity_rollbacks_total" in pm_txt
        finally:
            await rtr.stop()
            for mb in mbs:
                await mb.stop()

    asyncio.run(_run_live_tertiary())


def test_w23_r4_tcp_nodelay_on_client_and_upstream_sockets(monkeypatch: pytest.MonkeyPatch):
    """W23-R4 Area 7: TCP_NODELAY=1 is enabled on BOTH accepted client sockets and upstream sockets."""
    assert dp4.STREAM_READ_BYTES == 65536

    # Direct unit test on raw TCP socket + None/non-socket guard.
    raw_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        raw_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 0)
        assert raw_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 0

        class _SockWriter:
            def __init__(self, s: Any) -> None:
                self._s = s

            def get_extra_info(self, name: str, default: Any = None) -> Any:
                return self._s if name == "socket" else default

        assert dp4._enable_tcp_nodelay(_SockWriter(raw_sock)) is True  # type: ignore[arg-type]
        assert raw_sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
        assert dp4._enable_tcp_nodelay(_SockWriter(None)) is False  # type: ignore[arg-type]
        assert dp4._enable_tcp_nodelay(_SockWriter(object())) is False  # type: ignore[arg-type]
    finally:
        raw_sock.close()

    # Live proxy test: reset TCP_NODELAY=0 before router sets it on both client & upstream sockets,
    # then assert both end up with TCP_NODELAY == 1.
    async def _run() -> None:
        mb = MockBackend("nodelay0", ready=True)
        await mb.start()
        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(mb.url,),
                health_interval_s=3600.0,
                initial_healthy=True,
            )
        )
        observed: list[tuple[int, int]] = []
        orig_enable = dp4._enable_tcp_nodelay

        def _spy_enable(writer: asyncio.StreamWriter) -> bool:
            sock = writer.get_extra_info("socket")
            before = -1
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 0)
                    before = int(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
            res = orig_enable(writer)
            after = -1
            if sock is not None:
                with contextlib.suppress(OSError):
                    after = int(sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY))
            observed.append((before, after))
            return res

        monkeypatch.setattr(dp4, "_enable_tcp_nodelay", _spy_enable)
        await rtr.start(run_initial_probe=False)
        try:
            payload = json.dumps(
                {"stream": True, "messages": [{"role": "user", "content": "nodelay check"}]}
            ).encode("utf-8")
            st, _, raw = await _raw_http_request(
                rtr.bound_port,
                "POST",
                "/v1/chat/completions",
                payload,
                headers={"Content-Type": "application/json"},
            )
            assert st == 200
            assert b"[DONE]" in raw
            # Call 0 = client-accepted socket (_handle_client), Call 1 = upstream socket (_proxy_request).
            assert len(observed) >= 2, f"expected >=2 TCP_NODELAY calls (client + upstream), got {observed}"
            assert observed[0] == (0, 1), f"client socket TCP_NODELAY not enabled: {observed[0]}"
            assert observed[1] == (0, 1), f"upstream socket TCP_NODELAY not enabled: {observed[1]}"
        finally:
            await rtr.stop()
            await mb.stop()

    asyncio.run(_run())


def test_w23_r4_raw_sse_passthrough_bit_exact_drain_fastpath_and_timeouts(
    monkeypatch: pytest.MonkeyPatch,
):
    """W23-R4 Area 7: bit-exact raw 64 KiB SSE pass-through, empty-buffer drain skip, and timeouts."""

    async def _run() -> None:
        # 1) Empty-buffer _drain_client fast path skips writer.drain(); non-empty / closing / timeout still drain.
        class _BufTransport:
            def __init__(self, buf_size: int = 0, closing: bool = False) -> None:
                self.buf_size = buf_size
                self.closing = closing
                self.aborted = False

            def get_write_buffer_size(self) -> int:
                return self.buf_size

            def is_closing(self) -> bool:
                return self.closing

            def abort(self) -> None:
                self.aborted = True

        class _CountingWriter:
            def __init__(self, transport: _BufTransport, *, stall: bool = False, fail_drain: bool = False) -> None:
                self.transport = transport
                self.stall = stall
                self.fail_drain = fail_drain
                self.drain_calls = 0
                self.chunks: list[bytes] = []

            def write(self, data: bytes) -> None:
                self.chunks.append(bytes(data))

            async def drain(self) -> None:
                self.drain_calls += 1
                if self.fail_drain:
                    raise ConnectionResetError("closed")
                if self.stall:
                    await asyncio.sleep(5.0)

        w_empty = _CountingWriter(_BufTransport(buf_size=0, closing=False))
        assert await dp4._drain_client(w_empty, 1.0) is True  # type: ignore[arg-type]
        assert w_empty.drain_calls == 0, "empty write buffer must skip await writer.drain()!"

        w_full = _CountingWriter(_BufTransport(buf_size=4096, closing=False))
        assert await dp4._drain_client(w_full, 1.0) is True  # type: ignore[arg-type]
        assert w_full.drain_calls == 1, "non-empty write buffer must await writer.drain()!"

        w_stall = _CountingWriter(_BufTransport(buf_size=4096, closing=False), stall=True)
        assert await dp4._drain_client(w_stall, 0.08) is False  # type: ignore[arg-type]
        assert w_stall.drain_calls == 1 and w_stall.transport.aborted is True

        w_closing = _CountingWriter(_BufTransport(buf_size=0, closing=True), fail_drain=True)
        assert await dp4._drain_client(w_closing, 1.0) is False  # type: ignore[arg-type]
        assert w_closing.drain_calls == 1, "closing transport must NOT skip drain!"

        # 2) Bit-exact raw chunked SSE pass-through over live TCP (mixed-case hex, extensions,
        #    UTF-8, >64 KiB single chunk, split chunk-size line, custom trailers).
        big_sse_payload = (
            b'data: {"delta":"' + (b"x" * 70000) + "漢字🚀".encode("utf-8") + b'"}\n\n'
        )
        wire_segments = [
            b"1A;ext=keep\r\n" + (b"data: hello_mixed_hex_123\n") + b"\r\n",
            b"0f\r\ndata: split_1\n\n\r\n1",  # intentionally splits next size line "10\r\n"
            b"0\r\n0123456789abcdef\r\n",
            f"{len(big_sse_payload):X}\r\n".encode("ascii") + big_sse_payload + b"\r\n",
            b"0;done=1\r\nX-Stream-Trailer: sha256-ok\r\n\r\n",
        ]
        expected_wire = b"".join(wire_segments)

        async def _raw_sse_upstream(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            try:
                head = await dp4._read_headers_block(r, timeout_s=2.0, strict_names=False)
                if isinstance(head[0], int):
                    return
                _, hdrs = head
                cl = sum(int(v) for k, v in hdrs if k.lower() == "content-length")
                body = await r.readexactly(cl) if cl > 0 else b""
                doc = json.loads(body) if body else {}
                w.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                )
                await w.drain()
                if doc.get("stall_mid_stream"):
                    w.write(b"10\r\ndata: first_tok\n\r\n")
                    await w.drain()
                    await asyncio.sleep(5.0)
                    return
                for seg in wire_segments:
                    w.write(seg)
                    await w.drain()
                    await asyncio.sleep(0.005)
            except (ConnectionError, OSError, asyncio.TimeoutError):
                pass
            finally:
                w.close()
                with contextlib.suppress(Exception):
                    await w.wait_closed()

        up_srv = await asyncio.start_server(_raw_sse_upstream, "127.0.0.1", 0)
        up_port = int(up_srv.sockets[0].getsockname()[1])
        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(f"http://127.0.0.1:{up_port}",),
                health_interval_s=3600.0,
                read_timeout_s=0.18,
                initial_healthy=True,
            )
        )
        await rtr.start(run_initial_probe=False)
        try:
            # Read raw TCP response without decoding chunked framing to verify bit-exact pass-through!
            cr, cw = await asyncio.open_connection("127.0.0.1", rtr.bound_port)
            try:
                req_body = b'{"stream":true}'
                cw.write(
                    (
                        "POST /v1/chat/completions HTTP/1.1\r\n"
                        f"Host: 127.0.0.1:{rtr.bound_port}\r\n"
                        "Content-Type: application/json\r\n"
                        f"Content-Length: {len(req_body)}\r\n"
                        "Connection: close\r\n\r\n"
                    ).encode("latin-1")
                    + req_body
                )
                await cw.drain()
                raw_resp = await asyncio.wait_for(cr.read(), timeout=5.0)
            finally:
                cw.close()
                with contextlib.suppress(Exception):
                    await cw.wait_closed()

            hdr_raw, body_raw = raw_resp.split(b"\r\n\r\n", 1)
            assert hdr_raw.startswith(b"HTTP/1.1 200 OK")
            assert b"transfer-encoding: chunked" in hdr_raw.lower()
            assert body_raw == expected_wire, "raw chunked SSE framing must be preserved bit-exact!"

            # 3) Zero asyncio.wait_for calls during normal Python 3.11+ _stream_chunked_body!
            if hasattr(asyncio, "timeout"):
                wait_for_calls = 0
                orig_wait_for = asyncio.wait_for

                def _spy_wait_for(*args: Any, **kwargs: Any) -> Any:
                    nonlocal wait_for_calls
                    wait_for_calls += 1
                    return orig_wait_for(*args, **kwargs)

                mem_reader = asyncio.StreamReader()
                mem_reader.feed_data(expected_wire)
                mem_reader.feed_eof()
                mem_writer = _CountingWriter(_BufTransport(buf_size=0, closing=False))
                never_abort = asyncio.create_task(asyncio.sleep(10.0))
                try:
                    monkeypatch.setattr(asyncio, "wait_for", _spy_wait_for)
                    aborted = await rtr._stream_chunked_body(
                        mem_reader,
                        mem_writer,  # type: ignore[arg-type]
                        never_abort,  # type: ignore[arg-type]
                        rtr.state.backends[0],
                    )
                finally:
                    monkeypatch.setattr(asyncio, "wait_for", orig_wait_for)
                    never_abort.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await never_abort
                assert aborted is False
                assert b"".join(mem_writer.chunks) == expected_wire
                assert wait_for_calls == 0, f"expected 0 asyncio.wait_for calls on Python 3.11+, got {wait_for_calls}"
                assert mem_writer.drain_calls == 0

            # 4) Timeout enforcement mid-stream works for BOTH asyncio.timeout() AND wait_for fallback!
            for use_native_timeout in (True, False):
                if use_native_timeout and not hasattr(asyncio, "timeout"):
                    continue
                monkeypatch.setattr(dp4, "_HAS_ASYNCIO_TIMEOUT", use_native_timeout)
                errs_before = rtr.state.backends[0].errors_total
                t0 = time.monotonic()
                tr, tw = await asyncio.open_connection("127.0.0.1", rtr.bound_port)
                try:
                    stall_body = b'{"stream":true,"stall_mid_stream":true}'
                    tw.write(
                        (
                            "POST /v1/chat/completions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{rtr.bound_port}\r\n"
                            "Content-Type: application/json\r\n"
                            f"Content-Length: {len(stall_body)}\r\n"
                            "Connection: close\r\n\r\n"
                        ).encode("latin-1")
                        + stall_body
                    )
                    await tw.drain()
                    partial = await asyncio.wait_for(tr.read(), timeout=2.0)
                finally:
                    tw.close()
                    with contextlib.suppress(Exception):
                        await tw.wait_closed()
                dt = time.monotonic() - t0
                assert dt < 1.5, f"read_timeout_s failed to abort mid-stream (use_timeout={use_native_timeout}, dt={dt:.2f}s)"
                assert b"first_tok" in partial
                for _ in range(50):
                    if rtr.state.backends[0].inflight == 0:
                        break
                    await asyncio.sleep(0.01)
                assert rtr.state.backends[0].inflight == 0
                assert rtr.state.backends[0].errors_total == errs_before + 1

            # Also verify fixed-body & EOF-body read_timeout enforcement.
            for mode in ("fixed", "eof"):
                stalled_r = asyncio.StreamReader()
                out_w = _CountingWriter(_BufTransport(buf_size=0, closing=False))
                watch = asyncio.create_task(asyncio.sleep(10.0))
                try:
                    with pytest.raises(asyncio.TimeoutError):
                        if mode == "fixed":
                            await rtr._stream_fixed_body(
                                stalled_r,
                                out_w,  # type: ignore[arg-type]
                                watch,  # type: ignore[arg-type]
                                rtr.state.backends[0],
                                1024,
                            )
                        else:
                            await rtr._stream_eof_body(
                                stalled_r,
                                out_w,  # type: ignore[arg-type]
                                watch,  # type: ignore[arg-type]
                                rtr.state.backends[0],
                            )
                finally:
                    watch.cancel()
                    with contextlib.suppress(asyncio.CancelledError):
                        await watch
        finally:
            await rtr.stop()
            up_srv.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(up_srv.wait_closed(), timeout=0.5)

    asyncio.run(_run())


def test_w23_r4_high_concurrency_sse_stream_throughput_benchmark():
    """W23-R4 Area 7 benchmark: 32 concurrent SSE streams (8,000 chunks) + live 16-stream TCP burst."""

    async def _run() -> None:
        # Part A: Pure router event-loop streaming benchmark (32 concurrent streams x 250 SSE chunks = 8,000 chunks).
        sse_frame_body = (
            b'data: {"id":"cmpl-w23r4","object":"chat.completion.chunk","choices":'
            b'[{"index":0,"delta":{"content":" token_abc123"},"finish_reason":null}]}\n\n'
        )
        one_chunk = f"{len(sse_frame_body):x}\r\n".encode("ascii") + sse_frame_body + b"\r\n"
        end_chunk = b"0\r\n\r\n"
        num_streams = 32
        chunks_per_stream = 250
        expected_stream_bytes = len(one_chunk) * chunks_per_stream + len(end_chunk)

        class _FastTransport:
            def get_write_buffer_size(self) -> int:
                return 0

            def is_closing(self) -> bool:
                return False

        class _FastWriter:
            def __init__(self) -> None:
                self.transport = _FastTransport()
                self.total_bytes = 0
                self.write_calls = 0
                self.drain_calls = 0

            def write(self, data: bytes) -> None:
                self.total_bytes += len(data)
                self.write_calls += 1

            async def drain(self) -> None:
                self.drain_calls += 1

        rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=("http://127.0.0.1:18284",),
                initial_healthy=True,
                read_timeout_s=10.0,
            )
        )
        backend_state = rtr.state.backends[0]

        async def _run_one_mem_stream() -> tuple[int, int, int]:
            reader = asyncio.StreamReader(limit=1024 * 1024)
            writer = _FastWriter()
            watch = asyncio.create_task(asyncio.sleep(30.0))

            async def _feeder() -> None:
                for _ in range(chunks_per_stream):
                    reader.feed_data(one_chunk)
                    await asyncio.sleep(0)
                reader.feed_data(end_chunk)
                reader.feed_eof()

            feed_task = asyncio.create_task(_feeder())
            try:
                aborted = await rtr._stream_chunked_body(
                    reader,
                    writer,  # type: ignore[arg-type]
                    watch,  # type: ignore[arg-type]
                    backend_state,
                )
                assert aborted is False
                await feed_task
                return writer.total_bytes, writer.write_calls, writer.drain_calls
            finally:
                watch.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await watch

        t0 = time.perf_counter()
        results = await asyncio.gather(*(_run_one_mem_stream() for _ in range(num_streams)))
        dt = max(1e-6, time.perf_counter() - t0)
        total_chunks = num_streams * chunks_per_stream
        chunks_per_s = total_chunks / dt
        for b_cnt, w_calls, d_calls in results:
            assert b_cnt == expected_stream_bytes
            assert w_calls <= chunks_per_stream + 1, "raw pass-through must issue <=1 write per chunk (zero split writes)"
            assert d_calls == 0, "empty-buffer fast path must execute 0 drain() awaits"
        assert chunks_per_s >= 15000.0, (
            f"expected >=15,000 SSE chunks/s through 32 concurrent streams, measured {chunks_per_s:.0f}/s ({dt*1000:.1f} ms)"
        )

        # Part B: Live localhost TCP 16-stream x 64-chunk burst verifying zero framing corruption under concurrency.
        live_chunks = 64
        live_streams = 16
        live_expected = one_chunk * live_chunks + end_chunk

        async def _burst_backend(r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
            try:
                dp4._enable_tcp_nodelay(w)
                head = await dp4._read_headers_block(r, timeout_s=5.0, strict_names=False)
                if isinstance(head[0], int):
                    return
                _, hdrs = head
                cl = sum(int(v) for k, v in hdrs if k.lower() == "content-length")
                if cl > 0:
                    await r.readexactly(cl)
                w.write(
                    b"HTTP/1.1 200 OK\r\n"
                    b"Content-Type: text/event-stream\r\n"
                    b"Transfer-Encoding: chunked\r\n"
                    b"Connection: close\r\n\r\n"
                )
                for _ in range(live_chunks):
                    w.write(one_chunk)
                w.write(end_chunk)
                await w.drain()
            except (ConnectionError, OSError, asyncio.TimeoutError):
                pass
            finally:
                w.close()
                with contextlib.suppress(Exception):
                    await w.wait_closed()

        srv = await asyncio.start_server(_burst_backend, "127.0.0.1", 0)
        port = int(srv.sockets[0].getsockname()[1])
        live_rtr = dp4.BanzDp4Router(
            dp4.RouterConfig(
                host="127.0.0.1",
                port=0,
                backends=(f"http://127.0.0.1:{port}",),
                health_interval_s=3600.0,
                initial_healthy=True,
            )
        )
        await live_rtr.start(run_initial_probe=False)
        try:
            async def _fetch_raw(idx: int) -> bytes:
                cr, cw = await asyncio.open_connection("127.0.0.1", live_rtr.bound_port)
                try:
                    body = json.dumps({"stream": True, "id": idx}).encode("utf-8")
                    cw.write(
                        (
                            "POST /v1/chat/completions HTTP/1.1\r\n"
                            f"Host: 127.0.0.1:{live_rtr.bound_port}\r\n"
                            "Content-Type: application/json\r\n"
                            f"Content-Length: {len(body)}\r\n"
                            "Connection: close\r\n\r\n"
                        ).encode("latin-1")
                        + body
                    )
                    await cw.drain()
                    raw = await asyncio.wait_for(cr.read(), timeout=10.0)
                    _, payload = raw.split(b"\r\n\r\n", 1)
                    return payload
                finally:
                    cw.close()
                    with contextlib.suppress(Exception):
                        await cw.wait_closed()

            live_outs = await asyncio.gather(*(_fetch_raw(i) for i in range(live_streams)))
            for out in live_outs:
                assert out == live_expected
            assert live_rtr.state.backends[0].inflight == 0
        finally:
            await live_rtr.stop()
            srv.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(srv.wait_closed(), timeout=0.5)

    asyncio.run(_run())



# ---------------------------------------------------------------------------
# Dec 14 regression: long coding-lane prompts must stay on the warm card
# ---------------------------------------------------------------------------

_DEC14_BACKENDS = (
    "http://127.0.0.1:18284",
    "http://127.0.0.1:18285",
    "http://127.0.0.1:18286",
    "http://127.0.0.1:18287",
)
_LARGE_BODY = 200 * 1024  # about 50K tokens, a typical coding-lane turn
_MID_BODY = 32 * 1024  # above the idle-spill threshold, below the large-prompt threshold


def _dec14_state(clock: Any = None, **overrides: Any) -> dp4.Dp4RouterState:
    """Live Dec 14 shape: 4 configured cards, card 2 (index 2) down for another tenant."""
    cfg = dp4.RouterConfig(backends=_DEC14_BACKENDS, initial_healthy=True, **overrides)
    st = dp4.Dp4RouterState(cfg) if clock is None else dp4.Dp4RouterState(cfg, clock=clock)
    st.backends[2].healthy = False
    return st


def _set_inflight(st: dp4.Dp4RouterState, loads: dict[int, int]) -> None:
    for idx, val in loads.items():
        st.backends[idx].inflight = val


def test_dec14_large_prompt_defaults_cli_and_validation():
    """New large-prompt slack and 4 h affinity TTL are the defaults on constants, config and CLI."""
    assert dp4.DEFAULT_STICKY_LARGE_SLACK == 6
    assert dp4.DEFAULT_STICKY_LARGE_BODY_BYTES == 64 * 1024
    assert dp4.DEFAULT_PREFIX_TTL_S == 14400.0
    cfg = dp4.RouterConfig(backends=_DEC14_BACKENDS)
    assert cfg.sticky_large_slack == 6
    assert cfg.sticky_large_body_bytes == 64 * 1024
    assert cfg.prefix_ttl_s == 14400.0

    ap = dp4.build_arg_parser()
    parsed = ap.parse_args([])
    assert parsed.sticky_large_slack == 6
    assert parsed.sticky_large_body_bytes == 64 * 1024
    assert parsed.prefix_ttl_secs == 14400.0
    parsed_opt = ap.parse_args(["--sticky-large-slack", "9", "--sticky-large-body-bytes", "0"])
    assert parsed_opt.sticky_large_slack == 9
    assert parsed_opt.sticky_large_body_bytes == 0
    assert dp4.main(["--sticky-large-slack", "-1"]) == 2
    assert dp4.main(["--sticky-large-body-bytes", "-5"]) == 2


def test_dec14_large_full_hit_stays_on_warm_card_beyond_base_slack():
    """A 50K-token session turn must not be pushed to a cold card just because the warm card is 2+ busier."""
    st = _dec14_state()
    st.record_prefix("lane-session", 1)
    _set_inflight(st, {0: 0, 1: 5, 3: 1})

    pick = st.acquire_backend("lane-session", body_bytes=_LARGE_BODY)
    assert pick is not None and pick[0].index == 1 and pick[1] is True
    assert st.last_acquire_hit_kind == "full"
    assert st.full_prefix_rejections_total == 0
    st.release_backend(pick[0])

    # Mid-size bodies keep the base slack (5 > 0 + 2): the rejection is counted as a busy miss.
    mid = st.acquire_backend("lane-session", body_bytes=_MID_BODY)
    assert mid is not None and mid[0].index != 1 and mid[1] is False
    assert st.full_prefix_rejections_total == 1
    assert st.prefix_misses_busy_total == 1 and st.prefix_misses_cold_total == 0
    st.release_backend(mid[0])

    # Large slack is a ceiling too: 7 > 0 + 6 spills even a large turn.
    _set_inflight(st, {0: 0, 1: 7, 3: 1})
    over = st.acquire_backend("lane-session", body_bytes=_LARGE_BODY)
    assert over is not None and over[0].index != 1
    assert st.full_prefix_rejections_total == 2
    st.release_backend(over[0])

    # Disabling the large threshold restores base-slack behaviour.
    st_off = _dec14_state(sticky_large_body_bytes=0)
    st_off.record_prefix("lane-session", 1)
    _set_inflight(st_off, {0: 0, 1: 5, 3: 1})
    off = st_off.acquire_backend("lane-session", body_bytes=_LARGE_BODY)
    assert off is not None and off[0].index != 1


def test_dec14_large_slack_applies_to_provisional_full_hit_only():
    """Provisional full hits get the large slack; system-tier hits keep the base slack (no pile-up)."""
    st = _dec14_state()
    first = st.acquire_backend("burst-session", body_bytes=_LARGE_BODY)
    assert first is not None
    warm = first[0].index
    others = [i for i in (0, 1, 3) if i != warm]
    _set_inflight(st, {warm: 5, others[0]: 0, others[1]: 1})
    again = st.acquire_backend("burst-session", body_bytes=_LARGE_BODY)
    assert again is not None and again[0].index == warm and again[1] is True
    assert st.last_acquire_was_provisional is True

    st_sys = _dec14_state()
    st_sys.record_system_prefix("shared-system", 1)
    _set_inflight(st_sys, {0: 0, 1: 5, 3: 1})
    new_session = st_sys.acquire_backend("brand-new", system_key="shared-system", body_bytes=_LARGE_BODY)
    assert new_session is not None and new_session[0].index != 1


def test_dec14_cold_vs_busy_miss_counters_and_exports():
    st = _dec14_state()
    cold = st.acquire_backend("never-seen", body_bytes=_LARGE_BODY)
    assert cold is not None and cold[1] is False
    assert st.prefix_misses_cold_total == 1 and st.prefix_misses_busy_total == 0
    assert st.prefix_misses_total == 1
    st.release_backend(cold[0])

    payload = st.status_payload()
    for key in (
        "prefix_misses_cold_total",
        "prefix_misses_busy_total",
        "full_prefix_rejections_total",
        "sticky_large_slack",
        "sticky_large_body_bytes",
        "prefix_ttl_s",
    ):
        assert key in payload, key
    assert payload["prefix_ttl_s"] == 14400.0
    metrics = st.render_prometheus_metrics()
    for name in (
        "banz_dp4_router_prefix_misses_cold_total 1",
        "banz_dp4_router_prefix_misses_busy_total 0",
        "banz_dp4_router_full_prefix_rejections_total 0",
    ):
        assert name in metrics, name


def test_dec14_affinity_survives_one_hour_idle_gap():
    """Coding lanes idle for 30 to 60 minutes; affinity must outlive the old 30 minute TTL."""
    now = [1000.0]
    st = _dec14_state(clock=lambda: now[0])
    st.record_prefix("idle-lane", 3)
    now[0] += 3600.0
    hit = st.acquire_backend("idle-lane", body_bytes=_LARGE_BODY)
    assert hit is not None and hit[0].index == 3 and hit[1] is True
    st.release_backend(hit[0])
    now[0] += 14400.0 + 1.0
    gone = st.acquire_backend("idle-lane", body_bytes=_LARGE_BODY)
    assert gone is not None and gone[1] is False


def test_v110_new_chat_with_only_the_system_prompt_cached_spreads_to_an_idle_card():
    """v1.10: a new chat shares only the system prompt with the warm card, so a long first turn goes to an idle card
    (its whole new text is read anyway); follow-ups of an existing chat still stick to the card holding the chat."""
    backends = (
        "http://127.0.0.1:18284",
        "http://127.0.0.1:18285",
        "http://127.0.0.1:18286",
        "http://127.0.0.1:18287",
    )
    st = dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))
    st.record_system_prefix("claude-code-system", 1)
    st.backends[1].inflight = 1  # card 1 is reading another chat; cards 0, 2 and 3 are idle

    for name in ("lane-a", "lane-b"):
        pick = st.acquire_backend(name, system_key="claude-code-system", body_bytes=400 * 1024)
        assert pick is not None and pick[0].index != 1, "a new long chat waited on the busy card while cards were idle"
        assert pick[0].inflight == 1
    st.backends[1].inflight = 1

    # Every card busy: the shared system prompt keeps a new chat on the warm card within sticky_slack.
    for b in st.backends:
        b.inflight = max(b.inflight, 1)
    busy_pick = st.acquire_backend("lane-c", system_key="claude-code-system", body_bytes=400 * 1024)
    assert busy_pick is not None and busy_pick[0].index == 1

    # A follow-up of a chat already on card 3 sticks there even with long bodies and spare cards.
    st2 = dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))
    st2.record_prefix("lane-d-session", 3)
    st2.backends[3].inflight = 2
    follow = st2.acquire_backend("lane-d-session", system_key="claude-code-system", body_bytes=400 * 1024)
    assert follow is not None and follow[0].index == 3 and st2.last_acquire_hit_kind == "full"


def _v110_state(n_cards: int = 3) -> Any:
    backends = tuple(f"http://127.0.0.1:{18284 + i}" for i in range(n_cards))
    return dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))


def test_v110_new_chat_goes_to_the_card_with_the_shortest_read_queue():
    """A new chat must not wait behind a long read when another card has a short one (TTFT routing)."""
    st = _v110_state()
    b0, b1, b2 = st.backends
    b0.inflight, b0.reading_bytes, b0.reads_open = 1, 400 * 1024, 1  # reading a long new chat
    b1.inflight = 3  # three chats writing, nothing to read, but more chats than the others
    b2.inflight, b2.reading_bytes, b2.reads_open = 1, 20 * 1024, 1  # a short follow-up turn
    pick = st.acquire_backend("new-chat", body_bytes=300 * 1024)
    assert pick is not None and pick[0].index == 2


def test_v110_card_without_a_free_slot_is_passed_over():
    st = _v110_state()
    b0, b1, b2 = st.backends
    b0.slots, b1.slots, b2.slots = 4, 8, 8
    b0.inflight, b1.inflight, b2.inflight = 4, 5, 6
    pick = st.acquire_backend("new-chat", body_bytes=300 * 1024)
    assert pick is not None and pick[0].index == 1, "a new chat queued for a slot while another card had one free"


def test_v110_warm_system_prompt_only_breaks_ties_on_the_read_queue():
    st = _v110_state()
    b0, b1, b2 = st.backends
    st.record_system_prefix("claude-code-system", 1)
    b0.inflight, b1.inflight, b2.inflight = 1, 1, 2
    b1.reading_bytes, b1.reads_open = 512 * 1024, 1
    cold = st.acquire_backend("chat-x", system_key="claude-code-system", body_bytes=300 * 1024)
    assert cold is not None and cold[0].index == 0 and st.last_acquire_hit_kind == "miss"
    b1.reading_bytes, b1.reads_open = 0, 0
    warm = st.acquire_backend("chat-y", system_key="claude-code-system", body_bytes=300 * 1024)
    assert warm is not None and warm[0].index == 1 and st.last_acquire_hit_kind == "system"


def test_v110_follow_up_counts_only_its_new_text_as_read_work():
    st = _v110_state()
    st.note_body_bytes("chat-a", 400_000)
    assert st.read_bytes_for("full", "chat-a", 412_000) == 12_000
    assert st.read_bytes_for("miss", "chat-a", 412_000) == 412_000
    assert st.read_bytes_for("full", "chat-unknown", 50_000) == 50_000


def test_v110_read_work_ends_at_the_first_token():
    import banz_router_v110 as v110

    card = _v110_state().backends[0]
    read = v110.ReadTracker(card, 1000)
    assert (card.reading_bytes, card.reads_open) == (1000, 1)
    read.feed(b'event: message_start\ndata: {"type":"message_start","message":{"content":[]}}\n\n')
    assert card.reading_bytes == 1000, "the stream start is not the first token"
    read.feed(b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"thinking_delta"}}\n')
    assert (card.reading_bytes, card.reads_open) == (0, 0)
    read.close()
    assert (card.reading_bytes, card.reads_open) == (0, 0)
    openai = v110.ReadTracker(card, 10)
    openai.feed(b'data: {"choices":[{"delta":{"content":""}}]}\n\n')
    assert card.reading_bytes == 10
    openai.feed(b'data: {"choices":[{"delta":{"content":"Hi"}}]}\n\n')
    assert card.reading_bytes == 0


def test_v110_answer_check_takes_out_the_card_that_disagrees_after_three_rounds():
    import banz_router_v110 as v110

    cards = _v110_state().backends
    for round_no in range(1, 4):
        v110.apply_answer_results(cards, {0: "ready", 1: "ready", 2: "!!!!"}, 3)
        assert cards[2].answer_down is (round_no == 3) and cards[2].healthy is (round_no < 3)
    assert cards[0].healthy and cards[1].healthy and cards[2].answer_failures == 3
    v110.apply_answer_results(cards, {0: "ready", 1: None, 2: "ready"}, 3)
    assert not cards[2].answer_down and cards[2].answer_failures == 0
    v110.apply_answer_results(cards, {0: "ready", 1: "", 2: "ready"}, 3)
    assert cards[1].answer_failures == 1, "an error or hang counts as a wrong answer"


async def _v110_fake_card(answer_delay_s: float, inflight: int, text: str) -> tuple[asyncio.AbstractServer, int]:
    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        head = await reader.readuntil(b"\r\n\r\n")
        line = head.split(b"\r\n", 1)[0].decode()
        length = next((int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length:")), 0)
        if length:
            await reader.readexactly(length)
        if "/v1/engine/status" in line:
            payload: Any = {"runner_bridge": {"runner_max_slots": 8, "inflight": inflight}}
        elif "/v1/models" in line:
            payload = {"data": [{"id": "qwen4_35b_a3b"}]}
        elif "/v1/messages" in line:
            await asyncio.sleep(answer_delay_s)
            payload = {"content": [{"type": "text", "text": text}]}
        else:
            payload = {"status": "ok"}
        body = json.dumps(payload).encode()
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\n"
                     b"Connection: close\r\n\r\n%s" % (len(body), body))
        with contextlib.suppress(Exception):
            await writer.drain()
        writer.close()

    server = await asyncio.start_server(serve, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


def test_v110_answer_check_round_skips_full_cards_and_strikes_hung_ones():
    import banz_router_v110 as v110

    async def scenario() -> tuple[dict[int, Any], list[Any]]:
        specs = ((0.0, 0, "ready"), (0.0, 8, "ready"), (5.0, 0, "ready"))
        servers = [await _v110_fake_card(*s) for s in specs]
        st = dp4.Dp4RouterState(dp4.RouterConfig(
            backends=tuple(f"http://127.0.0.1:{port}" for _, port in servers), initial_healthy=True))
        try:
            results = await v110.answer_check_round(st.backends, 0.5, 3)
        finally:
            for server, _ in servers:
                server.close()
        return results, st.backends

    results, cards = asyncio.run(scenario())
    assert results == {0: "ready", 1: None, 2: ""}
    assert cards[0].model_id == "qwen4_35b_a3b" and cards[1].slots == 8
    assert cards[2].answer_failures == 1 and cards[1].answer_failures == 0


def test_v110_card_taken_out_by_the_answer_check_stays_out_while_ready_answers():
    async def scenario() -> Any:
        server, port = await _v110_fake_card(0.0, 0, "ready")
        card = dp4.parse_backend_url(f"http://127.0.0.1:{port}", 0, initial_healthy=False)
        card.answer_down = True
        try:
            ok = await dp4.probe_backend(card, "/ready", 1.0, recovery_threshold=1)
        finally:
            server.close()
        return ok, card

    ok, card = asyncio.run(scenario())
    assert ok and not card.healthy, "the liveness probe put back a card that answers wrong"


def test_v110_deepseek_tp8_single_backend_keeps_placement_and_answer_check():
    """DeepSeek V4.1 Flash at TP8 is one server over 8 cards: one router backend. Placement must still return it
    while it reads, and the answer check must still strike errors and hangs with no second card to compare."""
    import banz_router_v110 as v110

    st = dp4.Dp4RouterState(dp4.RouterConfig(backends=("http://127.0.0.1:18290",), initial_healthy=True))
    tp8 = st.backends[0]
    tp8.slots, tp8.inflight, tp8.reading_bytes = 16, 15, 4 * 1024 * 1024
    pick = st.acquire_backend("deepseek-chat", body_bytes=600 * 1024)
    assert pick is not None and pick[0].index == 0
    for round_no in range(1, 4):
        v110.apply_answer_results(st.backends, {0: ""}, 3)
        assert tp8.answer_down is (round_no == 3)
    v110.apply_answer_results(st.backends, {0: "The user wants me"}, 3)
    assert not tp8.answer_down and tp8.answer_failures == 0


def _dp2_state() -> Any:
    """DeepSeek V4.1 Flash as two TP4 copies (cards 0 to 3, cards 4 to 7): two router backends, like Qwen's cards."""
    backends = ("http://127.0.0.1:18290", "http://127.0.0.1:18291")
    return dp4.Dp4RouterState(dp4.RouterConfig(backends=backends, initial_healthy=True))


def test_v111_dp2_follow_up_stays_on_the_copy_holding_its_chat():
    st = _dp2_state()
    copy_a, copy_b = st.backends
    st.record_prefix("chat-1", 1)
    copy_b.inflight, copy_b.reading_bytes, copy_b.reads_open = 2, 600 * 1024, 1
    pick = st.acquire_backend("chat-1", body_bytes=610 * 1024)
    assert pick is not None and pick[0].index == 1 and st.last_acquire_hit_kind == "full"
    assert copy_a.inflight == 0


def test_v111_dp2_new_chat_goes_to_the_shorter_read_queue_then_the_lower_load():
    st = _dp2_state()
    copy_a, copy_b = st.backends
    copy_a.inflight, copy_a.reading_bytes, copy_a.reads_open = 1, 500 * 1024, 1
    copy_b.inflight = 4
    pick = st.acquire_backend("chat-new", body_bytes=200 * 1024)
    assert pick is not None and pick[0].index == 1, "a new chat waited behind a long read on the other copy"
    copy_a.reading_bytes, copy_a.reads_open = 0, 0
    tie = st.acquire_backend("chat-new-2", body_bytes=200 * 1024)
    assert tie is not None and tie[0].index == 0, "equal read queues must go to the lower loaded copy"


def test_v111_dp2_one_copy_down_the_other_serves_new_chats_and_follow_ups():
    st = _dp2_state()
    copy_a, copy_b = st.backends
    st.record_prefix("chat-on-b", 1)
    copy_b.answer_down, copy_b.healthy = True, False
    copy_a.inflight = 6
    for key in ("chat-on-b", "chat-new"):
        pick = st.acquire_backend(key, body_bytes=100 * 1024)
        assert pick is not None and pick[0].index == 0, f"{key} was sent to the copy that is down"


def test_v111_copy_that_restarted_forgets_its_chats():
    """A runner restart, poison restart or server restart empties a copy's chat memory: its follow-ups are placed by
    read queue and load again instead of sticking to a copy that must reread them anyway."""
    import banz_router_v110 as v110

    st = _dp2_state()
    copy_a, copy_b = st.backends
    st.record_prefix("chat-1", 1)
    st.record_system_prefix("claude-code-system", 1)
    st.note_body_bytes("chat-1", 400_000)
    copy_b.kv_epoch, copy_b.kv_epoch_now = (0, 0, 50), (0, 0, 61)
    assert v110.apply_kv_epochs(st.backends, st.forget_backend_kv) == []
    copy_b.kv_epoch_now = (0, 1, 3)
    assert v110.apply_kv_epochs(st.backends, st.forget_backend_kv) == [1]
    copy_b.inflight = 2
    pick = st.acquire_backend("chat-1", system_key="claude-code-system", body_bytes=410 * 1024)
    assert pick is not None and pick[0].index == 0 and st.last_acquire_hit_kind == "miss"
    assert st.read_bytes_for("miss", "chat-1", 410 * 1024) == 410 * 1024
    assert st.status_payload()["kv_memory_losses_total"] == 1


def test_v111_kv_memory_loss_rules():
    import banz_router_v110 as v110

    assert not v110.kv_memory_lost(None, (0, 0, 9))
    assert not v110.kv_memory_lost((0, 0, 9), (0, 0, 12))
    assert v110.kv_memory_lost((0, 0, 9), (1, 0, 12)), "runner restart"
    assert v110.kv_memory_lost((0, 2, 9), (0, 3, 12)), "poison restart"
    assert v110.kv_memory_lost((0, 0, 9), (0, 0, 2)), "server restart resets requests started"
    assert v110.kv_epoch_of({"restarts": 1, "poison_restarts": 2, "requests_started": 30}) == (1, 2, 30)
    assert v110.kv_epoch_of({}) == (0, 0, 0)


def test_v111_answer_check_reads_each_copys_memory_epoch():
    import banz_router_v110 as v110

    async def scenario() -> list[Any]:
        servers = [await _v110_fake_card(0.0, 0, "ready") for _ in range(2)]
        st = dp4.Dp4RouterState(dp4.RouterConfig(
            backends=tuple(f"http://127.0.0.1:{port}" for _, port in servers), initial_healthy=True))
        try:
            await v110.answer_check_round(st.backends, 0.5, 3, st.forget_backend_kv)
        finally:
            for server, _ in servers:
                server.close()
        return st.backends

    cards = asyncio.run(scenario())
    assert all(c.kv_epoch == (0, 0, 0) for c in cards), "the round did not record each copy's memory epoch"


def _kv(used: int, cap: int = 100 * 2**30, **extra: int) -> Any:
    import banz_router_v110 as v110

    return v110.KvView(used_bytes=used, capacity_bytes=cap, **extra)


def _gib(n: float) -> int:
    return int(n * 2**30)


def test_v111_kv_new_chat_goes_to_the_copy_with_more_kv_headroom():
    st = _dp2_state()
    a, b = st.backends
    a.kv, b.kv = _kv(_gib(80)), _kv(_gib(30))
    b.inflight, b.reading_bytes, b.reads_open = 2, 500 * 1024, 1
    pick = st.acquire_backend("chat-new", body_bytes=100 * 1024)
    assert pick is not None and pick[0].index == 1, "a new chat went to the copy with less KV headroom"


def test_v111_kv_same_headroom_tier_lets_the_read_queue_decide():
    st = _dp2_state()
    a, b = st.backends
    a.kv, b.kv = _kv(_gib(20)), _kv(_gib(40))
    a.inflight, a.reading_bytes, a.reads_open = 1, 500 * 1024, 1
    pick = st.acquire_backend("chat-new", body_bytes=100 * 1024)
    assert pick is not None and pick[0].index == 1


def test_v111_kv_copy_past_the_high_water_mark_gets_no_new_chats():
    st = _dp2_state()
    a, b = st.backends
    a.kv, b.kv = _kv(_gib(90)), _kv(_gib(84))
    b.inflight, b.reading_bytes, b.reads_open = 3, 900 * 1024, 2
    pick = st.acquire_backend("chat-new", body_bytes=100 * 1024)
    assert pick is not None and pick[0].index == 1


def test_v111_kv_sticky_follow_up_moves_only_when_its_copy_is_past_the_high_water_mark():
    st = _dp2_state()
    a, b = st.backends
    st.record_prefix("chat-1", 0)
    a.kv, b.kv = _kv(_gib(80)), _kv(_gib(10))
    stay = st.acquire_backend("chat-1", body_bytes=300 * 1024)
    assert stay is not None and stay[0].index == 0 and st.last_acquire_hit_kind == "full"
    st.release_backend(stay[0])
    a.kv = _kv(_gib(90))
    moved = st.acquire_backend("chat-1", body_bytes=300 * 1024)
    assert moved is not None and moved[0].index == 1 and st.status_payload()["kv_sticky_moves_total"] == 1
    st.release_backend(moved[0])
    st.record_prefix("chat-2", 0)
    b.kv = _kv(_gib(95))
    both_full = st.acquire_backend("chat-2", body_bytes=300 * 1024)
    assert both_full is not None and both_full[0].index == 0, "with every copy past the mark a chat stays home"


def test_v111_kv_copies_without_kv_bytes_keep_the_read_queue_order():
    """Qwen dp4 today: cards report prefix cache counts but no KV bytes, so placement is the v1.10-b order."""
    st = _v110_state()
    b0, b1, b2 = st.backends
    for b in st.backends:
        b.kv = _kv(0, cap=0, host_hits=5)
    b0.inflight, b0.reading_bytes, b0.reads_open = 1, 400 * 1024, 1
    b1.inflight = 3
    b2.inflight, b2.reading_bytes, b2.reads_open = 1, 20 * 1024, 1
    pick = st.acquire_backend("new-chat", body_bytes=300 * 1024)
    assert pick is not None and pick[0].index == 2


def test_v111_kv_view_from_copy_status():
    import banz_router_v110 as v110

    deepseek = {"kv_cache": {"used_bytes": 7, "capacity_bytes": 10, "chats_resident": 3, "evictions": 2,
                             "host_hits": 4, "host_misses": 1, "reread_tokens": 900, "largest_chat_tokens": 512000},
                "runner_bridge": {"slot_evictions_sent": 99}}
    v = v110.kv_view_of(deepseek)
    assert (v.used_bytes, v.capacity_bytes, v.chats_resident, v.evictions) == (7, 10, 3, 2)
    assert (v.host_hits, v.host_misses, v.reread_tokens, v.largest_chat_tokens) == (4, 1, 900, 512000)
    assert abs(v.used_fraction - 0.7) < 1e-9
    qwen = {"prefix_cache": {"entries": 18, "hits": 7, "misses": 24, "matched_tokens": 429927,
                             "prompt_tokens_total": 961771},
            "runner_bridge": {"slot_evictions_sent": 6}}
    q = v110.kv_view_of(qwen)
    assert (q.capacity_bytes, q.chats_resident, q.evictions, q.host_hits, q.host_misses) == (0, 18, 6, 7, 24)
    assert q.uncached_prompt_tokens == 531844 and q.reread_tokens == 0 and q.used_fraction == 0.0
    assert v110.kv_view_of({}) is None


def test_v111_kv_alerts_warn_once_past_the_mark_and_on_reread_spikes():
    import banz_router_v110 as v110

    logged: list[str] = []
    alerts = v110.KvAlerts(high_water=0.85, reread_floor_per_min=100_000, log=logged.append)
    alerts.observe(0, _kv(80, cap=100), now_s=0.0)
    alerts.observe(0, _kv(86, cap=100), now_s=5.0)
    alerts.observe(0, _kv(90, cap=100), now_s=10.0)
    assert len([m for m in logged if "high-water" in m]) == 1
    alerts.observe(0, _kv(70, cap=100), now_s=15.0)
    alerts.observe(0, _kv(88, cap=100), now_s=20.0)
    assert len([m for m in logged if "high-water" in m]) == 2, "a copy that fell back and crossed again warns again"
    alerts.observe(1, _kv(0, cap=0, reread_tokens=0), now_s=0.0)
    alerts.observe(1, _kv(0, cap=0, reread_tokens=50_000), now_s=60.0)
    alerts.observe(1, _kv(0, cap=0, reread_tokens=400_000), now_s=120.0)
    assert any("reread" in m and "copy 1" in m for m in logged), "a reread spike past the floor was not logged"


def test_v111_metrics_export_kv_per_copy():
    st = _dp2_state()
    a, b = st.backends
    a.kv = _kv(_gib(30), chats_resident=4, reread_tokens=1200)
    text = st.render_prometheus_metrics()
    assert f'banz_dp4_backend_kv_used_bytes{{index="0",backend="{a.url}"}} {_gib(30)}' in text
    assert f'banz_dp4_backend_kv_free_bytes{{index="0",backend="{a.url}"}} {_gib(70)}' in text
    assert f'banz_dp4_backend_kv_reread_tokens_total{{index="0",backend="{a.url}"}} 1200' in text
    assert f'banz_dp4_backend_kv_chats_resident{{index="1",backend="{b.url}"}} 0' in text


def test_v111_kv_poll_reads_every_copys_kv_and_epoch():
    import banz_router_v110 as v110

    async def scenario() -> list[Any]:
        servers = [await _v110_fake_card(0.0, 0, "ready") for _ in range(2)]
        st = dp4.Dp4RouterState(dp4.RouterConfig(
            backends=tuple(f"http://127.0.0.1:{port}" for _, port in servers), initial_healthy=True))
        try:
            await v110.kv_poll_round(st.backends, v110.KvAlerts(log=lambda m: None), st.forget_backend_kv, 0.0)
        finally:
            for server, _ in servers:
                server.close()
        return st.backends

    cards = asyncio.run(scenario())
    assert all(c.kv is not None and c.kv.capacity_bytes == 0 and c.kv_epoch == (0, 0, 0) for c in cards)


def test_v111_answer_check_normalizes_whitespace_and_ignores_truncated_thinking():
    import banz_router_v110 as v110

    # Reasoning-only truncated replies must be treated as inconclusive (None), never a mismatch strike.
    r_one_nl = {"content": [{"type": "thinking", "thinking": "Thinking Process:\n"}]}
    r_two_nl = {"content": [{"type": "thinking", "thinking": "Thinking Process:\n\n"}]}
    assert v110.reply_text(r_one_nl) is None
    assert v110.reply_text(r_two_nl) is None

    # Final text answers ignore thinking prefix and normalize whitespace differences.
    r_text_a = {"content": [{"type": "thinking", "thinking": "Step 1\n"}, {"type": "text", "text": "  ready \n"}]}
    r_text_b = {"content": [{"type": "thinking", "thinking": "Different\n\n"}, {"type": "text", "text": "ready"}]}
    assert v110.reply_text(r_text_a) == "ready"
    assert v110.reply_text(r_text_b) == "ready"
    assert v110.reply_text({"content": []}) == ""

    cards = _v110_state().backends
    for _ in range(4):
        v110.apply_answer_results(cards, {0: "ready\n", 1: "ready\n\n", 2: None}, 3)
    assert all(c.healthy and not c.answer_down and c.answer_failures == 0 for c in cards)
