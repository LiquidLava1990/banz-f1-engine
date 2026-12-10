#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Banz F1 Unified Prefix-Aware Least-Busy DP4 HTTP/SSE Router.

Fronts N local `banz-f1-server` replicas (e.g. 4x 1-card Qwen4-35B-A3B TP1
champions on Node A Cards 4, 5, 6, 7 listening on `127.0.0.1:18284..18287`)
behind one unified HTTP/1.1 endpoint (default `:18274`) supporting both OpenAI
(`/v1/chat/completions`, `/v1/models`) and Anthropic (`/v1/messages`) streaming
and non-streaming APIs.

Design properties:
  - 100% pure Python stdlib `asyncio` (zero external dependencies).
  - Background `/ready` (fallback `/health` on 404) health prober with automatic
    failover when any card is down, loading weights, or returns unhealthy status.
  - Prefix-aware + least-busy routing: hashes normalized system prompt(s),
    declared tool names, and the FULL first user turn across all content blocks
    using independent UTF-8 byte caps (`--prefix-system-bytes` default 65536 B,
    `--prefix-tools-bytes` default 16384 B, `--prefix-bytes` default 1048576 B
    / 1 MiB, plus a 4096 B rolling tail digest whenever a section exceeds its
    head cap) and explicit domain separators into a bounded LRU + TTL SHA-256
    table. Sticks to the warm backend only when it is healthy, within
    `inflight <= min_inflight + sticky_slack` (default `1`), AND either the
    warm backend is idle (`inflight == 0`), all healthy backends are already
    busy (`min_inflight > 0`), or `--sticky-allow-colocate-over-idle` is set.
    When any healthy backend is idle (`inflight == 0`) and the warm backend is
    busy, routes to an idle backend so concurrent bursts keep full B=1 DFlash2
    speculative speed (least-busy with round-robin tie-break).
  - True zero-buffering SSE / chunked / Content-Length streaming.
  - Active client-abort propagation: closes the upstream backend TCP socket as
    soon as the client disconnects mid-prefill or mid-stream so the backend
    cancels its Gaudi 2 slot immediately.
  - Optional constant-time API key authentication (`--api-key` or `BANZ_API_KEY`
    env var): checks `Authorization: Bearer <key>` (case-insensitive scheme) or
    `x-api-key: <key>` via `hmac.compare_digest` on all non-probe routes
    (`/v1/*`, `/api/*`, `/metrics`), leaving `/health` and `/ready` open unless
    `--auth-protect-health` is passed. Logs a startup warning on non-loopback
    binds (e.g. `0.0.0.0`) when auth is disabled.
  - Local `/health`, `/ready`, and Prometheus 0.0.4 `/metrics` endpoints.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import hmac
import json
import math
import os
import signal
import sys
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DEFAULT_BACKENDS = (
    "http://127.0.0.1:18284",
    "http://127.0.0.1:18285",
    "http://127.0.0.1:18286",
    "http://127.0.0.1:18287",
)

HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)

MAX_HEADER_BYTES = 64 * 1024
MAX_HEADER_LINES = 256
STREAM_READ_BYTES = 8192
MAX_INTERIM_1XX_RESPONSES = 8
ASYNC_HASH_OFFLOAD_BYTES = 256 * 1024

ALLOWED_HTTP_METHODS = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})

# Public inference routes exposed via :18274 (Opus #44d P2-12: admin /v1/engine/* is blocked 403).
ALLOWED_PROXY_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/messages/count_tokens",
        "/v1/models",
        "/v1/completions",
        "/v1/responses",
    }
)


# Only generation routes participate in prefix hashing & sticky LRU recording (Audit P2-4:
# excludes auxiliary routes such as /v1/messages/count_tokens so token counts cannot shift affinity).
PREFIX_ROUTED_PATHS = frozenset(
    {
        "/v1/chat/completions",
        "/v1/messages",
        "/v1/responses",
    }
)

BILLING_HEADER_PREFIX = "x-anthropic-billing-header"

DEFAULT_PREFIX_USER_BYTES = 1024 * 1024  # 1 MiB (Opus #44d-2 P1-3)
DEFAULT_PREFIX_SYSTEM_BYTES = 65536
DEFAULT_PREFIX_TOOLS_BYTES = 16384
DEFAULT_PREFIX_TAIL_BYTES = 4096
DEFAULT_SYSTEM_PREFIX_MIN_BYTES = 512  # Wave-7: min normalized system+tools UTF-8 bytes for secondary affinity
DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024  # 16 MiB (Opus #44d-2 P2-N2)
DEFAULT_SPILL_MAX_BODY_BYTES = 32 * 1024  # 32 KiB (Audit P0-2: keep long prompts on warm card)
DEFAULT_UNHEALTHY_THRESHOLD = 3  # Audit P1-3: hysteresis against single slow /ready probe
DEFAULT_RECOVERY_THRESHOLD = 2  # Audit P1-3: require 2 consecutive good probes to recover


def _is_ascii_digits(val: str) -> bool:
    """Strict ASCII decimal digit check (rejects Latin-1 superscripts like '²'; Opus #44d P2-8)."""
    return bool(val) and val.isascii() and val.isdigit()


def _has_path_traversal(path_only: str) -> bool:
    """Reject dot-dot traversal segments, encoded `%2e`/`%2f` (any case), and backslashes."""
    low = path_only.lower()
    if "\\" in path_only or "%2e" in low or "%2f" in low:
        return True
    return any(seg == ".." for seg in path_only.split("/"))


def _is_valid_request_target(target: str) -> bool:
    """Validate origin-form request target has no control chars, whitespace, or path traversal."""
    if not target.startswith("/"):
        return False
    if not all(0x21 <= ord(ch) <= 0x7E for ch in target):
        return False
    path_only = target.split("?", 1)[0]
    return not _has_path_traversal(path_only)


def _classify_proxy_path(path_only: str) -> int:
    """Return 0 if allowed public inference path, 403 for admin /v1/engine/*, else 404."""
    if _has_path_traversal(path_only):
        return 404
    if path_only == "/v1/engine" or path_only.startswith("/v1/engine/"):
        return 403
    if path_only in ALLOWED_PROXY_PATHS or path_only.startswith("/v1/models/"):
        return 0
    return 404


@dataclass(frozen=True)
class RouterConfig:
    host: str = "127.0.0.1"
    port: int = 18274
    backends: tuple[str, ...] = DEFAULT_BACKENDS
    health_path: str = "/ready"
    health_interval_s: float = 2.0
    health_timeout_s: float = 1.5
    header_timeout_s: float = 15.0
    body_timeout_s: float = 60.0
    connect_timeout_s: float = 5.0
    read_timeout_s: float = 600.0
    first_byte_timeout_s: float | None = None
    client_drain_timeout_s: float = 30.0
    shutdown_grace_s: float = 5.0
    max_connections: int = 256
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    prefix_bytes: int = DEFAULT_PREFIX_USER_BYTES
    prefix_system_bytes: int = DEFAULT_PREFIX_SYSTEM_BYTES
    prefix_tools_bytes: int = DEFAULT_PREFIX_TOOLS_BYTES
    prefix_tail_bytes: int = DEFAULT_PREFIX_TAIL_BYTES
    prefix_max_entries: int = 4096
    prefix_ttl_s: float = 1800.0
    sticky_slack: int = 1
    sticky_allow_colocate_over_idle: bool = False
    spill_max_body_bytes: int = DEFAULT_SPILL_MAX_BODY_BYTES
    unhealthy_threshold: int = DEFAULT_UNHEALTHY_THRESHOLD
    recovery_threshold: int = DEFAULT_RECOVERY_THRESHOLD
    max_retries: int = 1
    initial_healthy: bool = False
    api_key: str = field(default="", repr=False)
    auth_protect_health: bool = False

    def effective_first_byte_timeout_s(self) -> float:
        return self.read_timeout_s if self.first_byte_timeout_s is None else self.first_byte_timeout_s


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})


def is_loopback_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    return h in _LOOPBACK_HOSTS or h.startswith("127.")


def format_unauthenticated_bind_warning(host: str, port: int) -> str | None:
    """Return a clear stderr warning when binding non-loopback without auth (Audit #1 P0-2)."""
    if is_loopback_host(host):
        return None
    return (
        f"[banz_dp4_router] WARNING: binding to non-loopback address {host}:{port} with "
        f"authentication DISABLED (--api-key / BANZ_API_KEY unset)! Set BANZ_API_KEY or "
        f"--api-key before exposing this port on LAN/public networks."
    )


def resolve_api_key(cli_api_key: str | None) -> str:
    """Resolve effective API key from `--api-key` (if passed) else `BANZ_API_KEY` env var."""
    raw = os.environ.get("BANZ_API_KEY", "") if cli_api_key is None else cli_api_key
    return raw.strip()


def is_request_authorized(req_headers: list[tuple[str, str]], expected_key: str) -> bool:
    """Constant-time API key check matching `Authorization: Bearer <key>` or `x-api-key: <key>`.

    Opus Deep Audit #1 P0-2: matches `banz-f1-server` (`http_server.rs:2879`) semantics:
      - Accepts if EITHER `Authorization: Bearer <key>` (case-insensitive `Bearer` scheme)
        OR `x-api-key: <key>` equals `expected_key` via `hmac.compare_digest`.
      - Rejects duplicate `Authorization` or duplicate `x-api-key` headers (anti-smuggling).
      - Evaluates both headers without short-circuiting so timing does not leak which matched.
    """
    if not expected_key:
        return True
    expected_b = expected_key.encode("utf-8")
    auth_vals: list[str] = []
    xkey_vals: list[str] = []
    for k, v in req_headers:
        kl = k.lower()
        if kl == "authorization":
            auth_vals.append(v)
        elif kl == "x-api-key":
            xkey_vals.append(v)
    if len(auth_vals) > 1 or len(xkey_vals) > 1:
        return False
    matched = False
    if auth_vals:
        parts = auth_vals[0].strip().split(None, 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            cand = parts[1].strip().encode("utf-8")
            if hmac.compare_digest(cand, expected_b):
                matched = True
    if xkey_vals:
        cand = xkey_vals[0].strip().encode("utf-8")
        if hmac.compare_digest(cand, expected_b):
            matched = True
    return matched


@dataclass
class BackendState:
    index: int
    url: str
    host: str
    port: int
    base_path: str
    healthy: bool = False
    inflight: int = 0
    requests_total: int = 0
    errors_total: int = 0
    prefix_hits_total: int = 0
    bytes_streamed_total: int = 0
    last_probe_status: int = 0
    last_probe_ms: float = 0.0
    last_error: str = ""
    consecutive_failures: int = 0
    consecutive_successes: int = 0

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "url": self.url,
            "healthy": self.healthy,
            "inflight": self.inflight,
            "requests_total": self.requests_total,
            "errors_total": self.errors_total,
            "prefix_hits_total": self.prefix_hits_total,
            "bytes_streamed_total": self.bytes_streamed_total,
            "last_probe_status": self.last_probe_status,
            "last_probe_ms": round(self.last_probe_ms, 2),
            "consecutive_failures": self.consecutive_failures,
            "consecutive_successes": self.consecutive_successes,
            "last_error": self.last_error,
        }


def parse_backend_url(raw_url: str, index: int, *, initial_healthy: bool = False) -> BackendState:
    cleaned = raw_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError(f"backend[{index}] URL is empty")
    parts = urlsplit(cleaned)
    if parts.scheme.lower() != "http":
        raise ValueError(f"backend[{index}] {cleaned!r}: only http:// scheme is supported")
    if not parts.hostname:
        raise ValueError(f"backend[{index}] {cleaned!r}: missing hostname")
    port = parts.port if parts.port is not None else 80
    if not (1 <= port <= 65535):
        raise ValueError(f"backend[{index}] {cleaned!r}: port out of range ({port})")
    base_path = parts.path.rstrip("/")
    if parts.query or parts.fragment:
        raise ValueError(f"backend[{index}] {cleaned!r}: query/fragment not allowed in backend URL")
    return BackendState(
        index=index,
        url=cleaned,
        host=parts.hostname,
        port=port,
        base_path=base_path,
        healthy=initial_healthy,
    )


class _NormalizedSectionHasher:
    """Incremental whitespace-normalizing UTF-8 SHA-256 hasher with strict byte caps.

    Opus #44d-2 P1-3 + NIT 8: budgets strictly in UTF-8 bytes (never mixing character counts
    with byte counts), streams across every block of a multi-block content list in O(N) time
    and O(tail_bytes) RAM, and matches `sha256(" ".join(text.strip().split()).encode("utf-8"))`
    when within `max_bytes`. If normalized UTF-8 output exceeds `max_bytes`, also digests the
    total normalized byte length and rolling last `tail_bytes` normalized UTF-8 bytes so prompts
    sharing massive leading boilerplate (e.g. > 20 KB `<system-reminder>` or > 1 MiB prefix)
    still separate cleanly.
    """

    def __init__(
        self,
        max_bytes: int,
        tail_bytes: int = DEFAULT_PREFIX_TAIL_BYTES,
        *,
        skip_billing_header: bool = False,
    ) -> None:
        self.max_bytes = max(0, max_bytes)
        self.tail_bytes = max(0, tail_bytes)
        self.skip_billing_header = skip_billing_header
        self._sha = hashlib.sha256()
        self._head_used = 0
        self._total_bytes = 0
        self._has_any_token = False
        self._pending_space = False
        self._tail = bytearray()
        self._truncated = False

    def _feed_bytes(self, data: bytes) -> None:
        if not data:
            return
        n = len(data)
        self._total_bytes += n
        if self._head_used < self.max_bytes:
            take = min(n, self.max_bytes - self._head_used)
            self._sha.update(data[:take])
            self._head_used += take
            if take < n:
                self._truncated = True
        else:
            self._truncated = True

        if self.tail_bytes > 0 and self._total_bytes + self.tail_bytes >= self.max_bytes:
            if n >= self.tail_bytes:
                self._tail = bytearray(data[-self.tail_bytes :])
            else:
                self._tail.extend(data)
                excess = len(self._tail) - self.tail_bytes
                if excess > 0:
                    del self._tail[:excess]

    def feed_boundary(self) -> None:
        """Insert a single normalized space boundary before the next non-empty token."""
        if self._has_any_token:
            self._pending_space = True

    def feed_text(self, text: str) -> None:
        if not text or self.max_bytes <= 0:
            return
        chunk_chars = 65536
        for start in range(0, len(text), chunk_chars):
            part = text[start : start + chunk_chars]
            lead_ws = part[0].isspace()
            trail_ws = part[-1].isspace()
            tokens = part.split()
            if not tokens:
                if self._has_any_token:
                    self._pending_space = True
                continue
            if self._has_any_token and (self._pending_space or lead_ws):
                self._feed_bytes(b" ")
            for idx, tok in enumerate(tokens):
                if idx > 0:
                    self._feed_bytes(b" ")
                self._feed_bytes(tok.encode("utf-8", errors="replace"))
            self._has_any_token = True
            self._pending_space = trail_ws

    def _clean_text(self, text: str) -> str:
        """Drop per-request Claude Code billing header lines when hashing system prompts (P0-1)."""
        if not self.skip_billing_header or not text:
            return text
        if BILLING_HEADER_PREFIX not in text.lower():
            return text
        lines = text.splitlines(keepends=True)
        idx = 0
        dropped = False
        while idx < len(lines) and lines[idx].lstrip().lower().startswith(BILLING_HEADER_PREFIX):
            idx += 1
            dropped = True
        if not dropped:
            return text
        return "".join(lines[idx:])

    def feed_content(self, content: Any, _depth: int = 0) -> None:
        """Stream OpenAI/Anthropic string or multi-block list content without early block drop."""
        if content is None or self.max_bytes <= 0 or _depth > 4:
            return
        if isinstance(content, str):
            cleaned = self._clean_text(content)
            if cleaned.strip():
                self.feed_text(cleaned)
            return
        if isinstance(content, list):
            for item in content:
                if isinstance(item, str):
                    cleaned = self._clean_text(item)
                    if cleaned.strip():
                        self.feed_boundary()
                        self.feed_text(cleaned)
                elif isinstance(item, dict):
                    txt = item.get("text")
                    if isinstance(txt, str) and txt:
                        cleaned = self._clean_text(txt)
                        if cleaned.strip():
                            self.feed_boundary()
                            self.feed_text(cleaned)
                    elif isinstance(item.get("content"), str) and item["content"]:
                        cleaned = self._clean_text(item["content"])
                        if cleaned.strip():
                            self.feed_boundary()
                            self.feed_text(cleaned)
                    elif isinstance(item.get("content"), list) and _depth < 4:
                        self.feed_boundary()
                        self.feed_content(item["content"], _depth + 1)
                    else:
                        ty = str(item.get("type") or "")
                        if ty:
                            self.feed_boundary()
                            self.feed_text(f"[{ty}]")

    def digest(self) -> bytes:
        if not self._has_any_token:
            return b""
        out = self._sha.copy()
        if self._truncated:
            out.update(b"\x00tail\x00")
            out.update(str(self._total_bytes).encode("ascii"))
            out.update(b"\x00")
            if self._tail:
                out.update(self._tail)
        return out.digest()


def _extract_tool_names(tools: Any) -> list[str]:
    if not isinstance(tools, list):
        return []
    names: list[str] = []
    for item in tools:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        nm = fn.get("name")
        if isinstance(nm, str) and nm:
            names.append(nm)
    return names


# OpenAI Responses API (/v1/responses) item types emitted by the model that terminate
# the initial user turn (even when no prose `role: "assistant"` message precedes a tool call).
_RESPONSE_ASSISTANT_ITEM_TYPES = frozenset(
    {
        "reasoning",
        "function_call",
        "custom_tool_call",
        "local_shell_call",
        "computer_call",
        "web_search_call",
        "file_search_call",
        "code_interpreter_call",
        "image_generation_call",
        "mcp_call",
    }
)


def _feed_leading_turn_items(
    items: list[Any],
    sys_hasher: _NormalizedSectionHasher,
    user_hasher: _NormalizedSectionHasher,
) -> None:
    """Hash all system/developer and leading non-assistant items before the first assistant turn.

    Opus #44d-3 P1-4 + P2-N6: works identically for Chat/Anthropic `messages` lists and
    Responses API `input` lists (including multi-message leading user boilerplate such as
    environment context followed by the user's real prompt, while staying Turn-N stable once
    the model emits an `assistant` message, `reasoning`, or tool call).
    """
    for item in items:
        if isinstance(item, str):
            if item:
                user_hasher.feed_boundary()
                user_hasher.feed_text(item)
            continue
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        item_type = str(item.get("type") or "").strip().lower()
        if role == "assistant" or item_type in _RESPONSE_ASSISTANT_ITEM_TYPES:
            break
        if role in ("system", "developer"):
            sys_hasher.feed_boundary()
            sys_hasher.feed_content(item.get("content"))
        elif "content" in item and item["content"] is not None:
            user_hasher.feed_boundary()
            user_hasher.feed_content(item["content"])
        elif isinstance(item.get("text"), str) and item["text"]:
            user_hasher.feed_boundary()
            user_hasher.feed_text(item["text"])
        elif isinstance(item.get("output"), str) and item["output"]:
            user_hasher.feed_boundary()
            user_hasher.feed_text(item["output"])


def extract_prefix_hashes(
    body: bytes,
    max_prefix_bytes: int = DEFAULT_PREFIX_USER_BYTES,
    *,
    max_system_bytes: int = DEFAULT_PREFIX_SYSTEM_BYTES,
    max_tools_bytes: int = DEFAULT_PREFIX_TOOLS_BYTES,
    tail_bytes: int = DEFAULT_PREFIX_TAIL_BYTES,
    min_system_bytes: int = DEFAULT_SYSTEM_PREFIX_MIN_BYTES,
) -> tuple[str | None, str | None]:
    """Compute `(full_hash, system_hash)` SHA-256 prefix keys for OpenAI, Responses, and Anthropic JSON.

    Supports `/v1/chat/completions` (`messages`), `/v1/messages` (`system` + `messages`),
    `/v1/responses` (`instructions` + `input` string or item list), and `/v1/completions`
    (`prompt`). Hashes each logical part (system/developer instructions with leading
    `x-anthropic-billing-header` lines stripped, declared tool names, and every leading
    non-assistant message before the first assistant/model output item across ALL content blocks)
    incrementally using strict, independent UTF-8 byte caps (default: 64 KiB system, 16 KiB tools,
    1 MiB first user turn) plus a 4 KiB rolling tail hash whenever any section exceeds its head cap.

    Wave-7 secondary `system_hash`: hashes `system + tools` alone (skipping `x-anthropic-billing-header`)
    whenever their combined normalized UTF-8 byte length is `>= min_system_bytes` (default 512 B),
    so brand-new sessions and spawned subagents sharing an ~18K-token system+tools prompt land on
    warm cards when `full_hash` misses.

    Passing `max_prefix_bytes <= 0` (`--prefix-bytes 0`) disables all prefix hashing and returns
    `(None, None)`.
    """
    if not body or max_prefix_bytes <= 0:
        return None, None
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
        return None, None
    if not isinstance(payload, dict):
        return None, None

    sys_hasher = _NormalizedSectionHasher(
        max_system_bytes, tail_bytes=tail_bytes, skip_billing_header=True
    )
    if "system" in payload and payload["system"] is not None:
        sys_hasher.feed_content(payload["system"])
    if "instructions" in payload and payload["instructions"] is not None:
        sys_hasher.feed_boundary()
        sys_hasher.feed_content(payload["instructions"])

    tools_hasher = _NormalizedSectionHasher(max_tools_bytes, tail_bytes=tail_bytes)
    tool_names = _extract_tool_names(payload.get("tools"))
    if tool_names:
        for idx, nm in enumerate(tool_names):
            tools_hasher.feed_text(nm if idx == 0 else f",{nm}")

    user_hasher = _NormalizedSectionHasher(max_prefix_bytes, tail_bytes=tail_bytes)
    is_legacy_prompt = False
    messages = payload.get("messages")
    resp_input = payload.get("input")
    if isinstance(messages, list):
        _feed_leading_turn_items(messages, sys_hasher, user_hasher)
    elif isinstance(resp_input, str):
        user_hasher.feed_text(resp_input)
    elif isinstance(resp_input, list):
        _feed_leading_turn_items(resp_input, sys_hasher, user_hasher)
    elif isinstance(payload.get("prompt"), str):
        is_legacy_prompt = True
        user_hasher.feed_text(payload["prompt"])

    sys_digest = sys_hasher.digest()
    tools_digest = tools_hasher.digest()
    user_digest = user_hasher.digest()

    if not (sys_digest or tools_digest or user_digest):
        return None, None

    combined = hashlib.sha256()
    if sys_digest:
        combined.update(b"sys\x00")
        combined.update(sys_digest)
    if tools_digest:
        combined.update(b"tools\x00")
        combined.update(tools_digest)
    if user_digest:
        tag = b"p0\x00" if is_legacy_prompt else b"u0\x00"
        combined.update(tag)
        combined.update(user_digest)
    full_hash = combined.hexdigest()

    system_hash: str | None = None
    sys_tools_bytes = sys_hasher._total_bytes + tools_hasher._total_bytes
    if (sys_digest or tools_digest) and sys_tools_bytes >= max(0, min_system_bytes):
        st_sha = hashlib.sha256()
        st_sha.update(b"systools\x00")
        if sys_digest:
            st_sha.update(b"sys\x00")
            st_sha.update(sys_digest)
        if tools_digest:
            st_sha.update(b"tools\x00")
            st_sha.update(tools_digest)
        system_hash = st_sha.hexdigest()

    return full_hash, system_hash


def extract_prefix_hash(
    body: bytes,
    max_prefix_bytes: int = DEFAULT_PREFIX_USER_BYTES,
    *,
    max_system_bytes: int = DEFAULT_PREFIX_SYSTEM_BYTES,
    max_tools_bytes: int = DEFAULT_PREFIX_TOOLS_BYTES,
    tail_bytes: int = DEFAULT_PREFIX_TAIL_BYTES,
) -> str | None:
    """Compute the primary full SHA-256 prefix key (wrapper over `extract_prefix_hashes`)."""
    full_hash, _ = extract_prefix_hashes(
        body,
        max_prefix_bytes,
        max_system_bytes=max_system_bytes,
        max_tools_bytes=max_tools_bytes,
        tail_bytes=tail_bytes,
    )
    return full_hash


def _prom_escape(val: str) -> str:
    return val.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _sanitize_header_token(val: str) -> str:
    return val.replace("\r", "").replace("\n", "")


def _error_payload(path: str, status: int, message: str) -> bytes:
    if path.startswith("/v1/messages"):
        etype = (
            "authentication_error"
            if status == 401
            else "overloaded_error"
            if status == 503
            else "invalid_request_error"
            if 400 <= status < 500
            else "api_error"
        )
        obj = {"type": "error", "error": {"type": etype, "message": message}}
    else:
        etype = (
            "authentication_error"
            if status == 401
            else "service_unavailable"
            if status == 503
            else "invalid_request_error"
            if 400 <= status < 500
            else "server_error"
        )
        obj = {"error": {"message": message, "type": etype, "code": status}}
    return json.dumps(obj, separators=(",", ":")).encode("utf-8")


_STATUS_REASONS: dict[int, str] = {
    200: "OK",
    400: "Bad Request",
    401: "Unauthorized",
    403: "Forbidden",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    413: "Payload Too Large",
    431: "Request Header Fields Too Large",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
}


async def _drain_client(writer: asyncio.StreamWriter, timeout_s: float) -> bool:
    """Bounded client drain preventing stalled sockets from pinning `inflight` (Opus #44d P2-11)."""
    try:
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)
        return True
    except asyncio.TimeoutError:
        # Opus #44d-2 NIT 6: abort buffered transport immediately so it cannot outlive the slot.
        transport = getattr(writer, "transport", None)
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.abort()
        return False
    except (ConnectionError, OSError, BrokenPipeError):
        return False


async def _write_simple_response(
    writer: asyncio.StreamWriter,
    status: int,
    body: bytes,
    *,
    content_type: str = "application/json",
    extra_headers: dict[str, str] | None = None,
    drain_timeout_s: float = 10.0,
) -> None:
    reason = _STATUS_REASONS.get(status, "OK" if status < 400 else "Error")
    lines = [
        f"HTTP/1.1 {status} {reason}",
        f"Content-Type: {content_type}",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    if extra_headers:
        for k, v in extra_headers.items():
            lines.append(f"{_sanitize_header_token(k)}: {_sanitize_header_token(v)}")
    head = ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
    writer.write(head)
    if body:
        writer.write(body)
    await _drain_client(writer, drain_timeout_s)


class Dp4RouterState:
    """Thread-single-loop router scheduler tracking inflight counts, health, and prefix LRU."""

    def __init__(self, cfg: RouterConfig, *, clock: Any = time.monotonic) -> None:
        if not cfg.backends:
            raise ValueError("at least one backend URL is required")
        self.cfg = cfg
        self._clock = clock
        self.backends: list[BackendState] = [
            parse_backend_url(u, i, initial_healthy=cfg.initial_healthy)
            for i, u in enumerate(cfg.backends)
        ]
        # Maps full prefix_sha256 -> (backend_index, last_touch_monotonic_s)
        self.prefix_lru: OrderedDict[str, tuple[int, float]] = OrderedDict()
        # Wave-7: maps system+tools sha256 -> {backend_index: last_touch_monotonic_s}
        self.system_prefix_lru: OrderedDict[str, dict[int, float]] = OrderedDict()
        self._rr_cursor: int = 0
        self.requests_total: int = 0
        self.prefix_hits_total: int = 0
        self.system_prefix_hits_total: int = 0
        self.prefix_misses_total: int = 0
        self.failovers_total: int = 0
        self.client_aborts_total: int = 0
        self.auth_rejections_total: int = 0
        self.last_acquire_q4_spill: bool = False
        self.last_acquire_hit_kind: str = "miss"
        self.started_at: float = float(clock())

    def healthy_count(self) -> int:
        return sum(1 for b in self.backends if b.healthy)

    def has_eligible_backend(self, *, exclude: set[int] | None = None) -> bool:
        return any(
            b.healthy and (exclude is None or b.index not in exclude) for b in self.backends
        )

    def _evict_expired_prefix(self, now: float) -> None:
        ttl = self.cfg.prefix_ttl_s
        if ttl <= 0:
            return
        while self.prefix_lru:
            _k, (_idx, ts) = next(iter(self.prefix_lru.items()))
            if now - ts > ttl:
                self.prefix_lru.popitem(last=False)
            else:
                break
        while self.system_prefix_lru:
            _sk, card_map = next(iter(self.system_prefix_lru.items()))
            newest = max(card_map.values()) if card_map else 0.0
            if not card_map or (now - newest) > ttl:
                self.system_prefix_lru.popitem(last=False)
            else:
                break

    def record_system_prefix(
        self,
        system_key: str | None,
        backend_index: int,
    ) -> bool:
        """Record secondary `system+tools` affinity (multi-card set per key for subagent fan-out)."""
        if not system_key or self.cfg.prefix_max_entries <= 0:
            return False
        if not (0 <= backend_index < len(self.backends)):
            return False
        now = float(self._clock())
        self._evict_expired_prefix(now)
        card_map = self.system_prefix_lru.get(system_key)
        if card_map is None:
            card_map = {}
            self.system_prefix_lru[system_key] = card_map
        elif self.cfg.prefix_ttl_s > 0:
            ttl = self.cfg.prefix_ttl_s
            stale = [idx for idx, ts in card_map.items() if (now - ts) > ttl]
            for idx in stale:
                card_map.pop(idx, None)
        card_map[backend_index] = now
        self.system_prefix_lru.move_to_end(system_key)
        while len(self.system_prefix_lru) > self.cfg.prefix_max_entries:
            self.system_prefix_lru.popitem(last=False)
        return True

    def record_prefix(
        self,
        prefix_key: str | None,
        backend_index: int,
        *,
        preserve_existing_healthy: bool = False,
    ) -> bool:
        """Record prefix -> backend affinity.

        Opus audit P2-1: When `preserve_existing_healthy=True` (used after a Q4 spill off a busy
        warm card onto an idle card), keep an existing live, non-expired, healthy mapping intact
        so a short side request cannot pull a long session's affinity off its warm card.
        Returns `True` if `backend_index` was written, `False` if skipped/preserved.
        """
        if not prefix_key or self.cfg.prefix_max_entries <= 0:
            return False
        if not (0 <= backend_index < len(self.backends)):
            return False
        now = float(self._clock())
        self._evict_expired_prefix(now)
        if preserve_existing_healthy and prefix_key in self.prefix_lru:
            existing_idx, existing_ts = self.prefix_lru[prefix_key]
            ttl = self.cfg.prefix_ttl_s
            is_fresh = ttl <= 0 or (now - existing_ts) <= ttl
            if (
                is_fresh
                and 0 <= existing_idx < len(self.backends)
                and self.backends[existing_idx].healthy
            ):
                return False
        self.prefix_lru[prefix_key] = (backend_index, now)
        self.prefix_lru.move_to_end(prefix_key)
        while len(self.prefix_lru) > self.cfg.prefix_max_entries:
            self.prefix_lru.popitem(last=False)
        return True

    def acquire_backend(
        self,
        prefix_key: str | None,
        *,
        system_key: str | None = None,
        exclude: set[int] | None = None,
        body_bytes: int = 0,
    ) -> tuple[BackendState, bool] | None:
        """Select a healthy backend using two-tier prefix-aware least-busy scoring and increment `inflight`.

        Priority 1: `prefix_key` (`full_hash` = system + tools + leading user turn).
        Priority 2: `system_key` (`system_hash` = system + tools >= 512 B), selecting the least-busy
                    warm card (with round-robin tie-break) within `sticky_slack` so spawned subagents
                    reuse warm system prompts and fan out cleanly across warm cards.
        Priority 3: Least-busy eligible backend with round-robin tie-break.

        Returns `(backend, is_prefix_hit)` or `None` if zero eligible healthy backends exist.
        Caller MUST pair every non-None return with `release_backend(backend)`.
        """
        self.last_acquire_q4_spill = False
        self.last_acquire_hit_kind = "miss"
        candidates = [
            b for b in self.backends if b.healthy and (exclude is None or b.index not in exclude)
        ]
        if not candidates:
            return None

        min_inflight = min(b.inflight for b in candidates)
        now = float(self._clock())
        self._evict_expired_prefix(now)
        large_prompt = (
            self.cfg.spill_max_body_bytes == 0
            or body_bytes >= self.cfg.spill_max_body_bytes
        )
        n = len(self.backends)

        def _can_colocate(sb: BackendState) -> bool:
            return (
                sb.inflight == 0
                or min_inflight > 0
                or large_prompt
                or self.cfg.sticky_allow_colocate_over_idle
            )

        # Priority 1: exact full conversation prefix hit.
        if prefix_key is not None and prefix_key in self.prefix_lru:
            sticky_idx, ts = self.prefix_lru[prefix_key]
            if self.cfg.prefix_ttl_s > 0 and (now - ts) > self.cfg.prefix_ttl_s:
                self.prefix_lru.pop(prefix_key, None)
            elif exclude is None or sticky_idx not in exclude:
                sb = self.backends[sticky_idx]
                # Fable Q4 + Audit P0-2: spill off a busy warm card onto an idle card ONLY for
                # small prompts (`body_bytes < spill_max_body_bytes`). Long-context turns stay on
                # the warm card within `sticky_slack` to avoid a full 23-100K cold re-prefill.
                can_colocate = _can_colocate(sb)
                if (
                    sb.healthy
                    and can_colocate
                    and sb.inflight <= min_inflight + self.cfg.sticky_slack
                ):
                    self.prefix_lru[prefix_key] = (sticky_idx, now)
                    self.prefix_lru.move_to_end(prefix_key)
                    sb.inflight += 1
                    sb.requests_total += 1
                    sb.prefix_hits_total += 1
                    self.prefix_hits_total += 1
                    self.last_acquire_hit_kind = "full"
                    return sb, True
                if sb.healthy and not can_colocate:
                    self.last_acquire_q4_spill = True

        # Priority 2 (Wave-7): secondary system+tools warm-card affinity (least-busy among warm cards).
        if system_key is not None and system_key in self.system_prefix_lru:
            card_map = self.system_prefix_lru[system_key]
            ttl = self.cfg.prefix_ttl_s
            if ttl > 0:
                stale = [idx for idx, ts in card_map.items() if (now - ts) > ttl]
                for idx in stale:
                    card_map.pop(idx, None)
            if not card_map:
                self.system_prefix_lru.pop(system_key, None)
            else:
                warm_eligible: list[BackendState] = []
                for b_idx in card_map:
                    if not (0 <= b_idx < n):
                        continue
                    if exclude is not None and b_idx in exclude:
                        continue
                    sb = self.backends[b_idx]
                    if (
                        sb.healthy
                        and _can_colocate(sb)
                        and sb.inflight <= min_inflight + self.cfg.sticky_slack
                    ):
                        warm_eligible.append(sb)
                if warm_eligible:
                    warm_min = min(b.inflight for b in warm_eligible)
                    chosen_warm = min(
                        (b for b in warm_eligible if b.inflight == warm_min),
                        key=lambda b: (b.index - self._rr_cursor) % n,
                    )
                    self._rr_cursor = (chosen_warm.index + 1) % n
                    card_map[chosen_warm.index] = now
                    self.system_prefix_lru.move_to_end(system_key)
                    chosen_warm.inflight += 1
                    chosen_warm.requests_total += 1
                    chosen_warm.prefix_hits_total += 1
                    self.prefix_hits_total += 1
                    self.system_prefix_hits_total += 1
                    self.last_acquire_hit_kind = "system"
                    return chosen_warm, True

        # Priority 3: least-busy with fair round-robin tie-break across backends at `min_inflight`.
        chosen: BackendState | None = None
        for offset in range(n):
            idx = (self._rr_cursor + offset) % n
            b = self.backends[idx]
            if b.healthy and (exclude is None or idx not in exclude) and b.inflight == min_inflight:
                chosen = b
                self._rr_cursor = (idx + 1) % n
                break
        assert chosen is not None
        chosen.inflight += 1
        chosen.requests_total += 1
        if prefix_key is not None or system_key is not None:
            self.prefix_misses_total += 1
        return chosen, False

    def release_backend(self, backend: BackendState) -> None:
        if backend.inflight > 0:
            backend.inflight -= 1

    def status_payload(self) -> dict[str, Any]:
        healthy = self.healthy_count()
        total = len(self.backends)
        return {
            "status": "ok" if healthy > 0 else "degraded",
            "router": "banz_dp4_router",
            "healthy_backends": healthy,
            "total_backends": total,
            "requests_total": self.requests_total,
            "prefix_hits_total": self.prefix_hits_total,
            "system_prefix_hits_total": self.system_prefix_hits_total,
            "prefix_misses_total": self.prefix_misses_total,
            "prefix_cache_entries": len(self.prefix_lru),
            "system_prefix_cache_entries": len(self.system_prefix_lru),
            "sticky_slack": self.cfg.sticky_slack,
            "sticky_allow_colocate_over_idle": self.cfg.sticky_allow_colocate_over_idle,
            "spill_max_body_bytes": self.cfg.spill_max_body_bytes,
            "unhealthy_threshold": self.cfg.unhealthy_threshold,
            "recovery_threshold": self.cfg.recovery_threshold,
            "first_byte_timeout_s": self.cfg.effective_first_byte_timeout_s(),
            "auth_enabled": bool(self.cfg.api_key),
            "auth_rejections_total": self.auth_rejections_total,
            "failovers_total": self.failovers_total,
            "client_aborts_total": self.client_aborts_total,
            "uptime_s": round(max(0.0, float(self._clock()) - self.started_at), 2),
            "backends": [b.to_status_dict() for b in self.backends],
        }

    def render_prometheus_metrics(self) -> str:
        lines = [
            "# HELP banz_dp4_router_healthy_backends Number of healthy DP4 backends.",
            "# TYPE banz_dp4_router_healthy_backends gauge",
            f"banz_dp4_router_healthy_backends {self.healthy_count()}",
            "# HELP banz_dp4_router_total_backends Total configured DP4 backends.",
            "# TYPE banz_dp4_router_total_backends gauge",
            f"banz_dp4_router_total_backends {len(self.backends)}",
            "# HELP banz_dp4_router_requests_total Total proxied HTTP requests.",
            "# TYPE banz_dp4_router_requests_total counter",
            f"banz_dp4_router_requests_total {self.requests_total}",
            "# HELP banz_dp4_router_prefix_hits_total Sticky prefix-cache route hits (full + system).",
            "# TYPE banz_dp4_router_prefix_hits_total counter",
            f"banz_dp4_router_prefix_hits_total {self.prefix_hits_total}",
            "# HELP banz_dp4_router_system_prefix_hits_total Secondary system+tools warm-card affinity hits.",
            "# TYPE banz_dp4_router_system_prefix_hits_total counter",
            f"banz_dp4_router_system_prefix_hits_total {self.system_prefix_hits_total}",
            "# HELP banz_dp4_router_prefix_misses_total Prefix-keyed requests routed least-busy.",
            "# TYPE banz_dp4_router_prefix_misses_total counter",
            f"banz_dp4_router_prefix_misses_total {self.prefix_misses_total}",
            "# HELP banz_dp4_router_auth_rejections_total Unauthorized (401) requests rejected by API key auth.",
            "# TYPE banz_dp4_router_auth_rejections_total counter",
            f"banz_dp4_router_auth_rejections_total {self.auth_rejections_total}",
            "# HELP banz_dp4_router_prefix_cache_entries Active full-prefix LRU entries.",
            "# TYPE banz_dp4_router_prefix_cache_entries gauge",
            f"banz_dp4_router_prefix_cache_entries {len(self.prefix_lru)}",
            "# HELP banz_dp4_router_system_prefix_cache_entries Active system+tools prefix LRU entries.",
            "# TYPE banz_dp4_router_system_prefix_cache_entries gauge",
            f"banz_dp4_router_system_prefix_cache_entries {len(self.system_prefix_lru)}",
            "# HELP banz_dp4_router_failovers_total Pre-first-byte failovers across backends.",
            "# TYPE banz_dp4_router_failovers_total counter",
            f"banz_dp4_router_failovers_total {self.failovers_total}",
            "# HELP banz_dp4_router_client_aborts_total Mid-stream client disconnects propagated.",
            "# TYPE banz_dp4_router_client_aborts_total counter",
            f"banz_dp4_router_client_aborts_total {self.client_aborts_total}",
        ]
        # Opus #44d P2-13: strictly group all samples per metric family (Prometheus 0.0.4 spec).
        labels = [
            f'index="{b.index}",backend="{_prom_escape(b.url)}"' for b in self.backends
        ]
        families: tuple[tuple[str, str, str, Any], ...] = (
            (
                "banz_dp4_backend_healthy",
                "gauge",
                "Backend health status (1=healthy, 0=down).",
                lambda b: 1 if b.healthy else 0,
            ),
            (
                "banz_dp4_backend_inflight",
                "gauge",
                "Active in-flight requests on backend.",
                lambda b: b.inflight,
            ),
            (
                "banz_dp4_backend_requests_total",
                "counter",
                "Total requests assigned to backend.",
                lambda b: b.requests_total,
            ),
            (
                "banz_dp4_backend_errors_total",
                "counter",
                "Upstream connection/protocol errors on backend.",
                lambda b: b.errors_total,
            ),
            (
                "banz_dp4_backend_prefix_hits_total",
                "counter",
                "Sticky prefix hits served by backend.",
                lambda b: b.prefix_hits_total,
            ),
            (
                "banz_dp4_backend_bytes_streamed_total",
                "counter",
                "Upstream response body bytes forwarded.",
                lambda b: b.bytes_streamed_total,
            ),
        )
        for mname, mtype, mhelp, getter in families:
            lines.append(f"# HELP {mname} {mhelp}")
            lines.append(f"# TYPE {mname} {mtype}")
            for b, lbl in zip(self.backends, labels):
                lines.append(f"{mname}{{{lbl}}} {getter(b)}")
        return "\n".join(lines) + "\n"


async def _http_probe_once(
    host: str,
    port: int,
    path: str,
    timeout_s: float,
) -> tuple[int, str]:
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port),
            timeout=timeout_s,
        )
        req = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Connection: close\r\n"
            f"User-Agent: banz-dp4-router/1.0\r\n\r\n"
        ).encode("latin-1")
        writer.write(req)
        await asyncio.wait_for(writer.drain(), timeout=timeout_s)
        status_line = await asyncio.wait_for(reader.readline(), timeout=timeout_s)
        if not status_line:
            return 0, "empty response"
        parts = status_line.decode("latin-1", errors="replace").strip().split(" ", 2)
        if len(parts) < 2 or not _is_ascii_digits(parts[1]):
            return 0, f"malformed status line: {status_line[:64]!r}"
        return int(parts[1]), ""
    except (asyncio.TimeoutError, OSError, ConnectionError, ValueError) as exc:
        return 0, str(exc) or exc.__class__.__name__
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.25)


async def probe_backend(
    state: BackendState,
    health_path: str,
    timeout_s: float,
    *,
    unhealthy_threshold: int = DEFAULT_UNHEALTHY_THRESHOLD,
    recovery_threshold: int = DEFAULT_RECOVERY_THRESHOLD,
    initial: bool = False,
) -> bool:
    """Probe one backend with hysteresis (Audit P1-3: 3 failures down, 2 successes recover)."""
    t0 = time.monotonic()
    primary_path = f"{state.base_path}{health_path}"
    code, err = await _http_probe_once(state.host, state.port, primary_path, timeout_s)
    if code == 404 and health_path == "/ready":
        code, err = await _http_probe_once(
            state.host, state.port, f"{state.base_path}/health", timeout_s
        )
    elapsed_ms = (time.monotonic() - t0) * 1000.0
    ok = 200 <= code < 300
    state.last_probe_status = code
    state.last_probe_ms = elapsed_ms
    down_thresh = max(1, int(unhealthy_threshold))
    up_thresh = max(1, int(recovery_threshold))
    if ok:
        state.consecutive_failures = 0
        state.consecutive_successes += 1
        state.last_error = ""
        if initial or state.healthy or state.consecutive_successes >= up_thresh:
            state.healthy = True
    else:
        state.consecutive_successes = 0
        state.consecutive_failures += 1
        state.last_error = err or f"HTTP {code}"
        if initial:
            state.healthy = False
        elif state.healthy and state.consecutive_failures >= down_thresh:
            state.healthy = False
    return ok


async def _read_headers_block(
    reader: asyncio.StreamReader,
    timeout_s: float,
    *,
    strict_names: bool = True,
) -> tuple[bytes, list[tuple[str, str]]] | tuple[int, str]:
    """Read HTTP/1.x start line + headers bounded by total `timeout_s`, size, and line count.

    Guards `ValueError` from oversized lines (P2-8), enforces one total header deadline (P2-12),
    and rejects whitespace before `:` in header names when `strict_names=True` (P2-15 / RFC 9112).
    """
    deadline = time.monotonic() + max(0.05, timeout_s)

    def _rem() -> float:
        r = deadline - time.monotonic()
        if r <= 0.0:
            raise asyncio.TimeoutError()
        return r

    try:
        start_line = await asyncio.wait_for(reader.readline(), timeout=_rem())
    except ValueError:
        return 431, "start line exceeds stream buffer limit"
    if not start_line:
        return 0, "eof"
    total = len(start_line)
    if total > MAX_HEADER_BYTES or not start_line.endswith(b"\n"):
        return 431, "start line exceeds header limit"
    headers: list[tuple[str, str]] = []
    for _ in range(MAX_HEADER_LINES):
        try:
            line = await asyncio.wait_for(reader.readline(), timeout=_rem())
        except ValueError:
            return 431, "header line exceeds stream buffer limit"
        if not line:
            return 400, "unexpected EOF while reading headers"
        total += len(line)
        if total > MAX_HEADER_BYTES:
            return 431, "headers exceed 64 KiB limit"
        if line in (b"\r\n", b"\n"):
            return start_line, headers
        decoded = line.rstrip(b"\r\n").decode("latin-1")
        if ":" not in decoded:
            return 400, "malformed HTTP header line"
        k, v = decoded.split(":", 1)
        if strict_names:
            if not k or any(ch.isspace() or ord(ch) < 0x21 or ord(ch) > 0x7E for ch in k):
                return 400, "invalid HTTP header name (whitespace or control char before colon)"
            k_clean = k
        else:
            k_clean = k.strip()
            if not k_clean:
                return 400, "empty HTTP header name"
        headers.append((k_clean, v.strip()))
    return 431, "too many HTTP headers"


async def _read_chunked_request_body(
    reader: asyncio.StreamReader,
    max_bytes: int,
    timeout_s: float,
) -> bytes | tuple[int, str]:
    """Read HTTP/1.1 chunked request body under one total deadline (Opus #44d-2 P2-N3)."""
    deadline = time.monotonic() + max(0.05, timeout_s)

    def _rem() -> float:
        r = deadline - time.monotonic()
        if r <= 0.0:
            raise asyncio.TimeoutError()
        return r

    buf = bytearray()
    try:
        while True:
            try:
                size_line = await asyncio.wait_for(reader.readline(), timeout=_rem())
            except ValueError:
                return 400, "chunk size line exceeds stream limit"
            if not size_line or not size_line.endswith(b"\n"):
                return 400, "truncated chunk size line"
            size_tok = size_line.split(b";", 1)[0].strip()
            if not size_tok or not all(b in b"0123456789abcdefABCDEF" for b in size_tok):
                return 400, "invalid chunk size"
            try:
                chunk_len = int(size_tok, 16)
            except ValueError:
                return 400, "invalid chunk size"
            if chunk_len < 0:
                return 400, "negative chunk size"
            if chunk_len == 0:
                # Consume optional trailer headers through terminating empty line (NIT 6).
                for _ in range(MAX_HEADER_LINES):
                    try:
                        tline = await asyncio.wait_for(reader.readline(), timeout=_rem())
                    except ValueError:
                        return 400, "trailer line exceeds stream limit"
                    if tline in (b"", b"\r\n", b"\n"):
                        return bytes(buf)
                return 400, "too many chunk trailer headers"
            if len(buf) + chunk_len > max_bytes:
                return 413, f"request body exceeds {max_bytes} byte limit"
            try:
                data = await asyncio.wait_for(reader.readexactly(chunk_len), timeout=_rem())
                crlf = await asyncio.wait_for(reader.readexactly(2), timeout=_rem())
            except asyncio.IncompleteReadError:
                return 400, "truncated chunk payload"
            if crlf != b"\r\n":
                return 400, "missing CRLF after chunk payload"
            buf.extend(data)
    except asyncio.TimeoutError:
        return 408, "request body timed out"


async def _await_or_client_abort(
    coro: Any,
    client_watch: asyncio.Task[bytes],
    timeout_s: float,
) -> tuple[bool, Any]:
    """Run `coro` bounded by `timeout_s`, returning `(True, None)` immediately on client EOF."""
    op_task: asyncio.Task[Any] = asyncio.create_task(coro)
    try:
        done, _pending = await asyncio.wait(
            {op_task, client_watch},
            timeout=timeout_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        if not done:
            op_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await op_task
            raise asyncio.TimeoutError()
        if client_watch in done and op_task not in done:
            op_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await op_task
            return True, None
        return False, op_task.result()
    except BaseException:
        if not op_task.done():
            op_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await op_task
        raise


def _bind_abort_callback(
    client_watch: asyncio.Task[bytes],
    up_writer: asyncio.StreamWriter,
) -> Any:
    """Close `up_writer` immediately when `client_watch` observes EOF (Audit P2-5: zero per-chunk Tasks)."""

    def _on_client_done(_t: asyncio.Task[bytes]) -> None:
        if not up_writer.is_closing():
            with contextlib.suppress(Exception):
                up_writer.close()

    if client_watch.done():
        _on_client_done(client_watch)
    else:
        client_watch.add_done_callback(_on_client_done)
    return _on_client_done


class BanzDp4Router:
    """Asyncio HTTP/1.1 streaming server implementing prefix-aware least-busy DP4 routing."""

    def __init__(self, cfg: RouterConfig) -> None:
        self.cfg = cfg
        self.state = Dp4RouterState(cfg)
        self._server: asyncio.AbstractServer | None = None
        self._probe_task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()
        self._active_connections: int = 0
        self.bound_port: int = cfg.port

    async def probe_all_once(self, *, initial: bool = False) -> int:
        results = await asyncio.gather(
            *(
                probe_backend(
                    b,
                    self.cfg.health_path,
                    self.cfg.health_timeout_s,
                    unhealthy_threshold=self.cfg.unhealthy_threshold,
                    recovery_threshold=self.cfg.recovery_threshold,
                    initial=initial,
                )
                for b in self.state.backends
            ),
            return_exceptions=True,
        )
        return sum(1 for r in results if r is True)

    async def _probe_loop(self) -> None:
        while not self._stop_event.is_set():
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=max(0.1, self.cfg.health_interval_s),
                )
            if self._stop_event.is_set():
                break
            await self.probe_all_once()

    async def start(self, *, run_initial_probe: bool = True) -> None:
        self._stop_event.clear()
        if run_initial_probe:
            await self.probe_all_once(initial=True)
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.cfg.host,
            port=self.cfg.port,
            reuse_address=True,
            limit=max(MAX_HEADER_BYTES, 1024 * 1024),
        )
        if self._server.sockets:
            sockname = self._server.sockets[0].getsockname()
            if isinstance(sockname, tuple) and len(sockname) >= 2:
                self.bound_port = int(sockname[1])
        self._probe_task = asyncio.create_task(self._probe_loop())

    async def stop(self) -> None:
        self._stop_event.set()
        if self._probe_task is not None:
            self._probe_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._probe_task
            self._probe_task = None
        if self._server is not None:
            self._server.close()
            # Opus #44d P2-14: bound wait_closed() on Python 3.12+ so SIGTERM never hangs.
            with contextlib.suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(
                    self._server.wait_closed(),
                    timeout=max(0.25, self.cfg.shutdown_grace_s),
                )
            self._server = None

    async def _handle_client(
        self,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        if self._active_connections >= max(1, self.cfg.max_connections):
            try:
                await _write_simple_response(
                    client_writer,
                    503,
                    _error_payload("/", 503, "router connection limit reached"),
                    drain_timeout_s=2.0,
                )
            finally:
                client_writer.close()
                try:
                    await asyncio.wait_for(client_writer.wait_closed(), timeout=0.25)
                except Exception:
                    transport = getattr(client_writer, "transport", None)
                    if transport is not None:
                        with contextlib.suppress(Exception):
                            transport.abort()
            return

        self._active_connections += 1
        try:
            parsed = await _read_headers_block(
                client_reader, timeout_s=self.cfg.header_timeout_s, strict_names=True
            )
            if isinstance(parsed[0], int):
                code, msg = parsed
                if code != 0:
                    await _write_simple_response(
                        client_writer, code, _error_payload("/", code, msg)
                    )
                return

            start_line_b, req_headers = parsed
            start_str = start_line_b.rstrip(b"\r\n").decode("latin-1")
            parts = start_str.split(" ")
            if len(parts) != 3 or parts[2] not in ("HTTP/1.0", "HTTP/1.1"):
                await _write_simple_response(
                    client_writer, 400, _error_payload("/", 400, "malformed HTTP request line")
                )
                return
            method, target, version = parts
            if method not in ALLOWED_HTTP_METHODS:
                err_code = 405 if (method and method.isascii() and method.isalpha()) else 400
                await _write_simple_response(
                    client_writer,
                    err_code,
                    _error_payload("/", err_code, f"invalid or unsupported HTTP method {method!r}"),
                )
                return
            if not _is_valid_request_target(target):
                await _write_simple_response(
                    client_writer,
                    400,
                    _error_payload("/", 400, "valid origin-form request target required"),
                )
                return
            path_only = target.split("?", 1)[0]

            # Parse Content-Length / Transfer-Encoding / Expect (reject dual-header smuggling).
            content_lengths: list[str] = []
            transfer_codings: list[str] = []
            connection_tokens: set[str] = set()
            wants_100_continue = False
            for k, v in req_headers:
                kl = k.lower()
                if kl == "content-length":
                    content_lengths.append(v)
                elif kl == "transfer-encoding":
                    for tok in v.split(","):
                        t = tok.strip().lower()
                        if t:
                            transfer_codings.append(t)
                elif kl == "connection":
                    for tok in v.split(","):
                        t = tok.strip().lower()
                        if t:
                            connection_tokens.add(t)
                elif kl == "expect" and v.strip().lower() == "100-continue":
                    wants_100_continue = True

            if content_lengths and transfer_codings:
                await _write_simple_response(
                    client_writer,
                    400,
                    _error_payload(
                        path_only,
                        400,
                        "conflicting Content-Length and Transfer-Encoding headers",
                    ),
                )
                return

            # Opus Deep Audit #1 P0-2: enforce constant-time API key auth BEFORE route probing,
            # `100 Continue`, or request-body buffering. Liveness probes `/health` and `/ready`
            # remain open unless `--auth-protect-health` is enabled.
            if self.cfg.api_key and (
                self.cfg.auth_protect_health or path_only not in ("/health", "/ready")
            ):
                if not is_request_authorized(req_headers, self.cfg.api_key):
                    self.state.auth_rejections_total += 1
                    await _write_simple_response(
                        client_writer,
                        401,
                        _error_payload(
                            path_only,
                            401,
                            "missing or invalid API key (use Authorization: Bearer <key> or x-api-key)",
                        ),
                        extra_headers={"WWW-Authenticate": "Bearer"},
                        drain_timeout_s=2.0,
                    )
                    return

            # Enforce route allowlist BEFORE sending 100-continue or buffering request body (P2-12).
            if path_only not in ("/health", "/ready", "/metrics"):
                route_err = _classify_proxy_path(path_only)
                if route_err == 403:
                    await _write_simple_response(
                        client_writer,
                        403,
                        _error_payload(
                            path_only,
                            403,
                            "admin /v1/engine/* endpoints are disabled on unified DP4 router",
                        ),
                    )
                    return
                if route_err == 404:
                    await _write_simple_response(
                        client_writer,
                        404,
                        _error_payload(path_only, 404, f"unknown endpoint {path_only!r}"),
                    )
                    return

            body = b""
            if transfer_codings:
                # Opus #44d P2-15: `chunked` must be the exact final coding (and appear only once).
                if transfer_codings[-1] != "chunked" or transfer_codings.count("chunked") != 1:
                    await _write_simple_response(
                        client_writer,
                        400,
                        _error_payload(
                            path_only,
                            400,
                            "Transfer-Encoding must end with a single 'chunked' coding",
                        ),
                    )
                    return
                if wants_100_continue and version == "HTTP/1.1":
                    client_writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                    if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                        return
                res = await _read_chunked_request_body(
                    client_reader, self.cfg.max_body_bytes, timeout_s=self.cfg.body_timeout_s
                )
                if isinstance(res, tuple):
                    code, msg = res
                    await _write_simple_response(
                        client_writer,
                        code,
                        _error_payload(path_only, code, msg),
                        drain_timeout_s=2.0,
                    )
                    return
                body = res
            elif content_lengths:
                if len(set(content_lengths)) > 1 or not _is_ascii_digits(content_lengths[0]):
                    await _write_simple_response(
                        client_writer,
                        400,
                        _error_payload(path_only, 400, "invalid Content-Length header"),
                    )
                    return
                clen = int(content_lengths[0])
                if clen > self.cfg.max_body_bytes:
                    await _write_simple_response(
                        client_writer,
                        413,
                        _error_payload(
                            path_only,
                            413,
                            f"request body exceeds {self.cfg.max_body_bytes} byte limit",
                        ),
                    )
                    return
                if clen > 0:
                    if wants_100_continue and version == "HTTP/1.1":
                        client_writer.write(b"HTTP/1.1 100 Continue\r\n\r\n")
                        if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                            return
                    try:
                        body = await asyncio.wait_for(
                            client_reader.readexactly(clen),
                            timeout=max(0.05, self.cfg.body_timeout_s),
                        )
                    except asyncio.TimeoutError:
                        await _write_simple_response(
                            client_writer,
                            408,
                            _error_payload(path_only, 408, "request body timed out"),
                            drain_timeout_s=2.0,
                        )
                        return
                    except asyncio.IncompleteReadError:
                        await _write_simple_response(
                            client_writer,
                            400,
                            _error_payload(path_only, 400, "truncated request body"),
                        )
                        return

            # Local router health / ready / metrics endpoints.
            if path_only in ("/health", "/ready"):
                if method not in ("GET", "HEAD"):
                    await _write_simple_response(
                        client_writer, 405, _error_payload(path_only, 405, "method not allowed")
                    )
                    return
                payload = self.state.status_payload()
                code = 200 if payload["healthy_backends"] > 0 else 503
                raw = b"" if method == "HEAD" else json.dumps(payload).encode("utf-8")
                await _write_simple_response(client_writer, code, raw)
                return

            if path_only == "/metrics":
                if method not in ("GET", "HEAD"):
                    await _write_simple_response(
                        client_writer, 405, _error_payload(path_only, 405, "method not allowed")
                    )
                    return
                raw = (
                    b""
                    if method == "HEAD"
                    else self.state.render_prometheus_metrics().encode("utf-8")
                )
                await _write_simple_response(
                    client_writer,
                    200,
                    raw,
                    content_type="text/plain; version=0.0.4; charset=utf-8",
                )
                return

            await self._proxy_request(
                method=method,
                target=target,
                path_only=path_only,
                req_headers=req_headers,
                connection_tokens=connection_tokens,
                body=body,
                client_reader=client_reader,
                client_writer=client_writer,
            )
        except (asyncio.TimeoutError, ConnectionError, OSError):
            pass
        finally:
            self._active_connections = max(0, self._active_connections - 1)
            client_writer.close()
            try:
                await asyncio.wait_for(client_writer.wait_closed(), timeout=0.25)
            except Exception:
                # Opus #44d-2 NIT 6: abort any lingering buffered transport on close timeout.
                transport = getattr(client_writer, "transport", None)
                if transport is not None:
                    with contextlib.suppress(Exception):
                        transport.abort()

    async def _proxy_request(
        self,
        *,
        method: str,
        target: str,
        path_only: str,
        req_headers: list[tuple[str, str]],
        connection_tokens: set[str],
        body: bytes,
        client_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
    ) -> None:
        self.state.requests_total += 1
        prefix_key: str | None = None
        system_key: str | None = None
        norm_path = path_only.rstrip("/") or "/"
        # Audit P2-4: only hash/record prefix affinity on generation paths (never /v1/messages/count_tokens).
        if method == "POST" and body and norm_path in PREFIX_ROUTED_PATHS:
            if len(body) > ASYNC_HASH_OFFLOAD_BYTES:
                prefix_key, system_key = await asyncio.to_thread(
                    extract_prefix_hashes,
                    body,
                    self.cfg.prefix_bytes,
                    max_system_bytes=self.cfg.prefix_system_bytes,
                    max_tools_bytes=self.cfg.prefix_tools_bytes,
                    tail_bytes=self.cfg.prefix_tail_bytes,
                )
            else:
                prefix_key, system_key = extract_prefix_hashes(
                    body,
                    self.cfg.prefix_bytes,
                    max_system_bytes=self.cfg.prefix_system_bytes,
                    max_tools_bytes=self.cfg.prefix_tools_bytes,
                    tail_bytes=self.cfg.prefix_tail_bytes,
                )
        peer = client_writer.get_extra_info("peername")
        peer_ip = str(peer[0]) if isinstance(peer, tuple) and peer else ""

        # Opus #44d P2-10: always strip `expect` so upstream never stalls on `100-continue`.
        skip_req_hdrs = (
            HOP_BY_HOP_HEADERS | connection_tokens | {"host", "content-length", "expect"}
        )
        fwd_headers: list[tuple[str, str]] = [
            (_sanitize_header_token(k), _sanitize_header_token(v))
            for k, v in req_headers
            if k.lower() not in skip_req_hdrs
        ]
        if peer_ip:
            fwd_headers.append(("X-Forwarded-For", _sanitize_header_token(peer_ip)))

        tried: set[int] = set()
        max_attempts = max(1, min(len(self.state.backends), 1 + max(0, self.cfg.max_retries)))
        last_err = "no healthy DP4 backends available"
        last_status = 503

        # Watch the client TCP socket concurrently so disconnects cancel upstream immediately.
        async def _watch_client_eof() -> bytes:
            try:
                while True:
                    chunk = await client_reader.read(1)
                    if not chunk:
                        return b""
            except (ConnectionError, OSError):
                return b""

        client_watch: asyncio.Task[bytes] = asyncio.create_task(_watch_client_eof())
        try:
            for attempt in range(max_attempts):
                acquired = self.state.acquire_backend(
                    prefix_key,
                    system_key=system_key,
                    exclude=tried,
                    body_bytes=len(body),
                )
                if acquired is None:
                    break
                backend, is_prefix_hit = acquired
                was_q4_spill = self.state.last_acquire_q4_spill
                hit_kind = self.state.last_acquire_hit_kind
                tried.add(backend.index)
                up_writer: asyncio.StreamWriter | None = None
                abort_cb: Any = None
                sent_headers_to_client = False
                try:
                    aborted, conn = await _await_or_client_abort(
                        asyncio.open_connection(
                            backend.host,
                            backend.port,
                            limit=max(MAX_HEADER_BYTES, 1024 * 1024),
                        ),
                        client_watch,
                        self.cfg.connect_timeout_s,
                    )
                    if aborted:
                        self.state.client_aborts_total += 1
                        return
                    up_reader, up_writer = conn
                    abort_cb = _bind_abort_callback(client_watch, up_writer)

                    up_target = f"{backend.base_path}{target}"
                    req_lines = [
                        f"{method} {up_target} HTTP/1.1",
                        f"Host: {backend.host}:{backend.port}",
                        "Connection: close",
                    ]
                    if body or method in ("POST", "PUT", "PATCH"):
                        req_lines.append(f"Content-Length: {len(body)}")
                    for hk, hv in fwd_headers:
                        req_lines.append(f"{hk}: {hv}")
                    up_writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("latin-1"))
                    if body:
                        up_writer.write(body)
                    aborted, _ = await _await_or_client_abort(
                        up_writer.drain(),
                        client_watch,
                        self.cfg.connect_timeout_s,
                    )
                    if aborted:
                        self.state.client_aborts_total += 1
                        return

                    # Opus #44d P2-10: skip interim 1xx responses (e.g. 100 Continue, 102, 103).
                    # Audit P2-6: bound response header wait with dedicated first_byte_timeout_s.
                    first_byte_to = self.cfg.effective_first_byte_timeout_s()
                    status_line = ""
                    resp_headers: list[tuple[str, str]] = []
                    up_status = 502
                    for _interim in range(MAX_INTERIM_1XX_RESPONSES + 1):
                        if client_watch.done():
                            self.state.client_aborts_total += 1
                            return
                        resp_head = await _read_headers_block(
                            up_reader, first_byte_to, strict_names=False
                        )
                        if client_watch.done():
                            self.state.client_aborts_total += 1
                            return
                        if isinstance(resp_head[0], int):
                            raise ConnectionError(f"upstream header error: {resp_head[1]}")
                        status_line_b, resp_headers = resp_head
                        status_line = status_line_b.rstrip(b"\r\n").decode("latin-1")
                        sp = status_line.split(" ", 2)
                        if len(sp) < 2 or not _is_ascii_digits(sp[1]):
                            raise ConnectionError(f"malformed upstream status line: {status_line[:64]!r}")
                        up_status = int(sp[1])
                        if 100 <= up_status < 200 and up_status != 101:
                            continue
                        break
                    else:
                        raise ConnectionError("too many interim 1xx upstream responses")

                    # Opus #44d P2-16: pre-first-byte retry on backend 503 when another healthy card exists.
                    if (
                        up_status == 503
                        and attempt + 1 < max_attempts
                        and self.state.has_eligible_backend(exclude=tried)
                    ):
                        self.state.failovers_total += 1
                        last_err = f"upstream 503 Service Unavailable on {backend.url}"
                        last_status = 503
                        continue

                    if 200 <= up_status < 300:
                        if prefix_key is not None:
                            # Opus audit P2-1: do not overwrite live warm-card affinity after a Q4 spill!
                            self.state.record_prefix(
                                prefix_key,
                                backend.index,
                                preserve_existing_healthy=was_q4_spill,
                            )
                        if system_key is not None:
                            # Wave-7: track every card warmed with this system+tools prefix for subagent fan-out.
                            self.state.record_system_prefix(system_key, backend.index)

                    # Detect framing (chunked vs Content-Length vs EOF) and SSE mode.
                    is_chunked = False
                    resp_content_length: int | None = None
                    is_sse = False
                    has_cache_ctrl = False
                    resp_conn_tokens: set[str] = set()
                    for rk, rv in resp_headers:
                        rkl = rk.lower()
                        rvl = rv.lower()
                        if rkl == "transfer-encoding" and "chunked" in rvl:
                            is_chunked = True
                        elif rkl == "content-length" and _is_ascii_digits(rv):
                            resp_content_length = int(rv)
                        elif rkl == "content-type" and "text/event-stream" in rvl:
                            is_sse = True
                        elif rkl == "cache-control":
                            has_cache_ctrl = True
                        elif rkl == "connection":
                            for tok in rvl.split(","):
                                t = tok.strip()
                                if t:
                                    resp_conn_tokens.add(t)

                    skip_resp = (HOP_BY_HOP_HEADERS - {"transfer-encoding"}) | resp_conn_tokens
                    if is_chunked:
                        # Opus #44d P2-15 (RFC 9112 sec 6.3): never forward both TE and Content-Length.
                        skip_resp = skip_resp | {"content-length"}
                        resp_content_length = None
                    out_lines = [status_line]
                    for rk, rv in resp_headers:
                        rkl = rk.lower()
                        if rkl in skip_resp:
                            continue
                        if rkl == "transfer-encoding" and not is_chunked:
                            continue
                        out_lines.append(
                            f"{_sanitize_header_token(rk)}: {_sanitize_header_token(rv)}"
                        )
                    out_lines.append("Connection: close")
                    out_lines.append(f"X-Banz-Backend: {_sanitize_header_token(backend.url)}")
                    out_lines.append(f"X-Banz-Prefix-Hit: {'1' if is_prefix_hit else '0'}")
                    out_lines.append(f"X-Banz-Prefix-Hit-Kind: {hit_kind}")
                    if is_sse:
                        out_lines.append("X-Accel-Buffering: no")
                        if not has_cache_ctrl:
                            out_lines.append("Cache-Control: no-cache")

                    # Opus #44d P2-9 & P2-11: isolate client write/drain failures from upstream
                    # errors so a disconnected/stalled client NEVER marks a healthy backend down!
                    sent_headers_to_client = True
                    try:
                        client_writer.write(
                            ("\r\n".join(out_lines) + "\r\n\r\n").encode("latin-1")
                        )
                    except (ConnectionError, OSError):
                        self.state.client_aborts_total += 1
                        return
                    if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                        self.state.client_aborts_total += 1
                        return

                    if method == "HEAD" or up_status in (204, 304):
                        return

                    if is_chunked:
                        aborted = await self._stream_chunked_body(
                            up_reader, client_writer, client_watch, backend
                        )
                    elif resp_content_length is not None:
                        aborted = await self._stream_fixed_body(
                            up_reader, client_writer, client_watch, backend, resp_content_length
                        )
                    else:
                        aborted = await self._stream_eof_body(
                            up_reader, client_writer, client_watch, backend
                        )
                    if aborted:
                        self.state.client_aborts_total += 1
                    return
                except asyncio.TimeoutError:
                    backend.errors_total += 1
                    last_err = f"upstream timeout on {backend.url}"
                    last_status = 504
                    if sent_headers_to_client:
                        return
                    # Audit P2-6: do NOT retry after an upstream timeout (avoids 2x 600s client stall).
                    break
                except (ConnectionError, OSError) as exc:
                    if client_watch.done():
                        self.state.client_aborts_total += 1
                        return
                    if sent_headers_to_client:
                        backend.errors_total += 1
                        return
                    err_msg = str(exc) or exc.__class__.__name__
                    backend.errors_total += 1
                    backend.last_error = err_msg
                    # Audit P1-3: do not drop a card on a single pre-header EOF; apply failure hysteresis.
                    if err_msg.strip().lower() != "upstream header error: eof":
                        backend.consecutive_successes = 0
                        backend.consecutive_failures += 1
                        if backend.consecutive_failures >= max(1, int(self.cfg.unhealthy_threshold)):
                            backend.healthy = False
                    last_err = f"upstream connection failed on {backend.url}: {backend.last_error}"
                    last_status = 502
                    if attempt + 1 < max_attempts and self.state.has_eligible_backend(exclude=tried):
                        self.state.failovers_total += 1
                finally:
                    if abort_cb is not None:
                        with contextlib.suppress(Exception):
                            client_watch.remove_done_callback(abort_cb)
                    if up_writer is not None:
                        up_writer.close()
                        with contextlib.suppress(Exception):
                            await asyncio.wait_for(up_writer.wait_closed(), timeout=0.25)
                    self.state.release_backend(backend)

            await _write_simple_response(
                client_writer,
                last_status,
                _error_payload(path_only, last_status, last_err),
            )
        finally:
            if not client_watch.done():
                client_watch.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await client_watch

    async def _stream_chunked_body(
        self,
        up_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        client_watch: asyncio.Task[bytes],
        backend: BackendState,
    ) -> bool:
        """Forward HTTP/1.1 chunked framing immediately on arrival (Audit P2-5: zero per-chunk Tasks)."""
        read_to = self.cfg.read_timeout_s
        while True:
            if client_watch.done():
                return True
            try:
                size_line = await asyncio.wait_for(up_reader.readline(), timeout=read_to)
            except ValueError as exc:
                raise ConnectionError("upstream chunk size line exceeds limit") from exc
            except (ConnectionError, OSError):
                if client_watch.done():
                    return True
                raise
            if client_watch.done():
                return True
            if not size_line:
                return False
            size_tok = size_line.split(b";", 1)[0].strip()
            if not size_tok or not all(b in b"0123456789abcdefABCDEF" for b in size_tok):
                raise ConnectionError(f"malformed upstream chunk size: {size_tok[:32]!r}")
            try:
                chunk_len = int(size_tok, 16)
            except ValueError as exc:
                raise ConnectionError("malformed upstream chunk size") from exc
            if chunk_len < 0:
                raise ConnectionError("negative upstream chunk size")
            client_writer.write(size_line)
            if chunk_len == 0:
                while True:
                    if client_watch.done():
                        return True
                    try:
                        tline = await asyncio.wait_for(up_reader.readline(), timeout=read_to)
                    except ValueError as exc:
                        raise ConnectionError("upstream chunk trailer exceeds limit") from exc
                    except (ConnectionError, OSError):
                        if client_watch.done():
                            return True
                        raise
                    if client_watch.done():
                        return True
                    if not tline:
                        break
                    client_writer.write(tline)
                    if tline in (b"\r\n", b"\n"):
                        break
                return not await _drain_client(client_writer, self.cfg.client_drain_timeout_s)

            remaining = chunk_len + 2  # payload bytes + trailing CRLF
            while remaining > 0:
                if client_watch.done():
                    return True
                try:
                    data = await asyncio.wait_for(
                        up_reader.read(min(remaining, STREAM_READ_BYTES)),
                        timeout=read_to,
                    )
                except (ConnectionError, OSError):
                    if client_watch.done():
                        return True
                    raise
                if client_watch.done():
                    return True
                if not data:
                    await _drain_client(client_writer, self.cfg.client_drain_timeout_s)
                    return False
                remaining -= len(data)
                backend.bytes_streamed_total += len(data)
                client_writer.write(data)
                if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                    return True

    async def _stream_fixed_body(
        self,
        up_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        client_watch: asyncio.Task[bytes],
        backend: BackendState,
        remaining: int,
    ) -> bool:
        read_to = self.cfg.read_timeout_s
        while remaining > 0:
            if client_watch.done():
                return True
            try:
                data = await asyncio.wait_for(
                    up_reader.read(min(remaining, STREAM_READ_BYTES)),
                    timeout=read_to,
                )
            except (ConnectionError, OSError):
                if client_watch.done():
                    return True
                raise
            if client_watch.done():
                return True
            if not data:
                break
            remaining -= len(data)
            backend.bytes_streamed_total += len(data)
            client_writer.write(data)
            if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                return True
        return False

    async def _stream_eof_body(
        self,
        up_reader: asyncio.StreamReader,
        client_writer: asyncio.StreamWriter,
        client_watch: asyncio.Task[bytes],
        backend: BackendState,
    ) -> bool:
        read_to = self.cfg.read_timeout_s
        while True:
            if client_watch.done():
                return True
            try:
                data = await asyncio.wait_for(up_reader.read(STREAM_READ_BYTES), timeout=read_to)
            except (ConnectionError, OSError):
                if client_watch.done():
                    return True
                raise
            if client_watch.done():
                return True
            if not data:
                break
            backend.bytes_streamed_total += len(data)
            client_writer.write(data)
            if not await _drain_client(client_writer, self.cfg.client_drain_timeout_s):
                return True
        return False


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=18274, help="Bind port (default: 18274)")
    ap.add_argument(
        "--backends",
        default=",".join(DEFAULT_BACKENDS),
        help="Comma-separated backend http://host:port URLs (default: 18284..18287)",
    )
    ap.add_argument("--health-path", default="/ready", help="Backend readiness path (default: /ready)")
    ap.add_argument("--health-interval", type=float, default=2.0, help="Probe interval in seconds")
    ap.add_argument("--health-timeout", type=float, default=1.5, help="Per-probe timeout in seconds")
    ap.add_argument(
        "--header-timeout",
        type=float,
        default=15.0,
        help="Total client request-header read deadline in seconds (default: 15)",
    )
    ap.add_argument(
        "--body-timeout",
        type=float,
        default=60.0,
        help="Total client request-body read deadline in seconds (default: 60)",
    )
    ap.add_argument("--connect-timeout", type=float, default=5.0, help="Upstream TCP connect timeout")
    ap.add_argument("--read-timeout", type=float, default=600.0, help="Upstream stream read timeout")
    ap.add_argument(
        "--first-byte-timeout",
        type=float,
        default=None,
        help="Upstream response-header / first-byte timeout in seconds (default: --read-timeout; no retry after timeout)",
    )
    ap.add_argument(
        "--unhealthy-threshold",
        type=int,
        default=DEFAULT_UNHEALTHY_THRESHOLD,
        help=f"Consecutive failed probes/connect errors before marking a card unhealthy (default: {DEFAULT_UNHEALTHY_THRESHOLD})",
    )
    ap.add_argument(
        "--recovery-threshold",
        type=int,
        default=DEFAULT_RECOVERY_THRESHOLD,
        help=f"Consecutive healthy probes required to recover an unhealthy card (default: {DEFAULT_RECOVERY_THRESHOLD})",
    )
    ap.add_argument(
        "--client-drain-timeout",
        type=float,
        default=30.0,
        help="Per-flush client write/drain timeout in seconds (default: 30)",
    )
    ap.add_argument(
        "--max-connections",
        type=int,
        default=256,
        help="Maximum simultaneous client TCP connections, >= 1 (default: 256)",
    )
    ap.add_argument(
        "--max-body-bytes",
        type=int,
        default=DEFAULT_MAX_BODY_BYTES,
        help="Max request body bytes (default: 16 MiB)",
    )
    ap.add_argument(
        "--prefix-bytes",
        type=int,
        default=DEFAULT_PREFIX_USER_BYTES,
        help=(
            "Independent max UTF-8 head bytes hashed across all blocks of the initial user turn "
            "(plus 4096 B rolling tail hash beyond cap; 0 disables all prefix hashing; "
            "default: 1048576 / 1 MiB)"
        ),
    )
    ap.add_argument(
        "--prefix-system-bytes",
        type=int,
        default=DEFAULT_PREFIX_SYSTEM_BYTES,
        help="Independent max UTF-8 head bytes hashed for system prompt(s) (default: 65536)",
    )
    ap.add_argument(
        "--prefix-tools-bytes",
        type=int,
        default=DEFAULT_PREFIX_TOOLS_BYTES,
        help="Independent max UTF-8 head bytes hashed for tool names (default: 16384)",
    )
    ap.add_argument(
        "--prefix-max-entries",
        type=int,
        default=4096,
        help="Bounded LRU capacity for prefix->backend map (default: 4096)",
    )
    ap.add_argument(
        "--prefix-ttl-secs",
        type=float,
        default=1800.0,
        help="Prefix affinity TTL in seconds (default: 1800)",
    )
    ap.add_argument(
        "--sticky-slack",
        type=int,
        default=1,
        help=(
            "Stick to warm backend while inflight <= min_inflight + sticky_slack when the warm "
            "backend is idle, all healthy backends are busy (min_inflight > 0), or "
            "--sticky-allow-colocate-over-idle is set (default: 1)"
        ),
    )
    ap.add_argument(
        "--sticky-allow-colocate-over-idle",
        action="store_true",
        default=False,
        help=(
            "Allow prefix stickiness to co-locate onto a busy warm backend even when another "
            "healthy backend is idle (default: disabled for small prompts < --spill-max-body-bytes)"
        ),
    )
    ap.add_argument(
        "--spill-max-body-bytes",
        type=int,
        default=DEFAULT_SPILL_MAX_BODY_BYTES,
        help=(
            "Spill off a busy warm card to an idle card only when request body is strictly smaller "
            f"than this threshold in bytes (0 disables spilling; default: {DEFAULT_SPILL_MAX_BODY_BYTES})"
        ),
    )
    ap.add_argument(
        "--max-retries",
        type=int,
        default=1,
        help="Pre-first-byte failover retries on connect error or upstream 503 (never retried after timeout; default: 1)",
    )
    ap.add_argument(
        "--api-key",
        default=None,
        help=(
            "Optional API key protecting /v1/*, /api/*, and /metrics via Authorization: Bearer "
            "or x-api-key (falls back to BANZ_API_KEY env var when omitted; empty disables auth)"
        ),
    )
    ap.add_argument(
        "--auth-protect-health",
        action="store_true",
        default=False,
        help="Also require --api-key on /health and /ready probes (default: open for liveness probes)",
    )
    return ap


async def _serve_forever(cfg: RouterConfig) -> None:
    router = BanzDp4Router(cfg)
    await router.start(run_initial_probe=True)
    healthy = router.state.healthy_count()
    print(
        f"[banz_dp4_router] listening on http://{cfg.host}:{router.bound_port} "
        f"({healthy}/{len(cfg.backends)} healthy backends: {', '.join(cfg.backends)})",
        flush=True,
    )
    if cfg.api_key:
        probe_note = "all routes including /health and /ready" if cfg.auth_protect_health else "/health and /ready open"
        print(
            f"[banz_dp4_router] API key authentication ENABLED (Bearer / x-api-key; {probe_note})",
            flush=True,
        )
    else:
        warn = format_unauthenticated_bind_warning(cfg.host, router.bound_port)
        if warn:
            print(warn, file=sys.stderr, flush=True)
    stop_evt = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig_name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            with contextlib.suppress(NotImplementedError, RuntimeError):
                loop.add_signal_handler(sig, stop_evt.set)
    try:
        await stop_evt.wait()
    finally:
        await router.stop()
        print("[banz_dp4_router] stopped cleanly", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    backends = tuple(u.strip() for u in args.backends.split(",") if u.strip())
    if not backends:
        print("ERROR: --backends must contain at least one http://host:port URL", file=sys.stderr)
        return 2
    if not (1 <= args.port <= 65535):
        print(f"ERROR: invalid --port {args.port}", file=sys.stderr)
        return 2
    positive_floats = [
        args.health_interval,
        args.health_timeout,
        args.header_timeout,
        args.body_timeout,
        args.connect_timeout,
        args.read_timeout,
        args.client_drain_timeout,
    ]
    if args.first_byte_timeout is not None:
        positive_floats.append(args.first_byte_timeout)
    if (
        args.max_connections < 1
        or args.max_body_bytes <= 0
        or args.sticky_slack < 0
        or args.spill_max_body_bytes < 0
        or args.unhealthy_threshold < 1
        or args.recovery_threshold < 1
        or args.max_retries < 0
        or args.prefix_bytes < 0
        or args.prefix_system_bytes < 0
        or args.prefix_tools_bytes < 0
        or args.prefix_max_entries < 0
        or not math.isfinite(args.prefix_ttl_secs)
        or args.prefix_ttl_secs < 0.0
        or any((not math.isfinite(v) or v <= 0.0) for v in positive_floats)
    ):
        print("ERROR: invalid negative/zero/non-finite router numeric parameter", file=sys.stderr)
        return 2
    api_key = resolve_api_key(args.api_key)
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in api_key):
        print("ERROR: --api-key / BANZ_API_KEY must not contain ASCII control characters", file=sys.stderr)
        return 2
    cfg = RouterConfig(
        host=args.host,
        port=args.port,
        backends=backends,
        health_path=args.health_path,
        health_interval_s=args.health_interval,
        health_timeout_s=args.health_timeout,
        header_timeout_s=args.header_timeout,
        body_timeout_s=args.body_timeout,
        connect_timeout_s=args.connect_timeout,
        read_timeout_s=args.read_timeout,
        first_byte_timeout_s=args.first_byte_timeout,
        client_drain_timeout_s=args.client_drain_timeout,
        max_connections=args.max_connections,
        max_body_bytes=args.max_body_bytes,
        prefix_bytes=args.prefix_bytes,
        prefix_system_bytes=args.prefix_system_bytes,
        prefix_tools_bytes=args.prefix_tools_bytes,
        prefix_max_entries=args.prefix_max_entries,
        prefix_ttl_s=args.prefix_ttl_secs,
        sticky_slack=args.sticky_slack,
        sticky_allow_colocate_over_idle=args.sticky_allow_colocate_over_idle,
        spill_max_body_bytes=args.spill_max_body_bytes,
        unhealthy_threshold=args.unhealthy_threshold,
        recovery_threshold=args.recovery_threshold,
        max_retries=args.max_retries,
        api_key=api_key,
        auth_protect_health=args.auth_protect_health,
    )
    # Fail closed on malformed backend URLs before starting the loop.
    try:
        for i, u in enumerate(cfg.backends):
            parse_backend_url(u, i)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    try:
        asyncio.run(_serve_forever(cfg))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
