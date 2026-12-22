"""v1.10 pieces of the Qwen dp4 router: read-work placement and answer-checked health.

Read work: a request counts its prompt bytes as read work on its card until its first token streams back, so a new
chat goes to the card with the shortest read queue; follow-ups keep their warm card (tier 1 in the router).
Answer check: each round, every card with a free slot answers one fixed temperature 0 prompt; a card whose answer
differs from what the other cards agree on, errors or hangs for `strikes` rounds in a row is taken out of routing
until it answers right again.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from collections import Counter
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

FIRST_TOKEN_MARK = re.compile(rb'_delta"|"delta":\{"(?:content|reasoning_content)":"[^"]')
ANSWER_CHECK_PROMPT = "Reply with the single word: ready"
ANSWER_CHECK_MAX_TOKENS = 4  # a short answer keeps the check off the slot within seconds even under load
ANSWER_TEXT_KEEP = 64
STATUS_TIMEOUT_S = 5.0


class ReadTracker:
    """One request's prompt bytes, counted as read work on its card until its first token streams back."""

    def __init__(self, card: Any, nbytes: int) -> None:
        self.card = card
        self.nbytes = max(0, int(nbytes))
        self.open = True
        card.reading_bytes += self.nbytes
        card.reads_open += 1

    def feed(self, data: bytes) -> None:
        if self.open and FIRST_TOKEN_MARK.search(data):
            self.close()

    def close(self) -> None:
        if not self.open:
            return
        self.open = False
        self.card.reading_bytes = max(0, self.card.reading_bytes - self.nbytes)
        self.card.reads_open = max(0, self.card.reads_open - 1)


def read_rank(card: Any, bucket_bytes: int) -> tuple[int, int, int]:
    """Placement order for a new chat: a free slot first, then a shorter read queue (in buckets), then fewer requests."""
    full = 1 if card.slots > 0 and card.inflight >= card.slots else 0
    return full, card.reading_bytes // max(1, bucket_bytes), card.inflight


def keep_no_worse_reads(warm: list[Any], cards: list[Any], bucket_bytes: int) -> list[Any]:
    """Warm cards whose slot and read queue are no worse than the best card: a warm system prompt only breaks ties."""
    if not cards:
        return []
    best = min(read_rank(c, bucket_bytes)[:2] for c in cards)
    return [c for c in warm if read_rank(c, bucket_bytes)[:2] <= best]


def majority_answer(answers: list[str]) -> str | None:
    """The most common answer when at least two cards gave it, else None (nothing to compare against)."""
    if len(answers) < 2:
        return None
    text, count = Counter(answers).most_common(1)[0]
    return text if count >= 2 else None


def normalize_answer(text: str) -> str:
    """Collapse whitespace so minor newline/spacing drift never splits consensus."""
    return " ".join(text.split())


def apply_answer_results(cards: list[Any], results: dict[int, str | None], strikes: int) -> None:
    """Score one round: '' is an error or a hang, None is a skipped or inconclusive card."""
    normalized = {idx: (None if ans is None else normalize_answer(ans)) for idx, ans in results.items()}
    majority = majority_answer([a for a in normalized.values() if a])
    for idx, answer in normalized.items():
        if answer is None:
            continue
        card = cards[idx]
        card.last_answer = answer[:ANSWER_TEXT_KEEP]
        if answer and (majority is None or answer == majority):
            card.answer_failures = 0
            card.answer_down = False
            continue
        card.answer_failures += 1
        card.last_error = f"answer check failed {card.answer_failures} time(s) in a row: {answer[:40]!r}"
        if card.answer_failures >= max(1, strikes):
            card.answer_down = True
            card.healthy = False


def dechunk(body: bytes) -> bytes:
    out, pos = bytearray(), 0
    while True:
        end = body.find(b"\r\n", pos)
        if end < 0:
            return bytes(out)
        size = int(body[pos:end].split(b";")[0].strip() or b"0", 16)
        if size == 0:
            return bytes(out)
        out += body[end + 2:end + 2 + size]
        pos = end + 2 + size + 2


def parse_http_json(raw: bytes) -> tuple[int, Any]:
    head, _, body = raw.partition(b"\r\n\r\n")
    parts = head.split(b"\r\n", 1)[0].split(b" ")
    status = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
    if b"transfer-encoding: chunked" in head.lower():
        body = dechunk(body)
    try:
        return status, (json.loads(body.decode("utf-8")) if body else None)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return status, None


async def http_json(host: str, port: int, method: str, path: str, payload: Any, timeout_s: float) -> tuple[int, Any]:
    """One HTTP/1.1 request with Connection: close; (status, parsed JSON or None), status 0 on any failure."""
    writer: asyncio.StreamWriter | None = None
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout=timeout_s)
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        head = (f"{method} {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n"
                f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n")
        writer.write(head.encode("latin-1") + body)
        raw = await asyncio.wait_for(reader.read(), timeout=timeout_s)
        return parse_http_json(raw)
    except (asyncio.TimeoutError, OSError, ConnectionError, ValueError):
        return 0, None
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=0.25)


def reply_text(reply: Any) -> str | None:
    """Normalized final answer text of an Anthropic-style reply.

    Excludes reasoning/thinking prefixes. Returns None (inconclusive) when a
    short max_tokens probe truncates inside a thinking-only reply, and '' when
    the reply carries no content at all (treated as a real failure).
    """
    blocks = reply.get("content") if isinstance(reply, dict) else None
    if not isinstance(blocks, list):
        return ""
    text_parts: list[str] = []
    has_thinking = False
    for b in blocks:
        if not isinstance(b, dict):
            continue
        btype = str(b.get("type") or "")
        if btype == "thinking":
            if str(b.get("thinking") or "").strip():
                has_thinking = True
            continue
        txt = str(b.get("text") or "")
        if txt.strip():
            text_parts.append(txt)
        elif str(b.get("thinking") or "").strip():
            has_thinking = True
    if text_parts:
        return normalize_answer(" ".join(text_parts))
    return None if has_thinking else ""


async def model_id_of(card: Any) -> str:
    status, info = await http_json(card.host, card.port, "GET", f"{card.base_path}/v1/models", None, STATUS_TIMEOUT_S)
    data = info.get("data") if status == 200 and isinstance(info, dict) else None
    first = data[0] if isinstance(data, list) and data else None
    return str(first.get("id") or "") if isinstance(first, dict) else ""


KV_HIGH_WATER = 0.85
KV_HALF = 0.5


@dataclass(frozen=True)
class KvView:
    """One copy's KV accounting from its status. `capacity_bytes` 0 means the copy reports no KV bytes, and then
    placement ignores KV. `reread_tokens` comes from copies that count rereads; `uncached_prompt_tokens` is the prefix
    cache's prompt tokens not served from cache (what Qwen reports today)."""

    used_bytes: int = 0
    capacity_bytes: int = 0
    chats_resident: int = 0
    evictions: int = 0
    host_hits: int = 0
    host_misses: int = 0
    reread_tokens: int = 0
    uncached_prompt_tokens: int = 0
    largest_chat_tokens: int = 0

    @property
    def used_fraction(self) -> float:
        return self.used_bytes / self.capacity_bytes if self.capacity_bytes > 0 else 0.0

    @property
    def free_bytes(self) -> int:
        return max(0, self.capacity_bytes - self.used_bytes)


def _int_of(block: Any, key: str) -> int:
    return int(block.get(key) or 0) if isinstance(block, dict) else 0


def kv_view_of(status: Any) -> KvView | None:
    """The copy's `kv_cache` block, filled in from its prefix cache and runner bridge counters where the block is
    missing; None when the status carries none of the three."""
    if not isinstance(status, dict):
        return None
    kv, pc, rb = status.get("kv_cache"), status.get("prefix_cache"), status.get("runner_bridge")
    if not any(isinstance(block, dict) for block in (kv, pc, rb)):
        return None
    return KvView(
        used_bytes=_int_of(kv, "used_bytes"), capacity_bytes=_int_of(kv, "capacity_bytes"),
        chats_resident=_int_of(kv, "chats_resident") or _int_of(pc, "entries"),
        evictions=_int_of(kv, "evictions") or _int_of(rb, "slot_evictions_sent"),
        host_hits=_int_of(kv, "host_hits") or _int_of(pc, "hits"),
        host_misses=_int_of(kv, "host_misses") or _int_of(pc, "misses"),
        reread_tokens=_int_of(kv, "reread_tokens"),
        uncached_prompt_tokens=max(0, _int_of(pc, "prompt_tokens_total") - _int_of(pc, "matched_tokens")),
        largest_chat_tokens=_int_of(kv, "largest_chat_tokens"))


def kv_tier(view: KvView | None, high_water: float = KV_HIGH_WATER) -> int:
    """0 below half full (or no KV bytes reported), 1 below the high-water mark, 2 past it."""
    if view is None or view.capacity_bytes <= 0:
        return 0
    return int(view.used_fraction >= KV_HALF) + int(view.used_fraction >= high_water)


def past_high_water(view: KvView | None, high_water: float = KV_HIGH_WATER) -> bool:
    return view is not None and view.capacity_bytes > 0 and view.used_fraction >= high_water


def log_stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class KvAlerts:
    """Warns once when a copy's KV passes the high-water mark (again only after it fell back below), and when its
    reread tokens per minute reach the floor and three times their running average."""

    def __init__(self, high_water: float = KV_HIGH_WATER, reread_floor_per_min: int = 100_000,
                 log: Callable[[str], None] = log_stderr) -> None:
        self.high_water, self.reread_floor, self.log = high_water, reread_floor_per_min, log
        self._above: dict[int, bool] = {}
        self._last_reread: dict[int, tuple[float, int]] = {}
        self._avg_rate: dict[int, float] = {}

    def observe(self, index: int, view: KvView | None, now_s: float) -> None:
        if view is None:
            return
        self._check_high_water(index, view)
        self._check_reread(index, view, now_s)

    def _check_high_water(self, index: int, view: KvView) -> None:
        above = past_high_water(view, self.high_water)
        if above and not self._above.get(index, False):
            self.log(f"[KV-ALERT] copy {index} KV {view.used_fraction:.0%} past the {self.high_water:.0%} "
                     f"high-water mark ({view.free_bytes} bytes free, {view.chats_resident} chats resident)")
        self._above[index] = above

    def _check_reread(self, index: int, view: KvView, now_s: float) -> None:
        last = self._last_reread.get(index)
        self._last_reread[index] = (now_s, view.reread_tokens)
        if last is None or now_s <= last[0] or view.reread_tokens < last[1]:
            return
        rate = (view.reread_tokens - last[1]) * 60.0 / (now_s - last[0])
        avg = self._avg_rate.get(index)
        self._avg_rate[index] = rate if avg is None else 0.8 * avg + 0.2 * rate
        if rate >= self.reread_floor and (avg is None or rate > 3.0 * avg):
            self.log(f"[KV-ALERT] copy {index} reread {rate:.0f} tokens per minute (running average {avg or 0.0:.0f})")


def _kv_field(name: str) -> Callable[[Any], int]:
    return lambda card: getattr(card.kv, name) if card.kv is not None else 0


KV_METRIC_FAMILIES: tuple[tuple[str, str, str, Any], ...] = (
    ("banz_dp4_backend_kv_used_bytes", "gauge", "KV bytes in use on the copy (0 when not reported).",
     _kv_field("used_bytes")),
    ("banz_dp4_backend_kv_free_bytes", "gauge", "KV bytes free on the copy.", _kv_field("free_bytes")),
    ("banz_dp4_backend_kv_chats_resident", "gauge", "Chats whose KV the copy holds.", _kv_field("chats_resident")),
    ("banz_dp4_backend_kv_evictions_total", "counter", "Chats evicted from the copy's KV.", _kv_field("evictions")),
    ("banz_dp4_backend_kv_host_hits_total", "counter", "Prefix or host tier hits.", _kv_field("host_hits")),
    ("banz_dp4_backend_kv_host_misses_total", "counter", "Prefix or host tier misses.", _kv_field("host_misses")),
    ("banz_dp4_backend_kv_reread_tokens_total", "counter", "Tokens read again after their KV was lost.",
     _kv_field("reread_tokens")),
    ("banz_dp4_backend_kv_uncached_prompt_tokens_total", "counter", "Prompt tokens not served from the prefix cache.",
     _kv_field("uncached_prompt_tokens")),
    ("banz_dp4_backend_kv_largest_chat_tokens", "gauge", "Longest chat the copy holds.",
     _kv_field("largest_chat_tokens")),
)


def kv_epoch_of(bridge: dict[str, Any]) -> tuple[int, int, int]:
    """Runner restarts, poison restarts and requests started from a card's runner_bridge status."""
    return (int(bridge.get("restarts") or 0), int(bridge.get("poison_restarts") or 0),
            int(bridge.get("requests_started") or 0))


def note_kv_epoch(card: Any, bridge: dict[str, Any], asked_at: float, got_at: float) -> None:
    """Keep a status reply only when it was asked for after the last kept one arrived: two overlapping reads can land
    out of order, and the older count would look like a restart and wipe the card's chats from the router."""
    if asked_at < card.kv_epoch_got_at:
        return
    card.kv_epoch_got_at = got_at
    card.kv_epoch_now = kv_epoch_of(bridge)


def kv_memory_lost(before: tuple[int, int, int] | None, now: tuple[int, int, int]) -> bool:
    """A copy's chat memory is gone when a restart count rose or requests started fell (its server restarted)."""
    if before is None:
        return False
    return now[0] > before[0] or now[1] > before[1] or now[2] < before[2]


def apply_kv_epochs(cards: list[Any], forget_kv: Callable[[int], None]) -> list[int]:
    """Forget the chats of every copy whose memory epoch shows a restart; returns their indexes."""
    lost: list[int] = []
    for card in cards:
        now = card.kv_epoch_now
        if now is None:
            continue
        if kv_memory_lost(card.kv_epoch, now):
            forget_kv(card.index)
            lost.append(card.index)
        card.kv_epoch = now
    return lost


async def answer_check_one(card: Any, timeout_s: float) -> str | None:
    """The card's answer to the fixed prompt; None when fewer than two slots are free or its status is unreachable,
    '' on an error or a hang."""
    path = f"{card.base_path}/v1/engine/status"
    asked_at = time.monotonic()
    status, info = await http_json(card.host, card.port, "GET", path, None, STATUS_TIMEOUT_S)
    bridge = info.get("runner_bridge") if status == 200 and isinstance(info, dict) else None
    if not isinstance(bridge, dict):
        return None
    note_kv_epoch(card, bridge, asked_at, time.monotonic())
    card.slots = int(bridge.get("runner_max_slots") or 0)
    if card.slots and int(bridge.get("inflight") or 0) >= card.slots - 1:
        return None
    if not card.model_id:
        card.model_id = await model_id_of(card)
    payload = {"model": card.model_id, "max_tokens": ANSWER_CHECK_MAX_TOKENS, "temperature": 0,
               "messages": [{"role": "user", "content": ANSWER_CHECK_PROMPT}]}
    status, reply = await http_json(card.host, card.port, "POST", f"{card.base_path}/v1/messages", payload, timeout_s)
    return reply_text(reply) if status == 200 else ""


async def answer_check_round(cards: list[Any], timeout_s: float, strikes: int,
                             forget_kv: Callable[[int], None] | None = None) -> dict[int, str | None]:
    """Ask every routed (or answer-check-removed) card once, then score the round."""
    picked = [c for c in cards if c.healthy or c.answer_down]
    answers = await asyncio.gather(*(answer_check_one(c, timeout_s) for c in picked), return_exceptions=True)
    results = {c.index: (None if isinstance(a, BaseException) else a) for c, a in zip(picked, answers)}
    apply_answer_results(cards, results, strikes)
    if forget_kv is not None:
        apply_kv_epochs(cards, forget_kv)
    return results


async def kv_poll_one(card: Any, alerts: KvAlerts, now_s: float) -> None:
    """Read one copy's status: its KV accounting, memory epoch and slot count."""
    path = f"{card.base_path}/v1/engine/status"
    asked_at = time.monotonic()
    status, info = await http_json(card.host, card.port, "GET", path, None, STATUS_TIMEOUT_S)
    if status != 200 or not isinstance(info, dict):
        return
    card.kv = kv_view_of(info)
    bridge = info.get("runner_bridge")
    if isinstance(bridge, dict):
        note_kv_epoch(card, bridge, asked_at, time.monotonic())
        card.slots = int(bridge.get("runner_max_slots") or card.slots or 0)
    alerts.observe(card.index, card.kv, now_s)


async def kv_poll_round(cards: list[Any], alerts: KvAlerts, forget_kv: Callable[[int], None],
                        now_s: float) -> list[int]:
    """Poll every copy once (down ones too, so a restart is seen), then forget the chats of copies that restarted."""
    await asyncio.gather(*(kv_poll_one(c, alerts, now_s) for c in cards), return_exceptions=True)
    return apply_kv_epochs(cards, forget_kv)
