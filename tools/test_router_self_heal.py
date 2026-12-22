"""Self-healing rules of the DP4 router and the keeper.

Run: python -B -m pytest tools/test_router_self_heal.py -p no:cacheprovider
"""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "scripts")]

import banz_dp4_router as dp4  # noqa: E402
import banz_keeper as keeper  # noqa: E402
import banz_router_v110 as v110  # noqa: E402

CHAT = "/v1/chat/completions"


class FakeCopy:
    """One model server. `mode` picks what a chat gets: a reply, silence, or a stream cut in the middle."""

    def __init__(self, mode: str = "reply") -> None:
        self.mode = mode
        self.ready = True
        self.chats = 0
        self.port = 0

    async def __aenter__(self) -> "FakeCopy":
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self._server.close()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            if b" /ready " in head:
                writer.write(b"HTTP/1.1 %d X\r\nContent-Length: 0\r\n\r\n" % (200 if self.ready else 503))
            else:
                self.chats += 1
                await self._chat(writer)
            await writer.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()

    async def _chat(self, writer: asyncio.StreamWriter) -> None:
        if self.mode == "silent":
            await asyncio.sleep(30)
        elif self.mode == "cut":
            writer.write(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n")
        else:
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")


async def _call(port: int, method: str, path: str, body: bytes = b"") -> tuple[int, bytes]:
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    writer.write(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body)
    await writer.drain()
    raw = await asyncio.wait_for(reader.read(), 20)
    writer.close()
    return int(raw.split(b" ", 2)[1]), raw.partition(b"\r\n\r\n")[2]


def _chat_body(text: str) -> bytes:
    return json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}).encode()


async def _start_router(*copies: FakeCopy) -> dp4.BanzDp4Router:
    router = dp4.BanzDp4Router(dp4.RouterConfig(
        port=0, backends=tuple(f"http://127.0.0.1:{c.port}" for c in copies), health_interval_s=0.1,
        stranded_grace_s=0.3, answer_check_interval_s=0.0, kv_poll_interval_s=0.0))
    await router.start()
    return router


def test_waiting_request_leaves_a_copy_that_went_down() -> None:
    async def run() -> None:
        async with FakeCopy("silent") as stuck, FakeCopy() as good:
            router = await _start_router(stuck, good)
            call = asyncio.create_task(_call(router.bound_port, "POST", CHAT, _chat_body("hi")))
            while stuck.chats == 0:
                await asyncio.sleep(0.02)
            stuck.ready = False
            assert await asyncio.wait_for(call, 5) == (200, b"ok")
            assert router.state.failovers_total == 1
            await router.stop()
    asyncio.run(run())


def test_waiting_request_stays_on_a_healthy_slow_copy() -> None:
    async def run() -> None:
        async with FakeCopy("silent") as slow, FakeCopy() as good:
            router = await _start_router(slow, good)
            call = asyncio.create_task(_call(router.bound_port, "POST", CHAT, _chat_body("hi")))
            await asyncio.sleep(1.5)
            assert not call.done() and good.chats == 0
            call.cancel()
            await router.stop()
    asyncio.run(run())


def test_drained_copy_gets_no_new_requests_until_its_lease_ends() -> None:
    async def run() -> None:
        async with FakeCopy() as first, FakeCopy() as second:
            router = await _start_router(first, second)
            port = router.bound_port
            code, raw = await _call(port, "POST", f"{dp4.DRAIN_PATH}?port={first.port}&secs=60")
            assert code == 200 and json.loads(raw)["draining"] is True
            for i in range(4):
                assert (await _call(port, "POST", CHAT, _chat_body(f"chat {i}")))[0] == 200
            assert (first.chats, second.chats) == (0, 4)
            assert (await _call(port, "POST", f"{dp4.DRAIN_PATH}?port={second.port}&secs=60"))[0] == 409
            router.state.backends[0].drain_until = 0.0
            assert router.state.backends[0].routable
            await router.stop()
    asyncio.run(run())


def test_drain_rejects_bad_calls() -> None:
    async def run() -> None:
        async with FakeCopy() as first, FakeCopy() as second:
            router = await _start_router(first, second)
            port = router.bound_port
            assert (await _call(port, "GET", f"{dp4.DRAIN_PATH}?port={first.port}"))[0] == 403
            assert (await _call(port, "POST", f"{dp4.DRAIN_PATH}?port=1"))[0] == 404
            assert (await _call(port, "POST", f"{dp4.DRAIN_PATH}?port={first.port}&secs=-5"))[0] == 400
            assert all(b.routable for b in router.state.backends)
            await router.stop()
    asyncio.run(run())


def test_cut_stream_counts_as_a_backend_error() -> None:
    async def run() -> None:
        async with FakeCopy("cut") as only:
            router = await _start_router(only)
            await _call(router.bound_port, "POST", CHAT, _chat_body("hi"))
            assert router.state.backends[0].errors_total == 1
            await router.stop()
    asyncio.run(run())


def test_health_loop_survives_a_failing_round() -> None:
    async def run() -> None:
        async with FakeCopy() as only:
            router = await _start_router(only)
            rounds: list[int] = []

            async def flaky(**_kw: object) -> int:
                rounds.append(1)
                raise RuntimeError("boom")

            router.probe_all_once = flaky  # type: ignore[method-assign]
            await asyncio.sleep(0.6)
            assert len(rounds) >= 2
            await router.stop()
    asyncio.run(run())


def test_late_status_reply_is_not_a_memory_loss() -> None:
    card = dp4.parse_backend_url("http://127.0.0.1:1", 0)
    lost: list[int] = []
    v110.note_kv_epoch(card, {"requests_started": 101}, asked_at=2.0, got_at=2.1)
    assert v110.apply_kv_epochs([card], lost.append) == []
    v110.note_kv_epoch(card, {"requests_started": 100}, asked_at=2.0, got_at=2.2)
    assert v110.apply_kv_epochs([card], lost.append) == []
    v110.note_kv_epoch(card, {"restarts": 1, "requests_started": 0}, asked_at=3.0, got_at=3.1)
    assert v110.apply_kv_epochs([card], lost.append) == [0]


class _Server:
    def __init__(self, alive: bool, hands_off: bool = False) -> None:
        self.alive = lambda: alive
        self.hands_off = lambda: hands_off


def test_keeper_waits_for_boot_and_leaves_stopped_containers_alone() -> None:
    not_ready = lambda: False  # noqa: E731
    assert keeper.counts_as_ready(_Server(True), not_ready, now=100.0, boot_deadline=240.0)
    assert not keeper.counts_as_ready(_Server(True), not_ready, now=300.0, boot_deadline=240.0)
    assert not keeper.counts_as_ready(_Server(False), not_ready, now=100.0, boot_deadline=240.0)
    assert keeper.counts_as_ready(_Server(False, hands_off=True), not_ready, now=300.0, boot_deadline=240.0)
