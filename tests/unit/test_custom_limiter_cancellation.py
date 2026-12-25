"""Cancelling a call that a user's own rate limiter is running."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web

from venice_ai import VeniceClient


class _SingleWorkerLimiter:
    """A queue and one long-lived worker task, which runs every request itself."""

    classifier = None

    def __init__(self) -> None:
        self.queue: asyncio.Queue[tuple[Callable[[], Awaitable[Any]], asyncio.Future[Any]]] = (
            asyncio.Queue()
        )
        self.worker: asyncio.Task[None] | None = None

    def is_running(self) -> bool:
        return self.worker is not None

    async def start(self) -> None:
        self.worker = asyncio.create_task(self._work())

    async def stop(self) -> None:
        if self.worker is not None:
            self.worker.cancel()
            await asyncio.wait([self.worker])

    async def _work(self) -> None:
        while True:
            request_func, future = await self.queue.get()
            try:
                result = await request_func()
            except Exception as error:
                if not future.done():
                    future.set_exception(error)
            else:
                if not future.done():
                    future.set_result(result)

    async def submit_request(
        self,
        metadata: Any,
        request_func: Callable[[], Awaitable[Any]],
        error_factory: Callable[..., Exception] | None = None,
    ) -> Any:
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        await self.queue.put((request_func, future))
        return await future


@asynccontextmanager
async def _server() -> AsyncIterator[tuple[str, list[str], asyncio.Event]]:
    """A server that answers the request named ``held`` once the event is set."""
    received: list[str] = []
    release = asyncio.Event()

    async def handler(request: web.Request) -> web.Response:
        name = (await request.json())["name"]
        received.append(name)
        if name == "held":
            await release.wait()
        return web.json_response({"name": name})

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}", received, release
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("cancelled", ["held", "queued"])
async def test_a_limiter_with_one_worker_survives_a_cancelled_call(cancelled: str) -> None:
    limiter = _SingleWorkerLimiter()
    async with (
        _server() as (url, received, release),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
        asyncio.timeout(2),
    ):
        calls = {
            name: asyncio.create_task(client.post("x", json_data={"name": name}))
            for name in ("held", "queued")
        }
        while received != ["held"] or limiter.queue.empty():
            await asyncio.sleep(0.001)
        call = calls.pop(cancelled)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        release.set()

        assert await client.post("x", json_data={"name": "next"}) == {"name": "next"}
        await asyncio.gather(*calls.values())
        assert limiter.worker is not None
        assert not limiter.worker.done()
        assert limiter.worker.cancelling() == 0
    # The limiter runs each request it was given.
    assert received == ["held", "queued", "next"]


async def test_clients_sharing_a_limiter_start_it_once() -> None:
    limiter = _SingleWorkerLimiter()
    starts: list[None] = []
    start = limiter.start

    async def counted_start() -> None:
        starts.append(None)
        await start()

    limiter.start = counted_start  # type: ignore[method-assign]
    async with (
        _server() as (url, _, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as one,
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as two,
    ):
        async with asyncio.timeout(3):
            await asyncio.gather(*(c.post("x", json_data={"name": "a"}) for c in (one, two)))
    assert len(starts) == 1


async def test_a_limiter_starts_in_the_task_of_the_call_that_needs_it() -> None:
    limiter = _SingleWorkerLimiter()
    started_in: list[asyncio.Task[Any] | None] = []
    start = limiter.start

    async def recorded_start() -> None:
        started_in.append(asyncio.current_task())
        await start()

    limiter.start = recorded_start  # type: ignore[method-assign]
    async with (
        _server() as (url, _, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await client.post("x", json_data={"name": "a"})
    assert started_in == [asyncio.current_task()]
