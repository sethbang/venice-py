"""How long ``SimpleRateLimiter`` waits out a 429 for one call.

A ``timeout=`` given to the call limits the wait. Without one the limiter keeps
its own 60 seconds, whatever the client's timeout is.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from venice_ai import VeniceClient
from venice_ai.exceptions import RateLimitError
from venice_ai.rate_limiting import SimpleRateLimiter
from venice_ai.types.api.streaming import ChatCompletionChunk

BODY = {"model": "m"}
RETRY_AFTER = 1


class _Recorder(SimpleRateLimiter):
    """The real limiter, noting the wait each request allows."""

    def __init__(self) -> None:
        super().__init__()
        self.allowed: list[float | None] = []

    async def submit_request(
        self,
        metadata: Any,
        request_func: Callable[[], Awaitable[Any]],
        error_factory: Callable[..., Exception] | None = None,
    ) -> Any:
        self.allowed.append(metadata.timeout)
        return await super().submit_request(metadata, request_func, error_factory)


@asynccontextmanager
async def _server(*, busy: bool = True) -> AsyncIterator[tuple[str, list[int]]]:
    """A server that answers with a 200, after one 429 if *busy*."""
    statuses: list[int] = []

    async def handler(request: web.Request) -> web.Response:
        await request.read()
        if busy and not statuses:
            statuses.append(429)
            return web.json_response(
                {"error": "slow down"}, status=429, headers={"Retry-After": str(RETRY_AFTER)}
            )
        statuses.append(200)
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}", statuses
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("timeout", [0.5, aiohttp.ClientTimeout(total=0.5)])
async def test_a_wait_longer_than_the_call_timeout_is_refused(timeout: Any) -> None:
    server = _server()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=SimpleRateLimiter()) as client,
    ):
        with pytest.raises(RateLimitError):
            await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert statuses == [429]


async def test_the_client_timeout_does_not_limit_the_wait() -> None:
    server = _server()
    async with (
        server as (url, statuses),
        VeniceClient(
            api_key="k", base_url=url, timeout=0.5, rate_limiter=SimpleRateLimiter()
        ) as client,
    ):
        assert await client.post("chat/completions", json_data=BODY) == {"ok": True}
    assert statuses == [429, 200]


@pytest.mark.parametrize(
    ("timeout", "allowed"),
    [
        (900, 900.0),
        (aiohttp.ClientTimeout(total=None, sock_read=300), 300.0),
        (aiohttp.ClientTimeout(total=None, sock_read=5), 60.0),
        (0, 60.0),
        (None, 60.0),
    ],
)
async def test_the_wait_a_call_allows(timeout: Any, allowed: float) -> None:
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, timeout=5, rate_limiter=limiter) as client,
    ):
        await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert limiter.allowed == [allowed]


@pytest.mark.parametrize("client_kwargs", [{}, {"timeout": 5}])
@pytest.mark.parametrize("substituted", ["stream default", "client timeout"])
async def test_a_timeout_the_sdk_fills_in_is_not_the_callers(
    client_kwargs: dict[str, Any], substituted: str
) -> None:
    """A stream gets the default stream timeout; E2EE without stream, the client's."""
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter, **client_kwargs) as client,
    ):
        timeout = client._timeout if substituted == "client timeout" else None
        async for _ in client._stream_request(
            "POST",
            "chat/completions",
            json_data=BODY,
            cast_to=ChatCompletionChunk,
            timeout=timeout,
        ):
            pass
    assert limiter.allowed == [60.0]
