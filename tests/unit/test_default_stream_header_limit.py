"""A stream sent with the default timeout must get its response headers in time.

aiohttp starts the silence limit only once the whole body has been written, and
starts it afresh for every retried attempt, so neither a stalled upload nor a
run of slow failures would end within it.
"""

from __future__ import annotations

import asyncio
import socket
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from venice_ai import VeniceClient, _constants
from venice_ai.exceptions import APITimeoutError, ServiceUnavailableError

LIMIT = 1.0
LARGE = "x" * 8_000_000


@pytest.fixture(autouse=True)
def _short_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_constants, "DEFAULT_TIMEOUT", aiohttp.ClientTimeout(total=LIMIT))
    monkeypatch.setattr(
        _constants, "DEFAULT_STREAM_TIMEOUT", aiohttp.ClientTimeout(total=None, sock_read=LIMIT)
    )


@pytest.fixture
def stalled_url() -> Iterator[str]:
    """A server that accepts a connection and never reads from it."""
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        server.bind(("127.0.0.1", 0))
        server.listen()
        yield f"http://127.0.0.1:{server.getsockname()[1]}"


@asynccontextmanager
async def _busy_server() -> AsyncIterator[tuple[str, list[float]]]:
    """A server that answers every request with a 503, more slowly than half the limit."""
    arrivals: list[float] = []

    async def handler(request: web.Request) -> web.Response:
        await request.read()
        arrivals.append(asyncio.get_running_loop().time())
        await asyncio.sleep(LIMIT * 0.6)
        return web.json_response({"error": "busy"}, status=503, headers={"retry-after-ms": "1"})

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}", arrivals
    finally:
        await runner.cleanup()


async def _consume(client: VeniceClient, api: str, text: str, **kwargs: Any) -> None:
    stream: Any
    if api == "chat":
        stream = await client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": text}], stream=True, **kwargs
        )
    else:
        stream = await client.responses.create(model="m", input=text, stream=True, **kwargs)
    async for _ in stream:
        pass


@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_stalled_upload_times_out(stalled_url: str, api: str) -> None:
    # timeout=None is the client's own default, read when the client is built.
    async with VeniceClient(api_key="k", base_url=stalled_url, timeout=None) as client:
        with pytest.raises(APITimeoutError):
            async with asyncio.timeout(5):
                await _consume(client, api, LARGE)


@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_all_attempts_share_the_limit(api: str) -> None:
    async with (
        _busy_server() as (url, arrivals),
        VeniceClient(api_key="k", base_url=url, timeout=None) as client,
    ):
        with pytest.raises(APITimeoutError):
            await _consume(client, api, "hi")
    assert len(arrivals) == 2


async def test_a_timeout_the_caller_chose_is_not_limited_further() -> None:
    chosen = aiohttp.ClientTimeout(total=None, sock_read=5.0)
    async with (
        _busy_server() as (url, arrivals),
        VeniceClient(api_key="k", base_url=url, timeout=None) as client,
    ):
        with pytest.raises(ServiceUnavailableError):
            await _consume(client, "chat", "hi", timeout=chosen)
    assert len(arrivals) == 3
