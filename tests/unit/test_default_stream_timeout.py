"""A stream from a client nobody gave a timeout is limited by silence, not length.

The wait for its response headers has a limit of its own; see
``test_default_stream_header_limit.py``.

Any timeout that was set, on the client, its config or the call, still applies
to a stream unchanged. The two defaults are shortened here so that a stream can
outlast them.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import aiohttp
import pytest
from aiohttp import web

from venice_ai import VeniceClient, _constants
from venice_ai.exceptions import APITimeoutError

MESSAGES = [{"role": "user", "content": "hi"}]
CHUNKS = 6
GAP = 0.1


@pytest.fixture(autouse=True)
def _short_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_constants, "DEFAULT_TIMEOUT", aiohttp.ClientTimeout(total=0.3))
    monkeypatch.setattr(
        _constants, "DEFAULT_STREAM_TIMEOUT", aiohttp.ClientTimeout(total=None, sock_read=0.3)
    )


@asynccontextmanager
async def _client(
    *, chunks: int = CHUNKS, stall: bool = False, no_headers: bool = False, **client_kwargs: Any
) -> AsyncIterator[VeniceClient]:
    """A server that sends a chunk every ``GAP`` seconds, or one and then nothing."""
    release = asyncio.Event()

    def event(path: str, last: bool) -> dict[str, Any]:
        if path.endswith("responses"):
            return {"type": "response.output_text.delta", "delta": "x"}
        choice = {"index": 0, "delta": {"content": "x"}, "finish_reason": "stop" if last else None}
        return {
            "id": "c",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "m",
            "choices": [choice],
        }

    async def handler(request: web.Request) -> web.StreamResponse:
        await request.read()
        if no_headers:
            await release.wait()
        response = web.StreamResponse()
        await response.prepare(request)
        for i in range(chunks):
            data = json.dumps(event(request.path, i == chunks - 1))
            await response.write(f"data: {data}\n\n".encode())
            if stall:
                await release.wait()
                break
            await asyncio.sleep(GAP)
        return response

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    # timeout=None is the client's own default, read when the client is built.
    client_kwargs.setdefault("timeout", None)
    try:
        async with VeniceClient(
            api_key="k", base_url=f"http://127.0.0.1:{port}", **client_kwargs
        ) as client:
            yield client
    finally:
        release.set()
        await runner.cleanup()


async def _open(client: VeniceClient, api: str, **kwargs: Any) -> Any:
    if api == "chat":
        return await client.chat.completions.create(
            model="m", messages=MESSAGES, stream=True, **kwargs
        )
    return await client.responses.create(model="m", input="hi", stream=True, **kwargs)


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
async def test_a_steady_stream_outlasts_the_default_total(
    api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Limits far from the timings of a healthy stream, so a paused process does
    # not end it: the headers arrive at once and a chunk every GAP seconds.
    limit = 1.0
    monkeypatch.setattr(_constants, "DEFAULT_TIMEOUT", aiohttp.ClientTimeout(total=limit))
    monkeypatch.setattr(
        _constants, "DEFAULT_STREAM_TIMEOUT", aiohttp.ClientTimeout(total=None, sock_read=5.0)
    )
    chunks = 15
    async with _client(chunks=chunks) as client:
        start = asyncio.get_running_loop().time()
        received = [chunk async for chunk in await _open(client, api)]
        assert asyncio.get_running_loop().time() - start > limit
    assert len(received) == chunks


@pytest.mark.asyncio
@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("silence", ["stall", "no_headers"])
async def test_a_silent_stream_times_out_by_default(api: str, silence: str) -> None:
    async with _client(**{silence: True}) as client:
        stream = await _open(client, api)
        with pytest.raises(APITimeoutError):
            async with asyncio.timeout(3):
                async for _ in stream:
                    pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_kwargs", "call_kwargs"),
    [({"timeout": 0.3}, {}), ({}, {"timeout": 0.3})],
    ids=["client", "call"],
)
async def test_a_timeout_that_was_set_still_limits_the_whole_stream(
    client_kwargs: dict[str, Any], call_kwargs: dict[str, Any]
) -> None:
    async with _client(**client_kwargs) as client:
        with pytest.raises(APITimeoutError):
            async for _ in await _open(client, "chat", **call_kwargs):
                pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("timeout", "patience"),
    [
        (90.0, 90.0),
        (aiohttp.ClientTimeout(total=45), 45.0),
        (aiohttp.ClientTimeout(total=None, sock_read=120), 120.0),
        (aiohttp.ClientTimeout(total=None, sock_read=5), 60.0),
        (aiohttp.ClientTimeout(total=None), 60.0),
    ],
)
async def test_how_long_the_rate_limiter_may_wait_out_a_429(timeout: Any, patience: float) -> None:
    """The limiter gets the total; without one, the silence limit but at least 60 s."""
    async with _client() as client:
        limiter = MagicMock(start=AsyncMock(), stop=AsyncMock())
        limiter.classifier.classify = AsyncMock()
        limiter.submit_request = AsyncMock(side_effect=LookupError("not sent"))
        client._inject_rate_limiter(limiter)
        with pytest.raises(LookupError, match="not sent"):
            await client.post("chat/completions", json_data={"model": "m"}, timeout=timeout)
    assert limiter.classifier.classify.call_args.args[0]["timeout"] == patience
