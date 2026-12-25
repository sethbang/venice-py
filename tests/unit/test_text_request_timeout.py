"""``timeout=`` on chat completions and responses bounds one request.

It overrides the client's timeout and is never sent in the request body. The
server here answers, sends one event and then stalls, so only a timeout ends a
request.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import aiohttp
import pytest
from aiohttp import web
from pydantic import BaseModel

from venice_ai import VeniceClient
from venice_ai.exceptions import APITimeoutError

CHUNK = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}],
}
EVENT = {"type": "response.output_text.delta", "delta": "hi"}
MESSAGES = [{"role": "user", "content": "hi"}]
SHORT = [
    pytest.param(0.2, id="float"),
    pytest.param(aiohttp.ClientTimeout(total=None, sock_read=0.2), id="sock_read"),
]


@asynccontextmanager
async def _client(bodies: list[dict[str, Any]]) -> AsyncIterator[VeniceClient]:
    release = asyncio.Event()

    async def handler(request: web.Request) -> web.StreamResponse:
        body = await request.json()
        bodies.append(body)
        response = web.StreamResponse()
        await response.prepare(request)
        if body.get("stream"):
            event = CHUNK if request.path.endswith("completions") else EVENT
            await response.write(f"data: {json.dumps(event)}\n\n".encode())
        await release.wait()
        return response

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        # The client's own limit is the fallback that ends a request whose
        # timeout= was ignored; the body assertions then fail.
        async with VeniceClient(
            api_key="k", base_url=f"http://127.0.0.1:{port}", timeout=3.0
        ) as client:
            yield client
    finally:
        release.set()
        await runner.cleanup()


async def _assert_times_out_early(call: Any) -> None:
    loop = asyncio.get_running_loop()
    start = loop.time()
    with pytest.raises(APITimeoutError):
        await call
    assert loop.time() - start < 2.0


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", SHORT)
async def test_chat_stream_timeout(timeout: Any) -> None:
    bodies: list[dict[str, Any]] = []
    async with _client(bodies) as client:
        stream = await client.chat.completions.stream(model="m", messages=MESSAGES, timeout=timeout)
        await _assert_times_out_early(stream.collect())
    assert len(bodies) == 1
    assert "timeout" not in bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", SHORT)
async def test_chat_create_timeout(timeout: Any) -> None:
    bodies: list[dict[str, Any]] = []
    async with _client(bodies) as client:
        await _assert_times_out_early(
            client.chat.completions.create(model="m", messages=MESSAGES, timeout=timeout)
        )
    assert bodies and all("timeout" not in body for body in bodies)


class _Answer(BaseModel):
    x: int


@pytest.mark.asyncio
async def test_chat_helpers_forward_the_timeout() -> None:
    bodies: list[dict[str, Any]] = []
    async with _client(bodies) as client:
        chat = client.chat.completions
        await _assert_times_out_early(
            chat.parse(model="m", messages=MESSAGES, response_format=_Answer, timeout=0.2)
        )
        await _assert_times_out_early(
            chat.run_with_tools(model="m", messages=MESSAGES, tools=[], timeout=0.2)
        )
        [error] = await chat.batch([{"model": "m", "messages": MESSAGES, "timeout": 0.2}])
    assert isinstance(error, APITimeoutError)
    assert bodies and all("timeout" not in body for body in bodies)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", SHORT)
async def test_responses_stream_timeout(timeout: Any) -> None:
    async def consume(stream: Any) -> None:
        async for _ in stream:
            pass

    bodies: list[dict[str, Any]] = []
    async with _client(bodies) as client:
        stream = await client.responses.create(model="m", input="hi", stream=True, timeout=timeout)
        await _assert_times_out_early(consume(stream))
    assert "timeout" not in bodies[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", SHORT)
async def test_responses_create_timeout(timeout: Any) -> None:
    bodies: list[dict[str, Any]] = []
    async with _client(bodies) as client:
        await _assert_times_out_early(
            client.responses.create(model="m", input="hi", timeout=timeout)
        )
    assert bodies and all("timeout" not in body for body in bodies)
