"""A chat stream keeps the headers of its HTTP response.

The request is sent when the first chunk is read; from then on ``stream.headers``
holds the response headers, and the response that ``collect()`` and
``collect_with_deltas()`` assemble carries them, so its header accessors work.
The header values are the ones a live stream of a model scheduled for
retirement sent on 2026-12-21.
"""

from __future__ import annotations

import copy
import json
import pickle
import threading
import warnings
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from aiohttp import web

from venice_ai import SyncVeniceClient, VeniceClient
from venice_ai.streaming import ChatStream, Stream

HEADERS = {
    "Content-Type": "text/event-stream",
    "CF-RAY": "a6d890060d8cba49-DEN",
    "Sunset": "Wed, 23 Dec 2026 00:00:00 GMT",
    "x-venice-balance-usd": "24.57",
    "x-venice-deprecated": "true",
    "x-venice-deprecated-replacement": "new-model",
    "x-venice-model-deprecation-date": "2026-12-23T00:00:00.000Z",
    "x-venice-model-deprecation-warning": "scheduled for deprecation",
    "x-ratelimit-remaining-requests": "224",
}
CHUNK = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "old-model",
    "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
}
SSE = f"data: {json.dumps(CHUNK)}\n\ndata: [DONE]\n\n".encode()
MESSAGES = [{"role": "user", "content": "hi"}]


async def _handler(request: web.Request) -> web.StreamResponse:
    await request.read()
    response = web.StreamResponse(headers=HEADERS)
    await response.prepare(request)
    await response.write(SSE)
    await response.write_eof()
    return response


@asynccontextmanager
async def _client() -> AsyncIterator[VeniceClient]:
    app = web.Application()
    app.router.add_route("POST", "/{tail:.*}", _handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with VeniceClient(api_key="k", base_url=f"http://127.0.0.1:{port}") as client:
            yield client
    finally:
        await runner.cleanup()


def _assert_probed_headers(headers: Any) -> None:
    assert headers is not None
    assert headers["cf-ray"] == "a6d890060d8cba49-DEN"
    assert headers["X-Venice-Deprecated-Replacement"] == "new-model"


@pytest.mark.asyncio
async def test_headers_are_none_before_the_first_chunk() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        assert stream.headers is None
        await stream.collect()
        _assert_probed_headers(stream.headers)


@pytest.mark.asyncio
async def test_collected_response_has_every_header_accessor() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        final = await stream.collect()

    assert final.request_id == "a6d890060d8cba49-DEN"
    assert final.balance_info is not None
    assert final.balance_info.usd == 24.57
    assert final.response_rate_limits is not None
    assert final.response_rate_limits.remaining_requests == 224
    info = final.deprecation_info
    assert info is not None
    assert info.deprecated is True
    assert info.replacement_model_id == "new-model"
    assert info.removes_at == datetime(2026, 12, 23, tzinfo=UTC)
    assert final.ignored_parameters == []


@pytest.mark.asyncio
async def test_collected_response_pickles_and_copies_with_its_headers() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        final = await stream.collect()

    for clone in (pickle.loads(pickle.dumps(final)), copy.deepcopy(final)):
        _assert_probed_headers(clone.headers)
        assert clone.ignored_parameters == []
    _assert_probed_headers(final.model_copy(deep=True).headers)


@pytest.mark.asyncio
async def test_headers_are_readable_mid_stream() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        async for _ in stream.text_deltas():
            _assert_probed_headers(stream.headers)
            break
        await stream.close()


@pytest.mark.asyncio
async def test_collect_with_deltas_final_response_has_headers() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        text = [delta async for delta in stream.collect_with_deltas()]

    assert text == ["hi"]
    assert stream.final_response is not None
    _assert_probed_headers(stream.final_response.headers)


@pytest.mark.asyncio
async def test_text_deltas_exposes_headers_on_the_stream() -> None:
    async with _client() as client:
        stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
        text = [delta async for delta in stream.text_deltas()]

    assert text == ["hi"]
    assert stream.final_response is None
    _assert_probed_headers(stream.headers)


@pytest.mark.asyncio
async def test_create_stream_true_exposes_headers() -> None:
    async with _client() as client:
        stream = await client.chat.completions.create(
            model="old-model", messages=MESSAGES, stream=True
        )
        assert isinstance(stream, Stream)
        chunks = [chunk async for chunk in stream]

    assert len(chunks) == 1
    _assert_probed_headers(stream.headers)


def test_stream_without_a_request_has_no_headers() -> None:
    async def empty() -> AsyncIterator[Any]:
        return
        yield

    assert ChatStream(empty(), client=None).headers is None  # type: ignore[arg-type]


@contextmanager
def _serve_in_thread() -> Iterator[str]:
    """A stdlib server on its own thread, independent of any event loop."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            for name, value in HEADERS.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(SSE)))
            self.end_headers()
            self.wfile.write(SSE)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_sync_client_stream_exposes_headers() -> None:
    with _serve_in_thread() as base_url:
        client = SyncVeniceClient(api_key="k", base_url=base_url)
        try:
            stream = client.chat.completions.stream(model="old-model", messages=MESSAGES)
            final = stream.collect()
            headers = stream.headers
        finally:
            client.close()

    _assert_probed_headers(headers)
    assert final.deprecation_info is not None
    assert final.deprecation_info.replacement_model_id == "new-model"


@pytest.mark.asyncio
async def test_responses_stream_exposes_headers() -> None:
    async with _client() as client:
        stream = await client.responses.create(model="old-model", input="hi", stream=True)
        assert isinstance(stream, Stream)
        assert stream.headers is None
        async for _ in stream:
            _assert_probed_headers(stream.headers)

    _assert_probed_headers(stream.headers)


@pytest.mark.asyncio
async def test_stream_warns_that_a_plain_stream_subclass_is_ignored() -> None:
    class Plain(Stream[Any]):
        pass

    async with _client() as client:
        with pytest.warns(UserWarning, match="stream_cls=Plain is ignored"):
            stream = await client.chat.completions.stream(
                model="old-model", messages=MESSAGES, stream_cls=Plain
            )
        assert type(stream) is ChatStream
        assert (await stream.collect()).choices[0].message.content == "hi"


@pytest.mark.asyncio
async def test_stream_without_stream_cls_does_not_warn() -> None:
    async with _client() as client:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            stream = await client.chat.completions.stream(model="old-model", messages=MESSAGES)
            assert (await stream.collect()).choices[0].message.content == "hi"
