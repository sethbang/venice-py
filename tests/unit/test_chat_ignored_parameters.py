"""``ChatCompletionResponse.ignored_parameters`` and the unknown-parameters headers.

Venice ignores top-level chat parameters it does not recognize and names them in
the ``x-venice-ignored-parameters`` response header; a request header
``x-venice-unknown-parameters: reject`` makes it answer 400 instead. The tests
drive the real SDK call path through aiohttp against a loopback server.
"""

from __future__ import annotations

import json
import threading
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest
from aiohttp import web
from multidict import CIMultiDict, CIMultiDictProxy

from venice_ai import SyncVeniceClient, VeniceClient
from venice_ai.types.api.chat import ChatCompletionResponse

BODY = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "hi"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
MESSAGES = [{"role": "user", "content": "hi"}]


def _response_with(headers: dict[str, str] | None) -> ChatCompletionResponse:
    response = ChatCompletionResponse.model_validate(BODY)
    if headers is not None:
        response._response = SimpleNamespace(headers=CIMultiDictProxy(CIMultiDict(headers)))
    return response


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("logit_bias", ["logit_bias"]),
        ("logit_bias, service_tier", ["logit_bias", "service_tier"]),
        (" a ,b,, c ", ["a", "b", "c"]),
        ("", []),
    ],
)
def test_parses_header(raw: str, expected: list[str]) -> None:
    assert _response_with({"x-venice-ignored-parameters": raw}).ignored_parameters == expected


@pytest.mark.parametrize(
    "name",
    ["x-venice-ignored-parameters", "X-Venice-Ignored-Parameters", "X-VENICE-IGNORED-PARAMETERS"],
)
def test_reads_any_casing(name: str) -> None:
    assert _response_with({name: "zz"}).ignored_parameters == ["zz"]


def test_empty_list_when_header_absent() -> None:
    assert _response_with({"x-venice-version": "1"}).ignored_parameters == []


def test_none_without_response_headers() -> None:
    assert _response_with(None).ignored_parameters is None


def test_not_part_of_serialized_response() -> None:
    dumped = _response_with({"x-venice-ignored-parameters": "zz"}).model_dump()
    assert "ignored_parameters" not in dumped


@asynccontextmanager
async def _serve(
    handler: Callable[[web.Request], Awaitable[web.StreamResponse]],
) -> AsyncIterator[str]:
    app = web.Application()
    app.router.add_route("POST", "/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await runner.cleanup()


def _json_handler(
    seen: list[dict[str, Any]], ignored: list[str]
) -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
    """Answer with ``BODY`` and one ``x-venice-ignored-parameters`` line per entry."""

    async def handler(request: web.Request) -> web.StreamResponse:
        seen.append({"headers": dict(request.headers), "body": await request.json()})
        headers: CIMultiDict[str] = CIMultiDict()
        for line in ignored:
            headers.add("x-venice-ignored-parameters", line)
        return web.Response(text=json.dumps(BODY), content_type="application/json", headers=headers)

    return handler


@pytest.mark.asyncio
async def test_unknown_kwarg_is_sent_and_reported_back() -> None:
    seen: list[dict[str, Any]] = []
    async with (
        _serve(_json_handler(seen, ["temprature"])) as base_url,
        VeniceClient(api_key="k", base_url=base_url) as client,
    ):
        response = await client.chat.completions.create(
            model="test-model", messages=MESSAGES, temprature=0.5
        )

    assert seen[0]["body"]["temprature"] == 0.5
    assert isinstance(response, ChatCompletionResponse)
    assert response.ignored_parameters == ["temprature"]


@pytest.mark.asyncio
async def test_client_headers_carry_unknown_parameters_mode() -> None:
    seen: list[dict[str, Any]] = []
    async with (
        _serve(_json_handler(seen, [])) as base_url,
        VeniceClient(
            api_key="k",
            base_url=base_url,
            headers={"x-venice-unknown-parameters": "reject"},
        ) as client,
    ):
        response = await client.chat.completions.create(model="test-model", messages=MESSAGES)

    sent = {k.lower(): v for k, v in seen[0]["headers"].items()}
    assert sent["x-venice-unknown-parameters"] == "reject"
    assert isinstance(response, ChatCompletionResponse)
    assert response.ignored_parameters == []


CHUNK = {
    "id": "chatcmpl-1",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "test-model",
    "choices": [
        {"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}
    ],
}


def _stream_handler(
    seen: list[dict[str, str]],
) -> Callable[[web.Request], Awaitable[web.StreamResponse]]:
    async def handler(request: web.Request) -> web.StreamResponse:
        seen.append(dict(request.headers))
        response = web.StreamResponse(
            headers={
                "Content-Type": "text/event-stream",
                "x-venice-ignored-parameters": "temprature",
            }
        )
        await response.prepare(request)
        await response.write(f"data: {json.dumps(CHUNK)}\n\n".encode())
        await response.write(b"data: [DONE]\n\n")
        await response.write_eof()
        return response

    return handler


@pytest.mark.asyncio
async def test_streaming_carries_mode_header_and_final_response_has_no_headers() -> None:
    # The E2EE path assembles its response through the same ChatStream.collect().
    seen: list[dict[str, str]] = []
    async with (
        _serve(_stream_handler(seen)) as base_url,
        VeniceClient(
            api_key="k",
            base_url=base_url,
            headers={"x-venice-unknown-parameters": "reject"},
        ) as client,
    ):
        stream = await client.chat.completions.stream(model="test-model", messages=MESSAGES)
        collected = await stream.collect()

    sent = {k.lower(): v for k, v in seen[0].items()}
    assert sent["x-venice-unknown-parameters"] == "reject"
    assert collected.choices[0].message.content == "hi"
    assert collected.ignored_parameters is None
    assert stream.final_response is not None
    assert stream.final_response.ignored_parameters is None
    assert stream.final_response.headers is None
    assert stream.final_response.balance_info is None


@pytest.mark.asyncio
async def test_header_split_across_lines_keeps_every_name() -> None:
    seen: list[dict[str, Any]] = []
    async with (
        _serve(_json_handler(seen, ["a, b", "c"])) as base_url,
        VeniceClient(api_key="k", base_url=base_url) as client,
    ):
        response = await client.chat.completions.create(model="test-model", messages=MESSAGES)

    assert isinstance(response, ChatCompletionResponse)
    assert response.ignored_parameters == ["a", "b", "c"]


@contextmanager
def _serve_in_thread() -> Iterator[str]:
    """A stdlib server on its own thread, independent of any event loop."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            payload = json.dumps(BODY).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("x-venice-ignored-parameters", "temprature")
            self.end_headers()
            self.wfile.write(payload)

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


def test_sync_client_reports_ignored_parameters() -> None:
    with _serve_in_thread() as base_url:
        client = SyncVeniceClient(api_key="k", base_url=base_url)
        try:
            response = client.chat.completions.create(
                model="test-model", messages=MESSAGES, temprature=0.5
            )
        finally:
            client.close()

    assert isinstance(response, ChatCompletionResponse)
    assert response.ignored_parameters == ["temprature"]
