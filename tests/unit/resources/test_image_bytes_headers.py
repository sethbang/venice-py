"""Binary image responses keep their HTTP headers.

Image methods that return raw bytes return :class:`ImageBytes`, a ``bytes``
subclass that also exposes the response headers, so a caller of
``create(return_binary=True)`` can see that an image was blacked out
(``x-venice-is-content-violation``) or that variants were refused
(``x-venice-content-violation-count``). The tests drive the real call paths,
JSON and multipart, through aiohttp against a loopback server.
"""

from __future__ import annotations

import copy
import pickle
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from aiohttp import web

from venice_ai import ImageBytes, VeniceClient

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
HEADERS = {
    "Content-Type": "image/png",
    "CF-RAY": "abc-DEN",
    "x-venice-is-content-violation": "true",
    "x-venice-content-violation-count": "2",
    "x-venice-balance-usd": "12.5",
}


async def _handler(request: web.Request) -> web.Response:
    await request.read()
    return web.Response(body=PNG, headers=HEADERS)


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


def _assert_headers(image: bytes) -> None:
    assert isinstance(image, ImageBytes)
    assert image == PNG
    assert image.request_id == "abc-DEN"
    assert image.content_safety_info is not None
    assert image.content_safety_info.is_content_violation is True
    assert image.content_policy_violation_count == 2
    assert image.balance_info is not None
    assert image.balance_info.usd == 12.5


@pytest.mark.asyncio
async def test_create_return_binary_keeps_headers() -> None:
    async with _client() as client:
        image = await client.image.create(model="test-model", prompt="a cat", return_binary=True)
    _assert_headers(image)


@pytest.mark.asyncio
async def test_multipart_upscale_keeps_headers() -> None:
    async with _client() as client:
        image = await client.image.upscale(image=PNG, scale=2)
    _assert_headers(image)


@pytest.mark.asyncio
async def test_json_background_remove_keeps_headers() -> None:
    async with _client() as client:
        image = await client.image.background_remove(image_url="https://example.com/cat.png")
    _assert_headers(image)


def test_image_bytes_behaves_like_bytes() -> None:
    image = ImageBytes(PNG)
    assert isinstance(image, bytes)
    assert image == PNG
    assert hash(image) == hash(PNG)
    assert image.headers is None
    assert image.content_safety_info is None
    assert image.content_policy_violation_count is None


class _Response:
    headers = HEADERS


def test_pickle_and_copy_keep_the_headers() -> None:
    image = ImageBytes._with_response(PNG, _Response())
    for clone in (pickle.loads(pickle.dumps(image)), copy.copy(image), copy.deepcopy(image)):
        _assert_headers(clone)


def test_slicing_gives_plain_bytes() -> None:
    assert type(ImageBytes._with_response(PNG, _Response())[:4]) is bytes


def test_image_keeps_only_a_header_copy_not_the_response() -> None:
    response = _Response()
    image = ImageBytes._with_response(PNG, response)
    assert image._response is not response
    assert not hasattr(image._response, "_body")


def test_response_without_copyable_headers_gives_no_headers() -> None:
    image = ImageBytes._with_response(PNG, object())
    assert image == PNG
    assert image.headers is None


def test_unparseable_violation_count_is_none() -> None:
    class _BadCount:
        headers = {"x-venice-content-violation-count": "many"}

    assert ImageBytes._with_response(PNG, _BadCount()).content_policy_violation_count is None


def test_sync_client_returns_image_bytes_with_headers() -> None:
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from typing import Any

    from venice_ai import SyncVeniceClient

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            for name, value in HEADERS.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(PNG)))
            self.end_headers()
            self.wfile.write(PNG)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    client = SyncVeniceClient(api_key="k", base_url=f"http://127.0.0.1:{server.server_address[1]}")
    try:
        image = client.image.create(model="test-model", prompt="a cat", return_binary=True)
    finally:
        client.close()
        server.shutdown()
        server.server_close()
        thread.join()
    _assert_headers(image)
