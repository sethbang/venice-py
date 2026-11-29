"""``get_web3_token()`` against a local server.

Venice binds a web3 key request to a wallet: ``GET /api_keys/generate_web3_key``
takes ``address`` and ``apiKeyType`` as query parameters and returns a readable
``message`` to sign. A request without ``address`` gets a legacy token that
Venice stops accepting on 2026-12-26, so the SDK warns when that happens.
"""

from __future__ import annotations

import warnings
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web

from venice_ai import VeniceClient
from venice_ai.types.api import Web3TokenResponse

WALLET = "0xFEE16bC2E9aCe5712CCF4793A6085FBBCA745199"
MESSAGE = (
    "Venice API key request\n\nSign this only if you are creating a Venice inference "
    f"API key for this wallet.\n\nWallet: {WALLET}\nKey type: INFERENCE"
)


@asynccontextmanager
async def _serve(seen: list[dict[str, str]], reply: dict[str, Any]) -> AsyncIterator[str]:
    async def handler(request: web.Request) -> web.Response:
        seen.append(dict(request.query))
        return web.json_response(reply)

    app = web.Application()
    app.router.add_get("/api/v1/api_keys/generate_web3_key", handler)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}/api/v1"
    finally:
        await runner.cleanup()


def _client(base: str) -> VeniceClient:
    return VeniceClient(api_key="sk-test", base_url=base)


async def test_address_and_key_type_reach_the_query_string() -> None:
    seen: list[dict[str, str]] = []
    reply = {"success": True, "data": {"token": "t", "message": MESSAGE}}
    async with _serve(seen, reply) as base, _client(base) as client:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            result = await client.api_keys.get_web3_token(address=WALLET, apiKeyType="ADMIN")

    assert seen == [{"address": WALLET, "apiKeyType": "ADMIN"}]
    assert isinstance(result, Web3TokenResponse)
    assert result.data.message == MESSAGE
    assert result.data.token == "t"


async def test_address_alone_sends_no_key_type() -> None:
    seen: list[dict[str, str]] = []
    reply = {"success": True, "data": {"token": "t", "message": MESSAGE}}
    async with _serve(seen, reply) as base, _client(base) as client:
        await client.api_keys.get_web3_token(address=WALLET)

    assert seen == [{"address": WALLET}]


async def test_no_address_sends_no_query_warns_and_has_no_message() -> None:
    seen: list[dict[str, str]] = []
    reply = {"success": True, "data": {"token": "legacy"}}
    async with _serve(seen, reply) as base, _client(base) as client:
        with pytest.warns(FutureWarning, match="2026-12-26") as caught:
            result = await client.api_keys.get_web3_token()

    assert seen == [{}]
    assert result.data.message is None
    assert result.data.token == "legacy"
    # stacklevel points at the caller, not at the SDK
    assert caught[0].filename == __file__


async def test_inference_without_address_still_warns() -> None:
    seen: list[dict[str, str]] = []
    reply = {"success": True, "data": {"token": "legacy"}}
    async with _serve(seen, reply) as base, _client(base) as client:
        with pytest.warns(FutureWarning, match="address"):
            await client.api_keys.get_web3_token(apiKeyType="INFERENCE")

    assert seen == [{"apiKeyType": "INFERENCE"}]


async def test_admin_without_address_is_rejected_before_any_request() -> None:
    seen: list[dict[str, str]] = []
    async with _serve(seen, {}) as base, _client(base) as client:
        with pytest.raises(ValueError, match="ADMIN.*address"):
            await client.api_keys.get_web3_token(apiKeyType="ADMIN")

    assert seen == []
