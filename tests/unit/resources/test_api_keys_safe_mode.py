"""API key ``safeMode``, against a local server.

``safeMode`` can only be set when a key is created, so the two create requests
take it and the update request rejects it. When omitted it must stay off the
wire so the server default applies. Image requests that omit ``safe_mode``
defer to the key's setting, so the request models must not send a default.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web
from pydantic import ValidationError

from venice_ai import VeniceClient
from venice_ai.types.api import CreateApiKeyRequest, Web3CreateApiKeyRequest
from venice_ai.types.api.api_keys import ApiKey, CreatedApiKey
from venice_ai.types.api.requests.api_keys import UpdateApiKeyRequest
from venice_ai.types.api.requests.images import (
    ImageEditRequest,
    ImageGenerationRequest,
    ImageMultiEditRequest,
)

KEY_ID = "e28e82dc-9df2-4b47-b726-d0a222ef2ab5"

_CREATED: dict[str, Any] = {
    "id": KEY_ID,
    "apiKey": "vn_secret",
    "apiKeyType": "INFERENCE",
    "description": "k",
    "expiresAt": None,
    "consumptionLimit": {},
}


@asynccontextmanager
async def _serve(seen: list[bytes]) -> AsyncIterator[str]:
    async def handler(request: web.Request) -> web.Response:
        seen.append(await request.read())
        return web.json_response({"success": True, "data": {**_CREATED, "safeMode": True}})

    app = web.Application()
    app.router.add_route("POST", "/api/v1/api_keys", handler)
    app.router.add_route("POST", "/api/v1/api_keys/generate_web3_key", handler)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}/api/v1"
    finally:
        await runner.cleanup()


def _body(raw: bytes) -> dict[str, Any]:
    parsed = json.loads(raw)
    assert isinstance(parsed, dict)
    return parsed


async def test_create_sends_safe_mode_only_when_given() -> None:
    seen: list[bytes] = []
    async with (
        _serve(seen) as base,
        VeniceClient(api_key="sk-test", base_url=base) as client,
    ):
        await client.api_keys.create(
            api_key_request=CreateApiKeyRequest(apiKeyType="INFERENCE", description="k")
        )
        created = await client.api_keys.create(
            api_key_request=CreateApiKeyRequest(
                apiKeyType="INFERENCE", description="k", safeMode=False
            )
        )

    assert b"safeMode" not in seen[0]
    assert _body(seen[1])["safeMode"] is False
    assert created.safeMode is True


async def test_web3_create_sends_safe_mode_only_when_given() -> None:
    seen: list[bytes] = []
    common: dict[str, Any] = {
        "apiKeyType": "INFERENCE",
        "address": "0xabc",
        "signature": "0xsig",
        "token": "t",
    }
    async with (
        _serve(seen) as base,
        VeniceClient(api_key="sk-test", base_url=base) as client,
    ):
        await client.api_keys.create_web3_key(web3_key_request=Web3CreateApiKeyRequest(**common))
        response = await client.api_keys.create_web3_key(
            web3_key_request=Web3CreateApiKeyRequest(**common, safeMode=True)
        )

    assert b"safeMode" not in seen[0]
    assert _body(seen[1])["safeMode"] is True
    assert response.data.safeMode is True


def test_update_rejects_safe_mode() -> None:
    with pytest.raises(ValidationError):
        UpdateApiKeyRequest(id=KEY_ID, safeMode=True)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    "build",
    [
        lambda **kw: CreateApiKeyRequest(apiKeyType="INFERENCE", description="k", **kw),
        lambda **kw: Web3CreateApiKeyRequest(
            apiKeyType="INFERENCE", address="0xabc", signature="0xsig", token="t", **kw
        ),
    ],
    ids=["create", "web3"],
)
def test_snake_case_spelling_is_rejected(build: Any) -> None:
    with pytest.raises(ValidationError):
        build(safe_mode=True)


def test_response_models_parse_with_and_without_safe_mode() -> None:
    base_key = {"id": KEY_ID, "apiKeyType": "INFERENCE", "description": "k", "last6Chars": "abc"}
    assert ApiKey.model_validate(base_key).safeMode is None
    assert ApiKey.model_validate({**base_key, "safeMode": False}).safeMode is False
    assert CreatedApiKey.model_validate(_CREATED).safeMode is None
    assert CreatedApiKey.model_validate({**_CREATED, "safeMode": True}).safeMode is True


@pytest.mark.parametrize(
    "request_model",
    [
        ImageGenerationRequest(model="m", prompt="p"),
        ImageEditRequest(prompt="p", image="https://example.com/a.png"),
        ImageMultiEditRequest(prompt="p", images=["https://example.com/a.png"]),
    ],
    ids=["generate", "edit", "multi-edit"],
)
def test_image_requests_leave_safe_mode_to_the_key(request_model: Any) -> None:
    assert request_model.safe_mode is None
    assert "safe_mode" not in request_model.model_dump(exclude_none=True)


class _Sent(Exception):
    """Raised by the fake transport once the outgoing body is captured."""


def _image_resource(sent: list[dict[str, Any]]) -> Any:
    from unittest.mock import AsyncMock, Mock

    from venice_ai.resources.image import Image

    def capture(*_args: Any, json_data: dict[str, Any], **_kwargs: Any) -> None:
        sent.append(json_data)
        raise _Sent

    client = Mock()
    client.post = AsyncMock(side_effect=capture)
    image = Image(client)
    client.image = image
    return image


@pytest.mark.parametrize("safe_mode", [None, True, False], ids=["unset", "on", "off"])
async def test_image_create_sends_safe_mode_only_when_given(safe_mode: bool | None) -> None:
    sent: list[dict[str, Any]] = []
    image = _image_resource(sent)
    kwargs: dict[str, Any] = {} if safe_mode is None else {"safe_mode": safe_mode}
    with pytest.raises(_Sent):
        await image.create(model="m", prompt="p", **kwargs)
    with pytest.raises(_Sent):
        job = await image.submit(model="m", prompt="p", **kwargs)
        await job.wait()

    for body in sent:
        assert body.get("safe_mode") is safe_mode
        assert ("safe_mode" in body) is (safe_mode is not None)
    assert len(sent) == 2
