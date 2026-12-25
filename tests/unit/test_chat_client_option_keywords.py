"""Client options passed to a chat call by mistake are not sent to the API."""

from __future__ import annotations

import warnings
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from venice_ai.resources.chat.completions import ChatCompletions

MESSAGES = [{"role": "user", "content": "hi"}]


async def _sent_body(**kwargs: Any) -> dict[str, Any]:
    client = MagicMock()
    client.post = AsyncMock()
    await ChatCompletions(client).create(model="m", messages=MESSAGES, **kwargs)
    body: dict[str, Any] = client.post.call_args.kwargs["json_data"]
    return body


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("name", "value", "hint"),
    [
        ("request_timeout", 5.0, "timeout="),
        ("max_retries", 3, r"VeniceClient\(max_retries="),
        ("extra_body", {"z": 1}, "keyword arguments"),
        ("headers", {"a": "b"}, r"VeniceClient\(headers="),
        ("extra_headers", {"a": "b"}, r"VeniceClient\(headers="),
        ("extra_query", {"a": "b"}, "not supported"),
    ],
)
async def test_a_client_option_warns_and_is_not_sent(name: str, value: Any, hint: str) -> None:
    with pytest.warns(UserWarning, match=f"{name}= .*{hint}") as caught:
        body = await _sent_body(**{name: value})
    assert name not in body
    assert body["model"] == "m"
    assert len(caught) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["create", "stream"])
async def test_a_stream_drops_client_options(method: str) -> None:
    client = MagicMock()
    kwargs: dict[str, Any] = {"stream": True} if method == "create" else {}
    with pytest.warns(UserWarning, match="extra_headers= is not a chat completion parameter"):
        await getattr(ChatCompletions(client), method)(
            model="m", messages=MESSAGES, extra_headers={"a": "b"}, **kwargs
        )
    body = client._stream_request.call_args.kwargs["json_data"]
    assert body["model"] == "m"
    assert "extra_headers" not in body


@pytest.mark.asyncio
async def test_none_is_dropped_without_a_warning() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert "extra_headers" not in await _sent_body(extra_headers=None)


@pytest.mark.asyncio
async def test_other_unknown_keywords_are_still_sent() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        body = await _sent_body(brand_new_parameter=1)
    assert body["brand_new_parameter"] == 1
