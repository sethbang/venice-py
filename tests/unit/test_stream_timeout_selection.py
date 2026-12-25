"""Which clients get the default stream timeout, and what it is."""

from __future__ import annotations

from typing import Any

import aiohttp
import pytest

from venice_ai import SyncVeniceClient, VeniceClient
from venice_ai.core.config import HttpClientConfig, VeniceAIConfig
from venice_ai.factory import VeniceClientFactory
from venice_ai.presets.production import create_production_config_conservative
from venice_ai.types.api.streaming import ChatCompletionChunk

STREAM_DEFAULT = aiohttp.ClientTimeout(total=None, connect=5.0, sock_read=120.0)


async def _timeout_sent(client: VeniceClient) -> aiohttp.ClientTimeout:
    """The timeout a stream with no ``timeout=`` is sent with."""
    sent: list[Any] = []

    async def record(_session: Any, kwargs: dict[str, Any]) -> Any:
        sent.append(kwargs["timeout"])
        raise LookupError("not sent")

    client._send = record  # type: ignore[method-assign]
    async with client:
        with pytest.raises(LookupError, match="not sent"):
            async for _ in client._stream_request(
                "POST", "chat/completions", json_data={"model": "m"}, cast_to=ChatCompletionChunk
            ):
                pass
    [timeout] = sent
    assert isinstance(timeout, aiohttp.ClientTimeout)
    return timeout


@pytest.mark.asyncio
async def test_a_client_nobody_gave_a_timeout() -> None:
    assert await _timeout_sent(VeniceClient(api_key="k")) == STREAM_DEFAULT


@pytest.mark.asyncio
async def test_a_config_without_a_timeout() -> None:
    config = VeniceAIConfig(api_key="k", http_client=HttpClientConfig(max_connections=5))
    assert await _timeout_sent(VeniceClient(config=config)) == STREAM_DEFAULT


def test_the_sync_client() -> None:
    with SyncVeniceClient(api_key="k") as client:
        assert client._run(_timeout_sent(client._async_client)) == STREAM_DEFAULT


@pytest.mark.asyncio
async def test_a_client_timeout_applies_to_streams() -> None:
    assert (await _timeout_sent(VeniceClient(api_key="k", timeout=120))).total == 120


@pytest.mark.asyncio
async def test_a_preset_timeout_applies_to_streams() -> None:
    config = create_production_config_conservative(redis_url="redis://redis.invalid:6379")
    assert (await _timeout_sent(VeniceClient(config=config, api_key="k"))).total == 60


@pytest.mark.asyncio
async def test_a_factory_client_keeps_its_config_timeout() -> None:
    config = VeniceAIConfig.create_minimal_config(api_key="k")
    client = VeniceClientFactory.create_client(config, api_key="k")
    assert (await _timeout_sent(client)).total == 30
