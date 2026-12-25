"""One rate-limit discovery shared by several calls, some of which are cancelled."""

from __future__ import annotations

import asyncio
import gc
import logging
from typing import Any

import pytest

from venice_ai.core.rate_limit_discovery import RateLimitDiscovery
from venice_ai.exceptions import APIConnectionError

LIMITS = {
    "data": {"rateLimits": [{"apiModelId": "m", "rateLimits": [{"type": "RPM", "amount": 5000}]}]}
}


class _Client:
    """Answers each fetch when ``release`` is set, with ``error`` if there is one."""

    def __init__(self) -> None:
        self.release = asyncio.Event()
        self.error: Exception | None = None
        self.fetches = 0

    async def get(self, _path: str, **_kwargs: Any) -> Any:
        self.fetches += 1
        await self.release.wait()
        if self.error is not None:
            raise self.error
        return LIMITS


async def _start(client: _Client, count: int) -> list[asyncio.Task[str | None]]:
    """Calls that all need the limits of a model, the first of which fetches them."""
    discovery = RateLimitDiscovery(client=client, account_id="a")  # type: ignore[arg-type]
    calls = [asyncio.create_task(discovery.get_tier_for_model("m", "llm")) for _ in range(count)]
    async with asyncio.timeout(2):
        while not client.fetches:
            await asyncio.sleep(0)
    await asyncio.sleep(0)
    return calls


async def test_a_cancelled_waiting_call_is_cancelled_and_the_others_get_the_limits() -> None:
    client = _Client()
    calls = await _start(client, 4)
    calls[2].cancel()
    with pytest.raises(asyncio.CancelledError):
        await calls[2]
    client.release.set()
    async with asyncio.timeout(2):
        assert await asyncio.gather(calls[0], calls[1], calls[3]) == ["m"] * 3
    assert client.fetches == 1


async def test_limits_are_fetched_again_once_they_have_expired() -> None:
    client = _Client()
    client.release.set()
    discovery = RateLimitDiscovery(client=client, account_id="a", cache_duration=0)  # type: ignore[arg-type]
    for fetches in (1, 2):
        async with asyncio.timeout(2):
            assert await discovery.get_tier_for_model("m", "llm") == "m"
        assert client.fetches == fetches


async def test_cancelling_calls_does_not_restart_the_fetch_for_the_others() -> None:
    client = _Client()
    calls = await _start(client, 5)
    for call in calls[:4]:
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
    client.release.set()
    async with asyncio.timeout(2):
        assert await calls[4] == "m"
    assert client.fetches == 1


async def test_the_fetch_ends_with_the_last_call_that_needs_it() -> None:
    client = _Client()
    before = asyncio.all_tasks()
    discovery = RateLimitDiscovery(client=client, account_id="a")  # type: ignore[arg-type]
    calls = [asyncio.create_task(discovery.discover_tiers()) for _ in range(2)]
    async with asyncio.timeout(2):
        while not client.fetches:
            await asyncio.sleep(0)
        for call in calls:
            call.cancel()
        await asyncio.wait(calls)
        # A new call does not join the fetch that is ending.
        new = asyncio.create_task(discovery.discover_tiers())
        while asyncio.all_tasks() - before - {new} and client.fetches < 2:
            await asyncio.sleep(0)
        await asyncio.sleep(0.01)
        assert len(asyncio.all_tasks() - before) == 2  # The new call and its fetch
        client.release.set()
        assert "m" in await new
    assert client.fetches == 2
    assert asyncio.all_tasks() == before


async def test_a_waiting_call_cancelled_together_with_the_fetching_one_is_cancelled() -> None:
    client = _Client()
    calls = await _start(client, 3)
    calls[0].cancel()
    calls[1].cancel()
    client.release.set()
    async with asyncio.timeout(2):
        results = await asyncio.gather(*calls, return_exceptions=True)
    assert [type(result) for result in results[:2]] == [asyncio.CancelledError] * 2
    assert results[2] == "m"


async def test_a_failed_fetch_fails_the_waiting_calls_too() -> None:
    client = _Client()
    client.error = APIConnectionError("no route")
    calls = await _start(client, 3)
    client.release.set()
    async with asyncio.timeout(2):
        results = await asyncio.gather(*calls, return_exceptions=True)
    assert [type(result) for result in results] == [APIConnectionError] * 3
    assert client.fetches == 1


async def test_a_failed_fetch_nobody_waits_for_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _Client()
    client.error = APIConnectionError("no route")
    client.release.set()
    with caplog.at_level(logging.WARNING):
        [call] = await _start(client, 1)
        with pytest.raises(APIConnectionError):
            await call
        del call
        client.error = None  # Its traceback refers to the fetch
        gc.collect()
    assert "never retrieved" not in caplog.text
