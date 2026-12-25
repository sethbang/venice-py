"""A lookup of the rate limits that another event loop left unfinished."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import Any

import pytest

from venice_ai.core.rate_limit_discovery import RateLimitDiscovery


class _Client:
    """A client whose rate-limit lookup never ends."""

    def __init__(self) -> None:
        self.fetches = 0

    async def get(self, _path: str, **_kwargs: Any) -> Any:
        self.fetches += 1
        await asyncio.Event().wait()


def test_a_lookup_left_on_another_event_loop_raises_instead_of_hanging() -> None:
    client = _Client()
    discovery = RateLimitDiscovery(client=client, account_id="a")  # type: ignore[arg-type]
    loop = asyncio.new_event_loop()
    try:
        abandoned = loop.create_task(discovery.discover_tiers())
        while not client.fetches:
            loop.run_until_complete(asyncio.sleep(0))

        with pytest.raises(RuntimeError, match="different event loop"):
            asyncio.run(asyncio.wait_for(discovery.discover_tiers(), 1))

        abandoned.cancel()
        with suppress(asyncio.CancelledError):
            loop.run_until_complete(abandoned)
    finally:
        loop.close()
    assert client.fetches == 1
