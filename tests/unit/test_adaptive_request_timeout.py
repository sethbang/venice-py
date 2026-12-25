"""A request's timeout through a real adaptive rate limiter.

A real adaptive-rate-limiter scheduler (INTELLIGENT mode, in-memory backend),
configured the way ``VeniceClientFactory`` configures it, runs against a
loopback server.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web

from venice_ai import VeniceClient
from venice_ai._request_classifier import RequestClassifier
from venice_ai.core.config import VeniceAIConfig
from venice_ai.core.rate_limit_discovery import RateLimitDiscovery
from venice_ai.factory import AdaptiveSchedulerAdapter, _adaptive_scheduler_kwargs

pytest.importorskip("adaptive_rate_limiter")

from adaptive_rate_limiter.backends import MemoryBackend  # noqa: E402
from adaptive_rate_limiter.scheduler import (  # noqa: E402
    RateLimiterConfig,
    Scheduler,
    SchedulerMode,
    StateManager,
)

from venice_ai.provider.classifier_adapter import VeniceClassifierAdapter  # noqa: E402
from venice_ai.provider.venice_provider import VeniceProvider  # noqa: E402

MODEL = "stub-model"


@asynccontextmanager
async def _adaptive_client(config: VeniceAIConfig) -> AsyncIterator[tuple[VeniceClient, list[Any]]]:
    """A client on the adaptive scheduler, and the metadata of what it scheduled."""

    async def rate_limits(_request: web.Request) -> web.Response:
        limits = [{"apiModelId": MODEL, "rateLimits": [{"type": "RPM", "amount": 50}]}]
        return web.json_response({"data": {"rateLimits": limits}})

    async def chat(_request: web.Request) -> web.Response:
        reset = str(int((time.time() + 60) * 1000))
        headers = {
            "x-ratelimit-limit-requests": "50",
            "x-ratelimit-remaining-requests": "49",
            "x-ratelimit-reset-requests": reset,
        }
        return web.json_response({"id": "x", "choices": []}, headers=headers)

    app = web.Application()
    app.router.add_get("/api/v1/api_keys/rate_limits", rate_limits)
    app.router.add_post("/api/v1/chat/completions", chat)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

    client = VeniceClient(
        api_key="k", base_url=f"http://127.0.0.1:{port}/api/v1", timeout=config.http_client.timeout
    )
    discovery = RateLimitDiscovery(client=client, account_id="acct")
    provider = VeniceProvider(client=client, rate_limit_discovery=discovery)
    scheduler = Scheduler(
        client=client,
        config=RateLimiterConfig(
            mode=SchedulerMode.INTELLIGENT, **_adaptive_scheduler_kwargs(config)
        ),
        provider=provider,
        classifier=VeniceClassifierAdapter(
            classifier=RequestClassifier(rate_limit_discovery=discovery)
        ),
        state_manager=StateManager(backend=MemoryBackend(), provider=provider),
    )
    scheduled: list[Any] = []
    submit = scheduler.submit_request

    async def recording_submit(metadata: Any, request_func: Any) -> Any:
        scheduled.append(metadata)
        return await submit(metadata, request_func)

    scheduler.submit_request = recording_submit  # type: ignore[method-assign]
    client._inject_rate_limiter(AdaptiveSchedulerAdapter(scheduler))
    try:
        yield client, scheduled
    finally:
        await client.close()
        await runner.cleanup()


@pytest.mark.asyncio
async def test_a_timeout_above_300_seconds_reaches_the_api() -> None:
    async with _adaptive_client(VeniceAIConfig()) as (client, scheduled):
        await client.post(
            "chat/completions", json_data={"model": MODEL, "messages": []}, timeout=900
        )
    assert [metadata.timeout for metadata in scheduled] == [900]
