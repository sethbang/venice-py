"""``queue_id`` alone identifies a video job; the API ignores ``model``."""

from __future__ import annotations

from typing import Any

import pytest
from aiohttp import web

from venice_ai import VeniceClient

ANSWERS: dict[str, dict[str, Any]] = {
    "retrieve": {
        "status": "PROCESSING",
        "average_execution_time": 1000,
        "execution_duration": 10,
    },
    "cancel": {"success": True},
}


@pytest.mark.parametrize("method", sorted(ANSWERS))
@pytest.mark.parametrize("given", [{}, {"model": "m"}])
async def test_model_is_sent_only_if_given(method: str, given: dict[str, str]) -> None:
    bodies: list[dict[str, Any]] = []

    async def handler(request: web.Request) -> web.Response:
        bodies.append(await request.json())
        return web.json_response(ANSWERS[method])

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with VeniceClient(api_key="k", base_url=f"http://127.0.0.1:{port}") as client:
            await getattr(client.video, method)(queue_id="q", **given)
    finally:
        await runner.cleanup()

    [body] = bodies
    assert {k: v for k, v in body.items() if k in ("model", "queue_id")} == {
        "queue_id": "q",
        **given,
    }
