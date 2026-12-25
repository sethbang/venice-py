"""``timeout=`` on the slow media, embedding and tool endpoints limits one request.

The server never answers a POST, so only a timeout ends a call. The client's
own limit is longer, and ends a call whose ``timeout=`` had no effect.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import pytest
from aiohttp import web

from venice_ai import VeniceClient
from venice_ai.exceptions import APITimeoutError
from venice_ai.types.api import NoulQuestion

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
QUESTION = NoulQuestion(instructions="Is it ok?")

Call = Callable[[VeniceClient, float], Awaitable[Any]]


async def _image_job(client: VeniceClient, timeout: float) -> Any:
    job = await client.image.submit(model="m", prompt="p", timeout=timeout)
    return await job.wait()


CALLS: dict[str, tuple[str, Call]] = {
    "audio.transcribe": (
        "audio/transcriptions",
        lambda c, t: c.audio.transcribe(model="m", file=b"RIFF0000WAVE", timeout=t),
    ),
    "audio.create_voice": (
        "audio/voices",
        lambda c, t: c.audio.create_voice(file=b"RIFF0000WAVE", timeout=t),
    ),
    "image.submit": ("image/generate", _image_job),
    "image.multi_edit": (
        "image/multi-edit",
        lambda c, t: c.image.multi_edit(model="m", images=[PNG], prompt="p", timeout=t),
    ),
    "image.background_remove[file]": (
        "image/background-remove",
        lambda c, t: c.image.background_remove(image=PNG, timeout=t),
    ),
    "image.background_remove[url]": (
        "image/background-remove",
        lambda c, t: c.image.background_remove(image_url="https://example.com/a.png", timeout=t),
    ),
    "image.background_remove[base64]": (
        "image/background-remove",
        lambda c, t: c.image.background_remove(
            image="data:image/png;base64,iVBORw0KGgo=", timeout=t
        ),
    ),
    "image.simple_generate": (
        "images/generations",
        lambda c, t: c.image.simple_generate(model="m", prompt="p", timeout=t),
    ),
    "embeddings.create": (
        "embeddings",
        lambda c, t: c.embeddings.create(model="m", input="x", timeout=t),
    ),
    "decisions.create": (
        "decisions",
        lambda c, t: c.decisions.create(model="m", state="x", questions={"q": QUESTION}, timeout=t),
    ),
    "augment.scrape": (
        "augment/scrape",
        lambda c, t: c.augment.scrape(url="https://example.com", timeout=t),
    ),
    "augment.search": ("augment/search", lambda c, t: c.augment.search(query="q", timeout=t)),
    "augment.parse_text": (
        "augment/text-parser",
        lambda c, t: c.augment.parse_text(file=b"hello", filename="a.txt", timeout=t),
    ),
    "video.submit": (
        "video/queue",
        lambda c, t: c.video.submit(model="m", prompt="p", duration_seconds=5, timeout=t),
    ),
    "video.run": (
        "video/queue",
        lambda c, t: c.video.run(model="m", prompt="p", duration_seconds=5, timeout=t),
    ),
    "video.upgrade_draft": (
        "video/queue",
        lambda c, t: c.video.upgrade_draft(
            model="m", draft_task_id="d", prompt="p", duration_seconds=5, timeout=t
        ),
    ),
    "video.transcribe[json]": (
        "video/transcriptions",
        lambda c, t: c.video.transcribe("https://example.com/v", timeout=t),
    ),
    "video.transcribe[text]": (
        "video/transcriptions",
        lambda c, t: c.video.transcribe("https://example.com/v", response_format="text", timeout=t),
    ),
    "music.submit": ("audio/queue", lambda c, t: c.music.submit(model="m", prompt="p", timeout=t)),
    "music.run": ("audio/queue", lambda c, t: c.music.run(model="m", prompt="p", timeout=t)),
}


@asynccontextmanager
async def _client(sent: list[tuple[str, bytes]]) -> AsyncIterator[VeniceClient]:
    release = asyncio.Event()

    async def never_answers(request: web.Request) -> web.Response:
        sent.append((request.path.lstrip("/"), await request.read()))
        await release.wait()
        return web.json_response({})

    async def empty_list(_request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": []})

    app = web.Application()
    app.router.add_post("/{tail:.*}", never_answers)
    app.router.add_get("/{tail:.*}", empty_list)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with VeniceClient(
            api_key="k", base_url=f"http://127.0.0.1:{port}", timeout=3.0
        ) as client:
            yield client
    finally:
        release.set()
        await runner.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize(("path", "call"), CALLS.values(), ids=CALLS.keys())
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
async def test_timeout_limits_the_request(path: str, call: Call) -> None:
    sent: list[tuple[str, bytes]] = []
    loop = asyncio.get_running_loop()
    async with _client(sent) as client:
        start = loop.time()
        with pytest.raises(APITimeoutError):
            await call(client, 0.2)
        elapsed = loop.time() - start

    assert elapsed < 2.0
    [(sent_path, body)] = sent
    assert sent_path.endswith(path)
    assert b"timeout" not in body
