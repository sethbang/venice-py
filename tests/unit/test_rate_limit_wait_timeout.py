"""How long ``SimpleRateLimiter`` lets one call wait.

A ``timeout=`` given to the call limits all its waits together, whether its own
429, another call's or an exhausted limit causes them. Without one the limiter
gives the call's own 429s 60 seconds, whatever the client's timeout is, and waits
out everything else.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import aiohttp
import pytest
from aiohttp import web
from multidict import CIMultiDict

from venice_ai import VeniceClient
from venice_ai._queue_types import RequestMetadata, ResourceType
from venice_ai._request_classifier import RequestClassifier
from venice_ai.core.rate_limit_discovery import RateLimitDiscovery
from venice_ai.exceptions import APITimeoutError, RateLimitError, _make_status_error
from venice_ai.rate_limiting import SimpleRateLimiter, simple
from venice_ai.types.api.streaming import ChatCompletionChunk

BODY = {"model": "m"}
RETRY_AFTER = 1
LAST_CHUNK = {
    "id": "x",
    "object": "chat.completion.chunk",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
}


class _Recorder(SimpleRateLimiter):
    """The real limiter, noting the wait each request allows."""

    def __init__(self) -> None:
        super().__init__()
        self.allowed: list[float | None] = []
        self.from_caller: list[bool] = []

    async def submit_request(
        self,
        metadata: Any,
        request_func: Callable[[], Awaitable[Any]],
        error_factory: Callable[..., Exception] | None = None,
    ) -> Any:
        self.allowed.append(metadata.timeout)
        self.from_caller.append(metadata.timeout_from_caller)
        return await super().submit_request(metadata, request_func, error_factory)


@asynccontextmanager
async def _server(*, busy: bool = True) -> AsyncIterator[tuple[str, list[int]]]:
    """A server that answers with a 200, after one 429 if *busy*."""
    statuses: list[int] = []

    async def handler(request: web.Request) -> web.Response:
        body = await request.json()
        if busy and not statuses:
            statuses.append(429)
            return web.json_response(
                {"error": "slow down"}, status=429, headers={"Retry-After": str(RETRY_AFTER)}
            )
        statuses.append(200)
        if body.get("stream"):
            return web.Response(text=f"data: {json.dumps(LAST_CHUNK)}\n\ndata: [DONE]\n\n")
        return web.json_response({"ok": True})

    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}", statuses
    finally:
        await runner.cleanup()


@pytest.mark.parametrize("timeout", [0.5, aiohttp.ClientTimeout(total=0.5)])
async def test_a_wait_longer_than_the_call_timeout_is_refused(timeout: Any) -> None:
    server = _server()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=SimpleRateLimiter()) as client,
    ):
        with pytest.raises(RateLimitError):
            await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert statuses == [429]


async def test_the_client_timeout_does_not_limit_the_wait() -> None:
    server = _server()
    async with (
        server as (url, statuses),
        VeniceClient(
            api_key="k", base_url=url, timeout=0.5, rate_limiter=SimpleRateLimiter()
        ) as client,
    ):
        assert await client.post("chat/completions", json_data=BODY) == {"ok": True}
    assert statuses == [429, 200]


@pytest.mark.parametrize(
    ("timeout", "allowed"),
    [
        (900, 900.0),
        (aiohttp.ClientTimeout(total=None, sock_read=300), 300.0),
        (aiohttp.ClientTimeout(total=None, sock_read=5), 60.0),
        (0.05, 0.05),
        (0, 60.0),
        (-1, 60.0),
        (None, 60.0),
    ],
)
async def test_the_wait_a_call_allows(timeout: Any, allowed: float) -> None:
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, timeout=5, rate_limiter=limiter) as client,
    ):
        # The shortest one may end the request; the limiter was given it before that.
        with suppress(APITimeoutError):
            await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert limiter.allowed == [allowed]


async def test_a_call_timeout_that_is_also_the_clients_limits_the_wait() -> None:
    timeout = aiohttp.ClientTimeout(total=900)
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, timeout=timeout, rate_limiter=limiter) as client,
    ):
        await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert limiter.allowed == [900.0]
    assert limiter.from_caller == [True]


@pytest.mark.parametrize("client_kwargs", [{}, {"timeout": 5}])
async def test_the_default_stream_timeout_is_not_the_callers(client_kwargs: dict[str, Any]) -> None:
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter, **client_kwargs) as client,
    ):
        async for _ in client._stream_request(
            "POST", "chat/completions", json_data=BODY, cast_to=ChatCompletionChunk
        ):
            pass
    assert limiter.allowed == [60.0]
    assert limiter.from_caller == [False]


@pytest.mark.parametrize(("timeout", "allowed"), [(None, 60.0), (900, 900.0)])
@pytest.mark.parametrize("client_kwargs", [{}, {"timeout": 5}])
@pytest.mark.filterwarnings("ignore:.*attestation:UserWarning")
async def test_the_client_timeout_e2ee_fills_in_is_not_the_callers(
    client_kwargs: dict[str, Any], timeout: float | None, allowed: float
) -> None:
    """E2EE without ``stream`` sends a stream limited by the client's timeout."""
    ec = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ec")
    from venice_ai.tee import _crypto
    from venice_ai.tee._session import TeeSession

    session = TeeSession(
        session_private_key=_crypto.generate_session_keypair(),
        model_public_key_hex=_crypto.uncompressed_hex(
            ec.generate_private_key(ec.SECP256K1()).public_key()
        ),
        signing_algo="ecdsa",
        trust=None,
    )
    server = _server(busy=False)
    limiter = _Recorder()
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter, **client_kwargs) as client,
    ):
        client.tee.open_session = AsyncMock(return_value=session)  # type: ignore[method-assign]
        response = await client.chat.completions.create(
            model="e2ee-m",
            messages=[{"role": "user", "content": "hi"}],
            e2ee=True,
            timeout=timeout,
        )
    assert response.choices[0].finish_reason == "stop"
    assert limiter.allowed == [allowed]
    assert limiter.from_caller == [timeout is not None]


async def _hold_after_429(limiter: SimpleRateLimiter, seconds: float) -> None:
    await limiter.update_from_headers("m", {"retry-after": str(seconds)}, 429)


async def _hold_exhausted(limiter: SimpleRateLimiter, seconds: float) -> None:
    headers = {
        "x-ratelimit-limit-requests": "5",
        "x-ratelimit-remaining-requests": "0",
        "x-ratelimit-reset-requests": str(seconds),
    }
    await limiter.update_from_headers("m", headers)


async def _hold_everything(limiter: SimpleRateLimiter, seconds: float) -> None:
    limiter._global_block_until = simple.time.time() + seconds


class _Clock:
    """The limiter's clock, which only its own waits move."""

    def __init__(self) -> None:
        self.now = float(int(time.time()))
        self.waits: list[float] = []
        #: Called once, after the first wait.
        self.after_first_wait: Callable[[], Awaitable[None]] | None = None

    async def sleep(self, seconds: float) -> None:
        self.now += seconds
        self.waits.append(seconds)
        if self.after_first_wait is not None:
            hook, self.after_first_wait = self.after_first_wait, None
            await hook()


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    clock = _Clock()
    monkeypatch.setattr(simple, "time", SimpleNamespace(time=lambda: clock.now))
    monkeypatch.setattr(simple, "asyncio", SimpleNamespace(Lock=asyncio.Lock, sleep=clock.sleep))
    return clock


@pytest.mark.parametrize("hold", [_hold_after_429, _hold_exhausted, _hold_everything])
async def test_a_wait_the_call_did_not_cause_is_refused_when_too_long(
    clock: _Clock,
    hold: Callable[..., Awaitable[None]],
) -> None:
    server = _server(busy=False)
    limiter = SimpleRateLimiter()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await hold(limiter, 20)
        async with asyncio.timeout(2):
            with pytest.raises(RateLimitError, match=r"20\.0s.*5s") as refused:
                await client.post("chat/completions", json_data=BODY, timeout=5)
    assert statuses == []
    # Rounded up, so waiting this long is enough.
    assert refused.value.retry_after_seconds == 20


async def test_a_wait_is_refused_with_a_classifier_too() -> None:
    server = _server(busy=False)
    limiter = SimpleRateLimiter()
    limiter.classifier = RequestClassifier(RateLimitDiscovery())
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await _hold_after_429(limiter, 20)
        async with asyncio.timeout(2):
            with pytest.raises(RateLimitError, match="would exceed the 5s"):
                await client.post("chat/completions", json_data=BODY, timeout=5)
    assert statuses == []


async def test_a_wait_is_refused_if_the_classifier_ignores_the_timeout() -> None:
    server = _server(busy=False)
    metadata = RequestMetadata(request_id="r", model_id="m", resource_type=ResourceType.LLM)
    limiter = SimpleRateLimiter()
    limiter.classifier = SimpleNamespace(classify=AsyncMock(return_value=metadata))
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await _hold_after_429(limiter, 20)
        async with asyncio.timeout(2):
            with pytest.raises(RateLimitError, match="would exceed the 5s"):
                await client.post("chat/completions", json_data=BODY, timeout=5)
    assert statuses == []


async def test_a_classifiers_own_metadata_type_is_left_alone() -> None:
    server = _server(busy=False)
    metadata = SimpleNamespace(model_id="m", timeout=60.0)
    limiter = SimpleRateLimiter()
    limiter.classifier = SimpleNamespace(classify=AsyncMock(return_value=metadata))
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await client.post("chat/completions", json_data=BODY, timeout=5)
    assert metadata == SimpleNamespace(model_id="m", timeout=60.0)


async def test_a_short_refused_wait_does_not_read_as_no_wait() -> None:
    server = _server(busy=False)
    limiter = SimpleRateLimiter()
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await _hold_after_429(limiter, 0.5)
        with pytest.raises(RateLimitError) as refused:
            await client.post("chat/completions", json_data=BODY, timeout=0.1)
    assert refused.value.retry_after_seconds == 1


async def test_a_wait_that_fits_the_call_timeout_is_waited_out() -> None:
    server = _server(busy=False)
    limiter = SimpleRateLimiter()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await _hold_after_429(limiter, 0.1)
        await client.post("chat/completions", json_data=BODY, timeout=5)
    assert statuses == [200]


async def test_every_wait_of_a_call_counts(clock: _Clock) -> None:
    """The model is held again while the call waits: 0.1 s and then 4.99 s exceed 5 s."""
    server = _server(busy=False)
    limiter = SimpleRateLimiter()
    clock.after_first_wait = lambda: _hold_after_429(limiter, 4.99)
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        await _hold_after_429(limiter, 0.1)
        async with asyncio.timeout(2):
            with pytest.raises(RateLimitError, match="after 0.1s already waited"):
                await client.post("chat/completions", json_data=BODY, timeout=5)
    assert statuses == []


async def test_a_call_that_received_a_429_raises_that_one() -> None:
    """Its own 429 is waited out, but the model is then held for longer by another call."""
    server = _server()
    limiter = SimpleRateLimiter()
    async with (
        server as (url, statuses),
        VeniceClient(api_key="k", base_url=url, rate_limiter=limiter) as client,
    ):
        call = asyncio.create_task(client.post("chat/completions", json_data=BODY, timeout=5))
        async with asyncio.timeout(2):
            while limiter._model_states.get("m") is None or not (
                limiter._model_states["m"].consecutive_failures
            ):
                await asyncio.sleep(0.01)
        await asyncio.sleep(0.05)
        await _hold_after_429(limiter, 30)
        with pytest.raises(RateLimitError) as refused:
            await call
    assert statuses == [429]
    assert refused.value.status_code == 429
    assert refused.value.retry_after_seconds == RETRY_AFTER


async def _submit(limiter: SimpleRateLimiter, *retry_after: int, **metadata: Any) -> int:
    """Submit a request that gets a 429 for each *retry_after*, then a 200."""
    responses = [
        SimpleNamespace(status=429, headers=CIMultiDict({"retry-after": str(seconds)}))
        for seconds in retry_after
    ]
    responses.append(SimpleNamespace(status=200, headers={}))
    request = RequestMetadata(
        request_id="r", model_id="m", resource_type=ResourceType.LLM, **metadata
    )
    response = await limiter.submit_request(
        request, AsyncMock(side_effect=responses), _make_status_error
    )
    status: int = response.status
    return status


@pytest.mark.parametrize("hold", [_hold_after_429, _hold_exhausted, _hold_everything])
async def test_without_a_timeout_other_waits_have_no_limit(
    clock: _Clock, hold: Callable[..., Awaitable[None]]
) -> None:
    limiter = SimpleRateLimiter()
    await hold(limiter, 90)
    assert await _submit(limiter) == 200
    assert clock.waits == [90]


async def test_without_a_timeout_only_the_calls_own_429s_count(clock: _Clock) -> None:
    limiter = SimpleRateLimiter()
    clock.after_first_wait = lambda: _hold_after_429(limiter, 3)
    assert await _submit(limiter, 60) == 200
    assert clock.waits == [60, 3]

    clock.waits.clear()
    clock.after_first_wait = None
    await _hold_after_429(limiter, 3)
    assert await _submit(limiter, 60) == 200
    assert clock.waits == [3, 60]


async def test_without_a_timeout_the_calls_own_429s_share_60_seconds(clock: _Clock) -> None:
    with pytest.raises(RateLimitError):
        await _submit(SimpleRateLimiter(), 40, 21)
    assert clock.waits == [40]


async def test_a_timeout_limits_the_calls_own_429s_and_other_waits_together(
    clock: _Clock,
) -> None:
    limiter = SimpleRateLimiter()
    clock.after_first_wait = lambda: _hold_after_429(limiter, 3)
    with pytest.raises(RateLimitError) as refused:
        await _submit(limiter, 58, timeout=60.0, timeout_from_caller=True)
    assert clock.waits == [58]
    # The 429 the call received, with the server's own value.
    assert refused.value.retry_after_seconds == 58


async def test_a_wait_of_exactly_the_timeout_is_allowed(clock: _Clock) -> None:
    limiter = SimpleRateLimiter()
    clock.after_first_wait = lambda: _hold_after_429(limiter, 2)
    assert await _submit(limiter, 3, timeout=5.0, timeout_from_caller=True) == 200
    assert clock.waits == [3, 2]


async def test_running_out_of_retries_tells_how_long_to_wait(clock: _Clock) -> None:
    """The model is held by other calls each time, and no 429 is this call's own."""
    limiter = SimpleRateLimiter(max_retries=0)
    await _hold_after_429(limiter, 6.5)
    with pytest.raises(RateLimitError) as refused:
        await _submit(limiter)
    assert clock.waits == []
    # Rounded up, so waiting this long is enough.
    assert refused.value.retry_after_seconds == 7


@pytest.mark.parametrize("value", ["inf", "1e999", "-inf", "nan"])
@pytest.mark.parametrize("header", ["retry-after", "reset"])
async def test_a_header_without_a_finite_time_gives_the_usual_wait(
    clock: _Clock, header: str, value: str
) -> None:
    """The computed backoff for ``Retry-After``, and 60 s for a reset time."""
    limiter = SimpleRateLimiter(max_retries=0, min_backoff=2.0)
    if header == "retry-after":
        await limiter.update_from_headers("m", {"retry-after": value}, 429)
        shortest, longest = 1.8, 2.2  # The backoff varies by 10%.
    else:
        headers = {
            "x-ratelimit-limit-requests": "5",
            "x-ratelimit-remaining-requests": "0",
            "x-ratelimit-reset-requests": value,
            "x-ratelimit-reset-tokens": value,
        }
        await limiter.update_from_headers("m", headers)
        shortest = longest = 60
        state = await limiter.get_state("m")
        assert state is not None and state["tpm_reset"] == clock.now + 60
    can_proceed, wait = await limiter.acquire("m")
    assert not can_proceed
    assert shortest <= wait <= longest
    with pytest.raises(RateLimitError):
        await _submit(limiter)


@pytest.mark.parametrize("classified", [False, True])
@pytest.mark.parametrize(
    ("timeout", "from_caller"),
    [
        (60, True),
        (aiohttp.ClientTimeout(total=60), True),
        (None, False),
        # No total: the caller set no limit on the whole call.
        (0, False),
        (aiohttp.ClientTimeout(total=None, sock_read=300), False),
    ],
)
async def test_the_limiter_is_told_whether_the_caller_gave_a_timeout(
    timeout: Any, from_caller: bool, classified: bool
) -> None:
    server = _server(busy=False)
    limiter = _Recorder()
    if classified:
        limiter.classifier = RequestClassifier(RateLimitDiscovery())
    async with (
        server as (url, _),
        VeniceClient(api_key="k", base_url=url, timeout=60, rate_limiter=limiter) as client,
    ):
        await client.post("chat/completions", json_data=BODY, timeout=timeout)
    assert limiter.from_caller == [from_caller]
