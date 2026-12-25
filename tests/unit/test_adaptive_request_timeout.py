"""Timeouts and cancellation through a real adaptive rate limiter.

A real adaptive-rate-limiter scheduler (INTELLIGENT mode, in-memory backend),
configured the way ``VeniceClientFactory`` configures it, runs against a
loopback server.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, suppress
from typing import Any

import aiohttp
import pytest
from aiohttp import web

from venice_ai import VeniceClient, _constants
from venice_ai._limited_send import FinishingSends
from venice_ai._request_classifier import RequestClassifier
from venice_ai.core.config import SchedulerConfig, VeniceAIConfig
from venice_ai.core.rate_limit_discovery import RateLimitDiscovery
from venice_ai.exceptions import APITimeoutError
from venice_ai.factory import AdaptiveSchedulerAdapter, _adaptive_scheduler_kwargs
from venice_ai.types.api.streaming import ChatCompletionChunk

pytest.importorskip("adaptive_rate_limiter")

from adaptive_rate_limiter.backends import MemoryBackend  # noqa: E402
from adaptive_rate_limiter.exceptions import RateLimiterError  # noqa: E402
from adaptive_rate_limiter.scheduler import (  # noqa: E402
    RateLimiterConfig,
    Scheduler,
    SchedulerMode,
    StateManager,
)

from venice_ai.provider.classifier_adapter import VeniceClassifierAdapter  # noqa: E402
from venice_ai.provider.venice_provider import VeniceProvider  # noqa: E402

MODEL = "stub-model"


class _Server:
    """The chat endpoint. A request names what it wants done in ``messages``.

    - ``"ok"``: an answer at once
    - ``"hold"``: no response until ``release`` is set
    - ``"unfinished"``: headers and part of a body that never ends
    """

    def __init__(self) -> None:
        self.received: list[str] = []
        self.disconnected: list[str] = []
        self.release = asyncio.Event()
        self.limits_requested = asyncio.Event()
        self.limits_released = asyncio.Event()
        self.limits_released.set()
        self.changed = asyncio.Condition()

    async def chat(self, request: web.Request) -> web.StreamResponse:
        name, _, action = (await request.json())["messages"].rpartition(":")
        await self._note(self.received, name)
        reset = str(int((time.time() + 60) * 1000))
        headers = {
            "x-ratelimit-limit-requests": "50",
            "x-ratelimit-remaining-requests": "49",
            "x-ratelimit-reset-requests": reset,
            "x-ratelimit-limit-tokens": "1000000",
            "x-ratelimit-remaining-tokens": "999999",
            "x-ratelimit-reset-tokens": reset,
        }
        try:
            if action == "hold":
                await self.release.wait()
            elif action == "unfinished":
                response = web.StreamResponse(headers=headers)
                await response.prepare(request)
                await response.write(b'{"id": "x", ')
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            await self._note(self.disconnected, name)
            raise
        return web.json_response({"id": name, "choices": []}, headers=headers)

    async def rate_limits(self, _request: web.Request) -> web.Response:
        self.limits_requested.set()
        await self.limits_released.wait()
        # High limits, so the limiter starts each request at once.
        limits = [
            {
                "apiModelId": MODEL,
                "rateLimits": [
                    {"type": "RPM", "amount": 5000},
                    {"type": "TPM", "amount": 1000000},
                ],
            }
        ]
        return web.json_response({"data": {"rateLimits": limits}})

    async def _note(self, log: list[str], name: str) -> None:
        async with self.changed:
            log.append(name)
            self.changed.notify_all()

    async def until(self, condition: Callable[[], bool]) -> None:
        async with asyncio.timeout(3), self.changed:
            await self.changed.wait_for(condition)


@asynccontextmanager
async def _adaptive_client(
    config: VeniceAIConfig,
    server: _Server | None = None,
    backend: MemoryBackend | None = None,
) -> AsyncIterator[tuple[VeniceClient, list[Any]]]:
    """A client on the adaptive scheduler, and the metadata of what it scheduled."""

    server = server or _Server()
    app = web.Application()
    app.router.add_get("/api/v1/api_keys/rate_limits", server.rate_limits)
    app.router.add_post("/api/v1/chat/completions", server.chat)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1, handler_cancellation=True)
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
        state_manager=StateManager(backend=backend or MemoryBackend(), provider=provider),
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
            "chat/completions", json_data={"model": MODEL, "messages": "a:ok"}, timeout=900
        )
    assert [metadata.timeout for metadata in scheduled] == [900]


@pytest.mark.parametrize("timeout", [0.05, aiohttp.ClientTimeout(total=0.05)])
async def test_a_tiny_timeout_ends_the_request(timeout: Any) -> None:
    server = _Server()
    async with _adaptive_client(VeniceAIConfig(), server) as (client, scheduled):
        with pytest.raises(APITimeoutError):
            await _call(client, "first:hold", timeout=timeout)
    # The shortest timeout the limiter's classifier accepts.
    assert [metadata.timeout for metadata in scheduled] == [0.1]


@pytest.mark.parametrize(
    ("timeout", "scheduled_with"),
    [(0, 60), (-1, 60), (aiohttp.ClientTimeout(total=-1, sock_read=300), 300)],
)
async def test_a_timeout_of_zero_or_less_is_no_limit(timeout: Any, scheduled_with: float) -> None:
    async with _adaptive_client(VeniceAIConfig()) as (client, scheduled):
        assert (await _call(client, "first:ok", timeout=timeout))["id"] == "first"
    assert [metadata.timeout for metadata in scheduled] == [scheduled_with]


@pytest.fixture
def no_noise(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Fail the test if anything was logged as a warning or worse.

    asyncio logs an exception nobody retrieved when it is collected.
    """
    with caplog.at_level(logging.WARNING):
        yield
        gc.collect()
        messages = [
            r.getMessage() for r in caplog.get_records("call") + caplog.get_records("teardown")
        ]
    assert messages == []


def _one_at_a_time(**scheduler: Any) -> VeniceAIConfig:
    return VeniceAIConfig(scheduler=SchedulerConfig(max_concurrent_executions=1, **scheduler))


def _strategy(client: VeniceClient) -> Any:
    return client.rate_limiter._scheduler.mode_strategy  # type: ignore[union-attr]


async def _post(client: VeniceClient, message: str, **kwargs: Any) -> Any:
    body = {"model": MODEL, "messages": message}
    return await client.post("chat/completions", json_data=body, **kwargs)


def _call(client: VeniceClient, message: str, **kwargs: Any) -> asyncio.Task[Any]:
    return asyncio.create_task(_post(client, message, **kwargs))


async def _assert_idle_and_working(
    client: VeniceClient, server: _Server, received: list[str], *, unanswered: int
) -> None:
    """The scheduler holds nothing and still runs requests, and only *received* was sent.

    A reservation ends when a response's rate-limit headers replace it. The
    *unanswered* calls had none, so theirs must have been released.
    """
    async with asyncio.timeout(3):
        assert (await _call(client, "last:ok"))["id"] == "last"
        assert server.received == [*received, "last"]
        strategy = _strategy(client)
        while strategy._active_request_count:
            await asyncio.sleep(0.001)
    assert strategy._active_tasks == {}
    assert strategy._bucket_probes == set()
    assert strategy._reservation_tracker._reservation_contexts == {}
    released = client.rate_limiter._scheduler.state_manager.backend._released_reservations  # type: ignore[union-attr]
    assert sum(len(ids) for ids in released.values()) == unanswered


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("dispatched", [False, True])
async def test_a_call_cancelled_before_it_is_sent_is_never_sent(dispatched: bool) -> None:
    """Whether it still waits in the queue or for a free execution slot."""
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, scheduled):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        strategy = _strategy(client)
        if dispatched:
            # Past the queue, so the request waits for the slot in its own task.
            strategy.max_concurrent_requests = 2
        second = _call(client, "second:ok")
        async with asyncio.timeout(3):
            while len(scheduled) < 3 or (dispatched and strategy._active_request_count < 2):
                await asyncio.sleep(0.001)
        second.cancel()
        with pytest.raises(asyncio.CancelledError):
            await second

        server.release.set()
        await first
        await _assert_idle_and_working(client, server, ["warm-up", "first"], unanswered=1)


@pytest.mark.usefixtures("no_noise")
async def test_a_call_cancelled_as_its_turn_comes_is_never_sent() -> None:
    """The limiter runs the request before the cancelled caller has woken up."""
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        scheduler = client.rate_limiter._scheduler  # type: ignore[union-attr]
        submit = scheduler.submit_request
        call: asyncio.Task[Any]

        async def cancelling_submit(metadata: Any, request_func: Any) -> Any:
            async def cancel_then_run() -> Any:
                call.cancel()
                return await request_func()

            return await submit(metadata, cancel_then_run)

        scheduler.submit_request = cancelling_submit
        call = _call(client, "second:ok")
        with pytest.raises(asyncio.CancelledError):
            await call
        scheduler.submit_request = submit
        await _assert_idle_and_working(client, server, ["warm-up"], unanswered=1)


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("steps", [0, 1, 2])
async def test_no_send_begins_once_the_caller_is_cancelled(steps: int) -> None:
    """However many event loop steps after the limiter ran the request cancel() comes."""
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        loop = asyncio.get_running_loop()
        scheduler = client.rate_limiter._scheduler  # type: ignore[union-attr]
        submit = scheduler.submit_request
        send = client._send
        cancelled_before_send: list[bool] = []

        def cancel_after(steps: int) -> None:
            if steps:
                loop.call_soon(cancel_after, steps - 1)
            else:
                call.cancel()

        async def cancelling_submit(metadata: Any, request_func: Any) -> Any:
            async def run_and_cancel() -> Any:
                cancel_after(steps)
                return await request_func()

            return await submit(metadata, run_and_cancel)

        async def watched_send(*args: Any) -> Any:
            cancelled_before_send.append(call.cancelling() > 0)
            return await send(*args)

        scheduler.submit_request = cancelling_submit
        client._send = watched_send  # type: ignore[method-assign]
        call = _call(client, "second:hold")
        with pytest.raises(asyncio.CancelledError):
            await call
        assert True not in cancelled_before_send


@pytest.mark.usefixtures("no_noise")
async def test_a_caller_that_ignored_an_earlier_cancellation_can_still_call() -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):

        async def ignore_then_call() -> Any:
            with suppress(asyncio.CancelledError):
                await asyncio.Event().wait()
            return await _post(client, "first:ok")

        task = asyncio.create_task(ignore_then_call())
        await asyncio.sleep(0)
        task.cancel()
        async with asyncio.timeout(3):
            assert (await task)["id"] == "first"
        assert task.cancelling() == 1


@pytest.mark.usefixtures("no_noise")
async def test_a_queued_call_that_timed_out_is_not_sent_for_a_caller_that_goes_on() -> None:
    """``asyncio.timeout()`` takes its cancellation back before the request's turn comes."""
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await _post(client, "second:ok")
        task = asyncio.current_task()
        assert task is not None and task.cancelling() == 0
        server.release.set()
        async with asyncio.timeout(3):
            assert (await _post(client, "third:ok"))["id"] == "third"
        await first
        await _assert_idle_and_working(client, server, ["warm-up", "first", "third"], unanswered=1)


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("cancelled", [0, 1])
async def test_a_call_cancelled_while_limits_are_discovered_is_never_sent(cancelled: int) -> None:
    """The first call fetches the limits, and the others wait for its answer."""
    server = _Server()
    server.limits_released.clear()
    async with _adaptive_client(VeniceAIConfig(), server) as (client, _):
        calls = [_call(client, f"{name}:ok") for name in ("a", "b", "c")]
        async with asyncio.timeout(3):
            await server.limits_requested.wait()
        calls[cancelled].cancel()
        with pytest.raises(asyncio.CancelledError):
            await calls.pop(cancelled)
        server.limits_released.set()
        async with asyncio.timeout(3):
            await asyncio.gather(*calls)
        sent = ["b", "c"] if cancelled == 0 else ["a", "c"]
        assert sorted(server.received) == sent
        # The discovered limits apply, not the default ones.
        assert list(_strategy(client).fast_queues) == [f"{MODEL}:llm"]
        await _assert_idle_and_working(client, server, list(server.received), unanswered=0)


@asynccontextmanager
async def _submit_that_never_returns(client: VeniceClient) -> AsyncIterator[asyncio.Event]:
    """Queue requests, but keep the caller waiting inside ``submit_request``."""
    scheduler = client.rate_limiter._scheduler  # type: ignore[union-attr]
    submit = scheduler.submit_request
    queued = asyncio.Event()

    async def stuck_submit(metadata: Any, request_func: Any) -> Any:
        await submit(metadata, request_func)
        queued.set()
        await asyncio.Event().wait()

    scheduler.submit_request = stuck_submit
    try:
        yield queued
    finally:
        scheduler.submit_request = submit


@pytest.mark.usefixtures("no_noise")
async def test_a_call_cancelled_while_it_is_submitted_is_never_sent() -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        async with _submit_that_never_returns(client) as queued:
            second = _call(client, "second:ok")
            await queued.wait()
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
        server.release.set()
        await first
        await _assert_idle_and_working(client, server, ["warm-up", "first"], unanswered=1)


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("how", ["cancel", "wait_for", "timeout"])
async def test_a_call_cancelled_in_flight_is_stopped_and_frees_its_slot(how: str) -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        call = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        if how == "cancel":
            call.cancel()
            with pytest.raises(asyncio.CancelledError):
                await call
        elif how == "wait_for":
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(call, 0.01)
        else:
            with pytest.raises(TimeoutError):
                async with asyncio.timeout(0.01):
                    await call
        await _assert_idle_and_working(client, server, ["warm-up", "first"], unanswered=1)
        await server.until(lambda: server.disconnected == ["first"])


@pytest.mark.usefixtures("no_noise")
async def test_a_stream_cancelled_before_it_starts_is_stopped() -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        body = {"model": MODEL, "messages": "first:hold"}
        stream = client._stream_request(
            "POST", "chat/completions", json_data=body, cast_to=ChatCompletionChunk
        )
        call = asyncio.ensure_future(anext(stream))
        await server.until(lambda: "first" in server.received)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        await _assert_idle_and_working(client, server, ["first"], unanswered=1)
        await server.until(lambda: server.disconnected == ["first"])


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("waiting_in", ["submit", "future"])
async def test_a_response_the_caller_never_gets_is_closed(waiting_in: str) -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        strategy = _strategy(client)
        if waiting_in == "submit":
            async with _submit_that_never_returns(client) as queued:
                call = _call(client, "first:unfinished")
                await queued.wait()
                async with asyncio.timeout(3):
                    while strategy._active_request_count or "first" not in server.received:
                        await asyncio.sleep(0.001)
                call.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await call
        else:
            scheduler = client.rate_limiter._scheduler  # type: ignore[union-attr]
            submit = scheduler.submit_request
            results = []

            async def submit_and_cancel_on_result(metadata: Any, request_func: Any) -> Any:
                result = await submit(metadata, request_func)
                # Runs once the future holds the response, before the caller wakes up.
                result.request.future.add_done_callback(
                    lambda future: (results.append(future.result().status), call.cancel())
                )
                return result

            scheduler.submit_request = submit_and_cancel_on_result
            call = _call(client, "first:unfinished")
            with pytest.raises(asyncio.CancelledError):
                await call
            scheduler.submit_request = submit
            assert results == [200]
        await server.until(lambda: server.disconnected == ["first"])
        await _assert_idle_and_working(client, server, ["warm-up", "first"], unanswered=0)


@pytest.mark.usefixtures("no_noise")
async def test_a_cancelled_call_leaves_the_limiters_bookkeeping_to_finish() -> None:
    """The response is closed, but its rate-limit headers are still recorded."""
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        strategy = _strategy(client)
        update = strategy._update_rate_limit_state
        recorded: list[int | None] = []

        async def cancelling_update(*args: Any, **kwargs: Any) -> None:
            strategy._update_rate_limit_state = update
            call.cancel()
            await server.until(lambda: server.disconnected == ["first"])
            await update(*args, **kwargs)
            recorded.append(kwargs["status_code"])

        strategy._update_rate_limit_state = cancelling_update
        async with _submit_that_never_returns(client):
            call = _call(client, "first:unfinished")
            with pytest.raises(asyncio.CancelledError):
                await call
        await _assert_idle_and_working(client, server, ["warm-up", "first"], unanswered=0)
    assert recorded == [200]


@pytest.mark.usefixtures("no_noise")
async def test_the_header_limit_of_a_default_stream_is_not_taken_for_the_limiters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The limiter must not see the bare ``TimeoutError`` of that limit."""
    monkeypatch.setattr(_constants, "DEFAULT_TIMEOUT", aiohttp.ClientTimeout(total=0.3))
    # Longer, so that it is not what ends the request.
    default_stream = aiohttp.ClientTimeout(total=None, sock_read=5)
    monkeypatch.setattr(_constants, "DEFAULT_STREAM_TIMEOUT", default_stream)
    server = _Server()
    async with _adaptive_client(VeniceAIConfig(), server) as (client, _):
        client._timeout = _constants.DEFAULT_TIMEOUT
        body = {"model": MODEL, "messages": "first:hold"}
        with pytest.raises(APITimeoutError):
            async for _ in client._stream_request(
                "POST", "chat/completions", json_data=body, cast_to=ChatCompletionChunk
            ):
                pass
        await _assert_idle_and_working(client, server, ["first"], unanswered=1)


async def test_the_limiters_own_deadline_still_ends_a_call() -> None:
    server = _Server()
    config = _one_at_a_time(request_timeout=0.5)
    async with _adaptive_client(config, server) as (client, _):
        with pytest.raises(RateLimiterError, match="timed out"):
            await _call(client, "first:hold")
        await server.until(lambda: server.disconnected == ["first"])
        await _assert_idle_and_working(client, server, ["first"], unanswered=1)


class _RemoteBackend(MemoryBackend):
    """A backend whose releases take a round trip, and fail once it is disconnected."""

    def __init__(self) -> None:
        super().__init__()
        self.held: set[str] = set()
        self.round_trip: Callable[[], Awaitable[Any]] = lambda: asyncio.sleep(0.03)
        self.connected = True

    async def check_and_reserve_capacity(self, *args: Any, **kwargs: Any) -> tuple[bool, Any]:
        reserved, reservation_id = await super().check_and_reserve_capacity(*args, **kwargs)
        if reserved:
            self.held.add(reservation_id)
        return reserved, reservation_id

    async def release_reservation(self, key: str, reservation_id: str) -> bool:
        await self.round_trip()
        if not self.connected:
            raise ConnectionError("disconnected")
        self.held.discard(reservation_id)
        return await super().release_reservation(key, reservation_id)

    async def cleanup(self) -> None:
        self.connected = False
        await super().cleanup()


@asynccontextmanager
async def _calls_in_flight(
    backend: _RemoteBackend, names: str
) -> AsyncIterator[tuple[VeniceClient, dict[str, asyncio.Task[Any]]]]:
    """Calls whose requests the server holds, each with a reservation in *backend*."""
    server = _Server()
    async with _adaptive_client(VeniceAIConfig(), server, backend) as (client, _):
        await _call(client, "warm-up:ok")
        backend.held.clear()
        calls = {name: _call(client, f"{name}:hold") for name in names}
        await server.until(lambda: len(server.received) == 1 + len(calls))
        assert len(backend.held) == len(calls)
        yield client, calls
        for call in calls.values():
            call.cancel()
        await asyncio.gather(*calls.values(), return_exceptions=True)


async def _cancel(*calls: asyncio.Task[Any]) -> None:
    for call in calls:
        call.cancel()
    await asyncio.wait(calls)


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("gap", [None, 0, 0.002, 0.01])
async def test_closing_after_a_cancelled_call_releases_its_reservation(gap: float | None) -> None:
    """Whatever the limiter has got to in the *gap* between the two."""
    backend = _RemoteBackend()
    async with _calls_in_flight(backend, "abc") as (client, calls):
        await _cancel(*calls.values())
        if gap is not None:
            await asyncio.sleep(gap)
        await client.close()
        assert backend.held == set()


@pytest.mark.usefixtures("no_noise")
async def test_closing_as_a_cancelled_call_is_turned_away_releases_its_reservation() -> None:
    """The limiter runs the request of a caller that is gone, and the client closes."""
    backend = _RemoteBackend()
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        strategy = _strategy(client)
        strategy.max_concurrent_requests = 2  # The second one waits for the slot in its task.
        second = _call(client, "second:ok")
        async with asyncio.timeout(3):
            while strategy._active_request_count < 2:
                await asyncio.sleep(0.001)
            await _cancel(second)
            releasing = asyncio.Event()

            async def round_trip() -> None:
                releasing.set()
                await asyncio.sleep(0.03)

            backend.round_trip = round_trip
            server.release.set()
            await first
            await releasing.wait()
        held = len(backend.held)
        await client.close()
        assert len(backend.held) == held - 1


@pytest.mark.usefixtures("no_noise")
async def test_close_does_not_wait_for_calls_that_were_not_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Neither for one in flight nor for a cancelled one that finished long ago."""
    waits: list[Any] = []
    wait = FinishingSends.wait

    async def recording_wait(self: FinishingSends) -> None:
        waits.append(set(self._tasks))
        await wait(self)

    monkeypatch.setattr(FinishingSends, "wait", recording_wait)
    backend = _RemoteBackend()
    async with _calls_in_flight(backend, "ab") as (client, calls):
        await _cancel(calls["a"])
        async with asyncio.timeout(3):
            while len(backend.held) > 1:
                await asyncio.sleep(0.001)
        await asyncio.sleep(0.01)
        await client.close()
        # The limiter's stop() ends the other call and releases its reservation.
        assert backend.held == set()
    assert waits == [set()]


async def test_close_gives_up_on_a_release_that_does_not_end(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr("venice_ai._limited_send._BOOKKEEPING_TIMEOUT_SECONDS", 0.05)
    backend = _RemoteBackend()
    async with _calls_in_flight(backend, "a") as (client, calls):
        never = asyncio.Event()
        backend.round_trip = never.wait
        await _cancel(calls["a"])
        async with asyncio.timeout(2):
            await client.close()
        never.set()
        await asyncio.sleep(0.01)
    assert "1 finished request" in caplog.text


@pytest.mark.parametrize("again", ["concurrently", "after_cancelling"])
async def test_closing_more_than_once_after_a_cancelled_call(again: str) -> None:
    backend = _RemoteBackend()
    async with _calls_in_flight(backend, "a") as (client, calls):
        releasing = asyncio.Event()
        finish = asyncio.Event()

        async def round_trip() -> None:
            releasing.set()
            await finish.wait()

        backend.round_trip = round_trip
        await _cancel(calls["a"])
        async with asyncio.timeout(2):
            await releasing.wait()
            closing = asyncio.create_task(client.close())
            await asyncio.sleep(0.01)
            assert not closing.done()
            assert backend.connected
            if again == "concurrently":
                second = asyncio.create_task(client.close())
                await asyncio.sleep(0.01)
                finish.set()
                await asyncio.gather(closing, second)
                assert backend.held == set()
            else:
                await _cancel(closing)
                assert closing.cancelled()
                await client.close()
                finish.set()
        # Every later step of the close has run.
        assert not backend.connected
        assert not client.rate_limiter.is_running()  # type: ignore[union-attr]
        assert client._venice_http_client is not None
        assert client._venice_http_client._is_closed
        await asyncio.sleep(0.01)


class _SlowToConnect(_RemoteBackend):
    """A backend that starts once ``reachable`` is set, or fails to."""

    def __init__(self) -> None:
        super().__init__()
        self.connecting = asyncio.Event()
        self.reachable = asyncio.Event()
        self.error: Exception | None = None

    async def start(self) -> None:
        self.connecting.set()
        await self.reachable.wait()
        if self.error is not None:
            raise self.error
        await super().start()


@pytest.mark.usefixtures("no_noise")
async def test_cancelling_the_call_that_starts_the_limiter_ends_only_that_call() -> None:
    backend = _SlowToConnect()
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        first = _call(client, "first:ok")
        await backend.connecting.wait()
        waiting = _call(client, "waiting:ok")
        await _cancel(first)
        assert first.cancelled()
        backend.reachable.set()
        async with asyncio.timeout(3):
            assert (await waiting)["id"] == "waiting"
        await _assert_idle_and_working(client, server, ["waiting"], unanswered=0)


@pytest.mark.usefixtures("no_noise")
async def test_the_limiter_starts_again_after_it_could_not_connect() -> None:
    backend = _SlowToConnect()
    backend.error = OSError("no route")
    backend.reachable.set()
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        calls = [_call(client, "first:ok"), _call(client, "second:ok")]
        async with asyncio.timeout(3):
            assert await asyncio.gather(*calls, return_exceptions=True) == [backend.error] * 2
        backend.error = None
        await _assert_idle_and_working(client, server, [], unanswered=0)


@pytest.mark.usefixtures("no_noise")
async def test_nothing_of_the_limiter_outlives_a_close_during_its_start() -> None:
    backend = _SlowToConnect()
    before = asyncio.all_tasks()
    async with _adaptive_client(_one_at_a_time(), backend=backend) as (client, _):
        call = _call(client, "first:ok")
        await backend.connecting.wait()
        async with asyncio.timeout(3):
            await client.close()
        with pytest.raises(RuntimeError, match="was not sent"):
            await call
        backend.reachable.set()
        await asyncio.sleep(0.01)
        assert not client.rate_limiter.is_running()  # type: ignore[union-attr]
        assert client.rate_limiter._scheduler._scheduler_task is None  # type: ignore[union-attr]
    assert asyncio.all_tasks() == before


class _HeaderBackend(_RemoteBackend):
    """Also sends the headers of an answer, which end its reservation, in a round trip."""

    async def update_rate_limits(self, *args: Any, **kwargs: Any) -> int:
        await self.round_trip()
        self.updates += 1
        return await super().update_rate_limits(*args, **kwargs)

    updates = 0


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("stream", [False, True])
async def test_closing_right_after_an_answer_ends_its_reservation(stream: bool) -> None:
    backend = _HeaderBackend()
    async with _adaptive_client(VeniceAIConfig(), backend=backend) as (client, _):
        await _call(client, "first:ok", raw_response=stream)
        assert backend.updates == 0
        await client.close()
        assert backend.updates == 1


@pytest.mark.usefixtures("no_noise")
@pytest.mark.parametrize("dispatched", [False, True])
async def test_closing_ends_the_calls_that_were_not_sent(dispatched: bool) -> None:
    """Whether they still wait in the queue or for a free execution slot."""
    server = _Server()
    backend = _RemoteBackend()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        await _call(client, "warm-up:ok")
        backend.held.clear()
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        if dispatched:
            _strategy(client).max_concurrent_requests = 5
        queued = [_call(client, f"{n}:ok") for n in range(3)]
        await asyncio.sleep(0.05)
        async with asyncio.timeout(3):
            await client.close()
            results = await asyncio.gather(*queued, first, return_exceptions=True)
        assert [type(r) for r in results] == [RuntimeError] * 4
        assert all("was not sent" in str(r) for r in results[:3])
        assert "may still bill" in str(results[3])
        assert server.received == ["warm-up", "first"]
        assert backend.held == set()


@pytest.mark.usefixtures("no_noise")
async def test_nothing_is_sent_while_the_limiter_waits_to_stop() -> None:
    server = _Server()
    backend = _RemoteBackend()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        queued = [_call(client, f"{n}:ok") for n in range(3)]
        await asyncio.sleep(0.02)
        backend.round_trip = lambda: asyncio.sleep(0.3)
        await _cancel(first)  # Frees the slot, once its reservation is released
        async with asyncio.timeout(3):
            closing = asyncio.create_task(client.close())
            await asyncio.sleep(0.02)
            assert not closing.done()
            # The calls end at once, and a new one is turned away.
            assert all(call.done() for call in queued)
            with pytest.raises(RuntimeError, match="was not sent"):
                await _call(client, "late:ok")
            await closing
        assert await asyncio.gather(*queued, return_exceptions=True) == [
            call.exception() for call in queued
        ]
        assert server.received == ["warm-up", "first"]


@pytest.mark.usefixtures("no_noise")
async def test_closing_ends_a_call_that_is_being_submitted() -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        await _call(client, "warm-up:ok")
        strategy = _strategy(client)
        get_queue_key = strategy._get_queue_key
        submitting, proceed = asyncio.Event(), asyncio.Event()

        async def slow_queue_key(metadata: Any) -> str:
            submitting.set()
            await proceed.wait()
            return await get_queue_key(metadata)

        strategy._get_queue_key = slow_queue_key
        call = _call(client, "first:ok")
        async with asyncio.timeout(3):
            await submitting.wait()
            await client.close()
            proceed.set()
            with pytest.raises(RuntimeError, match="was not sent"):
                await call
        assert server.received == ["warm-up"]


@pytest.mark.usefixtures("no_noise")
async def test_a_client_used_again_after_closing_does_not_send_the_old_calls() -> None:
    server = _Server()
    async with _adaptive_client(_one_at_a_time(), server) as (client, _):
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        queued = [_call(client, f"{n}:ok") for n in range(3)]
        await asyncio.sleep(0.02)
        async with asyncio.timeout(3):
            limiter: Any = client.rate_limiter
            await limiter.stop()
            await asyncio.gather(first, *queued, return_exceptions=True)
            assert (await _call(client, "again:ok"))["id"] == "again"
        await asyncio.sleep(0.05)
        assert server.received == ["first", "again"]


@pytest.mark.usefixtures("no_noise")
async def test_closing_does_not_reserve_capacity_for_a_long_queue() -> None:
    server = _Server()
    backend = _RemoteBackend()
    async with _adaptive_client(_one_at_a_time(), server, backend) as (client, _):
        await _call(client, "warm-up:ok")
        first = _call(client, "first:hold")
        await server.until(lambda: "first" in server.received)
        queued = [_call(client, f"{n}:ok") for n in range(100)]
        await asyncio.sleep(0.05)
        reserved: list[Any] = []
        reserve = backend.check_and_reserve_capacity

        async def counted_reserve(*args: Any, **kwargs: Any) -> tuple[bool, Any]:
            reserved.append(args)
            return await reserve(*args, **kwargs)

        backend.check_and_reserve_capacity = counted_reserve  # type: ignore[method-assign]
        # While the limiter waits for this, the scheduler could reserve for the whole
        # queue. The first call keeps the only slot, so none of them could be sent.
        limiter: Any = client.rate_limiter
        limiter.finishing_sends.add(asyncio.create_task(asyncio.sleep(0.5)))
        _strategy(client).max_concurrent_requests = 200
        async with asyncio.timeout(3):
            await client.close()
            results = await asyncio.gather(first, *queued, return_exceptions=True)
        assert {type(result) for result in results} == {RuntimeError}
        # At most the few that the scheduler was dispatching as the close began.
        assert len(reserved) <= 12
