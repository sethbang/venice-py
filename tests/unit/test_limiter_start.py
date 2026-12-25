"""The first calls start the rate limiter together, and no call owns the start."""

from __future__ import annotations

import asyncio
import gc
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from types import SimpleNamespace
from typing import Any

import pytest

from venice_ai import VeniceClient


class _Limiter:
    """Like the adaptive scheduler: running from the first line of ``start()``.

    A request it is given before it has really started is never run.
    """

    classifier = None
    starts_in_own_task = True

    def __init__(self, *, running_early: bool = True) -> None:
        self.running_early = running_early
        self.starts = 0
        self.stops = 0
        self.entered = asyncio.Event()
        self.connected = asyncio.Event()
        self.error: Exception | None = None
        self.on_start: Callable[[], Awaitable[Any]] | None = None
        self.running = False
        self.worker: str | None = None

    def is_running(self) -> bool:
        return self.running

    async def start(self) -> None:
        self.starts += 1
        self.running = self.running_early
        self.entered.set()
        await self.connected.wait()
        if self.error is not None:
            raise self.error
        self.running = True
        self.worker = "working"
        if self.on_start is not None:
            await self.on_start()

    async def stop(self) -> None:
        self.stops += 1
        self.running = False
        self.worker = None

    async def submit_request(
        self,
        metadata: Any,
        request_func: Callable[[], Awaitable[Any]],
        error_factory: Callable[..., Exception] | None = None,
    ) -> Any:
        if self.worker is None:
            await asyncio.Event().wait()
        return SimpleNamespace(ok=True, status=200, content_length=0, headers={})


def _client(limiter: Any) -> VeniceClient:
    return VeniceClient(api_key="k", base_url="http://127.0.0.1:9", rate_limiter=limiter)


def _calls(client: VeniceClient, count: int) -> list[asyncio.Task[Any]]:
    return [
        asyncio.create_task(client._prepare_and_send_request("POST", "x")) for _ in range(count)
    ]


async def _results(calls: list[asyncio.Task[Any]]) -> list[Any]:
    async with asyncio.timeout(2):
        return await asyncio.gather(*calls, return_exceptions=True)


@pytest.mark.parametrize("running_early", [True, False])
@pytest.mark.parametrize("cancelled", [[0], [1], [0, 1, 2]])
async def test_cancelling_calls_does_not_disturb_the_start(
    cancelled: list[int], running_early: bool
) -> None:
    limiter = _Limiter(running_early=running_early)
    async with _client(limiter) as client:
        calls = _calls(client, 3)
        await limiter.entered.wait()
        for index in cancelled:
            calls[index].cancel()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert [call.cancelled() for call in calls] == [index in cancelled for index in range(3)]
        limiter.connected.set()
        results = await _results(calls + _calls(client, 1))
        assert [getattr(result, "ok", False) for result in results] == [
            index not in cancelled for index in range(4)
        ]
        assert limiter.starts == 1


@pytest.mark.parametrize(("running_early", "stops"), [(True, 1), (False, 0)])
async def test_a_failed_start_fails_every_waiting_call_and_the_next_call_starts_again(
    running_early: bool, stops: int
) -> None:
    limiter = _Limiter(running_early=running_early)
    limiter.error = OSError("no route")
    async with _client(limiter) as client:
        calls = _calls(client, 3)
        await limiter.entered.wait()
        limiter.connected.set()
        assert await _results(calls) == [limiter.error] * 3
        # Only a limiter that says it is running has to be stopped to start again.
        assert limiter.stops == stops
        limiter.error = None
        [result] = await _results(_calls(client, 1))
        assert result.ok
        assert limiter.starts == 2


async def test_a_failed_start_raises_its_own_error_if_stopping_fails_too(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    limiter = _Limiter()
    limiter.error = OSError("no route")
    limiter.connected.set()

    async def failing_stop() -> None:
        raise RuntimeError("cannot stop")

    async with _client(limiter) as client:
        monkeypatch.setattr(limiter, "stop", failing_stop)
        assert await _results(_calls(client, 1)) == [limiter.error]


async def test_a_failed_start_nobody_waits_for_is_not_logged_as_unretrieved(
    caplog: pytest.LogCaptureFixture,
) -> None:
    limiter = _Limiter()
    limiter.error = OSError("no route")
    async with _client(limiter) as client:
        [call] = _calls(client, 1)
        await limiter.entered.wait()
        call.cancel()
        await _results([call])
        limiter.connected.set()
        async with asyncio.timeout(2):
            while limiter.running:
                await asyncio.sleep(0)
        await asyncio.sleep(0)
        limiter.error = None  # Its traceback refers to the start
        with caplog.at_level(logging.WARNING):
            gc.collect()
    assert "never retrieved" not in caplog.text


async def test_closing_during_the_start_ends_it_and_fails_the_waiting_calls() -> None:
    limiter = _Limiter()
    client = _client(limiter)
    calls = _calls(client, 2)
    await limiter.entered.wait()
    async with asyncio.timeout(2):
        await client.close()
    assert not limiter.running
    assert limiter.stops == 1
    results = await _results(calls)
    assert [type(result) for result in results] == [RuntimeError] * 2
    assert "The request was not sent" in str(results[0])

    # The start is over: it does not bring the limiter up after the close.
    limiter.connected.set()
    await asyncio.sleep(0)
    assert not limiter.running
    assert limiter.worker is None


async def test_a_failed_start_raises_its_error_even_if_stopping_hangs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("venice_ai._limiter_start._STOP_START_TIMEOUT_SECONDS", 0.05)
    limiter = _Limiter()
    limiter.error = OSError("no route")
    limiter.connected.set()
    stop = limiter.stop
    async with _client(limiter) as client:
        never = asyncio.Event()
        monkeypatch.setattr(limiter, "stop", never.wait)
        try:
            async with asyncio.timeout(1):
                with pytest.raises(OSError, match="no route"):
                    await client._prepare_and_send_request("POST", "x")
        finally:
            never.set()
            monkeypatch.setattr(limiter, "stop", stop)


async def test_closing_lets_a_failed_start_finish_stopping_the_limiter() -> None:
    limiter = _Limiter()
    limiter.error = OSError("no route")
    limiter.connected.set()
    stopping = asyncio.Event()
    stopped = asyncio.Event()
    finished: list[str] = []

    async def slow_stop() -> None:
        if not limiter.running:
            return
        limiter.running = False
        stopping.set()
        await stopped.wait()
        finished.append("stop")

    limiter.stop = slow_stop  # type: ignore[method-assign]
    client = _client(limiter)
    calls = _calls(client, 1)
    async with asyncio.timeout(2):
        await stopping.wait()
        closing = asyncio.create_task(client.close())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert not closing.done()
        stopped.set()
        await closing
    assert finished == ["stop"]
    assert await _results(calls) == [limiter.error]


async def test_a_close_cancelled_during_the_start_still_stops_the_limiter() -> None:
    limiter = _Limiter()

    async def ignore_one_cancellation() -> None:
        limiter.entered.set()
        with suppress(asyncio.CancelledError):
            await limiter.connected.wait()
        await limiter.connected.wait()

    limiter.start = ignore_one_cancellation  # type: ignore[method-assign]
    client = _client(limiter)
    calls = _calls(client, 1)
    await limiter.entered.wait()
    closing = asyncio.create_task(client.close())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not closing.done()
    closing.cancel()
    async with asyncio.timeout(2):
        await asyncio.wait([closing])
    assert closing.cancelled()
    assert limiter.stops == 1
    limiter.connected.set()
    calls[0].cancel()
    await _results(calls)


@pytest.mark.parametrize("in_a_child_task", [False, True])
async def test_a_request_the_start_itself_makes_does_not_wait_for_it(in_a_child_task: bool) -> None:
    limiter = _Limiter()
    limiter.connected.set()
    async with _client(limiter) as client:

        async def request() -> None:
            coroutine = client._prepare_and_send_request("GET", "models")
            await (asyncio.create_task(coroutine) if in_a_child_task else coroutine)

        limiter.on_start = request
        [result] = await _results(_calls(client, 1))
        assert result.ok


async def test_each_limiter_of_a_client_is_started() -> None:
    first, second = _Limiter(), _Limiter()
    async with _client(first) as client:
        calls = _calls(client, 1)
        await first.entered.wait()
        client.rate_limiter = second  # type: ignore[assignment]
        calls += _calls(client, 1)
        await second.entered.wait()
        first.connected.set()
        second.connected.set()
        await _results(calls)
    assert (first.starts, second.starts) == (1, 1)
    assert not first.running
    assert not second.running


def test_a_start_left_on_another_event_loop_raises_instead_of_hanging() -> None:
    limiter = _Limiter()
    client = _client(limiter)
    loop = asyncio.new_event_loop()
    try:

        async def begin() -> list[asyncio.Task[Any]]:
            calls = _calls(client, 1)
            await limiter.entered.wait()
            return calls

        calls = loop.run_until_complete(begin())
        with pytest.raises(RuntimeError, match="different event loop"):
            asyncio.run(asyncio.wait_for(client._prepare_and_send_request("POST", "x"), 1))
        limiter.connected.set()
        assert loop.run_until_complete(_results(calls))[0].ok
        loop.run_until_complete(client.close())
    finally:
        loop.close()
