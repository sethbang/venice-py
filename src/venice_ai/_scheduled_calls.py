"""The calls a client has given to the adaptive scheduler.

When the scheduler stops, it leaves the futures of its unfinished requests
unresolved, and the callers awaiting them would wait forever.
:class:`ScheduledCalls` ends those calls with an error.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from typing import Any

from ._limited_send import FinishingSends

_NOT_SENT = "The rate limiter was stopped before this request was its turn, so it was not sent."
_IN_FLIGHT = (
    "The rate limiter was stopped while this request was in flight. Venice may still bill for it."
)

#: How long a stopping scheduler gets to finish what it is dispatching.
_DISPATCH_TIMEOUT_SECONDS = 1.0


async def stop_dispatching(scheduler: Any) -> None:
    """Let the scheduler's loop end, so that it reserves nothing for the requests still queued.

    Its own ``stop()`` only cancels the loop after ending the requests in flight.
    A scheduler that is built differently is left as it is.
    """
    strategy = getattr(scheduler, "mode_strategy", None)
    loop_task = getattr(scheduler, "_scheduler_task", None)
    wake = getattr(strategy, "_safe_set_wakeup_event", None)
    if (
        strategy is None
        or not isinstance(loop_task, asyncio.Task)
        or loop_task.done()
        or loop_task.get_loop() is not asyncio.get_running_loop()
        or not inspect.iscoroutinefunction(wake)
    ):
        return
    strategy._running = False
    await wake()
    await asyncio.wait([loop_task], timeout=_DISPATCH_TIMEOUT_SECONDS)


class _Call:
    """One request, from its submission until its future is resolved."""

    def __init__(
        self, request_func: Callable[[], Awaitable[Any]], finishing_sends: FinishingSends
    ) -> None:
        self._request_func = request_func
        self._finishing_sends = finishing_sends
        self._begun = False
        self._ended = False
        self.future: asyncio.Future[Any] | None = None

    def run(self) -> Awaitable[Any]:
        """Send the request, unless the call has ended. The scheduler's task calls this."""
        if self._ended:
            task = asyncio.current_task()
            if task is not None:
                self._finishing_sends.add(task)
            return self._refuse()
        self._begun = True
        return self._request_func()

    async def _refuse(self) -> Any:
        # The scheduler releases what it reserved and leaves the future alone.
        raise asyncio.CancelledError

    def end(self, *, in_flight: bool) -> None:
        """End the call with an error. One in flight is only ended if *in_flight*."""
        if self._begun and not in_flight:
            return
        self._ended = True
        if self.future is not None and not self.future.done():
            self.future.set_exception(RuntimeError(_IN_FLIGHT if self._begun else _NOT_SENT))
            self.future.exception()  # Not "never retrieved" if the caller is gone


class ScheduledCalls:
    """The unfinished calls of one scheduler."""

    def __init__(self, finishing_sends: FinishingSends) -> None:
        self._finishing_sends = finishing_sends
        self._calls: set[_Call] = set()
        self._stopping = 0

    async def submit(
        self,
        submit_request: Callable[[Any, Callable[[], Awaitable[Any]]], Awaitable[Any]],
        metadata: Any,
        request_func: Callable[[], Awaitable[Any]],
    ) -> Any:
        """Submit a request, and end it with an error if the scheduler stops before it does."""
        if self._stopping:
            raise RuntimeError(_NOT_SENT)
        call = _Call(request_func, self._finishing_sends)
        self._calls.add(call)
        try:
            result = await submit_request(metadata, call.run)
            future = getattr(getattr(result, "request", None), "future", None)
            if isinstance(future, asyncio.Future):
                call.future = future
                if call._ended:
                    # The scheduler stopped meanwhile.
                    call.end(in_flight=True)
                else:
                    future.add_done_callback(lambda _: self._calls.discard(call))
            return result
        finally:
            if call.future is None or call._ended:
                self._calls.discard(call)

    def begin_stop(self) -> None:
        """End the calls that were not sent, and turn new ones away until :meth:`end_stop`."""
        self._stopping += 1
        self._end_calls(in_flight=False)

    def end_stop(self) -> None:
        """End the calls that the stopped scheduler has left unfinished."""
        self._stopping -= 1
        self._end_calls(in_flight=True)

    def _end_calls(self, *, in_flight: bool) -> None:
        for call in list(self._calls):
            call.end(in_flight=in_flight)
