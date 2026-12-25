"""Starting a rate limiter for the calls that need it."""

from __future__ import annotations

import asyncio
import contextvars
import logging
from typing import Any

logger = logging.getLogger(__name__)

#: How long a client that closes waits for a start it interrupts, and a failed
#: start for the limiter to stop.
_STOP_START_TIMEOUT_SECONDS = 5.0

#: The starts this code runs inside. Tasks that a start creates inherit it.
_CURRENT_STARTS: contextvars.ContextVar[frozenset[_Start]] = contextvars.ContextVar(
    "venice_ai_current_limiter_starts", default=frozenset()
)


class LimiterStarts:
    """Starts a client's rate limiters.

    A start of the adaptive limiter that is cut short leaves it saying that it is
    running although it never sends anything, so cancelling the call that began
    the start must not reach it. A limiter that says so (``starts_in_own_task``)
    is therefore started in a task that no call owns. Any other limiter is
    started by the call that needs it: its ``start()`` may depend on that task.
    """

    def __init__(self) -> None:
        self._pending: dict[int, _Start] = {}

    async def ensure_running(self, limiter: Any) -> None:
        """Start *limiter* unless it runs, or wait for the start in progress.

        A request that the limiter's own ``start()`` makes does not wait for it.

        Raises:
            RuntimeError: If the start in progress belongs to another event loop,
                or if it was interrupted, as it is when the client closes.
            Exception: What the limiter's ``start()`` raised. Every call that
                waits for the start gets it, and the next call starts again.
        """
        if getattr(limiter, "starts_in_own_task", False) is not True:
            if not limiter.is_running():
                await limiter.start()
            return
        # Checked first: a limiter may say that it is running before it is.
        start = self._pending.get(id(limiter))
        if start is not None and start in _CURRENT_STARTS.get():
            if not limiter.is_running():
                await limiter.start()
            return
        if start is None:
            if limiter.is_running():
                return
            start = self._pending[id(limiter)] = _Start(limiter)
            start.task.add_done_callback(lambda task: self._finished(id(limiter), task))
        elif start.task.get_loop() is not asyncio.get_running_loop():
            raise RuntimeError(
                "The rate limiter is starting in a different event loop. "
                "Create a new VeniceClient instance for each event loop."
            )
        # Unlike awaiting the task, this does not cancel it with this call.
        await asyncio.wait([start.task])
        if start.task.cancelled():
            raise RuntimeError(
                "The start of the rate limiter was interrupted, as it is when the client "
                "closes. The request was not sent."
            )
        start.task.result()

    async def interrupt(self, limiter: Any) -> None:
        """End a start in progress, before the caller stops *limiter*."""
        start = self._pending.get(id(limiter))
        if (
            start is None
            or start in _CURRENT_STARTS.get()
            or start.task.get_loop() is not asyncio.get_running_loop()
        ):
            return
        if not start.failed:
            start.interrupted = True
            start.task.cancel()
        await asyncio.wait([start.task], timeout=_STOP_START_TIMEOUT_SECONDS)

    def _finished(self, key: int, task: asyncio.Task[None]) -> None:
        del self._pending[key]
        if not task.cancelled():
            task.exception()  # Not "never retrieved" if no call is waiting


class _Start:
    """One start of a limiter."""

    def __init__(self, limiter: Any) -> None:
        self.failed = False
        self.interrupted = False
        self.task = asyncio.create_task(self._run(limiter))

    async def _run(self, limiter: Any) -> None:
        _CURRENT_STARTS.set(_CURRENT_STARTS.get() | {self})  # In this task's own context
        try:
            await limiter.start()
        except BaseException:
            self.failed = True
            # A limiter that still says it is running would not be started again.
            if limiter.is_running() and not self.interrupted:
                try:
                    async with asyncio.timeout(_STOP_START_TIMEOUT_SECONDS):
                        await limiter.stop()
                except Exception as e:  # noqa: BLE001 - the start's own error is raised
                    logger.warning(f"Error stopping a rate limiter that failed to start: {e!r}")
            raise
