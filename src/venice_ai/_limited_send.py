"""One request's send, run by a rate limiter on behalf of a caller.

The adaptive limiter runs each send in a task of its own, so cancelling the
caller does not reach it. :class:`LimitedSend` connects the two, and
:func:`limited_send` applies it to the limiters that it suits.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Coroutine, Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger(__name__)

#: How long a limiter that stops waits for the bookkeeping of requests that have ended.
_BOOKKEEPING_TIMEOUT_SECONDS = 5.0


class FinishingSends:
    """The limiter's tasks that are finishing requests whose send has ended.

    Such a task still settles or releases what the limiter reserved for its request.
    Stopping the limiter at that moment would abandon the release, and in a
    shared backend the reservation would then count against every client.
    """

    def __init__(self) -> None:
        self._tasks: set[asyncio.Task[Any]] = set()

    def add(self, task: asyncio.Task[Any]) -> None:
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def wait(self) -> None:
        """Wait a limited time for the tasks, without cancelling them or raising their errors."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _BOOKKEEPING_TIMEOUT_SECONDS
        # A request that is turned away meanwhile adds its task.
        while pending := {
            task
            for task in self._tasks
            if task is not asyncio.current_task() and task.get_loop() is loop
        }:
            remaining = deadline - loop.time()
            if remaining <= 0:
                logger.warning(
                    "Stopping the rate limiter while it still releases the capacity of "
                    f"{len(pending)} finished request(s)."
                )
                return
            await asyncio.wait(pending, timeout=remaining)


@contextmanager
def limited_send(
    limiter: Any, send: Callable[[], Awaitable[Any]]
) -> Iterator[Callable[[], Awaitable[Any]]]:
    """Yield what to give *limiter* as the request, for a block that waits for the response.

    That is a :class:`LimitedSend` if the limiter says that it runs each send in
    a task of its own (``runs_each_send_in_own_task``), which then has the tasks
    of requests that have ended in its ``finishing_sends``. Any other limiter gets
    *send* itself: it may run every send in one long-lived task, which would not
    survive being cancelled.
    """
    if getattr(limiter, "runs_each_send_in_own_task", False) is not True:
        yield send
        return
    limited = LimitedSend(send, limiter.finishing_sends)
    with limited.stopped_on_cancel():
        yield limited.run


class LimitedSend:
    """A send that stops when the caller waiting for its response is cancelled.

    Only for a limiter that runs each send in a task of its own, or in the
    caller's: stopping the send cancels the task that runs it.

    The limiter is given :meth:`run`, and the caller waits for the response
    inside :meth:`stopped_on_cancel`. If it is cancelled there, a request that
    was not sent yet never is, one in flight is stopped, and a response that
    has arrived is closed.
    """

    def __init__(self, send: Callable[[], Awaitable[Any]], finishing_sends: FinishingSends) -> None:
        self._send = send
        self._finishing_sends = finishing_sends
        self._caller = asyncio.current_task()
        self._cancellations = self._count_cancellations()
        self._executor: asyncio.Task[Any] | None = None
        self._sending: asyncio.Task[Any] | None = None
        self._response: Any = None
        self._stopped = False

    def run(self) -> Coroutine[Any, Any, Any]:
        """Return a coroutine that sends the request, unless its caller was cancelled.

        The task that calls this does the limiter's bookkeeping afterwards. The
        coroutine may run in another one: ``asyncio.wait_for()`` gives it its own
        task on Python 3.11.

        Raises:
            asyncio.CancelledError: From the coroutine, if the caller was cancelled. A limiter
                releases what it reserved for the request and, unlike for
                other errors, neither logs it nor stores it where nobody would
                retrieve it.
        """
        self._executor = asyncio.current_task()
        return self._run()

    async def _run(self) -> Any:
        task = asyncio.current_task()
        # A cancelled caller handles it only when it next runs. Its count of
        # cancellations rises at once, above any it had ignored before this call.
        cancelled = self._count_cancellations() > self._cancellations
        if self._stopped or (cancelled and task is not self._caller):
            self._note_finishing()
            raise asyncio.CancelledError
        self._sending = task
        try:
            self._response = await self._send()
        finally:
            self._sending = None
            self._note_finishing()
        return self._response

    @contextmanager
    def stopped_on_cancel(self) -> Iterator[None]:
        """Stop the send if the block, which waits for the response, is cancelled."""
        try:
            yield
        except asyncio.CancelledError:
            self._stop()
            raise

    def _count_cancellations(self) -> int:
        return self._caller.cancelling() if self._caller is not None else 0

    def _stop(self) -> None:
        self._stopped = True
        self._note_finishing()
        if self._sending is not None:
            # Only while the send runs: later, this task does the limiter's bookkeeping.
            self._sending.cancel()
        elif self._response is not None:
            self._response.close()

    def _note_finishing(self) -> None:
        if self._executor is not None and self._executor is not self._caller:
            self._finishing_sends.add(self._executor)
