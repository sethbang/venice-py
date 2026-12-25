"""``responses.create(stream=True)`` is annotated as the ``Stream`` it returns.

``headers``, ``close()`` and ``async with`` type-check only on ``Stream``.
"""

from __future__ import annotations

import inspect
import typing

from venice_ai.resources.responses import Responses


def test_streaming_returns_are_annotated_as_a_stream() -> None:
    signatures = [*typing.get_overloads(Responses.create), Responses.create]
    assert [inspect.signature(fn).return_annotation for fn in signatures] == [
        "ResponsesResponse",
        "Stream[ResponsesStreamEvent]",
        "ResponsesResponse | Stream[ResponsesStreamEvent]",
        "ResponsesResponse | Stream[ResponsesStreamEvent]",
    ]
