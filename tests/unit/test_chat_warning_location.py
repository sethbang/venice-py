"""Chat warnings about a mistaken argument point at the code that passed it.

Python shows a warning once per location, so one attributed to a line of the
SDK would hide the same mistake everywhere else.
"""

from __future__ import annotations

import asyncio
import inspect
import linecache
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

import venice_ai
from venice_ai import SyncVeniceClient, VeniceClient
from venice_ai.streaming import Stream

MESSAGES: list[Any] = [{"role": "user", "content": "hi"}]
OPTION: dict[str, Any] = {"extra_headers": {"a": "b"}}
RESPONSE = {
    "id": "c",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": '{"x": 1}'},
            "finish_reason": "stop",
        }
    ],
}
OURS = r"(extra_headers|stream_cls)="
NOWHERE = "http://127.0.0.1:9"
PACKAGE = Path(inspect.getfile(venice_ai)).parent


class _Answer(BaseModel):
    x: int


class _OtherStream(Stream[Any]):
    pass


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    async def post(_self: VeniceClient, *_args: Any, cast_to: Any, **_kwargs: Any) -> Any:
        return cast_to.model_validate(RESPONSE)

    monkeypatch.setattr(VeniceClient, "post", post)


@pytest.fixture
def caught() -> Iterator[list[warnings.WarningMessage]]:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("always", message=OURS)
        yield record


def _assert_points_at(warning: warnings.WarningMessage, text: str) -> None:
    assert warning.filename == __file__
    assert text in linecache.getline(warning.filename, warning.lineno)


async def test_a_dropped_option_points_at_the_caller(
    caught: list[warnings.WarningMessage],
) -> None:
    async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
        chat = client.chat.completions
        await chat.create(model="m", messages=MESSAGES, **OPTION)
        await chat.create(model="m", messages=MESSAGES, stream=True, **OPTION)
        await chat.stream(model="m", messages=MESSAGES, **OPTION)
        await chat.parse(model="m", messages=MESSAGES, response_format=_Answer, **OPTION)
        await chat.run_with_tools(model="m", messages=MESSAGES, tools=[], **OPTION)
    calls = ["chat.create(", "chat.create(", "chat.stream(", "chat.parse(", "chat.run_with_tools("]
    assert len(caught) == len(calls)
    for warning, call in zip(caught, calls, strict=True):
        _assert_points_at(warning, call)


async def test_an_ignored_stream_cls_points_at_the_caller(
    caught: list[warnings.WarningMessage],
) -> None:
    async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
        chat = client.chat.completions
        await chat.stream(model="m", messages=MESSAGES, stream_cls=_OtherStream)
    [warning] = caught
    _assert_points_at(warning, "chat.stream(")


async def test_two_call_sites_both_warn_under_the_default_filter() -> None:
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("default", message=OURS)
        async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
            chat = client.chat.completions
            await chat.stream(model="m", messages=MESSAGES, **OPTION)
            await chat.stream(model="m", messages=MESSAGES, **OPTION)
    assert len(record) == 2


async def test_calls_in_helper_functions_point_at_the_helper() -> None:
    async def create(client: VeniceClient) -> None:
        await client.chat.completions.create(model="m", messages=MESSAGES, **OPTION)

    async def stream(client: VeniceClient) -> None:
        await client.chat.completions.stream(model="m", messages=MESSAGES, **OPTION)

    async def both(client: VeniceClient) -> None:
        for helper in (create, stream):
            await helper(client)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("ignore")
        warnings.filterwarnings("default", message=OURS)
        async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
            await both(client)
    assert len(record) == 2
    for warning, call in zip(record, ("completions.create(", "completions.stream("), strict=True):
        _assert_points_at(warning, call)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="wait_for() starts a task before 3.12")
async def test_a_call_under_wait_for_points_at_the_caller(
    caught: list[warnings.WarningMessage],
) -> None:
    async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
        chat = client.chat.completions
        await asyncio.wait_for(chat.create(model="m", messages=MESSAGES, **OPTION), 5)
    [warning] = caught
    _assert_points_at(warning, "asyncio.wait_for(")


async def test_a_call_in_its_own_task_points_into_the_package(
    caught: list[warnings.WarningMessage],
) -> None:
    async with VeniceClient(api_key="k", base_url=NOWHERE) as client:
        chat = client.chat.completions
        await chat.batch([{"model": "m", "messages": MESSAGES, **OPTION}])
        await asyncio.create_task(chat.create(model="m", messages=MESSAGES, **OPTION))
    assert [Path(w.filename).name for w in caught] == ["completions.py", "completions.py"]
    assert all(Path(w.filename).is_relative_to(PACKAGE) for w in caught)


def test_the_sync_client_points_into_the_package(
    caught: list[warnings.WarningMessage],
) -> None:
    with SyncVeniceClient(api_key="k", base_url=NOWHERE) as client:
        client.chat.completions.create(model="m", messages=MESSAGES, **OPTION)
    [warning] = caught
    assert Path(warning.filename) == PACKAGE / "_sync_client.py"
