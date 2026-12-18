"""
Tests for ``style_instructions`` and ``temperature`` on ``client.music.submit`` / ``run``.

Covers the wire body and the catalog preflight. The preflight raises only when
the catalog publishes a limit the value breaks (``min_temperature`` /
``max_temperature``, ``style_instructions_character_limit``). A missing
``supports_*`` flag, a catalog miss or a non-music spec defers to the server.
"""

from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from venice_ai.resources.music import Music
from venice_ai.types.api.models import ModelResponse, MusicModelSpec
from venice_ai.types.api.music import MusicQueueResponse

MODEL = "music-model"


def _client(*, catalog_miss: bool = False, model_type: str = "music", **spec: Any) -> Mock:
    client = Mock()
    client.post = AsyncMock(return_value=MusicQueueResponse(model=MODEL, queue_id="q-1"))
    client.models = Mock()
    if catalog_miss:
        client.models.get = AsyncMock(side_effect=LookupError("not in catalog"))
    else:
        client.models.get = AsyncMock(
            return_value=ModelResponse.model_validate(
                {
                    "id": MODEL,
                    "type": model_type,
                    "object": "model",
                    "owned_by": "venice.ai",
                    "model_spec": {"name": MODEL, **spec},
                }
            )
        )
    return client


def _body(client: Mock) -> dict[str, Any]:
    body: dict[str, Any] = client.post.await_args.kwargs["json_data"]
    return body


class TestWireBody:
    @pytest.mark.asyncio
    async def test_submit_forwards_both(self) -> None:
        client = _client(supports_temperature=True, supports_style_instructions=True)
        await Music(client).submit(
            model=MODEL, prompt="p", style_instructions="Warm and unhurried.", temperature=0.7
        )
        body = _body(client)
        assert body["style_instructions"] == "Warm and unhurried."
        assert body["temperature"] == 0.7

    @pytest.mark.asyncio
    async def test_run_forwards_both(self) -> None:
        client = _client(supports_temperature=True, supports_style_instructions=True)
        await Music(client).run(model=MODEL, prompt="p", style_instructions="Calm.", temperature=1)
        body = _body(client)
        assert body["style_instructions"] == "Calm."
        assert body["temperature"] == 1

    @pytest.mark.asyncio
    async def test_absent_when_unset(self) -> None:
        client = _client()
        await Music(client).submit(model=MODEL, prompt="p")
        body = _body(client)
        assert "style_instructions" not in body
        assert "temperature" not in body
        client.models.get.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_zero_temperature_is_sent(self) -> None:
        client = _client(supports_temperature=True, min_temperature=0, max_temperature=2)
        await Music(client).submit(model=MODEL, prompt="p", temperature=0)
        assert _body(client)["temperature"] == 0


class TestTemperaturePreflight:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [-0.1, 2.5])
    async def test_outside_declared_range_raises(self, value: float) -> None:
        client = _client(supports_temperature=True, min_temperature=0, max_temperature=2)
        with pytest.raises(ValueError, match="temperature"):
            await Music(client).submit(model=MODEL, prompt="p", temperature=value)
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [0, 1.3, 2])
    async def test_inside_declared_range_is_sent(self, value: float) -> None:
        client = _client(supports_temperature=True, min_temperature=0, max_temperature=2)
        await Music(client).submit(model=MODEL, prompt="p", temperature=value)
        assert _body(client)["temperature"] == value

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("bound", "value"), [({"max_temperature": 1}, 1.5), ({"min_temperature": 0.5}, 0.1)]
    )
    async def test_one_sided_bound_is_checked(self, bound: dict[str, float], value: float) -> None:
        client = _client(supports_temperature=True, **bound)
        with pytest.raises(ValueError, match="temperature"):
            await Music(client).submit(model=MODEL, prompt="p", temperature=value)
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_zero_below_declared_minimum_raises(self) -> None:
        client = _client(supports_temperature=True, min_temperature=0.5, max_temperature=2)
        with pytest.raises(ValueError, match="outside the range"):
            await Music(client).submit(model=MODEL, prompt="p", temperature=0)
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_missing_flag_defers_to_server(self) -> None:
        """The flag is sent only when true, but its absence is not proof of a 400."""
        client = _client()
        await Music(client).submit(model=MODEL, prompt="p", temperature=5)
        assert _body(client)["temperature"] == 5

    @pytest.mark.asyncio
    async def test_catalog_miss_defers_to_server(self) -> None:
        client = _client(catalog_miss=True)
        await Music(client).submit(model=MODEL, prompt="p", temperature=5)
        assert _body(client)["temperature"] == 5

    @pytest.mark.asyncio
    async def test_non_music_spec_defers_to_server(self) -> None:
        client = _client(model_type="tts", min_temperature=0, max_temperature=1)
        await Music(client).submit(model=MODEL, prompt="p", temperature=5)
        assert _body(client)["temperature"] == 5


class TestStyleInstructionsPreflight:
    @pytest.mark.asyncio
    async def test_over_declared_limit_raises(self) -> None:
        client = _client(supports_style_instructions=True, style_instructions_character_limit=5)
        with pytest.raises(ValueError, match="at most 5"):
            await Music(client).submit(model=MODEL, prompt="p", style_instructions="Too long")
        client.post.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_at_declared_limit_is_sent(self) -> None:
        client = _client(supports_style_instructions=True, style_instructions_character_limit=5)
        await Music(client).submit(model=MODEL, prompt="p", style_instructions="Calm.")
        assert _body(client)["style_instructions"] == "Calm."

    @pytest.mark.asyncio
    async def test_missing_flag_defers_to_server(self) -> None:
        client = _client()
        await Music(client).submit(model=MODEL, prompt="p", style_instructions="x" * 2000)
        assert _body(client)["style_instructions"] == "x" * 2000

    @pytest.mark.asyncio
    async def test_combined_style_violation_raises_with_valid_temperature(self) -> None:
        client = _client(
            supports_temperature=True,
            min_temperature=0,
            max_temperature=2,
            supports_style_instructions=True,
            style_instructions_character_limit=5,
        )
        with pytest.raises(ValueError, match="at most 5"):
            await Music(client).submit(
                model=MODEL, prompt="p", temperature=1, style_instructions="Too long"
            )
        client.post.assert_not_awaited()


class TestNonFiniteTemperature:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    async def test_rejected_before_sending(self, value: float) -> None:
        """Rejected even on a catalog miss, where the range preflight cannot run."""
        client = _client(catalog_miss=True)
        with pytest.raises(ValidationError):
            await Music(client).submit(model=MODEL, prompt="p", temperature=value)
        client.post.assert_not_awaited()


class TestModelSpecFields:
    def test_typed_fields_parse(self) -> None:
        spec = MusicModelSpec.model_validate(
            {
                "name": MODEL,
                "language_options": ["English (US)", "Spanish (Spain)"],
                "supports_temperature": True,
                "min_temperature": 0,
                "max_temperature": 2,
                "supports_style_instructions": True,
                "style_instructions_character_limit": 500,
            }
        )
        assert spec.language_options == ["English (US)", "Spanish (Spain)"]
        assert spec.supports_temperature is True
        assert spec.min_temperature == 0
        assert spec.max_temperature == 2
        assert spec.supports_style_instructions is True
        assert spec.style_instructions_character_limit == 500
        assert spec.model_extra == {}

    def test_flags_default_false_when_absent(self) -> None:
        spec = MusicModelSpec.model_validate({"name": MODEL})
        assert spec.supports_temperature is False
        assert spec.supports_style_instructions is False
        assert spec.min_temperature is None
        assert spec.max_temperature is None
        assert spec.style_instructions_character_limit is None
        assert spec.language_options is None
