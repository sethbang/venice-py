"""Model-deprecation headers on every response, and the x402 top-up settlement header.

The deprecation header values are the ones Venice sent on 2026-12-21: a model
scheduled for retirement (``deepseek-v4-flash-0731``) and a retired model whose
request a replacement served (``qwen3-4b``).
"""

from __future__ import annotations

import base64
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from multidict import CIMultiDict, CIMultiDictProxy

from venice_ai.core.models.base import VeniceBaseModel
from venice_ai.types.api.x402 import X402TopUpResponse

SCHEDULED = {
    "Sunset": "Wed, 23 Dec 2026 00:00:00 GMT",
    "x-venice-deprecated": "true",
    "x-venice-deprecated-replacement": "deepseek-v4-1-flash-1214",
    "x-venice-model-deprecation-date": "2026-12-23T00:00:00.000Z",
    "x-venice-model-deprecation-warning": "This model is scheduled for deprecation ...",
}
RETIRED = {
    "x-venice-deprecated": "true",
    "x-venice-deprecated-replacement": "openai-gpt-oss-120b",
    "x-venice-model-deprecation-date": "2026-03-29T00:00:00.000Z",
    "x-venice-model-deprecation-warning": "The model qwen3-4b has been retired, ...",
}


class _Model(VeniceBaseModel):
    pass


def _model_with(headers: dict[str, str]) -> _Model:
    model = _Model()
    model._response = SimpleNamespace(headers=CIMultiDictProxy(CIMultiDict(headers)))
    return model


def test_scheduled_deprecation_exposes_replacement_and_removal_date() -> None:
    info = _model_with(SCHEDULED).deprecation_info
    assert info is not None
    assert info.is_deprecated
    assert info.replacement_model_id == "deepseek-v4-1-flash-1214"
    assert info.removes_at == datetime(2026, 12, 23, tzinfo=UTC)
    assert info.starts_at is None


def test_retired_remap_has_replacement_and_no_removal_date() -> None:
    info = _model_with(RETIRED).deprecation_info
    assert info is not None
    assert info.replacement_model_id == "openai-gpt-oss-120b"
    assert info.removes_at is None


def test_deprecation_header_sets_starts_at() -> None:
    info = _model_with({**SCHEDULED, "Deprecation": "@1796083200"}).deprecation_info
    assert info is not None
    assert info.starts_at == datetime.fromtimestamp(1796083200, tz=UTC)


@pytest.mark.parametrize("value", ["true", "@", "@abc", "garbage"])
def test_unparseable_deprecation_header_is_none(value: str) -> None:
    info = _model_with({**SCHEDULED, "Deprecation": value}).deprecation_info
    assert info is not None
    assert info.starts_at is None


@pytest.mark.parametrize("value", ["", "not a date", "Wed, 99 Foo 2026"])
def test_unparseable_sunset_is_none(value: str) -> None:
    info = _model_with({**SCHEDULED, "Sunset": value}).deprecation_info
    assert info is not None
    assert info.removes_at is None


def test_deprecated_flag_alone_marks_the_model_deprecated() -> None:
    info = _model_with({"x-venice-deprecated": "true"}).deprecation_info
    assert info is not None
    assert info.is_deprecated


def test_replacement_alone_builds_the_info() -> None:
    info = _model_with({"x-venice-deprecated-replacement": "new-model"}).deprecation_info
    assert info is not None
    assert info.replacement_model_id == "new-model"
    assert info.is_deprecated


@pytest.mark.parametrize("value", ["true", "True", " TRUE "])
def test_deprecated_flag_is_case_and_space_insensitive(value: str) -> None:
    info = _model_with({"x-venice-deprecated": value}).deprecation_info
    assert info is not None
    assert info.deprecated is True


@pytest.mark.parametrize("value", ["false", "0", "yes"])
def test_a_flag_other_than_true_does_not_mark_deprecated(value: str) -> None:
    assert _model_with({"x-venice-deprecated": value}).deprecation_info is None
    info = _model_with({"x-venice-deprecated": value, "x-venice-model-deprecation-warning": "w"})
    assert info.deprecation_info is not None
    assert info.deprecation_info.deprecated is False


@pytest.mark.parametrize(
    "value",
    [
        "Wed, 23 Dec 99999999999999999999 00:00:00 GMT",
        "Wed, 99999999999999999999 Dec 2026 00:00:00 GMT",
        "Wed, 23 Dec 2026 00:00:99999999999999999999 GMT",
    ],
)
def test_overflowing_sunset_is_none_not_an_error(value: str) -> None:
    info = _model_with({**SCHEDULED, "Sunset": value}).deprecation_info
    assert info is not None
    assert info.removes_at is None


@pytest.mark.parametrize("value", ["@99999999999999999999", "@\u0661\u0662\u0663"])
def test_out_of_range_or_non_ascii_deprecation_is_none(value: str) -> None:
    info = _model_with({**SCHEDULED, "Deprecation": value}).deprecation_info
    assert info is not None
    assert info.starts_at is None


def test_endpoint_level_sunset_and_deprecation_alone_are_not_model_deprecation() -> None:
    headers = {"Sunset": "Wed, 16 Sep 2026 00:00:00 GMT", "Deprecation": "true"}
    assert _model_with(headers).deprecation_info is None


def test_no_deprecation_headers_is_none() -> None:
    assert _model_with({"x-venice-version": "1"}).deprecation_info is None


# ---- x402 top-up settlement ----

TOP_UP = {
    "success": True,
    "data": {"walletAddress": "w", "amountCredited": 5.0, "newBalance": 7.0, "paymentId": "p"},
}


def _top_up_with(headers: dict[str, str] | None) -> X402TopUpResponse:
    response = X402TopUpResponse.model_validate(TOP_UP)
    if headers is not None:
        response._response = SimpleNamespace(headers=CIMultiDictProxy(CIMultiDict(headers)))
    return response


def _b64(payload: object) -> str:
    return base64.b64encode(json.dumps(payload).encode()).decode()


def test_settlement_is_decoded_from_payment_response() -> None:
    header = _b64(
        {"success": True, "network": "eip155:8453", "payer": "0xabc", "transaction": "0xdef"}
    )
    settlement = _top_up_with({"PAYMENT-RESPONSE": header}).settlement
    assert settlement is not None
    assert settlement.success is True
    assert settlement.network == "eip155:8453"
    assert settlement.payer == "0xabc"
    assert settlement.transaction == "0xdef"


def test_settlement_keeps_unknown_keys() -> None:
    settlement = _top_up_with(
        {"payment-response": _b64({"transaction": "t", "extra": 1})}
    ).settlement
    assert settlement is not None
    assert settlement.transaction == "t"
    assert settlement.model_extra == {"extra": 1}


@pytest.mark.parametrize(
    "value",
    ["", "not base64!!", base64.b64encode(b"not json").decode(), _b64(["a", "list"])],
)
def test_undecodable_settlement_is_none(value: str) -> None:
    assert _top_up_with({"payment-response": value}).settlement is None


def test_settlement_is_none_without_the_header_or_headers() -> None:
    assert _top_up_with({"x-venice-version": "1"}).settlement is None
    assert _top_up_with(None).settlement is None


def test_top_up_response_still_accepts_unknown_body_fields() -> None:
    response = X402TopUpResponse.model_validate({**TOP_UP, "brandNew": 1})
    assert response.model_extra == {"brandNew": 1}


@pytest.mark.asyncio
async def test_top_up_returns_the_settlement_from_the_wire() -> None:
    from aiohttp import web

    from venice_ai import VeniceClient

    header = _b64({"success": True, "network": "solana", "transaction": "sig123"})

    async def handler(request: web.Request) -> web.StreamResponse:
        assert request.headers.get("X-402-Payment") == "signed"
        return web.json_response(TOP_UP, headers={"PAYMENT-RESPONSE": header})

    app = web.Application()
    app.router.add_route("POST", "/{tail:.*}", handler)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        async with VeniceClient(api_key="k", base_url=f"http://127.0.0.1:{port}") as client:
            response = await client.x402.top_up(payment_header="signed")
    finally:
        await runner.cleanup()

    assert response.data.amountCredited == 5.0
    assert response.settlement is not None
    assert response.settlement.transaction == "sig123"


def test_sunset_with_unknown_zone_is_utc_aware() -> None:
    info = _model_with({**SCHEDULED, "Sunset": "Wed, 23 Dec 2026 00:00:00 -0000"}).deprecation_info
    assert info is not None
    assert info.removes_at == datetime(2026, 12, 23, tzinfo=UTC)
    assert info.removes_at is not None and info.removes_at.tzinfo is not None


# Encodes to standard base64 with both "+" and "/", and with "=" padding.
AWKWARD = json.dumps({"transaction": "a?>b", "payer": "????>"}).encode()


def test_awkward_payload_exercises_every_alphabet_difference() -> None:
    standard = base64.b64encode(AWKWARD).decode()
    urlsafe = base64.urlsafe_b64encode(AWKWARD).decode()
    assert "+" in standard and "/" in standard and standard.endswith("=")
    assert "-" in urlsafe and "_" in urlsafe


@pytest.mark.parametrize("variant", ["standard", "unpadded", "urlsafe", "urlsafe-unpadded"])
def test_settlement_accepts_every_base64_variant(variant: str) -> None:
    encode = base64.urlsafe_b64encode if variant.startswith("urlsafe") else base64.b64encode
    header = encode(AWKWARD).decode()
    if variant.endswith("unpadded"):
        header = header.rstrip("=")
    settlement = _top_up_with({"payment-response": header}).settlement
    assert settlement is not None
    assert settlement.transaction == "a?>b"


def test_settlement_with_wrongly_typed_fields_is_none() -> None:
    header = _b64({"success": "settled", "transaction": ["not", "a", "string"]})
    assert _top_up_with({"payment-response": header}).settlement is None
