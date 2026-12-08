"""CLI ``--safe-mode/--no-safe-mode`` for ``api-keys create``.

Without either flag ``safeMode`` must stay off the request body so the server
default applies; each flag sends its boolean.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from click.testing import CliRunner

from venice_ai.cli import config as cli_config
from venice_ai.cli.cli import cli


def _invoke(args: list[str]) -> tuple[Any, dict[str, Any]]:
    fake = MagicMock(return_value=None)
    with (
        patch("venice_ai.cli.commands.api_keys._create_key_async", fake),
        patch("venice_ai.cli.commands.api_keys.asyncio.run"),
    ):
        result = CliRunner().invoke(cli, ["api-keys", "create", "--name", "k", *args])
    kwargs: dict[str, Any] = dict(fake.call_args.kwargs) if fake.call_args else {}
    return result, kwargs


@pytest.mark.parametrize(
    ("args", "expected"),
    [([], None), (["--safe-mode"], True), (["--no-safe-mode"], False)],
    ids=["unset", "on", "off"],
)
def test_flag_is_tri_state(args: list[str], expected: bool | None) -> None:
    result, kwargs = _invoke(args)
    assert result.exit_code == 0, result.output
    assert kwargs["safe_mode"] is expected


@asynccontextmanager
async def _serve(seen: list[bytes]) -> AsyncIterator[str]:
    async def handler(request: web.Request) -> web.Response:
        body = await request.read()
        seen.append(body)
        data: dict[str, Any] = {
            "id": "key_1",
            "apiKey": "vn_secret",
            "apiKeyType": "INFERENCE",
            "description": "k",
            "consumptionLimit": {},
        }
        sent = json.loads(body)
        if "safeMode" in sent:
            data["safeMode"] = sent["safeMode"]
        return web.json_response({"success": True, "data": data})

    app = web.Application()
    app.router.add_route("POST", "/api/v1/api_keys", handler)
    runner = web.AppRunner(app, shutdown_timeout=0.1)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    try:
        yield f"http://127.0.0.1:{port}/api/v1"
    finally:
        await runner.cleanup()


async def test_body_and_output_against_local_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from venice_ai.cli.commands.api_keys import _create_key_async

    seen: list[bytes] = []
    async with _serve(seen) as base:
        monkeypatch.setattr(
            cli_config, "get_client_kwargs", lambda: {"api_key": "sk-test", "base_url": base}
        )
        ctx = SimpleNamespace(obj={"plain": True})
        await _create_key_async(ctx, name="k", output_json=True)
        unset_out = json.loads(capsys.readouterr().out)
        await _create_key_async(ctx, name="k", safe_mode=True, output_json=True)
        on_out = json.loads(capsys.readouterr().out)
        await _create_key_async(ctx, name="k", safe_mode=False)
        plain_out = capsys.readouterr().out

    assert b"safeMode" not in seen[0]
    assert json.loads(seen[1])["safeMode"] is True
    assert json.loads(seen[2])["safeMode"] is False
    assert unset_out["safeMode"] is None
    assert on_out["safeMode"] is True
    assert "Safe mode:   off" in plain_out


@pytest.mark.parametrize(
    ("safe_mode", "expected"),
    [(True, "Safe mode:   on"), (False, "Safe mode:   off"), (None, None)],
    ids=["on", "off", "unset"],
)
async def test_rich_panel_shows_safe_mode(
    monkeypatch: pytest.MonkeyPatch, safe_mode: bool | None, expected: str | None
) -> None:
    from rich.panel import Panel

    from venice_ai.cli.commands import api_keys as api_keys_cmd

    seen: list[bytes] = []
    async with _serve(seen) as base:
        monkeypatch.setattr(
            cli_config, "get_client_kwargs", lambda: {"api_key": "sk-test", "base_url": base}
        )
        with patch.object(api_keys_cmd, "console") as console:
            await api_keys_cmd._create_key_async(
                SimpleNamespace(obj={"plain": False}), name="k", safe_mode=safe_mode
            )

    (panel,), _ = console.print.call_args
    assert isinstance(panel, Panel)
    text = str(panel.renderable)
    if expected is None:
        assert "Safe mode" not in text
    else:
        assert expected in text
