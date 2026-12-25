"""Venice AI Responses API resource (beta).

Wraps ``POST /responses``, which accepts requests in OpenAI's Responses API
format. The endpoint is currently tagged beta by Venice; request and response
shapes may change without notice.

Unlike ``/chat/completions``, this endpoint returns a typed ``output`` array
containing ``reasoning``, ``message``, ``function_call``,
``custom_tool_call``, ``tool_search_call``, and ``web_search_call`` blocks.
It is stateless — each request is independent
and no conversation state is persisted between calls. E2EE-capable models
are not supported; use ``client.chat.completions.create(..., e2ee=True)``.

Streaming is supported via Server-Sent Events when ``stream=True``; the
returned :class:`~venice_ai.streaming.Stream` yields
:class:`~venice_ai.types.api.responses.ResponsesStreamEvent` chunks.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import aiohttp

from .._resource import APIResource
from ..exceptions import InvalidRequestError
from ..streaming import Stream, _ResponseSlot
from ..types.api.requests.common import Tool
from ..types.api.requests.responses import (
    PromptCacheRetention,
    ResponsesInputItem,
    ResponsesRequest,
    ResponsesTextConfig,
    ResponsesTool,
    ResponsesToolChoice,
)
from ..types.api.responses import ResponsesResponse, ResponsesStreamEvent

if TYPE_CHECKING:
    from .._client import VeniceClient  # noqa: F401

logger = logging.getLogger(__name__)

__all__ = ["Responses"]


def _refuse_enable_e2ee(body: dict[str, Any]) -> None:
    """Refuse a /responses body whose ``enable_e2ee`` is not absent or ``False``.

    Runs on the built body, after the request model has coerced values such as
    ``1`` or ``"true"`` to ``True``, so it also sees values that skipped
    validation (``VeniceParameters.model_construct`` or a loosened subclass).

    Raises:
        InvalidRequestError: ``enable_e2ee`` is on the wire with any value other
            than ``False`` or ``None``. The message does not quote the value.
    """
    wire = body.get("venice_parameters")
    if not isinstance(wire, dict):
        return
    value = wire.get("enable_e2ee")
    if value is None or value is False:
        return
    raise InvalidRequestError(
        "E2EE is not supported on /responses; use client.chat.completions.create(..., e2ee=True)",
        request=None,
        response=None,
        body=None,
    )


class Responses(APIResource["VeniceClient"]):
    """Access the Venice Responses API (beta).

    Access via :attr:`VeniceClient.responses`.
    """

    @overload
    async def create(
        self,
        *,
        model: str,
        input: str | Sequence[ResponsesInputItem],  # noqa: A002 - matches API field name
        instructions: str | None = None,
        include: list[str] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        fallbacks: list[dict[str, str]] | None = None,
        reasoning: Any | None = None,
        parallel_tool_calls: bool | None = None,
        tools: Sequence[Tool | ResponsesTool] | None = None,
        tool_choice: ResponsesToolChoice | None = None,
        prompt_cache_retention: PromptCacheRetention | None = None,
        web_search: bool | None = None,
        text: ResponsesTextConfig | dict[str, Any] | None = None,
        venice_parameters: Any | None = None,
        anon_user_id: str | None = None,
        stream: Literal[False] = False,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> ResponsesResponse: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        input: str | Sequence[ResponsesInputItem],  # noqa: A002 - matches API field name
        instructions: str | None = None,
        include: list[str] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        fallbacks: list[dict[str, str]] | None = None,
        reasoning: Any | None = None,
        parallel_tool_calls: bool | None = None,
        tools: Sequence[Tool | ResponsesTool] | None = None,
        tool_choice: ResponsesToolChoice | None = None,
        prompt_cache_retention: PromptCacheRetention | None = None,
        web_search: bool | None = None,
        text: ResponsesTextConfig | dict[str, Any] | None = None,
        venice_parameters: Any | None = None,
        anon_user_id: str | None = None,
        stream: Literal[True],
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> Stream[ResponsesStreamEvent]: ...

    @overload
    async def create(
        self,
        *,
        model: str,
        input: str | Sequence[ResponsesInputItem],  # noqa: A002 - matches API field name
        instructions: str | None = None,
        include: list[str] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        fallbacks: list[dict[str, str]] | None = None,
        reasoning: Any | None = None,
        parallel_tool_calls: bool | None = None,
        tools: Sequence[Tool | ResponsesTool] | None = None,
        tool_choice: ResponsesToolChoice | None = None,
        prompt_cache_retention: PromptCacheRetention | None = None,
        web_search: bool | None = None,
        text: ResponsesTextConfig | dict[str, Any] | None = None,
        venice_parameters: Any | None = None,
        anon_user_id: str | None = None,
        stream: bool,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> ResponsesResponse | Stream[ResponsesStreamEvent]: ...

    async def create(
        self,
        *,
        model: str,
        input: str | Sequence[ResponsesInputItem],  # noqa: A002 - matches API field name
        instructions: str | None = None,
        include: list[str] | None = None,
        max_output_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        fallbacks: list[dict[str, str]] | None = None,
        reasoning: Any | None = None,
        parallel_tool_calls: bool | None = None,
        tools: Sequence[Tool | ResponsesTool] | None = None,
        tool_choice: ResponsesToolChoice | None = None,
        prompt_cache_retention: PromptCacheRetention | None = None,
        web_search: bool | None = None,
        text: ResponsesTextConfig | dict[str, Any] | None = None,
        venice_parameters: Any | None = None,
        anon_user_id: str | None = None,
        stream: bool = False,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> ResponsesResponse | Stream[ResponsesStreamEvent]:
        """Create a response using the Responses API (beta).

        Wraps ``POST /api/v1/responses``. Each call is stateless - no
        conversation history is persisted between requests.

        Args:
            model: Model ID. E2EE-capable models are not supported; use
                ``client.chat.completions.create(..., e2ee=True)``.
            input: Prompt - either a plain string or a list of structured
                input items (messages, reasoning items, tool calls and their
                outputs) as documented in the OpenAI Responses API. Items can
                be dicts or the typed ``ResponsesInput*`` models
                (``custom_tool_call``, ``custom_tool_call_output``,
                ``additional_tools``, ``tool_search_call``,
                ``tool_search_output``, ``web_search_call``).
            instructions: System instructions, applied before ``input``.
            include: Additional response fields to include.
            max_output_tokens: Maximum tokens to generate.
            temperature: Sampling temperature (0-2).
            top_p: Nucleus sampling (0-1).
            fallbacks: Anthropic beta parameter for Claude Fable 5 server-side
                refusal fallback. Array of ``{"model": ...}`` objects (max 10).
                Forwarded only for direct Anthropic routes; ignored otherwise.
            reasoning: Nested reasoning config (``{"effort": "...",
                "summary": "..."}`` or ``ReasoningConfig``).
            parallel_tool_calls: Whether the model may call more than one
                tool in a single turn.
            tools: Tool definitions: function tools (``Tool`` or
                ``ResponsesFunctionTool``, which adds ``defer_loading``), a
                client-executed ``ResponsesToolSearchTool``, or dicts for
                other types (``web_search``, ``x_search``,
                ``code_interpreter``, ``file_search``,
                ``computer_use_preview``).
            tool_choice: ``"auto" | "none" | "required"``, a named tool
                ``{"type": "function" | "custom", "name": ..., "namespace": ...}``,
                or ``{"type": "function", "function": {"name": ...}}``.
            prompt_cache_retention: Prompt cache retention for supported
                OpenAI models: ``"in_memory"``, ``"24h"``, ``"default"``, or
                ``"extended"``. ``"24h"`` and ``"extended"`` keep cached
                prefixes for up to 24 hours.
            web_search: Enable web search for this request.
            text: Text output options. ``format`` requests structured output:
                ``{"format": {"type": "json_schema", "name": ..., "schema": ...}}``
                or ``{"format": {"type": "json_object"}}``. The output stays a
                JSON string in the message text. A model without structured
                output support returns 400.
            venice_parameters: Venice-specific request parameters. Only the
                fields set here are sent.
            stream: When ``True``, returns an async iterator of
                :class:`ResponsesStreamEvent` chunks parsed from
                Server-Sent Events, whose ``headers`` holds the response
                headers from the first event on. Default ``False`` returns a single
                :class:`ResponsesResponse`.
            timeout: Timeout for this request, overriding the client's: seconds,
                or an ``aiohttp.ClientTimeout``. It is not sent to the API.
                Seconds limit the whole request, a stream's full duration
                included. To limit only the silence between events, pass
                ``aiohttp.ClientTimeout(total=None, sock_read=30)``. That
                limit starts once the request body is sent, and again for each
                retried attempt.

        Returns:
            :class:`ResponsesResponse` with typed ``output`` blocks
            (reasoning, message, function_call, custom_tool_call,
            tool_search_call, web_search_call), or an
            ``Stream[ResponsesStreamEvent]`` when ``stream=True``.

        Raises:
            InvalidRequestError: If parameters fail server-side validation
                (e.g. malformed ``input``, unsupported tool type, or an
                E2EE-capable model is supplied), or, before any network call,
                if ``venice_parameters.enable_e2ee`` is anything other than
                absent, ``None`` or ``False``: /responses does not support
                E2EE, so the input would be sent in plaintext.
            AuthenticationError: If the API key is missing or invalid.
            PermissionDeniedError: If the account lacks access to the
                Responses API or the requested model.
            NotFoundError: If the model id is unknown.
            RateLimitError: If account-level rate limits are exceeded.
            APIError: For other HTTP-level failures.

        Example:

            .. code-block:: python

                from venice_ai import VeniceClient

                async with VeniceClient() as client:
                    model = await client.models.resolve_chat()
                    response = await client.responses.create(
                        model=model,
                        input="Summarize the Treaty of Versailles in two sentences.",
                        max_output_tokens=200,
                    )
                    for block in response.output:
                        if block.type == "message":
                            print(block.content)
        """
        request = ResponsesRequest(
            model=model,
            input=input if isinstance(input, str) else list(input),
            instructions=instructions,
            include=include,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            top_p=top_p,
            fallbacks=fallbacks,
            reasoning=reasoning,
            parallel_tool_calls=parallel_tool_calls,
            tools=list(tools) if tools is not None else None,
            tool_choice=tool_choice,
            prompt_cache_retention=prompt_cache_retention,
            web_search=web_search,
            text=cast("ResponsesTextConfig | None", text),
            venice_parameters=venice_parameters,
            anon_user_id=anon_user_id,
        )
        body = request.model_dump(exclude_none=True, by_alias=True)
        # Only the venice_parameters the caller set go on the wire, so a default
        # on the model cannot contradict web_search=True. /responses documents
        # only a subset of them; the SDK reuses the shared chat VeniceParameters
        # model, so drop the chat-only keys the Responses endpoint does not
        # document (swagger ResponsesRequest).
        body.pop("venice_parameters", None)
        if request.venice_parameters is not None:
            _vp = request.venice_parameters.to_wire()
            for _k in (
                "strip_thinking_response",
                "disable_thinking",
                "return_search_results_as_documents",
                "enable_x_search",
            ):
                _vp.pop(_k, None)
            if _vp:
                body["venice_parameters"] = _vp
        _refuse_enable_e2ee(body)

        if stream:
            body["stream"] = True
            slot = _ResponseSlot()
            raw_iterator = self._client._stream_request(
                method="POST",
                path="responses",
                json_data=body,
                cast_to=ResponsesStreamEvent,
                timeout=timeout,
                on_response=slot.set,
            )
            events = Stream(raw_iterator, client=self._client)
            events._response_slot = slot
            return events

        return await self._client.post(
            "responses", json_data=body, cast_to=ResponsesResponse, timeout=timeout
        )
