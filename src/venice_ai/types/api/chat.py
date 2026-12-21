"""
Chat completion models for Venice AI API.

This module contains comprehensive Pydantic models for chat completion responses,
including streaming, tool calling, and Venice-specific features.
"""

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Final, Generic, TypeVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    SerializerFunctionWrapHandler,
    ValidationError,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_serializer,
)

from ...core.models.common import (
    KNOWN_WEB_SEARCH_MODES,
    KNOWN_WEB_SEARCH_PROVIDERS,
    ImageContent,
    ImageUrl,
    TextContent,
    VeniceBaseModel,
    VeniceParametersResponse,
)
from ..identifiers import ModelId
from .common import CompletionTokensDetails, PromptTokensDetails, WebSearchCitation

if TYPE_CHECKING:
    from ...tee.types import TeeTrust
    from .models import LLMModelPricing

_T = TypeVar("_T", bound=BaseModel)
_ParsedT = TypeVar("_ParsedT", bound=BaseModel, covariant=True)

# ============================================================================
# Tool Call Models (Response DTOs)
# ============================================================================


class ToolCallFunction(BaseModel):
    """Function call details in a tool call response."""

    model_config = ConfigDict(extra="allow")

    name: str = Field(..., description="The name of the function to call")
    arguments: str = Field(
        ..., description="The arguments to call the function with, as JSON string"
    )

    @property
    def arguments_dict(self) -> dict[str, Any]:
        """Return :attr:`arguments` parsed as a JSON object.

        Convenience for the common case of dispatching tool calls — saves a
        manual ``json.loads(call.function.arguments)`` at every call site.

        :raises json.JSONDecodeError: If :attr:`arguments` is not valid JSON.
        :raises TypeError: If the parsed JSON is not an object (e.g. a bare
            list or string), since tool arguments are always object-shaped.
        """
        parsed = json.loads(self.arguments)
        if not isinstance(parsed, dict):
            raise TypeError(
                f"Tool call arguments must decode to a JSON object, got {type(parsed).__name__}"
            )
        return parsed

    def parse_as(self, model: type[_T]) -> _T:
        """Parse :attr:`arguments` into a Pydantic model.

        Mirror of :meth:`ChatCompletionResponse.parse_as` for typed
        tool-call dispatch — saves manual
        ``model.model_validate_json(call.function.arguments)`` at every
        call site.

        :param model: A Pydantic ``BaseModel`` subclass to validate against.
        :return: A validated instance of *model*.
        :raises pydantic.ValidationError: If :attr:`arguments` is not valid
            JSON or doesn't satisfy the schema (Pydantic surfaces both as
            ``ValidationError`` from :meth:`BaseModel.model_validate_json`).
        """
        return model.model_validate_json(self.arguments)


class ToolCall(BaseModel):
    """Tool call made by the model in a chat completion response.

    A ``"function"`` call carries :attr:`function`. A call of another type
    (for example a ``"custom"`` tool call) has ``function`` set to ``None`` and
    keeps its own payload in :attr:`model_extra`, e.g. ``call.model_extra["custom"]``.
    """

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="The ID of the tool call")
    type: str = Field(..., description='The type of the tool call, e.g. ``"function"``')
    function: ToolCallFunction | None = Field(
        default=None,
        description='The function that the model called; ``None`` for a non-``"function"`` call',
    )


# ============================================================================
# Chat Completions Response Models
# ============================================================================


class ChatMessageTextContent(TextContent):
    """A text part of a message returned by the API.

    Unlike :class:`TextContent`, which validates what you send, it keeps fields
    the SDK does not model and accepts an empty ``text``.
    """

    model_config = ConfigDict(extra="allow")

    text: str = Field(..., description="The text content; ``null`` from the API reads as empty")
    # Widened from CacheControlInput on purpose: an echo must not fail the
    # response, while requests keep the typed type/ttl values.
    cache_control: dict[str, Any] | None = Field(  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleVariableOverride]
        default=None, description="Cache control echoed by the API, as sent"
    )

    @field_validator("text", mode="before")
    @classmethod
    def _null_text_is_empty(cls, v: Any) -> Any:
        return "" if v is None else v


class ChatMessageImageUrl(ImageUrl):
    """The ``image_url`` of an image part returned by the API.

    ``detail`` is a plain ``str`` here so a detail level added by the server
    does not fail the whole response; :data:`ImageDetail` lists the known ones.
    """

    model_config = ConfigDict(extra="allow")

    # Widened from ImageDetail on purpose: a response must accept values the
    # SDK has not seen, while ImageUrl keeps the closed set for requests.
    detail: str | None = Field(default=None, description="Image detail level")  # type: ignore[assignment]


class ChatMessageImageContent(ImageContent):
    """An image part of a message returned by the API.

    Unlike :class:`ImageContent`, it keeps fields the SDK does not model.
    """

    model_config = ConfigDict(extra="allow")

    # Narrowed on purpose so API image parts carry ChatMessageImageUrl; pyright
    # flags any narrowing of a mutable field's declared type.
    image_url: ChatMessageImageUrl = Field(  # pyright: ignore[reportIncompatibleVariableOverride]
        ..., description="Image URL information"
    )
    # Widened from CacheControlInput on purpose: an echo must not fail the
    # response, while requests keep the typed type/ttl values.
    cache_control: dict[str, Any] | None = Field(  # type: ignore[assignment]  # pyright: ignore[reportIncompatibleVariableOverride]
        default=None, description="Cache control echoed by the API, as sent"
    )


ChatMessageContentPart = Annotated[
    ChatMessageTextContent | ChatMessageImageContent | TextContent | ImageContent | dict[str, Any],
    Field(union_mode="left_to_right"),
]
"""One part of a :class:`ChatMessage`'s ``content`` list.

A text or image part from the API parses into :class:`ChatMessageTextContent`
or :class:`ChatMessageImageContent`; a part of a type the SDK does not know
stays a plain ``dict`` instead of failing the whole response. ``TextContent``
and ``ImageContent`` instances you build yourself are kept as they are.
"""


class ChatMessage(BaseModel):
    """Base chat message model representing a message in a chat conversation.

    Can represent messages from users, assistants, system, or tools with
    optional multimodal content support (text and images).
    """

    model_config = ConfigDict(extra="allow")

    role: str
    """The role of the message sender.

    Valid values:
    * ``"system"``: System instructions or context
    * ``"user"``: User input message
    * ``"assistant"``: AI assistant response
    * ``"tool"``: Tool/function call result
    """

    content: str | list[ChatMessageContentPart] | None = None
    """The content of the message.

    Can be:
    * A string for plain text messages
    * A list of content parts: text and image parts parse into
      :class:`ChatMessageTextContent` / :class:`ChatMessageImageContent`
      (subclasses of :class:`TextContent` / :class:`ImageContent`), and a part
      of a type the SDK does not know stays a ``dict``
    * ``None`` for messages that only contain tool calls
    """

    name: str | None = None
    """Optional name identifier for the message sender.

    Can be used to distinguish between multiple users or to name
    tool calls. Useful in multi-user conversations or for tracking
    specific participants.
    """

    reasoning_content: str | None = None
    """Content from reasoning/thinking models showing thought process.

    For models with reasoning capabilities (like DeepSeek R1), contains
    the model's internal reasoning steps before generating the final
    answer. Only present when using reasoning models.
    """

    tool_calls: list[ToolCall] | None = None
    """List of tool/function calls made by the assistant.

    Present when the model decides to call one or more functions/tools.
    Each tool call includes the function name and arguments. Client must
    execute these calls and return results via tool messages.
    """

    reasoning_details: list[Any] | None = None
    """Structured reasoning blocks emitted by reasoning-capable models.

    The API instructs clients to pass these back verbatim on subsequent
    turns to preserve thought signatures, so they must survive the round
    trip rather than being dropped on parse.
    """

    thought_signature: str | None = None
    """Opaque signature some models (Gemini) put on a text reply.

    Pass it back on the next turn, as :meth:`AssistantMessage.from_response`
    does. On a tool-calling reply it arrives inside each ``tool_calls`` entry
    instead.
    """


class LogProbToken(BaseModel):
    """Log probability information for a token"""

    model_config = ConfigDict(extra="allow")

    token: str = Field(..., description="The token string")
    logprob: float = Field(..., description="The log probability of this token")
    bytes: list[int] | None = Field(default=None, description="Raw bytes of the token")
    top_logprobs: list["LogProbToken"] | None = Field(
        default=None, description="Top tokens considered with their log probabilities"
    )


class ChatChoiceLogprobs(BaseModel):
    """Log probabilities of a completion choice, in whichever form the server sent.

    The API's specification describes one flat token (``token``, ``logprob``,
    ``bytes``, ``top_logprobs``). OpenAI-compatible servers send
    ``{"content": [...]}``, one entry per token. :attr:`tokens` reads either.

    A value :attr:`tokens` cannot read does not fail the response: :attr:`tokens`
    is empty and :attr:`raw` holds what was sent, including a mapping of other keys
    such as the legacy ``{"tokens": [...], "token_logprobs": [...]}``. The
    :attr:`tokens` property hides a server's own ``tokens`` key: read that through
    :attr:`raw`, or through ``model_extra["tokens"]`` when it came beside a form
    :attr:`tokens` can read.
    """

    model_config = ConfigDict(extra="allow")

    token: str | None = Field(default=None, description="The token string (flat form)")
    logprob: float | None = Field(
        default=None, description="The log probability of this token (flat form)"
    )
    bytes: list[int] | None = Field(default=None, description="Raw bytes of the token (flat form)")
    top_logprobs: list[LogProbToken] | None = Field(
        default=None, description="Top tokens considered at this position (flat form)"
    )
    content: list[LogProbToken] | None = Field(
        default=None, description="One entry per token (OpenAI-compatible form)"
    )

    _raw: Any = PrivateAttr(default=None)

    @property
    def tokens(self) -> list[LogProbToken]:
        """Every token this holds, in order, from either form."""
        if self.content is not None:
            return self.content
        if self.token is None or self.logprob is None:
            return []
        return [
            LogProbToken(
                token=self.token,
                logprob=self.logprob,
                bytes=self.bytes,
                top_logprobs=self.top_logprobs,
            )
        ]

    @property
    def raw(self) -> Any:
        """The value sent, when :attr:`tokens` cannot read it; otherwise ``None``."""
        return self._raw

    @model_serializer(mode="wrap")
    def _serialize_as_received(self, handler: SerializerFunctionWrapHandler) -> Any:
        return handler(self) if self._raw is None else self._raw


KNOWN_FINISH_REASONS: Final[tuple[str, ...]] = (
    "stop",
    "length",
    "tool_calls",
    "content_filter",
)
"""``finish_reason`` values this SDK release knows about.

:attr:`ChatChoice.finish_reason` and
:attr:`~venice_ai.types.api.streaming.ChatCompletionChunkChoice.finish_reason`
are plain ``str`` so a reason the server adds later is preserved rather than
failing the whole response parse. Narrow against this tuple when branching on
a known reason.
"""


class ChatChoice(BaseModel):
    """Chat completion choice object representing a single completion result.

    When multiple completions are requested (n > 1), each choice represents
    one possible completion. Contains the generated message and metadata.
    """

    model_config = ConfigDict(extra="allow")

    index: int = Field(..., description="The index of the choice in the list")
    message: ChatMessage = Field(..., description="Assistant message response")
    finish_reason: str | None = Field(
        ...,
        description=(
            "The reason the completion finished, e.g. ``'stop'``, ``'length'``, "
            "``'tool_calls'`` or ``'content_filter'``. Known values are in "
            "KNOWN_FINISH_REASONS."
        ),
    )
    logprobs: ChatChoiceLogprobs | None = None
    """Log probability information for tokens in this completion.

    Only present if ``logprobs`` parameter was set to ``True`` in the
    request. Contains probability information for understanding model
    confidence in token selections. Read ``logprobs.tokens``, which works for
    both forms a server may send.
    """

    stop_reason: str | None = Field(default=None, description="The reason the completion stopped")

    @field_validator("logprobs", mode="wrap")
    @classmethod
    def _keep_unexpected_logprobs(cls, v: Any, handler: ValidatorFunctionWrapHandler) -> Any:
        if isinstance(v, LogProbToken):
            v = v.model_dump()
        try:
            parsed = handler(v)
        except ValidationError:
            unparsed = ChatChoiceLogprobs()
            unparsed._raw = v
            return unparsed
        if v and isinstance(v, dict) and parsed.content is None and not parsed.tokens:
            parsed._raw = v
        return parsed

    @field_validator("stop_reason", mode="before")
    @classmethod
    def _coerce_stop_reason(cls, v: Any) -> str | None:
        if v is None:
            return None
        return str(v)


class ChatUsage(BaseModel):
    """Token usage information"""

    model_config = ConfigDict(extra="allow")

    prompt_tokens: int = Field(..., description="The number of tokens in the prompt")
    completion_tokens: int = Field(..., description="The number of tokens in the completion")
    total_tokens: int = Field(..., description="The total number of tokens used")
    prompt_tokens_details: PromptTokensDetails | None = Field(
        default=None, description="Breakdown of tokens used in the prompt"
    )
    completion_tokens_details: CompletionTokensDetails | None = Field(
        default=None,
        description=(
            "Breakdown of tokens generated in the completion. Populated by reasoning "
            "models (reasoning_tokens) and multi-modal output models (audio_tokens, "
            "image_tokens)."
        ),
    )
    cache_read_input_tokens: int | None = Field(
        default=None,
        description=(
            "Top-level count of prompt tokens served from the prompt cache. Mirrors "
            "``prompt_tokens_details.cached_tokens`` on models that emit it."
        ),
    )
    cache_creation_input_tokens: int | None = Field(
        default=None,
        description=(
            "Top-level count of prompt tokens written to the prompt cache (cache "
            "write), charged at a premium rate by some providers. Mirrors "
            "``prompt_tokens_details.cache_creation_input_tokens`` on models that emit it."
        ),
    )

    @property
    def cached_tokens(self) -> int:
        """Prompt tokens served from the prompt cache (cache read), ``0`` if none.

        Reads ``prompt_tokens_details.cached_tokens``, falling back to the
        top-level ``cache_read_input_tokens`` mirror. The two carry the same
        count when both are sent, so they are never added together. Venice
        omits the breakdown entirely on some models when nothing was cached;
        that reads as ``0``, not as "this model does not cache".
        """
        details = self.prompt_tokens_details
        nested = details.cached_tokens if details is not None else None
        if nested is not None:
            return nested
        return self.cache_read_input_tokens or 0

    @property
    def cache_write_tokens(self) -> int:
        """Prompt tokens written to the prompt cache (cache write), ``0`` if none.

        Reads ``prompt_tokens_details.cache_creation_input_tokens``, falling
        back to the top-level ``cache_creation_input_tokens`` mirror and then
        to ``prompt_tokens_details.cache_write_tokens``. This is the total
        across TTLs; :attr:`cache_write_5m_tokens` and
        :attr:`cache_write_1h_tokens` split it when the model reports a split.
        A count of ``0`` reads as absent and falls through to the next source,
        the same way :func:`~venice_ai.costs.calculate_completion_cost` reads it.
        """
        details = self.prompt_tokens_details
        candidates = (
            details.cache_creation_input_tokens if details is not None else None,
            self.cache_creation_input_tokens,
            details.cache_write_tokens if details is not None else None,
        )
        for value in candidates:
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return value
        return 0

    @property
    def cache_write_5m_tokens(self) -> int:
        """Prompt tokens written to the cache with a 5-minute TTL, ``0`` if none.

        Reads ``prompt_tokens_details.cache_creation_5m_input_tokens``. A model
        that reports no TTL split reads as ``0`` here even when
        :attr:`cache_write_tokens` is not.
        """
        details = self.prompt_tokens_details
        if details is None:
            return 0
        return details.cache_creation_5m_input_tokens or 0

    @property
    def cache_write_1h_tokens(self) -> int:
        """Prompt tokens written to the cache with a 1-hour TTL, ``0`` if none.

        Reads ``prompt_tokens_details.cache_creation_1h_input_tokens``. These
        tokens bill at the model's ``cache_write_1h`` rate.
        """
        details = self.prompt_tokens_details
        if details is None:
            return 0
        return details.cache_creation_1h_input_tokens or 0

    def __str__(self) -> str:
        """Concise human-readable summary, suitable for logs and notebooks.

        Includes cache and reasoning-token breakdowns when present::

            >>> str(response.usage)
            'prompt: 1234 / completion: 567 / total: 1801'

            >>> # with cache reads and reasoning tokens
            'prompt: 1234 (cache read: 1100, write: 0) / completion: 567 (reasoning: 200) / total: 1801'
        """
        parts: list[str] = []
        prompt = f"prompt: {self.prompt_tokens}"
        cached, written = self.cached_tokens, self.cache_write_tokens
        if cached or written:
            prompt += f" (cache read: {cached}, write: {written})"
        parts.append(prompt)

        completion = f"completion: {self.completion_tokens}"
        details = self.completion_tokens_details
        if details is not None and getattr(details, "reasoning_tokens", None):
            completion += f" (reasoning: {details.reasoning_tokens})"
        parts.append(completion)

        parts.append(f"total: {self.total_tokens}")
        return " / ".join(parts)


# WebSearchCitation and VeniceParameters are imported from base and requests.common
# to avoid duplicate definitions


class ChatCost(BaseModel):
    """Request cost split by billing currency.

    Carried as the top-level ``cost`` field on a non-streaming chat completion
    response. ``diem``/``usd`` are left optional (rather than required) so a
    response assembled from stream chunks — which may not carry the cost block —
    never fails to parse.
    """

    model_config = ConfigDict(extra="allow")

    diem: float | None = Field(
        default=None, description="DIEM-denominated portion of the request cost"
    )
    usd: float | None = Field(
        default=None, description="USD-denominated portion of the request cost"
    )


class ChatCompletionResponse(VeniceBaseModel):
    """Complete chat completion response

    Note: This model allows extra fields for backward compatibility with
    API responses that may contain additional undocumented fields.
    """

    model_config = ConfigDict(extra="allow")

    _e2ee: "TeeTrust | None" = PrivateAttr(default=None)

    id: str = Field(..., description="The ID of the request")
    object: str = Field(
        ..., description='The type of object returned, normally ``"chat.completion"``'
    )
    created: int = Field(..., description="Unix timestamp of request creation")
    model: ModelId = Field(..., description="The model id used for the request")
    choices: list[ChatChoice] = Field(
        default_factory=list,
        description=(
            "List of chat completion choices. Optional per the API spec — certain "
            "models may omit it under certain conditions — so it defaults to []."
        ),
    )
    usage: ChatUsage | None = Field(
        default=None,
        description=(
            "Token usage information. Always populated for non-streaming responses; "
            "may be ``None`` on assembled-from-stream responses when no usage chunk arrived."
        ),
    )
    prompt_logprobs: dict[str, Any] | None = Field(
        default=None, description="Log probability information for the prompt"
    )
    venice_parameters: VeniceParametersResponse | None = Field(
        default=None, description="Venice-specific parameters"
    )
    # Additional fields that may be present in responses
    service_tier: str | None = Field(default=None, description="Service tier used for the request")
    system_fingerprint: str | None = Field(
        default=None, description="System fingerprint for the completion"
    )
    kv_transfer_params: dict[str, Any] | None = Field(
        default=None, description="Key-value transfer parameters"
    )
    cost: ChatCost | None = Field(
        default=None, description="Request cost split by billing currency"
    )

    @property
    def e2ee(self) -> "TeeTrust | None":
        """The E2EE attestation trust level, or ``None`` for a non-E2EE response.

        Kept out of the serialized response and out of each message. It is a
        private attribute, and pydantic's ``==`` compares private attributes,
        so a response with ``.e2ee`` set does not compare equal to an otherwise
        identical response without it; compare ``model_dump()`` output to
        compare content only.
        """
        return self._e2ee

    @property
    def ignored_parameters(self) -> list[str] | None:
        """Top-level request parameters Venice did not recognize and ignored.

        Parsed from the ``x-venice-ignored-parameters`` response header. A
        keyword argument :meth:`~venice_ai.resources.chat.completions.ChatCompletions.create`
        does not declare is sent in the request body as given, so a misspelled
        parameter (``temprature=0.5``) shows up here instead of failing.

        Returns ``[]`` when the header is absent, which is how Venice reports
        that it recognized every parameter. Returns ``None`` when the response
        did not come directly from an HTTP response, so no headers are
        available: streamed responses, including a
        :attr:`~venice_ai.streaming.ChatStream.final_response`; E2EE
        responses, which are reassembled from a stream; and responses rebuilt
        from data, such as one loaded with ``model_validate_json()``.

        Venice lists at most 20 names, and only names made of letters, digits,
        ``_``, ``.`` and ``-``, so an empty list does not prove that nothing
        was ignored.
        """
        headers = self.headers
        if headers is None:
            return None
        # ``headers`` keeps one value per name; read every line from the raw
        # multidict when there is one, since a list header may be split.
        getall = getattr(getattr(self._response, "headers", None), "getall", None)
        if callable(getall):
            found: Any = getall("x-venice-ignored-parameters", [])
            lines = [str(line) for line in found]
        else:
            single = headers.get("x-venice-ignored-parameters")
            lines = [single] if single else []
        return [name.strip() for line in lines for name in line.split(",") if name.strip()]

    # ── Content accessors ─────────────────────────────────────────────

    @property
    def text(self) -> str | None:
        """First choice's text content, normalized to a plain string.

        Replaces the boilerplate ``response.choices[0].message.content`` access:
        handles the ``str | list[TextContent | ImageContent] | None`` union by
        returning ``str`` content unchanged, joining the ``text`` of
        :class:`TextContent` parts in a multimodal list (image/audio/video
        parts are skipped), and returning ``None`` if the response has no
        choices, no content, or only non-text parts.
        """
        if not self.choices:
            return None
        content = self.choices[0].message.content
        if content is None:
            return None
        if isinstance(content, str):
            return content
        texts = [part.text for part in content if isinstance(part, TextContent)]
        return "".join(texts) if texts else None

    # ── Structured output helpers ─────────────────────────────────────

    @property
    def web_search_citations(self) -> list[WebSearchCitation]:
        """Web-search citations for this response.

        Sourced from ``venice_parameters.web_search_citations`` (where the API
        actually returns them); ``[]`` when web search was not used.
        """
        return self.venice_parameters.web_search_citations if self.venice_parameters else []

    @property
    def parsed(self) -> dict[str, Any] | list[Any] | None:
        """Parse the first choice's content as JSON.

        Use with structured output (``response_format``).

        :raises json.JSONDecodeError: If content is not valid JSON.
        :raises TypeError: If content is multimodal (list of content parts).
        :returns: Parsed JSON, or ``None`` if there are no choices or content is ``None``.
        """
        if not self.choices:
            return None
        content = self.choices[0].message.content
        if content is None:
            return None
        if not isinstance(content, str):
            raise TypeError("Cannot parse multimodal content as JSON")
        result: dict[str, Any] | list[Any] = json.loads(content)
        return result

    def parse_as(self, model: type[_T], choice_index: int = 0) -> _T:
        """Parse a choice's content into a Pydantic model.

        :param model: A Pydantic ``BaseModel`` subclass to validate against.
        :param choice_index: Which choice to parse (default ``0``).
        :raises ValueError: If the choice has no content or is multimodal.
        :raises json.JSONDecodeError: If content is not valid JSON.
        :raises pydantic.ValidationError: If JSON doesn't match *model*.
        """
        if choice_index >= len(self.choices):
            raise ValueError(f"Response has no choice at index {choice_index} (choices is empty)")
        content = self.choices[choice_index].message.content
        if content is None:
            raise ValueError(f"Choice {choice_index} has no content (may be a tool call response)")
        if not isinstance(content, str):
            raise ValueError(f"Choice {choice_index} has multimodal content, not a JSON string")
        return model.model_validate_json(content)

    def summary(self, *, pricing: "LLMModelPricing | None" = None) -> str:
        """One-line summary suitable for logs and notebook output.

        Format::

            model · prompt: 1234 / completion: 567 / total: 1801 · finish=stop

        With ``pricing`` supplied, an exact-cost segment is inserted::

            model · prompt: 1234 / completion: 567 / total: 1801 · $0.0034 · finish=stop

        Pricing is intentionally an explicit parameter rather than fetched
        from the registry — the registry lookup is async, and ``summary()``
        stays sync. Callers who want cost should fetch once and pass it::

            pricing = (await client.models.get(response.model)).model_spec.pricing
            print(response.summary(pricing=pricing))

        Missing usage / no choices / no pricing → that segment is omitted
        rather than raising. Always returns a non-empty string.

        :param pricing: Optional pricing for the model. If provided, includes
            an exact USD cost computed via ``calculate_completion_cost``.
        :return: Pipe-style summary line.
        """
        parts: list[str] = [self.model]
        if self.usage is not None:
            parts.append(str(self.usage))
        if pricing is not None:
            from ...costs import calculate_completion_cost

            cost = calculate_completion_cost(self, pricing)
            parts.append(f"${cost['usd']:.4f}")
        if self.choices and self.choices[0].finish_reason is not None:
            parts.append(f"finish={self.choices[0].finish_reason}")
        return " · ".join(parts)

    @property
    def thinking_blocks(self) -> list[str]:
        """Reasoning/thinking blocks from the first choice's message.

        Two server shapes are handled transparently:

        * **Separate field** (e.g. ``zai-org-glm-4.7``): the assistant
          message's ``reasoning_content`` is populated with the raw
          chain-of-thought, and ``content`` carries the user-facing
          answer alone. This branch returns ``[reasoning_content]``.

        * **Tagged inline** (e.g. ``venice-uncensored``): the assistant
          message's ``content`` carries ``<thinking>...</thinking>`` or
          ``<think>...</think>`` blocks. This branch returns each block's
          inner text, in document order, with surrounding tags stripped.

        :return: List of thinking-block strings, or ``[]`` if the response
            has no choices, no thinking content in either shape, or only
            multimodal non-text parts.
        """
        if not self.choices:
            return []

        msg = self.choices[0].message

        # Path A: dedicated reasoning_content field
        rc = msg.reasoning_content
        if rc is not None and rc.strip():
            return [rc]

        # Path B: regex-extract <think>/<thinking> tags from content.
        from ...helpers import extract_thinking_blocks

        content = msg.content
        if content is None:
            return []
        if isinstance(content, str):
            blocks, _ = extract_thinking_blocks(content)
            return blocks
        # Multimodal: only consider text parts.
        text_parts = [p.text for p in content if isinstance(p, TextContent)]
        if not text_parts:
            return []
        blocks, _ = extract_thinking_blocks("".join(text_parts))
        return blocks


# ============================================================================
# Parsed Response Wrapper (auto-validated structured output)
# ============================================================================


@dataclass(frozen=True)
class ParsedChatCompletion(Generic[_ParsedT]):
    """Result of :meth:`client.chat.completions.parse` — paired raw + validated.

    ``parse`` is the auto-validating sibling of ``create``: callers pass a
    Pydantic ``BaseModel`` subclass as ``response_format`` and get back this
    wrapper containing both the original :class:`ChatCompletionResponse`
    (for usage / finish_reason / metadata) and the validated typed instance
    of their model.

    :param response: The raw chat completion response.
    :param parsed: The first choice's content validated against the
        Pydantic model the caller passed to ``parse``.
    """

    response: "ChatCompletionResponse"
    parsed: _ParsedT

    @property
    def usage(self) -> "ChatUsage | None":
        """Convenience pass-through to ``response.usage``."""
        return self.response.usage

    @property
    def finish_reason(self) -> str | None:
        """Convenience pass-through to ``response.choices[0].finish_reason``."""
        if not self.response.choices:
            return None
        return self.response.choices[0].finish_reason


@dataclass(frozen=True)
class ToolLoopResult:
    """Result of :meth:`client.chat.completions.run_with_tools`.

    Pairs the final assistant response (the one that ended with
    ``finish_reason != "tool_calls"``) with the full message history
    produced during the tool-orchestration loop, so callers don't have to
    rebuild the timeline themselves.

    :param response: The terminal :class:`ChatCompletionResponse`.
    :param messages: Full history — the input messages followed by every
        assistant tool-call turn and tool-result message the loop produced.
        Suitable for feeding into a follow-up call.
    :param iterations: Number of model round trips before convergence
        (1 == "model didn't request any tools"; higher == that many
        tool-call → tool-result cycles plus the terminal response).
    """

    response: "ChatCompletionResponse"
    messages: list[Any]
    iterations: int

    @property
    def text(self) -> str | None:
        """Convenience pass-through to ``response.text``."""
        return self.response.text

    @property
    def usage(self) -> "ChatUsage | None":
        """Convenience pass-through to ``response.usage``."""
        return self.response.usage

    @property
    def finish_reason(self) -> str | None:
        """Convenience pass-through to ``response.choices[0].finish_reason``."""
        if not self.response.choices:
            return None
        return self.response.choices[0].finish_reason


# ============================================================================
# Export All Models
# ============================================================================

__all__ = [
    "ToolCallFunction",
    "ToolCall",
    "ChatMessage",
    "ChatMessageContentPart",
    "ChatMessageImageContent",
    "ChatMessageImageUrl",
    "ChatMessageTextContent",
    "ChatChoiceLogprobs",
    "LogProbToken",
    "ChatChoice",
    "ChatUsage",
    "ChatCost",
    "WebSearchCitation",
    "VeniceParametersResponse",
    "KNOWN_WEB_SEARCH_MODES",
    "KNOWN_WEB_SEARCH_PROVIDERS",
    "ChatCompletionResponse",
    "ParsedChatCompletion",
    "ToolLoopResult",
]
