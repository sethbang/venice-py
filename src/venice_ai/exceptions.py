"""
Venice AI SDK Exception Hierarchy
=================================

Exception Hierarchy::

    VeniceError (base)
    ├── APIError (API-related errors)
    │   ├── APIStatusError (HTTP status errors)
    │   ├── AuthenticationError (401 Unauthorized)
    │   ├── PermissionDeniedError (403 Forbidden)
    │   │   └── ApiKeyIpRestrictedError (403 — source IP not in the key's allowlist)
    │   ├── InvalidRequestError (400 Bad Request)
    │   ├── NotFoundError (404 Not Found)
    │   ├── ModelGoneError (410 Gone — retired/unroutable model, or retired endpoint)
    │   ├── ConflictError (409 Conflict)
    │   ├── UnprocessableEntityError (422 Unprocessable Entity)
    │   ├── RateLimitError (429 Too Many Requests)
    │   ├── PaymentRequiredError (402 Payment Required)
    │   ├── InternalServerError (500+ Server Errors)
    │   └── ServiceUnavailableError (503 Service Unavailable)
    ├── APIConnectionError (Network connectivity)
    ├── APITimeoutError (Request timeouts)
    │   └── BillingTimeoutError (Billing API timeouts)
    ├── APIResponseProcessingError (Response parsing)
    │   └── APIResponseValidationError (Pydantic validation)
    ├── StreamConsumedError (Stream already consumed)
    ├── StreamClosedError (Stream closed)
    └── MissingStreamClassError (Configuration errors)

Example::

    from venice_ai.exceptions import RateLimitError, AuthenticationError, APIError

    try:
        response = await client.chat.completions.create(...)
    except RateLimitError as e:
        print(f"Rate limited, retry after {e.retry_after_seconds}s")
    except AuthenticationError:
        print("Check your API key")
    except APIError as e:
        print(f"API error: {e.status_code} - {e}")
"""

import json
import logging
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

import aiohttp

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .tee.types import CollateralKey

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Error codes returned by the Venice API
# ---------------------------------------------------------------------------


class VeniceAPIErrorCode(StrEnum):
    """Machine-readable error codes the Venice API may return.

    The Venice error envelope is **not uniform**: many endpoints return a bare
    string message (``{"error": "Model is required"}``), validation failures
    return a Zod-style shape (``{"details": {...}, "issues": [...]}``), and the
    schema'd errors carry a machine-readable code as a **top-level** field
    (``response["code"]``) — not nested under ``error``. This enum models those
    top-level codes; ``exc.code`` is ``None`` when the error carried only a
    string message.

    The enum tracks the official Venice error-codes table but is **not
    guaranteed exhaustive** — the API may return new codes before this enum (or
    the public docs) is updated, so callers should treat an unrecognized
    ``exc.code`` string defensively rather than assuming enum membership.

    Using this enum enables type-safe matching instead of comparing raw strings::

        from venice_ai.exceptions import RateLimitError, VeniceAPIErrorCode

        try:
            response = await client.chat.completions.create(...)
        except RateLimitError as exc:
            if exc.code == VeniceAPIErrorCode.RATE_LIMIT_EXCEEDED:
                ...
    """

    # --- Officially documented codes (api-reference/error-codes) -----------
    # 401
    AUTHENTICATION_FAILED = "AUTHENTICATION_FAILED"
    AUTHENTICATION_FAILED_INACTIVE_KEY = "AUTHENTICATION_FAILED_INACTIVE_KEY"
    X402_INVALID_SIGN_IN = "X402_INVALID_SIGN_IN"
    PRO_ONLY_MODEL = "PRO_ONLY_MODEL"
    # 402
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"
    API_KEY_DIEM_SPEND_LIMIT_EXCEEDED = "API_KEY_DIEM_SPEND_LIMIT_EXCEEDED"
    API_KEY_USD_SPEND_LIMIT_EXCEEDED = "API_KEY_USD_SPEND_LIMIT_EXCEEDED"
    # 403
    UNAUTHORIZED = "UNAUTHORIZED"
    MODEL_PRIVACY_RESTRICTED = "MODEL_PRIVACY_RESTRICTED"
    API_ACCESS_DISABLED = "API_ACCESS_DISABLED"
    X402_WALLET_MISMATCH = "X402_WALLET_MISMATCH"
    # 400
    INVALID_REQUEST = "INVALID_REQUEST"
    INVALID_MODEL = "INVALID_MODEL"
    REQUEST_ID_NOT_FOUND = "REQUEST_ID_NOT_FOUND"
    INVALID_AUDIO_FORMAT = "INVALID_AUDIO_FORMAT"
    INVALID_VIDEO_FORMAT = "INVALID_VIDEO_FORMAT"
    CORRUPTED_IMAGE = "CORRUPTED_IMAGE"
    IMAGE_TOO_SMALL = "IMAGE_TOO_SMALL"
    TOO_MANY_TOKENS = "TOO_MANY_TOKENS"
    # 404
    CHARACTER_NOT_FOUND = "CHARACTER_NOT_FOUND"
    MODEL_NOT_FOUND = "MODEL_NOT_FOUND"
    MEDIA_NOT_FOUND = "MEDIA_NOT_FOUND"
    # 413 / 415
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"
    INVALID_CONTENT_TYPE = "INVALID_CONTENT_TYPE"
    # 422
    VIDEO_DURATION_TOO_LONG = "VIDEO_DURATION_TOO_LONG"
    VIDEO_DURATION_TOO_SHORT = "VIDEO_DURATION_TOO_SHORT"
    IMAGE_TOO_LARGE = "IMAGE_TOO_LARGE"
    CONTENT_POLICY_VIOLATION = "CONTENT_POLICY_VIOLATION"
    ASR_UPSTREAM_VALIDATION_FAILED = "ASR_UPSTREAM_VALIDATION_FAILED"
    # 429
    RATE_LIMIT_EXCEEDED = "RATE_LIMIT_EXCEEDED"
    MODEL_OVERLOADED = "MODEL_OVERLOADED"
    # 500
    INFERENCE_FAILED = "INFERENCE_FAILED"
    UPSCALE_FAILED = "UPSCALE_FAILED"
    IMAGE_EDIT_ERROR = "IMAGE_EDIT_ERROR"
    UNKNOWN_ERROR = "UNKNOWN_ERROR"
    # 502
    TEE_ATTESTATION_FAILED = "TEE_ATTESTATION_FAILED"
    TEE_SIGNATURE_FAILED = "TEE_SIGNATURE_FAILED"
    ASR_UPSTREAM_FAILED = "ASR_UPSTREAM_FAILED"
    # 503 / 504
    MODEL_OFFLINE = "MODEL_OFFLINE"
    MODEL_AT_CAPACITY = "MODEL_AT_CAPACITY"
    REQUEST_TIMEOUT = "REQUEST_TIMEOUT"

    # --- Observed-in-wild codes not (yet) in the official error table ------
    INVALID_API_KEY = "INVALID_API_KEY"
    INVALID_FILE_SIZE = "INVALID_FILE_SIZE"
    INVALID_IMAGE_FORMAT = "INVALID_IMAGE_FORMAT"


__all__ = [
    "VeniceAPIErrorCode",
    "VeniceError",
    "APIError",
    "APIStatusError",
    "AuthenticationError",
    "PermissionDeniedError",
    "ApiKeyIpRestrictedError",
    "InvalidRequestError",
    "NotFoundError",
    "ModelGoneError",
    "ConflictError",
    "UnprocessableEntityError",
    "RateLimitError",
    "InternalServerError",
    "APIConnectionError",
    "APITimeoutError",
    "BillingTimeoutError",
    "APIResponseProcessingError",
    "MissingStreamClassError",
    "VideoGenerationError",
    "MusicGenerationError",
    "NoMatchingModelError",
    "ModelQuotesUnavailableError",
    "StreamConsumedError",
    "StreamClosedError",
    "PaymentRequiredError",
    "ServiceUnavailableError",
    "APIResponseValidationError",
    "TeeError",
    "TeeAttestationError",
    "TeeEncryptionError",
    "TeeTcbStatusError",
    "TeeCollateralMismatchError",
    "TeeCollateralExpiredError",
    "TeeCollateralUnavailableError",
]


# ---------------------------------------------------------------------------
# Base exception
# ---------------------------------------------------------------------------


class VeniceError(Exception):
    """Base exception for all errors raised by the Venice AI SDK.

    Attributes:
        message: Human-readable description of what went wrong.
        request_obj: The request object that caused the error, if available.
        response_obj: The HTTP response object, if available.
    """

    def __init__(
        self,
        message: str,
        *,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message)
        self.request_obj = request
        self.response_obj = response
        self.message = message

    def __deepcopy__(self, _memo: dict[int, Any]) -> Self:
        # Keyword-only constructor arguments and a live response cannot be copied.
        return self

    @property
    def request(self) -> Any | None:
        return self.request_obj

    @property
    def response(self) -> aiohttp.ClientResponse | Any | None:
        return self.response_obj


# ---------------------------------------------------------------------------
# API error hierarchy  (HTTP errors from the Venice API)
# ---------------------------------------------------------------------------


class APIError(VeniceError):
    """Base exception for all API-related errors from the Venice AI service.

    Raised when the API returns a non-success HTTP status code.

    Attributes:
        status_code: HTTP status code from the API response.
        body: Parsed response body containing error details, if available.
        code: Venice API error code string, if present in the response body.
    """

    def __init__(
        self,
        message: str,
        *,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any,
        body: Any | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        # Handle both aiohttp.ClientResponse (with .status) and other response objects (with .status_code)
        if hasattr(response, "status"):
            self.status_code = response.status
        elif hasattr(response, "status_code"):
            self.status_code = response.status_code  # pyright: ignore[reportAttributeAccessIssue]
        else:
            self.status_code = None
        self.body = body
        self.code = code


class APIStatusError(APIError):
    """Raised when the API returns a non-success status code.

    Initialised with the response object and parsed body for detailed error
    information.
    """

    def __init__(
        self,
        *,
        response: aiohttp.ClientResponse,
        body: Any,
        request: Any | None = None,
    ) -> None:
        base_message = f"API request failed with status {response.status}"
        detail, code, _custom_message = _parse_error_body(body)
        message = f"{base_message}: {detail}" if detail else base_message

        super().__init__(message, request=request, response=response, body=body, code=code)


class AuthenticationError(APIError):
    """Raised for 401 Unauthorized errors — invalid or missing API key."""


class PermissionDeniedError(APIError):
    """Raised for 403 Forbidden errors — authenticated but not authorised."""


class ApiKeyIpRestrictedError(PermissionDeniedError):
    """Raised for a 403 because the request's source IP is not on the API key's
    IP allowlist.

    The key itself is valid; it was created or updated with an ``ipAllowlist``
    that does not include the address this request came from. Retrying from
    the same address fails the same way. Send the request from an allowed
    address, or widen the key's allowlist with
    ``client.api_keys.update(id=..., ip_allowlist=[...])`` from a key that is
    not restricted (``ip_allowlist=[]`` removes the restriction).

    Venice sends no machine-readable ``code`` for this error, so the SDK
    recognises it from the response message. It subclasses
    :class:`PermissionDeniedError`, so existing ``except PermissionDeniedError``
    handlers still catch it.
    """


class InvalidRequestError(APIError):
    """Raised for 400 Bad Request errors, and also 413/415 status codes.

    Common causes: missing required fields, invalid parameter values, oversized
    files, or unsupported content types.
    """


class NotFoundError(APIError):
    """Raised for 404 Not Found errors — resource or endpoint not found."""


class ModelGoneError(APIError):
    """Raised for HTTP 410 Gone — a retired model that could not be auto-routed
    to a replacement, or a retired endpoint.

    Venice auto-routes deprecated models to a similar model where possible;
    a 410 on a model means routing was not possible (technical or safety
    reasons). Pick a current model (see ``client.models.list()``) or resolve one
    via traits.

    A retired endpoint answers every request with a 410, so neither retrying nor
    changing the model helps. ``client.video.transcribe`` is one; its docstring
    says what to use instead.
    """


class ConflictError(APIError):
    """Raised for 409 Conflict errors — resource conflict or concurrent modification."""


class UnprocessableEntityError(APIError):
    """Raised for 422 Unprocessable Entity errors — server-side validation failures."""


class RateLimitError(APIError):
    """Raised for 429 Too Many Requests errors when rate limits are exceeded.

    ``SimpleRateLimiter`` also raises it, without sending the request, when a
    limit already in effect would make the call wait longer than its
    ``timeout=``, or is still in effect when its retries run out. Then
    ``response`` and ``status_code`` are ``None``.

    Attributes:
        retry_after_seconds: Seconds to wait before retrying, parsed from the
            ``Retry-After`` header (may be ``None``), or the time left to wait
            if the request was not sent.
        remaining_requests: Requests remaining in the current window, if reported.
        reset_requests_timestamp: Absolute Unix timestamp **in seconds** when
            the request limit resets, normalized from the millisecond-epoch
            ``x-ratelimit-reset-requests`` header.
        cached_rate_limit_headers: Pre-extracted rate-limit headers (lowercase keys)
            for use by distributed backend state synchronisation.
        custom_message: The API's ``customMessage``, naming which cap tripped
            (may be ``None``). Several different limits all surface as a 429 —
            the per-minute request cap, the per-day credit cap, and two rolling
            30-second error budgets: failed requests, and requests asking a
            model for a feature it does not support. They need different
            responses, and only this message distinguishes them. An
            unsupported-feature trip in particular will keep recurring until
            the request itself changes, so retrying it unchanged is futile.
        is_error_budget: Whether this 429 came from one of the two rolling
            30-second error budgets (too many failed requests, or too many
            requests for an unsupported feature) rather than a throughput cap.
            Detected from the response headers: those responses set
            ``x-ratelimit-resets`` instead of the per-window
            ``x-ratelimit-reset-requests`` / ``-tokens``. Worth branching on,
            because the budgets exist precisely to stop clients retrying into
            a wall — a fast retry re-trips them, and for the failed-request
            budget it counts against the budget again.
    """

    retry_after_seconds: int | None
    remaining_requests: int | None
    reset_requests_timestamp: float | None
    cached_rate_limit_headers: dict[str, str]
    custom_message: str | None
    is_error_budget: bool

    def __init__(
        self,
        message: str,
        *,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any,
        body: Any | None = None,
        retry_after_seconds: int | None = None,
        remaining_requests: int | None = None,
        reset_requests_timestamp: float | None = None,
        cached_rate_limit_headers: dict[str, str] | None = None,
        custom_message: str | None = None,
        is_error_budget: bool = False,
    ) -> None:
        super().__init__(message, request=request, response=response, body=body)
        self.custom_message = custom_message
        self.is_error_budget = is_error_budget
        self.retry_after_seconds = retry_after_seconds
        self.remaining_requests = remaining_requests
        self.reset_requests_timestamp = reset_requests_timestamp
        # Store pre-extracted headers passed from caller
        self.cached_rate_limit_headers = cached_rate_limit_headers or {}


class PaymentRequiredError(APIError):
    """Raised for 402 Payment Required errors — insufficient balance or credits."""


class InternalServerError(APIError):
    """Raised for all 5xx server-side errors except 503.

    Dispatch is by HTTP status range, not by API error code: any status in
    500-599 maps here except 503, which has its own subclass
    (:class:`ServiceUnavailableError`). Known HTTP 500 error codes include
    ``INFERENCE_FAILED``, ``UPSCALE_FAILED``, and ``UNKNOWN_ERROR``; other
    5xx statuses (e.g. 502, 504) fall through to this class as well.
    """


class ServiceUnavailableError(APIError):
    """Raised for 503 Service Unavailable errors — service temporarily down.

    Clients should implement retry logic with exponential backoff when
    encountering this error.
    """


# ---------------------------------------------------------------------------
# Network / connection errors
# ---------------------------------------------------------------------------


class APIConnectionError(VeniceError):
    """Raised when there is a network-level connectivity issue.

    Covers DNS failures, TCP connection errors, SSL/TLS problems, and
    proxy configuration issues.

    Attributes:
        original_error: The underlying exception that triggered this error, or
            ``None`` when its text could quote a URL that must stay secret. An
            aiohttp error kept here holds no request headers.
        original_error_type: The type of the underlying exception. It is set
            even when ``original_error`` is ``None``.
    """

    def __init__(
        self,
        message: str = "Connection error",
        *,
        original_error: Exception | None = None,
        original_error_type: type[Exception] | None = None,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.original_error = original_error
        self.original_error_type = original_error_type or (
            type(original_error) if original_error is not None else None
        )


class APITimeoutError(VeniceError):
    """Raised when an API request exceeds the configured timeout.

    Attributes:
        original_error: The underlying timeout exception, or ``None`` when its
            text could quote a URL that must stay secret. An aiohttp error kept
            here holds no request headers.
        original_error_type: The type of the underlying exception. It is set
            even when ``original_error`` is ``None``.
    """

    def __init__(
        self,
        message: str = "Request timed out",
        *,
        original_error: Exception | None = None,
        original_error_type: type[Exception] | None = None,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.original_error = original_error
        self.original_error_type = original_error_type or (
            type(original_error) if original_error is not None else None
        )


class BillingTimeoutError(APITimeoutError):
    """Raised when a billing API request times out.

    The SDK wraps billing requests in an aggressive timeout so a slow query
    fails fast instead of hanging.

    Common causes:
    - A full page is simply slow: the endpoint takes several seconds to return
      a default 1000-entry page, and slows further under concurrent load
    - Date range smaller than ~15 minutes, which the API can hang on
    - Query returns no data (empty result set)
    - Complex filters on sparse data

    Tips: cut ``pageSize`` to shrink a slow page, and use a date range of at
    least one full day where data is known to exist.
    """

    def __init__(
        self,
        message: str = (
            "Billing API request timed out. The usage-history endpoint is slow — a "
            "default 1000-entry page takes several seconds and degrades under "
            "concurrent load — and it can hang outright on very small date ranges "
            "(< 15 minutes) or filters that match no data. Try a smaller pageSize, "
            "or a date range of at least 1 day."
        ),
        *,
        original_error: Exception | None = None,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(
            message,
            original_error=original_error,
            request=request,
            response=response,
        )


# ---------------------------------------------------------------------------
# Response processing errors
# ---------------------------------------------------------------------------


class APIResponseProcessingError(VeniceError):
    """Raised when the client fails to process a received API response.

    Covers JSON parse errors, unexpected response structure, missing fields,
    and type conversion failures.

    Attributes:
        original_error: The underlying parse / processing exception. An aiohttp
            error kept here holds no request headers.
    """

    def __init__(
        self,
        message: str,
        *,
        original_error: Exception | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, response=response)
        self.original_error = original_error


class APIResponseValidationError(APIResponseProcessingError):
    """Raised when Pydantic validation fails on an API response.

    Indicates a mismatch between the expected response schema and the actual
    response — typically caused by an API format change.

    Attributes:
        validation_error: The original ``pydantic.ValidationError``, or the
            parse error if the body was not JSON, which holds no request
            headers. For a model that sets
            ``hide_input_in_errors``, whose body can hold a secret, it is a
            ``ValidationError`` copy with each error's ``input`` set to ``None``,
            or a ``ValueError`` naming the parse error's type, and nothing is
            chained.
        response_data: The raw response data that failed validation. ``None``
            for a model that sets ``hide_input_in_errors``; the error's
            ``response``, if it has one, is then a
            :class:`~venice_ai.utils.errors.ResponseSummary`, without the body.
        model_name: The Pydantic model name that failed validation.
    """

    def __init__(
        self,
        message: str,
        *,
        validation_error: Exception,
        response_data: Any | None = None,
        model_name: str | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, original_error=validation_error, response=response)
        self.validation_error = validation_error
        self.response_data = response_data
        self.model_name = model_name


# ---------------------------------------------------------------------------
# Streaming / configuration errors
# ---------------------------------------------------------------------------


class VideoGenerationError(VeniceError):
    """Raised when a video generation job fails on the server.

    Attributes:
        error_code: The error code returned by the API, if available.
    """

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.error_code = error_code


class MusicGenerationError(VeniceError):
    """Raised when a music generation job fails on the server.

    Attributes:
        error_code: The error code returned by the API, if available.
    """

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        request: Any | None = None,
        response: aiohttp.ClientResponse | Any | None = None,
    ) -> None:
        super().__init__(message, request=request, response=response)
        self.error_code = error_code


class NoMatchingModelError(VeniceError, ValueError):
    """Raised by the model resolvers when no catalog model passes the filters.

    Raised by ``client.models.resolve*`` (including ``resolve_cheapest_video``
    and ``resolve_cheapest_music``) when the catalog has no model of the
    requested kind, or none that satisfies every filter and can serve the
    requested settings. Nothing was quoted or billed. This is an answer about
    the catalog, not an outage: retrying returns the same result until the
    catalog or the filters change.

    Subclasses :class:`ValueError`, so ``except ValueError`` still catches it.

    Attributes:
        resource_type: The kind of model asked for (``"chat"``, ``"video"``,
            ``"music"`` ...), or ``None`` when not known.
        skipped: Candidates that were considered and rejected, mapped to the
            reason, when the resolver records them; otherwise empty.
    """

    def __init__(
        self,
        message: str,
        *,
        resource_type: str | None = None,
        skipped: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.resource_type = resource_type
        self.skipped: dict[str, str] = dict(skipped or {})


class ModelQuotesUnavailableError(VeniceError, ValueError):
    """Raised when candidate models exist but every price quote failed.

    ``resolve_cheapest_video`` and ``resolve_cheapest_music`` (and
    ``resolve(..., prefer="cheapest")`` for video and music) rank models by
    free quote calls. When at least one model passes the filters but no quote
    succeeds, there is nothing to rank, so this is raised instead of
    :class:`NoMatchingModelError`. The cause is on the quote side: a rate
    limit, a server error or outage, a connection failure, or Venice rejecting
    the quote request. Inspect :attr:`failures` to tell which; the same
    exceptions are grouped in ``__cause__`` as an :class:`ExceptionGroup`.

    Subclasses :class:`ValueError`, so ``except ValueError`` still catches it.

    Attributes:
        resource_type: ``"video"`` or ``"music"``.
        failures: Each quoted model id mapped to the exception its quote raised.
        skipped: Candidates rejected before quoting (no valid request for the
            requested settings), mapped to the reason.
    """

    def __init__(
        self,
        message: str,
        *,
        resource_type: str,
        failures: dict[str, Exception],
        skipped: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.resource_type = resource_type
        self.failures: dict[str, Exception] = dict(failures)
        self.skipped: dict[str, str] = dict(skipped or {})


class MissingStreamClassError(VeniceError):
    """Raised when ``stream=True`` is passed but no ``stream_cls`` is provided."""

    pass


class StreamConsumedError(VeniceError):
    """Stream has already been consumed and cannot be read again."""

    pass


class StreamClosedError(VeniceError):
    """Stream has been closed and cannot be read."""

    pass


class TeeError(VeniceError):
    """Base exception for Venice TEE (Trusted Execution Environment) / E2EE errors.

    Raised for failures in the confidential-compute end-to-end-encryption path
    (``venice_ai.tee``): attestation verification, key agreement, and
    encrypt/decrypt of message content. Subclasses :class:`VeniceError`.
    """


class TeeAttestationError(TeeError):
    """Raised when TEE attestation verification fails (fail-closed).

    Examples: the server reported ``verified == false``; the response nonce did
    not match the client-sent nonce; the report-data binding did not match the
    expected ``signing_address || zero-pad || nonce`` layout; or TDX debug flags
    were set. The SDK fails closed — it raises rather than proceeding with an
    unverified enclave.
    """


class TeeEncryptionError(TeeError):
    """Raised when TEE end-to-end encryption or decryption fails.

    Examples: a message could not be encrypted to the model key, or an encrypted
    response chunk could not be decrypted / authenticated (GCM tag mismatch).
    """


def _rebuild_tee_error(cls: type[Any], message: str, attrs: dict[str, Any]) -> Any:
    return cls(message, **attrs)


class _TeeKeywordError(TeeAttestationError):
    """Base for attestation errors whose attributes are required keyword-only arguments.

    The default ``Exception`` pickling replays only positional ``args``, so these
    classes name their attributes in ``_ATTRS`` and rebuild from them.
    """

    _ATTRS: ClassVar[tuple[str, ...]] = ()
    message: str

    def __reduce__(self) -> tuple[Any, ...]:
        attrs = {name: getattr(self, name) for name in self._ATTRS}
        return (_rebuild_tee_error, (type(self), self.message, attrs))


class TeeTcbStatusError(_TeeKeywordError):
    """Raised when the platform's TCB status is not acceptable under the verifier's policy.

    Attributes:
        status: The TCB status string Intel's collateral reported (e.g. ``"OutOfDate"``).
        advisory_ids: Intel security advisory IDs attached to that status.
        policy: The ``tcb_policy`` in force (``"reject"`` or ``"advisory"``).
    """

    _ATTRS = (
        "status",
        "advisory_ids",
        "policy",
    )

    def __init__(self, message: str, *, status: str, advisory_ids: list[str], policy: str) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.advisory_ids = advisory_ids
        self.policy = policy


class TeeCollateralMismatchError(_TeeKeywordError):
    """Raised when the verifier's collateral is for a different platform than the quote.

    Attributes:
        reason: ``"fmspc"`` when the collateral covers another FMSPC, ``"pck_ca"``
            when its revocation data is for a different PCK CA.
        collateral_key: The key the held collateral covers.
        quote_key: The key the quote needs.

    ``pck_ca_sha256`` of either key may be ``""`` when its chain lacks the PCK CA
    certificate; that always counts as a ``"pck_ca"`` mismatch.

    The collateral key is read from collateral BEFORE its Intel signature is checked,
    so treat it as describing your supplied collateral, not as an Intel-attested value.
    """

    _ATTRS = (
        "reason",
        "collateral_key",
        "quote_key",
    )

    def __init__(
        self,
        message: str,
        *,
        reason: Literal["fmspc", "pck_ca"],
        collateral_key: "CollateralKey",
        quote_key: "CollateralKey",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.reason = reason
        self.collateral_key = collateral_key
        self.quote_key = quote_key


class TeeCollateralExpiredError(_TeeKeywordError):
    """Raised when a collateral item is past its ``nextUpdate`` time.

    Attributes:
        key: The collateral key of the quote, when it could be determined.
        item: Which collateral item expired.
        next_update: When that item stopped being valid.
        raw_quote: The quote being verified, so a caller can fetch fresh collateral
            for it (``dcap_qvl.get_collateral(pccs_url, err.raw_quote)``).

    ``next_update`` and the collateral key are read from collateral BEFORE its Intel
    signature is checked, so treat them as describing your supplied collateral, not
    as Intel-attested values.
    """

    _ATTRS = (
        "key",
        "item",
        "next_update",
        "raw_quote",
    )

    def __init__(
        self,
        message: str,
        *,
        key: "CollateralKey | None",
        item: Literal["tcb_info", "qe_identity", "pck_crl", "root_ca_crl"],
        next_update: datetime,
        raw_quote: bytes,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.key = key
        self.item = item
        self.next_update = next_update
        self.raw_quote = raw_quote


class TeeCollateralUnavailableError(_TeeKeywordError):
    """Raised when a collateral provider has no collateral for the quote's key.

    Attributes:
        key: The collateral key that was requested.
        raw_quote: The quote being verified, so a caller can fetch collateral for it
            (``dcap_qvl.get_collateral(pccs_url, err.raw_quote)``).
    """

    _ATTRS = (
        "key",
        "raw_quote",
    )

    def __init__(self, message: str, *, key: "CollateralKey", raw_quote: bytes) -> None:
        super().__init__(message)
        self.message = message
        self.key = key
        self.raw_quote = raw_quote


class MaxIterationsExceededError(VeniceError):
    """Raised when ``chat.completions.run_with_tools`` doesn't converge.

    The tool-orchestration loop runs at most ``max_iterations`` model round
    trips before giving up. If every iteration ends with
    ``finish_reason="tool_calls"``, the loop is either looping
    pathologically (model keeps requesting tools that don't satisfy it) or
    the cap was set too low.

    Attributes:
        iterations: How many round trips were attempted (== ``max_iterations``).
        messages: The full message history at the time of failure, including
            every assistant tool-call turn and tool-result the loop produced.
            Useful for diagnosing why the loop didn't converge.
        last_response: The model's last (still-tool-calling) response, in
            case it carries diagnostic clues — e.g. usage information or
            unusual tool-call shapes.
    """

    def __init__(
        self,
        message: str,
        *,
        iterations: int,
        messages: list[Any],
        last_response: Any,
    ) -> None:
        super().__init__(message)
        self.iterations = iterations
        self.messages = messages
        self.last_response = last_response


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _parse_retry_after_header(
    header_value: str, response_date_str: str | None = None
) -> int | None:
    """Parse a ``Retry-After`` header value and return the delay in seconds.

    The header can contain either an integer (seconds to wait) or an HTTP-date
    string (absolute time to retry).

    Returns:
        Number of seconds to wait, or ``None`` if parsing fails.
    """
    try:
        return int(header_value)
    except ValueError:
        try:
            retry_after_dt = parsedate_to_datetime(header_value)
            if retry_after_dt.tzinfo is None:
                retry_after_dt = retry_after_dt.replace(tzinfo=UTC)

            if response_date_str:
                server_now_dt = parsedate_to_datetime(response_date_str)
                if server_now_dt.tzinfo is None:
                    server_now_dt = server_now_dt.replace(tzinfo=UTC)
                now_dt: datetime = server_now_dt
            else:
                now_dt = datetime.now(UTC)

            delta = (retry_after_dt - now_dt).total_seconds()
            return max(0, int(delta))
        except (TypeError, ValueError) as e:
            logger.debug(
                f"Failed to parse Retry-After header '{header_value}': {e}",
                extra={"header_value": header_value},
            )
            return None


#: Header that only the rolling error-budget 429s set. The per-window limits
#: use the suffixed ``x-ratelimit-reset-requests`` / ``-tokens``, and
#: ``/crypto/rpc`` uses the singular ``X-RateLimit-Reset``, so the plural form
#: is what distinguishes an error-budget trip.
_ERROR_BUDGET_HEADER = "x-ratelimit-resets"


def _is_error_budget_response(
    rate_limit_headers: dict[str, str] | None,
    response: Any,
) -> bool:
    """Whether a 429's headers mark it as an error-budget trip."""
    for source in (rate_limit_headers, getattr(response, "headers", None)):
        if not source:
            continue
        try:
            keys = {str(key).lower() for key in source}
        except TypeError:  # pragma: no cover - non-iterable header mapping
            continue
        if _ERROR_BUDGET_HEADER in keys:
            return True
    return False


#: Upper bound on the per-field reasons rendered into an exception message.
_MAX_RENDERED_REASONS = 10


def _join_path(path: Any) -> str:
    """Render a Zod issue path (``["messages", 0, "content"]``) as ``messages.0.content``."""
    if isinstance(path, (list, tuple)):
        return ".".join(str(part) for part in path)
    if path is None:
        return ""
    return str(path)


def _render_issue(issue: Any) -> list[str]:
    """Render one Zod issue as ``"path: message"`` lines.

    ``invalid_union`` issues carry only a generic ``"Invalid input"`` message;
    the useful reasons live in each ``unionErrors[].issues`` branch, so those
    are rendered in its place.
    """
    if not isinstance(issue, dict):
        return []
    union_errors = issue.get("unionErrors")
    if isinstance(union_errors, list):
        nested: list[str] = []
        for branch in union_errors:
            if isinstance(branch, dict) and isinstance(branch.get("issues"), list):
                for inner in branch["issues"]:
                    nested.extend(_render_issue(inner))
        if nested:
            return nested
    message = issue.get("message")
    if not isinstance(message, str) or not message:
        return []
    path = _join_path(issue.get("path"))
    return [f"{path}: {message}" if path else message]


def _render_details(details: Any, prefix: str = "") -> list[str]:
    """Render a Zod ``format()`` tree (``{"_errors": [...], "<field>": {...}}``)."""
    if not isinstance(details, dict):
        return []
    lines: list[str] = []
    errors = details.get("_errors")
    if isinstance(errors, list):
        for message in errors:
            if isinstance(message, str) and message:
                lines.append(f"{prefix}: {message}" if prefix else message)
    for key, child in details.items():
        if key == "_errors":
            continue
        lines.extend(_render_details(child, f"{prefix}.{key}" if prefix else str(key)))
    return lines


def _validation_reasons(body: dict[str, Any]) -> list[str]:
    """Collect the per-field reasons from a validation-error body, de-duplicated."""
    lines: list[str] = []
    issues = body.get("issues")
    if isinstance(issues, list):
        for issue in issues:
            lines.extend(_render_issue(issue))
    if not lines:
        lines = _render_details(body.get("details"))
    return list(dict.fromkeys(lines))


def _parse_error_body(body: Any) -> tuple[str | None, str | None, str | None]:
    """Extract ``(detail, code, custom_message)`` from an error response body.

    The body may arrive parsed (the JSON transport) or as raw response text
    (the multipart transport); JSON text is decoded so both render the same
    message and expose the same ``code``. ``body`` itself is never modified.

    ``detail`` is the server's message followed by any per-field validation
    reasons, rendered as ``path: message``. Non-JSON text is used verbatim.
    """
    parsed: Any = body
    if isinstance(body, str):
        text = body.strip()
        if not text:
            return None, None, None
        try:
            parsed = json.loads(text)
        except ValueError:
            return body, None, None
        if not isinstance(parsed, dict):
            return body, None, None

    if not isinstance(parsed, dict):
        return None, None, None

    detail: str | None = None
    code: str | None = None
    custom_message: str | None = None
    error_data = parsed.get("error")
    if isinstance(error_data, dict):
        detail = error_data.get("message") or error_data.get("detail") or None
        code = error_data.get("code")
        custom_message = error_data.get("customMessage")
    elif isinstance(error_data, str) and error_data:
        detail = error_data
    if code is None:
        code = parsed.get("code")
    if custom_message is None:
        custom_message = parsed.get("customMessage")

    reasons = _validation_reasons(parsed)
    if reasons:
        shown = reasons[:_MAX_RENDERED_REASONS]
        rendered = "; ".join(shown)
        if len(reasons) > len(shown):
            rendered += f"; and {len(reasons) - len(shown)} more"
        detail = f"{detail} ({rendered})" if detail else rendered

    return detail, code, custom_message


_API_KEY_IP_RESTRICTED_MESSAGE = (
    "This API key is restricted to configured IP addresses, and this "
    "request's source IP is not allowed"
)
"""The ``error`` string Venice sends with a 403 from an IP-restricted API key."""

_API_KEY_IP_RESTRICTED_PREFIX = _API_KEY_IP_RESTRICTED_MESSAGE.split(",", 1)[0].lower()


def _is_api_key_ip_restricted(body: Any) -> bool:
    """Whether a 403 body is Venice's API-key IP allowlist rejection.

    Compares the body's top-level ``error`` string (not the rendered detail,
    which can carry appended validation reasons) case-insensitively against
    the stable leading clause of :data:`_API_KEY_IP_RESTRICTED_MESSAGE`. The
    body may arrive parsed or as raw JSON text.
    """
    parsed: Any = body
    if isinstance(body, str):
        try:
            parsed = json.loads(body)
        except ValueError:
            return False
    if not isinstance(parsed, dict):
        return False
    error = parsed.get("error")
    if isinstance(error, dict):
        error = error.get("message") or error.get("detail")
    if not isinstance(error, str):
        return False
    return error.strip().lower().startswith(_API_KEY_IP_RESTRICTED_PREFIX)


def _make_status_error(
    message: str | None,
    *,
    request: Any | None = None,
    body: Any | None,
    response: aiohttp.ClientResponse | Any,
    rate_limit_headers: dict[str, str] | None = None,
) -> APIError:
    """Create a specific APIError subclass based on the HTTP status code.

    Args:
        message: Optional error message override.
        request: The request object that caused the error.
        body: Parsed response body with error details.
        response: The HTTP response object.
        rate_limit_headers: Optional pre-extracted rate-limit headers (lowercase
            keys).  When provided these are used instead of ``response.headers``
            for rate-limit information and are cached on the resulting
            :class:`RateLimitError` for distributed backend synchronisation.
            Expected keys: ``x-ratelimit-*``, ``retry-after``.
    """
    status_code = getattr(response, "status", getattr(response, "status_code", 500))
    base_message = message if message else f"HTTP Status {status_code}"
    err_msg = base_message

    detail, error_code, custom_message = _parse_error_body(body)
    if detail:
        err_msg = f"{base_message}: {detail}"

    def _build(exc_cls: type[APIError]) -> APIError:
        exc = exc_cls(err_msg, request=request, response=response, body=body)
        exc.code = error_code
        return exc

    match status_code:
        case 413 | 415:
            # File size / content type → InvalidRequestError
            return _build(InvalidRequestError)

        case 429:
            # Rate limit → RateLimitError with header parsing
            headers = rate_limit_headers or {}
            retry_after_header = headers.get("retry-after") or response.headers.get("Retry-After")
            retry_after_seconds = None
            if retry_after_header:
                date_header = headers.get("date") or response.headers.get("Date")
                retry_after_seconds = _parse_retry_after_header(retry_after_header, date_header)

            remaining_requests_str = headers.get(
                "x-ratelimit-remaining-requests"
            ) or response.headers.get("x-ratelimit-remaining-requests")
            reset_requests_str = headers.get("x-ratelimit-reset-requests") or response.headers.get(
                "x-ratelimit-reset-requests"
            )

            exc: APIError = RateLimitError(
                err_msg,
                request=request,
                response=response,
                body=body,
                retry_after_seconds=retry_after_seconds,
                remaining_requests=_safe_int_parse(remaining_requests_str),
                reset_requests_timestamp=ms_epoch_to_seconds(_safe_float_parse(reset_requests_str)),
                cached_rate_limit_headers=headers,
                custom_message=custom_message,
                is_error_budget=_is_error_budget_response(rate_limit_headers, response),
            )
            exc.code = error_code
            return exc

        # Direct status-code → exception class mapping
        case 400:
            return _build(InvalidRequestError)
        case 401:
            return _build(AuthenticationError)
        case 402:
            return _build(PaymentRequiredError)
        case 403:
            if _is_api_key_ip_restricted(body):
                return _build(ApiKeyIpRestrictedError)
            return _build(PermissionDeniedError)
        case 404:
            return _build(NotFoundError)
        case 410:
            return _build(ModelGoneError)
        case 409:
            return _build(ConflictError)
        case 422:
            return _build(UnprocessableEntityError)
        case 503:
            return _build(ServiceUnavailableError)

        # 5xx → InternalServerError
        case code if 500 <= code < 600:
            return _build(InternalServerError)

        # Unhandled 4xx
        case code if 400 <= code < 500:
            exc = APIError(
                f"Unhandled 4xx error: {err_msg}",
                request=request,
                response=response,
                body=body,
            )
            exc.code = error_code
            return exc

        # Fallback for any other status code
        case _:
            exc = APIError(err_msg, request=request, response=response, body=body)
            exc.code = error_code
            return exc


# Re-export canonical implementations from utils.parsing so that any
# existing callers of ``_safe_int_parse`` / ``_safe_float_parse`` continue
# to work without changes.
from .utils.parsing import ms_epoch_to_seconds  # noqa: E402
from .utils.parsing import safe_float as _safe_float_parse  # noqa: E402
from .utils.parsing import safe_int as _safe_int_parse  # noqa: E402
