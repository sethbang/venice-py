"""
API key management models for Venice AI API.

This module contains Pydantic models for API key creation, listing, rate limits,
and Web3 authentication functionality.
"""

from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator

KNOWN_API_KEY_TYPES: Final[tuple[str, ...]] = ("INFERENCE", "ADMIN")
""":attr:`ApiKey.apiKeyType` and :attr:`CreatedApiKey.apiKeyType` values this
SDK release knows about.

The field is a plain ``str`` so a key type Venice adds later is preserved
rather than failing the whole key listing.
"""

KNOWN_API_KEY_MODEL_PRIVACY_TIERS: Final[tuple[str, ...]] = (
    "ALL",
    "PRIVATE_TEXT",
    "PRIVATE_ONLY",
)
""":attr:`ApiKey.modelPrivacy` values this SDK release knows about.

The field is a plain ``str`` so a tier Venice adds later is preserved rather
than failing the whole key listing. A check that gates on privacy should fail
closed: compare against the tier it requires rather than excluding known ones.
"""

KNOWN_API_KEY_LIMIT_PERIODS: Final[tuple[str, ...]] = ("EPOCH", "MONTH", "LIFETIME")
""":attr:`ApiKey.limitPeriod` and :attr:`CreatedApiKey.limitPeriod` values this
SDK release knows about.

The field is a plain ``str`` so a period Venice adds later is preserved rather
than failing the whole key listing.
"""


_SAFE_MODE_RESPONSE_DESCRIPTION = (
    "Whether image requests made with this key blur images classified as adult "
    "content by default; an image request that sends ``safe_mode`` overrides it. "
    "Keys created before the setting existed report ``True``. ``None`` when the "
    "response carried no value."
)


_IP_ALLOWLIST_RESPONSE_DESCRIPTION = (
    "IPv4 or IPv6 addresses and CIDR subnets allowed to use this key, in "
    "canonical CIDR notation: a single address sent as ``11.22.33.44`` comes "
    "back as ``11.22.33.44/32``. An empty list means any IP address may use "
    "the key. ``None`` when the response carried no allowlist."
)


class ConsumptionLimits(BaseModel):
    """API key consumption limits"""

    model_config = ConfigDict(extra="allow")

    usd: float | None = Field(default=None, description="USD limit")
    diem: float | None = Field(default=None, description="Diem limit")
    vcu: float | None = Field(
        default=None,
        description=(
            "VCU (legacy Diem) limit — deprecated; use ``diem`` instead. "
            "Still accepted by the API for backwards compatibility."
        ),
    )


class TrailingSevenDaysUsage(BaseModel):
    """Usage statistics for trailing 7 days"""

    model_config = ConfigDict(extra="allow")

    usd: str = Field(..., description="USD usage in the trailing 7 days")
    diem: str = Field(..., description="Diem usage in the trailing 7 days")
    vcu: str | None = Field(
        default=None,
        description=(
            "VCU (legacy Diem) usage in the trailing 7 days. Present on the wire "
            "for backwards compatibility; prefer ``diem``."
        ),
    )

    @field_validator("usd", "diem", "vcu", mode="before")
    @classmethod
    def coerce_to_str(cls, v: Any) -> str | None:
        """Convert numeric values to strings for consistency."""
        if v is None:
            return None
        return str(v)


class CurrentPeriodUsage(BaseModel):
    """Usage accrued in the current limit period (per ``limitPeriod``)."""

    model_config = ConfigDict(extra="allow")

    usd: str | None = Field(default=None, description="USD usage in the current period")
    diem: str | None = Field(default=None, description="Diem usage in the current period")
    vcu: str | None = Field(
        default=None, description="VCU (legacy Diem) usage in the current period"
    )

    @field_validator("usd", "diem", "vcu", mode="before")
    @classmethod
    def coerce_to_str(cls, v: Any) -> str | None:
        """Convert numeric values to strings for consistency."""
        if v is None:
            return None
        return str(v)


class ApiKeyUsage(BaseModel):
    """API key usage statistics"""

    model_config = ConfigDict(extra="allow")

    trailingSevenDays: TrailingSevenDaysUsage = Field(
        ..., description="Usage statistics aggregated over the trailing 7-day period"
    )


class ApiKey(BaseModel):
    """API key information"""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="API Key ID")
    apiKeyType: str = Field(
        ...,
        description="API Key type. Known values are in KNOWN_API_KEY_TYPES.",
    )
    description: str = Field(..., description="API Key description")
    last6Chars: str = Field(..., description="Last 6 characters of the API Key")
    createdAt: str | None = Field(default=None, description="API Key creation date")
    expiresAt: str | None = Field(default=None, description="API Key expiration date")
    lastUsedAt: str | None = Field(default=None, description="API Key last used date")
    consumptionLimits: ConsumptionLimits | None = Field(
        default=None,
        description=(
            "API Key consumption limits. Optional — the docs list this as a "
            "non-required response field."
        ),
    )
    modelPrivacy: str | None = Field(
        default=None,
        description=(
            "Which models this key may call, by privacy tier. ``ALL`` allows every "
            "model. ``PRIVATE_TEXT`` requires text and embedding models to be "
            "Private, TEE, or E2EE while other modalities may be Anonymous or "
            "Private. ``PRIVATE_ONLY`` requires every model to be Private, TEE, or "
            "E2EE; Anonymous models are rejected. Known values are in "
            "KNOWN_API_KEY_MODEL_PRIVACY_TIERS."
        ),
    )
    limitPeriod: str | None = Field(
        default=None,
        description=(
            "Period over which the consumption limit resets, e.g. ``EPOCH``, "
            "``MONTH`` or ``LIFETIME``. Known values are in "
            "KNOWN_API_KEY_LIMIT_PERIODS."
        ),
    )
    ipAllowlist: list[str] | None = Field(
        default=None, description=_IP_ALLOWLIST_RESPONSE_DESCRIPTION
    )
    safeMode: bool | None = Field(default=None, description=_SAFE_MODE_RESPONSE_DESCRIPTION)
    usage: ApiKeyUsage | None = Field(default=None, description="Usage statistics")
    currentPeriodUsage: CurrentPeriodUsage | None = Field(
        default=None, description="Usage accrued in the current limit period"
    )


class ApiKeysListResponse(BaseModel):
    """API keys list response"""

    object: str = Field(..., description='Object type, normally ``"list"``')
    data: list[ApiKey] = Field(..., description="List of active API keys")


class CreatedApiKey(BaseModel):
    """Created API key response data"""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="The API Key ID")
    apiKey: str = Field(..., description="The full API key - save immediately!")
    apiKeyType: str = Field(
        ...,
        description="The API Key type. Known values are in KNOWN_API_KEY_TYPES.",
    )
    description: str = Field(..., description="The API Key description")
    expiresAt: str | None = Field(default=None, description="The API Key expiration date")
    consumptionLimit: ConsumptionLimits = Field(..., description="The API Key consumption limits")
    limitPeriod: str | None = Field(
        default=None,
        description=(
            "The consumption-limit period, e.g. ``EPOCH``, ``MONTH`` or ``LIFETIME``. "
            "Known values are in KNOWN_API_KEY_LIMIT_PERIODS."
        ),
    )
    ipAllowlist: list[str] | None = Field(
        default=None, description=_IP_ALLOWLIST_RESPONSE_DESCRIPTION
    )
    safeMode: bool | None = Field(default=None, description=_SAFE_MODE_RESPONSE_DESCRIPTION)


class CreateApiKeyResponse(BaseModel):
    """Create API key response"""

    success: bool = Field(..., description="Success status")
    data: CreatedApiKey = Field(..., description="Created API key information")


class DeleteApiKeyResponse(BaseModel):
    """Delete API key response"""

    model_config = ConfigDict(extra="allow")

    success: bool = Field(..., description="Success status")


class ApiKeyDetailsResponse(BaseModel):
    """API key details response.

    The PATCH ``/api_keys`` response carries a ``success`` flag alongside
    ``data``; it is typed here (optional, not required) so it is no longer
    silently dropped. The GET ``/api_keys/{id}`` response omits ``success``, so
    the field defaults to ``None`` there.
    """

    model_config = ConfigDict(extra="allow")

    data: ApiKey = Field(..., description="API key details")
    success: bool | None = Field(
        default=None, description="Whether the update was successful (present on PATCH responses)"
    )


class RateLimit(BaseModel):
    """Individual rate limit rule"""

    model_config = ConfigDict(extra="allow")

    type: str = Field(..., description="Rate limit type (RPM, RPD, TPM)")
    amount: float = Field(..., description="Rate limit amount")


class ModelRateLimit(BaseModel):
    """Rate limits for a specific model"""

    model_config = ConfigDict(extra="allow")

    apiModelId: str | None = Field(default=None, description="The ID of the API model")
    rateLimits: list[RateLimit] = Field(..., description="Rate limit rules for this model")


class ApiTier(BaseModel):
    """API tier information"""

    model_config = ConfigDict(extra="allow")

    id: str = Field(..., description="The ID of the API tier")
    isCharged: bool = Field(..., description="Whether the API key is pay per use")


# Re-export from canonical location
from venice_ai.core.models.common import Balances  # noqa: E402


class RateLimitsData(BaseModel):
    """Rate limits response data"""

    model_config = ConfigDict(extra="allow")

    accessPermitted: bool = Field(..., description="Whether API key has access to inference APIs")
    apiTier: ApiTier = Field(..., description="API tier information")
    balances: Balances = Field(
        ...,
        description=(
            "What this API key can still spend: the lesser of the account balance "
            "and the key's remaining consumption limit. Not the account balance "
            "(see billing.get_balance())"
        ),
    )
    keyExpiration: str | None = Field(default=None, description="API key expiration timestamp")
    nextEpochBegins: str = Field(..., description="When the next epoch begins")
    rateLimits: list[ModelRateLimit] = Field(..., description="Rate limits for each model")


class RateLimitsResponse(BaseModel):
    """Rate limits endpoint response"""

    model_config = ConfigDict(extra="allow")

    data: RateLimitsData = Field(..., description="Rate limits and balance information")


class RateLimitType(StrEnum):
    """The kinds of rate limit that can be exceeded.

    These are the values ``RateLimitLogEntry.rateLimitType`` carries. Compare
    against these rather than hand-writing the strings::

        if entry.rateLimitType == RateLimitType.UNSUPPORTED_FEATURE_REQUESTS:
            ...

    ``rateLimitType`` stays typed as ``str`` so a value Venice adds later still
    parses instead of failing the whole log listing — the same arrangement as
    :class:`~venice_ai.exceptions.VeniceAPIErrorCode` and ``APIError.code``.
    """

    #: Requests per day.
    RPD = "RPD"
    #: Requests per minute.
    RPM = "RPM"
    #: Tokens per minute.
    TPM = "TPM"
    #: Too many requests returned a non-success status code within the window.
    FAILED_REQUESTS = "FAILED_REQUESTS"
    #: Too many requests asked a model for a feature it does not support
    #: (e.g. vision or tool calling from a model without that capability).
    UNSUPPORTED_FEATURE_REQUESTS = "UNSUPPORTED_FEATURE_REQUESTS"


class RateLimitLogEntry(BaseModel):
    """Rate limit violation log entry"""

    model_config = ConfigDict(extra="allow")

    apiKeyId: str = Field(..., description="API key that exceeded the limit")
    modelId: str = Field(..., description="Model being used when limit was exceeded")
    rateLimitTier: str = Field(..., description="API tier of the rate limit")
    rateLimitType: str = Field(
        ...,
        description=(
            "Type of rate limit exceeded. Compare against :class:`RateLimitType`; "
            "left as ``str`` so an unrecognised future value still parses."
        ),
    )
    timestamp: str = Field(..., description="When the rate limit was exceeded")


class RateLimitLogsResponse(BaseModel):
    """Rate limit logs response"""

    model_config = ConfigDict(extra="allow")

    object: str = Field(..., description='Object type, normally ``"list"``')
    data: list[RateLimitLogEntry] = Field(..., description="The last 50 rate limit logs")


__all__ = [
    "KNOWN_API_KEY_LIMIT_PERIODS",
    "KNOWN_API_KEY_MODEL_PRIVACY_TIERS",
    "KNOWN_API_KEY_TYPES",
    "RateLimitType",
    "ConsumptionLimits",
    "TrailingSevenDaysUsage",
    "CurrentPeriodUsage",
    "ApiKeyUsage",
    "ApiKey",
    "ApiKeysListResponse",
    "CreatedApiKey",
    "CreateApiKeyResponse",
    "DeleteApiKeyResponse",
    "ApiKeyDetailsResponse",
    "RateLimit",
    "ModelRateLimit",
    "ApiTier",
    "Balances",
    "RateLimitsData",
    "RateLimitsResponse",
    "RateLimitLogEntry",
    "RateLimitLogsResponse",
]
