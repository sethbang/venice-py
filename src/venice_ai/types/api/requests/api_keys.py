"""
API key management request models for Venice.ai API.
"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

from ...._date_validation import validate_expires_at as validate_expires_at_format
from .common import ConsumptionLimit

# ============================================================================
# API Keys Request Models
# ============================================================================

_IP_ALLOWLIST_DESCRIPTION = (
    "Globally reachable IPv4 or IPv6 addresses and CIDR subnets allowed to use "
    "this key (at most 100 entries, each at most 64 characters), e.g. "
    "``['11.22.33.44', '11.22.33.0/24', '2a00:1::/48']``. An empty list allows "
    "requests from any IP address, as does omitting the field."
)

_IpAllowlistEntry = Annotated[str, StringConstraints(max_length=64)]

_SAFE_MODE_DESCRIPTION = (
    "Whether image requests made with this key blur images classified as adult "
    "content by default. An image request that sends ``safe_mode`` (or "
    '``moderation="low"`` on /images/generations) overrides it. Omit to get the '
    "server default, which is ``False`` (unblurred) for new keys. It can only be "
    "set when the key is created."
)


class CreateApiKeyRequest(BaseModel):
    """Create API key request"""

    apiKeyType: Literal["INFERENCE", "ADMIN"] = Field(..., description="API key type")
    description: str = Field(..., description="API key description")
    consumptionLimit: ConsumptionLimit | None = Field(default=None, description="Spending limits")
    modelPrivacy: Literal["ALL", "PRIVATE_TEXT", "PRIVATE_ONLY"] | None = Field(
        default=None,
        description=(
            "Which models this key may call, by privacy tier. ``ALL`` allows every model. ``PRIVATE_TEXT`` requires text and embedding models to be Private, TEE, or E2EE while other modalities may be Anonymous or Private. ``PRIVATE_ONLY`` requires every model to be Private, TEE, or E2EE; Anonymous models are rejected. Omit to let the account default apply."
        ),
    )
    limitPeriod: Literal["EPOCH", "MONTH", "LIFETIME"] | None = Field(
        default=None, description="Period over which the consumption limit resets"
    )
    expiresAt: str | None = Field(
        default=None, description="Expiration date (ISO format, date, or empty string)"
    )
    ipAllowlist: list[_IpAllowlistEntry] | None = Field(
        default=None, max_length=100, description=_IP_ALLOWLIST_DESCRIPTION
    )
    safeMode: bool | None = Field(default=None, description=_SAFE_MODE_DESCRIPTION)

    model_config = ConfigDict(extra="forbid")

    @field_validator("expiresAt")
    @classmethod
    def validate_expires_at(cls, v: Any) -> Any:
        if v is not None:
            # Use shared validation utility
            return validate_expires_at_format(v, "expiresAt")
        return v


class UpdateApiKeyRequest(BaseModel):
    """Request model for updating an existing API key."""

    id: str = Field(..., description="ID of the API key to update")
    description: str | None = Field(default=None, description="New description for the key")
    expiresAt: str | None = Field(default=None, description="New expiration date (ISO 8601)")
    consumptionLimit: ConsumptionLimit | None = Field(
        default=None, description="Epoch consumption limits"
    )
    modelPrivacy: Literal["ALL", "PRIVATE_TEXT", "PRIVATE_ONLY"] | None = Field(
        default=None,
        description=(
            "Which models this key may call, by privacy tier. ``ALL`` allows every "
            "model. ``PRIVATE_TEXT`` requires text and embedding models to be "
            "Private, TEE, or E2EE while other modalities may be Anonymous or "
            "Private. ``PRIVATE_ONLY`` requires every model to be Private, TEE, or "
            "E2EE; Anonymous models are rejected. Omit to let the account default apply."
        ),
    )
    limitPeriod: Literal["EPOCH", "MONTH", "LIFETIME"] | None = Field(
        default=None, description="Period over which the consumption limit resets"
    )

    ipAllowlist: list[_IpAllowlistEntry] | None = Field(
        default=None,
        max_length=100,
        description=(
            "Replacement IP allowlist: globally reachable IPv4 or IPv6 addresses "
            "and CIDR subnets allowed to use this key (at most 100 entries). An "
            "empty list removes the restriction so any IP address may use the "
            "key. Omit to leave the key's current allowlist unchanged."
        ),
    )

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    @field_validator("expiresAt")
    @classmethod
    def validate_expires_at(cls, v: Any) -> Any:
        if v is not None:
            return validate_expires_at_format(v, "expiresAt")
        return v


class Web3CreateApiKeyRequest(BaseModel):
    """Web3 API key creation request"""

    apiKeyType: Literal["INFERENCE", "ADMIN"] = Field(
        ...,
        description=(
            "API key type. Must match the type named in the signed message, so pass "
            "the same value to get_web3_token(). A legacy token can only create "
            "INFERENCE keys."
        ),
    )
    address: str = Field(..., description="The wallet address passed to get_web3_token()")
    signature: str = Field(
        ...,
        description=(
            "The personal_sign signature of the message get_web3_token() returned "
            "(of the token itself for a legacy token requested without an address)"
        ),
    )
    token: str = Field(..., description="Token from get_web3_token(). Each token mints one key.")

    # Optional parameters
    description: str | None = Field(default="Web3 API Key", description="API key description")
    consumptionLimit: ConsumptionLimit | None = Field(default=None, description="Spending limits")
    modelPrivacy: Literal["ALL", "PRIVATE_TEXT", "PRIVATE_ONLY"] | None = Field(
        default=None,
        description=(
            "Which models this key may call, by privacy tier. ``ALL`` allows every "
            "model. ``PRIVATE_TEXT`` requires text and embedding models to be "
            "Private, TEE, or E2EE while other modalities may be Anonymous or "
            "Private. ``PRIVATE_ONLY`` requires every model to be Private, TEE, or "
            "E2EE; Anonymous models are rejected. Omit to let the account default apply."
        ),
    )
    limitPeriod: Literal["EPOCH", "MONTH", "LIFETIME"] | None = Field(
        default=None, description="Period over which the consumption limit resets"
    )
    expiresAt: str | None = Field(default=None, description="Expiration date")
    ipAllowlist: list[_IpAllowlistEntry] | None = Field(
        default=None, max_length=100, description=_IP_ALLOWLIST_DESCRIPTION
    )
    safeMode: bool | None = Field(default=None, description=_SAFE_MODE_DESCRIPTION)

    model_config = ConfigDict(extra="forbid")


# ============================================================================
# Query Parameter Models
# ============================================================================


_API_TYPE_ALIASES = {"chat": "text"}


def _normalize_model_type(v: str | None) -> str | None:
    if isinstance(v, str):
        return _API_TYPE_ALIASES.get(v, v)
    return v


class ModelsQueryParams(BaseModel):
    """Query parameters for models endpoint"""

    type: str | None = Field(
        default=None,
        description=(
            "Filter models by type. Official API enum: asr, embedding, image, music, text, "
            "tts, upscale, inpaint, video. Also accepts 'code' and 'all'. "
            "SDK alias: 'chat' is normalized to 'text' to match the user-facing language "
            "used elsewhere in the SDK (e.g. ``client.models.resolve(type='chat')``)."
        ),
    )

    @field_validator("type", mode="before")
    @classmethod
    def _alias_chat_to_text(cls, v: Any) -> Any:
        return _normalize_model_type(v)


class ModelTraitsQueryParams(BaseModel):
    """Query parameters for model traits endpoint"""

    type: str | None = Field(
        default="text",
        description=(
            "Filter traits by model type. Official API enum: asr, embedding, image, music, "
            "text, tts, upscale, inpaint, video. Also accepts 'code' and 'all'. "
            "SDK alias: 'chat' is normalized to 'text'."
        ),
    )

    @field_validator("type", mode="before")
    @classmethod
    def _alias_chat_to_text(cls, v: Any) -> Any:
        return _normalize_model_type(v)


class BillingUsageHistoryQueryParams(BaseModel):
    """Query parameters for GET /billing/usage-history.

    The first request of a walk takes the filters; a continuation request sends
    only ``cursor`` (the filters travel inside the cursor, and the server rejects
    filter parameters sent alongside one).
    """

    currency: str | None = Field(
        default=None, description="Filter by consumable currency (USD, DIEM, BUNDLED_CREDITS)"
    )
    cursor: str | None = Field(
        default=None,
        description=(
            "Opaque continuation token from a prior response's nextCursor. Sent "
            "alone; never combined with filter parameters."
        ),
    )
    startTimestamp: str | None = Field(
        default=None,
        description="Inclusive lower bound on entry timestamps (ISO 8601 UTC). First page only.",
    )
    endTimestamp: str | None = Field(
        default=None, description="Exclusive upper bound on entry timestamps (ISO 8601 UTC)."
    )
    pageSize: int | None = Field(
        default=None, ge=10, le=1000, description="Entries per page (10-1000, server default 1000)."
    )


class DeleteApiKeyQueryParams(BaseModel):
    """Query parameters for deleting API key"""

    id: str | None = Field(default=None, description="API key ID to delete")


# ============================================================================
# Export All Models
# ============================================================================

__all__ = [
    "CreateApiKeyRequest",
    "UpdateApiKeyRequest",
    "Web3CreateApiKeyRequest",
    "ModelsQueryParams",
    "ModelTraitsQueryParams",
    "BillingUsageHistoryQueryParams",
    "DeleteApiKeyQueryParams",
]
