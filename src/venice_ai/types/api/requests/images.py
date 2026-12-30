"""
Image generation, editing, and upscaling request models for Venice.ai API.
"""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from ...identifiers import ModelId
from .common import ANON_USER_ID_DESCRIPTION, AnonUserId

# ============================================================================
# Image Generation Request Models
# ============================================================================


class StyleReference(BaseModel):
    """One style reference image guiding the aesthetic of a generated image."""

    model_config = ConfigDict(extra="forbid")

    image: str = Field(
        ...,
        description=(
            "Style reference as a base64 string (raw or data URI) or an "
            "http(s) URL. Must be under 8MB."
        ),
    )
    strength: float | None = Field(
        default=None,
        ge=0.1,
        le=1,
        description=(
            "How strongly the reference guides the output (0.1-1, default 0.5). "
            "Ignored by models where ``supportsStyleReferenceStrength`` is false."
        ),
    )


class ImageGenerationRequest(BaseModel):
    """Native Venice image generation request"""

    model: ModelId = Field(..., description="Image generation model to use")
    prompt: str = Field(
        ...,
        min_length=1,
        max_length=7500,
        description=(
            "Image description. Per-model caps are exposed via "
            "``promptCharacterLimit`` on GET /models — the server enforces the "
            "model-specific limit; the 7500 ceiling here matches the endpoint spec."
        ),
    )

    # Image dimensions
    width: int | None = Field(default=1024, gt=0, le=1280, description="Image width in pixels")
    height: int | None = Field(default=1024, gt=0, le=1280, description="Image height in pixels")

    # Generation parameters
    cfg_scale: float | None = Field(
        default=None, gt=0, le=20, description="CFG scale (higher = more prompt adherence)"
    )
    steps: int | None = Field(
        default=8,
        gt=0,
        description=(
            "Number of inference steps. Per-model caps are enforced server-side; "
            "8 matches the documented endpoint default."
        ),
    )
    seed: int | None = Field(default=0, ge=-999999999, le=999999999, description="Random seed")

    # Style and enhancement
    style_preset: str | None = Field(default=None, description="Style preset to apply")
    lora_strength: int | None = Field(
        default=None, ge=0, le=100, description="LoRA strength (if model uses LoRAs)"
    )

    # Output control
    format: Literal["jpeg", "png", "webp"] | None = Field(
        default="webp", description="Output image format"
    )
    variants: int | None = Field(
        default=None,
        ge=1,
        le=4,
        description="Number of images to generate (only when return_binary is false)",
    )
    return_binary: bool | None = Field(
        default=False, description="Return binary data instead of base64"
    )
    safe_mode: bool | None = Field(
        default=None,
        description=(
            "Blur images classified as having adult content. When omitted, "
            "the API key's ``safeMode`` setting decides (``False``, unblurred, "
            "for new keys)."
        ),
    )
    hide_watermark: bool | None = Field(default=False, description="Hide Venice watermark")
    embed_exif_metadata: bool | None = Field(
        default=False, description="Embed generation info in EXIF"
    )

    # Resolution control
    resolution: str | None = Field(
        default=None, description="Output resolution: '1K', '2K', or '4K' for supported models"
    )
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "Aspect ratio for the output image (e.g. '1:1', '16:9'). Supported by "
            "models advertising aspect-ratio control (e.g. Nano Banana); allowed "
            "values vary per model — inspect GET /models."
        ),
    )

    # Web-augmented generation
    enable_web_search: bool | None = Field(
        default=None,
        description=(
            "Allow the image model to incorporate recent web-search context. "
            "Supported by models with ``supportsWebSearch``."
        ),
    )

    # Quality control
    quality: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description=(
            "Output quality for quality-aware models (e.g. GPT Image 2). Higher values can "
            "increase the request charge. See the model spec's `qualities` for supported values."
        ),
    )

    enhance_prompt: bool | None = Field(
        default=None,
        description=(
            "Rewrite the prompt before generation to add clarifying visual detail. "
            "Charges additional credits when a rewrite happens and adds up to ~30s "
            "before generation starts. The rewritten prompt comes back URL-encoded "
            "in the ``x-venice-enhanced-prompt`` response header, exposed as "
            "``ImageGenerationResponse.enhanced_prompt``."
        ),
    )
    disable_prompt_optimization_thinking: bool | None = Field(
        default=None,
        description=(
            "Skip the model's prompt-optimization thinking step for faster "
            "generation. Supported only by models that advertise it; ignored "
            "rather than rejected by the rest. Omit for the model default."
        ),
    )
    style_references: list[StyleReference] | None = Field(
        default=None,
        description=(
            "Style reference images guiding the aesthetic of the output. Only "
            "supported by models with ``supportsStyleReferences``."
        ),
    )
    transparent_background: bool | None = Field(
        default=None,
        description=(
            "Return the image with a transparent background (alpha channel). Only "
            "supported by models whose constraints set ``supportsTransparentBackground`` "
            "and only with ``format`` ``png`` or ``webp``; the server rejects the "
            "request otherwise. Omit or pass ``False`` to keep the model's default "
            "background."
        ),
    )

    anon_user_id: AnonUserId | None = Field(
        default=None,
        description=ANON_USER_ID_DESCRIPTION,
    )


class SimpleImageGenerationRequest(BaseModel):
    """OpenAI-compatible image generation request"""

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description=(
            "Image description. The OpenAI-compatible endpoint caps prompts at "
            "1500 characters per the API spec."
        ),
    )

    # Basic parameters
    model: ModelId | None = Field(default="default", description="Model to use")
    n: int | None = Field(default=1, ge=1, le=1, description="Number of images (Venice supports 1)")
    size: (
        Literal[
            "auto",
            "256x256",
            "512x512",
            "1024x1024",
            "1536x1024",
            "1024x1536",
            "1792x1024",
            "1024x1792",
        ]
        | None
    ) = Field(default="auto", description="Image size")

    # Output control
    response_format: Literal["b64_json", "url"] | None = Field(
        default="b64_json", description="Response format"
    )
    output_format: Literal["jpeg", "png", "webp"] | None = Field(
        default="png", description="Output image format"
    )

    # OpenAI compatibility (not used by Venice)
    quality: Literal["auto", "high", "medium", "low", "hd", "standard"] | None = Field(
        default="auto", description="Quality setting (compatibility only)"
    )
    style: Literal["vivid", "natural"] | None = Field(
        default="natural", description="Style setting (compatibility only)"
    )
    background: Literal["transparent", "opaque", "auto"] | None = Field(
        default="auto",
        description=(
            "``transparent`` returns the image with a transparent background "
            "(alpha channel). Only supported by models whose constraints set "
            "``supportsTransparentBackground`` and with ``output_format`` ``png`` "
            "or ``webp``; the server rejects the request otherwise. ``auto``, "
            "``opaque`` and ``None`` keep the model's default background."
        ),
    )
    moderation: Literal["low", "auto"] | None = Field(
        default="auto",
        description=(
            "Moderation level. ``low`` returns unblurred output; ``auto`` follows "
            "the API key's ``safeMode`` setting."
        ),
    )
    output_compression: int | None = Field(
        default=100, ge=0, le=100, description="Compression level (compatibility only)"
    )
    user: str | None = Field(default=None, description="User identifier (compatibility only)")

    anon_user_id: AnonUserId | None = Field(
        default=None,
        description=ANON_USER_ID_DESCRIPTION,
    )


class ImageUpscaleRequest(BaseModel):
    """Image upscale request.

    ``POST /image/upscale`` takes exactly three fields. The older ``enhance``,
    ``enhancePrompt``, ``enhanceCreativity`` and ``replication`` fields were
    removed server-side and are no longer sent.
    """

    image: str | Any = Field(..., description="Image to upscale (file upload or base64 string)")

    scale: float | None = Field(
        default=2,
        ge=2,
        le=4,
        description=(
            "Scale factor for upscaling, any value from 2 to 4 inclusive "
            "(so 3 is valid; 1 is rejected). "
            "A large scale on a large image is dynamically reduced to keep the "
            "result within the maximum size limit."
        ),
    )
    creativity: float | None = Field(
        default=None,
        description=(
            "How much detail and texture the upscaler adds; higher values add "
            "more, lower stay closer to the source. The server clamps this to "
            "0-0.02 (default 0.01) rather than rejecting out-of-range values, so "
            "the SDK forwards whatever you pass."
        ),
    )


class ImageEditRequest(BaseModel):
    """Image edit request.

    ``POST /image/edit`` declares ``additionalProperties: false`` and does not
    accept ``quality``. It is valid on ``POST /image/multi-edit``, which is
    where :class:`ImageMultiEditRequest` models it.
    """

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32768,
        description=(
            "Text directions for editing the image. Per-model caps are exposed "
            "via ``promptCharacterLimit`` on GET /models; 32768 matches the "
            "endpoint spec ceiling."
        ),
    )
    model: str | None = Field(
        default=None,
        description="Edit model (e.g., 'flux-2-max-edit', 'nano-banana-3-edit')",
    )
    image: str | Any = Field(..., description="Image to edit (file, base64, or URL)")
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "Aspect ratio for the output (e.g. '1:1', '16:9'), or 'auto' to use the "
            "closest supported ratio to the input image. Omit to use the model's "
            "default; supported values vary per model."
        ),
    )
    safe_mode: bool | None = Field(
        default=None,
        description=(
            "Blur images classified as having adult content. When omitted, "
            "the API key's ``safeMode`` setting decides (``False``, unblurred, "
            "for new keys)."
        ),
    )
    resolution: str | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description=(
            "Resolution tier for the output image (e.g. '1K', '2K', '4K'). "
            "Supported values vary by model; defaults to '1K' server-side."
        ),
    )
    output_format: Literal["jpeg", "png", "webp"] | None = Field(
        default=None,
        description=(
            "Output format for the edited image. When omitted, the format is "
            "inferred from resolution (PNG for 1K edits, JPEG for 2K/4K edits), "
            "or PNG at any resolution when ``transparent_background`` is true."
        ),
    )
    enhance_prompt: bool | None = Field(
        default=None,
        description=(
            "Rewrite the prompt before generation to add clarifying visual detail. "
            "Charges additional credits when a rewrite happens and adds up to ~30s "
            "before generation starts. The rewritten prompt comes back URL-encoded "
            "in the ``x-venice-enhanced-prompt`` response header, exposed as "
            "``ImageGenerationResponse.enhanced_prompt``."
        ),
    )
    disable_prompt_optimization_thinking: bool | None = Field(
        default=None,
        description=(
            "Skip the model's prompt-optimization thinking step for faster "
            "generation. Supported only by models that advertise it; ignored "
            "rather than rejected by the rest. Omit for the model default."
        ),
    )
    transparent_background: bool | None = Field(
        default=None,
        description=(
            "Return the edited image with a transparent background (alpha "
            "channel). Only supported by models whose constraints set "
            "``supportsTransparentBackground``; when set, ``output_format`` must "
            "be ``png`` or ``webp`` (or omitted, which then defaults to PNG). "
            "The server rejects the request otherwise. Omit or pass ``False`` "
            "to keep the model's default background."
        ),
    )

    anon_user_id: AnonUserId | None = Field(
        default=None,
        description=ANON_USER_ID_DESCRIPTION,
    )


class ImageBackgroundRemoveRequest(BaseModel):
    """Request model for background removal."""

    image: str | None = Field(default=None, description="Base64-encoded image data")
    image_url: str | None = Field(
        default=None, description="URL of the image to remove the background from"
    )

    anon_user_id: AnonUserId | None = Field(
        default=None,
        description=ANON_USER_ID_DESCRIPTION,
    )


class ImageMultiEditRequest(BaseModel):
    """Request model for ``POST /image/multi-edit``.

    The endpoint accepts an ``images`` array of base64 / URL inputs (the first
    is the base image; remaining ones are layered on top). The maximum is per
    model: the catalog's ``model_spec.constraints.maxInputImages``, or 3 when
    absent (1 when ``combineImages`` is false). It is not checked here; the API
    rejects too many inputs. ``modelId`` selects the edit model. ``safe_mode``
    blurs adult outputs; when omitted, the API key's ``safeMode`` setting decides.
    """

    prompt: str = Field(
        ...,
        min_length=1,
        max_length=32768,
        description="Edit instruction (per-model cap via ``promptCharacterLimit``).",
    )
    images: list[str] = Field(
        ...,
        min_length=1,
        description=(
            "Layered images, at least one; the maximum is per model. Each is a base64 "
            "string or http(s) URL. The first image is treated as the base; remaining "
            "images are edit layers."
        ),
    )
    modelId: str | None = Field(
        default=None,
        description="Edit model ID (e.g. ``firered-image-edit``, ``flux-2-max-edit``).",
    )
    safe_mode: bool | None = Field(
        default=None,
        description=(
            "Blur images classified as having adult content. When omitted, "
            "the API key's ``safeMode`` setting decides (``False``, unblurred, "
            "for new keys)."
        ),
    )
    resolution: str | None = Field(
        default=None,
        min_length=1,
        max_length=10,
        description=(
            "Resolution tier for the output image (e.g. '1K', '2K', '4K'). "
            "Supported values vary by model; defaults to '1K' server-side."
        ),
    )
    aspect_ratio: str | None = Field(
        default=None,
        description=(
            "Aspect ratio for the output (e.g. '1:1', '16:9'), or 'auto'. Omit "
            "or pass 'auto' to infer it from the first input image; supported "
            "values vary per model."
        ),
    )
    output_format: Literal["jpeg", "png", "webp"] | None = Field(
        default=None,
        description=(
            "Output format for the edited image. When omitted, the format is "
            "inferred from resolution (PNG for 1K edits, JPEG for 2K/4K edits), "
            "or PNG at any resolution when ``transparent_background`` is true."
        ),
    )
    quality: Literal["low", "medium", "high"] | None = Field(
        default=None,
        description=(
            "Output quality for supported models (e.g. GPT Image 2). Higher "
            "values can increase the request charge."
        ),
    )

    # ============================================================================
    # Export All Models
    # ============================================================================

    enhance_prompt: bool | None = Field(
        default=None,
        description=(
            "Rewrite the prompt before generation to add clarifying visual detail. "
            "Charges additional credits when a rewrite happens and adds up to ~30s "
            "before generation starts. The rewritten prompt comes back URL-encoded "
            "in the ``x-venice-enhanced-prompt`` response header, exposed as "
            "``ImageGenerationResponse.enhanced_prompt``."
        ),
    )
    disable_prompt_optimization_thinking: bool | None = Field(
        default=None,
        description=(
            "Skip the model's prompt-optimization thinking step for faster "
            "generation. Supported only by models that advertise it; ignored "
            "rather than rejected by the rest. Omit for the model default."
        ),
    )
    transparent_background: bool | None = Field(
        default=None,
        description=(
            "Return the edited image with a transparent background (alpha "
            "channel). Only supported by models whose constraints set "
            "``supportsTransparentBackground``; when set, ``output_format`` must "
            "be ``png`` or ``webp`` (or omitted, which then defaults to PNG). "
            "The server rejects the request otherwise. Omit or pass ``False`` "
            "to keep the model's default background."
        ),
    )

    anon_user_id: AnonUserId | None = Field(
        default=None,
        description=ANON_USER_ID_DESCRIPTION,
    )


__all__ = [
    "ImageGenerationRequest",
    "SimpleImageGenerationRequest",
    "ImageUpscaleRequest",
    "ImageEditRequest",
    "ImageBackgroundRemoveRequest",
    "ImageMultiEditRequest",
]
