"""
Video generation request models for Venice AI API.

This module provides separate request models for:
- Text-to-Video (T2V): VideoTextToVideoRequest
- Image-to-Video (I2V): VideoImageToVideoRequest

This separation ensures correct field requiredness since image_url is
required for I2V models but not applicable for T2V models.

All parameter constraints (durations, resolutions, aspect_ratios) should be
validated against the model's constraints from the models API response -
NOT hardcoded validators. Each model supports different subsets.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _validate_media_url(v: str) -> str:
    """Ensure a media URL is an http(s) URL or a data: URI."""
    if not (v.startswith("http://") or v.startswith("https://") or v.startswith("data:")):
        raise ValueError("URL must start with 'http://', 'https://', or 'data:'")
    return v


def _reject_draft_and_upgrade(draft: bool | None, draft_task_id: str | None) -> None:
    """A request either makes a draft or upgrades one; the two fields never travel together."""
    if draft is not None and draft_task_id is not None:
        raise ValueError("draft and draft_task_id cannot be combined")


class VideoElement(BaseModel):
    """Structured element for advanced element-aware video models
    (e.g. Kling O3 R2V). Each element defines a character or object that can
    be referenced in the prompt as ``@Element1``, ``@Element2``, etc.

    An element is described by exactly one kind of media source: either
    images (``frontal_image_url`` and/or ``reference_image_urls``) or a single
    reference ``video_url``. The API rejects an element that carries both, and
    an element with neither describes nothing.

    A key this model does not declare is sent as given.
    """

    model_config = ConfigDict(extra="allow")

    frontal_image_url: str | None = Field(
        default=None,
        description="Frontal reference image for this element (HTTP URL or data: URI).",
    )
    reference_image_urls: list[str] | None = Field(
        default=None,
        max_length=3,
        description="Optional additional reference images for this element (up to 3).",
    )
    video_url: str | None = Field(
        default=None,
        description=(
            "Reference video for this element (HTTP URL or data: URI), used by "
            "element-aware models that accept per-element motion donors. "
            "Mutually exclusive with the image fields."
        ),
    )

    @field_validator("frontal_image_url", "video_url")
    @classmethod
    def _validate_optional_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return _validate_media_url(v)

    @field_validator("reference_image_urls")
    @classmethod
    def _validate_refs(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            for url in v:
                _validate_media_url(url)
        return v

    @model_validator(mode="after")
    def _check_single_media_source(self) -> "VideoElement":
        has_images = self.frontal_image_url is not None or bool(self.reference_image_urls)
        has_video = self.video_url is not None
        if has_images and has_video:
            raise ValueError(
                "An element takes either image URLs (frontal_image_url / "
                "reference_image_urls) or a video_url, not both"
            )
        if not has_images and not has_video:
            raise ValueError(
                "An element needs a media source: frontal_image_url, "
                "reference_image_urls, or video_url"
            )
        return self


class VideoKeyframe(BaseModel):
    """One keyframe image pinned to a frame position in the generated video."""

    model_config = ConfigDict(extra="allow")

    image_url: str = Field(..., description="Keyframe image as a URL or data URL.")
    frame_index: int = Field(
        ...,
        ge=0,
        description=(
            "Frame position in the generated 24 fps video. Must be unique across "
            "keyframes and no greater than ``duration × 24``."
        ),
    )


class VideoImageReference(BaseModel):
    """A reference image with its own role, prompt name or voice.

    Use it in ``image_references`` instead of a plain URL in
    ``reference_image_urls`` when a reference needs one of these extras.
    """

    model_config = ConfigDict(extra="forbid")

    image_url: str = Field(..., description="The reference image, as a URL or data URL.")
    type: Literal["subject", "background"] | None = Field(
        default=None,
        description=(
            "Whether the image shows a subject or a background. Used by PixVerse C1 "
            "reference-to-video; the server defaults to ``subject``."
        ),
    )
    ref_name: str | None = Field(
        default=None,
        description=(
            "The name the prompt uses for the image. Used by PixVerse C1 "
            "reference-to-video; the server defaults to Image1, Image2 and so on."
        ),
    )
    audio_url: str | None = Field(
        default=None,
        description=(
            "The voice of the person or character in the image (WAV or MP3, URL or "
            "data URL), on models whose ``constraints.per_reference_audio`` is true."
        ),
    )

    @field_validator("image_url", "audio_url")
    @classmethod
    def _validate_url(cls, v: str | None) -> str | None:
        return v if v is None else _validate_media_url(v)


class VideoVideoReference(BaseModel):
    """A reference clip with an optional label and voice, for ``video_references``."""

    model_config = ConfigDict(extra="forbid")

    video_url: str = Field(..., description="The reference clip, as a URL or data URL.")
    ref_name: str | None = Field(default=None, description="An optional label for the clip.")
    audio_url: str | None = Field(
        default=None,
        description=(
            "The voice of the person or character in the clip (WAV or MP3, URL or data URL)."
        ),
    )

    @field_validator("video_url", "audio_url")
    @classmethod
    def _validate_url(cls, v: str | None) -> str | None:
        return v if v is None else _validate_media_url(v)


class CameraKeyframe(BaseModel):
    """One camera pose pinned to a normalized time in the generated video.

    Distinct from :class:`VideoKeyframe`, which pins an *image* to a frame
    index. This pins where the *camera* is, relative to its initial position.
    """

    model_config = ConfigDict(extra="forbid")

    time: float = Field(
        ...,
        ge=0,
        le=1,
        description=(
            "Normalized position in the clip, 0 (start) to 1 (end). Must be "
            "strictly increasing across the trajectory."
        ),
    )
    azimuth: float = Field(
        ...,
        description=(
            "Horizontal camera angle in degrees, signed. Unbounded per keyframe, "
            "but total absolute travel across the trajectory is capped at 32 turns."
        ),
    )
    elevation: float = Field(
        ...,
        ge=-90,
        le=90,
        description="Vertical camera angle in degrees.",
    )
    distance: float = Field(
        ...,
        gt=0,
        description=("Camera distance relative to its initial position; 1 leaves it unchanged."),
    )


#: Maximum total absolute azimuth travel across a trajectory, in degrees.
#: The spec states the limit as "at most 32 turns".
MAX_AZIMUTH_TRAVEL_DEGREES = 32 * 360


def _validate_camera_trajectory(
    keyframes: list[CameraKeyframe] | None,
) -> list[CameraKeyframe] | None:
    """Enforce the two constraints JSON Schema cannot express.

    Both are stated in the spec's prose only, so nothing upstream of the API
    rejects them: strictly increasing ``time``, and total absolute azimuth
    travel of at most 32 turns.
    """
    if not keyframes:
        return keyframes

    for earlier, later in zip(keyframes, keyframes[1:], strict=False):
        if later.time <= earlier.time:
            raise ValueError(
                "camera_trajectory times must be strictly increasing; "
                f"got {earlier.time} followed by {later.time}"
            )

    travel = sum(
        abs(later.azimuth - earlier.azimuth)
        for earlier, later in zip(keyframes, keyframes[1:], strict=False)
    )
    if travel > MAX_AZIMUTH_TRAVEL_DEGREES:
        raise ValueError(
            "camera_trajectory total absolute azimuth travel must be at most "
            f"32 turns ({MAX_AZIMUTH_TRAVEL_DEGREES} degrees); got {travel}"
        )
    return keyframes


class SeedanceConsents(BaseModel):
    """Seedance face-media consent attestations.

    Required by ``POST /video/queue`` only when the submitted media contains
    faces; the API returns a 409 ``needs_consent`` (with the policy text)
    otherwise. Each flag must be ``True`` (swagger declares ``enum: [true]``).

    A key this model does not declare is sent as given.
    """

    model_config = ConfigDict(extra="allow")

    confirmed_terms_and_privacy: Literal[True] = Field(
        ...,
        description="Confirms acceptance of the current Seedance face-media policy text.",
    )
    confirmed_legal_right: Literal[True] = Field(
        ...,
        description="Confirms the API user has the legal right to use the face-bearing media.",
    )
    confirmed_screening_acknowledged: Literal[True] = Field(
        ...,
        description="Acknowledges submitted media may be screened before private asset submission.",
    )


class VideoConsents(BaseModel):
    """Provider-specific consent attestations for video generation.

    A key this model does not declare is sent as given.
    """

    model_config = ConfigDict(extra="allow")

    seedance: SeedanceConsents | None = Field(
        default=None, description="Seedance face-media consent attestations."
    )


class VideoRequestBase(BaseModel):
    """
    Base fields shared by all video generation requests.

    Note: This class does NOT validate duration/resolution/aspect_ratio
    against hardcoded lists. Each model supports different values.
    Validate against model.model_spec.constraints at runtime.
    """

    model: str = Field(
        ...,
        description="Video model ID (e.g., 'wan-2.6-text-to-video', 'wan-3-0-prime-image-to-video')",
    )
    prompt: str | None = Field(
        default=None,
        min_length=1,
        max_length=20000,
        description=(
            "Text prompt for video generation (max 20000 chars on newer models). "
            "Generation models need one; upscale and enhancement models that work "
            "from a source video do not."
        ),
    )
    duration: str | None = Field(
        default=None,
        description=(
            "Duration of generated video (e.g., '5s', '10s'). Valid values vary by "
            "model. Generation models require it; upscale and other video-to-video "
            "models take the length from the source video and omit it."
        ),
    )
    negative_prompt: str | None = Field(
        default=None,
        max_length=20000,
        description=(
            "Optional negative prompt. Per-model max length varies (default 2500, "
            "up to 20000). The API has no default — omit to skip."
        ),
    )
    resolution: str | None = Field(
        default=None,
        description=(
            "Output resolution (e.g., '720p', '1080p'). Valid values vary by "
            "model; some models don't accept resolution. Omit to use the model's "
            "default (use ``upscale_factor`` for upscale models)."
        ),
    )
    audio: bool | None = Field(
        default=None,
        description="Generate audio if model supports it. Check model.model_spec.constraints.audio_configurable.",
    )
    upscale_factor: Literal[1, 2, 4] | None = Field(
        default=None,
        description=(
            "For upscale models only: 1 = quality enhancement, 2 = double resolution "
            "(default for topaz-video-upscale), 4 = quadruple."
        ),
    )
    end_image_url: str | None = Field(
        default=None,
        description=(
            "For models supporting end images / transitions, the end-frame image "
            "(HTTP URL or data: URI)."
        ),
    )
    image_strength: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "How strongly the input image guides an image-to-video generation, "
            "from 0 to 1. Supported on models that declare image strength; "
            "omit to use the provider default (1). Queue-only: it does not "
            "change price, and ``/video/quote`` does not accept it."
        ),
    )
    audio_url: str | None = Field(
        default=None,
        description=(
            "For models supporting background audio input (WAV/MP3, max 30s, 15MB). "
            "HTTP URL or data: URI."
        ),
    )
    video_url: str | None = Field(
        default=None,
        description=(
            "For video-to-video / upscale models, the source video "
            "(MP4/MOV/WebM). HTTP URL or data: URI."
        ),
    )
    reference_image_urls: list[str] | None = Field(
        default=None,
        max_length=30,
        description=(
            "Up to 30 reference images for character/style consistency. Each must be "
            "a URL or data URL."
        ),
    )
    reference_audio_urls: list[str] | None = Field(
        default=None,
        max_length=10,
        description=(
            "Up to 10 reference audio URLs (role 'reference_audio') for R2V models "
            "(e.g. Seedance 2.0 R2V) used as donors for vocal timbre/narration/SFX. "
            "Per-clip 2-15s, .wav/.mp3; aggregate <=15s. Must be paired with at least "
            "one reference image or reference video. Each must be a URL or data URL."
        ),
    )
    reference_video_urls: list[str] | None = Field(
        default=None,
        max_length=10,
        description=(
            "Up to 10 reference video URLs (role 'reference_video') for R2V models "
            "(e.g. Seedance 2.0 R2V) used to inherit subject motion, camera movement, "
            "and overall style. Per-clip 2-15s, .mp4/.mov, <=50MB; aggregate <=15s. "
            "Each must be a URL or data URL."
        ),
    )
    image_references: list[VideoImageReference] | None = Field(
        default=None,
        max_length=30,
        description=(
            "Up to 30 reference images as objects, so each can carry a role, a "
            "prompt name or its own voice. For models with reference image support."
        ),
    )
    video_references: list[VideoVideoReference] | None = Field(
        default=None,
        max_length=5,
        description=(
            "Up to 5 reference clips, each with an optional voice, for models whose "
            "``constraints.per_reference_audio`` is true (e.g. Wan 2.7 R2V)."
        ),
    )
    draft: bool | None = Field(
        default=None,
        description=(
            "Seedance 2.5 only (models with ``supportsDraftMode``): generate a fast "
            "480p draft. The response carries ``draft_task_id`` for a 1080p or 4k "
            "upgrade within 14 days."
        ),
    )
    draft_task_id: str | None = Field(
        default=None,
        description=(
            "Seedance 2.5 only: the ``queue_id`` of your own draft to upgrade. The "
            "API still validates the upgrade like a new generation, so send the "
            "draft's prompt and duration (and, for text-to-video, aspect ratio) too; "
            "media inputs are not needed. Cannot be combined "
            "with ``draft``."
        ),
    )
    elements: list[VideoElement] | None = Field(
        default=None,
        max_length=4,
        description=(
            "Up to 4 structured elements for advanced element-aware models (Kling O3 R2V). "
            "Reference in prompt as @Element1, @Element2, etc."
        ),
    )
    scene_image_urls: list[str] | None = Field(
        default=None,
        max_length=4,
        description=(
            "Up to 4 scene reference images for advanced element-aware models. Reference "
            "in prompt as @Image1, @Image2, etc."
        ),
    )
    omni_reference_task_type: Literal["auto", "reference", "edit", "extend"] | None = Field(
        default=None,
        description=(
            "Seedance 2.5 reference-to-video task-type hint forwarded to BytePlus. "
            "Pre-guides the classification the model would otherwise infer from the "
            "prompt; ``edit`` pairs with a source-matched ``duration``."
        ),
    )
    reference_document_urls: list[str] | None = Field(
        default=None,
        max_length=1,
        description=(
            "For models with document / webpage Omni-Reference (Wan 3.0), up to 1 "
            "URL or data URL. Venice fetches it and forwards it as a file (<=100 MB)."
        ),
    )
    keyframes: list[VideoKeyframe] | None = Field(
        default=None,
        max_length=10,
        description=(
            "For keyframe-driven models: up to 10 images pinned to frame positions "
            "in the generated 24 fps video."
        ),
    )
    camera_trajectory: list[CameraKeyframe] | None = Field(
        default=None,
        min_length=2,
        max_length=12,
        description=(
            "For H3 Max Multi-Angle only: 2-12 camera poses describing the path "
            "the camera takes. Requires ``image_url``, and the output aspect "
            "ratio follows that image. Omit to leave the camera path to the model."
        ),
    )

    @field_validator("camera_trajectory")
    @classmethod
    def _check_camera_trajectory(
        cls, v: list[CameraKeyframe] | None
    ) -> list[CameraKeyframe] | None:
        return _validate_camera_trajectory(v)

    # ---- Enhancement (Topaz-style) models only -----------------------------
    enhancement_model: str | None = Field(
        default=None,
        description=(
            "Provider-side enhancement model. Allowed values are published per "
            "model under ``constraints.topaz.models`` on ``GET /models``."
        ),
    )
    compression: float | None = Field(
        default=None, ge=0, le=1, description="Compression-artifact removal level (0.0-1.0)."
    )
    creativity: float | None = Field(
        default=None, ge=0, le=1, description="How much new detail the model invents (0.0-1.0)."
    )
    grain: float | None = Field(
        default=None, ge=0, le=0.1, description="Film grain amount (0.0-0.1)."
    )
    halo: float | None = Field(
        default=None, ge=0, le=1, description="Halo reduction level (0.0-1.0)."
    )
    noise: float | None = Field(
        default=None, ge=0, le=1, description="Noise reduction level (0.0-1.0)."
    )
    realism: float | None = Field(
        default=None, ge=0, le=1, description="Bias generated detail toward photorealism (0.0-1.0)."
    )
    recover_detail: float | None = Field(
        default=None, ge=0, le=1, description="Recover original detail level (0.0-1.0)."
    )
    sharp: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Output sharpness (0.0 softens, 0.5 neutral, 1.0 strong).",
    )
    softness: float | None = Field(
        default=None, ge=1, le=5, description="Softness level (1 sharpest to 5 softest)."
    )
    h264_output: bool | None = Field(
        default=None, description="Output H.264 instead of the default H.265."
    )
    output_format: Literal["mp4", "prores"] | None = Field(
        default=None,
        description=(
            "For SDR-to-HDR enhancement: output container. ``mp4`` is 10-bit H265 "
            "HDR10, ``prores`` is 10-bit ProRes."
        ),
    )
    target_fps: int | None = Field(
        default=None,
        ge=16,
        le=120,
        description=(
            "Target FPS for frame interpolation (16-120). Affects price: doubles it "
            "on upscaling endpoints at >=48, and scales linearly on interpolation."
        ),
    )
    slowdown_factor: Literal[1, 2, 4, 8] | None = Field(
        default=None,
        description=(
            "Slow-motion factor for frame interpolation: 2 makes the output twice "
            "as long at the target FPS, up to 8x. Multiplies the billed duration."
        ),
    )

    bitrate_mode: Literal["standard", "high"] | None = Field(
        default=None,
        description=(
            "Output encode bitrate. ``high`` is a higher-quality, larger-file "
            "encode; omitting the field is equivalent to ``standard``. Supported "
            "on public Seedance 2.0 (including Fast) and 2.5 models only — other "
            "video families reject it. Queue-only: it does not change price, and "
            "``/video/quote`` does not accept it."
        ),
    )
    hdr: bool | None = Field(
        default=None,
        description=(
            "Generate HDR output. The API defaults to false and returns 400 when "
            "the model does not support HDR (``constraints.supports_hdr``) or the "
            "resolution is not in ``constraints.hdr_resolutions``. Adds a per "
            "output second surcharge; price it with ``/video/quote``."
        ),
    )
    consents: VideoConsents | None = Field(
        default=None,
        description=(
            "Provider-specific consent attestations. Required only when submitted "
            "media contains faces (e.g. Seedance) — the API returns a 409 "
            "``needs_consent`` otherwise."
        ),
    )

    @field_validator("end_image_url", "audio_url", "video_url")
    @classmethod
    def _validate_optional_media_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return _validate_media_url(v)

    @field_validator(
        "reference_image_urls", "reference_audio_urls", "reference_video_urls", "scene_image_urls"
    )
    @classmethod
    def _validate_optional_url_list(cls, v: list[str] | None) -> list[str] | None:
        if v is not None:
            for url in v:
                _validate_media_url(url)
        return v

    @model_validator(mode="after")
    def _check_draft_fields(self) -> "VideoRequestBase":
        _reject_draft_and_upgrade(self.draft, self.draft_task_id)
        return self


class VideoTextToVideoRequest(VideoRequestBase):
    """
    Request for text-to-video generation.

    POST /api/v1/video/queue (with T2V model)

    Use this for models with model_spec.constraints.model_type == "text-to-video".
    For T2V models, aspect_ratio is typically required.

    Example:
        >>> request = VideoTextToVideoRequest(
        ...     model="wan-2.6-text-to-video",
        ...     prompt="A sunset over the ocean with gentle waves",
        ...     duration="5s",
        ...     aspect_ratio="16:9",
        ...     resolution="1080p"
        ... )
    """

    aspect_ratio: str | None = Field(
        default=None,
        description="Aspect ratio (e.g., '16:9', '9:16'). Check model constraints for valid values.",
    )


class VideoImageToVideoRequest(VideoRequestBase):
    """
    Request for image-to-video generation.

    POST /api/v1/video/queue (with I2V model)

    Use this for models with model_spec.constraints.model_type == "image-to-video".
    For I2V models, image_url is REQUIRED and aspect_ratio may be ignored
    (the input image's ratio is used).

    Example:
        >>> request = VideoImageToVideoRequest(
        ...     model="wan-2.6-image-to-video",
        ...     prompt="Make this photo come to life with subtle movement",
        ...     duration="5s",
        ...     image_url="https://example.com/photo.jpg",
        ...     resolution="1080p"
        ... )
    """

    image_url: str = Field(
        ...,
        description="Reference image (HTTP URL or data: URI). REQUIRED for I2V models.",
    )
    aspect_ratio: str | None = Field(
        default=None,
        description="Aspect ratio (usually ignored for I2V, uses input image ratio)",
    )

    @field_validator("image_url")
    @classmethod
    def validate_image_url(cls, v: str) -> str:
        """Validate image URL format."""
        if not (v.startswith("http://") or v.startswith("https://") or v.startswith("data:")):
            raise ValueError("image_url must start with 'http://', 'https://', or 'data:'")
        return v


# Union type for the queue endpoint (accepts either T2V or I2V request)
VideoQueueRequest = VideoTextToVideoRequest | VideoImageToVideoRequest


class VideoQuoteRequest(BaseModel):
    """
    Request for video generation price quote.

    POST /api/v1/video/quote

    Per the Venice API spec, ``/video/quote`` accepts a strict subset of the
    ``/video/queue`` body: only the fields that affect pricing. Prompt text,
    reference images, and element/scene URLs are not part of the quote. The
    image-to-video ``image_url`` is: with ``aspect_ratio="auto"`` the quote
    reads the image the same way queue billing does.
    """

    model_config = {"extra": "forbid"}

    model: str = Field(..., description="Video model ID (e.g., 'wan-2-7-text-to-video').")
    duration: str | None = Field(
        default=None,
        description=(
            "Duration of generated video (e.g., '5s', '10s'). Valid values vary by "
            "model. Generation models require it; upscale and other video-to-video "
            "models take the length from the source video and omit it."
        ),
    )
    aspect_ratio: str | None = Field(
        default=None,
        description="Aspect ratio (e.g., '16:9', '9:16'). Optional; valid values vary by model.",
    )
    resolution: str | None = Field(
        default=None,
        description="Output resolution (e.g., '720p', '1080p'). Optional; valid values vary by model.",
    )
    upscale_factor: Literal[1, 2, 4] | None = Field(
        default=None,
        description="For upscale models: 1 = quality enhancement, 2 = double, 4 = quadruple.",
    )
    audio: bool | None = Field(
        default=None,
        description="Generate audio if the model supports it.",
    )
    hdr: bool | None = Field(
        default=None,
        description=(
            "Quote HDR output, which adds a per output second surcharge (not "
            "applied to input seconds). The API returns 400 when the model or "
            "resolution does not support HDR."
        ),
    )
    video_url: str | None = Field(
        default=None,
        description=(
            "For video-to-video / upscale models, the source video "
            "(MP4/MOV/WebM). HTTP URL or data: URI."
        ),
    )
    enhancement_model: str | None = Field(
        default=None,
        description=(
            "Provider-side enhancement model; published per model under "
            "``constraints.topaz.models`` on ``GET /models``."
        ),
    )
    target_fps: int | None = Field(
        default=None,
        ge=16,
        le=120,
        description="Target FPS for frame interpolation (16-120). Affects the quote.",
    )
    slowdown_factor: Literal[1, 2, 4, 8] | None = Field(
        default=None,
        description="Slow-motion factor; multiplies the billed duration.",
    )
    reference_video_total_duration: float | None = Field(
        default=None,
        ge=0,
        description=(
            "For R2V models, the combined length in seconds of all reference "
            "videos to include in the quote; limits vary by model. When provided, "
            "the quote reflects the 'input with video' rate tier; when omitted, "
            "the no-reference baseline is returned. For two 5s clips, send 10 "
            "here and 5 in ``input_duration``."
        ),
    )
    input_duration: float | None = Field(
        default=None,
        ge=0,
        allow_inf_nan=False,
        description=(
            "For PixVerse V6 R2V, the length in seconds of the longest reference "
            "video; billing rounds it up to whole seconds. Without it the quote "
            "falls back to ``reference_video_total_duration``, which can overstate "
            "the price when there are two clips. For Seedance 2.5 Edit, the length "
            "of the clip being edited. Limits vary by model; the server rejects "
            "values outside them."
        ),
    )
    image_url: str | None = Field(
        default=None,
        description=(
            "For image-to-video models, the source image (http(s) URL or data URL). "
            "With ``aspect_ratio='auto'`` the quote reads it the same way queue "
            "billing does."
        ),
    )
    draft: bool | None = Field(default=None, description="Seedance 2.5 only: quote a 480p draft.")
    draft_task_id: str | None = Field(
        default=None,
        description=(
            "Seedance 2.5 only: quote the 1080p or 4k upgrade of your own draft. "
            "Requires an API key. Cannot be combined with ``draft``."
        ),
    )

    @field_validator("video_url", "image_url")
    @classmethod
    def _validate_video_url(cls, v: str | None) -> str | None:
        if v is None:
            return v
        return _validate_media_url(v)

    @model_validator(mode="after")
    def _check_draft_fields(self) -> "VideoQuoteRequest":
        _reject_draft_and_upgrade(self.draft, self.draft_task_id)
        return self


class VideoRetrieveRequest(BaseModel):
    """
    Request to retrieve video generation result.

    POST /api/v1/video/retrieve

    Poll this endpoint with the queue_id from the queue response
    until the video is ready (returns binary) or an error occurs.
    """

    model: str | None = Field(
        default=None, description="Optional: the API identifies the job by its queue ID alone"
    )
    queue_id: str = Field(..., description="Queue ID from queue response")
    delete_media_on_completion: bool = Field(
        default=False, description="Auto-delete media after successful retrieval"
    )


class VideoCompleteRequest(BaseModel):
    """
    Request to complete/cleanup video after download.

    POST /api/v1/video/complete

    Call this after successfully downloading the video to clean up
    server-side storage. Not needed if delete_media_on_completion
    was set to True in the retrieve request.
    """

    model: str | None = Field(
        default=None, description="Optional: the API identifies the job by its queue ID alone"
    )
    queue_id: str = Field(..., description="Queue ID to complete")


class VideoTranscriptionRequest(BaseModel):
    """Request for ``POST /api/v1/video/transcriptions``, a retired endpoint that answers every request with a 410."""

    url: str = Field(..., description="YouTube video URL to transcribe")
    response_format: Literal["json", "text"] = Field(
        default="json",
        description=("``json`` (default) or ``text``. It makes no difference to the 410."),
    )

    @field_validator("url")
    @classmethod
    def validate_url(cls, v: str) -> str:
        """Require an http(s) URL."""
        if not (v.startswith("http://") or v.startswith("https://")):
            raise ValueError("url must start with 'http://' or 'https://'")
        return v


__all__ = [
    "VideoElement",
    "VideoImageReference",
    "VideoVideoReference",
    "VideoRequestBase",
    "VideoTextToVideoRequest",
    "VideoImageToVideoRequest",
    "VideoQueueRequest",
    "VideoQuoteRequest",
    "VideoRetrieveRequest",
    "VideoCompleteRequest",
    "VideoTranscriptionRequest",
]
