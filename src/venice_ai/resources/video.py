"""
Venice AI Video API resources.

This module provides classes for interacting with the Venice AI Video API,
supporting video generation operations including text-to-video and image-to-video.

The video API allows for:
- Queuing video generation requests (text-to-video and image-to-video)
- Getting price quotes before generation
- Retrieving video generation results (polling for completion)
- Releasing a finished job's stored media
- High-level VideoJob abstraction for lifecycle management
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import aiohttp

from .._resource import APIResource
from ..exceptions import (
    APIResponseProcessingError,
    InvalidRequestError,
    UnprocessableEntityError,
    VideoGenerationError,
)
from ..helpers import normalize_duration_seconds
from ..middleware import RetryOptions
from ..middleware.third_party import keeping_url_credentials
from ..types.api.models import VideoModelSpec
from ..types.api.requests.video import (
    CameraKeyframe,
    VideoCompleteRequest,
    VideoConsents,
    VideoElement,
    VideoImageReference,
    VideoImageToVideoRequest,
    VideoKeyframe,
    VideoQuoteRequest,
    VideoRetrieveRequest,
    VideoTextToVideoRequest,
    VideoTranscriptionRequest,
    VideoVideoReference,
)
from ..types.api.video import (
    VideoCompletedStatus,
    VideoCompleteResponse,
    VideoFailedStatus,
    VideoProcessingStatus,
    VideoQueueResponse,
    VideoQuoteResponse,
    VideoRetrieveResponse,
    VideoTranscriptionResponse,
)
from ..utils.errors import (
    ResponseSummary,
    forget_parsed_text,
    parse_json,
    read_body,
    url_free_transport_error,
    validate_hiding_input,
)

if TYPE_CHECKING:
    from .._client import VeniceClient  # noqa: F401

logger = logging.getLogger(__name__)


def _is_unknown_request_id(exc: InvalidRequestError | UnprocessableEntityError) -> bool:
    """Whether a 400 or 422 says the queue id itself is unknown or already released.

    That rejection concerns the lookup, not the job: it must not be reported
    as a generation failure.
    """
    marker = "request id is invalid"
    return marker in str(exc).lower() or marker in str(exc.body).lower()


def _format_video_duration(duration_seconds: int | str) -> str:
    """Render the public ``duration_seconds`` value as the wire form ``"{n}s"``.

    Public API takes int (or a string the user already typed), but the
    Venice ``/video/queue`` endpoint expects ``"5s"`` / ``"10s"``. Translate
    once at the resource boundary so the request model still matches the
    wire schema exactly.

    A string that doesn't parse as a number of seconds (such as the
    source-matched ``"auto"`` / ``"-1"``) is passed through unchanged for the
    server to validate. Upscale models take no duration at all: leave
    ``duration_seconds`` out for them.
    """
    try:
        return f"{normalize_duration_seconds(duration_seconds)}s"
    except ValueError:
        if isinstance(duration_seconds, str):
            return duration_seconds
        raise


#: Duration values that ask the output to match the source clip rather than
#: naming a length. Generation models that accept them do not list them in
#: ``constraints.durations``, so the duration preflight lets them through. A
#: catalog entry of ``"Auto"`` marks a model that takes its length from the
#: source video and is sent no duration.
_SOURCE_MATCHED_DURATIONS = frozenset({"auto", "-1"})


def _video_duration_wire(duration_seconds: int | str | None) -> str | None:
    """The wire ``duration`` for a queue or quote body; ``None`` leaves it out."""
    if duration_seconds is None:
        return None
    return _format_video_duration(duration_seconds)


async def _preflight_require_video_duration(
    client: VeniceClient,
    model_id: str,
    duration_seconds: int | str | None,
) -> None:
    """Reject a missing ``duration_seconds`` for a model that needs one.

    Upscale and other video-to-video models take their length from the source
    clip: the catalog lists only ``"Auto"`` for them and the request carries
    no duration. Generation models list numeric tiers (``"5s"``, ``"10s"``)
    and the API rejects a request without one, so that case raises a
    ``ValueError`` before anything is sent.

    Best-effort: a catalog miss, a non-video spec or an empty ``durations``
    list falls through and leaves the decision to the server.
    """
    if duration_seconds is not None:
        return
    try:
        entry = await client.models.get(model_id)
    except Exception:  # noqa: BLE001  - network/catalog miss => let server validate
        return
    spec = entry.model_spec
    if not isinstance(spec, VideoModelSpec) or spec.constraints is None:
        return
    durations = spec.constraints.durations
    if not durations or any(d.strip().lower() in _SOURCE_MATCHED_DURATIONS for d in durations):
        return
    raise ValueError(f"duration_seconds is required for model {model_id!r}; allowed: {durations}")


async def _preflight_validate_video_duration(
    client: VeniceClient,
    model_id: str,
    duration_seconds: int | str | None,
) -> None:
    """Pre-flight check ``duration_seconds`` against the model's supported tier list.

    Best-effort: silent fall-through on catalog miss or non-video spec.
    Raises a ``ValueError`` only when the spec exposes an explicit
    ``constraints.durations`` enum and the requested value isn't in it.
    A missing value is checked by :func:`_preflight_require_video_duration`.

    The source-matched sentinels (``"auto"`` / ``"-1"``, used by Seedance R2V
    edit and extend to follow the source clip's length) are exempt — they are
    not enum members, so checking them against the enum would reject a request
    the API accepts.
    """
    if duration_seconds is None:
        return
    if isinstance(duration_seconds, str) and duration_seconds.strip().lower() in (
        _SOURCE_MATCHED_DURATIONS
    ):
        return  # source-matched: the server resolves the length from the source clip
    try:
        wire_form = _format_video_duration(duration_seconds)
    except ValueError:
        return  # field validator will raise the right error
    try:
        entry = await client.models.get(model_id)
    except Exception:  # noqa: BLE001  - network/catalog miss => let server validate
        return
    spec = entry.model_spec
    if not isinstance(spec, VideoModelSpec):
        return
    constraints = spec.constraints
    if constraints is None or not constraints.durations:
        return
    if wire_form not in constraints.durations:
        raise ValueError(
            f"duration_seconds={duration_seconds!r} is not supported by model "
            f"{model_id!r}; allowed: {constraints.durations}"
        )


#: The ``DELETE`` on a download link is sent once, without retries.
_NO_RETRIES = RetryOptions(max_attempts=0)


class VideoJob:
    """Manages the lifecycle of an async video generation request.

    Use as an async context manager to release the stored media once the job
    has finished and the block exits cleanly (an exception in the block, or
    an exit before the job finished, releases nothing; see
    :meth:`__aexit__`)::

        async with await client.video.run(model=model, prompt="...", duration_seconds=5) as job:
            status = await job.wait()
            await job.download("output.mp4", status)
    """

    def __init__(self, client: VeniceClient, queue_response: VideoQueueResponse):
        self.model: str = queue_response.model
        self.queue_id: str = queue_response.queue_id
        self._client = client
        self._status: VideoRetrieveResponse | None = None
        # For VPS-backed models the file URL is handed back at queue time and
        # /video/retrieve only returns JSON status (no url/data). Keep it so
        # download() can fall back to it and cancel() can delete the file.
        # The URL grants access on its own: it is never logged.
        self._download_url: str | None = getattr(queue_response, "download_url", None)
        # Set when /video/retrieve rejects the job outright (server-side
        # validation failure): the job is over even though no status was seen.
        self._rejected = False
        # Set once cancel() succeeds on a finished job, so exiting the context
        # does not release it a second time.
        self._released = False

    async def __aenter__(self) -> VideoJob:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        _exc_val: BaseException | None,
        _exc_tb: object,
    ) -> None:
        """Release the job's stored media on a clean exit, once it has finished.

        The media is released only when the block exits without an exception.
        If the block raised (a failed download, a disk error, a cancelled
        task), nothing is released and a WARNING names the ``queue_id``: the
        job was already billed, and the video stays retrievable until it
        expires. Resume with this job's :meth:`wait` (or
        ``client.video.retrieve(model=..., queue_id=...)``), save the video,
        then call :meth:`cancel`. Call :meth:`cancel` inside the block to
        discard the video on purpose; a finished job already released that way
        is left alone on exit, whichever way the block exits. A job that
        failed or was rejected has no video to keep, so it is released
        whichever way the block exits.

        A clean exit before the job reached a terminal status releases
        nothing and sends no request: releasing a job that is still generating
        deletes nothing, and Venice stores the video when it finishes anyway.
        That case is logged at WARNING with the ``queue_id``; call
        :meth:`wait` again (a :class:`TimeoutError` from it leaves the job
        resumable), save the video, then call :meth:`cancel`. Cleanup failures
        are logged, never raised.
        """
        if self._released:
            return
        failed = self._rejected or isinstance(self._status, VideoFailedStatus)
        if exc_type is not None and not failed:
            if self._download_url:
                logger.warning(
                    "VideoJob queue_id=%s (model %s) left its context with %s, so its stored "
                    "media was not released (last status: %s). The job is billed; to keep the "
                    "video, call wait() on this job and save it, then cancel() to delete the "
                    "file behind its download_url.",
                    self.queue_id,
                    self.model,
                    exc_type.__name__,
                    self._status.status if self._status is not None else "never polled",
                )
            else:
                logger.warning(
                    "VideoJob queue_id=%s (model %s) left its context with %s, so its stored "
                    "media was not released (last status: %s). The job is billed; to keep the "
                    "video, call client.video.retrieve(model=%r, queue_id=%r) and save it, "
                    "then client.video.cancel(model=%r, queue_id=%r).",
                    self.queue_id,
                    self.model,
                    exc_type.__name__,
                    self._status.status if self._status is not None else "never polled",
                    self.model,
                    self.queue_id,
                    self.model,
                    self.queue_id,
                )
            return
        if not self._is_terminal:
            logger.warning(
                "VideoJob queue_id=%s (model %s) left its context before reaching a terminal "
                "status (last status: %s). The job is already billed and keeps running; "
                "Venice stores the video when it finishes. Call wait() again, then cancel(), "
                "to collect and delete it.",
                self.queue_id,
                self.model,
                self._status.status if self._status is not None else "never polled",
            )
            return
        try:
            await self.cancel()
        except Exception as e:
            # A 400 "Request ID is invalid" means the queue entry is already
            # gone: the server released it when the job reached a terminal
            # state, or it was never completable. That is benign on a normal
            # exit (queue, poll to completion, exit), so it is logged at DEBUG.
            # Every other failure (a rejected link DELETE, 5xx, network) leaves
            # the media stored and stays at WARNING.
            benign = isinstance(e, InvalidRequestError) and _is_unknown_request_id(e)
            level = logging.DEBUG if benign else logging.WARNING
            logger.log(level, "VideoJob cleanup failed for queue_id=%s: %s", self.queue_id, e)

    @property
    def download_url(self) -> str | None:
        """The queue-time link to the video, for models that return one.

        These models hand the link out once, in the queue response, and
        ``/video/retrieve`` does not repeat it. Save it with ``model`` and
        ``queue_id`` if the job may outlive this process. The link grants access
        on its own, without credentials, so treat it like a password: this SDK
        never logs it, and it is not part of this object's ``repr``.
        """
        return self._download_url

    @property
    def status(self) -> VideoRetrieveResponse | None:
        """Last known status from polling."""
        return self._status

    @property
    def is_complete(self) -> bool:
        return isinstance(self._status, VideoCompletedStatus)

    @property
    def _is_terminal(self) -> bool:
        """Whether the job finished (completed, failed, or rejected by the server)."""
        return self._rejected or isinstance(self._status, (VideoCompletedStatus, VideoFailedStatus))

    @property
    def is_failed(self) -> bool:
        return isinstance(self._status, VideoFailedStatus)

    @property
    def progress(self) -> float | None:
        """Progress as a fraction 0.0–1.0, or ``None`` if not processing."""
        if isinstance(self._status, VideoProcessingStatus):
            return self._status.progress_percent / 100.0
        return None

    async def poll(self) -> VideoRetrieveResponse:
        """Single poll — check current status."""
        self._status = await self._client.video.retrieve(model=self.model, queue_id=self.queue_id)
        return self._status

    async def wait(
        self,
        *,
        poll_interval: float = 5.0,
        max_polls: int = 120,
        on_progress: Callable[[VideoProcessingStatus], None] | None = None,
    ) -> VideoCompletedStatus:
        """Poll until complete or failed. Returns completed status or raises.

        :param poll_interval: Seconds between polls.
        :param max_polls: Maximum number of polls before raising ``TimeoutError``.
        :param on_progress: Optional callback invoked on each processing status update.
        :raises VideoGenerationError: If the server reports generation failure,
            including a queued job that ``/video/retrieve`` rejects outright:
            a 400 for a job that failed server-side validation, or a 422 for
            one the provider refused (for example on content policy, with the
            credits refunded). The original
            :class:`~venice_ai.exceptions.InvalidRequestError` or
            :class:`~venice_ai.exceptions.UnprocessableEntityError` is chained
            as ``__cause__``, and the job counts as finished. A 400 saying the
            request ID is invalid (an unknown or already released
            ``queue_id``) is not a generation failure and propagates as
            :class:`~venice_ai.exceptions.InvalidRequestError`. Other client
            errors (401, 403, 404, 429) describe the credentials, the lookup
            or the request rate rather than the job, and propagate unchanged.
        :raises TimeoutError: If ``max_polls`` is exhausted.
        """
        for _ in range(max_polls):
            try:
                status = await self.poll()
            except (InvalidRequestError, UnprocessableEntityError) as e:
                if _is_unknown_request_id(e):
                    raise
                self._rejected = True
                raise VideoGenerationError(
                    f"Video generation failed: {e}",
                    error_code=e.code,
                    request=e.request,
                    response=e.response,
                ) from e
            if isinstance(status, VideoCompletedStatus):
                return status
            if isinstance(status, VideoFailedStatus):
                raise VideoGenerationError(
                    f"Video generation failed: {status.error}",
                    error_code=status.error_code,
                )
            if on_progress and isinstance(status, VideoProcessingStatus):
                on_progress(status)
            await asyncio.sleep(poll_interval)
        raise TimeoutError(f"Video generation did not complete within {max_polls} polls")

    async def download(self, path: str | Path, status: VideoCompletedStatus) -> Path:
        """Download a completed video to *path*. Does NOT call ``cancel()`` — use the context manager.

        File I/O is offloaded to a worker thread so the event loop never blocks.
        URL downloads reuse the SDK client's managed HTTP session, so proxy,
        SSL, timeout, and retry configuration are honored.

        :param path: Destination file path.
        :param status: A completed status (from :meth:`wait` or :meth:`poll`).
        :return: The resolved :class:`Path` of the saved file.
        :raises VideoGenerationError: If the status carries no inline data and
            no ``url``, and the job has no queue-time ``download_url``, or if what
            the URL served does not open like an MP4, MOV, WebM or Matroska file,
            such as a gateway's HTML page or an empty body. Nothing is written in
            either case and the error holds none of the body. Raised through an
            ``async with`` block, it leaves the stored video in place.
        :raises APITimeoutError: If the URL fetch times out.
        :raises APIConnectionError: If the connection fails during the URL fetch.
        :raises aiohttp.ClientResponseError: If the URL answers with an error status.
        """
        link = status.url or self._download_url
        if not (status.data or link):
            raise VideoGenerationError(
                f"Video job {self.queue_id} completed without a downloadable video: "
                "the status has no inline data or url and the queue response had "
                "no download_url"
            )
        path = Path(path)
        await asyncio.to_thread(path.parent.mkdir, parents=True, exist_ok=True)
        if status.data:
            await asyncio.to_thread(path.write_bytes, status.data)
        elif link:
            # VPS-backed models: the status carries neither inline bytes nor a
            # url; the downloadable file lives at the queue-time download_url.
            data = await self._client.fetch_external(link)
            if not _is_video_container(data):
                raise VideoGenerationError(
                    f"Video job {self.queue_id}: the download link answered with {len(data)} "
                    "bytes that are not a video. Nothing was written, and the stored video "
                    "is untouched."
                )
            await asyncio.to_thread(path.write_bytes, data)
        return path

    async def cancel(self) -> VideoCompleteResponse:
        """Delete this finished job's stored video (best effort).

        Call it once the video has been saved; the ``async with`` block does
        this for you on a clean exit after the job finished. It does not stop
        a generation that is still running: such a job continues on the
        server, is billed, and its video is stored when it finishes, so a call
        made before then deletes nothing.

        For a model whose queue response carried a ``download_url``, the file
        lives behind that link and ``/video/complete`` does not know the job:
        it answers 400 "Request ID is invalid". This method first sends
        ``DELETE`` to the ``download_url`` (without the client's credentials:
        the link authorizes itself), then calls ``/video/complete``. When the
        ``DELETE`` answered a 2xx, or answered 404 for a job that has finished
        (the file is already gone), a "Request ID is invalid" or
        ``success: false`` from that call becomes a synthesized
        ``VideoCompleteResponse(success=True)``. A 404 for a job not known to
        have finished deleted nothing, since the file may not exist yet, so
        the server's answer stands, whether ``success: false`` or the error.
        Without a ``download_url`` this is a single ``/video/complete`` call
        and its answer is returned as is.

        Named ``cancel`` (rather than the wire-format ``complete``) to
        distinguish it from the :attr:`is_complete` state check; terminal
        states are polled via :meth:`wait` / :attr:`status`. Once this
        succeeds on a finished job, leaving the ``async with`` block does not
        release it again.

        :return: The ``/video/complete`` response, or the synthesized success
            described above.
        :raises APIError: If the ``DELETE`` on the ``download_url`` answers
            another error status (mapped by status code, e.g.
            :class:`~venice_ai.exceptions.PermissionDeniedError` for a 403),
            or ``/video/complete`` raises an error, except the "Request ID is
            invalid" that is synthesized away as described above.
            ``/video/complete`` is not called when the ``DELETE`` fails. The
            error's ``response`` for a failed ``DELETE`` is a
            :class:`~venice_ai.utils.errors.ResponseSummary` showing only the
            scheme and host of the link, with ``Retry-After`` as its only header.
        :raises APITimeoutError: If the ``DELETE`` times out.
        :raises APIConnectionError: If the connection fails during the ``DELETE``.
        """
        file_gone = False
        if self._download_url:
            file_gone = await self._delete_download_url(self._download_url) or self._is_terminal
        try:
            result = await self._client.video.cancel(model=self.model, queue_id=self.queue_id)
        except InvalidRequestError as e:
            if not (file_gone and _is_unknown_request_id(e)):
                raise
            logger.debug(
                "VideoJob queue_id=%s: /video/complete does not know a download_url job "
                "(%s); its file is gone from the link",
                self.queue_id,
                e,
            )
            result = VideoCompleteResponse(success=True)
        if file_gone and not result.success:
            logger.debug(
                "VideoJob queue_id=%s: /video/complete answered success=false for a "
                "download_url job; its file is gone from the link",
                self.queue_id,
            )
            result = VideoCompleteResponse(success=True)
        # Only a job that has finished has stored media to release; a release
        # sent while it is still generating deletes nothing, and the media it
        # stores later still needs releasing on exit.
        if result.success and self._is_terminal:
            self._released = True
        return result

    async def _delete_download_url(self, url: str) -> bool:
        """Send ``DELETE`` to the queue-time ``download_url``.

        The request goes through the client's session, so proxy, SSL and timeout
        settings apply. The storage host receives ``Accept`` and ``User-Agent``, and
        no credentials, ``headers=`` or default headers of a caller-supplied
        ``http_client``. It is sent once, without retries. Error messages never
        include the URL, which grants access to the file on its own.

        :return: ``True`` for a 2xx, which deleted the file. ``False`` for a 404,
            which deleted nothing: the file is already gone, or does not exist yet.
        :raises APIError: For any other status, mapped by status code.
        """
        session = await self._client._get_session()
        # Raised after the except block, which keeps aiohttp's error, and the URL
        # it quotes, out of __context__.
        failure: Exception
        async with self._client.with_retries(_NO_RETRIES):
            try:
                with keeping_url_credentials(url):
                    resp = await session.delete(
                        url,
                        timeout=self._client._timeout,
                        **self._client._session_request_options(),
                    )
            except (TimeoutError, aiohttp.ClientError) as e:
                failure = url_free_transport_error(e)
            else:
                return await self._read_delete_result(resp)
        raise failure

    @staticmethod
    async def _read_delete_result(resp: aiohttp.ClientResponse) -> bool:
        """Interpret and release the response to a ``DELETE`` on a download link."""
        try:
            if 200 <= resp.status < 300:
                return True
            if resp.status == 404:
                return False
            from ..exceptions import _make_status_error

            # The body is left off, since a storage host's error text can echo the
            # link, and the response is reduced to what does not hold the link.
            raise _make_status_error(
                f"Deleting the video's download_url failed with status {resp.status}",
                body=None,
                response=ResponseSummary.url_free(resp),
            )
        finally:
            resp.release()


#: Boxes an MP4 or MOV file can open with, including fragmented files.
_MP4_LEADING_BOXES = frozenset(
    {b"ftyp", b"styp", b"moov", b"mdat", b"free", b"skip", b"wide", b"moof"}
)
#: Content types a storage host may give a video, which the bytes must then confirm.
_GENERIC_VIDEO_TYPES = frozenset(
    {"", "application/octet-stream", "binary/octet-stream", "application/mp4"}
)


def _is_video_container(data: bytes) -> bool:
    """Whether *data* opens with an MP4/MOV box or the EBML header of WebM/Matroska."""
    return data[4:8] in _MP4_LEADING_BOXES or data[:4] == b"\x1a\x45\xdf\xa3"


async def _read_inline_video(raw_response: Any, content_type: str) -> bytes:
    """Read a non-JSON ``/video/retrieve`` body as the finished video.

    A ``video/*`` Content-Type with a non-empty body is taken as given. A generic
    binary type, or none, is accepted when the bytes are a known video container.
    Anything else (a proxy's HTML page, a status body served as text, an
    empty body) is not a video, and the error shows and keeps none of the body.

    Args:
        raw_response: The unread aiohttp response; it is read and closed.
        content_type: The response's Content-Type header.

    Raises:
        APIResponseProcessingError: If the body is not a video.
    """
    media_type = content_type.split(";", 1)[0].strip().lower()
    try:
        body = await read_body(raw_response)
    finally:
        raw_response.close()
    if media_type.startswith("video/"):
        is_video = bool(body)
    else:
        is_video = media_type in _GENERIC_VIDEO_TYPES and _is_video_container(body)
    if not is_video:
        raise APIResponseProcessingError(
            f"video.retrieve returned a 2xx response with Content-Type {content_type!r} "
            f"({len(body)} bytes), which is neither a JSON status nor a video",
            response=ResponseSummary.without_body(raw_response),
        )
    return body


class Video(APIResource["VeniceClient"]):
    """
    Asynchronous interface for Venice AI's Video generation API.

    The Video class provides access to Venice's video generation endpoints
    including text-to-video, image-to-video, quoting, retrieval, and completion.

    **Core Capabilities:**
        - **Text-to-Video**: Generate video from text prompts
        - **Image-to-Video**: Animate a reference image into video
        - **Price Quoting**: Get cost estimates before generation
        - **Result Retrieval**: Poll for video generation status and download URL
        - **Cleanup**: Delete a finished job's stored video

    **Usage Patterns:**
        The Video class is accessed through the Venice AI client's
        :attr:`~venice_ai._client.VeniceClient.video` property rather than
        instantiated directly.

    **Typical Workflow:**
        1. Call :meth:`quote` to get a price estimate
        2. Call :meth:`submit` to start generation (returns a ``queue_id``)
        3. Poll :meth:`retrieve` with the ``queue_id`` until status is COMPLETED
        4. Download the video from the returned URL
        5. Call :meth:`cancel` to clean up server-side storage (for a job whose
           queue response carried a ``download_url``, use :meth:`VideoJob.cancel`
           instead; see :meth:`cancel`)

    Args:
        client: The Venice AI client instance providing authentication
            and connection management.

    Example:
        Basic text-to-video generation workflow::

            async with VeniceClient() as client:
                # Every call in the lifecycle must name the *same* model —
                # quote, submit, retrieve and cancel are all model-scoped.
                # Resolve it once from the live catalog rather than hardcoding.
                model = await client.models.resolve_video()

                # Get a price quote (pricing is driven by model + duration +
                # resolution; /video/quote does not accept a prompt).
                quote = await client.video.quote(
                    model=model,
                    duration_seconds=5,
                )
                print(f"Estimated cost: ${quote.quote}")

                # Queue the generation
                result = await client.video.submit(
                    model=model,
                    prompt="A sunset over the ocean with gentle waves",
                    duration_seconds=5,
                    aspect_ratio="16:9",
                )
                print(f"Queue ID: {result.queue_id}")

                # Poll for completion
                status = await client.video.retrieve(
                    model=model,
                    queue_id=result.queue_id,
                )

                # Clean up after download
                await client.video.cancel(
                    model=model,
                    queue_id=result.queue_id,
                )
    """

    async def submit(
        self,
        *,
        model: str,
        prompt: str | None = None,
        duration_seconds: int | str | None = None,
        negative_prompt: str | None = None,
        resolution: str | None = None,
        audio: bool | None = None,
        aspect_ratio: str | None = None,
        image_url: str | None = None,
        upscale_factor: Literal[1, 2, 4] | None = None,
        end_image_url: str | None = None,
        image_strength: float | None = None,
        audio_url: str | None = None,
        video_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        reference_video_urls: list[str] | None = None,
        image_references: list[VideoImageReference | dict] | None = None,
        video_references: list[VideoVideoReference | dict] | None = None,
        elements: list[VideoElement | dict] | None = None,
        scene_image_urls: list[str] | None = None,
        omni_reference_task_type: Literal["auto", "reference", "edit", "extend"] | None = None,
        reference_document_urls: list[str] | None = None,
        keyframes: list[VideoKeyframe | dict] | None = None,
        camera_trajectory: list[CameraKeyframe | dict] | None = None,
        enhancement_model: str | None = None,
        compression: float | None = None,
        creativity: float | None = None,
        grain: float | None = None,
        halo: float | None = None,
        noise: float | None = None,
        realism: float | None = None,
        recover_detail: float | None = None,
        sharp: float | None = None,
        softness: float | None = None,
        h264_output: bool | None = None,
        output_format: Literal["mp4", "prores"] | None = None,
        target_fps: int | None = None,
        slowdown_factor: Literal[1, 2, 4, 8] | None = None,
        bitrate_mode: Literal["standard", "high"] | None = None,
        hdr: bool | None = None,
        consents: VideoConsents | dict | None = None,
        draft: bool | None = None,
        draft_task_id: str | None = None,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> VideoQueueResponse:
        """
        Queue a new video generation request.

        Automatically selects the appropriate request type based on whether
        ``image_url`` is provided:
        - With ``image_url``: Uses image-to-video (I2V) request
        - Without ``image_url``: Uses text-to-video (T2V) request

        Call :meth:`quote` first to get a price estimate, then poll
        :meth:`retrieve` with the returned ``queue_id`` to get the result.

        :param model: Video model ID (e.g., ``"wan-2.6-text-to-video"``).
        :type model: str
        :param prompt: Text prompt for video generation (max length varies by
            model; default 2500 chars, up to 20000 for some models). Required
            by generation models; upscale and enhancement models that work
            from ``video_url`` take none, and it is then left out of the
            request.
        :type prompt: Optional[str]
        :param duration_seconds: Duration of generated video as an integer
            number of seconds (e.g. ``5``, ``10``). Liberal string parsing
            also accepts ``"5"`` / ``"5s"`` / ``"5 seconds"``. The wire
            format ``"5s"`` is generated internally. Valid values vary by
            model. On Seedance 2.5 reference-to-video **edit**, ``"auto"``
            (or ``"-1"``) matches the source clip's length instead; that
            requires ``reference_video_urls``, and on :meth:`quote` it
            requires ``reference_video_total_duration``, which is what the
            job bills (rounded up). Leave it out for upscale and other
            video-to-video models whose catalog ``durations`` is ``["Auto"]``:
            they take the length from ``video_url`` and the request then
            carries no duration. Generation models require it; when the
            model catalog lists numeric tiers and it is missing, a
            ``ValueError`` is raised before the request is sent.
        :type duration_seconds: int | str | None
        :param negative_prompt: Negative prompt to avoid unwanted content.
        :type negative_prompt: Optional[str]
        :param resolution: Output resolution (e.g., ``"720p"``, ``"1080p"``).
            Valid values vary by model.
        :type resolution: Optional[str]
        :param audio: Generate audio if model supports it.
        :type audio: Optional[bool]
        :param aspect_ratio: Aspect ratio (e.g., ``"16:9"``, ``"9:16"``).
            Typically required for T2V, ignored for I2V. On Seedance
            reference-to-video, ``"adaptive"`` (or ``"auto"``) matches the
            source clip's ratio; that requires ``reference_video_urls``.
        :type aspect_ratio: Optional[str]
        :param image_url: Reference image URL for image-to-video generation.
            Must start with ``http://``, ``https://``, or ``data:``.
            When provided, switches to I2V request type.
        :type image_url: Optional[str]
        :param upscale_factor: Upscale models only. ``1`` = quality enhancement,
            ``2`` = double resolution (default for topaz-video-upscale),
            ``4`` = quadruple.
        :type upscale_factor: Optional[Literal[1, 2, 4]]
        :param end_image_url: End-frame image for models that support transitions.
        :type end_image_url: Optional[str]
        :param image_strength: How strongly ``image_url`` guides an
            image-to-video generation, from ``0`` to ``1``. Supported on models
            that declare image strength; omit to use the provider default
            (``1``). Does not affect price, and :meth:`quote` does not accept it.
        :type image_strength: Optional[float]
        :param audio_url: Background audio input (WAV/MP3, max 30s/15MB) for
            models that support it.
        :type audio_url: Optional[str]
        :param video_url: Source video for video-to-video / upscale models
            (MP4/MOV/WebM).
        :type video_url: Optional[str]
        :param reference_image_urls: Up to 30 reference images for character or
            style consistency.
        :type reference_image_urls: Optional[list[str]]
        :param reference_audio_urls: Up to 10 reference audio donors for R2V
            models (e.g. Seedance 2.0 R2V).
        :type reference_audio_urls: Optional[list[str]]
        :param reference_video_urls: Up to 10 reference video donors for R2V
            models (e.g. Seedance 2.0 R2V) used to inherit subject motion,
            camera movement, and overall style.
        :type reference_video_urls: Optional[list[str]]
        :param elements: Up to 4 structured character/object elements for
            advanced element-aware models (Kling O3 R2V). Each element is
            described either by images (``frontal_image_url`` and/or up to 3
            ``reference_image_urls``) or by a single reference ``video_url``,
            never both. Reference in the prompt as ``@Element1``,
            ``@Element2``, etc.
        :type elements: Optional[list[VideoElement | dict]]
        :param consents: Provider consent attestations, e.g.
            ``VideoConsents(seedance=SeedanceConsents(...))``. Seedance needs
            them only when the submitted media contains faces; without them it
            returns a 409 ``needs_consent`` with the policy text.
        :type consents: Optional[VideoConsents | dict]
        :param scene_image_urls: Up to 4 scene reference images for
            element-aware models. Reference as ``@Image1``, ``@Image2``, etc.
        :type scene_image_urls: Optional[list[str]]
        :param bitrate_mode: Output encode bitrate on public Seedance 2.0 and
            2.5 models: ``"high"`` for a higher-quality, larger-file encode.
            Omitting it is equivalent to ``"standard"``. Does not affect price,
            and :meth:`quote` does not accept it.
        :type bitrate_mode: Optional[str]
        :param hdr: Generate HDR output, on models whose
            ``constraints.supports_hdr`` is true and at a resolution in
            ``constraints.hdr_resolutions``; the API returns 400 otherwise.
            Adds a per output second surcharge, which :meth:`quote` prices.
        :type hdr: Optional[bool]
        :param image_references: Up to 30 reference images as
            :class:`~venice_ai.types.VideoImageReference` objects (or dicts),
            for when a reference needs a role (``"subject"`` or
            ``"background"``), a prompt name or its own voice. Plain URLs go in
            ``reference_image_urls``.
        :type image_references: Optional[list[VideoImageReference | dict]]
        :param video_references: Up to 5 reference clips as
            :class:`~venice_ai.types.VideoVideoReference` objects (or dicts),
            each with an optional voice, on models whose
            ``constraints.per_reference_audio`` is true (e.g. Wan 2.7 R2V).
        :type video_references: Optional[list[VideoVideoReference | dict]]
        :param draft: Seedance 2.5 models with ``supportsDraftMode`` only:
            generate a fast 480p draft. The response carries
            ``draft_task_id``; pass it to :meth:`upgrade_draft` within 14 days
            for the 1080p or 4k version.
        :type draft: Optional[bool]
        :param draft_task_id: Seedance 2.5 only: the ``queue_id`` of your own
            draft to upgrade. Prefer :meth:`upgrade_draft`. The API still
            requires the draft's ``prompt``, ``duration_seconds`` and (for
            text-to-video) ``aspect_ratio`` on an upgrade. Cannot be combined
            with ``draft``.
        :type draft_task_id: Optional[str]
        :param timeout: Timeout for the queue request, overriding the client's:
            seconds, or an ``aiohttp.ClientTimeout``. The job may still have
            been queued and billed when it fires, with no ``queue_id`` to
            retrieve it.
        :type timeout: Optional[Union[float, aiohttp.ClientTimeout]]

        :return: Queue response containing ``model`` and ``queue_id``.
        :rtype: VideoQueueResponse

        :raises venice_ai.exceptions.APIError: If the API request fails.
        :raises pydantic.ValidationError: If request parameters are invalid.
        :raises ValueError: If ``duration_seconds`` is missing for a model
            that requires one, or is not among the model's supported values.

        Example:
            Text-to-video::

                result = await client.video.submit(
                    model="wan-2.6-text-to-video",
                    prompt="A cat playing piano",
                    duration_seconds=5,
                    aspect_ratio="16:9",
                    resolution="1080p",
                )

            Image-to-video::

                result = await client.video.submit(
                    model="wan-2.6-image-to-video",
                    prompt="Make this photo come to life",
                    duration_seconds=5,
                    image_url="https://example.com/photo.jpg",
                )

            Upscale (the length comes from the source clip)::

                result = await client.video.submit(
                    model="topaz-video-upscale",
                    video_url="https://example.com/clip.mp4",
                    upscale_factor=2,
                )
        """
        await _preflight_require_video_duration(self._client, model, duration_seconds)
        await _preflight_validate_video_duration(self._client, model, duration_seconds)
        # Build request params, only including non-None values
        request_params: dict = {
            "model": model,
            "duration": _video_duration_wire(duration_seconds),
        }
        for key, val in {
            "prompt": prompt,
            "negative_prompt": negative_prompt,
            "resolution": resolution,
            "audio": audio,
            "aspect_ratio": aspect_ratio,
            "upscale_factor": upscale_factor,
            "end_image_url": end_image_url,
            "image_strength": image_strength,
            "audio_url": audio_url,
            "video_url": video_url,
            "reference_image_urls": reference_image_urls,
            "reference_audio_urls": reference_audio_urls,
            "reference_video_urls": reference_video_urls,
            "image_references": image_references,
            "video_references": video_references,
            "elements": elements,
            "scene_image_urls": scene_image_urls,
            "omni_reference_task_type": omni_reference_task_type,
            "reference_document_urls": reference_document_urls,
            "keyframes": keyframes,
            "camera_trajectory": camera_trajectory,
            "enhancement_model": enhancement_model,
            "compression": compression,
            "creativity": creativity,
            "grain": grain,
            "halo": halo,
            "noise": noise,
            "realism": realism,
            "recover_detail": recover_detail,
            "sharp": sharp,
            "softness": softness,
            "h264_output": h264_output,
            "output_format": output_format,
            "target_fps": target_fps,
            "slowdown_factor": slowdown_factor,
            "bitrate_mode": bitrate_mode,
            "hdr": hdr,
            "consents": consents,
            "draft": draft,
            "draft_task_id": draft_task_id,
        }.items():
            if val is not None:
                request_params[key] = val

        # Select request type based on whether image_url is provided
        request: VideoTextToVideoRequest | VideoImageToVideoRequest
        if image_url is not None:
            request_params["image_url"] = image_url
            request = VideoImageToVideoRequest.model_validate(request_params)
        else:
            request = VideoTextToVideoRequest.model_validate(request_params)

        body = request.model_dump(exclude_none=True)

        return await self._client.post(
            "video/queue",
            json_data=body,
            cast_to=VideoQueueResponse,
            timeout=timeout,
        )

    async def quote(
        self,
        *,
        model: str,
        duration_seconds: int | str | None = None,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        upscale_factor: Literal[1, 2, 4] | None = None,
        audio: bool | None = None,
        hdr: bool | None = None,
        video_url: str | None = None,
        reference_video_total_duration: float | None = None,
        input_duration: float | None = None,
        enhancement_model: str | None = None,
        target_fps: int | None = None,
        slowdown_factor: Literal[1, 2, 4, 8] | None = None,
        image_url: str | None = None,
        draft: bool | None = None,
        draft_task_id: str | None = None,
    ) -> VideoQuoteResponse:
        """
        Get a price estimate for a video generation request.

        Returns the estimated cost in USD. The ``/video/quote`` endpoint
        prices based on model + duration + resolution + upscale; prompt
        text and reference images do not affect the quote and are not
        sent (see the Venice API spec). The image-to-video ``image_url``
        does when ``aspect_ratio`` is ``"auto"``: pass it so the quote
        matches what the job bills.

        :param model: Video model ID (e.g., ``"wan-2-7-text-to-video"``).
        :param duration_seconds: Duration as an integer number of seconds
            (e.g. ``5``, ``10``). Liberal string parsing also accepts
            ``"5"`` / ``"5s"`` / ``"5 seconds"``. The wire form ``"5s"``
            is generated internally. Leave it out for upscale and other
            video-to-video models, which price from the length of
            ``video_url``; generation models require it (see :meth:`submit`).
        :param aspect_ratio: Aspect ratio (e.g., ``"16:9"``, ``"9:16"``).
        :param resolution: Output resolution (e.g., ``"720p"``, ``"1080p"``).
        :param upscale_factor: For upscale models: ``1`` = quality enhancement,
            ``2`` = double resolution, ``4`` = quadruple.
        :param audio: Generate audio if the model supports it.
        :param hdr: Quote HDR output, which adds a per output second
            surcharge (input seconds are not surcharged). The API returns 400
            when the model or resolution does not support HDR.
        :param video_url: Source video for video-to-video / upscale quotes
            (MP4/MOV/WebM — HTTP URL or ``data:`` URI).
        :param reference_video_total_duration: For R2V models, the combined
            length in seconds of all reference videos to include in the quote;
            limits vary by model. When provided, the quote reflects the
            'input with video' rate tier; when omitted, the no-reference
            baseline is returned. For two 5s clips, send 10 here and 5 in
            ``input_duration``.
        :param input_duration: For PixVerse V6 R2V, the length in seconds of
            the longest reference video; billing rounds it up to whole
            seconds. Without it the quote falls back to
            ``reference_video_total_duration``, which can overstate the price
            when there are two clips. For Seedance 2.5 Edit, the length of the
            clip being edited. Limits vary by model.
        :param image_url: For image-to-video models, the source image (http(s)
            URL or ``data:`` URI). With ``aspect_ratio="auto"`` the quote reads
            it the same way queue billing does.
        :param draft: Seedance 2.5 only: quote a 480p draft.
        :param draft_task_id: Seedance 2.5 only: quote the 1080p or 4k
            upgrade of your own draft (needs an API key). The API still requires
            ``duration_seconds``; pass the draft's. Cannot be combined with
            ``draft``.

        :return: Quote response containing estimated cost.
        :rtype: VideoQuoteResponse

        :raises venice_ai.exceptions.APIError: If the API request fails.
        :raises pydantic.ValidationError: If request parameters are invalid.
        :raises ValueError: If ``duration_seconds`` is missing for a model
            that requires one, or is not among the model's supported values.

        Example::

            quote = await client.video.quote(
                model="wan-2-7-text-to-video",
                duration_seconds=5,
                aspect_ratio="16:9",
                resolution="720p",
            )
            print(f"Estimated cost: ${quote.quote}")
        """
        await _preflight_require_video_duration(self._client, model, duration_seconds)
        await _preflight_validate_video_duration(self._client, model, duration_seconds)
        request = VideoQuoteRequest(
            model=model,
            duration=_video_duration_wire(duration_seconds),
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            upscale_factor=upscale_factor,
            audio=audio,
            hdr=hdr,
            video_url=video_url,
            reference_video_total_duration=reference_video_total_duration,
            input_duration=input_duration,
            enhancement_model=enhancement_model,
            target_fps=target_fps,
            slowdown_factor=slowdown_factor,
            image_url=image_url,
            draft=draft,
            draft_task_id=draft_task_id,
        )
        body = request.model_dump(exclude_none=True)

        return await self._client.post(
            "video/quote",
            json_data=body,
            cast_to=VideoQuoteResponse,
        )

    async def upgrade_draft(
        self,
        *,
        model: str,
        draft_task_id: str,
        prompt: str,
        duration_seconds: int | str,
        aspect_ratio: str | None = None,
        resolution: str | None = None,
        hdr: bool | None = None,
        consents: VideoConsents | dict | None = None,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> VideoQueueResponse:
        """Queue the HD version of a Seedance 2.5 draft.

        A draft comes from :meth:`submit` (or :meth:`run`) with ``draft=True``;
        its queue response carries ``draft_task_id`` and ``draft_expires_at``,
        and drafts can be upgraded for 14 days. The upgrade is a new, billed
        job: price it first with ``quote(model=..., draft_task_id=...,
        duration_seconds=...)``.

        The API documents that the upgrade follows the draft, but its request
        validation still requires the fields a new generation needs, so pass
        the values the draft was made with: ``prompt`` and
        ``duration_seconds``, plus ``aspect_ratio`` for a text-to-video model.
        Media inputs are not resent: an image-to-video upgrade needs no
        ``image_url``, since the result follows the draft.

        :param model: The model the draft was made with.
        :param draft_task_id: The draft's ``draft_task_id`` (its ``queue_id``).
        :param prompt: The draft's prompt.
        :param duration_seconds: The draft's duration.
        :param aspect_ratio: The draft's aspect ratio. Required by
            text-to-video models.
        :param resolution: Target resolution, ``"1080p"`` or ``"4k"``. Omit for
            the server default.
        :param hdr: Upgrade to HDR output, as for :meth:`submit`. The API
            returns 400 when the model or resolution does not support HDR.
        :param consents: Provider consent attestations, as for :meth:`submit`.
        :param timeout: Timeout for the queue request, overriding the client's:
            seconds, or an ``aiohttp.ClientTimeout``. The job may still have
            been queued and billed when it fires, with no ``queue_id`` to
            retrieve it.

        :return: Queue response for the upgrade job; poll it like any other.
        :rtype: VideoQueueResponse

        :raises venice_ai.exceptions.InvalidRequestError: If the API rejects
            the upgrade: a required field missing, or a draft that is expired,
            unknown or made with another key.
        :raises ValueError: If ``duration_seconds`` is not among the model's
            supported values.

        Example::

            params = dict(prompt="A paper boat in the rain", duration_seconds=5,
                          aspect_ratio="16:9")
            draft = await client.video.submit(model=model, draft=True, **params)
            # ... wait for the draft, review it, then:
            if draft.draft_task_id:
                hd = await client.video.upgrade_draft(
                    model=draft.model, draft_task_id=draft.draft_task_id, **params
                )
        """
        return await self.submit(
            model=model,
            draft_task_id=draft_task_id,
            prompt=prompt,
            duration_seconds=duration_seconds,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            hdr=hdr,
            consents=consents,
            timeout=timeout,
        )

    async def retrieve(
        self,
        *,
        model: str,
        queue_id: str,
        delete_media_on_completion: bool = False,
    ) -> VideoRetrieveResponse:
        """
        Retrieve the result of a video generation request.

        Poll this endpoint with the ``queue_id`` from :meth:`submit` until the
        video is ready. Returns one of three status types:

        - :class:`~venice_ai.types.api.video.VideoProcessingStatus` —
          still processing, poll again
        - :class:`~venice_ai.types.api.video.VideoFailedStatus` —
          generation failed
        - :class:`~venice_ai.types.api.video.VideoCompletedStatus` —
          complete, download from ``url``

        :param model: Model ID used for generation.
        :type model: str
        :param queue_id: Queue ID from the queue response.
        :type queue_id: str
        :param delete_media_on_completion: Auto-delete media after successful
            retrieval. If ``True``, you don't need to call :meth:`cancel`.
        :type delete_media_on_completion: bool

        :return: Video retrieval response (union of status types).
        :rtype: VideoRetrieveResponse

        :raises venice_ai.exceptions.APIError: If the API request fails.
        :raises venice_ai.exceptions.APIResponseProcessingError: If a 2xx response is
            neither a JSON status nor a video, such as a proxy's HTML page or an empty
            body. The error holds none of the body, which can hold a download link.
        :raises pydantic.ValidationError: If request parameters are invalid.

        Example::

            import asyncio

            from venice_ai.resources.video import VideoJob

            model = await client.models.resolve_video()
            queued = await client.video.submit(model=model, prompt="...", duration_seconds=5)

            # Poll until complete, then save the video. The status's ``url`` grants
            # access on its own, so keep it out of output and logs.
            job = VideoJob(client, queued)
            while True:
                status = await client.video.retrieve(
                    model=queued.model, queue_id=queued.queue_id
                )
                if status.status == "COMPLETED":
                    await job.download("output.mp4", status)
                    break
                if status.status == "FAILED":
                    print(f"Failed: {status.error}")
                    break
                print(f"Processing: {status.progress_percent:.0f}%")
                await asyncio.sleep(5)
        """
        request = VideoRetrieveRequest.model_validate(
            {
                "model": model,
                "queue_id": queue_id,
                "delete_media_on_completion": delete_media_on_completion,
            }
        )
        body = request.model_dump(exclude_none=True)

        # VideoRetrieveResponse is a Union type — the API returns JSON with a
        # `status` field that Pydantic's discriminated union can parse.
        # We need to handle this manually since cast_to expects a single type.
        # Use raw_response to inspect content-type before JSON parsing.
        raw_response = await self._client.post(
            "video/retrieve",
            json_data=body,
            raw_response=True,
        )

        content_type = raw_response.headers.get("content-type", "")
        logger.debug(
            "video.retrieve raw response: status=%s, content_type=%r, content_length=%s",
            raw_response.status,
            content_type,
            raw_response.content_length,
        )

        # The API streams a completed video as binary data; a JSON body is a status.
        if "application/json" not in content_type.lower():
            video_bytes = await _read_inline_video(raw_response, content_type)
            logger.info(
                "video.retrieve returned COMPLETED binary video (%d bytes).", len(video_bytes)
            )

            result = VideoCompletedStatus.model_validate(
                {
                    "status": "COMPLETED",
                    "url": None,
                }
            )
            # Attach the binary payload via the private attribute so
            # callers can access it as ``result.data``.
            result._set_data(video_bytes)
            return result

        # JSON response path
        # Read under the transport-error mapping, then parse: a stalled body
        # is an APITimeoutError, and a body that is not JSON is a parse error.
        body_bytes = await read_body(raw_response)
        try:
            response_data = await parse_json(raw_response)
        except (aiohttp.ContentTypeError, ValueError) as e:
            logger.error(
                "Failed to parse JSON from video.retrieve response: %s. "
                "Content-Type: %r, body length: %d",
                e,
                content_type,
                len(body_bytes),
            )
            forget_parsed_text(e)
            raise

        # Parse the response into the appropriate status type
        if isinstance(response_data, dict):
            status = response_data.get("status")
            if status == "FAILED":
                return validate_hiding_input(VideoFailedStatus, response_data)
            if status == "COMPLETED":
                return validate_hiding_input(VideoCompletedStatus, response_data)
            if isinstance(status, str):
                if status != "PROCESSING":
                    logger.warning(
                        "video.retrieve returned unknown status %r; treating it as in progress",
                        status,
                    )
                return validate_hiding_input(VideoProcessingStatus, response_data)

        # Fallback: try each status type
        for status_type in (
            VideoProcessingStatus,
            VideoFailedStatus,
            VideoCompletedStatus,
        ):
            try:
                return status_type.model_validate(response_data)
            except Exception as e:
                logger.debug("fallback validate against %s failed: %s", status_type.__name__, e)
                continue

        # If nothing worked, raise
        raise ValueError(
            f"Unable to parse video retrieve response: got {type(response_data).__name__}, "
            "not a recognized status object"
        )

    async def cancel(
        self,
        *,
        model: str,
        queue_id: str,
    ) -> VideoCompleteResponse:
        """
        Release server-side storage for a finished video job (best-effort cleanup).

        Wraps the ``/video/complete`` endpoint, which deletes the job's
        stored media and queue entry. Call this after successfully
        downloading the video. It does not stop a generation that is still
        running: that job continues on the server, is billed, and its video
        is stored when it finishes, so a call made before then deletes
        nothing. Not needed if ``delete_media_on_completion`` was set to
        ``True`` in the :meth:`retrieve` request.

        Jobs whose queue response carried a ``download_url`` are not known to
        ``/video/complete``: it answers 400 "Request ID is invalid"
        (:class:`~venice_ai.exceptions.InvalidRequestError`) both while they
        run and after they finish. Their file lives behind the link; delete it
        by sending ``DELETE`` to the ``download_url`` (no API key needed), or
        call :meth:`VideoJob.cancel`, which does that first.

        :param model: Model ID used for generation.
        :type model: str
        :param queue_id: Queue ID to release.
        :type queue_id: str

        :return: Complete response indicating success.
        :rtype: VideoCompleteResponse

        :raises venice_ai.exceptions.APIError: If the API request fails.
        :raises pydantic.ValidationError: If request parameters are invalid.

        Example::

            result = await client.video.cancel(
                model="wan-2.6-text-to-video",
                queue_id="queue_abc123",
            )
            print(f"Cleanup successful: {result.success}")
        """
        request = VideoCompleteRequest.model_validate(
            {
                "model": model,
                "queue_id": queue_id,
            }
        )
        body = request.model_dump(exclude_none=True)

        return await self._client.post(
            "video/complete",
            json_data=body,
            cast_to=VideoCompleteResponse,
        )

    async def run(
        self,
        *,
        model: str,
        prompt: str | None = None,
        duration_seconds: int | str | None = None,
        negative_prompt: str | None = None,
        resolution: str | None = None,
        audio: bool | None = None,
        aspect_ratio: str | None = None,
        image_url: str | None = None,
        upscale_factor: Literal[1, 2, 4] | None = None,
        end_image_url: str | None = None,
        image_strength: float | None = None,
        audio_url: str | None = None,
        video_url: str | None = None,
        reference_image_urls: list[str] | None = None,
        reference_audio_urls: list[str] | None = None,
        reference_video_urls: list[str] | None = None,
        image_references: list[VideoImageReference | dict] | None = None,
        video_references: list[VideoVideoReference | dict] | None = None,
        elements: list[VideoElement | dict] | None = None,
        scene_image_urls: list[str] | None = None,
        omni_reference_task_type: Literal["auto", "reference", "edit", "extend"] | None = None,
        reference_document_urls: list[str] | None = None,
        keyframes: list[VideoKeyframe | dict] | None = None,
        camera_trajectory: list[CameraKeyframe | dict] | None = None,
        enhancement_model: str | None = None,
        compression: float | None = None,
        creativity: float | None = None,
        grain: float | None = None,
        halo: float | None = None,
        noise: float | None = None,
        realism: float | None = None,
        recover_detail: float | None = None,
        sharp: float | None = None,
        softness: float | None = None,
        h264_output: bool | None = None,
        output_format: Literal["mp4", "prores"] | None = None,
        target_fps: int | None = None,
        slowdown_factor: Literal[1, 2, 4, 8] | None = None,
        bitrate_mode: Literal["standard", "high"] | None = None,
        hdr: bool | None = None,
        consents: VideoConsents | dict | None = None,
        draft: bool | None = None,
        draft_task_id: str | None = None,
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> VideoJob:
        """Queue a video generation and return a :class:`VideoJob` for lifecycle management.

        Accepts the same parameters as :meth:`submit`. The returned job should be
        used as an async context manager to guarantee server-side cleanup::

            async with await client.video.run(
                model=model, prompt="...", duration_seconds=5
            ) as job:
                status = await job.wait()
                await job.download("output.mp4", status)
        :param timeout: Timeout for the queue request, not the wait for the job,
            overriding the client's: seconds, or an ``aiohttp.ClientTimeout``. The job may still have
            been queued and billed when it fires, with no ``queue_id`` to
            retrieve it.

        :return: A :class:`VideoJob` handle.
        """
        queue_response = await self.submit(
            model=model,
            prompt=prompt,
            duration_seconds=duration_seconds,
            negative_prompt=negative_prompt,
            resolution=resolution,
            audio=audio,
            aspect_ratio=aspect_ratio,
            image_url=image_url,
            upscale_factor=upscale_factor,
            end_image_url=end_image_url,
            image_strength=image_strength,
            audio_url=audio_url,
            video_url=video_url,
            reference_image_urls=reference_image_urls,
            reference_audio_urls=reference_audio_urls,
            reference_video_urls=reference_video_urls,
            image_references=image_references,
            video_references=video_references,
            elements=elements,
            scene_image_urls=scene_image_urls,
            omni_reference_task_type=omni_reference_task_type,
            reference_document_urls=reference_document_urls,
            keyframes=keyframes,
            camera_trajectory=camera_trajectory,
            enhancement_model=enhancement_model,
            compression=compression,
            creativity=creativity,
            grain=grain,
            halo=halo,
            noise=noise,
            realism=realism,
            recover_detail=recover_detail,
            sharp=sharp,
            softness=softness,
            h264_output=h264_output,
            output_format=output_format,
            target_fps=target_fps,
            slowdown_factor=slowdown_factor,
            bitrate_mode=bitrate_mode,
            hdr=hdr,
            consents=consents,
            draft=draft,
            draft_task_id=draft_task_id,
            timeout=timeout,
        )
        return VideoJob(client=self._client, queue_response=queue_response)

    @overload
    async def transcribe(
        self,
        url: str,
        *,
        response_format: Literal["json"] = "json",
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> VideoTranscriptionResponse: ...

    @overload
    async def transcribe(
        self,
        url: str,
        *,
        response_format: Literal["text"],
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> str: ...

    async def transcribe(
        self,
        url: str,
        *,
        response_format: Literal["json", "text"] = "json",
        timeout: float | aiohttp.ClientTimeout | None = None,
    ) -> VideoTranscriptionResponse | str:
        """Transcribe a public video URL to text. The endpoint has been retired.

        Wraps ``POST /api/v1/video/transcriptions``, which Venice has deprecated
        and documents as answering every request with a 410, so this call raises
        :class:`~venice_ai.exceptions.ModelGoneError` and returns nothing. For
        video analysis, summarization or questions about a video, call
        ``client.chat.completions.create`` with the URL in a ``video_url``
        content part, on a model whose
        ``model_spec.capabilities.supportsVideoInput`` is true.

        :param url: Publicly accessible video URL (e.g. a YouTube watch URL).
        :type url: str
        :param response_format: ``json`` (default) or ``text``. It makes no
            difference to the 410.
        :type response_format: Literal["json", "text"]
        :param timeout: Timeout for this request, overriding the client's:
            seconds, or an ``aiohttp.ClientTimeout``.
        :type timeout: Optional[Union[float, aiohttp.ClientTimeout]]

        :return: Declared as the parsed response or a plain string per
            ``response_format``; no call reaches it, since the endpoint answers 410.
        :rtype: VideoTranscriptionResponse | str

        :raises venice_ai.exceptions.ModelGoneError: On the 410 the endpoint
            answers.
        :raises venice_ai.exceptions.APIError: If the API request fails another
            way.
        :raises pydantic.ValidationError: If ``url`` is not an http(s) URL.
        """
        request = VideoTranscriptionRequest.model_validate(
            {"url": url, "response_format": response_format}
        )
        body = request.model_dump(exclude_none=True)

        if response_format == "text":
            raw_response = await self._client.post(
                "video/transcriptions",
                json_data=body,
                raw_response=True,
                timeout=timeout,
            )
            try:
                await read_body(raw_response)
                text: str = await raw_response.text()
                return text
            finally:
                raw_response.close()

        return await self._client.post(
            "video/transcriptions",
            json_data=body,
            cast_to=VideoTranscriptionResponse,
            timeout=timeout,
        )
