# Image generation

Sourced from `src/venice_ai/resources/image.py`. The image resource exposes 8 public methods: `create`, `submit`, `upscale`, `list_styles`, `edit`, `background_remove`, `multi_edit`, `simple_generate`. They follow the resolver-based model selection pattern, but return types differ:
- `create` → `ImageGenerationResponse | ImageBytes` — this is the model with the `.save()` / `.save_all()` / `.bytes()` helpers.
- `edit`, `multi_edit`, `upscale`, `background_remove` → `ImageBytes`, a `bytes` subclass that also carries the response headers — write them yourself; `.save()` does NOT apply.
- `submit` → `ImageJob` (parallel-render context manager), `list_styles` → `ImageStylesResponse`, `simple_generate` → `SimpleImageGenerationResponse` (OpenAI-compat).

## `create` — text-to-image

```python
response = await client.image.create(
    model=await client.models.resolve_image(),
    prompt="A neon-lit izakaya at midnight, photorealistic, shallow depth of field",
    width=1024,                              # int | None — pixels
    height=1024,                             # int | None
    num_images=1,                            # int | None — NOT `n=` (OpenAI muscle memory)
    style_preset=None,                       # str | None — see client.image.list_styles()
    aspect_ratio=None,                       # str | None — e.g. "16:9", "1:1"
    cfg_scale=None,                          # float | None — guidance scale
    embed_exif_metadata=None,                # bool | None
    enable_web_search=None,                  # bool | None
    format=None,                             # "jpeg" | "png" | "webp" | None — output format
    hide_watermark=None,                     # bool | None
    lora_strength=None,                      # int | None
    resolution=None,                         # str | None — "1K"/"2K"/"4K" tier on resolution-priced models
    quality=None,                            # "low"|"medium"|"high"|None — quality-aware models (GPT Image 2)
    transparent_background=None,             # bool | None — alpha background; png/webp only, capable models only
    return_binary=False,                     # bool — True returns ImageBytes instead of response
    safe_mode=None,                          # bool | None — None lets the API key's safeMode decide
    seed=None,                               # int | None — for reproducibility
    steps=None,                              # int | None — diffusion steps
)

# Save with auto-detected extension
saved = response.save_all(Path("./out"), prefix="izakaya", overwrite=True)
```

Key parameters:
- **`num_images`** (NOT `n=`) — Venice uses `num_images`. OpenAI uses `n=`. The lint script flags `n=` if you leave it in.
- **`response.content_policy_violation_count`** — when set, that many requested variants were dropped because the provider refused them under its content policy, so `response.images` holds fewer entries than `num_images`. `None` when nothing was dropped.
- **`return_binary=True`** — returns `ImageBytes` (a `bytes` subclass) instead of `ImageGenerationResponse`. The moderation signals come from headers: `image.content_safety_info.is_content_violation` flags a blacked-out image, and `image.content_policy_violation_count` matches the JSON field above. Useful for streaming or piping to another service without saving to disk.
- **`format`** — request a specific output format. Default lets the model decide; many fast models return WebP.
- **`style_preset`** — preset name from the live catalog. See `list_styles()`.

## Saving — auto-detect format

Don't assume PNG. Different models return different formats; `save_all` and `save` sniff the magic bytes:

```python
# CORRECT — let save_all() detect per-image
saved_paths = response.save_all(
    directory=Path("./out"),
    prefix="image",        # files become image_0.{ext}, image_1.{ext}, ...
    ext=None,              # None = auto-detect per image (default)
    overwrite=False,       # raises FileExistsError if any target exists
)

# Force a specific extension (only if you know the model)
saved_paths = response.save_all(directory=..., ext="png", overwrite=True)

# Single image
saved = response.save(Path("./out/image"), index=0, overwrite=True)
# Path was './out/image' (no extension); save() appends '.webp' or '.png' from magic bytes
```

`save()` and `save_all()` are sync; if the file write is slow (large batches), wrap with `asyncio.to_thread`:

```python
saved = await asyncio.to_thread(response.save, Path("./out/image"), overwrite=True)
```

## Quality tiers — discover and use

Quality-aware models (e.g. GPT Image 2) take `quality="low" | "medium" | "high"`
on `create()`/`submit()`. Discover support off the model spec before sending one:

```python
from venice_ai.types.api import ImageModelSpec

entry = await client.models.get(await client.models.resolve_image())
spec = entry.model_spec
if isinstance(spec, ImageModelSpec) and spec.constraints:
    print(spec.constraints.qualities)        # e.g. ["low", "medium", "high"] or None
    print(spec.constraints.defaultQuality)   # e.g. "high" or None
```

Both fields are `None` on models without quality tiers. To get a model that
offers a given tier, resolve with the filter instead of checking afterwards:

```python
model = await client.models.resolve_image(require_quality="high")
```

Higher tiers can increase the request charge. (This is distinct from the OpenAI-compat
`simple_generate(quality=...)` enum, which accepts `auto`/`hd`/`standard` too.)

## `edit` — image-to-image edit

```python
edited = await client.image.edit(
    prompt="Make the sky purple",            # str — required, keyword-only
    model="...",                             # str | None — a specific edit-capable model, or None for the API default
    image=open("input.png", "rb"),           # str | bytes | BinaryIO | Path
    aspect_ratio=None,                       # "1:1"/"16:9"/... — model-dependent
    safe_mode=None,                          # bool | None — None lets the API key's safeMode decide
    resolution=None,                         # "1K"/"2K"/"4K" — resolution-priced models only
    transparent_background=None,             # bool | None — alpha background; capable models only
    timeout=None,                            # float seconds | aiohttp.ClientTimeout — raise for big edits
)
# edit() returns ImageBytes (a bytes subclass) — write them yourself.
Path("edited.png").write_bytes(edited)
```

`edit()` takes a single `prompt` and one `image`, and returns the edited image
as `ImageBytes`, a `bytes` subclass. There is no mask, strength, seed, or steps parameter; the model
edits the whole image per the prompt.

**There is no `quality` on `edit()`.** `POST /image/edit` declares
`additionalProperties: false` and rejects the entire request with a `400`
(`Unrecognized key(s) in object: 'quality'`) when one is sent — it is not
ignored. Quality tiers apply to `create()`/`submit()` and `multi_edit()`.

`resolution` is meant for models that list the tier in their
`constraints.resolutions`; a model without that constraint rejects it with a
`400`. Resolve a model that lists the tier you will send, and keep a fallback
for a server that still refuses it:

```python
from venice_ai.exceptions import InvalidRequestError

m = await client.models.resolve_inpaint(require_resolution="2K")
try:
    out = await client.image.edit(model=m, image=img, prompt=p, resolution="2K", timeout=180.0)
except InvalidRequestError as e:
    if "resolution" not in str(e).lower():
        raise
    out = await client.image.edit(model=m, image=img, prompt=p, timeout=180.0)
```

Venice flags a model `uncensored` when it applies minimal content filtering.
To pair `safe_mode=False` with such a model, resolve one with
`resolve_inpaint(require_uncensored=True)`.

## `multi_edit` — multiple edits in one call

```python
image_bytes = await client.image.multi_edit(
    prompt="Composite these into one sunny scene with a rainbow",  # str — required; one prompt
    model="...",                             # str | None — optional
    image=open("a.png", "rb"),               # primary image
    image_2=open("b.png", "rb"),             # image_2 / image_3 are optional additional inputs
    image_3=None,
    resolution=None,                         # "1K"/"2K"/"4K" — same semantics as edit()
    safe_mode=None,
    transparent_background=None,             # bool | None — same semantics as edit()
)
# multi_edit takes a SINGLE prompt, NOT a list of prompts. It returns ImageBytes.
Path("./out.png").write_bytes(image_bytes)
```

To send more than three inputs, pass `images=` in place of `image`, `image_2` and `image_3`, base image first. Combining it with them raises `ValueError`.

```python
image_bytes = await client.image.multi_edit(
    prompt="Composite these into one sunny scene with a rainbow",
    model="...",
    images=[Path("a.png"), Path("b.png"), Path("c.png"), Path("d.png")],
)
```

The maximum is per model: the catalog's `model_spec.constraints.maxInputImages`, or 3 when absent (1 when `combineImages` is false). The SDK does not check it; the API rejects too many inputs.

Not every edit model can combine images. Resolve one that can with
`await client.models.resolve_inpaint(require_combine_images=True)`.

Useful for compositing several reference images under one editing prompt.

## `upscale` — increase resolution

```python
image_bytes = await client.image.upscale(
    image=open("input.png", "rb"),           # no `model` param — upscale has its own backend
    scale=2,                                  # any value from 2 to 4; 1 is rejected
    creativity=0.01,                          # detail/texture added; server clamps to 0–0.02
    timeout=None,                             # float seconds | aiohttp.ClientTimeout — raise for large images
)
Path("./upscaled.png").write_bytes(image_bytes)
```

`upscale()` takes **no `model` argument**, returns `ImageBytes` (a `bytes` subclass), and uses `scale`
(not `upscale_factor`). The endpoint accepts exactly `image`, `scale` and
`creativity`. A higher `creativity` adds more detail and texture but strays
further from the source — good for thumbnails / hero images, bad for evidence /
forensics. Large source images and high scale factors take longer; raise
`timeout` to avoid a premature client-side abort.

## `list_styles` — discover available presets

```python
styles_resp = await client.image.list_styles()
for style in styles_resp.data:
    print(style)
```

`styles_resp.data` is a `list[str]`. Use any of these strings for `style_preset=`:

```python
response = await client.image.create(
    model=await client.models.resolve_image(),
    prompt="A cyberpunk cityscape",
    style_preset="anime",                    # from the catalog
)
```

## Transparent backgrounds

`create()`, `edit()` and `multi_edit()` take `transparent_background=True` to
return the image with an alpha channel. Only models whose constraints set
`supportsTransparentBackground` accept it, and the output must be PNG or WebP;
the server rejects the request otherwise. Resolve a capable model rather than
naming one:

```python
model = await client.models.resolve_image(require_transparent_background=True)
response = await client.image.create(
    model=model, prompt="A ceramic mug, product shot", format="png", transparent_background=True
)

edit_model = await client.models.resolve_inpaint(require_transparent_background=True)
cutout = await client.image.edit(
    model=edit_model, image="photo.jpg", prompt="Isolate the mug", transparent_background=True
)
```

On `edit()` and `multi_edit()`, leaving `output_format` unset yields PNG when
`transparent_background=True`. On `simple_generate()` (OpenAI-compatible), the
equivalent is `background="transparent"` with `output_format="png"` or
`"webp"`. To cut the background out of an existing image with any model, use
`background_remove()` below.

## Background removal

Background removal IS a dedicated method — `client.image.background_remove()`. It takes either `image=` (file path / bytes / file-like / base64) or `image_url=` (an HTTP/HTTPS URL), and returns raw PNG `bytes` with a transparent background — write them yourself.

```python
result = await client.image.background_remove(image="photo.jpg")  # or image_url="https://..."
Path("no_bg.png").write_bytes(result)
```

For a runnable end-to-end demo, see `examples/image/background_removal.py` in the SDK.

## Batch generation

```python
responses = await client.gather(
    [
        client.image.create(
            model=await client.models.resolve_image(),
            prompt=prompt,
            width=1024,
            height=1024,
            num_images=1,
        )
        for prompt in prompts
    ],
    max_concurrency=2,                       # image gen is heavy; small cap
    return_exceptions=True,
)
for prompt, response in zip(prompts, responses):
    if isinstance(response, Exception):
        log.error("image_gen_failed", prompt=prompt, exc=str(response))
    else:
        response.save(Path(f"./out/{slug(prompt)}"))
```

`max_concurrency=2` is conservative; image generation has tighter per-account limits than chat. Validate against `response.response_rate_limits.remaining_requests` after the first batch.

## Cost estimation

Image cost is harder to predict than chat — model + size + steps all matter. The cheapest path is to price one call and extrapolate: `response.balance_info.usd` is what the key could spend *before* that request, so the drop to the next response's value is what the call cost (if nothing else spent on the key in between). The catalog's image pricing (`venice_ai.model_price`) gives the per-image rate without a call. For pre-call quotes, the SDK doesn't currently expose `client.image.quote(...)` (that's video / music only).

If you need a budget guard for image batches, set a `BudgetManager` on the client and pre-compute a conservative per-call estimate (e.g., $0.05).

## Common bugs

- **`n=` instead of `num_images=`** — OpenAI muscle memory. The Venice kwarg is `num_images`.
- **Hardcoded `.png` extension** when saving — different models return different formats. Let `.save()` / `.save_all()` auto-detect.
- **`await response.save(...)`** — `save()` is sync; the await raises `TypeError`. Wrap with `asyncio.to_thread` if you need async I/O.
- **`client.image.generate(...)`** — gone in v2. Use `create()`. Lint catches this.
- **`response.bytes(0)` then `open(...).write(...)`** — fine, but `response.save()` handles base64 decoding for you.
- **Calling `list_styles()` per generation** — cache the result; it's stable.

## Related references

- `job-lifecycle.md` — image generation is sync (no job); contrast with video / music.
- `venice-py/references/model-resolution.md` — `resolve_image()` and capability filters.
- `venice-py-production/references/rate-limiting.md` — image-resource rate limits are tighter; throttle accordingly.
