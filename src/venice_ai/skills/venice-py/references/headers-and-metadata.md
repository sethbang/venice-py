# Response metadata via `_response`

Sourced from `VeniceBaseModel` in `src/venice_ai/core/models/base.py`. Every Venice response model auto-attaches the raw HTTP response on a private `_response` attribute and exposes typed metadata via properties on the response itself.

## The five surfaced properties

| Property | Type | Source headers | When to read |
|---|---|---|---|
| `response.headers` | `dict[str, str] \| None` | HTTP response headers: a `dict` subclass, names stored lowercase, looked up in any casing | Custom server headers; one-off correlation IDs |
| `response.response_rate_limits` | `RateLimitInfo \| None` | `x-ratelimit-*` parsed | Proactive throttling before you hit a 429 |
| `response.balance_info` | `BalanceInfo \| None` | `x-venice-balance-usd` / `-diem`: what the calling key can still spend | Cost tracking without `CostTracker` |
| `response.deprecation_info` | `DeprecationInfo \| None` | model-deprecation headers | Logging "your model is being retired" warnings |
| `response.pagination_info` | `PaginationInfo \| None` | `x-pagination-*` parsed | List-endpoint paging |

All five return `None` when the relevant headers are absent. **Always null-check before accessing nested attributes.**

Chat responses add a sixth, `ChatCompletionResponse.ignored_parameters`; see below.

## `headers`

```python
response = await client.chat.completions.create(...)
if response.headers:
    request_id = response.request_id
    server_version = response.headers.get("x-venice-version")
    log.info("venice.call", request_id=request_id, server=server_version)
```

The mapping is a `dict` subclass with names stored lowercase: look a name up in any casing, and iterating gives lowercase names. Every Venice response carries `CF-RAY`, exposed as `response.request_id`, for correlation with Venice's server logs.

## `response_rate_limits` — `RateLimitInfo`

Fields (all optional; the server may emit a subset):

```python
class RateLimitInfo:
    limit_requests:     int | None        # max requests per window
    remaining_requests: int | None        # how many you have left RIGHT NOW
    reset_requests:     datetime | None    # when the request window resets (datetime)
    limit_tokens:       int | None        # max tokens per window (if token-budgeted tier)
    remaining_tokens:   int | None
    reset_tokens:       float | None       # absolute Unix seconds when token limit resets
    type:               str | None         # "user", "api_key", or "global"
```

Use to throttle proactively rather than reactively:

```python
from datetime import datetime, timezone

async def call_with_throttle(client, **kwargs):
    response = await client.chat.completions.create(**kwargs)
    rl = response.response_rate_limits
    if rl and rl.remaining_requests is not None and rl.remaining_requests < 5:
        # We're close to the wall; back off.
        # reset_requests is a datetime; derive seconds-until-reset.
        delay = (
            max((rl.reset_requests - datetime.now(timezone.utc)).total_seconds(), 1.0)
            if rl.reset_requests
            else 1.0
        )
        await asyncio.sleep(delay)
    return response
```

For reactive handling (the request itself got 429'd), see `RateLimitError.retry_after_seconds` in `error-taxonomy.md`.

## `balance_info` — `BalanceInfo`

Fields:

```python
class BalanceInfo:
    usd:  float | None       # USD the calling key could spend before this request
    diem: float | None       # the DIEM counterpart
```

`balance_info.usd` is what the calling API key can still spend: the lesser of the account balance and what remains under the key's consumption limit, as it stood **before this request was processed**. It is not the account balance (that is `client.billing.get_balance()`), and it is not the cost of this call: a key with a $1 limit reports at most $1 however much the account holds. It is the same value `client.api_keys.get_rate_limits()` returns as `data.balances.USD`. The drop between two consecutive responses is what the earlier call cost, plus anything else spent on the same key in between:

```python
prev_balance = None
total_spent = 0.0
for question in questions:
    response = await client.chat.completions.create(...)
    if response.balance_info and response.balance_info.usd is not None:
        if prev_balance is not None:
            total_spent += prev_balance - response.balance_info.usd
        prev_balance = response.balance_info.usd
```

For most use cases, prefer `CostTracker` from `venice-py-production` — it does the bookkeeping and integrates with `BudgetManager`.

`balance_info` is `None` when the response carries neither header. Don't assume it's populated.

## `deprecation_info` — `DeprecationInfo`

Fields:

```python
class DeprecationInfo:
    warning:              str | None       # human-readable explanation
    date:                 datetime | None  # deprecation date, or the date a retired model was retired
    deprecated:           bool             # x-venice-deprecated: true
    replacement_model_id: str | None       # the model to migrate to (x-venice-deprecated-replacement)
    removes_at:           datetime | None  # retirement date (Sunset); None once a retired model is remapped
    starts_at:            datetime | None  # deprecation start (Deprecation), only when Venice sets one
    # is_deprecated -> @property: True if deprecated, warning, date or replacement_model_id is set
```

Models get retired. Log `deprecation_info` to find out from your logs, not your error budget:

```python
info = response.deprecation_info
if info and info.is_deprecated:
    log.warning(
        "venice.deprecated_model",
        model=response.model,
        replacement=info.replacement_model_id,
        retires=info.removes_at,
        warning=info.warning,
    )
```

Once a model is retired, Venice may route requests for it to the replacement instead of rejecting them (the catalog's `deprecation.autoRemap` says whether it will); without a remap the request fails with `ModelGoneError`. A remapped response carries the same headers. On a chat response, `response.model == info.replacement_model_id` means a remap happened, so the output came from a different model than you asked for. Inequality does not rule it out, because `response.model` is not always spelled like the public ID. `removes_at` is `None` in that case, but also when no retirement date is set, so don't use it to tell the two apart.

Pair with `client.models.resolve_*()` so your code doesn't break when the model retires — the resolver picks a successor automatically.

## `pagination_info` — `PaginationInfo`

Parsed from the `x-pagination-*` response headers on page-based list endpoints:

```python
class PaginationInfo:
    page:        int        # current page number (1-indexed)
    limit:       int        # items per page
    total:       int        # total items across all pages
    total_pages: int        # total number of pages
```

```python
pi = response.pagination_info
if pi and pi.page < pi.total_pages:
    ...  # request the next page (page + 1)
```

> Note: `client.x402.transactions(...)` paginates differently — it is **offset-based**
> and exposes its own model on the body: `resp.data.pagination` is an
> `X402TransactionsPagination` with `limit` / `offset` / `hasMore` (not
> `pagination_info`). Loop with `offset += limit` while `resp.data.pagination.hasMore`.

## Streaming responses

A chat stream keeps the headers of its HTTP response. The request is sent when the first chunk is read, so `stream.headers` is `None` before that and set from then on, whichever iterator you use. `stream.final_response`, assembled after `collect_with_deltas()` or `collect()` finishes (NOT after `text_deltas()`), carries the same headers, so every header-backed property works on it: `request_id`, `response_rate_limits`, `balance_info`, `deprecation_info` and `ignored_parameters`. E2EE responses, which are always assembled from a stream, carry them too.

```python
async with stream:
    async for delta in stream.collect_with_deltas():
        ...
    final = stream.final_response
    if final and final.deprecation_info and final.deprecation_info.is_deprecated:
        log.warning("venice.deprecated_model", replacement=final.deprecation_info.replacement_model_id)
```

After `text_deltas()`, read the raw header strings from `stream.headers` (for example `stream.headers.get("x-venice-deprecated-replacement")`); the typed accessors live on responses only. See `streaming.md` for why `text_deltas()` doesn't populate `final_response`.

## `ignored_parameters` (chat only)

`ChatCompletionResponse.ignored_parameters` is `list[str] | None`: the top-level request parameters Venice did not recognize and ignored, parsed from the `x-venice-ignored-parameters` header. `chat.completions.create()` sends a keyword argument it does not declare as given, so a misspelled one lands here instead of raising:

```python
response = await client.chat.completions.create(
    model=model, messages=messages, temprature=0.2  # misspelled
)
if response.ignored_parameters:
    log.warning("venice ignored %s", response.ignored_parameters)  # ['temprature']
```

- `[]` when the header is absent. Venice lists at most 20 names, and only names made of letters, digits, `_`, `.` and `-`, so `[]` does not prove nothing was ignored.
- `None` on a response rebuilt from data, such as one loaded with `model_validate_json()`. Streamed and E2EE responses carry it.

To have Venice reject unknown chat parameters instead, set the request header on the client. The API documents the rejection as HTTP 400, which the SDK raises as `InvalidRequestError`:

```python
client = VeniceClient(headers={"x-venice-unknown-parameters": "reject"})
```

## Why `_response` is private

The raw `aiohttp.ClientResponse` (or equivalent) is on `response._response` for advanced cases — you can read `response._response.status`, `response._response.url`, etc. **Avoid relying on this in production code** — the surface isn't a stable API. Prefer the typed properties.

## Common bugs

- **Treating a property as required**: `response.balance_info.usd` raises `AttributeError` when `balance_info` is `None`. Always null-check.
- **Assuming `balance_info.usd` is the cost of THIS call, or the account balance**: it's what the key could spend before the call. Compute deltas between responses; read the account balance from `client.billing.get_balance()`.
- **Expecting a typo'd chat kwarg to raise**: `create()` sends unknown kwargs as given and Venice ignores them by default. Check `response.ignored_parameters`, or opt in to `x-venice-unknown-parameters: reject`.
- **Reading `stream.headers` before the first chunk**: the request has not been sent yet, so it is `None`.
- **Trying to read `final_response.usage` after `text_deltas()`**: doesn't populate. See `streaming.md`.

## Related references

- `streaming.md` — `final_response` lifecycle.
- `venice-py-production/references/error-taxonomy.md` — when 429 hits, `RateLimitError.retry_after_seconds`.
- `venice-py-production/references/cost-tracking.md` — `CostTracker` reads `balance_info` automatically.
- `migration-v1-to-v2.md` — properties existed in v1 but with different attribute names; v2 unified them.
