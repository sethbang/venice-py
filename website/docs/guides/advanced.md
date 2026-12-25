# Advanced Features

This document covers Venice AI SDK's enterprise-grade features for production deployments.

## Rate Limiting

The SDK rate-limits automatically — no configuration is required. Behavior is
controlled by `RateLimiterConfig` (`venice_ai.rate_limiting.config`), selected
via `RateLimiterMode`:

- **`SIMPLE`** (default) — in-memory and **reactive**: backs off on `429`s
  (`min_backoff`/`max_backoff`, `max_retries`, failure-window circuit breaking).
  Single-process; no Redis.
- **`ADAPTIVE`** — **proactive** (prevents `429`s) with multi-worker coordination
  via Redis. Requires `pip install 'venice-py[adaptive]'` and a `redis_url`.
- **`DISABLED`** — no rate limiting (testing only; not recommended in production).

**Configuration** (set on the client config's `rate_limiter` field):

```python
from venice_ai import VeniceClient
from venice_ai.core.config import VeniceAIConfig
from venice_ai.rate_limiting.config import RateLimiterConfig, RateLimiterMode

# Default is SIMPLE — nothing to configure. To tune reactive backoff:
config = VeniceAIConfig(
    rate_limiter=RateLimiterConfig(min_backoff=1.0, max_backoff=60.0, max_retries=3)
)

# Proactive, multi-worker (requires the `adaptive` extra + Redis):
config = VeniceAIConfig(
    rate_limiter=RateLimiterConfig(
        mode=RateLimiterMode.ADAPTIVE,
        redis_url="redis://localhost:6379",
        account_id="acct_123",
    )
)

client = VeniceClient(config=config, api_key="your-key")
```

> `create_production_config()` and the other presets in `venice_ai.presets` set a
> sensible `RateLimiterConfig` for you.

**Which timeout applies:** a client's timeout bounds a whole request, a stream
included. `VeniceClient` uses `timeout=` if given, then a timeout the config set
(by keyword, by assignment or by `VENICE_HTTP_CLIENT__TIMEOUT`), then its own
120-second default. `VeniceClientFactory` uses the config's value even when unset,
which is 30 seconds.

With no timeout set anywhere, a chat or responses stream has no limit on its length.
Its response must start within 120 seconds of sending the request; after that, it
fails only after 120 seconds of silence.

Every preset sets a timeout, so `VeniceClient(config=preset)` uses it:

| Preset | Timeout |
| --- | --- |
| `create_production_config` | 30 seconds |
| `create_production_config_high_throughput` | 45 seconds |
| `create_production_config_conservative` | 60 seconds |
| `create_development_config` | 60 seconds |
| `create_testing_config` | 10 seconds |

A long reasoning stream can outlast these and the factory's 30 seconds. Pass
`timeout=` for a longer limit:

```python
client = VeniceClient(config=create_production_config(redis_url=url), timeout=300)
```

To change it for one request, pass `timeout=` to `chat.completions.create()`,
`chat.completions.stream()`, `responses.create()` or any other method that takes it:
the image, audio, video, music, embedding, decision and augment calls that can be
slow do. A number of seconds limits the whole request, a stream included; an
`aiohttp.ClientTimeout` can limit the silence between chunks as well:

```python
stream = await client.chat.completions.stream(
    model=model,
    messages=messages,
    timeout=aiohttp.ClientTimeout(total=900, connect=5, sock_read=60),
)
```

`sock_read` starts only once the request body has been sent, so with `total=None` a
stalled upload is never cut off. Set a `total` too.

With the `SIMPLE` rate limiter, a call's `timeout=` also limits its total wait for rate
limits, whether its own `429`s or other calls' cause it. Without one, only the waits after
its own `429`s are limited, to 60 seconds in total, whatever the client's timeout is. A
wait that would exceed the limit raises `RateLimitError` at once. If the call received no
`429` itself, that error's `response` is `None` and `retry_after_seconds` is the time left
to wait.

With the adaptive rate limiter, `SchedulerConfig.request_timeout` limits how long a
dispatched request may wait for its response to start. Past it, a non-streaming call
raises the limiter's own `RateLimiterError`, and a stream raises `VeniceError` with
that error as its `__cause__`. Left unset, the factory sets it to the HTTP timeout
plus 30 seconds (at most 300), so an HTTP timeout below 300 seconds fires first and
you get `APITimeoutError`. For a longer HTTP timeout, or a longer per-call `timeout=`,
which does not raise this limit, set `SchedulerConfig(request_timeout=...)` too.
Above 300 seconds, the Redis backend may stop counting a request that is still
waiting, so the limiter can briefly allow more requests than your limit and you may
see extra 429s.

A call you cancel, or end with `asyncio.wait_for()`, while it waits in one of the
SDK's rate limiters is never sent. If its request is already in flight, the connection is
closed and its limiter slot is freed, but Venice may still bill for work it has started. A
custom `rate_limiter=` that runs requests in a task of its own may still send a cancelled
call, or let its request finish.

In the adaptive rate limiter, a cancelled call stays in the queue until its turn comes and
is dropped then. With the in-memory backend it still uses up one request of the limiter's
own estimate of your remaining limit, so cancelling many calls can delay later ones.

Closing a client on the adaptive rate limiter ends its unfinished calls with
`RuntimeError`. Queued requests are not sent; one already in flight may still be billed.
Await your calls before you leave the `async with` block if you need their results.

A config you dump and reload has every field set, the timeout included, so a config
that never set one comes back with 30 seconds rather than the client's 120. Dump with
`config.model_dump(exclude_unset=True)` to keep it unset. A full dump also pins
`SchedulerConfig.request_timeout` at 30 seconds, so it no longer follows the HTTP
timeout; `exclude_unset=True` avoids that too.

**Where the API key comes from:** every entry point (`VeniceClient`,
`SyncVeniceClient`, `VeniceClientFactory`) resolves it in one order: an explicit
`api_key=`, then `config.api_key`, then the `VENICE_API_KEY` environment
variable. An explicit `api_key=""` means "no key", for wallet (SIWE) auth.

**Bringing your own `aiohttp.ClientSession`:** pass it as `http_client=`. The
SDK never modifies it and attaches the `Authorization` header (or a signed
`X-Sign-In-With-X` envelope) to each API request itself, with absolute URLs, so
the session needs neither credentials nor a `base_url`. Closing it stays your
job. The SDK installs no retry middleware on a session you supply, so the retry
policy below does not apply to it (`client.retry_options` is `None`).

**Monitor rate limits:**

```python
response = await client.chat.completions.create(...)

if response.response_rate_limits:
    remaining = response.response_rate_limits.remaining_requests
    reset_time = response.response_rate_limits.reset_requests
    print(f"Remaining requests: {remaining}")
    print(f"Reset at: {reset_time}")
```

## Error Handling & Retries

Comprehensive exception hierarchy for precise error handling:

```python
from venice_ai.exceptions import (
    VeniceError,
    APIError,
    AuthenticationError,
    RateLimitError,
    InvalidRequestError,
    APITimeoutError,
    APIConnectionError
)

try:
    response = await client.chat.completions.create(...)
except AuthenticationError:
    print("Invalid API key - check your credentials")
except RateLimitError as e:
    print(f"Rate limit exceeded - retry after {e.retry_after_seconds} seconds")
except InvalidRequestError as e:
    print(f"Invalid request: {e}")
except APITimeoutError:
    print("Request timed out - consider increasing timeout")
except APIConnectionError:
    print("Network error - check your connection")
except APIError as e:
    print(f"API error: {e}")
except VeniceError as e:
    print(f"SDK error: {e}")
```

**Automatic retries with backoff:**

```python
import asyncio

async def make_request_with_retry(client, max_retries=3):
    for attempt in range(max_retries + 1):
        try:
            return await client.chat.completions.create(...)
        except RateLimitError as e:
            if attempt < max_retries:
                wait_time = 2 ** attempt  # Exponential backoff
                await asyncio.sleep(wait_time)
                continue
            raise
        except (APITimeoutError, APIConnectionError):
            if attempt < max_retries:
                await asyncio.sleep(1 + attempt)
                continue
            raise
```

[**-> Full example: `examples/basic/error_handling.py`**](https://github.com/sethbang/venice-py/blob/main/examples/basic/error_handling.py)

## Distributed State Management

For multi-instance deployments, use Redis backend:

**Key features:**
- Per-event-loop connection pooling
- Distributed rate limit coordination
- Cross-instance state synchronization
- Header-based state sync with fallback to release-only mode on validation failures

**Setup:**

```python
from venice_ai.core.config import RedisBackendConfig
from venice_ai.rate_limiting.config import RateLimiterConfig, RateLimiterMode

redis_config = RedisBackendConfig(
    redis_url="redis://localhost:6379",
    max_connections=20,
)

config = VeniceAIConfig(
    backend=BackendConfig(
        backend_type=BackendType.REDIS,
        redis=redis_config
    ),
    # Redis is only used by the ADAPTIVE rate limiter; with any other mode
    # VeniceClientFactory.create_client() warns that the backend is unused.
    rate_limiter=RateLimiterConfig(mode=RateLimiterMode.ADAPTIVE),
)
```

The adaptive backend receives `redis_url`, `max_connections` and `cluster_mode`
(with `cluster_mode=True`, `redis_url` is the seed node for cluster discovery).

### Retry Strategy

The client retries a failed request only when doing so cannot bill twice.
Venice bills generation when it accepts a job and offers no
`Idempotency-Key` on paid endpoints, so each request is classified by
endpoint:

| Failure | Idempotent (GET, quotes, retrieve, billing) | Chat, responses, embeddings | Paid generation and other POSTs |
| --- | --- | --- | --- |
| Connection never established | retried | retried | retried |
| 503 | retried | retried | only where Venice documents it as "model at capacity" (image, speech, music queue, voices) or with `Retry-After` |
| 502 | retried | retried | not retried |
| 500 | retried | retried once | not retried |
| 504, read timeout, server disconnect | retried | not retried | not retried |

The defaults are two retries, a 0.5 s first delay doubling to an 8 s cap, and
jitter that only shortens a delay. A `Retry-After` header longer than
`max_retry_after` (60 s) surfaces the error instead. Tune the policy per client
or per block:

```python
from venice_ai import RetryOptions, VeniceClient

client = VeniceClient(retry_options=RetryOptions(max_attempts=3, base_delay=1.0))
print(client.retry_options)   # the resolved policy

async with client.with_retries(RetryOptions(max_attempts=0)):
    ...                       # no retries inside this block
```

`RetryOptions(classifier=...)` replaces the endpoint classification when you
know an endpoint is safer (or riskier) to resend than the default assumes.
`RetryOptions` is frozen: derive a variant with
`dataclasses.replace(options, max_attempts=...)` rather than assigning a field.

> Note: `RetryOptions` rejects `429` in `retry_status_codes` with a
> `ValueError`. Rate-limit (429) retries belong to the rate limiter, which honors
> `Retry-After` and the rate-limit headers with its own backoff: set the count
> with `VeniceClient(rate_limiter=SimpleRateLimiter(max_retries=...))`, or
> `RateLimiterConfig(max_retries=...)` for a client built by
> `VeniceClientFactory`. A client with no rate limiter raises `RateLimitError`
> on the first 429.

## Monitoring & Observability

The `venice_ai.observability` package exposes Prometheus-style metrics for
production monitoring.  Health checks and OpenTelemetry tracing helpers are
not bundled — wire your own (e.g. via the OpenTelemetry SDK / a sidecar) if
you need them.

### Enhanced Metrics

Production-focused Prometheus metrics covering streaming fallbacks, custom
stream usage, and tier-discovery coalescing.  They need the `metrics` extra
(`pip install 'venice-py[metrics]'`); without `prometheus_client` they do
nothing.  The class exposes its counters/histograms/gauges as attributes so you
can call the standard `prometheus_client` API on them (`.labels(...).inc()`,
`.observe(...)`, etc.).

`get_enhanced_metrics()` returns the instance the SDK itself records to.  The
SDK starts no server and does not use `prometheus_client`'s default registry, so
pass the collector's registry when you start one:

```python
from prometheus_client import start_http_server

from venice_ai.core.metrics import get_metrics_collector
from venice_ai.observability import get_enhanced_metrics

metrics = get_enhanced_metrics()

start_http_server(8000, addr="127.0.0.1", registry=get_metrics_collector().registry)

# Counters / histograms are exposed as attributes:
metrics.streaming_fallback_total.labels(
    endpoint="chat.completions", reason="server_disconnect"
).inc()
metrics.custom_stream_duration_seconds.labels(stream_type="audio").observe(0.245)
metrics.tier_discovery_coalesced_total.inc()
```

Three things in `EnhancedMetricsConfig` and `EnhancedMetrics` do less than they
appear to:

- `prometheus_port` and `prometheus_host` are unused.  Nothing reads them; give
  the port and `addr=` to `start_http_server`, as above.
- `include_detailed_metrics` is unused as well.
- `EnhancedMetrics(config=...)` on its own registers its metrics nowhere, so no
  server can expose them.  Use `get_enhanced_metrics()`, or pass
  `base_collector=get_metrics_collector()`.  The registry holds one set of these
  metric names: a second instance on it falls back to no-op metrics, with a
  logged warning.  `get_enhanced_metrics(config=...)` uses `config` only on the
  first call in the process, and the SDK may already have made that call.

### Response Header Access

```python
response = await client.chat.completions.create(...)

# Rate limits
if response.response_rate_limits:
    print(f"Remaining: {response.response_rate_limits.remaining_requests}")

# Deprecation warnings, with the model to migrate to and its retirement date.
# Venice may serve a request for a retired model with its replacement; then
# response.model equals replacement_model_id (unequal doesn't rule it out).
info = response.deprecation_info
if info and info.is_deprecated:
    print(f"Warning: {info.warning}")
    if info.replacement_model_id:
        print(f"Migrate to: {info.replacement_model_id}")
    if info.removes_at:
        print(f"Retires at: {info.removes_at:%Y-%m-%d}")

# What this API key could still spend before the request: the lesser of
# the account balance and the key's remaining consumption limit. For the
# account balance itself, call client.billing.get_balance().
if response.balance_info:
    print(f"Key can spend: {response.balance_info.usd} USD")

# Top-level parameters Venice did not recognize and ignored, such as a
# misspelled keyword argument. Non-streaming, non-E2EE chat only.
if response.ignored_parameters:
    print(f"Ignored: {', '.join(response.ignored_parameters)}")
```

To ask Venice to reject an unrecognized chat parameter instead of ignoring it,
set the `x-venice-unknown-parameters` header on the client. The API documents the
rejection as HTTP 400, which the SDK raises as `InvalidRequestError`:

```python
from venice_ai import VeniceClient
from venice_ai.exceptions import InvalidRequestError

client = VeniceClient(headers={"x-venice-unknown-parameters": "reject"})
try:
    response = await client.chat.completions.create(...)
except InvalidRequestError as e:
    print(f"Rejected: {e}")
```

[**-> Full example: `examples/headers/header_access_example.py`**](https://github.com/sethbang/venice-py/blob/main/examples/headers/header_access_example.py)

## Performance & Optimization

### Connection Pooling

```python
http_config = HttpClientConfig(
    max_connections=200,  # Connection pool size; also the concurrency cap
    timeout=30.0
)
```

### Redis Optimization

```python
redis_config = RedisBackendConfig(
    redis_url="redis://localhost:6379",
    max_connections=50,
    connection_timeout=5.0,
    max_retries=3,
    default_ttl=3600
)
```

### Caching Strategies

```python
from venice_ai.core.config import StateConfig, CachePolicy

state_config = StateConfig(
    cache_policy=CachePolicy.WRITE_BACK,
    cache_ttl=5.0,
    batch_size=100,
    enable_background_cleanup=True
)
```

### Rate Limit Tuning

`SchedulerConfig` is read only by the ADAPTIVE rate limiter
(`rate_limiter.mode=RateLimiterMode.ADAPTIVE`), which receives every field except
`mode`. With any other rate-limiter mode, `VeniceClientFactory.create_client()`
warns that a tuned scheduler has no effect.

```python
scheduler_config = SchedulerConfig(
    mode=SchedulerMode.INTELLIGENT,
    max_concurrent_executions=100,
    max_queue_size=5000,
    rate_limit_buffer_ratio=0.9,
    overflow_policy="reject"
)
```

### Tips

1. **Use streaming for long responses** - Reduce time to first token
2. **Batch embeddings requests** - More efficient than individual calls
3. **Enable connection pooling** - Reuse HTTP connections
4. **Configure appropriate timeouts** - Balance reliability and speed
5. **Use Redis in production** - Better performance for distributed state
6. **Monitor queue depths** - Adjust `max_queue_size` based on traffic

## x402 Wallet Authentication

Venice's x402 balance and transaction reads are authenticated by a wallet,
using **Sign-In-With-Ethereum** (EIP-4361 SIWE) on Base chain (8453). The SDK
ships an optional helper, `venice_ai.auth.x402.X402Auth`, that builds
the base64-encoded `X-Sign-In-With-X` header from a private key.

### Install

```bash
pip install 'venice-py[x402]'
```

This pulls `eth-account` (local Ethereum account + signing) and `siwe`
(EIP-4361 message builder).

### Usage

```python
import os
from venice_ai import VeniceClient
from venice_ai.auth.x402 import X402Auth

auth = X402Auth(private_key=os.environ["WALLET_PRIVATE_KEY"])
# auth.wallet_address is derived from the key — no extra config needed.

async with VeniceClient(api_key="", auth=auth) as client:
    bal = await client.x402.balance(auth=auth)
    print(f"${bal.data.balanceUsd} on {auth.wallet_address}")

    txns = await client.x402.transactions(auth=auth)
    for t in txns.data.transactions[:5]:
        print(t.createdAt, t.type, t.amount)
```

### Which credentials a client sends

A client needs an API key or a wallet `auth`; `VeniceClient()` with neither, and
no `VENICE_API_KEY` set, raises `ValueError`. What goes on the wire depends on
which it has:

| Client | Most requests, including `top_up()` | `balance(auth=auth)`, `transactions(auth=auth)` |
|---|---|---|
| `VeniceClient(api_key="", auth=auth)` | `X-Sign-In-With-X` only | `X-Sign-In-With-X` only |
| `VeniceClient(auth=auth)` with `VENICE_API_KEY` set | Bearer only | Bearer and `X-Sign-In-With-X` |
| `VeniceClient()` with `VENICE_API_KEY` set | Bearer only | Bearer and `X-Sign-In-With-X` |
| `VeniceClient(auth=auth)` with `VENICE_API_KEY` unset | `X-Sign-In-With-X` only | `X-Sign-In-With-X` only |

To authenticate with the wallet alone, pass `api_key=""`. It stops the client
reading `VENICE_API_KEY`, which otherwise wins over the client's `auth`.

### Private-key hygiene

- **Never hardcode the private key.** Read it from an environment
  variable, a secret manager, or an HSM.
- **Never commit it.** Add any file that contains the key to
  `.gitignore`, including `.env`, `*.pem`, and ad-hoc scratch files.
- **Use a dedicated wallet for Venice billing.** Don't reuse your main
  wallet — minimise blast radius if a test key leaks.
- **Rotate periodically.** Transfer remaining balance to a new wallet,
  revoke exposure, and point the SDK at the new `X402Auth`.

### What gets sent on the wire

Each `balance()` / `transactions()` call builds a fresh SIWE message
with:

- `domain = outerface.venice.ai`, `uri = https://outerface.venice.ai`,
  `version = 1`, `chain_id = 8453`, `statement = "Sign in to Venice API"`
- A fresh 16-hex-char CSPRNG nonce (`secrets.token_hex(8)`)
- ISO-8601 `issued_at` and `expiration_time` 10 min apart (configurable
  via the `ttl_seconds=` kwarg)
- A hex signature from the wallet over the EIP-191-encoded SIWE text

The private key itself never appears in the header or in any SDK log —
the scrubber in `_client.py` redacts `X-Sign-In-With-X` (alongside
`Authorization`) at DEBUG-level request logging.

### Top-ups

`top_up()` attaches the client's credentials as in the table above; the
optional `payment_header=` kwarg carries a pre-signed x402 payment payload. An
empty POST returns the documented `402 Payment Required` with structured
payment requirements — the SDK surfaces that as an `APIError` whose
response body contains the accept spec (chains, assets, amounts). Sign
the payment payload out-of-band (e.g. with `@venice-ai/x402-client`),
then pass the base64 string back to `top_up(payment_header=...)`.

`top_up_with(auth=..., amount_usdc=...)` and its Solana counterpart
`top_up_with_solana(...)` run the whole probe, sign and submit flow. They sign only
the amount in the server's requirement, so `amount_usdc` does not choose how much
you pay: it is a check that raises `ValueError` before signing when it differs
from that amount, in either direction. Both refuse a requirement whose asset is
not USDC. Neither verifies the recipient, because the SDK has no list of Venice's
addresses to compare `payTo` with.

Each top-up method returns an `X402TopUpResponse`. Its `settlement` property
decodes the `PAYMENT-RESPONSE` header the API documents into `success`, `network`, `payer` and
`transaction`, the on-chain transaction that paid for the credit. It is `None`
when the header is missing or cannot be decoded.

`top_up_with_solana` reads the chain through a Solana RPC. A failure there raises
`RuntimeError` with the RPC method and any HTTP status, and leaves out the RPC URL,
which may hold an API key.

### Testing

VCRpy tests for x402 endpoints use a deterministic throwaway key (never
funded, publicly known in the test suite). The root conftest scrubs
`X-Sign-In-With-X` and `X-402-Payment` from every recorded cassette via
`filter_headers`, so signed tokens never land on disk.

## Responses API (beta)

`client.responses.create()` wraps `POST /responses`, which accepts requests in
OpenAI's Responses format. Most OpenAI models are served natively; other
models, and requests that use Venice features such as web search, go through a
translation layer onto Chat Completions. The
`x-venice-responses-lane` response header says which mode served a call.
Venice stores nothing, so send the full conversation in `input` every time.

```python
from venice_ai import VeniceClient
from venice_ai.types.api import (
    ResponsesCustomToolCallOutput,
    ResponsesMessageOutput,
    ResponsesOutputText,
)

async with VeniceClient() as client:
    model = await client.models.resolve_chat()
    response = await client.responses.create(
        model=model,
        input="Rename the helper to parse_rows.",
        instructions="Use the apply_patch tool for every edit.",
        tools=[{"type": "custom", "name": "apply_patch", "description": "Apply a unified diff"}],
        tool_choice={"type": "custom", "name": "apply_patch"},
        parallel_tool_calls=False,
    )
    for block in response.output:
        if isinstance(block, ResponsesCustomToolCallOutput):
            print(block.name, block.input)
        elif isinstance(block, ResponsesMessageOutput):
            print("".join(p.text for p in block.content if isinstance(p, ResponsesOutputText)))
```

| Parameter | Notes |
| - | - |
| `instructions` | System instructions, applied before `input`. |
| `parallel_tool_calls` | Whether the model may call more than one tool per turn. |
| `prompt_cache_retention` | `"in_memory"`, `"default"`, `"24h"`, or `"extended"`, for supported OpenAI models. |
| `text` | Structured output: `{"format": {"type": "json_schema", "name": ..., "schema": ...}}` or `{"format": {"type": "json_object"}}`, or a `ResponsesTextConfig`. The JSON comes back as a string in the message text. A model without structured output support returns 400. |
| `tools` | Dicts, the shared `Tool` model, `ResponsesFunctionTool` (adds `defer_loading`), or a client-executed `ResponsesToolSearchTool`. |
| `tool_choice` | `"auto"`, `"none"`, `"required"`, `{"type": "function" \| "custom", "name": ..., "namespace": ...}`, or `{"type": "function", "function": {"name": ...}}`. |

`response.output` holds typed blocks: `ResponsesReasoningOutput`,
`ResponsesMessageOutput`, `ResponsesFunctionCallOutput`,
`ResponsesCustomToolCallOutput`, `ResponsesToolSearchCallOutput`, and
`ResponsesWebSearchCallOutput`. A block type the SDK does not model parses as
`ResponsesUnknownOutput` with its fields kept. Reply to tool calls by appending
the output blocks (as dicts) and a result item to `input`:
`function_call_output`, `custom_tool_call_output`
(`ResponsesInputCustomToolCallOutput`), or `tool_search_output`
(`ResponsesInputToolSearchOutput`). A `web_search_call` block can go back the
same way, or as a `ResponsesInputWebSearchCall`.
