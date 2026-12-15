"""Bounded closed-loop diagnostic load; no retries, login, persistence or paid policy.

The caller owns authorization and approves its finite request plan. This layer
never retains request/response content, credentials, provider IDs or exception
messages. It borrows the lesson 21 protocol state machine, including cache-hit
receipt validation, so a draft or an HTTP 200 error cannot count as a final answer.
"""

import asyncio
import json
import math
import random
import re
from dataclasses import dataclass
from time import perf_counter
from urllib.parse import urlsplit
from uuid import UUID

import httpx2
from pydantic import ValidationError

from app.retrieval.models import RetrievalResponse
from scripts.stream_answer import AnswerStream, ClientError, Frame, SSEDecoder, unique_json

ENDPOINTS = frozenset({"/api/v1/answers", "/api/v1/answers/stream", "/api/v1/retrieval/search"})
TIMINGS = (
    "headers_seconds",
    "first_event_seconds",
    "first_draft_seconds",
    "final_seconds",
    "total_seconds",
)
OUTCOMES = ("success", "rejected", "business_error", "protocol_error", "transport_error", "timeout")
MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 8 * 1024
MAX_SSE_FRAMES = 10000
LABEL = re.compile(r"[A-Za-z0-9_-]{1,64}\Z", re.ASCII)
# Deliberately closed public diagnostics: arbitrary server-provided code strings
# are content, even if their characters happen to look like identifiers.
ADMISSION_CODES = frozenset(
    {"generation_busy", "retrieval_busy", "resource_capacity_exceeded", "cache_fill_busy"}
)
KNOWN_ERROR_CODES = ADMISSION_CODES | frozenset(
    {
        "auth_invalid_token",
        "auth_expired",
        "auth_unavailable",
        "access_context_required",
        "local_identity_required",
        "identity_not_provisioned",
        "organization_access_denied",
        "organization_selection_required",
        "organization_admin_required",
        "invalid_scope_selector",
        "untrusted_identity_header",
        "knowledge_base_not_found",
        "knowledge_base_write_forbidden",
        "document_not_found",
        "scope_store_unavailable",
        "invalid_request",
        "budget_exceeded",
        "generation_not_configured",
        "retrieval_not_configured",
        "generation_transport",
        "generation_stream_incomplete",
        "generation_stream_protocol",
        "generation_response_size",
        "generation_provider_response",
        "generation_invalid_output",
        "generation_invalid_citation",
        "generation_finish_rejected",
        "generation_receipt_invalid",
        "support_invalid_output",
        "generation_storage_unavailable",
        "generation_input_budget",
        "generation_input_too_long",
        "generation_profile_changed",
        "resource_rate_limited",
        "resource_unavailable",
        "resource_state_corrupt",
        "resource_control_unavailable",
        "resource_lease_lost",
        "resource_authority_lost",
        "cache_corrupt",
        "cache_lease_lost",
        "cache_fill_lost",
        "stream_access_changed",
        "stream_failed",
        "stream_cancelled",
        "stream_timeout",
        "stream_first_content_timeout",
        "stream_slow_consumer",
    }
)


@dataclass(frozen=True)
class LoadPlan:
    base_url: str
    endpoint: str
    request_count: int
    concurrency: int
    deadline_seconds: float
    seed: int = 0

    def __post_init__(self):
        try:
            url = urlsplit(self.base_url)
            port = url.port
        except ValueError:
            raise ValueError("Invalid local benchmark origin") from None
        if (
            url.scheme not in {"http", "https"}
            or url.hostname not in {"127.0.0.1", "::1"}
            or url.username is not None
            or url.password is not None
            or url.path not in {"", "/"}
            or url.query
            or url.fragment
            or any(c.isspace() for c in self.base_url)
            or (port is not None and not 1 <= port <= 65535)
        ):
            raise ValueError("Benchmark origin must be a literal loopback origin")
        if self.endpoint not in ENDPOINTS:
            raise ValueError("Benchmark endpoint is not approved")
        if type(self.request_count) is not int or not 1 <= self.request_count <= 10000:
            raise ValueError("request_count must be between 1 and 10000")
        if type(self.concurrency) is not int or not 1 <= self.concurrency <= 128:
            raise ValueError("concurrency must be between 1 and 128")
        if (
            type(self.deadline_seconds) not in {int, float}
            or not math.isfinite(self.deadline_seconds)
            or not 0 < self.deadline_seconds <= 600
        ):
            raise ValueError("deadline_seconds must be finite and between 0 and 600")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed must be an unsigned 32-bit integer")


@dataclass(frozen=True)
class RequestSpec:
    """label is a caller-selected non-sensitive corpus ID; body is never exported."""

    label: str
    body: dict

    def __post_init__(self):
        if not isinstance(self.label, str) or not LABEL.fullmatch(self.label):
            raise ValueError("Request label must be a short non-sensitive identifier")
        if not isinstance(self.body, dict):
            raise ValueError("Request body must be a JSON object")


def _validate_client(client):
    # HTTPX2 has no public proxy-inspection API. Fail closed on this pinned
    # client's settings and known transports rather than relying on environment.
    if not isinstance(client, httpx2.AsyncClient) or client._trust_env:
        raise ValueError("Use an AsyncClient with trust_env=False")
    if any(value is not None for value in client._mounts.values()):
        raise ValueError("Benchmark clients cannot use proxy or transport mounts")
    transport = client._transport
    if type(transport) is httpx2.AsyncHTTPTransport:
        if type(transport._pool).__name__ != "AsyncConnectionPool":
            raise ValueError("Benchmark clients cannot use proxies")
    elif type(transport) not in {httpx2.MockTransport, httpx2.ASGITransport}:
        raise ValueError("Unknown benchmark client transport")


def _uuid(value):
    try:
        return str(UUID(value)) if isinstance(value, str) else None
    except ValueError:
        return None


def _identity(response, sample):
    sample["request_id"] = _uuid(response.headers.get("x-request-id"))
    trace = response.headers.get("x-trace-id", "")
    if re.fullmatch(r"[0-9a-f]{32}", trace) and int(trace, 16):
        sample["trace_id"] = trace


def _status_outcome(status, code=None):
    if status in {400, 401, 403, 404, 409, 413, 422, 429}:
        return "rejected"
    if status == 503 and code in ADMISSION_CODES:
        return "rejected"
    return "business_error" if status >= 400 else "protocol_error"


def _safe_error_code(candidate, status):
    return (
        candidate
        if isinstance(candidate, str) and candidate in KNOWN_ERROR_CODES
        else "http_" + str(status)
    )


async def _http_error_code(response, media):
    status = response.status_code
    fallback = "http_" + str(status)
    if (
        status < 400
        or media != "application/json"
        or response.headers.get("content-encoding", "identity").lower() != "identity"
    ):
        return fallback
    raw = bytearray()
    # A tiny hard cap applies even when Content-Length is missing or dishonest.
    # Encoded error bodies are not decoded, avoiding unbounded decompression.
    async for part in response.aiter_bytes(chunk_size=1024):
        if len(raw) + len(part) > MAX_ERROR_BODY_BYTES:
            return fallback
        raw.extend(part)
    try:
        value = unique_json(bytes(raw))
    except ClientError:
        return fallback
    error = value.get("error") if isinstance(value, dict) else None
    return _safe_error_code(error.get("code"), status) if isinstance(error, dict) else fallback


class _ClosingStream(httpx2.AsyncByteStream):
    """HTTPX also closes at iterator EOF; protect that close from cancellation."""

    def __init__(self, inner):
        self.inner = inner

    async def __aiter__(self):
        async for part in self.inner:
            yield part

    async def aclose(self):
        closing = asyncio.create_task(self.inner.aclose())
        try:
            await asyncio.shield(closing)
        except asyncio.CancelledError:
            await closing
            raise


def _answer_result(raw):
    """Use the exact same final/cache/request invariants as the SSE client."""
    if not isinstance(raw, dict):
        raise ClientError("Answer result must be an object")
    identifier = _uuid(raw.get("request_id"))
    if identifier is None:
        raise ClientError("Answer result has no valid request ID")
    state = AnswerStream()
    for sequence, event, fields in (
        (1, "accepted", {"draft_enabled": False}),
        (2, "final", {"result": raw}),
        (3, "done", {"outcome": "final"}),
    ):
        state.consume(
            Frame(
                event,
                str(sequence),
                json.dumps(
                    {
                        "schema_version": "1",
                        "request_id": identifier,
                        "sequence": sequence,
                        **fields,
                    }
                ),
            )
        )
    state.finish()
    return state.result


def _usage(result, sample):
    sample["result_status"] = result.status
    retrieval = result.retrieval if hasattr(result, "retrieval") else result
    if sample["request_id"] is not None and sample["request_id"] != str(result.request_id):
        raise ClientError("Header and result request IDs differ")
    sample["request_id"] = str(result.request_id)
    receipts = [getattr(result, name, None) for name in ("generation", "verification")]
    receipts = [receipt for receipt in receipts if receipt is not None]
    rewrite = retrieval.query_rewrite
    # Retrieval's aggregate already includes rewrite/rerank input tokens and
    # calls; only rewrite output is separate. Historical cache provenance is
    # intentionally never included in current request usage.
    counts = [retrieval.model_requests, retrieval.model_input_tokens]
    counts.extend(
        number
        for receipt in receipts
        for number in (receipt.model_requests, receipt.input_tokens, receipt.output_tokens)
    )
    if rewrite:
        counts.append(rewrite.output_tokens)
    if any(type(number) is not int or number < 0 for number in counts):
        raise ClientError("Negative or non-integer usage")
    calls = retrieval.model_requests + sum(r.model_requests for r in receipts)
    cache = getattr(result, "cache", None)
    if cache and cache.new_model_requests is not None and cache.new_model_requests != calls:
        raise ClientError("Current model calls contradict cache metadata")
    sample.update(
        {
            "cache_state": cache.state if cache else None,
            "new_model_requests": calls,
            "input_tokens": retrieval.model_input_tokens + sum(r.input_tokens for r in receipts),
            "output_tokens": sum(r.output_tokens for r in receipts)
            + (rewrite.output_tokens if rewrite else 0),
            "cost_micro_cny": None,  # Public API has no settled cost receipt.
        }
    )


async def _read_response(response, sample, started, endpoint):
    media = response.headers.get("content-type", "").split(";")[0].strip().lower()
    if response.status_code != 200:
        code = await _http_error_code(response, media)
        sample["outcome"] = _status_outcome(response.status_code, code)
        sample["error_code"] = code
        return
    if endpoint.endswith("/stream"):
        if media != "text/event-stream":
            raise ClientError("Unexpected SSE content type")
        decoder = SSEDecoder(max_bytes=MAX_BODY_BYTES, max_frames=MAX_SSE_FRAMES)
        state = AnswerStream()
        async for part in response.aiter_bytes():
            for frame in decoder.feed(part):
                state.consume(frame)
                elapsed = perf_counter() - started
                if sample["first_event_seconds"] is None:
                    sample["first_event_seconds"] = elapsed
                if frame.event == "draft_delta" and sample["first_draft_seconds"] is None:
                    sample["first_draft_seconds"] = elapsed
                if frame.event == "final":
                    sample["final_seconds"] = elapsed
        decoder.finish()
        state.finish()
        if sample["request_id"] is not None and sample["request_id"] != state.request_id:
            raise ClientError("Header and SSE request IDs differ")
        sample["request_id"] = state.request_id
        if state.error:
            status = state.error["original_status"]
            code = _safe_error_code(state.error["code"], status)
            sample["outcome"] = _status_outcome(status, code)
            sample["error_code"] = code
            return
        result = state.result
    else:
        if media != "application/json":
            raise ClientError("Unexpected JSON content type")
        raw = bytearray()
        async for part in response.aiter_bytes():
            raw.extend(part)
            if len(raw) > MAX_BODY_BYTES:
                raise ClientError("Response body is too large")
        value = unique_json(bytes(raw))
        if endpoint == "/api/v1/answers":
            result = _answer_result(value)
        else:
            result = RetrievalResponse.model_validate_json(json.dumps(value), strict=True)
        sample["final_seconds"] = perf_counter() - started
    _usage(result, sample)
    sample["outcome"] = "success"


async def _request(client, plan, spec, index, window_started):
    started = perf_counter()
    sample = {
        "index": index,
        "label": spec.label,
        "outcome": "protocol_error",
        "http_status": None,
        "error_code": None,
        "request_id": None,
        "trace_id": None,
        "started_offset_seconds": started - window_started,
        **dict.fromkeys(TIMINGS),
    }
    try:
        async with asyncio.timeout(plan.deadline_seconds):
            async with client.stream(
                "POST",
                plan.base_url.rstrip("/") + plan.endpoint,
                json=spec.body,
                follow_redirects=False,
                timeout=plan.deadline_seconds,
                headers={
                    "Accept": "text/event-stream"
                    if plan.endpoint.endswith("/stream")
                    else "application/json"
                },
            ) as response:
                response.stream = _ClosingStream(response.stream)
                try:
                    sample["headers_seconds"] = perf_counter() - started
                    sample["http_status"] = response.status_code
                    _identity(response, sample)
                    await _read_response(response, sample, started, plan.endpoint)
                finally:
                    # Includes early rejection and parse failures. At normal EOF,
                    # HTTPX has already awaited the same protected transport close.
                    await response.aclose()
    except (TimeoutError, httpx2.TimeoutException):
        sample.update(outcome="timeout", error_code="request_deadline")
    except httpx2.RequestError:
        sample.update(outcome="transport_error", error_code="http_transport")
    except (ClientError, ValidationError, ValueError, TypeError, KeyError):
        sample.update(outcome="protocol_error", error_code="invalid_response")
    finally:
        sample["total_seconds"] = perf_counter() - started
    return sample


def _distribution(values):
    ordered = sorted(values)
    n = len(ordered)
    return {
        "n": n,
        "min": ordered[0] if n else None,
        "max": ordered[-1] if n else None,
        "mean": sum(ordered) / n if n else None,
        **{
            name: ordered[(percent * n + 99) // 100 - 1] if n else None
            for name, percent in (("p50", 50), ("p95", 95), ("p99", 99))
        },
        "p99_sample_warning": n < 100,
    }


def summarize(samples, window_seconds):
    """Nearest rank: sorted[ceil(p*n)-1]; empty percentiles are null, never zero."""
    if (
        type(window_seconds) not in {int, float}
        or not math.isfinite(window_seconds)
        or window_seconds < 0
    ):
        raise ValueError("window_seconds must be finite and nonnegative")
    counts = {outcome: sum(row["outcome"] == outcome for row in samples) for outcome in OUTCOMES}
    return {
        "completed": len(samples),
        "outcomes": counts,
        "window_seconds": window_seconds,
        "success_throughput_per_second": counts["success"] / window_seconds
        if window_seconds > 0
        else None,
        "latency_seconds": {
            "all_completed": {
                field: _distribution([row[field] for row in samples if row.get(field) is not None])
                for field in TIMINGS
            },
            "success_only": {
                field: _distribution(
                    [
                        row[field]
                        for row in samples
                        if row["outcome"] == "success" and row.get(field) is not None
                    ]
                )
                for field in TIMINGS
            },
        },
        "percentile_method": "exact nearest rank: sorted[ceil(p*n)-1]",
        "percentile_limit": "n<100 flags sparse p99; even n>=100 is no stability guarantee",
    }


async def run_load(plan: LoadPlan, requests: list[RequestSpec], *, client: httpx2.AsyncClient):
    """Borrow a caller-owned authenticated client; send a fixed seeded sequence.

    A worker sends its next request only after the previous response closes.
    This is closed-loop and subject to coordinated omission, not an arrival-rate
    capacity test. The global window includes worker startup, all response close
    operations and timeout cancellation cleanup. External cancellation propagates
    after every worker has been cancelled and awaited; it never retries requests.
    """
    _validate_client(client)
    if not requests or len(requests) > 10000:
        raise ValueError("Provide between 1 and 10000 request specifications")
    copied = []
    for spec in requests:
        raw = json.dumps(spec.body, allow_nan=False)
        if len(raw.encode()) > MAX_BODY_BYTES:
            raise ValueError("Request body is too large")
        copied.append(RequestSpec(spec.label, json.loads(raw)))
    rng = random.Random(plan.seed)
    sequence = [rng.randrange(len(copied)) for _ in range(plan.request_count)]
    samples, cursor = [None] * plan.request_count, 0
    window_started = perf_counter()

    async def worker():
        nonlocal cursor
        while cursor < plan.request_count:
            index, cursor = cursor, cursor + 1
            samples[index] = await _request(
                client, plan, copied[sequence[index]], index, window_started
            )

    tasks = [
        asyncio.create_task(worker()) for _ in range(min(plan.concurrency, plan.request_count))
    ]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    window_seconds = perf_counter() - window_started
    return {
        "schema_version": 1,
        "model": "bounded_closed_loop",
        "coordinated_omission": True,
        "arrival_rate_capacity_claim": False,
        "headers_timing_definition": "response headers received, not socket-level first byte",
        "final_timing_definition": "validated final event observed; success requires done and EOF",
        "plan": {
            "base_url": plan.base_url.rstrip("/"),
            "endpoint": plan.endpoint,
            "request_count": plan.request_count,
            "concurrency": plan.concurrency,
            "deadline_seconds": plan.deadline_seconds,
            "seed": plan.seed,
        },
        "sequence": sequence,
        "summary": summarize(samples, window_seconds),
        "samples": samples,
    }
