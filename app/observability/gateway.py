"""Bounded OTLP/protobuf privacy boundary; this process never creates an OTEL runtime.

Only this gateway possesses the Collector credential. Bare SpanLink identities survive
asynchronous dispatch/retry, while link metadata and metric exemplars cannot cross it.
Every field is projected into the application vocabulary before the Collector's
independent filter: possessing an SDK token never permits exporting arbitrary text.
"""

import asyncio
import hmac
import math
import re
from contextlib import suppress
from pathlib import Path
from uuid import UUID

import httpx2 as httpx
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
    ExportMetricsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)

from app.observability.core import SERVICES
from app.observability.metrics import METRICS
from app.observability.privacy import OPERATIONS, UUID_ATTRIBUTES, safe_attributes

MAX_BODY_BYTES = 1024 * 1024
MAX_BODY_CHUNKS = 128
MAX_RECORDS = 256
MAX_RESOURCES = 64
MAX_SCOPES = 64
MAX_LINKS = 16
MAX_CONCURRENT = 4
TIMEOUT_SECONDS = 2
PROTOBUF = b"application/x-protobuf"
PATHS = {"/v1/traces", "/v1/metrics"}
MAX_NUMERIC = 10**18
MAX_COUNT = 10**12
MAX_BUCKETS = 128
METRIC_SPECS = {
    name: ("sum" if kind == "counter" else "histogram", unit)
    for name, kind, unit in METRICS.values()
}
# Observable gauges registered by Runtime.register_gauge have the SDK's empty unit.
METRIC_SPECS.update(
    {
        "docmind.ledger.cost_micro_cny": ("gauge", ""),
        "docmind.ledger.calls": ("gauge", ""),
        "docmind.ledger.snapshot_age": ("gauge", ""),
        "docmind.ledger.snapshot_success": ("gauge", ""),
    }
)


class InvalidPayload(Exception):
    """Intentionally carries no source text or parser exception."""


def _identifier(value, length, *, optional=False):
    return (optional and not value) or (len(value) == length and any(value))


def _uuid(value):
    if type(value) is not str:
        return None
    try:
        parsed = UUID(value)
        return parsed if parsed.int and str(parsed) == value else None
    except ValueError:
        return None


def _primitives(attributes):
    values, duplicated, seen = {}, set(), set()
    for attribute in attributes:
        key = attribute.key
        if key in seen:
            duplicated.add(key)
        seen.add(key)
        kind = attribute.value.WhichOneof("value")
        if len(key) <= 64 and kind in {"string_value", "int_value", "bool_value", "double_value"}:
            values[key] = getattr(attribute.value, kind)
    for key in duplicated:
        values.pop(key, None)
    return values


def _attributes(attributes, *, metric=False):
    values = _primitives(attributes)
    if not metric:
        for key in UUID_ATTRIBUTES:
            if key in values:
                values[key] = _uuid(values[key])
    result = safe_attributes(values, metric=metric)
    if not metric:
        for key in ("organization_ref", "principal_ref", "knowledge_base_ref"):
            value = values.get(key)
            if type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value):
                result[key] = value
    return result


def _write_attributes(target, values):
    for key, value in values.items():
        item = target.add(key=key)
        field = {str: "string_value", int: "int_value", bool: "bool_value"}.get(type(value))
        if field is None:
            raise InvalidPayload
        setattr(item.value, field, value)


def _resource(source, target):
    values = _primitives(source.attributes)
    service = values.get("service.name")
    if type(service) is not str or service not in SERVICES:
        return False
    result = {
        "service.name": service,
        "service.version": "0.23.0",
        "deployment.environment.name": "local",
    }
    instance = _uuid(values.get("service.instance.id"))
    if instance is not None:
        result["service.instance.id"] = str(instance)
    _write_attributes(target.attributes, result)
    return True


def _scope(target):
    target.name, target.version = "docmind", "0.23.0"


def _sanitize_traces(payload):
    if len(payload.resource_spans) > MAX_RESOURCES:
        raise InvalidPayload
    scopes = records = 0
    for resource in payload.resource_spans:
        scopes += len(resource.scope_spans)
        if scopes > MAX_SCOPES:
            raise InvalidPayload
        for scope in resource.scope_spans:
            records += len(scope.spans)
            if records > MAX_RECORDS:
                raise InvalidPayload
            for span in scope.spans:
                if not (
                    _identifier(span.trace_id, 16)
                    and _identifier(span.span_id, 8)
                    and _identifier(span.parent_span_id, 8, optional=True)
                    and len(span.links) <= MAX_LINKS
                ):
                    raise InvalidPayload
                for link in span.links:
                    if not (_identifier(link.trace_id, 16) and _identifier(link.span_id, 8)):
                        raise InvalidPayload
    clean = ExportTraceServiceRequest()
    for resource in payload.resource_spans:
        # Reject an unknown source without relabeling its data as a trusted service.
        cleaned_resource = clean.resource_spans.add()
        if not _resource(resource.resource, cleaned_resource.resource):
            del clean.resource_spans[-1]
            continue
        for scope in resource.scope_spans:
            cleaned_scope = cleaned_resource.scope_spans.add()
            _scope(cleaned_scope.scope)
            for span in scope.spans:
                attributes = _attributes(span.attributes)
                operation = attributes.get("operation")
                if operation not in OPERATIONS:
                    operation = "docmind.operation"
                if (
                    span.start_time_unix_nano > 2**63 - 1
                    or span.end_time_unix_nano > 2**63 - 1
                    or span.end_time_unix_nano < span.start_time_unix_nano
                ):
                    raise InvalidPayload
                cleaned_span = cleaned_scope.spans.add(
                    trace_id=span.trace_id,
                    span_id=span.span_id,
                    parent_span_id=span.parent_span_id,
                    name=operation,
                    kind=span.kind if 0 <= span.kind <= 5 else 0,
                    start_time_unix_nano=span.start_time_unix_nano,
                    end_time_unix_nano=span.end_time_unix_nano,
                    flags=span.flags & 1,
                )
                _write_attributes(cleaned_span.attributes, attributes)
                cleaned_span.status.code = span.status.code if span.status.code in (0, 1, 2) else 0
                for link in span.links:
                    cleaned_span.links.add(
                        trace_id=link.trace_id, span_id=link.span_id, flags=link.flags & 1
                    )
    return clean


def _sanitize_metrics(payload):
    if len(payload.resource_metrics) > MAX_RESOURCES:
        raise InvalidPayload
    scopes = records = metrics = 0
    for resource in payload.resource_metrics:
        scopes += len(resource.scope_metrics)
        if scopes > MAX_SCOPES:
            raise InvalidPayload
        for scope in resource.scope_metrics:
            metrics += len(scope.metrics)
            if metrics > MAX_RECORDS:
                raise InvalidPayload
            for metric in scope.metrics:
                kind = metric.WhichOneof("data")
                if kind is None:
                    continue
                points = getattr(metric, kind).data_points
                records += len(points)
                if records > MAX_RECORDS:
                    raise InvalidPayload
    clean = ExportMetricsServiceRequest()
    for resource in payload.resource_metrics:
        cleaned_resource = clean.resource_metrics.add()
        if not _resource(resource.resource, cleaned_resource.resource):
            del clean.resource_metrics[-1]
            continue
        for scope in resource.scope_metrics:
            cleaned_scope = cleaned_resource.scope_metrics.add()
            _scope(cleaned_scope.scope)
            for metric in scope.metrics:
                spec = METRIC_SPECS.get(metric.name)
                kind = metric.WhichOneof("data")
                if spec is None or kind != spec[0]:
                    continue
                source = getattr(metric, kind)
                if kind in {"sum", "histogram"} and source.aggregation_temporality != 2:
                    raise InvalidPayload
                if kind == "sum" and not source.is_monotonic:
                    raise InvalidPayload
                cleaned_metric = cleaned_scope.metrics.add(name=metric.name, unit=spec[1])
                target = getattr(cleaned_metric, kind)
                if kind in {"sum", "histogram"}:
                    target.aggregation_temporality = 2
                if kind == "sum":
                    target.is_monotonic = True
                for point in source.data_points:
                    _point(point, target.data_points.add(), histogram=kind == "histogram")
    return clean


def _number(value):
    return math.isfinite(value) and 0 <= value <= MAX_NUMERIC


def _point(source, target, *, histogram):
    if (
        source.time_unix_nano > 2**63 - 1
        or source.start_time_unix_nano > source.time_unix_nano
        or source.flags & ~1
    ):
        raise InvalidPayload
    target.start_time_unix_nano = source.start_time_unix_nano
    target.time_unix_nano = source.time_unix_nano
    target.flags = source.flags & 1
    _write_attributes(target.attributes, _attributes(source.attributes, metric=True))
    if not histogram:
        field = source.WhichOneof("value")
        if field not in {"as_int", "as_double"} or not _number(getattr(source, field)):
            raise InvalidPayload
        setattr(target, field, getattr(source, field))
        return
    bounds, buckets = source.explicit_bounds, source.bucket_counts
    if (
        source.count > MAX_COUNT
        or len(bounds) > MAX_BUCKETS
        or len(buckets) > MAX_BUCKETS + 1
        or len(buckets) != len(bounds) + 1
        or any(not _number(value) for value in bounds)
        or any(a >= b for a, b in zip(bounds, bounds[1:]))
        or sum(buckets) != source.count
        or any(value > MAX_COUNT for value in buckets)
    ):
        raise InvalidPayload
    target.count = source.count
    target.explicit_bounds.extend(bounds)
    target.bucket_counts.extend(buckets)
    for field in ("sum", "min", "max"):
        if source.HasField(field):
            value = getattr(source, field)
            if not _number(value):
                raise InvalidPayload
            setattr(target, field, value)
    if source.HasField("min") and source.HasField("max") and source.min > source.max:
        raise InvalidPayload
    if source.count == 0 and (
        (source.HasField("sum") and source.sum != 0)
        or source.HasField("min")
        or source.HasField("max")
    ):
        raise InvalidPayload
    if source.HasField("sum"):
        for field, less in (("min", True), ("max", False)):
            if source.HasField(field):
                boundary = getattr(source, field) * source.count
                outside = source.sum < boundary if less else source.sum > boundary
                if outside and not math.isclose(source.sum, boundary, rel_tol=1e-9):
                    raise InvalidPayload


def sanitize_payload(path, body):
    """Parse binary OTLP under fixed limits; never stringify input or parser errors."""
    message = ExportTraceServiceRequest() if path == "/v1/traces" else ExportMetricsServiceRequest()
    try:
        message.ParseFromString(body)
        message.DiscardUnknownFields()
        if path == "/v1/traces":
            message = _sanitize_traces(message)
        else:
            message = _sanitize_metrics(message)
        result = message.SerializeToString()
        if len(result) > MAX_BODY_BYTES:
            raise InvalidPayload
        return result
    except (DecodeError, ValueError, TypeError):
        raise InvalidPayload from None


def _token(settings, name):
    secret = getattr(settings, name, None)
    value = secret.get_secret_value() if secret is not None else ""
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value):
        raise ValueError("gateway_invalid_credentials")
    return value


class PrivacyGateway:
    def __init__(self, settings, *, transport=None):
        ingest = _token(settings, "observability_ingest_token")
        collector = _token(settings, "observability_collector_token")
        if hmac.compare_digest(ingest, collector):
            raise ValueError("gateway_requires_independent_credentials")
        upstream = settings.observability_gateway_upstream
        # Exact identities, never userinfo, arbitrary hosts, paths, queries, redirects,
        # environment proxies, or destinations selected by incoming request data.
        if upstream not in {
            "http://otel-collector:4318",
            "http://127.0.0.1:4318",
            "http://localhost:4318",
        }:
            raise ValueError("gateway_invalid_upstream")
        self._authorization = ("Bearer " + ingest).encode("ascii")
        self._collector_authorization = "Bearer " + collector
        self._upstream = upstream
        self._active = 0
        self._client = httpx.AsyncClient(
            transport=transport,
            trust_env=False,
            follow_redirects=False,
            timeout=TIMEOUT_SECONDS,
            limits=httpx.Limits(max_connections=MAX_CONCURRENT, max_keepalive_connections=4),
        )

    async def aclose(self):
        await self._client.aclose()

    async def __call__(self, scope, receive, send):
        if scope["type"] == "lifespan":
            while True:
                event = await receive()
                if event["type"] == "lifespan.startup":
                    await send({"type": "lifespan.startup.complete"})
                elif event["type"] == "lifespan.shutdown":
                    await self.aclose()
                    await send({"type": "lifespan.shutdown.complete"})
                    return
        if scope["type"] != "http":
            return
        path = scope.get("path", "")
        if path == "/health" and scope.get("method") == "GET":
            await self._reply(send, 200, b"alive")
            return
        if path not in PATHS:
            await self._reply(send, 404, b"not_found")
            return
        if scope.get("method") != "POST":
            await self._reply(send, 405, b"method_not_allowed")
            return
        headers = scope.get("headers", [])
        authorization = [v for k, v in headers if k.lower() == b"authorization"]
        if len(authorization) != 1 or not hmac.compare_digest(
            authorization[0], self._authorization
        ):
            await self._reply(send, 401, b"unauthorized")
            return
        content_type = [v for k, v in headers if k.lower() == b"content-type"]
        encodings = [v for k, v in headers if k.lower() == b"content-encoding"]
        if content_type != [PROTOBUF] or encodings:
            await self._reply(send, 415, b"protobuf_required")
            return
        if scope.get("query_string"):
            await self._reply(send, 400, b"invalid_request")
            return
        lengths = [v for k, v in headers if k.lower() == b"content-length"]
        if lengths and (
            len(lengths) != 1
            or not re.fullmatch(rb"[0-9]{1,10}", lengths[0])
            or int(lengths[0]) > MAX_BODY_BYTES
        ):
            await self._reply(send, 413, b"payload_limit")
            return
        # No waiting queue: acquire synchronously before reading a body. Within the
        # single ASGI event loop this counter changes atomically between awaits.
        if self._active >= MAX_CONCURRENT:
            await self._reply(send, 429, b"gateway_busy")
            return
        self._active += 1
        try:
            try:
                async with asyncio.timeout(TIMEOUT_SECONDS):
                    body = bytearray()
                    for _ in range(MAX_BODY_CHUNKS):
                        event = await receive()
                        if event["type"] != "http.request":
                            raise InvalidPayload
                        chunk = event.get("body", b"")
                        if len(body) + len(chunk) > MAX_BODY_BYTES:
                            await self._reply(send, 413, b"payload_limit")
                            return
                        body.extend(chunk)
                        if not event.get("more_body", False):
                            break
                    else:
                        await self._reply(send, 413, b"payload_limit")
                        return
                payload = sanitize_payload(path, body)
            except TimeoutError:
                await self._reply(send, 408, b"request_timeout")
                return
            except InvalidPayload:
                await self._reply(send, 400, b"invalid_payload")
                return
            result = await self._forward(path, payload)
            await self._reply(send, result[0], result[1], protobuf=result[0] == 200)
        except Exception:
            # Never log exception text, request bodies, headers, or target URLs.
            await self._reply(send, 502, b"collector_unavailable")
        finally:
            self._active -= 1

    async def _forward(self, path, payload):
        try:
            async with asyncio.timeout(TIMEOUT_SECONDS):
                async with self._client.stream(
                    "POST",
                    self._upstream + path,
                    content=payload,
                    headers={
                        "Authorization": self._collector_authorization,
                        "Content-Type": PROTOBUF.decode("ascii"),
                        "Accept-Encoding": "identity",
                    },
                ) as response:
                    if not 200 <= response.status_code < 300 or response.headers.get(
                        "content-encoding"
                    ):
                        return 502, b"collector_unavailable"
                    body = bytearray()
                    chunks = 0
                    async for chunk in response.aiter_bytes():
                        chunks += 1
                        if chunks > MAX_BODY_CHUNKS or len(body) + len(chunk) > MAX_BODY_BYTES:
                            return 502, b"collector_unavailable"
                        body.extend(chunk)
                    cls = (
                        ExportTraceServiceResponse
                        if path == "/v1/traces"
                        else ExportMetricsServiceResponse
                    )
                    received, clean = cls(), cls()
                    received.ParseFromString(body)
                    field = "rejected_spans" if path == "/v1/traces" else "rejected_data_points"
                    rejected = getattr(received.partial_success, field)
                    if rejected < 0:
                        return 502, b"collector_unavailable"
                    if rejected:
                        setattr(clean.partial_success, field, rejected)
                        clean.partial_success.error_message = "collector_rejected_records"
                    return 200, clean.SerializeToString()
        except Exception:
            return 502, b"collector_unavailable"

    @staticmethod
    async def _reply(send, status, body, *, protobuf=False):
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", PROTOBUF if protobuf else b"text/plain; charset=utf-8"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    (b"cache-control", b"no-store"),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})


def create_gateway(settings, *, transport=None):
    return PrivacyGateway(settings, transport=transport)


def collector_token_from_file():
    """Private credential has one fixed, read-only Compose mount; never a .env key."""
    with Path("/run/secrets/otel-collector-token").open("rb") as source:
        token = source.read(257)
    if len(token) > 256:
        raise ValueError("gateway_invalid_credentials")
    try:
        value = token.rstrip(b"\r\n").decode("ascii")
    except UnicodeDecodeError:
        raise ValueError("gateway_invalid_credentials") from None
    if not re.fullmatch(r"[A-Za-z0-9_-]{32,256}", value):
        raise ValueError("gateway_invalid_credentials")
    return value


def main():
    import sys

    import uvicorn
    from pydantic import SecretStr

    from app.config import Settings
    from app.observability.logging import release_logging, retain_logging

    try:
        settings = Settings(
            _env_file=None,
            observability_enabled=False,
            observability_collector_token=SecretStr(collector_token_from_file()),
        )
        retain_logging(
            settings.observability_log_dir,
            max_bytes=settings.observability_log_max_bytes,
            backups=settings.observability_log_backups,
        )
        app = create_gateway(settings)
    except Exception:
        # No pydantic values, URLs, exception chains, or process environment in errors.
        sys.stderr.write("gateway_configuration_invalid\n")
        raise SystemExit(1) from None
    try:
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=4318,
            access_log=False,
            log_level="warning",
            log_config=None,
            limit_concurrency=32,
            timeout_keep_alive=2,
        )
    finally:
        with suppress(Exception):
            release_logging()


if __name__ == "__main__":
    main()
