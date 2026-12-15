"""Real OTLP protobuf exercises the independent binary privacy boundary."""

import asyncio
import io
from types import SimpleNamespace
from uuid import UUID

import httpx2 as httpx
import pytest
from opentelemetry.proto.collector.metrics.v1.metrics_service_pb2 import (
    ExportMetricsServiceRequest,
    ExportMetricsServiceResponse,
)
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from pydantic import SecretStr

from app.observability.gateway import (
    MAX_BODY_BYTES,
    MAX_BODY_CHUNKS,
    collector_token_from_file,
    create_gateway,
    sanitize_payload,
)
from app.observability.metrics import METRICS
from app.observability.privacy import ENUM_ATTRIBUTES, template_code_sha

INGEST = "a" * 48
COLLECTOR = "b" * 48
CANARY = "private-body-token-url?secret=do-not-export"
TRACE = b"t" * 16
SPAN = b"s" * 8
INSTANCE = "b380ba9a-5cb0-423b-af7c-eded3617e129"


def settings(**overrides):
    values = {
        "observability_ingest_token": SecretStr(INGEST),
        "observability_collector_token": SecretStr(COLLECTOR),
        "observability_gateway_upstream": "http://otel-collector:4318",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def traces():
    payload = ExportTraceServiceRequest()
    resource = payload.resource_spans.add()
    resource.resource.attributes.add(key="service.name").value.string_value = "docmind-api"
    resource.resource.attributes.add(key="service.instance.id").value.string_value = INSTANCE
    span = resource.scope_spans.add().spans.add(
        trace_id=TRACE, span_id=SPAN, parent_span_id=b"p" * 8, name="ingestion.execute"
    )
    for identifier in (b"l" * 8, b"r" * 8):
        link = span.links.add(
            trace_id=b"k" * 16,
            span_id=identifier,
            trace_state=CANARY,
            dropped_attributes_count=33,
            flags=0xFFFFFFFF,
        )
        link.attributes.add(key=CANARY).value.string_value = CANARY
    return payload


async def invoke(app, body=b"", *, path="/v1/traces", headers=None, chunks=None, query=b""):
    if headers is None:
        headers = [
            (b"authorization", f"Bearer {INGEST}".encode()),
            (b"content-type", b"application/x-protobuf"),
        ]
    if chunks is None:
        chunks = [body]
    events = [
        {"type": "http.request", "body": chunk, "more_body": index < len(chunks) - 1}
        for index, chunk in enumerate(chunks)
    ]
    result = []

    async def receive():
        return events.pop(0)

    async def send(event):
        result.append(event)

    await app(
        {"type": "http", "method": "POST", "path": path, "query_string": query, "headers": headers},
        receive,
        send,
    )
    return result[0]["status"], result[1]["body"], result[0]["headers"]


def run(coro):
    return asyncio.run(coro)


def gateway(handler=None):
    if handler is None:

        def handler(request):
            return httpx.Response(200, content=b"")

    return create_gateway(settings(), transport=httpx.MockTransport(handler))


def test_gateway_preserves_bare_retry_and_dispatch_links_and_rotates_credentials(caplog):
    captured = []

    def handler(request):
        captured.append(request)
        return httpx.Response(200, content=b"")

    app = gateway(handler)
    status, body, _ = run(invoke(app, traces().SerializeToString()))
    assert status == 200 and body == b""
    assert len(captured) == 1
    request = captured[0]
    assert request.headers["authorization"] == "Bearer " + COLLECTOR
    assert INGEST.encode() not in request.content
    assert CANARY.encode() not in request.content
    decoded = ExportTraceServiceRequest.FromString(request.content)
    span = decoded.resource_spans[0].scope_spans[0].spans[0]
    assert span.parent_span_id == b"p" * 8
    assert [(x.trace_id, x.span_id) for x in span.links] == [
        (b"k" * 16, b"l" * 8),
        (b"k" * 16, b"r" * 8),
    ]
    for link in span.links:
        assert not link.attributes and not link.trace_state and not link.dropped_attributes_count
        assert link.flags == 1
    assert CANARY not in caplog.text and INGEST not in caplog.text and COLLECTOR not in caplog.text


@pytest.mark.parametrize(
    "field,value",
    [
        ("trace_id", b""),
        ("trace_id", b"x" * 15),
        ("trace_id", b"\0" * 16),
        ("span_id", b"x" * 9),
        ("span_id", b"\0" * 8),
        ("parent_span_id", b"x"),
    ],
)
def test_invalid_span_ids_rejected(field, value):
    payload = traces()
    setattr(payload.resource_spans[0].scope_spans[0].spans[0], field, value)
    assert run(invoke(gateway(), payload.SerializeToString()))[0] == 400


@pytest.mark.parametrize("field,value", [("trace_id", b"short"), ("span_id", b"\0" * 8)])
def test_invalid_link_ids_reject_without_silently_dropping_edges(field, value):
    payload = traces()
    setattr(payload.resource_spans[0].scope_spans[0].spans[0].links[0], field, value)
    assert run(invoke(gateway(), payload.SerializeToString()))[0] == 400


@pytest.mark.parametrize("kind", ["gauge", "sum", "histogram", "exponential_histogram"])
def test_all_metric_exemplars_removed(kind):
    payload = ExportMetricsServiceRequest()
    resource = payload.resource_metrics.add()
    resource.resource.attributes.add(key="service.name").value.string_value = "docmind-api"
    name = {"gauge": "docmind.ledger.calls", "sum": "docmind.http.requests"}.get(
        kind, "docmind.http.duration"
    )
    metric = resource.scope_metrics.add().metrics.add(name=name)
    point = getattr(metric, kind).data_points.add()
    if kind == "sum":
        metric.sum.aggregation_temporality = 2
        metric.sum.is_monotonic = True
    elif kind == "histogram":
        metric.histogram.aggregation_temporality = 2
        point.bucket_counts.append(0)
    if kind in {"gauge", "sum"}:
        point.as_int = 0
    example = point.exemplars.add(trace_id=TRACE, span_id=SPAN)
    example.filtered_attributes.add(key=CANARY).value.string_value = CANARY
    captured = []

    def handler(request):
        captured.append(request.content)
        return httpx.Response(200, content=b"")

    assert run(invoke(gateway(handler), payload.SerializeToString(), path="/v1/metrics"))[0] == 200
    assert CANARY.encode() not in captured[0]
    result = ExportMetricsServiceRequest.FromString(captured[0])
    if kind == "exponential_histogram":
        assert not result.resource_metrics[0].scope_metrics[0].metrics
        return
    assert (
        not getattr(result.resource_metrics[0].scope_metrics[0].metrics[0], kind)
        .data_points[0]
        .exemplars
    )


@pytest.mark.parametrize(
    "headers,status",
    [
        ([], 401),
        ([(b"authorization", b"Bearer bad")], 401),
        ([(b"authorization", f"Bearer {INGEST}".encode())] * 2, 401),
        ([(b"authorization", f"Bearer {COLLECTOR}".encode())], 401),
        (
            [
                (b"authorization", f"Bearer {INGEST}".encode()),
                (b"content-type", b"application/json"),
            ],
            415,
        ),
        (
            [
                (b"authorization", f"Bearer {INGEST}".encode()),
                (b"content-type", b"application/x-protobuf"),
                (b"content-encoding", b"gzip"),
            ],
            415,
        ),
    ],
)
def test_strict_authorization_and_binary_transport(headers, status):
    assert run(invoke(gateway(), headers=headers))[0] == status


def test_malformed_oversize_chunk_flood_and_query_denied(caplog):
    app = gateway()
    assert run(invoke(app, b"\xff" + CANARY.encode()))[0] == 400
    assert run(invoke(app, b"x" * (MAX_BODY_BYTES + 1)))[0] == 413
    assert run(invoke(app, chunks=[b""] * (MAX_BODY_CHUNKS + 1)))[0] == 413
    assert run(invoke(app, query=b"target=https://untrusted.invalid"))[0] == 400
    assert CANARY not in caplog.text


@pytest.mark.parametrize("limit", ["resource", "scope", "record", "link", "metric"])
def test_structural_limits(limit):
    if limit == "metric":
        payload = ExportMetricsServiceRequest()
        points = payload.resource_metrics.add().scope_metrics.add().metrics.add().gauge.data_points
        for _ in range(257):
            points.add()
        path = "/v1/metrics"
    else:
        payload = traces()
        path = "/v1/traces"
        if limit == "resource":
            for _ in range(64):
                payload.resource_spans.add()
        elif limit == "scope":
            for _ in range(64):
                payload.resource_spans[0].scope_spans.add()
        elif limit == "record":
            for _ in range(256):
                payload.resource_spans[0].scope_spans[0].spans.add(trace_id=TRACE, span_id=SPAN)
        elif limit == "link":
            for _ in range(15):
                payload.resource_spans[0].scope_spans[0].spans[0].links.add(
                    trace_id=TRACE, span_id=SPAN
                )
    assert run(invoke(gateway(), payload.SerializeToString(), path=path))[0] == 400


@pytest.mark.parametrize("upstream_status", [301, 307, 401, 500])
def test_upstream_errors_and_redirects_never_disclose_or_follow(upstream_status, caplog):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(
            upstream_status, content=CANARY.encode(), headers={"Location": CANARY}
        )

    status, body, headers = run(invoke(gateway(handler)))
    assert status == 502 and body == b"collector_unavailable"
    assert len(requests) == 1
    assert all(k != b"location" for k, _ in headers)
    assert CANARY not in caplog.text


def test_upstream_exception_is_fixed_safe_error(caplog):
    def handler(request):
        raise RuntimeError(CANARY)

    assert run(invoke(gateway(handler)))[:2] == (502, b"collector_unavailable")
    assert CANARY not in caplog.text


@pytest.mark.parametrize(
    "body,headers",
    [
        (b"x" * (MAX_BODY_BYTES + 1), {}),
        (b"\xff" + CANARY.encode(), {}),
        (b"", {"Content-Encoding": "gzip"}),
    ],
    ids=["oversize", "malformed", "compressed"],
)
def test_upstream_ack_is_bounded_binary_and_never_echoed(body, headers):
    app = gateway(lambda request: httpx.Response(200, content=body, headers=headers))
    assert run(invoke(app))[:2] == (502, b"collector_unavailable")


@pytest.mark.parametrize(
    "lengths",
    [
        [b"1048577"],
        [b"no"],
        [b"1", b"1"],
        [b"-1"],
        [b"1" * 100],
    ],
)
def test_content_length_is_bounded_and_unambiguous(lengths):
    headers = [
        (b"authorization", f"Bearer {INGEST}".encode()),
        (b"content-type", b"application/x-protobuf"),
    ] + [(b"content-length", value) for value in lengths]
    assert run(invoke(gateway(), headers=headers))[0] == 413


def test_upstream_total_timeout_is_bounded_and_credential_not_in_response(monkeypatch):
    monkeypatch.setattr("app.observability.gateway.TIMEOUT_SECONDS", 0.01)

    async def handler(request):
        await asyncio.sleep(1)
        return httpx.Response(200)

    assert run(invoke(gateway(handler)))[:2] == (502, b"collector_unavailable")


def test_slow_body_timeout_releases_slot(monkeypatch):
    monkeypatch.setattr("app.observability.gateway.TIMEOUT_SECONDS", 0.01)

    async def exercise():
        app = gateway()
        result = []

        async def receive():
            await asyncio.sleep(1)

        async def send(event):
            result.append(event)

        await app(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/traces",
                "headers": [
                    (b"authorization", f"Bearer {INGEST}".encode()),
                    (b"content-type", b"application/x-protobuf"),
                ],
            },
            receive,
            send,
        )
        assert result[0]["status"] == 408 and app._active == 0

    run(exercise())


@pytest.mark.parametrize("path", ["/v1/traces", "/v1/metrics"])
def test_partial_success_preserves_rejection_count_without_collector_text(path):
    response = (
        ExportTraceServiceResponse() if path.endswith("traces") else ExportMetricsServiceResponse()
    )
    field = "rejected_spans" if path.endswith("traces") else "rejected_data_points"
    setattr(response.partial_success, field, 2)
    response.partial_success.error_message = CANARY
    app = gateway(lambda request: httpx.Response(200, content=response.SerializeToString()))
    status, body, _ = run(invoke(app, path=path))
    assert status == 200
    decoded = type(response).FromString(body)
    assert getattr(decoded.partial_success, field) == 2
    assert CANARY.encode() not in body
    assert decoded.partial_success.error_message == "collector_rejected_records"


def test_overflow_rejected_before_receiving_body_without_wait_queue():
    async def exercise():
        entered = 0
        all_entered = asyncio.Event()
        release = asyncio.Event()

        async def handler(request):
            nonlocal entered
            entered += 1
            if entered == 4:
                all_entered.set()
            await release.wait()
            return httpx.Response(200, content=b"")

        app = gateway(handler)
        tasks = [asyncio.create_task(invoke(app)) for _ in range(4)]
        await asyncio.wait_for(all_entered.wait(), 1)

        async def never_receive():
            raise AssertionError("overflow body must not be received")

        result = []

        async def send(event):
            result.append(event)

        await app(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/traces",
                "headers": [
                    (b"authorization", f"Bearer {INGEST}".encode()),
                    (b"content-type", b"application/x-protobuf"),
                ],
            },
            never_receive,
            send,
        )
        assert result[0]["status"] == 429 and entered == 4
        release.set()
        assert all(result[0] == 200 for result in await asyncio.gather(*tasks))
        assert app._active == 0
        await app.aclose()

    run(exercise())


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com",
        "http://otel-collector:4318/",
        "http://user:secret@otel-collector:4318",
        "http://otel-collector:4318?target=private",
        "http://127.0.0.1:1234",
    ],
)
def test_target_is_exact_internal_identity(url):
    with pytest.raises(ValueError, match="gateway_invalid_upstream"):
        create_gateway(settings(observability_gateway_upstream=url))


def test_credentials_are_independent_and_never_echoed():
    with pytest.raises(ValueError, match="gateway_requires_independent_credentials"):
        create_gateway(settings(observability_collector_token=SecretStr(INGEST)))
    with pytest.raises(ValueError, match="gateway_invalid_credentials") as failure:
        create_gateway(settings(observability_collector_token=SecretStr(CANARY)))
    assert CANARY not in str(failure.value)


def attribute(target, key, value):
    target.add(key=key).value.string_value = value


def decoded_attributes(target):
    return {entry.key: getattr(entry.value, entry.value.WhichOneof("value")) for entry in target}


def metric_payload(name="docmind.http.requests", kind="sum"):
    request = ExportMetricsServiceRequest()
    resource = request.resource_metrics.add()
    attribute(resource.resource.attributes, "service.name", "docmind-api")
    attribute(resource.resource.attributes, "service.instance.id", INSTANCE)
    scope = resource.scope_metrics.add()
    metric = scope.metrics.add(name=name)
    data = getattr(metric, kind)
    if kind in {"sum", "histogram"}:
        data.aggregation_temporality = 2
    if kind == "sum":
        data.is_monotonic = True
    point = data.data_points.add(start_time_unix_nano=1, time_unix_nano=2)
    if kind in {"gauge", "sum"}:
        point.as_int = 3
    else:
        point.count = 2
        point.sum = 3
        point.min, point.max = 1, 2
        point.explicit_bounds.append(1.5)
        point.bucket_counts.extend([1, 1])
    return request, metric, point


def test_every_span_text_surface_rebuilt_including_allowed_key_values():
    payload = traces()
    resource = payload.resource_spans[0]
    attribute(resource.resource.attributes, "service.version", CANARY)
    attribute(resource.resource.attributes, "deployment.environment.name", CANARY)
    attribute(resource.resource.attributes, "raw_resource", CANARY)
    resource.schema_url = CANARY
    scope = resource.scope_spans[0]
    scope.schema_url = scope.scope.name = scope.scope.version = CANARY
    attribute(scope.scope.attributes, "outcome", CANARY)
    span = scope.spans[0]
    span.name = span.trace_state = span.status.message = CANARY
    span.events.add(name=CANARY).attributes.add(key="outcome").value.string_value = CANARY
    for key in ENUM_ATTRIBUTES:
        attribute(span.attributes, key, CANARY)
    for key in (
        "request_id",
        "organization_ref",
        "principal_ref",
        "knowledge_base_ref",
        "template_code_sha",
    ):
        attribute(span.attributes, key, CANARY)
    output = sanitize_payload("/v1/traces", payload.SerializeToString())
    assert CANARY.encode() not in output
    decoded = ExportTraceServiceRequest.FromString(output)
    cleaned_resource = decoded.resource_spans[0]
    assert decoded_attributes(cleaned_resource.resource.attributes) == {
        "service.name": "docmind-api",
        "service.version": "0.23.0",
        "deployment.environment.name": "local",
        "service.instance.id": INSTANCE,
    }
    cleaned_scope = cleaned_resource.scope_spans[0]
    assert cleaned_scope.scope.name == "docmind" and cleaned_scope.scope.version == "0.23.0"
    assert not cleaned_scope.scope.attributes and not cleaned_scope.schema_url
    clean = cleaned_scope.spans[0]
    assert clean.name == "docmind.operation" and not clean.attributes
    assert not clean.trace_state and not clean.status.message and not clean.events
    assert len(clean.links) == 2 and clean.parent_span_id == b"p" * 8


def test_valid_trace_uuid_digest_pseudonym_and_operation_survive_projection():
    payload = traces()
    span = payload.resource_spans[0].scope_spans[0].spans[0]
    values = {
        "operation": "ingestion.execute",
        "outcome": "ok",
        "request_id": str(UUID(INSTANCE)),
        "job_id": INSTANCE,
        "organization_ref": "a" * 64,
        "template_version": "grounded-answer-v2",
        "template_code_sha": template_code_sha(),
    }
    for key, value in values.items():
        attribute(span.attributes, key, value)
    decoded = ExportTraceServiceRequest.FromString(
        sanitize_payload("/v1/traces", payload.SerializeToString())
    )
    result = decoded.resource_spans[0].scope_spans[0].spans[0]
    assert result.name == "ingestion.execute" and decoded_attributes(result.attributes) == values


@pytest.mark.parametrize("service", [CANARY, "docmind-api?secret=x", "DOcmind-api"])
def test_unknown_resource_service_is_dropped_without_relabeling(service):
    payload = traces()
    payload.resource_spans[0].resource.attributes[0].value.string_value = service
    output = sanitize_payload("/v1/traces", payload.SerializeToString())
    assert not ExportTraceServiceRequest.FromString(output).resource_spans
    assert service.encode() not in output


@pytest.mark.parametrize("instance", [CANARY, INSTANCE.upper(), "0" * 36])
def test_invalid_resource_instance_is_omitted(instance):
    payload = traces()
    payload.resource_spans[0].resource.attributes[1].value.string_value = instance
    output = ExportTraceServiceRequest.FromString(
        sanitize_payload("/v1/traces", payload.SerializeToString())
    )
    assert "service.instance.id" not in decoded_attributes(
        output.resource_spans[0].resource.attributes
    )


def test_nested_and_duplicate_attributes_cannot_override_closed_values():
    payload = traces()
    attributes = payload.resource_spans[0].scope_spans[0].spans[0].attributes
    attribute(attributes, "operation", "ingestion.execute")
    attribute(attributes, "outcome", "ok")
    attribute(attributes, "outcome", CANARY)
    nested = attributes.add(key="model_alias").value.array_value.values.add()
    nested.string_value = CANARY
    attributes.add(key="provider").value.bytes_value = CANARY.encode()
    output = ExportTraceServiceRequest.FromString(
        sanitize_payload("/v1/traces", payload.SerializeToString())
    )
    assert decoded_attributes(output.resource_spans[0].scope_spans[0].spans[0].attributes) == {
        "operation": "ingestion.execute"
    }


def test_every_metric_text_surface_rebuilt_including_allowed_key_values():
    request, metric, point = metric_payload()
    resource = request.resource_metrics[0]
    attribute(resource.resource.attributes, "service.version", CANARY)
    attribute(resource.resource.attributes, "deployment.environment.name", CANARY)
    resource.schema_url = CANARY
    scope = resource.scope_metrics[0]
    scope.schema_url = scope.scope.name = scope.scope.version = CANARY
    attribute(scope.scope.attributes, "outcome", CANARY)
    metric.unit = metric.description = CANARY
    for key in ENUM_ATTRIBUTES:
        attribute(point.attributes, key, CANARY)
    attribute(point.attributes, "request_id", INSTANCE)
    output = sanitize_payload("/v1/metrics", request.SerializeToString())
    assert CANARY.encode() not in output and INSTANCE.encode() in output
    decoded = ExportMetricsServiceRequest.FromString(output)
    clean = decoded.resource_metrics[0].scope_metrics[0].metrics[0]
    assert clean.name == "docmind.http.requests" and clean.unit == "{request}"
    assert not clean.description and not clean.sum.data_points[0].attributes


@pytest.mark.parametrize(
    "name,kind,unit",
    [
        (name, "sum" if kind == "counter" else "histogram", unit)
        for name, kind, unit in METRICS.values()
    ]
    + [
        ("docmind.ledger.calls", "gauge", ""),
        ("docmind.ledger.cost_micro_cny", "gauge", ""),
        ("docmind.ledger.snapshot_success", "gauge", ""),
        ("docmind.ledger.snapshot_age", "gauge", ""),
    ],
)
def test_every_registered_metric_kind_and_unit_survives(name, kind, unit):
    request, metric, _ = metric_payload(name, kind)
    metric.unit = CANARY
    decoded = ExportMetricsServiceRequest.FromString(
        sanitize_payload("/v1/metrics", request.SerializeToString())
    )
    actual = decoded.resource_metrics[0].scope_metrics[0].metrics[0]
    assert actual.name == name and actual.WhichOneof("data") == kind and actual.unit == unit


@pytest.mark.parametrize(
    "name,kind",
    [
        (CANARY, "sum"),
        ("docmind.http.requests", "gauge"),
        ("docmind.http.requests", "histogram"),
        ("docmind.http.duration", "sum"),
    ],
)
def test_unknown_metric_names_and_mismatched_instruments_are_dropped(name, kind):
    request, _, _ = metric_payload(name, kind)
    output = sanitize_payload("/v1/metrics", request.SerializeToString())
    decoded = ExportMetricsServiceRequest.FromString(output)
    assert (
        not decoded.resource_metrics[0].scope_metrics[0].metrics and CANARY.encode() not in output
    )


@pytest.mark.parametrize(
    "value", [-1, float("inf"), float("nan"), 1e19], ids=["negative", "infinite", "nan", "overflow"]
)
def test_invalid_metric_numbers_are_rejected(value):
    request, _, point = metric_payload()
    point.as_double = value
    assert run(invoke(gateway(), request.SerializeToString(), path="/v1/metrics"))[0] == 400


@pytest.mark.parametrize(
    "defect",
    [
        "count",
        "buckets",
        "ordering",
        "nan_bound",
        "negative_sum",
        "max_buckets",
        "count_zero",
        "min_max",
        "sum_consistency",
        "temporality",
        "monotonic",
    ],
)
def test_histogram_and_counter_invariants_are_bounded(defect):
    request, metric, point = metric_payload("docmind.http.duration", "histogram")
    if defect == "count":
        point.count = 10**12 + 1
    elif defect == "buckets":
        point.bucket_counts[0] = 3
    elif defect == "ordering":
        point.explicit_bounds.extend([1])
        point.bucket_counts.append(0)
    elif defect == "nan_bound":
        point.explicit_bounds[0] = float("nan")
    elif defect == "negative_sum":
        point.sum = -1
    elif defect == "max_buckets":
        point.explicit_bounds.extend(range(1, 131))
    elif defect == "count_zero":
        point.count = 0
        point.bucket_counts[:] = [0, 0]
    elif defect == "min_max":
        point.min, point.max = 3, 2
    elif defect == "sum_consistency":
        point.sum = 100
    elif defect == "temporality":
        metric.histogram.aggregation_temporality = 1
    else:
        request, metric, _ = metric_payload()
        metric.sum.is_monotonic = False
    assert run(invoke(gateway(), request.SerializeToString(), path="/v1/metrics"))[0] == 400


@pytest.mark.parametrize("value", [COLLECTOR.encode(), COLLECTOR.encode() + b"\n"])
def test_private_credential_only_reads_fixed_mount(monkeypatch, value):
    opened = []

    def open_file(path, mode):
        opened.append((str(path).replace("\\", "/"), mode))
        return io.BytesIO(value)

    monkeypatch.setattr("app.observability.gateway.Path.open", open_file)
    assert collector_token_from_file() == COLLECTOR
    assert opened == [("/run/secrets/otel-collector-token", "rb")]


@pytest.mark.parametrize("value", [b"x" * 257, b"\xff" * 48, CANARY.encode(), b""])
def test_invalid_private_mount_credential_never_echoed(monkeypatch, value):
    monkeypatch.setattr("app.observability.gateway.Path.open", lambda path, mode: io.BytesIO(value))
    with pytest.raises(ValueError, match="gateway_invalid_credentials") as caught:
        collector_token_from_file()
    assert CANARY not in str(caught.value)


def test_runtime_sdk_real_protobuf_keeps_request_ids_metrics_and_causal_links():
    from opentelemetry.exporter.otlp.proto.common.metrics_encoder import encode_metrics
    from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from app.observability import Runtime, increment, observe, operation, telemetry_scope

    exporter, reader = InMemorySpanExporter(), InMemoryMetricReader()
    config = settings(
        observability_enabled=True,
        observability_otlp_endpoint="http://127.0.0.1:14318",
        observability_pseudonym_key=SecretStr("k" * 48),
    )
    runtime = Runtime(config, span_exporter=exporter, metric_reader=reader, install_logs=False)
    captured = []

    def handler(request):
        captured.append((request.url.path, request.content))
        return httpx.Response(200, content=b"")

    app = gateway(handler)
    try:
        link = "00-" + "c" * 32 + "-" + "d" * 16 + "-01"
        with telemetry_scope(runtime, UUID(INSTANCE), links=(link,), root=True):
            with operation("http.request", route="/health", method="GET", outcome="ok"):
                with operation("ingestion.execute", job_id=UUID(INSTANCE)):
                    increment("http_requests", route="/health", method="GET", status_class="2xx")
                    observe("http_duration", 0.25, route="/health", method="GET")
        runtime.force_flush()
        request = encode_spans(exporter.get_finished_spans())
        assert run(invoke(app, request.SerializeToString()))[0] == 200
        metric_request = encode_metrics(reader.get_metrics_data())
        assert run(invoke(app, metric_request.SerializeToString(), path="/v1/metrics"))[0] == 200
        decoded = ExportTraceServiceRequest.FromString(captured[0][1])
        spans = [
            span
            for resource in decoded.resource_spans
            for scope in resource.scope_spans
            for span in scope.spans
        ]
        assert {span.name for span in spans} == {"http.request", "ingestion.execute"}
        assert all(decoded_attributes(span.attributes)["request_id"] == INSTANCE for span in spans)
        child = next(span for span in spans if span.name == "ingestion.execute")
        parent = next(span for span in spans if span.name == "http.request")
        assert child.parent_span_id == parent.span_id
        assert decoded_attributes(child.attributes)["job_id"] == INSTANCE
        assert all(span.links[0].trace_id == bytes.fromhex("c" * 32) for span in spans)
        metrics = ExportMetricsServiceRequest.FromString(captured[1][1])
        names = {
            metric.name
            for resource in metrics.resource_metrics
            for scope in resource.scope_metrics
            for metric in scope.metrics
        }
        assert {"docmind.http.requests", "docmind.http.duration"} <= names
    finally:
        runtime.close()
