"""Canaries prove telemetry drops source content and high-cardinality metric dimensions."""

import json
import logging
from contextvars import copy_context
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.access.context import AccessContext
from app.observability import (
    Runtime,
    bind_request_id,
    bind_verified_actor,
    capture_traceparent,
    current_request_id,
    current_span_reference,
    increment,
    operation,
    telemetry_scope,
    validate_traceparent,
)
from app.observability.logging import PrivacyFormatter
from app.observability.privacy import safe_attributes, template_code_sha


def settings(enabled=True):
    return SimpleNamespace(
        observability_enabled=enabled,
        observability_otlp_endpoint="http://127.0.0.1:14318",
        observability_ingest_token="test-only-ingest-secret",
        observability_pseudonym_key="test-only-pseudonym-key",
    )


@pytest.fixture
def telemetry():
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    reader = InMemoryMetricReader()
    runtime = Runtime(settings(), span_exporter=exporter, metric_reader=reader, install_logs=False)
    try:
        yield runtime, exporter, reader
    finally:
        runtime.close()


def test_strict_internal_traceparent():
    good = "00-" + "a" * 32 + "-" + "b" * 16 + "-01"
    assert validate_traceparent(good) == good
    for bad in (
        good.upper(),
        good + "\n",
        good + ",other",
        good.replace("00-", "01-", 1),
        "00-" + "0" * 32 + "-" + "2" * 16 + "-01",
        good[:-2] + "ff",
        None,
    ):
        assert validate_traceparent(bad) is None


def test_request_id_scope_works_with_telemetry_disabled():
    runtime = Runtime(settings(False))
    outer, inner = uuid4(), uuid4()
    with telemetry_scope(runtime, outer):
        snapshot = copy_context()
        with bind_request_id(inner):
            assert current_request_id() == inner
        assert current_request_id() == outer
    assert current_request_id() is None
    assert snapshot.run(current_request_id) == outer
    assert capture_traceparent() is None
    runtime.close()


def test_trace_privacy_hmac_and_no_exception_payload(telemetry):
    runtime, exporter, _ = telemetry
    identifier = uuid4()
    actor = AccessContext(uuid4(), uuid4(), uuid4())
    with telemetry_scope(runtime, identifier, root=True):
        with pytest.raises(ValueError):
            with operation("http.request", method="GET", question="CANARY_QUESTION"):
                with bind_verified_actor(actor):
                    with operation("model.call", model_alias="qwen-plus-2025-12-01") as span:
                        span.set_attributes(prompt="CANARY_PROMPT", model_call_id=uuid4())
                        assert current_span_reference()
                        raise ValueError("CANARY_EXCEPTION_SQL_SELECT_JWT")
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    rendered = repr(spans) + repr([dict(span.attributes) for span in spans])
    assert "CANARY" not in rendered
    assert str(actor.organization_id) not in rendered
    assert not any(span.events for span in spans)
    child = next(span for span in spans if span.name == "model.call")
    assert len(child.attributes["organization_ref"]) == 64
    assert child.attributes["organization_ref"] != child.attributes["principal_ref"]
    assert child.attributes["request_id"] == str(identifier)
    assert child.status.description == "error"


def test_metrics_no_identifiers_or_hidden_exemplars(telemetry):
    runtime, _, reader = telemetry
    with telemetry_scope(runtime, uuid4(), root=True):
        with operation("model.call"):
            increment(
                "model_calls",
                operation="generation",
                outcome="ok",
                request_id=uuid4(),
                organization_id="CANARY_ORG",
                model_alias="CANARY_MODEL",
            )
    data = reader.get_metrics_data()
    points = [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "docmind.model.calls"
        for point in metric.data.data_points
    ]
    assert len(points) == 1
    assert points[0].attributes == {"operation": "generation", "outcome": "ok"}
    assert not points[0].exemplars
    assert data.resource_metrics[0].resource.attributes.keys() == {
        "service.name",
        "service.version",
        "service.instance.id",
        "deployment.environment.name",
    }
    assert runtime.health()["dropped"] >= 1


def test_logs_suppress_arbitrary_objects_exception_sql_and_extra():
    class Explosive:
        def __str__(self):
            raise AssertionError("must not stringify untrusted messages")

    record = logging.LogRecord(
        "sqlalchemy.engine",
        logging.ERROR,
        "CANARY_PATH",
        1,
        Explosive(),
        ("CANARY_SQL",),
        (ValueError, ValueError("CANARY"), None),
    )
    record.stack_info = "CANARY_STACK"
    record.headers = "CANARY_AUTH"
    result = PrivacyFormatter().format(record)
    assert "CANARY" not in result
    assert json.loads(result)["event"] == "runtime_error"


def test_attributes_closed_vocabulary_and_template_source_digest():
    attrs = safe_attributes(
        {
            "operation": "CANARY",
            "outcome": "CANARY",
            "request_id": str(uuid4()),
            "template_code_sha": "a" * 64,
            "template_version": "grounded-answer-v2",
        }
    )
    assert attrs == {"template_version": "grounded-answer-v2"}
    assert safe_attributes(
        {
            "template_version": "grounded-answer-v2",
            "template_code_sha": template_code_sha(),
        }
    )


def test_scope_root_and_trusted_parent_links(telemetry):
    runtime, exporter, _ = telemetry
    parent = "00-" + "1" * 32 + "-" + "2" * 16 + "-01"
    with telemetry_scope(runtime, root=True):
        with operation("http.request"):
            with telemetry_scope(runtime, root=True):
                with operation("http.request"):
                    pass
            with telemetry_scope(runtime, parent_traceparent=parent, links=(parent, "invalid")):
                with operation("ingestion.execute"):
                    pass
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    roots = [span for span in spans if span.name == "http.request"]
    assert all(span.parent is None for span in roots)
    assert roots[0].context.trace_id != roots[1].context.trace_id
    task = next(span for span in spans if span.name == "ingestion.execute")
    assert task.context.trace_id == int("1" * 32, 16)
    assert len(task.links) == 1


def test_explicit_terminal_outcome_survives_exception(telemetry):
    runtime, exporter, _ = telemetry
    with telemetry_scope(runtime, root=True):
        with pytest.raises(RuntimeError):
            with operation("stream.abort") as handle:
                handle.set_outcome("cancelled")
                raise RuntimeError("CANARY")
    runtime.force_flush()
    assert exporter.get_finished_spans()[0].attributes["outcome"] == "cancelled"


def test_safe_transport_rejects_redirect_and_size(monkeypatch):
    import requests

    from app.observability.export import SafeOTLPSession

    session = SafeOTLPSession(max_request_bytes=8)
    assert session.trust_env is False
    request = requests.Request(
        "POST", "http://example.invalid/v1/traces", data=b"secret-too-long"
    ).prepare()
    with pytest.raises(requests.RequestException, match="telemetry_payload_limit"):
        session.send(request)
    response = requests.Response()
    response.status_code = 302
    response._content = b""
    response._content_consumed = True
    monkeypatch.setattr(requests.Session, "send", lambda *args, **kwargs: response)
    request.body = b"small"
    with pytest.raises(requests.RequestException, match="telemetry_redirect_rejected"):
        session.send(request)
    session.close()


def test_runtime_references_and_per_service_stable_identity(monkeypatch):
    import app.observability.core as core

    config = settings(False)
    one = core.retain_runtime(config)
    assert core.retain_runtime(config) is one
    core.close_runtime(config)
    assert not one.closed
    core.close_runtime(config)
    assert one.closed
    two = core.retain_runtime(config)
    assert two is not one and two.instance_id == one.instance_id
    original_pid = core.os.getpid()
    monkeypatch.setattr(core.os, "getpid", lambda: original_pid + 10000)
    child = core.retain_runtime(config)
    assert child.instance_id != two.instance_id
    core.close_runtime(config)
    monkeypatch.undo()
    core.close_runtime(config)


def test_real_global_logging_file_suppresses_existing_unsafe_handlers(tmp_path):
    import subprocess
    import sys

    # A separate process proves replacement of already-configured third-party
    # handlers while leaving pytest's own capture handlers untouched.
    script = r"""
import logging, pathlib, sys
from types import SimpleNamespace
from uuid import uuid4
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from app.observability import Runtime, telemetry_scope, operation, emit_event
root = logging.getLogger()
root.addHandler(logging.StreamHandler())
vendor = logging.getLogger("sqlalchemy.engine")
vendor.addHandler(logging.StreamHandler())
vendor.propagate = False
config = SimpleNamespace(observability_enabled=True,
    observability_log_dir=sys.argv[1], observability_otlp_endpoint="http://127.0.0.1:14318",
    observability_ingest_token="test-secret", observability_pseudonym_key="test-key")
runtime = Runtime(config, span_exporter=InMemorySpanExporter(),
    metric_reader=InMemoryMetricReader())
with telemetry_scope(runtime, uuid4(), root=True):
    with operation("http.request"):
        try:
            raise ValueError("CANARY_EXCEPTION")
        except ValueError:
            vendor.exception("CANARY_SQL_SELECT %s", "CANARY_PASSWORD")
        emit_event("http_completed", outcome="ok", question="CANARY_QUESTION")
runtime.close()
vendor.error("CANARY_SHUTDOWN")
contents = "".join(p.read_text() for p in pathlib.Path(sys.argv[1]).glob("*.ndjson"))
assert "CANARY" not in contents
assert '"event":"http_completed"' in contents
assert '"request_id":' in contents
assert '"trace_id":' in contents
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "logs")],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert "CANARY" not in result.stdout + result.stderr


def test_full_trace_queue_has_visible_drop_count():
    import threading

    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export import SpanExportResult

    entered, released = threading.Event(), threading.Event()

    class BlockedExporter:
        def export(self, spans):
            entered.set()
            released.wait(5)
            return SpanExportResult.SUCCESS

        def shutdown(self):
            pass

    config = settings()
    config.observability_batch_queue_size = 2
    config.observability_batch_size = 1
    runtime = Runtime(
        config,
        span_exporter=BlockedExporter(),
        metric_reader=InMemoryMetricReader(),
        install_logs=False,
    )
    try:
        with telemetry_scope(runtime, root=True):
            with operation("http.request"):
                pass
            assert entered.wait(2)
            for _ in range(5):
                with operation("model.call"):
                    pass
        assert runtime.health()["dropped"] >= 3
    finally:
        released.set()
        runtime.close()


def test_extended_business_vocabulary_remains_closed(telemetry):
    from app.observability import safe_error_category

    runtime, exporter, reader = telemetry
    with telemetry_scope(runtime, root=True):
        with operation(
            "maintenance.execute",
            maintenance_kind="cleanup",
            outcome="needs_review",
            stage="keyword_indexing",
            count_items=12,
            duration_ms=1200,
        ):
            increment("maintenance_items", 12, backend="keyword", maintenance_kind="cleanup")
        with operation("model.call", operation="verify", template_version="support-check-v1"):
            pass
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    maintenance = next(span for span in spans if span.name == "maintenance.execute")
    assert maintenance.attributes["maintenance_kind"] == "cleanup"
    assert maintenance.attributes["operation"] == "maintenance.execute"
    assert maintenance.attributes["count_items"] == 12
    assert "duration_ms" not in safe_attributes({"duration_ms": 1200}, metric=True)
    assert not safe_attributes({"maintenance_kind": "CANARY", "cache_reason": "CANARY"})
    data = reader.get_metrics_data()
    points = [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "docmind.maintenance.items"
        for point in metric.data.data_points
    ]
    assert points[0].value == 12

    class UntrustedError(Exception):
        def __str__(self):
            raise AssertionError("exception content must not be rendered")

    unknown = UntrustedError("CANARY")
    unknown.code = "CANARY"
    assert safe_error_category(unknown) == "unknown"
    unknown.code = "budget_exceeded"
    assert safe_error_category(unknown) == "budget"
    assert safe_error_category(TimeoutError("CANARY")) == "timeout"
    assert safe_error_category(ValueError("CANARY")) == "validation"


def test_actual_model_template_versions_are_preserved():
    from app.generation.prompt import PROMPT_VERSION
    from app.generation.support import SUPPORT_VERSION
    from app.query_rewrite.prompt import PROMPT_VERSION as REWRITE_VERSION

    for version in (PROMPT_VERSION, SUPPORT_VERSION, REWRITE_VERSION):
        assert safe_attributes({"template_version": version}) == {"template_version": version}
    assert not safe_attributes({"template_version": "CANARY"})
    assert not safe_attributes({"template_version": "3"})


def test_trusted_resource_exception_class_fields_are_classified():
    from app.observability import safe_error_category
    from app.resources.models import (
        ResourceCapacityExceeded,
        ResourceCorrupt,
        ResourceLeaseLost,
        ResourceRateLimited,
        ResourceUnavailable,
    )

    for trusted_type, expected in (
        (ResourceRateLimited, "rate_limit"),
        (ResourceCapacityExceeded, "capacity"),
        (ResourceUnavailable, "dependency"),
        (ResourceCorrupt, "protocol"),
        (ResourceLeaseLost, "capacity"),
    ):
        exc = trusted_type()
        assert "code" not in exc.__dict__
        assert safe_error_category(exc) == expected


def test_enabled_template_spans_include_correct_static_source_digest(telemetry):
    import hashlib
    from pathlib import Path

    runtime, exporter, _ = telemetry
    files = {
        "grounded-answer-v2": "app/generation/prompt.py",
        "support-check-v1": "app/generation/support.py",
        "query-rewrite-v1": "app/query_rewrite/prompt.py",
    }
    with telemetry_scope(runtime, root=True):
        for version in files:
            with operation("model.call", template_version=version):
                pass
    runtime.force_flush()
    for span in exporter.get_finished_spans():
        version = span.attributes["template_version"]
        expected = hashlib.sha256(Path(files[version]).read_bytes()).hexdigest()
        assert span.attributes["template_code_sha"] == expected


def test_disabled_observability_does_not_read_template_source(monkeypatch):
    import app.observability.core as core

    def forbidden_read(*args, **kwargs):
        raise AssertionError("disabled telemetry must not access template files")

    monkeypatch.setattr(core, "template_code_sha", forbidden_read)
    runtime = Runtime(settings(False))
    with telemetry_scope(runtime):
        with operation("model.call", template_version="grounded-answer-v2"):
            pass
    runtime.close()


def test_exporter_compression_environment_cannot_override_explicit_none(monkeypatch):
    from opentelemetry.exporter.otlp.proto.http import Compression, metric_exporter, trace_exporter

    exporters = []
    for name in (
        "OTEL_EXPORTER_OTLP_COMPRESSION",
        "OTEL_EXPORTER_OTLP_TRACES_COMPRESSION",
        "OTEL_EXPORTER_OTLP_METRICS_COMPRESSION",
    ):
        monkeypatch.setenv(name, "gzip")

    original_trace = trace_exporter.OTLPSpanExporter
    original_metric = metric_exporter.OTLPMetricExporter

    def capture_trace(**kwargs):
        assert kwargs["compression"] is Compression.NoCompression
        exporter = original_trace(**kwargs)
        exporters.append(exporter)
        return exporter

    def capture_metric(**kwargs):
        assert kwargs["compression"] is Compression.NoCompression
        exporter = original_metric(**kwargs)
        exporters.append(exporter)
        return exporter

    monkeypatch.setattr(trace_exporter, "OTLPSpanExporter", capture_trace)
    monkeypatch.setattr(metric_exporter, "OTLPMetricExporter", capture_metric)
    runtime = Runtime(settings(), install_logs=False)
    try:
        assert len(exporters) == 2
        assert all(exporter._compression.value == "none" for exporter in exporters)
        assert all("Content-Encoding" not in session.headers for session in runtime._sessions)
    finally:
        runtime.close()


def test_independent_pid_one_processes_rotate_separate_shared_directory_files(tmp_path):
    import subprocess
    import sys

    directory = tmp_path / "shared-logs"
    identifiers = [str(uuid4()), str(uuid4())]
    script = r"""
import logging, sys
from uuid import UUID
import app.observability.logging as safe_logging
from app.observability import bind_request_id
safe_logging.os.getpid = lambda: 1
first = safe_logging.retain_logging(sys.argv[1], max_bytes=512, backups=100)
initial_name = first.baseFilename
second = safe_logging.retain_logging(sys.argv[1], max_bytes=512, backups=100)
assert first is second
safe_logging.release_logging()
with bind_request_id(UUID(sys.argv[2])):
    for ordinal in range(30):
        logging.getLogger("docmind.telemetry").info("http_completed",
            extra={"telemetry_attributes": {"count_items": ordinal}})
safe_logging.release_logging()
reopened = safe_logging.retain_logging(sys.argv[1], max_bytes=512, backups=100)
assert reopened.baseFilename == initial_name
safe_logging.release_logging()
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(directory), identifier],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for identifier in identifiers
    ]
    for process in processes:
        stdout, stderr = process.communicate(timeout=30)
        assert process.returncode == 0, stdout + stderr
    base_files = list(directory.glob("docmind-1-*.ndjson"))
    assert len(base_files) == 2
    assert base_files[0].name != base_files[1].name
    observed = {}
    for base in base_files:
        records = []
        for path in directory.glob(base.name + "*"):
            records.extend(json.loads(line) for line in path.read_text().splitlines())
        family_ids = {record["request_id"] for record in records}
        assert len(family_ids) == 1
        identifier = family_ids.pop()
        assert identifier in identifiers
        assert len(records) == 30
        assert {record["count_items"] for record in records} == set(range(30))
        observed[identifier] = base.name
    assert set(observed) == set(identifiers)
