"""Controlled async correlation with real private providers and no external model calls."""

from contextlib import nullcontext
from contextvars import copy_context
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.access.context import AccessContext
from app.documents.maintenance import MaintenanceWorker
from app.errors import APIError
from app.ingestion.dispatcher import DispatchResult, run_once
from app.ingestion.models import OutboxDispatch
from app.ingestion.pipeline import IngestionPipeline, _Heartbeat
from app.observability import (
    Runtime,
    capture_traceparent,
    current_request_id,
    current_runtime,
    current_trace_id,
    operation,
    telemetry_scope,
)
from app.observability.privacy import pseudonym
from app.observability.propagation import DurableTraceContext


@pytest.fixture
def telemetry():
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    settings = SimpleNamespace(
        observability_enabled=True,
        observability_otlp_endpoint="http://127.0.0.1:14318",
        observability_ingest_token="test-only-background-ingest",
        observability_pseudonym_key="test-only-background-pseudonym",
    )
    exporter, reader = InMemorySpanExporter(), InMemoryMetricReader()
    runtime = Runtime(
        settings,
        "docmind-ingestion-worker",
        span_exporter=exporter,
        metric_reader=reader,
        install_logs=False,
    )
    try:
        yield runtime, exporter, reader
    finally:
        runtime.close()


def _metric_points(reader, metric_name):
    snapshot = reader.get_metrics_data()
    if snapshot is None:
        return []
    return [
        point
        for resource in snapshot.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == metric_name
        for point in metric.data.data_points
    ]


def test_finished_producer_dispatch_worker_thread_and_duplicate_share_durable_context(
    monkeypatch, telemetry
):
    runtime, exporter, reader = telemetry
    job_id, actor = uuid4(), AccessContext(uuid4(), uuid4(), uuid4())
    with telemetry_scope(runtime, uuid4(), root=True):
        with operation("http.request"):
            with operation("ingestion.accept"):
                producer = capture_traceparent()
                producer_trace = current_trace_id()
    durable = DurableTraceContext(producer)
    load = Mock(return_value=durable)
    monkeypatch.setattr("app.observability.propagation.load_ingestion_context", load)

    repository = Mock()
    repository.reserve_dispatch.return_value = [OutboxDispatch(job_id, uuid4(), 2)]
    publisher = Mock()
    with telemetry_scope(runtime, uuid4(), root=True):
        with operation("ledger.snapshot"):
            unrelated_trace = current_trace_id()
            assert run_once(repository, publisher) == DispatchResult(1, 1, 0, 0)
    publisher.publish.assert_called_once_with(job_id, attempt_no=2)

    claimed = SimpleNamespace(
        snapshot=SimpleNamespace(
            principal_id=actor.principal_id,
            organization_id=actor.organization_id,
            knowledge_base_id=actor.knowledge_base_id,
        )
    )
    worker_repository = Mock()
    worker_repository.claim.side_effect = [claimed, None]
    monkeypatch.setattr(
        "app.ingestion.pipeline.JobRepository", Mock(return_value=worker_repository)
    )
    pipeline = IngestionPipeline(Mock(), SimpleNamespace())
    executions = []

    def execute(*args):
        executions.append(True)
        assert current_request_id() == job_id
        assert current_trace_id() == producer_trace
        with operation("ingestion.stage", stage="embedding"):
            # This is the actual guardian's copied context mechanism.
            context = copy_context()
            assert context.run(current_trace_id) == producer_trace
        return SimpleNamespace(status="succeeded")

    monkeypatch.setattr(pipeline, "_run_claimed", execute)
    with telemetry_scope(runtime, root=True):
        assert pipeline.run(job_id, 2).status == "succeeded"
        assert pipeline.run(job_id, 2) is None
    assert len(executions) == 1
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    related = [s for s in spans if s.name in {"ingestion.dispatch", "ingestion.execute"}]
    assert len(related) == 3
    for span in related:
        assert f"{span.context.trace_id:032x}" == producer_trace != unrelated_trace
        assert span.parent.span_id == int(producer.split("-")[2], 16)
        assert span.attributes["request_id"] == str(job_id)
    execution = next(s for s in related if s.attributes["outcome"] == "succeeded")
    assert execution.attributes["principal_ref"] == pseudonym(
        runtime.settings.observability_pseudonym_key, "principal", actor.principal_id
    )
    ignored = next(s for s in related if s.attributes["outcome"] == "ignored")
    assert "principal_ref" not in ignored.attributes
    points = _metric_points(reader, "docmind.ingestion.runs")
    assert sum(p.value for p in points) == 1
    assert all(set(p.attributes) == {"outcome"} for p in points)
    assert worker_repository.method_calls == [
        ("claim", (job_id, 2), {}),
        ("claim", (job_id, 2), {}),
    ]


def test_legacy_attempt_has_new_root_retry_links_are_not_parents(monkeypatch, telemetry):
    runtime, exporter, _ = telemetry
    with telemetry_scope(runtime, root=True):
        with operation("ingestion.accept"):
            old = capture_traceparent()
    repository = Mock()
    repository.reserve_dispatch.return_value = [OutboxDispatch(uuid4(), uuid4(), 3)]
    monkeypatch.setattr(
        "app.observability.propagation.load_ingestion_context",
        Mock(return_value=DurableTraceContext(None, old)),
    )
    with telemetry_scope(runtime, root=True):
        with operation("http.request"):
            run_once(repository, Mock())
    runtime.force_flush()
    span = next(s for s in exporter.get_finished_spans() if s.name == "ingestion.dispatch")
    assert span.parent is None
    assert span.context.trace_id != int(old.split("-")[1], 16)
    assert len(span.links) == 1
    assert span.links[0].context.span_id == int(old.split("-")[2], 16)


def test_empty_dispatch_and_maintenance_poll_emit_no_spans(telemetry):
    runtime, exporter, reader = telemetry
    repository = Mock()
    repository.reserve_dispatch.return_value = []
    worker = MaintenanceWorker(Mock(), SimpleNamespace())
    worker.repository = Mock()
    worker.repository.claim.return_value = None
    with telemetry_scope(runtime, root=True):
        for _ in range(4):
            assert run_once(repository, Mock()) == DispatchResult()
            assert worker.run_once() is False
    runtime.force_flush()
    assert exporter.get_finished_spans() == ()
    assert _metric_points(reader, "docmind.ingestion.runs") == []


def test_heartbeat_native_thread_carries_trace_and_emits_single_loss_notice(monkeypatch, telemetry):
    runtime, _, _ = telemetry
    repository = Mock()
    observed = []

    def heartbeat(*_):
        observed.append((current_trace_id(), current_request_id()))
        return False

    repository.heartbeat.side_effect = heartbeat
    events = Mock()
    monkeypatch.setattr("app.ingestion.pipeline.emit_event", events)
    job_id = uuid4()
    with telemetry_scope(runtime, job_id, root=True):
        with operation("ingestion.execute"):
            trace_id = current_trace_id()
            guardian = _Heartbeat(
                repository, job_id, uuid4(), AccessContext(uuid4(), uuid4(), uuid4()), 0.001
            )
            guardian.thread.start()
            guardian.thread.join(timeout=2)
            assert guardian.lost.is_set()
            guardian.close()
    assert observed == [(trace_id, job_id)]
    events.assert_called_once_with(
        "runtime_notice", operation="ingestion.execute", outcome="cancelled"
    )


def test_celery_child_hooks_retain_once_per_process_never_per_task(monkeypatch):
    from app.ingestion import tasks

    monkeypatch.setattr(tasks, "_child_telemetry", None)
    pid = SimpleNamespace(value=111)
    monkeypatch.setattr(tasks, "os", SimpleNamespace(getpid=lambda: pid.value))
    settings, runtime = SimpleNamespace(), Mock()
    retain, close = Mock(return_value=runtime), Mock()
    monkeypatch.setattr(tasks, "Settings", Mock(return_value=settings))
    monkeypatch.setattr(tasks, "retain_runtime", retain)
    monkeypatch.setattr(tasks, "close_runtime", close)
    tasks.initialize_child_telemetry()
    tasks.initialize_child_telemetry()
    retain.assert_called_once_with(settings, "docmind-ingestion-worker")
    assert tasks._current_child_runtime() is runtime
    pid.value = 222
    assert tasks._current_child_runtime() is None  # inherited registry is never used after fork
    tasks.initialize_child_telemetry()
    assert retain.call_count == 2
    tasks.shutdown_child_telemetry()
    tasks.shutdown_child_telemetry()
    close.assert_called_once_with(settings, "docmind-ingestion-worker")


def test_multiple_celery_tasks_use_one_retained_child_instance(monkeypatch, telemetry):
    from test_ingestion_transport import task_doubles

    runtime, _, _ = telemetry
    tasks, settings, database, _, pipeline, _, repository = task_doubles(monkeypatch)
    monkeypatch.setattr(tasks, "_child_telemetry", (tasks.os.getpid(), settings, runtime))
    retain, close = Mock(), Mock()
    monkeypatch.setattr(tasks, "retain_runtime", retain)
    monkeypatch.setattr(tasks, "close_runtime", close)
    pipeline._telemetry_context = (None, ())
    repository.schedule_safe_retry.return_value = False
    seen = []

    def run(identifier, **_):
        seen.append((current_runtime(), current_request_id(), runtime.instance_id))

    pipeline.run.side_effect = run
    identifiers = [uuid4(), uuid4()]
    for identifier in identifiers:
        tasks.run_ingestion.run(str(identifier), 1)
    assert [row[1] for row in seen] == identifiers
    assert all(row[0] is runtime and row[2] == runtime.instance_id for row in seen)
    assert database.close.call_count == 2
    retain.assert_not_called()
    close.assert_not_called()


def test_actual_pipeline_failure_closes_stage_and_counts_one_claim(monkeypatch, telemetry):
    runtime, exporter, reader = telemetry
    snapshot = SimpleNamespace(
        principal_id=uuid4(),
        organization_id=uuid4(),
        knowledge_base_id=uuid4(),
        resume_from="parsing",
        embedding_started=False,
        embedding_complete=False,
    )
    repository = Mock()
    repository.claim.return_value = SimpleNamespace(snapshot=snapshot, claim_token=uuid4())
    repository.fail.return_value = SimpleNamespace(status="failed")
    monkeypatch.setattr("app.ingestion.pipeline.JobRepository", Mock(return_value=repository))
    monkeypatch.setattr(
        "app.observability.propagation.load_ingestion_context",
        Mock(return_value=DurableTraceContext()),
    )
    pipeline = IngestionPipeline(Mock(), SimpleNamespace(ingestion_heartbeat_seconds=100))
    monkeypatch.setattr(
        pipeline,
        "_contract",
        Mock(side_effect=APIError(409, "ingestion_plan_changed", "CANARY_PRIVATE_PLAN")),
    )
    with telemetry_scope(runtime, root=True):
        assert pipeline.run(uuid4()).status == "failed"
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    stage = next(s for s in spans if s.name == "ingestion.stage")
    root = next(s for s in spans if s.name == "ingestion.execute")
    assert stage.parent.span_id == root.context.span_id
    assert stage.attributes["stage"] == "parsing"
    assert stage.attributes["outcome"] == root.attributes["outcome"] == "failed"
    assert "CANARY" not in repr([dict(s.attributes) for s in spans])
    assert sum(p.value for p in _metric_points(reader, "docmind.ingestion.runs")) == 1
    durations = _metric_points(reader, "docmind.stage.duration")
    assert len(durations) == 1 and durations[0].count == 1
    assert dict(durations[0].attributes) == {"stage": "parsing", "outcome": "failed"}


def test_actual_maintenance_authorizes_before_actor_binding_and_exports_only_counts(
    monkeypatch, telemetry
):
    runtime, exporter, reader = telemetry
    job = SimpleNamespace(
        id=uuid4(),
        kind="check",
        requested_by=uuid4(),
        organization_id=uuid4(),
        knowledge_base_id=uuid4(),
        series_id=uuid4(),
        lease_token=uuid4(),
    )
    with telemetry_scope(runtime, root=True):
        with operation("maintenance.enqueue"):
            parent = capture_traceparent()
    monkeypatch.setattr(
        "app.observability.propagation.load_maintenance_context",
        Mock(return_value=DurableTraceContext(parent)),
    )
    monkeypatch.setattr("app.documents.maintenance.mutation_guard", lambda *_a, **_k: nullcontext())
    manifest = {
        "targets": [
            {"backend": "vector", "name": "CANARY_INDEX_NAME", "scope": "CANARY_SCOPE", "items": []}
        ]
    }
    monkeypatch.setattr("app.documents.maintenance.load_manifest", Mock(return_value=manifest))
    worker = MaintenanceWorker(Mock(), SimpleNamespace())
    worker.repository = Mock(lease_seconds=100)
    worker.repository.claim.return_value = job

    def authorize(_):
        from opentelemetry.trace import get_current_span

        assert "principal_ref" not in get_current_span().attributes
        return False

    monkeypatch.setattr(worker, "_authorize", authorize)
    monkeypatch.setattr(worker, "_scan", Mock(return_value=[]))
    monkeypatch.setattr(worker, "_envelope_count", Mock(return_value=0))
    monkeypatch.setattr(worker, "_collisions", Mock())
    monkeypatch.setattr(worker, "_owned_extras", Mock())
    monkeypatch.setattr(worker, "_guard", Mock())
    with telemetry_scope(runtime, root=True):
        assert worker.run_once() is True
    runtime.force_flush()
    span = next(s for s in exporter.get_finished_spans() if s.name == "maintenance.execute")
    assert span.parent.span_id == int(parent.split("-")[2], 16)
    assert span.attributes["principal_ref"] == pseudonym(
        runtime.settings.observability_pseudonym_key, "principal", job.requested_by
    )
    assert span.attributes["maintenance_kind"] == "check"
    assert "CANARY" not in repr(dict(span.attributes))
    points = _metric_points(reader, "docmind.maintenance.runs")
    assert sum(p.value for p in points) == 1
    assert dict(points[0].attributes) == {"outcome": "succeeded", "maintenance_kind": "check"}
    worker.repository.finish.assert_called_once_with(job.id, job.lease_token, restore=False)


def test_observability_disabled_preserves_dispatch_and_duplicate_effects(monkeypatch):
    loader = Mock(side_effect=AssertionError("disabled observation must not query PostgreSQL"))
    monkeypatch.setattr("app.observability.propagation.load_ingestion_context", loader)
    repository, publisher = Mock(), Mock()
    identifier = uuid4()
    dispatch = OutboxDispatch(identifier, uuid4(), 2)
    repository.reserve_dispatch.return_value = [dispatch]
    assert run_once(repository, publisher) == DispatchResult(1, 1, 0, 0)
    publisher.publish.assert_called_once_with(identifier, attempt_no=2)
    repository.dispatch_succeeded.assert_called_once_with(
        identifier, dispatch.lease_token, expected_attempt_no=2
    )
    monkeypatch.setattr("app.ingestion.pipeline.JobRepository", Mock(return_value=repository))
    repository.claim.return_value = None
    pipeline = IngestionPipeline(Mock(), SimpleNamespace())
    assert pipeline.run(identifier, 2) is None
    repository.claim.assert_called_once_with(identifier, 2)
    repository.advance.assert_not_called()
    loader.assert_not_called()
