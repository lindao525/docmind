"""Actual answer/cache/resource stages with private SDKs and isolated native stores."""

from uuid import uuid4

import pytest
from test_answer_cache_engine import Snapshot, answered
from test_answer_cache_engine import engine as engine
from test_answer_cache_integration import controlled as controlled
from test_answer_cache_snapshot import cache_case as cache_case
from test_observability_core import telemetry as telemetry
from test_resource_control import real_control as real_control
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.access.context import AccessContext
from app.errors import APIError
from app.observability import operation, telemetry_scope
from app.resources import ResourceCapacityExceeded


def metric_points(reader, name):
    data = reader.get_metrics_data()
    return [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


def test_answer_stage_parentage_cache_hit_and_no_content(controlled, telemetry):
    case = controlled
    runtime, exporter, reader = telemetry
    identifiers = (uuid4(), uuid4())
    canary = "private-query-canary@example.invalid"
    request = case.request.model_copy(update={"question": canary})
    with telemetry_scope(runtime, root=True):
        first = case.service.answer(request, request_id=identifiers[0])
        second = case.service.answer(request, request_id=identifiers[1])
    assert first.status == "answered" and first.cache.state == "miss"
    assert second.cache.state == "hit" and second.cache.new_model_requests == 0
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    roots = [span for span in spans if span.name == "answer.execute"]
    assert len(roots) == 2
    by_request = {
        identifier: [span for span in spans if span.attributes.get("request_id") == str(identifier)]
        for identifier in identifiers
    }
    cold, warm = (by_request[identifier] for identifier in identifiers)
    cold_names = {span.name for span in cold}
    assert {
        "retrieval.search",
        "retrieval.dense",
        "generation.answer",
        "answer.validate",
        "answer.verify",
        "answer_cache.access",
        "answer_cache.store",
    } <= cold_names
    assert "model.call" in cold_names
    assert {span.name for span in warm} <= {
        "answer.execute",
        "resource.admission",
        "answer_cache.access",
        "answer.delivery",
    }
    assert not any(span.name == "model.call" for span in warm)
    cold_root = next(span for span in cold if span.name == "answer.execute")
    retrieval = next(span for span in cold if span.name == "retrieval.search")
    dense = next(span for span in cold if span.name == "retrieval.dense")
    assert retrieval.parent.span_id == cold_root.context.span_id
    assert dense.parent.span_id == retrieval.context.span_id
    generation = next(span for span in cold if span.name == "generation.answer")
    verification = next(span for span in cold if span.name == "answer.verify")
    model_parents = {span.parent.span_id for span in cold if span.name == "model.call"}
    assert {generation.context.span_id, verification.context.span_id} <= model_parents
    assert len({span.context.trace_id for span in cold}) == 1
    assert len({span.context.trace_id for span in warm}) == 1
    accesses = metric_points(reader, "docmind.cache.accesses")
    assert sum(point.value for point in accesses) == 2
    assert {point.attributes["cache_state"] for point in accesses} == {"hit", "miss"}
    calls = metric_points(reader, "docmind.model.calls")
    assert sum(point.value for point in calls) == 2
    rendered = repr([dict(span.attributes) for span in spans]) + repr(accesses) + repr(calls)
    assert canary not in rendered
    assert str(case.source["document_id"]) not in rendered
    assert not any(span.events for span in spans)


def test_failed_preflight_never_enters_generation_or_retrieval(controlled, telemetry, monkeypatch):
    runtime, exporter, _ = telemetry

    def denied(*args, **kwargs):
        raise APIError(403, "document_access_denied", "private-preflight-canary")

    monkeypatch.setattr(controlled.service.retrieval, "_preflight", denied)
    with telemetry_scope(runtime, root=True), pytest.raises(APIError):
        controlled.service.answer(controlled.request)
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    assert "answer.execute" in {span.name for span in spans}
    assert not (
        {"retrieval.search", "query.rewrite", "generation.answer", "answer.verify", "model.call"}
        & {span.name for span in spans}
    )
    assert "private-preflight-canary" not in repr([dict(span.attributes) for span in spans])
    assert controlled.calls == controlled.query.calls == []


def test_resource_rejection_counts_one_acquisition_not_each_poll(real_control, telemetry):
    runtime, exporter, reader = telemetry
    controller = real_control(resource_model_principal_capacity=1)
    actor = AccessContext(uuid4(), uuid4())
    lease = controller.acquire(actor, "model", uuid4())
    request_id = uuid4()
    try:
        with telemetry_scope(runtime, root=True), pytest.raises(ResourceCapacityExceeded):
            with operation("answer.execute"):
                controller.acquire(actor, "model", request_id, wait_seconds=0.02)
    finally:
        lease.release()
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    admission = [span for span in spans if span.name == "resource.admission"]
    assert len(admission) == 1
    assert admission[0].attributes["request_id"] == str(request_id)
    assert admission[0].attributes["resource_kind"] == "model"
    assert admission[0].attributes["admission_reason"] == "capacity"
    assert admission[0].attributes["wait_ms"] >= 15
    assert not any(span.name == "model.call" for span in spans)
    points = metric_points(reader, "docmind.resource.admissions")
    assert sum(point.value for point in points) == 1
    assert points[0].attributes["admission_reason"] == "capacity"


def test_cache_follower_wait_has_one_span_and_one_access(engine, telemetry, monkeypatch):
    runtime, exporter, reader = telemetry
    snapshot = Snapshot("private-question-and-source-cache-canary")
    owner = engine.begin(snapshot, uuid4())
    attempts = []
    original = engine.controller.lock

    def lock(*args):
        attempts.append(True)
        return original(*args)

    monkeypatch.setattr(engine.controller, "lock", lock)
    engine.wait_seconds = 0.025
    try:
        with telemetry_scope(runtime, root=True), pytest.raises(APIError) as error:
            with operation("answer.execute"):
                engine.begin(snapshot, uuid4())
        assert error.value.code == "cache_fill_busy"
    finally:
        owner.close()
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    assert len(attempts) > 2
    waits = [span for span in spans if span.name == "answer_cache.wait"]
    accesses = [span for span in spans if span.name == "answer_cache.access"]
    assert len(waits) == len(accesses) == 1
    assert waits[0].parent.span_id == accesses[0].context.span_id
    assert sum(point.value for point in metric_points(reader, "docmind.cache.accesses")) == 1
    assert "private-question-and-source-cache-canary" not in repr(
        [dict(span.attributes) for span in spans]
    )


def test_cache_store_span_reports_failed_atomic_publication(engine, telemetry, monkeypatch):
    runtime, exporter, _ = telemetry
    response = answered()
    monkeypatch.setattr(engine.controller, "publish", lambda *args: False)
    with telemetry_scope(runtime, root=True), pytest.raises(APIError) as error:
        with engine.begin(Snapshot(), response.request_id) as session:
            session.store(response)
    assert error.value.code == "cache_lease_lost"
    runtime.force_flush()
    stores = [span for span in exporter.get_finished_spans() if span.name == "answer_cache.store"]
    assert len(stores) == 1
    assert stores[0].attributes["outcome"] == "error"
    assert engine.controller.pointers == {}
