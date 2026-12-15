"""SDK evidence for actual RPC counts and verified terminal usage; no paid models."""

from contextlib import contextmanager
from uuid import uuid4

import httpx2
import pytest
from test_dashscope import adapter
from test_generation import bundle, envelope, provider
from test_native_generation_stream import frame, streamed_provider
from test_observability_core import telemetry as telemetry
from test_reranking import factory as factory
from test_retrieval_organizer import candidate

from app.embeddings.contracts import EmbeddingError
from app.errors import APIError
from app.generation.prompt import GenerationError, prepare_prompt
from app.observability import current_span_reference, operation, telemetry_scope
from app.request_control import RequestCancelled, RequestControl, request_control_scope


def points(reader, name):
    data = reader.get_metrics_data()
    if data is None:
        return []
    return [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == "docmind.model." + name
        for point in metric.data.data_points
    ]


def total(reader, name):
    return sum(point.value for point in points(reader, name))


@pytest.mark.parametrize(
    "version,expected",
    [
        ("grounded-answer-v2", "generation"),
        ("support-check-v1", "verify"),
        ("query-rewrite-v1", "rewrite"),
    ],
)
def test_call_span_encloses_gate_rpc_and_settlement(monkeypatch, telemetry, version, expected):
    runtime, exporter, reader = telemetry
    seen = []

    @contextmanager
    def gate(*args):
        seen.append(current_span_reference())
        yield
        seen.append(current_span_reference())

    monkeypatch.setattr("app.generation.dashscope.model_call_scope", gate)
    generator, budget = provider(
        monkeypatch,
        lambda request: (
            seen.append(current_span_reference()) or httpx2.Response(200, json=envelope())
        ),
    )
    finish = budget.finish_generation

    def settle(*args, **kwargs):
        seen.append(current_span_reference())
        finish(*args, **kwargs)

    budget.finish_generation = settle
    request_id = uuid4()
    with telemetry_scope(runtime, request_id, root=True):
        with operation("http.request"):
            generator._complete(
                prepare_prompt(bundle(), 48000),
                request_id,
                generator.profile.model_copy(update={"prompt_version": version}),
                lambda content, evidence_ids: "parsed",
            )
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    model = next(span for span in spans if span.name == "model.call")
    root = next(span for span in spans if span.name == "http.request")
    assert model.parent.span_id == root.context.span_id
    assert seen and all(ref == seen[0] for ref in seen)
    assert seen[0]["span_id"] == f"{model.context.span_id:016x}"
    assert model.attributes["operation"] == expected
    assert model.attributes["template_version"] == version
    assert model.attributes["outcome"] == "success"
    assert model.attributes["request_id"] == str(request_id)
    assert total(reader, "calls") == 1
    assert total(reader, "input_tokens") == 800
    assert total(reader, "output_tokens") == 30
    for name in ("calls", "input_tokens", "output_tokens"):
        assert all(
            set(point.attributes) <= {"operation", "model_alias"} for point in points(reader, name)
        )


def test_known_usage_counts_even_if_answer_invalid(monkeypatch, telemetry):
    runtime, exporter, reader = telemetry
    generator, budget = provider(
        monkeypatch, lambda request: httpx2.Response(200, json=envelope("{}"))
    )
    with telemetry_scope(runtime, uuid4(), root=True):
        with pytest.raises(GenerationError):
            generator.generate(prepare_prompt(bundle(), 48000), uuid4())
    assert budget.finished[0][1] == (800, 30)
    assert total(reader, "calls") == 1
    assert total(reader, "input_tokens") == 800
    assert total(reader, "output_tokens") == 30
    runtime.force_flush()
    assert exporter.get_finished_spans()[0].attributes["outcome"] == "failed"


def test_partial_stream_lower_bound_is_not_actual_tokens(monkeypatch, telemetry):
    runtime, exporter, reader = telemetry
    generator, budget, _, _ = streamed_provider(
        monkeypatch, [frame("{}", incoming=800, outgoing=20)]
    )
    with telemetry_scope(runtime, uuid4(), root=True):
        with pytest.raises(GenerationError):
            generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda text: None)
    assert budget.finished[0][1] is None
    assert budget.finished[0][2]["observed_output_tokens_lower_bound"] == 20
    assert total(reader, "calls") == 1
    assert total(reader, "input_tokens") == total(reader, "output_tokens") == 0
    assert not any(span.events for span in exporter.get_finished_spans())


def test_cancel_after_terminal_usage_still_counts_billable_tokens(monkeypatch, telemetry):
    runtime, exporter, reader = telemetry
    generator, budget, _, _ = streamed_provider(monkeypatch, [frame("{}", "stop", outgoing=30)])
    control = RequestControl(30)
    with telemetry_scope(runtime, uuid4(), root=True), request_control_scope(control):
        with pytest.raises(RequestCancelled):
            generator.generate_stream(
                prepare_prompt(bundle(), 48000), uuid4(), lambda text: control.cancel()
            )
    assert budget.finished[0][1] == (800, 30)
    assert total(reader, "input_tokens") == 800
    assert total(reader, "output_tokens") == 30
    runtime.force_flush()
    assert exporter.get_finished_spans()[0].attributes["outcome"] == "cancelled"


@pytest.mark.parametrize("reason", ["budget", "capacity", "cancelled"])
def test_pre_rpc_rejection_never_counts_remote_call(monkeypatch, telemetry, reason):
    runtime, _, reader = telemetry
    called = []
    generator, budget = provider(monkeypatch, lambda request: called.append(request))
    if reason == "budget":

        def reject(*args):
            raise EmbeddingError("budget_exceeded", "safe")

        budget.reserve_generation = reject
    elif reason == "capacity":

        @contextmanager
        def reject(*args):
            raise APIError(503, "resource_queue_full", "safe")
            yield  # pragma: no cover

        monkeypatch.setattr("app.generation.dashscope.model_call_scope", reject)
    control = RequestControl(30)
    if reason == "cancelled":
        control.cancel()
    with telemetry_scope(runtime, uuid4(), root=True), request_control_scope(control):
        with pytest.raises((EmbeddingError, APIError, RequestCancelled)):
            generator.generate(prepare_prompt(bundle(), 48000), uuid4())
    assert called == []
    assert total(reader, "calls") == total(reader, "input_tokens") == 0


@pytest.mark.parametrize("invalid_vector", [False, True])
def test_embedding_native_rpc_and_usage(monkeypatch, telemetry, invalid_vector):
    runtime, exporter, reader = telemetry
    embedding, _ = adapter(
        lambda request: httpx2.Response(
            200,
            json={
                "usage": {"total_tokens": 6},
                "output": {
                    "embeddings": [
                        {
                            "text_index": 0,
                            "embedding": [1.0] * (2 if invalid_vector else 1024),
                        }
                    ]
                },
            },
        )
    )
    try:
        with telemetry_scope(runtime, uuid4(), root=True):
            if invalid_vector:
                with pytest.raises(EmbeddingError):
                    embedding.embed(("CANARY_SOURCE",), "document")
            else:
                embedding.embed(("CANARY_SOURCE",), "document")
    finally:
        embedding.close()
    assert total(reader, "calls") == 1
    assert total(reader, "input_tokens") == 6
    assert total(reader, "output_tokens") == 0
    runtime.force_flush()
    assert exporter.get_finished_spans()[0].attributes["operation"] == "embedding"


def test_rerank_invalid_output_counts_verified_usage(factory, telemetry):
    runtime, _, reader = telemetry
    service = factory(
        lambda request: httpx2.Response(
            200,
            json={
                "request_id": "CANARY_PROVIDER_ID",
                "usage": {"total_tokens": 7},
                "output": {"results": []},
            },
        )
    )
    with telemetry_scope(runtime, uuid4(), root=True):
        with pytest.raises(APIError):
            service.rerank("CANARY_QUESTION", [candidate("CANARY_SOURCE")], uuid4())
    assert total(reader, "calls") == 1
    assert total(reader, "input_tokens") == 7


def test_callback_exception_and_provider_data_never_export(monkeypatch, telemetry):
    runtime, exporter, reader = telemetry
    generator, _, _, _ = streamed_provider(monkeypatch, [frame("CANARY_CONTENT", "stop")])

    def callback(text):
        raise ValueError("CANARY_CALLBACK_SECRET")

    with telemetry_scope(runtime, uuid4(), root=True):
        with pytest.raises(GenerationError):
            generator.generate_stream(
                prepare_prompt(bundle("CANARY_SOURCE"), 48000), uuid4(), callback
            )
    runtime.force_flush()
    spans = exporter.get_finished_spans()
    assert "CANARY" not in repr([dict(span.attributes) for span in spans])
    assert not any(span.events for span in spans)
    assert "CANARY" not in repr(reader.get_metrics_data())
