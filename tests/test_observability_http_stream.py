"""Actual ASGI transport, bounded workers, private OTEL providers; no paid models."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from uuid import UUID

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from test_streaming_transport import Service, events, limits

from app.access.context import legacy_context
from app.access.http import AccessContextMiddleware
from app.config import Settings
from app.errors import APIError, register_error_handlers
from app.generation.router import router
from app.generation.streaming import AnswerStreamManager
from app.observability.core import (
    Runtime,
    bind_verified_actor,
    current_request_id,
    operation,
    telemetry_scope,
)
from app.observability.middleware import ObservabilityMiddleware, current_http_observation

CANARY = "secret-canary-question-file-token-email@example.invalid"


@pytest.fixture
def observation():
    settings = Settings(
        _env_file=None,
        observability_enabled=True,
        observability_ingest_token="i" * 40,
        observability_pseudonym_key="p" * 40,
    )
    exporter, reader = InMemorySpanExporter(), InMemoryMetricReader()
    runtime = Runtime(settings, span_exporter=exporter, metric_reader=reader, install_logs=False)
    yield settings, runtime, exporter, reader
    runtime.close()


def application(observation, *, service=None, reject=False):
    settings, runtime, _, _ = observation
    manager = AnswerStreamManager(limits())

    @asynccontextmanager
    async def lifespan(app):
        yield
        assert await manager.shutdown()

    app = FastAPI(lifespan=lifespan)
    app.state.observability = runtime
    app.state.document_storage = None
    app.state.answer_service = service
    app.state.answer_stream_manager = manager
    register_error_handlers(app)
    app.include_router(router)

    @app.post("/api/v1/retrieval/search")
    def search():
        with operation("retrieval.search"):
            return {"request_id": str(current_request_id())}

    def identity(request):
        if reject:
            raise APIError(401, "auth_invalid_token", CANARY)
        return legacy_context()

    app.add_middleware(
        AccessContextMiddleware, application=app, settings=settings, provider=identity
    )
    app.add_middleware(ObservabilityMiddleware, application=app)
    return app


def finished(observation):
    _, runtime, exporter, _ = observation
    runtime.force_flush()
    return exporter.get_finished_spans()


def hostile_headers():
    return {
        "X-Request-ID": "ffffffff-ffff-4fff-8fff-ffffffffffff",
        "traceparent": "00-" + "f" * 32 + "-" + "e" * 16 + "-01",
        "tracestate": CANARY,
        "baggage": "private=" + CANARY,
    }


def test_http_root_correlation_private_identity_and_bounded_metric_dimensions(observation):
    app = application(observation)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/retrieval/search?private=" + CANARY,
            headers=hostile_headers(),
            json={"question": CANARY},
        )
        unmatched = client.get("/private/" + CANARY)
    assert response.status_code == 200
    request_id = UUID(response.headers["x-request-id"])
    assert response.json()["request_id"] == str(request_id)
    assert response.headers["x-request-id"] != hostile_headers()["X-Request-ID"]
    assert response.headers["x-trace-id"] != "f" * 32
    assert unmatched.status_code == 404
    spans = finished(observation)
    root = next(
        span
        for span in spans
        if span.attributes.get("request_id") == str(request_id) and span.name == "http.request"
    )
    child = next(span for span in spans if span.name == "retrieval.search")
    assert root.parent is None
    assert child.parent.span_id == root.context.span_id
    assert root.attributes["route"] == "/api/v1/retrieval/search"
    assert root.attributes["status_code"] == 200
    assert root.attributes["outcome"] == "ok"
    assert len(root.attributes["principal_ref"]) == 64
    assert str(legacy_context().principal_id) not in repr(root.attributes)
    assert all(CANARY not in repr(span.attributes) + repr(span.events) for span in spans)
    assert (
        next(
            span
            for span in spans
            if span.name == "http.request" and span.attributes["status_code"] == 404
        ).attributes["route"]
        == "other"
    )
    metrics = observation[3].get_metrics_data()
    points = [
        point
        for resource in metrics.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        for point in metric.data.data_points
    ]
    assert points
    assert all(
        "request_id" not in point.attributes and "principal_ref" not in point.attributes
        for point in points
    )
    assert CANARY not in repr(metrics)


def test_auth_rejection_observed_before_dispatch_has_no_actor(observation):
    with TestClient(application(observation, reject=True)) as client:
        response = client.post("/api/v1/retrieval/search", headers=hostile_headers())
    assert response.status_code == 401
    UUID(response.headers["x-request-id"])
    roots = [span for span in finished(observation) if span.name == "http.request"]
    assert len(roots) == 1
    assert roots[0].attributes["status_code"] == 401
    assert roots[0].attributes["route"] == "other"
    assert "principal_ref" not in roots[0].attributes
    assert not roots[0].events
    assert CANARY not in repr(roots[0].attributes)


def test_public_request_does_not_inherit_an_ambient_trusted_trace(observation):
    with (
        telemetry_scope(observation[1]),
        bind_verified_actor(legacy_context()),
        operation("answer.execute") as ambient,
    ):
        with TestClient(application(observation, reject=True)) as client:
            assert client.post("/api/v1/retrieval/search").status_code == 401
        ambient_trace_id = ambient.span.get_span_context().trace_id
    root = next(span for span in finished(observation) if span.name == "http.request")
    assert root.parent is None
    assert root.context.trace_id != ambient_trace_id
    assert "principal_ref" not in root.attributes


def test_sse_wire_ids_match_http_and_cleanup_keeps_root_parent(observation):
    class CorrelatedService(Service):
        def preflight(self, body):
            super().preflight(body)
            self.preflight_id = current_request_id()

        def answer_stream(self, *args, **kwargs):
            self.worker_id = current_request_id()
            return super().answer_stream(*args, **kwargs)

        def record_delivery(self, result, decision):
            self.delivery_id = current_request_id()
            super().record_delivery(result, decision)

    service = CorrelatedService()
    app = application(observation, service=service)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/answers/stream",
            headers=hostile_headers(),
            json={"question": CANARY, "series_ids": [str(UUID(int=1))]},
        )
    emitted = events([{"body": response.content}])
    request_id = UUID(response.headers["x-request-id"])
    assert emitted[-1][1]["outcome"] == "final"
    assert {data["request_id"] for _, data in emitted} == {str(request_id)}
    assert service.preflight_id == service.worker_id == service.delivery_id == request_id
    spans = finished(observation)
    root = next(span for span in spans if span.name == "http.request")
    assert root.attributes["outcome"] == "final"
    assert root.attributes["status_code"] == 200
    assert root.attributes["route"] == "/api/v1/answers/stream"
    assert int(response.headers["x-trace-id"], 16) == root.context.trace_id
    cleanup = next(span for span in spans if span.name == "stream.cleanup")
    abort = next(span for span in spans if span.name == "stream.abort")
    delivery = next(span for span in spans if span.name == "stream.delivery")
    assert cleanup.parent.span_id == abort.parent.span_id == root.context.span_id
    assert delivery.parent.span_id == cleanup.context.span_id
    assert delivery.attributes["delivery"] == "server_handed_off"
    assert all(span.context.trace_id == root.context.trace_id for span in spans)
    assert all(not span.events for span in spans)
    assert CANARY not in repr([(dict(span.attributes), span.events) for span in spans])
    assert current_request_id() is None and current_http_observation() is None


@pytest.mark.parametrize("failure", ["error", "disconnect", "slow_consumer", "cancelled"])
def test_sse_http200_has_explicit_terminal_outcome_and_root_lasts_through_send(
    observation, failure
):
    async def scenario():
        worker_gate, started = threading.Event(), threading.Event()

        def behavior(service, emit):
            if failure == "error":
                raise RuntimeError(CANARY)
            started.set()
            assert worker_gate.wait(2)

        service = Service(behavior)
        app = application(observation, service=service)
        messages, incoming = [], asyncio.Queue()
        # Direct ASGI permits exercising disconnect/send timeout/task cancellation.
        body = json.dumps({"question": CANARY, "series_ids": [str(UUID(int=1))]}).encode()
        await incoming.put({"type": "http.request", "body": body, "more_body": False})

        async def receive():
            return await incoming.get()

        async def send(message):
            if message["type"] == "http.response.body" and b"event: accepted" in message["body"]:
                assert not [span for span in finished(observation) if span.name == "http.request"]
                if failure == "slow_consumer":
                    worker_gate.set()
                    await asyncio.sleep(0.3)
            messages.append(message)

        scope = {
            "type": "http",
            "asgi": {"version": "3.0", "spec_version": "2.4"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/answers/stream",
            "raw_path": b"/api/v1/answers/stream",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 1),
            "server": ("testserver", 80),
        }
        task = asyncio.create_task(app(scope, receive, send))
        if failure in {"disconnect", "cancelled"}:
            while not started.is_set():
                await asyncio.sleep(0.005)
            if failure == "disconnect":
                await incoming.put({"type": "http.disconnect"})
                # The abort worker can finish before the owned model worker does.
                while not service.control.cancel_event.is_set():
                    await asyncio.sleep(0.005)
            else:
                task.cancel()
            worker_gate.set()
        try:
            await task
        except asyncio.CancelledError:
            assert failure == "cancelled"
        assert await app.state.answer_stream_manager.shutdown()
        root = next(span for span in finished(observation) if span.name == "http.request")
        expected = "disconnected" if failure == "disconnect" else failure
        assert root.attributes["outcome"] == expected
        assert root.attributes["status_code"] == 200
        assert not root.events
        assert CANARY not in repr(root.attributes)
        assert scope["state"]["docmind_telemetry"].stream_outcome == expected
        assert current_request_id() is None and current_http_observation() is None

    asyncio.run(scenario())


def test_application_runtime_is_retained_until_deferred_resource_close(monkeypatch):
    from app import main

    history, callbacks = [], []

    class Manager:
        def __init__(self, settings):
            pass

        async def shutdown(self):
            history.append("shutdown_incomplete")
            return False

        def close_when_idle(self, callback):
            callbacks.append(callback)

    monkeypatch.setattr(main, "AnswerStreamManager", Manager)
    monkeypatch.setattr(main, "retain_runtime", lambda *args, **kwargs: object())
    monkeypatch.setattr(main, "close_runtime", lambda *args, **kwargs: history.append("closed"))
    with TestClient(main.create_app(Settings(_env_file=None))):
        assert not history
    assert history == ["shutdown_incomplete"]
    assert len(callbacks) == 1
    callbacks[0]()
    assert history == ["shutdown_incomplete", "closed"]


def test_unhandled_framework_500_has_canonical_header_when_telemetry_disabled():
    from app.main import create_app

    app = create_app(Settings(_env_file=None))

    @app.get("/failure")
    def fail():
        raise RuntimeError(CANARY)

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get("/failure", headers=hostile_headers())
    assert response.status_code == 500
    UUID(response.headers["x-request-id"])
    assert response.headers["x-request-id"] != hostile_headers()["X-Request-ID"]
    assert "x-trace-id" not in response.headers
    assert CANARY not in response.text
    assert current_request_id() is None
