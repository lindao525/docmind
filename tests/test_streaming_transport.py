"""Real ASGI messages and managed threads; no external model or service calls."""

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import access_scope, current_scope, legacy_context
from app.access.http import AccessContextMiddleware
from app.errors import APIError, register_error_handlers
from app.generation.router import router
from app.generation.streaming import AnswerStreamManager
from app.request_control import current_control
from scripts import stream_answer as cli


def limits(**overrides):
    values = dict(
        generation_max_parallel=1,
        stream_total_timeout_seconds=3,
        stream_first_content_timeout_seconds=1,
        stream_heartbeat_seconds=0.02,
        stream_send_timeout_seconds=0.1,
        stream_slow_consumer_seconds=0.1,
        stream_queue_events=2,
        stream_queue_bytes=4096,
        stream_max_event_bytes=2048,
        stream_shutdown_timeout_seconds=0.2,
        stream_max_events=100,
        stream_max_total_bytes=16384,
        stream_draft_enabled=True,
    )
    return SimpleNamespace(**(values | overrides))


class Admission:
    def __init__(self, service):
        self.service = service
        self.released = False

    def release(self):
        if not self.released:
            self.released = True
            self.service.slots.release()
            self.service.history.append("released")


class Result:
    def model_dump(self, **kwargs):
        return {"answer": "完整核验回答", "citations": [], "status": "answered"}


class Service:
    def __init__(self, behavior=None):
        self.slots = threading.BoundedSemaphore(1)
        self.history = []
        self.behavior = behavior
        self.admission = None
        self.control = None

    def reserve(self, request_id):
        if not self.slots.acquire(blocking=False):
            raise APIError(503, "generation_busy", "busy")
        self.admission = Admission(self)
        return self.admission

    def preflight(self, body):
        self.history.append(("preflight", current_scope().principal_id))
        assert current_control() is not None

    def answer_stream(self, body, *, request_id, admission, on_event, draft_enabled):
        self.control = current_control()
        self.history.append(("worker", current_scope().principal_id))
        if self.behavior:
            self.behavior(self, on_event)
        else:
            on_event("progress", {"stage": "retrieving", "count": 2})
            on_event("draft_delta", {"text": "临时草稿"})
        self.history.append("worker_finished")
        return Result()

    def record_delivery(self, result, decision):
        self.history.append(("delivery", decision))


def events(messages):
    chunks = b"".join(m.get("body", b"") for m in messages)
    result = []
    for block in chunks.decode().split("\n\n"):
        if not block or block.startswith(":"):
            continue
        lines = block.splitlines()
        result.append((lines[1][7:], json.loads(lines[2][6:])))
    return result


def assert_cli_error_complete(messages):
    decoder, state = cli.SSEDecoder(), cli.AnswerStream()
    for message in messages:
        for item in decoder.feed(message.get("body", b"")):
            state.consume(item)
    decoder.finish()
    state.finish()
    assert state.terminal == "error" and state.done
    emitted = events(messages)
    assert [data["sequence"] for _, data in emitted] == list(range(1, len(emitted) + 1))


async def wire(response, messages, *, spec="2.4", send_hook=None, incoming=None):
    incoming = incoming or asyncio.Queue()

    async def send(message):
        if send_hook:
            await send_hook(message)
        messages.append(message)

    async def receive():
        return await incoming.get()

    await response({"type": "http", "asgi": {"spec_version": spec}}, receive, send)


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_wire_order_complete_result_and_context_no_leak(spec):
    async def scenario():
        manager, service = AnswerStreamManager(limits()), Service()
        messages = []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages, spec=spec)
        assert await manager.shutdown()
        emitted = events(messages)
        assert [kind for kind, _ in emitted] == [
            "accepted",
            "progress",
            "draft_delta",
            "final",
            "done",
        ]
        assert [data["sequence"] for _, data in emitted] == list(range(1, 6))
        assert len({data["request_id"] for _, data in emitted}) == 1
        assert emitted[-2][1]["result"]["answer"] == "完整核验回答"
        assert emitted[2][1]["unverified"] is True
        assert service.history[-2:] == [("delivery", "server_handed_off"), "released"]
        assert service.history[0][1] == service.history[1][1] == legacy_context().principal_id
        with pytest.raises(APIError):
            current_scope()
        assert current_control() is None

    asyncio.run(scenario())


def test_first_event_precedes_upstream_completion():
    async def scenario():
        gate = threading.Event()

        def behavior(service, emit):
            emit("draft_delta", {"text": "first"})
            assert gate.wait(2)

        manager, service = AnswerStreamManager(limits()), Service(behavior)
        messages = []

        async def observe(message):
            if b"draft_delta" in message.get("body", b""):
                assert "worker_finished" not in service.history
                gate.set()

        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages, send_hook=observe)
        assert await manager.shutdown()
        assert "final" in [kind for kind, _ in events(messages)]

    asyncio.run(scenario())


def test_queued_draft_revocation_is_rechecked_before_send_and_sanitized():
    async def scenario():
        revoked = threading.Event()

        def behavior(service, emit):
            def guard():
                if revoked.is_set():
                    raise APIError(404, "document_not_found", "SECRET filename SQL")

            service.control.set_guard(guard)
            emit("progress", {"stage": "checking"})
            emit("draft_delta", {"text": "SECRET draft"})

        manager, service = AnswerStreamManager(limits()), Service(behavior)
        messages = []

        async def observe(message):
            if b"event: progress" in message.get("body", b""):
                revoked.set()

        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages, send_hook=observe)
        assert await manager.shutdown()
        emitted = events(messages)
        assert [kind for kind, _ in emitted] == ["accepted", "progress", "error", "done"]
        assert emitted[-2][1]["discard_draft"] is True
        assert b"SECRET" not in b"".join(m.get("body", b"") for m in messages)
        assert_cli_error_complete(messages)

    asyncio.run(scenario())


@pytest.mark.parametrize("spec", ["2.3", "2.4"])
def test_disconnect_abort_holds_capacity_until_actual_worker_and_close_finish(spec):
    async def scenario():
        worker_gate, abort_gate = threading.Event(), threading.Event()
        started, aborted = threading.Event(), threading.Event()

        def behavior(service, emit):
            def close():
                aborted.set()
                assert abort_gate.wait(2)

            service.control.register_close(close)
            started.set()
            assert worker_gate.wait(2)

        manager, service = AnswerStreamManager(limits()), Service(behavior)
        incoming, messages = asyncio.Queue(), []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            task = asyncio.create_task(wire(response, messages, spec=spec, incoming=incoming))
            while not started.is_set():
                await asyncio.sleep(0.005)
            incoming.put_nowait({"type": "http.disconnect"})
            await task
            while not aborted.is_set():
                await asyncio.sleep(0.005)
            worker_gate.set()
            await asyncio.sleep(0.02)
            assert not service.admission.released
            with pytest.raises(APIError):
                await manager.prepare(service, object())
            abort_gate.set()
        assert await manager.shutdown()
        assert service.admission.released
        assert [kind for kind, _ in events(messages)] == ["accepted"]

    asyncio.run(scenario())


def test_shutdown_retains_then_defers_close_until_ledger_and_abort_settle():
    async def scenario():
        gate, started = threading.Event(), threading.Event()

        def behavior(service, emit):
            started.set()
            assert gate.wait(2)

        manager = AnswerStreamManager(limits(stream_shutdown_timeout_seconds=0.02))
        service, messages = Service(behavior), []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            task = asyncio.create_task(wire(response, messages))
            while not started.is_set():
                await asyncio.sleep(0.005)
            assert not await manager.shutdown()
            manager.close_when_idle(lambda: service.history.append("db_closed"))
            assert "db_closed" not in service.history
            gate.set()
            await task
            while manager.deferred_close_task is None:
                await asyncio.sleep(0.005)
            await manager.deferred_close_task
        assert service.history.index("worker_finished") < service.history.index("released")
        assert service.history[-1] == "db_closed"

    asyncio.run(scenario())


def test_send_timeout_ends_transport_without_appending_misleading_terminal_event():
    async def scenario():
        def behavior(service, emit):
            emit("draft_delta", {"text": "draft"})

        manager = AnswerStreamManager(
            limits(stream_send_timeout_seconds=0.04, stream_slow_consumer_seconds=0.02)
        )
        service, messages = Service(behavior), []

        async def slow(message):
            if b"draft_delta" in message.get("body", b""):
                await asyncio.sleep(0.08)

        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages, send_hook=slow)
        assert await manager.shutdown()
        emitted = events(messages)
        assert [kind for kind, _ in emitted] == ["accepted"]
        with pytest.raises(cli.ClientError):
            assert_cli_error_complete(messages)
        assert service.admission.released

    asyncio.run(scenario())


def test_preflight_failure_is_before_headers_and_releases_admission():
    async def scenario():
        manager, service = AnswerStreamManager(limits()), Service()

        def preflight(body):
            raise APIError(404, "document_not_found", "missing")

        service.preflight = preflight
        with access_scope(legacy_context()), pytest.raises(APIError) as caught:
            await manager.prepare(service, object())
        assert caught.value.status_code == 404
        assert await manager.shutdown()
        assert service.admission.released
        assert service.control is None

    asyncio.run(scenario())


def test_shared_synchronous_admission_blocks_stream_before_work():
    async def scenario():
        manager, service = AnswerStreamManager(limits()), Service()
        synchronous = service.reserve(uuid4())
        with access_scope(legacy_context()), pytest.raises(APIError) as caught:
            await manager.prepare(service, object())
        assert caught.value.code == "generation_busy"
        assert service.history == []
        synchronous.release()
        assert await manager.shutdown()

    asyncio.run(scenario())


@pytest.mark.parametrize("cause", ["first_content", "total", "credential"])
def test_watchdog_cancels_stalled_upstream_with_fixed_timeout(cause):
    async def scenario():
        gate = threading.Event()

        def behavior(service, emit):
            service.control.register_close(gate.set)
            if cause == "first_content":
                service.control.start_first_content()
            assert gate.wait(2)

        configuration = limits(
            stream_total_timeout_seconds=0.08 if cause == "total" else 2,
            stream_first_content_timeout_seconds=0.05,
        )
        manager, service = AnswerStreamManager(configuration), Service(behavior)
        context = legacy_context()
        if cause == "credential":
            from dataclasses import replace
            from time import time

            context = replace(context, verified_credential_expires_at=time() + 0.05)
        messages = []
        with access_scope(context):
            response = await manager.prepare(service, object())
            await wire(response, messages)
        assert await manager.shutdown()
        emitted = events(messages)
        assert [kind for kind, _ in emitted] == ["accepted", "error", "done"]
        expected = {
            "first_content": "stream_first_content_timeout",
            "total": "stream_timeout",
            "credential": "auth_expired",
        }[cause]
        assert emitted[-2][1]["code"] == expected
        assert emitted[-2][1]["discard_draft"] is True

    asyncio.run(scenario())


def test_disconnect_during_metadata_preflight_never_starts_paid_worker():
    async def scenario():
        gate, started = threading.Event(), threading.Event()
        manager, service = AnswerStreamManager(limits()), Service()

        def preflight(body):
            started.set()
            assert gate.wait(2)

        service.preflight = preflight
        incoming = asyncio.Queue()
        with access_scope(legacy_context()):
            task = asyncio.create_task(manager.prepare(service, object(), receive=incoming.get))
            while not started.is_set():
                await asyncio.sleep(0.005)
            incoming.put_nowait({"type": "http.disconnect"})
            with pytest.raises(APIError) as caught:
                await task
            assert caught.value.code == "stream_cancelled"
            assert not service.admission.released
            gate.set()
        assert await manager.shutdown()
        assert service.control is None
        assert service.admission.released

    asyncio.run(scenario())


def test_disabled_drafts_suppressed_and_output_quotas_reserve_terminal_frames():
    async def scenario():
        def behavior(service, emit):
            emit("draft_delta", {"text": "SECRET"})
            for _ in range(20):
                emit("progress", {"stage": "checking"})

        manager, service = (
            AnswerStreamManager(limits(stream_draft_enabled=False, stream_max_events=4)),
            Service(behavior),
        )
        messages = []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages)
        assert await manager.shutdown()
        emitted = events(messages)
        assert len(emitted) <= 4
        assert emitted[-2][0] == "error" and emitted[-1][0] == "done"
        assert all(kind != "draft_delta" for kind, _ in emitted)
        assert b"SECRET" not in b"".join(m.get("body", b"") for m in messages)
        assert_cli_error_complete(messages)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "headers,extra,status,code",
    [
        ({"Last-Event-ID": "3"}, {}, 400, "stream_resume_unsupported"),
        ([("Last-Event-ID", "1"), ("Last-Event-ID", "2")], {}, 400, "stream_resume_unsupported"),
        ({"X-DocMind-Request-ID": str(uuid4())}, {}, 400, "stream_request_id_reserved"),
        ({}, {"request_id": str(uuid4())}, 422, "invalid_request"),
    ],
)
def test_http_reserved_identity_and_resume_errors_precede_sse(headers, extra, status, code):
    application = FastAPI()
    register_error_handlers(application)
    application.include_router(router)
    # The refusal happens before any access to the service/admission/provider.
    with TestClient(application) as client:
        response = client.post(
            "/api/v1/answers/stream",
            json={"question": "question", "series_ids": [str(uuid4())], **extra},
            headers=headers,
        )
    assert response.status_code == status
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["code"] == code


def test_deferred_cleanup_survives_asgi_event_loop_exit():
    gate, started, closed = threading.Event(), threading.Event(), threading.Event()
    service = None

    async def scenario():
        nonlocal service

        def behavior(service, emit):
            started.set()
            assert gate.wait(2)

        manager = AnswerStreamManager(limits(stream_shutdown_timeout_seconds=0.02))
        service = Service(behavior)
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            asyncio.create_task(wire(response, []))
            while not started.is_set():
                await asyncio.sleep(0.005)
            assert not await manager.shutdown()

            def close_database():
                service.history.append("db_closed")
                closed.set()

            manager.close_when_idle(close_database)
        # asyncio.run now cancels the response task and closes its loop while the
        # real worker remains blocked. Resource cleanup must continue without it.

    asyncio.run(scenario())
    assert not closed.is_set()
    assert not service.admission.released
    gate.set()
    assert closed.wait(1)
    assert service.admission.released
    assert service.history[-3:] == [("delivery", "not_handed_off"), "released", "db_closed"]


def test_blocked_delivery_guard_cannot_extend_total_deadline_or_release_capacity():
    async def scenario():
        gate, guard_started = threading.Event(), threading.Event()

        def behavior(service, emit):
            def guard():
                if threading.current_thread().name.startswith("answer-guard"):
                    service.control.deadline = monotonic() + 0.1
                    guard_started.set()
                    assert gate.wait(2)

            service.control.set_guard(guard)
            emit("draft_delta", {"text": "draft"})

        manager = AnswerStreamManager(
            limits(stream_total_timeout_seconds=3, stream_shutdown_timeout_seconds=0.02)
        )
        service, messages = Service(behavior), []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages)
            assert guard_started.is_set()
            assert not service.admission.released
            assert not await manager.shutdown()
            gate.set()
        assert await manager.shutdown()
        assert [kind for kind, _ in events(messages)] == ["accepted", "error", "done"]
        assert events(messages)[-2][1]["code"] == "stream_timeout"

    asyncio.run(scenario())


def test_producer_database_guard_never_holds_async_consumer_queue_lock():
    async def scenario():
        gate, guard_started = threading.Event(), threading.Event()

        def behavior(service, emit):
            calls = 0

            def guard():
                nonlocal calls
                calls += 1
                if calls == 2:
                    service.control.deadline = monotonic() + 0.1
                    guard_started.set()
                    assert gate.wait(2)

            service.control.set_guard(guard)
            emit("progress", {"stage": "retrieving"})

        manager = AnswerStreamManager(
            limits(stream_total_timeout_seconds=3, stream_shutdown_timeout_seconds=0.02)
        )
        service, messages = Service(behavior), []
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages)
            assert guard_started.is_set()
            assert not gate.is_set()
            assert not await manager.shutdown()
            gate.set()
        assert await manager.shutdown()
        assert events(messages)[-2][1]["code"] == "stream_timeout"

    asyncio.run(scenario())


def test_http_generic_trace_header_cannot_choose_trusted_request_id():
    manager, service = AnswerStreamManager(limits()), Service()

    @asynccontextmanager
    async def lifespan(application):
        yield
        assert await manager.shutdown()

    application = FastAPI(lifespan=lifespan)
    application.state.answer_service = service
    application.state.answer_stream_manager = manager
    application.state.document_storage = None
    application.include_router(router)
    register_error_handlers(application)
    application.add_middleware(
        AccessContextMiddleware,
        application=application,
        settings=SimpleNamespace(access_mode="local"),
        provider=lambda request: legacy_context(),
    )
    forged = str(uuid4())
    with TestClient(application) as client:
        response = client.post(
            "/api/v1/answers/stream",
            json={"question": "question", "series_ids": [str(uuid4())]},
            headers={"X-Request-ID": forged},
        )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    emitted = events([{"body": response.content}])
    assert emitted[0][1]["request_id"] == response.headers["x-request-id"]
    assert emitted[0][1]["request_id"] != forged


@pytest.mark.parametrize("fault", ["quota", "oversized_final"])
def test_rejected_unsent_frames_do_not_consume_ids_real_cli_accepts_error(fault):
    async def scenario():
        def behavior(service, emit):
            emit("progress", {"stage": "checking"})

        manager = AnswerStreamManager(limits(stream_max_events=3 if fault == "quota" else 100))
        service, messages = Service(behavior), []
        if fault == "oversized_final":

            class OversizedResult(Result):
                def model_dump(self, **kwargs):
                    return {"answer": "x" * 3000}

            service.answer_stream = lambda *args, **kwargs: OversizedResult()
        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages)
        assert await manager.shutdown()
        assert [kind for kind, _ in events(messages)] == ["accepted", "error", "done"]
        assert_cli_error_complete(messages)

    asyncio.run(scenario())


@pytest.mark.parametrize("error_type", [RuntimeError, SQLAlchemyError])
def test_unexpected_preflight_failure_is_private_json_503_without_paid_work_or_leaked_slot(
    error_type,
):
    manager, service = AnswerStreamManager(limits()), Service()

    def fail(body):
        raise error_type("SECRET filename SQL password")

    service.preflight = fail

    @asynccontextmanager
    async def lifespan(application):
        yield
        assert await manager.shutdown()

    application = FastAPI(lifespan=lifespan)
    application.state.answer_service = service
    application.state.answer_stream_manager = manager
    application.state.document_storage = None
    application.include_router(router)
    register_error_handlers(application)
    application.add_middleware(
        AccessContextMiddleware,
        application=application,
        settings=SimpleNamespace(access_mode="local"),
        provider=lambda request: legacy_context(),
    )
    with TestClient(application) as client:
        response = client.post(
            "/api/v1/answers/stream",
            json={"question": "question", "series_ids": [str(uuid4())]},
        )
    assert response.status_code == 503
    assert response.headers["content-type"] == "application/json"
    assert response.json()["error"]["code"] == "stream_preflight_failed"
    assert "SECRET" not in response.text
    assert service.control is None
    assert service.admission.released


def test_queue_backpressure_keeps_reserved_error_capacity_and_real_cli_terminal_valid():
    async def scenario():
        observed = []
        manager = AnswerStreamManager(
            limits(stream_send_timeout_seconds=0.5, stream_slow_consumer_seconds=0.03)
        )

        def behavior(service, emit):
            for _ in range(20):
                emit("draft_delta", {"text": "draft"})
                session = manager.snapshot()[0]
                with session.condition:
                    observed.append(len(session.queue))

        service, messages = Service(behavior), []

        async def slow(message):
            if b"event: draft_delta" in message.get("body", b""):
                await asyncio.sleep(0.08)

        with access_scope(legacy_context()):
            response = await manager.prepare(service, object())
            await wire(response, messages, send_hook=slow)
        assert await manager.shutdown()
        assert max(observed) <= manager.settings.stream_queue_events
        assert events(messages)[-2][1]["code"] == "stream_slow_consumer"
        assert_cli_error_complete(messages)

    asyncio.run(scenario())
