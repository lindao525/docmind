"""In-memory lifecycle races; no services, credentials, paid calls, or sleeps."""

import asyncio
import socket
import threading
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from types import SimpleNamespace
from uuid import uuid4

import pytest
from starlette.requests import Request

import app.access.http as access_http_module
import app.request_control as control_module
from app.access.context import AccessContext, access_scope, current_scope
from app.access.http import AccessContextMiddleware, OIDCAccessProvider
from app.request_control import (
    RequestCancelled,
    RequestControl,
    abort_response,
    checkpoint,
    checkpoint_limits,
    current_control,
    emit_progress,
    request_control_scope,
)


@pytest.fixture
def clock(monkeypatch):
    values = {"mono": 100.0, "wall": 1000.0}
    monkeypatch.setattr(control_module, "monotonic", lambda: values["mono"])
    monkeypatch.setattr(control_module, "time", lambda: values["wall"])
    return values


def test_scope_restores_parent_and_explicit_context_copy_reaches_worker():
    checkpoint()
    emit_progress("retrieval", count=1)
    control = RequestControl(100)
    nested = RequestControl(200)
    identity = AccessContext(uuid4(), uuid4(), verified_credential_expires_at=1234)
    with request_control_scope(control), access_scope(identity):
        with request_control_scope(nested):
            assert current_control() is nested
        assert current_control() is control
        context = copy_context()
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(
                context.run, lambda: (current_control(), current_scope())
            ).result() == (
                control,
                identity,
            )
    assert current_control() is None
    assert replace(identity, knowledge_base_id=uuid4()).verified_credential_expires_at == 1234


def test_async_to_thread_propagates_control():
    control = RequestControl(100)

    async def execute():
        with request_control_scope(control):
            return await asyncio.to_thread(current_control)

    assert asyncio.run(execute()) is control


@pytest.mark.parametrize(
    "kwargs,advance,reason",
    [
        ({"deadline_seconds": 10, "first_content_timeout_seconds": 20}, 10, "stream_timeout"),
        (
            {"deadline_seconds": 20, "first_content_timeout_seconds": 5},
            5,
            "stream_first_content_timeout",
        ),
        ({"deadline_seconds": 20, "credential_expires_at": 1003}, 3, "auth_expired"),
        ({"deadline_seconds": 20, "credential_expires_at": 999}, 0, "auth_expired"),
    ],
)
def test_earliest_deadline_is_enforced_with_stable_reason(clock, kwargs, advance, reason):
    control = RequestControl(**kwargs)
    control.start_first_content()
    clock["mono"] += advance
    with pytest.raises(RequestCancelled) as error:
        control.checkpoint()
    assert error.value.code == reason
    assert isinstance(error.value, Exception)
    assert control.cancel_event.is_set()
    control.cancel("stream_cancelled")
    assert control.reason == reason


def test_first_content_disarms_only_first_content_timeout(clock):
    control = RequestControl(20, first_content_timeout_seconds=5)
    control.start_first_content()
    control.mark_first_content()
    clock["mono"] += 10
    control.checkpoint()
    assert control.has_first_content
    clock["mono"] += 10
    with pytest.raises(RequestCancelled, match="总时限"):
        control.checkpoint()


def test_verified_expiry_uses_monotonic_time_and_cannot_follow_wall_clock_backwards(clock):
    control = RequestControl(100, credential_expires_at=1004)
    assert control.remaining_seconds() == 4
    clock["wall"] = -100000
    clock["mono"] += 4
    assert control.remaining_seconds() == 0
    with pytest.raises(RequestCancelled) as error:
        control.checkpoint()
    assert error.value.code == "auth_expired"


def test_first_content_is_armed_only_at_generation_and_cannot_be_extended(clock):
    control = RequestControl(100, first_content_timeout_seconds=5)
    clock["mono"] += 20
    control.checkpoint()
    assert control.first_content_deadline is None
    control.start_first_content()
    assert control.first_content_deadline == 125
    clock["mono"] += 4
    control.start_first_content()
    assert control.first_content_deadline == 125
    control.checkpoint()
    clock["mono"] += 1
    with pytest.raises(RequestCancelled) as error:
        control.checkpoint()
    assert error.value.code == "stream_first_content_timeout"


@pytest.mark.parametrize(
    "case,reason",
    [
        ("cancel", "stream_cancelled"),
        ("total", "stream_timeout"),
        ("expiry", "auth_expired"),
        ("first_content", "stream_first_content_timeout"),
    ],
)
def test_limits_only_checkpoint_enforces_all_limits_without_calling_guard(clock, case, reason):
    checkpoint_limits()  # Unbound ordinary requests remain unaffected.
    control = RequestControl(
        2 if case == "total" else 100,
        credential_expires_at=1002 if case == "expiry" else None,
        first_content_timeout_seconds=2,
    )
    control.set_guard(lambda: pytest.fail("Limits-only checkpoint must not run a database guard"))
    if case == "first_content":
        control.start_first_content()
    if case == "cancel":
        control.cancel()
    clock["mono"] += 2
    with request_control_scope(control), pytest.raises(RequestCancelled) as error:
        checkpoint_limits()
    assert error.value.code == reason
    assert control.cancel_event.is_set()


def test_limits_watchdog_can_cancel_while_another_threads_guard_is_blocked(clock):
    control = RequestControl(10)
    entered, release = threading.Event(), threading.Event()

    def guard():
        entered.set()
        assert release.wait(5), "Test must release the guard"

    control.set_guard(guard)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(control.checkpoint)
        try:
            assert entered.wait(5)
            clock["mono"] += 10
            with pytest.raises(RequestCancelled) as error:
                control.checkpoint_limits()
            assert error.value.code == "stream_timeout"
        finally:
            release.set()
        # The full worker checkpoint checks limits again after the guard returns.
        with pytest.raises(RequestCancelled) as error:
            future.result(timeout=5)
        assert error.value.code == "stream_timeout"


def test_cancel_does_not_run_closers_and_abort_runs_them_outside_calling_loop():
    control = RequestControl(100)
    closed_on = []
    control.register_close(lambda: closed_on.append(threading.get_ident()))

    async def execute():
        loop_thread = threading.get_ident()
        control.cancel()
        assert closed_on == []
        await asyncio.to_thread(control.abort)
        assert closed_on and closed_on[0] != loop_thread

    asyncio.run(execute())
    control.abort()
    assert len(closed_on) == 1


def test_cancel_register_abort_races_close_each_resource_once():
    for _ in range(30):
        control = RequestControl(100)
        barrier = threading.Barrier(9)
        closed = []
        lock = threading.Lock()

        def register(index):
            barrier.wait()

            def close():
                with lock:
                    closed.append(index)

            control.register_close(close)

        def cancel():
            barrier.wait()
            control.cancel()
            control.abort()

        with ThreadPoolExecutor(max_workers=9) as pool:
            futures = [pool.submit(register, index) for index in range(8)]
            futures.append(pool.submit(cancel))
            for future in futures:
                future.result(timeout=5)
        control.abort()
        assert sorted(closed) == list(range(8))


def test_late_register_closes_before_operation_and_abort_survives_broken_closer():
    control = RequestControl(100)
    closed = []

    def broken():
        raise RuntimeError("close failed")

    control.register_close(broken)
    control.register_close(lambda: closed.append("existing"))
    control.cancel()
    control.abort()
    with pytest.raises(RequestCancelled), control.register(lambda: closed.append("late")):
        pytest.fail("Operation must not start after cancellation")
    control.abort()
    assert closed == ["existing", "late"]


def test_unregistered_resource_is_not_aborted_and_scope_unregisters_on_error():
    control = RequestControl(100)
    closed = []
    token = control.register_close(lambda: closed.append(1))
    control.unregister_close(token)
    with pytest.raises(RuntimeError), control.register(lambda: closed.append(2)):
        raise RuntimeError("provider work failed")
    control.cancel()
    control.abort()
    assert closed == []


def test_guard_is_reentrant_without_locking_and_cancellation_during_guard_is_seen():
    control = RequestControl(100)
    checks = []

    def guard():
        checks.append(1)
        checkpoint()

    control.set_guard(guard)
    with request_control_scope(control):
        checkpoint()
    assert checks == [1]
    control.set_guard(lambda: control.cancel("auth_expired"))
    with pytest.raises(RequestCancelled) as error:
        control.checkpoint()
    assert error.value.code == "auth_expired"


def test_guard_time_is_included_and_error_does_not_disable_future_guard(clock):
    control = RequestControl(20)

    def guard():
        clock["mono"] += 30

    control.set_guard(guard)
    with pytest.raises(RequestCancelled) as error:
        control.checkpoint()
    assert error.value.code == "stream_timeout"

    control = RequestControl(100)
    control.set_guard(lambda: (_ for _ in ()).throw(RuntimeError("scope revoked")))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="scope revoked"):
            control.checkpoint()


def test_progress_contains_only_safe_counts_and_obeys_cancellation():
    control = RequestControl(100)
    events = []
    control.set_emitter(lambda stage, **counts: events.append((stage, counts)))
    with request_control_scope(control):
        emit_progress("retrieval_completed", candidates=3)
        with pytest.raises(ValueError):
            emit_progress("retrieval_completed", excerpt="sensitive")
        with pytest.raises(ValueError):
            emit_progress("unbounded/private prompt", count=1)
        control.cancel()
        with pytest.raises(RequestCancelled):
            emit_progress("generation")
    assert events == [("retrieval_completed", {"candidates": 3})]


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), True])
def test_invalid_resource_limits_are_rejected(value):
    with pytest.raises(ValueError):
        RequestControl(value)


@pytest.mark.parametrize("value", [float("inf"), float("nan"), True])
def test_invalid_credential_expiry_is_rejected(value):
    with pytest.raises(ValueError):
        RequestControl(10, credential_expires_at=value)


@pytest.mark.parametrize("mode", ["socket", "no_extension", "unavailable_socket"])
def test_abort_response_always_closes_and_attempts_public_socket_shutdown(mode):
    calls = []

    def shutdown(value):
        calls.append(("shutdown", value))
        if mode == "unavailable_socket":
            raise OSError("already closed")

    response = SimpleNamespace(
        extensions=(
            {}
            if mode == "no_extension"
            else {
                "network_stream": SimpleNamespace(
                    get_extra_info=lambda name: SimpleNamespace(shutdown=shutdown)
                )
            }
        ),
        close=lambda: calls.append("closed"),
    )
    abort_response(response)
    assert calls[-1] == "closed"
    if mode != "no_extension":
        assert calls[0] == ("shutdown", socket.SHUT_RDWR)


def test_oidc_provider_passes_only_verified_expiry_to_selected_scope(monkeypatch):
    principal, organization, knowledge_base = uuid4(), uuid4(), uuid4()
    expiry = 1234567890

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def scalar(self, _statement):
            return SimpleNamespace(id=principal, active=True)

        def scalars(self, _statement):
            return [organization]

    database = SimpleNamespace(sessions=Session)
    application = SimpleNamespace(
        state=SimpleNamespace(document_storage=SimpleNamespace(database=database))
    )
    verifier = SimpleNamespace(
        verify=lambda _token: SimpleNamespace(
            issuer="https://verified.example/realm",
            subject="verified-subject",
            verified_credential_expires_at=expiry,
        )
    )
    settings = SimpleNamespace(oidc_max_token_bytes=16384, access_mode="oidc")
    provider = OIDCAccessProvider(application, settings, verifier)

    class Policy:
        def __init__(self, _database):
            pass

        def require_organization(self, _session):
            assert current_scope().verified_credential_expires_at == expiry

        def require_knowledge_base(self, _session, selected):
            assert selected == knowledge_base
            assert current_scope().verified_credential_expires_at == expiry

    monkeypatch.setattr(access_http_module, "AccessPolicy", Policy)
    middleware = AccessContextMiddleware(None, application, settings, provider)
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"authorization", b"Bearer opaque-unparsed-access-token"),
                (b"x-docmind-organization-id", str(organization).encode()),
                (b"x-docmind-knowledge-base-id", str(knowledge_base).encode()),
            ],
        }
    )
    context = middleware._resolve(request)
    assert context.verified_credential_expires_at == expiry
    assert context.knowledge_base_id == knowledge_base
