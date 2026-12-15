"""Offline provider calls; distributed authority and real worker lifetime are distinct."""

import json
import threading
from contextlib import contextmanager
from time import monotonic, time
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import pytest
from pydantic import SecretStr
from test_generation import bundle, envelope
from test_generation import settings as generation_settings
from test_native_generation_stream import Pieces, successful_stream
from test_retrieval_organizer import candidate

from app.access.context import AccessContext, access_scope
from app.embeddings.contracts import BatchLimits, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding
from app.embeddings.service import EmbeddingService
from app.errors import APIError
from app.generation.dashscope import DashScopeGenerator
from app.generation.prompt import parse_answer, prepare_prompt
from app.generation.support import prepare_verification
from app.query_rewrite.dashscope import DashScopeQueryRewriter
from app.request_control import (
    RequestCancelled,
    RequestControl,
    current_control,
    request_control_scope,
)
from app.reranking.dashscope import DashScopeReranker
from app.resources import model_gate
from app.resources.model_gate import (
    ResourceAdmissionRejected,
    background_model_scope,
    model_call_scope,
)
from app.resources.models import (
    ResourceCapacityExceeded,
    ResourceLeaseLost,
    ResourceRateLimited,
    ResourceUnavailable,
)


class Lease:
    def __init__(self):
        self.released = threading.Event()
        self.renewed = threading.Event()
        self.check_error = self.renew_error = None
        self.events = []

    def check(self):
        self.events.append("check")
        if self.check_error:
            raise self.check_error

    def renew(self):
        self.renewed.set()
        if self.renew_error:
            raise self.renew_error

    def release(self):
        self.events.append("release")
        self.released.set()


@pytest.fixture
def gate(monkeypatch):
    scope = AccessContext(uuid4(), uuid4(), uuid4(), verified_credential_expires_at=time() + 60)
    settings = SimpleNamespace(
        resource_enabled=True,
        resource_model_timeout_seconds=1,
        resource_model_wait_seconds=0.1,
        resource_ingestion_model_wait_seconds=0.2,
        resource_heartbeat_seconds=0.02,
    )
    leases, admissions, permissions = [], [], []

    @contextmanager
    def sessions():
        yield None

    database = SimpleNamespace(access_context=scope, sessions=sessions)

    class Policy:
        def __init__(self, database):
            pass

        def require_organization(self, session):
            permissions.append("organization")

        def require_knowledge_base(self, session, identifier, action):
            permissions.append(action)

    def acquire(actor, **kwargs):
        assert actor == scope
        admissions.append(kwargs)
        kwargs["check"]()
        lease = Lease()
        leases.append(lease)
        return lease

    controller = SimpleNamespace(acquire=acquire)
    monkeypatch.setattr(model_gate, "AccessPolicy", Policy)
    monkeypatch.setattr(model_gate, "get_resource_controller", lambda settings: controller)
    return SimpleNamespace(
        settings=settings,
        database=database,
        scope=scope,
        controller=controller,
        leases=leases,
        admissions=admissions,
        permissions=permissions,
    )


def test_disabled_gate_needs_no_identity_controller_or_control(monkeypatch):
    monkeypatch.setattr(
        model_gate, "get_resource_controller", lambda _: pytest.fail("disabled Redis access")
    )
    for settings in (None, SimpleNamespace(resource_enabled=False)):
        with model_call_scope(None, settings, None) as lease:
            assert lease is None and current_control() is None


@pytest.mark.parametrize(
    ("error", "status", "code"),
    [
        (ResourceRateLimited(2.1), 429, "resource_rate_limited"),
        (ResourceCapacityExceeded(), 503, "resource_capacity_exceeded"),
        (ResourceUnavailable(), 503, "resource_unavailable"),
    ],
)
def test_admission_rejection_prevents_body_and_has_safe_retry_header(gate, error, status, code):
    def reject(*args, **kwargs):
        kwargs["check"]()
        raise error

    gate.controller.acquire = reject
    with pytest.raises(ResourceAdmissionRejected) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()):
            pytest.fail("denied admission ran paid reservation")
    assert failed.value.status_code == status and failed.value.code == code
    assert int(failed.value.headers["Retry-After"]) >= 1
    assert current_control() is None


def test_local_control_preserves_verified_expiry_and_releases_after_body(gate):
    with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
        control = current_control()
        assert 0 < control.remaining_seconds() <= 1
        assert control.credential_deadline is not None
        assert not lease.released.is_set()
        assert "read" in gate.permissions
    assert lease.released.is_set() and current_control() is None
    assert gate.admissions[0]["kind"] == "model"


def test_additional_lease_guard_survives_source_set_guard(gate):
    control, source_checks = RequestControl(2), []
    with request_control_scope(control):
        with pytest.raises(RequestCancelled) as failed:
            with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
                control.set_guard(lambda: source_checks.append("source"))
                control.checkpoint()
                assert source_checks == ["source"]
                lease.check_error = ResourceLeaseLost()
                control.checkpoint()
        assert failed.value.code == "resource_lease_lost"
        assert control.reason == "resource_lease_lost"
        assert lease.released.is_set()


def test_retired_guard_copied_by_another_thread_cannot_check_released_model_lease():
    control, entered, resume, checked, failures = (
        RequestControl(3),
        threading.Event(),
        threading.Event(),
        [],
        [],
    )

    def slow_guard():
        entered.set()
        assert resume.wait(2)

    control.add_guard(slow_guard)
    token = control.add_guard(lambda: checked.append("stale resource ownership check"))

    def caller():
        try:
            control.checkpoint()
        except Exception as exc:
            failures.append(exc)

    worker = threading.Thread(target=caller)
    worker.start()
    try:
        assert entered.wait(2), "checkpoint has copied the complete guard snapshot"
        control.unregister_guard(token)
        # A provider can now release capacity, despite an old copied guard snapshot.
    finally:
        resume.set()
        worker.join(2)
    assert not checked and not failures


@pytest.mark.parametrize("failure", [ResourceLeaseLost(), ResourceUnavailable()])
def test_heartbeat_loss_aborts_registered_connection_and_propagates(gate, failure):
    closed = threading.Event()
    with pytest.raises(RequestCancelled) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
            lease.renew_error = failure
            control = current_control()
            with control.register(closed.set):
                assert closed.wait(2), "heartbeat must cancel and close the active connection"
                control.checkpoint()
    assert failed.value.code in {"resource_lease_lost", "resource_control_unavailable"}
    assert lease.released.is_set()


def test_local_deadline_interrupts_blocked_io_without_external_transport_watchdog(gate):
    gate.settings.resource_model_timeout_seconds = 0.05
    closed = threading.Event()
    with pytest.raises(RequestCancelled) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
            with current_control().register(closed.set):
                assert closed.wait(2)
                current_control().checkpoint()
    assert failed.value.code == "stream_timeout" and lease.released.is_set()


def test_cancellation_arriving_during_final_cleanup_cannot_escape_as_success(gate):
    with pytest.raises(RequestCancelled) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
            control = current_control()
            release = lease.release

            def release_after_cancel():
                control.cancel("resource_lease_lost")
                release()

            lease.release = release_after_cancel
    assert failed.value.code == "resource_lease_lost" and lease.released.is_set()


def test_actual_worker_and_blocked_abort_owner_finish_before_capacity_release(gate):
    started, abort_entered, allow_close, allow_provider, finished = (
        threading.Event() for _ in range(5)
    )
    errors = []

    def close_connection():
        abort_entered.set()
        assert allow_close.wait(3)

    def native_worker():
        try:
            with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
                lease.renew_error = ResourceLeaseLost()
                with current_control().register(close_connection):
                    started.set()
                    assert allow_provider.wait(3)
        except RequestCancelled as exc:
            errors.append(exc.code)
        finally:
            finished.set()

    worker = threading.Thread(target=native_worker)
    worker.start()
    try:
        assert started.wait(2) and abort_entered.wait(2)
        lease = gate.leases[0]
        assert not lease.released.is_set()
        allow_provider.set()
        assert not finished.wait(0.05)
        assert not lease.released.is_set(), "blocked abort still owns the connection"
    finally:
        allow_provider.set()
        allow_close.set()
        worker.join(3)
    assert finished.is_set() and lease.released.is_set()
    assert errors == ["resource_lease_lost"]


def test_background_wait_checks_durable_claim_and_current_write_authority(gate):
    claims = []
    with access_scope(gate.scope), background_model_scope(gate.settings, lambda: claims.append(1)):
        with model_call_scope(gate.database, gate.settings, uuid4()):
            assert len(claims) >= 2 and "write" in gate.permissions
            assert gate.admissions[0]["wait_seconds"] == 0.2
            assert current_control().remaining_seconds() > 1


def test_revoked_job_guard_stops_acquisition_before_any_reservation(gate):
    def revoked():
        raise APIError(409, "ingestion_lease_lost", "fixture revoked job")

    with access_scope(gate.scope), background_model_scope(gate.settings, revoked):
        with pytest.raises(APIError) as failed:
            with model_call_scope(gate.database, gate.settings, uuid4()):
                pytest.fail("lost durable claim entered paid body")
    assert failed.value.code == "ingestion_lease_lost"
    assert not gate.leases


def test_embedding_each_batch_has_one_admission_and_settles_before_release(gate):
    events = []

    class Budget:
        database, job_id = gate.database, uuid4()

        def reserve(self, *args):
            assert len(gate.leases) == len(events) // 2 + 1
            assert not gate.leases[-1].released.is_set()
            events.append("reserve")
            return uuid4()

        def finish(self, identifier, tokens, *, settle):
            assert not gate.leases[-1].released.is_set()
            assert settle and tokens > 0
            events.append("finish")

    def handler(request):
        texts = json.loads(request.content)["input"]["texts"]
        return httpx2.Response(
            200,
            json={
                "usage": {"total_tokens": len(texts)},
                "output": {
                    "embeddings": [
                        {"text_index": i, "embedding": [1.0] * 64} for i in range(len(texts))
                    ]
                },
            },
        )

    provider = DashScopeEmbedding(
        "https://dashscope.aliyuncs.com",
        "offline-fixture",
        Budget(),
        dimensions=64,
        transport=httpx2.MockTransport(handler),
        settings=gate.settings,
    )
    try:
        result = EmbeddingService(provider, BatchLimits(max_items=10, max_input_tokens=8192)).run(
            [EmbeddingInput(str(i), f"fixture-{i}") for i in range(11)], "document"
        )
    finally:
        provider.close()
    assert result.request_count == len(gate.leases) == 2
    assert events == ["reserve", "finish", "reserve", "finish"]
    assert all(lease.released.is_set() for lease in gate.leases)


def test_embedding_lease_loss_during_native_read_keeps_uncertain_fee_without_retry(gate):
    requests, finalizations = [], []

    class Body(httpx2.SyncByteStream):
        def __init__(self):
            self.closed = threading.Event()

        def __iter__(self):
            gate.leases[0].renew_error = ResourceUnavailable()
            assert self.closed.wait(2), "lease loss must close the native response"
            raise httpx2.ReadError("fixture connection interrupted")
            yield b""  # pragma: no cover

        def close(self):
            self.closed.set()

    class Budget:
        database, job_id = gate.database, uuid4()

        def reserve(self, *args):
            return uuid4()

        def finish(self, identifier, tokens, *, settle):
            assert not gate.leases[0].released.is_set()
            finalizations.append((tokens, settle))

    body = Body()

    def handler(request):
        requests.append(request)
        return httpx2.Response(200, stream=body)

    provider = DashScopeEmbedding(
        "https://dashscope.aliyuncs.com",
        "offline-fixture",
        Budget(),
        transport=httpx2.MockTransport(handler),
        settings=gate.settings,
    )
    try:
        with pytest.raises(RequestCancelled) as failed:
            provider.embed(("fixture",), "query")
        assert failed.value.code == "resource_control_unavailable"
        assert finalizations == [(None, False)] and len(requests) == 1
        assert gate.leases[0].released.is_set() and body.closed.is_set()
    finally:
        provider.close()


def test_factory_is_lazy_and_process_local(monkeypatch):
    settings, created, closed, pid = SimpleNamespace(), [], [], [910001]

    class Controller:
        def __init__(self, settings):
            created.append(self)

        def close(self):
            closed.append(self)

    monkeypatch.setattr(model_gate, "ResourceController", Controller)
    monkeypatch.setattr(model_gate.os, "getpid", lambda: pid[0])
    first = model_gate.get_resource_controller(settings)
    assert model_gate.get_resource_controller(settings) is first
    pid[0] = 910002
    second = model_gate.get_resource_controller(settings)
    assert second is not first and len(created) == 2
    model_gate.close_resource_controllers()
    assert closed == [second]
    pid[0] = 910001
    model_gate.close_resource_controllers()
    assert closed == [second, first]


def test_completed_worker_task_retires_only_its_settings_controller(monkeypatch):
    first_settings, other_settings, closed = SimpleNamespace(), SimpleNamespace(), []

    class Controller:
        def __init__(self, settings):
            self.settings = settings

        def close(self):
            closed.append(self.settings)

    monkeypatch.setattr(model_gate, "ResourceController", Controller)
    monkeypatch.setattr(model_gate.os, "getpid", lambda: 910003)
    first = model_gate.get_resource_controller(first_settings)
    other = model_gate.get_resource_controller(other_settings)
    model_gate.close_resource_controller(first_settings)
    model_gate.close_resource_controller(first_settings)
    assert closed == [first_settings]
    assert model_gate.get_resource_controller(other_settings) is other
    assert model_gate.get_resource_controller(first_settings) is not first
    model_gate.close_resource_controllers()


def test_application_controller_retains_do_not_close_another_settings_owner(monkeypatch):
    settings, other_settings, closed = (
        SimpleNamespace(name="first"),
        SimpleNamespace(name="other"),
        [],
    )

    class Controller:
        def __init__(self, settings):
            self.settings = settings

        def close(self):
            closed.append(self.settings.name)

    monkeypatch.setattr(model_gate, "ResourceController", Controller)
    monkeypatch.setattr(model_gate.os, "getpid", lambda: 910004)
    first = model_gate.retain_resource_controller(settings)
    other = model_gate.retain_resource_controller(other_settings)
    assert first is not other
    model_gate.close_resource_controller(settings)
    assert closed == ["first"]
    assert model_gate.get_resource_controller(other_settings) is other
    model_gate.close_resource_controller(other_settings)
    assert closed == ["first", "other"]


def test_two_application_owners_of_same_settings_close_only_after_last_drain(monkeypatch):
    settings, closed = SimpleNamespace(), []

    class Controller:
        def __init__(self, settings):
            pass

        def close(self):
            closed.append(True)

    monkeypatch.setattr(model_gate, "ResourceController", Controller)
    monkeypatch.setattr(model_gate.os, "getpid", lambda: 910005)
    first = model_gate.retain_resource_controller(settings)
    assert model_gate.retain_resource_controller(settings) is first
    # Provider access does not itself retain an application owner.
    assert model_gate.get_resource_controller(settings) is first
    model_gate.close_resource_controller(settings)
    assert closed == [] and model_gate.get_resource_controller(settings) is first
    model_gate.close_resource_controller(settings)
    assert closed == [True]


def test_expired_verified_credential_prevents_acquisition(gate):
    expired = AccessContext(uuid4(), uuid4(), verified_credential_expires_at=time() - 1)
    gate.database.access_context = expired
    gate.controller.acquire = lambda *args, **kwargs: kwargs["check"]()
    before = monotonic()
    with pytest.raises(RequestCancelled) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()):
            pytest.fail("expired actor entered provider")
    assert failed.value.code == "auth_expired" and monotonic() - before < 1


@pytest.mark.parametrize("operation", ["answer", "verify", "rewrite", "stream", "rerank"])
def test_all_native_paid_entrypoints_admit_before_reservation_and_release_after_settlement(
    gate, monkeypatch, operation
):
    settings = generation_settings(
        resource_enabled=True,
        control_redis_url=SecretStr("rediss://fixture:fixture@fixture.invalid:6379/0"),
        resource_key_secret=SecretStr("fixture-" + "x" * 32),
    )
    events = []

    class Budget:
        def __init__(self, *args):
            pass

        def reserve_generation(self, *args):
            assert len(gate.leases) == 1 and not gate.leases[0].released.is_set()
            events.append("reserve")
            return uuid4()

        reserve_rerank = reserve_generation

        def finish_generation(self, identifier, usage, **outcome):
            assert not gate.leases[0].released.is_set()
            assert usage is not None
            events.append("settle")

        finish_rerank = finish_generation

    monkeypatch.setattr("app.generation.dashscope.GenerationBudget", Budget)
    monkeypatch.setattr("app.reranking.dashscope.RerankBudget", Budget)
    prompt = prepare_prompt(bundle(), 48000)

    def handler(request):
        assert events == ["reserve"] and not gate.leases[0].released.is_set()
        if operation == "stream":
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=Pieces(successful_stream()),
            )
        if operation == "verify":
            content = json.dumps(
                {
                    "evidence_sufficient": True,
                    "conflict": False,
                    "claims": [{"claim_id": "C1", "supported": True}],
                }
            )
            return httpx2.Response(200, json=envelope(content))
        if operation == "rewrite":
            return httpx2.Response(200, json=envelope('{"queries":["住宿报销限额"]}'))
        if operation == "rerank":
            return httpx2.Response(
                200,
                json={
                    "request_id": "fixture-rerank",
                    "usage": {"total_tokens": 3},
                    "output": {"results": [{"index": 0, "relevance_score": 0.9}]},
                },
            )
        return httpx2.Response(200, json=envelope())

    transport = httpx2.MockTransport(handler)
    if operation == "rewrite":
        DashScopeQueryRewriter(gate.database, settings, transport).rewrite("住宿上限？", uuid4())
    elif operation == "rerank":
        DashScopeReranker(gate.database, settings, transport).rerank(
            "住宿上限？", [candidate("其他城市住宿报销上限为 350 元。")], uuid4()
        )
    else:
        generator = DashScopeGenerator(gate.database, settings, transport)
        if operation == "stream":
            generator.generate_stream(prompt, uuid4(), lambda _: None)
        elif operation == "verify":
            answer = parse_answer(envelope()["output"]["choices"][0]["message"]["content"], ("E1",))
            generator.verify(prepare_verification(bundle(), answer, 48000), uuid4())
        else:
            generator.generate(prompt, uuid4())
    assert events == ["reserve", "settle"] and len(gate.leases) == 1
    assert gate.leases[0].released.is_set()
