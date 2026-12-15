"""Real private answer reuse + PG ledger + native indexes + Redis, fake model HTTP."""

import asyncio
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from time import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_answer_cache_snapshot import cache_case as cache_case
from test_stream_answer_e2e import ledger, run_stream
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.answer_cache.storage import CacheUnavailable
from app.database import KnowledgeBaseMembershipRow, OrganizationMembershipRow, PrincipalRow
from app.errors import APIError
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from app.generation.streaming import AnswerStreamManager
from app.main import create_app
from app.resources.model_gate import close_resource_controllers
from app.resources.models import ResourceUnavailable
from scripts import stream_answer as cli


@pytest.fixture
def controlled(cache_case, monkeypatch):
    case = cache_case
    settings = case.service.settings.model_copy(
        update={
            "resource_enabled": True,
            "answer_cache_enabled": True,
            "resource_namespace": "int-" + uuid4().hex,
            "answer_cache_namespace": "int_" + uuid4().hex,
            "resource_request_principal_burst": 1000,
            "resource_request_organization_burst": 1000,
            "resource_request_global_burst": 1000,
            "resource_model_principal_burst": 1000,
            "resource_model_organization_burst": 1000,
            "resource_model_global_burst": 1000,
            "resource_request_principal_capacity": 8,
            "resource_request_organization_capacity": 8,
            "resource_request_global_capacity": 8,
            "stream_draft_enabled": False,
        }
    )
    case.service.generator.settings = settings
    case.service = AnswerService(case.service.retrieval, case.service.generator, settings)
    case.settings = settings
    controller = case.service.resource_controller
    cache = case.service.answer_cache
    assert controller is not None and cache is not None
    controller.check()
    cache.storage.check()
    control_keys, body_keys = set(), set()
    real_keys, real_fences = controller._keys, controller._fence_keys
    real_body_key = cache.storage.key

    def track_keys(*args, **kwargs):
        keys = real_keys(*args, **kwargs)
        control_keys.update(keys)
        return keys

    def track_fences(*args, **kwargs):
        keys = real_fences(*args, **kwargs)
        control_keys.update(keys)
        return keys

    def track_body(*args, **kwargs):
        key = real_body_key(*args, **kwargs)
        body_keys.add(key)
        return key

    monkeypatch.setattr(controller, "_keys", track_keys)
    monkeypatch.setattr(controller, "_fence_keys", track_fences)
    monkeypatch.setattr(cache.storage, "key", track_body)
    try:
        yield case
    finally:
        control_client = controller._redis()
        if control_keys:
            control_client.delete(*control_keys)
        cache_client = cache.storage.client
        if body_keys:
            cache_client.delete(*body_keys)
        cache.close()
        close_resource_controllers()
        controller.close()


def row_state(case, request_id):
    return [
        (str(row.id), row.status, row.reported_tokens, row.details)
        for row in ledger(case.vectors, request_id)
    ]


def test_sync_cache_hit_has_new_ids_zero_ledger_and_preserves_origin(controlled):
    case = controlled
    first = case.service.answer(case.request)
    old = row_state(case, first.request_id)
    calls = len(case.calls), len(case.query.calls)
    second = case.service.answer(case.request)
    assert first.cache.state == "miss" and first.cache.reason == "stored"
    assert second.cache.state == "hit" and second.cache.new_model_requests == 0
    assert first.request_id != second.request_id == second.retrieval.request_id
    assert second.generation is second.verification is None
    assert second.retrieval.query_rewrite is second.retrieval.reranking is None
    assert second.retrieval.model_requests == second.retrieval.model_input_tokens == 0
    assert second.cache.provenance.origin_request_id == first.request_id
    assert second.cache.provenance.generation == first.generation
    assert second.cache.provenance.verification == first.verification
    assert second.answer == first.answer and second.claims == first.claims
    assert (len(case.calls), len(case.query.calls)) == calls
    assert ledger(case.vectors, second.request_id) == []
    case.service.record_delivery(second)
    assert row_state(case, first.request_id) == old


def test_refresh_and_bypass_are_explicit_new_computation(controlled):
    case = controlled
    first = case.service.answer(case.request)
    bypass = case.service.answer(case.request.model_copy(update={"cache_mode": "bypass"}))
    assert bypass.cache.state == "bypass"
    hit = case.service.answer(case.request)
    assert hit.cache.provenance.origin_request_id == first.request_id
    refresh = case.service.answer(case.request.model_copy(update={"cache_mode": "refresh"}))
    assert refresh.cache.state == "miss" and refresh.cache.reason == "stored"
    hit = case.service.answer(case.request)
    assert hit.cache.provenance.origin_request_id == refresh.request_id
    assert len(case.calls) == 6


def test_warm_sse_and_sync_hit_need_no_model_slot_and_emit_no_draft(controlled):
    case = controlled
    first = case.service.answer(case.request)
    count = len(case.calls)
    case.service.resource_controller.settings = case.settings.model_copy(
        update={"resource_model_principal_capacity": 2}
    )
    model_leases = [
        case.service.resource_controller.acquire(
            legacy_context(),
            kind="model",
            request_id=uuid4(),
        )
        for _ in range(2)
    ]
    stop_renewal, renewal_errors = threading.Event(), []

    def retain_busy_models():
        while not stop_renewal.wait(1):
            try:
                for lease in model_leases:
                    lease.renew()
            except Exception as exc:
                renewal_errors.append(type(exc).__name__)
                return

    renewal = threading.Thread(target=retain_busy_models)
    renewal.start()
    # Fill every local model slot. Hits must retain bounded request admission only.
    held = []
    while case.service.slots.acquire(blocking=False):
        held.append(True)
    try:
        sync = case.service.answer(case.request)
        assert sync.cache.state == "hit"

        async def scenario():
            manager = AnswerStreamManager(case.settings)
            try:
                session, frames = await run_stream(manager, case.service, case.request)
                assert session.result.cache.state == "hit"
                names = [event for event, value in frames]
                assert names[0] == "accepted" and names[-2:] == ["final", "done"]
                assert "draft_delta" not in names
                parser = cli.AnswerStream()
                for event, value in frames:
                    import json

                    parser.consume(cli.Frame(event, str(value["sequence"]), json.dumps(value)))
                parser.finish()
                assert parser.result.cache.provenance.origin_request_id == first.request_id
                assert ledger(case.vectors, session.request_id) == []
            finally:
                await manager.shutdown()

        asyncio.run(scenario())
        assert len(case.calls) == count
        for lease in model_leases:
            lease.check()
        assert not renewal_errors
    finally:
        stop_renewal.set()
        renewal.join()
        for _ in held:
            case.service.slots.release()
        for lease in model_leases:
            lease.release()


def test_authorized_principals_have_distinct_cache_and_revocation_rejects(controlled):
    case = controlled
    first = case.service.answer(case.request)
    principal = uuid4()
    actor = legacy_context()
    kb = actor.default_knowledge_base_id
    with case.vectors.database.sessions.begin() as session:
        session.add(PrincipalRow(id=principal, display_name="cache synthetic reader", active=True))
        session.flush()
        session.add(
            OrganizationMembershipRow(
                organization_id=actor.organization_id,
                principal_id=principal,
                role="member",
                active=True,
            )
        )
        session.flush()
        session.add(
            KnowledgeBaseMembershipRow(
                organization_id=actor.organization_id,
                knowledge_base_id=kb,
                principal_id=principal,
                role="reader",
                active=True,
            )
        )
    with access_scope(replace(actor, principal_id=principal)):
        second = case.service.answer(case.request)
        assert second.cache.state == "miss" and second.request_id != first.request_id
        hit = case.service.answer(case.request)
        assert hit.cache.provenance.origin_request_id == second.request_id
        with case.vectors.database.sessions.begin() as session:
            row = session.get(KnowledgeBaseMembershipRow, (kb, principal))
            row.active = False
        calls = len(case.calls)
        with pytest.raises(APIError) as error:
            case.service.answer(case.request)
        assert error.value.status_code in (403, 404)
        assert len(case.calls) == calls


def test_singleflight_waiter_holds_request_slot_without_model_or_new_fees(controlled, monkeypatch):
    case = controlled
    leader_ready = Future()
    follower_waiting, release = threading.Event(), threading.Event()
    real_compute = case.service._compute
    controller = case.service.resource_controller
    real_lock = controller.lock
    first_id, second_id = uuid4(), uuid4()
    # Preparation has the service's real request deadline. It includes authorization
    # and snapshot reads, rather than an unrelated ten-second model-entry deadline.
    request_timeout = case.settings.stream_total_timeout_seconds

    def blocking(*args, **kwargs):
        # _compute starts only after the cache leader owns its lock. Hold that
        # state before native retrieval or any model/fee admission can begin.
        leader_ready.set_result(None)
        assert release.wait(request_timeout), "Test did not release the cache leader"
        return real_compute(*args, **kwargs)

    def observe_lock(*args, **kwargs):
        acquired = real_lock(*args, **kwargs)
        if not acquired:
            # This signal follows an actual Redis busy-lock result. Merely
            # submitting the second future does not prove it joined singleflight.
            follower_waiting.set()
        return acquired

    def first_finished(future):
        if not leader_ready.done():
            failure = future.exception()
            leader_ready.set_exception(
                failure
                or AssertionError("First answer completed without acquiring cache leadership")
            )

    monkeypatch.setattr(case.service, "_compute", blocking)
    monkeypatch.setattr(controller, "lock", observe_lock)
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(case.service.answer, case.request, request_id=first_id)
        first.add_done_callback(first_finished)
        try:
            leader_ready.result(request_timeout)
            second = pool.submit(case.service.answer, case.request, request_id=second_id)
            assert follower_waiting.wait(request_timeout), (
                "Second answer did not observe a busy lock"
            )
            assert (
                case.service.request_slots._value == case.settings.resource_local_max_requests - 2
            )
            assert case.calls == case.query.calls == []
            assert ledger(case.vectors, first_id) == ledger(case.vectors, second_id) == []
            for key in controller._keys(legacy_context(), "request")[3:]:
                assert controller._redis().zcard(key) == 2
            for key in controller._keys(legacy_context(), "model")[3:]:
                assert controller._redis().zcard(key) == 0
        finally:
            # Always unblock the real worker before the executor joins it, even
            # when a synchronization assertion fails.
            release.set()
        answers = [first.result(request_timeout), second.result(request_timeout)]
    assert {answer.cache.state for answer in answers} == {"miss", "hit"}
    assert len(case.calls) == 2
    hit = next(answer for answer in answers if answer.cache.state == "hit")
    assert ledger(case.vectors, hit.request_id) == []


def test_cache_body_failure_bypasses_but_control_failure_stops_before_fees(controlled, monkeypatch):
    case = controlled

    def unavailable(*args, **kwargs):
        raise CacheUnavailable("synthetic body store failure")

    monkeypatch.setattr(case.service.answer_cache.storage, "get", unavailable)
    monkeypatch.setattr(case.service.answer_cache.storage, "put", unavailable)
    result = case.service.answer(case.request)
    assert result.cache.state == "bypass" and result.cache.reason == "cache_unavailable"
    calls = len(case.calls)

    def unavailable_control(*args, **kwargs):
        raise ResourceUnavailable()

    monkeypatch.setattr(case.service.resource_controller, "acquire", unavailable_control)
    with pytest.raises(APIError) as error:
        case.service.answer(case.request)
    assert error.value.status_code == 503 and len(case.calls) == calls


def test_request_rate_precedes_cache_and_preflight_and_preserves_retry_after(
    controlled, environment
):
    case = controlled
    # Setting all dimensions to one gives a deterministic second-request rejection.
    case.service.resource_controller.settings = case.settings.model_copy(
        update={
            "resource_request_principal_burst": 1,
            "resource_request_organization_burst": 1,
            "resource_request_global_burst": 1,
        }
    )
    case.service.answer(case.request)
    calls = len(case.calls)
    with TestClient(
        create_app(
            case.settings,
            answer_service=case.service,
            document_storage=environment.service,
            vector_storage=case.vectors,
            access_provider=lambda request: legacy_context(),
        )
    ) as client:
        response = client.post("/api/v1/answers/stream", json=case.request.model_dump(mode="json"))
        assert response.status_code == 429, response.text
        assert response.headers["retry-after"].isdigit()
        assert response.json()["error"]["code"] == "resource_rate_limited"
    assert len(case.calls) == calls


def test_sync_verified_expiry_prevents_any_cache_or_model_action(controlled):
    case = controlled
    with access_scope(replace(legacy_context(), verified_credential_expires_at=time() - 1)):
        with pytest.raises(APIError) as error:
            case.service.answer(case.request)
    assert error.value.code == "auth_expired"
    assert case.calls == []


def test_cache_mode_accepts_only_explicit_supported_policy(controlled):
    value = controlled.request.model_dump(mode="json")
    value["cache_mode"] = "approximate"
    with pytest.raises(ValueError):
        AnswerRequest.model_validate(value)
