"""Fencing, tamper rejection, historical billing and bounded wait without paid calls."""

import hashlib
import hmac
import json
import threading
import time
from types import SimpleNamespace
from uuid import uuid4

import httpx2
import pytest
from pydantic import SecretStr
from redis.exceptions import ConnectionError
from sqlalchemy import select
from test_document_storage import environment as environment
from test_generation import bundle
from test_request_budget_integration import operation

from app.access.context import legacy_context
from app.answer_cache.service import AnswerCache, CacheSession, verify_origin_receipts
from app.answer_cache.storage import CacheCorrupt, RedisAnswerStorage
from app.config import Settings
from app.database import ModelCallRow
from app.errors import APIError
from app.generation.dashscope import DashScopeGenerator
from app.generation.models import AnswerResponse
from app.generation.prompt import prepare_prompt
from app.request_control import RequestControl, checkpoint, request_control_scope
from app.resources import ResourceController, ResourceUnavailable


class MemoryRedis:
    def __init__(self):
        self.values = {}
        self.fail = False
        self.writes = []

    def get(self, key):
        if self.fail:
            raise ConnectionError("unavailable")
        value = self.values.get(key)
        return value[0] if value and value[1] > time.monotonic() else None

    def set(self, key, body, *, ex, nx):
        if self.fail:
            raise ConnectionError("unavailable")
        assert nx is True and ex > 0
        if self.get(key) is not None:
            return False
        self.writes.append((key, body, ex, nx))
        self.values[key] = (body, time.monotonic() + ex)
        return True

    def getrange(self, key, start, end):
        value = self.get(key)
        return value[start : end + 1] if value is not None else b""

    def exists(self, key):
        return self.get(key) is not None


class Control:
    def __init__(self):
        self.owners = {}
        self.pointers = {}
        self.fail = False
        self.releases = []
        self.renewed = threading.Event()
        self.allow_renew = True
        self.mutex = threading.Lock()

    def check(self):
        if self.fail:
            raise ResourceUnavailable()

    def lock(self, key, owner, lease_ms):
        self.check()
        with self.mutex:
            if key in self.owners:
                return False
            self.owners[key] = owner
            return True

    def lock_renew(self, key, owner, lease_ms):
        self.check()
        self.renewed.set()
        return self.allow_renew and self.owners.get(key) == owner

    def lock_release(self, key, owner):
        self.check()
        self.releases.append(owner)
        if self.owners.get(key) == owner:
            self.owners.pop(key)
            return True
        return False

    def get_pointer(self, key):
        self.check()
        return self.pointers.get(key)

    def publish(self, key, owner, payload_id, ttl_ms):
        self.check()
        with self.mutex:
            if self.owners.get(key) != owner:
                return False
            self.pointers[key] = payload_id
            return True


class Snapshot:
    def __init__(self, scope="org/principal/kb/question/sources/policy/code"):
        self.fingerprint = hashlib.sha256(scope.encode()).hexdigest()
        self.guards = self.validations = 0

    def key_digest(self, secret):
        return hmac.new(secret, self.fingerprint.encode(), hashlib.sha256).hexdigest()

    def guard(self):
        self.guards += 1

    def recheck(self, response):
        self.guard()

    def validate_hit(self, response):
        self.validations += 1


def settings(**overrides):
    return SimpleNamespace(
        **{
            "answer_cache_secret": SecretStr("private-test-cache-signing-key-000000000000"),
            "answer_cache_ttl_seconds": 300,
            "answer_cache_max_value_bytes": 1024 * 1024,
            "answer_cache_lease_seconds": 5,
            "answer_cache_heartbeat_seconds": 0.01,
            "answer_cache_wait_seconds": 0.1,
            "answer_cache_poll_seconds": 0.002,
            **overrides,
        }
    )


@pytest.fixture
def engine():
    config, control, redis = settings(), Control(), MemoryRedis()
    storage = RedisAnswerStorage(config, client=redis)
    return AnswerCache(config, control, storage, origin_validator=lambda _: None)


def answered():
    request_id = uuid4()

    def receipt(version):
        return dict(
            model="test",
            profile_sha256="a" * 64,
            prompt_version=version,
            prompt_sha256="b" * 64,
            input_bytes=123,
            max_input_bytes=4096,
            max_output_tokens=100,
            model_requests=1,
            input_tokens=20,
            output_tokens=5,
            provider_request_id="provider-local-test",
            model_call_id=uuid4(),
            finish_reason="stop",
        )

    return AnswerResponse.model_validate(
        dict(
            request_id=request_id,
            status="answered",
            answer="内部虚构资料回答。",
            citations=[dict(evidence_id="E1", text_sha256="c" * 64, sources=[])],
            claims=[dict(claim_id="C1", text="内部虚构资料回答。", anchors=[])],
            generation=receipt("answer-v1"),
            verification=receipt("support-check-v1"),
            support_check={"stage": "auxiliary_model_checked"},
            retrieval=dict(
                request_id=request_id,
                question="内部虚构问题？",
                profile_sha256="d" * 64,
                model_input_tokens=10,
                model_requests=1,
                sources=[],
                policy={},
                status="evidence",
                evidence=[],
                context="",
                context_chars=0,
                stats={},
            ),
        )
    )


def fill(engine, snapshot=None):
    snapshot = snapshot or Snapshot()
    response = answered()
    with engine.begin(snapshot, response.request_id) as session:
        assert session.is_leader
        delivered = session.store(response)
    return response, delivered, snapshot, session


def test_hit_new_ids_zero_new_usage_preserves_origin_receipts(engine):
    response, delivered, snapshot, _ = fill(engine)
    new_request_id = uuid4()
    with engine.begin(snapshot, new_request_id) as session:
        hit = session.hit_response
        assert hit.request_id == hit.retrieval.request_id == new_request_id
        assert hit.generation is hit.verification is None
        assert hit.retrieval.query_rewrite is hit.retrieval.reranking is None
        assert hit.retrieval.model_requests == hit.retrieval.model_input_tokens == 0
        assert hit.cache.state == "hit" and hit.cache.new_model_requests == 0
        assert hit.cache.provenance.origin_request_id == response.request_id
        assert hit.cache.provenance.generation == response.generation
        assert hit.cache.provenance.verification == response.verification
        assert hit.cache.provenance.retrieval_model_input_tokens == 10
        assert delivered.cache.state == "miss" and delivered.cache.new_model_requests == 3
        assert len(engine.storage.client.writes) == 1


def test_private_identity_and_explicit_bypass(engine):
    _, _, _, _ = fill(engine)
    with engine.begin(Snapshot("another-principal"), uuid4()) as session:
        assert session.hit_response is None and session.is_leader
    with engine.begin(Snapshot(), uuid4(), "bypass") as session:
        assert not session.is_leader and session.metadata.reason == "explicit_bypass"


def test_evicted_body_misses(engine):
    fill(engine)
    engine.storage.client.values.clear()
    with engine.begin(Snapshot(), uuid4()) as session:
        assert session.hit_response is None and session.is_leader


@pytest.mark.parametrize(
    "mutation", ["signature", "schema", "origin", "oversize", "owner", "empty"]
)
def test_corrupt_body_fails_without_paid_fallback_refresh_replaces(engine, mutation):
    _, _, snapshot, prior = fill(engine)
    key = engine.storage.key(prior.digest, prior.owner)
    body, expiry = engine.storage.client.values[key]
    wrapped = json.loads(body)
    if mutation == "signature":
        wrapped["signature"] = "0" * 64
    elif mutation == "schema":
        wrapped["payload"]["schema_version"] = 2
    elif mutation == "origin":
        wrapped["payload"]["origin_request_id"] = str(uuid4())
    elif mutation == "owner":
        wrapped["payload"]["owner"] = uuid4().hex
    if mutation not in {"signature", "oversize"}:
        raw = json.dumps(
            wrapped["payload"], sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
        wrapped["signature"] = hmac.new(engine.signing_key, raw, hashlib.sha256).hexdigest()
    raw = json.dumps(wrapped).encode()
    if mutation == "oversize":
        raw = b"x" * (engine.max_bytes + 1)
    if mutation == "empty":
        raw = b""
    engine.storage.client.values[key] = (raw, expiry)
    with pytest.raises(APIError, match="缓存") as error:
        engine.begin(snapshot, uuid4())
    assert error.value.code == "cache_corrupt"
    assert prior.digest not in engine.controller.owners
    with engine.begin(snapshot, uuid4(), "refresh") as session:
        assert session.is_leader
        session.store(answered())
    assert engine.controller.pointers[prior.digest] != prior.owner


def test_body_unavailability_bypasses_but_control_failure_fails_closed(engine):
    fill(engine)
    engine.storage.client.fail = True
    with engine.begin(Snapshot(), uuid4()) as session:
        assert session.metadata.state == "bypass"
        assert session.metadata.reason == "cache_unavailable"
    engine.controller.fail = True
    with pytest.raises(APIError) as error:
        engine.begin(Snapshot(), uuid4())
    assert error.value.status_code == 503


def test_oversized_final_is_delivered_without_body(engine):
    engine.max_bytes = 20
    with engine.begin(Snapshot(), uuid4()) as session:
        response = session.store(answered())
        assert response.cache.reason == "value_too_large"
    assert not engine.storage.client.writes


def test_refusal_never_stored(engine):
    response = answered().model_copy(update={"status": "insufficient_evidence"})
    with engine.begin(Snapshot(), response.request_id) as session:
        result = session.store(response)
        assert result.cache.reason == "not_cacheable"
    assert not engine.storage.client.writes


def test_stale_owner_cannot_publish_or_overwrite_new_owner(engine):
    old = engine.begin(Snapshot(), uuid4())
    engine.controller.owners.pop(old.digest)
    # Keep heartbeat asleep so this test reaches the authoritative publish fence.
    old._stop.set()
    old._thread.join()
    with engine.begin(Snapshot(), uuid4()) as current:
        current.store(answered())
        new_key = engine.storage.key(current.digest, current.owner)
        new_body = engine.storage.client.get(new_key)
        with pytest.raises(APIError) as error:
            old.store(answered())
        assert error.value.code == "cache_lease_lost"
        old.close()
        assert engine.storage.client.get(new_key) == new_body
        assert engine.controller.pointers[current.digest] == current.owner
        assert engine.controller.owners[current.digest] == current.owner
    assert len(engine.storage.client.writes) == 1  # Synchronous owner check stops the stale write.


def test_atomic_publish_fence_survives_owner_replacement_after_last_sync_check(engine):
    snapshot = Snapshot()
    old = engine.begin(snapshot, uuid4())
    old._stop.set()
    old._thread.join()
    owner = uuid4().hex
    body = engine._encode(snapshot, old.digest, owner, answered())
    publish = engine.controller.publish

    def replace_then_publish(digest, stale_owner, payload_id, ttl_ms):
        # Ownership changes in the final cross-instance gap, after every local
        # check. Only the coordinator's conditional publish closes this race.
        engine.controller.owners[digest] = owner
        assert engine.storage.put(digest, owner, body, engine.ttl)
        engine.controller.pointers[digest] = owner
        return publish(digest, stale_owner, payload_id, ttl_ms)

    engine.controller.publish = replace_then_publish
    try:
        with pytest.raises(APIError) as error:
            old.store(answered())
        assert error.value.code == "cache_lease_lost"
        assert engine.controller.pointers[old.digest] == owner
        assert engine.storage.get(old.digest, owner) == body
        assert engine.storage.get(old.digest, old.owner) is not None  # TTL-only orphan.
    finally:
        old.close(suppress_errors=True)
    assert engine.controller.owners[old.digest] == owner


def test_follower_waits_then_reuses_no_second_leader(engine):
    first = engine.begin(Snapshot(), uuid4())
    output = []

    def follower():
        with engine.begin(Snapshot(), uuid4()) as second:
            output.append(second.hit_response)

    worker = threading.Thread(target=follower)
    worker.start()
    time.sleep(0.02)
    first.store(answered())
    first.close()
    worker.join(2)
    assert not worker.is_alive() and output[0].cache.state == "hit"
    assert len(engine.storage.client.writes) == 1


def test_follower_bounded_timeout_without_duplicate_compute(engine):
    with engine.begin(Snapshot(), uuid4()) as first:
        with pytest.raises(APIError) as error:
            engine.begin(Snapshot(), uuid4())
        assert error.value.code == "cache_fill_busy"
        assert engine.controller.owners[first.digest] == first.owner
        assert not engine.storage.client.writes


def test_heartbeat_loss_cancels_and_true_joins_before_release(engine):
    control = RequestControl(10)
    with request_control_scope(control):
        session = engine.begin(Snapshot(), uuid4())
    engine.controller.allow_renew = False
    assert engine.controller.renewed.wait(1)
    assert control.cancel_event.wait(1)
    with pytest.raises(APIError) as error:
        session.ensure_lease()
    assert error.value.code == "cache_lease_lost"
    session.close()
    assert not session._thread.is_alive()
    assert session.owner in engine.controller.releases


def test_ambiguous_publish_is_never_replayed_by_same_owner(engine):
    session = engine.begin(Snapshot(), uuid4())
    try:
        publish = engine.controller.publish
        attempts = []

        def unknown(*args):
            attempts.append(args)
            publish(*args)  # Write happened, but acknowledgement was lost.
            raise ResourceUnavailable()

        engine.controller.publish = unknown
        with pytest.raises(APIError) as error:
            session.store(answered())
        assert error.value.code == "resource_control_unavailable"
        with pytest.raises(APIError) as error:
            session.store(answered())
        assert error.value.code == "cache_lease_lost"
        assert len(attempts) == 1 and session._stop.is_set()
        # The context manager must also reject apparently successful completion.
        with pytest.raises(APIError):
            session.__exit__(None)
    finally:
        session.close(suppress_errors=True)


def test_follower_cancel_is_checked_while_waiting(engine):
    with engine.begin(Snapshot(), uuid4()):
        control = RequestControl(10)
        control.cancel()
        with request_control_scope(control), pytest.raises(Exception) as error:
            engine.begin(Snapshot(), uuid4())
        assert getattr(error.value, "code", None) == "stream_cancelled"
        assert not engine.storage.client.writes


def test_body_keys_hide_question_and_refuse_invalid_pointer(engine):
    _, _, _, session = fill(engine)
    key = engine.storage.client.writes[0][0]
    assert "内部" not in key and session.digest in key and session.owner in key
    with pytest.raises(CacheCorrupt):
        engine.storage.get(session.digest, "injected:body")


def test_origin_receipt_proof_checks_owner_usage_prompt_and_delivery():
    answer = answered()
    rows = {}
    for receipt in [answer.generation, answer.verification]:
        rows[receipt.model_call_id] = SimpleNamespace(
            job_id=answer.request_id,
            operation="generation",
            status="succeeded",
            model=receipt.model,
            profile_sha256=receipt.profile_sha256,
            reported_tokens=receipt.input_tokens + receipt.output_tokens,
            details={
                **receipt.model_dump(),
                "output_valid": True,
                "usage_complete": True,
                "delivery_decision": "delivered",
                "verification_call_id": str(answer.verification.model_call_id),
            },
        )

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def get(self, model, identifier):
            return rows.get(identifier)

    database = SimpleNamespace(sessions=Session)
    verify_origin_receipts(answer, database)
    row = rows[answer.generation.model_call_id]
    for decision in ("pending_delivery", "server_handed_off", "delivered"):
        row.details["delivery_decision"] = decision
        verify_origin_receipts(answer, database)
    row.details["delivery_decision"] = "not_handed_off"
    with pytest.raises(APIError):
        verify_origin_receipts(answer, database)
    row.details["delivery_decision"] = "delivered"
    for field, bad in [("job_id", uuid4()), ("status", "uncertain"), ("reported_tokens", 1)]:
        previous = getattr(row, field)
        setattr(row, field, bad)
        with pytest.raises(APIError) as error:
            verify_origin_receipts(answer, database)
        assert error.value.code == "cache_corrupt"
        setattr(row, field, previous)
    row.details["prompt_sha256"] = "bad"
    with pytest.raises(APIError):
        verify_origin_receipts(answer, database)


def test_real_dedicated_redis_two_instances_signed_reuse_and_stale_owner_fence():
    # Only exact, known test keys are touched; no fault or shared keyspace commands.
    config = Settings().model_copy(
        update={
            "resource_enabled": True,
            "answer_cache_enabled": True,
            "resource_namespace": "l22-" + uuid4().hex,
            "answer_cache_namespace": "l22_" + uuid4().hex,
        }
    )
    assert config.control_redis_url and config.answer_cache_redis_url
    controllers = [ResourceController(config), ResourceController(config)]
    caches = [AnswerCache(config, c, origin_validator=lambda _: None) for c in controllers]
    snapshot = Snapshot("real-isolated-" + uuid4().hex)
    digest = snapshot.key_digest(caches[0].secret)
    bodies = []
    active = []
    try:
        leader = caches[0].begin(snapshot, uuid4())
        active.append(leader)
        leader.store(answered())
        bodies.append(caches[0].storage.key(digest, leader.owner))
        assert controllers[1].get_pointer(digest) == leader.owner
        body = caches[0].storage.client.getrange(bodies[-1], 0, config.answer_cache_max_value_bytes)
        assert json.loads(body)["signature"]
        assert 0 < caches[0].storage.client.pttl(bodies[-1]) <= 300_000
        leader.close()
        with caches[1].begin(snapshot, uuid4()) as follower:
            assert follower.hit_response.cache.state == "hit"
            assert follower.hit_response.generation is None
            assert follower.hit_response.cache.new_model_requests == 0

        # Simulate ownership replacement only for this exact isolated lock.
        stale = caches[0].begin(snapshot, uuid4(), "refresh")
        active.append(stale)
        stale._stop.set()
        stale._thread.join()
        assert controllers[1].lock_release(digest, stale.owner)
        current = caches[1].begin(snapshot, uuid4(), "refresh")
        active.append(current)
        current.store(answered())
        bodies.append(caches[1].storage.key(digest, current.owner))
        current_body = caches[1].storage.client.getrange(
            bodies[-1], 0, config.answer_cache_max_value_bytes
        )
        with pytest.raises(APIError) as error:
            stale.store(answered())
        bodies.append(caches[0].storage.key(digest, stale.owner))
        assert error.value.code == "cache_lease_lost"
        assert controllers[0].get_pointer(digest) == current.owner
        assert (
            caches[1].storage.client.getrange(bodies[-2], 0, config.answer_cache_max_value_bytes)
            == current_body
        )
        # The stale owner cannot release or renew the active owner's lock.
        assert not controllers[0].lock_renew(digest, stale.owner, 30_000)
        assert not controllers[0].lock_release(digest, stale.owner)
        current.close()
    finally:
        for session in active:
            session.close(suppress_errors=True)
        if bodies:
            caches[0].storage.client.delete(*bodies)
        for controller in controllers:
            controller._redis().delete(*controller._fence_keys(digest))
            controller.close()
        for cache in caches:
            cache.close()


def test_real_ledger_stream_delivery_transition_keeps_warm_hit_and_ledger_unchanged(environment):
    database = environment.service.database
    response = answered()
    with database.sessions.begin() as session:
        for receipt in (response.generation, response.verification):
            session.add(
                ModelCallRow(
                    id=receipt.model_call_id,
                    job_id=response.request_id,
                    budget_month="2026-10",
                    operation="generation",
                    model=receipt.model,
                    profile_sha256=receipt.profile_sha256,
                    status="succeeded",
                    amount_micro_cny=0,
                    reserved_tokens=200,
                    reported_tokens=receipt.input_tokens + receipt.output_tokens,
                    details={
                        **receipt.model_dump(mode="json"),
                        "output_valid": True,
                        "usage_complete": True,
                        "delivery_decision": "pending_delivery",
                        "verification_call_id": str(response.verification.model_call_id),
                    },
                )
            )
    config, controller, redis = settings(), Control(), MemoryRedis()
    engine = AnswerCache(
        config, controller, RedisAnswerStorage(config, client=redis), database=database
    )
    snapshot = Snapshot("real-ledger-stream-" + uuid4().hex)
    with engine.begin(snapshot, response.request_id) as leader:
        leader.store(response)
    with database.sessions.begin() as session:
        row = session.get(ModelCallRow, response.generation.model_call_id)
        row.details = {**row.details, "delivery_decision": "server_handed_off"}
    with database.sessions() as session:
        before = {
            r.model_call_id: dict(session.get(ModelCallRow, r.model_call_id).details)
            for r in (response.generation, response.verification)
        }
    with engine.begin(snapshot, uuid4()) as warm:
        assert warm.hit_response.cache.state == "hit"
        assert warm.hit_response.cache.new_model_requests == 0
        assert warm.hit_response.generation is None
    with database.sessions() as session:
        after = {
            r.model_call_id: dict(session.get(ModelCallRow, r.model_call_id).details)
            for r in (response.generation, response.verification)
        }
    assert before == after


@pytest.mark.parametrize("after_start", [False, True])
def test_cache_heartbeat_start_failure_retires_guard_releases_owner_without_masking(
    engine, monkeypatch, after_start
):
    original = threading.Thread.start

    def fail(thread):
        if after_start:
            original(thread)
        raise RuntimeError("cache thread start fixture")

    monkeypatch.setattr(threading.Thread, "start", fail)
    control = RequestControl(10)
    with request_control_scope(control), pytest.raises(RuntimeError, match="cache thread start"):
        engine.begin(Snapshot(), uuid4())
    assert not engine.controller.owners
    assert not control._guards
    control.checkpoint()


@pytest.mark.parametrize("unknown", [False, True])
def test_leader_must_synchronously_prove_owner_before_return(engine, unknown):
    def renew(*_):
        if unknown:
            raise ResourceUnavailable()
        return False

    engine.controller.lock_renew = renew
    control = RequestControl(10)
    with request_control_scope(control), pytest.raises(APIError):
        engine.begin(Snapshot(), uuid4())
    assert control.reason == ("resource_control_unavailable" if unknown else "cache_fill_lost")
    assert not engine.controller.owners and not control._guards


def test_cleanup_waits_for_copied_guard_then_releases_and_never_renews_after(engine, monkeypatch):
    monkeypatch.setattr(CacheSession, "_heartbeat", lambda self: None)
    control = RequestControl(10)
    with request_control_scope(control):
        session = engine.begin(Snapshot(), uuid4())
    session._thread.join()
    entered, finish, closed = threading.Event(), threading.Event(), threading.Event()
    renew, attempts = engine.controller.lock_renew, []

    def blocked(*args):
        attempts.append(args)
        entered.set()
        assert finish.wait(2)
        return renew(*args)

    engine.controller.lock_renew = blocked
    guard = threading.Thread(target=control.checkpoint)
    guard.start()
    assert entered.wait(1)

    def close():
        session.close()
        closed.set()

    cleanup = threading.Thread(target=close)
    cleanup.start()
    assert not closed.wait(0.03)
    assert session.owner not in engine.controller.releases
    finish.set()
    guard.join(2)
    cleanup.join(2)
    assert closed.is_set() and not cleanup.is_alive() and not guard.is_alive()
    assert session.owner in engine.controller.releases
    control.checkpoint()
    assert len(attempts) == 1 and not control._guards


@pytest.mark.parametrize("boundary", ["checkpoint", "budget", "http"])
def test_expired_cache_owner_stops_paid_boundary_without_heartbeat(
    environment, monkeypatch, boundary
):
    config = Settings().model_copy(
        update={
            "resource_enabled": True,
            "answer_cache_enabled": True,
            "resource_namespace": "l22-" + uuid4().hex,
            "answer_cache_namespace": "l22_" + uuid4().hex,
        }
    )
    controller = ResourceController(config)
    engine = AnswerCache(config, controller, origin_validator=lambda _: None)
    snapshot, scope, request_id = (
        Snapshot("lease-boundary-" + uuid4().hex),
        legacy_context(),
        uuid4(),
    )
    database = environment.service.database
    request_lease = controller.acquire(scope, "request", request_id=request_id)
    model_lease = controller.acquire(scope, "model", request_id=request_id)
    # The initial synchronous check runs, but the scheduler never runs a renewal.
    monkeypatch.setattr(CacheSession, "_heartbeat", lambda self: None)
    control, http_calls = RequestControl(20), []

    def handler(request):
        http_calls.append(request)
        return httpx2.Response(500)

    active = None
    try:
        with request_control_scope(control):
            active = engine.begin(snapshot, request_id)
            active._thread.join()
            # Replacing a source guard must preserve the independent cache guard.
            control.set_guard(lambda: None)
            lock, _ = controller._fence_keys(active.digest)
            assert controller._redis().pexpire(lock, 20)
            time.sleep(0.06)
            request_lease.check()
            model_lease.check()
            with pytest.raises(APIError) as error:
                if boundary == "checkpoint":
                    checkpoint()
                elif boundary == "budget":
                    _, reserve = operation(database, "generation", request_id)
                    reserve()
                else:
                    generator = DashScopeGenerator(
                        database, environment.settings, httpx2.MockTransport(handler)
                    )
                    generator.generate(prepare_prompt(bundle(), 48000), request_id)
            assert error.value.code == "cache_lease_lost"
            assert control.reason == "cache_fill_lost"
            assert active._lost.is_set()
            assert not http_calls
        with database.sessions() as session:
            assert not session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id == request_id)
            ).all()
        # Another successful control RPC cannot revive the permanently lost owner.
        with pytest.raises(APIError):
            active.ensure_lease()
    finally:
        if active is not None:
            active.close(suppress_errors=True)
        request_lease.release()
        model_lease.release()
        for kind in ("request", "model"):
            controller._redis().delete(*controller._keys(scope, kind))
        controller._redis().delete(*controller._fence_keys(snapshot.key_digest(engine.secret)))
        controller.close()
        engine.close()
