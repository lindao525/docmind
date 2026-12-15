"""Atomic admission and ownership, exercised on the dedicated real Redis only."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
from pydantic import SecretStr, ValidationError
from redis import Redis
from redis.backoff import NoBackoff
from redis.exceptions import TimeoutError
from redis.retry import Retry

from app.access.context import AccessContext
from app.config import Settings
from app.resources import (
    ResourceCapacityExceeded,
    ResourceController,
    ResourceCorrupt,
    ResourceLeaseLost,
    ResourceRateLimited,
    ResourceUnavailable,
    lua,
)


def options(**changes):
    values = dict(
        resource_key_secret=SecretStr("test-resource-secret-" + "x" * 32),
        control_redis_url=None,
        resource_redis_connect_timeout_seconds=1,
        resource_redis_socket_timeout_seconds=1,
        resource_lease_seconds=30,
    )
    for kind in ("request", "model"):
        values[f"resource_{kind}_rate_period_seconds"] = 60
        for dimension in ("global", "organization", "principal"):
            values[f"resource_{kind}_{dimension}_burst"] = 100
            values[f"resource_{kind}_{dimension}_capacity"] = 10
    values.update(changes)
    return SimpleNamespace(**values)


def bucket(client, key):
    return client.hget(key, "credit"), client.hget(key, "ts")


class IsolatedController(ResourceController):
    def __init__(self, settings, client):
        super().__init__(settings, client)
        self.namespace = "t" + uuid4().hex
        self.test_keys = set()

    def _keys(self, scope, kind):
        keys = super()._keys(scope, kind)
        self.test_keys.update(keys)
        return keys

    def _fence_keys(self, logical_key):
        keys = super()._fence_keys(self.namespace + ":" + logical_key)
        self.test_keys.update(keys)
        return keys


@pytest.fixture
def scope():
    return AccessContext(uuid4(), uuid4())


@pytest.fixture
def real_control():
    settings = Settings()
    secret = getattr(settings, "control_redis_url", None)
    if secret is None:
        pytest.skip("Dedicated control Redis is not configured")
    client = Redis.from_url(
        secret.get_secret_value(),
        decode_responses=False,
        socket_connect_timeout=2,
        socket_timeout=2,
        retry=Retry(NoBackoff(), 0),
        retry_on_timeout=False,
    )
    assert client.ping() is True
    controllers = []

    def factory(**changes):
        controller = IsolatedController(options(**changes), client)
        controllers.append(controller)
        return controller

    yield factory
    for controller in controllers:
        if controller.test_keys:
            client.delete(*controller.test_keys)
    client.close()


def test_unknown_acquire_is_never_retried(scope):
    client = Mock()
    client.eval.side_effect = TimeoutError("secret/key must not escape")
    controller = ResourceController(options(), client)
    with pytest.raises(ResourceUnavailable) as error:
        controller.acquire(scope, request_id=uuid4(), wait_seconds=0.1)
    assert "secret" not in str(error.value)
    assert client.eval.call_count == 1


def test_driver_explicitly_disables_retries(monkeypatch):
    factory = Mock()
    monkeypatch.setattr("app.resources.redis_control.Redis.from_url", factory)
    controller = ResourceController(options(control_redis_url=SecretStr("redis://localhost:1")))
    controller._redis()
    kwargs = factory.call_args.kwargs
    assert kwargs["decode_responses"] is False
    assert kwargs["retry_on_timeout"] is False
    assert kwargs["retry"]._retries == 0


def test_dimensions_are_hmac_and_principal_is_organization_scoped(scope):
    controller = ResourceController(options(), Mock())
    keys = controller._keys(scope, "request")
    other = AccessContext(scope.principal_id, uuid4())
    assert str(scope.principal_id) not in repr(keys)
    assert str(scope.organization_id) not in repr(keys)
    assert keys[0] == controller._keys(other, "request")[0]
    assert keys[1:3] != controller._keys(other, "request")[1:3]


def test_unknown_check_irreversibly_loses_local_authority(scope):
    client = Mock()
    client.eval.side_effect = [[b"ok", 100], TimeoutError(), [b"ok", 200]]
    lease = ResourceController(options(), client).acquire(scope, request_id=uuid4())
    with pytest.raises(ResourceUnavailable):
        lease.check()
    with pytest.raises(ResourceLeaseLost):
        lease.renew()
    assert client.eval.call_count == 2
    lease.release()
    lease.release()
    assert client.eval.call_count == 3


def test_real_rate_denial_debits_no_other_dimension(real_control, scope):
    controller = real_control(resource_request_principal_burst=1)
    first = controller.acquire(scope, request_id=uuid4())
    first.release()
    keys = controller._keys(scope, "request")
    before = [bucket(controller._client, k) for k in keys[:3]]
    with pytest.raises(ResourceRateLimited) as error:
        controller.acquire(scope, request_id=uuid4())
    assert 0 < error.value.retry_after <= 60
    assert [bucket(controller._client, k) for k in keys[:3]] == before


def test_real_request_and_actual_model_rpc_rates_are_independent(real_control, scope):
    controller = real_control(resource_request_principal_burst=1, resource_model_principal_burst=1)
    controller.acquire(scope, request_id=uuid4()).release()
    controller.acquire(scope, kind="model", request_id=uuid4()).release()
    with pytest.raises(ResourceRateLimited):
        controller.acquire(scope, kind="model", request_id=uuid4())
    with pytest.raises(ResourceRateLimited):
        controller.acquire(scope, request_id=uuid4())


def test_real_global_capacity_spans_different_organizations(real_control, scope):
    controller = real_control(resource_model_global_capacity=1)
    first = controller.acquire(scope, kind="model", request_id=uuid4())
    other = AccessContext(uuid4(), uuid4())
    with pytest.raises(ResourceCapacityExceeded):
        controller.acquire(other, kind="model", request_id=uuid4())
    other_keys = controller._keys(other, "model")
    assert controller._client.exists(*other_keys[1:3], *other_keys[4:6]) == 0
    first.release()
    controller.acquire(other, kind="model", request_id=uuid4()).release()


def test_real_capacity_denial_is_503_without_rate_debit(real_control, scope):
    controller = real_control(resource_request_principal_capacity=1)
    lease = controller.acquire(scope, request_id=uuid4())
    before = [bucket(controller._client, k) for k in controller._keys(scope, "request")[:3]]
    with pytest.raises(ResourceCapacityExceeded) as error:
        controller.acquire(scope, request_id=uuid4())
    assert error.value.status_code == 503
    assert [bucket(controller._client, k) for k in controller._keys(scope, "request")[:3]] == before
    lease.release()
    controller.acquire(scope, request_id=uuid4()).release()


def test_real_parallel_admission_never_exceeds_all_dimensions(real_control, scope):
    controller = real_control(resource_model_global_capacity=2)
    barrier = threading.Barrier(12)

    def compete(_):
        barrier.wait()
        try:
            return controller.acquire(scope, kind="model", request_id=uuid4())
        except ResourceCapacityExceeded:
            return None

    with ThreadPoolExecutor(max_workers=12) as workers:
        leases = [lease for lease in workers.map(compete, range(12)) if lease is not None]
    assert len(leases) == 2
    for key in leases[0].keys:
        assert controller._client.zcard(key) == 2
    for lease in leases:
        lease.release()


@pytest.mark.parametrize("damage", ["type", "hash", "score", "ttl"])
def test_real_corrupt_later_dimension_cannot_partially_write(real_control, scope, damage):
    controller = real_control()
    keys = controller._keys(scope, "request")
    client = controller._client
    if damage == "type":
        client.set(keys[-1], b"wrong", px=60000)
    elif damage == "hash":
        client.hset(keys[2], mapping={"credit": "not-a-number", "ts": 123})
        client.pexpire(keys[2], 60000)
    elif damage == "score":
        client.zadd(keys[-1], {uuid4().hex: 0.5})
        client.pexpire(keys[-1], 60000)
    else:
        client.zadd(keys[-1], {uuid4().hex: 12345})
    with pytest.raises(ResourceCorrupt):
        controller.acquire(scope, request_id=uuid4())
    assert client.exists(keys[0]) == 0
    assert client.exists(keys[1]) == 0
    assert client.exists(keys[3]) == 0
    assert client.exists(keys[4]) == 0


def test_real_renewal_checks_every_claim_before_any_write(real_control, scope):
    controller = real_control()
    lease = controller.acquire(scope, request_id=uuid4())
    scores = [controller._client.zscore(k, lease.token) for k in lease.keys]
    controller._client.zrem(lease.keys[-1], lease.token)
    with pytest.raises(ResourceLeaseLost):
        lease.renew()
    assert [controller._client.zscore(k, lease.token) for k in lease.keys[:2]] == scores[:2]
    lease.release()


def test_real_expired_owner_cannot_renew_or_remove_new_owner(real_control, scope):
    controller = real_control(resource_request_principal_capacity=1)
    old = controller.acquire(scope, request_id=uuid4())
    # Simulate Redis server time reaching the old deadline, without local clock sleeps.
    for key in old.keys:
        controller._client.zadd(key, {old.token: 1})
    new = controller.acquire(scope, request_id=uuid4())
    with pytest.raises(ResourceLeaseLost):
        old.renew()
    old.release()
    new.check()
    new.renew()
    new.release()
    new.release()


def test_real_bad_args_cannot_write(real_control, scope):
    controller = real_control()
    keys = controller._keys(scope, "request")
    with pytest.raises(ResourceCorrupt):
        controller._eval(lua.ACQUIRE, keys, 60000, 30000, uuid4().hex, 100, 100, 100, 10, 10, 0)
    assert controller._client.exists(*keys) == 0


def test_real_maximum_credit_uses_safe_integer_arithmetic(real_control, scope):
    changes = {"resource_request_rate_period_seconds": 86400}
    for dimension in ("global", "organization", "principal"):
        changes[f"resource_request_{dimension}_burst"] = 1000000
    controller = real_control(**changes)
    lease = controller.acquire(scope, request_id=uuid4())
    expected = 1000000 * 86400000 - 86400000
    for key in controller._keys(scope, "request")[:3]:
        assert int(controller._client.hget(key, "credit")) == expected
        server_seconds, server_microseconds = controller._client.time()
        timestamp = int(controller._client.hget(key, "ts"))
        assert 0 <= server_seconds * 1000 + server_microseconds // 1000 - timestamp < 5000
    lease.release()


def test_real_fenced_pointer_blocks_stale_publish_renew_release(real_control):
    controller = real_control()
    logical = "tenant-query-never-written-in-clear"
    old, new = uuid4().hex, uuid4().hex
    assert controller.lock(logical, old, 60000)
    assert not controller.lock(logical, new, 60000)
    assert controller.publish(logical, old, old, 60000)
    assert controller.get_pointer(logical) == old
    # Expiration is modeled by deleting only this test's exact known lock key.
    controller._client.delete(controller._fence_keys(logical)[0])
    assert controller.lock(logical, new, 60000)
    assert controller.publish(logical, new, new, 60000)
    assert not controller.publish(logical, old, old, 60000)
    assert not controller.lock_renew(logical, old, 60000)
    assert not controller.lock_release(logical, old)
    assert controller.get_pointer(logical) == new
    assert controller.lock_renew(logical, new, 60000)
    assert controller.lock_release(logical, new)
    assert controller.get_pointer(logical) == new


def test_real_corrupt_pointer_does_not_release_valid_lock(real_control):
    controller = real_control()
    owner = uuid4().hex
    assert controller.lock("query", owner, 60000)
    lock, pointer = controller._fence_keys("query")
    controller._client.set(pointer, b"bad pointer", px=60000)
    with pytest.raises(ResourceCorrupt):
        controller.lock_release("query", owner)
    assert controller._client.get(lock) == owner.encode()


def test_real_large_corrupt_pointer_is_bounded_and_rejected(real_control):
    controller = real_control()
    pointer = controller._fence_keys("oversized")[1]
    controller._client.set(pointer, b"x" * 100000, px=60000)
    with pytest.raises(ResourceCorrupt):
        controller.get_pointer("oversized")


def test_cancel_after_acquire_releases_claim_before_propagating(scope):
    client = Mock()
    client.eval.side_effect = [[b"ok", 100], [b"ok", 0]]
    check = Mock(side_effect=[None, RuntimeError("cancelled")])
    with pytest.raises(RuntimeError, match="cancelled"):
        ResourceController(options(), client).acquire(scope, request_id=uuid4(), check=check)
    assert client.eval.call_count == 2


def test_wait_checks_cancellation_between_rejections(scope):
    client = Mock()
    client.eval.return_value = [b"capacity", 10000]
    check = Mock(side_effect=[None, RuntimeError("cancelled")])
    with pytest.raises(RuntimeError, match="cancelled"):
        ResourceController(options(), client).acquire(
            scope, request_id=uuid4(), wait_seconds=1, check=check
        )
    assert client.eval.call_count == 1


def test_maximum_background_wait_matches_settings_and_grants_without_sleep(scope, monkeypatch):
    settings = Settings(_env_file=None, resource_ingestion_model_wait_seconds=600)
    assert settings.resource_ingestion_model_wait_seconds == 600
    client = Mock()
    client.eval.return_value = [b"ok", 100]
    sleep = Mock(side_effect=AssertionError("An immediate grant must not sleep"))
    monkeypatch.setattr("app.resources.redis_control.sleep", sleep)
    controller = ResourceController(options(), client)
    lease = controller.acquire(
        scope,
        kind="model",
        request_id=uuid4(),
        wait_seconds=settings.resource_ingestion_model_wait_seconds,
    )
    assert lease.expires_at_ms == 100
    sleep.assert_not_called()
    assert client.eval.call_count == 1
    with pytest.raises(ValueError, match="600"):
        controller.acquire(scope, kind="model", request_id=uuid4(), wait_seconds=601)
    assert client.eval.call_count == 1
    with pytest.raises(ValidationError):
        Settings(_env_file=None, resource_ingestion_model_wait_seconds=601)
