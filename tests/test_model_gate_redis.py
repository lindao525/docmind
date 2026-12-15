"""Real isolated Redis admission follows worker completion, never waiter lifetime."""

import threading
from uuid import uuid4

import pytest
from test_model_gate import gate as gate
from test_resource_control import real_control as real_control

from app.request_control import RequestCancelled, current_control
from app.resources import model_gate
from app.resources.model_gate import ResourceAdmissionRejected, model_call_scope


def test_real_redis_keeps_capacity_after_cancel_until_actual_provider_worker_finishes(
    gate, real_control, monkeypatch
):
    controller = real_control(resource_model_principal_capacity=1)
    monkeypatch.setattr(model_gate, "get_resource_controller", lambda _: controller)
    gate.settings.resource_model_wait_seconds = 0
    started, closed, allow_provider, finished = (threading.Event() for _ in range(4))
    controls, failures = [], []

    def native_worker():
        try:
            with model_call_scope(gate.database, gate.settings, uuid4()):
                control = current_control()
                controls.append(control)
                with control.register(closed.set):
                    started.set()
                    assert allow_provider.wait(3)
        except RequestCancelled as exc:
            failures.append(exc.code)
        finally:
            finished.set()

    worker = threading.Thread(target=native_worker)
    worker.start()
    try:
        assert started.wait(2)
        controls[0].cancel("stream_cancelled")
        assert closed.wait(2)
        assert not finished.is_set()
        with pytest.raises(ResourceAdmissionRejected) as rejected:
            with model_call_scope(gate.database, gate.settings, uuid4()):
                pytest.fail("cancelled waiter prematurely returned capacity")
        assert rejected.value.status_code == 503
        assert rejected.value.code == "resource_capacity_exceeded"
    finally:
        allow_provider.set()
        worker.join(3)
    assert finished.is_set() and failures == ["stream_cancelled"]
    with model_call_scope(gate.database, gate.settings, uuid4()):
        pass


def test_real_redis_missing_owned_claim_cancels_connection_and_rejects_further_work(
    gate, real_control, monkeypatch
):
    controller = real_control()
    monkeypatch.setattr(model_gate, "get_resource_controller", lambda _: controller)
    closed = threading.Event()
    with pytest.raises(RequestCancelled) as failed:
        with model_call_scope(gate.database, gate.settings, uuid4()) as lease:
            with current_control().register(closed.set):
                # Remove only this random test namespace's principal claim;
                # no service stop, shared database flush or other owner mutation.
                assert controller._client.zrem(lease.keys[-1], lease.token) == 1
                assert closed.wait(2), "heartbeat must detect the missing Redis ownership claim"
                current_control().checkpoint()
    assert failed.value.code == "resource_lease_lost"
