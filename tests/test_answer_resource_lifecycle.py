"""Application retains shared control clients until each owning lifespan drains."""

import os
import threading
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.access.context import access_scope, legacy_context
from app.answer_cache.storage import CacheUnavailable
from app.config import Settings
from app.errors import APIError, register_error_handlers
from app.generation.service import AnswerService
from app.main import create_app
from app.request_control import RequestCancelled, RequestControl, request_control_scope
from app.resources import model_gate
from app.resources.models import ResourceUnavailable


class Control:
    def __init__(self, settings):
        self.failed = False
        self.closed = 0

    def check(self):
        if self.failed:
            raise ResourceUnavailable()

    def close(self):
        self.closed += 1


def configuration():
    return Settings(_env_file=None).model_copy(
        update={
            "resource_enabled": True,
            "resource_namespace": "lifecycle-" + uuid4().hex,
        }
    )


def document_storage():
    return SimpleNamespace(database=SimpleNamespace(), check=lambda: None)


def test_closing_one_app_retains_control_pool_for_another_live_app(monkeypatch):
    settings = configuration()
    monkeypatch.setattr(model_gate, "ResourceController", Control)
    first = create_app(settings, document_storage=document_storage())
    second = create_app(settings, document_storage=document_storage())
    with TestClient(first) as one:
        control = first.state.resource_controller
        with TestClient(second) as two:
            assert second.state.resource_controller is control
            assert one.get("/ready").status_code == two.get("/ready").status_code == 200
        assert control.closed == 0
        assert one.get("/ready").json()["resource_control"] == "ok"
    assert control.closed == 1


def test_control_readiness_fails_closed_but_cache_body_degrades(monkeypatch):
    settings = configuration()
    monkeypatch.setattr(model_gate, "ResourceController", Control)

    def unavailable():
        raise CacheUnavailable("synthetic private cache backend detail")

    cache = SimpleNamespace(storage=SimpleNamespace(check=unavailable), close=lambda: None)
    app = create_app(
        settings,
        document_storage=document_storage(),
        answer_service=SimpleNamespace(answer_cache=cache),
    )
    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        assert ready.json()["answer_cache"] == "degraded"
        app.state.resource_controller.failed = True
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["error"]["code"] == "resource_unavailable"
        assert "synthetic" not in response.text


def test_independent_provider_cancellation_has_safe_json_status():
    app = FastAPI()
    register_error_handlers(app)

    @app.get("/provider")
    def provider():
        raise RequestCancelled("resource_lease_lost")

    with TestClient(app) as client:
        response = client.get("/provider")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "resource_lease_lost"


@pytest.mark.parametrize("failed_start", [1, 2])
@pytest.mark.parametrize("release_fails", [False, True])
def test_partial_request_thread_start_failure_retires_every_owned_resource(
    monkeypatch, failed_start, release_fails
):
    class Lease:
        released = False

        def check(self):
            pass

        def renew(self):
            pass

        def release(self):
            self.released = True
            if release_fails:
                raise ResourceUnavailable()

    lease = Lease()
    controller = SimpleNamespace(acquire=lambda *args, **kwargs: lease)
    settings = configuration().model_copy(update={"resource_local_max_requests": 1})
    service = AnswerService(
        SimpleNamespace(),
        SimpleNamespace(profile=object()),
        settings,
        resource_controller=controller,
    )
    control = RequestControl(5)
    attempted, joined = [], []
    original_start, original_join = threading.Thread.start, threading.Thread.join
    failure = RuntimeError("synthetic private thread creation failure")

    def start(thread):
        attempted.append(thread)
        if len(attempted) == failed_start:
            raise failure
        return original_start(thread)

    def join(thread, *args, **kwargs):
        joined.append(thread)
        return original_join(thread, *args, **kwargs)

    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Thread, "join", join)
    with access_scope(legacy_context()), request_control_scope(control):
        with service.reserve(uuid4()) as admission:
            with pytest.raises(APIError) as error:
                service.prepare_admission(admission, None)
            assert error.value.code == "resource_control_unavailable"
            assert error.value.status_code == 503
            assert error.value.__cause__ is failure
            assert "synthetic" not in error.value.message
            assert admission.request_lease is None
            assert not control._guards
    assert lease.released
    assert joined == attempted[: failed_start - 1]
    assert not any(thread.is_alive() for thread in attempted)
    assert service.request_slots.acquire(blocking=False)
    service.request_slots.release()
    assert service.slots.acquire(blocking=False)
    assert service.slots.acquire(blocking=False)
    service.slots.release()
    service.slots.release()


def test_failed_controller_constructor_does_not_retain_an_owner(monkeypatch):
    settings = configuration()
    key = (os.getpid(), id(settings))

    def fail(settings):
        raise RuntimeError("synthetic controller setup failure")

    monkeypatch.setattr(model_gate, "ResourceController", fail)
    app = create_app(settings, document_storage=document_storage())
    with pytest.raises(RuntimeError, match="synthetic controller setup failure"):
        with TestClient(app):
            pass
    assert key not in model_gate._controller_owners
    assert key not in model_gate._controllers


def test_startup_failure_after_retain_releases_its_controller(monkeypatch):
    settings = configuration()
    instances = []

    def controller(config):
        result = Control(config)
        instances.append(result)
        return result

    def unavailable():
        raise RuntimeError("synthetic storage startup failure")

    monkeypatch.setattr(model_gate, "ResourceController", controller)
    storage = document_storage()
    storage.check = unavailable
    app = create_app(settings, document_storage=storage)
    with pytest.raises(RuntimeError, match="synthetic storage startup failure"):
        with TestClient(app):
            pass
    assert len(instances) == 1 and instances[0].closed == 1
    key = (os.getpid(), id(settings))
    assert key not in model_gate._controller_owners
    assert key not in model_gate._controllers
