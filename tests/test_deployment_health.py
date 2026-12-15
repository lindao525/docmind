"""Deployment probes: no provider RPC, mutation, leaked error or unbounded fan-out."""

import asyncio
import threading
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.deployment.health import Probe, ReadinessMonitor, application_probes
from app.deployment.schema import (
    SchemaCompatibilityError,
    check_schema,
    expected_heads,
    required_privileges,
)
from app.main import create_app


def run(coroutine):
    return asyncio.run(coroutine)


def fail():
    raise RuntimeError("https://user:secret@example.test/private?token=secret body content")


def test_live_and_unconfigured_ready_are_public_and_do_not_acquire_actor():
    def forbidden_provider(request):
        pytest.fail("health must never resolve a business actor")

    app = create_app(Settings(_env_file=None), access_provider=forbidden_provider)
    with TestClient(app) as client:
        expected = {"status": "ok", "service": "docmind"}
        assert client.get("/health").json() == expected
        assert (
            client.get("/health/live", headers={"Authorization": "Bearer invalid"}).json()
            == expected
        )
        response = client.get("/health/ready")
        assert response.status_code == 503
        assert response.headers["cache-control"] == "no-store"
        assert response.json()["components"]["database"]["code"] == "database_unavailable"
        assert response.json()["components"]["generation"]["status"] == "disabled"
    assert app.state.readiness_monitor is None


def test_required_failure_sanitized_optional_cache_degrades():
    async def scenario():
        monitor = ReadinessMonitor(
            lambda: (
                Probe("database", True, lambda: None),
                Probe("answer_cache", False, fail),
                Probe("generation", True, None, "configured"),
            )
        )
        try:
            payload = await monitor.snapshot()
            assert payload["status"] == "ready"
            assert payload["components"]["answer_cache"] == {
                "status": "degraded",
                "required": False,
                "code": "answer_cache_unavailable",
            }
            assert "secret" not in str(payload)
        finally:
            await monitor.close()
        monitor = ReadinessMonitor(lambda: (Probe("resource_control", True, fail),))
        try:
            assert (await monitor.snapshot())["status"] == "not_ready"
        finally:
            await monitor.close()

    run(scenario())


def test_concurrent_requests_share_wave_cache_and_bounded_threads():
    entered, release = threading.Event(), threading.Event()
    calls = 0

    def slow():
        nonlocal calls
        calls += 1
        entered.set()
        release.wait()

    async def scenario():
        monitor = ReadinessMonitor(lambda: (Probe("database", True, slow),), timeout=0.02, ttl=0.01)
        try:
            results = await asyncio.gather(*(monitor.snapshot() for _ in range(30)))
            assert entered.is_set()
            assert calls == 1
            assert all(result["status"] == "not_ready" for result in results)
            assert all(
                next(iter(result["components"].values()))["code"]
                in {"database_timeout", "readiness_timeout"}
                for result in results
            )
            # Simulate TTL expiry without a scheduler-sensitive wall-clock sleep.
            monitor._expires = 0
            await monitor.snapshot()
            assert calls == 1  # Expired cache cannot queue work behind an unfinished wave.
        finally:
            release.set()
            await monitor.close()
        assert all(not worker.is_alive() for worker in monitor.executor._threads)
        assert (await monitor.snapshot())["status"] == "not_ready"

    run(scenario())


def test_success_is_cached_without_repeating_dependency_work():
    calls = []

    async def scenario():
        monitor = ReadinessMonitor(lambda: (Probe("database", True, lambda: calls.append(1)),))
        try:
            for _ in range(12):
                assert (await monitor.snapshot())["status"] == "ready"
            assert calls == [1]
        finally:
            await monitor.close()

    run(scenario())


def test_application_probes_follow_feature_flags_and_only_static_model_configuration():
    settings = Settings(_env_file=None).model_copy(
        update={
            "vector_enabled": True,
            "keyword_enabled": True,
            "resource_enabled": True,
            "ingestion_enabled": True,
            "access_mode": "oidc",
            "answer_cache_enabled": True,
            "retrieval_enabled": True,
            "generation_enabled": True,
            "rerank_enabled": True,
            "query_rewrite_enabled": True,
        }
    )
    checked = []

    def dependency(name):
        return SimpleNamespace(check=lambda: checked.append(name))

    class Model:
        def __getattr__(self, name):
            if name in {"reranker", "query_rewriter"}:
                return self
            pytest.fail("model methods may not be accessed by readiness")

    state = SimpleNamespace(
        settings=settings,
        document_storage=SimpleNamespace(database=dependency("db"), objects=dependency("s3")),
        vector_storage=SimpleNamespace(store=dependency("vector")),
        keyword_service=SimpleNamespace(store=dependency("keyword")),
        resource_controller=dependency("control"),
        ingestion_broker=dependency("broker"),
        oidc_verifier=dependency("oidc"),
        answer_cache=SimpleNamespace(storage=dependency("cache")),
        observability=None,
        retrieval_service=Model(),
        answer_service=Model(),
    )

    async def scenario():
        monitor = ReadinessMonitor(lambda: application_probes(SimpleNamespace(state=state)))
        try:
            payload = await monitor.snapshot()
            assert payload["status"] == "ready"
            assert payload["components"]["generation"]["status"] == "configured"
            assert set(checked) == {
                "db",
                "s3",
                "vector",
                "keyword",
                "control",
                "broker",
                "oidc",
                "cache",
            }
        finally:
            await monitor.close()

    run(scenario())


class FakeConnection:
    def __init__(self, permitted=True):
        self.statements = []
        self.permitted = permitted

    @contextmanager
    def begin(self):
        yield self

    def execute(self, statement):
        self.statements.append(str(statement))

    def scalar(self, statement, params):
        self.statements.append(str(statement))
        assert len(params["privileges"]) == len(params["tables"])
        assert set(params["privileges"]) == {"SELECT", "INSERT", "UPDATE", "DELETE"}
        assert "documents" in params["tables"]
        return self.permitted


def fake_database(connection):
    @contextmanager
    def connect():
        yield connection

    return SimpleNamespace(
        engine=SimpleNamespace(dialect=SimpleNamespace(name="postgresql"), connect=connect)
    )


@pytest.mark.parametrize(
    "heads,permitted,code",
    [
        (["old_revision"], True, "database_schema_incompatible"),
        (list(expected_heads()), False, "database_permissions_incompatible"),
        (list(expected_heads()), True, None),
    ],
)
def test_schema_uses_effective_app_role_and_heads_without_any_mutation(
    monkeypatch, heads, permitted, code
):
    connection = FakeConnection(permitted)
    monkeypatch.setattr(
        "app.deployment.schema.MigrationContext.configure",
        lambda _: SimpleNamespace(get_current_heads=lambda: heads),
    )
    if code:
        with pytest.raises(SchemaCompatibilityError, match=code):
            check_schema(fake_database(connection))
    else:
        check_schema(fake_database(connection))
    assert connection.statements[:3] == [
        "SET TRANSACTION READ ONLY",
        "SET LOCAL statement_timeout = '1500ms'",
        "SET LOCAL lock_timeout = '1000ms'",
    ]
    assert all(
        not statement.startswith(("INSERT", "UPDATE", "DELETE", "CREATE", "GRANT"))
        for statement in connection.statements
    )


def test_schema_connection_error_is_sanitized():
    database = SimpleNamespace(
        engine=SimpleNamespace(dialect=SimpleNamespace(name="postgresql"), connect=fail)
    )
    with pytest.raises(SchemaCompatibilityError) as caught:
        check_schema(database)
    assert str(caught.value) == "database_unavailable"
    assert caught.value.__suppress_context__


def test_injected_adapter_without_an_engine_keeps_its_service_startup_contract():
    # The real Database always has an engine. Explicit test adapters may only expose
    # service.check(), as before the deployment gate was introduced.
    check_schema(SimpleNamespace())


def test_readiness_configuration_failure_is_safe_and_fail_closed():
    async def scenario():
        monitor = ReadinessMonitor(fail)
        try:
            payload = await monitor.snapshot()
            assert payload["status"] == "not_ready"
            assert payload["components"]["runtime"]["code"] == "readiness_configuration_unavailable"
            assert "secret" not in str(payload)
        finally:
            await monitor.close()

    run(scenario())


def test_ready_before_lifespan_is_unavailable():
    with TestClient(create_app(Settings(_env_file=None))) as client:
        client.app.state.readiness_monitor = None
        assert client.get("/health/ready").status_code == 503


def test_startup_schema_failure_prevents_serving_and_keeps_error_sanitized(monkeypatch):
    service = SimpleNamespace(
        database=object(), check=lambda: pytest.fail("schema gate must run first")
    )
    monkeypatch.setattr(
        "app.main.check_schema",
        lambda *_: (_ for _ in ()).throw(SchemaCompatibilityError("database_schema_incompatible")),
    )
    with pytest.raises(SchemaCompatibilityError, match="database_schema_incompatible"):
        with TestClient(create_app(Settings(_env_file=None), document_storage=service)):
            pytest.fail("startup must not serve an incompatible schema")


def test_schema_privileges_do_not_require_admin_or_ledger_identity_deletion():
    full = required_privileges()
    assert "principals:SELECT" in full
    assert "principals:INSERT" not in full
    assert "model_calls:DELETE" not in full
    assert "document_contents:DELETE" not in full
    assert "ingestion_embeddings:DELETE" in full
    assert "knowledge_bases:UPDATE" in full
    assert set(full.values()) == {"SELECT", "INSERT", "UPDATE", "DELETE"}
    disabled = required_privileges(Settings(_env_file=None))
    assert "ingestion_jobs:SELECT" in disabled  # Historical audit remains available.
    assert "ingestion_jobs:INSERT" not in disabled
    assert not any(key.startswith("model_calls:") for key in disabled)
