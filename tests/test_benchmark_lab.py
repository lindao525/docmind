"""Controlled lab safety/transport tests; no deployment, login or paid calls."""

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import httpx2
import pytest
from pydantic import SecretStr
from sqlalchemy import create_engine, text

from app.benchmark.load import summarize
from app.config import Settings
from scripts import benchmark_lab as runner
from scripts import benchmark_lab_fixtures as fixtures


def settings():
    return Settings(_env_file=None)


def test_owned_resources_fence_and_isolation():
    first, second = fixtures.OwnedResources.fresh(), fixtures.OwnedResources.fresh()
    first.guard()
    assert len(first.vector_prefix) <= 24
    assert first.schema != second.schema
    assert "public" not in first.schema
    with pytest.raises(ValueError):
        replace(first, bucket="docmind-originals").guard()
    for invalid in ("public", "a" * 19, "A" * 20, "a" * 20 + ";DROP"):
        with pytest.raises(ValueError):
            fixtures.OwnedResources.for_id(invalid)


@pytest.mark.parametrize("delay", [-1, 3, float("nan"), float("inf"), True])
def test_delay_bounds(delay):
    with pytest.raises(ValueError):
        fixtures.Delays(first_seconds=delay)


def test_preflight_is_offline_and_reports_missing_config(monkeypatch):
    monkeypatch.setattr(httpx2.Client, "send", lambda *a, **kw: pytest.fail("network"))
    report = fixtures.preflight(settings())
    assert report["network_requests"] == report["paid_provider_requests"] == 0
    assert report["no_resource_changes"]
    assert not report["configuration_ready"]
    assert set(report["identity_tables_copied"]) == set(fixtures.IDENTITY_TABLES)
    assert "model_calls" not in report["identity_tables_copied"]


def test_isolated_settings_keep_real_stack_limits_and_never_real_key():
    original = settings()
    owned = fixtures.OwnedResources.fresh()
    isolated = fixtures.isolated_settings(original, owned)
    assert isolated.resource_namespace == owned.control_namespace
    assert isolated.answer_cache_namespace == owned.body_namespace
    assert isolated.generation_max_parallel == original.generation_max_parallel
    assert isolated.model_api_key.get_secret_value() == "explicit-nonbillable-controlled-transport"
    assert original.model_api_key is None


def test_provider_json_sse_verifier_and_content_free_counters():
    provider = fixtures.ControlledProvider(fixtures.Delays(0, 0, 0, 0))
    messages = [
        {"role": "system", "content": "回答员"},
        {
            "role": "user",
            "content": json.dumps({"evidence": [{"text": "虚构 350 元。", "id": "E1"}]}),
        },
    ]
    payload = {"input": {"messages": messages}}
    with httpx2.Client(transport=httpx2.MockTransport(provider.handler), trust_env=False) as client:
        result = client.post("https://blocked.example/model", json=payload).json()
        answer = json.loads(result["output"]["choices"][0]["message"]["content"])
        assert answer["citations"] == ["E1"]
        assert answer["claims"][0]["supports"][0]["quote"] == "虚构 350 元。"
        with client.stream(
            "POST",
            "https://blocked.example/model",
            json=payload,
            headers={"x-dashscope-sse": "enable"},
        ) as streamed:
            wire = b"".join(streamed.iter_bytes())
        assert wire.count(b"event:result") == 3
        messages[0]["content"] = "核对员"
        checked = client.post("https://blocked.example/model", json=payload).json()
        assert json.loads(checked["output"]["choices"][0]["message"]["content"])["claims"][0][
            "supported"
        ]
    assert provider.snapshot() == {
        "embedding_document": 0,
        "embedding_query": 0,
        "generate": 2,
        "verify": 1,
    }
    assert "350" not in json.dumps(provider.snapshot())


def test_native_embedding_adapter_uses_budget_and_validates_synthetic_transport():
    owned = fixtures.OwnedResources.fresh()
    configured = fixtures.isolated_settings(settings(), owned)
    calls = []
    budget = SimpleNamespace(
        reserve=lambda *args: calls.append("reserve") or "id",
        finish=lambda *args, **kwargs: calls.append(("finish", kwargs)),
    )
    # This unit test disables resource admission only in its independent settings.
    configured = configured.model_copy(update={"resource_enabled": False})
    provider = fixtures.ControlledProvider(fixtures.Delays(0, 0, 0, 0))
    adapter = provider.embedding(budget, configured)
    try:
        result = adapter.embed(("虚构资料",), "document")
        assert len(result.vectors[0].values) == configured.embedding_dimensions
        assert calls[0] == "reserve"
        assert calls[-1] == ("finish", {"settle": True})
        assert provider.snapshot()["embedding_document"] == 1
    finally:
        adapter.close()


def test_asgi_timing_discard_recomputes_summary():
    sample = {
        "outcome": "success",
        **dict.fromkeys(runner.UNSUPPORTED_ASGI, 0.7),
        "total_seconds": 1.5,
    }
    report = {"samples": [sample], "summary": summarize([sample], 2)}
    exported = runner.buffered_transport_report(report)
    for field in runner.UNSUPPORTED_ASGI:
        assert exported["samples"][0][field] is None
        assert exported["summary"]["latency_seconds"]["success_only"][field]["n"] == 0
    assert exported["summary"]["latency_seconds"]["success_only"]["total_seconds"]["mean"] == 1.5


def test_hot_reset_preserves_cache_and_only_deletes_exact_owner_keys(monkeypatch):
    owned = fixtures.OwnedResources.fresh()
    configured = settings().model_copy(
        update={
            "control_redis_url": SecretStr("redis://127.0.0.1:6379/0"),
            "answer_cache_redis_url": SecretStr("redis://127.0.0.1:6380/0"),
        }
    )
    deleted = []
    tracker = fixtures.OwnedRedisKeys(owned)
    resource = f"dmcontrol:{{{owned.control_namespace}}}:request:rate:global"
    fence = f"dmc:{{{owned.control_namespace}}}:digest:pointer"
    body = f"dmc:{owned.body_namespace}:digest:owner"
    tracker.record("resource", resource)
    tracker.record("fence", fence)
    tracker.record("body", body)

    class FakeRedis:
        def scan_iter(self, **kwargs):
            pytest.fail("SCAN is forbidden by the real service ACL")

        def keys(self, *args):
            pytest.fail("KEYS is forbidden by the real service ACL")

        def delete(self, *keys):
            deleted.extend(keys)

        def close(self):
            pass

    monkeypatch.setattr(fixtures.redis.Redis, "from_url", lambda *a, **kw: FakeRedis())
    fixtures.clear_owned_redis(configured, owned, tracker=tracker, body=False)
    assert deleted == [resource]
    deleted.clear()
    fixtures.clear_owned_redis(configured, owned, tracker=tracker, body=True)
    assert set(deleted) == {resource, fence, body}
    with pytest.raises(ValueError):
        tracker.record("resource", "dmcontrol:{another-run}:request:rate:global")


def test_tracker_covers_all_controller_instances_and_restores_methods():
    from uuid import uuid4

    from app.access.context import AccessContext

    owned = fixtures.OwnedResources.fresh()
    configured = fixtures.isolated_settings(settings(), owned).model_copy(
        update={
            "resource_key_secret": SecretStr("unit-key-only"),
        }
    )
    scope = AccessContext(uuid4(), uuid4())
    original = fixtures.ResourceController._keys
    tracker = fixtures.OwnedRedisKeys(owned)
    with tracker.install():
        # Separate instances represent pipeline setup and independent profile factories.
        first, second = (
            fixtures.ResourceController(configured),
            fixtures.ResourceController(configured),
        )
        keys = first._keys(scope, "model") + second._keys(scope, "request")
        fences = second._fence_keys("question-hash")
        storage = fixtures.RedisAnswerStorage.__new__(fixtures.RedisAnswerStorage)
        storage.namespace = owned.body_namespace
        body_key = storage.key("a" * 64, "b" * 32)
        assert set(tracker.snapshot(body=True)[0]) == set(keys + fences)
        assert tracker.snapshot(body=True)[1] == (body_key,)
        unrelated = fixtures.ResourceController(
            configured.model_copy(update={"resource_namespace": "unrelated-run"})
        )
        unrelated._keys(scope, "request")
        assert len(tracker.snapshot(body=True)[0]) == 14
    assert fixtures.ResourceController._keys is original


def test_sql_diagnostics_records_counts_without_statement_or_parameters():
    engine = create_engine("sqlite://")
    qdrant = SimpleNamespace(_request=lambda *args: {})
    opensearch = SimpleNamespace(request=lambda *args: {})
    lab = SimpleNamespace(
        database=SimpleNamespace(engine=engine),
        vectors=SimpleNamespace(store=qdrant),
        keywords=SimpleNamespace(store=opensearch),
    )
    diagnostics = runner.Diagnostics()
    with diagnostics.observe(lab), engine.connect() as connection:
        connection.execute(text("SELECT :secret"), {"secret": "must-not-retain"})
        qdrant._request("GET", "private-body")
        opensearch.request("POST", "private-path")
    values = diagnostics.snapshot()
    assert values["sql_calls"] == values["pool_checkout_events"] == 1
    assert values["pool_peak_checked_out"] == 1
    assert values["pool_checked_out"] == 0
    assert values["qdrant_calls"] == values["opensearch_calls"] == 1
    assert "secret" not in json.dumps(values)
    assert "SELECT" not in json.dumps(values)
    engine.dispose()


def test_expected_rpc_counts_independently_prove_hit_and_singleflight():
    assert runner.expected_calls("cold_bypass", 4)["generate"] == 4
    assert sum(runner.expected_calls("hot_hit", 4).values()) == 0
    assert runner.expected_calls("singleflight_cold", 4)["generate"] == 1


def test_smoke_retains_core_matrix_with_bounded_nine_windows_per_profile():
    plan = runner.scenario_plan("smoke")
    assert len(plan) == 9
    assert sum(endpoint.endswith("/stream") for endpoint, _, _ in plan) == 4
    assert [c for endpoint, case, c in plan if case == "cold_bypass"] == [1, 2, 4]
    assert len(runner.scenario_plan("matrix")) == 16
    assert runner.expected_calls("keyword", 4)["embedding_query"] == 0


def test_principal_capacity_profile_is_a_single_factor_comparison():
    original = settings()
    changed = runner.principal_capacity_profile(original)
    assert {
        name
        for name in type(original).model_fields
        if getattr(original, name) != getattr(changed, name)
    } == {"resource_model_principal_capacity"}
    assert changed.resource_model_principal_capacity == 2


def test_identity_copy_refuses_public_and_foreign_schema():
    for name in ("public", "docmind_test_123", "docmind_lab_" + "a" * 20 + '";'):
        with pytest.raises(ValueError):
            fixtures.copy_identity_metadata(None, name)


def test_preflight_refuses_remote_service_even_when_named_resources_are_isolated():
    configured = settings().model_copy(
        update={"qdrant_url": "https://remote.example", "embedding_dimensions": 64}
    )
    missing = fixtures.preflight(configured)["missing_fields"]
    assert "qdrant_url_must_be_loopback" in missing
    assert "embedding_dimensions_1024_pipeline_contract" in missing


def test_stream_close_guard_waits_for_actual_session_closed_event():
    async def exercise():
        closed = asyncio.Event()
        session = SimpleNamespace(closed=closed)
        manager = SimpleNamespace(snapshot=lambda: (session,))
        lab = SimpleNamespace(
            applications=[SimpleNamespace(state=SimpleNamespace(answer_stream_manager=manager))],
            lifecycle={"retain": False},
        )
        guard = asyncio.create_task(runner.await_closed_streams(lab))
        await asyncio.sleep(0)
        assert not guard.done()
        closed.set()
        await guard
        assert not lab.lifecycle["retain"]

    asyncio.run(exercise())


def test_fresh_authorization_requires_explicit_bounded_lifetime():
    remaining, required = runner.authorization_lifetime(400, 4, 1, 30, now=100)
    assert remaining == 300 and required == 135
    assert runner.authorization_lifetime(220, 4, 1, 25, now=100)[1] == 115
    assert runner.authorization_lifetime(220, 1, 1, 25, now=100)[1] == 40
    with pytest.raises(ValueError):
        runner.authorization_lifetime(130, 4, 1, 30, now=100)


def test_timed_out_window_returns_samples_before_caller_stops_run(monkeypatch):
    from contextlib import nullcontext
    from uuid import uuid4

    samples = [
        {"outcome": "timeout", "total_seconds": 15.0, **dict.fromkeys(runner.UNSUPPORTED_ASGI)}
        for _ in range(4)
    ]

    async def fake_load(*args, **kwargs):
        return {"samples": samples, "summary": summarize(samples, 60)}

    async def already_closed(lab):
        return True

    monkeypatch.setattr(runner, "run_load", fake_load)
    monkeypatch.setattr(runner, "await_closed_streams", already_closed)
    monkeypatch.setattr(runner, "clear_owned_redis", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.Diagnostics, "observe", lambda *args: nullcontext())
    lab = SimpleNamespace(
        settings=None,
        owned=None,
        key_tracker=None,
        series_id=uuid4(),
        provider=SimpleNamespace(snapshot=lambda: runner.expected_calls("hot_hit", 4)),
        lifecycle={"retain": False},
    )
    row = asyncio.run(runner.window(lab, None, "/api/v1/answers", "cold_bypass", 1, 4, 15))
    assert row["load"]["summary"]["outcomes"]["timeout"] == 4
    assert len(row["load"]["samples"]) == 4
    assert not lab.lifecycle["retain"]
    assert row["actual_workers_closed"]
    assert row["provider_rpc"]["finality"] == "all_actual_workers_closed"


def test_actual_worker_drain_tracks_service_return_after_client_cancellation():
    import threading

    workers = fixtures.WorkerDrain()
    started, release = threading.Event(), threading.Event()

    def work():
        started.set()
        release.wait(1)

    thread = threading.Thread(target=workers.wrap(work))
    thread.start()
    assert started.wait(1)
    assert workers.count() == 1
    assert not workers.wait(0)
    release.set()
    thread.join(1)
    assert workers.wait(0)
    assert workers.count() == 0


def test_loop_lag_monitors_actual_running_loop():
    async def exercise():
        stopped, values = asyncio.Event(), []
        task = asyncio.create_task(runner.loop_lag(stopped, values, interval=0.001))
        await asyncio.sleep(0.06)
        stopped.set()
        await task
        assert values and all(value >= 0 for value in values)

    asyncio.run(exercise())
