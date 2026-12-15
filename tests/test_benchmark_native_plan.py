"""Only native runner's spend/replay boundaries; no service or provider traffic."""

import asyncio
from types import SimpleNamespace

import pytest

from scripts import benchmark_rag as runner


def instance(phases=None):
    value = object.__new__(runner.NativeBenchmark)
    value.report = {"phases": phases or {"preflight": {"status": "verified"}}}
    value.allow_paid = value.allow_load = False
    return value


def test_fixed_native_plan_separates_principals_and_charges_only_eight_rpcs():
    plan = runner.plan_document()
    phases = plan["request_plan"]
    assert sum(phase["generation_ceiling"] for phase in phases) == 8
    assert plan["maximum_embedding_calls"] == plan["maximum_rerank_calls"] == 0
    assert plan["planned_reservation_micro_cny"] == 851968 < 1000000
    assert plan["reader_maximum_requests"] == 27 < 30
    assert [phase["concurrency"] for phase in phases if phase["phase"] in runner.HOT] == [1, 2, 4]
    assert phases[-1]["principals"] == ["reader", "admin"]
    assert phases[-1]["single_principal_concurrency_claim"] is False
    assert plan["phase_order"].index("hot_c4") < plan["phase_order"].index("cold_sse")


@pytest.mark.parametrize("name", ["prime", "hot_c1", "cold_concurrent"])
def test_explicit_gate_fails_before_ledger_rate_or_http(name):
    value = instance()
    with pytest.raises(runner.VerificationError, match="explicit_execution_gate_required"):
        value.begin_native(name)


@pytest.mark.parametrize("name", ["prime", "hot_c1", "cold_sse", "cold_concurrent"])
def test_attempted_phase_cannot_replay_even_with_both_execution_flags(name):
    value = instance({name: {"status": "attempted"}})
    value.allow_paid = value.allow_load = True
    with pytest.raises(runner.VerificationError, match="attempted_phase_never_replayed"):
        value.begin_native(name)


def test_verified_phase_is_reused_without_http():
    value = instance({"prime": {"status": "verified"}})
    assert value.begin_native("prime") is None


def test_finite_attempt_is_persisted_before_load_handoff(monkeypatch):
    value = instance()
    value.base = "http://127.0.0.1:8000"
    value.headers = lambda role: {"Authorization": "Bearer unit-test-only"}
    phase, saved = {"attempts": []}, []
    value.save = lambda: saved.append(len(phase["attempts"]))

    async def no_network(plan, requests, *, client):
        assert saved == [1]
        assert phase["attempts"][0]["recorded_before_post_at"]
        assert plan.request_count == 8 and plan.concurrency == 4
        assert client._trust_env is False
        assert requests[0].body == {"cache_mode": "use"}
        return {"samples": []}

    monkeypatch.setattr(runner, "run_load", no_network)
    result = asyncio.run(
        value.load_one(phase, "reader", "/api/v1/answers/stream", {"cache_mode": "use"}, 8, 4)
    )
    assert result == {"samples": []}


def test_insufficient_live_rate_credit_stops_before_durable_attempt_or_http():
    value = instance()
    value.allow_paid = True
    value.settings = SimpleNamespace(
        generation_max_output_tokens=2048, resource_model_principal_capacity=1
    )
    value.report["phases"]["preflight"]["controls"] = {"resource_model_principal_capacity": 1}
    value.invariants = lambda: []
    value.rate_snapshot = lambda role: {
        "dimensions": {"principal": {"remaining_requests_floor": 0}}
    }
    with pytest.raises(runner.VerificationError, match="request_rate_credit_insufficient"):
        value.begin_native("prime")
    assert "prime" not in value.report["phases"]


def test_configuration_drift_stops_before_model_fence_or_http():
    value = instance()
    value.allow_paid = True
    value.settings = SimpleNamespace(resource_model_principal_capacity=2)
    value.report["phases"]["preflight"]["controls"] = {"resource_model_principal_capacity": 1}
    with pytest.raises(runner.VerificationError, match="preflight_resource_configuration_changed"):
        value.begin_native("prime")
    assert "prime" not in value.report["phases"]
