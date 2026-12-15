"""Narrow offline report behavior checks; no provider or service calls."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from scripts.report_evidence import EvidenceError, EvidenceSpec, VerifiedEvidence
from scripts.report_performance import (
    OUTCOMES,
    TIMINGS,
    _measurement_context,
    _window,
    build_performance,
)

ROOT = Path(__file__).resolve().parents[1]


def verified(identifier: str, payload: object, path: str = "data/example.json") -> VerifiedEvidence:
    raw = json.dumps(payload).encode()
    sha = hashlib.sha256(raw).hexdigest()
    return VerifiedEvidence(EvidenceSpec(identifier, path, sha, "performance"), raw, sha, len(raw))


@pytest.fixture
def pinned():
    paths = {
        "native_summary": "native-summary.json",
        "native_run": "native-verification.json",
        "control_run": "lab-eda11f14251a479eb945/run.json",
        "control_analysis": "lab-eda11f14251a479eb945/analysis.json",
        "diagnostic": "lab-949a0deb1c344cdf9597/diagnostic-single.json",
    }
    for phase in ("prime", "hot_c1", "hot_c2", "hot_c4", "cold_sse", "cold_concurrent"):
        paths[phase] = f"benchmark-0fceaffb-99b1-40fc-9a0e-55b0f40f98e3/{phase}.json"
    return {
        f"performance_{key}": verified(
            f"performance_{key}",
            json.loads((ROOT / "data/lesson24" / path).read_text(encoding="utf-8-sig")),
            "data/lesson24/" + path,
        )
        for key, path in paths.items()
    }


@pytest.fixture
def biased_window():
    empty = {"n": 0, "min": None, "max": None, "mean": None, "p50": None, "p95": None, "p99": None}
    all_total = {
        "n": 2,
        "min": 1.0,
        "max": 100.0,
        "mean": 50.5,
        "p50": 1.0,
        "p95": 100.0,
        "p99": 100.0,
    }
    success_total = {
        "n": 1,
        "min": 1.0,
        "max": 1.0,
        "mean": 1.0,
        "p50": 1.0,
        "p95": 1.0,
        "p99": 1.0,
    }
    samples = []
    for index, (outcome, elapsed) in enumerate((("success", 1.0), ("timeout", 100.0))):
        samples.append(
            {
                "index": index,
                "outcome": outcome,
                "started_offset_seconds": 0.0,
                **dict.fromkeys(TIMINGS),
                "total_seconds": elapsed,
                "cache_state": "hit" if index == 0 else None,
                "query": "PRIVATE_QUERY",
                "provider_profile": "SECRET",
            }
        )
    return {
        "schema_version": 1,
        "model": "bounded_closed_loop",
        "coordinated_omission": True,
        "arrival_rate_capacity_claim": False,
        "plan": {"request_count": 2, "concurrency": 2, "endpoint": "/api/v1/answers"},
        "sequence": [0, 0],
        "samples": samples,
        "summary": {
            "completed": 2,
            "outcomes": {**dict.fromkeys(OUTCOMES, 0), "success": 1, "timeout": 1},
            "window_seconds": 100.0,
            "success_throughput_per_second": 0.01,
            "latency_seconds": {
                "all_completed": {**dict.fromkeys(TIMINGS, empty), "total_seconds": all_total},
                "success_only": {**dict.fromkeys(TIMINGS, empty), "total_seconds": success_total},
            },
        },
    }


def test_success_subset_does_not_hide_failure_denominator_or_missing_timing(biased_window):
    result = _window(biased_window, verified("performance_example", biased_window), "", asgi=True)
    assert result["outcome_denominator"] == 2
    assert result["success_fraction"] == 0.5
    assert result["success_throughput_per_second"] == 0.01
    assert result["completed_throughput_per_second"] == 0.02
    all_latency = result["latency_seconds"]["all_completed"]
    success = result["latency_seconds"]["success_only"]
    assert all_latency["total_seconds"]["p95"] == 100
    assert success["total_seconds"]["p95"] == 1
    assert success["total_seconds"]["population_denominator"] == 1
    assert all_latency["headers_seconds"]["n"] == 0
    assert all_latency["headers_seconds"]["p50"] is None
    assert all_latency["headers_seconds"]["missing"] == 2
    assert all_latency["total_seconds"]["p50"] == 1  # nearest rank, not median interpolation
    assert all_latency["total_seconds"]["p95_is_sample_max"] is True
    assert result["ttft_seconds"] is None
    assert "PRIVATE_QUERY" not in json.dumps(result)
    assert "SECRET" not in json.dumps(result)


@pytest.mark.parametrize("field", ["p50", "p95", "p99", "n"])
def test_rejects_unmatched_reported_latency(biased_window, field):
    biased_window["summary"]["latency_seconds"]["all_completed"]["total_seconds"][field] = 999
    with pytest.raises(EvidenceError, match="PERFORMANCE_SUMMARY_MISMATCH"):
        _window(biased_window, verified("performance_example", biased_window), "", asgi=True)


def test_rejects_duplicate_raw_sample_indices(biased_window):
    biased_window["samples"][1]["index"] = 0
    with pytest.raises(EvidenceError, match="PERFORMANCE_SAMPLE_INDEX"):
        _window(biased_window, verified("performance_example", biased_window), "", asgi=True)


def test_rejects_outcome_denominator_that_excludes_failure(biased_window):
    biased_window["summary"]["completed"] = 1
    biased_window["summary"]["outcomes"]["timeout"] = 0
    with pytest.raises(EvidenceError, match="PERFORMANCE_SUMMARY_MISMATCH"):
        _window(biased_window, verified("performance_example", biased_window), "", asgi=True)


def test_rejects_asgi_fabricated_network_timing(biased_window):
    biased_window["samples"][0]["first_draft_seconds"] = 0.1
    with pytest.raises(EvidenceError, match="PERFORMANCE_UNSUPPORTED_TIMING"):
        _window(biased_window, verified("performance_example", biased_window), "", asgi=True)


def test_actual_offline_samples_and_separate_experiment_groups(pinned):
    result = build_performance(pinned)
    assert result["schema_version"] == 1
    assert result["groups"]["native"]["request_count"] == 28
    assert result["groups"]["native"]["outcomes"]["success"] == 28
    assert result["control_summary"]["request_count"] == 72
    assert result["control_summary"]["window_count"] == 18
    assert result["control_summary"]["excluded_warmup_requests"] == 6
    assert result["control_summary"]["outcomes"] == {
        "success": 52,
        "rejected": 8,
        "business_error": 4,
        "protocol_error": 0,
        "transport_error": 0,
        "timeout": 8,
    }
    hot = [w for w in result["native_windows"] if w["phase"].startswith("hot_")]
    assert sum(w["request_count"] for w in hot) == 24
    assert all(w["new_model_requests"] == 0 and w["cache_states"] == ["hit"] for w in hot)
    singleflight = [w for w in result["control_windows"] if w["case"] == "singleflight_cold"]
    assert sum(w["outcomes"]["timeout"] for w in singleflight) == 8
    assert all(
        w["latency_seconds"]["success_only"]["total_seconds"]["p95"] is None for w in singleflight
    )
    assert result["control_error_codes"]["http_503"] == 4
    assert "retrieval_busy" not in result["control_error_codes"]
    assert len(result["control_comparisons"]) == 3
    assert result["diagnostic"]["sql_calls"] == 3297
    assert result["diagnostic"]["window"]["request_count"] == 1
    assert result["groups"]["native"]["pooled_latency"] is None
    cold = result["native_windows"][-1]
    assert cold["principal_count"] == 2
    assert len(cold["constituent_windows"]) == 2
    assert cold["latency_seconds"]["all_completed"]["total_seconds"]["p95"] == (
        max(
            w["latency_seconds"]["all_completed"]["total_seconds"]["p95"]
            for w in cold["constituent_windows"]
        )
    )


def test_rejects_configuration_confounding(pinned):
    raw = pinned["performance_control_run"].json()
    raw["profiles"][1]["limits"]["generation_max_parallel"] = 3
    pinned["performance_control_run"] = verified("performance_control_run", raw)
    with pytest.raises(EvidenceError, match="PERFORMANCE_CONFOUNDED_COMPARISON"):
        build_performance(pinned)


def test_rejects_paired_window_protocol_confounding(pinned):
    raw = pinned["performance_control_run"].json()
    raw["profiles"][1]["windows"][0]["load"]["plan"]["deadline_seconds"] = 30
    pinned["performance_control_run"] = verified("performance_control_run", raw)
    with pytest.raises(EvidenceError, match="PERFORMANCE_CONFOUNDED_COMPARISON"):
        build_performance(pinned)


def test_rejects_analysis_ratio_without_raw_support(pinned):
    raw = copy.deepcopy(pinned["performance_control_analysis"].json())
    raw["cold_comparisons"][1]["observed_goodput_ratio"] = 10
    pinned["performance_control_analysis"] = verified("performance_control_analysis", raw)
    with pytest.raises(EvidenceError, match="PERFORMANCE_SUMMARY_MISMATCH"):
        build_performance(pinned)


def test_measurement_context_projects_environment_and_exact_text_line_sources(pinned):
    paths = {
        "control_environment": "lab-eda11f14251a479eb945/environment-during-baseline.json",
        "native_notes": "native-summary.md",
        "findings": "performance-findings.md",
    }
    for suffix, path in paths.items():
        relative = "data/lesson24/" + path
        raw = (ROOT / relative).read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        identifier = "performance_" + suffix
        pinned[identifier] = VerifiedEvidence(
            EvidenceSpec(identifier, relative, sha, "performance"), raw, sha, len(raw)
        )
    context = _measurement_context(
        pinned,
        pinned["performance_native_run"].json(),
        pinned["performance_control_run"].json(),
        pinned["performance_control_analysis"].json(),
    )
    native, control = context["native"], context["control"]
    assert native["host"]["platform"] == "Windows"
    assert native["host"]["logical_processors"] == 8
    assert native["memory_observation"] == {
        "scope": "native_preflight_snapshot_only",
        "free_memory_kib": 4745620,
        "total_memory_kib": 24943928,
    }
    assert native["answer_cache_ttl_seconds"] == 300
    assert all(
        p["renewal_seconds"] == 0.1 and p["overhead_in_measurement"] is True
        for p in native["hot_protection"]
    )
    assert native["hot_batches_within_cache_ttl_as_reported"] is True
    assert native["prime_vs_cold_sse_speed_comparison_valid"] is False
    assert control["environment_snapshot"]["cpu"][0]["NumberOfCores"] == 4
    assert control["environment_snapshot"]["all_process_count"] == 643
    assert control["memory_observation"] is None  # Native snapshot is not control-time memory.
    assert control["profile_order"] == ["production_limits", "principal_capacity_only"]
    assert control["profiles_sequential"] is True
    assert control["randomized_crossover"] is False
    assert control["repeat_stability_established"] is False
    text_sources = [source for source in context["sources"] if "line_number" in source]
    assert {(s["id"], s["line_number"]) for s in text_sources} == {
        ("performance_native_notes", 14),
        ("performance_native_notes", 16),
        ("performance_findings", 29),
    }
    assert all("json_pointer" not in source for source in text_sources)
