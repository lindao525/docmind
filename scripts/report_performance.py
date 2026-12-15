"""Offline extraction of pinned performance evidence; never executes a workload."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from typing import Any

from scripts.report_evidence import EvidenceError, VerifiedEvidence

OUTCOMES = ("success", "rejected", "business_error", "protocol_error", "transport_error", "timeout")
TIMINGS = (
    "headers_seconds",
    "first_event_seconds",
    "first_draft_seconds",
    "final_seconds",
    "total_seconds",
)
PHASES = ("prime", "hot_c1", "hot_c2", "hot_c4", "cold_sse", "cold_concurrent")


def _require(condition: bool, code: str = "PERFORMANCE_INVALID") -> None:
    if not condition:
        raise EvidenceError(code)


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _same(actual: Any, expected: Any) -> None:
    if _number(actual) and _number(expected):
        _require(
            math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9),
            "PERFORMANCE_SUMMARY_MISMATCH",
        )
    else:
        _require(
            type(actual) is type(expected) and actual == expected, "PERFORMANCE_SUMMARY_MISMATCH"
        )


def _source(evidence: VerifiedEvidence, pointer: str) -> dict:
    return {**evidence.reference(), "json_pointer": pointer}


def _text_source(evidence: VerifiedEvidence, marker: str) -> dict:
    """Reference a pinned narrative claim without copying arbitrary source prose."""
    lines = evidence.raw_bytes.decode("utf-8-sig").splitlines()
    matches = [index for index, line in enumerate(lines, 1) if marker in line]
    _require(len(matches) == 1, "PERFORMANCE_CONTEXT_SOURCE_MISMATCH")
    return {**evidence.reference(), "line_number": matches[0]}


def _measurement_context(
    evidence: Mapping[str, VerifiedEvidence], native: dict, control: dict, analysis: dict
) -> dict:
    native_ev = evidence["performance_native_run"]
    control_ev = evidence["performance_control_run"]
    analysis_ev = evidence["performance_control_analysis"]
    host = native["phases"]["preflight"]["host"]
    observation = host["shared_host_observation"]
    native_sources = [
        _source(native_ev, "/phases/preflight/host"),
        _source(native_ev, "/plan/phase_order"),
        _source(native_ev, "/plan/request_plan"),
        _source(native_ev, "/plan/measurement_limit"),
        _source(native_ev, "/model_profile/answer_cache_ttl_seconds"),
    ]
    hot_protection = []
    for phase in ("hot_c1", "hot_c2", "hot_c4"):
        record = native["phases"][phase]
        hot_protection.append(
            {
                "phase": phase,
                "renewal_seconds": record["fence_heartbeat_seconds"],
                "overhead_in_measurement": record["fence_overhead_in_measurement"],
                "source": _source(native_ev, f"/phases/{phase}"),
            }
        )
    native_context = {
        "host": {
            "platform": host["platform"],
            "release": host["release"],
            "logical_processors": host["cpu_count"],
            "python": host["python"],
        },
        "memory_observation": {
            "scope": "native_preflight_snapshot_only",
            "free_memory_kib": observation["free_memory_kib"],
            "total_memory_kib": observation["total_memory_kib"],
        },
        "shared_host_process_count": observation["process_count"],
        "cpu_utilization_measured": False,
        "measured_phase_order": [p for p in native["plan"]["phase_order"] if p in PHASES],
        "answer_cache_ttl_seconds": native["model_profile"]["answer_cache_ttl_seconds"],
        "hot_protection": hot_protection,
        "hot_batches_within_cache_ttl_as_reported": None,
        "prime_vs_cold_sse_speed_comparison_valid": False,
        "sources": native_sources,
    }
    control_sources = [
        _source(control_ev, "/scenario_set"),
        _source(control_ev, "/matrix_executed"),
        _source(control_ev, "/profiles"),
        _source(analysis_ev, "/limitations/4"),
        _source(analysis_ev, "/limitations/5"),
    ]
    # These indexed claims are checked rather than silently attaching unrelated pointers.
    _require(
        "sequentially" in analysis["limitations"][4] and "smoke" in analysis["limitations"][5],
        "PERFORMANCE_CONTEXT_SOURCE_MISMATCH",
    )
    control_context = {
        "scenario_set": control["scenario_set"],
        "full_matrix_executed": control["matrix_executed"],
        "profile_order": [p["profile"] for p in control["profiles"]],
        "profiles_sequential": True,
        "randomized_crossover": None,
        "repeat_stability_established": False,
        "environment_snapshot": None,
        "memory_observation": None,
        "memory_note": "no control-time memory observation in the supplied environment snapshot",
        "sources": control_sources,
    }
    if "performance_control_environment" in evidence:
        env_ev = evidence["performance_control_environment"]
        environment = env_ev.json()
        control_context["environment_snapshot"] = {
            "captured_at": environment["captured_at"],
            "scope": "during formal smoke baseline; outside measured API samples",
            "cpu": [
                {key: cpu[key] for key in ("Name", "NumberOfCores", "NumberOfLogicalProcessors")}
                for cpu in environment["cpu"]
            ],
            "all_process_count": environment["all_process_count"],
            "docmind_process_count": environment["docmind_process_count"],
            "cpu_utilization_measured": False,
        }
        control_sources.append(_source(env_ev, ""))
    if "performance_native_notes" in evidence:
        notes = evidence["performance_native_notes"]
        native_sources.extend(
            [
                _text_source(notes, "300 秒缓存 TTL 内完成"),
                _text_source(notes, "包含 cache store 验证"),
            ]
        )
        native_context["hot_batches_within_cache_ttl_as_reported"] = True
        native_context["prime_vs_cold_sse_confounders"] = {
            "prime": "single sample; synchronous cache.use miss with cache-store verification",
            "cold_sse": "single sample; SSE cache.bypass without answer-cache store",
            "other_confounders": ["host scheduling", "cloud provider variation"],
        }
    design_sources = []
    if "performance_findings" in evidence:
        design_sources.append(_text_source(evidence["performance_findings"], "未做随机重复"))
        control_context["randomized_crossover"] = False
    return {
        "native": native_context,
        "control": control_context,
        "study_scope": "one shared local host; bounded closed-loop smoke diagnostics",
        "production_capacity_or_repeat_stability_claim": False,
        "sources": native_sources + control_sources + design_sources,
    }


def _stats(values: list[float], population: int) -> dict:
    ordered = sorted(values)
    n = len(ordered)
    return {
        "population_denominator": population,
        "n": n,
        "missing": population - n,
        "min": min(ordered) if n else None,
        "max": max(ordered) if n else None,
        "mean": sum(ordered) / n if n else None,
        **{f"p{p}": ordered[math.ceil(p / 100 * n) - 1] if n else None for p in (50, 95, 99)},
        "p95_is_sample_max": bool(n and math.ceil(0.95 * n) == n),
        "sparse_p99": n < 100,
    }


def _metrics(samples: list[dict], summary: dict, sources: list[dict]) -> dict:
    counts = {outcome: sum(s["outcome"] == outcome for s in samples) for outcome in OUTCOMES}
    _same(summary["completed"], len(samples))
    _require(set(summary["outcomes"]) == set(OUTCOMES))
    for outcome, count in counts.items():
        _same(summary["outcomes"][outcome], count)
    window = summary["window_seconds"]
    _require(_number(window) and window > 0)
    throughput = counts["success"] / window
    _same(summary["success_throughput_per_second"], throughput)
    latency = {}
    for population in ("all_completed", "success_only"):
        subset = (
            samples
            if population == "all_completed"
            else [sample for sample in samples if sample["outcome"] == "success"]
        )
        latency[population] = {}
        for timing in TIMINGS:
            values = [s[timing] for s in subset if s[timing] is not None]
            stats = _stats(values, len(subset))
            reported = summary["latency_seconds"][population][timing]
            for key in ("n", "min", "max", "mean", "p50", "p95", "p99"):
                _same(reported[key], stats[key])
            latency[population][timing] = {**stats, "sources": sources}
    return {
        "request_count": len(samples),
        "outcomes": counts,
        "outcome_denominator": len(samples),
        "success_fraction": counts["success"] / len(samples),
        "window_seconds": window,
        "window_provenance": "recorded elapsed wall window; not sum of request latencies",
        "success_throughput_per_second": throughput,
        "completed_throughput_per_second": len(samples) / window,
        "latency_seconds": latency,
        "percentile_method": "nearest_rank",
        "summary_verified": True,
        "sources": sources,
    }


def _window(load: dict, evidence: VerifiedEvidence, pointer: str, *, asgi: bool) -> dict:
    _require(load.get("schema_version") == 1)
    _require(load.get("model") == "bounded_closed_loop")
    _require(load.get("coordinated_omission") is True)
    _require(load.get("arrival_rate_capacity_claim") is False)
    samples = load["samples"]
    n = load["plan"]["request_count"]
    _require(type(n) is int and n > 0 and len(samples) == n)
    _require(all(type(s.get("index")) is int for s in samples))
    _require(sorted(s["index"] for s in samples) == list(range(n)), "PERFORMANCE_SAMPLE_INDEX")
    _require(len(load["sequence"]) == n)
    _require(type(load["plan"]["concurrency"]) is int and 0 < load["plan"]["concurrency"] <= n)
    _require(
        load["plan"]["endpoint"]
        in {"/api/v1/answers", "/api/v1/answers/stream", "/api/v1/retrieval/search"}
    )
    for sample in samples:
        _require(sample["outcome"] in OUTCOMES)
        _require(sample.get("cache_state") in {None, "hit", "miss", "bypass", "wait_hit"})
        if "new_model_requests" in sample:
            _require(
                type(sample["new_model_requests"]) is int and sample["new_model_requests"] >= 0
            )
        for timing in TIMINGS:
            _require(sample[timing] is None or _number(sample[timing]))
        _require(_number(sample["total_seconds"]))
        _require(_number(sample["started_offset_seconds"]))
        _require(
            sample["started_offset_seconds"] + sample["total_seconds"]
            <= load["summary"]["window_seconds"] + 1e-6
        )
        if asgi:
            _require(all(sample[t] is None for t in TIMINGS[:-1]), "PERFORMANCE_UNSUPPORTED_TIMING")
    sources = [_source(evidence, pointer + "/samples"), _source(evidence, pointer + "/summary")]
    result = _metrics(samples, load["summary"], sources)
    result.update(
        {
            "concurrency": load["plan"]["concurrency"],
            "endpoint": load["plan"]["endpoint"],
            "cache_states": sorted({s["cache_state"] for s in samples if s.get("cache_state")}),
            "model": "bounded_closed_loop",
            "coordinated_omission": True,
            "arrival_rate_capacity_claim": False,
            "transport": "asgi_buffered_same_event_loop" if asgi else "native_http",
            "ttft_seconds": None,
            "ttft_note": "draft events are not provider token TTFT; ASGI timings unsupported"
            if asgi
            else "first draft event is not provider token TTFT",
            "new_model_requests": (
                sum(s["new_model_requests"] for s in samples)
                if all("new_model_requests" in s for s in samples)
                else None
            ),
        }
    )
    return result


def _aggregate(windows: list[dict]) -> dict:
    return {
        "window_count": len(windows),
        "request_count": sum(w["request_count"] for w in windows),
        "outcomes": {o: sum(w["outcomes"][o] for w in windows) for o in OUTCOMES},
        "sources": [s for w in windows for s in w["sources"]],
        "pooled_latency": None,
        "limitation": "windows remain separate; percentiles are never averaged",
    }


def _comparisons(run: dict, analysis: dict, windows: list[dict], evidence: Mapping) -> list:
    profiles = run["profiles"]
    _require(len(profiles) == 2, "PERFORMANCE_CONFOUNDED_COMPARISON")
    before, after = profiles
    _require(
        before["profile"] == "production_limits" and after["profile"] == "principal_capacity_only"
    )
    axis = "resource_model_principal_capacity"
    keys = set(before["limits"]) | set(after["limits"])
    changes = {key for key in keys if before["limits"].get(key) != after["limits"].get(key)}
    _require(
        changes == {axis}
        and before["limits"][axis] == 1
        and after["limits"][axis] == 2
        and before["pool"] == after["pool"],
        "PERFORMANCE_CONFOUNDED_COMPARISON",
    )
    _require(
        before["changes_from_production"] == {}
        and after["changes_from_production"] == {axis: {"before": 1, "after": 2}},
        "PERFORMANCE_CONFOUNDED_COMPARISON",
    )
    indexed = {(w["profile"], w["case"], w["concurrency"]): w for w in windows}
    result = []
    _require(len(analysis["cold_comparisons"]) == 3)
    for index, comparison in enumerate(analysis["cold_comparisons"]):
        concurrency = comparison["concurrency"]
        baseline = indexed[("production_limits", "cold_bypass", concurrency)]
        changed = indexed[("principal_capacity_only", "cold_bypass", concurrency)]
        raw_pair = []
        for profile in profiles:
            matches = [
                w
                for w in profile["windows"]
                if w["case"] == "cold_bypass" and w["concurrency"] == concurrency
            ]
            _require(len(matches) == 1, "PERFORMANCE_CONFOUNDED_COMPARISON")
            raw_pair.append(matches[0])
        for field in ("plan", "sequence"):
            _require(
                raw_pair[0]["load"][field] == raw_pair[1]["load"][field],
                "PERFORMANCE_CONFOUNDED_COMPARISON",
            )
        _require(
            all(
                w["fresh_bucket"] is True and w["authorization"]["verified_same_actor"] is True
                for w in raw_pair
            ),
            "PERFORMANCE_CONFOUNDED_COMPARISON",
        )
        for field in ("endpoint", "cache_mode", "request_count", "principal_count"):
            _require(baseline[field] == changed[field], "PERFORMANCE_CONFOUNDED_COMPARISON")
        expected = {"concurrency": concurrency}
        for prefix, window in (("baseline", baseline), ("comparison", changed)):
            expected.update(
                {
                    f"{prefix}_success": window["outcomes"]["success"],
                    f"{prefix}_rejected": window["outcomes"]["rejected"],
                    f"{prefix}_goodput": window["success_throughput_per_second"],
                    f"{prefix}_p95_success": window["latency_seconds"]["success_only"][
                        "total_seconds"
                    ]["p95"],
                }
            )
        expected["observed_goodput_ratio"] = (
            changed["success_throughput_per_second"] / baseline["success_throughput_per_second"]
        )
        for field, value in expected.items():
            _same(comparison[field], value)
        result.append(
            {
                **expected,
                "changed_axis": axis,
                "before": 1,
                "after": 2,
                "sources": baseline["sources"]
                + changed["sources"]
                + [
                    _source(evidence["performance_control_analysis"], f"/cold_comparisons/{index}"),
                    _source(evidence["performance_control_run"], "/profiles/0/limits"),
                    _source(evidence["performance_control_run"], "/profiles/1/limits"),
                ],
                "causal_capacity_claim": False,
            }
        )
    _require({c["concurrency"] for c in result} == {1, 2, 4})
    return result


def _build(evidence: Mapping[str, VerifiedEvidence]) -> dict:
    native_run = evidence["performance_native_run"].json()
    native_summary = evidence["performance_native_summary"].json()
    _require(
        native_run["schema"] == "lesson24-native-benchmark-v1"
        and native_summary["schema"] == "lesson24-native-summary-v1"
    )
    _require(native_run["run_id"] == native_summary["run_id"])
    native = []
    for phase_index, phase in enumerate(PHASES):
        ev = evidence[f"performance_{phase}"]
        loads = ev.json()
        _require(isinstance(loads, list) and loads)
        raw_phase = native_run["phases"][phase]
        _require(loads == raw_phase["results"], "PERFORMANCE_NATIVE_RUN_MISMATCH")
        rows = [_window(load, ev, f"/{i}", asgi=False) for i, load in enumerate(loads)]
        plan = native_run["plan"]["request_plan"][phase_index]
        _require(plan["phase"] == phase)
        if phase == "cold_concurrent":
            _require(len(rows) == 2 and raw_phase["different_principals_experiment"] is True)
            sources = [source for row in rows for source in row["sources"]] + [
                _source(
                    evidence["performance_native_run"], "/phases/cold_concurrent/combined_summary"
                )
            ]
            samples = [s for load in loads for s in load["samples"]]
            row = _metrics(samples, raw_phase["combined_summary"], sources)
            row.update(
                {
                    "concurrency": plan["concurrency"],
                    "endpoint": plan["endpoint"],
                    "cache_states": sorted({s["cache_state"] for s in samples}),
                    "new_model_requests": sum(s["new_model_requests"] for s in samples),
                    "transport": "native_http",
                    "model": "bounded_closed_loop",
                    "coordinated_omission": True,
                    "arrival_rate_capacity_claim": False,
                    "ttft_seconds": None,
                    "constituent_windows": rows,
                }
            )
        else:
            _require(len(rows) == 1)
            row = rows[0]
        row.update(
            {
                "phase": phase,
                "cache_mode": plan["cache_mode"],
                "principal_count": len(plan.get("principals", [plan.get("principal")])),
                "plan_source": _source(
                    evidence["performance_native_run"], f"/plan/request_plan/{phase_index}"
                ),
            }
        )
        _same(row["request_count"], plan["requests"])
        _same(row["concurrency"], plan["concurrency"])
        reported = native_summary["phase_results"][phase_index]
        _require(reported["phase"] == phase)
        for key in (
            "window_seconds",
            "success_throughput_per_second",
            "concurrency",
            "principal_count",
        ):
            _same(reported[key], row[key])
        _same(reported["requests"], row["request_count"])
        for outcome in OUTCOMES:
            _same(
                reported[outcome]
                if outcome in ("success", "rejected")
                else reported["other_outcomes"][outcome],
                row["outcomes"][outcome],
            )
        for timing in TIMINGS:
            percentiles = (50, 95, 99) if timing == "total_seconds" else (50,)
            for percentile in percentiles:
                field = timing.removesuffix("_seconds") + f"_p{percentile}_seconds"
                _same(
                    reported[field],
                    row["latency_seconds"]["all_completed"][timing][f"p{percentile}"],
                )
        row["reported_source"] = _source(
            evidence["performance_native_summary"], f"/phase_results/{phase_index}"
        )
        native.append(row)
    native_total = _aggregate(native)
    for key, value in (
        ("requests", native_total["request_count"]),
        ("success", native_total["outcomes"]["success"]),
        ("rejected", native_total["outcomes"]["rejected"]),
    ):
        _same(native_summary[key], value)

    run = evidence["performance_control_run"].json()
    analysis = evidence["performance_control_analysis"].json()
    _require(
        run["schema_version"] == "benchmark24-controlled-provider-v1"
        and analysis["schema_version"] == "benchmark24-controlled-analysis-v1"
    )
    _require(run["run_id"] == analysis["run_id"])
    control = []
    warmups = []
    for pi, profile in enumerate(run["profiles"]):
        for wi, window in enumerate(profile["windows"]):
            pointer = f"/profiles/{pi}/windows/{wi}"
            row = _window(
                window["load"], evidence["performance_control_run"], pointer + "/load", asgi=True
            )
            case = window["case"]
            _require(case in {"cold_bypass", "hot_hit", "singleflight_cold", "keyword"})
            _same(row["concurrency"], window["concurrency"])
            row.update(
                {
                    "profile": profile["profile"],
                    "case": case,
                    "cache_mode": "use" if case in {"hot_hit", "singleflight_cold"} else "bypass",
                    "principal_count": 1,
                    "workers_closed": window["actual_workers_closed"],
                    "context_source": _source(evidence["performance_control_run"], pointer),
                }
            )
            if "warmup_authorization" in window:
                _require(case == "hot_hit")
                warmups.append(
                    _source(evidence["performance_control_run"], pointer + "/warmup_authorization")
                )
            control.append(row)
    control_summary = _aggregate(control)
    _same(analysis["windows"], control_summary["window_count"])
    _same(analysis["total_measured_requests"], control_summary["request_count"])
    _require(analysis["outcomes_as_recorded_by_runtime_core"] == control_summary["outcomes"])
    control_summary["excluded_warmup_requests"] = len(warmups)
    control_summary["warmup_sources"] = warmups
    control_summary["reported_source"] = _source(evidence["performance_control_analysis"], "")
    comparisons = _comparisons(run, analysis, control, evidence)
    failures = []
    for index, _failure in enumerate(native_run["failures"]):
        failures.append(
            {
                "group": "native",
                "kind": "historical_setup_failure",
                "sources": [_source(evidence["performance_native_run"], f"/failures/{index}")],
                "note": "historical setup failure; final measured outcomes remain 28/28",
            }
        )
    for row in native + control:
        if row["outcomes"]["success"] < row["request_count"]:
            failures.append(
                {
                    "group": "control" if "profile" in row else "native",
                    "profile": row.get("profile"),
                    "case": row.get("case", row.get("phase")),
                    "concurrency": row["concurrency"],
                    "outcomes": row["outcomes"],
                    "sources": row["sources"],
                }
            )
    # Historical control error codes are retained as evidence; never relabel unknown HTTP503.
    allowed_codes = {"http_503", "generation_busy", "request_deadline"}
    codes = Counter(
        s["error_code"] if s["error_code"] in allowed_codes else "other_recorded_error"
        for p in run["profiles"]
        for w in p["windows"]
        for s in w["load"]["samples"]
        if s["error_code"]
    )
    diagnostic = None
    if "performance_diagnostic" in evidence:
        ev = evidence["performance_diagnostic"]
        raw = ev.json()
        _require(raw["schema_version"] == "benchmark24-single-diagnostic-v1")
        diagnostic = {
            "scope": "single_request_diagnostic_not_capacity",
            "window": _window(raw["load"], ev, "/load", asgi=True),
            "sql_calls": raw["diagnostics"]["sql_calls"],
            "sql_seconds": raw["diagnostics"]["sql_seconds"],
            "sources": [_source(ev, "/diagnostics")],
            "limitation": "cumulative operation timings overlap; do not sum stage durations",
        }
    return {
        "schema_version": 1,
        "groups": {"native": native_total, "control": control_summary},
        "native_windows": native,
        "control_windows": control,
        "control_summary": control_summary,
        "control_comparisons": comparisons,
        "failures": failures,
        "control_error_codes": dict(sorted(codes.items())),
        "control_error_code_sources": [source for row in control for source in row["sources"]],
        "diagnostic": diagnostic,
        "measurement_context": _measurement_context(evidence, native_run, run, analysis),
        "limitations": [
            "Bounded closed-loop has coordinated omission; no arrival-rate capacity claim.",
            "Small-window nearest-rank p95 is the maximum when ceil(.95*n)==n; p99 is sparse.",
            "Failures remain in the overall denominator; success_only uses a separate subset.",
            "Native HTTP and ASGI stay separate; window percentiles are never averaged.",
            "ASGI headers/events/draft/final are null; total is in-process latency, not TTFT.",
            "Both singleflight windows timed out; no successful delivery or latency acceptance.",
            "Historical http_503 stays business_error; missing bodies cannot prove retrieval_busy.",
            "Hot native hits have zero new model requests; cold concurrency uses two principals.",
            "Warmups are excluded; single-request diagnostics are not capacity evidence.",
            "One shared local host and smoke closed-loop windows do not establish stable capacity.",
            "Profiles ran sequentially; no randomized crossover or repeated stability validation.",
            "Native hot protection renews every 0.1s; measured latency includes this overhead.",
            "Cache TTL was 300s; n1 prime use+store and cold bypass cannot prove speedup.",
            "Process counts and cumulative CPU seconds do not establish CPU utilization.",
        ],
        "evidence": [
            ev.reference() for key, ev in sorted(evidence.items()) if key.startswith("performance_")
        ],
    }


def build_performance(evidence: Mapping[str, VerifiedEvidence]) -> dict:
    """Recompute metrics from verified raw samples, rejecting inconsistent summaries."""
    try:
        return _build(evidence)
    except EvidenceError:
        raise
    except (KeyError, TypeError, IndexError, ValueError, ZeroDivisionError, AttributeError):
        raise EvidenceError("PERFORMANCE_INVALID") from None
