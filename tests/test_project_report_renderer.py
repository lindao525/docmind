"""Offline presentation checks; fixtures contain aggregates, never real payloads."""

from __future__ import annotations

import copy

import pytest

from scripts.render_project_report import render_report


def source(identifier="fixture", pointer="/summary"):
    return {
        "id": identifier,
        "json_pointer": pointer,
        "repo_relative_path": "data/fixture.json",
        "sha256": "a" * 64,
    }


def number(value):
    return {"value": value, "sources": [source()]}


@pytest.fixture
def facts():
    ratio = {"value": 0.5, "numerator": 1, "denominator": 2, "sources": [source()]}
    total = {"p95": 0.0, "p50": 0.0, "n": 1}
    times = {
        t: {"p95": None, "p50": None, "n": 0}
        for t in ("headers_seconds", "first_event_seconds", "first_draft_seconds", "final_seconds")
    }
    times["total_seconds"] = total
    native = {
        "phase": "cold_sse",
        "concurrency": 1,
        "principal_count": 1,
        "request_count": 2,
        "new_model_requests": 1,
        "outcomes": {"success": 1},
        "latency_seconds": {"all_completed": times, "success_only": times},
        "window_seconds": 2,
        "success_throughput_per_second": 0.5,
        "sources": [source()],
    }
    control = {**native, "profile": "production_limits", "case": "cold_bypass"}
    group = {"request_count": 2, "outcomes": {"success": 1}, "sources": [source()]}
    row = {
        "status": "succeeded",
        "count": 2,
        "amount_micro_cny": 1,
        "reported_tokens_unknown_count": 1,
    }
    return {
        "schema_version": 1,
        "report_as_of": "2026-10-31",
        "app_version": "0.23.0",
        "quality": {
            "baseline_answer": {
                "ratios": {"reviewed_correct_rate": ratio},
                "counts": {"executed": number(2), "blocked": number(1)},
                "failures": [
                    {
                        "case_id": "example-id",
                        "status": "completed",
                        "full_answer_case": True,
                        "sources": [source()],
                    }
                ],
            },
            "retrieval_rows": [
                {
                    "group": group_id,
                    "split": split,
                    "arm": "baseline",
                    "run_id": "run",
                    "k": number(3),
                    "observations": number(2),
                    "sources": [source()],
                    "metrics": {
                        m: {"value": None, "denominator": 0, "sources": [source()]}
                        for m in ("recall", "mrr", "source_span_recall", "fact_evidence_coverage")
                    },
                }
                for group_id, split in (
                    ("retrieval_modes", "dev"),
                    ("rerank", "dev"),
                    ("strategy_dev", "dev"),
                    ("strategy_holdout", "holdout"),
                )
            ],
            "selected_arm": {"arm": "baseline", "sources": [source()]},
            "holdout_status": {
                "executed": True,
                "run_state": "completed",
                "claim_state": "started",
                "sources": [source()],
            },
            "provenance": {"sources": [source("provenance", "/review")]},
        },
        "performance": {
            "groups": {"native": group, "control": group},
            "native_windows": [native],
            "control_windows": [control],
            "control_summary": {},
        },
        "costs": {
            "main": {
                "as_of": "2026-10-31T00:00:00Z",
                "row_count": 2,
                "by_status": [row],
                "groups": [],
                "source": source("ledger", "/summary_groups"),
            },
            "history_subset": {
                "count": 41,
                "unique_count": 41,
                "by_status": [],
                "scope": "lessons21-28 selected new call subset",
                "sources": [source()],
            },
            "accounting_notes": [],
        },
        "engineering": {
            "fault": {
                "scenarios": 2,
                "phases": ["before", "after"],
                "sample_files": 2,
                "source": source(),
            },
            "business": {
                "v1_sla_working_hours": 4,
                "v2_sla_working_hours": 2,
                "measurement_kind": "first_response_sla_working_hours",
                "kind": "bounded_native_demo",
                "source": source(),
            },
            "recovery": {"artifact_count": 2, "checks": ["restore"], "source": source()},
            "ci": {"node_passed": 35, "hosted_validated": False, "source": source()},
        },
        "improvements": [
            {
                "priority": "P1",
                "problem": "blind review absent",
                "next_step": "independent review",
                "acceptance": "frozen sample",
                "evidence_ids": ["fixture"],
            }
        ],
        "evidence": [source()],
    }


def test_deterministic_and_does_not_mutate_facts(facts):
    before = copy.deepcopy(facts)
    rendered = render_report(facts)
    assert render_report(facts) == rendered
    assert facts == before
    assert rendered.endswith("\n") and not rendered.endswith("\n\n")
    assert "2026-10-31" in rendered


def test_missing_latency_and_metric_are_not_zero(facts):
    rendered = render_report(facts)
    assert "未记录／不适用 / 0" in rendered
    assert "未记录／不适用 | 未记录／不适用" in rendered
    assert "0.0000 / 1" in rendered
    assert "null，不是 0" in rendered


def test_integer_micro_money_is_exact_and_history_is_separate(facts):
    facts["costs"]["main"]["by_status"][0]["amount_micro_cny"] = 9_007_199_254_740_993
    facts["costs"]["history_subset"]["by_status"] = [
        {
            "status": "reserved",
            "count": 1,
            "amount_micro_cny": 1,
            "reported_tokens_unknown_count": None,
        }
    ]
    rendered = render_report(facts)
    assert "9007199254.740993" in rendered
    assert "0.000001" in rendered
    assert "41 条记录，去重 41 条" in rendered
    assert "不与主账本金额相加" in rendered
    assert "不是供应商实扣" in rendered


def test_escapes_labels_links_html_newlines_and_excludes_private_payload(facts):
    hostile = "bad|row\n[click](https://invalid) `<script> & ![image]"
    facts["evidence"][0]["id"] = hostile
    facts["evidence"][0]["repo_relative_path"] = hostile
    facts["quality"]["baseline_answer"]["failures"][0]["case_id"] = hostile
    facts["quality"]["raw_query"] = "PRIVATE_QUERY_DO_NOT_COPY"
    facts["costs"]["main"]["rows"] = [{"payload": "PRIVATE_ROWS_DO_NOT_COPY"}]
    rendered = render_report(facts)
    assert hostile not in rendered
    assert "bad&#124;row &#91;click&#93;" in rendered
    assert "&lt;script&gt;" in rendered
    assert "![image]" not in rendered
    assert "PRIVATE_" not in rendered


def test_source_labels_include_id_pointer_and_manifest_hash(facts):
    rendered = render_report(facts)
    assert "fixture · /summary" in rendered
    assert "ledger · /summary&#95;groups" in rendered
    assert "provenance · /review" in rendered
    assert "data/fixture.json" in rendered
    assert "a" * 64 in rendered


def test_experiments_and_transports_keep_separate_headings(facts):
    rendered = render_report(facts)
    assert "第13课 dev" in rendered
    assert "第14课 dev" in rendered
    assert "第15课 dev" in rendered
    assert "第15课 holdout" in rendered
    assert "### native 热缓存、冷 SSE" in rendered
    assert "### ASGI 进程内受控窗口" in rendered
    assert "same-assistant" in rendered and "coordinated omission" in rendered
    assert "失败保留在总体分母" in rendered
    assert "没有独立盲评" in rendered


def test_explicit_date_schema_and_integer_money_required(facts):
    invalid = copy.deepcopy(facts)
    del invalid["report_as_of"]
    with pytest.raises(KeyError):
        render_report(invalid)
    invalid["report_as_of"] = "20261031"
    with pytest.raises(ValueError):
        render_report(invalid)
    invalid = copy.deepcopy(facts)
    invalid["schema_version"] = 2
    with pytest.raises(ValueError):
        render_report(invalid)
    facts["costs"]["main"]["by_status"][0]["amount_micro_cny"] = 0.1
    with pytest.raises(ValueError, match="integer micro-CNY"):
        render_report(facts)
