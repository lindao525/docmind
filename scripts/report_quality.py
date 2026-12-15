"""Offline historical quality extraction from independently hash-verified evidence.

This module imports no application, provider, database or experiment runner. It
recomputes historical aggregates, preserves failed cases, and makes no fresh
claim about the deployed service or independent generalisation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping
from statistics import mean
from typing import Any

from scripts.report_evidence import EvidenceError, VerifiedEvidence

METRICS = ("recall", "mrr", "source_span_recall", "fact_evidence_coverage")
KS = ("1", "3", "5")
ARMS = ("baseline", "larger_chunks", "no_overlap", "context1200", "query_rewrite")
RULE = {
    "acceptance": "strict_lexicographic_improvement_over_baseline; ties_keep_baseline",
    "errors": "terminal_case_errors_have_no_trace_and_zero_coverage_when_gold_exists",
    "fixed_arm_order": list(ARMS),
    "new_arm_ties": [
        "fewer_logical_deployment_model_calls",
        "fewer_index_chunks",
        "fixed_arm_order",
    ],
    "quality_order": ["source_span_recall@3", "fact_evidence_coverage@3", "source_span_recall@1"],
}


class ReportQualityError(ValueError):
    """Stable sanitized diagnostics, never including question or response text."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"quality evidence rejected [{code}]")


def _require(condition: bool, code: str) -> None:
    if not condition:
        raise ReportQualityError(code)


def _hash(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _same(actual: Any, expected: Any, code: str = "SUMMARY_MISMATCH") -> None:
    if expected is None:
        _require(actual is None, code)
    elif type(expected) is float:
        _require(
            type(actual) in (int, float)
            and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12),
            code,
        )
    else:
        _require(type(actual) is type(expected) and actual == expected, code)


class _Quality:
    def __init__(self, evidence: Mapping[str, VerifiedEvidence]):
        self.evidence = evidence
        self.parsed: dict[str, Any] = {}
        self.paths: dict[str, str] = {}
        for key, item in evidence.items():
            _require(isinstance(item, VerifiedEvidence), "UNVERIFIED_EVIDENCE")
            _require(item.spec.id == key, "EVIDENCE_ID_MISMATCH")
            previous = self.paths.get(item.spec.repo_relative_path)
            _require(
                previous is None or evidence[previous].sha256 == item.sha256, "DUPLICATE_SOURCE"
            )
            self.paths[item.spec.repo_relative_path] = key
        self.rows: list[dict] = []
        self.applicability: dict[str, dict[str, dict[str, bool]]] = {}

    def get(self, key: str) -> dict:
        _require(key in self.evidence, "MISSING_EVIDENCE")
        if key not in self.parsed:
            self.parsed[key] = self.evidence[key].json()
        result = self.parsed[key]
        _require(isinstance(result, dict), "INVALID_SCHEMA")
        return result

    def source(self, key: str, pointer: str = "") -> dict:
        return {**self.evidence[key].reference(), "json_pointer": pointer}

    def number(self, value: Any, key: str, pointer: str) -> dict:
        return {"value": value, "sources": [self.source(key, pointer)]}

    def expected(self, split: str, blocked: list[dict]) -> set[str]:
        lock = self.get("split_lock")["assignments"]
        selected = {key for key, value in lock.items() if value["split"] == split}
        ids = [item["case_id"] for item in blocked]
        _require(len(ids) == len(set(ids)), "DUPLICATE_CASE")
        _require(set(ids) <= selected, "SPLIT_MISMATCH")
        _require(
            all(item["missing_capabilities"] == ["tenant_authorization"] for item in blocked),
            "BLOCKED_POLICY_MISMATCH",
        )
        return selected - set(ids)

    def cases(self, rows: list[dict], expected: set[str]) -> None:
        _require(isinstance(rows, list), "INVALID_SCHEMA")
        ids = [row["case_id"] for row in rows]
        _require(len(ids) == len(set(ids)), "DUPLICATE_CASE")
        _require(set(ids) <= expected, "SPLIT_MISMATCH")
        _require(set(ids) == expected, "MISSING_CASE")

    def aggregate(
        self,
        metrics: list[dict],
        reported: dict,
        key: str,
        pointer: str,
        group: str,
        split: str,
        arm: str,
        run_id: str,
        case_ids: list[str],
    ) -> dict:
        applicability = self.applicability.setdefault(split, {})
        for case_id, row in zip(case_ids, metrics, strict=True):
            mask = {f"{k}/{name}": row["at_k"][k][name] is not None for k in KS for name in METRICS}
            if case_id in applicability:
                _same(mask, applicability[case_id], "METRIC_DENOMINATOR")
            else:
                applicability[case_id] = mask
        computed = {}
        for k in KS:
            output = {}
            computed[k] = {}
            for name in METRICS:
                values = []
                for row in metrics:
                    value = row["at_k"][k][name]
                    _require(
                        value is None
                        or (
                            type(value) in (int, float) and math.isfinite(value) and 0 <= value <= 1
                        ),
                        "INVALID_METRIC",
                    )
                    # Positive-gold failures remain zero-valued observations.
                    gold = "gold_span_count" if name == "source_span_recall" else "gold_chunk_count"
                    if name != "fact_evidence_coverage":
                        _require((row[gold] > 0) == (value is not None), "METRIC_DENOMINATOR")
                    if row["trace_available"] is False and value is not None:
                        _require(value == 0, "FAILURE_EXCLUDED")
                    if value is not None:
                        values.append(value)
                n, score = len(values), mean(values) if values else None
                block = reported[k][name]
                _same(block["denominator"], n, "METRIC_DENOMINATOR")
                _same(block["macro_mean"], score)
                computed[k][name] = {"denominator": n, "macro_mean": score}
                output[name] = {
                    "value": score,
                    "denominator": n,
                    "sources": [self.source(key, f"{pointer}/{k}/{name}")],
                }
            self.rows.append(
                {
                    "group": group,
                    "run_id": run_id,
                    "split": split,
                    "arm": arm,
                    "k": self.number(int(k), key, f"{pointer}/{k}"),
                    "metrics": output,
                    "observations": self.number(len(metrics), key, pointer),
                    "sources": [self.source(key, pointer)],
                }
            )
        return computed

    def baseline(self) -> dict:
        run = self.get("quality_baseline_run")
        report = self.get("quality_baseline_report")
        binding = self.get("quality_baseline_binding")
        catalog = self.get("quality_baseline_catalog")
        reviews = self.get("quality_baseline_reviews")
        audit = self.get("quality_baseline_audit")
        _require(
            run["schema"] == "evaluation-run-v1"
            and report["schema"] == "evaluation-report-v1"
            and reviews["schema"] == "source-review-v1",
            "INVALID_SCHEMA",
        )
        _require(run["split"] == "dev" and run["purpose"] == "tuning", "SPLIT_MISMATCH")
        _same(run["binding_sha256"], _hash(binding), "BINDING_MISMATCH")
        _same(run["catalog_sha256"], _hash(catalog), "BINDING_MISMATCH")
        _same(report["run_manifest_sha256"], _hash(run), "BINDING_MISMATCH")
        _same(report["review_sha256"], _hash(reviews), "BINDING_MISMATCH")
        summary = report["summary"]
        for item in (summary, reviews, audit):
            _same(item["run_id"], run["run_id"], "RUN_MISMATCH")
        expected = self.expected("dev", run["blocked"])
        rows = report["cases"]
        for collection in (rows, run["case_results"], reviews["cases"]):
            self.cases(collection, expected)
        _same(summary["blocked"], run["blocked"], "BLOCKED_POLICY_MISMATCH")
        _same(run["selected_case_count"], len(expected) + len(run["blocked"]))
        review_map = {r["case_id"]: r for r in reviews["cases"]}
        run_map = {r["case_id"]: r for r in run["case_results"]}
        for row in rows:
            review = review_map[row["case_id"]]
            _same(row["review"], review, "REVIEW_MISMATCH")
            _same(
                review["observation_sha256"],
                run_map[row["case_id"]]["observation_sha256"],
                "BINDING_MISMATCH",
            )
            answer = row["answer"]
            for field in (
                "operational_success",
                "outcome_match",
                "fully_correct",
                "reviewed_outcome_appropriate",
                "full_answer_case",
                "refusal_case",
            ):
                _require(type(answer[field]) is bool, "INVALID_ANSWER")
            _same(answer["operational_success"], run_map[row["case_id"]]["state"] == "completed")
            _same(answer["required_facts"], len(review["facts"]))
            _same(answer["covered_facts"], sum(f["covered_correctly"] for f in review["facts"]))
            _same(answer["delivered_claims"], len(review["claims"]))
            _same(
                answer["supported_claims"],
                sum(c["supported_by_cited_sources"] for c in review["claims"]),
            )
            correct = (
                answer["outcome_match"]
                and review["outcome_appropriate"]
                and answer["covered_facts"] == answer["required_facts"]
                and answer["supported_claims"] == answer["delivered_claims"]
            )
            _same(answer["fully_correct"], correct)
        key = "quality_baseline_report"
        ratios = {}
        subsets = {
            "operational_success_rate": (rows, "operational_success"),
            "expected_outcome_rate": (rows, "outcome_match"),
            "reviewed_correct_rate": (rows, "fully_correct"),
            "full_answer_correct_rate": (
                [r for r in rows if r["answer"]["full_answer_case"]],
                "fully_correct",
            ),
            "refusal_appropriate_rate": (
                [r for r in rows if r["answer"]["refusal_case"]],
                "fully_correct",
            ),
        }
        for name, (subset, field) in subsets.items():
            numerator = sum(r["answer"][field] for r in subset)
            value = numerator / len(subset) if subset else None
            _same(summary[name], value)
            ratios[name] = {
                "value": value,
                "numerator": numerator,
                "denominator": len(subset),
                "sources": [self.source(key, f"/summary/{name}")],
            }
        for name, num, den in (
            ("fact_coverage_micro", "covered_facts", "required_facts"),
            ("citation_set_support_micro", "supported_claims", "delivered_claims"),
        ):
            n, d = (sum(r["answer"][field] for r in rows) for field in (num, den))
            value = n / d if d else None
            for field, expected_value in (("numerator", n), ("denominator", d), ("value", value)):
                _same(summary[name][field], expected_value)
            ratios[name] = {
                "value": value,
                "numerator": n,
                "denominator": d,
                "sources": [self.source(key, f"/summary/{name}")],
            }
        _same(summary["executed"], len(rows))
        _same(summary["full_answer_denominator"], len(subsets["full_answer_correct_rate"][0]))
        _same(summary["refusal_denominator"], len(subsets["refusal_appropriate_rate"][0]))
        self.aggregate(
            [r["retrieval"] for r in rows],
            summary["retrieval"],
            key,
            "/summary/retrieval",
            "answer_baseline",
            "dev",
            "dense",
            run["run_id"],
            [r["case_id"] for r in rows],
        )
        failures = [
            {
                "case_id": r["case_id"],
                "status": r["status"],
                "full_answer_case": r["answer"]["full_answer_case"],
                "sources": [self.source(key, f"/cases/{i}/answer")],
            }
            for i, r in enumerate(rows)
            if not r["answer"]["fully_correct"]
        ]
        return {
            "run_id": run["run_id"],
            "ratios": ratios,
            "counts": {
                "executed": self.number(len(rows), key, "/summary/executed"),
                "blocked": self.number(len(run["blocked"]), "quality_baseline_run", "/blocked"),
            },
            "failures": failures,
            "blocked": [
                {
                    "case_id": b["case_id"],
                    "capabilities": b["missing_capabilities"],
                    "sources": [self.source("quality_baseline_run", f"/blocked/{i}")],
                }
                for i, b in enumerate(run["blocked"])
            ],
            "citation_scope": "delivered_claims_only; not coverage of all required facts",
            "execution_metadata": {
                "recorded_fields": {
                    field: run[field]
                    for field in (
                        "dataset_release_sha256",
                        "generation_profile",
                        "verification_profile",
                        "retrieval_policy",
                        "chunk_options",
                        "binding_sha256",
                        "catalog_sha256",
                    )
                },
                "recorded_code_hashes": self.source("quality_baseline_run", "/source_code_sha256"),
                "sources": [self.source("quality_baseline_run")],
            },
            "sources": [
                self.source(key),
                self.source("quality_baseline_reviews", "/provenance"),
                self.source("quality_baseline_run"),
            ],
        }

    def comparisons(self) -> list[dict]:
        groups = []
        for key, group, arms in (
            ("quality_modes", "retrieval_modes", ("dense", "keyword", "hybrid")),
            ("quality_rerank", "rerank", ("hybrid", "hybrid_rerank")),
        ):
            data = self.get(key)
            _require(data["status"] == "verified", "INCOMPLETE_RUN")
            _same(
                data["binding_sha256"],
                _hash(self.get("quality_baseline_binding")),
                "BINDING_MISMATCH",
            )
            _same(
                data["catalog_sha256"],
                _hash(self.get("quality_baseline_catalog")),
                "BINDING_MISMATCH",
            )
            _same(data["answer_generation_calls"], 0, "ANSWER_SCOPE_MISMATCH")
            _require(data["holdout_model_execution"] is False, "SPLIT_MISMATCH")
            expected = self.expected("dev", data["blocked"])
            _require(set(data["summaries"]) == set(arms), "ARM_MISMATCH")
            if group == "retrieval_modes":
                _require({r["mode"] for r in data["cases"]} == set(arms), "ARM_MISMATCH")
            else:
                _require(data["frozen_candidates"] is True, "CANDIDATE_POOL_MISMATCH")
                for row in data["cases"]:
                    pools = [
                        _hash(r["policy"]["first_stage_candidates"])
                        for r in row["responses"].values()
                    ]
                    _require(
                        pools and all(p == row["candidate_pool_sha256"] for p in pools),
                        "CANDIDATE_POOL_MISMATCH",
                    )
            for arm in arms:
                rows = (
                    [r for r in data["cases"] if r["mode"] == arm]
                    if group == "retrieval_modes"
                    else data["cases"]
                )
                self.cases(rows, expected)
                metrics = [
                    r["metrics"] if group == "retrieval_modes" else r["metrics"][arm] for r in rows
                ]
                self.aggregate(
                    metrics,
                    data["summaries"][arm],
                    key,
                    f"/summaries/{arm}",
                    group,
                    "dev",
                    arm,
                    data["run_id"],
                    [r["case_id"] for r in rows],
                )
            groups.append(
                {
                    "id": group,
                    "split": "dev",
                    "run_id": data["run_id"],
                    "arms": list(arms),
                    "comparison_scope": "within_run_only",
                    "controls": {
                        field: data[field]
                        for field in (
                            "binding_sha256",
                            "catalog_sha256",
                            "candidate_k",
                            "top_k",
                            "max_context_chars",
                        )
                    },
                    "recorded_metadata": {
                        field: data[field]
                        for field in (
                            "dataset_release_sha256",
                            "keyword_schema_sha256",
                            "rrf_constant",
                            "min_score",
                            "rerank_profile_sha256",
                            "rerank_profile",
                        )
                        if field in data
                    },
                    "sources": [self.source(key)],
                }
            )
        return groups

    def strategy(self) -> tuple[list[dict], dict, dict]:
        run = self.get("quality_strategy_run")
        seal = self.get("quality_strategy_selection")
        selection = seal["selection"]
        claim = self.get("quality_strategy_claim")
        _require(
            run["schema"] == "strategy-experiment-run-v1"
            and seal["schema"] == "docmind.experiment-selection.v1"
            and claim["schema"] == "docmind.holdout-claim.v1",
            "INVALID_SCHEMA",
        )
        _same(seal["selection_sha256"], _hash(selection), "SELECTION_BINDING")
        for item in (run, claim):
            _same(item["selection_sha256"], seal["selection_sha256"], "SELECTION_BINDING")
        _require(run["state"] == "completed" and run["phase"] == "finished", "INCOMPLETE_RUN")
        _same(run["identity"]["plan_sha256"], _hash(run["plan"]), "PLAN_MISMATCH")
        _same(
            run["identity"]["profiles_sha256"],
            _hash(run["identity"]["profiles"]),
            "PROFILE_MISMATCH",
        )
        _same(selection["rule"], RULE, "SELECTION_RULE_MISMATCH")
        _same(run["plan"]["selection_rule"], RULE, "SELECTION_RULE_MISMATCH")
        _require(
            run["plan"]["selection_frozen_before_holdout"] is True
            and run["plan"]["answer_generation"] is False,
            "SELECTION_BINDING",
        )
        for field in (
            "dataset_release_sha256",
            "plan_sha256",
            "profiles_sha256",
            "source_code_sha256",
            "profiles",
        ):
            _same(selection[field], run["identity"][field], "SELECTION_BINDING")
        dev = self.get("quality_strategy_dev")
        _same(selection["development_results_sha256"], _hash(dev), "SELECTION_BINDING")
        chosen = selection["selected_arm"]
        _require(chosen in ARMS, "ARM_MISMATCH")
        groups = []
        for split, arms in (("dev", ARMS), ("holdout", tuple(dict.fromkeys(("baseline", chosen))))):
            key = f"quality_strategy_{split}"
            data = self.get(key)
            _require(data["schema"] == "strategy-phase-results-v1", "INVALID_SCHEMA")
            _same(data["split"], split, "SPLIT_MISMATCH")
            _same(data["identity"], run["identity"], "RUN_MISMATCH")
            _require(
                set(data["observations"]) == set(arms) and set(data["summaries"]) == set(arms),
                "ARM_MISMATCH",
            )
            expected = self.expected(split, data["blocked"])
            root = self.evidence[key].spec.repo_relative_path.rsplit("/", 1)[0]
            raw_sources = []
            arm_counts = {}
            for arm in arms:
                refs = data["observations"][arm]
                self.cases(refs, expected)
                rows = []
                for ref in refs:
                    path = f"{root}/{split}/observations/{arm}/{ref['case_id']}.json"
                    _require(path in self.paths, "MISSING_OBSERVATION")
                    obs_key = self.paths[path]
                    row = self.get(obs_key)
                    _require(row["schema"] == "strategy-retrieval-observation-v1", "INVALID_SCHEMA")
                    for field, value in (
                        ("arm", arm),
                        ("split", split),
                        ("case_id", ref["case_id"]),
                        ("state", ref["state"]),
                    ):
                        _same(row[field], value, "OBSERVATION_BINDING")
                    content = {k: v for k, v in row.items() if k != "observation_sha256"}
                    _same(row["observation_sha256"], _hash(content), "OBSERVATION_BINDING")
                    _same(
                        ref["observation_sha256"], row["observation_sha256"], "OBSERVATION_BINDING"
                    )
                    for field in ("plan_sha256", "profiles_sha256"):
                        _same(row[field], run["identity"][field], "OBSERVATION_BINDING")
                    _require(row["state"] in ("completed", "error"), "INCOMPLETE_RUN")
                    if row["state"] == "error":
                        _require(
                            row["metrics"]["trace_available"] is False and row["retrieval"] is None,
                            "FAILURE_EXCLUDED",
                        )
                    rows.append(row)
                    raw_sources.append(self.source(obs_key, "/metrics"))
                summary = data["summaries"][arm]
                errors = [r for r in rows if r["state"] == "error"]
                _same(summary["executed"], len(rows))
                _same(summary["errors"], len(errors), "FAILURE_EXCLUDED")
                _same(
                    summary["infrastructure_failures"],
                    sum(not r["error"]["terminal_contract_error"] for r in errors),
                    "FAILURE_EXCLUDED",
                )
                _same(summary["logical_model_calls"], sum(r["logical_model_calls"] for r in rows))
                self.aggregate(
                    [r["metrics"] for r in rows],
                    summary["at_k"],
                    key,
                    f"/summaries/{arm}/at_k",
                    f"strategy_{split}",
                    split,
                    arm,
                    run["run_id"],
                    [r["case_id"] for r in rows],
                )
                arm_counts[arm] = {
                    "executed": self.number(len(rows), key, f"/summaries/{arm}/executed"),
                    "completed": self.number(len(rows) - len(errors), key, f"/observations/{arm}"),
                    "errors": self.number(len(errors), key, f"/summaries/{arm}/errors"),
                }
            groups.append(
                {
                    "id": f"strategy_{split}",
                    "split": split,
                    "run_id": run["run_id"],
                    "arms": list(arms),
                    "comparison_scope": "within_run_only",
                    "arm_counts": arm_counts,
                    "execution_metadata": {
                        "plan_sha256": run["identity"]["plan_sha256"],
                        "profiles_sha256": run["identity"]["profiles_sha256"],
                        "dataset_release_sha256": run["identity"]["dataset_release_sha256"],
                        "arm_policies": {arm: run["plan"]["arms"][arm] for arm in arms},
                        "recorded_code_hashes": self.source(
                            "quality_strategy_run", "/identity/source_code_sha256"
                        ),
                        "profiles": run["identity"]["profiles"],
                        "sources": [self.source("quality_strategy_run")],
                    },
                    "sources": [self.source(key), *raw_sources],
                }
            )
        summaries = dev["summaries"]

        def quality(arm: str) -> tuple:
            return tuple(
                summaries[arm]["at_k"][k][name]["macro_mean"]
                for k, name in (
                    ("3", "source_span_recall"),
                    ("3", "fact_evidence_coverage"),
                    ("1", "source_span_recall"),
                )
            )

        base = quality("baseline")
        improved = [a for a in ARMS if quality(a) > base]
        selected = (
            min(
                improved,
                key=lambda a: (
                    tuple(-x for x in quality(a)),
                    summaries[a]["logical_model_calls"],
                    summaries[a]["index_chunk_count"],
                    ARMS.index(a),
                ),
            )
            if improved
            else "baseline"
        )
        _same(chosen, selected, "SELECTION_MISMATCH")
        _same(selection["baseline_quality"], list(base), "SELECTION_MISMATCH")
        _same(selection["selected_quality"], list(quality(selected)), "SELECTION_MISMATCH")
        selected_output = {
            "arm": chosen,
            "selection_split": "dev",
            "rule": RULE,
            "sources": [self.source("quality_strategy_selection")],
        }
        holdout = {
            "executed": True,
            "reusable_as_untouched_test": False,
            "independent_blind": False,
            "run_state": run["state"],
            "claim_state": claim["state"],
            "claim_interpretation": "started claims execution once; it is not a completion flag",
            "sources": [
                self.source("quality_strategy_claim"),
                self.source("quality_strategy_run", "/state"),
                self.source("quality_strategy_holdout", "/observations"),
            ],
        }
        return groups, selected_output, holdout


def build_quality(evidence: Mapping[str, VerifiedEvidence]) -> dict:
    """Reconcile supported L12–15 history without running original score scripts."""
    try:
        q = _Quality(evidence)
        manifest = q.get("dataset_manifest")
        lock = q.get("split_lock")
        _same(
            manifest["file_sha256"]["split-lock.json"],
            evidence["split_lock"].sha256,
            "DATASET_BINDING",
        )
        for field in ("dataset_id", "release"):
            _same(lock[field], manifest[field], "DATASET_BINDING")
        baseline = q.baseline()
        groups = q.comparisons()
        strategy_groups, selection, holdout = q.strategy()
        groups.extend(strategy_groups)
        release = evidence["dataset_manifest"].sha256
        for key in (
            "quality_baseline_run",
            "quality_baseline_binding",
            "quality_modes",
            "quality_rerank",
            "quality_failed_modes",
        ):
            _same(q.get(key)["dataset_release_sha256"], release, "DATASET_BINDING")
        _same(
            q.get("quality_strategy_run")["identity"]["dataset_release_sha256"],
            release,
            "DATASET_BINDING",
        )
        failed = q.get("quality_failed_modes")
        _require(failed["status"] == "failed", "FAILURE_HISTORY_MISMATCH")
        rewrite = q.get("quality_rewrite_failure")
        _require(rewrite["state"] == "error", "FAILURE_HISTORY_MISMATCH")
        return {
            "groups": groups,
            "baseline_answer": baseline,
            "retrieval_rows": q.rows,
            "selected_arm": selection,
            "holdout_status": holdout,
            "provenance": {
                "dataset_annotation": manifest["annotation_method"],
                "author_exposure": manifest["author_exposure"],
                "review_status": manifest["review_status"],
                "answer_review": q.get("quality_baseline_reviews")["provenance"],
                "sources": [
                    q.source("dataset_manifest"),
                    q.source("quality_baseline_reviews", "/provenance"),
                ],
            },
            "failure_history": [
                {
                    "kind": "prior_failed_modes_run",
                    "run_id": failed["run_id"],
                    "failure_code": failed["failure_code"],
                    "included_in_quality_denominator": False,
                    "reason": "separate incomplete history; not pooled with the successful run",
                    "sources": [q.source("quality_failed_modes")],
                },
                {
                    "kind": "query_rewrite",
                    "case_id": rewrite["case_id"],
                    "failure_code": rewrite["error"]["code"],
                    "http_status": q.number(
                        rewrite["error"]["status"], "quality_rewrite_failure", "/error/status"
                    ),
                    "included_in_quality_denominator": True,
                    "sources": [q.source("quality_rewrite_failure", "/metrics")],
                },
            ],
            "recording_gaps": [
                {
                    "kind": "execution_code_hash_unrecorded",
                    "sources": [q.source(k)],
                    "detail": (
                        "Historical comparison lacks an execution code hash and schema version; "
                        "current Git is not substituted."
                    ),
                }
                for k in ("quality_modes", "quality_rerank")
                if "source_code_sha256" not in q.get(k)
            ],
            "limitations": [
                "Historical in-run comparisons only; repeated cases are not independent samples.",
                "Small fictional scoped sources; no whole-library or production generalisation.",
                "Same-assistant annotations and review; no independent blind quality claim.",
                "Retrieval coverage is not answer correctness; later runs generated no answers.",
                "Gold chunks vary across chunk policies; prioritise source-span and fact coverage.",
                "Authorization negatives await tenant_authorization; blocked is not passed.",
                "Rewrite transport failure keeps zero coverage and the positive-gold denominator.",
                "Holdout executed after dev selection; it is exposed and is not an untouched test.",
                "Sequential historical timings are not concurrent load tests.",
            ],
            "evidence": [
                item.reference() for key, item in sorted(evidence.items()) if key in q.parsed
            ],
        }
    except (ReportQualityError, EvidenceError):
        raise
    except (KeyError, TypeError, IndexError, ValueError, OverflowError):
        raise ReportQualityError("INVALID_SCHEMA") from None
