"""Narrow offline extraction tests; never import or rerun the original experiment."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.report_evidence import EvidenceSpec, VerifiedEvidence
from scripts.report_quality import KS, METRICS, ReportQualityError, _Quality, build_quality

ROOT = Path(__file__).resolve().parents[1]
RUN = "data/evaluation/runs/6e0f359f-4305-4394-8326-458f7e83d57a"
STRATEGY = "data/evaluation/strategy-experiments/74cfbd38-f00b-4cfe-b1c1-4ef95ad1cd99"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def verified(key, path, raw):
    sha = hashlib.sha256(raw).hexdigest()
    spec = EvidenceSpec(key, path, sha, "quality")
    return VerifiedEvidence(spec, raw, sha, len(raw))


@pytest.fixture
def evidence():
    paths = {
        f"quality_baseline_{name}": f"{RUN}/{name}.json"
        for name in ("run", "report", "binding", "catalog", "reviews", "audit")
    }
    paths.update(
        {
            "quality_modes": "data/evaluation/retrieval-comparisons/"
            "f97c32ba-2582-4959-bc1d-467d44671bad.json",
            "quality_failed_modes": "data/evaluation/retrieval-comparisons/"
            "e7c6ac72-c3fc-4610-9e42-b63817bb9a94.json",
            "quality_rerank": "data/evaluation/rerank-comparisons/"
            "0ae9b68b-70c2-4ed3-8e78-409947237939.json",
            "quality_rewrite_failure": (
                f"{STRATEGY}/dev/observations/query_rewrite/dev-support-01.json"
            ),
            "dataset_manifest": "datasets/enterprise-eval-v1.0.0/manifest.json",
            "split_lock": "datasets/enterprise-eval-v1.0.0/split-lock.json",
        }
    )
    paths.update(
        {
            f"quality_strategy_{key}": f"{STRATEGY}/{filename}.json"
            for key, filename in (
                ("run", "run"),
                ("dev", "dev-results"),
                ("holdout", "holdout-results"),
                ("selection", "selection"),
                ("claim", "holdout-claim"),
            )
        }
    )
    for split in ("dev", "holdout"):
        for path in sorted((ROOT / STRATEGY / split / "observations").glob("*/*.json")):
            key = f"quality_obs_{split}_{path.parent.name}_{path.stem}"
            paths[key] = path.relative_to(ROOT).as_posix()
    return {key: verified(key, path, (ROOT / path).read_bytes()) for key, path in paths.items()}


def replace(evidence, key, value):
    old = evidence[key]
    evidence[key] = verified(key, old.spec.repo_relative_path, canonical(value))


def rejected(evidence, code):
    with pytest.raises(ReportQualityError) as caught:
        build_quality(evidence)
    assert caught.value.code == code


def test_real_history_recomputed_with_citations_and_quality_boundaries(evidence):
    result = build_quality(evidence)
    assert [g["id"] for g in result["groups"]] == [
        "retrieval_modes",
        "rerank",
        "strategy_dev",
        "strategy_holdout",
    ]
    answer = result["baseline_answer"]
    assert answer["ratios"]["operational_success_rate"]["value"] == 1
    assert answer["ratios"]["reviewed_correct_rate"]["numerator"] == 25
    assert answer["ratios"]["full_answer_correct_rate"]["denominator"] == 20
    assert len(answer["failures"]) == 5
    assert len(answer["blocked"]) == 2
    assert result["selected_arm"]["arm"] == "larger_chunks"
    assert result["holdout_status"]["executed"] is True
    assert result["holdout_status"]["claim_state"] == "started"
    assert result["holdout_status"]["independent_blind"] is False
    rewrite = next(
        r for r in result["retrieval_rows"] if r["arm"] == "query_rewrite" and r["k"]["value"] == 3
    )
    assert rewrite["metrics"]["recall"]["denominator"] == 24
    assert rewrite["metrics"]["recall"]["value"] < 1
    for row in result["retrieval_rows"]:
        for metric in row["metrics"].values():
            assert set(metric["sources"][0]) == {
                "id",
                "repo_relative_path",
                "sha256",
                "role",
                "size_bytes",
                "json_pointer",
            }
    output = json.dumps(result, ensure_ascii=False)
    assert '"question"' not in output and '"response"' not in output
    assert '"notes"' not in output and '"claims"' not in output


def test_biased_denominator_is_rejected(evidence):
    data = evidence["quality_modes"].json()
    data["summaries"]["dense"]["1"]["recall"]["denominator"] -= 1
    replace(evidence, "quality_modes", data)
    rejected(evidence, "METRIC_DENOMINATOR")


def test_duplicate_case_is_rejected(evidence):
    data = evidence["quality_modes"].json()
    data["cases"].append(data["cases"][0])
    replace(evidence, "quality_modes", data)
    rejected(evidence, "DUPLICATE_CASE")


def test_missing_paired_case_is_rejected(evidence):
    data = evidence["quality_rerank"].json()
    data["cases"].pop()
    replace(evidence, "quality_rerank", data)
    rejected(evidence, "MISSING_CASE")


def test_holdout_wrong_split_is_rejected(evidence):
    data = evidence["quality_strategy_holdout"].json()
    data["split"] = "dev"
    replace(evidence, "quality_strategy_holdout", data)
    rejected(evidence, "SPLIT_MISMATCH")


def test_incomparable_binding_is_rejected(evidence):
    data = evidence["quality_modes"].json()
    data["binding_sha256"] = "0" * 64
    replace(evidence, "quality_modes", data)
    rejected(evidence, "BINDING_MISMATCH")


def test_reported_macro_is_not_trusted(evidence):
    data = evidence["quality_modes"].json()
    data["summaries"]["dense"]["1"]["recall"]["macro_mean"] = 1
    replace(evidence, "quality_modes", data)
    rejected(evidence, "SUMMARY_MISMATCH")


def test_strategy_raw_observation_is_required(evidence):
    del evidence["quality_obs_dev_baseline_dev-travel-01"]
    rejected(evidence, "MISSING_OBSERVATION")


def test_failed_observation_cannot_be_silently_replaced(evidence):
    key = "quality_obs_dev_query_rewrite_dev-support-01"
    data = evidence[key].json()
    data["metrics"]["at_k"]["3"]["fact_evidence_coverage"] = None
    data["observation_sha256"] = digest(
        {k: v for k, v in data.items() if k != "observation_sha256"}
    )
    replace(evidence, key, data)
    # Rebind all seals: rejection must detect biased failure exclusion, rather
    # than merely detect a stale digest after editing the raw observation.
    evidence["quality_rewrite_failure"] = verified(
        "quality_rewrite_failure", evidence[key].spec.repo_relative_path, canonical(data)
    )
    dev = evidence["quality_strategy_dev"].json()
    for ref in dev["observations"]["query_rewrite"]:
        if ref["case_id"] == data["case_id"]:
            ref["observation_sha256"] = data["observation_sha256"]
    block = dev["summaries"]["query_rewrite"]["at_k"]["3"]["fact_evidence_coverage"]
    block["denominator"] -= 1
    block["macro_mean"] = 1.0
    replace(evidence, "quality_strategy_dev", dev)
    seal = evidence["quality_strategy_selection"].json()
    seal["selection"]["development_results_sha256"] = digest(dev)
    seal["selection_sha256"] = digest(seal["selection"])
    replace(evidence, "quality_strategy_selection", seal)
    for linked_key in ("quality_strategy_run", "quality_strategy_claim"):
        linked = evidence[linked_key].json()
        linked["selection_sha256"] = seal["selection_sha256"]
        replace(evidence, linked_key, linked)
    rejected(evidence, "METRIC_DENOMINATOR")


def test_selection_is_bound_to_development_results(evidence):
    data = evidence["quality_strategy_selection"].json()
    data["selection"]["development_results_sha256"] = digest(
        evidence["quality_strategy_holdout"].json()
    )
    data["selection_sha256"] = digest(data["selection"])
    replace(evidence, "quality_strategy_selection", data)
    for key in ("quality_strategy_run", "quality_strategy_claim"):
        linked = evidence[key].json()
        linked["selection_sha256"] = data["selection_sha256"]
        replace(evidence, key, linked)
    rejected(evidence, "SELECTION_BINDING")


def synthetic_metric_contract():
    """Algorithm-only synthetic values; no project history or fixture filesystem reads."""
    rows = [
        {
            "gold_chunk_count": gold,
            "gold_span_count": gold,
            "trace_available": trace,
            "at_k": {k: {metric: value for metric in METRICS} for k in KS},
        }
        for gold, trace, value in ((1, True, 1.0), (1, False, 0.0), (0, False, None))
    ]
    summary = {k: {metric: {"denominator": 2, "macro_mean": 0.5} for metric in METRICS} for k in KS}
    key = "synthetic_quality_summary"
    evidence = verified(key, "data/synthetic-quality-summary.json", canonical({"summary": summary}))
    extractor = _Quality({key: evidence})

    def aggregate():
        return extractor.aggregate(
            rows,
            summary,
            key,
            "/summary",
            "synthetic_contract",
            "dev",
            "synthetic_arm",
            "synthetic_run",
            ["positive_success", "positive_failure", "no_gold"],
        )

    return rows, summary, extractor, evidence, aggregate


def test_synthetic_metric_contract_keeps_positive_gold_failure_in_denominator():
    _, _, extractor, evidence, aggregate = synthetic_metric_contract()
    actual = aggregate()
    for k in KS:
        for metric in METRICS:
            assert actual[k][metric] == {"denominator": 2, "macro_mean": 0.5}
    for row in extractor.rows:
        for metric, block in row["metrics"].items():
            assert block["value"] == 0.5 and block["denominator"] == 2
            assert block["sources"] == [
                {
                    **evidence.reference(),
                    "json_pointer": f"/summary/{row['k']['value']}/{metric}",
                }
            ]


def test_synthetic_metric_contract_rejects_failure_replaced_with_na():
    rows, _, _, _, aggregate = synthetic_metric_contract()
    rows[1]["at_k"]["1"]["recall"] = None
    with pytest.raises(ReportQualityError) as caught:
        aggregate()
    assert caught.value.code == "METRIC_DENOMINATOR"


def test_synthetic_metric_contract_rejects_reported_denominator_dropping_failure():
    _, summary, _, _, aggregate = synthetic_metric_contract()
    summary["1"]["recall"] = {"denominator": 1, "macro_mean": 1.0}
    with pytest.raises(ReportQualityError) as caught:
        aggregate()
    assert caught.value.code == "METRIC_DENOMINATOR"
