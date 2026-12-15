"""Known rankings and source ranges expose denominator, review and failure mistakes."""

from uuid import NAMESPACE_URL, uuid5

import pytest

from app.evaluation.artifacts import fingerprint
from app.evaluation.dataset import DatasetError, load_release
from app.evaluation.metrics import (
    CaseReview,
    aggregate,
    answer_metrics,
    ranking_metrics,
    retrieval_metrics,
    validate_observation,
)
from scripts.build_evaluation_dataset import DESTINATION
from scripts.verify_evaluation_dataset import chunk_document


@pytest.fixture(scope="module")
def release():
    return load_release(DESTINATION)


@pytest.mark.parametrize("k,recall,mrr", [(1, 0, 0), (2, 0.5, 0.5), (3, 0.5, 0.5), (4, 1, 0.5)])
def test_known_ranking_math(k, recall, mrr):
    actual = ranking_metrics(["noise", "a", "noise2", "b"], {"a", "b"}, k)
    assert actual == {"recall": recall, "mrr": mrr}


@pytest.mark.parametrize("k", [0, -1, True])
def test_invalid_k_is_not_silently_accepted(k):
    with pytest.raises(DatasetError):
        ranking_metrics(["a"], {"a"}, k)


def test_empty_gold_is_na_not_perfect_or_zero():
    assert ranking_metrics(["a"], set(), 3) == {"recall": None, "mrr": None}
    assert ranking_metrics([], {"a"}, 3) == {"recall": 0, "mrr": 0}
    with pytest.raises(DatasetError):
        ranking_metrics(["a", "a"], {"a"}, 3)


def runtime(release, case):
    docs = {d.document_key: d for d in release.documents}
    chunks = {key: chunk_document(release, docs[key], 64) for key in case.requested_documents}
    binding = {
        "documents": {
            key: {
                n: str(uuid5(NAMESPACE_URL, key + n))
                for n in ("document_id", "chunk_set_id", "index_id")
            }
            for key in chunks
        }
    }
    sources = [binding["documents"][k] for k in case.requested_documents]
    evidence = []
    for key, items in chunks.items():
        for c in items:
            evidence.append(
                {
                    "evidence_id": f"E{len(evidence) + 1}",
                    "text": c.text,
                    "text_sha256": c.sha256,
                    "sources": [
                        {
                            **binding["documents"][key],
                            "chunk_id": str(c.id),
                            "ordinal": c.ordinal,
                            "citations": [cite.model_dump(mode="json") for cite in c.citations],
                        }
                    ],
                }
            )
    observation = {
        "retrieval": {"question": case.question, "sources": sources, "evidence": evidence}
    }
    catalog = {k: [c.model_dump(mode="json") for c in items] for k, items in chunks.items()}
    return observation, binding, catalog


def test_full_span_metrics_require_all_parts_of_a_gold_quote(release):
    case = release.select()[0]
    observation, binding, catalog = runtime(release, case)
    result = retrieval_metrics(release, case, observation, binding, catalog, ks=(1, 100))
    assert result["at_k"]["100"]["source_span_recall"] == 1
    assert result["at_k"]["100"]["fact_evidence_coverage"] == 1
    assert result["at_k"]["1"]["source_span_recall"] < 1


def test_missing_retrieval_is_zero_only_when_gold_exists(release):
    for case in [
        release.select()[0],
        next(c for c in release.select() if c.answerability == "absent"),
    ]:
        observation, binding, catalog = runtime(release, case)
        observation["retrieval"] = None
        result = retrieval_metrics(release, case, observation, binding, catalog)
        assert result["at_k"]["5"]["recall"] == (0 if case.evidence else None)


@pytest.mark.parametrize("case_name", ["scope", "text", "range", "duplicate"])
def test_wrong_runtime_binding_cannot_score_as_relevant(release, case_name):
    case = release.select()[0]
    observation, binding, catalog = runtime(release, case)
    if case_name == "scope":
        observation["retrieval"]["sources"] = []
    if case_name == "text":
        observation["retrieval"]["evidence"][0]["text"] = "tampered"
    if case_name == "range":
        observation["retrieval"]["evidence"][0]["sources"][0]["citations"][0]["start_char"] += 1
    if case_name == "duplicate":
        observation["retrieval"]["evidence"].append(observation["retrieval"]["evidence"][0])
    with pytest.raises(DatasetError):
        retrieval_metrics(release, case, observation, binding, catalog)


def reviewed(case, *, status="answered", correct=True, supported=True, error=False):
    response = {"status": status, "claims": [{"claim_id": "C1"}]} if not error else None
    if status != "answered" and response is not None:
        response["claims"] = []
    observation = {
        "case_id": case.case_id,
        "state": "error" if error else "completed",
        "response": response,
        "retrieval": None,
    }
    observation["observation_sha256"] = fingerprint(observation)
    review = CaseReview(
        case_id=case.case_id,
        observation_sha256=observation["observation_sha256"],
        reviewer="assistant-source-review-v1-not-independent-human",
        outcome_appropriate=not error and status == case.expected_outcome,
        facts=[
            {
                "fact_id": f.fact_id,
                "covered_correctly": correct and status == "answered" and not error,
                "reason": "explicit fixture judgment",
            }
            for f in case.required_facts
        ],
        claims=[
            {
                "claim_id": "C1",
                "supported_by_cited_sources": supported,
                "reason": "explicit fixture judgment",
            }
        ]
        if response and status == "answered"
        else [],
        notes="Fixture review; not a real model judgment",
    )
    return observation, review


def test_correct_number_without_citation_support_is_not_fully_correct(release):
    case = release.select()[0]
    observation, review = reviewed(case, supported=False)
    result = answer_metrics(case, observation, review)
    assert result["fact_coverage"] == 1 and result["citation_set_support"] == 0
    assert not result["fully_correct"]


def test_refusal_on_answerable_case_is_zero_coverage_not_na(release):
    case = release.select()[0]
    observation, review = reviewed(case, status="insufficient_evidence")
    result = answer_metrics(case, observation, review)
    assert result["fact_coverage"] == 0 and not result["fully_correct"]


def test_operational_error_is_not_a_correct_refusal(release):
    case = next(c for c in release.select() if c.answerability == "absent")
    observation, review = reviewed(case, error=True)
    result = answer_metrics(case, observation, review)
    assert not result["outcome_match"] and not result["operational_success"]


@pytest.mark.parametrize("change", ["digest", "fact", "claim", "reviewer", "optimistic"])
def test_review_must_match_the_observation_and_cover_all_units(release, change):
    case = release.select()[0]
    observation, review = reviewed(case)
    if change == "digest":
        review.observation_sha256 = "stale"
    if change == "fact":
        review.facts = []
    if change == "claim":
        review.claims = []
    if change == "reviewer":
        review.reviewer = "independent-human-gold"
    if change == "optimistic":
        observation, review = reviewed(case, error=True)
        review.outcome_appropriate = True
    with pytest.raises(DatasetError):
        answer_metrics(case, observation, review)


def test_observations_cannot_be_rewritten_after_review():
    with pytest.raises(DatasetError):
        validate_observation({"state": "in_flight"})
    with pytest.raises(DatasetError):
        validate_observation({"state": "completed", "observation_sha256": "bad"})


def test_macro_and_micro_denominators_are_visible(release):
    cases = [release.select()[0], next(c for c in release.select() if c.answerability == "absent")]
    rows = []
    for case in cases:
        obs, review = reviewed(case, status=case.expected_outcome)
        _, binding, catalog = runtime(release, case)
        rows.append(
            {
                "answer": answer_metrics(case, obs, review),
                "retrieval": retrieval_metrics(release, case, obs, binding, catalog),
            }
        )
    result = aggregate(rows, [{"case_id": "pending"}])
    assert result["retrieval"]["5"]["recall"]["denominator"] == 1
    assert result["refusal_denominator"] == 1 and result["full_answer_denominator"] == 1
    assert result["fact_coverage_micro"]["denominator"] == len(cases[0].required_facts)
