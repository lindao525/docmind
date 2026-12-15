"""Explicit denominators: source-chunk ranking, full source spans and reviewed answers."""

from statistics import mean

from pydantic import BaseModel, ConfigDict, Field

from app.documents.chunk_models import ChunkData
from app.evaluation.alignment import align_evidence
from app.evaluation.artifacts import fingerprint
from app.evaluation.dataset import DatasetError


def ranking_metrics(ranking, relevant, k):
    if type(k) is not int or k < 1 or len(set(ranking)) != len(ranking):
        raise DatasetError("Ranking must have unique IDs and positive integer k")
    if not relevant:
        return {"recall": None, "mrr": None}
    prefix = ranking[:k]
    rank = next((i for i, key in enumerate(prefix, 1) if key in relevant), None)
    return {
        "recall": len(set(prefix) & set(relevant)) / len(relevant),
        "mrr": 1 / rank if rank else 0.0,
    }


def retrieval_metrics(release, case, observation, binding, catalog, ks=(1, 3, 5)):
    scope = {
        key: [ChunkData.model_validate(c) for c in catalog[key]] for key in case.requested_documents
    }
    gold = align_evidence(release, case, scope)
    relevant = {hit["chunk_id"] for item in gold.values() for hit in item["chunks"]}
    by_runtime = {v["document_id"]: k for k, v in binding["documents"].items()}
    by_chunk = {str(c.id): (key, c) for key, items in scope.items() for c in items}
    ranking = []
    trace = observation.get("retrieval")
    if trace is not None:
        expected = [
            {n: binding["documents"][key][n] for n in ("document_id", "chunk_set_id", "index_id")}
            for key in case.requested_documents
        ]
        if trace["question"] != case.question or trace["sources"] != expected:
            raise DatasetError("Observation question or source scope differs from labels")
        for item in trace["evidence"]:
            # Equal-text aliases expand to source chunks, with an explicit stable tie order.
            for source in sorted(
                item["sources"], key=lambda s: (by_runtime.get(s["document_id"], ""), s["ordinal"])
            ):
                key = by_runtime.get(source["document_id"])
                bound = binding["documents"].get(key, {})
                cid = source["chunk_id"]
                if key not in scope or any(
                    source[n] != bound.get(n) for n in ("document_id", "chunk_set_id", "index_id")
                ):
                    raise DatasetError("Observed evidence escaped source binding")
                if cid not in by_chunk or cid in ranking:
                    raise DatasetError("Observed chunk missing from catalog or duplicated")
                source_key, chunk = by_chunk[cid]
                if (
                    source_key != key
                    or chunk.text != item["text"]
                    or chunk.sha256 != item["text_sha256"]
                    or [c.model_dump(mode="json") for c in chunk.citations] != source["citations"]
                ):
                    raise DatasetError("Observed chunk differs from frozen runtime catalog")
                ranking.append(cid)
    scores = {}
    for k in ks:
        selected = {key: [] for key in scope}
        for cid in ranking[:k]:
            key, chunk = by_chunk[cid]
            selected[key].append(chunk)
        aligned = align_evidence(release, case, selected)
        complete = {eid for eid, item in aligned.items() if item["fully_covered"]}
        facts = case.required_facts + case.available_facts
        covered_facts = sum(any(set(g) <= complete for g in f.evidence_groups) for f in facts)
        scores[str(k)] = {
            **ranking_metrics(ranking, relevant, k),
            "source_span_recall": len(complete) / len(gold) if gold else None,
            "fact_evidence_coverage": covered_facts / len(facts) if facts else None,
        }
    return {
        "ranking": ranking,
        "gold_chunk_count": len(relevant),
        "gold_span_count": len(gold),
        "trace_available": trace is not None,
        "at_k": scores,
    }


class FactReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    fact_id: str
    covered_correctly: bool
    reason: str = Field(min_length=1)


class ClaimReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claim_id: str
    supported_by_cited_sources: bool
    reason: str = Field(min_length=1)


class CaseReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    case_id: str
    observation_sha256: str
    reviewer: str
    outcome_appropriate: bool
    facts: list[FactReview]
    claims: list[ClaimReview]
    notes: str = Field(min_length=1)


def validate_observation(observation):
    if observation.get("state") not in ("completed", "error"):
        raise DatasetError("Incomplete observations cannot be silently included as finished")
    if fingerprint(
        {k: v for k, v in observation.items() if k != "observation_sha256"}
    ) != observation.get("observation_sha256"):
        raise DatasetError("Observation digest mismatch")


def answer_metrics(case, observation, review):
    validate_observation(observation)
    if (
        review.case_id != case.case_id
        or review.observation_sha256 != observation["observation_sha256"]
    ):
        raise DatasetError("Review is stale or belongs to another question")
    if review.reviewer != "assistant-source-review-v1-not-independent-human":
        raise DatasetError("Review provenance must be explicit")
    expected = {f.fact_id for f in case.required_facts}
    actual = {f.fact_id for f in review.facts}
    response = observation.get("response")
    claims = {c["claim_id"] for c in response["claims"]} if response else set()
    if (
        expected != actual
        or len(actual) != len(review.facts)
        or {c.claim_id for c in review.claims} != claims
        or len(review.claims) != len(claims)
    ):
        raise DatasetError("Review must cover every required fact and every delivered claim")
    completed = observation["state"] == "completed"
    outcome_match = completed and response["status"] == case.expected_outcome
    correct_facts = sum(f.covered_correctly for f in review.facts)
    supported = sum(c.supported_by_cited_sources for c in review.claims)
    if not outcome_match and review.outcome_appropriate:
        raise DatasetError("A wrong or missing outcome cannot be reviewed as appropriate")
    if response is None or response["status"] != "answered":
        if correct_facts:
            raise DatasetError("A refusal/error cannot deliver required factual content")
    fully_correct = bool(
        outcome_match
        and review.outcome_appropriate
        and correct_facts == len(expected)
        and supported == len(claims)
    )
    return {
        "operational_success": completed,
        "outcome_match": outcome_match,
        "reviewed_outcome_appropriate": review.outcome_appropriate,
        "fully_correct": fully_correct,
        "required_facts": len(expected),
        "covered_facts": correct_facts,
        "delivered_claims": len(claims),
        "supported_claims": supported,
        "fact_coverage": correct_facts / len(expected) if expected else None,
        "citation_set_support": supported / len(claims) if claims else None,
        "full_answer_case": case.answerability == "full",
        "refusal_case": case.expected_outcome == "insufficient_evidence",
    }


def aggregate(rows, blocked):
    def rate(values):
        return sum(values) / len(values) if values else None

    retrieval = {}
    for k in ("1", "3", "5"):
        retrieval[k] = {}
        for name in ("recall", "mrr", "source_span_recall", "fact_evidence_coverage"):
            values = [
                r["retrieval"]["at_k"][k][name]
                for r in rows
                if r["retrieval"]["at_k"][k][name] is not None
            ]
            retrieval[k][name] = {
                "macro_mean": mean(values) if values else None,
                "denominator": len(values),
            }
    facts = sum(r["answer"]["required_facts"] for r in rows)
    claims = sum(r["answer"]["delivered_claims"] for r in rows)
    correct = sum(r["answer"]["covered_facts"] for r in rows)
    support = sum(r["answer"]["supported_claims"] for r in rows)
    full = [r for r in rows if r["answer"]["full_answer_case"]]
    refusal = [r for r in rows if r["answer"]["refusal_case"]]
    return {
        "executed": len(rows),
        "blocked": blocked,
        "operational_success_rate": rate([r["answer"]["operational_success"] for r in rows]),
        "expected_outcome_rate": rate([r["answer"]["outcome_match"] for r in rows]),
        "reviewed_correct_rate": rate([r["answer"]["fully_correct"] for r in rows]),
        "full_answer_correct_rate": rate([r["answer"]["fully_correct"] for r in full]),
        "full_answer_denominator": len(full),
        "refusal_appropriate_rate": rate([r["answer"]["fully_correct"] for r in refusal]),
        "refusal_denominator": len(refusal),
        "fact_coverage_micro": {
            "numerator": correct,
            "denominator": facts,
            "value": correct / facts if facts else None,
        },
        "citation_set_support_micro": {
            "numerator": support,
            "denominator": claims,
            "value": support / claims if claims else None,
        },
        "retrieval": retrieval,
        "review_provenance": "assistant-source-review-v1-not-independent-human",
    }
