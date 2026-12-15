"""Freeze every pre-selection hybrid candidate, then compare with one real rerank."""

import json
import time
from pathlib import Path
from statistics import mean, median
from uuid import UUID, uuid4

from app.config import Settings
from app.database import Database
from app.embeddings.budget import embedding_cost, micro_cny
from app.embeddings.scope import model_budget_scope
from app.evaluation.artifacts import fingerprint, read_json, write_json
from app.evaluation.dataset import load_release
from app.evaluation.metrics import retrieval_metrics
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.reranking.budget import rerank_cost
from app.reranking.dashscope import DashScopeReranker
from app.retrieval.embedding import DashScopeQueryEmbedder
from app.retrieval.models import EvidenceSource, RetrievalRequest, RetrievalResponse
from app.retrieval.organizer import Candidate, organize
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import DESTINATION, ROOT
from scripts.run_evaluation import receipts


def main():
    settings = Settings()
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    inputs = release.model_inputs(capabilities=("retrieval", "answer_generation"))
    cases = {case.case_id: case for case in release.select()}
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(prior["run_dir"]) / "binding.json")
    catalog = read_json(Path(prior["run_dir"]) / "catalog.json")
    database = Database.for_local_cli(settings)
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    keyword = KeywordIndexService(vectors, OpenSearchStore(settings))
    ranking = DashScopeReranker(database, settings)
    retrieval = RetrievalService(
        vectors,
        DashScopeQueryEmbedder(database, settings),
        settings,
        keyword_service=keyword,
        reranker=ranking,
    )
    run_id = uuid4()
    target = ROOT / "data/evaluation/rerank-comparisons" / (str(run_id) + ".json")
    report = {
        "status": "preparing",
        "run_id": str(run_id),
        "dataset_release_sha256": release.release_sha256,
        "binding_sha256": fingerprint(binding),
        "catalog_sha256": fingerprint(catalog),
        "rerank_profile": ranking.profile.model_dump(),
        "rerank_profile_sha256": ranking.profile.fingerprint,
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
        "frozen_candidates": True,
        "cases": [],
        "blocked": inputs["blocked"],
        "holdout_model_execution": False,
        "answer_generation_calls": 0,
    }
    write_json(target, report)
    try:
        # Reuse already embedded approved source chunks; no new corpus embeddings.
        indexed = {}
        for key, row in binding["documents"].items():
            chunks = vectors.indexed_chunks(
                *(UUID(row[k]) for k in ("document_id", "chunk_set_id", "index_id"))
            )
            indexed[key] = {str(c.id): c for c in chunks}
        worst = len(inputs["inputs"]) * embedding_cost(8192)
        worst += sum(
            rerank_cost(8000 * sum(len(indexed[k]) for k in item["requested_documents"]))
            for item in inputs["inputs"]
        )
        assert worst <= micro_cny(settings.model_verification_budget_cny)
        report.update(status="running", worst_reservation_micro_cny=worst)
        write_json(target, report)
        with model_budget_scope(run_id, settings.model_verification_budget_cny):
            for number, item in enumerate(inputs["inputs"], 1):
                refs = [
                    {
                        k: binding["documents"][key][k]
                        for k in ("document_id", "chunk_set_id", "index_id")
                    }
                    for key in item["requested_documents"]
                ]
                request = RetrievalRequest(
                    question=item["question"],
                    sources=refs,
                    retrieval_mode="hybrid",
                    candidate_k=5,
                    top_k=5,
                    max_context_chars=6000,
                )
                start = time.perf_counter()
                before = retrieval.search(request)
                retrieval_seconds = time.perf_counter() - start
                chunks_by_index = {
                    binding["documents"][key]["index_id"]: indexed[key]
                    for key in item["requested_documents"]
                }
                frozen = []
                for entry in before.policy["first_stage_candidates"]:
                    source = EvidenceSource.model_validate(entry["source"])
                    chunk = chunks_by_index[str(source.index_id)][str(source.chunk_id)]
                    assert (
                        entry["text_sha256"] == chunk.sha256 and source.citations == chunk.citations
                    )
                    frozen.append(Candidate(entry["score"], chunk, source, entry["score_details"]))
                start = time.perf_counter()
                reranked, receipt = ranking.rerank(item["question"], frozen, before.request_id)
                rerank_seconds = time.perf_counter() - start
                bundle = organize(
                    reranked,
                    top_k=5,
                    max_chars=6000,
                    min_score=None,
                    overlap_ratio=settings.retrieval_overlap_ratio,
                )
                after = RetrievalResponse(
                    **{
                        **before.model_dump(),
                        **bundle.model_dump(),
                        "score_kind": "rerank",
                        "reranking": receipt,
                        "model_requests": before.model_requests
                        + (receipt.model_requests if receipt else 0),
                        "model_input_tokens": before.model_input_tokens
                        + (receipt.input_tokens if receipt else 0),
                        "policy": {
                            **before.policy,
                            "rerank": True,
                            "rerank_stage": "before-context-selection",
                        },
                    }
                )
                responses = {
                    "hybrid": before.model_dump(mode="json"),
                    "hybrid_rerank": after.model_dump(mode="json"),
                }
                row = {
                    "case_id": item["case_id"],
                    "candidate_pool_sha256": fingerprint(before.policy["first_stage_candidates"]),
                    "candidate_count": len(frozen),
                    "retrieval_seconds": round(retrieval_seconds, 4),
                    "rerank_added_seconds": round(rerank_seconds, 4),
                    "responses": responses,
                    "metrics": {
                        mode: retrieval_metrics(
                            release,
                            cases[item["case_id"]],
                            {"retrieval": response},
                            binding,
                            catalog,
                        )
                        for mode, response in responses.items()
                    },
                }
                report["cases"].append(row)
                write_json(target, report)
                print(
                    json.dumps({"progress": f"{number}/30", "case_id": item["case_id"]}), flush=True
                )
        ledger = receipts(database, run_id)
        assert len(ledger) == 60 and all(r["status"] == "succeeded" for r in ledger)
        assert sum(r["operation"] == "rerank" for r in ledger) == 30
        summaries = {}
        for mode in ("hybrid", "hybrid_rerank"):
            summaries[mode] = {}
            for k in ("1", "3", "5"):
                summaries[mode][k] = {}
                for metric in ("recall", "mrr", "source_span_recall", "fact_evidence_coverage"):
                    values = [
                        row["metrics"][mode]["at_k"][k][metric]
                        for row in report["cases"]
                        if row["metrics"][mode]["at_k"][k][metric] is not None
                    ]
                    summaries[mode][k][metric] = {
                        "macro_mean": mean(values) if values else None,
                        "denominator": len(values),
                    }
        report.update(
            status="verified",
            summaries=summaries,
            receipts=ledger,
            model_calls=len(ledger),
            estimated_micro_cny=sum(r["amount_micro_cny"] for r in ledger),
            median_rerank_added_seconds=median(r["rerank_added_seconds"] for r in report["cases"]),
        )
        write_json(target, report)
        write_json(
            ROOT / "data/lesson14-rerank-comparison.json",
            {
                k: report[k]
                for k in (
                    "status",
                    "run_id",
                    "summaries",
                    "model_calls",
                    "estimated_micro_cny",
                    "median_rerank_added_seconds",
                )
            }
            | {"path": str(target)},
        )
        print(json.dumps({"status": "verified", "path": str(target), "summaries": summaries}))
    except Exception as exc:
        report.update(
            status="failed",
            failure_type=type(exc).__name__,
            failure_code=getattr(exc, "code", None),
            receipts=receipts(database, run_id),
        )
        write_json(target, report)
        raise
    finally:
        keyword.close()
        vectors.close()
        database.close()


if __name__ == "__main__":
    main()
