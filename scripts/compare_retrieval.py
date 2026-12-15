"""Same dev questions/sources under dense, BM25 and RRF; no answer regeneration."""

import json
import math
import time
from pathlib import Path
from statistics import mean, median
from uuid import uuid4

from app.config import Settings
from app.database import Database
from app.embeddings.budget import embedding_cost, micro_cny
from app.embeddings.scope import model_budget_scope
from app.evaluation.artifacts import fingerprint, read_json, write_json
from app.evaluation.dataset import load_release
from app.evaluation.metrics import retrieval_metrics
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.retrieval.embedding import DashScopeQueryEmbedder
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import DESTINATION, ROOT
from scripts.run_evaluation import receipts


def main():
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    prepared = release.model_inputs(capabilities=("retrieval", "answer_generation"))
    cases = {c.case_id: c for c in release.select()}
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(prior["run_dir"]) / "binding.json")
    catalog = read_json(Path(prior["run_dir"]) / "catalog.json")
    settings = Settings()
    # Two query embeddings per question; keyword-only sends no model request.
    worst = 2 * len(prepared["inputs"]) * embedding_cost(8192)
    assert worst <= micro_cny(settings.model_verification_budget_cny)
    run_id = uuid4()
    database = Database.for_local_cli(settings)
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    keyword = KeywordIndexService(vectors, OpenSearchStore(settings))
    retrieval = RetrievalService(
        vectors, DashScopeQueryEmbedder(database, settings), settings, keyword_service=keyword
    )
    report = {
        "status": "running",
        "run_id": str(run_id),
        "dataset_release_sha256": release.release_sha256,
        "binding_sha256": fingerprint(binding),
        "catalog_sha256": fingerprint(catalog),
        "keyword_schema_sha256": SCHEMA_SHA,
        "keyword_index_name": keyword.store.index_name,
        "rrf_constant": settings.hybrid_rrf_constant,
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
        "min_score": None,
        "cases": [],
        "blocked": prepared["blocked"],
        "holdout_model_execution": False,
        "answer_generation_calls": 0,
        "worst_query_reservation_micro_cny": worst,
    }
    target = ROOT / "data/evaluation/retrieval-comparisons" / (str(run_id) + ".json")
    write_json(target, report)
    try:
        with model_budget_scope(
            run_id, min(settings.model_verification_budget_cny, settings.model_job_budget_cny)
        ):
            for number, item in enumerate(prepared["inputs"], 1):
                scope = [
                    {
                        k: binding["documents"][key][k]
                        for k in ("document_id", "chunk_set_id", "index_id")
                    }
                    for key in item["requested_documents"]
                ]
                for mode in ("dense", "keyword", "hybrid"):
                    request = RetrievalRequest(
                        question=item["question"],
                        sources=scope,
                        candidate_k=5,
                        top_k=5,
                        max_context_chars=6000,
                        retrieval_mode=mode,
                    )
                    started = time.perf_counter()
                    response = retrieval.search(request).model_dump(mode="json")
                    elapsed = round(time.perf_counter() - started, 4)
                    metrics = retrieval_metrics(
                        release, cases[item["case_id"]], {"retrieval": response}, binding, catalog
                    )
                    report["cases"].append(
                        {
                            "case_id": item["case_id"],
                            "mode": mode,
                            "elapsed_seconds": elapsed,
                            "metrics": metrics,
                            "response": response,
                        }
                    )
                    write_json(target, report)
                print(
                    json.dumps({"progress": f"{number}/30", "case_id": item["case_id"]}), flush=True
                )
        ledger = receipts(database, run_id)
        assert len(ledger) == 60 and all(
            r["operation"] == "embedding" and r["status"] == "succeeded" for r in ledger
        )
        summaries = {}
        for mode in ("dense", "keyword", "hybrid"):
            rows = [r for r in report["cases"] if r["mode"] == mode]
            summary = {}
            for k in ("1", "3", "5"):
                summary[k] = {}
                for name in ("recall", "mrr", "source_span_recall", "fact_evidence_coverage"):
                    values = [
                        r["metrics"]["at_k"][k][name]
                        for r in rows
                        if r["metrics"]["at_k"][k][name] is not None
                    ]
                    summary[k][name] = {
                        "macro_mean": mean(values) if values else None,
                        "denominator": len(values),
                    }
            times = sorted(r["elapsed_seconds"] for r in rows)
            summary["latency"] = {
                "p50": median(times),
                "p95_nearest_rank": times[math.ceil(0.95 * len(times)) - 1],
                "not_a_load_test": True,
            }
            summaries[mode] = summary
        report.update(
            status="verified",
            summaries=summaries,
            receipts=ledger,
            estimated_micro_cny=sum(r["amount_micro_cny"] for r in ledger),
            new_query_embedding_calls=len(ledger),
            new_answer_calls=0,
            scope_limitation="same small explicitly selected sources; not whole-library search",
        )
        write_json(target, report)
        write_json(
            ROOT / "data/lesson13-retrieval-comparison.json",
            {
                "status": "verified",
                "path": str(target),
                "run_id": str(run_id),
                "summaries": summaries,
                "new_query_embedding_calls": 60,
                "new_answer_calls": 0,
                "estimated_micro_cny": report["estimated_micro_cny"],
            },
        )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "run_id": str(run_id),
                    "path": str(target),
                    "summaries": summaries,
                }
            )
        )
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
