"""Live HTTP ranking/answer/citation checks over approved fictional sources."""

import json
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.embeddings.budget import embedding_cost, micro_cny
from app.errors import APIError
from app.evaluation.artifacts import read_json, write_json
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.reranking.budget import rerank_cost
from app.reranking.dashscope import DashScopeReranker
from app.retrieval.models import EvidenceSource
from app.retrieval.organizer import Candidate
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import ROOT
from scripts.verify_baseline import post as answer_post
from scripts.verify_baseline import verify_quotes
from scripts.verify_hybrid import post
from scripts.verify_persistence import read, server
from scripts.verify_retrieval import check_evidence


def main():
    settings = Settings()
    assert settings.rerank_enabled and settings.generation_enabled
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(prior["run_dir"]) / "binding.json")
    row = binding["documents"]["travel-policy"]
    source = {k: row[k] for k in ("document_id", "chunk_set_id", "index_id")}
    payload = {
        "question": "非一线城市的出差住宿，每天最多报销几元？",
        "sources": [source],
        "rerank": True,
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
    }
    planned = 3 * embedding_cost(8192) + 6 * rerank_cost(3 * 8000)
    planned += 2 * generation_cost(INPUT_RESERVATION, settings.generation_max_output_tokens)
    assert planned <= micro_cny(settings.model_verification_budget_cny)
    target = ROOT / "data/lesson14-http-verification.json"
    report = {"status": "running", "planned_reservation_micro_cny": planned, "responses": {}}
    write_json(target, report)
    allowed = {tuple(source[k] for k in ("document_id", "chunk_set_id", "index_id"))}
    slices = 0
    with server(startup_timeout_seconds=90) as base:
        report["ready"] = json.loads(read(base, "/ready"))
        assert report["ready"]["rerank"] == "configured"
        for mode in ("dense", "keyword", "hybrid"):
            status, response = post(
                base, "/api/v1/retrieval/search", payload | {"retrieval_mode": mode}
            )
            assert status == 200 and response["score_kind"] == "rerank", response
            assert response["model_requests"] == (1 if mode == "keyword" else 2)
            assert response["reranking"]["model_requests"] == 1
            slices += check_evidence(base, response, allowed)
            report["responses"][mode] = response
            write_json(target, report)
        status, invalid = post(
            base,
            "/api/v1/retrieval/search",
            payload
            | {"retrieval_mode": "hybrid", "sources": [source | {"document_id": str(uuid4())}]},
        )
        assert status == 404, invalid
        report["invalid_scope"] = invalid
        status, answer, elapsed = answer_post(base, payload | {"retrieval_mode": "hybrid"})
        assert status == 200 and answer["status"] == "answered", answer
        assert answer["retrieval"]["score_kind"] == "rerank"
        report["answer"] = answer
        report["answer_seconds"] = elapsed
        report["quote_readbacks"] = verify_quotes(base, answer)
        assert report["quote_readbacks"] > 0
        write_json(target, report)
    with server(startup_timeout_seconds=90) as base:
        status, restarted = post(
            base, "/api/v1/retrieval/search", payload | {"retrieval_mode": "keyword"}
        )
        assert status == 200 and restarted["model_requests"] == 1, restarted
        slices += check_evidence(base, restarted, allowed)
        report["after_application_restart"] = restarted
        write_json(target, report)
    database = Database.for_local_cli(settings)
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    try:
        # Actual too-long input, not a claimed local token count; no remote counter.
        ref = {k: UUID(value) for k, value in source.items()}
        chunk = vectors.indexed_chunks(ref["document_id"], ref["chunk_set_id"], ref["index_id"])[0]
        item = Candidate(
            1,
            chunk,
            EvidenceSource(
                **ref,
                filename="fictional-eval-travel-policy.md",
                chunk_id=chunk.id,
                ordinal=chunk.ordinal,
                citations=chunk.citations,
            ),
        )
        length_job = uuid4()
        report["length_test_request_id"] = str(length_job)
        write_json(target, report)
        try:
            DashScopeReranker(database, settings).rerank(
                "虚构超长输入测试。" * 10000, [item], length_job
            )
            raise AssertionError("Expected the provider to reject the oversized query")
        except APIError as exc:
            assert exc.code == "rerank_input_too_long", exc.code
            report["native_length_rejection"] = {
                "code": exc.code,
                "status": exc.status_code,
                "request_id": str(length_job),
                "truncated": False,
                "provider_guard": exc.context,
            }
        identifiers = {UUID(r["request_id"]) for r in report["responses"].values()}
        identifiers.update(
            [
                UUID(report["answer"]["request_id"]),
                UUID(restarted["request_id"]),
                UUID(invalid["error"]["context"]["request_id"]),
                length_job,
            ]
        )
        with database.sessions() as session:
            rows = session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id.in_(identifiers))
            ).all()
            report["ledger"] = [
                {
                    "call_id": str(r.id),
                    "request_id": str(r.job_id),
                    "operation": r.operation,
                    "status": r.status,
                    "amount_micro_cny": r.amount_micro_cny,
                    "details": r.details,
                }
                for r in rows
            ]
        assert not any(
            r["request_id"] == invalid["error"]["context"]["request_id"] for r in report["ledger"]
        )
        assert sum(r["status"] == "uncertain" for r in report["ledger"]) == 1
        assert len(rows) == 11
        report.update(status="verified", quote_slices_checked=slices, new_model_calls=len(rows))
        write_json(target, report)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "status",
                        "new_model_calls",
                        "quote_slices_checked",
                        "quote_readbacks",
                        "native_length_rejection",
                    )
                }
            )
        )
    finally:
        vectors.close()
        database.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        target = ROOT / "data/lesson14-http-verification.json"
        if target.exists():
            report = read_json(target)
            report.update(
                status="failed",
                failure_type=type(exc).__name__,
                failure_code=getattr(exc, "code", None),
            )
            write_json(target, report)
        raise
