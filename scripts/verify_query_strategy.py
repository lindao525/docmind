"""Live question-only expansion with original questions, scoped sources and citations."""

import json
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.embeddings.budget import embedding_cost, micro_cny
from app.evaluation.artifacts import read_json, write_json
from app.generation.budget import INPUT_RESERVATION, generation_cost
from scripts.build_evaluation_dataset import ROOT
from scripts.verify_baseline import post as answer_post
from scripts.verify_baseline import verify_quotes
from scripts.verify_hybrid import post
from scripts.verify_persistence import read, server
from scripts.verify_retrieval import check_evidence


def check_rewrite(response, question, source):
    queries = response["policy"]["query_variants"]
    assert response["question"] == queries[0] == question
    assert 1 <= len(queries) <= 3 and len(set(queries)) == len(queries)
    assert response["sources"] == [source] and response["query_rewrite"]["model_requests"] == 1
    assert all(
        s["index_id"] == source["index_id"] for e in response["evidence"] for s in e["sources"]
    )


def main():
    settings = Settings()
    assert settings.query_rewrite_enabled and settings.rerank_enabled
    planned = 4 * generation_cost(INPUT_RESERVATION, 512) + 6 * embedding_cost(8192)
    planned += 2 * generation_cost(INPUT_RESERVATION, settings.generation_max_output_tokens) + 12000
    assert planned <= micro_cny(settings.model_verification_budget_cny)
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    item = read_json(Path(prior["run_dir"]) / "binding.json")["documents"]["travel-policy"]
    source = {k: item[k] for k in ("document_id", "chunk_set_id", "index_id")}
    allowed = {tuple(source[k] for k in ("document_id", "chunk_set_id", "index_id"))}
    payload = {
        "question": "非一线城市的出差住宿，每天最多报销几元？",
        "sources": [source],
        "rewrite_query": True,
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
    }
    target = ROOT / "data/lesson15-http-verification.json"
    report = {"status": "running", "planned_reservation_micro_cny": planned, "responses": {}}
    write_json(target, report)
    slices = 0
    with server(startup_timeout_seconds=90) as base:
        report["ready"] = json.loads(read(base, "/ready"))
        assert report["ready"]["query_rewrite"] == "configured"
        for mode in ("hybrid", "keyword"):
            status, response = post(
                base, "/api/v1/retrieval/search", payload | {"retrieval_mode": mode}
            )
            assert status == 200, response
            check_rewrite(response, payload["question"], source)
            expected = 1 if mode == "keyword" else 1 + len(response["policy"]["query_variants"])
            assert response["model_requests"] == expected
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
        status, answer, elapsed = answer_post(
            base, payload | {"retrieval_mode": "hybrid", "rerank": True}
        )
        assert status == 200 and answer["status"] == "answered", answer
        check_rewrite(answer["retrieval"], payload["question"], source)
        assert answer["retrieval"]["reranking"] is not None
        report.update(
            answer=answer, answer_seconds=elapsed, quote_readbacks=verify_quotes(base, answer)
        )
        assert report["quote_readbacks"] > 0
        write_json(target, report)
    with server(startup_timeout_seconds=90) as base:
        status, restarted = post(
            base, "/api/v1/retrieval/search", payload | {"retrieval_mode": "keyword"}
        )
        assert status == 200, restarted
        check_rewrite(restarted, payload["question"], source)
        assert restarted["model_requests"] == 1
        slices += check_evidence(base, restarted, allowed)
        report["after_application_restart"] = restarted
        write_json(target, report)
    identifiers = {UUID(r["request_id"]) for r in report["responses"].values()}
    identifiers.update(
        (
            UUID(answer["request_id"]),
            UUID(restarted["request_id"]),
            UUID(invalid["error"]["context"]["request_id"]),
        )
    )
    database = Database.for_local_cli(settings)
    try:
        with database.sessions() as session:
            rows = session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id.in_(identifiers))
            ).all()
            assert all(r.status == "succeeded" for r in rows)
            assert not any(str(r.job_id) == invalid["error"]["context"]["request_id"] for r in rows)
            expected = sum(r["model_requests"] for r in report["responses"].values())
            expected += restarted["model_requests"] + answer["retrieval"]["model_requests"]
            expected += (
                answer["generation"]["model_requests"] + answer["verification"]["model_requests"]
            )
            assert len(rows) == expected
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
        report.update(status="verified", new_model_calls=len(rows), quote_slices_checked=slices)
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
                    )
                }
            )
        )
    finally:
        database.close()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        target = ROOT / "data/lesson15-http-verification.json"
        if target.exists():
            report = read_json(target)
            report.update(
                status="failed",
                failure_type=type(exc).__name__,
                failure_code=getattr(exc, "code", None),
            )
            write_json(target, report)
        raise
