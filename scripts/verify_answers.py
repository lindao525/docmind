"""Live Lesson 09 verification using approved fictional documents only."""

import json
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.embeddings.budget import embedding_cost, micro_cny
from app.generation.budget import INPUT_RESERVATION, generation_cost
from scripts.verify_embeddings import save
from scripts.verify_persistence import read, server
from scripts.verify_retrieval import ROOT, check_evidence


def post(base, payload):
    request = Request(
        base + "/api/v1/answers",
        data=json.dumps({**payload, "cache_mode": "bypass"}).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=180) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def main():
    settings = Settings()
    assert settings.generation_enabled
    # Current pipeline: each of three nonempty cases may generate and verify once.
    planned = 6 * generation_cost(INPUT_RESERVATION, settings.generation_max_output_tokens)
    planned += 4 * embedding_cost(8192)
    assert planned <= micro_cny(settings.model_verification_budget_cny)
    prior = json.loads((ROOT / "data/lesson07-verification.json").read_text(encoding="utf-8"))
    assert prior["status"] == "verified"
    sources = [
        {k: c[k] for k in ("document_id", "chunk_set_id", "index_id")} for c in prior["cases"]
    ]
    allowed = {(s["document_id"], s["chunk_set_id"], s["index_id"]) for s in sources}
    payload = {
        "question": "其他城市住宿报销上限是多少？",
        "sources": sources,
        "candidate_k": 5,
        "top_k": 5,
        "max_context_chars": 6000,
    }
    responses, citations = {}, 0
    report = {"status": "running", "responses": responses, "planned_reservation_micro_cny": planned}
    save("lesson09-verification.json", report)
    with server(startup_timeout_seconds=60) as base:
        assert json.loads(read(base, "/ready"))["generation"] == "configured"
        for name, request in [
            ("multi_source", payload),
            ("pdf_only", payload | {"sources": [sources[1]]}),
            ("empty_context", payload | {"max_context_chars": 128}),
        ]:
            status, body = post(base, request)
            responses[name] = {"http_status": status, **body}
            save("lesson09-verification.json", report)
            assert status == 200, {"case": name, "response": body}
            assert body["request_id"] == body["retrieval"]["request_id"]
            citations += check_evidence(base, body["retrieval"], allowed)
            if name == "multi_source":
                assert body["status"] == "answered" and "350" in body["answer"]
                assert body["citations"] and body["generation"]["model_requests"] == 1
            else:
                assert body["status"] == "insufficient_evidence" and body["citations"] == []
                if name == "empty_context":
                    assert body["generation"] is None
        status, invalid = post(
            base, payload | {"sources": [sources[0] | {"document_id": str(uuid4())}]}
        )
        assert status == 404
    with server(startup_timeout_seconds=60) as base:
        status, restarted = post(base, payload)
        responses["after_restart"] = {"http_status": status, **restarted}
        save("lesson09-verification.json", report)
        assert status == 200 and restarted["status"] == "answered" and "350" in restarted["answer"]
        citations += check_evidence(base, restarted["retrieval"], allowed)
        assert (
            restarted["retrieval"]["context"] == responses["multi_source"]["retrieval"]["context"]
        )
    database = Database.for_local_cli(settings)
    try:
        receipts = []
        with database.sessions() as session:
            for name, body in responses.items():
                rows = session.scalars(
                    select(ModelCallRow).where(ModelCallRow.job_id == UUID(body["request_id"]))
                ).all()
                assert len(rows) == 1 + int(body["generation"] is not None) + int(
                    body["verification"] is not None
                )
                assert all(row.status == "succeeded" for row in rows)
                for row in rows:
                    receipts.append(
                        {
                            "case": name,
                            "operation": row.operation,
                            "call_id": str(row.id),
                            "tokens": row.reported_tokens,
                            "amount_micro_cny": row.amount_micro_cny,
                            "details": row.details,
                        }
                    )
                if body["generation"]:
                    gen = next(
                        row for row in rows if str(row.id) == body["generation"]["model_call_id"]
                    )
                    assert str(gen.id) == body["generation"]["model_call_id"]
                    assert gen.details["prompt_sha256"] == body["generation"]["prompt_sha256"]
                    assert gen.details["input_tokens"] == body["generation"]["input_tokens"]
                    assert gen.details["output_valid"] is True
            invalid_id = UUID(invalid["error"]["context"]["request_id"])
            assert not session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id == invalid_id)
            ).all()
    finally:
        database.close()
    report.update(
        status="verified",
        receipts=receipts,
        citations_verified=citations,
        real_embedding_requests=4,
        real_generation_requests=sum(
            r["details"].get("prompt_version") == "grounded-answer-v2" for r in receipts
        ),
        real_support_requests=sum(
            r["details"].get("prompt_version") == "support-check-v1" for r in receipts
        ),
        remote_tokenization_requests=0,
        application_restarted=True,
        invalid_scope_model_calls=0,
        evidence_support_benchmark=False,
    )
    assert sum(r["amount_micro_cny"] for r in receipts) <= micro_cny(
        settings.model_verification_budget_cny
    )
    save("lesson09-verification.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("responses", "receipts")}))


if __name__ == "__main__":
    main()
