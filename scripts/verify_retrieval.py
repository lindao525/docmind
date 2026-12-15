"""Exercise live text retrieval using only approved fictional Lesson 07 sources."""

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.embeddings.budget import embedding_cost, micro_cny
from scripts.verify_embeddings import save
from scripts.verify_persistence import read, server

ROOT = Path(__file__).resolve().parents[1]


def post(base, payload):
    request = Request(
        base + "/api/v1/retrieval/search",
        data=json.dumps(payload, ensure_ascii=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=120) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        return error.code, json.load(error)


def check_evidence(base, response, allowed):
    assert (
        response["context_chars"]
        == len(response["context"])
        <= response["policy"]["max_context_chars"]
    )
    packed = json.loads(response["context"])["evidence"]
    assert [e["id"] for e in packed] == [e["evidence_id"] for e in response["evidence"]]
    count, snapshots = 0, {}
    for evidence, context in zip(response["evidence"], packed, strict=True):
        assert evidence["text"] == context["text"]
        for source in evidence["sources"]:
            key = (source["document_id"], source["chunk_set_id"], source["index_id"])
            assert key in allowed
            if key not in snapshots:
                path = f"/api/v1/documents/{key[0]}/chunk-sets/{key[1]}/source"
                snapshots[key] = json.loads(read(base, path))
            for citation in source["citations"]:
                original = snapshots[key]["sections"][citation["section_index"] - 1]["text"]
                raw = original[citation["start_char"] : citation["end_char"]]
                actual = evidence["text"][citation["chunk_start_char"] : citation["chunk_end_char"]]
                assert raw.replace("\r\n", "\n").replace("\r", "\n") == actual
                count += 1
    return count


def main():
    settings = Settings()
    if not settings.retrieval_enabled:
        raise RuntimeError("Enable local retrieval configuration before live verification")
    # Reserve the full input bound for four calls within the approved verification budget.
    assert 4 * embedding_cost(8192) <= micro_cny(settings.model_verification_budget_cny)
    prior = json.loads((ROOT / "data/lesson07-verification.json").read_text(encoding="utf-8"))
    assert prior["status"] == "verified"
    sources = [
        {k: case[k] for k in ("document_id", "chunk_set_id", "index_id")} for case in prior["cases"]
    ]
    allowed = {(s["document_id"], s["chunk_set_id"], s["index_id"]) for s in sources}
    question = "其他城市住宿报销上限是多少？"
    payload = {
        "question": question,
        "sources": sources,
        "top_k": 5,
        "candidate_k": 5,
        "max_context_chars": 6000,
    }
    responses, quotes = {}, 0
    with server(startup_timeout_seconds=60) as base:
        assert json.loads(read(base, "/ready"))["retrieval"] == "configured"
        status, normal = post(base, payload)
        assert status == 200, normal
        assert normal["status"] == "evidence" and normal["model_requests"] == 1
        assert any("350" in e["text"] for e in normal["evidence"])
        quotes += check_evidence(base, normal, allowed)
        responses["multi_source"] = normal

        pdf_source = sources[1]
        status, pdf_only = post(base, payload | {"sources": [pdf_source]})
        assert status == 200, pdf_only
        assert all("350" not in e["text"] for e in pdf_only["evidence"])
        quotes += check_evidence(
            base,
            pdf_only,
            {(pdf_source["document_id"], pdf_source["chunk_set_id"], pdf_source["index_id"])},
        )
        responses["pdf_scope_only"] = pdf_only

        status, tiny = post(base, payload | {"max_context_chars": 128})
        assert status == 200 and tiny["status"] == "context_budget_exhausted", tiny
        assert tiny["evidence"] == [] and tiny["context_chars"] <= 128
        responses["tiny_context"] = tiny

        status, invalid = post(
            base, payload | {"sources": [sources[0] | {"document_id": str(uuid4())}]}
        )
        assert status == 404, invalid

    with server(startup_timeout_seconds=60) as base:
        status, restarted = post(base, payload)
        assert status == 200, restarted
        assert restarted["context"] == normal["context"]
        assert restarted["request_id"] != normal["request_id"]
        quotes += check_evidence(base, restarted, allowed)
        responses["after_restart"] = restarted

    database = Database.for_local_cli(settings)
    try:
        receipts = []
        with database.sessions() as session:
            for response in responses.values():
                rows = session.scalars(
                    select(ModelCallRow).where(ModelCallRow.job_id == UUID(response["request_id"]))
                ).all()
                assert len(rows) == 1 and rows[0].status == "succeeded"
                assert rows[0].reported_tokens == response["model_input_tokens"]
                receipts.append(
                    {
                        "request_id": response["request_id"],
                        "tokens": rows[0].reported_tokens,
                        "amount_micro_cny": rows[0].amount_micro_cny,
                    }
                )
            rejected_id = UUID(invalid["error"]["context"]["request_id"])
            assert not session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id == rejected_id)
            ).all()
        assert sum(r["amount_micro_cny"] for r in receipts) <= micro_cny(
            settings.model_verification_budget_cny
        )
    finally:
        database.close()
    report = {
        "status": "verified",
        "responses": responses,
        "receipts": receipts,
        "real_embedding_requests": len(receipts),
        "remote_tokenization_requests": 0,
        "citations_verified": quotes,
        "invalid_scope_model_calls": 0,
        "application_restarted": True,
        "stable_context_after_restart": True,
        "answer_generated": False,
        "semantic_quality_benchmark": False,
    }
    save("lesson08-verification.json", report)
    print(json.dumps({key: value for key, value in report.items() if key != "responses"}))


if __name__ == "__main__":
    main()
