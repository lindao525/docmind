"""Run the published fictional smoke set and read back each delivered quote over HTTP."""

import json
import time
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
    started = time.perf_counter()
    try:
        with urlopen(request, timeout=240) as response:
            return response.status, json.load(response), round(time.perf_counter() - started, 3)
    except HTTPError as error:
        return error.code, json.load(error), round(time.perf_counter() - started, 3)


def verify_quotes(base, response):
    count = 0
    for claim in response["claims"]:
        for anchor in claim["anchors"]:
            assert anchor["locations"]
            for location in anchor["locations"]:
                result = json.loads(read(base, location["readback_url"]))
                assert result["text"] == anchor["text"]
                assert result["text_sha256"] == anchor["text_sha256"]
                assert result["chunk_text_sha256"] == anchor["chunk_text_sha256"]
                assert location in result["locations"]
                snapshot = json.loads(read(base, location["source_url"]))
                text = snapshot["sections"][location["section_index"] - 1]["text"]
                assert text[location["start_char"] : location["end_char"]] == location["text"]
                count += 1
    return count


def main():
    settings = Settings()
    assert settings.generation_enabled
    fixture_bytes = (ROOT / "examples/baseline-smoke.json").read_bytes()
    fixture = json.loads(fixture_bytes)
    assert fixture["data_scope"] == "fictional-demo-only"
    # Three nonempty fixture cases and one repeated after restart: at most eight generation calls.
    planned = 8 * generation_cost(INPUT_RESERVATION, settings.generation_max_output_tokens)
    planned += 5 * embedding_cost(8192)
    assert planned <= micro_cny(settings.model_verification_budget_cny)
    prior = json.loads((ROOT / "data/lesson07-verification.json").read_text(encoding="utf-8"))
    assert prior["status"] == "verified"
    sources = {
        label: {k: prior["cases"][i][k] for k in ("document_id", "chunk_set_id", "index_id")}
        for label, i in [("markdown", 0), ("pdf", 1)]
    }
    report = {
        "status": "running",
        "fixture_version": fixture["version"],
        "planned_reservation_micro_cny": planned,
        "cases": {},
        "evidence_support_benchmark": False,
        "remote_tokenization_requests": 0,
    }
    import hashlib

    report["fixture_sha256"] = hashlib.sha256(fixture_bytes).hexdigest()
    save("lesson10-verification.json", report)
    total_quotes, quote_readbacks = 0, 0

    def run_case(base, case, key):
        nonlocal total_quotes, quote_readbacks
        source = sources[case["source"]]
        payload = {
            "question": case["question"],
            "sources": [source],
            "candidate_k": 5,
            "top_k": 5,
            "max_context_chars": case.get("max_context_chars", 6000),
        }
        status, body, seconds = post(base, payload)
        report["cases"][key] = {"http_status": status, "elapsed_seconds": seconds, "response": body}
        save("lesson10-verification.json", report)
        assert status == 200, {"case": key, "response": body}
        assert body["status"] == case["expected_status"], {
            "case": key,
            "reason": body.get("reason"),
        }
        assert all(term in body["answer"] for term in case["answer_terms"]), key
        assert all(term not in body["answer"] for term in case["forbidden_terms"]), key
        total_quotes += check_evidence(
            base,
            body["retrieval"],
            {tuple(source[k] for k in ("document_id", "chunk_set_id", "index_id"))},
        )
        if body["status"] == "answered":
            assert body["claims"] and body["verification"]
            quote_readbacks += verify_quotes(base, body)
        else:
            assert body["claims"] == body["citations"] == []
            assert not any(c.isdigit() for c in body["answer"])
        return body

    with server(startup_timeout_seconds=60) as base:
        for case in fixture["cases"]:
            run_case(base, case, case["id"])
        bad = sources["markdown"] | {"document_id": str(uuid4())}
        status, invalid, _ = post(base, {"question": "住宿上限？", "sources": [bad]})
        assert status == 404
    with server(startup_timeout_seconds=60) as base:
        run_case(base, fixture["cases"][0], "after_restart")

    database = Database.for_local_cli(settings)
    receipts = []
    try:
        with database.sessions() as session:
            for key, case in report["cases"].items():
                body = case["response"]
                rows = session.scalars(
                    select(ModelCallRow).where(ModelCallRow.job_id == UUID(body["request_id"]))
                ).all()
                expected = (
                    1 + int(body["generation"] is not None) + int(body["verification"] is not None)
                )
                assert len(rows) == expected and all(row.status == "succeeded" for row in rows)
                for row in rows:
                    receipts.append(
                        {
                            "case": key,
                            "call_id": str(row.id),
                            "operation": row.operation,
                            "reported_tokens": row.reported_tokens,
                            "amount_micro_cny": row.amount_micro_cny,
                            "details": row.details,
                        }
                    )
                if body["generation"]:
                    draft = next(
                        r for r in rows if str(r.id) == body["generation"]["model_call_id"]
                    )
                    assert draft.details["delivery_decision"] == (
                        "delivered" if body["status"] == "answered" else body["reason"]
                    )
            invalid_id = UUID(invalid["error"]["context"]["request_id"])
            assert not session.scalars(
                select(ModelCallRow).where(ModelCallRow.job_id == invalid_id)
            ).all()
    finally:
        database.close()
    amount = sum(r["amount_micro_cny"] for r in receipts)
    assert amount <= micro_cny(settings.model_verification_budget_cny)
    report.update(
        status="verified",
        receipts=receipts,
        estimated_micro_cny=amount,
        original_citations_verified=total_quotes,
        quote_location_readbacks=quote_readbacks,
        application_restarted=True,
        invalid_scope_model_calls=0,
        real_embedding_requests=sum(r["operation"] == "embedding" for r in receipts),
        real_generation_requests=sum(
            r["details"].get("prompt_version") == "grounded-answer-v2" for r in receipts
        ),
        real_support_requests=sum(
            r["details"].get("prompt_version") == "support-check-v1" for r in receipts
        ),
    )
    save("lesson10-verification.json", report)
    lines = [
        "# DocMind 第十课固定冒烟演示结果",
        "",
        "数据均为虚构；这是公开开发样本，不是保留集评测。",
        "",
    ]
    for key, case in report["cases"].items():
        body = case["response"]
        lines.extend(
            [
                f"## {key}",
                "",
                body["answer"],
                "",
                f"状态：{body['status']}；原因：{body['reason']}。",
                "",
            ]
        )
        for claim in body["claims"]:
            for anchor in claim["anchors"]:
                lines.extend([f"引用片段：{anchor['text']}", ""])
                for location in anchor["locations"]:
                    lines.extend(
                        [
                            f"来源：{location['filename']}，第 {location['section_index']} 单元，"
                            f"原文字符 [{location['start_char']}, {location['end_char']})。",
                            "",
                            f"引用读取 API：`{location['readback_url']}`",
                            "",
                        ]
                    )
    (ROOT / "data/lesson10-demo.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("cases", "receipts")}))


if __name__ == "__main__":
    main()
