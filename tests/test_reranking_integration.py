"""Real stores and PostgreSQL ledger; ranking/model HTTP requests are non-billable doubles."""

import json
from dataclasses import replace
from decimal import Decimal
from uuid import uuid4

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_keyword_integration import keywords as keywords
from test_reranking import envelope
from test_retrieval_integration import QueryDouble, prepare
from test_retrieval_organizer import candidate
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.dashscope import make_profile
from app.embeddings.scope import model_budget_scope
from app.errors import APIError
from app.main import create_app
from app.reranking.dashscope import DashScopeReranker
from app.retrieval.models import IndexReference
from app.retrieval.service import RetrievalService


def ledger(environment, job):
    with environment.service.database.sessions() as session:
        rows = session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job)).all()
        return [
            {
                "status": r.status,
                "amount": r.amount_micro_cny,
                "tokens": r.reported_tokens,
                "details": r.details,
                "operation": r.operation,
            }
            for r in rows
        ]


@pytest.mark.parametrize("scenario", ["valid", "invalid_output", "timeout", "overrun"])
def test_durable_usage_and_invalid_output_are_independent(environment, scenario):
    database = environment.service.database
    job = uuid4()

    def handler(request):
        if scenario == "timeout":
            raise httpx2.ReadTimeout("fixture")
        body = envelope(scores=(0.8,), usage=8001 if scenario == "overrun" else 17)
        if scenario == "invalid_output":
            body["output"]["results"][0]["index"] = 4
        return httpx2.Response(200, json=body)

    service = DashScopeReranker(database, environment.settings, httpx2.MockTransport(handler))
    if scenario == "valid":
        service.rerank("虚构问题", [candidate("虚构文本")], job)
    else:
        with pytest.raises(APIError):
            service.rerank("虚构问题", [candidate("虚构文本")], job)
    rows = ledger(environment, job)
    assert len(rows) == 1
    row = rows[0]
    assert row["operation"] == "rerank" and row["details"]["output_valid"] == (scenario == "valid")
    if scenario in ("valid", "invalid_output"):
        assert row["status"] == "succeeded" and row["tokens"] == 17 and row["amount"] == 9
    else:
        assert row["status"] == "uncertain" and row["amount"] >= 4000
    assert "虚构文本" not in json.dumps(row["details"], ensure_ascii=False)


def test_embedding_and_reranking_share_job_budget_before_network(environment):
    s = environment.settings
    database = environment.service.database
    job = uuid4()
    budget = ModelBudget(database, Decimal("50"), Decimal(".01"), job)
    profile = make_profile(s.model_api_host, 1024)
    reserved = budget.reserve(profile, 8192, "embedding")
    settings = s.model_copy(update={"model_job_budget_cny": Decimal(".01")})
    service = DashScopeReranker(
        database, settings, httpx2.MockTransport(lambda r: pytest.fail("over budget"))
    )
    try:
        with pytest.raises(APIError) as exc:
            service.rerank("问题", [candidate("甲"), candidate("乙")], job)
        assert exc.value.code == "rerank_budget_exceeded" and len(ledger(environment, job)) == 1
    finally:
        budget.finish(reserved, None, settle=False)


def test_parent_budget_counts_uncertain_rerank_across_child_jobs(environment):
    service = DashScopeReranker(
        environment.service.database,
        environment.settings,
        httpx2.MockTransport(lambda r: (_ for _ in ()).throw(httpx2.ReadTimeout("fixture"))),
    )
    with model_budget_scope(uuid4(), Decimal(".006")):
        with pytest.raises(APIError) as first:
            service.rerank("问题", [candidate("甲")], uuid4())
        assert first.value.code == "rerank_transport"
        with pytest.raises(APIError) as second:
            service.rerank("问题", [candidate("乙")], uuid4())
        assert second.value.code == "rerank_budget_exceeded"


@pytest.mark.parametrize("mode,expected_calls", [("dense", 2), ("keyword", 1), ("hybrid", 2)])
def test_rank_all_candidates_before_final_top_k_and_preserve_sources(
    environment, vectors, vector_client, keywords, mode, expected_calls
):
    source, profile, items = prepare(vector_client, vectors)
    keywords.build(IndexReference(**source))
    query = QueryDouble(profile, items[0].vector)
    inputs = []

    def handler(req):
        docs = json.loads(req.content)["input"]["documents"]
        inputs.append(docs)
        return httpx2.Response(200, json=envelope([0.1] * (len(docs) - 1) + [0.99]))

    reranker = DashScopeReranker(
        environment.service.database, environment.settings, httpx2.MockTransport(handler)
    )
    retrieval = RetrievalService(
        vectors, query, environment.settings, keyword_service=keywords, reranker=reranker
    )
    with TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
            keyword_service=keywords,
        )
    ) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "材料说明",
                "sources": [source],
                "retrieval_mode": mode,
                "rerank": True,
                "candidate_k": 5,
                "top_k": 1,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["score_kind"] == "rerank" and body["model_requests"] == expected_calls
    assert len(inputs) == 1 and len(inputs[0]) > 1
    assert len(body["evidence"]) == 1 and body["evidence"][0]["text"] == inputs[0][-1]
    assert body["reranking"]["candidate_count"] >= body["reranking"]["document_count"]
    assert all(s["index_id"] == source["index_id"] for e in body["evidence"] for s in e["sources"])


@pytest.mark.parametrize(
    "scenario", ["scope", "unconfigured", "empty", "failure", "tampered_source"]
)
def test_preflight_empty_and_failure_paths_do_not_silently_deliver_other_strategy(
    environment, vectors, vector_client, keywords, scenario
):
    source, profile, items = prepare(vector_client, vectors)
    keywords.build(IndexReference(**source))
    query = QueryDouble(profile, items[0].vector)
    calls = []

    def handler(req):
        calls.append(req)
        if scenario == "failure":
            raise httpx2.ReadTimeout("fixture")
        n = len(json.loads(req.content)["input"]["documents"])
        return httpx2.Response(200, json=envelope([0.8] * n))

    reranker = DashScopeReranker(
        environment.service.database, environment.settings, httpx2.MockTransport(handler)
    )
    if scenario == "tampered_source":
        original = reranker.rerank

        def tamper(*args):
            result, receipt = original(*args)
            result[0] = replace(
                result[0], source=result[0].source.model_copy(update={"filename": "forged"})
            )
            return result, receipt

        reranker.rerank = tamper
    retrieval = RetrievalService(
        vectors,
        query,
        environment.settings,
        keyword_service=keywords,
        reranker=None if scenario == "unconfigured" else reranker,
    )
    scope = [source | {"document_id": str(uuid4())}] if scenario == "scope" else [source]
    with TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
            keyword_service=keywords,
        )
    ) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": uuid4().hex if scenario == "empty" else "材料说明",
                "sources": scope,
                "retrieval_mode": "keyword" if scenario == "empty" else "hybrid",
                "rerank": True,
            },
        )
    expected = {
        "scope": 404,
        "unconfigured": 503,
        "empty": 200,
        "failure": 503,
        "tampered_source": 503,
    }
    assert response.status_code == expected[scenario], response.text
    if scenario in ("scope", "unconfigured", "empty"):
        assert calls == [] and query.calls == []
    else:
        assert len(calls) == 1 and len(query.calls) == 1
    if scenario == "empty":
        assert response.json()["model_requests"] == 0
