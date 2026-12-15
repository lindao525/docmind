"""Multi-query retrieval keeps original intent, preflight boundaries and real stores."""

import json
from dataclasses import replace
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from test_keyword_integration import keywords as keywords
from test_retrieval_integration import QueryDouble, prepare
from test_retrieval_organizer import candidate
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import ModelCallRow
from app.main import create_app
from app.query_rewrite import DashScopeQueryRewriter
from app.retrieval.fusion import fuse_queries
from app.retrieval.models import IndexReference, RetrievalRequest
from app.retrieval.service import RetrievalService


def response(queries):
    return {
        "request_id": "query-strategy-fixture",
        "output": {
            "choices": [
                {
                    "message": {"role": "assistant", "content": json.dumps({"queries": queries})},
                    "finish_reason": "stop",
                }
            ]
        },
        "usage": {"input_tokens": 30, "output_tokens": 20},
    }


@pytest.mark.parametrize("mode,requests", [("dense", 4), ("hybrid", 4), ("keyword", 1)])
def test_query_views_preserve_original_source_scope_and_aggregate_receipts(
    environment, vectors, vector_client, keywords, mode, requests
):
    source, profile, items = prepare(vector_client, vectors)
    keywords.build(IndexReference(**source))
    query = QueryDouble(profile, items[0].vector)
    wire = []

    def handler(req):
        wire.append(json.loads(req.content))
        return httpx2.Response(200, json=response(["甲方材料说明", "乙方材料说明"]))

    rewriter = DashScopeQueryRewriter(
        environment.service.database, environment.settings, httpx2.MockTransport(handler)
    )
    retrieval = RetrievalService(
        vectors, query, environment.settings, keyword_service=keywords, query_rewriter=rewriter
    )
    with TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            keyword_service=keywords,
            retrieval_service=retrieval,
        )
    ) as client:
        result = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "材料说明",
                "sources": [source],
                "retrieval_mode": mode,
                "rewrite_query": True,
            },
        )
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["question"] == "材料说明" and body["sources"] == [source]
    assert body["score_kind"] == "query_rrf" and body["model_requests"] == requests
    assert body["policy"]["query_rrf_constant"] == environment.settings.hybrid_rrf_constant
    assert body["query_rewrite"]["model_requests"] == 1 and len(wire) == 1
    assert body["policy"]["query_variants"] == ["材料说明", "甲方材料说明", "乙方材料说明"]
    user = json.loads(wire[0]["input"]["messages"][1]["content"])
    assert user == {"question": "材料说明"}
    assert len(query.calls) == (0 if mode == "keyword" else 3)
    assert all(s["index_id"] == source["index_id"] for e in body["evidence"] for s in e["sources"])
    assert all("query_fusion" in next(iter(e["score_details"].values())) for e in body["evidence"])


@pytest.mark.parametrize(
    "failure", ["scope", "unconfigured", "invalid_numbers", "timeout", "unchanged"]
)
def test_preflight_and_explicit_rewrite_failure_contract(
    environment, vectors, vector_client, keywords, failure
):
    source, profile, items = prepare(vector_client, vectors)
    keywords.build(IndexReference(**source))
    query = QueryDouble(profile, items[0].vector)
    calls = []

    def handler(req):
        calls.append(req)
        if failure == "timeout":
            raise httpx2.ReadTimeout("fixture")
        return httpx2.Response(
            200, json=response([] if failure == "unchanged" else ["增加999项材料"])
        )

    rewriter = DashScopeQueryRewriter(
        environment.service.database, environment.settings, httpx2.MockTransport(handler)
    )
    retrieval = RetrievalService(
        vectors,
        query,
        environment.settings,
        keyword_service=keywords,
        query_rewriter=None if failure == "unconfigured" else rewriter,
    )
    with TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            keyword_service=keywords,
            retrieval_service=retrieval,
        )
    ) as client:
        result = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "材料说明",
                "sources": [source | {"document_id": str(uuid4())}]
                if failure == "scope"
                else [source],
                "retrieval_mode": "hybrid",
                "rewrite_query": True,
            },
        )
    expected = {
        "scope": 404,
        "unconfigured": 503,
        "invalid_numbers": 503,
        "timeout": 503,
        "unchanged": 200,
    }
    assert result.status_code == expected[failure], result.text
    if failure in ("scope", "unconfigured"):
        assert calls == query.calls == []
    elif failure == "unchanged":
        body = result.json()
        assert body["question"] == "材料说明" and body["score_kind"] == "rrf"
        assert body["policy"]["query_variants"] == ["材料说明"] and body["model_requests"] == 2
    else:
        assert len(calls) == 1 and query.calls == []
        job = UUID(result.json()["error"]["context"]["request_id"])
        with environment.service.database.sessions() as session:
            rows = session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job)).all()
            assert len(rows) == 1
            assert rows[0].status == ("uncertain" if failure == "timeout" else "succeeded")


def test_query_fusion_uses_ranks_and_preserves_every_view_branch():
    a, b = candidate("甲", 0.9), candidate("乙", 0.8)
    result = fuse_queries([[a, b], [replace(b, score=50)]])
    assert result[0].chunk.id == b.chunk.id
    details = result[0].score_details[str(b.chunk.id)]["query_fusion"]
    assert set(details) == {"Q0", "Q1"} and details["Q0"]["rank"] == 2
    assert result[0].score == 1 / 62 + 1 / 61


def test_query_fusion_rejects_duplicate_or_changed_source():
    item = candidate("甲")
    with pytest.raises(ValueError):
        fuse_queries([[item, item], [item]])
    forged = replace(item, source=item.source.model_copy(update={"filename": "forged"}))
    with pytest.raises(ValueError):
        fuse_queries([[item], [forged]])


@pytest.mark.parametrize(
    "updates", [{"rewrite_query": "true"}, {"rewrite_query": True, "min_score": 0.5}]
)
def test_rewrite_is_explicit_and_no_cosine_threshold_reinterpretation(updates):
    with pytest.raises(ValidationError):
        RetrievalRequest(
            question="问题",
            sources=[{"document_id": uuid4(), "chunk_set_id": uuid4(), "index_id": uuid4()}],
            **updates,
        )
