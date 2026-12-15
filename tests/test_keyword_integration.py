"""Real OpenSearch/PostgreSQL/S3/Qdrant; only query embeddings are explicit doubles."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from test_retrieval_integration import QueryDouble, prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import KeywordIndexRow
from app.errors import APIError
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.main import create_app
from app.retrieval.models import IndexReference
from app.retrieval.service import RetrievalService


@pytest.fixture(scope="module")
def keywords(environment, vectors):
    settings = environment.settings.model_copy(
        update={"opensearch_index_prefix": "docmind_test_" + uuid4().hex[:16]}
    )
    service = KeywordIndexService(vectors, OpenSearchStore(settings))
    service.check()
    try:
        yield service
    finally:
        assert service.store.index_name.startswith("docmind_test_")
        service.store.request("DELETE", service.store.index_name, allow_missing=True)
        service.close()


def client_for(environment, vectors, keywords, query):
    retrieval = RetrievalService(vectors, query, environment.settings, keyword_service=keywords)
    return TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
            keyword_service=keywords,
        )
    )


@pytest.mark.parametrize("mode,model_calls,kind", [("keyword", 0, "bm25"), ("hybrid", 1, "rrf")])
def test_real_branch_routing_and_rank_details(
    environment, vectors, vector_client, keywords, mode, model_calls, kind
):
    source, profile, items = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    first = keywords.build(ref)
    second = keywords.build(ref)
    assert first.id == second.id and first.state == "ready"
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "甲方材料说明", "sources": [source], "retrieval_mode": mode},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["evidence"] and body["score_kind"] == kind
    assert len(query.calls) == body["model_requests"] == model_calls
    assert all(e["score_details"] for e in body["evidence"])
    if mode == "hybrid":
        assert all(0 < e["score"] <= 2 / 61 for e in body["evidence"])


@pytest.mark.parametrize("mode", ["keyword", "hybrid"])
def test_missing_keyword_publication_prevents_model_calls(
    environment, vectors, vector_client, keywords, mode
):
    source, profile, items = prepare(vector_client, vectors)
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料", "sources": [source], "retrieval_mode": mode},
        )
    assert response.status_code == 409 and query.calls == []


@pytest.mark.parametrize("corruption", ["missing", "wrong_text"])
def test_missing_or_changed_remote_text_is_rejected_and_repaired_without_models(
    environment, vectors, vector_client, keywords, corruption
):
    source, profile, items = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    keywords.build(ref)
    document = keywords._manifest(ref)[2][0]
    path = keywords.store.index_name + "/_doc/" + document["point_id"] + "?refresh=wait_for"
    if corruption == "missing":
        keywords.store.request("DELETE", path)
    else:
        keywords.store.request("PUT", path, {**document, "text": "corrupted"})
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料", "sources": [source], "retrieval_mode": "hybrid"},
        )
    assert response.status_code == 409 and query.calls == []
    assert keywords.build(ref).state == "ready"
    assert keywords.search("材料", [ref], 5)


def test_partial_publication_is_not_queryable_and_replays_from_pg(
    environment, vectors, vector_client, keywords, monkeypatch
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    original = keywords.store.upsert
    with monkeypatch.context() as patch:

        def fail(documents):
            original(documents[:1])
            raise APIError(503, "fixture_partial", "Partial write fixture")

        patch.setattr(keywords.store, "upsert", fail)
        with pytest.raises(APIError):
            keywords.build(ref)
    identifier = keywords._manifest(ref)[0]
    with keywords.database.sessions() as session:
        assert session.get(KeywordIndexRow, identifier).state == "failed"
    with pytest.raises(APIError, match="尚未发布"):
        keywords.preflight([ref])
    assert keywords.build(ref).state == "ready"


def test_concurrent_identical_builders_are_idempotent(
    environment, vectors, vector_client, keywords
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: keywords.build(ref), range(2)))
    assert results[0].id == results[1].id
    keywords.preflight([ref])


@pytest.mark.parametrize("failure_stage,expected_calls", [("preflight", 0), ("search", 1)])
def test_backend_failure_is_not_silent_dense_fallback(
    environment, vectors, vector_client, keywords, monkeypatch, failure_stage, expected_calls
):
    source, profile, items = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    keywords.build(ref)

    def fail(*a, **kw):
        raise APIError(503, "keyword_store_unavailable", "Unavailable fixture")

    monkeypatch.setattr(
        keywords.store, "verify_documents" if failure_stage == "preflight" else "query", fail
    )
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料", "sources": [source], "retrieval_mode": "hybrid"},
        )
        assert response.status_code == 503 and "evidence" not in response.json()
        assert len(query.calls) == expected_calls
        dense = client.post(
            "/api/v1/retrieval/search", json={"question": "材料", "sources": [source]}
        )
        assert dense.status_code == 200


def test_keyword_query_does_not_need_a_live_qdrant_audit(
    environment, vectors, vector_client, keywords, monkeypatch
):
    source, profile, items = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    keywords.build(ref)

    def fail(*a):
        raise APIError(503, "vector_store_unavailable", "Qdrant unavailable fixture")

    monkeypatch.setattr(vectors, "_verify", fail)
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料", "sources": [source], "retrieval_mode": "keyword"},
        )
    assert response.status_code == 200, response.text
    assert query.calls == []


def test_foreign_keyword_hit_is_rejected(
    environment, vectors, vector_client, keywords, monkeypatch
):
    first, profile, items = prepare(vector_client, vectors)
    second, _, _ = prepare(vector_client, vectors)
    a, b = IndexReference(**first), IndexReference(**second)
    keywords.build(a)
    keywords.build(b)
    foreign = keywords._manifest(b)[2][0]
    monkeypatch.setattr(
        keywords.store,
        "query",
        lambda *a: [{"_id": foreign["point_id"], "_score": 3, "_source": foreign}],
    )
    query = QueryDouble(profile, items[0].vector)
    with client_for(environment, vectors, keywords, query) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料", "sources": [first], "retrieval_mode": "keyword"},
        )
    assert response.status_code == 409 and query.calls == []
