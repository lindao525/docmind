"""Real storage with an explicit model double; no cloud model calls in pytest."""

import hashlib
from contextlib import contextmanager
from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_vector_storage import environment as environment
from test_vector_storage import manifest
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import ChunkRow, VectorIndexRow, VectorPointRow
from app.embeddings.contracts import EmbeddedItem, EmbeddingError, EmbeddingResult
from app.errors import APIError
from app.main import create_app
from app.retrieval.service import RetrievalService


class QueryDouble:
    def __init__(self, profile, vector):
        self.profile, self.vector = profile, vector
        self.calls, self.failure = [], None

    def embed(self, question, request_id):
        self.calls.append((question, request_id))
        if self.failure:
            raise self.failure
        return EmbeddingResult(
            self.profile.fingerprint,
            "query",
            (EmbeddedItem("query", hashlib.sha256(question.encode()).hexdigest(), self.vector),),
            8192,
            3,
            1,
        )


def prepare(client, vectors):
    did, sid, profile, items = manifest(client, vectors)
    index = vectors.build(did, sid, profile, items).index
    return (
        {"document_id": str(did), "chunk_set_id": str(sid), "index_id": str(index.id)},
        profile,
        items,
    )


@contextmanager
def retrieval_client(environment, vectors, embedder, **overrides):
    settings = environment.settings.model_copy(update=overrides)
    retrieval = RetrievalService(vectors, embedder, settings)
    with TestClient(
        create_app(
            settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
        )
    ) as client:
        yield client, retrieval


def test_multiple_documents_embed_once_and_keep_deduplicated_provenance(
    environment, vectors, vector_client
):
    first, profile, items = prepare(vector_client, vectors)
    second, _, _ = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": " 材料说明？ ",
                "sources": [first, second],
                "max_context_chars": 10000,
            },
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert len(embedder.calls) == 1 and embedder.calls[0][0] == "材料说明？"
    assert body["model_requests"] == 1 and body["stats"]["exact_duplicates"] > 0
    assert body["status"] == "evidence" and body["context_chars"] == len(body["context"])
    assert all(
        {str(s["document_id"]) for s in e["sources"]}
        == {first["document_id"], second["document_id"]}
        for e in body["evidence"]
    )


@pytest.mark.parametrize(
    "failure", ["unknown", "wrong_document", "not_ready", "wrong_profile", "missing_point"]
)
def test_source_preflight_prevents_paid_calls(environment, vectors, vector_client, failure):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    if failure == "unknown":
        source["index_id"] = str(uuid4())
    elif failure == "wrong_document":
        source["document_id"] = str(uuid4())
    elif failure == "wrong_profile":
        embedder.profile = profile.model_copy(update={"revision": "other"})
    elif failure == "not_ready":
        with vectors.database.sessions.begin() as session:
            session.get(VectorIndexRow, UUID(source["index_id"])).state = "building"
    else:
        with vectors.database.sessions() as session:
            row = session.get(VectorIndexRow, UUID(source["index_id"]))
            point = session.scalar(select(VectorPointRow).where(VectorPointRow.index_id == row.id))
            vectors.store._request(
                "POST",
                f"collections/{row.collection}/points/delete?wait=true",
                {"points": [str(point.id)]},
            )
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
        )
    assert response.status_code in (404, 409), response.text
    assert embedder.calls == []


@pytest.mark.parametrize(
    "limits", [{"retrieval_max_candidates": 1}, {"retrieval_max_index_points": 1}]
)
def test_resource_budgets_are_checked_before_model_calls(
    environment, vectors, vector_client, limits
):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    with retrieval_client(environment, vectors, embedder, **limits) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
        )
    assert response.status_code == 422 and embedder.calls == []


@pytest.mark.parametrize(
    "code,status", [("input_too_long", 422), ("budget_exceeded", 429), ("provider_transport", 503)]
)
def test_model_failures_release_slots_without_partial_results(
    environment, vectors, vector_client, code, status
):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    embedder.failure = EmbeddingError(code, "private upstream detail")
    with retrieval_client(environment, vectors, embedder, retrieval_max_parallel=1) as (
        client,
        service,
    ):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
        )
        assert response.status_code == status and "private upstream" not in response.text
        assert "evidence" not in response.json()
        assert service.slots.acquire(blocking=False)
        service.slots.release()


def test_busy_request_makes_no_model_call(environment, vectors, vector_client):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    with retrieval_client(environment, vectors, embedder, retrieval_max_parallel=1) as (
        client,
        service,
    ):
        service.slots.acquire()
        try:
            response = client.post(
                "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
            )
        finally:
            service.slots.release()
    assert response.status_code == 503 and response.json()["error"]["code"] == "retrieval_busy"
    assert embedder.calls == []


def test_later_index_failure_does_not_return_earlier_candidates(
    environment, vectors, vector_client, monkeypatch
):
    first, profile, items = prepare(vector_client, vectors)
    second, _, _ = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    original = vectors.query

    def fail_later(document_id, *args):
        if str(document_id) == second["document_id"]:
            raise APIError(503, "vector_store_unavailable", "索引暂不可用。")
        return original(document_id, *args)

    monkeypatch.setattr(vectors, "query", fail_later)
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [first, second]}
        )
    assert response.status_code == 503 and "evidence" not in response.json()
    assert len(embedder.calls) == 1 and "request_id" in response.json()["error"]["context"]


def test_corrupt_citation_cannot_become_evidence(environment, vectors, vector_client):
    source, profile, items = prepare(vector_client, vectors)
    with vectors.database.sessions.begin() as session:
        chunk = session.get(ChunkRow, UUID(items[0].key))
        citations = [dict(c) for c in chunk.citations]
        citations[0]["start_char"] += 1
        chunk.citations = citations
    embedder = QueryDouble(profile, items[0].vector)
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
        )
    assert (
        response.status_code == 409
        and response.json()["error"]["code"] == "retrieval_source_invalid"
    )


def test_tiny_context_budget_is_explicit_not_a_truncated_answer(
    environment, vectors, vector_client
):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search",
            json={"question": "材料？", "sources": [source], "max_context_chars": 128},
        )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["status"] == "context_budget_exhausted" and body["evidence"] == []
    assert body["context_chars"] <= 128 and body["stats"]["budget_excluded"] > 0


@pytest.mark.parametrize("field", ["purpose", "profile", "text_hash"])
def test_wrong_question_embedding_identity_never_reaches_search(
    environment, vectors, vector_client, monkeypatch, field
):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    original = embedder.embed

    def incorrect(question, request_id):
        result = original(question, request_id)
        if field == "purpose":
            return replace(result, purpose="document")
        if field == "profile":
            return replace(result, profile_fingerprint="0" * 64)
        return replace(result, items=(replace(result.items[0], text_sha256="0" * 64),))

    def unexpected(*args):
        raise AssertionError("Incorrect question embeddings must not reach search")

    monkeypatch.setattr(embedder, "embed", incorrect)
    monkeypatch.setattr(vectors, "query", unexpected)
    with retrieval_client(environment, vectors, embedder) as (client, _):
        response = client.post(
            "/api/v1/retrieval/search", json={"question": "材料？", "sources": [source]}
        )
    assert (
        response.status_code == 503
        and response.json()["error"]["code"] == "query_embedding_invalid"
    )
