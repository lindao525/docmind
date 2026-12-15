"""HTTP shape and failure tests use an explicit transport double, not TLS evidence."""

import json
import ssl
from uuid import UUID

import httpx2
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import APIError
from app.keywords.opensearch import ANALYSIS, PROPERTIES, SCHEMA_SHA, OpenSearchStore
from app.retrieval.models import IndexReference


def store(monkeypatch, handler):
    context = ssl.create_default_context()
    monkeypatch.setattr("app.keywords.opensearch.ssl.create_default_context", lambda **kw: context)
    settings = Settings(_env_file=None, opensearch_password=SecretStr("fixture-only-secret"))
    return OpenSearchStore(settings, httpx2.MockTransport(handler))


def definition(name):
    return {
        name: {
            "mappings": {
                "dynamic": "strict",
                "_meta": {"schema_sha256": SCHEMA_SHA},
                "properties": PROPERTIES,
            },
            "settings": {
                "index": {
                    "analysis": ANALYSIS,
                    "number_of_shards": "1",
                    "number_of_replicas": "0",
                    "similarity": {"docmind_bm25": {"type": "BM25", "k1": "1.2", "b": "0.75"}},
                }
            },
        }
    }


def test_query_is_data_with_exact_three_part_scope_not_user_dsl(monkeypatch):
    requests = []
    ref = IndexReference(document_id=UUID(int=1), chunk_set_id=UUID(int=2), index_id=UUID(int=3))
    question = 'OPS \\" } OR *'

    def handle(request):
        requests.append(request)
        body = json.loads(request.content)
        assert body["query"]["bool"]["must"][0]["multi_match"]["query"] == question
        terms = body["query"]["bool"]["filter"][0]["bool"]["should"][0]["bool"]["filter"]
        assert terms == [
            {"term": {key: str(getattr(ref, key))}}
            for key in ("index_id", "document_id", "chunk_set_id")
        ]
        assert "allow_partial_search_results=false" in str(request.url)
        assert body["timeout"] == "5s" and body["size"] == 5
        return httpx2.Response(
            200, json={"timed_out": False, "_shards": {"failed": 0}, "hits": {"hits": []}}
        )

    client = store(monkeypatch, handle)
    try:
        assert client.query(question, [ref], 5) == [] and len(requests) == 1
    finally:
        client.close()


@pytest.mark.parametrize("status", [301, 400, 401, 403, 429, 500])
def test_failures_are_not_retried_redirected_or_echoed(monkeypatch, status):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx2.Response(
            status,
            json={"error": "fixture-only-secret source text"},
            headers={"Location": "https://other.invalid"},
        )

    client = store(monkeypatch, handle)
    try:
        with pytest.raises(APIError) as exc:
            client.check()
        assert len(calls) == 1 and "fixture-only-secret" not in str(exc.value)
    finally:
        client.close()


@pytest.mark.parametrize("case", ["timed_out", "failed_shard", "missing_hits"])
def test_partial_or_malformed_search_is_not_an_empty_success(monkeypatch, case):
    body = {"timed_out": False, "_shards": {"failed": 0}, "hits": {"hits": []}}
    if case == "timed_out":
        body["timed_out"] = True
    if case == "failed_shard":
        body["_shards"]["failed"] = 1
    if case == "missing_hits":
        body.pop("hits")
    client = store(monkeypatch, lambda r: httpx2.Response(200, json=body))
    try:
        with pytest.raises(APIError):
            client.query("question", [], 5)
    finally:
        client.close()


def test_existing_wrong_mapping_is_preserved_and_rejected(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request.method)
        return httpx2.Response(200, json={client.index_name: {"mappings": {}, "settings": {}}})

    client = store(monkeypatch, handle)
    try:
        with pytest.raises(APIError, match="结构"):
            client.ensure_index(create=True)
        assert calls == ["GET"]
    finally:
        client.close()


def test_concurrent_index_creation_ack_is_checked_again(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request.method)
        if len(calls) == 1:
            return httpx2.Response(404, json={})
        if request.method == "PUT":
            return httpx2.Response(
                400, json={"error": {"type": "resource_already_exists_exception"}}
            )
        return httpx2.Response(200, json=definition(client.index_name))

    client = store(monkeypatch, handle)
    try:
        client.ensure_index(create=True)
        assert calls == ["GET", "PUT", "GET"]
    finally:
        client.close()


def test_partial_bulk_is_not_published(monkeypatch):
    client = store(monkeypatch, lambda r: httpx2.Response(200, json={"errors": True, "items": []}))
    try:
        with pytest.raises(APIError, match="批量"):
            client.upsert([{"point_id": "one", "text": "sample"}])
    finally:
        client.close()
