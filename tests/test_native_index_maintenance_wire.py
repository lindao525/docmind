"""Bounded native maintenance HTTP contracts; doubles are not live service evidence."""

import json
import ssl
from uuid import UUID

import httpx2
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.errors import APIError
from app.keywords.opensearch import OpenSearchStore
from app.vectors.qdrant import QdrantStore

VECTOR_SCOPE = {
    "index_id": str(UUID(int=1)),
    "document_id": str(UUID(int=2)),
    "chunk_set_id": str(UUID(int=3)),
    "profile_sha256": "a" * 64,
}
KEYWORD_SCOPE = {key: value for key, value in VECTOR_SCOPE.items() if key != "profile_sha256"} | {
    "schema_sha256": "b" * 64
}


def vector_store(handler):
    return QdrantStore("http://127.0.0.1:16333", "fixture-key", httpx2.MockTransport(handler))


def keyword_store(monkeypatch, handler):
    context = ssl.create_default_context()
    monkeypatch.setattr("app.keywords.opensearch.ssl.create_default_context", lambda **kw: context)
    settings = Settings(_env_file=None, opensearch_password=SecretStr("fixture-secret"))
    return OpenSearchStore(settings, httpx2.MockTransport(handler))


def qresponse(result):
    return httpx2.Response(200, json={"status": "ok", "result": result})


def point(identifier):
    return {"id": identifier, "payload": VECTOR_SCOPE, "vector": [0.6, 0.8]}


def search_page(hits):
    return {
        "_scroll_id": "fixture-scroll",
        "timed_out": False,
        "_shards": {"total": 1, "successful": 1, "failed": 0},
        "hits": {"hits": hits},
    }


def hit(store, identifier):
    return {
        "_id": identifier,
        "_index": store.index_name,
        "_source": KEYWORD_SCOPE | {"point_id": identifier},
        "sort": [identifier],
    }


def test_qdrant_scroll_preserves_native_ids_vectors_and_exact_scope():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append(body)
        assert request.method == "POST" and request.url.path.endswith("/points/scroll")
        assert body["filter"] == QdrantStore.scope(VECTOR_SCOPE)
        assert body["with_payload"] is True and body["with_vector"] is True
        assert body["limit"] <= 64
        if len(requests) == 1:
            assert "offset" not in body
            return qresponse({"points": [point(1)], "next_page_offset": 1})
        assert body["offset"] == 1
        return qresponse({"points": [point(2)], "next_page_offset": None})

    store = vector_store(handle)
    try:
        assert store.scan("fixture_collection", VECTOR_SCOPE) == [point(1), point(2)]
        assert len(requests) == 2
    finally:
        store.close()


@pytest.mark.parametrize("case", ["repeated_id", "repeated_offset", "empty_offset", "bad_page"])
def test_qdrant_scroll_rejects_malformed_or_nonprogressing_pages(case):
    calls = []

    def handle(request):
        calls.append(request)
        if case == "bad_page":
            return qresponse({"points": {}, "next_page_offset": None})
        if case == "empty_offset":
            return qresponse({"points": [], "next_page_offset": 1})
        identifier = 1 if case == "repeated_id" else len(calls)
        return qresponse({"points": [point(identifier)], "next_page_offset": 1})

    store = vector_store(handle)
    try:
        with pytest.raises(APIError) as exc:
            store.scan("fixture_collection", VECTOR_SCOPE)
        assert exc.value.code == "vector_response_invalid" and len(calls) <= 2
    finally:
        store.close()


def test_qdrant_scan_limit_is_failure_instead_of_truncated_success():
    store = vector_store(
        lambda request: qresponse({"points": [point(1), point(2)], "next_page_offset": None})
    )
    try:
        with pytest.raises(APIError) as exc:
            store.scan("fixture_collection", VECTOR_SCOPE, max_points=1)
        assert exc.value.code == "vector_scan_limit"
    finally:
        store.close()


def test_qdrant_delete_ids_are_atomic_and_scope_cannot_be_omitted():
    calls = []

    def handle(request):
        calls.append(request)
        assert request.method == "POST" and request.url.path.endswith("/points/delete")
        assert request.url.params["wait"] == "true"
        assert json.loads(request.content) == {
            "filter": {"must": QdrantStore.scope(VECTOR_SCOPE)["must"] + [{"has_id": [7]}]}
        }
        return qresponse({"status": "completed", "operation_id": 1})

    store = vector_store(handle)
    try:
        assert store.delete_scope("fixture_collection", VECTOR_SCOPE, ids=[7])["absent"] is False
        for invalid in ({}, {"index_id": "one"}, VECTOR_SCOPE | {"document_id": ""}):
            with pytest.raises(ValueError):
                store.delete_scope("fixture_collection", invalid)
        with pytest.raises(ValueError):
            store.delete_scope("fixture_collection", VECTOR_SCOPE, ids=[])
        assert len(calls) == 1
    finally:
        store.close()


@pytest.mark.parametrize("ack", [{}, {"status": "acknowledged"}, {"status": "completedx"}])
def test_qdrant_incomplete_delete_ack_is_failure(ack):
    store = vector_store(lambda request: qresponse(ack))
    try:
        with pytest.raises(APIError) as exc:
            store.delete_scope("fixture_collection", VECTOR_SCOPE)
        assert exc.value.code == "vector_delete_unconfirmed"
    finally:
        store.close()


def test_qdrant_missing_collection_scan_delete_and_retrieve_do_not_create():
    methods = []

    def handle(request):
        methods.append(request.method)
        return httpx2.Response(404, json={})

    store = vector_store(handle)
    try:
        assert store.scan("fixture_collection", VECTOR_SCOPE) == []
        assert store.retrieve("fixture_collection", [1]) == []
        assert store.delete_scope("fixture_collection", VECTOR_SCOPE)["absent"] is True
        with pytest.raises(APIError):
            store.count("fixture_collection", VECTOR_SCOPE)
        assert methods == ["POST"] * 4
    finally:
        store.close()


def test_keyword_scan_uses_exact_historical_namespace_and_native_scroll(monkeypatch):
    calls = []
    cleared = []

    def handle(request):
        body = json.loads(request.content)
        if request.method == "DELETE":
            cleared.append(body)
            assert request.url.path == "/_search/scroll"
            return httpx2.Response(200, json={"succeeded": True, "num_freed": 1})
        calls.append(body)
        if len(calls) == 1:
            assert request.url.path == "/historical_namespace_123/_search"
            assert request.url.params["allow_partial_search_results"] == "false"
            assert request.url.params["scroll"] == "1m"
            assert body["query"] == {
                "bool": {"filter": [{"term": {key: value}} for key, value in KEYWORD_SCOPE.items()]}
            }
            assert body["sort"] == ["_doc"] and "search_after" not in body
            return httpx2.Response(
                200, json=search_page([hit(view, f"{number:04d}") for number in range(128)])
            )
        assert request.url.path == "/_search/scroll"
        if len(calls) == 2:
            assert body == {"scroll": "1m", "scroll_id": "fixture-scroll"}
            return httpx2.Response(
                200, json=search_page([hit(view, "0128")]) | {"_scroll_id": "updated-scroll"}
            )
        assert body == {"scroll": "1m", "scroll_id": "updated-scroll"}
        return httpx2.Response(200, json=search_page([]) | {"_scroll_id": "final-scroll"})

    owner = keyword_store(monkeypatch, handle)
    view = owner.for_index("historical_namespace_123")
    try:
        assert view.client is owner.client
        view.close()
        result = view.scan_scope(KEYWORD_SCOPE)
        assert len(result) == 129 and result[-1]["_id"] == "0128" and len(calls) == 3
        assert cleared == [{"scroll_id": ["final-scroll"]}]
        assert owner.index_name != view.index_name
    finally:
        owner.close()


@pytest.mark.parametrize(
    "case", ["timeout", "shards", "repeated", "namespace", "missing_scroll", "all_scroll"]
)
def test_keyword_scan_rejects_partial_or_ambiguous_results(monkeypatch, case):
    def handle(request):
        if request.method == "DELETE":
            return httpx2.Response(200, json={"succeeded": True, "num_freed": 1})
        one = hit(store, "one")
        result = search_page([one])
        if case == "timeout":
            result["timed_out"] = True
        elif case == "shards":
            result["_shards"]["successful"] = 0
        elif case == "repeated":
            result["hits"]["hits"].append(one)
        elif case == "namespace":
            one["_index"] = "different_namespace"
        elif case == "all_scroll":
            result["_scroll_id"] = "_all"
        else:
            del result["_scroll_id"]
        return httpx2.Response(200, json=result)

    store = keyword_store(monkeypatch, handle)
    try:
        with pytest.raises(APIError):
            store.scan_scope(KEYWORD_SCOPE)
    finally:
        store.close()


def test_keyword_delete_combines_ids_with_all_ownership_terms(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        assert request.method == "POST" and request.url.path.endswith("/_delete_by_query")
        assert dict(request.url.params) == {
            "refresh": "true",
            "wait_for_completion": "true",
            "conflicts": "abort",
        }
        filters = json.loads(request.content)["query"]["bool"]["filter"]
        assert filters == [{"term": {key: value}} for key, value in KEYWORD_SCOPE.items()] + [
            {"ids": {"values": ["one"]}}
        ]
        return httpx2.Response(
            200,
            json={
                "timed_out": False,
                "failures": [],
                "version_conflicts": 0,
                "total": 1,
                "deleted": 1,
            },
        )

    store = keyword_store(monkeypatch, handle)
    try:
        assert store.delete_scope(KEYWORD_SCOPE, ids=["one"])["deleted"] == 1
        for scope in ({}, {"index_id": "one"}, KEYWORD_SCOPE | {"schema_sha256": ""}):
            with pytest.raises(ValueError):
                store.delete_scope(scope)
        with pytest.raises(ValueError):
            store.delete_scope(KEYWORD_SCOPE, ids=[])
        assert len(calls) == 1
    finally:
        store.close()


@pytest.mark.parametrize(
    "change",
    [
        {"timed_out": True},
        {"failures": [{}]},
        {"version_conflicts": 1},
        {"total": 2},
        {"deleted": True},
        {"task": "unfinished", "total": None},
    ],
)
def test_keyword_partial_delete_ack_is_failure(monkeypatch, change):
    ack = {
        "timed_out": False,
        "failures": [],
        "version_conflicts": 0,
        "total": 1,
        "deleted": 1,
    } | change
    store = keyword_store(monkeypatch, lambda request: httpx2.Response(200, json=ack))
    try:
        with pytest.raises(APIError) as exc:
            store.delete_scope(KEYWORD_SCOPE)
        assert exc.value.code == "keyword_delete_unconfirmed"
    finally:
        store.close()


def test_keyword_missing_index_is_empty_and_never_recreated(monkeypatch):
    methods = []

    def handle(request):
        methods.append(request.method)
        return httpx2.Response(404, json={})

    store = keyword_store(monkeypatch, handle)
    try:
        assert store.scan_scope(KEYWORD_SCOPE) == []
        assert store.retrieve(["one"]) == []
        assert store.delete_scope(KEYWORD_SCOPE) == {"deleted": 0, "absent": True}
        assert methods == ["POST"] * 3
    finally:
        store.close()


@pytest.mark.parametrize("name", ["*", "one,two", "_all", "a/b", "a?refresh=true", ".."])
def test_keyword_view_rejects_broad_or_unsafe_names(monkeypatch, name):
    store = keyword_store(monkeypatch, lambda request: pytest.fail("Unexpected request"))
    try:
        with pytest.raises(ValueError):
            store.for_index(name)
    finally:
        store.close()


def test_keyword_retrieve_keeps_foreign_owner_and_native_id_for_collision_audit(monkeypatch):
    def handle(request):
        assert json.loads(request.content) == {"ids": ["expected", "absent"]}
        return httpx2.Response(
            200,
            json={
                "docs": [
                    {
                        "_index": store.index_name,
                        "_id": "expected",
                        "found": True,
                        "_source": KEYWORD_SCOPE | {"document_id": "foreign-owner"},
                    },
                    {"_index": store.index_name, "_id": "absent", "found": False},
                ]
            },
        )

    store = keyword_store(monkeypatch, handle)
    try:
        documents = store.retrieve(["expected", "absent"])
        assert len(documents) == 1
        assert documents[0]["_id"] == "expected"
        assert documents[0]["_source"]["document_id"] == "foreign-owner"
    finally:
        store.close()


def test_keyword_repeated_scroll_page_cannot_loop(monkeypatch):
    calls = []
    cleared = []

    def handle(request):
        if request.method == "DELETE":
            cleared.append(request)
            return httpx2.Response(200, json={"succeeded": True, "num_freed": 1})
        calls.append(request)
        return httpx2.Response(
            200, json=search_page([hit(store, f"{number:04d}") for number in range(128)])
        )

    store = keyword_store(monkeypatch, handle)
    try:
        with pytest.raises(APIError) as exc:
            store.scan_scope(KEYWORD_SCOPE)
        assert exc.value.code == "keyword_response_invalid" and len(calls) == 2
        assert len(cleared) == 1
    finally:
        store.close()


def test_keyword_scan_limit_is_failure_instead_of_truncated_success(monkeypatch):
    store = keyword_store(
        monkeypatch,
        lambda request: httpx2.Response(
            200, json=search_page([hit(store, "one"), hit(store, "two")])
        ),
    )
    try:
        with pytest.raises(APIError) as exc:
            store.scan_scope(KEYWORD_SCOPE, max_documents=1)
        assert exc.value.code == "keyword_scan_limit"
    finally:
        store.close()


@pytest.mark.parametrize("backend", ["qdrant", "opensearch"])
def test_collection_disappearing_mid_scan_is_failure(monkeypatch, backend):
    calls = []

    def handle(request):
        if request.method == "DELETE" and backend == "opensearch":
            return httpx2.Response(200, json={"succeeded": True, "num_freed": 1})
        calls.append(request)
        if len(calls) > 1:
            return httpx2.Response(404, json={})
        if backend == "qdrant":
            return qresponse({"points": [point(1)], "next_page_offset": 1})
        return httpx2.Response(
            200, json=search_page([hit(store, f"{number:04d}") for number in range(128)])
        )

    store = vector_store(handle) if backend == "qdrant" else keyword_store(monkeypatch, handle)
    try:
        with pytest.raises(APIError) as exc:
            if backend == "qdrant":
                store.scan("fixture_collection", VECTOR_SCOPE)
            else:
                store.scan_scope(KEYWORD_SCOPE)
        assert exc.value.code.endswith("scan_changed") and len(calls) == 2
    finally:
        store.close()


@pytest.mark.parametrize("case", ["missing_item", "wrong_id", "item_error", "missing_source"])
def test_keyword_retrieve_rejects_incomplete_or_ambiguous_native_evidence(monkeypatch, case):
    def handle(request):
        document = {
            "_index": store.index_name,
            "_id": "expected",
            "found": True,
            "_source": KEYWORD_SCOPE,
        }
        if case == "wrong_id":
            document["_id"] = "another"
        elif case == "item_error":
            document["error"] = {"type": "failed"}
        elif case == "missing_source":
            del document["_source"]
        return httpx2.Response(200, json={"docs": [] if case == "missing_item" else [document]})

    store = keyword_store(monkeypatch, handle)
    try:
        with pytest.raises(APIError) as exc:
            store.retrieve(["expected"])
        assert exc.value.code == "keyword_response_invalid"
    finally:
        store.close()


def test_keyword_scroll_enumerates_duplicate_and_missing_source_point_ids(monkeypatch):
    requests = []
    cleared = []

    def handle(request):
        if request.method == "DELETE":
            cleared.append(json.loads(request.content))
            return httpx2.Response(200, json={"succeeded": True, "num_freed": 1})
        requests.append(request)
        if len(requests) == 1:
            documents = [
                hit(store, identifier) for identifier in ("native-a", "native-b", "native-c")
            ]
            for document in documents:
                del document["sort"]
            documents[0]["_source"]["point_id"] = "duplicated"
            documents[1]["_source"]["point_id"] = "duplicated"
            del documents[2]["_source"]["point_id"]
            return httpx2.Response(200, json=search_page(documents))
        return httpx2.Response(200, json=search_page([]))

    store = keyword_store(monkeypatch, handle)
    try:
        records = store.scan_scope(KEYWORD_SCOPE)
        assert [record["_id"] for record in records] == ["native-a", "native-b", "native-c"]
        assert records[0]["_source"]["point_id"] == records[1]["_source"]["point_id"]
        assert "point_id" not in records[2]["_source"]
        assert len(requests) == 2 and cleared == [{"scroll_id": ["fixture-scroll"]}]
    finally:
        store.close()


@pytest.mark.parametrize(
    "ack", [{}, {"succeeded": False, "num_freed": 0}, {"succeeded": True, "num_freed": -1}]
)
def test_keyword_scroll_release_failure_is_not_complete_audit(monkeypatch, ack):
    def handle(request):
        if request.method == "DELETE":
            return httpx2.Response(200, json=ack)
        return httpx2.Response(200, json=search_page([]))

    store = keyword_store(monkeypatch, handle)
    try:
        with pytest.raises(APIError) as exc:
            store.scan_scope(KEYWORD_SCOPE)
        assert exc.value.code == "keyword_scroll_unconfirmed"
    finally:
        store.close()


@pytest.mark.parametrize("backend", ["qdrant", "opensearch"])
@pytest.mark.parametrize("missing", [False, True])
def test_envelope_counts_are_exact_read_only_and_missing_is_zero(monkeypatch, backend, missing):
    requests = []

    def handle(request):
        requests.append(request)
        assert request.method == "POST"
        body = json.loads(request.content)
        if backend == "qdrant":
            assert body == {
                "filter": QdrantStore.scope({"index_id": VECTOR_SCOPE["index_id"]}),
                "exact": True,
            }
        else:
            assert body == {"query": {"term": {"index_id": KEYWORD_SCOPE["index_id"]}}}
        if missing:
            return httpx2.Response(404, json={})
        if backend == "qdrant":
            return qresponse({"count": 3})
        return httpx2.Response(
            200, json={"count": 3, "_shards": {"total": 1, "successful": 1, "failed": 0}}
        )

    store = vector_store(handle) if backend == "qdrant" else keyword_store(monkeypatch, handle)
    try:
        scope = {"index_id": VECTOR_SCOPE["index_id"]}
        if backend == "qdrant":
            assert store.count_scope("fixture_collection", scope) == (0 if missing else 3)
            with pytest.raises(ValueError):
                store.delete_scope("fixture_collection", scope)
        else:
            assert store.count_scope(scope) == (0 if missing else 3)
            with pytest.raises(ValueError):
                store.delete_scope(scope)
        assert len(requests) == 1
    finally:
        store.close()
