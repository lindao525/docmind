"""Vector math and native wire safeguards; fabricated vectors do not test semantic quality."""

import math
from uuid import uuid4

import httpx2
import pytest
from pydantic import ValidationError

from app.errors import APIError
from app.vectors.models import VectorQuery, index_identity, unit_vector
from app.vectors.qdrant import QdrantStore


@pytest.mark.parametrize(
    "values", [[0, 0], [True, 1], ["1", 2], [float("nan"), 1], [float("inf"), 1], [10**400, 1]]
)
def test_invalid_vectors_are_rejected(values):
    with pytest.raises(APIError) as error:
        unit_vector(values, 2)
    assert error.value.code == "invalid_vector"


def test_cosine_normalization_is_bounded_and_preserves_direction():
    vector = unit_vector([3, 4], 2)
    assert math.hypot(*vector) == pytest.approx(1, abs=1e-6)
    assert vector == pytest.approx([0.6, 0.8])
    assert unit_vector([3e300, 4e300], 2) == vector
    with pytest.raises(APIError) as error:
        unit_vector([1, 2], 3)
    assert error.value.code == "vector_dimensions"


@pytest.mark.parametrize(
    "updates",
    [
        {"vector": [True, 1]},
        {"vector": ["1", 2]},
        {"limit": 0},
        {"limit": True},
        {"limit": 21},
        {"profile_sha256": "bad"},
    ],
)
def test_query_contract_rejects_ambiguous_or_unbounded_input(updates):
    values = {"profile_sha256": "a" * 64, "vector": [1, 2]}
    with pytest.raises(ValidationError):
        VectorQuery(**(values | updates))


def test_index_identity_separates_spaces_and_manifests():
    version = uuid4()
    first = index_identity(version, "a" * 64, "b" * 64)
    assert first == index_identity(version, "a" * 64, "b" * 64)
    assert first != index_identity(version, "c" * 64, "b" * 64)
    assert first != index_identity(version, "a" * 64, "d" * 64)


def test_incompatible_collection_is_never_recreated_or_deleted():
    calls = []

    def handle(request):
        calls.append((request.method, request.url.path))
        return httpx2.Response(
            200,
            json={
                "status": "ok",
                "result": {"config": {"params": {"vectors": {"size": 7, "distance": "Dot"}}}},
            },
        )

    store = QdrantStore(
        "http://127.0.0.1:16333", "test-key", transport=httpx2.MockTransport(handle)
    )
    try:
        with pytest.raises(APIError) as error:
            store.ensure_collection("test_collection", 3)
        assert error.value.code == "vector_collection_mismatch"
        assert calls == [("GET", "/collections/test_collection")]
    finally:
        store.close()


def test_read_verification_does_not_create_a_missing_collection():
    calls = []

    def handle(request):
        calls.append(request.method)
        return httpx2.Response(404, json={"status": {"error": "missing"}})

    store = QdrantStore(
        "http://127.0.0.1:16333", "test-key", transport=httpx2.MockTransport(handle)
    )
    try:
        with pytest.raises(APIError) as error:
            store.ensure_collection("test_collection", 3, create=False)
        assert error.value.code == "vector_index_incomplete" and calls == ["GET"]
    finally:
        store.close()


@pytest.mark.parametrize("status", [301, 401, 500])
def test_store_failures_do_not_echo_body_or_follow_redirects(status):
    calls = []

    def handle(request):
        calls.append(request.url)
        return httpx2.Response(
            status,
            json={"error": "private text and test-key"},
            headers={"Location": "https://other.invalid"},
        )

    store = QdrantStore(
        "http://127.0.0.1:16333", "test-key", transport=httpx2.MockTransport(handle)
    )
    try:
        with pytest.raises(APIError) as error:
            store.check()
        assert "private" not in error.value.message and "test-key" not in error.value.message
        assert len(calls) == 1
    finally:
        store.close()
