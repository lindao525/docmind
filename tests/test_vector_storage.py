"""Real PostgreSQL/S3/Qdrant integration, isolated by schema, bucket and collection prefix."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from test_document_storage import environment as environment

from app.database import VectorIndexRow, VectorPointRow
from app.embeddings.contracts import EmbeddedItem, EmbeddingProfile
from app.errors import APIError
from app.main import create_app
from app.vectors.models import VectorQuery
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService


@pytest.fixture(scope="module")
def vectors(environment):
    prefix = f"dmtest_{uuid4().hex[:16]}"
    settings = environment.settings.model_copy(
        update={
            "vector_collection_prefix": prefix,
            "vector_batch_size": 1,
        }
    )
    store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value())
    service = VectorIndexService(environment.service.database, store, settings)
    service.check()
    try:
        yield service
    finally:
        # Delete only collections generated for this fixture; never production indexes.
        names = store._request("GET", "collections")["collections"]
        assert prefix.startswith("dmtest_") and len(prefix) == 23
        for collection in names:
            if collection["name"].startswith(prefix + "_"):
                store._request("DELETE", "collections/" + collection["name"])
        store.close()


@pytest.fixture
def vector_client(environment, vectors):
    with TestClient(
        create_app(
            environment.settings, document_storage=environment.service, vector_storage=vectors
        )
    ) as client:
        yield client


def manifest(client, vectors):
    content = ("甲方材料说明。\n" * 10 + "乙方材料说明。\n" * 10).encode()
    doc = client.post("/api/v1/documents", files={"file": ("fixture.txt", content)}).json()
    did = UUID(doc["id"])
    version = client.post(
        f"/api/v1/documents/{did}/chunk-sets", json={"max_chars": 40, "overlap_chars": 4}
    ).json()["chunk_set"]
    sid = UUID(version["id"])
    chunks = vectors.chunks.chunks(did, sid, 0, 100).items
    profile = EmbeddingProfile(
        provider="test-only",
        deployment="integration-no-model-call",
        model="not-semantic",
        revision="fixture-v1",
        dimensions=3,
        tokenizer="fixture",
        input_policy="fixture",
    )
    items = [
        EmbeddedItem(str(c.id), c.sha256, (1.0, float(i + 1), 0.5)) for i, c in enumerate(chunks)
    ]
    return did, sid, profile, items


def path(did, sid, identifier):
    return f"/api/v1/documents/{did}/chunk-sets/{sid}/indexes/{identifier}"


def query(profile, items):
    return VectorQuery(profile_sha256=profile.fingerprint, vector=list(items[0].vector), limit=3)


def test_publish_repeat_and_exact_self_vector_search(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    first = vectors.build(did, sid, profile, items)
    assert first.index.state == "ready" and not first.reused
    second = vectors.build(did, sid, profile, list(reversed(items)))
    assert second.reused and second.index.id == first.index.id
    response = vector_client.post(
        path(did, sid, first.index.id) + "/query", json=query(profile, items).model_dump()
    )
    assert response.status_code == 200, response.text
    hits = response.json()["items"]
    assert hits[0]["chunk"]["id"] == items[0].key
    assert hits[0]["score"] == pytest.approx(1.0, abs=1e-5)
    assert hits[0]["chunk"]["citations"]
    with vectors.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(VectorIndexRow)
                .where(VectorIndexRow.chunk_set_id == sid)
            )
            == 1
        )


@pytest.mark.parametrize("mode", ["before_second", "lost_write_ack"])
def test_partial_external_write_is_hidden_and_replayed_without_model_call(
    vector_client, vectors, monkeypatch, mode
):
    did, sid, profile, items = manifest(vector_client, vectors)
    original = vectors.store.upsert
    calls = 0

    def fail(collection, points):
        nonlocal calls
        calls += 1
        if mode == "before_second" and calls == 2:
            raise APIError(503, "vector_store_unavailable", "injected failure")
        original(collection, points)
        if mode == "lost_write_ack" and calls == 1:
            raise APIError(503, "vector_write_unconfirmed", "injected missing acknowledgment")

    with monkeypatch.context() as patch:
        patch.setattr(vectors.store, "upsert", fail)
        with pytest.raises(APIError) as error:
            vectors.build(did, sid, profile, items)
    identifier = UUID(error.value.context["index_id"])
    assert vectors.metadata(did, sid, identifier).state == "failed"
    response = vector_client.post(
        path(did, sid, identifier) + "/query", json=query(profile, items).model_dump()
    )
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "vector_index_not_ready"
    recovered = vector_client.post(path(did, sid, identifier) + "/reconcile")
    assert recovered.status_code == 200 and recovered.json()["state"] == "ready"
    assert vectors.build(did, sid, profile, items).index.id == identifier


@pytest.mark.parametrize("committed", [False, True])
def test_database_publish_ack_uncertainty_is_recoverable(
    vector_client, vectors, monkeypatch, committed
):
    did, sid, profile, items = manifest(vector_client, vectors)
    publish = vectors._publish_ready

    def lose(identifier, sha):
        if committed:
            publish(identifier, sha)
        raise SQLAlchemyError("injected database acknowledgment loss")

    with monkeypatch.context() as patch:
        patch.setattr(vectors, "_publish_ready", lose)
        with pytest.raises(APIError) as error:
            vectors.build(did, sid, profile, items)
    assert error.value.code == "vector_metadata_unavailable"
    identifier = UUID(error.value.context["index_id"])
    assert vectors.metadata(did, sid, identifier).state == ("ready" if committed else "building")
    assert vectors.reconcile(did, sid, identifier).state == "ready"


def test_concurrent_identical_builders_do_not_duplicate_points(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(lambda _: vectors.build(did, sid, profile, items), range(3)))
    assert len({result.index.id for result in results}) == 1
    identifier = results[0].index.id
    with vectors.database.sessions() as session:
        row = session.get(VectorIndexRow, identifier)
        assert vectors.store.count(row.collection, {"index_id": str(identifier)}) == len(items)


@pytest.mark.parametrize("change", ["missing", "duplicate", "wrong_hash", "wrong_dimension"])
def test_invalid_manifest_is_rejected_before_any_external_write(
    vector_client, vectors, monkeypatch, change
):
    did, sid, profile, items = manifest(vector_client, vectors)
    if change == "missing":
        items = items[:-1]
    elif change == "duplicate":
        items = [*items, items[0]]
    elif change == "wrong_hash":
        items = [replace(items[0], text_sha256="0" * 64), *items[1:]]
    else:
        items = [replace(items[0], vector=(1.0,)), *items[1:]]

    def unexpected(*args, **kwargs):
        raise AssertionError("Invalid manifests must not write external state")

    monkeypatch.setattr(vectors.store, "ensure_collection", unexpected)
    with pytest.raises(APIError):
        vectors.build(did, sid, profile, items)
    with vectors.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(VectorIndexRow)
                .where(VectorIndexRow.chunk_set_id == sid)
            )
            == 0
        )


def test_same_dimension_different_space_and_cross_document_are_rejected(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    result = vectors.build(did, sid, profile, items)
    body = query(profile, items).model_dump()
    body["profile_sha256"] = profile.model_copy(update={"revision": "other"}).fingerprint
    response = vector_client.post(path(did, sid, result.index.id) + "/query", json=body)
    assert (
        response.status_code == 409 and response.json()["error"]["code"] == "vector_space_mismatch"
    )
    assert vector_client.get(path(uuid4(), sid, result.index.id)).status_code == 404
    assert vector_client.post(path(uuid4(), sid, result.index.id) + "/reconcile").status_code == 404
    assert vectors.metadata(did, sid, result.index.id).state == "ready"
    body["profile_sha256"] = profile.fingerprint
    body["vector"] = [1, 2]
    response = vector_client.post(path(did, sid, result.index.id) + "/query", json=body)
    assert response.status_code == 422 and response.json()["error"]["code"] == "vector_dimensions"


def test_missing_remote_point_blocks_reads_and_can_be_repaired(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    result = vectors.build(did, sid, profile, items)
    row, _, points, _ = vectors._load(did, sid, result.index.id)
    vectors.store._request(
        "POST",
        f"collections/{row.collection}/points/delete?wait=true",
        {"points": [str(points[0].id)]},
    )
    with pytest.raises(APIError) as error:
        vectors.query(did, sid, row.id, query(profile, items))
    assert error.value.code == "vector_index_incomplete"
    assert vectors.reconcile(did, sid, row.id).state == "ready"
    assert vectors.query(did, sid, row.id, query(profile, items)).items


def test_wrong_remote_payload_or_vector_is_not_served(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    result = vectors.build(did, sid, profile, items)
    row, _, points, _ = vectors._load(did, sid, result.index.id)
    vectors.store.upsert(
        row.collection,
        [
            {
                "id": str(points[0].id),
                "vector": [1, 0, 0],
                "payload": vectors._payload(row, points[0], did),
            }
        ],
    )
    with pytest.raises(APIError) as error:
        vectors.query(did, sid, row.id, query(profile, items))
    assert error.value.code == "vector_index_corrupt"
    assert vectors.reconcile(did, sid, row.id).state == "ready"


def test_saved_manifest_corruption_is_not_replayed(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    result = vectors.build(did, sid, profile, items)
    with vectors.database.sessions.begin() as session:
        point = session.scalar(
            select(VectorPointRow).where(VectorPointRow.index_id == result.index.id)
        )
        point.vector = [1, 0, 0]
    with pytest.raises(APIError) as error:
        vectors.reconcile(did, sid, result.index.id)
    assert error.value.code == "vector_manifest_corrupt"


def test_existing_wrong_dimension_collection_is_preserved(vector_client, vectors):
    did, sid, profile, items = manifest(vector_client, vectors)
    profile = profile.model_copy(update={"revision": "wrong-existing-config"})
    name = f"{vectors.prefix}_{profile.fingerprint}_cosine_v1"
    vectors.store._request(
        "PUT", "collections/" + name, {"vectors": {"size": 4, "distance": "Cosine"}}
    )
    with pytest.raises(APIError) as error:
        vectors.build(did, sid, profile, items)
    assert error.value.code == "vector_collection_mismatch"
    stored = vectors.store._request("GET", "collections/" + name)
    assert stored["config"]["params"]["vectors"]["size"] == 4


def test_failed_replay_does_not_revoke_an_already_ready_index(vector_client, vectors, monkeypatch):
    did, sid, profile, items = manifest(vector_client, vectors)
    identifier = vectors.build(did, sid, profile, items).index.id

    def unavailable(*args):
        raise APIError(503, "vector_store_unavailable", "injected replay failure")

    with monkeypatch.context() as patch:
        patch.setattr(vectors.store, "upsert", unavailable)
        with pytest.raises(APIError):
            vectors.reconcile(did, sid, identifier)
    assert vectors.metadata(did, sid, identifier).state == "ready"
    assert vectors.query(did, sid, identifier, query(profile, items)).items


def test_cross_document_recovery_does_not_change_a_failed_index(
    vector_client, vectors, monkeypatch
):
    did, sid, profile, items = manifest(vector_client, vectors)

    def unavailable(*args):
        raise APIError(503, "vector_store_unavailable", "injected write failure")

    with monkeypatch.context() as patch:
        patch.setattr(vectors.store, "upsert", unavailable)
        with pytest.raises(APIError) as error:
            vectors.build(did, sid, profile, items)
    identifier = UUID(error.value.context["index_id"])
    before = vectors.metadata(did, sid, identifier)
    with pytest.raises(APIError) as denied:
        vectors.reconcile(uuid4(), sid, identifier)
    assert denied.value.status_code == 404
    after = vectors.metadata(did, sid, identifier)
    assert after.state == "failed" and after.failure_code == before.failure_code
    assert after.updated_at == before.updated_at
