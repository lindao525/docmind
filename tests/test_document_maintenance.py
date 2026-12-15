"""Native maintenance uses immutable PG source; no paid model calls."""

from copy import deepcopy
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from test_keyword_integration import keywords as keywords
from test_retrieval_integration import prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import DocumentMaintenanceRow, DocumentRevisionRow, VectorPointRow
from app.documents.lifecycle import LifecycleService
from app.documents.maintenance import (
    ClaimLost,
    MaintenanceRepository,
    MaintenanceWorker,
    compare_target,
    load_manifest,
)
from app.errors import APIError
from app.keywords.opensearch import OpenSearchStore
from app.retrieval.models import IndexReference
from app.vectors.qdrant import QdrantStore


def _job(database, job_id):
    with database.sessions() as session:
        return session.get(DocumentMaintenanceRow, job_id)


def _worker(environment, vectors, keywords):
    return MaintenanceWorker(
        environment.service.database, environment.settings, vectors.store, keywords.store
    )


def _indexed(environment, vectors, vector_client, keywords):
    source, _, _ = prepare(vector_client, vectors)
    keywords.build(IndexReference(**source))
    return UUID(source["document_id"])


def test_compare_detects_same_count_wrong_payload_and_vector():
    point = {"id": str(uuid4()), "payload": {"text_sha256": "original"}, "vector": [1.0, 0.0]}
    target = {"backend": "vector", "items": [point]}
    wrong = deepcopy(point)
    wrong["vector"] = [0.0, 1.0]
    assert compare_target(target, [wrong])["wrong"] == [point["id"]]
    wrong = deepcopy(point)
    wrong["payload"]["text_sha256"] = "changed"
    assert compare_target(target, [wrong])["wrong"] == [point["id"]]
    assert compare_target(target, [point], deleted=True)["extra"] == [point["id"]]


def test_native_ensure_rechecks_claim_between_get_and_put(monkeypatch):
    worker = MaintenanceWorker(None, SimpleNamespace())
    calls, guards = [], []
    store = QdrantStore("http://127.0.0.1:16333", "test-key")
    worker.vector_store = store

    def request(method, *args, **kwargs):
        calls.append(method)
        return None

    def guard(*args):
        guards.append(True)
        if len(guards) == 2:
            raise ClaimLost()

    monkeypatch.setattr(store, "_request", request)
    monkeypatch.setattr(worker, "_guard", guard)
    fenced = worker._store(SimpleNamespace(), {"backend": "vector"}, {})
    try:
        with pytest.raises(ClaimLost):
            fenced.ensure_collection("docmind_guard_test", 3)
        assert calls == ["GET"]
    finally:
        store.close()


def test_readonly_check_repair_cleanup_restore(environment, vectors, vector_client, keywords):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    service, worker = LifecycleService(database), _worker(environment, vectors, keywords)
    manifest = load_manifest(database, series_id)
    vector = next(t for t in manifest["targets"] if t["backend"] == "vector")
    keyword = next(t for t in manifest["targets"] if t["backend"] == "keyword")
    # Equal counts conceal both a wrong vector and altered lexical text.
    wrong = deepcopy(vector["items"][0])
    wrong["vector"] = [0.0, 0.0, 1.0]
    vectors.store.upsert(vector["name"], [wrong])
    wrong_text = deepcopy(keyword["items"][0])
    wrong_text["text"] += "corrupted"
    keywords.store.for_index(keyword["name"]).upsert([wrong_text])
    check = service.request_maintenance(series_id, "check", 0)
    assert worker.run_once()
    checked = _job(database, check.id)
    assert checked.status == "succeeded"
    reports = next(p["reports"] for p in checked.result["progress"] if p["phase"] == "checked")
    assert all(r["wrong"] for r in reports)
    assert vectors.store.retrieve(vector["name"], [wrong["id"]])[0]["vector"] == wrong["vector"]
    repair = service.request_maintenance(series_id, "repair", 0)
    assert worker.run_once()
    assert _job(database, repair.id).status == "succeeded"
    assert not compare_target(vector, vectors.store.scan(vector["name"], vector["scope"]))["wrong"]
    deleted = service.delete(series_id, 0)
    assert worker.run_once()
    assert _job(database, deleted.maintenance_id).status == "succeeded"
    assert not vectors.store.scan(vector["name"], vector["scope"])
    assert not keywords.store.for_index(keyword["name"]).scan_scope(keyword["scope"])
    assert load_manifest(database, series_id) == manifest
    restore = service.request_maintenance(series_id, "restore", 1)
    assert worker.run_once()
    assert _job(database, restore.id).status == "succeeded"
    assert service.snapshot(series_id).generation == 2
    assert not service.snapshot(series_id).deleted
    assert not compare_target(vector, vectors.store.scan(vector["name"], vector["scope"]))[
        "missing"
    ]


def test_corrupt_pg_manifest_causes_zero_external_writes(
    environment, vectors, vector_client, keywords, monkeypatch
):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    manifest = load_manifest(database, series_id)
    target = next(t for t in manifest["targets"] if t["backend"] == "vector")
    with database.sessions.begin() as session:
        point = session.get(VectorPointRow, UUID(target["items"][0]["id"]))
        point.vector = [0.0, 0.0, 1.0]
    writes = []
    monkeypatch.setattr(vectors.store, "delete_scope", lambda *a, **k: writes.append("delete"))
    monkeypatch.setattr(vectors.store, "upsert", lambda *a, **k: writes.append("upsert"))
    deleted = LifecycleService(database).delete(series_id, 0)
    assert _worker(environment, vectors, keywords).run_once()
    assert _job(database, deleted.maintenance_id).status == "needs_review"
    assert _job(database, deleted.maintenance_id).error_code == "maintenance_manifest_corrupt"
    assert writes == []


def test_expired_claim_token_cannot_record_or_finish(environment, vectors, vector_client, keywords):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    request = LifecycleService(database).request_maintenance(series_id, "check", 0)
    repository = MaintenanceRepository(database, environment.settings)
    first = repository.claim()
    assert first.id == request.id
    with database.sessions.begin() as session:
        row = session.get(DocumentMaintenanceRow, request.id)
        row.lease_expires_at = repository._now(session)
    second = repository.claim()
    assert second.id == first.id and second.lease_token != first.lease_token
    with pytest.raises(ClaimLost):
        repository.record(first.id, first.lease_token, {"phase": "stale"})
    with pytest.raises(ClaimLost):
        repository.finish(first.id, first.lease_token)
    repository.fail(second.id, second.lease_token, "test_cleanup", superseded=True)


def test_owned_extras_removed_but_foreign_expected_id_never_overwritten(
    environment, vectors, vector_client, keywords
):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    manifest = load_manifest(database, series_id)
    target = next(t for t in manifest["targets"] if t["backend"] == "vector")
    extra = deepcopy(target["items"][0])
    extra["id"] = str(uuid4())
    vectors.store.upsert(target["name"], [extra])
    request = LifecycleService(database).request_maintenance(series_id, "repair", 0)
    worker = _worker(environment, vectors, keywords)
    assert worker.run_once()
    assert _job(database, request.id).status == "succeeded"
    assert vectors.store.retrieve(target["name"], [extra["id"]]) == []
    foreign = deepcopy(target["items"][0])
    foreign["payload"]["document_id"] = str(uuid4())
    vectors.store.upsert(target["name"], [foreign])
    request = LifecycleService(database).request_maintenance(series_id, "repair", 0)
    assert worker.run_once()
    job = _job(database, request.id)
    assert job.status == "needs_review" and job.error_code == "maintenance_ownership_conflict"
    assert (
        vectors.store.retrieve(target["name"], [foreign["id"]])[0]["payload"] == foreign["payload"]
    )


@pytest.mark.parametrize("backend", ["vector", "keyword"])
def test_foreign_scope_unknown_id_blocks_cleanup_and_restore(
    environment, vectors, vector_client, keywords, backend
):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    manifest = load_manifest(database, series_id)
    target = next(t for t in manifest["targets"] if t["backend"] == backend)
    foreign = deepcopy(target["items"][0])
    if backend == "vector":
        foreign["id"] = str(uuid4())
        foreign["payload"]["document_id"] = str(uuid4())
        vectors.store.upsert(target["name"], [foreign])
    else:
        foreign["point_id"] = str(uuid4())
        foreign["document_id"] = str(uuid4())
        keywords.store.for_index(target["name"]).upsert([foreign])
    service, worker = LifecycleService(database), _worker(environment, vectors, keywords)
    deleted = service.delete(series_id, 0)
    assert worker.run_once()
    job = _job(database, deleted.maintenance_id)
    assert job.status == "needs_review" and job.error_code == "maintenance_ownership_conflict"
    assert any(p.get("report", {}).get("ownership_conflict") for p in job.result["progress"])
    restore = service.request_maintenance(series_id, "restore", 1)
    assert worker.run_once()
    assert _job(database, restore.id).status == "needs_review"
    assert service.snapshot(series_id, audit=True).deleted


def test_partial_native_cleanup_retries_without_losing_original_manifest(
    environment, vectors, vector_client, keywords, monkeypatch
):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    manifest = load_manifest(database, series_id)
    target = next(t for t in manifest["targets"] if t["backend"] == "vector")
    original, calls = OpenSearchStore.delete_scope, []

    def injected_failure(self, *args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise APIError(503, "keyword_store_unavailable", "injected bounded test failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(OpenSearchStore, "delete_scope", injected_failure)
    request = LifecycleService(database).delete(series_id, 0)
    worker = _worker(environment, vectors, keywords)
    assert worker.run_once()
    job = _job(database, request.maintenance_id)
    assert job.status == "queued" and job.attempts == 1
    assert not vectors.store.scan(target["name"], target["scope"])
    assert job.result["manifest"] == manifest
    with database.sessions.begin() as session:
        row = session.get(DocumentMaintenanceRow, job.id)
        row.next_at = worker.repository._now(session)
    assert worker.run_once()
    job = _job(database, job.id)
    assert job.status == "succeeded" and job.attempts == 2
    assert job.result["manifest"] == manifest
    assert {p["attempt"] for p in job.result["progress"]} == {1, 2}


@pytest.mark.parametrize("corruption", ["foreign_document", "ready_without_job"])
def test_revision_binding_corruption_is_not_cleaned(
    environment, vectors, vector_client, keywords, corruption, monkeypatch
):
    database = environment.service.database
    series_id = _indexed(environment, vectors, vector_client, keywords)
    second = _indexed(environment, vectors, vector_client, keywords)
    with database.sessions.begin() as session:
        revision = session.get(DocumentRevisionRow, series_id)
        if corruption == "foreign_document":
            revision.result_document_id = second
        else:
            revision.state = "ready"
    writes = []
    monkeypatch.setattr(vectors.store, "delete_scope", lambda *a, **k: writes.append("delete"))
    request = LifecycleService(database).delete(series_id, 0)
    assert _worker(environment, vectors, keywords).run_once()
    assert _job(database, request.maintenance_id).status == "needs_review"
    assert writes == []
