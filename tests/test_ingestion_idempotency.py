"""Real PG/S3 admission proofs; quoted-key parsing has no external dependencies."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from uuid import UUID, uuid4

import pytest
from fastapi import Request
from sqlalchemy import func, select
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment
from test_ingestion_http import admission as admission
from test_ingestion_http import client_for, upload

from app.access.context import access_scope
from app.database import DocumentRevisionRow, IngestionIdempotencyRow, IngestionJobRow
from app.documents.chunk_models import ChunkOptions
from app.documents.parsed_types import RawUpload
from app.errors import APIError
from app.ingestion.idempotency import parse_idempotency_key
from app.ingestion.submission import SubmissionService
from app.object_store import ObjectStoreError

KEY = '"request-20261025"'


@pytest.fixture
def key():
    return f'"request-{uuid4().hex}"'


@pytest.mark.parametrize(
    "values",
    [
        [],
        [b"bare-key-123"],
        [b'"short"'],
        [b'"bad key 123"'],
        [b'"request-123"', b'"request-123"'],
        [b'"request-123", "request-456"'],
        [b'"request-123\x01"'],
        [b'"' + b"a" * 129 + b'"'],
    ],
)
def test_rejects_missing_required_duplicate_and_malformed_keys(values):
    request = Request({"type": "http", "headers": [(b"idempotency-key", v) for v in values]})
    with pytest.raises(APIError) as caught:
        parse_idempotency_key(request, required=True)
    assert caught.value.status_code == 400


def test_key_returns_only_inner_value_hash_and_absence_is_optional():
    request = Request({"type": "http", "headers": [(b"idempotency-key", KEY.encode())]})
    assert parse_idempotency_key(request) == sha256(b"request-20261025").hexdigest()
    assert parse_idempotency_key(Request({"type": "http", "headers": []})) is None


def test_confirmed_replay_uses_same_job_object_and_frozen_plan(scoped, admission, monkeypatch, key):
    original, calls = admission.objects.put_if_absent, []

    def counted(*args):
        calls.append(args[0])
        return original(*args)

    monkeypatch.setattr(admission.objects, "put_if_absent", counted)
    with client_for(scoped, admission) as client:
        first = upload(client, headers={"Idempotency-Key": key})
        assert first.status_code == 202, first.text
        assert first.headers["Ingestion-Attempt-No"] == "1"
        admission.settings = admission.settings.model_copy(update={"model_job_budget_cny": 1})
        replay = upload(client, headers={"Idempotency-Key": key})
        conflict = upload(client, content=b"different bytes", headers={"Idempotency-Key": key})
    assert replay.status_code == 200 and replay.headers["Idempotency-Replayed"] == "true"
    assert replay.headers["Ingestion-Attempt-No"] == "1"
    assert replay.json()["id"] == first.json()["id"]
    assert conflict.status_code == 409
    assert len(calls) == 1
    with admission.database.sessions() as session:
        row = session.get(IngestionJobRow, UUID(first.json()["id"]))
        assert row.plan["job_budget_cny"] == "5"
        record = session.scalar(
            select(IngestionIdempotencyRow).where(IngestionIdempotencyRow.job_id == row.id)
        )
        assert record.key_hash == sha256(key[1:-1].encode()).hexdigest()
        assert key[1:-1] not in repr(record.__dict__)


def test_key_scope_isolated_by_principal_and_permission_checked_before_replay(
    scoped, admission, key
):
    with client_for(scoped, admission, scoped.editor) as client:
        first = upload(client, headers={"Idempotency-Key": key}).json()
    with client_for(scoped, admission, scoped.admin) as client:
        other = upload(client, headers={"Idempotency-Key": key})
    with client_for(scoped, admission, scoped.reader) as client:
        denied = upload(client, headers={"Idempotency-Key": key})
    assert other.status_code == 202 and other.json()["id"] != first["id"]
    assert denied.status_code == 403


def test_absent_key_remains_always_new(scoped, admission):
    with client_for(scoped, admission) as client:
        first, second = upload(client), upload(client)
    assert first.status_code == second.status_code == 202
    assert first.json()["series_id"] != second.json()["series_id"]


def test_concurrent_same_key_has_one_upload_owner(scoped, admission, monkeypatch):
    entered, release = Event(), Event()
    original, calls = admission.objects.put_if_absent, []
    content = b"concurrent immutable original"
    raw = RawUpload("concurrent.md", content, "text/markdown", sha256(content).hexdigest())
    key_hash = sha256(b"concurrent-request").hexdigest()

    def blocked(*args):
        calls.append(args[0])
        entered.set()
        assert release.wait(15)
        return original(*args)

    def submit():
        with access_scope(scoped.editor):
            return admission.submit_result(raw, idempotency_key_hash=key_hash)

    monkeypatch.setattr(admission.objects, "put_if_absent", blocked)
    with ThreadPoolExecutor(max_workers=2) as pool:
        owner = pool.submit(submit)
        try:
            assert entered.wait(10)
            replay = pool.submit(submit)
            with pytest.raises(APIError) as caught:
                replay.result(timeout=10)
            assert caught.value.code == "ingestion_request_in_progress"
            assert caught.value.status_code == 409
        finally:
            release.set()
        result = owner.result(timeout=10)
    assert result.job.source_verified and len(calls) == 1
    with admission.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(IngestionIdempotencyRow)
                .where(IngestionIdempotencyRow.key_hash == key_hash)
            )
            == 1
        )


def test_lost_s3_put_reply_is_resolved_by_complete_byte_readback(
    scoped, admission, monkeypatch, key
):
    original, calls = admission.objects.put_if_absent, []

    def reply_lost(*args):
        calls.append(args[0])
        original(*args)
        raise ObjectStoreError()

    monkeypatch.setattr(admission.objects, "put_if_absent", reply_lost)
    with client_for(scoped, admission) as client:
        result = upload(client, headers={"Idempotency-Key": key})
    assert result.status_code == 202, result.text
    assert result.json()["source_verified"] is True and len(calls) == 1


def test_unconfirmed_replay_never_puts_or_claims_acceptance(scoped, admission, monkeypatch, key):
    def failed(*args):
        raise ObjectStoreError()

    monkeypatch.setattr(admission.objects, "put_if_absent", failed)
    with client_for(scoped, admission) as client:
        first = upload(client, headers={"Idempotency-Key": key})
        assert first.status_code == 503
        replay = upload(client, headers={"Idempotency-Key": key})
    assert replay.status_code == 409
    assert replay.json()["error"]["code"] == "ingestion_request_in_progress"
    assert replay.json()["error"]["context"]["job_id"] == first.json()["error"]["context"]["job_id"]


def test_412_never_trusts_metadata_or_overwrites_conflicting_bytes(scoped, admission, monkeypatch):
    original = admission.objects.put
    wrong = b"different immutable bytes"

    def conflicting(key, content, digest):
        # Even matching claimed metadata cannot prove that these bytes are the source.
        original(key, wrong, digest)
        raise ObjectStoreError(precondition_failed=True)

    monkeypatch.setattr(admission.objects, "put_if_absent", conflicting)
    with client_for(scoped, admission) as client:
        result = upload(client)
        assert result.status_code == 503
        job_id = UUID(result.json()["error"]["context"]["job_id"])
        assert client.get(f"/api/v1/ingestion-jobs/{job_id}").json()["status"] == "needs_review"
    with admission.database.sessions() as session:
        row = session.get(IngestionJobRow, job_id)
        assert row.source_verified is False
        assert admission.objects.read(row.object_key, len(wrong)) == wrong


def test_submission_compatibility_adapter_still_returns_job(scoped, admission):
    raw = RawUpload("compat.md", b"a", "text/markdown", sha256(b"a").hexdigest())
    with access_scope(scoped.editor):
        info = admission.submit(raw, options=ChunkOptions(max_chars=300))
    assert info.status == "queued" and info.source_verified


def test_hash_excludes_server_default_plan(scoped, admission):
    content = b"same request after changed server defaults"
    raw = RawUpload("stable.md", content, "text/markdown", sha256(content).hexdigest())
    key = sha256(b"server-default-replay").hexdigest()
    with access_scope(scoped.editor):
        first = admission.submit_result(raw, idempotency_key_hash=key)
        replacement = SubmissionService(
            admission.database,
            admission.objects,
            admission.settings.model_copy(update={"chunk_max_chars": 600}),
        )
        second = replacement.submit_result(raw, idempotency_key_hash=key)
    assert second.replayed and first.job.id == second.job.id


def test_replay_precedes_validation_of_changed_defaults(scoped, admission):
    content = b"request with a formerly valid partial chunk override"
    raw = RawUpload("defaults.md", content, "text/markdown", sha256(content).hexdigest())
    key_hash = sha256(b"lazy-frozen-plan").hexdigest()
    old = SubmissionService(
        admission.database,
        admission.objects,
        admission.settings.model_copy(update={"chunk_overlap_chars": 20}),
    )
    changed = SubmissionService(
        admission.database,
        admission.objects,
        admission.settings.model_copy(update={"chunk_overlap_chars": 100}),
    )
    with access_scope(scoped.editor):
        initial = old.submit_result(
            raw, options=ChunkOptions(max_chars=100), idempotency_key_hash=key_hash
        )
        replay = changed.submit_result(
            raw, options=ChunkOptions(max_chars=100), idempotency_key_hash=key_hash
        )
    assert replay.replayed and replay.job.id == initial.job.id


def test_revision_http_replay_precedes_base_cas_and_rejects_payload_change(scoped, admission):
    with client_for(scoped, admission) as client:
        series_id = upload(client).json()["series_id"]
        path = f"/api/v1/document-series/{series_id}/revisions"
        headers = {"Idempotency-Key": f'"revision-{uuid4().hex}"'}
        parameters = {"expected_base_revision": 1}
        fields = {"file": ("new.md", b"new source", "text/markdown")}
        first = client.post(path, files=fields, params=parameters, headers=headers)
        assert first.status_code == 202, first.text
        assert first.json()["revision_no"] == 2
        replay = client.post(path, files=fields, params=parameters, headers=headers)
        assert replay.status_code == 200 and replay.headers["Idempotency-Replayed"] == "true"
        assert replay.json()["id"] == first.json()["id"]
        conflict = client.post(
            path,
            files={"file": ("new.md", b"changed", "text/markdown")},
            params=parameters,
            headers=headers,
        )
        assert conflict.status_code == 409
        stale = client.post(path, files=fields, params=parameters)
        assert stale.status_code == 409


def test_revision_replay_ignores_new_defaults_invalid_for_old_partial_options(
    scoped, admission, monkeypatch
):
    original, writes = admission.objects.put_if_absent, []

    def counted(*args):
        writes.append(args[0])
        return original(*args)

    monkeypatch.setattr(admission.objects, "put_if_absent", counted)
    admission.settings = admission.settings.model_copy(update={"chunk_overlap_chars": 20})
    with client_for(scoped, admission) as client:
        series_id = upload(client).json()["series_id"]
        path = f"/api/v1/document-series/{series_id}/revisions"
        headers = {"Idempotency-Key": f'"revision-defaults-{uuid4().hex}"'}
        parameters = {"expected_base_revision": 1, "max_chars": 100}
        fields = {"file": ("new.md", b"frozen partial options", "text/markdown")}
        initial = client.post(path, files=fields, params=parameters, headers=headers)
        assert initial.status_code == 202, initial.text
        admission.settings = admission.settings.model_copy(update={"chunk_overlap_chars": 100})
        replay = client.post(path, files=fields, params=parameters, headers=headers)
        assert replay.status_code == 200, replay.text
        assert replay.json()["id"] == initial.json()["id"]
        assert replay.json()["revision_no"] == 2
        assert replay.headers["Idempotency-Replayed"] == "true"
        assert replay.headers["Ingestion-Attempt-No"] == "1"
        fresh = client.post(
            path,
            files=fields,
            params=parameters,
            headers={"Idempotency-Key": f'"revision-new-defaults-{uuid4().hex}"'},
        )
        assert fresh.status_code == 422 and fresh.json()["error"]["code"] == "invalid_chunk_policy"
        assert len(writes) == 2  # Initial series and its first revision; replay adds none.
    with admission.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(DocumentRevisionRow)
                .where(DocumentRevisionRow.series_id == UUID(series_id))
            )
            == 2
        )
        assert (
            session.scalar(
                select(func.count())
                .select_from(IngestionJobRow)
                .where(IngestionJobRow.series_id == UUID(series_id))
            )
            == 2
        )


@pytest.mark.parametrize(
    "parameters",
    [
        {},
        {"expected_base_revision": 0},
        {"expected_base_revision": 1, "force": True},
        {"expected_base_revision": 1, "knowledge_base_id": "override"},
    ],
)
def test_revision_http_rejects_missing_base_and_target_overrides(scoped, admission, parameters):
    with client_for(scoped, admission) as client:
        series_id = upload(client).json()["series_id"]
        result = client.post(
            f"/api/v1/document-series/{series_id}/revisions",
            params=parameters,
            files={"file": ("new.md", b"new source", "text/markdown")},
        )
    assert result.status_code == 422


def test_revision_http_authorizes_before_consuming_bytes(scoped, admission, monkeypatch):
    with client_for(scoped, admission) as client:
        series_id = upload(client).json()["series_id"]

    async def forbidden(*args):
        pytest.fail("unauthorized revision consumed upload")

    monkeypatch.setattr("app.documents.version_router.read_raw_upload", forbidden)
    for actor, expected in ((scoped.reader, 403), (scoped.admin_b, 404)):
        with client_for(scoped, admission, actor) as client:
            result = client.post(
                f"/api/v1/document-series/{series_id}/revisions",
                params={"expected_base_revision": 1},
                files={"file": ("new.md", b"new source", "text/markdown")},
            )
        assert result.status_code == expected
