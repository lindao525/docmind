"""Real isolated PostgreSQL tombstone fences; no model or native-store calls."""

from copy import deepcopy
from decimal import Decimal
from hashlib import sha256
from unittest.mock import Mock
from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm.attributes import flag_modified
from test_document_storage import environment as environment
from test_ingestion_generations import generations as generations
from test_ingestion_repository import create, queued
from test_ingestion_repository import repository as repository

from app.database import (
    DocumentLifecycleRow,
    IngestionAttemptRow,
    IngestionEmbeddingRow,
    IngestionJobRow,
    IngestionOutboxRow,
    ModelCallRow,
)
from app.documents.lifecycle import LifecycleService
from app.documents.models import RawUpload
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.recovery import RecoveryService
from app.ingestion.submission import SubmissionService


def delete_series(repository, series_id):
    result = LifecycleService(repository.database).delete(series_id, 0)
    assert result.deleted and result.generation == 1


def assert_deleted(operation, *args, **kwargs):
    with pytest.raises(APIError) as caught:
        operation(*args, **kwargs)
    assert caught.value.code == "document_deleted"


def assert_terminal(repository, job_id):
    with repository.database.sessions() as session:
        row = session.get(IngestionJobRow, job_id)
        attempt = session.get(IngestionAttemptRow, (job_id, row.attempt_no))
        assert row.status == attempt.status == "failed"
        assert row.failure_code == attempt.failure_code == "document_deleted"
        assert row.finished_at is not None and attempt.finished_at == row.finished_at
        assert session.scalar(select(ModelCallRow.id).where(ModelCallRow.job_id == job_id)) is None
        assert (
            session.scalar(
                select(IngestionEmbeddingRow.key).where(IngestionEmbeddingRow.job_id == job_id)
            )
            is None
        )
        return deepcopy(attempt.artifact_snapshot)


def test_deleted_upload_cannot_confirm_and_rejection_commits_terminal_audit(repository):
    job = create(repository)
    delete_series(repository, job.series_id)
    assert_deleted(repository.confirm_source, job.id)
    assert_terminal(repository, job.id)
    with repository.database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        assert not row.source_verified
        assert session.get(IngestionOutboxRow, job.id) is None


def test_deleted_queued_delivery_is_not_dispatched_claimed_or_billed(repository):
    job = queued(repository)
    delete_series(repository, job.series_id)
    assert repository.reserve_dispatch() == []
    factory = Mock(side_effect=AssertionError("Deleted job must never construct a model"))
    pipeline = IngestionPipeline(
        repository.database, repository.settings, embedding_factory=factory
    )
    assert pipeline.run(job.id) is None
    factory.assert_not_called()
    assert_terminal(repository, job.id)
    with repository.database.sessions() as session:
        outbox = session.get(IngestionOutboxRow, job.id)
        assert outbox.state == "claimed" and outbox.lease_token is None


@pytest.mark.parametrize("operation", ["advance", "finish", "save_embeddings", "fail"])
def test_current_worker_cannot_mutate_or_publish_after_delete(repository, operation):
    job = queued(repository)
    claim = repository.claim(job.id)
    assert claim is not None
    delete_series(repository, job.series_id)
    arguments = {
        "advance": ("persisting",),
        "finish": (),
        "save_embeddings": ([],),
        "fail": ("storage_unavailable",),
    }
    assert_deleted(getattr(repository, operation), job.id, claim.claim_token, *arguments[operation])
    before = assert_terminal(repository, job.id)
    # Duplicate/old tokens have no authority to rewrite the terminal evidence.
    assert repository.heartbeat(job.id, claim.claim_token) is False
    assert repository.claim(job.id) is None
    assert assert_terminal(repository, job.id) == before


def test_heartbeat_observes_delete_and_persists_terminal_state(repository):
    job = queued(repository)
    claim = repository.claim(job.id)
    delete_series(repository, job.series_id)
    assert repository.heartbeat(job.id, claim.claim_token) is False
    assert_terminal(repository, job.id)


@pytest.mark.parametrize("needs_review", [False, True])
def test_deleted_recovery_never_reads_source_or_rewrites_closed_attempt(generations, needs_review):
    repository = generations
    job = queued(repository)
    claim = repository.claim(job.id)
    repository.fail(job.id, claim.claim_token, "storage_unavailable", needs_review=needs_review)
    with repository.database.sessions() as session:
        before = deepcopy(
            dict(
                session.execute(
                    select(*IngestionAttemptRow.__table__.columns).where(
                        IngestionAttemptRow.job_id == job.id,
                        IngestionAttemptRow.attempt_no == 1,
                    )
                )
                .one()
                ._mapping
            )
        )
    delete_series(repository, job.series_id)
    objects = Mock(side_effect=AssertionError("Deleted source must not be read"))
    recovery = RecoveryService(repository.database, repository.settings, objects)
    decision = recovery.assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "document_deleted"
    assert not decision.can_automatic_retry
    assert_deleted(recovery.probe_source, job.id)
    objects.read.assert_not_called()
    assert repository.schedule_safe_retry(job.id, 1) is False
    assert_deleted(
        repository.retry,
        job.id,
        1,
        idempotency_key_hash="a" * 64,
        request_sha256="b" * 64,
    )
    with repository.database.sessions() as session:
        after = dict(
            session.execute(
                select(*IngestionAttemptRow.__table__.columns).where(
                    IngestionAttemptRow.job_id == job.id,
                    IngestionAttemptRow.attempt_no == 1,
                )
            )
            .one()
            ._mapping
        )
        assert after == before
        assert session.get(IngestionJobRow, job.id).attempt_no == 1


def test_delete_during_source_upload_retains_original_without_confirming(environment, repository):
    objects = environment.service.objects
    service = SubmissionService(repository.database, objects, repository.settings)
    source = b"fictional lifecycle upload race"
    original_put = objects.put_if_absent
    captured = {}

    def write_then_delete(key, content, digest):
        original_put(key, content, digest)
        with repository.database.sessions() as session:
            row = session.scalar(select(IngestionJobRow).where(IngestionJobRow.object_key == key))
            captured.update(id=row.id, key=key, series_id=row.series_id)
        delete_series(repository, captured["series_id"])

    # Only this isolated bucket's upload is intercepted; the write remains real.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(objects, "put_if_absent", write_then_delete)
        assert_deleted(
            service.submit,
            RawUpload("lifecycle.txt", source, "text/plain", sha256(source).hexdigest()),
        )
    assert objects.read(captured["key"], len(source)) == source
    assert_terminal(repository, captured["id"])
    with repository.database.sessions() as session:
        assert session.get(IngestionOutboxRow, captured["id"]) is None


@pytest.mark.parametrize("legacy", [False, True])
def test_restored_series_cannot_resurrect_unobserved_old_queue_generation(repository, legacy):
    job = queued(repository)
    with repository.database.sessions.begin() as session:
        row = session.get(IngestionJobRow, job.id)
        assert row.plan["lifecycle_generation"] == 0
        if legacy:
            row.plan = {
                key: value for key, value in row.plan.items() if key != "lifecycle_generation"
            }
    delete_series(repository, job.series_id)
    # Model the restore completion's lifecycle CAS, without a native rebuild or
    # pretending it succeeded. This isolates stale ingestion generation checks.
    with repository.database.sessions.begin() as session:
        lifecycle = session.get(DocumentLifecycleRow, job.series_id)
        lifecycle.generation = 2
        lifecycle.deleted_at = lifecycle.deleted_by = None
    assert repository.claim(job.id) is None
    with repository.database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        assert row.status == "failed" and row.failure_code == "document_lifecycle_changed"
        assert row.attempt_no == 1
    decision = RecoveryService(repository.database, repository.settings, Mock()).assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "document_lifecycle_changed"


def test_pre_lifecycle_plan_without_generation_keeps_generation_zero_execution(repository):
    job = queued(repository)
    with repository.database.sessions.begin() as session:
        row = session.get(IngestionJobRow, job.id)
        row.plan = {key: value for key, value in row.plan.items() if key != "lifecycle_generation"}
    assert repository.claim(job.id) is not None


@pytest.mark.parametrize("invalid_generation", [False, "0", -1])
def test_invalid_frozen_lifecycle_generation_cannot_gain_execution(repository, invalid_generation):
    job = queued(repository)
    with repository.database.sessions.begin() as session:
        row = session.get(IngestionJobRow, job.id)
        row.plan = {**row.plan, "lifecycle_generation": invalid_generation}
        # Python considers False == 0, so force a JSONB write to inject the
        # deliberately malformed persisted type rather than leaving integer 0.
        flag_modified(row, "plan")
    assert repository.claim(job.id) is None
    with repository.database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        assert row.status == "failed" and row.failure_code == "document_lifecycle_changed"


def test_final_budget_reservation_after_delete_keeps_existing_usage_unchanged(repository):
    job = queued(repository)
    claim = repository.claim(job.id)
    assert claim is not None
    budget = ModelBudget(repository.database, Decimal("1"), Decimal("1"), job.id)
    profile = make_profile("https://dashscope.aliyuncs.com", 1024)
    identifier = budget.reserve(profile, 1000, "embedding")
    with repository.database.sessions() as session:
        before = dict(
            session.execute(
                select(*ModelCallRow.__table__.columns).where(ModelCallRow.id == identifier)
            )
            .one()
            ._mapping
        )
    delete_series(repository, job.series_id)
    with pytest.raises(EmbeddingError) as caught:
        budget.reserve(profile, 1000, "embedding")
    assert caught.value.code == "document_deleted"
    with repository.database.sessions() as session:
        rows = list(
            session.execute(
                select(*ModelCallRow.__table__.columns).where(ModelCallRow.job_id == job.id)
            )
        )
        assert len(rows) == 1 and dict(rows[0]._mapping) == before


def test_restored_budget_rejects_old_generation_and_accepts_fresh_revision(repository):
    job = queued(repository)
    delete_series(repository, job.series_id)
    with repository.database.sessions.begin() as session:
        lifecycle = session.get(DocumentLifecycleRow, job.series_id)
        lifecycle.generation = 2
        lifecycle.deleted_at = lifecycle.deleted_by = None
    profile = make_profile("https://dashscope.aliyuncs.com", 1024)
    old = ModelBudget(repository.database, Decimal("1"), Decimal("1"), job.id)
    with pytest.raises(EmbeddingError) as caught:
        old.reserve(profile, 1000, "embedding")
    assert caught.value.code == "document_lifecycle_changed"
    with repository.database.sessions() as session:
        assert session.scalar(select(ModelCallRow.id).where(ModelCallRow.job_id == job.id)) is None
    fresh = repository.admit_upload(
        filename="fresh-generation.txt",
        size_bytes=3,
        sha256=sha256(b"new").hexdigest(),
        declared_content_type="text/plain",
        plan=SubmissionService(repository.database, None, repository.settings).frozen_plan(),
        series_id=job.series_id,
        expected_base_revision=1,
    ).job
    assert repository.load_internal(fresh.id).plan["lifecycle_generation"] == 2
    repository.confirm_source(fresh.id)
    assert repository.claim(fresh.id) is not None
    current = ModelBudget(repository.database, Decimal("1"), Decimal("1"), fresh.id)
    identifier = current.reserve(profile, 1000, "embedding")
    with repository.database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.job_id == fresh.id and row.status == "reserved"


def test_deleted_job_normal_reads_hide_metadata_but_admin_audit_retains_attempts(repository):
    job = queued(repository)
    delete_series(repository, job.series_id)
    for operation in (repository.get, repository.events, repository.attempts):
        with pytest.raises(APIError) as caught:
            operation(job.id)
        assert caught.value.status_code == 404
        assert caught.value.code == "ingestion_job_not_found"
    assert all(item.id != job.id for item in repository.list().items)
    assert_terminal(repository, job.id)
    audit = repository.get(job.id, include_deleted=True, series_id=job.series_id)
    assert audit.filename == job.filename and audit.failure_code == "document_deleted"
    assert [
        item.id for item in repository.list(include_deleted=True, series_id=job.series_id).items
    ] == [job.id]
    assert repository.list(include_deleted=True, series_id=uuid4()).items == []
    assert any(
        item.event_code == "document_deleted"
        for item in repository.events(job.id, include_deleted=True, series_id=job.series_id)
    )
    attempts = repository.attempts(job.id, include_deleted=True, series_id=job.series_id)
    assert len(attempts) == 1 and attempts[0].failure_code == "document_deleted"
    assert "claim_token" not in attempts[0].model_dump()
    for operation in (repository.get, repository.events, repository.attempts):
        with pytest.raises(APIError) as caught:
            operation(job.id, include_deleted=True, series_id=uuid4())
        assert caught.value.code == "ingestion_job_not_found"


@pytest.mark.parametrize("obsolete", ["deleted", "restored", "boolean", "null", "huge"])
def test_unexecutable_jobs_release_admission_capacity_and_skip_dispatch(repository, obsolete):
    repository.settings = repository.settings.model_copy(
        update={
            "ingestion_max_pending_jobs": 1,
            "ingestion_max_pending_per_organization": 1,
        }
    )
    job = queued(repository)
    if obsolete in {"deleted", "restored"}:
        delete_series(repository, job.series_id)
        if obsolete == "restored":
            with repository.database.sessions.begin() as session:
                row = session.get(DocumentLifecycleRow, job.series_id)
                row.generation = 2
                row.deleted_at = row.deleted_by = None
    else:
        invalid = {"boolean": False, "null": None, "huge": 10**100}[obsolete]
        with repository.database.sessions.begin() as session:
            row = session.get(IngestionJobRow, job.id)
            row.plan = {**row.plan, "lifecycle_generation": invalid}
            flag_modified(row, "plan")
    assert repository.reserve_dispatch() == []
    assert create(repository).status == "uploading"
