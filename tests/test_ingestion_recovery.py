"""Real PG/S3/Qdrant recovery, with explicitly nonsemantic paid-call doubles."""

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import SQLAlchemyError
from test_document_storage import environment as environment
from test_ingestion_pipeline import (
    make_pipeline,
    queued,
)
from test_ingestion_pipeline import (
    pipeline_settings as pipeline_settings,
)
from test_vector_storage import vectors as vectors

from app.database import (
    ContentRow,
    IngestionEmbeddingRow,
    IngestionJobRow,
    ModelCallRow,
    VectorIndexRow,
    VectorPointRow,
)
from app.documents.chunk_storage import ChunkStorage
from app.documents.models import ParsedUpload
from app.errors import APIError
from app.ingestion.recovery import RecoveryService
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionService


class UnavailableVectors:
    def build(self, *args):
        raise APIError(503, "vector_store_unavailable", "fixture unavailable")


def recovery(environment, settings):
    return RecoveryService(environment.service.database, settings, environment.service.objects)


def retry(environment, settings, identifier):
    repository = JobRepository(environment.service.database, settings)
    snapshot = repository.load_internal(identifier)
    return repository.retry(
        identifier,
        snapshot.attempt_no,
        idempotency_key_hash=sha256(uuid4().bytes).hexdigest(),
        request_sha256=sha256(f"retry:{identifier}:{snapshot.attempt_no}".encode()).hexdigest(),
        source_proof=recovery(environment, settings).probe_source(identifier),
    )


def failed_after_checkpoint(environment, settings):
    job = queued(environment, settings)
    pipeline, providers = make_pipeline(environment, settings)
    pipeline.vectors = UnavailableVectors()
    result = pipeline.run(job.id)
    assert result.status == "failed"
    assert len(providers) == len(providers[0].calls) == 1
    return job


def test_checkpoint_retry_skips_parser_and_paid_provider(
    environment, pipeline_settings, vectors, monkeypatch
):
    job = failed_after_checkpoint(environment, pipeline_settings)
    service = recovery(environment, pipeline_settings)
    decision = service.assess(job.id)
    assert decision.allowed and decision.can_automatic_retry
    assert decision.resume_from == "vector_indexing"
    assert not decision.requires_source_verification
    repository = JobRepository(environment.service.database, pipeline_settings)
    old_events = repository.events(job.id)
    accepted = retry(environment, pipeline_settings, job.id)
    assert accepted.attempt_no == 2

    def forbidden(*args, **kwargs):
        raise AssertionError("verified parse must be reused")

    monkeypatch.setattr("app.documents.parsers.Utf8TextParser.parse", forbidden)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    assert pipeline.run(job.id) is None  # Old/default delivery never means current generation.
    result = pipeline.run(job.id, attempt_no=2)
    assert result.status == "succeeded", result
    assert providers == []
    events = repository.events(job.id)
    assert events[: len(old_events)] == old_events
    assert not any(event.stage == "parsing" for event in events if event.attempt_no == 2)
    with environment.service.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count()).select_from(ModelCallRow).where(ModelCallRow.job_id == job.id)
            )
            == 1
        )


def test_materialize_commit_reply_lost_is_found_by_fixed_target_id(
    environment, pipeline_settings, vectors, monkeypatch
):
    job = queued(environment, pipeline_settings)
    materialize = environment.service.materialize

    def lost(*args, **kwargs):
        materialize(*args, **kwargs)
        raise SQLAlchemyError("fixture commit reply lost")

    monkeypatch.setattr(environment.service, "materialize", lost)
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    assert pipeline.run(job.id).status == "failed"
    assert providers == []
    repository = JobRepository(environment.service.database, pipeline_settings)
    assert repository.load_internal(job.id).result_document_id is None
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert decision.allowed and decision.resume_from == "chunking"
    retry(environment, pipeline_settings, job.id)

    def forbidden(*args, **kwargs):
        raise AssertionError("materialization must not execute twice")

    monkeypatch.setattr(environment.service, "materialize", forbidden)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    assert pipeline.run(job.id, attempt_no=2).status == "succeeded"
    assert len(providers) == 1


def test_unknown_model_without_any_ledger_still_blocks(environment, pipeline_settings):
    job = queued(environment, pipeline_settings)
    repository = JobRepository(environment.service.database, pipeline_settings)
    claim = repository.claim(job.id, 1)
    repository.advance(job.id, claim.claim_token, "parsing", embedding_started=True)
    repository.fail(job.id, claim.claim_token, "ingestion_lease_expired", needs_review=True)
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "ingestion_embedding_uncertain"
    assert not decision.can_automatic_retry
    assert not repository.schedule_safe_retry(job.id, 1)
    with pytest.raises(APIError) as refused:
        retry(environment, pipeline_settings, job.id)
    assert refused.value.code == "ingestion_embedding_uncertain"


def test_chunk_commit_reply_lost_reuses_frozen_complete_chunks(
    environment, pipeline_settings, vectors, monkeypatch
):
    job = queued(environment, pipeline_settings)
    build = ChunkStorage.build

    def lost(*args, **kwargs):
        build(*args, **kwargs)
        raise SQLAlchemyError("fixture chunk commit reply lost")

    monkeypatch.setattr(ChunkStorage, "build", lost)
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    assert pipeline.run(job.id).status == "failed"
    assert providers == []
    repository = JobRepository(environment.service.database, pipeline_settings)
    assert repository.load_internal(job.id).chunk_set_id is None
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert decision.allowed and decision.resume_from == "embedding"
    retry(environment, pipeline_settings, job.id)
    monkeypatch.setattr(ChunkStorage, "build", build)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    assert pipeline.run(job.id, attempt_no=2).status == "succeeded"
    assert len(providers[0].calls) == 1


def test_checkpoint_commit_reply_lost_resumes_without_second_model_call(
    environment, pipeline_settings, vectors, monkeypatch
):
    job = queued(environment, pipeline_settings)
    save = JobRepository.save_embeddings

    def lost(*args, **kwargs):
        save(*args, **kwargs)
        raise SQLAlchemyError("fixture checkpoint commit reply lost")

    monkeypatch.setattr(JobRepository, "save_embeddings", lost)
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    result = pipeline.run(job.id)
    assert result.status == "needs_review"
    assert len(providers[0].calls) == 1
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert decision.allowed and decision.resume_from == "vector_indexing"
    assert not decision.can_automatic_retry
    retry(environment, pipeline_settings, job.id)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    assert pipeline.run(job.id, attempt_no=2).status == "succeeded"
    assert providers == []


@pytest.mark.parametrize("metadata_state", ["ready", "failed", "building"])
def test_missing_remote_vector_points_are_replayed_from_same_checkpoint(
    environment, pipeline_settings, vectors, metadata_state
):
    class UnavailableKeywords:
        def build(self, ref):
            raise APIError(503, "keyword_store_unavailable", "fixture unavailable")

    job = queued(environment, pipeline_settings)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    pipeline.keywords = UnavailableKeywords()
    first = pipeline.run(job.id)
    assert first.status == "failed" and first.vector_index_id
    assert first.keyword_index_id is None
    assert len(providers[0].calls) == 1
    with environment.service.database.sessions.begin() as session:
        index = session.get(VectorIndexRow, first.vector_index_id)
        assert index.state == "ready"
        index.state = metadata_state
        index.failure_code = "vector_store_unavailable" if metadata_state == "failed" else None
        point = session.scalar(select(VectorPointRow).where(VectorPointRow.index_id == index.id))
        old_calls = session.scalar(
            select(func.count()).select_from(ModelCallRow).where(ModelCallRow.job_id == job.id)
        )
    assert index.collection.startswith("dmtest_")
    vectors.store._request(
        "POST",
        f"collections/{index.collection}/points/delete?wait=true",
        {"points": [str(point.id)]},
    )
    retry(environment, pipeline_settings, job.id)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    result = pipeline.run(job.id, attempt_no=2)
    assert result.status == "succeeded", result
    assert result.vector_index_id == first.vector_index_id
    assert providers == []
    with environment.service.database.sessions() as session:
        assert session.get(VectorIndexRow, first.vector_index_id).state == "ready"
        assert (
            session.scalar(
                select(func.count()).select_from(ModelCallRow).where(ModelCallRow.job_id == job.id)
            )
            == old_calls
        )


def test_known_pre_call_budget_retry_cannot_increase_frozen_job_allowance(
    environment, pipeline_settings
):
    tiny = pipeline_settings.model_copy(update={"model_job_budget_cny": Decimal("0.000001")})
    job = queued(environment, tiny)
    pipeline, providers = make_pipeline(environment, tiny)
    first = pipeline.run(job.id)
    assert first.status == "failed" and first.failure_code == "budget_exceeded"
    service = recovery(environment, pipeline_settings)
    decision = service.assess(job.id)
    assert decision.allowed and decision.reset_embedding_started
    assert not decision.can_automatic_retry
    repository = JobRepository(environment.service.database, pipeline_settings)
    assert repository.load_internal(job.id).embedding_started
    accepted = retry(environment, pipeline_settings, job.id)
    assert accepted.attempt_no == 2
    assert not repository.load_internal(job.id).embedding_started
    pipeline, _ = make_pipeline(environment, pipeline_settings)
    second = pipeline.run(job.id, attempt_no=2)
    assert second.failure_code == "budget_exceeded"
    assert second.id == first.id
    with environment.service.database.sessions() as session:
        assert not session.scalar(select(ModelCallRow.id).where(ModelCallRow.job_id == job.id))
    assert any(
        event.event_code == "ingestion_precall_budget_failure_verified"
        for event in repository.events(job.id)
    )


@pytest.mark.parametrize("state", ["uploading", "needs_review"])
def test_source_upload_readback_recovery_creates_fresh_fenced_attempt(
    environment, pipeline_settings, vectors, state
):
    database = environment.service.database
    repository = JobRepository(database, pipeline_settings)
    plan = SubmissionService(database, environment.service.objects, pipeline_settings).frozen_plan()
    content = b"source upload reply unknown"
    job = repository.create_upload(
        filename="source.txt",
        size_bytes=len(content),
        sha256=sha256(content).hexdigest(),
        declared_content_type="text/plain",
        plan=plan,
    )
    snapshot = repository.load_internal(job.id)
    environment.service.objects.put_if_absent(snapshot.object_key, content, snapshot.source_sha256)
    if state == "needs_review":
        repository.source_failed(job.id, "ingestion_source_uncertain", uncertain=True)
    else:
        with database.sessions.begin() as session:
            session.get(IngestionJobRow, job.id).created_at -= timedelta(seconds=61)
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert decision.allowed and decision.resume_from == "parsing"
    assert not decision.can_automatic_retry
    accepted = retry(environment, pipeline_settings, job.id)
    assert accepted.attempt_no == 2 and accepted.source_verified
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    assert pipeline.run(job.id, attempt_no=2).status == "succeeded"
    assert len(providers[0].calls) == 1


@pytest.mark.parametrize("damage", ["missing", "hash", "dimensions", "nonfinite"])
def test_corrupt_checkpoint_never_reembeds(environment, pipeline_settings, damage):
    job = failed_after_checkpoint(environment, pipeline_settings)
    database = environment.service.database
    with database.sessions.begin() as session:
        item = session.scalar(
            select(IngestionEmbeddingRow).where(IngestionEmbeddingRow.job_id == job.id)
        )
        if damage == "missing":
            session.delete(item)
        elif damage == "hash":
            item.text_sha256 = "0" * 64
        elif damage == "dimensions":
            item.vector = [1.0]
        else:
            # JSONB permits enormous numeric literals; Python decodes this as inf.
            # Persist a string to exercise strict numeric rejection without NaN JSON.
            item.vector = ["NaN"] + [0.0] * 1023
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert not decision.allowed
    assert not decision.can_automatic_retry
    assert decision.blocked_reason in {
        "ingestion_checkpoint_invalid",
        "ingestion_artifact_mismatch",
    }
    with pytest.raises(APIError):
        retry(environment, pipeline_settings, job.id)


def test_source_proof_rejects_tamper_stale_or_changed_attempt(environment, pipeline_settings):
    job = failed_after_checkpoint(environment, pipeline_settings)
    service = recovery(environment, pipeline_settings)
    proof = service.probe_source(job.id)
    database = environment.service.database
    with database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        now = datetime.now(UTC)
        assert proof.validate_for(row, now)
        assert not replace(proof, attempt_no=2).validate_for(row, now)
        assert not replace(proof, verified_at=now - timedelta(seconds=61)).validate_for(row, now)
    snapshot = JobRepository(database, pipeline_settings).load_internal(job.id)
    environment.service.objects.put(
        snapshot.object_key, b"tampered", sha256(b"tampered").hexdigest()
    )
    decision = service.assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "original_integrity_error"


def test_source_missing_and_materialized_conflict_block_without_repair(
    environment, pipeline_settings
):
    job = failed_after_checkpoint(environment, pipeline_settings)
    database = environment.service.database
    repository = JobRepository(database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    with database.sessions.begin() as session:
        content = session.get(ContentRow, snapshot.target_document_id)
        original = content.text
        content.text = "corrupted content"
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "content_structure_mismatch"
    with database.sessions() as session:
        assert session.get(ContentRow, snapshot.target_document_id).text == "corrupted content"
    with database.sessions.begin() as session:
        session.get(ContentRow, snapshot.target_document_id).text = original
    objects = environment.service.objects
    objects.client.delete_object(Bucket=objects.bucket, Key=snapshot.object_key)
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert not decision.allowed and decision.blocked_reason == "original_missing"


@pytest.mark.parametrize(
    "code", ["invalid_encoding", "original_integrity_error", "permission_denied", "budget_exceeded"]
)
def test_nontransient_errors_never_automatically_retry(environment, pipeline_settings, code):
    job = queued(environment, pipeline_settings)
    repository = JobRepository(environment.service.database, pipeline_settings)
    claim = repository.claim(job.id, 1)
    repository.fail(job.id, claim.claim_token, code)
    decision = recovery(environment, pipeline_settings).assess(job.id)
    assert decision.allowed
    assert not decision.can_automatic_retry
    assert not repository.schedule_safe_retry(job.id, 1)


def test_completed_parse_validation_is_read_only(environment, pipeline_settings, monkeypatch):
    job = queued(environment, pipeline_settings)
    repository = JobRepository(environment.service.database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    content = b"pipeline document"
    parsed = environment.service.parsers.find(".txt").parse(content)
    environment.service.materialize(
        ParsedUpload(
            snapshot.filename,
            content,
            snapshot.declared_content_type,
            parsed,
            snapshot.source_sha256,
        ),
        document_id=snapshot.target_document_id,
        object_key=snapshot.object_key,
        knowledge_base_id=snapshot.knowledge_base_id,
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("readback never writes original bytes")

    monkeypatch.setattr(environment.service.objects, "put", forbidden)
    result = environment.service.validate_materialized(
        snapshot.target_document_id,
        organization_id=snapshot.organization_id,
        knowledge_base_id=snapshot.knowledge_base_id,
        object_key=snapshot.object_key,
        filename=snapshot.filename,
        size_bytes=snapshot.source_size_bytes,
        sha256=snapshot.source_sha256,
        declared_content_type=snapshot.declared_content_type,
    )
    assert result.id == snapshot.target_document_id
