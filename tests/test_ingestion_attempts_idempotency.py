"""Real PostgreSQL/S3 proofs for request arbitration and bounded recovery.

Every schema, bucket and native index namespace comes from isolated integration
fixtures. No model call, production migration or broker is used. Nonsemantic
vectors are explicit fixtures, published through real Qdrant/OpenSearch services.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import delete, func, select, update
from sqlalchemy.exc import IntegrityError
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment
from test_keyword_integration import keywords as keywords
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.database import (
    ChunkRow,
    DocumentRevisionRow,
    DocumentSeriesRow,
    IngestionAttemptRow,
    IngestionIdempotencyRow,
    IngestionJobEventRow,
    IngestionJobRow,
    IngestionOutboxRow,
    KeywordIndexRow,
    KnowledgeBaseMembershipRow,
    ModelCallRow,
    VectorIndexRow,
    VectorPointRow,
)
from app.documents.chunk_storage import ChunkStorage
from app.documents.models import ParsedUpload
from app.embeddings.contracts import EmbeddedItem, EmbeddingProfile
from app.errors import APIError
from app.ingestion.idempotency import request_fingerprint
from app.ingestion.recovery import RecoveryService
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionService
from app.retrieval.models import IndexReference

SOURCE = ("# 恢复审计\n同一请求只接收一次，恢复保留每一代执行记录。\n" * 8).encode()


@pytest.fixture
def attempts(environment):
    settings = environment.settings.model_copy(
        update={
            "embedding_model": "text-embedding-v4",
            "embedding_dimensions": 1024,
            "model_api_host": "https://dashscope.aliyuncs.com",
            "storage_enabled": True,
            "vector_enabled": True,
            "keyword_enabled": True,
            "ingestion_max_attempts": 3,
            "ingestion_max_pending_jobs": 100,
            "ingestion_max_pending_per_organization": 100,
        }
    )
    repository = JobRepository(environment.service.database, settings)
    yield repository
    # This module's schema is isolated. Cascades retain no tasks between tests.
    with repository.database.sessions.begin() as session:
        session.execute(delete(IngestionJobRow))


def digest(value=None):
    return sha256((value or uuid4().hex).encode()).hexdigest()


def admission_values(repository, **changes):
    values = {
        "filename": "audit.md",
        "size_bytes": len(SOURCE),
        "sha256": sha256(SOURCE).hexdigest(),
        "declared_content_type": "text/markdown",
        "plan": SubmissionService(repository.database, None, repository.settings).frozen_plan(),
        "idempotency_key_hash": digest(),
    }
    values.update(changes)
    # Use the production canonical fingerprint helper on client semantics. The
    # repository accepts that opaque digest, independently of server plan changes.
    values["request_sha256"] = request_fingerprint(
        {
            key: str(value)
            for key, value in values.items()
            if key not in {"plan", "idempotency_key_hash"}
        }
    )
    return values


def admitted(repository, **changes):
    return repository.admit_upload(**admission_values(repository, **changes))


def running(repository, environment, **changes):
    job = admitted(repository, **changes).job
    snapshot = repository.load_internal(job.id)
    environment.service.objects.put(snapshot.object_key, SOURCE, snapshot.source_sha256)
    repository.confirm_source(job.id)
    claim = repository.claim(job.id, attempt_no=1)
    assert claim is not None
    return claim


def failed(repository, environment, *, code="storage_unavailable", **changes):
    claim = running(repository, environment, **changes)
    repository.fail(claim.id, claim.claim_token, code)
    return claim


def proof(repository, environment, job_id):
    return RecoveryService(
        repository.database, repository.settings, environment.service.objects
    ).probe_source(job_id)


def retry_values(job_id, attempt_no=1, **changes):
    values = {
        "idempotency_key_hash": digest(),
        "request_sha256": request_fingerprint(
            {"job_id": str(job_id), "expected_attempt_no": attempt_no}
        ),
    }
    values.update(changes)
    return values


def assert_error(code, action, *args, **kwargs):
    with pytest.raises(APIError) as caught:
        action(*args, **kwargs)
    assert caught.value.code == code
    return caught.value


def counts(repository):
    with repository.database.sessions() as session:
        return {
            model.__tablename__: session.scalar(select(func.count()).select_from(model))
            for model in (
                IngestionJobRow,
                DocumentSeriesRow,
                DocumentRevisionRow,
                IngestionAttemptRow,
                IngestionIdempotencyRow,
            )
        }


def audit(repository, job_id):
    """Compare complete durable rows, including timestamps and all lease fields."""
    with repository.database.sessions() as session:
        result = {}
        for model in (
            IngestionJobRow,
            IngestionAttemptRow,
            IngestionJobEventRow,
            IngestionOutboxRow,
            IngestionIdempotencyRow,
        ):
            identity = model.id if model is IngestionJobRow else model.job_id
            rows = session.execute(select(*model.__table__.columns).where(identity == job_id)).all()
            result[model.__tablename__] = sorted([dict(row._mapping) for row in rows], key=repr)
        return result


def make_due(repository, job_id):
    with repository.database.sessions.begin() as session:
        past = session.scalar(select(func.clock_timestamp())) - timedelta(seconds=1)
        session.get(IngestionJobRow, job_id).next_attempt_at = past
        session.get(IngestionOutboxRow, job_id).next_publish_at = past


def second_generation_checkpoint(repository, environment):
    """Materialize real source/chunks and persist explicit nonsemantic vectors.

    The task is never marked succeeded. Recovery must pass the production
    checkpoint policy before the second fenced generation can be claimed.
    """
    claim = running(repository, environment)
    parsed = environment.service.parsers.find(".md").parse(SOURCE)
    document = environment.service.materialize(
        ParsedUpload(claim.filename, SOURCE, "text/markdown", parsed, claim.source_sha256),
        document_id=claim.target_document_id,
        object_key=claim.object_key,
        knowledge_base_id=claim.knowledge_base_id,
    )
    repository.advance(claim.id, claim.claim_token, "chunking", result_document_id=document.id)
    chunks = ChunkStorage(repository.database, repository.settings).build(document.id).chunk_set
    repository.advance(
        claim.id, claim.claim_token, "embedding", chunk_set_id=chunks.id, embedding_started=True
    )
    with repository.database.sessions() as session:
        rows = session.scalars(
            select(ChunkRow).where(ChunkRow.chunk_set_id == chunks.id).order_by(ChunkRow.ordinal)
        ).all()
        items = [EmbeddedItem(str(row.id), row.sha256, (1.0,) + (0.0,) * 1023) for row in rows]
    repository.save_embeddings(claim.id, claim.claim_token, items)
    repository.fail(claim.id, claim.claim_token, "vector_store_unavailable")
    repository.retry(
        claim.id,
        1,
        source_proof=proof(repository, environment, claim.id),
        **retry_values(claim.id),
    )
    current = repository.claim(claim.id, attempt_no=2)
    assert current is not None and current.embedding_complete
    assert current.stage == "vector_indexing"
    return current, items


def publish_vector(repository, vectors, claim, items):
    profile = EmbeddingProfile.model_validate(claim.plan["embedding_profile"])
    return vectors.build(claim.target_document_id, claim.chunk_set_id, profile, items).index


def bind_native_indexes(repository, vectors, keywords, claim, items):
    """Publish real external artifacts before binding either ready metadata ID."""
    vector = publish_vector(repository, vectors, claim, items)
    repository.advance(claim.id, claim.claim_token, "keyword_indexing", vector_index_id=vector.id)
    keyword = keywords.build(
        IndexReference(
            document_id=claim.target_document_id,
            chunk_set_id=claim.chunk_set_id,
            index_id=vector.id,
        )
    )
    repository.advance(claim.id, claim.claim_token, "keyword_indexing", keyword_index_id=keyword.id)
    return vector, keyword


def index_audit(repository, vector_id, keyword_id=None):
    with repository.database.sessions() as session:
        return {
            "vector": dict(
                session.execute(
                    select(*VectorIndexRow.__table__.columns).where(VectorIndexRow.id == vector_id)
                )
                .one()
                ._mapping
            ),
            "points": [
                dict(row._mapping)
                for row in session.execute(
                    select(*VectorPointRow.__table__.columns)
                    .where(VectorPointRow.index_id == vector_id)
                    .order_by(VectorPointRow.ordinal)
                )
            ],
            "keyword": (
                dict(
                    session.execute(
                        select(*KeywordIndexRow.__table__.columns).where(
                            KeywordIndexRow.id == keyword_id
                        )
                    )
                    .one()
                    ._mapping
                )
                if keyword_id is not None
                else None
            ),
        }


def test_five_concurrent_identical_requests_allocate_one_complete_identity(attempts):
    values, barrier = admission_values(attempts), Barrier(5)
    before = counts(attempts)

    def submit(_):
        barrier.wait(timeout=15)
        with access_scope(legacy_context()):
            return attempts.admit_upload(**values)

    with ThreadPoolExecutor(max_workers=5) as pool:
        admissions = list(pool.map(submit, range(5)))
    assert sum(result.created for result in admissions) == 1
    assert len({result.job.id for result in admissions}) == 1
    assert len({result.job.series_id for result in admissions}) == 1
    assert len({result.job.revision_id for result in admissions}) == 1
    assert {result.attempt_no for result in admissions} == {1}
    after = counts(attempts)
    assert {name: after[name] - count for name, count in before.items()} == {
        name: 1 for name in before
    }
    assert [event.event_code for event in attempts.events(admissions[0].job.id)] == [
        "ingestion_upload_created"
    ]


def test_same_key_different_request_conflicts_without_mutation(attempts):
    values = admission_values(attempts)
    first = attempts.admit_upload(**values)
    before, count_before = audit(attempts, first.job.id), counts(attempts)
    changed = {**values, "filename": "another.md", "request_sha256": digest("another-request")}
    error = assert_error("ingestion_idempotency_conflict", attempts.admit_upload, **changed)
    assert error.status_code == 409
    assert audit(attempts, first.job.id) == before
    assert counts(attempts) == count_before


def test_replay_still_requires_current_write_grant(attempts, scoped):
    values = admission_values(attempts, knowledge_base_id=scoped.kb_a)
    with access_scope(scoped.editor):
        first = attempts.admit_upload(**values)
    before = audit(attempts, first.job.id)
    identity = (scoped.kb_a, scoped.editor.principal_id)
    with attempts.database.sessions.begin() as session:
        session.get(KnowledgeBaseMembershipRow, identity).role = "reader"
    try:
        with access_scope(scoped.editor):
            assert_error("knowledge_base_write_forbidden", attempts.admit_upload, **values)
    finally:
        with attempts.database.sessions.begin() as session:
            session.get(KnowledgeBaseMembershipRow, identity).role = "editor"
    assert audit(attempts, first.job.id) == before


def test_equal_keys_from_different_callers_never_borrow_execution_actor(attempts, scoped):
    values = admission_values(attempts, knowledge_base_id=scoped.kb_a)
    with access_scope(scoped.editor):
        first = attempts.admit_upload(**values)
    with access_scope(scoped.admin):
        second = attempts.admit_upload(**values)
    assert first.created and second.created and first.job.id != second.job.id
    with attempts.database.sessions() as session:
        assert session.get(IngestionJobRow, first.job.id).principal_id == scoped.editor.principal_id
        assert session.get(IngestionJobRow, second.job.id).principal_id == scoped.admin.principal_id
        records = session.scalars(
            select(IngestionIdempotencyRow).where(
                IngestionIdempotencyRow.key_hash == values["idempotency_key_hash"]
            )
        ).all()
        assert {record.principal_id for record in records} == {
            scoped.editor.principal_id,
            scoped.admin.principal_id,
        }


def test_existing_request_replays_when_admission_capacity_is_full(attempts):
    values = admission_values(attempts)
    first = attempts.admit_upload(**values)
    attempts.settings = attempts.settings.model_copy(
        update={"ingestion_max_pending_jobs": 1, "ingestion_max_pending_per_organization": 1}
    )
    before = audit(attempts, first.job.id)
    assert_error("ingestion_capacity_exceeded", admitted, attempts)
    replay = attempts.admit_upload(**values)
    assert replay.job.id == first.job.id and not replay.created
    assert audit(attempts, first.job.id) == before


def test_replay_uses_original_frozen_plan_after_server_defaults_change(attempts):
    values = admission_values(attempts)
    first = attempts.admit_upload(**values)
    before = audit(attempts, first.job.id), counts(attempts)
    attempts.settings = attempts.settings.model_copy(
        update={"chunk_max_chars": 100, "chunk_overlap_chars": 100}
    )
    service = SubmissionService(attempts.database, None, attempts.settings)
    replay = attempts.admit_upload(**{**values, "plan": service.frozen_plan})
    assert not replay.created and replay.job.id == first.job.id
    assert_error(
        "invalid_chunk_policy",
        attempts.admit_upload,
        **{**values, "plan": service.frozen_plan, "idempotency_key_hash": digest()},
    )
    assert (audit(attempts, first.job.id), counts(attempts)) == before


def test_revision_replay_precedes_changed_base_revision_check(attempts):
    initial = admitted(attempts).job
    values = admission_values(
        attempts,
        operation="ingestion_revision",
        series_id=initial.series_id,
        expected_base_revision=1,
    )
    revision = attempts.admit_upload(**values)
    assert revision.job.revision_no == 2
    assert_error(
        "document_revision_conflict",
        attempts.admit_upload,
        **{**values, "idempotency_key_hash": digest()},
    )
    before = audit(attempts, revision.job.id), counts(attempts)
    replay = attempts.admit_upload(**values)
    assert not replay.created and replay.job.id == revision.job.id
    assert (audit(attempts, revision.job.id), counts(attempts)) == before


def test_repeated_source_confirmation_preserves_events_and_outbox(attempts):
    job = admitted(attempts).job
    accepted = attempts.confirm_source(job.id, expected_attempt_no=1)
    before = audit(attempts, job.id)
    assert attempts.confirm_source(job.id, expected_attempt_no=1) == accepted
    assert audit(attempts, job.id) == before
    assert len(before["ingestion_outbox"]) == 1
    assert [event.event_code for event in attempts.events(job.id)] == [
        "ingestion_upload_created",
        "ingestion_source_accepted",
    ]


@pytest.mark.parametrize("same_key", [True, False])
def test_four_concurrent_manual_recoveries_create_only_one_generation(
    attempts, environment, same_key
):
    old = failed(attempts, environment)
    evidence = proof(attempts, environment, old.id)
    barrier, shared = Barrier(4), retry_values(old.id)

    def recover(index):
        values = shared if same_key else retry_values(old.id)
        barrier.wait(timeout=15)
        with access_scope(legacy_context()):
            try:
                return attempts.retry_admission(old.id, 1, source_proof=evidence, **values)
            except APIError as error:
                assert not same_key and error.code == "ingestion_attempt_conflict"
                return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(recover, range(4)))
    successes = [result for result in results if result is not None]
    assert len(successes) == (4 if same_key else 1)
    assert sum(result.created for result in successes) == 1
    assert {result.attempt_no for result in successes} == {2}
    assert attempts.get(old.id).attempt_no == 2
    with attempts.database.sessions() as session:
        history = session.scalars(
            select(IngestionAttemptRow)
            .where(IngestionAttemptRow.job_id == old.id)
            .order_by(IngestionAttemptRow.attempt_no)
        ).all()
        assert [(row.attempt_no, row.trigger, row.status) for row in history] == [
            (1, "initial", "failed"),
            (2, "manual", "queued"),
        ]
        assert history[0].claim_token == old.claim_token
        assert history[0].failure_code == "storage_unavailable"
        assert history[0].finished_at is not None
    assert (
        sum(event.event_code == "ingestion_retry_scheduled" for event in attempts.events(old.id))
        == 1
    )


@pytest.mark.parametrize("expected", [True, False, 1.0, "1", None, 0, 2])
def test_manual_recovery_requires_strict_integer_compare_and_swap(attempts, environment, expected):
    old = failed(attempts, environment)
    before = audit(attempts, old.id)
    assert_error(
        "ingestion_attempt_conflict",
        attempts.retry,
        old.id,
        expected,
        source_proof=proof(attempts, environment, old.id),
        **retry_values(old.id),
    )
    assert audit(attempts, old.id) == before


def test_retry_key_replays_existing_attempt_after_live_state_changes(attempts, environment):
    old = failed(attempts, environment)
    values = retry_values(old.id)
    first = attempts.retry_admission(
        old.id, 1, source_proof=proof(attempts, environment, old.id), **values
    )
    claim = attempts.claim(old.id, attempt_no=2)
    assert claim is not None
    attempts.fail(old.id, claim.claim_token, "parser_invalid")
    before = audit(attempts, old.id)
    replay = attempts.retry_admission(old.id, 1, **values)
    assert replay.job.id == old.id and replay.attempt_no == first.attempt_no == 2
    assert not replay.created and replay.job.status == "failed"
    assert audit(attempts, old.id) == before
    assert_error(
        "ingestion_idempotency_conflict",
        attempts.retry,
        old.id,
        2,
        **{**values, "request_sha256": request_fingerprint({"expected_attempt_no": 2})},
    )
    assert audit(attempts, old.id) == before


def test_late_upload_callbacks_cannot_modify_recovered_generation(attempts, environment):
    job = admitted(attempts).job
    snapshot = attempts.load_internal(job.id)
    environment.service.objects.put(snapshot.object_key, SOURCE, snapshot.source_sha256)
    attempts.source_failed(job.id, "object_write_failed", expected_attempt_no=1)
    recovered = attempts.retry(
        job.id, 1, source_proof=proof(attempts, environment, job.id), **retry_values(job.id)
    )
    assert recovered.attempt_no == 2 and recovered.source_verified
    before = audit(attempts, job.id)
    assert_error("ingestion_source_state_conflict", attempts.confirm_source, job.id)
    assert_error(
        "ingestion_source_state_conflict",
        attempts.source_failed,
        job.id,
        "late_object_failure",
        expected_attempt_no=1,
    )
    assert audit(attempts, job.id) == before


def test_three_attempt_limit_preserves_identity_budget_history_and_event_prefix(
    attempts, environment
):
    old = failed(attempts, environment)
    original = attempts.load_internal(old.id)
    initial_attempt = audit(attempts, old.id)["ingestion_attempts"][0]
    old_events = attempts.events(old.id)
    assert [event.event_code for event in old_events] == [
        "ingestion_upload_created",
        "ingestion_source_accepted",
        "ingestion_claimed",
        "storage_unavailable",
    ]
    assert attempts.schedule_safe_retry(old.id, expected_attempt_no=1)
    make_due(attempts, old.id)
    second = attempts.claim(old.id, attempt_no=2)
    assert second is not None
    attempts.fail(old.id, second.claim_token, "parser_invalid")
    third = attempts.retry(
        old.id,
        2,
        source_proof=proof(attempts, environment, old.id),
        **retry_values(old.id, 2),
    )
    assert third.attempt_no == 3 and third.max_attempts == 3
    current = attempts.claim(old.id, attempt_no=3)
    assert current is not None
    attempts.fail(old.id, current.claim_token, "storage_unavailable")
    before = audit(attempts, old.id)
    assert (
        next(row for row in before["ingestion_attempts"] if row["attempt_no"] == 1)
        == initial_attempt
    )
    assert attempts.schedule_safe_retry(old.id, expected_attempt_no=3) is False
    assert_error(
        "ingestion_attempts_exhausted",
        attempts.retry,
        old.id,
        3,
        source_proof=proof(attempts, environment, old.id),
        **retry_values(old.id, 3),
    )
    assert audit(attempts, old.id) == before
    final = attempts.load_internal(old.id)
    for name in ("id", "target_document_id", "series_id", "revision_id", "revision_no", "plan"):
        assert getattr(final, name) == getattr(original, name)
    assert final.embedding_started is original.embedding_started is False
    assert final.embedding_complete is original.embedding_complete is False
    with attempts.database.sessions() as session:
        history = session.scalars(
            select(IngestionAttemptRow)
            .where(IngestionAttemptRow.job_id == old.id)
            .order_by(IngestionAttemptRow.attempt_no)
        ).all()
        assert [(row.attempt_no, row.trigger, row.status) for row in history] == [
            (1, "initial", "failed"),
            (2, "automatic", "failed"),
            (3, "manual", "failed"),
        ]
        assert [row.failure_code for row in history] == [
            "storage_unavailable",
            "parser_invalid",
            "storage_unavailable",
        ]
        assert len({row.claim_token for row in history}) == 3
        assert history[1].requested_by is None
        assert history[2].requested_by == legacy_context().principal_id
        assert all(row.finished_at is not None for row in history)
        assert session.scalar(select(func.count()).select_from(ModelCallRow)) == 0
    events = attempts.events(old.id)
    assert events[: len(old_events)] == old_events
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert {event.attempt_no for event in events} == {1, 2, 3}


@pytest.mark.parametrize(
    "code,allowed",
    [("storage_unavailable", True), ("parser_invalid", False), ("model_call_unknown", False)],
)
def test_automatic_retry_requires_whitelist_and_uses_bounded_jitter(
    attempts, environment, code, allowed
):
    old = failed(attempts, environment, code=code)
    before = audit(attempts, old.id)
    with attempts.database.sessions() as session:
        start = session.scalar(select(func.clock_timestamp()))
    assert attempts.schedule_safe_retry(old.id, expected_attempt_no=1) is allowed
    if not allowed:
        assert audit(attempts, old.id) == before
        return
    with attempts.database.sessions() as session:
        end = session.scalar(select(func.clock_timestamp()))
        row = session.get(IngestionJobRow, old.id)
        outbox = session.get(IngestionOutboxRow, old.id)
        assert row.attempt_no == outbox.attempt_no == 2
        assert start <= row.next_attempt_at <= end + timedelta(seconds=2)
        assert outbox.next_publish_at == row.next_attempt_at
        assert row.claim_token is None and outbox.lease_token is None
        assert session.scalar(select(func.count()).select_from(ModelCallRow)) == 0


@pytest.mark.parametrize("state", ["queued", "running"])
def test_active_jobs_cannot_be_recovered_or_lose_claim(attempts, environment, state):
    claim = running(attempts, environment)
    if state == "queued":
        attempts.fail(claim.id, claim.claim_token, "storage_unavailable")
        attempts.retry(
            claim.id,
            1,
            source_proof=proof(attempts, environment, claim.id),
            **retry_values(claim.id),
        )
    expected = attempts.get(claim.id).attempt_no
    before = audit(attempts, claim.id)
    assert_error(
        "ingestion_retry_state_conflict",
        attempts.retry,
        claim.id,
        expected,
        source_proof=proof(attempts, environment, claim.id),
        **retry_values(claim.id, expected),
    )
    assert attempts.schedule_safe_retry(claim.id, expected_attempt_no=expected) is False
    assert audit(attempts, claim.id) == before


def test_repository_rechecks_recovery_policy_instead_of_trusting_source_proof(
    attempts, environment
):
    old = failed(attempts, environment)
    with attempts.database.sessions.begin() as session:
        session.get(IngestionJobRow, old.id).embedding_started = True
    before = audit(attempts, old.id)
    assert_error(
        "ingestion_embedding_uncertain",
        attempts.retry,
        old.id,
        1,
        source_proof=proof(attempts, environment, old.id),
        **retry_values(old.id),
    )
    assert attempts.schedule_safe_retry(old.id, expected_attempt_no=1) is False
    assert audit(attempts, old.id) == before


@pytest.mark.parametrize(
    "unknown", [{"force": True}, {"source_verified": True}, {"resume_from": "complete"}]
)
def test_recovery_cannot_accept_undocumented_bypass_arguments(attempts, environment, unknown):
    old = failed(attempts, environment)
    before = audit(attempts, old.id)
    with pytest.raises(TypeError):
        attempts.retry(old.id, 1, **retry_values(old.id), **unknown)
    assert audit(attempts, old.id) == before


def test_duck_typed_source_proof_cannot_authorize_recovery(attempts, environment):
    class UnverifiedProof:
        @staticmethod
        def validate_for(row, now):
            return True

    old = failed(attempts, environment)
    before = audit(attempts, old.id)
    assert_error(
        "ingestion_source_verification_required",
        attempts.retry,
        old.id,
        1,
        source_proof=UnverifiedProof(),
        **retry_values(old.id),
    )
    assert audit(attempts, old.id) == before


@pytest.mark.parametrize(
    "field",
    [
        "job_id",
        "attempt_no",
        "object_key",
        "source_sha256",
        "source_size_bytes",
        "row_updated_at",
        "expired",
        "future",
    ],
)
def test_source_proof_is_bound_to_job_generation_target_bytes_and_fresh_snapshot(
    attempts, environment, field
):
    old = failed(attempts, environment)
    evidence = proof(attempts, environment, old.id)
    changes = {
        "job_id": uuid4(),
        "attempt_no": 2,
        "object_key": evidence.object_key.replace(str(old.target_document_id), str(uuid4())),
        "source_sha256": digest("other-source"),
        "source_size_bytes": len(SOURCE) + 1,
        "row_updated_at": evidence.row_updated_at - timedelta(seconds=1),
        "expired": evidence.verified_at - timedelta(seconds=61),
        "future": evidence.verified_at + timedelta(seconds=61),
    }
    damaged = replace(
        evidence,
        **{("verified_at" if field in {"expired", "future"} else field): changes[field]},
    )
    before = audit(attempts, old.id)
    assert_error(
        "ingestion_source_verification_required",
        attempts.retry,
        old.id,
        1,
        source_proof=damaged,
        **retry_values(old.id),
    )
    assert audit(attempts, old.id) == before


def test_manual_recovery_requires_both_current_caller_and_stored_actor_write(
    attempts, environment, scoped
):
    with access_scope(scoped.editor):
        old = failed(attempts, environment, knowledge_base_id=scoped.kb_a)
        evidence = proof(attempts, environment, old.id)
    before = audit(attempts, old.id)
    with access_scope(scoped.reader):
        assert_error(
            "knowledge_base_write_forbidden",
            attempts.retry,
            old.id,
            1,
            source_proof=evidence,
            **retry_values(old.id),
        )
    identity = (scoped.kb_a, scoped.editor.principal_id)
    with attempts.database.sessions.begin() as session:
        session.get(KnowledgeBaseMembershipRow, identity).active = False
    try:
        with access_scope(scoped.admin):
            error = assert_error(
                "knowledge_base_not_found",
                attempts.retry,
                old.id,
                1,
                source_proof=evidence,
                **retry_values(old.id),
            )
            assert error.status_code == 404
            assert_error("knowledge_base_not_found", attempts.get_for_recovery, old.id)
    finally:
        with attempts.database.sessions.begin() as session:
            session.get(KnowledgeBaseMembershipRow, identity).active = True
    assert audit(attempts, old.id) == before


def test_future_retry_is_not_dispatched_or_claimed_before_due(attempts, environment):
    old = failed(attempts, environment)
    assert attempts.schedule_safe_retry(old.id, expected_attempt_no=1)
    with attempts.database.sessions.begin() as session:
        future = session.scalar(select(func.clock_timestamp())) + timedelta(minutes=5)
        session.get(IngestionJobRow, old.id).next_attempt_at = future
        session.get(IngestionOutboxRow, old.id).next_publish_at = future
    before = audit(attempts, old.id)
    assert attempts.reserve_dispatch() == []
    assert attempts.claim(old.id, attempt_no=2) is None
    assert audit(attempts, old.id) == before
    make_due(attempts, old.id)
    current = attempts.claim(old.id, attempt_no=2)
    assert current is not None
    assert attempts.claim(old.id, attempt_no=2) is None


def test_attempt_metadata_rejects_unknown_job_and_nonpositive_generation(attempts):
    job = admitted(attempts).job
    for job_id, attempt_no in [(uuid4(), 1), (job.id, 0)]:
        with pytest.raises(IntegrityError), attempts.database.sessions.begin() as session:
            session.add(
                IngestionAttemptRow(
                    job_id=job_id,
                    attempt_no=attempt_no,
                    trigger="manual",
                    status="queued",
                    stage="parsing",
                    resume_from="parsing",
                    artifact_snapshot={},
                )
            )
            session.flush()
    with attempts.database.sessions() as session:
        assert session.scalar(select(func.count()).select_from(IngestionAttemptRow)) == 1


@pytest.mark.parametrize("kind", ["vector", "keyword"])
@pytest.mark.parametrize("state", ["building", "failed"])
def test_repair_cannot_bind_a_new_nonready_index_output(
    attempts, environment, vectors, keywords, kind, state
):
    claim, items = second_generation_checkpoint(attempts, environment)
    vector = publish_vector(attempts, vectors, claim, items)
    keyword_id = None
    if kind == "vector":
        with attempts.database.sessions.begin() as session:
            session.get(VectorIndexRow, vector.id).state = state
        stage, output = "vector_indexing", {"vector_index_id": vector.id}
    else:
        attempts.advance(claim.id, claim.claim_token, "keyword_indexing", vector_index_id=vector.id)
        keyword = keywords.build(
            IndexReference(
                document_id=claim.target_document_id,
                chunk_set_id=claim.chunk_set_id,
                index_id=vector.id,
            )
        )
        keyword_id = keyword.id
        with attempts.database.sessions.begin() as session:
            session.get(KeywordIndexRow, keyword.id).state = state
        stage, output = "keyword_indexing", {"keyword_index_id": keyword.id}
    before = audit(attempts, claim.id), index_audit(attempts, vector.id, keyword_id)
    assert_error(
        "ingestion_artifact_mismatch",
        attempts.advance,
        claim.id,
        claim.claim_token,
        stage,
        **output,
    )
    assert (audit(attempts, claim.id), index_audit(attempts, vector.id, keyword_id)) == before


@pytest.mark.parametrize("kind", ["vector", "keyword"])
@pytest.mark.parametrize("state", ["building", "failed"])
def test_finish_never_publishes_a_nonready_bound_index(
    attempts, environment, vectors, keywords, kind, state
):
    claim, items = second_generation_checkpoint(attempts, environment)
    vector, keyword = bind_native_indexes(attempts, vectors, keywords, claim, items)
    with attempts.database.sessions.begin() as session:
        model, identifier = (
            (VectorIndexRow, vector.id) if kind == "vector" else (KeywordIndexRow, keyword.id)
        )
        session.get(model, identifier).state = state
    before = audit(attempts, claim.id), index_audit(attempts, vector.id, keyword.id)
    assert_error("ingestion_artifact_mismatch", attempts.finish, claim.id, claim.claim_token)
    assert (audit(attempts, claim.id), index_audit(attempts, vector.id, keyword.id)) == before
    with attempts.database.sessions() as session:
        series = session.get(DocumentSeriesRow, claim.series_id)
        assert series.current_revision_no == 0 and series.current_revision_id is None
        assert session.get(DocumentRevisionRow, claim.revision_id).state == "pending"


@pytest.mark.parametrize(
    "damage",
    [
        "vector_manifest",
        "vector_profile",
        "vector_point_hash",
        "vector_point_value",
        "vector_point_boolean",
        "vector_point_missing",
        "keyword_manifest",
        "keyword_namespace",
    ],
)
def test_repair_rejects_corrupt_bound_index_metadata_and_points_without_mutation(
    attempts, environment, vectors, keywords, damage
):
    claim, items = second_generation_checkpoint(attempts, environment)
    vector, keyword = bind_native_indexes(attempts, vectors, keywords, claim, items)
    with attempts.database.sessions.begin() as session:
        vector_row = session.get(VectorIndexRow, vector.id)
        keyword_row = session.get(KeywordIndexRow, keyword.id)
        point = session.scalar(
            select(VectorPointRow)
            .where(VectorPointRow.index_id == vector.id)
            .order_by(VectorPointRow.ordinal)
        )
        if damage.startswith("keyword_"):
            keyword_row.state = "failed"
            if damage == "keyword_manifest":
                keyword_row.manifest_sha256 = digest("wrong-keyword-manifest")
            else:
                keyword_row.index_name += "_unrelated_namespace"
        else:
            vector_row.state = "failed"
            if damage == "vector_manifest":
                vector_row.manifest_sha256 = digest("wrong-vector-manifest")
            elif damage == "vector_profile":
                vector_row.profile_sha256 = digest("other-profile")
            elif damage == "vector_point_hash":
                point.text_sha256 = digest("another-source")
            elif damage == "vector_point_value":
                point.vector = [0.5] + [0.0] * 1023
            elif damage == "vector_point_boolean":
                # Python considers True == 1.0; assigning this JSON list through
                # ORM dirty comparison would silently skip the intended damage.
                session.execute(
                    update(VectorPointRow)
                    .where(VectorPointRow.id == point.id)
                    .values(vector=[True] + [0.0] * 1023)
                )
            else:
                session.delete(point)
    before = audit(attempts, claim.id), index_audit(attempts, vector.id, keyword.id)
    if damage == "vector_point_boolean":
        assert type(before[1]["points"][0]["vector"][0]) is bool
    assert_error(
        "ingestion_artifact_mismatch",
        attempts.advance,
        claim.id,
        claim.claim_token,
        "keyword_indexing",
    )
    assert (audit(attempts, claim.id), index_audit(attempts, vector.id, keyword.id)) == before
    # Refusing repair must retain the same live fence, never forge completion.
    assert attempts.load_internal(claim.id).claim_token == claim.claim_token
    assert attempts.get(claim.id).status == "running"
