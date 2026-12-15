"""Real isolated PostgreSQL tests for durable admission, fencing and outbox recovery.

No Redis, model endpoint or native index is faked into a successful ingestion result.
The imported fixture migrates a fresh schema twice and owns its S3 bucket cleanup.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import pytest
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import delete, event, func, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment

from app.access.context import access_scope, legacy_context
from app.database import (
    ChunkRow,
    IngestionEmbeddingRow,
    IngestionJobRow,
    IngestionOutboxRow,
    KnowledgeBaseMembershipRow,
)
from app.documents.chunk_storage import ChunkStorage
from app.documents.models import ParsedUpload
from app.embeddings.contracts import EmbeddedItem
from app.errors import APIError
from app.ingestion.dispatcher import run_once
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionService

SOURCE = ("# 虚构任务\n企业知识库的入库任务必须记录原文件、权限与审计。\n" * 12).encode()


@pytest.fixture
def repository(environment):
    settings = environment.settings.model_copy(
        update={
            "embedding_dimensions": 64,
            "chunk_max_chars": 96,
            "chunk_overlap_chars": 12,
            "ingestion_max_pending_jobs": 100,
            "ingestion_max_pending_per_organization": 100,
        }
    )
    repository = JobRepository(environment.service.database, settings)
    yield repository
    # Every row here belongs to this module's isolated schema, never development data.
    with repository.database.sessions.begin() as session:
        session.execute(delete(IngestionJobRow))


def create(repository, *, knowledge_base_id=None, plan=None):
    if plan is None:
        plan = SubmissionService(repository.database, None, repository.settings).frozen_plan()
    return repository.create_upload(
        filename="fictional-policy.md",
        size_bytes=len(SOURCE),
        sha256=sha256(SOURCE).hexdigest(),
        declared_content_type="text/markdown",
        knowledge_base_id=knowledge_base_id,
        plan=plan,
    )


def queued(repository):
    job = create(repository)
    return repository.confirm_source(job.id)


def claimed(repository):
    job = queued(repository)
    claim = repository.claim(job.id)
    assert claim is not None
    return claim


def assert_code(code, operation, *args, **kwargs):
    with pytest.raises(APIError) as error:
        operation(*args, **kwargs)
    assert error.value.code == code
    return error.value


def materialize_chunks(repository, environment, claim):
    """Use the same durable document and immutable chunk APIs as the worker."""
    parsed = environment.service.parsers.find(".md").parse(SOURCE)
    upload = ParsedUpload(
        claim.filename,
        SOURCE,
        "text/markdown",
        parsed,
        sha256(SOURCE).hexdigest(),
    )
    environment.service.objects.put(claim.object_key, SOURCE, claim.source_sha256)
    document = environment.service.materialize(
        upload,
        document_id=claim.target_document_id,
        object_key=claim.object_key,
        knowledge_base_id=claim.knowledge_base_id,
    )
    repository.advance(
        claim.id,
        claim.claim_token,
        "chunking",
        result_document_id=document.id,
    )
    chunks = ChunkStorage(repository.database, repository.settings).build(document.id).chunk_set
    repository.advance(
        claim.id,
        claim.claim_token,
        "embedding",
        chunk_set_id=chunks.id,
        embedding_started=True,
    )
    with repository.database.sessions() as session:
        return [
            EmbeddedItem(
                str(row.id),
                row.sha256,
                (1.0,) + (0.0,) * (repository.settings.embedding_dimensions - 1),
            )
            for row in (session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunks.id)))
        ]


def due(repository, job_id, *, expire_lease=False):
    with repository.database.sessions.begin() as session:
        row = session.get(IngestionOutboxRow, job_id)
        now = session.scalar(select(func.clock_timestamp()))
        row.next_publish_at = now - timedelta(seconds=1)
        if expire_lease:
            row.lease_expires_at = now - timedelta(seconds=1)


def test_source_intent_and_frozen_plan_are_committed_before_dispatch(repository):
    plan = SubmissionService(repository.database, None, repository.settings).frozen_plan()
    job = create(repository, plan=plan)
    plan["embedding_profile"]["revision"] = "later-configuration"
    with repository.database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        assert row.status == "uploading" and row.stage == "source_upload"
        assert (
            row.source_size_bytes == len(SOURCE) and row.source_sha256 == sha256(SOURCE).hexdigest()
        )
        assert row.organization_id == legacy_context().organization_id
        assert row.principal_id == legacy_context().principal_id
        assert row.object_key.endswith(f"/documents/{job.target_document_id}/original")
        assert row.plan["embedding_profile"]["revision"] != "later-configuration"
        assert row.plan["embedding_profile"]["dimensions"] == 64
        assert session.get(IngestionOutboxRow, job.id) is None
    assert repository.claim(job.id) is None
    assert repository.reserve_dispatch() == []


@pytest.mark.parametrize("field,value", [("size_bytes", 0), ("sha256", ""), ("sha256", "g" * 64)])
def test_invalid_source_never_admitted(repository, field, value):
    values = dict(
        filename="source.md",
        size_bytes=1,
        sha256="a" * 64,
        declared_content_type=None,
        plan=SubmissionService(repository.database, None, repository.settings).frozen_plan(),
    )
    values[field] = value
    assert_code("ingestion_source_invalid", repository.create_upload, **values)
    with repository.database.sessions() as session:
        assert session.scalar(select(func.count()).select_from(IngestionJobRow)) == 0


def test_database_enforces_job_scope_and_actor_ownership(repository, scoped):
    job = create(repository)
    for changes in (
        {"organization_id": scoped.organization_b},
        {"knowledge_base_id": scoped.kb_b},
        {"principal_id": scoped.admin_b.principal_id},
    ):
        with pytest.raises(IntegrityError), repository.database.sessions.begin() as session:
            row = session.get(IngestionJobRow, job.id)
            for key, value in changes.items():
                setattr(row, key, value)
            session.flush()
    assert repository.get(job.id).status == "uploading"


@pytest.mark.parametrize("limit_scope", ["global", "organization"])
def test_parallel_admission_never_exceeds_capacity(repository, scoped, limit_scope):
    repository.settings = repository.settings.model_copy(
        update={
            "ingestion_max_pending_jobs": 3 if limit_scope == "global" else 100,
            "ingestion_max_pending_per_organization": 3 if limit_scope == "organization" else 100,
        }
    )
    barrier = Barrier(8)

    def submit(index):
        barrier.wait(timeout=10)
        context = scoped.admin_b if limit_scope == "global" and index % 2 else legacy_context()
        with access_scope(context):
            try:
                return create(repository).id
            except APIError as error:
                assert error.status_code == 429 and error.code == "ingestion_capacity_exceeded"
                return None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(submit, range(8)))
    assert sum(result is not None for result in results) == 3
    with repository.database.sessions() as session:
        assert session.scalar(select(func.count()).select_from(IngestionJobRow)) == 3


def test_kb_readers_share_job_visibility_but_foreign_scopes_get_404(repository, scoped):
    with access_scope(scoped.admin):
        public = create(repository)
        private = create(repository, knowledge_base_id=scoped.kb_private)
    with access_scope(scoped.reader):
        assert repository.get(public.id).id == public.id
        assert repository.events(public.id)[0].sequence == 1
        assert {job.id for job in repository.list().items} == {public.id}
        assert_code("ingestion_job_not_found", repository.get, private.id)
        assert_code("ingestion_job_not_found", repository.events, private.id)
        assert_code("knowledge_base_write_forbidden", repository.confirm_source, public.id)
    with access_scope(scoped.admin_b):
        assert_code("ingestion_job_not_found", repository.get, public.id)
        assert_code("ingestion_job_not_found", repository.confirm_source, public.id)
        assert repository.list().items == []


def test_source_confirmation_and_outbox_and_event_roll_back_together(repository, monkeypatch):
    job = create(repository)
    original_event = repository._event

    def fail_after_flush(session, row, code):
        original_event(session, row, code)
        session.flush()
        if code == "ingestion_source_accepted":
            raise SQLAlchemyError("injected transaction failure")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "_event", fail_after_flush)
        with pytest.raises(SQLAlchemyError):
            repository.confirm_source(job.id)
    assert repository.get(job.id).status == "uploading"
    assert [event.event_code for event in repository.events(job.id)] == ["ingestion_upload_created"]
    with repository.database.sessions() as session:
        assert session.get(IngestionOutboxRow, job.id) is None
    assert repository.confirm_source(job.id).status == "queued"
    before_events = repository.events(job.id)
    with repository.database.sessions() as session:
        before_outbox = session.get(IngestionOutboxRow, job.id)
        outbox_values = {
            column.name: getattr(before_outbox, column.name)
            for column in IngestionOutboxRow.__table__.columns
        }
    assert repository.confirm_source(job.id).status == "queued"
    assert repository.events(job.id) == before_events
    with repository.database.sessions() as session:
        after_outbox = session.get(IngestionOutboxRow, job.id)
        assert {
            column.name: getattr(after_outbox, column.name)
            for column in IngestionOutboxRow.__table__.columns
        } == outbox_values
    assert len(repository.events(job.id)) == 2


def test_parallel_delivery_claims_once_and_terminal_jobs_never_reexecute(repository):
    job = queued(repository)
    barrier = Barrier(8)

    def claim(_):
        barrier.wait(timeout=10)
        return repository.claim(job.id)

    with ThreadPoolExecutor(max_workers=8) as pool:
        claims = [result for result in pool.map(claim, range(8)) if result is not None]
    assert len(claims) == 1
    assert repository.claim(job.id) is None
    repository.fail(job.id, claims[0].claim_token, "test_stopped")
    assert repository.claim(job.id) is None
    second = claimed(repository)
    repository.fail(second.id, second.claim_token, "uncertain_billable_result", needs_review=True)
    assert repository.claim(second.id) is None
    assert repository.reserve_dispatch() == []
    with repository.database.sessions() as session:
        assert session.get(IngestionOutboxRow, job.id).state == "claimed"
    sequences = [event.sequence for event in repository.events(job.id)]
    assert sequences == list(range(1, len(sequences) + 1))


def test_revoked_actor_cannot_advance_but_fenced_worker_records_failure(repository, scoped):
    with access_scope(scoped.editor):
        claim = claimed(repository)
    with repository.database.sessions.begin() as session:
        membership = session.get(
            KnowledgeBaseMembershipRow,
            (
                scoped.kb_a,
                scoped.editor.principal_id,
            ),
        )
        membership.active = False
    try:
        error = assert_code(
            "knowledge_base_not_found",
            repository.advance,
            claim.id,
            claim.claim_token,
            "persisting",
        )
        assert error.status_code == 404
        failed = repository.fail(claim.id, claim.claim_token, "ingestion_actor_access_revoked")
        assert failed.status == "failed"
        assert repository.claim(claim.id) is None
    finally:
        with repository.database.sessions.begin() as session:
            session.get(
                KnowledgeBaseMembershipRow,
                (
                    scoped.kb_a,
                    scoped.editor.principal_id,
                ),
            ).active = True


def test_revoked_actor_is_rejected_before_execution_claim(repository, scoped):
    with access_scope(scoped.editor):
        job = queued(repository)
    membership_key = (scoped.kb_a, scoped.editor.principal_id)
    with repository.database.sessions.begin() as session:
        session.get(KnowledgeBaseMembershipRow, membership_key).active = False
    try:
        assert repository.claim(job.id) is None
        snapshot = repository.load_internal(job.id)
        assert snapshot.status == "failed"
        assert snapshot.failure_code == "ingestion_actor_access_revoked"
        assert snapshot.started_at is None and snapshot.embedding_started is False
        assert repository.claim(job.id) is None
        with repository.database.sessions() as session:
            assert session.get(IngestionOutboxRow, job.id).state == "claimed"
    finally:
        with repository.database.sessions.begin() as session:
            session.get(KnowledgeBaseMembershipRow, membership_key).active = True


def test_expired_execution_lease_is_review_only_and_cannot_be_revived(repository):
    claim = claimed(repository)
    with repository.database.sessions.begin() as session:
        row = session.get(IngestionJobRow, claim.id)
        row.lease_expires_at = session.scalar(select(func.clock_timestamp())) - timedelta(seconds=1)
    assert repository.heartbeat(claim.id, claim.claim_token) is False
    assert_code(
        "ingestion_claim_lost", repository.advance, claim.id, claim.claim_token, "persisting"
    )
    info = repository.get(claim.id)
    assert info.status == "needs_review" and info.failure_code == "ingestion_lease_expired"
    assert repository.claim(claim.id) is None
    assert repository.heartbeat(claim.id, claim.claim_token) is False
    assert repository.reserve_dispatch() == []
    assert_code("ingestion_claim_lost", repository.fail, claim.id, claim.claim_token, "too_late")


def test_wrong_fencing_token_cannot_mutate_running_job(repository):
    claim = claimed(repository)
    token = uuid4()
    assert repository.heartbeat(claim.id, token) is False
    assert_code("ingestion_claim_lost", repository.advance, claim.id, token, "persisting")
    assert_code("ingestion_claim_lost", repository.finish, claim.id, token)
    assert_code("ingestion_claim_lost", repository.fail, claim.id, token, "wrong_worker")
    assert repository.get(claim.id).stage == "parsing"
    assert repository.heartbeat(claim.id, claim.claim_token) is True


@pytest.mark.parametrize("invalid", ["missing", "duplicate", "hash", "dimension", "nan", "boolean"])
def test_checkpoint_rejects_partial_or_corrupt_embeddings(repository, environment, invalid):
    claim = claimed(repository)
    items = materialize_chunks(repository, environment, claim)
    assert len(items) > 1
    corrupt = list(items)
    if invalid == "missing":
        corrupt.pop()
    elif invalid == "duplicate":
        corrupt.append(items[0])
    elif invalid == "hash":
        corrupt[0] = replace(items[0], text_sha256="0" * 64)
    elif invalid == "dimension":
        corrupt[0] = replace(items[0], vector=(1.0,))
    elif invalid == "nan":
        corrupt[0] = replace(items[0], vector=(float("nan"),) + items[0].vector[1:])
    else:
        corrupt[0] = replace(items[0], vector=(True,) + items[0].vector[1:])
    assert_code(
        "ingestion_checkpoint_invalid",
        repository.save_embeddings,
        claim.id,
        claim.claim_token,
        corrupt,
    )
    assert repository.load_embeddings(claim.id) == []
    assert repository.load_internal(claim.id).embedding_complete is False
    repository.save_embeddings(claim.id, claim.claim_token, items)
    assert {item.key: item for item in repository.load_embeddings(claim.id)} == {
        item.key: item for item in items
    }
    assert repository.load_internal(claim.id).embedding_complete is True
    assert_code(
        "ingestion_checkpoint_invalid",
        repository.save_embeddings,
        claim.id,
        claim.claim_token,
        items,
    )


def test_checkpoint_vectors_and_completion_event_commit_atomically(repository, environment):
    claim = claimed(repository)
    items = materialize_chunks(repository, environment, claim)

    def fail_before_commit(session, flush_context, instances):
        if any(isinstance(row, IngestionEmbeddingRow) for row in session.new):
            raise SQLAlchemyError("injected vector checkpoint failure")

    event.listen(repository.database.sessions.class_, "before_flush", fail_before_commit)
    try:
        with pytest.raises(SQLAlchemyError):
            repository.save_embeddings(claim.id, claim.claim_token, items)
    finally:
        event.remove(repository.database.sessions.class_, "before_flush", fail_before_commit)
    assert repository.load_embeddings(claim.id) == []
    assert repository.load_internal(claim.id).embedding_complete is False
    assert "ingestion_embeddings_saved" not in [
        event.event_code for event in repository.events(claim.id)
    ]
    repository.save_embeddings(claim.id, claim.claim_token, items)
    assert len(repository.load_embeddings(claim.id)) == len(items)


def test_finish_requires_owned_ready_artifact_chain(repository, environment, scoped):
    claim = claimed(repository)
    assert_code("ingestion_artifact_mismatch", repository.finish, claim.id, claim.claim_token)
    assert_code(
        "ingestion_artifact_mismatch",
        repository.advance,
        claim.id,
        claim.claim_token,
        "chunking",
        result_document_id=scoped.documents["foreign"],
    )
    assert repository.load_internal(claim.id).result_document_id is None
    items = materialize_chunks(repository, environment, claim)
    repository.save_embeddings(claim.id, claim.claim_token, items)
    assert_code("ingestion_artifact_mismatch", repository.finish, claim.id, claim.claim_token)
    assert_code(
        "ingestion_artifact_mismatch",
        repository.advance,
        claim.id,
        claim.claim_token,
        "vector_indexing",
        vector_index_id=uuid4(),
    )
    assert repository.load_internal(claim.id).vector_index_id is None
    assert repository.get(claim.id).status == "running"


@pytest.mark.parametrize("ack_committed", [False, True])
def test_outbox_unknown_pg_ack_republishes_but_execution_claim_is_once(
    repository,
    monkeypatch,
    ack_committed,
):
    job = queued(repository)

    class Publisher:
        calls = []

        def publish(self, job_id, attempt_no=1):
            assert attempt_no == 1
            self.calls.append(job_id)

    publisher = Publisher()

    original_ack = repository.dispatch_succeeded

    def lost_ack(*args, **kwargs):
        if ack_committed:
            original_ack(*args, **kwargs)
        raise SQLAlchemyError("injected lost PostgreSQL acknowledgement")

    with monkeypatch.context() as patch:
        patch.setattr(repository, "dispatch_succeeded", lost_ack)
        result = run_once(repository, publisher)
    assert result.published == 1 and result.acknowledgement_failed == 1
    assert repository.reserve_dispatch() == []
    due(repository, job.id, expire_lease=True)
    assert run_once(repository, publisher).published == 1
    assert publisher.calls == [job.id, job.id]
    first = repository.claim(job.id)
    assert first is not None and repository.claim(job.id) is None
    due(repository, job.id)
    assert repository.reserve_dispatch() == []


def test_published_unclaimed_job_retries_on_schedule_and_old_ack_is_fenced(repository):
    job = queued(repository)
    barrier = Barrier(4)

    def reserve(_):
        barrier.wait(timeout=10)
        return repository.reserve_dispatch()

    with ThreadPoolExecutor(max_workers=4) as pool:
        reservations = [item for batch in pool.map(reserve, range(4)) for item in batch]
    assert len(reservations) == 1
    dispatch = reservations[0]
    repository.dispatch_succeeded(job.id, dispatch.lease_token)
    with repository.database.sessions() as session:
        row = session.get(IngestionOutboxRow, job.id)
        assert row.state == "published" and row.attempts == 1
        assert (row.next_publish_at - row.published_at).total_seconds() == (
            repository.settings.ingestion_dispatch_interval_seconds
        )
    assert repository.reserve_dispatch() == []
    due(repository, job.id)
    new_dispatch = repository.reserve_dispatch()[0]
    assert new_dispatch.lease_token != dispatch.lease_token
    repository.dispatch_failed(job.id, dispatch.lease_token, "stale_ack")
    with repository.database.sessions() as session:
        row = session.get(IngestionOutboxRow, job.id)
        assert row.lease_token == new_dispatch.lease_token and row.last_error_code is None
    repository.dispatch_succeeded(job.id, new_dispatch.lease_token)
    assert repository.claim(job.id) is not None


def test_dispatch_failure_backs_off_and_sanitizes_exception_body(repository):
    job = queued(repository)
    secret = "redis://private:password@host/0 SOURCE_RAW_SECRET"

    class Publisher:
        def publish(self, job_id, attempt_no=1):
            assert attempt_no == 1
            raise RuntimeError(secret)

    result = run_once(repository, Publisher())
    assert result.failed == 1 and result.published == 0
    public_job = repository.get(job.id)
    assert public_job.status == "queued" and public_job.delivery_state == "pending"
    assert public_job.dispatch_attempts == 1
    assert public_job.last_dispatch_error_code == "ingestion_broker_unavailable"
    with repository.database.sessions() as session:
        row = session.get(IngestionOutboxRow, job.id)
        assert row.state == "pending" and row.last_error_code == "ingestion_broker_unavailable"
        assert row.lease_token is None and row.lease_expires_at is None
        now = session.scalar(select(func.clock_timestamp()))
        assert 0 < (row.next_publish_at - now).total_seconds() <= 2
    assert repository.reserve_dispatch() == []
    claim = repository.claim(job.id)
    repository.fail(job.id, claim.claim_token, secret)
    public = repository.get(job.id).model_dump_json()
    audit = " ".join(event.model_dump_json() for event in repository.events(job.id))
    assert "ingestion_internal_error" in public and secret not in public + audit
    for forbidden in ("object_key", "plan", "claim_token", "vector", "principal_id"):
        assert f'"{forbidden}"' not in public + audit


def test_events_are_serialized_for_concurrent_fenced_writes(repository):
    claim = claimed(repository)
    barrier = Barrier(6)

    def advance(_):
        barrier.wait(timeout=10)
        return repository.advance(claim.id, claim.claim_token, "persisting")

    with ThreadPoolExecutor(max_workers=6) as pool:
        assert len(list(pool.map(advance, range(6)))) == 6
    events = repository.events(claim.id)
    assert [event.sequence for event in events] == list(range(1, len(events) + 1))
    assert len([event for event in events if event.event_code == "ingestion_persisting"]) == 6


def test_downgrade_refuses_to_erase_durable_jobs(repository):
    job = create(repository)
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    with pytest.raises(
        RuntimeError,
        match="durable ingestion jobs exist|backfilled source audit evidence exists",
    ):
        with repository.database.engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, "0009_knowledge_scopes")
    assert repository.get(job.id).status == "uploading"
    with repository.database.sessions() as session:
        assert (
            session.scalar(text("SELECT version_num FROM alembic_version"))
            == ScriptDirectory.from_config(config).get_current_head()
        )
