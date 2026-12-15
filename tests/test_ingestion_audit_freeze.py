"""Closed attempt evidence survives retries and newly learned audit extensions."""

from copy import deepcopy

import pytest
from sqlalchemy import select
from test_document_storage import environment as environment
from test_ingestion_attempts_idempotency import (
    SOURCE,
    proof,
    retry_values,
    running,
)
from test_ingestion_attempts_idempotency import (
    attempts as attempts,
)

from app.database import ChunkRow, IngestionAttemptRow
from app.documents.chunk_storage import ChunkStorage
from app.documents.models import ParsedUpload
from app.embeddings.contracts import EmbeddedItem


def complete_attempt(repository, job_id, attempt_no):
    with repository.database.sessions() as session:
        return deepcopy(
            dict(
                session.execute(
                    select(*IngestionAttemptRow.__table__.columns).where(
                        IngestionAttemptRow.job_id == job_id,
                        IngestionAttemptRow.attempt_no == attempt_no,
                    )
                )
                .one()
                ._mapping
            )
        )


@pytest.mark.parametrize("needs_review", [False, True])
def test_closed_attempt_snapshot_and_columns_stay_frozen_through_retry_two_and_three(
    attempts,
    environment,
    needs_review,
):
    claim = running(attempts, environment)
    parsed = environment.service.parsers.find(".md").parse(SOURCE)
    document = environment.service.materialize(
        ParsedUpload(claim.filename, SOURCE, "text/markdown", parsed, claim.source_sha256),
        document_id=claim.target_document_id,
        object_key=claim.object_key,
        knowledge_base_id=claim.knowledge_base_id,
    )
    attempts.advance(claim.id, claim.claim_token, "chunking", result_document_id=document.id)
    chunks = ChunkStorage(attempts.database, attempts.settings).build(document.id).chunk_set
    attempts.advance(
        claim.id, claim.claim_token, "embedding", chunk_set_id=chunks.id, embedding_started=True
    )
    with attempts.database.sessions() as session:
        rows = session.scalars(select(ChunkRow).where(ChunkRow.chunk_set_id == chunks.id)).all()
        vectors = [EmbeddedItem(str(row.id), row.sha256, (1.0,) + (0.0,) * 1023) for row in rows]
    attempts.save_embeddings(claim.id, claim.claim_token, vectors)
    attempts.fail(
        claim.id, claim.claim_token, "vector_store_unavailable", needs_review=needs_review
    )
    with attempts.database.sessions.begin() as session:
        history = session.get(IngestionAttemptRow, (claim.id, 1))
        history.artifact_snapshot = {
            **history.artifact_snapshot,
            "source_verified_at": "2020-01-02T03:04:05+00:00",
            "source_audit_backfill": {
                "migration": "0012_attempt_source_audit",
                "origin": "legacy_derived",
                "fresh_s3_scan": False,
                "verification_time_basis": "legacy_current_job_timestamp",
            },
            "unknown_future_extension": {"audit": ["preserve", {"version": 7}]},
        }
    first = complete_attempt(attempts, claim.id, 1)
    assert first["finished_at"] is not None
    assert first["artifact_snapshot"]["embedding_started"] is True
    assert first["artifact_snapshot"]["embedding_complete"] is True

    attempts.retry(
        claim.id, 1, source_proof=proof(attempts, environment, claim.id), **retry_values(claim.id)
    )
    assert complete_attempt(attempts, claim.id, 1) == first
    second_claim = attempts.claim(claim.id, attempt_no=2)
    assert second_claim is not None and second_claim.embedding_complete
    current = complete_attempt(attempts, claim.id, 2)
    assert current["status"] == "running" and current["started_at"] is not None
    assert current["finished_at"] is None
    assert current["artifact_snapshot"]["source_verified_at"] != "2020-01-02T03:04:05+00:00"
    attempts.fail(claim.id, second_claim.claim_token, "keyword_store_unavailable")
    with attempts.database.sessions.begin() as session:
        history = session.get(IngestionAttemptRow, (claim.id, 2))
        history.artifact_snapshot = {
            **history.artifact_snapshot,
            "second_generation_extension": {"keep": True},
        }
    second = complete_attempt(attempts, claim.id, 2)
    assert second["status"] == "failed" and second["finished_at"] is not None
    assert second["failure_code"] == "keyword_store_unavailable"

    attempts.retry(
        claim.id,
        2,
        source_proof=proof(attempts, environment, claim.id),
        **retry_values(claim.id, 2),
    )
    assert complete_attempt(attempts, claim.id, 1) == first
    assert complete_attempt(attempts, claim.id, 2) == second
    third_claim = attempts.claim(claim.id, attempt_no=3)
    assert third_claim is not None
    attempts.fail(claim.id, third_claim.claim_token, "storage_unavailable")
    third = complete_attempt(attempts, claim.id, 3)
    assert third["status"] == "failed" and third["finished_at"] is not None
    assert third["claim_token"] == third_claim.claim_token
    assert complete_attempt(attempts, claim.id, 1) == first
    assert complete_attempt(attempts, claim.id, 2) == second
    events = attempts.events(claim.id)
    assert [
        event.attempt_no for event in events if event.event_code == "ingestion_retry_requested"
    ] == [1, 2]
    assert [
        event.attempt_no for event in events if event.event_code == "ingestion_retry_scheduled"
    ] == [2, 3]
