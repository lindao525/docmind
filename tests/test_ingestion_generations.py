"""Real isolated PostgreSQL proofs for delayed delivery and outbox generation fencing."""

from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from threading import Barrier
from unittest.mock import Mock

import pytest
from sqlalchemy import func, select
from test_document_storage import environment as environment
from test_ingestion_repository import queued
from test_ingestion_repository import repository as repository

from app.database import IngestionJobEventRow, IngestionJobRow, IngestionOutboxRow
from app.errors import APIError
from app.ingestion.dispatcher import DispatchResult, run_once


@pytest.fixture
def generations(repository):
    # Recovery verifies a frozen, complete enterprise pipeline plan. These tests
    # exercise its pre-model stage; they never contact a model or native index.
    repository.settings = repository.settings.model_copy(
        update={
            "model_api_host": "https://dashscope.aliyuncs.com",
            "embedding_model": "text-embedding-v4",
            "embedding_dimensions": 1024,
            "storage_enabled": True,
            "vector_enabled": True,
            "keyword_enabled": True,
        }
    )
    return repository


def next_attempt(repository, job_id, *, claim=None):
    claim = claim or repository.claim(job_id, attempt_no=1)
    assert claim is not None
    repository.fail(job_id, claim.claim_token, "storage_unavailable")
    assert repository.schedule_safe_retry(job_id, expected_attempt_no=1) is True
    with repository.database.sessions.begin() as session:
        past = session.scalar(select(func.clock_timestamp())) - timedelta(seconds=1)
        session.get(IngestionJobRow, job_id).next_attempt_at = past
        session.get(IngestionOutboxRow, job_id).next_publish_at = past
    return claim


def raw_events(repository, job_id):
    # The public events endpoint intentionally expires current leases. Observe
    # without that maintenance side effect when proving old-message isolation.
    with repository.database.sessions() as session:
        return list(
            session.execute(
                select(
                    IngestionJobEventRow.sequence,
                    IngestionJobEventRow.attempt_no,
                    IngestionJobEventRow.event_code,
                    IngestionJobEventRow.status,
                    IngestionJobEventRow.stage,
                    IngestionJobEventRow.created_at,
                )
                .where(IngestionJobEventRow.job_id == job_id)
                .order_by(IngestionJobEventRow.sequence)
            )
        )


@pytest.mark.parametrize("current_state", ["queued", "running_expired"])
def test_delayed_attempt_one_cannot_claim_or_expire_attempt_two(generations, current_state):
    repository = generations
    job = queued(repository)
    next_attempt(repository, job.id)
    if current_state == "running_expired":
        assert repository.claim(job.id, attempt_no=2) is not None
        with repository.database.sessions.begin() as session:
            session.get(IngestionJobRow, job.id).lease_expires_at = session.scalar(
                select(func.clock_timestamp())
            ) - timedelta(seconds=1)
    before = repository.load_internal(job.id)
    events = raw_events(repository, job.id)
    assert repository.claim(job.id, attempt_no=1) is None
    assert repository.claim(job.id) is None  # Controlled legacy library default remains one.
    assert repository.load_internal(job.id) == before
    assert raw_events(repository, job.id) == events


def test_old_execution_token_cannot_advance_fail_or_heartbeat_new_attempt(generations):
    repository = generations
    job = queued(repository)
    old = next_attempt(repository, job.id)
    current = repository.claim(job.id, attempt_no=2)
    assert current is not None and current.claim_token != old.claim_token
    events = repository.events(job.id)
    for operation, args in (
        (repository.advance, (job.id, old.claim_token, "persisting")),
        (repository.fail, (job.id, old.claim_token, "old_worker_failed")),
        (repository.finish, (job.id, old.claim_token)),
    ):
        with pytest.raises(APIError) as caught:
            operation(*args)
        assert caught.value.code == "ingestion_claim_lost"
    assert repository.heartbeat(job.id, old.claim_token) is False
    assert repository.events(job.id) == events
    assert repository.load_internal(job.id).claim_token == current.claim_token


def test_same_generation_duplicate_delivery_has_one_execution_authority(generations):
    repository = generations
    job = queued(repository)
    barrier = Barrier(6)

    def claim(_):
        barrier.wait(timeout=10)
        return repository.claim(job.id, attempt_no=1)

    with ThreadPoolExecutor(max_workers=6) as pool:
        claims = [result for result in pool.map(claim, range(6)) if result is not None]
    assert len(claims) == 1
    assert sum(event.event_code == "ingestion_claimed" for event in repository.events(job.id)) == 1


@pytest.mark.parametrize("publish_fails", [False, True])
def test_dispatch_batch_ack_cannot_touch_retry_created_during_old_publish(
    generations, publish_fails
):
    repository = generations
    job = queued(repository)
    publisher = Mock()

    def publish(job_id, *, attempt_no):
        assert (job_id, attempt_no) == (job.id, 1)
        next_attempt(repository, job_id)
        if publish_fails:
            raise RuntimeError("private-broker")

    publisher.publish.side_effect = publish
    result = run_once(repository, publisher)
    assert result == DispatchResult(1, int(not publish_fails), int(publish_fails), 0)
    with repository.database.sessions() as session:
        outbox = session.get(IngestionOutboxRow, job.id)
        assert (outbox.attempt_no, outbox.state, outbox.attempts) == (2, "pending", 0)
        assert outbox.published_at is None and outbox.last_error_code is None


@pytest.mark.parametrize("ack_failure", [False, True])
def test_outbox_generation_fence_is_independent_of_lease_token(generations, ack_failure):
    repository = generations
    job = queued(repository)
    next_attempt(repository, job.id)
    dispatch = repository.reserve_dispatch()[0]
    assert dispatch.attempt_no == 2
    if ack_failure:
        repository.dispatch_failed(
            job.id, dispatch.lease_token, "old_publication_failed", expected_attempt_no=1
        )
    else:
        repository.dispatch_succeeded(job.id, dispatch.lease_token, expected_attempt_no=1)
    with repository.database.sessions() as session:
        row = session.get(IngestionOutboxRow, job.id)
        assert row.attempt_no == 2 and row.state == "pending"
        assert row.lease_token == dispatch.lease_token
        assert row.published_at is None and row.last_error_code is None


def test_model_outcome_unknown_cannot_create_automatic_generation(generations):
    repository = generations
    job = queued(repository)
    claim = repository.claim(job.id, attempt_no=1)
    repository.fail(job.id, claim.claim_token, "model_call_unknown", needs_review=True)
    events = repository.events(job.id)
    assert repository.schedule_safe_retry(job.id, expected_attempt_no=1) is False
    info = repository.get(job.id)
    assert (info.attempt_no, info.status, info.failure_code) == (
        1,
        "needs_review",
        "model_call_unknown",
    )
    assert repository.events(job.id) == events
