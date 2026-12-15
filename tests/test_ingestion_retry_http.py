"""Manual retries require scoped writers, byte proofs, immutable policy and finite attempts."""

from uuid import UUID, uuid4

import pytest
from sqlalchemy import select
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment
from test_ingestion_http import admission as admission
from test_ingestion_http import client_for, upload

from app.access.context import access_scope
from app.config import Settings
from app.database import IngestionAttemptRow, IngestionJobRow, KnowledgeBaseMembershipRow
from app.errors import APIError
from app.object_store import ObjectStoreError


@pytest.fixture
def recovering(admission):
    admission.settings = admission.settings.model_copy(
        update={
            "storage_enabled": True,
            "vector_enabled": True,
            "keyword_enabled": True,
            "embedding_dimensions": 1024,
        }
    )
    admission.repository.settings = admission.settings
    return admission


def failed_job(scoped, admission):
    with client_for(scoped, admission) as client:
        result = upload(client)
    assert result.status_code == 202, result.text
    job_id = UUID(result.json()["id"])
    with access_scope(scoped.editor):
        claim = admission.repository.claim(job_id)
        admission.repository.fail(job_id, claim.claim_token, "ingestion_original_unavailable")
    return job_id


def retry(client, job_id, *, key=None, body=None):
    return client.post(
        f"/api/v1/ingestion-jobs/{job_id}/retry",
        headers={"Idempotency-Key": key or f'"retry-{uuid4().hex}"'},
        json=body or {"expected_attempt_no": 1},
    )


def test_retry_byte_proof_new_attempt_and_idempotent_replay(scoped, recovering, monkeypatch):
    job_id = failed_job(scoped, recovering)
    key = f'"retry-{uuid4().hex}"'
    monkeypatch.setattr(recovering.objects, "put_if_absent", lambda *args: pytest.fail("retry PUT"))
    monkeypatch.setattr(recovering.objects, "put", lambda *args: pytest.fail("retry legacy PUT"))
    with client_for(scoped, recovering) as client:
        recovery = client.get(f"/api/v1/ingestion-jobs/{job_id}/recovery")
        assert recovery.status_code == 200 and recovery.json()["allowed"], recovery.text
        assert recovery.json()["requires_source_verification"] is False
        first = retry(client, job_id, key=key)
        assert first.status_code == 202, first.text
        assert first.json()["attempt_no"] == 2 and first.json()["source_verified"]

        def unavailable(*args):
            raise ObjectStoreError()

        monkeypatch.setattr(recovering.objects, "read", unavailable)
        replay = retry(client, job_id, key=key)
        assert replay.status_code == 200 and replay.headers["Idempotency-Replayed"] == "true"
        assert replay.json()["attempt_no"] == 2
        changed = retry(client, job_id, key=key, body={"expected_attempt_no": 2})
        assert changed.status_code == 409
    with recovering.database.sessions() as session:
        rows = session.scalars(
            select(IngestionAttemptRow).where(IngestionAttemptRow.job_id == job_id)
        ).all()
        assert [row.attempt_no for row in rows] == [1, 2]
        job = session.get(IngestionJobRow, job_id)
        assert job.plan["job_budget_cny"] == "5"


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"expected_attempt_no": 0},
        {"expected_attempt_no": True},
        {"expected_attempt_no": "1"},
        {"expected_attempt_no": 1, "force": True},
        {"expected_attempt_no": 1, "job_budget_cny": "100"},
        {"expected_attempt_no": 1, "actor_id": "override"},
        {"expected_attempt_no": 1, "source_proof": {}},
    ],
)
def test_retry_rejects_client_control_over_execution(scoped, recovering, body):
    with client_for(scoped, recovering) as client:
        result = client.post(
            f"/api/v1/ingestion-jobs/{uuid4()}/retry",
            json=body,
            headers={"Idempotency-Key": '"invalid-body-request"'},
        )
    assert result.status_code == 422


def test_retry_key_required_and_recovery_needs_writer(scoped, recovering):
    job_id = failed_job(scoped, recovering)
    path = f"/api/v1/ingestion-jobs/{job_id}"
    with client_for(scoped, recovering) as client:
        result = client.post(path + "/retry", json={"expected_attempt_no": 1})
        assert result.status_code == 400
        for query in ("force=true", "actor_id=override", "job_budget_cny=100"):
            invalid = client.post(
                path + "/retry?" + query,
                json={"expected_attempt_no": 1},
                headers={"Idempotency-Key": '"no-query-override"'},
            )
            assert invalid.status_code == 422
    with client_for(scoped, recovering, scoped.reader) as client:
        assert client.get(path + "/recovery").status_code == 403
        assert retry(client, job_id).status_code == 403
    with client_for(scoped, recovering, scoped.admin_b) as client:
        for suffix in ("/recovery", "/retry"):
            actual = client.get(path + suffix) if suffix == "/recovery" else retry(client, job_id)
            unknown = (
                client.get(f"/api/v1/ingestion-jobs/{uuid4()}" + suffix)
                if suffix == "/recovery"
                else retry(client, uuid4())
            )
            assert actual.status_code == unknown.status_code == 404
            assert actual.json() == unknown.json()


def test_old_source_callbacks_cannot_mutate_second_attempt(scoped, recovering):
    job_id = failed_job(scoped, recovering)
    with client_for(scoped, recovering) as client:
        assert retry(client, job_id).status_code == 202
    with access_scope(scoped.editor):
        for callback in (
            lambda: recovering.repository.confirm_source(job_id, expected_attempt_no=1),
            lambda: recovering.repository.source_failed(
                job_id, "ingestion_source_uncertain", uncertain=True, expected_attempt_no=1
            ),
        ):
            with pytest.raises(APIError) as caught:
                callback()
            assert caught.value.status_code == 409
        job = recovering.repository.get(job_id)
    assert job.attempt_no == 2 and job.status == "queued" and job.failure_code is None


def test_old_retry_key_reports_original_accepted_attempt_with_current_job(scoped, recovering):
    job_id = failed_job(scoped, recovering)
    key = f'"original-retry-{uuid4().hex}"'
    with client_for(scoped, recovering) as client:
        first = retry(client, job_id, key=key)
        assert first.status_code == 202 and first.headers["Ingestion-Attempt-No"] == "2"
    with access_scope(scoped.editor):
        claim = recovering.repository.claim(job_id, attempt_no=2)
        assert claim is not None
        recovering.repository.fail(job_id, claim.claim_token, "ingestion_original_unavailable")
    with client_for(scoped, recovering) as client:
        next_attempt = retry(client, job_id, body={"expected_attempt_no": 2})
        assert next_attempt.status_code == 202, next_attempt.text
        assert next_attempt.headers["Ingestion-Attempt-No"] == "3"
        replay = retry(client, job_id, key=key)
        assert replay.status_code == 200 and replay.headers["Idempotency-Replayed"] == "true"
        assert replay.headers["Ingestion-Attempt-No"] == "2"
        assert replay.json()["attempt_no"] == 3
    with recovering.database.sessions() as session:
        assert (
            len(
                session.scalars(
                    select(IngestionAttemptRow).where(IngestionAttemptRow.job_id == job_id)
                ).all()
            )
            == 3
        )


def test_stored_actor_revocation_blocks_admin_recovery(scoped, recovering):
    job_id = failed_job(scoped, recovering)
    with recovering.database.sessions.begin() as session:
        membership = session.get(
            KnowledgeBaseMembershipRow,
            (scoped.kb_a, scoped.editor.principal_id),
        )
        membership.role = "reader"
    try:
        with client_for(scoped, recovering, scoped.admin) as client:
            result = retry(client, job_id)
            assert result.status_code == 403
            assert client.get(f"/api/v1/ingestion-jobs/{job_id}/recovery").status_code == 403
    finally:
        with recovering.database.sessions.begin() as session:
            membership = session.get(
                KnowledgeBaseMembershipRow,
                (scoped.kb_a, scoped.editor.principal_id),
            )
            membership.role = "editor"


@pytest.mark.parametrize(
    "options",
    [
        {"ingestion_max_attempts": 0},
        {"ingestion_max_attempts": 11},
        {"ingestion_retry_base_seconds": 0},
        {"ingestion_retry_base_seconds": -1},
        {"ingestion_retry_max_seconds": 1},
        {"ingestion_retry_max_seconds": 0},
        {"ingestion_retry_max_seconds": -1},
        {"ingestion_retry_base_seconds": float("nan")},
        {"ingestion_retry_base_seconds": float("inf")},
        {"ingestion_retry_base_seconds": float("-inf")},
        {"ingestion_retry_base_seconds": 301},
        {"ingestion_retry_max_seconds": float("nan")},
        {"ingestion_retry_max_seconds": float("inf")},
        {"ingestion_retry_max_seconds": float("-inf")},
        {"ingestion_retry_max_seconds": 3601},
        {"ingestion_source_upload_timeout_seconds": 19},
    ],
)
def test_recovery_settings_reject_unsafe_values(options):
    with pytest.raises(ValueError):
        Settings(_env_file=None, **options)


@pytest.mark.parametrize("base, maximum", [(2, 30), (0.5, 1), (300, 3600)])
def test_retry_backoff_settings_accept_finite_bounded_values(base, maximum):
    settings = Settings(
        _env_file=None, ingestion_retry_base_seconds=base, ingestion_retry_max_seconds=maximum
    )
    assert settings.ingestion_retry_base_seconds == base
    assert settings.ingestion_retry_max_seconds == maximum
