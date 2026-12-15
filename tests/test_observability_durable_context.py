"""Real isolated PG/S3 admission captures one immutable context per attempt."""

from sqlalchemy import select
from test_document_storage import environment as environment
from test_ingestion_pipeline import pipeline_settings as pipeline_settings
from test_ingestion_pipeline import queued

from app.database import DocumentMaintenanceRow, IngestionAttemptRow
from app.documents.lifecycle import LifecycleService
from app.ingestion.repository import JobRepository
from app.observability.propagation import load_ingestion_context, load_maintenance_context

FIRST = "00-" + "1" * 32 + "-" + "2" * 16 + "-01"
SECOND = "00-" + "3" * 32 + "-" + "4" * 16 + "-01"


def test_attempt_retry_captures_new_parent_and_links_immutable_old_context(
    environment, pipeline_settings, monkeypatch
):
    database = environment.service.database
    monkeypatch.setattr("app.ingestion.repository.capture_traceparent", lambda: FIRST)
    job = queued(environment, pipeline_settings)
    repository = JobRepository(database, pipeline_settings)
    assert load_ingestion_context(database, job.id, 1).parent == FIRST
    claim = repository.claim(job.id, 1)
    repository.fail(job.id, claim.claim_token, "storage_unavailable")
    with database.sessions() as session:
        old = session.get(IngestionAttemptRow, (job.id, 1))
        original = {column.name: getattr(old, column.name) for column in old.__table__.columns}
    monkeypatch.setattr("app.ingestion.repository.capture_traceparent", lambda: SECOND)
    assert repository.schedule_safe_retry(job.id, 1)
    assert load_ingestion_context(database, job.id, 2).parent == SECOND
    assert load_ingestion_context(database, job.id, 2).links == (FIRST,)
    with database.sessions() as session:
        old = session.get(IngestionAttemptRow, (job.id, 1))
        retained = {column.name: getattr(old, column.name) for column in old.__table__.columns}
        assert retained == original
        current = session.get(IngestionAttemptRow, (job.id, 2))
        assert "telemetry_parent" not in current.artifact_snapshot
    assert load_ingestion_context(database, job.id, 99).parent is None


def test_maintenance_capture_dedup_does_not_rewrite_parent(
    environment, pipeline_settings, monkeypatch
):
    database = environment.service.database
    job = queued(environment, pipeline_settings)
    series_id = JobRepository(database, pipeline_settings).load_internal(job.id).series_id
    lifecycle = LifecycleService(database)
    monkeypatch.setattr("app.documents.lifecycle.capture_traceparent", lambda: FIRST)
    first = lifecycle.request_maintenance(series_id, "check", 0)
    monkeypatch.setattr("app.documents.lifecycle.capture_traceparent", lambda: SECOND)
    duplicate = lifecycle.request_maintenance(series_id, "check", 0)
    assert first.id == duplicate.id
    assert load_maintenance_context(database, first.id).parent == FIRST
    with database.sessions() as session:
        row = session.scalar(
            select(DocumentMaintenanceRow).where(DocumentMaintenanceRow.id == first.id)
        )
        assert row.telemetry_link is None
        assert "telemetry_parent" not in row.result
