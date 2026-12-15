"""Linux prefork worker entry point; database/model clients are child-local."""

import os
from uuid import UUID

from celery.signals import worker_process_init, worker_process_shutdown

from app.config import Settings
from app.database import Database
from app.ingestion.celery_app import INGESTION_TASK, create_celery
from app.observability import close_runtime, operation, retain_runtime, telemetry_scope

# App creation only configures Celery. No PostgreSQL, Redis or model client is opened.
app = create_celery(Settings())
_child_telemetry = None
_SERVICE = "docmind-ingestion-worker"


@worker_process_init.connect(weak=False)
def initialize_child_telemetry(**_):
    """Initialize exporters after fork, once for this child's entire lifetime."""
    global _child_telemetry
    if _child_telemetry is not None and _child_telemetry[0] == os.getpid():
        return
    settings = Settings()
    runtime = retain_runtime(settings, _SERVICE)
    _child_telemetry = os.getpid(), settings, runtime


@worker_process_shutdown.connect(weak=False)
def shutdown_child_telemetry(**_):
    """Celery calls this after owned work; abrupt SIGKILL cannot flush telemetry."""
    global _child_telemetry
    entry, _child_telemetry = _child_telemetry, None
    if entry is not None and entry[0] == os.getpid():
        try:
            close_runtime(entry[1], _SERVICE)
        except Exception:
            # Process shutdown cannot replay a job to repair a telemetry export.
            pass


def _current_child_runtime():
    entry = _child_telemetry
    return entry[2] if entry is not None and entry[0] == os.getpid() else None


@app.task(bind=True, name=INGESTION_TASK, autoretry_for=(), max_retries=0)
def run_ingestion(self, job_id_str: str, attempt_no: int | None = None) -> None:
    # Celery's structured failure logs also include argument representations.
    # Replace those before parsing even a malformed/untrusted Redis payload.
    self.request.argsrepr = "[redacted]"
    self.request.kwargsrepr = "[redacted]"
    # Old Redis messages have no generation. Acknowledge them without querying
    # the current job: assigning its current attempt would revive stale work.
    if attempt_no is None:
        return
    if type(attempt_no) is not int or not 1 <= attempt_no <= 2_147_483_647:
        raise ValueError("invalid_ingestion_attempt_no") from None
    try:
        if not isinstance(job_id_str, str) or str(UUID(job_id_str)) != job_id_str:
            raise ValueError
        job_id = UUID(job_id_str)
    except (ValueError, TypeError, AttributeError):
        raise ValueError("invalid_ingestion_job_id") from None

    # Imports and all service clients live inside the prefork child invocation.
    from app.ingestion.pipeline import IngestionPipeline
    from app.ingestion.repository import JobRepository
    from app.resources.model_gate import close_resource_controller

    database = None
    try:
        settings = Settings()
        if not settings.ingestion_enabled or settings.database_url is None:
            raise RuntimeError("ingestion_disabled")
        database = Database(settings.database_url.get_secret_value())
        try:
            with telemetry_scope(_current_child_runtime(), job_id, root=True):
                pipeline = IngestionPipeline(database, settings)
                pipeline.run(job_id, attempt_no=attempt_no)
                # PostgreSQL owns retry eligibility and generation increments.
                # No message/JWT/carrier header can revive stale work.
                carrier = getattr(pipeline, "_telemetry_context", None)
                parent, links = carrier if type(carrier) is tuple else (None, ())
                with (
                    telemetry_scope(_current_child_runtime(), job_id, parent, links, root=True),
                    operation("ingestion.retry", job_id=job_id, attempt_no=attempt_no) as span,
                ):
                    scheduled = JobRepository(database, settings).schedule_safe_retry(
                        job_id, expected_attempt_no=attempt_no
                    )
                    span.set_outcome("queued" if scheduled else "ignored")
        finally:
            try:
                database.close()
            finally:
                # One child may execute many tasks, each with a fresh Settings.
                # Pipeline.run has already joined native workers and guardians.
                close_resource_controller(settings)
    except Exception:
        # Pipeline records fenced, safe failure codes in PostgreSQL. Do not replay
        # paid stages or expose a connection string through Celery exception logs.
        raise RuntimeError("ingestion_worker_failed") from None
