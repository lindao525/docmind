"""Standalone PostgreSQL outbox dispatcher, independent of Redis/Celery beat."""

import json
import signal
import threading
from dataclasses import asdict, dataclass

from app.config import Settings
from app.database import Database
from app.ingestion.repository import JobRepository
from app.ingestion.transport import BrokerPublisher
from app.observability import (
    close_runtime,
    current_runtime,
    emit_event,
    operation,
    retain_runtime,
    telemetry_scope,
)

_SERVICE = "docmind-ingestion-dispatcher"


@dataclass(frozen=True)
class DispatchResult:
    reserved: int = 0
    published: int = 0
    failed: int = 0
    acknowledgement_failed: int = 0


def run_once(
    repository: JobRepository,
    publisher: BrokerPublisher,
    *,
    limit: int = 20,
    stop: threading.Event | None = None,
) -> DispatchResult:
    """Publication is at least once; only a durable worker claim permits execution."""
    dispatches = repository.reserve_dispatch(limit=limit)
    published = failed = acknowledgement_failed = 0
    for dispatch in dispatches:
        if stop is not None and stop.is_set():
            # Unstarted reservations remain durable and become eligible after
            # their bounded lease. Finish only the publication already in flight.
            break
        parent, links = None, ()
        runtime = current_runtime()
        if runtime is not None and runtime.enabled:
            from app.observability.propagation import load_ingestion_context

            try:
                durable = load_ingestion_context(
                    repository.database, dispatch.job_id, dispatch.attempt_no
                )
                parent, links = durable.parent, durable.links
            except Exception:
                emit_event("runtime_notice", error_category="database", outcome="unavailable")
        # A persisted producer span, including a completed HTTP request, is the
        # parent. An idle poller's context must never become the job's ancestry.
        with (
            telemetry_scope(runtime, dispatch.job_id, parent, links, root=True),
            operation(
                "ingestion.dispatch", job_id=dispatch.job_id, attempt_no=dispatch.attempt_no
            ) as span,
        ):
            try:
                publisher.publish(dispatch.job_id, attempt_no=dispatch.attempt_no)
            except Exception:
                failed += 1
                span.set_outcome("failed")
                try:
                    repository.dispatch_failed(
                        dispatch.job_id,
                        dispatch.lease_token,
                        "ingestion_broker_unavailable",
                        expected_attempt_no=dispatch.attempt_no,
                    )
                except Exception:
                    # The lease will expire. Never claim success or lose the next row.
                    acknowledgement_failed += 1
            else:
                published += 1
                span.set_outcome("dispatched")
                try:
                    repository.dispatch_succeeded(
                        dispatch.job_id,
                        dispatch.lease_token,
                        expected_attempt_no=dispatch.attempt_no,
                    )
                except Exception:
                    # Redis may have accepted the task before PostgreSQL became
                    # unavailable. Lease expiry permits republish; claim deduplicates it.
                    acknowledgement_failed += 1
            emit_event("ingestion_dispatched", job_id=dispatch.job_id, outcome=span.outcome)
    return DispatchResult(len(dispatches), published, failed, acknowledgement_failed)


def main() -> int:
    stop = threading.Event()
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, lambda *_: stop.set())
    database = publisher = runtime = None
    try:
        settings = Settings()
        if not settings.ingestion_enabled or settings.database_url is None:
            print(json.dumps({"event": "ingestion_dispatcher_disabled"}), flush=True)
            return 1
        runtime = retain_runtime(settings, _SERVICE)
        database = Database(settings.database_url.get_secret_value())
        publisher = BrokerPublisher(settings)
        repository = JobRepository(database, settings)
        failures = 0
        while not stop.is_set():
            try:
                with telemetry_scope(runtime, root=True):
                    result = run_once(repository, publisher, stop=stop)
            except Exception:
                failures += 1
                print(
                    json.dumps({"event": "ingestion_dispatcher_database_unavailable"}),
                    flush=True,
                )
                stop.wait(min(30, 2 ** min(failures, 5)))
                continue
            failures = 0
            if result.reserved:
                print(json.dumps({"event": "ingestion_dispatch", **asdict(result)}), flush=True)
            stop.wait(1)
        return 0
    except Exception:
        print(json.dumps({"event": "ingestion_dispatcher_startup_failed"}), flush=True)
        return 1
    finally:
        # Cleanup failures receive the same fixed diagnostic, never exception repr.
        for resource in (publisher, database):
            if resource is not None:
                try:
                    resource.close()
                except Exception:
                    print(json.dumps({"event": "ingestion_dispatcher_cleanup_failed"}), flush=True)

        if runtime is not None:
            close_runtime(settings, _SERVICE)


if __name__ == "__main__":
    raise SystemExit(main())
