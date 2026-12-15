"""Read only internal, durable trace carriers without acquiring execution locks.

NULL legacy rows remain NULL. This module must never infer historical parents or
read arbitrary job plans/results as carriers. Incoming HTTP headers are unrelated.
"""

from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select

from app.database import Database, DocumentMaintenanceRow, IngestionAttemptRow
from app.observability import validate_traceparent


@dataclass(frozen=True)
class DurableTraceContext:
    parent: str | None = None
    link: str | None = None

    @property
    def links(self) -> tuple[str, ...]:
        return (self.link,) if self.link else ()


def _context(row) -> DurableTraceContext:
    if row is None:
        return DurableTraceContext()
    parent, link = row
    return DurableTraceContext(
        parent if validate_traceparent(parent) else None,
        link if validate_traceparent(link) else None,
    )


def load_ingestion_context(
    database: Database, job_id: UUID, attempt_no: int
) -> DurableTraceContext:
    """The dispatcher holds only outbox locks; this read adds no job/attempt lock."""
    with database.sessions() as session:
        row = session.execute(
            select(IngestionAttemptRow.telemetry_parent, IngestionAttemptRow.telemetry_link).where(
                IngestionAttemptRow.job_id == job_id,
                IngestionAttemptRow.attempt_no == attempt_no,
            )
        ).first()
        return _context(row)


def load_maintenance_context(database: Database, maintenance_id: UUID) -> DurableTraceContext:
    with database.sessions() as session:
        row = session.execute(
            select(
                DocumentMaintenanceRow.telemetry_parent, DocumentMaintenanceRow.telemetry_link
            ).where(DocumentMaintenanceRow.id == maintenance_id)
        ).first()
        return _context(row)
