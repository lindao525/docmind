"""Authoritative logical tombstones, CAS admission, and native mutation fences.

Deletion commits its tombstone and cleanup intent atomically, without remote I/O.
An absent lifecycle row is generation zero and active, so migrations do not rewrite
immutable source history. External writers hold a shared series advisory lock;
maintenance holds its exclusive counterpart for its full remote operation.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from uuid import UUID, uuid4

from sqlalchemy import func, or_, select, text, tuple_
from sqlalchemy.orm import Session

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import (
    Database,
    DocumentLifecycleEventRow,
    DocumentLifecycleRow,
    DocumentMaintenanceRow,
    DocumentRevisionRow,
    DocumentSeriesRow,
)
from app.documents.lifecycle_models import (
    DocumentLifecycleEventInfo,
    DocumentLifecycleEventPage,
    DocumentLifecycleInfo,
    DocumentMaintenanceInfo,
)
from app.errors import APIError
from app.observability import capture_traceparent


def lifecycle_state(session: Session, series_id: UUID) -> tuple[int, bool]:
    row = session.scalar(
        select(DocumentLifecycleRow)
        .where(DocumentLifecycleRow.series_id == series_id)
        .execution_options(populate_existing=True)
    )
    return (row.generation, row.deleted_at is not None) if row else (0, False)


def require_active_series(session: Session, series_id: UUID) -> None:
    if lifecycle_state(session, series_id)[1]:
        raise APIError(404, "document_series_not_found", "逻辑文档不存在或当前主体不可访问。")


def document_series_id(session: Session, document_id: UUID) -> UUID | None:
    return session.scalar(
        select(DocumentRevisionRow.series_id).where(
            or_(
                DocumentRevisionRow.target_document_id == document_id,
                DocumentRevisionRow.result_document_id == document_id,
            )
        )
    )


def require_document_active(session: Session, document_id: UUID) -> None:
    series_id = document_series_id(session, document_id)
    if series_id is not None and lifecycle_state(session, series_id)[1]:
        raise APIError(404, "document_not_found", "文档不存在或当前主体不可访问。")


def _lock_key(series_id: UUID) -> int:
    return int.from_bytes(
        sha256(b"docmind:lifecycle:series:" + series_id.bytes).digest()[:8], "big", signed=True
    )


@contextmanager
def mutation_guard(
    database: Database,
    document_id: UUID | None = None,
    *,
    series_id: UUID | None = None,
    allow_deleted: bool = False,
    exclusive: bool = False,
) -> Iterator[int]:
    """Hold a session advisory lock across remote I/O, checking fresh tombstones.

    This is an internal concurrency primitive, not authorization. Callers must
    establish scope/persistent grants themselves. No series row lock is acquired,
    avoiding a cycle with ingestion's job -> series transaction lock order.
    """
    if (document_id is None) == (series_id is None):
        raise ValueError("Exactly one document_id or series_id is required")
    with database.engine.connect() as connection:
        with Session(bind=connection) as session:
            identity = series_id or document_series_id(session, document_id) or document_id
            key = _lock_key(identity)
            acquire = "pg_advisory_lock" if exclusive else "pg_advisory_lock_shared"
            release = "pg_advisory_unlock" if exclusive else "pg_advisory_unlock_shared"
            # Session locks survive transaction boundaries during remote calls.
            session.execute(text(f"SELECT {acquire}(:key)"), {"key": key})
            try:
                generation, deleted = lifecycle_state(session, identity)
                if deleted and not allow_deleted:
                    if document_id is not None:
                        raise APIError(404, "document_not_found", "文档不存在或当前主体不可访问。")
                    require_active_series(session, identity)
                # End the read transaction before slow external I/O.
                session.rollback()
                yield generation
            finally:
                session.rollback()
                try:
                    released = session.scalar(text(f"SELECT {release}(:key)"), {"key": key})
                    if not released:
                        connection.invalidate()
                        raise RuntimeError("Lifecycle advisory lock was unexpectedly lost")
                except BaseException:
                    # A pooled physical connection must never retain our lock.
                    connection.invalidate()
                    raise


def append_lifecycle_event(
    session: Session,
    series: DocumentSeriesRow,
    principal_id: UUID,
    generation: int,
    event_type: str,
    *,
    maintenance_id: UUID | None = None,
    details: dict | None = None,
) -> DocumentLifecycleEventRow:
    event = DocumentLifecycleEventRow(
        id=uuid4(),
        organization_id=series.organization_id,
        knowledge_base_id=series.knowledge_base_id,
        series_id=series.id,
        principal_id=principal_id,
        generation=generation,
        event_type=event_type,
        maintenance_id=maintenance_id,
        details=details or {},
    )
    session.add(event)
    return event


class LifecycleService:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.policy = AccessPolicy(database)

    def _series(
        self, session: Session, series_id: UUID, *, action: str = "read", lock: bool = False
    ) -> DocumentSeriesRow:
        scope = current_scope(self.database)
        self.policy.require_organization(session, "admin" if action == "admin" else "read")
        query = select(DocumentSeriesRow).where(
            DocumentSeriesRow.id == series_id,
            DocumentSeriesRow.organization_id == scope.organization_id,
        )
        if scope.knowledge_base_id is not None:
            query = query.where(DocumentSeriesRow.knowledge_base_id == scope.knowledge_base_id)
        if lock:
            query = query.with_for_update()
        series = session.scalar(query.execution_options(populate_existing=True))
        if series is None:
            raise APIError(404, "document_series_not_found", "逻辑文档不存在或当前主体不可访问。")
        try:
            self.policy.require_knowledge_base(session, series.knowledge_base_id, action)
        except APIError as error:
            if error.status_code == 404:
                raise APIError(
                    404, "document_series_not_found", "逻辑文档不存在或当前主体不可访问。"
                ) from error
            raise
        return series

    @staticmethod
    def _expected(value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise APIError(422, "invalid_request", "生命周期基线必须为非负整数。")

    @staticmethod
    def _cas(session: Session, series_id: UUID, expected: int) -> tuple[int, bool]:
        generation, deleted = lifecycle_state(session, series_id)
        if generation != expected:
            raise APIError(
                409, "document_lifecycle_conflict", "文档生命周期已变化，请重新读取最新状态。"
            )
        return generation, deleted

    @staticmethod
    def _info(
        session: Session, series: DocumentSeriesRow, maintenance_id: UUID | None = None
    ) -> DocumentLifecycleInfo:
        row = session.get(DocumentLifecycleRow, series.id)
        return DocumentLifecycleInfo(
            series_id=series.id,
            generation=row.generation if row else 0,
            deleted=row.deleted_at is not None if row else False,
            deleted_at=row.deleted_at if row else None,
            deleted_by=row.deleted_by if row else None,
            updated_at=row.updated_at if row else series.updated_at,
            maintenance_id=maintenance_id,
        )

    @staticmethod
    def maintenance_info(row: DocumentMaintenanceRow) -> DocumentMaintenanceInfo:
        return DocumentMaintenanceInfo(
            **{name: getattr(row, name) for name in DocumentMaintenanceInfo.model_fields}
        )

    def snapshot(self, series_id: UUID, *, audit: bool = False) -> DocumentLifecycleInfo:
        with self.database.sessions() as session:
            series = self._series(session, series_id, action="admin" if audit else "read")
            if not audit:
                require_active_series(session, series.id)
            return self._info(session, series)

    def _enqueue(
        self, session: Session, series: DocumentSeriesRow, kind: str, generation: int
    ) -> DocumentMaintenanceRow:
        # Caller holds the series row lock: dedup is atomic without job row locks.
        existing = session.scalar(
            select(DocumentMaintenanceRow)
            .where(
                DocumentMaintenanceRow.series_id == series.id,
                DocumentMaintenanceRow.kind == kind,
                DocumentMaintenanceRow.expected_generation == generation,
                DocumentMaintenanceRow.status.in_(["queued", "running"]),
            )
            .order_by(DocumentMaintenanceRow.created_at, DocumentMaintenanceRow.id)
            .limit(1)
        )
        if existing is not None:
            return existing
        now = session.scalar(select(func.clock_timestamp()))
        row = DocumentMaintenanceRow(
            id=uuid4(),
            organization_id=series.organization_id,
            knowledge_base_id=series.knowledge_base_id,
            series_id=series.id,
            requested_by=current_scope(self.database).principal_id,
            kind=kind,
            expected_generation=generation,
            status="queued",
            attempts=0,
            next_at=now,
            result={},
            created_at=now,
            updated_at=now,
            telemetry_parent=capture_traceparent(),
        )
        session.add(row)
        session.flush()
        append_lifecycle_event(
            session,
            series,
            row.requested_by,
            generation,
            "maintenance_requested",
            maintenance_id=row.id,
            details={"kind": kind},
        )
        return row

    def delete(self, series_id: UUID, expected_generation: int) -> DocumentLifecycleInfo:
        """KB writers delete all revisions; current-generation retries are idempotent."""
        self._expected(expected_generation)
        with self.database.sessions.begin() as session:
            series = self._series(session, series_id, action="write", lock=True)
            generation, deleted = self._cas(session, series.id, expected_generation)
            if deleted:
                job = session.scalar(
                    select(DocumentMaintenanceRow)
                    .where(
                        DocumentMaintenanceRow.series_id == series.id,
                        DocumentMaintenanceRow.kind == "cleanup",
                        DocumentMaintenanceRow.expected_generation == generation,
                    )
                    .order_by(
                        DocumentMaintenanceRow.created_at.desc(), DocumentMaintenanceRow.id.desc()
                    )
                    .limit(1)
                )
                if job is None:
                    job = self._enqueue(session, series, "cleanup", generation)
                return self._info(session, series, job.id)
            now = session.scalar(select(func.clock_timestamp()))
            row = session.get(DocumentLifecycleRow, series.id)
            if row is None:
                row = DocumentLifecycleRow(series_id=series.id, generation=generation + 1)
                session.add(row)
            row.generation, row.deleted_at, row.deleted_by, row.updated_at = (
                generation + 1,
                now,
                current_scope(self.database).principal_id,
                now,
            )
            session.flush()
            job = self._enqueue(session, series, "cleanup", row.generation)
            append_lifecycle_event(
                session,
                series,
                row.deleted_by,
                row.generation,
                "deleted",
                maintenance_id=job.id,
                details={"all_revisions": True},
            )
            return self._info(session, series, job.id)

    def request_maintenance(
        self, series_id: UUID, kind: str, expected_generation: int
    ) -> DocumentMaintenanceInfo:
        self._expected(expected_generation)
        if kind not in {"check", "repair", "cleanup", "restore"}:
            raise APIError(422, "invalid_request", "维护操作类型无效。")
        with self.database.sessions.begin() as session:
            series = self._series(session, series_id, action="admin", lock=True)
            generation, deleted = self._cas(session, series.id, expected_generation)
            if kind in {"cleanup", "restore"} and not deleted:
                raise APIError(
                    409, "document_lifecycle_state_conflict", "此维护操作要求文档已删除。"
                )
            if kind == "repair" and deleted:
                raise APIError(
                    409, "document_lifecycle_state_conflict", "已删除文档请使用恢复重建。"
                )
            return self.maintenance_info(self._enqueue(session, series, kind, generation))

    def maintenance(self, maintenance_id: UUID) -> DocumentMaintenanceInfo:
        with self.database.sessions() as session:
            self.policy.require_organization(session, "admin")
            scope = current_scope(self.database)
            row = session.scalar(
                select(DocumentMaintenanceRow).where(
                    DocumentMaintenanceRow.id == maintenance_id,
                    DocumentMaintenanceRow.organization_id == scope.organization_id,
                )
            )
            if row is None:
                raise APIError(404, "document_maintenance_not_found", "维护任务不存在或不可访问。")
            self._series(session, row.series_id, action="admin")
            return self.maintenance_info(row)

    def events(
        self, series_id: UUID, limit: int = 50, before: UUID | None = None
    ) -> DocumentLifecycleEventPage:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise APIError(422, "invalid_request", "分页大小必须为 1 到 100。")
        with self.database.sessions() as session:
            self._series(session, series_id, action="admin")
            query = select(DocumentLifecycleEventRow).where(
                DocumentLifecycleEventRow.series_id == series_id
            )
            if before is not None:
                anchor = session.get(DocumentLifecycleEventRow, before)
                if anchor is None or anchor.series_id != series_id:
                    raise APIError(404, "document_lifecycle_event_not_found", "审计游标不存在。")
                query = query.where(
                    tuple_(DocumentLifecycleEventRow.created_at, DocumentLifecycleEventRow.id)
                    < tuple_(anchor.created_at, anchor.id)
                )
            rows = list(
                session.scalars(
                    query.order_by(
                        DocumentLifecycleEventRow.created_at.desc(),
                        DocumentLifecycleEventRow.id.desc(),
                    ).limit(limit + 1)
                )
            )
            return DocumentLifecycleEventPage(
                items=[
                    DocumentLifecycleEventInfo(
                        **{
                            name: getattr(row, name)
                            for name in DocumentLifecycleEventInfo.model_fields
                        }
                    )
                    for row in rows[:limit]
                ],
                next_cursor=rows[limit - 1].id if len(rows) > limit else None,
            )
