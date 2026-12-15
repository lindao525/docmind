"""PostgreSQL scoped logical identities and monotonic revision publication.

The physical DocumentRow and all existing citation identifiers stay immutable.
Transaction helpers use the caller's transaction; publication locks job -> series.
"""

from uuid import UUID, uuid4

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import (
    ChunkSetRow,
    Database,
    DocumentLifecycleRow,
    DocumentRevisionRow,
    DocumentRow,
    DocumentSeriesRow,
    IngestionJobRow,
    KeywordIndexRow,
    VectorIndexRow,
)
from app.documents.lifecycle import require_active_series
from app.documents.version_models import (
    DocumentRevisionInfo,
    DocumentRevisionPage,
    DocumentSeriesInfo,
    DocumentSeriesPage,
    RevisionIndexReference,
)
from app.errors import APIError


class VersionService:
    def __init__(self, database: Database) -> None:
        self.database = database
        self.policy = AccessPolicy(database)

    @staticmethod
    def _missing(revision: bool = False) -> APIError:
        return APIError(
            404,
            "document_revision_not_found" if revision else "document_series_not_found",
            "文档版本不存在或当前主体不可访问。"
            if revision
            else "逻辑文档不存在或当前主体不可访问。",
        )

    def _series(
        self, session: Session, series_id: UUID, *, action: str = "read", lock: bool = False
    ) -> DocumentSeriesRow:
        scope = current_scope(self.database)
        self.policy.require_organization(session)
        query = select(DocumentSeriesRow).where(
            DocumentSeriesRow.id == series_id,
            DocumentSeriesRow.organization_id == scope.organization_id,
        )
        if scope.knowledge_base_id is not None:
            query = query.where(DocumentSeriesRow.knowledge_base_id == scope.knowledge_base_id)
        if lock:
            query = query.with_for_update()
        row = session.scalar(query.execution_options(populate_existing=True))
        if row is None:
            raise self._missing()
        try:
            self.policy.require_knowledge_base(session, row.knowledge_base_id)
        except APIError as exc:
            if exc.status_code == 404:
                raise self._missing() from exc
            raise
        if action != "read":
            self.policy.require_knowledge_base(session, row.knowledge_base_id, action)
        require_active_series(session, row.id)
        return row

    @staticmethod
    def _revision_info(session: Session, row: DocumentRevisionRow) -> DocumentRevisionInfo:
        reference = None
        if row.state == "ready" and row.job_id is not None:
            job = session.get(IngestionJobRow, row.job_id)
            if (
                job is not None
                and job.revision_id == row.id
                and job.series_id == row.series_id
                and job.revision_no == row.revision_no
                and job.organization_id == row.organization_id
                and job.knowledge_base_id == row.knowledge_base_id
                and job.target_document_id == row.target_document_id
                and job.result_document_id == row.result_document_id
                and all(
                    (
                        job.result_document_id,
                        job.chunk_set_id,
                        job.vector_index_id,
                        job.keyword_index_id,
                    )
                )
            ):
                reference = RevisionIndexReference(
                    document_id=job.result_document_id,
                    chunk_set_id=job.chunk_set_id,
                    index_id=job.vector_index_id,
                    keyword_index_id=job.keyword_index_id,
                )
        return DocumentRevisionInfo(
            **{
                field: getattr(row, field)
                for field in DocumentRevisionInfo.model_fields
                if field != "index_reference"
            },
            index_reference=reference,
        )

    def _info(self, session: Session, row: DocumentSeriesRow) -> DocumentSeriesInfo:
        current = None
        if row.current_revision_id is not None:
            revision = session.get(DocumentRevisionRow, row.current_revision_id)
            if (
                revision is None
                or revision.series_id != row.id
                or revision.organization_id != row.organization_id
                or revision.knowledge_base_id != row.knowledge_base_id
                or revision.revision_no != row.current_revision_no
                or revision.state not in {"ready", "legacy_ready"}
            ):
                raise APIError(503, "document_version_inconsistent", "文档版本关系需要核查。")
            current = self._revision_info(session, revision)
        ready = current is not None and current.state == "ready"
        return DocumentSeriesInfo(
            id=row.id,
            organization_id=row.organization_id,
            knowledge_base_id=row.knowledge_base_id,
            name=row.name,
            latest_accepted_revision_no=row.latest_revision_no,
            current_revision_no=row.current_revision_no,
            current_document_id=current.result_document_id if current else None,
            current_ready_revision_no=current.revision_no if ready else None,
            current_ready_document_id=current.result_document_id if ready else None,
            current_revision=current,
            created_at=row.created_at,
            updated_at=row.updated_at,
        )

    def get(self, series_id: UUID) -> DocumentSeriesInfo:
        with self.database.sessions() as session:
            return self._info(session, self._series(session, series_id))

    def authorize_write(self, series_id: UUID) -> UUID:
        """Resolve the immutable target KB before the route consumes uploaded bytes."""
        with self.database.sessions() as session:
            return self._series(session, series_id, action="write").knowledge_base_id

    @staticmethod
    def _limit(limit: int) -> None:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100:
            raise APIError(422, "invalid_request", "分页大小必须为 1 到 100。")

    def list(self, limit: int = 50, before: UUID | None = None) -> DocumentSeriesPage:
        self._limit(limit)
        with self.database.sessions() as session:
            scope = current_scope(self.database)
            visible = self.policy.visible_knowledge_base_ids(session)
            query = select(DocumentSeriesRow).where(
                DocumentSeriesRow.organization_id == scope.organization_id,
                DocumentSeriesRow.knowledge_base_id.in_(visible),
                ~select(DocumentLifecycleRow.series_id)
                .where(
                    DocumentLifecycleRow.series_id == DocumentSeriesRow.id,
                    DocumentLifecycleRow.deleted_at.is_not(None),
                )
                .exists(),
            )
            if before is not None:
                self._series(session, before)
                query = query.where(DocumentSeriesRow.id < before)
            rows = list(
                session.scalars(query.order_by(DocumentSeriesRow.id.desc()).limit(limit + 1))
            )
            return DocumentSeriesPage(
                items=[self._info(session, row) for row in rows[:limit]],
                next_cursor=rows[limit - 1].id if len(rows) > limit else None,
            )

    def revisions(
        self, series_id: UUID, limit: int = 50, before_revision_no: int | None = None
    ) -> DocumentRevisionPage:
        self._limit(limit)
        if before_revision_no is not None and (
            isinstance(before_revision_no, bool) or before_revision_no < 1
        ):
            raise APIError(422, "invalid_request", "版本游标必须为正整数。")
        with self.database.sessions() as session:
            series = self._series(session, series_id)
            query = select(DocumentRevisionRow).where(
                DocumentRevisionRow.series_id == series.id,
                DocumentRevisionRow.organization_id == series.organization_id,
                DocumentRevisionRow.knowledge_base_id == series.knowledge_base_id,
            )
            if before_revision_no is not None:
                query = query.where(DocumentRevisionRow.revision_no < before_revision_no)
            rows = list(
                session.scalars(
                    query.order_by(DocumentRevisionRow.revision_no.desc()).limit(limit + 1)
                )
            )
            return DocumentRevisionPage(
                items=[self._revision_info(session, row) for row in rows[:limit]],
                next_before_revision_no=rows[limit - 1].revision_no if len(rows) > limit else None,
            )

    def by_document(self, document_id: UUID) -> DocumentRevisionInfo:
        with self.database.sessions() as session:
            try:
                doc = self.policy.require_document(session, document_id)
            except APIError as exc:
                if exc.status_code == 404:
                    raise self._missing(True) from exc
                raise
            revision = session.scalar(
                select(DocumentRevisionRow).where(
                    DocumentRevisionRow.target_document_id == doc.id,
                    DocumentRevisionRow.organization_id == doc.organization_id,
                    DocumentRevisionRow.knowledge_base_id == doc.knowledge_base_id,
                )
            )
            if revision is None:
                raise self._missing(True)
            self._series(session, revision.series_id)
            return self._revision_info(session, revision)

    def allocate_in_session(
        self,
        session: Session,
        *,
        organization_id: UUID,
        knowledge_base_id: UUID,
        principal_id: UUID,
        job_id: UUID,
        target_document_id: UUID,
        filename: str,
        sha256: str,
        size_bytes: int,
        series_id: UUID | None = None,
        expected_base_revision: int | None = None,
    ) -> DocumentRevisionRow:
        """Allocate only after admission/idempotency arbitration in the same transaction.

        Caller inserts/flushed job next, then binds returned revision.job_id = job_id.
        This avoids a circular immediate FK while keeping both identities atomic.
        """
        scope = current_scope(self.database)
        if scope.organization_id != organization_id or scope.principal_id != principal_id:
            raise self._missing()
        self.policy.require_knowledge_base(session, knowledge_base_id, "write")
        now = session.scalar(select(func.clock_timestamp()))
        if series_id is None:
            if expected_base_revision is not None:
                raise APIError(422, "invalid_request", "新逻辑文档不能指定已有版本基线。")
            series = DocumentSeriesRow(
                id=uuid4(),
                organization_id=organization_id,
                knowledge_base_id=knowledge_base_id,
                name=filename,
                latest_revision_no=1,
                current_revision_id=None,
                current_revision_no=0,
                created_at=now,
                updated_at=now,
            )
            session.add(series)
            session.flush()
        else:
            series = self._series(session, series_id, action="write", lock=True)
            if series.knowledge_base_id != knowledge_base_id:
                raise self._missing()
            if (
                isinstance(expected_base_revision, bool)
                or not isinstance(expected_base_revision, int)
                or expected_base_revision < 1
            ):
                raise APIError(422, "invalid_request", "新版本必须指定正整数基线。")
            if expected_base_revision != series.latest_revision_no:
                raise APIError(
                    409, "document_revision_conflict", "版本基线已变化，请读取最新已受理版本。"
                )
            series.latest_revision_no += 1
            series.updated_at = now
        revision = DocumentRevisionRow(
            id=target_document_id,
            series_id=series.id,
            organization_id=organization_id,
            knowledge_base_id=knowledge_base_id,
            revision_no=series.latest_revision_no,
            target_document_id=target_document_id,
            result_document_id=None,
            job_id=None,
            state="pending",
            source_sha256=sha256,
            size_bytes=size_bytes,
            filename=filename,
            created_at=now,
            published_at=None,
        )
        session.add(revision)
        session.flush()
        return revision

    @staticmethod
    def _inconsistent() -> APIError:
        return APIError(409, "document_revision_inconsistent", "任务与文档版本产物不一致。")

    def _bound(
        self, session: Session, job: IngestionJobRow
    ) -> tuple[DocumentSeriesRow, DocumentRevisionRow]:
        # Caller already holds the job row lock. Always take series before revision.
        series = session.scalar(
            select(DocumentSeriesRow)
            .where(
                DocumentSeriesRow.id == job.series_id,
            )
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        revision = session.get(DocumentRevisionRow, job.revision_id)
        if (
            series is None
            or revision is None
            or revision.series_id != series.id
            or series.organization_id != job.organization_id
            or series.knowledge_base_id != job.knowledge_base_id
            or revision.organization_id != job.organization_id
            or revision.knowledge_base_id != job.knowledge_base_id
            or revision.job_id != job.id
            or revision.revision_no != job.revision_no
            or revision.id != job.target_document_id
            or revision.target_document_id != job.target_document_id
            or revision.source_sha256 != job.source_sha256
            or revision.size_bytes != job.source_size_bytes
            or revision.filename != job.filename
        ):
            raise self._inconsistent()
        return series, revision

    def publish_in_session(self, session: Session, job: IngestionJobRow) -> None:
        """Called only after repository.finish validates the full artifact manifests."""
        series, revision = self._bound(session, job)
        require_active_series(session, series.id)
        document = (
            session.get(DocumentRow, job.result_document_id) if job.result_document_id else None
        )
        chunks = session.get(ChunkSetRow, job.chunk_set_id) if job.chunk_set_id else None
        vector = session.get(VectorIndexRow, job.vector_index_id) if job.vector_index_id else None
        keyword = (
            session.get(KeywordIndexRow, job.keyword_index_id) if job.keyword_index_id else None
        )
        if (
            document is None
            or document.id != job.target_document_id
            or document.organization_id != job.organization_id
            or document.knowledge_base_id != job.knowledge_base_id
            or document.status != "parsed"
            or document.filename != job.filename
            or document.object_key != job.object_key
            or document.sha256 != revision.source_sha256
            or document.size_bytes != revision.size_bytes
            or chunks is None
            or chunks.document_id != document.id
            or vector is None
            or vector.chunk_set_id != chunks.id
            or vector.state != "ready"
            or keyword is None
            or keyword.vector_index_id != vector.id
            or keyword.state != "ready"
            or not job.embedding_complete
        ):
            raise self._inconsistent()
        now = session.scalar(select(func.clock_timestamp()))
        revision.state = "ready"
        revision.result_document_id = document.id
        revision.published_at = revision.published_at or now
        if revision.revision_no > series.current_revision_no:
            series.current_revision_id = revision.id
            series.current_revision_no = revision.revision_no
            series.updated_at = now

    def fail_in_session(self, session: Session, job: IngestionJobRow) -> None:
        _, revision = self._bound(session, job)
        if revision.state != "ready":
            revision.state = "needs_review" if job.status == "needs_review" else "failed"
            revision.result_document_id = job.result_document_id

    def register_legacy_in_session(self, session: Session, document: DocumentRow) -> None:
        """Bind physical metadata, promoting only synchronous parsed legacy sources.

        Asynchronous materialization already has a revision and must wait for finish.
        The caller owns the physical document transaction and flushes it first.
        """
        now = session.scalar(select(func.clock_timestamp()))
        existing = session.get(DocumentRevisionRow, document.id)
        if existing is not None:
            series = session.scalar(
                select(DocumentSeriesRow)
                .where(
                    DocumentSeriesRow.id == existing.series_id,
                )
                .with_for_update()
            )
            if (
                series is None
                or existing.target_document_id != document.id
                or existing.organization_id != document.organization_id
                or existing.knowledge_base_id != document.knowledge_base_id
                or existing.source_sha256 != document.sha256
                or existing.size_bytes != document.size_bytes
                or series.organization_id != document.organization_id
                or series.knowledge_base_id != document.knowledge_base_id
            ):
                raise self._inconsistent()
            require_active_series(session, series.id)
            existing.result_document_id = document.id
            if existing.job_id is not None or existing.state == "ready":
                return
            revision = existing
        else:
            series = DocumentSeriesRow(
                id=document.id,
                organization_id=document.organization_id,
                knowledge_base_id=document.knowledge_base_id,
                name=document.filename,
                latest_revision_no=1,
                current_revision_no=0,
                current_revision_id=None,
                created_at=document.created_at or now,
                updated_at=now,
            )
            session.add(series)
            session.flush()
            revision = DocumentRevisionRow(
                id=document.id,
                series_id=series.id,
                organization_id=document.organization_id,
                knowledge_base_id=document.knowledge_base_id,
                revision_no=1,
                target_document_id=document.id,
                result_document_id=document.id,
                job_id=None,
                state="pending",
                source_sha256=document.sha256,
                size_bytes=document.size_bytes,
                filename=document.filename,
                created_at=document.created_at or now,
                published_at=None,
            )
            session.add(revision)
            session.flush()
        if document.status == "parsed":
            revision.state = "legacy_ready"
            revision.published_at = revision.published_at or now
            if revision.revision_no > series.current_revision_no:
                series.current_revision_id, series.current_revision_no = (
                    revision.id,
                    revision.revision_no,
                )
                series.updated_at = now
        elif document.status == "failed":
            revision.state = "failed"
