"""Atomic, immutable chunk publication with document-scoped concurrency control."""

from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import func, select, text, tuple_
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import ChunkRow, ChunkSetRow, ContentRow, Database, DocumentRow
from app.documents.chunk_models import (
    ChunkBuildResponse,
    ChunkData,
    ChunkOptions,
    ChunkPage,
    ChunkPolicy,
    ChunkSetInfo,
    ChunkSetPage,
    ChunkSourceSnapshot,
)
from app.documents.chunking import ChunkEngine, chunk_set_identity, fingerprint
from app.documents.lifecycle import mutation_guard
from app.documents.models import DocumentContent
from app.documents.parse_worker import decode_result
from app.documents.storage import parsed_digest
from app.errors import APIError


def set_info(row: ChunkSetRow) -> ChunkSetInfo:
    return ChunkSetInfo.model_validate(row, from_attributes=True)


class ChunkStorage:
    def __init__(self, database: Database, settings: Settings) -> None:
        self.database = database
        self.access = AccessPolicy(database)
        self.max_chunks = settings.chunk_max_chunks
        self.max_output_chars = settings.chunk_max_output_chars
        self.max_citations = settings.chunk_max_citations
        self.defaults = ChunkPolicy(
            max_chars=settings.chunk_max_chars,
            overlap_chars=settings.chunk_overlap_chars,
            include_heading=settings.chunk_include_heading,
            table_header_rows=settings.chunk_table_header_rows,
        )

    def _snapshot(self, session, document_id, *, action="read"):
        row = self.access.require_document(session, document_id, action=action)
        if row.status != "parsed":
            raise APIError(409, "document_not_ready", "文档持久化尚未完成，不能构建分块。")
        content = session.get(ContentRow, document_id)
        if content is None:
            raise APIError(409, "content_missing", "完整解析内容不存在。")
        try:
            result = DocumentContent(
                document_id=document_id,
                text=content.text,
                sections=content.sections,
                warnings=row.warnings,
            )
            parsed = decode_result(
                {
                    "format": row.format,
                    "parser": row.parser,
                    "sections": content.sections,
                    "warnings": row.warnings,
                }
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise APIError(409, "content_structure_mismatch", "保存的解析结构无效。") from exc
        if parsed.text != content.text or parsed_digest(parsed) != row.parsed_sha256:
            raise APIError(409, "content_structure_mismatch", "保存的文本、来源或解析指纹不一致。")
        return row, result

    def _existing(self, session, identifier):
        row = session.get(ChunkSetRow, identifier)
        if row is not None:
            count = session.scalar(
                select(func.count())
                .select_from(ChunkRow)
                .where(ChunkRow.chunk_set_id == identifier)
            )
            if count != row.chunk_count:
                raise APIError(
                    409, "chunk_set_incomplete", "保存的分块版本不完整，请检查数据一致性。"
                )
        return row

    def build(self, document_id: UUID, options: ChunkOptions | None = None) -> ChunkBuildResponse:
        current_scope(self.database)
        try:
            with mutation_guard(self.database, document_id):
                return self._build_active(document_id, options)
        except SQLAlchemyError as exc:
            raise APIError(
                503, "chunk_storage_unavailable", "分块发布尚未确认，请用相同参数重试查询结果。"
            ) from exc

    def _build_active(
        self, document_id: UUID, options: ChunkOptions | None = None
    ) -> ChunkBuildResponse:
        values = self.defaults.model_dump()
        if options is not None:
            values.update(options.model_dump(exclude_none=True))
        try:
            policy = ChunkPolicy(**values)
        except ValidationError as exc:
            raise APIError(
                422, "invalid_chunk_policy", "分块参数无效：重叠必须小于块长度，且参数须符合范围。"
            ) from exc
        try:
            with self.database.sessions() as session:
                document, content = self._snapshot(session, document_id, action="write")
                input_digest, document_format = document.parsed_sha256, document.format
                identifier = chunk_set_identity(document_id, input_digest, policy)
                existing = self._existing(session, identifier)
                if existing is not None:
                    return ChunkBuildResponse(chunk_set=set_info(existing), reused=True)
            chunks, notices = ChunkEngine(
                policy, self.max_chunks, self.max_output_chars, self.max_citations
            ).build(identifier, content.sections, document_format)
            # Publish all rows in one transaction. A document lock serializes competing builders.
            with self.database.sessions.begin() as session:
                session.execute(text("SELECT set_config('lock_timeout', '5s', true)"))
                session.execute(
                    select(DocumentRow).where(DocumentRow.id == document_id).with_for_update()
                ).scalar_one_or_none()
                current, fresh = self._snapshot(session, document_id, action="write")
                if current.parsed_sha256 != input_digest:
                    raise APIError(
                        409, "chunk_input_changed", "分块计算期间解析版本发生变化，请重新构建。"
                    )
                existing = self._existing(session, identifier)
                if existing is not None:
                    return ChunkBuildResponse(chunk_set=set_info(existing), reused=True)
                row = ChunkSetRow(
                    id=identifier,
                    document_id=document_id,
                    input_sha256=input_digest,
                    policy_sha256=fingerprint(policy.model_dump()),
                    policy=policy.model_dump(),
                    chunk_count=len(chunks),
                    source_snapshot={
                        **fresh.model_dump(mode="json"),
                        "format": current.format,
                        "parser": current.parser,
                        "input_sha256": input_digest,
                        "original_sha256": current.sha256,
                    },
                    warnings=[notice.model_dump() for notice in notices],
                    parse_warnings=[warning.model_dump() for warning in fresh.warnings],
                )
                session.add(row)
                session.flush()
                session.add_all(
                    [
                        ChunkRow(chunk_set_id=identifier, **chunk.model_dump(mode="python"))
                        for chunk in chunks
                    ]
                )
                result = set_info(row)
            return ChunkBuildResponse(chunk_set=result, reused=False)
        except SQLAlchemyError as exc:
            raise APIError(
                503, "chunk_storage_unavailable", "分块发布尚未确认，请用相同参数重试查询结果。"
            ) from exc

    def _set(self, session, document_id, identifier, *, include_deleted=False):
        self.access.require_document(session, document_id, include_deleted=include_deleted)
        row = session.get(ChunkSetRow, identifier)
        if row is None or row.document_id != document_id:
            raise APIError(404, "chunk_set_not_found", "该文档下不存在此分块版本。")
        return row

    def metadata(self, document_id: UUID, identifier: UUID) -> ChunkSetInfo:
        try:
            with self.database.sessions() as session:
                return set_info(self._set(session, document_id, identifier))
        except SQLAlchemyError as exc:
            raise APIError(503, "chunk_storage_unavailable", "分块存储暂不可用。") from exc

    def source(
        self, document_id: UUID, identifier: UUID, *, include_deleted: bool = False
    ) -> ChunkSourceSnapshot:
        try:
            with self.database.sessions() as session:
                row = self._set(session, document_id, identifier, include_deleted=include_deleted)
                snapshot = ChunkSourceSnapshot(**row.source_snapshot)
                parsed = decode_result(snapshot.model_dump(mode="json"))
                if (
                    snapshot.document_id != document_id
                    or snapshot.input_sha256 != row.input_sha256
                    or parsed_digest(parsed) != row.input_sha256
                    or parsed.text != snapshot.text
                ):
                    raise APIError(409, "chunk_source_mismatch", "分块来源快照与版本指纹不一致。")
                return snapshot
        except SQLAlchemyError as exc:
            raise APIError(503, "chunk_storage_unavailable", "分块存储暂不可用。") from exc

    def versions(self, document_id: UUID, limit: int, before: UUID | None = None) -> ChunkSetPage:
        try:
            with self.database.sessions() as session:
                self.access.require_document(session, document_id)
                query = select(ChunkSetRow).where(ChunkSetRow.document_id == document_id)
                if before is not None:
                    anchor = self._set(session, document_id, before)
                    query = query.where(
                        tuple_(ChunkSetRow.created_at, ChunkSetRow.id)
                        < (anchor.created_at, anchor.id)
                    )
                rows = session.scalars(
                    query.order_by(ChunkSetRow.created_at.desc(), ChunkSetRow.id.desc()).limit(
                        limit + 1
                    )
                ).all()
                return ChunkSetPage(
                    items=[set_info(row) for row in rows[:limit]],
                    next_cursor=rows[limit - 1].id if len(rows) > limit else None,
                )
        except SQLAlchemyError as exc:
            raise APIError(503, "chunk_storage_unavailable", "分块存储暂不可用。") from exc

    def chunks(
        self, document_id: UUID, identifier: UUID, after_ordinal: int, limit: int
    ) -> ChunkPage:
        try:
            with self.database.sessions() as session:
                row = self._set(session, document_id, identifier)
                items = session.scalars(
                    select(ChunkRow)
                    .where(ChunkRow.chunk_set_id == identifier, ChunkRow.ordinal > after_ordinal)
                    .order_by(ChunkRow.ordinal)
                    .limit(limit + 1)
                ).all()
                return ChunkPage(
                    chunk_set_id=identifier,
                    chunk_count=row.chunk_count,
                    items=[
                        ChunkData.model_validate(item, from_attributes=True)
                        for item in items[:limit]
                    ],
                    next_after_ordinal=items[limit - 1].ordinal if len(items) > limit else None,
                )
        except SQLAlchemyError as exc:
            raise APIError(503, "chunk_storage_unavailable", "分块存储暂不可用。") from exc
