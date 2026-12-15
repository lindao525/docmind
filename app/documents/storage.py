"""Durable import intent and explicit recovery across PostgreSQL and S3."""

import json
from dataclasses import asdict
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import PurePosixPath
from uuid import UUID, uuid4

from pydantic import ValidationError
from sqlalchemy import or_, select, text, update
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import (
    ContentRow,
    Database,
    DocumentLifecycleRow,
    DocumentRevisionRow,
    DocumentRow,
)
from app.documents.lifecycle import mutation_guard
from app.documents.models import (
    DocumentContent,
    DocumentInfo,
    DocumentPage,
    ParsedDocument,
    ParsedUpload,
)
from app.documents.parse_worker import decode_result
from app.documents.parsers import ParserRegistry, ParsingError
from app.documents.versions import VersionService
from app.errors import APIError
from app.object_store import ObjectStoreError, S3ObjectStore


def info(row: DocumentRow) -> DocumentInfo:
    return DocumentInfo.model_validate(row, from_attributes=True)


def parsed_digest(document: ParsedDocument) -> str:
    structure = asdict(document)
    # Keep the lesson-3 fingerprint stable for legacy text documents. New optional
    # fields carry meaning only when populated; old pending imports remain recoverable.
    if not structure["warnings"]:
        structure.pop("warnings")
    for section in structure["sections"]:
        for field in ("source", "heading_level", "table_rows"):
            if section[field] is None:
                section.pop(field)
    payload = json.dumps(structure, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


class DocumentStorage:
    def __init__(self, database: Database, objects: S3ObjectStore, parsers: ParserRegistry) -> None:
        self.database = database
        self.objects = objects
        self.parsers = parsers
        self.access = AccessPolicy(database)

    def check(self) -> None:
        self.database.check()
        self.objects.check()

    def close(self) -> None:
        self.database.close()
        self.objects.close()

    def _unavailable(self, document_id: UUID | None = None) -> APIError:
        return APIError(
            503,
            "storage_unavailable",
            "存储操作未确认完成，请查询文档状态，必要时执行恢复。",
            {"document_id": str(document_id)} if document_id else None,
        )

    def metadata(self, document_id: UUID) -> DocumentInfo:
        try:
            with self.database.sessions() as session:
                row = self.access.require_document(session, document_id)
                return info(row)
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc

    def _row(self, document_id: UUID, *, action: str = "read") -> DocumentRow:
        with self.database.sessions() as session:
            return self.access.require_document(session, document_id, action=action)

    def list(
        self,
        limit: int = 50,
        before: UUID | None = None,
        knowledge_base_id: UUID | None = None,
    ) -> DocumentPage:
        if not 1 <= limit <= 200:
            raise APIError(422, "invalid_page_limit", "每页文档数量须在 1 到 200 之间。")
        try:
            with self.database.sessions() as session:
                visible = self.access.visible_knowledge_base_ids(session)
                if knowledge_base_id is not None:
                    self.access.require_knowledge_base(session, knowledge_base_id)
                    visible = [knowledge_base_id]
                query = select(DocumentRow).where(
                    DocumentRow.organization_id == current_scope(self.database).organization_id,
                    DocumentRow.knowledge_base_id.in_(visible),
                    ~select(DocumentRevisionRow.id)
                    .join(
                        DocumentLifecycleRow,
                        DocumentLifecycleRow.series_id == DocumentRevisionRow.series_id,
                    )
                    .where(
                        or_(
                            DocumentRevisionRow.target_document_id == DocumentRow.id,
                            DocumentRevisionRow.result_document_id == DocumentRow.id,
                        ),
                        DocumentLifecycleRow.deleted_at.is_not(None),
                    )
                    .exists(),
                )
                if before is not None:
                    anchor = self.access.require_document(session, before)
                    if anchor.knowledge_base_id not in visible:
                        raise APIError(404, "document_not_found", "文档不存在。")
                    query = query.where(DocumentRow.id < anchor.id)
                rows = session.scalars(query.order_by(DocumentRow.id.desc()).limit(limit + 1)).all()
                return DocumentPage(
                    items=[info(row) for row in rows[:limit]],
                    next_cursor=rows[limit - 1].id if len(rows) > limit else None,
                )
        except SQLAlchemyError as exc:
            raise self._unavailable() from exc

    def create(self, upload: ParsedUpload, knowledge_base_id: UUID | None = None) -> DocumentInfo:
        try:
            with self.database.sessions() as session:
                target = self.access.require_default_write_kb(session, knowledge_base_id)
                organization_id, target_id = target.organization_id, target.id
        except SQLAlchemyError as exc:
            raise self._unavailable() from exc
        document_id = uuid4()
        row = DocumentRow(
            id=document_id,
            organization_id=organization_id,
            knowledge_base_id=target_id,
            filename=upload.filename,
            status="uploading",
            object_key=(
                f"organizations/{organization_id}/knowledge-bases/{target_id}/"
                f"documents/{document_id}/original"
            ),
            size_bytes=len(upload.content),
            sha256=upload.sha256,
            parsed_sha256=parsed_digest(upload.document),
            declared_content_type=upload.declared_content_type,
            format=upload.document.format,
            parser=upload.document.parser,
            char_count=len(upload.document.text),
            section_count=len(upload.document.sections),
            warnings=[asdict(warning) for warning in upload.document.warnings],
        )
        try:
            # Commit intent before external writes so ambiguous failures remain discoverable.
            with self.database.sessions.begin() as session:
                self.access.require_default_write_kb(session, target_id)
                session.add(row)
                session.flush()
                VersionService(self.database).register_legacy_in_session(session, row)
            with mutation_guard(self.database, document_id):
                self._row(document_id, action="write")
                try:
                    self.objects.put(row.object_key, upload.content, row.sha256)
                except ObjectStoreError as exc:
                    self._mark_failed(document_id, "object_write_failed")
                    raise self._unavailable(document_id) from exc
                return self._finalize(document_id, upload.document)
        except SQLAlchemyError as exc:
            # Never delete the object here: a lost commit acknowledgment may hide a committed row.
            raise self._unavailable(document_id) from exc

    def materialize(
        self,
        upload: ParsedUpload,
        *,
        document_id: UUID,
        object_key: str,
        knowledge_base_id: UUID,
    ) -> DocumentInfo:
        current_scope(self.database)
        try:
            with mutation_guard(self.database, document_id):
                return self._materialize_active(
                    upload,
                    document_id=document_id,
                    object_key=object_key,
                    knowledge_base_id=knowledge_base_id,
                )
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc

    def _materialize_active(
        self,
        upload: ParsedUpload,
        *,
        document_id: UUID,
        object_key: str,
        knowledge_base_id: UUID,
    ) -> DocumentInfo:
        """Publish parsed content for an already durable job original, without S3 writes."""
        scope = current_scope(self.database)
        expected_key = (
            f"organizations/{scope.organization_id}/knowledge-bases/{knowledge_base_id}/"
            f"documents/{document_id}/original"
        )
        if object_key != expected_key:
            raise APIError(409, "original_scope_mismatch", "原文件路径与目标文档范围不一致。")
        if not upload.content or sha256(upload.content).hexdigest() != upload.sha256:
            raise APIError(409, "original_integrity_error", "原文件大小或摘要与输入不一致。")
        document = upload.document
        if not document.text.strip() or not document.sections:
            raise APIError(422, "empty_document", "文件解析后没有可用文本。")
        values = {
            "organization_id": scope.organization_id,
            "knowledge_base_id": knowledge_base_id,
            "filename": upload.filename,
            "status": "parsed",
            "object_key": object_key,
            "size_bytes": len(upload.content),
            "sha256": upload.sha256,
            "parsed_sha256": parsed_digest(document),
            "declared_content_type": upload.declared_content_type,
            "format": document.format,
            "parser": document.parser,
            "char_count": len(document.text),
            "section_count": len(document.sections),
            "warnings": [asdict(warning) for warning in document.warnings],
            "failure_code": None,
        }
        sections = [asdict(section) for section in document.sections]
        # JSON round-trip gives tuples (such as table rows) their persisted list form.
        sections = json.loads(json.dumps(sections, ensure_ascii=False))
        try:
            with self.database.sessions.begin() as session:
                self.access.require_knowledge_base(session, knowledge_base_id, action="write")
                session.execute(text("SET LOCAL lock_timeout = '5s'"))
                # Serialize first publication as well as replays before a row exists.
                session.execute(
                    text("SELECT pg_advisory_xact_lock(:key)"),
                    {"key": document_id.int % (1 << 63)},
                )
                self.access.require_knowledge_base(session, knowledge_base_id, action="write")
                row = session.get(DocumentRow, document_id)
                if row is not None:
                    content = session.get(ContentRow, document_id)
                    if (
                        any(getattr(row, name) != value for name, value in values.items())
                        or content is None
                        or content.text != document.text
                        or content.sections != sections
                    ):
                        raise APIError(
                            409, "document_materialization_conflict", "目标文档已有不同的解析内容。"
                        )
                    VersionService(self.database).register_legacy_in_session(session, row)
                    return info(row)
                row = DocumentRow(id=document_id, **values)
                session.add(row)
                session.flush()
                session.add(
                    ContentRow(document_id=document_id, text=document.text, sections=sections)
                )
                session.flush()
                VersionService(self.database).register_legacy_in_session(session, row)
                result = info(row)
            return result
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc

    def validate_materialized(
        self,
        document_id: UUID,
        *,
        organization_id: UUID,
        knowledge_base_id: UUID,
        object_key: str,
        filename: str,
        size_bytes: int,
        sha256: str,
        declared_content_type: str | None,
        session=None,
    ) -> DocumentInfo | None:
        """Read back one fixed target ID and prove its complete immutable parse.

        Absence is distinguishable from a conflicting/incomplete publication. This
        performs no S3 I/O and never repairs or rewrites historical content. The
        optional session lets recovery assess this under its existing job lock.
        """
        if session is None:
            try:
                with self.database.sessions() as active:
                    return self.validate_materialized(
                        document_id,
                        organization_id=organization_id,
                        knowledge_base_id=knowledge_base_id,
                        object_key=object_key,
                        filename=filename,
                        size_bytes=size_bytes,
                        sha256=sha256,
                        declared_content_type=declared_content_type,
                        session=active,
                    )
            except SQLAlchemyError as exc:
                raise self._unavailable(document_id) from exc
        self.access.require_knowledge_base(session, knowledge_base_id, action="write")
        row = session.get(DocumentRow, document_id)
        if row is None:
            return None
        expected = {
            "organization_id": organization_id,
            "knowledge_base_id": knowledge_base_id,
            "object_key": object_key,
            "filename": filename,
            "size_bytes": size_bytes,
            "sha256": sha256,
            "declared_content_type": declared_content_type,
            "status": "parsed",
            "failure_code": None,
        }
        content = session.get(ContentRow, document_id)
        if any(getattr(row, name) != value for name, value in expected.items()) or content is None:
            raise APIError(
                409, "document_materialization_conflict", "目标文档元数据或完整解析内容不一致。"
            )
        try:
            DocumentContent(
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
            valid = (
                bool(content.text.strip())
                and bool(parsed.sections)
                and parsed.text == content.text
                and parsed_digest(parsed) == row.parsed_sha256
                and len(content.text) == row.char_count
                and len(parsed.sections) == row.section_count
            )
        except (ValidationError, ValueError, KeyError, TypeError) as exc:
            raise APIError(409, "content_structure_mismatch", "保存的解析结构无效。") from exc
        if not valid:
            raise APIError(409, "content_structure_mismatch", "保存的文本、来源或解析指纹不一致。")
        return info(row)

    def _mark_failed(self, document_id: UUID, code: str) -> None:
        with self.database.sessions.begin() as session:
            self.access.require_document(session, document_id, action="write")
            session.execute(
                update(DocumentRow)
                .where(DocumentRow.id == document_id, DocumentRow.status != "parsed")
                .values(status="failed", failure_code=code, updated_at=datetime.now(UTC))
            )
            row = session.get(DocumentRow, document_id)
            session.refresh(row)
            VersionService(self.database).register_legacy_in_session(session, row)

    def _finalize(self, document_id: UUID, parsed: ParsedDocument) -> DocumentInfo:
        with self.database.sessions.begin() as session:
            self.access.require_document(session, document_id, action="write")
            row = session.execute(
                select(DocumentRow).where(DocumentRow.id == document_id).with_for_update()
            ).scalar_one()
            if row.status == "parsed":
                return info(row)
            session.add(
                ContentRow(
                    document_id=document_id,
                    text=parsed.text,
                    sections=[asdict(section) for section in parsed.sections],
                )
            )
            row.status = "parsed"
            row.failure_code = None
            row.updated_at = datetime.now(UTC)
            session.flush()
            VersionService(self.database).register_legacy_in_session(session, row)
            result = info(row)
        return result

    def _original(self, row: DocumentRow) -> bytes:
        try:
            content = self.objects.read(row.object_key, row.size_bytes)
        except ObjectStoreError as exc:
            if exc.missing:
                raise APIError(
                    409, "original_missing", "原文件缺失，需检查导入记录与对象存储。"
                ) from exc
            raise self._unavailable(row.id) from exc
        if len(content) != row.size_bytes or sha256(content).hexdigest() != row.sha256:
            raise APIError(409, "original_integrity_error", "原文件大小或摘要与文档记录不一致。")
        return content

    def original(self, document_id: UUID) -> tuple[DocumentInfo, bytes]:
        try:
            row = self._row(document_id)
            if row.status != "parsed":
                raise APIError(409, "document_not_ready", "文档持久化尚未完成。")
            content = self._original(row)
            self._row(document_id)
            return info(row), content
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc

    def content(self, document_id: UUID) -> DocumentContent:
        try:
            with self.database.sessions() as session:
                row = self.access.require_document(session, document_id)
                if row.status != "parsed":
                    raise APIError(409, "document_not_ready", "文档持久化尚未完成。")
                content = session.get(ContentRow, document_id)
                if content is None:
                    raise APIError(409, "content_missing", "解析结果缺失，需检查数据一致性。")
                return DocumentContent(
                    document_id=document_id,
                    text=content.text,
                    sections=content.sections,
                    warnings=row.warnings,
                )
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc

    def reconcile(self, document_id: UUID) -> DocumentInfo:
        try:
            row = self._row(document_id, action="write")
            if row.status == "parsed":
                return info(row)
            content = self._original(row)
            parser = self.parsers.find(PurePosixPath(row.filename).suffix)
            if parser is None:
                raise APIError(409, "parser_unavailable", "原解析器当前不可用。")
            try:
                parsed = parser.parse(content)
            except ParsingError as exc:
                if exc.status_code >= 500:
                    raise APIError(exc.status_code, exc.code, str(exc)) from exc
                raise APIError(409, "reparse_failed", "原文件无法按当前解析规则恢复。") from exc
            if parsed.parser != row.parser or parsed.format != row.format:
                raise APIError(
                    409, "parser_changed", "解析器版本或格式已变化，需要明确版本处理策略。"
                )
            if parsed_digest(parsed) != row.parsed_sha256:
                raise APIError(409, "parse_result_changed", "解析结果与预留元数据不一致。")
            return self._finalize(document_id, parsed)
        except SQLAlchemyError as exc:
            raise self._unavailable(document_id) from exc
