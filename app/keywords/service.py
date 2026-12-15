"""PostgreSQL-gated publication and replay from authoritative immutable chunks."""

import math
from datetime import UTC, datetime
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.database import KeywordIndexRow
from app.documents.chunking import fingerprint
from app.documents.lifecycle import mutation_guard
from app.errors import APIError
from app.keywords.opensearch import SCHEMA_SHA


class KeywordIndexInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    vector_index_id: UUID
    schema_sha256: str
    manifest_sha256: str
    index_name: str
    state: str
    point_count: int
    failure_code: str | None


class KeywordIndexService:
    def __init__(self, vectors, store):
        self.vectors, self.database, self.store = vectors, vectors.database, store

    def close(self):
        self.store.close()

    def check(self):
        with self.database.sessions() as session:
            session.execute(select(KeywordIndexRow.id).limit(1))
        self.store.check()

    def _manifest(self, ref, *, include_deleted=False):
        if include_deleted:
            chunks = self.vectors.indexed_chunks(
                ref.document_id, ref.chunk_set_id, ref.index_id, include_deleted=True
            )
        else:
            chunks = self.vectors.indexed_chunks(ref.document_id, ref.chunk_set_id, ref.index_id)
        documents = [
            {
                "index_id": str(ref.index_id),
                "document_id": str(ref.document_id),
                "chunk_set_id": str(ref.chunk_set_id),
                "chunk_id": str(c.id),
                "point_id": str(uuid5(ref.index_id, str(c.id))),
                "text_sha256": c.sha256,
                "text": c.text,
                "identifiers": c.text,
                "schema_sha256": SCHEMA_SHA,
            }
            for c in chunks
        ]
        manifest = fingerprint(documents)
        stable_key = "keyword:" + SCHEMA_SHA + ":" + manifest
        legacy_identifier = uuid5(ref.index_id, stable_key)
        with self.database.sessions() as session:
            legacy = session.get(KeywordIndexRow, legacy_identifier)
            reuse_legacy = legacy is not None and legacy.index_name == self.store.index_name
        # Keep already published Lesson 13/14 rows usable in their original
        # physical index. New namespaces own independent PG publication records;
        # never retarget the legacy row to a different OpenSearch index.
        identifier = (
            legacy_identifier
            if reuse_legacy
            else uuid5(ref.index_id, stable_key + ":index:" + self.store.index_name)
        )
        return identifier, manifest, documents, {str(c.id): c for c in chunks}

    def build(self, ref):
        current_scope(self.database)
        try:
            with mutation_guard(self.database, ref.document_id):
                return self._build_active(ref)
        except SQLAlchemyError as exc:
            raise APIError(
                503, "keyword_storage_unavailable", "关键词发布状态暂不可确认。"
            ) from exc

    def _build_active(self, ref):
        with self.database.sessions() as session:
            AccessPolicy(self.database).require_document(session, ref.document_id, action="write")
        identifier = None
        try:
            identifier, manifest, documents, _ = self._manifest(ref)
            with self.database.sessions.begin() as session:
                AccessPolicy(self.database).require_document(
                    session, ref.document_id, action="write"
                )
                row = session.get(KeywordIndexRow, identifier, with_for_update=True)
                if row is None:
                    # Stable ID makes retries replay the same external documents.
                    from sqlalchemy.dialects.postgresql import insert

                    session.execute(
                        insert(KeywordIndexRow)
                        .values(
                            id=identifier,
                            vector_index_id=ref.index_id,
                            schema_sha256=SCHEMA_SHA,
                            manifest_sha256=manifest,
                            index_name=self.store.index_name,
                            state="building",
                            point_count=len(documents),
                        )
                        .on_conflict_do_nothing(index_elements=[KeywordIndexRow.id])
                    )
                elif row.state != "ready":
                    row.state = "building"
            self.store.ensure_index(create=True)
            self.store.upsert(documents)
            self.store.verify_documents(ref.index_id, documents)
            # Re-read immutable PG source before publication.
            if self._manifest(ref)[1] != manifest:
                raise APIError(409, "keyword_manifest_changed", "发布前原文清单发生变化。")
            with self.database.sessions.begin() as session:
                AccessPolicy(self.database).require_document(
                    session, ref.document_id, action="write"
                )
                row = session.get(KeywordIndexRow, identifier, with_for_update=True)
                row.state, row.failure_code, row.updated_at = "ready", None, datetime.now(UTC)
                session.flush()
                return KeywordIndexInfo.model_validate(row)
        except (APIError, SQLAlchemyError) as exc:
            if identifier is not None:
                try:
                    with self.database.sessions.begin() as session:
                        AccessPolicy(self.database).require_document(
                            session, ref.document_id, action="write"
                        )
                        row = session.get(KeywordIndexRow, identifier, with_for_update=True)
                        if row is not None and row.state != "ready":
                            row.state, row.failure_code = (
                                "failed",
                                exc.code
                                if isinstance(exc, APIError)
                                else "keyword_storage_unavailable",
                            )
                except (APIError, SQLAlchemyError):
                    pass
            if isinstance(exc, APIError):
                raise
            raise APIError(
                503, "keyword_storage_unavailable", "关键词发布状态暂不可确认。"
            ) from exc

    def preflight(self, refs):
        with self.database.sessions() as session:
            AccessPolicy(self.database).require_all_documents(
                session, [ref.document_id for ref in refs]
            )
        expected = {}
        for ref in refs:
            identifier, manifest, documents, chunks = self._manifest(ref)
            with self.database.sessions() as session:
                row = session.get(KeywordIndexRow, identifier)
                if row is None or row.state != "ready":
                    raise APIError(
                        409, "keyword_index_not_ready", "所选版本的关键词索引尚未发布，未调用模型。"
                    )
                if (
                    row.manifest_sha256 != manifest
                    or row.schema_sha256 != SCHEMA_SHA
                    or row.vector_index_id != ref.index_id
                    or row.point_count != len(documents)
                    or row.index_name != self.store.index_name
                ):
                    raise APIError(
                        409, "keyword_manifest_changed", "关键词发布清单与当前来源或配置不相容。"
                    )
            self.store.verify_documents(ref.index_id, documents)
            for doc in documents:
                expected[doc["point_id"]] = (doc, chunks[doc["chunk_id"]], ref)
        with self.database.sessions() as session:
            AccessPolicy(self.database).require_all_documents(
                session, [ref.document_id for ref in refs]
            )
        return expected

    def search(self, question, refs, limit):
        expected = self.preflight(refs)
        hits = self.store.query(question, refs, limit)
        result, seen = [], set()
        if not isinstance(hits, list) or len(hits) > limit:
            raise APIError(503, "keyword_response_invalid", "关键词候选数量无效。")
        for hit in hits:
            try:
                key = hit["_id"]
                doc, chunk, ref = expected[key]
                score = hit["_score"]
                valid = (
                    key not in seen
                    and hit["_source"] == doc
                    and type(score) in (int, float)
                    and math.isfinite(score)
                    and score >= 0
                )
            except (KeyError, TypeError):
                valid = False
            if not valid:
                raise APIError(
                    409, "keyword_result_invalid", "关键词结果不属于当前范围或内容不符。"
                )
            seen.add(key)
            result.append((float(score), chunk, ref))
        with self.database.sessions() as session:
            AccessPolicy(self.database).require_all_documents(
                session, [ref.document_id for ref in refs]
            )
        return result
