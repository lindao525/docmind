"""Durable preparation, idempotent Qdrant writes and database-gated publication."""

import hashlib
import math
from datetime import UTC, datetime
from uuid import UUID, uuid5

from pydantic import ValidationError
from sqlalchemy import select, text
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import ChunkRow, ChunkSetRow, Database, VectorIndexRow, VectorPointRow
from app.documents.chunk_models import ChunkData
from app.documents.chunk_storage import ChunkStorage
from app.documents.lifecycle import mutation_guard
from app.embeddings.contracts import EmbeddedItem, EmbeddingProfile
from app.errors import APIError
from app.vectors.models import (
    IndexBuildResponse,
    IndexInfo,
    VectorHit,
    VectorMatches,
    VectorQuery,
    digest,
    index_identity,
    manifest_digest,
    unit_vector,
)
from app.vectors.qdrant import QdrantStore


def info(row):
    return IndexInfo.model_validate(row, from_attributes=True)


class VectorIndexService:
    def __init__(self, database: Database, store: QdrantStore, settings: Settings):
        self.database, self.store = database, store
        self.access = AccessPolicy(database)
        self.chunks = ChunkStorage(database, settings)
        self.batch_size = settings.vector_batch_size
        self.prefix = settings.vector_collection_prefix
        self.max_chunks = settings.chunk_max_chunks

    def check(self):
        with self.database.sessions() as session:
            session.execute(select(VectorIndexRow.id).limit(1))
            session.execute(select(VectorPointRow.id).limit(1))
        self.store.check()

    def close(self):
        self.store.close()

    def _chunks(self, session, document_id, chunk_set_id, *, lock=False, include_deleted=False):
        self.access.require_document(
            session,
            document_id,
            action="write" if lock else "read",
            include_deleted=include_deleted,
        )
        query = select(ChunkSetRow).where(
            ChunkSetRow.id == chunk_set_id, ChunkSetRow.document_id == document_id
        )
        if lock:
            session.execute(text("SET LOCAL lock_timeout = '5s'"))
            query = query.with_for_update()
        version = session.scalar(query)
        if version is None:
            raise APIError(404, "chunk_set_not_found", "该文档下的分块版本不存在。")
        if not 0 < version.chunk_count <= self.max_chunks:
            raise APIError(409, "chunk_set_incomplete", "分块数量无效或超出索引任务预算。")
        chunks = session.scalars(
            select(ChunkRow).where(ChunkRow.chunk_set_id == chunk_set_id).order_by(ChunkRow.ordinal)
        ).all()
        if len(chunks) != version.chunk_count or [c.ordinal for c in chunks] != list(
            range(1, len(chunks) + 1)
        ):
            raise APIError(409, "chunk_set_incomplete", "分块版本不完整。")
        for chunk in chunks:
            if chunk.sha256 != hashlib.sha256(
                chunk.text.encode()
            ).hexdigest() or chunk.char_count != len(chunk.text):
                raise APIError(409, "chunk_text_mismatch", "保存的块文本与摘要不一致。")
        return chunks

    @staticmethod
    def _manifest_items(points):
        return [
            {"chunk_id": str(p.chunk_id), "text_sha256": p.text_sha256, "vector": p.vector}
            for p in points
        ]

    def build(
        self,
        document_id: UUID,
        chunk_set_id: UUID,
        profile: EmbeddingProfile,
        items: list[EmbeddedItem],
    ) -> IndexBuildResponse:
        current_scope(self.database)
        try:
            with mutation_guard(self.database, document_id):
                return self._build_active(document_id, chunk_set_id, profile, items)
        except SQLAlchemyError as exc:
            raise APIError(
                503, "vector_metadata_unavailable", "索引元数据确认失败，可按索引 ID 查询或恢复。"
            ) from exc

    def _build_active(
        self,
        document_id: UUID,
        chunk_set_id: UUID,
        profile: EmbeddingProfile,
        items: list[EmbeddedItem],
    ) -> IndexBuildResponse:
        identifier = None
        try:
            with self.database.sessions() as session:
                self.access.require_document(session, document_id, action="write")
            # Validate immutable historical source as well as the exact current chunk rows.
            self.chunks.source(document_id, chunk_set_id)
            if not items or len(items) > self.max_chunks:
                raise APIError(422, "vector_manifest_items", "向量清单为空或超出任务预算。")
            by_key = {item.key: item for item in items}
            if len(by_key) != len(items):
                raise APIError(422, "vector_manifest_items", "向量清单含重复块标识。")
            with self.database.sessions.begin() as session:
                chunks = self._chunks(session, document_id, chunk_set_id, lock=True)
                if set(by_key) != {str(c.id) for c in chunks}:
                    raise APIError(
                        422, "vector_manifest_items", "清单必须完整覆盖指定版本的全部块。"
                    )
                canonical = []
                for chunk in chunks:
                    item = by_key[str(chunk.id)]
                    if item.text_sha256 != chunk.sha256:
                        raise APIError(
                            409, "vector_text_mismatch", "向量绑定的文本摘要与保存的块不符。"
                        )
                    canonical.append(
                        {
                            "chunk_id": str(chunk.id),
                            "text_sha256": chunk.sha256,
                            "vector": unit_vector(item.vector, profile.dimensions),
                        }
                    )
                manifest_sha = manifest_digest(document_id, chunk_set_id, profile, canonical)
                identifier = index_identity(chunk_set_id, profile.fingerprint, manifest_sha)
                existing = session.get(VectorIndexRow, identifier)
                reused = existing is not None and existing.state == "ready"
                if existing is None:
                    session.add(
                        VectorIndexRow(
                            id=identifier,
                            chunk_set_id=chunk_set_id,
                            profile=profile.model_dump(),
                            profile_sha256=profile.fingerprint,
                            manifest_sha256=manifest_sha,
                            collection=f"{self.prefix}_{profile.fingerprint}_cosine_v1",
                            state="building",
                            point_count=len(chunks),
                            failure_code=None,
                        )
                    )
                    session.flush()
                    session.add_all(
                        [
                            VectorPointRow(
                                id=uuid5(identifier, item["chunk_id"]),
                                index_id=identifier,
                                chunk_id=UUID(item["chunk_id"]),
                                ordinal=index + 1,
                                text_sha256=item["text_sha256"],
                                vector=item["vector"],
                            )
                            for index, item in enumerate(canonical)
                        ]
                    )
            if reused:
                row, stored_profile, points, _ = self._load(document_id, chunk_set_id, identifier)
                self._verify(row, stored_profile, points, document_id)
                with self.database.sessions() as session:
                    self.access.require_document(session, document_id, action="write")
                return IndexBuildResponse(index=info(row), reused=True)
            return IndexBuildResponse(
                index=self._reconcile_active(document_id, chunk_set_id, identifier), reused=False
            )
        except SQLAlchemyError as exc:
            context = {"index_id": str(identifier)} if identifier else None
            raise APIError(
                503,
                "vector_metadata_unavailable",
                "索引元数据确认失败，可按索引 ID 查询或恢复。",
                context,
            ) from exc

    def _load(self, document_id, chunk_set_id, identifier, *, include_deleted=False):
        self.chunks.source(document_id, chunk_set_id, include_deleted=include_deleted)
        with self.database.sessions() as session:
            chunks = self._chunks(
                session, document_id, chunk_set_id, include_deleted=include_deleted
            )
            row = session.get(VectorIndexRow, identifier)
            if row is None or row.chunk_set_id != chunk_set_id:
                raise APIError(404, "vector_index_not_found", "该分块版本下的索引不存在。")
            points = session.scalars(
                select(VectorPointRow)
                .where(VectorPointRow.index_id == identifier)
                .order_by(VectorPointRow.ordinal)
            ).all()
            try:
                profile = EmbeddingProfile.model_validate(row.profile)
                canonical = self._manifest_items(points)
                valid = (
                    row.profile_sha256 == profile.fingerprint
                    and row.point_count == len(points) == len(chunks)
                    and [p.chunk_id for p in points] == [c.id for c in chunks]
                    and [p.ordinal for p in points] == list(range(1, len(points) + 1))
                    and all(
                        p.text_sha256 == c.sha256 and p.id == uuid5(identifier, str(c.id))
                        for p, c in zip(points, chunks, strict=True)
                    )
                    and row.manifest_sha256
                    == manifest_digest(document_id, chunk_set_id, profile, canonical)
                    and row.id
                    == index_identity(chunk_set_id, profile.fingerprint, row.manifest_sha256)
                )
            except (ValidationError, ValueError, TypeError, KeyError) as exc:
                raise APIError(409, "vector_manifest_corrupt", "保存的索引清单无效。") from exc
            if not valid:
                raise APIError(
                    409, "vector_manifest_corrupt", "索引清单、块对应关系或配置指纹不一致。"
                )
            return row, profile, points, chunks

    @staticmethod
    def _scope(row, document_id):
        return {
            "index_id": str(row.id),
            "document_id": str(document_id),
            "chunk_set_id": str(row.chunk_set_id),
            "profile_sha256": row.profile_sha256,
        }

    def _payload(self, row, point, document_id):
        return {
            **self._scope(row, document_id),
            "chunk_id": str(point.chunk_id),
            "text_sha256": point.text_sha256,
            "vector_sha256": digest(point.vector),
            "schema": "cosine-f32-v1",
        }

    def _verify_point(self, remote, row, point, document_id):
        try:
            vector = remote["vector"]
            valid = (
                str(remote["id"]) == str(point.id)
                and remote["payload"] == self._payload(row, point, document_id)
                and isinstance(vector, list)
                and len(vector) == len(point.vector)
                and all(
                    type(v) in (int, float)
                    and math.isfinite(v)
                    and math.isclose(v, expected, rel_tol=1e-5, abs_tol=1e-6)
                    for v, expected in zip(vector, point.vector, strict=True)
                )
            )
        except (KeyError, ValueError, TypeError, OverflowError):
            valid = False
        if not valid:
            raise APIError(
                409, "vector_index_corrupt", "向量存储中的点、载荷或数值与索引清单不一致。"
            )

    def _verify(self, row, profile, points, document_id):
        self.store.ensure_collection(row.collection, profile.dimensions, create=False)
        if self.store.count(row.collection, {"index_id": str(row.id)}) != row.point_count:
            raise APIError(409, "vector_index_incomplete", "向量存储中的索引点数量不完整。")
        for offset in range(0, len(points), self.batch_size):
            batch = points[offset : offset + self.batch_size]
            remote = self.store.retrieve(row.collection, [str(p.id) for p in batch])
            by_id = {str(p.get("id")): p for p in remote if isinstance(p, dict)}
            if len(remote) != len(batch) or len(by_id) != len(batch):
                raise APIError(409, "vector_index_incomplete", "向量存储返回的点数量不符。")
            for point in batch:
                self._verify_point(by_id.get(str(point.id), {}), row, point, document_id)

    def reconcile(self, document_id: UUID, chunk_set_id: UUID, identifier: UUID) -> IndexInfo:
        current_scope(self.database)
        try:
            with mutation_guard(self.database, document_id):
                return self._reconcile_active(document_id, chunk_set_id, identifier)
        except SQLAlchemyError as exc:
            raise APIError(
                503,
                "vector_metadata_unavailable",
                "索引发布确认失败，请按 ID 查询或恢复。",
                {"index_id": str(identifier)},
            ) from exc

    def _reconcile_active(
        self, document_id: UUID, chunk_set_id: UUID, identifier: UUID
    ) -> IndexInfo:
        with self.database.sessions() as session:
            self.access.require_document(session, document_id, action="write")
        loaded = False
        try:
            row, profile, points, _ = self._load(document_id, chunk_set_id, identifier)
            loaded = True
            with self.database.sessions.begin() as session:
                self.access.require_document(session, document_id, action="write")
                current = session.get(VectorIndexRow, identifier, with_for_update=True)
                if current.state != "ready":
                    current.state, current.failure_code = "building", None
                    current.updated_at = datetime.now(UTC)
            self.store.ensure_collection(row.collection, profile.dimensions)
            for offset in range(0, len(points), self.batch_size):
                batch = points[offset : offset + self.batch_size]
                self.store.upsert(
                    row.collection,
                    [
                        {
                            "id": str(p.id),
                            "vector": p.vector,
                            "payload": self._payload(row, p, document_id),
                        }
                        for p in batch
                    ],
                )
            self._verify(row, profile, points, document_id)
            # Recheck durable source and manifest after external I/O, before publishing.
            latest, _, _, _ = self._load(document_id, chunk_set_id, identifier)
            return self._publish_ready(identifier, latest.manifest_sha256)
        except APIError as exc:
            # A slower failed writer must never revoke another writer's successful publication.
            try:
                with self.database.sessions.begin() as session:
                    self.access.require_document(session, document_id, action="write")
                    current = session.get(VectorIndexRow, identifier, with_for_update=True)
                    if (
                        loaded
                        and current is not None
                        and current.chunk_set_id == chunk_set_id
                        and current.state != "ready"
                    ):
                        current.state, current.failure_code = "failed", exc.code
                        current.updated_at = datetime.now(UTC)
            except (APIError, SQLAlchemyError):
                pass  # Durable preparation remains queryable; no destructive compensation.
            raise APIError(
                exc.status_code, exc.code, exc.message, {"index_id": str(identifier)}
            ) from exc
        except SQLAlchemyError as exc:
            raise APIError(
                503,
                "vector_metadata_unavailable",
                "索引发布确认失败，请按 ID 查询或恢复。",
                {"index_id": str(identifier)},
            ) from exc

    def _publish_ready(self, identifier, manifest_sha):
        with self.database.sessions.begin() as session:
            current = session.get(VectorIndexRow, identifier, with_for_update=True)
            if current is not None:
                version = session.get(ChunkSetRow, current.chunk_set_id)
                if version is None:
                    raise APIError(409, "vector_manifest_changed", "索引来源分块版本缺失。")
                self.access.require_document(session, version.document_id, action="write")
            if current is None or current.manifest_sha256 != manifest_sha:
                raise APIError(409, "vector_manifest_changed", "发布前索引清单已改变。")
            current.state, current.failure_code = "ready", None
            current.updated_at = datetime.now(UTC)
            session.flush()
            result = info(current)
        return result

    def metadata(self, document_id, chunk_set_id, identifier):
        try:
            row, _, _, _ = self._load(document_id, chunk_set_id, identifier)
            return info(row)
        except SQLAlchemyError as exc:
            raise APIError(503, "vector_metadata_unavailable", "索引元数据暂不可用。") from exc

    def validate_ready(self, document_id, chunk_set_id, identifier):
        """Preflight selected sources before a caller spends a model request."""
        try:
            row, profile, points, _ = self._load(document_id, chunk_set_id, identifier)
            if row.state != "ready":
                raise APIError(409, "vector_index_not_ready", "索引尚未完成发布。")
            self._verify(row, profile, points, document_id)
            with self.database.sessions() as session:
                self.access.require_document(session, document_id)
            return profile
        except SQLAlchemyError as exc:
            raise APIError(503, "vector_metadata_unavailable", "索引元数据暂不可用。") from exc

    def citation_chunk(self, document_id, chunk_set_id, identifier, chunk_id):
        """Use the same complete manifest/source checks as retrieval before opening a quote."""
        row, profile, points, chunks = self._load(document_id, chunk_set_id, identifier)
        if row.state != "ready":
            raise APIError(409, "vector_index_not_ready", "索引尚未完成发布。")
        self._verify(row, profile, points, document_id)
        with self.database.sessions() as session:
            self.access.require_document(session, document_id)
        for chunk in chunks:
            if chunk.id == chunk_id:
                return ChunkData.model_validate(chunk, from_attributes=True)
        raise APIError(404, "citation_not_found", "该引用块不属于选定索引。")

    def indexed_chunks(self, document_id, chunk_set_id, identifier, *, include_deleted=False):
        """Authoritative PG manifest for lexical replay, without a Qdrant network dependency."""
        row, _, _, chunks = self._load(
            document_id, chunk_set_id, identifier, include_deleted=include_deleted
        )
        if row.state != "ready":
            raise APIError(409, "vector_index_not_ready", "来源版本尚未发布。")
        return [ChunkData.model_validate(c, from_attributes=True) for c in chunks]

    def query(self, document_id, chunk_set_id, identifier, query: VectorQuery):
        try:
            row, profile, points, chunks = self._load(document_id, chunk_set_id, identifier)
            if row.state != "ready":
                raise APIError(
                    409, "vector_index_not_ready", "索引尚未完成发布，不能查询部分结果。"
                )
            if query.profile_sha256 != row.profile_sha256:
                raise APIError(409, "vector_space_mismatch", "问题向量与索引的模型配置指纹不同。")
            vector = unit_vector(query.vector, profile.dimensions)
            self._verify(row, profile, points, document_id)
            remote = self.store.query(
                row.collection, vector, self._scope(row, document_id), query.limit
            )
            point_map, chunk_map = {str(p.id): p for p in points}, {c.id: c for c in chunks}
            hits, seen = [], set()
            for hit in remote:
                key = str(hit.get("id"))
                if key not in point_map or key in seen:
                    raise APIError(
                        409, "vector_index_corrupt", "查询返回不属于当前索引的点或重复点。"
                    )
                point = point_map[key]
                self._verify_point(hit, row, point, document_id)
                seen.add(key)
                hits.append(
                    VectorHit(
                        score=hit["score"],
                        chunk=ChunkData.model_validate(
                            chunk_map[point.chunk_id], from_attributes=True
                        ),
                    )
                )
            with self.database.sessions() as session:
                self.access.require_document(session, document_id)
            return VectorMatches(index_id=identifier, profile_sha256=row.profile_sha256, items=hits)
        except SQLAlchemyError as exc:
            raise APIError(503, "vector_metadata_unavailable", "索引元数据暂不可用。") from exc
