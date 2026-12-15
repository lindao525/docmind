"""Resolve logical heads explicitly and recheck visibility at paid/output boundaries.

Read checks deliberately do not hold database/advisory locks while models run.
Already returned responses are immutable history, not revocable network bytes.
"""

from uuid import UUID

from sqlalchemy import select

from app.access.policy import AccessPolicy
from app.database import ChunkSetRow, KeywordIndexRow, VectorIndexRow
from app.documents.lifecycle import document_series_id, lifecycle_state, require_active_series
from app.documents.versions import VersionService
from app.errors import APIError
from app.retrieval.models import IndexReference


class CurrentSourceResolver:
    def __init__(self, database):
        self.database = database
        self.versions = VersionService(database)
        self.policy = AccessPolicy(database)

    def resolve(self, request):
        with self.database.sessions() as session:
            selected = []
            if request.series_ids:
                # Authorize the entire scope before resolving any head or native index.
                rows = [self.versions._series(session, identity) for identity in request.series_ids]
                for row in rows:
                    require_active_series(session, row.id)
                sources = []
                for row in rows:
                    revision = self.versions._info(session, row).current_revision
                    if (
                        revision is None
                        or revision.state != "ready"
                        or not revision.index_reference
                    ):
                        raise APIError(
                            409,
                            "document_current_not_ready",
                            "逻辑文档当前版本没有完整发布的索引；历史资料须明确选择 sources。",
                        )
                    reference = revision.index_reference
                    published = session.execute(
                        select(VectorIndexRow.id)
                        .join(ChunkSetRow, ChunkSetRow.id == VectorIndexRow.chunk_set_id)
                        .join(KeywordIndexRow, KeywordIndexRow.vector_index_id == VectorIndexRow.id)
                        .where(
                            VectorIndexRow.id == reference.index_id,
                            VectorIndexRow.state == "ready",
                            ChunkSetRow.id == reference.chunk_set_id,
                            ChunkSetRow.document_id == reference.document_id,
                            KeywordIndexRow.id == reference.keyword_index_id,
                            KeywordIndexRow.state == "ready",
                        )
                    ).scalar_one_or_none()
                    if published is None:
                        raise APIError(
                            409,
                            "document_current_not_ready",
                            "当前版本的完整索引发布记录需要修复。",
                        )
                    sources.append(
                        IndexReference(**reference.model_dump(exclude={"keyword_index_id"}))
                    )
                    selected.append(
                        {
                            "series_id": str(row.id),
                            "revision_id": str(revision.id),
                            "revision_no": revision.revision_no,
                            "generation": lifecycle_state(session, row.id)[0],
                        }
                    )
                resolved = request.model_copy(update={"sources": sources, "series_ids": []})
            else:
                self.policy.require_all_documents(
                    session, [ref.document_id for ref in request.sources]
                )
                resolved = request
                for ref in request.sources:
                    identity = document_series_id(session, ref.document_id)
                    if identity is not None and all(
                        s["series_id"] != str(identity) for s in selected
                    ):
                        require_active_series(session, identity)
                        selected.append(
                            {
                                "series_id": str(identity),
                                "generation": lifecycle_state(session, identity)[0],
                            }
                        )
            return resolved, {
                "mode": "current" if request.series_ids else "explicit",
                "series": selected,
            }

    def recheck(self, sources, selection):
        with self.database.sessions() as session:
            self.policy.require_all_documents(session, [ref.document_id for ref in sources])
            for chosen in selection["series"]:
                identity = UUID(chosen["series_id"])
                row = self.versions._series(session, identity)
                require_active_series(session, identity)
                if lifecycle_state(session, identity)[0] != chosen["generation"]:
                    raise APIError(
                        409, "document_lifecycle_conflict", "检索期间文档生命周期已变化，请重试。"
                    )
                if selection["mode"] == "current" and (
                    str(row.current_revision_id) != chosen["revision_id"]
                    or row.current_revision_no != chosen["revision_no"]
                ):
                    raise APIError(
                        409, "document_current_changed", "检索期间当前版本已变化，请重试。"
                    )
