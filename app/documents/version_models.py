"""Safe logical identities, immutable revisions, and explicitly qualified readiness."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

RevisionState = Literal["pending", "ready", "failed", "needs_review", "legacy_ready"]


class RevisionIndexReference(BaseModel):
    document_id: UUID
    chunk_set_id: UUID
    index_id: UUID
    keyword_index_id: UUID


class DocumentRevisionInfo(BaseModel):
    id: UUID
    series_id: UUID
    revision_no: int = Field(ge=1)
    target_document_id: UUID
    result_document_id: UUID | None
    job_id: UUID | None
    state: RevisionState
    filename: str
    source_sha256: str
    size_bytes: int
    created_at: datetime
    published_at: datetime | None
    index_reference: RevisionIndexReference | None = None


class DocumentSeriesInfo(BaseModel):
    id: UUID
    organization_id: UUID
    knowledge_base_id: UUID
    name: str
    latest_accepted_revision_no: int
    current_revision_no: int
    current_document_id: UUID | None
    # A legacy parsed source can be current without having two verified indexes.
    current_ready_revision_no: int | None
    current_ready_document_id: UUID | None
    current_revision: DocumentRevisionInfo | None
    created_at: datetime
    updated_at: datetime


class DocumentSeriesPage(BaseModel):
    items: list[DocumentSeriesInfo]
    next_cursor: UUID | None = None


class DocumentRevisionPage(BaseModel):
    items: list[DocumentRevisionInfo]
    next_before_revision_no: int | None = None
