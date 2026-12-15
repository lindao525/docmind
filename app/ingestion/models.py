"""Public safe progress views and internal durable worker snapshots."""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, computed_field

JobStatus = Literal["uploading", "queued", "running", "succeeded", "failed", "needs_review"]
JobStage = Literal[
    "source_upload",
    "accepted",
    "parsing",
    "persisting",
    "chunking",
    "embedding",
    "vector_indexing",
    "keyword_indexing",
    "complete",
]


class JobProgress(BaseModel):
    completed_stages: int
    total_stages: Literal[6] = 6
    basis: Literal["completed_stages_not_elapsed_time"] = "completed_stages_not_elapsed_time"


class IngestionJobInfo(BaseModel):
    id: UUID
    organization_id: UUID
    knowledge_base_id: UUID
    target_document_id: UUID
    result_document_id: UUID | None
    filename: str
    source_size_bytes: int
    source_sha256: str
    declared_content_type: str | None
    status: JobStatus
    stage: JobStage
    chunk_set_id: UUID | None
    vector_index_id: UUID | None
    keyword_index_id: UUID | None
    failure_code: str | None
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    delivery_state: Literal["not_ready", "pending", "published", "claimed"] = "not_ready"
    dispatch_attempts: int = 0
    last_dispatch_error_code: str | None = None
    last_published_at: datetime | None = None
    attempt_no: int = 1
    series_id: UUID | None = None
    revision_id: UUID | None = None
    revision_no: int = 1
    source_verified: bool = False
    source_verified_at: datetime | None = None
    resume_from: str = "parsing"
    next_attempt_at: datetime | None = None
    max_attempts: int = 3

    @computed_field
    @property
    def progress(self) -> JobProgress:
        completed = {
            "source_upload": 0,
            "accepted": 0,
            "parsing": 0,
            "persisting": 1,
            "chunking": 2,
            "embedding": 3,
            "vector_indexing": 4,
            "keyword_indexing": 5,
            "complete": 6,
        }[self.stage]
        return JobProgress(completed_stages=completed)


class IngestionJobPage(BaseModel):
    items: list[IngestionJobInfo]
    next_cursor: UUID | None = None


class JobEventInfo(BaseModel):
    sequence: int
    stage: JobStage
    status: JobStatus
    event_code: str
    created_at: datetime
    attempt_no: int = 1


class IngestionAttemptInfo(BaseModel):
    """Attempt audit projection deliberately excludes execution authority tokens."""

    job_id: UUID
    attempt_no: int
    trigger: Literal["initial", "manual", "automatic"]
    requested_by: UUID | None
    status: JobStatus
    stage: JobStage
    failure_code: str | None
    resume_from: str
    next_attempt_at: datetime | None
    artifact_snapshot: dict[str, Any]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


@dataclass(frozen=True)
class JobSnapshot:
    id: UUID
    organization_id: UUID
    knowledge_base_id: UUID
    principal_id: UUID
    target_document_id: UUID
    result_document_id: UUID | None
    filename: str
    object_key: str
    source_size_bytes: int
    source_sha256: str
    declared_content_type: str | None
    status: str
    stage: str
    plan: dict[str, Any]
    chunk_set_id: UUID | None
    vector_index_id: UUID | None
    keyword_index_id: UUID | None
    failure_code: str | None
    claim_token: UUID | None
    lease_expires_at: datetime | None
    heartbeat_at: datetime | None
    embedding_started: bool
    embedding_complete: bool
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    attempt_no: int = 1
    series_id: UUID | None = None
    revision_id: UUID | None = None
    revision_no: int = 1
    source_verified: bool = False
    source_verified_at: datetime | None = None
    resume_from: str = "parsing"
    next_attempt_at: datetime | None = None

    @property
    def job_id(self) -> UUID:
        return self.id


@dataclass(frozen=True)
class ClaimedJob:
    snapshot: JobSnapshot
    claim_token: UUID

    def __getattr__(self, name: str) -> Any:
        return getattr(self.snapshot, name)


@dataclass(frozen=True)
class OutboxDispatch:
    job_id: UUID
    lease_token: UUID
    attempt_no: int = 1


@dataclass(frozen=True)
class UploadAdmission:
    job: IngestionJobInfo
    created: bool
    attempt_no: int
