"""Public lifecycle views deliberately omit original content and storage keys."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

MaintenanceKind = Literal["check", "repair", "cleanup", "restore"]
MaintenanceStatus = Literal[
    "queued", "running", "succeeded", "failed", "needs_review", "superseded"
]


class LifecycleMutationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    expected_generation: int = Field(ge=0, strict=True)


class MaintenanceRequest(LifecycleMutationRequest):
    kind: MaintenanceKind


class DocumentLifecycleInfo(BaseModel):
    series_id: UUID
    generation: int = Field(ge=0)
    deleted: bool
    deleted_at: datetime | None = None
    deleted_by: UUID | None = None
    updated_at: datetime
    maintenance_id: UUID | None = None


class DocumentMaintenanceInfo(BaseModel):
    id: UUID
    series_id: UUID
    kind: MaintenanceKind
    expected_generation: int
    status: MaintenanceStatus
    attempts: int
    error_code: str | None = None
    result: dict
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class DocumentLifecycleEventInfo(BaseModel):
    id: UUID
    series_id: UUID
    principal_id: UUID
    generation: int
    event_type: str
    maintenance_id: UUID | None = None
    details: dict
    created_at: datetime


class DocumentLifecycleEventPage(BaseModel):
    items: list[DocumentLifecycleEventInfo]
    next_cursor: UUID | None = None
