"""Scoped logical deletion and administrator-only durable maintenance admission."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request
from sqlalchemy.exc import SQLAlchemyError

from app.documents.lifecycle import LifecycleService
from app.documents.lifecycle_models import (
    DocumentLifecycleEventPage,
    DocumentLifecycleInfo,
    DocumentMaintenanceInfo,
    LifecycleMutationRequest,
    MaintenanceRequest,
)
from app.errors import APIError, ErrorResponse
from app.ingestion.models import (
    IngestionAttemptInfo,
    IngestionJobInfo,
    IngestionJobPage,
    JobEventInfo,
)
from app.ingestion.repository import JobRepository

router = APIRouter(
    prefix="/api/v1/document-series",
    tags=["document lifecycle"],
    responses={code: {"model": ErrorResponse} for code in (401, 403, 404, 409, 422, 503)},
)


def service(request: Request) -> LifecycleService:
    value = request.app.state.lifecycle_service
    if value is None:
        raise APIError(503, "storage_not_configured", "文档生命周期存储尚未配置。")
    return value


def invoke(method, *args, **kwargs):
    try:
        return method(*args, **kwargs)
    except SQLAlchemyError as exc:
        raise APIError(
            503, "document_lifecycle_unavailable", "文档生命周期数据库暂不可用。"
        ) from exc


@router.get("/{series_id}/lifecycle", response_model=DocumentLifecycleInfo)
def lifecycle(series_id: UUID, request: Request):
    return invoke(service(request).snapshot, series_id)


@router.delete("/{series_id}/lifecycle", response_model=DocumentLifecycleInfo)
def delete(series_id: UUID, body: LifecycleMutationRequest, request: Request):
    return invoke(service(request).delete, series_id, body.expected_generation)


@router.post("/{series_id}/maintenance", response_model=DocumentMaintenanceInfo, status_code=202)
def maintain(series_id: UUID, body: MaintenanceRequest, request: Request):
    return invoke(
        service(request).request_maintenance, series_id, body.kind, body.expected_generation
    )


@router.get("/{series_id}/maintenance/{maintenance_id}", response_model=DocumentMaintenanceInfo)
def maintenance(series_id: UUID, maintenance_id: UUID, request: Request):
    value = invoke(service(request).maintenance, maintenance_id)
    if value.series_id != series_id:
        raise APIError(404, "document_maintenance_not_found", "维护任务不存在或不可访问。")
    return value


@router.get("/{series_id}/audit/lifecycle", response_model=DocumentLifecycleInfo)
def audit_snapshot(series_id: UUID, request: Request):
    return invoke(service(request).snapshot, series_id, audit=True)


@router.get("/{series_id}/audit", response_model=DocumentLifecycleEventPage)
def audit(
    series_id: UUID,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
):
    return invoke(service(request).events, series_id, limit, before)


def audit_jobs(request: Request, series_id: UUID) -> JobRepository:
    # Audit works while ingestion admission/workers are disabled. It needs only
    # the authoritative database and never reads originals or internal snapshots.
    lifecycle = service(request)
    invoke(lifecycle.snapshot, series_id, audit=True)
    return JobRepository(lifecycle.database, request.app.state.settings)


@router.get(
    "/{series_id}/audit/ingestion-jobs",
    response_model=IngestionJobPage,
    summary="组织管理员按逻辑文档审计全部历史入库任务",
    description="包括已删除逻辑文档的任务元数据；严格限制于路径指定的逻辑文档。",
)
def ingestion_jobs(
    series_id: UUID,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
):
    return invoke(
        audit_jobs(request, series_id).list,
        limit,
        before,
        include_deleted=True,
        series_id=series_id,
    )


@router.get(
    "/{series_id}/audit/ingestion-jobs/{job_id}",
    response_model=IngestionJobInfo,
    summary="组织管理员审计指定历史入库任务的元数据",
    description="校验任务所属逻辑文档；不返回原文、对象存储地址或执行凭据。",
)
def ingestion_job(series_id: UUID, job_id: UUID, request: Request):
    return invoke(
        audit_jobs(request, series_id).get, job_id, include_deleted=True, series_id=series_id
    )


@router.get(
    "/{series_id}/audit/ingestion-jobs/{job_id}/events",
    response_model=list[JobEventInfo],
    summary="组织管理员审计全部执行代次的安全阶段事件",
)
def ingestion_events(series_id: UUID, job_id: UUID, request: Request):
    return invoke(
        audit_jobs(request, series_id).events, job_id, include_deleted=True, series_id=series_id
    )


@router.get(
    "/{series_id}/audit/ingestion-jobs/{job_id}/attempts",
    response_model=list[IngestionAttemptInfo],
    summary="组织管理员审计全部执行代次与保留的阶段产物清单",
    description="返回各代次的状态、时间与产物标识；不返回 claim_token 或原始文件内容。",
)
def ingestion_attempts(series_id: UUID, job_id: UUID, request: Request):
    return invoke(
        audit_jobs(request, series_id).attempts, job_id, include_deleted=True, series_id=series_id
    )
