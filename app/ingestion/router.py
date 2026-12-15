"""Authenticated admission and read-only views of durable ingestion jobs."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Query, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from app.documents.chunk_models import ChunkOptions
from app.documents.router import read_raw_upload
from app.errors import APIError, ErrorResponse
from app.ingestion.idempotency import idempotency_openapi_extra, parse_idempotency_key
from app.ingestion.models import IngestionJobInfo, IngestionJobPage, JobEventInfo
from app.ingestion.recovery import RecoveryDecision
from app.ingestion.retry_service import RetryService
from app.ingestion.submission import SubmissionResult, SubmissionService

router = APIRouter(
    prefix="/api/v1/ingestion-jobs",
    tags=["ingestion"],
    responses={code: {"model": ErrorResponse} for code in (400, 401, 403, 404, 409, 429, 503)},
)


class SubmissionOptions(ChunkOptions):
    # Query models reject unknown parameters, including attempted actor/budget/host overrides.
    model_config = ConfigDict(extra="forbid")
    knowledge_base_id: UUID | None = None


class RetryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    expected_attempt_no: int = Field(gt=0)


def service(request: Request) -> SubmissionService:
    value = request.app.state.ingestion_service
    if value is None:
        raise APIError(503, "ingestion_not_configured", "异步入库服务尚未配置。")
    return value


def apply_submission_headers(response: Response, result: SubmissionResult) -> None:
    response.headers["Location"] = f"/api/v1/ingestion-jobs/{result.job.id}"
    response.headers["Ingestion-Attempt-No"] = str(result.accepted_attempt_no)
    if result.replayed:
        response.status_code = 200
        response.headers["Idempotency-Replayed"] = "true"


def recovery_service(request: Request) -> RetryService:
    value = service(request)
    # Shared resources retain their original owner and are never closed here.
    return RetryService(value.database, value.objects, value.settings)


@router.post(
    "",
    response_model=IngestionJobInfo,
    status_code=202,
    summary="接收原文件并持久化异步入库任务",
    openapi_extra=idempotency_openapi_extra(),
    responses={
        200: {"model": IngestionJobInfo, "description": "原文件已确认的幂等重放"},
        413: {"model": ErrorResponse},
        415: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
    },
)
async def submit(
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(description="单个原文件；解析和索引在 worker 执行。")],
    parameters: Annotated[SubmissionOptions, Query()],
) -> IngestionJobInfo:
    value = service(request)
    try:
        kb_id = await run_in_threadpool(value.authorize_write, parameters.knowledge_base_id)
        key_hash = parse_idempotency_key(request)
        options = ChunkOptions(**parameters.model_dump(exclude={"knowledge_base_id"}))
        # New unkeyed requests can reject invalid policy before reading bytes. Keyed
        # replays resolve the old intent before consulting changed server defaults.
        if key_hash is None:
            await run_in_threadpool(value.frozen_plan, options)
        raw = await read_raw_upload(request, file)
        result = await run_in_threadpool(
            value.submit_result, raw, kb_id, options, idempotency_key_hash=key_hash
        )
    finally:
        await file.close()
    apply_submission_headers(response, result)
    return result.job


def _read(method, *args):
    try:
        return method(*args)
    except SQLAlchemyError as exc:
        raise APIError(503, "ingestion_unavailable", "入库任务数据库暂不可用。") from exc


@router.get("", response_model=IngestionJobPage, summary="按游标列出当前可读知识库的任务")
def jobs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
) -> IngestionJobPage:
    return _read(service(request).repository.list, limit, before)


@router.get("/{job_id}", response_model=IngestionJobInfo, summary="查询任务状态和阶段产物")
def job(job_id: UUID, request: Request) -> IngestionJobInfo:
    return _read(service(request).repository.get, job_id)


@router.get("/{job_id}/events", response_model=list[JobEventInfo], summary="读取任务的安全阶段事件")
def events(job_id: UUID, request: Request) -> list[JobEventInfo]:
    return _read(service(request).repository.events, job_id)


@router.get(
    "/{job_id}/recovery",
    response_model=RecoveryDecision,
    summary="写入者检查安全恢复证据和剩余执行次数",
)
def recovery(job_id: UUID, request: Request) -> RecoveryDecision:
    return _read(recovery_service(request).assess, job_id)


@router.post(
    "/{job_id}/retry",
    response_model=IngestionJobInfo,
    status_code=202,
    summary="凭服务器核验的原文件和检查点安全恢复任务",
    openapi_extra=idempotency_openapi_extra(required=True),
    responses={200: {"model": IngestionJobInfo, "description": "重放已受理的恢复请求"}},
)
def retry(
    job_id: UUID, request: Request, response: Response, parameters: RetryRequest
) -> IngestionJobInfo:
    if request.query_params:
        raise APIError(422, "invalid_request", "恢复接口仅接受 expected_attempt_no JSON 字段。")
    value = recovery_service(request)
    # Authorization precedes idempotency lookup and any source readback.
    _read(value.repository.get_for_recovery, job_id)
    key_hash = parse_idempotency_key(request, required=True)
    result = _read(value.retry, job_id, parameters.expected_attempt_no, key_hash)
    apply_submission_headers(response, result)
    return result.job
