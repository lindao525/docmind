"""Safe logical document views; source URLs continue addressing physical revisions."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, File, Query, Request, Response, UploadFile
from pydantic import Field
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from app.documents.chunk_models import ChunkOptions
from app.documents.router import read_raw_upload
from app.documents.version_models import (
    DocumentRevisionInfo,
    DocumentRevisionPage,
    DocumentSeriesInfo,
    DocumentSeriesPage,
)
from app.documents.versions import VersionService
from app.errors import APIError, ErrorResponse
from app.ingestion.idempotency import idempotency_openapi_extra, parse_idempotency_key
from app.ingestion.models import IngestionJobInfo
from app.ingestion.router import apply_submission_headers
from app.ingestion.router import service as submission_service

router = APIRouter(
    prefix="/api/v1/document-series",
    tags=["document versions"],
    responses={code: {"model": ErrorResponse} for code in (401, 403, 404, 409, 422, 503)},
)
document_router = APIRouter(prefix="/api/v1/documents", tags=["document versions"])


class RevisionSubmissionOptions(ChunkOptions):
    expected_base_revision: int = Field(gt=0)


def service(request: Request) -> VersionService:
    storage = request.app.state.document_storage
    if storage is None:
        raise APIError(503, "storage_not_configured", "文档存储服务尚未配置。")
    return VersionService(storage.database)


def _read(method, *args):
    try:
        return method(*args)
    except SQLAlchemyError as exc:
        raise APIError(503, "document_versions_unavailable", "文档版本数据库暂不可用。") from exc


@router.get("", response_model=DocumentSeriesPage, summary="列出当前可读知识库的逻辑文档")
def series_list(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
) -> DocumentSeriesPage:
    return _read(service(request).list, limit, before)


@router.get("/{series_id}", response_model=DocumentSeriesInfo, summary="读取逻辑文档当前发布版本")
def series(series_id: UUID, request: Request) -> DocumentSeriesInfo:
    return _read(service(request).get, series_id)


@router.get(
    "/{series_id}/revisions",
    response_model=DocumentRevisionPage,
    summary="读取逻辑文档的不可变版本历史",
)
def revisions(
    series_id: UUID,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before_revision_no: Annotated[int | None, Query(ge=1)] = None,
) -> DocumentRevisionPage:
    return _read(service(request).revisions, series_id, limit, before_revision_no)


@router.post(
    "/{series_id}/revisions",
    response_model=IngestionJobInfo,
    status_code=202,
    summary="以严格版本基线受理新原文件，完整入库后原子发布",
    openapi_extra=idempotency_openapi_extra(),
    responses={
        200: {"model": IngestionJobInfo},
        **{code: {"model": ErrorResponse} for code in (413, 415, 429)},
    },
)
async def submit_revision(
    series_id: UUID,
    request: Request,
    response: Response,
    file: Annotated[UploadFile, File(description="新版本单个原文件；worker 负责解析和索引。")],
    parameters: Annotated[RevisionSubmissionOptions, Query()],
) -> IngestionJobInfo:
    try:
        key_hash = parse_idempotency_key(request)
        versions = service(request)
        value = submission_service(request)
        kb_id = await run_in_threadpool(_read, versions.authorize_write, series_id)
        options = ChunkOptions(**parameters.model_dump(exclude={"expected_base_revision"}))
        # A keyed replay resolves its frozen intent before consulting changed defaults.
        if key_hash is None:
            await run_in_threadpool(value.frozen_plan, options)
        raw = await read_raw_upload(request, file)
        result = await run_in_threadpool(
            value.submit_result,
            raw,
            kb_id,
            options,
            idempotency_key_hash=key_hash,
            operation="ingestion_revision",
            series_id=series_id,
            expected_base_revision=parameters.expected_base_revision,
        )
    finally:
        await file.close()
    apply_submission_headers(response, result)
    return result.job


@document_router.get(
    "/{document_id}/version",
    response_model=DocumentRevisionInfo,
    summary="按物理文档标识读取所属逻辑文档与历史版本",
)
def by_document(document_id: UUID, request: Request) -> DocumentRevisionInfo:
    return _read(service(request).by_document, document_id)
