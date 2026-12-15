"""Explicit versioned chunk resources and stable cursor pagination."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request, Response

from app.documents.chunk_models import (
    ChunkBuildResponse,
    ChunkOptions,
    ChunkPage,
    ChunkSetInfo,
    ChunkSetPage,
    ChunkSourceSnapshot,
)
from app.documents.chunk_storage import ChunkStorage
from app.errors import APIError, ErrorResponse

router = APIRouter(
    prefix="/api/v1/documents/{document_id}/chunk-sets",
    tags=["chunks"],
    responses={code: {"model": ErrorResponse} for code in (404, 409, 422, 503)},
)


def storage(request: Request) -> ChunkStorage:
    service = request.app.state.chunk_storage
    if service is None:
        raise APIError(503, "storage_not_configured", "分块需要已配置的持久化存储。")
    return service


@router.post(
    "",
    response_model=ChunkBuildResponse,
    status_code=201,
    responses={200: {"model": ChunkBuildResponse}},
    summary="构建或复用一个不可变分块版本",
)
def build(
    document_id: UUID, request: Request, response: Response, options: ChunkOptions | None = None
) -> ChunkBuildResponse:
    result = storage(request).build(document_id, options)
    response.status_code = 200 if result.reused else 201
    return result


@router.get("", response_model=ChunkSetPage, summary="按游标列出分块版本")
def versions(
    document_id: UUID,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    before: UUID | None = None,
) -> ChunkSetPage:
    return storage(request).versions(document_id, limit, before)


@router.get("/{chunk_set_id}", response_model=ChunkSetInfo, summary="读取指定分块版本的策略与指纹")
def metadata(document_id: UUID, chunk_set_id: UUID, request: Request) -> ChunkSetInfo:
    return storage(request).metadata(document_id, chunk_set_id)


@router.get(
    "/{chunk_set_id}/source",
    response_model=ChunkSourceSnapshot,
    summary="读取该分块版本的原始来源快照",
)
def source(document_id: UUID, chunk_set_id: UUID, request: Request) -> ChunkSourceSnapshot:
    return storage(request).source(document_id, chunk_set_id)


@router.get("/{chunk_set_id}/chunks", response_model=ChunkPage, summary="按块序号游标读取指定版本")
def chunks(
    document_id: UUID,
    chunk_set_id: UUID,
    request: Request,
    after_ordinal: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
) -> ChunkPage:
    return storage(request).chunks(document_id, chunk_set_id, after_ordinal, limit)
