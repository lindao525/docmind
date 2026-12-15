"""Document/version-scoped raw-vector queries; text retrieval orchestration is Lesson 08."""

from uuid import UUID

from fastapi import APIRouter, Request

from app.errors import APIError, ErrorResponse
from app.vectors.models import IndexInfo, VectorMatches, VectorQuery

router = APIRouter(
    prefix="/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes",
    tags=["vector-indexes"],
    responses={code: {"model": ErrorResponse} for code in (404, 409, 422, 503)},
)


def storage(request: Request):
    service = request.app.state.vector_storage
    if service is None:
        raise APIError(503, "vector_storage_not_configured", "向量索引服务尚未配置。")
    return service


@router.get("/{index_id}", response_model=IndexInfo, summary="读取指定分块版本的索引发布状态")
def metadata(document_id: UUID, chunk_set_id: UUID, index_id: UUID, request: Request):
    return storage(request).metadata(document_id, chunk_set_id, index_id)


@router.post(
    "/{index_id}/reconcile", response_model=IndexInfo, summary="从已保存清单恢复索引，不调用模型"
)
def reconcile(document_id: UUID, chunk_set_id: UUID, index_id: UUID, request: Request):
    return storage(request).reconcile(document_id, chunk_set_id, index_id)


@router.post(
    "/{index_id}/query", response_model=VectorMatches, summary="在指定已发布索引内执行原始向量查询"
)
def query(
    document_id: UUID, chunk_set_id: UUID, index_id: UUID, body: VectorQuery, request: Request
):
    return storage(request).query(document_id, chunk_set_id, index_id, body)
