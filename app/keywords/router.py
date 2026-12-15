"""Explicit replay of the local keyword manifest; no untrusted DSL or index names."""

from uuid import UUID

from fastapi import APIRouter, Request

from app.errors import APIError, ErrorResponse
from app.keywords.service import KeywordIndexInfo
from app.retrieval.models import IndexReference

router = APIRouter(
    tags=["keyword-indexes"], responses={c: {"model": ErrorResponse} for c in (404, 409, 422, 503)}
)


@router.post(
    "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/keyword-index/reconcile",
    response_model=KeywordIndexInfo,
    summary="从不可变原文发布或修复关键词索引",
)
def reconcile(document_id: UUID, chunk_set_id: UUID, index_id: UUID, request: Request):
    service = request.app.state.keyword_service
    if service is None:
        raise APIError(503, "keyword_not_configured", "关键词检索尚未启用。")
    return service.build(
        IndexReference(document_id=document_id, chunk_set_id=chunk_set_id, index_id=index_id)
    )
