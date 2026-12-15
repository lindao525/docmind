"""Version-scoped quote readback; source existence is not user authorization."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Query, Request
from sqlalchemy.exc import SQLAlchemyError

from app.citations.models import QuoteAnchor
from app.citations.service import CitationService
from app.errors import APIError, ErrorResponse

router = APIRouter(
    tags=["citations"], responses={c: {"model": ErrorResponse} for c in (404, 409, 422, 503)}
)


@router.get(
    "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/citations/{chunk_id}",
    response_model=QuoteAnchor,
    summary="核对引用片段并返回不可变版本的原文位置",
)
def read_citation(
    document_id: UUID,
    chunk_set_id: UUID,
    index_id: UUID,
    chunk_id: UUID,
    request: Request,
    start_char: Annotated[int, Query(ge=0)],
    end_char: Annotated[int, Query(gt=0)],
    text_sha256: Annotated[str, Query(pattern=r"^[a-f0-9]{64}$")],
):
    vectors = request.app.state.vector_storage
    if vectors is None:
        raise APIError(503, "storage_not_configured", "引用读取需要索引存储。")
    try:
        return CitationService(vectors).read(
            document_id, chunk_set_id, index_id, chunk_id, start_char, end_char, text_sha256
        )
    except SQLAlchemyError as exc:
        raise APIError(503, "citation_storage_unavailable", "引用来源暂不可用。") from exc
