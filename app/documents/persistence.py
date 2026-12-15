"""Persistent document routes; authorize the target before parsing uploaded bytes."""

from typing import Annotated
from urllib.parse import quote
from uuid import UUID

from fastapi import APIRouter, File, Query, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from starlette.responses import Response

from app.access.policy import AccessPolicy
from app.documents.models import DocumentContent, DocumentInfo, DocumentPage
from app.documents.router import read_upload
from app.documents.storage import DocumentStorage
from app.errors import APIError, ErrorResponse

router = APIRouter(
    prefix="/api/v1/documents",
    tags=["documents"],
    responses={code: {"model": ErrorResponse} for code in (400, 404, 409, 413, 415, 422, 503)},
)


def storage(request: Request) -> DocumentStorage:
    service = request.app.state.document_storage
    if service is None:
        raise APIError(
            503, "storage_not_configured", "持久化未启用，请配置 PostgreSQL 与对象存储。"
        )
    return service


@router.post("", response_model=DocumentInfo, status_code=201, summary="导入并持久化文档")
async def create_document(
    request: Request,
    file: Annotated[UploadFile, File()],
    knowledge_base_id: UUID | None = None,
) -> DocumentInfo:
    try:
        service = storage(request)

        def authorize_target() -> None:
            with service.database.sessions() as session:
                AccessPolicy(service.database).require_default_write_kb(session, knowledge_base_id)

        await run_in_threadpool(authorize_target)
        upload = await read_upload(request, file)
        return await run_in_threadpool(service.create, upload, knowledge_base_id=knowledge_base_id)
    finally:
        await file.close()


@router.get("", response_model=DocumentPage, summary="列出当前范围可读的文档")
def list_documents(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
    knowledge_base_id: UUID | None = None,
) -> DocumentPage:
    return storage(request).list(limit=limit, before=before, knowledge_base_id=knowledge_base_id)


@router.get("/{document_id}", response_model=DocumentInfo, summary="查询文档元数据与状态")
def get_document(document_id: UUID, request: Request) -> DocumentInfo:
    return storage(request).metadata(document_id)


@router.get(
    "/{document_id}/content", response_model=DocumentContent, summary="读取完整解析文本与来源单元"
)
def get_content(document_id: UUID, request: Request) -> DocumentContent:
    return storage(request).content(document_id)


@router.get("/{document_id}/original", response_class=Response, summary="下载并校验原文件")
def get_original(document_id: UUID, request: Request) -> Response:
    metadata, content = storage(request).original(document_id)
    encoded_filename = quote(metadata.filename, safe="")
    return Response(
        content=content,
        media_type="application/octet-stream",
        headers={
            "Content-Disposition": f"attachment; filename*=UTF-8''{encoded_filename}",
            "X-Content-Type-Options": "nosniff",
        },
    )


@router.post(
    "/{document_id}/reconcile", response_model=DocumentInfo, summary="恢复未完成的持久化导入"
)
def reconcile(document_id: UUID, request: Request) -> DocumentInfo:
    return storage(request).reconcile(document_id)
