"""Transport validation and document preview; persistence is a separate operation."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import PurePosixPath
from typing import Annotated

from fastapi import APIRouter, File, Request, UploadFile
from starlette.concurrency import run_in_threadpool

from app.config import Settings
from app.documents.models import DocumentPreview, ParsedUpload, RawUpload
from app.documents.parsers import ParserRegistry, ParsingError
from app.errors import APIError, ErrorResponse

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def display_filename(filename: str | None) -> str:
    if not filename or any(ord(char) < 32 or ord(char) == 127 for char in filename):
        raise APIError(422, "invalid_filename", "文件名缺失或包含控制字符。")
    # A display name is untrusted metadata, never a server-side storage path.
    name = filename.replace("\\", "/").rsplit("/", 1)[-1]
    if not name.strip() or name in {".", ".."}:
        raise APIError(422, "invalid_filename", "文件名无效。")
    return name


@router.post(
    "/preview",
    response_model=DocumentPreview,
    summary="解析文件并预览文本，不持久化或建立索引",
    responses={
        400: {"model": ErrorResponse, "description": "无法解析的上传请求"},
        413: {"model": ErrorResponse, "description": "单个文件超过配置上限"},
        415: {"model": ErrorResponse, "description": "尚无对应格式的解析器"},
        422: {"model": ErrorResponse, "description": "上传字段或文件内容无效"},
    },
)
async def preview_document(
    request: Request,
    file: Annotated[UploadFile, File(description="单个文件；支持格式由解析器注册表决定。")],
) -> DocumentPreview:
    upload = await read_upload(request, file)
    settings: Settings = request.app.state.settings
    text = upload.document.text
    return DocumentPreview(
        filename=upload.filename,
        size_bytes=len(upload.content),
        sha256=upload.sha256,
        declared_content_type=upload.declared_content_type,
        format=upload.document.format,
        parser=upload.document.parser,
        section_count=len(upload.document.sections),
        char_count=len(text),
        preview=text[: settings.preview_chars],
        preview_truncated=len(text) > settings.preview_chars,
        warnings=[asdict(warning) for warning in upload.document.warnings],
    )


async def read_upload(request: Request, file: UploadFile) -> ParsedUpload:
    raw = await read_raw_upload(request, file)
    registry: ParserRegistry = request.app.state.parsers
    parser = registry.find(PurePosixPath(raw.filename).suffix)
    # read_raw_upload has already verified this registered extension.
    assert parser is not None
    try:
        parsed = await run_in_threadpool(parser.parse, raw.content)
    except ParsingError as exc:
        raise APIError(exc.status_code, exc.code, str(exc)) from exc
    return ParsedUpload(
        filename=raw.filename,
        content=raw.content,
        sha256=raw.sha256,
        declared_content_type=raw.declared_content_type,
        document=parsed,
    )


async def read_raw_upload(request: Request, file: UploadFile) -> RawUpload:
    """Validate and bound transport bytes without parsing them in the HTTP process."""
    settings: Settings = request.app.state.settings
    registry: ParserRegistry = request.app.state.parsers
    try:
        # FastAPI already parsed this form. Access its cache to reject ignored extra parts.
        parts = list((await request.form()).multi_items())
        if len(parts) != 1 or parts[0][0] != "file":
            raise APIError(422, "invalid_request", "只接受名为 file 的单个文件，不接受额外字段。")
        filename = display_filename(file.filename)
        parser = registry.find(PurePosixPath(filename).suffix)
        if parser is None:
            supported = ", ".join(registry.extensions)
            raise APIError(415, "unsupported_format", f"当前已注册的文件扩展名：{supported}。")
        if file.size is not None and file.size > settings.max_upload_bytes:
            raise APIError(413, "file_too_large", "文件超过当前配置的字节数上限。")

        # This bounds the route's read, not the multipart parser or proxy request body.
        content = await file.read(settings.max_upload_bytes + 1)
        if len(content) > settings.max_upload_bytes:
            raise APIError(413, "file_too_large", "文件超过当前配置的字节数上限。")
        if not content:
            raise APIError(422, "empty_document", "上传文件为空。")
        return RawUpload(
            filename=filename,
            content=content,
            sha256=sha256(content).hexdigest(),
            declared_content_type=file.content_type,
        )
    finally:
        await file.close()
