"""Natural-language retrieval; only the question is sent to the configured embedding service."""

from fastapi import APIRouter, Request

from app.errors import APIError, ErrorResponse
from app.retrieval.models import RetrievalRequest, RetrievalResponse

router = APIRouter(
    prefix="/api/v1/retrieval",
    tags=["retrieval"],
    responses={code: {"model": ErrorResponse} for code in (404, 409, 422, 429, 503)},
)


@router.post(
    "/search",
    response_model=RetrievalResponse,
    summary="按明确历史索引或逻辑文档当前版本检索证据",
    description=(
        "sources 与 series_ids 必须且只能选择一组非空范围。series_ids 解析完整发布的当前版本，"
        "不从 legacy_ready 猜测索引。问题会发送给配置的模型服务；返回前复核可见性和当前版本。"
    ),
)
def search(body: RetrievalRequest, request: Request):
    service = request.app.state.retrieval_service
    if service is None:
        raise APIError(503, "retrieval_not_configured", "自然语言检索尚未启用。")
    return service.search(body)
