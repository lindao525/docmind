"""Synchronous and bounded streaming evidence-grounded answers."""

from fastapi import APIRouter, Request

from app.errors import APIError, ErrorResponse
from app.generation.models import AnswerRequest, AnswerResponse

router = APIRouter(
    prefix="/api/v1/answers",
    tags=["answers"],
    responses={c: {"model": ErrorResponse} for c in (404, 409, 422, 429, 503)},
)


@router.post(
    "",
    response_model=AnswerResponse,
    summary="检索证据并生成带证据编号的回答",
    description=(
        "问题和选中证据会发送给已配置的百炼模型。仅适用于获准的资料。"
        "启用私有精确缓存时，use 复用已核验回答；refresh 明确重新生成并可能产生费用；"
        "bypass 不读写缓存。命中仍核验当前权限与完整来源，本次模型回执为空，"
        "历史回执见 cache.provenance。"
    ),
)
def answer(body: AnswerRequest, request: Request):
    service = request.app.state.answer_service
    if service is None:
        raise APIError(503, "generation_not_configured", "回答生成尚未启用。")
    return service.answer(body)


@router.post(
    "/stream",
    summary="逐步生成回答，并在完整质量核对后发送最终结果",
    description=(
        "POST SSE；事件为 accepted/progress/draft_delta/final/error/done。"
        "draft_delta 是未经核验的临时草稿，必须以 final 中的完整回答替换；"
        "error 必须清除草稿。断线不支持续传，重试会创建新请求并可能再次产生费用。"
    ),
    responses={200: {"content": {"text/event-stream": {}}}},
)
async def answer_stream(body: AnswerRequest, request: Request):
    if "last-event-id" in request.headers:
        raise APIError(400, "stream_resume_unsupported", "流式回答不支持续传，请明确发起新请求。")
    if "x-docmind-request-id" in request.headers:
        raise APIError(400, "stream_request_id_reserved", "问答请求标识由服务端生成。")
    service = request.app.state.answer_service
    manager = request.app.state.answer_stream_manager
    if service is None or manager is None:
        raise APIError(503, "generation_not_configured", "回答生成尚未启用。")
    return await manager.prepare(service, body, receive=request.receive)
