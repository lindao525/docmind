"""One native ranking call over all unique candidates; no cross-batch score mixing."""

import json
import re
import threading
from contextlib import ExitStack
from dataclasses import replace

import httpx2

from app.embeddings.contracts import EmbeddingError
from app.embeddings.dashscope import controlled_bytes, make_profile, model_observation
from app.errors import APIError
from app.observability import increment
from app.request_control import RequestCancelled, abort_response, checkpoint, current_control
from app.reranking.budget import RerankBudget
from app.reranking.models import RerankProfile, RerankReceipt, parse_results, prepare
from app.resources.model_gate import model_call_scope
from app.retrieval.fusion import ranked


class DashScopeReranker:
    def __init__(self, database, settings, transport=None):
        host = settings.model_api_host.rstrip("/")
        make_profile(host, settings.embedding_dimensions)
        if settings.rerank_model != "qwen3-rerank" or not settings.model_api_key:
            raise ValueError("Reranking requires the approved model and credentials")
        self.database, self.settings, self.transport = database, settings, transport
        self.profile = RerankProfile(
            deployment=host.removeprefix("https://"),
            max_input_bytes=settings.rerank_max_input_bytes,
        )
        self.slots = threading.BoundedSemaphore(settings.rerank_max_parallel)

    def rerank(self, question, candidates, request_id):
        checkpoint()
        if not candidates:
            return [], None
        with model_observation("rerank", self.profile.model) as span:
            with model_call_scope(self.database, self.settings, request_id):
                return self._rerank(question, candidates, request_id, span)

    def _rerank(self, question, candidates, request_id, span):
        ordered = ranked(candidates)
        prepared = prepare(question, ordered, self.profile)
        if not self.slots.acquire(blocking=False):
            raise APIError(503, "rerank_busy", "重排序并发达到当前上限。")
        try:
            budget = RerankBudget(
                self.database,
                self.settings.model_monthly_budget_cny,
                self.settings.model_job_budget_cny,
                request_id,
            )
            try:
                identifier = budget.reserve_rerank(self.profile, prepared)
                span.set_attributes(model_call_id=identifier)
            except EmbeddingError as exc:
                raise APIError(
                    429 if exc.code == "budget_exceeded" else 503,
                    "rerank_" + exc.code,
                    "重排序预算或账本检查未通过。",
                ) from exc
            usage, provider_id = None, None
            outcome = {"output_valid": False, "error_code": "rerank_aborted"}
            try:
                with ExitStack() as stack:
                    checkpoint()
                    client = stack.enter_context(
                        httpx2.Client(
                            base_url="https://" + self.profile.deployment + "/api/v1/",
                            headers={
                                "Authorization": "Bearer "
                                + self.settings.model_api_key.get_secret_value(),
                                "Content-Type": "application/json",
                            },
                            timeout=httpx2.Timeout(
                                self.settings.rerank_timeout_seconds, connect=5, pool=5
                            ),
                            follow_redirects=False,
                            transport=self.transport,
                            limits=httpx2.Limits(max_connections=1, max_keepalive_connections=1),
                        )
                    )
                    control = current_control()
                    if control is not None:
                        stack.enter_context(control.register(client.close))
                    checkpoint()
                    increment("model_calls", operation="rerank", model_alias=self.profile.model)
                    response = stack.enter_context(
                        client.stream(
                            "POST", "services/rerank/text-rerank/text-rerank", content=prepared.body
                        )
                    )
                    if control is not None:
                        stack.enter_context(control.register(lambda: abort_response(response)))
                    checkpoint()
                    raw = bytearray()
                    for part in controlled_bytes(response):
                        if len(raw) + len(part) > 2 * 1024 * 1024:
                            raise APIError(503, "rerank_response_size", "重排序响应超过大小限制。")
                        raw.extend(part)
                    try:
                        body = json.loads(raw)
                    except (ValueError, RecursionError) as exc:
                        raise APIError(
                            503, "rerank_response_invalid", "重排序响应无法解析。"
                        ) from exc
                    if response.status_code != 200:
                        raise classify_error(response.status_code, body)
                    if not isinstance(body, dict) or body.get("code"):
                        raise APIError(503, "rerank_response_invalid", "重排序响应结构无效。")
                    stats = body.get("usage")
                    reported = stats.get("total_tokens") if isinstance(stats, dict) else None
                    provider_id = body.get("request_id")
                    if (
                        type(reported) is not int
                        or not 0 < reported <= 2**63 - 1
                        or not isinstance(provider_id, str)
                        or not 1 <= len(provider_id) <= 256
                    ):
                        raise APIError(
                            503, "rerank_usage_invalid", "重排序用量或服务请求编号无效。"
                        )
                    usage = reported
                    if usage > prepared.reserved_tokens:
                        raise APIError(
                            503, "rerank_usage_overrun", "重排序用量超过预留范围，已保留账本。"
                        )
                    scores = parse_results(body, len(prepared.texts))
                    outcome = {"output_valid": True}
            except Exception as exc:
                try:
                    checkpoint()
                except RequestCancelled as cancelled:
                    outcome["error_code"] = cancelled.code
                    raise
                if isinstance(exc, (APIError, RequestCancelled)):
                    outcome["error_code"] = exc.code
                elif isinstance(exc, (httpx2.HTTPError, OSError)):
                    outcome["error_code"] = "rerank_transport"
                    raise APIError(
                        503, "rerank_transport", "重排序模型连接失败或超时，未自动重试。"
                    ) from exc
                raise
            finally:
                budget.finish_rerank(
                    identifier,
                    usage,
                    provider_request_id=provider_id,
                    **outcome,
                )
                if usage is not None:
                    increment(
                        "model_input_tokens",
                        usage,
                        operation="rerank",
                        model_alias=self.profile.model,
                    )
                    span.set_attributes(input_tokens=usage)
            checkpoint()
            ranks = {i: r for r, i in enumerate(sorted(scores, key=lambda i: (-scores[i], i)), 1)}
            result = []
            for initial_rank, (candidate, index) in enumerate(
                zip(ordered, prepared.input_positions, strict=True), 1
            ):
                details = {key: dict(value) for key, value in candidate.score_details.items()}
                details.setdefault(str(candidate.chunk.id), {}).update(
                    first_stage={"score": candidate.score, "rank": initial_rank},
                    rerank={"input_index": index, "score": scores[index], "rank": ranks[index]},
                )
                result.append(replace(candidate, score=scores[index], score_details=details))
            receipt = RerankReceipt(
                model=self.profile.model,
                profile_sha256=self.profile.fingerprint,
                input_sha256=prepared.fingerprint,
                input_bytes=len(prepared.body),
                candidate_count=len(ordered),
                document_count=len(prepared.texts),
                input_tokens=usage,
                provider_request_id=provider_id,
                model_call_id=identifier,
            )
            return ranked(result), receipt
        finally:
            self.slots.release()


def classify_error(status, body):
    backend_length = None
    if isinstance(body, dict):
        backend_length = re.search(
            r"\b(?:query|document)\b.*?\b(?:larger|longer)\s+than\s+(\d{1,9})\b",
            str(body.get("message", "")),
            re.I,
        )
    length = isinstance(body, dict) and (
        "inputtoolong" in str(body.get("code", "")).lower()
        or re.search(
            r"(?:token|length).*(?:exceed|maximum|limit|should|must)",
            str(body.get("message", "")),
            re.I,
        )
        or backend_length
    )
    if status == 400 and length:
        return APIError(
            422,
            "rerank_input_too_long",
            "重排序输入超长，请按官方限制重新分块或缩短问题；原文未截断。",
            {
                "provider_input_length_upper": backend_length.group(1),
                "provider_length_unit": "unspecified",
            }
            if backend_length
            else None,
        )
    code = {
        400: "rerank_input_rejected",
        401: "rerank_authentication",
        403: "rerank_permission",
        429: "rerank_rate_limited",
    }.get(status, "rerank_unavailable")
    return APIError(503, code, "重排序服务拒绝请求，请检查接口、输入和账号权限。")
