"""Bounded native HTTPS adapter for the explicitly approved Beijing deployment."""

import json
import re
from contextlib import ExitStack, contextmanager
from uuid import UUID

import httpx2

from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import (
    EmbeddingError,
    EmbeddingProfile,
    IndexedVector,
    ProviderBatch,
    Purpose,
)
from app.embeddings.service import validate_response
from app.observability import emit_event, increment, operation, safe_error_category
from app.request_control import RequestCancelled, abort_response, checkpoint, current_control
from app.resources.model_gate import model_call_scope


@contextmanager
def model_observation(kind, model, **attributes):
    """One span includes admission, native RPC, validation and durable settlement."""
    with operation("model.call", operation=kind, model_alias=model, **attributes) as span:
        try:
            yield span
        except BaseException as error:
            category = safe_error_category(error)
            outcome = (
                "cancelled"
                if category == "cancelled"
                or (isinstance(error, RequestCancelled) and category != "timeout")
                else ("timeout" if category == "timeout" else "failed")
            )
            span.set_attributes(error_category=category)
            span.set_outcome(outcome)
            emit_event(
                "model_completed",
                operation=kind,
                model_alias=model,
                outcome=outcome,
                error_category=category,
            )
            raise
        else:
            span.set_outcome("success")
            emit_event("model_completed", operation=kind, model_alias=model, outcome="success")


def make_profile(host: str, dimensions: int) -> EmbeddingProfile:
    host = host.rstrip("/")
    if not re.fullmatch(
        r"https://(?:dashscope\.aliyuncs\.com|[a-zA-Z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com)", host
    ):
        raise EmbeddingError("invalid_api_host", "请配置北京地域的百炼 HTTPS API Host。")
    if dimensions not in (64, 128, 256, 512, 768, 1024, 1536, 2048):
        raise EmbeddingError("invalid_dimensions", "当前模型不支持该向量维度。")
    return EmbeddingProfile(
        provider="dashscope-beijing",
        deployment=host.removeprefix("https://"),
        model="text-embedding-v4",
        revision="local-config-2026-10-23-v2",
        dimensions=dimensions,
        tokenizer="provider-managed-not-version-exposed",
        input_policy="native-text-type-document-query-v1",
    )


class DashScopeEmbedding:
    """Send at most ten texts; the provider enforces the per-text token limit."""

    def __init__(
        self,
        host: str,
        api_key: str,
        budget: ModelBudget,
        dimensions: int = 1024,
        transport: httpx2.BaseTransport | None = None,
        *,
        settings=None,
    ) -> None:
        host = host.rstrip("/")
        if not api_key.strip():
            raise EmbeddingError("missing_api_key", "请在本机配置模型 API Key。")
        self.profile = make_profile(host, dimensions)
        self.budget = budget
        self.settings = settings
        self.client = httpx2.Client(
            base_url=host + "/api/v1/",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            timeout=httpx2.Timeout(30, connect=5, pool=5),
            follow_redirects=False,
            limits=httpx2.Limits(max_connections=2, max_keepalive_connections=2),
            transport=transport,
        )

    def close(self) -> None:
        self.client.close()

    def _request(self, path, body, tokens, operation, span) -> tuple[UUID, dict]:
        checkpoint()
        identifier = self.budget.reserve(self.profile, tokens, operation)
        span.set_attributes(model_call_id=identifier)
        complete = False
        try:
            with ExitStack() as stack:
                control = current_control()
                if control is not None:
                    stack.enter_context(control.register(self.client.close))
                checkpoint()
                increment("model_calls", operation="embedding", model_alias=self.profile.model)
                response = stack.enter_context(self.client.stream("POST", path, json=body))
                if control is not None:
                    stack.enter_context(control.register(lambda: abort_response(response)))
                checkpoint()
                if response.status_code != 200:
                    # Inspect only a bounded error body; never echo its message or source text.
                    error_raw = bytearray()
                    for part in controlled_bytes(response):
                        if len(error_raw) + len(part) > 65536:
                            break
                        error_raw.extend(part)
                    try:
                        error_body = json.loads(error_raw)
                    except ValueError:
                        error_body = {}
                    raise classify_error(response.status_code, error_body)
                raw = bytearray()
                for part in controlled_bytes(response):
                    if len(raw) + len(part) > 3 * 1024 * 1024:
                        raise EmbeddingError("provider_response_size", "模型服务响应超出大小上限。")
                    raw.extend(part)
                result = json.loads(raw)
                if not isinstance(result, dict) or result.get("code"):
                    raise EmbeddingError("provider_response", "模型服务返回的响应结构无效。")
            complete = True
            return identifier, result
        except Exception as exc:
            # A socket closed by the cancellation guardian is cancellation,
            # never a retryable provider transport failure.
            checkpoint()
            if isinstance(exc, (httpx2.HTTPError, ValueError, OSError)):
                raise EmbeddingError(
                    "provider_transport", "模型服务连接失败或响应无法解析。"
                ) from exc
            raise
        finally:
            if not complete:
                self.budget.finish(identifier, None, settle=False)

    def embed(self, texts: tuple[str, ...], purpose: Purpose) -> ProviderBatch:
        checkpoint()
        if (
            not texts
            or len(texts) > 10
            or any(not text.strip() for text in texts)
            or purpose not in ("document", "query")
        ):
            raise EmbeddingError("invalid_batch", "模型批次输入或用途无效。")
        with model_observation("embedding", self.profile.model) as span:
            with model_call_scope(
                getattr(self.budget, "database", None),
                self.settings,
                getattr(self.budget, "job_id", None),
            ):
                return self._embed(texts, purpose, span)

    def _embed(self, texts: tuple[str, ...], purpose: Purpose, span) -> ProviderBatch:
        identifier, body = self._request(
            "services/embeddings/text-embedding/text-embedding",
            {
                "model": self.profile.model,
                "input": {"texts": list(texts)},
                "parameters": {
                    "dimension": self.profile.dimensions,
                    "text_type": purpose,
                    "output_type": "dense",
                },
            },
            len(texts) * 8192,
            "embedding",
            span,
        )
        tokens = None
        verified_usage = False
        valid = False
        try:
            usage = body["usage"]
            tokens = usage.get("total_tokens", usage.get("input_tokens"))
            if type(tokens) is not int or not 0 < tokens <= len(texts) * 8192:
                raise ValueError("invalid usage")
            verified_usage = True
            batch = ProviderBatch(
                vectors=tuple(
                    IndexedVector(item["text_index"], tuple(item["embedding"]))
                    for item in body["output"]["embeddings"]
                ),
                input_tokens=tokens,
                request_id=body.get("request_id"),
            )
            validate_response(batch, len(texts), self.profile.dimensions)
            valid = True
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            raise EmbeddingError("provider_response", "模型服务返回的向量结构无效。") from exc
        finally:
            self.budget.finish(identifier, tokens if valid else None, settle=valid)
            if verified_usage:
                increment(
                    "model_input_tokens",
                    tokens,
                    operation="embedding",
                    model_alias=self.profile.model,
                )
                span.set_attributes(input_tokens=tokens)
            span.set_attributes(fee_state="succeeded" if valid else "uncertain")
        checkpoint()
        return batch


def controlled_bytes(response):
    """Check both sides of each blocking read, including the final EOF read."""
    parts = iter(response.iter_bytes())
    while True:
        checkpoint()
        try:
            part = next(parts)
        except StopIteration:
            checkpoint()
            return
        checkpoint()
        yield part


def classify_error(status: int, body: object) -> EmbeddingError:
    """Map documented input-length errors separately from unrelated HTTP 400 failures."""
    if isinstance(body, dict):
        provider_code, message = body.get("code"), body.get("message")
        if status == 400 and isinstance(message, str):
            known_length_code = provider_code in (
                "InputTooLong",
                "InvalidParameter.InputTooLong",
                "InvalidParameter.InputLength",
            )
            length_message = re.search(
                r"range of input length should be\s*\[\s*1\s*,\s*([0-9][0-9,]{0,11})\s*\]",
                message,
                re.IGNORECASE,
            )
            if known_length_code or length_message:
                context = {"max_input_tokens": "8192", "action": "rebuild_chunk_set"}
                if length_message:
                    # A backend may report an additional length guard in unspecified units.
                    # Do not reinterpret that number as a new official token limit.
                    context["provider_input_length_upper"] = length_message.group(1).replace(
                        ",", ""
                    )
                return EmbeddingError(
                    "input_too_long",
                    "供应商拒绝当前批次的输入长度；请按每条最多 8192 tokens 的要求重新分块后重试。",
                    context,
                )
    code = {
        400: "provider_input_rejected",
        401: "provider_authentication",
        403: "provider_permission",
        404: "provider_endpoint_unavailable",
        429: "provider_rate_limited",
    }.get(status, "provider_unavailable")
    return EmbeddingError(code, "模型服务拒绝请求，请检查权限、额度、接口或输入。")
