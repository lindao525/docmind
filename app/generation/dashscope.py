"""Bounded native generation and genuine incremental DashScope SSE; no retries."""

import hashlib
import json
import threading
from contextlib import ExitStack
from contextvars import copy_context
from dataclasses import dataclass, field
from time import monotonic

import httpx2
from pydantic import BaseModel, ConfigDict

from app.database import ModelCallRow
from app.embeddings.dashscope import make_profile, model_observation
from app.errors import APIError
from app.generation.budget import INPUT_RESERVATION, PRICE_VERSION, GenerationBudget
from app.generation.models import GeneratedAnswer, GenerationReceipt
from app.generation.prompt import PROMPT_VERSION, GenerationError, parse_answer
from app.generation.sse import NativeSSEDecoder
from app.generation.support import SUPPORT_VERSION, VerificationResult, parse_verdict
from app.observability import increment
from app.request_control import (
    RequestCancelled,
    RequestControl,
    abort_response,
    checkpoint,
    current_control,
    request_control_scope,
)
from app.resources.model_gate import model_call_scope


class GenerationProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str = "qwen-plus-2025-12-01"
    deployment: str
    protocol: str = "dashscope-native-text-generation-v1"
    prompt_version: str = PROMPT_VERSION
    price_version: str = PRICE_VERSION
    enable_thinking: bool = False
    temperature: float = 0.1
    max_output_tokens: int = 2048
    max_input_bytes: int = 48000

    @property
    def fingerprint(self):
        raw = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(raw.encode()).hexdigest()


@dataclass(frozen=True)
class GenerationResult:
    answer: GeneratedAnswer
    receipt: GenerationReceipt


@dataclass
class _CompletionState:
    started_at: float = field(default_factory=monotonic)
    usage: tuple[int, int] | None = None
    observed_usage: tuple[int, int] | None = None
    provider_id: str | None = None
    finish: str | None = None
    content: list[str] = field(default_factory=list)
    content_bytes: int = 0
    terminal: bool = False
    native_frame_count: int = 0
    nonempty_content_deltas: int = 0
    first_content_ms: int | None = None


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate provider JSON key")
        result[key] = value
    return result


class DashScopeGenerator:
    def __init__(self, database, settings, transport=None):
        host = settings.model_api_host.rstrip("/")
        make_profile(host, settings.embedding_dimensions)  # Same approved Beijing host allowlist.
        if settings.generation_model != "qwen-plus-2025-12-01":
            raise GenerationError("generation_model_unapproved", "回答模型尚未确认价格与调用参数。")
        if not settings.model_api_key or not settings.model_api_key.get_secret_value().strip():
            raise GenerationError("generation_credentials_missing", "请配置本机模型密钥。")
        self.database, self.settings, self.transport = database, settings, transport
        self.profile = GenerationProfile(
            deployment=host.removeprefix("https://"),
            max_output_tokens=settings.generation_max_output_tokens,
            max_input_bytes=settings.generation_max_input_bytes,
        )

    def record_support_decision(self, request_id, call_id, decision, verification=None):
        with self.database.sessions.begin() as session:
            row = session.get(ModelCallRow, call_id, with_for_update=True)
            if row is None or row.job_id != request_id or row.operation != "generation":
                raise GenerationError("budget_state", "支持度决策找不到对应调用账本。")
            row.details = {
                **row.details,
                "support_policy": "claim-quotes-v1",
                "delivery_decision": decision,
                "verification_call_id": str(verification.model_call_id) if verification else None,
            }

    def generate(self, prompt, request_id):
        answer, receipt = self._complete(prompt, request_id, self.profile, parse_answer)
        return GenerationResult(answer, receipt)

    @property
    def verification_profile(self):
        return self.profile.model_copy(
            update={
                "prompt_version": SUPPORT_VERSION,
                "max_output_tokens": min(1024, self.profile.max_output_tokens),
            }
        )

    def verify(self, prompt, request_id):
        verdict, receipt = self._complete(
            prompt, request_id, self.verification_profile, parse_verdict
        )
        return VerificationResult(verdict, receipt)

    def generate_stream(self, prompt, request_id, on_delta):
        """Deliver raw JSON string increments internally; final checks stay identical.

        The caller must extract ``answer`` and label it as unverified draft before
        any optional client display. A raw increment is never a public answer.
        """
        if not callable(on_delta):
            raise GenerationError("generation_stream_callback", "缺少流式内容处理器。")
        answer, receipt = self._complete(
            prompt, request_id, self.profile, parse_answer, on_delta=on_delta
        )
        return GenerationResult(answer, receipt)

    def _complete(self, prompt, request_id, profile, parse_content, *, on_delta=None):
        checkpoint()
        kind = {
            SUPPORT_VERSION: "verify",
            "query-rewrite-v1": "rewrite",
        }.get(profile.prompt_version, "generation")
        attrs = (
            {"template_version": profile.prompt_version}
            if profile.prompt_version in {PROMPT_VERSION, SUPPORT_VERSION, "query-rewrite-v1"}
            else {}
        )
        with model_observation(kind, profile.model, **attrs) as span:
            return self._complete_observed(
                prompt,
                request_id,
                profile,
                parse_content,
                on_delta=on_delta,
                telemetry_span=span,
                model_operation=kind,
            )

    def _complete_observed(
        self,
        prompt,
        request_id,
        profile,
        parse_content,
        *,
        on_delta,
        telemetry_span,
        model_operation,
    ):
        streaming = on_delta is not None
        with ExitStack() as stack:
            control = current_control()
            if streaming and control is None:
                control = stack.enter_context(
                    request_control_scope(
                        RequestControl(
                            getattr(self.settings, "stream_total_timeout_seconds", 180),
                            first_content_timeout_seconds=getattr(
                                self.settings, "stream_first_content_timeout_seconds", 20
                            ),
                        )
                    )
                )
            stack.enter_context(model_call_scope(self.database, self.settings, request_id))
            control = current_control()
            if streaming:
                control.start_first_content()
                stop = threading.Event()
                watcher_context = copy_context()
                watcher = threading.Thread(
                    target=watcher_context.run,
                    args=(_watch_stream_deadline, control, stop),
                    name="docmind-native-stream-deadline",
                    daemon=True,
                )
                watcher.start()
                # LIFO: stop/join before discarding the local control scope.
                # The watcher may own a blocked resource closer after abort took
                # its hooks. Keep the provider worker alive until that ownership
                # actually ends; the HTTP manager bounds draining and retains
                # capacity/resources while this worker is still running.
                stack.callback(lambda: (stop.set(), watcher.join()))
            checkpoint()
            budget = GenerationBudget(
                self.database,
                self.settings.model_monthly_budget_cny,
                self.settings.model_job_budget_cny,
                request_id,
            )
            identifier = budget.reserve_generation(profile, prompt)
            telemetry_span.set_attributes(model_call_id=identifier)
            state = _CompletionState()
            error = None
            answer = None
            try:
                checkpoint()
                self._request(prompt, profile, state, on_delta)
                checkpoint()
                if state.usage[0] > INPUT_RESERVATION or state.usage[1] > profile.max_output_tokens:
                    raise GenerationError(
                        "generation_usage_overrun", "实际用量超过预留范围，已保留账本记录。"
                    )
                if state.finish == "length":
                    raise GenerationError(
                        "generation_truncated", "回答达到输出上限，未交付截断内容。"
                    )
                if state.finish != "stop":
                    raise GenerationError("generation_finish_rejected", "模型未正常完成回答。")
                checkpoint()
                answer = parse_content("".join(state.content), prompt.evidence_ids)
                checkpoint()
            except Exception as exc:
                error = exc
                # Closing an in-flight HTTP response can surface HTTPError,
                # OSError or ValueError. Preserve the actual cancellation reason.
                try:
                    if control is not None:
                        control.checkpoint_limits()
                except RequestCancelled as cancelled:
                    error = cancelled
                if isinstance(error, (GenerationError, RequestCancelled, APIError)):
                    raise error
                error = GenerationError("generation_transport", "回答模型连接失败或超时。")
                raise error from exc
            finally:
                outcome = {
                    "provider_request_id": state.provider_id,
                    "finish_reason": state.finish,
                    "output_valid": error is None,
                    "error_code": getattr(error, "code", None),
                }
                if streaming:
                    outcome.update(
                        transport="dashscope-native-sse-v1",
                        provider_stream_events=state.native_frame_count,
                        provider_content_deltas=state.nonempty_content_deltas,
                        provider_elapsed_ms=max(0, int((monotonic() - state.started_at) * 1000)),
                    )
                    if state.first_content_ms is not None:
                        outcome["provider_first_content_ms"] = state.first_content_ms
                if state.usage is None and state.observed_usage is not None:
                    outcome["observed_input_tokens_lower_bound"] = state.observed_usage[0]
                    outcome["observed_output_tokens_lower_bound"] = state.observed_usage[1]
                # Exactly one settlement, even for close races, callback errors,
                # invalid application JSON, or cancellation after terminal usage.
                budget.finish_generation(identifier, state.usage, **outcome)
                if state.usage is not None:
                    increment(
                        "model_input_tokens",
                        state.usage[0],
                        operation=model_operation,
                        model_alias=profile.model,
                    )
                    increment(
                        "model_output_tokens",
                        state.usage[1],
                        operation=model_operation,
                        model_alias=profile.model,
                    )
                    telemetry_span.set_attributes(
                        input_tokens=state.usage[0],
                        output_tokens=state.usage[1],
                    )
            return answer, GenerationReceipt(
                model=profile.model,
                profile_sha256=profile.fingerprint,
                prompt_version=profile.prompt_version,
                prompt_sha256=prompt.sha256,
                input_bytes=prompt.input_bytes,
                max_input_bytes=profile.max_input_bytes,
                max_output_tokens=profile.max_output_tokens,
                model_requests=1,
                input_tokens=state.usage[0],
                output_tokens=state.usage[1],
                provider_request_id=state.provider_id,
                model_call_id=identifier,
                finish_reason=state.finish,
            )

    def _request(self, prompt, profile, state, on_delta):
        streaming = on_delta is not None
        control = current_control()
        timeout = self.settings.generation_timeout_seconds
        if control is not None:
            timeout = max(0.001, min(timeout, control.remaining_seconds()))
        headers = {"Authorization": "Bearer " + self.settings.model_api_key.get_secret_value()}
        parameters = {
            "result_format": "message",
            "enable_thinking": False,
            "enable_search": False,
            "temperature": profile.temperature,
            "max_tokens": profile.max_output_tokens,
            "response_format": {"type": "json_object"},
        }
        if streaming:
            headers.update({"X-DashScope-SSE": "enable", "Accept": "text/event-stream"})
            parameters["incremental_output"] = True
        with ExitStack() as resources:
            client = resources.enter_context(
                httpx2.Client(
                    base_url="https://" + profile.deployment + "/api/v1/",
                    headers=headers,
                    timeout=httpx2.Timeout(timeout, connect=min(5, timeout), pool=min(5, timeout)),
                    follow_redirects=False,
                    transport=self.transport,
                    limits=httpx2.Limits(max_connections=1, max_keepalive_connections=1),
                )
            )
            if control is not None:
                resources.enter_context(control.register(client.close))
            payload = {
                "model": profile.model,
                "input": {"messages": json.loads(prompt.messages_json)},
                "parameters": parameters,
            }
            checkpoint()
            kind = {
                SUPPORT_VERSION: "verify",
                "query-rewrite-v1": "rewrite",
            }.get(profile.prompt_version, "generation")
            increment("model_calls", operation=kind, model_alias=profile.model)
            response = resources.enter_context(
                client.stream(
                    "POST",
                    "services/aigc/text-generation/generation",
                    json=payload,
                )
            )
            if control is not None:
                resources.enter_context(control.register(lambda: abort_response(response)))
            checkpoint()
            if streaming and response.status_code == 200:
                content_type = (
                    response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                )
                if content_type != "text/event-stream":
                    raise GenerationError("generation_stream_protocol", "模型未返回原生流式响应。")
                self._read_native_stream(response, state, on_delta, control)
            else:
                raw = bytearray()
                limit = 262144 if response.status_code == 200 else 65536
                for part in response.iter_bytes():
                    checkpoint()
                    if len(raw) + len(part) > limit:
                        raise GenerationError("generation_response_size", "模型响应超过大小上限。")
                    raw.extend(part)
                try:
                    body = json.loads(raw, object_pairs_hook=_unique_object)
                except (ValueError, RecursionError) as exc:
                    raise GenerationError(
                        "generation_provider_response", "模型响应无法解析。"
                    ) from exc
                if response.status_code != 200:
                    raise classify_generation_error(response.status_code, body)
                content, state.finish, state.usage, state.provider_id = parse_envelope(body)
                state.content.append(content)
                # Keep usage before this checkpoint: a completely received result
                # remains chargeable when cancellation arrives during local parsing.
                checkpoint()

    def _read_native_stream(self, response, state, on_delta, control):
        max_bytes = getattr(self.settings, "stream_provider_max_bytes", 4 * 1024 * 1024)
        max_line_bytes = getattr(self.settings, "stream_provider_max_line_bytes", 256 * 1024)
        decoder = NativeSSEDecoder(
            max_bytes=max_bytes,
            max_line_bytes=max_line_bytes,
            max_frame_bytes=min(max_bytes, max_line_bytes * 2),
            max_frames=getattr(self.settings, "stream_provider_max_events", 8192),
        )
        for part in response.iter_bytes():
            checkpoint()
            for event in decoder.feed(part):
                state.native_frame_count += 1
                self._accept_native_event(event, state)
                if state.content and state.content[-1]:
                    state.nonempty_content_deltas += 1
                    if state.first_content_ms is None:
                        state.first_content_ms = max(
                            0, int((monotonic() - state.started_at) * 1000)
                        )
                    control.mark_first_content()
                    checkpoint()
                    try:
                        on_delta(state.content[-1])
                    except (RequestCancelled, APIError):
                        raise
                    except Exception as exc:
                        raise GenerationError(
                            "generation_stream_callback", "流式内容处理失败，已停止生成。"
                        ) from exc
                checkpoint()
        decoder.finish()
        if not state.terminal:
            raise GenerationError("generation_stream_incomplete", "模型流在完成标记前中断。")

    @staticmethod
    def _accept_native_event(event, state):
        if state.terminal:
            raise GenerationError("generation_stream_protocol", "模型完成后仍返回了额外数据。")
        try:
            body = json.loads(event.data, object_pairs_hook=_unique_object)
        except (ValueError, RecursionError) as exc:
            raise GenerationError("generation_stream_protocol", "模型流式数据无法解析。") from exc
        if event.event == "error" or event.http_status not in (None, 200):
            status = event.http_status
            if isinstance(body, dict) and type(body.get("status_code")) is int:
                status = body["status_code"]
            raise classify_generation_error(status or 500, body)
        if event.event != "result":
            raise GenerationError("generation_stream_protocol", "模型流式事件类型无效。")
        content, finish, usage, provider_id = parse_native_result(body)
        if state.provider_id is not None and provider_id != state.provider_id:
            raise GenerationError("generation_stream_protocol", "模型流式请求标识不一致。")
        state.provider_id = provider_id
        if usage is not None:
            if state.observed_usage is not None and (
                usage[0] != state.observed_usage[0] or usage[1] < state.observed_usage[1]
            ):
                raise GenerationError("generation_stream_protocol", "模型流式累计用量回退。")
            state.observed_usage = usage
        if finish is not None:
            state.terminal, state.finish, state.usage = True, finish, usage
        state.content_bytes += len(content.encode("utf-8"))
        if state.content_bytes > 262144:
            raise GenerationError("generation_response_size", "模型响应超过大小上限。")
        state.content.append(content)


def _watch_stream_deadline(control, stop):
    """One bounded watcher per generation, including periods blocked in socket I/O."""
    while not stop.wait(0.025):
        first = control.first_content_deadline
        if control.cancel_event.is_set():
            control.abort()
            return
        if control.remaining_seconds() <= 0 or (
            first is not None and not control.has_first_content and monotonic() >= first
        ):
            try:
                control.checkpoint_limits()
            except RequestCancelled:
                control.abort()
                return


def parse_native_result(body):
    try:
        choice = body["output"]["choices"][0]
        finish = choice["finish_reason"]
        partial = finish is None or finish == "null"
        # Reuse all synchronous validation of role, content, tool/thinking and
        # token accounting. Usage may be absent on partial events only.
        normalized = {
            **body,
            "output": {
                **body["output"],
                "choices": [
                    {**item, "finish_reason": "partial" if partial else finish}
                    for item in body["output"]["choices"]
                ],
            },
        }
        if partial and "usage" not in body:
            normalized["usage"] = {"input_tokens": 1, "output_tokens": 0}
        content, _, usage, provider_id = parse_envelope(normalized)
        if not provider_id:
            raise ValueError("Missing native request ID")
        content.encode("utf-8", errors="strict")
        return (
            content,
            None if partial else finish,
            (usage if "usage" in body else None),
            provider_id,
        )
    except (KeyError, IndexError, TypeError, ValueError, UnicodeError) as exc:
        raise GenerationError("generation_stream_protocol", "模型流式返回结构无效。") from exc


def parse_envelope(body):
    try:
        if not isinstance(body, dict) or body.get("code"):
            raise ValueError("provider error")
        choices = body["output"]["choices"]
        if not isinstance(choices, list) or len(choices) != 1:
            raise ValueError("invalid choices")
        choice = choices[0]
        message = choice["message"]
        content, finish = message["content"], choice["finish_reason"]
        if (
            message["role"] != "assistant"
            or not isinstance(content, str)
            or not isinstance(finish, str)
            or message.get("tool_calls")
            or message.get("reasoning_content")
        ):
            raise ValueError("invalid message")
        usage = body["usage"]
        incoming, outgoing = usage["input_tokens"], usage["output_tokens"]
        if (
            type(incoming) is not int
            or type(outgoing) is not int
            or not 0 < incoming <= 1_000_000
            or not 0 <= outgoing <= 32768
        ):
            raise ValueError("invalid usage")
        if "total_tokens" in usage and (
            type(usage["total_tokens"]) is not int or usage["total_tokens"] != incoming + outgoing
        ):
            raise ValueError("inconsistent usage")
        if usage.get("output_tokens_details", {}).get("reasoning_tokens", 0) != 0:
            raise ValueError("thinking usage unexpected")
        provider_id = body.get("request_id")
        if provider_id is not None and (
            not isinstance(provider_id, str)
            or len(provider_id) > 200
            or any(ord(c) < 32 for c in provider_id)
        ):
            raise ValueError("invalid request ID")
        return content, finish, (incoming, outgoing), provider_id
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise GenerationError("generation_provider_response", "模型返回结构或用量无效。") from exc


def classify_generation_error(status, body):
    code = body.get("code", "") if isinstance(body, dict) else ""
    if status == 400 and code in (
        "InputTooLong",
        "InvalidParameter.InputTooLong",
        "InvalidParameter.InputLength",
    ):
        return GenerationError(
            "generation_input_too_long", "供应商拒绝输入长度，请缩小问题或证据范围。"
        )
    error = {
        400: "generation_input_rejected",
        401: "generation_authentication",
        403: "generation_permission",
        404: "generation_endpoint_unavailable",
        429: "generation_rate_limited",
    }.get(status, "generation_unavailable")
    return GenerationError(error, "回答模型拒绝请求，请检查权限、额度或调用参数。")
