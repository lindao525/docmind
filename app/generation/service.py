"""One guarded answer pipeline for synchronous and native streaming transport."""

import threading
from contextlib import nullcontext
from uuid import uuid4

from sqlalchemy.exc import SQLAlchemyError

from app.access.context import current_scope
from app.citations.service import CitationService
from app.embeddings.contracts import EmbeddingError
from app.errors import APIError
from app.generation.models import AnswerCitation, AnswerRequest, AnswerResponse
from app.generation.prompt import PROMPT_VERSION, GenerationError, parse_answer, prepare_prompt
from app.generation.support import (
    SUPPORT_VERSION,
    SupportRejected,
    check_claims,
    prepare_verification,
)
from app.observability.core import bind_request_id, current_request_id, operation
from app.request_control import (
    RequestCancelled,
    RequestControl,
    checkpoint,
    current_control,
    emit_progress,
    request_control_scope,
)


class AnswerAdmission:
    """A shared answer slot; release only after the actual worker has stopped."""

    def __init__(self, service, request_id):
        self.service, self.request_id = service, request_id
        self._lock = threading.Lock()
        self._released = False
        self.model_owned = not service.resources_enabled
        self.request_lease = None
        self.prepared = False
        self.snapshot = None

    @property
    def released(self):
        with self._lock:
            return self._released

    def release(self):
        with self._lock:
            if self._released:
                return
            self._released = True
        try:
            if self.request_lease is not None:
                self.request_lease.close()
        finally:
            if self.model_owned:
                self.service.slots.release()
            if self.service.resources_enabled:
                self.service.request_slots.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.release()


class AnswerService:
    def __init__(
        self,
        retrieval,
        generator,
        settings,
        citation_service=None,
        *,
        resource_controller=None,
        answer_cache=None,
    ):
        self.retrieval, self.generator, self.settings = retrieval, generator, settings
        self.profile = generator.profile
        self.slots = threading.BoundedSemaphore(settings.generation_max_parallel)
        self.resources_enabled = getattr(settings, "resource_enabled", False)
        self.request_slots = threading.BoundedSemaphore(
            getattr(settings, "resource_local_max_requests", settings.generation_max_parallel)
        )
        self.resource_controller = resource_controller
        if self.resources_enabled and self.resource_controller is None:
            from app.resources.model_gate import get_resource_controller

            self.resource_controller = get_resource_controller(settings)
        self.answer_cache = answer_cache
        if getattr(settings, "answer_cache_enabled", False) and self.answer_cache is None:
            from app.answer_cache.service import AnswerCache

            self.answer_cache = AnswerCache(
                settings, self.resource_controller, database=generator.database
            )
        self.citations = citation_service
        if self.citations is None and hasattr(retrieval, "vectors"):
            self.citations = CitationService(retrieval.vectors)

    @staticmethod
    def _check_receipt(receipt, profile, prompt):
        if (
            receipt.profile_sha256 != profile.fingerprint
            or receipt.model != profile.model
            or receipt.prompt_version != profile.prompt_version
            or receipt.prompt_sha256 != prompt.sha256
            or receipt.input_bytes != prompt.input_bytes
            or receipt.max_input_bytes != profile.max_input_bytes
            or receipt.max_output_tokens != profile.max_output_tokens
            or receipt.finish_reason != "stop"
            or receipt.model_requests != 1
        ):
            raise GenerationError("generation_receipt_invalid", "生成回执与本次请求不一致。")

    def _refuse(self, result, receipt, reason, check, verification=None):
        checkpoint()
        self._guard(result)
        checkpoint()
        if receipt is not None:
            self.generator.record_support_decision(
                result.request_id, receipt.model_call_id, reason, verification
            )
        checkpoint()
        self._guard(result)
        checkpoint()
        return AnswerResponse(
            request_id=result.request_id,
            status="insufficient_evidence",
            answer="当前选定资料不足以完整、可靠地回答这个问题，请补充资料或缩小问题范围。",
            citations=[],
            retrieval=result,
            generation=receipt,
            reason=reason,
            claims=[],
            support_check=check,
            verification=verification,
        )

    def _guard(self, result):
        # Real RetrievalService always implements the guard. Standalone model
        # doubles have no storage or authoritative lifecycle to consult.
        guard = getattr(self.retrieval, "guard", None)
        if guard is not None:
            guard(result)

    def answer(self, request: AnswerRequest, *, request_id=None):
        # Only trusted callers can provide this; the HTTP body schema does not expose it.
        request_id = request_id if request_id is not None else current_request_id() or uuid4()
        with bind_request_id(request_id), operation("answer.execute", mode="sync"):
            return self._answer(request, request_id=request_id)

    def _answer(self, request, *, request_id):
        scope = nullcontext()
        if self.resources_enabled and current_control() is None:
            context = current_scope(getattr(self.generator, "database", None))
            scope = request_control_scope(
                RequestControl(
                    self.settings.stream_total_timeout_seconds,
                    credential_expires_at=context.verified_credential_expires_at,
                )
            )
        with scope:
            try:
                with self.reserve(request_id) as admission:
                    try:
                        if self.resources_enabled:
                            self.prepare_admission(admission, request)
                            self.preflight(request)
                        result = self._run(request, request_id=request_id, admission=admission)
                        self.check_delivery(result, admission)
                        if self.resources_enabled or self.answer_cache is not None:
                            self.record_delivery(result)
                        return result
                    finally:
                        if self.resources_enabled:
                            current_control().abort()
            except RequestCancelled as exc:
                raise APIError(
                    exc.status_code, exc.code, exc.message, {"request_id": str(request_id)}
                ) from exc

    def reserve(self, request_id):
        checkpoint()
        slots = self.request_slots if self.resources_enabled else self.slots
        if not slots.acquire(blocking=False):
            raise APIError(
                503,
                "generation_busy",
                "问答并发达到当前上限，请稍后重试。",
                {"request_id": str(request_id)},
            )
        return AnswerAdmission(self, request_id)

    def prepare_admission(self, admission, request):
        """Worker-only Redis request admission; every hit still consumes request rate."""
        if not self.resources_enabled or admission.prepared:
            return
        from app.resources.request_gate import RequestLeaseOwner

        admission.request_lease = RequestLeaseOwner(
            self.resource_controller,
            self.settings,
            admission.request_id,
            getattr(self.generator, "database", None),
        )
        admission.prepared = True

    def _acquire_model_slot(self, admission):
        if not self.resources_enabled or admission.model_owned:
            return
        checkpoint()
        if not self.slots.acquire(blocking=False):
            raise APIError(503, "generation_busy", "问答并发达到当前上限，请稍后重试。")
        admission.model_owned = True
        checkpoint()

    def check_delivery(self, result, admission):
        """Full pinned key recheck immediately before final server handoff."""
        checkpoint()
        if admission.snapshot is not None:
            admission.snapshot.recheck(result)
        checkpoint()

    def preflight(self, request):
        """Pre-header whole-scope authorization and configuration/resource checks."""
        checkpoint()
        if self.generator.profile != self.profile:
            raise APIError(503, "generation_profile_changed", "运行中的回答模型配置发生变化。")
        # Real RetrievalService always supplies this; unit doubles may have no storage.
        preflight = getattr(self.retrieval, "preflight", None)
        if preflight is not None:
            preflight(request)
        checkpoint()

    def answer_stream(
        self, request: AnswerRequest, *, request_id, admission, on_event, draft_enabled=False
    ):
        if (
            not isinstance(admission, AnswerAdmission)
            or admission.service is not self
            or admission.request_id != request_id
            or admission.released
        ):
            raise ValueError("A live matching answer admission is required")
        control = current_control()
        if control is None:
            raise ValueError("Streaming answers require request_control_scope")
        control.set_emitter(
            lambda stage, **counts: on_event("progress", {"stage": stage, **counts})
        )
        # The HTTP manager owns the slot until worker AND resource-abort completion.
        with bind_request_id(request_id), operation("answer.execute", mode="stream"):
            return self._run(
                request,
                request_id=request_id,
                streaming=True,
                on_event=on_event,
                draft_enabled=draft_enabled,
                admission=admission,
            )

    def record_delivery(self, result, decision="delivered"):
        """Record server handoff, never a claim that a client has read the answer."""
        if result.cache is not None and result.cache.state == "hit":
            return
        if result.generation is not None and result.status == "answered":
            self.generator.record_support_decision(
                result.request_id, result.generation.model_call_id, decision, result.verification
            )

    def _run(self, request, *, request_id, admission, **kwargs):
        try:
            self.prepare_admission(admission, request)
            if self.answer_cache is None:
                self._acquire_model_slot(admission)
                return self._compute(request, request_id=request_id, **kwargs)
            from app.answer_cache.snapshot import CacheSnapshot

            snapshot = CacheSnapshot.prepare(self, request)
            admission.snapshot = snapshot
            control = current_control()
            if control is not None:
                # Keep this pinned snapshot through the final ASGI handoff as well.
                control.set_guard(snapshot.guard)
            with self.answer_cache.begin(snapshot, request_id, mode=request.cache_mode) as cache:
                if cache.hit_response is not None:
                    emit_progress("cache_hit")
                    checkpoint()
                    return cache.hit_response
                self._acquire_model_slot(admission)
                response = self._compute(
                    request, request_id=request_id, snapshot=snapshot, **kwargs
                )
                cache.ensure_lease()
                snapshot.recheck(response)
                return cache.store(response)
        except APIError as exc:
            raise APIError(
                exc.status_code,
                exc.code,
                exc.message,
                {**(exc.context or {}), "request_id": str(request_id)},
                headers=exc.headers,
            ) from exc

    def _compute(
        self,
        request,
        *,
        request_id,
        streaming=False,
        on_event=None,
        draft_enabled=False,
        snapshot=None,
    ):
        receipt = verification_receipt = None
        try:
            checkpoint()
            if self.generator.profile != self.profile:
                raise GenerationError(
                    "generation_profile_changed", "运行中的回答模型配置发生变化。"
                )
            result = self.retrieval.search(request, request_id=request_id)
            control = current_control()
            if control is not None:
                control.set_guard(
                    snapshot.guard if snapshot is not None else lambda: self._guard(result)
                )
            checkpoint()
            if result.request_id != request_id or result.question != request.question:
                raise GenerationError("evidence_bundle_invalid", "检索返回的问题或请求标识不一致。")
            if snapshot is not None:
                snapshot.recheck(result)
            if not result.evidence:
                return self._refuse(
                    result,
                    None,
                    result.status,
                    {"policy": "claim-quotes-v1", "stage": "no_evidence"},
                )
            prompt = prepare_prompt(result, self.profile.max_input_bytes)
            self._guard(result)
            checkpoint()
            emit_progress("generating", evidence_count=len(result.evidence))
            with operation(
                "generation.stream" if streaming else "generation.answer",
                stage="generation",
                template_version=PROMPT_VERSION,
            ):
                if streaming:
                    extractor = None
                    if draft_enabled:
                        from app.generation.sse import DraftAnswerExtractor

                        extractor = DraftAnswerExtractor()

                    def on_delta(part):
                        checkpoint()
                        if extractor is not None:
                            delta = extractor.feed(part)
                            if delta:
                                checkpoint()
                                on_event("draft_delta", {"text": delta})
                                checkpoint()

                    generated = self.generator.generate_stream(prompt, request_id, on_delta)
                else:
                    generated = self.generator.generate(prompt, request_id)
            with operation("answer.validate", stage="support"):
                receipt = generated.receipt
                checkpoint()
                self._check_receipt(receipt, self.profile, prompt)
                answer = parse_answer(generated.answer.model_dump_json(), prompt.evidence_ids)
                if answer.status == "insufficient_evidence":
                    return self._refuse(
                        result,
                        receipt,
                        "model_reported_insufficient",
                        {"policy": "claim-quotes-v1", "stage": "model_refused"},
                    )
                if self.citations is None:
                    raise GenerationError("citation_not_configured", "回答核对需要历史来源服务。")
                emit_progress("checking_support", claim_count=len(answer.claims))
                checkpoint()
                try:
                    claims = check_claims(answer, result, self.citations.snapshots(result.evidence))
                except SupportRejected as exc:
                    return self._refuse(
                        result,
                        receipt,
                        exc.reason,
                        {"policy": "claim-quotes-v1", "stage": "deterministic_rejected"},
                    )
                checkpoint()
            with operation("answer.verify", stage="support", template_version=SUPPORT_VERSION):
                verification_profile = self.generator.verification_profile
                support_prompt = prepare_verification(
                    result, answer, verification_profile.max_input_bytes
                )
                self._guard(result)
                checkpoint()
                verified = self.generator.verify(support_prompt, request_id)
                verification_receipt = verified.receipt
                checkpoint()
                self._check_receipt(verified.receipt, verification_profile, support_prompt)
                verdict = verified.verdict
                ids = [v.claim_id for v in verdict.claims]
                if len(set(ids)) != len(ids) or set(ids) != {c.claim_id for c in answer.claims}:
                    raise GenerationError("support_invalid_output", "核对结果未覆盖全部陈述。")
                check = {
                    "policy": "claim-quotes-v1",
                    "stage": "auxiliary_model_checked",
                    "exact_quotes": True,
                    "numeric_gate": True,
                    "semantic_check_is_auxiliary": True,
                    "verdict": verdict.model_dump(),
                }
                reason = (
                    "conflicting_evidence"
                    if verdict.conflict
                    else "question_not_fully_answered"
                    if not verdict.evidence_sufficient
                    else "claim_not_supported"
                    if not all(c.supported for c in verdict.claims)
                    else None
                )
                if reason:
                    return self._refuse(result, receipt, reason, check, verified.receipt)
            by_id = {e.evidence_id: e for e in result.evidence}
            citations = [
                AnswerCitation(
                    evidence_id=i, text_sha256=by_id[i].text_sha256, sources=by_id[i].sources
                )
                for i in answer.citations
            ]
            self._guard(result)
            checkpoint()
            response = AnswerResponse(
                request_id=request_id,
                status=answer.status,
                answer=answer.answer,
                citations=citations,
                retrieval=result,
                generation=receipt,
                reason="model_reported_insufficient"
                if answer.status == "insufficient_evidence"
                else None,
                claims=claims,
                support_check=check,
                verification=verified.receipt,
            )
            self.record_delivery(
                response,
                "pending_delivery"
                if streaming or self.resources_enabled or self.answer_cache is not None
                else "delivered",
            )
            return response
        except RequestCancelled:
            if receipt is not None:
                try:
                    self.generator.record_support_decision(
                        request_id, receipt.model_call_id, "cancelled", verification_receipt
                    )
                except (GenerationError, EmbeddingError, SQLAlchemyError):
                    # Preserve cooperative cancellation; an already charged invocation
                    # remains in the durable ledger even if its annotation is unavailable.
                    pass
            raise
        except (GenerationError, EmbeddingError) as exc:
            status = 429 if exc.code == "budget_exceeded" else 503
            if exc.code in ("generation_input_budget", "generation_input_too_long"):
                status = 422
            raise APIError(
                status,
                exc.code,
                exc.message if isinstance(exc, GenerationError) else str(exc),
                {"request_id": str(request_id)},
            ) from exc
        except SQLAlchemyError as exc:
            raise APIError(
                503,
                "generation_storage_unavailable",
                "问答账本或存储暂不可用。",
                {"request_id": str(request_id)},
            ) from exc
        except APIError as exc:
            raise APIError(
                exc.status_code,
                exc.code,
                exc.message,
                {**(exc.context or {}), "request_id": str(request_id)},
                headers=exc.headers,
            ) from exc
