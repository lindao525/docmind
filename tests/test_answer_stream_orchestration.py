"""Native streaming shares admission, provenance, support and lifecycle gates."""

import json
from uuid import uuid4

import pytest
from test_generation import (
    CitationDouble,
    GeneratorDouble,
    RetrievalDouble,
    bundle,
    settings,
    valid_answer,
)

from app.errors import APIError
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from app.request_control import RequestCancelled, RequestControl, request_control_scope


class StreamGenerator(GeneratorDouble):
    def __init__(self):
        super().__init__()
        self.stream_calls = []

    def generate_stream(self, prompt, request_id, on_delta):
        self.stream_calls.append(request_id)
        raw = json.dumps(valid_answer(), ensure_ascii=False)
        for offset in range(0, len(raw), 7):
            on_delta(raw[offset : offset + 7])
        return super().generate(prompt, request_id)


def setup_service():
    retrieval, generator = RetrievalDouble(bundle()), StreamGenerator()
    service = AnswerService(
        retrieval, generator, settings(generation_max_parallel=1), CitationDouble()
    )
    request = AnswerRequest(question="住宿上限？", sources=retrieval.result.sources)
    return service, request, retrieval, generator


def test_native_stream_keeps_shared_slot_until_manager_releases_and_records_handoff():
    service, request, retrieval, generator = setup_service()
    request_id, events = uuid4(), []
    admission = service.reserve(request_id)
    with request_control_scope(RequestControl(30)):
        result = service.answer_stream(
            request,
            request_id=request_id,
            admission=admission,
            on_event=lambda name, data: events.append((name, data)),
        )
        with pytest.raises(APIError) as busy:
            service.answer(request)
        assert busy.value.code == "generation_busy"
    assert generator.stream_calls == retrieval.calls == generator.verify_calls == [request_id]
    assert generator.decisions == ["pending_delivery"]
    assert all(name == "progress" for name, _ in events)
    assert [data["stage"] for _, data in events] == ["generating", "checking_support"]
    assert not admission.released
    service.record_delivery(result)
    assert generator.decisions == ["pending_delivery", "delivered"]
    admission.release()
    admission.release()
    assert service.answer(request).status == "answered"


def test_draft_emits_only_answer_field_and_still_requires_support_verification():
    service, request, _, generator = setup_service()
    events, request_id = [], uuid4()
    with service.reserve(request_id) as admission, request_control_scope(RequestControl(30)):
        result = service.answer_stream(
            request,
            request_id=request_id,
            admission=admission,
            draft_enabled=True,
            on_event=lambda name, data: events.append((name, data)),
        )
    drafts = [data["text"] for name, data in events if name == "draft_delta"]
    assert drafts and "".join(drafts) == valid_answer()["answer"] == result.answer
    assert generator.verify_calls == [request_id]
    assert all(set(data) == {"text"} for name, data in events if name == "draft_delta")


def test_cancel_after_generation_stops_verifier_and_records_cancelled():
    service, request, _, generator = setup_service()
    request_id, control = uuid4(), RequestControl(30)
    original = generator.generate_stream

    def generate(*args):
        result = original(*args)
        control.cancel()
        return result

    generator.generate_stream = generate
    with service.reserve(request_id) as admission, request_control_scope(control):
        with pytest.raises(RequestCancelled):
            service.answer_stream(
                request,
                request_id=request_id,
                admission=admission,
                on_event=lambda *_: None,
            )
    assert generator.verify_calls == []
    assert generator.decisions == ["cancelled"]


def test_revocation_after_verification_never_records_delivered():
    service, request, retrieval, generator = setup_service()
    revoked = False
    original = generator.verify

    def verify(*args):
        nonlocal revoked
        result = original(*args)
        revoked = True
        return result

    def guard(_):
        if revoked:
            raise APIError(403, "document_forbidden", "资料访问权限已变化。")

    generator.verify, retrieval.guard = verify, guard
    with pytest.raises(APIError) as failure:
        service.answer(request)
    assert failure.value.status_code == 403
    assert generator.decisions == []


def test_preflight_fails_whole_scope_without_retrieval_generation_or_slot_leak():
    service, request, retrieval, generator = setup_service()

    def preflight(_):
        raise APIError(403, "document_forbidden", "范围内有无权访问的资料。")

    retrieval.preflight = preflight
    with service.reserve(uuid4()), pytest.raises(APIError):
        service.preflight(request)
    assert retrieval.calls == generator.calls == generator.stream_calls == []
    assert service.slots.acquire(blocking=False)
    service.slots.release()
