"""Fresh evaluation remains fresh with real storage/Redis and mocked model HTTP."""

import io
import json
from types import SimpleNamespace
from uuid import UUID

import pytest
from test_answer_cache_integration import controlled as controlled
from test_answer_cache_snapshot import cache_case as cache_case
from test_retrieval_integration import prepare
from test_stream_answer_e2e import ledger
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.evaluation.artifacts import read_json
from app.evaluation.collect import FRESH_ANSWER_CACHE_POLICY, RecordingRetrieval, collect_case
from app.evaluation.metrics import validate_observation
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from scripts import verify_answers, verify_baseline


def test_recording_preserves_live_service_interfaces_and_only_records_search():
    calls = []
    service = SimpleNamespace(
        vectors=object(),
        profile=object(),
        embedder=object(),
        _resolve_and_check=lambda request: (request, {"scope": "checked"}),
        _preflight=lambda request, **kwargs: calls.append(("preflight", kwargs)),
        guard=lambda result: calls.append(("guard", result)),
        search=lambda request, **kwargs: request,
    )
    recording = RecordingRetrieval(service)
    assert recording.profile is service.profile
    assert recording.embedder is service.embedder
    assert recording._resolve_and_check("request") == ("request", {"scope": "checked"})
    recording._preflight("request", native=False)
    recording.guard("result")
    assert calls == [("preflight", {"native": False}), ("guard", "result")]
    assert recording.traces == {}
    assert recording.search("trace", request_id="id") == "trace"
    assert recording.traces == {"id": "trace"}
    service.profile = object()
    assert recording.profile is service.profile
    with pytest.raises(AttributeError):
        recording.not_a_service_attribute


def test_collect_bypasses_warmed_cache_and_records_each_full_scope_trace(
    controlled, vector_client, tmp_path, monkeypatch
):
    case = controlled
    second, _, _ = prepare(vector_client, case.vectors)
    request = AnswerRequest(
        **(case.request.model_dump(mode="json") | {"sources": [case.source, second]})
    )
    warm = case.service.answer(request)
    assert warm.status == "answered" and warm.cache.state == "miss"
    assert len(case.calls) == 2
    assert case.service.answer(request).cache.state == "hit"
    assert len(case.calls) == 2

    base = case.service.retrieval
    guards = []
    real_guard = base.guard

    def checked_guard(result):
        guards.append(result.request_id)
        return real_guard(result)

    monkeypatch.setattr(base, "guard", checked_guard)
    recording = RecordingRetrieval(base)
    answers = AnswerService(
        recording,
        case.service.generator,
        case.settings,
        resource_controller=case.service.resource_controller,
        answer_cache=case.service.answer_cache,
    )
    refs = request.model_dump(mode="json")["sources"]
    binding = {"documents": dict(zip(("first", "second"), refs, strict=True))}
    item = {
        "case_id": "fresh-fixture",
        "question": request.question,
        "requested_documents": ["first", "second"],
    }
    observations = []
    for number, requested_mode in enumerate(("use", "refresh"), 1):
        path = tmp_path / f"observation-{number}.json"
        result = collect_case(
            item, binding, answers, recording, path, {"cache_mode": requested_mode}
        )
        assert result["state"] == "completed"
        assert result["request"]["cache_mode"] == "bypass"
        assert result["cache_policy"] == FRESH_ANSWER_CACHE_POLICY
        assert result["response"]["cache"]["state"] == "bypass"
        assert result["response"]["generation"] is not None
        assert result["response"]["verification"] is not None
        assert result["retrieval"]["request_id"] == result["request_id"]
        assert result["retrieval"]["sources"] == refs
        assert result["retrieval"]["evidence"]
        assert read_json(path) == result
        validate_observation(result)
        assert not recording.traces
        assert len(case.calls) == 2 + 2 * number
        observations.append(result)

    assert observations[0]["request_id"] != observations[1]["request_id"]
    for observation in observations:
        request_id = UUID(observation["request_id"])
        assert request_id in guards
        assert len(ledger(case.vectors, request_id)) == 2
    hit = answers.answer(request)
    assert hit.cache.state == "hit"
    assert hit.cache.provenance.origin_request_id == warm.request_id
    assert len(case.calls) == 6
    assert len(case.query.calls) == 3
    assert not recording.traces


@pytest.mark.parametrize("module", [verify_answers, verify_baseline])
def test_existing_fresh_answer_verifiers_force_bypass_without_mutating_input(module, monkeypatch):
    payload = {"question": "fixture", "cache_mode": "use"}
    sent = []

    class Response(io.BytesIO):
        status = 200

    def respond(request, **kwargs):
        sent.append(request)
        return Response(b"{}")

    monkeypatch.setattr(module, "urlopen", respond)
    module.post("http://127.0.0.1:8000", payload)
    assert sent[0].full_url == "http://127.0.0.1:8000/api/v1/answers"
    assert json.loads(sent[0].data)["cache_mode"] == "bypass"
    assert payload["cache_mode"] == "use"
