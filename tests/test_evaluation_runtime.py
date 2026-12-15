"""Real storage binding uses a model double; collection never replays paid requests."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_vector_storage import environment as environment
from test_vector_storage import vectors as vectors

from app.embeddings.contracts import IndexedVector, ProviderBatch
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.evaluation.artifacts import read_json
from app.evaluation.binding import bind_corpus
from app.evaluation.collect import RecordingRetrieval, collect_case
from app.evaluation.dataset import DatasetError, load_release
from app.evaluation.metrics import validate_observation
from scripts.build_evaluation_dataset import DESTINATION


def test_real_binding_reuses_persisted_indexes_without_another_embedding_call(
    environment, vectors, tmp_path, monkeypatch
):
    calls = []

    class FakeEmbedding:
        def __init__(self, host, key, budget, dimensions, *, settings=None):
            self.profile = make_profile(host, dimensions)

        def close(self):
            pass

        def embed(self, texts, purpose):
            calls.append(purpose)
            return ProviderBatch(
                tuple(IndexedVector(i, (1.0,) + (0.1,) * 1023) for i, _ in enumerate(texts)), 10
            )

    monkeypatch.setattr("app.evaluation.binding.DashScopeEmbedding", FakeEmbedding)
    release = load_release(DESTINATION)
    inputs = release.model_inputs(capabilities=("retrieval", "answer_generation"))["inputs"][:1]
    path = tmp_path / "binding.json"
    first = bind_corpus(release, inputs, environment.service, vectors, environment.settings, path)
    count = len(calls)
    second = bind_corpus(release, inputs, environment.service, vectors, environment.settings, path)
    assert first == second and count > 0 and len(calls) == count
    assert len(first["documents"]) == 1
    extra = next(
        i
        for i in release.model_inputs(capabilities=("retrieval", "answer_generation"))["inputs"]
        if i["requested_documents"] == ["backup-plan"]
    )
    extended = bind_corpus(
        release, inputs + [extra], environment.service, vectors, environment.settings, path
    )
    assert len(extended["documents"]) == 2 and len(calls) == count + 1
    bind_corpus(release, inputs + [extra], environment.service, vectors, environment.settings, path)
    assert len(calls) == count + 1
    state = read_json(path)
    state["documents"][inputs[0]["requested_documents"][0]]["original_sha256"] = "0" * 64
    from app.evaluation.artifacts import write_json

    write_json(path, state)
    with pytest.raises(DatasetError):
        bind_corpus(release, inputs, environment.service, vectors, environment.settings, path)
    assert len(calls) == count + 1


def test_unknown_embedding_completion_is_not_automatically_replayed(
    environment, vectors, tmp_path, monkeypatch
):
    class FailedEmbedding:
        def __init__(self, host, key, budget, dimensions, *, settings=None):
            self.profile = make_profile(host, dimensions)

        def close(self):
            pass

        def embed(self, *args):
            raise RuntimeError("unknown completion fixture")

    monkeypatch.setattr("app.evaluation.binding.DashScopeEmbedding", FailedEmbedding)
    release = load_release(DESTINATION)
    # Different source from the preceding binding test.
    item = next(
        i
        for i in release.model_inputs(capabilities=("retrieval", "answer_generation"))["inputs"]
        if i["requested_documents"] == ["personal-leave"]
    )
    path = tmp_path / "unknown.json"
    with pytest.raises(RuntimeError):
        bind_corpus(release, [item], environment.service, vectors, environment.settings, path)
    with pytest.raises(DatasetError, match="unknown"):
        bind_corpus(release, [item], environment.service, vectors, environment.settings, path)


def test_runtime_collection_preserves_retrieval_when_generation_fails(tmp_path):
    trace = SimpleNamespace(model_dump=lambda **kw: {"fixture": "retrieval-completed"})
    base = SimpleNamespace(vectors=None, search=lambda *a, **kw: trace)
    recording = RecordingRetrieval(base)

    class FailedAnswer:
        def answer(self, request, *, request_id):
            recording.search(request, request_id=request_id)
            raise APIError(503, "generation_transport", "safe error")

    item = {"case_id": "fixture", "question": "question", "requested_documents": ["doc"]}
    binding = {
        "documents": {"doc": {k: str(uuid4()) for k in ("document_id", "chunk_set_id", "index_id")}}
    }
    path = tmp_path / "observation.json"
    result = collect_case(
        item, binding, FailedAnswer(), recording, path, {"top_k": 1, "candidate_k": 1}
    )
    assert result["state"] == "error" and result["retrieval"] == {"fixture": "retrieval-completed"}
    assert not recording.traces
    validate_observation(result)
    with pytest.raises(ValueError, match="replayed"):
        collect_case(item, binding, FailedAnswer(), recording, path, {"top_k": 1, "candidate_k": 1})
