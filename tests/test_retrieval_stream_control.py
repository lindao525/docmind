"""Pre-header authorization and cancellation around retrieval's native boundaries."""

from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment
from test_retrieval_integration import QueryDouble, prepare
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.access.context import access_scope
from app.config import Settings
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.request_control import RequestCancelled, RequestControl, request_control_scope
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService


def request():
    return RetrievalRequest(
        question="不会进入进度事件的问题",
        sources=[{"document_id": uuid4(), "chunk_set_id": uuid4(), "index_id": uuid4()}],
    )


def test_cancel_after_embedding_stops_native_vector_queries():
    profile = make_profile("https://dashscope.aliyuncs.com", 1024)
    embedder = QueryDouble(profile, (1.0,) * 1024)
    control = RequestControl(30)
    old_embed = embedder.embed
    native_calls = []

    def embed(*args):
        result = old_embed(*args)
        control.cancel()
        return result

    embedder.embed = embed
    service = RetrievalService(
        SimpleNamespace(query=lambda *args: native_calls.append(args)),
        embedder,
        Settings(_env_file=None),
    )
    with request_control_scope(control), pytest.raises(RequestCancelled):
        service._collect(request(), uuid4(), {})
    assert len(embedder.calls) == 1 and native_calls == []


def test_source_progress_never_contains_question_or_source_metadata():
    model = SimpleNamespace(profile=make_profile("https://dashscope.aliyuncs.com", 1024))
    service = RetrievalService(SimpleNamespace(), model, Settings(_env_file=None))
    events, control = [], RequestControl(30)
    control.set_emitter(lambda stage, **counts: events.append((stage, counts)))

    def source_failure(_):
        raise APIError(404, "retrieval_source_not_found", "不存在。")

    service._preflight = source_failure
    with request_control_scope(control), pytest.raises(APIError):
        service.search(request())
    assert events == [("source_check", {})]


def test_real_metadata_preflight_does_not_touch_native_stores(
    environment, vectors, vector_client, monkeypatch
):
    source, profile, items = prepare(vector_client, vectors)
    embedder = QueryDouble(profile, items[0].vector)
    service = RetrievalService(vectors, embedder, environment.settings)

    def forbidden_native(*_):
        pytest.fail("HTTP preflight must not perform native-store I/O")

    monkeypatch.setattr(vectors, "validate_ready", forbidden_native)
    monkeypatch.setattr(vectors.chunks, "source", forbidden_native)
    service.preflight(RetrievalRequest(question="资料？", sources=[source]))
    assert embedder.calls == []


def test_real_current_preflight_authorizes_the_entire_scope_first(scoped):
    service = RetrievalService(
        SimpleNamespace(database=scoped.service.database),
        SimpleNamespace(profile=object()),
        scoped.settings,
    )
    selected = RetrievalRequest(
        question="资料？",
        series_ids=[scoped.documents["public"], scoped.documents["private"]],
    )
    with access_scope(scoped.reader), pytest.raises(APIError) as failure:
        service.preflight(selected)
    assert failure.value.status_code == 404
