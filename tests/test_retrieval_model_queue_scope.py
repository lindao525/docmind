"""Direct service calls retain exact source authority through real Redis waits."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx2
import pytest
from sqlalchemy import select
from test_keyword_integration import keywords as keywords
from test_retrieval_organizer import request as simple_request
from test_stream_answer_e2e import make_corpus
from test_vector_storage import environment as environment
from test_vector_storage import vectors as vectors

from app.access.context import AccessContext, access_scope, legacy_context
from app.config import Settings
from app.database import (
    DocumentRevisionRow,
    DocumentSeriesRow,
    KnowledgeBaseMembershipRow,
    ModelCallRow,
    OrganizationMembershipRow,
    PrincipalRow,
)
from app.documents.lifecycle import LifecycleService
from app.errors import APIError
from app.request_control import RequestControl, current_control, request_control_scope
from app.reranking.dashscope import DashScopeReranker
from app.resources import lua
from app.resources.model_gate import close_resource_controller, get_resource_controller
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService


@pytest.mark.parametrize("change", ["knowledge_base_revoked", "deleted", "current_changed"])
def test_standalone_rerank_never_sends_source_or_reserves_fees_after_queue_revocation(
    environment, vectors, keywords, monkeypatch, change
):
    corpus = make_corpus(environment, vectors, keywords)
    database = vectors.database
    admin = legacy_context()
    principal_id = uuid4()
    with database.sessions.begin() as session:
        session.add(PrincipalRow(id=principal_id, display_name="queue-scope-test", active=True))
        session.flush()
        session.add(
            OrganizationMembershipRow(
                organization_id=admin.organization_id,
                principal_id=principal_id,
                role="member",
                active=True,
            )
        )
        session.flush()
        session.add(
            KnowledgeBaseMembershipRow(
                organization_id=admin.organization_id,
                knowledge_base_id=admin.default_knowledge_base_id,
                principal_id=principal_id,
                role="reader",
                active=True,
            )
        )
    # No selector: model admission alone can reauthorize only the organization.
    actor = AccessContext(
        principal_id,
        admin.organization_id,
        default_knowledge_base_id=admin.default_knowledge_base_id,
    )
    assert actor.knowledge_base_id is None
    settings = corpus.settings.model_copy(
        update={
            "resource_enabled": True,
            "answer_cache_enabled": False,
            "resource_namespace": "queue-" + uuid4().hex,
            "resource_model_wait_seconds": 10,
            "resource_model_timeout_seconds": 30,
        }
    )
    request_id, calls, waiting = uuid4(), [], threading.Event()

    def forbidden_native_request(request):
        calls.append(request)
        pytest.fail("revoked source text reached the native reranking endpoint")

    reranker = DashScopeReranker(database, settings, httpx2.MockTransport(forbidden_native_request))
    service = RetrievalService(
        vectors, corpus.query, settings, keyword_service=keywords, reranker=reranker
    )
    request = RetrievalRequest(
        question="虚构企业甲方差旅上限？", series_ids=[corpus.series_id], rerank=True
    )
    controller = get_resource_controller(settings)
    held = controller.acquire(actor, kind="model", request_id=uuid4())
    test_keys = set(controller._keys(actor, "model"))
    evaluate = controller._eval

    def observe_wait(script, keys, *args):
        result = evaluate(script, keys, *args)
        if script == lua.ACQUIRE and result[0] == "capacity":
            waiting.set()
        return result

    monkeypatch.setattr(controller, "_eval", observe_wait)

    def direct_service_call():
        assert current_control() is None
        with access_scope(actor):
            return service.search(request, request_id=request_id)

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(direct_service_call)
            try:
                assert waiting.wait(10), (
                    "full source search never reached the real Redis model wait"
                )
                assert not pending.done()
                if change == "knowledge_base_revoked":
                    with database.sessions.begin() as session:
                        session.get(
                            KnowledgeBaseMembershipRow,
                            (admin.default_knowledge_base_id, principal_id),
                        ).active = False
                elif change == "deleted":
                    with access_scope(admin):
                        LifecycleService(database).delete(corpus.series_id, 0)
                else:
                    # Move the current pointer to a different, fully published
                    # immutable revision inside this test's private schema.
                    with database.sessions.begin() as session:
                        previous = session.get(DocumentRevisionRow, UUID(corpus.old["document_id"]))
                        series = session.get(DocumentSeriesRow, corpus.series_id)
                        assert previous.state == "ready" and previous.revision_no == 1
                        series.current_revision_id = previous.id
                        series.current_revision_no = previous.revision_no
                held.release()
                with pytest.raises(APIError) as rejected:
                    pending.result(timeout=10)
                assert (
                    rejected.value.code
                    == {
                        "knowledge_base_revoked": "document_not_found",
                        "deleted": "document_not_found",
                        "current_changed": "document_current_changed",
                    }[change]
                )
                assert corpus.query.calls, (
                    "the real retrieval pipeline must run before rerank waits"
                )
                assert calls == []
                with database.sessions() as session:
                    assert (
                        session.scalar(
                            select(ModelCallRow.id).where(ModelCallRow.job_id == request_id)
                        )
                        is None
                    )
            finally:
                held.release()
    finally:
        client = controller._redis()
        client.delete(*test_keys)
        close_resource_controller(settings)


def test_search_owns_only_its_source_guard_and_preserves_outer_cache_and_request_guards(
    monkeypatch,
):
    settings = Settings(_env_file=None).model_copy(update={"resource_enabled": True})
    profile = SimpleNamespace(fingerprint="f" * 64)
    service = RetrievalService(SimpleNamespace(), SimpleNamespace(profile=profile), settings)
    checks = {"source": 0, "outer": 0, "cache": 0}

    def checked(name):
        checks[name] += 1

    monkeypatch.setattr(service, "_recheck", lambda *args: checked("source"))
    monkeypatch.setattr(service, "_preflight", lambda *args: {})
    monkeypatch.setattr(service, "_collect", lambda *args: ([], None, {"dense": 0, "keyword": 0}))
    control = RequestControl(30)
    control.set_guard(lambda: checked("outer"))
    cache_token = control.add_guard(lambda: checked("cache"))
    with request_control_scope(control):
        result = service.search(simple_request())
        assert current_control() is control and result.status == "no_candidates"
        before = dict(checks)
        control.checkpoint()
        assert checks["source"] == before["source"]
        assert checks["outer"] > before["outer"] and checks["cache"] > before["cache"]
        control.unregister_guard(cache_token)
