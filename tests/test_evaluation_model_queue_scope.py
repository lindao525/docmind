"""Bound document batches keep write/lifecycle authority during real model waits."""

import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import UUID, uuid4

import httpx2
import pytest
from sqlalchemy import select
from test_retrieval_integration import prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.access.context import AccessContext, access_scope, legacy_context
from app.database import (
    KnowledgeBaseMembershipRow,
    ModelCallRow,
    OrganizationMembershipRow,
    PrincipalRow,
)
from app.documents.lifecycle import LifecycleService
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding
from app.embeddings.service import EmbeddingService
from app.errors import APIError
from app.evaluation.binding import _embedding_source_scope
from app.resources import lua
from app.resources.model_gate import close_resource_controller, get_resource_controller


@pytest.mark.parametrize("change", ["write_revoked", "deleted"])
def test_bound_document_embedding_stops_before_fees_when_authority_changes_in_model_queue(
    environment, vectors, vector_client, monkeypatch, change
):
    source, _, _ = prepare(vector_client, vectors)
    document_id, chunk_set_id = UUID(source["document_id"]), UUID(source["chunk_set_id"])
    chunks = vectors.chunks.chunks(document_id, chunk_set_id, 0, 100).items
    inputs = [EmbeddingInput(str(chunk.id), chunk.text) for chunk in chunks]
    database, admin, principal_id = vectors.database, legacy_context(), uuid4()
    with database.sessions.begin() as session:
        session.add(PrincipalRow(id=principal_id, display_name="bound-source-editor", active=True))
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
                role="editor",
                active=True,
            )
        )
    actor = AccessContext(
        principal_id,
        admin.organization_id,
        default_knowledge_base_id=admin.default_knowledge_base_id,
    )
    settings = environment.settings.model_copy(
        update={
            "resource_enabled": True,
            "answer_cache_enabled": False,
            "resource_namespace": "bound-" + uuid4().hex,
            "resource_model_wait_seconds": 10,
            "model_api_host": "https://fixture.cn-beijing.maas.aliyuncs.com",
        }
    )
    controller, request_id = get_resource_controller(settings), uuid4()
    held = controller.acquire(actor, kind="model", request_id=uuid4())
    keys, waiting, calls = set(controller._keys(actor, "model")), threading.Event(), []
    evaluate = controller._eval

    def observe_wait(script, keys, *args):
        result = evaluate(script, keys, *args)
        if script == lua.ACQUIRE and result[0] == "capacity":
            waiting.set()
        return result

    def forbidden_request(request):
        calls.append(request)
        pytest.fail("unauthorized document text reached the embedding endpoint")

    monkeypatch.setattr(controller, "_eval", observe_wait)

    def embed_bound_sources():
        with access_scope(actor):
            provider = DashScopeEmbedding(
                settings.model_api_host,
                "offline-fixture",
                ModelBudget(
                    database,
                    settings.model_monthly_budget_cny,
                    settings.model_job_budget_cny,
                    request_id,
                ),
                transport=httpx2.MockTransport(forbidden_request),
                settings=settings,
            )
            try:
                with _embedding_source_scope(database, settings, [(document_id, chunk_set_id)]):
                    return EmbeddingService(
                        provider, BatchLimits(max_items=10, max_input_tokens=8192)
                    ).run(inputs, "document")
            finally:
                provider.close()

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            pending = pool.submit(embed_bound_sources)
            try:
                assert waiting.wait(10), "native document batch did not reach Redis capacity wait"
                if change == "write_revoked":
                    with database.sessions.begin() as session:
                        session.get(
                            KnowledgeBaseMembershipRow,
                            (admin.default_knowledge_base_id, principal_id),
                        ).role = "reader"
                else:
                    with access_scope(admin):
                        LifecycleService(database).delete(document_id, 0)
                held.release()
                with pytest.raises(APIError) as rejected:
                    pending.result(timeout=10)
                assert (
                    rejected.value.code
                    == {
                        "write_revoked": "knowledge_base_write_forbidden",
                        "deleted": "document_not_found",
                    }[change]
                )
                assert not calls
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
        controller._redis().delete(*keys)
        close_resource_controller(settings)
