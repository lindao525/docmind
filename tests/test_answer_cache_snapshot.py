"""Exact private keys and authoritative replay; isolated PG/S3/Qdrant, no paid calls."""

import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import httpx2
import pytest
from sqlalchemy import select
from test_generation import envelope
from test_ingestion_pipeline import pipeline_settings as pipeline_settings
from test_keyword_integration import keywords as keywords
from test_lifecycle_http_retrieval import published
from test_retrieval_integration import QueryDouble, prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.answer_cache.snapshot import CacheSnapshot, _processing, application_code_sha256
from app.config import Settings
from app.database import (
    DocumentRow,
    KnowledgeBaseMembershipRow,
    OrganizationMembershipRow,
    PrincipalRow,
    VectorIndexRow,
    VectorPointRow,
)
from app.documents.lifecycle import LifecycleService
from app.embeddings.contracts import EmbeddingProfile
from app.errors import APIError
from app.generation.dashscope import DashScopeGenerator, GenerationProfile
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from app.retrieval.service import RetrievalService


@pytest.fixture
def cache_case(environment, vectors, vector_client):
    source, profile, items = prepare(vector_client, vectors)
    query = QueryDouble(profile, items[0].vector)
    retrieval = RetrievalService(vectors, query, environment.settings)
    calls = []

    def handler(request):
        calls.append(request)
        messages = json.loads(request.content)["input"]["messages"]
        if "核对员" in messages[0]["content"]:
            content = {
                "evidence_sufficient": True,
                "conflict": False,
                "claims": [{"claim_id": "C1", "supported": True}],
            }
        else:
            quote = json.loads(messages[1]["content"])["evidence"][0]["text"]
            content = {
                "status": "answered",
                "answer": quote + "[E1]",
                "citations": ["E1"],
                "claims": [
                    {
                        "claim_id": "C1",
                        "text": quote,
                        "supports": [{"evidence_id": "E1", "quote": quote}],
                    }
                ],
            }
        return httpx2.Response(200, json=envelope(json.dumps(content)))

    generator = DashScopeGenerator(
        vectors.database, environment.settings, httpx2.MockTransport(handler)
    )
    service = AnswerService(retrieval, generator, environment.settings)
    request = AnswerRequest(question="  材料说明？  ", sources=[source])
    return SimpleNamespace(
        service=service, request=request, calls=calls, query=query, vectors=vectors, source=source
    )


def test_processing_hashes_actual_code_profiles_budgets_and_excludes_secrets():
    profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    settings = Settings(_env_file=None, model_api_key="secret-never-in-fingerprint")
    service = SimpleNamespace(
        settings=settings,
        generator=SimpleNamespace(profile=profile),
        retrieval=SimpleNamespace(
            embedder=SimpleNamespace(profile=profile), reranker=None, query_rewriter=None
        ),
    )
    first = _processing(service)
    assert first["application_code_sha256"] == application_code_sha256()
    assert len(first["application_code_sha256"]) == 64
    assert "secret-never-in-fingerprint" not in json.dumps(first)
    service.settings = settings.model_copy(update={"model_api_key": "rotated"})
    assert _processing(service) == first
    service.settings = settings.model_copy(update={"generation_max_output_tokens": 4096})
    assert _processing(service) != first
    service.settings = settings
    service.generator.profile = profile.model_copy(update={"temperature": 0.2})
    assert _processing(service) != first


def test_metadata_prepare_has_no_native_or_model_calls(cache_case, monkeypatch):
    case = cache_case

    def forbidden(*args, **kwargs):
        raise AssertionError("metadata snapshot invoked native storage")

    monkeypatch.setattr(case.vectors, "validate_ready", forbidden)
    monkeypatch.setattr(case.vectors.chunks, "source", forbidden)
    first = CacheSnapshot.prepare(case.service, case.request)
    repeated = CacheSnapshot.prepare(
        case.service, case.request.model_copy(update={"cache_mode": "refresh"})
    )
    assert first.key_material == repeated.key_material
    assert first.digest(b"private-secret") == repeated.key_digest("private-secret")
    assert first.digest(b"different-secret") != first.digest(b"private-secret")
    assert case.request.question == "材料说明？"
    assert case.calls == case.query.calls == []
    serialized = json.dumps(first.key_material)
    assert "verified_credential_expires_at" not in serialized
    assert "request_id" not in serialized


def test_private_identity_policy_and_document_hash_change_key(cache_case):
    case = cache_case
    first = CacheSnapshot.prepare(case.service, case.request)
    narrower = CacheSnapshot.prepare(case.service, case.request.model_copy(update={"top_k": 4}))
    assert first.fingerprint != narrower.fingerprint
    original = legacy_context()
    # Trusted identity must be authorized before even constructing the key.
    from dataclasses import replace

    with access_scope(replace(original, principal_id=uuid4())):
        with pytest.raises(APIError):
            CacheSnapshot.prepare(case.service, case.request)
    with case.vectors.database.sessions.begin() as session:
        session.get(DocumentRow, UUID(case.source["document_id"])).sha256 = "1" * 64
    with pytest.raises(APIError) as exc:
        first.recheck()
    assert exc.value.code == "answer_cache_source_changed"
    assert case.calls == case.query.calls == []


def test_complete_native_replay_checks_anchors_context_and_receipts_without_models(cache_case):
    case = cache_case
    snapshot = CacheSnapshot.prepare(case.service, case.request)
    answer = case.service.answer(case.request)
    assert answer.status == "answered"
    snapshot.validate_hit(answer)
    assert len(case.calls) == 2 and len(case.query.calls) == 1
    mutations = []
    wrong = answer.model_copy(deep=True)
    wrong.retrieval.context += "changed"
    mutations.append(wrong)
    wrong = answer.model_copy(deep=True)
    wrong.claims[0].anchors[0].locations[0].text += "changed"
    mutations.append(wrong)
    wrong = answer.model_copy(deep=True)
    wrong.generation.prompt_sha256 = "0" * 64
    mutations.append(wrong)
    wrong = answer.model_copy(deep=True)
    wrong.support_check["verdict"]["claims"][0]["supported"] = False
    mutations.append(wrong)
    for wrong in mutations:
        with pytest.raises(APIError) as exc:
            snapshot.validate_hit(wrong)
        assert exc.value.code == "answer_cache_source_changed"
    assert len(case.calls) == 2 and len(case.query.calls) == 1


def test_missing_native_point_cannot_be_hidden_by_cache(cache_case):
    case = cache_case
    snapshot = CacheSnapshot.prepare(case.service, case.request)
    answer = case.service.answer(case.request)
    with case.vectors.database.sessions() as session:
        row = session.get(VectorIndexRow, UUID(case.source["index_id"]))
        point = session.scalar(select(VectorPointRow).where(VectorPointRow.index_id == row.id))
        case.vectors.store._request(
            "POST",
            f"collections/{row.collection}/points/delete?wait=true",
            {"points": [str(point.id)]},
        )
    # Preparation is metadata only; replay must perform the missing native check.
    assert CacheSnapshot.prepare(case.service, case.request).fingerprint == snapshot.fingerprint
    with pytest.raises(APIError) as exc:
        snapshot.validate_hit(answer)
    assert exc.value.code == "vector_index_incomplete"
    assert len(case.calls) == 2 and len(case.query.calls) == 1


def test_snapshot_rejects_search_that_resolved_a_different_selection(cache_case):
    case = cache_case
    snapshot = CacheSnapshot.prepare(case.service, case.request)
    result = SimpleNamespace(
        question=case.request.question,
        sources=case.request.sources,
        policy={"source_selection": {"mode": "current", "series": []}},
    )
    with pytest.raises(APIError) as exc:
        snapshot.assert_result(result)
    assert exc.value.code == "answer_cache_source_changed"


def test_current_switch_aborts_pinned_snapshot_but_explicit_history_survives(
    environment, pipeline_settings, vectors, monkeypatch
):
    first, profile, vector = published(environment, pipeline_settings, vectors)
    query = QueryDouble(EmbeddingProfile.model_validate(profile), tuple(vector))
    retrieval = RetrievalService(vectors, query, pipeline_settings)
    generation = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    service = AnswerService(retrieval, SimpleNamespace(profile=generation), pipeline_settings)
    current = CacheSnapshot.prepare(
        service, AnswerRequest(question="住宿上限？", series_ids=[first.series_id])
    )
    explicit = CacheSnapshot.prepare(
        service, AnswerRequest(question="住宿上限？", sources=current.request.sources)
    )
    assert current.fingerprint != explicit.fingerprint

    def no_rebuild(*args, **kwargs):
        raise AssertionError("frequent guard rebuilt the complete cache snapshot")

    with monkeypatch.context() as patch:
        patch.setattr(CacheSnapshot, "prepare", no_rebuild)
        current.guard()
        explicit.guard()
    published(environment, pipeline_settings, vectors, series_id=first.series_id, base=1)
    with monkeypatch.context() as patch:
        patch.setattr(CacheSnapshot, "prepare", no_rebuild)
        with pytest.raises(APIError) as exc:
            current.guard()
        assert exc.value.code == "document_current_changed"
        explicit.guard()
    with pytest.raises(APIError) as exc:
        current.recheck()
    assert exc.value.code == "document_current_changed"
    explicit.recheck()
    LifecycleService(vectors.database).delete(first.series_id, 0)
    with monkeypatch.context() as patch:
        patch.setattr(CacheSnapshot, "prepare", no_rebuild)
        with pytest.raises(APIError) as exc:
            explicit.guard()
        assert exc.value.status_code == 404
    with pytest.raises(APIError) as exc:
        explicit.recheck()
    assert exc.value.status_code == 404
    assert query.calls == []


def test_frequent_guard_rechecks_live_grants_without_snapshot_rebuild(cache_case, monkeypatch):
    from dataclasses import replace

    case = cache_case
    database = case.vectors.database
    principal_id = uuid4()
    local = legacy_context()
    with database.sessions.begin() as session:
        document = session.get(DocumentRow, UUID(case.source["document_id"]))
        kb_id = document.knowledge_base_id
        session.add(PrincipalRow(id=principal_id, display_name="cache guard reader", active=True))
        session.flush()
        session.add(
            OrganizationMembershipRow(
                organization_id=local.organization_id,
                principal_id=principal_id,
                role="member",
                active=True,
            )
        )
        session.flush()
        session.add(
            KnowledgeBaseMembershipRow(
                organization_id=local.organization_id,
                knowledge_base_id=kb_id,
                principal_id=principal_id,
                role="reader",
                active=True,
            )
        )
    with access_scope(replace(local, principal_id=principal_id)):
        snapshot = CacheSnapshot.prepare(case.service, case.request)

        def no_rebuild(*args, **kwargs):
            raise AssertionError("frequent guard rebuilt the complete cache snapshot")

        monkeypatch.setattr(CacheSnapshot, "prepare", no_rebuild)
        snapshot.guard()
        with database.sessions.begin() as session:
            session.get(KnowledgeBaseMembershipRow, (kb_id, principal_id)).active = False
        with pytest.raises(APIError) as exc:
            snapshot.guard()
        assert exc.value.status_code == 404
    assert case.calls == case.query.calls == []


def test_keyword_namespace_and_native_integrity_participate_in_replay(cache_case, keywords):
    case = cache_case
    ref = case.request.sources[0]
    keywords.build(ref)
    case.service.retrieval.keyword_service = keywords
    request = case.request.model_copy(
        update={"retrieval_mode": "keyword", "question": "甲方材料说明"}
    )
    snapshot = CacheSnapshot.prepare(case.service, request)
    record = snapshot.key_material["sources"][0]["keywords"][0]
    assert record["index_name"] == keywords.store.index_name
    assert record["state"] == "ready" and len(record["manifest_sha256"]) == 64
    answer = case.service.answer(request)
    assert answer.status == "answered"
    snapshot.validate_hit(answer)
    doc = keywords._manifest(ref)[2][0]
    keywords.store.request(
        "DELETE", keywords.store.index_name + "/_doc/" + doc["point_id"] + "?refresh=wait_for"
    )
    assert CacheSnapshot.prepare(case.service, request).fingerprint == snapshot.fingerprint
    with pytest.raises(APIError) as exc:
        snapshot.validate_hit(answer)
    assert exc.value.status_code == 409
    assert case.query.calls == [] and len(case.calls) == 2
