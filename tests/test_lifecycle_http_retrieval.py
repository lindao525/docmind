"""HTTP/current-selection contracts and paid/output boundaries; no paid model calls."""

from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import select
from test_access_isolation import scoped as scoped
from test_access_isolation import scoped_client
from test_document_storage import environment as environment
from test_document_versions import legacy
from test_generation import CitationDouble, GeneratorDouble, RetrievalDouble, bundle
from test_ingestion_pipeline import make_pipeline
from test_ingestion_pipeline import pipeline_settings as pipeline_settings
from test_query_receipt_guard import Rewriter
from test_retrieval_integration import QueryDouble
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.config import Settings
from app.database import IngestionJobRow, VectorIndexRow, VectorPointRow
from app.documents.lifecycle import LifecycleService
from app.documents.models import RawUpload
from app.errors import APIError
from app.generation.models import AnswerRequest
from app.generation.service import AnswerService
from app.ingestion.retry_service import RetryService
from app.ingestion.submission import SubmissionService
from app.main import create_app
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService


@pytest.mark.parametrize(
    "scope",
    [
        {},
        {"sources": []},
        {"series_ids": []},
        {"series_ids": [str(uuid4())] * 2},
        {"series_ids": [str(uuid4()) for _ in range(11)]},
        {
            "series_ids": [str(uuid4())],
            "sources": [
                {
                    "document_id": str(uuid4()),
                    "chunk_set_id": str(uuid4()),
                    "index_id": str(uuid4()),
                }
            ],
        },
    ],
)
def test_scope_contract_requires_exactly_one_nonempty_unique_bounded_scope(scope):
    with pytest.raises(ValidationError):
        RetrievalRequest(question="which policy?", **scope)


def test_lifecycle_unconfigured_and_strict_http_generation():
    settings = Settings(_env_file=None, storage_enabled=False)
    with TestClient(
        create_app(settings, access_provider=lambda request: legacy_context())
    ) as client:
        path = f"/api/v1/document-series/{uuid4()}"
        assert client.get(path + "/lifecycle").status_code == 503
        for value in [True, "0", -1, 0.5]:
            response = client.request(
                "DELETE",
                path + "/lifecycle",
                json={
                    "expected_generation": value,
                },
            )
            assert response.status_code == 422
        assert (
            client.post(
                path + "/maintenance",
                json={
                    "kind": "restore",
                    "expected_generation": 0,
                },
            ).status_code
            == 503
        )


def test_http_delete_durable_intent_audit_and_admin_scope(scoped):
    # A fresh source avoids changing the shared isolation fixture's public source.
    with scoped_client(scoped, scoped.admin) as client:
        created = client.post(
            "/api/v1/documents",
            files={
                "file": ("lifecycle-http.txt", b"retained original evidence"),
            },
        )
        assert created.status_code == 201, created.text
        document = created.json()["id"]
    path = f"/api/v1/document-series/{document}"
    with scoped_client(scoped, scoped.reader) as reader:
        assert reader.get(path + "/lifecycle").json()["generation"] == 0
        assert (
            reader.request(
                "DELETE",
                path + "/lifecycle",
                json={
                    "expected_generation": 0,
                },
            ).status_code
            == 403
        )
        assert reader.get(path + "/audit").status_code == 403
        assert (
            reader.post(
                path + "/maintenance",
                json={
                    "kind": "check",
                    "expected_generation": 0,
                },
            ).status_code
            == 403
        )
    with scoped_client(scoped, scoped.editor) as editor:
        deleted = editor.request("DELETE", path + "/lifecycle", json={"expected_generation": 0})
        assert deleted.status_code == 200, deleted.text
        body = deleted.json()
        assert body["deleted"] and body["generation"] == 1 and body["maintenance_id"]
        assert editor.get(path + "/lifecycle").status_code == 404
        assert editor.get(f"/api/v1/documents/{document}/original").status_code == 404
        assert editor.get(f"/api/v1/documents/{document}/content").status_code == 404
        assert (
            editor.request(
                "DELETE",
                path + "/lifecycle",
                json={
                    "expected_generation": 0,
                },
            ).status_code
            == 409
        )
        repeated = editor.request("DELETE", path + "/lifecycle", json={"expected_generation": 1})
        assert repeated.json()["maintenance_id"] == body["maintenance_id"]
    with scoped_client(scoped, scoped.admin) as admin:
        state = admin.get(path + "/audit/lifecycle")
        assert state.status_code == 200 and state.json()["deleted"]
        job = admin.get(path + "/maintenance/" + body["maintenance_id"])
        assert job.status_code == 200 and job.json()["status"] == "queued"
        assert (
            admin.get(
                f"/api/v1/document-series/{uuid4()}/maintenance/" + body["maintenance_id"]
            ).status_code
            == 404
        )
        events = admin.get(path + "/audit").json()["items"]
        assert {event["event_type"] for event in events} == {"deleted", "maintenance_requested"}
        restored = admin.post(
            path + "/maintenance",
            json={
                "kind": "restore",
                "expected_generation": 1,
            },
        )
        assert restored.status_code == 202 and restored.json()["status"] == "queued"
        assert admin.get(f"/api/v1/documents/{document}/content").status_code == 404
    with scoped_client(scoped, scoped.admin_b) as foreign:
        assert foreign.get(path + "/audit/lifecycle").status_code == 404
        assert foreign.get(path + "/maintenance/" + body["maintenance_id"]).status_code == 404


def test_current_scope_is_wholly_authorized_before_legacy_resolution_or_paid_calls(scoped):
    model = SimpleNamespace(profile=object(), calls=[])
    retrieval = RetrievalService(
        SimpleNamespace(database=scoped.service.database), model, scoped.settings
    )
    with scoped_client(scoped, scoped.reader, retrieval_service=retrieval) as client:
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "policy?",
                "series_ids": [str(scoped.documents["public"]), str(scoped.documents["private"])],
            },
        )
    # Public is legacy_ready (which alone returns 409), but the forbidden scope
    # fails first with the indistinguishable 404 and no model/native access.
    assert response.status_code == 404, response.text
    assert model.calls == []


def test_deleted_job_metadata_is_hidden_normally_and_complete_in_admin_series_audit(scoped):
    settings = scoped.settings.model_copy(
        update={
            "model_api_host": "https://dashscope.aliyuncs.com",
            "embedding_model": "text-embedding-v4",
            "embedding_dimensions": 1024,
            "storage_enabled": True,
            "vector_enabled": True,
            "keyword_enabled": True,
        }
    )
    submission = SubmissionService(scoped.service.database, scoped.service.objects, settings)
    repository = submission.repository
    content = b"retained metadata audit fixture"

    def submit(**options):
        return submission.submit(
            RawUpload("audit-source.txt", content, "text/plain", sha256(content).hexdigest()),
            **options,
        )

    with access_scope(scoped.admin):
        first = submit()
        claim = repository.claim(first.id)
        assert claim is not None
        repository.fail(first.id, claim.claim_token, "storage_unavailable")
        retried = RetryService(scoped.service.database, scoped.service.objects, settings).retry(
            first.id, 1, sha256(uuid4().bytes).hexdigest()
        )
        assert retried.job.attempt_no == 2
        second = submit(series_id=first.series_id, expected_base_revision=1)
        other = submit()
        LifecycleService(scoped.service.database).delete(first.series_id, 0)
    base = f"/api/v1/document-series/{first.series_id}/audit/ingestion-jobs"
    ids = {str(first.id), str(second.id)}
    for actor in [scoped.reader, scoped.editor, scoped.admin]:
        with scoped_client(scoped, actor, ingestion_service=submission) as client:
            for job in [first, second]:
                ordinary = f"/api/v1/ingestion-jobs/{job.id}"
                for suffix in ["", "/events"]:
                    hidden = client.get(ordinary + suffix, params={"include_deleted": "true"})
                    assert hidden.status_code == 404, hidden.text
            page = client.get("/api/v1/ingestion-jobs").json()
            assert ids.isdisjoint({item["id"] for item in page["items"]})
            assert str(other.id) in {item["id"] for item in page["items"]}
            assert (
                client.get(f"/api/v1/documents/{first.target_document_id}/original").status_code
                == 404
            )
            if actor != scoped.admin:
                for suffix in ["", f"/{first.id}", f"/{first.id}/events", f"/{first.id}/attempts"]:
                    assert client.get(base + suffix).status_code == 403
    # Audit remains available even when ingestion admission/workers are disabled.
    with scoped_client(scoped, scoped.admin) as admin:
        page = admin.get(base, params={"limit": 1})
        assert page.status_code == 200, page.text
        first_page = page.json()
        assert len(first_page["items"]) == 1 and first_page["next_cursor"]
        next_page = admin.get(base, params={"limit": 1, "before": first_page["next_cursor"]}).json()
        assert {first_page["items"][0]["id"], next_page["items"][0]["id"]} == ids
        assert next_page["next_cursor"] is None
        assert {item["id"] for item in admin.get(base).json()["items"]} == ids
        job = admin.get(base + f"/{first.id}")
        assert job.status_code == 200 and job.json()["attempt_no"] == 2
        assert job.json()["source_sha256"] == sha256(content).hexdigest()
        events = admin.get(base + f"/{first.id}/events")
        assert events.status_code == 200
        assert {event["attempt_no"] for event in events.json()} == {1, 2}
        attempts = admin.get(base + f"/{first.id}/attempts")
        assert attempts.status_code == 200, attempts.text
        body = attempts.json()
        assert [attempt["attempt_no"] for attempt in body] == [1, 2]
        assert body[0]["failure_code"] == "storage_unavailable"
        assert body[0]["finished_at"] and body[0]["artifact_snapshot"]
        assert all(attempt["job_id"] == str(first.id) for attempt in body)
        assert "claim_token" not in attempts.text and "object_key" not in attempts.text
        for suffix in ["", "/events", "/attempts"]:
            assert admin.get(base + f"/{other.id}" + suffix).status_code == 404
        selected = {"X-DocMind-Knowledge-Base-ID": str(scoped.kb_private)}
        assert admin.get(base, headers=selected).status_code == 404
        schema = admin.get("/openapi.json").json()
        audit_path = "/api/v1/document-series/{series_id}/audit/ingestion-jobs"
        assert schema["paths"][audit_path]["get"]["responses"]["200"]
        assert schema["paths"][audit_path + "/{job_id}/attempts"]["get"]["responses"]["200"]
    with scoped_client(scoped, scoped.admin_b) as foreign:
        for suffix in ["", f"/{first.id}", f"/{first.id}/events", f"/{first.id}/attempts"]:
            assert foreign.get(base + suffix).status_code == 404


def published(environment, settings, vectors, *, series_id=None, base=None):
    content = ("其他城市住宿报销上限为 350 元。" * 2).encode()
    job = SubmissionService(
        environment.service.database, environment.service.objects, settings
    ).submit(
        RawUpload("current.txt", content, "text/plain", sha256(content).hexdigest()),
        series_id=series_id,
        expected_base_revision=base,
    )
    pipeline, providers = make_pipeline(environment, settings, vectors)
    result = pipeline.run(job.id)
    assert result.status == "succeeded", result
    assert providers and providers[0].calls
    with vectors.database.sessions() as session:
        row = session.get(IngestionJobRow, job.id)
        index = session.get(VectorIndexRow, row.vector_index_id)
        point = session.scalar(select(VectorPointRow).where(VectorPointRow.index_id == index.id))
        return result, index.profile, point.vector


@contextmanager
def search_client(environment, vectors, settings, profile, vector):
    from app.embeddings.contracts import EmbeddingProfile

    embedder = QueryDouble(EmbeddingProfile.model_validate(profile), tuple(vector))
    retrieval = RetrievalService(vectors, embedder, settings)
    with TestClient(
        create_app(
            settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
        )
    ) as client:
        yield client, retrieval, embedder


def test_current_resolution_and_legacy_never_guesses_indexes(
    environment, pipeline_settings, vectors
):
    ready, profile, vector = published(environment, pipeline_settings, vectors)
    old = legacy(environment)
    with search_client(environment, vectors, pipeline_settings, profile, vector) as (
        client,
        _,
        model,
    ):
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "住宿上限？",
                "series_ids": [str(ready.series_id)],
            },
        )
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["sources"][0]["document_id"] == str(ready.result_document_id)
        selection = body["policy"]["source_selection"]
        assert selection["mode"] == "current"
        assert selection["series"][0]["revision_no"] == 1
        assert selection["series"][0]["generation"] == 0
        calls = len(model.calls)
        refused = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "住宿上限？",
                "series_ids": [str(old.id)],
            },
        )
        assert refused.status_code == 409 and len(model.calls) == calls
        mixed = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "住宿上限？",
                "series_ids": [str(ready.series_id), str(uuid4())],
            },
        )
        assert mixed.status_code == 404 and len(model.calls) == calls


@pytest.mark.parametrize("change", ["delete", "publish"])
def test_inflight_current_change_never_returns_stale_evidence(
    environment,
    pipeline_settings,
    vectors,
    change,
):
    ready, profile, vector = published(environment, pipeline_settings, vectors)
    with search_client(environment, vectors, pipeline_settings, profile, vector) as (
        client,
        _,
        model,
    ):
        original = model.embed

        def changed(question, request_id):
            result = original(question, request_id)
            if change == "delete":
                LifecycleService(vectors.database).delete(ready.series_id, 0)
            else:
                published(
                    environment, pipeline_settings, vectors, series_id=ready.series_id, base=1
                )
            return result

        model.embed = changed
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "住宿上限？",
                "series_ids": [str(ready.series_id)],
            },
        )
        assert response.status_code == (404 if change == "delete" else 409), response.text
        assert "evidence" not in response.json() and len(model.calls) == 1


def test_explicit_old_revision_stays_selectable_until_whole_series_deleted(
    environment,
    pipeline_settings,
    vectors,
):
    first, profile, vector = published(environment, pipeline_settings, vectors)
    published(environment, pipeline_settings, vectors, series_id=first.series_id, base=1)
    source = {
        "document_id": str(first.result_document_id),
        "chunk_set_id": str(first.chunk_set_id),
        "index_id": str(first.vector_index_id),
    }
    with search_client(environment, vectors, pipeline_settings, profile, vector) as (
        client,
        _,
        model,
    ):
        body = {"question": "住宿上限？", "sources": [source]}
        assert client.post("/api/v1/retrieval/search", json=body).status_code == 200
        LifecycleService(vectors.database).delete(first.series_id, 0)
        before = len(model.calls)
        assert client.post("/api/v1/retrieval/search", json=body).status_code == 404
        assert len(model.calls) == before


@pytest.mark.parametrize("boundary", ["rewrite", "embedding", "rerank"])
def test_deletion_boundary_prevents_the_next_paid_retrieval_stage(
    environment,
    pipeline_settings,
    vectors,
    boundary,
):
    ready, profile, vector = published(environment, pipeline_settings, vectors)
    with search_client(environment, vectors, pipeline_settings, profile, vector) as (
        client,
        retrieval,
        model,
    ):
        rewrite = Rewriter({})
        retrieval.query_rewriter = rewrite
        retrieval.rewrite_profile = rewrite.profile
        rerank_calls = []
        retrieval.reranker = SimpleNamespace(rerank=lambda *args: rerank_calls.append(args))
        method_name = "_collect" if boundary == "rerank" else "_preflight"
        original = getattr(retrieval, method_name)

        def delete_before_next_stage(*args):
            result = original(*args)
            LifecycleService(vectors.database).delete(ready.series_id, 0)
            return result

        setattr(retrieval, method_name, delete_before_next_stage)
        response = client.post(
            "/api/v1/retrieval/search",
            json={
                "question": "住宿上限？",
                "series_ids": [str(ready.series_id)],
                "rewrite_query": boundary == "rewrite",
                "rerank": boundary == "rerank",
            },
        )
        assert response.status_code == 404, response.text
        assert rewrite.calls == 0 and rerank_calls == []
        assert len(model.calls) == (1 if boundary == "rerank" else 0)


@pytest.mark.parametrize("boundary", [1, 2, 3])
def test_answer_rechecks_before_generation_verification_and_delivery(boundary):
    retrieval, generator = RetrievalDouble(bundle()), GeneratorDouble()
    guards = []

    def guard(result):
        guards.append(result.request_id)
        if len(guards) == boundary:
            raise APIError(409, "document_current_changed", "fixture head changed")

    retrieval.guard = guard
    settings = Settings(_env_file=None, generation_max_parallel=1)
    answers = AnswerService(retrieval, generator, settings, CitationDouble())
    request = AnswerRequest(question="住宿上限？", sources=retrieval.result.sources)
    with pytest.raises(APIError) as error:
        answers.answer(request)
    assert error.value.code == "document_current_changed"
    assert len(generator.calls) == (0 if boundary == 1 else 1)
    assert len(generator.verify_calls) == (1 if boundary == 3 else 0)
    assert answers.slots.acquire(blocking=False)
    answers.slots.release()
