"""Real isolated PG/S3 proves resource queue denial cannot authorize paid replay."""

from types import SimpleNamespace
from uuid import uuid4

import httpx2
import pytest
from sqlalchemy import select
from test_document_storage import environment as environment
from test_ingestion_pipeline import ModelDouble, make_pipeline, queued
from test_ingestion_pipeline import pipeline_settings as pipeline_settings
from test_keyword_integration import keywords as keywords
from test_vector_storage import vectors as vectors

from app.access.context import legacy_context
from app.database import IngestionJobRow, ModelCallRow, PrincipalRow
from app.embeddings.budget import ModelBudget
from app.embeddings.dashscope import DashScopeEmbedding
from app.errors import APIError
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.recovery import RecoveryService
from app.ingestion.repository import JobRepository
from app.resources import model_gate
from app.resources.model_gate import (
    ResourceAdmissionRejected,
    close_resource_controller,
    get_resource_controller,
)
from app.resources.models import ResourceCapacityExceeded


def test_pre_call_typed_resource_rejection_with_no_fees_can_be_safely_rescheduled(
    environment, pipeline_settings
):
    job = queued(environment, pipeline_settings)
    pipeline, providers = make_pipeline(environment, pipeline_settings)

    class Denied(ModelDouble):
        def embed(self, texts, purpose):
            raise ResourceAdmissionRejected(ResourceCapacityExceeded())

    pipeline.embedding_factory = lambda budget: Denied(budget, pipeline_settings)
    first = pipeline.run(job.id)
    assert first.status == "failed" and first.failure_code == "resource_admission_rejected"
    assert providers == []
    database = environment.service.database
    repository = JobRepository(database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    assert snapshot.embedding_started and not snapshot.embedding_complete
    with database.sessions() as session:
        assert session.scalar(select(ModelCallRow.id).where(ModelCallRow.job_id == job.id)) is None
    decision = RecoveryService(database, pipeline_settings, environment.service.objects).assess(
        job.id
    )
    assert decision.allowed and decision.can_automatic_retry and decision.reset_embedding_started
    assert decision.resume_from == "embedding"
    assert repository.schedule_safe_retry(job.id, 1)
    resumed = repository.load_internal(job.id)
    assert resumed.attempt_no == 2 and not resumed.embedding_started
    assert (
        resumed.resume_from == "embedding"
        and resumed.result_document_id == first.result_document_id
    )
    assert "ingestion_precall_resource_rejection_verified" in {
        event.event_code for event in repository.events(job.id)
    }


def test_second_batch_admission_denial_preserves_first_fee_and_blocks_any_paid_replay(
    environment, pipeline_settings
):
    content = ("这是足够产生第二个批次的完整原文。" * 60).encode()
    job = queued(environment, pipeline_settings, content)
    pipeline, providers = make_pipeline(environment, pipeline_settings)

    class Partial(ModelDouble):
        def embed(self, texts, purpose):
            if self.calls:
                raise ResourceAdmissionRejected(ResourceCapacityExceeded())
            return super().embed(texts, purpose)

    pipeline.embedding_factory = lambda budget: Partial(budget, pipeline_settings)
    first = pipeline.run(job.id)
    assert first.status == "needs_review" and first.failure_code == "resource_admission_rejected"
    assert providers == []
    database = environment.service.database
    with database.sessions() as session:
        calls = list(session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job.id)))
        assert len(calls) == 1 and calls[0].status == "succeeded"
        saved = (calls[0].id, calls[0].amount_micro_cny, calls[0].reported_tokens)
    decision = RecoveryService(database, pipeline_settings, environment.service.objects).assess(
        job.id
    )
    assert not decision.allowed and decision.blocked_reason == "ingestion_embedding_uncertain"
    repository = JobRepository(database, pipeline_settings)
    assert not repository.schedule_safe_retry(job.id, 1)
    with database.sessions() as session:
        row = session.get(ModelCallRow, saved[0])
        assert (row.id, row.amount_micro_cny, row.reported_tokens) == saved


@pytest.mark.parametrize("code", ["resource_capacity_exceeded", "resource_admission_rejected"])
def test_untyped_error_code_alone_does_not_prove_a_pre_call_rejection(
    environment, pipeline_settings, code
):
    job = queued(environment, pipeline_settings)
    pipeline, providers = make_pipeline(environment, pipeline_settings)

    class Unknown(ModelDouble):
        def embed(self, texts, purpose):
            raise APIError(503, code, "fixture untrusted operation outcome")

    pipeline.embedding_factory = lambda budget: Unknown(budget, pipeline_settings)
    first = pipeline.run(job.id)
    assert first.status == "needs_review" and providers == []
    decision = RecoveryService(
        environment.service.database, pipeline_settings, environment.service.objects
    ).assess(job.id)
    assert not decision.allowed and not decision.can_automatic_retry


@pytest.mark.parametrize("revocation", ["actor", "claim"])
def test_background_queue_wait_rechecks_real_actor_and_durable_job_fence_before_fees(
    environment, pipeline_settings, monkeypatch, revocation
):
    settings = pipeline_settings.model_copy(update={"resource_enabled": True})
    job = queued(environment, settings)
    database = environment.service.database
    pipeline, _ = make_pipeline(environment, settings)
    created, waits = [], []

    def native_factory(budget):
        def forbidden(request):
            pytest.fail("revoked queue waiter must not send any native model request")

        provider = DashScopeEmbedding(
            settings.model_api_host,
            "offline-fixture",
            budget,
            settings.embedding_dimensions,
            transport=httpx2.MockTransport(forbidden),
            settings=settings,
        )
        created.append(provider)
        return provider

    def queued_acquire(scope, **kwargs):
        assert kwargs["kind"] == "model"
        waits.append(kwargs["wait_seconds"])
        kwargs["check"]()
        with database.sessions.begin() as session:
            if revocation == "actor":
                session.get(PrincipalRow, scope.principal_id).active = False
            else:
                session.get(IngestionJobRow, job.id).claim_token = uuid4()
        kwargs["check"]()
        pytest.fail("the queue callback accepted revoked authority")

    pipeline.embedding_factory = native_factory
    monkeypatch.setattr(
        model_gate,
        "get_resource_controller",
        lambda _: SimpleNamespace(acquire=queued_acquire),
    )
    try:
        result = pipeline.run(job.id)
        if revocation == "actor":
            assert result.status == "needs_review"
            assert result.failure_code == "organization_access_denied"
        else:
            assert result is None  # A stale worker cannot write failure into the new claim.
    finally:
        if revocation == "actor":
            with database.sessions.begin() as session:
                session.get(PrincipalRow, database.access_context.principal_id).active = True
    assert waits == [settings.resource_ingestion_model_wait_seconds]
    assert len(created) == 1 and created[0].client.is_closed
    with database.sessions() as session:
        assert session.scalar(select(ModelCallRow.id).where(ModelCallRow.job_id == job.id)) is None


@pytest.mark.parametrize(
    "change", ["success", "actor_after_reservation", "claim_after_reservation"]
)
def test_real_resource_enabled_pipeline_reaches_native_budget_checkpoint_without_self_lock(
    environment, pipeline_settings, vectors, keywords, monkeypatch, change
):
    settings = pipeline_settings.model_copy(
        update={
            "resource_enabled": True,
            "resource_namespace": "ingest-" + uuid4().hex,
            "model_api_host": "https://fixture.cn-beijing.maas.aliyuncs.com",
        }
    )
    database, calls, providers = environment.service.database, [], []
    job = queued(environment, settings, b"native ingestion must cross the locked budget checkpoint")
    controller = get_resource_controller(settings)
    keys = controller._keys(legacy_context(), "model")

    def handler(request):
        import json

        calls.append(request)
        assert change == "success", (
            "changed authority must stop I/O after the committed reservation"
        )
        with database.sessions() as session:
            row = session.scalar(select(ModelCallRow).where(ModelCallRow.job_id == job.id))
            assert row is not None and row.status == "reserved"
        texts = json.loads(request.content)["input"]["texts"]
        return httpx2.Response(
            200,
            json={
                "request_id": "offline-ingestion-native",
                "usage": {"total_tokens": sum(len(text) for text in texts)},
                "output": {
                    "embeddings": [
                        {"text_index": i, "embedding": [float(len(text)), 1.0] + [0.0] * 1022}
                        for i, text in enumerate(texts)
                    ]
                },
            },
        )

    def native_factory(budget):
        provider = DashScopeEmbedding(
            settings.model_api_host,
            "offline-fixture",
            budget,
            transport=httpx2.MockTransport(handler),
            settings=settings,
        )
        providers.append(provider)
        return provider

    if change != "success":
        reserve = ModelBudget.reserve

        def reserve_then_revoke(self, *args, **kwargs):
            identifier = reserve(self, *args, **kwargs)
            with database.sessions.begin() as session:
                if change == "actor_after_reservation":
                    session.get(PrincipalRow, database.access_context.principal_id).active = False
                else:
                    session.get(IngestionJobRow, job.id).claim_token = uuid4()
            return identifier

        monkeypatch.setattr(ModelBudget, "reserve", reserve_then_revoke)
    pipeline = IngestionPipeline(
        database,
        settings,
        documents=environment.service,
        vectors=vectors,
        keywords=keywords,
        embedding_factory=native_factory,
    )
    try:
        result = pipeline.run(job.id)
        if change == "success":
            assert result.status == "succeeded", result
            assert len(calls) == 1
        elif change == "actor_after_reservation":
            assert result.status == "needs_review" and not calls
            assert result.failure_code == "organization_access_denied"
        else:
            assert result is None and not calls
        with database.sessions() as session:
            rows = list(session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job.id)))
            assert len(rows) == 1
            assert rows[0].status == ("succeeded" if change == "success" else "uncertain")
            if change != "success":
                assert rows[0].reported_tokens is None and rows[0].amount_micro_cny > 0
        assert providers and all(provider.client.is_closed for provider in providers)
    finally:
        if change == "actor_after_reservation":
            with database.sessions.begin() as session:
                session.get(PrincipalRow, database.access_context.principal_id).active = True
        controller._redis().delete(*keys)
        close_resource_controller(settings)
