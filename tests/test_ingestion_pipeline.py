"""Real PG/S3 ingestion with native Qdrant and an explicitly nonsemantic paid-call double."""

from copy import copy
from dataclasses import replace
from hashlib import sha256
from threading import Event
from uuid import uuid4

import pytest
from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from test_document_storage import environment as environment
from test_vector_storage import vectors as vectors

from app.database import (
    ContentRow,
    DocumentRow,
    IngestionEmbeddingRow,
    ModelCallRow,
    PrincipalRow,
)
from app.documents.models import ParsedUpload, RawUpload
from app.embeddings.contracts import EmbeddingError, IndexedVector, ProviderBatch
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.ingestion.pipeline import IngestionPipeline, _guard_store
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionService
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.vectors.qdrant import QdrantStore


@pytest.mark.parametrize("store_type", [QdrantStore, OpenSearchStore])
def test_native_store_internal_request_loops_are_fenced(store_type):
    store = store_type.__new__(store_type)
    calls, guards = [], []

    def request(*args, **kwargs):
        calls.append(args)
        return None  # First lookup says a new collection/index needs creation.

    def guard():
        guards.append(True)
        if len(guards) == 2:
            raise APIError(409, "ingestion_claim_lost", "fixture lease lost")

    if store_type is QdrantStore:
        store._request = request
        guarded = _guard_store(store, guard)

        def operation():
            return guarded.ensure_collection("fixture", 1024)
    else:
        store.request = request
        store.index_name = "fixture"
        guarded = _guard_store(store, guard)

        def operation():
            return guarded.ensure_index(create=True)

    with pytest.raises(APIError) as lost:
        operation()
    assert lost.value.code == "ingestion_claim_lost"
    assert len(calls) == 1 and len(guards) == 2


class ModelDouble:
    """No network or semantic model; records real budget reservations in isolated PG."""

    def __init__(self, budget, settings):
        self.budget = budget
        self.profile = make_profile(settings.model_api_host, settings.embedding_dimensions)
        self.calls = []
        self.before_response = None
        self.fail = False

    def embed(self, texts, purpose):
        self.calls.append((texts, purpose))
        identifier = self.budget.reserve(self.profile, len(texts) * 8192, "embedding")
        if self.fail:
            self.budget.finish(identifier, None, settle=False)
            raise EmbeddingError("provider_transport", "secret fixture source must never persist")
        if self.before_response:
            self.before_response()
        tokens = sum(len(text) for text in texts)
        self.budget.finish(identifier, tokens, settle=True)
        return ProviderBatch(
            tuple(
                IndexedVector(index, (float(len(text)), 1.0) + (0.0,) * 1022)
                for index, text in reversed(list(enumerate(texts)))
            ),
            tokens,
        )


class KeywordStoreDouble:
    def __init__(self):
        self.index_name = "docmind_pipeline_test_" + uuid4().hex
        self.documents = {}

    def ensure_index(self, create=True):
        pass

    def upsert(self, documents):
        self.documents.update({item["point_id"]: item for item in documents})

    def verify_documents(self, index_id, documents):
        assert all(self.documents[item["point_id"]] == item for item in documents)


@pytest.fixture
def pipeline_settings(environment):
    return environment.settings.model_copy(
        update={
            "model_api_host": "https://dashscope.aliyuncs.com",
            "embedding_model": "text-embedding-v4",
            "embedding_dimensions": 1024,
            "storage_enabled": True,
            "vector_enabled": True,
            "keyword_enabled": True,
            "chunk_max_chars": 32,
            "chunk_overlap_chars": 0,
        }
    )


def queued(environment, settings, content=b"pipeline document", *, filename="fixture.txt"):
    service = SubmissionService(environment.service.database, environment.service.objects, settings)
    return service.submit(RawUpload(filename, content, "text/plain", sha256(content).hexdigest()))


def make_pipeline(environment, settings, vectors=None):
    created = []

    def factory(budget):
        provider = ModelDouble(budget, settings)
        created.append(provider)
        return provider

    keywords = None
    if vectors:
        vectors = copy(vectors)
        vectors.batch_size = 100
        keywords = KeywordIndexService(vectors, KeywordStoreDouble())
    pipeline = IngestionPipeline(
        environment.service.database,
        settings,
        documents=environment.service,
        vectors=vectors,
        keywords=keywords,
        embedding_factory=factory,
    )
    return pipeline, created


def test_complete_pipeline_pages_all_chunks_and_duplicate_delivery(
    environment,
    pipeline_settings,
    vectors,
):
    content = ("全部分页必须参与向量化。" * 700).encode()
    job = queued(environment, pipeline_settings, content)
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    result = pipeline.run(job.id)
    assert result.status == "succeeded", result
    repository = JobRepository(environment.service.database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    assert snapshot.embedding_started and snapshot.embedding_complete
    assert all(
        (
            result.result_document_id,
            result.chunk_set_id,
            result.vector_index_id,
            result.keyword_index_id,
        )
    )
    with environment.service.database.sessions() as session:
        count = session.scalar(
            select(func.count())
            .select_from(IngestionEmbeddingRow)
            .where(IngestionEmbeddingRow.job_id == job.id)
        )
        calls = session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job.id)).all()
    assert count > 200
    assert sum(len(texts) for texts, _ in providers[0].calls) == count
    assert len(calls) == len(providers[0].calls)
    assert all(call.status == "succeeded" for call in calls)
    assert pipeline.run(job.id) is None
    assert len(providers) == 1
    events = repository.events(job.id)
    for stage in (
        "parsing",
        "persisting",
        "chunking",
        "embedding",
        "vector_indexing",
        "keyword_indexing",
        "complete",
    ):
        assert stage in [event.stage for event in events]


def test_parser_failure_never_materializes_or_calls_model(environment, pipeline_settings):
    job = queued(environment, pipeline_settings, b"\xff\xfe\x00")
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    result = pipeline.run(job.id)
    assert result.status == "failed" and result.failure_code == "invalid_encoding"
    assert not providers
    with environment.service.database.sessions() as session:
        assert session.get(DocumentRow, job.target_document_id) is None


def test_original_integrity_failure_never_calls_model(environment, pipeline_settings):
    job = queued(environment, pipeline_settings)
    repository = JobRepository(environment.service.database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    environment.service.objects.put(snapshot.object_key, b"changed", sha256(b"changed").hexdigest())
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    result = pipeline.run(job.id)
    assert result.status == "failed" and result.failure_code == "original_integrity_error"
    assert not providers


def test_checkpoint_unknown_preserves_output_and_never_repeats_paid_calls(
    environment,
    pipeline_settings,
    monkeypatch,
):
    job = queued(environment, pipeline_settings)
    save = JobRepository.save_embeddings

    def acknowledgment_lost(self, identifier, token, items):
        save(self, identifier, token, items)
        raise SQLAlchemyError("secret database URL and document source")

    monkeypatch.setattr(JobRepository, "save_embeddings", acknowledgment_lost)
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    result = pipeline.run(job.id)
    assert result.status == "needs_review"
    assert result.failure_code == "ingestion_database_unavailable"
    repository = JobRepository(environment.service.database, pipeline_settings)
    assert repository.load_internal(job.id).embedding_complete
    assert repository.load_embeddings(job.id)
    assert pipeline.run(job.id) is None
    assert len(providers) == 1 and len(providers[0].calls) == 1
    assert all("secret" not in event.event_code for event in repository.events(job.id))


def test_unknown_model_response_keeps_conservative_ledger(environment, pipeline_settings):
    job = queued(environment, pipeline_settings)
    providers = []

    def factory(budget):
        provider = ModelDouble(budget, pipeline_settings)
        provider.fail = True
        providers.append(provider)
        return provider

    pipeline = IngestionPipeline(
        environment.service.database,
        pipeline_settings,
        documents=environment.service,
        embedding_factory=factory,
    )
    result = pipeline.run(job.id)
    assert result.status == "needs_review" and result.failure_code == "provider_transport"
    with environment.service.database.sessions() as session:
        call = session.scalar(select(ModelCallRow).where(ModelCallRow.job_id == job.id))
        assert call.status == "uncertain" and call.amount_micro_cny > 0
    assert pipeline.run(job.id) is None and len(providers) == 1


def test_index_failure_keeps_completed_embeddings_without_paid_retry(
    environment,
    pipeline_settings,
):
    class FailedVectors:
        def build(self, *args):
            raise APIError(503, "vector_storage_unavailable", "fixture vector service unavailable")

    job = queued(environment, pipeline_settings)
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    pipeline.vectors = FailedVectors()
    result = pipeline.run(job.id)
    assert result.status == "failed" and result.failure_code == "vector_storage_unavailable"
    repository = JobRepository(environment.service.database, pipeline_settings)
    assert repository.load_internal(job.id).embedding_complete
    assert repository.load_embeddings(job.id)
    assert pipeline.run(job.id) is None
    assert len(providers) == 1 and len(providers[0].calls) == 1


def test_heartbeat_loss_stops_effects_after_an_already_sent_batch(
    environment,
    pipeline_settings,
    monkeypatch,
):
    settings = pipeline_settings.model_copy(update={"ingestion_heartbeat_seconds": 0.01})
    job = queued(environment, settings, b"a" * 1000)
    heartbeat_called = Event()
    providers = []

    def lost(*args):
        heartbeat_called.set()
        return False

    def factory(budget):
        provider = ModelDouble(budget, settings)
        provider.before_response = lambda: heartbeat_called.wait(2)
        providers.append(provider)
        return provider

    monkeypatch.setattr(JobRepository, "heartbeat", lost)
    pipeline = IngestionPipeline(
        environment.service.database,
        settings,
        documents=environment.service,
        embedding_factory=factory,
    )
    # Delay heartbeat loss until the first batch is already sent, so this test
    # verifies the precise guarantee: a sent request cannot be recalled.
    original_embed = ModelDouble.embed

    def in_flight(self, texts, purpose):
        monkeypatch.setattr(JobRepository, "heartbeat", lost)
        return original_embed(self, texts, purpose)

    monkeypatch.setattr(JobRepository, "heartbeat", lambda *args: True)
    monkeypatch.setattr(ModelDouble, "embed", in_flight)
    result = pipeline.run(job.id)
    assert result.status == "needs_review" and result.failure_code == "ingestion_lease_lost"
    assert heartbeat_called.is_set() and len(providers[0].calls) == 1
    assert not JobRepository(environment.service.database, settings).load_embeddings(job.id)


def test_revocation_between_model_batches_prevents_next_request(environment, pipeline_settings):
    job = queued(environment, pipeline_settings, b"a" * 1000)
    database = environment.service.database
    repository = JobRepository(database, pipeline_settings)
    actor = repository.load_internal(job.id).principal_id
    providers = []

    def factory(budget):
        provider = ModelDouble(budget, pipeline_settings)

        def revoke():
            with database.sessions.begin() as session:
                session.execute(
                    update(PrincipalRow).where(PrincipalRow.id == actor).values(active=False)
                )

        provider.before_response = revoke
        providers.append(provider)
        return provider

    pipeline = IngestionPipeline(
        database,
        pipeline_settings,
        documents=environment.service,
        embedding_factory=factory,
    )
    try:
        result = pipeline.run(job.id)
        assert result.status == "needs_review"
        assert len(providers[0].calls) == 1
        assert repository.load_embeddings(job.id) == []
    finally:
        with database.sessions.begin() as session:
            session.execute(
                update(PrincipalRow).where(PrincipalRow.id == actor).values(active=True)
            )


def test_materialize_exact_replay_without_object_mutation(
    environment,
    pipeline_settings,
    monkeypatch,
):
    job = queued(environment, pipeline_settings)
    repository = JobRepository(environment.service.database, pipeline_settings)
    snapshot = repository.load_internal(job.id)
    content = b"pipeline document"
    parsed = environment.service.parsers.find(".txt").parse(content)
    upload = ParsedUpload(
        snapshot.filename, content, snapshot.declared_content_type, parsed, snapshot.source_sha256
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("materialize must never mutate the original object")

    monkeypatch.setattr(environment.service.objects, "put", forbidden)
    arguments = dict(
        document_id=snapshot.target_document_id,
        object_key=snapshot.object_key,
        knowledge_base_id=snapshot.knowledge_base_id,
    )
    first = environment.service.materialize(upload, **arguments)
    assert environment.service.materialize(upload, **arguments) == first
    with pytest.raises(APIError, match="目标文档") as conflict:
        environment.service.materialize(replace(upload, filename="different.txt"), **arguments)
    assert conflict.value.status_code == 409
    with pytest.raises(APIError) as invalid:
        environment.service.materialize(upload, **{**arguments, "object_key": "../original"})
    assert invalid.value.code == "original_scope_mismatch"
    with environment.service.database.sessions() as session:
        assert session.get(ContentRow, first.id).text == parsed.text
