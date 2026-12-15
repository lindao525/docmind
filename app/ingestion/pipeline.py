"""Fenced, serial ingestion in a Celery child; PostgreSQL is the job authority."""

import re
import threading
from contextvars import copy_context
from copy import copy
from dataclasses import asdict
from decimal import Decimal
from hashlib import sha256
from pathlib import PurePosixPath
from time import monotonic
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import AccessContext, access_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import Database, KeywordIndexRow, ModelCallRow, VectorIndexRow
from app.documents.chunk_models import ChunkOptions, ChunkPolicy
from app.documents.chunk_storage import ChunkStorage
from app.documents.models import ParsedUpload
from app.documents.parse_worker import ParsingLimits
from app.documents.parsers import ParsingError, default_parsers
from app.documents.storage import DocumentStorage
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddingError, EmbeddingInput, EmbeddingProfile
from app.embeddings.dashscope import DashScopeEmbedding, make_profile
from app.embeddings.service import EmbeddingService
from app.errors import APIError
from app.ingestion.recovery import RecoveryPolicy
from app.ingestion.repository import JobRepository
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexInfo, KeywordIndexService
from app.object_store import ObjectStoreError, S3ObjectStore
from app.observability import (
    bind_verified_actor,
    current_runtime,
    emit_event,
    increment,
    observe,
    operation,
    telemetry_scope,
)
from app.request_control import RequestCancelled
from app.resources.model_gate import ResourceAdmissionRejected, background_model_scope
from app.retrieval.models import IndexReference
from app.vectors.models import index_identity, manifest_digest, unit_vector
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService


class _Guarded:
    """Check the durable fence before each provider batch or external store operation."""

    def __init__(self, target, guard):
        self._target, self._guard = target, guard

    def __getattr__(self, name):
        value = getattr(self._target, name)
        if not callable(value) or name == "close":
            return value

        def guarded(*args, **kwargs):
            self._guard()
            return value(*args, **kwargs)

        return guarded


def _guard_store(target, guard):
    """Fence each actual HTTP request, including loops inside native store methods."""
    request_name = (
        "_request"
        if isinstance(target, QdrantStore)
        else "request"
        if isinstance(target, OpenSearchStore)
        else None
    )
    if request_name is None:
        return _Guarded(target, guard)
    guarded = copy(target)
    request = getattr(guarded, request_name)

    def checked_request(*args, **kwargs):
        guard()
        return request(*args, **kwargs)

    setattr(guarded, request_name, checked_request)
    return guarded


class _Heartbeat:
    def __init__(self, repository, identifier, token, context, interval):
        self.repository, self.identifier, self.token = repository, identifier, token
        self.context, self.interval = context, interval
        self.stop = threading.Event()
        self.lost = threading.Event()
        telemetry = copy_context()
        self.thread = threading.Thread(
            target=lambda: telemetry.run(self._run), name="ingestion-heartbeat", daemon=True
        )

    def _lease_lost(self):
        self.lost.set()
        emit_event("runtime_notice", operation="ingestion.execute", outcome="cancelled")

    def _run(self):
        with access_scope(self.context):
            while not self.stop.wait(self.interval):
                try:
                    if not self.repository.heartbeat(self.identifier, self.token):
                        self._lease_lost()
                        return
                except Exception:
                    # A connectivity loss is not evidence that this worker still owns the job.
                    self._lease_lost()
                    return

    def close(self):
        self.stop.set()
        self.thread.join()


class IngestionPipeline:
    def __init__(
        self,
        database: Database,
        settings: Settings,
        *,
        documents=None,
        vectors=None,
        keywords=None,
        embedding_factory=None,
    ):
        self.database, self.settings = database, settings
        self.documents, self.vectors, self.keywords = documents, vectors, keywords
        # Inject a callable (ModelBudget) -> EmbeddingProvider; no HTTP client is
        # constructed at module import, pipeline construction or Celery prefork.
        self.embedding_factory = embedding_factory
        self._telemetry_context = (None, ())

    def _contract(self, snapshot):
        plan, settings = snapshot.plan, self.settings
        # Per-upload options were validated at admission; execute that immutable
        # policy rather than replacing it with this worker's current defaults.
        policy = ChunkPolicy.model_validate(plan["chunk_policy"])
        profile = make_profile(settings.model_api_host, settings.embedding_dimensions)
        if (
            plan.get("schema") != "ingestion-v1"
            or plan.get("parse_limits") != asdict(ParsingLimits.from_settings(settings))
            or plan.get("embedding_profile") != profile.model_dump()
            or settings.embedding_model != "text-embedding-v4"
            or settings.embedding_dimensions != 1024
            or plan.get("keyword_schema_sha256") != SCHEMA_SHA
            or plan.get("keyword_enabled") is not True
            or not (
                settings.storage_enabled and settings.vector_enabled and settings.keyword_enabled
            )
        ):
            raise APIError(409, "ingestion_plan_changed", "任务冻结契约与当前运行配置不一致。")
        limit = Decimal(plan["job_budget_cny"])
        if not limit.is_finite() or limit <= 0:
            raise APIError(409, "ingestion_plan_invalid", "任务冻结预算无效。")
        return policy, EmbeddingProfile.model_validate(plan["embedding_profile"]), limit

    @staticmethod
    def _all_chunks(chunks, document_id, chunk_set_id):
        items, after, count = [], 0, None
        while True:
            page = chunks.chunks(document_id, chunk_set_id, after, 200)
            if count is None:
                count = page.chunk_count
            if count != page.chunk_count or not page.items:
                raise APIError(409, "chunk_set_incomplete", "分块分页数量不一致或提前结束。")
            for item in page.items:
                if item.ordinal != len(items) + 1 or (
                    item.sha256 != sha256(item.text.encode("utf-8")).hexdigest()
                    or item.char_count != len(item.text)
                ):
                    raise APIError(409, "chunk_set_incomplete", "分块序号、长度或摘要不一致。")
                items.append(item)
            if len(items) > count:
                raise APIError(409, "chunk_set_incomplete", "分块数量超出声明值。")
            if page.next_after_ordinal is None:
                break
            if page.next_after_ordinal != items[-1].ordinal or page.next_after_ordinal <= after:
                raise APIError(409, "chunk_set_incomplete", "分块分页游标不连续。")
            after = page.next_after_ordinal
        if len(items) != count:
            raise APIError(409, "chunk_set_incomplete", "分块总数不完整。")
        return items

    def run(self, job_id: UUID, attempt_no: int = 1):
        repository = JobRepository(self.database, self.settings)
        parent, links = None, ()
        runtime = current_runtime()
        if runtime is not None and runtime.enabled:
            # Only private PostgreSQL carriers are trusted. The Redis protocol
            # remains [job UUID, generation], including for stale deliveries.
            from app.observability.propagation import load_ingestion_context

            try:
                durable = load_ingestion_context(self.database, job_id, attempt_no)
                parent, links = durable.parent, durable.links
            except Exception:
                emit_event("runtime_notice", error_category="database", outcome="unavailable")
        self._telemetry_context = (parent, links)
        with telemetry_scope(runtime, job_id, parent, links, root=True):
            try:
                claimed = repository.claim(job_id, attempt_no)
            except (APIError, SQLAlchemyError):
                return None
            with operation("ingestion.execute", job_id=job_id, attempt_no=attempt_no) as span:
                if claimed is None:
                    span.set_outcome("ignored")
                    return None
                snapshot = claimed.snapshot
                context = AccessContext(
                    snapshot.principal_id,
                    snapshot.organization_id,
                    knowledge_base_id=snapshot.knowledge_base_id,
                    default_knowledge_base_id=snapshot.knowledge_base_id,
                )
                # claim() rechecks the persistent actor's current write grants.
                with bind_verified_actor(context):
                    result = self._run_claimed(job_id, repository, claimed, context)
                    outcome = getattr(result, "status", "failed")
                    if outcome not in {"succeeded", "failed", "needs_review", "cancelled"}:
                        outcome = "rejected"
                    span.set_outcome(outcome)
                    increment("ingestion_runs", outcome=outcome)
                    emit_event("ingestion_completed", outcome=outcome, job_id=job_id)
                    return result

    def _run_claimed(self, job_id, repository, claimed, context):
        snapshot, token = claimed.snapshot, claimed.claim_token
        heartbeat = _Heartbeat(
            repository, job_id, token, context, self.settings.ingestion_heartbeat_seconds
        )
        owned = []
        stage = snapshot.resume_from
        stages = (
            "parsing",
            "persisting",
            "chunking",
            "embedding",
            "vector_indexing",
            "keyword_indexing",
        )
        model_started = snapshot.embedding_started
        checkpoint_complete = snapshot.embedding_complete
        stage_scope = stage_span = None
        stage_started = stage_name = None

        def observe_stage(next_stage, outcome="succeeded"):
            nonlocal stage_scope, stage_span, stage_started, stage_name
            if stage_scope is not None:
                stage_span.set_outcome(outcome)
                stage_scope.__exit__(None, None, None)
                observe(
                    "stage_duration", monotonic() - stage_started, stage=stage_name, outcome=outcome
                )
                stage_scope = stage_span = None
            if next_stage is not None:
                stage_started, stage_name = monotonic(), next_stage
                stage_scope = operation("ingestion.stage", stage=next_stage)
                stage_span = stage_scope.__enter__()

        def enter(next_stage):
            nonlocal stage
            observe_stage(next_stage)
            # Read back earlier artifacts without rewriting completed stage history.
            if stages.index(next_stage) > stages.index(stage):
                stage = next_stage

        def guard(**outputs):
            if heartbeat.lost.is_set():
                raise APIError(409, "ingestion_lease_lost", "任务执行租约已失效。")
            return repository.advance(job_id, token, stage, **outputs)

        with access_scope(context):
            heartbeat.thread.start()
            try:
                observe_stage("parsing")
                policy, profile, limit = self._contract(snapshot)
                guard()
                expected_key = (
                    f"organizations/{snapshot.organization_id}/knowledge-bases/"
                    f"{snapshot.knowledge_base_id}/documents/{snapshot.target_document_id}/original"
                )
                if snapshot.object_key != expected_key or (
                    not 0 < snapshot.source_size_bytes <= self.settings.max_upload_bytes
                ):
                    raise APIError(
                        409, "ingestion_source_invalid", "原文件位置或大小不符合任务契约。"
                    )
                parsers = default_parsers(self.settings)
                documents = self.documents
                if documents is None:
                    objects = S3ObjectStore(self.settings)
                    owned.append(objects)
                    documents = DocumentStorage(self.database, objects, parsers)
                guard()
                with self.database.sessions() as session:
                    AccessPolicy(self.database).require_knowledge_base(
                        session, snapshot.knowledge_base_id, action="write"
                    )
                content = documents.objects.read(snapshot.object_key, snapshot.source_size_bytes)
                if len(content) != snapshot.source_size_bytes or (
                    sha256(content).hexdigest() != snapshot.source_sha256
                ):
                    raise APIError(
                        409, "original_integrity_error", "原文件与任务摘要或大小不一致。"
                    )
                guard()
                document = documents.validate_materialized(
                    snapshot.target_document_id,
                    organization_id=snapshot.organization_id,
                    object_key=snapshot.object_key,
                    knowledge_base_id=snapshot.knowledge_base_id,
                    filename=snapshot.filename,
                    size_bytes=snapshot.source_size_bytes,
                    sha256=snapshot.source_sha256,
                    declared_content_type=snapshot.declared_content_type,
                )
                if document is None:
                    if any(
                        (
                            snapshot.result_document_id,
                            snapshot.chunk_set_id,
                            snapshot.vector_index_id,
                            snapshot.keyword_index_id,
                            snapshot.embedding_started,
                            snapshot.embedding_complete,
                        )
                    ):
                        raise APIError(409, "ingestion_artifact_mismatch", "任务解析结果缺失。")
                    parser = parsers.find(PurePosixPath(snapshot.filename).suffix)
                    if parser is None:
                        raise APIError(415, "unsupported_format", "任务文件扩展名没有对应解析器。")
                    guard()
                    parsed = parser.parse(content)
                    if (
                        len(parsed.text) > self.settings.parse_max_chars
                        or len(parsed.sections) > self.settings.parse_max_sections
                    ):
                        raise ParsingError("document_resource_limit", "解析结果超出任务资源上限。")
                    enter("persisting")
                    guard()
                    document = documents.materialize(
                        ParsedUpload(
                            snapshot.filename,
                            content,
                            snapshot.declared_content_type,
                            parsed,
                            snapshot.source_sha256,
                        ),
                        document_id=snapshot.target_document_id,
                        object_key=snapshot.object_key,
                        knowledge_base_id=snapshot.knowledge_base_id,
                    )
                guard(result_document_id=document.id)
                enter("chunking")
                guard()
                chunks = ChunkStorage(self.database, self.settings)
                version = chunks.build(
                    document.id,
                    ChunkOptions(
                        **{key: policy.model_dump()[key] for key in ChunkOptions.model_fields}
                    ),
                ).chunk_set
                with self.database.sessions() as session:
                    recovery = RecoveryPolicy(self.database, self.settings)
                    durable = recovery._document(session, snapshot)
                    verified_version = recovery._chunks(session, snapshot, durable, policy)
                    if verified_version is None or verified_version.id != version.id:
                        raise APIError(409, "chunk_set_incomplete", "分块发布未通过完整校验。")
                guard(chunk_set_id=version.id)
                enter("embedding")
                guard()
                items = self._all_chunks(chunks, document.id, version.id)
                inputs = [EmbeddingInput(str(item.id), item.text) for item in items]
                # Complete local preflight before recording that a model call may happen.
                if (
                    not inputs
                    or len(inputs) > self.settings.chunk_max_chunks
                    or sum(len(item.text) for item in inputs) > self.settings.chunk_max_output_chars
                    or any(not item.text.strip() for item in inputs)
                ):
                    raise EmbeddingError("input_budget", "向量化输入为空或超出任务资源预算。")
                if checkpoint_complete:
                    embeddings = repository.load_embeddings(job_id, token)
                elif model_started:
                    raise APIError(
                        409, "ingestion_embedding_uncertain", "任务调用结果需要人工核对。"
                    )
                else:
                    budget = ModelBudget(
                        self.database,
                        self.settings.model_monthly_budget_cny,
                        min(limit, self.settings.model_job_budget_cny),
                        job_id,
                    )
                    provider = (
                        self.embedding_factory(budget)
                        if self.embedding_factory
                        else DashScopeEmbedding(
                            self.settings.model_api_host,
                            self.settings.model_api_key.get_secret_value(),
                            budget,
                            self.settings.embedding_dimensions,
                            settings=self.settings,
                        )
                    )
                    if hasattr(provider, "close"):
                        owned.append(provider)
                    if provider.profile != profile:
                        raise EmbeddingError("profile_changed", "模型适配器与冻结配置不一致。")
                    limits = BatchLimits(
                        max_items=10,
                        max_input_tokens=8192,
                        max_job_items=self.settings.chunk_max_chunks,
                        max_job_chars=self.settings.chunk_max_output_chars,
                    )
                    guard(embedding_started=True)
                    model_started = True

                    def model_guard():
                        if heartbeat.lost.is_set():
                            raise APIError(409, "ingestion_lease_lost", "任务执行租约已失效。")
                        repository.check_execution(
                            job_id,
                            token,
                            "embedding",
                            expected=snapshot,
                            document_id=document.id,
                            chunk_set_id=version.id,
                        )

                    with background_model_scope(self.settings, model_guard):
                        embeddings = list(
                            EmbeddingService(
                                _Guarded(provider, guard),
                                limits,
                            )
                            .run(inputs, "document")
                            .items
                        )
                    guard()
                    repository.save_embeddings(job_id, token, embeddings)
                    checkpoint_complete = True
                enter("vector_indexing")
                guard()
                vectors = self.vectors
                if vectors is None:
                    store = QdrantStore(
                        self.settings.qdrant_url,
                        self.settings.qdrant_api_key.get_secret_value(),
                    )
                    owned.append(store)
                    vectors = VectorIndexService(
                        self.database, _guard_store(store, guard), self.settings
                    )
                elif isinstance(vectors, VectorIndexService):
                    vectors = copy(vectors)
                    vectors.store = _guard_store(vectors.store, guard)
                # Stable manifests find publications whose database acknowledgment
                # was lost before the job output binding could be recorded.
                if isinstance(vectors, VectorIndexService):
                    by_key = {item.key: item for item in embeddings}
                    canonical = [
                        {
                            "chunk_id": str(item.id),
                            "text_sha256": item.sha256,
                            "vector": unit_vector(by_key[str(item.id)].vector, profile.dimensions),
                        }
                        for item in items
                    ]
                    digest = manifest_digest(document.id, version.id, profile, canonical)
                    vector_id = index_identity(version.id, profile.fingerprint, digest)
                    if snapshot.vector_index_id not in (None, vector_id):
                        raise APIError(
                            409, "ingestion_artifact_mismatch", "索引与向量检查点不一致。"
                        )
                    with self.database.sessions() as session:
                        existing = session.get(VectorIndexRow, vector_id)
                    if existing is not None:
                        try:
                            vectors.validate_ready(document.id, version.id, vector_id)
                            vector = vectors.metadata(document.id, version.id, vector_id)
                        except APIError as exc:
                            if exc.code not in {
                                "vector_index_not_ready",
                                "vector_index_incomplete",
                                "vector_index_corrupt",
                                "vector_collection_missing",
                            }:
                                raise
                            guard()
                            vector = vectors.reconcile(document.id, version.id, vector_id)
                    else:
                        vector = vectors.build(document.id, version.id, profile, embeddings).index
                else:
                    vector = vectors.build(document.id, version.id, profile, embeddings).index
                guard(vector_index_id=vector.id)
                enter("keyword_indexing")
                guard()
                keywords = self.keywords
                if keywords is None:
                    store = OpenSearchStore(self.settings)
                    owned.append(store)
                    keywords = KeywordIndexService(vectors, _guard_store(store, guard))
                elif isinstance(keywords, KeywordIndexService):
                    keywords = copy(keywords)
                    keywords.vectors = vectors
                    keywords.store = _guard_store(keywords.store, guard)
                ref = IndexReference(
                    document_id=document.id, chunk_set_id=version.id, index_id=vector.id
                )
                keyword = None
                if snapshot.keyword_index_id and isinstance(keywords, KeywordIndexService):
                    try:
                        keywords.preflight([ref])
                        with self.database.sessions() as session:
                            row = session.get(KeywordIndexRow, snapshot.keyword_index_id)
                            if row is None:
                                raise APIError(
                                    409, "ingestion_artifact_mismatch", "关键词发布缺失。"
                                )
                            keyword = KeywordIndexInfo.model_validate(row)
                    except APIError as exc:
                        if exc.code not in {
                            "keyword_index_not_ready",
                            "keyword_index_missing",
                            "keyword_index_incomplete",
                            "keyword_index_corrupt",
                        }:
                            raise
                if keyword is None:
                    guard()
                    keyword = keywords.build(ref)
                guard(keyword_index_id=keyword.id)
                guard()
                observe_stage("complete")
                return repository.finish(job_id, token)
            except Exception as exc:
                observe_stage(None, "failed")
                # Never serialize exception messages, URLs, provider bodies or source text.
                if isinstance(exc, ResourceAdmissionRejected):
                    code = "resource_admission_rejected"
                elif isinstance(exc, (APIError, ParsingError, EmbeddingError, RequestCancelled)):
                    candidate = exc.code
                    code = (
                        candidate
                        if re.fullmatch(r"[a-z][a-z0-9_]{0,79}", candidate)
                        else ("ingestion_operation_failed")
                    )
                elif isinstance(exc, ObjectStoreError):
                    code = "ingestion_original_unavailable"
                elif isinstance(exc, SQLAlchemyError):
                    code = "ingestion_database_unavailable"
                else:
                    code = "ingestion_internal_error"
                review = model_started and not checkpoint_complete
                if review and (
                    isinstance(exc, ResourceAdmissionRejected)
                    or isinstance(exc, EmbeddingError)
                    and exc.code == "budget_exceeded"
                ):
                    try:
                        with self.database.sessions() as session:
                            review = (
                                session.scalar(
                                    select(ModelCallRow.id)
                                    .where(ModelCallRow.job_id == job_id)
                                    .limit(1)
                                )
                                is not None
                            )
                    except SQLAlchemyError:
                        review = True
                try:
                    return repository.fail(job_id, token, code, needs_review=review)
                except (APIError, SQLAlchemyError):
                    # The expired lease becomes needs_review. Never reclaim or retry billing.
                    return None
            finally:
                observe_stage(None)
                heartbeat.close()
                for resource in reversed(owned):
                    try:
                        resource.close()
                    except Exception:
                        pass
