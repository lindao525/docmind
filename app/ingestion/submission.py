"""Durable upload admission; HTTP never parses documents or publishes broker messages."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import Database
from app.documents.chunk_models import ChunkOptions, ChunkPolicy
from app.documents.parse_worker import ParsingLimits
from app.documents.parsed_types import RawUpload
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.ingestion.idempotency import request_fingerprint
from app.ingestion.models import IngestionJobInfo
from app.ingestion.repository import JobRepository
from app.keywords.opensearch import SCHEMA_SHA
from app.object_store import ObjectStoreError, S3ObjectStore


@dataclass(frozen=True)
class SubmissionResult:
    job: IngestionJobInfo
    replayed: bool
    accepted_attempt_no: int


class SubmissionService:
    def __init__(self, database: Database, objects: S3ObjectStore, settings: Settings) -> None:
        self.database = database
        self.objects = objects
        self.settings = settings
        self.repository = JobRepository(database, settings)
        self.access = AccessPolicy(database)

    def check(self) -> None:
        self.repository.check()

    def authorize_write(self, knowledge_base_id: UUID | None = None) -> UUID:
        """Run before the route reads uploaded file bytes; submit checks grants again."""
        try:
            with self.database.sessions() as session:
                return self.access.require_default_write_kb(session, knowledge_base_id).id
        except SQLAlchemyError as exc:
            raise APIError(503, "ingestion_unavailable", "入库任务数据库暂不可用。") from exc

    def frozen_plan(self, options: ChunkOptions | None = None) -> dict:
        values = {
            "max_chars": self.settings.chunk_max_chars,
            "overlap_chars": self.settings.chunk_overlap_chars,
            "include_heading": self.settings.chunk_include_heading,
            "table_header_rows": self.settings.chunk_table_header_rows,
        }
        if options is not None:
            values.update(options.model_dump(exclude_none=True))
        try:
            policy = ChunkPolicy(**values)
        except ValidationError as exc:
            raise APIError(
                422, "invalid_chunk_policy", "分块参数无效：重叠必须小于块长度，且参数须符合范围。"
            ) from exc
        return {
            "schema": "ingestion-v1",
            "parse_limits": asdict(ParsingLimits.from_settings(self.settings)),
            "chunk_policy": policy.model_dump(),
            "embedding_profile": make_profile(
                self.settings.model_api_host, self.settings.embedding_dimensions
            ).model_dump(),
            "job_budget_cny": str(self.settings.model_job_budget_cny),
            "keyword_schema_sha256": SCHEMA_SHA,
            "keyword_enabled": True,
        }

    def submit(
        self,
        raw: RawUpload,
        knowledge_base_id: UUID | None = None,
        options: ChunkOptions | None = None,
        **kwargs,
    ) -> IngestionJobInfo:
        """Compatibility adapter for callers that only need the public job view."""
        return self.submit_result(raw, knowledge_base_id, options, **kwargs).job

    def submit_result(
        self,
        raw: RawUpload,
        knowledge_base_id: UUID | None = None,
        options: ChunkOptions | None = None,
        *,
        idempotency_key_hash: str | None = None,
        operation: str = "ingestion_create",
        series_id: UUID | None = None,
        expected_base_revision: int | None = None,
    ) -> SubmissionResult:
        # Resolve the actual target before hashing, so implicit and explicit KBs agree.
        knowledge_base_id = self.authorize_write(knowledge_base_id)
        fingerprint = (
            request_fingerprint(
                {
                    "source_sha256": raw.sha256,
                    "source_size_bytes": len(raw.content),
                    "filename": raw.filename,
                    "declared_content_type": raw.declared_content_type,
                    "chunk_options": options.model_dump(exclude_none=True) if options else {},
                    "knowledge_base_id": str(knowledge_base_id),
                    "series_id": str(series_id) if series_id else None,
                    "expected_base_revision": expected_base_revision,
                }
            )
            if idempotency_key_hash is not None
            else None
        )
        # Existing idempotency records must replay before validating *new* defaults.
        plan = (
            (lambda: self.frozen_plan(options))
            if idempotency_key_hash is not None
            else self.frozen_plan(options)
        )
        try:
            admission = self.repository.admit_upload(
                filename=raw.filename,
                size_bytes=len(raw.content),
                sha256=raw.sha256,
                declared_content_type=raw.declared_content_type,
                knowledge_base_id=knowledge_base_id,
                plan=plan,
                idempotency_key_hash=idempotency_key_hash,
                request_sha256=fingerprint,
                operation=operation,
                series_id=series_id,
                expected_base_revision=expected_base_revision,
            )
        except SQLAlchemyError as exc:
            raise APIError(503, "ingestion_unavailable", "入库任务数据库暂不可用。") from exc
        job = admission.job
        if not admission.created:
            if job.source_verified:
                return SubmissionResult(job, True, admission.attempt_no)
            # Another request owns the upload. Only byte readback may prove acceptance;
            # a replay never writes, marks failure, deletes or replaces that source.
            try:
                snapshot = self.repository.get_for_recovery(job.id)
                self._verify_source(snapshot)
                job = self.repository.confirm_source(
                    job.id, expected_attempt_no=admission.attempt_no
                )
            except (SQLAlchemyError, ObjectStoreError, APIError) as exc:
                if isinstance(exc, APIError) and exc.code in {
                    "document_deleted",
                    "document_lifecycle_changed",
                }:
                    raise
                raise APIError(
                    409,
                    "ingestion_request_in_progress",
                    "同一请求的原文件尚未确认，请根据任务 ID 查询状态。",
                    {"job_id": str(job.id)},
                ) from exc
            return SubmissionResult(job, True, admission.attempt_no)
        try:
            snapshot = self.repository.load_internal(job.id)
            if snapshot is None:
                raise APIError(503, "ingestion_source_uncertain", "原文件接收结果需要核查。")
            try:
                self.objects.put_if_absent(snapshot.object_key, raw.content, raw.sha256)
            except ObjectStoreError:
                # Includes 412, conflict, timeout and reply loss: never perform a second
                # write, and never trust ETag or claimed metadata instead of full bytes.
                self._verify_source(snapshot)
            # This transaction queues the job and its outbox together. Broker availability
            # is deliberately irrelevant to accepting durable work.
            confirmed = self.repository.confirm_source(
                job.id, expected_attempt_no=admission.attempt_no
            )
            return SubmissionResult(confirmed, False, admission.attempt_no)
        except (SQLAlchemyError, ObjectStoreError, APIError) as exc:
            if isinstance(exc, APIError) and exc.code in {
                "document_deleted",
                "document_lifecycle_changed",
            }:
                raise
            try:
                self.repository.source_failed(
                    job.id,
                    "ingestion_source_uncertain",
                    uncertain=True,
                    expected_attempt_no=admission.attempt_no,
                )
            except (SQLAlchemyError, APIError):
                # A lost commit reply may already have queued the job. Never delete its
                # object, reset its status, or promise a 202 when the outcome is unknown.
                pass
            raise APIError(
                503,
                "ingestion_source_uncertain",
                "原文件接收结果需要核查，请根据任务 ID 查询状态。",
                {"job_id": str(job.id)},
            ) from exc

    def _verify_source(self, snapshot) -> None:
        content = self.objects.read(snapshot.object_key, snapshot.source_size_bytes)
        if (
            len(content) != snapshot.source_size_bytes
            or sha256(content).hexdigest() != snapshot.source_sha256
        ):
            raise APIError(409, "original_integrity_error", "原文件完整字节核验失败。")
