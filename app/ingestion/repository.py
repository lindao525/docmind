"""PostgreSQL is the job authority; Redis dispatch is repeatable, never execution authority."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import fields
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from uuid import UUID, uuid4, uuid5

from sqlalchemy import String, and_, cast, delete, func, or_, select, text
from sqlalchemy.orm import Session, object_session

from app.access.context import AccessContext, access_scope, current_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import (
    ChunkRow,
    ChunkSetRow,
    Database,
    DocumentLifecycleRow,
    DocumentRevisionRow,
    DocumentRow,
    DocumentSeriesRow,
    IngestionAttemptRow,
    IngestionEmbeddingRow,
    IngestionIdempotencyRow,
    IngestionJobEventRow,
    IngestionJobRow,
    IngestionOutboxRow,
    KeywordIndexRow,
    VectorIndexRow,
    VectorPointRow,
)
from app.documents.chunk_models import ChunkPolicy
from app.documents.chunking import fingerprint
from app.documents.lifecycle import lifecycle_state
from app.embeddings.contracts import EmbeddedItem, EmbeddingProfile
from app.errors import APIError
from app.ingestion.models import (
    ClaimedJob,
    IngestionAttemptInfo,
    IngestionJobInfo,
    IngestionJobPage,
    JobEventInfo,
    JobSnapshot,
    OutboxDispatch,
    UploadAdmission,
)
from app.observability import capture_traceparent, validate_traceparent
from app.vectors.models import index_identity, manifest_digest, unit_vector

_ACTIVE = ("uploading", "queued", "running", "needs_review")
_STAGES = (
    "source_upload",
    "accepted",
    "parsing",
    "persisting",
    "chunking",
    "embedding",
    "vector_indexing",
    "keyword_indexing",
    "complete",
)
_OUTPUTS = {
    "result_document_id",
    "chunk_set_id",
    "vector_index_id",
    "keyword_index_id",
    "embedding_started",
    "embedding_complete",
}
_PLAN_KEYS = {
    "schema",
    "parse_limits",
    "chunk_policy",
    "embedding_profile",
    "job_budget_cny",
    "keyword_schema_sha256",
    "keyword_enabled",
}


class _LifecycleFenceRejected(APIError):
    """Only this fence may commit a terminal job while rejecting an operation."""

    def __init__(self, code: str, *, status_code: int = 409, message: str | None = None) -> None:
        super().__init__(
            status_code, code, message or "逻辑文档生命周期已变化，任务不能继续执行或恢复。"
        )


def safe_error_code(value: str) -> str:
    """Persist codes only; exception messages, URLs, credentials and text never enter events."""
    return (
        value
        if isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_]{0,79}", value)
        else ("ingestion_internal_error")
    )


class JobRepository:
    def __init__(self, database: Database, settings: Settings) -> None:
        self.database = database
        self.settings = settings
        self.policy = AccessPolicy(database)

    @contextmanager
    def _transaction(self) -> Iterator[Session]:
        # Fence/heartbeat operations must not wait indefinitely behind a stalled writer.
        # These are local transaction settings, leaving other application services unchanged.
        deleted = None
        with self.database.sessions.begin() as session:
            session.execute(text("SET LOCAL lock_timeout = '5s'"))
            session.execute(text("SET LOCAL statement_timeout = '15s'"))
            try:
                yield session
            except _LifecycleFenceRejected as exc:
                # Rejecting the worker must not roll back its durable terminal fence.
                # Other exceptions retain the normal all-or-nothing transaction rule.
                deleted = exc
        if deleted is not None:
            raise deleted

    def check(self) -> None:
        """Readiness verifies durable schema independently of queue availability."""
        with self._transaction() as session:
            for model in (
                IngestionJobRow,
                IngestionOutboxRow,
                IngestionJobEventRow,
                IngestionEmbeddingRow,
                IngestionAttemptRow,
                IngestionIdempotencyRow,
                DocumentSeriesRow,
                DocumentRevisionRow,
                DocumentLifecycleRow,
            ):
                session.execute(select(model).limit(0))

    @staticmethod
    def _now(session: Session) -> datetime:
        # PostgreSQL transaction timestamps do not advance while waiting for a row lock.
        return session.scalar(select(func.clock_timestamp()))

    def _info(self, row: IngestionJobRow) -> IngestionJobInfo:
        delivery_fields = {
            "delivery_state",
            "dispatch_attempts",
            "last_dispatch_error_code",
            "last_published_at",
            "max_attempts",
        }
        values = {
            name: getattr(row, name)
            for name in IngestionJobInfo.model_fields
            if name not in delivery_fields
        }
        values["max_attempts"] = self.settings.ingestion_max_attempts
        session = object_session(row)
        outbox = None if session is None else session.get(IngestionOutboxRow, row.id)
        if outbox is not None:
            values.update(
                delivery_state=outbox.state,
                dispatch_attempts=outbox.attempts,
                last_dispatch_error_code=outbox.last_error_code,
                last_published_at=outbox.published_at,
            )
        return IngestionJobInfo.model_validate(values)

    @staticmethod
    def _snapshot(row: IngestionJobRow) -> JobSnapshot:
        return JobSnapshot(
            **{field.name: deepcopy(getattr(row, field.name)) for field in fields(JobSnapshot)}
        )

    @staticmethod
    def _missing() -> APIError:
        return APIError(404, "ingestion_job_not_found", "入库任务不存在或当前主体不可访问。")

    @staticmethod
    def _claim_lost() -> APIError:
        return APIError(409, "ingestion_claim_lost", "任务执行权已失效，不能继续处理。")

    def _scoped(
        self, session: Session, job_id: UUID, *, write: bool = False, series_id: UUID | None = None
    ) -> IngestionJobRow:
        scope = current_scope(self.database)
        statement = select(IngestionJobRow).where(
            IngestionJobRow.id == job_id,
            IngestionJobRow.organization_id == scope.organization_id,
        )
        if series_id is not None:
            statement = statement.where(IngestionJobRow.series_id == series_id)
        row = session.scalar(statement.with_for_update())
        if row is None:
            raise self._missing()
        try:
            self.policy.require_knowledge_base(session, row.knowledge_base_id, action="read")
        except APIError as exc:
            if exc.status_code in {403, 404}:
                raise self._missing() from exc
            raise
        if write:
            self.policy.require_knowledge_base(session, row.knowledge_base_id, action="write")
        return row

    def _actor_write(self, session: Session, row: IngestionJobRow) -> None:
        # Queue messages carry only an opaque job ID. Stored actor grants are read afresh.
        with access_scope(
            AccessContext(
                principal_id=row.principal_id,
                organization_id=row.organization_id,
                knowledge_base_id=row.knowledge_base_id,
            )
        ):
            self.policy.require_knowledge_base(session, row.knowledge_base_id, action="write")

    def _event(self, session: Session, row: IngestionJobRow, code: str) -> None:
        # All callers hold the job lock, serializing the per-job sequence allocation.
        session.flush()
        attempt = session.get(IngestionAttemptRow, (row.id, row.attempt_no))
        if attempt is None:
            attempt = IngestionAttemptRow(
                job_id=row.id,
                attempt_no=row.attempt_no,
                trigger="initial",
                requested_by=row.principal_id,
                created_at=row.created_at,
                telemetry_parent=capture_traceparent(),
            )
            session.add(attempt)
        # A completed generation is immutable audit evidence. Retry requests
        # still append events below, but may not reproject the live job over the
        # old attempt or discard extension fields added by audited migrations.
        closed = attempt.status in {"succeeded", "failed", "needs_review"} and (
            attempt.finished_at is not None
        )
        if not closed:
            for name in (
                "status",
                "stage",
                "failure_code",
                "resume_from",
                "next_attempt_at",
                "claim_token",
                "started_at",
                "finished_at",
            ):
                setattr(attempt, name, getattr(row, name))
            attempt.artifact_snapshot = {
                name: str(getattr(row, name))
                if isinstance(getattr(row, name), UUID)
                else getattr(row, name)
                for name in _OUTPUTS
            }
            attempt.artifact_snapshot.update(
                source_verified=row.source_verified,
                source_verified_at=(
                    row.source_verified_at.isoformat() if row.source_verified_at else None
                ),
                source_sha256=row.source_sha256,
                source_size_bytes=row.source_size_bytes,
                target_document_id=str(row.target_document_id),
                revision_id=str(row.revision_id),
            )
        sequence = (
            session.scalar(
                select(func.max(IngestionJobEventRow.sequence)).where(
                    IngestionJobEventRow.job_id == row.id
                )
            )
            or 0
        )
        session.add(
            IngestionJobEventRow(
                job_id=row.id,
                sequence=sequence + 1,
                stage=row.stage,
                status=row.status,
                event_code=safe_error_code(code),
                created_at=row.updated_at,
                attempt_no=row.attempt_no,
            )
        )

    def _expire(self, session: Session, row: IngestionJobRow, now: datetime) -> bool:
        if not self._series_active(session, row):
            return True
        if row.status != "running" or (
            row.lease_expires_at is not None and row.lease_expires_at > now
        ):
            return False
        row.status = "needs_review"
        row.failure_code = "ingestion_lease_expired"
        row.finished_at = row.updated_at = now
        self._version_failure(session, row)
        self._event(session, row, "ingestion_lease_expired")
        return True

    def _series_active(self, session: Session, row: IngestionJobRow) -> bool:
        """Job -> series lock order serializes every transition with deletion.

        A tombstone never changes closed attempt evidence, model usage, or retained
        artifacts. Only unfinished live work receives a new terminal failure.
        """
        session.scalar(
            select(DocumentSeriesRow.id)
            .where(DocumentSeriesRow.id == row.series_id)
            .with_for_update()
        )
        generation, deleted = lifecycle_state(session, row.series_id)
        admitted_generation = row.plan.get("lifecycle_generation", 0)
        if not deleted and type(admitted_generation) is int and admitted_generation == generation:
            return True
        code = "document_deleted" if deleted else "document_lifecycle_changed"
        if row.status in _ACTIVE:
            row.status, row.failure_code = "failed", code
            row.finished_at = row.updated_at = self._now(session)
            row.lease_expires_at = row.heartbeat_at = row.next_attempt_at = None
            outbox = session.get(IngestionOutboxRow, row.id, with_for_update=True)
            if outbox is not None:
                outbox.state = "claimed"
                outbox.lease_token = outbox.lease_expires_at = None
            self._version_failure(session, row)
            self._event(session, row, code)
        return False

    def _require_active_series(self, session: Session, row: IngestionJobRow) -> None:
        if not self._series_active(session, row):
            code = (
                "document_deleted"
                if lifecycle_state(session, row.series_id)[1]
                else "document_lifecycle_changed"
            )
            raise _LifecycleFenceRejected(code)

    @staticmethod
    def _not_deleted_clause():
        return (
            ~select(DocumentLifecycleRow.series_id)
            .where(
                DocumentLifecycleRow.series_id == IngestionJobRow.series_id,
                DocumentLifecycleRow.deleted_at.is_not(None),
            )
            .exists()
        )

    @classmethod
    def _executable_lifecycle_clause(cls):
        # Compare JSON text, never cast untrusted JSON into an integer: malformed
        # booleans, strings, huge numbers and nulls cannot break admission SQL.
        plan = IngestionJobRow.plan
        generation = func.coalesce(
            select(DocumentLifecycleRow.generation)
            .where(
                DocumentLifecycleRow.series_id == IngestionJobRow.series_id,
            )
            .scalar_subquery(),
            0,
        )
        return and_(
            cls._not_deleted_clause(),
            func.jsonb_typeof(plan) == "object",
            or_(
                ~plan.bool_op("?")("lifecycle_generation"),
                func.jsonb_typeof(plan["lifecycle_generation"]) == "number",
            ),
            func.coalesce(plan["lifecycle_generation"].as_string(), "0")
            == cast(generation, String),
        )

    def _require_visible_job(self, session, row, *, include_deleted: bool) -> None:
        if not include_deleted and lifecycle_state(session, row.series_id)[1]:
            raise _LifecycleFenceRejected(
                "ingestion_job_not_found",
                status_code=404,
                message="入库任务不存在或当前主体不可访问。",
            )

    def _version_failure(self, session: Session, row: IngestionJobRow) -> None:
        from app.documents.versions import VersionService

        VersionService(self.database).fail_in_session(session, row)

    def _claimed(self, session: Session, job_id: UUID, token: UUID) -> IngestionJobRow:
        row = session.scalar(
            select(IngestionJobRow).where(IngestionJobRow.id == job_id).with_for_update()
        )
        now = self._now(session)
        if row is None or row.status != "running" or row.claim_token != token:
            raise self._claim_lost()
        self._require_active_series(session, row)
        if row.lease_expires_at is None or row.lease_expires_at <= now:
            raise self._claim_lost()
        return row

    def check_execution(
        self,
        job_id: UUID,
        claim_token: UUID,
        stage: str,
        *,
        expected: JobSnapshot,
        document_id: UUID,
        chunk_set_id: UUID,
    ) -> None:
        """Read-only model guard, including while the budget owns this job's row lock.

        Ordinary MVCC reads must not acquire a second FOR UPDATE lock. Stage
        transitions and durable lifecycle failure writes remain in ``advance``;
        the budget retains its existing job/series locks. A fresh guard runs again
        after that transaction commits and immediately before native model I/O.
        """
        if stage != "embedding" or not isinstance(expected, JobSnapshot):
            raise ValueError("Model execution checks require an embedding snapshot")
        with self._transaction() as session:
            row = session.scalar(
                select(IngestionJobRow)
                .where(IngestionJobRow.id == job_id)
                .execution_options(populate_existing=True)
            )
            now = self._now(session)
            if (
                row is None
                or row.status != "running"
                or row.claim_token != claim_token
                or row.lease_expires_at is None
                or row.lease_expires_at <= now
            ):
                raise self._claim_lost()
            scope = current_scope(self.database)
            immutable = (
                "organization_id",
                "knowledge_base_id",
                "principal_id",
                "target_document_id",
                "filename",
                "object_key",
                "source_size_bytes",
                "source_sha256",
                "declared_content_type",
                "attempt_no",
                "series_id",
                "revision_id",
                "revision_no",
            )
            if (
                expected.id != job_id
                or expected.claim_token != claim_token
                or scope.organization_id != row.organization_id
                or scope.principal_id != row.principal_id
                or scope.knowledge_base_id not in (None, row.knowledge_base_id)
                or any(getattr(row, name) != getattr(expected, name) for name in immutable)
                or fingerprint(row.plan) != fingerprint(expected.plan)
                or row.stage != stage
                or not row.embedding_started
                or row.embedding_complete
                or row.result_document_id != document_id
                or document_id != expected.target_document_id
                or row.chunk_set_id != chunk_set_id
            ):
                raise APIError(409, "ingestion_artifact_mismatch", "任务执行绑定已变化。")
            self._actor_write(session, row)
            generation, deleted = lifecycle_state(session, row.series_id)
            admitted = row.plan.get("lifecycle_generation", 0)
            if deleted or type(admitted) is not int or admitted != generation:
                raise APIError(
                    409,
                    "document_deleted" if deleted else "document_lifecycle_changed",
                    "文档生命周期已变化，不能继续模型处理。",
                )
            document = session.get(DocumentRow, document_id)
            version = session.get(ChunkSetRow, chunk_set_id)
            if (
                document is None
                or document.organization_id != row.organization_id
                or document.knowledge_base_id != row.knowledge_base_id
                or document.object_key != row.object_key
                or document.sha256 != row.source_sha256
                or document.size_bytes != row.source_size_bytes
                or document.filename != row.filename
                or document.status != "parsed"
                or version is None
                or version.document_id != document_id
                or version.policy != row.plan["chunk_policy"]
            ):
                raise APIError(409, "ingestion_artifact_mismatch", "模型处理来源绑定已变化。")

    @staticmethod
    def _validate_plan(plan: dict) -> dict:
        try:
            frozen = json.loads(json.dumps(plan, allow_nan=False))
            if set(frozen) not in (_PLAN_KEYS, _PLAN_KEYS | {"lifecycle_generation"}) or (
                frozen["schema"] != "ingestion-v1"
            ):
                raise ValueError("Unknown plan schema")
            if "lifecycle_generation" in frozen and (
                type(frozen["lifecycle_generation"]) is not int
                or frozen["lifecycle_generation"] < 0
            ):
                raise ValueError("Invalid lifecycle generation")
            if frozen["keyword_enabled"] is not True:
                raise ValueError("Keyword indexing is required")
            if not isinstance(frozen["parse_limits"], dict) or not frozen["parse_limits"]:
                raise ValueError("Parsing limits required")
            if any(
                type(value) is not int or value <= 0 for value in frozen["parse_limits"].values()
            ):
                raise ValueError("Invalid parsing limits")
            ChunkPolicy.model_validate(frozen["chunk_policy"])
            EmbeddingProfile.model_validate(frozen["embedding_profile"])
            budget = Decimal(frozen["job_budget_cny"])
            if not budget.is_finite() or budget <= 0:
                raise ValueError("Invalid budget")
            if not re.fullmatch(r"[a-f0-9]{64}", frozen["keyword_schema_sha256"]):
                raise ValueError("Invalid keyword schema")
            return frozen
        except (TypeError, ValueError, InvalidOperation, KeyError) as exc:
            raise APIError(422, "ingestion_plan_invalid", "任务执行计划不完整或无效。") from exc

    def _admission_locks(self, session: Session, organization_id: UUID) -> None:
        session.execute(text("SELECT pg_advisory_xact_lock(18001001)"))
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:scope, 18))"),
            {"scope": str(organization_id)},
        )

    def _capacity(self, session: Session, organization_id: UUID, *, already_active=False) -> None:
        statement = (
            select(func.count())
            .select_from(IngestionJobRow)
            .where(IngestionJobRow.status.in_(_ACTIVE), self._executable_lifecycle_clause())
        )
        total = session.scalar(statement)
        organization_total = session.scalar(
            statement.where(IngestionJobRow.organization_id == organization_id)
        )
        increment = 0 if already_active else 1
        if total + increment > self.settings.ingestion_max_pending_jobs or (
            organization_total + increment > self.settings.ingestion_max_pending_per_organization
        ):
            raise APIError(429, "ingestion_capacity_exceeded", "入库任务容量已满，请稍后重试。")

    def _idempotency(self, session, scope, operation, key_hash, request_sha256):
        if key_hash is None and request_sha256 is None:
            return None
        if operation not in {"ingestion_create", "ingestion_revision", "ingestion_retry"} or any(
            not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value)
            for value in (key_hash, request_sha256)
        ):
            raise APIError(422, "ingestion_idempotency_invalid", "幂等键或请求指纹无效。")
        identity = (scope.organization_id, scope.principal_id, operation, key_hash)
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key,19))"),
            {"key": ":".join(map(str, identity))},
        )
        record = session.get(IngestionIdempotencyRow, identity)
        if record is not None and record.request_sha256 != request_sha256:
            raise APIError(409, "ingestion_idempotency_conflict", "同一幂等键不能用于不同请求。")
        return record

    def _remember(self, session, scope, operation, key_hash, request_sha256, row):
        if key_hash is not None:
            session.add(
                IngestionIdempotencyRow(
                    organization_id=scope.organization_id,
                    principal_id=scope.principal_id,
                    operation=operation,
                    key_hash=key_hash,
                    request_sha256=request_sha256,
                    job_id=row.id,
                    attempt_no=row.attempt_no,
                    created_at=row.updated_at,
                )
            )

    def create_upload(self, **kwargs) -> IngestionJobInfo:
        return self.admit_upload(**kwargs).job

    def admit_upload(
        self,
        *,
        filename: str,
        size_bytes: int,
        sha256: str,
        declared_content_type: str | None,
        knowledge_base_id: UUID | None = None,
        plan: dict | Callable[[], dict],
        idempotency_key_hash: str | None = None,
        request_sha256: str | None = None,
        operation: str = "ingestion_create",
        series_id: UUID | None = None,
        expected_base_revision: int | None = None,
    ) -> UploadAdmission:
        from app.documents.versions import VersionService

        if size_bytes <= 0 or not re.fullmatch(r"[a-f0-9]{64}", sha256):
            raise APIError(422, "ingestion_source_invalid", "原文件大小或摘要无效。")
        with self._transaction() as session:
            scope = current_scope(self.database)
            kb = self.policy.require_default_write_kb(session, knowledge_base_id)
            self._admission_locks(session, scope.organization_id)
            prior = self._idempotency(
                session, scope, operation, idempotency_key_hash, request_sha256
            )
            if prior is not None:
                row = self._scoped(session, prior.job_id, write=True)
                self._actor_write(session, row)
                self._require_active_series(session, row)
                return UploadAdmission(self._info(row), False, prior.attempt_no)
            frozen = self._validate_plan(plan() if callable(plan) else plan)
            self._capacity(session, scope.organization_id)
            job_id, target = uuid4(), uuid4()
            revision = VersionService(self.database).allocate_in_session(
                session,
                organization_id=scope.organization_id,
                knowledge_base_id=kb.id,
                principal_id=scope.principal_id,
                job_id=job_id,
                target_document_id=target,
                filename=filename,
                sha256=sha256,
                size_bytes=size_bytes,
                series_id=series_id,
                expected_base_revision=expected_base_revision,
            )
            # allocate_in_session retains the series lock through admission commit.
            # Internal lifecycle metadata is frozen here, never trusted from a caller.
            frozen["lifecycle_generation"] = lifecycle_state(session, revision.series_id)[0]
            now = self._now(session)
            row = IngestionJobRow(
                id=job_id,
                organization_id=scope.organization_id,
                knowledge_base_id=kb.id,
                principal_id=scope.principal_id,
                target_document_id=target,
                series_id=revision.series_id,
                revision_id=revision.id,
                revision_no=revision.revision_no,
                attempt_no=1,
                filename=filename,
                source_size_bytes=size_bytes,
                source_sha256=sha256,
                declared_content_type=declared_content_type,
                object_key=f"organizations/{scope.organization_id}/knowledge-bases/{kb.id}/"
                f"documents/{target}/original",
                status="uploading",
                stage="source_upload",
                plan=frozen,
                embedding_started=False,
                embedding_complete=False,
                source_verified=False,
                resume_from="parsing",
                created_at=now,
                updated_at=now,
            )
            session.add(row)
            session.flush()
            revision.job_id = row.id
            self._remember(session, scope, operation, idempotency_key_hash, request_sha256, row)
            self._event(session, row, "ingestion_upload_created")
            return UploadAdmission(self._info(row), True, 1)

    def get(
        self, job_id: UUID, *, include_deleted: bool = False, series_id: UUID | None = None
    ) -> IngestionJobInfo:
        with self._transaction() as session:
            if include_deleted:
                self.policy.require_organization(session, "admin")
            row = self._scoped(session, job_id, series_id=series_id)
            self._expire(session, row, self._now(session))
            self._require_visible_job(session, row, include_deleted=include_deleted)
            return self._info(row)

    def list(
        self,
        limit: int = 50,
        before: UUID | None = None,
        *,
        include_deleted: bool = False,
        series_id: UUID | None = None,
    ) -> IngestionJobPage:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise APIError(422, "invalid_request", "任务分页大小必须在 1 到 100 之间。")
        with self._transaction() as session:
            if include_deleted:
                self.policy.require_organization(session, "admin")
            scope = current_scope(self.database)
            visible = self.policy.visible_knowledge_base_ids(session)
            statement = select(IngestionJobRow).where(
                IngestionJobRow.organization_id == scope.organization_id,
                IngestionJobRow.knowledge_base_id.in_(visible),
            )
            if not include_deleted:
                statement = statement.where(self._not_deleted_clause())
            if series_id is not None:
                statement = statement.where(IngestionJobRow.series_id == series_id)
            if before is not None:
                statement = statement.where(IngestionJobRow.id < before)
            rows = list(
                session.scalars(
                    statement.order_by(IngestionJobRow.id.desc()).limit(limit + 1).with_for_update()
                )
            )
            now = self._now(session)
            items = []
            for row in rows[:limit]:
                self._expire(session, row, now)
                # A delete may commit after the list SELECT, before its series
                # lock is acquired. Recheck before projecting any source fields.
                if include_deleted or not lifecycle_state(session, row.series_id)[1]:
                    items.append(self._info(row))
            return IngestionJobPage(
                items=items,
                next_cursor=rows[limit - 1].id if len(rows) > limit else None,
            )

    def events(
        self, job_id: UUID, *, include_deleted: bool = False, series_id: UUID | None = None
    ) -> list[JobEventInfo]:
        with self._transaction() as session:
            if include_deleted:
                self.policy.require_organization(session, "admin")
            row = self._scoped(session, job_id, series_id=series_id)
            self._expire(session, row, self._now(session))
            self._require_visible_job(session, row, include_deleted=include_deleted)
            session.flush()
            rows = session.scalars(
                select(IngestionJobEventRow)
                .where(IngestionJobEventRow.job_id == job_id)
                .order_by(IngestionJobEventRow.sequence)
            )
            return [
                JobEventInfo.model_validate(
                    {name: getattr(event, name) for name in JobEventInfo.model_fields}
                )
                for event in rows
            ]

    def attempts(
        self, job_id: UUID, *, include_deleted: bool = False, series_id: UUID | None = None
    ) -> list[IngestionAttemptInfo]:
        with self._transaction() as session:
            if include_deleted:
                self.policy.require_organization(session, "admin")
            row = self._scoped(session, job_id, series_id=series_id)
            self._expire(session, row, self._now(session))
            self._require_visible_job(session, row, include_deleted=include_deleted)
            session.flush()
            rows = session.scalars(
                select(IngestionAttemptRow)
                .where(
                    IngestionAttemptRow.job_id == job_id,
                )
                .order_by(IngestionAttemptRow.attempt_no)
            )
            return [
                IngestionAttemptInfo.model_validate(
                    {name: getattr(attempt, name) for name in IngestionAttemptInfo.model_fields}
                )
                for attempt in rows
            ]

    def confirm_source(self, job_id: UUID, *, expected_attempt_no: int = 1) -> IngestionJobInfo:
        with self._transaction() as session:
            row = self._scoped(session, job_id, write=True)
            if row.attempt_no != expected_attempt_no:
                raise APIError(409, "ingestion_source_state_conflict", "原文件上传执行代次已过期。")
            self._require_active_series(session, row)
            if row.source_verified and row.status != "uploading":
                return self._info(row)
            if row.status != "uploading":
                raise APIError(409, "ingestion_source_state_conflict", "原文件已确认或任务已终止。")
            row.status, row.stage = "queued", "accepted"
            row.updated_at = self._now(session)
            row.source_verified, row.source_verified_at = True, row.updated_at
            session.add(
                IngestionOutboxRow(
                    job_id=row.id,
                    state="pending",
                    attempts=0,
                    next_publish_at=row.updated_at,
                    attempt_no=row.attempt_no,
                )
            )
            self._event(session, row, "ingestion_source_accepted")
            return self._info(row)

    def source_failed(
        self,
        job_id: UUID,
        code: str,
        *,
        uncertain: bool = False,
        expected_attempt_no: int = 1,
    ) -> IngestionJobInfo:
        with self._transaction() as session:
            row = self._scoped(session, job_id, write=True)
            if row.attempt_no != expected_attempt_no:
                raise APIError(409, "ingestion_source_state_conflict", "原文件上传执行代次已过期。")
            self._require_active_series(session, row)
            if row.status != "uploading":
                raise APIError(409, "ingestion_source_state_conflict", "任务已离开原文件上传阶段。")
            row.status = "needs_review" if uncertain else "failed"
            row.failure_code = safe_error_code(code)
            row.finished_at = row.updated_at = self._now(session)
            self._version_failure(session, row)
            self._event(session, row, row.failure_code)
            return self._info(row)

    def load_internal(self, job_id: UUID) -> JobSnapshot | None:
        """Trusted worker API; never expose this credential-free but internal snapshot over HTTP."""
        with self._transaction() as session:
            row = session.get(IngestionJobRow, job_id)
            return None if row is None else self._snapshot(row)

    def get_for_recovery(self, job_id: UUID) -> JobSnapshot:
        """Current caller and stored execution actor must both retain write access."""
        with self._transaction() as session:
            row = self._scoped(session, job_id, write=True)
            self._actor_write(session, row)
            self._require_active_series(session, row)
            self._expire(session, row, self._now(session))
            return self._snapshot(row)

    def claim(self, job_id: UUID, attempt_no: int = 1) -> ClaimedJob | None:
        with self._transaction() as session:
            row = session.scalar(
                select(IngestionJobRow).where(IngestionJobRow.id == job_id).with_for_update()
            )
            if row is None or type(attempt_no) is not int or row.attempt_no != attempt_no:
                return None
            now = self._now(session)
            if self._expire(session, row, now) or row.status != "queued":
                return None
            if row.next_attempt_at is not None and row.next_attempt_at > now:
                return None
            outbox = session.get(IngestionOutboxRow, job_id, with_for_update=True)
            if outbox is None or outbox.attempt_no != attempt_no or outbox.state == "claimed":
                return None
            # Invalid/revoked actors never enter a billable stage; preserve a terminal audit.
            try:
                self._actor_write(session, row)
            except APIError:
                row.status, row.failure_code = "failed", "ingestion_actor_access_revoked"
                row.finished_at = row.updated_at = now
                outbox.state = "claimed"
                outbox.lease_token = outbox.lease_expires_at = None
                self._version_failure(session, row)
                self._event(session, row, row.failure_code)
                return None
            row.status, row.stage, row.claim_token = "running", row.resume_from, uuid4()
            row.started_at = row.heartbeat_at = row.updated_at = now
            row.lease_expires_at = now + timedelta(seconds=self.settings.ingestion_lease_seconds)
            outbox.state = "claimed"
            outbox.lease_token = outbox.lease_expires_at = None
            self._event(session, row, "ingestion_claimed")
            return ClaimedJob(self._snapshot(row), row.claim_token)

    def heartbeat(self, job_id: UUID, claim_token: UUID) -> bool:
        with self._transaction() as session:
            try:
                row = self._claimed(session, job_id, claim_token)
            except APIError:
                return False
            now = self._now(session)
            row.heartbeat_at = now
            row.lease_expires_at = now + timedelta(seconds=self.settings.ingestion_lease_seconds)
            return True

    def _artifacts(
        self,
        session: Session,
        row: IngestionJobRow,
        *,
        complete: bool = False,
        recovering_index_ids: frozenset[UUID] = frozenset(),
    ) -> None:
        # Validate proposed IDs before ORM autoflush can turn a safe domain refusal
        # into a foreign-key error (or temporarily persist an invalid association).
        with session.no_autoflush:
            self._validate_artifacts(
                session,
                row,
                complete=complete,
                recovering_index_ids=recovering_index_ids,
            )

    def _validate_artifacts(
        self,
        session: Session,
        row: IngestionJobRow,
        *,
        complete: bool = False,
        recovering_index_ids: frozenset[UUID] = frozenset(),
    ) -> None:
        """Validate ownership and the entire document→chunks→vector→keyword chain."""
        invalid = False
        chunks = None
        if row.result_document_id is not None:
            document = session.get(DocumentRow, row.result_document_id)
            invalid = document is None or (
                document.id != row.target_document_id
                or document.organization_id != row.organization_id
                or document.knowledge_base_id != row.knowledge_base_id
                or document.status != "parsed"
                or document.object_key != row.object_key
                or document.sha256 != row.source_sha256
                or document.size_bytes != row.source_size_bytes
            )
        if row.chunk_set_id is not None:
            chunks = session.get(ChunkSetRow, row.chunk_set_id)
            invalid |= chunks is None or (
                chunks.document_id != row.result_document_id
                or chunks.policy != row.plan["chunk_policy"]
            )
        if row.vector_index_id is not None:
            vector = session.get(VectorIndexRow, row.vector_index_id)
            invalid |= vector is None or (
                vector.chunk_set_id != row.chunk_set_id
                or (vector.state != "ready" and (complete or vector.id not in recovering_index_ids))
                or vector.profile != row.plan["embedding_profile"]
                or vector.profile_sha256
                != EmbeddingProfile.model_validate(row.plan["embedding_profile"]).fingerprint
                or chunks is None
                or vector.point_count != chunks.chunk_count
            )
        if row.keyword_index_id is not None:
            keyword = session.get(KeywordIndexRow, row.keyword_index_id)
            invalid |= keyword is None or (
                keyword.vector_index_id != row.vector_index_id
                or (
                    keyword.state != "ready"
                    and (complete or keyword.id not in recovering_index_ids)
                )
                or keyword.schema_sha256 != row.plan["keyword_schema_sha256"]
                or chunks is None
                or keyword.point_count != chunks.chunk_count
            )
        if complete:
            invalid |= not all((row.result_document_id, row.chunk_set_id, row.vector_index_id))
            invalid |= row.plan["keyword_enabled"] and row.keyword_index_id is None
            invalid |= not row.embedding_complete
            checkpoint_count = session.scalar(
                select(func.count())
                .select_from(IngestionEmbeddingRow)
                .where(IngestionEmbeddingRow.job_id == row.id)
            )
            invalid |= chunks is None or checkpoint_count != chunks.chunk_count
        if invalid:
            raise APIError(
                409, "ingestion_artifact_mismatch", "任务产物缺失、尚未就绪或归属不匹配。"
            )

    def advance(
        self,
        job_id: UUID,
        claim_token: UUID,
        stage: str,
        **outputs,
    ) -> IngestionJobInfo:
        if set(outputs) - _OUTPUTS or stage not in _STAGES[2:-1]:
            raise APIError(422, "ingestion_transition_invalid", "任务阶段或产物字段无效。")
        with self._transaction() as session:
            row = self._claimed(session, job_id, claim_token)
            self._actor_write(session, row)
            if _STAGES.index(stage) < _STAGES.index(row.stage):
                raise APIError(409, "ingestion_transition_invalid", "任务不能回退到已完成阶段。")
            # Reconciliation temporarily changes existing publication metadata to
            # building/failed. Only a later fenced generation with a complete local
            # checkpoint may carry those same IDs through its guarded repair.
            recovering = (
                frozenset(
                    identifier
                    for identifier in (row.vector_index_id, row.keyword_index_id)
                    if identifier is not None
                )
                if row.attempt_no > 1
                and row.embedding_complete
                and stage in {"vector_indexing", "keyword_indexing"}
                else frozenset()
            )
            if recovering:
                self._validate_repair_manifests(session, row, recovering)
            for name, value in outputs.items():
                if name.startswith("embedding_"):
                    if type(value) is not bool or (getattr(row, name) and not value):
                        raise APIError(422, "ingestion_transition_invalid", "向量检查点状态无效。")
                elif value is None or not isinstance(value, UUID):
                    raise APIError(422, "ingestion_transition_invalid", "任务产物 ID 无效。")
                elif getattr(row, name) is not None and getattr(row, name) != value:
                    raise APIError(409, "ingestion_artifact_mismatch", "已绑定的任务产物不能替换。")
                setattr(row, name, value)
            if row.embedding_complete and not row.embedding_started:
                raise APIError(409, "ingestion_transition_invalid", "向量检查点状态无效。")
            self._artifacts(session, row, recovering_index_ids=recovering)
            row.stage, row.updated_at = stage, self._now(session)
            self._event(session, row, f"ingestion_{stage}")
            return self._info(row)

    def _validate_repair_manifests(self, session, row, recovering_index_ids, *, force=False):
        """Only complete authoritative local manifests can authorize remote repair."""
        vector = session.get(VectorIndexRow, row.vector_index_id) if row.vector_index_id else None
        keyword = (
            session.get(KeywordIndexRow, row.keyword_index_id) if row.keyword_index_id else None
        )
        if not force and not any(
            index is not None and index.state != "ready" for index in (vector, keyword)
        ):
            return
        if vector is None or vector.id not in recovering_index_ids:
            raise APIError(409, "ingestion_artifact_mismatch", "恢复索引缺少稳定的向量清单。")
        embeddings = self.validate_checkpoint_locked(session, row)
        by_key = {item.key: item for item in embeddings}
        chunks = list(
            session.scalars(
                select(ChunkRow)
                .where(ChunkRow.chunk_set_id == row.chunk_set_id)
                .order_by(ChunkRow.ordinal)
            )
        )
        points = list(
            session.scalars(
                select(VectorPointRow)
                .where(VectorPointRow.index_id == vector.id)
                .order_by(VectorPointRow.ordinal)
            )
        )
        profile = EmbeddingProfile.model_validate(row.plan["embedding_profile"])
        canonical = [
            {
                "chunk_id": str(chunk.id),
                "text_sha256": chunk.sha256,
                "vector": unit_vector(by_key[str(chunk.id)].vector, profile.dimensions),
            }
            for chunk in chunks
        ]
        digest = manifest_digest(row.target_document_id, row.chunk_set_id, profile, canonical)
        if (
            vector.manifest_sha256 != digest
            or vector.id != index_identity(row.chunk_set_id, profile.fingerprint, digest)
            or len(points) != len(chunks)
            or any(
                point.id != uuid5(vector.id, str(chunk.id))
                or point.chunk_id != chunk.id
                or point.ordinal != ordinal
                or point.text_sha256 != chunk.sha256
                or not isinstance(point.vector, list)
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in point.vector
                )
                or point.vector != item["vector"]
                for ordinal, (point, chunk, item) in enumerate(zip(points, chunks, canonical), 1)
            )
        ):
            raise APIError(409, "ingestion_artifact_mismatch", "恢复向量清单或检查点不一致。")
        if keyword is not None:
            documents = [
                {
                    "index_id": str(vector.id),
                    "document_id": str(row.target_document_id),
                    "chunk_set_id": str(row.chunk_set_id),
                    "chunk_id": str(chunk.id),
                    "point_id": str(uuid5(vector.id, str(chunk.id))),
                    "text_sha256": chunk.sha256,
                    "text": chunk.text,
                    "identifiers": chunk.text,
                    "schema_sha256": row.plan["keyword_schema_sha256"],
                }
                for chunk in chunks
            ]
            manifest = fingerprint(documents)
            key = "keyword:" + row.plan["keyword_schema_sha256"] + ":" + manifest
            if keyword.manifest_sha256 != manifest or keyword.id not in {
                uuid5(vector.id, key),
                uuid5(vector.id, key + ":index:" + keyword.index_name),
            }:
                raise APIError(409, "ingestion_artifact_mismatch", "恢复关键词清单不一致。")

    def finish(self, job_id: UUID, claim_token: UUID) -> IngestionJobInfo:
        with self._transaction() as session:
            row = self._claimed(session, job_id, claim_token)
            self._actor_write(session, row)
            self._artifacts(session, row, complete=True)
            self.validate_checkpoint_locked(session, row)
            self._validate_repair_manifests(
                session,
                row,
                frozenset((row.vector_index_id, row.keyword_index_id)),
                force=True,
            )
            row.status, row.stage = "succeeded", "complete"
            row.finished_at = row.updated_at = self._now(session)
            from app.documents.versions import VersionService

            VersionService(self.database).publish_in_session(session, row)
            self._event(session, row, "ingestion_succeeded")
            return self._info(row)

    def fail(
        self,
        job_id: UUID,
        claim_token: UUID,
        code: str,
        *,
        needs_review: bool = False,
    ) -> IngestionJobInfo:
        with self._transaction() as session:
            row = self._claimed(session, job_id, claim_token)
            # A revoked actor still needs a durable failure; only the fenced worker may write it.
            row.status = "needs_review" if needs_review else "failed"
            row.failure_code = safe_error_code(code)
            row.finished_at = row.updated_at = self._now(session)
            self._version_failure(session, row)
            self._event(session, row, row.failure_code)
            return self._info(row)

    def save_embeddings(
        self,
        job_id: UUID,
        claim_token: UUID,
        items: Sequence[EmbeddedItem],
    ) -> None:
        with self._transaction() as session:
            row = self._claimed(session, job_id, claim_token)
            self._actor_write(session, row)
            if not row.embedding_started or row.embedding_complete or row.chunk_set_id is None:
                raise APIError(409, "ingestion_checkpoint_invalid", "任务不处于可保存向量的阶段。")
            expected = {
                str(chunk.id): chunk.sha256
                for chunk in session.scalars(
                    select(ChunkRow).where(ChunkRow.chunk_set_id == row.chunk_set_id)
                )
            }
            actual = {item.key: item.text_sha256 for item in items}
            dimensions = row.plan["embedding_profile"]["dimensions"]
            if (
                not expected
                or len(actual) != len(items)
                or actual != expected
                or any(
                    len(item.vector) != dimensions
                    or any(
                        type(value) not in (int, float) or not math.isfinite(value)
                        for value in item.vector
                    )
                    for item in items
                )
            ):
                raise APIError(
                    409, "ingestion_checkpoint_invalid", "向量检查点数量、摘要或维度不匹配。"
                )
            session.execute(
                delete(IngestionEmbeddingRow).where(IngestionEmbeddingRow.job_id == job_id)
            )
            session.add_all(
                [
                    IngestionEmbeddingRow(
                        job_id=job_id,
                        key=item.key,
                        text_sha256=item.text_sha256,
                        vector=list(item.vector),
                    )
                    for item in items
                ]
            )
            row.embedding_complete = True
            row.updated_at = self._now(session)
            self._event(session, row, "ingestion_embeddings_saved")

    def validate_checkpoint_locked(
        self, session: Session, row: IngestionJobRow
    ) -> list[EmbeddedItem]:
        if not row.embedding_started or not row.embedding_complete or row.chunk_set_id is None:
            raise APIError(409, "ingestion_checkpoint_invalid", "向量检查点未完整提交。")
        chunks = session.get(ChunkSetRow, row.chunk_set_id)
        document = (
            session.get(DocumentRow, row.result_document_id) if row.result_document_id else None
        )
        if (
            chunks is None
            or document is None
            or (
                document.id != row.target_document_id
                or document.organization_id != row.organization_id
                or document.knowledge_base_id != row.knowledge_base_id
                or document.status != "parsed"
                or document.object_key != row.object_key
                or document.sha256 != row.source_sha256
                or document.size_bytes != row.source_size_bytes
                or chunks.document_id != document.id
                or chunks.policy != row.plan["chunk_policy"]
            )
        ):
            raise APIError(409, "ingestion_checkpoint_invalid", "向量检查点归属或分块策略不匹配。")
        chunk_rows = list(
            session.scalars(
                select(ChunkRow)
                .where(ChunkRow.chunk_set_id == row.chunk_set_id)
                .order_by(ChunkRow.ordinal)
            )
        )
        if len(chunk_rows) != chunks.chunk_count or any(
            chunk.ordinal != ordinal
            or chunk.char_count != len(chunk.text)
            or chunk.sha256 != hashlib.sha256(chunk.text.encode("utf-8")).hexdigest()
            for ordinal, chunk in enumerate(chunk_rows, 1)
        ):
            raise APIError(409, "ingestion_checkpoint_invalid", "向量检查点来源分块已损坏。")
        expected = {str(chunk.id): chunk.sha256 for chunk in chunk_rows}
        checkpoint_rows = list(
            session.scalars(
                select(IngestionEmbeddingRow)
                .where(IngestionEmbeddingRow.job_id == row.id)
                .order_by(IngestionEmbeddingRow.key)
            )
        )
        if any(not isinstance(item.vector, list) for item in checkpoint_rows):
            raise APIError(409, "ingestion_checkpoint_invalid", "向量检查点数据格式已损坏。")
        items = [
            EmbeddedItem(item.key, item.text_sha256, tuple(item.vector)) for item in checkpoint_rows
        ]
        profile = EmbeddingProfile.model_validate(row.plan["embedding_profile"])
        if (
            not expected
            or len(expected) != chunks.chunk_count
            or {item.key: item.text_sha256 for item in items} != expected
            or any(
                len(item.vector) != profile.dimensions
                or any(
                    type(value) not in (int, float) or not math.isfinite(value)
                    for value in item.vector
                )
                for item in items
            )
        ):
            raise APIError(
                409, "ingestion_checkpoint_invalid", "向量检查点数量、摘要或维度不匹配。"
            )
        return items

    def load_embeddings(self, job_id: UUID, claim_token: UUID | None = None) -> list[EmbeddedItem]:
        """Internal full-vector checkpoint; there is deliberately no HTTP route."""
        with self._transaction() as session:
            if claim_token is not None:
                row = self._claimed(session, job_id, claim_token)
                self._actor_write(session, row)
                return self.validate_checkpoint_locked(session, row)
            return [
                EmbeddedItem(row.key, row.text_sha256, tuple(row.vector))
                for row in (
                    session.scalars(
                        select(IngestionEmbeddingRow)
                        .where(IngestionEmbeddingRow.job_id == job_id)
                        .order_by(IngestionEmbeddingRow.key)
                    )
                )
            ]

    def retry(
        self,
        job_id: UUID,
        expected_attempt_no: int,
        *,
        idempotency_key_hash: str,
        request_sha256: str,
        requested_by: UUID | None = None,
        source_proof=None,
    ) -> IngestionJobInfo:
        return self.retry_admission(
            job_id,
            expected_attempt_no,
            idempotency_key_hash=idempotency_key_hash,
            request_sha256=request_sha256,
            requested_by=requested_by,
            source_proof=source_proof,
        ).job

    def retry_admission(
        self,
        job_id: UUID,
        expected_attempt_no: int,
        *,
        idempotency_key_hash: str,
        request_sha256: str,
        requested_by: UUID | None = None,
        source_proof=None,
    ) -> UploadAdmission:
        if idempotency_key_hash is None or request_sha256 is None:
            raise APIError(
                422, "ingestion_idempotency_invalid", "恢复请求必须提供幂等键与请求指纹。"
            )
        with self._transaction() as session:
            scope = current_scope(self.database)
            self._admission_locks(session, scope.organization_id)
            prior = self._idempotency(
                session, scope, "ingestion_retry", idempotency_key_hash, request_sha256
            )
            if prior is not None:
                if prior.job_id != job_id:
                    raise APIError(409, "ingestion_idempotency_conflict", "幂等键绑定其他任务。")
                row = self._scoped(session, job_id, write=True)
                self._actor_write(session, row)
                self._require_active_series(session, row)
                return UploadAdmission(self._info(row), False, prior.attempt_no)
            row = self._scoped(session, job_id, write=True)
            self._retry_locked(
                session,
                row,
                expected_attempt_no,
                source_proof=source_proof,
                trigger="manual",
                requested_by=scope.principal_id,
            )
            self._remember(
                session, scope, "ingestion_retry", idempotency_key_hash, request_sha256, row
            )
            return UploadAdmission(self._info(row), True, row.attempt_no)

    def _retry_locked(
        self, session, row, expected_attempt_no, *, trigger, requested_by, source_proof=None
    ):
        from app.ingestion.recovery import RecoveryPolicy, SourceProof

        now = self._now(session)
        if type(expected_attempt_no) is not int or row.attempt_no != expected_attempt_no:
            raise APIError(
                409, "ingestion_attempt_conflict", "任务执行代次已改变，请重新读取状态。"
            )
        self._actor_write(session, row)
        self._require_active_series(session, row)
        if row.status == "uploading":
            timeout = self.settings.ingestion_source_upload_timeout_seconds
            if row.created_at + timedelta(seconds=timeout) > now:
                raise APIError(409, "ingestion_retry_state_conflict", "原文件上传仍在受理窗口内。")
        elif row.status not in {"failed", "needs_review"}:
            raise APIError(409, "ingestion_retry_state_conflict", "当前任务状态不能恢复。")
        if row.attempt_no >= self.settings.ingestion_max_attempts:
            raise APIError(409, "ingestion_attempts_exhausted", "任务已达到最大执行次数。")
        decision = RecoveryPolicy(self.database, self.settings).assess_locked(session, row)
        if not decision.allowed or (trigger == "automatic" and not decision.can_automatic_retry):
            raise APIError(
                409,
                decision.blocked_reason or "ingestion_recovery_blocked",
                "现有证据不能证明本次恢复安全，任务保持原状态。",
            )
        if trigger == "manual" and (
            not isinstance(source_proof, SourceProof) or not source_proof.validate_for(row, now)
        ):
            raise APIError(
                409, "ingestion_source_verification_required", "恢复前必须验证原文件完整内容。"
            )
        if trigger == "automatic" and not row.source_verified:
            raise APIError(
                409, "ingestion_source_verification_required", "自动恢复缺少已确认原文件。"
            )
        self._capacity(session, row.organization_id, already_active=row.status in _ACTIVE)
        outbox = session.get(IngestionOutboxRow, row.id, with_for_update=True)
        if row.status == "uploading":
            row.status, row.failure_code = "needs_review", "ingestion_source_upload_timeout"
            row.finished_at = row.updated_at = now
            self._event(session, row, "ingestion_source_upload_timeout")
        # Preserve final evidence for the old generation before replacing live execution fields.
        self._event(session, row, "ingestion_retry_requested")
        prior_attempt = session.get(IngestionAttemptRow, (row.id, row.attempt_no))
        prior_parent = prior_attempt.telemetry_parent if prior_attempt is not None else None
        prior_failure_code = row.failure_code
        row.attempt_no += 1
        if decision.reset_embedding_started:
            row.embedding_started = False
        row.resume_from = decision.resume_from
        row.status, row.stage = "queued", decision.resume_from
        row.failure_code = row.claim_token = row.lease_expires_at = row.heartbeat_at = None
        row.started_at = row.finished_at = None
        row.updated_at = now
        if source_proof is not None:
            row.source_verified, row.source_verified_at = True, source_proof.verified_at
        delay = 0.0
        if trigger == "automatic":
            ceiling = min(
                self.settings.ingestion_retry_max_seconds,
                self.settings.ingestion_retry_base_seconds * 2 ** (row.attempt_no - 2),
            )
            delay = random.SystemRandom().uniform(0, ceiling)
        row.next_attempt_at = now + timedelta(seconds=delay)
        if outbox is None:
            outbox = IngestionOutboxRow(job_id=row.id)
            session.add(outbox)
        outbox.state, outbox.attempt_no, outbox.attempts = "pending", row.attempt_no, 0
        outbox.next_publish_at = row.next_attempt_at
        outbox.last_error_code = outbox.lease_token = outbox.lease_expires_at = (
            outbox.published_at
        ) = None
        attempt = IngestionAttemptRow(
            job_id=row.id,
            attempt_no=row.attempt_no,
            trigger=trigger,
            requested_by=requested_by,
            status=row.status,
            stage=row.stage,
            resume_from=row.resume_from,
            next_attempt_at=row.next_attempt_at,
            created_at=now,
            artifact_snapshot={},
            telemetry_parent=capture_traceparent(),
            telemetry_link=prior_parent if validate_traceparent(prior_parent) else None,
        )
        session.add(attempt)
        # A revision may be recovered; the last ready series head remains untouched.
        revision = session.get(DocumentRevisionRow, row.revision_id, with_for_update=True)
        if revision is not None:
            revision.state = "pending"
        if decision.reset_embedding_started:
            self._event(
                session,
                row,
                "ingestion_precall_resource_rejection_verified"
                if prior_failure_code == "resource_admission_rejected"
                else "ingestion_precall_budget_failure_verified",
            )
        self._event(session, row, "ingestion_retry_scheduled")

    def schedule_safe_retry(self, job_id: UUID, expected_attempt_no: int) -> bool:
        try:
            with self._transaction() as session:
                row = session.get(IngestionJobRow, job_id)
                if row is None:
                    return False
                organization_id, principal_id, knowledge_base_id = (
                    row.organization_id,
                    row.principal_id,
                    row.knowledge_base_id,
                )
                self._admission_locks(session, organization_id)
                row = session.scalar(
                    select(IngestionJobRow)
                    .where(IngestionJobRow.id == job_id)
                    .with_for_update()
                    .execution_options(populate_existing=True)
                )
                if row is None:
                    return False
                with access_scope(
                    AccessContext(
                        principal_id=principal_id,
                        organization_id=organization_id,
                        knowledge_base_id=knowledge_base_id,
                    )
                ):
                    self._retry_locked(
                        session, row, expected_attempt_no, trigger="automatic", requested_by=None
                    )
                return True
        except APIError:
            return False

    def reserve_dispatch(self, limit: int = 20) -> list[OutboxDispatch]:
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError("Dispatch limit must be between 1 and 100")
        with self._transaction() as session:
            now = self._now(session)
            # Lock outbox rows only; claim always locks job before its outbox. Dispatcher
            # never requests a job lock and therefore cannot invert that lock order.
            rows = list(
                session.scalars(
                    select(IngestionOutboxRow)
                    .join(IngestionJobRow, IngestionJobRow.id == IngestionOutboxRow.job_id)
                    .where(
                        IngestionJobRow.status == "queued",
                        self._executable_lifecycle_clause(),
                        IngestionOutboxRow.attempt_no == IngestionJobRow.attempt_no,
                        IngestionOutboxRow.state.in_(("pending", "published")),
                        IngestionOutboxRow.next_publish_at <= now,
                        or_(
                            IngestionOutboxRow.lease_expires_at.is_(None),
                            IngestionOutboxRow.lease_expires_at <= now,
                        ),
                    )
                    .order_by(IngestionOutboxRow.next_publish_at, IngestionOutboxRow.job_id)
                    .limit(limit)
                    .with_for_update(skip_locked=True, of=IngestionOutboxRow)
                )
            )
            result = []
            for row in rows:
                row.lease_token = uuid4()
                row.lease_expires_at = now + timedelta(
                    seconds=self.settings.ingestion_lease_seconds
                )
                row.attempts += 1
                result.append(OutboxDispatch(row.job_id, row.lease_token, row.attempt_no))
            return result

    def _dispatch_ack(
        self,
        job_id: UUID,
        lease_token: UUID,
        code: str | None,
        expected_attempt_no: int = 1,
    ) -> None:
        with self._transaction() as session:
            row = session.get(IngestionOutboxRow, job_id, with_for_update=True)
            now = self._now(session)
            if (
                row is None
                or row.attempt_no != expected_attempt_no
                or row.state == "claimed"
                or row.lease_token != lease_token
                or (row.lease_expires_at is None or row.lease_expires_at <= now)
            ):
                return
            row.state = "published" if code is None else "pending"
            row.last_error_code = None if code is None else safe_error_code(code)
            if code is None:
                row.published_at = now
                delay = self.settings.ingestion_dispatch_interval_seconds
            else:
                delay = min(60, 2 ** min(row.attempts, 6))
            row.next_publish_at = now + timedelta(seconds=delay)
            row.lease_token = row.lease_expires_at = None

    def dispatch_succeeded(
        self, job_id: UUID, lease_token: UUID, *, expected_attempt_no: int = 1
    ) -> None:
        self._dispatch_ack(job_id, lease_token, None, expected_attempt_no)

    def dispatch_failed(
        self, job_id: UUID, lease_token: UUID, code: str, *, expected_attempt_no: int = 1
    ) -> None:
        self._dispatch_ack(job_id, lease_token, code, expected_attempt_no)
