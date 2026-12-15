"""Conservative readback proofs: uncertainty never authorizes a second paid call."""

from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from uuid import UUID

from pydantic import ValidationError
from sqlalchemy import func, select

from app.access.context import AccessContext, access_scope
from app.config import Settings
from app.database import (
    ChunkRow,
    ChunkSetRow,
    ContentRow,
    Database,
    DocumentRow,
    IngestionEmbeddingRow,
    KeywordIndexRow,
    ModelCallRow,
    VectorIndexRow,
)
from app.documents.chunk_models import ChunkData, ChunkPolicy, ChunkSourceSnapshot
from app.documents.chunking import ChunkEngine, chunk_set_identity, fingerprint
from app.documents.lifecycle import lifecycle_state
from app.documents.parse_worker import ParsingLimits, decode_result
from app.documents.storage import DocumentStorage, parsed_digest
from app.embeddings.contracts import EmbeddingProfile
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.keywords.opensearch import SCHEMA_SHA
from app.object_store import ObjectStoreError, S3ObjectStore
from app.vectors.models import index_identity, manifest_digest, unit_vector

# Safe *known* transport failures only. A 5xx classification alone proves nothing
# about a parser, permission, corrupted artifact, or the outcome of a paid call.
TRANSIENT_CODES = frozenset(
    {
        "ingestion_original_unavailable",
        "ingestion_database_unavailable",
        "storage_unavailable",
        "chunk_storage_unavailable",
        "vector_storage_unavailable",
        "vector_store_unavailable",
        "vector_write_unconfirmed",
        "vector_metadata_unavailable",
        "keyword_storage_unavailable",
        "keyword_store_unavailable",
        "keyword_partial_write",
        "keyword_metadata_unavailable",
        "resource_admission_rejected",
    }
)


@dataclass(frozen=True)
class RecoveryDecision:
    allowed: bool
    blocked_reason: str | None
    resume_from: str
    requires_source_verification: bool
    can_automatic_retry: bool
    current_attempt: int
    remaining_attempts: int
    reset_embedding_started: bool = False


@dataclass(frozen=True)
class SourceProof:
    """Server-created evidence from complete object bytes, never S3 metadata."""

    job_id: UUID
    attempt_no: int
    object_key: str
    source_sha256: str
    source_size_bytes: int
    row_updated_at: datetime
    verified_at: datetime

    def validate_for(self, row, now: datetime) -> bool:
        age = (now - self.verified_at).total_seconds()
        return (
            0 <= age <= 60
            and self.job_id == row.id
            and self.attempt_no == row.attempt_no
            and self.object_key == row.object_key
            and self.source_sha256 == row.source_sha256
            and self.source_size_bytes == row.source_size_bytes
            and self.row_updated_at == row.updated_at
        )

    matches = validate_for


class RecoveryPolicy:
    def __init__(self, database: Database, settings: Settings):
        self.database, self.settings = database, settings

    def _document(self, session, row):
        if row.result_document_id not in (None, row.target_document_id):
            raise APIError(409, "ingestion_artifact_mismatch", "任务目标文档绑定不一致。")
        document = DocumentStorage(self.database, None, None).validate_materialized(
            row.target_document_id,
            organization_id=row.organization_id,
            knowledge_base_id=row.knowledge_base_id,
            object_key=row.object_key,
            filename=row.filename,
            size_bytes=row.source_size_bytes,
            sha256=row.source_sha256,
            declared_content_type=row.declared_content_type,
            session=session,
        )
        if document is None and any(
            (
                row.result_document_id,
                row.chunk_set_id,
                row.vector_index_id,
                row.keyword_index_id,
                row.embedding_started,
                row.embedding_complete,
            )
        ):
            raise APIError(409, "ingestion_artifact_mismatch", "任务绑定的解析文档缺失。")
        return session.get(DocumentRow, document.id) if document else None

    def _chunks(self, session, row, document, policy):
        if document is None:
            return None
        identifier = chunk_set_identity(document.id, document.parsed_sha256, policy)
        if row.chunk_set_id not in (None, identifier):
            raise APIError(409, "ingestion_artifact_mismatch", "任务分块与冻结策略不一致。")
        version = session.get(ChunkSetRow, identifier)
        if version is None:
            if row.chunk_set_id or row.embedding_complete or row.vector_index_id:
                raise APIError(409, "chunk_set_incomplete", "任务绑定的分块缺失。")
            return None
        source = ChunkSourceSnapshot.model_validate(version.source_snapshot)
        parsed = decode_result(source.model_dump(mode="json"))
        content = session.get(ContentRow, document.id)
        if (
            version.document_id != document.id
            or version.input_sha256 != document.parsed_sha256
            or version.policy != policy.model_dump()
            or version.policy_sha256 != fingerprint(policy.model_dump())
            or source.document_id != document.id
            or source.original_sha256 != document.sha256
            or source.input_sha256 != document.parsed_sha256
            or source.format != document.format
            or source.parser != document.parser
            or source.text != content.text
            or parsed.text != content.text
            or parsed_digest(parsed) != document.parsed_sha256
        ):
            raise APIError(409, "chunk_source_mismatch", "分块完整来源与冻结文档不一致。")
        # Recompute local deterministic IDs and citations; a row count is not a
        # proof that the saved chunks are the intended immutable publication.
        expected, _ = ChunkEngine(
            policy,
            self.settings.chunk_max_chunks,
            self.settings.chunk_max_output_chars,
            self.settings.chunk_max_citations,
        ).build(identifier, source.sections, source.format)
        actual = session.scalars(
            select(ChunkRow).where(ChunkRow.chunk_set_id == identifier).order_by(ChunkRow.ordinal)
        ).all()
        if (
            not expected
            or version.chunk_count != len(expected)
            or len(actual) != len(expected)
            or [
                ChunkData.model_validate(item, from_attributes=True).model_dump() for item in actual
            ]
            != [item.model_dump() for item in expected]
        ):
            raise APIError(409, "chunk_set_incomplete", "分块标识、文本、序号或引用不完整。")
        return version

    def assess_locked(self, session, row) -> RecoveryDecision:
        """Pure PostgreSQL/CPU assessment; caller retains the existing row lock."""
        attempt = row.attempt_no
        remaining = max(0, self.settings.ingestion_max_attempts - attempt)
        decision = RecoveryDecision(False, None, "parsing", True, False, attempt, remaining)

        def blocked(code):
            return replace(decision, blocked_reason=code)

        generation, deleted = lifecycle_state(session, row.series_id)
        if row.failure_code == "document_deleted" or deleted:
            return blocked("document_deleted")
        admitted_generation = row.plan.get("lifecycle_generation", 0)
        if (
            row.failure_code == "document_lifecycle_changed"
            or type(admitted_generation) is not int
            or admitted_generation != generation
        ):
            return blocked("document_lifecycle_changed")
        now = session.scalar(select(func.clock_timestamp()))
        expired_running = row.status == "running" and (
            row.lease_expires_at is None or row.lease_expires_at <= now
        )
        stale_upload = row.status == "uploading" and (
            (now - row.created_at).total_seconds()
            >= self.settings.ingestion_source_upload_timeout_seconds
        )
        if (
            row.status not in {"failed", "needs_review"}
            and not expired_running
            and not stale_upload
        ):
            return blocked("ingestion_recovery_state_conflict")
        if remaining <= 0:
            return blocked("ingestion_attempts_exhausted")
        expected_key = (
            f"organizations/{row.organization_id}/knowledge-bases/{row.knowledge_base_id}/"
            f"documents/{row.target_document_id}/original"
        )
        if (
            row.object_key != expected_key
            or not 0 < row.source_size_bytes <= self.settings.max_upload_bytes
        ):
            return blocked("ingestion_source_invalid")
        try:
            policy = ChunkPolicy.model_validate(row.plan["chunk_policy"])
            profile = EmbeddingProfile.model_validate(row.plan["embedding_profile"])
            frozen_limit = Decimal(row.plan["job_budget_cny"])
            if not frozen_limit.is_finite() or frozen_limit <= 0:
                return blocked("ingestion_plan_invalid")
            if (
                row.plan.get("schema") != "ingestion-v1"
                or row.plan.get("parse_limits")
                != asdict(ParsingLimits.from_settings(self.settings))
                or profile
                != make_profile(self.settings.model_api_host, self.settings.embedding_dimensions)
                or self.settings.embedding_model != "text-embedding-v4"
                or self.settings.embedding_dimensions != 1024
                or row.plan.get("keyword_schema_sha256") != SCHEMA_SHA
                or row.plan.get("keyword_enabled") is not True
                or not all(
                    (
                        self.settings.storage_enabled,
                        self.settings.vector_enabled,
                        self.settings.keyword_enabled,
                    )
                )
            ):
                return blocked("ingestion_plan_changed")
            calls = list(session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == row.id)))
            partial = session.scalar(
                select(IngestionEmbeddingRow.key)
                .where(IngestionEmbeddingRow.job_id == row.id)
                .limit(1)
            )
            known_pre_call_rejection = (
                row.status == "failed"
                and row.failure_code in {"budget_exceeded", "resource_admission_rejected"}
                and row.finished_at is not None
                and not calls
                and partial is None
            )
            if (
                row.embedding_started
                and not row.embedding_complete
                and not known_pre_call_rejection
            ):
                return blocked("ingestion_embedding_uncertain")
            if not row.embedding_complete and (calls or partial is not None):
                return blocked("ingestion_embedding_uncertain")
            if not row.embedding_complete:
                used = sum(call.amount_micro_cny for call in calls)
                if (
                    Decimal(used)
                    >= min(frozen_limit, self.settings.model_job_budget_cny) * 1_000_000
                ):
                    return blocked("budget_exceeded")
            document = self._document(session, row)
            version = self._chunks(session, row, document, policy)
            resume = (
                "parsing" if document is None else "chunking" if version is None else "embedding"
            )
            if row.embedding_complete:
                from app.ingestion.repository import JobRepository

                embeddings = JobRepository(self.database, self.settings).validate_checkpoint_locked(
                    session, row
                )
                resume = "vector_indexing"
                if row.vector_index_id:
                    chunks = session.scalars(
                        select(ChunkRow)
                        .where(ChunkRow.chunk_set_id == version.id)
                        .order_by(ChunkRow.ordinal)
                    ).all()
                    by_key = {item.key: item for item in embeddings}
                    canonical = [
                        {
                            "chunk_id": str(chunk.id),
                            "text_sha256": chunk.sha256,
                            "vector": unit_vector(by_key[str(chunk.id)].vector, profile.dimensions),
                        }
                        for chunk in chunks
                    ]
                    manifest = manifest_digest(document.id, version.id, profile, canonical)
                    vector = session.get(VectorIndexRow, row.vector_index_id)
                    if (
                        vector is None
                        or vector.chunk_set_id != version.id
                        or vector.profile != profile.model_dump()
                        or vector.profile_sha256 != profile.fingerprint
                        or vector.manifest_sha256 != manifest
                        or vector.point_count != len(canonical)
                        or vector.id != index_identity(version.id, profile.fingerprint, manifest)
                    ):
                        return blocked("ingestion_artifact_mismatch")
                    if vector.state == "ready":
                        resume = "keyword_indexing"
                if row.keyword_index_id:
                    keyword = session.get(KeywordIndexRow, row.keyword_index_id)
                    if (
                        keyword is None
                        or keyword.vector_index_id != row.vector_index_id
                        or keyword.schema_sha256 != SCHEMA_SHA
                    ):
                        return blocked("ingestion_artifact_mismatch")
            elif row.vector_index_id or row.keyword_index_id:
                return blocked("ingestion_artifact_mismatch")
            return replace(
                decision,
                allowed=True,
                resume_from=resume,
                can_automatic_retry=(
                    row.failure_code in TRANSIENT_CODES
                    and row.status == "failed"
                    and (
                        not row.embedding_started
                        or row.embedding_complete
                        or known_pre_call_rejection
                    )
                ),
                reset_embedding_started=known_pre_call_rejection and row.embedding_started,
            )
        except APIError as exc:
            return blocked(exc.code)
        except (KeyError, TypeError, ValueError, ValidationError, InvalidOperation):
            return blocked("ingestion_artifact_mismatch")


class RecoveryService:
    def __init__(self, database: Database, settings: Settings, objects=None):
        self.database, self.settings, self.objects = database, settings, objects

    def probe_source(self, job_id: UUID, *, internal: bool = False) -> SourceProof:
        """Release PG transaction before reading bytes, then return a frozen proof."""
        from app.ingestion.repository import JobRepository

        repository = JobRepository(self.database, self.settings)
        if internal:
            snapshot = repository.load_internal(job_id)
            if snapshot is None:
                raise repository._missing()
            with access_scope(
                AccessContext(
                    snapshot.principal_id,
                    snapshot.organization_id,
                    knowledge_base_id=snapshot.knowledge_base_id,
                )
            ):
                return self.probe_source(job_id)
        with repository._transaction() as session:
            row = repository._scoped(session, job_id, write=True)
            repository._actor_write(session, row)
            repository._require_active_series(session, row)
            repository._expire(session, row, repository._now(session))
            expected_key = (
                f"organizations/{row.organization_id}/knowledge-bases/{row.knowledge_base_id}/"
                f"documents/{row.target_document_id}/original"
            )
            if row.object_key != expected_key or not (
                0 < row.source_size_bytes <= self.settings.max_upload_bytes
            ):
                raise APIError(409, "ingestion_source_invalid", "原文件位置或大小无效。")
            values = {
                "job_id": row.id,
                "attempt_no": row.attempt_no,
                "object_key": row.object_key,
                "source_sha256": row.source_sha256,
                "source_size_bytes": row.source_size_bytes,
                "row_updated_at": row.updated_at,
            }
        objects = self.objects or S3ObjectStore(self.settings)
        try:
            content = objects.read(values["object_key"], values["source_size_bytes"])
        except ObjectStoreError as exc:
            code = "original_missing" if exc.missing else "ingestion_original_unavailable"
            raise APIError(
                409 if exc.missing else 503, code, "原文件尚未通过完整字节核验。"
            ) from exc
        finally:
            if self.objects is None:
                objects.close()
        if (
            len(content) != values["source_size_bytes"]
            or sha256(content).hexdigest() != values["source_sha256"]
        ):
            raise APIError(409, "original_integrity_error", "原文件大小或摘要与任务不一致。")
        return SourceProof(**values, verified_at=datetime.now(UTC))

    def assess(self, job_id: UUID) -> RecoveryDecision:
        from app.ingestion.repository import JobRepository

        repository = JobRepository(self.database, self.settings)
        with repository._transaction() as session:
            row = repository._scoped(session, job_id, write=True)
            repository._actor_write(session, row)
            repository._expire(session, row, repository._now(session))
            decision = RecoveryPolicy(self.database, self.settings).assess_locked(session, row)
        if not decision.allowed:
            return decision
        try:
            proof = self.probe_source(job_id)
        except APIError as exc:
            return replace(
                decision, allowed=False, blocked_reason=exc.code, can_automatic_retry=False
            )
        with repository._transaction() as session:
            row = repository._scoped(session, job_id, write=True)
            repository._actor_write(session, row)
            repository._expire(session, row, repository._now(session))
            decision = RecoveryPolicy(self.database, self.settings).assess_locked(session, row)
            if not proof.validate_for(row, repository._now(session)):
                return replace(
                    decision,
                    allowed=False,
                    blocked_reason="ingestion_recovery_state_conflict",
                    can_automatic_retry=False,
                )
        return replace(decision, requires_source_verification=False)
