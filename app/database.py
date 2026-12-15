"""PostgreSQL models and bounded connection pool. Schema changes use Alembic."""

from datetime import datetime
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    create_engine,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

if TYPE_CHECKING:
    from app.access.context import AccessContext
    from app.config import Settings


class Base(DeclarativeBase):
    pass


class OrganizationRow(Base):
    __tablename__ = "organizations"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class PrincipalRow(Base):
    __tablename__ = "principals"
    __table_args__ = (
        UniqueConstraint("external_issuer", "external_subject", name="uq_principal_external"),
        CheckConstraint(
            "(external_issuer IS NULL) = (external_subject IS NULL)",
            name="principal_external_pair",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    display_name: Mapped[str] = mapped_column(String(200))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)
    external_issuer: Mapped[str | None] = mapped_column(Text)
    external_subject: Mapped[str | None] = mapped_column(Text)


class OrganizationMembershipRow(Base):
    __tablename__ = "organization_memberships"
    __table_args__ = (
        CheckConstraint("role IN ('admin', 'member')", name="organization_membership_role"),
    )

    organization_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id"), primary_key=True
    )
    principal_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("principals.id"), primary_key=True)
    role: Mapped[str] = mapped_column(String(20))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)


class KnowledgeBaseRow(Base):
    __tablename__ = "knowledge_bases"
    __table_args__ = (
        UniqueConstraint("organization_id", "id", name="uq_knowledge_base_organization_id"),
        Index("ix_knowledge_bases_organization", "organization_id", "id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("organizations.id"))
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class KnowledgeBaseMembershipRow(Base):
    __tablename__ = "knowledge_base_memberships"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_kb_membership_knowledge_base",
        ),
        ForeignKeyConstraint(
            ["organization_id", "principal_id"],
            ["organization_memberships.organization_id", "organization_memberships.principal_id"],
            name="fk_kb_membership_organization_member",
        ),
        CheckConstraint("role IN ('editor', 'reader')", name="knowledge_base_membership_role"),
        Index("ix_kb_memberships_principal_organization", "principal_id", "organization_id"),
    )

    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    principal_id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    role: Mapped[str] = mapped_column(String(20))
    active: Mapped[bool] = mapped_column(Boolean, nullable=False)


class DocumentRow(Base):
    __tablename__ = "documents"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_document_knowledge_base",
        ),
        Index(
            "ix_documents_organization_knowledge_base_created",
            "organization_id",
            "knowledge_base_id",
            "created_at",
            "id",
        ),
        CheckConstraint("status IN ('uploading', 'parsed', 'failed')", name="document_status"),
        CheckConstraint(
            "size_bytes > 0 AND char_count > 0 AND section_count > 0", name="document_sizes"
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid, nullable=False)
    filename: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))
    object_key: Mapped[str] = mapped_column(Text, unique=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64), index=True)
    parsed_sha256: Mapped[str] = mapped_column(String(64))
    declared_content_type: Mapped[str | None] = mapped_column(Text)
    format: Mapped[str] = mapped_column(String(80))
    parser: Mapped[str] = mapped_column(String(120))
    char_count: Mapped[int] = mapped_column(BigInteger)
    section_count: Mapped[int] = mapped_column(BigInteger)
    failure_code: Mapped[str | None] = mapped_column(String(80))
    warnings: Mapped[list[dict]] = mapped_column(JSONB, server_default="[]")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ContentRow(Base):
    __tablename__ = "document_contents"

    document_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True
    )
    text: Mapped[str] = mapped_column(Text)
    sections: Mapped[list[dict]] = mapped_column(JSONB)


class ChunkSetRow(Base):
    __tablename__ = "chunk_sets"
    __table_args__ = (
        UniqueConstraint(
            "document_id", "input_sha256", "policy_sha256", name="uq_chunk_set_input_policy"
        ),
        CheckConstraint("chunk_count > 0", name="chunk_set_nonempty"),
        Index("ix_chunk_sets_document_created", "document_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    document_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("documents.id", ondelete="CASCADE"))
    input_sha256: Mapped[str] = mapped_column(String(64))
    policy_sha256: Mapped[str] = mapped_column(String(64))
    policy: Mapped[dict] = mapped_column(JSONB)
    chunk_count: Mapped[int] = mapped_column(BigInteger)
    warnings: Mapped[list[dict]] = mapped_column(JSONB)
    parse_warnings: Mapped[list[dict]] = mapped_column(JSONB)
    source_snapshot: Mapped[dict] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ChunkRow(Base):
    __tablename__ = "document_chunks"
    __table_args__ = (
        UniqueConstraint("chunk_set_id", "ordinal", name="uq_chunk_set_ordinal"),
        CheckConstraint("ordinal > 0 AND char_count > 0", name="chunk_positive_counts"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    chunk_set_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("chunk_sets.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int] = mapped_column(BigInteger)
    text: Mapped[str] = mapped_column(Text)
    body_text: Mapped[str] = mapped_column(Text)
    context_text: Mapped[str] = mapped_column(Text)
    char_count: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    citations: Mapped[list[dict]] = mapped_column(JSONB)


class ModelCallRow(Base):
    __tablename__ = "model_calls"
    __table_args__ = (
        CheckConstraint("amount_micro_cny >= 0", name="model_call_nonnegative_cost"),
        CheckConstraint(
            "status IN ('reserved', 'succeeded', 'uncertain')", name="model_call_status"
        ),
        Index("ix_model_calls_month", "budget_month"),
        Index("ix_model_calls_job", "job_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    job_id: Mapped[UUID] = mapped_column(Uuid)
    budget_month: Mapped[str] = mapped_column(String(7))
    model: Mapped[str] = mapped_column(String(200))
    operation: Mapped[str] = mapped_column(String(40))
    profile_sha256: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(20))
    amount_micro_cny: Mapped[int] = mapped_column(BigInteger)
    reserved_tokens: Mapped[int] = mapped_column(BigInteger)
    reported_tokens: Mapped[int | None] = mapped_column(BigInteger)
    details: Mapped[dict] = mapped_column(JSONB, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class KeywordIndexRow(Base):
    __tablename__ = "keyword_indexes"
    __table_args__ = (
        CheckConstraint("state IN ('building','ready','failed')", name="keyword_index_state"),
        CheckConstraint("point_count > 0", name="keyword_index_nonempty"),
        Index("ix_keyword_vector_index", "vector_index_id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    vector_index_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("vector_indexes.id", ondelete="CASCADE")
    )
    schema_sha256: Mapped[str] = mapped_column(String(64))
    manifest_sha256: Mapped[str] = mapped_column(String(64))
    index_name: Mapped[str] = mapped_column(String(200))
    state: Mapped[str] = mapped_column(String(20))
    point_count: Mapped[int] = mapped_column(BigInteger)
    failure_code: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class VectorIndexRow(Base):
    __tablename__ = "vector_indexes"
    __table_args__ = (
        CheckConstraint("state IN ('building', 'ready', 'failed')", name="vector_index_state"),
        CheckConstraint("point_count > 0", name="vector_index_nonempty"),
        UniqueConstraint(
            "chunk_set_id", "profile_sha256", "manifest_sha256", name="uq_vector_manifest"
        ),
        Index("ix_vector_indexes_chunk_set", "chunk_set_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    chunk_set_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("chunk_sets.id", ondelete="CASCADE")
    )
    profile: Mapped[dict] = mapped_column(JSONB)
    profile_sha256: Mapped[str] = mapped_column(String(64))
    manifest_sha256: Mapped[str] = mapped_column(String(64))
    collection: Mapped[str] = mapped_column(String(150))
    state: Mapped[str] = mapped_column(String(20))
    point_count: Mapped[int] = mapped_column(BigInteger)
    failure_code: Mapped[str | None] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class VectorPointRow(Base):
    __tablename__ = "vector_points"
    __table_args__ = (
        UniqueConstraint("index_id", "chunk_id", name="uq_vector_index_chunk"),
        UniqueConstraint("index_id", "ordinal", name="uq_vector_index_ordinal"),
        CheckConstraint("ordinal > 0", name="vector_point_ordinal"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    index_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("vector_indexes.id", ondelete="CASCADE")
    )
    chunk_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("document_chunks.id", ondelete="CASCADE")
    )
    ordinal: Mapped[int] = mapped_column(BigInteger)
    text_sha256: Mapped[str] = mapped_column(String(64))
    vector: Mapped[list[float]] = mapped_column(JSONB)


class DocumentSeriesRow(Base):
    __tablename__ = "document_series"
    __table_args__ = (
        UniqueConstraint("organization_id", "knowledge_base_id", "id", name="uq_series_scope"),
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_series_knowledge_base",
        ),
        ForeignKeyConstraint(
            ["id", "current_revision_id", "current_revision_no"],
            [
                "document_revisions.series_id",
                "document_revisions.id",
                "document_revisions.revision_no",
            ],
            name="fk_series_current_revision",
            use_alter=True,
        ),
        CheckConstraint(
            "latest_revision_no >= current_revision_no AND current_revision_no >= 0",
            name="series_revision_numbers",
        ),
        CheckConstraint(
            "(current_revision_id IS NULL) = (current_revision_no = 0)",
            name="series_head_pair",
        ),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid)
    name: Mapped[str] = mapped_column(Text)
    latest_revision_no: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    current_revision_id: Mapped[UUID | None] = mapped_column(Uuid)
    current_revision_no: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentRevisionRow(Base):
    __tablename__ = "document_revisions"
    __table_args__ = (
        UniqueConstraint("series_id", "revision_no", name="uq_revision_series_number"),
        UniqueConstraint("series_id", "id", "revision_no", name="uq_revision_head_identity"),
        UniqueConstraint(
            "organization_id",
            "knowledge_base_id",
            "series_id",
            "id",
            "revision_no",
            name="uq_revision_job_identity",
        ),
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id"],
            [
                "document_series.organization_id",
                "document_series.knowledge_base_id",
                "document_series.id",
            ],
            name="fk_revision_series_scope",
        ),
        CheckConstraint("revision_no > 0 AND size_bytes > 0", name="revision_positive_counts"),
        CheckConstraint("id = target_document_id", name="revision_target_identity"),
        CheckConstraint(
            "state IN ('pending','ready','failed','needs_review','legacy_ready')",
            name="revision_state",
        ),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    series_id: Mapped[UUID] = mapped_column(Uuid)
    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid)
    revision_no: Mapped[int] = mapped_column(Integer)
    target_document_id: Mapped[UUID] = mapped_column(Uuid, unique=True)
    result_document_id: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("documents.id"))
    job_id: Mapped[UUID | None] = mapped_column(
        Uuid,
        ForeignKey(
            "ingestion_jobs.id", ondelete="SET NULL", use_alter=True, name="fk_revision_job"
        ),
        unique=True,
    )
    state: Mapped[str] = mapped_column(String(20))
    source_sha256: Mapped[str] = mapped_column(String(64))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    filename: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class DocumentLifecycleRow(Base):
    """An absent row denotes an active pre-lifecycle series at generation zero."""

    __tablename__ = "document_lifecycles"
    __table_args__ = (
        CheckConstraint("generation >= 1", name="document_lifecycle_generation"),
        CheckConstraint(
            "(deleted_at IS NULL) = (deleted_by IS NULL)", name="document_lifecycle_deleted_pair"
        ),
    )
    series_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("document_series.id"), primary_key=True
    )
    generation: Mapped[int] = mapped_column(Integer)
    deleted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    deleted_by: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("principals.id"))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DocumentMaintenanceRow(Base):
    __tablename__ = "document_maintenance_jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id"],
            [
                "document_series.organization_id",
                "document_series.knowledge_base_id",
                "document_series.id",
            ],
            name="fk_document_maintenance_series_scope",
        ),
        CheckConstraint("kind IN ('check','repair','cleanup','restore')", name="maintenance_kind"),
        CheckConstraint(
            "status IN ('queued','running','succeeded','failed','needs_review','superseded')",
            name="maintenance_status",
        ),
        CheckConstraint(
            "expected_generation >= 0 AND attempts >= 0", name="maintenance_nonnegative_counts"
        ),
        CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)", name="maintenance_lease_pair"
        ),
        CheckConstraint(
            "(status = 'running') = (lease_token IS NOT NULL)", name="maintenance_running_lease"
        ),
        Index("ix_document_maintenance_due", "status", "next_at", "id"),
        Index("ix_document_maintenance_series", "series_id", "created_at", "id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid)
    series_id: Mapped[UUID] = mapped_column(Uuid)
    requested_by: Mapped[UUID] = mapped_column(Uuid, ForeignKey("principals.id"))
    kind: Mapped[str] = mapped_column(String(20))
    expected_generation: Mapped[int] = mapped_column(Integer)
    status: Mapped[str] = mapped_column(String(20), default="queued", server_default="queued")
    lease_token: Mapped[UUID | None] = mapped_column(Uuid)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    next_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    error_code: Mapped[str | None] = mapped_column(String(80))
    result: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Private execution correlation; intentionally absent from response/result models.
    telemetry_parent: Mapped[str | None] = mapped_column(String(55))
    telemetry_link: Mapped[str | None] = mapped_column(String(55))


class DocumentLifecycleEventRow(Base):
    """Append-only evidence; PostgreSQL also rejects event UPDATE and DELETE."""

    __tablename__ = "document_lifecycle_events"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id"],
            [
                "document_series.organization_id",
                "document_series.knowledge_base_id",
                "document_series.id",
            ],
            name="fk_document_lifecycle_event_series_scope",
        ),
        CheckConstraint("generation >= 0", name="lifecycle_event_generation"),
        Index("ix_document_lifecycle_event_series", "series_id", "created_at", "id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid)
    series_id: Mapped[UUID] = mapped_column(Uuid)
    principal_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("principals.id"))
    generation: Mapped[int] = mapped_column(Integer)
    event_type: Mapped[str] = mapped_column(String(40))
    maintenance_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("document_maintenance_jobs.id")
    )
    details: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class IngestionJobRow(Base):
    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_ingestion_job_knowledge_base",
        ),
        ForeignKeyConstraint(
            ["organization_id", "principal_id"],
            ["organization_memberships.organization_id", "organization_memberships.principal_id"],
            name="fk_ingestion_job_actor",
        ),
        ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id", "revision_id", "revision_no"],
            [
                "document_revisions.organization_id",
                "document_revisions.knowledge_base_id",
                "document_revisions.series_id",
                "document_revisions.id",
                "document_revisions.revision_no",
            ],
            name="fk_ingestion_job_revision_scope",
        ),
        CheckConstraint(
            "attempt_no > 0 AND revision_no > 0", name="ingestion_positive_generations"
        ),
        CheckConstraint("revision_id = target_document_id", name="ingestion_revision_target"),
        CheckConstraint(
            "status IN ('uploading','queued','running','succeeded','failed','needs_review')",
            name="ingestion_job_status",
        ),
        CheckConstraint(
            "stage IN ('source_upload','accepted','parsing','persisting','chunking','embedding',"
            "'vector_indexing','keyword_indexing','complete')",
            name="ingestion_job_stage",
        ),
        CheckConstraint("source_size_bytes > 0", name="ingestion_job_source_size"),
        CheckConstraint(
            "NOT embedding_complete OR embedding_started", name="ingestion_embedding_state"
        ),
        Index("ix_ingestion_jobs_scope", "organization_id", "knowledge_base_id", "id"),
        Index("ix_ingestion_jobs_pending", "status", "organization_id"),
    )
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    organization_id: Mapped[UUID] = mapped_column(Uuid)
    knowledge_base_id: Mapped[UUID] = mapped_column(Uuid)
    principal_id: Mapped[UUID] = mapped_column(Uuid)
    target_document_id: Mapped[UUID] = mapped_column(Uuid, unique=True)
    result_document_id: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("documents.id"))
    filename: Mapped[str] = mapped_column(Text)
    object_key: Mapped[str] = mapped_column(Text, unique=True)
    source_size_bytes: Mapped[int] = mapped_column(BigInteger)
    source_sha256: Mapped[str] = mapped_column(String(64))
    declared_content_type: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20))
    stage: Mapped[str] = mapped_column(String(30))
    plan: Mapped[dict] = mapped_column(JSONB)
    chunk_set_id: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("chunk_sets.id"))
    vector_index_id: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("vector_indexes.id"))
    keyword_index_id: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("keyword_indexes.id"))
    failure_code: Mapped[str | None] = mapped_column(String(80))
    claim_token: Mapped[UUID | None] = mapped_column(Uuid)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    embedding_started: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    embedding_complete: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempt_no: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    series_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("document_series.id"))
    revision_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("document_revisions.id"))
    revision_no: Mapped[int] = mapped_column(Integer, default=1, server_default="1")
    source_verified: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    source_verified_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    resume_from: Mapped[str] = mapped_column(
        String(30), default="parsing", server_default="parsing"
    )
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class IngestionOutboxRow(Base):
    __tablename__ = "ingestion_outbox"
    __table_args__ = (
        CheckConstraint(
            "state IN ('pending','published','claimed')", name="ingestion_outbox_state"
        ),
        CheckConstraint("attempts >= 0", name="ingestion_outbox_attempts"),
        Index("ix_ingestion_outbox_dispatch", "state", "next_publish_at"),
    )
    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("ingestion_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    state: Mapped[str] = mapped_column(String(20))
    attempts: Mapped[int] = mapped_column(BigInteger, default=0, server_default="0")
    next_publish_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    last_error_code: Mapped[str | None] = mapped_column(String(80))
    lease_token: Mapped[UUID | None] = mapped_column(Uuid)
    lease_expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    attempt_no: Mapped[int] = mapped_column(Integer, default=1, server_default="1")


class IngestionJobEventRow(Base):
    __tablename__ = "ingestion_job_events"
    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("ingestion_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    sequence: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    stage: Mapped[str] = mapped_column(String(30))
    status: Mapped[str] = mapped_column(String(20))
    event_code: Mapped[str] = mapped_column(String(80))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    attempt_no: Mapped[int] = mapped_column(Integer, default=1, server_default="1")


class IngestionAttemptRow(Base):
    __tablename__ = "ingestion_attempts"
    __table_args__ = (
        CheckConstraint("attempt_no > 0", name="ingestion_attempt_positive"),
        CheckConstraint(
            "trigger IN ('initial','manual','automatic')", name="ingestion_attempt_trigger"
        ),
    )
    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("ingestion_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    attempt_no: Mapped[int] = mapped_column(Integer, primary_key=True)
    trigger: Mapped[str] = mapped_column(String(20))
    requested_by: Mapped[UUID | None] = mapped_column(Uuid, ForeignKey("principals.id"))
    status: Mapped[str] = mapped_column(String(20))
    stage: Mapped[str] = mapped_column(String(30))
    failure_code: Mapped[str | None] = mapped_column(String(80))
    resume_from: Mapped[str] = mapped_column(String(30))
    next_attempt_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    claim_token: Mapped[UUID | None] = mapped_column(Uuid)
    artifact_snapshot: Mapped[dict] = mapped_column(JSONB, default=dict, server_default="{}")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Per-attempt correlation never rewrites closed history or artifact snapshots.
    telemetry_parent: Mapped[str | None] = mapped_column(String(55))
    telemetry_link: Mapped[str | None] = mapped_column(String(55))


class IngestionIdempotencyRow(Base):
    __tablename__ = "ingestion_idempotency"
    __table_args__ = (
        CheckConstraint(
            "operation IN ('ingestion_create','ingestion_revision','ingestion_retry')",
            name="ingestion_idempotency_operation",
        ),
    )
    organization_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("organizations.id"), primary_key=True
    )
    principal_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("principals.id"), primary_key=True)
    operation: Mapped[str] = mapped_column(String(30), primary_key=True)
    key_hash: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_sha256: Mapped[str] = mapped_column(String(64))
    job_id: Mapped[UUID] = mapped_column(Uuid, ForeignKey("ingestion_jobs.id", ondelete="CASCADE"))
    attempt_no: Mapped[int] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class IngestionEmbeddingRow(Base):
    __tablename__ = "ingestion_embeddings"
    job_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("ingestion_jobs.id", ondelete="CASCADE"), primary_key=True
    )
    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    text_sha256: Mapped[str] = mapped_column(String(64))
    vector: Mapped[list[float]] = mapped_column(JSONB)


class Database:
    def __init__(
        self,
        url: str,
        engine: Engine | None = None,
        *,
        access_context: "AccessContext | None" = None,
    ) -> None:
        # A fixed scope is available only to explicit trusted CLI/test construction.
        # HTTP databases remain unbound; their scope must come from the request context.
        self.access_context = access_context
        self.engine = (
            engine
            if engine is not None
            else create_engine(
                url,
                pool_size=5,
                max_overflow=5,
                pool_timeout=5,
                pool_pre_ping=True,
                connect_args={"connect_timeout": 5},
            )
        )
        self.sessions = sessionmaker(self.engine, expire_on_commit=False)

    @classmethod
    def for_local_cli(cls, settings: "Settings", engine: Engine | None = None) -> "Database":
        from app.access.context import AccessContext

        if settings.access_mode != "local":
            raise ValueError("本地 CLI 固定主体仅允许在显式 local 模式使用。")
        scope = AccessContext(
            principal_id=UUID(str(settings.local_actor_id)),
            organization_id=UUID(str(settings.local_organization_id)),
            default_knowledge_base_id=UUID(str(settings.local_knowledge_base_id)),
        )
        return cls(settings.database_url.get_secret_value(), engine=engine, access_context=scope)

    def check(self) -> None:
        with self.sessions() as session:
            session.execute(select(DocumentRow.id).limit(1))
            session.execute(select(ChunkSetRow.id).limit(1))

    def close(self) -> None:
        self.engine.dispose()
