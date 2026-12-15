"""Durable ingestion sources, fenced execution, transactional outbox and checkpoints."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0010_ingestion_jobs"
down_revision = "0009_knowledge_scopes"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_base_id", sa.Uuid(), nullable=False),
        sa.Column("principal_id", sa.Uuid(), nullable=False),
        sa.Column("target_document_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("result_document_id", sa.Uuid(), sa.ForeignKey("documents.id")),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("object_key", sa.Text(), nullable=False, unique=True),
        sa.Column("source_size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("source_sha256", sa.String(64), nullable=False),
        sa.Column("declared_content_type", sa.Text()),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("stage", sa.String(30), nullable=False),
        sa.Column("plan", JSONB(), nullable=False),
        sa.Column("chunk_set_id", sa.Uuid(), sa.ForeignKey("chunk_sets.id")),
        sa.Column("vector_index_id", sa.Uuid(), sa.ForeignKey("vector_indexes.id")),
        sa.Column("keyword_index_id", sa.Uuid(), sa.ForeignKey("keyword_indexes.id")),
        sa.Column("failure_code", sa.String(80)),
        sa.Column("claim_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True)),
        sa.Column("embedding_started", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column("embedding_complete", sa.Boolean(), nullable=False, server_default="false"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_ingestion_job_knowledge_base",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id", "principal_id"],
            ["organization_memberships.organization_id", "organization_memberships.principal_id"],
            name="fk_ingestion_job_actor",
        ),
        sa.CheckConstraint(
            "status IN ('uploading','queued','running','succeeded','failed','needs_review')",
            name="ingestion_job_status",
        ),
        sa.CheckConstraint(
            "stage IN ('source_upload','accepted','parsing','persisting','chunking','embedding',"
            "'vector_indexing','keyword_indexing','complete')",
            name="ingestion_job_stage",
        ),
        sa.CheckConstraint("source_size_bytes > 0", name="ingestion_job_source_size"),
        sa.CheckConstraint(
            "NOT embedding_complete OR embedding_started", name="ingestion_embedding_state"
        ),
    )
    op.create_index(
        "ix_ingestion_jobs_scope", "ingestion_jobs", ["organization_id", "knowledge_base_id", "id"]
    )
    op.create_index("ix_ingestion_jobs_pending", "ingestion_jobs", ["status", "organization_id"])
    op.create_table(
        "ingestion_outbox",
        sa.Column(
            "job_id",
            sa.Uuid(),
            sa.ForeignKey("ingestion_jobs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("attempts", sa.BigInteger(), nullable=False, server_default="0"),
        sa.Column("next_publish_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_error_code", sa.String(80)),
        sa.Column("lease_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint(
            "state IN ('pending','published','claimed')", name="ingestion_outbox_state"
        ),
        sa.CheckConstraint("attempts >= 0", name="ingestion_outbox_attempts"),
    )
    op.create_index(
        "ix_ingestion_outbox_dispatch", "ingestion_outbox", ["state", "next_publish_at"]
    )
    op.create_table(
        "ingestion_job_events",
        sa.Column(
            "job_id",
            sa.Uuid(),
            sa.ForeignKey("ingestion_jobs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("sequence", sa.BigInteger(), primary_key=True),
        sa.Column("stage", sa.String(30), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("event_code", sa.String(80), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
    )
    op.create_table(
        "ingestion_embeddings",
        sa.Column(
            "job_id",
            sa.Uuid(),
            sa.ForeignKey("ingestion_jobs.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("key", sa.String(200), primary_key=True),
        sa.Column("text_sha256", sa.String(64), nullable=False),
        sa.Column("vector", JSONB(), nullable=False),
    )


def downgrade():
    # A rollback must never silently destroy accepted sources or audit evidence.
    if op.get_bind().scalar(sa.text("SELECT EXISTS (SELECT 1 FROM ingestion_jobs)")):
        raise RuntimeError("Cannot downgrade while durable ingestion jobs exist")
    op.drop_table("ingestion_embeddings")
    op.drop_table("ingestion_job_events")
    op.drop_table("ingestion_outbox")
    op.drop_table("ingestion_jobs")
