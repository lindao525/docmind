"""Durable all-revision tombstones, native maintenance leases and append-only audit."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0013_document_lifecycle"
down_revision = "0012_attempt_source_audit"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "document_lifecycles",
        sa.Column("series_id", sa.Uuid(), sa.ForeignKey("document_series.id"), primary_key=True),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("deleted_at", sa.DateTime(timezone=True)),
        sa.Column("deleted_by", sa.Uuid(), sa.ForeignKey("principals.id")),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.CheckConstraint("generation >= 1", name="document_lifecycle_generation"),
        sa.CheckConstraint(
            "(deleted_at IS NULL) = (deleted_by IS NULL)", name="document_lifecycle_deleted_pair"
        ),
    )
    op.create_table(
        "document_maintenance_jobs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_base_id", sa.Uuid(), nullable=False),
        sa.Column("series_id", sa.Uuid(), nullable=False),
        sa.Column("requested_by", sa.Uuid(), sa.ForeignKey("principals.id"), nullable=False),
        sa.Column("kind", sa.String(20), nullable=False),
        sa.Column("expected_generation", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False, server_default="queued"),
        sa.Column("lease_token", sa.Uuid()),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("attempts", sa.Integer(), nullable=False, server_default="0"),
        sa.Column(
            "next_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("error_code", sa.String(80)),
        sa.Column("result", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id"],
            [
                "document_series.organization_id",
                "document_series.knowledge_base_id",
                "document_series.id",
            ],
            name="fk_document_maintenance_series_scope",
        ),
        sa.CheckConstraint(
            "kind IN ('check','repair','cleanup','restore')", name="maintenance_kind"
        ),
        sa.CheckConstraint(
            "status IN ('queued','running','succeeded','failed','needs_review','superseded')",
            name="maintenance_status",
        ),
        sa.CheckConstraint(
            "expected_generation >= 0 AND attempts >= 0", name="maintenance_nonnegative_counts"
        ),
        sa.CheckConstraint(
            "(lease_token IS NULL) = (lease_expires_at IS NULL)", name="maintenance_lease_pair"
        ),
        sa.CheckConstraint(
            "(status = 'running') = (lease_token IS NOT NULL)", name="maintenance_running_lease"
        ),
    )
    op.create_index(
        "ix_document_maintenance_due", "document_maintenance_jobs", ["status", "next_at", "id"]
    )
    op.create_index(
        "ix_document_maintenance_series",
        "document_maintenance_jobs",
        ["series_id", "created_at", "id"],
    )
    op.create_table(
        "document_lifecycle_events",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_base_id", sa.Uuid(), nullable=False),
        sa.Column("series_id", sa.Uuid(), nullable=False),
        sa.Column("principal_id", sa.Uuid(), sa.ForeignKey("principals.id"), nullable=False),
        sa.Column("generation", sa.Integer(), nullable=False),
        sa.Column("event_type", sa.String(40), nullable=False),
        sa.Column("maintenance_id", sa.Uuid(), sa.ForeignKey("document_maintenance_jobs.id")),
        sa.Column("details", postgresql.JSONB(), nullable=False, server_default="{}"),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()
        ),
        sa.ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id", "series_id"],
            [
                "document_series.organization_id",
                "document_series.knowledge_base_id",
                "document_series.id",
            ],
            name="fk_document_lifecycle_event_series_scope",
        ),
        sa.CheckConstraint("generation >= 0", name="lifecycle_event_generation"),
    )
    op.create_index(
        "ix_document_lifecycle_event_series",
        "document_lifecycle_events",
        ["series_id", "created_at", "id"],
    )
    op.execute("""
        CREATE FUNCTION reject_document_lifecycle_event_mutation() RETURNS trigger
        LANGUAGE plpgsql AS $$ BEGIN
            RAISE EXCEPTION 'Document lifecycle audit events are append-only';
        END $$
    """)
    op.execute("""
        CREATE TRIGGER document_lifecycle_event_immutable
        BEFORE UPDATE OR DELETE ON document_lifecycle_events
        FOR EACH ROW EXECUTE FUNCTION reject_document_lifecycle_event_mutation()
    """)
    op.execute("""
        CREATE TRIGGER document_lifecycle_event_no_truncate
        BEFORE TRUNCATE ON document_lifecycle_events
        FOR EACH STATEMENT EXECUTE FUNCTION reject_document_lifecycle_event_mutation()
    """)


def downgrade():
    if op.get_bind().scalar(
        sa.text("""
        SELECT EXISTS (SELECT 1 FROM document_lifecycles)
            OR EXISTS (SELECT 1 FROM document_maintenance_jobs)
            OR EXISTS (SELECT 1 FROM document_lifecycle_events)
    """)
    ):
        raise RuntimeError("Cannot discard document lifecycle, maintenance or audit evidence")
    op.drop_table("document_lifecycle_events")
    op.execute("DROP FUNCTION reject_document_lifecycle_event_mutation()")
    op.drop_table("document_maintenance_jobs")
    op.drop_table("document_lifecycles")
