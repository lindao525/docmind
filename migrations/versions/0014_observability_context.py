"""Private durable carriers and a details-free authoritative financial projection."""

import sqlalchemy as sa
from alembic import op

revision = "0014_observability_context"
down_revision = "0013_document_lifecycle"
branch_labels = None
depends_on = None


def upgrade():
    for table in ("ingestion_attempts", "document_maintenance_jobs"):
        op.add_column(table, sa.Column("telemetry_parent", sa.String(55), nullable=True))
        op.add_column(table, sa.Column("telemetry_link", sa.String(55), nullable=True))
    # Resolve in the migration's schema: public in deployment, isolated schemas in tests.
    # No identifiers, model names, request text, details, or guessed historical trace data.
    op.execute("""
        CREATE VIEW observability_model_usage AS
        SELECT budget_month, operation, status,
               COUNT(*)::bigint AS calls,
               COALESCE(SUM(amount_micro_cny), 0)::numeric AS amount_micro_cny,
               COALESCE(SUM(reported_tokens), 0)::numeric AS reported_tokens
        FROM model_calls
        GROUP BY budget_month, operation, status
    """)


def downgrade():
    retained = op.get_bind().scalar(
        sa.text("""
        SELECT EXISTS (
            SELECT 1 FROM ingestion_attempts
            WHERE telemetry_parent IS NOT NULL OR telemetry_link IS NOT NULL
            UNION ALL
            SELECT 1 FROM document_maintenance_jobs
            WHERE telemetry_parent IS NOT NULL OR telemetry_link IS NOT NULL
        )
    """)
    )
    if retained:
        # Once written, these carriers are durable execution/audit evidence.
        # Reject before dropping even the view, leaving the whole schema intact.
        raise RuntimeError("observability_context_downgrade_would_discard_evidence")
    op.execute("DROP VIEW observability_model_usage")
    for table in ("document_maintenance_jobs", "ingestion_attempts"):
        op.drop_column(table, "telemetry_link")
        op.drop_column(table, "telemetry_parent")
