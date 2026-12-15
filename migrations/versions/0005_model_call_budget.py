"""Reserve model call budget durably before sending external requests."""

import sqlalchemy as sa
from alembic import op

revision = "0005_model_call_budget"
down_revision = "0004_chunk_source_snapshot"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "model_calls",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("job_id", sa.Uuid(), nullable=False),
        sa.Column("budget_month", sa.String(7), nullable=False),
        sa.Column("model", sa.String(200), nullable=False),
        sa.Column("operation", sa.String(40), nullable=False),
        sa.Column("profile_sha256", sa.String(64), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("amount_micro_cny", sa.BigInteger(), nullable=False),
        sa.Column("reserved_tokens", sa.BigInteger(), nullable=False),
        sa.Column("reported_tokens", sa.BigInteger(), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("amount_micro_cny >= 0", name="model_call_nonnegative_cost"),
        sa.CheckConstraint(
            "status IN ('reserved', 'succeeded', 'uncertain')", name="model_call_status"
        ),
    )
    op.create_index("ix_model_calls_month", "model_calls", ["budget_month"])
    op.create_index("ix_model_calls_job", "model_calls", ["job_id"])


def downgrade():
    op.drop_table("model_calls")
