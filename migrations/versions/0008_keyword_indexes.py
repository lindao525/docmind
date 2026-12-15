"""Publish keyword manifests only after bounded external writes and verification."""

import sqlalchemy as sa
from alembic import op

revision = "0008_keyword_indexes"
down_revision = "0007_model_call_details"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "keyword_indexes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "vector_index_id",
            sa.Uuid(),
            sa.ForeignKey("vector_indexes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("schema_sha256", sa.String(64), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("index_name", sa.String(200), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("point_count", sa.BigInteger(), nullable=False),
        sa.Column("failure_code", sa.String(80)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("state IN ('building','ready','failed')", name="keyword_index_state"),
        sa.CheckConstraint("point_count > 0", name="keyword_index_nonempty"),
    )
    op.create_index("ix_keyword_vector_index", "keyword_indexes", ["vector_index_id"])


def downgrade():
    op.drop_table("keyword_indexes")
