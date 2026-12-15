"""Durable index manifests and replayable vectors before external publication."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0006_vector_indexes"
down_revision = "0005_model_call_budget"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "vector_indexes",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "chunk_set_id",
            sa.Uuid(),
            sa.ForeignKey("chunk_sets.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("profile", JSONB(), nullable=False),
        sa.Column("profile_sha256", sa.String(64), nullable=False),
        sa.Column("manifest_sha256", sa.String(64), nullable=False),
        sa.Column("collection", sa.String(150), nullable=False),
        sa.Column("state", sa.String(20), nullable=False),
        sa.Column("point_count", sa.BigInteger(), nullable=False),
        sa.Column("failure_code", sa.String(80)),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.CheckConstraint("state IN ('building', 'ready', 'failed')", name="vector_index_state"),
        sa.CheckConstraint("point_count > 0", name="vector_index_nonempty"),
        sa.UniqueConstraint(
            "chunk_set_id", "profile_sha256", "manifest_sha256", name="uq_vector_manifest"
        ),
    )
    op.create_index("ix_vector_indexes_chunk_set", "vector_indexes", ["chunk_set_id"])
    op.create_table(
        "vector_points",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column(
            "index_id",
            sa.Uuid(),
            sa.ForeignKey("vector_indexes.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chunk_id",
            sa.Uuid(),
            sa.ForeignKey("document_chunks.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ordinal", sa.BigInteger(), nullable=False),
        sa.Column("text_sha256", sa.String(64), nullable=False),
        sa.Column("vector", JSONB(), nullable=False),
        sa.UniqueConstraint("index_id", "chunk_id", name="uq_vector_index_chunk"),
        sa.UniqueConstraint("index_id", "ordinal", name="uq_vector_index_ordinal"),
        sa.CheckConstraint("ordinal > 0", name="vector_point_ordinal"),
    )


def downgrade():
    op.drop_table("vector_points")
    op.drop_table("vector_indexes")
