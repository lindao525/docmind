"""Immutable, versioned chunk sets and source-linked document chunks."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_document_chunks"
down_revision = "0002_parsing_warnings"
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "chunk_sets",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("input_sha256", sa.String(64), nullable=False),
        sa.Column("policy_sha256", sa.String(64), nullable=False),
        sa.Column("policy", postgresql.JSONB(), nullable=False),
        sa.Column("chunk_count", sa.BigInteger(), nullable=False),
        sa.Column("warnings", postgresql.JSONB(), nullable=False),
        sa.Column("parse_warnings", postgresql.JSONB(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.UniqueConstraint(
            "document_id", "input_sha256", "policy_sha256", name="uq_chunk_set_input_policy"
        ),
        sa.CheckConstraint("chunk_count > 0", name="chunk_set_nonempty"),
    )
    op.create_index(
        "ix_chunk_sets_document_created", "chunk_sets", ["document_id", "created_at", "id"]
    )
    op.create_table(
        "document_chunks",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("chunk_set_id", sa.Uuid(), nullable=False),
        sa.Column("ordinal", sa.BigInteger(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("body_text", sa.Text(), nullable=False),
        sa.Column("context_text", sa.Text(), nullable=False),
        sa.Column("char_count", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("citations", postgresql.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["chunk_set_id"], ["chunk_sets.id"], ondelete="CASCADE"),
        sa.UniqueConstraint("chunk_set_id", "ordinal", name="uq_chunk_set_ordinal"),
        sa.CheckConstraint("ordinal > 0 AND char_count > 0", name="chunk_positive_counts"),
    )


def downgrade():
    op.drop_table("document_chunks")
    op.drop_index("ix_chunk_sets_document_created", table_name="chunk_sets")
    op.drop_table("chunk_sets")
