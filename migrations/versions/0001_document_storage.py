"""Durable document identity, import state, original reference and parsed contents."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_document_storage"
down_revision = None
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        "documents",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("filename", sa.Text(), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("object_key", sa.Text(), nullable=False),
        sa.Column("size_bytes", sa.BigInteger(), nullable=False),
        sa.Column("sha256", sa.String(64), nullable=False),
        sa.Column("parsed_sha256", sa.String(64), nullable=False),
        sa.Column("declared_content_type", sa.Text(), nullable=True),
        sa.Column("format", sa.String(80), nullable=False),
        sa.Column("parser", sa.String(120), nullable=False),
        sa.Column("char_count", sa.BigInteger(), nullable=False),
        sa.Column("section_count", sa.BigInteger(), nullable=False),
        sa.Column("failure_code", sa.String(80), nullable=True),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("object_key"),
        sa.CheckConstraint("status IN ('uploading', 'parsed', 'failed')", name="document_status"),
        sa.CheckConstraint(
            "size_bytes > 0 AND char_count > 0 AND section_count > 0", name="document_sizes"
        ),
    )
    op.create_index("ix_documents_sha256", "documents", ["sha256"])
    op.create_table(
        "document_contents",
        sa.Column("document_id", sa.Uuid(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("sections", postgresql.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint("document_id"),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
    )


def downgrade():
    op.drop_table("document_contents")
    op.drop_index("ix_documents_sha256", table_name="documents")
    op.drop_table("documents")
