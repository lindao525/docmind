"""Retain exact source snapshots with immutable chunk versions."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0004_chunk_source_snapshot"
down_revision = "0003_document_chunks"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("chunk_sets", sa.Column("source_snapshot", postgresql.JSONB(), nullable=True))
    connection = op.get_bind()
    connection.execute(
        sa.text("""
        UPDATE chunk_sets AS s SET source_snapshot = jsonb_build_object(
            'document_id', d.id::text, 'format', d.format, 'parser', d.parser,
            'input_sha256', s.input_sha256, 'original_sha256', d.sha256,
            'text', c.text, 'sections', c.sections, 'warnings', d.warnings
        ) FROM documents AS d JOIN document_contents AS c ON c.document_id = d.id
        WHERE s.document_id = d.id AND s.input_sha256 = d.parsed_sha256
    """)
    )
    missing = connection.scalar(
        sa.text("SELECT count(*) FROM chunk_sets WHERE source_snapshot IS NULL")
    )
    if missing:
        raise RuntimeError(
            "Cannot infer historical chunk sources; source restoration needs confirmation"
        )
    op.alter_column("chunk_sets", "source_snapshot", nullable=False)


def downgrade():
    op.drop_column("chunk_sets", "source_snapshot")
