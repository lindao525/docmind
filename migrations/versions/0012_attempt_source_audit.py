"""Fill absent attempt source audit fields without rewriting existing proof evidence."""

import sqlalchemy as sa
from alembic import op

revision = "0012_attempt_source_audit"
down_revision = "0011_ingestion_recovery_versions"
branch_labels = None
depends_on = None


def upgrade():
    # Source metadata is immutable for a job. Its current verification time is
    # usable only for that same attempt; a later retry's proof says nothing about
    # an earlier generation. Existing JSON values (including null) always win.
    # This migration does not read S3 and never represents a fresh object scan.
    op.execute("""
        UPDATE ingestion_attempts AS a
        SET artifact_snapshot = jsonb_build_object(
            'source_verified', a.stage <> 'source_upload' AND a.status <> 'uploading',
            'source_verified_at', CASE WHEN a.attempt_no = j.attempt_no
                THEN j.source_verified_at ELSE NULL END,
            'source_sha256', j.source_sha256,
            'source_size_bytes', j.source_size_bytes,
            'target_document_id', j.target_document_id,
            'revision_id', j.revision_id,
            'source_audit_backfill', jsonb_build_object(
                'migration', '0012_attempt_source_audit',
                'origin', 'legacy_derived',
                'fresh_s3_scan', false,
                'verification_time_basis', CASE WHEN a.attempt_no = j.attempt_no
                    THEN 'legacy_current_job_timestamp'
                    ELSE 'historical_verification_time_unknown' END
            )
        ) || a.artifact_snapshot
        FROM ingestion_jobs AS j
        WHERE j.id = a.job_id
          AND NOT a.artifact_snapshot ?& ARRAY[
              'source_verified', 'source_verified_at', 'source_sha256',
              'source_size_bytes', 'target_document_id', 'revision_id'
          ]
    """)


def downgrade():
    # A reverse migration must not erase historical evidence or disguise the
    # provenance of timestamps derived during the forward migration.
    if op.get_bind().scalar(
        sa.text("""
        SELECT EXISTS (
            SELECT 1 FROM ingestion_attempts
            WHERE artifact_snapshot ? 'source_audit_backfill'
        )
    """)
    ):
        raise RuntimeError("Cannot downgrade while backfilled source audit evidence exists")
