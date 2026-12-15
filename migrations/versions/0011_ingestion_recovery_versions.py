"""Immutable revisions, execution generations, recovery audit and request idempotency."""

import sqlalchemy as sa
from alembic import op

revision = "0011_ingestion_recovery_versions"
down_revision = "0010_ingestion_jobs"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE document_series (
        id uuid PRIMARY KEY, organization_id uuid NOT NULL, knowledge_base_id uuid NOT
        NULL,
        name text NOT NULL, latest_revision_no integer NOT NULL DEFAULT 1,
        current_revision_id uuid, current_revision_no integer NOT NULL DEFAULT 0,
        created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL
        DEFAULT now(),
        CONSTRAINT uq_series_scope UNIQUE(organization_id,knowledge_base_id,id),
        CONSTRAINT fk_series_knowledge_base FOREIGN KEY(organization_id,knowledge_base_id)
        REFERENCES knowledge_bases(organization_id,id),
        CONSTRAINT series_revision_numbers CHECK(latest_revision_no>=current_revision_no
        AND current_revision_no>=0),
        CONSTRAINT series_head_pair CHECK((current_revision_id IS NULL) = (current_revision_no=0))
        )
    """)
    op.execute("""
        CREATE TABLE document_revisions (
        id uuid PRIMARY KEY, series_id uuid NOT NULL, organization_id uuid NOT NULL,
        knowledge_base_id uuid NOT NULL, revision_no integer NOT NULL,
        target_document_id uuid NOT NULL UNIQUE, result_document_id uuid REFERENCES
        documents(id),
        job_id uuid UNIQUE REFERENCES ingestion_jobs(id) ON DELETE SET NULL,
        state varchar(20) NOT NULL, source_sha256 varchar(64) NOT NULL,
        size_bytes bigint NOT NULL, filename text NOT NULL,
        created_at timestamptz NOT NULL DEFAULT now(), published_at timestamptz,
        CONSTRAINT uq_revision_series_number UNIQUE(series_id,revision_no),
        CONSTRAINT uq_revision_head_identity UNIQUE(series_id,id,revision_no),
          CONSTRAINT uq_revision_job_identity
            UNIQUE(organization_id,knowledge_base_id,series_id,id,revision_no),
        CONSTRAINT fk_revision_series_scope FOREIGN
        KEY(organization_id,knowledge_base_id,series_id)
        REFERENCES document_series(organization_id,knowledge_base_id,id),
        CONSTRAINT revision_positive_counts CHECK(revision_no>0 AND size_bytes>0),
          CONSTRAINT revision_target_identity CHECK(id=target_document_id),
        CONSTRAINT revision_state CHECK(state IN
        ('pending','ready','failed','needs_review','legacy_ready'))
        )
    """)
    op.execute("""
        ALTER TABLE document_series ADD CONSTRAINT fk_series_current_revision
        FOREIGN KEY(id,current_revision_id,current_revision_no)
        REFERENCES document_revisions(series_id,id,revision_no)""")
    for name, definition in (
        ("attempt_no", "integer NOT NULL DEFAULT 1"),
        ("series_id", "uuid"),
        ("revision_id", "uuid"),
        ("revision_no", "integer NOT NULL DEFAULT 1"),
        ("source_verified", "boolean NOT NULL DEFAULT false"),
        ("source_verified_at", "timestamptz"),
        ("resume_from", "varchar(30) NOT NULL DEFAULT 'parsing'"),
        ("next_attempt_at", "timestamptz"),
    ):
        op.execute(f"ALTER TABLE ingestion_jobs ADD COLUMN {name} {definition}")
    op.add_column(
        "ingestion_outbox",
        sa.Column("attempt_no", sa.Integer(), nullable=False, server_default="1"),
    )
    op.add_column(
        "ingestion_job_events",
        sa.Column("attempt_no", sa.Integer(), nullable=False, server_default="1"),
    )
    # A physical document remains immutable. Each legacy document owns its own series.
    # legacy_ready explicitly does not claim that historical native indexes are complete.
    op.execute("""
        INSERT INTO
        document_series(id,organization_id,knowledge_base_id,name,created_at,updated_at)
        SELECT id,organization_id,knowledge_base_id,filename,created_at,updated_at FROM
        documents
        """)
    op.execute("""
        INSERT INTO document_revisions(id,series_id,organization_id,knowledge_base_id,
        revision_no,target_document_id,result_document_id,state,source_sha256,size_bytes,filename,created_at,published_at)
        SELECT id,id,organization_id,knowledge_base_id,1,id,id,
        CASE WHEN status='parsed' THEN 'legacy_ready' WHEN status='failed' THEN 'failed'
        ELSE 'pending' END,
        sha256,size_bytes,filename,created_at,CASE WHEN status='parsed' THEN created_at
        ELSE NULL END
        FROM documents""")
    op.execute("""
        INSERT INTO
        document_series(id,organization_id,knowledge_base_id,name,created_at,updated_at)
        SELECT
        target_document_id,organization_id,knowledge_base_id,filename,created_at,updated_at
        FROM ingestion_jobs WHERE target_document_id NOT IN (SELECT id FROM document_series)""")
    op.execute("""
        INSERT INTO document_revisions(id,series_id,organization_id,knowledge_base_id,
        revision_no,target_document_id,result_document_id,state,source_sha256,size_bytes,filename,created_at)
        SELECT
        target_document_id,target_document_id,organization_id,knowledge_base_id,1,target_document_id,
        result_document_id,CASE WHEN status='succeeded' THEN 'ready' WHEN status IN
        ('failed','needs_review')
        THEN status ELSE 'pending' END,source_sha256,source_size_bytes,filename,created_at
        FROM ingestion_jobs WHERE target_document_id NOT IN (SELECT id FROM document_revisions)""")
    op.execute("""
        UPDATE document_revisions r SET
        job_id=j.id,result_document_id=j.result_document_id,
        state=CASE WHEN j.status='succeeded' THEN 'ready' WHEN j.status IN
        ('failed','needs_review')
        THEN j.status ELSE 'pending' END,
        published_at=CASE WHEN j.status='succeeded' THEN j.finished_at ELSE NULL END
        FROM ingestion_jobs j WHERE r.id=j.target_document_id""")
    op.execute("""
        UPDATE document_series s SET current_revision_id=r.id,current_revision_no=1
        FROM document_revisions r WHERE r.series_id=s.id AND r.state IN ('ready','legacy_ready')""")
    op.execute("""
        UPDATE ingestion_jobs SET
        series_id=target_document_id,revision_id=target_document_id,
        source_verified=(status<>'uploading' AND stage<>'source_upload'),
        source_verified_at=CASE WHEN status<>'uploading' AND stage<>'source_upload' THEN
        updated_at ELSE NULL END
        """)
    op.execute("""
        ALTER TABLE ingestion_jobs ALTER COLUMN series_id SET NOT NULL,
        ALTER COLUMN revision_id SET NOT NULL,
        ADD CONSTRAINT fk_ingestion_job_series FOREIGN KEY(series_id) REFERENCES
        document_series(id),
        ADD CONSTRAINT fk_ingestion_job_revision FOREIGN KEY(revision_id) REFERENCES
        document_revisions(id)
        """)
    op.execute("""
        ALTER TABLE ingestion_jobs ADD CONSTRAINT fk_ingestion_job_revision_scope
        FOREIGN KEY(organization_id,knowledge_base_id,series_id,revision_id,revision_no)
        REFERENCES document_revisions(organization_id,knowledge_base_id,series_id,id,revision_no),
        ADD CONSTRAINT ingestion_positive_generations CHECK(attempt_no>0 AND revision_no>0),
        ADD CONSTRAINT ingestion_revision_target CHECK(revision_id=target_document_id)
    """)
    op.execute("""
        CREATE TABLE ingestion_attempts (
        job_id uuid NOT NULL REFERENCES ingestion_jobs(id) ON DELETE CASCADE,
        attempt_no integer NOT NULL, trigger varchar(20) NOT NULL,
        requested_by uuid REFERENCES principals(id), status varchar(20) NOT NULL, stage
        varchar(30) NOT NULL,
        failure_code varchar(80), resume_from varchar(30) NOT NULL,next_attempt_at
        timestamptz,
        claim_token uuid,artifact_snapshot jsonb NOT NULL DEFAULT '{}',
        created_at timestamptz NOT NULL DEFAULT now(), started_at timestamptz,finished_at
        timestamptz,
        PRIMARY KEY(job_id,attempt_no),CONSTRAINT ingestion_attempt_positive
        CHECK(attempt_no>0),
        CONSTRAINT ingestion_attempt_trigger CHECK(trigger IN
        ('initial','manual','automatic'))
    )""")
    op.execute("""
        INSERT INTO
        ingestion_attempts(job_id,attempt_no,trigger,requested_by,status,stage,
        failure_code,resume_from,claim_token,created_at,started_at,finished_at,artifact_snapshot)
        SELECT
        id,1,'initial',principal_id,status,stage,failure_code,'parsing',claim_token,created_at,
        started_at,finished_at,jsonb_build_object('result_document_id',result_document_id,
        'chunk_set_id',chunk_set_id,'vector_index_id',vector_index_id,'keyword_index_id',keyword_index_id,
        'embedding_started',embedding_started,'embedding_complete',embedding_complete) FROM
        ingestion_jobs
        """)
    op.execute("""
        CREATE TABLE ingestion_idempotency (
        organization_id uuid NOT NULL REFERENCES organizations(id),
        principal_id uuid NOT NULL REFERENCES principals(id),operation varchar(30) NOT
        NULL,
        key_hash varchar(64) NOT NULL,request_sha256 varchar(64) NOT NULL,
        job_id uuid NOT NULL REFERENCES ingestion_jobs(id) ON DELETE CASCADE,
        attempt_no integer NOT NULL,created_at timestamptz NOT NULL DEFAULT now(),
        PRIMARY KEY(organization_id,principal_id,operation,key_hash),
        CONSTRAINT ingestion_idempotency_operation CHECK(operation IN
        ('ingestion_create','ingestion_revision','ingestion_retry'))
    )""")


def downgrade():
    if op.get_bind().scalar(
        sa.text("""
        SELECT EXISTS(SELECT 1 FROM document_revisions)
        OR EXISTS(SELECT 1 FROM ingestion_attempts) OR EXISTS(SELECT 1 FROM
        ingestion_idempotency)
        """)
    ):
        raise RuntimeError(
            "Cannot downgrade while durable ingestion jobs exist or revision/audit evidence exists"
        )
    op.drop_table("ingestion_idempotency")
    op.drop_table("ingestion_attempts")
    op.drop_column("ingestion_job_events", "attempt_no")
    op.drop_column("ingestion_outbox", "attempt_no")
    for name in (
        "next_attempt_at",
        "resume_from",
        "source_verified_at",
        "source_verified",
        "revision_no",
        "revision_id",
        "series_id",
        "attempt_no",
    ):
        op.drop_column("ingestion_jobs", name)
    op.drop_constraint("fk_series_current_revision", "document_series", type_="foreignkey")
    op.drop_table("document_revisions")
    op.drop_table("document_series")
