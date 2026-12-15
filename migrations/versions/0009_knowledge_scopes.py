"""Add explicit organization/knowledge-base ownership without changing document identity."""

from uuid import UUID

import sqlalchemy as sa
from alembic import op

revision = "0009_knowledge_scopes"
down_revision = "0008_keyword_indexes"
branch_labels = None
depends_on = None

_ORGANIZATION = UUID("00000000-0000-4000-8000-000000000001")
_KNOWLEDGE_BASE = UUID("00000000-0000-4000-8000-000000000002")
_PRINCIPAL = UUID("00000000-0000-4000-8000-000000000003")


def upgrade():
    op.create_table(
        "organizations",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )
    op.create_table(
        "principals",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("display_name", sa.String(200), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column("external_issuer", sa.Text()),
        sa.Column("external_subject", sa.Text()),
        sa.UniqueConstraint("external_issuer", "external_subject", name="uq_principal_external"),
        sa.CheckConstraint(
            "(external_issuer IS NULL) = (external_subject IS NULL)",
            name="principal_external_pair",
        ),
    )
    op.create_table(
        "organization_memberships",
        sa.Column(
            "organization_id", sa.Uuid(), sa.ForeignKey("organizations.id"), primary_key=True
        ),
        sa.Column("principal_id", sa.Uuid(), sa.ForeignKey("principals.id"), primary_key=True),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.CheckConstraint("role IN ('admin', 'member')", name="organization_membership_role"),
    )
    op.create_table(
        "knowledge_bases",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("organization_id", sa.Uuid(), sa.ForeignKey("organizations.id"), nullable=False),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.UniqueConstraint("organization_id", "id", name="uq_knowledge_base_organization_id"),
    )
    op.create_index("ix_knowledge_bases_organization", "knowledge_bases", ["organization_id", "id"])
    op.create_table(
        "knowledge_base_memberships",
        sa.Column("organization_id", sa.Uuid(), nullable=False),
        sa.Column("knowledge_base_id", sa.Uuid(), primary_key=True),
        sa.Column("principal_id", sa.Uuid(), primary_key=True),
        sa.Column("role", sa.String(20), nullable=False),
        sa.Column("active", sa.Boolean(), nullable=False),
        sa.ForeignKeyConstraint(
            ["organization_id", "knowledge_base_id"],
            ["knowledge_bases.organization_id", "knowledge_bases.id"],
            name="fk_kb_membership_knowledge_base",
        ),
        sa.ForeignKeyConstraint(
            ["organization_id", "principal_id"],
            ["organization_memberships.organization_id", "organization_memberships.principal_id"],
            name="fk_kb_membership_organization_member",
        ),
        sa.CheckConstraint("role IN ('editor', 'reader')", name="knowledge_base_membership_role"),
    )
    op.create_index(
        "ix_kb_memberships_principal_organization",
        "knowledge_base_memberships",
        ["principal_id", "organization_id"],
    )

    # These identities are a reviewed migration destination for existing course data.
    # They are not SQL defaults for future inserts and never bypass AccessPolicy.
    organization = sa.table(
        "organizations",
        sa.column("id", sa.Uuid()),
        sa.column("name", sa.String()),
        sa.column("active", sa.Boolean()),
    )
    principal = sa.table(
        "principals",
        sa.column("id", sa.Uuid()),
        sa.column("display_name", sa.String()),
        sa.column("active", sa.Boolean()),
    )
    membership = sa.table(
        "organization_memberships",
        sa.column("organization_id", sa.Uuid()),
        sa.column("principal_id", sa.Uuid()),
        sa.column("role", sa.String()),
        sa.column("active", sa.Boolean()),
    )
    knowledge_base = sa.table(
        "knowledge_bases",
        sa.column("id", sa.Uuid()),
        sa.column("organization_id", sa.Uuid()),
        sa.column("name", sa.String()),
        sa.column("description", sa.Text()),
        sa.column("active", sa.Boolean()),
    )
    op.bulk_insert(
        organization, [{"id": _ORGANIZATION, "name": "本地课程示例组织", "active": True}]
    )
    op.bulk_insert(
        principal, [{"id": _PRINCIPAL, "display_name": "本地开发管理员", "active": True}]
    )
    op.bulk_insert(
        membership,
        [
            {
                "organization_id": _ORGANIZATION,
                "principal_id": _PRINCIPAL,
                "role": "admin",
                "active": True,
            }
        ],
    )
    op.bulk_insert(
        knowledge_base,
        [
            {
                "id": _KNOWLEDGE_BASE,
                "organization_id": _ORGANIZATION,
                "name": "历史课程样例库",
                "description": "第01至15课既有文档的显式迁移归属。",
                "active": True,
            }
        ],
    )
    op.add_column("documents", sa.Column("organization_id", sa.Uuid(), nullable=True))
    op.add_column("documents", sa.Column("knowledge_base_id", sa.Uuid(), nullable=True))
    documents = sa.table(
        "documents",
        sa.column("organization_id", sa.Uuid()),
        sa.column("knowledge_base_id", sa.Uuid()),
    )
    op.execute(
        documents.update().values(organization_id=_ORGANIZATION, knowledge_base_id=_KNOWLEDGE_BASE)
    )
    op.alter_column("documents", "organization_id", nullable=False)
    op.alter_column("documents", "knowledge_base_id", nullable=False)
    op.create_foreign_key(
        "fk_document_knowledge_base",
        "documents",
        "knowledge_bases",
        ["organization_id", "knowledge_base_id"],
        ["organization_id", "id"],
    )
    op.create_index(
        "ix_documents_organization_knowledge_base_created",
        "documents",
        ["organization_id", "knowledge_base_id", "created_at", "id"],
    )


def _assert_safe_downgrade():
    """Removing tenant columns must not erase any post-migration ownership/grants."""
    connection = op.get_bind()
    checks = [
        ("organizations", "id != :organization"),
        ("principals", "id != :principal OR external_issuer IS NOT NULL"),
        ("knowledge_bases", "id != :knowledge_base OR organization_id != :organization"),
        (
            "organization_memberships",
            "organization_id != :organization OR principal_id != :principal",
        ),
        ("knowledge_base_memberships", "TRUE"),
        ("documents", "organization_id != :organization OR knowledge_base_id != :knowledge_base"),
    ]
    parameters = {
        "organization": _ORGANIZATION,
        "knowledge_base": _KNOWLEDGE_BASE,
        "principal": _PRINCIPAL,
    }
    for table, condition in checks:
        # Table and predicate literals are migration-owned, never request input.
        if connection.scalar(
            sa.text(f"SELECT EXISTS (SELECT 1 FROM {table} WHERE {condition})"), parameters
        ):
            raise RuntimeError(
                "拒绝降级0009：存在新增组织、主体、知识库、成员授权或非历史文档归属；"
                "必须先制定保留这些数据的迁移方案。"
            )


def downgrade():
    _assert_safe_downgrade()
    op.drop_index("ix_documents_organization_knowledge_base_created", table_name="documents")
    op.drop_constraint("fk_document_knowledge_base", "documents", type_="foreignkey")
    op.drop_column("documents", "knowledge_base_id")
    op.drop_column("documents", "organization_id")
    op.drop_table("knowledge_base_memberships")
    op.drop_table("knowledge_bases")
    op.drop_table("organization_memberships")
    op.drop_table("principals")
    op.drop_table("organizations")
