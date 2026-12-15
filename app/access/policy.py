"""Default-deny policy: every storage operation checks current persistent grants."""

from collections.abc import Iterable
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.access.context import current_scope
from app.database import (
    Database,
    DocumentRow,
    KnowledgeBaseMembershipRow,
    KnowledgeBaseRow,
    OrganizationMembershipRow,
    OrganizationRow,
    PrincipalRow,
)
from app.errors import APIError


class AccessPolicy:
    def __init__(self, database: Database) -> None:
        self.database = database

    @staticmethod
    def _validate_action(action: str) -> None:
        if action not in {"read", "write", "admin"}:
            raise ValueError("Unknown authorization action")

    def require_organization(
        self, session: Session, action: str = "read"
    ) -> OrganizationMembershipRow:
        self._validate_action(action)
        scope = current_scope(self.database)
        member = session.scalar(
            select(OrganizationMembershipRow)
            .join(OrganizationRow, OrganizationRow.id == OrganizationMembershipRow.organization_id)
            .join(PrincipalRow, PrincipalRow.id == OrganizationMembershipRow.principal_id)
            .where(
                OrganizationMembershipRow.organization_id == scope.organization_id,
                OrganizationMembershipRow.principal_id == scope.principal_id,
                OrganizationMembershipRow.active.is_(True),
                OrganizationRow.active.is_(True),
                PrincipalRow.active.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        if member is None:
            raise APIError(403, "organization_access_denied", "当前主体没有此组织的有效成员权限。")
        if action == "admin" and member.role != "admin":
            raise APIError(403, "organization_admin_required", "此操作需要组织管理员权限。")
        return member

    def require_knowledge_base(
        self, session: Session, kb_id: UUID, action: str = "read"
    ) -> KnowledgeBaseRow:
        self._validate_action(action)
        scope = current_scope(self.database)
        organization_member = self.require_organization(session)
        if scope.knowledge_base_id is not None and scope.knowledge_base_id != kb_id:
            raise self._knowledge_base_not_found()
        knowledge_base = session.scalar(
            select(KnowledgeBaseRow)
            .where(
                KnowledgeBaseRow.id == kb_id,
                KnowledgeBaseRow.organization_id == scope.organization_id,
                KnowledgeBaseRow.active.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        if knowledge_base is None:
            raise self._knowledge_base_not_found()
        if organization_member.role == "admin":
            return knowledge_base
        member = session.scalar(
            select(KnowledgeBaseMembershipRow)
            .where(
                KnowledgeBaseMembershipRow.organization_id == scope.organization_id,
                KnowledgeBaseMembershipRow.knowledge_base_id == kb_id,
                KnowledgeBaseMembershipRow.principal_id == scope.principal_id,
                KnowledgeBaseMembershipRow.active.is_(True),
            )
            .execution_options(populate_existing=True)
        )
        if member is None:
            raise self._knowledge_base_not_found()
        if action == "admin" or (action == "write" and member.role != "editor"):
            raise APIError(
                403, "knowledge_base_write_forbidden", "当前主体没有此知识库的修改权限。"
            )
        return knowledge_base

    @staticmethod
    def _knowledge_base_not_found() -> APIError:
        return APIError(404, "knowledge_base_not_found", "知识库不存在或当前主体不可访问。")

    @staticmethod
    def _document_not_found() -> APIError:
        return APIError(404, "document_not_found", "文档不存在或当前主体不可访问。")

    def require_document(
        self,
        session: Session,
        document_id: UUID,
        action: str = "read",
        *,
        include_deleted: bool = False,
    ) -> DocumentRow:
        self._validate_action(action)
        scope = current_scope(self.database)
        self.require_organization(session, "admin" if include_deleted else "read")
        statement = select(DocumentRow).where(
            DocumentRow.id == document_id, DocumentRow.organization_id == scope.organization_id
        )
        if scope.knowledge_base_id is not None:
            statement = statement.where(DocumentRow.knowledge_base_id == scope.knowledge_base_id)
        document = session.scalar(statement.execution_options(populate_existing=True))
        if document is None:
            raise self._document_not_found()
        try:
            # Read visibility is checked before revealing a distinguishable write refusal.
            self.require_knowledge_base(session, document.knowledge_base_id, action="read")
        except APIError as exc:
            if exc.status_code == 404:
                raise self._document_not_found() from exc
            raise
        if action != "read":
            self.require_knowledge_base(session, document.knowledge_base_id, action=action)
        if not include_deleted:
            # Import locally: lifecycle operations themselves use AccessPolicy.
            from app.documents.lifecycle import require_document_active

            require_document_active(session, document.id)
        return document

    def require_all_documents(
        self, session: Session, ids: Iterable[UUID], action: str = "read"
    ) -> dict[UUID, DocumentRow]:
        # Callers perform this before any external search/model/storage operation.
        self._validate_action(action)
        self.require_organization(session)
        return {
            document_id: self.require_document(session, document_id, action=action)
            for document_id in dict.fromkeys(ids)
        }

    def require_default_write_kb(
        self, session: Session, requested_id: UUID | None = None
    ) -> KnowledgeBaseRow:
        scope = current_scope(self.database)
        kb_id = requested_id or scope.knowledge_base_id or scope.default_knowledge_base_id
        if kb_id is None:
            raise APIError(422, "knowledge_base_required", "请明确指定文档所属的知识库。")
        return self.require_knowledge_base(session, kb_id, action="write")

    def visible_knowledge_base_ids(self, session: Session) -> list[UUID]:
        scope = current_scope(self.database)
        organization_member = self.require_organization(session)
        statement = select(KnowledgeBaseRow.id).where(
            KnowledgeBaseRow.organization_id == scope.organization_id,
            KnowledgeBaseRow.active.is_(True),
        )
        if scope.knowledge_base_id is not None:
            statement = statement.where(KnowledgeBaseRow.id == scope.knowledge_base_id)
        if organization_member.role != "admin":
            statement = statement.join(
                KnowledgeBaseMembershipRow,
                (KnowledgeBaseMembershipRow.knowledge_base_id == KnowledgeBaseRow.id)
                & (KnowledgeBaseMembershipRow.organization_id == KnowledgeBaseRow.organization_id),
            ).where(
                KnowledgeBaseMembershipRow.principal_id == scope.principal_id,
                KnowledgeBaseMembershipRow.active.is_(True),
            )
        return list(session.scalars(statement.order_by(KnowledgeBaseRow.id)))
