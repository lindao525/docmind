"""Knowledge base administration within a verified organization membership."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Query, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select

from app.access.context import current_scope
from app.access.http import VerifiedPrincipal
from app.access.policy import AccessPolicy
from app.database import (
    Database,
    KnowledgeBaseMembershipRow,
    KnowledgeBaseRow,
    OrganizationMembershipRow,
    OrganizationRow,
    PrincipalRow,
)
from app.errors import APIError, ErrorResponse

router = APIRouter(
    prefix="/api/v1",
    tags=["knowledge-bases"],
    responses={code: {"model": ErrorResponse} for code in (401, 403, 404, 422, 503)},
)


class KnowledgeBaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=10000)


class KnowledgeBaseInfo(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: UUID
    organization_id: UUID
    name: str
    description: str
    active: bool
    created_at: datetime
    updated_at: datetime


class KnowledgeBasePage(BaseModel):
    items: list[KnowledgeBaseInfo]
    next_cursor: UUID | None = None


class KnowledgeBaseGrantInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: Literal["editor", "reader"]
    active: bool = True


class KnowledgeBaseGrant(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    organization_id: UUID
    knowledge_base_id: UUID
    principal_id: UUID
    role: Literal["editor", "reader"]
    active: bool


class OrganizationInfo(BaseModel):
    id: UUID
    name: str
    role: Literal["admin", "member"]


class SessionInfo(BaseModel):
    principal_id: UUID
    display_name: str | None = None
    organizations: list[OrganizationInfo]


class KnowledgeBaseCapabilities(BaseModel):
    knowledge_base_id: UUID
    read: bool
    write: bool
    admin: bool


class ScopeInfo(BaseModel):
    principal_id: UUID
    organization_id: UUID
    organization_role: Literal["admin", "member"]
    knowledge_base_id: UUID | None
    default_knowledge_base_id: UUID | None
    visible_knowledge_base_ids: list[UUID]


def _database(request: Request) -> Database:
    storage = request.app.state.document_storage
    if storage is None:
        raise APIError(503, "scope_store_unavailable", "知识库管理需要可用的权限数据库。")
    return storage.database


@router.get("/access/session", response_model=SessionInfo, summary="引导已验证主体选择组织")
def get_session(request: Request) -> SessionInfo:
    identity = getattr(request.state, "verified_principal", None)
    if not isinstance(identity, VerifiedPrincipal):
        raise APIError(401, "access_context_required", "缺少可信会话身份，请先完成身份验证。")
    database = _database(request)
    with database.sessions() as session:
        principal = session.get(PrincipalRow, identity.principal_id)
        if principal is None or not principal.active:
            raise APIError(403, "identity_not_provisioned", "当前登录身份尚未获准访问平台。")
        rows = session.execute(
            select(OrganizationRow, OrganizationMembershipRow.role)
            .join(
                OrganizationMembershipRow,
                OrganizationMembershipRow.organization_id == OrganizationRow.id,
            )
            .where(
                OrganizationMembershipRow.principal_id == identity.principal_id,
                OrganizationMembershipRow.active.is_(True),
                OrganizationRow.active.is_(True),
            )
            .order_by(OrganizationRow.id)
        )
        organizations = [
            OrganizationInfo(id=org.id, name=org.name, role=role) for org, role in rows
        ]
        if not organizations:
            raise APIError(403, "organization_access_denied", "当前身份没有有效的组织成员权限。")
        return SessionInfo(
            principal_id=principal.id,
            display_name=principal.display_name or None,
            organizations=organizations,
        )


@router.get("/access/context", response_model=ScopeInfo, summary="查看当前可信访问范围")
def get_scope(request: Request) -> ScopeInfo:
    database = _database(request)
    context = current_scope(database)
    with database.sessions() as session:
        policy = AccessPolicy(database)
        member = policy.require_organization(session)
        return ScopeInfo(
            principal_id=context.principal_id,
            organization_id=context.organization_id,
            organization_role=member.role,
            knowledge_base_id=context.knowledge_base_id,
            default_knowledge_base_id=context.default_knowledge_base_id,
            visible_knowledge_base_ids=policy.visible_knowledge_base_ids(session),
        )


@router.get(
    "/organizations", response_model=list[OrganizationInfo], summary="列出自己的有效组织成员关系"
)
def list_organizations(request: Request) -> list[OrganizationInfo]:
    database = _database(request)
    context = current_scope(database)
    with database.sessions() as session:
        AccessPolicy(database).require_organization(session)
        rows = session.execute(
            select(OrganizationRow, OrganizationMembershipRow.role)
            .join(
                OrganizationMembershipRow,
                OrganizationMembershipRow.organization_id == OrganizationRow.id,
            )
            .join(PrincipalRow, PrincipalRow.id == OrganizationMembershipRow.principal_id)
            .where(
                OrganizationMembershipRow.principal_id == context.principal_id,
                OrganizationMembershipRow.active.is_(True),
                OrganizationRow.active.is_(True),
                PrincipalRow.active.is_(True),
            )
            .order_by(OrganizationRow.id)
        )
        return [OrganizationInfo(id=org.id, name=org.name, role=role) for org, role in rows]


@router.get(
    "/knowledge-bases", response_model=KnowledgeBasePage, summary="列出当前范围可读的知识库"
)
def list_knowledge_bases(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 50,
    before: UUID | None = None,
) -> KnowledgeBasePage:
    database = _database(request)
    with database.sessions() as session:
        visible = AccessPolicy(database).visible_knowledge_base_ids(session)
        statement = select(KnowledgeBaseRow).where(KnowledgeBaseRow.id.in_(visible))
        if before is not None:
            statement = statement.where(KnowledgeBaseRow.id < before)
        rows = list(
            session.scalars(statement.order_by(KnowledgeBaseRow.id.desc()).limit(limit + 1))
        )
        return KnowledgeBasePage(
            items=[KnowledgeBaseInfo.model_validate(row) for row in rows[:limit]],
            next_cursor=rows[limit - 1].id if len(rows) > limit else None,
        )


@router.post(
    "/knowledge-bases", response_model=KnowledgeBaseInfo, status_code=201, summary="创建组织知识库"
)
def create_knowledge_base(body: KnowledgeBaseInput, request: Request) -> KnowledgeBaseInfo:
    database = _database(request)
    context = current_scope(database)
    with database.sessions.begin() as session:
        AccessPolicy(database).require_organization(session, action="admin")
        if context.knowledge_base_id is not None:
            raise APIError(
                403,
                "knowledge_base_scope_restricted",
                "当前访问范围仅限选定知识库，不能创建其他知识库。",
            )
        row = KnowledgeBaseRow(
            id=uuid4(),
            organization_id=context.organization_id,
            name=body.name,
            description=body.description,
            active=True,
        )
        session.add(row)
        session.flush()
        return KnowledgeBaseInfo.model_validate(row)


@router.get(
    "/knowledge-bases/{knowledge_base_id}", response_model=KnowledgeBaseInfo, summary="查看知识库"
)
def get_knowledge_base(knowledge_base_id: UUID, request: Request) -> KnowledgeBaseInfo:
    database = _database(request)
    with database.sessions() as session:
        row = AccessPolicy(database).require_knowledge_base(session, knowledge_base_id)
        return KnowledgeBaseInfo.model_validate(row)


@router.get(
    "/knowledge-bases/{knowledge_base_id}/capabilities",
    response_model=KnowledgeBaseCapabilities,
    summary="查看当前主体对知识库的有效操作能力",
)
def get_knowledge_base_capabilities(
    knowledge_base_id: UUID, request: Request
) -> KnowledgeBaseCapabilities:
    database = _database(request)
    with database.sessions() as session:
        policy = AccessPolicy(database)
        # Require visibility first, so private/nonexistent/foreign KBs all retain 404.
        policy.require_knowledge_base(session, knowledge_base_id, action="read")
        capabilities = {"read": True, "write": False, "admin": False}
        for action in ("write", "admin"):
            try:
                policy.require_knowledge_base(session, knowledge_base_id, action=action)
                capabilities[action] = True
            except APIError as exc:
                # Only the existing readable-KB modification denial is a capability
                # result; revoked membership/visibility and outages must still fail.
                if exc.code != "knowledge_base_write_forbidden":
                    raise
        return KnowledgeBaseCapabilities(knowledge_base_id=knowledge_base_id, **capabilities)


@router.patch(
    "/knowledge-bases/{knowledge_base_id}",
    response_model=KnowledgeBaseInfo,
    summary="更新知识库名称和说明",
)
def update_knowledge_base(
    knowledge_base_id: UUID,
    body: KnowledgeBaseInput,
    request: Request,
) -> KnowledgeBaseInfo:
    database = _database(request)
    with database.sessions.begin() as session:
        row = AccessPolicy(database).require_knowledge_base(
            session, knowledge_base_id, action="admin"
        )
        row.name, row.description, row.updated_at = body.name, body.description, func.now()
        session.flush()
        session.refresh(row)
        return KnowledgeBaseInfo.model_validate(row)


@router.put(
    "/knowledge-bases/{knowledge_base_id}/members/{principal_id}",
    response_model=KnowledgeBaseGrant,
    summary="授予、修改或停用知识库成员权限",
)
def put_knowledge_base_member(
    knowledge_base_id: UUID,
    principal_id: UUID,
    body: KnowledgeBaseGrantInput,
    request: Request,
) -> KnowledgeBaseGrant:
    database = _database(request)
    context = current_scope(database)
    with database.sessions.begin() as session:
        AccessPolicy(database).require_knowledge_base(session, knowledge_base_id, action="admin")
        member = session.scalar(
            select(OrganizationMembershipRow)
            .join(PrincipalRow, PrincipalRow.id == OrganizationMembershipRow.principal_id)
            .where(
                OrganizationMembershipRow.organization_id == context.organization_id,
                OrganizationMembershipRow.principal_id == principal_id,
                OrganizationMembershipRow.active.is_(True),
                PrincipalRow.active.is_(True),
            )
        )
        if member is None:
            raise APIError(404, "organization_member_not_found", "目标主体不是当前组织的有效成员。")
        row = session.get(KnowledgeBaseMembershipRow, (knowledge_base_id, principal_id))
        if row is None:
            row = KnowledgeBaseMembershipRow(
                organization_id=context.organization_id,
                knowledge_base_id=knowledge_base_id,
                principal_id=principal_id,
                role=body.role,
                active=body.active,
            )
            session.add(row)
        else:
            row.role, row.active = body.role, body.active
        session.flush()
        return KnowledgeBaseGrant.model_validate(row)


@router.get(
    "/knowledge-bases/{knowledge_base_id}/members",
    response_model=list[KnowledgeBaseGrant],
    summary="列出知识库显式成员授权",
)
def list_knowledge_base_members(
    knowledge_base_id: UUID, request: Request
) -> list[KnowledgeBaseGrant]:
    database = _database(request)
    with database.sessions() as session:
        AccessPolicy(database).require_knowledge_base(session, knowledge_base_id, action="admin")
        rows = session.scalars(
            select(KnowledgeBaseMembershipRow)
            .where(KnowledgeBaseMembershipRow.knowledge_base_id == knowledge_base_id)
            .order_by(KnowledgeBaseMembershipRow.principal_id)
        )
        return [KnowledgeBaseGrant.model_validate(row) for row in rows]
