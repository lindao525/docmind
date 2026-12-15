"""Server-trusted identity binding before FastAPI dispatches synchronous handlers."""

from dataclasses import dataclass, replace
from typing import Protocol
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.types import ASGIApp, Receive, Scope, Send

from app.access.context import AccessContext, access_scope
from app.access.policy import AccessPolicy
from app.config import Settings
from app.database import OrganizationMembershipRow, OrganizationRow, PrincipalRow
from app.errors import APIError, error_response
from app.observability.core import bind_verified_actor


class AccessProvider(Protocol):
    """Trusted server dependency; never populated directly from client identity headers."""

    def __call__(self, request: Request) -> AccessContext: ...


@dataclass(frozen=True)
class VerifiedPrincipal:
    """Identity only: deliberately carries no organization or knowledge-base grant."""

    principal_id: UUID
    verified_credential_expires_at: float | None = None


class LocalAccessProvider:
    def __init__(self, settings: Settings) -> None:
        self.context = AccessContext(
            principal_id=settings.local_actor_id,
            organization_id=settings.local_organization_id,
            default_knowledge_base_id=settings.local_knowledge_base_id,
        )

    def __call__(self, request: Request) -> AccessContext:
        if "authorization" in request.headers:
            raise APIError(
                401, "local_identity_required", "本机开发模式使用服务端固定身份，不接受登录令牌。"
            )
        return self.context


class OIDCAccessProvider:
    """Map a verified external identity to pre-provisioned local business grants."""

    def __init__(self, application, settings: Settings, verifier) -> None:
        self.application = application
        self.settings = settings
        self.verifier = verifier

    def resolve_identity(self, request: Request) -> VerifiedPrincipal:
        values = request.headers.getlist("authorization")
        if len(values) != 1:
            raise APIError(401, "auth_invalid_token", "请使用有效的 Bearer 访问令牌。")
        parts = values[0].split(" ")
        if (
            len(parts) != 2
            or parts[0].lower() != "bearer"
            or not parts[1]
            or any(c.isspace() for c in parts[1])
            or len(parts[1].encode("utf-8")) > self.settings.oidc_max_token_bytes
        ):
            raise APIError(401, "auth_invalid_token", "请使用有效的 Bearer 访问令牌。")
        identity = self.verifier.verify(parts[1])
        storage = self.application.state.document_storage
        database = getattr(storage, "database", None)
        if database is None:
            raise APIError(503, "auth_unavailable", "身份与权限数据库暂不可用。")
        try:
            with database.sessions() as session:
                principal = session.scalar(
                    select(PrincipalRow).where(
                        PrincipalRow.external_issuer == identity.issuer,
                        PrincipalRow.external_subject == identity.subject,
                    )
                )
                if principal is None or not principal.active:
                    # Never join accounts by display name/email, or enroll from token roles.
                    raise APIError(
                        403, "identity_not_provisioned", "当前登录身份尚未获准访问平台。"
                    )
                return VerifiedPrincipal(
                    principal.id,
                    getattr(identity, "verified_credential_expires_at", None),
                )
        except SQLAlchemyError as exc:
            raise APIError(503, "auth_unavailable", "身份与权限数据库暂不可用。") from exc

    def __call__(self, request: Request) -> AccessContext:
        identity = self.resolve_identity(request)
        organization = AccessContextMiddleware._selection(request, "x-docmind-organization-id")
        database = self.application.state.document_storage.database
        try:
            with database.sessions() as session:
                statement = (
                    select(OrganizationMembershipRow.organization_id)
                    .join(
                        OrganizationRow,
                        OrganizationMembershipRow.organization_id == OrganizationRow.id,
                    )
                    .where(
                        OrganizationMembershipRow.principal_id == identity.principal_id,
                        OrganizationMembershipRow.active.is_(True),
                        OrganizationRow.active.is_(True),
                    )
                )
                if organization is not None:
                    statement = statement.where(
                        OrganizationMembershipRow.organization_id == organization
                    )
                organizations = list(
                    session.scalars(statement.order_by(OrganizationRow.id).limit(2))
                )
                if not organizations:
                    raise APIError(
                        403, "organization_access_denied", "当前身份没有所选组织的有效成员权限。"
                    )
                if len(organizations) != 1:
                    raise APIError(
                        422,
                        "organization_selection_required",
                        "当前身份属于多个组织，请用组织选择请求头明确当前组织。",
                    )
                # An upload must select an authorized target; the local development default
                # never leaks into a real user's authenticated context.
                return AccessContext(
                    identity.principal_id,
                    organizations[0],
                    verified_credential_expires_at=identity.verified_credential_expires_at,
                )
        except SQLAlchemyError as exc:
            raise APIError(503, "auth_unavailable", "身份与权限数据库暂不可用。") from exc


class AccessContextMiddleware:
    """Keep ContextVar binding outside threadpool work and reset after each request."""

    def __init__(
        self,
        app: ASGIApp,
        application,
        settings: Settings,
        provider: AccessProvider | None = None,
    ) -> None:
        self.app = app
        self.application = application
        self.provider = provider
        self.dynamic_provider = provider is None and settings.access_mode == "oidc"
        if provider is None and settings.access_mode == "local":
            self.provider = LocalAccessProvider(settings)

    @staticmethod
    def _protected(scope: Scope) -> bool:
        path, method = scope["path"], scope["method"]
        return path.startswith("/api/") and not (
            path == "/api/v1/documents/preview" and method == "POST"
        )

    @staticmethod
    def _selection(request: Request, header: str) -> UUID | None:
        values = request.headers.getlist(header)
        if len(values) > 1:
            raise APIError(400, "invalid_scope_selector", "组织或知识库选择请求头不能重复。")
        if not values:
            return None
        try:
            return UUID(values[0])
        except (ValueError, AttributeError) as exc:
            raise APIError(
                400, "invalid_scope_selector", "组织或知识库选择请求头必须为 UUID。"
            ) from exc

    @staticmethod
    def _session_bootstrap(request: Request) -> bool:
        return request.method == "GET" and request.url.path == "/api/v1/access/session"

    def _resolve(self, request: Request) -> AccessContext | VerifiedPrincipal:
        for header in request.headers:
            lowered = header.lower()
            if lowered in {"x-user-id", "x-principal-id", "x-actor-id"} or lowered.startswith(
                ("x-docmind-user", "x-docmind-principal", "x-docmind-actor")
            ):
                raise APIError(
                    400, "untrusted_identity_header", "客户端身份请求头不能作为可信身份。"
                )
        provider = (
            getattr(self.application.state, "access_provider", None)
            if self.dynamic_provider
            else self.provider
        )
        if provider is None:
            raise APIError(
                401, "access_context_required", "数据访问尚未启用，请配置可信身份提供方。"
            )
        bootstrap = self._session_bootstrap(request)
        if bootstrap and isinstance(provider, OIDCAccessProvider):
            identity = provider.resolve_identity(request)
        else:
            context = provider(request)
            if not isinstance(context, AccessContext):
                raise RuntimeError("AccessProvider must return an AccessContext")
            identity = VerifiedPrincipal(
                context.principal_id, context.verified_credential_expires_at
            )
        if bootstrap:
            # This identity is consumed only by the exact session handler. It is never
            # bound as an AccessContext, so it cannot authorize business operations.
            database = getattr(self.application.state.document_storage, "database", None)
            if database is None:
                raise APIError(503, "scope_store_unavailable", "会话引导需要可用的权限数据库。")
            with database.sessions() as session:
                principal = session.get(PrincipalRow, identity.principal_id)
                if principal is None or not principal.active:
                    raise APIError(
                        403, "identity_not_provisioned", "当前登录身份尚未获准访问平台。"
                    )
                membership = session.scalar(
                    select(OrganizationMembershipRow.organization_id)
                    .join(OrganizationRow)
                    .where(
                        OrganizationMembershipRow.principal_id == identity.principal_id,
                        OrganizationMembershipRow.active.is_(True),
                        OrganizationRow.active.is_(True),
                    )
                    .limit(1)
                )
                if membership is None:
                    raise APIError(
                        403, "organization_access_denied", "当前身份没有有效的组织成员权限。"
                    )
            request.state.verified_principal = identity
            return identity
        if not isinstance(context, AccessContext):
            raise RuntimeError("AccessProvider must return an AccessContext")
        organization = self._selection(request, "x-docmind-organization-id")
        knowledge_base = self._selection(request, "x-docmind-knowledge-base-id")
        if organization is not None and organization != context.organization_id:
            # Changing organizations must never also inherit an unrelated default KB.
            context = replace(context, organization_id=organization, default_knowledge_base_id=None)
        if knowledge_base is not None:
            # A trusted provider may deliberately limit the scope to one knowledge base.
            if (
                context.knowledge_base_id is not None
                and context.knowledge_base_id != knowledge_base
            ):
                raise APIError(404, "knowledge_base_not_found", "知识库不存在或当前主体不可访问。")
            context = replace(context, knowledge_base_id=knowledge_base)
        storage = self.application.state.document_storage
        database = getattr(storage, "database", None)
        if database is None:
            if organization is not None or knowledge_base is not None:
                raise APIError(
                    503, "scope_store_unavailable", "选择组织或知识库需要可用的权限数据库。"
                )
            # Only an explicitly injected trusted provider can serve mock-only adapters.
            if isinstance(provider, LocalAccessProvider):
                raise APIError(503, "scope_store_unavailable", "本机开发身份需要可用的权限数据库。")
            return context
        with access_scope(context), database.sessions() as session:
            policy = AccessPolicy(database)
            policy.require_organization(session)
            if context.knowledge_base_id is not None:
                policy.require_knowledge_base(session, context.knowledge_base_id)
        return context

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._protected(scope):
            await self.app(scope, receive, send)
            return
        try:
            context = await run_in_threadpool(self._resolve, Request(scope))
        except APIError as exc:
            response = error_response(exc.status_code, exc.code, exc.message, exc.context)
            if exc.headers:
                response.headers.update(exc.headers)
            if exc.status_code == 401:
                response.headers["WWW-Authenticate"] = "Bearer"
            await response(scope, receive, send)
            return
        except SQLAlchemyError:
            await error_response(503, "auth_unavailable", "身份与权限数据库暂不可用。")(
                scope, receive, send
            )
            return
        # Only the successfully resolved server identity is eligible for the
        # HMAC actor reference. Rejected/public requests never acquire an actor.
        if isinstance(context, VerifiedPrincipal):
            await self.app(scope, receive, send)
            return
        with access_scope(context), bind_verified_actor(context):
            await self.app(scope, receive, send)
