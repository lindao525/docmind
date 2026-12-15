"""Explicit trusted scope; absence never becomes an anonymous administrator."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING
from uuid import UUID

from app.errors import APIError

if TYPE_CHECKING:
    from app.database import Database

LEGACY_ORGANIZATION_ID = UUID("00000000-0000-4000-8000-000000000001")
LEGACY_KNOWLEDGE_BASE_ID = UUID("00000000-0000-4000-8000-000000000002")
LOCAL_PRINCIPAL_ID = UUID("00000000-0000-4000-8000-000000000003")


@dataclass(frozen=True)
class AccessContext:
    principal_id: UUID
    organization_id: UUID
    knowledge_base_id: UUID | None = None
    default_knowledge_base_id: UUID | None = None
    verified_credential_expires_at: float | None = None


_scope: ContextVar[AccessContext | None] = ContextVar("docmind_access_scope", default=None)


@contextmanager
def access_scope(context: AccessContext) -> Iterator[AccessContext]:
    """Bind verified identity/routing for this call and reliably restore its parent."""
    if not isinstance(context, AccessContext):
        raise TypeError("access_scope requires an AccessContext")
    token = _scope.set(context)
    try:
        yield context
    finally:
        _scope.reset(token)


def current_scope(database: "Database | None" = None) -> AccessContext:
    context = _scope.get()
    if context is None and database is not None:
        context = getattr(database, "access_context", None)
    if not isinstance(context, AccessContext):
        raise APIError(401, "access_context_required", "缺少可信访问上下文，请先完成身份验证。")
    return context


def legacy_context() -> AccessContext:
    """Explicit local migration/example actor; policy still verifies database grants."""
    return AccessContext(
        principal_id=LOCAL_PRINCIPAL_ID,
        organization_id=LEGACY_ORGANIZATION_ID,
        default_knowledge_base_id=LEGACY_KNOWLEDGE_BASE_ID,
    )
