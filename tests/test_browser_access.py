"""Browser bootstrap/capabilities: real PostgreSQL grants and local RSA/JWKS, no IdP/S3/model."""

from contextlib import contextmanager
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from test_oidc_tokens import ISSUER, claims, signed
from test_oidc_tokens import factory as factory
from test_oidc_tokens import keys as keys

from app.access.context import current_scope
from app.access.http import AccessContextMiddleware, OIDCAccessProvider
from app.access.router import router
from app.config import Settings
from app.database import (
    Base,
    Database,
    KnowledgeBaseMembershipRow,
    KnowledgeBaseRow,
    OrganizationMembershipRow,
    OrganizationRow,
    PrincipalRow,
)
from app.errors import APIError, register_error_handlers


@pytest.fixture(scope="module")
def grants():
    configured = Settings()
    # These tests use PostgreSQL only; storage_enabled also requires S3 and is
    # deliberately false in the PostgreSQL-only CI job.
    if configured.database_url is None or configured.postgres_admin_password is None:
        pytest.skip(
            "Browser access integration requires PostgreSQL URL and schema admin credentials"
        )
    assert make_url(configured.database_url.get_secret_value()).drivername == "postgresql+psycopg"
    admin_url = make_url(configured.database_url.get_secret_value()).set(
        username="docmind_admin",
        password=configured.postgres_admin_password.get_secret_value(),
    )
    administration = create_engine(admin_url, connect_args={"connect_timeout": 5})
    schema = "docmind_browser_" + uuid4().hex
    with administration.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}" AUTHORIZATION docmind'))
    engine = create_engine(
        configured.database_url.get_secret_value(),
        connect_args={"options": f"-csearch_path={schema}", "connect_timeout": 5},
    )
    database = Database("", engine=engine)
    ids = {
        name: uuid4()
        for name in (
            "org_a",
            "org_b",
            "org_disabled",
            "org_inactive_member",
            "kb_a",
            "kb_b",
            "kb_private",
            "admin",
            "editor",
            "reader",
            "multi",
            "disabled",
            "orphan",
            "inactive_member",
            "inactive_org",
        )
    }
    try:
        Base.metadata.create_all(
            engine,
            tables=[
                OrganizationRow.__table__,
                PrincipalRow.__table__,
                OrganizationMembershipRow.__table__,
                KnowledgeBaseRow.__table__,
                KnowledgeBaseMembershipRow.__table__,
            ],
        )
        with database.sessions.begin() as session:
            for name in ("org_a", "org_b", "org_disabled", "org_inactive_member"):
                session.add(OrganizationRow(id=ids[name], name=name, active=name != "org_disabled"))
            for name in (
                "admin",
                "editor",
                "reader",
                "multi",
                "disabled",
                "orphan",
                "inactive_member",
                "inactive_org",
            ):
                session.add(
                    PrincipalRow(
                        id=ids[name],
                        display_name="测试 " + name,
                        active=name != "disabled",
                        external_issuer=ISSUER,
                        external_subject=name,
                    )
                )
            session.flush()
            for principal, org, role, active in (
                ("admin", "org_a", "admin", True),
                ("editor", "org_a", "member", True),
                ("reader", "org_a", "member", True),
                ("multi", "org_a", "member", True),
                ("multi", "org_b", "admin", True),
                ("multi", "org_disabled", "member", True),
                ("multi", "org_inactive_member", "member", False),
                ("disabled", "org_a", "member", True),
                ("inactive_member", "org_a", "member", False),
                ("inactive_org", "org_disabled", "member", True),
            ):
                session.add(
                    OrganizationMembershipRow(
                        principal_id=ids[principal],
                        organization_id=ids[org],
                        role=role,
                        active=active,
                    )
                )
            for kb, org in (("kb_a", "org_a"), ("kb_b", "org_b"), ("kb_private", "org_a")):
                session.add(
                    KnowledgeBaseRow(
                        id=ids[kb],
                        organization_id=ids[org],
                        name=kb,
                        description="虚构权限验证",
                        active=True,
                    )
                )
            session.flush()
            for principal in ("reader", "editor"):
                session.add(
                    KnowledgeBaseMembershipRow(
                        organization_id=ids["org_a"],
                        knowledge_base_id=ids["kb_a"],
                        principal_id=ids[principal],
                        role=principal,
                        active=True,
                    )
                )
        yield SimpleNamespace(database=database, **ids)
    finally:
        database.close()
        with administration.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        administration.dispose()


@pytest.fixture
def browser(grants, factory, keys):
    verifier, _ = factory()
    settings = Settings(_env_file=None).model_copy(update={"access_mode": "oidc"})
    application = FastAPI()
    application.state.document_storage = SimpleNamespace(database=grants.database)
    application.state.access_provider = OIDCAccessProvider(application, settings, verifier)
    application.add_middleware(AccessContextMiddleware, application=application, settings=settings)
    register_error_handlers(application)
    application.include_router(router)

    def headers(subject="reader", **extra):
        return {"Authorization": "Bearer " + signed(keys[0], payload=claims(sub=subject)), **extra}

    with TestClient(application) as client:
        yield SimpleNamespace(client=client, app=application, headers=headers, keys=keys)


def test_multi_organization_session_returns_only_live_self_memberships(browser, grants):
    response = browser.client.get("/api/v1/access/session", headers=browser.headers("multi"))
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["principal_id"] == str(grants.multi)
    assert body["display_name"] == "测试 multi"
    assert {org["id"]: org["role"] for org in body["organizations"]} == {
        str(grants.org_a): "member",
        str(grants.org_b): "admin",
    }
    assert all(set(org) == {"id", "name", "role"} for org in body["organizations"])
    with pytest.raises(APIError, match="401"):
        current_scope()


@pytest.mark.parametrize(
    "path",
    [
        "/api/v1/access/context",
        "/api/v1/organizations",
        "/api/v1/knowledge-bases",
        "/api/v1/access/session/",
    ],
)
def test_other_api_paths_still_require_unique_organization(browser, path):
    response = browser.client.get(path, headers=browser.headers("multi"), follow_redirects=False)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "organization_selection_required"


def test_only_get_session_can_bootstrap(browser):
    response = browser.client.post("/api/v1/access/session", headers=browser.headers("multi"))
    assert response.status_code == 422


@pytest.mark.parametrize(
    "subject,code",
    [
        ("unbound", "identity_not_provisioned"),
        ("disabled", "identity_not_provisioned"),
        ("orphan", "organization_access_denied"),
        ("inactive_member", "organization_access_denied"),
        ("inactive_org", "organization_access_denied"),
    ],
)
def test_session_requires_prebound_active_identity_and_membership(browser, subject, code):
    response = browser.client.get("/api/v1/access/session", headers=browser.headers(subject))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == code


@pytest.mark.parametrize("authorization", [None, "Basic nope", "Bearer invalid"])
def test_missing_or_invalid_session_token_fails_before_database(
    browser, grants, monkeypatch, authorization
):
    def forbidden(*args, **kwargs):
        raise AssertionError("Unverified token must not query the permissions database")

    monkeypatch.setattr(grants.database, "sessions", forbidden)
    response = browser.client.get(
        "/api/v1/access/session",
        headers={} if authorization is None else {"Authorization": authorization},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


def test_bad_signature_session_token_fails_before_database(browser, grants, monkeypatch):
    token = signed(browser.keys[1], payload=claims(sub="admin"))

    def forbidden(*args, **kwargs):
        raise AssertionError("Bad signature must not query the permissions database")

    monkeypatch.setattr(grants.database, "sessions", forbidden)
    response = browser.client.get(
        "/api/v1/access/session", headers={"Authorization": "Bearer " + token}
    )
    assert response.status_code == 401


@pytest.mark.parametrize("header", ["X-User-ID", "X-DocMind-Principal-ID"])
def test_session_rejects_client_identity_spoofing(browser, grants, header):
    response = browser.client.get(
        "/api/v1/access/session", headers=browser.headers(**{header: str(grants.admin)})
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "untrusted_identity_header"


def test_bootstrap_selectors_do_not_expand_or_limit_membership_list(browser, grants):
    response = browser.client.get(
        "/api/v1/access/session",
        headers=browser.headers(
            **{
                "X-DocMind-Organization-ID": str(grants.org_b),
                "X-DocMind-Knowledge-Base-ID": str(grants.kb_b),
            }
        ),
    )
    assert response.status_code == 200
    assert [org["id"] for org in response.json()["organizations"]] == [str(grants.org_a)]
    denied = browser.client.get(
        "/api/v1/knowledge-bases",
        headers=browser.headers(**{"X-DocMind-Organization-ID": str(grants.org_b)}),
    )
    assert denied.status_code == 403


@pytest.mark.parametrize(
    "subject,write,admin",
    [
        ("reader", False, False),
        ("editor", True, False),
        ("admin", True, True),
    ],
)
def test_capabilities_reuse_effective_server_policy(browser, grants, subject, write, admin):
    response = browser.client.get(
        f"/api/v1/knowledge-bases/{grants.kb_a}/capabilities", headers=browser.headers(subject)
    )
    assert response.status_code == 200, response.text
    assert response.json() == {
        "knowledge_base_id": str(grants.kb_a),
        "read": True,
        "write": write,
        "admin": admin,
    }
    # The same readable editor/reader still cannot administer the KB after introspection.
    if not admin:
        forbidden = browser.client.patch(
            f"/api/v1/knowledge-bases/{grants.kb_a}",
            headers=browser.headers(subject),
            json={"name": "不能修改"},
        )
        assert forbidden.status_code == 403


@pytest.mark.parametrize("target", ["kb_b", "kb_private", "missing"])
def test_capabilities_do_not_reveal_foreign_private_or_missing_kb(browser, grants, target):
    identifier = uuid4() if target == "missing" else getattr(grants, target)
    response = browser.client.get(
        f"/api/v1/knowledge-bases/{identifier}/capabilities", headers=browser.headers()
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "knowledge_base_not_found"
    assert "read" not in response.json()


def test_capabilities_respect_selected_kb_restriction(browser, grants):
    response = browser.client.get(
        f"/api/v1/knowledge-bases/{grants.kb_a}/capabilities",
        headers=browser.headers("admin", **{"X-DocMind-Knowledge-Base-ID": str(grants.kb_private)}),
    )
    assert response.status_code == 404


@contextmanager
def local_client(grants, actor):
    settings = Settings(_env_file=None).model_copy(
        update={
            "access_mode": "local",
            "local_actor_id": actor,
            "local_organization_id": grants.org_a,
            "local_knowledge_base_id": grants.kb_a,
        }
    )
    application = FastAPI()
    application.state.document_storage = SimpleNamespace(database=grants.database)
    application.add_middleware(AccessContextMiddleware, application=application, settings=settings)
    register_error_handlers(application)
    application.include_router(router)
    with TestClient(application) as client:
        yield client


def test_local_session_uses_real_server_identity_and_rejects_token_and_spoofing(grants):
    with local_client(grants, grants.multi) as client:
        response = client.get("/api/v1/access/session")
        assert response.status_code == 200, response.text
        assert response.json()["principal_id"] == str(grants.multi)
        assert len(response.json()["organizations"]) == 2
        assert (
            client.get(
                "/api/v1/access/session", headers={"Authorization": "Bearer anything"}
            ).status_code
            == 401
        )
        assert (
            client.get(
                "/api/v1/access/session", headers={"X-Actor-ID": str(grants.admin)}
            ).status_code
            == 400
        )
    with local_client(grants, grants.disabled) as client:
        assert client.get("/api/v1/access/session").status_code == 403


def test_closed_mode_session_stays_closed(grants):
    application = FastAPI()
    application.state.document_storage = SimpleNamespace(database=grants.database)
    application.add_middleware(
        AccessContextMiddleware, application=application, settings=Settings(_env_file=None)
    )
    register_error_handlers(application)
    application.include_router(router)
    with TestClient(application) as client:
        response = client.get("/api/v1/access/session")
        assert response.status_code == 401
