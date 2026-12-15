"""OIDC identity-to-scope binding against isolated PostgreSQL/S3, no IdP/model calls."""

from dataclasses import dataclass
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from sqlalchemy import func, select
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment

import app.main as main_module
from app.config import Settings
from app.database import OrganizationMembershipRow, PrincipalRow
from app.errors import APIError
from app.main import create_app

ISSUER = "https://identity.example.test/realms/docmind"


class VerifierDouble:
    def __init__(self, subjects):
        self.subjects = subjects
        self.calls = []
        self.checks = 0
        self.closed = False
        self.failure = None
        self.check_failure = None

    def verify(self, token):
        self.calls.append(token)
        if self.failure is not None:
            raise self.failure
        if token not in self.subjects:
            raise APIError(401, "auth_invalid_token", "无法验证访问令牌。")
        return SimpleNamespace(issuer=ISSUER, subject=self.subjects[token])

    def check(self):
        self.checks += 1
        if self.check_failure is not None:
            raise self.check_failure

    def close(self):
        self.closed = True


@dataclass
class IdentityEnvironment:
    scoped: object
    settings: Settings
    subjects: dict[str, str]


@pytest.fixture(scope="module")
def identities(scoped):
    subjects = {
        "token-admin": "subject-admin",
        "token-editor": "subject-editor",
        "token-reader": "subject-reader",
        "token-foreign": "subject-foreign",
        "token-orphan": "subject-orphan",
        "token-unknown": "subject-not-provisioned",
    }
    with scoped.service.database.sessions.begin() as session:
        for context, key in [
            (scoped.admin, "token-admin"),
            (scoped.editor, "token-editor"),
            (scoped.reader, "token-reader"),
            (scoped.admin_b, "token-foreign"),
        ]:
            row = session.get(PrincipalRow, context.principal_id)
            row.external_issuer = ISSUER
            row.external_subject = subjects[key]
        session.add(
            PrincipalRow(
                id=uuid4(),
                display_name="A 管理员",  # Display-name equality must not grant any membership.
                active=True,
                external_issuer=ISSUER,
                external_subject=subjects["token-orphan"],
            )
        )
    settings = scoped.settings.model_copy(
        update={
            "access_mode": "oidc",
            "oidc_issuer": ISSUER,
            "oidc_audience": "docmind-api",
            "oidc_client_id": "docmind-browser",
        }
    )
    return IdentityEnvironment(scoped, settings, subjects)


@pytest.fixture
def oidc_application(identities, monkeypatch):
    verifier = VerifierDouble(identities.subjects)
    monkeypatch.setattr(main_module, "KeycloakTokenVerifier", lambda settings: verifier)
    application = create_app(identities.settings, document_storage=identities.scoped.service)
    with TestClient(application) as client:
        yield client, application, verifier
    assert verifier.closed is True


def bearer(token="token-reader"):
    return {"Authorization": "Bearer " + token}


def test_verified_issuer_subject_maps_to_existing_principal_and_live_grants(
    identities, oidc_application
):
    client, _, verifier = oidc_application
    response = client.get("/api/v1/access/context", headers=bearer())
    assert response.status_code == 200, response.text
    result = response.json()
    scope = identities.scoped
    assert result["principal_id"] == str(scope.reader.principal_id)
    assert result["organization_id"] == str(scope.organization_a)
    assert result["organization_role"] == "member"
    assert result["knowledge_base_id"] is None
    assert result["default_knowledge_base_id"] is None
    assert result["visible_knowledge_base_ids"] == [str(scope.kb_a)]
    assert verifier.calls == ["token-reader"] and verifier.checks >= 1


def test_valid_identity_can_read_only_its_permitted_document(identities, oidc_application):
    client, _, _ = oidc_application
    documents = identities.scoped.documents
    allowed = client.get(f"/api/v1/documents/{documents['public']}", headers=bearer())
    denied = client.get(f"/api/v1/documents/{documents['foreign']}", headers=bearer())
    assert allowed.status_code == 200
    assert denied.status_code == 404 and denied.json()["error"]["code"] == "document_not_found"


def test_unknown_external_subject_is_never_automatically_enrolled(identities, oidc_application):
    client, _, _ = oidc_application
    database = identities.scoped.service.database
    with database.sessions() as session:
        before = session.scalar(select(func.count()).select_from(PrincipalRow))
    response = client.get("/api/v1/access/context", headers=bearer("token-unknown"))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "identity_not_provisioned"
    with database.sessions() as session:
        assert session.scalar(select(func.count()).select_from(PrincipalRow)) == before


def test_same_subject_from_different_issuer_does_not_resolve_existing_user(
    identities, oidc_application
):
    client, _, verifier = oidc_application
    verifier.verify = lambda token: SimpleNamespace(
        issuer="https://unrelated.example.test/realms/docmind",
        subject=identities.subjects["token-admin"],
    )
    response = client.get("/api/v1/access/context", headers=bearer("token-admin"))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "identity_not_provisioned"


def test_valid_login_without_organization_membership_is_denied(oidc_application):
    client, _, _ = oidc_application
    response = client.get("/api/v1/access/context", headers=bearer("token-orphan"))
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "organization_access_denied"


def test_still_valid_token_does_not_override_disabled_local_principal(identities, oidc_application):
    client, _, _ = oidc_application
    database = identities.scoped.service.database
    key = identities.scoped.reader.principal_id
    with database.sessions.begin() as session:
        session.get(PrincipalRow, key).active = False
    try:
        response = client.get("/api/v1/access/context", headers=bearer())
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "identity_not_provisioned"
    finally:
        with database.sessions.begin() as session:
            session.get(PrincipalRow, key).active = True


def test_multiple_memberships_require_explicit_organization_selector(identities, oidc_application):
    client, _, _ = oidc_application
    scoped = identities.scoped
    key = (scoped.organization_b, scoped.reader.principal_id)
    with scoped.service.database.sessions.begin() as session:
        session.add(
            OrganizationMembershipRow(
                organization_id=key[0], principal_id=key[1], role="member", active=True
            )
        )
    try:
        ambiguous = client.get("/api/v1/access/context", headers=bearer())
        assert ambiguous.status_code == 422
        assert ambiguous.json()["error"]["code"] == "organization_selection_required"
        for org in (scoped.organization_a, scoped.organization_b):
            selected = client.get(
                "/api/v1/access/context",
                headers=bearer() | {"X-DocMind-Organization-ID": str(org)},
            )
            assert selected.status_code == 200, selected.text
            assert selected.json()["organization_id"] == str(org)
            assert selected.json()["principal_id"] == str(scoped.reader.principal_id)
            assert selected.json()["default_knowledge_base_id"] is None
    finally:
        with scoped.service.database.sessions.begin() as session:
            session.delete(session.get(OrganizationMembershipRow, key))


def test_organization_selector_cannot_create_membership(identities, oidc_application):
    client, _, _ = oidc_application
    response = client.get(
        "/api/v1/access/context",
        headers=bearer() | {"X-DocMind-Organization-ID": str(identities.scoped.organization_b)},
    )
    assert response.status_code == 403


def test_token_roles_or_organization_claims_cannot_escalate_local_permissions(
    identities, oidc_application
):
    client, _, verifier = oidc_application
    verifier.verify = lambda token: SimpleNamespace(
        issuer=ISSUER,
        subject=identities.subjects["token-reader"],
        roles=["admin"],
        organization_id=str(identities.scoped.organization_b),
        preferred_username="admin",
    )
    response = client.post("/api/v1/knowledge-bases", headers=bearer(), json={"name": "forbidden"})
    assert response.status_code == 403


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": ""},
        {"Authorization": "Basic credentials"},
        {"Authorization": "Bearer"},
        {"Authorization": "Bearer "},
        {"Authorization": "Bearer token-reader another-token"},
    ],
)
def test_missing_or_malformed_authorization_has_bearer_challenge(oidc_application, headers):
    client, _, verifier = oidc_application
    response = client.get("/api/v1/access/context", headers=headers)
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert "token-reader" not in response.text and "credentials" not in response.text
    assert verifier.calls == []


def test_duplicate_authorization_headers_are_rejected_without_verification(oidc_application):
    client, _, verifier = oidc_application
    response = client.get(
        "/api/v1/access/context",
        headers=[("Authorization", "Bearer token-reader"), ("Authorization", "Bearer token-admin")],
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert verifier.calls == []


def test_invalid_token_content_is_refused_before_identity_database(
    identities, oidc_application, monkeypatch
):
    client, _, verifier = oidc_application

    def forbidden_database_read(*args, **kwargs):
        raise AssertionError("Invalid token must not reach principal lookup")

    monkeypatch.setattr(identities.scoped.service.database, "sessions", forbidden_database_read)
    response = client.get(
        "/api/v1/access/context",
        headers={"Authorization": "Bearer token-reader,token-admin"},
    )
    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert verifier.calls == ["token-reader,token-admin"]
    assert "token-reader" not in response.text


def test_authorization_scheme_is_case_insensitive(oidc_application):
    client, _, _ = oidc_application
    response = client.get(
        "/api/v1/access/context", headers={"Authorization": "bEaReR token-reader"}
    )
    assert response.status_code == 200


def test_query_and_cookie_tokens_do_not_authenticate_api_requests(oidc_application):
    client, _, verifier = oidc_application
    response = client.get(
        "/api/v1/access/context?access_token=token-admin",
        headers={"Cookie": "access_token=token-admin; Authorization=Bearer token-admin"},
    )
    assert response.status_code == 401
    assert verifier.calls == []


def test_oversized_authorization_is_refused_before_verifier(oidc_application):
    client, _, verifier = oidc_application
    response = client.get(
        "/api/v1/access/context", headers={"Authorization": "Bearer " + "a" * 16385}
    )
    assert response.status_code == 401
    assert verifier.calls == []


@pytest.mark.parametrize("status,code", [(401, "auth_invalid_token"), (503, "auth_unavailable")])
def test_verifier_failure_never_falls_back_to_local_development_actor(
    oidc_application, status, code
):
    client, _, verifier = oidc_application
    verifier.failure = APIError(status, code, "无法验证访问身份。")
    response = client.get("/api/v1/access/context", headers=bearer("token-admin"))
    assert response.status_code == status
    assert response.json()["error"]["code"] == code
    assert "principal_id" not in response.json()
    if status == 401:
        assert response.headers["www-authenticate"] == "Bearer"


def test_readiness_reports_auth_key_service_unavailable_without_disabling_auth(
    oidc_application,
):
    client, _, verifier = oidc_application
    healthy = client.get("/ready")
    assert healthy.status_code == 200
    verifier.check_failure = APIError(503, "auth_unavailable", "身份公钥服务暂不可用。")
    response = client.get("/ready")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "auth_unavailable"


def test_missing_initial_trust_keys_stop_startup_and_close_owned_verifier(identities, monkeypatch):
    verifier = VerifierDouble(identities.subjects)
    verifier.check_failure = APIError(503, "auth_unavailable", "身份公钥服务暂不可用。")
    monkeypatch.setattr(main_module, "KeycloakTokenVerifier", lambda settings: verifier)
    application = create_app(identities.settings, document_storage=identities.scoped.service)
    with pytest.raises(APIError) as failure, TestClient(application):
        raise AssertionError("A server without initial trust keys must not accept requests")
    assert failure.value.code == "auth_unavailable"
    assert verifier.closed is True


def test_openapi_documents_auth_code_flow_and_protected_operations(oidc_application):
    client, _, _ = oidc_application
    schema = client.get("/openapi.json").json()
    schemes = schema["components"]["securitySchemes"]
    names = [key for key, value in schemes.items() if value.get("type") == "oauth2"]
    assert len(names) == 1
    name = names[0]
    flow = schemes[name]["flows"]["authorizationCode"]
    assert flow["authorizationUrl"] == ISSUER + "/protocol/openid-connect/auth"
    assert flow["tokenUrl"] == ISSUER + "/protocol/openid-connect/token"
    for path in ["/api/v1/documents", "/api/v1/access/context", "/api/v1/answers"]:
        for operation in schema["paths"][path].values():
            assert any(name in requirement for requirement in operation.get("security", []))
    assert not schema["paths"]["/api/v1/documents/preview"]["post"].get("security")
    assert not schema["paths"]["/health"]["get"].get("security")
    docs = client.get("/docs").text
    assert '"usePkceWithAuthorizationCodeGrant": true' in docs
    assert '"persistAuthorization": false' in docs
    assert '"clientId": "docmind-browser"' in docs
    assert "clientSecret" not in docs


def config(**updates):
    return Settings(
        _env_file=None,
        **{
            "storage_enabled": True,
            "database_url": "postgresql+psycopg://docmind:fixture@127.0.0.1:15432/docmind",
            "s3_endpoint_url": "http://127.0.0.1:19000",
            "s3_access_key": "fixture",
            "s3_secret_key": "fixture",
            "access_mode": "oidc",
            "oidc_issuer": ISSUER,
            **updates,
        },
    )


@pytest.mark.parametrize(
    "issuer",
    [
        "http://identity.example.test/realms/docmind",
        "https://user:password@identity.example.test/realms/docmind",
        "https://identity.example.test/realms/docmind?redirect=elsewhere",
        "https://identity.example.test/realms/docmind#fragment",
        "file:///realms/docmind",
        "https:///realms/docmind",
    ],
)
def test_oidc_settings_reject_unsafe_issuer_urls(issuer):
    with pytest.raises(ValidationError):
        config(oidc_issuer=issuer)


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost", "[::1]"])
def test_only_explicit_loopback_http_exception_is_accepted(host):
    issuer = f"http://{host}:18080/realms/docmind"
    with pytest.raises(ValidationError):
        config(oidc_issuer=issuer)
    assert config(oidc_issuer=issuer, oidc_allow_loopback_http=True).oidc_issuer == issuer


def test_oidc_settings_require_persistent_identity_store():
    with pytest.raises(ValidationError):
        config(storage_enabled=False)
