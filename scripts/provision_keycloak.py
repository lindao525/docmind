"""Provision only marked local fictional IdP fixtures and explicit database bindings.

This is a trusted operator tool. It never enrolls users by email or token roles,
never rewrites document ownership, and never prints passwords or bearer tokens.
"""

import json
from pathlib import Path
from uuid import UUID

from dotenv import dotenv_values
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import (
    LEGACY_KNOWLEDGE_BASE_ID,
    LEGACY_ORGANIZATION_ID,
    LOCAL_PRINCIPAL_ID,
)
from app.config import Settings
from app.database import (
    Database,
    KnowledgeBaseMembershipRow,
    KnowledgeBaseRow,
    OrganizationMembershipRow,
    OrganizationRow,
    PrincipalRow,
)
from app.evaluation.artifacts import write_json
from scripts.keycloak_demo import KeycloakAdmin, KeycloakDemoError

ROOT = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:18080"
ISSUER = BASE + "/realms/docmind"
MANAGED = "lesson17-local"
MARKER = "docmind-managed-by"
ROLES = ("admin", "editor", "reader", "outsider")
BOREALIS_ORGANIZATION_ID = UUID("00000000-0000-4000-8000-000000000101")
PRIVATE_KNOWLEDGE_BASE_ID = UUID("00000000-0000-4000-8000-000000000102")
BOREALIS_KNOWLEDGE_BASE_ID = UUID("00000000-0000-4000-8000-000000000103")
PRINCIPAL_IDS = {
    "admin": LOCAL_PRINCIPAL_ID,
    "editor": UUID("00000000-0000-4000-8000-000000000104"),
    "reader": UUID("00000000-0000-4000-8000-000000000105"),
    "outsider": UUID("00000000-0000-4000-8000-000000000106"),
}


def realm_spec():
    return {
        "realm": "docmind",
        "displayName": "DocMind local fictional accounts",
        "enabled": True,
        "sslRequired": "none",  # Explicit loopback-only installation, never public deployment.
        "registrationAllowed": False,
        "registrationEmailAsUsername": False,
        "editUsernameAllowed": False,
        "loginWithEmailAllowed": False,
        "duplicateEmailsAllowed": False,
        "rememberMe": False,
        "verifyEmail": False,
        "resetPasswordAllowed": False,
        "bruteForceProtected": True,
        "permanentLockout": False,
        "maxFailureWaitSeconds": 60,
        "failureFactor": 5,
        "accessTokenLifespan": 120,
        "revokeRefreshToken": True,
        "refreshTokenMaxReuse": 0,
        "ssoSessionIdleTimeout": 1800,
        "ssoSessionMaxLifespan": 36000,
        "defaultSignatureAlgorithm": "RS256",
        "attributes": {MARKER: MANAGED},
    }


def client_specs():
    common = {
        "protocol": "openid-connect",
        "enabled": True,
        "implicitFlowEnabled": False,
        "directAccessGrantsEnabled": False,
        "serviceAccountsEnabled": False,
        "fullScopeAllowed": False,
    }
    return [
        {
            **common,
            "clientId": "docmind-browser",
            "name": "DocMind browser and local authorization-code verification",
            "publicClient": True,
            "standardFlowEnabled": True,
            "redirectUris": [
                "http://127.0.0.1:18000/docs/oauth2-redirect",
                "http://127.0.0.1:18765/callback",
                "http://127.0.0.1:5173/auth/callback",
            ],
            "webOrigins": [
                "http://127.0.0.1:18000",
                "http://127.0.0.1:18765",
                "http://127.0.0.1:5173",
            ],
            "attributes": {
                MARKER: MANAGED,
                "pkce.code.challenge.method": "S256",
                "post.logout.redirect.uris": "http://127.0.0.1:5173/",
            },
            "protocolMappers": [
                {
                    "name": "docmind-api-audience",
                    "protocol": "openid-connect",
                    "protocolMapper": "oidc-audience-mapper",
                    "consentRequired": False,
                    "config": {
                        "included.client.audience": "docmind-api",
                        "id.token.claim": "false",
                        "access.token.claim": "true",
                        "introspection.token.claim": "true",
                    },
                }
            ],
        },
        {
            **common,
            "clientId": "docmind-api",
            "name": "DocMind API resource audience",
            "publicClient": False,
            "bearerOnly": True,
            "standardFlowEnabled": False,
            "attributes": {MARKER: MANAGED},
        },
    ]


def user_spec(role, password=None):
    if role not in ROLES:
        raise KeycloakDemoError("Unknown local demo role")
    username = "dm-" + role
    result = {
        "username": username,
        "firstName": "DocMind",
        "lastName": role.title(),
        "email": username + "@docmind.invalid",
        "emailVerified": True,
        "enabled": True,
        "requiredActions": [],
        "attributes": {MARKER: [MANAGED]},
    }
    if password is not None:
        if not isinstance(password, str) or len(password) < 20:
            raise KeycloakDemoError("Local demo password is missing or too short")
        result["credentials"] = [{"type": "password", "value": password, "temporary": False}]
    return result


def _managed(value):
    if not isinstance(value, dict) or not isinstance(value.get("attributes", {}), dict):
        return False
    marker = value.get("attributes", {}).get(MARKER)
    return marker == MANAGED or marker == [MANAGED]


def _ensure_user_profile_marker(admin):
    """Declare an admin-only attribute; Keycloak discards undefined user attributes."""
    endpoint = "/admin/realms/docmind/users/profile"
    profile = admin.request("GET", endpoint)
    if not isinstance(profile, dict) or not isinstance(profile.get("attributes"), list):
        raise KeycloakDemoError("Invalid local user-profile configuration")
    attributes = profile["attributes"]
    if any(not isinstance(attribute, dict) for attribute in attributes):
        raise KeycloakDemoError("Invalid local user-profile attribute")
    matches = [attribute for attribute in attributes if attribute.get("name") == MARKER]
    if len(matches) > 1:
        raise KeycloakDemoError("Ambiguous provisioning-marker user-profile definition")
    if matches:
        permissions = matches[0].get("permissions", {})
        if (
            not isinstance(permissions, dict)
            or permissions.get("view") != ["admin"]
            or permissions.get("edit") != ["admin"]
        ):
            raise KeycloakDemoError("Provisioning marker must remain administrator-only")
    marker = {
        "name": MARKER,
        "displayName": "DocMind local provisioning ownership",
        "permissions": {"view": ["admin"], "edit": ["admin"]},
        "multivalued": False,
        "validations": {"options": {"options": [MANAGED]}},
    }
    # Preserve all other profile fields/groups. Unmanaged attributes stay disabled;
    # the browser user cannot edit or attach the ownership marker to another account.
    profile["attributes"] = [
        attribute for attribute in attributes if attribute.get("name") != MARKER
    ]
    profile["attributes"].append(marker)
    # Keycloak 26.8.1 represents Disabled with null. Its Java enum contains only
    # ENABLED/ADMIN_VIEW/ADMIN_EDIT; the string "DISABLED" is rejected by REST.
    profile["unmanagedAttributePolicy"] = None
    admin.request("PUT", endpoint, json=profile)


def provision_realm(admin, passwords):
    """Create/update only this tool's marked realm; preserve existing user passwords."""
    if set(passwords) != set(ROLES):
        raise KeycloakDemoError("All four local demo passwords must be configured")
    realms = admin.request("GET", "/admin/realms")
    if not isinstance(realms, list):
        raise KeycloakDemoError("Invalid realm administration response")
    existing = [item for item in realms if item.get("realm") == "docmind"]
    if len(existing) > 1:
        raise KeycloakDemoError("Ambiguous local realm")
    if existing:
        current = admin.request("GET", "/admin/realms/docmind")
        if not _managed(current):
            raise KeycloakDemoError("Refusing to take over an unmarked realm")
        admin.request("PUT", "/admin/realms/docmind", json=realm_spec())
    else:
        admin.request("POST", "/admin/realms", json=realm_spec())

    for specification in client_specs():
        clients = admin.request(
            "GET", "/admin/realms/docmind/clients", params={"clientId": specification["clientId"]}
        )
        if not isinstance(clients, list) or any(not isinstance(item, dict) for item in clients):
            raise KeycloakDemoError("Invalid client administration response")
        matches = [item for item in clients if item.get("clientId") == specification["clientId"]]
        if len(matches) > 1:
            raise KeycloakDemoError("Ambiguous local client")
        if matches:
            current = matches[0]
            if not _managed(current):
                raise KeycloakDemoError("Refusing to take over an unmarked client")
            admin.request(
                "PUT", "/admin/realms/docmind/clients/" + current["id"], json=specification
            )
        else:
            admin.request("POST", "/admin/realms/docmind/clients", json=specification)

    _ensure_user_profile_marker(admin)

    subjects = {}
    for role in ROLES:
        username = "dm-" + role
        users = admin.request(
            "GET",
            "/admin/realms/docmind/users",
            params={"username": username, "exact": "true", "briefRepresentation": "false"},
        )
        if not isinstance(users, list) or any(not isinstance(item, dict) for item in users):
            raise KeycloakDemoError("Invalid user administration response")
        matches = [user for user in users if user.get("username") == username]
        if len(matches) > 1:
            raise KeycloakDemoError("Ambiguous local user")
        if not matches:
            admin.request(
                "POST", "/admin/realms/docmind/users", json=user_spec(role, passwords[role])
            )
            users = admin.request(
                "GET",
                "/admin/realms/docmind/users",
                params={"username": username, "exact": "true", "briefRepresentation": "false"},
            )
            if not isinstance(users, list) or any(not isinstance(item, dict) for item in users):
                raise KeycloakDemoError("Invalid created-user administration response")
            matches = [user for user in users if user.get("username") == username]
        if len(matches) != 1 or not _managed(matches[0]):
            raise KeycloakDemoError("Refusing to bind an unmarked local user")
        user = matches[0]
        if not user.get("enabled") or user.get("requiredActions"):
            raise KeycloakDemoError("Existing local user is disabled or requires operator action")
        subject = user.get("id")
        if not isinstance(subject, str) or not 1 <= len(subject) <= 255:
            raise KeycloakDemoError("Invalid local user subject")
        subjects[role] = subject
    if len(set(subjects.values())) != len(ROLES):
        raise KeycloakDemoError("Local subjects must remain distinct")
    return subjects


def _require(condition, message):
    if not condition:
        raise KeycloakDemoError(message)


def provision_database(database, subjects, issuer=ISSUER):
    """Explicit operator-only binding. No automatic enrollment or metadata merging."""
    _require(issuer == ISSUER, "This provisioning tool is restricted to its local issuer")
    _require(set(subjects) == set(ROLES), "Expected exactly four explicit demo identities")
    _require(
        all(isinstance(value, str) and 1 <= len(value) <= 255 for value in subjects.values())
        and len(set(subjects.values())) == len(ROLES),
        "Invalid or duplicate explicit subjects",
    )
    users = {}
    with database.sessions.begin() as session:
        legacy_org = session.get(OrganizationRow, LEGACY_ORGANIZATION_ID)
        legacy_kb = session.get(KnowledgeBaseRow, LEGACY_KNOWLEDGE_BASE_ID)
        _require(
            legacy_org is not None
            and legacy_org.active
            and legacy_kb is not None
            and legacy_kb.active
            and legacy_kb.organization_id == LEGACY_ORGANIZATION_ID,
            "Lesson 16 historical organization and knowledge base must exist and be active",
        )
        org = session.get(OrganizationRow, BOREALIS_ORGANIZATION_ID)
        if org is None:
            session.add(
                OrganizationRow(
                    id=BOREALIS_ORGANIZATION_ID, name="虚构北辰组织（第17课）", active=True
                )
            )
            session.flush()
        else:
            _require(
                org.active and org.name == "虚构北辰组织（第17课）",
                "Existing organization conflicts with the explicit demo destination",
            )
        for kb_id, organization_id, name in [
            (PRIVATE_KNOWLEDGE_BASE_ID, LEGACY_ORGANIZATION_ID, "虚构董事会私有库（第17课）"),
            (BOREALIS_KNOWLEDGE_BASE_ID, BOREALIS_ORGANIZATION_ID, "虚构北辰预算库（第17课）"),
        ]:
            kb = session.get(KnowledgeBaseRow, kb_id)
            if kb is None:
                session.add(
                    KnowledgeBaseRow(
                        id=kb_id,
                        organization_id=organization_id,
                        name=name,
                        description="第17课真实身份权限验收的虚构资料范围。",
                        active=True,
                    )
                )
                session.flush()
            else:
                _require(
                    kb.organization_id == organization_id and kb.active and kb.name == name,
                    "Existing knowledge base conflicts with explicit demo ownership",
                )
        for role in ROLES:
            principal_id, subject = PRINCIPAL_IDS[role], subjects[role]
            current = session.get(PrincipalRow, principal_id)
            collision = session.scalar(
                select(PrincipalRow).where(
                    PrincipalRow.external_issuer == issuer, PrincipalRow.external_subject == subject
                )
            )
            _require(
                collision is None or collision.id == principal_id,
                "Issuer/subject is already bound to another principal",
            )
            if current is None:
                current = PrincipalRow(
                    id=principal_id,
                    display_name="虚构课程身份 " + role,
                    active=True,
                    external_issuer=issuer,
                    external_subject=subject,
                )
                session.add(current)
            else:
                _require(current.active, "Existing principal is disabled")
                _require(
                    (current.external_issuer is None and current.external_subject is None)
                    or (current.external_issuer == issuer and current.external_subject == subject),
                    "Existing principal has a different external identity; review required",
                )
                current.external_issuer, current.external_subject = issuer, subject
            session.flush()
            organization_id = (
                BOREALIS_ORGANIZATION_ID if role == "outsider" else LEGACY_ORGANIZATION_ID
            )
            organization_role = "admin" if role in {"admin", "outsider"} else "member"
            member = session.get(OrganizationMembershipRow, (organization_id, principal_id))
            if member is None:
                session.add(
                    OrganizationMembershipRow(
                        organization_id=organization_id,
                        principal_id=principal_id,
                        role=organization_role,
                        active=True,
                    )
                )
            else:
                _require(
                    member.active and member.role == organization_role,
                    "Existing organization grant differs; refusing silent privilege change",
                )
            session.flush()
            if role in {"editor", "reader"}:
                grant = session.get(
                    KnowledgeBaseMembershipRow, (LEGACY_KNOWLEDGE_BASE_ID, principal_id)
                )
                if grant is None:
                    session.add(
                        KnowledgeBaseMembershipRow(
                            organization_id=LEGACY_ORGANIZATION_ID,
                            knowledge_base_id=LEGACY_KNOWLEDGE_BASE_ID,
                            principal_id=principal_id,
                            role=role,
                            active=True,
                        )
                    )
                else:
                    _require(
                        grant.organization_id == LEGACY_ORGANIZATION_ID
                        and grant.active
                        and grant.role == role,
                        "Existing knowledge-base grant differs; explicit review required",
                    )
            users[role] = {
                "username": "dm-" + role,
                "principal_id": str(principal_id),
                "subject": subject,
                "organization_id": str(organization_id),
                "organization_role": organization_role,
                "knowledge_base_role": role if role in {"editor", "reader"} else None,
            }
    return {
        "issuer": issuer,
        "client_id": "docmind-browser",
        "audience": "docmind-api",
        "organizations": {
            "aurora": str(LEGACY_ORGANIZATION_ID),
            "borealis": str(BOREALIS_ORGANIZATION_ID),
        },
        "knowledge_bases": {
            "general": str(LEGACY_KNOWLEDGE_BASE_ID),
            "board_private": str(PRIVATE_KNOWLEDGE_BASE_ID),
            "borealis_general": str(BOREALIS_KNOWLEDGE_BASE_ID),
        },
        "users": users,
    }


def main():
    values = dotenv_values(ROOT / ".env")
    required = ["DOCMIND_KEYCLOAK_ADMIN_USERNAME", "DOCMIND_KEYCLOAK_ADMIN_PASSWORD"]
    required += ["DOCMIND_DEMO_" + role.upper() + "_PASSWORD" for role in ROLES]
    if any(not values.get(key) for key in required):
        raise KeycloakDemoError("Initialize local Keycloak and demo credentials first")
    admin = KeycloakAdmin(BASE)
    database = None
    try:
        admin.login(values[required[0]], values[required[1]])
        subjects = provision_realm(
            admin, {role: values["DOCMIND_DEMO_" + role.upper() + "_PASSWORD"] for role in ROLES}
        )
        settings = Settings()
        if settings.database_url is None:
            raise KeycloakDemoError("Configure the local application database before binding")
        database = Database(settings.database_url.get_secret_value())
        bindings = provision_database(database, subjects)
        write_json(ROOT / "data/lesson17/demo-bindings.json", bindings)
        print(
            json.dumps(
                {
                    "status": "provisioned",
                    "realm": "docmind",
                    "users": len(subjects),
                    "clients": 2,
                    "bound_principals": len(bindings["users"]),
                }
            )
        )
    except SQLAlchemyError:
        raise KeycloakDemoError(
            "Database binding failed; inspect local state before retry"
        ) from None
    finally:
        admin.close()
        if database is not None:
            database.close()


if __name__ == "__main__":
    try:
        main()
    except KeycloakDemoError as exc:
        raise SystemExit(str(exc)) from None
