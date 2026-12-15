"""Maintain exact browser and approved Swagger URLs on the managed local client.

Unlike provisioning, this command never creates realms, users, clients or grants.
Credentials and the short-lived administration token remain in memory. Evidence
contains only the client identity, ownership marker and approved URL fields.
"""

import json
from copy import deepcopy
from datetime import UTC, datetime
from urllib.parse import urlsplit
from uuid import UUID

from dotenv import dotenv_values

from scripts.keycloak_demo import KeycloakAdmin, KeycloakDemoError
from scripts.provision_keycloak import BASE, MANAGED, MARKER, ROOT, _managed

CLIENT_ID = "docmind-browser"
CLIENT_COLLECTION = "/admin/realms/docmind/clients"
BROWSER_ORIGIN = "http://127.0.0.1:5173"
BROWSER_CALLBACK = BROWSER_ORIGIN + "/auth/callback"
BROWSER_LOGOUT_RETURN = BROWSER_ORIGIN + "/"
API_ORIGIN = "http://127.0.0.1:18000"
API_CALLBACK = API_ORIGIN + "/docs/oauth2-redirect"
LEGACY_API_ORIGIN = "http://127.0.0.1:8000"
LOGOUT_ATTRIBUTE = "post.logout.redirect.uris"


def _exact_urls(value, field):
    if not isinstance(value, list) or any(
        not isinstance(url, str) or not url or "*" in url or url == "+" for url in value
    ):
        raise KeycloakDemoError(f"Existing {field} must contain only explicit URLs")
    for url in value:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.fragment
            or (field == "webOrigins" and (parsed.path or parsed.query))
        ):
            raise KeycloakDemoError(f"Existing {field} must contain only explicit URLs")
    return list(value)


def _url_fields(client):
    attributes = client.get("attributes", {})
    logout = attributes.get(LOGOUT_ATTRIBUTE, "")
    if not isinstance(logout, str):
        raise KeycloakDemoError("Existing logout redirect configuration is invalid")
    logout_urls = logout.split("##") if logout else []
    _exact_urls(logout_urls, LOGOUT_ATTRIBUTE)
    return {
        "redirectUris": _exact_urls(client.get("redirectUris", []), "redirectUris"),
        "webOrigins": _exact_urls(client.get("webOrigins", []), "webOrigins"),
        LOGOUT_ATTRIBUTE: logout_urls,
    }


def configure_browser_client(admin, record_writer=None):
    """Return a safe before/after record; update only the three allowlisted fields."""
    clients = admin.request("GET", CLIENT_COLLECTION, params={"clientId": CLIENT_ID})
    if not isinstance(clients, list) or any(not isinstance(item, dict) for item in clients):
        raise KeycloakDemoError("Invalid browser client lookup response")
    matches = [item for item in clients if item.get("clientId") == CLIENT_ID]
    if len(matches) != 1:
        raise KeycloakDemoError("Expected one existing browser client; provisioning is separate")
    try:
        client_uuid = str(UUID(matches[0]["id"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        raise KeycloakDemoError("Existing browser client identifier is invalid") from None
    endpoint = CLIENT_COLLECTION + "/" + client_uuid
    current = admin.request("GET", endpoint)
    if not _managed(matches[0]) or not _managed(current):
        raise KeycloakDemoError("Refusing to update an unmarked browser client")
    if (
        current.get("clientId") != CLIENT_ID
        or current.get("id") != client_uuid
        or current.get("publicClient") is not True
        or current.get("standardFlowEnabled") is not True
        or current.get("attributes", {}).get("pkce.code.challenge.method") != "S256"
    ):
        raise KeycloakDemoError(
            "Existing browser client must already use public code flow with S256"
        )
    before = _url_fields(current)
    after = deepcopy(before)
    # Port 8000 now belongs to a different local project. Remove only the two
    # explicitly replaced API entries; preserve unrelated callbacks and policy.
    after["redirectUris"] = [
        url for url in after["redirectUris"] if url != LEGACY_API_ORIGIN + "/docs/oauth2-redirect"
    ]
    after["webOrigins"] = [url for url in after["webOrigins"] if url != LEGACY_API_ORIGIN]
    for key, url in (
        ("redirectUris", BROWSER_CALLBACK),
        ("redirectUris", API_CALLBACK),
        ("webOrigins", BROWSER_ORIGIN),
        ("webOrigins", API_ORIGIN),
        (LOGOUT_ATTRIBUTE, BROWSER_LOGOUT_RETURN),
    ):
        if url not in after[key]:
            after[key].append(url)
    changed = [key for key in before if before[key] != after[key]]
    # Admin REST updates ClientRepresentation using PUT, not JSON Patch. Omitted
    # top-level fields stay untouched; attributes are a map and must be retained.
    payload = {}
    for key in ("redirectUris", "webOrigins"):
        if key in changed:
            payload[key] = after[key]
    if LOGOUT_ATTRIBUTE in changed:
        payload["attributes"] = {
            **deepcopy(current["attributes"]),
            LOGOUT_ATTRIBUTE: "##".join(after[LOGOUT_ATTRIBUTE]),
        }
    record = {
        "recorded_at": datetime.now(UTC).isoformat(),
        "status": "planned" if payload else "unchanged",
        "issuer": BASE + "/realms/docmind",
        "client_id": CLIENT_ID,
        "client_uuid": client_uuid,
        "ownership_marker": {MARKER: MANAGED},
        "operation": {"method": "PUT" if payload else None, "path": endpoint},
        "changed_fields": changed,
        "before": before,
        "after": after,
    }
    if record_writer is not None:
        record_writer(record)
    if payload:
        try:
            admin.request("PUT", endpoint, json=payload, expected=(204,))
            verified = admin.request("GET", endpoint)
            actual = _url_fields(verified) if _managed(verified) else None
            # Keycloak stores redirect/origin collections as sets and may reorder
            # them. Membership, not array ordering, defines this policy.
            if actual is None or any(set(actual[key]) != set(after[key]) for key in after):
                raise KeycloakDemoError("Browser URL update did not pass read-back verification")
            record["after"] = actual
            record["status"] = "updated"
        except KeycloakDemoError:
            record["status"] = "verification-incomplete"
            if record_writer is not None:
                record_writer(record)
            raise
        if record_writer is not None:
            record_writer(record)
    return record


def main():
    values = dotenv_values(ROOT / ".env")
    username = values.get("DOCMIND_KEYCLOAK_ADMIN_USERNAME")
    password = values.get("DOCMIND_KEYCLOAK_ADMIN_PASSWORD")
    if not username or not password:
        raise KeycloakDemoError("Existing local administrator credentials are required")
    destination = ROOT / "data/local-start"
    destination.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    path = destination / f"browser-client-{timestamp}.json"

    def write_record(record):
        path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    admin = KeycloakAdmin(BASE)
    try:
        admin.login(username, password)
        record = configure_browser_client(admin, write_record)
    finally:
        admin.close()
    print(json.dumps({"status": record["status"], "client_id": CLIENT_ID, "record": str(path)}))


if __name__ == "__main__":
    try:
        main()
    except KeycloakDemoError as exc:
        raise SystemExit(str(exc)) from None
