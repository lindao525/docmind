"""Transport-only checks for the narrowly scoped local browser registration."""

import json
from contextlib import closing
from copy import deepcopy

import httpx2
import pytest

from scripts.configure_browser_client import (
    API_CALLBACK,
    API_ORIGIN,
    BASE,
    BROWSER_CALLBACK,
    BROWSER_LOGOUT_RETURN,
    BROWSER_ORIGIN,
    CLIENT_COLLECTION,
    CLIENT_ID,
    LOGOUT_ATTRIBUTE,
    MANAGED,
    MARKER,
    configure_browser_client,
)
from scripts.keycloak_demo import KeycloakAdmin, KeycloakDemoError
from scripts.provision_keycloak import client_specs

CLIENT_UUID = "f025d504-040b-44df-8a47-cfc31cab96b8"


def existing_client():
    return {
        "id": CLIENT_UUID,
        "clientId": CLIENT_ID,
        "publicClient": True,
        "standardFlowEnabled": True,
        "redirectUris": [
            "http://127.0.0.1:8000/docs/oauth2-redirect",
            "http://127.0.0.1:18765/callback",
        ],
        "webOrigins": ["http://127.0.0.1:8000", "http://127.0.0.1:18765"],
        "attributes": {
            MARKER: MANAGED,
            "pkce.code.challenge.method": "S256",
            "access.token.lifespan": "119",
            LOGOUT_ATTRIBUTE: "http://127.0.0.1:18765/signed-out",
        },
        "protocolMappers": [{"name": "existing-audience-mapper", "config": {"untouched": "yes"}}],
        "secret": "MUST_NEVER_ENTER_EVIDENCE",
        "directAccessGrantsEnabled": False,
        "description": "preserved operator metadata",
    }


class ClientTransport:
    def __init__(self, client):
        self.client = deepcopy(client)
        self.calls = []
        self.updates = []

    def __call__(self, request):
        self.calls.append((request.method, request.url.path))
        assert request.url.host == "127.0.0.1" and request.url.port == 18080
        if request.url.path == "/realms/master/protocol/openid-connect/token":
            return httpx2.Response(200, json={"access_token": "memory-only-fake-admin-token"})
        assert request.headers["authorization"] == "Bearer memory-only-fake-admin-token"
        if request.method == "GET" and request.url.path == CLIENT_COLLECTION:
            assert dict(request.url.params) == {"clientId": CLIENT_ID}
            return httpx2.Response(200, json=[self.client])
        assert request.url.path == CLIENT_COLLECTION + "/" + CLIENT_UUID
        if request.method == "GET":
            return httpx2.Response(200, json=self.client)
        assert request.method == "PUT"
        payload = json.loads(request.content)
        self.updates.append(payload)
        self.client.update(payload)
        return httpx2.Response(204)


def configured_admin(state):
    transport = ClientTransport(state)
    client = httpx2.Client(transport=httpx2.MockTransport(transport), trust_env=False)
    admin = KeycloakAdmin(BASE, client)
    admin.login("fictional-administrator", "memory-only-fake-password")
    return admin, client, transport


def test_exact_browser_update_preserves_existing_configuration_and_safe_evidence():
    before = existing_client()
    admin, client, transport = configured_admin(before)
    with closing(client):
        record = configure_browser_client(admin)
    assert record["status"] == "updated"
    assert record["ownership_marker"] == {MARKER: MANAGED}
    assert record["operation"] == {
        "method": "PUT",
        "path": CLIENT_COLLECTION + "/" + CLIENT_UUID,
    }
    assert len(transport.updates) == 1
    payload = transport.updates[0]
    assert set(payload) == {"redirectUris", "webOrigins", "attributes"}
    assert transport.client["redirectUris"] == [
        "http://127.0.0.1:18765/callback",
        BROWSER_CALLBACK,
        API_CALLBACK,
    ]
    assert transport.client["webOrigins"] == ["http://127.0.0.1:18765", BROWSER_ORIGIN, API_ORIGIN]
    assert transport.client["attributes"][LOGOUT_ATTRIBUTE] == (
        before["attributes"][LOGOUT_ATTRIBUTE] + "##" + BROWSER_LOGOUT_RETURN
    )
    for key in before.keys() - {"redirectUris", "webOrigins", "attributes"}:
        assert transport.client[key] == before[key]
    for key in before["attributes"].keys() - {LOGOUT_ATTRIBUTE}:
        assert transport.client["attributes"][key] == before["attributes"][key]
    evidence = json.dumps(record)
    for private in ("MUST_NEVER_ENTER_EVIDENCE", "memory-only", "access.token.lifespan"):
        assert private not in evidence
    assert all("/users" not in path and "/roles" not in path for _, path in transport.calls)


def test_second_run_is_idempotent_without_any_put_or_patch():
    admin, client, transport = configured_admin(existing_client())
    with closing(client):
        configure_browser_client(admin)
        transport.calls.clear()
        transport.updates.clear()
        record = configure_browser_client(admin)
    assert record["status"] == "unchanged"
    assert record["before"] == record["after"]
    assert record["changed_fields"] == []
    assert record["operation"]["method"] is None
    assert not transport.updates
    assert all(method == "GET" for method, _ in transport.calls)


def test_keycloak_set_order_does_not_cause_false_verification_failure():
    admin, client, transport = configured_admin(existing_client())
    original_request = admin.request

    def request(method, path, **kwargs):
        result = original_request(method, path, **kwargs)
        if method == "PUT":
            transport.client["redirectUris"].reverse()
            transport.client["webOrigins"].reverse()
        return result

    admin.request = request
    records = []
    with closing(client):
        record = configure_browser_client(admin, lambda item: records.append(deepcopy(item)))
    assert record["status"] == "updated"
    assert [item["status"] for item in records] == ["planned", "updated"]
    assert records[0]["before"]["redirectUris"] == existing_client()["redirectUris"]
    assert record["after"]["redirectUris"] == transport.client["redirectUris"]


@pytest.mark.parametrize("marker", [None, "different-owner", ["different-owner"]])
def test_refuses_unmanaged_client_before_mutation(marker):
    before = existing_client()
    before["attributes"][MARKER] = marker
    admin, client, transport = configured_admin(before)
    with closing(client), pytest.raises(KeycloakDemoError, match="unmarked"):
        configure_browser_client(admin)
    assert not transport.updates


@pytest.mark.parametrize(
    ("field", "value"),
    [("redirectUris", ["http://127.0.0.1:5173/*"]), ("webOrigins", ["+"])],
)
def test_refuses_existing_wildcards_instead_of_broadening_them(field, value):
    before = existing_client()
    before[field] = value
    admin, client, transport = configured_admin(before)
    with closing(client), pytest.raises(KeycloakDemoError, match="explicit URLs"):
        configure_browser_client(admin)
    assert not transport.updates


@pytest.mark.parametrize("attribute", ["publicClient", "standardFlowEnabled", "pkce"])
def test_refuses_to_change_existing_authentication_policy(attribute):
    before = existing_client()
    if attribute == "pkce":
        before["attributes"]["pkce.code.challenge.method"] = "plain"
    else:
        before[attribute] = False
    admin, client, transport = configured_admin(before)
    with closing(client), pytest.raises(KeycloakDemoError, match="S256"):
        configure_browser_client(admin)
    assert not transport.updates


def test_initial_provisioning_contains_current_api_browser_and_verification_callbacks():
    browser = next(client for client in client_specs() if client["clientId"] == CLIENT_ID)
    assert browser["redirectUris"] == [
        API_CALLBACK,
        "http://127.0.0.1:18765/callback",
        BROWSER_CALLBACK,
    ]
    assert browser["webOrigins"] == [API_ORIGIN, "http://127.0.0.1:18765", BROWSER_ORIGIN]
    assert browser["attributes"][LOGOUT_ATTRIBUTE] == BROWSER_LOGOUT_RETURN
    assert browser["attributes"]["pkce.code.challenge.method"] == "S256"
