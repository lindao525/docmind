"""PKCE harness rejects credential redirects and ambiguous callback responses."""

import base64
import hashlib
import json
import time
from http.cookiejar import Cookie
from urllib.parse import parse_qs, urlencode

import httpx2
import pytest

from scripts.keycloak_demo import (
    DEFAULT_CALLBACK,
    DEFAULT_ISSUER,
    MAX_RESPONSE_BYTES,
    KeycloakAdmin,
    KeycloakDemoError,
    _loopback_browser_cookie_header,
    authorization_code_login,
)
from scripts.provision_keycloak import (
    MANAGED,
    MARKER,
    _ensure_user_profile_marker,
    client_specs,
    provision_realm,
    realm_spec,
    user_spec,
)

PASSWORD = "unit-only-not-a-real-credential"


class LoginTransport:
    def __init__(self, *, form=None, callback=None, token=None, login_status=302):
        self.calls = []
        self.state = None
        self.challenge = None
        self.form = form
        self.callback = callback
        self.token = token
        self.login_status = login_status

    def __call__(self, request):
        self.calls.append(request)
        if request.url.path.endswith("/auth"):
            query = parse_qs(request.url.query.decode())
            assert query["response_type"] == ["code"]
            assert query["client_id"] == ["docmind-browser"]
            assert query["code_challenge_method"] == ["S256"]
            assert query["redirect_uri"] == [DEFAULT_CALLBACK]
            assert query["scope"] == ["openid"]
            self.state = query["state"][0]
            self.challenge = query["code_challenge"][0]
            default = (
                '<form id="kc-form-login" method="post" '
                f'action="{DEFAULT_ISSUER}/login-actions/authenticate?execution=x&amp;client=y">'
                '<input type="hidden" name="credentialId" value="fixture">'
                '<input name="username"><input type="password" name="password"></form>'
            )
            return httpx2.Response(200, text=self.form if self.form is not None else default)
        if request.url.path.endswith("/authenticate"):
            fields = parse_qs(request.content.decode())
            assert fields["username"] == ["dm-reader"]
            assert fields["password"] == [PASSWORD]
            assert fields["credentialId"] == ["fixture"]
            location = (
                DEFAULT_CALLBACK
                + "?"
                + urlencode({"code": "one-time-code", "state": self.state, "iss": DEFAULT_ISSUER})
            )
            if self.callback:
                location = self.callback(self.state)
            return httpx2.Response(self.login_status, headers={"Location": location})
        if request.url.path.endswith("/token"):
            fields = parse_qs(request.content.decode())
            assert fields["grant_type"] == ["authorization_code"]
            assert "password" not in fields and "username" not in fields
            verifier = fields["code_verifier"][0]
            challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest())
            assert challenge.rstrip(b"=").decode() == self.challenge
            assert fields["code"] == ["one-time-code"]
            assert fields["redirect_uri"] == [DEFAULT_CALLBACK]
            result = {"access_token": "memory-only", "token_type": "Bearer", "id_token": "id"}
            return httpx2.Response(200, json=self.token if self.token is not None else result)
        raise AssertionError("Unexpected outbound request")


def login(transport):
    with httpx2.Client(transport=httpx2.MockTransport(transport)) as client:
        return authorization_code_login("dm-reader", PASSWORD, client=client)


def test_real_form_code_exchange_binds_s256_and_state_without_password_grant():
    transport = LoginTransport()
    result = login(transport)
    assert result["access_token"] == "memory-only"
    assert len(transport.calls) == 3
    assert transport.calls[1].url.params["execution"] == "x"
    assert transport.calls[1].url.params["client"] == "y"


@pytest.mark.parametrize(
    "callback",
    [
        lambda state: DEFAULT_CALLBACK + "?" + urlencode({"state": "wrong", "code": "x"}),
        lambda state: DEFAULT_CALLBACK + "?" + urlencode({"state": state, "error": "denied"}),
        lambda state: DEFAULT_CALLBACK + "?" + urlencode({"state": state}),
        lambda state: DEFAULT_CALLBACK + "?" + urlencode({"state": state, "code": ""}),
        lambda state: DEFAULT_CALLBACK + "?" + urlencode({"state": state, "code": "x"}) + "&code=y",
        lambda state: (
            DEFAULT_CALLBACK + "?" + urlencode({"state": state, "code": "x"}) + "&state=x"
        ),
        lambda state: (
            DEFAULT_CALLBACK
            + "?"
            + urlencode({"state": state, "code": "x", "iss": "https://other-issuer.invalid"})
        ),
        lambda state: (
            "https://attacker.invalid/callback?" + urlencode({"state": state, "code": "x"})
        ),
        lambda state: DEFAULT_CALLBACK + "/other?" + urlencode({"state": state, "code": "x"}),
        lambda state: DEFAULT_CALLBACK + "#" + urlencode({"state": state, "code": "x"}),
    ],
)
def test_bad_callbacks_never_send_code_to_token_endpoint(callback):
    transport = LoginTransport(callback=callback)
    with pytest.raises(KeycloakDemoError) as error:
        login(transport)
    assert PASSWORD not in str(error.value)
    assert not any(r.url.path.endswith("/token") for r in transport.calls)
    assert all(r.url.host == "127.0.0.1" for r in transport.calls)


@pytest.mark.parametrize(
    "form",
    [
        '<form id="kc-form-login" method="post" action="https://attacker.invalid/login">'
        '<input name="username"><input name="password"></form>',
        '<form id="kc-form-login" method="post" action="http://127.0.0.1:18080/admin/realms">'
        '<input name="username"><input name="password"></form>',
        '<form id="kc-form-login" method="get" action="/realms/docmind/login-actions/x">'
        '<input name="username"><input name="password"></form>',
        '<form id="kc-form-login" method="post" action="/realms/docmind/login-actions/x">'
        '<input name="username"><input name="password"><input name="username"></form>',
        '<form id="unexpected" method="post" action="/realms/docmind/login-actions/x">'
        '<input name="username"><input name="password"></form>',
    ],
)
def test_bad_login_form_cannot_receive_credentials(form):
    transport = LoginTransport(form=form)
    with pytest.raises(KeycloakDemoError):
        login(transport)
    assert len(transport.calls) == 1


def test_failed_login_is_not_retried_or_echoed():
    transport = LoginTransport(login_status=200)
    with pytest.raises(KeycloakDemoError, match="Login did not complete"):
        login(transport)
    assert len(transport.calls) == 2


@pytest.mark.parametrize(
    "token", [{}, {"access_token": "x", "token_type": "basic"}, {"access_token": ""}]
)
def test_malformed_token_response_is_refused(token):
    with pytest.raises(KeycloakDemoError):
        login(LoginTransport(token=token))


def test_oversized_identity_response_is_bounded():
    def oversized(request):
        return httpx2.Response(200, content=b"x" * (MAX_RESPONSE_BYTES + 1))

    with pytest.raises(KeycloakDemoError, match="size limit"):
        login(oversized)


def test_bootstrap_admin_grant_is_separate_and_errors_redact_response():
    calls = []

    def handler(request):
        calls.append(request)
        if request.url.path.endswith("/token"):
            fields = parse_qs(request.content.decode())
            assert fields["client_id"] == ["admin-cli"]
            assert fields["grant_type"] == ["password"]
            assert request.url.path.startswith("/realms/master/")
            return httpx2.Response(200, json={"access_token": "admin-memory-only"})
        assert request.headers["authorization"] == "Bearer admin-memory-only"
        return httpx2.Response(403, json={"secret": PASSWORD})

    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        admin = KeycloakAdmin(client=client)
        admin.login("bootstrap", PASSWORD)
        with pytest.raises(KeycloakDemoError) as error:
            admin.request("GET", "/admin/realms")
        assert str(error.value) == "Admin REST operation failed with HTTP 403"
        assert PASSWORD not in str(error.value)
        admin.close()
        assert admin._token is None
        with pytest.raises(KeycloakDemoError, match="authentication is required"):
            admin.request("GET", "/admin/realms")
    assert len(calls) == 2


@pytest.mark.parametrize(
    "path",
    ["https://attacker.invalid/admin/x", "//attacker.invalid/admin", "/realms/x", "/admin/x?x=y"],
)
def test_admin_paths_cannot_change_origin_or_smuggle_query(path):
    admin = KeycloakAdmin(client=object())
    admin._token = "memory"
    with pytest.raises(KeycloakDemoError, match="trusted admin origin"):
        admin.request("GET", path)


def test_browser_client_requires_pkce_and_never_enables_password_or_implicit_flows():
    browser, resource = client_specs()
    assert browser["clientId"] == "docmind-browser" and browser["publicClient"]
    assert browser["attributes"]["pkce.code.challenge.method"] == "S256"
    assert browser["standardFlowEnabled"]
    assert all("*" not in value for value in browser["redirectUris"] + browser["webOrigins"])
    for client in (browser, resource):
        assert not client["directAccessGrantsEnabled"]
        assert not client["implicitFlowEnabled"]
        assert not client["serviceAccountsEnabled"]
    assert not resource["standardFlowEnabled"]
    mapper = browser["protocolMappers"][0]["config"]
    assert mapper["included.client.audience"] == "docmind-api"
    assert mapper["access.token.claim"] == "true" and mapper["id.token.claim"] == "false"


def test_demo_profile_is_complete_but_self_registration_and_username_edit_are_disabled():
    realm = realm_spec()
    assert realm["accessTokenLifespan"] == 120
    assert realm["revokeRefreshToken"] is True and realm["refreshTokenMaxReuse"] == 0
    assert realm["registrationAllowed"] is False and realm["editUsernameAllowed"] is False
    user = user_spec("reader", PASSWORD)
    assert user["email"].endswith("@docmind.invalid")
    assert user["requiredActions"] == [] and user["credentials"][0]["temporary"] is False
    assert "credentials" not in user_spec("reader")
    assert PASSWORD not in json.dumps(user_spec("reader"))


class ProfileAdmin:
    def __init__(self, profile):
        self.profile = profile
        self.puts = []

    def request(self, method, path, json=None):
        assert path == "/admin/realms/docmind/users/profile"
        if method == "GET":
            return self.profile
        assert method == "PUT"
        self.puts.append(json)


def test_managed_user_attribute_is_declared_admin_only_without_opening_unmanaged_attributes():
    original = {"name": "username", "permissions": {"view": ["admin", "user"]}}
    admin = ProfileAdmin({"attributes": [original], "groups": [{"name": "preserved"}]})
    _ensure_user_profile_marker(admin)
    assert len(admin.puts) == 1
    updated = admin.puts[0]
    assert updated["groups"] == [{"name": "preserved"}]
    assert updated["attributes"][0] == original
    marker = updated["attributes"][1]
    assert marker["name"] == MARKER
    assert marker["permissions"] == {"view": ["admin"], "edit": ["admin"]}
    assert marker["validations"]["options"]["options"] == [MANAGED]
    # In Keycloak 26.8.1 Disabled is null; "DISABLED" is not a Java enum constant.
    assert updated["unmanagedAttributePolicy"] is None


@pytest.mark.parametrize("permissions", [{"view": ["admin"], "edit": ["admin", "user"]}, {}])
def test_user_editable_managed_marker_definition_is_not_silently_accepted(permissions):
    admin = ProfileAdmin({"attributes": [{"name": MARKER, "permissions": permissions}]})
    with pytest.raises(KeycloakDemoError, match="administrator-only"):
        _ensure_user_profile_marker(admin)
    assert admin.puts == []


def test_duplicate_managed_marker_definitions_are_rejected_before_profile_write():
    admin = ProfileAdmin({"attributes": [{"name": MARKER}, {"name": MARKER}]})
    with pytest.raises(KeycloakDemoError, match="Ambiguous"):
        _ensure_user_profile_marker(admin)
    assert admin.puts == []


def test_provisioning_does_not_take_over_an_existing_unmarked_realm():
    class ForeignAdmin:
        def request(self, method, path, **kwargs):
            assert method == "GET", "Unowned realm must not receive mutations"
            if path == "/admin/realms":
                return [{"realm": "docmind"}]
            if path == "/admin/realms/docmind":
                return {"realm": "docmind"}
            raise AssertionError("Unexpected access to an unowned realm")

    passwords = {role: PASSWORD for role in ["admin", "editor", "reader", "outsider"]}
    with pytest.raises(KeycloakDemoError, match="unmarked realm"):
        provision_realm(ForeignAdmin(), passwords)


def _secure_cookie(name, *, domain="127.0.0.1", path="/realms/docmind/", expired=False):
    return Cookie(
        version=0,
        name=name,
        value="memory-only-session",
        port=None,
        port_specified=False,
        domain=domain,
        domain_specified=False,
        domain_initial_dot=False,
        path=path,
        path_specified=True,
        secure=True,
        expires=int(time.time()) + (-60 if expired else 60),
        discard=False,
        comment=None,
        comment_url=None,
        rest={"HttpOnly": None},
        rfc2109=False,
    )


def test_loopback_browser_compatibility_keeps_domain_path_expiry_and_secure_flags():
    with httpx2.Client() as client:
        cookies = [
            _secure_cookie("accepted"),
            _secure_cookie("foreign_domain", domain="127.0.0.2"),
            _secure_cookie("foreign_path", path="/admin/"),
            _secure_cookie("prefix_path", path="/realms/docmind-other/"),
            _secure_cookie("expired", expired=True),
        ]
        for cookie in cookies:
            client.cookies.jar.set_cookie(cookie)
        header = _loopback_browser_cookie_header(
            client, DEFAULT_ISSUER + "/login-actions/authenticate", DEFAULT_ISSUER
        )
        assert header == "accepted=memory-only-session"
        assert all(cookie.secure for cookie in cookies)
        assert not any(cookie.name == "expired" for cookie in client.cookies.jar)


@pytest.mark.parametrize(
    "target,issuer",
    [
        (
            "https://identity.example/realms/docmind/login-actions/x",
            "https://identity.example/realms/docmind",
        ),
        ("http://127.0.0.1:18081/realms/docmind/login-actions/x", DEFAULT_ISSUER),
        (DEFAULT_CALLBACK, DEFAULT_ISSUER),
        ("https://attacker.invalid/realms/docmind/login-actions/x", DEFAULT_ISSUER),
        ("http://127.0.0.1:18080/admin/realms", DEFAULT_ISSUER),
        ("http://127.0.0.1:18080/realms/docmind-other/login-actions/x", DEFAULT_ISSUER),
    ],
)
def test_loopback_cookie_compatibility_never_applies_outside_exact_issuer_origin_and_realm(
    target, issuer
):
    with httpx2.Client() as client:
        client.cookies.jar.set_cookie(_secure_cookie("private"))
        assert _loopback_browser_cookie_header(client, target, issuer) is None


def test_loopback_cookie_compatibility_refuses_non_loopback_http_origin():
    with httpx2.Client() as client:
        client.cookies.jar.set_cookie(_secure_cookie("private"))
        assert (
            _loopback_browser_cookie_header(
                client, "http://192.0.2.1/realms/docmind/x", "http://192.0.2.1/realms/docmind"
            )
            is None
        )
