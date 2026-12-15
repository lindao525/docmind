"""Private local provisioning and real authorization-code/PKCE verification helpers.

Tokens and passwords stay in memory. These helpers are operator/test tooling, not
an alternate authentication path for the API or an application password grant.
"""

import base64
import hashlib
import json
import secrets
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit, urlunsplit

import httpx2

DEFAULT_ISSUER = "http://127.0.0.1:18080/realms/docmind"
DEFAULT_CLIENT = "docmind-browser"
DEFAULT_CALLBACK = "http://127.0.0.1:18765/callback"
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class KeycloakDemoError(RuntimeError):
    """Safe diagnostics: never include a request body, credential or token."""


def _origin(url: str) -> tuple[str, str, int | None]:
    try:
        parsed = urlsplit(url)
        port = parsed.port
    except ValueError as exc:
        raise KeycloakDemoError("Invalid trusted identity-service URL") from exc
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
        or (parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"})
    ):
        raise KeycloakDemoError("Identity-service HTTP is allowed only on loopback")
    return parsed.scheme, parsed.hostname.lower(), port or (443 if parsed.scheme == "https" else 80)


def _json(raw: bytes) -> dict | list:
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate key")
            result[key] = value
        return result

    try:
        result = json.loads(raw, object_pairs_hook=unique)
    except (UnicodeError, ValueError, TypeError) as exc:
        raise KeycloakDemoError("Identity-service response is not valid JSON") from exc
    if not isinstance(result, dict | list):
        raise KeycloakDemoError("Identity-service response has an invalid structure")
    return result


def _loopback_browser_cookie_header(client, url, trusted_issuer):
    """Match Chromium's loopback Secure-cookie exception in this harness only.

    Chromium canonical_cookie.cc permits Secure cookies for trustworthy localhost
    URLs; is_potentially_trustworthy.cc includes 127/8 and ::1. Keycloak uses that
    browser rule, while Python's CookieJar correctly applies its stricter HTTP
    policy. We retain every cookie's flags and use the standard jar's domain,
    path and expiry filtering with a synthetic HTTPS URL. A separate exact
    preconfigured issuer-origin/realm-path gate confines this to literal loopback.

    Primary sources:
    https://chromium.googlesource.com/chromium/src/+/2b7a08671c5e3ce4cf50b42e8a33cd5abda96c89/net/cookies/canonical_cookie.cc
    https://chromium.googlesource.com/chromium/src/+/58fcd77538b8bc6989b2e3290b789f864ddf4dd9/services/network/public/cpp/is_potentially_trustworthy.cc
    This code is never imported by the API authentication runtime.
    """
    issuer, target = urlsplit(trusted_issuer), urlsplit(url)
    if issuer.scheme != "http" or issuer.hostname not in {"127.0.0.1", "::1"}:
        return None
    if _origin(url) != _origin(trusted_issuer) or not target.path.startswith(issuer.path + "/"):
        return None
    probe_url = urlunsplit(("https", target.netloc, target.path, target.query, ""))
    probe = httpx2.Request("GET", probe_url)
    client.cookies.set_cookie_header(probe)
    return probe.headers.get("cookie")


def _exchange(
    client, method, url, *, headers=None, params=None, data=None, body=None, browser_issuer=None
):
    request_headers = dict(headers or {})
    if browser_issuer is not None:
        cookie = _loopback_browser_cookie_header(client, url, browser_issuer)
        if cookie:
            request_headers["Cookie"] = cookie
    try:
        with client.stream(
            method,
            url,
            headers=request_headers,
            params=params,
            data=data,
            json=body,
            follow_redirects=False,
        ) as response:
            chunks, size = [], 0
            for chunk in response.iter_bytes():
                size += len(chunk)
                if size > MAX_RESPONSE_BYTES:
                    raise KeycloakDemoError("Identity-service response exceeds the size limit")
                chunks.append(chunk)
            return response.status_code, dict(response.headers), b"".join(chunks)
    except httpx2.HTTPError:
        raise KeycloakDemoError("Identity-service request did not complete") from None


def _client():
    return httpx2.Client(timeout=15, trust_env=False, follow_redirects=False)


class KeycloakAdmin:
    """Bootstrap-only Admin REST client; its token is never returned or persisted."""

    def __init__(self, base="http://127.0.0.1:18080", client=None):
        _origin(base)
        parsed = urlsplit(base)
        if parsed.path not in {"", "/"} or parsed.query:
            raise KeycloakDemoError("Admin base URL must contain only the trusted origin")
        self.base = base.rstrip("/")
        self.client = client if client is not None else _client()
        self.owns_client = client is None
        self._token = None

    def login(self, username, password):
        # Bootstrap administration only. The application browser client has its
        # direct-access grants disabled and always uses authorization code + PKCE.
        status, _, raw = _exchange(
            self.client,
            "POST",
            self.base + "/realms/master/protocol/openid-connect/token",
            data={
                "grant_type": "password",
                "client_id": "admin-cli",
                "username": username,
                "password": password,
            },
        )
        if status != 200:
            raise KeycloakDemoError("Bootstrap administrator authentication failed")
        result = _json(raw)
        if not isinstance(result, dict) or not isinstance(result.get("access_token"), str):
            raise KeycloakDemoError("Bootstrap administrator token is missing")
        self._token = result["access_token"]

    def request(self, method, path, json=None, params=None, expected=(200, 201, 204)):
        if self._token is None:
            raise KeycloakDemoError("Bootstrap administrator authentication is required")
        if not path.startswith("/admin/") or path.startswith("//") or "?" in path or "#" in path:
            raise KeycloakDemoError("Admin REST path must remain under the trusted admin origin")
        status, _, raw = _exchange(
            self.client,
            method,
            self.base + path,
            headers={"Authorization": "Bearer " + self._token},
            params=params,
            body=json,
        )
        if status not in expected:
            raise KeycloakDemoError(f"Admin REST operation failed with HTTP {status}")
        return _json(raw) if raw else None

    def close(self):
        self._token = None
        if self.owns_client:
            self.client.close()


class _LoginForm(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.action = None
        self.fields = {}
        self.names = set()
        self.in_form = False
        self.matches = 0

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "form":
            if self.in_form:
                raise KeycloakDemoError("Identity-service login form is ambiguous")
            if values.get("id") == "kc-form-login":
                self.matches += 1
                self.in_form = True
                if values.get("method", "get").lower() != "post":
                    raise KeycloakDemoError("Identity-service login form must use POST")
                self.action = values.get("action")
        if tag == "input" and self.in_form:
            name = values.get("name")
            if name:
                if name in self.names:
                    raise KeycloakDemoError("Identity-service login form repeats a field")
                self.names.add(name)
                if values.get("type", "text").lower() == "hidden":
                    self.fields[name] = values.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.in_form = False


def _callback_code(location, redirect_uri, expected_state, issuer):
    actual, expected = urlsplit(location), urlsplit(redirect_uri)
    if (
        _origin(location) != _origin(redirect_uri)
        or actual.path != expected.path
        or actual.fragment
    ):
        raise KeycloakDemoError("Authorization callback does not match the registered URI")
    parameters = parse_qs(actual.query, keep_blank_values=True)
    if parameters.get("state") != [expected_state]:
        raise KeycloakDemoError("Authorization callback state does not match")
    if "error" in parameters or len(parameters.get("code", [])) != 1 or not parameters["code"][0]:
        raise KeycloakDemoError("Authorization did not return a usable code")
    if "iss" in parameters and parameters["iss"] != [issuer]:
        raise KeycloakDemoError("Authorization callback issuer does not match")
    return parameters["code"][0]


def authorization_code_login(
    username,
    password,
    *,
    issuer=DEFAULT_ISSUER,
    client_id=DEFAULT_CLIENT,
    redirect_uri=DEFAULT_CALLBACK,
    client=None,
):
    """Execute a genuine form login and S256 code exchange for native verification.

    This harness captures the exact registered callback instead of opening a
    listener. It returns tokens only in memory; the API separately validates the
    access token. It does not use ID-token fields to establish business identity.
    """
    trusted_origin = _origin(issuer)
    _origin(redirect_uri)
    parsed_issuer, callback = urlsplit(issuer), urlsplit(redirect_uri)
    if (
        parsed_issuer.query
        or not parsed_issuer.path.startswith("/realms/")
        or issuer.endswith("/")
        or callback.query
        or callback.fragment
    ):
        raise KeycloakDemoError("Issuer or callback URL is not canonical")
    state, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(64)
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=")
    active = client if client is not None else _client()
    try:
        authorization_url = (
            issuer
            + "/protocol/openid-connect/auth?"
            + urlencode(
                {
                    "client_id": client_id,
                    "redirect_uri": redirect_uri,
                    "response_type": "code",
                    "scope": "openid",
                    "state": state,
                    "code_challenge": challenge.decode(),
                    "code_challenge_method": "S256",
                    "prompt": "login",
                    "login_hint": username,
                }
            )
        )
        status, headers, raw = _exchange(active, "GET", authorization_url, browser_issuer=issuer)
        # A fresh client + prompt=login must present a real login form. Never
        # silently accept another user's pre-existing SSO session as this user.
        for _ in range(5):
            if status not in (302, 303):
                break
            location = urljoin(authorization_url, headers.get("location", ""))
            if _origin(location) != trusted_origin or not location.startswith(issuer + "/"):
                raise KeycloakDemoError("Login redirect leaves the trusted issuer")
            authorization_url = location
            status, headers, raw = _exchange(active, "GET", location, browser_issuer=issuer)
        if status != 200:
            raise KeycloakDemoError("Identity-service login page is unavailable")
        form = _LoginForm()
        try:
            form.feed(raw.decode("utf-8"))
        except UnicodeError as exc:
            raise KeycloakDemoError("Identity-service login page is not UTF-8") from exc
        if form.matches != 1 or not form.action or not {"username", "password"} <= form.names:
            raise KeycloakDemoError("Identity-service login form was not found")
        action = urljoin(authorization_url, form.action)
        if _origin(action) != trusted_origin or not action.startswith(issuer + "/login-actions/"):
            raise KeycloakDemoError("Login action leaves the trusted identity-service endpoint")
        fields = {**form.fields, "username": username, "password": password}
        status, headers, raw = _exchange(active, "POST", action, data=fields, browser_issuer=issuer)
        code = None
        for _ in range(6):
            if status not in (302, 303):
                raise KeycloakDemoError("Login did not complete; inspect the local account setup")
            location = urljoin(action, headers.get("location", ""))
            parsed = urlsplit(location)
            if _origin(location) == _origin(redirect_uri) and parsed.path == callback.path:
                code = _callback_code(location, redirect_uri, state, issuer)
                break
            if _origin(location) != trusted_origin or not location.startswith(issuer + "/"):
                raise KeycloakDemoError("Login redirect leaves the trusted issuer")
            action = location
            status, headers, raw = _exchange(active, "GET", location, browser_issuer=issuer)
        if code is None:
            raise KeycloakDemoError("Login redirect limit exceeded")
        status, _, raw = _exchange(
            active,
            "POST",
            issuer + "/protocol/openid-connect/token",
            data={
                "grant_type": "authorization_code",
                "client_id": client_id,
                "redirect_uri": redirect_uri,
                "code": code,
                "code_verifier": verifier,
            },
            browser_issuer=issuer,
        )
        if status != 200:
            raise KeycloakDemoError("Authorization-code exchange failed")
        result = _json(raw)
        if (
            not isinstance(result, dict)
            or not isinstance(result.get("access_token"), str)
            or not result["access_token"]
            or result.get("token_type", "").lower() != "bearer"
        ):
            raise KeycloakDemoError("Authorization-code token response is invalid")
        return result
    finally:
        if client is None:
            active.close()
