"""RSA/JWKS and claim-boundary tests use local keys and HTTP doubles, never an IdP."""

import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import httpx2
import jwt
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import padding, rsa
from jwt.algorithms import RSAAlgorithm

import app.access.tokens as token_module
from app.access.tokens import KeycloakTokenVerifier, VerifiedIdentity
from app.errors import APIError

ISSUER = "http://127.0.0.1:18080/realms/docmind"
JWKS_URL = ISSUER + "/protocol/openid-connect/certs"


def configuration(**updates):
    fields = {
        "oidc_issuer": ISSUER,
        "oidc_audience": "docmind-api",
        "oidc_client_id": "docmind-browser",
        "oidc_jwks_cache_seconds": 300,
        "oidc_jwks_min_refresh_seconds": 5,
        "oidc_timeout_seconds": 5,
        "oidc_leeway_seconds": 10,
        "oidc_max_token_bytes": 16384,
        "oidc_allow_loopback_http": True,
    }
    return SimpleNamespace(**(fields | updates))


@pytest.fixture(scope="module")
def keys():
    return [rsa.generate_private_key(public_exponent=65537, key_size=2048) for _ in range(2)]


def jwk(key, kid="key-1", **updates):
    return (
        json.loads(RSAAlgorithm.to_jwk(key.public_key()))
        | {
            "kid": kid,
            "use": "sig",
            "alg": "RS256",
        }
        | updates
    )


def claims(**updates):
    now = int(time.time())
    return {
        "iss": ISSUER,
        "sub": "subject-123",
        "aud": ["account", "docmind-api"],
        "azp": "docmind-browser",
        "typ": "Bearer",
        "iat": now - 5,
        "exp": now + 300,
    } | updates


def signed(key, *, payload=None, kid="key-1", header=None):
    return jwt.encode(
        claims() if payload is None else payload,
        key,
        algorithm="RS256",
        headers={"kid": kid, **(header or {})},
    )


def compact(key, header, payload, algorithm=None):
    def encode(raw):
        if isinstance(raw, dict):
            raw = json.dumps(raw).encode()
        elif isinstance(raw, str):
            raw = raw.encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=")

    data = encode(header) + b"." + encode(payload)
    signature = key.sign(data, padding.PKCS1v15(), algorithm or hashes.SHA256())
    return (data + b"." + base64.urlsafe_b64encode(signature).rstrip(b"=")).decode()


@pytest.fixture
def factory(keys):
    clients = []

    def create(*, document=None, handler=None, settings=None):
        calls = []

        def receive(request):
            calls.append(request)
            if handler is not None:
                return handler(request)
            return httpx2.Response(200, json=document or {"keys": [jwk(keys[0])]})

        client = httpx2.Client(transport=httpx2.MockTransport(receive))
        clients.append(client)
        return KeycloakTokenVerifier(settings or configuration(), client=client), calls

    yield create
    for client in clients:
        client.close()


class Clock:
    def __init__(self):
        self.value = 1000.0

    def __call__(self):
        return self.value

    def advance(self, seconds):
        self.value += seconds


@pytest.fixture
def clock(monkeypatch):
    result = Clock()
    monkeypatch.setattr(token_module, "monotonic", result)
    return result


def assert_error(verifier, token, status=401):
    with pytest.raises(APIError) as error:
        verifier.verify(token)
    assert error.value.status_code == status
    assert error.value.code == ("auth_invalid_token" if status == 401 else "auth_unavailable")
    assert token not in error.value.message
    assert error.value.context is None
    return error.value


def test_valid_keycloak_bearer_with_header_jwt_returns_only_verified_identity(factory, keys):
    verifier, calls = factory()
    payload = claims()
    result = verifier.verify(signed(keys[0], payload=payload))
    assert result == VerifiedIdentity(ISSUER, "subject-123", payload["exp"])
    with pytest.raises(FrozenInstanceError):
        result.subject = "replacement"
    assert len(calls) == 1 and str(calls[0].url) == JWKS_URL
    assert "authorization" not in calls[0].headers


def test_single_audience_and_optional_valid_nbf_are_supported(factory, keys):
    verifier, _ = factory()
    result = verifier.verify(
        signed(keys[0], payload=claims(aud="docmind-api", nbf=int(time.time()) - 10))
    )
    assert result.subject == "subject-123"


@pytest.mark.parametrize(
    "updates",
    [
        {"iss": "https://attacker.invalid/realms/docmind"},
        {"iss": ISSUER + "/"},
        {"aud": "account"},
        {"aud": ["account"]},
        {"aud": ["docmind-api", 1]},
        {"aud": []},
        {"aud": True},
        {"azp": "other-client"},
        {"typ": "ID"},
        {"typ": "Refresh"},
        {"typ": "bearer"},
        {"sub": ""},
        {"sub": "subject with whitespace"},
        {"sub": 123},
        {"sub": "a" * 256},
    ],
)
def test_signed_wrong_identity_policy_is_rejected_without_fetch(factory, keys, updates):
    verifier, calls = factory()
    assert_error(verifier, signed(keys[0], payload=claims(**updates)))
    assert calls == []


@pytest.mark.parametrize("field", token_module.REQUIRED_CLAIMS)
def test_all_mandatory_claims_are_required_before_fetch(factory, keys, field):
    verifier, calls = factory()
    payload = claims()
    del payload[field]
    assert_error(verifier, signed(keys[0], payload=payload))
    assert calls == []


@pytest.mark.parametrize("field", ["iat", "exp", "nbf"])
@pytest.mark.parametrize("value", [True, False, "123", 123.0, None, -1])
def test_numeric_dates_reject_coercion_and_booleans(factory, keys, field, value):
    verifier, calls = factory()
    assert_error(verifier, signed(keys[0], payload=claims(**{field: value})))
    assert calls == []


@pytest.mark.parametrize("case", ["expired", "future_iat", "future_nbf", "equal", "reversed"])
def test_signed_time_failures_remain_401(factory, keys, case):
    verifier, _ = factory()
    now = int(time.time())
    updates = {
        "expired": {"iat": now - 100, "exp": now - 30},
        "future_iat": {"iat": now + 30},
        "future_nbf": {"nbf": now + 30},
        "equal": {"iat": now, "exp": now},
        "reversed": {"iat": now + 1, "exp": now},
    }[case]
    assert_error(verifier, signed(keys[0], payload=claims(**updates)))


def test_small_clock_skew_is_explicit_and_bounded(factory, keys):
    verifier, _ = factory(settings=configuration(oidc_leeway_seconds=10))
    now = int(time.time())
    assert (
        verifier.verify(
            signed(keys[0], payload=claims(iat=now - 100, exp=now - 3, nbf=now + 3))
        ).subject
        == "subject-123"
    )


@pytest.mark.parametrize(
    "header",
    [
        {"alg": "none"},
        {"alg": "HS256"},
        {"alg": "PS256"},
        {"kid": ""},
        {"kid": "a" * 201},
        {"kid": ["key-1"]},
        {"typ": "ID"},
        {"jku": "http://169.254.169.254/latest/meta-data"},
        {"x5u": "https://attacker.invalid/key"},
        {"jwk": {"kty": "RSA"}},
        {"x5c": ["certificate"]},
        {"crit": []},
        {"b64": False},
        {"zip": "DEF"},
    ],
)
def test_dangerous_or_unsupported_headers_never_choose_network(factory, keys, header):
    verifier, calls = factory()
    token = compact(keys[0], {"alg": "RS256", "kid": "key-1", "typ": "JWT"} | header, claims())
    assert_error(verifier, token)
    assert calls == []


def test_rsa_algorithm_and_signature_must_match_header(factory, keys):
    verifier, _ = factory()
    token = compact(
        keys[0], {"alg": "RS256", "kid": "key-1", "typ": "JWT"}, claims(), hashes.SHA512()
    )
    assert_error(verifier, token)
    assert_error(verifier, signed(keys[1]))


@pytest.mark.parametrize(
    "header,payload",
    [
        ('{"alg":"RS256","alg":"RS256","kid":"key-1","typ":"JWT"}', None),
        (r'{"alg":"none","\u0061lg":"RS256","kid":"key-1","typ":"JWT"}', None),
        (None, '{"exp":1,"exp":2}'),
        (None, r'{"exp":1,"\u0065xp":2}'),
        (None, '{"exp":NaN}'),
        (None, '{"exp":Infinity}'),
        (None, "[]"),
        ("[]", None),
        (None, b"\xff"),
        (None, "[" * 1500 + "0" + "]" * 1500),
    ],
)
def test_ambiguous_or_malformed_signed_json_is_401(factory, keys, header, payload):
    verifier, calls = factory()
    token = compact(
        keys[0],
        {"alg": "RS256", "kid": "key-1", "typ": "JWT"} if header is None else header,
        claims() if payload is None else payload,
    )
    assert_error(verifier, token)
    assert calls == []


@pytest.mark.parametrize("token", ["", "one", "a.b", "a.b.c.d", "a.b.=", "é.é.é", None, 42])
def test_invalid_compact_input_never_fetches(factory, token):
    verifier, calls = factory()
    with pytest.raises(APIError) as error:
        verifier.verify(token)
    assert error.value.status_code == 401 and calls == []


def test_token_and_header_resource_limits_are_enforced(factory, keys):
    verifier, calls = factory(settings=configuration(oidc_max_token_bytes=1024))
    assert_error(verifier, signed(keys[0], payload=claims(ignored="a" * 2000)))
    wide_header = {"alg": "RS256", "kid": "key-1", "typ": "JWT", "ignored": "a" * 3000}
    normal, more_calls = factory()
    assert_error(normal, compact(keys[0], wide_header, claims()))
    assert calls == more_calls == []


def test_jwks_can_contain_unused_encryption_and_other_algorithm_keys(factory, keys):
    verifier, _ = factory(
        document={
            "keys": [
                jwk(keys[1], "encryption", use="enc", alg="RSA-OAEP"),
                jwk(keys[1], "rs512", alg="RS512"),
                jwk(keys[0]),
            ]
        }
    )
    assert verifier.verify(signed(keys[0])).subject == "subject-123"


@pytest.mark.parametrize(
    "change",
    [
        {"d": "private-material"},
        {"p": "private-material"},
        {"k": "private-material"},
        {"key_ops": ["sign"]},
        {"key_ops": ["verify", "sign"]},
        {"n": "invalid*"},
        {"e": "AAEAAQ"},
        {"e": ""},
        {"n": 123},
    ],
)
def test_invalid_or_private_signing_jwks_is_503(factory, keys, change):
    verifier, _ = factory(document={"keys": [jwk(keys[0], **change)]})
    assert_error(verifier, signed(keys[0]), 503)


def test_weak_rsa_key_and_duplicate_kid_are_503(factory, keys):
    weak = rsa.generate_private_key(public_exponent=65537, key_size=1024)
    for document in [
        {"keys": [jwk(weak)]},
        {"keys": [jwk(keys[0]), jwk(keys[1])]},
        {"keys": [jwk(keys[0]), jwk(keys[1], use="enc", alg="RSA-OAEP")]},
    ]:
        verifier, _ = factory(document=document)
        assert_error(verifier, signed(keys[0]), 503)


@pytest.mark.parametrize(
    "document",
    [
        {"keys": []},
        {"keys": {}},
        {"keys": ["invalid"]},
        {"keys": [{"kty": "RSA"}]},
        {"keys": [{"kid": str(i), "use": "enc"} for i in range(33)]},
    ],
)
def test_unusable_or_oversized_key_set_is_503(factory, keys, document):
    verifier, _ = factory(document=document)
    assert_error(verifier, signed(keys[0]), 503)


@pytest.mark.parametrize(
    "failure", ["timeout", "redirect", "status", "html", "size", "duplicate", "syntax"]
)
def test_jwks_transport_and_json_fail_closed(factory, keys, failure):
    def handler(request):
        if failure == "timeout":
            raise httpx2.ReadTimeout("upstream details must not enter response", request=request)
        if failure == "redirect":
            return httpx2.Response(302, headers={"Location": "https://attacker.invalid/key"})
        if failure == "status":
            return httpx2.Response(500, json={"secret": "upstream-details"})
        if failure == "html":
            return httpx2.Response(200, text="<html>private upstream diagnostics</html>")
        body = {
            "size": b" " * (token_module.MAX_JWKS_BYTES + 1),
            "duplicate": b'{"keys":[],"keys":[]}',
            "syntax": b"{",
        }[failure]
        return httpx2.Response(200, content=body, headers={"Content-Type": "application/json"})

    verifier, calls = factory(handler=handler)
    error = assert_error(verifier, signed(keys[0]), 503)
    assert "upstream" not in error.message and len(calls) == 1
    assert str(calls[0].url) == JWKS_URL


def test_warm_cache_avoids_fetch_and_readiness_reuses_it(factory, keys, clock):
    verifier, calls = factory()
    verifier.check()
    for _ in range(10):
        assert verifier.verify(signed(keys[0])).subject == "subject-123"
    clock.advance(299)
    verifier.check()
    assert len(calls) == 1


def test_unknown_kid_cooldown_bounds_refresh_and_accepts_rotation(factory, keys, clock):
    active = {"keys": [jwk(keys[0])]}
    verifier, calls = factory(handler=lambda request: httpx2.Response(200, json=active))
    verifier.check()
    for i in range(100):
        assert_error(verifier, signed(keys[1], kid=f"unknown-{i}"))
    assert len(calls) == 1
    clock.advance(5)
    active["keys"].append(jwk(keys[1], "key-2"))
    assert verifier.verify(signed(keys[1], kid="key-2")).subject == "subject-123"
    assert len(calls) == 2
    for i in range(100):
        assert_error(verifier, signed(keys[1], kid=f"new-unknown-{i}"))
    assert len(calls) == 2 and len(verifier._keys) == 2


def test_unknown_kid_refreshes_once_then_remains_401(factory, keys, clock):
    verifier, calls = factory()
    verifier.check()
    clock.advance(5)
    for _ in range(5):
        assert_error(verifier, signed(keys[1], kid="unknown"))
    assert len(calls) == 2


def test_expired_cache_never_falls_back_when_idp_is_down(factory, keys, clock):
    unavailable = False

    def handler(request):
        if unavailable:
            raise httpx2.ConnectError("private upstream diagnostic", request=request)
        return httpx2.Response(200, json={"keys": [jwk(keys[0])]})

    verifier, calls = factory(handler=handler)
    verifier.check()
    unavailable = True
    clock.advance(301)
    for _ in range(5):
        assert_error(verifier, signed(keys[0]), 503)
    assert len(calls) == 2
    clock.advance(5)
    assert_error(verifier, signed(keys[0]), 503)
    assert len(calls) == 3
    unavailable = False
    clock.advance(5)
    assert verifier.verify(signed(keys[0])).subject == "subject-123"


def test_failed_unknown_key_refresh_does_not_extend_successful_cache(factory, keys, clock):
    unavailable = False

    def handler(request):
        if unavailable:
            raise httpx2.ConnectError("connection failed", request=request)
        return httpx2.Response(200, json={"keys": [jwk(keys[0])]})

    verifier, calls = factory(handler=handler)
    verifier.check()
    unavailable = True
    clock.advance(250)
    assert_error(verifier, signed(keys[1], kid="unknown"), 503)
    assert verifier.verify(signed(keys[0])).subject == "subject-123"
    clock.advance(51)
    assert_error(verifier, signed(keys[0]), 503)
    assert len(calls) == 3


@pytest.mark.parametrize("fail", [False, True])
def test_concurrent_cold_requests_share_one_refresh(factory, keys, clock, fail):
    def handler(request):
        if fail:
            raise httpx2.ConnectError("offline", request=request)
        return httpx2.Response(200, json={"keys": [jwk(keys[0])]})

    verifier, calls = factory(handler=handler)
    payload = claims()
    token = signed(keys[0], payload=payload)

    def verify(_index):
        try:
            return verifier.verify(token)
        except APIError as exc:
            return exc.status_code

    with ThreadPoolExecutor(max_workers=20) as pool:
        results = list(pool.map(verify, range(20)))
    assert len(calls) == 1
    assert results == (
        [503] * 20 if fail else [VerifiedIdentity(ISSUER, "subject-123", payload["exp"])] * 20
    )


@pytest.mark.parametrize(
    "issuer,allow",
    [
        ("http://sso.example.com/realms/docmind", True),
        (ISSUER, False),
        ("https://user:password@sso.example.com/realms/docmind", False),
        ("https://sso.example.com/realms/docmind?key=value", False),
        ("https://sso.example.com/realms/docmind#fragment", False),
        ("https://sso.example.com/realms/docmind/", False),
        ("https://sso.example.com", False),
    ],
)
def test_only_explicit_loopback_http_or_clean_https_is_allowed(issuer, allow):
    with pytest.raises(ValueError):
        KeycloakTokenVerifier(configuration(oidc_issuer=issuer, oidc_allow_loopback_http=allow))


def test_owned_client_disables_environment_proxy_and_verifier_closes_it(monkeypatch):
    captured = {}
    real_client = httpx2.Client

    def client(**kwargs):
        captured.update(kwargs)
        return real_client(**kwargs)

    monkeypatch.setattr(token_module.httpx2, "Client", client)
    verifier = KeycloakTokenVerifier(configuration())
    try:
        assert captured["trust_env"] is False and captured["follow_redirects"] is False
    finally:
        verifier.close()
    assert verifier.client.is_closed


@pytest.mark.parametrize(
    "field,value",
    [
        ("oidc_jwks_cache_seconds", float("nan")),
        ("oidc_jwks_min_refresh_seconds", float("inf")),
        ("oidc_timeout_seconds", float("nan")),
        ("oidc_leeway_seconds", float("nan")),
    ],
)
def test_nonfinite_config_cannot_disable_cache_or_timeout_bounds(field, value):
    with pytest.raises(ValueError):
        KeycloakTokenVerifier(configuration(**{field: value}))
