"""Trusted key transport may differ from public issuer; JWT policy never does."""

import ipaddress
import json
import ssl
import threading
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import httpx2
import jwt
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from jwt.algorithms import RSAAlgorithm

from app.access.tokens import KeycloakTokenVerifier
from app.config import Settings
from app.errors import APIError

PUBLIC = "http://127.0.0.1:28080/realms/docmind"
INTERNAL = "http://keycloak:8080/realms/docmind/protocol/openid-connect/certs"
CERTS = "/protocol/openid-connect/certs"


def configuration(**updates):
    return Settings(
        _env_file=None, **{"oidc_issuer": PUBLIC, "oidc_allow_loopback_http": True, **updates}
    )


@pytest.fixture(scope="module")
def key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)


def signed(key, **updates):
    now = int(time.time())
    payload = {
        "iss": PUBLIC,
        "aud": "docmind-api",
        "azp": "docmind-browser",
        "sub": "lab-subject",
        "typ": "Bearer",
        "iat": now - 1,
        "exp": now + 300,
        **updates,
    }
    return jwt.encode(payload, key, algorithm="RS256", headers={"kid": "lab-key", "typ": "JWT"})


def jwks(key):
    public_key = json.loads(RSAAlgorithm.to_jwk(key.public_key()))
    return {"keys": [{**public_key, "kid": "lab-key", "use": "sig", "alg": "RS256"}]}


def test_default_endpoint_is_compatible_with_old_settings_without_the_new_field(key):
    settings = configuration()
    assert settings.oidc_jwks_url == ""
    old_settings = SimpleNamespace(**settings.model_dump(exclude={"oidc_jwks_url"}))
    calls = []

    def receive(request):
        calls.append(str(request.url))
        return httpx2.Response(200, json=jwks(key))

    with httpx2.Client(transport=httpx2.MockTransport(receive)) as client:
        verifier = KeycloakTokenVerifier(old_settings, client=client)
        identity = verifier.verify(signed(key))
        assert verifier.jwks_url == PUBLIC + CERTS
        assert identity.issuer == PUBLIC
    assert calls == [PUBLIC + CERTS]


def test_internal_transport_verifies_real_signature_but_rejects_internal_issuer_and_bad_policy(key):
    calls = []

    def receive(request):
        calls.append(str(request.url))
        assert request.headers["accept"] == "application/json"
        return httpx2.Response(200, json=jwks(key))

    with httpx2.Client(transport=httpx2.MockTransport(receive)) as client:
        verifier = KeycloakTokenVerifier(configuration(oidc_jwks_url=INTERNAL), client=client)
        verifier.check()
        identity = verifier.verify(signed(key))
        assert identity.issuer == PUBLIC
        assert identity.subject == "lab-subject"
        assert verifier.issuer == PUBLIC
        for bad_claims in (
            {"iss": "http://keycloak:8080/realms/docmind"},
            {"iss": "https://attacker.example/realms/docmind"},
            {"aud": "other-api"},
            {"azp": "other-client"},
        ):
            with pytest.raises(APIError) as caught:
                verifier.verify(signed(key, **bad_claims))
            assert caught.value.code == "auth_invalid_token"
        attacker_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        with pytest.raises(APIError, match="访问令牌无效"):
            verifier.verify(signed(attacker_key))
        assert calls == [INTERNAL]  # Cache belongs to this verifier's original public issuer.


@pytest.mark.parametrize(
    "override",
    [
        "http://keycloak:8080/realms/other/protocol/openid-connect/certs",
        INTERNAL + "/",
        INTERNAL + "?",
        INTERNAL + "?token=private",
        INTERNAL + "#",
        INTERNAL + "#x",
        INTERNAL.replace("keycloak", "user:secret@keycloak"),
        INTERNAL.replace("docmind", "%64ocmind"),
        INTERNAL.replace("/docmind/", "/docmind/../docmind/"),
        INTERNAL.replace("/docmind/", "/docmind/./"),
        INTERNAL.replace("http://", "file://"),
        INTERNAL.replace("http://", "http:\\\\"),
        INTERNAL.replace("keycloak:8080", "169.254.169.254"),
        INTERNAL.replace("keycloak:8080", "10.0.0.8:8080"),
        INTERNAL.replace("keycloak:8080", "other-service:8080"),
        INTERNAL.replace("keycloak:8080", "keycloak:8081"),
        INTERNAL.replace("keycloak:8080", "keycloak:0"),
        INTERNAL + " ",
    ],
)
def test_url_attacks_and_unapproved_http_targets_fail_in_settings_and_verifier(override):
    with pytest.raises(ValueError):
        configuration(oidc_jwks_url=override)
    unsafe = configuration().model_copy(update={"oidc_jwks_url": override})
    with pytest.raises(ValueError):
        KeycloakTokenVerifier(unsafe)


@pytest.mark.parametrize(
    "issuer,allow,override",
    [
        ("https://login.example.test/realms/docmind", True, INTERNAL),
        ("https://login.example.test/realms/docmind", False, INTERNAL),
        (PUBLIC, False, INTERNAL),
        ("http://localhost:28080/realms/docmind", True, INTERNAL),
        (
            "https://login.example.test/realms/docmind",
            False,
            "https://169.254.169.254/realms/docmind/protocol/openid-connect/certs",
        ),
    ],
)
def test_http_transport_requires_explicit_literal_loopback_lab_and_never_downgrades_https(
    issuer, allow, override
):
    with pytest.raises(ValueError):
        configuration(oidc_issuer=issuer, oidc_allow_loopback_http=allow, oidc_jwks_url=override)


def test_production_https_transport_explicitly_keeps_tls_verification_and_no_redirects(monkeypatch):
    observed = {}
    real_client = httpx2.Client

    def client_factory(**options):
        observed.update(options)
        return real_client(transport=httpx2.MockTransport(lambda _: httpx2.Response(503)))

    monkeypatch.setattr("app.access.tokens.httpx2.Client", client_factory)
    verifier = KeycloakTokenVerifier(
        configuration(
            oidc_issuer="https://login.example.test/realms/docmind",
            oidc_allow_loopback_http=False,
            oidc_jwks_url="https://keys.example.test/realms/docmind/protocol/openid-connect/certs",
        )
    )
    try:
        assert verifier.issuer == "https://login.example.test/realms/docmind"
        assert observed["verify"] is True
        assert observed["follow_redirects"] is False
        assert observed["trust_env"] is False
    finally:
        verifier.close()


def test_real_https_transport_rejects_an_untrusted_self_signed_certificate(tmp_path, key):
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "loopback-oidc-test")])
    now = datetime.now(UTC)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(minutes=5))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = tmp_path / "test-cert.pem", tmp_path / "test-key.pem"
    cert_path.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert_path, key_path)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.05))
    thread.start()
    issuer = f"https://127.0.0.1:{server.server_port}/realms/docmind"
    verifier = KeycloakTokenVerifier(
        configuration(
            oidc_issuer=issuer,
            oidc_allow_loopback_http=False,
            oidc_jwks_url=issuer + CERTS,
            oidc_timeout_seconds=1,
        )
    )
    try:
        with pytest.raises(APIError) as caught:
            verifier.check()
        assert caught.value.code == "auth_unavailable"
        assert requests == []  # TLS rejected before sending the HTTP key request.
    finally:
        verifier.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)
        assert not thread.is_alive()
