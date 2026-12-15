"""Bounded Keycloak access-token verification against one server-owned JWKS endpoint.

Keycloak's payload ``typ=Bearer`` is distinct from the JOSE header ``typ=JWT``.
No token claim or JOSE key locator can change the endpoint or cryptographic policy.
"""

import base64
import binascii
import ipaddress
import json
import math
import re
import threading
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit

import httpx2
import jwt
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPublicKey
from jwt.algorithms import RSAAlgorithm

from app.errors import APIError

MAX_JWKS_BYTES = 256 * 1024
MAX_JWKS_KEYS = 32
MAX_HEADER_BYTES = 2048
REQUIRED_CLAIMS = ["iss", "sub", "aud", "azp", "exp", "iat", "typ"]
_BASE64URL = re.compile(r"^[A-Za-z0-9_-]+$")
_FORBIDDEN_HEADERS = {"jku", "x5u", "jwk", "x5c", "crit", "b64", "zip"}
_PRIVATE_KEY_FIELDS = {"d", "p", "q", "dp", "dq", "qi", "oth", "k"}


@dataclass(frozen=True)
class VerifiedIdentity:
    issuer: str
    subject: str
    verified_credential_expires_at: float | None = None


def _invalid() -> APIError:
    return APIError(401, "auth_invalid_token", "访问令牌无效或已过期，请重新登录。")


def _unavailable() -> APIError:
    return APIError(503, "auth_unavailable", "身份验证服务暂不可用，请稍后重试。")


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON member")
        result[key] = value
    return result


def _constant(_value):
    raise ValueError("Non-finite JSON number")


def _json(raw: bytes) -> dict:
    result = json.loads(raw.decode("utf-8"), object_pairs_hook=_object, parse_constant=_constant)
    if not isinstance(result, dict):
        raise ValueError("JSON object required")
    return result


def _decode_segment(segment: str, limit: int) -> bytes:
    if not segment or not _BASE64URL.fullmatch(segment):
        raise ValueError("Invalid compact encoding")
    raw = base64.b64decode(segment + "=" * (-len(segment) % 4), altchars=b"-_", validate=True)
    if len(raw) > limit or base64.urlsafe_b64encode(raw).decode().rstrip("=") != segment:
        raise ValueError("Invalid compact encoding")
    return raw


def _identifier(value, limit=200) -> bool:
    return (
        isinstance(value, str)
        and 0 < len(value) <= limit
        and value.isascii()
        and all(33 <= ord(char) <= 126 for char in value)
    )


def _issuer_url(issuer: str, allow_loopback_http: bool) -> str:
    if not isinstance(issuer, str) or not issuer or len(issuer) > 2048 or "\\" in issuer:
        raise ValueError("A fixed Keycloak issuer is required")
    parsed = urlsplit(issuer)
    try:
        loopback = ipaddress.ip_address(parsed.hostname or "").is_loopback
    except ValueError:
        loopback = parsed.hostname == "localhost"
    allowed_scheme = parsed.scheme == "https" or (
        parsed.scheme == "http" and allow_loopback_http and loopback
    )
    if (
        not allowed_scheme
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or parsed.query
        or parsed.fragment
        or not parsed.path
        or issuer.endswith("/")
    ):
        raise ValueError("Issuer requires HTTPS; HTTP is explicitly limited to loopback")
    # Accessing .port also validates invalid/malicious textual port values.
    _ = parsed.port
    return issuer


def trusted_jwks_url(issuer: str, override: str, allow_loopback_http: bool) -> str:
    """Resolve a server-owned transport endpoint without changing token identity.

    HTTPS deployments keep certificate verification. The one HTTP service alias is
    solely for the explicit loopback Docker lab; public tokens still name issuer.
    Neither tokens nor request headers participate in this configuration boundary.
    """
    canonical = _issuer_url(issuer, allow_loopback_http)
    if override == "":
        return canonical + "/protocol/openid-connect/certs"
    for value in (canonical, override):
        if (
            not isinstance(value, str)
            or not value
            or len(value) > 2048
            or not value.isascii()
            or any(char.isspace() or ord(char) < 33 for char in value)
            or any(char in value for char in "\\%?#")
        ):
            raise ValueError("JWKS requires a canonical server-owned URL")
    source, target = urlsplit(canonical), urlsplit(override)
    try:
        port = target.port
    except ValueError:
        raise ValueError("JWKS requires a valid port") from None
    expected_path = source.path + "/protocol/openid-connect/certs"
    if (
        target.scheme not in {"http", "https"}
        or not target.hostname
        or target.username is not None
        or target.password is not None
        or target.path != expected_path
        or any(segment in {".", "..", ""} for segment in target.path.split("/")[1:])
        or (port is not None and not 1 <= port <= 65535)
    ):
        raise ValueError("JWKS must use the configured issuer realm certificate path")
    try:
        target_ip = ipaddress.ip_address(target.hostname)
    except ValueError:
        target_ip = None
        if re.fullmatch(
            r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
            r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*",
            target.hostname,
        ) is None:
            raise ValueError("JWKS requires a canonical DNS service name")
    if target_ip is not None and not target_ip.is_loopback:
        raise ValueError("JWKS IP addresses are limited to explicit loopback endpoints")
    if target.scheme == "http":
        try:
            source_loopback = ipaddress.ip_address(source.hostname or "").is_loopback
        except ValueError:
            source_loopback = False
        lab_destination = (
            target_ip is not None and target_ip.is_loopback
        ) or (target.hostname == "keycloak" and port == 8080)
        if not (
            allow_loopback_http and source.scheme == "http" and source_loopback and lab_destination
        ):
            raise ValueError("HTTP JWKS is limited to the explicitly enabled loopback Docker lab")
    return override


class KeycloakTokenVerifier:
    def __init__(self, settings, client=None):
        self.issuer = _issuer_url(settings.oidc_issuer, settings.oidc_allow_loopback_http)
        self.audience = settings.oidc_audience
        self.client_id = settings.oidc_client_id
        if not _identifier(self.audience, 256) or not _identifier(self.client_id, 256):
            raise ValueError("A fixed audience and client ID are required")
        self.jwks_url = trusted_jwks_url(
            self.issuer, getattr(settings, "oidc_jwks_url", ""), settings.oidc_allow_loopback_http
        )
        self.cache_seconds = float(settings.oidc_jwks_cache_seconds)
        self.min_refresh_seconds = float(settings.oidc_jwks_min_refresh_seconds)
        self.timeout_seconds = float(settings.oidc_timeout_seconds)
        self.leeway_seconds = float(settings.oidc_leeway_seconds)
        self.max_token_bytes = int(settings.oidc_max_token_bytes)
        if (
            not all(
                math.isfinite(value)
                for value in (
                    self.cache_seconds,
                    self.min_refresh_seconds,
                    self.timeout_seconds,
                    self.leeway_seconds,
                )
            )
            or self.cache_seconds <= 0
            or self.min_refresh_seconds <= 0
            or self.timeout_seconds <= 0
            or not 0 <= self.leeway_seconds <= 60
            or not 256 <= self.max_token_bytes <= 65536
        ):
            raise ValueError("Invalid token-verification resource limits")
        self._owned_client = client is None
        self.client = client or httpx2.Client(
            timeout=httpx2.Timeout(self.timeout_seconds),
            verify=True,
            follow_redirects=False,
            trust_env=False,
            limits=httpx2.Limits(max_connections=2, max_keepalive_connections=2),
        )
        self._lock = threading.Lock()
        self._keys: dict[str, RSAPublicKey] = {}
        self._expires_at = 0.0
        self._next_refresh_at = 0.0

    def close(self) -> None:
        if self._owned_client:
            self.client.close()

    def _fetch_keys(self) -> dict[str, RSAPublicKey]:
        try:
            with self.client.stream(
                "GET",
                self.jwks_url,
                headers={"Accept": "application/json"},
                timeout=self.timeout_seconds,
                follow_redirects=False,
            ) as response:
                if response.status_code != 200 or response.headers.get("content-type", "").split(
                    ";", 1
                )[0].strip().lower() not in {
                    "application/json",
                    "application/jwk-set+json",
                }:
                    raise ValueError("JWKS unavailable")
                raw = bytearray()
                for part in response.iter_bytes():
                    if len(raw) + len(part) > MAX_JWKS_BYTES:
                        raise ValueError("JWKS resource limit")
                    raw.extend(part)
            document = _json(bytes(raw))
            entries = document.get("keys")
            if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_JWKS_KEYS:
                raise ValueError("Invalid JWKS")
            result, seen = {}, set()
            for entry in entries:
                if not isinstance(entry, dict) or not _identifier(entry.get("kid")):
                    raise ValueError("Invalid JWK identity")
                kid = entry["kid"]
                if kid in seen or _PRIVATE_KEY_FIELDS.intersection(entry):
                    raise ValueError("Ambiguous or private JWK")
                seen.add(kid)
                # Keycloak also publishes encryption or alternative-algorithm keys.
                # Those are not trusted signing keys for this application's policy.
                if (entry.get("use"), entry.get("kty"), entry.get("alg")) != (
                    "sig",
                    "RSA",
                    "RS256",
                ):
                    continue
                if "key_ops" in entry and entry["key_ops"] != ["verify"]:
                    raise ValueError("Invalid signing-key operations")
                modulus, exponent = entry.get("n"), entry.get("e")
                if not isinstance(modulus, str) or not isinstance(exponent, str):
                    raise ValueError("Invalid RSA representation")
                n_raw = _decode_segment(modulus, 1024)
                e_raw = _decode_segment(exponent, 8)
                if not n_raw or not e_raw or n_raw[0] == 0 or e_raw[0] == 0:
                    raise ValueError("Invalid RSA representation")
                key = RSAAlgorithm.from_jwk(entry)
                if not isinstance(key, RSAPublicKey) or not 2048 <= key.key_size <= 8192:
                    raise ValueError("Invalid RSA signing key")
                result[kid] = key
            if not result:
                raise ValueError("No permitted signing key")
            return result
        except (
            httpx2.HTTPError,
            ValueError,
            TypeError,
            KeyError,
            RecursionError,
            jwt.PyJWTError,
        ) as exc:
            raise _unavailable() from exc

    def _key(self, kid: str | None):
        # A single refresh serves concurrent requests. Both failed refreshes and
        # unknown kids share a bounded cooldown; no attacker-sized kid cache exists.
        with self._lock:
            now = monotonic()
            fresh = bool(self._keys) and now < self._expires_at
            if fresh and (kid is None or kid in self._keys):
                return self._keys.get(kid)
            if now < self._next_refresh_at:
                raise _invalid() if fresh else _unavailable()
            self._next_refresh_at = now + self.min_refresh_seconds
            keys = self._fetch_keys()
            self._keys = keys
            self._expires_at = monotonic() + self.cache_seconds
            self._next_refresh_at = monotonic() + self.min_refresh_seconds
            if kid is not None and kid not in keys:
                raise _invalid()
            return keys.get(kid)

    def check(self) -> None:
        """Check that a bounded, non-expired trusted signing-key set is available."""
        self._key(None)

    def _claims(self, token: str) -> tuple[dict, dict]:
        if not isinstance(token, str) or not token.isascii() or len(token) > self.max_token_bytes:
            raise ValueError("Invalid compact token")
        parts = token.split(".")
        if len(parts) != 3 or not parts[2] or not _BASE64URL.fullmatch(parts[2]):
            raise ValueError("Invalid compact token")
        header = _json(_decode_segment(parts[0], MAX_HEADER_BYTES))
        claims = _json(_decode_segment(parts[1], self.max_token_bytes))
        if (
            header.get("alg") != "RS256"
            or not _identifier(header.get("kid"))
            or header.get("typ") not in {"JWT", "at+jwt", "application/at+jwt"}
            or _FORBIDDEN_HEADERS.intersection(header)
        ):
            raise ValueError("Unsupported JOSE header")
        if any(name not in claims for name in REQUIRED_CLAIMS):
            raise ValueError("Required claim absent")
        audience = claims["aud"]
        if isinstance(audience, str):
            audiences = [audience]
        elif isinstance(audience, list) and 1 <= len(audience) <= 32:
            audiences = audience
        else:
            raise ValueError("Invalid audience representation")
        if (
            claims["iss"] != self.issuer
            or claims["azp"] != self.client_id
            or claims["typ"] != "Bearer"
            or not _identifier(claims["sub"], 255)
            or not all(_identifier(item, 256) for item in audiences)
            or self.audience not in audiences
        ):
            raise ValueError("Token does not match configured access policy")
        for name in ("exp", "iat", "nbf"):
            if name in claims and (
                type(claims[name]) is not int or not 0 <= claims[name] <= 253402300799
            ):
                raise ValueError("Invalid NumericDate")
        if claims["exp"] <= claims["iat"]:
            raise ValueError("Invalid token lifetime")
        return header, claims

    def verify(self, token: str) -> VerifiedIdentity:
        try:
            header, unverified = self._claims(token)
        except (ValueError, TypeError, KeyError, RecursionError, binascii.Error) as exc:
            raise _invalid() from exc
        key = self._key(header["kid"])
        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=["RS256"],
                audience=self.audience,
                issuer=self.issuer,
                leeway=self.leeway_seconds,
                options={"require": REQUIRED_CLAIMS},
            )
            # The duplicate-safe parser and library must agree on the exact payload.
            if claims != unverified:
                raise ValueError("Inconsistent JWT decoding")
            return VerifiedIdentity(
                issuer=claims["iss"],
                subject=claims["sub"],
                verified_credential_expires_at=claims["exp"],
            )
        except (jwt.PyJWTError, ValueError, TypeError, KeyError, OverflowError) as exc:
            raise _invalid() from exc
