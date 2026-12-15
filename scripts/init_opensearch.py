"""Create project-local TLS and a namespace-scoped service account; no demo users."""

import ipaddress
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_urlsafe

import bcrypt
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from dotenv import dotenv_values, set_key

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/opensearch"


def write_new(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def initialize():
    config = DATA / "security"
    certs = DATA / "certs"
    marker = DATA / "initialized.json"
    values = dotenv_values(ROOT / ".env")
    if marker.exists():
        if not values.get("DOCMIND_OPENSEARCH_PASSWORD"):
            raise RuntimeError(
                "Existing search configuration requires the original service credential"
            )
        print("Existing OpenSearch initialization preserved.")
        return
    if config.exists() or certs.exists():
        raise RuntimeError(
            "Partial initialization found; inspect it before replacing any security files"
        )
    password = values.get("DOCMIND_OPENSEARCH_PASSWORD") or token_urlsafe(32)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DocMind Local Search CA")])
    now = datetime.now(UTC)
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=730))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=True,
                key_encipherment=False,
                key_cert_sign=True,
                crl_sign=True,
                content_commitment=False,
                data_encipherment=False,
                key_agreement=False,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .sign(ca_key, hashes.SHA256())
    )
    write_new(certs / "ca.pem", ca.public_bytes(serialization.Encoding.PEM))

    def key_bytes(key):
        return key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    write_new(certs / "ca-key.pem", key_bytes(ca_key))
    for name in ("node", "admin"):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = x509.Name(
            [
                x509.NameAttribute(
                    NameOID.COMMON_NAME,
                    "docmind-search" if name == "node" else "docmind-search-admin",
                )
            ]
        )
        certificate = (
            x509.CertificateBuilder()
            .subject_name(subject)
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=365))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.SERVER_AUTH, ExtendedKeyUsageOID.CLIENT_AUTH]
                    if name == "node"
                    else [ExtendedKeyUsageOID.CLIENT_AUTH]
                ),
                critical=False,
            )
        )
        if name == "node":
            certificate = certificate.add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.DNSName("localhost"),
                        x509.DNSName("opensearch"),
                        x509.DNSName("docmind-search"),
                        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                    ]
                ),
                critical=False,
            )
        signed = certificate.sign(ca_key, hashes.SHA256())
        write_new(certs / (name + ".pem"), signed.public_bytes(serialization.Encoding.PEM))
        write_new(certs / (name + "-key.pem"), key_bytes(key))

    def yaml(name, kind, body=""):
        write_new(
            config / name, (f'_meta:\n  type: "{kind}"\n  config_version: 2\n' + body).encode()
        )

    yaml(
        "config.yml",
        "config",
        """config:
  dynamic:
    http:
      anonymous_auth_enabled: false
    authc:
      basic_internal_auth_domain:
        http_enabled: true
        transport_enabled: false
        order: 0
        http_authenticator:
          type: basic
          challenge: true
        authentication_backend:
          type: internal
    authz: {}
""",
    )
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()
    yaml(
        "internal_users.yml",
        "internalusers",
        f'''docmind_service:
  hash: "{hashed}"
  reserved: true
  backend_roles: ["docmind_backend"]
''',
    )
    yaml(
        "roles.yml",
        "roles",
        """docmind_index_service:
  reserved: true
  cluster_permissions:
    - "cluster:monitor/main"
    - "cluster:monitor/health"
    - "indices:data/write/bulk"
  index_permissions:
    - index_patterns: ["docmind_*"]
      allowed_actions: ["indices_all"]
  tenant_permissions: []
docmind_multi_read:
  reserved: false
  cluster_permissions:
    - "indices:data/read/mget"
    - "indices:data/read/scroll"
    - "indices:data/read/scroll/clear"
  index_permissions: []
  tenant_permissions: []
""",
    )
    yaml(
        "roles_mapping.yml",
        "rolesmapping",
        """docmind_index_service:
  reserved: true
  backend_roles: ["docmind_backend"]
  users: ["docmind_service"]
docmind_multi_read:
  reserved: false
  backend_roles: ["docmind_backend"]
  users: ["docmind_service"]
""",
    )
    for name, kind in [
        ("action_groups.yml", "actiongroups"),
        ("tenants.yml", "tenants"),
        ("nodes_dn.yml", "nodesdn"),
    ]:
        yaml(name, kind)
    yaml("allowlist.yml", "allowlist", "config:\n  enabled: false\n  requests: {}\n")
    # Private CA/admin keys stay on the host; compose mounts only three node TLS files.
    for key, value in {
        "DOCMIND_OPENSEARCH_URL": "https://127.0.0.1:19200",
        "DOCMIND_OPENSEARCH_USERNAME": "docmind_service",
        "DOCMIND_OPENSEARCH_PASSWORD": password,
        "DOCMIND_OPENSEARCH_CA_FILE": str(certs / "ca.pem"),
    }.items():
        if key not in values:
            set_key(ROOT / ".env", key, value)
    write_new(
        marker,
        json.dumps(
            {
                "tls": "project CA with hostname verification",
                "user": "docmind_service",
                "allowed_indices": "docmind_*",
                "demo_users": False,
                "created_at": now.isoformat(),
            }
        ).encode(),
    )
    print(
        "OpenSearch TLS and scoped service identity initialized under D-drive data. "
        "Secrets not displayed."
    )


if __name__ == "__main__":
    initialize()
