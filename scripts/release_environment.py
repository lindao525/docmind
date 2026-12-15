"""Prepare and own a standalone release stack, without reading the developer .env.

The lab proves deployment wiring, not paid model execution. All mutations require
an intact run manifest and explicit release Compose files. Data is never deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

from dotenv import dotenv_values

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.ci_environment import (
    FORBIDDEN_PORTS,
    MODEL_FIXTURE_HOST,
    MODEL_SENTINEL,
    _search_files,
)

ROOT = Path(__file__).resolve().parents[1]
OWNER = "docmind-release-environment-v1"
SERVICES = (
    "postgres",
    "keycloak-postgres",
    "objects",
    "qdrant",
    "opensearch",
    "redis",
    "resource-control",
    "answer-cache",
    "keycloak",
    "api",
    "ingestion-worker",
    "ingestion-dispatcher",
    "maintenance-worker",
    "ledger-exporter",
    "otel-privacy-gateway",
    "otel-collector",
    "prometheus",
    "grafana",
    "tempo",
    "frontend",
    "migrate",
)
INFRA = (
    "postgres",
    "keycloak-postgres",
    "objects",
    "qdrant",
    "opensearch",
    "redis",
    "resource-control",
    "answer-cache",
    "keycloak",
)
LEGACY_PORT_DEFAULTS = {
    "DOCMIND_LAB_PORT": 28000,
    "DOCMIND_KEYCLOAK_LAB_PORT": 28080,
    "DOCMIND_POSTGRES_LAB_PORT": 25432,
    "DOCMIND_S3_LAB_PORT": 29000,
    "DOCMIND_QDRANT_LAB_PORT": 26333,
    "DOCMIND_OPENSEARCH_LAB_PORT": 29200,
    "DOCMIND_GRAFANA_LAB_PORT": 23000,
}
PORT_DEFAULTS = {"DOCMIND_LAB_PORT": 28000}
LAB_TOPOLOGY = "frontend-edge-v1"
IMAGE_KEYS = {
    "api": "DOCMIND_API_IMAGE",
    "frontend": "DOCMIND_FRONTEND_IMAGE",
    "keycloak": "DOCMIND_KEYCLOAK_IMAGE",
}
SECRET_KEYS = (
    "POSTGRES_ADMIN_PASSWORD",
    "POSTGRES_PASSWORD",
    "S3_ROOT_SECRET_KEY",
    "S3_SECRET_KEY",
    "QDRANT_API_KEY",
    "OPENSEARCH_PASSWORD",
    "REDIS_PASSWORD",
    "CONTROL_REDIS_PASSWORD",
    "ANSWER_CACHE_REDIS_PASSWORD",
    "ANSWER_CACHE_SECRET",
    "RESOURCE_KEY_SECRET",
    "KEYCLOAK_ADMIN_PASSWORD",
    "KEYCLOAK_DB_PASSWORD",
    "KEYCLOAK_DB_ADMIN_PASSWORD",
    "OBSERVABILITY_INGEST_TOKEN",
    "OBSERVABILITY_PSEUDONYM_KEY",
    "OBSERVABILITY_LEDGER_PASSWORD",
    "OBSERVABILITY_SCRAPE_TOKEN",
    "GRAFANA_ADMIN_PASSWORD",
)


class ReleaseError(RuntimeError):
    """Credential-free, stable operator error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _private(path: Path) -> None:
    path.chmod(0o600)
    if os.name == "nt":
        # chmod alone does not remove inherited Windows read ACLs.
        identity = subprocess.run(
            ["whoami", "/user", "/fo", "csv", "/nh"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        ).stdout
        sid = re.search(r"S-1-5-[0-9-]+", identity)
        if not sid:
            raise ReleaseError("windows_identity_unavailable")
        result = subprocess.run(
            ["icacls", str(path), "/inheritance:r", "/grant:r", f"*{sid.group()}:F", "*S-1-5-18:F"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode:
            raise ReleaseError("private_file_acl_failed")


def _write(path: Path, content: str, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(content)
    if private:
        _private(path)


def _save(manifest: dict) -> None:
    path = Path(manifest["data_root"]) / "owner.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def _ports() -> dict[str, int]:
    result, held = {}, []
    try:
        for name, preferred in PORT_DEFAULTS.items():
            sock = socket.socket()
            try:
                sock.bind(("127.0.0.1", preferred))
            except OSError:
                sock.close()
                sock = socket.socket()
                sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            if port in FORBIDDEN_PORTS or port in result.values():
                sock.close()
                raise ReleaseError("release_port_conflict")
            held.append(sock)
            result[name] = port
    finally:
        for sock in held:
            sock.close()
    return result


def realm_spec(origin: str, subject: str, password: str) -> dict:
    """One explicitly owned fictional lab account, S256 browser public client."""
    return {
        "realm": "docmind",
        "enabled": True,
        "registrationAllowed": False,
        "resetPasswordAllowed": False,
        "verifyEmail": False,
        "sslRequired": "external",
        "clients": [
            {
                "clientId": "docmind-browser",
                "enabled": True,
                "publicClient": True,
                "standardFlowEnabled": True,
                "directAccessGrantsEnabled": False,
                "serviceAccountsEnabled": False,
                "redirectUris": [origin + "/auth/callback"],
                "webOrigins": [origin],
                "attributes": {
                    "pkce.code.challenge.method": "S256",
                    "post.logout.redirect.uris": origin + "/",
                },
                "protocol": "openid-connect",
                "protocolMappers": [
                    {
                        "name": "docmind-api-audience",
                        "protocol": "openid-connect",
                        "protocolMapper": "oidc-audience-mapper",
                        "config": {
                            "included.custom.audience": "docmind-api",
                            "access.token.claim": "true",
                            "id.token.claim": "false",
                        },
                    }
                ],
            }
        ],
        "users": [
            {
                "id": subject,
                "username": "release-admin",
                "enabled": True,
                "firstName": "Release",
                "lastName": "Lab",
                "email": "release-admin@example.invalid",
                "emailVerified": True,
                "credentials": [{"type": "password", "value": password, "temporary": False}],
            }
        ],
    }


def normalize_browser_audience_mapper(mapper: dict) -> dict:
    """Change only the reviewed browser mapper's resource audience expression."""
    result = json.loads(json.dumps(mapper))
    config = result.get("config", {})
    if (
        result.get("name") != "docmind-api-audience"
        or result.get("protocol") != "openid-connect"
        or result.get("protocolMapper") != "oidc-audience-mapper"
        or config.get("access.token.claim") != "true"
        or config.get("included.client.audience") not in {None, "docmind-api"}
        or config.get("included.custom.audience") not in {None, "docmind-api"}
    ):
        raise ReleaseError("unexpected_browser_audience_mapper")
    config.pop("included.client.audience", None)
    config["included.custom.audience"] = "docmind-api"
    result["config"] = config
    return result


def _lab_tls(directory: Path) -> None:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DocMind release lab only")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=7))
        .add_extension(
            x509.SubjectAlternativeName(
                [
                    x509.DNSName("keycloak"),
                    x509.DNSName("localhost"),
                    x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                ]
            ),
            False,
        )
        .sign(key, hashes.SHA256())
    )
    _write(directory / "fullchain.pem", cert.public_bytes(serialization.Encoding.PEM).decode())
    _write(
        directory / "privkey.pem",
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        ).decode(),
        private=True,
    )


def prepare(
    run_id: str,
    *,
    data_root: Path | None = None,
    mode: str = "lab",
    production_config: Path | None = None,
    lab_port: int | None = None,
    images_from_owner: Path | None = None,
    reuse_images: tuple[str, ...] = ("api", "frontend"),
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id) or mode not in {"lab", "production"}:
        raise ReleaseError("invalid_release_run_or_mode")
    parent = (data_root or ROOT / "data/lesson28").resolve()
    if os.name == "nt" and parent.drive.upper() != "D:":
        raise ReleaseError("local_release_data_must_be_on_d_drive")
    if os.name == "nt" and not parent.is_relative_to((ROOT / "data/lesson28").resolve()):
        raise ReleaseError("local_release_data_must_be_in_lesson28")
    directory = parent / run_id
    if directory.exists():
        raise ReleaseError("release_run_already_exists")
    production = (
        dict(dotenv_values(production_config, interpolate=False)) if production_config else {}
    )
    if mode == "production":
        _production_gate(production)
    if lab_port is not None and (
        mode != "lab" or not 1024 <= lab_port <= 65535 or lab_port in FORBIDDEN_PORTS
    ):
        raise ReleaseError("invalid_explicit_lab_port")
    ports = (
        ({"DOCMIND_LAB_PORT": lab_port} if lab_port is not None else _ports())
        if mode == "lab"
        else {}
    )
    directory.mkdir(parents=True)
    for relative in (
        "postgres",
        "keycloak-postgres",
        "objects",
        "qdrant",
        "opensearch/data",
        "redis",
        "resource-control",
        "answer-cache",
        "keycloak/realm",
        "observability/grafana",
        "observability/prometheus",
        "observability/tempo",
        "observability/logs",
        *(
            "runtime/" + s
            for s in ("api", "ingestion-worker", "ingestion-dispatcher", "maintenance-worker")
        ),
    ):
        (directory / relative).mkdir(parents=True)
    project = f"docmind-release-{'lab-' if mode == 'lab' else ''}{run_id}"
    values = {"DOCMIND_" + name: secrets.token_urlsafe(36) for name in SECRET_KEYS}
    values.update({key: str(port) for key, port in ports.items()})
    origin = (
        f"http://127.0.0.1:{ports['DOCMIND_LAB_PORT']}"
        if mode == "lab"
        else production["DOCMIND_PUBLIC_ORIGIN"]
    )
    kc_origin = origin if mode == "lab" else production["DOCMIND_KEYCLOAK_ORIGIN"]
    values.update(
        {
            "DOCMIND_DATA_ROOT": directory.as_posix(),
            "DOCMIND_RELEASE_RUN_ID": run_id,
            "DOCMIND_PUBLIC_ORIGIN": origin,
            "DOCMIND_KEYCLOAK_ORIGIN": kc_origin,
            "DOCMIND_OIDC_ISSUER": kc_origin + "/realms/docmind",
            "DOCMIND_OIDC_CLIENT_ID": "docmind-browser",
            "DOCMIND_OIDC_AUDIENCE": "docmind-api",
            "DOCMIND_OIDC_JWKS_URL": "http://keycloak:8080/realms/docmind/protocol/openid-connect/certs"
            if mode == "lab"
            else "",
            "DOCMIND_OIDC_ALLOW_LOOPBACK_HTTP": str(mode == "lab").lower(),
            "DOCMIND_S3_ROOT_ACCESS_KEY": "root" + secrets.token_hex(10),
            "DOCMIND_S3_ACCESS_KEY": "app" + secrets.token_hex(10),
            "DOCMIND_S3_BUCKET": "docmind-originals",
            "DOCMIND_S3_REGION": "us-east-1",
            "DOCMIND_KEYCLOAK_ADMIN_USERNAME": "release_operator",
            "DOCMIND_GRAFANA_ADMIN_USERNAME": "docmind_admin",
            "DOCMIND_GRAFANA_ORIGIN": "http://127.0.0.1:"
            + str(ports.get("DOCMIND_GRAFANA_LAB_PORT", 23000)),
            "DOCMIND_SOURCE_REVISION": _revision(),
            "DOCMIND_SOURCE_URL": _source_url(),
            "DOCMIND_API_IMAGE": f"docmind-api:release-{run_id}",
            "DOCMIND_FRONTEND_IMAGE": f"docmind-frontend:release-{run_id}",
            "DOCMIND_KEYCLOAK_IMAGE": f"docmind-keycloak:release-{run_id}",
            "DOCMIND_MODEL_API_KEY": MODEL_SENTINEL,
            "DOCMIND_MODEL_API_HOST": MODEL_FIXTURE_HOST,
            "DOCMIND_GENERATION_ENABLED": "false",
            "DOCMIND_INGESTION_ENABLED": "false",
            "DOCMIND_RETRIEVAL_ENABLED": "false",
            "DOCMIND_QUERY_REWRITE_ENABLED": "false",
            "DOCMIND_RERANK_ENABLED": "false",
            "DOCMIND_STREAM_DRAFT_ENABLED": "false",
            "DOCMIND_OBSERVABILITY_ENABLED": "true",
        }
    )
    if mode == "production":
        values.update(production)
        # Operator configuration must never redirect owned state to another directory.
        values["DOCMIND_DATA_ROOT"] = directory.as_posix()
    reused_images = (
        _reuse_owned_images(images_from_owner, directory, values, reuse_images)
        if images_from_owner
        else {}
    )
    values["DOCMIND_MIGRATION_DATABASE_URL"] = (
        f"postgresql+psycopg://docmind:{values['DOCMIND_POSTGRES_PASSWORD']}@postgres:5432/docmind"
    )
    _search_files(directory / "opensearch", values["DOCMIND_OPENSEARCH_PASSWORD"], ROOT)
    if mode == "production":
        for key, filename in (
            ("CA", "ca.pem"),
            ("NODE_CERT", "node.pem"),
            ("NODE_KEY", "node-key.pem"),
            ("ADMIN_CERT", "admin.pem"),
            ("ADMIN_KEY", "admin-key.pem"),
        ):
            destination = directory / "opensearch/certs" / filename
            destination.write_bytes(Path(production[f"DOCMIND_OPENSEARCH_{key}_FILE"]).read_bytes())
            if "KEY" in key:
                _private(destination)
    for leaf in ("frontend", "keycloak"):
        if mode == "lab":
            _lab_tls(directory / "tls" / leaf)
        else:
            for name in ("fullchain.pem", "privkey.pem"):
                kind = "CERT" if name == "fullchain.pem" else "KEY"
                source = Path(production[f"DOCMIND_{leaf.upper()}_TLS_{kind}_FILE"])
                _write(
                    directory / "tls" / leaf / name,
                    source.read_text(encoding="utf-8"),
                    private=name == "privkey.pem",
                )
    for env_key, filename in (
        ("OBSERVABILITY_INGEST_TOKEN", "otel-ingest-token"),
        ("OBSERVABILITY_SCRAPE_TOKEN", "otel-scrape-token"),
        ("GRAFANA_ADMIN_PASSWORD", "grafana-admin-password"),
    ):
        _write(
            directory / "observability/secrets" / filename,
            values["DOCMIND_" + env_key],
            private=True,
        )
    _write(
        directory / "observability/secrets/otel-collector-token",
        secrets.token_urlsafe(48),
        private=True,
    )
    subject, principal, organization, kb = (str(uuid4()) for _ in range(4))
    if mode == "lab":
        _write(
            directory / "keycloak/realm/docmind-realm.json",
            json.dumps(realm_spec(origin, subject, secrets.token_urlsafe(24))),
            private=True,
        )
    else:
        # Production user enrollment is an explicit operator action, never a lab fixture.
        spec = realm_spec(origin, subject, "unused")
        spec["users"] = []
        spec["sslRequired"] = "all"
        _write(directory / "keycloak/realm/docmind-realm.json", json.dumps(spec), private=True)
    labels = {"docmind.release.owner": OWNER, "docmind.release.run": run_id}
    override = {
        "services": {s: {"labels": labels} for s in SERVICES},
        "networks": {"default": {"labels": labels}, "edge": {"labels": labels}},
    }
    # During an empty-cluster init the temporary PG server accepts Unix sockets
    # before all role/schema initialization finishes, then shuts down. Require
    # the final TCP server so dependents cannot race that transient readiness.
    for service, user, database in (
        ("postgres", "docmind_admin", "docmind"),
        ("keycloak-postgres", "keycloak_admin", "keycloak"),
    ):
        override["services"][service]["healthcheck"] = {
            "test": ["CMD", "pg_isready", "-h", "127.0.0.1", "-U", user, "-d", database],
            "start_period": "60s",
            "interval": "5s",
            "timeout": "3s",
            "retries": 20,
        }
    if mode == "lab":
        # A disabled feature flag is not an egress boundary: deny accidental
        # provider requests at the runtime network as well.
        override["networks"]["default"]["internal"] = True
        override["networks"]["edge"] = {"labels": labels, "internal": False}
        override["services"]["frontend"]["networks"] = {"default": {}, "edge": {}}
    # Linux writes remain owned by service identities, rather than world-writable data.
    if os.name != "nt":
        for relative, uid in (
            ("runtime", 10001),
            ("observability/logs", 10001),
            ("observability/grafana", 472),
            ("observability/prometheus", 65534),
            ("observability/tempo", 10001),
            ("opensearch/data", 1000),
            ("objects", 10001),
        ):
            for path in [directory / relative, *(directory / relative).rglob("*")]:
                os.chown(path, uid, uid)
        for leaf, uid in (("frontend", 10001), ("keycloak", 1000)):
            os.chown(directory / "tls" / leaf / "privkey.pem", uid, uid)
        os.chown(directory / "keycloak/realm/docmind-realm.json", 1000, 1000)
        for path in (directory / "observability/secrets").iterdir():
            os.chown(path, 0, 10001)
            path.chmod(0o640)
        for service in ("grafana", "prometheus", "otel-collector", "otel-privacy-gateway"):
            override["services"][service]["group_add"] = ["10001"]
        node_key = directory / "opensearch/certs/node-key.pem"
        if node_key.exists():
            os.chown(node_key, 1000, 1000)
            node_key.chmod(0o600)
    _write(directory / "compose.owner.json", json.dumps(override, indent=2))
    env_file = directory / "environment.env"
    _write(
        env_file, "".join(f"{key}={value}\n" for key, value in sorted(values.items())), private=True
    )
    files = [ROOT / "deploy/release/compose.yaml"]
    if mode == "lab":
        files.append(ROOT / "deploy/release/compose.lab.yaml")
    files.append(directory / "compose.owner.json")
    manifest = {
        "schema_version": 1,
        "owner": OWNER,
        "run_id": run_id,
        "mode": mode,
        "topology": LAB_TOPOLOGY if mode == "lab" else "production",
        "project": project,
        "project_name": project,
        "data_root": str(directory),
        "data_dir": str(directory),
        "env_file": str(env_file),
        "compose_files": [str(path) for path in files],
        "state": "prepared",
        "ports": ports,
        "created_at": datetime.now(UTC).isoformat(),
        "model_verification": "not_run_lab_disabled" if mode == "lab" else "not_run",
        "env_sha256": _sha(env_file),
        "files_sha256": {
            str(p.relative_to(directory)): _sha(p) for p in directory.rglob("*") if p.is_file()
        },
        "lab_identity": {
            "subject": subject,
            "principal": principal,
            "organization": organization,
            "knowledge_base": kb,
        }
        if mode == "lab"
        else None,
        "storage": "absolute host bind mounts; no Docker global storage migration",
        "restore_pending": False,
        "reused_images": reused_images,
    }
    _save(manifest)
    return manifest


def _revision() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else "uncommitted-local"


def _source_url() -> str:
    result = subprocess.run(
        ["git", "remote", "get-url", "origin"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    remote = result.stdout.strip() if result.returncode == 0 else ""
    match = re.fullmatch(r"git@([A-Za-z0-9.-]+):([A-Za-z0-9_./-]+)", remote)
    if match:
        return "https://" + match[1] + "/" + match[2]
    parsed = urlsplit(remote)
    if parsed.scheme == "https" and parsed.hostname and not parsed.query and not parsed.fragment:
        return (
            "https://"
            + parsed.hostname
            + (":" + str(parsed.port) if parsed.port else "")
            + parsed.path
        )
    return "urn:docmind:local-worktree"


def _reuse_owned_images(
    source_owner: Path, directory: Path, values: dict, names: tuple[str, ...]
) -> dict:
    source, source_values = _image_provenance_owner(source_owner)
    if not names or len(set(names)) != len(names) or not set(names) <= set(IMAGE_KEYS):
        raise ReleaseError("invalid_image_reuse_selection")
    proof = {}
    for name in names:
        key = IMAGE_KEYS[name]
        previous = source.get("reused_images", {}).get(name)
        if previous and source_values[key] != previous.get("image_id"):
            raise ReleaseError("image_reuse_provenance_reference_mismatch")
        expected_revision = (
            previous["source_revision"]
            if previous
            else source_values.get("DOCMIND_SOURCE_REVISION", "")
        )
        expected_url = (
            previous["source_url"] if previous else source_values.get("DOCMIND_SOURCE_URL")
        )
        if not re.fullmatch(r"[0-9a-f]{40}", expected_revision):
            raise ReleaseError("image_reuse_source_revision_unproven")
        inspected = json.loads(
            _run(
                ["docker", "image", "inspect", source_values[key]],
                {"data_root": str(directory)},
                values,
                timeout=30,
            )
        )
        if len(inspected) != 1:
            raise ReleaseError("image_reuse_inspection_mismatch")
        item = inspected[0]
        identifier = item.get("Id", "")
        labels = item.get("Config", {}).get("Labels") or {}
        if (
            not re.fullmatch(r"sha256:[0-9a-f]{64}", identifier)
            or labels.get("org.opencontainers.image.revision") != expected_revision
            or labels.get("org.opencontainers.image.source") != expected_url
        ):
            raise ReleaseError("image_reuse_digest_or_source_label_mismatch")
        values[key] = identifier
        proof[name] = {
            "source_owner": str(source_owner.resolve()),
            "source_owner_sha256": _sha(source_owner),
            "image_id": identifier,
            "source_revision": expected_revision,
            "source_url": labels["org.opencontainers.image.source"],
        }
    return proof


def _image_provenance_owner(path: Path) -> tuple[dict, dict]:
    """Read image provenance only; never operate the historical Compose project.

    Historical controller/certificate files can legitimately differ after a new
    release. Only their owned manifest and immutable environment identify images.
    New target load_owned checks remain unchanged and validate all target files.
    """
    path = path.resolve(strict=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    run, mode = manifest.get("run_id", ""), manifest.get("mode")
    directory = Path(manifest.get("data_root", "__missing__"))
    project = f"docmind-release-{'lab-' if mode == 'lab' else ''}{run}"
    if (
        manifest.get("owner") != OWNER
        or manifest.get("schema_version") != 1
        or mode not in {"lab", "production"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run)
        or not directory.is_absolute()
        or directory.resolve() != directory
        or directory.name != run
        or path != directory / "owner.json"
        or manifest.get("data_dir") != str(directory)
        or manifest.get("project") != project
        or manifest.get("project_name") != project
        or manifest.get("env_file") != str(directory / "environment.env")
    ):
        raise ReleaseError("image_provenance_owner_mismatch")
    if os.name == "nt" and (
        directory.drive.upper() != "D:"
        or not directory.is_relative_to((ROOT / "data/lesson28").resolve())
    ):
        raise ReleaseError("image_provenance_storage_mismatch")
    env_file = directory / "environment.env"
    if _sha(env_file) != manifest.get("env_sha256"):
        raise ReleaseError("image_provenance_environment_integrity_mismatch")
    values = dict(dotenv_values(env_file, interpolate=False))
    if (
        values.get("DOCMIND_DATA_ROOT") != directory.as_posix()
        or values.get("DOCMIND_RELEASE_RUN_ID") != run
    ):
        raise ReleaseError("image_provenance_environment_owner_mismatch")
    return manifest, values


def _production_gate(values: dict) -> None:
    for key in ("DOCMIND_PUBLIC_ORIGIN", "DOCMIND_KEYCLOAK_ORIGIN"):
        parsed = urlsplit(values.get(key) or "")
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.hostname in {"localhost", "127.0.0.1", "::1"}
            or parsed.path not in {"", "/"}
            or parsed.username
            or parsed.query
            or parsed.fragment
        ):
            raise ReleaseError("production_requires_explicit_https_origins")
    key = values.get("DOCMIND_MODEL_API_KEY", "")
    if (
        not key
        or key == MODEL_SENTINEL
        or any(word in key.lower() for word in ("placeholder", "replace-me", "sentinel"))
    ):
        raise ReleaseError("production_requires_real_model_credentials")
    if values.get("DOCMIND_PRODUCTION_TLS_TRUST_CONFIRMED") != "true":
        raise ReleaseError("production_requires_operator_confirmed_trusted_tls")
    for leaf in ("FRONTEND", "KEYCLOAK"):
        for kind in ("CERT", "KEY"):
            if not Path(values.get(f"DOCMIND_{leaf}_TLS_{kind}_FILE") or "__missing__").is_file():
                raise ReleaseError("production_requires_formal_tls_files")
    issuer = values.get("DOCMIND_OIDC_ISSUER")
    if issuer != values["DOCMIND_KEYCLOAK_ORIGIN"].rstrip("/") + "/realms/docmind":
        raise ReleaseError("production_issuer_origin_mismatch")
    if values.get("DOCMIND_OIDC_ALLOW_LOOPBACK_HTTP", "false") != "false":
        raise ReleaseError("production_rejects_loopback_http")
    for key in ("CA", "NODE_CERT", "NODE_KEY", "ADMIN_CERT", "ADMIN_KEY"):
        if not Path(values.get(f"DOCMIND_OPENSEARCH_{key}_FILE") or "__missing__").is_file():
            raise ReleaseError("production_requires_formal_search_pki")
    for leaf, origin_key in (
        ("FRONTEND", "DOCMIND_PUBLIC_ORIGIN"),
        ("KEYCLOAK", "DOCMIND_KEYCLOAK_ORIGIN"),
    ):
        _validate_formal_tls(
            Path(values[f"DOCMIND_{leaf}_TLS_CERT_FILE"]),
            Path(values[f"DOCMIND_{leaf}_TLS_KEY_FILE"]),
            urlsplit(values[origin_key]).hostname,
        )


def _validate_formal_tls(cert_file: Path, key_file: Path, hostname: str) -> None:
    """Validate leaf material; public trust remains an explicit operator assertion.

    Offline preflight cannot prove a remote site's installed chain or revocation.
    The deployment's HTTPS probes must still verify the chain at runtime.
    """
    import ssl

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    try:
        certificate = x509.load_pem_x509_certificate(cert_file.read_bytes())
        key = serialization.load_pem_private_key(key_file.read_bytes(), password=None)
        now = datetime.now(UTC)
        if (
            certificate.issuer == certificate.subject
            or not certificate.not_valid_before_utc <= now < certificate.not_valid_after_utc
        ):
            raise ValueError("self_signed_or_expired")

        def public(item):
            return item.public_bytes(
                serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo
            )

        if public(key.public_key()) != public(certificate.public_key()):
            raise ValueError("certificate_key_mismatch")
        sans = certificate.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        encoded = {
            "subjectAltName": [("DNS", value) for value in sans.get_values_for_type(x509.DNSName)]
            + [("IP Address", str(value)) for value in sans.get_values_for_type(x509.IPAddress)]
        }
        ssl.match_hostname(encoded, hostname)
    except Exception:
        raise ReleaseError(
            "production_tls_certificate_invalid_expired_or_hostname_key_mismatch"
        ) from None


def load_owned(path: Path) -> tuple[dict, dict]:
    path = path.resolve(strict=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    run, mode = manifest.get("run_id", ""), manifest.get("mode")
    directory = Path(manifest.get("data_root", "__missing__"))
    project = f"docmind-release-{'lab-' if mode == 'lab' else ''}{run}"
    expected_files = [ROOT / "deploy/release/compose.yaml"]
    if mode == "lab":
        expected_files.append(ROOT / "deploy/release/compose.lab.yaml")
    expected_files.append(directory / "compose.owner.json")
    if (
        manifest.get("owner") != OWNER
        or manifest.get("schema_version") != 1
        or mode not in {"lab", "production"}
        or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run)
        or directory.resolve() != directory
        or path != directory / "owner.json"
        or directory.name != run
        or manifest.get("data_dir") != str(directory)
        or manifest.get("project") != project
        or manifest.get("project_name") != project
        or manifest.get("compose_files") != [str(p) for p in expected_files]
        or manifest.get("env_file") != str(directory / "environment.env")
    ):
        raise ReleaseError("release_ownership_mismatch")
    if os.name == "nt" and (
        directory.drive.upper() != "D:"
        or not directory.is_relative_to((ROOT / "data/lesson28").resolve())
    ):
        raise ReleaseError("release_storage_ownership_mismatch")
    for relative, digest in manifest.get("files_sha256", {}).items():
        owned_file = directory / relative
        if (
            not owned_file.resolve().is_relative_to(directory)
            or not owned_file.is_file()
            or _sha(owned_file) != digest
        ):
            raise ReleaseError("release_file_integrity_mismatch")
    if _sha(directory / "environment.env") != manifest.get("env_sha256"):
        raise ReleaseError("release_env_integrity_mismatch")
    values = dict(dotenv_values(directory / "environment.env", interpolate=False))
    if (
        values.get("DOCMIND_DATA_ROOT") != directory.as_posix()
        or values.get("DOCMIND_RELEASE_RUN_ID") != run
    ):
        raise ReleaseError("release_env_ownership_mismatch")
    if mode == "lab":
        ports = manifest.get("ports", {})
        port_contract = (
            PORT_DEFAULTS if manifest.get("topology") == LAB_TOPOLOGY else LEGACY_PORT_DEFAULTS
        )
        if set(ports) != set(port_contract) or len(set(ports.values())) != len(ports):
            raise ReleaseError("release_ports_mismatch")
        for key, port in ports.items():
            if (
                not isinstance(port, int)
                or not 1024 <= port <= 65535
                or port in FORBIDDEN_PORTS
                or values.get(key) != str(port)
            ):
                raise ReleaseError("release_ports_mismatch")
        if manifest.get("topology") == LAB_TOPOLOGY:
            canonical = f"http://127.0.0.1:{ports['DOCMIND_LAB_PORT']}"
            if (
                values.get("DOCMIND_PUBLIC_ORIGIN") != canonical
                or values.get("DOCMIND_KEYCLOAK_ORIGIN") != canonical
                or values.get("DOCMIND_OIDC_ISSUER") != canonical + "/realms/docmind"
                or values.get("DOCMIND_OIDC_JWKS_URL")
                != "http://keycloak:8080/realms/docmind/protocol/openid-connect/certs"
            ):
                raise ReleaseError("release_canonical_origin_mismatch")
        if values.get("DOCMIND_MODEL_API_KEY") != MODEL_SENTINEL or any(
            values.get("DOCMIND_" + feature + "_ENABLED") != "false"
            for feature in (
                "GENERATION",
                "INGESTION",
                "RETRIEVAL",
                "QUERY_REWRITE",
                "RERANK",
                "STREAM_DRAFT",
            )
        ):
            raise ReleaseError("lab_model_network_must_remain_disabled")
    else:
        _production_gate(values)
    return manifest, values


def compose_command(manifest: dict, *args: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--env-file",
        manifest["env_file"],
        "--project-name",
        manifest["project"],
        *(arg for file in manifest["compose_files"] for arg in ("--file", file)),
        *args,
    ]


def _run(
    command: list[str],
    manifest: dict,
    values: dict,
    *,
    input_text: str | None = None,
    timeout: int = 180,
) -> str:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("DOCMIND_", "COMPOSE_", "CI_"))}
    try:
        result = subprocess.run(
            command,
            cwd=manifest["data_root"],
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            input=input_text,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        raise ReleaseError("release_command_unavailable_or_timeout") from None
    if result.returncode:
        # Keep private diagnostics, scrub every credential (including bearer tokens).
        message = result.stdout + result.stderr
        private_values = [
            str(value)
            for key, value in values.items()
            if value and any(word in key for word in ("PASSWORD", "SECRET", "TOKEN", "KEY"))
        ]
        collector = Path(manifest["data_root"]) / "observability/secrets/otel-collector-token"
        if collector.is_file():
            private_values.append(collector.read_text(encoding="utf-8"))
        for value in sorted(private_values, key=len, reverse=True):
            message = message.replace(value, "[REDACTED]")
        message = re.sub(r"(://[^\s:/]+:)[^@\s]+(@)", r"\1[REDACTED]\2", message)
        message = re.sub(
            r"(?i)(authorization\s*[:=]\s*|signature=)[^\r\n]+", r"\1[REDACTED]", message
        )
        destination = Path(manifest["data_root"]) / "command-error.log"
        destination.write_text(message[:100_000], encoding="utf-8")
        _private(destination)
        raise ReleaseError("release_command_failed_resources_retained")
    return result.stdout


def _assert_owned(manifest: dict, values: dict) -> None:
    for kind, args in (("container", ["ps", "-aq"]), ("network", ["network", "ls", "-q"])):
        ids = _run(
            [
                "docker",
                *args,
                "--filter",
                f"label=com.docker.compose.project={manifest['project']}",
            ],
            manifest,
            values,
        ).split()
        for resource in ids:
            item = json.loads(_run(["docker", kind, "inspect", resource], manifest, values))[0]
            labels = item["Config"]["Labels"] if kind == "container" else item["Labels"]
            if (
                labels.get("docmind.release.owner") != OWNER
                or labels.get("docmind.release.run") != manifest["run_id"]
                or labels.get("com.docker.compose.project") != manifest["project"]
            ):
                raise ReleaseError("refusing_unowned_release_resource")


def check(path: Path, *, docker: bool = True) -> dict:
    manifest, values = load_owned(path)
    if shutil.disk_usage(manifest["data_root"]).free < 5 * 1024**3:
        raise ReleaseError("release_disk_requires_5gib_free")
    if docker:
        config = json.loads(
            _run(compose_command(manifest, "config", "--format", "json"), manifest, values)
        )
        base = Path(manifest["data_root"])
        if set(config["services"]) != set(SERVICES):
            raise ReleaseError("release_service_inventory_mismatch")
        if manifest.get("topology") == LAB_TOPOLOGY:
            networks = config.get("networks", {})
            if (
                set(networks) != {"default", "edge"}
                or networks["default"].get("internal") is not True
                or networks["edge"].get("internal", False) is not False
            ):
                raise ReleaseError("release_lab_network_boundary_mismatch")
            for name, network in networks.items():
                labels = network.get("labels", {})
                if (
                    labels.get("docmind.release.owner") != OWNER
                    or labels.get("docmind.release.run") != manifest["run_id"]
                ):
                    raise ReleaseError("release_lab_network_ownership_mismatch")
        for name, service in config["services"].items():
            if manifest.get("topology") == LAB_TOPOLOGY:
                expected = {"default", "edge"} if name == "frontend" else {"default"}
                if set(service.get("networks", {})) != expected or service.get("network_mode"):
                    raise ReleaseError("release_lab_service_network_escape")
                if name != "frontend" and service.get("ports"):
                    raise ReleaseError("release_lab_backend_port_exposed")
                if name == "frontend":
                    published = service.get("ports", [])
                    if (
                        len(published) != 1
                        or published[0].get("host_ip") != "127.0.0.1"
                        or str(published[0].get("published"))
                        != str(manifest["ports"]["DOCMIND_LAB_PORT"])
                        or int(published[0].get("target", 0)) != 8443
                    ):
                        raise ReleaseError("release_lab_frontend_port_origin_mismatch")
            for volume in service.get("volumes", []):
                if volume.get("type") != "bind":
                    raise ReleaseError("release_requires_host_bind_mounts")
                source = Path(volume["source"]).resolve()
                if not volume.get("read_only", False) and not source.is_relative_to(base):
                    raise ReleaseError("release_writable_mount_outside_owned_data")
                if not source.exists():
                    raise ReleaseError("release_bind_source_missing")
            for port in service.get("ports", []):
                if manifest["mode"] == "lab" and (
                    port.get("host_ip") != "127.0.0.1" or int(port["published"]) in FORBIDDEN_PORTS
                ):
                    raise ReleaseError("release_port_not_isolated")
        _assert_owned(manifest, values)
    return {
        "status": "checked",
        "project": manifest["project"],
        "mode": manifest["mode"],
        "model_verification": manifest["model_verification"],
    }


def _container_python(manifest: dict, values: dict, source: str, payload: dict) -> None:
    _run(
        compose_command(manifest, "run", "--rm", "--no-deps", "-T", "api", "python", "-c", source),
        manifest,
        values,
        input_text=json.dumps(payload),
        timeout=180,
    )


S3_BOOTSTRAP = r"""
import hashlib,json,sys,time,urllib.error,urllib.request,uuid
import boto3
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
from botocore.credentials import Credentials
from botocore.config import Config
from botocore.exceptions import ClientError,EndpointConnectionError,ConnectionClosedError
v=json.load(sys.stdin)
endpoint='http://objects:9000'
root=boto3.client('s3',endpoint_url=endpoint,aws_access_key_id=v['DOCMIND_S3_ROOT_ACCESS_KEY'],aws_secret_access_key=v['DOCMIND_S3_ROOT_SECRET_KEY'],region_name='us-east-1',config=Config(retries={'max_attempts':0},connect_timeout=5,read_timeout=10))
bucket=v['DOCMIND_S3_BUCKET']
deadline=time.monotonic()+90
while True:
    try:
        try: root.head_bucket(Bucket=bucket)
        except ClientError as e:
            if e.response['ResponseMetadata']['HTTPStatusCode']!=404: raise
            root.create_bucket(Bucket=bucket)
        break
    except (EndpointConnectionError,ConnectionClosedError):
        if time.monotonic()>=deadline: raise
        time.sleep(2)
def admin(path,body):
    data=json.dumps(body).encode()
    req=AWSRequest(method='PUT',url=endpoint+'/rustfs/admin/v3/'+path,data=data,headers={'Content-Type':'application/json','X-Amz-Content-SHA256':hashlib.sha256(data).hexdigest()})
    SigV4Auth(Credentials(v['DOCMIND_S3_ROOT_ACCESS_KEY'],v['DOCMIND_S3_ROOT_SECRET_KEY']),'s3','us-east-1').add_auth(req)
    opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(urllib.request.Request(req.url,data=data,headers=dict(req.headers),method='PUT'),timeout=10) as result: result.read()
policy={'Version':'2012-10-17','Statement':[{'Effect':'Allow','Action':['s3:ListBucket','s3:GetBucketLocation'],'Resource':['arn:aws:s3:::'+bucket]},{'Effect':'Allow','Action':['s3:GetObject','s3:PutObject','s3:DeleteObject'],'Resource':['arn:aws:s3:::'+bucket+'/*']}]}
admin('add-canned-policy?name=docmind-originals-app',policy)
admin('add-user?accessKey='+v['DOCMIND_S3_ACCESS_KEY'],{'secretKey':v['DOCMIND_S3_SECRET_KEY'],'status':'enabled'})
admin('set-user-or-group-policy?policyName=docmind-originals-app&userOrGroup='+v['DOCMIND_S3_ACCESS_KEY']+'&isGroup=false',{})
app=boto3.client('s3',endpoint_url=endpoint,aws_access_key_id=v['DOCMIND_S3_ACCESS_KEY'],aws_secret_access_key=v['DOCMIND_S3_SECRET_KEY'],region_name='us-east-1')
def expect_denied(operation,reason,expected_code='AccessDenied'):
    try: operation()
    except ClientError as error:
        if error.response['ResponseMetadata']['HTTPStatusCode']!=403 or error.response['Error']['Code']!=expected_code: raise
    else: raise RuntimeError(reason)
denied_bucket='docmind-iam-denied-'+uuid.uuid4().hex
marker='ownership-probe-v1'
probe_key='release-iam-probe/'+uuid.uuid4().hex
denied_created=False
try:
    root.create_bucket(Bucket=denied_bucket)
    denied_created=True
    root.put_object(Bucket=denied_bucket,Key=marker,Body=b'docmind-owned-synthetic-iam-probe')
    # RustFS permits ListBuckets to return only policy-visible buckets without
    # granting ListAllMyBuckets. Verify its filtered scope rather than its status.
    try:
        visible={item['Name'] for item in app.list_buckets().get('Buckets',[])}
        if visible!={bucket}: raise RuntimeError('s3_app_bucket_listing_scope_invalid')
    except ClientError as error:
        if error.response['ResponseMetadata']['HTTPStatusCode']!=403: raise
    app.put_object(Bucket=bucket,Key=probe_key,Body=b'synthetic-iam-probe')
    response=app.get_object(Bucket=bucket,Key=probe_key)
    if response['Body'].read()!=b'synthetic-iam-probe': raise RuntimeError('s3_app_crud_content_mismatch')
    listed=app.list_objects_v2(Bucket=bucket,Prefix=probe_key,MaxKeys=1)
    if probe_key not in {item['Key'] for item in listed.get('Contents',[])}: raise RuntimeError('s3_app_crud_listing_mismatch')
    app.delete_object(Bucket=bucket,Key=probe_key)
    expect_denied(lambda:app.list_objects_v2(Bucket=denied_bucket,MaxKeys=1),'s3_app_cross_bucket_list_permitted')
    expect_denied(lambda:app.put_object(Bucket=denied_bucket,Key='unauthorized-write-probe',Body=b'synthetic-denied-probe'),'s3_app_cross_bucket_write_permitted')
    expect_denied(lambda:app.get_object(Bucket=denied_bucket,Key=marker),'s3_app_cross_bucket_read_permitted')
    expect_denied(lambda:app.delete_object(Bucket=denied_bucket,Key=marker),'s3_app_cross_bucket_delete_permitted')
    request=AWSRequest(method='GET',url=endpoint+'/rustfs/admin/v3/list-users',headers={'X-Amz-Content-SHA256':hashlib.sha256(b'').hexdigest()})
    SigV4Auth(Credentials(v['DOCMIND_S3_ACCESS_KEY'],v['DOCMIND_S3_SECRET_KEY']),'s3','us-east-1').add_auth(request)
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(urllib.request.Request(request.url,headers=dict(request.headers)),timeout=10) as response:
            response.read()
    except urllib.error.HTTPError as error:
        if error.code!=403: raise
    else: raise RuntimeError('s3_app_admin_api_permitted')
    invalid=boto3.client('s3',endpoint_url=endpoint,aws_access_key_id=v['DOCMIND_S3_ACCESS_KEY'],aws_secret_access_key='intentionally-wrong-signing-secret-'+uuid.uuid4().hex,region_name='us-east-1')
    expect_denied(lambda:invalid.list_objects_v2(Bucket=bucket,MaxKeys=1),'s3_wrong_signature_accepted','SignatureDoesNotMatch')
finally:
    # Only the fixed probes in a freshly-created random bucket are removed.
    root.delete_object(Bucket=bucket,Key=probe_key)
    if denied_created:
        root.delete_object(Bucket=denied_bucket,Key=marker)
        root.delete_object(Bucket=denied_bucket,Key='unauthorized-write-probe')
        root.delete_bucket(Bucket=denied_bucket)
"""  # noqa: E501 - standalone container payload, checked by compilation contracts.

DATABASE_BOOTSTRAP = r"""
import json,sys
import psycopg
v=json.load(sys.stdin)
with psycopg.connect(host='postgres',dbname='docmind',user='docmind_admin',password=v['DOCMIND_POSTGRES_ADMIN_PASSWORD']) as c:
    provision(c,v['DOCMIND_OBSERVABILITY_LEDGER_PASSWORD'])
    fixture=v.get('_identity')
    if fixture:
        org,kb,principal,subject=(fixture[k] for k in ('organization','knowledge_base','principal','subject'))
        c.execute("INSERT INTO organizations(id,name,active) VALUES(%s,'虚构发布验证组织',true) ON CONFLICT DO NOTHING",(org,))
        c.execute("INSERT INTO knowledge_bases(id,organization_id,name,description,active) VALUES(%s,%s,'虚构发布验证库','隔离发布环境，无样本上传',true) ON CONFLICT DO NOTHING",(kb,org))
        existing=c.execute('SELECT external_issuer,external_subject FROM principals WHERE id=%s',(principal,)).fetchone()
        if existing and existing!=(v['DOCMIND_OIDC_ISSUER'],subject): raise RuntimeError('identity_binding_conflict')
        c.execute("INSERT INTO principals(id,display_name,active,external_issuer,external_subject) VALUES(%s,'虚构发布管理员',true,%s,%s) ON CONFLICT DO NOTHING",(principal,v['DOCMIND_OIDC_ISSUER'],subject))
        c.execute("INSERT INTO organization_memberships(organization_id,principal_id,role,active) VALUES(%s,%s,'admin',true) ON CONFLICT DO NOTHING",(org,principal))
with psycopg.connect(host='postgres',dbname='docmind',user='docmind_observer',password=v['DOCMIND_OBSERVABILITY_LEDGER_PASSWORD']) as c:
    c.execute('SELECT * FROM observability_model_usage LIMIT 0')
    if c.execute('SHOW default_transaction_read_only').fetchone()!=('on',): raise RuntimeError('ledger_not_readonly')
"""  # noqa: E501 - standalone container payload, checked by compilation contracts.

DEPENDENCY_PROBE = r"""
import json,sys,time,ssl
import httpx2
import psycopg
from redis import Redis
v=json.load(sys.stdin)
deadline=time.monotonic()+120
while True:
    try:
        with psycopg.connect(host='postgres',dbname='docmind',user='docmind',password=v['DOCMIND_POSTGRES_PASSWORD'],connect_timeout=3) as c:
            if c.execute("SELECT rolsuper,rolcreatedb,rolcreaterole,rolbypassrls FROM pg_roles WHERE rolname=current_user").fetchone()!=(False,False,False,False): raise RuntimeError('app_role_overprivileged')
            c.execute('SELECT version_num FROM alembic_version').fetchone()
        for host,user,key in [('redis','docmind_broker','DOCMIND_REDIS_PASSWORD'),('resource-control','docmind_control','DOCMIND_CONTROL_REDIS_PASSWORD'),('answer-cache','docmind_cache','DOCMIND_ANSWER_CACHE_REDIS_PASSWORD')]:
            with Redis(host=host,port=6379,username=user,password=v[key],socket_timeout=3,socket_connect_timeout=3) as redis:
                if redis.ping() is not True: raise RuntimeError('redis_not_ready')
        with httpx2.Client(timeout=3,trust_env=False) as client:
            client.get('http://qdrant:6333/collections',headers={'api-key':v['DOCMIND_QDRANT_API_KEY']}).raise_for_status()
            if v['DOCMIND_OIDC_ALLOW_LOOPBACK_HTTP']=='true':
                discovery=client.get('http://keycloak:8080/realms/docmind/.well-known/openid-configuration')
                discovery.raise_for_status()
                if discovery.json()['issuer']!=v['DOCMIND_OIDC_ISSUER']: raise RuntimeError('issuer_mismatch')
        with httpx2.Client(timeout=3,trust_env=False,verify=ssl.create_default_context(cafile='/run/docmind/opensearch-ca.pem')) as client:
            client.get('https://opensearch:9200/_cluster/health',auth=('docmind_service',v['DOCMIND_OPENSEARCH_PASSWORD'])).raise_for_status()
        break
    except Exception:
        if time.monotonic()>=deadline: raise
        time.sleep(2)
"""  # noqa: E501 - standalone container payload, checked by compilation contracts.


def up(path: Path, *, build: bool = False) -> dict:
    manifest, values = load_owned(path)
    if manifest.get("restore_pending"):
        raise ReleaseError("release_restore_pending_application_start_refused")
    check(path)
    try:
        if build:
            builds = [
                name
                for name in ("api", "frontend", "keycloak")
                if name not in manifest.get("reused_images", {})
            ]
            if builds:
                _run(
                    compose_command(manifest, "build", *builds),
                    manifest,
                    values,
                    timeout=1800,
                )
        _run(
            compose_command(
                manifest, "up", "-d", "--no-build", "--wait", "--wait-timeout", "300", *INFRA
            ),
            manifest,
            values,
            timeout=420,
        )
        _run(
            compose_command(manifest, "run", "--rm", "-T", "migrate"), manifest, values, timeout=180
        )
        _container_python(manifest, values, S3_BOOTSTRAP, values)
        import inspect

        from scripts.provision_observability_ledger import OWNERSHIP_MARKER, provision

        # Reuse trusted DDL without copying the host scripts package into the runtime image.
        ddl = (
            "from psycopg import sql\nROLE='docmind_observer'\nOWNERSHIP_MARKER="
            + repr(OWNERSHIP_MARKER)
            + "\n"
            + inspect.getsource(provision)
        )
        _container_python(
            manifest,
            values,
            ddl + "\n" + DATABASE_BOOTSTRAP,
            {**values, "_identity": manifest["lab_identity"]},
        )
        _container_python(manifest, values, DEPENDENCY_PROBE, values)
        applications = tuple(s for s in SERVICES if s not in {*INFRA, "migrate"})
        _run(
            compose_command(
                manifest, "up", "-d", "--no-build", "--wait", "--wait-timeout", "300", *applications
            ),
            manifest,
            values,
            timeout=420,
        )
        manifest["state"] = "running"
        manifest["initialization"] = "pg_migrated_s3_scoped_ledger_readonly_oidc_imported"
    except ReleaseError:
        manifest["state"] = "failed"
        _save(manifest)
        raise
    _save(manifest)
    return {
        "status": manifest["state"],
        "project": manifest["project"],
        "model_verification": manifest["model_verification"],
    }


def down(path: Path) -> dict:
    manifest, values = load_owned(path)
    _assert_owned(manifest, values)
    _run(compose_command(manifest, "down", "--timeout", "30"), manifest, values, timeout=120)
    manifest["state"] = "down"
    manifest["cleanup"] = "exact_owned_project_only_data_retained"
    _save(manifest)
    return {"status": "down", "project": manifest["project"], "data_retained": True}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=("lab", "production"), default="lab")
    p.add_argument("--data-root", type=Path)
    p.add_argument("--production-config", type=Path)
    p.add_argument("--lab-port", type=int)
    p.add_argument("--images-from-owner", type=Path)
    p.add_argument(
        "--reuse-images",
        default="api,frontend",
        help="Comma separated api,frontend,keycloak; every reused image needs proven source labels",
    )
    for action in ("check", "up", "down"):
        p = commands.add_parser(action)
        p.add_argument("--manifest", type=Path, required=True)
        if action == "up":
            p.add_argument("--build", action="store_true")
        if action == "check":
            p.add_argument("--files-only", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            manifest = prepare(
                args.run_id,
                data_root=args.data_root,
                mode=args.mode,
                production_config=args.production_config,
                lab_port=args.lab_port,
                images_from_owner=args.images_from_owner,
                reuse_images=tuple(args.reuse_images.split(",")),
            )
            result = {
                key: manifest[key]
                for key in (
                    "state",
                    "project",
                    "data_root",
                    "env_file",
                    "mode",
                    "model_verification",
                )
            }
            result["manifest"] = str(Path(manifest["data_root"]) / "owner.json")
        elif args.command == "check":
            result = check(args.manifest, docker=not args.files_only)
        elif args.command == "up":
            result = up(args.manifest, build=args.build)
        else:
            result = down(args.manifest)
        print(json.dumps(result, ensure_ascii=True))
        return 0
    except ReleaseError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
    except Exception as exc:
        print(json.dumps({"status": "failed", "reason": type(exc).__name__}))
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
