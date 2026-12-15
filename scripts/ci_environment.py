"""Own one isolated CI dependency stack; never read or mutate the developer .env.

prepare creates credentials/configuration only. up and readiness are explicit actions.
down removes only this run's Docker resources and retains all files for diagnosis.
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
import ssl
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
OWNER = "docmind-ci-environment-v1"
PROFILES = {
    "postgres": ("postgres",),
    "storage": ("postgres", "objects"),
    "retrieval": ("postgres", "objects", "qdrant", "opensearch"),
    "control": ("postgres", "resource-control", "answer-cache"),
    "oidc": ("postgres", "keycloak-postgres", "keycloak"),
}
CAPABILITIES = {
    "postgres": ["postgres"],
    "storage": ["postgres", "s3"],
    "retrieval": ["postgres", "s3", "qdrant", "opensearch"],
    "control": ["postgres", "redis_control", "redis_cache"],
    "oidc": ["postgres", "oidc"],
}
CAPABILITY_SERVICES = {
    "postgres": ("postgres",),
    "s3": ("objects",),
    "qdrant": ("qdrant",),
    "opensearch": ("opensearch",),
    "redis_control": ("resource-control",),
    "redis_cache": ("answer-cache",),
    "oidc": ("keycloak-postgres", "keycloak"),
}
CAPABILITY_PROFILES = {
    "postgres": "postgres",
    "s3": "storage",
    "qdrant": "retrieval",
    "opensearch": "retrieval",
    "redis_control": "control",
    "redis_cache": "control",
    "oidc": "oidc",
}
SERVICE_MEMORY_MIB = {
    "postgres": 512,
    "objects": 1024,
    "qdrant": 512,
    "opensearch": 1536,
    "resource-control": 256,
    "answer-cache": 384,
    "keycloak-postgres": 384,
    "keycloak": 1024,
}
PORT_NAMES = ("postgres", "objects", "qdrant", "opensearch", "control", "cache", "keycloak")
# Keep even prepared CI configurations away from the existing local stack.
FORBIDDEN_PORTS = {8000, 15432, 19000, 19001, 16333, 19200, 16379, 16380, 16381, 18080, 19090}
MODEL_SENTINEL = "docmind-ci-sentinel-never-a-provider-key"
MODEL_FIXTURE_HOST = "https://ci-fixture.cn-beijing.maas.aliyuncs.com"
CI_DISK_WATERMARKS = {"low": "8gb", "high": "6gb", "flood_stage": "5gb"}
MIN_FREE_DISK_BYTES = 5 * 1024**3


def _check_disk_capacity(path: Path) -> None:
    if shutil.disk_usage(path).free < MIN_FREE_DISK_BYTES:
        raise EnvironmentError("ci_disk_requires_at_least_5_gib_free")


def search_disk_settings() -> dict[str, str | bool]:
    return {
        "cluster.routing.allocation.disk.threshold_enabled": True,
        **{
            f"cluster.routing.allocation.disk.watermark.{key}": value
            for key, value in CI_DISK_WATERMARKS.items()
        },
    }


class EnvironmentError(RuntimeError):
    """Stable, credential-free errors suitable for CI output."""


def _root(root: Path) -> Path:
    resolved = root.resolve()
    if os.name == "nt" and resolved.drive.upper() != "D:":
        raise EnvironmentError("local_ci_data_must_be_on_d_drive")
    return resolved


def _write(path: Path, value: str, *, private: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(value)
    if private:
        path.chmod(0o600)


def _save(manifest: dict) -> None:
    path = Path(manifest["data_dir"]) / "owner.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _ports() -> dict[str, int]:
    # Reserve the complete set together so a single prepare never reuses its own port.
    # Docker rechecks availability during up; a competing process causes a safe failure.
    held = []
    result = {}
    try:
        for name in PORT_NAMES:
            while True:
                candidate = socket.socket()
                candidate.bind(("127.0.0.1", 0))
                if candidate.getsockname()[1] in FORBIDDEN_PORTS:
                    candidate.close()
                    continue
                held.append(candidate)
                result[name] = candidate.getsockname()[1]
                break
    finally:
        for candidate in held:
            candidate.close()
    return result


def _search_files(directory: Path, password: str, root: Path) -> None:
    """Issue a new run-specific CA and namespace-scoped search identity."""
    import bcrypt
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    certs = directory / "certs"
    now = datetime.now(UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "DocMind isolated CI CA")])
    ca = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=2))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .sign(ca_key, hashes.SHA256())
    )
    _write(certs / "ca.pem", ca.public_bytes(serialization.Encoding.PEM).decode())
    for kind in ("node", "admin"):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        subject = "docmind-search" if kind == "node" else "docmind-search-admin"
        certificate = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, subject)]))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=2))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(
                x509.ExtendedKeyUsage(
                    [ExtendedKeyUsageOID.CLIENT_AUTH, ExtendedKeyUsageOID.SERVER_AUTH]
                    if kind == "node"
                    else [ExtendedKeyUsageOID.CLIENT_AUTH]
                ),
                critical=False,
            )
        )
        if kind == "node":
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
        _write(
            certs / f"{kind}.pem",
            certificate.sign(ca_key, hashes.SHA256())
            .public_bytes(serialization.Encoding.PEM)
            .decode(),
        )
        _write(
            certs / f"{kind}-key.pem",
            key.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.PKCS8,
                serialization.NoEncryption(),
            ).decode(),
            private=kind == "admin",
        )
    # The signing key is deliberately discarded; node/admin certificates suffice for this run.
    source = (root / "deploy/opensearch/opensearch.yml").read_text(encoding="utf-8")
    disk_settings = "".join(
        f"{key}: {str(value).lower()}\n" for key, value in search_disk_settings().items()
    )
    _write(
        directory / "opensearch.yml",
        source.replace("bootstrap.memory_lock: true", "bootstrap.memory_lock: false")
        + "\n# CI bind mounts retain an absolute free-space reserve.\n"
        + disk_settings,
    )
    hashed = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=10)).decode()
    bodies = {
        "config.yml": (
            "config",
            """config:
  dynamic:
    http: {anonymous_auth_enabled: false}
    authc:
      basic_internal_auth_domain:
        http_enabled: true
        transport_enabled: false
        order: 0
        http_authenticator: {type: basic, challenge: true}
        authentication_backend: {type: internal}
    authz: {}
""",
        ),
        "internal_users.yml": (
            "internalusers",
            f"""docmind_service:
  hash: "{hashed}"
  reserved: true
  backend_roles: [docmind_backend]
""",
        ),
        "roles.yml": (
            "roles",
            """docmind_index_service:
  cluster_permissions: ["cluster:monitor/main", "cluster:monitor/health", "indices:data/write/bulk"]
  index_permissions:
    - index_patterns: ["docmind_*"]
      allowed_actions: [indices_all]
  tenant_permissions: []
docmind_multi_read:
  cluster_permissions:
    - "indices:data/read/mget"
    - "indices:data/read/scroll"
    - "indices:data/read/scroll/clear"
  index_permissions: []
  tenant_permissions: []
""",
        ),
        "roles_mapping.yml": (
            "rolesmapping",
            """docmind_index_service:
  backend_roles: [docmind_backend]
  users: [docmind_service]
docmind_multi_read:
  backend_roles: [docmind_backend]
  users: [docmind_service]
""",
        ),
        "action_groups.yml": ("actiongroups", ""),
        "tenants.yml": ("tenants", ""),
        "nodes_dn.yml": ("nodesdn", ""),
        "allowlist.yml": ("allowlist", "config: {enabled: false, requests: {}}\n"),
    }
    for name, (kind, body) in bodies.items():
        _write(
            directory / "security" / name, f'_meta:\n  type: "{kind}"\n  config_version: 2\n' + body
        )


def capability_closure(capabilities) -> tuple[list[str], list[str]]:
    if isinstance(capabilities, str):
        capabilities = capabilities.split(",")
    requested = set(capabilities)
    if not requested or not requested <= CAPABILITY_SERVICES.keys():
        raise EnvironmentError("unknown_or_empty_capabilities")
    requested.add("postgres")
    canonical = [capability for capability in CAPABILITY_SERVICES if capability in requested]
    services = [service for capability in canonical for service in CAPABILITY_SERVICES[capability]]
    return canonical, services


def prepare(
    run_id: str, profile: str | None = None, *, root: Path = ROOT, capabilities=None
) -> dict:
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run_id):
        raise EnvironmentError("invalid_run_id")
    if profile is not None and profile not in PROFILES:
        raise EnvironmentError("unknown_profile")
    requested = [] if profile is None else CAPABILITIES[profile]
    if capabilities is not None:
        requested = [
            *requested,
            *(capabilities.split(",") if isinstance(capabilities, str) else capabilities),
        ]
    if not requested:
        raise EnvironmentError("profile_or_capabilities_required")
    selected, services = capability_closure(requested)
    profile = profile or "custom"
    root = _root(root)
    data = (root / "data/lesson26" / ("env-" + run_id)).resolve()
    if not data.is_relative_to(root / "data/lesson26"):
        raise EnvironmentError("ci_data_path_escape")
    data.mkdir(parents=True, exist_ok=False)
    data.chmod(0o700)
    ports = _ports()
    project = "docmind-ci-" + run_id

    def token():
        return secrets.token_hex(32)

    values = {
        "CI_RUN_ID": run_id,
        "CI_PROJECT": project,
        "CI_ROOT": root.as_posix(),
        "CI_DATA_DIR": data.as_posix(),
        "DOCMIND_CI_RUN_ID": run_id,
        "DOCMIND_CI_PROFILE": profile,
        "DOCMIND_POSTGRES_ADMIN_PASSWORD": token(),
        "CI_POSTGRES_PASSWORD": token(),
        "DOCMIND_S3_ACCESS_KEY": "ci" + secrets.token_hex(12),
        "DOCMIND_S3_SECRET_KEY": token(),
        "DOCMIND_S3_BUCKET": "docmind-ci-" + run_id,
        "DOCMIND_S3_REGION": "us-east-1",
        "DOCMIND_QDRANT_API_KEY": token(),
        "DOCMIND_OPENSEARCH_USERNAME": "docmind_service",
        "DOCMIND_OPENSEARCH_PASSWORD": token(),
        "DOCMIND_CONTROL_REDIS_PASSWORD": token(),
        "DOCMIND_ANSWER_CACHE_REDIS_PASSWORD": token(),
        "DOCMIND_RESOURCE_KEY_SECRET": token(),
        "DOCMIND_ANSWER_CACHE_SECRET": token(),
        "CI_KEYCLOAK_DB_PASSWORD": token(),
        "CI_KEYCLOAK_ADMIN_PASSWORD": token(),
        "DOCMIND_MODEL_API_KEY": MODEL_SENTINEL,
        "DOCMIND_MODEL_API_HOST": MODEL_FIXTURE_HOST,
        "DOCMIND_ACCESS_MODE": "closed",
        "DOCMIND_OBSERVABILITY_ENABLED": "false",
        "DOCMIND_STORAGE_ENABLED": "false",
        "DOCMIND_VECTOR_ENABLED": "false",
        "DOCMIND_KEYWORD_ENABLED": "false",
        "DOCMIND_RETRIEVAL_ENABLED": "false",
        "DOCMIND_GENERATION_ENABLED": "false",
        "DOCMIND_INGESTION_ENABLED": "false",
        "DOCMIND_RESOURCE_ENABLED": "false",
        "DOCMIND_ANSWER_CACHE_ENABLED": "false",
        "DOCMIND_MAINTENANCE_ENABLED": "false",
        "DOCMIND_RERANK_ENABLED": "false",
        "DOCMIND_QUERY_REWRITE_ENABLED": "false",
        "DOCMIND_OIDC_ALLOW_LOOPBACK_HTTP": "true",
        "DOCMIND_OIDC_AUDIENCE": "docmind-api",
        "DOCMIND_OIDC_CLIENT_ID": "docmind-browser",
    }
    # Enable only capabilities with their application prerequisites selected.
    # Paid/provider operations remain disabled and tests must use MockTransport.
    values["DOCMIND_STORAGE_ENABLED"] = str("s3" in selected).lower()
    values["DOCMIND_VECTOR_ENABLED"] = str({"s3", "qdrant"} <= set(selected)).lower()
    values["DOCMIND_KEYWORD_ENABLED"] = str({"s3", "qdrant", "opensearch"} <= set(selected)).lower()
    values["DOCMIND_RETRIEVAL_ENABLED"] = str(
        {"s3", "qdrant", "opensearch"} <= set(selected)
    ).lower()
    values["DOCMIND_RESOURCE_ENABLED"] = str("redis_control" in selected).lower()
    values["DOCMIND_ANSWER_CACHE_ENABLED"] = str(
        {"redis_control", "redis_cache"} <= set(selected)
    ).lower()
    values.update({"CI_" + name.upper() + "_PORT": str(port) for name, port in ports.items()})
    values.update(
        {
            "DOCMIND_DATABASE_URL": "postgresql+psycopg://docmind:"
            + values["CI_POSTGRES_PASSWORD"]
            + f"@127.0.0.1:{ports['postgres']}/docmind",
            "DOCMIND_S3_ENDPOINT_URL": f"http://127.0.0.1:{ports['objects']}",
            "DOCMIND_QDRANT_URL": f"http://127.0.0.1:{ports['qdrant']}",
            "DOCMIND_OPENSEARCH_URL": f"https://127.0.0.1:{ports['opensearch']}",
            "DOCMIND_OPENSEARCH_CA_FILE": (data / "opensearch/certs/ca.pem").as_posix(),
            "DOCMIND_CONTROL_REDIS_URL": "redis://docmind_control:"
            + values["DOCMIND_CONTROL_REDIS_PASSWORD"]
            + f"@127.0.0.1:{ports['control']}/0",
            "DOCMIND_ANSWER_CACHE_REDIS_URL": "redis://docmind_cache:"
            + values["DOCMIND_ANSWER_CACHE_REDIS_PASSWORD"]
            + f"@127.0.0.1:{ports['cache']}/0",
            "DOCMIND_OIDC_ISSUER": f"http://127.0.0.1:{ports['keycloak']}/realms/docmind",
        }
    )
    for name in (
        "postgres",
        "objects",
        "objects-logs",
        "qdrant",
        "opensearch/data",
        "opensearch/logs",
        "control",
        "cache",
        "keycloak-postgres",
    ):
        directory = data / name
        directory.mkdir(parents=True)
        # Only ephemeral run directories: rootless dependency processes need write access.
        directory.chmod(0o777)
    _write(
        data / "postgres-init.sh",
        """#!/bin/sh
set -eu
psql --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" \\
  --set=ON_ERROR_STOP=1 --set=app_password="$DOCMIND_APP_DB_PASSWORD" <<'SQL'
SELECT format('CREATE ROLE docmind LOGIN PASSWORD %L', :'app_password') \\gexec
GRANT CONNECT ON DATABASE docmind TO docmind;
GRANT USAGE, CREATE ON SCHEMA public TO docmind;
SQL
""",
    )
    if "opensearch" in services:
        _search_files(data / "opensearch", values["DOCMIND_OPENSEARCH_PASSWORD"], root)
    _write(
        data / "realm.json",
        json.dumps(
            {
                "realm": "docmind",
                "enabled": True,
                "sslRequired": "none",
                "registrationAllowed": False,
                "clients": [
                    {
                        "clientId": "docmind-browser",
                        "publicClient": True,
                        "standardFlowEnabled": True,
                        "directAccessGrantsEnabled": False,
                        "redirectUris": ["http://127.0.0.1/*"],
                        "attributes": {"pkce.code.challenge.method": "S256"},
                        "protocolMappers": [
                            {
                                "name": "docmind-api-audience",
                                "protocol": "openid-connect",
                                "protocolMapper": "oidc-audience-mapper",
                                "config": {
                                    "included.client.audience": "docmind-api",
                                    "access.token.claim": "true",
                                    "id.token.claim": "false",
                                },
                            }
                        ],
                    },
                    {"clientId": "docmind-api", "bearerOnly": True},
                ],
            },
            indent=2,
        )
        + "\n",
    )
    env = data / "ci.env"
    _write(env, "".join(f"{key}='{value}'\n" for key, value in values.items()), private=True)
    manifest = {
        "schema_version": 1,
        "owner": OWNER,
        "run_id": run_id,
        "profile": profile,
        "project": project,
        "root": str(root),
        "data_dir": str(data),
        "env_file": str(env),
        "compose_file": str(root / "deploy/ci/compose.yaml"),
        "services": services,
        "ports": ports,
        "state": "prepared",
        "capabilities": selected,
        "required_capabilities": selected,
        "memory_limit_mib": sum(SERVICE_MEMORY_MIB[service] for service in services),
        "application_env": {
            "file": str(env),
            "keys": sorted(key for key in values if key.startswith("DOCMIND_")),
        },
        "created_at": datetime.now(UTC).isoformat(),
        "env_sha256": hashlib.sha256(env.read_bytes()).hexdigest(),
        "storage": "run-owned host bind mounts; Docker global storage unchanged",
        "capability_verification": "not_run",
    }
    _save(manifest)
    return manifest


def load_owned(env_file: Path) -> tuple[dict, dict[str, str]]:
    """Reject unrelated paths, altered credentials, project names, or main-stack ports."""
    env_file = env_file.resolve(strict=True)
    manifest = json.loads((env_file.parent / "owner.json").read_text(encoding="utf-8"))
    root = _root(Path(manifest["root"]))
    run = manifest.get("run_id", "")
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", run):
        raise EnvironmentError("invalid_owner_run")
    expected = root / "data/lesson26" / ("env-" + run)
    if (
        manifest.get("owner") != OWNER
        or manifest.get("schema_version") != 1
        or env_file != expected / "ci.env"
        or expected.resolve() != expected
        or Path(manifest["data_dir"]) != expected
        or Path(manifest["env_file"]) != env_file
        or manifest.get("project") != "docmind-ci-" + run
        or manifest.get("profile") not in {*PROFILES, "custom"}
        or Path(manifest["compose_file"]) != root / "deploy/ci/compose.yaml"
    ):
        raise EnvironmentError("ci_ownership_mismatch")
    selected, services = capability_closure(manifest.get("capabilities", []))
    if (
        manifest.get("capabilities") != selected
        or manifest.get("services") != services
        or manifest.get("required_capabilities") != selected
        or manifest.get("memory_limit_mib") != sum(SERVICE_MEMORY_MIB[s] for s in services)
    ):
        raise EnvironmentError("ci_capabilities_mismatch")
    if hashlib.sha256(env_file.read_bytes()).hexdigest() != manifest.get("env_sha256"):
        raise EnvironmentError("ci_env_integrity_mismatch")
    values = dict(dotenv_values(env_file, interpolate=False))
    if (
        values.get("CI_PROJECT") != manifest["project"]
        or values.get("CI_RUN_ID") != run
        or values.get("CI_ROOT") != root.as_posix()
        or values.get("CI_DATA_DIR") != expected.as_posix()
        or values.get("DOCMIND_MODEL_API_KEY") != MODEL_SENTINEL
        or values.get("DOCMIND_MODEL_API_HOST") != MODEL_FIXTURE_HOST
    ):
        raise EnvironmentError("ci_env_ownership_mismatch")
    ports = manifest.get("ports", {})
    if set(ports) != set(PORT_NAMES) or len(set(ports.values())) != len(PORT_NAMES):
        raise EnvironmentError("ci_port_ownership_mismatch")
    for name, port in ports.items():
        if (
            not isinstance(port, int)
            or not 1024 <= port <= 65535
            or port in FORBIDDEN_PORTS
            or values.get("CI_" + name.upper() + "_PORT") != str(port)
        ):
            raise EnvironmentError("ci_port_ownership_mismatch")
    return manifest, values


def validate_manifest(path: Path) -> tuple[dict, dict[str, str]]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    result = load_owned(Path(manifest["env_file"]))
    if path.resolve() != Path(result[0]["data_dir"]) / "owner.json":
        raise EnvironmentError("ci_manifest_path_mismatch")
    return result


def redact(text: str, values: dict) -> str:
    for key, value in sorted(values.items(), key=lambda item: len(item[1] or ""), reverse=True):
        if value and any(word in key for word in ("PASSWORD", "SECRET", "API_KEY", "ACCESS_KEY")):
            text = text.replace(value, "[REDACTED]")
    return re.sub(r"(://[^\s:/]+:)[^@\s]+(@)", r"\1[REDACTED]\2", text)


def _process(command: list[str], manifest: dict, values: dict, *, timeout: int = 180) -> str:
    # Compose must not prefer ambient developer credentials over --env-file.
    clean = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("DOCMIND_", "CI_", "COMPOSE_"))
    }
    try:
        result = subprocess.run(
            command,
            cwd=manifest["data_dir"],
            env=clean,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise EnvironmentError("ci_dependency_command_unavailable_or_timeout") from exc
    output = redact(result.stdout + result.stderr, values)
    if result.returncode:
        (Path(manifest["data_dir"]) / "command-error.log").write_text(output, encoding="utf-8")
        raise EnvironmentError("ci_dependency_command_failed_see_run_local_redacted_log")
    return output


def compose_command(manifest: dict, *arguments: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--env-file",
        manifest["env_file"],
        "--project-name",
        manifest["project"],
        "--file",
        manifest["compose_file"],
        *[
            argument
            for profile in dict.fromkeys(
                CAPABILITY_PROFILES[capability] for capability in manifest["capabilities"]
            )
            for argument in ("--profile", profile)
        ],
        *arguments,
    ]


def _assert_resources_owned(manifest: dict, values: dict) -> None:
    """Check every resource in the exact project before up or destructive cleanup."""
    project = manifest["project"]
    for kind, listing in (("container", ["ps", "-aq"]), ("network", ["network", "ls", "-q"])):
        ids = _process(
            ["docker", *listing, "--filter", f"label=com.docker.compose.project={project}"],
            manifest,
            values,
            timeout=30,
        ).split()
        for resource in ids:
            inspected = json.loads(
                _process(["docker", kind, "inspect", resource], manifest, values, timeout=30)
            )[0]
            labels = inspected["Config"]["Labels"] if kind == "container" else inspected["Labels"]
            if (
                labels.get("docmind.ci.owner") != OWNER
                or labels.get("docmind.ci.run") != manifest["run_id"]
                or labels.get("com.docker.compose.project") != project
            ):
                raise EnvironmentError("refusing_unowned_docker_resource")


def up(env_file: Path) -> dict:
    manifest, values = load_owned(env_file)
    try:
        _check_disk_capacity(Path(manifest["data_dir"]))
        _assert_resources_owned(manifest, values)
        _process(compose_command(manifest, "config", "--quiet"), manifest, values, timeout=30)
        # No build and no mutable tag updates. Missing pinned images may be pulled explicitly by up.
        _process(
            compose_command(
                manifest, "up", "-d", "--no-build", "--pull", "missing", *manifest["services"]
            ),
            manifest,
            values,
            timeout=600,
        )
        manifest["state"] = "running"
    except EnvironmentError:
        manifest["state"] = "failed"
        _save(manifest)
        raise
    _save(manifest)
    return manifest


def _probe(manifest: dict, values: dict) -> None:
    import psycopg

    dsn = values["DOCMIND_DATABASE_URL"].replace("postgresql+psycopg://", "postgresql://", 1)
    with psycopg.connect(dsn, connect_timeout=3) as connection:
        if connection.execute("SELECT current_user").fetchone() != ("docmind",):
            raise EnvironmentError("ci_postgres_role_mismatch")
    services = manifest["services"]
    if "objects" in services:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import ClientError

        client = boto3.client(
            "s3",
            endpoint_url=values["DOCMIND_S3_ENDPOINT_URL"],
            aws_access_key_id=values["DOCMIND_S3_ACCESS_KEY"],
            aws_secret_access_key=values["DOCMIND_S3_SECRET_KEY"],
            region_name="us-east-1",
            config=Config(connect_timeout=2, read_timeout=3, retries={"max_attempts": 0}),
        )
        try:
            client.head_bucket(Bucket=values["DOCMIND_S3_BUCKET"])
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            client.create_bucket(Bucket=values["DOCMIND_S3_BUCKET"])
    if "qdrant" in services or "opensearch" in services or "keycloak" in services:
        import httpx2

        with httpx2.Client(timeout=3, trust_env=False) as client:
            if "qdrant" in services:
                client.get(
                    values["DOCMIND_QDRANT_URL"] + "/collections",
                    headers={"api-key": values["DOCMIND_QDRANT_API_KEY"]},
                ).raise_for_status()
            if "keycloak" in services:
                response = client.get(
                    values["DOCMIND_OIDC_ISSUER"] + "/.well-known/openid-configuration"
                )
                response.raise_for_status()
                if response.json()["issuer"] != values["DOCMIND_OIDC_ISSUER"]:
                    raise EnvironmentError("ci_oidc_issuer_mismatch")
        if "opensearch" in services:
            context = ssl.create_default_context(cafile=values["DOCMIND_OPENSEARCH_CA_FILE"])
            with httpx2.Client(verify=context, timeout=3, trust_env=False) as client:
                client.get(
                    values["DOCMIND_OPENSEARCH_URL"] + "/_cluster/health",
                    auth=(
                        values["DOCMIND_OPENSEARCH_USERNAME"],
                        values["DOCMIND_OPENSEARCH_PASSWORD"],
                    ),
                ).raise_for_status()
    if "resource-control" in services or "answer-cache" in services:
        from redis import Redis

        for service, key in (
            ("resource-control", "DOCMIND_CONTROL_REDIS_URL"),
            ("answer-cache", "DOCMIND_ANSWER_CACHE_REDIS_URL"),
        ):
            if service not in services:
                continue
            with Redis.from_url(values[key], socket_connect_timeout=2, socket_timeout=2) as client:
                if client.ping() is not True:
                    raise EnvironmentError("ci_redis_not_ready")


def readiness(env_file: Path, *, timeout: int = 180) -> dict:
    manifest, values = load_owned(env_file)
    if not 1 <= timeout <= 600:
        raise EnvironmentError("ci_readiness_timeout_out_of_bounds")
    deadline = time.monotonic() + timeout
    last_kind = "not_probed"
    while time.monotonic() < deadline:
        try:
            _probe(manifest, values)
            manifest["state"] = "ready"
            manifest["dependency_readiness"] = "authenticated_probes_passed"
            _save(manifest)
            return manifest
        except Exception as exc:
            # Third-party exceptions may embed DSNs/headers: preserve only the class.
            last_kind = type(exc).__name__
            time.sleep(min(2, max(0, deadline - time.monotonic())))
    manifest["state"] = "failed"
    manifest["dependency_readiness"] = "timeout:" + last_kind
    _save(manifest)
    raise EnvironmentError("ci_dependency_readiness_timeout_resources_retained")


def down(env_file: Path) -> dict:
    manifest, values = load_owned(env_file)
    _assert_resources_owned(manifest, values)
    _process(compose_command(manifest, "down", "--timeout", "20"), manifest, values, timeout=90)
    manifest["state"] = "down"
    manifest["cleanup"] = "exact_owned_project_removed_files_retained"
    _save(manifest)
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--run-id", required=True)
    prepare_parser.add_argument("--profile", choices=PROFILES)
    prepare_parser.add_argument("--capabilities", help="Comma-separated capability union")
    for action in ("up", "readiness", "down"):
        action_parser = commands.add_parser(action)
        action_parser.add_argument("--env-file", type=Path, required=True)
        if action == "readiness":
            action_parser.add_argument("--timeout", type=int, default=180)
    arguments = parser.parse_args()
    try:
        if arguments.command == "prepare":
            manifest = prepare(
                arguments.run_id, arguments.profile, capabilities=arguments.capabilities
            )
        elif arguments.command == "readiness":
            manifest = readiness(arguments.env_file, timeout=arguments.timeout)
        else:
            manifest = {"up": up, "down": down}[arguments.command](arguments.env_file)
        print(json.dumps(manifest, ensure_ascii=True))
        return 0
    except EnvironmentError as exc:
        print(json.dumps({"status": "blocked", "reason": str(exc)}))
        return 1
    except Exception:
        # Avoid a traceback containing credentials from a failed dependency adapter.
        print(json.dumps({"status": "blocked", "reason": "ci_environment_failure_files_retained"}))
        return 1


if __name__ == "__main__":
    sys.exit(main())
