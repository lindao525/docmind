"""Release lifecycle contracts with mocked Docker; never start a dependency."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import release_environment as release


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(release, "ROOT", tmp_path)
    monkeypatch.setattr(release, "_private", lambda path: path.chmod(0o600))
    monkeypatch.setattr(release, "_revision", lambda: "a" * 40)

    def search(directory, password, root):
        release._write(directory / "certs/ca.pem", "mock isolated CA " + password)
        release._write(directory / "security/roles.yml", "mock restricted roles")

    def tls(directory):
        release._write(directory / "fullchain.pem", "mock lab TLS")
        release._write(directory / "privkey.pem", "mock independent lab key", private=True)

    monkeypatch.setattr(release, "_search_files", search)
    monkeypatch.setattr(release, "_lab_tls", tls)
    (tmp_path / ".env").write_text("DOCMIND_MODEL_API_KEY=main-real-key\n", encoding="utf-8")
    manifest = release.prepare("contract-run")
    return manifest, Path(manifest["data_root"]) / "owner.json"


def test_prepare_isolated_secrets_inventory_and_closed_model_chain(prepared, monkeypatch):
    manifest, path = prepared
    loaded, values = release.load_owned(path)
    assert loaded == manifest
    assert manifest["project"] == "docmind-release-lab-contract-run"
    assert len(set(values["DOCMIND_" + key] for key in release.SECRET_KEYS)) == len(
        release.SECRET_KEYS
    )
    assert values["DOCMIND_S3_ROOT_ACCESS_KEY"] != values["DOCMIND_S3_ACCESS_KEY"]
    assert values["DOCMIND_MODEL_API_KEY"] == release.MODEL_SENTINEL
    assert "main-real-key" not in Path(manifest["env_file"]).read_text(encoding="utf-8")
    assert (release.ROOT / ".env").read_text(
        encoding="utf-8"
    ) == "DOCMIND_MODEL_API_KEY=main-real-key\n"
    assert not set(manifest["ports"].values()) & release.FORBIDDEN_PORTS
    assert manifest["model_verification"] == "not_run_lab_disabled"
    override = json.loads((path.parent / "compose.owner.json").read_text(encoding="utf-8"))
    assert set(override["services"]) == set(release.SERVICES)
    assert len(override["services"]) == 21
    assert override["networks"]["default"]["labels"]["docmind.release.owner"] == release.OWNER
    assert override["networks"]["default"]["internal"] is True
    assert "postgresql+psycopg://docmind:" in values["DOCMIND_MIGRATION_DATABASE_URL"]
    assert "docmind_admin" not in values["DOCMIND_MIGRATION_DATABASE_URL"]
    with pytest.raises(release.ReleaseError, match="already_exists"):
        release.prepare("contract-run")


@pytest.mark.parametrize("run", ["../main", "UPPER", "x/y", "", "x" * 41])
def test_prepare_rejects_invalid_run_before_writing(tmp_path, run):
    with pytest.raises(release.ReleaseError, match="invalid_release_run"):
        release.prepare(run, data_root=tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_realm_public_client_pkce_and_explicit_subject(prepared):
    manifest, path = prepared
    realm = json.loads(
        (path.parent / "keycloak/realm/docmind-realm.json").read_text(encoding="utf-8")
    )
    client = realm["clients"][0]
    assert client["publicClient"] and client["standardFlowEnabled"]
    assert not client["directAccessGrantsEnabled"] and not client["serviceAccountsEnabled"]
    assert client["attributes"]["pkce.code.challenge.method"] == "S256"
    assert len(client["redirectUris"]) == 1 and client["redirectUris"][0].endswith("/auth/callback")
    assert "*" not in client["redirectUris"][0]
    assert realm["users"][0]["id"] == manifest["lab_identity"]["subject"]
    assert realm["registrationAllowed"] is False


@pytest.mark.parametrize(
    "relative",
    [
        "environment.env",
        "keycloak/realm/docmind-realm.json",
        "compose.owner.json",
        "opensearch/certs/ca.pem",
    ],
)
def test_integrity_rejects_modified_credentials_realm_ca_and_owner_overlay(prepared, relative):
    _, path = prepared
    with (path.parent / relative).open("a", encoding="utf-8") as stream:
        stream.write("changed")
    with pytest.raises(release.ReleaseError, match="integrity_mismatch"):
        release.load_owned(path)


def test_down_rejects_main_project_and_unowned_docker_objects(prepared, monkeypatch):
    manifest, path = prepared
    called = []

    def run(command, *args, **kwargs):
        called.append(command)
        if command[1:3] == ["ps", "-aq"]:
            return "unrelated-id"
        if "inspect" in command:
            return json.dumps(
                [{"Config": {"Labels": {"com.docker.compose.project": manifest["project"]}}}]
            )
        return ""

    monkeypatch.setattr(release, "_run", run)
    with pytest.raises(release.ReleaseError, match="unowned_release_resource"):
        release.down(path)
    assert not any("down" in command for command in called)
    manifest["project"] = "docmind"
    release._save(manifest)
    with pytest.raises(release.ReleaseError, match="ownership_mismatch"):
        release.down(path)


def test_down_only_exact_owned_project_preserves_data(prepared, monkeypatch):
    manifest, path = prepared
    called = []
    monkeypatch.setattr(release, "_run", lambda command, *a, **kw: called.append(command) or "")
    result = release.down(path)
    assert result["data_retained"] and path.exists()
    assert called[-1] == release.compose_command(manifest, "down", "--timeout", "30")
    assert not any(
        "prune" in command or "--volumes" in command or "-v" in command for command in called
    )
    assert release.load_owned(path)[0]["state"] == "down"


def test_restore_pending_prevents_starting_anything(prepared, monkeypatch):
    manifest, path = prepared
    manifest["restore_pending"] = True
    release._save(manifest)
    monkeypatch.setattr(release, "_run", lambda *a, **kw: pytest.fail("Docker must not be called"))
    with pytest.raises(release.ReleaseError, match="restore_pending"):
        release.up(path)


def test_up_orders_migration_iam_and_view_only_ledger_before_application(prepared, monkeypatch):
    manifest, path = prepared
    called = []
    monkeypatch.setattr(release, "check", lambda *a, **kw: {})
    monkeypatch.setattr(
        release, "_run", lambda command, *a, **kw: called.append((command, kw)) or ""
    )
    result = release.up(path)
    commands = [entry[0] for entry in called]
    assert result["status"] == "running"
    assert commands[0][-len(release.INFRA) :] == list(release.INFRA)
    assert commands[1][-1] == "migrate"
    assert commands[2][-1] == release.S3_BOOTSTRAP
    assert "def provision(" in commands[3][-1] and "observability_model_usage" in commands[3][-1]
    assert commands[4][-1] == release.DEPENDENCY_PROBE
    assert commands[-1][-1] == "frontend"
    payload = json.loads(called[2][1]["input_text"])
    assert payload["DOCMIND_S3_ROOT_SECRET_KEY"] not in str(commands)
    compile(commands[2][-1], "s3-bootstrap", "exec")
    compile(commands[3][-1], "database-bootstrap", "exec")
    compile(commands[4][-1], "dependency-probe", "exec")


def test_command_failure_does_not_expose_secrets_or_ambient_env(prepared, monkeypatch):
    manifest, path = prepared
    _, values = release.load_owned(path)
    monkeypatch.setenv("DOCMIND_MODEL_API_KEY", "ambient-secret")
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "docmind")

    def run(command, **kwargs):
        assert "DOCMIND_MODEL_API_KEY" not in kwargs["env"]
        assert "COMPOSE_PROJECT_NAME" not in kwargs["env"]
        return SimpleNamespace(
            returncode=1,
            stdout="",
            stderr="failure " + values["DOCMIND_POSTGRES_PASSWORD"],
        )

    monkeypatch.setattr(release.subprocess, "run", run)
    with pytest.raises(release.ReleaseError, match="command_failed") as exc:
        release._run(["docker", "version"], manifest, values)
    assert "leaked-password" not in str(exc.value)
    assert values["DOCMIND_POSTGRES_PASSWORD"] not in (path.parent / "command-error.log").read_text(
        encoding="utf-8"
    )
    assert "[REDACTED]" in (path.parent / "command-error.log").read_text(encoding="utf-8")


def test_production_rejects_http_missing_keys_and_unconfirmed_tls():
    with pytest.raises(release.ReleaseError, match="https_origins"):
        release._production_gate({})
    origins = {
        "DOCMIND_PUBLIC_ORIGIN": "https://kb.example.org",
        "DOCMIND_KEYCLOAK_ORIGIN": "https://id.example.org",
    }
    with pytest.raises(release.ReleaseError, match="real_model_credentials"):
        release._production_gate({**origins, "DOCMIND_MODEL_API_KEY": release.MODEL_SENTINEL})
    with pytest.raises(release.ReleaseError, match="trusted_tls"):
        release._production_gate({**origins, "DOCMIND_MODEL_API_KEY": "explicit-model-key"})


def test_check_rejects_writable_mount_outside_run(prepared, monkeypatch):
    manifest, path = prepared
    config = _isolated_topology_config(manifest)
    config["services"]["postgres"]["volumes"] = [
        {"type": "bind", "source": str(release.ROOT / "data/postgres"), "read_only": False}
    ]
    monkeypatch.setattr(release, "_run", lambda *a, **kw: json.dumps(config))
    with pytest.raises(release.ReleaseError, match="outside_owned_data"):
        release.check(path)


def test_file_only_check_calls_no_docker(prepared, monkeypatch):
    _, path = prepared
    monkeypatch.setattr(release, "_run", lambda *a, **kw: pytest.fail("Docker must not be called"))
    assert release.check(path, docker=False)["status"] == "checked"


def test_formal_tls_checks_hostname_key_pair_and_rejects_self_signed_leaf(tmp_path):
    from datetime import UTC, datetime, timedelta

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    ca_key = ec.generate_private_key(ec.SECP256R1())
    leaf_key = ec.generate_private_key(ec.SECP256R1())
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Explicit operator CA")])
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "kb.example.org")])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(ca_name)
        .public_key(leaf_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("kb.example.org")]), False)
        .sign(ca_key, hashes.SHA256())
    )
    cert_file, key_file = tmp_path / "cert.pem", tmp_path / "key.pem"
    cert_file.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_file.write_bytes(
        leaf_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    release._validate_formal_tls(cert_file, key_file, "kb.example.org")
    with pytest.raises(release.ReleaseError, match="hostname_key_mismatch"):
        release._validate_formal_tls(cert_file, key_file, "wrong.example.org")
    key_file.write_bytes(
        ca_key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    with pytest.raises(release.ReleaseError, match="hostname_key_mismatch"):
        release._validate_formal_tls(cert_file, key_file, "kb.example.org")
    self_signed = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("kb.example.org")]), False)
        .sign(ca_key, hashes.SHA256())
    )
    cert_file.write_bytes(self_signed.public_bytes(serialization.Encoding.PEM))
    with pytest.raises(release.ReleaseError, match="hostname_key_mismatch"):
        release._validate_formal_tls(cert_file, key_file, "kb.example.org")


def test_subprocess_text_uses_explicit_utf8_with_replacement(tmp_path, monkeypatch):
    """Docker UTF-8 progress and malformed bytes never use the Windows GBK default."""
    calls = []
    progress = "构建进度 ☑".encode() + b"\xff"

    def run(command, **kwargs):
        assert kwargs["text"] is True
        assert kwargs["encoding"] == "utf-8"
        assert kwargs["errors"] == "replace"
        calls.append(command)
        if command[0] == "whoami":
            output = '"operator","S-1-5-21-123-456-789-1001"'
        elif command[:3] == ["git", "remote", "get-url"]:
            output = "https://example.org/docmind.git"
        else:
            output = progress.decode(kwargs["encoding"], errors=kwargs["errors"])
        return SimpleNamespace(returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(release.subprocess, "run", run)
    assert release._run(["docker", "compose", "version"], {"data_root": str(tmp_path)}, {}) == (
        "构建进度 ☑\ufffd"
    )
    assert release._revision() == "构建进度 ☑\ufffd"
    assert release._source_url() == "https://example.org/docmind.git"
    private = tmp_path / "private.txt"
    private.write_text("test", encoding="utf-8")
    release._private(private)
    assert len(calls) == (5 if release.os.name == "nt" else 3)


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        ("filtered-list", None),
        ("cross-bucket-write", "cross_bucket_write_permitted"),
        ("unfiltered-list", "bucket_listing_scope_invalid"),
        ("admin-allowed", "admin_api_permitted"),
        ("bad-signature-allowed", "wrong_signature_accepted"),
    ],
)
def test_s3_bootstrap_accepts_filtered_listing_but_proves_actual_iam_boundary(
    monkeypatch, case, reason
):
    """Execute the payload with fake S3/admin adapters, including real overgrant failures."""
    import io
    import sys
    import urllib.error
    import urllib.request

    import boto3
    from botocore.exceptions import ClientError

    bucket = "docmind-originals"
    objects = {bucket: {}}
    root_created = []
    policies = []
    values = {
        "DOCMIND_S3_ROOT_ACCESS_KEY": "test-root-access",
        "DOCMIND_S3_ROOT_SECRET_KEY": "test-root-secret",
        "DOCMIND_S3_ACCESS_KEY": "test-app-access",
        "DOCMIND_S3_SECRET_KEY": "test-app-secret",
        "DOCMIND_S3_BUCKET": bucket,
    }

    class FakeS3:
        def __init__(self, identity):
            self.identity = identity

        def authorize(self, target, operation):
            if self.identity == "bad" and case != "bad-signature-allowed":
                raise ClientError(
                    {
                        "Error": {"Code": "SignatureDoesNotMatch"},
                        "ResponseMetadata": {"HTTPStatusCode": 403},
                    },
                    operation,
                )
            if self.identity == "app" and target != bucket:
                if case == "cross-bucket-write" and operation == "put":
                    return
                raise ClientError(
                    {
                        "Error": {"Code": "AccessDenied"},
                        "ResponseMetadata": {"HTTPStatusCode": 403},
                    },
                    operation,
                )

        def head_bucket(self, Bucket):
            assert Bucket in objects

        def create_bucket(self, Bucket):
            assert self.identity == "root" and Bucket not in objects
            root_created.append(Bucket)
            objects[Bucket] = {}

        def put_object(self, Bucket, Key, Body):
            self.authorize(Bucket, "put")
            objects[Bucket][Key] = Body

        def get_object(self, Bucket, Key):
            self.authorize(Bucket, "get")
            return {"Body": io.BytesIO(objects[Bucket][Key])}

        def delete_object(self, Bucket, Key):
            self.authorize(Bucket, "delete")
            objects[Bucket].pop(Key, None)

        def list_objects_v2(self, Bucket, Prefix="", MaxKeys=1):
            self.authorize(Bucket, "list")
            return {"Contents": [{"Key": key} for key in objects[Bucket] if key.startswith(Prefix)]}

        def list_buckets(self):
            visible = objects if case == "unfiltered-list" else {bucket: {}}
            return {"Buckets": [{"Name": name} for name in visible]}

        def delete_bucket(self, Bucket):
            assert self.identity == "root" and not objects[Bucket]
            del objects[Bucket]

    def client(service, **kwargs):
        secret = kwargs["aws_secret_access_key"]
        identity = (
            "root"
            if secret == values["DOCMIND_S3_ROOT_SECRET_KEY"]
            else "app"
            if secret == values["DOCMIND_S3_SECRET_KEY"]
            else "bad"
        )
        return FakeS3(identity)

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b"{}"

    class FakeOpener:
        def open(self, request, **kwargs):
            if request.full_url.endswith("/list-users"):
                if case != "admin-allowed":
                    raise urllib.error.HTTPError(request.full_url, 403, "AccessDenied", {}, None)
            elif "add-canned-policy" in request.full_url:
                policies.append(json.loads(request.data))
            return FakeResponse()

    monkeypatch.setattr(boto3, "client", client)
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: FakeOpener())
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(values)))
    if reason is None:
        exec(compile(release.S3_BOOTSTRAP, "s3-bootstrap", "exec"), {})
    else:
        with pytest.raises(RuntimeError, match=reason):
            exec(compile(release.S3_BOOTSTRAP, "s3-bootstrap", "exec"), {})
    assert len(root_created) == 1
    assert objects == {bucket: {}}
    actions = {action for statement in policies[0]["Statement"] for action in statement["Action"]}
    assert "s3:ListAllMyBuckets" not in actions
    assert not any(action.startswith("admin:") for action in actions)


def _isolated_topology_config(manifest):
    labels = {"docmind.release.owner": release.OWNER, "docmind.release.run": manifest["run_id"]}
    config = {
        "services": {name: {"networks": {"default": {}}} for name in release.SERVICES},
        "networks": {
            "default": {"internal": True, "labels": labels.copy()},
            "edge": {"internal": False, "labels": labels.copy()},
        },
    }
    config["services"]["frontend"] = {
        "networks": {"default": {}, "edge": {}},
        "ports": [
            {
                "host_ip": "127.0.0.1",
                "published": str(manifest["ports"]["DOCMIND_LAB_PORT"]),
                "target": 8443,
            }
        ],
    }
    return config


def test_frontend_edge_topology_has_one_canonical_origin_and_one_published_port(
    prepared, monkeypatch
):
    manifest, path = prepared
    _, values = release.load_owned(path)
    assert manifest["topology"] == release.LAB_TOPOLOGY
    assert set(manifest["ports"]) == {"DOCMIND_LAB_PORT"}
    assert values["DOCMIND_PUBLIC_ORIGIN"] == values["DOCMIND_KEYCLOAK_ORIGIN"]
    assert values["DOCMIND_OIDC_ISSUER"] == values["DOCMIND_PUBLIC_ORIGIN"] + "/realms/docmind"
    assert values["DOCMIND_OIDC_JWKS_URL"].startswith("http://keycloak:8080/")
    override = json.loads((path.parent / "compose.owner.json").read_text(encoding="utf-8"))
    assert override["networks"]["default"]["internal"] is True
    assert override["networks"]["edge"]["internal"] is False
    assert set(override["services"]["frontend"]["networks"]) == {"default", "edge"}
    assert all(
        "networks" not in service
        for name, service in override["services"].items()
        if name != "frontend"
    )
    config = _isolated_topology_config(manifest)
    monkeypatch.setattr(
        release, "_run", lambda command, *a, **kw: json.dumps(config) if "config" in command else ""
    )
    assert release.check(path)["status"] == "checked"


@pytest.mark.parametrize(
    "escape",
    [
        "backend-edge",
        "backend-port",
        "backend-external",
        "edge-unowned",
        "frontend-no-edge",
        "frontend-wrong-port",
    ],
)
def test_frontend_edge_topology_rejects_backend_egress_and_port_escape(
    prepared, monkeypatch, escape
):
    manifest, path = prepared
    config = _isolated_topology_config(manifest)
    if escape == "backend-edge":
        config["services"]["api"]["networks"]["edge"] = {}
    elif escape == "backend-port":
        config["services"]["postgres"]["ports"] = [{"host_ip": "127.0.0.1", "published": "25432"}]
    elif escape == "backend-external":
        config["networks"]["default"]["internal"] = False
    elif escape == "edge-unowned":
        config["networks"]["edge"]["labels"] = {}
    elif escape == "frontend-no-edge":
        del config["services"]["frontend"]["networks"]["edge"]
    else:
        config["services"]["frontend"]["ports"][0]["published"] = "28001"
    monkeypatch.setattr(release, "_run", lambda *a, **kw: json.dumps(config))
    with pytest.raises(release.ReleaseError, match="release_lab_"):
        release.check(path)


def test_frontend_edge_loader_preserves_legacy_owner_port_contract(prepared):
    manifest, path = prepared
    _, values = release.load_owned(path)
    manifest.pop("topology")
    manifest["ports"] = dict(release.LEGACY_PORT_DEFAULTS)
    values.update({key: str(value) for key, value in manifest["ports"].items()})
    values["DOCMIND_KEYCLOAK_ORIGIN"] = "http://127.0.0.1:28080"
    values["DOCMIND_OIDC_ISSUER"] = values["DOCMIND_KEYCLOAK_ORIGIN"] + "/realms/docmind"
    env_file = Path(manifest["env_file"])
    env_file.write_text(
        "".join(f"{key}={value}\n" for key, value in sorted(values.items())),
        encoding="utf-8",
        newline="\n",
    )
    manifest["env_sha256"] = release._sha(env_file)
    manifest["files_sha256"]["environment.env"] = manifest["env_sha256"]
    release._save(manifest)
    assert release.load_owned(path)[0]["ports"] == release.LEGACY_PORT_DEFAULTS


@pytest.mark.parametrize(
    "proof", ["valid", "wrong-revision", "wrong-digest", "historical-control-drift"]
)
def test_frontend_edge_image_reuse_pins_digest_and_checks_source_labels(
    prepared, monkeypatch, proof
):
    manifest, path = prepared
    _, source_values = release.load_owned(path)
    if proof == "historical-control-drift":
        (path.parent / "compose.owner.json").write_text(
            "historical control drift", encoding="utf-8"
        )
    monkeypatch.setattr(
        release,
        "load_owned",
        lambda *a, **kw: pytest.fail(
            "Historical image provenance must not operate or fully load old controls"
        ),
    )
    target = path.parent / "image-reuse-target"
    target.mkdir()
    values = {}
    identifier = "sha256:" + "b" * 64
    item = {
        "Id": identifier if proof != "wrong-digest" else "mutable-tag",
        "Config": {
            "Labels": {
                "org.opencontainers.image.revision": source_values["DOCMIND_SOURCE_REVISION"]
                if proof != "wrong-revision"
                else "c" * 40,
                "org.opencontainers.image.source": source_values["DOCMIND_SOURCE_URL"],
            }
        },
    }
    commands = []
    monkeypatch.setattr(
        release, "_run", lambda command, *a, **kw: commands.append(command) or json.dumps([item])
    )
    if proof in {"valid", "historical-control-drift"}:
        result = release._reuse_owned_images(path, target, values, ("api",))
        assert values["DOCMIND_API_IMAGE"] == identifier
        assert result["api"]["source_owner_sha256"] == release._sha(path)
        assert result["api"]["image_id"] == identifier
    else:
        with pytest.raises(release.ReleaseError, match="digest_or_source_label_mismatch"):
            release._reuse_owned_images(path, target, values, ("api",))
    assert commands == [["docker", "image", "inspect", source_values["DOCMIND_API_IMAGE"]]]


def test_frontend_edge_explicit_port_keeps_restore_origin_without_reserving_live_port(
    prepared, monkeypatch
):
    monkeypatch.setattr(
        release, "_ports", lambda: pytest.fail("explicit target port must not be auto-replaced")
    )
    fresh = release.prepare("fresh-explicit-port", lab_port=28000)
    _, values = release.load_owned(Path(fresh["data_root"]) / "owner.json")
    assert fresh["ports"] == {"DOCMIND_LAB_PORT": 28000}
    assert (
        values["DOCMIND_PUBLIC_ORIGIN"]
        == values["DOCMIND_KEYCLOAK_ORIGIN"]
        == "http://127.0.0.1:28000"
    )
    with pytest.raises(release.ReleaseError, match="invalid_explicit_lab_port"):
        release.prepare("fresh-forbidden-port", lab_port=8000)


def test_new_prepare_pg_health_waits_for_final_tcp_server_not_temporary_unix_server(prepared):
    manifest, path = prepared
    override = json.loads((path.parent / "compose.owner.json").read_text(encoding="utf-8"))
    for service, user, database in (
        ("postgres", "docmind_admin", "docmind"),
        ("keycloak-postgres", "keycloak_admin", "keycloak"),
    ):
        health = override["services"][service]["healthcheck"]
        assert health["test"] == [
            "CMD",
            "pg_isready",
            "-h",
            "127.0.0.1",
            "-U",
            user,
            "-d",
            database,
        ]
        assert health["start_period"] == "60s"
        assert health["interval"] == "5s" and health["retries"] == 20
    assert release.load_owned(path)[0]["files_sha256"]["compose.owner.json"] == release._sha(
        path.parent / "compose.owner.json"
    )


def test_future_lab_realm_fixture_has_complete_fictional_profile_without_email_verification():
    realm = release.realm_spec(
        "http://127.0.0.1:28000", "explicit-fixture-subject", "fixture-only-password"
    )
    user = realm["users"][0]
    assert user["email"] == "release-admin@example.invalid"
    assert user["emailVerified"] is True and realm["verifyEmail"] is False
    assert user["firstName"] == "Release" and user["lastName"] == "Lab"
    assert user["id"] == "explicit-fixture-subject" and user["username"] == "release-admin"
    assert user["credentials"] == [
        {"type": "password", "value": "fixture-only-password", "temporary": False}
    ]
    assert "smtpServer" not in realm


def test_future_realm_uses_custom_audience_without_a_resource_client_requirement():
    realm = release.realm_spec("http://127.0.0.1:28000", "fixture-subject", "fixture-password")
    assert [client["clientId"] for client in realm["clients"]] == ["docmind-browser"]
    mapper = realm["clients"][0]["protocolMappers"][0]
    assert mapper["config"] == {
        "included.custom.audience": "docmind-api",
        "access.token.claim": "true",
        "id.token.claim": "false",
    }


def test_audience_normalization_preserves_mapper_identity_flags_and_other_settings():
    original = {
        "id": "owned-existing-mapper-id",
        "name": "docmind-api-audience",
        "protocol": "openid-connect",
        "protocolMapper": "oidc-audience-mapper",
        "consentRequired": False,
        "config": {
            "included.client.audience": "docmind-api",
            "access.token.claim": "true",
            "id.token.claim": "false",
            "introspection.token.claim": "true",
            "other.reviewed.setting": "preserved",
        },
    }
    expected = json.loads(json.dumps(original))
    expected["config"].pop("included.client.audience")
    expected["config"]["included.custom.audience"] = "docmind-api"
    changed = release.normalize_browser_audience_mapper(original)
    assert changed == expected and "included.client.audience" in original["config"]
    assert release.normalize_browser_audience_mapper(changed) == changed
    original["config"]["included.client.audience"] = "unrelated-resource"
    with pytest.raises(release.ReleaseError, match="unexpected_browser_audience_mapper"):
        release.normalize_browser_audience_mapper(original)
