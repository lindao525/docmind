"""Bounded synthetic backup-format and target-safety tests; no Docker or model calls."""

from __future__ import annotations

import io
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from scripts import release_backup as backup


@pytest.fixture
def sandbox(monkeypatch):
    base = backup.LAB_ROOT / "backup-tests"
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="format-", dir=base)).resolve()
    monkeypatch.setattr(backup, "LAB_ROOT", directory)
    yield directory
    assert directory.is_relative_to(base.resolve())
    shutil.rmtree(directory)


def test_authenticated_stream_roundtrip_and_manifest_binding():
    key, content = b"k" * 32, b"first" * (backup.CHUNK // 5 + 3)
    encrypted = io.BytesIO()
    detail = backup.encrypt_stream(io.BytesIO(content), encrypted, key, b"state/objects/a")
    restored = io.BytesIO()
    assert backup.decrypt_stream(io.BytesIO(encrypted.getvalue()), restored, key,
                                 b"state/objects/a") == detail
    assert restored.getvalue() == content
    manifest = {"epoch": "unique", "artifacts": [detail]}
    tag = backup.seal_manifest(manifest, key)
    backup.authenticate_manifest(manifest, tag, key)
    manifest["epoch"] = "changed"
    with pytest.raises(backup.BackupError, match="manifest_authentication_failed"):
        backup.authenticate_manifest(manifest, tag, key)


@pytest.mark.parametrize("damage", ["truncate", "trailing", "tamper", "wrong-key", "rename"])
def test_stream_rejects_damage_and_context_substitution(damage):
    encrypted = io.BytesIO()
    backup.encrypt_stream(io.BytesIO(b"example original"), encrypted, b"k" * 32, b"a")
    data, key, context = encrypted.getvalue(), b"k" * 32, b"a"
    if damage == "truncate":
        data = data[:-1]
    elif damage == "trailing":
        data += b"x"
    elif damage == "tamper":
        data = data[:25] + bytes([data[25] ^ 1]) + data[26:]
    elif damage == "wrong-key":
        key = b"z" * 32
    else:
        context = b"b"
    with pytest.raises(backup.BackupError):
        backup.decrypt_stream(io.BytesIO(data), io.BytesIO(), key, context)


@pytest.mark.parametrize("name", ["../outside", "/absolute", "C:/drive", "a\\b", "a/../b",
                                  "a//b", "a/./b", "a:stream", "nul.txt", "a/COM1",
                                  "a/trailing.", "a/trailing "])
def test_reject_unsafe_archive_names(name):
    with pytest.raises(backup.BackupError, match="unsafe_artifact_path"):
        backup.relative_name(name)


def _synthetic_archive(directory: Path):
    archive = directory / "archive"
    archive.mkdir()
    (archive / "artifacts").mkdir()
    manifest = {
        "format": "docmind-release-backup-v1", "schema_version": 1,
        "status": "complete", "source_run": "source", "epoch": "epoch",
        "state_classes": backup.STATE_CLASSES,
        "directories": [p for paths in backup.STATE_PATHS.values() for p in paths],
        "artifacts": [],
        "object_bucket": {"name": "docmind-originals", "versioning": "unversioned"},
        "objects": [{"key": "original/version-1.txt", "artifact_path": "s3/00000000.bin",
                     "metadata": {"ContentType": "text/plain"}, "tags": []}],
    }
    source = directory / "source.bin"
    source.write_bytes(b"synthetic data")
    key = b"k" * 32
    for service in backup.DATABASES:
        backup._artifact(source, f"database/{service}.dump", archive, manifest, key)
    backup._artifact(source, "s3/00000000.bin", archive, manifest, key)
    return archive, manifest, key


def _write_manifest(archive, manifest, key):
    (archive / "manifest.json").write_bytes(backup.canonical(manifest))
    (archive / "manifest.auth").write_bytes(backup.seal_manifest(manifest, key))


def test_verify_all_artifacts_and_reject_existing_staging(sandbox):
    archive, manifest, key = _synthetic_archive(sandbox)
    _write_manifest(archive, manifest, key)
    staging = sandbox / "stage"
    assert backup.verify_backup(archive, key, staging) == manifest
    assert (staging / "s3/00000000.bin").read_bytes() == b"synthetic data"
    with pytest.raises(FileExistsError):
        backup.verify_backup(archive, key, staging)


def test_ephemeral_cache_rejects_persistent_files_and_authenticated_archive_body(sandbox):
    cache = sandbox / "answer-cache"
    (cache / "empty-subdirectory").mkdir(parents=True)
    backup.require_ephemeral_cache_directory(sandbox)
    leftover = cache / "unexpected-dump.rdb"
    leftover.write_bytes(b"must never be backed up as an ephemeral cached body")
    with pytest.raises(backup.BackupError, match="persistent_payload_forbidden"):
        backup.require_ephemeral_cache_directory(sandbox)
    assert leftover.read_bytes().startswith(b"must never")
    archive, manifest, key = _synthetic_archive(sandbox)
    backup._artifact(leftover, "state/answer-cache/unexpected-dump.rdb", archive, manifest, key)
    manifest["answer_cache_policy"] = {"kind": "ephemeral_safe_cold_start", "body_payload": False}
    _write_manifest(archive, manifest, key)
    stage = sandbox / "forbidden-cache-stage"
    with pytest.raises(backup.BackupError, match="archive_payload_forbidden"):
        backup.verify_backup(archive, key, stage)
    assert not stage.exists()  # Rejected before decryption/staging or target writes.


def test_private_owned_directory_propagates_only_operator_and_system(sandbox):
    directory = sandbox / "private-new-output"
    directory.mkdir()
    backup.private_directory(directory)
    child = directory / "synthetic.txt"
    child.write_text("synthetic metadata only")
    if backup.os.name != "nt":
        assert directory.stat().st_mode & 0o777 == 0o700
        return
    import ctypes
    from ctypes import wintypes

    pointer = ctypes.c_void_p
    api = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    api.GetNamedSecurityInfoW.argtypes = [wintypes.LPWSTR, wintypes.DWORD, wintypes.DWORD,
                                        pointer, pointer, pointer, pointer, ctypes.POINTER(pointer)]
    api.GetNamedSecurityInfoW.restype = wintypes.DWORD
    api.ConvertSecurityDescriptorToStringSecurityDescriptorW.argtypes = [
        pointer, wintypes.DWORD, wintypes.DWORD, ctypes.POINTER(pointer), pointer]
    kernel.LocalFree.argtypes = [pointer]
    kernel.LocalFree.restype = pointer
    descriptor, string = pointer(), pointer()
    assert api.GetNamedSecurityInfoW(str(child), 1, 4, None, None, None, None,
                                    ctypes.byref(descriptor)) == 0
    try:
        assert api.ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor, 1, 4, ctypes.byref(string), None)
        sddl = ctypes.wstring_at(string)
    finally:
        kernel.LocalFree(string)
        kernel.LocalFree(descriptor)
    identity = backup.subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"],
                                     capture_output=True, text=True, check=True).stdout
    sid = backup.re.search(r"S-1-5-[0-9-]+", identity)[0]
    aces = [ace.split(";") for ace in backup.re.findall(r"\(([^()]*)\)", sddl)]
    assert len(aces) == 2 and {ace[5] for ace in aces} == {sid, "SY"}
    assert all(ace[0] == "A" and ace[2] == "FA" and "IO" not in ace[1] for ace in aces)
    assert child.read_text() == "synthetic metadata only"


@pytest.mark.parametrize("damage", ["traversal", "duplicate", "oversized", "missing-state",
                                  "missing-database", "altered-ciphertext", "manifest"])
def test_verify_rejects_malformed_or_corrupt_archives(sandbox, damage):
    archive, manifest, key = _synthetic_archive(sandbox)
    if damage == "traversal":
        manifest["artifacts"][0]["path"] = "../escape"
    elif damage == "duplicate":
        manifest["artifacts"].append(manifest["artifacts"][0])
    elif damage == "oversized":
        manifest["artifacts"][0]["bytes"] = backup.MAX_FILE + 1
    elif damage == "missing-state":
        manifest["directories"].pop()
    elif damage == "missing-database":
        manifest["artifacts"].pop(0)
    elif damage == "altered-ciphertext":
        (archive / manifest["artifacts"][0]["encrypted_path"]).write_bytes(b"changed")
    _write_manifest(archive, manifest, key)
    if damage == "manifest":
        manifest["source_run"] = "attacker"
        (archive / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(backup.BackupError):
        backup.verify_backup(archive, key, sandbox / "stage")
    assert not (sandbox.parent / "escape").exists()


def test_restore_refuses_existing_containers_before_reading_backup(sandbox, monkeypatch):
    owner = {"data_root": str(sandbox), "run_id": "target"}
    monkeypatch.setattr(backup, "load_owner", lambda *a, **kw: owner)
    monkeypatch.setattr(backup, "inventory", lambda _: {"postgres": {"Id": "owned"}})
    with pytest.raises(backup.BackupError, match="already_has_containers"):
        backup.restore_backup(sandbox / "owner.json", sandbox / "missing", sandbox / "key")


def test_fresh_prepared_empty_runtime_hierarchy_allowed_but_existing_file_preserved(sandbox):
    runtime = sandbox / "runtime"
    (runtime / "api").mkdir(parents=True)
    (runtime / "ingestion-worker").mkdir()
    backup.require_empty_state_tree(runtime, sandbox)
    existing = runtime / "api" / "do-not-overwrite.txt"
    existing.write_text("owned existing data")
    with pytest.raises(backup.BackupError, match="state_not_empty"):
        backup.require_empty_state_tree(runtime, sandbox)
    assert existing.read_text() == "owned existing data"


def test_contained_rejects_outside_root(sandbox):
    with pytest.raises(backup.BackupError, match="outside_owned_root"):
        backup.contained(sandbox.parent / "escape", sandbox)


def test_encryption_size_limit_is_enforced_before_writing_oversized_chunk(monkeypatch):
    monkeypatch.setattr(backup, "MAX_FILE", 3)
    with pytest.raises(backup.BackupError, match="artifact_size_limit"):
        backup.encrypt_stream(io.BytesIO(b"four"), io.BytesIO(), b"k" * 32, b"a")


def test_offline_restore_requires_identical_storage_image(monkeypatch):
    manifest = {"images": {"opensearch": {"reference": "opensearch@sha256:old"}}}
    monkeypatch.setattr(backup, "compose", lambda *a: backup.canonical({
        "services": {"opensearch": {"image": "opensearch@sha256:new"}},
    }))
    with pytest.raises(backup.BackupError, match="storage_image_version_mismatch"):
        backup.compatible_storage_images({}, manifest)


def _target_continuity_files(target, secrets):
    import bcrypt

    root = Path(target["data_root"])
    grafana = root / "observability/secrets/grafana-admin-password"
    grafana.parent.mkdir(parents=True, exist_ok=True)
    grafana.write_text(secrets["DOCMIND_GRAFANA_ADMIN_PASSWORD"])
    internal = root / "opensearch/security/internal_users.yml"
    internal.parent.mkdir(parents=True, exist_ok=True)
    hashed = bcrypt.hashpw(secrets["DOCMIND_OPENSEARCH_PASSWORD"].encode(),
                           bcrypt.gensalt(rounds=4))
    internal.write_text('_meta:\n  type: internalusers\n  config_version: 2\n'
                        'docmind_service:\n  hash: "' + hashed.decode() + '"\n'
                        '  reserved: true\n  backend_roles: [docmind_backend]\n')
    for path in (grafana, internal):
        target["files_sha256"][str(path.relative_to(root))] = backup.sha(path)
    return grafana, internal


def test_continuity_keys_require_external_source_and_never_enter_manifest(sandbox, monkeypatch):
    source_env, target_env = sandbox / "source.env", sandbox / "target.env"
    source_secrets = {name: "source_secret_high_entropy_" + str(i)
                      for i, name in enumerate(backup.CONTINUITY_KEYS)}
    target_secrets = {name: "target_secret_high_entropy_" + str(i)
                      for i, name in enumerate(backup.CONTINUITY_KEYS)}
    source_env.write_text("".join(f"{k}={v}\n" for k, v in source_secrets.items()))
    target_env.write_text("".join(f"{k}={v}\n" for k, v in target_secrets.items()))
    source = {"run_id": "source", "env_file": str(source_env)}
    target = {"run_id": "target", "env_file": str(target_env), "data_root": str(sandbox),
              "files_sha256": {}}
    _target_continuity_files(target, target_secrets)
    manifest = {"source_run": "source", "continuity_key_sha256":
                backup.secret_fingerprints(source)}
    assert all(value.encode() not in backup.canonical(manifest)
               for value in source_secrets.values())
    with pytest.raises(backup.BackupError, match="external_continuity_keys_required"):
        backup.continuity_values(target, manifest, None)
    monkeypatch.setattr(backup, "load_owner", lambda _: source)
    values = backup.continuity_values(target, manifest, sandbox / "source-owner.json")
    backup.apply_continuity(target, values)
    assert backup.secret_fingerprints(target) == manifest["continuity_key_sha256"]
    assert target["env_sha256"] == backup.sha(target_env)
    assert backup.continuity_values(target, manifest, None) == {}


def test_external_audit_and_admin_continuity_preserves_keys_and_private_files(sandbox, monkeypatch):
    import bcrypt

    source_env, target_env = sandbox / "source.env", sandbox / "target.env"
    source_values = {key: "source_external_continuity_" + str(i)
                     for i, key in enumerate(backup.CONTINUITY_KEYS)}
    target_values = {key: "fresh_target_continuity_" + str(i)
                     for i, key in enumerate(backup.CONTINUITY_KEYS)}
    for path, values in ((source_env, source_values), (target_env, target_values)):
        path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    source = {"run_id": "source", "env_file": str(source_env)}
    target = {"run_id": "target", "data_root": str(sandbox), "env_file": str(target_env),
              "files_sha256": {}}
    grafana, internal = _target_continuity_files(target, target_values)
    original_source = source_env.read_bytes()
    before_roles = backup.re.sub(r'  hash: "[^"\n]+"', '  hash: "REDACTED"', internal.read_text())
    manifest = {"source_run": "source", "continuity_key_sha256":
                backup.secret_fingerprints(source)}
    assert "DOCMIND_OBSERVABILITY_PSEUDONYM_KEY" in manifest["continuity_key_sha256"]
    assert "DOCMIND_GRAFANA_ADMIN_PASSWORD" in manifest["continuity_key_sha256"]
    assert "DOCMIND_OPENSEARCH_PASSWORD" in manifest["continuity_key_sha256"]
    assert all(value.encode() not in backup.canonical(manifest) for value in source_values.values())
    monkeypatch.setattr(backup, "load_owner", lambda _: source)
    external = backup.continuity_values(target, manifest, sandbox / "source-owner.json")
    backup.apply_continuity(target, external)
    assert backup.secret_fingerprints(target) == manifest["continuity_key_sha256"]
    assert grafana.read_text() == source_values["DOCMIND_GRAFANA_ADMIN_PASSWORD"]
    hashed = backup.re.search(r'  hash: "([^"\n]+)"', internal.read_text())[1].encode()
    assert bcrypt.checkpw(source_values["DOCMIND_OPENSEARCH_PASSWORD"].encode(), hashed)
    after_roles = backup.re.sub(r'  hash: "[^"\n]+"', '  hash: "REDACTED"', internal.read_text())
    assert after_roles == before_roles and source_env.read_bytes() == original_source
    for path in (target_env, grafana, internal):
        assert target["files_sha256"][str(path.relative_to(sandbox))] == backup.sha(path)


def test_restore_reconcile_target_gate_and_receipts_without_domain_writes(sandbox, monkeypatch):
    from scripts import release_environment

    env = sandbox / "environment.env"
    values = {name: "external_continuity_high_entropy_" + str(i)
              for i, name in enumerate(backup.CONTINUITY_KEYS)}
    env.write_text("".join(f"{key}={value}\n" for key, value in values.items()))
    owner = {"data_root": str(sandbox), "env_file": str(env), "env_sha256": backup.sha(env),
             "run_id": "target", "project": "docmind-release-lab-target",
             "restore_pending": True, "restore_completed": "epoch", "files_sha256": {},
             "compose_files": []}
    _target_continuity_files(owner, values)
    owner_path = sandbox / "owner.json"
    owner_path.write_bytes(backup.canonical(owner))
    (sandbox / "restore-receipt.json").write_bytes(backup.canonical({
        "epoch": "epoch", "target_run": "target", "source_manifest_sha256": "source-hash",
        "canonical_origins": {"issuer": "stable"},
    }))
    monkeypatch.setattr(backup, "load_owner", lambda _: owner)
    monkeypatch.setattr(backup, "canonical_origins", lambda _: {"issuer": "stable"})
    monkeypatch.setattr(backup, "inventory", lambda _: {"api": {"State": {"Running": True}}})
    with pytest.raises(backup.BackupError, match="running_application_writers"):
        backup.reconcile_restore(owner_path)
    assert not (sandbox / "restore-reconcile-intent.json").exists()
    monkeypatch.setattr(backup, "inventory", lambda _: {})
    commands, payloads = [], []
    monkeypatch.setattr(backup, "compose", lambda *args: commands.append(args) or b"")

    def run(argv, _owner, _values, **kw):
        source = argv[-1]
        compile(source, "<reconcile-fixed-program>", "exec")
        assert "INSERT INTO principals" not in source and "UPDATE principals" not in source
        assert "UPDATE users" not in source and "securityadmin" not in source
        assert "--no-deps" in argv and argv[argv.index("--pull") + 1] == "never"
        assert not any(value in " ".join(argv) for value in values.values())
        payloads.append(kw["input_text"])

    monkeypatch.setattr(release_environment, "_run", run)
    result = backup.reconcile_restore(owner_path)
    assert result["status"] == "infrastructure_reconciled_pending_acceptance"
    assert result["domain_identity_writes"] is False and owner["restore_pending"] is True
    assert len(payloads) == 3 and len(commands) == 1
    backup.reconcile_restore(owner_path)
    assert len(payloads) == 3 and len(commands) == 1


def test_restore_final_tcp_gate_excludes_unix_initialization_and_keeps_60_attempts(monkeypatch):
    calls = []
    ready_after = [3]

    def command(argv):
        calls.append(argv)
        assert argv[argv.index("-h") + 1] == "127.0.0.1"
        if len(calls) < ready_after[0]:
            raise backup.BackupError("tcp_not_final_yet_unix_socket_may_be_ready")
        return b"accepting connections"

    monkeypatch.setattr(backup, "command", command)
    monkeypatch.setattr(backup.time, "sleep", lambda _: None)
    backup.wait_postgres_final_tcp("owned-pg", "docmind_admin", "docmind")
    assert len(calls) == 3
    calls.clear()
    ready_after[0] = 61
    with pytest.raises(backup.BackupError, match="final_tcp_readiness_timeout"):
        backup.wait_postgres_final_tcp("owned-pg", "docmind_admin", "docmind")
    assert len(calls) == 60


def test_dependency_resume_exact_ids_health_then_api_ready_then_edge(monkeypatch):
    import copy

    names = ["postgres", "keycloak-postgres", "keycloak", "api", "frontend"]
    current = {name: {"Id": "owned-" + name, "State": {"Running": False, "Status": "exited",
                "ExitCode": 0, "Health": {"Status": "starting"}}} for name in names}
    current["migrate"] = {"Id": "owned-completed-migrate", "State": {
        "Running": False, "Status": "exited", "ExitCode": 0}}
    current["stopped-extra"] = {"Id": "owned-stopped-extra", "State": {
        "Running": False, "Status": "exited", "ExitCode": 0}}
    original = copy.deepcopy({name: current[name] for name in names})
    config = {"services": {name: {} for name in current}}
    config["services"]["keycloak"]["depends_on"] = {"keycloak-postgres": {
        "condition": "service_healthy"}}
    config["services"]["api"]["depends_on"] = {
        "postgres": {"condition": "service_healthy"},
        "keycloak": {"condition": "service_healthy"},
        "migrate": {"condition": "service_completed_successfully"},
    }
    config["services"]["frontend"]["depends_on"] = {"api": {"condition": "service_healthy"}}
    events = []

    def command(argv):
        container = next(c for c in current.values() if c["Id"] == argv[-1])
        if argv[1] == "start":
            events.append(container["Id"])
            container["State"].update({"Running": True, "Status": "running",
                                       "Health": {"Status": "healthy"}})
            return b"started"
        assert argv[1] == "inspect"
        return backup.canonical([container])

    monkeypatch.setattr(backup, "inventory", lambda _: current)
    monkeypatch.setattr(backup, "command", command)
    monkeypatch.setattr(backup, "wait_owned_api_ready", lambda _: events.append("api_json_ready"))
    result = backup.resume_owned_services({}, original, config)
    assert result["order"][-1] == "frontend"
    assert events.index("owned-postgres") < events.index("owned-api")
    assert events.index("owned-keycloak-postgres") < events.index("owned-keycloak")
    assert events.index("owned-keycloak") < events.index("owned-api")
    assert events.index("api_json_ready") < events.index("owned-frontend")
    assert "owned-completed-migrate" not in events and "owned-stopped-extra" not in events
    count = len(events)
    backup.resume_owned_services({}, original, config)
    assert events[count:] == ["api_json_ready"]  # Already-running IDs are never restarted.
    current["api"]["Id"] = "unexpected-replacement"
    with pytest.raises(backup.BackupError, match="original_owned_container_id_changed"):
        backup.resume_owned_services({}, original, config)


def test_transport_fixed_program_roundtrip_and_versioning(sandbox, monkeypatch):
    import sys
    import types

    if backup.os.name != "nt":
        # This transport double has no actual container; do not require root to assign UID 10001.
        monkeypatch.setattr(backup.os, "chown", lambda *_args: None)

    class Body(io.BytesIO):
        def iter_chunks(self, chunk_size):
            while block := self.read(chunk_size):
                yield block

    class FakeS3:
        def __init__(self, original=None):
            self.items = original or {}
            self.buckets = ["docmind-originals"] if original else []
            self.versioning = {}

        def get_bucket_versioning(self, **kw):
            return self.versioning

        def get_paginator(self, name):
            return self

        def paginate(self, **kw):
            return [{"Contents": [{"Key": k, "Size": len(v["bytes"])}
                                   for k, v in self.items.items()]}]

        def get_object(self, Key, **kw):
            value = self.items[Key]
            return {"Body": Body(value["bytes"]), **value["metadata"]}

        def get_object_tagging(self, Key, **kw):
            return {"TagSet": self.items[Key]["tags"]}

        def list_buckets(self):
            return {"Buckets": [{"Name": name} for name in self.buckets]}

        def create_bucket(self, Bucket):
            self.buckets.append(Bucket)

        def put_object(self, Key, Body, **kw):
            self.items[Key] = {"bytes": Body.read(), "metadata": {
                k: v for k, v in kw.items() if k not in {"Bucket", "Tagging"}}, "tags": []}

    original = {"../../logical-object-key": {
        "bytes": b"all original versions use separate keys", "tags": [{"Key": "a", "Value": "b"}],
        "metadata": {"ContentType": "text/plain", "Metadata": {"version": "one"}},
    }}
    source, target = FakeS3(original), FakeS3()
    owner = {"data_root": str(sandbox), "project_name": "docmind-release-lab-test",
             "run_id": "test", "env_file": str(sandbox / "environment.env")}
    Path(owner["env_file"]).write_text("DOCMIND_S3_BUCKET=docmind-originals\n")
    runtime = sandbox / "runtime/api"
    runtime.mkdir(parents=True)
    monkeypatch.setattr(backup, "compose", lambda *a: backup.canonical({"services": {"api": {
        "volumes": [{"type": "bind", "source": str(runtime), "target": "/opt/docmind/data"}],
    }}}))
    selected = [source]
    fake_boto = types.SimpleNamespace(client=lambda *a, **kw: selected[0])
    monkeypatch.setitem(sys.modules, "boto3", fake_boto)

    def local_transport(_owner, stage, marker, action):
        payload = {"directory": stage.name, "marker": marker, "action": action,
                   "access": "test_access", "secret": "test_secret", "bucket": "docmind-originals",
                   "region": "us-east-1", "max_file": backup.MAX_FILE,
                   "max_total": backup.MAX_TOTAL, "max_files": backup.MAX_FILES}
        program = backup.S3_TRANSPORT.replace(
            "Path('/opt/docmind/data')", f"Path({str(runtime)!r})")
        exec(compile(program, "<fixed-s3-transport-test>", "exec"),
             {"PAYLOAD_JSON": json.dumps(payload)})

    monkeypatch.setattr(backup, "run_s3_transport", local_transport)
    archive, scratch, staging = sandbox / "archive", sandbox / "scratch", sandbox / "stage"
    for path in (archive, scratch, staging):
        path.mkdir()
    (archive / "artifacts").mkdir()
    manifest = {"artifacts": [], "checkpoints": {}}
    backup.export_objects(owner, scratch, archive, manifest, b"k" * 32)
    assert manifest["objects"][0]["key"] == "../../logical-object-key"
    assert not list(scratch.iterdir())
    for item in manifest["artifacts"]:
        destination = staging / item["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        with (archive / item["encrypted_path"]).open("rb") as encrypted:
            with destination.open("xb") as plain:
                backup.decrypt_stream(encrypted, plain, b"k" * 32, item["path"].encode())
    selected[0] = target
    backup.restore_objects(owner, manifest, staging)
    assert not list(runtime.iterdir())
    assert target.items["../../logical-object-key"]["bytes"] == original[
        "../../logical-object-key"]["bytes"]
    assert target.items["../../logical-object-key"]["metadata"] == original[
        "../../logical-object-key"]["metadata"]
    source.versioning = {"Status": "Enabled"}
    selected[0] = source
    with pytest.raises(AssertionError):
        backup.export_objects(owner, scratch, archive, manifest, b"k" * 32)
    assert not list(runtime.iterdir())


@pytest.mark.parametrize("damage", ["traversal", "hash", "extra"])
def test_transport_staging_integrity_and_cleanup_boundary(sandbox, damage):
    stage = sandbox / ("s3-transport-" + "a" * 32)
    stage.mkdir()
    marker = {"directory": stage.name, "project": "docmind-release-lab-test"}
    (stage / "transport-owner.json").write_bytes(backup.canonical(marker))
    key = "../../logical-s3-key"
    filename = backup.hashlib.sha256(key.encode()).hexdigest() + ".bin"
    data = stage / filename
    data.write_bytes(b"original")
    item = {"key": key, "file": filename, "bytes": 8, "sha256": backup.sha(data)}
    if damage == "traversal":
        item["file"] = "../outside"
    elif damage == "hash":
        item["sha256"] = "0" * 64
    else:
        (stage / "unexpected.env").write_text("must remain")
    (stage / "index.json").write_bytes(backup.canonical({"objects": [item]}))
    with pytest.raises(backup.BackupError):
        backup.stage_index(stage, marker)
    if damage == "extra":
        with pytest.raises(backup.BackupError, match="cleanup_unexpected_file"):
            backup.clean_s3_stage(stage, marker)
        assert data.exists()
        assert (stage / "unexpected.env").read_text() == "must remain"
    else:
        backup.clean_s3_stage(stage, marker)
        assert not stage.exists()


def test_transport_uses_only_stdin_secrets_and_existing_internal_api_image(sandbox, monkeypatch):
    from scripts import release_environment

    env = sandbox / "environment.env"
    env.write_text("DOCMIND_S3_BUCKET=docmind-originals\nDOCMIND_S3_ROOT_ACCESS_KEY=test_access\n"
                   "DOCMIND_S3_ROOT_SECRET_KEY=secret_never_argv\n")
    owner = {"env_file": str(env), "project": "docmind-release-lab-test", "compose_files": []}
    captured = {}

    def run(argv, *a, **kw):
        captured.update({"argv": argv, **kw})

    monkeypatch.setattr(release_environment, "_run", run)
    stage = sandbox / ("s3-transport-" + "b" * 32)
    backup.run_s3_transport(owner, stage, {"directory": stage.name}, "export")
    argv, program = captured["argv"], captured["input_text"]
    assert argv[-4:] == ["api", "python", "-I", "-"]
    assert argv[argv.index("--pull") + 1] == "never" and "--no-deps" in argv
    assert not any("secret_never_argv" in entry or "test_access" in entry for entry in argv)
    assert "secret_never_argv" in program and "http://objects:9000" in program
    compile(program, "<stdin-program-syntax-test>", "exec")


def test_transport_rejects_noncanonical_runtime_bind(sandbox, monkeypatch):
    owner = {"data_root": str(sandbox)}
    monkeypatch.setattr(backup, "compose", lambda *a: backup.canonical({"services": {"api": {
        "volumes": [{"type": "bind", "source": str(sandbox / "wrong"),
                     "target": "/opt/docmind/data"}],
    }}}))
    with pytest.raises(backup.BackupError, match="exact_owned_api_runtime_bind"):
        backup.new_s3_stage(owner)


def test_restore_blocks_issuer_change_before_mutation(sandbox, monkeypatch):
    owner = {"data_root": str(sandbox), "run_id": "target"}
    monkeypatch.setattr(backup, "load_owner", lambda *a, **kw: owner)
    monkeypatch.setattr(backup, "inventory", lambda _: {})
    monkeypatch.setattr(backup, "read_key", lambda _: b"k" * 32)
    monkeypatch.setattr(backup, "verify_backup", lambda *a: {
        "source_run": "source", "canonical_origins": {"issuer": "old"}})
    monkeypatch.setattr(backup, "compatible_storage_images", lambda *a: None)
    monkeypatch.setattr(backup, "canonical_origins", lambda _: {"issuer": "changed"})
    with pytest.raises(backup.BackupError, match="preserve_canonical_origins_and_issuer"):
        backup.restore_backup(sandbox / "owner.json", sandbox / "archive", sandbox / "key")
    assert "restore_pending" not in owner


def test_acceptance_gate_requires_every_state_class_health_and_hash_evidence(sandbox, monkeypatch):
    owner = {"data_root": str(sandbox), "run_id": "target", "restore_pending": True,
              "restore_completed": "epoch"}
    receipt = {"epoch": "epoch", "source_manifest_sha256": "source-hash",
                "canonical_origins": {"issuer": "stable"}}
    (sandbox / "restore-receipt.json").write_bytes(backup.canonical(receipt))
    monkeypatch.setattr(backup, "load_owner", lambda *a, **kw: owner)
    monkeypatch.setattr(backup, "canonical_origins", lambda _: {"issuer": "stable"})
    report = {"epoch": "epoch", "target_run": "target",
              "source_manifest_sha256": "source-hash", "checks": {}}
    report_path = sandbox / "acceptance.json"
    report_path.write_bytes(backup.canonical(report))
    with pytest.raises(backup.BackupError, match="all_state_classes_and_application_health"):
        backup.accept_restore(sandbox / "owner.json", report_path)
    evidence = sandbox / "real-readback.txt"
    evidence.write_text("Synthetic format test only; this is not a real service acceptance.")
    check = {"status": "passed", "evidence_files": [{"path": str(evidence),
                                                      "sha256": backup.sha(evidence)}]}
    report["checks"] = {name: check for name in (*backup.STATE_CLASSES, "application_health")}
    report_path.write_bytes(backup.canonical(report))
    evidence.write_text("modified")
    with pytest.raises(backup.BackupError, match="evidence_hash_mismatch"):
        backup.accept_restore(sandbox / "owner.json", report_path)
    evidence.write_text("Synthetic format test only; this is not a real service acceptance.")
    result = backup.accept_restore(sandbox / "owner.json", report_path)
    assert result["status"] == "restore_accepted"
    assert owner["restore_pending"] is False
