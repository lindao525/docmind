"""Small isolated contracts: no Docker or network and no real credentials."""

import hashlib
import hmac
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from redis.exceptions import AuthenticationError

from scripts import verify_release_lab as lab


def test_fixed_program_compiles_and_has_no_model_or_job_send():
    compile(lab.SERVICE_PROGRAM, "lesson28-fixed-one-shot", "exec")
    for forbidden in (
        "/embeddings",
        "/answers",
        "send_task",
        "apply_async",
        "celery.send",
        "INSERT INTO ingestion_jobs",
        "INSERT INTO ingestion_outbox",
    ):
        assert forbidden not in lab.SERVICE_PROGRAM
    assert "SET TRANSACTION READ ONLY" in lab.SERVICE_PROGRAM
    assert "if seed: r.set" in lab.SERVICE_PROGRAM
    assert "nx=True" in lab.SERVICE_PROGRAM
    assert "r.getrange(name,0,-1)" in lab.SERVICE_PROGRAM
    assert "synthetic-storage-fixture-not-provider" in lab.SERVICE_PROGRAM


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/api/v1/answers"),
        ("POST", "/api/v1/ingestion-jobs"),
        ("POST", "/api/v1/documents/123/indexes"),
        ("POST", "/api/v1/knowledge-bases"),
        ("GET", "https://example.test/api/v1/documents"),
        ("DELETE", "/api/v1/documents/123"),
    ],
)
def test_public_api_rejects_unsafe_paths_before_network(method, path):
    api = lab.PublicAPI.__new__(lab.PublicAPI)
    api.origin = "http://127.0.0.1:28000"
    api.headers = {"Authorization": "Bearer synthetic-test-token"}
    api.client = Mock()
    with pytest.raises(lab.release.ReleaseError):
        api.request(method, path)
    api.client.request.assert_not_called()


def test_container_secret_payload_is_stdin_only(monkeypatch, tmp_path):
    root = tmp_path / "lesson28" / "synthetic"
    root.mkdir(parents=True)
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    seen = {}

    def fixed_container(owner, values, program, payload):
        seen.update(program=program, payload=payload)
        result = root / "runtime/api" / payload["_result_name"]
        result.parent.mkdir(parents=True)
        result.write_text('{"fixture": "ok"}', encoding="utf-8")

    monkeypatch.setattr(lab.release, "_container_python", fixed_container)
    result = lab.service_proof(
        {"data_root": str(root)},
        {"DOCMIND_POSTGRES_ADMIN_PASSWORD": "synthetic-secret"},
        {"id": "synthetic-id"},
        {},
        "a" * 32,
        seed=False,
    )
    assert result == {"fixture": "ok"}
    assert seen["program"] == lab.SERVICE_PROGRAM
    assert "synthetic-secret" not in seen["program"]
    assert seen["payload"]["DOCMIND_POSTGRES_ADMIN_PASSWORD"] == "synthetic-secret"
    assert seen["payload"]["_seed"] is False


@pytest.mark.parametrize("native_key", [False, True])
def test_source_owned_realm_required_and_hash_checked(monkeypatch, tmp_path, native_key):
    path = tmp_path / "keycloak/realm/docmind-realm.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps(
            {
                "users": [
                    {
                        "id": "source-subject",
                        "username": "source-user",
                        "credentials": [
                            {
                                "type": "password",
                                "temporary": False,
                                "value": "synthetic-source-password",
                            }
                        ],
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    owner = {
        "data_root": str(tmp_path),
        "lab_identity": {"subject": "source-subject"},
        "files_sha256": {
            str(path.relative_to(tmp_path))
            if native_key
            else "keycloak/realm/docmind-realm.json": lab.digest(path.read_bytes())
        },
    }
    assert lab.credentials(owner) == ("source-user", "synthetic-source-password")
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(lab.release.ReleaseError, match="realm_import_hash"):
        lab.credentials(owner)


def test_verify_uses_source_identity_and_does_not_repair(monkeypatch, tmp_path):
    source_owner, target_owner = tmp_path / "source-owner.json", tmp_path / "target-owner.json"
    identity = {
        "subject": "source-subject",
        "principal": "source-principal",
        "organization": "source-org",
        "knowledge_base": "source-kb",
    }
    source_manifest = {"run_id": "source", "project": "source-project", "lab_identity": identity}
    target_manifest = {
        "run_id": "target",
        "project": "target-project",
        "data_root": str(tmp_path),
        "lab_identity": {"subject": "fresh-target-subject"},
    }
    values = {"DOCMIND_PUBLIC_ORIGIN": "http://127.0.0.1:28000"}
    source_app = {
        "document": {"id": "doc"},
        "chunk_set": {"id": "chunk"},
        "original_sha256": "a",
        "source_sha256": "b",
        "chunks_sha256": "c",
        "chunk_count": 1,
        "session_principal": "source-principal",
        "organization_count": 2,
        "identity": identity,
        "trace_id": "a" * 32,
        "tenant_negative_http": 403,
        "unauthenticated_original_http": 401,
    }
    source = {
        "schema": lab.SCHEMA,
        "status": "passed",
        "operation": "seed",
        "source_run": "source",
        "source_project": "source-project",
        "source_owner": str(source_owner.resolve()),
        "identity": identity,
        "public_origin": values["DOCMIND_PUBLIC_ORIGIN"],
        "application": source_app,
        "fixture": {},
        "services": {},
        "metric_time": 123.0,
        "observability_files": [],
    }
    source_evidence = tmp_path / "seed.json"
    source_evidence.write_text(json.dumps(source), encoding="utf-8")
    (tmp_path / "restore-receipt.json").write_text(
        json.dumps({"epoch": "epoch", "source_manifest_sha256": "manifest-hash"}), encoding="utf-8"
    )
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    monkeypatch.setattr(
        lab,
        "load_lab",
        lambda path, **kw: (source_manifest if path == source_owner else target_manifest, values),
    )
    monkeypatch.setattr(lab, "topology", lambda *args: {"service_count": 21})
    public = Mock()
    factory = Mock(return_value=public)
    monkeypatch.setattr(lab, "PublicAPI", factory)
    monkeypatch.setattr(lab, "api_proof", lambda *args: source_app)
    services = {key: {} for key in (*lab.STATE_CLASSES, "answer_cache")}
    probe = Mock(return_value=services)
    monkeypatch.setattr(lab, "service_proof", probe)
    monkeypatch.setattr(lab, "observability_files", lambda *args, **kw: [])
    monkeypatch.setattr(
        lab.release, "_save", Mock(side_effect=AssertionError("must not modify owner"))
    )
    result = lab.verify(
        target_owner,
        source_evidence,
        identity_owner=source_owner,
        evidence_dir=tmp_path / "evidence",
    )
    factory.assert_called_once_with(values, identity, source_manifest)
    assert probe.call_args.kwargs["seed"] is False
    assert probe.call_args.kwargs["metric_time"] == 123.0
    report = json.loads(Path(result["evidence"]["path"]).read_text(encoding="utf-8"))
    assert report["status"] == "passed"
    assert set(report["checks"]) == set(lab.STATE_CLASSES)
    for check in report["checks"].values():
        assert check["status"] == "passed"
        assert all(
            lab.digest(Path(item["path"]).read_bytes()) == item["sha256"]
            for item in check["evidence_files"]
        )


def test_contained_refuses_traversal(tmp_path):
    with pytest.raises(lab.release.ReleaseError, match="outside_owned"):
        lab.contained(tmp_path / "elsewhere", tmp_path / "owned")


def test_lab_rejects_unowned_or_noncanonical_scope(monkeypatch, tmp_path):
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    monkeypatch.setattr(
        lab.release,
        "load_owned",
        lambda path: (
            {
                "mode": "lab",
                "topology": lab.release.LAB_TOPOLOGY,
                "ports": {"DOCMIND_LAB_PORT": 29000},
            },
            {},
        ),
    )
    with pytest.raises(lab.release.ReleaseError, match="28000"):
        lab.load_lab(tmp_path / "owner.json")


@pytest.mark.parametrize("include_migrate", [False, True])
def test_topology_proves_21_components_and_20_runtime_services(
    monkeypatch, tmp_path, include_migrate
):
    rows = [
        {"Service": name, "State": "running", "Health": "healthy", "ExitCode": 0}
        for name in lab.release.SERVICES
        if name != "migrate"
    ]
    if include_migrate:
        rows.append({"Service": "migrate", "State": "exited", "Health": "", "ExitCode": 0})
    monkeypatch.setattr(lab.release, "check", lambda path: None)
    monkeypatch.setattr(lab.release, "_run", lambda *args: json.dumps(rows))
    owner = {
        "data_root": str(tmp_path),
        "project": "owned-test",
        "env_file": "unused",
        "compose_files": ["unused"],
    }
    proof = lab.topology(owner, {"DOCMIND_PUBLIC_ORIGIN": "http://127.0.0.1:28000"})
    assert proof["configured_component_count"] == 21
    assert proof["running_service_count"] == 20
    assert "exact alembic0014" in proof["migration_execution"]


def test_seed_resumes_original_receipt_without_another_upload(monkeypatch, tmp_path):
    owner_path = tmp_path / "owner.json"
    directory = tmp_path / "evidence-seed"
    directory.mkdir()
    fixture_id = "c50e124d-1f25-46cc-ac03-f4e6cc736eef"
    fixture = {
        "id": fixture_id,
        "fee_id": "248f7d8d-30c3-461c-bfa9-b7d080357b10",
        "month": "2026-10",
        "collection": "docmind_l28_" + fixture_id.replace("-", ""),
        "index": "docmind_l28_" + fixture_id.replace("-", ""),
        "marker": lab.SYNTHETIC + "; fixture=" + fixture_id,
    }
    (directory / "seed-intent.json").write_text(
        json.dumps(
            {
                "schema": lab.SCHEMA,
                "status": "in_progress",
                "source_run": "source",
                "source_owner": str(owner_path.resolve()),
                "fixture": fixture,
            }
        ),
        encoding="utf-8",
    )
    raw = (
        "# Fictional lesson28 recovery procedure\n\n"
        + fixture["marker"]
        + "\n\nSynthetic policy: preserve immutable originals and tenant scope.\n"
    ).encode()
    document = {"id": "existing-document", "sha256": lab.digest(raw)}
    (directory / "document-created.json").write_text(json.dumps(document), encoding="utf-8")
    identity = {
        "subject": "subject",
        "principal": "principal",
        "organization": "organization",
        "knowledge_base": "knowledge-base",
    }
    manifest = {"run_id": "source", "project": "owned-source", "lab_identity": identity}
    values = {
        "DOCMIND_PUBLIC_ORIGIN": "http://127.0.0.1:28000",
        "DOCMIND_OIDC_ISSUER": "http://127.0.0.1:28000/realms/docmind",
    }
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    monkeypatch.setattr(lab, "load_lab", lambda path: (manifest, values))
    monkeypatch.setattr(lab, "topology", lambda *args: {})
    api = Mock()

    def api_response(method, path, **kwargs):
        response = Mock()
        if path == "/api/v1/access/session":
            response.json.return_value = {
                "principal_id": "principal",
                "organizations": [{"id": "organization", "role": "admin"}],
            }
        elif path == "/api/v1/access/context":
            response.json.return_value = {
                "organization_id": "organization",
                "knowledge_base_id": "knowledge-base",
            }
        else:
            response.json.return_value = {"chunk_set": {"id": "existing-chunks"}}
        return response

    api.request.side_effect = api_response
    monkeypatch.setattr(lab, "PublicAPI", lambda *args: api)
    monkeypatch.setattr(lab, "api_proof", lambda *args: {"trace_id": "a" * 32})
    service = Mock(return_value={"observability": {"prometheus": {"historical_time": 1.0}}})
    monkeypatch.setattr(lab, "service_proof", service)
    monkeypatch.setattr(lab, "observability_files", lambda *args: [])
    result = lab.seed(owner_path, directory)
    assert result["status"] == "passed"
    assert service.call_args.args[2]["id"] == fixture_id
    assert not any(
        call.args == ("POST", "/api/v1/documents") for call in api.request.call_args_list
    )
    assert (directory / "seed.json").exists()


def test_cache_recovery_requires_explicit_hash_bound_human_decision(monkeypatch, tmp_path):
    path = tmp_path / "approved-decision.json"
    decision = {
        "schema": "docmind-lesson28-answer-cache-recovery-decision-v1",
        "source": "Explicit human reply in this task",
        "user_answer": "保留易失缓存，验证安全冷启动",
        "policy": lab.CACHE_RECOVERY_POLICY,
        "original_failed_attempt_retained": True,
        "new_cache_body_persistence_authorized": False,
        "backup_manifest_modified": False,
        "required_checks": [
            "Original cache fixture absent after fresh restore",
            "Redis healthy with configured scoped identity",
            "Wrong authentication rejected",
            "Trusted cache cold miss without a model call",
            "Tenant and source authorization boundaries preserved",
        ],
    }
    path.write_bytes(lab.canonical(decision))
    approved_sha = lab.digest(path.read_bytes())
    monkeypatch.setattr(lab, "contained", lambda path, parent=None: path)
    assert (
        lab.cache_recovery_decision(path, approved_sha)["evidence_file"]["sha256"] == approved_sha
    )
    decision["new_cache_body_persistence_authorized"] = True
    path.write_bytes(lab.canonical(decision))
    with pytest.raises(lab.release.ReleaseError, match="decision_hash_mismatch"):
        lab.cache_recovery_decision(path, approved_sha)
    with pytest.raises(lab.release.ReleaseError, match="decision_policy_mismatch"):
        lab.cache_recovery_decision(path, lab.digest(path.read_bytes()))


def test_ephemeral_cache_real_storage_cold_read_never_writes_or_relaxes_durable_state():
    fixture = {"id": "c50e124d-1f25-46cc-ac03-f4e6cc736eef", "marker": "synthetic"}
    body = lab.canonical(
        {"synthetic": True, "marker": fixture["marker"], "fixture_id": fixture["id"]}
    )
    observed = []
    durable_present = True

    class ReadOnlyRedis:
        def __init__(self, *, host, username, password, **kwargs):
            self.host, self.password = host, password

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def ping(self):
            if self.password.startswith("invalid-l28-"):
                raise AuthenticationError("synthetic denied authentication")
            observed.append((self.host, "ping"))
            return True

        def get(self, key):
            return body if durable_present else None

        def getrange(self, key, start, end):
            observed.append((self.host, "getrange", key))
            return b""

        def exists(self, key):
            return False if self.host == "answer-cache" else durable_present

        def pttl(self, key):
            return -2 if self.host == "answer-cache" else -1

        def set(self, *args, **kwargs):
            raise AssertionError("read-only probe wrote cache")

    policy = {
        "policy": lab.CACHE_RECOVERY_POLICY,
        "runtime_config": {"appendonly": "no", "save": ""},
    }
    values = {
        "_answer_cache_policy": policy,
        "_identity": {
            "organization": "owned-org",
            "principal": "owned-principal",
            "knowledge_base": "owned-kb",
        },
        "DOCMIND_REDIS_PASSWORD": "synthetic-broker",
        "DOCMIND_CONTROL_REDIS_PASSWORD": "synthetic-control",
        "DOCMIND_ANSWER_CACHE_REDIS_PASSWORD": "synthetic-cache",
        "DOCMIND_ANSWER_CACHE_SECRET": "synthetic-cache-secret-at-least-thirty-two-bytes",
    }
    import sys

    code = (
        "for host,user,password,key,prefix in "
        + lab.SERVICE_PROGRAM.split("for host,user,password,key,prefix in ", 1)[1].split(
            "trace=v['_trace'];observ={}", 1
        )[0]
    )
    compile(code, "isolated-read-only-cache-policy", "exec")
    namespace = {
        "v": values,
        "f": fixture,
        "seed": False,
        "out": {},
        "sys": sys,
        "Redis": ReadOnlyRedis,
        "AuthenticationError": AuthenticationError,
        "SimpleNamespace": SimpleNamespace,
        "hashlib": hashlib,
        "hmac": hmac,
        "canon": lab.canonical,
        "sha": lab.digest,
        "need": lambda condition, reason: lab.require(condition, reason),
    }
    exec(code, namespace)
    cache = namespace["out"]["answer_cache"]
    assert cache["production_storage_class"] == "RedisAnswerStorage"
    assert cache["raw_storage_fixture_absent"] and cache["production_storage_cold_miss"]
    assert cache["wrong_authentication_rejected"] and cache["cache_write_operations"] == 0
    assert any("dmc:docmind_answer_v1:" in row[2] for row in observed if len(row) == 3)
    durable_present = False
    with pytest.raises(lab.release.ReleaseError, match="redis_redis_fixture_missing"):
        exec(code, namespace)
