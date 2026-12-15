"""The CI runtime owns paths, credentials and exact cleanup; no dependency is started."""

import json
import os
from pathlib import Path

import pytest

from scripts import ci_environment as ci


def test_prepare_never_uses_main_environment_and_has_unique_loopback_ports(tmp_path):
    main_env = tmp_path / ".env"
    main_env.write_text("DOCMIND_POSTGRES_ADMIN_PASSWORD=main-secret\n", encoding="utf-8")
    first = ci.prepare("unit-first", "postgres", root=tmp_path)
    second = ci.prepare("unit-second", "control", root=tmp_path)
    manifest, values = ci.load_owned(Path(first["env_file"]))
    assert main_env.read_text(encoding="utf-8") == ("DOCMIND_POSTGRES_ADMIN_PASSWORD=main-secret\n")
    assert "main-secret" not in Path(first["env_file"]).read_text(encoding="utf-8")
    assert values["DOCMIND_MODEL_API_KEY"] == ci.MODEL_SENTINEL
    assert values["DOCMIND_MODEL_API_HOST"] == ci.MODEL_FIXTURE_HOST
    assert values["DOCMIND_DATABASE_URL"].split("@")[1].startswith("127.0.0.1:")
    assert not set(manifest["ports"].values()) & ci.FORBIDDEN_PORTS
    assert manifest["project"] != second["project"] != "docmind"
    assert manifest["services"] == ["postgres"]
    assert second["services"] == ["postgres", "resource-control", "answer-cache"]
    assert manifest["required_capabilities"] == ["postgres"]
    assert manifest["state"] == "prepared" and manifest["capability_verification"] == "not_run"
    assert "main-secret" not in json.dumps(manifest)
    assert ci.validate_manifest(Path(first["data_dir"]) / "owner.json")[0] == manifest
    assert "GRANT USAGE, CREATE ON SCHEMA public" in (
        Path(first["data_dir"]) / "postgres-init.sh"
    ).read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        ci.prepare("unit-first", "postgres", root=tmp_path)


@pytest.mark.parametrize("run_id", ["../main", "UPPER", "a/b", "", "x" * 41])
def test_prepare_rejects_path_escape_before_writing(tmp_path, run_id):
    with pytest.raises(ci.EnvironmentError, match="invalid_run_id"):
        ci.prepare(run_id, "postgres", root=tmp_path)
    assert not (tmp_path / "data").exists()


def test_local_windows_storage_requires_d_drive():
    if os.name == "nt":
        with pytest.raises(ci.EnvironmentError, match="must_be_on_d_drive"):
            ci._root(Path("C:/not-ci-storage"))
    else:
        assert ci._root(Path.cwd()) == Path.cwd().resolve()


def test_load_rejects_edited_env_and_unowned_main_project(tmp_path):
    manifest = ci.prepare("unit-integrity", "postgres", root=tmp_path)
    env_file = Path(manifest["env_file"])
    original = env_file.read_text(encoding="utf-8")
    env_file.write_text(original + "DOCMIND_MODEL_API_KEY=real-provider-key\n", encoding="utf-8")
    with pytest.raises(ci.EnvironmentError, match="integrity_mismatch"):
        ci.load_owned(env_file)
    env_file.write_text(original, encoding="utf-8", newline="\n")
    manifest["project"] = "docmind"
    ci._save(manifest)
    with pytest.raises(ci.EnvironmentError, match="ownership_mismatch"):
        ci.down(env_file)


def test_logs_redact_both_credentials_and_dsn_passwords():
    secret = "temporary-password-value"
    source = f"POSTGRES_PASSWORD={secret} postgresql://docmind:{secret}@127.0.0.1/db"
    result = ci.redact(source, {"DOCMIND_POSTGRES_ADMIN_PASSWORD": secret})
    assert secret not in result
    assert "[REDACTED]" in result
    assert "unknown-secret" not in ci.redact("redis://name:unknown-secret@localhost:1", {})


def test_down_checks_every_resource_and_only_targets_owned_project(tmp_path, monkeypatch):
    manifest = ci.prepare("unit-cleanup", "postgres", root=tmp_path)
    commands = []

    def process(command, supplied, values, **kwargs):
        assert supplied["project"] == "docmind-ci-unit-cleanup"
        commands.append(command)
        if command[1:3] == ["ps", "-aq"]:
            return "container-id\n"
        if command[1:3] == ["network", "ls"]:
            return "network-id\n"
        if "inspect" in command:
            labels = {
                "docmind.ci.owner": ci.OWNER,
                "docmind.ci.run": "unit-cleanup",
                "com.docker.compose.project": manifest["project"],
            }
            return json.dumps([{"Config": {"Labels": labels}, "Labels": labels}])
        return ""

    monkeypatch.setattr(ci, "_process", process)
    result = ci.down(Path(manifest["env_file"]))
    assert result["state"] == "down"
    cleanup = commands[-1]
    assert cleanup == ci.compose_command(manifest, "down", "--timeout", "20")
    assert "prune" not in " ".join(" ".join(command) for command in commands)
    assert Path(manifest["env_file"]).exists()
    assert (Path(manifest["data_dir"]) / "owner.json").exists()

    def unowned(command, *args, **kwargs):
        if command[1:3] == ["ps", "-aq"]:
            return "unowned-container\n"
        assert command[1:3] == ["container", "inspect"]
        return json.dumps([{"Config": {"Labels": {}}}])

    monkeypatch.setattr(ci, "_process", unowned)
    with pytest.raises(ci.EnvironmentError, match="refusing_unowned"):
        ci.down(Path(manifest["env_file"]))


def test_compose_contract_pins_images_and_never_mounts_main_data():
    source = (ci.ROOT / "deploy/ci/compose.yaml").read_text(encoding="utf-8")
    assert "container_name:" not in source
    assert "./data" not in source and "postgres_data:" not in source
    assert "--privileged" not in source
    for line in source.splitlines():
        if "image:" in line:
            assert "@sha256:" in line and len(line.rsplit(":", 1)[1]) == 64
        if "ports:" in line:
            assert "127.0.0.1:" in line
    assert set(ci.PROFILES) == {"postgres", "storage", "retrieval", "control", "oidc"}


def test_capability_union_is_explicit_complete_and_run_owns_tls(tmp_path):
    from cryptography import x509
    from cryptography.x509.oid import NameOID

    config = tmp_path / "deploy/opensearch/opensearch.yml"
    config.parent.mkdir(parents=True)
    config.write_text(
        (ci.ROOT / "deploy/opensearch/opensearch.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    manifest = ci.prepare(
        "unit-union", capabilities=",".join(ci.CAPABILITY_SERVICES), root=tmp_path
    )
    checked, values = ci.load_owned(Path(manifest["env_file"]))
    assert checked["services"] == [
        "postgres",
        "objects",
        "qdrant",
        "opensearch",
        "resource-control",
        "answer-cache",
        "keycloak-postgres",
        "keycloak",
    ]
    assert checked["capabilities"] == list(ci.CAPABILITY_SERVICES)
    assert checked["memory_limit_mib"] == 5632
    assert sum(ci.SERVICE_MEMORY_MIB[s] for s in ci.PROFILES["retrieval"]) == 3584
    cert = x509.load_pem_x509_certificate(Path(values["DOCMIND_OPENSEARCH_CA_FILE"]).read_bytes())
    assert cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == (
        "DocMind isolated CI CA"
    )
    assert not (Path(manifest["data_dir"]) / "opensearch/certs/ca-key.pem").exists()
    assert ci.MODEL_FIXTURE_HOST in Path(manifest["env_file"]).read_text(encoding="utf-8")
    capabilities, services = ci.capability_closure("qdrant,redis_cache")
    assert capabilities == ["postgres", "qdrant", "redis_cache"]
    assert services == ["postgres", "qdrant", "answer-cache"]
    with pytest.raises(ci.EnvironmentError, match="unknown_or_empty"):
        ci.prepare("unit-unknown", capabilities="postgres,unknown", root=tmp_path)


def test_up_explicitly_selects_minimal_services_instead_of_entire_profile(tmp_path, monkeypatch):
    manifest = ci.prepare("unit-minimal", capabilities="qdrant", root=tmp_path)
    commands = []

    def process(command, *args, **kwargs):
        commands.append(command)
        return ""

    monkeypatch.setattr(ci, "_process", process)
    result = ci.up(Path(manifest["env_file"]))
    assert commands[-1][-2:] == ["postgres", "qdrant"]
    assert "objects" not in commands[-1] and "opensearch" not in commands[-1]
    assert result["state"] == "running"
    assert result["capability_verification"] == "not_run"


def test_command_environment_cannot_override_ci_file(tmp_path, monkeypatch):
    manifest = ci.prepare("unit-ambient", "postgres", root=tmp_path)
    _, values = ci.load_owned(Path(manifest["env_file"]))
    monkeypatch.setenv("DOCMIND_POSTGRES_ADMIN_PASSWORD", "main-secret")
    monkeypatch.setenv("COMPOSE_FILE", str(ci.ROOT / "compose.yaml"))
    monkeypatch.setenv("CI_PROJECT", "docmind")

    def run(command, **kwargs):
        assert not any(key.startswith(("DOCMIND_", "CI_", "COMPOSE_")) for key in kwargs["env"])
        assert kwargs["cwd"] == manifest["data_dir"]
        assert kwargs["capture_output"] is True

        class Result:
            returncode, stdout, stderr = 0, "", ""

        return Result()

    monkeypatch.setattr(ci.subprocess, "run", run)
    ci._process(ci.compose_command(manifest, "config", "--quiet"), manifest, values)


def test_model_fixture_passes_settings_and_profile_without_network(tmp_path):
    from app.config import Settings
    from app.embeddings.dashscope import make_profile

    manifest = ci.prepare("unit-model-shape", "storage", root=tmp_path)
    _, values = ci.load_owned(Path(manifest["env_file"]))
    settings = Settings(
        _env_file=None,
        **{
            key.removeprefix("DOCMIND_").lower(): value
            for key, value in values.items()
            if key.startswith("DOCMIND_")
        },
    )
    profile = make_profile(settings.model_api_host, settings.embedding_dimensions)
    assert profile.deployment == "ci-fixture.cn-beijing.maas.aliyuncs.com"
    assert settings.model_api_key.get_secret_value() == ci.MODEL_SENTINEL
    assert settings.storage_enabled is True
    assert settings.vector_enabled is False and settings.keyword_enabled is False
    assert settings.generation_enabled is False and settings.ingestion_enabled is False


def test_ci_disk_watermarks_keep_protection_and_five_gib_reserve(tmp_path, monkeypatch):
    from types import SimpleNamespace

    config = tmp_path / "deploy/opensearch/opensearch.yml"
    config.parent.mkdir(parents=True)
    config.write_text(
        (ci.ROOT / "deploy/opensearch/opensearch.yml").read_text(encoding="utf-8"), encoding="utf-8"
    )
    manifest = ci.prepare("unit-disk-reserve", "retrieval", root=tmp_path)
    rendered = (Path(manifest["data_dir"]) / "opensearch/opensearch.yml").read_text(
        encoding="utf-8"
    )
    assert ci.CI_DISK_WATERMARKS == {"low": "8gb", "high": "6gb", "flood_stage": "5gb"}
    assert "cluster.routing.allocation.disk.threshold_enabled: true" in rendered
    for key, value in ci.CI_DISK_WATERMARKS.items():
        assert f"cluster.routing.allocation.disk.watermark.{key}: {value}" in rendered
    assert ci.MIN_FREE_DISK_BYTES == 5 * 1024**3
    monkeypatch.setattr(ci.shutil, "disk_usage", lambda path: SimpleNamespace(free=5 * 1024**3 - 1))
    with pytest.raises(ci.EnvironmentError, match="at_least_5_gib"):
        ci._check_disk_capacity(tmp_path)
    monkeypatch.setattr(ci.shutil, "disk_usage", lambda path: SimpleNamespace(free=5 * 1024**3))
    ci._check_disk_capacity(tmp_path)
