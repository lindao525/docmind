"""Local telemetry settings fail closed and secret initialization never rotates keys."""

import pytest
from pydantic import ValidationError

from app.config import Settings
from scripts import init_observability_env
from scripts.init_observability_env import SECRET_FILES, prepare_values


def settings(**values):
    return Settings(_env_file=None, **values)


@pytest.mark.parametrize(
    "field",
    [
        "observability_log_max_bytes",
        "observability_log_backups",
        "observability_trace_sample_ratio",
        "observability_batch_queue_size",
        "observability_batch_size",
        "observability_batch_delay_ms",
        "observability_export_timeout_seconds",
        "observability_metric_interval_seconds",
        "observability_shutdown_timeout_seconds",
        "observability_ledger_snapshot_interval_seconds",
    ],
)
def test_numeric_settings_reject_boolean(field):
    with pytest.raises(ValidationError):
        settings(**{field: True})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_sampling_rejects_nonfinite_values(value):
    with pytest.raises(ValidationError):
        settings(observability_trace_sample_ratio=value)


@pytest.mark.parametrize(
    "endpoint",
    [
        "https://example.com",
        "http://127.0.0.1:14318/v1/traces",
        "http://user:secret@127.0.0.1:14318",
        "http://otel-collector:4318",
    ],
)
def test_external_or_ambiguous_endpoint_is_rejected(endpoint):
    with pytest.raises(ValidationError):
        settings(observability_otlp_endpoint=endpoint)


def test_enabled_pipeline_requires_independent_secrets():
    with pytest.raises(ValidationError):
        settings(observability_enabled=True)
    with pytest.raises(ValidationError):
        settings(
            observability_enabled=True,
            observability_ingest_token="a" * 48,
            observability_pseudonym_key="a" * 48,
        )
    configured = settings(
        observability_enabled=True,
        observability_ingest_token="a" * 48,
        observability_pseudonym_key="b" * 48,
    )
    assert configured.observability_ingest_token.get_secret_value() == "a" * 48
    assert "a" * 48 not in repr(configured)


@pytest.mark.parametrize(
    "values",
    [
        {"observability_batch_size": 513},
        {"observability_shutdown_timeout_seconds": 2},
        {"observability_metric_interval_seconds": 2},
        {"observability_log_dir": "C:/logs"},
    ],
)
def test_cross_limits_and_log_location(values):
    with pytest.raises(ValidationError):
        settings(**values)


def test_initializer_is_idempotent_and_credentials_are_independent():
    values = prepare_values({})
    assert values["DOCMIND_OBSERVABILITY_ENABLED"] == "true"
    assert len({values[key] for key in SECRET_FILES}) == len(SECRET_FILES)
    assert prepare_values(values) == {}
    assert all(len(values[key]) >= 32 for key in SECRET_FILES)


def test_initializer_preserves_existing_disabled_policy():
    values = prepare_values({"DOCMIND_OBSERVABILITY_ENABLED": "false"})
    assert "DOCMIND_OBSERVABILITY_ENABLED" not in values


@pytest.mark.parametrize("secret", [None, "", "short", "a" * 32 + "\n"])
def test_initializer_refuses_invalid_existing_secret(secret):
    with pytest.raises(RuntimeError):
        prepare_values({"DOCMIND_OBSERVABILITY_INGEST_TOKEN": secret})


def test_secret_files_have_exact_bytes_and_existing_credentials_are_preserved(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(init_observability_env, "ROOT", tmp_path)
    init_observability_env.main()
    original = (tmp_path / ".env").read_bytes()
    for filename in SECRET_FILES.values():
        secret = (tmp_path / "data" / "observability" / "secrets" / filename).read_bytes()
        assert len(secret) >= 32 and b"\r" not in secret and b"\n" not in secret
    private_path = tmp_path / "data" / "observability" / "secrets" / "otel-collector-token"
    private_original = private_path.read_bytes()
    assert len(private_original) >= 32 and b"\n" not in private_original
    assert b"DOCMIND_OBSERVABILITY_COLLECTOR_TOKEN" not in original
    init_observability_env.main()
    assert (tmp_path / ".env").read_bytes() == original
    assert private_path.read_bytes() == private_original


def test_existing_secret_file_mismatch_is_not_silently_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr(init_observability_env, "ROOT", tmp_path)
    directory = tmp_path / "data" / "observability" / "secrets"
    directory.mkdir(parents=True)
    destination = directory / "otel-ingest-token"
    destination.write_bytes(b"a" * 48)
    with pytest.raises(RuntimeError, match="disagree"):
        init_observability_env.main()
    assert destination.read_bytes() == b"a" * 48
    assert not (tmp_path / ".env").exists()


@pytest.mark.parametrize("host,port", [("127.0.0.1", 15432), ("postgres", 5432)])
def test_ledger_observer_url_allows_only_dedicated_local_identity(host, port):
    url = f"postgresql+psycopg://docmind_observer:{'z' * 48}@{host}:{port}/docmind"
    configured = settings(observability_ledger_database_url=url)
    assert configured.observability_ledger_database_url.get_secret_value() == url
    assert url not in repr(configured)


@pytest.mark.parametrize(
    "url",
    [
        f"postgresql+psycopg://docmind:{'z' * 48}@127.0.0.1:15432/docmind",
        f"postgresql+psycopg://docmind_observer:{'z' * 48}@remote.example:5432/docmind",
        f"postgresql+psycopg://docmind_observer:{'z' * 48}@postgres:5432/docmind?options=x",
        "postgresql+psycopg://docmind_observer:short@postgres:5432/docmind",
    ],
)
def test_ledger_observer_url_rejects_privileged_remote_and_ambiguous_connections(url):
    with pytest.raises(ValidationError):
        settings(observability_ledger_database_url=url)


def test_ledger_password_must_match_url_and_be_separate_from_sdk_credentials():
    url = f"postgresql+psycopg://docmind_observer:{'z' * 48}@postgres:5432/docmind"
    with pytest.raises(ValidationError):
        settings(observability_ledger_database_url=url, observability_ledger_password="y" * 48)
    with pytest.raises(ValidationError):
        settings(observability_ledger_database_url=url, observability_ingest_token="z" * 48)


def test_docker_sdk_targets_gateway_and_collector_requires_a_separate_secret():
    configured = settings(observability_otlp_endpoint="http://otel-privacy-gateway:4318")
    assert configured.observability_gateway_upstream == "http://otel-collector:4318"
    with pytest.raises(ValidationError):
        settings(observability_ingest_token="x" * 48, observability_collector_token="x" * 48)


@pytest.mark.parametrize(
    "upstream",
    ["https://remote.example", "http://otel-collector:4318/path", "http://127.0.0.1:4318"],
)
def test_gateway_upstream_is_fixed_and_cannot_become_a_forward_proxy(upstream):
    with pytest.raises(ValidationError):
        settings(observability_gateway_upstream=upstream)


def test_private_collector_credential_migrates_out_of_env_without_rotation(tmp_path, monkeypatch):
    monkeypatch.setattr(init_observability_env, "ROOT", tmp_path)
    directory = tmp_path / "data" / "observability" / "secrets"
    directory.mkdir(parents=True)
    private_path = directory / "otel-collector-token"
    private_path.write_bytes(b"Z" * 64)
    (tmp_path / ".env").write_bytes(
        b"# Preserve unrelated lines\r\nUNRELATED=value\r\n"
        b"DOCMIND_OBSERVABILITY_COLLECTOR_TOKEN=" + b"Z" * 64 + b"\r\n"
    )
    init_observability_env.main()
    assert private_path.read_bytes() == b"Z" * 64
    content = (tmp_path / ".env").read_bytes()
    assert content.startswith(b"# Preserve unrelated lines\r\nUNRELATED=value\r\n")
    assert b"DOCMIND_OBSERVABILITY_COLLECTOR_TOKEN" not in content


def test_collector_private_credential_cannot_be_populated_from_environment(monkeypatch):
    monkeypatch.setenv("DOCMIND_OBSERVABILITY_COLLECTOR_TOKEN", "Z" * 64)
    with pytest.raises(ValidationError):
        settings()
