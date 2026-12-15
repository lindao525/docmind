"""The maintenance consumer can start without paid-model or broker credentials."""

import pytest
from pydantic import ValidationError

from app.config import Settings


def maintenance_settings(**overrides):
    values = {
        "maintenance_enabled": True,
        "database_url": "postgresql+psycopg://docmind:test@postgres:5432/docmind",
        "qdrant_api_key": "test-qdrant",
        "opensearch_password": "test-opensearch",
    }
    return Settings(_env_file=None, **(values | overrides))


def test_minimal_maintenance_settings_do_not_require_broker_model_or_object_store():
    settings = maintenance_settings()
    assert settings.maintenance_enabled
    assert not settings.storage_enabled
    assert not settings.ingestion_enabled
    assert settings.redis_url is None
    assert settings.model_api_key is None
    assert settings.s3_secret_key is None


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("maintenance_poll_seconds", 0),
        ("maintenance_poll_seconds", float("nan")),
        ("maintenance_poll_seconds", float("inf")),
        ("maintenance_lease_seconds", 29),
        ("maintenance_lease_seconds", 3601),
        ("maintenance_max_attempts", 0),
        ("maintenance_max_attempts", 11),
        ("maintenance_retry_base_seconds", float("inf")),
        ("maintenance_retry_max_seconds", float("nan")),
        ("maintenance_scan_max_points", 0),
        ("maintenance_scan_max_points", 100001),
    ],
)
def test_maintenance_settings_bound_resource_and_retry_policy(name, value):
    with pytest.raises(ValidationError):
        maintenance_settings(**{name: value})


def test_maintenance_settings_reject_inverted_backoff():
    with pytest.raises(ValidationError, match="Maintenance retry maximum"):
        maintenance_settings(maintenance_retry_base_seconds=30, maintenance_retry_max_seconds=20)


@pytest.mark.parametrize("missing", ["database_url", "qdrant_api_key", "opensearch_password"])
def test_maintenance_settings_require_only_direct_service_credentials(missing):
    with pytest.raises(ValidationError, match="Maintenance requires"):
        maintenance_settings(**{missing: None})


def test_maintenance_settings_reject_other_database_drivers_without_leaking_dsn():
    private_dsn = "sqlite:///do-not-print-this-secret.db"
    with pytest.raises(ValidationError) as raised:
        maintenance_settings(database_url=private_dsn)
    assert private_dsn not in str(raised.value)


def test_maintenance_settings_reject_blank_service_secrets():
    with pytest.raises(ValidationError, match="Maintenance requires"):
        maintenance_settings(qdrant_api_key=" ", opensearch_password=" ")
