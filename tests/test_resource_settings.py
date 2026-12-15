"""Validate safety budgets, isolated Redis dependencies and secret handling."""

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from app.config import Settings
from scripts.init_resource_env import prepare_values

NUMERIC_FIELDS = [
    name
    for name, field in Settings.model_fields.items()
    if (name.startswith("resource_") or name.startswith("answer_cache_"))
    and field.annotation in {int, float}
]


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch):
    for name in os.environ:
        if name.startswith("DOCMIND_"):
            monkeypatch.delenv(name)


def enabled_settings(**overrides):
    values = dict(
        resource_enabled=True,
        control_redis_url="redis://docmind_control:password@127.0.0.1:16380/0",
        resource_key_secret="r" * 32,
        answer_cache_enabled=True,
        answer_cache_redis_url="redis://docmind_cache:password@127.0.0.1:16381/0",
        answer_cache_secret="c" * 32,
    )
    values.update(overrides)
    return Settings(_env_file=None, **values)


def test_resource_defaults_disabled_and_example_matches_complete_policy():
    defaults = Settings(_env_file=None)
    assert not defaults.resource_enabled and not defaults.answer_cache_enabled
    assert defaults.control_redis_url is None and defaults.resource_key_secret is None
    assert defaults.answer_cache_redis_url is None and defaults.answer_cache_secret is None
    assert defaults.resource_local_max_requests == 8
    assert defaults.resource_model_global_capacity == 2
    assert defaults.answer_cache_ttl_seconds == 300
    values = {
        key.removeprefix("DOCMIND_").lower(): value
        for key, value in dotenv_values(
            Path(__file__).resolve().parents[1] / ".env.example"
        ).items()
        if key.startswith(("DOCMIND_RESOURCE_", "DOCMIND_ANSWER_CACHE_"))
    }
    assert set(values) == {
        name
        for name in Settings.model_fields
        if name.startswith(("resource_", "answer_cache_")) and getattr(defaults, name) is not None
    }
    actual = Settings(_env_file=None, **values)
    assert all(getattr(actual, key) == getattr(defaults, key) for key in values)


@pytest.mark.parametrize("name", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -float("inf")])
def test_resource_limits_reject_boolean_and_nonfinite_values(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


@pytest.mark.parametrize("name", NUMERIC_FIELDS)
@pytest.mark.parametrize("value", [-1, 10**16])
def test_resource_limits_have_safe_bounds(name, value):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: value})


@pytest.mark.parametrize("name", ["resource_heartbeat_seconds", "answer_cache_heartbeat_seconds"])
def test_heartbeat_requires_three_opportunities_before_lease_expiry(name):
    with pytest.raises(ValidationError, match="one third"):
        enabled_settings(**{name: 10})


@pytest.mark.parametrize(
    "override",
    [
        {"resource_key_secret": None},
        {"resource_key_secret": "x" * 31},
        {"control_redis_url": None},
        {"answer_cache_secret": None},
        {"answer_cache_secret": "x" * 31},
        {"answer_cache_redis_url": None},
        {"resource_enabled": False},
    ],
)
def test_enabled_features_require_dependencies(override):
    with pytest.raises(ValidationError):
        enabled_settings(**override)


@pytest.mark.parametrize("field", ["control_redis_url", "answer_cache_redis_url"])
@pytest.mark.parametrize(
    "url",
    [
        "redis://alice:private-secret@remote.example:6379/0",
        "redis://127.0.0.1:16380/0",
        "redis://alice:@localhost:16380/0",
        "redis://alice:private-secret@localhost:16380/1",
        "redis://alice:private-secret@localhost:99999/0",
        "redis://alice:private-secret@localhost:16380/0?x=1",
        "redis://alice:private-secret@localhost:16380/0#fragment",
        "redis://alice:private-secret@localhost:16380/%XX",
    ],
)
def test_invalid_redis_urls_fail_without_leaking_credentials(field, url):
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None, **{field: url})
    assert "private-secret" not in str(caught.value)
    assert url not in str(caught.value)


def test_separate_databases_or_credentials_cannot_disguise_one_redis_instance():
    with pytest.raises(ValidationError, match="separate Redis instances"):
        enabled_settings(answer_cache_redis_url="redis://other:secret@localhost:16380/0")


def test_tls_remote_and_container_urls_valid_and_secrets_redacted():
    settings = enabled_settings(
        control_redis_url="rediss://docmind_control:private-secret@control.example:6379/0",
        answer_cache_redis_url="redis://docmind_cache:private-secret@answer-cache:6379/0",
    )
    assert "private-secret" not in repr(settings)
    assert "r" * 32 not in repr(settings)
    assert not settings.stream_draft_enabled


def test_lua_integer_credit_products_stay_below_ieee754_exact_limit():
    # Hard upper bounds cover credit = burst * period_ms and all configured TTLs.
    settings = Settings(
        _env_file=None,
        resource_request_global_burst=1000000,
        resource_request_rate_period_seconds=86400,
    )
    assert (
        settings.resource_request_global_burst
        * settings.resource_request_rate_period_seconds
        * 1000
        < 2**53
    )


def test_init_generates_unique_secrets_and_preserves_every_existing_value():
    initial = prepare_values({})
    assert len(initial) == 6
    assert len({initial[key] for key in initial if not key.endswith("_URL")}) == 4
    assert all(len(value) >= 32 for value in initial.values())
    assert prepare_values(initial) == {}
    assert "DOCMIND_STREAM_DRAFT_ENABLED" not in initial
    assert "DOCMIND_RESOURCE_ENABLED" not in initial


@pytest.mark.parametrize(
    "values",
    [
        {"DOCMIND_CONTROL_REDIS_PASSWORD": ""},
        {"DOCMIND_ANSWER_CACHE_SECRET": "short"},
        {"DOCMIND_CONTROL_REDIS_URL": "redis://other:secret@127.0.0.1:16380/0"},
        {
            "DOCMIND_CONTROL_REDIS_URL": "redis://docmind_control:secret@127.0.0.1:16380/0",
            "DOCMIND_CONTROL_REDIS_PASSWORD": "different",
        },
    ],
)
def test_init_rejects_ambiguous_existing_values_without_rotating(values):
    before = dict(values)
    with pytest.raises(RuntimeError):
        prepare_values(values)
    assert before == values
