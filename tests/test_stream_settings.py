"""Reject invalid SSE resource budgets before an application can start."""

import os
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic import ValidationError

from app.config import Settings

LIMITS = {
    "stream_total_timeout_seconds": (1, 600),
    "stream_first_content_timeout_seconds": (0.1, 120),
    "stream_heartbeat_seconds": (0.1, 30),
    "stream_send_timeout_seconds": (0.1, 60),
    "stream_slow_consumer_seconds": (0.1, 60),
    "stream_queue_events": (1, 256),
    "stream_queue_bytes": (1024, 32 * 1024 * 1024),
    "stream_max_event_bytes": (1024, 8 * 1024 * 1024),
    "stream_shutdown_timeout_seconds": (1, 180),
    "stream_max_events": (3, 100000),
    "stream_max_total_bytes": (4096, 64 * 1024 * 1024),
    "stream_provider_max_bytes": (4096, 64 * 1024 * 1024),
    "stream_provider_max_events": (1, 100000),
    "stream_provider_max_line_bytes": (1024, 8 * 1024 * 1024),
}


@pytest.fixture(autouse=True)
def isolated_settings_environment(monkeypatch):
    for name in os.environ:
        if name.startswith("DOCMIND_"):
            monkeypatch.delenv(name)


def test_stream_defaults_bound_memory_lifetime_and_leave_drafts_opt_in():
    settings = Settings(_env_file=None)
    assert settings.stream_draft_enabled is False
    assert settings.stream_total_timeout_seconds == 180
    assert settings.stream_first_content_timeout_seconds == 20
    assert settings.stream_heartbeat_seconds == 5
    assert settings.stream_queue_events == 32
    assert settings.stream_queue_bytes == 2 * 1024 * 1024
    assert settings.stream_max_event_bytes == 1024 * 1024
    assert settings.stream_max_total_bytes == 16 * 1024 * 1024
    assert settings.stream_provider_max_bytes == 4 * 1024 * 1024
    assert settings.stream_provider_max_events == 8192
    assert settings.stream_provider_max_line_bytes == 256 * 1024
    assert "stream_max_parallel" not in Settings.model_fields


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("invalid", [True, False, float("nan"), float("inf"), -float("inf")])
def test_stream_resource_limits_reject_boolean_or_nonfinite_values(name, invalid):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: invalid})


@pytest.mark.parametrize("name", LIMITS)
@pytest.mark.parametrize("side", ["below", "above"])
def test_stream_resource_limits_have_hard_lower_and_upper_bounds(name, side):
    low, high = LIMITS[name]
    invalid = low / 2 if side == "below" else high + 1
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: invalid})


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {"stream_total_timeout_seconds": 10, "stream_first_content_timeout_seconds": 11},
            "first content timeout",
        ),
        (
            {
                "stream_total_timeout_seconds": 10,
                "stream_first_content_timeout_seconds": 10,
                "stream_heartbeat_seconds": 10,
            },
            "heartbeat",
        ),
        ({"stream_queue_bytes": 1024}, "max_event <= queue <= max_total"),
        ({"stream_max_total_bytes": 4096}, "max_event <= queue <= max_total"),
        ({"stream_provider_max_bytes": 4096}, "provider line limit"),
    ],
)
def test_stream_settings_reject_inconsistent_lifetime_and_memory_budgets(overrides, message):
    with pytest.raises(ValidationError, match=message):
        Settings(_env_file=None, **overrides)


def test_minimum_stream_policy_is_valid_without_provider_or_storage_credentials():
    settings = Settings(
        _env_file=None,
        stream_total_timeout_seconds=1,
        stream_first_content_timeout_seconds=1,
        stream_heartbeat_seconds=0.1,
        stream_send_timeout_seconds=0.1,
        stream_slow_consumer_seconds=0.1,
        stream_shutdown_timeout_seconds=1,
        stream_queue_events=1,
        stream_queue_bytes=1024,
        stream_max_event_bytes=1024,
        stream_max_events=3,
        stream_max_total_bytes=4096,
        stream_provider_max_bytes=4096,
        stream_provider_max_events=1,
        stream_provider_max_line_bytes=1024,
    )
    assert settings.model_api_key is None
    assert settings.database_url is None


def test_maximum_stream_policy_is_valid():
    settings = Settings(_env_file=None, **{name: bounds[1] for name, bounds in LIMITS.items()})
    assert settings.stream_queue_bytes == 32 * 1024 * 1024


@pytest.mark.parametrize("event_limit", [1, 2])
def test_stream_event_budget_cannot_exclude_required_protocol_terminal_events(event_limit):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, stream_max_events=event_limit)


def test_stream_event_budget_accepts_three_required_protocol_events():
    assert Settings(_env_file=None, stream_max_events=3).stream_max_events == 3


def test_environment_template_matches_stream_defaults_and_parses_environment_strings():
    path = Path(__file__).resolve().parents[1] / ".env.example"
    values = {
        name.removeprefix("DOCMIND_").lower(): value
        for name, value in dotenv_values(path).items()
        if name.startswith("DOCMIND_STREAM_")
    }
    actual = Settings(_env_file=None, **values)
    defaults = Settings(_env_file=None)
    assert set(values) == set(LIMITS) | {"stream_draft_enabled"}
    assert all(getattr(actual, name) == getattr(defaults, name) for name in values)
