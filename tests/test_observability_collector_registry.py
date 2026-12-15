"""Security configuration must track the SDK's closed key and value vocabulary."""

from scripts.generate_observability_collector import CONFIG, generated_config


def test_collector_generated_filters_match_current_sdk_and_template_sources():
    current = CONFIG.read_text(encoding="utf-8")
    assert generated_config(current) == current
