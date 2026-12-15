"""Finite metric instruments and dimensions; SDK views provide defense in depth."""

import math

from app.observability.privacy import METRIC_ATTRIBUTES, safe_attributes

# Public helpers accept these fixed aliases only; emitted names are stable OTEL names.
METRICS = {
    "http_requests": ("docmind.http.requests", "counter", "{request}"),
    "http_duration": ("docmind.http.duration", "histogram", "s"),
    "stage_duration": ("docmind.stage.duration", "histogram", "s"),
    "model_calls": ("docmind.model.calls", "counter", "{call}"),
    "model_input_tokens": ("docmind.model.input_tokens", "counter", "1"),
    "model_output_tokens": ("docmind.model.output_tokens", "counter", "1"),
    "cache_access": ("docmind.cache.access", "counter", "{access}"),
    "resource_admissions": ("docmind.resource.admissions", "counter", "{admission}"),
    "ingestion_tasks": ("docmind.ingestion.tasks", "counter", "{task}"),
    "ingestion_maintenance": ("docmind.ingestion.maintenance", "counter", "{run}"),
    "telemetry_drops": ("docmind.telemetry.drops", "counter", "{item}"),
    "stream_events": ("docmind.stream.events", "counter", "{event}"),
    "stream_duration": ("docmind.stream.duration", "histogram", "s"),
    "stream_first_content": ("docmind.stream.first_content", "histogram", "s"),
    "stream_event_duration": ("docmind.stream.event.duration", "histogram", "s"),
    "operation_duration": ("docmind.operation.duration", "histogram", "s"),
    "cache_accesses": ("docmind.cache.accesses", "counter", "{access}"),
    "ingestion_runs": ("docmind.ingestion.runs", "counter", "{run}"),
    "maintenance_runs": ("docmind.maintenance.runs", "counter", "{run}"),
    "maintenance_items": ("docmind.maintenance.items", "counter", "{item}"),
    "telemetry_exports": ("docmind.telemetry.exports", "counter", "{export}"),
}


def create_instruments(meter):
    result = {}
    for alias, (name, kind, unit) in METRICS.items():
        create = meter.create_counter if kind == "counter" else meter.create_histogram
        result[alias] = create(name, unit=unit)
    return result


def record(runtime, name: str, value, attributes: dict, *, histogram: bool):
    if runtime is None or not runtime.enabled or runtime.closed:
        return
    spec = METRICS.get(name) if type(name) is str else None
    if spec is None or (spec[1] == "histogram") != histogram:
        runtime.drop()
        return
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        runtime.drop()
        return
    filtered = safe_attributes(attributes, metric=True)
    runtime.note_filtered(attributes, filtered)
    instrument = runtime.instruments[name]
    try:
        if histogram:
            instrument.record(value, filtered)
        else:
            instrument.add(value, filtered)
    except Exception:
        runtime.drop()


def sdk_views():
    from opentelemetry.sdk.metrics import Counter, Histogram, ObservableGauge
    from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View

    return [
        View(
            instrument_type=Histogram,
            attribute_keys=METRIC_ATTRIBUTES,
            aggregation=ExplicitBucketHistogramAggregation(
                boundaries=(0.005, 0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 180, 600)
            ),
        ),
        View(instrument_type=Counter, attribute_keys=METRIC_ATTRIBUTES),
        View(instrument_type=ObservableGauge, attribute_keys=METRIC_ATTRIBUTES),
    ]
