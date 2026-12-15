"""Private, process-owned OTEL providers and explicit trusted correlation scopes."""

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from uuid import UUID, uuid4

from app.observability.metrics import create_instruments, record, sdk_views
from app.observability.privacy import (
    EVENTS,
    OPERATIONS,
    OUTCOMES,
    pseudonym,
    safe_attributes,
    secret_value,
    template_code_sha,
    validate_traceparent,
)

_runtime: ContextVar["Runtime | None"] = ContextVar("docmind_telemetry_runtime", default=None)
_request: ContextVar[UUID | None] = ContextVar("docmind_telemetry_request", default=None)
_actor: ContextVar[dict] = ContextVar("docmind_telemetry_actor", default={})
_links: ContextVar[tuple] = ContextVar("docmind_telemetry_links", default=())
_lock = threading.RLock()
_runtimes: dict[tuple, tuple["Runtime", int]] = {}
_instances: dict[tuple, str] = {}
SERVICES = frozenset(
    {
        "docmind-api",
        "docmind-worker",
        "docmind-ingestion",
        "docmind-dispatcher",
        "docmind-maintenance",
        "docmind-ledger",
        "docmind-ledger-exporter",
        "docmind-celery",
        "docmind-ingestion-worker",
        "docmind-ingestion-dispatcher",
        "docmind-maintenance-worker",
    }
)
CONFIG_KEYS = (
    "observability_enabled",
    "observability_otlp_endpoint",
    "observability_ingest_token",
    "observability_pseudonym_key",
    "observability_log_dir",
    "observability_trace_sample_ratio",
    "observability_batch_queue_size",
    "observability_batch_size",
    "observability_batch_delay_ms",
    "observability_export_timeout_seconds",
    "observability_metric_interval_seconds",
    "observability_shutdown_timeout_seconds",
    "observability_log_max_bytes",
    "observability_log_backups",
)


def _key(settings, service_name):
    if service_name not in SERVICES:
        raise ValueError("unregistered_observability_service")
    values = {key: secret_value(getattr(settings, key, None)) for key in CONFIG_KEYS}
    fingerprint = hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()
    return os.getpid(), service_name, fingerprint


class Runtime:
    def __init__(
        self,
        settings,
        service_name="docmind-api",
        *,
        span_exporter=None,
        metric_reader=None,
        install_logs=True,
    ):
        _key(settings, service_name)
        self.settings, self.service_name = settings, service_name
        self.pid = os.getpid()
        with _lock:
            self.instance_id = _instances.setdefault((self.pid, service_name), str(uuid4()))
        self.enabled = bool(getattr(settings, "observability_enabled", False))
        self.closed = False
        self.tracer = self.tracer_provider = self.meter_provider = self.meter = None
        self.instruments = {}
        self._logging = False
        self._sessions = []
        self._state_lock = threading.RLock()
        self._dropped = 0
        self._export = {
            name: {"success": 0, "failure": 0, "last_status": "not_attempted"}
            for name in ("traces", "metrics")
        }
        if not self.enabled:
            return
        if install_logs:
            from app.observability.logging import retain_logging

            retain_logging(
                getattr(settings, "observability_log_dir", "data/observability/logs"),
                max_bytes=getattr(settings, "observability_log_max_bytes", 5 * 1024 * 1024),
                backups=getattr(settings, "observability_log_backups", 2),
            )
            self._logging = True
        try:
            self._initialize(span_exporter, metric_reader)
        except Exception:
            self.close()
            raise

    def _initialize(self, span_exporter, metric_reader):
        from opentelemetry.exporter.otlp.proto.http import Compression
        from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.metrics import Counter, Histogram, MeterProvider, ObservableGauge
        from opentelemetry.sdk.metrics._internal.exemplar import AlwaysOffExemplarFilter
        from opentelemetry.sdk.metrics.export import (
            AggregationTemporality,
            PeriodicExportingMetricReader,
        )
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.sampling import ParentBased, TraceIdRatioBased

        from app.observability.export import SafeOTLPSession, SafeSpanExporter, metric_exporter

        resource = Resource(
            {
                "service.name": self.service_name,
                "service.version": "0.23.0",
                "service.instance.id": self.instance_id,
                "deployment.environment.name": "local",
            }
        )
        endpoint = self.settings.observability_otlp_endpoint.rstrip("/")
        headers = {
            "Authorization": "Bearer " + secret_value(self.settings.observability_ingest_token)
        }
        timeout = getattr(self.settings, "observability_export_timeout_seconds", 2)
        if span_exporter is None:
            session = SafeOTLPSession()
            self._sessions.append(session)
            span_exporter = OTLPSpanExporter(
                endpoint=endpoint + "/v1/traces",
                headers=headers,
                timeout=timeout,
                session=session,
                compression=Compression.NoCompression,
                max_request_size=1024 * 1024,
            )
        self.tracer_provider = TracerProvider(
            resource=resource,
            sampler=ParentBased(
                TraceIdRatioBased(getattr(self.settings, "observability_trace_sample_ratio", 1.0))
            ),
            shutdown_on_exit=False,
        )
        processor = BatchSpanProcessor(
            SafeSpanExporter(span_exporter, self._export_status),
            max_queue_size=getattr(self.settings, "observability_batch_queue_size", 512),
            max_export_batch_size=getattr(self.settings, "observability_batch_size", 64),
            schedule_delay_millis=getattr(self.settings, "observability_batch_delay_ms", 500),
            export_timeout_millis=int(timeout * 1000),
        )
        # Version-pinned SDK hook counts the actual evicted item, including races
        # between concurrent producers; a pre-check of queue length is insufficient.
        original_metrics = processor._batch_processor._metrics
        runtime = self

        class DropMetrics:
            def __getattr__(self, name):
                return getattr(original_metrics, name)

            def drop_items(self, count, *args, **kwargs):
                runtime.drop(count)
                return original_metrics.drop_items(count, *args, **kwargs)

        processor._batch_processor._metrics = DropMetrics()
        self.tracer_provider.add_span_processor(processor)
        self.tracer = self.tracer_provider.get_tracer("docmind", "0.23.0")
        if metric_reader is None:
            session = SafeOTLPSession()
            self._sessions.append(session)
            exporter = OTLPMetricExporter(
                endpoint=endpoint + "/v1/metrics",
                headers=headers,
                timeout=timeout,
                session=session,
                compression=Compression.NoCompression,
                max_export_batch_size=128,
                max_request_size=1024 * 1024,
                preferred_temporality={
                    Counter: AggregationTemporality.CUMULATIVE,
                    Histogram: AggregationTemporality.CUMULATIVE,
                    ObservableGauge: AggregationTemporality.CUMULATIVE,
                },
            )
            metric_reader = PeriodicExportingMetricReader(
                metric_exporter(exporter, self._export_status),
                export_interval_millis=getattr(
                    self.settings, "observability_metric_interval_seconds", 5
                )
                * 1000,
                export_timeout_millis=timeout * 1000,
            )
        self.meter_provider = MeterProvider(
            resource=resource,
            metric_readers=[metric_reader],
            views=sdk_views(),
            exemplar_filter=AlwaysOffExemplarFilter(),
            shutdown_on_exit=False,
        )
        self.meter = self.meter_provider.get_meter("docmind", "0.23.0")
        self.instruments = create_instruments(self.meter)

    def _export_status(self, kind, success):
        with self._state_lock:
            state = self._export[kind]
            state["success" if success else "failure"] += 1
            state["last_status"] = "success" if success else "failure"
        instrument = self.instruments.get("telemetry_exports")
        if instrument is not None:
            instrument.add(1, {"outcome": "ok" if success else "error"})

    def drop(self, count=1):
        with self._state_lock:
            self._dropped += count
        instrument = self.instruments.get("telemetry_drops")
        if instrument is not None:
            instrument.add(count)

    def note_filtered(self, original, filtered):
        if len(original) != len(filtered):
            self.drop()

    def health(self):
        with self._state_lock:
            state = "disabled" if not self.enabled else "ready"
            if any(value["last_status"] == "failure" for value in self._export.values()):
                state = "degraded"
            if self.closed:
                state = "closed"
            return {
                "enabled": self.enabled,
                "state": state,
                "export": {key: dict(value) for key, value in self._export.items()},
                "dropped": self._dropped,
            }

    def register_gauge(self, name, callback):
        """Register a bounded ledger snapshot callback returning (number, attrs) pairs."""
        names = {
            "ledger_cost_micro_cny": "docmind.ledger.cost_micro_cny",
            "ledger_calls": "docmind.ledger.calls",
            "ledger_snapshot_age": "docmind.ledger.snapshot_age",
            "ledger_snapshot_success": "docmind.ledger.snapshot_success",
        }
        if name not in names:
            raise ValueError("unregistered_observability_gauge")
        if not self.enabled or self.closed:
            return None
        import math

        from opentelemetry.metrics import Observation

        def safe_callback(options):
            try:
                for value, attributes in callback():
                    if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                        yield Observation(value, safe_attributes(attributes, metric=True))
            except Exception:
                self.drop()

        return self.meter.create_observable_gauge(names[name], callbacks=[safe_callback])

    def force_flush(self):
        """SDK flush is best effort, not a strict wall-clock deadline."""
        timeout = int(getattr(self.settings, "observability_shutdown_timeout_seconds", 10) * 1000)
        for provider in (self.tracer_provider, self.meter_provider):
            if provider is not None:
                try:
                    provider.force_flush(timeout_millis=timeout)
                except Exception:
                    self.drop()

    def close(self):
        if self.closed:
            return
        self.closed = True
        # Caller must settle/reap model work first and run this outside the event loop.
        self.force_flush()
        for provider in (self.tracer_provider, self.meter_provider):
            if provider is not None:
                try:
                    provider.shutdown()
                except Exception:
                    self.drop()
        for session in self._sessions:
            session.close()
        if self._logging:
            from app.observability.logging import release_logging

            release_logging()
            self._logging = False


def retain_runtime(settings, service_name="docmind-api") -> Runtime:
    key = _key(settings, service_name)
    with _lock:
        runtime, references = _runtimes.get(key, (None, 0))
        if runtime is None or runtime.closed:
            runtime = Runtime(settings, service_name)
        _runtimes[key] = runtime, references + 1
        return runtime


def close_runtime(settings, service_name="docmind-api"):
    key = _key(settings, service_name)
    with _lock:
        entry = _runtimes.get(key)
        if entry is None:
            return
        runtime, references = entry
        if references > 1:
            _runtimes[key] = runtime, references - 1
            return
        del _runtimes[key]
    runtime.close()


def current_runtime():
    runtime = _runtime.get()
    return runtime if runtime is not None and runtime.pid == os.getpid() else None


def current_request_id() -> UUID | None:
    return _request.get()


@contextmanager
def bind_request_id(request_id: UUID | None):
    if request_id is not None and not isinstance(request_id, UUID):
        raise TypeError("request_id_requires_uuid")
    token = _request.set(request_id)
    try:
        yield
    finally:
        _request.reset(token)


@contextmanager
def telemetry_scope(runtime, request_id=None, parent_traceparent=None, links=(), *, root=False):
    # Only internally generated or trusted database traceparents may reach this API.
    runtime_token = _runtime.set(runtime)
    links_token = _links.set(tuple(value for value in links if validate_traceparent(value))[:8])
    actor_token = _actor.set({}) if root else None
    parent_token = None
    with bind_request_id(request_id):
        try:
            if root and not validate_traceparent(parent_traceparent):
                from opentelemetry.context import Context, attach

                parent_token = attach(Context())
            if parent_traceparent is not None and validate_traceparent(parent_traceparent):
                from opentelemetry.context import attach

                # Do not invoke global propagators: installed baggage/tracestate are untrusted.
                from opentelemetry.trace.propagation.tracecontext import (
                    TraceContextTextMapPropagator,
                )

                context = TraceContextTextMapPropagator().extract(
                    {"traceparent": parent_traceparent}
                )
                parent_token = attach(context)
            yield runtime
        finally:
            if parent_token is not None:
                from opentelemetry.context import detach

                detach(parent_token)
            _runtime.reset(runtime_token)
            _links.reset(links_token)
            if actor_token is not None:
                _actor.reset(actor_token)


@contextmanager
def bind_verified_actor(context):
    from app.access.context import AccessContext

    if not isinstance(context, AccessContext):
        raise TypeError("verified_actor_requires_access_context")
    runtime = current_runtime()
    values = {}
    if runtime is not None and runtime.enabled:
        secret = secret_value(runtime.settings.observability_pseudonym_key)
        for domain, identifier in (
            ("organization", context.organization_id),
            ("principal", context.principal_id),
            ("knowledge_base", context.knowledge_base_id),
        ):
            if isinstance(identifier, UUID):
                values[domain + "_ref"] = pseudonym(secret, domain, identifier)
    token = _actor.set(values)
    if values:
        from opentelemetry.trace import get_current_span

        get_current_span().set_attributes(values)
    try:
        yield
    finally:
        _actor.reset(token)


class SpanHandle:
    def __init__(self, span=None, runtime=None):
        self.span, self.runtime = span, runtime
        self.outcome = "ok"

    def set_attributes(self, attributes=None, **values):
        original = {**(attributes or {}), **values}
        filtered = safe_attributes(original)
        if self.runtime:
            self.runtime.note_filtered(original, filtered)
        if self.span is not None:
            self.span.set_attributes(filtered)

    def set_outcome(self, outcome):
        if type(outcome) is not str or outcome not in OUTCOMES:
            if self.runtime:
                self.runtime.drop()
            return
        self.outcome = outcome
        self.set_attributes(outcome=outcome)
        if self.span is not None and outcome in {"error", "failed", "timeout", "unavailable"}:
            from opentelemetry.trace import Status, StatusCode

            self.span.set_status(Status(StatusCode.ERROR, outcome))


@contextmanager
def operation(name, **attributes) -> Iterator[SpanHandle]:
    runtime = current_runtime()
    registered = type(name) is str and name in OPERATIONS
    if runtime is None or not runtime.enabled or runtime.closed or not registered:
        if runtime and not registered:
            runtime.drop()
        yield SpanHandle(runtime=runtime)
        return
    attrs = safe_attributes(attributes)
    runtime.note_filtered(attributes, attrs)
    attrs.setdefault("operation", name)
    if "template_version" in attrs:
        try:
            attrs["template_code_sha"] = template_code_sha(attrs["template_version"])
        except OSError:
            runtime.drop()
    request_id = current_request_id()
    if request_id is not None:
        attrs["request_id"] = str(request_id)
    attrs.update(_actor.get())
    from opentelemetry.trace import Link, SpanKind, get_current_span
    from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

    links = [
        Link(
            get_current_span(
                TraceContextTextMapPropagator().extract({"traceparent": value})
            ).get_span_context()
        )
        for value in _links.get()
    ]
    started = time.monotonic()
    with runtime.tracer.start_as_current_span(
        name,
        kind=SpanKind.SERVER if name == "http.request" else SpanKind.INTERNAL,
        attributes=attrs,
        links=links,
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        handle = SpanHandle(span, runtime)
        try:
            yield handle
        except BaseException:
            if handle.outcome == "ok":
                handle.set_outcome("error")
            raise
        finally:
            observe(
                "operation_duration",
                time.monotonic() - started,
                operation=name,
                outcome=handle.outcome,
            )


def increment(name, value=1, **attributes):
    record(current_runtime(), name, value, attributes, histogram=False)


def observe(name, value, **attributes):
    record(current_runtime(), name, value, attributes, histogram=True)


def emit_event(name, **attributes):
    runtime = current_runtime()
    if runtime is None or not runtime.enabled or runtime.closed:
        return
    if type(name) is not str or name not in EVENTS:
        runtime.drop()
        return
    filtered = safe_attributes(attributes)
    runtime.note_filtered(attributes, filtered)
    logging.getLogger("docmind.telemetry").info(name, extra={"telemetry_attributes": filtered})


def current_span_reference():
    runtime = current_runtime()
    if runtime is None or not runtime.enabled or runtime.closed:
        return None
    from opentelemetry.trace import get_current_span

    context = get_current_span().get_span_context()
    if not context.is_valid:
        return None
    return {"trace_id": f"{context.trace_id:032x}", "span_id": f"{context.span_id:016x}"}


def current_trace_id():
    reference = current_span_reference()
    return reference["trace_id"] if reference else None


def capture_traceparent():
    reference = current_span_reference()
    if reference is None:
        return None
    from opentelemetry.trace import get_current_span

    flags = "01" if get_current_span().get_span_context().trace_flags.sampled else "00"
    return f"00-{reference['trace_id']}-{reference['span_id']}-{flags}"
