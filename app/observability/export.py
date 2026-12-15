"""Bounded OTLP transport, without proxies, redirects, payloads or URL errors."""

import requests


class SafeOTLPSession(requests.Session):
    def __init__(self, *, max_request_bytes: int = 1024 * 1024):
        super().__init__()
        self.trust_env = False
        self.max_request_bytes = max_request_bytes

    def send(self, request, **kwargs):
        body = request.body
        if body is not None and (
            not isinstance(body, (bytes, str)) or len(body) > self.max_request_bytes
        ):
            raise requests.RequestException("telemetry_payload_limit") from None
        kwargs["allow_redirects"] = False
        try:
            response = super().send(request, **kwargs)
        except Exception:
            raise requests.RequestException("telemetry_transport_failure") from None
        if 300 <= response.status_code < 400:
            response.close()
            raise requests.RequestException("telemetry_redirect_rejected") from None
        if response.status_code >= 400:
            response.reason = "telemetry_endpoint_rejected"
            response._content = b""
        return response


class SafeSpanExporter:
    def __init__(self, exporter, status):
        self.exporter = exporter
        self.status = status

    def export(self, spans):
        from opentelemetry.sdk.trace.export import SpanExportResult

        try:
            result = self.exporter.export(spans)
        except Exception:
            result = SpanExportResult.FAILURE
        self.status("traces", result == SpanExportResult.SUCCESS)
        return result

    def shutdown(self):
        self.exporter.shutdown()

    def force_flush(self, timeout_millis=30000):
        return True


def metric_exporter(exporter, status):
    # SDK MetricExporter is nominal; implement its constructor/lifecycle contract.
    from opentelemetry.sdk.metrics.export import MetricExporter, MetricExportResult

    class SafeMetricExporter(MetricExporter):
        def __init__(self):
            super().__init__(
                preferred_temporality=exporter._preferred_temporality,
                preferred_aggregation=exporter._preferred_aggregation,
            )

        def export(self, metrics_data, timeout_millis=10000, **kwargs):
            try:
                result = exporter.export(metrics_data, timeout_millis=timeout_millis, **kwargs)
            except Exception:
                result = MetricExportResult.FAILURE
            status("metrics", result == MetricExportResult.SUCCESS)
            return result

        def shutdown(self, timeout_millis=30000, **kwargs):
            exporter.shutdown(timeout_millis=timeout_millis, **kwargs)

        def force_flush(self, timeout_millis=10000):
            return True

    return SafeMetricExporter()
