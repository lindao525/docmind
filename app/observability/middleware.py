"""Server-owned HTTP correlation and observation through the complete ASGI response.

No incoming propagation context or request content enters telemetry. A mutable
request observation is deliberately shared with SSE: ContextVars copied to a
worker cannot communicate a terminal outcome back to its parent async task.
"""

import asyncio
from contextvars import ContextVar
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from starlette.types import ASGIApp, Receive, Scope, Send

from app.observability.core import (
    current_trace_id,
    increment,
    observe,
    operation,
    telemetry_scope,
)
from app.observability.privacy import ROUTES

_METHODS = {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
_STREAM_OUTCOMES = {"final", "error", "disconnected", "cancelled", "slow_consumer"}


@dataclass
class HTTPObservation:
    started_at: float
    stream_outcome: str | None = None

    def finish_stream(self, outcome: str) -> None:
        self.stream_outcome = outcome if outcome in _STREAM_OUTCOMES else "other"


_http_observation: ContextVar[HTTPObservation | None] = ContextVar(
    "docmind_http_observation", default=None
)


def current_http_observation() -> HTTPObservation | None:
    return _http_observation.get()


class ObservabilityMiddleware:
    """Pure ASGI outer user middleware; includes authentication and body delivery."""

    def __init__(self, app: ASGIApp, application):
        self.app, self.application = app, application

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = uuid4()
        observation = HTTPObservation(monotonic())
        scope.setdefault("state", {})["docmind_telemetry"] = observation
        token = _http_observation.set(observation)
        method = scope.get("method", "OTHER")
        method = method if method in _METHODS else "OTHER"
        status_code, disconnected, outcome = 500, False, "error"
        runtime = getattr(self.application.state, "observability", None)
        try:
            # HTTP is a trust boundary. Inbound traceparent/tracestate/baggage and
            # X-Request-ID are intentionally neither read nor extracted.
            with telemetry_scope(runtime, request_id=request_id, root=True):
                with operation("http.request", method=method) as span:

                    async def observed_receive():
                        nonlocal disconnected
                        message = await receive()
                        if message["type"] == "http.disconnect":
                            disconnected = True
                        return message

                    async def observed_send(message):
                        nonlocal status_code
                        if message["type"] == "http.response.start":
                            status_code = message["status"]
                            headers = [
                                (key, value)
                                for key, value in message.get("headers", [])
                                if key.lower() not in {b"x-request-id", b"x-trace-id"}
                            ]
                            headers.append((b"x-request-id", str(request_id).encode("ascii")))
                            trace_id = current_trace_id()
                            if trace_id is not None:
                                headers.append((b"x-trace-id", trace_id.encode("ascii")))
                            message = {**message, "headers": headers}
                        await send(message)

                    try:
                        await self.app(scope, observed_receive, observed_send)
                        outcome = "ok" if status_code < 400 else "error"
                    except asyncio.CancelledError:
                        outcome = "cancelled"
                        raise
                    finally:
                        if observation.stream_outcome is not None:
                            outcome = observation.stream_outcome
                        elif disconnected:
                            outcome = "disconnected"
                        route = scope.get("route")
                        # Only framework-registered templates are eligible. Never
                        # use raw path, query strings, or a client's identifiers.
                        route_path = getattr(route, "path", None)
                        # FastAPI may retain included routers as lazy wrappers;
                        # their paths are absent from application.routes. The
                        # final resolved scope route is still a trusted template.
                        route_path = (
                            route_path
                            if isinstance(route_path, str) and route_path in ROUTES
                            else "other"
                        )
                        attributes = {
                            "method": method,
                            "route": route_path,
                            "status_code": status_code,
                            "status_class": f"{status_code // 100}xx",
                            "outcome": outcome,
                        }
                        span.set_attributes(**attributes)
                        span.set_outcome(outcome)
                        metric_attributes = {
                            key: value for key, value in attributes.items() if key != "status_code"
                        }
                        increment("http_requests", **metric_attributes)
                        observe(
                            "http_duration",
                            monotonic() - observation.started_at,
                            **metric_attributes,
                        )
        finally:
            _http_observation.reset(token)
