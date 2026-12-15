"""Bounded, single-flight readiness using existing application dependency objects."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

from fastapi import APIRouter, Request
from starlette.responses import JSONResponse

from app.deployment.schema import SchemaCompatibilityError, check_schema

router = APIRouter(tags=["health"])


@dataclass(frozen=True)
class Probe:
    name: str
    required: bool
    check: Callable[[], None] | None
    inactive: str = "disabled"


def _missing() -> None:
    raise RuntimeError("dependency_not_initialized")


def _method(service, name="check"):
    return getattr(service, name, _missing) if service is not None else _missing


def application_probes(application) -> tuple[Probe, ...]:
    state, settings = application.state, application.state.settings
    storage = state.document_storage
    vectors, keywords = state.vector_storage, state.keyword_service
    database = getattr(storage, "database", None)
    probes = [
        Probe(
            "database", True, (lambda: check_schema(database, settings)) if database else _missing
        ),
        Probe("object_store", True, _method(getattr(storage, "objects", None))),
    ]
    for name, enabled, service in (
        ("vector_store", settings.vector_enabled, getattr(vectors, "store", vectors)),
        ("keyword_store", settings.keyword_enabled, getattr(keywords, "store", keywords)),
        ("resource_control", settings.resource_enabled, state.resource_controller),
        ("ingestion_broker", settings.ingestion_enabled, state.ingestion_broker),
        ("identity_provider", settings.access_mode == "oidc", state.oidc_verifier),
    ):
        probes.append(Probe(name, enabled, _method(service) if enabled else None))
    cache = getattr(state.answer_cache, "storage", None)
    probes.append(
        Probe("answer_cache", False, _method(cache) if settings.answer_cache_enabled else None)
    )
    observation = state.observability

    def observation_check():
        if observation is None or observation.health()["state"] != "ready":
            raise RuntimeError("observability_degraded")

    probes.append(
        Probe("observability", False, observation_check if settings.observability_enabled else None)
    )
    # These are configuration assertions only: a health check must never send model RPCs.
    for name, enabled, service in (
        ("retrieval", settings.retrieval_enabled, state.retrieval_service),
        ("generation", settings.generation_enabled, state.answer_service),
        ("rerank", settings.rerank_enabled, getattr(state.retrieval_service, "reranker", None)),
        (
            "query_rewrite",
            settings.query_rewrite_enabled,
            getattr(state.retrieval_service, "query_rewriter", None),
        ),
    ):
        probes.append(
            Probe(
                name,
                enabled,
                _missing if enabled and service is None else None,
                "configured" if enabled else "disabled",
            )
        )
    return tuple(probes)


class ReadinessMonitor:
    """One dependency wave at a time, a fixed worker pool and no per-request queue.

    The response budget does not pretend to cancel synchronous network work. Timed
    out work stays single-flight until it really finishes, and shutdown drains it
    before the application closes the borrowed clients. Existing clients retain
    their own bounded transport timeouts. Late results cannot become cached success.
    """

    def __init__(self, probes: Callable[[], tuple[Probe, ...]], *, timeout=5.0, ttl=5.0):
        self.probes = probes
        self.timeout, self.ttl = timeout, ttl
        self.executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="docmind-health")
        self._wave = None
        self._snapshot = None
        self._expires = 0.0
        self._closed = False

    @staticmethod
    def _check(probe):
        try:
            probe.check()
            return {"status": "ok", "required": probe.required}
        except Exception as exc:
            code = (
                exc.code
                if isinstance(exc, SchemaCompatibilityError)
                else probe.name + "_unavailable"
            )
            return {
                "status": "unavailable" if probe.required else "degraded",
                "required": probe.required,
                "code": code,
            }

    @staticmethod
    def _payload(components):
        ready = all(
            not component["required"] or component["status"] in {"ok", "configured"}
            for component in components.values()
        )
        return {
            "status": "ready" if ready else "not_ready",
            "service": "docmind",
            "components": components,
        }

    async def _run(self):
        try:
            probes = self.probes()
        except Exception:
            self._snapshot = self._payload(
                {
                    "runtime": {
                        "status": "unavailable",
                        "required": True,
                        "code": "readiness_configuration_unavailable",
                    }
                }
            )
            self._expires = monotonic() + self.ttl
            return
        loop = asyncio.get_running_loop()
        pending = {
            loop.run_in_executor(self.executor, self._check, probe): probe
            for probe in probes
            if probe.check is not None
        }
        components = {
            probe.name: {"status": probe.inactive, "required": probe.required}
            for probe in probes
            if probe.check is None
        }
        done, unfinished = (
            await asyncio.wait(pending, timeout=max(0, self.timeout - min(0.05, self.timeout / 10)))
            if pending
            else (set(), set())
        )
        for future in done:
            components[pending[future].name] = future.result()
        for future in unfinished:
            probe = pending[future]
            components[probe.name] = {
                "status": "timeout" if probe.required else "degraded",
                "required": probe.required,
                "code": probe.name + "_timeout",
            }
        self._snapshot = self._payload(components)
        self._expires = monotonic() + self.ttl
        # Keep the wave alive to prevent a timed-out dependency from accumulating
        # another task on each incoming probe. Ignore all late success results.
        if unfinished:
            await asyncio.gather(*unfinished, return_exceptions=True)

    async def snapshot(self):
        if self._closed:
            return self._payload(
                {"runtime": {"status": "unavailable", "required": True, "code": "runtime_closed"}}
            )
        if self._wave is None or self._wave.done():
            if self._snapshot is not None and monotonic() < self._expires:
                return self._snapshot
            self._snapshot = None
            self._wave = asyncio.create_task(self._run())
        elif self._snapshot is not None:
            return self._snapshot
        try:
            await asyncio.wait_for(asyncio.shield(self._wave), timeout=self.timeout)
        except TimeoutError:
            pass
        if self._snapshot is not None:
            return self._snapshot
        return self._payload(
            {"runtime": {"status": "timeout", "required": True, "code": "readiness_timeout"}}
        )

    async def close(self):
        self._closed = True
        if self._wave is not None:
            await asyncio.shield(self._wave)
        self.executor.shutdown(wait=True, cancel_futures=True)


@router.get("/health/ready")
async def deployment_ready(request: Request):
    monitor = request.app.state.readiness_monitor
    if monitor is None:
        return JSONResponse(
            {
                "status": "not_ready",
                "service": "docmind",
                "components": {
                    "runtime": {
                        "status": "unavailable",
                        "required": True,
                        "code": "runtime_not_initialized",
                    }
                },
            },
            status_code=503,
            headers={"Cache-Control": "no-store"},
        )
    payload = await monitor.snapshot()
    return JSONResponse(
        payload,
        status_code=200 if payload["status"] == "ready" else 503,
        headers={"Cache-Control": "no-store"},
    )
