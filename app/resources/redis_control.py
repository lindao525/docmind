"""Fail-closed Redis admission. A lease is authority, not proof a cloud RPC stopped.

The single control slot intentionally coordinates global/org/principal state in
one script. This is a standalone coordination boundary, not a sharded global
limiter. Never retry an unknown script result: the debit may already have run.
"""

import hashlib
import hmac
import math
import re
import ssl
import threading
from collections.abc import Callable
from contextlib import nullcontext
from time import monotonic, sleep
from typing import Literal
from uuid import UUID, uuid4

from redis import Redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from app.access.context import AccessContext
from app.config import Settings
from app.observability.core import bind_request_id, emit_event, increment, operation
from app.request_control import RequestCancelled
from app.resources import lua
from app.resources.models import (
    ResourceCapacityExceeded,
    ResourceCorrupt,
    ResourceError,
    ResourceLeaseLost,
    ResourceRateLimited,
    ResourceUnavailable,
)

_OWNER = re.compile(r"[0-9a-f]{32}\Z")
_PAYLOAD = re.compile(r"[A-Za-z0-9:_-]{1,128}\Z")


class ResourceLease:
    """Only this random owner may check, extend or relinquish its three claims."""

    def __init__(
        self, controller: "ResourceController", token: str, keys: tuple[str, ...], expires: int
    ) -> None:
        self._controller = controller
        self.token = token
        self.keys = keys
        self.expires_at_ms = expires
        self._released = False
        self._lost = False
        self._mutex = threading.RLock()

    def _operate(self, mode: str) -> None:
        with self._mutex:
            if mode == "release" and self._released:
                return
            if mode != "release" and (self._released or self._lost):
                raise ResourceLeaseLost()
            try:
                state, expires = self._controller._eval(
                    lua.LEASE, self.keys, self.token, mode, self._controller.lease_ms
                )
                if state == "lost":
                    raise ResourceLeaseLost()
                if state != "ok":
                    raise ResourceCorrupt()
                self.expires_at_ms = int(expires)
            except ResourceError:
                # An unknown renewal/check can never restore ownership locally.
                self._lost = True
                raise
            finally:
                if mode == "release":
                    self._released = True

    def check(self) -> None:
        self._operate("check")

    def renew(self) -> None:
        self._operate("renew")

    def release(self) -> None:
        self._operate("release")

    def __enter__(self) -> "ResourceLease":
        self.check()
        return self

    def __exit__(self, *_args) -> None:
        self.release()


class ResourceController:
    def __init__(self, settings: Settings, client: Redis | None = None) -> None:
        self.settings = settings
        self._client = client
        self._owns_client = client is None
        self._client_mutex = threading.Lock()
        self.lease_ms = self._milliseconds(settings.resource_lease_seconds, 3600)
        self.namespace = getattr(settings, "resource_namespace", "docmind-r22")
        if (
            not isinstance(self.namespace, str)
            or re.fullmatch(r"[a-z][a-z0-9-]{0,47}", self.namespace) is None
        ):
            raise ValueError("Invalid resource namespace")

    @staticmethod
    def _milliseconds(value: float, maximum: float) -> int:
        if isinstance(value, bool) or not math.isfinite(value) or not 0 < value <= maximum:
            raise ValueError("Resource duration is outside supported bounds")
        return max(1, math.ceil(value * 1000))

    def _redis(self) -> Redis:
        with self._client_mutex:
            if self._client is None:
                secret = self.settings.control_redis_url
                if secret is None:
                    raise ResourceUnavailable()
                url = secret.get_secret_value()
                tls = (
                    {"ssl_cert_reqs": ssl.CERT_REQUIRED, "ssl_check_hostname": True}
                    if url.startswith("rediss://")
                    else {}
                )
                self._client = Redis.from_url(
                    url,
                    socket_connect_timeout=self.settings.resource_redis_connect_timeout_seconds,
                    socket_timeout=self.settings.resource_redis_socket_timeout_seconds,
                    retry_on_timeout=False,
                    retry=Retry(NoBackoff(), 0),
                    decode_responses=False,
                    **tls,
                )
            return self._client

    def _eval(self, script: str, keys: tuple[str, ...], *args) -> tuple[str, object]:
        try:
            # EVAL directly avoids script-load fallback/retry and unknown debit replay.
            result = self._redis().eval(script, len(keys), *keys, *args)
            if not isinstance(result, (list, tuple)) or len(result) != 2:
                raise ResourceCorrupt()
            state = result[0]
            if isinstance(state, bytes):
                state = state.decode("ascii")
            if state == "corrupt":
                raise ResourceCorrupt()
            if state not in {"ok", "lost", "rate", "capacity", "missing"}:
                raise ResourceCorrupt()
            return state, result[1]
        except ResourceError:
            raise
        except (UnicodeError, ValueError, TypeError):
            raise ResourceCorrupt() from None
        except Exception:
            # Driver errors can include URLs, key names and credentials.
            raise ResourceUnavailable() from None

    def _digest(self, value: str) -> str:
        secret = self.settings.resource_key_secret
        if secret is None:
            raise ResourceUnavailable()
        return hmac.new(
            secret.get_secret_value().encode("utf-8"), value.encode("utf-8"), hashlib.sha256
        ).hexdigest()

    def _keys(self, scope: AccessContext, kind: str) -> tuple[str, ...]:
        if not isinstance(scope, AccessContext) or not isinstance(scope.organization_id, UUID):
            raise TypeError("Resource admission requires a trusted AccessContext")
        if not isinstance(scope.principal_id, UUID):
            raise TypeError("Resource admission requires a principal UUID")
        dimensions = (
            "global",
            self._digest(f"org:{scope.organization_id}"),
            self._digest(f"principal:{scope.organization_id}:{scope.principal_id}"),
        )
        prefix = f"dmcontrol:{{{self.namespace}}}:{kind}:"
        return tuple(prefix + family + ":" + d for family in ("rate", "lease") for d in dimensions)

    def acquire(
        self,
        scope: AccessContext,
        kind: Literal["request", "model"] = "request",
        request_id: UUID | None = None,
        wait_seconds: float = 0,
        check: Callable[[], object] | None = None,
    ) -> ResourceLease:
        correlation = bind_request_id(request_id) if isinstance(request_id, UUID) else nullcontext()
        resource_kind = kind if kind in {"request", "model"} else "other"
        started = monotonic()
        with correlation, operation("resource.admission", resource_kind=resource_kind) as span:
            reason, outcome = "allowed", "admitted"
            try:
                return self._acquire(scope, kind, request_id, wait_seconds, check)
            except BaseException as exc:
                outcome = "rejected"
                reason = (
                    "rate_limit"
                    if isinstance(exc, ResourceRateLimited)
                    else "capacity"
                    if isinstance(exc, ResourceCapacityExceeded)
                    else "dependency"
                    if isinstance(exc, ResourceError)
                    else "validation"
                    if isinstance(exc, (ValueError, TypeError))
                    else "cancelled"
                    if isinstance(exc, RequestCancelled)
                    else "internal"
                )
                raise
            finally:
                span.set_attributes(
                    admission_reason=reason, wait_ms=int((monotonic() - started) * 1000)
                )
                span.set_outcome(outcome)
                increment(
                    "resource_admissions",
                    resource_kind=resource_kind,
                    outcome=outcome,
                    admission_reason=reason,
                )
                emit_event(
                    "resource_admission",
                    resource_kind=resource_kind,
                    outcome=outcome,
                    admission_reason=reason,
                )

    def _acquire(
        self,
        scope: AccessContext,
        kind: Literal["request", "model"] = "request",
        request_id: UUID | None = None,
        wait_seconds: float = 0,
        check: Callable[[], object] | None = None,
    ) -> ResourceLease:
        if kind not in {"request", "model"} or not isinstance(request_id, UUID):
            raise ValueError("A resource kind and request UUID are required")
        if (
            isinstance(wait_seconds, bool)
            or not math.isfinite(wait_seconds)
            or not 0 <= wait_seconds <= 600
        ):
            raise ValueError("Resource wait must be finite and between zero and 600 seconds")
        keys = self._keys(scope, kind)
        period = self._milliseconds(
            getattr(self.settings, f"resource_{kind}_rate_period_seconds"), 86400
        )
        dimensions = ("global", "organization", "principal")
        rates = tuple(getattr(self.settings, f"resource_{kind}_{d}_burst") for d in dimensions)
        capacities = tuple(
            getattr(self.settings, f"resource_{kind}_{d}_capacity") for d in dimensions
        )
        token = uuid4().hex
        deadline = monotonic() + wait_seconds
        while True:
            if check is not None:
                check()
            state, value = self._eval(
                lua.ACQUIRE, keys, period, self.lease_ms, token, *rates, *capacities
            )
            if state == "ok":
                lease = ResourceLease(self, token, keys[3:], int(value))
                if check is not None:
                    try:
                        check()
                    except BaseException:
                        try:
                            lease.release()
                        except ResourceError:
                            pass  # Unknown cleanup remains bounded by the server lease.
                        raise
                return lease
            if state not in {"rate", "capacity"}:
                raise ResourceCorrupt()
            retry_after = max(0.001, int(value) / 1000)
            remaining = deadline - monotonic()
            if remaining <= 0:
                error = ResourceRateLimited if state == "rate" else ResourceCapacityExceeded
                raise error(retry_after)
            # Successful denials are safe to evaluate again; unknown results never retry.
            # Short slices ensure cancellation/auth callbacks remain bounded while waiting.
            sleep(min(remaining, retry_after, 0.05))

    def _fence_keys(self, logical_key: str) -> tuple[str, str]:
        if not isinstance(logical_key, str) or not 1 <= len(logical_key) <= 4096:
            raise ValueError("A bounded logical cache key is required")
        digest = self._digest("cache:" + logical_key)
        prefix = f"dmc:{{{self.namespace}}}:" + digest
        return prefix + ":lock", prefix + ":pointer"

    def _fence(
        self, mode: str, logical_key: str, owner: str, duration_ms: int, payload_id: str = ""
    ) -> bool:
        if not isinstance(owner, str) or _OWNER.fullmatch(owner) is None:
            raise ValueError("Cache lock owner must be a random UUID hex token")
        if type(duration_ms) is not int or not 1 <= duration_ms <= 86_400_000:
            raise ValueError("Cache lock/pointer duration is outside supported bounds")
        if mode == "publish" and _PAYLOAD.fullmatch(payload_id) is None:
            raise ValueError("A bounded immutable payload identifier is required")
        state, _ = self._eval(
            lua.FENCE, self._fence_keys(logical_key), mode, owner, duration_ms, payload_id
        )
        if state not in {"ok", "lost"}:
            raise ResourceCorrupt()
        return state == "ok"

    def lock(self, logical_key: str, owner: str, lease_ms: int) -> bool:
        return self._fence("lock", logical_key, owner, lease_ms)

    def lock_renew(self, logical_key: str, owner: str, lease_ms: int) -> bool:
        return self._fence("renew", logical_key, owner, lease_ms)

    def lock_release(self, logical_key: str, owner: str) -> bool:
        return self._fence("release", logical_key, owner, 1)

    def publish(self, logical_key: str, owner: str, payload_id: str, ttl_ms: int) -> bool:
        return self._fence("publish", logical_key, owner, ttl_ms, payload_id)

    def get_pointer(self, logical_key: str) -> str | None:
        state, value = self._eval(lua.POINTER, (self._fence_keys(logical_key)[1],))
        if state == "missing":
            return None
        if state != "ok":
            raise ResourceCorrupt()
        return value.decode("ascii") if isinstance(value, bytes) else str(value)

    def check(self) -> None:
        try:
            if self._redis().ping() is not True:
                raise ResourceUnavailable()
        except ResourceError:
            raise
        except Exception:
            raise ResourceUnavailable() from None

    def close(self) -> None:
        with self._client_mutex:
            if self._owns_client and self._client is not None:
                self._client.close()
                self._client = None
