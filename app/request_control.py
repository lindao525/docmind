"""Cooperative request cancellation across async transport and synchronous workers.

``cancel`` only signals; it is safe on the event loop. ``abort`` performs best-effort
resource closing and MUST run in a worker thread. Closing a socket cannot revoke
an already transmitted remote request, so providers still need finite I/O timeouts
and checkpoints around every operation that can start more work.
"""

import math
import socket
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from time import monotonic, time

_REASONS = {
    "stream_cancelled": (499, "流式请求已取消。"),
    "stream_timeout": (504, "流式请求超过总时限。"),
    "stream_first_content_timeout": (504, "模型未在规定时间内返回首个内容。"),
    "auth_expired": (401, "访问凭据已过期，请重新登录。"),
    "stream_slow_consumer": (408, "客户端接收过慢，流式请求已终止。"),
    "resource_lease_lost": (503, "共享资源租约已失效，当前处理已停止。"),
    "resource_control_unavailable": (503, "共享资源控制暂不可用，当前处理已停止。"),
    "resource_authority_lost": (403, "当前主体的处理权限已失效，当前处理已停止。"),
    "cache_fill_lost": (503, "缓存计算所有权已失效，当前处理已停止。"),
}


def abort_response(response) -> None:
    """Best-effort shutdown of an active HTTP response, called on an abort worker.

    Merely closing a socket from a second thread does not always wake a blocking
    read on Windows. The transport's public network-stream extension may expose
    its socket; shutdown attempts to interrupt that read before closing. Custom
    transports may omit the extension. Finite provider read timeouts remain needed.
    """
    try:
        stream = response.extensions.get("network_stream")
        if stream is not None:
            network_socket = stream.get_extra_info("socket")
            if network_socket is not None:
                network_socket.shutdown(socket.SHUT_RDWR)
    except Exception:
        pass
    finally:
        response.close()


class RequestCancelled(Exception):
    """Expected cooperative termination; never masquerades as a provider error."""

    def __init__(self, reason: str = "stream_cancelled") -> None:
        self.status_code, self.message = _REASONS[reason]
        self.code = reason
        super().__init__(self.message)


class _OwnedGuard:
    """Retirement fences callbacks already copied by a different worker thread."""

    def __init__(self, callback: Callable[[], object]):
        self.callback = callback
        self.lock = threading.RLock()
        self.active = True

    def __call__(self):
        with self.lock:
            if self.active:
                return self.callback()

    def retire(self):
        with self.lock:
            self.active = False


class RequestControl:
    def __init__(
        self,
        deadline_seconds: float,
        *,
        credential_expires_at: float | None = None,
        first_content_timeout_seconds: float = 60,
        slow_consumer_seconds: float = 10,
    ) -> None:
        for value in (deadline_seconds, first_content_timeout_seconds, slow_consumer_seconds):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError("Request-control limits must be finite and positive")
        if credential_expires_at is not None and (
            isinstance(credential_expires_at, bool) or not math.isfinite(credential_expires_at)
        ):
            raise ValueError("Verified credential expiry must be a finite NumericDate")
        self.started_at = monotonic()
        self.deadline = self.started_at + deadline_seconds
        # Convert the verified absolute expiry once: later wall-clock changes cannot
        # extend an active request's authority. No raw token or unverified claim is kept.
        self.credential_deadline = (
            self.started_at + max(0, credential_expires_at - time())
            if credential_expires_at is not None
            else None
        )
        self.first_content_timeout_seconds = first_content_timeout_seconds
        self.first_content_deadline: float | None = None
        self.slow_consumer_seconds = slow_consumer_seconds
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._reason: str | None = None
        self._closers: dict[int, Callable[[], object]] = {}
        self._next_token = 0
        self._guard: Callable[[], object] | None = None
        self._guards: dict[int, _OwnedGuard] = {}
        self._guard_local = threading.local()
        self._emitter: Callable[..., object] | None = None
        self._has_first_content = False

    @property
    def reason(self) -> str | None:
        with self._lock:
            return self._reason

    @property
    def has_first_content(self) -> bool:
        with self._lock:
            return self._has_first_content

    def mark_first_content(self) -> None:
        with self._lock:
            self._has_first_content = True

    def start_first_content(self) -> None:
        """Arm once when generation starts, excluding retrieval and auxiliary calls."""
        with self._lock:
            if self.first_content_deadline is None:
                self.first_content_deadline = monotonic() + self.first_content_timeout_seconds

    def remaining_seconds(self) -> float:
        deadline = self.deadline
        if self.credential_deadline is not None:
            deadline = min(deadline, self.credential_deadline)
        return max(0, deadline - monotonic())

    def cancel(self, reason: str = "stream_cancelled") -> None:
        if reason not in _REASONS:
            raise ValueError("Unknown request cancellation reason")
        with self._lock:
            if self._reason is None:
                self._reason = reason
                self.cancel_event.set()

    @staticmethod
    def _close(closer: Callable[[], object]) -> None:
        try:
            closer()
        except Exception:
            # Best effort; one broken closer must not prevent attempts on the others.
            pass

    def abort(self) -> None:
        """Attempt active resource closes outside the event loop; idempotent and racy-safe."""
        with self._lock:
            closers = tuple(self._closers.values())
            self._closers.clear()
        for closer in closers:
            self._close(closer)

    def register_close(self, closer: Callable[[], object]) -> int:
        """Register from the synchronous resource-owning worker, never the event loop.

        If cancellation won the race, close immediately on this registering worker.
        Registration and ``abort`` take ownership atomically, so a closer is attempted
        at most once through this controller, including late registration after abort.
        """
        if not callable(closer):
            raise TypeError("A close callable is required")
        with self._lock:
            self._next_token += 1
            token = self._next_token
            cancelled = self._reason is not None
            if not cancelled:
                self._closers[token] = closer
        if cancelled:
            self._close(closer)
        return token

    def unregister_close(self, token: int) -> None:
        with self._lock:
            self._closers.pop(token, None)

    @contextmanager
    def register(self, closer: Callable[[], object]) -> Iterator[None]:
        token = self.register_close(closer)
        try:
            self.checkpoint()
            yield
        finally:
            self.unregister_close(token)

    def set_guard(self, guard: Callable[[], object] | None) -> None:
        with self._lock:
            self._guard = guard

    def add_guard(self, guard: Callable[[], object]) -> int:
        """Add an independently owned guard without replacing the source guard."""
        if not callable(guard):
            raise TypeError("A guard callable is required")
        with self._lock:
            self._next_token += 1
            token = self._next_token
            self._guards[token] = _OwnedGuard(guard)
            return token

    def unregister_guard(self, token: int) -> None:
        """Retire on the owner worker; wait for an in-flight guard before release."""
        with self._lock:
            guard = self._guards.pop(token, None)
        if guard is not None:
            guard.retire()

    def set_emitter(self, emitter: Callable[..., object] | None) -> None:
        with self._lock:
            self._emitter = emitter

    def checkpoint_limits(self) -> None:
        """Check cancellation and deadlines only; safe for the event-loop watchdog.

        Database guards and resource closers never run here, so a blocked worker's
        policy query cannot prevent the transport from noticing its deadline.
        """
        now = monotonic()
        with self._lock:
            deadlines = [(self.deadline, "stream_timeout")]
            if self.credential_deadline is not None:
                deadlines.append((self.credential_deadline, "auth_expired"))
            if not self._has_first_content and self.first_content_deadline is not None:
                deadlines.append((self.first_content_deadline, "stream_first_content_timeout"))
            expired_at, reason = min(deadlines)
            if self._reason is None and now >= expired_at:
                self._reason = reason
                self.cancel_event.set()
            reason = self._reason
        if reason is not None:
            raise RequestCancelled(reason)

    def checkpoint(self) -> None:
        self.checkpoint_limits()
        with self._lock:
            guards = tuple(self._guards.values())
            if self._guard is not None:
                guards += (self._guard,)
        if guards and not getattr(self._guard_local, "active", False):
            self._guard_local.active = True
            try:
                for guard in guards:
                    guard()
                    self.checkpoint_limits()
            finally:
                self._guard_local.active = False
            # The guard may block or another thread may cancel while it runs.
            self.checkpoint_limits()

    def emit_progress(self, stage: str, **safe_counts: int) -> None:
        if (
            not isinstance(stage, str)
            or not stage
            or len(stage) > 80
            or not stage.isascii()
            or not all(char.isalnum() or char == "_" for char in stage)
            or any(type(value) is not int or value < 0 for value in safe_counts.values())
        ):
            raise ValueError("Progress accepts only a bounded stage and nonnegative counts")
        self.checkpoint()
        with self._lock:
            emitter = self._emitter
        if emitter is not None:
            emitter(stage, **safe_counts)


_control: ContextVar[RequestControl | None] = ContextVar("docmind_request_control", default=None)


def current_control() -> RequestControl | None:
    return _control.get()


@contextmanager
def request_control_scope(control: RequestControl) -> Iterator[RequestControl]:
    if not isinstance(control, RequestControl):
        raise TypeError("request_control_scope requires a RequestControl")
    token = _control.set(control)
    try:
        yield control
    finally:
        _control.reset(token)


def checkpoint() -> None:
    control = current_control()
    if control is not None:
        control.checkpoint()


def checkpoint_limits() -> None:
    control = current_control()
    if control is not None:
        control.checkpoint_limits()


def emit_progress(stage: str, **safe_counts: int) -> None:
    control = current_control()
    if control is not None:
        control.emit_progress(stage, **safe_counts)
