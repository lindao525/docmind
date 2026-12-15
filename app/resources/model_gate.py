"""Own model admission until the actual synchronous provider and all guardians stop.

Redis authority is checked before each paid reservation. Unknown renewal results
cancel local work; they do not prove that a provider stopped computing remotely.
"""

import math
import os
import threading
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar, copy_context

from app.access.context import current_scope
from app.access.policy import AccessPolicy
from app.errors import APIError
from app.request_control import (
    RequestCancelled,
    RequestControl,
    current_control,
    request_control_scope,
)
from app.resources.models import ResourceError, ResourceLeaseLost
from app.resources.redis_control import ResourceController

_controllers: dict[tuple[int, int], ResourceController] = {}
_controller_owners: dict[tuple[int, int], int] = {}
_controllers_lock = threading.RLock()
_background: ContextVar[bool] = ContextVar("docmind_background_model", default=False)


def get_resource_controller(settings) -> ResourceController:
    """Create lazily in the current process; never reuse a prefork socket pool."""
    key = (os.getpid(), id(settings))
    with _controllers_lock:
        controller = _controllers.get(key)
        if controller is None:
            controller = ResourceController(settings)
            _controllers[key] = controller
        return controller


def close_resource_controllers() -> None:
    """Process shutdown/isolated tests only: all applications must have drained."""
    pid = os.getpid()
    with _controllers_lock:
        controllers = [_controllers.pop(key) for key in tuple(_controllers) if key[0] == pid]
        for key in tuple(_controller_owners):
            if key[0] == pid:
                del _controller_owners[key]
    for controller in controllers:
        controller.close()


def close_resource_controller(settings) -> None:
    """Drop this drained application's retain, or close an unretained task pool."""
    key = (os.getpid(), id(settings))
    with _controllers_lock:
        owners = _controller_owners.get(key, 0)
        if owners > 1:
            _controller_owners[key] = owners - 1
            return
        _controller_owners.pop(key, None)
        controller = _controllers.pop(key, None)
    if controller is not None:
        controller.close()


def retain_resource_controller(settings) -> ResourceController:
    """One retain per application lifespan, never per provider call."""
    key = (os.getpid(), id(settings))
    with _controllers_lock:
        controller = get_resource_controller(settings)
        _controller_owners[key] = _controller_owners.get(key, 0) + 1
        return controller


class ResourceAdmissionRejected(APIError):
    """Trusted pre-reservation rejection; ingestion still checks for any prior fees."""

    def __init__(self, error: ResourceError):
        super().__init__(
            error.status_code,
            error.code,
            error.message,
            {"retry_after_seconds": str(max(1, math.ceil(error.retry_after)))},
        )
        self.retry_after = error.retry_after
        self.headers = {"Retry-After": self.context["retry_after_seconds"]}


def _resource_cancel(control, error):
    reason = (
        "resource_lease_lost"
        if isinstance(error, ResourceLeaseLost)
        else "resource_control_unavailable"
    )
    control.cancel(reason)
    control.abort()
    control.checkpoint_limits()


@contextmanager
def background_model_scope(settings, guard):
    """Keep the current durable job claim/actor checked during model queue waits."""
    if not getattr(settings, "resource_enabled", False):
        yield
        return
    with ExitStack() as stack:
        control = current_control()
        if control is None:
            scope = current_scope()
            control = stack.enter_context(
                request_control_scope(
                    RequestControl(
                        settings.resource_model_timeout_seconds
                        + settings.resource_ingestion_model_wait_seconds,
                        credential_expires_at=scope.verified_credential_expires_at,
                    )
                )
            )
        token = control.add_guard(guard)
        stack.callback(control.unregister_guard, token)
        background_token = _background.set(True)
        stack.callback(_background.reset, background_token)
        yield


@contextmanager
def model_call_scope(database, settings, request_id, *, background=False):
    """One scope per actual native RPC, entered before PostgreSQL fee reservation.

    The synchronous provider worker owns this context. Async waiter cancellation
    only signals RequestControl; it cannot unwind this scope or release capacity.
    """
    if settings is None or not getattr(settings, "resource_enabled", False):
        yield None
        return
    scope = current_scope(database)
    background = background or _background.get()
    with ExitStack() as stack:
        control = current_control()
        if control is None:
            control = stack.enter_context(
                request_control_scope(
                    RequestControl(
                        settings.resource_model_timeout_seconds,
                        credential_expires_at=scope.verified_credential_expires_at,
                    )
                )
            )

        def authority():
            with database.sessions() as session:
                policy = AccessPolicy(database)
                policy.require_organization(session)
                if scope.knowledge_base_id is not None:
                    policy.require_knowledge_base(
                        session, scope.knowledge_base_id, "write" if background else "read"
                    )

        authority_token = control.add_guard(authority)
        stack.callback(control.unregister_guard, authority_token)
        stop = threading.Event()

        def watch_deadline():
            while not stop.wait(0.025):
                try:
                    control.checkpoint_limits()
                except RequestCancelled:
                    control.abort()
                    return

        guardian_context = copy_context()
        guardian = threading.Thread(
            target=guardian_context.run,
            args=(watch_deadline,),
            name="docmind-model-deadline",
            daemon=True,
        )
        guardian.start()
        # This callback also covers rejection during acquisition (no lease yet).
        stack.callback(lambda: (stop.set(), guardian.join()))
        try:
            lease = get_resource_controller(settings).acquire(
                scope,
                kind="model",
                request_id=request_id,
                wait_seconds=(
                    settings.resource_ingestion_model_wait_seconds
                    if background
                    else settings.resource_model_wait_seconds
                ),
                check=control.checkpoint,
            )
        except ResourceError as exc:
            raise ResourceAdmissionRejected(exc) from None

        def check_lease():
            try:
                lease.check()
            except ResourceError as exc:
                _resource_cancel(control, exc)

        lease_guard = control.add_guard(check_lease)

        def renew():
            while not stop.wait(settings.resource_heartbeat_seconds):
                try:
                    control.checkpoint()
                    lease.renew()
                except RequestCancelled:
                    control.abort()
                    return
                except ResourceError as exc:
                    _resource_cancel_quiet(control, exc)
                    return
                except APIError:
                    control.cancel("resource_authority_lost")
                    control.abort()
                    return
                except Exception:
                    control.cancel("resource_control_unavailable")
                    control.abort()
                    return

        heartbeat_context = copy_context()
        heartbeat = threading.Thread(
            target=heartbeat_context.run,
            args=(renew,),
            name="docmind-model-heartbeat",
            daemon=True,
        )
        failed = False
        heartbeat_started = False
        try:
            heartbeat.start()
            heartbeat_started = True
            control.checkpoint()
            yield lease
            control.checkpoint()
        except BaseException:
            failed = True
            raise
        finally:
            # True joins: an abort closer may still be running. Retain authority
            # until its owner, the native provider and all guardians have ended.
            stop.set()
            if heartbeat_started:
                heartbeat.join()
            guardian.join()
            control.unregister_guard(lease_guard)
            try:
                lease.release()
            except ResourceError as exc:
                if not failed:
                    _resource_cancel(control, exc)
            if not failed:
                # A guardian may have cancelled after the last body checkpoint
                # but before its true join. Standalone callers must see it too.
                control.checkpoint_limits()


def _resource_cancel_quiet(control, error):
    try:
        _resource_cancel(control, error)
    except RequestCancelled:
        pass
