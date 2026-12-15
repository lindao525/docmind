"""Retain request admission until its actual worker and transport cleanup finish."""

import logging
import threading
from contextvars import copy_context

from app.access.context import current_scope
from app.errors import APIError
from app.request_control import RequestCancelled, current_control
from app.resources.model_gate import ResourceAdmissionRejected
from app.resources.models import ResourceError, ResourceLeaseLost

logger = logging.getLogger(__name__)


class RequestLeaseOwner:
    def __init__(self, controller, settings, request_id, database=None):
        self.control = current_control()
        if self.control is None:
            raise ValueError("Request admission requires request_control_scope")
        self.stop = threading.Event()
        self.closed = False
        self.settings = settings
        self.guard_token = None
        self.heartbeat = None
        self.guardian = None
        self._started_threads = []
        try:
            self.lease = controller.acquire(
                current_scope(database),
                kind="request",
                request_id=request_id,
                wait_seconds=0,
                check=self.control.checkpoint,
            )
        except ResourceError as exc:
            raise ResourceAdmissionRejected(exc) from None
        try:
            self.guard_token = self.control.add_guard(self.check)
            self.heartbeat = self._thread("docmind-request-heartbeat", self._renew)
            self.guardian = self._thread("docmind-request-deadline", self._deadline)
            for thread in (self.heartbeat, self.guardian):
                thread.start()
                self._started_threads.append(thread)
        except BaseException as exc:
            # Admission cannot retain this partially constructed owner. Retire
            # every resource here, including a heartbeat started before failure.
            try:
                self.close()
            except Exception:
                logger.warning("request_resource_setup_cleanup_failed")
            if isinstance(exc, Exception):
                raise APIError(
                    503, "resource_control_unavailable", "共享资源控制暂不可用，已停止本次请求。"
                ) from exc
            raise

    @staticmethod
    def _thread(name, function):
        context = copy_context()
        thread = threading.Thread(target=context.run, args=(function,), name=name, daemon=True)
        return thread

    def _lost(self, error):
        self.control.cancel(
            "resource_lease_lost"
            if isinstance(error, ResourceLeaseLost)
            else "resource_control_unavailable"
        )
        self.control.abort()

    def check(self):
        try:
            self.lease.check()
        except ResourceError as exc:
            self._lost(exc)
            self.control.checkpoint_limits()

    def _renew(self):
        while not self.stop.wait(self.settings.resource_heartbeat_seconds):
            try:
                self.control.checkpoint()
                self.lease.renew()
            except RequestCancelled:
                self.control.abort()
                return
            except ResourceError as exc:
                self._lost(exc)
                return
            except APIError:
                self.control.cancel("resource_authority_lost")
                self.control.abort()
                return
            except Exception:
                self.control.cancel("resource_control_unavailable")
                self.control.abort()
                return

    def _deadline(self):
        while not self.stop.wait(0.025):
            try:
                self.control.checkpoint_limits()
            except RequestCancelled:
                self.control.abort()
                return

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.stop.set()
        # Neither a cancelled async waiter nor a lease TTL terminates these workers.
        try:
            for thread in self._started_threads:
                thread.join()
        finally:
            try:
                if self.guard_token is not None:
                    self.control.unregister_guard(self.guard_token)
            finally:
                try:
                    self.lease.release()
                except ResourceError:
                    # Authority is already gone; never retain local capacity forever.
                    logger.warning("request_resource_release_failed")
