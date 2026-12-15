"""Bounded SSE transport around the authoritative synchronous answer pipeline.

Worker, guard and abort pools are separate. An admission remains owned until the
response, actual worker and every close/guard operation have all finished. A
cancelled asyncio waiter is never mistaken for a terminated Python thread.
"""

import asyncio
import json
import logging
import threading
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import copy_context
from time import monotonic
from uuid import uuid4

from starlette.responses import Response

from app.access.context import current_scope
from app.errors import APIError
from app.observability.core import current_request_id, increment, observe, operation
from app.observability.middleware import current_http_observation
from app.request_control import RequestCancelled, RequestControl, request_control_scope

logger = logging.getLogger(__name__)
_SAFE_FAILURES = {
    "budget_exceeded": "模型调用超过预算，本次回答已终止。",
    "generation_transport": "模型连接失败或超时，本次回答未完成。",
    "generation_stream_incomplete": "模型流意外中断，本次回答未完成。",
    "generation_stream_protocol": "模型流不符合约定，本次回答已终止。",
    "generation_response_size": "模型响应超过限制，本次回答已终止。",
    "generation_provider_response": "模型响应无效，本次回答已终止。",
    "generation_invalid_output": "模型回答未通过结构核对，本次回答已终止。",
    "generation_invalid_citation": "模型引用未通过核对，本次回答已终止。",
    "generation_finish_rejected": "模型未正常完成回答。",
    "generation_receipt_invalid": "模型回执未通过核对，本次回答已终止。",
    "support_invalid_output": "支持度核对未正常完成，本次回答已终止。",
    "generation_storage_unavailable": "问答账本或存储暂不可用。",
    "generation_input_budget": "模型输入超过本次预算，本次回答已终止。",
    "generation_input_too_long": "模型输入超过限制，本次回答已终止。",
    "generation_profile_changed": "模型配置发生变化，本次回答已终止。",
    "generation_busy": "问答并发达到当前上限，请稍后提交新请求。",
    "resource_rate_limited": "请求频率超过共享配额，请稍后提交新请求。",
    "resource_capacity_exceeded": "共享处理容量已满，请稍后提交新请求。",
    "resource_unavailable": "共享资源控制暂不可用，本次回答已终止。",
    "resource_state_corrupt": "共享资源控制状态异常，本次回答已终止。",
    "resource_control_unavailable": "共享资源控制暂不可用，本次回答已终止。",
    "resource_lease_lost": "共享资源租约已失效，本次回答已终止。",
    "cache_corrupt": "缓存完整性核对失败，请明确刷新后提交新请求。",
    "cache_fill_busy": "相同问题正在生成，等待已达上限，请稍后提交新请求。",
    "cache_lease_lost": "缓存计算所有权已失效，本次回答已终止。",
}


class _Completion:
    """Awaitable observation; cancellation cannot stop its actual cleanup thread."""

    def __init__(self, future):
        self.future = future

    def __await__(self):
        return asyncio.shield(asyncio.wrap_future(self.future)).__await__()

    def done(self):
        return self.future.done()


class _TransportStopped(Exception):
    """An ASGI send failed; the stream cannot safely append another event."""


def _failure(exc):
    # Messages and exception reprs from providers, SQL or guards are never public.
    if isinstance(exc, RequestCancelled):
        return exc.code, exc.message
    if isinstance(exc, APIError) and exc.status_code in (401, 403, 404, 409):
        return "stream_access_changed", "来源或访问权限已发生变化，本次回答已终止。"
    if isinstance(exc, APIError) and exc.code in _SAFE_FAILURES:
        return exc.code, _SAFE_FAILURES[exc.code]
    return "stream_failed", "本次流式回答未能完成，请稍后重试。"


class StreamSession:
    def __init__(self, manager, service, body, request_id, admission, control):
        self.manager, self.service, self.body = manager, service, body
        self.request_id, self.admission, self.control = request_id, admission, control
        self.context = copy_context()
        self.loop = asyncio.get_running_loop()
        self.wakeup = asyncio.Event()
        self.condition = threading.Condition()
        self.lifecycle = threading.Lock()
        self.sealed = False
        self.queue = deque()
        self.queued_bytes = 0
        self.terminal = None
        self.worker = None
        self.operations: list[Future] = []
        self.abort_future = None
        self.sequence = 0
        self.event_count = 0
        self.total_bytes = 0
        self.response_finished = False
        self.response_started = False
        self.closed = asyncio.Event()
        self.cleanup = None
        self.result = None
        self.delivery = "not_handed_off"
        self.observation = current_http_observation()
        self.started_at = monotonic()
        self.first_draft_handed_off = False

    def outcome(self, value):
        if self.observation is not None:
            if value == "cancelled" and self.observation.stream_outcome in {
                "disconnected",
                "slow_consumer",
            }:
                return
            self.observation.finish_stream(value)

    def abort(self):
        with operation("stream.abort"):
            self.control.abort()

    def _signal(self):
        try:
            self.loop.call_soon_threadsafe(self.wakeup.set)
        except RuntimeError:
            # The process is exiting; active admissions still prevent reuse.
            pass

    def cancel(self, reason="stream_cancelled"):
        with self.lifecycle:
            if self.sealed:
                return
            self.control.cancel(reason)
            if self.abort_future is None:
                self.abort_future = self.manager.aborts.submit(self.context.copy().run, self.abort)
        with self.condition:
            self.condition.notify_all()
        self.wakeup.set()

    def enqueue(self, event, payload):
        self.control.checkpoint()
        if event == "draft_delta":
            if not self.manager.settings.stream_draft_enabled:
                return
            if set(payload) != {"text"} or not isinstance(payload["text"], str):
                raise ValueError("Invalid draft event")
            payload = {"text": payload["text"], "unverified": True}
        elif event == "progress":
            stage = payload.get("stage")
            if (
                not isinstance(stage, str)
                or not stage
                or len(stage) > 80
                or not stage.isascii()
                or not all(char.isalnum() or char == "_" for char in stage)
                or any(
                    not isinstance(key, str)
                    or len(key) > 80
                    or not key.isascii()
                    or not all(char.isalnum() or char == "_" for char in key)
                    or type(value) is not int
                    or value < 0
                    for key, value in payload.items()
                    if key != "stage"
                )
            ):
                raise ValueError("Progress must contain only stage and counts")
        else:
            raise ValueError("Unsupported worker event")
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        size = len(encoded) + 256
        limits = self.manager.settings
        if size > limits.stream_max_event_bytes or size > limits.stream_queue_bytes:
            raise ValueError("Stream event exceeds limit")
        until = monotonic() + limits.stream_slow_consumer_seconds
        while True:
            # A checkpoint can query the database. Never hold the queue lock
            # during it: the async consumer only takes this lock for O(1) work.
            self.control.checkpoint()
            with self.condition:
                if self.terminal is not None:
                    return
                if (
                    len(self.queue) < limits.stream_queue_events
                    and self.queued_bytes + size <= limits.stream_queue_bytes
                ):
                    self.queue.append((event, payload, size))
                    self.queued_bytes += size
                    break
                remaining = until - monotonic()
                if remaining <= 0:
                    self.control.cancel("stream_slow_consumer")
                else:
                    self.condition.wait(min(0.05, remaining))
        self._signal()

    def finish(self, result=None, error=None):
        with self.condition:
            if error is not None:
                self.queue.clear()
                self.queued_bytes = 0
            self.terminal = (result, error)
            self.condition.notify_all()
        self._signal()

    def take(self):
        with self.condition:
            if self.queue:
                event, payload, size = self.queue.popleft()
                self.queued_bytes -= size
                self.condition.notify_all()
                return event, payload
            if self.terminal is not None:
                return "terminal", self.terminal
        return None

    def encode(self, event, payload):
        # Preparing a candidate must not consume an ID or any output allowance:
        # serialization, quotas or the immediately following guard can reject it.
        sequence = self.sequence + 1
        data = {
            "schema_version": "1",
            "request_id": str(self.request_id),
            "sequence": sequence,
            **payload,
        }
        frame = (
            f"id: {sequence}\nevent: {event}\ndata: "
            + json.dumps(data, ensure_ascii=False, separators=(",", ":"))
            + "\n\n"
        ).encode()
        limits = self.manager.settings
        # A producer can never consume the space reserved for fixed error + done.
        remaining_events = 0 if event == "done" else 1 if event in ("final", "error") else 2
        remaining_bytes = remaining_events * 1024
        if (
            len(frame) > limits.stream_max_event_bytes
            or self.event_count + 1 + remaining_events > limits.stream_max_events
            or self.total_bytes + len(frame) + remaining_bytes > limits.stream_max_total_bytes
        ):
            raise ValueError("Stream output exceeds limit")
        return frame

    def commit(self, encoded):
        """Commit only an event successfully handed to the ASGI server."""
        self.sequence += 1
        self.event_count += 1
        self.total_bytes += len(encoded)

    def submit(self, pool, function, *args):
        # A Context cannot be entered concurrently. Each operation gets a copy.
        with self.lifecycle:
            if self.response_finished:
                raise RequestCancelled()
            operation = pool.submit(self.context.copy().run, function, *args)
            self.operations.append(operation)
        return operation

    async def check_delivery(self):
        self.check_limits()

        def check():
            with request_control_scope(self.control), operation("stream.guard"):
                self.control.checkpoint()
                check_delivery = getattr(self.service, "check_delivery", None)
                if self.result is not None and check_delivery is not None:
                    check_delivery(self.result, self.admission)

        await self.await_operation(self.submit(self.manager.guards, check))

    def check_limits(self):
        """Time and cancellation checks only; this must never consult a DB guard."""
        self.control.checkpoint_limits()

    async def await_operation(self, operation):
        future = asyncio.wrap_future(operation)

        def observe(completed):
            if not completed.cancelled():
                completed.exception()

        # A deadline can stop awaiting while its synchronous guard still runs.
        # Observe that later exception without exposing it or cancelling the work.
        future.add_done_callback(observe)
        while not future.done():
            self.check_limits()
            await asyncio.wait((future,), timeout=0.05)
        self.check_limits()
        return future.result()

    def start(self):
        def work():
            with request_control_scope(self.control):
                try:
                    self.control.checkpoint()
                    self.result = self.service.answer_stream(
                        self.body,
                        request_id=self.request_id,
                        admission=self.admission,
                        on_event=self.enqueue,
                        draft_enabled=self.manager.settings.stream_draft_enabled,
                    )
                    self.control.checkpoint()
                    self.finish(result=self.result)
                except Exception as exc:
                    self.finish(error=exc)

        self.worker = self.submit(self.manager.workers, work)

    def retire(self):
        with self.lifecycle:
            if self.cleanup is not None:
                return
            self.response_finished = True
            self.cleanup = _Completion(
                self.manager.reapers.submit(self.context.copy().run, self._settle)
            )

    def _settle(self):
        with operation("stream.cleanup"):
            self._settle_owned()
        # Publish idle only after the cleanup span has ended. Deferred resource
        # close includes flushing telemetry and must not overtake this span.
        with self.manager.lock:
            self.manager.sessions.discard(self)
        try:
            self.loop.call_soon_threadsafe(self.closed.set)
        except RuntimeError:
            pass
        self.manager._idle()

    def _settle_owned(self):
        # This bounded reaper remains alive even after the ASGI event loop exits.
        # It waits on actual concurrent futures, never cancelled asyncio wrappers.
        pending = list(self.operations)
        for pending_operation in pending:
            try:
                pending_operation.result()
            except Exception:
                pass
        # All resource-owning workers and consumer guards are now truly finished.
        # Seal registration/cancellation atomically, then settle the latest abort
        # future (including one installed after the initial operation snapshot).
        with self.lifecycle:
            if self.abort_future is None:
                self.abort_future = self.manager.aborts.submit(self.context.copy().run, self.abort)
            self.sealed = True
            abort = self.abort_future
        abort.result()
        if self.result is not None:
            try:
                with operation("stream.delivery", delivery=self.delivery):
                    self.service.record_delivery(self.result, self.delivery)
            except Exception:
                logger.error("stream_delivery_record_failed")
        self.admission.release()


class AnswerStreamManager:
    def __init__(self, settings):
        self.settings = settings
        capacity = (
            settings.resource_local_max_requests
            if getattr(settings, "resource_enabled", False)
            else settings.generation_max_parallel
        )
        self.workers = ThreadPoolExecutor(capacity, thread_name_prefix="answer-stream")
        self.guards = ThreadPoolExecutor(capacity, thread_name_prefix="answer-guard")
        self.aborts = ThreadPoolExecutor(capacity, thread_name_prefix="answer-abort")
        self.reapers = ThreadPoolExecutor(capacity, thread_name_prefix="answer-reaper")
        self.lock = threading.Lock()
        self.sessions = set()
        self.accepting = True
        self.deferred_close = None
        self.deferred_close_task = None
        self.close_registered = False

    def close_when_idle(self, callback):
        """Retain owned resources until real thread termination, then close once."""
        with self.lock:
            if self.close_registered:
                raise RuntimeError("Deferred shutdown already registered")
            self.close_registered = True
            self.deferred_close = callback
        self._idle()

    def _idle(self):
        with self.lock:
            if self.sessions or self.deferred_close is None:
                return
            callback, self.deferred_close = self.deferred_close, None

        def close():
            try:
                callback()
            except Exception:
                logger.error("stream_deferred_resource_close_failed")
            finally:
                self._shutdown_pools()

        self.deferred_close_task = _Completion(self.reapers.submit(copy_context().run, close))

    def snapshot(self):
        with self.lock:
            return tuple(self.sessions)

    def _shutdown_pools(self):
        for pool in (self.workers, self.guards, self.aborts, self.reapers):
            pool.shutdown(wait=False, cancel_futures=False)

    async def prepare(self, service, body, *, receive=None, request_id=None):
        capacity = (
            self.settings.resource_local_max_requests
            if getattr(self.settings, "resource_enabled", False)
            else self.settings.generation_max_parallel
        )
        if not self.accepting or len(self.snapshot()) >= capacity:
            raise APIError(503, "generation_busy", "问答并发达到当前上限，请稍后重试。")
        request_id = request_id if request_id is not None else current_request_id() or uuid4()
        credential_expiry = current_scope().verified_credential_expires_at
        # reserve is a nonblocking semaphore operation; no DB/network work here.
        admission = service.reserve(request_id)
        control = RequestControl(
            self.settings.stream_total_timeout_seconds,
            credential_expires_at=credential_expiry,
            first_content_timeout_seconds=self.settings.stream_first_content_timeout_seconds,
            slow_consumer_seconds=self.settings.stream_slow_consumer_seconds,
        )
        session = StreamSession(self, service, body, request_id, admission, control)
        with self.lock:
            self.sessions.add(session)

        def preflight():
            with request_control_scope(control):
                control.checkpoint()
                prepare = getattr(service, "prepare_admission", None)
                if prepare is not None:
                    prepare(admission, body)
                service.preflight(body)
                control.checkpoint()

        async def listen_preflight():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    session.outcome("disconnected")
                    session.cancel()
                    return

        listener = asyncio.create_task(listen_preflight()) if receive is not None else None
        try:
            await session.await_operation(session.submit(self.workers, preflight))
            return AnswerStreamResponse(session)
        except RequestCancelled as exc:
            session.outcome("slow_consumer" if exc.code == "stream_slow_consumer" else "cancelled")
            session.cancel(exc.code)
            session.retire()
            raise APIError(exc.status_code, exc.code, exc.message) from exc
        except APIError:
            session.outcome("error")
            session.cancel()
            session.retire()
            raise
        except Exception as exc:
            session.outcome("error")
            session.cancel()
            session.retire()
            raise APIError(
                503, "stream_preflight_failed", "流式回答预检暂不可用，请稍后重试。"
            ) from exc
        except BaseException:
            session.outcome("cancelled")
            session.cancel()
            session.retire()
            raise
        finally:
            if listener is not None:
                listener.cancel()
                await asyncio.gather(listener, return_exceptions=True)

    async def shutdown(self):
        self.accepting = False
        for session in self.snapshot():
            session.cancel()
            if not session.response_started:
                session.retire()
        pending = [asyncio.create_task(session.closed.wait()) for session in self.snapshot()]
        if pending:
            _, unfinished = await asyncio.wait(
                pending, timeout=self.settings.stream_shutdown_timeout_seconds
            )
            if unfinished:
                for waiter in unfinished:
                    waiter.cancel()
                await asyncio.gather(*unfinished, return_exceptions=True)
                logger.error("stream_shutdown_incomplete_resources_retained")
                return False
        self._shutdown_pools()
        return True


class AnswerStreamResponse(Response):
    media_type = "text/event-stream"

    def __init__(self, session):
        self.session = session
        super().__init__(
            content=None,
            status_code=200,
            headers={
                "Cache-Control": "no-store",
                "X-Accel-Buffering": "no",
                "X-Request-ID": str(session.request_id),
            },
            media_type=self.media_type,
        )
        # A streaming body must not inherit Response's zero-length header.
        self.raw_headers = [(k, v) for k, v in self.raw_headers if k != b"content-length"]

    async def __call__(self, scope, receive, send):
        session = self.session
        session.response_started = True
        disconnected = asyncio.Event()

        async def listen():
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    disconnected.set()
                    session.outcome("disconnected")
                    session.cancel()
                    return

        async def watchdog():
            while True:
                session.check_limits()
                await asyncio.sleep(min(0.1, session.manager.settings.stream_heartbeat_seconds))

        async def transmit(message):
            if disconnected.is_set():
                raise RequestCancelled()
            try:
                await asyncio.wait_for(
                    send(message), timeout=session.manager.settings.stream_send_timeout_seconds
                )
            except TimeoutError as exc:
                session.outcome("slow_consumer")
                session.cancel("stream_slow_consumer")
                disconnected.set()
                raise _TransportStopped() from exc
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                session.outcome("disconnected")
                session.cancel()
                disconnected.set()
                raise _TransportStopped() from exc

        async def frame(event, payload):
            encoded = session.encode(event, payload)
            # Authorization and lifecycle are checked after serializing the actual
            # payload and immediately before its handoff to the ASGI server.
            if event in ("draft_delta", "final"):
                await session.check_delivery()
            await transmit({"type": "http.response.body", "body": encoded, "more_body": True})
            session.commit(encoded)
            # These timings measure successful ASGI handoff, never user reading.
            milestone = None
            if event in {"accepted", "final", "error"}:
                milestone = event
            elif event == "draft_delta" and not session.first_draft_handed_off:
                session.first_draft_handed_off = True
                milestone = "first_draft"
            if milestone is not None:
                increment("stream_events", event=milestone)
                observe("stream_event_duration", monotonic() - session.started_at, event=milestone)

        listener = asyncio.create_task(listen())
        watcher = asyncio.create_task(watchdog())
        terminal_sent = False
        try:
            await transmit(
                {"type": "http.response.start", "status": 200, "headers": self.raw_headers}
            )
            await frame(
                "accepted", {"draft_enabled": session.manager.settings.stream_draft_enabled}
            )
            session.start()
            while True:
                if watcher.done():
                    watcher.result()
                if disconnected.is_set():
                    raise RequestCancelled()
                item = session.take()
                if item is None:
                    session.wakeup.clear()
                    # Clear-before-recheck avoids losing a producer notification.
                    item = session.take()
                if item is None:
                    ready = asyncio.create_task(session.wakeup.wait())
                    finished, _ = await asyncio.wait(
                        (ready, listener, watcher),
                        timeout=session.manager.settings.stream_heartbeat_seconds,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not ready.done():
                        ready.cancel()
                        await asyncio.gather(ready, return_exceptions=True)
                    if not finished:
                        await transmit(
                            {
                                "type": "http.response.body",
                                "body": b": heartbeat\n\n",
                                "more_body": True,
                            }
                        )
                    continue
                event, payload = item
                if event == "terminal":
                    result, error = payload
                    if error is not None:
                        raise error
                    await frame("final", {"result": result.model_dump(mode="json")})
                    terminal_sent = True
                    session.delivery = "server_handed_off"
                    session.outcome("final")
                    await frame("done", {"outcome": "final"})
                    break
                await frame(event, payload)
            await transmit({"type": "http.response.body", "body": b"", "more_body": False})
            # Some ASGI servers report disconnect as soon as the last body is
            # handed off. A completed final/done sequence remains completed.
            session.outcome("final")
        except asyncio.CancelledError:
            session.outcome("cancelled")
            session.cancel()
            raise
        except _TransportStopped:
            session.cancel()
        except Exception as exc:
            if not disconnected.is_set():
                session.outcome(
                    "slow_consumer"
                    if isinstance(exc, RequestCancelled) and exc.code == "stream_slow_consumer"
                    else "cancelled"
                    if isinstance(exc, RequestCancelled)
                    else "error"
                )
            session.cancel(exc.code if isinstance(exc, RequestCancelled) else "stream_cancelled")
            if not terminal_sent and not disconnected.is_set():
                code, message = _failure(exc)
                original_status = getattr(exc, "status_code", 500)
                if type(original_status) is not int or not 400 <= original_status <= 599:
                    original_status = 500
                try:
                    await frame(
                        "error",
                        {
                            "code": code,
                            "message": message,
                            "original_status": original_status,
                            "retry_requires_new_request": True,
                            "discard_draft": True,
                        },
                    )
                    terminal_sent = True
                    await frame("done", {"outcome": "error"})
                    await transmit({"type": "http.response.body", "body": b"", "more_body": False})
                    session.outcome("error")
                except (Exception, asyncio.CancelledError):
                    pass
        finally:
            for task in (listener, watcher):
                task.cancel()
            await asyncio.gather(listener, watcher, return_exceptions=True)
            session.retire()
