"""Signed exact reuse with Redis control fencing and cooperative singleflight."""

import hashlib
import hmac
import json
import math
import threading
from contextlib import ExitStack
from contextvars import copy_context
from datetime import UTC, datetime
from time import monotonic, time
from uuid import uuid4

from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError

from app.answer_cache.models import CacheEnvelope, CacheMetadata, CacheProvenance
from app.answer_cache.storage import CacheCorrupt, CacheUnavailable, RedisAnswerStorage
from app.database import ModelCallRow
from app.errors import APIError
from app.observability.core import emit_event, increment, operation
from app.request_control import checkpoint, current_control


def _canonical(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("utf-8")


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError("Duplicate key")
        value[key] = item
    return value


def _error(code="cache_corrupt"):
    messages = {
        "cache_corrupt": "缓存完整性或来源回执核对失败，请明确刷新后重试。",
        "cache_fill_busy": "相同问题正在生成，等待已达上限，请稍后重试。",
        "cache_lease_lost": "缓存生成租约已失效，本次请求已停止。",
        "resource_control_unavailable": "共享资源控制暂不可用，已停止本次请求。",
    }
    return APIError(503, code, messages[code])


def verify_origin_receipts(answer, database):
    """Prove each historical receipt belongs to the original charged request."""
    if database is None:
        raise _error()
    receipts = [answer.generation, answer.verification]
    receipts += [answer.retrieval.query_rewrite, answer.retrieval.reranking]
    used = set()
    try:
        with database.sessions() as session:
            for receipt in receipts:
                if receipt is None:
                    continue
                identifier = receipt.model_call_id
                if identifier is None or identifier in used or receipt.model_requests != 1:
                    raise _error()
                used.add(identifier)
                row = session.get(ModelCallRow, identifier)
                operation = "rerank" if receipt is answer.retrieval.reranking else "generation"
                if (
                    row is None
                    or row.job_id != answer.request_id
                    or row.operation != operation
                    or row.status != "succeeded"
                    or row.model != receipt.model
                    or row.profile_sha256 != receipt.profile_sha256
                ):
                    raise _error()
                details = row.details
                if details.get("provider_request_id") != receipt.provider_request_id:
                    raise _error()
                if operation == "generation":
                    expected = {
                        "prompt_version": receipt.prompt_version,
                        "prompt_sha256": receipt.prompt_sha256,
                        "input_bytes": receipt.input_bytes,
                        "max_output_tokens": receipt.max_output_tokens,
                        "input_tokens": receipt.input_tokens,
                        "output_tokens": receipt.output_tokens,
                        "finish_reason": "stop",
                        "output_valid": True,
                        "usage_complete": True,
                    }
                    if (
                        any(details.get(k) != v for k, v in expected.items())
                        or row.reported_tokens != receipt.input_tokens + receipt.output_tokens
                    ):
                        raise _error()
                    if receipt is answer.generation:
                        if details.get("delivery_decision") not in {
                            "delivered",
                            "pending_delivery",
                            "server_handed_off",
                        } or details.get("verification_call_id") != str(
                            answer.verification.model_call_id
                        ):
                            raise _error()
                else:
                    expected = {
                        "input_sha256": receipt.input_sha256,
                        "input_bytes": receipt.input_bytes,
                        "candidate_count": receipt.candidate_count,
                        "document_count": receipt.document_count,
                    }
                    if (
                        any(details.get(k) != v for k, v in expected.items())
                        or row.reported_tokens != receipt.input_tokens
                        or details.get("reservation_exceeded") is not False
                    ):
                        raise _error()
    except SQLAlchemyError as exc:
        raise _error("resource_control_unavailable") from exc


class AnswerCache:
    def __init__(self, settings, controller, storage=None, *, database=None, origin_validator=None):
        self.settings, self.controller, self.database = settings, controller, database
        self.storage = storage if storage is not None else RedisAnswerStorage(settings)
        secret = settings.answer_cache_secret
        secret = secret.get_secret_value() if hasattr(secret, "get_secret_value") else secret
        self.secret = secret.encode() if isinstance(secret, str) else secret
        if not self.secret or len(self.secret) < 32:
            raise ValueError("Answer cache requires a dedicated secret of at least 32 bytes")
        self.signing_key = hmac.digest(self.secret, b"docmind-answer-cache-body-v1", "sha256")
        self.origin_validator = origin_validator or (
            lambda response: verify_origin_receipts(response, self.database)
        )
        self.ttl = settings.answer_cache_ttl_seconds
        self.max_bytes = settings.answer_cache_max_value_bytes
        self.lease_ms = int(getattr(settings, "answer_cache_lease_seconds", 30) * 1000)
        self.heartbeat = getattr(settings, "answer_cache_heartbeat_seconds", 5)
        self.wait_seconds = getattr(settings, "answer_cache_wait_seconds", 30)
        self.poll_seconds = getattr(settings, "answer_cache_poll_seconds", 0.05)

    def _control(self, method, *args):
        # Deliberately no retry of an ambiguous lock, renewal or publish result.
        try:
            return getattr(self.controller, method)(*args)
        except APIError:
            raise
        except Exception as exc:
            raise _error("resource_control_unavailable") from exc

    def close(self):
        self.storage.close()

    def _validate(self, snapshot, response):
        if (
            response.status != "answered"
            or response.reason is not None
            or response.generation is None
            or response.verification is None
            or not response.claims
            or not response.citations
            or response.support_check.get("stage") != "auxiliary_model_checked"
        ):
            raise _error()
        snapshot.validate_hit(response)
        self.origin_validator(response)

    def _encode(self, snapshot, digest, owner, response):
        now = time()
        payload = CacheEnvelope(
            snapshot_fingerprint=snapshot.fingerprint,
            logical_digest=digest,
            owner=owner,
            origin_request_id=str(response.request_id),
            created_at=now,
            expires_at=now + self.ttl,
            response=response.model_dump(mode="json"),
        ).model_dump()
        payload["response"].pop("cache", None)
        signature = hmac.new(self.signing_key, _canonical(payload), hashlib.sha256).hexdigest()
        raw = _canonical({"payload": payload, "signature": signature})
        return raw

    def _decode(self, raw, snapshot, digest, owner):
        from app.generation.models import AnswerResponse

        try:
            if len(raw) > self.max_bytes:
                raise ValueError("oversize")
            wrapped = json.loads(raw, object_pairs_hook=_unique)
            if set(wrapped) != {"payload", "signature"}:
                raise ValueError("wrapper")
            expected = hmac.new(
                self.signing_key, _canonical(wrapped["payload"]), hashlib.sha256
            ).hexdigest()
            if not hmac.compare_digest(expected, wrapped["signature"]):
                raise ValueError("signature")
            envelope = CacheEnvelope.model_validate(wrapped["payload"])
            now = time()
            if (
                envelope.snapshot_fingerprint != snapshot.fingerprint
                or envelope.logical_digest != digest
                or envelope.owner != owner
                or not math.isfinite(envelope.created_at)
                or not math.isfinite(envelope.expires_at)
                or envelope.created_at > now + 1
                or not 0 < envelope.expires_at - envelope.created_at <= self.ttl
            ):
                raise ValueError("scope")
            response = AnswerResponse.model_validate(envelope.response)
            if str(response.request_id) != envelope.origin_request_id:
                raise ValueError("origin")
            if response.retrieval.request_id != response.request_id:
                raise ValueError("retrieval origin")
            if envelope.expires_at <= now:
                return None
            self._validate(snapshot, response)
            return response, envelope
        except APIError:
            raise
        except (
            ValueError,
            TypeError,
            KeyError,
            UnicodeError,
            RecursionError,
            ValidationError,
            AttributeError,
        ) as exc:
            raise _error() from exc

    def _lookup(self, snapshot, digest):
        owner = self._control("get_pointer", digest)
        if owner is None:
            return None
        try:
            raw = self.storage.get(digest, owner)
        except CacheCorrupt as exc:
            raise _error() from exc
        # Eviction and ordinary expiration are harmless misses.
        return None if raw is None else self._decode(raw, snapshot, digest, owner)

    def begin(self, snapshot, request_id, mode="use"):
        with operation("answer_cache.access", stage="cache") as span:
            try:
                session = self._begin(snapshot, request_id, mode)
            except BaseException:
                increment("cache_accesses", cache_state="error", outcome="error")
                raise
            # Metadata is constructed here from a closed set of internal decisions.
            span.set_attributes(
                cache_state=session.metadata.state, cache_reason=session.metadata.reason
            )
            span.set_outcome(
                "skipped" if session.metadata.state == "bypass" else session.metadata.state
            )
            increment(
                "cache_accesses",
                cache_state=session.metadata.state,
                cache_reason=session.metadata.reason,
                outcome="ok",
            )
            emit_event(
                "cache_access",
                cache_state=session.metadata.state,
                cache_reason=session.metadata.reason,
                outcome="ok",
            )
            return session

    def _begin(self, snapshot, request_id, mode="use"):
        if mode not in {"use", "refresh", "bypass"}:
            raise ValueError("Unknown cache mode")
        snapshot.guard()
        checkpoint()
        digest = snapshot.key_digest(self.secret)
        session = CacheSession(self, snapshot, digest, request_id)
        if mode == "bypass":
            session.metadata = CacheMetadata(state="bypass", reason="explicit_bypass")
            return session
        before = None
        try:
            if mode == "use":
                hit = self._lookup(snapshot, digest)
                if hit is not None:
                    session.set_hit(*hit)
                    return session
            else:
                # Refresh ignores corrupt bodies but still uses the durable coordinator.
                before = self._control("get_pointer", digest)
            deadline = monotonic() + self.wait_seconds
            with ExitStack() as wait_stack:
                wait_span = None
                while True:
                    snapshot.guard()
                    checkpoint()
                    if self._control("lock", digest, session.owner, self.lease_ms):
                        session.is_leader = True
                        # A winner can publish between our miss and lock acquisition.
                        if mode == "use" or self._control("get_pointer", digest) != before:
                            hit = self._lookup(snapshot, digest)
                            if hit is not None:
                                session.close()
                                session.set_hit(*hit)
                                return session
                        session.metadata = CacheMetadata(
                            state="miss",
                            reason=("explicit_refresh" if mode == "refresh" else "not_found"),
                        )
                        session.start_heartbeat()
                        return session
                    if wait_span is None:
                        wait_span = wait_stack.enter_context(
                            operation("answer_cache.wait", stage="cache", cache_state="wait")
                        )
                    if mode == "use":
                        hit = self._lookup(snapshot, digest)
                    else:
                        pointer = self._control("get_pointer", digest)
                        hit = self._lookup(snapshot, digest) if pointer != before else None
                    if hit is not None:
                        session.set_hit(*hit)
                        return session
                    if monotonic() >= deadline:
                        raise _error("cache_fill_busy")
                    control = current_control()
                    remaining = max(0, deadline - monotonic())
                    delay = min(self.poll_seconds, remaining)
                    if control is not None:
                        control.cancel_event.wait(min(delay, control.remaining_seconds()))
                    else:
                        threading.Event().wait(delay)
        except CacheUnavailable:
            # Only evictable body storage may be bypassed. The coordinator remains mandatory.
            if session.is_leader:
                session.close()
            session.metadata = CacheMetadata(state="bypass", reason="cache_unavailable")
            return session
        except BaseException:
            if session.is_leader:
                session.close(suppress_errors=True)
            raise


class CacheSession:
    def __init__(self, cache, snapshot, digest, request_id):
        self.cache, self.snapshot, self.digest = cache, snapshot, digest
        self.request_id, self.owner = request_id, uuid4().hex
        self.is_leader = False
        self.hit_response = None
        self.metadata = CacheMetadata(state="miss", reason="not_found")
        self._stop = threading.Event()
        self._thread = None
        self._lost = threading.Event()
        self._lease_mutex = threading.RLock()
        self._guard_token = None
        self._closed = False
        self._control = current_control()

    def set_hit(self, response, envelope):
        self.snapshot.guard()
        checkpoint()
        provenance = CacheProvenance(
            origin_request_id=response.request_id,
            generation=response.generation,
            verification=response.verification,
            query_rewrite=response.retrieval.query_rewrite,
            reranking=response.retrieval.reranking,
            retrieval_model_requests=response.retrieval.model_requests,
            retrieval_model_input_tokens=response.retrieval.model_input_tokens,
        )
        self.metadata = CacheMetadata(
            state="hit",
            reason="exact_match",
            new_model_requests=0,
            created_at=datetime.fromtimestamp(envelope.created_at, UTC),
            age_seconds=max(0, time() - envelope.created_at),
            origin_digest=hmac.new(
                self.cache.signing_key, str(response.request_id).encode(), hashlib.sha256
            ).hexdigest(),
            provenance=provenance,
        )
        retrieval = response.retrieval.model_copy(
            deep=True,
            update={
                "request_id": self.request_id,
                "model_requests": 0,
                "model_input_tokens": 0,
                "query_rewrite": None,
                "reranking": None,
            },
        )
        self.hit_response = response.model_copy(
            deep=True,
            update={
                "request_id": self.request_id,
                "generation": None,
                "verification": None,
                "retrieval": retrieval,
                "cache": self.metadata,
            },
        )

    def start_heartbeat(self):
        # A successful SET NX is not enough: check ownership synchronously before
        # returning the leader to a pipeline that can reserve a paid model call.
        self.ensure_lease()
        if self._control is not None:
            self._guard_token = self._control.add_guard(self.ensure_lease)
        context = copy_context()
        self._thread = threading.Thread(
            target=lambda: context.run(self._heartbeat),
            name="docmind-answer-cache-lease",
            daemon=True,
        )
        self._thread.start()

    def _heartbeat(self):
        while not self._stop.wait(self.cache.heartbeat):
            try:
                self.ensure_lease()
            except APIError:
                return

    def ensure_lease(self):
        failure = None
        # Serialize heartbeat and paid-boundary checks. An unknown renewal can
        # never be followed by a second successful renewal that restores authority.
        with self._lease_mutex:
            if self._lost.is_set():
                raise _error("cache_lease_lost")
            if not self.is_leader:
                return
            try:
                retained = self.cache._control(
                    "lock_renew", self.digest, self.owner, self.cache.lease_ms
                )
                if not retained:
                    failure = _error("cache_lease_lost")
            except APIError as exc:
                failure = exc
            if failure is not None:
                self._lost.set()
                self._stop.set()
        if failure is not None:
            if self._control is not None:
                self._control.cancel(
                    "resource_control_unavailable"
                    if failure.code == "resource_control_unavailable"
                    else "cache_fill_lost"
                )
                self._control.abort()
            raise failure

    def decorate(self, response):
        self.ensure_lease()
        requests = response.retrieval.model_requests
        requests += sum(
            r.model_requests for r in (response.generation, response.verification) if r is not None
        )
        self.metadata = self.metadata.model_copy(update={"new_model_requests": requests})
        return response.model_copy(update={"cache": self.metadata})

    def store(self, response):
        with operation("answer_cache.store", stage="cache") as span:
            result = self._store(response)
            span.set_attributes(cache_state=self.metadata.state, cache_reason=self.metadata.reason)
            span.set_outcome("ok" if self.metadata.reason == "stored" else "skipped")
            return result

    def _store(self, response):
        self.ensure_lease()
        if not self.is_leader:
            return self.decorate(response)
        self.snapshot.recheck(response)
        checkpoint()
        if response.status != "answered":
            self.metadata = CacheMetadata(state="miss", reason="not_cacheable")
            return self.decorate(response)
        self.cache._validate(self.snapshot, response)
        raw = self.cache._encode(self.snapshot, self.digest, self.owner, response)
        if len(raw) > self.cache.max_bytes:
            self.metadata = CacheMetadata(state="bypass", reason="value_too_large")
            return self.decorate(response)
        try:
            if not self.cache.storage.put(self.digest, self.owner, raw, self.cache.ttl):
                raise _error()
        except CacheUnavailable:
            self.metadata = CacheMetadata(state="bypass", reason="cache_unavailable")
            return self.decorate(response)
        except CacheCorrupt as exc:
            raise _error() from exc
        self.ensure_lease()
        self.snapshot.recheck(response)
        checkpoint()
        try:
            published = self.cache._control(
                "publish", self.digest, self.owner, self.owner, self.cache.ttl * 1000
            )
        except APIError:
            # The publish may have executed before a connection failure. This
            # owner can never recover authority or replay an ambiguous command.
            self._lost.set()
            self._stop.set()
            raise
        if not published:
            self._lost.set()
            self._stop.set()
            raise _error("cache_lease_lost")
        self.metadata = CacheMetadata(state="miss", reason="stored")
        return self.decorate(response)

    def close(self, *, suppress_errors=False):
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._thread is not None and self._thread.ident is not None:
            # A resource closer or renewal may still be running. Never release capacity early.
            self._thread.join()
        if self._control is not None and self._guard_token is not None:
            # Retirement waits for guards already copied by another worker.
            # No renew callback may run after the owner lock has been released.
            self._control.unregister_guard(self._guard_token)
            self._guard_token = None
        if self.is_leader:
            self.is_leader = False
            try:
                self.cache._control("lock_release", self.digest, self.owner)
            except APIError:
                if not suppress_errors:
                    raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        if exc_type is None:
            try:
                self.ensure_lease()
            except BaseException:
                self.close(suppress_errors=True)
                raise
        self.close(suppress_errors=exc_type is not None)
        if exc_type is None:
            self.ensure_lease()
