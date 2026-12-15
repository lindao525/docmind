"""Cancellation must stop paid stages while each owned reservation is finalized."""

import threading
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import httpx2
import pytest
from test_dashscope import adapter
from test_reranking import BudgetDouble as RerankBudgetDouble
from test_retrieval_organizer import candidate

from app.config import Settings
from app.request_control import RequestCancelled, RequestControl, request_control_scope
from app.reranking.dashscope import DashScopeReranker


class BlockedBody(httpx2.SyncByteStream):
    def __init__(self):
        self.reading = threading.Event()
        self.closed = threading.Event()

    def __iter__(self):
        self.reading.set()
        assert self.closed.wait(5), "the controller must close the active response"
        raise httpx2.ReadError("fixture interrupted read")
        yield b""  # pragma: no cover -- identifies a streaming iterator

    def close(self):
        self.closed.set()


def test_pre_cancelled_embedding_creates_no_reservation_or_http_request():
    provider, budget = adapter(lambda request: pytest.fail("cancelled request sent HTTP"))
    control = RequestControl(30)
    control.cancel()
    try:
        with request_control_scope(control), pytest.raises(RequestCancelled):
            provider.embed(("fixture",), "query")
        assert budget.reserved == budget.finished == []
    finally:
        provider.close()


def test_cancellation_between_reservation_and_io_finalizes_exactly_once():
    provider, budget = adapter(lambda request: pytest.fail("cancelled request sent HTTP"))
    control = RequestControl(30)
    reserve = budget.reserve

    def reserve_then_cancel(*args):
        identifier = reserve(*args)
        control.cancel()
        return identifier

    budget.reserve = reserve_then_cancel
    try:
        with request_control_scope(control), pytest.raises(RequestCancelled):
            provider.embed(("fixture",), "query")
        assert len(budget.reserved) == len(budget.finished) == 1
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


def test_guard_failure_after_reservation_still_finalizes_exactly_once():
    provider, budget = adapter(lambda request: pytest.fail("denied request sent HTTP"))
    control = RequestControl(30)
    reserve = budget.reserve

    def denied():
        raise RuntimeError("fixture lifecycle guard denied")

    def reserve_then_change_guard(*args):
        identifier = reserve(*args)
        control.set_guard(denied)
        return identifier

    budget.reserve = reserve_then_change_guard
    try:
        with request_control_scope(control), pytest.raises(RuntimeError, match="guard denied"):
            provider.embed(("fixture",), "query")
        assert len(budget.reserved) == len(budget.finished) == 1
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


def test_embedding_mid_read_abort_retains_uncertain_allowance_without_retry():
    body, calls = BlockedBody(), []

    def handler(request):
        calls.append(request.url.path)
        return httpx2.Response(200, stream=body)

    provider, budget = adapter(handler)
    control = RequestControl(30)

    def work():
        with request_control_scope(control):
            provider.embed(("fixture",), "query")
            pytest.fail("cancelled embedding returned")

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(work)
            assert body.reading.wait(3)
            control.cancel()
            control.abort()
            with pytest.raises(RequestCancelled):
                future.result(timeout=3)
        assert len(calls) == len(budget.reserved) == len(budget.finished) == 1
        assert budget.finished[0][1:] == (None, False)
        assert body.closed.is_set()
    finally:
        body.close()
        provider.close()


def test_validated_embedding_usage_settles_before_late_cancel(monkeypatch):
    from app.embeddings.dashscope import validate_response

    body = {
        "usage": {"total_tokens": 6},
        "output": {"embeddings": [{"text_index": 0, "embedding": [1.0] * 1024}]},
    }
    provider, budget = adapter(lambda request: httpx2.Response(200, json=body))
    control = RequestControl(30)

    def validate_and_cancel(*args):
        validate_response(*args)
        control.cancel()

    monkeypatch.setattr("app.embeddings.dashscope.validate_response", validate_and_cancel)
    try:
        with request_control_scope(control), pytest.raises(RequestCancelled):
            provider.embed(("fixture",), "query")
        assert len(budget.finished) == 1 and budget.finished[0][1:] == (6, True)
    finally:
        provider.close()


def test_rerank_abort_owns_slot_until_worker_exits_and_retains_allowance(monkeypatch):
    RerankBudgetDouble.records = []
    monkeypatch.setattr("app.reranking.dashscope.RerankBudget", RerankBudgetDouble)
    body, calls = BlockedBody(), []

    def handler(request):
        calls.append(request.url.path)
        return httpx2.Response(200, stream=body)

    settings = Settings(
        _env_file=None,
        model_api_host="https://dashscope.aliyuncs.com",
        model_api_key="fixture-secret",
        rerank_max_parallel=1,
    )
    reranker = DashScopeReranker(None, settings, httpx2.MockTransport(handler))
    control = RequestControl(30)

    def work():
        with request_control_scope(control):
            reranker.rerank("fixture", [candidate("fixture")], uuid4())

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(work)
            assert body.reading.wait(3)
            control.cancel()
            assert not reranker.slots.acquire(blocking=False)
            control.abort()
            with pytest.raises(RequestCancelled):
                future.result(timeout=3)
        assert reranker.slots.acquire(blocking=False)
        reranker.slots.release()
        assert len(calls) == len(RerankBudgetDouble.records) == 1
        record = RerankBudgetDouble.records[0]
        assert record["usage"] is None
        assert record["outcome"]["error_code"] == "stream_cancelled"
        assert record["outcome"]["output_valid"] is False
    finally:
        body.close()
