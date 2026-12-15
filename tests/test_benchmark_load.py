"""Finite load-core tests use in-memory HTTP only; no service or paid calls."""

import asyncio
import json
from time import perf_counter
from uuid import UUID

import httpx2
import pytest

from app.benchmark import LoadPlan, RequestSpec, run_load, summarize
from app.benchmark import load as load_core

REQUEST_ID = "00000000-0000-4000-8000-000000000024"
CANARY = "private-question-answer-token"


def result():
    return {
        "request_id": REQUEST_ID,
        "status": "insufficient_evidence",
        "answer": CANARY,
        "citations": [],
        "generation": None,
        "retrieval": {
            "request_id": REQUEST_ID,
            "question": CANARY,
            "status": "no_candidates",
            "evidence": [],
            "context": "",
            "context_chars": 0,
            "stats": {},
            "profile_sha256": "a" * 64,
            "model_input_tokens": 0,
            "model_requests": 0,
            "sources": [],
            "policy": {},
        },
    }


def wire(events):
    return b"".join(
        (
            f"id: {i}\r\nevent: {event}\r\ndata: "
            + json.dumps(
                {
                    "schema_version": "1",
                    "request_id": REQUEST_ID,
                    "sequence": i,
                    **fields,
                },
                ensure_ascii=False,
            )
            + "\r\n\r\n"
        ).encode()
        for i, (event, fields) in enumerate(events, start=1)
    )


def success_events(draft=True):
    events = [("accepted", {"draft_enabled": draft})]
    if draft:
        events.append(("draft_delta", {"text": "未核验😀" + CANARY, "unverified": True}))
    events.extend([("final", {"result": result()}), ("done", {"outcome": "final"})])
    return events


class Pieces(httpx2.AsyncByteStream):
    def __init__(self, pieces, *, delay=0, close_delay=0):
        self.pieces, self.delay, self.close_delay = pieces, delay, close_delay
        self.closed = False
        self.read_count = 0

    async def __aiter__(self):
        for part in self.pieces:
            if self.delay:
                await asyncio.sleep(self.delay)
            self.read_count += 1
            yield part

    async def aclose(self):
        started = perf_counter()
        if self.close_delay:
            await asyncio.sleep(self.close_delay)
        self.closed = True
        self.close_seconds = perf_counter() - started


def plan(endpoint="/api/v1/answers/stream", count=1, concurrency=1, deadline=1):
    return LoadPlan("http://127.0.0.1:8000", endpoint, count, concurrency, deadline, seed=24)


def exercise(handler, *, load_plan=None, specs=None):
    async def run():
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler),
            trust_env=False,
            headers={"Authorization": "Bearer " + CANARY},
        ) as client:
            return await run_load(
                load_plan or plan(),
                specs or [RequestSpec("case_1", {"question": CANARY})],
                client=client,
            )

    return asyncio.run(run())


def response(stream, status=200, media="text/event-stream"):
    return httpx2.Response(
        status,
        stream=stream,
        headers={
            "content-type": media,
            "x-request-id": REQUEST_ID,
            "x-trace-id": "a" * 32,
        },
    )


@pytest.mark.parametrize("step", [1, 2, 7, 31, 65536])
def test_sse_arbitrary_slices_complete_protocol_and_safe_metadata(step):
    raw = b"\xef\xbb\xbf: heartbeat\r\n\r\n" + wire(success_events())
    stream = Pieces([raw[i : i + step] for i in range(0, len(raw), step)])
    calls = []

    def handler(request):
        calls.append(request)
        return response(stream)

    report = exercise(handler)
    (row,) = report["samples"]
    assert row["outcome"] == "success" and stream.closed
    assert row["result_status"] == "insufficient_evidence"
    assert row["headers_seconds"] <= row["first_event_seconds"]
    assert row["first_event_seconds"] <= row["first_draft_seconds"] <= row["final_seconds"]
    assert row["final_seconds"] <= row["total_seconds"]
    assert row["request_id"] == REQUEST_ID and row["trace_id"] == "a" * 32
    assert row["new_model_requests"] == row["input_tokens"] == row["output_tokens"] == 0
    assert row["cost_micro_cny"] is None
    assert report["summary"]["outcomes"]["success"] == 1
    assert CANARY not in json.dumps(report)
    assert calls[0].headers["authorization"] == "Bearer " + CANARY


@pytest.mark.parametrize("status,outcome", [(429, "rejected"), (500, "business_error")])
def test_http_200_terminal_error_never_counts_draft_as_success(status, outcome):
    events = success_events()[:2] + [
        (
            "error",
            {
                "code": "stream_failed",
                "message": CANARY,
                "discard_draft": True,
                "original_status": status,
                "retry_requires_new_request": True,
            },
        ),
        ("done", {"outcome": "error"}),
    ]
    stream = Pieces([wire(events)])
    report = exercise(lambda _: response(stream))
    (row,) = report["samples"]
    assert row["outcome"] == outcome and row["http_status"] == 200 and stream.closed
    assert row["first_draft_seconds"] is not None and row["final_seconds"] is None
    assert report["summary"]["success_throughput_per_second"] == 0
    assert CANARY not in json.dumps(report)


@pytest.mark.parametrize("change", ["no_done", "trailing", "mismatched_done", "draft_only"])
def test_missing_or_invalid_terminal_protocol_fails_closed(change):
    events = success_events()
    if change == "no_done":
        events.pop()
    elif change == "trailing":
        events.append(("progress", {"stage": "late"}))
    elif change == "mismatched_done":
        events[-1] = ("done", {"outcome": "error"})
    else:
        events = events[:2]
    stream = Pieces([wire(events)])
    report = exercise(lambda _: response(stream))
    assert report["samples"][0]["outcome"] == "protocol_error" and stream.closed
    assert report["summary"]["outcomes"]["success"] == 0


def test_deadline_closes_response_and_window_includes_cleanup():
    stream = Pieces([wire(success_events())], delay=0.1, close_delay=0.015)
    report = exercise(lambda _: response(stream), load_plan=plan(deadline=0.01))
    (row,) = report["samples"]
    assert row["outcome"] == "timeout" and stream.closed
    assert row["total_seconds"] >= stream.close_seconds
    assert report["summary"]["window_seconds"] >= row["total_seconds"]
    assert report["summary"]["outcomes"]["timeout"] == 1


def test_deadline_during_response_close_awaits_the_original_close():
    stream = Pieces([wire(success_events())], close_delay=0.04)
    report = exercise(lambda _: response(stream), load_plan=plan(deadline=0.02))
    (row,) = report["samples"]
    assert row["outcome"] == "timeout" and stream.closed
    assert row["total_seconds"] >= stream.close_seconds
    assert report["summary"]["window_seconds"] >= row["total_seconds"]


def test_fixed_seed_finite_workers_and_concurrency_limit():
    active = peak = calls = 0
    streams = []

    class Counted(Pieces):
        async def aclose(self):
            nonlocal active
            if not self.closed:
                await super().aclose()
                active -= 1

    async def handler(request):
        nonlocal active, peak, calls
        calls += 1
        active += 1
        peak = max(active, peak)
        stream = Counted([wire(success_events(False))], delay=0.005)
        streams.append(stream)
        return response(stream)

    specs = [RequestSpec("case_" + str(i), {"question": CANARY}) for i in range(4)]
    report = exercise(handler, load_plan=plan(count=13, concurrency=3), specs=specs)
    second = exercise(handler, load_plan=plan(count=13, concurrency=3), specs=specs)
    assert report["sequence"] == second["sequence"]
    assert [r["index"] for r in report["samples"]] == list(range(13))
    assert calls == 26 and peak == 3 and active == 0 and all(s.closed for s in streams)
    assert report["summary"]["outcomes"]["success"] == 13
    assert report["model"] == "bounded_closed_loop" and report["coordinated_omission"]
    assert report["summary"]["success_throughput_per_second"] == (
        13 / report["summary"]["window_seconds"]
    )


@pytest.mark.parametrize("endpoint", ["/api/v1/answers", "/api/v1/retrieval/search"])
def test_sync_json_adapters_and_current_usage(endpoint):
    body = result() if endpoint == "/api/v1/answers" else result()["retrieval"]
    if endpoint == "/api/v1/answers":
        body["retrieval"]["model_requests"] = 2
        body["retrieval"]["model_input_tokens"] = 17
    else:
        body["model_requests"] = 2
        body["model_input_tokens"] = 17
    report = exercise(lambda _: httpx2.Response(200, json=body), load_plan=plan(endpoint))
    (row,) = report["samples"]
    assert row["outcome"] == "success" and row["new_model_requests"] == 2
    assert row["input_tokens"] == 17 and row["first_event_seconds"] is None


@pytest.mark.parametrize("kind", ["error_body", "request_mismatch", "usage_negative", "bad_json"])
def test_sync_http_200_does_not_bypass_result_validation(kind):
    body = result()
    if kind == "error_body":
        body = {"code": "failure", "message": CANARY}
    elif kind == "request_mismatch":
        body["retrieval"]["request_id"] = str(UUID(int=25))
    elif kind == "usage_negative":
        body["retrieval"]["model_requests"] = -1
    if kind == "bad_json":
        resp = httpx2.Response(
            200, content=b'{"x":1,"x":2}', headers={"content-type": "application/json"}
        )
    else:
        resp = httpx2.Response(200, json=body)
    report = exercise(lambda _: resp, load_plan=plan("/api/v1/answers"))
    assert report["samples"][0]["outcome"] == "protocol_error"


@pytest.mark.parametrize(
    "status,outcome",
    [(302, "protocol_error"), (429, "rejected"), (503, "business_error"), (500, "business_error")],
)
def test_http_statuses_never_redirect_retry_or_parse_error_bodies(status, outcome):
    calls = []
    stream = Pieces([CANARY.encode()])

    def handler(request):
        calls.append(request)
        return httpx2.Response(status, stream=stream, headers={"location": "https://example.com"})

    report = exercise(handler)
    assert len(calls) == 1 and stream.closed
    assert report["samples"][0]["outcome"] == outcome
    assert CANARY not in json.dumps(report)


@pytest.mark.parametrize("protocol", ["http", "sse"])
@pytest.mark.parametrize(
    "status,code,outcome",
    [
        (503, "generation_busy", "rejected"),
        (503, "resource_capacity_exceeded", "rejected"),
        (503, "generation_storage_unavailable", "business_error"),
        (503, "resource_unavailable", "business_error"),
        (503, "secretcode_canary", "business_error"),
        (429, "resource_rate_limited", "rejected"),
        (401, "auth_invalid_token", "rejected"),
        (403, "organization_access_denied", "rejected"),
    ],
)
def test_closed_error_codes_distinguish_admission_dependencies_and_access(
    protocol, status, code, outcome
):
    if protocol == "http":
        raw = json.dumps(
            {"error": {"code": code, "message": CANARY, "context": {"private": CANARY}}}
        ).encode()
        stream = Pieces([raw])
        resp = response(stream, status=status, media="application/json")
    else:
        stream = Pieces(
            [
                wire(
                    [
                        ("accepted", {"draft_enabled": False}),
                        (
                            "error",
                            {
                                "code": code,
                                "message": CANARY,
                                "discard_draft": True,
                                "original_status": status,
                                "retry_requires_new_request": True,
                            },
                        ),
                        ("done", {"outcome": "error"}),
                    ]
                )
            ]
        )
        resp = response(stream)
    report = exercise(lambda _: resp)
    (row,) = report["samples"]
    assert row["outcome"] == outcome and stream.closed
    assert row["error_code"] == ("http_503" if code == "secretcode_canary" else code)
    assert CANARY not in json.dumps(report) and "secretcode_canary" not in json.dumps(report)


@pytest.mark.parametrize("protocol", ["http", "sse"])
def test_retrieval_busy_is_explicit_admission_rejection(protocol):
    # Reuse the existing wire/close/privacy assertions for exactly two new cases.
    test_closed_error_codes_distinguish_admission_dependencies_and_access(
        protocol, 503, "retrieval_busy", "rejected"
    )


def test_http_error_body_cap_stops_reading_closes_and_falls_back_to_status():
    prefix = b'{"error":{"code":"generation_busy","message":"'
    stream = Pieces([prefix] + [b"x" * 1024] * 20 + [b'"}}'])
    report = exercise(lambda _: response(stream, status=503, media="application/json"))
    (row,) = report["samples"]
    assert row["outcome"] == "business_error" and row["error_code"] == "http_503"
    assert stream.closed and stream.read_count < len(stream.pieces)
    assert load_core.MAX_ERROR_BODY_BYTES == 8 * 1024


@pytest.mark.parametrize("limit,value", [("MAX_BODY_BYTES", 64), ("MAX_SSE_FRAMES", 3)])
def test_sse_total_bytes_and_event_count_are_bounded_and_response_closed(monkeypatch, limit, value):
    monkeypatch.setattr(load_core, limit, value)
    stream = Pieces([wire(success_events())])
    report = exercise(lambda _: response(stream))
    assert report["samples"][0]["outcome"] == "protocol_error" and stream.closed
    assert report["summary"]["outcomes"]["success"] == 0


def test_transport_error_is_separate_and_does_not_export_exception_message():
    def handler(request):
        raise httpx2.ConnectError(CANARY, request=request)

    report = exercise(handler)
    assert report["samples"][0]["outcome"] == "transport_error"
    assert CANARY not in json.dumps(report)


def test_empty_stats_nearest_rank_and_success_subset():
    empty = summarize([], 0)
    distribution = empty["latency_seconds"]["success_only"]["total_seconds"]
    assert distribution["n"] == 0 and distribution["p99"] is None
    assert empty["success_throughput_per_second"] is None
    rows = [{"outcome": "success", "total_seconds": n} for n in range(1, 101)]
    rows.append({"outcome": "timeout", "total_seconds": 1000})
    stats = summarize(rows, 10)
    success = stats["latency_seconds"]["success_only"]["total_seconds"]
    assert success["p50"] == 50 and success["p95"] == 95 and success["p99"] == 99
    assert not success["p99_sample_warning"] and stats["success_throughput_per_second"] == 10
    assert summarize(rows[:3], 1)["latency_seconds"]["success_only"]["total_seconds"][
        "p99_sample_warning"
    ]


@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost:8000",
        "https://example.com",
        "http://127.0.0.1/a",
        "http://u@127.0.0.1",
        "http://127.0.0.1?token=x",
    ],
)
def test_only_literal_local_origins_accepted(origin):
    with pytest.raises(ValueError):
        LoadPlan(origin, "/api/v1/answers", 1, 1, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("endpoint", "/admin"),
        ("request_count", 0),
        ("concurrency", 129),
        ("deadline_seconds", float("nan")),
        ("deadline_seconds", 601),
        ("seed", -1),
    ],
)
def test_unbounded_or_unknown_plan_rejected(field, value):
    values = dict(
        base_url="http://127.0.0.1",
        endpoint="/api/v1/answers",
        request_count=1,
        concurrency=1,
        deadline_seconds=1,
    )
    values[field] = value
    with pytest.raises(ValueError):
        LoadPlan(**values)


@pytest.mark.parametrize(
    "settings", [{"trust_env": True}, {"trust_env": False, "proxy": "http://127.0.0.1:9999"}]
)
def test_proxy_and_environment_clients_rejected_before_network(settings):
    async def run():
        async with httpx2.AsyncClient(**settings) as client:
            with pytest.raises(ValueError):
                await run_load(plan(), [RequestSpec("case", {})], client=client)

    asyncio.run(run())


def test_external_cancellation_awaits_response_close_and_no_retry():
    streams = []

    def handler(request):
        stream = Pieces([wire(success_events())], delay=1, close_delay=0.01)
        streams.append(stream)
        return response(stream)

    async def run():
        async with httpx2.AsyncClient(
            transport=httpx2.MockTransport(handler), trust_env=False
        ) as client:
            task = asyncio.create_task(
                run_load(
                    plan(count=10, concurrency=2),
                    [RequestSpec("case", {})],
                    client=client,
                )
            )
            while len(streams) < 2:
                await asyncio.sleep(0.001)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(streams) == 2 and all(stream.closed for stream in streams)

    asyncio.run(run())
