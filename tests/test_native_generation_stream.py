"""Native provider fixtures and real local blocking sockets; never paid requests."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from uuid import uuid4

import httpx2
import pytest
from test_generation import bundle, envelope, provider, valid_answer

from app.generation.prompt import GenerationError, prepare_prompt
from app.generation.sse import DraftAnswerExtractor, NativeSSEDecoder
from app.request_control import RequestCancelled, RequestControl, request_control_scope


def frame(content, finish=None, incoming=800, outgoing=1, **changes):
    body = envelope(content, finish, incoming, outgoing)
    body.update(changes)
    return (
        "event:result\r\n:HTTP_STATUS/200\r\ndata:"
        + json.dumps(body, ensure_ascii=False)
        + "\r\n\r\n"
    ).encode()


def successful_stream():
    content = json.dumps(valid_answer(), ensure_ascii=False)
    return [frame(content[:13]), frame(content[13:], outgoing=20), frame("", "stop", outgoing=30)]


class Pieces(httpx2.SyncByteStream):
    def __init__(self, pieces):
        self.pieces = pieces
        self.closed = False

    def __iter__(self):
        yield from self.pieces

    def close(self):
        self.closed = True


def streamed_provider(monkeypatch, pieces, **options):
    stream = Pieces(pieces)
    requests = []

    def handler(request):
        requests.append(request)
        return httpx2.Response(
            200, headers={"content-type": "text/event-stream; charset=utf-8"}, stream=stream
        )

    generator, budget = provider(monkeypatch, handler, **options)
    return generator, budget, stream, requests


def test_native_wire_incremental_json_and_one_final_usage(monkeypatch):
    pieces = successful_stream()
    # Deliberately split UTF-8 codepoints, CRLF and JSON escapes over wire chunks.
    wire = b"".join(pieces)
    generator, budget, stream, requests = streamed_provider(
        monkeypatch, [wire[offset : offset + 1] for offset in range(len(wire))]
    )
    deltas = []
    result = generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), deltas.append)
    body = json.loads(requests[0].content)
    assert requests[0].headers["x-dashscope-sse"] == "enable"
    assert requests[0].headers["accept"] == "text/event-stream"
    assert body["parameters"]["incremental_output"] is True
    assert body["parameters"]["response_format"] == {"type": "json_object"}
    assert body["parameters"]["enable_thinking"] is False
    assert "".join(deltas) == json.dumps(valid_answer(), ensure_ascii=False)
    assert result.answer.answer == valid_answer()["answer"]
    assert result.receipt.output_tokens == 30
    assert len(budget.reserves) == len(budget.finished) == len(requests) == 1
    assert budget.finished[0][1] == (800, 30)  # cumulative, never 1+20+30
    assert stream.closed


def test_provider_stream_metrics_count_native_frames_not_network_chunks_or_draft_text(monkeypatch):
    wire = b"".join(successful_stream())
    # Wire splitting has no relationship to native event or content boundaries.
    generator, budget, _, _ = streamed_provider(
        monkeypatch, [wire[offset : offset + 1] for offset in range(len(wire))]
    )
    generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
    outcome = budget.finished[0][2]
    metrics = {
        key: value
        for key, value in outcome.items()
        if key
        in {
            "provider_stream_events",
            "provider_content_deltas",
            "provider_first_content_ms",
            "provider_elapsed_ms",
        }
    }
    assert set(metrics) == {
        "provider_stream_events",
        "provider_content_deltas",
        "provider_first_content_ms",
        "provider_elapsed_ms",
    }
    assert all(type(value) is int and value >= 0 for value in metrics.values())
    assert metrics["provider_stream_events"] == 3  # includes the terminal empty-content event
    assert metrics["provider_content_deltas"] == 2
    assert metrics["provider_first_content_ms"] <= metrics["provider_elapsed_ms"]
    assert "住宿" not in json.dumps(metrics, ensure_ascii=False)
    assert "sha256" not in " ".join(metrics)


def test_provider_stream_metrics_omit_first_content_on_empty_then_error_without_leaking(
    monkeypatch,
):
    private = "fixture-secret-private-source"
    error = (
        'event:error\nstatus:429\ndata:{"code":"Throttling","message":"' + private + '"}\n\n'
    ).encode()
    generator, budget, _, _ = streamed_provider(monkeypatch, [frame(""), error])
    with pytest.raises(GenerationError) as exc:
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
    assert exc.value.code == "generation_rate_limited"
    outcome = budget.finished[0][2]
    assert outcome["provider_stream_events"] == 2
    assert outcome["provider_content_deltas"] == 0
    assert type(outcome["provider_elapsed_ms"]) is int and outcome["provider_elapsed_ms"] >= 0
    assert "provider_first_content_ms" not in outcome
    assert private not in json.dumps(outcome, ensure_ascii=False)
    assert len(budget.finished) == 1 and budget.finished[0][1] is None


@pytest.mark.parametrize("finish", [None, "null"])
def test_partial_usage_optional_and_terminal_content_may_be_empty(monkeypatch, finish):
    body = envelope(json.dumps(valid_answer()), finish)
    del body["usage"]
    initial = ("event:result\ndata:" + json.dumps(body) + "\n\n").encode()
    generator, budget, _, _ = streamed_provider(monkeypatch, [initial, frame("", "stop")])
    assert generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
    assert budget.finished[0][1] == (800, 1)


@pytest.mark.parametrize(
    "pieces,code,usage",
    [
        ([frame("{ed")], "generation_stream_incomplete", None),
        ([frame("{}", "stop")], "generation_invalid_output", (800, 1)),
        ([frame("{}", "length")], "generation_truncated", (800, 1)),
        ([frame("{}", "content_filter")], "generation_finish_rejected", (800, 1)),
        ([frame("{}", "stop"), frame("", "stop")], "generation_stream_protocol", (800, 1)),
        ([frame("{}", "stop") + frame("", "stop")], "generation_stream_protocol", (800, 1)),
        ([frame("{}", "stop") + b"\xff"], "generation_stream_protocol", (800, 1)),
        ([frame("a"), frame("b", request_id="changed")], "generation_stream_protocol", None),
        ([frame("a", outgoing=2), frame("b", outgoing=1)], "generation_stream_protocol", None),
        ([frame("a"), frame("b", incoming=801)], "generation_stream_protocol", None),
        ([b"event:result\ndata:[DONE]\n\n"], "generation_stream_protocol", None),
        ([b"event:message\ndata:{}\n\n"], "generation_stream_protocol", None),
        ([b"event:result\ndata:\xff\n\n"], "generation_stream_protocol", None),
        ([b":" + b"x" * 262145], "generation_stream_protocol", None),
        ([frame("abc")[:-2]], "generation_stream_protocol", None),
        (
            [b'event:error\n:HTTP_STATUS/429\ndata:{"code":"Throttling"}\n\n'],
            "generation_rate_limited",
            None,
        ),
        (
            [b'event:error\nstatus:429\ndata:{"code":"Throttling"}\n\n'],
            "generation_rate_limited",
            None,
        ),
    ],
)
def test_protocol_failures_close_and_settle_exactly_once(monkeypatch, pieces, code, usage):
    generator, budget, stream, requests = streamed_provider(monkeypatch, pieces)
    with pytest.raises(GenerationError) as exc:
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
    assert exc.value.code == code
    assert len(budget.finished) == len(budget.reserves) == len(requests) == 1
    assert budget.finished[0][1] == usage
    assert stream.closed


@pytest.mark.parametrize("terminal", [False, True])
def test_callback_failure_and_cancel_preserve_known_usage(monkeypatch, terminal):
    generator, budget, stream, _ = streamed_provider(
        monkeypatch, [frame(json.dumps(valid_answer()), "stop" if terminal else None)]
    )
    control = RequestControl(5)

    def cancel(_):
        control.cancel()
        raise ValueError("sensitive callback detail")

    with request_control_scope(control), pytest.raises(RequestCancelled):
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), cancel)
    assert budget.finished[0][1] == ((800, 1) if terminal else None)
    if not terminal:
        assert budget.finished[0][2]["observed_output_tokens_lower_bound"] == 1
    assert len(budget.finished) == 1 and stream.closed


def test_callback_exception_is_sanitized_and_final_usage_is_chargeable(monkeypatch):
    generator, budget, _, _ = streamed_provider(
        monkeypatch, [frame(json.dumps(valid_answer()), "stop")]
    )

    def broken(_):
        raise RuntimeError("fixture-secret private-source")

    with pytest.raises(GenerationError) as exc:
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), broken)
    assert exc.value.code == "generation_stream_callback"
    assert "fixture-secret" not in str(exc.value)
    assert budget.finished[0][1] == (800, 1)


def test_authorization_guard_error_is_preserved_and_reservation_settled(monkeypatch):
    from app.errors import APIError

    generator, budget, _, _ = streamed_provider(monkeypatch, successful_stream())

    def revoked(_):
        raise APIError(403, "source_access_revoked", "资料访问权限已变更。")

    with pytest.raises(APIError) as exc:
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), revoked)
    assert exc.value.code == "source_access_revoked"
    assert len(budget.finished) == 1 and budget.finished[0][1] is None


def test_sync_nonstream_late_cancellation_keeps_complete_usage(monkeypatch):
    generator, budget = provider(monkeypatch, lambda _: httpx2.Response(200, json=envelope()))
    control = RequestControl(5)

    def parse_then_cancel(content, ids):
        control.cancel()
        control.checkpoint()

    with request_control_scope(control), pytest.raises(RequestCancelled):
        generator._complete(
            prepare_prompt(bundle(), 48000), uuid4(), generator.profile, parse_then_cancel
        )
    assert budget.finished[0][1] == (800, 30)
    assert len(budget.finished) == 1


def test_cancel_before_request_sends_nothing_and_does_not_reserve(monkeypatch):
    generator, budget, _, requests = streamed_provider(monkeypatch, successful_stream())
    control = RequestControl(5)
    control.cancel()
    with request_control_scope(control), pytest.raises(RequestCancelled):
        generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
    assert not requests and not budget.reserves and not budget.finished


def test_provider_owns_watcher_until_a_blocked_abort_closer_really_finishes(monkeypatch):
    """A taken closer remains owned even after abort clears the shared hook map."""
    generator, budget, _, _ = streamed_provider(monkeypatch, [frame("{")])
    control = RequestControl(5)
    closing_started = threading.Event()
    release_closer = threading.Event()
    watcher_join_started = threading.Event()
    closer_finished = threading.Event()
    caught = []
    original_join = threading.Thread.join

    def observed_join(thread, timeout=None):
        if thread.name == "docmind-native-stream-deadline":
            watcher_join_started.set()
            # Compress a regressed timed join so this test detects early return
            # without waiting through the former six-second timeout.
            if timeout is not None:
                timeout = min(timeout, 0.01)
        return original_join(thread, timeout)

    monkeypatch.setattr(threading.Thread, "join", observed_join)

    def blocked_closer():
        closing_started.set()
        release_closer.wait()
        closer_finished.set()

    control.register_close(blocked_closer)

    def cancel(_):
        control.cancel()
        assert closing_started.wait(2), "watcher must take ownership of the closer"

    def run():
        with request_control_scope(control):
            try:
                generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), cancel)
            except Exception as exc:
                caught.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert closing_started.wait(2)
        assert watcher_join_started.wait(2)
        # Its hooks have been taken, so another abort cannot represent completion
        # of the still-running first abort or release the provider's ownership.
        control.abort()
        worker.join(0.1)
        assert worker.is_alive()
        assert not closer_finished.is_set()
    finally:
        release_closer.set()
        worker.join(3)
    assert not worker.is_alive() and closer_finished.is_set()
    assert len(caught) == 1 and isinstance(caught[0], RequestCancelled)
    assert len(budget.reserves) == len(budget.finished) == 1


def test_decoder_multiline_cr_heartbeat_and_bounds():
    decoder = NativeSSEDecoder()
    events = list(decoder.feed(b":heartbeat\r\revent:result\rdata:{\rdata:}\r\r"))
    decoder.finish()
    assert len(events) == 1 and json.loads(events[0].data) == {}
    for options, wire in [
        ({"max_bytes": 2}, b"abc"),
        ({"max_line_bytes": 2}, b"abc"),
        ({"max_frame_bytes": 3}, b":x\n:y\n"),
        ({"max_frames": 1}, b"\n\n"),
    ]:
        with pytest.raises(GenerationError):
            list(NativeSSEDecoder(**options).feed(wire))


@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_draft_extractor_only_answer_not_syntax_claims_or_nested_fields(ensure_ascii):
    text = '中文😀\n"引号"\\路径[E1]'
    body = {
        "status": "answered",
        "claims": [{"answer": "NEVER EXPOSE"}],
        "answer": text,
        "citations": ["E1"],
    }
    raw = json.dumps(body, ensure_ascii=ensure_ascii)
    extractor = DraftAnswerExtractor()
    deltas = [extractor.feed(char) for char in raw]
    assert "".join(deltas) == text
    assert "NEVER" not in "".join(deltas)
    assert all(not any(0xD800 <= ord(c) <= 0xDFFF for c in d) for d in deltas)


def test_duplicate_answer_draft_fails_closed():
    with pytest.raises(GenerationError):
        DraftAnswerExtractor().feed('{"answer":"a","answer":"b"}')


@pytest.mark.parametrize("mode", ["cancel", "headers", "first_content", "total"])
def test_real_local_socket_block_is_interrupted_and_never_leaves_reserved(monkeypatch, mode):
    sent = threading.Event()
    release = threading.Event()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            if mode == "headers":
                sent.set()
                release.wait(4)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.wfile.write(frame("{", outgoing=2) if mode != "first_content" else b":ping\n\n")
            self.wfile.flush()
            sent.set()
            release.wait(4)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()

    class LocalTransport(httpx2.BaseTransport):
        def __init__(self):
            self.inner = httpx2.HTTPTransport()

        def handle_request(self, request):
            request.url = httpx2.URL(f"http://127.0.0.1:{server.server_port}/generation")
            return self.inner.handle_request(request)

        def close(self):
            self.inner.close()

    generator, budget = provider(monkeypatch, lambda _: None)
    generator.transport = LocalTransport()
    control = RequestControl(
        0.2 if mode == "total" else 5,
        first_content_timeout_seconds=0.15 if mode == "first_content" else 2,
    )
    caught = []

    def run():
        with request_control_scope(control):
            try:
                generator.generate_stream(prepare_prompt(bundle(), 48000), uuid4(), lambda _: None)
            except Exception as exc:
                caught.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    try:
        worker.start()
        assert sent.wait(2)
        if mode in ("cancel", "headers"):
            control.cancel()
            control.abort()
        worker.join(2)
        assert not worker.is_alive(), "shutdown must interrupt a blocked socket read"
        assert len(caught) == 1 and isinstance(caught[0], RequestCancelled)
        expected = {
            "cancel": "stream_cancelled",
            "headers": "stream_cancelled",
            "first_content": "stream_first_content_timeout",
            "total": "stream_timeout",
        }[mode]
        assert caught[0].code == expected
        assert len(budget.reserves) == len(budget.finished) == 1
        assert budget.finished[0][1] is None
    finally:
        release.set()
        server.shutdown()
        server.server_close()
        worker.join(3)
