"""CLI protocol/connection checks with in-memory streams, never paid requests."""

import io
import json
from uuid import uuid4

import httpx2
import pytest

from app.generation.models import AnswerRequest
from scripts import stream_answer as cli

REQUEST_ID = str(uuid4())


def payload(sequence, **fields):
    return {"schema_version": "1", "request_id": REQUEST_ID, "sequence": sequence, **fields}


def frame(event, sequence, *, wire_id=None, **fields):
    return cli.Frame(
        event,
        str(sequence) if wire_id is None else wire_id,
        json.dumps(payload(sequence, **fields), ensure_ascii=False),
    )


def wire(*frames):
    return b"".join(
        (f"id: {item.identifier}\r\nevent: {item.event}\r\ndata: {item.data}\r\n\r\n").encode()
        for item in frames
    )


def result():
    return {
        "request_id": REQUEST_ID,
        "status": "insufficient_evidence",
        "answer": "证据不足。",
        "citations": [],
        "generation": None,
        "retrieval": {
            "request_id": REQUEST_ID,
            "question": "问题",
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


def accepted(draft=False):
    return frame("accepted", 1, draft_enabled=draft)


def success():
    return [
        accepted(),
        frame("progress", 2, stage="retrieval", count=0),
        frame("final", 3, result=result()),
        frame("done", 4, outcome="final"),
    ]


class Pieces(httpx2.SyncByteStream):
    def __init__(self, pieces, interrupt=False):
        self.pieces, self.interrupt, self.closed = pieces, interrupt, False

    def __iter__(self):
        yield from self.pieces
        if self.interrupt:
            raise KeyboardInterrupt

    def close(self):
        self.closed = True


def exercise(pieces, *, status=200, media="text/event-stream", interrupt=False):
    stream, requests = Pieces(pieces, interrupt), []

    def handler(request):
        requests.append(request)
        return httpx2.Response(status, headers={"content-type": media}, stream=stream)

    output, errors, metadata = io.StringIO(), io.StringIO(), io.StringIO()
    body = AnswerRequest(question="private-question", series_ids=[uuid4()])
    with httpx2.Client(transport=httpx2.MockTransport(handler)) as client:
        code = cli.run_stream(
            client,
            "http://127.0.0.1:8000",
            "private-token",
            body,
            output=output,
            errors=errors,
            events=metadata,
        )
    return code, output.getvalue(), errors.getvalue(), metadata.getvalue(), stream, requests


def test_incremental_utf8_crlf_heartbeat_and_multiline_json():
    decoder = cli.SSEDecoder()
    raw = b"\xef\xbb\xbf: heartbeat\r\n\r\n" + wire(
        frame("draft_delta", 2, text="周三😀", unverified=True)
    )
    items = []
    for octet in raw:
        items.extend(decoder.feed(bytes([octet])))
    decoder.finish()
    assert len(items) == 1 and json.loads(items[0].data)["text"] == "周三😀"
    other = cli.SSEDecoder()
    multiline = b'id: 1\nevent: accepted\ndata: {\ndata: "x": 2}\n\n'
    assert json.loads(list(other.feed(multiline))[0].data) == {"x": 2}


@pytest.mark.parametrize(
    "raw",
    [
        b"\xff",
        b"data: \xe4",
        b"id: 1\nevent: a\ndata: {}\n",
        b"id: 1\nid: 1\ndata: {}\n\n",
        b"data: {}\n\n",
        b"id: 1\nevent: a\n\n",
    ],
)
def test_bad_utf8_truncated_or_ambiguous_frames_fail(raw):
    decoder = cli.SSEDecoder()
    with pytest.raises(cli.ClientError):
        list(decoder.feed(raw))
        decoder.finish()


@pytest.mark.parametrize(
    "limits,raw",
    [
        ({"max_bytes": 2}, b"abc"),
        ({"max_line": 2}, b"abc"),
        ({"max_frame": 2}, b": a\n\n"),
        ({"max_frames": 1}, b"\n\n"),
    ],
)
def test_parser_bounds_include_heartbeats(limits, raw):
    with pytest.raises(cli.ClientError):
        list(cli.SSEDecoder(**limits).feed(raw))


def test_success_posts_authorized_json_and_commits_only_final():
    raw = wire(*success())
    code, output, errors, metadata, stream, requests = exercise([bytes([b]) for b in raw])
    assert code == 0 and stream.closed and len(requests) == 1
    request = requests[0]
    assert request.method == "POST" and request.url.path == "/api/v1/answers/stream"
    assert request.headers["authorization"] == "Bearer private-token"
    assert request.headers["accept"] == "text/event-stream"
    assert "last-event-id" not in request.headers
    assert json.loads(request.content)["question"] == "private-question"
    assert "证据不足。" in output and "最终回答" in output
    assert "private-question" not in metadata + errors
    assert "private-token" not in output + errors + metadata
    assert "证据不足" not in metadata
    assert [json.loads(line)["sequence"] for line in metadata.splitlines()] == [1, 2, 3, 4]


def test_draft_error_done_retracts_and_never_displays_final():
    events = [
        accepted(True),
        frame("draft_delta", 2, text="draft-secret", unverified=True),
        frame(
            "error",
            3,
            code="stream_failed",
            message="failed",
            discard_draft=True,
            original_status=500,
            retry_requires_new_request=True,
        ),
        frame("done", 4, outcome="error"),
    ]
    code, output, errors, metadata, stream, _ = exercise([wire(*events)])
    assert code == 1 and stream.closed
    assert "未验证草稿" in output and "最终回答" not in output and "草稿已作废" in errors
    assert "draft-secret" not in metadata
    assert "code=stream_failed" in errors and "original_status=500" in errors
    assert "重试须提交新请求" in errors
    assert json.loads(metadata.splitlines()[2])["original_status"] == 500


@pytest.mark.parametrize(
    "changes",
    [
        {"original_status": True},
        {"original_status": "500"},
        {"original_status": 500.0},
        {"original_status": 200},
        {"original_status": 600},
        {"retry_requires_new_request": False},
        {"retry_requires_new_request": 1},
    ],
)
def test_error_diagnostic_fields_are_strictly_typed(changes):
    fields = {
        "code": "budget_exceeded",
        "message": "预算不足",
        "discard_draft": True,
        "original_status": 429,
        "retry_requires_new_request": True,
    }
    fields.update(changes)
    state = cli.AnswerStream()
    state.consume(accepted())
    with pytest.raises(cli.ClientError):
        state.consume(frame("error", 2, **fields))


def test_error_diagnostic_retains_safe_status_and_new_request_requirement():
    state = cli.AnswerStream()
    state.consume(accepted())
    value = state.consume(
        frame(
            "error",
            2,
            code="budget_exceeded",
            message="预算不足",
            discard_draft=True,
            original_status=429,
            retry_requires_new_request=True,
        )
    )
    assert state.error is value
    state.consume(frame("done", 3, outcome="error"))
    state.finish()


def test_ctrl_c_closes_connection_and_discards_tentative_final():
    code, output, errors, _, stream, requests = exercise([wire(*success()[:-1])], interrupt=True)
    assert code == 130 and stream.closed and len(requests) == 1
    assert "最终回答" not in output and "暂存回答均已作废" in errors


@pytest.mark.parametrize(
    "change",
    [
        lambda: frame("progress", 1, stage="retrieval"),
        lambda: frame("accepted", 1, draft_enabled="false"),
    ],
)
def test_invalid_first_event(change):
    with pytest.raises(cli.ClientError):
        cli.AnswerStream().consume(change())


@pytest.mark.parametrize(
    "bad",
    [
        frame("progress", 1, stage="retrieval"),
        frame("progress", 3, stage="retrieval"),
        frame("progress", 2, wire_id="3", stage="retrieval"),
        frame("progress", 2, stage="raw question"),
        frame("progress", 2, stage="x", count=True),
        frame("progress", 2, stage="x", count=-1),
        frame("accepted", 2, draft_enabled=False),
        frame("draft_delta", 2, text="not-authorized", unverified=True),
        frame("done", 2, outcome="final"),
        frame("unknown", 2),
        cli.Frame("progress", "2", json.dumps(payload(2, stage="x") | {"schema_version": "2"})),
        cli.Frame(
            "progress", "2", json.dumps(payload(2, stage="x") | {"request_id": str(uuid4())})
        ),
        cli.Frame("progress", "2", json.dumps(payload(2, stage="x") | {"request_id": "bad"})),
        cli.Frame("progress", "2", json.dumps(payload(2, stage="x") | {"sequence": True})),
    ],
)
def test_sequence_schema_request_identity_and_policy_fail_closed(bad):
    state = cli.AnswerStream()
    state.consume(accepted())
    with pytest.raises(cli.ClientError):
        state.consume(bad)


def test_duplicate_json_fields_and_non_finite_numbers_rejected():
    for raw in ('{"a": 1, "a": 2}', '{"a": NaN}'):
        with pytest.raises(cli.ClientError):
            cli.unique_json(raw)


def test_final_nested_request_identity_and_done_outcome_checked():
    state = cli.AnswerStream()
    state.consume(accepted())
    wrong = result()
    wrong["retrieval"]["request_id"] = str(uuid4())
    with pytest.raises(cli.ClientError):
        state.consume(frame("final", 2, result=wrong))
    state.consume(frame("final", 2, result=result()))
    with pytest.raises(cli.ClientError):
        state.consume(frame("done", 3, outcome="error"))


@pytest.mark.parametrize(
    "events", [success()[:-1], [accepted()], success() + [frame("done", 5, outcome="final")]]
)
def test_eof_without_done_or_events_after_done_never_publish_final(events):
    with pytest.raises(cli.ClientError):
        exercise([wire(*events)])


@pytest.mark.parametrize(
    "status,media",
    [(401, "application/json"), (302, "text/event-stream"), (200, "application/json")],
)
def test_http_error_or_wrong_media_is_not_an_sse_stream(status, media):
    with pytest.raises(cli.ClientError):
        exercise([b"private failure body"], status=status, media=media)


def test_safe_terminal_output_removes_ansi_c1_bidi_and_surrogates():
    assert cli.safe_text("\x1b[31m<script>\x9b\u202e\ud800\r\n\t") == "�[31m<script>����\n\t"


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com",
        "https://example.com",
        "http://localhost",
        "http://127.0.0.1@evil.invalid",
        "http://127.0.0.1:bad",
        "http://127.0.0.1/?token=x",
        "http://127.0.0.1/path",
        "http://127.0.0.1/#fragment",
    ],
)
def test_base_url_rejects_nonliteral_loopback_or_suffixes(url):
    with pytest.raises(cli.ClientError):
        cli.local_url(url, origin_only=True)


def test_request_example_is_valid_but_contains_only_fictional_uuid():
    body = cli.load_request(cli.ROOT / "examples/stream-answer-request.json", False)
    assert str(body.series_ids[0]) == "00000000-0000-4000-8000-000000000021"


def test_missing_local_credentials_has_clear_safe_error(monkeypatch):
    monkeypatch.setattr(cli, "dotenv_values", lambda *args, **kwargs: {})
    with pytest.raises(cli.ClientError, match="缺少已有演示账号密码"):
        cli.login("reader")


def test_login_uses_existing_pkce_and_keeps_password_off_cli(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli,
        "dotenv_values",
        lambda *args, **kwargs: {
            "DOCMIND_DEMO_READER_PASSWORD": "private-password",
            "DOCMIND_OIDC_ISSUER": "http://127.0.0.1:18080/realms/docmind",
        },
    )

    def login(*args, **kwargs):
        calls.append((args, kwargs))
        return {"access_token": "private-token"}

    monkeypatch.setattr(cli, "authorization_code_login", login)
    assert cli.login("reader") == "private-token"
    assert calls[0][0] == ("dm-reader", "private-password")


def test_event_log_is_opt_in_confined_to_data_and_exclusive():
    assert cli.open_events(None) is None
    with pytest.raises(cli.ClientError):
        cli.open_events(cli.ROOT / "outside-data.jsonl")
    path = cli.DATA / "tmp" / ("client-unit-" + str(uuid4()) + ".jsonl")
    try:
        with cli.open_events(path) as target:
            target.write("{}\n")
        with pytest.raises(FileExistsError):
            cli.open_events(path)
    finally:
        path.unlink(missing_ok=True)
