"""Behavioral tests for ingestion contracts, parser extensibility and resource bounds."""

import asyncio
import json
from hashlib import sha256
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartParser
from starlette.requests import Request

from app.config import Settings
from app.documents.models import ParsedDocument, ParsedSection
from app.documents.parsers import ParserRegistry, Utf8TextParser
from app.documents.router import preview_document
from app.errors import APIError
from app.main import create_app


@pytest.fixture
def settings() -> Settings:
    return Settings(
        _env_file=None, max_upload_bytes=64, multipart_overhead_bytes=1024, preview_chars=20
    )


@pytest.fixture
def client(settings: Settings):
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_chinese_markdown_keeps_source_and_preserves_indentation(client: TestClient) -> None:
    text = "# 报销制度\n\n    住宿上限：500 元\n"
    content = text.encode("utf-8")
    response = client.post(
        "/api/v1/documents/preview", files={"file": ("制度.MD", content, "text/markdown")}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["filename"] == "制度.MD"
    assert body["format"] == "markdown"
    assert body["size_bytes"] == len(content)
    assert body["char_count"] == len(text)
    assert body["size_bytes"] > body["char_count"]
    assert body["preview"] == text[:20]
    assert body["preview_truncated"] is True
    assert body["sha256"] == sha256(content).hexdigest()
    assert body["status"] == "parsed"
    assert body["persisted"] is False
    assert "document_id" not in body


def test_bom_and_line_endings_normalized_but_original_hash_preserved(client: TestClient) -> None:
    content = b"\xef\xbb\xbf" + "中文\r\n  text\rnext".encode()
    body = client.post("/api/v1/documents/preview", files={"file": ("note.txt", content)}).json()
    assert body["preview"] == "中文\n  text\nnext"
    assert body["char_count"] == len("中文\n  text\nnext")
    assert body["sha256"] == sha256(content).hexdigest()


@pytest.mark.parametrize(
    ("filename", "content", "status", "code"),
    [
        ("empty.txt", b"", 422, "empty_document"),
        ("spaces.md", b" \t\n", 422, "empty_document"),
        ("bom.txt", b"\xef\xbb\xbf", 422, "empty_document"),
        ("gbk.txt", "报销".encode("gbk"), 422, "invalid_encoding"),
        ("fake.txt", b"hello\x00world", 422, "invalid_text"),
        ("invoice.pdf", b"%PDF-1.7", 422, "invalid_pdf"),
        ("note", b"hello", 415, "unsupported_format"),
        ("note.txt.exe", b"hello", 415, "unsupported_format"),
    ],
)
def test_invalid_documents_return_actionable_errors(
    client: TestClient, filename: str, content: bytes, status: int, code: str
) -> None:
    response = client.post(
        "/api/v1/documents/preview", files={"file": (filename, content, "text/plain")}
    )
    assert response.status_code == status, response.text
    assert response.json()["error"]["code"] == code


def test_exact_file_limit_allowed_next_byte_rejected(client: TestClient) -> None:
    exact = client.post("/api/v1/documents/preview", files={"file": ("note.txt", b"x" * 64)})
    assert exact.status_code == 200
    assert exact.json()["char_count"] == 64
    over = client.post("/api/v1/documents/preview", files={"file": ("note.txt", b"x" * 65)})
    assert over.status_code == 413
    assert over.json()["error"]["code"] == "file_too_large"


def test_utf8_limit_counts_bytes_not_characters(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/preview", files={"file": ("note.txt", ("中" * 22).encode())}
    )
    assert response.status_code == 413


def test_missing_file_and_unexpected_parts_rejected(client: TestClient) -> None:
    responses = [
        client.post("/api/v1/documents/preview"),
        client.post("/api/v1/documents/preview", files={"other": ("a.txt", b"hello")}),
        client.post(
            "/api/v1/documents/preview",
            files=[("file", ("a.txt", b"one")), ("file", ("b.txt", b"two"))],
        ),
        client.post(
            "/api/v1/documents/preview",
            files={"file": ("a.txt", b"hello")},
            data={"unexpected": "value"},
        ),
    ]
    for response in responses:
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "invalid_request"


def test_mime_is_metadata_not_authority_and_filename_is_only_display(client: TestClient) -> None:
    body = client.post(
        "/api/v1/documents/preview",
        files={"file": ("../../note.txt", b"hello", "application/pdf")},
    ).json()
    assert body["filename"] == "note.txt"
    assert body["declared_content_type"] == "application/pdf"
    assert body["format"] == "text"
    assert body["preview"] == "hello"
    assert body["preview_truncated"] is False


def test_request_length_limit_rejects_before_parsing(client: TestClient) -> None:
    response = client.post(
        "/api/v1/documents/preview",
        content=b"x" * 1089,
        headers={"content-type": "multipart/form-data"},
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"


@pytest.mark.parametrize("declared_length", [None, "1"])
def test_streamed_body_limit_catches_missing_or_false_content_length_and_closes_temp_files(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, declared_length: str | None
) -> None:
    created_files = []
    original = MultiPartParser.on_headers_finished

    def track_file(parser: MultiPartParser) -> None:
        original(parser)
        created_files.extend(parser._files_to_close_on_error)

    monkeypatch.setattr(MultiPartParser, "on_headers_finished", track_file)

    def chunks():
        yield (
            b'--boundary\r\nContent-Disposition: form-data; name="file"; filename="a.txt"'
            b"\r\nContent-Type: text/plain\r\n\r\nhello"
        )
        yield b"x" * 1089

    headers = [(b"content-type", b"multipart/form-data; boundary=boundary")]
    if declared_length is not None:
        headers.append((b"content-length", declared_length.encode()))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/api/v1/documents/preview",
        "raw_path": b"/api/v1/documents/preview",
        "query_string": b"",
        "headers": headers,
        "client": ("test", 1234),
        "server": ("test", 80),
    }
    messages = []
    stream = iter(chunks())

    async def receive():
        try:
            return {"type": "http.request", "body": next(stream), "more_body": True}
        except StopIteration:
            return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    asyncio.run(create_app(settings)(scope, receive, send))
    assert messages[0]["status"] == 413, messages
    body = b"".join(message.get("body", b"") for message in messages)
    assert json.loads(body)["error"]["code"] == "request_too_large"
    assert created_files
    assert all(file.closed for file in created_files)


@pytest.mark.parametrize("length", ["-1", "invalid", "1" * 5000])
def test_invalid_content_length_is_a_client_error(client: TestClient, length: str) -> None:
    response = client.post(
        "/api/v1/documents/preview", content=b"", headers={"content-length": length}
    )
    assert response.status_code in {400, 413}, response.text


def test_parser_can_be_extended_without_route_changes(settings: Settings) -> None:
    class ExampleParser:
        extensions = (".example",)

        def parse(self, content: bytes) -> ParsedDocument:
            return ParsedDocument(
                format="example",
                parser="example-test-v1",
                sections=(ParsedSection(text="Example", page_number=1),),
            )

    registry = ParserRegistry([Utf8TextParser(".txt", "text"), ExampleParser()])
    with TestClient(create_app(settings, registry)) as test_client:
        response = test_client.post(
            "/api/v1/documents/preview", files={"file": ("input.example", b"content")}
        )
    assert response.status_code == 200
    assert response.json()["format"] == "example"
    assert response.json()["section_count"] == 1


def test_duplicate_parser_registration_fails_fast() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        ParserRegistry([Utf8TextParser(".txt", "text"), Utf8TextParser(".TXT", "text")])


def test_settings_environment_and_invalid_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCMIND_MAX_UPLOAD_BYTES", "1234")
    assert Settings(_env_file=None).max_upload_bytes == 1234
    with pytest.raises(ValidationError):
        Settings(_env_file=None, max_upload_bytes=0)


def test_bounded_read_without_size_hint_and_close_on_rejection(settings: Settings) -> None:
    class BoundedUpload(UploadFile):
        async def read(self, size: int = -1) -> bytes:
            assert size == 65
            return await super().read(size)

    upload = BoundedUpload(filename="note.txt", file=BytesIO(b"x" * 1000))
    request = Request({"type": "http", "app": create_app(settings), "headers": []})
    request._form = FormData({"file": upload})
    with pytest.raises(APIError) as error:
        asyncio.run(preview_document(request, upload))
    assert error.value.code == "file_too_large"
    assert upload.file.closed


def test_openapi_contract_and_health_survive_factory(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok", "service": "docmind"}
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/api/v1/documents/preview"]["post"]
    assert "multipart/form-data" in operation["requestBody"]["content"]
    error_schema = operation["responses"]["422"]["content"]["application/json"]["schema"]
    assert error_schema["$ref"].endswith("ErrorResponse")
