"""Swagger metadata matches the manual duplicate-aware header parser."""

import re
import tomllib
from pathlib import Path

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import APIError
from app.ingestion.idempotency import parse_idempotency_key
from app.main import create_app


@pytest.mark.parametrize(
    "path, required",
    [
        ("/api/v1/ingestion-jobs", False),
        ("/api/v1/document-series/{series_id}/revisions", False),
        ("/api/v1/ingestion-jobs/{job_id}/retry", True),
    ],
)
def test_swagger_declares_quoted_key_and_accepted_response_headers(path, required):
    schema = create_app(Settings(_env_file=None)).openapi()
    operation = schema["paths"][path]["post"]
    keys = [
        parameter
        for parameter in operation["parameters"]
        if parameter["in"] == "header" and parameter["name"] == "Idempotency-Key"
    ]
    assert len(keys) == 1
    key = keys[0]
    assert key["required"] is required
    assert key["schema"]["type"] == "string"
    assert key["schema"]["minLength"] == 10 and key["schema"]["maxLength"] == 130
    assert re.fullmatch(key["schema"]["pattern"], key["example"])
    request = Request(
        {"type": "http", "headers": [(b"idempotency-key", key["example"].encode("ascii"))]}
    )
    assert len(parse_idempotency_key(request, required=required)) == 64
    for status in ("200", "202"):
        response = operation["responses"][status]
        assert response["content"]["application/json"]["schema"]["$ref"].endswith(
            "IngestionJobInfo"
        )
        headers = response["headers"]
        assert headers["Location"]["schema"]["type"] == "string"
        assert headers["Ingestion-Attempt-No"]["schema"] == {"type": "integer", "minimum": 1}
    assert operation["responses"]["200"]["headers"]["Idempotency-Replayed"]["schema"]["enum"] == [
        "true"
    ]
    assert "Idempotency-Replayed" not in operation["responses"]["202"]["headers"]


def test_swagger_metadata_preserves_manual_duplicate_rejection():
    request = Request(
        {
            "type": "http",
            "headers": [
                (b"idempotency-key", b'"docmind-duplicate-001"'),
                (b"idempotency-key", b'"docmind-duplicate-001"'),
            ],
        }
    )
    with pytest.raises(APIError) as caught:
        parse_idempotency_key(request, required=True)
    assert caught.value.status_code == 400


def test_docs_page_uses_generated_schema_with_retry_header_input():
    with TestClient(create_app(Settings(_env_file=None))) as client:
        docs = client.get("/docs")
        assert docs.status_code == 200 and "SwaggerUIBundle" in docs.text
        assert "/openapi.json" in docs.text
        schema = client.get("/openapi.json")
    metadata = tomllib.loads(
        (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8")
    )
    assert schema.status_code == 200
    assert schema.json()["info"]["version"] == metadata["project"]["version"]
    retry = schema.json()["paths"]["/api/v1/ingestion-jobs/{job_id}/retry"]["post"]
    assert any(
        parameter["name"] == "Idempotency-Key" and parameter["required"]
        for parameter in retry["parameters"]
    )
