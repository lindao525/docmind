"""Immutable quote readback through real database, object and vector services."""

from uuid import UUID, uuid4

import pytest
from test_retrieval_integration import prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors


@pytest.mark.parametrize("case", ["ok", "digest", "scope", "chunk", "range"])
def test_scoped_citation_readback(environment, vectors, vector_client, case):
    source, _, _ = prepare(vector_client, vectors)
    did, sid, index = [UUID(source[k]) for k in ("document_id", "chunk_set_id", "index_id")]
    chunk = vectors.chunks.chunks(did, sid, 0, 100).items[0]
    digest, start, end, chunk_id = chunk.sha256, 0, len(chunk.text), chunk.id
    if case == "digest":
        digest = "0" * 64
    if case == "scope":
        did = uuid4()
    if case == "chunk":
        chunk_id = uuid4()
    if case == "range":
        end = len(chunk.text) + 1
    url = f"/api/v1/documents/{did}/chunk-sets/{sid}/indexes/{index}/citations/{chunk_id}"
    response = vector_client.get(
        url, params={"text_sha256": digest, "start_char": start, "end_char": end}
    )
    if case == "ok":
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["text"] == chunk.text and body["chunk_text_sha256"] == digest
        assert body["locations"] and all(s["chunk_id"] == str(chunk.id) for s in body["locations"])
        assert vector_client.get(body["locations"][0]["source_url"]).status_code == 200
    else:
        assert response.status_code == (404 if case in ("scope", "chunk") else 409), response.text
