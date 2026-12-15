"""Lost trusted scope must stop before SQL, original bytes or external indexes."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.citations.service import CitationService
from app.config import Settings
from app.documents.chunk_storage import ChunkStorage
from app.documents.storage import DocumentStorage
from app.errors import APIError
from app.vectors.service import VectorIndexService


class UnusedSession:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def __getattr__(self, name):
        raise AssertionError(f"Scope must be required before session.{name}")


class UnusedSessions:
    def __call__(self):
        return UnusedSession()

    def begin(self):
        return UnusedSession()


class UnusedExternal:
    def __getattr__(self, name):
        raise AssertionError(f"Scope must be required before external.{name}")


@pytest.fixture
def unbound_services():
    database = SimpleNamespace(access_context=None, sessions=UnusedSessions())
    settings = Settings(_env_file=None)
    unused = UnusedExternal()
    return (
        DocumentStorage(database, unused, unused),
        ChunkStorage(database, settings),
        VectorIndexService(database, unused, settings),
    )


@pytest.mark.parametrize("operation", ["metadata", "content", "original", "reconcile"])
def test_document_operations_fail_before_reading_persistent_data(unbound_services, operation):
    documents, _, _ = unbound_services
    with pytest.raises(APIError) as error:
        getattr(documents, operation)(uuid4())
    assert error.value.status_code == 401
    assert error.value.code == "access_context_required"


def test_document_import_fails_before_inspecting_upload_or_writing_objects(unbound_services):
    documents, _, _ = unbound_services
    with pytest.raises(APIError) as error:
        documents.create(None)
    assert error.value.code == "access_context_required"


def test_document_listing_does_not_enumerate_without_scope(unbound_services):
    documents, _, _ = unbound_services
    with pytest.raises(APIError) as error:
        documents.list()
    assert error.value.code == "access_context_required"


@pytest.mark.parametrize("operation", ["build", "metadata", "source", "versions", "chunks"])
def test_chunk_operations_require_scope_before_inspecting_versions(unbound_services, operation):
    _, chunks, _ = unbound_services
    document_id, set_id = uuid4(), uuid4()
    arguments = {
        "build": (document_id,),
        "metadata": (document_id, set_id),
        "source": (document_id, set_id),
        "versions": (document_id, 10),
        "chunks": (document_id, set_id, 0, 10),
    }
    with pytest.raises(APIError) as error:
        getattr(chunks, operation)(*arguments[operation])
    assert error.value.code == "access_context_required"


@pytest.mark.parametrize(
    "operation",
    [
        "build",
        "reconcile",
        "metadata",
        "validate_ready",
        "citation_chunk",
        "indexed_chunks",
        "query",
    ],
)
def test_vector_operations_require_scope_before_qdrant_or_manifest_reads(
    unbound_services, operation
):
    _, _, vectors = unbound_services
    document_id, set_id, index_id = uuid4(), uuid4(), uuid4()
    arguments = {
        "build": (document_id, set_id, None, []),
        "reconcile": (document_id, set_id, index_id),
        "metadata": (document_id, set_id, index_id),
        "validate_ready": (document_id, set_id, index_id),
        "citation_chunk": (document_id, set_id, index_id, uuid4()),
        "indexed_chunks": (document_id, set_id, index_id),
        "query": (document_id, set_id, index_id, None),
    }
    with pytest.raises(APIError) as error:
        getattr(vectors, operation)(*arguments[operation])
    assert error.value.code == "access_context_required"


def test_quote_readback_requires_scope_before_opening_source(unbound_services):
    _, _, vectors = unbound_services
    with pytest.raises(APIError) as error:
        CitationService(vectors).read(uuid4(), uuid4(), uuid4(), uuid4(), 0, 1, "0" * 64)
    assert error.value.code == "access_context_required"
