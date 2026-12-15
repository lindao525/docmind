"""Deleted series hide every physical revision; retained evidence is admin-only."""

from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment

from app.access.context import access_scope, current_scope
from app.access.policy import AccessPolicy
from app.database import ContentRow, DocumentRow
from app.documents.chunk_storage import ChunkStorage
from app.documents.lifecycle import LifecycleService
from app.documents.models import ParsedUpload
from app.documents.versions import VersionService
from app.errors import APIError
from app.keywords.service import KeywordIndexService
from app.vectors.service import VectorIndexService


def upload(service, text=b"retained immutable source"):
    return ParsedUpload(
        "visibility.txt",
        text,
        "text/plain",
        service.parsers.find(".txt").parse(text),
        sha256(text).hexdigest(),
    )


def missing(operation, *args, **kwargs):
    with pytest.raises(APIError) as error:
        operation(*args, **kwargs)
    assert error.value.status_code == 404


def test_all_revisions_hidden_while_pg_and_original_are_retained(environment):
    service = environment.service
    database = service.database
    versions = VersionService(database)
    initial = upload(service)
    first = service.create(initial)
    series_id = versions.by_document(first.id).series_id
    second_id = uuid4()
    newer = upload(service, b"second immutable revision")
    scope = current_scope(database)
    with database.sessions.begin() as session:
        versions.allocate_in_session(
            session,
            organization_id=scope.organization_id,
            knowledge_base_id=first.knowledge_base_id,
            principal_id=scope.principal_id,
            job_id=uuid4(),
            target_document_id=second_id,
            filename=newer.filename,
            sha256=newer.sha256,
            size_bytes=len(newer.content),
            series_id=series_id,
            expected_base_revision=1,
        )
    key = (
        f"organizations/{scope.organization_id}/knowledge-bases/{first.knowledge_base_id}/"
        f"documents/{second_id}/original"
    )
    service.materialize(
        newer, document_id=second_id, object_key=key, knowledge_base_id=first.knowledge_base_id
    )
    chunks = ChunkStorage(database, environment.settings)
    chunk_set = chunks.build(first.id).chunk_set
    # An active series keeps old physical citations/content accessible after a new head.
    assert versions.get(series_id).current_document_id == second_id
    assert service.content(first.id).text == initial.document.text
    assert chunks.source(first.id, chunk_set.id).text == initial.document.text
    state = LifecycleService(database).delete(series_id, 0)
    assert state.deleted and state.generation == 1
    for identifier in (first.id, second_id):
        missing(service.metadata, identifier)
        missing(service.content, identifier)
        missing(service.original, identifier)
        missing(service.reconcile, identifier)
        missing(versions.by_document, identifier)
        missing(chunks.build, identifier)
    missing(chunks.source, first.id, chunk_set.id)
    missing(versions.get, series_id)
    missing(versions.authorize_write, series_id)
    assert {first.id, second_id}.isdisjoint({doc.id for doc in service.list(200).items})
    assert series_id not in {series.id for series in versions.list(100).items}
    missing(
        service.materialize,
        newer,
        document_id=second_id,
        object_key=key,
        knowledge_base_id=first.knowledge_base_id,
    )
    with database.sessions() as session:
        retained = AccessPolicy(database).require_document(session, first.id, include_deleted=True)
        assert session.get(ContentRow, second_id).text == newer.document.text
        assert session.get(DocumentRow, first.id).status == "parsed"
    assert service.objects.read(retained.object_key, retained.size_bytes) == initial.content
    assert chunks.source(first.id, chunk_set.id, include_deleted=True).text == initial.document.text


def test_deleted_audit_is_explicit_and_requires_org_admin(scoped):
    service = scoped.service
    database = service.database
    with access_scope(scoped.editor):
        document = service.create(upload(service))
        series_id = VersionService(database).by_document(document.id).series_id
        LifecycleService(database).delete(series_id, 0)
        with database.sessions() as session, pytest.raises(APIError) as denied:
            AccessPolicy(database).require_document(session, document.id, include_deleted=True)
        assert denied.value.code == "organization_admin_required"
    with access_scope(scoped.admin):
        missing(service.content, document.id)
        with database.sessions() as session:
            assert (
                AccessPolicy(database)
                .require_document(session, document.id, include_deleted=True)
                .id
                == document.id
            )
    with access_scope(scoped.admin_b), database.sessions() as session:
        missing(AccessPolicy(database).require_document, session, document.id, include_deleted=True)


def test_deleted_builders_do_not_touch_external_stores(environment):
    service = environment.service
    database = service.database
    document = service.create(upload(service))
    chunks = ChunkStorage(database, environment.settings).build(document.id).chunk_set
    LifecycleService(database).delete(document.id, 0)

    class NoIO:
        def __getattr__(self, name):
            pytest.fail(f"Deleted document attempted external I/O: {name}")

    vectors = VectorIndexService(database, NoIO(), environment.settings)
    missing(vectors.build, document.id, chunks.id, None, [])
    missing(vectors.reconcile, document.id, chunks.id, uuid4())
    keywords = KeywordIndexService(vectors, NoIO())
    missing(keywords.build, SimpleNamespace(document_id=document.id))
