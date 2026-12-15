"""Real isolated PostgreSQL/S3 identities, CAS and immutable source history.

Success cases run the full pipeline with native Qdrant and explicit nonsemantic
model/keyword test doubles; no missing artifact is labelled ready.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from hashlib import sha256
from threading import Barrier
from uuid import uuid4

import pytest
from sqlalchemy import select
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment
from test_ingestion_pipeline import make_pipeline
from test_ingestion_pipeline import pipeline_settings as pipeline_settings
from test_vector_storage import vectors as vectors

from app.access.context import access_scope, legacy_context
from app.citations.service import CitationService
from app.database import DocumentRevisionRow, DocumentRow, IngestionJobRow
from app.documents.models import ParsedUpload, RawUpload
from app.documents.versions import VersionService
from app.errors import APIError
from app.ingestion.repository import JobRepository
from app.ingestion.submission import SubmissionService


@pytest.fixture
def versions(environment):
    assert environment.service.database.access_context == legacy_context()
    return VersionService(environment.service.database)


def source(content=b"immutable policy text", filename="same.txt"):
    return RawUpload(filename, content, "text/plain", sha256(content).hexdigest())


def submit(environment, settings, raw=None, **kwargs):
    return SubmissionService(
        environment.service.database, environment.service.objects, settings
    ).submit(raw or source(), **kwargs)


def legacy(environment, content=b"historical immutable source", filename="same.txt"):
    parsed = environment.service.parsers.find(".txt").parse(content)
    upload = ParsedUpload(filename, content, "text/plain", parsed, sha256(content).hexdigest())
    document = environment.service.create(upload)
    # Explicitly exercise registration idempotency as well as the storage hook.
    versions = VersionService(environment.service.database)
    with environment.service.database.sessions.begin() as session:
        versions.register_legacy_in_session(session, session.get(DocumentRow, document.id))
    return document


def code(expected, operation, *args, **kwargs):
    with pytest.raises(APIError) as error:
        operation(*args, **kwargs)
    assert error.value.code == expected
    return error.value


def test_same_filename_never_merges_sources(environment, versions):
    first, second = legacy(environment), legacy(environment)
    left, right = versions.by_document(first.id), versions.by_document(second.id)
    assert first.id != second.id
    assert left.series_id == first.id and right.series_id == second.id
    assert left.state == right.state == "legacy_ready"
    assert left.source_sha256 == right.source_sha256
    info = versions.get(left.series_id)
    assert info.latest_accepted_revision_no == info.current_revision_no == 1
    assert info.current_document_id == first.id
    assert info.current_ready_revision_no is None
    assert info.current_ready_document_id is None
    assert info.current_revision.index_reference is None


def test_same_base_concurrent_admission_accepts_exactly_one(
    environment, versions, pipeline_settings
):
    initial = submit(environment, pipeline_settings)
    barrier = Barrier(2)

    def contender(number):
        barrier.wait()
        try:
            return submit(
                environment,
                pipeline_settings,
                source(f"new revision {number}".encode()),
                series_id=initial.series_id,
                expected_base_revision=1,
            )
        except APIError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(contender, range(2)))
    accepted = [result for result in results if not isinstance(result, APIError)]
    refused = [result for result in results if isinstance(result, APIError)]
    assert len(accepted) == len(refused) == 1
    assert refused[0].code == "document_revision_conflict"
    assert accepted[0].revision_no == 2
    assert versions.get(initial.series_id).latest_accepted_revision_no == 2
    assert len(versions.revisions(initial.series_id).items) == 2
    code(
        "document_revision_conflict",
        submit,
        environment,
        pipeline_settings,
        series_id=initial.series_id,
        expected_base_revision=1,
    )


def test_failed_new_revision_keeps_successful_legacy_head(environment, versions, pipeline_settings):
    old = legacy(environment)
    job = submit(
        environment,
        pipeline_settings,
        source(b"\xff\xfe\x00"),
        series_id=old.id,
        expected_base_revision=1,
    )
    pending = versions.get(old.id)
    assert pending.latest_accepted_revision_no == 2
    assert pending.current_document_id == old.id
    pipeline, providers = make_pipeline(environment, pipeline_settings)
    result = pipeline.run(job.id, job.attempt_no)
    assert result.status == "failed" and not providers
    after = versions.get(old.id)
    assert after.current_document_id == old.id and after.current_revision_no == 1
    assert versions.revisions(old.id).items[0].state == "failed"


def test_complete_newer_revision_then_older_completion_never_regresses_head(
    environment, versions, pipeline_settings, vectors
):
    old = legacy(environment, b"original historical citation source")
    second = submit(
        environment,
        pipeline_settings,
        source(b"second version source"),
        series_id=old.id,
        expected_base_revision=1,
    )
    third = submit(
        environment,
        pipeline_settings,
        source(b"third version source"),
        series_id=old.id,
        expected_base_revision=2,
    )
    pipeline, providers = make_pipeline(environment, pipeline_settings, vectors)
    newest = pipeline.run(third.id, third.attempt_no)
    assert newest.status == "succeeded"
    ready = versions.get(old.id)
    assert ready.current_revision_no == ready.current_ready_revision_no == 3
    assert ready.current_document_id == third.target_document_id
    assert ready.current_revision.index_reference.index_id == newest.vector_index_id
    older = pipeline.run(second.id, second.attempt_no)
    assert older.status == "succeeded" and len(providers) == 2
    assert versions.get(old.id).current_document_id == third.target_document_id
    history = versions.revisions(old.id)
    assert [item.revision_no for item in history.items] == [3, 2, 1]
    assert history.items[1].result_document_id == second.target_document_id
    # Old IDs still resolve their original physical bytes and parsed text.
    assert environment.service.content(old.id).text == "original historical citation source"
    assert versions.by_document(old.id).revision_no == 1
    assert versions.by_document(second.target_document_id).revision_no == 2
    chunk = vectors.chunks.chunks(second.target_document_id, older.chunk_set_id, 0, 100).items[0]
    citation = CitationService(vectors).read(
        second.target_document_id,
        older.chunk_set_id,
        older.vector_index_id,
        chunk.id,
        0,
        len(chunk.text),
        chunk.sha256,
    )
    assert citation.text == "second version source"
    assert all(
        location.document_id == str(second.target_document_id) for location in citation.locations
    )
    assert all(
        str(third.target_document_id) not in location.readback_url
        for location in citation.locations
    )


def test_failed_revision_with_materialized_document_is_not_published(
    environment, versions, pipeline_settings
):
    original = legacy(environment)
    job = submit(environment, pipeline_settings, series_id=original.id, expected_base_revision=1)
    repository = JobRepository(environment.service.database, pipeline_settings)
    claim = repository.claim(job.id, job.attempt_no)
    raw = source()
    parsed = environment.service.parsers.find(".txt").parse(raw.content)
    materialized = environment.service.materialize(
        ParsedUpload(raw.filename, raw.content, raw.declared_content_type, parsed, raw.sha256),
        document_id=claim.target_document_id,
        object_key=claim.object_key,
        knowledge_base_id=claim.knowledge_base_id,
    )
    repository.advance(claim.id, claim.claim_token, "chunking", result_document_id=materialized.id)
    repository.fail(claim.id, claim.claim_token, "fixture_chunk_failure")
    assert versions.get(original.id).current_document_id == original.id
    revision = versions.by_document(materialized.id)
    assert revision.state == "failed" and revision.index_reference is None


def test_unknown_foreign_and_private_id_uniformly_hide_versions(scoped):
    service = VersionService(scoped.service.database)
    # Synchronous registration is covered by the storage hooks, also for scoped uploads.
    with access_scope(scoped.editor):
        for key in ("private", "foreign"):
            document_id = scoped.documents[key]
            assert code("document_series_not_found", service.get, document_id).status_code == 404
            code("document_revision_not_found", service.by_document, document_id)
            code("document_series_not_found", service.authorize_write, document_id)
        code("document_series_not_found", service.get, uuid4())
        items = service.list().items
        assert items and all(item.knowledge_base_id == scoped.kb_a for item in items)
        code("document_series_not_found", service.list, 50, scoped.documents["foreign"])
        routed = replace(scoped.editor, knowledge_base_id=scoped.kb_private)
        with access_scope(routed):
            code("document_series_not_found", service.get, scoped.documents["public"])
    with access_scope(scoped.reader):
        code("knowledge_base_write_forbidden", service.authorize_write, scoped.documents["public"])


def test_paginated_history_and_public_payloads_are_safe(environment, versions, pipeline_settings):
    first = submit(environment, pipeline_settings)
    submit(environment, pipeline_settings, series_id=first.series_id, expected_base_revision=1)
    history = versions.revisions(first.series_id, 1)
    assert history.items[0].revision_no == 2 and history.next_before_revision_no == 2
    tail = versions.revisions(first.series_id, 1, history.next_before_revision_no)
    assert tail.items[0].revision_no == 1 and tail.next_before_revision_no is None
    page = versions.list(1)
    assert len(page.items) == 1
    if page.next_cursor:
        assert versions.list(100, page.next_cursor).items
    serialized = versions.get(first.series_id).model_dump_json()
    for forbidden in ("claim_token", "object_key", "plan", "vector", "principal_id"):
        assert f'"{forbidden}"' not in serialized
    with environment.service.database.sessions() as session:
        row = session.get(IngestionJobRow, first.id)
        revision = session.scalar(
            select(DocumentRevisionRow).where(DocumentRevisionRow.job_id == first.id)
        )
        assert revision.target_document_id == row.target_document_id


def test_publication_requires_artifacts_and_registration_checks_immutable_identity(
    environment, versions, pipeline_settings
):
    job = submit(environment, pipeline_settings)
    with environment.service.database.sessions.begin() as session:
        row = session.scalar(
            select(IngestionJobRow).where(IngestionJobRow.id == job.id).with_for_update()
        )
        code("document_revision_inconsistent", versions.publish_in_session, session, row)
    assert versions.get(job.series_id).current_document_id is None
    assert versions.revisions(job.series_id).items[0].state == "pending"
    doc = legacy(environment)
    with environment.service.database.sessions.begin() as session:
        row = session.get(DocumentRow, doc.id)
        previous = row.sha256
        row.sha256 = "f" * 64
        with session.no_autoflush:
            code(
                "document_revision_inconsistent", versions.register_legacy_in_session, session, row
            )
        row.sha256 = previous
    assert versions.by_document(doc.id).source_sha256 == previous
