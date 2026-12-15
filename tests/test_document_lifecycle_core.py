"""Real isolated PostgreSQL: CAS, durable cleanup, grants and native write fencing."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Barrier, Event
from uuid import uuid4

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment

from app.access.context import access_scope
from app.database import DocumentLifecycleRow, DocumentMaintenanceRow, DocumentRow
from app.documents.lifecycle import LifecycleService, lifecycle_state, mutation_guard
from app.documents.models import ParsedUpload
from app.errors import APIError


def create_document(service, kb_id=None):
    content = b"all revisions share this logical lifecycle"
    parsed = service.parsers.find(".txt").parse(content)
    return service.create(
        ParsedUpload("lifecycle.txt", content, "text/plain", parsed, sha256(content).hexdigest()),
        kb_id,
    )


def expect_code(expected, function, *args, **kwargs):
    with pytest.raises(APIError) as error:
        function(*args, **kwargs)
    assert error.value.code == expected


def test_delete_cas_and_cleanup_intent_are_atomic_and_idempotent(environment):
    database = environment.service.database
    document = create_document(environment.service)
    service = LifecycleService(database)
    assert service.snapshot(document.id).generation == 0
    deleted = service.delete(document.id, 0)
    assert deleted.generation == 1 and deleted.deleted
    assert deleted.maintenance_id is not None
    with database.sessions() as session:
        assert lifecycle_state(session, document.id) == (1, True)
        job = session.get(DocumentMaintenanceRow, deleted.maintenance_id)
        assert (job.kind, job.status, job.expected_generation) == ("cleanup", "queued", 1)
        retained = session.get(DocumentRow, document.id)
        assert retained is not None
        original = environment.service.objects.read(retained.object_key, retained.size_bytes)
        assert sha256(original).hexdigest() == retained.sha256
    expect_code("document_lifecycle_conflict", service.delete, document.id, 0)
    repeated = service.delete(document.id, 1)
    assert repeated.maintenance_id == deleted.maintenance_id
    assert service.snapshot(document.id, audit=True).deleted
    expect_code("document_series_not_found", service.snapshot, document.id)


def test_competing_generation_zero_deletes_have_exactly_one_winner(environment):
    database = environment.service.database
    document = create_document(environment.service)
    service = LifecycleService(database)
    barrier = Barrier(2)

    def contender(_):
        barrier.wait()
        try:
            return service.delete(document.id, 0)
        except APIError as error:
            return error

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(contender, range(2)))
    assert sum(not isinstance(result, APIError) for result in results) == 1
    assert [result.code for result in results if isinstance(result, APIError)] == [
        "document_lifecycle_conflict"
    ]
    with database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(DocumentMaintenanceRow)
                .where(DocumentMaintenanceRow.series_id == document.id)
            )
            == 1
        )


def test_outbox_failure_rolls_back_tombstone(environment, monkeypatch):
    database = environment.service.database
    document = create_document(environment.service)
    service = LifecycleService(database)

    def fail(*args, **kwargs):
        raise RuntimeError("injected durable enqueue failure")

    monkeypatch.setattr(service, "_enqueue", fail)
    with pytest.raises(RuntimeError, match="durable enqueue"):
        service.delete(document.id, 0)
    assert service.snapshot(document.id).generation == 0
    with database.sessions() as session:
        assert session.get(DocumentLifecycleRow, document.id) is None


def test_admin_only_restore_admission_keeps_tombstone_and_deduplicates(scoped):
    service = LifecycleService(scoped.service.database)
    with access_scope(scoped.admin):
        document = create_document(scoped.service, scoped.kb_a)
    with access_scope(scoped.reader):
        expect_code("knowledge_base_write_forbidden", service.delete, document.id, 0)
    with access_scope(scoped.editor):
        service.delete(document.id, 0)
        expect_code("organization_admin_required", service.snapshot, document.id, audit=True)
        expect_code(
            "organization_admin_required", service.request_maintenance, document.id, "restore", 1
        )
        expect_code("organization_admin_required", service.events, document.id)
    with access_scope(scoped.admin_b):
        expect_code("document_series_not_found", service.snapshot, document.id, audit=True)
    with access_scope(scoped.admin):
        first = service.request_maintenance(document.id, "restore", 1)
        second = service.request_maintenance(document.id, "restore", 1)
        assert first.id == second.id
        assert first.kind == "restore" and first.status == "queued"
        assert service.snapshot(document.id, audit=True).deleted
        expect_code(
            "document_lifecycle_conflict", service.request_maintenance, document.id, "restore", 0
        )
        page = service.events(document.id, limit=1)
        assert page.next_cursor is not None
        remainder = service.events(document.id, before=page.next_cursor)
        assert len(remainder.items) == 2


def test_audit_events_cannot_be_rewritten_or_deleted(environment):
    database = environment.service.database
    document = create_document(environment.service)
    LifecycleService(database).delete(document.id, 0)
    for statement in (
        "UPDATE document_lifecycle_events SET event_type = 'rewritten' WHERE series_id = :id",
        "DELETE FROM document_lifecycle_events WHERE series_id = :id",
        "TRUNCATE document_lifecycle_events",
    ):
        with pytest.raises(Exception, match="append-only"), database.sessions.begin() as session:
            session.execute(text(statement), {"id": document.id})


def test_running_job_requires_paired_persistent_lease(environment):
    database = environment.service.database
    document = create_document(environment.service)
    deleted = LifecycleService(database).delete(document.id, 0)
    with pytest.raises(IntegrityError), database.sessions.begin() as session:
        job = session.get(DocumentMaintenanceRow, deleted.maintenance_id)
        job.status = "running"


def test_exclusive_cleanup_waits_for_writer_and_guard_releases_after_exception(environment):
    database = environment.service.database
    document = create_document(environment.service)
    entered, release, cleanup_entered = Event(), Event(), Event()

    def writer():
        with mutation_guard(database, document.id) as generation:
            assert generation == 0
            entered.set()
            assert release.wait(10)

    def cleaner():
        with mutation_guard(database, series_id=document.id, allow_deleted=True, exclusive=True):
            cleanup_entered.set()

    with ThreadPoolExecutor(max_workers=2) as executor:
        writing = executor.submit(writer)
        assert entered.wait(10)
        # Delete visibility changes immediately even while an old native writer runs.
        LifecycleService(database).delete(document.id, 0)
        cleaning = executor.submit(cleaner)
        assert not cleanup_entered.wait(0.15)
        release.set()
        writing.result(timeout=10)
        cleaning.result(timeout=10)
    expect_code("document_not_found", _enter_guard, database, document.id)
    with (
        pytest.raises(RuntimeError, match="injected"),
        mutation_guard(database, series_id=document.id, allow_deleted=True, exclusive=True),
    ):
        raise RuntimeError("injected")
    with mutation_guard(database, series_id=document.id, allow_deleted=True, exclusive=True) as gen:
        assert gen == 1


def _enter_guard(database, document_id):
    with mutation_guard(database, document_id):
        raise AssertionError("deleted document unexpectedly entered mutation guard")


def test_request_validates_generation_before_storage(environment):
    service = LifecycleService(environment.service.database)
    for invalid in (-1, True, "0"):
        expect_code("invalid_request", service.delete, uuid4(), invalid)
