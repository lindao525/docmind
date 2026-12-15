"""Real isolated namespace publications; no paid models or production mutations."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4, uuid5

import pytest
from sqlalchemy import select, text
from test_retrieval_integration import prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import KeywordIndexRow
from app.errors import APIError
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexInfo, KeywordIndexService
from app.retrieval.models import IndexReference


@pytest.fixture
def namespaces(environment, vectors):
    services = []
    try:
        for _ in range(2):
            prefix = "docmind_test_" + uuid4().hex
            settings = environment.settings.model_copy(update={"opensearch_index_prefix": prefix})
            service = KeywordIndexService(vectors, OpenSearchStore(settings))
            assert service.store.index_name.startswith(prefix + "_")
            services.append(service)
            service.check()
        yield tuple(services)
    finally:
        for service in services:
            # Only delete exact physical indexes created by this test fixture.
            assert service.store.index_name.startswith("docmind_test_")
            service.store.request("DELETE", service.store.index_name, allow_missing=True)
            service.close()


@pytest.fixture(scope="module", autouse=True)
def production_publications_are_read_only(environment):
    """Snapshot existing production rows without switching the test search_path.

    Only existing production IDs are compared, so unrelated new experimental
    publications do not invalidate this check. Nothing writes to public here.
    """
    production_name = environment.settings.opensearch_index_prefix + "_" + SCHEMA_SHA[:20]
    statement = text(
        "SELECT id, to_jsonb(k) AS snapshot FROM public.keyword_indexes k "
        "WHERE index_name = :index_name"
    )
    with environment.service.database.engine.connect() as connection:
        before = {
            row.id: row.snapshot
            for row in connection.execute(statement, {"index_name": production_name})
        }
    yield
    with environment.service.database.engine.connect() as connection:
        after = {
            row.id: row.snapshot
            for row in connection.execute(statement, {"index_name": production_name})
        }
    assert {identifier: after.get(identifier) for identifier in before} == before


def legacy_id(ref, manifest):
    return uuid5(ref.index_id, "keyword:" + SCHEMA_SHA + ":" + manifest)


def publication(service, identifier):
    with service.database.sessions() as session:
        return KeywordIndexInfo.model_validate(session.get(KeywordIndexRow, identifier))


def test_same_vector_source_publishes_independent_physical_namespaces(
    vector_client, vectors, namespaces
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    first, second = namespaces
    a, b = first.build(ref), second.build(ref)
    assert a.id != b.id and a.index_name != b.index_name
    assert a.vector_index_id == b.vector_index_id == ref.index_id
    assert a.manifest_sha256 == b.manifest_sha256
    assert a.schema_sha256 == b.schema_sha256 == SCHEMA_SHA
    assert a.point_count == b.point_count > 0
    assert a.state == b.state == "ready"
    assert first._manifest(ref)[2] == second._manifest(ref)[2]
    assert first._manifest(ref)[0] == a.id and second._manifest(ref)[0] == b.id
    assert first.build(ref).id == a.id and second.build(ref).id == b.id
    with vectors.database.sessions() as session:
        rows = session.scalars(
            select(KeywordIndexRow).where(KeywordIndexRow.vector_index_id == ref.index_id)
        ).all()
        assert {r.id for r in rows} == {a.id, b.id}
        assert session.get(KeywordIndexRow, legacy_id(ref, a.manifest_sha256)) is None
    assert first.search("材料", [ref], 5) and second.search("材料", [ref], 5)


@pytest.mark.parametrize("damaged_side", [0, 1])
def test_corruption_and_replay_affect_only_the_owning_namespace(
    vector_client, vectors, namespaces, damaged_side
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    results = [service.build(ref) for service in namespaces]
    damaged, healthy = namespaces[damaged_side], namespaces[1 - damaged_side]
    document = damaged._manifest(ref)[2][0]
    damaged.store.request(
        "PUT",
        damaged.store.index_name + "/_doc/" + document["point_id"] + "?refresh=wait_for",
        {**document, "text": "Corrupted text in one isolated namespace"},
    )
    with pytest.raises(APIError) as exc:
        damaged.preflight([ref])
    assert exc.value.status_code == 409
    healthy.preflight([ref])
    assert healthy.search("材料", [ref], 5)
    assert publication(healthy, results[1 - damaged_side].id) == results[1 - damaged_side]
    repaired = damaged.build(ref)
    assert repaired.id == results[damaged_side].id and repaired.state == "ready"
    damaged.preflight([ref])
    assert damaged.search("材料", [ref], 5)
    assert publication(healthy, results[1 - damaged_side].id) == results[1 - damaged_side]


def test_existing_correct_legacy_publication_is_reused_without_retargeting(
    vector_client, vectors, namespaces
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    legacy_service, other = namespaces
    _, manifest, documents, _ = legacy_service._manifest(ref)
    identifier = legacy_id(ref, manifest)
    # This represents a genuine old publication: authoritative vector source,
    # exact schema/manifest/count and matching physical documents, not a fake ID.
    legacy_service.store.ensure_index(create=True)
    legacy_service.store.upsert(documents)
    legacy_service.store.verify_documents(ref.index_id, documents)
    with vectors.database.sessions.begin() as session:
        session.add(
            KeywordIndexRow(
                id=identifier,
                vector_index_id=ref.index_id,
                schema_sha256=SCHEMA_SHA,
                manifest_sha256=manifest,
                index_name=legacy_service.store.index_name,
                state="ready",
                point_count=len(documents),
            )
        )
    original = publication(legacy_service, identifier)
    assert legacy_service._manifest(ref)[0] == identifier
    legacy_service.preflight([ref])
    assert publication(legacy_service, identifier) == original
    different = other.build(ref)
    assert different.id != identifier and different.index_name != original.index_name
    # Publishing the same source elsewhere must not change the old namespace,
    # its state, source ownership, manifest, or physical document verification.
    assert publication(legacy_service, identifier) == original
    legacy_service.preflight([ref])
    rebuilt = legacy_service.build(ref)
    assert rebuilt.id == identifier and rebuilt.index_name == original.index_name
    assert rebuilt.manifest_sha256 == original.manifest_sha256 and rebuilt.state == "ready"
    assert other.build(ref).id == different.id
    other.preflight([ref])
    with vectors.database.sessions() as session:
        rows = session.scalars(
            select(KeywordIndexRow).where(KeywordIndexRow.vector_index_id == ref.index_id)
        ).all()
        assert {r.id for r in rows} == {identifier, different.id}


def test_concurrent_distinct_namespaces_do_not_share_publication_rows(
    vector_client, vectors, namespaces
):
    source, _, _ = prepare(vector_client, vectors)
    ref = IndexReference(**source)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = list(pool.map(lambda service: service.build(ref), namespaces))
    assert first.id != second.id and first.index_name != second.index_name
    assert first.state == second.state == "ready"
    for service, result in zip(namespaces, (first, second), strict=True):
        assert service._manifest(ref)[0] == result.id
        service.preflight([ref])
