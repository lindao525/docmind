"""Opt-in integration tests against real PostgreSQL and S3, isolated per schema/bucket."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic import command
from alembic.config import Config
from docx import Document
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import SQLAlchemyError

from app.access.context import legacy_context
from app.config import Settings
from app.database import ChunkRow, ChunkSetRow, ContentRow, Database, DocumentRow, ModelCallRow
from app.documents.chunk_models import ChunkOptions
from app.documents.chunk_storage import ChunkStorage
from app.documents.chunking import ChunkEngine
from app.documents.models import ParsedDocument, ParsedSection
from app.documents.parsers import default_parsers
from app.documents.storage import DocumentStorage, parsed_digest
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError, EmbeddingProfile
from app.errors import APIError
from app.main import create_app
from app.object_store import ObjectStoreError, S3ObjectStore
from scripts.build_document_samples import docx_bytes, pdf_bytes


@dataclass
class StorageEnvironment:
    settings: Settings
    service: DocumentStorage
    schema: str


@pytest.fixture(scope="module")
def environment():
    settings = Settings()
    if not settings.storage_enabled:
        pytest.skip("Real PostgreSQL/S3 integration requires configured local storage")
    suffix = uuid4().hex
    schema = f"docmind_test_{suffix}"
    # The application owns only this isolated schema; never truncate development documents.
    assert settings.postgres_admin_password is not None, (
        "Local integration needs test administration credentials"
    )
    admin_url = make_url(settings.database_url.get_secret_value()).set(
        username="docmind_admin", password=settings.postgres_admin_password.get_secret_value()
    )
    administration = create_engine(admin_url)
    with administration.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}" AUTHORIZATION docmind'))
    engine = create_engine(
        settings.database_url.get_secret_value(),
        connect_args={"options": f"-csearch_path={schema}", "connect_timeout": 5},
    )
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
        command.upgrade(config, "head")
    isolated = settings.model_copy(
        update={
            "s3_bucket": f"docmind-test-{suffix}",
            "access_mode": "local",
            "ingestion_enabled": False,
            # Legacy fixtures exercise their original contracts. Resource/cache
            # integration tests explicitly enable these with isolated Redis keys.
            "resource_enabled": False,
            "answer_cache_enabled": False,
            "observability_enabled": False,
        }
    )
    objects = S3ObjectStore(isolated)
    objects.client.create_bucket(Bucket=objects.bucket)
    service = DocumentStorage(
        Database("", engine=engine, access_context=legacy_context()), objects, default_parsers()
    )
    try:
        yield StorageEnvironment(isolated, service, schema)
    finally:
        # Cleanup only this test's generated bucket and schema, never user resources.
        assert objects.bucket == f"docmind-test-{suffix}"
        listing = objects.client.list_objects_v2(Bucket=objects.bucket)
        for item in listing.get("Contents", []):
            objects.client.delete_object(Bucket=objects.bucket, Key=item["Key"])
        objects.client.delete_bucket(Bucket=objects.bucket)
        service.close()
        with administration.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        administration.dispose()


@pytest.fixture
def client(environment: StorageEnvironment):
    with TestClient(
        create_app(environment.settings, document_storage=environment.service)
    ) as client:
        yield client


def upload(client: TestClient, content: bytes = b"original text"):
    return client.post("/api/v1/documents", files={"file": ("policy.md", content, "text/markdown")})


def test_persist_full_text_sections_original_and_reconnect(
    client: TestClient, environment: StorageEnvironment
) -> None:
    content = b"\xef\xbb\xbf" + "# 制度\r\n".encode() + b"a" * 700
    response = upload(client, content)
    assert response.status_code == 201, response.text
    body = response.json()
    document_id = body["id"]
    assert body["persisted"] is True and body["status"] == "parsed"
    assert body["sha256"] == sha256(content).hexdigest()
    assert body["created_at"].endswith("Z") or "+" in body["created_at"]
    assert "object_key" not in body
    with TestClient(
        create_app(environment.settings, document_storage=environment.service)
    ) as other:
        assert other.get(f"/api/v1/documents/{document_id}").status_code == 200
        parsed = other.get(f"/api/v1/documents/{document_id}/content").json()
        assert parsed["text"] == "# 制度\n" + "a" * 700
        assert len(parsed["text"]) > 500
        assert parsed["sections"][0]["text"] == parsed["text"]
        downloaded = other.get(f"/api/v1/documents/{document_id}/original")
        assert downloaded.content == content
        assert downloaded.headers["x-content-type-options"] == "nosniff"
        assert downloaded.headers["content-disposition"].startswith("attachment;")
        assert other.get("/ready").status_code == 200


def test_duplicate_bytes_have_distinct_identity(client: TestClient) -> None:
    first, second = upload(client).json(), upload(client).json()
    assert first["sha256"] == second["sha256"]
    assert first["id"] != second["id"]


def test_unknown_invalid_and_unconfigured_documents(client: TestClient) -> None:
    assert client.get(f"/api/v1/documents/{uuid4()}").status_code == 404
    assert client.get("/api/v1/documents/not-a-uuid").status_code == 422
    with TestClient(
        create_app(
            Settings(_env_file=None, storage_enabled=False),
            access_provider=lambda request: legacy_context(),
        )
    ) as unconfigured:
        assert unconfigured.get("/health").status_code == 200
        assert unconfigured.get("/ready").status_code == 503
        assert upload(unconfigured).json()["error"]["code"] == "storage_not_configured"


def test_object_write_failure_leaves_durable_record(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*args):
        raise ObjectStoreError()

    monkeypatch.setattr(environment.service.objects, "put", unavailable)
    response = upload(client)
    assert response.status_code == 503
    document_id = response.json()["error"]["context"]["document_id"]
    metadata = client.get(f"/api/v1/documents/{document_id}").json()
    assert metadata["status"] == "failed"
    assert metadata["failure_code"] == "object_write_failed"
    assert client.get(f"/api/v1/documents/{document_id}/content").status_code == 409
    repair = client.post(f"/api/v1/documents/{document_id}/reconcile")
    assert repair.json()["error"]["code"] == "original_missing"


def test_lost_object_acknowledgment_can_recover(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_put = environment.service.objects.put

    def lose_acknowledgment(*args):
        original_put(*args)
        raise ObjectStoreError()

    monkeypatch.setattr(environment.service.objects, "put", lose_acknowledgment)
    response = upload(client)
    assert response.status_code == 503
    document_id = response.json()["error"]["context"]["document_id"]
    repair = client.post(f"/api/v1/documents/{document_id}/reconcile")
    assert repair.status_code == 200, repair.text
    assert repair.json()["status"] == "parsed"
    assert client.get(f"/api/v1/documents/{document_id}/original").content == b"original text"
    assert client.post(f"/api/v1/documents/{document_id}/reconcile").status_code == 200


@pytest.mark.parametrize("after_commit", [False, True])
def test_database_finalize_failure_never_deletes_original(
    client: TestClient,
    environment: StorageEnvironment,
    monkeypatch: pytest.MonkeyPatch,
    after_commit: bool,
) -> None:
    original_finalize = environment.service._finalize

    def fail_finalize(*args):
        if after_commit:
            original_finalize(*args)
        raise SQLAlchemyError("simulated missing database acknowledgment")

    monkeypatch.setattr(environment.service, "_finalize", fail_finalize)
    response = upload(client)
    assert response.status_code == 503
    document_id = response.json()["error"]["context"]["document_id"]
    expected_status = "parsed" if after_commit else "uploading"
    assert client.get(f"/api/v1/documents/{document_id}").json()["status"] == expected_status
    monkeypatch.setattr(environment.service, "_finalize", original_finalize)
    assert client.post(f"/api/v1/documents/{document_id}/reconcile").status_code == 200
    assert client.get(f"/api/v1/documents/{document_id}/original").content == b"original text"
    with environment.service.database.sessions() as session:
        assert (
            len(
                session.scalars(
                    select(ContentRow).where(ContentRow.document_id == UUID(document_id))
                ).all()
            )
            == 1
        )


def test_corrupt_original_is_detected(client: TestClient, environment: StorageEnvironment) -> None:
    document_id = upload(client).json()["id"]
    with environment.service.database.sessions() as session:
        row = session.get(DocumentRow, UUID(document_id))
        environment.service.objects.put(row.object_key, b"bad", "not-the-recorded-digest")
    response = client.get(f"/api/v1/documents/{document_id}/original")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "original_integrity_error"


def test_initial_state_is_a_real_database_intent(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_put = environment.service.objects.put

    def inspect_reserved_row(key, content, digest):
        document_id = UUID(key.split("/")[-2])
        with environment.service.database.sessions() as session:
            row = session.get(DocumentRow, document_id)
            assert row.status == "uploading"
            assert session.get(ContentRow, document_id) is None
        original_put(key, content, digest)

    monkeypatch.setattr(environment.service.objects, "put", inspect_reserved_row)
    assert upload(client).status_code == 201


def test_recovery_rejects_changed_text_even_with_same_length_and_parser_version(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    original_finalize = environment.service._finalize

    def fail_before_commit(*args):
        raise SQLAlchemyError("simulated failure before finalize")

    monkeypatch.setattr(environment.service, "_finalize", fail_before_commit)
    response = upload(client)
    document_id = response.json()["error"]["context"]["document_id"]
    monkeypatch.setattr(environment.service, "_finalize", original_finalize)
    parser = environment.service.parsers.find(".md")
    monkeypatch.setattr(
        parser,
        "parse",
        lambda content: ParsedDocument(
            format="markdown",
            parser="utf8-text-v1",
            sections=(ParsedSection(text="ORIGINAL TEXT"),),
        ),
    )
    repair = client.post(f"/api/v1/documents/{document_id}/reconcile")
    assert repair.status_code == 409
    assert repair.json()["error"]["code"] == "parse_result_changed"


def test_readiness_distinguishes_dependency_failure_from_liveness(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable():
        raise ObjectStoreError()

    monkeypatch.setattr(environment.service.objects, "check", unavailable)
    assert client.get("/health").status_code == 200
    assert client.get("/ready").status_code == 503


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_rich_format_sources_survive_real_storage_and_download(
    client: TestClient, environment: StorageEnvironment, kind: str
) -> None:
    original = pdf_bytes(["住宿 500 元", "申请材料 发票"]) if kind == "pdf" else docx_bytes()
    response = client.post("/api/v1/documents", files={"file": (f"source.{kind}", original)})
    assert response.status_code == 201, response.text
    document_id = response.json()["id"]
    with TestClient(
        create_app(environment.settings, document_storage=environment.service)
    ) as other:
        body = other.get(f"/api/v1/documents/{document_id}/content").json()
        assert "500" in body["text"]
        assert other.get(f"/api/v1/documents/{document_id}/original").content == original
        if kind == "pdf":
            assert [section["page_number"] for section in body["sections"]] == [1, 2]
        else:
            table = next(
                section for section in body["sections"] if section["source"]["kind"] == "table"
            )
            assert table["table_rows"][1] == ["一线城市", "500 元"]
            assert table["heading"] == "示例员工报销制度 / 住宿费用"


def test_parser_warnings_are_persisted_in_metadata_and_full_content(client: TestClient) -> None:
    document = Document(BytesIO(docx_bytes()))
    document.sections[0].header.paragraphs[0].text = "Header retained only in original"
    output = BytesIO()
    document.save(output)
    response = client.post("/api/v1/documents", files={"file": ("notice.docx", output.getvalue())})
    assert response.status_code == 201, response.text
    document_id = response.json()["id"]
    notices = response.json()["warnings"]
    assert {item["code"] for item in notices} == {"docx_auxiliary_parts_omitted"}
    assert client.get(f"/api/v1/documents/{document_id}").json()["warnings"] == notices
    assert client.get(f"/api/v1/documents/{document_id}/content").json()["warnings"] == notices


@pytest.mark.parametrize("kind", ["pdf", "docx"])
def test_rich_source_fingerprints_can_recover_unfinished_imports(
    client: TestClient, environment: StorageEnvironment, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    finalize = environment.service._finalize

    def fail(*args):
        raise SQLAlchemyError("simulated finalize failure")

    monkeypatch.setattr(environment.service, "_finalize", fail)
    content = pdf_bytes(["First", "", "Third"]) if kind == "pdf" else docx_bytes()
    response = client.post("/api/v1/documents", files={"file": (f"recover.{kind}", content)})
    assert response.status_code == 503, response.text
    document_id = response.json()["error"]["context"]["document_id"]
    monkeypatch.setattr(environment.service, "_finalize", finalize)
    restored = client.post(f"/api/v1/documents/{document_id}/reconcile")
    assert restored.status_code == 200, restored.text
    assert restored.json()["status"] == "parsed"
    assert client.get(f"/api/v1/documents/{document_id}/original").content == content


def test_invalid_format_is_rejected_before_any_database_intent(
    client: TestClient, environment: StorageEnvironment
) -> None:
    with environment.service.database.sessions() as session:
        before = session.scalar(select(func.count()).select_from(DocumentRow))
    response = client.post("/api/v1/documents", files={"file": ("broken.docx", b"PKbroken")})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_docx"
    with environment.service.database.sessions() as session:
        assert session.scalar(select(func.count()).select_from(DocumentRow)) == before


def chunk_document(client):
    response = upload(client, ("This is a source paragraph. " * 30).encode())
    assert response.status_code == 201, response.text
    return response.json()["id"]


def chunk_path(document_id):
    return f"/api/v1/documents/{document_id}/chunk-sets"


def test_chunk_sets_persist_reuse_and_page_without_duplicates(client, environment) -> None:
    document_id = chunk_document(client)
    path = chunk_path(document_id)
    options = {"max_chars": 96, "overlap_chars": 12}
    response = client.post(path, json=options)
    assert response.status_code == 201, response.text
    original = response.json()["chunk_set"]
    repeated = client.post(path, json=options)
    assert repeated.status_code == 200 and repeated.json()["reused"] is True
    assert repeated.json()["chunk_set"] == original
    chunks, cursor = [], 0
    while True:
        page = client.get(
            f"{path}/{original['id']}/chunks", params={"limit": 2, "after_ordinal": cursor}
        ).json()
        chunks.extend(page["items"])
        if page["next_after_ordinal"] is None:
            break
        cursor = page["next_after_ordinal"]
    assert len(chunks) == original["chunk_count"]
    assert [item["ordinal"] for item in chunks] == list(range(1, len(chunks) + 1))
    assert len({item["id"] for item in chunks}) == len(chunks)
    with TestClient(
        create_app(environment.settings, document_storage=environment.service)
    ) as other:
        assert other.get(f"{path}/{original['id']}").json() == original
        assert (
            other.get(f"{path}/{original['id']}/source").json()["text"]
            == "This is a source paragraph. " * 30
        )


def test_chunk_policy_versions_have_stable_cursor_history(client) -> None:
    document_id = chunk_document(client)
    path = chunk_path(document_id)
    identifiers = []
    for size in (96, 128, 160):
        result = client.post(path, json={"max_chars": size, "overlap_chars": 12})
        assert result.status_code == 201, result.text
        identifiers.append(result.json()["chunk_set"]["id"])
    first = client.get(path, params={"limit": 2}).json()
    assert [item["id"] for item in first["items"]] == identifiers[::-1][:2]
    second = client.get(path, params={"limit": 2, "before": first["next_cursor"]}).json()
    assert [item["id"] for item in second["items"]] == [identifiers[0]]
    assert second["next_cursor"] is None


def test_chunk_set_scope_is_bound_to_document(client) -> None:
    first, other = chunk_document(client), chunk_document(client)
    result = client.post(chunk_path(first)).json()["chunk_set"]
    for suffix in ("", "/source", "/chunks"):
        assert client.get(f"{chunk_path(other)}/{result['id']}{suffix}").status_code == 404
    assert client.get(chunk_path(other), params={"before": result["id"]}).status_code == 404
    assert client.post(chunk_path(uuid4())).status_code == 404


def test_invalid_chunk_options_are_not_silently_adjusted(client) -> None:
    path = chunk_path(chunk_document(client))
    for body in (
        {"max_chars": 64},
        {"max_chars": 64, "overlap_chars": 64},
        {"unknown": 1},
        {"max_chars": 0},
    ):
        assert client.post(path, json=body).status_code == 422
    assert client.get(path, params={"limit": 101}).status_code == 422


def test_concurrent_chunk_builders_publish_one_complete_set(client, environment) -> None:
    document_id = UUID(chunk_document(client))
    service = ChunkStorage(environment.service.database, environment.settings)
    options = ChunkOptions(max_chars=96, overlap_chars=12)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: service.build(document_id, options), range(4)))
    assert sum(not result.reused for result in results) == 1
    assert len({result.chunk_set.id for result in results}) == 1
    with service.database.sessions() as session:
        count = session.scalar(
            select(func.count())
            .select_from(ChunkSetRow)
            .where(ChunkSetRow.document_id == document_id)
        )
        assert count == 1
        actual = session.scalar(
            select(func.count())
            .select_from(ChunkRow)
            .where(ChunkRow.chunk_set_id == results[0].chunk_set.id)
        )
        assert actual == results[0].chunk_set.chunk_count


def test_chunk_publication_rolls_back_all_rows_on_insert_failure(client, environment) -> None:
    document_id = UUID(chunk_document(client))
    path = chunk_path(document_id)

    def fail(mapper, connection, target):
        if target.ordinal == 2:
            raise SQLAlchemyError("simulated chunk persistence failure")

    event.listen(ChunkRow, "before_insert", fail)
    try:
        response = client.post(path, json={"max_chars": 96, "overlap_chars": 12})
        assert response.status_code == 503, response.text
    finally:
        event.remove(ChunkRow, "before_insert", fail)
    with environment.service.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(ChunkSetRow)
                .where(ChunkSetRow.document_id == document_id)
            )
            == 0
        )
    assert client.post(path, json={"max_chars": 96, "overlap_chars": 12}).status_code == 201


def test_retry_after_lost_chunk_response_reuses_committed_result(client, monkeypatch) -> None:
    document_id = chunk_document(client)
    service = client.app.state.chunk_storage
    original = service.build
    observed = []

    def lose_response(*args):
        result = original(*args)
        observed.append(result.chunk_set.id)
        raise APIError(503, "test_lost_response", "Simulated missing response")

    monkeypatch.setattr(service, "build", lose_response)
    assert client.post(chunk_path(document_id)).status_code == 503
    monkeypatch.setattr(service, "build", original)
    retry = client.post(chunk_path(document_id))
    assert retry.status_code == 200
    assert retry.json()["chunk_set"]["id"] == str(observed[0])


def change_parsed_source(environment, document_id, value):
    with environment.service.database.sessions.begin() as session:
        row = session.get(DocumentRow, UUID(document_id))
        content = session.get(ContentRow, UUID(document_id))
        parsed = ParsedDocument(
            format=row.format, parser="fixture-reparse-v2", sections=(ParsedSection(text=value),)
        )
        row.parser = parsed.parser
        row.parsed_sha256 = parsed_digest(parsed)
        row.char_count, row.section_count = len(value), 1
        content.text = value
        content.sections = [{"text": value, "page_number": None, "heading": None}]


def test_historical_chunk_source_snapshot_survives_parse_changes(client, environment) -> None:
    document_id = chunk_document(client)
    path = chunk_path(document_id)
    first = client.post(path).json()["chunk_set"]
    original = client.get(f"{path}/{first['id']}/source").json()
    change_parsed_source(environment, document_id, "New version of source")
    second = client.post(path).json()["chunk_set"]
    assert second["id"] != first["id"]
    assert client.get(f"{path}/{first['id']}/source").json() == original
    assert client.get(f"{path}/{second['id']}/source").json()["text"] == "New version of source"


def test_changed_or_corrupt_source_cannot_publish_stale_chunks(
    client, environment, monkeypatch
) -> None:
    document_id = chunk_document(client)
    build = ChunkEngine.build

    def change_during_build(*args):
        result = build(*args)
        change_parsed_source(environment, document_id, "Changed during computation")
        return result

    monkeypatch.setattr(ChunkEngine, "build", change_during_build)
    response = client.post(chunk_path(document_id))
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "chunk_input_changed"
    with environment.service.database.sessions() as session:
        assert (
            session.scalar(
                select(func.count())
                .select_from(ChunkSetRow)
                .where(ChunkSetRow.document_id == UUID(document_id))
            )
            == 0
        )


def test_chunking_rejects_corrupt_content_before_build(client, environment) -> None:
    document_id = chunk_document(client)
    with environment.service.database.sessions.begin() as session:
        session.get(ContentRow, UUID(document_id)).text = "Unverified replacement"
    response = client.post(chunk_path(document_id))
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "content_structure_mismatch"


def test_docx_table_headers_and_parser_warnings_reach_chunk_storage(client) -> None:
    document = Document(BytesIO(docx_bytes()))
    document.sections[0].header.paragraphs[0].text = "not parsed"
    stream = BytesIO()
    document.save(stream)
    document_id = client.post(
        "/api/v1/documents", files={"file": ("table.docx", stream.getvalue())}
    ).json()["id"]
    response = client.post(chunk_path(document_id), json={"max_chars": 64, "overlap_chars": 4})
    assert response.status_code == 201, response.text
    info = response.json()["chunk_set"]
    assert {warning["code"] for warning in info["parse_warnings"]} == {
        "docx_auxiliary_parts_omitted"
    }
    assert "table_header_assumption" in {warning["code"] for warning in info["warnings"]}
    items = client.get(f"{chunk_path(document_id)}/{info['id']}/chunks").json()["items"]
    table_chunks = [
        chunk
        for chunk in items
        if any(citation["role"] == "table_header" for citation in chunk["citations"])
    ]
    assert table_chunks and all("每日上限" in chunk["context_text"] for chunk in table_chunks)


def budget_profile():
    return EmbeddingProfile(
        provider="dashscope-beijing",
        deployment="integration-no-network",
        model="text-embedding-v4",
        revision="test-v1",
        dimensions=1024,
        tokenizer="test-counter",
        input_policy="test-policy",
    )


def test_budget_reservation_survives_new_service_and_unknown_failure(environment):
    database, job = environment.service.database, uuid4()
    ledger = ModelBudget(database, Decimal("50"), Decimal("0.004096"), job)
    identifier = ledger.reserve(budget_profile(), 8192, "embedding")
    ledger.finish(identifier, None, settle=False)
    recreated = ModelBudget(database, Decimal("50"), Decimal("0.004096"), job)
    with pytest.raises(EmbeddingError) as error:
        recreated.reserve(budget_profile(), 1, "embedding")
    assert error.value.code == "budget_exceeded"
    with database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.status == "uncertain" and row.amount_micro_cny == 4096


def test_budget_success_settles_verified_usage_once(environment):
    database = environment.service.database
    ledger = ModelBudget(database, Decimal("50"), Decimal("1"), uuid4())
    identifier = ledger.reserve(budget_profile(), 8192, "embedding")
    ledger.finish(identifier, 3, settle=True)
    with database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.status == "succeeded" and row.amount_micro_cny == 2
        assert row.reported_tokens == 3
    with pytest.raises(EmbeddingError) as error:
        ledger.finish(identifier, 1, settle=True)
    assert error.value.code == "budget_state"


def test_unverified_tokenizer_price_retains_full_allowance(environment):
    database = environment.service.database
    ledger = ModelBudget(database, Decimal("50"), Decimal("1"), uuid4())
    identifier = ledger.reserve(budget_profile(), 8192, "tokenization")
    ledger.finish(identifier, 3, settle=False)
    with database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.status == "succeeded" and row.reported_tokens == 3
        assert row.amount_micro_cny == 4096


def test_concurrent_jobs_share_atomic_monthly_budget(environment):
    database = environment.service.database
    with database.sessions() as session:
        existing = session.scalar(select(func.coalesce(func.sum(ModelCallRow.amount_micro_cny), 0)))
    monthly = Decimal(existing + 8192) / 1_000_000

    def reserve(_):
        ledger = ModelBudget(database, monthly, Decimal("1"), uuid4())
        try:
            return ledger.reserve(budget_profile(), 8192, "embedding")
        except EmbeddingError as error:
            assert error.code == "budget_exceeded"
            return None

    with ThreadPoolExecutor(max_workers=4) as pool:
        identifiers = list(pool.map(reserve, range(4)))
    assert sum(identifier is not None for identifier in identifiers) == 2


def test_invalid_reported_usage_keeps_reservation(environment):
    database = environment.service.database
    ledger = ModelBudget(database, Decimal("50"), Decimal("1"), uuid4())
    identifier = ledger.reserve(budget_profile(), 8192, "embedding")
    ledger.finish(identifier, 8193, settle=True)
    with database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.status == "uncertain" and row.amount_micro_cny == 4096
