"""Durable HTTP admission, configuration and authorization without model calls."""

from contextlib import contextmanager
from hashlib import sha256
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError
from sqlalchemy.exc import SQLAlchemyError
from test_access_isolation import scoped as scoped
from test_document_storage import environment as environment

from app.config import Settings
from app.database import IngestionJobRow, IngestionOutboxRow
from app.documents.chunk_models import ChunkOptions
from app.documents.parsed_types import RawUpload
from app.errors import APIError
from app.ingestion.submission import SubmissionService
from app.main import create_app
from app.object_store import ObjectStoreError


@pytest.fixture
def admission(scoped):
    settings = scoped.settings.model_copy(
        update={
            "model_api_host": "https://dashscope.aliyuncs.com",
            "ingestion_max_pending_per_organization": 100,
            "ingestion_max_pending_jobs": 1000,
        }
    )
    return SubmissionService(scoped.service.database, scoped.service.objects, settings)


@contextmanager
def client_for(scoped, admission, context=None):
    app = create_app(
        scoped.settings,
        document_storage=scoped.service,
        ingestion_service=admission,
        access_provider=lambda request: context or scoped.editor,
    )
    with TestClient(app) as client:
        yield client


def upload(client, content=b"# durable source", suffix=".md", **kwargs):
    return client.post(
        "/api/v1/ingestion-jobs",
        files={"file": ("policy" + suffix, content, "text/plain")},
        **kwargs,
    )


def test_accepts_raw_source_freezes_plan_and_outbox_without_parsing(scoped, admission, monkeypatch):
    parser = scoped.service.parsers.find(".pdf")
    monkeypatch.setattr(parser, "parse", lambda content: pytest.fail("HTTP must not parse"))
    content = b"intentionally malformed PDF; parsing belongs to the worker"
    with client_for(scoped, admission) as client:
        response = upload(
            client,
            content,
            ".pdf",
            params={
                "max_chars": 321,
                "overlap_chars": 21,
                "include_heading": False,
                "knowledge_base_id": str(scoped.kb_a),
            },
        )
        assert response.status_code == 202, response.text
        result = response.json()
        assert response.headers["location"] == "/api/v1/ingestion-jobs/" + result["id"]
        assert result["status"] == "queued" and result["stage"] == "accepted"
        assert result["delivery_state"] == "pending"
        assert result["dispatch_attempts"] == 0
        assert result["last_dispatch_error_code"] is None
        assert result["last_published_at"] is None
        assert result["source_sha256"] == sha256(content).hexdigest()
        assert result["progress"] == {
            "completed_stages": 0,
            "total_stages": 6,
            "basis": "completed_stages_not_elapsed_time",
        }
        assert not ({"object_key", "plan", "principal_id", "claim_token"} & result.keys())
        job_id = UUID(result["id"])
        with admission.database.sessions() as session:
            row = session.get(IngestionJobRow, job_id)
            assert row.plan["chunk_policy"]["max_chars"] == 321
            assert row.plan["chunk_policy"]["overlap_chars"] == 21
            assert row.plan["chunk_policy"]["include_heading"] is False
            assert row.plan["schema"] == "ingestion-v1"
            assert "model_api_key" not in str(row.plan)
            assert session.get(IngestionOutboxRow, job_id).state == "pending"
            assert admission.objects.read(row.object_key, len(content)) == content
        state = client.get(response.headers["location"])
        assert state.status_code == 200 and state.json()["status"] == "queued"
        events = client.get(response.headers["location"] + "/events")
        assert events.status_code == 200 and len(events.json()) == 2
        listing = client.get("/api/v1/ingestion-jobs", params={"limit": 1})
        assert listing.status_code == 200 and len(listing.json()["items"]) == 1


def test_reader_rejected_before_reading_upload(scoped, admission, monkeypatch):
    async def forbidden_reader(*args):
        pytest.fail("Unauthorized request read raw upload")

    monkeypatch.setattr("app.ingestion.router.read_raw_upload", forbidden_reader)
    with client_for(scoped, admission, scoped.reader) as client:
        response = upload(client)
    assert response.status_code == 403


def test_same_kb_reader_can_read_job_foreign_and_unknown_are_uniform_404(scoped, admission):
    with client_for(scoped, admission) as client:
        accepted = upload(client).json()
    path = "/api/v1/ingestion-jobs/" + accepted["id"]
    with client_for(scoped, admission, scoped.reader) as client:
        assert client.get(path).status_code == 200
        assert client.get(path + "/events").status_code == 200
    with client_for(scoped, admission, scoped.admin_b) as client:
        for suffix in ("", "/events"):
            foreign = client.get(path + suffix)
            missing = client.get(f"/api/v1/ingestion-jobs/{uuid4()}" + suffix)
            assert foreign.status_code == missing.status_code == 404
            assert foreign.json() == missing.json()


@pytest.mark.parametrize(
    "parameters",
    [
        {"max_chars": 31},
        {"max_chars": 20001},
        {"overlap_chars": -1},
        {"max_chars": 100, "overlap_chars": 100},
        {"include_heading": "not-bool"},
        {"actor_id": str(uuid4())},
        {"model_api_host": "https://evil.test"},
        {"job_budget_cny": "10000"},
        {"token": "secret"},
        {"table_header_rows": 21},
    ],
)
def test_invalid_or_privileged_query_parameters_are_rejected(scoped, admission, parameters):
    with client_for(scoped, admission) as client:
        response = upload(client, params=parameters)
    assert response.status_code == 422, response.text
    assert "secret" not in response.text and "evil.test" not in response.text


@pytest.mark.parametrize(
    "fields",
    [
        [("file", ("a.md", b"a")), ("file", ("b.md", b"b"))],
        [("file", ("a.md", b"a")), ("actor_id", (None, "injected"))],
    ],
)
def test_rejects_extra_multipart_fields(scoped, admission, fields):
    with client_for(scoped, admission) as client:
        response = client.post("/api/v1/ingestion-jobs", files=fields)
    assert response.status_code == 422


def test_source_put_uncertain_keeps_intent_and_does_not_compensate_delete(
    scoped, admission, monkeypatch
):
    def failed_put(*args):
        raise ObjectStoreError()

    monkeypatch.setattr(admission.objects, "put_if_absent", failed_put)
    with client_for(scoped, admission) as client:
        response = upload(client)
        assert response.status_code == 503
        job_id = response.json()["error"]["context"]["job_id"]
        status = client.get("/api/v1/ingestion-jobs/" + job_id)
        assert status.json()["status"] == "needs_review"
    with admission.database.sessions() as session:
        assert session.get(IngestionOutboxRow, UUID(job_id)) is None


def test_confirm_commit_reply_lost_never_deletes_confirmed_source(scoped, admission, monkeypatch):
    original = admission.repository.confirm_source

    def lost_reply(job_id, **kwargs):
        original(job_id, **kwargs)
        raise SQLAlchemyError("private internal DSN should not escape")

    monkeypatch.setattr(admission.repository, "confirm_source", lost_reply)
    with client_for(scoped, admission) as client:
        response = upload(client)
        assert response.status_code == 503
        assert "DSN" not in response.text
        job_id = UUID(response.json()["error"]["context"]["job_id"])
        assert client.get(f"/api/v1/ingestion-jobs/{job_id}").json()["status"] == "queued"
    with admission.database.sessions() as session:
        row = session.get(IngestionJobRow, job_id)
        assert admission.objects.read(row.object_key, row.source_size_bytes) == b"# durable source"
        assert session.get(IngestionOutboxRow, job_id).state == "pending"


def test_capacity_error_does_not_upload_source(scoped, admission, monkeypatch):
    with client_for(scoped, admission) as client:
        assert upload(client).status_code == 202
    admission.repository.settings = admission.settings.model_copy(
        update={
            "ingestion_max_pending_jobs": 1,
        }
    )
    monkeypatch.setattr(
        admission.objects, "put_if_absent", lambda *args: pytest.fail("capacity consumed S3")
    )
    with client_for(scoped, admission) as client:
        response = upload(client)
    assert response.status_code == 429


def test_disabled_route_remains_authenticated_and_has_stable_503(scoped):
    settings = Settings(_env_file=None)
    with TestClient(create_app(settings)) as client:
        assert client.get("/api/v1/ingestion-jobs").status_code == 401
    with TestClient(
        create_app(
            scoped.settings,
            document_storage=scoped.service,
            access_provider=lambda request: scoped.reader,
        )
    ) as client:
        for path in ("/api/v1/ingestion-jobs", f"/api/v1/ingestion-jobs/{uuid4()}"):
            result = client.get(path)
            assert result.status_code == 503
            assert result.json()["error"]["code"] == "ingestion_not_configured"


def test_openapi_exposes_safe_parameters_and_error_contract():
    schema = create_app(Settings(_env_file=None)).openapi()
    operation = schema["paths"]["/api/v1/ingestion-jobs"]["post"]
    assert {"401", "403", "404", "429", "503"} <= operation["responses"].keys()
    assert {x["name"] for x in operation["parameters"] if x["in"] == "query"} == {
        "knowledge_base_id",
        "max_chars",
        "overlap_chars",
        "include_heading",
        "table_header_rows",
    }


@pytest.mark.parametrize(
    "url",
    [
        "redis://127.0.0.1:16379/0",
        "redis://user:password@redis:6379/0",
        "rediss://user:password@broker.example.test:6380/2",
    ],
)
def test_redis_valid_urls_are_secret_and_allow_docker_hosts(url):
    settings = Settings(_env_file=None, redis_url=url)
    assert settings.redis_url.get_secret_value() == url
    assert url not in repr(settings)
    assert settings.redis_url.get_secret_value() not in str(settings.model_dump())


@pytest.mark.parametrize(
    "url",
    [
        "https://redis:6379",
        "redis://",
        "redis://redis:99999",
        "redis://redis/-1",
        "redis://redis/0?password=must-not-leak",
        "redis://redis/0#must-not-leak",
        " redis://redis/0",
        "redis://red is/0",
        "redis://remote.example.test/0",
        "redis://10.0.0.1/0",
        "redis://user@redis/0",
        "redis://user:@redis/0",
        "redis://user:pass@extra@redis/0",
        "redis://user:bad%xx@redis/0",
    ],
)
def test_redis_invalid_url_errors_do_not_expose_credentials(url):
    with pytest.raises(ValidationError) as caught:
        Settings(_env_file=None, redis_url=url)
    assert url not in str(caught.value)
    assert "must-not-leak" not in str(caught.value)


@pytest.mark.parametrize(
    "options",
    [
        {"ingestion_heartbeat_seconds": 30},
        {"ingestion_lease_seconds": 0},
        {"ingestion_max_pending_jobs": 0},
        {"ingestion_max_pending_per_organization": 0},
        {"ingestion_task_soft_time_limit_seconds": 1800},
        {"ingestion_task_time_limit_seconds": 3600},
        {"ingestion_enabled": True},
    ],
)
def test_ingestion_configuration_rejects_incomplete_or_unsafe_values(options):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **options)


def ingestion_configuration(**overrides):
    values = {
        "ingestion_enabled": True,
        "storage_enabled": True,
        "vector_enabled": True,
        "keyword_enabled": True,
        "database_url": "postgresql+psycopg://test:test@127.0.0.1/test",
        "s3_endpoint_url": "http://127.0.0.1:19000",
        "s3_access_key": "test-access-key",
        "s3_secret_key": "test-secret-key",
        "qdrant_api_key": "test-qdrant-key",
        "opensearch_password": "test-opensearch-password",
        "redis_url": "redis://127.0.0.1:16379/0",
        "model_api_host": "https://dashscope.aliyuncs.com",
        "model_api_key": "test-model-key",
    }
    return Settings(_env_file=None, **(values | overrides))


@pytest.mark.parametrize("dimensions", [64, 128, 256, 512, 768, 1536, 2048])
def test_enabled_ingestion_rejects_dimensions_not_supported_by_approved_worker(dimensions):
    with pytest.raises(ValidationError, match="text-embedding-v4/1024"):
        ingestion_configuration(embedding_dimensions=dimensions)


@pytest.mark.parametrize("dimensions", [64, 128, 256, 512, 768, 1536, 2048])
def test_other_embedding_workflows_keep_their_configurable_dimensions(dimensions):
    settings = ingestion_configuration(ingestion_enabled=False, embedding_dimensions=dimensions)
    assert settings.embedding_dimensions == dimensions


def test_enabled_ingestion_accepts_the_approved_v4_1024_contract():
    settings = ingestion_configuration(embedding_dimensions=1024)
    assert settings.embedding_model == "text-embedding-v4"
    assert settings.embedding_dimensions == 1024


def test_plan_freezes_complete_policy_without_provider_secret():
    settings = Settings(_env_file=None, model_api_host="https://dashscope.aliyuncs.com")
    service = SubmissionService(SimpleNamespace(), SimpleNamespace(), settings)
    plan = service.frozen_plan(ChunkOptions(max_chars=400, overlap_chars=20))
    assert plan["chunk_policy"]["algorithm"] == "structure-v1"
    assert plan["chunk_policy"]["table_header_rows"] == 1
    assert plan["parse_limits"]["max_pages"] == 200
    assert plan["job_budget_cny"] == "5"


def test_broker_unavailable_ready_is_honest_and_submission_still_durable(
    scoped,
    admission,
    monkeypatch,
):
    class Broker:
        checks = 0
        closed = False

        def __init__(self, settings):
            pass

        def check(self):
            self.checks += 1
            raise APIError(503, "ingestion_broker_unavailable", "消息服务暂不可用。")

        def publish(self, *args):
            pytest.fail("HTTP admission must not publish to Redis")

        def close(self):
            self.closed = True

    monkeypatch.setattr("app.ingestion.transport.BrokerPublisher", Broker)
    settings = admission.settings.model_copy(
        update={
            "ingestion_enabled": True,
            "redis_url": SecretStr("redis://redis/0"),
        }
    )
    application = create_app(
        settings,
        document_storage=scoped.service,
        ingestion_service=admission,
        access_provider=lambda request: scoped.editor,
    )
    with TestClient(application) as client:
        broker = application.state.ingestion_broker
        for _ in range(2):
            readiness = client.get("/ready")
            assert readiness.status_code == 503
            assert readiness.json()["ingestion_durable"] == "ok"
            assert readiness.json()["ingestion_broker"] == "unavailable"
        assert broker.checks == 1  # Cached bounded check, rather than a Redis retry per poll.
        accepted = upload(client)
        assert accepted.status_code == 202, accepted.text
        assert accepted.json()["status"] == "queued"
    assert broker.closed is True
    assert admission.database is scoped.service.database
    # The injected document service and its S3 client remain owned by the caller.
    scoped.service.check()


def test_source_failure_when_marking_unknown_also_fails_preserves_safe_job_context(monkeypatch):
    settings = Settings(_env_file=None, model_api_host="https://dashscope.aliyuncs.com")
    service = SubmissionService(SimpleNamespace(), SimpleNamespace(), settings)
    identifier = uuid4()
    monkeypatch.setattr(service, "authorize_write", lambda value: uuid4())
    service.repository = SimpleNamespace(
        admit_upload=lambda **kwargs: SimpleNamespace(
            job=SimpleNamespace(id=identifier), created=True, attempt_no=1
        ),
        load_internal=lambda job_id: (_ for _ in ()).throw(SQLAlchemyError("secret")),
        source_failed=lambda *args, **kwargs: (_ for _ in ()).throw(SQLAlchemyError("secret")),
    )
    raw = RawUpload("a.md", b"a", "text/plain", sha256(b"a").hexdigest())
    with pytest.raises(APIError) as caught:
        service.submit(raw)
    assert caught.value.status_code == 503
    assert caught.value.context == {"job_id": str(identifier)}
