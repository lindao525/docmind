"""Explicit non-billable lesson 24 provider and isolated real-store construction.

This is CLI support, independent of pytest. Only the model transport is synthetic.
"""

import json
import math
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx2
import redis
from alembic import command
from alembic.config import Config
from botocore.exceptions import ClientError
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from starlette.requests import Request

from app.access.context import access_scope
from app.access.http import OIDCAccessProvider
from app.access.policy import AccessPolicy
from app.access.tokens import KeycloakTokenVerifier
from app.answer_cache.storage import RedisAnswerStorage
from app.citations.service import CitationService
from app.database import Database
from app.documents.models import RawUpload
from app.documents.parsers import default_parsers
from app.documents.storage import DocumentStorage
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding, make_profile
from app.embeddings.service import EmbeddingService
from app.generation.dashscope import DashScopeGenerator
from app.generation.service import AnswerService
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.submission import SubmissionService
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.main import create_app
from app.object_store import S3ObjectStore
from app.resources.model_gate import close_resource_controller
from app.resources.redis_control import ResourceController
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService

ROOT = Path(__file__).resolve().parents[1]
IDENTITY_TABLES = (
    "organizations",
    "principals",
    "organization_memberships",
    "knowledge_bases",
    "knowledge_base_memberships",
)


@dataclass(frozen=True)
class OwnedResources:
    run_id: str
    schema: str
    bucket: str
    vector_prefix: str
    keyword_prefix: str
    control_namespace: str
    body_namespace: str

    @classmethod
    def fresh(cls):
        return cls.for_id(uuid4().hex[:20])

    @classmethod
    def for_id(cls, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r"[0-9a-f]{20}", identifier):
            raise ValueError("Invalid lab owner ID")
        return cls(
            identifier,
            f"docmind_lab_{identifier}",
            f"docmind-lab-{identifier}",
            f"l24_{identifier}",
            f"docmind_l24_{identifier}",
            f"l24-{identifier}",
            f"l24_{identifier}",
        )

    def guard(self):
        if self != self.for_id(self.run_id):
            raise ValueError("Lab resource ownership mismatch")

    def manifest(self):
        self.guard()
        return {"owner": "docmind-controlled-provider-lab", **asdict(self)}


@dataclass(frozen=True)
class Delays:
    first_seconds: float = 0.08
    increment_seconds: float = 0.04
    verify_seconds: float = 0.04
    embedding_seconds: float = 0.01

    def __post_init__(self):
        if any(
            type(v) not in {float, int} or not math.isfinite(v) or not 0 <= v <= 2
            for v in asdict(self).values()
        ):
            raise ValueError("Synthetic delays must be finite and between zero and two seconds")


def native_envelope(content, finish="stop", outgoing=30):
    return {
        "request_id": "l24-synthetic",
        "usage": {
            "input_tokens": 800,
            "output_tokens": outgoing,
            "total_tokens": 800 + outgoing,
        },
        "output": {
            "choices": [
                {"finish_reason": finish, "message": {"role": "assistant", "content": content}}
            ]
        },
    }


class SyntheticBody(httpx2.SyncByteStream):
    def __init__(self, pieces, delays):
        self.pieces, self.delays = pieces, delays
        self.closed = False

    def __iter__(self):
        for index, piece in enumerate(self.pieces):
            if self.closed:
                return
            time.sleep(self.delays.first_seconds if index == 0 else self.delays.increment_seconds)
            yield piece

    def close(self):
        self.closed = True


class ControlledProvider:
    """Real native JSON/SSE adapters receive deterministic transport responses.

    Counts retain only operation names, never payloads, questions, tokens or text.
    The transport cannot contact a paid service even if the host is misconfigured.
    """

    def __init__(self, delays=Delays()):
        self.delays = delays
        self.lock = threading.Lock()
        self.counts = dict.fromkeys(
            ("embedding_document", "embedding_query", "generate", "verify"), 0
        )

    def snapshot(self):
        with self.lock:
            return dict(self.counts)

    def handler(self, request):
        payload = json.loads(request.content)
        if "texts" in payload.get("input", {}):
            texts = payload["input"]["texts"]
            dimensions = payload["parameters"]["dimension"]
            kind = "embedding_" + payload["parameters"]["text_type"]
            if kind not in {"embedding_document", "embedding_query"}:
                raise ValueError("Unsupported controlled embedding purpose")
            with self.lock:
                self.counts[kind] += 1
            time.sleep(self.delays.embedding_seconds)
            return httpx2.Response(
                200,
                json={
                    "request_id": "l24-synthetic",
                    "usage": {"total_tokens": sum(map(len, texts))},
                    "output": {
                        "embeddings": [
                            {"text_index": i, "embedding": [1.0, 0.0] + [0.0] * (dimensions - 2)}
                            for i in reversed(range(len(texts)))
                        ]
                    },
                },
            )
        messages = payload["input"]["messages"]
        verifying = "核对员" in messages[0]["content"]
        with self.lock:
            self.counts["verify" if verifying else "generate"] += 1
        if verifying:
            time.sleep(self.delays.verify_seconds)
            answer = {
                "evidence_sufficient": True,
                "conflict": False,
                "claims": [{"claim_id": "C1", "supported": True}],
            }
        else:
            evidence = json.loads(messages[1]["content"])["evidence"][0]
            quote, identifier = evidence["text"], evidence["id"]
            answer = {
                "status": "answered",
                "answer": quote + f"[{identifier}]",
                "citations": [identifier],
                "claims": [
                    {
                        "claim_id": "C1",
                        "text": quote,
                        "supports": [{"evidence_id": identifier, "quote": quote}],
                    }
                ],
            }
        raw = json.dumps(answer, ensure_ascii=False)
        if verifying or request.headers.get("x-dashscope-sse") != "enable":
            if not verifying:
                time.sleep(self.delays.first_seconds + 2 * self.delays.increment_seconds)
            return httpx2.Response(200, json=native_envelope(raw))
        pieces = [(raw[:55], None, 10), (raw[55:], None, 20), ("", "stop", 30)]
        frames = [
            (
                "event:result\ndata:"
                + json.dumps(native_envelope(part, finish, usage), ensure_ascii=False)
                + "\n\n"
            ).encode()
            for part, finish, usage in pieces
        ]
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=SyntheticBody(frames, self.delays),
        )

    def embedding(self, budget, settings):
        return DashScopeEmbedding(
            settings.model_api_host,
            settings.model_api_key.get_secret_value(),
            budget,
            settings.embedding_dimensions,
            httpx2.MockTransport(self.handler),
            settings=settings,
        )


class ControlledQueryEmbedder:
    def __init__(self, database, settings, provider):
        self.database, self.settings, self.provider = database, settings, provider
        self.profile = make_profile(settings.model_api_host, settings.embedding_dimensions)

    def embed(self, question, request_id):
        configured = self.settings
        embedding = self.provider.embedding(
            ModelBudget(
                self.database,
                configured.model_monthly_budget_cny,
                configured.model_job_budget_cny,
                request_id,
            ),
            configured,
        )
        try:
            return EmbeddingService(
                embedding, BatchLimits(max_items=10, max_input_tokens=8192)
            ).run([EmbeddingInput("query", question)], "query")
        finally:
            embedding.close()


def isolated_settings(settings, owned):
    owned.guard()
    return settings.model_copy(
        update={
            "s3_bucket": owned.bucket,
            "vector_collection_prefix": owned.vector_prefix,
            "opensearch_index_prefix": owned.keyword_prefix,
            "resource_namespace": owned.control_namespace,
            "answer_cache_namespace": owned.body_namespace,
            "access_mode": "oidc",
            "ingestion_enabled": False,
            "model_api_host": "https://controlled.cn-beijing.maas.aliyuncs.com",
            "model_api_key": SecretStr("explicit-nonbillable-controlled-transport"),
            "stream_draft_enabled": True,
            # Lab diagnostics capture local events; fake usage must not reach shared telemetry.
            "observability_enabled": False,
        }
    )


def preflight(settings):
    required = (
        "storage_enabled",
        "vector_enabled",
        "keyword_enabled",
        "retrieval_enabled",
        "generation_enabled",
        "resource_enabled",
        "answer_cache_enabled",
        "database_url",
        "postgres_admin_password",
        "s3_access_key",
        "s3_secret_key",
        "qdrant_api_key",
        "opensearch_password",
        "control_redis_url",
        "answer_cache_redis_url",
        "resource_key_secret",
        "answer_cache_secret",
        "oidc_issuer",
    )
    missing = [name for name in required if not getattr(settings, name, None)]
    if settings.access_mode != "oidc":
        missing.append("access_mode_oidc")
    if settings.embedding_dimensions != 1024:
        missing.append("embedding_dimensions_1024_pipeline_contract")
    local_hosts = {"127.0.0.1", "::1", "localhost"}
    for field in (
        "s3_endpoint_url",
        "qdrant_url",
        "opensearch_url",
        "control_redis_url",
        "answer_cache_redis_url",
        "oidc_issuer",
    ):
        value = getattr(settings, field, None)
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if value and urlsplit(value).hostname not in local_hosts:
            missing.append(field + "_must_be_loopback")
    if (
        settings.database_url
        and make_url(settings.database_url.get_secret_value()).host not in local_hosts
    ):
        missing.append("database_url_must_be_loopback")
    return {
        "configuration_ready": not missing,
        "missing_fields": missing,
        "network_requests": 0,
        "paid_provider_requests": 0,
        "identity_tables_copied": list(IDENTITY_TABLES),
        "platform_version": "0.23.0",
        "no_resource_changes": True,
    }


class OwnedRedisKeys:
    """Exact key tracking across all CLI controller/storage instances; no SCAN/KEYS."""

    def __init__(self, owned):
        owned.guard()
        self.owned, self.lock = owned, threading.Lock()
        self.keys = {"resource": set(), "fence": set(), "body": set()}

    def record(self, category, key):
        prefixes = {
            "resource": f"dmcontrol:{{{self.owned.control_namespace}}}:",
            "fence": f"dmc:{{{self.owned.control_namespace}}}:",
            "body": f"dmc:{self.owned.body_namespace}:",
        }
        if not isinstance(key, str) or not key.startswith(prefixes[category]):
            raise ValueError("Redis ownership fence failed")
        with self.lock:
            self.keys[category].add(key)

    def snapshot(self, *, body):
        with self.lock:
            return (
                tuple(self.keys["resource"] | (self.keys["fence"] if body else set())),
                tuple(self.keys["body"]) if body else (),
            )

    @contextmanager
    def install(self):
        original_keys = ResourceController._keys
        original_fences = ResourceController._fence_keys
        original_body = RedisAnswerStorage.key
        tracker = self

        def resource_keys(controller, *args, **kwargs):
            keys = original_keys(controller, *args, **kwargs)
            if controller.namespace == tracker.owned.control_namespace:
                for key in keys:
                    tracker.record("resource", key)
            return keys

        def fence_keys(controller, *args, **kwargs):
            keys = original_fences(controller, *args, **kwargs)
            if controller.namespace == tracker.owned.control_namespace:
                for key in keys:
                    tracker.record("fence", key)
            return keys

        def body_key(storage, *args, **kwargs):
            key = original_body(storage, *args, **kwargs)
            if storage.namespace == tracker.owned.body_namespace:
                tracker.record("body", key)
            return key

        # This process serves only the lab; unrelated namespaces remain untouched.
        ResourceController._keys = resource_keys
        ResourceController._fence_keys = fence_keys
        RedisAnswerStorage.key = body_key
        try:
            yield self
        finally:
            ResourceController._keys = original_keys
            ResourceController._fence_keys = original_fences
            RedisAnswerStorage.key = original_body


class WorkerDrain:
    """Observe actual synchronous service exit after ASGI request cancellation."""

    def __init__(self):
        self.condition = threading.Condition()
        self.active = 0

    def count(self):
        with self.condition:
            return self.active

    def wrap(self, function):
        def call(*args, **kwargs):
            with self.condition:
                self.active += 1
            try:
                return function(*args, **kwargs)
            finally:
                with self.condition:
                    self.active -= 1
                    self.condition.notify_all()

        return call

    def wait(self, timeout):
        with self.condition:
            return self.condition.wait_for(lambda: self.active == 0, timeout=timeout)


def clear_owned_redis(settings, owned, *, tracker, body=False):
    """Delete registered exact keys only after all preceding work has stopped."""
    owned.guard()
    if tracker.owned != owned:
        raise ValueError("Redis tracker belongs to another run")
    control_keys, body_keys = tracker.snapshot(body=body)
    for url, keys in (
        (settings.control_redis_url, control_keys),
        (settings.answer_cache_redis_url, body_keys),
    ):
        if not keys:
            continue
        client = redis.Redis.from_url(
            url.get_secret_value(), socket_timeout=3, socket_connect_timeout=3
        )
        try:
            client.delete(*keys)
        finally:
            client.close()


def copy_identity_metadata(connection, schema):
    """Copy only business identity/grants, never documents, ledgers or source text."""
    if not re.fullmatch(r"docmind_lab_[0-9a-f]{20}", schema):
        raise ValueError("Identity copy requires an owned isolated schema")
    for table in IDENTITY_TABLES:
        # Identifiers are a fixed allowlist; schema is fenced by OwnedResources.
        columns = (
            connection.execute(
                text(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema=:schema AND table_name=:table ORDER BY ordinal_position"
                ),
                {"schema": schema, "table": table},
            )
            .scalars()
            .all()
        )
        quoted = ",".join('"' + name + '"' for name in columns)
        # Alembic seeds the local demonstration identities. Replace these within our schema only.
        keys = {
            "organizations": ["id"],
            "principals": ["id"],
            "organization_memberships": ["organization_id", "principal_id"],
            "knowledge_bases": ["id"],
            "knowledge_base_memberships": ["knowledge_base_id", "principal_id"],
        }[table]
        conflict = ",".join('"' + name + '"' for name in keys)
        updates = ",".join(f'"{name}"=EXCLUDED."{name}"' for name in columns if name not in keys)
        connection.execute(
            text(
                f'INSERT INTO "{schema}"."{table}" ({quoted}) '
                f'SELECT {quoted} FROM public."{table}" '
                f"ON CONFLICT ({conflict}) DO UPDATE SET {updates}"
            )
        )


def create_administration_engine(settings):
    """Reconnect stale setup/cleanup connections after an owned network fault.

    Pre-ping protects checkout, not a transaction interrupted midway. The fault
    runner therefore keeps its separate ownership-fenced cleanup recovery path.
    """
    admin_url = make_url(settings.database_url.get_secret_value()).set(
        username="docmind_admin", password=settings.postgres_admin_password.get_secret_value()
    )
    return create_engine(admin_url, pool_pre_ping=True, connect_args={"connect_timeout": 5})


@contextmanager
def real_lab(
    settings,
    owned,
    token,
    organization_id,
    knowledge_base_id,
    provider,
    tracker,
    cleanup_errors=None,
):
    """The resource owner is recorded before entry by the caller. Never touch public writes."""
    owned.guard()
    configured = isolated_settings(settings, owned)
    if not preflight(settings)["configuration_ready"]:
        raise ValueError("Controlled lab prerequisites unavailable")
    administration = create_administration_engine(settings)
    engine = create_engine(
        settings.database_url.get_secret_value(),
        pool_size=5,
        max_overflow=5,
        pool_timeout=5,
        pool_pre_ping=True,
        connect_args={"options": f"-csearch_path={owned.schema}", "connect_timeout": 5},
    )
    database = Database("", engine=engine)
    objects = S3ObjectStore(configured)
    qdrant = QdrantStore(configured.qdrant_url, configured.qdrant_api_key.get_secret_value())
    lexical = OpenSearchStore(configured)
    fingerprint = make_profile(
        configured.model_api_host, configured.embedding_dimensions
    ).fingerprint
    collection = f"{owned.vector_prefix}_{fingerprint}_cosine_v1"
    keyword_name = f"{owned.keyword_prefix}_{SCHEMA_SHA[:20]}"
    schema_created = bucket_created = stores_owned = False
    cleanup_errors = cleanup_errors if cleanup_errors is not None else []
    applications = []
    lifecycle = {"retain": False}
    workers = WorkerDrain()
    verifier = KeycloakTokenVerifier(configured)
    documents = DocumentStorage(database, objects, default_parsers(configured))
    try:
        # Refuse resource-name collisions before creating anything.
        if qdrant._request("GET", f"collections/{collection}", missing=True) is not None:
            raise ValueError("Lab vector name already exists")
        if lexical.request("GET", keyword_name, allow_missing=True) is not None:
            raise ValueError("Lab keyword name already exists")
        try:
            objects.client.head_bucket(Bucket=owned.bucket)
        except ClientError as error:
            if str(error.response["Error"]["Code"]) not in {"404", "NoSuchBucket", "NotFound"}:
                raise
        else:
            raise ValueError("Lab bucket name already exists")
        with administration.begin() as connection:
            connection.execute(text(f'CREATE SCHEMA "{owned.schema}" AUTHORIZATION docmind'))
        schema_created = True
        migration = Config(str(ROOT / "alembic.ini"))
        with engine.begin() as connection:
            migration.attributes["connection"] = connection
            command.upgrade(migration, "head")
            copy_identity_metadata(connection, owned.schema)
        objects.client.create_bucket(Bucket=owned.bucket)
        bucket_created = True
        stores_owned = True
        verifier.check()
        application = SimpleNamespace(state=SimpleNamespace(document_storage=documents))
        request = Request(
            {
                "type": "http",
                "headers": [
                    (b"authorization", ("Bearer " + token).encode()),
                    (b"x-docmind-organization-id", str(organization_id).encode()),
                ],
            }
        )
        context = OIDCAccessProvider(application, configured, verifier)(request)
        from dataclasses import replace

        context = replace(context, knowledge_base_id=UUID(str(knowledge_base_id)))
        vectors = VectorIndexService(database, qdrant, configured)
        keywords = KeywordIndexService(vectors, lexical)
        with access_scope(context), database.sessions() as session:
            AccessPolicy(database).require_organization(session)
            AccessPolicy(database).require_knowledge_base(
                session, context.knowledge_base_id, action="write"
            )
        with access_scope(context):
            content = "虚构企业甲方差旅报销上限为 350 元。".encode()
            raw = RawUpload(
                "controlled-lab.txt", content, "text/plain", sha256(content).hexdigest()
            )
            job = SubmissionService(database, objects, configured).submit(raw)
            pipeline = IngestionPipeline(
                database,
                configured,
                documents=documents,
                vectors=vectors,
                keywords=keywords,
                embedding_factory=lambda budget: provider.embedding(budget, configured),
            )
            published = pipeline.run(job.id)
            if published is None or published.status != "succeeded":
                raise ValueError("Controlled synthetic corpus publication failed")
        yield SimpleNamespace(
            settings=configured,
            owned=owned,
            database=database,
            documents=documents,
            vectors=vectors,
            keywords=keywords,
            provider=provider,
            series_id=job.series_id,
            collection=collection,
            cleanup_errors=cleanup_errors,
            applications=applications,
            key_tracker=tracker,
            lifecycle=lifecycle,
            workers=workers,
        )
    finally:
        if (
            lifecycle["retain"]
            or workers.count()
            or any(
                app.state.answer_stream_manager and app.state.answer_stream_manager.snapshot()
                for app in applications
            )
        ):
            cleanup_errors.append("active_stream_workers_resources_retained")
            raise RuntimeError("Lab cleanup deferred until actual stream workers stop")

        # Cleanup errors are metadata only; remaining exact names remain in owner.json for recovery.
        def clean(label, action):
            try:
                action()
            except Exception:
                cleanup_errors.append(label)

        if schema_created:
            clean("redis", lambda: clear_owned_redis(configured, owned, tracker=tracker, body=True))
        if stores_owned:
            clean(
                "qdrant",
                lambda: qdrant._request("DELETE", f"collections/{collection}", missing=True),
            )
            clean("opensearch", lambda: lexical.request("DELETE", keyword_name, allow_missing=True))
        if bucket_created:

            def clear_bucket():
                for page in objects.client.get_paginator("list_objects_v2").paginate(
                    Bucket=owned.bucket
                ):
                    for item in page.get("Contents", []):
                        objects.client.delete_object(Bucket=owned.bucket, Key=item["Key"])
                objects.client.delete_bucket(Bucket=owned.bucket)

            clean("s3", clear_bucket)
        clean("oidc_client", verifier.close)
        clean("resource_client", lambda: close_resource_controller(configured))
        clean("document_clients", documents.close)
        clean("qdrant_client", qdrant.close)
        clean("opensearch_client", lexical.close)
        if schema_created:

            def clear_schema():
                with administration.begin() as connection:
                    connection.execute(text(f'DROP SCHEMA "{owned.schema}" CASCADE'))

            clean("postgres", clear_schema)
        administration.dispose()


def lab_application(lab, configured):
    retrieval = RetrievalService(
        lab.vectors,
        ControlledQueryEmbedder(lab.database, configured, lab.provider),
        configured,
        keyword_service=lab.keywords,
    )
    generation = DashScopeGenerator(
        lab.database, configured, httpx2.MockTransport(lab.provider.handler)
    )
    answers = AnswerService(
        retrieval, generation, configured, citation_service=CitationService(lab.vectors)
    )
    answers.answer = lab.workers.wrap(answers.answer)
    retrieval.search = lab.workers.wrap(retrieval.search)
    application = create_app(
        configured,
        document_storage=lab.documents,
        vector_storage=lab.vectors,
        keyword_service=lab.keywords,
        retrieval_service=retrieval,
        answer_service=answers,
    )
    lab.applications.append(application)
    return application
