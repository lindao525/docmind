"""Application factory for isolated configuration, routes, and parser registration."""

from contextlib import asynccontextmanager
from time import monotonic
from typing import Literal

from fastapi import FastAPI, Response
from fastapi.openapi.utils import get_openapi
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool

from app.access.http import AccessContextMiddleware, AccessProvider, OIDCAccessProvider
from app.access.router import router as access_router
from app.access.tokens import KeycloakTokenVerifier
from app.citations.router import router as citations_router
from app.citations.service import CitationService
from app.config import Settings
from app.database import Database
from app.deployment.health import ReadinessMonitor, application_probes
from app.deployment.health import router as deployment_router
from app.deployment.schema import check_schema
from app.documents.chunk_router import router as chunk_router
from app.documents.chunk_storage import ChunkStorage
from app.documents.lifecycle import LifecycleService
from app.documents.lifecycle_router import router as lifecycle_router
from app.documents.parsers import ParserRegistry, default_parsers
from app.documents.persistence import router as persistence_router
from app.documents.router import router as documents_router
from app.documents.storage import DocumentStorage
from app.documents.version_router import document_router as document_version_router
from app.documents.version_router import router as version_router
from app.errors import APIError, ErrorResponse, register_error_handlers
from app.generation.dashscope import DashScopeGenerator
from app.generation.router import router as generation_router
from app.generation.service import AnswerService
from app.generation.streaming import AnswerStreamManager
from app.ingestion.router import router as ingestion_router
from app.ingestion.submission import SubmissionService
from app.keywords.opensearch import OpenSearchStore
from app.keywords.router import router as keyword_router
from app.keywords.service import KeywordIndexService
from app.middleware import RequestBodyLimitMiddleware
from app.object_store import ObjectStoreError, S3ObjectStore
from app.observability.core import close_runtime, retain_runtime
from app.observability.middleware import ObservabilityMiddleware
from app.query_rewrite import DashScopeQueryRewriter
from app.reranking.dashscope import DashScopeReranker
from app.resources.model_gate import close_resource_controller, retain_resource_controller
from app.resources.models import ResourceError
from app.retrieval.embedding import DashScopeQueryEmbedder
from app.retrieval.router import router as retrieval_router
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.router import router as vectors_router
from app.vectors.service import VectorIndexService


class HealthResponse(BaseModel):
    """The response contract exposed to API callers."""

    status: Literal["ok"] = "ok"
    service: str = "docmind"


async def health() -> HealthResponse:
    """Report that the HTTP process is alive; no external dependencies are checked."""
    return HealthResponse()


class DocMindAPI(FastAPI):
    """Observe the complete framework response, including its outer 500 handler."""

    def build_middleware_stack(self):
        return ObservabilityMiddleware(super().build_middleware_stack(), application=self)


def create_app(
    settings: Settings | None = None,
    parsers: ParserRegistry | None = None,
    document_storage: DocumentStorage | None = None,
    vector_storage: VectorIndexService | None = None,
    retrieval_service: RetrievalService | None = None,
    answer_service: AnswerService | None = None,
    keyword_service: KeywordIndexService | None = None,
    access_provider: AccessProvider | None = None,
    ingestion_service: SubmissionService | None = None,
) -> FastAPI:
    configuration = settings if settings is not None else Settings()
    registry = parsers if parsers is not None else default_parsers(configuration)

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        owned = document_storage is None and configuration.storage_enabled
        service = document_storage
        if owned:
            service = DocumentStorage(
                Database(configuration.database_url.get_secret_value()),
                S3ObjectStore(configuration),
                registry,
            )
        application.state.document_storage = service
        application.state.lifecycle_service = (
            LifecycleService(service.database) if service else None
        )
        application.state.chunk_storage = (
            ChunkStorage(service.database, configuration) if service is not None else None
        )
        vectors = vector_storage
        owns_vectors = vectors is None and service is not None and configuration.vector_enabled
        if owns_vectors:
            vectors = VectorIndexService(
                service.database,
                QdrantStore(
                    configuration.qdrant_url, configuration.qdrant_api_key.get_secret_value()
                ),
                configuration,
            )
        application.state.vector_storage = vectors
        keywords = keyword_service
        owns_keywords = keywords is None and vectors is not None and configuration.keyword_enabled
        retrieval = retrieval_service
        ingestion = ingestion_service
        broker = None
        verifier = None
        answers = None
        application.state.observability = retain_runtime(configuration, service_name="docmind-api")
        try:
            if configuration.resource_enabled:
                application.state.resource_controller = retain_resource_controller(configuration)
            if owns_keywords:
                keywords = KeywordIndexService(vectors, OpenSearchStore(configuration))
            application.state.keyword_service = keywords
            if service is not None:
                await run_in_threadpool(check_schema, service.database, configuration)
                await run_in_threadpool(service.check)
            if vectors is not None:
                await run_in_threadpool(vectors.check)
            if keywords is not None:
                await run_in_threadpool(keywords.check)
            if ingestion is None and configuration.ingestion_enabled and service is not None:
                ingestion = SubmissionService(service.database, service.objects, configuration)
            application.state.ingestion_service = ingestion
            if ingestion is not None:
                await run_in_threadpool(ingestion.check)
            if configuration.ingestion_enabled:
                from app.ingestion.transport import BrokerPublisher

                broker = BrokerPublisher(configuration)
                application.state.ingestion_broker = broker
                application.state.ingestion_broker_health = None
            if configuration.access_mode == "oidc" and access_provider is None:
                verifier = KeycloakTokenVerifier(configuration)
                application.state.oidc_verifier = verifier
                # A failed initial trust-key load stops startup instead of enabling local access.
                await run_in_threadpool(verifier.check)
                application.state.access_provider = OIDCAccessProvider(
                    application, configuration, verifier
                )
            if retrieval is None and vectors is not None and configuration.retrieval_enabled:
                retrieval = RetrievalService(
                    vectors,
                    DashScopeQueryEmbedder(vectors.database, configuration),
                    configuration,
                    keyword_service=keywords,
                    reranker=DashScopeReranker(vectors.database, configuration)
                    if configuration.rerank_enabled
                    else None,
                    query_rewriter=DashScopeQueryRewriter(vectors.database, configuration)
                    if configuration.query_rewrite_enabled
                    else None,
                )
            application.state.retrieval_service = retrieval
            answers = answer_service
            if answers is None and retrieval is not None and configuration.generation_enabled:
                answers = AnswerService(
                    retrieval,
                    DashScopeGenerator(service.database, configuration),
                    configuration,
                    citation_service=CitationService(vectors),
                )
            application.state.answer_service = answers
            application.state.answer_cache = getattr(answers, "answer_cache", None)
            application.state.answer_stream_manager = AnswerStreamManager(configuration)
            application.state.readiness_monitor = ReadinessMonitor(
                lambda: application_probes(application)
            )
            yield
        finally:
            monitor = application.state.readiness_monitor
            if monitor is not None:
                await monitor.close()
            application.state.readiness_monitor = None
            stream_manager = application.state.answer_stream_manager
            streams_drained = True
            if stream_manager is not None:
                streams_drained = await stream_manager.shutdown()
            application.state.access_provider = access_provider
            application.state.oidc_verifier = None
            if verifier is not None:
                await run_in_threadpool(verifier.close)
            if broker is not None:
                await run_in_threadpool(broker.close)
            application.state.ingestion_broker = None
            if streams_drained and owns_keywords and keywords is not None:
                keywords.close()
            if streams_drained and owns_vectors:
                vectors.close()
            if streams_drained and application.state.answer_cache is not None:
                await run_in_threadpool(application.state.answer_cache.close)
            if streams_drained and configuration.resource_enabled:
                await run_in_threadpool(close_resource_controller, configuration)
            if streams_drained and owned and service is not None:
                await run_in_threadpool(service.close)
            if streams_drained:
                await run_in_threadpool(close_runtime, configuration, service_name="docmind-api")
            if not streams_drained:

                def close_retained_resources():
                    if owns_keywords and keywords is not None:
                        keywords.close()
                    if owns_vectors:
                        vectors.close()
                    if application.state.answer_cache is not None:
                        application.state.answer_cache.close()
                    if configuration.resource_enabled:
                        close_resource_controller(configuration)
                    if owned and service is not None:
                        service.close()
                    # Keep observation alive for real workers, aborts and reapers.
                    close_runtime(configuration, service_name="docmind-api")

                stream_manager.close_when_idle(close_retained_resources)

    application = DocMindAPI(
        title="DocMind API",
        description="企业知识库与 RAG 问答平台，逐步实现中。",
        version="0.23.0",
        lifespan=lifespan,
        swagger_ui_parameters={"persistAuthorization": False},
        swagger_ui_init_oauth={
            "clientId": configuration.oidc_client_id,
            "appName": "DocMind",
            "usePkceWithAuthorizationCodeGrant": True,
            "scopes": "openid profile",
        }
        if configuration.access_mode == "oidc"
        else None,
    )
    application.state.settings = configuration
    application.state.parsers = registry
    application.state.document_storage = None
    application.state.lifecycle_service = None
    application.state.chunk_storage = None
    application.state.vector_storage = None
    application.state.retrieval_service = None
    application.state.answer_service = None
    application.state.answer_stream_manager = None
    application.state.resource_controller = None
    application.state.observability = None
    application.state.answer_cache = None
    application.state.keyword_service = None
    application.state.access_provider = access_provider
    application.state.oidc_verifier = None
    application.state.ingestion_service = None
    application.state.ingestion_broker = None
    application.state.ingestion_broker_health = None
    application.state.readiness_monitor = None
    register_error_handlers(application)
    application.add_middleware(
        RequestBodyLimitMiddleware,
        max_request_bytes=application.state.settings.max_request_bytes,
    )
    application.add_middleware(
        AccessContextMiddleware,
        application=application,
        settings=configuration,
        provider=access_provider,
    )
    application.add_api_route("/health", health, response_model=HealthResponse, tags=["health"])
    application.add_api_route(
        "/health/live", health, response_model=HealthResponse, tags=["health"]
    )
    application.include_router(deployment_router)
    application.include_router(documents_router)
    application.include_router(persistence_router)
    application.include_router(chunk_router)
    application.include_router(vectors_router)
    application.include_router(retrieval_router)
    application.include_router(generation_router)
    application.include_router(citations_router)
    application.include_router(keyword_router)
    application.include_router(access_router)
    application.include_router(ingestion_router)
    application.include_router(version_router)
    application.include_router(document_version_router)
    application.include_router(lifecycle_router)

    @application.get("/ready", responses={503: {"model": ErrorResponse}}, tags=["health"])
    def ready(response: Response) -> dict[str, str]:
        service = application.state.document_storage
        if service is None:
            raise APIError(503, "storage_not_configured", "持久化服务尚未配置。")
        try:
            service.check()
            if application.state.vector_storage is not None:
                application.state.vector_storage.check()
            if application.state.keyword_service is not None:
                application.state.keyword_service.check()
            if application.state.oidc_verifier is not None:
                application.state.oidc_verifier.check()
            if application.state.ingestion_service is not None:
                application.state.ingestion_service.check()
            if application.state.resource_controller is not None:
                application.state.resource_controller.check()
        except ResourceError as exc:
            raise APIError(503, exc.code, exc.message) from exc
        except (SQLAlchemyError, ObjectStoreError) as exc:
            raise APIError(503, "storage_unavailable", "数据库或对象存储尚未就绪。") from exc
        result = {"status": "ready", "database": "ok", "object_store": "ok"}
        observation = application.state.observability
        if observation is not None:
            observation_health = observation.health()
            if observation_health["enabled"]:
                # Collector degradation never changes business readiness to 503.
                result["observability"] = observation_health["state"]
        if application.state.vector_storage is not None:
            result["vector_store"] = "ok"
        if application.state.retrieval_service is not None:
            result["retrieval"] = "configured"
        if application.state.answer_service is not None:
            result["generation"] = "configured"
        if application.state.resource_controller is not None:
            result["resource_control"] = "ok"
        if application.state.answer_cache is not None:
            try:
                application.state.answer_cache.storage.check()
                result["answer_cache"] = "ok"
            except Exception:
                # The evictable cache may degrade; paid computation stays controlled.
                result["answer_cache"] = "degraded"
        if application.state.keyword_service is not None:
            result["keyword_store"] = "ok"
        if application.state.oidc_verifier is not None:
            result["identity_provider"] = "ok"
        if application.state.ingestion_service is not None:
            result["ingestion_durable"] = "ok"
            broker = application.state.ingestion_broker
            if broker is None:
                result["ingestion_broker"] = "not_configured"
            else:
                cached = application.state.ingestion_broker_health
                if cached is None or monotonic() - cached[0] >= 10:
                    try:
                        broker.check()
                        healthy = True
                    except APIError:
                        healthy = False
                    cached = (monotonic(), healthy)
                    application.state.ingestion_broker_health = cached
                result["ingestion_broker"] = "ok" if cached[1] else "unavailable"
                if not cached[1]:
                    response.status_code = 503
                    result["status"] = "not_ready"
        if (
            application.state.retrieval_service is not None
            and getattr(application.state.retrieval_service, "reranker", None) is not None
        ):
            result["rerank"] = "configured"
        if (
            application.state.retrieval_service is not None
            and getattr(application.state.retrieval_service, "query_rewriter", None) is not None
        ):
            result["query_rewrite"] = "configured"
        return result

    if configuration.access_mode == "oidc":

        def oidc_openapi():
            if application.openapi_schema is None:
                schema = get_openapi(
                    title=application.title,
                    version=application.version,
                    description=application.description,
                    routes=application.routes,
                )
                schema.setdefault("components", {}).setdefault("securitySchemes", {})[
                    "DocMindOIDC"
                ] = {
                    "type": "oauth2",
                    "flows": {
                        "authorizationCode": {
                            "authorizationUrl": configuration.oidc_issuer
                            + "/protocol/openid-connect/auth",
                            "tokenUrl": configuration.oidc_issuer
                            + "/protocol/openid-connect/token",
                            "scopes": {"openid": "验证登录身份", "profile": "用户基本信息"},
                        }
                    },
                }
                for path, methods in schema["paths"].items():
                    for method, operation in methods.items():
                        if method not in {
                            "get",
                            "post",
                            "put",
                            "patch",
                            "delete",
                            "head",
                            "options",
                        }:
                            continue
                        if path.startswith("/api/") and not (
                            path == "/api/v1/documents/preview" and method == "post"
                        ):
                            operation["security"] = [{"DocMindOIDC": ["openid"]}]
                            responses = operation.setdefault("responses", {})
                            responses.setdefault("401", {"description": "缺少有效访问令牌"})
                            responses.setdefault("403", {"description": "当前身份没有所需权限"})
                application.openapi_schema = schema
            return application.openapi_schema

        application.openapi = oidc_openapi

    return application


app = create_app()
