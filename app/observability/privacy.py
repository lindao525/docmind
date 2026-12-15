"""Closed telemetry vocabulary: content and identifiers never become metric labels."""

import hashlib
import hmac
import re
from functools import lru_cache
from uuid import UUID

OPERATIONS = frozenset(
    {
        "http.request",
        "access.authenticate",
        "query.rewrite",
        "retrieval.search",
        "retrieval.dense",
        "retrieval.lexical",
        "retrieval.fuse",
        "rerank.rank",
        "generation.answer",
        "generation.stream",
        "answer_cache.access",
        "model.call",
        "resource.admission",
        "ingestion.execute",
        "ingestion.dispatch",
        "ingestion.maintenance",
        "ledger.snapshot",
        "document.upload",
        "document.parse",
        "document.chunk",
        "embedding.encode",
        "generation.support",
        "generation.prompt",
        "retrieval.rerank",
        "answer.execute",
        "answer.verify",
        "answer.validate",
        "answer.delivery",
        "answer.stream_cleanup",
        "answer_cache.store",
        "answer_cache.wait",
        "resource.lease",
        "ingestion.accept",
        "ingestion.retry",
        "ingestion.stage",
        "maintenance.enqueue",
        "maintenance.execute",
        "telemetry.export",
        "document.ingest",
        "stream.cleanup",
        "stream.delivery",
        "stream.abort",
        "stream.guard",
    }
)
OUTCOMES = frozenset(
    {
        "ok",
        "error",
        "success",
        "succeeded",
        "failed",
        "cancelled",
        "timeout",
        "rejected",
        "degraded",
        "skipped",
        "hit",
        "miss",
        "busy",
        "disabled",
        "uncertain",
        "reserved",
        "admitted",
        "denied",
        "completed",
        "retry",
        "queued",
        "dispatched",
        "empty",
        "unavailable",
        "unknown",
        "invalid",
        "exhausted",
        "stale",
        "deleted",
        "active",
        "final",
        "disconnected",
        "slow_consumer",
        "other",
        "ignored",
        "needs_review",
    }
)
EVENTS = frozenset(
    {
        "runtime_started",
        "runtime_stopped",
        "runtime_notice",
        "runtime_error",
        "operation_completed",
        "operation_failed",
        "http_completed",
        "model_completed",
        "model_fee_settled",
        "cache_access",
        "resource_admission",
        "ingestion_completed",
        "ingestion_dispatched",
        "maintenance_completed",
        "ledger_snapshot",
        "telemetry_dropped",
        "export_failed",
    }
)
STAGES = frozenset(
    {
        "rewrite",
        "retrieval",
        "dense",
        "lexical",
        "fusion",
        "rerank",
        "generation",
        "support",
        "embedding",
        "parse",
        "chunk",
        "upload",
        "dispatch",
        "maintenance",
        "answer",
        "stream",
        "cache",
        "resource",
        "ingestion",
        "tokenize",
        "finalize",
        "source_upload",
        "accepted",
        "parsing",
        "persisting",
        "chunking",
        "vector_indexing",
        "keyword_indexing",
        "complete",
    }
)
ERROR_CATEGORIES = frozenset(
    {
        "none",
        "validation",
        "authentication",
        "authorization",
        "not_found",
        "conflict",
        "rate_limit",
        "capacity",
        "budget",
        "timeout",
        "cancelled",
        "dependency",
        "provider",
        "storage",
        "database",
        "internal",
        "unavailable",
        "unknown",
        "protocol",
        "policy",
    }
)
MODEL_ALIASES = frozenset(
    {
        "text-embedding-v4",
        "qwen-plus-2025-12-01",
        "qwen3-rerank",
        "test",
        "other",
        "embedding",
        "generation",
        "rerank",
    }
)
ROUTES = frozenset(
    {
        "unmatched",
        "other",
        "/",
        "/health",
        "/health/live",
        "/health/ready",
        "/api/health",
        "/metrics",
        "/ops/observability",
        "/observability/health",
        "/documents",
        "/documents/{document_id}",
        "/documents/{document_id}/download",
        "/documents/{document_id}/restore",
        "/ingestion/jobs",
        "/ingestion/jobs/{job_id}",
        "/retrieval/search",
        "/retrieval/answer",
        "/retrieval/answer/stream",
        "/knowledge-bases",
        "/knowledge-bases/{knowledge_base_id}",
        "/retrieval/query-rewrite",
        "/retrieval/rerank",
        "/evaluations/runs",
        "/evaluations/runs/{run_id}",
        "/access/me",
        "/observability/status",
    }
)
ROUTES = ROUTES | frozenset(
    [
        "/api/v1/access/context",
        "/api/v1/answers",
        "/api/v1/answers/stream",
        "/api/v1/document-series",
        "/api/v1/document-series/{series_id}",
        "/api/v1/document-series/{series_id}/audit",
        "/api/v1/document-series/{series_id}/audit/ingestion-jobs",
        "/api/v1/document-series/{series_id}/audit/ingestion-jobs/{job_id}",
        "/api/v1/document-series/{series_id}/audit/ingestion-jobs/{job_id}/attempts",
        "/api/v1/document-series/{series_id}/audit/ingestion-jobs/{job_id}/events",
        "/api/v1/document-series/{series_id}/audit/lifecycle",
        "/api/v1/document-series/{series_id}/lifecycle",
        "/api/v1/document-series/{series_id}/maintenance",
        "/api/v1/document-series/{series_id}/maintenance/{maintenance_id}",
        "/api/v1/document-series/{series_id}/revisions",
        "/api/v1/documents",
        "/api/v1/documents/preview",
        "/api/v1/documents/{document_id}",
        "/api/v1/documents/{document_id}/chunk-sets",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/chunks",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/citations/{chunk_id}",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/keyword-index/reconcile",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/query",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/indexes/{index_id}/reconcile",
        "/api/v1/documents/{document_id}/chunk-sets/{chunk_set_id}/source",
        "/api/v1/documents/{document_id}/content",
        "/api/v1/documents/{document_id}/original",
        "/api/v1/documents/{document_id}/reconcile",
        "/api/v1/documents/{document_id}/version",
        "/api/v1/ingestion-jobs",
        "/api/v1/ingestion-jobs/{job_id}",
        "/api/v1/ingestion-jobs/{job_id}/events",
        "/api/v1/ingestion-jobs/{job_id}/recovery",
        "/api/v1/ingestion-jobs/{job_id}/retry",
        "/api/v1/knowledge-bases",
        "/api/v1/knowledge-bases/{knowledge_base_id}",
        "/api/v1/knowledge-bases/{knowledge_base_id}/members",
        "/api/v1/knowledge-bases/{knowledge_base_id}/members/{principal_id}",
        "/api/v1/observability/status",
        "/api/v1/organizations",
        "/api/v1/retrieval/search",
        "/ready",
    ]
)

ENUM_ATTRIBUTES = {
    "operation": OPERATIONS
    | frozenset({"embedding", "tokenize", "generation", "rerank", "rewrite", "verify", "query"}),
    "stage": STAGES,
    "outcome": OUTCOMES,
    "model_alias": MODEL_ALIASES,
    "cache_state": frozenset(
        {"hit", "miss", "wait", "bypass", "disabled", "stale", "error", "write", "owner", "busy"}
    ),
    "route": ROUTES,
    "error_category": ERROR_CATEGORIES,
    "method": frozenset({"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS", "OTHER"}),
    "status_class": frozenset({"1xx", "2xx", "3xx", "4xx", "5xx", "unknown"}),
    "provider": frozenset({"dashscope-beijing", "test", "other"}),
    "template_version": frozenset(
        {
            "grounded-answer-v2",
            "support-check-v1",
            "query-rewrite-v1",
        }
    ),
    "state": OUTCOMES,
    "fee_state": frozenset({"reserved", "succeeded", "uncertain"}),
    "backend": frozenset({"vector", "keyword", "storage", "redis"}),
    "mode": frozenset({"sync", "stream", "retrieval", "ingestion", "maintenance"}),
    "delivery": frozenset(
        {
            "final",
            "error",
            "disconnected",
            "cancelled",
            "slow_consumer",
            "ok",
            "other",
            "server_handed_off",
            "not_handed_off",
        }
    ),
    "event": frozenset({"accepted", "first_draft", "final", "error"}),
    "role": frozenset({"api", "worker", "dispatcher", "maintenance", "ledger"}),
    "maintenance_kind": frozenset({"cleanup", "check", "repair", "restore"}),
    "resource_kind": frozenset({"request", "model"}),
    "cache_reason": frozenset(
        {
            "exact_match",
            "not_found",
            "explicit_refresh",
            "explicit_bypass",
            "cache_unavailable",
            "not_cacheable",
            "stored",
            "value_too_large",
            "cache_corrupt",
            "cache_fill_busy",
            "cache_lease_lost",
        }
    ),
    "admission_reason": frozenset(
        {
            "allowed",
            "rate_limit",
            "capacity",
            "dependency",
            "cancelled",
            "validation",
            "internal",
        }
    ),
}
METRIC_ATTRIBUTES = frozenset(ENUM_ATTRIBUTES) - {"provider", "template_version"}
UUID_ATTRIBUTES = frozenset({"request_id", "job_id", "model_call_id"})
_TRACEPARENT = re.compile(r"00-([0-9a-f]{32})-([0-9a-f]{16})-(00|01)\Z", re.ASCII)


def validate_traceparent(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    match = _TRACEPARENT.fullmatch(value)
    return value if match and int(match[1], 16) and int(match[2], 16) else None


def safe_attributes(values: dict, *, metric: bool = False) -> dict:
    result = {}
    for key, value in values.items():
        if key in ENUM_ATTRIBUTES and (not metric or key in METRIC_ATTRIBUTES):
            allowed = ENUM_ATTRIBUTES[key]
            if type(value) is str and value in allowed:
                result[key] = value
        elif not metric and key in UUID_ATTRIBUTES and isinstance(value, UUID):
            result[key] = str(value)
        elif not metric and key == "template_code_sha" and type(value) is str:
            # Source digest only; instance/prompt digests are deliberately unsupported.
            version = values.get("template_version")
            if type(version) is str and version in ENUM_ATTRIBUTES["template_version"]:
                try:
                    if value == template_code_sha(version):
                        result[key] = value
                except OSError:
                    pass
        elif not metric and key in {
            "input_tokens",
            "output_tokens",
            "attempt_no",
            "revision_no",
            "lifecycle_generation",
            "count_items",
            "status_code",
            "wait_ms",
            "duration_ms",
            "tokens_input",
            "tokens_output",
        }:
            if type(value) is int and 0 <= value <= 10**12:
                result[key] = value
    return result


@lru_cache(maxsize=3)
def template_code_sha(version: str = "grounded-answer-v2") -> str:
    """Digest exclusively of committed prompt-template source, never user instances."""
    from pathlib import Path

    registered = {
        "grounded-answer-v2": ("generation", "prompt.py"),
        "support-check-v1": ("generation", "support.py"),
        "query-rewrite-v1": ("query_rewrite", "prompt.py"),
    }
    if type(version) is not str or version not in registered:
        raise ValueError("unregistered_telemetry_template")
    source = Path(__file__).resolve().parents[1].joinpath(*registered[version])
    return hashlib.sha256(source.read_bytes()).hexdigest()


def pseudonym(secret: str, domain: str, identifier: UUID) -> str:
    return hmac.new(
        secret.encode(), domain.encode() + b"\x00" + identifier.bytes, hashlib.sha256
    ).hexdigest()


def secret_value(value: object) -> str:
    getter = getattr(value, "get_secret_value", None)
    return getter() if getter else str(value or "")


def safe_error_category(exc: BaseException) -> str:
    """Classify trusted exception types/codes without rendering any exception content."""
    import asyncio
    from concurrent.futures import CancelledError

    from app.resources.models import (
        ResourceCapacityExceeded,
        ResourceCorrupt,
        ResourceError,
        ResourceLeaseLost,
        ResourceRateLimited,
    )

    if isinstance(exc, (asyncio.CancelledError, CancelledError)):
        return "cancelled"
    if isinstance(exc, TimeoutError):
        return "timeout"
    # These application-owned exceptions intentionally declare code/status on
    # their class. Classify by trusted type, without reading arbitrary properties.
    for trusted_type, category in (
        (ResourceRateLimited, "rate_limit"),
        (ResourceCapacityExceeded, "capacity"),
        (ResourceCorrupt, "protocol"),
        (ResourceLeaseLost, "capacity"),
        (ResourceError, "dependency"),
    ):
        if isinstance(exc, trusted_type):
            return category
    # Read the instance dictionary only; never invoke arbitrary .code properties.
    try:
        values = object.__getattribute__(exc, "__dict__")
    except (AttributeError, TypeError):
        values = {}
    code = values.get("code") if type(values) is dict else None
    categories = {
        "stream_cancelled": "cancelled",
        "stream_timeout": "timeout",
        "stream_first_content_timeout": "timeout",
        "stream_slow_consumer": "cancelled",
        "auth_expired": "authentication",
        "resource_lease_lost": "capacity",
        "resource_control_unavailable": "dependency",
        "resource_authority_lost": "authorization",
        "cache_fill_lost": "conflict",
        "cache_lease_lost": "conflict",
        "cache_corrupt": "protocol",
        "cache_fill_busy": "capacity",
        "cache_unavailable": "dependency",
        "invalid_request": "validation",
        "request_too_large": "validation",
        "budget_exceeded": "budget",
        "budget_state": "internal",
        "price_not_configured": "policy",
        "access_context_required": "authentication",
        "access_denied": "authorization",
        "document_deleted": "policy",
        "document_lifecycle_changed": "conflict",
        "generation_timeout": "timeout",
        "embedding_timeout": "timeout",
        "rerank_timeout": "timeout",
        "model_timeout": "timeout",
        "generation_unavailable": "provider",
        "embedding_unavailable": "provider",
        "rerank_unavailable": "provider",
        "model_unavailable": "provider",
        "generation_protocol": "protocol",
        "embedding_protocol": "protocol",
        "rerank_protocol": "protocol",
        "model_protocol": "protocol",
        "resource_rate_limited": "rate_limit",
        "resource_capacity_exceeded": "capacity",
        "rate_limited": "rate_limit",
        "capacity_exceeded": "capacity",
        "rerank_transport": "dependency",
        "rerank_response_invalid": "protocol",
        "rerank_response_size": "protocol",
        "rerank_usage_invalid": "protocol",
        "rerank_usage_overrun": "protocol",
        "provider_rate_limited": "rate_limit",
        "rerank_rate_limited": "rate_limit",
        "provider_authentication": "authentication",
        "rerank_authentication": "authentication",
        "provider_permission": "authorization",
        "rerank_permission": "authorization",
        "rerank_busy": "capacity",
        "resource_queue_full": "capacity",
        "rerank_budget_exceeded": "budget",
    }
    for registered in {
        "provider_transport",
        "generation_transport",
    }:
        categories[registered] = "dependency"
    for registered in {
        "provider_response",
        "provider_response_size",
        "invalid_usage",
        "invalid_vectors",
        "duplicate_key",
        "generation_provider_response",
        "generation_response_size",
        "generation_invalid_output",
        "generation_stream_incomplete",
        "generation_stream_protocol",
        "generation_truncated",
        "generation_usage_overrun",
        "query_rewrite_invalid_output",
        "support_invalid_output",
    }:
        categories[registered] = "protocol"
    for registered in {
        "price_not_configured",
        "profile_changed",
        "generation_model_unapproved",
        "generation_profile_changed",
        "generation_finish_rejected",
        "citation_not_configured",
    }:
        categories[registered] = "policy"
    for registered in {
        "missing_api_key",
        "generation_credentials_missing",
    }:
        categories[registered] = "authentication"
    for registered in {
        "empty_input",
        "input_budget",
        "input_count",
        "input_too_long",
        "invalid_api_host",
        "invalid_batch",
        "invalid_dimensions",
        "invalid_purpose",
        "evidence_bundle_invalid",
        "generation_input_budget",
        "generation_input_too_long",
        "generation_invalid_citation",
        "generation_receipt_invalid",
        "query_rewrite_input_budget",
        "query_rewrite_number_drift",
        "query_rewrite_question_invalid",
    }:
        categories[registered] = "validation"
    if type(code) is str and code in categories:
        return categories[code]
    status = values.get("status_code") if type(values) is dict else None
    if type(status) is int:
        category = {
            400: "validation",
            401: "authentication",
            403: "authorization",
            404: "not_found",
            409: "conflict",
            413: "validation",
            422: "validation",
            429: "rate_limit",
            499: "cancelled",
            503: "dependency",
            504: "timeout",
        }
        if status in category:
            return category[status]
    if isinstance(exc, (ValueError, TypeError)):
        return "validation"
    if isinstance(exc, ConnectionError):
        return "dependency"
    return "unknown"
