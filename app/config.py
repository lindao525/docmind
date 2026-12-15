"""Application settings; upload limits are runtime policy, not format restrictions."""

import re
from decimal import Decimal
from typing import Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DOCMIND_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
        hide_input_in_errors=True,
    )

    max_upload_bytes: int = Field(default=2 * 1024 * 1024, gt=0)
    multipart_overhead_bytes: int = Field(default=64 * 1024, gt=0)
    preview_chars: int = Field(default=500, gt=0)
    parse_timeout_seconds: int = Field(default=20, gt=0)
    parse_max_parallel: int = Field(default=2, gt=0)
    parse_max_pages: int = Field(default=200, gt=0)
    parse_max_sections: int = Field(default=5000, gt=0)
    parse_max_chars: int = Field(default=1_000_000, gt=0)
    parse_max_expanded_bytes: int = Field(default=32 * 1024 * 1024, gt=0)
    parse_max_pdf_stream_bytes: int = Field(default=2 * 1024 * 1024, gt=0)
    parse_max_zip_members: int = Field(default=2000, gt=0)
    chunk_max_chars: int = Field(default=800, ge=32, le=20000)
    chunk_overlap_chars: int = Field(default=100, ge=0)
    chunk_include_heading: bool = True
    chunk_table_header_rows: int = Field(default=1, ge=0, le=20)
    chunk_max_chunks: int = Field(default=5000, gt=0)
    chunk_max_output_chars: int = Field(default=5_000_000, gt=0)
    chunk_max_citations: int = Field(default=100_000, gt=0)
    storage_enabled: bool = False
    # The local actor is only for trusted loopback development; OIDC uses verified iss/sub.
    access_mode: Literal["closed", "local", "oidc"] = "closed"
    local_actor_id: UUID = UUID("00000000-0000-4000-8000-000000000003")
    local_organization_id: UUID = UUID("00000000-0000-4000-8000-000000000001")
    local_knowledge_base_id: UUID = UUID("00000000-0000-4000-8000-000000000002")
    oidc_issuer: str = ""
    # Optional trusted transport endpoint; token iss remains the public issuer.
    oidc_jwks_url: str = Field(default="", max_length=2048)
    oidc_audience: str = Field(
        default="docmind-api", min_length=1, max_length=512, pattern=r"^\S+$"
    )
    oidc_client_id: str = Field(
        default="docmind-browser", min_length=1, max_length=200, pattern=r"^\S+$"
    )
    oidc_jwks_cache_seconds: int = Field(default=300, ge=1, le=3600)
    oidc_jwks_min_refresh_seconds: int = Field(default=5, ge=1, le=300)
    oidc_timeout_seconds: float = Field(default=5, gt=0, le=30)
    oidc_leeway_seconds: int = Field(default=10, ge=0, le=60)
    oidc_max_token_bytes: int = Field(default=16384, ge=1024, le=65536)
    oidc_allow_loopback_http: bool = False
    database_url: SecretStr | None = None
    postgres_admin_password: SecretStr | None = None
    s3_endpoint_url: str | None = None
    s3_access_key: SecretStr | None = None
    s3_secret_key: SecretStr | None = None
    s3_bucket: str = "docmind-originals"
    s3_region: str = "us-east-1"
    model_api_host: str = ""
    model_api_key: SecretStr | None = None
    embedding_model: str = "text-embedding-v4"
    embedding_dimensions: int = Field(default=1024, gt=0, le=2048)
    generation_model: str = "qwen-plus-2025-12-01"
    rerank_model: str = "qwen3-rerank"
    rerank_enabled: bool = False
    rerank_max_input_bytes: int = Field(default=512000, ge=4096, le=2_000_000)
    rerank_timeout_seconds: int = Field(default=30, ge=5, le=180)
    rerank_max_parallel: int = Field(default=2, ge=1, le=20)
    query_rewrite_enabled: bool = False
    model_monthly_budget_cny: Decimal = Field(default=Decimal("50"), gt=0)
    model_verification_budget_cny: Decimal = Field(default=Decimal("1"), gt=0)
    model_job_budget_cny: Decimal = Field(default=Decimal("5"), gt=0)
    vector_enabled: bool = False
    qdrant_url: str = "http://127.0.0.1:16333"
    qdrant_api_key: SecretStr | None = None
    vector_collection_prefix: str = Field(default="docmind", pattern=r"^[a-z][a-z0-9_]{0,23}$")
    vector_batch_size: int = Field(default=64, ge=1, le=100)
    retrieval_enabled: bool = False
    retrieval_max_candidates: int = Field(default=200, ge=1, le=200)
    retrieval_max_index_points: int = Field(default=5000, gt=0)
    retrieval_max_parallel: int = Field(default=2, ge=1, le=20)
    retrieval_overlap_ratio: float = Field(default=1.0, gt=0, le=1)
    generation_enabled: bool = False
    generation_max_input_bytes: int = Field(default=48000, ge=4096, le=96000)
    generation_max_output_tokens: int = Field(default=2048, ge=128, le=8192)
    generation_max_parallel: int = Field(default=2, ge=1, le=20)
    generation_timeout_seconds: int = Field(default=60, ge=10, le=180)
    # Distributed safety state and evictable answer payloads use separate Redis instances.
    resource_enabled: bool = False
    resource_namespace: str = Field(default="docmind-r22", pattern=r"^[a-z][a-z0-9-]{0,47}$")
    resource_key_secret: SecretStr | None = None
    control_redis_url: SecretStr | None = None
    resource_redis_connect_timeout_seconds: float = Field(
        default=2, gt=0, le=30, allow_inf_nan=False
    )
    resource_redis_socket_timeout_seconds: float = Field(
        default=2, gt=0, le=30, allow_inf_nan=False
    )
    resource_local_max_requests: int = Field(default=8, ge=1, le=10000)
    resource_request_rate_period_seconds: int = Field(default=60, ge=1, le=86400)
    resource_request_global_burst: int = Field(default=120, ge=1, le=1000000)
    resource_request_organization_burst: int = Field(default=60, ge=1, le=1000000)
    resource_request_principal_burst: int = Field(default=30, ge=1, le=1000000)
    resource_request_global_capacity: int = Field(default=16, ge=1, le=10000)
    resource_request_organization_capacity: int = Field(default=8, ge=1, le=10000)
    resource_request_principal_capacity: int = Field(default=4, ge=1, le=10000)
    resource_model_rate_period_seconds: int = Field(default=60, ge=1, le=86400)
    resource_model_global_burst: int = Field(default=120, ge=1, le=1000000)
    resource_model_organization_burst: int = Field(default=60, ge=1, le=1000000)
    resource_model_principal_burst: int = Field(default=30, ge=1, le=1000000)
    resource_model_global_capacity: int = Field(default=2, ge=1, le=10000)
    resource_model_organization_capacity: int = Field(default=2, ge=1, le=10000)
    resource_model_principal_capacity: int = Field(default=1, ge=1, le=10000)
    resource_lease_seconds: int = Field(default=30, ge=1, le=3600)
    resource_heartbeat_seconds: float = Field(default=5, gt=0, le=300, allow_inf_nan=False)
    resource_model_wait_seconds: float = Field(default=1, ge=0, le=300, allow_inf_nan=False)
    resource_ingestion_model_wait_seconds: float = Field(
        default=120, ge=0, le=600, allow_inf_nan=False
    )
    resource_model_timeout_seconds: float = Field(default=180, gt=0, le=600, allow_inf_nan=False)
    answer_cache_enabled: bool = False
    answer_cache_namespace: str = Field(
        default="docmind_answer_v1", pattern=r"^[a-z][a-z0-9_]{0,47}$"
    )
    answer_cache_redis_url: SecretStr | None = None
    answer_cache_secret: SecretStr | None = None
    answer_cache_ttl_seconds: int = Field(default=300, ge=1, le=86400)
    answer_cache_max_value_bytes: int = Field(default=1048576, ge=1024, le=16 * 1024 * 1024)
    answer_cache_lease_seconds: int = Field(default=30, ge=1, le=3600)
    answer_cache_wait_seconds: float = Field(default=30, ge=0, le=600, allow_inf_nan=False)
    answer_cache_poll_seconds: float = Field(default=0.1, ge=0.01, le=10, allow_inf_nan=False)
    answer_cache_heartbeat_seconds: float = Field(default=5, gt=0, le=300, allow_inf_nan=False)
    # Streaming shares generation_max_parallel with synchronous answers. Drafts
    # are opt-in because their text has not passed the final support checks.
    stream_draft_enabled: bool = False
    stream_total_timeout_seconds: float = Field(default=180, ge=1, le=600, allow_inf_nan=False)
    stream_first_content_timeout_seconds: float = Field(
        default=20, ge=0.1, le=120, allow_inf_nan=False
    )
    stream_heartbeat_seconds: float = Field(default=5, ge=0.1, le=30, allow_inf_nan=False)
    stream_send_timeout_seconds: float = Field(default=10, ge=0.1, le=60, allow_inf_nan=False)
    stream_slow_consumer_seconds: float = Field(default=10, ge=0.1, le=60, allow_inf_nan=False)
    stream_queue_events: int = Field(default=32, ge=1, le=256)
    stream_queue_bytes: int = Field(default=2 * 1024 * 1024, ge=1024, le=32 * 1024 * 1024)
    stream_max_event_bytes: int = Field(default=1024 * 1024, ge=1024, le=8 * 1024 * 1024)
    stream_shutdown_timeout_seconds: float = Field(default=45, ge=1, le=180, allow_inf_nan=False)
    # Even the smallest stream needs accepted, one final/error, and done.
    stream_max_events: int = Field(default=10000, ge=3, le=100000)
    stream_max_total_bytes: int = Field(default=16 * 1024 * 1024, ge=4096, le=64 * 1024 * 1024)
    stream_provider_max_bytes: int = Field(default=4 * 1024 * 1024, ge=4096, le=64 * 1024 * 1024)
    stream_provider_max_events: int = Field(default=8192, ge=1, le=100000)
    stream_provider_max_line_bytes: int = Field(default=256 * 1024, ge=1024, le=8 * 1024 * 1024)
    keyword_enabled: bool = False
    opensearch_url: str = "https://127.0.0.1:19200"
    opensearch_username: str = "docmind_service"
    opensearch_password: SecretStr | None = None
    opensearch_ca_file: str = "data/opensearch/certs/ca.pem"
    opensearch_index_prefix: str = Field(
        default="docmind_lexical", pattern=r"^docmind_[a-z0-9_]{1,40}$"
    )
    hybrid_rrf_constant: int = Field(default=60, ge=1, le=10000)
    ingestion_enabled: bool = False
    redis_url: SecretStr | None = None
    ingestion_redis_connect_timeout_seconds: float = Field(default=3, gt=0, le=30)
    ingestion_redis_socket_timeout_seconds: float = Field(default=5, gt=0, le=30)
    ingestion_max_pending_jobs: int = Field(default=100, gt=0)
    ingestion_max_pending_per_organization: int = Field(default=20, gt=0)
    ingestion_max_attempts: int = Field(default=3, ge=1, le=10)
    ingestion_retry_base_seconds: float = Field(default=2, gt=0, le=300, allow_inf_nan=False)
    ingestion_retry_max_seconds: float = Field(default=30, gt=0, le=3600, allow_inf_nan=False)
    ingestion_source_upload_timeout_seconds: int = Field(default=60, ge=20)
    ingestion_lease_seconds: int = Field(default=90, gt=0)
    ingestion_heartbeat_seconds: int = Field(default=10, gt=0)
    ingestion_dispatch_interval_seconds: int = Field(default=30, gt=0)
    ingestion_task_soft_time_limit_seconds: int = Field(default=1740, gt=0)
    ingestion_task_time_limit_seconds: int = Field(default=1800, gt=0)
    ingestion_visibility_timeout_seconds: int = Field(default=3600, gt=0)
    maintenance_enabled: bool = False
    maintenance_poll_seconds: float = Field(default=2, gt=0, le=60, allow_inf_nan=False)
    maintenance_lease_seconds: int = Field(default=120, ge=30, le=3600)
    maintenance_max_attempts: int = Field(default=3, ge=1, le=10)
    maintenance_retry_base_seconds: float = Field(default=2, gt=0, le=300, allow_inf_nan=False)
    maintenance_retry_max_seconds: float = Field(default=60, gt=0, le=3600, allow_inf_nan=False)
    maintenance_scan_max_points: int = Field(default=10000, ge=1, le=100000)

    # Lesson 23: a single local OTLP pipeline; credentials never enter telemetry.
    observability_enabled: bool = False
    observability_otlp_endpoint: str = "http://127.0.0.1:14318"
    observability_ingest_token: SecretStr | None = None
    observability_collector_token: SecretStr | None = None
    observability_gateway_upstream: str = "http://otel-collector:4318"
    observability_pseudonym_key: SecretStr | None = None
    observability_scrape_token: SecretStr | None = None
    observability_ledger_database_url: SecretStr | None = None
    observability_ledger_password: SecretStr | None = None
    observability_ledger_snapshot_interval_seconds: int = Field(default=15, ge=1, le=300)
    observability_log_dir: str = "data/observability/logs"
    observability_log_max_bytes: int = Field(default=5242880, ge=65536, le=104857600)
    observability_log_backups: int = Field(default=2, ge=1, le=10)
    observability_trace_sample_ratio: float = Field(default=1.0, ge=0, le=1, allow_inf_nan=False)
    observability_batch_queue_size: int = Field(default=512, ge=1, le=8192)
    observability_batch_size: int = Field(default=64, ge=1, le=1024)
    observability_batch_delay_ms: int = Field(default=500, ge=100, le=10000)
    observability_export_timeout_seconds: float = Field(default=2, gt=0, le=30, allow_inf_nan=False)
    observability_metric_interval_seconds: float = Field(
        default=5, ge=1, le=300, allow_inf_nan=False
    )
    observability_shutdown_timeout_seconds: float = Field(
        default=10, ge=1, le=60, allow_inf_nan=False
    )

    @field_validator("observability_collector_token", mode="before")
    @classmethod
    def collector_credential_requires_file_injection(cls, value):
        if value is not None and not isinstance(value, SecretStr):
            raise ValueError("Collector credential must be injected from its private secret file")
        return value

    @field_validator(
        *(
            "observability_log_max_bytes observability_log_backups "
            "observability_trace_sample_ratio observability_batch_queue_size "
            "observability_batch_size observability_batch_delay_ms "
            "observability_export_timeout_seconds observability_metric_interval_seconds "
            "observability_shutdown_timeout_seconds"
            " observability_ledger_snapshot_interval_seconds"
        ).split(),
        mode="before",
    )
    @classmethod
    def reject_boolean_observability_limits(cls, value):
        if isinstance(value, bool):
            raise ValueError("Observability limits must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def validate_observability(self) -> "Settings":
        if self.observability_otlp_endpoint not in {
            "http://127.0.0.1:14318",
            "http://otel-privacy-gateway:4318",
        }:
            raise ValueError("Observability endpoint must be the approved local collector")
        if self.observability_gateway_upstream != "http://otel-collector:4318":
            raise ValueError("The telemetry gateway must forward only to the internal collector")
        if self.observability_batch_size > self.observability_batch_queue_size:
            raise ValueError("Observability batch size cannot exceed its queue capacity")
        if self.observability_export_timeout_seconds >= self.observability_shutdown_timeout_seconds:
            raise ValueError("Observability export timeout must be smaller than shutdown timeout")
        if self.observability_export_timeout_seconds >= self.observability_metric_interval_seconds:
            raise ValueError("Observability export timeout must be smaller than metric interval")
        if self.observability_log_dir not in {
            "data/observability/logs",
            "/opt/docmind/data/observability/logs",
        }:
            raise ValueError("Observability logs must use the project data directory")
        for name in (
            "observability_ingest_token",
            "observability_collector_token",
            "observability_pseudonym_key",
            "observability_scrape_token",
            "observability_ledger_password",
        ):
            value = getattr(self, name)
            if value is not None and (
                len(value.get_secret_value().encode("utf-8")) < 32
                or any(c.isspace() or ord(c) < 32 for c in value.get_secret_value())
            ):
                raise ValueError("Observability secrets must contain at least 32 non-space bytes")
        if self.observability_enabled and (
            not self.observability_ingest_token or not self.observability_pseudonym_key
        ):
            raise ValueError("Observability requires independent ingest and pseudonym secrets")
        secrets = [
            value.get_secret_value()
            for value in (
                self.observability_ingest_token,
                self.observability_collector_token,
                self.observability_pseudonym_key,
                self.observability_scrape_token,
            )
            if value is not None
        ]
        if len(secrets) != len(set(secrets)):
            raise ValueError("Observability credentials must be independent")
        if self.observability_ledger_password is not None and (
            self.observability_ledger_password.get_secret_value() in secrets
        ):
            raise ValueError("The ledger observer requires an independent database credential")
        if self.observability_ledger_database_url is not None:
            raw = self.observability_ledger_database_url.get_secret_value()
            try:
                parts = urlsplit(raw)
                valid = (
                    parts.scheme == "postgresql+psycopg"
                    and parts.username == "docmind_observer"
                    and bool(parts.password)
                    and len(unquote(parts.password).encode("utf-8")) >= 32
                    and unquote(parts.password) not in secrets
                    and (parts.hostname, parts.port) in {("127.0.0.1", 15432), ("postgres", 5432)}
                    and parts.path == "/docmind"
                    and parts.netloc.count("@") == 1
                    and not parts.query
                    and not parts.fragment
                    and "?" not in raw
                    and "#" not in raw
                    and not any(c.isspace() or ord(c) < 32 for c in raw)
                    and not re.search(r"%(?![0-9A-Fa-f]{2})", raw)
                )
                if self.observability_ledger_password is not None:
                    valid = valid and unquote(parts.password or "") == (
                        self.observability_ledger_password.get_secret_value()
                    )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(
                    "Ledger telemetry requires the local read-only observer database URL"
                )
        return self

    @field_validator(
        *(
            "resource_redis_connect_timeout_seconds resource_redis_socket_timeout_seconds "
            "resource_local_max_requests resource_request_rate_period_seconds "
            "resource_request_global_burst resource_request_organization_burst "
            "resource_request_principal_burst resource_request_global_capacity "
            "resource_request_organization_capacity resource_request_principal_capacity "
            "resource_model_rate_period_seconds resource_model_global_burst "
            "resource_model_organization_burst resource_model_principal_burst "
            "resource_model_global_capacity resource_model_organization_capacity "
            "resource_model_principal_capacity resource_lease_seconds resource_heartbeat_seconds "
            "resource_model_wait_seconds resource_ingestion_model_wait_seconds "
            "resource_model_timeout_seconds answer_cache_ttl_seconds answer_cache_max_value_bytes "
            "answer_cache_lease_seconds answer_cache_wait_seconds answer_cache_poll_seconds "
            "answer_cache_heartbeat_seconds"
        ).split(),
        mode="before",
    )
    @classmethod
    def reject_boolean_resource_limits(cls, value):
        if isinstance(value, bool):
            raise ValueError("Resource and cache limits must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def validate_resource_and_cache(self) -> "Settings":
        if self.resource_heartbeat_seconds * 3 >= self.resource_lease_seconds:
            raise ValueError("Resource heartbeat must be smaller than one third of its lease")
        if self.answer_cache_heartbeat_seconds * 3 >= self.answer_cache_lease_seconds:
            raise ValueError("Cache heartbeat must be smaller than one third of its lease")
        for name, allowed_host in (
            ("control_redis_url", "resource-control"),
            ("answer_cache_redis_url", "answer-cache"),
        ):
            value = getattr(self, name)
            if value is None:
                continue
            raw = value.get_secret_value()
            try:
                parts = urlsplit(raw)
                valid = (
                    bool(raw)
                    and not any(c.isspace() or ord(c) < 32 for c in raw)
                    and parts.scheme in {"redis", "rediss"}
                    and bool(parts.hostname)
                    and (
                        parts.scheme == "rediss"
                        or parts.hostname in {"127.0.0.1", "localhost", "::1", allowed_host}
                    )
                    and bool(parts.username)
                    and bool(parts.password)
                    and parts.netloc.count("@") == 1
                    and not re.search(r"%(?![0-9A-Fa-f]{2})", raw)
                    and (parts.port is None or 1 <= parts.port <= 65535)
                    and parts.path in {"", "/", "/0"}
                    and not parts.query
                    and not parts.fragment
                    and "?" not in raw
                    and "#" not in raw
                )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(
                    "Resource/cache Redis requires an authenticated URL; remote hosts require TLS"
                )
        if self.resource_enabled and (
            not self.control_redis_url
            or not self.resource_key_secret
            or len(self.resource_key_secret.get_secret_value().encode("utf-8")) < 32
        ):
            raise ValueError("Resource control requires Redis and a secret of at least 32 bytes")
        if self.answer_cache_enabled and (
            not self.resource_enabled
            or not self.answer_cache_redis_url
            or not self.answer_cache_secret
            or len(self.answer_cache_secret.get_secret_value().encode("utf-8")) < 32
        ):
            raise ValueError(
                "Answer cache requires resource control, Redis and a secret of at least 32 bytes"
            )
        if self.control_redis_url and self.answer_cache_redis_url:
            control = urlsplit(self.control_redis_url.get_secret_value())
            cache = urlsplit(self.answer_cache_redis_url.get_secret_value())

            def endpoint(parts):
                host = parts.hostname
                if host in {"127.0.0.1", "localhost", "::1"}:
                    host = "loopback"
                return host, parts.port or 6379

            if endpoint(control) == endpoint(cache):
                raise ValueError(
                    "Resource control and answer payload cache require separate Redis instances"
                )
        return self

    @field_validator(
        "stream_total_timeout_seconds",
        "stream_first_content_timeout_seconds",
        "stream_heartbeat_seconds",
        "stream_send_timeout_seconds",
        "stream_slow_consumer_seconds",
        "stream_queue_events",
        "stream_queue_bytes",
        "stream_max_event_bytes",
        "stream_shutdown_timeout_seconds",
        "stream_max_events",
        "stream_max_total_bytes",
        "stream_provider_max_bytes",
        "stream_provider_max_events",
        "stream_provider_max_line_bytes",
        mode="before",
    )
    @classmethod
    def reject_boolean_stream_limits(cls, value):
        if isinstance(value, bool):
            raise ValueError("Stream resource limits must be numeric, not boolean")
        return value

    @model_validator(mode="after")
    def validate_stream_limits(self) -> "Settings":
        if self.stream_first_content_timeout_seconds > self.stream_total_timeout_seconds:
            raise ValueError("Stream first content timeout must not exceed the total timeout")
        if self.stream_heartbeat_seconds >= self.stream_total_timeout_seconds:
            raise ValueError("Stream heartbeat must be smaller than the total timeout")
        if not (
            self.stream_max_event_bytes <= self.stream_queue_bytes <= self.stream_max_total_bytes
        ):
            raise ValueError("Stream byte limits must satisfy max_event <= queue <= max_total")
        if self.stream_provider_max_line_bytes > self.stream_provider_max_bytes:
            raise ValueError("Stream provider line limit must not exceed its total byte limit")
        return self

    @model_validator(mode="after")
    def validate_storage(self) -> "Settings":
        if self.maintenance_retry_max_seconds < self.maintenance_retry_base_seconds:
            raise ValueError("Maintenance retry maximum must be at least its base delay")
        if self.maintenance_enabled and (
            not self.database_url
            or not self.database_url.get_secret_value().startswith("postgresql+psycopg://")
            or not self.qdrant_api_key
            or not self.qdrant_api_key.get_secret_value().strip()
            or not self.opensearch_password
            or not self.opensearch_password.get_secret_value().strip()
        ):
            raise ValueError(
                "Maintenance requires PostgreSQL with psycopg, Qdrant and OpenSearch "
                "service credentials"
            )
        if self.ingestion_retry_max_seconds < self.ingestion_retry_base_seconds:
            raise ValueError("Ingestion retry maximum must be at least its base delay")
        if self.ingestion_heartbeat_seconds * 3 >= self.ingestion_lease_seconds:
            raise ValueError("Ingestion heartbeat must be smaller than one third of its lease")
        if not (
            self.ingestion_task_soft_time_limit_seconds
            < self.ingestion_task_time_limit_seconds
            < self.ingestion_visibility_timeout_seconds
        ):
            raise ValueError("Ingestion time limits must satisfy soft < hard < visibility")
        if self.redis_url is not None:
            # Keep the DSN out of validation messages: it may contain an ACL password.
            raw_redis_url = self.redis_url.get_secret_value()
            try:
                redis = urlsplit(raw_redis_url)
                valid_redis = (
                    bool(raw_redis_url)
                    and not any(c.isspace() or ord(c) < 32 for c in raw_redis_url)
                    and redis.scheme in {"redis", "rediss"}
                    and bool(redis.hostname)
                    and (
                        redis.scheme == "rediss"
                        or redis.hostname in {"127.0.0.1", "localhost", "::1", "redis"}
                    )
                    and redis.netloc.count("@") <= 1
                    and not re.search(r"%(?![0-9A-Fa-f]{2})", raw_redis_url)
                    and (
                        redis.username is None
                        or (redis.password is not None and bool(redis.password))
                    )
                    and (redis.port is None or 1 <= redis.port <= 65535)
                    and (
                        not redis.path
                        or redis.path == "/"
                        or re.fullmatch(r"/[0-9]+", redis.path) is not None
                    )
                    and not redis.query
                    and not redis.fragment
                    and "?" not in raw_redis_url
                    and "#" not in raw_redis_url
                )
            except ValueError:
                valid_redis = False
            if not valid_redis:
                raise ValueError(
                    "Redis requires a valid redis/rediss URL without query or fragment; "
                    "remote hosts require TLS"
                )
        if self.ingestion_enabled and (
            not self.storage_enabled
            or not self.vector_enabled
            or not self.keyword_enabled
            or not self.redis_url
            or not self.model_api_host
            or not self.model_api_key
            or not self.model_api_key.get_secret_value().strip()
        ):
            raise ValueError(
                "Ingestion requires storage, vector and keyword indexing, Redis "
                "and model credentials"
            )
        if self.ingestion_enabled and (
            self.embedding_model != "text-embedding-v4"
            or self.embedding_dimensions != 1024
            or re.fullmatch(
                r"https://(?:dashscope\.aliyuncs\.com|[a-zA-Z0-9-]+\.cn-beijing\.maas\.aliyuncs\.com)",
                self.model_api_host.rstrip("/"),
            )
            is None
        ):
            raise ValueError(
                "Ingestion requires the approved Beijing text-embedding-v4/1024 deployment"
            )
        if self.access_mode == "oidc" and (not self.storage_enabled or not self.oidc_issuer):
            raise ValueError("OIDC access requires persistent storage and a trusted issuer")
        if self.oidc_issuer:
            try:
                issuer = urlsplit(self.oidc_issuer)
                # Accessing port also validates malformed and out-of-range port values.
                issuer.port
                valid = (
                    self.oidc_issuer == self.oidc_issuer.strip()
                    and not any(c.isspace() for c in self.oidc_issuer)
                    and issuer.scheme in {"http", "https"}
                    and bool(issuer.hostname)
                    and issuer.username is None
                    and issuer.password is None
                    and not issuer.query
                    and not issuer.fragment
                    and "?" not in self.oidc_issuer
                    and "#" not in self.oidc_issuer
                    and not self.oidc_issuer.endswith("/")
                )
            except ValueError:
                valid = False
            if not valid:
                raise ValueError(
                    "OIDC issuer must be a canonical URL without credentials or suffix"
                )
            if issuer.scheme == "http" and not (
                self.oidc_allow_loopback_http
                and issuer.hostname in {"127.0.0.1", "localhost", "::1"}
            ):
                raise ValueError("HTTP OIDC is permitted only by an explicit loopback setting")
        if self.oidc_jwks_url:
            from app.access.tokens import trusted_jwks_url

            trusted_jwks_url(
                self.oidc_issuer, self.oidc_jwks_url, self.oidc_allow_loopback_http
            )
        if self.query_rewrite_enabled and (
            not self.retrieval_enabled or self.generation_model != "qwen-plus-2025-12-01"
        ):
            raise ValueError("Query rewriting requires retrieval and the approved generation model")
        if self.rerank_enabled and (
            not self.retrieval_enabled or self.rerank_model != "qwen3-rerank"
        ):
            raise ValueError("Reranking requires retrieval and the approved rerank model")
        if self.chunk_overlap_chars >= self.chunk_max_chars:
            raise ValueError("chunk_overlap_chars must be smaller than chunk_max_chars")
        if self.keyword_enabled and (not self.vector_enabled or not self.opensearch_password):
            raise ValueError("Keyword indexing requires versioned storage and service credentials")
        if self.generation_enabled and (
            not self.retrieval_enabled or self.generation_model != "qwen-plus-2025-12-01"
        ):
            raise ValueError("Generation requires retrieval and the approved generation model")
        if self.vector_enabled and (not self.storage_enabled or not self.qdrant_api_key):
            raise ValueError("Vector indexing requires PostgreSQL storage and a Qdrant API key")
        if self.retrieval_enabled and (
            not self.vector_enabled
            or not self.model_api_host
            or not self.model_api_key
            or not self.model_api_key.get_secret_value().strip()
        ):
            raise ValueError("Retrieval requires vector storage and model credentials")
        if self.storage_enabled:
            if not all(
                [self.database_url, self.s3_endpoint_url, self.s3_access_key, self.s3_secret_key]
            ):
                raise ValueError("Storage requires database_url and S3 endpoint and credentials")
            if not self.database_url.get_secret_value().startswith("postgresql+psycopg://"):
                raise ValueError("This deployment requires PostgreSQL with the psycopg driver")
        return self

    @property
    def max_request_bytes(self) -> int:
        return self.max_upload_bytes + self.multipart_overhead_bytes
