"""Public cache usage is separate from historical provider receipts."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.receipts import GenerationReceipt
from app.reranking.models import RerankReceipt


class CacheProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    origin_request_id: UUID
    generation: GenerationReceipt
    verification: GenerationReceipt
    query_rewrite: GenerationReceipt | None = None
    reranking: RerankReceipt | None = None
    retrieval_model_requests: int = Field(ge=0)
    retrieval_model_input_tokens: int = Field(ge=0)


class CacheMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    state: Literal["hit", "miss", "bypass"]
    reason: str
    new_model_requests: int | None = Field(default=None, ge=0)
    created_at: datetime | None = None
    age_seconds: float | None = Field(default=None, ge=0)
    origin_digest: str | None = None
    provenance: CacheProvenance | None = None


class CacheEnvelope(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1] = 1
    snapshot_fingerprint: str = Field(pattern=r"^[0-9a-f]{64}$")
    logical_digest: str = Field(pattern=r"^[0-9a-f]{64}$")
    owner: str = Field(pattern=r"^[0-9a-f]{32}$")
    origin_request_id: str
    created_at: float
    expires_at: float
    response: dict


# Stable public name for API schemas.
AnswerCacheMetadata = CacheMetadata
