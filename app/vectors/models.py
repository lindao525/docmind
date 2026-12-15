"""Explicit vector-space identities and bounded query contracts."""

import hashlib
import json
import math
import struct
from datetime import datetime
from typing import Literal
from uuid import UUID, uuid5

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.documents.chunk_models import ChunkData
from app.embeddings.contracts import EmbeddingProfile
from app.errors import APIError

INDEX_NAMESPACE = UUID("fd626d78-52a7-4d7b-b20e-cf16679bb20d")


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def unit_vector(values, dimensions: int) -> list[float]:
    if len(values) != dimensions:
        raise APIError(422, "vector_dimensions", "向量维度与索引配置不一致。")
    if any(type(value) not in (int, float) for value in values):
        raise APIError(422, "invalid_vector", "向量必须包含有限数值，不能使用布尔值或字符串。")
    try:
        raw = [float(value) for value in values]
        if not all(math.isfinite(value) for value in raw):
            raise ValueError()
        norm = math.hypot(*raw)
        if not norm or not math.isfinite(norm):
            raise ValueError()
        normalized = [struct.unpack("!f", struct.pack("!f", value / norm))[0] for value in raw]
    except (ValueError, OverflowError, struct.error) as exc:
        raise APIError(422, "invalid_vector", "向量数值无效或无法进行余弦归一化。") from exc
    if not any(normalized):
        raise APIError(422, "invalid_vector", "不能使用零向量。")
    return normalized


def manifest_digest(document_id: UUID, chunk_set_id: UUID, profile: EmbeddingProfile, items):
    return digest(
        {
            "document_id": str(document_id),
            "chunk_set_id": str(chunk_set_id),
            "profile": profile.model_dump(),
            "index_policy": "cosine-f32-v1",
            "items": items,
        }
    )


def index_identity(chunk_set_id: UUID, profile_sha: str, manifest_sha: str) -> UUID:
    return uuid5(INDEX_NAMESPACE, f"{chunk_set_id}:{profile_sha}:{manifest_sha}:cosine-f32-v1")


class IndexInfo(BaseModel):
    id: UUID
    chunk_set_id: UUID
    profile_sha256: str
    manifest_sha256: str
    state: Literal["building", "ready", "failed"]
    point_count: int
    failure_code: str | None
    created_at: datetime
    updated_at: datetime


class IndexBuildResponse(BaseModel):
    index: IndexInfo
    reused: bool


class VectorQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    profile_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    vector: list[float] = Field(min_length=1, max_length=16384)
    limit: int = Field(default=5, ge=1, le=20, strict=True)

    @field_validator("vector", mode="before")
    @classmethod
    def numeric_only(cls, values):
        if not isinstance(values, list) or any(type(value) not in (int, float) for value in values):
            raise ValueError("Vector entries must be numbers")
        return values


class VectorHit(BaseModel):
    score: float
    chunk: ChunkData


class VectorMatches(BaseModel):
    index_id: UUID
    profile_sha256: str
    distance: Literal["Cosine"] = "Cosine"
    items: list[VectorHit]
