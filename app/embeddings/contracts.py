"""Describe a vector space, provider input limits and reported token usage."""

import hashlib
import json
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

Purpose = Literal["document", "query"]


class EmbeddingError(Exception):
    """Safe domain error: messages never contain source text or credentials."""

    def __init__(self, code: str, message: str, context: dict[str, str] | None = None):
        super().__init__(message)
        self.code = code
        self.context = context


class EmbeddingProfile(BaseModel):
    """A local configuration identity, not proof of immutable vendor weights."""

    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)
    provider: str = Field(min_length=1, max_length=100)
    deployment: str = Field(min_length=1, max_length=200)
    model: str = Field(min_length=1, max_length=200)
    revision: str = Field(min_length=1, max_length=200)
    dimensions: int = Field(gt=0, le=16384)
    tokenizer: str = Field(min_length=1, max_length=200)
    input_policy: str = Field(min_length=1, max_length=200)
    normalization: Literal["none"] = "none"

    @property
    def fingerprint(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class BatchLimits(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)
    max_items: int = Field(gt=0, le=10)
    max_input_tokens: int = Field(gt=0)
    max_job_items: int = Field(default=5000, gt=0, le=100000)
    max_job_chars: int = Field(default=5_000_000, gt=0)


@dataclass(frozen=True)
class EmbeddingInput:
    key: str
    text: str


@dataclass(frozen=True)
class IndexedVector:
    index: int
    values: tuple[float, ...]


@dataclass(frozen=True)
class ProviderBatch:
    vectors: tuple[IndexedVector, ...]
    input_tokens: int
    request_id: str | None = None


@dataclass(frozen=True)
class EmbeddedItem:
    key: str
    text_sha256: str
    vector: tuple[float, ...]


@dataclass(frozen=True)
class EmbeddingResult:
    profile_fingerprint: str
    purpose: Purpose
    items: tuple[EmbeddedItem, ...]
    reserved_token_upper_bound: int
    reported_input_tokens: int
    request_count: int


class EmbeddingProvider(Protocol):
    """Adapters own HTTP timeouts and map provider failures to safe domain errors."""

    profile: EmbeddingProfile

    def embed(self, texts: tuple[str, ...], purpose: Purpose) -> ProviderBatch: ...
