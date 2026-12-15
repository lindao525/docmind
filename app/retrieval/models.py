"""Bounded retrieval requests and traceable evidence, without generated answers."""

import math
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.documents.chunk_models import ChunkCitation, ChunkNotice
from app.documents.models import ParsingWarning
from app.receipts import GenerationReceipt
from app.reranking.models import RerankReceipt


class IndexReference(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    document_id: UUID
    chunk_set_id: UUID
    index_id: UUID


class RetrievalRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=20000)
    sources: list[IndexReference] = Field(default_factory=list, max_length=10)
    series_ids: list[UUID] = Field(default_factory=list, max_length=10)
    candidate_k: int = Field(default=10, ge=1, le=20, strict=True)
    top_k: int = Field(default=5, ge=1, le=20, strict=True)
    max_context_chars: int = Field(default=6000, ge=128, le=20000, strict=True)
    min_score: float | None = Field(default=None, ge=-1, le=1)
    retrieval_mode: Literal["dense", "keyword", "hybrid"] = "dense"
    rerank: bool = Field(default=False, strict=True)
    rewrite_query: bool = Field(default=False, strict=True)

    @field_validator("question")
    @classmethod
    def question_content(cls, value):
        value = value.strip()
        if not value or any(ord(c) < 32 and c not in "\n\r\t" for c in value):
            raise ValueError("Question must contain usable text")
        return value

    @field_validator("min_score", mode="before")
    @classmethod
    def finite_score(cls, value):
        if value is not None:
            try:
                valid = type(value) in (int, float) and math.isfinite(value)
            except OverflowError:
                valid = False
            if not valid:
                raise ValueError("Score threshold must be finite")
        return value

    @model_validator(mode="after")
    def consistent_policy(self):
        if bool(self.sources) == bool(self.series_ids):
            raise ValueError("Select exactly one nonempty scope: sources or series_ids")
        if len(set(self.series_ids)) != len(self.series_ids):
            raise ValueError("Select each logical document only once")
        if self.rewrite_query and self.min_score is not None:
            raise ValueError("Cosine thresholds cannot be applied to multi-query ranking")
        if self.rerank and self.min_score is not None:
            raise ValueError("Cosine thresholds cannot be applied after reranking")
        if self.retrieval_mode != "dense" and self.min_score is not None:
            raise ValueError("Cosine thresholds cannot be applied to BM25 or RRF")
        if self.candidate_k < self.top_k:
            raise ValueError("candidate_k must be at least top_k")
        if len({s.document_id for s in self.sources}) != len(self.sources):
            raise ValueError("Select only one explicit index/version per document")
        return self


class EvidenceSource(IndexReference):
    filename: str
    chunk_id: UUID
    ordinal: int
    citations: list[ChunkCitation]
    parsing_warnings: list[ParsingWarning] = Field(default_factory=list)
    chunk_warnings: list[ChunkNotice] = Field(default_factory=list)


class Evidence(BaseModel):
    evidence_id: str
    score: float
    text: str
    text_sha256: str
    sources: list[EvidenceSource]
    score_details: dict = Field(default_factory=dict)


class SelectionStats(BaseModel):
    raw_candidates: int = 0
    threshold_excluded: int = 0
    exact_duplicates: int = 0
    overlap_excluded: int = 0
    budget_excluded: int = 0
    top_k_excluded: int = 0
    selected: int = 0


class EvidenceBundle(BaseModel):
    status: Literal["evidence", "no_candidates", "below_threshold", "context_budget_exhausted"]
    evidence: list[Evidence]
    context: str
    context_chars: int
    context_format: Literal["json-evidence-v1"] = "json-evidence-v1"
    budget_unit: Literal["unicode_codepoints"] = "unicode_codepoints"
    stats: SelectionStats


class RetrievalResponse(EvidenceBundle):
    request_id: UUID
    question: str
    profile_sha256: str
    model_input_tokens: int
    model_requests: int
    sources: list[IndexReference]
    policy: dict
    score_kind: Literal["cosine", "bm25", "rrf", "rerank", "query_rrf"] = "cosine"
    reranking: RerankReceipt | None = None
    query_rewrite: GenerationReceipt | None = None
