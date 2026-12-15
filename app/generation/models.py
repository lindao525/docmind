"""Public answers keep the complete retrieval receipt and resolved evidence links."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.answer_cache.models import CacheMetadata
from app.citations.models import QuoteAnchor
from app.receipts import GenerationReceipt as GenerationReceipt
from app.retrieval.models import EvidenceSource, RetrievalRequest, RetrievalResponse


class AnswerRequest(RetrievalRequest):
    """Clients choose sources and retrieval policy, never trusted prompts or evidence."""

    cache_mode: Literal["use", "refresh", "bypass"] = "use"


class ClaimEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    evidence_id: str = Field(pattern=r"^E[1-9][0-9]*$")
    quote: str = Field(min_length=2, max_length=2000)


class GeneratedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    claim_id: str = Field(pattern=r"^C[1-9][0-9]*$")
    text: str = Field(min_length=1, max_length=2000)
    supports: list[ClaimEvidence] = Field(min_length=1, max_length=5)


class GeneratedAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    status: Literal["answered", "insufficient_evidence"]
    answer: str = Field(min_length=1, max_length=16000)
    citations: list[str] = Field(max_length=20)
    claims: list[GeneratedClaim] = Field(default_factory=list, max_length=8)


class AnswerCitation(BaseModel):
    evidence_id: str
    text_sha256: str
    sources: list[EvidenceSource]


class AnswerClaim(BaseModel):
    claim_id: str
    text: str
    anchors: list[QuoteAnchor]


class AnswerResponse(BaseModel):
    request_id: UUID
    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: list[AnswerCitation]
    retrieval: RetrievalResponse
    generation: GenerationReceipt | None
    reason: str | None = None
    claims: list[AnswerClaim] = Field(default_factory=list)
    support_check: dict = Field(default_factory=dict)
    verification: GenerationReceipt | None = None
    cache: CacheMetadata | None = None
