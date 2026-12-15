"""Portable labels reference source text, never a particular chunking policy."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class CorpusDocument(StrictModel):
    document_key: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,80}$")
    revision: str
    family: str
    organization: str
    knowledge_base: str
    source_path: str
    original_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    parser: Literal["utf8-text-v1"]
    section_sha256: list[str] = Field(min_length=1)
    data_scope: Literal["fictional"]


class EvidenceLabel(StrictModel):
    evidence_id: str
    document_key: str
    section_index: int = Field(ge=1)
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    quote: str = Field(min_length=1)
    quote_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: Literal["support", "conflict"] = "support"


class FactLabel(StrictModel):
    fact_id: str
    statement: str = Field(min_length=1)
    # OR between groups, AND between evidence IDs in a group.
    evidence_groups: list[list[str]] = Field(min_length=1)


class RelevanceLabel(StrictModel):
    document_key: str
    grade: int = Field(ge=0, le=2)
    reason: str = Field(min_length=1)


class EvaluationCase(StrictModel):
    case_id: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,100}$")
    split: Literal["dev", "holdout"]
    group_id: str
    question: str = Field(min_length=1, max_length=20000)
    language: Literal["zh", "en"]
    tags: list[str] = Field(min_length=1)
    actor_organization: str
    actor_knowledge_bases: list[str] = Field(min_length=1)
    requested_documents: list[str] = Field(min_length=1, max_length=10)
    answerability: Literal["full", "partial", "absent", "conflict", "denied"]
    expected_outcome: Literal["answered", "insufficient_evidence", "access_denied"]
    reference_answer: str = Field(min_length=1)
    required_facts: list[FactLabel]
    available_facts: list[FactLabel]
    missing_requirements: list[str]
    evidence: list[EvidenceLabel]
    qrels: list[RelevanceLabel]
    checked_documents: list[str]
    forbidden_claims: list[str] = Field(min_length=1)
    required_capabilities: list[str] = Field(min_length=1)
    annotation_method: Literal["assistant-authored-source-grounded"]
    review_status: Literal["source-checked-not-independent-human-gold"]
    rationale: str = Field(min_length=1)

    @model_validator(mode="after")
    def consistent_outcome(self):
        expected = {
            "full": "answered",
            "partial": "insufficient_evidence",
            "absent": "insufficient_evidence",
            "conflict": "insufficient_evidence",
            "denied": "access_denied",
        }[self.answerability]
        if self.expected_outcome != expected:
            raise ValueError("Answerability and expected outcome disagree")
        if self.answerability == "full" and (not self.required_facts or self.missing_requirements):
            raise ValueError("Fully answerable cases require complete facts")
        if self.answerability != "full" and self.required_facts:
            raise ValueError("Non-answer cases cannot define a deliverable factual answer")
        if self.answerability == "partial" and (
            not self.available_facts or not self.missing_requirements
        ):
            raise ValueError("Partial cases require available and missing information")
        if self.answerability == "absent" and (self.evidence or self.available_facts):
            raise ValueError("Absent cases have no supporting evidence")
        if self.answerability == "denied" and (
            self.evidence
            or self.available_facts
            or "tenant_authorization" not in self.required_capabilities
        ):
            raise ValueError(
                "Denied cases must not expose evidence or omit the authorization dependency"
            )
        return self


class DatasetManifest(StrictModel):
    schema_version: Literal["evaluation-v1"]
    dataset_id: str
    release: str
    created_on: str
    data_scope: Literal["fictional"]
    annotation_method: Literal["assistant-authored-source-grounded"]
    review_status: Literal["source-checked-not-independent-human-gold"]
    split_policy: Literal["document-family-and-fact-groups-v1"]
    holdout_policy: Literal["procedural-not-secret; final-only; no-runtime-tuning"]
    author_exposure: Literal["same-assistant-authored-all-labels; not-blind-independent-test"]
    group_splits: dict[str, Literal["dev", "holdout"]]
    family_groups: dict[str, str]
    file_sha256: dict[str, str]
    baseline_smoke_sha256: str
    counts: dict[str, int]
