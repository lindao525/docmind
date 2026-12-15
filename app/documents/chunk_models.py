"""Versioned chunk policy and source contracts; all offsets use Unicode code points."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.documents.models import DocumentContent, ParsingWarning, SectionSource


class ChunkPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    algorithm: Literal["structure-v1"] = "structure-v1"
    cleaning: Literal["conservative-v1"] = "conservative-v1"
    length_metric: Literal["unicode_codepoints"] = "unicode_codepoints"
    max_chars: int = Field(default=800, ge=32, le=20000)
    overlap_chars: int = Field(default=100, ge=0)
    include_heading: bool = True
    table_header_rows: int = Field(default=1, ge=0, le=20)

    @model_validator(mode="after")
    def overlap_fits(self) -> "ChunkPolicy":
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be smaller than max_chars")
        return self


class ChunkOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_chars: int | None = Field(default=None, ge=32, le=20000)
    overlap_chars: int | None = Field(default=None, ge=0)
    include_heading: bool | None = None
    table_header_rows: int | None = Field(default=None, ge=0, le=20)


class ChunkCitation(BaseModel):
    section_index: int = Field(ge=1)
    role: Literal["body", "table_header"] = "body"
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    chunk_start_char: int = Field(ge=0)
    chunk_end_char: int = Field(gt=0)
    page_number: int | None = None
    heading: str | None = None
    source: SectionSource | None = None
    table_row_start: int | None = Field(default=None, ge=0)
    table_row_end: int | None = Field(default=None, ge=0)


class ChunkNotice(BaseModel):
    code: str
    message: str
    section_index: int | None = None


class ChunkData(BaseModel):
    id: UUID
    ordinal: int = Field(ge=1)
    text: str
    body_text: str
    context_text: str
    char_count: int = Field(gt=0)
    sha256: str
    citations: list[ChunkCitation]


class ChunkSetInfo(BaseModel):
    id: UUID
    document_id: UUID
    input_sha256: str
    policy_sha256: str
    policy: ChunkPolicy
    chunk_count: int
    created_at: datetime
    warnings: list[ChunkNotice]
    parse_warnings: list[ParsingWarning]


class ChunkBuildResponse(BaseModel):
    chunk_set: ChunkSetInfo
    reused: bool


class ChunkPage(BaseModel):
    chunk_set_id: UUID
    chunk_count: int
    items: list[ChunkData]
    next_after_ordinal: int | None


class ChunkSetPage(BaseModel):
    items: list[ChunkSetInfo]
    next_cursor: UUID | None


class ChunkSourceSnapshot(DocumentContent):
    format: str
    parser: str
    input_sha256: str
    original_sha256: str
