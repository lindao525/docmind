"""Internal parser output and public document preview response."""

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

from app.documents.parsed_types import (
    ParsedDocument as ParsedDocument,
)
from app.documents.parsed_types import (
    ParsedSection as ParsedSection,
)
from app.documents.parsed_types import (
    ParsedUpload as ParsedUpload,
)
from app.documents.parsed_types import (
    ParsingNotice as ParsingNotice,
)
from app.documents.parsed_types import (
    RawUpload as RawUpload,
)
from app.documents.parsed_types import (
    SourceLocation as SourceLocation,
)


class ParsingWarning(BaseModel):
    code: str
    message: str
    page_number: int | None = None


class DocumentPreview(BaseModel):
    filename: str = Field(description="Display filename with client path components removed.")
    status: Literal["parsed"] = "parsed"
    persisted: Literal[False] = False
    size_bytes: int = Field(ge=0, description="Original uploaded file byte count.")
    sha256: str = Field(description="SHA-256 of original bytes; not a document ID or access token.")
    declared_content_type: str | None
    format: str
    parser: str
    section_count: int = Field(ge=1)
    char_count: int = Field(
        ge=1, description="Python string length after parsing, not token count."
    )
    preview: str
    preview_truncated: bool
    warnings: list[ParsingWarning] = Field(default_factory=list)


class DocumentInfo(BaseModel):
    id: UUID
    organization_id: UUID
    knowledge_base_id: UUID
    filename: str
    status: Literal["uploading", "parsed", "failed"]
    persisted: Literal[True] = True
    size_bytes: int
    sha256: str
    declared_content_type: str | None
    format: str
    parser: str
    char_count: int
    section_count: int
    failure_code: str | None
    created_at: datetime
    updated_at: datetime
    warnings: list[ParsingWarning] = Field(default_factory=list)


class DocumentPage(BaseModel):
    items: list[DocumentInfo]
    next_cursor: UUID | None = None


class SectionSource(BaseModel):
    kind: Literal["page", "paragraph", "table"]
    index: int = Field(ge=1)


class SectionContent(BaseModel):
    text: str
    page_number: int | None = None
    heading: str | None = None
    source: SectionSource | None = None
    heading_level: int | None = Field(default=None, ge=0, le=9)
    table_rows: list[list[str]] | None = None


class DocumentContent(BaseModel):
    document_id: UUID
    text: str
    sections: list[SectionContent]
    warnings: list[ParsingWarning] = Field(default_factory=list)
