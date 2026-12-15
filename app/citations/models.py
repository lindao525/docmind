"""All offsets are half-open Python Unicode code-point offsets."""

from pydantic import BaseModel


class QuoteLocation(BaseModel):
    document_id: str
    chunk_set_id: str
    index_id: str
    chunk_id: str
    filename: str
    section_index: int
    start_char: int
    end_char: int
    text: str
    page_number: int | None = None
    heading: str | None = None
    role: str
    source_url: str
    original_url: str
    readback_url: str
    warning_codes: list[str]


class QuoteAnchor(BaseModel):
    evidence_id: str | None = None
    text: str
    text_sha256: str
    chunk_text_sha256: str
    chunk_start_char: int
    chunk_end_char: int
    locations: list[QuoteLocation]
