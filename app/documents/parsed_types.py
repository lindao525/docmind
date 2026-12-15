"""Lightweight extraction data shared by workers and API models, without web dependencies."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class SourceLocation:
    kind: Literal["page", "paragraph", "table"]
    index: int


@dataclass(frozen=True)
class ParsingNotice:
    code: str
    message: str
    page_number: int | None = None


@dataclass(frozen=True)
class ParsedSection:
    text: str
    page_number: int | None = None
    heading: str | None = None
    source: SourceLocation | None = None
    heading_level: int | None = None
    table_rows: tuple[tuple[str, ...], ...] | None = None


@dataclass(frozen=True)
class ParsedDocument:
    format: str
    parser: str
    sections: tuple[ParsedSection, ...]
    warnings: tuple[ParsingNotice, ...] = ()

    @property
    def text(self) -> str:
        return "\n\n".join(section.text for section in self.sections)


@dataclass(frozen=True)
class RawUpload:
    filename: str
    content: bytes
    declared_content_type: str | None
    sha256: str


@dataclass(frozen=True)
class ParsedUpload:
    filename: str
    content: bytes
    declared_content_type: str | None
    document: ParsedDocument
    sha256: str
