"""Parser protocol and registry; formats can be added without changing the route."""

from collections.abc import Iterable
from typing import Protocol

from app.config import Settings
from app.documents.models import ParsedDocument, ParsedSection
from app.documents.parsing_errors import ParsingError as ParsingError


class DocumentParser(Protocol):
    extensions: tuple[str, ...]

    def parse(self, content: bytes) -> ParsedDocument: ...


class Utf8TextParser:
    def __init__(self, extension: str, document_format: str) -> None:
        self.extensions = (extension,)
        self.document_format = document_format

    def parse(self, content: bytes) -> ParsedDocument:
        try:
            text = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ParsingError(
                "invalid_encoding", "文本必须使用 UTF-8 编码，可包含 UTF-8 BOM。"
            ) from exc

        if any(ord(char) < 32 and char not in "\n\r\t\f" for char in text):
            raise ParsingError("invalid_text", "文件包含不支持的控制字符，无法作为普通文本解析。")
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        if not text.strip():
            raise ParsingError("empty_document", "文件解析后没有可用文本。")
        return ParsedDocument(
            format=self.document_format,
            parser="utf8-text-v1",
            sections=(ParsedSection(text=text),),
        )


class ParserRegistry:
    def __init__(self, parsers: Iterable[DocumentParser]) -> None:
        self._parsers: dict[str, DocumentParser] = {}
        for parser in parsers:
            for extension in parser.extensions:
                normalized = extension.lower()
                if not normalized.startswith(".") or normalized in self._parsers:
                    raise ValueError(f"Invalid or duplicate parser extension: {extension}")
                self._parsers[normalized] = parser

    @property
    def extensions(self) -> tuple[str, ...]:
        return tuple(sorted(self._parsers))

    def find(self, extension: str) -> DocumentParser | None:
        return self._parsers.get(extension.lower())


def default_parsers(settings: Settings | None = None) -> ParserRegistry:
    from app.documents.parse_worker import IsolatedParser, ParserRunner, ParsingLimits

    limits = ParsingLimits() if settings is None else ParsingLimits.from_settings(settings)
    runner = ParserRunner(limits)
    return ParserRegistry(
        [
            Utf8TextParser(".txt", "text"),
            Utf8TextParser(".md", "markdown"),
            IsolatedParser("pdf", runner),
            IsolatedParser("docx", runner),
        ]
    )
