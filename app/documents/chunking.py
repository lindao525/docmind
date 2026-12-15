"""Deterministic structure-aware chunking with reversible source-boundary mappings."""

import json
import re
from array import array
from bisect import bisect_left
from dataclasses import dataclass
from hashlib import sha256
from uuid import NAMESPACE_URL, UUID, uuid5

from app.documents.chunk_models import ChunkCitation, ChunkData, ChunkNotice, ChunkPolicy
from app.documents.models import SectionContent
from app.errors import APIError


def fingerprint(value) -> str:
    serialized = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256(serialized.encode("utf-8")).hexdigest()


def chunk_set_identity(document_id: UUID, input_digest: str, policy: ChunkPolicy) -> UUID:
    return uuid5(
        NAMESPACE_URL,
        f"docmind:chunks:{document_id}:{input_digest}:{fingerprint(policy.model_dump())}",
    )


@dataclass(frozen=True)
class CleanedText:
    text: str
    bom_offset: int
    normalized_start: int
    collapsed_newlines: array

    def original_boundary(self, offset: int) -> int:
        index = self.normalized_start + offset
        return self.bom_offset + index + bisect_left(self.collapsed_newlines, index)


def clean_text(original: str) -> CleanedText:
    bom = int(original.startswith("\ufeff"))
    source = original[bom:]
    collapsed = array(
        "I", (match.start() - index for index, match in enumerate(re.finditer("\r\n", source)))
    )
    normalized = source.replace("\r\n", "\n").replace("\r", "\n")
    if not normalized.strip():
        return CleanedText("", bom, 0, collapsed)
    first = len(normalized) - len(normalized.lstrip())
    last = len(normalized.rstrip())
    start = normalized.rfind("\n", 0, first) + 1
    end = normalized.find("\n", last)
    if end < 0:
        end = len(normalized)
    return CleanedText(normalized[start:end], bom, start, collapsed)


def split_ranges(text: str, budget: int, overlap: int):
    if budget <= 0:
        raise APIError(
            422, "chunk_context_too_large", "标题或表头占满块预算，请调整参数或显式关闭标题上下文。"
        )
    if len(text) > budget and overlap >= budget:
        raise APIError(
            422, "chunk_overlap_exceeds_body_budget", "重叠长度不小于扣除上下文后的正文预算。"
        )
    start = 0
    while start < len(text):
        end = min(start + budget, len(text))
        if end < len(text):
            minimum = start + max(1, budget // 2)
            for separators in (
                ("\n\n",),
                ("\n",),
                ("。", "！", "？", ".", "!", "?", "；", ";"),
                (" ", "\t"),
            ):
                candidates = [text.rfind(separator, minimum, end) for separator in separators]
                cut = max(candidates)
                if cut >= minimum:
                    separator = separators[candidates.index(cut)]
                    end = cut + len(separator)
                    break
        if text[start:end].strip():
            yield start, end
        else:
            start = end
            continue
        if end == len(text):
            break
        start = max(start + 1, end - overlap)


@dataclass(frozen=True)
class Piece:
    section_index: int
    section: SectionContent
    cleaned: CleanedText
    start: int
    end: int
    heading: str | None
    row_start: int | None = None
    row_end: int | None = None
    original_base: int = 0

    @property
    def text(self) -> str:
        return self.cleaned.text[self.start : self.end]

    def citation(self, start: int, end: int, chunk_start: int, role="body") -> ChunkCitation:
        return ChunkCitation(
            section_index=self.section_index,
            role=role,
            start_char=self.original_base + self.cleaned.original_boundary(self.start + start),
            end_char=self.original_base + self.cleaned.original_boundary(self.start + end),
            chunk_start_char=chunk_start,
            chunk_end_char=chunk_start + end - start,
            page_number=self.section.page_number,
            heading=self.heading,
            source=self.section.source,
            table_row_start=self.row_start,
            table_row_end=self.row_end,
        )


def markdown_ranges(text: str, initial_heading: str | None):
    heading, headings, start, offset, fence = initial_heading, {}, 0, 0, None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^ {0,3}(`{3,}|~{3,})", line)
        if marker:
            token = marker.group(1)
            if fence is None:
                fence = (token[0], len(token))
            elif (
                token[0] == fence[0] and len(token) >= fence[1] and not line[marker.end() :].strip()
            ):
                fence = None
        if fence is None and not marker:
            match = re.match(r"^ {0,3}(#{1,6})[ \t]+(.+)$", line.rstrip("\n"))
            if match and match.group(2).strip():
                if offset > start:
                    yield start, offset, heading
                level = len(match.group(1))
                headings = {key: value for key, value in headings.items() if key < level}
                title = match.group(2).strip()
                trimmed = title.rstrip("#")
                if trimmed and len(trimmed) < len(title) and trimmed[-1].isspace():
                    title = trimmed.rstrip()
                headings[level] = title
                heading = " / ".join(headings[key] for key in sorted(headings))
                start = offset
        offset += len(line)
    if start < len(text):
        yield start, len(text), heading


class ChunkEngine:
    def __init__(
        self,
        policy: ChunkPolicy,
        max_chunks: int = 5000,
        max_output_chars: int = 5_000_000,
        max_citations: int = 100_000,
    ) -> None:
        self.policy = policy
        self.max_chunks = max_chunks
        self.max_output_chars = max_output_chars
        self.max_citations = max_citations

    def build(self, set_id: UUID, sections: list[SectionContent], document_format: str):
        chunks, notices, group = [], [], []
        output_chars = citation_count = 0

        def emit(body, context, citations):
            nonlocal output_chars, citation_count
            if not body.strip():
                return
            text = f"{context}\n\n{body}" if context else body
            if len(text) > self.policy.max_chars:
                raise APIError(422, "chunk_context_too_large", "分块超过当前字符预算。")
            if len(chunks) >= self.max_chunks:
                raise APIError(422, "chunk_count_limit", "块数量超过当前预算，请调整分块策略。")
            output_chars += len(text)
            citation_count += len(citations)
            if output_chars > self.max_output_chars or citation_count > self.max_citations:
                raise APIError(
                    422, "chunk_output_limit", "分块总文字或引用数量超过当前预算，请调整策略。"
                )
            ordinal = len(chunks) + 1
            digest = sha256(text.encode("utf-8")).hexdigest()
            source_digest = fingerprint(
                [citation.model_dump(mode="json") for citation in citations]
            )
            identifier = uuid5(set_id, f"{ordinal}:{digest}:{source_digest}")
            chunks.append(
                ChunkData(
                    id=identifier,
                    ordinal=ordinal,
                    text=text,
                    body_text=body,
                    context_text=context,
                    char_count=len(text),
                    sha256=digest,
                    citations=citations,
                )
            )

        def pack(pieces, heading, separator="\n\n", headers=(), table=False):
            if not pieces:
                return
            header = "\n".join(piece.text for piece in headers)
            context = "\n\n".join(
                part
                for part in ((heading if self.policy.include_heading else None), header)
                if part
            )
            budget = self.policy.max_chars - (len(context) + 2 if context else 0)
            if budget <= 0:
                raise APIError(422, "chunk_context_too_large", "标题或表头占满块预算，请调整策略。")
            positions, offset = [], 0
            for piece in pieces:
                positions.append((offset, offset + len(piece.text), piece))
                offset += len(piece.text) + len(separator)
            text = separator.join(piece.text for piece in pieces)
            overlap = 0 if table else self.policy.overlap_chars
            for start, end in split_ranges(text, budget, overlap):
                header_start = len(heading) + 2 if heading and self.policy.include_heading else 0
                citations = []
                for header_piece in headers:
                    citations.append(
                        header_piece.citation(
                            0, len(header_piece.text), header_start, "table_header"
                        )
                    )
                    header_start += len(header_piece.text) + 1
                body_offset = len(context) + 2 if context else 0
                for left, right, piece in positions:
                    a, b = max(start, left), min(end, right)
                    if a < b:
                        citations.append(
                            piece.citation(a - left, b - left, body_offset + a - start)
                        )
                emit(text[start:end], context, citations)

        def flush():
            if group:
                pack(group, group[0].heading)
                group.clear()

        for index, section in enumerate(sections, 1):
            if section.table_rows is not None:
                flush()
                raw_rows = ["\t".join(row) for row in section.table_rows]
                if "\n".join(raw_rows) != section.text:
                    raise APIError(
                        409, "content_structure_mismatch", "表格网格与保存的线性文本不一致。"
                    )
                pieces, offset = [], 0
                for row_index, raw in enumerate(raw_rows):
                    cleaned = clean_text(raw)
                    pieces.append(
                        Piece(
                            index,
                            section,
                            cleaned,
                            0,
                            len(cleaned.text),
                            section.heading,
                            row_index,
                            row_index + 1,
                            offset,
                        )
                    )
                    offset += len(raw) + 1
                if pieces and self.policy.table_header_rows > len(pieces):
                    raise APIError(
                        422, "table_header_count_invalid", "表头策略的行数多于实际表格行数。"
                    )
                header_count = self.policy.table_header_rows if pieces else 0
                if header_count:
                    notices.append(
                        ChunkNotice(
                            code="table_header_assumption",
                            section_index=index,
                            message=f"策略将前 {header_count} 行作为表头，这是基线假设，需核对。",
                        )
                    )
                if header_count == len(pieces):
                    pack(
                        [piece for piece in pieces if piece.text],
                        section.heading,
                        separator="\n",
                        table=True,
                    )
                    continue
                headers = tuple(piece for piece in pieces[:header_count] if piece.text)
                data_rows = [piece for piece in pieces[header_count:] if piece.text]
                if not data_rows:
                    pack(list(headers), section.heading, separator="\n", table=True)
                    continue
                # Keep whole rows where possible; split oversized rows with repeated headers.
                context = "\n\n".join(
                    part
                    for part in (
                        section.heading if self.policy.include_heading else None,
                        "\n".join(piece.text for piece in headers),
                    )
                    if part
                )
                budget = self.policy.max_chars - (len(context) + 2 if context else 0)
                batch, used = [], 0
                for row in data_rows:
                    if batch and used + 1 + len(row.text) > budget:
                        pack(batch, section.heading, "\n", headers, table=True)
                        batch, used = [], 0
                    if len(row.text) > budget:
                        notices.append(
                            ChunkNotice(
                                code="table_row_split",
                                message="超长表格行按字符边界拆分，每块保留表头与原行位置。",
                                section_index=index,
                            )
                        )
                        pack([row], section.heading, "\n", headers, table=True)
                    else:
                        batch.append(row)
                        used += len(row.text) + (1 if len(batch) > 1 else 0)
                pack(batch, section.heading, "\n", headers, table=True)
                continue
            cleaned = clean_text(section.text)
            if not cleaned.text:
                continue
            ranges = (
                markdown_ranges(cleaned.text, section.heading)
                if document_format == "markdown"
                else [(0, len(cleaned.text), section.heading)]
            )
            for start, end, heading in ranges:
                piece = Piece(index, section, cleaned, start, end, heading)
                if group and (group[0].heading, group[0].section.page_number) != (
                    heading,
                    section.page_number,
                ):
                    flush()
                group.append(piece)
        flush()
        if not chunks:
            raise APIError(422, "no_chunkable_text", "文档没有可分块的正文。")
        return chunks, notices
