"""Map exact quote ranges through normalized chunks to historical source ranges."""

import hashlib

from app.access.policy import AccessPolicy
from app.citations.models import QuoteAnchor, QuoteLocation
from app.errors import APIError
from app.retrieval.models import EvidenceSource


def normalized_positions(raw):
    """Each normalized code point maps to a raw start/end, including CRLF pairs."""
    text, positions, index = [], [], 0
    while index < len(raw):
        end = index + 2 if raw[index : index + 2] == "\r\n" else index + 1
        text.append("\n" if raw[index] == "\r" else raw[index])
        positions.append((index, end))
        index = end
    return "".join(text), positions


def anchor_quote(text, digest, sources, snapshots, start, end, evidence_id=None):
    if not 0 <= start < end <= len(text) or hashlib.sha256(text.encode()).hexdigest() != digest:
        raise APIError(409, "citation_changed", "引用范围或文本摘要不一致。")
    quote = text[start:end]
    locations = []
    for source in sources:
        key = (source.document_id, source.chunk_set_id)
        snapshot = snapshots[key]
        covered = set()
        base = f"/api/v1/documents/{source.document_id}"
        version = f"{base}/chunk-sets/{source.chunk_set_id}"
        readback = (
            f"{version}/indexes/{source.index_id}/citations/{source.chunk_id}"
            f"?start_char={start}&end_char={end}&text_sha256={digest}"
        )
        for cite in source.citations:
            if not 0 <= cite.chunk_start_char < cite.chunk_end_char <= len(text):
                raise APIError(409, "citation_source_invalid", "引用的块内范围无效。")
            left, right = max(start, cite.chunk_start_char), min(end, cite.chunk_end_char)
            if left >= right:
                continue
            if not 1 <= cite.section_index <= len(snapshot.sections):
                raise APIError(409, "citation_source_invalid", "引用的历史来源单元不存在。")
            original = snapshot.sections[cite.section_index - 1].text
            if not 0 <= cite.start_char < cite.end_char <= len(original):
                raise APIError(409, "citation_source_invalid", "引用的原文范围无效。")
            raw = original[cite.start_char : cite.end_char]
            normalized, positions = normalized_positions(raw)
            if normalized != text[cite.chunk_start_char : cite.chunk_end_char]:
                raise APIError(409, "citation_source_invalid", "引用文字与历史快照不符。")
            a, b = left - cite.chunk_start_char, right - cite.chunk_start_char
            raw_start = cite.start_char + positions[a][0]
            raw_end = cite.start_char + positions[b - 1][1]
            locations.append(
                QuoteLocation(
                    document_id=str(source.document_id),
                    chunk_set_id=str(source.chunk_set_id),
                    index_id=str(source.index_id),
                    chunk_id=str(source.chunk_id),
                    filename=source.filename,
                    section_index=cite.section_index,
                    start_char=raw_start,
                    end_char=raw_end,
                    text=original[raw_start:raw_end],
                    page_number=cite.page_number,
                    heading=cite.heading,
                    role=cite.role,
                    source_url=version + "/source",
                    original_url=base + "/original",
                    readback_url=readback,
                    warning_codes=sorted(
                        {w.code for w in [*source.parsing_warnings, *source.chunk_warnings]}
                    ),
                )
            )
            covered.update(range(left, right))
        # A quote cannot rely on generated heading/context text without a source mapping.
        if any(i not in covered and not text[i].isspace() for i in range(start, end)):
            raise APIError(409, "citation_source_invalid", "引用含有无法回到原文的文字。")
    if not locations:
        raise APIError(409, "citation_source_invalid", "引用缺少原文位置。")
    return QuoteAnchor(
        evidence_id=evidence_id,
        text=quote,
        text_sha256=hashlib.sha256(quote.encode()).hexdigest(),
        chunk_text_sha256=digest,
        chunk_start_char=start,
        chunk_end_char=end,
        locations=locations,
    )


class CitationService:
    def __init__(self, vectors):
        self.vectors = vectors

    def snapshots(self, evidence):
        result = {}
        for item in evidence:
            for source in item.sources:
                key = (source.document_id, source.chunk_set_id)
                if key not in result:
                    result[key] = self.vectors.chunks.source(*key)
        return result

    def read(self, document_id, chunk_set_id, index_id, chunk_id, start, end, digest):
        chunk = self.vectors.citation_chunk(document_id, chunk_set_id, index_id, chunk_id)
        with self.vectors.database.sessions() as session:
            from app.database import ChunkSetRow

            document = AccessPolicy(self.vectors.database).require_document(session, document_id)
            version = session.get(ChunkSetRow, chunk_set_id)
            source = EvidenceSource(
                document_id=document_id,
                chunk_set_id=chunk_set_id,
                index_id=index_id,
                chunk_id=chunk_id,
                ordinal=chunk.ordinal,
                filename=document.filename,
                citations=chunk.citations,
                parsing_warnings=version.parse_warnings,
                chunk_warnings=version.warnings,
            )
        if digest != chunk.sha256:
            raise APIError(409, "citation_changed", "引用指向的块摘要不一致。")
        snapshot = self.vectors.chunks.source(document_id, chunk_set_id)
        return anchor_quote(
            chunk.text, digest, [source], {(document_id, chunk_set_id): snapshot}, start, end
        )
