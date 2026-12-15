"""Project immutable source labels onto arbitrary chunk policies without model calls."""

from app.evaluation.dataset import DatasetError, sha256


def align_evidence(release, case, chunks_by_document):
    if not set(chunks_by_document) <= set(case.requested_documents):
        raise DatasetError("Chunk binding includes documents outside case scope")
    result = {}
    for label in case.evidence:
        text = release.sections[label.document_key][label.section_index - 1]
        required = {i for i in range(label.start_char, label.end_char) if not text[i].isspace()}
        covered, hits, seen = set(), [], set()
        for chunk in chunks_by_document.get(label.document_key, ()):
            if chunk.id in seen or sha256(chunk.text.encode()) != chunk.sha256:
                raise DatasetError("Chunk ID is duplicated or text digest changed")
            seen.add(chunk.id)
            ranges = []
            for cite in chunk.citations:
                if not 1 <= cite.section_index <= len(release.sections[label.document_key]):
                    raise DatasetError("Chunk source section is invalid")
                original = release.sections[label.document_key][cite.section_index - 1]
                if not 0 <= cite.start_char < cite.end_char <= len(
                    original
                ) or not 0 <= cite.chunk_start_char < cite.chunk_end_char <= len(chunk.text):
                    raise DatasetError("Chunk citation range is invalid")
                normalized = (
                    original[cite.start_char : cite.end_char]
                    .replace("\r\n", "\n")
                    .replace("\r", "\n")
                )
                if normalized != chunk.text[cite.chunk_start_char : cite.chunk_end_char]:
                    raise DatasetError("Chunk citation does not match release source")
                if cite.section_index != label.section_index:
                    continue
                left, right = (
                    max(label.start_char, cite.start_char),
                    min(label.end_char, cite.end_char),
                )
                if left < right:
                    covered.update(range(left, right))
                    ranges.append([left, right])
            if ranges:
                hits.append({"chunk_id": str(chunk.id), "source_ranges": ranges})
        result[label.evidence_id] = {
            "document_key": label.document_key,
            "fully_covered": required <= covered,
            "required_non_whitespace_chars": len(required),
            "covered_non_whitespace_chars": len(required & covered),
            "chunks": hits,
        }
    return result
