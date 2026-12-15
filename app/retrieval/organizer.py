"""Deterministic merging, source-span overlap removal and whole-evidence packing."""

import hashlib
import json
import math
from dataclasses import dataclass, field

from app.documents.chunk_models import ChunkData
from app.errors import APIError
from app.retrieval.models import Evidence, EvidenceBundle, EvidenceSource, SelectionStats


@dataclass(frozen=True)
class Candidate:
    score: float
    chunk: ChunkData
    source: EvidenceSource
    score_details: dict = field(default_factory=dict)


def render_context(evidence: list[Evidence]) -> str:
    # Evidence text stays data. This serialization is not a prompt-injection defense by itself.
    return json.dumps(
        {
            "evidence": [
                {
                    "id": item.evidence_id,
                    "text": item.text,
                    "sources": [
                        {
                            "document_id": str(s.document_id),
                            "filename": s.filename,
                            "chunk_set_id": str(s.chunk_set_id),
                            "index_id": str(s.index_id),
                            "chunk_id": str(s.chunk_id),
                            "warning_codes": sorted(
                                {w.code for w in [*s.parsing_warnings, *s.chunk_warnings]}
                            ),
                        }
                        for s in item.sources
                    ],
                }
                for item in evidence
            ]
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def merged(intervals):
    result = []
    for start, end in sorted(intervals):
        if result and start <= result[-1][1]:
            result[-1] = (result[-1][0], max(end, result[-1][1]))
        else:
            result.append((start, end))
    return result


def spans(source: EvidenceSource):
    result = {}
    for citation in source.citations:
        if citation.role != "body":
            continue  # Repeated table headers must not erase distinct rows.
        key = (source.document_id, source.chunk_set_id, citation.section_index)
        result.setdefault(key, []).append((citation.start_char, citation.end_char))
    return {key: merged(values) for key, values in result.items()}


def covered_fraction(source: EvidenceSource, covered) -> float:
    total, shared = 0, 0
    for key, intervals in spans(source).items():
        for start, end in intervals:
            total += end - start
            shared += sum(max(0, min(end, b) - max(start, a)) for a, b in covered.get(key, []))
    return shared / total if total else 0.0


def organize(
    candidates: list[Candidate],
    *,
    top_k: int,
    max_chars: int,
    min_score: float | None,
    overlap_ratio: float,
) -> EvidenceBundle:
    stats = SelectionStats(raw_candidates=len(candidates))
    ordered = sorted(
        candidates,
        key=lambda c: (-c.score, str(c.source.document_id), c.chunk.ordinal, str(c.chunk.id)),
    )
    groups = {}
    for candidate in ordered:
        chunk = candidate.chunk
        if (
            not math.isfinite(candidate.score)
            or chunk.sha256 != hashlib.sha256(chunk.text.encode()).hexdigest()
        ):
            raise APIError(409, "retrieval_candidate_invalid", "候选文本摘要或得分无效。")
        if min_score is not None and candidate.score < min_score:
            stats.threshold_excluded += 1
            continue
        key = (chunk.sha256, chunk.text)
        if key in groups:
            groups[key].sources.append(candidate.source)
            groups[key].score_details.update(candidate.score_details)
            stats.exact_duplicates += 1
        else:
            groups[key] = Evidence(
                evidence_id="",
                score=candidate.score,
                text=chunk.text,
                text_sha256=chunk.sha256,
                sources=[candidate.source],
                score_details=dict(candidate.score_details),
            )

    selected, covered = [], {}
    for group in groups.values():
        if len(selected) >= top_k:
            stats.top_k_excluded += 1
            continue
        if all(covered_fraction(source, covered) >= overlap_ratio for source in group.sources):
            stats.overlap_excluded += 1
            continue
        group.evidence_id = f"E{len(selected) + 1}"
        if len(render_context([*selected, group])) > max_chars:
            stats.budget_excluded += 1
            continue
        selected.append(group)
        for source in group.sources:
            for key, intervals in spans(source).items():
                covered[key] = merged([*covered.get(key, []), *intervals])
    stats.selected = len(selected)
    context = render_context(selected)
    status = (
        "evidence"
        if selected
        else (
            "no_candidates"
            if not candidates
            else "below_threshold"
            if not groups
            else "context_budget_exhausted"
        )
    )
    return EvidenceBundle(
        status=status, evidence=selected, context=context, context_chars=len(context), stats=stats
    )
