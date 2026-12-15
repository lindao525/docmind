"""Rank-only fusion: never add BM25 to cosine scores."""

from dataclasses import replace


def identity(candidate):
    return str(candidate.source.index_id), str(candidate.chunk.id)


def ranked(candidates):
    return sorted(
        candidates,
        key=lambda c: (-c.score, str(c.source.document_id), c.chunk.ordinal, str(c.chunk.id)),
    )


def fuse(dense, keyword, constant=60):
    if type(constant) is not int or constant < 1:
        raise ValueError("RRF constant must be positive")
    items, details = {}, {}
    for name, candidates in (("dense", dense), ("keyword", keyword)):
        seen = set()
        for rank, candidate in enumerate(ranked(candidates), 1):
            key = identity(candidate)
            if key in seen:
                raise ValueError("A branch cannot return a duplicate source chunk")
            seen.add(key)
            if key in items and items[key].chunk.model_dump() != candidate.chunk.model_dump():
                raise ValueError("Branches disagree on the immutable source chunk")
            items[key] = candidate
            details.setdefault(key, {})[name] = {"rank": rank, "score": candidate.score}
    result = []
    for key, candidate in items.items():
        score = sum(1 / (constant + d["rank"]) for d in details[key].values())
        result.append(
            replace(candidate, score=score, score_details={str(candidate.chunk.id): details[key]})
        )
    return ranked(result)


def fuse_queries(variants, constant=60):
    """Fuse query-specific ranks while retaining their branch-level provenance."""
    if type(constant) is not int or constant < 1 or not 2 <= len(variants) <= 3:
        raise ValueError("Multi-query fusion requires two or three bounded variants")
    items, details = {}, {}
    for number, candidates in enumerate(variants):
        seen = set()
        for rank, candidate in enumerate(ranked(candidates), 1):
            key = identity(candidate)
            if key in seen:
                raise ValueError("Duplicate source in query variant")
            seen.add(key)
            if key in items and (
                items[key].chunk != candidate.chunk or items[key].source != candidate.source
            ):
                raise ValueError("Query variants disagree on source content")
            items.setdefault(key, candidate)
            details.setdefault(key, {})[f"Q{number}"] = {
                "rank": rank,
                "score": candidate.score,
                "branches": candidate.score_details.get(str(candidate.chunk.id), {}),
            }
    return ranked(
        [
            replace(
                item,
                score=sum(1 / (constant + d["rank"]) for d in details[key].values()),
                score_details={str(item.chunk.id): {"query_fusion": details[key]}},
            )
            for key, item in items.items()
        ]
    )
