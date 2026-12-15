"""A rewrite result is auxiliary retrieval data, never answer evidence."""

from dataclasses import dataclass

from app.generation.models import GenerationReceipt


@dataclass(frozen=True)
class QueryRewriteResult:
    # First entry is always the exact input; subsequent entries are model paraphrases.
    queries: tuple[str, ...]
    receipt: GenerationReceipt
