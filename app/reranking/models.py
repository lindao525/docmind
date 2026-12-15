"""Versioned ranking input and public usage receipt."""

import hashlib
import json
import math
from dataclasses import dataclass
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.errors import APIError

INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query."
PRICE_VERSION = "beijing-qwen3-rerank-2026-10-24"


class RerankProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    model: str = "qwen3-rerank"
    deployment: str
    protocol: str = "dashscope-native-rerank-v1"
    revision: str = "local-policy-2026-10-24-v1"
    instruction: str = INSTRUCTION
    max_input_bytes: int = 512000
    price_version: str = PRICE_VERSION

    @property
    def fingerprint(self):
        return digest(self.model_dump())


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


class RerankReceipt(BaseModel):
    model: str
    profile_sha256: str
    input_sha256: str
    input_bytes: int
    candidate_count: int
    document_count: int
    model_requests: int = 1
    input_tokens: int
    provider_request_id: str
    model_call_id: UUID


@dataclass(frozen=True)
class PreparedRerank:
    body: bytes
    texts: tuple[str, ...]
    input_positions: tuple[int, ...]
    manifest: tuple[dict, ...]
    fingerprint: str

    @property
    def reserved_tokens(self):
        # Monetary upper envelope from per-query/per-document API limits.
        # This is not an estimate or an exact tokenizer count of the text.
        return len(self.texts) * 8000


def prepare(question, candidates, profile):
    if not isinstance(question, str) or not question.strip() or not candidates:
        raise APIError(422, "rerank_input_invalid", "重排序需要问题和非空候选集。")
    texts, positions, manifest, seen = {}, [], [], set()
    for candidate in candidates:
        identity = (str(candidate.source.index_id), str(candidate.chunk.id))
        chunk = candidate.chunk
        if (
            identity in seen
            or not chunk.text.strip()
            or chunk.sha256 != hashlib.sha256(chunk.text.encode()).hexdigest()
            or not math.isfinite(candidate.score)
        ):
            raise APIError(409, "rerank_candidate_invalid", "重排序候选重复或正文摘要无效。")
        seen.add(identity)
        position = texts.setdefault(chunk.text, len(texts))
        positions.append(position)
        manifest.append(
            {
                "index_id": identity[0],
                "chunk_id": identity[1],
                "text_sha256": chunk.sha256,
                "input_index": position,
            }
        )
    if len(texts) > 500:
        raise APIError(422, "rerank_document_limit", "重排序单次最多接受500份候选文本。")
    body = json.dumps(
        {
            "model": profile.model,
            "input": {"query": question, "documents": list(texts)},
            "parameters": {
                "top_n": len(texts),
                "return_documents": False,
                "instruct": profile.instruction,
            },
        },
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode()
    if len(body) > profile.max_input_bytes:
        raise APIError(
            422, "rerank_input_budget", "重排序请求超过本机字节预算，请调整分块或候选范围。"
        )
    return PreparedRerank(
        body,
        tuple(texts),
        tuple(positions),
        tuple(manifest),
        digest(
            {
                "profile": profile.fingerprint,
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "manifest": manifest,
            }
        ),
    )


def parse_results(body, count):
    try:
        rows = body["output"]["results"]
        if not isinstance(rows, list) or len(rows) != count:
            raise ValueError("incomplete permutation")
        scores = {}
        for row in rows:
            index, score = row["index"], row["relevance_score"]
            if (
                type(index) is not int
                or not 0 <= index < count
                or index in scores
                or type(score) not in (float, int)
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("invalid ranking")
            scores[index] = float(score)
        return scores
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise APIError(
            503, "rerank_response_invalid", "重排序结果缺失、重复或分数无效，未采用部分结果。"
        ) from exc
