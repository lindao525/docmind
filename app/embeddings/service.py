"""Preflight the complete job and validate each response before returning a result."""

import hashlib
import math
from collections.abc import Sequence

from app.embeddings.contracts import (
    BatchLimits,
    EmbeddedItem,
    EmbeddingError,
    EmbeddingInput,
    EmbeddingProvider,
    EmbeddingResult,
    ProviderBatch,
    Purpose,
)


class EmbeddingService:
    def __init__(self, provider: EmbeddingProvider, limits: BatchLimits) -> None:
        self.provider = provider
        self.profile = provider.profile
        self.limits = limits

    def run(self, inputs: Sequence[EmbeddingInput], purpose: Purpose) -> EmbeddingResult:
        self._check_profile()
        if purpose not in ("document", "query"):
            raise EmbeddingError("invalid_purpose", "向量化用途无效。")
        items = tuple(inputs)
        if not items or len(items) > self.limits.max_job_items:
            raise EmbeddingError("input_count", "输入数量为空或超出任务上限。")
        if sum(len(item.text) for item in items) > self.limits.max_job_chars:
            raise EmbeddingError("input_budget", "输入字符总量超出任务预算。")
        if any(not item.key.strip() or not item.text.strip() for item in items):
            raise EmbeddingError("empty_input", "输入标识或文本为空。")
        if len({item.key for item in items}) != len(items):
            raise EmbeddingError("duplicate_key", "任务中出现重复输入标识。")

        # Character budgets bound local resources, not model tokens. The provider
        # enforces its token limit; never truncate or require a separate /tokenizer call.
        ranges = [
            (start, min(start + self.limits.max_items, len(items)))
            for start in range(0, len(items), self.limits.max_items)
        ]

        output: list[EmbeddedItem] = []
        reported_tokens = 0
        for start, end in ranges:
            self._check_profile()
            try:
                batch = self.provider.embed(tuple(item.text for item in items[start:end]), purpose)
            except EmbeddingError as exc:
                context = dict(exc.context or {})
                context.update(
                    batch_start_item=str(start + 1),
                    batch_end_item=str(end),
                    completed_batches=str(len(output) // self.limits.max_items),
                )
                raise EmbeddingError(exc.code, str(exc), context) from exc
            self._check_profile()
            vectors = validate_response(batch, end - start, self.profile.dimensions)
            if batch.input_tokens > (end - start) * self.limits.max_input_tokens:
                raise EmbeddingError("invalid_usage", "供应商报告用量超出当前批次的官方输入上限。")
            reported_tokens += batch.input_tokens
            for item, vector in zip(items[start:end], vectors, strict=True):
                output.append(
                    EmbeddedItem(
                        key=item.key,
                        text_sha256=hashlib.sha256(item.text.encode("utf-8")).hexdigest(),
                        vector=vector,
                    )
                )
        return EmbeddingResult(
            profile_fingerprint=self.profile.fingerprint,
            purpose=purpose,
            items=tuple(output),
            reserved_token_upper_bound=len(items) * self.limits.max_input_tokens,
            reported_input_tokens=reported_tokens,
            request_count=len(ranges),
        )

    def _check_profile(self) -> None:
        if self.provider.profile != self.profile:
            raise EmbeddingError("profile_changed", "任务执行期间模型配置发生变化。")


def validate_response(
    batch: ProviderBatch, expected: int, dimensions: int
) -> tuple[tuple[float, ...], ...]:
    """Provider index is relative to a batch; never trust list order or zip truncation."""
    if type(batch.input_tokens) is not int or batch.input_tokens < 0:
        raise EmbeddingError("invalid_usage", "模型服务返回的用量无效。")
    if len(batch.vectors) != expected:
        raise EmbeddingError("invalid_vectors", "模型服务返回的向量数量不符。")
    ordered: list[tuple[float, ...] | None] = [None] * expected
    for item in batch.vectors:
        if (
            type(item.index) is not int
            or not 0 <= item.index < expected
            or ordered[item.index] is not None
        ):
            raise EmbeddingError("invalid_vectors", "模型服务返回的向量索引无效。")
        if len(item.values) != dimensions:
            raise EmbeddingError("invalid_vectors", "模型服务返回的向量维度不符。")
        if any(type(value) not in (int, float) for value in item.values):
            raise EmbeddingError("invalid_vectors", "模型服务返回的向量包含无效数值。")
        try:
            converted = tuple(float(value) for value in item.values)
        except (ValueError, OverflowError) as exc:
            raise EmbeddingError("invalid_vectors", "模型服务返回的数值超出支持范围。") from exc
        if not all(math.isfinite(value) for value in converted):
            raise EmbeddingError("invalid_vectors", "模型服务返回的向量包含无效数值。")
        if not any(value != 0 for value in converted):
            raise EmbeddingError("invalid_vectors", "模型服务返回了无法用于余弦相似度的零向量。")
        ordered[item.index] = converted
    if any(vector is None for vector in ordered):
        raise EmbeddingError("invalid_vectors", "模型服务返回的向量索引不完整。")
    return tuple(vector for vector in ordered if vector is not None)
