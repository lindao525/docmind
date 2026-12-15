"""Boundary and failure tests using an explicitly non-semantic provider double."""

from dataclasses import replace

import pytest
from pydantic import ValidationError

from app.embeddings.contracts import (
    BatchLimits,
    EmbeddingError,
    EmbeddingInput,
    EmbeddingProfile,
    IndexedVector,
    ProviderBatch,
)
from app.embeddings.service import EmbeddingService


class ProviderDouble:
    def __init__(self):
        self.profile = EmbeddingProfile(
            provider="test-double",
            deployment="no-network",
            model="not-a-semantic-model",
            revision="fixture-v1",
            dimensions=2,
            tokenizer="provider-managed-test-fixture",
            input_policy="identity-document-query-prefix-v1",
        )
        self.calls = []
        self.transform = lambda batch: batch
        self.fail_on_call = None

    def embed(self, texts, purpose):
        self.calls.append((texts, purpose))
        if len(self.calls) == self.fail_on_call:
            raise EmbeddingError("provider_unavailable", "模型服务暂时不可用。")
        return self.transform(
            ProviderBatch(
                # Deliberately reverse the wire order to expose accidental zip pairing.
                vectors=tuple(
                    IndexedVector(index, (float(len(text)), 1.0))
                    for index, text in reversed(list(enumerate(texts)))
                ),
                # Fixture usage only, deliberately unrelated to any production tokenizer.
                input_tokens=sum(len(text) + (purpose == "query") for text in texts),
            )
        )


def service(**limits):
    provider = ProviderDouble()
    policy = dict(max_items=2, max_input_tokens=8)
    policy.update(limits)
    return provider, EmbeddingService(provider, BatchLimits(**policy))


def inputs(*texts):
    return [EmbeddingInput(str(index), text) for index, text in enumerate(texts)]


def test_batches_preserve_ids_and_text_when_provider_order_differs():
    provider, engine = service()
    original = inputs("abcd", "xy", "三四五", "六七", "last")
    result = engine.run(original, "document")
    assert [item.key for item in result.items] == [item.key for item in original]
    assert [item.vector for item in result.items] == [
        (float(len(item.text)), 1.0) for item in original
    ]
    assert [call[0] for call in provider.calls] == [("abcd", "xy"), ("三四五", "六七"), ("last",)]
    assert result.request_count == 3
    assert result.reported_input_tokens == 15
    assert result.reserved_token_upper_bound == 40
    assert len({item.text_sha256 for item in result.items}) == 5
    assert original[0].text == "abcd"


def test_grouping_uses_item_count_and_usage_comes_from_provider():
    provider, engine = service()
    result = engine.run(inputs("abcd", "efgh", "ij"), "query")
    assert [call[0] for call in provider.calls] == [("abcd", "efgh"), ("ij",)]
    assert all(purpose == "query" for _, purpose in provider.calls)
    assert result.reported_input_tokens == 13


@pytest.mark.parametrize(
    ("items", "code"),
    [
        ([], "input_count"),
        (inputs("ok", " \n"), "empty_input"),
        ([EmbeddingInput("", "ok")], "empty_input"),
        ([EmbeddingInput("same", "a"), EmbeddingInput("same", "b")], "duplicate_key"),
    ],
)
def test_whole_job_is_preflighted_before_any_provider_call(items, code):
    provider, engine = service()
    with pytest.raises(EmbeddingError) as error:
        engine.run(items, "document")
    assert error.value.code == code
    assert provider.calls == []


@pytest.mark.parametrize("limits", [dict(max_job_items=1), dict(max_job_chars=2)])
def test_job_resource_limits_prevent_calls(limits):
    provider, engine = service(**limits)
    with pytest.raises(EmbeddingError):
        engine.run(inputs("ab", "cd"), "document")
    assert provider.calls == []


@pytest.mark.parametrize(
    "vectors",
    [
        (),
        (IndexedVector(0, (1.0, 1.0)),),
        (IndexedVector(0, (1.0, 1.0)), IndexedVector(0, (2.0, 1.0))),
        (IndexedVector(-1, (1.0, 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (1.0, 1.0)), IndexedVector(2, (2.0, 1.0))),
        (IndexedVector(True, (1.0, 1.0)), IndexedVector(0, (2.0, 1.0))),
        (IndexedVector(0, (1.0,)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (float("nan"), 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (float("inf"), 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (True, 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, ("1", 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (10**400, 1.0)), IndexedVector(1, (2.0, 1.0))),
        (IndexedVector(0, (0.0, 0.0)), IndexedVector(1, (2.0, 1.0))),
    ],
)
def test_invalid_remote_vectors_never_produce_success(vectors):
    provider, engine = service()
    provider.transform = lambda batch: replace(batch, vectors=vectors)
    with pytest.raises(EmbeddingError) as error:
        engine.run(inputs("a", "b"), "document")
    assert error.value.code == "invalid_vectors"
    assert "not-a-semantic-model" not in str(error.value)


@pytest.mark.parametrize("usage", [-1, True, 1.5])
def test_invalid_usage_is_rejected(usage):
    provider, engine = service()
    provider.transform = lambda batch: replace(batch, input_tokens=usage)
    with pytest.raises(EmbeddingError, match="用量"):
        engine.run(inputs("a"), "document")


def test_later_batch_failure_returns_no_partial_success_and_does_not_retry():
    provider, engine = service(max_items=1)
    provider.fail_on_call = 2
    with pytest.raises(EmbeddingError) as error:
        engine.run(inputs("a", "b", "c"), "document")
    assert error.value.code == "provider_unavailable"
    assert len(provider.calls) == 2


def test_grouping_cannot_exceed_the_approved_ten_item_limit():
    with pytest.raises(ValidationError):
        BatchLimits(max_items=11, max_input_tokens=8192)


def test_model_configuration_change_during_request_cannot_publish_a_mixed_result():
    provider, engine = service()

    def change_model(batch):
        provider.profile = provider.profile.model_copy(update={"revision": "changed-v2"})
        return batch

    provider.transform = change_model
    with pytest.raises(EmbeddingError) as error:
        engine.run(inputs("a", "b", "c"), "document")
    assert error.value.code == "profile_changed"
    assert len(provider.calls) == 1


def test_profile_changes_invalidate_space_identity():
    provider, _ = service()
    profile = provider.profile
    for update in [
        dict(model="another"),
        dict(dimensions=3),
        dict(revision="fixture-v2"),
        dict(input_policy="other-prefix"),
        dict(deployment="another-region"),
        dict(tokenizer="other-tokenizer"),
    ]:
        assert profile.model_copy(update=update).fingerprint != profile.fingerprint
    assert EmbeddingProfile(**dict(reversed(list(profile.model_dump().items())))).fingerprint == (
        profile.fingerprint
    )


def test_reported_usage_above_batch_upper_bound_prevents_success():
    provider, engine = service()
    provider.transform = lambda batch: replace(batch, input_tokens=1000)
    with pytest.raises(EmbeddingError) as error:
        engine.run(inputs("abc"), "document")
    assert error.value.code == "invalid_usage"


def test_long_character_input_is_not_misclassified_as_token_length():
    provider, engine = service()
    provider.transform = lambda batch: replace(batch, input_tokens=4)
    long_text = "a" * 20000
    result = engine.run(inputs(long_text), "document")
    assert provider.calls == [((long_text,), "document")]
    assert result.reported_input_tokens == 4
    assert len(result.items) == 1


def test_provider_length_rejection_identifies_batch_without_partial_success_or_retry():
    provider, engine = service(max_items=1)

    def reject_long(batch):
        if len(provider.calls) == 2:
            raise EmbeddingError(
                "input_too_long", "输入超出模型限制。", {"max_input_tokens": "8192"}
            )
        return batch

    provider.transform = reject_long
    with pytest.raises(EmbeddingError) as error:
        engine.run(inputs("a", "long", "c"), "document")
    assert error.value.code == "input_too_long"
    assert error.value.context == {
        "max_input_tokens": "8192",
        "batch_start_item": "2",
        "batch_end_item": "2",
        "completed_batches": "1",
    }
    assert len(provider.calls) == 2
