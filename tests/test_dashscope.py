"""Native wire contract and safe failures; these are mocked HTTP, not live model tests."""

import json
from uuid import uuid4

import httpx2
import pytest

from app.embeddings.contracts import EmbeddingError
from app.embeddings.dashscope import DashScopeEmbedding


class BudgetDouble:
    def __init__(self):
        self.reserved = []
        self.finished = []

    def reserve(self, profile, tokens, operation):
        identifier = uuid4()
        self.reserved.append((identifier, tokens, operation))
        return identifier

    def finish(self, identifier, tokens, *, settle):
        self.finished.append((identifier, tokens, settle))


def adapter(handler):
    budget = BudgetDouble()
    provider = DashScopeEmbedding(
        "https://docmind-fixture.cn-beijing.maas.aliyuncs.com",
        "test-secret-never-print",
        budget,
        transport=httpx2.MockTransport(handler),
    )
    return provider, budget


def test_native_parameters_and_indexed_vectors_without_remote_tokenization():
    requests = []

    def handle(request):
        body = json.loads(request.content)
        requests.append((request.url.path, body))
        assert request.headers["authorization"] == "Bearer test-secret-never-print"
        return httpx2.Response(
            200,
            json={
                "usage": {"total_tokens": 6},
                "output": {
                    "embeddings": [
                        {"text_index": 1, "embedding": [2.0] * 1024},
                        {"text_index": 0, "embedding": [1.0] * 1024},
                    ]
                },
            },
        )

    provider, budget = adapter(handle)
    try:
        batch = provider.embed(("abc", "def"), "document")
        assert [item.index for item in batch.vectors] == [1, 0]
        assert len(requests) == 1
        assert requests[0][0] == "/api/v1/services/embeddings/text-embedding/text-embedding"
        assert requests[0][1]["parameters"] == {
            "text_type": "document",
            "dimension": 1024,
            "output_type": "dense",
        }
        assert [(tokens, op) for _, tokens, op in budget.reserved] == [
            (16384, "embedding"),
        ]
        assert [(tokens, settle) for _, tokens, settle in budget.finished] == [
            (6, True),
        ]
    finally:
        provider.close()


@pytest.mark.parametrize("status", [301, 400, 401, 403, 404, 429, 500])
def test_failure_is_not_retried_or_echoed_and_reservation_is_retained(status):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx2.Response(
            status,
            json={"message": "test-secret-never-print and private source text"},
            headers={"Location": "https://other.invalid/steal"},
        )

    provider, budget = adapter(handle)
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(("private source text",), "document")
        assert "private source text" not in str(error.value)
        assert "test-secret-never-print" not in str(error.value)
        assert len(calls) == 1
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


@pytest.mark.parametrize(
    "body",
    [
        {"usage": {"total_tokens": True}, "output": {"embeddings": []}},
        {"usage": {"total_tokens": 8193}, "output": {"embeddings": []}},
        {"usage": {"total_tokens": 1}, "output": {"embeddings": []}},
        {"usage": {}, "output": {}},
    ],
)
def test_malformed_embeddings_cannot_release_the_reservation(body):
    provider, budget = adapter(lambda request: httpx2.Response(200, json=body))
    try:
        with pytest.raises(EmbeddingError):
            provider.embed(("a",), "document")
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


def test_timeout_keeps_uncertain_budget_without_retry():
    def handle(request):
        raise httpx2.ReadTimeout("private source text", request=request)

    provider, budget = adapter(handle)
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(("private source text",), "document")
        assert error.value.code == "provider_transport"
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


def test_response_limit_is_enforced():
    provider, budget = adapter(
        lambda request: httpx2.Response(200, content=b" " * (3 * 1024**2 + 1))
    )
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(("a",), "document")
        assert error.value.code == "provider_response_size"
        assert budget.finished[0][1:] == (None, False)
    finally:
        provider.close()


@pytest.mark.parametrize(
    "host",
    [
        "http://dashscope.aliyuncs.com",
        "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "https://docmind.ap-southeast-1.maas.aliyuncs.com",
        "https://dashscope.aliyuncs.com.evil.invalid",
        "https://user:password@dashscope.aliyuncs.com",
    ],
)
def test_wrong_region_or_credential_destination_is_rejected_before_network(host):
    with pytest.raises(EmbeddingError) as error:
        DashScopeEmbedding(host, "test-secret-never-print", BudgetDouble())
    assert error.value.code == "invalid_api_host"


@pytest.mark.parametrize(
    "body",
    [
        {"code": "InvalidParameter", "message": "Range of input length should be [1, 8192]"},
        {
            "code": "InternalError.Algo.InvalidParameter",
            "message": "Range of input length should be [1,8192] private source text",
        },
        {"code": "InvalidParameter.InputTooLong", "message": "private source text"},
        {
            "code": "InvalidParameter",
            "message": "<400> InternalError.Algo.InvalidParameter: "
            "Range of input length should be [1, 33000]",
        },
    ],
)
def test_official_overlength_errors_are_actionable_without_echoing_text(body):
    provider, budget = adapter(lambda request: httpx2.Response(400, json=body))
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(("private source text",), "document")
        assert error.value.code == "input_too_long"
        assert error.value.context["max_input_tokens"] == "8192"
        assert error.value.context["action"] == "rebuild_chunk_set"
        if "33000" in body["message"]:
            assert error.value.context["provider_input_length_upper"] == "33000"
        assert "private source text" not in str(error.value)
        assert budget.finished[0][1:] == (None, False)
        assert len(budget.reserved) == 1
    finally:
        provider.close()


@pytest.mark.parametrize(
    "body",
    [
        {"code": "InvalidParameter", "message": "Model not supported"},
        {"code": "InvalidParameter", "message": "Range of max_tokens should be [1,8192]"},
        ["invalid structure"],
    ],
)
def test_unrelated_400_is_not_reported_as_overlength(body):
    provider, _ = adapter(lambda request: httpx2.Response(400, json=body))
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(("a",), "document")
        assert error.value.code == "provider_input_rejected"
    finally:
        provider.close()


@pytest.mark.parametrize("texts", [tuple("a" for _ in range(11)), ("",), (" \n",)])
def test_invalid_native_batch_never_reserves_or_sends(texts):
    requests = []
    provider, budget = adapter(lambda request: requests.append(request))
    try:
        with pytest.raises(EmbeddingError) as error:
            provider.embed(texts, "document")
        assert error.value.code == "invalid_batch"
        assert requests == [] and budget.reserved == []
    finally:
        provider.close()
