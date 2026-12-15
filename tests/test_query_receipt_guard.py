"""Reject adapter receipt/configuration drift before collecting any query variant."""

from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.config import Settings
from app.embeddings.dashscope import make_profile
from app.errors import APIError
from app.generation.dashscope import GenerationProfile
from app.query_rewrite.models import QueryRewriteResult
from app.query_rewrite.prompt import prepare_rewrite_prompt
from app.receipts import GenerationReceipt
from app.retrieval.models import RetrievalRequest
from app.retrieval.service import RetrievalService


class Rewriter:
    def __init__(self, updates):
        self.updates = updates
        self.profile = GenerationProfile(
            deployment="dashscope.aliyuncs.com",
            prompt_version="query-rewrite-v1",
            max_output_tokens=512,
        )
        self.calls = 0

    def rewrite(self, question, request_id):
        self.calls += 1
        prompt = prepare_rewrite_prompt(question, self.profile.max_input_bytes)
        receipt = GenerationReceipt(
            model=self.profile.model,
            profile_sha256=self.profile.fingerprint,
            prompt_version=self.profile.prompt_version,
            prompt_sha256=prompt.sha256,
            input_bytes=prompt.input_bytes,
            max_input_bytes=self.profile.max_input_bytes,
            max_output_tokens=self.profile.max_output_tokens,
            model_requests=1,
            input_tokens=10,
            output_tokens=10,
            provider_request_id="fixture",
            model_call_id=uuid4(),
            finish_reason="stop",
        )
        return QueryRewriteResult((question,), receipt.model_copy(update=self.updates))


def service_and_request(updates):
    rewrite = Rewriter(updates)
    service = RetrievalService(
        SimpleNamespace(),
        SimpleNamespace(profile=make_profile("https://dashscope.aliyuncs.com", 1024)),
        Settings(_env_file=None),
        query_rewriter=rewrite,
    )
    service._preflight = lambda request: {}
    service._collect = lambda *args: pytest.fail("invalid receipt cannot collect candidates")
    request = RetrievalRequest(
        question="虚构问题",
        sources=[{"document_id": uuid4(), "chunk_set_id": uuid4(), "index_id": uuid4()}],
        rewrite_query=True,
    )
    return service, rewrite, request


@pytest.mark.parametrize(
    "updates",
    [
        {"model": "wrong-model"},
        {"finish_reason": "length"},
        {"prompt_sha256": "a" * 64},
        {"input_bytes": 1},
        {"max_input_bytes": 8192},
        {"max_output_tokens": 128},
        {"profile_sha256": "b" * 64},
        {"model_call_id": None},
    ],
)
def test_incompatible_rewrite_receipt_is_rejected_before_retrieval(updates):
    service, rewrite, request = service_and_request(updates)
    with pytest.raises(APIError) as exc:
        service.search(request)
    assert exc.value.code == "query_rewrite_result_invalid" and rewrite.calls == 1


def test_changed_initialized_profile_is_rejected_before_paid_rewrite():
    service, rewrite, request = service_and_request({})
    rewrite.profile = rewrite.profile.model_copy(update={"temperature": 0.8})
    with pytest.raises(APIError) as exc:
        service.search(request)
    assert exc.value.code == "query_rewrite_profile_changed" and rewrite.calls == 0
