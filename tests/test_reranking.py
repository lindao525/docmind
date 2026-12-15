"""Non-billable wire tests for complete rankings and immutable source mapping."""

import json
from dataclasses import replace
from uuid import uuid4

import httpx2
import pytest
from pydantic import SecretStr, ValidationError
from test_retrieval_organizer import candidate, request

from app.config import Settings
from app.errors import APIError
from app.reranking.dashscope import DashScopeReranker
from app.reranking.models import RerankProfile, parse_results, prepare


def envelope(scores=(0.1, 0.9), usage=100):
    return {
        "request_id": "non-billable-fixture",
        "usage": {"total_tokens": usage},
        "output": {"results": [{"index": i, "relevance_score": s} for i, s in enumerate(scores)]},
    }


class BudgetDouble:
    records = []

    def __init__(self, *args):
        pass

    def reserve_rerank(self, profile, prepared):
        self.record = {"prepared": prepared, "profile": profile, "id": uuid4()}
        self.records.append(self.record)
        return self.record["id"]

    def finish_rerank(self, identifier, usage=None, **outcome):
        assert identifier == self.record["id"] and "outcome" not in self.record
        self.record.update(usage=usage, outcome=outcome)


@pytest.fixture
def factory(monkeypatch):
    BudgetDouble.records = []
    monkeypatch.setattr("app.reranking.dashscope.RerankBudget", BudgetDouble)

    def build(handler, **overrides):
        settings = Settings(
            _env_file=None,
            model_api_host="https://dashscope.aliyuncs.com",
            model_api_key=SecretStr("fixture-secret"),
            **overrides,
        )
        return DashScopeReranker(None, settings, httpx2.MockTransport(handler))

    return build


def test_one_call_deduplicates_text_preserves_aliases_and_uses_full_return_count(factory):
    seen = []

    def handler(req):
        body = json.loads(req.content)
        seen.append(body)
        assert req.url.path == "/api/v1/services/rerank/text-rerank/text-rerank"
        assert body["model"] == "qwen3-rerank" and body["parameters"]["top_n"] == 2
        assert body["parameters"]["return_documents"] is False
        return httpx2.Response(200, json=envelope())

    a, b, duplicate = (
        candidate("虚构制度A", 0.9),
        candidate("虚构制度B", 0.8),
        candidate("虚构制度A", 0.7, doc=2),
    )
    result, receipt = factory(handler).rerank("虚构问题", [a, b, duplicate], uuid4())
    assert len(seen) == 1 and receipt.document_count == 2 and receipt.candidate_count == 3
    assert result[0].chunk == b.chunk and {r.source.chunk_id for r in result} == {
        a.chunk.id,
        b.chunk.id,
        duplicate.chunk.id,
    }
    assert all(r.score_details[str(r.chunk.id)]["first_stage"] for r in result)
    assert BudgetDouble.records[0]["usage"] == 100
    assert "fixture-secret" not in str(BudgetDouble.records)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [{"index": 0, "relevance_score": 0.1}],
        [{"index": 0, "relevance_score": 0.1}, {"index": 0, "relevance_score": 0.2}],
        [{"index": True, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
        [{"index": 2, "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
        [{"index": 0, "relevance_score": float("nan")}, {"index": 1, "relevance_score": 0.2}],
        [{"index": 0, "relevance_score": True}, {"index": 1, "relevance_score": 0.2}],
        [{"index": 0, "relevance_score": -1}, {"index": 1, "relevance_score": 0.2}],
        [{"index": 0, "relevance_score": 1.01}, {"index": 1, "relevance_score": 0.2}],
        [{"index": "0", "relevance_score": 0.1}, {"index": 1, "relevance_score": 0.2}],
        None,
    ],
)
def test_invalid_permutation_or_score_is_rejected_but_valid_usage_settles(factory, bad):
    body = envelope()
    body["output"]["results"] = bad
    service = factory(lambda req: httpx2.Response(200, content=json.dumps(body).encode()))
    with pytest.raises(APIError, match="503") as exc:
        service.rerank("虚构问题", [candidate("甲"), candidate("乙")], uuid4())
    assert exc.value.code == "rerank_response_invalid"
    assert BudgetDouble.records[0]["usage"] == 100
    assert BudgetDouble.records[0]["outcome"]["output_valid"] is False


@pytest.mark.parametrize(
    "usage", [None, {}, [], {"total_tokens": True}, {"total_tokens": 0}, {"total_tokens": "100"}]
)
def test_missing_or_invalid_usage_retains_reservation(factory, usage):
    body = envelope()
    body["usage"] = usage
    with pytest.raises(APIError) as exc:
        factory(lambda r: httpx2.Response(200, json=body)).rerank(
            "问题", [candidate("甲"), candidate("乙")], uuid4()
        )
    assert exc.value.code == "rerank_usage_invalid" and BudgetDouble.records[0]["usage"] is None


@pytest.mark.parametrize(
    "status,body,code",
    [
        (400, {"code": "InvalidParameter.InputTooLong"}, "rerank_input_too_long"),
        (
            400,
            {
                "code": "InvalidParameter",
                "message": "query is invalid, it should not be larger than 50000: input.query",
            },
            "rerank_input_too_long",
        ),
        (400, {"message": "input length should be less than 4000 tokens"}, "rerank_input_too_long"),
        (400, {"code": "InvalidParameter"}, "rerank_input_rejected"),
        (401, {}, "rerank_authentication"),
        (403, {}, "rerank_permission"),
        (429, {}, "rerank_rate_limited"),
        (500, {}, "rerank_unavailable"),
    ],
)
def test_native_errors_are_explicit_no_silent_fallback_or_retry(factory, status, body, code):
    calls = []

    def handler(r):
        calls.append(r)
        return httpx2.Response(status, json=body)

    with pytest.raises(APIError) as exc:
        factory(handler).rerank("问题", [candidate("甲")], uuid4())
    assert exc.value.code == code and len(calls) == 1
    assert BudgetDouble.records[0]["usage"] is None


def test_transport_failure_is_not_retried(factory):
    calls = []

    def fail(r):
        calls.append(r)
        raise httpx2.ReadTimeout("private source must not escape")

    with pytest.raises(APIError) as exc:
        factory(fail).rerank("问题", [candidate("甲")], uuid4())
    assert exc.value.code == "rerank_transport" and len(calls) == 1


def test_invalid_json_does_not_escape_value_error(factory):
    with pytest.raises(APIError) as exc:
        factory(lambda r: httpx2.Response(200, content=b"not-json")).rerank(
            "问题", [candidate("甲")], uuid4()
        )
    assert exc.value.code == "rerank_response_invalid"


def test_empty_candidates_are_zero_calls(factory):
    def unexpected(r):
        pytest.fail("empty ranking cannot call a model")

    assert factory(unexpected).rerank("问题", [], uuid4()) == ([], None)
    assert BudgetDouble.records == []


def test_byte_budget_and_duplicate_identity_reject_before_reservation(factory):
    item = candidate("虚构" * 3000)
    service = factory(lambda r: pytest.fail("must not send"), rerank_max_input_bytes=4096)
    with pytest.raises(APIError) as exc:
        service.rerank("问题", [item], uuid4())
    assert exc.value.code == "rerank_input_budget" and not BudgetDouble.records
    with pytest.raises(APIError) as exc:
        prepare("问题", [item, item], service.profile)
    assert exc.value.code == "rerank_candidate_invalid"


def test_changed_digest_is_rejected_and_full_text_is_never_truncated():
    item = candidate("虚构原文")
    changed = replace(item, chunk=item.chunk.model_copy(update={"sha256": "a" * 64}))
    with pytest.raises(APIError):
        prepare("问题", [changed], RerankProfile(deployment="fixture"))
    prepared = prepare("问题", [item], RerankProfile(deployment="fixture"))
    assert json.loads(prepared.body)["input"]["documents"] == [item.chunk.text]


def test_cosine_threshold_is_not_reinterpreted_as_rerank_probability():
    with pytest.raises(ValidationError):
        request(rerank=True, min_score=0.5)
    with pytest.raises(ValidationError):
        request(rerank="true")


def test_ranking_profile_fingerprint_binds_instruction_and_input_policy():
    profile = RerankProfile(deployment="fixture")
    assert (
        profile.fingerprint != profile.model_copy(update={"instruction": "different"}).fingerprint
    )
    assert profile.fingerprint != profile.model_copy(update={"max_input_bytes": 8192}).fingerprint


def test_unordered_valid_indices_map_by_index_not_response_position():
    scores = parse_results(
        {
            "output": {
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.1},
                ]
            }
        },
        2,
    )
    assert scores == {0: 0.1, 1: 0.9}
