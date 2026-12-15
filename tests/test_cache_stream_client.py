"""Cached stream receipts never claim historical calls were charged again."""

import json
from uuid import uuid4

import pytest
from test_answer_cache_engine import engine as engine
from test_answer_cache_engine import fill

from scripts import stream_answer as cli


def consume(result):
    request_id = str(result["request_id"])
    state = cli.AnswerStream()
    for sequence, event, payload in [
        (1, "accepted", {"draft_enabled": False}),
        (2, "final", {"result": result}),
        (3, "done", {"outcome": "final"}),
    ]:
        state.consume(
            cli.Frame(
                event,
                str(sequence),
                json.dumps(
                    {
                        "schema_version": "1",
                        "request_id": request_id,
                        "sequence": sequence,
                        **payload,
                    }
                ),
            )
        )
    state.finish()
    return state


def hit(engine):
    origin, _, snapshot, _ = fill(engine)
    with engine.begin(snapshot, uuid4()) as session:
        return origin, session.hit_response.model_dump(mode="json")


def test_cli_accepts_valid_cache_hit_with_separate_original_receipts(engine):
    origin, result = hit(engine)
    state = consume(result)
    assert state.result.generation is None
    assert state.result.cache.provenance.origin_request_id == origin.request_id


@pytest.mark.parametrize(
    "change",
    [
        "current_generation",
        "current_verification",
        "missing_provenance",
        "new_model_calls",
        "retrieval_calls",
        "same_request",
        "missing_claims",
        "missing_historical_call_id",
    ],
)
def test_cli_rejects_cache_usage_or_receipt_contradictions(engine, change):
    origin, result = hit(engine)
    if change == "current_generation":
        result["generation"] = origin.generation.model_dump(mode="json")
    elif change == "current_verification":
        result["verification"] = origin.verification.model_dump(mode="json")
    elif change == "missing_provenance":
        result["cache"]["provenance"] = None
    elif change == "new_model_calls":
        result["cache"]["new_model_requests"] = 1
    elif change == "retrieval_calls":
        result["retrieval"]["model_requests"] = 1
    elif change == "same_request":
        result["cache"]["provenance"]["origin_request_id"] = result["request_id"]
    elif change == "missing_claims":
        result["claims"] = []
    elif change == "missing_historical_call_id":
        result["cache"]["provenance"]["verification"]["model_call_id"] = None
    with pytest.raises(cli.ClientError, match="缓存命中"):
        consume(result)
