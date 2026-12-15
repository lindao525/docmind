"""Actual PostgreSQL/S3/Qdrant and ledger, explicit non-billable HTTP/model doubles."""

import json
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from test_generation import bundle, envelope
from test_retrieval_integration import QueryDouble, prepare
from test_vector_storage import environment as environment
from test_vector_storage import vector_client as vector_client
from test_vector_storage import vectors as vectors

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError
from app.embeddings.dashscope import make_profile
from app.generation.budget import GenerationBudget, generation_cost
from app.generation.dashscope import DashScopeGenerator, GenerationProfile
from app.generation.prompt import prepare_prompt
from app.generation.service import AnswerService
from app.main import create_app
from app.retrieval.service import RetrievalService


@pytest.mark.parametrize("mode", ["success", "invalid_citation", "timeout", "empty", "scope"])
def test_http_answer_pipeline_and_durable_receipts(environment, vectors, vector_client, mode):
    source, profile, items = prepare(vector_client, vectors)
    query = QueryDouble(profile, items[0].vector)
    retrieval = RetrievalService(vectors, query, environment.settings)
    calls = []

    def handler(request):
        calls.append(request)
        if mode == "timeout":
            raise httpx2.ReadTimeout("private source", request=request)
        messages = json.loads(request.content)["input"]["messages"]
        if "核对员" in messages[0]["content"]:
            return httpx2.Response(
                200,
                json=envelope(
                    json.dumps(
                        {
                            "evidence_sufficient": True,
                            "conflict": False,
                            "claims": [{"claim_id": "C1", "supported": True}],
                        }
                    )
                ),
            )
        quote = json.loads(messages[1]["content"])["evidence"][0]["text"]
        body = envelope(
            json.dumps(
                {
                    "status": "answered",
                    "answer": quote + "[E1]",
                    "citations": ["E1"],
                    "claims": [
                        {
                            "claim_id": "C1",
                            "text": quote,
                            "supports": [{"evidence_id": "E1", "quote": quote}],
                        }
                    ],
                }
            )
        )
        if mode == "invalid_citation":
            body["output"]["choices"][0]["message"]["content"] = (
                '{"status":"answered","answer":"资料[E99]","citations":["E99"]}'
            )
        return httpx2.Response(200, json=body)

    generator = DashScopeGenerator(
        vectors.database, environment.settings, httpx2.MockTransport(handler)
    )
    answers = AnswerService(retrieval, generator, environment.settings)
    payload = {"question": "材料说明？", "sources": [source]}
    if mode == "empty":
        payload["max_context_chars"] = 128
    if mode == "scope":
        payload["sources"] = [source | {"document_id": str(uuid4())}]
    with TestClient(
        create_app(
            environment.settings,
            document_storage=environment.service,
            vector_storage=vectors,
            retrieval_service=retrieval,
            answer_service=answers,
        )
    ) as client:
        response = client.post("/api/v1/answers", json=payload)
    body = response.json()
    if mode in ("success", "empty"):
        assert response.status_code == 200, body
        request_id = UUID(body["request_id"])
        assert body["request_id"] == body["retrieval"]["request_id"]
        if mode == "success":
            assert body["citations"][0]["evidence_id"] == "E1"
            assert body["generation"]["model_requests"] == 1
    else:
        assert response.status_code == (404 if mode == "scope" else 503), body
        assert "answer" not in body and "private source" not in response.text
        request_id = UUID(body["error"]["context"]["request_id"])
    with vectors.database.sessions() as session:
        rows = session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == request_id)).all()
        if mode in ("scope", "empty"):
            assert rows == [] and calls == []
        else:
            assert len(rows) == len(calls) == (2 if mode == "success" else 1)
            row = next(r for r in rows if r.details["prompt_version"] == "grounded-answer-v2")
            assert row.operation == "generation"
            assert row.details["prompt_version"] == "grounded-answer-v2"
            assert "messages" not in row.details and "answer" not in row.details
            if mode == "timeout":
                assert row.status == "uncertain" and row.reported_tokens is None
            else:
                assert row.status == "succeeded" and row.reported_tokens == 830
                assert row.amount_micro_cny == generation_cost(800, 30)
                assert row.details["output_valid"] == (mode == "success")
    assert len(query.calls) == (0 if mode == "scope" else 1)


def test_embedding_and_generation_share_job_budget_and_lock(environment):
    database = environment.service.database
    job = uuid4()
    generation = GenerationBudget(database, Decimal(50), Decimal("0.108"), job)
    embedding = ModelBudget(database, Decimal(50), Decimal("0.108"), job)
    profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    generation.reserve_generation(profile, prepare_prompt(bundle(), 48000))
    with pytest.raises(EmbeddingError) as exc:
        embedding.reserve(
            make_profile("https://fixture.cn-beijing.maas.aliyuncs.com", 1024), 8192, "embedding"
        )
    assert exc.value.code == "budget_exceeded"


def test_concurrent_reservations_cannot_both_pass_single_call_budget(environment):
    database = environment.service.database
    job = uuid4()
    profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    prompt = prepare_prompt(bundle(), 48000)

    def reserve():
        try:
            return GenerationBudget(database, Decimal(50), Decimal("0.11"), job).reserve_generation(
                profile, prompt
            )
        except EmbeddingError as exc:
            return exc.code

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: reserve(), range(2)))
    assert sum(isinstance(item, UUID) for item in results) == 1
    assert results.count("budget_exceeded") == 1


def test_usage_overrun_is_not_underaccounted_or_silently_delivered(environment):
    database = environment.service.database
    budget = GenerationBudget(database, Decimal(50), Decimal(5), uuid4())
    profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    identifier = budget.reserve_generation(profile, prepare_prompt(bundle(), 48000))
    budget.finish_generation(identifier, (128001, 25), output_valid=False)
    with database.sessions() as session:
        row = session.get(ModelCallRow, identifier)
        assert row.status == "uncertain" and row.details["reservation_exceeded"]
        assert row.amount_micro_cny == generation_cost(128001, 25)
    with pytest.raises(EmbeddingError):
        budget.finish_generation(identifier, (10, 10))
