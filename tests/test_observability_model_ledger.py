"""Real isolated PostgreSQL ledger tracing; original financial rows remain authoritative."""

from decimal import Decimal
from uuid import uuid4

import httpx2
import pytest
from sqlalchemy import select
from test_document_storage import environment as environment
from test_generation import bundle, envelope
from test_observability_core import telemetry as telemetry

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.dashscope import make_profile
from app.generation.budget import generation_cost
from app.generation.dashscope import DashScopeGenerator
from app.generation.prompt import GenerationError, prepare_prompt
from app.observability import operation, telemetry_scope


def snapshot(row):
    return {column.name: getattr(row, column.name) for column in ModelCallRow.__table__.columns}


def test_new_rows_link_current_model_span_without_rewriting_old_fees(environment, telemetry):
    runtime, exporter, _ = telemetry
    database = environment.service.database
    job = uuid4()
    budget = ModelBudget(database, Decimal("100"), Decimal("10"), job)
    profile = make_profile("https://dashscope.aliyuncs.com", 1024)
    historical = []
    for state in ("reserved", "succeeded", "uncertain"):
        identifier = budget.reserve(profile, 8192, "embedding")
        historical.append(identifier)
        if state != "reserved":
            budget.finish(identifier, 6 if state == "succeeded" else None, settle=True)
    with database.sessions() as session:
        before = {
            row.id: snapshot(row)
            for row in session.scalars(select(ModelCallRow).where(ModelCallRow.id.in_(historical)))
        }
    settings = environment.settings.model_copy(
        update={
            "model_api_host": "https://dashscope.aliyuncs.com",
            "model_monthly_budget_cny": Decimal("100"),
            "model_job_budget_cny": Decimal("10"),
        }
    )
    # Dummy credentials remain confined to MockTransport and are never exported.
    from pydantic import SecretStr

    settings = settings.model_copy(update={"model_api_key": SecretStr("CANARY_ONLY_MOCK")})
    generator = DashScopeGenerator(
        database,
        settings,
        httpx2.MockTransport(
            lambda request: httpx2.Response(200, json=envelope("{}", incoming=11, outgoing=3))
        ),
    )
    request_id = uuid4()
    with telemetry_scope(runtime, request_id, root=True):
        with operation("http.request"):
            with pytest.raises(GenerationError):
                generator.generate(prepare_prompt(bundle(), 48000), request_id)
    runtime.force_flush()
    model_span = next(span for span in exporter.get_finished_spans() if span.name == "model.call")
    with database.sessions() as session:
        rows = list(session.scalars(select(ModelCallRow).where(ModelCallRow.id.in_(historical))))
        assert {row.id: snapshot(row) for row in rows} == before
        row = session.scalar(select(ModelCallRow).where(ModelCallRow.job_id == request_id))
        assert row.details["observability"] == {
            "trace_id": f"{model_span.context.trace_id:032x}",
            "span_id": f"{model_span.context.span_id:016x}",
        }
        assert str(row.id) == model_span.attributes["model_call_id"]
        assert row.status == "succeeded"
        assert row.amount_micro_cny == generation_cost(11, 3)
        assert row.reported_tokens == 14
        assert row.details["output_valid"] is False
        assert row.details["usage_complete"] is True
        assert all("observability" not in previous["details"] for previous in before.values())
