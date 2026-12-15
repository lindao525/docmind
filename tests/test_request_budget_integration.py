"""Real isolated PostgreSQL ledger checks; provider calls are never issued."""

from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import event, select
from test_document_storage import environment as environment
from test_generation import bundle

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.dashscope import make_profile
from app.generation.budget import GenerationBudget, generation_cost
from app.generation.dashscope import GenerationProfile
from app.generation.prompt import prepare_prompt
from app.request_control import RequestCancelled, RequestControl, request_control_scope
from app.reranking.budget import RerankBudget
from app.reranking.models import RerankProfile, prepare


def operation(database, kind, job=None):
    args = (database, Decimal(50), Decimal(5), job or uuid4())
    if kind == "embedding":
        budget = ModelBudget(*args)
        profile = make_profile("https://fixture.cn-beijing.maas.aliyuncs.com", 1024)
        return budget, lambda: budget.reserve(profile, 8192, "embedding")
    if kind == "generation":
        budget = GenerationBudget(*args)
        profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
        return budget, lambda: budget.reserve_generation(profile, prepare_prompt(bundle(), 48000))
    from test_retrieval_organizer import candidate

    budget = RerankBudget(*args)
    profile = RerankProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    prepared = prepare("fixture", [candidate("fixture")], profile)
    return budget, lambda: budget.reserve_rerank(profile, prepared)


def rows(database, job):
    with database.sessions() as session:
        return session.scalars(select(ModelCallRow).where(ModelCallRow.job_id == job)).all()


@pytest.mark.parametrize("kind", ["embedding", "rerank", "generation"])
@pytest.mark.parametrize("after_lock", [False, True])
def test_cancelled_reservation_inserts_nothing_and_preserves_existing_fees(
    environment, kind, after_lock
):
    database = environment.service.database
    budget, reserve = operation(database, kind)
    original = reserve()
    before = rows(database, budget.job_id)[0]
    control = RequestControl(30)

    def cancel_after_lock(connection, cursor, statement, parameters, context, executemany):
        if "pg_advisory_xact_lock" in statement:
            control.cancel()

    if after_lock:
        event.listen(database.engine, "after_cursor_execute", cancel_after_lock)
    else:
        control.cancel()
    try:
        with request_control_scope(control), pytest.raises(RequestCancelled):
            reserve()
    finally:
        if after_lock:
            event.remove(database.engine, "after_cursor_execute", cancel_after_lock)
    remaining = rows(database, budget.job_id)
    assert len(remaining) == 1 and remaining[0].id == original
    assert remaining[0].amount_micro_cny == before.amount_micro_cny
    assert remaining[0].status == before.status == "reserved"
    assert remaining[0].details == before.details


@pytest.mark.parametrize("complete", [False, True])
def test_generation_can_finalize_after_cancel_and_partial_usage_keeps_original_fee(
    environment, complete
):
    database = environment.service.database
    budget, reserve = operation(database, "generation")
    identifier = reserve()
    reserved_amount = rows(database, budget.job_id)[0].amount_micro_cny
    control = RequestControl(30)
    control.cancel()
    with request_control_scope(control):
        budget.finish_generation(
            identifier,
            (800, 30) if complete else None,
            observed_input_tokens_lower_bound=800,
            observed_output_tokens_lower_bound=20,
            error_code="stream_cancelled",
            output_valid=False,
        )
    row = rows(database, budget.job_id)[0]
    assert row.status == ("succeeded" if complete else "uncertain")
    assert row.amount_micro_cny == (generation_cost(800, 30) if complete else reserved_amount)
    assert row.reported_tokens == (830 if complete else None)
    assert row.details["usage_complete"] is complete
    assert row.details["observed_output_tokens_lower_bound"] == 20
    assert row.details["delivery_decision"] == "cancelled"


@pytest.mark.parametrize("auxiliary", [False, True])
def test_failed_known_usage_is_billed_and_records_safe_non_delivery(environment, auxiliary):
    database = environment.service.database
    budget = GenerationBudget(database, Decimal(50), Decimal(5), uuid4())
    profile = GenerationProfile(deployment="fixture.cn-beijing.maas.aliyuncs.com")
    if auxiliary:
        profile = profile.model_copy(update={"prompt_version": "support-check-v1"})
    identifier = budget.reserve_generation(profile, prepare_prompt(bundle(), 48000))
    budget.finish_generation(
        identifier, (800, 30), error_code="generation_invalid_citation", output_valid=False
    )
    row = rows(database, budget.job_id)[0]
    assert row.status == "succeeded" and row.amount_micro_cny == generation_cost(800, 30)
    assert row.details["delivery_decision"] == ("auxiliary_only" if auxiliary else "not_delivered")
    assert row.details["error_code"] == "generation_invalid_citation"


def test_arbitrary_error_messages_cannot_be_persisted_as_error_codes(environment):
    database = environment.service.database
    budget, reserve = operation(database, "generation")
    identifier = reserve()
    budget.finish_generation(
        identifier, error_code="private question: do not store", output_valid=False
    )
    row = rows(database, budget.job_id)[0]
    assert row.details["error_code"] == "generation_failed"
    assert "private question" not in str(row.details)
    assert row.details["delivery_decision"] == "not_delivered"


@pytest.mark.parametrize(
    "usage", [(True, 10), (-1, 10), (3, -1), (3, "draft"), (1,), (2**63 - 1, 1)]
)
def test_invalid_final_usage_never_reduces_generation_reservation(environment, usage):
    database = environment.service.database
    budget, reserve = operation(database, "generation")
    identifier = reserve()
    amount = rows(database, budget.job_id)[0].amount_micro_cny
    budget.finish_generation(identifier, usage, observed_output_tokens_lower_bound="draft")
    row = rows(database, budget.job_id)[0]
    assert row.status == "uncertain" and row.amount_micro_cny == amount
    assert row.reported_tokens is None
    assert row.details["usage_invalid"] and row.details["usage_observation_invalid"]
    assert "observed_output_tokens_lower_bound" not in row.details
