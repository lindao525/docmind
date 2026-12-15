"""Real PG transactions enforce a parent budget across new child request identities."""

from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from uuid import uuid4

import pytest
from sqlalchemy import select
from test_document_storage import environment as environment

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError
from app.embeddings.dashscope import make_profile
from app.embeddings.scope import current_scope, model_budget_scope

PROFILE = make_profile("https://fixture.cn-beijing.maas.aliyuncs.com", 1024)


def child(environment):
    return ModelBudget(environment.service.database, Decimal(50), Decimal(5), uuid4())


def test_changing_child_request_id_does_not_reset_batch_limit(environment):
    run = uuid4()
    with model_budget_scope(run, Decimal("0.006")):
        child(environment).reserve(PROFILE, 8192, "embedding")
        with pytest.raises(EmbeddingError, match="完整批任务"):
            child(environment).reserve(PROFILE, 8192, "embedding")
    assert current_scope.get() is None
    with environment.service.database.sessions() as session:
        rows = session.scalars(
            select(ModelCallRow).where(
                ModelCallRow.details["evaluation_run_id"].as_string() == str(run)
            )
        ).all()
        assert len(rows) == 1 and rows[0].details["request_id"] == str(rows[0].job_id)


def test_settled_usage_releases_parent_allowance_but_unknown_usage_does_not(environment):
    with model_budget_scope(uuid4(), Decimal("0.006")):
        first = child(environment)
        identifier = first.reserve(PROFILE, 8192, "embedding")
        first.finish(identifier, 8, settle=True)
        second = child(environment)
        identifier = second.reserve(PROFILE, 8192, "embedding")
        second.finish(identifier, None, settle=False)
        with pytest.raises(EmbeddingError):
            child(environment).reserve(PROFILE, 8192, "embedding")


def test_two_concurrent_children_cannot_both_pass_parent_limit(environment):
    run = uuid4()

    def reserve(_):
        with model_budget_scope(run, Decimal("0.006")):
            try:
                return str(child(environment).reserve(PROFILE, 8192, "embedding"))
            except EmbeddingError:
                return "blocked"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(reserve, range(2)))
    assert outcomes.count("blocked") == 1


def test_scope_cannot_be_silently_nested_and_resets_on_error():
    with pytest.raises(RuntimeError):
        with model_budget_scope(uuid4(), Decimal(1)):
            with pytest.raises(ValueError):
                with model_budget_scope(uuid4(), Decimal(5)):
                    pass
            raise RuntimeError("fixture")
    assert current_scope.get() is None
