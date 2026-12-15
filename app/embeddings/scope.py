"""Trusted in-process parent budget context; never populated from HTTP user input."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID


@dataclass(frozen=True)
class BudgetScope:
    run_id: UUID
    limit_micro_cny: int


current_scope: ContextVar[BudgetScope | None] = ContextVar("model_budget_scope", default=None)


@contextmanager
def model_budget_scope(run_id: UUID, limit_cny: Decimal):
    from app.embeddings.budget import micro_cny

    amount = micro_cny(limit_cny)
    if amount <= 0 or current_scope.get() is not None:
        raise ValueError("Parent budget must be positive and cannot be silently nested")
    token = current_scope.set(BudgetScope(run_id, amount))
    try:
        yield
    finally:
        current_scope.reset(token)
