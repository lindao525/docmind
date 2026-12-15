"""PostgreSQL-backed conservative reservations shared by model operations."""

from datetime import UTC, datetime, timedelta, timezone
from decimal import ROUND_CEILING, Decimal
from uuid import UUID, uuid4

from sqlalchemy import func, select, text

from app.database import Database, DocumentSeriesRow, IngestionJobRow, ModelCallRow
from app.embeddings.contracts import EmbeddingError, EmbeddingProfile
from app.embeddings.scope import current_scope
from app.observability import current_span_reference, emit_event
from app.request_control import checkpoint

# The confirmed budget uses Beijing calendar months, independent of host timezone.
BEIJING = timezone(timedelta(hours=8))
BUDGET_LOCK = 0x444F434D494E44


def micro_cny(amount: Decimal) -> int:
    if not amount.is_finite() or amount < 0:
        raise ValueError("Budget must be finite and nonnegative")
    return int((amount * 1_000_000).to_integral_value(rounding=ROUND_CEILING))


def embedding_cost(tokens: int) -> int:
    # Beijing text-embedding-v4: CNY 0.5 per million tokens, verified 2026-10-23.
    return (tokens + 1) // 2


class ModelBudget:
    def __init__(self, database: Database, monthly: Decimal, job_limit: Decimal, job_id: UUID):
        self.database = database
        self.monthly = micro_cny(monthly)
        self.job_limit = micro_cny(job_limit)
        self.job_id = job_id

    def reserve(self, profile: EmbeddingProfile, tokens: int, operation: str) -> UUID:
        if type(tokens) is not int or tokens <= 0:
            raise ValueError("Reservation requires a positive token bound")
        if profile.model != "text-embedding-v4" or profile.provider != "dashscope-beijing":
            raise EmbeddingError("price_not_configured", "该模型尚未配置经过核对的价格。")
        amount = embedding_cost(tokens)
        return self._reserve(profile.model, profile.fingerprint, tokens, operation, amount, {})

    def _reserve(self, model, fingerprint, tokens, operation, amount, details) -> UUID:
        """One transaction lock covers embedding and generation across processes."""
        checkpoint()
        month = datetime.now(UTC).astimezone(BEIJING).strftime("%Y-%m")
        identifier = uuid4()
        parent = current_scope.get()
        reference = current_span_reference()
        if reference is not None:
            details = {**details, "observability": reference}
        if parent is not None:
            details = {
                **details,
                "evaluation_run_id": str(parent.run_id),
                "request_id": str(self.job_id),
            }
        with self.database.sessions.begin() as session:
            session.execute(text("SET LOCAL lock_timeout = '5s'"))
            checkpoint()
            session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": BUDGET_LOCK})
            # A task's durable lifecycle generation also fences the final paid
            # reservation. The pipeline's earlier guard alone cannot close a
            # delete/restore race between that check and this transaction.
            ingestion = session.get(IngestionJobRow, self.job_id, with_for_update=True)
            if ingestion is not None:
                from app.documents.lifecycle import lifecycle_state

                session.get(DocumentSeriesRow, ingestion.series_id, with_for_update=True)
                generation, deleted = lifecycle_state(session, ingestion.series_id)
                admitted = ingestion.plan.get("lifecycle_generation", 0)
                if deleted or type(admitted) is not int or admitted != generation:
                    raise EmbeddingError(
                        "document_deleted" if deleted else "document_lifecycle_changed",
                        "文档生命周期已变化，未创建新的模型费用预留。",
                    )
            monthly = session.scalar(
                select(func.coalesce(func.sum(ModelCallRow.amount_micro_cny), 0)).where(
                    ModelCallRow.budget_month == month
                )
            )
            job = session.scalar(
                select(func.coalesce(func.sum(ModelCallRow.amount_micro_cny), 0)).where(
                    ModelCallRow.job_id == self.job_id
                )
            )
            if monthly + amount > self.monthly or job + amount > self.job_limit:
                raise EmbeddingError("budget_exceeded", "预计调用将超出月预算或本次任务预算。")
            if parent is not None:
                total = session.scalar(
                    select(func.coalesce(func.sum(ModelCallRow.amount_micro_cny), 0)).where(
                        ModelCallRow.details["evaluation_run_id"].as_string() == str(parent.run_id)
                    )
                )
                if total + amount > parent.limit_micro_cny:
                    raise EmbeddingError("budget_exceeded", "预计调用将超出本次完整批任务预算。")
            # Recheck after all potentially blocking ledger/lifecycle reads. A
            # cancellation here rolls back this transaction without inserting a fee.
            checkpoint()
            session.add(
                ModelCallRow(
                    id=identifier,
                    job_id=self.job_id,
                    budget_month=month,
                    model=model,
                    operation=operation,
                    profile_sha256=fingerprint,
                    status="reserved",
                    amount_micro_cny=amount,
                    reserved_tokens=tokens,
                    details=details,
                )
            )
        return identifier

    def finish(self, identifier: UUID, reported_tokens: int | None, *, settle: bool) -> None:
        with self.database.sessions.begin() as session:
            row = session.get(ModelCallRow, identifier, with_for_update=True)
            if row is None or row.job_id != self.job_id or row.status != "reserved":
                raise EmbeddingError("budget_state", "调用预算记录状态不一致。")
            valid = type(reported_tokens) is int and 0 <= reported_tokens <= row.reserved_tokens
            if reported_tokens is not None and not valid:
                row.status = "uncertain"
            else:
                row.reported_tokens = reported_tokens
                row.status = "succeeded" if reported_tokens is not None else "uncertain"
                # Only verified embedding usage can release unused reservations.
                # Tokenizer pricing has not been independently verified: retain its full allowance.
                if settle and valid and row.operation == "embedding":
                    row.amount_micro_cny = embedding_cost(reported_tokens)
            fee_state, model = row.status, row.model
        emit_event(
            "model_fee_settled",
            operation="embedding",
            model_alias=model,
            model_call_id=identifier,
            fee_state=fee_state,
        )
