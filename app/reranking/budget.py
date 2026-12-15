"""Reranking participates in the same PostgreSQL budget lock and parent scope."""

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError
from app.observability import emit_event
from app.reranking.models import PRICE_VERSION


def rerank_cost(tokens):
    # Beijing CNY 0.5/million input tokens, verified 2026-10-24.
    return (tokens + 1) // 2


class RerankBudget(ModelBudget):
    def reserve_rerank(self, profile, prepared):
        return self._reserve(
            profile.model,
            profile.fingerprint,
            prepared.reserved_tokens,
            "rerank",
            rerank_cost(prepared.reserved_tokens),
            {
                "price_version": PRICE_VERSION,
                "profile": profile.model_dump(),
                "input_sha256": prepared.fingerprint,
                "input_bytes": len(prepared.body),
                "document_count": len(prepared.texts),
                "candidate_count": len(prepared.manifest),
                "input_manifest": list(prepared.manifest),
            },
        )

    def finish_rerank(self, identifier, usage=None, **outcome):
        with self.database.sessions.begin() as session:
            row = session.get(ModelCallRow, identifier, with_for_update=True)
            if (
                row is None
                or row.job_id != self.job_id
                or row.operation != "rerank"
                or row.status != "reserved"
            ):
                raise EmbeddingError("budget_state", "重排序调用账本状态不一致。")
            details = dict(row.details)
            details.update(outcome)
            if usage is None:
                row.status = "uncertain"
            else:
                overrun = usage > row.reserved_tokens
                amount = rerank_cost(usage)
                row.reported_tokens = usage
                row.amount_micro_cny = max(amount, row.amount_micro_cny) if overrun else amount
                row.status = "uncertain" if overrun else "succeeded"
                details["reservation_exceeded"] = overrun
            row.details = details
            fee_state, model = row.status, row.model
        emit_event(
            "model_fee_settled",
            operation="rerank",
            model_alias=model,
            model_call_id=identifier,
            fee_state=fee_state,
        )
