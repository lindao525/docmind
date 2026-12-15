"""Generation shares the durable monthly ledger with embedding."""

import re

from app.database import ModelCallRow
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import EmbeddingError
from app.observability import emit_event

# A monetary reservation envelope, NOT a claimed count of the request's tokens.
INPUT_RESERVATION = 128000
PRICE_VERSION = "beijing-qwen-plus-2025-12-01-2026-10-23"
_CANCELLATION_CODES = frozenset(
    {
        "stream_cancelled",
        "stream_timeout",
        "stream_first_content_timeout",
        "stream_slow_consumer",
        "auth_expired",
    }
)


def generation_cost(input_tokens, output_tokens):
    # Micro-CNY, rounded up. No cache discounts or promotional credits assumed.
    if input_tokens <= 128000:
        return (input_tokens * 8 + 9) // 10 + output_tokens * 2
    if input_tokens <= 256000:
        return (input_tokens * 24 + 9) // 10 + output_tokens * 20
    return (input_tokens * 48 + 9) // 10 + output_tokens * 48


class GenerationBudget(ModelBudget):
    def reserve_generation(self, profile, prompt):
        return self._reserve(
            profile.model,
            profile.fingerprint,
            INPUT_RESERVATION + profile.max_output_tokens,
            "generation",
            generation_cost(INPUT_RESERVATION, profile.max_output_tokens),
            {
                "price_version": PRICE_VERSION,
                "profile": profile.model_dump(),
                "prompt_version": profile.prompt_version,
                "prompt_sha256": prompt.sha256,
                "input_bytes": prompt.input_bytes,
                "input_reservation_tokens": INPUT_RESERVATION,
                "max_output_tokens": profile.max_output_tokens,
                "delivery_decision": (
                    "auxiliary_only"
                    if profile.prompt_version in ("support-check-v1", "query-rewrite-v1")
                    else "pending_support"
                ),
            },
        )

    def finish_generation(self, identifier, usage=None, **outcome):
        error_code = outcome.get("error_code")
        if error_code is not None and (
            not isinstance(error_code, str)
            or re.fullmatch(r"[a-z][a-z0-9_]{0,79}", error_code) is None
        ):
            outcome["error_code"] = "generation_failed"
        # Interim SSE counters are lower-bound observations, never final usage.
        # Keep them for reconciliation without reducing an uncertain reservation.
        for name in ("observed_input_tokens_lower_bound", "observed_output_tokens_lower_bound"):
            if name in outcome and (
                type(outcome[name]) is not int or not 0 <= outcome[name] <= 2**63 - 1
            ):
                outcome.pop(name)
                outcome["usage_observation_invalid"] = True
        valid_usage = (
            isinstance(usage, tuple | list)
            and len(usage) == 2
            and type(usage[0]) is int
            and 0 < usage[0] <= 2**63 - 1
            and type(usage[1]) is int
            and 0 <= usage[1] <= 2**63 - 1
            and usage[0] + usage[1] <= 2**63 - 1
            and generation_cost(*usage) <= 2**63 - 1
        )
        with self.database.sessions.begin() as session:
            row = session.get(ModelCallRow, identifier, with_for_update=True)
            if (
                row is None
                or row.job_id != self.job_id
                or row.status != "reserved"
                or row.operation != "generation"
            ):
                raise EmbeddingError("budget_state", "生成调用账本状态不一致。")
            details = dict(row.details)
            details.update(outcome)
            if details.get("delivery_decision") == "pending_support" and (
                outcome.get("error_code") or outcome.get("output_valid") is False
            ):
                details["delivery_decision"] = (
                    "cancelled"
                    if outcome.get("error_code") in _CANCELLATION_CODES
                    else "not_delivered"
                )
            details["usage_complete"] = valid_usage
            if not valid_usage:
                row.status = "uncertain"
                if usage is not None:
                    details["usage_invalid"] = True
            else:
                input_tokens, output_tokens = usage
                overrun = (
                    input_tokens > details["input_reservation_tokens"]
                    or output_tokens > details["max_output_tokens"]
                )
                actual = generation_cost(input_tokens, output_tokens)
                row.amount_micro_cny = max(actual, row.amount_micro_cny) if overrun else actual
                row.reported_tokens = input_tokens + output_tokens
                row.status = "uncertain" if overrun else "succeeded"
                details.update(
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    reservation_exceeded=overrun,
                )
            row.details = details
            fee_state, model = row.status, row.model
            model_operation = {
                "support-check-v1": "verify",
                "query-rewrite-v1": "rewrite",
            }.get(details.get("prompt_version"), "generation")
        emit_event(
            "model_fee_settled",
            operation=model_operation,
            model_alias=model,
            model_call_id=identifier,
            fee_state=fee_state,
        )
