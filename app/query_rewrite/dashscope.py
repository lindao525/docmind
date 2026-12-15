"""Reuse approved native generation, durable usage and shared parent budgets."""

from app.generation.dashscope import DashScopeGenerator
from app.query_rewrite.models import QueryRewriteResult
from app.query_rewrite.prompt import PROMPT_VERSION, parse_rewrite, prepare_rewrite_prompt


class DashScopeQueryRewriter:
    def __init__(self, database, settings, transport=None):
        self.generator = DashScopeGenerator(database, settings, transport)
        self.profile = self.generator.profile.model_copy(
            update={
                "prompt_version": PROMPT_VERSION,
                "max_output_tokens": min(512, self.generator.profile.max_output_tokens),
            }
        )

    def rewrite(self, question, request_id) -> QueryRewriteResult:
        prompt = prepare_rewrite_prompt(question, self.profile.max_input_bytes)
        queries, receipt = self.generator._complete(
            prompt, request_id, self.profile, lambda content, _: parse_rewrite(content, question)
        )
        return QueryRewriteResult(queries, receipt)
