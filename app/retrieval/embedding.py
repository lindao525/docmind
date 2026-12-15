"""Per-request query embedding with independent budget identity and client lifetime."""

from app.config import Settings
from app.database import Database
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddingError, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding, make_profile
from app.embeddings.service import EmbeddingService


class DashScopeQueryEmbedder:
    def __init__(self, database: Database, settings: Settings):
        if settings.embedding_model != "text-embedding-v4":
            raise EmbeddingError("model_not_configured", "当前检索适配器仅配置了已确认的向量模型。")
        self.database, self.settings = database, settings
        self.profile = make_profile(settings.model_api_host, settings.embedding_dimensions)

    def embed(self, question, request_id):
        settings = self.settings
        provider = DashScopeEmbedding(
            settings.model_api_host,
            settings.model_api_key.get_secret_value(),
            ModelBudget(
                self.database,
                settings.model_monthly_budget_cny,
                settings.model_job_budget_cny,
                request_id,
            ),
            settings.embedding_dimensions,
            settings=settings,
        )
        try:
            return EmbeddingService(provider, BatchLimits(max_items=10, max_input_tokens=8192)).run(
                [EmbeddingInput("query", question)], "query"
            )
        finally:
            provider.close()
