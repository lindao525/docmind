"""Run approved synthetic examples only; keep artifacts on D and never print credentials."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from uuid import UUID, uuid4

from sqlalchemy.exc import SQLAlchemyError

from app.config import Settings
from app.database import Database
from app.documents.chunk_storage import ChunkStorage
from app.embeddings.budget import ModelBudget
from app.embeddings.contracts import BatchLimits, EmbeddingError, EmbeddingInput
from app.embeddings.dashscope import DashScopeEmbedding
from app.embeddings.service import EmbeddingService
from app.errors import APIError

ROOT = Path(__file__).resolve().parents[1]
DATA = (ROOT / "data").resolve()


def save(name, value):
    target = (DATA / name).resolve()
    if not target.is_relative_to(DATA) or DATA.drive.upper() != "D:":
        raise RuntimeError("Verification artifacts must remain in project D-drive data")
    DATA.mkdir(exist_ok=True)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(target)


def run(check_only=False):
    settings = Settings()
    configured = {
        "api_host_configured": bool(settings.model_api_host),
        "api_key_configured": bool(
            settings.model_api_key and settings.model_api_key.get_secret_value().strip()
        ),
    }
    if not all(configured.values()):
        report = {"status": "waiting_for_credentials", **configured, "external_calls": 0}
        save("lesson06-verification.json", report)
        print(json.dumps(report))
        return 2
    if check_only:
        # Presence is not a network, permission, endpoint-validity or billing verification.
        print(json.dumps({"status": "present_not_verified", **configured, "external_calls": 0}))
        return 0
    if settings.embedding_model != "text-embedding-v4" or settings.embedding_dimensions != 1024:
        raise EmbeddingError("model_not_approved", "本次验收只使用已确认的 v4 / 1024 维配置。")
    if not settings.storage_enabled:
        raise EmbeddingError("storage_not_configured", "验收需要真实 PostgreSQL 及既有分块。")

    prior = json.loads((DATA / "lesson05-verification.json").read_text(encoding="utf-8"))
    database = Database.for_local_cli(settings)
    provider = None
    job_id = uuid4()
    try:
        chunks = ChunkStorage(database, settings)
        inputs, sources = [], []
        formats = {"markdown": "md", "pdf": "pdf", "docx": "docx"}
        for case in prior["cases"]:
            document_id, version = UUID(case["document_id"]), UUID(case["chunk_set_id"])
            source = chunks.source(document_id, version)
            sample = ROOT / "examples" / f"expense-policy.{formats[case['format']]}"
            if source.original_sha256 != hashlib.sha256(sample.read_bytes()).hexdigest():
                raise EmbeddingError("sample_not_approved", "来源不是已批准的虚构验收样本。")
            page = chunks.chunks(document_id, version, after_ordinal=0, limit=100)
            if page.next_after_ordinal is not None or len(page.items) != case["chunk_count"]:
                raise EmbeddingError("sample_incomplete", "验收样本分块不完整。")
            inputs.extend(EmbeddingInput(str(item.id), item.text) for item in page.items)
            sources.append({"document_id": str(document_id), "chunk_set_id": str(version)})

        budget = ModelBudget(
            database,
            settings.model_monthly_budget_cny,
            min(settings.model_verification_budget_cny, settings.model_job_budget_cny),
            job_id,
        )
        provider = DashScopeEmbedding(
            settings.model_api_host,
            settings.model_api_key.get_secret_value(),
            budget,
            settings.embedding_dimensions,
            settings=settings,
        )
        service = EmbeddingService(
            provider,
            BatchLimits(max_items=10, max_input_tokens=8192),
        )
        documents = service.run(inputs, "document")
        query = service.run([EmbeddingInput("demo-query", "其他城市住宿报销上限是多少？")], "query")
        # This is synthetic boundary input, not a real document. The whole input is
        # sent unmodified so live validation proves rejection, not local truncation.
        overlength = "校验" * 20000
        try:
            service.run([EmbeddingInput("synthetic-overlength", overlength)], "document")
        except EmbeddingError as exc:
            if exc.code != "input_too_long":
                raise
            overlength_result = {"code": exc.code, "context": exc.context}
        else:
            raise EmbeddingError("overlength_not_rejected", "超长边界样本未按预期拒绝，停止验收。")
        save(
            "lesson06-embeddings.json",
            {
                "profile": provider.profile.model_dump(),
                "sources": sources,
                "documents": asdict(documents),
                "query": asdict(query),
            },
        )
        report = {
            "status": "verified",
            "job_id": str(job_id),
            "profile_sha256": provider.profile.fingerprint,
            "dimensions": provider.profile.dimensions,
            "document_vectors": len(documents.items),
            "query_vectors": len(query.items),
            "reported_embedding_tokens": documents.reported_input_tokens
            + query.reported_input_tokens,
            "remote_tokenization_requests": 0,
            "document_batches": documents.request_count,
            "query_batches": query.request_count,
            "document_token_usage": documents.reported_input_tokens,
            "query_token_usage": query.reported_input_tokens,
            "vectors_indexed": False,
            "synthetic_sources_only": True,
            "overlength_rejected": overlength_result,
        }
        save("lesson06-verification.json", report)
        print(json.dumps(report))
        return 0
    except (EmbeddingError, APIError, SQLAlchemyError) as exc:
        code = exc.code if isinstance(exc, (EmbeddingError, APIError)) else "storage_unavailable"
        report = {"status": "failed", "code": code, "job_id": str(job_id)}
        if isinstance(exc, EmbeddingError) and exc.context:
            report["context"] = exc.context
        save("lesson06-verification.json", report)
        print(json.dumps(report))
        return 1
    finally:
        if provider is not None:
            provider.close()
        database.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-config", action="store_true")
    raise SystemExit(run(parser.parse_args().check_config))
