"""Publish local BM25 manifests from the existing approved development binding."""

import json

from app.config import Settings
from app.database import Database
from app.evaluation.artifacts import read_json, write_json
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.retrieval.models import IndexReference
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import ROOT


def main():
    settings = Settings()
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(__import__("pathlib").Path(prior["run_dir"]) / "binding.json")
    database = Database.for_local_cli(settings)
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    service = KeywordIndexService(vectors, OpenSearchStore(settings))
    rows = []
    try:
        service.check()
        for key, item in binding["documents"].items():
            ref = IndexReference(
                **{k: item[k] for k in ("document_id", "chunk_set_id", "index_id")}
            )
            first = service.build(ref)
            second = service.build(ref)
            assert first.id == second.id and second.state == "ready"
            rows.append({"document_key": key, **second.model_dump(mode="json")})
        report = {
            "status": "verified",
            "source_run_id": prior["run_id"],
            "schema_sha256": SCHEMA_SHA,
            "index_name": service.store.index_name,
            "keyword_manifests": rows,
            "total_points": sum(r["point_count"] for r in rows),
            "new_model_calls": 0,
        }
        write_json(ROOT / "data/lesson13-keyword-indexes.json", report)
        print(json.dumps({k: v for k, v in report.items() if k != "keyword_manifests"}))
    finally:
        service.close()
        vectors.close()
        database.close()


if __name__ == "__main__":
    main()
