"""Restart only this project's OpenSearch and verify the persistent manifests."""

import json
import subprocess
import time
from pathlib import Path

from app.config import Settings
from app.database import Database
from app.errors import APIError
from app.evaluation.artifacts import read_json, write_json
from app.keywords.opensearch import OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.retrieval.models import IndexReference
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import ROOT


def main():
    settings = Settings()
    prior = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(prior["run_dir"]) / "binding.json")
    refs = [
        IndexReference(**{k: row[k] for k in ("document_id", "chunk_set_id", "index_id")})
        for row in binding["documents"].values()
    ]
    database = Database.for_local_cli(settings)
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    service = KeywordIndexService(vectors, OpenSearchStore(settings))
    try:
        before = service.preflight(refs)
        subprocess.run(
            ["docker", "compose", "restart", "opensearch"],
            cwd=ROOT,
            check=True,
            timeout=45,
        )
        deadline = time.monotonic() + 180
        while True:
            try:
                service.check()
                after = service.preflight(refs)
                break
            except APIError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        assert before.keys() == after.keys()
        assert all(before[key][0] == after[key][0] for key in before)
        report = {
            "status": "verified",
            "restarted_service": "docmind/opensearch only",
            "source_count": len(refs),
            "verified_persistent_points": len(after),
            "same_full_records": True,
            "new_model_calls": 0,
            "other_project_services_restarted": False,
        }
        write_json(ROOT / "data/lesson13-restart-verification.json", report)
        print(json.dumps(report))
    finally:
        service.close()
        vectors.close()
        database.close()


if __name__ == "__main__":
    main()
