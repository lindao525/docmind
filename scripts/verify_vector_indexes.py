"""Index real Lesson 06 embeddings, verify scoped HTTP queries and restart durability."""

import hashlib
import json
import math
import subprocess
import time
from pathlib import Path
from uuid import UUID

from sqlalchemy import select

from app.config import Settings
from app.database import ChunkRow, Database
from app.embeddings.contracts import EmbeddedItem, EmbeddingProfile
from app.errors import APIError
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.verify_document_chunks import post, verify_quotes
from scripts.verify_embeddings import save
from scripts.verify_persistence import read, server

ROOT = Path(__file__).resolve().parents[1]


def main():
    settings = Settings()
    artifact = json.loads((ROOT / "data/lesson06-embeddings.json").read_text(encoding="utf-8"))
    profile = EmbeddingProfile.model_validate(artifact["profile"])
    if any(
        artifact[name]["profile_fingerprint"] != profile.fingerprint
        for name in ("documents", "query")
    ):
        raise RuntimeError("Embedding artifact profile mismatch")
    database = Database.for_local_cli(settings)
    store = QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value())
    service = VectorIndexService(database, store, settings)
    cases, expected = [], {}
    try:
        for source in artifact["sources"]:
            did, sid = UUID(source["document_id"]), UUID(source["chunk_set_id"])
            with database.sessions() as session:
                keys = {
                    str(k)
                    for k in session.scalars(
                        select(ChunkRow.id).where(ChunkRow.chunk_set_id == sid)
                    )
                }
            items = [
                EmbeddedItem(p["key"], p["text_sha256"], tuple(p["vector"]))
                for p in artifact["documents"]["items"]
                if p["key"] in keys
            ]
            result = service.build(did, sid, profile, items)
            repeated = service.build(did, sid, profile, list(reversed(items)))
            assert repeated.reused and repeated.index.id == result.index.id
            cases.append(
                {
                    "document_id": str(did),
                    "chunk_set_id": str(sid),
                    "index_id": str(result.index.id),
                    "point_count": result.index.point_count,
                    "repeated_build_reused": True,
                }
            )
            expected[str(result.index.id)] = {p.key: p for p in items}

        query = {
            "profile_sha256": profile.fingerprint,
            "vector": artifact["query"]["items"][0]["vector"],
            "limit": 3,
        }
        baseline = {}
        with server(startup_timeout_seconds=60) as base:
            assert json.loads(read(base, "/ready"))["vector_store"] == "ok"
            for case in cases:
                path = (
                    f"/api/v1/documents/{case['document_id']}/chunk-sets/"
                    f"{case['chunk_set_id']}/indexes/{case['index_id']}"
                )
                status, matches = post(base, path + "/query", query)
                assert status == 200 and matches["items"]
                source = json.loads(read(base, path.split("/indexes/")[0] + "/source"))
                chunks = [item["chunk"] for item in matches["items"]]
                for chunk in chunks:
                    original = expected[case["index_id"]][chunk["id"]]
                    assert (
                        original.text_sha256 == hashlib.sha256(chunk["text"].encode()).hexdigest()
                    )
                case["quotes_verified"] = verify_quotes(chunks, source)
                case["question_hits"] = [
                    {"chunk_id": item["chunk"]["id"], "score": item["score"]}
                    for item in matches["items"]
                ]
                case["contains_350_evidence"] = any("350" in chunk["text"] for chunk in chunks)
                case["source_contains_350"] = "350" in source["text"]
                first = next(iter(expected[case["index_id"]].values()))
                status, self_match = post(
                    base, path + "/query", query | {"vector": first.vector, "limit": 1}
                )
                assert status == 200 and self_match["items"][0]["chunk"]["id"] == first.key
                assert math.isclose(self_match["items"][0]["score"], 1, abs_tol=1e-5)
                case["self_vector_top1_correct"] = True
                baseline[case["index_id"]] = matches

        # Restart only this project's Qdrant. PostgreSQL, objects and other projects stay running.
        subprocess.run(
            ["docker", "compose", "restart", "qdrant"],
            cwd=ROOT,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 60
        while True:
            try:
                store.check()
                break
            except APIError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(1)
        with server(startup_timeout_seconds=60) as base:
            for case in cases:
                path = (
                    f"/api/v1/documents/{case['document_id']}/chunk-sets/"
                    f"{case['chunk_set_id']}/indexes/{case['index_id']}"
                )
                assert json.loads(read(base, path))["state"] == "ready"
                status, actual = post(base, path + "/query", query)
                old = baseline[case["index_id"]]
                assert status == 200 and [h["chunk"]["id"] for h in actual["items"]] == [
                    h["chunk"]["id"] for h in old["items"]
                ]
                assert all(
                    math.isclose(a["score"], b["score"], abs_tol=1e-6)
                    for a, b in zip(actual["items"], old["items"], strict=True)
                )
        report = {
            "status": "verified",
            "qdrant_version": "1.20.0",
            "cases": cases,
            "profile_sha256": profile.fingerprint,
            "dimensions": profile.dimensions,
            "total_points": sum(c["point_count"] for c in cases),
            "application_restarted": True,
            "qdrant_restarted": True,
            "stable_ids_and_results_after_restart": True,
            "new_model_calls": 0,
            "semantic_quality_benchmark": False,
        }
        save("lesson07-verification.json", report)
        print(json.dumps(report, ensure_ascii=False))
    finally:
        store.close()
        database.close()


if __name__ == "__main__":
    main()
