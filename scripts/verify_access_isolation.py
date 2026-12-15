"""Native loopback HTTP isolation probe; uses fictional history and no model calls."""

import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import uuid4

from sqlalchemy import func, select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.evaluation.artifacts import read_json, write_json
from scripts.verify_persistence import server
from scripts.verify_retrieval import check_evidence

ROOT = Path(__file__).resolve().parents[1]


def call(base, path, payload=None, headers=None):
    encoded = None if payload is None else json.dumps(payload).encode()
    request = Request(
        base + path,
        data=encoded,
        headers={"Content-Type": "application/json", **(headers or {})},
    )
    try:
        with urlopen(request, timeout=60) as response:
            return response.status, json.load(response)
    except HTTPError as exc:
        return exc.code, json.load(exc)


def main():
    settings = Settings()
    database = Database.for_local_cli(settings)
    previous = read_json(ROOT / "data/lesson12-latest-run.json")
    binding = read_json(Path(previous["run_dir"]) / "binding.json")
    document = binding["documents"]["travel-policy"]
    source = {k: document[k] for k in ("document_id", "chunk_set_id", "index_id")}
    report = {"status": "running", "authentication": "fixed-local-development-identity"}
    target = ROOT / "data/lesson16/http-verification.json"
    write_json(target, report)
    try:
        with database.sessions() as session:
            before = session.scalar(select(func.count()).select_from(ModelCallRow))
        with server(startup_timeout_seconds=90) as base:
            status, scope = call(base, "/api/v1/access/context")
            assert status == 200 and scope["principal_id"] == str(settings.local_actor_id)
            report["context"] = scope
            status, visible = call(base, "/api/v1/documents?limit=100")
            assert status == 200 and source["document_id"] in {d["id"] for d in visible["items"]}
            probes = [
                (
                    "foreign_organization",
                    "/api/v1/documents",
                    None,
                    {"X-DocMind-Organization-ID": str(uuid4())},
                    403,
                ),
                (
                    "unknown_knowledge_base",
                    "/api/v1/documents",
                    None,
                    {"X-DocMind-Knowledge-Base-ID": str(uuid4())},
                    404,
                ),
                (
                    "forged_actor",
                    "/api/v1/access/context",
                    None,
                    {"X-DocMind-Actor-ID": str(uuid4())},
                    400,
                ),
                (
                    "unverified_token",
                    "/api/v1/access/context",
                    None,
                    {"Authorization": "Bearer deliberately-unverified"},
                    401,
                ),
            ]
            for mode in ("dense", "keyword", "hybrid"):
                probes.append(
                    (
                        "mixed_source_" + mode,
                        "/api/v1/answers",
                        {
                            "question": "住宿标准？",
                            "sources": [source, source | {"document_id": str(uuid4())}],
                            "retrieval_mode": mode,
                            "rewrite_query": True,
                            "rerank": True,
                        },
                        {},
                        404,
                    )
                )
            report["denied"] = {}
            for name, path, payload, headers, expected in probes:
                status, response = call(base, path, payload, headers)
                assert status == expected, (name, status, response)
                report["denied"][name] = {"status": status, "error": response["error"]}
            status, result = call(
                base,
                "/api/v1/retrieval/search",
                {
                    "question": "住宿标准",
                    "sources": [source],
                    "retrieval_mode": "keyword",
                    "top_k": 5,
                    "candidate_k": 5,
                    "max_context_chars": 6000,
                },
            )
            assert status == 200 and result["evidence"] and result["model_requests"] == 0, result
            allowed = {tuple(source[k] for k in ("document_id", "chunk_set_id", "index_id"))}
            report["citation_slices_checked"] = check_evidence(base, result, allowed)
            report["keyword_evidence_count"] = len(result["evidence"])
        with server(startup_timeout_seconds=90) as base:
            status, metadata = call(base, "/api/v1/documents/" + source["document_id"])
            assert status == 200 and metadata["knowledge_base_id"] == str(
                settings.local_knowledge_base_id
            )
            report["application_restart"] = "passed"
        with database.sessions() as session:
            after = session.scalar(select(func.count()).select_from(ModelCallRow))
        assert before == after, "Isolation verification unexpectedly invoked a model"
        report.update(
            status="verified", new_model_calls=after - before, denied_requests=len(probes)
        )
        write_json(target, report)
        print(
            json.dumps(
                {
                    k: report[k]
                    for k in (
                        "status",
                        "denied_requests",
                        "new_model_calls",
                        "citation_slices_checked",
                        "application_restart",
                    )
                }
            )
        )
    finally:
        database.close()


if __name__ == "__main__":
    main()
