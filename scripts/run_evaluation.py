"""Trusted sequential development evaluation using the real application services."""

import argparse
import json
from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import select

from app.config import Settings
from app.database import Database, ModelCallRow
from app.documents.parsers import default_parsers
from app.documents.storage import DocumentStorage
from app.embeddings.scope import model_budget_scope
from app.evaluation.artifacts import fingerprint, write_json
from app.evaluation.binding import CHUNK_OPTIONS, bind_corpus
from app.evaluation.collect import FRESH_ANSWER_CACHE_POLICY, RecordingRetrieval, collect_case
from app.evaluation.dataset import DatasetError, load_release, sha256
from app.generation.dashscope import DashScopeGenerator
from app.generation.service import AnswerService
from app.object_store import S3ObjectStore
from app.retrieval.embedding import DashScopeQueryEmbedder
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import DESTINATION, ROOT

RETRIEVAL_POLICY = {"candidate_k": 5, "top_k": 5, "max_context_chars": 6000, "min_score": None}


def receipts(database, run_id):
    with database.sessions() as session:
        rows = session.scalars(
            select(ModelCallRow)
            .where(ModelCallRow.details["evaluation_run_id"].as_string() == str(run_id))
            .order_by(ModelCallRow.created_at)
        ).all()
        return [
            {
                "call_id": str(r.id),
                "request_id": str(r.job_id),
                "model": r.model,
                "operation": r.operation,
                "status": r.status,
                "profile_sha256": r.profile_sha256,
                "reported_tokens": r.reported_tokens,
                "amount_micro_cny": r.amount_micro_cny,
                "details": r.details,
            }
            for r in rows
        ]


def verify_quotes(response, citations):
    count = 0
    for claim in response["claims"]:
        for anchor in claim["anchors"]:
            for location in anchor["locations"]:
                result = citations.read(
                    UUID(location["document_id"]),
                    UUID(location["chunk_set_id"]),
                    UUID(location["index_id"]),
                    UUID(location["chunk_id"]),
                    anchor["chunk_start_char"],
                    anchor["chunk_end_char"],
                    anchor["chunk_text_sha256"],
                )
                if result.text != anchor["text"] or location not in [
                    x.model_dump() for x in result.locations
                ]:
                    raise DatasetError("Delivered quote readback disagrees with the response")
                count += 1
    return count


def run(split="dev", purpose="tuning"):
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    prepared = release.model_inputs(
        split, purpose=purpose, capabilities=("retrieval", "answer_generation")
    )
    settings = Settings()
    if not settings.generation_enabled:
        raise DatasetError("Real evaluation requires configured storage, retrieval and generation")
    run_id = uuid4()
    run_dir = ROOT / "data/evaluation/runs" / str(run_id)
    run_dir.mkdir(parents=True, exist_ok=False)
    code_files = sorted((ROOT / "app").rglob("*.py"))
    manifest = {
        "schema": "evaluation-run-v1",
        "run_id": str(run_id),
        "state": "preparing",
        "started_at": datetime.now(UTC).isoformat(),
        "dataset_release_sha256": release.release_sha256,
        "dataset_id": release.manifest.dataset_id,
        "dataset_release": release.manifest.release,
        "split": split,
        "purpose": purpose,
        "retrieval_policy": RETRIEVAL_POLICY,
        "cache_policy": dict(FRESH_ANSWER_CACHE_POLICY),
        "chunk_options": CHUNK_OPTIONS,
        "model_batch_budget_cny": str(settings.model_job_budget_cny),
        "blocked": prepared["blocked"],
        "selected_case_count": len(prepared["inputs"]) + len(prepared["blocked"]),
        "source_code_sha256": {
            p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()) for p in code_files
        },
        "inputs_sha256": fingerprint(prepared),
        "case_results": [],
        "quote_readbacks": 0,
        "scope_limitation": "explicit requested sources; not whole-library search",
        "holdout_model_execution": split == "holdout",
    }
    write_json(run_dir / "run.json", manifest)
    write_json(run_dir / "inputs.json", prepared)
    database = Database.for_local_cli(settings)
    documents = DocumentStorage(database, S3ObjectStore(settings), default_parsers(settings))
    vectors = VectorIndexService(
        database,
        QdrantStore(settings.qdrant_url, settings.qdrant_api_key.get_secret_value()),
        settings,
    )
    try:
        documents.check()
        vectors.check()
        generator = DashScopeGenerator(database, settings)
        manifest["generation_profile"] = generator.profile.model_dump()
        manifest["verification_profile"] = generator.verification_profile.model_dump()
        # Parent scope is internal; clients cannot set it with an HTTP header/body.
        with model_budget_scope(run_id, settings.model_job_budget_cny):
            binding_name = (
                f"{release.release_sha256[:16]}-{fingerprint(CHUNK_OPTIONS)[:12]}-"
                f"{fingerprint(settings.model_api_host)[:8]}.json"
            )
            binding = bind_corpus(
                release,
                prepared["inputs"],
                documents,
                vectors,
                settings,
                ROOT / "data/evaluation/bindings" / binding_name,
            )
            write_json(run_dir / "binding.json", binding)
            catalog = {
                key: [
                    c.model_dump(mode="json")
                    for c in vectors.chunks.chunks(
                        UUID(item["document_id"]), UUID(item["chunk_set_id"]), 0, 100
                    ).items
                ]
                for key, item in binding["documents"].items()
            }
            if any(
                len(catalog[k]) != item["point_count"] for k, item in binding["documents"].items()
            ):
                raise DatasetError("Runtime chunk catalog was truncated")
            write_json(run_dir / "catalog.json", catalog)
            manifest["binding_sha256"] = fingerprint(binding)
            manifest["catalog_sha256"] = fingerprint(catalog)
            manifest["state"] = "collecting"
            write_json(run_dir / "run.json", manifest)
            retrieval = RecordingRetrieval(
                RetrievalService(vectors, DashScopeQueryEmbedder(database, settings), settings)
            )
            answers = AnswerService(retrieval, generator, settings)
            for index, item in enumerate(prepared["inputs"], 1):
                path = run_dir / "observations" / (item["case_id"] + ".json")
                observation = collect_case(
                    item, binding, answers, retrieval, path, RETRIEVAL_POLICY
                )
                if observation["response"]:
                    manifest["quote_readbacks"] += verify_quotes(
                        observation["response"], answers.citations
                    )
                manifest["case_results"].append(
                    {
                        "case_id": item["case_id"],
                        "state": observation["state"],
                        "observation_sha256": observation["observation_sha256"],
                    }
                )
                write_json(run_dir / "run.json", manifest)
                print(
                    json.dumps(
                        {
                            "progress": f"{index}/{len(prepared['inputs'])}",
                            "case_id": item["case_id"],
                            "state": observation["state"],
                            "run_id": str(run_id),
                        }
                    ),
                    flush=True,
                )
                if (
                    observation.get("error", {})
                    and observation["error"]["code"] == "budget_exceeded"
                ):
                    manifest["state"] = "budget_stopped"
                    break
            else:
                manifest["state"] = "collected"
        ledger = receipts(database, run_id)
        write_json(run_dir / "model-receipts.json", ledger)
        manifest.update(
            finished_at=datetime.now(UTC).isoformat(),
            model_calls=len(ledger),
            estimated_micro_cny=sum(r["amount_micro_cny"] for r in ledger),
        )
        write_json(run_dir / "run.json", manifest)
        write_json(
            ROOT / "data/lesson12-latest-run.json",
            {"run_id": str(run_id), "run_dir": str(run_dir), "state": manifest["state"]},
        )
        print(
            json.dumps(
                {
                    "state": manifest["state"],
                    "run_dir": str(run_dir),
                    "model_calls": len(ledger),
                    "estimated_micro_cny": manifest["estimated_micro_cny"],
                }
            ),
            flush=True,
        )
    except Exception:
        manifest["state"] = "interrupted"
        write_json(run_dir / "run.json", manifest)
        raise
    finally:
        vectors.close()
        documents.close()
    return run_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--purpose", choices=("tuning", "final"), default="tuning")
    args = parser.parse_args()
    run(args.split, args.purpose)
