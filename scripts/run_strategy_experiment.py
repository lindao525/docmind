"""Fixed single-factor development experiment, sealed selection and one holdout.

No answer generation is measured. Model calls see questions and explicitly bound
fictional source text, never gold labels. A saved terminal error is a result, not
an invitation to retry it; an interrupted in-flight call requires investigation.
"""

import argparse
import copy
import json
import math
import os
import time
from contextlib import ExitStack, contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from statistics import mean
from uuid import UUID, uuid4

from app.citations.service import CitationService
from app.config import Settings
from app.database import Database
from app.documents.chunk_models import ChunkData, ChunkPolicy
from app.documents.chunking import ChunkEngine
from app.documents.models import SectionContent
from app.documents.parsers import default_parsers
from app.documents.storage import DocumentStorage
from app.embeddings.budget import embedding_cost, micro_cny
from app.embeddings.scope import model_budget_scope
from app.errors import APIError
from app.evaluation.artifacts import canonical, fingerprint, read_json, write_json
from app.evaluation.binding import bind_corpus, export_catalog
from app.evaluation.dataset import DatasetError, load_release, sha256
from app.evaluation.experiment_seal import claim_holdout, freeze_selection, load_selection
from app.evaluation.metrics import retrieval_metrics, validate_observation
from app.generation.budget import INPUT_RESERVATION, generation_cost
from app.keywords.opensearch import SCHEMA_SHA, OpenSearchStore
from app.keywords.service import KeywordIndexService
from app.object_store import S3ObjectStore
from app.query_rewrite import DashScopeQueryRewriter
from app.retrieval.embedding import DashScopeQueryEmbedder
from app.retrieval.models import EvidenceSource, IndexReference, RetrievalRequest, RetrievalResponse
from app.retrieval.organizer import Candidate, organize
from app.retrieval.service import RetrievalService
from app.vectors.qdrant import QdrantStore
from app.vectors.service import VectorIndexService
from scripts.build_evaluation_dataset import DESTINATION, ROOT
from scripts.run_evaluation import receipts

EXPERIMENT_ROOT = ROOT / "data/evaluation/strategy-experiments"
BASE_CHUNK = {"max_chars": 64, "overlap_chars": 4, "include_heading": False}
BASE_REQUEST = {
    "retrieval_mode": "hybrid",
    "rewrite_query": False,
    "rerank": False,
    "candidate_k": 5,
    "top_k": 5,
    "max_context_chars": 6000,
    "min_score": None,
}
ARMS = {
    "baseline": {"chunk_options": dict(BASE_CHUNK), "request": dict(BASE_REQUEST)},
    "larger_chunks": {
        "chunk_options": {**BASE_CHUNK, "max_chars": 128},
        "request": dict(BASE_REQUEST),
    },
    "no_overlap": {
        "chunk_options": {**BASE_CHUNK, "overlap_chars": 0},
        "request": dict(BASE_REQUEST),
    },
    "context1200": {
        "chunk_options": dict(BASE_CHUNK),
        "request": {**BASE_REQUEST, "max_context_chars": 1200},
        "offline_from": "baseline",
    },
    "query_rewrite": {
        "chunk_options": dict(BASE_CHUNK),
        "request": {**BASE_REQUEST, "rewrite_query": True},
    },
}
SELECTION_RULE = {
    "quality_order": ["source_span_recall@3", "fact_evidence_coverage@3", "source_span_recall@1"],
    "acceptance": "strict_lexicographic_improvement_over_baseline; ties_keep_baseline",
    "new_arm_ties": [
        "fewer_logical_deployment_model_calls",
        "fewer_index_chunks",
        "fixed_arm_order",
    ],
    "fixed_arm_order": list(ARMS),
    "errors": "terminal_case_errors_have_no_trace_and_zero_coverage_when_gold_exists",
}
PLAN = {
    "schema": "strategy-experiment-plan-v1",
    "arms": ARMS,
    "selection_rule": SELECTION_RULE,
    "development_split": "dev",
    "selection_frozen_before_holdout": True,
    "holdout_arms": "baseline_and_selected_only; deduplicate_if_same",
    "holdout_split": "holdout",
    "holdout_purpose": "final",
    "keyword_isolation": "one_physical_index_per_run_split_and_chunk_policy",
    "answer_generation": False,
    "authorization_negative_cases": "blocked_until_auth_lessons",
    "query_variant_upper_bound": 3,
    "embedding_input_bound": 8192,
    "corpus_embedding_bound": "all_planned_chunks_even_if_already_cached",
    "failure_replay": "never_replay_terminal_or_unknown_inflight_case_calls",
    "context_repack_accounting": "zero_new_receipts; retain_baseline_logical_model_calls",
    "context_timing": "offline_repacking_only; not_comparable_to_full_retrieval_latency",
}


def now():
    return datetime.now(UTC).isoformat()


def exclusive_json(path, value):
    """Atomically publish an immutable completed result; identical reads are idempotent."""
    path = Path(path).resolve()
    if not path.is_relative_to((ROOT / "data").resolve()):
        raise DatasetError("Experiment results must stay under project data")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError:
            if read_json(path) != value:
                raise DatasetError("An immutable experiment result cannot be replaced") from None
    finally:
        temporary.unlink(missing_ok=True)
    return value


@contextmanager
def run_lock(path):
    """OS-owned lock releases on crashes, preventing concurrent resume processes."""
    with path.open("a+b") as stream:
        if path.stat().st_size == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise DatasetError("Another process already owns this experiment run") from exc
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == "nt":
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def quality_key(summary):
    result = []
    for k, name in (
        ("3", "source_span_recall"),
        ("3", "fact_evidence_coverage"),
        ("1", "source_span_recall"),
    ):
        metric = summary["at_k"][k][name]
        value = metric["macro_mean"]
        if type(value) not in (float, int) or not math.isfinite(value) or metric["denominator"] < 1:
            raise DatasetError("Strategy selection requires finite comparable quality metrics")
        result.append(value)
    return tuple(result)


def select_strategy(summaries):
    """Predeclared lexicographic rule; a quality tie always retains baseline."""
    if set(summaries) != set(ARMS):
        raise DatasetError("Strategy selection requires all five predeclared development arms")
    baseline = quality_key(summaries["baseline"])
    for name in ARMS:
        for k, metric in (
            ("3", "source_span_recall"),
            ("3", "fact_evidence_coverage"),
            ("1", "source_span_recall"),
        ):
            if (
                summaries[name]["at_k"][k][metric]["denominator"]
                != (summaries["baseline"]["at_k"][k][metric]["denominator"])
            ):
                raise DatasetError("Strategy quality metrics have incomparable denominators")
    improved = [name for name in ARMS if quality_key(summaries[name]) > baseline]
    selected = "baseline"
    if improved:
        selected = min(
            improved,
            key=lambda name: (
                tuple(-value for value in quality_key(summaries[name])),
                summaries[name]["logical_model_calls"],
                summaries[name]["index_chunk_count"],
                list(ARMS).index(name),
            ),
        )
    return {
        "selected_arm": selected,
        "baseline_quality": list(baseline),
        "selected_quality": list(quality_key(summaries[selected])),
        "rule": SELECTION_RULE,
    }


def summarize(rows, chunk_count):
    scores = {}
    for k in ("1", "3", "5"):
        scores[k] = {}
        for name in ("recall", "mrr", "source_span_recall", "fact_evidence_coverage"):
            values = [
                r["metrics"]["at_k"][k][name]
                for r in rows
                if r["metrics"]["at_k"][k][name] is not None
            ]
            scores[k][name] = {
                "macro_mean": mean(values) if values else None,
                "denominator": len(values),
            }
    errors = {}
    for row in rows:
        if row["state"] == "error":
            code = row["error"]["code"]
            errors[code] = errors.get(code, 0) + 1
    return {
        "executed": len(rows),
        "errors": sum(errors.values()),
        "error_codes": errors,
        "infrastructure_failures": sum(
            row["state"] == "error" and not row["error"]["terminal_contract_error"] for row in rows
        ),
        "at_k": scores,
        "actual_model_calls": sum(len(r["receipts"]) for r in rows),
        "logical_model_calls": sum(r["logical_model_calls"] for r in rows),
        "estimated_micro_cny": sum(r["amount_micro_cny"] for row in rows for r in row["receipts"]),
        "index_chunk_count": chunk_count,
        "mean_context_chars": mean(
            r["retrieval"]["context_chars"] if r["retrieval"] else 0 for r in rows
        )
        if rows
        else 0,
        "context_selection_stats": {
            name: sum(r["retrieval"]["stats"][name] for r in rows if r["retrieval"])
            for name in (
                "raw_candidates",
                "threshold_excluded",
                "exact_duplicates",
                "overlap_excluded",
                "budget_excluded",
                "top_k_excluded",
                "selected",
            )
        },
    }


def budget_envelope(case_count, chunk_count, arms, rewrite_output_tokens):
    ordinary = sum(
        name != "context1200" and not ARMS[name]["request"]["rewrite_query"] for name in arms
    )
    rewrites = sum(ARMS[name]["request"]["rewrite_query"] for name in arms)
    parts = {
        "document_embedding_micro_cny": chunk_count * embedding_cost(8192),
        "ordinary_query_embedding_micro_cny": ordinary * case_count * embedding_cost(8192),
        "rewrite_query_embedding_micro_cny": rewrites * 3 * case_count * embedding_cost(8192),
        "rewrite_generation_micro_cny": rewrites
        * case_count
        * generation_cost(INPUT_RESERVATION, rewrite_output_tokens),
    }
    return {
        **parts,
        "total_micro_cny": sum(parts.values()),
        "all_planned_chunk_count": chunk_count,
        "case_count": case_count,
        "arms": list(arms),
        "rewrite_output_token_bound": rewrite_output_tokens,
    }


def terminal_contract_error(code):
    return code in {
        "query_rewrite_number_drift",
        "query_rewrite_invalid_output",
        "query_rewrite_result_invalid",
        "query_rewrite_input_budget",
        "query_rewrite_question_invalid",
        "query_too_long",
        "query_rewrite_generation_truncated",
        "query_rewrite_generation_finish_rejected",
        "query_rewrite_generation_input_too_long",
        "query_rewrite_generation_input_rejected",
        "query_embedding_invalid",
        "invalid_vectors",
        "offline_baseline_unavailable",
    }


def repack_context(before, binding, catalog, requested_documents, settings, request_id):
    """Change only context packing using the complete saved first-stage candidate pool."""
    before = RetrievalResponse.model_validate(before)
    expected = [
        IndexReference(
            **{k: binding["documents"][key][k] for k in ("document_id", "chunk_set_id", "index_id")}
        )
        for key in requested_documents
    ]
    if (
        before.sources != expected
        or before.policy.get("rerank")
        or before.policy.get("rewrite_query")
    ):
        raise DatasetError("Offline context arm requires the original scoped baseline response")
    scope = {
        str(ref.index_id): (ref, {c["id"]: ChunkData.model_validate(c) for c in catalog[key]})
        for ref, key in zip(expected, requested_documents, strict=True)
    }
    candidates, seen = [], set()
    trace = before.policy["first_stage_candidates"]
    for entry in trace:
        source = EvidenceSource.model_validate(entry["source"])
        scoped = scope.get(str(source.index_id))
        if scoped is None or any(
            getattr(source, name) != getattr(scoped[0], name)
            for name in ("document_id", "chunk_set_id", "index_id")
        ):
            raise DatasetError("Saved candidate escaped the original source scope")
        chunk = scoped[1].get(str(source.chunk_id))
        identity = (source.index_id, source.chunk_id)
        if (
            chunk is None
            or identity in seen
            or source.ordinal != chunk.ordinal
            or (entry["text_sha256"] != chunk.sha256 or source.citations != chunk.citations)
        ):
            raise DatasetError("Saved candidate differs from immutable source catalog")
        seen.add(identity)
        candidates.append(Candidate(entry["score"], chunk, source, entry["score_details"]))
    bundle = organize(
        candidates,
        top_k=5,
        max_chars=1200,
        min_score=None,
        overlap_ratio=settings.retrieval_overlap_ratio,
    )
    return RetrievalResponse(
        **{
            **before.model_dump(),
            **bundle.model_dump(),
            "request_id": request_id,
            "model_requests": before.model_requests,
            "model_input_tokens": before.model_input_tokens,
            "policy": {
                **before.policy,
                "max_context_chars": 1200,
                "offline_from_request_id": str(before.request_id),
                "candidate_pool_sha256": fingerprint(trace),
                "offline_context_repack": True,
                "incremental_model_calls": 0,
                "model_usage_semantics": "logical_baseline_usage_reused; no_new_charge",
            },
        }
    )


class Runtime:
    def __init__(self, settings):
        self.settings, self.stack, self.keywords = settings, ExitStack(), {}

    def __enter__(self):
        try:
            self.database = Database.for_local_cli(self.settings)
            self.stack.callback(self.database.close)
            objects = S3ObjectStore(self.settings)
            self.stack.callback(objects.close)
            self.documents = DocumentStorage(self.database, objects, default_parsers(self.settings))
            store = QdrantStore(
                self.settings.qdrant_url, self.settings.qdrant_api_key.get_secret_value()
            )
            self.stack.callback(store.close)
            self.vectors = VectorIndexService(self.database, store, self.settings)
            self.documents.check()
            self.vectors.check()
            self.embedder = DashScopeQueryEmbedder(self.database, self.settings)
            self.rewriter = DashScopeQueryRewriter(self.database, self.settings)
            return self
        except BaseException:
            self.stack.close()
            raise

    def keyword(self, prefix):
        if prefix not in self.keywords:
            settings = self.settings.model_copy(update={"opensearch_index_prefix": prefix})
            store = OpenSearchStore(settings)
            self.stack.callback(store.close)
            self.keywords[prefix] = KeywordIndexService(self.vectors, store)
            self.keywords[prefix].check()
        return self.keywords[prefix]

    def __exit__(self, *args):
        self.stack.close()


def runtime_identity(runtime, release):
    code = sorted((ROOT / "app").rglob("*.py")) + [Path(__file__).resolve()]
    profiles = {
        "embedding": runtime.embedder.profile.model_dump(),
        "query_rewrite": runtime.rewriter.profile.model_dump(),
        "keyword_schema_sha256": SCHEMA_SHA,
        "hybrid_rrf_constant": runtime.settings.hybrid_rrf_constant,
        "retrieval_overlap_ratio": runtime.settings.retrieval_overlap_ratio,
        "table_header_rows": runtime.settings.chunk_table_header_rows,
        "model_job_budget_cny": str(runtime.settings.model_job_budget_cny),
        "model_monthly_budget_cny": str(runtime.settings.model_monthly_budget_cny),
    }
    return {
        "dataset_release_sha256": release.release_sha256,
        "plan_sha256": fingerprint(PLAN),
        "profiles": profiles,
        "profiles_sha256": fingerprint(profiles),
        "source_code_sha256": {
            p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()) for p in code
        },
    }


def policy_options(arms):
    return {fingerprint(ARMS[name]["chunk_options"]): ARMS[name]["chunk_options"] for name in arms}


def planned_chunk_counts(runtime, release, inputs, arms):
    corpus = {d.document_key: d for d in release.documents}
    keys = sorted({key for item in inputs for key in item["requested_documents"]})
    parsed = {}
    for key in keys:
        document = corpus[key]
        if document.organization != "aurora" or document.knowledge_base != "general":
            raise DatasetError("The experiment only binds its explicitly approved public scope")
        raw = (release.root / document.source_path).read_bytes()
        if sha256(raw) != document.original_sha256:
            raise DatasetError("Source changed before experiment budget preflight")
        result = runtime.documents.parsers.find(".md").parse(raw)
        parsed[key] = (
            result.format,
            [SectionContent.model_validate(asdict(s)) for s in result.sections],
        )
    result = {}
    for policy_sha, options in policy_options(arms).items():
        policy = ChunkPolicy(table_header_rows=runtime.settings.chunk_table_header_rows, **options)
        engine = ChunkEngine(
            policy,
            runtime.settings.chunk_max_chunks,
            runtime.settings.chunk_max_output_chars,
            runtime.settings.chunk_max_citations,
        )
        result[policy_sha] = {
            key: len(engine.build(uuid4(), sections, document_format)[0])
            for key, (document_format, sections) in parsed.items()
        }
    return result


def prepare_phase(runtime, release, prepared, arms, run_dir, run_id, split, expected_counts):
    result = {}
    for policy_sha, options in policy_options(arms).items():
        directory = run_dir / split / "policies" / policy_sha[:16]
        directory.mkdir(parents=True, exist_ok=True)
        binding = bind_corpus(
            release,
            prepared["inputs"],
            runtime.documents,
            runtime.vectors,
            runtime.settings,
            directory / "binding-state.json",
            chunk_options=options,
        )
        catalog = export_catalog(runtime.vectors, binding)
        if {key: len(chunks) for key, chunks in catalog.items()} != expected_counts[policy_sha]:
            raise DatasetError("Actual chunk counts differ from the pre-paid budget envelope")
        exclusive_json(directory / "binding.json", binding)
        exclusive_json(directory / "catalog.json", catalog)
        prefix = f"docmind_exp15_{run_id.hex[:8]}_{policy_sha[:8]}"
        if split == "holdout":
            prefix += "_final"
        keyword = runtime.keyword(prefix)
        refs = [
            IndexReference(**{k: item[k] for k in ("document_id", "chunk_set_id", "index_id")})
            for item in binding["documents"].values()
        ]
        publications = [keyword.build(ref).model_dump(mode="json") for ref in refs]
        keyword.preflight(refs)
        exclusive_json(directory / "keyword-publications.json", publications)
        result[policy_sha] = {
            "binding": binding,
            "catalog": catalog,
            "keyword": keyword,
            "prefix": prefix,
            "directory": directory,
        }
    return result


def readback_evidence(runtime, response):
    reader, count = CitationService(runtime.vectors), 0
    for evidence in response.evidence:
        for source in evidence.sources:
            anchor = reader.read(
                source.document_id,
                source.chunk_set_id,
                source.index_id,
                source.chunk_id,
                0,
                len(evidence.text),
                evidence.text_sha256,
            )
            if anchor.text != evidence.text:
                raise DatasetError("Cross-version source readback disagrees with selected evidence")
            count += 1
    return count


def case_request(item, binding, arm):
    return {
        "question": item["question"],
        "sources": [
            {k: binding["documents"][key][k] for k in ("document_id", "chunk_set_id", "index_id")}
            for key in item["requested_documents"]
        ],
        **ARMS[arm]["request"],
    }


def load_case(path, item, request, arm, split, identity):
    observation = read_json(path)
    if observation.get("state") == "in_flight":
        raise DatasetError(
            "Previous case completion is unknown; automatic paid replay is forbidden"
        )
    validate_observation(observation)
    if any(
        observation.get(key) != value
        for key, value in {
            "case_id": item["case_id"],
            "input_sha256": fingerprint(item),
            "request": request,
            "arm": arm,
            "split": split,
            "plan_sha256": identity["plan_sha256"],
            "profiles_sha256": identity["profiles_sha256"],
        }.items()
    ):
        raise DatasetError("Stored case does not match this immutable experiment")
    return observation


def collect_strategy_case(
    runtime, release, case, item, arm, resources, path, split, identity, parent_id, baseline_path
):
    binding, catalog = resources["binding"], resources["catalog"]
    request = case_request(item, binding, arm)
    if path.exists():
        result = load_case(path, item, request, arm, split, identity)
        if result["metrics"] != retrieval_metrics(release, case, result, binding, catalog):
            raise DatasetError("Stored case metrics disagree with the immutable observation")
        return result
    request_id = uuid4()
    observation = {
        "schema": "strategy-retrieval-observation-v1",
        "case_id": item["case_id"],
        "arm": arm,
        "split": split,
        "request_id": str(request_id),
        "request": request,
        "state": "in_flight",
        "input_sha256": fingerprint(item),
        "started_at": now(),
        "plan_sha256": identity["plan_sha256"],
        "profiles_sha256": identity["profiles_sha256"],
        "retrieval": None,
        "error": None,
        "receipts": [],
        "quote_readbacks": 0,
        "logical_model_calls": 0,
        "timing_scope": "offline_context_repacking_and_readback"
        if arm == "context1200"
        else "full_retrieval_and_readback",
    }
    write_json(path, observation)
    started, fatal = time.perf_counter(), None
    try:
        if arm == "context1200":
            baseline = read_json(baseline_path)
            validate_observation(baseline)
            if baseline["state"] != "completed":
                raise APIError(503, "offline_baseline_unavailable", "冻结的基线候选不可用。")
            response = repack_context(
                baseline["retrieval"],
                binding,
                catalog,
                item["requested_documents"],
                runtime.settings,
                request_id,
            )
        else:
            service = RetrievalService(
                runtime.vectors,
                runtime.embedder,
                runtime.settings,
                keyword_service=resources["keyword"],
                query_rewriter=runtime.rewriter,
            )
            response = service.search(RetrievalRequest(**request), request_id=request_id)
        observation.update(
            state="completed",
            retrieval=response.model_dump(mode="json"),
            quote_readbacks=readback_evidence(runtime, response),
        )
    except Exception as exc:
        code = getattr(exc, "code", type(exc).__name__)
        terminal = terminal_contract_error(code)
        observation.update(
            state="error",
            retrieval=None,
            error={
                "type": type(exc).__name__,
                "code": code,
                "status": getattr(exc, "status_code", None),
                "terminal_contract_error": terminal,
            },
        )
        if not terminal:
            fatal = exc
    observation.update(
        elapsed_seconds=round(time.perf_counter() - started, 4),
        finished_at=now(),
        receipts=[
            r for r in receipts(runtime.database, parent_id) if r["request_id"] == str(request_id)
        ],
    )
    observation["logical_model_calls"] = (
        observation["retrieval"]["model_requests"]
        if observation["retrieval"]
        else len(observation["receipts"])
    )
    observation["metrics"] = retrieval_metrics(release, case, observation, binding, catalog)
    observation["observation_sha256"] = fingerprint(observation)
    write_json(path, observation)
    if fatal is not None:
        raise fatal
    return observation


def execute_phase(runtime, release, prepared, arms, run_dir, manifest, identity, split):
    parent_id = UUID(manifest["run_id"] if split == "dev" else manifest["final_budget_id"])
    counts = planned_chunk_counts(runtime, release, prepared["inputs"], arms)
    envelope = budget_envelope(
        len(prepared["inputs"]),
        sum(n for documents in counts.values() for n in documents.values()),
        arms,
        runtime.rewriter.profile.max_output_tokens,
    )
    if envelope["total_micro_cny"] > micro_cny(runtime.settings.model_job_budget_cny):
        raise DatasetError("Full predeclared phase exceeds its budget; no paid calls were started")
    preflight = {
        "envelope": envelope,
        "chunk_counts": counts,
        "inputs_sha256": fingerprint(prepared),
        "plan_sha256": identity["plan_sha256"],
    }
    exclusive_json(run_dir / split / "preflight.json", preflight)
    exclusive_json(run_dir / split / "inputs.json", prepared)
    cases = {
        c.case_id: c for c in release.select(split, purpose="tuning" if split == "dev" else "final")
    }
    with model_budget_scope(parent_id, runtime.settings.model_job_budget_cny):
        # Every keyword corpus is published before the first question from this split.
        resources = prepare_phase(
            runtime, release, prepared, arms, run_dir, UUID(manifest["run_id"]), split, counts
        )
        summaries, observations = {}, {}
        for arm in arms:
            policy_sha = fingerprint(ARMS[arm]["chunk_options"])
            resource = resources[policy_sha]
            rows = []
            for number, item in enumerate(prepared["inputs"], 1):
                path = run_dir / split / "observations" / arm / (item["case_id"] + ".json")
                baseline_path = (
                    run_dir / split / "observations/baseline" / (item["case_id"] + ".json")
                )
                row = collect_strategy_case(
                    runtime,
                    release,
                    cases[item["case_id"]],
                    item,
                    arm,
                    resource,
                    path,
                    split,
                    identity,
                    parent_id,
                    baseline_path,
                )
                rows.append(row)
                print(
                    json.dumps(
                        {
                            "split": split,
                            "arm": arm,
                            "progress": f"{number}/{len(prepared['inputs'])}",
                            "case_id": item["case_id"],
                            "state": row["state"],
                        }
                    ),
                    flush=True,
                )
            chunk_count = sum(len(chunks) for chunks in resource["catalog"].values())
            summaries[arm] = summarize(rows, chunk_count)
            observations[arm] = [
                {
                    "case_id": row["case_id"],
                    "state": row["state"],
                    "observation_sha256": row["observation_sha256"],
                }
                for row in rows
            ]
    ledger = receipts(runtime.database, parent_id)
    return {
        "schema": "strategy-phase-results-v1",
        "split": split,
        "budget_id": str(parent_id),
        "identity": identity,
        "summaries": summaries,
        "observations": observations,
        "blocked": prepared["blocked"],
        "preflight": preflight,
        "receipts": ledger,
        "model_calls": len(ledger),
        "estimated_micro_cny": sum(r["amount_micro_cny"] for r in ledger),
        "bindings": {
            sha: {
                "binding_sha256": fingerprint(r["binding"]),
                "catalog_sha256": fingerprint(r["catalog"]),
                "keyword_prefix": r["prefix"],
                "directory": str(r["directory"]),
            }
            for sha, r in resources.items()
        },
        "limitation": (
            "explicit source scope; retrieval coverage only; no generated answer evaluation"
        ),
        "availability_affected": any(s["infrastructure_failures"] for s in summaries.values()),
    }


def checked_run_directory(resume):
    if resume is None:
        path = EXPERIMENT_ROOT / str(uuid4())
        path.mkdir(parents=True, exist_ok=False)
        return path
    path = Path(resume)
    if not path.is_absolute():
        raise DatasetError("--resume requires the absolute run directory")
    path = path.resolve()
    if (
        not path.is_relative_to(EXPERIMENT_ROOT.resolve())
        or path.parent != EXPERIMENT_ROOT.resolve()
    ):
        raise DatasetError("Resume target must be an existing owned strategy experiment directory")
    try:
        UUID(path.name)
    except ValueError as exc:
        raise DatasetError("Resume target must have its original UUID directory name") from exc
    if not path.is_dir() or not (path / "run.json").is_file():
        raise DatasetError("Resume target does not contain an existing experiment")
    return path


def ensure_no_unknown_cases(run_dir):
    for path in run_dir.glob("*/observations/*/*.json"):
        if read_json(path).get("state") == "in_flight":
            raise DatasetError(
                "An existing case is in_flight; investigate before any paid continuation"
            )


def main(resume=None):
    settings = Settings()
    if not settings.retrieval_enabled or not settings.keyword_enabled:
        raise DatasetError("This experiment requires configured retrieval and keyword stores")
    if settings.model_job_budget_cny > Decimal("5") or settings.model_monthly_budget_cny > Decimal(
        "50"
    ):
        raise DatasetError(
            "Experiment budgets exceed the confirmed CNY5/job and CNY50/month limits"
        )
    release = load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")
    run_dir = checked_run_directory(resume)
    with run_lock(run_dir / "run.lock"), Runtime(settings) as runtime:
        identity = runtime_identity(runtime, release)
        if resume:
            manifest = read_json(run_dir / "run.json")
            if manifest.get("identity") != identity or manifest.get("plan") != PLAN:
                raise DatasetError(
                    "Resume requires the identical dataset, plan, code and model profiles"
                )
            if manifest.get("run_id") != run_dir.name:
                raise DatasetError("Run identity differs from its owned directory")
            ensure_no_unknown_cases(run_dir)
        else:
            manifest = {
                "schema": "strategy-experiment-run-v1",
                "run_id": run_dir.name,
                "final_budget_id": str(uuid4()),
                "state": "preparing",
                "started_at": now(),
                "identity": identity,
                "plan": copy.deepcopy(PLAN),
                "phase": "dev",
            }
            write_json(run_dir / "run.json", manifest)
        try:
            write_json(
                ROOT / "data/lesson15-latest-run.json",
                {"run_dir": str(run_dir), "run_id": manifest["run_id"], "state": manifest["state"]},
            )
            dev_path = run_dir / "dev-results.json"
            if dev_path.exists():
                dev = read_json(dev_path)
                if dev.get("identity") != identity:
                    raise DatasetError(
                        "Frozen development results have a different experiment identity"
                    )
            else:
                manifest.update(state="running", phase="dev")
                write_json(run_dir / "run.json", manifest)
                prepared = release.model_inputs(
                    "dev", purpose="tuning", capabilities=("retrieval", "answer_generation")
                )
                dev = execute_phase(
                    runtime, release, prepared, list(ARMS), run_dir, manifest, identity, "dev"
                )
                exclusive_json(dev_path, dev)
            decision = select_strategy(dev["summaries"])
            selection = {
                **decision,
                "dataset_release_sha256": release.release_sha256,
                "development_results_sha256": fingerprint(dev),
                **identity,
            }
            freeze_selection(run_dir / "selection.json", selection)
            seal = load_selection(run_dir / "selection.json")
            if seal["selection"] != selection:
                raise DatasetError(
                    "Frozen selection differs from the completed development decision"
                )
            claim = run_dir / "holdout-claim.json"
            claim_holdout(claim, seal, resume=bool(resume and claim.exists()))
            # This is deliberately the first holdout model-input selection in the runner.
            prepared = release.model_inputs(
                "holdout", purpose="final", capabilities=("retrieval", "answer_generation")
            )
            selected = seal["selection"]["selected_arm"]
            final_arms = ["baseline"] if selected == "baseline" else ["baseline", selected]
            manifest.update(
                state="running", phase="holdout", selection_sha256=seal["selection_sha256"]
            )
            write_json(run_dir / "run.json", manifest)
            final_path = run_dir / "holdout-results.json"
            if final_path.exists():
                final = read_json(final_path)
                if final.get("identity") != identity or set(final["summaries"]) != set(final_arms):
                    raise DatasetError("Frozen holdout results disagree with the sealed strategy")
            else:
                final = execute_phase(
                    runtime, release, prepared, final_arms, run_dir, manifest, identity, "holdout"
                )
                exclusive_json(final_path, final)
            result = {
                "schema": "lesson15-strategy-comparison-v1",
                "state": "completed",
                "run_id": manifest["run_id"],
                "run_dir": str(run_dir),
                "selection": seal,
                "dev": dev,
                "holdout": final,
                "model_calls": dev["model_calls"] + final["model_calls"],
                "estimated_micro_cny": dev["estimated_micro_cny"] + final["estimated_micro_cny"],
                "holdout_provenance": (
                    "same-assistant-authored; previously-unexecuted split; not independent or blind"
                ),
                "answer_accuracy_measured": False,
            }
            write_json(ROOT / "data/lesson15-strategy-comparison.json", result)
            manifest.update(
                state="completed",
                phase="finished",
                finished_at=now(),
                model_calls=result["model_calls"],
                estimated_micro_cny=result["estimated_micro_cny"],
            )
            write_json(run_dir / "run.json", manifest)
            write_json(
                ROOT / "data/lesson15-latest-run.json",
                {"run_dir": str(run_dir), "run_id": manifest["run_id"], "state": manifest["state"]},
            )
            print(
                json.dumps(
                    {
                        "state": "completed",
                        "run_dir": str(run_dir),
                        "selected_arm": selected,
                        "model_calls": result["model_calls"],
                    }
                ),
                flush=True,
            )
            return run_dir
        except BaseException as exc:
            manifest.update(
                state="failed",
                failure_type=type(exc).__name__,
                failure_code=getattr(exc, "code", None),
                failed_at=now(),
            )
            write_json(run_dir / "run.json", manifest)
            for phase, parent in (
                ("dev", manifest["run_id"]),
                ("holdout", manifest["final_budget_id"]),
            ):
                write_json(
                    run_dir / phase / "model-receipts.json",
                    receipts(runtime.database, UUID(parent)),
                )
            write_json(
                ROOT / "data/lesson15-latest-run.json",
                {"run_dir": str(run_dir), "run_id": manifest["run_id"], "state": "failed"},
            )
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--resume", help="Absolute existing run directory; never repeats finished cases"
    )
    main(parser.parse_args().resume)
