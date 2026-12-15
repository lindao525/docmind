"""No-fee checks of the frozen selection rule and non-replaying case journals."""

import copy
from decimal import Decimal
from types import SimpleNamespace
from uuid import uuid4

import pytest

from app.documents.chunk_models import ChunkCitation, ChunkData
from app.embeddings.budget import embedding_cost, micro_cny
from app.errors import APIError
from app.evaluation.artifacts import fingerprint, read_json, write_json
from app.evaluation.dataset import DatasetError, sha256
from app.evaluation.experiment_seal import claim_holdout, freeze_selection, load_selection
from app.generation.budget import generation_cost
from app.retrieval.models import EvidenceSource, RetrievalResponse
from app.retrieval.organizer import Candidate, organize
from scripts import run_strategy_experiment as experiment


def summary(quality=(0.8, 0.7, 0.6), calls=30, chunks=40):
    result = {
        "logical_model_calls": calls,
        "actual_model_calls": calls,
        "index_chunk_count": chunks,
        "at_k": {k: {} for k in ("1", "3", "5")},
    }
    for k in ("1", "3", "5"):
        for name in ("source_span_recall", "fact_evidence_coverage"):
            result["at_k"][k][name] = {"macro_mean": 0.5, "denominator": 24}
    for (k, name), value in zip(
        (("3", "source_span_recall"), ("3", "fact_evidence_coverage"), ("1", "source_span_recall")),
        quality,
        strict=True,
    ):
        result["at_k"][k][name]["macro_mean"] = value
    return result


def summaries():
    return {name: summary() for name in experiment.ARMS}


def test_plan_contains_five_fixed_single_factor_arms_and_does_not_change_runtime_defaults():
    arms = experiment.ARMS
    assert list(arms) == ["baseline", "larger_chunks", "no_overlap", "context1200", "query_rewrite"]
    baseline = arms["baseline"]
    changes = {
        "larger_chunks": ("chunk_options", "max_chars", 128),
        "no_overlap": ("chunk_options", "overlap_chars", 0),
        "context1200": ("request", "max_context_chars", 1200),
        "query_rewrite": ("request", "rewrite_query", True),
    }
    for name, (group, key, value) in changes.items():
        expected = copy.deepcopy(baseline)
        expected[group][key] = value
        actual = {k: v for k, v in arms[name].items() if k != "offline_from"}
        assert actual == expected
    assert arms["context1200"]["offline_from"] == "baseline"
    assert experiment.PLAN["answer_generation"] is False
    assert experiment.PLAN["context_repack_accounting"].startswith("zero_new_receipts")


def test_quality_tie_keeps_baseline_even_with_cheaper_and_smaller_new_arms():
    values = summaries()
    values["context1200"] = summary(calls=0, chunks=1)
    assert experiment.select_strategy(values)["selected_arm"] == "baseline"


def test_selection_lexicographic_source_span_then_fact_then_top_one():
    values = summaries()
    values["larger_chunks"] = summary((0.81, 0.0, 0.0))
    values["no_overlap"] = summary((0.80, 1.0, 1.0))
    assert experiment.select_strategy(values)["selected_arm"] == "larger_chunks"
    values["no_overlap"] = summary((0.81, 0.01, 0.0))
    assert experiment.select_strategy(values)["selected_arm"] == "no_overlap"
    values["query_rewrite"] = summary((0.81, 0.01, 0.01))
    assert experiment.select_strategy(values)["selected_arm"] == "query_rewrite"


def test_equal_improvement_uses_logical_deployment_calls_then_chunks_then_fixed_order():
    values = summaries()
    for name in ("larger_chunks", "no_overlap", "query_rewrite"):
        values[name] = summary((0.9, 0.8, 0.7), calls=60, chunks=40)
    values["no_overlap"]["logical_model_calls"] = 30
    values["query_rewrite"]["actual_model_calls"] = 0
    assert experiment.select_strategy(values)["selected_arm"] == "no_overlap"
    values["larger_chunks"]["logical_model_calls"] = 30
    values["no_overlap"]["index_chunk_count"] = 39
    assert experiment.select_strategy(values)["selected_arm"] == "no_overlap"
    values["larger_chunks"]["index_chunk_count"] = 39
    assert experiment.select_strategy(values)["selected_arm"] == "larger_chunks"


@pytest.mark.parametrize("change", ["missing_arm", "denominator", "none", "nan"])
def test_selection_rejects_missing_or_incomparable_results(change):
    values = summaries()
    if change == "missing_arm":
        values.pop("no_overlap")
    elif change == "denominator":
        values["query_rewrite"]["at_k"]["3"]["source_span_recall"]["denominator"] = 23
    else:
        values["larger_chunks"]["at_k"]["3"]["source_span_recall"]["macro_mean"] = (
            None if change == "none" else float("nan")
        )
    with pytest.raises(DatasetError):
        experiment.select_strategy(values)


def test_dev_budget_envelope_includes_three_query_arms_maximum_rewrites_and_all_documents():
    envelope = experiment.budget_envelope(30, 80, list(experiment.ARMS), 512)
    assert envelope["ordinary_query_embedding_micro_cny"] == 3 * 30 * embedding_cost(8192)
    assert envelope["rewrite_query_embedding_micro_cny"] == 3 * 30 * embedding_cost(8192)
    assert envelope["rewrite_generation_micro_cny"] == 30 * generation_cost(128000, 512)
    assert envelope["document_embedding_micro_cny"] == 80 * embedding_cost(8192)
    assert envelope["total_micro_cny"] < micro_cny(Decimal("5"))
    assert experiment.budget_envelope(30, 0, ["context1200"], 512)["total_micro_cny"] == 0


def test_holdout_envelope_only_contains_preselected_arms():
    baseline = experiment.budget_envelope(14, 20, ["baseline"], 512)
    rewrite = experiment.budget_envelope(14, 20, ["baseline", "query_rewrite"], 512)
    assert baseline["rewrite_generation_micro_cny"] == 0
    assert rewrite["rewrite_generation_micro_cny"] == 14 * generation_cost(128000, 512)
    assert rewrite["arms"] == ["baseline", "query_rewrite"]


def test_frozen_dev_results_and_selection_cannot_be_changed_after_holdout_claim(tmp_path):
    values = summaries()
    values["larger_chunks"] = summary((0.9, 0.7, 0.6))
    dev = {"summaries": values, "dataset_release_sha256": "a" * 64}
    path = tmp_path / "dev-results.json"
    experiment.exclusive_json(path, dev)
    assert read_json(path) == dev
    assert experiment.exclusive_json(path, dev) == dev
    decision = experiment.select_strategy(values)
    seal = freeze_selection(
        tmp_path / "selection.json",
        {
            **decision,
            "development_results_sha256": fingerprint(dev),
            "dataset_release_sha256": "a" * 64,
            "plan_sha256": fingerprint(experiment.PLAN),
        },
    )
    claim_holdout(tmp_path / "claim.json", load_selection(tmp_path / "selection.json"))
    dev["summaries"]["query_rewrite"] = summary((1.0, 1.0, 1.0))
    with pytest.raises(DatasetError, match="immutable"):
        experiment.exclusive_json(path, dev)
    assert load_selection(tmp_path / "selection.json") == seal


def context_fixture():
    did, sid, iid = uuid4(), uuid4(), uuid4()
    chunks, candidates, trace = [], [], []
    for i, letter in enumerate(("甲", "乙"), 1):
        text = letter * 400
        chunk = ChunkData(
            id=uuid4(),
            ordinal=i,
            text=text,
            body_text=text,
            context_text="",
            char_count=len(text),
            sha256=sha256(text.encode()),
            citations=[
                ChunkCitation(
                    section_index=i,
                    start_char=0,
                    end_char=len(text),
                    chunk_start_char=0,
                    chunk_end_char=len(text),
                )
            ],
        )
        source = EvidenceSource(
            document_id=did,
            chunk_set_id=sid,
            index_id=iid,
            chunk_id=chunk.id,
            ordinal=i,
            filename="fixture.md",
            citations=chunk.citations,
        )
        candidate = Candidate(1 / i, chunk, source, {})
        candidates.append(candidate)
        chunks.append(chunk.model_dump(mode="json"))
        trace.append(
            {
                "source": source.model_dump(mode="json"),
                "text_sha256": chunk.sha256,
                "score": candidate.score,
                "score_details": {},
            }
        )
    bundle = organize(candidates, top_k=5, max_chars=6000, min_score=None, overlap_ratio=1.0)
    response = RetrievalResponse(
        **bundle.model_dump(),
        request_id=uuid4(),
        question="question",
        profile_sha256="a" * 64,
        model_input_tokens=12,
        model_requests=1,
        sources=[{"document_id": did, "chunk_set_id": sid, "index_id": iid}],
        policy={
            "first_stage_candidates": trace,
            "rerank": False,
            "rewrite_query": False,
            "max_context_chars": 6000,
        },
    )
    binding = {
        "documents": {
            "source": {"document_id": str(did), "chunk_set_id": str(sid), "index_id": str(iid)}
        }
    }
    return response, binding, {"source": chunks}


def test_context_arm_repacks_complete_pool_without_new_model_calls_but_retains_logical_usage():
    response, binding, catalog = context_fixture()
    original = response.model_dump(mode="json")
    after = experiment.repack_context(
        original,
        binding,
        catalog,
        ["source"],
        SimpleNamespace(retrieval_overlap_ratio=1.0),
        uuid4(),
    )
    assert after.context_chars <= 1200
    assert after.model_requests == 1 and after.model_input_tokens == 12
    assert after.policy["incremental_model_calls"] == 0
    assert after.policy["first_stage_candidates"] == response.policy["first_stage_candidates"]
    assert len(after.evidence) < len(response.evidence)
    assert response.model_dump(mode="json") == original


@pytest.mark.parametrize("change", ["scope", "text_digest", "duplicate", "citation"])
def test_context_repack_rejects_saved_candidate_tampering(change):
    response, binding, catalog = context_fixture()
    saved = response.model_dump(mode="json")
    entry = saved["policy"]["first_stage_candidates"][0]
    if change == "scope":
        entry["source"]["index_id"] = str(uuid4())
    elif change == "text_digest":
        entry["text_sha256"] = "0" * 64
    elif change == "duplicate":
        saved["policy"]["first_stage_candidates"].append(copy.deepcopy(entry))
    else:
        entry["source"]["citations"][0]["end_char"] -= 1
    with pytest.raises(DatasetError):
        experiment.repack_context(
            saved,
            binding,
            catalog,
            ["source"],
            SimpleNamespace(retrieval_overlap_ratio=1.0),
            uuid4(),
        )


def case_harness(monkeypatch, error=None):
    calls, ledger = [], []

    class RetrievalDouble:
        def __init__(self, *args, **kwargs):
            pass

        def search(self, request, *, request_id):
            calls.append(request.question)
            ledger.append(
                {
                    "request_id": str(request_id),
                    "amount_micro_cny": 10,
                    "status": "succeeded",
                    "operation": "generation",
                }
            )
            if error:
                raise error
            return SimpleNamespace(model_dump=lambda **_: {"model_requests": 1})

    monkeypatch.setattr(experiment, "RetrievalService", RetrievalDouble)
    monkeypatch.setattr(experiment, "readback_evidence", lambda *a: 0)
    monkeypatch.setattr(experiment, "receipts", lambda *a: ledger)
    monkeypatch.setattr(
        experiment,
        "retrieval_metrics",
        lambda release, case, observation, *a: {
            "trace_available": observation["retrieval"] is not None
        },
    )
    runtime = SimpleNamespace(
        database=None, vectors=None, embedder=None, settings=None, rewriter=None
    )
    item = {"case_id": "case-1", "question": "question", "requested_documents": ["source"]}
    binding = {
        "documents": {
            "source": {k: str(uuid4()) for k in ("document_id", "chunk_set_id", "index_id")}
        }
    }
    resources = {"binding": binding, "catalog": {}, "keyword": None}
    identity = {"plan_sha256": "a" * 64, "profiles_sha256": "b" * 64}
    return runtime, item, resources, identity, calls


def test_finished_case_is_reused_with_no_additional_model_call(tmp_path, monkeypatch):
    runtime, item, resource, identity, calls = case_harness(monkeypatch)
    path = tmp_path / "case.json"
    args = (
        runtime,
        None,
        None,
        item,
        "query_rewrite",
        resource,
        path,
        "dev",
        identity,
        uuid4(),
        tmp_path / "baseline.json",
    )
    first = experiment.collect_strategy_case(*args)
    assert first["state"] == "completed" and first["logical_model_calls"] == 1
    assert experiment.collect_strategy_case(*args) == first
    assert calls == ["question"]


def test_expected_contract_error_is_zero_trace_terminal_and_never_replayed(tmp_path, monkeypatch):
    runtime, item, resource, identity, calls = case_harness(
        monkeypatch, APIError(503, "query_rewrite_number_drift", "fixture")
    )
    args = (
        runtime,
        None,
        None,
        item,
        "query_rewrite",
        resource,
        tmp_path / "case.json",
        "dev",
        identity,
        uuid4(),
        tmp_path / "baseline.json",
    )
    first = experiment.collect_strategy_case(*args)
    assert first["state"] == "error" and first["metrics"]["trace_available"] is False
    assert first["error"]["terminal_contract_error"] is True
    assert first["logical_model_calls"] == 1 and len(first["receipts"]) == 1
    assert experiment.collect_strategy_case(*args) == first
    assert calls == ["question"]


def test_transport_error_saves_receipts_and_stops_then_explicit_resume_skips_it(
    tmp_path, monkeypatch
):
    error = APIError(503, "query_rewrite_generation_transport", "fixture")
    runtime, item, resource, identity, calls = case_harness(monkeypatch, error)
    path = tmp_path / "case.json"
    args = (
        runtime,
        None,
        None,
        item,
        "query_rewrite",
        resource,
        path,
        "dev",
        identity,
        uuid4(),
        tmp_path / "baseline.json",
    )
    with pytest.raises(APIError):
        experiment.collect_strategy_case(*args)
    saved = read_json(path)
    assert saved["state"] == "error" and saved["error"]["terminal_contract_error"] is False
    assert len(saved["receipts"]) == 1 and saved["retrieval"] is None
    assert experiment.collect_strategy_case(*args) == saved
    assert calls == ["question"]


def test_unknown_inflight_case_is_not_replayed(tmp_path, monkeypatch):
    runtime, item, resource, identity, calls = case_harness(monkeypatch)
    path = tmp_path / "case.json"
    write_json(path, {"state": "in_flight"})
    with pytest.raises(DatasetError, match="unknown"):
        experiment.collect_strategy_case(
            runtime,
            None,
            None,
            item,
            "query_rewrite",
            resource,
            path,
            "dev",
            identity,
            uuid4(),
            tmp_path / "baseline.json",
        )
    assert not calls


def test_completed_case_with_changed_request_cannot_be_reused(tmp_path, monkeypatch):
    runtime, item, resource, identity, calls = case_harness(monkeypatch)
    path = tmp_path / "case.json"
    args = (
        runtime,
        None,
        None,
        item,
        "query_rewrite",
        resource,
        path,
        "dev",
        identity,
        uuid4(),
        tmp_path / "baseline.json",
    )
    experiment.collect_strategy_case(*args)
    item["question"] = "changed question"
    with pytest.raises(DatasetError, match="immutable"):
        experiment.collect_strategy_case(*args)
    assert calls == ["question"]
