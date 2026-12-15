"""Experiment integrity, complete catalogs and local bindings without paid calls."""

import copy
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from uuid import uuid4

import pytest
from test_vector_storage import environment as environment
from test_vector_storage import vectors as vectors

from app.documents.chunk_models import ChunkData, ChunkPage
from app.embeddings.contracts import IndexedVector, ProviderBatch
from app.embeddings.dashscope import make_profile
from app.evaluation.artifacts import fingerprint, read_json, write_json
from app.evaluation.binding import CHUNK_OPTIONS, bind_corpus, export_catalog
from app.evaluation.dataset import DatasetError, load_release
from app.evaluation.experiment_seal import claim_holdout, freeze_selection, load_selection
from scripts.build_evaluation_dataset import DESTINATION


def selection():
    return {
        "dataset_release_sha256": "a" * 64,
        "development_report_sha256": "b" * 64,
        "policy": {"max_chars": 128, "candidate_k": 5, "retrieval_mode": "hybrid"},
        "model_configuration_sha256": "c" * 64,
    }


def test_freeze_roundtrip_is_immutable_and_identical_freeze_is_idempotent(tmp_path):
    path = tmp_path / "selection.json"
    payload = selection()
    seal = freeze_selection(path, payload)
    original_bytes = path.read_bytes()
    assert seal["selection_sha256"] == fingerprint(payload)
    assert load_selection(path) == seal
    assert freeze_selection(path, copy.deepcopy(payload)) == seal
    assert path.read_bytes() == original_bytes
    payload["policy"]["candidate_k"] = 99
    assert seal["selection"]["policy"]["candidate_k"] == 5
    with pytest.raises(DatasetError, match="frozen"):
        freeze_selection(path, payload)
    assert path.read_bytes() == original_bytes
    assert list(tmp_path.glob("*.tmp")) == []


def test_competing_freezes_publish_exactly_one_complete_choice(tmp_path):
    path = tmp_path / "selection.json"

    def freeze(index):
        payload = selection()
        payload["policy"]["candidate_k"] = index
        try:
            return freeze_selection(path, payload)
        except DatasetError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(freeze, range(12)))
    successful = [r for r in results if r is not None]
    assert len(successful) == 1
    assert load_selection(path) == successful[0]
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("change", ["digest", "payload", "schema", "extra", "empty"])
def test_load_rejects_changed_or_malformed_selection(tmp_path, change):
    path = tmp_path / "selection.json"
    seal = freeze_selection(path, selection())
    if change == "digest":
        seal["selection_sha256"] = "0" * 64
    elif change == "payload":
        seal["selection"]["policy"]["candidate_k"] = 7
    elif change == "schema":
        seal["schema"] = "unrecognized"
    elif change == "extra":
        seal["ignored"] = True
    else:
        seal["selection"] = {}
    write_json(path, seal)
    with pytest.raises(DatasetError):
        load_selection(path)


@pytest.mark.parametrize("payload", [{}, [], None, {"metric": float("nan")}, {"metric": object()}])
def test_freeze_rejects_non_json_or_empty_selection_before_creating_file(tmp_path, payload):
    path = tmp_path / "selection.json"
    with pytest.raises(DatasetError):
        freeze_selection(path, payload)
    assert not path.exists()


def test_holdout_first_claim_then_only_same_selection_resume(tmp_path):
    seal = freeze_selection(tmp_path / "selection.json", selection())
    path = tmp_path / "holdout.json"
    first = claim_holdout(path, seal)
    original_bytes = path.read_bytes()
    assert first == {
        "schema": "docmind.holdout-claim.v1",
        "selection_sha256": seal["selection_sha256"],
        "state": "started",
    }
    with pytest.raises(DatasetError, match="already claimed"):
        claim_holdout(path, load_selection(tmp_path / "selection.json"))
    assert claim_holdout(path, seal, resume=True) == first
    changed = selection()
    changed["policy"]["candidate_k"] = 8
    changed_seal = freeze_selection(tmp_path / "different.json", changed)
    for resume in (False, True):
        with pytest.raises(DatasetError, match="differs"):
            claim_holdout(path, changed_seal, resume=resume)
    assert path.read_bytes() == original_bytes


def test_resume_cannot_create_an_unclaimed_holdout(tmp_path):
    seal = freeze_selection(tmp_path / "selection.json", selection())
    path = tmp_path / "holdout.json"
    with pytest.raises(DatasetError, match="before"):
        claim_holdout(path, seal, resume=True)
    assert not path.exists()


def test_invalid_seal_cannot_claim_holdout(tmp_path):
    seal = freeze_selection(tmp_path / "selection.json", selection())
    seal["selection"]["policy"]["candidate_k"] = 10
    path = tmp_path / "holdout.json"
    with pytest.raises(DatasetError, match="digest"):
        claim_holdout(path, seal)
    assert not path.exists()


def test_competing_fresh_holdout_claims_allow_exactly_one(tmp_path):
    seal = freeze_selection(tmp_path / "selection.json", selection())
    path = tmp_path / "holdout.json"

    def claim(_):
        try:
            return claim_holdout(path, seal)
        except DatasetError:
            return None

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(claim, range(12)))
    assert sum(r is not None for r in results) == 1
    assert read_json(path)["selection_sha256"] == seal["selection_sha256"]
    assert not list(tmp_path.glob(".*.tmp"))


@pytest.mark.parametrize("operation", ["freeze", "load", "claim"])
def test_all_selection_operations_refuse_paths_outside_project_data(tmp_path, operation):
    outside = tmp_path.resolve().parents[3] / f"escaped-selection-{uuid4().hex}.json"
    with pytest.raises(DatasetError, match="project data"):
        if operation == "freeze":
            freeze_selection(outside, selection())
        elif operation == "load":
            load_selection(outside)
        else:
            seal = freeze_selection(tmp_path / "selection.json", selection())
            claim_holdout(outside, seal)
    assert not outside.exists()


def catalog_fixture(count=205):
    did, sid = uuid4(), uuid4()
    chunks = [
        ChunkData(
            id=uuid4(),
            ordinal=i,
            text="text",
            body_text="text",
            context_text="",
            char_count=4,
            sha256="a" * 64,
            citations=[],
        )
        for i in range(1, count + 1)
    ]
    binding = {
        "documents": {
            "source": {
                "document_id": str(did),
                "chunk_set_id": str(sid),
                "point_count": count,
                "index_id": str(uuid4()),
            }
        }
    }
    calls = []

    def page(document_id, chunk_set_id, after, limit):
        assert (document_id, chunk_set_id, limit) == (did, sid, 100)
        calls.append(after)
        items = chunks[after : after + limit]
        return ChunkPage(
            chunk_set_id=sid,
            chunk_count=count,
            items=items,
            next_after_ordinal=after + limit if after + limit < len(chunks) else None,
        )

    return SimpleNamespace(chunks=SimpleNamespace(chunks=page)), binding, chunks, calls


def test_catalog_exports_all_pages_including_chunks_past_first_hundred():
    vectors, binding, chunks, calls = catalog_fixture()
    catalog = export_catalog(vectors, binding)
    assert calls == [0, 100, 200]
    assert len(catalog["source"]) == 205
    assert catalog["source"][-1]["id"] == str(chunks[-1].id)
    assert [c["ordinal"] for c in catalog["source"]] == list(range(1, 206))


@pytest.mark.parametrize("count", [1, 100, 200])
def test_catalog_handles_exact_page_boundaries(count):
    vectors, binding, _, calls = catalog_fixture(count)
    assert len(export_catalog(vectors, binding)["source"]) == count
    assert calls == list(range(0, count, 100))


@pytest.mark.parametrize(
    "change", ["count", "scope", "truncated", "duplicate_id", "ordinal", "cursor", "empty"]
)
def test_catalog_rejects_corruption_and_nonadvancing_pages(change):
    vectors, binding, chunks, _ = catalog_fixture()
    original = vectors.chunks.chunks

    def corrupt(*args):
        page = original(*args)
        if change == "count":
            return page.model_copy(update={"chunk_count": 204})
        if change == "scope":
            return page.model_copy(update={"chunk_set_id": uuid4()})
        if change == "truncated":
            return page.model_copy(update={"next_after_ordinal": None})
        if change == "duplicate_id":
            page.items[1] = page.items[1].model_copy(update={"id": chunks[0].id})
        elif change == "ordinal":
            page.items[0] = page.items[0].model_copy(update={"ordinal": 2})
        elif change == "cursor":
            return page.model_copy(update={"next_after_ordinal": 0})
        else:
            return page.model_copy(update={"items": []})
        return page

    vectors.chunks.chunks = corrupt
    with pytest.raises(DatasetError):
        export_catalog(vectors, binding)


@pytest.mark.parametrize("count", [0, -1, "205", True])
def test_catalog_rejects_invalid_binding_count_before_request(count):
    vectors, binding, _, calls = catalog_fixture()
    binding["documents"]["source"]["point_count"] = count
    with pytest.raises(DatasetError, match="point count"):
        export_catalog(vectors, binding)
    assert not calls


@pytest.mark.parametrize("change", ["oversized_page", "extra_chunk", "excess_cursor"])
def test_catalog_rejects_extra_results_and_excess_cursor(change):
    vectors, binding, chunks, _ = catalog_fixture(100 if change == "oversized_page" else 1)
    original = vectors.chunks.chunks

    def corrupt(*args):
        page = original(*args)
        if change == "excess_cursor":
            return page.model_copy(update={"next_after_ordinal": 1})
        extra = chunks[-1].model_copy(update={"id": uuid4(), "ordinal": len(chunks) + 1})
        return page.model_copy(update={"items": page.items + [extra]})

    vectors.chunks.chunks = corrupt
    with pytest.raises(DatasetError):
        export_catalog(vectors, binding)


def test_explicit_chunk_options_create_distinct_reusable_bindings_without_mutating_default(
    environment, vectors, tmp_path, monkeypatch
):
    calls = []

    class FakeEmbedding:
        def __init__(self, host, key, budget, dimensions, *, settings=None):
            self.profile = make_profile(host, dimensions)

        def close(self):
            pass

        def embed(self, texts, purpose):
            calls.append(purpose)
            return ProviderBatch(
                tuple(IndexedVector(i, (1.0,) + (0.1,) * 1023) for i, _ in enumerate(texts)), 10
            )

    monkeypatch.setattr("app.evaluation.binding.DashScopeEmbedding", FakeEmbedding)
    release = load_release(DESTINATION)
    inputs = release.model_inputs(capabilities=("retrieval", "answer_generation"))["inputs"][:1]
    original = dict(CHUNK_OPTIONS)
    default = bind_corpus(
        release,
        inputs,
        environment.service,
        vectors,
        environment.settings,
        tmp_path / "default.json",
    )
    explicit = bind_corpus(
        release,
        inputs,
        environment.service,
        vectors,
        environment.settings,
        tmp_path / "explicit.json",
        chunk_options={"max_chars": 128, "overlap_chars": 16},
    )
    key = inputs[0]["requested_documents"][0]
    assert (
        CHUNK_OPTIONS == original == {"max_chars": 64, "overlap_chars": 4, "include_heading": False}
    )
    assert default["chunk_options"] == original
    assert explicit["chunk_options"] == {**original, "max_chars": 128, "overlap_chars": 16}
    assert default["documents"][key]["document_id"] == explicit["documents"][key]["document_id"]
    assert default["documents"][key]["chunk_set_id"] != explicit["documents"][key]["chunk_set_id"]
    count = len(calls)
    again = bind_corpus(
        release,
        inputs,
        environment.service,
        vectors,
        environment.settings,
        tmp_path / "explicit.json",
        chunk_options={"max_chars": 128, "overlap_chars": 16},
    )
    assert again == explicit and len(calls) == count
    assert len(export_catalog(vectors, explicit)[key]) == explicit["documents"][key]["point_count"]
    with pytest.raises(DatasetError, match="does not match"):
        bind_corpus(
            release,
            inputs,
            environment.service,
            vectors,
            environment.settings,
            tmp_path / "default.json",
            chunk_options={"max_chars": 128, "overlap_chars": 16},
        )
    assert len(calls) == count


def test_explicit_policy_unknown_embedding_is_not_automatically_replayed(
    environment, vectors, tmp_path, monkeypatch
):
    calls = []

    class FailedEmbedding:
        def __init__(self, host, key, budget, dimensions, *, settings=None):
            self.profile = make_profile(host, dimensions)

        def close(self):
            pass

        def embed(self, *args):
            calls.append("unknown")
            raise RuntimeError("completion unknown fixture")

    monkeypatch.setattr("app.evaluation.binding.DashScopeEmbedding", FailedEmbedding)
    release = load_release(DESTINATION)
    inputs = release.model_inputs(capabilities=("retrieval", "answer_generation"))["inputs"][:1]
    path = tmp_path / "explicit-unknown.json"
    arguments = (release, inputs, environment.service, vectors, environment.settings, path)
    options = {"max_chars": 96, "overlap_chars": 8}
    with pytest.raises(RuntimeError, match="unknown"):
        bind_corpus(*arguments, chunk_options=options)
    assert read_json(path)["embedding_state"] == "in_flight"
    with pytest.raises(DatasetError, match="no automatic paid replay"):
        bind_corpus(*arguments, chunk_options=options)
    assert calls == ["unknown"]


@pytest.mark.parametrize(
    "options", [{"max_chars": 31}, {"max_chars": 64, "overlap_chars": 64}, {"unknown": 1}]
)
def test_invalid_explicit_options_fail_before_storage_or_model_access(options, tmp_path):
    with pytest.raises(DatasetError, match="Invalid explicit"):
        bind_corpus(None, None, None, None, None, tmp_path / "binding.json", chunk_options=options)
