"""Release integrity, source labels, leakage boundaries and chunk-independent golds."""

import json
import shutil

import pytest

from app.evaluation.alignment import align_evidence
from app.evaluation.dataset import (
    DatasetError,
    load_release,
    question_key,
    safe_read,
    sha256,
    strict_json,
    summarize,
)
from scripts.build_evaluation_dataset import DESTINATION, ROOT, artifacts, build
from scripts.verify_evaluation_dataset import chunk_document


@pytest.fixture(scope="module")
def release():
    return load_release(DESTINATION, baseline_path=ROOT / "examples/baseline-smoke.json")


@pytest.fixture
def copied(tmp_path):
    target = tmp_path / "release"
    shutil.copytree(DESTINATION, target)
    return target


def rewrite_record(root, filename, mutate):
    records = [
        json.loads(line) for line in (root / filename).read_text(encoding="utf-8").splitlines()
    ]
    mutate(records)
    raw = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n").encode()
    (root / filename).write_bytes(raw)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    manifest["file_sha256"][filename] = sha256(raw)
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


def test_release_counts_and_all_label_classes(release):
    result = summarize(release)
    assert result["counts"] == {
        "documents": 18,
        "cases": 48,
        "dev": 32,
        "holdout": 16,
        "groups": 12,
    }
    assert result["answerability"] == {
        "full": 29,
        "partial": 3,
        "absent": 8,
        "conflict": 4,
        "denied": 4,
    }
    assert result["evidence_annotations"] == 44 and result["fact_annotations"] == 35
    assert result["model_calls"] == 0 and result["formal_quality_metrics"] is False


def test_families_and_paraphrases_do_not_cross_splits(release):
    dev = {c.group_id for c in release.select()}
    held = {c.group_id for c in release.select("holdout", purpose="final")}
    assert not dev & held and len(dev) == 8 and len(held) == 4
    docs = {d.document_key: d for d in release.documents}
    for case in release.cases:
        assert {
            release.manifest.family_groups[docs[d].family] for d in case.requested_documents
        } == {case.group_id}


def test_holdout_requires_explicit_final_purpose(release):
    assert len(release.select()) == 32
    with pytest.raises(DatasetError):
        release.select("holdout")
    assert len(release.select("holdout", purpose="final")) == 16
    with pytest.raises(DatasetError):
        release.select("all", purpose="final")
    with pytest.raises(DatasetError):
        release.select(purpose="unknown")


def test_input_projection_excludes_gold_and_reports_unimplemented_auth(release):
    payload = release.model_inputs(capabilities=("retrieval", "answer_generation"))
    assert len(payload["inputs"]) == 30 and len(payload["blocked"]) == 2
    assert all(set(c) == {"case_id", "question", "requested_documents"} for c in payload["inputs"])
    assert all(c["missing_capabilities"] == ["tenant_authorization"] for c in payload["blocked"])
    assert "731" not in json.dumps(payload) and "reference_answer" not in json.dumps(payload)
    all_blocked = release.model_inputs()
    assert all_blocked["inputs"] == [] and len(all_blocked["blocked"]) == 32


def test_rebuild_is_byte_reproducible_and_never_overwrites_existing_release(copied):
    expected = artifacts()
    assert all((DESTINATION / k).read_bytes() == v for k, v in expected.items())
    before = (copied / "dev.jsonl").read_bytes()
    (copied / "dev.jsonl").write_bytes(before + b"changed")
    with pytest.raises(DatasetError):
        build(copied)
    assert (copied / "dev.jsonl").read_bytes() == before + b"changed"


@pytest.mark.parametrize(
    "path",
    [
        "../outside.json",
        "/absolute.json",
        "C:/secret",
        "corpus/../manifest.json",
        "corpus\\file.md",
        "./manifest.json",
        "",
        "manifest.json/extra",
    ],
)
def test_release_paths_cannot_escape_or_alias(copied, path):
    with pytest.raises(DatasetError):
        safe_read(copied, path)


@pytest.mark.parametrize("raw", [b'{"a":1,"a":2}', b"{bad}", b"\xff", b'{"x":{"a":1,"a":2}}'])
def test_strict_json_rejects_corrupt_and_duplicate_keys(raw):
    with pytest.raises(DatasetError):
        strict_json(raw)


def test_file_digest_change_is_detected(copied):
    target = copied / "corpus/travel-policy.md"
    target.write_bytes(target.read_bytes() + b"tamper")
    with pytest.raises(DatasetError, match="digest"):
        load_release(copied)


@pytest.mark.parametrize(
    "case",
    [
        "quote",
        "range",
        "section",
        "evidence_id",
        "fact_ref",
        "outcome",
        "scope",
        "owner",
        "qrels",
        "checked_scope",
        "duplicate_case",
    ],
)
def test_semantic_label_invariants_survive_rehash_attempts(copied, case):
    def mutate(records):
        record = records[0]
        if case == "quote":
            record["evidence"][0]["quote"] = "not in source"
        if case == "range":
            record["evidence"][0]["end_char"] += 1
        if case == "section":
            record["evidence"][0]["section_index"] = 99
        if case == "evidence_id":
            record["evidence"] *= 2
        if case == "fact_ref":
            record["required_facts"][0]["evidence_groups"] = [["unknown"]]
        if case == "outcome":
            record["expected_outcome"] = "insufficient_evidence"
        if case == "scope":
            record["requested_documents"] = ["unknown-document"]
        if case == "owner":
            record["actor_organization"] = "borealis"
        if case == "qrels":
            record["qrels"][0]["grade"] = 0
        if case == "checked_scope":
            record["checked_documents"] = []
        if case == "duplicate_case":
            records[1]["case_id"] = record["case_id"]

    rewrite_record(copied, "dev.jsonl", mutate)
    with pytest.raises(DatasetError):
        load_release(copied)


def test_cross_split_question_duplicate_is_rejected_even_after_hash_refresh(copied, release):
    question = release.select()[0].question
    rewrite_record(copied, "holdout.jsonl", lambda records: records[0].update(question=question))
    with pytest.raises(DatasetError, match="question"):
        load_release(copied)


def test_split_lock_prevents_unannounced_reassignment(copied):
    def mutate(records):
        records[0]["group_id"] = "idempotency"

    rewrite_record(copied, "dev.jsonl", mutate)
    with pytest.raises(DatasetError, match="split"):
        load_release(copied)


def test_baseline_exposure_hash_is_part_of_release(copied, tmp_path):
    baseline = tmp_path / "smoke.json"
    baseline.write_text('{"cases":[]}', encoding="utf-8")
    with pytest.raises(DatasetError, match="exposure"):
        load_release(copied, baseline_path=baseline)


def test_question_normalization_is_not_mistaken_for_semantic_similarity():
    assert question_key("ＡＰＩ 额度？") == question_key("api额度")
    assert question_key("期限多久") != question_key("可以保留多少小时")


@pytest.mark.parametrize("size", [64, 160])
def test_all_source_labels_align_under_two_real_chunk_policies(release, size):
    chunks = {d.document_key: chunk_document(release, d, size) for d in release.documents}
    mapped = []
    for case in release.cases:
        alignment = align_evidence(release, case, {k: chunks[k] for k in case.requested_documents})
        mapped.extend(alignment.values())
    assert len(mapped) == 44 and all(m["fully_covered"] for m in mapped)
    if size == 64:
        assert any(len(m["chunks"]) > 1 for m in mapped)


def test_alignment_exposes_missing_evidence_instead_of_changing_gold(release):
    case = release.select()[0]
    mapping = align_evidence(release, case, {})
    assert mapping and all(not item["fully_covered"] for item in mapping.values())


@pytest.mark.parametrize("case", ["changed_text", "wrong_range", "duplicate_chunk", "wrong_source"])
def test_alignment_does_not_trust_chunk_text_or_source_positions(release, case):
    question = release.select()[0]
    document = next(
        d for d in release.documents if d.document_key == question.requested_documents[0]
    )
    chunks = chunk_document(release, document, 160)
    if case == "changed_text":
        chunks[0].text += "tampered"
    if case == "wrong_range":
        chunks[0].citations[0].end_char = 999999
    if case == "duplicate_chunk":
        chunks.append(chunks[0])
    if case == "wrong_source":
        chunks[0].citations[0].start_char += 1
    with pytest.raises(DatasetError):
        align_evidence(release, question, {document.document_key: chunks})


def test_alignment_rejects_out_of_scope_bindings(release):
    with pytest.raises(DatasetError):
        align_evidence(release, release.select()[0], {"unknown": []})


def test_schema_version_and_unknown_fields_are_rejected(copied):
    path = copied / "manifest.json"
    body = json.loads(path.read_text(encoding="utf-8"))
    body["schema_version"] = "invented-v9"
    path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(DatasetError):
        load_release(copied)
