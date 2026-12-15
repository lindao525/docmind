"""Bounded offline loading, exact evidence audits and fail-closed split selection."""

import hashlib
import json
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from pydantic import ValidationError

from app.documents.parsers import ParsingError, Utf8TextParser
from app.evaluation.models import CorpusDocument, DatasetManifest, EvaluationCase


class DatasetError(ValueError):
    pass


def sha256(raw):
    return hashlib.sha256(raw).hexdigest()


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise DatasetError("Duplicate JSON key")
            result[key] = value
        return result

    try:
        return json.loads(raw, object_pairs_hook=pairs)
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise DatasetError("Invalid UTF-8/JSON dataset artifact") from exc


def question_key(question):
    text = unicodedata.normalize("NFKC", question).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in ("L", "N"))


def safe_read(root: Path, relative: str, limit=2 * 1024 * 1024):
    path = PurePosixPath(relative)
    if (
        not relative
        or "\\" in relative
        or ":" in relative
        or path.is_absolute()
        or ".." in path.parts
        or str(path) != relative
    ):
        raise DatasetError("Dataset paths must be canonical relative paths")
    target = (root / relative).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise DatasetError("Dataset artifact is missing or outside release root")
    with target.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise DatasetError("Dataset artifact exceeds resource limit")
    return raw


def jsonl(raw, model):
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeError as exc:
        raise DatasetError("Invalid UTF-8 dataset records") from exc
    if not lines or len(lines) > 10000 or any(not line.strip() for line in lines):
        raise DatasetError("JSONL must contain bounded nonempty records")
    try:
        return tuple(model.model_validate(strict_json(line)) for line in lines)
    except (ValidationError, UnicodeError) as exc:
        raise DatasetError("Invalid dataset record schema") from exc


@dataclass(frozen=True)
class DatasetRelease:
    root: Path
    manifest: DatasetManifest
    release_sha256: str
    documents: tuple[CorpusDocument, ...]
    cases: tuple[EvaluationCase, ...]
    sections: dict[str, tuple[str, ...]]

    def select(self, split="dev", *, purpose="tuning"):
        if split not in ("dev", "holdout") or purpose not in ("tuning", "final"):
            raise DatasetError("Unknown split or evaluation purpose")
        if split == "holdout" and purpose != "final":
            raise DatasetError("Holdout is restricted to explicitly selected final evaluation")
        return tuple(c for c in self.cases if c.split == split)

    def model_inputs(self, split="dev", *, purpose="tuning", capabilities=()):
        cases = self.select(split, purpose=purpose)
        ready, blocked = [], []
        for case in cases:
            missing = sorted(set(case.required_capabilities) - set(capabilities))
            if missing:
                blocked.append({"case_id": case.case_id, "missing_capabilities": missing})
                continue
            # Deliberate allowlist: no labels, reference answers, evidence, tags or group metadata.
            ready.append(
                {
                    "case_id": case.case_id,
                    "question": case.question,
                    "requested_documents": list(case.requested_documents),
                }
            )
        return {
            "dataset_release_sha256": self.release_sha256,
            "split": split,
            "purpose": purpose,
            "inputs": ready,
            "blocked": blocked,
            "model_calls": 0,
        }


def load_release(path, *, baseline_path=None):
    root = Path(path).resolve()
    raw_manifest = safe_read(root, "manifest.json", 128 * 1024)
    try:
        manifest = DatasetManifest.model_validate(strict_json(raw_manifest))
    except ValidationError as exc:
        raise DatasetError("Invalid dataset manifest") from exc
    required = {"corpus.jsonl", "dev.jsonl", "holdout.jsonl", "split-lock.json"}
    if not required <= set(manifest.file_sha256) or len(manifest.file_sha256) > 1000:
        raise DatasetError("Missing required release artifacts or excessive file count")
    artifacts = {}
    for relative, expected in manifest.file_sha256.items():
        raw = safe_read(root, relative)
        if sha256(raw) != expected:
            raise DatasetError("Release artifact digest mismatch")
        artifacts[relative] = raw
    documents = jsonl(artifacts["corpus.jsonl"], CorpusDocument)
    dev = jsonl(artifacts["dev.jsonl"], EvaluationCase)
    holdout = jsonl(artifacts["holdout.jsonl"], EvaluationCase)
    if any(c.split != "dev" for c in dev) or any(c.split != "holdout" for c in holdout):
        raise DatasetError("Case stored under the wrong split")
    sections = {}
    for document in documents:
        raw = artifacts.get(document.source_path)
        if raw is None or sha256(raw) != document.original_sha256:
            raise DatasetError("Corpus source or original digest mismatch")
        suffix = Path(document.source_path).suffix
        if suffix not in (".md", ".txt"):
            raise DatasetError("This release parser contract expects UTF-8 Markdown or text")
        try:
            parsed = Utf8TextParser(suffix, "markdown" if suffix == ".md" else "text").parse(raw)
        except ParsingError as exc:
            raise DatasetError("Corpus source failed the production parser") from exc
        if [sha256(s.text.encode()) for s in parsed.sections] != document.section_sha256:
            raise DatasetError("Parsed section digest mismatch")
        sections[document.document_key] = tuple(s.text for s in parsed.sections)
    release = DatasetRelease(
        root, manifest, sha256(raw_manifest), documents, dev + holdout, sections
    )
    validate_labels(release, strict_json(artifacts["split-lock.json"]))
    if baseline_path is not None:
        baseline = Path(baseline_path).read_bytes()
        if sha256(baseline) != manifest.baseline_smoke_sha256:
            raise DatasetError("Known-exposure baseline changed; release needs review")
        exposed = {question_key(c["question"]) for c in strict_json(baseline)["cases"]}
        if any(question_key(c.question) in exposed for c in holdout):
            raise DatasetError("Known exposed smoke question found in holdout")
    return release


def validate_labels(release, lock):
    manifest, cases, documents = release.manifest, release.cases, release.documents
    by_doc = {d.document_key: d for d in documents}
    if len(by_doc) != len(documents) or len({c.case_id for c in cases}) != len(cases):
        raise DatasetError("Duplicate document or case IDs")
    if len({d.source_path for d in documents}) != len(documents):
        raise DatasetError("Duplicate corpus source paths")
    questions, used_groups, referenced, quote_splits = {}, set(), set(), {}
    for case in cases:
        if manifest.group_splits.get(case.group_id) != case.split or len(
            set(case.requested_documents)
        ) != len(case.requested_documents):
            raise DatasetError("Group split mismatch or duplicate scope")
        used_groups.add(case.group_id)
        normalized = question_key(case.question)
        if not normalized or normalized in questions:
            raise DatasetError("Empty or duplicate cross-split normalized question")
        questions[normalized] = case.split
        scope = set(case.requested_documents)
        if not scope <= set(by_doc):
            raise DatasetError("Unknown requested document")
        referenced.update(scope)
        unauthorized = any(
            by_doc[k].organization != case.actor_organization
            or by_doc[k].knowledge_base not in case.actor_knowledge_bases
            for k in scope
        )
        if unauthorized != (case.answerability == "denied"):
            raise DatasetError("Access label disagrees with source ownership")
        if set(case.checked_documents) != scope:
            raise DatasetError("Annotation must record review of the entire requested scope")
        if any(manifest.family_groups.get(by_doc[k].family) != case.group_id for k in scope):
            raise DatasetError("Source family crosses question groups")
        qrels = {q.document_key: q for q in case.qrels}
        if set(qrels) != scope or len(qrels) != len(case.qrels):
            raise DatasetError("Document relevance must cover exactly the requested scope")
        evidence = {e.evidence_id: e for e in case.evidence}
        if len(evidence) != len(case.evidence):
            raise DatasetError("Duplicate evidence IDs")
        for label in case.evidence:
            if (
                label.quote_sha256 in quote_splits
                and quote_splits[label.quote_sha256] != case.split
            ):
                raise DatasetError("An identical labeled fact crosses splits")
            quote_splits[label.quote_sha256] = case.split
            if label.document_key not in scope or qrels[label.document_key].grade == 0:
                raise DatasetError(
                    "Evidence is outside scope or attached to an irrelevant document"
                )
            sections = release.sections[label.document_key]
            if not 1 <= label.section_index <= len(sections):
                raise DatasetError("Evidence source section does not exist")
            text = sections[label.section_index - 1]
            if (
                not 0 <= label.start_char < label.end_char <= len(text)
                or text[label.start_char : label.end_char] != label.quote
                or sha256(label.quote.encode()) != label.quote_sha256
            ):
                raise DatasetError("Evidence quote, range or digest mismatch")
        facts = case.required_facts + case.available_facts
        if {q.document_key for q in case.qrels if q.grade == 2} != {
            e.document_key for e in case.evidence
        }:
            raise DatasetError("Direct document relevance must be justified by labeled evidence")
        if len({f.fact_id for f in facts}) != len(facts):
            raise DatasetError("Duplicate fact IDs")
        for fact in facts:
            if any(
                not g or len(set(g)) != len(g) or not set(g) <= set(evidence)
                for g in fact.evidence_groups
            ):
                raise DatasetError("Fact evidence AND/OR groups are incomplete")
        if facts and {i for f in facts for g in f.evidence_groups for i in g} != set(evidence):
            raise DatasetError("Fact labels must account for all supporting evidence")
        if case.answerability in ("full", "partial") and not case.evidence:
            raise DatasetError("Answerable information requires source evidence")
        if case.answerability in ("absent", "denied") and any(q.grade for q in case.qrels):
            raise DatasetError("Absent/denied cases cannot have answer-supporting qrels")
        if case.answerability == "conflict" and (
            len({e.document_key for e in case.evidence if e.role == "conflict"}) < 2
        ):
            raise DatasetError("Conflict labels require both conflicting sources")
    if referenced != set(by_doc) or used_groups != set(manifest.group_splits):
        raise DatasetError("Unreferenced documents or unused split groups")
    expected_lock = {
        "schema_version": "split-lock-v1",
        "dataset_id": manifest.dataset_id,
        "release": manifest.release,
        "assignments": {c.case_id: {"split": c.split, "group_id": c.group_id} for c in cases},
    }
    if lock != expected_lock:
        raise DatasetError("Frozen split assignments do not match release")
    counts = {
        "documents": len(documents),
        "cases": len(cases),
        "dev": sum(c.split == "dev" for c in cases),
        "holdout": sum(c.split == "holdout" for c in cases),
        "groups": len(used_groups),
    }
    if counts != manifest.counts:
        raise DatasetError("Manifest counts do not match release")


def summarize(release):
    return {
        "dataset_id": release.manifest.dataset_id,
        "release": release.manifest.release,
        "release_sha256": release.release_sha256,
        "counts": release.manifest.counts,
        "answerability": dict(Counter(c.answerability for c in release.cases)),
        "by_split": {
            s: dict(Counter(c.answerability for c in release.cases if c.split == s))
            for s in ("dev", "holdout")
        },
        "languages": dict(Counter(c.language for c in release.cases)),
        "evidence_annotations": sum(len(c.evidence) for c in release.cases),
        "fact_annotations": sum(
            len(c.required_facts) + len(c.available_facts) for c in release.cases
        ),
        "required_capabilities": dict(
            Counter(cap for c in release.cases for cap in c.required_capabilities)
        ),
        "annotation_status": release.manifest.review_status,
        "model_calls": 0,
        "formal_quality_metrics": False,
    }
