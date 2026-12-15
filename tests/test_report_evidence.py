from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.report_evidence import (
    HARD_MAX_BYTES,
    ComparisonContext,
    EvidenceError,
    EvidenceSpec,
    assert_comparable,
    compare_contexts,
    load_evidence,
    load_manifest,
)


def pin(root: Path, raw: bytes, name: str = "evidence.json") -> EvidenceSpec:
    path = root / "data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return EvidenceSpec("sample", f"data/{name}", hashlib.sha256(raw).hexdigest(), "test")


def rejects(code: str):
    return pytest.raises(EvidenceError, match=rf"\[{code}\]$")


def test_read_only_pin_bom_json_and_metadata(tmp_path: Path) -> None:
    spec = pin(tmp_path, b'\xef\xbb\xbf{"count": 3, "private_body": "not report metadata"}')
    source = tmp_path / spec.repo_relative_path
    before = source.stat()
    item = load_evidence(tmp_path, [spec])["sample"]
    assert item.json()["count"] == 3
    assert item.reference() == {
        "id": "sample",
        "repo_relative_path": "data/evidence.json",
        "sha256": spec.expected_sha256,
        "role": "test",
        "size_bytes": len(item.raw_bytes),
    }
    assert "private_body" not in json.dumps(item.reference())
    assert source.stat().st_mtime_ns == before.st_mtime_ns
    assert source.read_bytes() == item.raw_bytes


def test_hash_is_checked_before_parser_and_missing_is_sanitized(tmp_path: Path) -> None:
    spec = pin(tmp_path, b"private malformed data")
    (tmp_path / spec.repo_relative_path).write_bytes(b"changed malformed private data")
    with rejects("HASH_MISMATCH") as error:
        load_evidence(tmp_path, [spec])
    assert error.value.code == "HASH_MISMATCH"
    assert "private" not in str(error.value)
    (tmp_path / spec.repo_relative_path).unlink()
    with rejects("MISSING_SOURCE") as error:
        load_evidence(tmp_path, [spec])
    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize(
    "raw,code",
    [
        (b'{"outer":{"x":1,"x":2}}', "DUPLICATE_JSON_KEY"),
        (b'{"x":NaN}', "NONFINITE_JSON_NUMBER"),
        (b'{"x":Infinity}', "NONFINITE_JSON_NUMBER"),
        (b'{"x":-Infinity}', "NONFINITE_JSON_NUMBER"),
        (b'{"x":1e9999}', "NONFINITE_JSON_NUMBER"),
        (b'{"secret":', "INVALID_JSON"),
        (b'\xff', "INVALID_UTF8"),
    ],
)
def test_strict_json_after_pin(tmp_path: Path, raw: bytes, code: str) -> None:
    item = load_evidence(tmp_path, [pin(tmp_path, raw)])["sample"]
    with rejects(code) as error:
        item.json()
    assert raw.decode("utf-8", errors="replace") not in str(error.value)


def test_jsonl_records_and_rejections(tmp_path: Path) -> None:
    item = load_evidence(tmp_path, [pin(tmp_path, b'\xef\xbb\xbf{"a":1}\n{"a":2}\n')])["sample"]
    assert item.jsonl() == [{"a": 1}, {"a": 2}]
    for raw, code in [(b'{"a":1}\n\n{}', "INVALID_JSONL"), (b"", "INVALID_JSONL")]:
        item = load_evidence(tmp_path, [pin(tmp_path, raw)])["sample"]
        with rejects(code):
            item.jsonl()


@pytest.mark.parametrize(
    "path,code",
    [
        ("../private.json", "UNSAFE_PATH"),
        ("data/../private.json", "UNSAFE_PATH"),
        ("data//file.json", "UNSAFE_PATH"),
        ("data/./file.json", "UNSAFE_PATH"),
        ("C:/private.json", "UNSAFE_PATH"),
        ("/data/private.json", "UNSAFE_PATH"),
        ("data\\file.json", "UNSAFE_PATH"),
        ("data/file.json:stream", "UNSAFE_PATH"),
        ("data/CON.json", "UNSAFE_PATH"),
        ("src/config.py", "UNSAFE_PATH"),
        ("data/.env", "SENSITIVE_SOURCE"),
        ("data/.env.production", "SENSITIVE_SOURCE"),
        ("data/service.env", "SENSITIVE_SOURCE"),
        ("data/secrets/config.json", "SENSITIVE_SOURCE"),
        ("data/service_credentials.json", "SENSITIVE_SOURCE"),
        ("data/certs/public.json", "SENSITIVE_SOURCE"),
        ("data/key.pem", "SENSITIVE_SOURCE"),
    ],
)
def test_path_privacy_boundary_precedes_file_access(tmp_path: Path, path: str, code: str) -> None:
    spec = EvidenceSpec("sample", path, "0" * 64, "test")
    with rejects(code) as error:
        load_evidence(tmp_path, [spec])
    assert path not in str(error.value)


def test_duplicate_id_and_file_size_contract(tmp_path: Path) -> None:
    spec = pin(tmp_path, b"1234")
    with rejects("DUPLICATE_EVIDENCE_ID"):
        load_evidence(tmp_path, [spec, spec])
    with rejects("SOURCE_TOO_LARGE"):
        load_evidence(tmp_path, [replace(spec, max_bytes=3)])
    for bound in (0, True, HARD_MAX_BYTES + 1):
        with rejects("INVALID_SPEC"):
            load_evidence(tmp_path, [replace(spec, max_bytes=bound)])


def test_explicit_source_code_is_read_as_bytes_only(tmp_path: Path) -> None:
    raw = b'raise RuntimeError("MUST NEVER EXECUTE")\n'
    for path in ("scripts/example.py", "app/example.py", "deploy/example.py", "pyproject.toml"):
        source = tmp_path / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_bytes(raw)
        spec = EvidenceSpec("source", path, hashlib.sha256(raw).hexdigest(), "source")
        assert load_evidence(tmp_path, [spec])["source"].raw_bytes == raw


def test_pinned_dataset_manifest_source(tmp_path: Path) -> None:
    raw = b'{"version":"enterprise-eval-v1.0.0"}'
    path = "datasets/enterprise-eval-v1.0.0/manifest.json"
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    spec = EvidenceSpec("dataset", path, hashlib.sha256(raw).hexdigest(), "dataset-manifest")
    assert load_evidence(tmp_path, [spec])["dataset"].json() == {
        "version": "enterprise-eval-v1.0.0"
    }


def test_extensionless_and_public_key_sources_are_sensitive(tmp_path: Path) -> None:
    for path in ("data/id_rsa", "data/.ssh/config", "data/signing.pub"):
        spec = EvidenceSpec("key", path, "0" * 64, "source")
        with rejects("SENSITIVE_SOURCE"):
            load_evidence(tmp_path, [spec])


@pytest.mark.parametrize("split", ["dev", "holdout"])
def test_pinned_fictional_key_rotation_observation(tmp_path: Path, split: str) -> None:
    prefix = "data/evaluation/strategy-experiments/74cfbd38-f00b-4cfe-b1c1-4ef95ad1cd99"
    path = f"{prefix}/{split}/observations/baseline/{split}-key_rotation-01.json"
    raw = json.dumps({"case_id": f"{split}-key_rotation-01", "data_scope": "fictional"}).encode()
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    source.write_bytes(raw)
    spec = EvidenceSpec("observation", path, hashlib.sha256(raw).hexdigest(), "observation")
    assert load_evidence(tmp_path, [spec])["observation"].json()["data_scope"] == "fictional"
    source.write_bytes(b"tampered")
    with rejects("HASH_MISMATCH"):
        load_evidence(tmp_path, [spec])


@pytest.mark.parametrize(
    "relative",
    [
        "dev/observations/baseline/secrets/dev-key_rotation-01.json",
        "dev/observations/secrets/dev-key_rotation-01.json",
        "dev/observations/baseline/dev-key_rotation-01.pem",
        "dev/observations/baseline/dev-key_rotation-01.json.key",
        "dev/observations/baseline/.env",
        "dev/observations/baseline/.ssh/config",
        "dev/observations/baseline/holdout-key_rotation-01.json",
        "dev/observations/baseline/dev-key_rotation-99.json",
        "dev/observations/baseline/dev-key_rotation-secrets.json",
        "dev/observations/baseline/dev-key_rotation-01.json/secrets",
    ],
)
def test_fictional_observation_exception_does_not_admit_sensitive_sources(
    tmp_path: Path, relative: str
) -> None:
    prefix = "data/evaluation/strategy-experiments/74cfbd38-f00b-4cfe-b1c1-4ef95ad1cd99"
    spec = EvidenceSpec("observation", f"{prefix}/{relative}", "0" * 64, "observation")
    with rejects("SENSITIVE_SOURCE"):
        load_evidence(tmp_path, [spec])


@pytest.mark.parametrize(
    "path",
    [
        "data/evaluation/strategy-experiments/not-a-uuid/dev/observations/"
        "baseline/dev-key_rotation-01.json",
        "data/unrelated/74cfbd38-f00b-4cfe-b1c1-4ef95ad1cd99/dev/observations/"
        "baseline/dev-key_rotation-01.json",
        "data/dev-key_rotation-01.json",
    ],
)
def test_fictional_case_name_outside_exact_namespace_is_still_sensitive(
    tmp_path: Path, path: str
) -> None:
    spec = EvidenceSpec("observation", path, "0" * 64, "observation")
    with rejects("SENSITIVE_SOURCE"):
        load_evidence(tmp_path, [spec])


def test_hardlinked_source_is_rejected(tmp_path: Path) -> None:
    spec = pin(tmp_path, b"{}")
    os.link(tmp_path / spec.repo_relative_path, tmp_path / "other.json")
    with rejects("HARDLINK_SOURCE"):
        load_evidence(tmp_path, [spec])


def test_linked_directory_is_rejected(tmp_path: Path) -> None:
    actual = tmp_path / "actual"
    actual.mkdir()
    (actual / "file.json").write_bytes(b"{}")
    link = tmp_path / "data"
    if os.name == "nt":
        import subprocess

        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(actual)],
            check=True,
            capture_output=True,
        )
    else:
        link.symlink_to(actual, target_is_directory=True)
    spec = EvidenceSpec("sample", "data/file.json", hashlib.sha256(b"{}").hexdigest(), "test")
    with rejects("LINK_SOURCE"):
        load_evidence(tmp_path, [spec])


def test_pinned_manifest_strict_schema_and_duplicate_ids(tmp_path: Path) -> None:
    spec = pin(tmp_path, b"{}")
    entry = {
        "id": spec.id,
        "repo_relative_path": spec.repo_relative_path,
        "expected_sha256": spec.expected_sha256,
        "role": spec.role,
    }

    def manifest(payload: dict) -> tuple[EvidenceSpec, ...]:
        manifest_pin = pin(tmp_path, json.dumps(payload).encode(), "manifest.json")
        return load_manifest(
            tmp_path, manifest_pin.repo_relative_path, manifest_pin.expected_sha256
        )

    assert manifest({"schema_version": 1, "evidence": [entry]}) == (spec,)
    with rejects("UNKNOWN_SCHEMA_VERSION"):
        manifest({"schema_version": 2, "evidence": [entry]})
    with rejects("INVALID_MANIFEST"):
        manifest({"schema_version": 1, "evidence": [entry], "run_code": True})
    with rejects("DUPLICATE_EVIDENCE_ID"):
        manifest({"schema_version": 1, "evidence": [entry, entry]})


def test_single_axis_comparison_and_mixed_split_rejected() -> None:
    baseline = ComparisonContext("a" * 64, "test", "b" * 64, "retrieval", "v1", 5, "dense", "12")
    candidate = replace(baseline, mode="hybrid")
    assert compare_contexts(baseline, candidate) == {"mode": ("dense", "hybrid")}
    assert assert_comparable(baseline, candidate, varied_axes=("mode",)) == {
        "mode": ("dense", "hybrid")
    }
    with rejects("INCOMPARABLE_CONTEXT"):
        assert_comparable(baseline, candidate)
    with rejects("INCOMPARABLE_CONTEXT"):
        assert_comparable(baseline, replace(candidate, split="dev"), varied_axes=("mode",))
    with rejects("INVALID_COMPARISON_AXIS"):
        assert_comparable(baseline, replace(baseline, split="dev"), varied_axes=("split",))
    with rejects("INCOMPARABLE_CONTEXT"):
        assert_comparable(
            baseline, replace(candidate, dataset_sha256="c" * 64), varied_axes=("mode",)
        )
    with rejects("INVALID_COMPARISON_CONTEXT"):
        assert_comparable(baseline, replace(baseline, corpus_sha256="unknown"))
