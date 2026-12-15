"""Publication boundaries: static adversarial inputs without services or real secrets."""

import errno
import hashlib
import json
import os
import stat
import subprocess
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from scripts.audit_repository import (
    _extract_docx,
    _extract_pdf,
    _is_link,
    _save_json,
    audit_repository,
    compare_manifests,
    scan_text,
)


def write(root: Path, path: str, content: str | bytes) -> Path:
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(content.encode("utf8") if isinstance(content, str) else content)
    return destination


def reasons(report):
    return {finding["reason"] for finding in report["findings"]}


def test_allowlist_manifest_hashes_metadata_and_excluded_data(tmp_path):
    text = "# 企业知识库\n"
    write(tmp_path, "README.md", text)
    write(tmp_path, "app/main.py", "answer = 42\n")
    write(tmp_path, ".env", "TOP_SECRET=local-only\n")
    write(tmp_path, "data/deep/never-read.py", b"\xff\x00")
    write(tmp_path, "deploy/secrets/password.txt", "local-only")
    write(tmp_path, "deploy/certs/service.key", "local-only")
    write(tmp_path, "deploy/internal_users.yml", "local-only")
    write(tmp_path, "examples/unreviewed.pdf", b"%PDF-1.7\n")
    report, manifest = audit_repository(tmp_path)
    assert report["status"] == "ready_for_review"
    assert {file["path"] for file in manifest["files"]} == {"README.md", "app/main.py"}
    file = next(entry for entry in manifest["files"] if entry["path"] == "README.md")
    assert file["sha256"] == hashlib.sha256(text.encode("utf8")).hexdigest()
    assert file["size_bytes"] == len(text.encode("utf8"))
    assert file["mode"] in {"100644", "100755"}
    assert file["file_type"] == "regular"
    assert report["counts"]["excluded_paths"] == 6
    assert "local-only" not in json.dumps((report, manifest))


def test_only_named_local_launchers_are_publication_candidates(tmp_path):
    write(tmp_path, "start.ps1", "Write-Host 'local launcher'\n")
    write(tmp_path, "start.cmd", "@echo off\n")
    write(tmp_path, "unreviewed.ps1", "Write-Host 'unreviewed'\n")
    write(tmp_path, "unreviewed.cmd", "@echo off\n")
    report, manifest = audit_repository(tmp_path)
    assert report["status"] == "ready_for_review"
    assert {item["path"] for item in manifest["files"]} == {"start.ps1", "start.cmd"}


@pytest.mark.parametrize(
    "candidate",
    [
        "../README.md",
        "/README.md",
        "C:/README.md",
        "app/../../README.md",
        "app/./main.py",
        "app//main.py",
        "app\\main.py",
        "app/main.py\x00",
    ],
)
def test_path_traversal_absolute_and_ambiguous_paths_rejected(tmp_path, candidate):
    report, manifest = audit_repository(tmp_path, [candidate])
    assert reasons(report) == {"invalid_relative_path"}
    assert manifest["files"] == []


@pytest.mark.parametrize(
    "candidate",
    [
        ".env",
        "data/report.json",
        "deploy/internal_users.yml",
        "deploy/client.key",
        "app/credentials/config.py",
        ".venv/lib/app.py",
        "examples/unreviewed.docx",
    ],
)
def test_manual_candidate_cannot_override_sensitive_path_denylist(tmp_path, candidate):
    write(tmp_path, candidate, "DO_NOT_READ")
    report, manifest = audit_repository(tmp_path, [candidate])
    assert reasons(report) == {"candidate_outside_allowlist"}
    assert manifest["files"] == []


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        (b"\xff\xfe", "invalid_utf8_encoding"),
        (b"valid\x00binary", "binary_content_not_allowed"),
        (b"x" * 65, "file_size_limit_exceeded"),
        (
            b"version https://git-lfs.github.com/spec/v1\noid sha256:dummy\n",
            "git_lfs_pointer_content_not_audited",
        ),
    ],
)
def test_encoding_binary_size_and_lfs_are_blocking(tmp_path, content, reason):
    write(tmp_path, "README.md", content)
    report, manifest = audit_repository(tmp_path, max_file_bytes=64)
    assert reason in reasons(report)
    assert manifest["files"] == []


def test_total_size_and_candidate_count_limits(tmp_path):
    write(tmp_path, "app/a.py", "a = 1\n")
    write(tmp_path, "app/b.py", "b = 2\n")
    report, _ = audit_repository(tmp_path, max_total_bytes=8)
    assert "total_size_limit_exceeded" in reasons(report)
    report, manifest = audit_repository(tmp_path, max_files=1)
    assert "candidate_count_limit_exceeded" in reasons(report)
    assert len(manifest["files"]) == 1


def test_real_generated_private_key_and_api_key_never_appear_in_report(tmp_path):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = private_key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode("ascii")
    api_key = "sk-" + "9af723bc" * 5
    write(tmp_path, "app/mistake.py", 'value = """' + pem + '"""\n')
    write(tmp_path, "docs/mistake.md", api_key)
    report, manifest = audit_repository(tmp_path)
    assert {"private_key_material", "potential_api_key_or_password_hash"} <= reasons(report)
    encoded = json.dumps((report, manifest))
    assert api_key not in encoded
    assert pem.splitlines()[1] not in encoded
    assert "BEGIN PRIVATE" not in encoded


def test_unknown_dsn_blocked_even_inside_tests_without_disclosing_it(tmp_path):
    password = "invented" + "-opaque-credential-22"
    dsn = "postgresql+psycopg://service:" + password + "@db.invalid/platform"
    write(tmp_path, "tests/test_new.py", "dsn = " + repr(dsn) + "\n")
    report, manifest = audit_repository(tmp_path)
    assert "literal_credential_url" in reasons(report)
    assert dsn not in json.dumps((report, manifest))
    assert password not in json.dumps((report, manifest))


def test_fictional_exceptions_are_exact_value_and_exact_path():
    fictional = "redis://user:" + "password@redis:6379/0"
    text = "dsn = " + repr(fictional) + "\n"
    assert scan_text("tests/test_ingestion_http.py", text) == []
    assert scan_text("tests/test_new.py", text)[0]["reason"] == "literal_credential_url"
    assert scan_text("tests/test_ingestion_http.py", text.replace("password", "changed-value"))
    redaction_literals = [
        ("secret", "temporary-" + "password-value"),
        ("dsn", "redis://name:" + "unknown-secret@localhost:1"),
    ]
    for name, value in redaction_literals:
        text = name + " = " + repr(value) + "\n"
        assert scan_text("tests/test_ci_environment.py", text) == []
        assert scan_text("tests/test_new.py", text)
        changed = name + " = " + repr(value + "-changed") + "\n"
        assert scan_text("tests/test_ci_environment.py", changed)


def test_env_template_requires_placeholder_and_env_references_are_not_secrets(tmp_path):
    write(tmp_path, ".env.example", "MODEL_API_KEY=replace-me-with-api-key\n")
    write(tmp_path, "deploy/config.yaml", "password: ${PASSWORD}\n")
    write(tmp_path, "app/config.py", 'key = os.environ["DOCMIND_MODEL_API_KEY"]\n')
    report, _ = audit_repository(tmp_path)
    assert report["status"] == "ready_for_review"
    write(tmp_path, ".env.example", "MODEL_API_KEY=short-actual-value\n")
    report, _ = audit_repository(tmp_path)
    assert "non_placeholder_template_credential" in reasons(report)


def test_dsn_interpolation_only_exempts_entire_password_component():
    dynamic = "postgresql://service:" + "${PASSWORD}@db.invalid/platform"
    assert scan_text("deploy/config.yaml", dynamic) == []
    mixed = dynamic.replace("${PASSWORD}", "actual-prefix-${PASSWORD}")
    assert scan_text("deploy/config.yaml", mixed)


def test_symlink_candidate_and_symlink_parent_are_rejected(tmp_path):
    outside = write(tmp_path, "data/outside.py", "value = 1\n")
    (tmp_path / "app").mkdir()
    try:
        (tmp_path / "app/link.py").symlink_to(outside)
        (tmp_path / "tests").symlink_to(tmp_path / "data", target_is_directory=True)
    except OSError as error:
        permission_denied = error.errno in {errno.EACCES, errno.EPERM}
        if os.name == "nt" and (permission_denied or getattr(error, "winerror", None) == 1314):
            warnings.warn(
                "Windows account lacks symbolic-link creation privileges: real symlink "
                "rejection was not verified locally; Linux must create and verify real links. "
                "Independent reparse metadata and parent-path tests remain in force.",
                UserWarning,
                stacklevel=2,
            )
            return
        raise
    report, manifest = audit_repository(tmp_path)
    assert "symlink_or_reparse_point" in reasons(report)
    assert manifest["files"] == []
    report, _ = audit_repository(tmp_path, ["tests/outside.py"])
    assert "symlink_or_reparse_point" in reasons(report)


def test_windows_junction_metadata_is_refused():
    metadata = SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_file_attributes=0x400)
    assert _is_link(metadata)


def test_git_ignore_does_not_prevent_content_audit(tmp_path):
    subprocess.run(["git", "init", "--quiet", str(tmp_path)], check=True, capture_output=True)
    write(tmp_path, ".gitignore", "README.md\n")
    token = "ghp_" + "a1b2c3" * 6
    write(tmp_path, "README.md", token)
    report, manifest = audit_repository(tmp_path)
    assert {"potential_api_key_or_password_hash", "allowlisted_candidate_git_ignored"} <= reasons(
        report
    )
    assert next(file for file in manifest["files"] if file["path"] == "README.md")["git_ignored"]
    assert token not in json.dumps(report)


def test_audit_artifacts_must_stay_inside_repository_data(tmp_path):
    with pytest.raises(ValueError, match="repository data"):
        _save_json(tmp_path, tmp_path / "audit.json", {"safe": True})
    destination = tmp_path / "data/lesson26/publication-audit.json"
    _save_json(tmp_path, destination, {"safe": True})
    assert json.loads(destination.read_text("utf8")) == {"safe": True}


def test_missing_and_non_regular_files_are_blocking(tmp_path):
    report, _ = audit_repository(tmp_path, ["app/missing.py"])
    assert "file_unreadable" in reasons(report)
    (tmp_path / "README.md").mkdir()
    report, _ = audit_repository(tmp_path, ["README.md"])
    assert "not_regular_file" in reasons(report)


def test_no_local_environment_secret_is_read(tmp_path, monkeypatch):
    write(tmp_path, ".env", "local-credential")
    write(tmp_path, "data/secret.py", "local-credential")
    write(tmp_path, "README.md", "safe\n")
    original = Path.open

    def guarded_open(path, *args, **kwargs):
        assert path.name != ".env"
        assert "data" not in path.relative_to(tmp_path).parts
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report, _ = audit_repository(tmp_path)
    assert report["status"] == "ready_for_review"


def test_reviewed_binary_examples_are_inspected_and_in_manifest():
    root = Path(__file__).resolve().parents[1]
    candidates = ["examples/expense-policy.pdf", "examples/expense-policy.docx"]
    report, manifest = audit_repository(root, candidates)
    assert report["status"] == "ready_for_review"
    assert {file["path"] for file in manifest["files"]} == set(candidates)


def test_changed_binary_requires_new_independent_review(tmp_path):
    write(tmp_path, "examples/expense-policy.pdf", b"%PDF-unreviewed-change\n")
    report, manifest = audit_repository(tmp_path)
    assert "reviewed_binary_digest_mismatch" in reasons(report)
    assert manifest["files"] == []


def test_docx_external_links_embedded_objects_and_expansion_are_refused():
    import io
    import zipfile

    def package(name, content):
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(name, content)
        return stream.getvalue()

    relationships = (
        '<Relationships><Relationship TargetMode="External" '
        'Target="https://example.invalid" Type="hyperlink"/></Relationships>'
    )
    with pytest.raises(ValueError, match="docx_external_or_active_relationship"):
        _extract_docx(package("word/_rels/document.xml.rels", relationships))
    with pytest.raises(ValueError, match="docx_embedded_or_unreviewed_content"):
        _extract_docx(package("word/embeddings/hidden.bin", b"content"))
    with pytest.raises(ValueError, match="unsafe_docx_member"):
        _extract_docx(package("../escape.xml", "<root/>"))
    with pytest.raises(ValueError, match="unsafe_docx_member"):
        _extract_docx(package("word/document.xml", b"x" * (4 * 1024 * 1024 + 1)))


def test_pdf_javascript_and_embedded_attachments_are_refused():
    import io

    from pypdf import PdfWriter

    for kind in ("javascript", "attachment"):
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        if kind == "javascript":
            writer.add_js("app.alert('synthetic fixture');")
        else:
            writer.add_attachment("synthetic.txt", b"synthetic fixture")
        stream = io.BytesIO()
        writer.write(stream)
        with pytest.raises(ValueError, match="pdf_active_or_embedded_content"):
            _extract_pdf(stream.getvalue())


def test_reparse_candidate_and_parent_paths_blocked_without_symlink_privileges(
    tmp_path, monkeypatch
):
    write(tmp_path, "app/candidate.py", "value = 1\n")
    original = Path.lstat

    def fake_reparse(path, *args, **kwargs):
        if path == tmp_path / "app":
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_file_attributes=0x400)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", fake_reparse)
    report, manifest = audit_repository(tmp_path, ["app/candidate.py"])
    assert "symlink_or_reparse_point" in reasons(report)
    assert manifest["files"] == []


def test_reviewed_manifest_binds_paths_content_size_and_modes(tmp_path):
    import copy

    write(tmp_path, "README.md", "safe\n")
    _, manifest = audit_repository(tmp_path)
    assert compare_manifests(manifest, manifest) == []
    for field, changed in (("sha256", "0" * 64), ("size_bytes", 123), ("mode", "100755")):
        previous = copy.deepcopy(manifest)
        previous["files"][0][field] = changed
        assert compare_manifests(previous, manifest)
    write(tmp_path, "app/new.py", "value = 1\n")
    _, changed = audit_repository(tmp_path)
    assert compare_manifests(manifest, changed)[0]["path"] == "app/new.py"
    assert compare_manifests({}, manifest)[0]["reason"] == "invalid_reviewed_manifest"
    invalid = copy.deepcopy(manifest)
    invalid["files"][0]["path"] = "../escape.py"
    assert compare_manifests(invalid, manifest)[0]["reason"] == "invalid_reviewed_manifest"
