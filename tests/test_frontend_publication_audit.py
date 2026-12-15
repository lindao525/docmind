"""Lesson 28 frontend publication boundary; static, adversarial, service-free cases."""

import base64
import hashlib
import json
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.audit_repository import audit_repository, compare_manifests


def write(root: Path, path: str, value: str | bytes) -> Path:
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(value.encode("utf-8") if isinstance(value, str) else value)
    return destination


def lock_document():
    return {
        "lockfileVersion": 3,
        "packages": {
            "": {"name": "frontend", "dependencies": {"react": "19.3.1"}},
            "node_modules/react": {
                "version": "19.3.1",
                "resolved": "https://registry.npmjs.org/react/-/react-19.3.1.tgz",
                "integrity": "sha512-" + base64.b64encode(b"a" * 64).decode("ascii"),
            },
        },
    }


def reason_set(report):
    return {item["reason"] for item in report["findings"]}


def test_frontend_sources_exact_config_and_release_files_have_raw_hashes(tmp_path):
    contents = {
        "frontend/src/App.tsx": "export const App = () => <main>知识库</main>;\r\n",
        "frontend/src/api.ts": "export const value = 1;\n",
        "frontend/src/styles.css": "main { color: black; }\n",
        "frontend/index.html": "<main>DocMind</main>\n",
        "frontend/tools/check.mjs": "export const value = 1;\n",
        "frontend/tsconfig.json": '{"compilerOptions": {}}\n',
        "frontend/.npmrc": "cache=../data/npm-cache\nfund=false\nsave-exact=true\n",
        "frontend/.node-version": "24.16.0\n",
        "frontend/package.json": '{"dependencies": {"react": "19.3.1"}}\n',
        "frontend/package-lock.json": json.dumps(lock_document()),
        "deploy/release/Dockerfile.api": "FROM python:3.11-slim\n",
        "deploy/release/Dockerfile.frontend": "FROM node:24-slim\n",
        "deploy/worker/Dockerfile": "FROM python:3.11-slim\n",
        "deploy/keycloak/Dockerfile": "FROM quay.io/keycloak/keycloak:26\n",
        "deploy/release/nginx.conf": "server { listen 8080; }\n",
    }
    for path, content in contents.items():
        write(tmp_path, path, content)
    report, manifest = audit_repository(tmp_path, inspect_git=False)
    assert report["status"] == "ready_for_review"
    assert {item["path"] for item in manifest["files"]} == set(contents)
    for item in manifest["files"]:
        raw = contents[item["path"]].encode("utf-8")
        assert item["sha256"] == hashlib.sha256(raw).hexdigest()
        assert item["size_bytes"] == len(raw)
    write(tmp_path, "frontend/src/App.tsx", contents["frontend/src/App.tsx"] + "// changed\n")
    _, changed = audit_repository(tmp_path, inspect_git=False)
    assert compare_manifests(manifest, changed) == [
        {"path": "frontend/src/App.tsx", "reason": "candidate_differs_from_reviewed_manifest"}
    ]


@pytest.mark.parametrize(
    "path",
    [
        "frontend/node_modules/react/index.ts", "frontend/.env", "frontend/.env.local",
        "frontend/data/value.json", "frontend/build/value.json", "frontend/dist/index.html",
        "frontend/coverage/index.html", "frontend/certs/server.key",
        "frontend/private.pem", "frontend/src/.npmrc", "frontend/.npmrc.bak",
        "frontend/src/.node-version", "frontend/image.svg", "deploy/release/image.tar",
        "deploy/release/Dockerfile.unreviewed", "deploy/release/certs/server.crt",
        "deploy/release/Dockerfile", "deploy/unreviewed/Dockerfile",
    ],
)
def test_denied_frontend_and_release_paths_are_not_read(tmp_path, monkeypatch, path):
    write(tmp_path, path, b"\xff\x00")
    original = Path.open

    def guarded_open(candidate, *args, **kwargs):
        assert candidate != tmp_path / path
        return original(candidate, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report, manifest = audit_repository(tmp_path, [path], inspect_git=False)
    assert reason_set(report) == {"candidate_outside_allowlist"}
    assert manifest["files"] == []


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        ("//registry.npmjs.org/:_authToken=${NPM_TOKEN}\n", "npmrc_authentication_setting"),
        ("_auth=${NPM_AUTH}\n", "npmrc_authentication_setting"),
        ("password=${NPM_PASSWORD}\n", "npmrc_authentication_setting"),
        ("registry=https://registry.npmmirror.com/\n", "npmrc_unapproved_registry"),
        ("@scope:registry=https://packages.invalid/\n", "npmrc_unapproved_registry"),
        ("registry=https://registry.npmjs.org.evil.invalid/\n", "npmrc_unapproved_registry"),
        ("cache=C:/cache\n", "npmrc_unapproved_cache_path"),
        ("strict-ssl=false\n", "npmrc_unreviewed_setting"),
        ("script-shell=some-shell\n", "npmrc_unreviewed_setting"),
        ("unexpected\n", "npmrc_unreviewed_setting"),
    ],
)
def test_npmrc_rejects_auth_unapproved_registry_and_unreviewed_settings(tmp_path, content, reason):
    write(tmp_path, "frontend/.npmrc", content)
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert reason in reason_set(report)
    assert content.strip() not in json.dumps(report)


def test_npmrc_accepts_exact_official_registry(tmp_path):
    write(tmp_path, "frontend/.npmrc", "registry=https://registry.npmjs.org/\nstrict-ssl=true\n")
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert report["status"] == "ready_for_review"


@pytest.mark.parametrize(
    "resolved",
    [
        "https://registry.npmmirror.com/react/-/react-19.3.1.tgz",
        "https://packages.invalid/react.tgz",
        "http://registry.npmjs.org/react/-/react-19.3.1.tgz",
        "https://registry.npmjs.org.evil.invalid/react/-/react-19.3.1.tgz",
        "https://registry.npmjs.org:443/react/-/react-19.3.1.tgz",
        "https://registry.npmjs.org/react/-/react-19.3.1.tgz?credential=hidden",
        "https://registry.npmjs.org/react/-/react-19.3.1.tgz#fragment",
        "https://registry.npmjs.org/../react/-/react-19.3.1.tgz",
        "file:../package", "git+https://github.com/example/pkg.git", "github:example/pkg",
        "../local-package", None,
    ],
)
def test_lock_all_packages_require_approved_https_tarball_source(tmp_path, resolved):
    document = lock_document()
    document["packages"]["node_modules/react"]["resolved"] = resolved
    write(tmp_path, "frontend/package-lock.json", json.dumps(document))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "npm_unapproved_dependency_source" in reason_set(report)


def test_lock_and_npmrc_credential_urls_are_redacted(tmp_path):
    opaque = "invented-" + "credential-for-static-fixture"
    url = "https://build:" + opaque + "@registry.npmjs.org/react/-/react-19.3.1.tgz"
    document = lock_document()
    document["packages"]["node_modules/react"]["resolved"] = url
    write(tmp_path, "frontend/package-lock.json", json.dumps(document))
    write(tmp_path, "frontend/.npmrc", "registry=" + url + "\n")
    report, manifest = audit_repository(tmp_path, inspect_git=False)
    assert {"literal_credential_url", "npm_unapproved_dependency_source"} <= reason_set(report)
    assert opaque not in json.dumps((report, manifest))
    assert url not in json.dumps((report, manifest))


@pytest.mark.parametrize("integrity", [None, "", "sha1-YWJj", "sha512-not-base64!", "sha512-YWJj"])
def test_lock_requires_canonical_sha512_integrity_for_every_package(tmp_path, integrity):
    document = lock_document()
    document["packages"]["node_modules/react"]["integrity"] = integrity
    write(tmp_path, "frontend/package-lock.json", json.dumps(document))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "npm_missing_or_invalid_integrity" in reason_set(report)


@pytest.mark.parametrize(
    "spec", ["file:../local", "git+https://github.com/a/b", "a/b", "npm:b@1.0"]
)
@pytest.mark.parametrize("path", ["frontend/package.json", "frontend/package-lock.json"])
def test_dependency_sources_cannot_bypass_lock_using_local_git_or_alias(tmp_path, spec, path):
    document = lock_document() if path.endswith("package-lock.json") else {"dependencies": {}}
    package = document["packages"][""] if "packages" in document else document
    package["dependencies"]["react"] = spec
    write(tmp_path, path, json.dumps(document))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "npm_unapproved_dependency_source" in reason_set(report)


@pytest.mark.parametrize(
    "field",
    ["link", "workspaces", "overrides", "bundledDependencies", "bundleDependencies", "inBundle"],
)
def test_lock_rejects_workspace_or_link_resolution(tmp_path, field):
    document = lock_document()
    document["packages"]["node_modules/react"][field] = True
    write(tmp_path, "frontend/package-lock.json", json.dumps(document))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "npm_unapproved_dependency_source" in reason_set(report)


@pytest.mark.parametrize(
    ("document", "reason"),
    [
        ("not-json", "npm_invalid_json"),
        ("[]", "npm_invalid_json"),
        ('{"lockfileVersion":2,"packages":{"":{}}}', "npm_unreviewed_lockfile_structure"),
        ('{"lockfileVersion":3,"packages":[]}', "npm_unreviewed_lockfile_structure"),
        ('{"lockfileVersion":3,"packages":{}}', "npm_unreviewed_lockfile_structure"),
    ],
)
def test_npm_lock_malformed_or_unreviewed_shapes_fail_closed(tmp_path, document, reason):
    write(tmp_path, "frontend/package-lock.json", document)
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert reason in reason_set(report)


def test_npm_lock_nested_transitive_package_is_not_exempt(tmp_path):
    document = lock_document()
    document["packages"]["node_modules/react/node_modules/transitive"] = {
        "version": "1.0.0", "resolved": "file:../../unreviewed",
    }
    write(tmp_path, "frontend/package-lock.json", json.dumps(document))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert {"npm_unapproved_dependency_source", "npm_missing_or_invalid_integrity"} <= reason_set(
        report
    )


@pytest.mark.parametrize("suffix", [".ts", ".tsx", ".mjs", ".css", ".html", ".json"])
def test_frontend_source_extensions_keep_token_and_private_key_scanning(tmp_path, suffix):
    token = "sk-" + "42ab78cd" * 5
    key = "-----BEGIN " + "PRIVATE KEY-----\nfictional\n-----END PRIVATE KEY-----"
    write(tmp_path, "frontend/src/unreviewed" + suffix, token + "\n" + key)
    report, manifest = audit_repository(tmp_path, inspect_git=False)
    assert {"private_key_material", "potential_api_key_or_password_hash"} <= reason_set(report)
    assert token not in json.dumps((report, manifest))


@pytest.mark.parametrize("suffix", [".ts", ".tsx", ".mjs"])
@pytest.mark.parametrize(
    "template",
    ['const api_token = "{}";', 'const api_token: string = "{}";',
     'const api_token = `{}`;', 'const config = {{ api_token: "{}" }};'],
)
def test_javascript_literal_sensitive_assignments_are_scanned(tmp_path, suffix, template):
    value = "fictional-" + "unreviewed-sensitive-assignment"
    write(tmp_path, "frontend/src/config" + suffix, template.format(value) + "\n")
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "literal_sensitive_assignment" in reason_set(report)
    assert value not in json.dumps(report)


def test_frontend_json_literal_sensitive_fields_are_scanned(tmp_path):
    value = "fictional-" + "unreviewed-sensitive-field"
    write(tmp_path, "frontend/src/config.json", json.dumps({"api_token": value}))
    report, _ = audit_repository(tmp_path, inspect_git=False)
    assert "literal_sensitive_assignment" in reason_set(report)
    assert value not in json.dumps(report)


@pytest.mark.parametrize(
    ("content", "limit", "reason"),
    [(b"\xff", 64, "invalid_utf8_encoding"), (b"a\x00b", 64, "binary_content_not_allowed"),
     (b"a" * 65, 64, "file_size_limit_exceeded")],
)
def test_frontend_does_not_relax_encoding_binary_or_size_limits(tmp_path, content, limit, reason):
    write(tmp_path, "frontend/src/config.ts", content)
    report, manifest = audit_repository(tmp_path, max_file_bytes=limit, inspect_git=False)
    assert reason in reason_set(report)
    assert manifest["files"] == []


def test_frontend_parent_reparse_point_is_refused_before_content_read(tmp_path, monkeypatch):
    write(tmp_path, "frontend/src/config.ts", "export const value = 1;\n")
    original = Path.lstat

    def reparse_metadata(path, *args, **kwargs):
        if path == tmp_path / "frontend/src":
            return SimpleNamespace(st_mode=stat.S_IFDIR | 0o755, st_file_attributes=0x400)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "lstat", reparse_metadata)
    report, manifest = audit_repository(tmp_path, ["frontend/src/config.ts"], inspect_git=False)
    assert reason_set(report) == {"symlink_or_reparse_point"}
    assert manifest["files"] == []


def test_release_env_template_is_exact_and_still_rejects_nonempty_sensitive_values(tmp_path):
    path = "deploy/release/release.env.example"
    write(tmp_path, path, "DOCMIND_MODEL_API_HOST=\nDOCMIND_MODEL_API_KEY=\n")
    report, manifest = audit_repository(tmp_path, inspect_git=False)
    assert report["status"] == "ready_for_review"
    assert [item["path"] for item in manifest["files"]] == [path]
    sensitive = "fake-" + "short-value"
    write(tmp_path, path, "DOCMIND_MODEL_API_KEY=" + sensitive + "\n")
    report, manifest = audit_repository(tmp_path, inspect_git=False)
    assert "non_placeholder_template_credential" in reason_set(report)
    assert sensitive not in json.dumps((report, manifest))
    for other in ("deploy/release/other.env.example", "deploy/other/release.env.example"):
        write(tmp_path, other, "DOCMIND_MODEL_API_KEY=\n")
        report, manifest = audit_repository(tmp_path, [other], inspect_git=False)
        assert reason_set(report) == {"candidate_outside_allowlist"}
        assert manifest["files"] == []
