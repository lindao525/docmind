"""Read-only publication candidate audit; never stages, commits, or contacts a remote.

The manifest is an explicit review input, not proof that Git history or an eventual
staged tree is safe. Re-run after changes and compare every path/hash before release.
Only allowlisted UTF-8 source/config and digest-bound teaching documents are read.
Runtime data is never traversed.
"""

from __future__ import annotations

import argparse
import ast
import base64
import binascii
import contextlib
import hashlib
import io
import json
import os
import re
import stat
import subprocess
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

ROOT_FILES = frozenset(
    {
        ".dockerignore",
        ".env.example",
        ".gitattributes",
        ".gitignore",
        ".python-version",
        "AGENTS.md",
        "README.md",
        "alembic.ini",
        "compose.yaml",
        "pyproject.toml",
        "start.cmd",
        "start.ps1",
        "uv.lock",
    }
)
ROOT_SUFFIXES = {
    "app": {".py"},
    "scripts": {".py"},
    "tests": {".py"},
    "migrations": {".py", ".mako"},
    "docs": {".md"},
    "datasets": {".md", ".json", ".jsonl"},
    "examples": {".md", ".json"},
    "deploy": {".yaml", ".yml", ".json", ".conf", ".sh"},
    "frontend": {".ts", ".tsx", ".css", ".html", ".json", ".mjs"},
    ".github": {".yaml", ".yml"},
}
DENIED_PARTS = frozenset(
    {
        "data",
        "logs",
        "backups",
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "node_modules",
        "build",
        "dist",
        "coverage",
        "secrets",
        "credentials",
        "certs",
        "certificates",
        ".idea",
        ".vscode",
    }
)
DENIED_SUFFIXES = frozenset(
    {
        ".pem",
        ".key",
        ".p12",
        ".pfx",
        ".jks",
        ".crt",
        ".cer",
        ".der",
        ".db",
        ".sqlite",
        ".sqlite3",
        ".log",
        ".pyc",
        ".pyo",
    }
)
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_BYTES = 40 * 1024 * 1024
MAX_FILES = 3000
PRIVATE_KEY = re.compile(
    r"-----BEGIN (?:[A-Z0-9]+ )?PRIVATE KEY-----[\s\S]+?"
    r"-----END (?:[A-Z0-9]+ )?PRIVATE KEY-----"
)
TOKEN_PATTERNS = (
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b"),
    re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    re.compile(r"\$2[aby]\$\d{2}\$[./A-Za-z0-9]{53}"),
)
CREDENTIAL_URL = re.compile(r"[a-zA-Z][a-zA-Z0-9+.-]*://[^\s\"'<>`]+:[^\s\"'<>`]+@[^\s\"'<>`]+")
SENSITIVE_NAME = re.compile(r"(?:password|passwd|secret|api_?key|access_?key|token)$", re.I)
TEXT_ASSIGNMENT = re.compile(
    r"^[ \t]*([A-Za-z_][A-Za-z0-9_.-]*)[ \t]*[:=][ \t]*([\"']?)([^\r\n]*?)\2[ \t]*$",
    re.M,
)
JS_LITERAL_ASSIGNMENT = re.compile(
    r"(?:\b(?:const|let|var)\s+|[,{\n]\s*)[\"']?"
    r"([A-Za-z_][A-Za-z0-9_.-]*)[\"']?\s*"
    r"(?:(?::\s*[A-Za-z_$][A-Za-z0-9_$<>\[\]| ]*)?\s*=|:)\s*([\"'`])([^\r\n]*?)\2",
    re.M,
)
FRONTEND_EXACT_FILES = frozenset({"frontend/.npmrc", "frontend/.node-version"})
# Reviewed aggregate report artifacts only; other docs JSON remains outside the allowlist.
REPORT_JSON_FILES = frozenset(
    {
        "docs/reports/29-证据清单.json",
        "docs/reports/质量性能与成本报告.json",
        "docs/reports/report-receipt.json",
    }
)
ENV_TEMPLATE_FILES = frozenset({".env.example", "deploy/release/release.env.example"})
DEPLOY_DOCKERFILES = frozenset(
    {
        "deploy/worker/Dockerfile",
        "deploy/keycloak/Dockerfile",
        "deploy/release/Dockerfile.api",
        "deploy/release/Dockerfile.frontend",
    }
)
NPM_REGISTRY = "https://registry.npmjs.org/"
NPM_VERSION_SPEC = re.compile(r"[~^<>=|*0-9.vxX +\-]+")
NPM_PACKAGE_PATH = re.compile(
    r"/(?:@[a-z0-9_.-]+/)?[a-z0-9_.-]+/-/[A-Za-z0-9_.+\-]+\.tgz"
)
# Exact path + digest exceptions for deliberately fictional test URL literals.
# Never allow an entire test/document directory or a generic username/password pair.
POLICY_PATH = Path(__file__).resolve().parents[1] / "deploy/ci/publication-exceptions.json"
if POLICY_PATH.is_symlink() or POLICY_PATH.stat().st_size > 65536:
    raise ValueError("Unsafe publication exception policy")
_POLICY = json.loads(POLICY_PATH.read_text(encoding="utf-8"))
FICTIONAL_LITERAL_DIGESTS = frozenset(
    (entry["path"], entry["literal_sha256"]) for entry in _POLICY["fictional_literals"]
)
BINARY_EXAMPLES = {entry["path"]: entry for entry in _POLICY["reviewed_binary_examples"]}


def _digest(value: str | bytes) -> str:
    return hashlib.sha256(value.encode("utf-8") if isinstance(value, str) else value).hexdigest()


def _placeholder(value: str) -> bool:
    return (
        not value
        or value.startswith("replace-me")
        or value
        in {
            "your-api-key",
            "your_api_key",
            "<generated>",
            "<redacted>",
            "***",
            "REDACTED",
        }
    )


def _dynamic(value: str) -> bool:
    # An interpolated variable is not a literal credential. Mixed literal passwords
    # are still detected: only the password segment is passed to this helper.
    return bool(re.fullmatch(r"(?:\$\{[^}]+\}|\{[^}]+\}|\$[A-Z_][A-Z0-9_]*)", value))


def _denied(path: PurePosixPath) -> bool:
    return (
        any(part.casefold() in DENIED_PARTS for part in path.parts)
        or any(part.startswith(".env") and part != ".env.example" for part in path.parts)
        or path.suffix.casefold() in DENIED_SUFFIXES
        or path.name.casefold()
        in {"internal_users.yml", "internal_users.yaml", "id_rsa", "id_ed25519"}
    )


def _allowed(path: PurePosixPath) -> bool:
    if _denied(path):
        return False
    if path.as_posix() in BINARY_EXAMPLES:
        return True
    if path.as_posix() in (
        FRONTEND_EXACT_FILES | DEPLOY_DOCKERFILES | ENV_TEMPLATE_FILES | REPORT_JSON_FILES
    ):
        return True
    if len(path.parts) == 1:
        return path.as_posix() in ROOT_FILES
    root = path.parts[0]
    return root in ROOT_SUFFIXES and path.suffix in ROOT_SUFFIXES[root]


def _safe_relative(value: str) -> PurePosixPath | None:
    if "\\" in value or ":" in value or "\x00" in value:
        return None
    path = PurePosixPath(value)
    if path.is_absolute() or any(part in {"", ".", ".."} for part in value.split("/")):
        return None
    return path


def _is_link(info: os.stat_result) -> bool:
    # Windows junctions and other reparse points must not enter the release tree.
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _finding(path: str, reason: str, **details: Any) -> dict[str, Any]:
    return {"path": path, "reason": reason, **details}


def discover_candidates(root: Path) -> tuple[list[str], list[dict], list[dict]]:
    candidates: list[str] = []
    excluded: list[dict] = []
    findings: list[dict] = []

    def walk(directory: Path) -> None:
        for entry in sorted(os.scandir(directory), key=lambda item: item.name):
            path = Path(entry.path)
            relative = path.relative_to(root).as_posix()
            pure = PurePosixPath(relative)
            try:
                info = entry.stat(follow_symlinks=False)
            except OSError:
                findings.append(_finding(relative, "metadata_unreadable"))
                continue
            if _denied(pure):
                excluded.append(_finding(relative, "sensitive_or_runtime_path"))
            elif _is_link(info):
                findings.append(_finding(relative, "symlink_or_reparse_point"))
            elif stat.S_ISDIR(info.st_mode):
                if len(pure.parts) > 1 or relative in ROOT_SUFFIXES:
                    walk(path)
                else:
                    excluded.append(_finding(relative, "directory_outside_allowlist"))
            elif _allowed(pure):
                candidates.append(relative)
            else:
                excluded.append(_finding(relative, "file_outside_allowlist"))

    walk(root)
    return candidates, excluded, findings


def _literal_assignment_values(text: str) -> list[tuple[int, str, str]]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    values = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.keyword)):
            value = node.value
            if not isinstance(value, ast.Constant) or not isinstance(value.value, str):
                continue
            if isinstance(node, ast.Assign):
                names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            elif isinstance(node, ast.AnnAssign):
                names = [node.target.id] if isinstance(node.target, ast.Name) else []
            else:
                names = [node.arg] if node.arg else []
            values.extend((node.lineno, name, value.value) for name in names)
    return values


def scan_text(path: str, text: str) -> list[dict]:
    findings: list[dict] = []
    seen: set[tuple[str, int]] = set()

    def record(reason: str, value: str, offset: int = 0, line: int | None = None) -> None:
        if (path, _digest(value)) in FICTIONAL_LITERAL_DIGESTS:
            return
        number = line if line is not None else text.count("\n", 0, offset) + 1
        if (reason, number) not in seen:
            seen.add((reason, number))
            findings.append(_finding(path, reason, line=number))

    for match in PRIVATE_KEY.finditer(text):
        record("private_key_material", match.group(), match.start())
    for pattern in TOKEN_PATTERNS:
        for match in pattern.finditer(text):
            record("potential_api_key_or_password_hash", match.group(), match.start())
    for match in CREDENTIAL_URL.finditer(text):
        value = match.group()
        authority = value.split("://", 1)[1].rsplit("@", 1)[0]
        password = authority.split(":", 1)[1]
        if not _placeholder(password) and not _dynamic(password):
            record("literal_credential_url", value, match.start())
    if path.endswith(".py"):
        assignments = _literal_assignment_values(text)
    else:
        assignments = [
            (text.count("\n", 0, match.start()) + 1, match[1], match[3].strip())
            for match in TEXT_ASSIGNMENT.finditer(text)
        ]
        if PurePosixPath(path).suffix in {".ts", ".tsx", ".mjs", ".json"}:
            assignments.extend(
                (text.count("\n", 0, match.start()) + 1, match[1], match[3])
                for match in JS_LITERAL_ASSIGNMENT.finditer(text)
            )
    for line, name, value in assignments:
        if not SENSITIVE_NAME.search(name):
            continue
        value = value.strip().strip("\"'")
        if _placeholder(value) or _dynamic(value):
            continue
        # Name strings, regexes and code expressions are not credentials. Long
        # literal values bound to credential fields require explicit review.
        if len(value) >= 16 and re.fullmatch(r"[A-Za-z0-9_+/=.!-]+", value):
            record("literal_sensitive_assignment", value, line=line)
        if path in ENV_TEMPLATE_FILES and value and not _placeholder(value):
            record("non_placeholder_template_credential", value, line=line)
    if path == "frontend/.npmrc":
        findings.extend(_scan_npmrc(path, text))
    elif path in {"frontend/package.json", "frontend/package-lock.json"}:
        findings.extend(_scan_npm_json(path, text))
    return findings


def _scan_npmrc(path: str, text: str) -> list[dict]:
    """Fail closed on unreviewed npm transport/auth settings; never echo values."""
    findings = []
    safe_keys = {
        "cache", "fund", "save-exact", "audit", "ignore-scripts", "package-lock",
        "engine-strict", "strict-ssl",
    }
    for number, raw_line in enumerate(text.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith(("#", ";")):
            continue
        key, separator, value = line.partition("=")
        key, value = key.strip().casefold(), value.strip().strip("\"'")
        reason = None
        if not separator:
            reason = "npmrc_unreviewed_setting"
        elif re.search(r"token|_auth|password|passwd|credential|username", key):
            reason = "npmrc_authentication_setting"
        elif key == "registry" or key.endswith(":registry"):
            if value != NPM_REGISTRY:
                reason = "npmrc_unapproved_registry"
        elif key not in safe_keys:
            reason = "npmrc_unreviewed_setting"
        elif key == "cache":
            if value != "../data/npm-cache":
                reason = "npmrc_unapproved_cache_path"
        elif value not in {"true", "false"} or key == "strict-ssl" and value != "true":
            reason = "npmrc_unreviewed_setting"
        if reason:
            findings.append(_finding(path, reason, line=number))
    return findings


def _npm_dependency_specs_valid(package: dict) -> bool:
    if any(
        package.get(field)
        for field in (
            "workspaces", "overrides", "bundledDependencies", "bundleDependencies", "inBundle"
        )
    ):
        return False
    for group in ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies"):
        dependencies = package.get(group, {})
        if not isinstance(dependencies, dict):
            return False
        for name, version in dependencies.items():
            if (
                not isinstance(name, str)
                or not isinstance(version, str)
                or not NPM_VERSION_SPEC.fullmatch(version)
            ):
                return False
    return True


def _npm_tarball_valid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        url = urlsplit(value)
        return (
            url.scheme == "https"
            and url.netloc == "registry.npmjs.org"
            and not url.query
            and not url.fragment
            and bool(NPM_PACKAGE_PATH.fullmatch(url.path))
        )
    except ValueError:
        return False


def _npm_integrity_valid(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("sha512-"):
        return False
    encoded = value.removeprefix("sha512-")
    try:
        digest = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        return False
    return len(digest) == 64 and base64.b64encode(digest).decode("ascii") == encoded


def _scan_npm_json(path: str, text: str) -> list[dict]:
    """Review package provenance statically, without npm execution or downloads."""
    try:
        document = json.loads(text)
        if not isinstance(document, dict):
            raise ValueError
    except (ValueError, TypeError):
        return [_finding(path, "npm_invalid_json")]
    if path == "frontend/package.json":
        return (
            [] if _npm_dependency_specs_valid(document)
            else [_finding(path, "npm_unapproved_dependency_source")]
        )
    packages = document.get("packages")
    if (
        document.get("lockfileVersion") != 3
        or not isinstance(packages, dict)
        or not isinstance(packages.get(""), dict)
    ):
        return [_finding(path, "npm_unreviewed_lockfile_structure")]
    findings = []
    for name, package in packages.items():
        if (
            not isinstance(package, dict)
            or not _npm_dependency_specs_valid(package)
            or package.get("link")
        ):
            findings.append(_finding(path, "npm_unapproved_dependency_source"))
            continue
        if name == "":
            continue
        if (
            not isinstance(name, str)
            or not name.startswith("node_modules/")
            or _safe_relative(name) is None
            or not _npm_tarball_valid(package.get("resolved"))
        ):
            findings.append(_finding(path, "npm_unapproved_dependency_source"))
        if not _npm_integrity_valid(package.get("integrity")):
            findings.append(_finding(path, "npm_missing_or_invalid_integrity"))
    # Record only reasons: package metadata and rejected URLs may contain secrets.
    return list({item["reason"]: item for item in findings}.values())


def _extract_docx(content: bytes) -> str:
    """Inspect bounded XML/relationships; never invoke Office or fetch targets."""
    from defusedxml import ElementTree

    text = []
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as package:
            members = package.infolist()
            if len(members) > 300 or sum(item.file_size for item in members) > 16 * 1024 * 1024:
                raise ValueError("docx_expansion_limit_exceeded")
            for member in members:
                name = member.filename
                pure = _safe_relative(name)
                if pure is None or member.flag_bits & 1 or member.file_size > 4 * 1024 * 1024:
                    raise ValueError("unsafe_docx_member")
                if stat.S_ISLNK(member.external_attr >> 16):
                    raise ValueError("unsafe_docx_member")
                if not (name.endswith((".xml", ".rels")) or name == "docProps/thumbnail.jpeg"):
                    raise ValueError("docx_embedded_or_unreviewed_content")
                if name == "docProps/thumbnail.jpeg":
                    continue
                document = ElementTree.fromstring(package.read(member))
                if name.endswith(".rels"):
                    for relation in document:
                        target = relation.attrib.get("Target", "")
                        kind = relation.attrib.get("Type", "").casefold()
                        if (
                            relation.attrib.get("TargetMode", "").casefold() == "external"
                            or target.startswith(("/", "\\"))
                            or re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target)
                            or kind.rsplit("/", 1)[-1] in {"vbaproject", "oleobject", "package"}
                        ):
                            raise ValueError("docx_external_or_active_relationship")
                text.extend(document.itertext())
                text.extend(value for node in document.iter() for value in node.attrib.values())
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("docx_structure_inspection_failed") from error
    return "\n".join(text)


def _extract_pdf(content: bytes) -> str:
    """Bound object/stream/page inspection without executing actions or opening URLs."""
    from pypdf import PdfReader, apply_configuration
    from pypdf.generic import ArrayObject, DictionaryObject, IndirectObject, StreamObject

    forbidden = {
        "/JS",
        "/JavaScript",
        "/EmbeddedFiles",
        "/EF",
        "/OpenAction",
        "/AA",
        "/A",
        "/AcroForm",
        "/XFA",
        "/RichMedia",
        "/Launch",
        "/SubmitForm",
        "/URI",
        "/GoToR",
    }
    limits = {
        "zlib_maximum_output_length": 4 * 1024 * 1024,
        "lzw_maximum_output_length": 4 * 1024 * 1024,
        "run_length_maximum_output_length": 4 * 1024 * 1024,
        "array_based_stream_maximum_output_length": 4 * 1024 * 1024,
        "maximum_declared_stream_length": 4 * 1024 * 1024,
    }
    limits["disable_legacy_handling"] = True
    text: list[str] = []
    seen: set[tuple[int, int]] = set()
    stream_bytes = 0
    objects = 0

    def visit(obj: Any, depth: int = 0) -> None:
        nonlocal stream_bytes, objects
        objects += 1
        if objects > 10000 or depth > 30:
            raise ValueError("pdf_object_limit_exceeded")
        if isinstance(obj, IndirectObject):
            identity = (obj.idnum, obj.generation)
            if identity in seen:
                return
            seen.add(identity)
            visit(obj.get_object(), depth + 1)
        elif isinstance(obj, DictionaryObject):
            if forbidden.intersection(obj.keys()):
                raise ValueError("pdf_active_or_embedded_content")
            if isinstance(obj, StreamObject):
                decoded = obj.get_data()
                stream_bytes += len(decoded)
                if len(decoded) > 4 * 1024 * 1024 or stream_bytes > 16 * 1024 * 1024:
                    raise ValueError("pdf_stream_limit_exceeded")
                text.append(decoded.decode("utf-8", errors="ignore"))
            for value in obj.values():
                visit(value, depth + 1)
        elif isinstance(obj, (list, ArrayObject)):
            for value in obj:
                visit(value, depth + 1)
        elif isinstance(obj, str):
            text.append(obj)

    try:
        with apply_configuration(**limits):
            reader = PdfReader(io.BytesIO(content), strict=True)
            if reader.is_encrypted or len(reader.pages) > 10:
                raise ValueError("pdf_encrypted_or_page_limit_exceeded")
            visit(reader.trailer)
            for generation, identifiers in reader.xref.items():
                if generation == 65535:
                    continue
                for identifier in identifiers:
                    if identifier:
                        visit(IndirectObject(identifier, generation, reader))
            for page in reader.pages:
                text.append(page.extract_text() or "")
    except ValueError:
        raise
    except Exception as error:
        raise ValueError("pdf_structure_inspection_failed") from error
    return "\n".join(text)


def _candidate_text(path: str, content: bytes) -> str:
    if path in BINARY_EXAMPLES:
        approved = BINARY_EXAMPLES[path]
        if len(content) != approved["size_bytes"] or _digest(content) != approved["sha256"]:
            raise ValueError("reviewed_binary_digest_mismatch")
        try:
            # Parser diagnostics may quote input. Discard those streams rather than
            # allowing rejected document contents into a terminal or CI log.
            with (
                contextlib.redirect_stdout(io.StringIO()),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                return (
                    _extract_docx(content)
                    if approved["format"] == "docx"
                    else _extract_pdf(content)
                )
        except Exception as error:
            # Library exception strings can contain document contents: never surface them.
            approved_reasons = {
                "docx_expansion_limit_exceeded",
                "unsafe_docx_member",
                "docx_embedded_or_unreviewed_content",
                "docx_external_or_active_relationship",
                "pdf_object_limit_exceeded",
                "pdf_active_or_embedded_content",
                "pdf_stream_limit_exceeded",
                "pdf_encrypted_or_page_limit_exceeded",
            }
            reason = str(error) if str(error) in approved_reasons else "binary_inspection_failed"
            raise ValueError(reason) from None
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ValueError("invalid_utf8_encoding") from error
    if "\x00" in text:
        raise ValueError("binary_content_not_allowed")
    if text.startswith("version https://git-lfs.github.com/spec/v1"):
        raise ValueError("git_lfs_pointer_content_not_audited")
    return text


def audit_repository(
    root: Path,
    paths: list[str] | None = None,
    *,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    max_files: int = MAX_FILES,
    inspect_git: bool = True,
) -> tuple[dict, dict]:
    root = root.resolve(strict=True)
    if paths is None:
        candidates, excluded, findings = discover_candidates(root)
    else:
        candidates, excluded, findings = paths, [], []
    entries = []
    total_bytes = 0
    if len(candidates) > max_files:
        findings.append(_finding(".", "candidate_count_limit_exceeded"))
        candidates = candidates[:max_files]
    for raw_path in sorted(set(candidates)):
        pure = _safe_relative(raw_path)
        if pure is None:
            findings.append(_finding("<invalid-candidate>", "invalid_relative_path"))
            continue
        relative = pure.as_posix()
        if not _allowed(pure):
            findings.append(_finding(relative, "candidate_outside_allowlist"))
            continue
        path = root.joinpath(*pure.parts)
        try:
            parent = root
            for part in pure.parts:
                parent = parent / part
                if _is_link(parent.lstat()):
                    raise ValueError("symlink_or_reparse_point")
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("not_regular_file")
            if info.st_size > max_file_bytes:
                raise ValueError("file_size_limit_exceeded")
            if total_bytes + info.st_size > max_total_bytes:
                raise ValueError("total_size_limit_exceeded")
            with path.open("rb") as stream:
                content = stream.read(max_file_bytes + 1)
                after = os.fstat(stream.fileno())
            if len(content) > max_file_bytes:
                raise ValueError("file_size_limit_exceeded")
            if (info.st_size, info.st_mtime_ns, info.st_ino) != (
                after.st_size,
                after.st_mtime_ns,
                after.st_ino,
            ):
                raise ValueError("file_changed_during_audit")
            text = _candidate_text(relative, content)
        except ValueError as error:
            findings.append(_finding(relative, str(error)))
            continue
        except OSError:
            findings.append(_finding(relative, "file_unreadable"))
            continue
        total_bytes += len(content)
        entries.append(
            {
                "path": relative,
                "sha256": _digest(content),
                "size_bytes": len(content),
                "file_type": "regular",
                "mode": "100755" if info.st_mode & 0o111 else "100644",
            }
        )
        findings.extend(scan_text(relative, text))
    git_state = "not_inspected"
    if inspect_git and (root / ".git").exists():
        try:
            process = subprocess.run(
                ["git", "check-ignore", "--no-index", "--stdin", "-z"],
                input=b"\x00".join(entry["path"].encode("utf-8") for entry in entries) + b"\x00",
                cwd=root,
                capture_output=True,
                timeout=15,
                check=False,
            )
            if process.returncode not in {0, 1}:
                raise ValueError("git_ignore_inspection_failed")
            ignored = set(process.stdout.decode("utf-8").strip("\x00").split("\x00"))
            for entry in entries:
                entry["git_ignored"] = entry["path"] in ignored
                if entry["git_ignored"]:
                    findings.append(_finding(entry["path"], "allowlisted_candidate_git_ignored"))
            git_state = "checked_candidates_only_not_git_history"
        except (OSError, ValueError, UnicodeError, subprocess.TimeoutExpired):
            findings.append(_finding(".", "git_ignore_inspection_failed"))
            git_state = "failed"
    manifest = {"schema_version": 1, "files": entries, "total_bytes": total_bytes}
    report = {
        "schema_version": 1,
        "status": "blocked" if findings else "ready_for_review",
        "scope": "allowlisted_worktree_candidates_only",
        "git_inspection": git_state,
        "counts": {
            "candidate_files": len(entries),
            "candidate_bytes": total_bytes,
            "blocking_findings": len(findings),
            "excluded_paths": len(excluded),
        },
        "findings": findings,
        "excluded": excluded,
        "manifest_sha256": _digest(json.dumps(manifest, ensure_ascii=False, sort_keys=True)),
        "limitations": [
            "Heuristic scan is not a guarantee that every secret is detected.",
            "No Git history, staged tree, or remote state is approved by this report.",
            "Re-audit and compare hashes immediately before any staging/publication.",
        ],
    }
    return report, manifest


def _save_json(root: Path, destination: Path, value: dict) -> None:
    root = root.resolve()
    data_root = (root / "data").resolve()
    destination = destination.resolve()
    if not data_root.is_relative_to(root) or not destination.is_relative_to(data_root):
        raise ValueError("Audit artifacts must remain inside the repository data directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def compare_manifests(expected: dict, current: dict) -> list[dict]:
    """Compare a reviewed snapshot without staging anything or trusting its path list."""
    fields = ("path", "sha256", "size_bytes", "file_type", "mode")
    try:
        previous = {
            entry["path"]: {key: entry[key] for key in fields} for entry in expected["files"]
        }
        actual = {entry["path"]: {key: entry[key] for key in fields} for entry in current["files"]}
        if expected["schema_version"] != 1 or len(previous) != len(expected["files"]):
            raise ValueError
        if any(
            _safe_relative(path) is None or not _allowed(PurePosixPath(path)) for path in previous
        ):
            raise ValueError
    except (KeyError, TypeError, ValueError):
        return [_finding("<manifest>", "invalid_reviewed_manifest")]
    return [
        _finding(path, "candidate_differs_from_reviewed_manifest")
        for path in sorted(previous.keys() | actual.keys())
        if previous.get(path) != actual.get(path)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--report", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument(
        "--check-manifest",
        type=Path,
        help="Block on additions/removals/hash/size/mode changes since review",
    )
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    report, manifest = audit_repository(root)
    if args.check_manifest:
        try:
            if args.check_manifest.stat().st_size > 2 * 1024 * 1024:
                raise ValueError
            expected = json.loads(args.check_manifest.read_text(encoding="utf-8"))
            differences = compare_manifests(expected, manifest)
        except (OSError, ValueError):
            differences = [_finding("<manifest>", "invalid_reviewed_manifest")]
        report["findings"].extend(differences)
        report["counts"]["blocking_findings"] = len(report["findings"])
        report["status"] = "blocked" if report["findings"] else "ready_for_review"
    if args.report:
        _save_json(root, args.report, report)
    if args.manifest:
        _save_json(root, args.manifest, manifest)
    print(json.dumps({"status": report["status"], **report["counts"]}, ensure_ascii=False))
    return 1 if report["findings"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
