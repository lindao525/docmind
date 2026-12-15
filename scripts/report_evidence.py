"""Read-only, hash-pinned evidence for reports; no services or source execution.

The caller must independently trust the expected SHA-256 pins. Integrity does not
establish authenticity, and a matching file is not proof of a successful experiment.
Only ``reference()`` metadata should be copied into a report by default.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
from dataclasses import dataclass, fields
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

DEFAULT_MAX_BYTES = 32 * 1024 * 1024
HARD_MAX_BYTES = 128 * 1024 * 1024
ALLOWED_SOURCE_ROOTS = frozenset({"data", "scripts", "docs", "app", "deploy", "datasets"})
ALLOWED_ROOT_FILES = frozenset({"pyproject.toml", "uv.lock", "README.md", "AGENTS.md"})
ALLOWED_COMPARISON_AXES = frozenset({"k", "mode"})
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}\Z")
_SENSITIVE_PART = re.compile(
    r"(?:^|[._-])(?:secrets?|credentials?|certs?|certificates?|keys?|tokens?|passwords?)"
    r"(?:$|[._-])",
    re.IGNORECASE,
)
_SENSITIVE_SUFFIXES = frozenset(
    {".pem", ".key", ".p12", ".pfx", ".crt", ".cer", ".jks", ".der", ".pub", ".keystore"}
)
# Existing fictional evaluation taxonomy: these JSON observations describe a
# rotation policy, not key material. Only the complete observation filename in
# this namespace may bypass the sensitive-word check; all other guards remain.
_FICTIONAL_KEY_ROTATION_OBSERVATION = re.compile(
    r"data/evaluation/strategy-experiments/"
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/"
    r"(?P<split>dev|holdout)/observations/[a-z][a-z0-9_]{0,63}/"
    r"(?P=split)-key_rotation-0[1-4]\.json\Z"
)


class EvidenceError(ValueError):
    """Stable, sanitized failure; never includes source content or OS errors."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(f"evidence verification failed [{code}]")


@dataclass(frozen=True)
class EvidenceSpec:
    id: str
    repo_relative_path: str
    expected_sha256: str
    role: str
    max_bytes: int = DEFAULT_MAX_BYTES


@dataclass(frozen=True)
class VerifiedEvidence:
    spec: EvidenceSpec
    raw_bytes: bytes
    sha256: str
    size_bytes: int

    def reference(self) -> dict[str, str | int]:
        return {
            "id": self.spec.id,
            "repo_relative_path": self.spec.repo_relative_path,
            "sha256": self.sha256,
            "role": self.spec.role,
            "size_bytes": self.size_bytes,
        }

    def json(self) -> Any:
        """Parse verified UTF-8 JSON, rejecting duplicate keys and nonfinite numbers."""
        return _parse_json(_decode(self.raw_bytes))

    def jsonl(self) -> list[Any]:
        """Parse verified UTF-8 JSON Lines; empty files and blank lines are invalid."""
        lines = _decode(self.raw_bytes).split("\n")
        if lines[-1] == "":
            lines.pop()
        if not lines or any(not line.strip() for line in lines):
            raise EvidenceError("INVALID_JSONL")
        try:
            return [_parse_json(line) for line in lines]
        except EvidenceError as exc:
            if exc.code == "INVALID_JSON":
                raise EvidenceError("INVALID_JSONL") from None
            raise


def _decode(raw: bytes) -> str:
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise EvidenceError("INVALID_UTF8") from None


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise EvidenceError("DUPLICATE_JSON_KEY")
        result[key] = value
    return result


def _reject_constant(_: str) -> Any:
    raise EvidenceError("NONFINITE_JSON_NUMBER")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise EvidenceError("NONFINITE_JSON_NUMBER")
    return number


def _parse_json(text: str) -> Any:
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_object,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
        )
    except (ValueError, RecursionError) as exc:
        if isinstance(exc, EvidenceError):
            raise
        raise EvidenceError("INVALID_JSON") from None


def _validate_spec(spec: EvidenceSpec) -> None:
    if (
        not isinstance(spec, EvidenceSpec)
        or not isinstance(spec.id, str)
        or not _IDENTIFIER.fullmatch(spec.id)
        or not isinstance(spec.role, str)
        or not _IDENTIFIER.fullmatch(spec.role)
        or not isinstance(spec.expected_sha256, str)
        or not _SHA256.fullmatch(spec.expected_sha256)
        or type(spec.max_bytes) is not int
        or not 0 < spec.max_bytes <= HARD_MAX_BYTES
    ):
        raise EvidenceError("INVALID_SPEC")


def _relative_path(value: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise EvidenceError("UNSAFE_PATH")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or PureWindowsPath(value).is_absolute()
        or value != path.as_posix()
        or any(part in {".", ".."} for part in value.split("/"))
        or any(any(ord(char) < 32 for char in part) for part in path.parts)
        or not (
            (len(path.parts) >= 2 and path.parts[0] in ALLOWED_SOURCE_ROOTS)
            or value in ALLOWED_ROOT_FILES
        )
    ):
        raise EvidenceError("UNSAFE_PATH")
    fictional_observation = bool(_FICTIONAL_KEY_ROTATION_OBSERVATION.fullmatch(value))
    for index, part in enumerate(path.parts):
        if PureWindowsPath(part).is_reserved():
            raise EvidenceError("UNSAFE_PATH")
        lowered = part.lower()
        if (
            lowered.startswith(".env")
            or lowered.endswith((".env", ".env.local"))
            or lowered in {".ssh", ".gnupg"}
            or lowered.startswith(("id_rsa", "id_dsa", "id_ecdsa", "id_ed25519"))
            or (
                _SENSITIVE_PART.search(part)
                and not (fictional_observation and index == len(path.parts) - 1)
            )
            or Path(part).suffix.lower() in _SENSITIVE_SUFFIXES
            or part.endswith((" ", "."))
        ):
            raise EvidenceError("SENSITIVE_SOURCE")
    return path


def _is_link(info: os.stat_result) -> bool:
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024)
    )


def _inspect_path(root: Path, relative: PurePosixPath) -> os.stat_result:
    current = root
    for index, part in enumerate((None, *relative.parts)):
        if part is not None:
            current = current / part
        try:
            info = current.lstat()
        except FileNotFoundError:
            raise EvidenceError("MISSING_SOURCE") from None
        except OSError:
            raise EvidenceError("SOURCE_UNREADABLE") from None
        if _is_link(info):
            raise EvidenceError("LINK_SOURCE")
        if index < len(relative.parts):
            if not stat.S_ISDIR(info.st_mode):
                raise EvidenceError("UNSAFE_PATH")
        elif not stat.S_ISREG(info.st_mode):
            raise EvidenceError("NOT_REGULAR_FILE")
        elif info.st_nlink != 1:
            raise EvidenceError("HARDLINK_SOURCE")
    return info


def _identity(info: os.stat_result) -> tuple[int, int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def load_evidence(root: Path | str, specs: list[EvidenceSpec] | tuple[EvidenceSpec, ...]) -> dict[
    str, VerifiedEvidence
]:
    """Verify all pins before returning; read only allowlisted repository sources.

    Source trees must not be concurrently mutated by an untrusted local actor.
    Metadata and opened-file identity checks catch ordinary replacement races;
    this is not an OS sandbox against an attacker controlling the filesystem.
    """
    root = Path(root).absolute()
    seen: set[str] = set()
    prepared: list[tuple[EvidenceSpec, PurePosixPath]] = []
    for spec in specs:
        _validate_spec(spec)
        if spec.id in seen:
            raise EvidenceError("DUPLICATE_EVIDENCE_ID")
        seen.add(spec.id)
        prepared.append((spec, _relative_path(spec.repo_relative_path)))
    verified: dict[str, VerifiedEvidence] = {}
    for spec, relative in prepared:
        before = _inspect_path(root, relative)
        if before.st_size > spec.max_bytes:
            raise EvidenceError("SOURCE_TOO_LARGE")
        path = root.joinpath(*relative.parts)
        flags = (
            os.O_RDONLY
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NONBLOCK", 0)
        )
        try:
            descriptor = os.open(path, flags)
            with os.fdopen(descriptor, "rb") as source:
                opened = os.fstat(source.fileno())
                if _identity(opened) != _identity(before) or opened.st_nlink != 1:
                    raise EvidenceError("SOURCE_CHANGED")
                raw = source.read(spec.max_bytes + 1)
                after_read = os.fstat(source.fileno())
        except EvidenceError:
            raise
        except OSError:
            raise EvidenceError("SOURCE_UNREADABLE") from None
        after = _inspect_path(root, relative)
        if len(raw) > spec.max_bytes:
            raise EvidenceError("SOURCE_TOO_LARGE")
        if _identity(before) != _identity(after_read) or _identity(before) != _identity(after):
            raise EvidenceError("SOURCE_CHANGED")
        actual_sha256 = hashlib.sha256(raw).hexdigest()
        if actual_sha256 != spec.expected_sha256:
            raise EvidenceError("HASH_MISMATCH")
        verified[spec.id] = VerifiedEvidence(spec, raw, actual_sha256, len(raw))
    return verified


def load_manifest(
    root: Path | str, repo_relative_path: str, expected_sha256: str
) -> tuple[EvidenceSpec, ...]:
    """Load a pinned schema-v1 manifest; unknown fields/schema versions fail closed."""
    manifest = load_evidence(
        root, [EvidenceSpec("manifest", repo_relative_path, expected_sha256, "manifest")]
    )["manifest"].json()
    if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "evidence"}:
        raise EvidenceError("INVALID_MANIFEST")
    if type(manifest["schema_version"]) is not int or manifest["schema_version"] != 1:
        raise EvidenceError("UNKNOWN_SCHEMA_VERSION")
    entries = manifest["evidence"]
    if not isinstance(entries, list) or not entries:
        raise EvidenceError("INVALID_MANIFEST")
    required = {"id", "repo_relative_path", "expected_sha256", "role"}
    specs = []
    seen: set[str] = set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not required <= set(entry)
            or not set(entry) <= required | {"max_bytes"}
        ):
            raise EvidenceError("INVALID_MANIFEST")
        spec = EvidenceSpec(**entry)
        _validate_spec(spec)
        _relative_path(spec.repo_relative_path)
        if spec.id in seen:
            raise EvidenceError("DUPLICATE_EVIDENCE_ID")
        seen.add(spec.id)
        specs.append(spec)
    return tuple(specs)


@dataclass(frozen=True)
class ComparisonContext:
    """Caller-extracted experiment identity; hashes pin dataset and corpus versions.

    ``population`` names the actual evaluated scope (for example ``all-12-queries``),
    not the platform's full production population. A valid context alone makes no
    statistical or production-readiness claim.
    """

    dataset_sha256: str
    split: str
    corpus_sha256: str
    protocol: str
    protocol_version: str
    k: int
    mode: str
    population: str


def _validate_context(context: ComparisonContext) -> None:
    if not isinstance(context, ComparisonContext):
        raise EvidenceError("INVALID_COMPARISON_CONTEXT")
    for field in fields(context):
        value = getattr(context, field.name)
        if field.name == "k":
            if type(value) is not int or value <= 0:
                raise EvidenceError("INVALID_COMPARISON_CONTEXT")
        elif (
            not isinstance(value, str)
            or not value.strip()
            or len(value) > 256
            or any(ord(char) < 32 for char in value)
        ):
            raise EvidenceError("INVALID_COMPARISON_CONTEXT")
    if not _SHA256.fullmatch(context.dataset_sha256) or not _SHA256.fullmatch(
        context.corpus_sha256
    ):
        raise EvidenceError("INVALID_COMPARISON_CONTEXT")


def compare_contexts(
    left: ComparisonContext, right: ComparisonContext
) -> dict[str, tuple[str | int, str | int]]:
    """Return every differing field, without deciding whether comparison is valid."""
    _validate_context(left)
    _validate_context(right)
    return {
        field.name: (getattr(left, field.name), getattr(right, field.name))
        for field in fields(left)
        if getattr(left, field.name) != getattr(right, field.name)
    }


def assert_comparable(
    left: ComparisonContext,
    right: ComparisonContext,
    *,
    varied_axes: tuple[str, ...] | frozenset[str] = (),
) -> dict[str, tuple[str | int, str | int]]:
    """Permit only declared k/mode variation; split/provenance must always match."""
    if not isinstance(varied_axes, (tuple, frozenset)) or any(
        not isinstance(axis, str) or axis not in ALLOWED_COMPARISON_AXES for axis in varied_axes
    ):
        raise EvidenceError("INVALID_COMPARISON_AXIS")
    differences = compare_contexts(left, right)
    if set(differences) - set(varied_axes):
        raise EvidenceError("INCOMPARABLE_CONTEXT")
    return differences
