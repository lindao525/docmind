"""Exclusive experiment selection and holdout claims under project-owned data.

This is an integrity and replay boundary for the trusted local runner, not a
signature or an authorization service against a user who can rewrite local files.
The caller freezes a development-only decision, then loads that frozen decision
before claiming holdout. This module never inspects holdout data or selects a model.
"""

import json
import os
from pathlib import Path
from uuid import uuid4

from app.evaluation.artifacts import fingerprint, read_json
from app.evaluation.dataset import DatasetError

SELECTION_SCHEMA = "docmind.experiment-selection.v1"
CLAIM_SCHEMA = "docmind.holdout-claim.v1"
DATA_ROOT = Path(__file__).resolve().parents[2] / "data"


def _target(path):
    target = Path(path).resolve()
    if not target.is_relative_to(DATA_ROOT.resolve()):
        raise DatasetError("Experiment artifacts must stay in project data")
    if target == DATA_ROOT.resolve():
        raise DatasetError("Experiment artifact must be a file within project data")
    return target


def _canonical(value):
    try:
        return json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise DatasetError("Experiment selection must be finite JSON data") from exc


def _validate_seal(seal):
    if (
        not isinstance(seal, dict)
        or set(seal) != {"schema", "selection", "selection_sha256"}
        or seal["schema"] != SELECTION_SCHEMA
        or not isinstance(seal["selection"], dict)
        or not seal["selection"]
    ):
        raise DatasetError("Invalid experiment selection seal")
    # Validate with stricter finite JSON serialization before using shared hashing.
    _canonical(seal)
    if seal["selection_sha256"] != fingerprint(seal["selection"]):
        raise DatasetError("Experiment selection digest mismatch")
    return seal


def _create_exclusive(target, value):
    """Publish a complete file atomically without replacing an existing decision.

    The temporary file and hard link share one filesystem. os.link is an
    exclusive atomic publication on the local NTFS data volume; unlike replace,
    competing creators cannot overwrite a decision already made by another run.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name("." + target.name + "." + uuid4().hex + ".tmp")
    try:
        with temporary.open("xb") as stream:
            stream.write(_canonical(value) + b"\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, target)
        except FileExistsError:
            return False
        return True
    finally:
        temporary.unlink(missing_ok=True)


def freeze_selection(path, payload):
    """Create an immutable decision; only identical subsequent freezes are idempotent."""
    target = _target(path)
    if not isinstance(payload, dict) or not payload:
        raise DatasetError("Experiment selection must be a nonempty JSON object")
    # Round-trip makes the returned selection independent of mutable caller input.
    selection = json.loads(_canonical(payload))
    seal = {
        "schema": SELECTION_SCHEMA,
        "selection": selection,
        "selection_sha256": fingerprint(selection),
    }
    if _create_exclusive(target, seal):
        return seal
    existing = load_selection(target)
    if existing != seal:
        raise DatasetError("Experiment selection is already frozen; changing it is forbidden")
    return existing


def load_selection(path):
    """Load the frozen local selection and reject malformed or tampered digests."""
    return _validate_seal(read_json(_target(path)))


def claim_holdout(path, seal, *, resume=False):
    """Claim one final evaluation; explicit same-seal resume cannot change selection."""
    target = _target(path)
    _validate_seal(seal)
    claim = {
        "schema": CLAIM_SCHEMA,
        "selection_sha256": seal["selection_sha256"],
        "state": "started",
    }
    if not resume and _create_exclusive(target, claim):
        return claim
    if not target.exists():
        raise DatasetError("Holdout cannot resume before its first trusted claim")
    existing = read_json(target)
    if existing != claim:
        raise DatasetError("Holdout claim differs from the frozen selection or is invalid")
    if not resume:
        raise DatasetError("Holdout was already claimed; fresh execution is forbidden")
    return existing
