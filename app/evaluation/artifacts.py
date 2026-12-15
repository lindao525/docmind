"""Atomic D-drive run artifacts with canonical content digests."""

import json
from pathlib import Path

from app.evaluation.dataset import DatasetError, sha256, strict_json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def fingerprint(value):
    return sha256(canonical(value))


def write_json(path, value):
    target = Path(path).resolve()
    root = Path(__file__).resolve().parents[2] / "data"
    if not target.is_relative_to(root.resolve()):
        raise DatasetError("Runtime evaluation artifacts must stay in project data")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(target.suffix + ".tmp")
    temporary.write_bytes(canonical(value) + b"\n")
    temporary.replace(target)


def read_json(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(32 * 1024 * 1024 + 1)
    if len(raw) > 32 * 1024 * 1024:
        raise DatasetError("Evaluation artifact too large")
    return strict_json(raw)
