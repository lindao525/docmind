"""Execute a bounded affected lane from an audited, secret-free source snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
SAFE_KEYS = {"", "ci-dummy-key", "dummy", "test-key", "ci-sentinel"}


def digest_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_selectors(selectors: list[str], root: Path) -> list[str]:
    if not isinstance(selectors, list) or not 1 <= len(selectors) <= 24:
        raise ValueError("CI requires 1 to 24 explicit selectors")
    files = set()
    for selector in selectors:
        if not isinstance(selector, str) or any(c in selector for c in "\\*?\r\n"):
            raise ValueError("CI selector must be an exact test file or node")
        relative = selector.split("::", 1)[0]
        path = PurePosixPath(relative)
        if (
            path.is_absolute()
            or ".." in path.parts
            or not re.fullmatch(r"tests/(?:[A-Za-z0-9_-]+/)*test_[A-Za-z0-9_]+\.py", relative)
        ):
            raise ValueError("CI selector must name a test file")
        if not (root / relative).is_file() or (root / relative).is_symlink():
            raise ValueError("CI selector file is unavailable")
        files.add(relative)
    if len(files) > 12 or len(set(selectors)) != len(selectors):
        raise ValueError("CI selector set exceeds its finite file budget or duplicates nodes")
    return selectors


def load_lane(plan: dict, lane_name: str, root: Path) -> dict:
    expected = plan.get("plan_digest")
    canonical = {key: value for key, value in plan.items() if key != "plan_digest"}
    actual = hashlib.sha256(
        json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    if plan.get("status") != "ready" or expected != actual:
        raise ValueError("CI plan is not ready or its digest changed")
    lanes = [lane for lane in plan.get("lanes", []) if lane.get("lane") == lane_name]
    if len(lanes) != 1:
        raise ValueError("CI lane must appear exactly once")
    lane = lanes[0]
    validate_selectors(lane.get("selectors"), root)
    if type(lane.get("max_tests")) is not int or not 1 <= lane["max_tests"] <= 256:
        raise ValueError("CI lane needs an approved finite test count")
    hashes = lane.get("expected_files_sha256", {})
    if not hashes:
        raise ValueError("CI plan must bind source hashes")
    for relative, expected_hash in hashes.items():
        path = safe_source(root, relative)
        if digest_file(path) != expected_hash:
            raise ValueError("CI source differs from planned hashes")
    return lane


def safe_source(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if parts.is_absolute() or ".." in parts.parts or "\\" in relative:
        raise ValueError("Unsafe publication path")
    if any(
        (part.startswith(".env") and part != ".env.example")
        or part in {"data", ".git", ".venv", "secrets"}
        for part in parts.parts
    ):
        raise ValueError("Secret or runtime path cannot enter CI source")
    path = root / relative
    if any(parent.is_symlink() for parent in [path, *path.parents] if parent != root.parent):
        raise ValueError("Symlinks cannot enter CI source")
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Publication source is unavailable")
    return path


def snapshot_source(root: Path, manifest: dict, destination: Path) -> None:
    from scripts.audit_repository import audit_repository, compare_manifests

    report, current = audit_repository(root)
    if report.get("status") != "ready_for_review" or compare_manifests(manifest, current):
        raise ValueError("Publication audit or exact manifest conformance failed")
    destination.mkdir(parents=True, exist_ok=False)
    for entry in manifest["files"]:
        source = safe_source(root, entry["path"])
        if digest_file(source) != entry["sha256"] or source.stat().st_size != entry["size_bytes"]:
            raise ValueError("Publication source changed before copy")
        target = destination / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if digest_file(target) != entry["sha256"] or digest_file(source) != entry["sha256"]:
            raise ValueError("Publication source changed during copy")


def clean_environment(
    source: dict[str, str], owned: dict[str, str] | None = None
) -> dict[str, str]:
    from scripts.ci_environment import MODEL_SENTINEL

    for name, value in {**source, **(owned or {})}.items():
        if name.upper() in {"DOCMIND_MODEL_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}:
            if value not in SAFE_KEYS | {MODEL_SENTINEL}:
                raise ValueError("Real model API credentials are forbidden in CI")
    allowed = {
        "PATH",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "PATHEXT",
        "LANG",
        "LC_ALL",
        "GITHUB_ACTIONS",
        "GITHUB_RUN_ID",
        "GITHUB_RUN_ATTEMPT",
        "GITHUB_JOB",
        "GITHUB_SHA",
        "GITHUB_REPOSITORY",
        "GITHUB_WORKFLOW",
        "CI",
    }
    result = {name: value for name, value in source.items() if name.upper() in allowed}
    if owned:
        result.update({name: value for name, value in owned.items() if name.startswith("DOCMIND_")})
    for name in list(result):
        if name.upper().endswith("_PROXY") or name.upper() in {"ALL_PROXY", "NO_PROXY"}:
            result.pop(name)
    result.update(
        {
            "AWS_EC2_METADATA_DISABLED": "true",
            "DOCMIND_MODEL_API_KEY": (owned or {}).get("DOCMIND_MODEL_API_KEY", "ci-dummy-key"),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
    )
    return result


def load_execution_environment(path: Path, root: Path) -> tuple[dict, dict[str, str]]:
    """Load only a validated owner file's exact sibling, or that owned ci.env itself."""
    from scripts.ci_environment import load_owned

    path = path.resolve(strict=True)
    if path.name not in {"owner.json", "ci.env"}:
        raise ValueError("CI environment must name owner.json or its owned ci.env")
    env_file = path.with_name("ci.env")
    manifest, values = load_owned(env_file)
    if (
        Path(manifest["root"]).resolve() != root.resolve()
        or Path(manifest["env_file"]).resolve() != env_file
        or path.parent != Path(manifest["data_dir"]).resolve()
    ):
        raise ValueError("CI runtime belongs to another source or environment directory")
    return manifest, values


def run_lane(
    plan_path: Path,
    lane_name: str,
    source_manifest: Path,
    output_dir: Path,
    environment: Path | None = None,
    root: Path = ROOT,
) -> dict:
    data = (root / "data").resolve()
    output_dir = output_dir.resolve()
    if not data.is_relative_to(root.resolve()) or not output_dir.is_relative_to(data):
        raise ValueError("CI output must remain below project data")
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    lane = load_lane(plan, lane_name, root)
    owned = {}
    runtime_identity = None
    if lane.get("required_capabilities"):
        if environment is None:
            raise ValueError("Selected integration lane requires an owned CI runtime")
        runtime_identity, owned = load_execution_environment(environment, root)
        if runtime_identity.get("state") != "ready":
            raise ValueError("Owned CI services must be ready before execution")
        if not set(lane["required_capabilities"]).issubset(
            runtime_identity.get("capabilities", [])
        ):
            raise ValueError("Owned CI runtime does not provide every planned capability")
    elif environment is not None:
        raise ValueError("Unit lane cannot receive service credentials")
    child_env = clean_environment(dict(os.environ), owned)
    run_dir = output_dir / ("run-" + uuid4().hex)
    run_dir.mkdir(parents=True, exist_ok=False)
    snapshot = run_dir / "source"
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    snapshot_source(root, source, snapshot)
    load_lane(plan, lane_name, snapshot)
    temp = run_dir / "tmp"
    temp.mkdir()
    contract = {
        "selectors": lane["selectors"],
        "max_tests": lane["max_tests"],
        "result_file": str(run_dir / "results.json"),
        "junit_file": str(run_dir / "junit.xml"),
    }
    contract_file = run_dir / "contract.json"
    contract_file.write_text(json.dumps(contract), encoding="utf-8")
    child_env.update(
        {
            "DOCMIND_CI_CONTRACT": str(contract_file),
            "PYTHONPATH": str(snapshot),
            "TMP": str(temp),
            "TEMP": str(temp),
            "TMPDIR": str(temp),
            "UV_CACHE_DIR": str(run_dir / "uv-cache"),
        }
    )
    started = datetime.now(UTC).isoformat()
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-p",
        "scripts.ci_pytest",
        "-q",
        "--rootdir",
        str(snapshot),
        "--basetemp",
        str(run_dir / "pytest"),
        "--tb=no",
        "--capture=fd",
        *lane["selectors"],
    ]
    # Pytest's raw stream can contain credentials in exceptions or captured headers.
    # It is deliberately neither persisted nor uploaded.
    timed_out = False
    try:
        completed = subprocess.run(
            command,
            cwd=snapshot,
            env=child_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
            timeout=900,
        )
        exit_code = completed.returncode
    except subprocess.TimeoutExpired:
        exit_code = 124
        timed_out = True
    result_path = run_dir / "results.json"
    result = (
        json.loads(result_path.read_text(encoding="utf-8"))
        if result_path.exists()
        else {"status": "failed", "violations": ["missing_execution_receipt"], "nodes": []}
    )
    if timed_out:
        result["status"] = "failed"
        result.setdefault("violations", []).append("execution_timeout")
    if not (run_dir / "junit.xml").exists():
        suite = ET.Element("testsuite", name="docmind-ci", tests="0", errors="1")
        ET.SubElement(suite, "error", message="CI execution did not produce a receipt")
        ET.ElementTree(suite).write(run_dir / "junit.xml", encoding="utf-8", xml_declaration=True)
    from scripts.ci_pytest import safe_nodeid

    receipt = {
        "schema_version": "docmind-ci-run-v1",
        "plan_digest": plan["plan_digest"],
        "lane": lane_name,
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "code_hashes": lane["expected_files_sha256"],
        "selectors": [safe_nodeid(selector) for selector in lane["selectors"]],
        "identity": {
            key: child_env.get(key)
            for key in (
                "GITHUB_ACTIONS",
                "GITHUB_RUN_ID",
                "GITHUB_RUN_ATTEMPT",
                "GITHUB_JOB",
                "GITHUB_SHA",
                "GITHUB_REPOSITORY",
            )
        },
        "runtime_run_id": runtime_identity.get("run_id") if runtime_identity else None,
        "python_socket_guard_only": True,
        "exit_code": exit_code,
        "status": "passed" if exit_code == 0 and result["status"] == "passed" else "failed",
        "result": result,
    }
    (run_dir / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--lane", required=True)
    parser.add_argument("--environment", type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    try:
        receipt = run_lane(
            args.plan, args.lane, args.source_manifest, args.output_dir, args.environment
        )
    except (ValueError, KeyError, OSError):
        print("CI preflight failed; no raw exception details are published.")
        return 1
    print(json.dumps({"status": receipt["status"], "lane": receipt["lane"]}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
