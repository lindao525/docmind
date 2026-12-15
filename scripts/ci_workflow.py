"""One bounded CI job: audit, plan, owned runtime, receipts and safe artifacts.

No remote writes, provider requests, raw child streams or credential artifacts.
Cleanup is a separate always-run workflow step, so a failed body cannot bypass it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = Path("data/lesson26/workflow")
CAPABILITIES = {"postgres", "s3", "qdrant", "opensearch", "redis_control", "redis_cache", "oidc"}
LANES = {"unit", "postgres", "storage", "retrieval", "control", "oidc", "node"}
BOOTSTRAP_STATIC_FILES = [
    "scripts/audit_repository.py",
    "scripts/ci_plan.py",
    "scripts/ci_run.py",
    "scripts/ci_pytest.py",
    "scripts/ci_environment.py",
    "scripts/ci_workflow.py",
    "scripts/ci_node.py",
    "scripts/release_backup.py",
    "scripts/release_rollback.py",
    "scripts/verify_release_lab.py",
    "tests/test_repository_audit.py",
    "tests/test_ci_plan.py",
    "tests/test_ci_run.py",
    "tests/test_ci_environment.py",
    "tests/test_ci_workflow.py",
    "tests/test_ci_node_plan.py",
    "tests/test_ci_node_workflow.py",
    "tests/test_ci_node.py",
    "tests/test_release_backup.py",
    "tests/test_release_rollback.py",
    "tests/test_release_lab_validation.py",
]


class WorkflowError(ValueError):
    """Only fixed, credential-free diagnostics cross the CLI boundary."""


def output_root(root: Path) -> Path:
    root = root.resolve(strict=True)
    if os.name == "nt" and root.drive.upper() != "D:":
        raise WorkflowError("local_ci_evidence_must_be_on_d_drive")
    target = root / OUTPUT
    for parent in [root / "data", root / "data/lesson26", target]:
        if parent.is_symlink() or not parent.resolve().is_relative_to(root):
            raise WorkflowError("ci_evidence_path_not_owned")
    return target


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read(path: Path) -> dict:
    if path.is_symlink() or path.stat().st_size > 8 * 1024 * 1024:
        raise WorkflowError("unsafe_or_oversized_json")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise WorkflowError("json_object_required")
    return value


def commit(value: object, *, zero: bool = False) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{40}", value):
        raise WorkflowError("exact_commit_sha_required")
    if not zero and value == "0" * 40:
        raise WorkflowError("zero_commit_not_allowed")
    return value


def git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, check=False, timeout=30
    )
    if result.returncode:
        raise WorkflowError("git_revision_validation_failed")
    return result.stdout.decode().strip()


def event_plan(event: dict, event_name: str, github_sha: str, root: Path) -> dict:
    """Use exact event commits; never interpolate event strings into a shell."""
    head = commit(github_sha)
    base, mode = None, "affected"
    if event_name == "pull_request":
        pull = event["pull_request"]
        head, base = commit(pull["head"]["sha"]), commit(pull["base"]["sha"])
        if pull["base"].get("ref") != "main":
            raise WorkflowError("only_main_target_supported")
    elif event_name == "push":
        if event.get("ref") != "refs/heads/main" or commit(event["after"]) != head:
            raise WorkflowError("unexpected_push_target")
        before = commit(event["before"], zero=True)
        if before == "0" * 40:
            if git(root, "rev-list", "--count", head) != "1":
                raise WorkflowError("initial_push_requires_one_root_commit_or_manual_dispatch")
            mode = "bootstrap"
        else:
            base = before
    elif event_name == "workflow_dispatch":
        inputs = event.get("inputs") or {}
        requested = inputs.get("mode", "auto")
        if requested not in {"auto", "bootstrap", "affected"}:
            raise WorkflowError("invalid_dispatch_mode")
        mode = "bootstrap" if requested == "bootstrap" else "affected"
        if mode == "affected":
            base = commit(inputs.get("base"))
        elif inputs.get("base"):
            raise WorkflowError("bootstrap_does_not_accept_base")
    else:
        raise WorkflowError("unsupported_event")
    if git(root, "rev-parse", "HEAD") != head:
        raise WorkflowError("checkout_must_match_event_head")
    for revision in [head, *([base] if base else [])]:
        if git(root, "rev-parse", "--verify", revision + "^{commit}") != revision:
            raise WorkflowError("event_commit_unavailable")
    return {"mode": mode, "head": head, "base": base}


def plan_lanes(plan: dict) -> tuple[list[dict], list[str]]:
    from scripts.ci_plan import SCHEMA, digest

    if plan.get("schema_version") != SCHEMA or plan.get("plan_digest") != digest(
        {key: value for key, value in plan.items() if key != "plan_digest"}
    ):
        raise WorkflowError("invalid_plan_digest")
    lanes = plan.get("lanes")
    if plan.get("status") == "no_tests_required" and lanes == []:
        return [], []
    if plan.get("status") != "ready" or not isinstance(lanes, list) or not 1 <= len(lanes) <= 7:
        raise WorkflowError("reviewed_finite_plan_required")
    seen, capabilities = set(), set()
    for lane in lanes:
        name = lane.get("lane")
        required = lane.get("required_capabilities")
        if name not in LANES or name in seen or not isinstance(required, list):
            raise WorkflowError("invalid_or_duplicate_lane")
        if not all(isinstance(item, str) for item in required) or not set(required) <= CAPABILITIES:
            raise WorkflowError("unknown_runtime_capability")
        if (name in {"unit", "node"}) != (required == []):
            raise WorkflowError("lane_runtime_mismatch")
        if name == "node":
            selectors = lane.get("selectors")
            if (
                lane.get("protocol_version") != "docmind-ci-node-lane-v1"
                or lane.get("build") is not True
                or not isinstance(selectors, list)
                or not 1 <= len(selectors) <= 12
                or not all(
                    isinstance(item, str)
                    and re.fullmatch(
                        r"frontend/src/(?:[A-Za-z0-9_-]+/)*[A-Za-z0-9_-]+\.test\.ts", item
                    )
                    for item in selectors
                )
                or len(set(selectors)) != len(selectors)
                or lane.get("toolchain") != {"node": "24.16.0", "npm": "11.13.0"}
                or type(lane.get("max_tests")) is not int
                or not 1 <= lane["max_tests"] <= 256
                or not isinstance(lane.get("expected_nodes"), list)
                or len(lane["expected_nodes"]) != lane["max_tests"]
                or not all(
                    isinstance(lane.get(key), str) and re.fullmatch(r"[0-9a-f]{64}", lane[key])
                    for key in ("inputs_digest", "selection_digest")
                )
            ):
                raise WorkflowError("invalid_versioned_node_task")
        seen.add(name)
        capabilities.update(required)
    return lanes, sorted(capabilities)


def validate_node_receipt(
    receipt: dict, plan: dict, lane: dict, run_dir: Path | None = None
) -> dict:
    """Project fixed safe fields only, and never derive success from exit status alone."""

    def require(condition):
        if not condition:
            raise WorkflowError("node_receipt_contract_failed")

    def hash_value(value):
        return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value)

    require(isinstance(receipt, dict))
    require(receipt.get("schema_version") == "docmind-ci-node-run-v1")
    require(receipt.get("protocol_version") == lane["protocol_version"])
    require(receipt.get("lane") == "node" and receipt.get("status") == "passed")
    for key, expected in (
        ("plan_digest", plan["plan_digest"]),
        ("inputs_digest", lane["inputs_digest"]),
        ("selection_digest", lane["selection_digest"]),
        ("selectors", lane["selectors"]),
    ):
        require(receipt.get(key) == expected)
    require(receipt.get("violations") == [])
    stages = receipt.get("stages")
    expected_stages = {
        key: 0 for key in ("install", "typecheck", "typecheck_tests", "build", "test")
    }
    require(stages == expected_stages and all(type(v) is int for v in stages.values()))
    clean = receipt.get("cleanup")
    require(
        clean == {"status": "passed", "snapshot_removed": True, "temporary_files_removed": True}
    )
    if run_dir is not None:
        require(not run_dir.is_symlink())
        for name in ("source", "tmp", "home", "node-contract.json"):
            require(not (run_dir / name).exists() and not (run_dir / name).is_symlink())
    build = receipt.get("build", {})
    require(build.get("status") == "passed" and hash_value(build.get("manifest_sha256")))
    require(
        all(
            type(build.get(key)) is int and 0 < build[key] <= 50 * 1024 * 1024
            for key in ("total_bytes", "files_count")
        )
    )
    tools = receipt.get("toolchain", {})
    require(tools.get("versions") == lane["toolchain"])
    require(all(hash_value(tools.get(key)) for key in ("node_sha256", "npm_cli_sha256")))
    from scripts.ci_node import WORKSPACE_MARKER_CONTENT, WORKSPACE_MARKER_PATH

    workspace = {
        "path": WORKSPACE_MARKER_PATH,
        "sha256": hashlib.sha256(WORKSPACE_MARKER_CONTENT).hexdigest(),
        "derivation": "fixed_controller_workspace_boundary_v1",
    }
    require(receipt.get("derived_build_workspace") == workspace)
    identity = receipt.get("identity", {})
    location = "cloud" if os.environ.get("GITHUB_ACTIONS") == "true" else "local"
    require(identity.get("execution_location") == location)
    patterns = {
        "GITHUB_ACTIONS": r"true|false",
        "GITHUB_RUN_ID": r"[1-9][0-9]{0,23}",
        "GITHUB_RUN_ATTEMPT": r"[1-9][0-9]{0,8}",
        "GITHUB_JOB": r"[A-Za-z0-9_-]{1,100}",
        "GITHUB_SHA": r"[0-9a-f]{40}",
        "GITHUB_REPOSITORY": r"[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}",
    }
    safe_identity = {"execution_location": location}
    for key, pattern in patterns.items():
        value = identity.get(key)
        require(value == os.environ.get(key))
        require(value is None or isinstance(value, str) and re.fullmatch(pattern, value))
        if location == "cloud":
            require(value is not None)
        safe_identity[key] = value
    boundary = {
        "node_permission_model": True,
        "js_network_guard": "deny_all",
        "js_child_process_permission": False,
        "test_isolation": "none",
        "installation": "official_registry_lock_integrity_no_lifecycle",
        "native_compiler_and_build_addons": "trusted_locked_native_code",
        "os_network_sandbox": False,
        "python_socket_guard_used": False,
    }
    require(receipt.get("boundary") == boundary)
    result = receipt.get("result", {})
    require(result.get("schema_version") == "docmind-ci-node-results-v1")
    require(result.get("status") == "passed" and result.get("violations") == [])
    expected_nodes = lane["expected_nodes"]
    require(type(result.get("collected")) is int and result["collected"] == len(expected_nodes) > 0)
    require(type(result.get("passed")) is int and result["passed"] == result["collected"])
    require(type(result.get("failed")) is int and result["failed"] == 0)
    require(result.get("failure_type_counts") == {})
    require(all(type(result.get(key)) is int and result[key] == 0 for key in ("skipped", "todo")))
    rows = result.get("nodes")
    require(isinstance(rows, list) and len(rows) == len(expected_nodes))
    require(all(isinstance(row, dict) for row in rows))
    indexed = {(row.get("file"), row.get("name_sha256")): row for row in rows}
    require(len(indexed) == len(rows))
    projected = []
    for expected in expected_nodes:
        row = indexed.get((expected["file"], expected["name_sha256"]))
        require(isinstance(row, dict))
        require(
            row.get("status") == "passed"
            and row.get("skip") is False
            and row.get("todo") is False
            and row.get("failure_type") is None
        )
        projected.append(
            {**expected, "status": "passed", "skip": False, "todo": False, "failure_type": None}
        )
    safe = {
        key: receipt[key]
        for key in (
            "schema_version",
            "protocol_version",
            "lane",
            "status",
            "plan_digest",
            "inputs_digest",
            "selection_digest",
            "selectors",
        )
    }
    safe.update(
        {
            "identity": safe_identity,
            "boundary": boundary,
            "cleanup": clean,
            "build": {
                key: build[key]
                for key in ("status", "manifest_sha256", "total_bytes", "files_count")
            },
            "toolchain": {key: tools[key] for key in ("versions", "node_sha256", "npm_cli_sha256")},
            "derived_build_workspace": workspace,
            "stages": expected_stages,
            "violations": [],
            "result": {
                "schema_version": "docmind-ci-node-results-v1",
                "status": "passed",
                "nodes": projected,
                "collected": len(projected),
                "passed": len(projected),
                "failed": 0,
                "failure_type_counts": {},
                "skipped": 0,
                "todo": 0,
                "violations": [],
            },
        }
    )
    return safe


def audit_head_tree(root: Path, head: str, manifest: dict) -> dict:
    """Bind the complete current Git tree to audited, regular worktree files.

    This checks this head only. The candidate audit alone never approves ignored
    tracked files, Git history or an arbitrary local index for publication.
    """
    from scripts.audit_repository import MAX_FILE_BYTES, MAX_FILES, _is_link

    report = {
        "schema_version": "docmind-ci-head-tree-v1",
        "status": "failed",
        "head": commit(head),
        "tracked_files": 0,
        "audited_files": 0,
        "findings": [],
    }

    def reject(path: str, code: str) -> None:
        report["findings"].append({"path": path, "typecode": code})

    try:
        raw = git(root, "ls-tree", "-r", "-z", "--full-tree", head)
        if len(raw.encode()) > 2 * 1024 * 1024:
            raise WorkflowError("head_tree_size_limit")
        records = [record for record in raw.split("\0") if record]
        entries = manifest["files"]
        if len(records) > MAX_FILES or len(entries) > MAX_FILES:
            raise WorkflowError("head_tree_file_limit")
        audited = {entry["path"]: entry for entry in entries}
        if len(audited) != len(entries):
            raise WorkflowError("duplicate_audit_manifest_path")
        report["tracked_files"], report["audited_files"] = len(records), len(audited)
        tracked = {}
        for record in records:
            metadata, relative = record.split("\t", 1)
            mode, kind, oid = metadata.split()
            pure = PurePosixPath(relative)
            if (
                pure.is_absolute()
                or ".." in pure.parts
                or "\\" in relative
                or pure.as_posix() != relative
                or any(ord(character) < 32 for character in relative)
            ):
                reject("<invalid-path>", "invalid_tracked_relative_path")
                continue
            if relative in tracked:
                reject(relative, "duplicate_tracked_path")
            tracked[relative] = (mode, kind, oid)
            if kind != "blob" or mode not in {"100644", "100755"}:
                reject(relative, "non_regular_git_tree_entry")
            if not re.fullmatch(r"[0-9a-f]{40}", oid):
                reject(relative, "invalid_blob_identity")
        for relative in sorted(tracked.keys() - audited.keys()):
            reject(relative, "tracked_path_excluded_or_unknown")
        for relative in sorted(audited.keys() - tracked.keys()):
            reject(relative, "audited_path_not_in_head")
        for relative in sorted(tracked.keys() & audited.keys()):
            mode, kind, oid = tracked[relative]
            if kind != "blob" or mode not in {"100644", "100755"}:
                continue
            entry, source = audited[relative], root / relative
            try:
                current = root
                for part in PurePosixPath(relative).parts:
                    current = current / part
                    if _is_link(current.lstat()):
                        raise WorkflowError("non_regular_worktree_entry")
                info = source.lstat()
                if (
                    not stat.S_ISREG(info.st_mode)
                    or info.st_size > MAX_FILE_BYTES
                    or info.st_size != entry["size_bytes"]
                    or entry["mode"] != mode
                    or ("100755" if info.st_mode & 0o111 else "100644") != mode
                ):
                    raise WorkflowError("worktree_metadata_mismatch")
                with source.open("rb") as stream:
                    content = stream.read(MAX_FILE_BYTES + 1)
                    after = os.fstat(stream.fileno())
                if len(content) != info.st_size or (
                    info.st_size,
                    info.st_mtime_ns,
                    info.st_ino,
                ) != (after.st_size, after.st_mtime_ns, after.st_ino):
                    raise WorkflowError("worktree_changed_during_inspection")
                blob = hashlib.sha1(
                    b"blob " + str(len(content)).encode() + b"\0" + content
                ).hexdigest()
                if blob != oid or hashlib.sha256(content).hexdigest() != entry["sha256"]:
                    raise WorkflowError("worktree_content_mismatch")
            except Exception:
                reject(relative, "missing_or_changed_non_regular_worktree_file")
        if not report["findings"]:
            report["status"] = "passed"
    except Exception:
        reject(".", "head_tree_inspection_failed")
    save(output_root(root) / "head-tree-audit.json", report)
    if report["status"] != "passed":
        raise WorkflowError("complete_head_tree_audit_failed")
    return report


def run_static_checks(root: Path, plan: dict) -> dict:
    """Check only the selected Python files; never persist Ruff messages/source."""
    from scripts.ci_run import safe_source

    report = {
        "schema_version": "docmind-ci-static-v1",
        "status": "failed",
        "requested_files": [],
        "checks_passed": 0,
        "findings": [],
        "lint_passed": False,
        "format_passed": False,
    }
    destination = output_root(root) / "static-checks.json"
    try:
        requested = (
            BOOTSTRAP_STATIC_FILES
            if plan.get("mode") == "bootstrap"
            else plan.get("changed_paths", [])
        )
        if not isinstance(requested, list) or len(requested) > 10000:
            raise WorkflowError("static_file_selection_limit")
        files = []
        for relative in requested:
            if not isinstance(relative, str):
                raise WorkflowError("invalid_static_relative_path")
            pure = PurePosixPath(relative)
            if (
                pure.is_absolute()
                or ".." in pure.parts
                or "\\" in relative
                or any(character in relative for character in "\r\n\0")
                or pure.as_posix() != relative
            ):
                raise WorkflowError("invalid_static_relative_path")
            if pure.suffix != ".py":
                continue
            source = root / relative
            if source.is_symlink():
                raise WorkflowError("static_source_symlink")
            if not source.exists() and plan.get("mode") != "bootstrap":
                continue
            safe_source(root, relative)
            files.append(relative)
        files = sorted(set(files))
        report["requested_files"] = files
        if not files:
            report["status"] = "not_required"
            save(destination, report)
            return report
        lint = subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "check",
                "--no-cache",
                "--output-format",
                "json",
                "--",
                *files,
            ],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if len(lint.stdout) > 1024 * 1024 or len(lint.stderr) > 1024 * 1024:
            raise WorkflowError("static_output_size_limit")
        findings = json.loads(lint.stdout)
        if not isinstance(findings, list) or len(findings) > 10000:
            raise WorkflowError("static_findings_limit")
        for finding in findings:
            code, filename = finding.get("code"), finding.get("filename")
            location = finding.get("location", {})
            line, column = location.get("row"), location.get("column")
            if (
                not isinstance(code, str)
                or not re.fullmatch(r"[A-Z][A-Z0-9]{0,15}", code)
                or not isinstance(filename, str)
                or type(line) is not int
                or not 1 <= line <= 10000000
                or type(column) is not int
                or not 1 <= column <= 10000000
            ):
                raise WorkflowError("invalid_static_diagnostic")
            path = Path(filename)
            path = path if path.is_absolute() else root / path
            relative = path.resolve().relative_to(root.resolve()).as_posix()
            if relative not in files:
                raise WorkflowError("unrequested_static_diagnostic")
            report["findings"].append({"code": code, "file": relative, "line": line, "col": column})
        report["lint_passed"] = lint.returncode == 0 and not findings
        formatting = subprocess.run(
            [sys.executable, "-m", "ruff", "format", "--check", "--no-cache", "--", *files],
            cwd=root,
            capture_output=True,
            timeout=60,
            check=False,
        )
        if len(formatting.stdout) > 1024 * 1024 or len(formatting.stderr) > 1024 * 1024:
            raise WorkflowError("static_output_size_limit")
        report["format_passed"] = formatting.returncode == 0
        report["checks_passed"] = int(report["lint_passed"]) + int(report["format_passed"])
        report["status"] = "passed" if report["checks_passed"] == 2 else "failed"
    except Exception:
        report["status"] = "failed"
    save(destination, report)
    if report["status"] == "failed":
        raise WorkflowError("selected_python_static_checks_failed")
    return report


def execute(event: dict, event_name: str, github_sha: str, root: Path = ROOT) -> dict:
    from scripts import ci_environment, ci_run
    from scripts.audit_repository import audit_repository

    output = output_root(root)
    state = {"schema_version": "docmind-ci-workflow-v1", "status": "running", "completed": []}
    if (output / "state.json").exists():
        raise WorkflowError("fresh_workflow_directory_required")
    save(output / "state.json", state)
    try:
        selection = event_plan(event, event_name, github_sha, root)
        save(output / "selection.json", selection)
        report, manifest = audit_repository(root)
        save(output / "audit.json", report)
        save(output / "source-manifest.json", manifest)
        if report.get("status") != "ready_for_review":
            raise WorkflowError("repository_audit_blocked")
        audit_head_tree(root, selection["head"], manifest)
        command = [
            sys.executable,
            "-m",
            "scripts.ci_plan",
            "--root",
            str(root),
            "--mode",
            selection["mode"],
            "--head",
            selection["head"],
            "--output",
            str(output / "plan.json"),
        ]
        if selection["base"]:
            command.extend(["--base", selection["base"]])
        result = subprocess.run(
            command,
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=120,
            check=False,
        )
        plan = read(output / "plan.json")
        if selection["mode"] == "affected" and plan.get("status") == "manual_plan_required":
            # Inspect the committed head, not a dirty/untracked local override. The
            # planner alone validates the reviewed base/content/capability binding.
            reviewed_path = "deploy/ci/required-plan.json"
            git(root, "cat-file", "-e", selection["head"] + ":" + reviewed_path)
            result = subprocess.run(
                [*command, "--required-plan", reviewed_path],
                cwd=root,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=120,
                check=False,
            )
            plan = read(output / "plan.json")
        if result.returncode:
            raise WorkflowError("planner_requires_reviewed_plan")
        lanes, capabilities = plan_lanes(plan)
        run_static_checks(root, plan)
        state.update(
            {"planned": [lane["lane"] for lane in lanes], "plan_digest": plan["plan_digest"]}
        )
        if capabilities:
            # Save deterministic cleanup identity BEFORE starting any dependency.
            run_id = uuid4().hex
            env_path = root / "data/lesson26" / ("env-" + run_id) / "ci.env"
            state["environment"] = str(env_path)
            save(output / "state.json", state)
            owner = ci_environment.prepare(run_id, root=root, capabilities=capabilities)
            if Path(owner["env_file"]).resolve() != env_path.resolve():
                raise WorkflowError("runtime_owner_path_mismatch")
            state["runtime_start_attempted"] = True
            save(output / "state.json", state)
            ci_environment.up(env_path)
            ci_environment.readiness(env_path, timeout=180)
        save(output / "state.json", state)
        for lane in lanes:
            name = lane["lane"]
            if name == "node":
                from scripts import ci_node

                state["node_output_dir"] = str(output / "lanes" / name)
                state["node_start_attempted"] = True
                save(output / "state.json", state)
                receipt = ci_node.run_lane(
                    output / "plan.json",
                    name,
                    output / "source-manifest.json",
                    output / "lanes" / name,
                    root=root,
                )
                validate_node_receipt(receipt, plan, lane)
            else:
                receipt = ci_run.run_lane(
                    output / "plan.json",
                    name,
                    output / "source-manifest.json",
                    output / "lanes" / name,
                    Path(state["environment"]) if lane["required_capabilities"] else None,
                    root=root,
                )
            if receipt.get("lane") != name or receipt.get("plan_digest") != plan["plan_digest"]:
                raise WorkflowError("receipt_identity_mismatch")
            if receipt.get("status") != "passed":
                raise WorkflowError("required_lane_failed")
            state["completed"].append(name)
            save(output / "state.json", state)
        state["status"] = "no_tests_required" if not lanes else "passed"
    except Exception:
        state["status"] = "failed"
        save(output / "state.json", state)
        raise WorkflowError("bounded_ci_execution_failed") from None
    save(output / "state.json", state)
    return state


def cleanup(root: Path = ROOT) -> dict:
    from scripts.ci_environment import down, load_owned

    output = output_root(root)
    state_path = output / "state.json"
    state = read(state_path) if state_path.exists() else {"status": "not_started"}
    result = {"status": "not_required"}
    try:
        if state.get("node_start_attempted"):
            from scripts.ci_node import cleanup_runs

            node_output = output / "lanes" / "node"
            if state.get("node_output_dir") != str(node_output):
                raise WorkflowError("node_cleanup_path_not_owned")
            node_cleanup = cleanup_runs(node_output, root=root)
            if node_cleanup.get("status") != "passed":
                raise WorkflowError("node_cleanup_failed")
            result.update(status="passed", node=node_cleanup)
        if state.get("environment"):
            env_path = Path(state["environment"]).resolve()
            owner_root = (root / "data/lesson26").resolve()
            if not env_path.is_relative_to(owner_root) or env_path.name != "ci.env":
                raise WorkflowError("cleanup_path_not_owned")
            if env_path.exists() and (env_path.parent / "owner.json").exists():
                owner, _ = load_owned(env_path)
                if Path(owner["root"]).resolve() != root.resolve():
                    raise WorkflowError("cleanup_root_mismatch")
                down(env_path)
                result["status"] = "passed"
            else:
                if state.get("runtime_start_attempted"):
                    raise WorkflowError("runtime_owner_missing_after_start_attempt")
                # prepare did not finish: up was never called and no resources were started.
                result["status"] = "preparation_incomplete_no_runtime_started"
    except Exception:
        result["status"] = "failed"
    save(output / "cleanup.json", result)
    if result["status"] == "failed":
        raise WorkflowError("owned_runtime_cleanup_failed")
    return result


def artifacts(root: Path = ROOT) -> dict:
    """Publish only explicit safe outputs; source, owner and env files never glob in."""
    output = output_root(root)
    destination = output / "artifacts"
    destination.mkdir(parents=True, exist_ok=False)
    state = read(output / "state.json") if (output / "state.json").exists() else {}
    final = {
        "status": "failed",
        "planned": state.get("planned", []),
        "completed": state.get("completed", []),
    }
    try:
        # Preserve audit/cleanup evidence even when planning or execution failed.
        report = read(output / "audit.json")
        save(
            destination / "audit.json",
            {
                "status": report.get("status"),
                "counts": report.get("counts"),
                "manifest_sha256": report.get("manifest_sha256"),
                "scope": "allowlisted_worktree_candidates_only",
            },
        )
        tree = read(output / "head-tree-audit.json")
        save(destination / "head-tree-audit.json", tree)
        clean = read(output / "cleanup.json")
        save(destination / "cleanup.json", clean)
        static = read(output / "static-checks.json")
        save(destination / "static-checks.json", static)
        plan = read(output / "plan.json")
        save(destination / "plan.json", plan)
        lanes, _ = plan_lanes(plan)
        passed = []
        for lane in lanes:
            name = lane["lane"]
            receipts = list((output / "lanes" / name).glob("run-*/receipt.json"))
            if len(receipts) != 1:
                raise WorkflowError("missing_or_duplicate_execution_receipt")
            receipt = read(receipts[0])
            if receipt.get("lane") != name or receipt.get("plan_digest") != plan["plan_digest"]:
                raise WorkflowError("receipt_plan_mismatch")
            if name == "node":
                from scripts.ci_node import build_manifest, validate_node_lane, validate_results

                validate_node_lane(plan, name, root)
                run_dir = receipts[0].parent
                observed_result = validate_results(read(run_dir / "node-results.json"), lane)
                # Keep bounded failure categories available even when the required
                # receipt/build/cleanup contract subsequently rejects success.
                save(
                    destination / "node-counts.json",
                    {
                        key: observed_result[key]
                        for key in (
                            "status",
                            "collected",
                            "passed",
                            "failed",
                            "failure_type_counts",
                        )
                    },
                )
                node = validate_node_receipt(receipt, plan, lane, run_dir)
                actual_build = build_manifest(
                    run_dir / "build",
                    public_config_sha256=lane.get("expected_files_sha256", {}).get(
                        "frontend/public/workspace-config.json"
                    ),
                )
                if (
                    read(run_dir / "build-manifest.json") != actual_build
                    or any(
                        node["build"][key] != actual_build[key]
                        for key in ("manifest_sha256", "total_bytes")
                    )
                    or node["build"]["files_count"] != len(actual_build["files"])
                ):
                    raise WorkflowError("node_build_evidence_changed")
                if observed_result != receipt["result"]:
                    raise WorkflowError("node_test_evidence_changed")
                save(destination / "node-receipt.json", node)
                suite = ET.Element("testsuite", name="node", tests=str(node["result"]["collected"]))
                for row in node["result"]["nodes"]:
                    ET.SubElement(suite, "testcase", name=row["name_sha256"], classname=row["file"])
                ET.ElementTree(suite).write(
                    destination / "node-junit.xml", encoding="utf-8", xml_declaration=True
                )
                save(
                    destination / "node-counts.json",
                    {
                        key: node["result"][key]
                        for key in (
                            "status",
                            "collected",
                            "passed",
                            "failed",
                            "failure_type_counts",
                        )
                    },
                )
                passed.append(name)
                continue
            # ci_run/ci_pytest deliberately emit identities/counts only, never test streams.
            save(destination / (name + "-receipt.json"), receipt)
            result = receipt.get("result", {})
            rows = result.get("nodes", [])
            suite = ET.Element("testsuite", name=name, tests=str(len(rows)))
            for row in rows:
                case = ET.SubElement(suite, "testcase", name=row["nodeid"])
                if row.get("status") != "passed":
                    ET.SubElement(case, "failure", message="Required CI node did not pass")
            if receipt.get("status") != "passed":
                ET.SubElement(suite, "error", message="CI execution contract failed")
            ET.ElementTree(suite).write(
                destination / (name + "-junit.xml"), encoding="utf-8", xml_declaration=True
            )
            save(
                destination / (name + "-counts.json"),
                {
                    key: result.get(key)
                    for key in ("status", "collected", "passed", "denied_connections")
                },
            )
            if receipt.get("status") == "passed":
                passed.append(name)
        expected_status = "passed" if lanes else "no_tests_required"
        if (
            state.get("status") == expected_status
            and report.get("status") == "ready_for_review"
            and tree.get("status") == "passed"
            and static.get("status") in {"passed", "not_required"}
            and state.get("planned") == passed == state.get("completed")
            and clean.get("status") in {"passed", "not_required"}
        ):
            final["status"] = expected_status
    except Exception:
        final["status"] = "failed"
    save(destination / "summary.json", final)
    if final["status"] == "failed":
        raise WorkflowError("ci_tail_evidence_incomplete_or_failed")
    return final


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["execute", "cleanup", "artifacts"])
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        if args.command == "execute":
            result = execute(
                read(Path(os.environ["GITHUB_EVENT_PATH"])),
                os.environ["GITHUB_EVENT_NAME"],
                os.environ["GITHUB_SHA"],
                args.root.resolve(),
            )
        else:
            result = {"cleanup": cleanup, "artifacts": artifacts}[args.command](args.root.resolve())
        print(json.dumps({"status": result["status"]}))
        return 0
    except Exception:
        print('{"status":"failed","reason":"ci_controller_failed_see_safe_artifacts"}')
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
