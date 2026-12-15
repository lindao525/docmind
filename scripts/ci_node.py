"""Bounded Node CI controller; audited inputs, fixed tools, secret-free receipts.

Node permissions and the imported JS API guard constrain the JS test process.
They are not an OS network sandbox. The reviewed native TypeScript compiler and
Vite native addons remain trusted code; their boundary is stated in receipts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from uuid import uuid4

from scripts.ci_run import clean_environment, digest_file

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = "docmind-ci-node-lane-v1"
CONTRACT_PATH = "deploy/ci/node-task-contract.json"
REPORTER_PATH = "frontend/scripts/ci-test-reporter.mjs"
SELECTORS = [f"frontend/src/lib/{name}.test.ts" for name in ("auth", "api", "sse")]
PENDING_SELECTOR = "frontend/src/lib/runtime-config.test.ts"
WORKSPACE_MARKER_PATH = "pnpm-workspace.yaml"
WORKSPACE_MARKER_CONTENT = b"packages:\n  - 'frontend'\n"
TOOLS = {"node": "24.16.0", "npm": "11.13.0"}
CONTROLLERS = {
    "scripts/ci_node.py",
    "scripts/ci_run.py",
    "scripts/audit_repository.py",
    CONTRACT_PATH,
    REPORTER_PATH,
}
DENIED_PARTS = {"data", ".git", "node_modules", ".venv", "secrets", "credentials"}


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def source_path(root: Path, relative: str) -> Path:
    parts = PurePosixPath(relative)
    if (
        not relative
        or parts.is_absolute()
        or ".." in parts.parts
        or "\\" in relative
        or ":" in relative
        or any(p in DENIED_PARTS or p.startswith(".env") for p in parts.parts)
    ):
        raise ValueError("unsafe_node_source_path")
    path = root / relative
    for item in [root, *[root.joinpath(*parts.parts[:i]) for i in range(1, len(parts.parts) + 1)]]:
        info = item.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
            raise ValueError("node_source_link_or_reparse_point")
    if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("unavailable_node_source")
    return path


def input_paths(files: dict[str, bytes]) -> list[str]:
    paths = sorted(
        CONTROLLERS
        | {
            path
            for path in files
            if path.startswith("frontend/")
            and not any(
                p in DENIED_PARTS or p.startswith(".env") for p in PurePosixPath(path).parts
            )
        }
    )
    if not set(paths) <= files.keys():
        raise ValueError("missing_node_controller_input")
    return paths


def build_node_lane(files: dict[str, bytes], selectors: list[str] | None = None) -> dict:
    """Select whole reviewed files; None explicitly requests the approved bootstrap set.

    File subsets preserve all approved cases in each selected file. They never use
    name patterns, which would silently turn unselected cases into skipped tests.
    A future runtime-config file is eligible only after its hashes and exact case
    identities have entered the reviewed contract; its mere presence is insufficient.
    """
    contract = json.loads(files[CONTRACT_PATH])
    approved = contract.get("selectors")
    total = contract.get("max_tests")
    if (
        contract.get("protocol_version") != PROTOCOL
        or contract.get("toolchain") != TOOLS
        or approved not in (SELECTORS, [*SELECTORS, PENDING_SELECTOR])
        or type(total) is not int
        or not 1 <= total <= 64
        or not contract.get("review_note")
    ):
        raise ValueError("unreviewed_node_task_contract")
    nodes = contract.get("expected_nodes", [])
    if len(nodes) != total or len({canonical(n) for n in nodes}) != total:
        raise ValueError("node_contract_requires_distinct_reviewed_cases")
    discovered = []
    for path in approved:
        if hashlib.sha256(files[path]).hexdigest() != contract["test_files_sha256"].get(path):
            raise ValueError("node_test_source_review_changed")
        # The reviewed files deliberately use literal top-level test names. Dynamic,
        # nested and parameterized discovery requires a new reviewed protocol.
        names = re.findall(r"^test\('([^'\r\n]+)',", files[path].decode(), re.MULTILINE)
        if not names:
            raise ValueError("node_reviewed_file_has_zero_cases")
        discovered.extend(
            {"file": path, "name_sha256": hashlib.sha256(n.encode()).hexdigest()} for n in names
        )
    if nodes != discovered:
        raise ValueError("node_case_identity_review_changed")
    requested = approved if selectors is None else selectors
    if (
        not isinstance(requested, list)
        or not requested
        or not all(isinstance(path, str) and path in approved for path in requested)
        or len(set(requested)) != len(requested)
    ):
        raise ValueError("node_selectors_require_nonempty_reviewed_file_subset")
    selected = [path for path in approved if path in requested]
    selected_nodes = [node for node in nodes if node["file"] in selected]
    hashes = {path: hashlib.sha256(files[path]).hexdigest() for path in input_paths(files)}
    lane = {
        "lane": "node",
        "protocol_version": PROTOCOL,
        "build": True,
        "selectors": selected,
        "expected_nodes": selected_nodes,
        "max_tests": len(selected_nodes),
        "required_capabilities": [],
        "toolchain": TOOLS.copy(),
        "expected_files_sha256": hashes,
        "inputs_digest": digest(hashes),
        "selection_digest": digest({"selectors": selected, "expected_nodes": selected_nodes}),
    }
    return lane


def validate_node_lane(plan: dict, lane_name: str, root: Path) -> dict:
    if plan.get("status") != "ready" or plan.get("plan_digest") != digest(
        {k: v for k, v in plan.items() if k != "plan_digest"}
    ):
        raise ValueError("node_plan_not_ready_or_changed")
    lanes = [lane for lane in plan.get("lanes", []) if lane.get("lane") == lane_name]
    if lane_name != "node" or len(lanes) != 1:
        raise ValueError("node_lane_must_appear_once")
    lane = lanes[0]
    hashes = lane.get("expected_files_sha256")
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("node_plan_requires_hashes")
    files = {path: source_path(root, path).read_bytes() for path in hashes}
    expected = build_node_lane(files, selectors=lane.get("selectors", []))
    for key, value in expected.items():
        if lane.get(key) != value:
            raise ValueError("node_plan_contract_mismatch")
    # Detect new frontend inputs as well as edits/deletions; exclude runtime paths
    # without traversing them, and reject links rather than following them.
    current = set()
    for parent, directories, names in os.walk(root / "frontend", followlinks=False):
        for name in list(directories):
            if name in DENIED_PARTS or name.startswith(".env"):
                directories.remove(name)
                continue
            item = Path(parent) / name
            if item.is_symlink() or getattr(item.lstat(), "st_file_attributes", 0) & 0x400:
                raise ValueError("node_source_link_or_reparse_point")
        for name in names:
            relative = (Path(parent) / name).relative_to(root).as_posix()
            if name.startswith(".env"):
                continue
            source_path(root, relative)
            current.add(relative)
    if current != {p for p in hashes if p.startswith("frontend/")}:
        raise ValueError("node_frontend_input_set_changed")
    return lane


def validate_lock(content: bytes, package: bytes) -> None:
    lock, project = json.loads(content), json.loads(package)
    if lock.get("lockfileVersion") != 3 or not isinstance(lock.get("packages"), dict):
        raise ValueError("node_lock_version_required")
    for group in ("dependencies", "devDependencies"):
        for version in project.get(group, {}).values():
            if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", version):
                raise ValueError("node_direct_dependency_not_exact")
        if lock["packages"].get("", {}).get(group, {}) != project.get(group, {}):
            raise ValueError("node_package_and_lock_disagree")
    for path, entry in lock["packages"].items():
        if not path:
            continue
        url = urlsplit(entry.get("resolved", ""))
        if (
            not path.startswith("node_modules/")
            or ".." in PurePosixPath(path).parts
            or entry.get("link")
            or url.scheme != "https"
            or url.hostname != "registry.npmjs.org"
            or url.username
            or url.password
            or url.port is not None
            or url.query
            or url.fragment
            or not re.fullmatch(r"sha512-[A-Za-z0-9+/]{86}==", entry.get("integrity", ""))
        ):
            raise ValueError("node_lock_requires_official_registry_and_integrity")


def snapshot_source(root: Path, manifest: dict, destination: Path) -> None:
    from scripts.audit_repository import audit_repository, compare_manifests

    report, current = audit_repository(root)
    if report.get("status") != "ready_for_review" or compare_manifests(manifest, current):
        raise ValueError("node_publication_audit_changed")
    destination.mkdir(parents=True, exist_ok=False)
    for entry in manifest["files"]:
        relative = entry["path"]
        if any(p.startswith(".env") for p in PurePosixPath(relative).parts):
            continue
        source = source_path(root, relative)
        if digest_file(source) != entry["sha256"] or source.stat().st_size != entry["size_bytes"]:
            raise ValueError("node_source_changed_before_copy")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if digest_file(target) != entry["sha256"] or digest_file(source) != entry["sha256"]:
            raise ValueError("node_source_changed_during_copy")


def run_fixed(command: list[str], *, cwd: Path, env: dict, timeout: int) -> int:
    """Never invoke a shell or persist child stdout/stderr/exception text."""
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            timeout=timeout,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
    except subprocess.TimeoutExpired:
        return 124


def toolchain(env: dict) -> tuple[Path, Path, dict]:
    node_found = shutil.which("node", path=env.get("PATH"))
    if not node_found:
        raise ValueError("node_toolchain_missing")
    node = Path(node_found).resolve(strict=True)
    candidates = [
        node.parent / "node_modules/npm/bin/npm-cli.js",
        node.parent.parent / "lib/node_modules/npm/bin/npm-cli.js",
    ]
    npm = next((path for path in candidates if path.is_file()), None)
    if npm is None:
        raise ValueError("npm_fixed_entry_missing")
    for command, expected in (
        ([str(node), "--version"], "v" + TOOLS["node"]),
        ([str(node), str(npm), "--version"], TOOLS["npm"]),
    ):
        result = subprocess.run(command, env=env, capture_output=True, timeout=15, check=False)
        if result.returncode or result.stdout.decode().strip() != expected:
            raise ValueError("node_toolchain_version_mismatch")
    return (
        node,
        npm,
        {
            "versions": TOOLS.copy(),
            "node_sha256": digest_file(node),
            "npm_cli_sha256": digest_file(npm),
        },
    )


def execution_identity(env: dict) -> dict:
    patterns = {
        "GITHUB_ACTIONS": r"true|false",
        "GITHUB_RUN_ID": r"[0-9]{1,24}",
        "GITHUB_RUN_ATTEMPT": r"[0-9]{1,8}",
        "GITHUB_JOB": r"[A-Za-z0-9_-]{1,100}",
        "GITHUB_SHA": r"[a-fA-F0-9]{40}",
        "GITHUB_REPOSITORY": r"[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}",
    }
    identity = {}
    for name, pattern in patterns.items():
        value = env.get(name)
        if value is not None and not re.fullmatch(pattern, value):
            raise ValueError("node_execution_identity_invalid")
        identity[name] = value
    if env.get("GITHUB_ACTIONS") == "true" and any(v is None for v in identity.values()):
        raise ValueError("node_cloud_identity_incomplete")
    identity["execution_location"] = "cloud" if env.get("GITHUB_ACTIONS") == "true" else "local"
    return identity


def validate_results(result: dict, lane: dict) -> dict:
    """Allowlist reporter output; never pass arbitrary event/error data through."""
    rows = result.get("nodes", [])
    expected = {(n["file"], n["name_sha256"]) for n in lane["expected_nodes"]}
    identities = [(r.get("file"), r.get("name_sha256")) for r in rows]
    if (
        result.get("schema_version") != "docmind-ci-node-results-v1"
        or len(rows) != lane["max_tests"]
        or len(set(identities)) != len(rows)
        or set(identities) != expected
    ):
        raise ValueError("node_receipt_case_set_mismatch")
    safe_rows = []
    for row in rows:
        if type(row.get("skip")) is not bool or type(row.get("todo")) is not bool:
            raise ValueError("node_receipt_boolean_required")
        failure = row.get("failure_type")
        if failure is not None and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,63}", failure):
            failure = "Error"
        safe_rows.append(
            {
                "file": row["file"],
                "name_sha256": row["name_sha256"],
                "status": "passed" if row.get("status") == "passed" else "failed",
                "skip": row.get("skip") is True,
                "todo": row.get("todo") is True,
                "failure_type": failure,
            }
        )
    violations = []
    if any(r["status"] != "passed" or r["skip"] or r["todo"] for r in safe_rows):
        violations.append("node_required_case_not_passed")
    for name in ("denied_network", "denied_subprocess", "unplanned_events"):
        if type(result.get(name)) is not int or result[name] != 0:
            violations.append(name)
    if result.get("status") != "passed":
        violations.append("node_reporter_failed")
    failure_types = {}
    for row in safe_rows:
        if row["failure_type"] is not None:
            name = row["failure_type"]
            failure_types[name] = failure_types.get(name, 0) + 1
    return {
        "schema_version": "docmind-ci-node-results-v1",
        "nodes": safe_rows,
        "collected": len(safe_rows),
        "passed": sum(r["status"] == "passed" for r in safe_rows),
        "failed": sum(r["status"] != "passed" for r in safe_rows),
        "skipped": sum(r["skip"] for r in safe_rows),
        "todo": sum(r["todo"] for r in safe_rows),
        "failure_type_counts": failure_types,
        "violations": violations,
        "status": "failed" if violations else "passed",
    }


def prepare_build_workspace(snapshot: Path) -> dict:
    """Stop Vite's workspace discovery inside the audited snapshot boundary.

    Vite searches ancestor marker filenames even during a build. The fixed,
    controller-derived marker prevents any need to read ancestor directories.
    Exclusive creation rejects an existing file or link rather than replacing it.
    """
    marker = snapshot / WORKSPACE_MARKER_PATH
    with marker.open("xb") as stream:
        stream.write(WORKSPACE_MARKER_CONTENT)
    return {
        "path": WORKSPACE_MARKER_PATH,
        "sha256": hashlib.sha256(WORKSPACE_MARKER_CONTENT).hexdigest(),
        "derivation": "fixed_controller_workspace_boundary_v1",
    }


def build_manifest(directory: Path, *, public_config_sha256: str | None = None) -> dict:
    files = []
    literals = (
        b"access-secret",
        b"refresh-secret",
        b"id-secret",
        b"provider secret",
        b"ci-dummy-key",
        b"ci-sentinel",
        b"BEGIN PRIVATE KEY",
        b"Bearer test-token",
    )
    total = 0
    for parent, directories, names in os.walk(directory, followlinks=False):
        for name in [*directories, *names]:
            path = Path(parent) / name
            info = path.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("node_build_link_forbidden")
        for name in names:
            path = Path(parent) / name
            relative = path.relative_to(directory).as_posix()
            public_config = relative == "workspace-config.json"
            if not re.fullmatch(r"[A-Za-z0-9_./-]+", relative) or (
                not public_config
                and path.suffix
                not in {
                    ".html",
                    ".js",
                    ".css",
                    ".svg",
                    ".png",
                    ".ico",
                    ".woff2",
                }
            ):
                raise ValueError("node_unexpected_build_artifact")
            content = path.read_bytes()
            if public_config:
                if (
                    public_config_sha256 is None
                    or hashlib.sha256(content).hexdigest() != public_config_sha256
                    or len(content) > 4096
                ):
                    raise ValueError("node_public_config_not_bound_to_audited_source")
                value = json.loads(content)
                if (
                    not isinstance(value, dict)
                    or set(value)
                    != {"environment", "public_origin", "oidc_authority", "oidc_client_id"}
                    or not all(isinstance(v, str) for v in value.values())
                    or value["environment"] not in {"development", "lab", "production"}
                ):
                    raise ValueError("node_public_config_fields_not_allowed")
            total += len(content)
            if len(files) >= 128 or total > 20_000_000 or any(s in content for s in literals):
                raise ValueError("node_build_budget_or_secret_literal")
            files.append(
                {
                    "path": relative,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size_bytes": len(content),
                }
            )
    if not any(f["path"] == "index.html" for f in files) or not any(
        f["path"].endswith(".js") for f in files
    ):
        raise ValueError("node_build_missing_entry_or_javascript")
    files.sort(key=lambda f: f["path"])
    return {
        "schema_version": "docmind-ci-node-build-v1",
        "files": files,
        "manifest_sha256": digest(files),
        "total_bytes": total,
        "secret_literal_guard": "passed",
    }


def write_junit(path: Path, result: dict, failed: bool) -> None:
    suite = ET.Element(
        "testsuite",
        name="docmind-node-ci",
        tests=str(result.get("collected", 0)),
        failures=str(sum(r["status"] != "passed" for r in result.get("nodes", []))),
    )
    for row in result.get("nodes", []):
        case = ET.SubElement(
            suite, "testcase", classname=row["file"], name="sha256:" + row["name_sha256"]
        )
        if row["status"] != "passed" or row["skip"] or row["todo"]:
            ET.SubElement(case, "failure", message="Required Node case did not pass")
    if failed:
        ET.SubElement(suite, "error", message="Bounded Node execution contract failed")
    ET.ElementTree(suite).write(path, encoding="utf-8", xml_declaration=True)


def owned_output(path: Path, root: Path) -> Path:
    root = root.resolve(strict=True)
    candidate = path.absolute()
    if ".." in candidate.parts or not candidate.is_relative_to(root / "data"):
        raise ValueError("node_output_must_be_project_data")
    for item in [
        root,
        *[
            root.joinpath(*candidate.relative_to(root).parts[:i])
            for i in range(1, len(candidate.relative_to(root).parts) + 1)
        ],
    ]:
        if item.exists():
            info = item.lstat()
            if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                raise ValueError("node_output_link_or_reparse_point")
    if not candidate.resolve().is_relative_to((root / "data").resolve()):
        raise ValueError("node_output_must_be_project_data")
    return candidate


def cleanup_runs(output_dir: Path, *, root: Path = ROOT) -> dict:
    """Remove only validated owned run temporaries, including interrupted runs."""
    output_dir = owned_output(output_dir, root)
    cleaned = 0
    if not output_dir.exists():
        return {"status": "passed", "runs_cleaned": 0}
    for run_dir in output_dir.iterdir():
        if not re.fullmatch(r"run-[a-f0-9]{32}", run_dir.name):
            raise ValueError("node_cleanup_unknown_run")
        owned_output(run_dir, root)
        owner_file = run_dir / "owner.json"
        owned_output(owner_file, root)
        owner = json.loads(owner_file.read_text(encoding="utf-8"))
        if owner != {
            "schema_version": "docmind-ci-node-owner-v1",
            "root": str(root.resolve()),
            "run_id": run_dir.name,
            "output_dir": str(output_dir.resolve()),
        }:
            raise ValueError("node_cleanup_owner_mismatch")
        for name in ("source", "tmp", "home"):
            directory = owned_output(run_dir / name, root)
            if directory.exists():
                # rmtree does not follow symlinks inside trees; reparse root was
                # rejected above, and the exact owned target is checked before delete.
                shutil.rmtree(directory)
        contract = owned_output(run_dir / "node-contract.json", root)
        contract.unlink(missing_ok=True)
        cleaned += 1
    return {"status": "passed", "runs_cleaned": cleaned}


def run_lane(
    plan_path: Path, lane_name: str, source_manifest: Path, output_dir: Path, *, root: Path = ROOT
) -> dict:
    root = root.resolve(strict=True)
    data = root / "data"
    output_dir = owned_output(output_dir, root)
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    lane = validate_node_lane(plan, lane_name, root)
    validate_lock(
        (root / "frontend/package-lock.json").read_bytes(),
        (root / "frontend/package.json").read_bytes(),
    )
    env = clean_environment(dict(os.environ))
    identity = execution_identity(env)
    # No developer HOME, .npmrc, VITE_*, NODE_OPTIONS, proxy, token, service or model state.
    env.pop("DOCMIND_MODEL_API_KEY", None)
    run_dir = output_dir / ("run-" + uuid4().hex)
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "owner.json").write_bytes(
        canonical(
            {
                "schema_version": "docmind-ci-node-owner-v1",
                "root": str(root),
                "run_id": run_dir.name,
                "output_dir": str(output_dir.resolve()),
            }
        )
    )
    for name in ("tmp", "home"):
        (run_dir / name).mkdir()
    cache = data / "npm-cache"
    cache.mkdir(parents=True, exist_ok=True)
    env.update(
        {
            "CI": "true",
            "HOME": str(run_dir / "home"),
            "USERPROFILE": str(run_dir / "home"),
            "TEMP": str(run_dir / "tmp"),
            "TMP": str(run_dir / "tmp"),
            "TMPDIR": str(run_dir / "tmp"),
            "NPM_CONFIG_CACHE": str(cache),
            "NPM_CONFIG_USERCONFIG": str(run_dir / "home/.npmrc"),
            "NPM_CONFIG_GLOBALCONFIG": str(run_dir / "home/global.npmrc"),
            "NPM_CONFIG_REGISTRY": "https://registry.npmjs.org/",
            "NPM_CONFIG_IGNORE_SCRIPTS": "true",
        }
    )
    snapshot = run_dir / "source"
    snapshot_source(root, json.loads(source_manifest.read_text(encoding="utf-8")), snapshot)
    validate_node_lane(plan, lane_name, snapshot)
    node, npm, tools = toolchain(env)
    frontend = snapshot / "frontend"
    contract = {
        "expected_nodes": lane["expected_nodes"],
        "max_tests": lane["max_tests"],
        "result_file": str(run_dir / "node-results.json"),
        "source_root": str(snapshot),
    }
    contract_file = run_dir / "node-contract.json"
    contract_file.write_bytes(canonical(contract))
    reporter = snapshot / REPORTER_PATH
    env["DOCMIND_CI_NODE_CONTRACT"] = str(contract_file)
    started = datetime.now(UTC).isoformat()
    stages, violations, native_hashes = {}, [], {}
    build = {"status": "failed"}
    workspace = None
    result = {"nodes": [], "collected": 0, "passed": 0, "status": "failed"}
    try:
        stages["install"] = run_fixed(
            [
                str(node),
                str(npm),
                "ci",
                "--ignore-scripts",
                "--no-audit",
                "--no-fund",
                "--registry=https://registry.npmjs.org/",
                "--cache",
                str(cache),
            ],
            cwd=frontend,
            env=env,
            timeout=300,
        )
        if stages["install"]:
            raise ValueError("node_install_failed_or_timeout")
        machine = platform.machine().lower()
        os_arch = (
            "win32-x64"
            if os.name == "nt" and machine in {"amd64", "x86_64"}
            else "linux-x64"
            if platform.system() == "Linux" and machine in {"amd64", "x86_64"}
            else None
        )
        if os_arch is None:
            raise ValueError("node_native_compiler_platform_unreviewed")
        compiler_name = "tsc.exe" if os.name == "nt" else "tsc"
        compiler = frontend / f"node_modules/@typescript/typescript-{os_arch}/lib" / compiler_name
        if not compiler.is_file() or compiler.is_symlink():
            raise ValueError("node_prebuilt_compiler_missing")
        native_hashes[compiler.relative_to(frontend).as_posix()] = digest_file(compiler)
        for stage, config in (
            ("typecheck", "tsconfig.json"),
            ("typecheck_tests", "tsconfig.tests.json"),
        ):
            stages[stage] = run_fixed(
                [str(compiler), "--noEmit", "-p", config], cwd=frontend, env=env, timeout=120
            )
            if stages[stage]:
                raise ValueError("node_typecheck_failed_or_timeout")
        build_dir = run_dir / "build"
        build_dir.mkdir()
        workspace = prepare_build_workspace(snapshot)
        permission = [
            str(node),
            "--permission",
            "--allow-fs-read=" + str(snapshot),
            "--allow-fs-read=" + str(contract_file),
            "--import",
            reporter.as_uri(),
        ]
        # Native rolldown/lightningcss are required by Vite 8. No JS child-process
        # permission is granted; TS7 is launched separately through its exact path.
        stages["build"] = run_fixed(
            [
                *permission,
                "--allow-addons",
                "--allow-fs-read=" + str(build_dir),
                "--allow-fs-write=" + str(build_dir),
                "--allow-fs-write=" + str(snapshot / "data"),
                str(frontend / "node_modules/vite/bin/vite.js"),
                "build",
                "--configLoader",
                "native",
                "--outDir",
                str(build_dir),
                "--emptyOutDir",
                "--mode",
                "production",
            ],
            cwd=frontend,
            env=env,
            timeout=180,
        )
        if stages["build"]:
            raise ValueError("node_build_failed_or_timeout")
        artifacts = build_manifest(
            build_dir,
            public_config_sha256=lane["expected_files_sha256"].get(
                "frontend/public/workspace-config.json"
            ),
        )
        (run_dir / "build-manifest.json").write_bytes(canonical(artifacts))
        build = {
            "status": "passed",
            "manifest_sha256": artifacts["manifest_sha256"],
            "total_bytes": artifacts["total_bytes"],
            "files_count": len(artifacts["files"]),
        }
        stages["test"] = run_fixed(
            [
                *permission,
                "--allow-fs-write=" + str(run_dir / "node-results.json"),
                "--no-addons",
                "--experimental-strip-types",
                "--test",
                "--test-isolation=none",
                "--test-concurrency=1",
                "--test-timeout=30000",
                "--test-reporter",
                reporter.as_uri(),
                *[s.removeprefix("frontend/") for s in lane["selectors"]],
            ],
            cwd=frontend,
            env=env,
            timeout=90,
        )
        result = validate_results(
            json.loads((run_dir / "node-results.json").read_text(encoding="utf-8")), lane
        )
        if stages["test"] or result["status"] != "passed":
            violations.append("node_test_failed_or_timeout")
    except (ValueError, OSError, KeyError, json.JSONDecodeError):
        violations.append("node_execution_contract_failed")
    try:
        validate_node_lane(plan, lane_name, root)
        validate_node_lane(plan, lane_name, snapshot)
        if (
            workspace is not None
            and digest_file(snapshot / workspace["path"]) != workspace["sha256"]
        ):
            raise ValueError("node_derived_workspace_marker_changed")
        if digest_file(node) != tools["node_sha256"] or digest_file(npm) != tools["npm_cli_sha256"]:
            raise ValueError("node_tools_changed")
    except (ValueError, OSError, KeyError):
        violations.append("node_bound_inputs_changed_during_execution")
    cleanup = {"status": "passed", "snapshot_removed": False, "temporary_files_removed": False}
    try:
        cleanup_runs(output_dir, root=root)
        cleanup.update(snapshot_removed=True, temporary_files_removed=True)
    except (ValueError, OSError):
        cleanup["status"] = "failed"
        violations.append("node_cleanup_failed")
    failed = bool(violations)
    receipt = {
        "schema_version": "docmind-ci-node-run-v1",
        "protocol_version": PROTOCOL,
        "lane": lane_name,
        "plan_digest": plan["plan_digest"],
        "inputs_digest": lane["inputs_digest"],
        "selection_digest": lane["selection_digest"],
        "selectors": lane["selectors"],
        "started_at": started,
        "finished_at": datetime.now(UTC).isoformat(),
        "identity": identity,
        "toolchain": tools,
        "native_compiler_sha256": native_hashes,
        "stages": stages,
        "violations": violations,
        "result": result,
        "build": build,
        "derived_build_workspace": workspace,
        "cleanup": cleanup,
        "boundary": {
            "node_permission_model": True,
            "js_network_guard": "deny_all",
            "js_child_process_permission": False,
            "test_isolation": "none",
            "installation": "official_registry_lock_integrity_no_lifecycle",
            "native_compiler_and_build_addons": "trusted_locked_native_code",
            "os_network_sandbox": False,
            "python_socket_guard_used": False,
        },
        "status": "failed" if failed else "passed",
    }
    write_junit(run_dir / "junit.xml", result, failed)
    (run_dir / "receipt.json").write_bytes(canonical(receipt))
    return receipt


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run"])
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--lane", choices=["node"], default="node")
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        receipt = run_lane(args.plan, args.lane, args.source_manifest, args.output_dir)
    except (ValueError, OSError, KeyError, subprocess.SubprocessError):
        print('{"status":"failed","reason":"node_preflight_failed"}')
        return 1
    print(json.dumps({"status": receipt["status"], "lane": "node"}))
    return 0 if receipt["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
